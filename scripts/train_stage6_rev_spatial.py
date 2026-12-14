#!/usr/bin/env python3
"""Stage 6 Revision: Train image-side auxiliary probes and revised EnhancedSpatialDecoder.

Completely decoupled from generator execution (resuming generation NEVER reruns spatial training).

Pipeline:
1. Load frozen incumbent semantic UBM LoRA checkpoint (`sub01_d0.5_meta_lplora_lr1e4_bs256`),
   compute exact `backbone_checkpoint_sha256`, and extract UBM tokens + global semantic preds once.
2. Train `ImagePropertyProbes` on TRUE image 4x4 DINOv2-L16 embeddings (strictly on ordinary
   `adapter_train` images; zero reserved images!) and audit on `adapter_val` whether true
   DINOv2-L16 patches adequately represent each appearance family and category location.
   - If DINOv2-L16 cannot adequately carry low-level appearance (`macro_residual_r < 0.70`),
     automatically activate the compact image-defined `extra_dim = 8` low-level subspace so BOTH
     EEG decoder and generator adapter share the exact same enhanced representation.
3. Minimal controlled comparison on locked `sub-01` cohorts (IDENTICAL per-trial aggregation order;
   PRIMARY = single-trial `val_holdout`, SECONDARY = trial-averaged `val_multirep`):
   - Model A: Semantic spatial-template baseline `SemanticToSpatialMLP(z_global)`
   - Model B: Proposed `EnhancedSpatialDecoder` = `T(z_global) + delta_Z(ubm_tokens, z_global)`
     (zero-initialized residual projection, trained with FROZEN `ImagePropertyProbes` directly
     attached to `Z_spatial` so auxiliary gradients flow through the visual embedding itself!)
   - Control B_shuf: Model B with derangement-shuffled UBM tokens
4. Persist all spatial metrics, trained heads, predictions, probes, and schema-2 artifact bundle.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from mindseye.cache import atomic_path, sha256_file
from mindseye.stage4_eval import sattolo_derangement
from mindseye.stage5_eval import average_predictions_by_stimulus
from mindseye.stage5_gen import paired_bootstrap_ci, partition_adapter_images
from mindseye.stage5_targets import extract_meta_dinov2_targets
from mindseye.stage5_ubm import load_stage5_artifact
from mindseye.stage6_protocol import (
    build_compatibility_manifest,
    build_incumbent_token_cache_binding,
    compute_backbone_checkpoint_identity,
    verify_incumbent_token_cache_binding,
    verify_tensor_cache_sha256,
)
from mindseye.stage6_revised_spatial import (
    APPEARANCE_FAMILIES,
    CATEGORY_NAMES,
    EnhancedSpatialDecoder,
    ImagePropertyProbes,
    N_APPEARANCE_CHANNELS,
    audit_category_annotations,
    compare_appearance_paired,
    compute_family_normalized_auxiliary_loss,
    compute_unexplained_residual_auxiliary_loss,
    evaluate_appearance_by_family,
    evaluate_category_locations,
    evaluate_unexplained_residual_r2,
    save_enhanced_spatial_artifact,
)
from mindseye.stage6_spatial import (
    SemanticToSpatialMLP,
    compare_spatial_models_paired,
    evaluate_spatial_grid_full,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 6 Revision: Enhanced Spatial Representation")
    p.add_argument("--neuro-cache-json", type=Path, required=True)
    p.add_argument("--semantic-artifact-dir", type=Path, required=True)
    p.add_argument("--visual-cache", type=Path, required=True)
    p.add_argument("--annotations-json", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--probe-epochs", type=int, default=30)
    p.add_argument("--spatial-epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument(
        "--token-source",
        choices=("incumbent_lplora", "frozen_ubm_v0.1"),
        default="incumbent_lplora",
        help="UBM token source for residual branch (default incumbent semantic-LoRA; optional frozen UBM Base v0.1 alternative).",
    )
    p.add_argument(
        "--token-cache-path",
        type=Path,
        default=None,
        help="Optional explicit path for manifest-bound token cache .npz (avoids duplicating 3.8 GB caches).",
    )
    p.add_argument("--seed", type=int, default=20260610)
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


@torch.no_grad()
def _extract_backbone_tokens_only(
    backbone: nn.Module,
    x: torch.Tensor,
    pos_single: torch.Tensor,
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    backbone.eval()
    toks = []
    for i in range(0, len(x), batch_size):
        xb = x[i : i + batch_size].to(device, dtype=torch.float32)
        pb = pos_single.unsqueeze(0).expand(len(xb), -1, -1).to(device, dtype=torch.float32)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            tok = backbone(x=xb, channel_positions=pb)
            if tok.ndim > 3:
                tok = tok.reshape(tok.shape[0], -1, tok.shape[-1])
        toks.append(tok.float().cpu().numpy().astype(np.float16))
    return np.concatenate(toks, axis=0)


@torch.no_grad()
def _extract_tokens_and_sem(
    model: nn.Module,
    scaler: Any,
    x: torch.Tensor,
    pos_single: torch.Tensor,
    device: torch.device,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    toks, sems = [], []
    for i in range(0, len(x), batch_size):
        xb = x[i : i + batch_size].to(device, dtype=torch.float32)
        pb = pos_single.unsqueeze(0).expand(len(xb), -1, -1).to(device, dtype=torch.float32)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            tok = model.backbone(x=xb, channel_positions=pb)
            sem_std = model.readout(tok)
        toks.append(tok.float().cpu().numpy().astype(np.float16))
        sems.append(scaler.inverse_transform(sem_std.float().cpu()).numpy().astype(np.float32))
    return np.concatenate(toks, axis=0), np.concatenate(sems, axis=0)


def _train_image_property_probes(
    x_tr_z: np.ndarray,
    app_tr_z: np.ndarray,
    cat_tr: np.ndarray,
    mask_tr: np.ndarray,
    x_va_z: np.ndarray,
    app_va_raw: np.ndarray,
    cat_va: np.ndarray,
    mask_va: np.ndarray,
    app_mean: np.ndarray,
    app_std: np.ndarray,
    *,
    epochs: int,
    device: torch.device,
    seed: int,
) -> tuple[ImagePropertyProbes, dict[str, Any]]:
    torch.manual_seed(seed)
    in_dim = x_tr_z.shape[-1]
    probe = ImagePropertyProbes(in_dim=in_dim, hidden_dim=256).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    x_tr_t = torch.from_numpy(x_tr_z.astype(np.float32))
    a_tr_t = torch.from_numpy(app_tr_z.astype(np.float32))
    c_tr_t = torch.from_numpy(cat_tr.astype(np.float32))
    m_tr_t = torch.from_numpy(mask_tr.astype(np.float32))

    x_va_t = torch.from_numpy(x_va_z.astype(np.float32))

    best_score = -1e9
    best_state = None
    bs = 128
    for _ep in range(epochs):
        probe.train()
        perm = torch.randperm(len(x_tr_t))
        for i in range(0, len(perm), bs):
            idx = perm[i : i + bs]
            opt.zero_grad(set_to_none=True)
            pa, pc = probe(x_tr_t[idx].to(device))
            la, lc = compute_family_normalized_auxiliary_loss(
                pa, a_tr_t[idx].to(device), pc, c_tr_t[idx].to(device), m_tr_t[idx].to(device)
            )
            loss = la + lc
            loss.backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
            opt.step()
        sched.step()

        probe.eval()
        with torch.no_grad():
            pas, pcs = [], []
            for i in range(0, len(x_va_t), 256):
                pa, pc = probe(x_va_t[i : i + 256].to(device))
                pas.append(pa.cpu().numpy())
                pcs.append(pc.cpu().numpy())
            pa_raw = np.concatenate(pas, axis=0) * app_std + app_mean
            pc_all = np.concatenate(pcs, axis=0)
        ev_a = evaluate_appearance_by_family(pa_raw, app_va_raw)
        score = ev_a["macro_residual_per_image_r"]
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in probe.state_dict().items()}

    assert best_state is not None
    probe.load_state_dict(best_state)
    probe.eval()
    with torch.no_grad():
        pas, pcs = [], []
        for i in range(0, len(x_va_t), 256):
            pa, pc = probe(x_va_t[i : i + 256].to(device))
            pas.append(pa.cpu().numpy())
            pcs.append(pc.cpu().numpy())
        pa_raw = np.concatenate(pas, axis=0) * app_std + app_mean
        pc_all = np.concatenate(pcs, axis=0)

    ev_app = evaluate_appearance_by_family(pa_raw, app_va_raw)
    ev_cat = evaluate_category_locations(pc_all, cat_va, mask_va)
    return probe, {"appearance_val": ev_app, "category_val": ev_cat}


def _spatial_alignment_and_residual_loss(pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """DINO/embedding alignment loss + position-aware within-image residual loss."""
    loss_align = F.smooth_l1_loss(pred, target)
    p_res = pred - pred.mean(dim=1, keepdim=True)
    t_res = target - target.mean(dim=1, keepdim=True)
    cos_res = 1.0 - F.cosine_similarity(p_res, t_res, dim=-1).mean()
    mse_res = F.smooth_l1_loss(p_res, t_res)
    return loss_align, 0.5 * cos_res + 0.5 * mse_res


def _evaluate_predictions_suite(
    pred_z: np.ndarray,
    true_z: np.ndarray,
    dino_dim: int,
    probe: ImagePropertyProbes,
    app_mean: np.ndarray,
    app_std: np.ndarray,
    true_app_raw: np.ndarray,
    true_cat: np.ndarray,
    valid_cat: np.ndarray,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    """Evaluate a set of `(N, 16, out_dim)` spatial predictions across DINOv2, appearance, and categories."""
    ev_dino = evaluate_spatial_grid_full(pred_z[:, :, :dino_dim], true_z[:, :, :dino_dim], seed=seed)

    probe.eval()
    pas, pcs = [], []
    with torch.no_grad():
        for i in range(0, len(pred_z), 256):
            xb = torch.from_numpy(pred_z[i : i + 256].astype(np.float32)).to(device)
            pa, pc = probe(xb)
            pas.append(pa.cpu().numpy())
            pcs.append(pc.cpu().numpy())
    pred_app_raw = np.concatenate(pas, axis=0) * app_std + app_mean
    pred_cat_logits = np.concatenate(pcs, axis=0)

    ev_app = evaluate_appearance_by_family(pred_app_raw, true_app_raw, return_per_image=True)
    ev_cat = evaluate_category_locations(pred_cat_logits, true_cat, valid_cat, return_per_image=True)
    return {
        "dino_4x4": ev_dino,
        "appearance": ev_app,
        "categories": ev_cat,
        "_pred_app_raw": pred_app_raw,
        "_pred_cat_logits": pred_cat_logits,
    }


def _strip_private(ev: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in ev.items():
        if k.startswith("_"):
            continue
        if isinstance(v, dict):
            out[k] = _strip_private(v)
        else:
            out[k] = v
    return out


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & SHA-256 verify neuro cache, annotations, visual targets, and incumbent semantic UBM checkpoint
    neuro = json.loads(args.neuro_cache_json.read_text())
    neuro_st_path = Path(neuro["safetensors_path"])
    verify_tensor_cache_sha256(neuro_st_path, neuro.get("tensor_sha256"), label="neuro cache")
    st = load_file(str(neuro_st_path), device="cpu")
    train_x, val_h_x, val_m_x = st["train_x"], st["val_holdout_x"], st["val_multirep_x"]
    pos_single = st["channel_positions_mni_m"].float()
    train_ids = [r["image_id"] for r in neuro["train_rows"]]
    val_h_ids = [r["image_id"] for r in neuro["val_holdout_rows"]]
    val_m_ids = [r["image_id"] for r in neuro["val_multirep_rows"]]

    image_map: dict[str, str] = {}
    for split_k in ("train_rows", "val_holdout_rows", "val_multirep_rows"):
        for r in neuro.get(split_k, []):
            if r.get("image_id") and r.get("stimulus_path"):
                image_map.setdefault(r["image_id"], r["stimulus_path"])

    annot_meta = json.loads(args.annotations_json.read_text())
    annot_st_path = args.annotations_json.parent / annot_meta["tensor_file"]
    verify_tensor_cache_sha256(annot_st_path, annot_meta.get("tensor_sha256"), label="spatial annotations cache")
    annot_st = load_file(str(annot_st_path), device="cpu")
    annot_idx = {iid: i for i, iid in enumerate(annot_meta["image_ids"])}
    app_all = annot_st["appearance_4x4"].numpy().astype(np.float32)
    cat_all = annot_st["category_occupancy_4x4"].numpy().astype(np.float32)
    mask_all = annot_st["category_valid_mask_4x4"].numpy().astype(np.float32)

    all_ids = sorted(set(image_map) & set(annot_idx))
    _raw_global, target_meta = extract_meta_dinov2_targets(
        image_map, all_ids, args.visual_cache, device=args.device, include_spatial=True
    )
    sp4_by_id = target_meta["_spatial_4x4"]
    reserved_ids = sorted(set(neuro.get("complete_reserved_image_ids", [])) | set(val_h_ids))
    ad_train_ids, ad_val_ids, ad_part_meta = partition_adapter_images(
        all_ids, reserved_ids, val_fraction=0.1, seed=20260501
    )

    # Load frozen incumbent semantic UBM LoRA checkpoint & compute exact checkpoint identity
    ubm_model, sem_scaler, sem_meta = load_stage5_artifact(args.semantic_artifact_dir, device=args.device)
    backbone_ckpt_sha = compute_backbone_checkpoint_identity(args.semantic_artifact_dir)
    print(f"[S6-Rev] Frozen incumbent UBM checkpoint sha256={backbone_ckpt_sha[:16]} token_source={args.token_source}", flush=True)

    # Strict manifest-bound token cache (bound to trials, preprocessing, geometry, readout, scaler, backbone!)
    cache_tag = "cached_incumbent_tokens" if args.token_source == "incumbent_lplora" else f"cached_tokens_{args.token_source}"
    tok_cache = args.token_cache_path if args.token_cache_path is not None else (args.output_dir / f"{cache_tag}.npz")
    tok_manifest = tok_cache.with_name(f"{tok_cache.stem}_manifest.json")
    tok_cache.parent.mkdir(parents=True, exist_ok=True)
    expected_binding = build_incumbent_token_cache_binding(
        neuro_meta=neuro,
        channel_positions_mni_m=pos_single,
        incumbent_artifact_dir=args.semantic_artifact_dir,
        token_source=args.token_source,
    )
    cache_ok, cache_reasons = verify_incumbent_token_cache_binding(tok_manifest, tok_cache, expected_binding)
    if cache_ok:
        zc = np.load(tok_cache)
        tr_tok, tr_sem = zc["tr_tok"], zc["tr_sem"]
        vh_tok, vh_sem = zc["vh_tok"], zc["vh_sem"]
        vm_tok, vm_sem = zc["vm_tok"], zc["vm_sem"]
        print(f"[S6-Rev] Verified & loaded manifest-bound token cache: {tok_cache}", flush=True)
    else:
        print(f"[S6-Rev] Rebuilding token cache ({', '.join(cache_reasons)})...", flush=True)
        te0 = time.perf_counter()
        tr_tok, tr_sem = _extract_tokens_and_sem(ubm_model, sem_scaler, train_x, pos_single, device)
        vh_tok, vh_sem = _extract_tokens_and_sem(ubm_model, sem_scaler, val_h_x, pos_single, device)
        vm_tok, vm_sem = _extract_tokens_and_sem(ubm_model, sem_scaler, val_m_x, pos_single, device)
        if args.token_source == "frozen_ubm_v0.1":
            from universal_brain import load_encoder

            frozen_bb = load_encoder("base", device="eeg", revision="v0.1", progress=False).to(device).eval()
            tr_tok = _extract_backbone_tokens_only(frozen_bb, train_x, pos_single, device)
            vh_tok = _extract_backbone_tokens_only(frozen_bb, val_h_x, pos_single, device)
            vm_tok = _extract_backbone_tokens_only(frozen_bb, val_m_x, pos_single, device)
            del frozen_bb
            torch.cuda.empty_cache()
        tmp_tok = tok_cache.with_suffix(".tmp.npz")
        np.savez(
            tmp_tok,
            tr_tok=tr_tok, tr_sem=tr_sem,
            vh_tok=vh_tok, vh_sem=vh_sem,
            vm_tok=vm_tok, vm_sem=vm_sem,
        )
        tmp_tok.replace(tok_cache)
        manifest_payload = {
            "token_file": tok_cache.name,
            "tokens_sha256": sha256_file(tok_cache),
            "binding": expected_binding,
            "shapes": {
                "tr_tok": list(tr_tok.shape),
                "vh_tok": list(vh_tok.shape),
                "vm_tok": list(vm_tok.shape),
            },
        }
        with atomic_path(tok_manifest) as tmp:
            tmp.write_text(json.dumps(manifest_payload, indent=2, sort_keys=True) + "\n")
        print(f"[S6-Rev] Extracted & bound token cache ({args.token_source}) in {time.perf_counter() - te0:.1f}s", flush=True)

    del ubm_model
    torch.cuda.empty_cache()

    # 2. Step 1: Audit whether TRUE 4x4 DINOv2-L16 embeddings represent all appearance & category maps
    dino_ad_tr = np.stack([sp4_by_id[i] for i in ad_train_ids], axis=0).astype(np.float32)
    dino_ad_va = np.stack([sp4_by_id[i] for i in ad_val_ids], axis=0).astype(np.float32)
    app_ad_tr = np.stack([app_all[annot_idx[i]] for i in ad_train_ids], axis=0)
    app_ad_va = np.stack([app_all[annot_idx[i]] for i in ad_val_ids], axis=0)
    cat_ad_tr = np.stack([cat_all[annot_idx[i]] for i in ad_train_ids], axis=0)
    cat_ad_va = np.stack([cat_all[annot_idx[i]] for i in ad_val_ids], axis=0)
    mask_ad_tr = np.stack([mask_all[annot_idx[i]] for i in ad_train_ids], axis=0)
    mask_ad_va = np.stack([mask_all[annot_idx[i]] for i in ad_val_ids], axis=0)

    # Standardize DINOv2-L16 4x4 and appearance targets strictly on `adapter_train`
    dino_mean = dino_ad_tr.mean(axis=0, keepdims=True).astype(np.float32)
    dino_std = np.maximum(dino_ad_tr.std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    app_mean = app_ad_tr.mean(axis=(0, 1), keepdims=True).astype(np.float32)
    app_std = np.maximum(app_ad_tr.std(axis=(0, 1), keepdims=True), 1e-6).astype(np.float32)

    dino_ad_tr_z = (dino_ad_tr - dino_mean) / dino_std
    dino_ad_va_z = (dino_ad_va - dino_mean) / dino_std
    app_ad_tr_z = (app_ad_tr - app_mean) / app_std
    app_ad_va_z = (app_ad_va - app_mean) / app_std

    print("[S6-Rev:Step1] Training image-side property probes on TRUE 4x4 DINOv2-L16 embeddings...", flush=True)
    dino_probe, dino_probe_audit = _train_image_property_probes(
        dino_ad_tr_z, app_ad_tr_z, cat_ad_tr, mask_ad_tr,
        dino_ad_va_z, app_ad_va, cat_ad_va, mask_ad_va,
        app_mean, app_std,
        epochs=args.probe_epochs, device=device, seed=args.seed,
    )
    dino_macro_res_r = dino_probe_audit["appearance_val"]["macro_residual_per_image_r"]
    non_orient_min = min(
        dino_probe_audit["appearance_val"]["per_family"][f]["residual_per_image_r"]
        for f in ("luminance", "color_rgb", "contrast", "edge_density")
    )
    print(
        f"[S6-Rev:Step1] TRUE DINOv2-L16 probe audit (adapter_val n={len(ad_val_ids)}): "
        f"macro_res_r={dino_macro_res_r:.4f} min_non_orient_res_r={non_orient_min:.4f}",
        flush=True,
    )
    for fn, fv in dino_probe_audit["appearance_val"]["per_family"].items():
        print(
            f"  [TrueDINO:{fn:16s}] global_r={fv['global_r']:.3f} raw_r={fv['raw_per_image_r']:.3f} "
            f"res_r={fv['residual_per_image_r']:.3f} res_loc={fv['residual_loc_pairwise']*100:.1f}% R2={fv['cell_r2']:.3f}",
            flush=True,
        )
    for cn, cv in dino_probe_audit["category_val"].items():
        print(
            f"  [TrueDINO:cat:{cn:10s}] n_pos={cv['n_positive_images']} auroc={cv['presence_auroc']} "
            f"loc_pair={cv['within_pos_loc_pairwise']}",
            flush=True,
        )

    # Decide automatically whether DINOv2-L16 needs an explicit compact low-level appearance subspace
    use_extra_subspace = bool(dino_macro_res_r < 0.70 or non_orient_min < 0.65)
    extra_dim = N_APPEARANCE_CHANNELS if use_extra_subspace else 0
    dino_dim = 1024
    out_dim = dino_dim + extra_dim

    if use_extra_subspace:
        print(
            f"[S6-Rev:Step1] True DINOv2-L16 drops low-level appearance (min_res_r={non_orient_min:.3f} < 0.65) "
            f"-> activating compact +{extra_dim}D image-defined appearance subspace (total 4x4x{out_dim})!",
            flush=True,
        )
        target_mean = np.concatenate([dino_mean, np.broadcast_to(app_mean, (1, 16, N_APPEARANCE_CHANNELS))], axis=-1).astype(np.float32)
        target_std = np.concatenate([dino_std, np.broadcast_to(app_std, (1, 16, N_APPEARANCE_CHANNELS))], axis=-1).astype(np.float32)
        x_ad_tr_z = np.concatenate([dino_ad_tr_z, app_ad_tr_z], axis=-1)
        x_ad_va_z = np.concatenate([dino_ad_va_z, app_ad_va_z], axis=-1)
        active_probe, active_probe_audit = _train_image_property_probes(
            x_ad_tr_z, app_ad_tr_z, cat_ad_tr, mask_ad_tr,
            x_ad_va_z, app_ad_va, cat_ad_va, mask_ad_va,
            app_mean, app_std,
            epochs=args.probe_epochs, device=device, seed=args.seed + 1,
        )
        print(
            f"[S6-Rev:Step1] Enhanced (4x4x{out_dim}) probe audit: "
            f"macro_res_r={active_probe_audit['appearance_val']['macro_residual_per_image_r']:.4f}",
            flush=True,
        )
    else:
        print(f"[S6-Rev:Step1] True DINOv2-L16 adequately carries all appearance families -> pure 4x4x1024!", flush=True)
        target_mean = dino_mean.astype(np.float32)
        target_std = dino_std.astype(np.float32)
        active_probe = dino_probe
        active_probe_audit = dino_probe_audit

    # Freeze image-side probes strictly before EEG spatial training!
    for p_param in active_probe.parameters():
        p_param.requires_grad_(False)
    active_probe.eval()

    # Helper to build standardized target arrays for any trial list
    def _build_targets(ids: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        d4 = np.stack([sp4_by_id[i] for i in ids], axis=0).astype(np.float32)
        ap = np.stack([app_all[annot_idx[i]] for i in ids], axis=0).astype(np.float32)
        ct = np.stack([cat_all[annot_idx[i]] for i in ids], axis=0).astype(np.float32)
        mk = np.stack([mask_all[annot_idx[i]] for i in ids], axis=0).astype(np.float32)
        if extra_dim > 0:
            raw = np.concatenate([d4, ap], axis=-1)
        else:
            raw = d4
        z = (raw - target_mean) / target_std
        return z, ap, ct, mk

    y_tr_z, app_tr_raw, cat_tr, mask_tr = _build_targets(train_ids)
    y_vh_z, app_vh_raw, cat_vh, mask_vh = _build_targets(val_h_ids)
    y_vm_z, app_vm_raw, cat_vm, mask_vm = _build_targets(val_m_ids)
    app_tr_z = (app_tr_raw - app_mean) / app_std

    # Standardize global semantic input using EEG training predictions
    g_mean = tr_sem.mean(axis=0, keepdims=True).astype(np.float32)
    g_std = np.maximum(tr_sem.std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    tr_sem_z = (tr_sem - g_mean) / g_std
    vh_sem_z = (vh_sem - g_mean) / g_std
    vm_sem_z = (vm_sem - g_mean) / g_std

    # 3. Step 2A: Train Semantic Spatial Template T(z_global) WITH visual-property auxiliary supervision, then FREEZE!
    tr_sem_t = torch.from_numpy(tr_sem_z)
    y_tr_t = torch.from_numpy(y_tr_z)
    a_tr_t = torch.from_numpy(app_tr_z)
    c_tr_t = torch.from_numpy(cat_tr)
    m_tr_t = torch.from_numpy(mask_tr)

    LAM_DINO = 1.0
    LAM_RES = 0.75
    LAM_APP = 0.50
    LAM_CAT = 0.35

    print(
        f"[S6-Rev:Step2A] Training Auxiliary-Supervised Semantic Template T(z_global) (out_dim={out_dim}), then FREEZING...",
        flush=True,
    )
    torch.manual_seed(args.seed)
    model_a = SemanticToSpatialMLP(grid_size=4, in_dim=1024, out_dim=out_dim, hidden=1024).to(device)
    opt_a = torch.optim.AdamW(model_a.parameters(), lr=5e-4, weight_decay=2e-2)
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=args.spatial_epochs)

    best_a_score = -1e9
    best_a_state = None
    best_a_ep = 0
    for ep in range(args.spatial_epochs):
        model_a.train()
        perm = torch.randperm(len(tr_sem_t))
        for i in range(0, len(perm), args.batch_size):
            idx = perm[i : i + args.batch_size]
            opt_a.zero_grad(set_to_none=True)
            pred = model_a(tr_sem_t[idx].to(device))
            l_al, l_res = _spatial_alignment_and_residual_loss(pred, y_tr_t[idx].to(device))
            pa_pred, pc_pred = active_probe(pred)
            l_app, l_cat = compute_family_normalized_auxiliary_loss(
                pa_pred, a_tr_t[idx].to(device), pc_pred, c_tr_t[idx].to(device), m_tr_t[idx].to(device)
            )
            (LAM_DINO * l_al + LAM_RES * l_res + LAM_APP * l_app + LAM_CAT * l_cat).backward()
            torch.nn.utils.clip_grad_norm_(model_a.parameters(), 1.0)
            opt_a.step()
        sched_a.step()

        model_a.eval()
        with torch.no_grad():
            preds = [model_a(torch.from_numpy(vh_sem_z[i : i + 256]).to(device)).cpu().numpy() for i in range(0, len(vh_sem_z), 256)]
            p_vh = np.concatenate(preds, axis=0)
        ev_a = _evaluate_predictions_suite(
            p_vh, y_vh_z, dino_dim, active_probe, app_mean, app_std, app_vh_raw, cat_vh, mask_vh, device, args.seed
        )
        sel_a = ev_a["dino_4x4"]["residual_loc_pairwise"] + ev_a["appearance"]["macro_residual_per_image_r"]
        if sel_a > best_a_score:
            best_a_score = sel_a
            best_a_ep = ep
            best_a_state = {k: v.detach().cpu().clone() for k, v in model_a.state_dict().items()}

    assert best_a_state is not None
    model_a.load_state_dict(best_a_state)
    model_a.eval()
    for p_param in model_a.parameters():
        p_param.requires_grad_(False)
    print(f"[S6-Rev:Step2A] Frozen Semantic Template T_frozen selected at ep={best_a_ep} (score={best_a_score:.4f})", flush=True)

    # 4. Step 2B: Train Shortcut-Free Model B = T_frozen(z_global) + delta_Z(ubm_tokens)
    #    - `sem_template` is STRICTLY FROZEN (not in optimizer!)
    #    - `residual_head` is `TokenOnlySpatialResidualHead` with ZERO direct `z_global` input!
    #    - Explicitly supervises appearance residuals UNEXPLAINED by `T_frozen` via frozen `active_probe`!
    print(
        f"[S6-Rev:Step2B] Training Shortcut-Free TokenOnlySpatialResidualHead(ubm_tokens) "
        f"[token_source={args.token_source}, T_frozen=True, z_global_in_residual=False]...",
        flush=True,
    )
    torch.manual_seed(args.seed)
    model_b = EnhancedSpatialDecoder(
        token_dim=tr_tok.shape[-1],
        global_dim=1024,
        dino_dim=dino_dim,
        extra_dim=extra_dim,
        n_cells=16,
        template_hidden=1024,
        residual_hidden=512,
        n_heads=8,
        dropout=0.25,
        use_global_cond_in_residual=False,
    ).to(device)
    model_b.sem_template.load_state_dict(best_a_state)
    model_b.freeze_template()

    # Optimizer updates ONLY the token-only residual head (template strictly frozen!)
    opt_b = torch.optim.AdamW(model_b.residual_head.parameters(), lr=3e-4, weight_decay=3e-2)
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=args.spatial_epochs)

    # Precompute frozen template outputs & template probe predictions on val_holdout for residual R² selection
    with torch.no_grad():
        vh_tmpl_z = np.concatenate(
            [model_a(torch.from_numpy(vh_sem_z[i : i + 256]).to(device)).cpu().numpy() for i in range(0, len(vh_sem_z), 256)],
            axis=0,
        )
        vh_app_tmpl_raw = np.concatenate(
            [
                active_probe(torch.from_numpy(vh_tmpl_z[i : i + 256]).to(device))[0].cpu().numpy() * app_std + app_mean
                for i in range(0, len(vh_tmpl_z), 256)
            ],
            axis=0,
        )

    best_b_score = -1e9
    best_b_state = None
    best_b_ep = 0

    for ep in range(args.spatial_epochs):
        model_b.train()
        model_b.sem_template.eval()  # keep frozen template deterministic
        perm = torch.randperm(len(tr_sem_t))
        for i in range(0, len(perm), args.batch_size):
            idx = perm[i : i + args.batch_size]
            idx_np = idx.numpy()
            tok_b = torch.from_numpy(tr_tok[idx_np]).to(device, dtype=torch.float32)
            sem_b = tr_sem_t[idx].to(device)
            yt_b = y_tr_t[idx].to(device)

            opt_b.zero_grad(set_to_none=True)
            with torch.no_grad():
                t_frozen = model_b.forward_template(sem_b)
                pa_tmpl, _ = active_probe(t_frozen)
            delta_z = model_b.forward_residual(tok_b)
            z_pred = t_frozen + delta_z

            # Explicit DINOv2 residual unexplained by T_frozen (cell + within-image spatial residual)
            target_delta = yt_b - t_frozen
            l_dino_cell = F.smooth_l1_loss(delta_z, target_delta)
            d_sp = delta_z - delta_z.mean(dim=1, keepdim=True)
            td_sp = target_delta - target_delta.mean(dim=1, keepdim=True)
            l_dino_sp = F.smooth_l1_loss(d_sp, td_sp)

            # Explicit appearance residual unexplained by T_frozen through FROZEN image-side probes!
            pa_comb, pc_comb = active_probe(z_pred)
            l_app_res, l_cat = compute_unexplained_residual_auxiliary_loss(
                pa_comb, pa_tmpl, a_tr_t[idx].to(device), pc_comb, c_tr_t[idx].to(device), m_tr_t[idx].to(device)
            )
            loss = LAM_DINO * l_dino_cell + LAM_RES * l_dino_sp + LAM_APP * l_app_res + LAM_CAT * l_cat
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_b.residual_head.parameters(), 1.0)
            opt_b.step()
        sched_b.step()

        model_b.eval()
        with torch.no_grad():
            preds_vh = []
            app_vh_comb = []
            for i in range(0, len(vh_sem_z), 256):
                tb = torch.from_numpy(vh_tok[i : i + 256]).to(device, dtype=torch.float32)
                sb = torch.from_numpy(vh_sem_z[i : i + 256]).to(device)
                zb = model_b(tb, sb)
                preds_vh.append(zb.cpu().numpy())
                app_vh_comb.append(active_probe(zb)[0].cpu().numpy() * app_std + app_mean)
            p_vh = np.concatenate(preds_vh, axis=0)
            a_vh_c = np.concatenate(app_vh_comb, axis=0)
        unexp_r2 = evaluate_unexplained_residual_r2(a_vh_c, vh_app_tmpl_raw, app_vh_raw)
        sel_score = unexp_r2["macro_unexplained_spatial_residual_r2"]
        if sel_score > best_b_score:
            best_b_score = sel_score
            best_b_ep = ep
            best_b_state = {k: v.detach().cpu().clone() for k, v in model_b.state_dict().items()}

    assert best_b_state is not None
    model_b.load_state_dict(best_b_state)
    model_b.eval()

    # 5. Predict on single-trial (`val_holdout`), trial-level `val_multirep`, and training (for OOF-like corruption stats)
    @torch.no_grad()
    def _predict_all(toks: np.ndarray, sems_z: np.ndarray, *, shuffle_toks: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pa_l, pb_l, d_norm_l = [], [], []
        if shuffle_toks:
            der = sattolo_derangement(len(toks), seed=args.seed + 99).numpy()
            toks_use = toks[der]
        else:
            toks_use = toks
        for i in range(0, len(sems_z), 256):
            tb = torch.from_numpy(toks_use[i : i + 256]).to(device, dtype=torch.float32)
            sb = torch.from_numpy(sems_z[i : i + 256]).to(device)
            pa_l.append(model_a(sb).cpu().numpy())
            zb, tb_tmpl, delta = model_b(tb, sb, return_components=True)
            pb_l.append(zb.cpu().numpy())
            d_norm_l.append((delta.norm(dim=-1) / (tb_tmpl.norm(dim=-1) + 1e-6)).mean(dim=-1).cpu().numpy())
        return np.concatenate(pa_l, axis=0), np.concatenate(pb_l, axis=0), np.concatenate(d_norm_l, axis=0)

    # PRIMARY: Single-trial (`val_holdout`, n=3,283)
    vh_pred_a, vh_pred_b, vh_delta_ratio = _predict_all(vh_tok, vh_sem_z, shuffle_toks=False)
    _, vh_pred_b_shuf, _ = _predict_all(vh_tok, vh_sem_z, shuffle_toks=True)

    # SECONDARY: Multi-rep (`val_multirep`) — STRICTLY IDENTICAL AGGREGATION ORDER (predict per trial THEN average!)
    vm_pred_a_tr, vm_pred_b_tr, _ = _predict_all(vm_tok, vm_sem_z, shuffle_toks=False)
    _, vm_pred_b_shuf_tr, _ = _predict_all(vm_tok, vm_sem_z, shuffle_toks=True)

    def _avg_by_stim(arr: np.ndarray, ids: list[str]) -> tuple[np.ndarray, list[str]]:
        flat = arr.reshape(len(arr), -1)
        avg_f, avg_ids, _counts = average_predictions_by_stimulus(flat, ids)
        return avg_f.reshape(len(avg_ids), 16, arr.shape[-1]), avg_ids

    avg_pred_a, avg_ids = _avg_by_stim(vm_pred_a_tr, val_m_ids)
    avg_pred_b, _ = _avg_by_stim(vm_pred_b_tr, val_m_ids)
    avg_pred_b_shuf, _ = _avg_by_stim(vm_pred_b_shuf_tr, val_m_ids)
    y_avg_z, app_avg_raw, cat_avg, mask_avg = _build_targets(avg_ids)

    # Training-set residual corruption statistics for downstream generator adapter (NO val leakage!)
    _, tr_pred_b, _ = _predict_all(tr_tok, tr_sem_z, shuffle_toks=False)
    tr_err = tr_pred_b - y_tr_z
    tr_pred_norm = np.linalg.norm(tr_pred_b, axis=-1)
    tr_true_norm = np.linalg.norm(y_tr_z, axis=-1) + 1e-6
    corruption_stats = {
        "train_residual_std": float(tr_err.std()),
        "train_mean_shrinkage": float((tr_pred_norm / tr_true_norm).mean()),
        "val_holdout_delta_to_template_norm_ratio": float(vh_delta_ratio.mean()),
    }

    # Evaluate PRIMARY (single-trial) and SECONDARY (averaged, identical aggregation order)
    ev_1tr_a = _evaluate_predictions_suite(vh_pred_a, y_vh_z, dino_dim, active_probe, app_mean, app_std, app_vh_raw, cat_vh, mask_vh, device, args.seed)
    ev_1tr_b = _evaluate_predictions_suite(vh_pred_b, y_vh_z, dino_dim, active_probe, app_mean, app_std, app_vh_raw, cat_vh, mask_vh, device, args.seed)
    ev_1tr_s = _evaluate_predictions_suite(vh_pred_b_shuf, y_vh_z, dino_dim, active_probe, app_mean, app_std, app_vh_raw, cat_vh, mask_vh, device, args.seed)

    # Single-trial unexplained-by-template residual R² (B vs T_frozen and B_shuf vs T_frozen)
    @torch.no_grad()
    def _probe_app_raw(z_arr: np.ndarray) -> np.ndarray:
        outs = []
        for i in range(0, len(z_arr), 256):
            outs.append(active_probe(torch.from_numpy(z_arr[i : i + 256]).to(device))[0].cpu().numpy() * app_std + app_mean)
        return np.concatenate(outs, axis=0)

    vh_app_a = _probe_app_raw(vh_pred_a)
    vh_app_b = _probe_app_raw(vh_pred_b)
    vh_app_s = _probe_app_raw(vh_pred_b_shuf)
    unexp_1tr_b = evaluate_unexplained_residual_r2(vh_app_b, vh_app_a, app_vh_raw)
    unexp_1tr_s = evaluate_unexplained_residual_r2(vh_app_s, vh_app_a, app_vh_raw)

    avg_app_a = _probe_app_raw(avg_pred_a)
    avg_app_b = _probe_app_raw(avg_pred_b)
    avg_app_s = _probe_app_raw(avg_pred_b_shuf)
    unexp_avg_b = evaluate_unexplained_residual_r2(avg_app_b, avg_app_a, app_avg_raw)
    unexp_avg_s = evaluate_unexplained_residual_r2(avg_app_s, avg_app_a, app_avg_raw)

    ev_avg_a = _evaluate_predictions_suite(avg_pred_a, y_avg_z, dino_dim, active_probe, app_mean, app_std, app_avg_raw, cat_avg, mask_avg, device, args.seed)
    ev_avg_b = _evaluate_predictions_suite(avg_pred_b, y_avg_z, dino_dim, active_probe, app_mean, app_std, app_avg_raw, cat_avg, mask_avg, device, args.seed)
    ev_avg_s = _evaluate_predictions_suite(avg_pred_b_shuf, y_avg_z, dino_dim, active_probe, app_mean, app_std, app_avg_raw, cat_avg, mask_avg, device, args.seed)

    ci_1tr_dino_ba = compare_spatial_models_paired(ev_1tr_b["dino_4x4"], ev_1tr_a["dino_4x4"], seed=args.seed)
    ci_1tr_dino_bs = compare_spatial_models_paired(ev_1tr_b["dino_4x4"], ev_1tr_s["dino_4x4"], seed=args.seed)
    ci_1tr_app_ba = compare_appearance_paired(ev_1tr_b["appearance"], ev_1tr_a["appearance"], seed=args.seed)
    ci_1tr_app_bs = compare_appearance_paired(ev_1tr_b["appearance"], ev_1tr_s["appearance"], seed=args.seed)

    ci_avg_dino_ba = compare_spatial_models_paired(ev_avg_b["dino_4x4"], ev_avg_a["dino_4x4"], seed=args.seed)
    ci_avg_app_ba = compare_appearance_paired(ev_avg_b["appearance"], ev_avg_a["appearance"], seed=args.seed)
    ci_avg_app_bs = compare_appearance_paired(ev_avg_b["appearance"], ev_avg_s["appearance"], seed=args.seed)

    # Paired category location CIs (B vs A) for sufficiently represented categories
    def _cat_paired_ci(ev_x: dict[str, Any], ev_y: dict[str, Any]) -> dict[str, Any]:
        out_c = {}
        for cn in CATEGORY_NAMES:
            ix, vx = ev_x["categories"]["_per_image_loc"][cn]
            iy, vy = ev_y["categories"]["_per_image_loc"][cn]
            if len(vx) >= 15 and np.array_equal(ix, iy):
                out_c[cn] = paired_bootstrap_ci(vx, vy, seed=args.seed)
        return out_c

    ci_1tr_cat_ba = _cat_paired_ci(ev_1tr_b, ev_1tr_a)
    ci_avg_cat_ba = _cat_paired_ci(ev_avg_b, ev_avg_a)

    # Print crisp summary
    print(
        f"\n================ [S6-Rev SHORTCUT-FREE RESULTS (token_source={args.token_source}, "
        f"T_frozen_ep={best_a_ep}, res_ep={best_b_ep}, out_dim={out_dim})] ================",
        flush=True,
    )
    print(
        f"  [Unexplained Spatial Residual R² (1-trial PRIMARY)] "
        f"Proposed={unexp_1tr_b['macro_unexplained_spatial_residual_r2']:+.5f} | "
        f"Shuffled={unexp_1tr_s['macro_unexplained_spatial_residual_r2']:+.5f} | "
        f"Delta(Prop-Shuf)={unexp_1tr_b['macro_unexplained_spatial_residual_r2'] - unexp_1tr_s['macro_unexplained_spatial_residual_r2']:+.5f} "
        f"| cell_R2: Prop={unexp_1tr_b['macro_unexplained_cell_r2']:+.5f} vs Shuf={unexp_1tr_s['macro_unexplained_cell_r2']:+.5f}",
        flush=True,
    )
    print(
        f"  [Unexplained Spatial Residual R² (Averaged)]        "
        f"Proposed={unexp_avg_b['macro_unexplained_spatial_residual_r2']:+.5f} | "
        f"Shuffled={unexp_avg_s['macro_unexplained_spatial_residual_r2']:+.5f} | "
        f"Delta(Prop-Shuf)={unexp_avg_b['macro_unexplained_spatial_residual_r2'] - unexp_avg_s['macro_unexplained_spatial_residual_r2']:+.5f}",
        flush=True,
    )
    for tag, ea, eb, es, cid, cia in (
        ("SINGLE-TRIAL (PRIMARY)", ev_1tr_a, ev_1tr_b, ev_1tr_s, ci_1tr_dino_ba, ci_1tr_app_ba),
        ("AVERAGED (SECONDARY, MATCHED ORDER)", ev_avg_a, ev_avg_b, ev_avg_s, ci_avg_dino_ba, ci_avg_app_ba),
    ):
        print(f"--- {tag} ---", flush=True)
        print(
            f"  DINO 4x4 res_loc: A(SemTmpl)={ea['dino_4x4']['residual_loc_pairwise']*100:.2f}% | "
            f"B(Enhanced)={eb['dino_4x4']['residual_loc_pairwise']*100:.2f}% | "
            f"B_shuf={es['dino_4x4']['residual_loc_pairwise']*100:.2f}% | "
            f"delta(B-A)={cid['res_loc_pair']['delta']*100:+.2f}pp "
            f"95%CI=[{cid['res_loc_pair']['ci_low']*100:+.2f}, {cid['res_loc_pair']['ci_high']*100:+.2f}]",
            flush=True,
        )
        print(
            f"  Appearance macro res_r: A={ea['appearance']['macro_residual_per_image_r']:.4f} | "
            f"B={eb['appearance']['macro_residual_per_image_r']:.4f} | "
            f"B_shuf={es['appearance']['macro_residual_per_image_r']:.4f} | "
            f"delta(B-A)={cia['macro_residual_r']['delta']:+.4f} "
            f"95%CI=[{cia['macro_residual_r']['ci_low']:+.4f}, {cia['macro_residual_r']['ci_high']:+.4f}]",
            flush=True,
        )
        for fn in APPEARANCE_FAMILIES:
            fa = ea["appearance"]["per_family"][fn]
            fb = eb["appearance"]["per_family"][fn]
            fs = es["appearance"]["per_family"][fn]
            dc = cia[fn]["residual_r"]
            print(
                f"    [{fn:16s}] res_r: A={fa['residual_per_image_r']:.4f} B={fb['residual_per_image_r']:.4f} "
                f"Shuf={fs['residual_per_image_r']:.4f} (B-A={dc['delta']:+.4f} [{dc['ci_low']:+.4f},{dc['ci_high']:+.4f}]) | "
                f"res_loc: A={fa['residual_loc_pairwise']*100:.1f}% B={fb['residual_loc_pairwise']*100:.1f}%",
                flush=True,
            )
        for cn in CATEGORY_NAMES:
            ca = ea["categories"][cn]
            cb = eb["categories"][cn]
            print(
                f"    [cat:{cn:10s}] n_loc={cb['n_localizable_images']} | "
                f"auroc: A={ca['presence_auroc']} B={cb['presence_auroc']} | "
                f"loc_pair: A={ca['within_pos_loc_pairwise']} B={cb['within_pos_loc_pairwise']}",
                flush=True,
            )

    # 6. Persist decoupled spatial artifact bundle (strict schema 2 + exact backbone checkpoint hash!)
    compat = build_compatibility_manifest(
        ubm_revision=sem_meta.get("ubm_revision", "v0.1"),
        ubm_size=sem_meta.get("ubm_size", "base"),
        target_kind=sem_meta.get("target", "meta_dinov2"),
        duration_s=float(sem_meta.get("duration_s", 0.5)),
        backbone_checkpoint_sha256=backbone_ckpt_sha,
    )
    save_enhanced_spatial_artifact(
        args.output_dir,
        decoder=model_b,
        target_stats={"mean": target_mean.squeeze(0), "std": target_std.squeeze(0)},
        global_in_stats={"mean": g_mean.squeeze(0), "std": g_std.squeeze(0)},
        compatibility=compat,
        extra_metrics={"best_epoch": best_b_ep, "corruption_stats": corruption_stats},
    )

    # Save decoupled predictions + frozen image probes for downstream generator & analysis
    with atomic_path(args.output_dir / "spatial_predictions.safetensors") as tmp:
        save_file(
            {
                "val_holdout_pred_a_native": torch.from_numpy((vh_pred_a * target_std + target_mean).astype(np.float32)),
                "val_holdout_pred_b_native": torch.from_numpy((vh_pred_b * target_std + target_mean).astype(np.float32)),
                "val_holdout_pred_b_shuf_native": torch.from_numpy((vh_pred_b_shuf * target_std + target_mean).astype(np.float32)),
                "val_avg_pred_a_native": torch.from_numpy((avg_pred_a * target_std + target_mean).astype(np.float32)),
                "val_avg_pred_b_native": torch.from_numpy((avg_pred_b * target_std + target_mean).astype(np.float32)),
                "val_avg_pred_b_shuf_native": torch.from_numpy((avg_pred_b_shuf * target_std + target_mean).astype(np.float32)),
                "val_holdout_sem_native": torch.from_numpy(vh_sem.astype(np.float32)),
                "target_mean": torch.from_numpy(target_mean.squeeze(0)),
                "target_std": torch.from_numpy(target_std.squeeze(0)),
            },
            str(tmp),
        )
    with atomic_path(args.output_dir / "image_property_probes.safetensors") as tmp:
        save_file(
            {
                **{k: v.detach().cpu() for k, v in active_probe.state_dict().items()},
                "app_mean": torch.from_numpy(app_mean.squeeze(0)),
                "app_std": torch.from_numpy(app_std.squeeze(0)),
            },
            str(tmp),
        )

    summary = {
        "stage": "6_revised_spatial_representation_shortcut_free",
        "subject": neuro["subject"],
        "token_source": args.token_source,
        "template_frozen_during_residual_training": True,
        "z_global_cond_in_residual_head": False,
        "best_epoch_frozen_template": best_a_ep,
        "backbone_checkpoint_sha256": backbone_ckpt_sha,
        "use_extra_appearance_subspace": use_extra_subspace,
        "dino_dim": dino_dim,
        "extra_dim": extra_dim,
        "out_dim": out_dim,
        "adapter_partition_meta": ad_part_meta,
        "true_dinov2_probe_audit": dino_probe_audit,
        "active_probe_audit": active_probe_audit,
        "loss_weights": {
            "lambda_dino": LAM_DINO,
            "lambda_residual": LAM_RES,
            "lambda_appearance_family_norm": LAM_APP,
            "lambda_category_masked_bce": LAM_CAT,
        },
        "best_epoch_model_b": best_b_ep,
        "corruption_stats": corruption_stats,
        "aggregation_order": "identical_per_trial_predict_then_average",
        "val_holdout_image_ids": val_h_ids,
        "val_avg_image_ids": avg_ids,
        "single_trial_primary": {
            "model_a_frozen_semantic_template": _strip_private(ev_1tr_a),
            "model_b_token_only_residual": _strip_private(ev_1tr_b),
            "control_b_shuffled_ubm": _strip_private(ev_1tr_s),
            "unexplained_residual_r2_proposed": unexp_1tr_b,
            "unexplained_residual_r2_shuffled": unexp_1tr_s,
            "paired_95ci_dino_b_minus_a": ci_1tr_dino_ba,
            "paired_95ci_dino_b_minus_shuf": ci_1tr_dino_bs,
            "paired_95ci_appearance_b_minus_a": ci_1tr_app_ba,
            "paired_95ci_appearance_b_minus_shuf": ci_1tr_app_bs,
            "paired_95ci_category_loc_b_minus_a": ci_1tr_cat_ba,
        },
        "averaged_secondary": {
            "model_a_frozen_semantic_template": _strip_private(ev_avg_a),
            "model_b_token_only_residual": _strip_private(ev_avg_b),
            "control_b_shuffled_ubm": _strip_private(ev_avg_s),
            "unexplained_residual_r2_proposed": unexp_avg_b,
            "unexplained_residual_r2_shuffled": unexp_avg_s,
            "paired_95ci_dino_b_minus_a": ci_avg_dino_ba,
            "paired_95ci_appearance_b_minus_a": ci_avg_app_ba,
            "paired_95ci_appearance_b_minus_shuf": ci_avg_app_bs,
            "paired_95ci_category_loc_b_minus_a": ci_avg_cat_ba,
        },
        "wall_time_s": time.perf_counter() - t0,
    }
    res_path = args.output_dir / "s6_rev_spatial_results.json"
    with atomic_path(res_path) as tmp:
        tmp.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[S6-Rev] Saved decoupled spatial artifact + results -> {res_path}", flush=True)


if __name__ == "__main__":
    main()
