#!/usr/bin/env python3
"""Focused Reconstruction Pipeline Audit (Section 1).

Diagnoses image identity, alignment, and visual degradation across EVERY interface on a
fixed cohort of 8-16 held-out images with ONE fixed seed:
  1. Verifies neural, annotation, visual, and VAE tensor SHA-256 hashes.
  2. Directly verifies the imported ATM CLIP embedding bank (`--atm-train-pt`) against
     freshly extracted `IPAdapterSDXLGenerator.encode_clip_vith()` embeddings for the
     EXACT same `image_id`s (cosine, norm ratio, Top-1 self-retrieval — never length alone!).
  3. Measures exact cosine / norm / retrieval diagnostics at every link:
     - True native CLIP vs ATM CLIP
     - True DINOv2 -> semantic adapter -> CLIP
     - EEG (1-trial & avg) -> DINOv2 -> semantic adapter (`match_norm=True` vs `False`) -> CLIP
     - True VAE latent vs `SpatialLatentAdapter(true_4x4)` vs `SpatialLatentAdapter(eeg_4x4)`
  4. Renders a single-seed visual comparison grid across ALL conditioning interfaces:
     - Ground Truth
     - True Native CLIP
     - True DINOv2 -> Semantic Adapter
     - True Native CLIP + True VAE Latent (direct latent img2img, no round-trip)
     - True Sem + True Spatial Adapter (direct latent, no round-trip)
     - True Sem + True Spatial Adapter (legacy VAE decode->PIL->re-encode round-trip)
     - Hybrid Spatial Oracle (EEG Avg Sem + True Spatial)
     - EEG Avg Semantic Only (`match_norm=True` and `match_norm=False`)
     - EEG Avg Sem + Spatial (direct latent)
     - EEG 1-Trial Semantic Only & 1-Trial Sem + Spatial
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mindseye.cache import atomic_path
from mindseye.datasets.recordings import RecordingManifest
from mindseye.generation.rae_backend import read_stimulus
from mindseye.stage4_gen import (
    IPAdapterSDXLGenerator,
    correspondence_metrics,
    render_comparison_grid,
)
from mindseye.stage5_eval import average_predictions_by_stimulus
from mindseye.stage5_gen import (
    LoadedImageOnlyAdapter,
    encode_independent_convnext,
    partition_adapter_images,
)
from mindseye.stage5_targets import extract_meta_dinov2_targets
from mindseye.stage5_ubm import load_stage5_artifact, predict_stage5
from mindseye.stage6_protocol import (
    compute_backbone_checkpoint_identity,
    verify_tensor_cache_sha256,
)
from mindseye.stage6_revised_spatial import (
    LoadedEnhancedSpatialArtifact,
    evaluate_appearance_by_family,
    extract_appearance_4x4,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Focused visual & interface audit of MindEye reconstruction pipeline")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--neuro-cache-json", type=Path, required=True)
    p.add_argument("--semantic-artifact-dir", type=Path, required=True)
    p.add_argument("--semantic-adapter-dir", type=Path, required=True)
    p.add_argument("--spatial-artifact-dir", type=Path, required=True)
    p.add_argument("--visual-cache", type=Path, required=True)
    p.add_argument("--annotations-json", type=Path, required=True)
    p.add_argument("--vae-cache-dir", type=Path, required=True)
    p.add_argument("--atm-train-pt", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--n-cohort", type=int, default=12)
    p.add_argument("--n-atm-verify", type=int, default=128)
    p.add_argument("--img2img-strength", type=float, default=0.72)
    p.add_argument("--num-inference-steps", type=int, default=4)
    p.add_argument("--seed", type=int, default=20260501)
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


@torch.no_grad()
def _encode_dinov2_l16_global(images: list[Image.Image], device: str) -> torch.Tensor:
    from torchvision import transforms
    from transformers import AutoImageProcessor, Dinov2Model

    mid = "facebook/dinov2-large"
    proc = AutoImageProcessor.from_pretrained(mid, do_rescale=False)
    model = Dinov2Model.from_pretrained(mid).to(device).eval()
    to_t = transforms.ToTensor()
    feats = []
    for i in range(0, len(images), 32):
        batch = [to_t(im.convert("RGB")).float() for im in images[i : i + 32]]
        inp = proc(images=batch, return_tensors="pt").to(device)
        hs = model(**inp, output_hidden_states=True).hidden_states[16].float()
        feats.append(hs.mean(dim=1).cpu())
    del model
    torch.cuda.empty_cache()
    return torch.cat(feats, dim=0)


def _strip_private(d: dict[str, Any]) -> dict[str, Any]:
    return {k: (_strip_private(v) if isinstance(v, dict) else v) for k, v in d.items() if not k.startswith("_")}


def _verify_atm_clip_bank(
    atm_train_pt: Path,
    all_manifest_image_ids: list[str],
    image_map: dict[str, str],
    gen: IPAdapterSDXLGenerator,
    *,
    sample_ids: list[str],
    cohort_ids: list[str],
    seed: int,
) -> dict[str, Any]:
    """Verify imported ATM CLIP bank against freshly extracted ViT-H-14 embeddings on EXACT image IDs."""
    atm_bank = torch.load(atm_train_pt, map_location="cpu", weights_only=False)
    if not isinstance(atm_bank, dict) or "img_features" not in atm_bank:
        return {"verified": False, "error": f"Unexpected ATM bank format: keys={list(atm_bank.keys()) if isinstance(atm_bank, dict) else type(atm_bank)}"}
    clip_bank = atm_bank["img_features"].float()
    bank_keys = list(atm_bank.keys())
    len_match = len(clip_bank) == len(all_manifest_image_ids)
    if not len_match:
        return {
            "verified": False,
            "length_match": False,
            "atm_len": int(len(clip_bank)),
            "manifest_len": int(len(all_manifest_image_ids)),
            "bank_keys": bank_keys,
        }

    id_to_row = {iid: i for i, iid in enumerate(all_manifest_image_ids)}
    rng = np.random.default_rng(seed)
    chosen_sample = [iid for iid in sample_ids if iid in id_to_row and iid in image_map]
    if len(chosen_sample) > 128:
        pick = rng.choice(len(chosen_sample), size=128, replace=False)
        chosen_sample = [chosen_sample[i] for i in sorted(pick.tolist())]

    def _audit_subset(ids: list[str]) -> dict[str, Any]:
        imgs = [read_stimulus(Path(image_map[iid]))[0].convert("RGB") for iid in ids]
        fresh = gen.encode_clip_vith(imgs)  # raw unnormalized (N, 1024)
        bank = torch.stack([clip_bank[id_to_row[iid]] for iid in ids], dim=0)
        fresh_u = F.normalize(fresh, dim=-1)
        bank_u = F.normalize(bank, dim=-1)
        sim = (bank_u @ fresh_u.T).numpy()
        diag = np.diag(sim)
        off_mask = ~np.eye(len(ids), dtype=bool)
        top1 = float((sim.argmax(axis=1) == np.arange(len(ids))).mean())
        mismatched = [
            {"image_id": ids[i], "diag_cos": float(diag[i]), "best_match_id": ids[int(sim[i].argmax())], "best_cos": float(sim[i].max())}
            for i in range(len(ids))
            if int(sim[i].argmax()) != i or float(diag[i]) < 0.90
        ]
        return {
            "n_checked": len(ids),
            "diag_cosine_mean": float(diag.mean()),
            "diag_cosine_min": float(diag.min()),
            "diag_cosine_max": float(diag.max()),
            "off_diag_cosine_mean": float(sim[off_mask].mean()) if len(ids) > 1 else 0.0,
            "top1_self_match": top1,
            "bank_norm_mean": float(bank.norm(dim=-1).mean().item()),
            "fresh_norm_mean": float(fresh.norm(dim=-1).mean().item()),
            "n_mismatched_or_below_0.90": len(mismatched),
            "sample_mismatches": mismatched[:10],
        }

    sub_train_val = _audit_subset(chosen_sample)
    sub_cohort = _audit_subset([iid for iid in cohort_ids if iid in id_to_row and iid in image_map])
    # Also check if ATM bank stored explicit text/image paths or filenames
    meta_preview = {
        k: (str(type(v).__name__), len(v) if hasattr(v, "__len__") else None)
        for k, v in atm_bank.items()
    }
    return {
        "verified": bool(sub_train_val["top1_self_match"] >= 0.99 and sub_train_val["diag_cosine_mean"] >= 0.95),
        "length_match": len_match,
        "atm_len": int(len(clip_bank)),
        "manifest_len": int(len(all_manifest_image_ids)),
        "bank_keys_summary": meta_preview,
        "random_manifest_subset": sub_train_val,
        "fixed_cohort_subset": sub_cohort,
    }


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & SHA-256 verify ALL caches
    neuro = json.loads(args.neuro_cache_json.read_text())
    neuro_st_path = Path(neuro["safetensors_path"])
    neuro_sha = verify_tensor_cache_sha256(neuro_st_path, neuro.get("tensor_sha256"), label="neuro cache")
    neuro_st = load_file(str(neuro_st_path), device="cpu")
    pos_single = neuro_st["channel_positions_mni_m"].float()
    val_h_x = neuro_st["val_holdout_x"]
    val_m_x = neuro_st["val_multirep_x"]
    val_h_ids = [r["image_id"] for r in neuro["val_holdout_rows"]]
    val_m_ids = [r["image_id"] for r in neuro["val_multirep_rows"]]

    annot_meta = json.loads(args.annotations_json.read_text())
    annot_st_path = args.annotations_json.parent / annot_meta["tensor_file"]
    annot_sha = verify_tensor_cache_sha256(annot_st_path, annot_meta.get("tensor_sha256"), label="annotations cache")
    annot_st = load_file(str(annot_st_path), device="cpu")
    annot_idx = {iid: i for i, iid in enumerate(annot_meta["image_ids"])}
    app_all = annot_st["appearance_4x4"].numpy().astype(np.float32)

    vae_manifest_path = args.vae_cache_dir / "vae_latents_fp32_manifest.json"
    vae_st_path = args.vae_cache_dir / "vae_latents_fp32.safetensors"
    vae_meta = json.loads(vae_manifest_path.read_text())
    vae_sha = verify_tensor_cache_sha256(vae_st_path, vae_meta.get("tensor_sha256"), label="VAE latent cache")

    manifest = RecordingManifest.read(args.manifest)
    image_map: dict[str, str] = {}
    for tr in manifest.trials:
        if tr.image_id is not None and tr.image_path is not None:
            image_map.setdefault(tr.image_id, tr.image_path)
    all_manifest_image_ids = sorted(image_map.keys())

    # Extract / load integrity-verified Meta DINOv2-L16 global + 4x4 spatial targets
    all_ids = sorted(set(image_map) & set(annot_idx))
    raw_global, target_meta = extract_meta_dinov2_targets(
        image_map, all_ids, args.visual_cache, device=args.device, include_spatial=True
    )
    sp4_by_id = target_meta["_spatial_4x4"]

    # Load incumbent semantic UBM model and run fresh inference on val_holdout & val_multirep (NO stale token cache!)
    ubm_model, sem_scaler, sem_meta = load_stage5_artifact(args.semantic_artifact_dir, device=args.device)
    backbone_sha = compute_backbone_checkpoint_identity(args.semantic_artifact_dir)
    vh_sem_std, vh_sem_nat = predict_stage5(
        ubm_model, sem_scaler, val_h_x, pos_single.unsqueeze(0).expand(len(val_h_x), -1, -1), batch_size=128, device=device
    )
    vm_sem_std, vm_sem_nat = predict_stage5(
        ubm_model, sem_scaler, val_m_x, pos_single.unsqueeze(0).expand(len(val_m_x), -1, -1), batch_size=128, device=device
    )
    avg_sem_nat_all, avg_sem_ids, avg_counts = average_predictions_by_stimulus(vm_sem_nat, val_m_ids)
    avg_sem_std_all, avg_sem_ids2, _ = average_predictions_by_stimulus(vm_sem_std, val_m_ids)
    assert avg_sem_ids == avg_sem_ids2

    # Select fixed deterministic cohort of N unique held-out images (same first-unique ordering as Stage 6)
    avg_pos = {iid: idx for idx, iid in enumerate(avg_sem_ids)}
    vh_seen: set[str] = set()
    vh_sel_idx: list[int] = []
    avg_sel_idx: list[int] = []
    cohort_ids: list[str] = []
    for idx, iid in enumerate(val_h_ids):
        if iid not in vh_seen and iid in avg_pos and iid in image_map and iid in sp4_by_id:
            vh_seen.add(iid)
            vh_sel_idx.append(idx)
            avg_sel_idx.append(avg_pos[iid])
            cohort_ids.append(iid)
            if len(cohort_ids) >= args.n_cohort:
                break

    # Extract fresh UBM tokens for the exact cohort trials (1-trial + multirep trials)
    @torch.no_grad()
    def _tokens_for(x_sub: torch.Tensor) -> torch.Tensor:
        ubm_model.eval()
        xb = x_sub.to(device, dtype=torch.float32)
        pb = pos_single.unsqueeze(0).expand(len(xb), -1, -1).to(device, dtype=torch.float32)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            tok = ubm_model.backbone(x=xb, channel_positions=pb)
            if tok.ndim > 3:
                tok = tok.reshape(tok.shape[0], -1, tok.shape[-1])
        return tok.float().cpu()

    vh_cohort_tok = _tokens_for(val_h_x[vh_sel_idx])
    # Collect all multirep trial indices for each cohort image to compute averaged spatial prediction identically
    vm_idx_by_id: dict[str, list[int]] = {}
    for idx, iid in enumerate(val_m_ids):
        if iid in set(cohort_ids):
            vm_idx_by_id.setdefault(iid, []).append(idx)

    del ubm_model
    torch.cuda.empty_cache()

    # Load semantic adapter & spatial artifact
    sem_adapter = LoadedImageOnlyAdapter(args.semantic_adapter_dir, device=args.device)
    sp_artifact = LoadedEnhancedSpatialArtifact(args.spatial_artifact_dir, device=args.device)
    extra_dim = int(sp_artifact.decoder.extra_dim)

    def _build_true_sp(ids: list[str]) -> np.ndarray:
        d4 = np.stack([sp4_by_id[i] for i in ids], axis=0).astype(np.float32)
        if extra_dim > 0:
            ap = np.stack([app_all[annot_idx[i]] for i in ids], axis=0).astype(np.float32)
            return np.concatenate([d4, ap], axis=-1)
        return d4

    # Predict 1-trial & averaged spatial latents for the exact cohort via LoadedEnhancedSpatialArtifact
    vh_cohort_sem = vh_sem_nat[vh_sel_idx]
    avg_cohort_sem = avg_sem_nat_all[avg_sel_idx]
    true_cohort_dino = np.stack([raw_global[iid] for iid in cohort_ids], axis=0).astype(np.float32)
    true_cohort_sp = _build_true_sp(cohort_ids)

    vh_cohort_sp_pred = sp_artifact.predict_enhanced_native(
        vh_cohort_tok, torch.from_numpy(vh_cohort_sem)
    ).cpu().numpy()
    sp_preds_path = args.spatial_artifact_dir / "spatial_predictions.safetensors"
    sp_res = json.loads((args.spatial_artifact_dir / "s6_rev_spatial_results.json").read_text())
    sp_preds = load_file(str(sp_preds_path), device="cpu")
    sp_avg_pos = {iid: i for i, iid in enumerate(sp_res["val_avg_image_ids"])}
    avg_cohort_sp_pred = sp_preds["val_avg_pred_b_native"].numpy()[[sp_avg_pos[iid] for iid in cohort_ids]]
    # Verify exact match between freshly computed vh_cohort_sp_pred and saved val_holdout_pred_b_native!
    saved_vh_sp_pred = sp_preds["val_holdout_pred_b_native"].numpy()[vh_sel_idx]
    saved_vh_sem = sp_preds["val_holdout_sem_native"].numpy()[vh_sel_idx]
    vh_sem_max_diff = float(np.abs(vh_cohort_sem - saved_vh_sem).max())
    vh_sp_max_diff = float(np.abs(vh_cohort_sp_pred - saved_vh_sp_pred).max())
    print(f"[Audit] Fresh vs Saved val_holdout alignment: sem_max_diff={vh_sem_max_diff:.2e}, sp_max_diff={vh_sp_max_diff:.2e}", flush=True)

    # 2. Load CLIP ViT-H-14 and verify imported ATM CLIP bank against freshly extracted CLIP ViT-H-14!
    gen = IPAdapterSDXLGenerator(device=args.device)
    gen.load_clip()

    gt_imgs = [read_stimulus(Path(image_map[iid]))[0].convert("RGB") for iid in cohort_ids]
    true_clip_raw = gen.encode_clip_vith(gt_imgs)  # (N, 1024) raw unnormalized
    true_clip_u = F.normalize(true_clip_raw, dim=-1)

    atm_audit: dict[str, Any] = {"skipped": True}
    if args.atm_train_pt is not None and args.atm_train_pt.is_file():
        print(f"[Audit] Verifying ATM CLIP bank {args.atm_train_pt} against fresh ViT-H-14 embeddings...", flush=True)
        reserved_ids = sorted(set(neuro.get("complete_reserved_image_ids", [])) | set(val_h_ids))
        ad_tr, ad_va, _ = partition_adapter_images(all_ids, reserved_ids, val_fraction=0.1, seed=20260501)
        atm_audit = _verify_atm_clip_bank(
            args.atm_train_pt,
            all_manifest_image_ids,
            image_map,
            gen,
            sample_ids=ad_tr[:64] + ad_va[:64],
            cohort_ids=cohort_ids,
            seed=args.seed,
        )
        print(
            f"[Audit:ATM] verified={atm_audit.get('verified')} | "
            f"rand_subset cos={atm_audit.get('random_manifest_subset', {}).get('diag_cosine_mean', 0):.4f} "
            f"(min={atm_audit.get('random_manifest_subset', {}).get('diag_cosine_min', 0):.4f}, "
            f"top1={atm_audit.get('random_manifest_subset', {}).get('top1_self_match', 0)*100:.1f}%) | "
            f"cohort cos={atm_audit.get('fixed_cohort_subset', {}).get('diag_cosine_mean', 0):.4f} "
            f"(top1={atm_audit.get('fixed_cohort_subset', {}).get('top1_self_match', 0)*100:.1f}%) | "
            f"bank_norm={atm_audit.get('random_manifest_subset', {}).get('bank_norm_mean', 0):.3f} vs "
            f"fresh_norm={atm_audit.get('random_manifest_subset', {}).get('fresh_norm_mean', 0):.3f}",
            flush=True,
        )

    # 3. Quantitative Interface Diagnostics across EVERY link in the semantic & spatial chains!
    true_dino_t = torch.from_numpy(true_cohort_dino)
    vh_sem_t = torch.from_numpy(vh_cohort_sem)
    avg_sem_t = torch.from_numpy(avg_cohort_sem)

    ip_true_dino_nomn = sem_adapter.predict_ip_adapter_embed(true_dino_t, match_norm=False)
    ip_true_dino_mn = sem_adapter.predict_ip_adapter_embed(true_dino_t, match_norm=True)
    ip_eeg_avg_mn = sem_adapter.predict_ip_adapter_embed(avg_sem_t, match_norm=True)
    ip_eeg_avg_nomn = sem_adapter.predict_ip_adapter_embed(avg_sem_t, match_norm=False)
    ip_eeg_1tr_mn = sem_adapter.predict_ip_adapter_embed(vh_sem_t, match_norm=True)
    ip_eeg_1tr_nomn = sem_adapter.predict_ip_adapter_embed(vh_sem_t, match_norm=False)

    # Centered DINOv2 diagnostics (using adapter's training-only tr_mean)
    tr_mean = sem_adapter.tr_mean.float()
    dino_true_c = true_dino_t - tr_mean
    dino_avg_c = avg_sem_t - tr_mean
    dino_1tr_c = vh_sem_t - tr_mean

    def _pair_diag(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
        cm = correspondence_metrics(a, b)
        return {
            "mean_cosine": cm["mean_cosine"],
            "mismatched_cosine": cm["mean_mismatched_cosine"],
            "margin": cm["matched_minus_mismatched"],
            "pairwise_id": cm["pairwise_identification"],
            "a_norm_mean": float(a.norm(dim=-1).mean().item()),
            "b_norm_mean": float(b.norm(dim=-1).mean().item()),
        }

    # Also compute full-val-holdout & full-val-multirep semantic diagnostics (not just 12 images!)
    all_vh_true_dino = torch.from_numpy(np.stack([raw_global[i] for i in val_h_ids], axis=0).astype(np.float32))
    all_avg_true_dino = torch.from_numpy(np.stack([raw_global[i] for i in avg_sem_ids], axis=0).astype(np.float32))
    all_vh_pred_dino = torch.from_numpy(vh_sem_nat)
    all_avg_pred_dino = torch.from_numpy(avg_sem_nat_all)

    # Full-cohort CLIP adapter diagnostics comparing match_norm=True vs False against adapter(true_dino)!
    full_avg_true_clip_proxy = sem_adapter.predict_unit_clip(all_avg_true_dino, match_norm=False)
    full_avg_eeg_clip_mn = sem_adapter.predict_unit_clip(all_avg_pred_dino, match_norm=True)
    full_avg_eeg_clip_nomn = sem_adapter.predict_unit_clip(all_avg_pred_dino, match_norm=False)

    interface_diag = {
        "cohort_dino_centered": {
            "eeg_avg_vs_true_dino": _pair_diag(dino_avg_c, dino_true_c),
            "eeg_1tr_vs_true_dino": _pair_diag(dino_1tr_c, dino_true_c),
            "adapter_tr_centered_norm": float(sem_adapter.tr_centered_norm),
            "true_dino_centered_norm": float(dino_true_c.norm(dim=-1).mean().item()),
            "eeg_avg_centered_norm": float(dino_avg_c.norm(dim=-1).mean().item()),
            "eeg_1tr_centered_norm": float(dino_1tr_c.norm(dim=-1).mean().item()),
        },
        "cohort_clip_vs_true_native_clip": {
            "true_dino_adapter_nomn": _pair_diag(ip_true_dino_nomn, true_clip_raw),
            "true_dino_adapter_mn": _pair_diag(ip_true_dino_mn, true_clip_raw),
            "eeg_avg_adapter_mn": _pair_diag(ip_eeg_avg_mn, true_clip_raw),
            "eeg_avg_adapter_nomn": _pair_diag(ip_eeg_avg_nomn, true_clip_raw),
            "eeg_1tr_adapter_mn": _pair_diag(ip_eeg_1tr_mn, true_clip_raw),
            "eeg_1tr_adapter_nomn": _pair_diag(ip_eeg_1tr_nomn, true_clip_raw),
        },
        "full_val_dino_centered_norms": {
            "n_val_holdout": len(val_h_ids),
            "n_val_avg_unique": len(avg_sem_ids),
            "true_centered_norm": float((all_avg_true_dino - tr_mean).norm(dim=-1).mean().item()),
            "eeg_1tr_centered_norm": float((all_vh_pred_dino - tr_mean).norm(dim=-1).mean().item()),
            "eeg_avg_centered_norm": float((all_avg_pred_dino - tr_mean).norm(dim=-1).mean().item()),
            "eeg_1tr_centered_cos": float(F.cosine_similarity(all_vh_pred_dino - tr_mean, all_vh_true_dino - tr_mean, dim=-1).mean().item()),
            "eeg_avg_centered_cos": float(F.cosine_similarity(all_avg_pred_dino - tr_mean, all_avg_true_dino - tr_mean, dim=-1).mean().item()),
            "full_avg_adapter_clip_mn_vs_true_proxy_cos": float(F.cosine_similarity(full_avg_eeg_clip_mn, full_avg_true_clip_proxy, dim=-1).mean().item()),
            "full_avg_adapter_clip_nomn_vs_true_proxy_cos": float(F.cosine_similarity(full_avg_eeg_clip_nomn, full_avg_true_clip_proxy, dim=-1).mean().item()),
            "full_avg_adapter_clip_mn_pair": correspondence_metrics(full_avg_eeg_clip_mn, full_avg_true_clip_proxy)["pairwise_identification"],
            "full_avg_adapter_clip_nomn_pair": correspondence_metrics(full_avg_eeg_clip_nomn, full_avg_true_clip_proxy)["pairwise_identification"],
        },
    }
    print(
        "[Audit:Interface] Cohort CLIP vs True Native CLIP:\n"
        f"  TrueDINO->Adapter (nomn): cos={interface_diag['cohort_clip_vs_true_native_clip']['true_dino_adapter_nomn']['mean_cosine']:.4f} "
        f"pair={interface_diag['cohort_clip_vs_true_native_clip']['true_dino_adapter_nomn']['pairwise_id']*100:.1f}%\n"
        f"  EEG Avg->Adapter  (mn=T): cos={interface_diag['cohort_clip_vs_true_native_clip']['eeg_avg_adapter_mn']['mean_cosine']:.4f} "
        f"pair={interface_diag['cohort_clip_vs_true_native_clip']['eeg_avg_adapter_mn']['pairwise_id']*100:.1f}%\n"
        f"  EEG Avg->Adapter  (mn=F): cos={interface_diag['cohort_clip_vs_true_native_clip']['eeg_avg_adapter_nomn']['mean_cosine']:.4f} "
        f"pair={interface_diag['cohort_clip_vs_true_native_clip']['eeg_avg_adapter_nomn']['pairwise_id']*100:.1f}%\n"
        f"  EEG 1tr->Adapter  (mn=T): cos={interface_diag['cohort_clip_vs_true_native_clip']['eeg_1tr_adapter_mn']['mean_cosine']:.4f} "
        f"pair={interface_diag['cohort_clip_vs_true_native_clip']['eeg_1tr_adapter_mn']['pairwise_id']*100:.1f}%\n"
        f"  Centered DINO norms: true={interface_diag['full_val_dino_centered_norms']['true_centered_norm']:.3f} | "
        f"eeg_avg={interface_diag['full_val_dino_centered_norms']['eeg_avg_centered_norm']:.3f} | "
        f"eeg_1tr={interface_diag['full_val_dino_centered_norms']['eeg_1tr_centered_norm']:.3f} | "
        f"eeg_avg_cos={interface_diag['full_val_dino_centered_norms']['eeg_avg_centered_cos']:.4f}",
        flush=True,
    )

    # 4. Encode TRUE fp32 SDXL VAE latents for the 12 cohort images (so we can compare true VAE vs SpatialLatentAdapter!)
    gen.load_generator()
    vae = gen.pipe.vae
    orig_vae_dtype = vae.dtype
    vae.to(torch.float32)
    true_vae_lats = []
    with torch.inference_mode():
        for im in gt_imgs:
            im512 = im.convert("RGB").resize((512, 512), Image.Resampling.BICUBIC)
            arr = np.asarray(im512, dtype=np.float32) / 127.5 - 1.0
            xb = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.float32)
            lat = vae.encode(xb).latent_dist.mean * float(vae.config.scaling_factor)
            true_vae_lats.append(lat.cpu())
    vae.to(orig_vae_dtype)
    true_vae_lats_t = torch.cat(true_vae_lats, dim=0)  # (N, 4, 64, 64)

    # Compare predicted SDXL VAE latents vs true VAE latents
    pred_lat_true_sp = sp_artifact.predict_sdxl_latent(torch.from_numpy(true_cohort_sp)).cpu()
    pred_lat_eeg_avg = sp_artifact.predict_sdxl_latent(torch.from_numpy(avg_cohort_sp_pred)).cpu()
    pred_lat_eeg_1tr = sp_artifact.predict_sdxl_latent(torch.from_numpy(vh_cohort_sp_pred)).cpu()

    def _lat_stats(pred: torch.Tensor, true: torch.Tensor) -> dict[str, float]:
        mse = float(F.mse_loss(pred, true).item())
        var_true = float(((true - true.mean(dim=0, keepdim=True)) ** 2).mean().item())
        r2 = 1.0 - mse / max(var_true, 1e-8)
        cos = float(F.cosine_similarity(pred.flatten(1), true.flatten(1), dim=-1).mean().item())
        return {
            "mse": mse,
            "r2": r2,
            "cosine": cos,
            "pred_std": float(pred.std().item()),
            "true_std": float(true.std().item()),
            "std_ratio": float(pred.std().item() / max(true.std().item(), 1e-8)),
        }

    latent_diag = {
        "true_4x4_spatial_adapter_vs_true_vae": _lat_stats(pred_lat_true_sp, true_vae_lats_t),
        "eeg_avg_spatial_adapter_vs_true_vae": _lat_stats(pred_lat_eeg_avg, true_vae_lats_t),
        "eeg_1tr_spatial_adapter_vs_true_vae": _lat_stats(pred_lat_eeg_1tr, true_vae_lats_t),
    }
    print(
        f"[Audit:Latent] SpatialLatentAdapter vs True VAE Latent:\n"
        f"  True 4x4 -> Adapter: R2={latent_diag['true_4x4_spatial_adapter_vs_true_vae']['r2']:.3f} "
        f"cos={latent_diag['true_4x4_spatial_adapter_vs_true_vae']['cosine']:.3f} "
        f"std_ratio={latent_diag['true_4x4_spatial_adapter_vs_true_vae']['std_ratio']:.3f}\n"
        f"  EEG Avg  -> Adapter: R2={latent_diag['eeg_avg_spatial_adapter_vs_true_vae']['r2']:.3f} "
        f"cos={latent_diag['eeg_avg_spatial_adapter_vs_true_vae']['cosine']:.3f} "
        f"std_ratio={latent_diag['eeg_avg_spatial_adapter_vs_true_vae']['std_ratio']:.3f}",
        flush=True,
    )

    # 5. Generate ALL diagnostic visual conditions on ONE FIXED SEED!
    from diffusers import AutoPipelineForImage2Image

    legacy_i2i = AutoPipelineForImage2Image.from_pipe(gen.pipe)
    legacy_i2i.set_progress_bar_config(disable=True)

    conditions: list[tuple[str, str]] = [
        ("gt", "Ground Truth"),
        ("true_native_clip", "1. True Native CLIP"),
        ("true_dino_adapter", "2. True DINOv2 -> Adapter"),
        ("true_clip_plus_true_vae", "3a. True CLIP + True VAE (Direct)"),
        ("true_sem_plus_true_sp_direct", "3b. True Sem + True Spatial (Direct)"),
        ("true_sem_plus_true_sp_legacy_rt", "3c. True Sem + True Spatial (Legacy RT)"),
        ("hybrid_spatial_oracle", "4. Hybrid Spatial Oracle (EEG Sem + True Sp)"),
        ("eeg_avg_sem_mn", "5a. EEG Avg Sem (match_norm=T)"),
        ("eeg_avg_sem_nomn", "5b. EEG Avg Sem (match_norm=F)"),
        ("eeg_avg_sem_plus_sp", "5c. EEG Avg Sem + Spatial (Direct)"),
        ("eeg_1tr_sem_mn", "6a. EEG 1-Trial Sem (match_norm=T)"),
        ("eeg_1tr_sem_plus_sp", "6b. EEG 1-Trial Sem + Spatial (Direct)"),
    ]
    imgs_by_cond: dict[str, list[Image.Image]] = {k: [] for k, _ in conditions}
    imgs_by_cond["gt"] = gt_imgs

    fixed_seed = int(args.seed)
    steps = int(args.num_inference_steps)
    strength = float(args.img2img_strength)

    t_gen = time.perf_counter()
    for i in range(len(cohort_ids)):
        imgs_by_cond["true_native_clip"].append(
            gen.generate(true_clip_raw[i], seed=fixed_seed, num_inference_steps=steps, ip_adapter_scale=1.0)
        )
        imgs_by_cond["true_dino_adapter"].append(
            gen.generate(ip_true_dino_nomn[i], seed=fixed_seed, num_inference_steps=steps, ip_adapter_scale=1.0)
        )
        imgs_by_cond["true_clip_plus_true_vae"].append(
            gen.generate_from_latent(
                true_clip_raw[i], true_vae_lats_t[i], seed=fixed_seed, strength=strength, num_inference_steps=steps
            )
        )
        imgs_by_cond["true_sem_plus_true_sp_direct"].append(
            gen.generate_from_latent(
                ip_true_dino_nomn[i], pred_lat_true_sp[i], seed=fixed_seed, strength=strength, num_inference_steps=steps
            )
        )
        # Legacy round-trip comparison (fp32 decode -> PIL uint8 -> fp16 i2i encode/decode!)
        init_pil_rt = gen.decode_latent_fp32(pred_lat_true_sp[i])
        pe_rt = ip_true_dino_nomn[i].to(device=device, dtype=gen.dtype).reshape(1, 1, 1024)
        legacy_i2i.set_ip_adapter_scale(1.0)
        g_rt = torch.Generator(device=device).manual_seed(fixed_seed)
        imgs_by_cond["true_sem_plus_true_sp_legacy_rt"].append(
            legacy_i2i(
                prompt="",
                image=init_pil_rt,
                strength=strength,
                ip_adapter_image_embeds=[pe_rt],
                num_inference_steps=steps,
                guidance_scale=0.0,
                generator=g_rt,
            ).images[0]
        )
        imgs_by_cond["hybrid_spatial_oracle"].append(
            gen.generate_from_latent(
                ip_eeg_avg_mn[i], pred_lat_true_sp[i], seed=fixed_seed, strength=strength, num_inference_steps=steps
            )
        )
        imgs_by_cond["eeg_avg_sem_mn"].append(
            gen.generate(ip_eeg_avg_mn[i], seed=fixed_seed, num_inference_steps=steps, ip_adapter_scale=1.0)
        )
        imgs_by_cond["eeg_avg_sem_nomn"].append(
            gen.generate(ip_eeg_avg_nomn[i], seed=fixed_seed, num_inference_steps=steps, ip_adapter_scale=1.0)
        )
        imgs_by_cond["eeg_avg_sem_plus_sp"].append(
            gen.generate_from_latent(
                ip_eeg_avg_mn[i], pred_lat_eeg_avg[i], seed=fixed_seed, strength=strength, num_inference_steps=steps
            )
        )
        imgs_by_cond["eeg_1tr_sem_mn"].append(
            gen.generate(ip_eeg_1tr_mn[i], seed=fixed_seed, num_inference_steps=steps, ip_adapter_scale=1.0)
        )
        imgs_by_cond["eeg_1tr_sem_plus_sp"].append(
            gen.generate_from_latent(
                ip_eeg_1tr_mn[i], pred_lat_eeg_1tr[i], seed=fixed_seed, strength=strength, num_inference_steps=steps
            )
        )
    print(f"[Audit:Gen] Generated {len(cohort_ids)} x {len(conditions)-1} images (1 fixed seed={fixed_seed}) in {time.perf_counter()-t_gen:.1f}s", flush=True)

    del legacy_i2i
    gen.pipe = None
    torch.cuda.empty_cache()

    # 6. Score every condition with CLIP ViT-H-14, DINOv2-L16, ConvNeXt-Base, and 4x4 spatial appearance!
    gt_conv = F.normalize(encode_independent_convnext(gt_imgs, device=args.device), dim=-1)
    gt_dino_ev = F.normalize(_encode_dinov2_l16_global(gt_imgs, device=args.device), dim=-1)
    gt_app4 = np.stack([extract_appearance_4x4(im) for im in gt_imgs], axis=0)

    metrics_by_cond: dict[str, Any] = {}
    row_subtitles: dict[str, str] = {"gt": f"N={len(cohort_ids)}, seed={fixed_seed}"}
    for key, label in conditions:
        if key == "gt":
            continue
        imgs = imgs_by_cond[key]
        c_clip = correspondence_metrics(F.normalize(gen.encode_clip_vith(imgs), dim=-1), true_clip_u)
        c_conv = correspondence_metrics(F.normalize(encode_independent_convnext(imgs, device=args.device), dim=-1), gt_conv)
        c_dino = correspondence_metrics(F.normalize(_encode_dinov2_l16_global(imgs, device=args.device), dim=-1), gt_dino_ev)
        gen_app4 = np.stack([extract_appearance_4x4(im) for im in imgs], axis=0)
        app_ev = evaluate_appearance_by_family(gen_app4, gt_app4, return_per_image=False)
        metrics_by_cond[key] = {
            "label": label,
            "clip_vith": c_clip,
            "dinov2_l16": c_dino,
            "convnext_base": c_conv,
            "appearance_4x4": _strip_private(app_ev),
        }
        row_subtitles[key] = (
            f"CLIP {c_clip['pairwise_identification']*100:.0f}% (cos {c_clip['mean_cosine']:.2f}) | "
            f"CNX {c_conv['pairwise_identification']*100:.0f}% | AppR {app_ev['macro_residual_per_image_r']:.2f}"
        )
        print(
            f"[Audit:Eval] {label:44s} | "
            f"CLIP={c_clip['pairwise_identification']*100:5.1f}% (cos={c_clip['mean_cosine']:.3f}) | "
            f"DINO={c_dino['pairwise_identification']*100:5.1f}% | "
            f"CNX={c_conv['pairwise_identification']*100:5.1f}% | "
            f"AppResR={app_ev['macro_residual_per_image_r']:.3f}",
            flush=True,
        )

    grid_path = args.output_dir / "audit-reconstruction-grid.png"
    col_labels = [iid.split("_")[0][:14] for iid in cohort_ids]
    render_comparison_grid(
        conditions,
        imgs_by_cond,
        col_labels,
        out_path=grid_path,
        title=f"MindEye Reconstruction Audit (N={len(cohort_ids)}, fixed seed={fixed_seed}, strength={strength})",
        row_subtitles=row_subtitles,
        cell_size=192,
    )
    print(f"[Audit] Saved diagnostic comparison grid -> {grid_path}", flush=True)

    report = {
        "stage": "reconstruction_audit",
        "fixed_seed": fixed_seed,
        "n_cohort": len(cohort_ids),
        "cohort_image_ids": cohort_ids,
        "img2img_strength": strength,
        "num_inference_steps": steps,
        "verified_hashes": {
            "neuro_cache_sha256": neuro_sha,
            "annotations_sha256": annot_sha,
            "vae_cache_sha256": vae_sha,
            "backbone_checkpoint_sha256": backbone_sha,
            "fresh_vs_saved_vh_sem_max_diff": vh_sem_max_diff,
            "fresh_vs_saved_vh_sp_max_diff": vh_sp_max_diff,
        },
        "atm_clip_bank_audit": atm_audit,
        "interface_diagnostics": interface_diag,
        "latent_diagnostics": latent_diag,
        "generation_metrics": metrics_by_cond,
        "grid_path": str(grid_path),
        "wall_time_s": time.perf_counter() - t0,
    }
    out_json = args.output_dir / "reconstruction_audit.json"
    with atomic_path(out_json) as tmp:
        tmp.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[Audit] Saved audit report -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
