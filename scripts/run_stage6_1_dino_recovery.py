#!/usr/bin/env python3
"""Stage 6.1 — Canonical DINO Representation Recovery (Runs A, A0, B, C, D).

Strictly enforces the canonical architecture:
    EEG -> UBM -> DINOv2 representation -> frozen image decoder -> image

Sequential experiment:
  - Run A:       Reproduce historical incumbent Stage 5 LP-LoRA checkpoint.
  - Run A0:      Split-matched incumbent-loss control (`ClipLoss(norm_kind="y", temp=False)`)
                 trained strictly on `train_fit`, checkpoint selected strictly on `dev_select`.
  - Run B_clean: Training-only DINO-space diagonal affine calibration fitted strictly on
                 Run A0's genuinely unseen `dev_calib` predictions (zero eval/selection leakage).
  - Run B_hist:  Historical comparator fitting affine calibration on Run A's `dev_calib`
                 (explicitly labeled `in_sample_on_historical_incumbent`).
  - Run C:       Retrain the EXACT same UBM LP-LoRA + AttentiveReadout on `train_fit` using
                 `CanonicalDINOLoss` (normalized contrastive + angular alignment + standardized
                 MSE in training-standardized DINO space, learnable bounded temperature),
                 checkpoint selected strictly on `dev_select`.
  - Run D:       Run C + genuinely held-out `dev_calib` DINO-space diagonal affine calibration.

Evaluates ALL runs on full `val_holdout` (single-trial) and `val_multirep` (averaged) galleries,
computes full DINO distribution diagnostics, exact-image + category-level retrieval, explicitly
ID-bound CLIP ViT-H-14 secondary metrics via frozen `stage5-adapter-v2`, auxiliary category support
audits (`face` disabled), paired image-level bootstrap 95% CIs, shuffled & train-mean controls,
and 3-seed (`20260501, 20260502, 20260503`) canonical image generation on the 12-image audit cohort.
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
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.numpy import load_file as load_safetensors_np
from safetensors.torch import load_file as load_safetensors_pt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mindseye.cache import atomic_path, digest, sha256_file
from mindseye.datasets.recordings import RecordingManifest
from mindseye.generation.rae_backend import read_stimulus
from mindseye.stage4_gen import IPAdapterSDXLGenerator, correspondence_metrics, render_comparison_grid
from mindseye.stage5_eval import average_predictions_by_stimulus
from mindseye.stage5_gen import (
    LoadedImageOnlyAdapter,
    encode_independent_convnext,
    paired_bootstrap_ci,
    spatial_appearance_metrics,
)
from mindseye.stage5_targets import extract_meta_dinov2_targets
from mindseye.stage5_ubm import (
    PRESETS,
    ClipLoss,
    TargetStandardScaler,
    UBMDownstreamModel,
    UniqueStimulusBatchSampler,
    build_optimizer_and_scheduler,
    load_stage5_artifact,
    predict_stage5,
    save_stage5_artifact,
)
from mindseye.stage6_1_dino import (
    BoundFeatureBank,
    CanonicalDINODecoder,
    CanonicalDINOLoss,
    DINOSpaceAffineCalibrator,
    evaluate_dino_retrieval_full,
    parse_things_category,
    partition_development_images_disjoint,
    save_preview_jpeg,
)
from mindseye.stage6_protocol import (
    build_compatibility_manifest,
    compute_backbone_checkpoint_identity,
    verify_tensor_cache_sha256,
)
from mindseye.stage6_revised_spatial import (
    evaluate_appearance_by_family,
    extract_appearance_4x4,
    select_supported_categories,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 6.1 Canonical DINO Representation Recovery")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--neuro-cache-json", type=Path, required=True)
    p.add_argument("--incumbent-artifact-dir", type=Path, required=True)
    p.add_argument("--semantic-adapter-dir", type=Path, required=True)
    p.add_argument("--visual-cache", type=Path, required=True)
    p.add_argument("--annotations-json", type=Path, required=True)
    p.add_argument("--audit-json", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--preset", type=str, default="lplora-r8_no-agg_attentive", choices=sorted(PRESETS))
    p.add_argument("--adapt-lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--max-epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--lambda-contrastive", type=float, default=1.0)
    p.add_argument("--lambda-angular", type=float, default=1.0)
    p.add_argument("--lambda-regression", type=float, default=1.0)
    p.add_argument("--init-temperature", type=float, default=0.07)
    p.add_argument("--select-fraction", type=float, default=0.10)
    p.add_argument("--calib-fraction", type=float, default=0.10)
    p.add_argument("--split-seed", type=int, default=20260501)
    p.add_argument("--train-seed", type=int, default=33)
    p.add_argument("--gen-seeds", type=int, nargs="+", default=[20260501, 20260502, 20260503])
    p.add_argument("--n-cohort", type=int, default=12)
    p.add_argument("--num-inference-steps", type=int, default=4)
    p.add_argument("--reuse-checkpoints", action="store_true")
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


@torch.no_grad()
def _predict_scaled(
    model: UBMDownstreamModel,
    x: torch.Tensor,
    pos_single: torch.Tensor,
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    model.eval()
    preds = []
    for i in range(0, len(x), batch_size):
        xb = x[i : i + batch_size].to(device, dtype=torch.float32)
        pb = pos_single.unsqueeze(0).expand(len(xb), -1, -1).to(device, dtype=torch.float32)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(xb, pb)
        preds.append(out.float().cpu().numpy())
    return np.concatenate(preds, axis=0).astype(np.float32)


def _train_canonical_ubm_run(
    *,
    run_name: str,
    loss_mode: str,
    train_fit_x: torch.Tensor,
    train_fit_ids: list[str],
    dev_sel_x: torch.Tensor,
    dev_sel_ids: list[str],
    pos_single: torch.Tensor,
    raw_targets: dict[str, np.ndarray],
    image_to_category: dict[str, str],
    artifact_dir: Path,
    args: argparse.Namespace,
    neuro_meta: dict[str, Any],
    target_meta: dict[str, Any],
    canonical_decoder: CanonicalDINODecoder,
    decoder_sha_before: str,
) -> tuple[UBMDownstreamModel, TargetStandardScaler, dict[str, Any]]:
    """Train one canonical UBM->DINO LP-LoRA run strictly on `train_fit`, selecting strictly on `dev_select`."""
    device = torch.device(args.device)
    if args.reuse_checkpoints and (artifact_dir / "metadata.json").is_file() and (artifact_dir / "readout.safetensors").is_file():
        print(f"[{run_name}] Reusing verified existing checkpoint under {artifact_dir}", flush=True)
        model, scaler, meta = load_stage5_artifact(artifact_dir, device=device)
        return model, scaler, meta

    torch.manual_seed(args.train_seed)
    np.random.seed(args.train_seed)

    train_y_raw = torch.from_numpy(np.stack([raw_targets[i] for i in train_fit_ids], axis=0))
    scaler = TargetStandardScaler.fit(train_y_raw)
    train_y_scaled = scaler.transform(train_y_raw)
    out_dim = int(train_y_raw.shape[1])

    sampler = UniqueStimulusBatchSampler(
        train_fit_ids, batch_size=args.batch_size, drop_last=True, seed=args.train_seed
    )
    model = UBMDownstreamModel.from_pretrained_ubm(
        preset=args.preset, size="base", revision="v0.1", out_dim=out_dim, num_heads=8
    ).to(device)

    if loss_mode == "incumbent_clip":
        loss_fn: nn.Module = ClipLoss(norm_kind="y", temperature=False, symmetric=False).to(device)
        loss_cfg: dict[str, Any] = {
            "loss_kind": "incumbent_clip_loss",
            "norm_kind": "y",
            "temperature": False,
            "symmetric": False,
        }
        selection_rule = "dev_select_std_pairwise_id"
    elif loss_mode == "canonical_dino":
        loss_fn = CanonicalDINOLoss(
            lambda_contrastive=args.lambda_contrastive,
            lambda_angular=args.lambda_angular,
            lambda_regression=args.lambda_regression,
            init_temperature=args.init_temperature,
            learnable_temperature=True,
            symmetric=True,
        ).to(device)
        loss_cfg = loss_fn.to_config()
        selection_rule = "dev_select_std_pairwise_id + 0.5 * dev_select_centered_cos"
    else:
        raise ValueError(f"Unknown loss_mode={loss_mode!r}")

    steps_per_epoch = len(sampler)
    optimizer, scheduler = build_optimizer_and_scheduler(
        model,
        args.preset,
        steps_per_epoch=steps_per_epoch,
        max_epochs=args.max_epochs,
        adapt_lr_override=args.adapt_lr,
    )
    extra_loss_params = [p for p in loss_fn.parameters() if p.requires_grad]
    loss_optimizer = (
        torch.optim.Adam(extra_loss_params, lr=1e-3, weight_decay=0.0) if extra_loss_params else None
    )

    preset_cfg = PRESETS[args.preset]
    unfreeze_epoch = preset_cfg["unfreeze_at_epoch"]
    history: list[dict[str, Any]] = []
    best_score = -1e9
    best_epoch = -1
    best_readout_sd = None
    best_backbone_sd = None
    epochs_no_imp = 0
    t_start = time.time()

    print(
        f"[{run_name}] START loss={loss_mode} train_fit={len(train_fit_ids)} ({len(set(train_fit_ids))} imgs) "
        f"dev_select={len(dev_sel_ids)} ({len(set(dev_sel_ids))} imgs) steps/ep={steps_per_epoch} "
        f"selection_rule={selection_rule}",
        flush=True,
    )

    for epoch in range(args.max_epochs):
        if unfreeze_epoch is not None and epoch == unfreeze_epoch:
            model.set_phase("adapt")
            print(f"[{run_name}] epoch={epoch} -> phase=adapt trainable={model.trainable_summary()}", flush=True)
        elif epoch == 0:
            model.set_phase("probe")
            print(f"[{run_name}] epoch={epoch} -> phase=probe trainable={model.trainable_summary()}", flush=True)

        model.train()
        sampler.set_epoch(epoch)
        t_ep = time.time()
        loss_sum = 0.0
        comp_sums: dict[str, float] = {}
        n_steps = 0

        for batch_indices in sampler:
            idx_t = torch.tensor(batch_indices, dtype=torch.long)
            xb = train_fit_x[idx_t].to(device, dtype=torch.float32)
            pb = pos_single.unsqueeze(0).expand(len(xb), -1, -1).to(device, dtype=torch.float32)
            yb = train_y_scaled[idx_t].to(device, dtype=torch.float32)

            optimizer.zero_grad(set_to_none=True)
            if loss_optimizer is not None:
                loss_optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pred = model(xb, pb)
            if isinstance(loss_fn, CanonicalDINOLoss):
                loss, comps = loss_fn(pred, yb, return_components=True)
                for ck, cv in comps.items():
                    comp_sums[ck] = comp_sums.get(ck, 0.0) + float(cv)
            else:
                loss = loss_fn(pred.float(), yb)

            loss.backward()
            if args.grad_clip > 0:
                all_train_params = [p for p in model.parameters() if p.requires_grad] + extra_loss_params
                torch.nn.utils.clip_grad_norm_(all_train_params, args.grad_clip)
            optimizer.step()
            if loss_optimizer is not None:
                loss_optimizer.step()
            scheduler.step()
            loss_sum += float(loss.item())
            n_steps += 1

        # Evaluate strictly on `dev_select` (NEVER `dev_calib` or `val_holdout`!)
        sel_scaled = _predict_scaled(model, dev_sel_x, pos_single, device, batch_size=128)
        sel_native = scaler.inverse_transform(torch.from_numpy(sel_scaled)).numpy()
        sel_ev = evaluate_dino_retrieval_full(
            sel_native,
            dev_sel_ids,
            raw_targets,
            image_to_category,
            scaler,
            regime="single_trial",
            seed=args.split_seed,
            return_per_image=False,
        )
        sel_pair = sel_ev["standardized_cosine_xy"]["exact_image"]["pairwise_identification"]
        sel_cen_cos = sel_ev["distribution"]["cosines"]["centered_mean"]
        sel_cen_ratio = sel_ev["distribution"]["norms"]["centered_ratio"]
        sel_r2 = sel_ev["distribution"]["regression_standardized"]["r2"]
        score = sel_pair if loss_mode == "incumbent_clip" else (sel_pair + 0.5 * sel_cen_cos)

        row: dict[str, Any] = {
            "epoch": epoch,
            "phase": model.phase,
            "train_loss": loss_sum / max(1, n_steps),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "dev_select_pair_xy": sel_pair,
            "dev_select_centered_cos": sel_cen_cos,
            "dev_select_centered_norm_ratio": sel_cen_ratio,
            "dev_select_std_r2": sel_r2,
            "selection_score": score,
            "elapsed_s": time.time() - t_ep,
        }
        if comp_sums:
            row["train_loss_components"] = {k: v / max(1, n_steps) for k, v in comp_sums.items()}
        history.append(row)

        temp_str = (
            f" T={row['train_loss_components']['temperature']:.4f}"
            if "train_loss_components" in row
            else ""
        )
        print(
            f"[{run_name} ep {epoch:02d} {model.phase:5s}] loss={row['train_loss']:.4f}{temp_str} "
            f"dev_sel_pair={sel_pair*100:.2f}% cen_cos={sel_cen_cos:.4f} norm_ratio={sel_cen_ratio:.3f} "
            f"std_R2={sel_r2:.4f} sel={score:.4f} ({row['elapsed_s']:.1f}s)",
            flush=True,
        )

        if score > best_score:
            best_score = score
            best_epoch = epoch
            epochs_no_imp = 0
            best_readout_sd = {k: v.detach().cpu().clone() for k, v in model.readout.state_dict().items()}
            best_backbone_sd = {
                k: v.detach().cpu().clone() for k, v in model.backbone.state_dict().items() if "lora_" in k
            }
        else:
            if unfreeze_epoch is None or epoch >= unfreeze_epoch:
                epochs_no_imp += 1
            if epochs_no_imp >= args.patience:
                print(
                    f"[{run_name}] Early stopping at ep {epoch} (best_ep={best_epoch}, best_sel={best_score:.4f})",
                    flush=True,
                )
                break

    assert best_readout_sd is not None and best_backbone_sd is not None
    model.readout.load_state_dict(best_readout_sd, strict=True)
    model.backbone.load_state_dict(best_backbone_sd, strict=False)
    model.eval()

    # Verify frozen canonical decoder parameter hash NEVER changed during EEG training!
    decoder_sha_after = canonical_decoder.parameter_sha256()
    if decoder_sha_after != decoder_sha_before:
        raise RuntimeError(
            f"Frozen canonical decoder hash changed during {run_name}: {decoder_sha_before} != {decoder_sha_after}"
        )

    metadata: dict[str, Any] = {
        "stage": "6.1",
        "run_name": run_name,
        "preset": args.preset,
        "preset_config": preset_cfg,
        "adapt_lr": float(args.adapt_lr),
        "batch_size": int(args.batch_size),
        "target": "meta_dinov2",
        "target_meta": {k: v for k, v in target_meta.items() if k not in {"image_ids", "stimulus_sha256"}},
        "out_dim": out_dim,
        "ubm_size": "base",
        "ubm_revision": "v0.1",
        "subject": neuro_meta["subject"],
        "holdout": neuro_meta["holdout"],
        "duration_s": neuro_meta["duration_s"],
        "frequency_hz": neuro_meta.get("frequency_hz", 200.0),
        "loss_config": loss_cfg,
        "selection_rule": selection_rule,
        "best_epoch": best_epoch,
        "best_dev_select_score": best_score,
        "total_epochs_run": len(history),
        "train_seed": int(args.train_seed),
        "split_seed": int(args.split_seed),
        "n_train_fit_trials": len(train_fit_ids),
        "n_train_fit_unique": len(set(train_fit_ids)),
        "n_dev_select_trials": len(dev_sel_ids),
        "n_dev_select_unique": len(set(dev_sel_ids)),
        "frozen_decoder_sha256_verified": decoder_sha_after,
        "wall_time_s": time.time() - t_start,
        "history": history,
    }
    save_stage5_artifact(artifact_dir, model, scaler, metadata)
    ckpt_sha = compute_backbone_checkpoint_identity(artifact_dir)
    # Persist compatibility + exact checkpoint identity into metadata.json
    meta_path = artifact_dir / "metadata.json"
    saved_meta = json.loads(meta_path.read_text())
    saved_meta["backbone_checkpoint_sha256"] = ckpt_sha
    saved_meta["compatibility"] = build_compatibility_manifest(backbone_checkpoint_sha256=ckpt_sha)
    with atomic_path(meta_path) as tmp:
        tmp.write_text(json.dumps(saved_meta, indent=2, sort_keys=True) + "\n")

    # Standalone reload verification on first 64 dev_select trials
    re_model, re_scaler, _ = load_stage5_artifact(artifact_dir, device=device)
    n_chk = min(64, len(dev_sel_x))
    chk_pos = pos_single.unsqueeze(0).expand(n_chk, -1, -1)
    re_sc, _ = predict_stage5(re_model, re_scaler, dev_sel_x[:n_chk], chk_pos, batch_size=n_chk, device=device)
    live_sc = _predict_scaled(model, dev_sel_x[:n_chk], pos_single, device, batch_size=n_chk)
    reload_err = float(np.max(np.abs(re_sc - live_sc)))
    if reload_err > 1e-2:
        raise RuntimeError(f"[{run_name}] Standalone reload mismatch: {reload_err}")
    saved_meta["standalone_reload_max_abs_err"] = reload_err
    print(f"[{run_name}] Saved artifact ckpt_sha={ckpt_sha[:16]}... reload_err={reload_err:.2e}", flush=True)
    del re_model
    torch.cuda.empty_cache()
    return model, scaler, saved_meta


def _evaluate_frozen_adapter_clip_full(
    pred_native: np.ndarray,
    trial_ids: list[str],
    clip_bank: BoundFeatureBank,
    canonical_decoder: CanonicalDINODecoder,
    image_to_category: dict[str, str],
    *,
    match_norm: bool,
    regime: str,
) -> dict[str, Any]:
    """Secondary metric: pass predicted DINO strictly through FROZEN adapter -> compare vs ID-bound CLIP bank."""
    preds = np.asarray(pred_native, dtype=np.float32)
    ids = list(trial_ids)
    if regime == "averaged":
        preds, ids, _ = average_predictions_by_stimulus(preds, ids)

    gallery_ids = sorted(set(ids))
    # Route strictly through frozen CanonicalDINODecoder (no direct CLIP head!)
    pred_clip_parts = []
    for i in range(0, len(preds), 512):
        ip = canonical_decoder.dino_to_ip_embed(
            preds[i : i + 512], match_norm=match_norm, apply_calibrator=False
        )
        pred_clip_parts.append(F.normalize(ip.float(), dim=-1).cpu().numpy())
    pred_clip_u = np.concatenate(pred_clip_parts, axis=0).astype(np.float32)

    gal_clip_raw = clip_bank.select_ordered(gallery_ids)
    gal_clip_u = gal_clip_raw / np.clip(np.linalg.norm(gal_clip_raw, axis=1, keepdims=True), 1e-8, None)

    pos = {sid: i for i, sid in enumerate(gallery_ids)}
    true_idx = np.asarray([pos[sid] for sid in ids], dtype=np.int64)
    sim = pred_clip_u @ gal_clip_u.T
    rows = np.arange(len(sim))
    diag = sim[rows, true_idx]
    off = (sim.sum(axis=1) - diag) / float(len(gallery_ids) - 1)
    ranks = (sim > diag[:, None]).sum(axis=1) + 0.5 * ((sim == diag[:, None]).sum(axis=1) - 1)
    inv_norm = 1.0 - ranks / float(len(gallery_ids) - 1)

    # Aggregate per unique image for bootstrap CIs
    buckets: dict[str, list[int]] = {}
    for i, iid in enumerate(ids):
        buckets.setdefault(iid, []).append(i)
    per_img_pair = np.asarray([inv_norm[buckets[g]].mean() for g in gallery_ids], dtype=np.float64)
    per_img_cos = np.asarray([diag[buckets[g]].mean() for g in gallery_ids], dtype=np.float64)

    return {
        "match_norm": bool(match_norm),
        "n_queries": int(len(ids)),
        "n_gallery": int(len(gallery_ids)),
        "pairwise_identification": float(inv_norm.mean()),
        "top1": float((ranks < 1).mean()),
        "top5": float((ranks < 5).mean()),
        "top10": float((ranks < 10).mean()),
        "median_rank": float(np.median(ranks + 1.0)),
        "mean_matched_cosine": float(diag.mean()),
        "mean_mismatched_cosine": float(off.mean()),
        "matched_minus_mismatched": float((diag - off).mean()),
        "_per_image": {
            "gallery_ids": np.asarray(gallery_ids),
            "clip_pairwise_id": per_img_pair,
            "clip_matched_cos": per_img_cos,
        },
    }


def _bootstrap_compare_runs(
    ev_cand: dict[str, Any],
    ev_ref: dict[str, Any],
    clip_cand: dict[str, Any],
    clip_ref: dict[str, Any],
    *,
    seed: int = 20260501,
) -> dict[str, Any]:
    pc = ev_cand["_per_image"]
    pr = ev_ref["_per_image"]
    assert np.array_equal(pc["gallery_ids"], pr["gallery_ids"])
    cc = clip_cand["_per_image"]
    cr = clip_ref["_per_image"]
    assert np.array_equal(cc["gallery_ids"], cr["gallery_ids"])
    return {
        "dino_std_pairwise_id": paired_bootstrap_ci(pc["std_pairwise_id"], pr["std_pairwise_id"], seed=seed),
        "dino_centered_native_cos": paired_bootstrap_ci(pc["centered_native_cos"], pr["centered_native_cos"], seed=seed + 1),
        "dino_native_cos": paired_bootstrap_ci(pc["native_cos"], pr["native_cos"], seed=seed + 2),
        "dino_std_cos_margin": paired_bootstrap_ci(pc["std_cos_margin"], pr["std_cos_margin"], seed=seed + 3),
        "dino_cat_centroid_pairwise_id": paired_bootstrap_ci(
            pc["cat_centroid_pairwise_id"], pr["cat_centroid_pairwise_id"], seed=seed + 4
        ),
        "frozen_adapter_clip_pairwise_id": paired_bootstrap_ci(
            cc["clip_pairwise_id"], cr["clip_pairwise_id"], seed=seed + 5
        ),
        "frozen_adapter_clip_cos": paired_bootstrap_ci(
            cc["clip_matched_cos"], cr["clip_matched_cos"], seed=seed + 6
        ),
    }


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    gen_seeds = [int(s) for s in args.gen_seeds]
    if 20260501 not in gen_seeds or len(gen_seeds) < 3:
        raise ValueError(f"Must preserve seed 20260501 and include >=3 seeds, got {gen_seeds}")

    # ------------------------------------------------------------------
    # 1. Load & SHA-256 verify neuro, annotation, and DINOv2 target caches
    # ------------------------------------------------------------------
    neuro = json.loads(args.neuro_cache_json.read_text())
    neuro_st_path = Path(neuro["safetensors_path"])
    neuro_sha = verify_tensor_cache_sha256(neuro_st_path, neuro.get("tensor_sha256"), label="neuro cache")
    neuro_st = load_safetensors_np(str(neuro_st_path))
    train_x = torch.from_numpy(neuro_st["train_x"])
    val_h_x = torch.from_numpy(neuro_st["val_holdout_x"])
    val_m_x = torch.from_numpy(neuro_st["val_multirep_x"])
    pos_single = torch.from_numpy(neuro_st["channel_positions_mni_m"]).float()

    train_rows = list(neuro["train_rows"])
    val_h_rows = list(neuro["val_holdout_rows"])
    val_m_rows = list(neuro["val_multirep_rows"])
    train_ids = [r["image_id"] for r in train_rows]
    val_h_ids = [r["image_id"] for r in val_h_rows]
    val_m_ids = [r["image_id"] for r in val_m_rows]

    manifest = RecordingManifest.read(args.manifest)
    image_map: dict[str, str] = {}
    for tr in manifest.trials:
        if tr.image_id is not None and tr.image_path is not None:
            image_map.setdefault(tr.image_id, tr.image_path)
    for r in train_rows + val_h_rows + val_m_rows:
        image_map.setdefault(r["image_id"], r["stimulus_path"])

    all_used_ids = sorted(set(train_ids) | set(val_h_ids) | set(val_m_ids))
    image_to_category = {iid: parse_things_category(image_map[iid]) for iid in all_used_ids}

    raw_global, target_meta = extract_meta_dinov2_targets(
        image_map, all_used_ids, args.visual_cache, device=args.device, include_spatial=False
    )

    # ------------------------------------------------------------------
    # 2. Disjoint Internal Development Splits (ZERO overlap with eval!)
    # ------------------------------------------------------------------
    forbidden_eval_ids = sorted(
        set(val_h_ids) | set(val_m_ids) | set(neuro.get("complete_reserved_image_ids", []))
    )
    splits = partition_development_images_disjoint(
        train_ids,
        select_fraction=args.select_fraction,
        calib_fraction=args.calib_fraction,
        seed=args.split_seed,
        forbidden_eval_ids=forbidden_eval_ids,
    )
    fit_idx = splits["train_fit_trial_indices"]
    sel_idx = splits["dev_select_trial_indices"]
    cal_idx = splits["dev_calib_trial_indices"]

    train_fit_x = train_x[fit_idx]
    train_fit_ids = [train_ids[i] for i in fit_idx]
    dev_sel_x = train_x[sel_idx]
    dev_sel_ids = [train_ids[i] for i in sel_idx]
    dev_cal_x = train_x[cal_idx]
    dev_cal_ids = [train_ids[i] for i in cal_idx]
    print(
        f"[S6.1:Splits] train_fit={len(train_fit_ids)} ({len(splits['train_fit_image_ids'])} imgs) | "
        f"dev_select={len(dev_sel_ids)} ({len(splits['dev_select_image_ids'])} imgs) | "
        f"dev_calib={len(dev_cal_ids)} ({len(splits['dev_calib_image_ids'])} imgs) | "
        f"val_holdout={len(val_h_ids)} ({len(set(val_h_ids))} imgs) | "
        f"val_multirep={len(val_m_ids)} ({len(set(val_m_ids))} imgs)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 3. Auxiliary Category Support Audit across EVERY Partition (Section 6)
    # ------------------------------------------------------------------
    annot_meta = json.loads(args.annotations_json.read_text())
    annot_st_path = args.annotations_json.parent / annot_meta["tensor_file"]
    annot_sha = verify_tensor_cache_sha256(annot_st_path, annot_meta.get("tensor_sha256"), label="annotations cache")
    annot_st = load_safetensors_pt(str(annot_st_path), device="cpu")
    annot_idx = {iid: i for i, iid in enumerate(annot_meta["image_ids"])}
    cat_all = annot_st["category_occupancy_4x4"].numpy().astype(np.float32)
    mask_all = annot_st["category_valid_mask_4x4"].numpy().astype(np.float32)

    def _cat_slice(uniq_ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
        ix = [annot_idx[i] for i in uniq_ids if i in annot_idx]
        return cat_all[ix], mask_all[ix]

    tr_fit_cat, tr_fit_m = _cat_slice(splits["train_fit_image_ids"])
    dev_sel_cat, dev_sel_m = _cat_slice(splits["dev_select_image_ids"])
    dev_cal_cat, dev_cal_m = _cat_slice(splits["dev_calib_image_ids"])
    val_u_ids = sorted(set(val_h_ids) | set(val_m_ids))
    val_cat, val_m = _cat_slice(val_u_ids)

    category_support_audit = {
        "train_fit_vs_val_eval": select_supported_categories(
            tr_fit_cat, tr_fit_m, val_cat, val_m, min_train_positive=200, min_eval_positive=30
        ),
        "dev_select_vs_dev_calib": select_supported_categories(
            dev_sel_cat, dev_sel_m, dev_cal_cat, dev_cal_m, min_train_positive=30, min_eval_positive=30
        ),
    }
    print(
        f"[S6.1:Categories] supervision={category_support_audit['train_fit_vs_val_eval']['supervision_categories']} | "
        f"eval_spatial={category_support_audit['train_fit_vs_val_eval']['eval_spatial_categories']} | "
        f"eval_presence={category_support_audit['train_fit_vs_val_eval']['eval_presence_categories']} "
        f"(face disabled; foreground presence skipped)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 4. Build / Verify Explicitly Image-ID-Bound CLIP Evaluation Bank
    # ------------------------------------------------------------------
    clip_bank_dir = args.output_dir / "bound_clip_eval_bank"
    clip_manifest_path = clip_bank_dir / "val_clip_vith_manifest.json"
    clip_fingerprint = {
        "model_id": "h94/IP-Adapter",
        "subfolder": "models/image_encoder",
        "architecture": "CLIPVisionModelWithProjection_ViT-H-14",
        "crop_size": 224,
        "output": "raw_image_embeds_1024",
        "version": "stage6_1_bound_clip_v1",
    }
    val_source_hashes = {iid: sha256_file(Path(image_map[iid])) for iid in val_u_ids}

    gen = IPAdapterSDXLGenerator(device=args.device)
    if clip_manifest_path.is_file():
        print(f"[S6.1:CLIPBank] Loading & verifying bound CLIP eval bank {clip_manifest_path}", flush=True)
        clip_bank = BoundFeatureBank.load(
            clip_manifest_path,
            expected_image_ids=val_u_ids,
            expected_source_hashes=val_source_hashes,
            expected_fingerprint=clip_fingerprint,
        )
    else:
        print(f"[S6.1:CLIPBank] Extracting explicitly ID-bound CLIP ViT-H-14 bank for {len(val_u_ids)} val images...", flush=True)
        gen.load_clip()
        clip_feats_parts = []
        for start in range(0, len(val_u_ids), 64):
            batch_ids = val_u_ids[start : start + 64]
            ims = [read_stimulus(Path(image_map[iid]))[0].convert("RGB") for iid in batch_ids]
            clip_feats_parts.append(gen.encode_clip_vith(ims, batch_size=64).numpy())
        clip_feats = np.concatenate(clip_feats_parts, axis=0).astype(np.float32)
        clip_bank = BoundFeatureBank(
            image_ids=val_u_ids,
            features=clip_feats,
            source_hashes=val_source_hashes,
            extraction_fingerprint=clip_fingerprint,
        )
        clip_bank.save(clip_bank_dir, "val_clip_vith")
        # Reload immediately to verify exact round-trip integrity
        clip_bank = BoundFeatureBank.load(
            clip_manifest_path,
            expected_image_ids=val_u_ids,
            expected_source_hashes=val_source_hashes,
            expected_fingerprint=clip_fingerprint,
        )
        print(f"[S6.1:CLIPBank] Bound & verified sha256={clip_bank.tensor_sha256[:16]}...", flush=True)

    # ------------------------------------------------------------------
    # 5. Load Frozen Canonical Image Decoder & Snapshot Its Parameter Hash
    # ------------------------------------------------------------------
    sem_adapter = LoadedImageOnlyAdapter(args.semantic_adapter_dir, device=args.device)
    canonical_decoder = CanonicalDINODecoder(sem_adapter, generator=None)
    frozen_decoder_sha_initial = canonical_decoder.parameter_sha256()
    print(f"[S6.1:Decoder] Frozen CanonicalDINODecoder sha256={frozen_decoder_sha_initial[:16]}...", flush=True)

    # ------------------------------------------------------------------
    # 6. Run A: Reproduce Historical Incumbent Stage 5 LP-LoRA Checkpoint
    # ------------------------------------------------------------------
    print("\n=== Run A: Reproduce Historical Incumbent Checkpoint ===", flush=True)
    inc_model, inc_scaler, inc_meta = load_stage5_artifact(args.incumbent_artifact_dir, device=device)
    inc_ckpt_sha = compute_backbone_checkpoint_identity(args.incumbent_artifact_dir)
    _, a_vh_nat = predict_stage5(
        inc_model, inc_scaler, val_h_x, pos_single.unsqueeze(0).expand(len(val_h_x), -1, -1), batch_size=128, device=device
    )
    _, a_vm_nat = predict_stage5(
        inc_model, inc_scaler, val_m_x, pos_single.unsqueeze(0).expand(len(val_m_x), -1, -1), batch_size=128, device=device
    )
    _, a_cal_nat = predict_stage5(
        inc_model, inc_scaler, dev_cal_x, pos_single.unsqueeze(0).expand(len(dev_cal_x), -1, -1), batch_size=128, device=device
    )
    del inc_model
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 7. Run A0: Split-Matched Incumbent-Loss Control (Leak-Free!)
    # ------------------------------------------------------------------
    print("\n=== Run A0: Split-Matched Incumbent-Loss Control (ClipLoss norm_kind='y') ===", flush=True)
    a0_model, a0_scaler, a0_meta = _train_canonical_ubm_run(
        run_name="run_a0_incumbent_loss",
        loss_mode="incumbent_clip",
        train_fit_x=train_fit_x,
        train_fit_ids=train_fit_ids,
        dev_sel_x=dev_sel_x,
        dev_sel_ids=dev_sel_ids,
        pos_single=pos_single,
        raw_targets=raw_global,
        image_to_category=image_to_category,
        artifact_dir=args.output_dir / "run_a0_incumbent_loss",
        args=args,
        neuro_meta=neuro,
        target_meta=target_meta,
        canonical_decoder=canonical_decoder,
        decoder_sha_before=frozen_decoder_sha_initial,
    )
    _, a0_vh_nat = predict_stage5(
        a0_model, a0_scaler, val_h_x, pos_single.unsqueeze(0).expand(len(val_h_x), -1, -1), batch_size=128, device=device
    )
    _, a0_vm_nat = predict_stage5(
        a0_model, a0_scaler, val_m_x, pos_single.unsqueeze(0).expand(len(val_m_x), -1, -1), batch_size=128, device=device
    )
    _, a0_cal_nat = predict_stage5(
        a0_model, a0_scaler, dev_cal_x, pos_single.unsqueeze(0).expand(len(dev_cal_x), -1, -1), batch_size=128, device=device
    )
    del a0_model
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 8. Run B: DINO-Space Affine Calibration (B_clean on A0; B_hist on A)
    # ------------------------------------------------------------------
    print("\n=== Run B: Training-Only DINO-Space Affine Calibration ===", flush=True)
    true_train_fit_unique = np.stack([raw_global[iid] for iid in splits["train_fit_image_ids"]], axis=0).astype(np.float32)
    cal_eval_forbidden = sorted(set(forbidden_eval_ids))
    cal_train_sel_forbidden = sorted(set(splits["train_fit_image_ids"]) | set(splits["dev_select_image_ids"]))

    # B_clean: genuinely held-out dev_calib predictions from Run A0 (ZERO training/selection/eval leakage!)
    a0_cal_avg, a0_cal_avg_ids, _ = average_predictions_by_stimulus(a0_cal_nat, dev_cal_ids)
    cal_b_clean_1tr = DINOSpaceAffineCalibrator.fit(
        a0_cal_nat,
        dev_cal_ids,
        true_train_fit_unique,
        forbidden_eval_ids=cal_eval_forbidden,
        forbidden_calib_ids=cal_train_sel_forbidden,
        regime="single_trial",
        provenance="held_out_dev_calib",
        true_train_image_ids=splits["train_fit_image_ids"],
    )
    cal_b_clean_avg = DINOSpaceAffineCalibrator.fit(
        a0_cal_avg,
        a0_cal_avg_ids,
        true_train_fit_unique,
        forbidden_eval_ids=cal_eval_forbidden,
        forbidden_calib_ids=cal_train_sel_forbidden,
        regime="averaged",
        provenance="held_out_dev_calib",
        true_train_image_ids=splits["train_fit_image_ids"],
    )
    cal_b_clean_1tr.assert_disjoint_from(val_u_ids)
    cal_b_clean_avg.assert_disjoint_from(val_u_ids)
    cal_b_clean_1tr.save(args.output_dir / "calibrators", "run_b_clean_1tr")
    cal_b_clean_avg.save(args.output_dir / "calibrators", "run_b_clean_avg")

    b_clean_vh_nat = cal_b_clean_1tr.transform_numpy(a0_vh_nat)
    a0_vm_avg_raw, a0_vm_avg_ids, _ = average_predictions_by_stimulus(a0_vm_nat, val_m_ids)
    b_clean_vm_avg_nat = cal_b_clean_avg.transform_numpy(a0_vm_avg_raw)

    # B_hist: historical comparator on Run A (explicitly tagged in_sample_on_historical_incumbent)
    a_cal_avg, a_cal_avg_ids, _ = average_predictions_by_stimulus(a_cal_nat, dev_cal_ids)
    cal_b_hist_1tr = DINOSpaceAffineCalibrator.fit(
        a_cal_nat,
        dev_cal_ids,
        true_train_fit_unique,
        forbidden_eval_ids=cal_eval_forbidden,
        regime="single_trial",
        provenance="in_sample_on_historical_incumbent",
        true_train_image_ids=splits["train_fit_image_ids"],
    )
    cal_b_hist_avg = DINOSpaceAffineCalibrator.fit(
        a_cal_avg,
        a_cal_avg_ids,
        true_train_fit_unique,
        forbidden_eval_ids=cal_eval_forbidden,
        regime="averaged",
        provenance="in_sample_on_historical_incumbent",
        true_train_image_ids=splits["train_fit_image_ids"],
    )
    b_hist_vh_nat = cal_b_hist_1tr.transform_numpy(a_vh_nat)
    a_vm_avg_raw, a_vm_avg_ids, _ = average_predictions_by_stimulus(a_vm_nat, val_m_ids)
    b_hist_vm_avg_nat = cal_b_hist_avg.transform_numpy(a_vm_avg_raw)

    # ------------------------------------------------------------------
    # 9. Run C: Improved Canonical DINO Training Objective (CanonicalDINOLoss)
    # ------------------------------------------------------------------
    print("\n=== Run C: CanonicalDINOLoss (Contrastive + Angular + Standardized MSE) ===", flush=True)
    c_model, c_scaler, c_meta = _train_canonical_ubm_run(
        run_name="run_c_canonical_dino",
        loss_mode="canonical_dino",
        train_fit_x=train_fit_x,
        train_fit_ids=train_fit_ids,
        dev_sel_x=dev_sel_x,
        dev_sel_ids=dev_sel_ids,
        pos_single=pos_single,
        raw_targets=raw_global,
        image_to_category=image_to_category,
        artifact_dir=args.output_dir / "run_c_canonical_dino",
        args=args,
        neuro_meta=neuro,
        target_meta=target_meta,
        canonical_decoder=canonical_decoder,
        decoder_sha_before=frozen_decoder_sha_initial,
    )
    _, c_vh_nat = predict_stage5(
        c_model, c_scaler, val_h_x, pos_single.unsqueeze(0).expand(len(val_h_x), -1, -1), batch_size=128, device=device
    )
    _, c_vm_nat = predict_stage5(
        c_model, c_scaler, val_m_x, pos_single.unsqueeze(0).expand(len(val_m_x), -1, -1), batch_size=128, device=device
    )
    _, c_cal_nat = predict_stage5(
        c_model, c_scaler, dev_cal_x, pos_single.unsqueeze(0).expand(len(dev_cal_x), -1, -1), batch_size=128, device=device
    )
    del c_model
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 10. Run D: Run C + Held-Out `dev_calib` DINO-Space Affine Calibration
    # ------------------------------------------------------------------
    print("\n=== Run D: Run C + Held-Out DINO-Space Affine Calibration ===", flush=True)
    c_cal_avg, c_cal_avg_ids, _ = average_predictions_by_stimulus(c_cal_nat, dev_cal_ids)
    cal_d_1tr = DINOSpaceAffineCalibrator.fit(
        c_cal_nat,
        dev_cal_ids,
        true_train_fit_unique,
        forbidden_eval_ids=cal_eval_forbidden,
        forbidden_calib_ids=cal_train_sel_forbidden,
        regime="single_trial",
        provenance="held_out_dev_calib",
        true_train_image_ids=splits["train_fit_image_ids"],
    )
    cal_d_avg = DINOSpaceAffineCalibrator.fit(
        c_cal_avg,
        c_cal_avg_ids,
        true_train_fit_unique,
        forbidden_eval_ids=cal_eval_forbidden,
        forbidden_calib_ids=cal_train_sel_forbidden,
        regime="averaged",
        provenance="held_out_dev_calib",
        true_train_image_ids=splits["train_fit_image_ids"],
    )
    cal_d_1tr.assert_disjoint_from(val_u_ids)
    cal_d_avg.assert_disjoint_from(val_u_ids)
    cal_d_1tr.save(args.output_dir / "calibrators", "run_d_1tr")
    cal_d_avg.save(args.output_dir / "calibrators", "run_d_avg")

    d_vh_nat = cal_d_1tr.transform_numpy(c_vh_nat)
    c_vm_avg_raw, c_vm_avg_ids, _ = average_predictions_by_stimulus(c_vm_nat, val_m_ids)
    d_vm_avg_nat = cal_d_avg.transform_numpy(c_vm_avg_raw)

    # ------------------------------------------------------------------
    # 11. Full Development Gallery Evaluation (val_holdout 1tr & val_multirep avg)
    # ------------------------------------------------------------------
    print("\n=== Full Development Gallery Evaluation (val_holdout & val_multirep) ===", flush=True)
    # Use a single common reference scaler (`a0_scaler` = fitted strictly on `train_fit`) for apples-to-apples
    # standardized diagnostics across A0, B_clean, C, D (and `inc_scaler` also reported for Run A!)
    ref_scaler = a0_scaler

    run_preds_1tr: dict[str, tuple[np.ndarray, list[str], TargetStandardScaler, bool]] = {
        "run_a_incumbent_mn": (a_vh_nat, val_h_ids, inc_scaler, True),
        "run_a_incumbent_raw": (a_vh_nat, val_h_ids, inc_scaler, False),
        "run_a0_split_matched_mn": (a0_vh_nat, val_h_ids, ref_scaler, True),
        "run_a0_split_matched_raw": (a0_vh_nat, val_h_ids, ref_scaler, False),
        "run_b_clean_affine": (b_clean_vh_nat, val_h_ids, ref_scaler, False),
        "run_b_hist_affine": (b_hist_vh_nat, val_h_ids, inc_scaler, False),
        "run_c_canonical_raw": (c_vh_nat, val_h_ids, ref_scaler, False),
        "run_c_canonical_mn": (c_vh_nat, val_h_ids, ref_scaler, True),
        "run_d_canonical_affine": (d_vh_nat, val_h_ids, ref_scaler, False),
    }
    run_preds_avg: dict[str, tuple[np.ndarray, list[str], TargetStandardScaler, bool]] = {
        "run_a_incumbent_mn": (a_vm_avg_raw, a_vm_avg_ids, inc_scaler, True),
        "run_a_incumbent_raw": (a_vm_avg_raw, a_vm_avg_ids, inc_scaler, False),
        "run_a0_split_matched_mn": (a0_vm_avg_raw, a0_vm_avg_ids, ref_scaler, True),
        "run_a0_split_matched_raw": (a0_vm_avg_raw, a0_vm_avg_ids, ref_scaler, False),
        "run_b_clean_affine": (b_clean_vm_avg_nat, a0_vm_avg_ids, ref_scaler, False),
        "run_b_hist_affine": (b_hist_vm_avg_nat, a_vm_avg_ids, inc_scaler, False),
        "run_c_canonical_raw": (c_vm_avg_raw, c_vm_avg_ids, ref_scaler, False),
        "run_c_canonical_mn": (c_vm_avg_raw, c_vm_avg_ids, ref_scaler, True),
        "run_d_canonical_affine": (d_vm_avg_nat, c_vm_avg_ids, ref_scaler, False),
    }

    eval_1tr: dict[str, Any] = {}
    clip_1tr: dict[str, Any] = {}
    eval_avg: dict[str, Any] = {}
    clip_avg: dict[str, Any] = {}

    for rkey, (pred_nat, ids_r, sc_r, use_mn) in run_preds_1tr.items():
        eval_1tr[rkey] = evaluate_dino_retrieval_full(
            pred_nat, ids_r, raw_global, image_to_category, sc_r, regime="single_trial", seed=args.split_seed, return_per_image=True
        )
        clip_1tr[rkey] = _evaluate_frozen_adapter_clip_full(
            pred_nat, ids_r, clip_bank, canonical_decoder, image_to_category, match_norm=use_mn, regime="single_trial"
        )
        d = eval_1tr[rkey]["distribution"]
        ex = eval_1tr[rkey]["standardized_cosine_xy"]["exact_image"]
        cat = eval_1tr[rkey]["standardized_cosine_xy"]["category_level"]
        cl = clip_1tr[rkey]
        print(
            f"[1tr] {rkey:26s} | DINO pair={ex['pairwise_identification']*100:5.2f}% top1={ex['top1']*100:.2f}% "
            f"top5={ex['top5']*100:.2f}% med={ex['median_rank']:5.1f} | CatCent={cat['centroid_pairwise_identification']*100:5.2f}% "
            f"CatT5={cat['image_gallery_cat_top5']*100:5.2f}% | cen_cos={d['cosines']['centered_mean']:.4f} "
            f"nat_cos={d['cosines']['native_mean']:.4f} cen_norm_r={d['norms']['centered_ratio']:.3f} "
            f"std_R2={d['regression_standardized']['r2']:.4f} erank={d['covariance_spectrum']['centered_native_pred']['entropy_effective_rank']:.1f} | "
            f"CLIP(frozen) pair={cl['pairwise_identification']*100:5.2f}% cos={cl['mean_matched_cosine']:.4f}",
            flush=True,
        )

    for rkey, (pred_nat, ids_r, sc_r, use_mn) in run_preds_avg.items():
        # Already averaged per unique stimulus ID, so pass regime="single_trial" to preserve exact averaged vectors
        eval_avg[rkey] = evaluate_dino_retrieval_full(
            pred_nat, ids_r, raw_global, image_to_category, sc_r, regime="single_trial", seed=args.split_seed, return_per_image=True
        )
        clip_avg[rkey] = _evaluate_frozen_adapter_clip_full(
            pred_nat, ids_r, clip_bank, canonical_decoder, image_to_category, match_norm=use_mn, regime="single_trial"
        )
        d = eval_avg[rkey]["distribution"]
        ex = eval_avg[rkey]["standardized_cosine_xy"]["exact_image"]
        cat = eval_avg[rkey]["standardized_cosine_xy"]["category_level"]
        cl = clip_avg[rkey]
        print(
            f"[avg] {rkey:26s} | DINO pair={ex['pairwise_identification']*100:5.2f}% top1={ex['top1']*100:.2f}% "
            f"top5={ex['top5']*100:.2f}% med={ex['median_rank']:5.1f} | CatCent={cat['centroid_pairwise_identification']*100:5.2f}% "
            f"CatT5={cat['image_gallery_cat_top5']*100:5.2f}% | cen_cos={d['cosines']['centered_mean']:.4f} "
            f"nat_cos={d['cosines']['native_mean']:.4f} cen_norm_r={d['norms']['centered_ratio']:.3f} "
            f"std_R2={d['regression_standardized']['r2']:.4f} erank={d['covariance_spectrum']['centered_native_pred']['entropy_effective_rank']:.1f} | "
            f"CLIP(frozen) pair={cl['pairwise_identification']*100:5.2f}% cos={cl['mean_matched_cosine']:.4f}",
            flush=True,
        )

    # Paired image-level bootstrap 95% CIs on FULL development galleries
    bootstrap_full = {
        "single_trial_vs_a0_mn": {
            cand: _bootstrap_compare_runs(
                eval_1tr[cand], eval_1tr["run_a0_split_matched_mn"], clip_1tr[cand], clip_1tr["run_a0_split_matched_mn"]
            )
            for cand in ("run_b_clean_affine", "run_c_canonical_raw", "run_c_canonical_mn", "run_d_canonical_affine")
        },
        "single_trial_vs_a_incumbent_mn": {
            cand: _bootstrap_compare_runs(
                eval_1tr[cand], eval_1tr["run_a_incumbent_mn"], clip_1tr[cand], clip_1tr["run_a_incumbent_mn"]
            )
            for cand in ("run_b_hist_affine", "run_c_canonical_raw", "run_c_canonical_mn", "run_d_canonical_affine")
        },
        "averaged_vs_a0_mn": {
            cand: _bootstrap_compare_runs(
                eval_avg[cand], eval_avg["run_a0_split_matched_mn"], clip_avg[cand], clip_avg["run_a0_split_matched_mn"]
            )
            for cand in ("run_b_clean_affine", "run_c_canonical_raw", "run_c_canonical_mn", "run_d_canonical_affine")
        },
        "averaged_vs_a_incumbent_mn": {
            cand: _bootstrap_compare_runs(
                eval_avg[cand], eval_avg["run_a_incumbent_mn"], clip_avg[cand], clip_avg["run_a_incumbent_mn"]
            )
            for cand in ("run_b_hist_affine", "run_c_canonical_raw", "run_c_canonical_mn", "run_d_canonical_affine")
        },
    }

    # ------------------------------------------------------------------
    # 12. 3-Seed Canonical Image Generation on 12-Image Audit Cohort
    # ------------------------------------------------------------------
    print("\n=== 3-Seed Canonical Generation on 12-Image Audit Cohort ===", flush=True)
    if args.audit_json is not None and args.audit_json.is_file():
        cohort_ids = list(json.loads(args.audit_json.read_text())["cohort_image_ids"])[: args.n_cohort]
    else:
        seen_c: set[str] = set()
        cohort_ids = []
        avg_set = set(a_vm_avg_ids)
        for iid in val_h_ids:
            if iid not in seen_c and iid in avg_set:
                seen_c.add(iid)
                cohort_ids.append(iid)
                if len(cohort_ids) >= args.n_cohort:
                    break

    vh_first_idx: dict[str, int] = {}
    for i, iid in enumerate(val_h_ids):
        vh_first_idx.setdefault(iid, i)
    cohort_vh_idx = [vh_first_idx[iid] for iid in cohort_ids]
    avg_pos_map = {iid: i for i, iid in enumerate(a_vm_avg_ids)}
    cohort_avg_idx = [avg_pos_map[iid] for iid in cohort_ids]

    gt_imgs = [read_stimulus(Path(image_map[iid]))[0].convert("RGB") for iid in cohort_ids]
    true_cohort_dino = np.stack([raw_global[iid] for iid in cohort_ids], axis=0).astype(np.float32)

    gen.load_clip()
    true_clip_u = F.normalize(gen.encode_clip_vith(gt_imgs), dim=-1)
    gen.load_generator()
    canonical_decoder = CanonicalDINODecoder(sem_adapter, gen)
    # Re-verify frozen decoder hash after attaching generator
    if canonical_decoder.parameter_sha256() != frozen_decoder_sha_initial:
        raise RuntimeError("Frozen canonical decoder parameter SHA-256 changed before generation!")

    gen_specs_1tr: list[tuple[str, str, np.ndarray, bool, str | None]] = [
        ("true_dino_oracle", "True DINOv2-L16 Oracle", true_cohort_dino, False, "ground_truth_dino"),
        ("run_a_incumbent_mn", "Run A: Incumbent (match_norm=T)", a_vh_nat[cohort_vh_idx], True, None),
        ("run_a0_split_matched_mn", "Run A0: Split-Matched Incumbent (mn=T)", a0_vh_nat[cohort_vh_idx], True, None),
        ("run_b_clean_affine", "Run B: A0 + DINO Affine Calib", b_clean_vh_nat[cohort_vh_idx], False, None),
        ("run_c_canonical_raw", "Run C: CanonicalDINOLoss (raw)", c_vh_nat[cohort_vh_idx], False, None),
        ("run_c_canonical_mn", "Run C: CanonicalDINOLoss (mn=T)", c_vh_nat[cohort_vh_idx], True, None),
        ("run_d_canonical_affine", "Run D: Run C + DINO Affine Calib", d_vh_nat[cohort_vh_idx], False, None),
    ]
    gen_specs_avg: list[tuple[str, str, np.ndarray, bool, str | None]] = [
        ("true_dino_oracle", "True DINOv2-L16 Oracle", true_cohort_dino, False, "ground_truth_dino"),
        ("run_a_incumbent_mn", "Run A: Incumbent Avg (match_norm=T)", a_vm_avg_raw[cohort_avg_idx], True, None),
        ("run_a0_split_matched_mn", "Run A0: Split-Matched Avg (mn=T)", a0_vm_avg_raw[cohort_avg_idx], True, None),
        ("run_b_clean_affine", "Run B: A0 Avg + DINO Affine Calib", b_clean_vm_avg_nat[cohort_avg_idx], False, None),
        ("run_c_canonical_raw", "Run C: CanonicalDINOLoss Avg (raw)", c_vm_avg_raw[cohort_avg_idx], False, None),
        ("run_c_canonical_mn", "Run C: CanonicalDINOLoss Avg (mn=T)", c_vm_avg_raw[cohort_avg_idx], True, None),
        ("run_d_canonical_affine", "Run D: Run C Avg + DINO Affine Calib", d_vm_avg_nat[cohort_avg_idx], False, None),
    ]

    def _run_3seed_gen(specs: list[tuple[str, str, np.ndarray, bool, str | None]]) -> dict[int, dict[str, list[Image.Image]]]:
        out: dict[int, dict[str, list[Image.Image]]] = {s: {} for s in gen_seeds}
        for s in gen_seeds:
            for key, _lbl, dino_arr, use_mn, oracle_tag in specs:
                if oracle_tag is not None:
                    out[s][key] = canonical_decoder.decode_ground_truth_oracle(
                        dino_arr, source_tag=oracle_tag, seed=s, num_inference_steps=args.num_inference_steps
                    )
                else:
                    out[s][key] = canonical_decoder.decode_from_dino(
                        dino_arr,
                        seed=s,
                        match_norm=use_mn,
                        apply_calibrator=False,
                        num_inference_steps=args.num_inference_steps,
                    )
        return out

    t_gen = time.perf_counter()
    imgs_1tr_by_seed = _run_3seed_gen(gen_specs_1tr)
    # Reuse identical true_dino_oracle images between 1tr & avg (same seed & true DINO)
    imgs_avg_by_seed: dict[int, dict[str, list[Image.Image]]] = {s: {"true_dino_oracle": imgs_1tr_by_seed[s]["true_dino_oracle"]} for s in gen_seeds}
    for s in gen_seeds:
        for key, _lbl, dino_arr, use_mn, oracle_tag in gen_specs_avg:
            if key == "true_dino_oracle":
                continue
            imgs_avg_by_seed[s][key] = canonical_decoder.decode_from_dino(
                dino_arr,
                seed=s,
                match_norm=use_mn,
                apply_calibrator=False,
                num_inference_steps=args.num_inference_steps,
            )
    print(f"[S6.1:Gen] Generated 3-seed 1tr + avg grids in {time.perf_counter() - t_gen:.1f}s", flush=True)

    # Unload SDXL pipe before scoring
    gen.pipe = None
    torch.cuda.empty_cache()

    gt_conv = F.normalize(encode_independent_convnext(gt_imgs, device=args.device), dim=-1)
    gt_dino_ev = F.normalize(_encode_dinov2_l16_global(gt_imgs, device=args.device), dim=-1)
    gt_app4 = np.stack([extract_appearance_4x4(im) for im in gt_imgs], axis=0)

    def _score_3seed_regime(
        specs: list[tuple[str, str, np.ndarray, bool, str | None]],
        by_seed: dict[int, dict[str, list[Image.Image]]],
        regime_tag: str,
    ) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
        metrics_out: dict[str, Any] = {}
        per_img_3seed: dict[str, dict[str, np.ndarray]] = {}
        for key, lbl, _arr, _mn, _ot in specs:
            seed_reps: dict[str, Any] = {}
            cnx_cos_s, dino_cos_s, clip_cos_s = [], [], []
            cnx_pair_s, dino_pair_s, clip_pair_s, app_r_s, rgb_r_s = [], [], [], [], []
            for s in gen_seeds:
                ims = by_seed[s][key]
                c_cnx = correspondence_metrics(F.normalize(encode_independent_convnext(ims, device=args.device), dim=-1), gt_conv)
                c_dino = correspondence_metrics(F.normalize(_encode_dinov2_l16_global(ims, device=args.device), dim=-1), gt_dino_ev)
                c_clip = correspondence_metrics(F.normalize(gen.encode_clip_vith(ims), dim=-1), true_clip_u)
                g_app4 = np.stack([extract_appearance_4x4(im) for im in ims], axis=0)
                app4 = _strip_private(evaluate_appearance_by_family(g_app4, gt_app4, return_per_image=False))
                sp = spatial_appearance_metrics(ims, gt_imgs)
                seed_reps[str(s)] = {
                    "convnext_base": c_cnx,
                    "dinov2_l16": c_dino,
                    "clip_vith_secondary": c_clip,
                    "appearance_4x4_macro_residual_r": app4["macro_residual_per_image_r"],
                    "appearance_4x4_per_family": app4["per_family"],
                    "rgb_corr": sp["rgb"]["mean_corr"],
                    "luminance_corr": sp["luminance"]["mean_corr"],
                    "coarse_4x4_layout_corr": sp["coarse_4x4_layout"]["mean_corr"],
                }
                cnx_cos_s.append(c_cnx["per_image_cosine"])
                dino_cos_s.append(c_dino["per_image_cosine"])
                clip_cos_s.append(c_clip["per_image_cosine"])
                cnx_pair_s.append(c_cnx["pairwise_identification"])
                dino_pair_s.append(c_dino["pairwise_identification"])
                clip_pair_s.append(c_clip["pairwise_identification"])
                app_r_s.append(app4["macro_residual_per_image_r"])
                rgb_r_s.append(sp["rgb"]["mean_corr"])

            per_img_3seed[key] = {
                "cnx_cos": np.mean(cnx_cos_s, axis=0),
                "dino_cos": np.mean(dino_cos_s, axis=0),
                "clip_cos": np.mean(clip_cos_s, axis=0),
            }
            summary = {
                "convnext_pair_mean": float(np.mean(cnx_pair_s)),
                "convnext_pair_std": float(np.std(cnx_pair_s)),
                "convnext_cos_mean": float(np.mean(cnx_cos_s)),
                "dino_pair_mean": float(np.mean(dino_pair_s)),
                "dino_pair_std": float(np.std(dino_pair_s)),
                "dino_cos_mean": float(np.mean(dino_cos_s)),
                "clip_pair_mean": float(np.mean(clip_pair_s)),
                "clip_pair_std": float(np.std(clip_pair_s)),
                "clip_cos_mean": float(np.mean(clip_cos_s)),
                "app_macro_res_r_mean": float(np.mean(app_r_s)),
                "app_macro_res_r_std": float(np.std(app_r_s)),
                "rgb_corr_mean": float(np.mean(rgb_r_s)),
            }
            metrics_out[key] = {"label": lbl, "summary_3seed": summary, "per_seed": seed_reps}
            print(
                f"[Gen:{regime_tag}] {lbl:40s} | CNX={summary['convnext_pair_mean']*100:5.1f}±{summary['convnext_pair_std']*100:.1f}% "
                f"(cos {summary['convnext_cos_mean']:.3f}) | DINO={summary['dino_pair_mean']*100:5.1f}±{summary['dino_pair_std']*100:.1f}% "
                f"(cos {summary['dino_cos_mean']:.3f}) | CLIP={summary['clip_pair_mean']*100:5.1f}% "
                f"(cos {summary['clip_cos_mean']:.3f}) | AppR={summary['app_macro_res_r_mean']:.3f}",
                flush=True,
            )
        return metrics_out, per_img_3seed

    gen_metrics_1tr, gen_pimg_1tr = _score_3seed_regime(gen_specs_1tr, imgs_1tr_by_seed, "1tr")
    gen_metrics_avg, gen_pimg_avg = _score_3seed_regime(gen_specs_avg, imgs_avg_by_seed, "avg")

    # Paired image-level bootstrap CIs on 3-seed averaged generated-image cosines (vs Run A0 & Run A)
    gen_bootstrap = {
        "single_trial_vs_a0": {
            k: {
                m: paired_bootstrap_ci(gen_pimg_1tr[k][m], gen_pimg_1tr["run_a0_split_matched_mn"][m], seed=20260501)
                for m in ("cnx_cos", "dino_cos", "clip_cos")
            }
            for k in ("run_b_clean_affine", "run_c_canonical_raw", "run_c_canonical_mn", "run_d_canonical_affine")
        },
        "averaged_vs_a0": {
            k: {
                m: paired_bootstrap_ci(gen_pimg_avg[k][m], gen_pimg_avg["run_a0_split_matched_mn"][m], seed=20260501)
                for m in ("cnx_cos", "dino_cos", "clip_cos")
            }
            for k in ("run_b_clean_affine", "run_c_canonical_raw", "run_c_canonical_mn", "run_d_canonical_affine")
        },
    }

    # Render full-res PNG grids + compact JPEG previews (seed 20260501 primary)
    primary_seed = 20260501
    col_labels = [f"{image_to_category[iid][:13]}" for iid in cohort_ids]

    def _render_regime_grid(
        specs: list[tuple[str, str, np.ndarray, bool, str | None]],
        by_seed: dict[int, dict[str, list[Image.Image]]],
        gmetrics: dict[str, Any],
        stem: str,
        title: str,
    ) -> tuple[Path, Path]:
        row_order = [("gt", "Ground Truth")] + [(k, lbl) for k, lbl, _, _, _ in specs]
        img_map = {"gt": gt_imgs, **{k: by_seed[primary_seed][k] for k, _, _, _, _ in specs}}
        subs = {"gt": f"N={len(cohort_ids)}, primary seed={primary_seed} (3-seed metrics)"}
        for k, _, _, _, _ in specs:
            sm = gmetrics[k]["summary_3seed"]
            subs[k] = (
                f"CNX {sm['convnext_pair_mean']*100:.0f}% | DINO {sm['dino_pair_mean']*100:.0f}% | "
                f"CLIP {sm['clip_pair_mean']*100:.0f}% | AppR {sm['app_macro_res_r_mean']:.2f}"
            )
        png_p = args.output_dir / f"{stem}.png"
        jpg_p = args.output_dir / f"{stem}-preview.jpg"
        render_comparison_grid(
            row_order, img_map, col_labels, out_path=png_p, title=title, row_subtitles=subs, cell_size=160
        )
        save_preview_jpeg(png_p, jpg_p, max_width=1800, quality=85)
        return png_p, jpg_p

    grid_1tr_png, grid_1tr_jpg = _render_regime_grid(
        gen_specs_1tr,
        imgs_1tr_by_seed,
        gen_metrics_1tr,
        "stage6_1-dino-recovery-1tr-grid",
        f"Stage 6.1 Canonical DINO Recovery — Single-Trial (N={len(cohort_ids)}, seed={primary_seed}; 3-seed metrics)",
    )
    grid_avg_png, grid_avg_jpg = _render_regime_grid(
        gen_specs_avg,
        imgs_avg_by_seed,
        gen_metrics_avg,
        "stage6_1-dino-recovery-avg-grid",
        f"Stage 6.1 Canonical DINO Recovery — Averaged Trials (N={len(cohort_ids)}, seed={primary_seed}; 3-seed metrics)",
    )

    final_decoder_sha = canonical_decoder.parameter_sha256()
    if final_decoder_sha != frozen_decoder_sha_initial:
        raise RuntimeError("Frozen canonical decoder parameter SHA-256 changed at end of run!")

    report = {
        "stage": "6.1_canonical_dino_recovery",
        "architecture_constraint": "EEG -> UBM -> DINOv2-L16 -> frozen ImageOnlyAdapter -> frozen SDXL-Turbo (ZERO direct EEG->CLIP bypass)",
        "experiment_config": {
            "preset": args.preset,
            "adapt_lr": float(args.adapt_lr),
            "batch_size": int(args.batch_size),
            "max_epochs": int(args.max_epochs),
            "patience": int(args.patience),
            "lambda_contrastive": float(args.lambda_contrastive),
            "lambda_angular": float(args.lambda_angular),
            "lambda_regression": float(args.lambda_regression),
            "init_temperature": float(args.init_temperature),
            "split_seed": int(args.split_seed),
            "train_seed": int(args.train_seed),
            "gen_seeds": gen_seeds,
            "num_inference_steps": int(args.num_inference_steps),
        },
        "verified_hashes": {
            "neuro_cache_sha256": neuro_sha,
            "annotations_sha256": annot_sha,
            "bound_clip_eval_bank_sha256": clip_bank.tensor_sha256,
            "frozen_canonical_decoder_sha256_before": frozen_decoder_sha_initial,
            "frozen_canonical_decoder_sha256_after": final_decoder_sha,
            "frozen_decoder_unchanged": final_decoder_sha == frozen_decoder_sha_initial,
            "run_a_incumbent_ckpt_sha256": inc_ckpt_sha,
            "run_a0_split_matched_ckpt_sha256": a0_meta.get("backbone_checkpoint_sha256"),
            "run_c_canonical_dino_ckpt_sha256": c_meta.get("backbone_checkpoint_sha256"),
        },
        "splits": {
            "n_train_fit_trials": len(train_fit_ids),
            "n_train_fit_unique": len(splits["train_fit_image_ids"]),
            "n_dev_select_trials": len(dev_sel_ids),
            "n_dev_select_unique": len(splits["dev_select_image_ids"]),
            "n_dev_calib_trials": len(dev_cal_ids),
            "n_dev_calib_unique": len(splits["dev_calib_image_ids"]),
            "n_val_holdout_trials": len(val_h_ids),
            "n_val_holdout_unique": len(set(val_h_ids)),
            "n_val_multirep_trials": len(val_m_ids),
            "n_val_multirep_unique": len(set(val_m_ids)),
            "digests": splits["digests"],
        },
        "auxiliary_category_support_audit": category_support_audit,
        "training_runs": {
            "run_a0_incumbent_loss": {
                k: v for k, v in a0_meta.items() if k != "target_meta"
            },
            "run_c_canonical_dino": {
                k: v for k, v in c_meta.items() if k != "target_meta"
            },
        },
        "full_gallery_evaluation": {
            "single_trial": {k: _strip_private(v) for k, v in eval_1tr.items()},
            "single_trial_frozen_adapter_clip": {k: _strip_private(v) for k, v in clip_1tr.items()},
            "averaged": {k: _strip_private(v) for k, v in eval_avg.items()},
            "averaged_frozen_adapter_clip": {k: _strip_private(v) for k, v in clip_avg.items()},
            "paired_bootstrap_95ci": bootstrap_full,
        },
        "generation_cohort_3seed": {
            "n_cohort": len(cohort_ids),
            "cohort_image_ids": cohort_ids,
            "cohort_categories": [image_to_category[iid] for iid in cohort_ids],
            "seeds": gen_seeds,
            "single_trial": gen_metrics_1tr,
            "averaged": gen_metrics_avg,
            "paired_bootstrap_95ci": gen_bootstrap,
            "grids": {
                "single_trial_png": str(grid_1tr_png),
                "single_trial_preview_jpg": str(grid_1tr_jpg),
                "averaged_png": str(grid_avg_png),
                "averaged_preview_jpg": str(grid_avg_jpg),
            },
        },
        "wall_time_s": time.perf_counter() - t0,
    }
    out_json = args.output_dir / "stage6_1_dino_recovery_report.json"
    with atomic_path(out_json) as tmp:
        tmp.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[S6.1] Complete! Saved report -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
