#!/usr/bin/env python3
"""Stage 7.05 — Historical Semantic Recovery & DINOv2-Base Diffusion Feasibility Audit.

Implements all parts A–F cleanly with config-bound atomic checkpoints and full cache reuse:
  Part A: Recover & evaluate historical Stage 5/6.1 Run A, Run A0, and Run C checkpoints on
          matched val_holdout (1tr), val_multirep (avg), and dev_calib in BOTH standardized
          and native-centered geometry; compare against independent Run-C regression head
          sharing AttentivePool features (frozen-A0-pool and jointly-trained dual-head).
  Part B: Matched DINO model-size & layer probes reusing Stage 7.0 UBM-LoRA L12 features
          across 4 visual teachers:
            1. Historical DINOv2-Large (no registers, controlled rae_bicubic_224 + meta_resize256_crop224)
            2. RAE DINOv2-Large (with registers, reused from Stage 7.0 cache)
            3. RAE DINOv2-Base (with registers, RecoveryRAE("base"), layers 2,4,6,8,10,12)
            4. DINOv2-Small (with registers, global probes, layers 2,4,6,8,10,12)
          Pilot on sub-01/05/08, then 9-subject confirmation (sub-01..sub-09).
  Part C: Pin & verify official nyu-visionx/RAE-collections Base DiT-DH-XL, stat.pt,
          encoder/register/normalization parity, and exact Base autoencoder oracle.
  Part D: Image-only + EEG diffusion recovery benchmark on 128 fixed dev_calib stimuli
          across 7 regimes (+ affine-calibrated EEG + shuffled EEG) x 5 strengths
          [0.0, 0.05, 0.10, 0.20, 0.35] using unconditional (y_null=1000) Euler ODE,
          measuring latent/pixel/ConvNeXt/matched-minus-shuffled/diversity/latency + grids.
  Part E: Image-grouped 5-fold OOF multi-layer complementarity test into Base & Large native targets.
  Part F: Save stage7_05_report.json, plots, and visual reconstruction grids.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from safetensors import safe_open
from safetensors.numpy import load_file as load_safetensors_np
from safetensors.torch import save_file as save_safetensors_pt

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_stage6_2_native_rae as s62
import run_stage7_0_predictability as s70
import train_stage3f_recovery as f3
from mindseye.cache import atomic_path, sha256_file, write_json
from mindseye.generation.recovery_rae import RecoveryRAE
from mindseye.stage5_eval import average_predictions_by_stimulus
from mindseye.stage5_gen import encode_independent_convnext
from mindseye.stage5_targets import extract_meta_dinov2_targets
from mindseye.stage5_ubm import (
    PRESETS,
    ClipLoss,
    TargetStandardScaler,
    UBMDownstreamModel,
    UniqueStimulusBatchSampler,
    build_optimizer_and_scheduler,
    load_stage5_artifact,
    save_stage5_artifact,
)
from mindseye.stage6_1_dino import (
    CanonicalDINOLoss,
    partition_development_images_disjoint,
    save_preview_jpeg,
)
from mindseye.stage6_2_rae import derange_by_image_id
from mindseye.stage7_05_dit import (
    RAE_BASE_DEFAULT_NUM_STEPS,
    RAE_BASE_NULL_CLASS,
    RAE_BASE_TIME_DIST_SHIFT,
    SharedAttentiveDualHead,
    compute_effective_rank,
    evaluate_global_standardized_and_native,
    extract_and_cache_generic_dino_bank,
    from_dit_normalized_latent,
    load_generic_dino_layer,
    load_rae_base_dit_and_stats,
    refine_latent_with_rae_dit,
    to_dit_normalized_latent,
    verify_base_rae_dit_compatibility,
)
from mindseye.stage7_predictability import (
    RIDGE_ALPHAS,
    EmpiricalResidualNoiseModel,
    SVDRidgeDesign,
    cross_fit_oof_ridge,
    evaluate_global_predictions,
    evaluate_incremental_spatial_predictability,
    evaluate_spatial_predictions,
    fit_predict_svd_ridge_multi_alpha,
    fit_visual_subspace,
)
from mindseye.stage7_targets import (
    DiskIntermediateDINOStore,
    _load_rgb_batch,
    decompose_dino_patches,
    enforce_zero_spatial_mean,
    pool_spatial_residuals,
    recompose_dino_patches,
    upsample_spatial_grid_tokens,
)

PILOT_SUBJECTS = ("sub-01", "sub-05", "sub-08")
ALL_TRAIN_SUBJECTS = tuple(f"sub-{i:02d}" for i in range(1, 10))
LARGE_LAYERS = (4, 8, 12, 16, 20, 24)
BASE_SMALL_LAYERS = (2, 4, 6, 8, 10, 12)
DIFFUSION_STRENGTHS = (0.0, 0.05, 0.10, 0.20, 0.35)


def _config_digest(payload: Mapping[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _load_ckpt(path: Path, expected_digest: str) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("config_digest") == expected_digest:
            return data
    except Exception:
        return None
    return None


def _save_ckpt(path: Path, expected_digest: str, payload: dict[str, Any]) -> None:
    out = dict(payload)
    out["config_digest"] = expected_digest
    write_json(path, out)


def _select_ridge_alpha_global_std_and_native(
    design: SVDRidgeDesign,
    y_train: torch.Tensor,
    x_sel: torch.Tensor,
    y_sel: torch.Tensor,
    x_cal: torch.Tensor,
    y_cal: torch.Tensor,
    *,
    alphas: Sequence[float] = RIDGE_ALPHAS,
) -> dict[str, Any]:
    """Select ridge alpha strictly on `dev_select` centered cosine, evaluate `dev_calib` in
    BOTH standardized and native-centered retrieval/geometry metrics."""
    y_tr_mean = y_train.float().mean(dim=0, keepdim=True)
    y_tr_std = torch.clamp(y_train.float().std(dim=0, unbiased=True, keepdim=True), min=1e-6)
    x_sel_v = design.project_eval(x_sel)
    x_cal_v = design.project_eval(x_cal)
    sel_preds, _ = fit_predict_svd_ridge_multi_alpha(design, y_train, x_sel_v, alphas=alphas)
    dev = next(iter(sel_preds.values())).device
    y_sel_c = y_sel.to(device=dev, dtype=torch.float32) - y_tr_mean.to(device=dev)

    best_alpha = float(alphas[0])
    best_score = -1e9
    for a in alphas:
        af = float(a)
        p_c = sel_preds[af] - y_tr_mean.to(device=dev)
        sc = float(F.cosine_similarity(p_c, y_sel_c, dim=1, eps=1e-8).mean().item())
        if sc > best_score:
            best_score = sc
            best_alpha = af

    cal_preds, _ = fit_predict_svd_ridge_multi_alpha(design, y_train, x_cal_v, alphas=(best_alpha,))
    cal_pred = cal_preds[best_alpha].detach().cpu()
    sel_pred = sel_preds[best_alpha].detach().cpu()
    sel_metrics = evaluate_global_standardized_and_native(sel_pred, y_sel, y_tr_mean, y_tr_std)
    cal_metrics = evaluate_global_standardized_and_native(cal_pred, y_cal, y_tr_mean, y_tr_std)
    return {
        "best_alpha": best_alpha,
        "dev_select": sel_metrics,
        "dev_calib": cal_metrics,
        "select_pred": sel_pred,
        "calib_pred": cal_pred,
    }


def _select_ridge_alpha_spatial(
    design: SVDRidgeDesign,
    y_train: torch.Tensor,
    x_sel: torch.Tensor,
    y_sel: torch.Tensor,
    x_cal: torch.Tensor,
    y_cal: torch.Tensor,
    calib_image_ids: Sequence[str],
    *,
    alphas: Sequence[float] = RIDGE_ALPHAS,
) -> dict[str, Any]:
    x_sel_v = design.project_eval(x_sel)
    x_cal_v = design.project_eval(x_cal)
    sel_preds, _ = fit_predict_svd_ridge_multi_alpha(design, y_train, x_sel_v, alphas=alphas)
    dev = next(iter(sel_preds.values())).device
    y_sel_dev = y_sel.to(device=dev, dtype=torch.float32)
    y_sel_zm = (y_sel_dev - y_sel_dev.mean(dim=1, keepdim=True)).flatten(1)
    best_alpha = float(alphas[0])
    best_score = -1e9
    for a in alphas:
        af = float(a)
        p_dev = sel_preds[af]
        p_zm = (p_dev - p_dev.mean(dim=1, keepdim=True)).flatten(1)
        sc = float(F.cosine_similarity(p_zm, y_sel_zm, dim=1, eps=1e-8).mean().item())
        if sc > best_score:
            best_score = sc
            best_alpha = af
    cal_preds, _ = fit_predict_svd_ridge_multi_alpha(design, y_train, x_cal_v, alphas=(best_alpha,))
    cal_pred = enforce_zero_spatial_mean(cal_preds[best_alpha].detach().cpu())
    sel_pred = enforce_zero_spatial_mean(sel_preds[best_alpha].detach().cpu())
    return {
        "best_alpha": best_alpha,
        "dev_select": evaluate_spatial_predictions(sel_pred, y_sel),
        "dev_calib": evaluate_spatial_predictions(cal_pred, y_cal, image_ids=calib_image_ids),
        "select_pred": sel_pred,
        "calib_pred": cal_pred,
    }


def _strip_tensors(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_tensors(v) for k, v in obj.items() if not isinstance(v, torch.Tensor)}
    if isinstance(obj, list):
        return [_strip_tensors(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


# ---------------------------------------------------------------------------
# PART A: Historical Semantic Recovery & Dual-Head Comparison
# ---------------------------------------------------------------------------


@torch.no_grad()
def _predict_ubm_tokens_and_readout(
    model: UBMDownstreamModel,
    x: torch.Tensor,
    pos_single: torch.Tensor,
    device: torch.device,
    batch_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(pooled_768 [N, 768], pred_scaled [N, out_dim])` from a Stage 5 UBMDownstreamModel."""
    model.eval()
    pooled_all, pred_all = [], []
    for i in range(0, len(x), batch_size):
        xb = x[i : i + batch_size].to(device=device, dtype=torch.float32)
        pb = pos_single.unsqueeze(0).expand(len(xb), -1, -1).to(device=device, dtype=torch.float32)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            tok = model.backbone(x=xb, channel_positions=pb)
            pooled = model.readout.pool(tok)
            pred = model.readout.proj(pooled)
        pooled_all.append(pooled.float().cpu())
        pred_all.append(pred.float().cpu())
    return torch.cat(pooled_all, dim=0), torch.cat(pred_all, dim=0)


def _eval_predictions_on_splits(
    pred_native_val1tr: torch.Tensor,
    val1tr_ids: Sequence[str],
    pred_native_valmrep: torch.Tensor,
    valmrep_ids: Sequence[str],
    pred_native_devcal: torch.Tensor,
    devcal_ids: Sequence[str],
    raw_targets: Mapping[str, np.ndarray],
    train_mean: torch.Tensor,
    train_std: torch.Tensor,
) -> dict[str, Any]:
    """Evaluate single-trial `val_holdout`, averaged `val_multirep`, and `dev_calib`."""
    # Single-trial val_holdout
    gt_1tr = torch.from_numpy(np.stack([raw_targets[i] for i in val1tr_ids], axis=0))
    # Deduplicated gallery for val_holdout (exact Stage 5/6.1 evaluation!)
    uniq_1tr = sorted(set(val1tr_ids))
    id_to_g1 = {iid: idx for idx, iid in enumerate(uniq_1tr)}
    gal_1tr = torch.from_numpy(np.stack([raw_targets[i] for i in uniq_1tr], axis=0))
    true_idx_1tr = np.asarray([id_to_g1[i] for i in val1tr_ids], dtype=np.int64)

    def _eval_against_gallery(pred_nat: torch.Tensor, gt_row: torch.Tensor, gal_nat: torch.Tensor, true_idx: np.ndarray) -> dict[str, float]:
        mu = train_mean.view(1, -1).float()
        sd = torch.clamp(train_std.view(1, -1).float(), min=1e-8)
        p_c = pred_nat.float() - mu
        g_c = gt_row.float() - mu
        gal_c = gal_nat.float() - mu
        p_s = p_c / sd
        g_s = g_c / sd
        gal_s = gal_c / sd

        from mindseye.stage5_eval import _ranks_from_scores, _score_matrix

        n_g = int(gal_nat.shape[0])
        s_std = _score_matrix(p_s.numpy(), gal_s.numpy(), norm_kind="xy")
        ranks_s = _ranks_from_scores(s_std, true_idx)
        s_nat = _score_matrix(p_c.numpy(), gal_c.numpy(), norm_kind="xy")
        ranks_n = _ranks_from_scores(s_nat, true_idx)

        ss_res_n = ((pred_nat.float() - gt_row.float()) ** 2).sum(dim=0)
        ss_tot_n = (g_c**2).sum(dim=0)
        act = ss_tot_n > 1e-10
        nat_r2w = float(1.0 - ss_res_n[act].sum().item() / max(1e-12, ss_tot_n[act].sum().item()))
        std_r2 = float(1.0 - ((p_s - g_s) ** 2).sum().item() / max(1e-12, (g_s**2).sum().item()))
        return {
            "n_trials": float(len(true_idx)),
            "gallery_size": float(n_g),
            "std_pairwise_2way": float(np.mean(1.0 - ranks_s / float(max(1, n_g - 1)))),
            "std_top1": float(np.mean(ranks_s < 1.0)),
            "std_top5": float(np.mean(ranks_s < 5.0)),
            "std_median_rank": float(np.median(ranks_s) + 1.0),
            "std_cosine": float(F.cosine_similarity(p_s, g_s, dim=1, eps=1e-8).mean().item()),
            "std_r2": std_r2,
            "native_centered_pairwise_2way": float(np.mean(1.0 - ranks_n / float(max(1, n_g - 1)))),
            "native_centered_top1": float(np.mean(ranks_n < 1.0)),
            "native_centered_top5": float(np.mean(ranks_n < 5.0)),
            "native_centered_median_rank": float(np.median(ranks_n) + 1.0),
            "native_centered_cosine": float(F.cosine_similarity(p_c, g_c, dim=1, eps=1e-8).mean().item()),
            "native_r2_weighted": nat_r2w,
            "centered_norm_ratio": float(p_c.norm(dim=1).mean().item() / max(1e-8, g_c.norm(dim=1).mean().item())),
            "pred_effective_rank_std": compute_effective_rank(p_s),
            "pred_effective_rank_native": compute_effective_rank(p_c),
        }

    # Averaged val_multirep (average predictions per unique stimulus!)
    avg_pred_np, avg_ids, _ = average_predictions_by_stimulus(pred_native_valmrep.numpy(), list(valmrep_ids))
    avg_pred = torch.from_numpy(avg_pred_np.astype(np.float32))
    gt_avg = torch.from_numpy(np.stack([raw_targets[i] for i in avg_ids], axis=0))

    # Averaged dev_calib
    cal_pred_np, cal_ids, _ = average_predictions_by_stimulus(pred_native_devcal.numpy(), list(devcal_ids))
    cal_pred = torch.from_numpy(cal_pred_np.astype(np.float32))
    gt_cal = torch.from_numpy(np.stack([raw_targets[i] for i in cal_ids], axis=0))

    return {
        "val_holdout_1tr": _eval_against_gallery(pred_native_val1tr, gt_1tr, gal_1tr, true_idx_1tr),
        "val_multirep_avg": evaluate_global_standardized_and_native(avg_pred, gt_avg, train_mean, train_std),
        "dev_calib_avg": evaluate_global_standardized_and_native(cal_pred, gt_cal, train_mean, train_std),
    }


def run_part_a_historical_recovery(
    args: argparse.Namespace,
    out_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Part A: Evaluate existing Run A / Run A0 / Run C + train shared-pool Run-C head comparators."""
    cfg_digest = _config_digest(
        {
            "part": "A_v1",
            "sub01_s5_neuro": str(args.sub01_s5_neuro_cache_json),
            "run_a_dir": str(args.run_a_dir),
            "run_a0_dir": str(args.run_a0_dir),
            "run_c_dir": str(args.run_c_dir),
            "split_seed": int(args.split_seed),
            "train_seed": int(args.seed),
            "dual_max_epochs": int(args.dual_max_epochs),
        }
    )
    ckpt_path = out_dir / "part_a_ckpt.json"
    cached = _load_ckpt(ckpt_path, cfg_digest)
    if cached is not None:
        print(f"[S7.05:PartA] Resumed verified checkpoint {ckpt_path.name}", flush=True)
        return cached

    t0 = time.time()
    neuro_meta = json.loads(args.sub01_s5_neuro_cache_json.read_text(encoding="utf-8"))
    raw_st = neuro_meta.get("safetensors_path") or neuro_meta.get("tensor_file")
    st_path = Path(raw_st) if raw_st else args.sub01_s5_neuro_cache_json.with_suffix(".safetensors")
    if not st_path.is_file():
        st_path = args.sub01_s5_neuro_cache_json.with_suffix(".safetensors")
    nt = load_safetensors_np(str(st_path))

    train_x = torch.from_numpy(nt["train_x"]).float()
    val1_x = torch.from_numpy(nt["val_holdout_x"]).float()
    valm_x = torch.from_numpy(nt["val_multirep_x"]).float()
    pos_single = torch.from_numpy(nt["channel_positions_mni_m"]).float()

    train_ids_all = [str(r["image_id"]) for r in neuro_meta["train_rows"]]
    val1_ids = [str(r["image_id"]) for r in neuro_meta["val_holdout_rows"]]
    valm_ids = [str(r["image_id"]) for r in neuro_meta["val_multirep_rows"]]

    # Exact Stage 6.1 Run A0 disjoint split of training images into (train_fit, dev_select, dev_calib)
    forbidden_eval = sorted(set(val1_ids) | set(valm_ids))
    dev_splits = partition_development_images_disjoint(
        train_ids_all,
        forbidden_eval_ids=forbidden_eval,
        select_fraction=0.10,
        calib_fraction=0.10,
        seed=int(args.split_seed),
    )
    tr_fit_set = set(str(i) for i in dev_splits["train_fit_image_ids"])
    dev_sel_set = set(str(i) for i in dev_splits["dev_select_image_ids"])
    dev_cal_set = set(str(i) for i in dev_splits["dev_calib_image_ids"])

    tr_fit_idx = [i for i, iid in enumerate(train_ids_all) if iid in tr_fit_set]
    dev_sel_idx = [i for i, iid in enumerate(train_ids_all) if iid in dev_sel_set]
    dev_cal_idx = [i for i, iid in enumerate(train_ids_all) if iid in dev_cal_set]

    tr_fit_x = train_x[tr_fit_idx]
    tr_fit_ids = [train_ids_all[i] for i in tr_fit_idx]
    dev_sel_x = train_x[dev_sel_idx]
    dev_sel_ids = [train_ids_all[i] for i in dev_sel_idx]
    dev_cal_x = train_x[dev_cal_idx]
    dev_cal_ids = [train_ids_all[i] for i in dev_cal_idx]

    # Build image path map for all sub-01 images from neuro_meta rows (reusing Stage 5 meta_dinov2 cache!)
    image_map: dict[str, str] = {}
    for key in ("train_rows", "val_holdout_rows", "val_multirep_rows"):
        for r in neuro_meta.get(key, []):
            iid = str(r["image_id"])
            raw_p = r.get("stimulus_path") or r.get("image_path")
            if iid not in image_map and raw_p:
                image_map[iid] = s70._resolve_stimulus_path(str(raw_p), args.things_root)
    all_needed_ids = sorted(set(train_ids_all) | set(val1_ids) | set(valm_ids))
    raw_targets, meta_target_info = extract_meta_dinov2_targets(
        image_map, all_needed_ids, args.meta_visual_cache, device=str(device), batch_size=64
    )

    tr_fit_y_raw = torch.from_numpy(np.stack([raw_targets[i] for i in tr_fit_ids], axis=0))
    ref_scaler = TargetStandardScaler.fit(tr_fit_y_raw)
    ref_mean = ref_scaler.mean.float()
    ref_std = ref_scaler.scale.float()

    results: dict[str, Any] = {
        "split_counts": {
            "train_fit_trials": len(tr_fit_ids),
            "train_fit_unique_images": len(tr_fit_set),
            "dev_select_trials": len(dev_sel_ids),
            "dev_select_unique_images": len(dev_sel_set),
            "dev_calib_trials": len(dev_cal_ids),
            "dev_calib_unique_images": len(dev_cal_set),
            "val_holdout_trials": len(val1_ids),
            "val_holdout_unique_images": len(set(val1_ids)),
            "val_multirep_trials": len(valm_ids),
            "val_multirep_unique_images": len(set(valm_ids)),
        },
        "target_meta": {
            "model_name": meta_target_info.get("model_name"),
            "resolved_layer_index": meta_target_info.get("resolved_layer_index"),
            "n_tokens_averaged": meta_target_info.get("n_tokens_averaged"),
            "tensor_sha256": meta_target_info.get("tensor_sha256"),
        },
        "models": {},
    }

    # 1. Evaluate existing checkpoints BEFORE any retraining (Run A, Run A0, Run C)
    a0_pooled_cache: dict[str, torch.Tensor] = {}
    for name, adir, note in (
        ("run_a_historical", args.run_a_dir, "Historical Stage 5 incumbent (trained on full train split)"),
        ("run_a0_split_matched", args.run_a0_dir, "Stage 6.1 split-matched ClipLoss(norm_kind=y, temp=False)"),
        ("run_c_canonical_dino", args.run_c_dir, "Stage 6.1 split-matched CanonicalDINOLoss"),
    ):
        if not (adir / "metadata.json").is_file() or not (adir / "readout.safetensors").is_file():
            results["models"][name] = {"status": "missing", "artifact_dir": str(adir)}
            print(f"[S7.05:PartA] Checkpoint missing: {name} at {adir}", flush=True)
            continue
        print(f"[S7.05:PartA] Evaluating existing checkpoint: {name} ({adir})", flush=True)
        model, scaler, meta = load_stage5_artifact(adir, device=device)
        p_tr_pool, _ = (
            _predict_ubm_tokens_and_readout(model, tr_fit_x, pos_single, device)
            if name == "run_a0_split_matched"
            else (None, None)
        )
        p_sel_pool, _ = (
            _predict_ubm_tokens_and_readout(model, dev_sel_x, pos_single, device)
            if name == "run_a0_split_matched"
            else (None, None)
        )
        p_cal_pool, pred_cal_s = _predict_ubm_tokens_and_readout(model, dev_cal_x, pos_single, device)
        p_v1_pool, pred_v1_s = _predict_ubm_tokens_and_readout(model, val1_x, pos_single, device)
        p_vm_pool, pred_vm_s = _predict_ubm_tokens_and_readout(model, valm_x, pos_single, device)

        if name == "run_a0_split_matched":
            a0_pooled_cache = {
                "train_fit": p_tr_pool,
                "dev_select": p_sel_pool,
                "dev_calib": p_cal_pool,
                "val_holdout": p_v1_pool,
                "val_multirep": p_vm_pool,
            }

        pred_v1_nat = scaler.inverse_transform(pred_v1_s)
        pred_vm_nat = scaler.inverse_transform(pred_vm_s)
        pred_cal_nat = scaler.inverse_transform(pred_cal_s)
        eval_res = _eval_predictions_on_splits(
            pred_v1_nat, val1_ids, pred_vm_nat, valm_ids, pred_cal_nat, dev_cal_ids,
            raw_targets, scaler.mean, scaler.scale,
        )
        results["models"][name] = {
            "status": "evaluated_existing",
            "note": note,
            "artifact_dir": str(adir),
            "metrics": eval_res,
        }
        del model
        torch.cuda.empty_cache()

    # 2. Independent Run-C regression head trained on FROZEN Run A0 AttentivePool features (zero backbone drift!)
    if a0_pooled_cache:
        print("[S7.05:PartA] Training independent Run-C linear projection on frozen Run A0 AttentivePool features...", flush=True)
        torch.manual_seed(int(args.seed))
        reg_head = nn.Linear(int(a0_pooled_cache["train_fit"].shape[1]), int(tr_fit_y_raw.shape[1])).to(device)
        loss_c = CanonicalDINOLoss(
            lambda_contrastive=1.0, lambda_angular=1.0, lambda_regression=1.0,
            init_temperature=0.07, learnable_temperature=True, symmetric=True,
        ).to(device)
        opt = torch.optim.AdamW(list(reg_head.parameters()) + list(loss_c.parameters()), lr=1e-3, weight_decay=1e-4)
        y_tr_std = ref_scaler.transform(tr_fit_y_raw)
        y_sel_raw = torch.from_numpy(np.stack([raw_targets[i] for i in dev_sel_ids], axis=0))
        sampler = UniqueStimulusBatchSampler(tr_fit_ids, batch_size=256, drop_last=True, seed=int(args.seed))
        best_score, best_sd = -1e9, None
        for ep in range(25):
            reg_head.train()
            sampler.set_epoch(ep)
            for b_idx in sampler:
                xb = a0_pooled_cache["train_fit"][b_idx].to(device)
                yb = y_tr_std[b_idx].to(device)
                opt.zero_grad(set_to_none=True)
                loss = loss_c(reg_head(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(reg_head.parameters(), 1.0)
                opt.step()
            reg_head.eval()
            with torch.no_grad():
                p_sel_nat = ref_scaler.inverse_transform(reg_head(a0_pooled_cache["dev_select"].to(device)).cpu())
                avg_s_np, avg_s_ids, _ = average_predictions_by_stimulus(p_sel_nat.numpy(), dev_sel_ids)
                gt_s = torch.from_numpy(np.stack([raw_targets[i] for i in avg_s_ids], axis=0))
                m_s = evaluate_global_standardized_and_native(torch.from_numpy(avg_s_np), gt_s, ref_mean, ref_std)
                sc = m_s["std_pairwise_2way"] + 0.5 * m_s["native_centered_cosine"]
                if sc > best_score:
                    best_score = sc
                    best_sd = copy.deepcopy(reg_head.state_dict())
        reg_head.load_state_dict(best_sd)
        reg_head.eval()
        with torch.no_grad():
            pv1 = ref_scaler.inverse_transform(reg_head(a0_pooled_cache["val_holdout"].to(device)).cpu())
            pvm = ref_scaler.inverse_transform(reg_head(a0_pooled_cache["val_multirep"].to(device)).cpu())
            pcal = ref_scaler.inverse_transform(reg_head(a0_pooled_cache["dev_calib"].to(device)).cpu())
        results["models"]["a0_frozen_pool_runc_head"] = {
            "status": "trained_linear_head_on_frozen_a0_pool",
            "note": "Independent Run-C regression head trained on Run A0's frozen 768-d AttentivePool features (zero retrieval loss!)",
            "metrics": _eval_predictions_on_splits(
                pv1, val1_ids, pvm, valm_ids, pcal, dev_cal_ids, raw_targets, ref_mean, ref_std
            ),
        }
        del reg_head, loss_c
        torch.cuda.empty_cache()

    # 3. Joint Dual-Head UBM LP-LoRA (exact Stage 5 preset + shared AttentivePool -> ClipLoss head + Run-C head)
    dual_dir = out_dir / "run_a0_dual_head"
    dual_ckpt = dual_dir / "dual_head_state.pt"
    print("[S7.05:PartA] Training/evaluating Run A0 Joint Dual-Head (shared AttentivePool: ClipLoss + CanonicalDINOLoss)...", flush=True)
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    base_model = UBMDownstreamModel.from_pretrained_ubm(
        preset="lplora-r8_no-agg_attentive", size="base", revision="v0.1", out_dim=int(tr_fit_y_raw.shape[1]), num_heads=8
    ).to(device)
    dual_readout = SharedAttentiveDualHead(emb_dim=768, out_dim=int(tr_fit_y_raw.shape[1]), num_heads=8).to(device)
    base_model.readout = dual_readout  # share exact UBMDownstreamModel backbone/LoRA lifecycle

    clip_loss_fn = ClipLoss(norm_kind="y", temperature=False, symmetric=False).to(device)
    runc_loss_fn = CanonicalDINOLoss(
        lambda_contrastive=1.0, lambda_angular=1.0, lambda_regression=1.0,
        init_temperature=0.07, learnable_temperature=True, symmetric=True,
    ).to(device)
    y_tr_std = ref_scaler.transform(tr_fit_y_raw)

    if dual_ckpt.is_file():
        sd = torch.load(dual_ckpt, map_location="cpu", weights_only=False)
        base_model.backbone.load_state_dict(sd["backbone"], strict=False)
        dual_readout.load_state_dict(sd["readout"])
    else:
        sampler = UniqueStimulusBatchSampler(tr_fit_ids, batch_size=256, drop_last=True, seed=int(args.seed))
        optimizer, scheduler = build_optimizer_and_scheduler(
            base_model,
            "lplora-r8_no-agg_attentive",
            steps_per_epoch=len(sampler),
            max_epochs=int(args.dual_max_epochs),
            adapt_lr_override=1e-4,
        )
        loss_opt = torch.optim.Adam([p for p in runc_loss_fn.parameters() if p.requires_grad], lr=1e-3)
        unfreeze_ep = PRESETS["lplora-r8_no-agg_attentive"]["unfreeze_at_epoch"]
        best_score = -1e9
        best_ep = -1
        best_readout_sd = None
        best_lora_sd = None
        no_imp = 0

        for ep in range(int(args.dual_max_epochs)):
            if unfreeze_ep is not None and ep == unfreeze_ep:
                base_model.set_phase("adapt")
            base_model.train()
            sampler.set_epoch(ep)
            ep_clip, ep_runc, n_b = 0.0, 0.0, 0
            for b_idx in sampler:
                xb = tr_fit_x[b_idx].to(device=device, dtype=torch.float32)
                pb = pos_single.unsqueeze(0).expand(len(xb), -1, -1).to(device=device, dtype=torch.float32)
                yb = y_tr_std[b_idx].to(device=device, dtype=torch.float32)
                optimizer.zero_grad(set_to_none=True)
                loss_opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    tok = base_model.backbone(x=xb, channel_positions=pb)
                    p_clip, p_reg = dual_readout(tok)
                l_clip = clip_loss_fn(p_clip.float(), yb)
                l_runc = runc_loss_fn(p_reg.float(), yb)
                loss = l_clip + 0.5 * l_runc
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in base_model.parameters() if p.requires_grad], 1.0
                )
                optimizer.step()
                loss_opt.step()
                scheduler.step()
                ep_clip += float(l_clip.item())
                ep_runc += float(l_runc.item())
                n_b += 1

            # Evaluate strictly on dev_select
            base_model.eval()
            sel_c_list, sel_r_list = [], []
            with torch.no_grad():
                for i in range(0, len(dev_sel_x), 128):
                    xb = dev_sel_x[i : i + 128].to(device=device, dtype=torch.float32)
                    pb = pos_single.unsqueeze(0).expand(len(xb), -1, -1).to(device=device, dtype=torch.float32)
                    with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        tok = base_model.backbone(x=xb, channel_positions=pb)
                        pc, pr = dual_readout(tok)
                    sel_c_list.append(ref_scaler.inverse_transform(pc.float().cpu()))
                    sel_r_list.append(ref_scaler.inverse_transform(pr.float().cpu()))
            sc_np, sc_ids, _ = average_predictions_by_stimulus(torch.cat(sel_c_list).numpy(), dev_sel_ids)
            sr_np, sr_ids, _ = average_predictions_by_stimulus(torch.cat(sel_r_list).numpy(), dev_sel_ids)
            gt_s = torch.from_numpy(np.stack([raw_targets[i] for i in sc_ids], axis=0))
            mc = evaluate_global_standardized_and_native(torch.from_numpy(sc_np), gt_s, ref_mean, ref_std)
            mr = evaluate_global_standardized_and_native(torch.from_numpy(sr_np), gt_s, ref_mean, ref_std)
            score = mc["std_pairwise_2way"] + 0.5 * mr["native_centered_cosine"]
            print(
                f"[S7.05:DualHead ep={ep:02d}] l_clip={ep_clip/max(1,n_b):.3f} l_runc={ep_runc/max(1,n_b):.3f} "
                f"sel_clip_2w={mc['std_pairwise_2way']:.4f} sel_reg_cos={mr['native_centered_cosine']:.4f} "
                f"sel_reg_r2w={mr['native_r2_weighted']:.4f}",
                flush=True,
            )
            if score > best_score:
                best_score = score
                best_ep = ep
                best_readout_sd = copy.deepcopy(dual_readout.state_dict())
                best_lora_sd = {
                    k: v.detach().cpu().clone()
                    for k, v in base_model.backbone.state_dict().items()
                    if "lora" in k.lower()
                }
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= 6 and ep >= 10:
                    break

        dual_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"best_epoch": best_ep, "backbone": best_lora_sd, "readout": best_readout_sd},
            dual_ckpt,
        )
        base_model.backbone.load_state_dict(best_lora_sd, strict=False)
        dual_readout.load_state_dict(best_readout_sd)

    @torch.no_grad()
    def _pred_dual(x_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        base_model.eval()
        cs, rs = [], []
        for i in range(0, len(x_in), 128):
            xb = x_in[i : i + 128].to(device=device, dtype=torch.float32)
            pb = pos_single.unsqueeze(0).expand(len(xb), -1, -1).to(device=device, dtype=torch.float32)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                tok = base_model.backbone(x=xb, channel_positions=pb)
                pc, pr = dual_readout(tok)
            cs.append(ref_scaler.inverse_transform(pc.float().cpu()))
            rs.append(ref_scaler.inverse_transform(pr.float().cpu()))
        return torch.cat(cs, dim=0), torch.cat(rs, dim=0)

    v1_c, v1_r = _pred_dual(val1_x)
    vm_c, vm_r = _pred_dual(valm_x)
    cal_c, cal_r = _pred_dual(dev_cal_x)
    results["models"]["dual_head_clip_branch"] = {
        "status": "trained_joint_dual_head",
        "note": "Shared AttentivePool + ClipLoss(norm_kind=y, temp=False) branch trained jointly with Run-C head",
        "metrics": _eval_predictions_on_splits(v1_c, val1_ids, vm_c, valm_ids, cal_c, dev_cal_ids, raw_targets, ref_mean, ref_std),
    }
    results["models"]["dual_head_runc_branch"] = {
        "status": "trained_joint_dual_head",
        "note": "Shared AttentivePool + CanonicalDINOLoss regression branch trained jointly with ClipLoss head",
        "metrics": _eval_predictions_on_splits(v1_r, val1_ids, vm_r, valm_ids, cal_r, dev_cal_ids, raw_targets, ref_mean, ref_std),
    }
    del base_model, dual_readout, clip_loss_fn, runc_loss_fn
    torch.cuda.empty_cache()

    results["elapsed_sec"] = round(time.time() - t0, 1)
    _save_ckpt(ckpt_path, cfg_digest, results)
    print(f"[S7.05:PartA] Completed in {results['elapsed_sec']}s", flush=True)
    return results


# ---------------------------------------------------------------------------
# PART B: Matched DINO Model-Size & Layer Probes (3 Pilot + 9-Subject Confirm)
# ---------------------------------------------------------------------------


def _load_stage70_ubm_features(
    s70_dir: Path, subject: str, k_per_electrode: int = 32
) -> dict[str, torch.Tensor]:
    p = s70_dir / "ubm_features" / f"ubm_v2_stage6_7_ubm_lora_{subject}_k{k_per_electrode}.pt"
    if not p.is_file():
        raise FileNotFoundError(f"Missing Stage 7.0 UBM feature cache: {p}")
    return torch.load(p, map_location="cpu", weights_only=False)


def _load_subject_splits_and_ubm_designs(
    args: argparse.Namespace,
    subjects: Sequence[str],
    device: torch.device,
) -> tuple[dict[str, dict[str, Any]], dict[str, str], list[str], list[str]]:
    # Exact Stage 6.7 / 7.0 splits derived identically from sub-01 Stage 5 neuro cache
    s1_meta = json.loads(args.sub01_s5_neuro_cache_json.read_text(encoding="utf-8"))
    s1_train_ids = [str(r["image_id"]) for r in s1_meta["train_rows"]]
    dev_eval_ids = sorted(
        {str(r["image_id"]) for r in s1_meta["val_holdout_rows"]}
        | {str(r["image_id"]) for r in s1_meta["val_multirep_rows"]}
    )
    splits = partition_development_images_disjoint(
        s1_train_ids,
        select_fraction=0.10,
        calib_fraction=0.10,
        seed=int(args.split_seed),
        forbidden_eval_ids=dev_eval_ids,
    )
    tr_set = set(str(i) for i in splits["train_fit_image_ids"])
    sel_set = set(str(i) for i in splits["dev_select_image_ids"])
    cal_set = set(str(i) for i in splits["dev_calib_image_ids"])
    eval_set = set(dev_eval_ids)

    stim_manifest = json.loads((args.s70_dir / "stimulus_paths_manifest.json").read_text(encoding="utf-8"))
    raw_map = stim_manifest.get("image_map") or stim_manifest.get("image_path_by_id") or {}
    things_stim_prefix = str(args.things_root / "stimuli") + "/"
    image_path_by_id = {
        str(k): (things_stim_prefix + str(v).split("/stimuli/", 1)[1] if "/stimuli/" in str(v) else str(v))
        for k, v in raw_map.items()
    }

    subj_data: dict[str, dict[str, Any]] = {}
    for subj in subjects:
        meta_path = args.neuro_cache_dir / f"{subj}{args.cache_tag}.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        sp = s70._split_subject_trials(
            meta,
            train_fit_set=tr_set,
            dev_select_set=sel_set,
            dev_calib_set=cal_set,
            dev_eval_set=eval_set,
            first_trial_only=True,
            subject=subj,
        )
        ubm = _load_stage70_ubm_features(args.s70_dir, subj, k_per_electrode=args.k_per_electrode)
        layer_map = ubm["features"]
        feat_l12 = layer_map[12] if 12 in layer_map else layer_map["12"]
        x_tr = feat_l12["x_train"].float()
        x_sel = feat_l12["x_select"].float()
        x_cal = feat_l12["x_calib"].float()
        design = SVDRidgeDesign.fit(x_tr, device=device)
        subj_data[subj] = {
            "split": sp,
            "x_tr": x_tr,
            "x_sel": x_sel,
            "x_cal": x_cal,
            "design": design,
        }
    all_ids = sorted(tr_set | sel_set | cal_set)
    return subj_data, image_path_by_id, sorted(tr_set), all_ids


def run_part_b_model_size_and_layer_probes(
    args: argparse.Namespace,
    out_dir: Path,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Path]]:
    """Part B: Extract/reuse 4 visual teachers and run matched global + spatial + 9-subj probes."""
    banks_dir = out_dir / "dino_banks"
    banks_dir.mkdir(parents=True, exist_ok=True)
    cfg_digest = _config_digest(
        {
            "part": "B_v1",
            "pilot_subjects": list(PILOT_SUBJECTS),
            "all_subjects": list(ALL_TRAIN_SUBJECTS),
            "large_layers": list(LARGE_LAYERS),
            "base_small_layers": list(BASE_SMALL_LAYERS),
            "k_per_electrode": int(args.k_per_electrode),
        }
    )
    ckpt_path = out_dir / "part_b_ckpt.json"
    expected_manifests = {
        "hist_large_noreg_rae224": banks_dir / "hist_large_noreg_rae224_manifest.json",
        "hist_large_noreg_meta256": banks_dir / "hist_large_noreg_meta256_manifest.json",
        "rae_base_wreg_rae224": banks_dir / "rae_base_wreg_rae224_manifest.json",
        "dinov2_small_wreg_rae224": banks_dir / "dinov2_small_wreg_rae224_manifest.json",
    }
    cached_fast = _load_ckpt(ckpt_path, cfg_digest)
    if cached_fast is not None and all(p.is_file() for p in expected_manifests.values()):
        print(f"[S7.05:PartB] Resumed verified checkpoint {ckpt_path.name} (fast path)", flush=True)
        return cached_fast, expected_manifests

    # Load pilot designs (also needed to know exact image IDs & train_fit set)
    pilot_data, image_path_by_id, train_fit_unique, all_dev_ids = _load_subject_splits_and_ubm_designs(
        args, PILOT_SUBJECTS, device
    )

    # Ensure all 3 new DINO banks exist persistently under banks_dir (reused across runs!)
    from transformers import Dinov2Model, Dinov2WithRegistersModel

    bank_manifests: dict[str, Path] = {}

    # 1. Historical DINOv2-Large (no registers) — controlled rae_bicubic_224 AND historical meta_resize256_crop224
    m_hist_ctrl = banks_dir / "hist_large_noreg_rae224_manifest.json"
    m_hist_meta = banks_dir / "hist_large_noreg_meta256_manifest.json"
    if not (m_hist_ctrl.is_file() and m_hist_meta.is_file()):
        print("[S7.05:PartB] Loading facebook/dinov2-large (no registers) for multi-layer bank extraction...", flush=True)
        enc_hl = Dinov2Model.from_pretrained("facebook/dinov2-large").to(device=device, dtype=torch.bfloat16).eval()
        extract_and_cache_generic_dino_bank(
            bank_name="hist_large_noreg_rae224",
            encoder=enc_hl,
            image_ids=all_dev_ids,
            image_paths=image_path_by_id,
            train_fit_image_ids=train_fit_unique,
            layers=LARGE_LAYERS,
            num_special_tokens=1,
            preprocess_mode="rae_bicubic_224",
            cache_dir=banks_dir,
            store_spatial_4x4=True,
            device=device,
            batch_size=args.dino_batch_size,
        )
        extract_and_cache_generic_dino_bank(
            bank_name="hist_large_noreg_meta256",
            encoder=enc_hl,
            image_ids=all_dev_ids,
            image_paths=image_path_by_id,
            train_fit_image_ids=train_fit_unique,
            layers=(4, 12, 16, 24),
            num_special_tokens=1,
            preprocess_mode="meta_resize256_crop224",
            cache_dir=banks_dir,
            store_spatial_4x4=False,
            device=device,
            batch_size=args.dino_batch_size,
        )
        del enc_hl
        torch.cuda.empty_cache()
    bank_manifests["hist_large_noreg_rae224"] = m_hist_ctrl
    bank_manifests["hist_large_noreg_meta256"] = m_hist_meta

    # 2. Official RAE DINOv2-Base (with registers) via RecoveryRAE("base") -> exact encoder + native 16x16 latents!
    m_base = banks_dir / "rae_base_wreg_rae224_manifest.json"
    if not m_base.is_file():
        print("[S7.05:PartB] Loading RecoveryRAE('base') for Base multi-layer + native latent extraction...", flush=True)
        rae_base = RecoveryRAE("base", device=str(device)).load()
        extract_and_cache_generic_dino_bank(
            bank_name="rae_base_wreg_rae224",
            encoder=rae_base.model.encoder,
            image_ids=all_dev_ids,
            image_paths=image_path_by_id,
            train_fit_image_ids=train_fit_unique,
            layers=BASE_SMALL_LAYERS,
            num_special_tokens=5,
            preprocess_mode="rae_bicubic_224",
            cache_dir=banks_dir,
            store_spatial_4x4=True,
            store_native_16x16_last=True,
            device=device,
            batch_size=args.dino_batch_size,
            rae_base_for_native=rae_base,
        )
        del rae_base
        torch.cuda.empty_cache()
    bank_manifests["rae_base_wreg_rae224"] = m_base

    # 3. DINOv2-Small (with registers) — global probes only!
    m_small = banks_dir / "dinov2_small_wreg_rae224_manifest.json"
    if not m_small.is_file():
        print("[S7.05:PartB] Loading facebook/dinov2-with-registers-small for global probes...", flush=True)
        enc_sm = Dinov2WithRegistersModel.from_pretrained(
            "facebook/dinov2-with-registers-small"
        ).to(device=device, dtype=torch.bfloat16).eval()
        extract_and_cache_generic_dino_bank(
            bank_name="dinov2_small_wreg_rae224",
            encoder=enc_sm,
            image_ids=all_dev_ids,
            image_paths=image_path_by_id,
            train_fit_image_ids=train_fit_unique,
            layers=BASE_SMALL_LAYERS,
            num_special_tokens=5,
            preprocess_mode="rae_bicubic_224",
            cache_dir=banks_dir,
            store_spatial_4x4=False,
            device=device,
            batch_size=args.dino_batch_size,
        )
        del enc_sm
        torch.cuda.empty_cache()
    bank_manifests["dinov2_small_wreg_rae224"] = m_small

    cached = _load_ckpt(ckpt_path, cfg_digest)
    if cached is not None:
        print(f"[S7.05:PartB] Resumed verified checkpoint {ckpt_path.name}", flush=True)
        return cached, bank_manifests

    t0 = time.time()
    s70_dino = DiskIntermediateDINOStore(args.s70_dir / "dino_cache")

    def _macro_avg(per_subj: dict[str, dict[str, Any]], split_key: str) -> dict[str, float]:
        keys = list(next(iter(per_subj.values()))[split_key].keys())
        return {
            k: float(np.mean([per_subj[s][split_key][k] for s in per_subj]))
            for k in keys
            if isinstance(per_subj[next(iter(per_subj))][split_key][k], (int, float))
        }

    global_probes: dict[str, dict[str, Any]] = {}

    # Probe helper across subjects for any generic bank
    def _probe_generic_bank_global(
        model_key: str, manifest_p: Path, layers: Sequence[int], target_key: str, subj_map: dict[str, dict[str, Any]]
    ) -> dict[str, Any]:
        out_m: dict[str, Any] = {}
        for l in layers:
            tensors, id2i = load_generic_dino_layer(manifest_p, l, keys=(target_key,))
            y_all = tensors[target_key]
            per_s: dict[str, Any] = {}
            for subj, sinfo in subj_map.items():
                sp = sinfo["split"]
                tr_i = [id2i[i] for i in sp["train_fit_ids"]]
                se_i = [id2i[i] for i in sp["dev_select_ids"]]
                ca_i = [id2i[i] for i in sp["dev_calib_ids"]]
                res = _select_ridge_alpha_global_std_and_native(
                    sinfo["design"], y_all[tr_i], sinfo["x_sel"], y_all[se_i], sinfo["x_cal"], y_all[ca_i]
                )
                per_s[subj] = _strip_tensors(res)
            out_m[f"L{l:02d}"] = {
                "layer": int(l),
                "macro_dev_select": _macro_avg(per_s, "dev_select"),
                "macro_dev_calib": _macro_avg(per_s, "dev_calib"),
                "per_subject": per_s,
            }
            mc = out_m[f"L{l:02d}"]["macro_dev_calib"]
            print(
                f"[S7.05:PartB:{model_key}:L{l:02d}] std_2w={mc['std_pairwise_2way']:.4f} "
                f"nat_2w={mc['native_centered_pairwise_2way']:.4f} nat_cos={mc['native_centered_cosine']:.4f} "
                f"R2w={mc['native_r2_weighted']:.4f} eff_rank={mc['pred_effective_rank_native']:.1f}",
                flush=True,
            )
        return out_m

    # 4 teachers (controlled rae_bicubic_224 + historical meta_resize256_crop224 reference)
    global_probes["hist_large_noreg_rae224_mean_all"] = _probe_generic_bank_global(
        "hist_L_rae224_all", bank_manifests["hist_large_noreg_rae224"], LARGE_LAYERS, "global_mean_all", pilot_data
    )
    global_probes["hist_large_noreg_rae224_patch"] = _probe_generic_bank_global(
        "hist_L_rae224_pat", bank_manifests["hist_large_noreg_rae224"], LARGE_LAYERS, "global_patch_delta", pilot_data
    )
    global_probes["hist_large_noreg_meta256_mean_all"] = _probe_generic_bank_global(
        "hist_L_meta256", bank_manifests["hist_large_noreg_meta256"], (4, 12, 16, 24), "global_mean_all", pilot_data
    )
    global_probes["rae_base_wreg_rae224_mean_all"] = _probe_generic_bank_global(
        "rae_B_all", bank_manifests["rae_base_wreg_rae224"], BASE_SMALL_LAYERS, "global_mean_all", pilot_data
    )
    global_probes["rae_base_wreg_rae224_patch"] = _probe_generic_bank_global(
        "rae_B_pat", bank_manifests["rae_base_wreg_rae224"], BASE_SMALL_LAYERS, "global_patch_delta", pilot_data
    )
    global_probes["dinov2_small_wreg_rae224_mean_all"] = _probe_generic_bank_global(
        "dino_S_all", bank_manifests["dinov2_small_wreg_rae224"], BASE_SMALL_LAYERS, "global_mean_all", pilot_data
    )

    # Also evaluate reused Stage 7.0 RAE DINOv2-Large (wReg_large) in EXACT same std + native metrics!
    rae_large_res: dict[str, Any] = {}
    for l in LARGE_LAYERS:
        sh = s70_dino.load_layer(l, keys=("global_target",), dtype=torch.float32)
        y_all = sh["global_target"]
        id2i = s70_dino.image_id_to_idx
        per_s = {}
        for subj, sinfo in pilot_data.items():
            sp = sinfo["split"]
            tr_i = [id2i[i] for i in sp["train_fit_ids"]]
            se_i = [id2i[i] for i in sp["dev_select_ids"]]
            ca_i = [id2i[i] for i in sp["dev_calib_ids"]]
            res = _select_ridge_alpha_global_std_and_native(
                sinfo["design"], y_all[tr_i], sinfo["x_sel"], y_all[se_i], sinfo["x_cal"], y_all[ca_i]
            )
            per_s[subj] = _strip_tensors(res)
        rae_large_res[f"L{l:02d}"] = {
            "layer": int(l),
            "macro_dev_select": _macro_avg(per_s, "dev_select"),
            "macro_dev_calib": _macro_avg(per_s, "dev_calib"),
            "per_subject": per_s,
        }
        mc = rae_large_res[f"L{l:02d}"]["macro_dev_calib"]
        print(
            f"[S7.05:PartB:rae_L_wreg:L{l:02d}] std_2w={mc['std_pairwise_2way']:.4f} "
            f"nat_2w={mc['native_centered_pairwise_2way']:.4f} nat_cos={mc['native_centered_cosine']:.4f} "
            f"R2w={mc['native_r2_weighted']:.4f} eff_rank={mc['pred_effective_rank_native']:.1f}",
            flush=True,
        )
    global_probes["rae_large_wreg_rae224_patch"] = rae_large_res

    # Pick best Base semantic layer (by dev_select std_pairwise_2way) and best Base early appearance layer (by dev_select native_r2_weighted)
    base_layers_eval = global_probes["rae_base_wreg_rae224_mean_all"]
    best_base_sem_key = max(base_layers_eval, key=lambda k: base_layers_eval[k]["macro_dev_select"]["std_pairwise_2way"])
    best_base_app_key = max(base_layers_eval, key=lambda k: base_layers_eval[k]["macro_dev_select"]["native_r2_weighted"])
    best_base_sem_layer = int(base_layers_eval[best_base_sem_key]["layer"])
    best_base_app_layer = int(base_layers_eval[best_base_app_key]["layer"])

    # Spatial 4x4 probes for best Base layers (all 6 Base layers are fast at 768-d!) + Large references (L04, L16, L24)
    spatial_probes: dict[str, Any] = {}
    for l in BASE_SMALL_LAYERS:
        tensors, id2i = load_generic_dino_layer(
            bank_manifests["rae_base_wreg_rae224"], l, keys=("global_patch_delta", "spatial_4x4")
        )
        y_g, y_s = tensors["global_patch_delta"], tensors["spatial_4x4"]
        per_s: dict[str, Any] = {}
        for subj, sinfo in pilot_data.items():
            sp = sinfo["split"]
            tr_i = [id2i[i] for i in sp["train_fit_ids"]]
            se_i = [id2i[i] for i in sp["dev_select_ids"]]
            ca_i = [id2i[i] for i in sp["dev_calib_ids"]]
            s_res = _select_ridge_alpha_spatial(
                sinfo["design"], y_s[tr_i], sinfo["x_sel"], y_s[se_i], sinfo["x_cal"], y_s[ca_i], sp["dev_calib_ids"]
            )
            g_res = _select_ridge_alpha_global_std_and_native(
                sinfo["design"], y_g[tr_i], sinfo["x_sel"], y_g[se_i], sinfo["x_cal"], y_g[ca_i]
            )
            oof_g = cross_fit_oof_ridge(
                sinfo["x_tr"],
                y_g[tr_i],
                sp["train_fit_ids"],
                alpha=float(g_res["best_alpha"]),
                n_folds=5,
                seed=int(args.seed),
                device=device,
            )
            inc = evaluate_incremental_spatial_predictability(
                oof_global_pred_train=oof_g,
                spatial_train=y_s[tr_i],
                global_pred_select=g_res["select_pred"],
                direct_spatial_pred_select=s_res["select_pred"],
                spatial_select=y_s[se_i],
                global_pred_eval=g_res["calib_pred"],
                direct_spatial_pred_eval=s_res["calib_pred"],
                spatial_eval=y_s[ca_i],
                eval_image_ids=sp["dev_calib_ids"],
                device=device,
            )
            per_s[subj] = {"direct": _strip_tensors(s_res), "incremental": inc}
        spatial_probes[f"rae_base_L{l:02d}"] = {
            "layer": int(l),
            "macro_direct_calib": {
                k: float(np.mean([per_s[s]["direct"]["dev_calib"][k] for s in PILOT_SUBJECTS]))
                for k in ("spatial_cos", "matched_minus_shuffled_cos", "spatial_r2_weighted", "patch_localization_2way")
            },
            "macro_global_to_spatial_calib": {
                k: float(np.mean([per_s[s]["incremental"]["from_global_only"][k] for s in PILOT_SUBJECTS]))
                for k in ("spatial_cos", "matched_minus_shuffled_cos", "spatial_r2_weighted", "patch_localization_2way")
            },
            "macro_combined_calib": {
                k: float(np.mean([per_s[s]["incremental"]["combined"][k] for s in PILOT_SUBJECTS]))
                for k in ("spatial_cos", "matched_minus_shuffled_cos", "spatial_r2_weighted", "patch_localization_2way")
            },
            "per_subject": per_s,
        }
        md = spatial_probes[f"rae_base_L{l:02d}"]["macro_direct_calib"]
        mg = spatial_probes[f"rae_base_L{l:02d}"]["macro_global_to_spatial_calib"]
        print(
            f"[S7.05:PartB:Spatial:Base_L{l:02d}] direct={md['spatial_cos']:.4f}(loc={md['patch_localization_2way']:.4f}) "
            f"g->s={mg['spatial_cos']:.4f}(loc={mg['patch_localization_2way']:.4f}, R2w={mg['spatial_r2_weighted']:+.4f})",
            flush=True,
        )

    # Spatial reference for hist_large_noreg L16 & L04
    for l in (4, 16):
        tensors, id2i = load_generic_dino_layer(
            bank_manifests["hist_large_noreg_rae224"], l, keys=("spatial_4x4",)
        )
        y_s = tensors["spatial_4x4"]
        per_s = {}
        for subj, sinfo in pilot_data.items():
            sp = sinfo["split"]
            tr_i = [id2i[i] for i in sp["train_fit_ids"]]
            se_i = [id2i[i] for i in sp["dev_select_ids"]]
            ca_i = [id2i[i] for i in sp["dev_calib_ids"]]
            per_s[subj] = _strip_tensors(
                _select_ridge_alpha_spatial(
                    sinfo["design"], y_s[tr_i], sinfo["x_sel"], y_s[se_i], sinfo["x_cal"], y_s[ca_i], sp["dev_calib_ids"]
                )
            )
        spatial_probes[f"hist_large_L{l:02d}"] = {
            "layer": int(l),
            "macro_direct_calib": {
                k: float(np.mean([per_s[s]["dev_calib"][k] for s in PILOT_SUBJECTS]))
                for k in ("spatial_cos", "matched_minus_shuffled_cos", "spatial_r2_weighted", "patch_localization_2way")
            },
            "per_subject": per_s,
        }

    # 9-Subject Confirmation across winning configurations (all 9 subjects sub-01..sub-09)
    print("[S7.05:PartB] Running 9-subject confirmation across sub-01..sub-09...", flush=True)
    del pilot_data
    gc.collect()
    all9_data, _, _, _ = _load_subject_splits_and_ubm_designs(args, ALL_TRAIN_SUBJECTS, device)
    confirm_specs = [
        ("hist_large_L16_meta256", bank_manifests["hist_large_noreg_meta256"], 16, "global_mean_all"),
        ("hist_large_L16_rae224", bank_manifests["hist_large_noreg_rae224"], 16, "global_mean_all"),
        ("hist_large_L04_rae224", bank_manifests["hist_large_noreg_rae224"], 4, "global_mean_all"),
        (f"rae_base_L{best_base_sem_layer:02d}_sem", bank_manifests["rae_base_wreg_rae224"], best_base_sem_layer, "global_mean_all"),
        (f"rae_base_L{best_base_app_layer:02d}_app", bank_manifests["rae_base_wreg_rae224"], best_base_app_layer, "global_mean_all"),
        ("rae_base_L12_native", bank_manifests["rae_base_wreg_rae224"], 12, "global_patch_delta"),
    ]
    all9_confirm: dict[str, Any] = {}
    for cname, mpath, lay, tkey in confirm_specs:
        tensors, id2i = load_generic_dino_layer(mpath, lay, keys=(tkey,))
        y_all = tensors[tkey]
        per_s = {}
        for subj, sinfo in all9_data.items():
            sp = sinfo["split"]
            tr_i = [id2i[i] for i in sp["train_fit_ids"]]
            se_i = [id2i[i] for i in sp["dev_select_ids"]]
            ca_i = [id2i[i] for i in sp["dev_calib_ids"]]
            per_s[subj] = _strip_tensors(
                _select_ridge_alpha_global_std_and_native(
                    sinfo["design"], y_all[tr_i], sinfo["x_sel"], y_all[se_i], sinfo["x_cal"], y_all[ca_i]
                )
            )
        all9_confirm[cname] = {
            "layer": int(lay),
            "target_key": tkey,
            "macro_dev_calib": _macro_avg(per_s, "dev_calib"),
            "per_subject": per_s,
        }
        mc = all9_confirm[cname]["macro_dev_calib"]
        print(
            f"[S7.05:PartB:All9:{cname}] std_2w={mc['std_pairwise_2way']:.4f} "
            f"nat_2w={mc['native_centered_pairwise_2way']:.4f} nat_cos={mc['native_centered_cosine']:.4f} "
            f"R2w={mc['native_r2_weighted']:.4f}",
            flush=True,
        )
    del all9_data
    gc.collect()

    out = {
        "best_base_semantic_layer": best_base_sem_layer,
        "best_base_appearance_layer": best_base_app_layer,
        "global_probes_pilot": global_probes,
        "spatial_probes_pilot": spatial_probes,
        "all9_confirmation": all9_confirm,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    _save_ckpt(ckpt_path, cfg_digest, out)
    print(f"[S7.05:PartB] Completed in {out['elapsed_sec']}s", flush=True)
    return out, bank_manifests


# ---------------------------------------------------------------------------
# PARTS C & D: Official Base RAE + DiT-DH-XL Verification & Recovery Benchmark
# ---------------------------------------------------------------------------


def _compute_visual_diversity(
    convnext_feats: torch.Tensor, images_01: torch.Tensor
) -> dict[str, float]:
    """Compute pairwise diversity across decoded images (detects mode collapse vs realistic variety)."""
    c = F.normalize(convnext_feats.float(), dim=1)
    sim = c @ c.T
    n = int(c.shape[0])
    mask = ~torch.eye(n, dtype=torch.bool, device=c.device)
    mean_pair_cos = float(sim[mask].mean().item())
    px_flat = images_01.float().flatten(1)
    px_std_across_imgs = float(px_flat.std(dim=0).mean().item())
    # Pairwise pixel L2 distance on subsampled 64x64 for speed
    px_sm = F.interpolate(images_01.float(), size=(64, 64), mode="bilinear", align_corners=False).flatten(1)
    pdist = torch.cdist(px_sm, px_sm, p=2.0) / math.sqrt(float(px_sm.shape[1]))
    mean_pair_px_l2 = float(pdist[mask].mean().item())
    return {
        "convnext_pairwise_cos_diversity": float(1.0 - mean_pair_cos),
        "convnext_mean_pairwise_cos": mean_pair_cos,
        "pixel_pairwise_rmse": mean_pair_px_l2,
        "pixel_across_image_std": px_std_across_imgs,
    }


def _score_decoded_batch_full(
    decoded_01: torch.Tensor,
    gt_rgb_256: torch.Tensor,
    gt_convnext: torch.Tensor,
    gt_image_ids: Sequence[str],
    device: torch.device,
) -> tuple[dict[str, float], torch.Tensor]:
    """Score decoded `[N, 3, 256, 256]` images on pixel r, residual r, SSIM, ConvNeXt 2-way,
    matched-minus-shuffled ConvNeXt 2-way, and visual diversity."""
    gt_mean_img = gt_rgb_256.mean(dim=0, keepdim=True)
    # Pixel Pearson r & residual Pearson r
    p_flat = decoded_01.float().flatten(1)
    g_flat = gt_rgb_256.float().flatten(1)
    p_c = p_flat - p_flat.mean(dim=1, keepdim=True)
    g_c = g_flat - g_flat.mean(dim=1, keepdim=True)
    px_r = float(F.cosine_similarity(p_c, g_c, dim=1, eps=1e-8).mean().item())

    pr_flat = (decoded_01.float() - gt_mean_img).flatten(1)
    gr_flat = (gt_rgb_256.float() - gt_mean_img).flatten(1)
    px_res_r = float(F.cosine_similarity(pr_flat, gr_flat, dim=1, eps=1e-8).mean().item())

    # Fast SSIM via 11x11 uniform window
    def _ssim_batch(x: torch.Tensor, y: torch.Tensor) -> float:
        c1, c2 = 0.01**2, 0.03**2
        mx = F.avg_pool2d(x, 11, 1, 5)
        my = F.avg_pool2d(y, 11, 1, 5)
        vx = F.avg_pool2d(x * x, 11, 1, 5) - mx * mx
        vy = F.avg_pool2d(y * y, 11, 1, 5) - my * my
        vxy = F.avg_pool2d(x * y, 11, 1, 5) - mx * my
        s = ((2 * mx * my + c1) * (2 * vxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2) + 1e-8)
        return float(s.mean().item())

    ssim_val = _ssim_batch(decoded_01.float(), gt_rgb_256.float())

    # ConvNeXt features & 2-way identification (matched + deranged shuffled control)
    pil_list = [
        Image.fromarray((decoded_01[i].permute(1, 2, 0).clamp(0, 1).numpy() * 255.0).round().astype(np.uint8))
        for i in range(int(decoded_01.shape[0]))
    ]
    pred_cn = torch.as_tensor(encode_independent_convnext(pil_list, device=str(device)), dtype=torch.float32).cpu()
    gt_cn = gt_convnext.float()

    p_cn_u = F.normalize(pred_cn, dim=1)
    g_cn_u = F.normalize(gt_cn, dim=1)
    sim = p_cn_u @ g_cn_u.T  # [N, N]
    n = int(sim.shape[0])
    diag = sim.diag().unsqueeze(1)
    mask = ~torch.eye(n, dtype=torch.bool)
    c2w = float((diag > sim)[mask].float().mean().item())
    ccos = float(diag.mean().item())

    # Deranged shuffled control
    perm = derange_by_image_id(gt_image_ids, seed=20260705)
    sim_shuf = sim[perm]
    diag_s = sim_shuf.diag().unsqueeze(1)
    c2w_shuf = float((diag_s > sim_shuf)[mask].float().mean().item())

    div = _compute_visual_diversity(pred_cn, decoded_01)
    metrics = {
        "pixel_pearson_r": px_r,
        "pixel_residual_pearson_r": px_res_r,
        "ssim": ssim_val,
        "convnext_2way": c2w,
        "convnext_cos": ccos,
        "convnext_2way_shuffled": c2w_shuf,
        "convnext_2way_matched_minus_shuffled": float(c2w - c2w_shuf),
        **div,
    }
    return metrics, pred_cn


def _render_diffusion_grid(
    gt_rgb_256: torch.Tensor,
    gt_ids: Sequence[str],
    columns: Sequence[tuple[str, torch.Tensor]],
    out_png: Path,
    out_preview_jpg: Path,
    n_rows: int = 10,
    tile: int = 192,
) -> None:
    """Render side-by-side comparison grid with crisp labels and JPEG preview."""
    n_r = min(int(n_rows), int(gt_rgb_256.shape[0]))
    cols = [("Original", gt_rgb_256[:n_r])] + [(lbl, img[:n_r]) for lbl, img in columns]
    n_c = len(cols)
    hdr_h, lbl_w, pad = 34, 140, 4
    w = lbl_w + n_c * (tile + pad) + pad
    h = hdr_h + n_r * (tile + pad) + pad
    canvas = Image.new("RGB", (w, h), (22, 22, 24))
    draw = ImageDraw.Draw(canvas)
    for ci, (cname, _) in enumerate(cols):
        x0 = lbl_w + pad + ci * (tile + pad)
        draw.text((x0 + 4, 8), cname[:28], fill=(235, 235, 240))
    for ri in range(n_r):
        y0 = hdr_h + pad + ri * (tile + pad)
        draw.text((8, y0 + tile // 2 - 6), str(gt_ids[ri])[:18], fill=(210, 210, 220))
        for ci, (_, imgs) in enumerate(cols):
            x0 = lbl_w + pad + ci * (tile + pad)
            arr = (imgs[ri].permute(1, 2, 0).clamp(0, 1).numpy() * 255.0).round().astype(np.uint8)
            im = Image.fromarray(arr).resize((tile, tile), Image.BICUBIC)
            canvas.paste(im, (x0, y0))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    save_preview_jpeg(out_png, out_preview_jpg, max_width=1400, quality=85)


def run_parts_c_and_d_base_diffusion(
    args: argparse.Namespace,
    out_dir: Path,
    bank_manifests: Mapping[str, Path],
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Parts C & D: Verify Base RAE + DiT-DH-XL compatibility, then run 7-regime x 5-strength recovery benchmark."""
    cfg_digest = _config_digest(
        {
            "part": "CD_v1",
            "n_calib": int(args.calib_decode_count),
            "strengths": list(DIFFUSION_STRENGTHS),
            "seed": int(args.seed),
            "dit_subpath": args.dit_subpath,
        }
    )
    ckpt_c = out_dir / "part_c_ckpt.json"
    ckpt_d = out_dir / "part_d_ckpt.json"
    cached_c = _load_ckpt(ckpt_c, cfg_digest)
    cached_d = _load_ckpt(ckpt_d, cfg_digest)
    if cached_c is not None and cached_d is not None:
        print(f"[S7.05:PartsCD] Resumed verified checkpoints {ckpt_c.name} & {ckpt_d.name}", flush=True)
        return cached_c, cached_d

    t0 = time.time()
    # Load sub-08 splits & UBM L12 features (strongest pilot subject, matching Stage 7.0 subspace eval)
    s8_map, image_path_by_id, train_fit_unique, _ = _load_subject_splits_and_ubm_designs(
        args, ("sub-08",), device
    )
    s8 = s8_map["sub-08"]
    sp8 = s8["split"]

    # Deterministic 128 fixed dev_calib stimuli (matching Stage 7.0)
    cal_all_ids = list(sp8["dev_calib_ids"])
    rng = np.random.default_rng(int(args.split_seed))
    pick = sorted(rng.choice(len(cal_all_ids), size=min(int(args.calib_decode_count), len(cal_all_ids)), replace=False).tolist())
    cal128_ids = [cal_all_ids[i] for i in pick]
    cal128_x = s8["x_cal"][pick]

    # Load Base native 16x16 latents from cached Part B bank
    b_manifest = json.loads(Path(bank_manifests["rae_base_wreg_rae224"]).read_text(encoding="utf-8"))
    b_id2i = {str(iid): idx for idx, iid in enumerate(b_manifest["image_ids"])}
    with safe_open(b_manifest["native_file"], framework="pt", device="cpu") as f:
        native_all = f.get_tensor("native_16x16")  # [N, 768, 16, 16] fp16

    tr_uniq_idx = [b_id2i[i] for i in train_fit_unique]
    cal128_b_idx = [b_id2i[i] for i in cal128_ids]
    z_tr_uniq = native_all[tr_uniq_idx].float()  # [N_tr, 768, 16, 16]
    z_gt_cal128 = native_all[cal128_b_idx].float()  # [128, 768, 16, 16]

    # Load Base RAE + Official DiT-DH-XL + ImageNet stat.pt
    rae_base = RecoveryRAE("base", device=str(device)).load()
    dit_cache = out_dir / "rae_collections_pinned"
    dit_model, stat_dict, dit_meta = load_rae_base_dit_and_stats(
        dit_cache, device=device, dit_subpath=args.dit_subpath
    )

    # Load 128 GT RGB images (256x256) and compute GT ConvNeXt features
    gt_rgb_list = []
    for start in range(0, len(cal128_ids), 32):
        paths = [Path(image_path_by_id[iid]) for iid in cal128_ids[start : start + 32]]
        rgb = _load_rgb_batch(paths)
        gt_rgb_list.append(F.interpolate(rgb, size=(256, 256), mode="bicubic", align_corners=False).clamp(0.0, 1.0))
    gt_rgb_256 = torch.cat(gt_rgb_list, dim=0)
    gt_pils = [
        Image.fromarray((gt_rgb_256[i].permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8))
        for i in range(len(cal128_ids))
    ]
    gt_convnext = torch.as_tensor(encode_independent_convnext(gt_pils, device=str(device)), dtype=torch.float32).cpu()

    # PART C: Compatibility Verification + Exact Base Autoencoder Oracle
    compat = verify_base_rae_dit_compatibility(rae_base, stat_dict, gt_rgb_256[:8], device=device)
    rae_already_norm = bool(compat["rae_already_dit_normalized"])
    print(
        f"[S7.05:PartC] Base RAE vs stat.pt parity: rae_already_dit_normalized={rae_already_norm} "
        f"cos_vs_stat_norm={compat['cosine_rae_vs_stat_norm']:.6f} "
        f"max_diff_vs_stat_norm={compat['max_abs_diff_rae_vs_stat_norm']:.6f} "
        f"roundtrip_mae={compat['roundtrip_decode_mae']:.5f}",
        flush=True,
    )

    @torch.inference_mode()
    def _decode_base_batched(z_rae_4d: torch.Tensor) -> torch.Tensor:
        outs = []
        for i in range(0, len(z_rae_4d), 16):
            outs.append(rae_base.decode_raw(z_rae_4d[i : i + 16].to(device)).float().clamp(0.0, 1.0).cpu())
        return torch.cat(outs, dim=0)

    oracle_imgs = _decode_base_batched(z_gt_cal128)
    oracle_metrics, _ = _score_decoded_batch_full(oracle_imgs, gt_rgb_256, gt_convnext, cal128_ids, device)
    part_c_res = {
        "dit_checkpoint_meta": dit_meta,
        "compatibility": compat,
        "exact_base_autoencoder_oracle_128": oracle_metrics,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    _save_ckpt(ckpt_c, cfg_digest, part_c_res)
    print(
        f"[S7.05:PartC] Exact Base RAE Oracle (128 imgs): ConvNeXt 2-way={oracle_metrics['convnext_2way']:.4f} "
        f"px_r={oracle_metrics['pixel_pearson_r']:.4f} px_res_r={oracle_metrics['pixel_residual_pearson_r']:.4f} "
        f"SSIM={oracle_metrics['ssim']:.4f}",
        flush=True,
    )

    # PART D: Build all 7+ input regimes in Base native latent space [128, 768, 16, 16]
    # Train-only spatial decomposition of native Base latents [N, 256, 768]
    def _to_tok(z4d: torch.Tensor) -> torch.Tensor:
        return z4d.flatten(2).transpose(1, 2).contiguous()

    def _to_4d(ztok: torch.Tensor) -> torch.Tensor:
        return ztok.transpose(1, 2).contiguous().view(-1, 768, 16, 16)

    tr_tok = _to_tok(z_tr_uniq)
    pos_mean_base = tr_tok.mean(dim=0)  # [256, 768]
    g_tr_u, sp16_tr_u = decompose_dino_patches(tr_tok, pos_mean_base)
    sp4_tr_u = pool_spatial_residuals(sp16_tr_u, resolutions=(4,))[4]

    gt_cal_tok = _to_tok(z_gt_cal128)
    g_gt_cal, sp16_gt_cal = decompose_dino_patches(gt_cal_tok, pos_mean_base)
    pools_gt = pool_spatial_residuals(sp16_gt_cal, resolutions=(4, 8))

    # Regimes 2 & 3: PCA-512 and PCA-256 (fitted strictly on train_fit spatial tokens!)
    pca512 = fit_visual_subspace("pca", sp4_tr_u, n_components=512)
    pca256 = fit_visual_subspace("pca", sp4_tr_u, n_components=256)
    z_pca512 = _to_4d(
        recompose_dino_patches(g_gt_cal, enforce_zero_spatial_mean(pca512.inverse_transform(pca512.project(sp16_gt_cal))), pos_mean_base)
    )
    z_pca256 = _to_4d(
        recompose_dino_patches(g_gt_cal, enforce_zero_spatial_mean(pca256.inverse_transform(pca256.project(sp16_gt_cal))), pos_mean_base)
    )

    # Regimes 4 & 5: Coarse 8x8 and 4x4 reconstructed latents
    z_coarse8 = _to_4d(
        recompose_dino_patches(g_gt_cal, upsample_spatial_grid_tokens(pools_gt[8], 16), pos_mean_base)
    )
    z_coarse4 = _to_4d(
        recompose_dino_patches(g_gt_cal, upsample_spatial_grid_tokens(pools_gt[4], 16), pos_mean_base)
    )

    # Regimes 6, 7 (+ affine calibrated + shuffled): EEG predictions & empirical OOF noise on sub-08
    tr_s8_idx = [b_id2i[i] for i in sp8["train_fit_ids"]]
    sel_s8_idx = [b_id2i[i] for i in sp8["dev_select_ids"]]
    tr_s8_tok = _to_tok(native_all[tr_s8_idx].float())
    sel_s8_tok = _to_tok(native_all[sel_s8_idx].float())
    g_tr_s8, sp16_tr_s8 = decompose_dino_patches(tr_s8_tok, pos_mean_base)
    g_sel_s8, sp16_sel_s8 = decompose_dino_patches(sel_s8_tok, pos_mean_base)
    sp4_tr_s8 = pool_spatial_residuals(sp16_tr_s8, resolutions=(4,))[4]
    sp4_sel_s8 = pool_spatial_residuals(sp16_sel_s8, resolutions=(4,))[4]

    # Ridge EEG -> global + 4x4 spatial on Base native latent (alphas selected on dev_select)
    g_probe = _select_ridge_alpha_global_std_and_native(
        s8["design"], g_tr_s8, s8["x_sel"], g_sel_s8, cal128_x, g_gt_cal
    )
    s4_probe = _select_ridge_alpha_spatial(
        s8["design"], sp4_tr_s8, s8["x_sel"], sp4_sel_s8, cal128_x, pools_gt[4], cal128_ids
    )
    # Global -> spatial ridge trained on OOF train_fit global -> 4x4 spatial (Stage 7.0 winning path!)
    oof_g = cross_fit_oof_ridge(
        s8["x_tr"], g_tr_s8, sp8["train_fit_ids"], alpha=float(g_probe["best_alpha"]), n_folds=5, seed=int(args.seed), device=device
    )
    g2s_design = SVDRidgeDesign.fit(oof_g, device=device)
    g2s_sel_v = g2s_design.project_eval(g_probe["select_pred"])
    g2s_cal_v = g2s_design.project_eval(g_probe["calib_pred"])
    g2s_sel_preds, _ = fit_predict_svd_ridge_multi_alpha(g2s_design, sp4_tr_s8, g2s_sel_v, alphas=RIDGE_ALPHAS)
    best_g2s_a, best_g2s_sc = float(RIDGE_ALPHAS[0]), -1e9
    y_sel_s4_f = sp4_sel_s8.flatten(1)
    for a, pred_a in g2s_sel_preds.items():
        sc = float(F.cosine_similarity(pred_a.cpu().flatten(1), y_sel_s4_f, dim=1, eps=1e-8).mean().item())
        if sc > best_g2s_sc:
            best_g2s_sc, best_g2s_a = sc, float(a)
    sp4_from_g_cal = enforce_zero_spatial_mean(
        fit_predict_svd_ridge_multi_alpha(g2s_design, sp4_tr_s8, g2s_cal_v, alphas=(best_g2s_a,))[0][best_g2s_a].cpu()
    )

    # Regime 6: Empirically degraded native latent (OOF residual noise from sub-08 on global + 4x4)
    oof_s4 = cross_fit_oof_ridge(
        s8["x_tr"], sp4_tr_s8, sp8["train_fit_ids"], alpha=float(s4_probe["best_alpha"]), n_folds=5, seed=int(args.seed), device=device
    )
    g_noise_model = EmpiricalResidualNoiseModel.fit(oof_g - g_tr_s8)
    s4_noise_model = EmpiricalResidualNoiseModel.fit((oof_s4 - sp4_tr_s8).flatten(1))
    g_emp = g_gt_cal + 0.5 * g_noise_model.sample(len(cal128_ids), seed=int(args.seed) + 11)
    s4_emp = pools_gt[4] + 0.5 * s4_noise_model.sample(len(cal128_ids), seed=int(args.seed) + 17).view(-1, 16, 768)
    z_emp_deg = _to_4d(
        recompose_dino_patches(g_emp, upsample_spatial_grid_tokens(enforce_zero_spatial_mean(s4_emp), 16), pos_mean_base)
    )

    # Regime 7a: Actual EEG-predicted Base latent (raw ridge global + global->spatial 4x4)
    z_eeg_raw = _to_4d(
        recompose_dino_patches(g_probe["calib_pred"], upsample_spatial_grid_tokens(sp4_from_g_cal, 16), pos_mean_base)
    )

    # Regime 7b: Train-derived variance-calibrated EEG Base latent (match train_fit global & 4x4 RMS to GT!)
    g_tr_rms = float(g_tr_s8.pow(2).mean().sqrt().item())
    g_sel_rms = float(g_probe["select_pred"].pow(2).mean().sqrt().item())
    g_scale = min(6.0, g_tr_rms / max(1e-6, g_sel_rms))
    sp4_tr_rms = float(sp4_tr_s8.pow(2).mean().sqrt().item())
    sp4_sel_rms = float(g2s_sel_preds[best_g2s_a].cpu().pow(2).mean().sqrt().item())
    sp4_scale = min(6.0, sp4_tr_rms / max(1e-6, sp4_sel_rms))
    z_eeg_calib = _to_4d(
        recompose_dino_patches(
            g_probe["calib_pred"] * g_scale,
            upsample_spatial_grid_tokens(sp4_from_g_cal * sp4_scale, 16),
            pos_mean_base,
        )
    )

    # Negative Control: Shuffled EEG (deranged cal128 predictions)
    shuf_perm = derange_by_image_id(cal128_ids, seed=int(args.seed) + 99)
    z_eeg_shuf = z_eeg_calib[shuf_perm].clone()

    regimes: dict[str, torch.Tensor] = {
        "exact_native_base": z_gt_cal128,
        "pca_512_base": z_pca512,
        "pca_256_base": z_pca256,
        "coarse_8x8_base": z_coarse8,
        "coarse_4x4_base": z_coarse4,
        "empirically_degraded_base": z_emp_deg,
        "actual_eeg_base_raw": z_eeg_raw,
        "actual_eeg_base_calib": z_eeg_calib,
        "shuffled_eeg_base": z_eeg_shuf,
    }

    z_gt_dit = to_dit_normalized_latent(z_gt_cal128, stat_dict, rae_already_normalized=rae_already_norm)
    part_d_results: dict[str, dict[str, Any]] = {}
    saved_grid_imgs: dict[tuple[str, float], torch.Tensor] = {}

    for rname, z_in_rae in regimes.items():
        part_d_results[rname] = {}
        z_in_dit = to_dit_normalized_latent(z_in_rae, stat_dict, rae_already_normalized=rae_already_norm)
        for s in DIFFUSION_STRENGTHS:
            z_out_dit, timing = refine_latent_with_rae_dit(
                dit_model,
                z_in_dit,
                strength=float(s),
                seed=20260705,
                num_full_steps=RAE_BASE_DEFAULT_NUM_STEPS,
                time_dist_shift=RAE_BASE_TIME_DIST_SHIFT,
                null_class_id=RAE_BASE_NULL_CLASS,
                batch_size=16,
                use_bf16=True,
            )
            z_out_rae = from_dit_normalized_latent(z_out_dit, stat_dict, rae_already_normalized=rae_already_norm)
            dec_imgs = _decode_base_batched(z_out_rae)

            # Latent metrics against exact GT Base latent
            lat_mse = float(F.mse_loss(z_out_dit, z_gt_dit).item())
            lat_cos = float(F.cosine_similarity(z_out_dit.flatten(1), z_gt_dit.flatten(1), dim=1, eps=1e-8).mean().item())
            out_tok = _to_tok(z_out_rae)
            g_out, sp16_out = decompose_dino_patches(out_tok, pos_mean_base)
            sp4_out = pool_spatial_residuals(sp16_out, resolutions=(4,))[4]
            g_cos = float(F.cosine_similarity(g_out, g_gt_cal, dim=1, eps=1e-8).mean().item())
            s4_cos = float(F.cosine_similarity(sp4_out.flatten(1), pools_gt[4].flatten(1), dim=1, eps=1e-8).mean().item())

            dec_m, _ = _score_decoded_batch_full(dec_imgs, gt_rgb_256, gt_convnext, cal128_ids, device)
            entry = {
                "strength": float(s),
                "timing": timing,
                "latent_mse_dit": lat_mse,
                "latent_cos_dit": lat_cos,
                "latent_global_cos": g_cos,
                "latent_spatial_4x4_cos": s4_cos,
                "decoded": dec_m,
            }
            part_d_results[rname][f"{s:.2f}"] = entry
            if rname in ("exact_native_base", "pca_512_base", "coarse_4x4_base", "empirically_degraded_base", "actual_eeg_base_raw", "actual_eeg_base_calib", "shuffled_eeg_base"):
                saved_grid_imgs[(rname, float(s))] = dec_imgs[:10].clone()
            print(
                f"[S7.05:PartD:{rname}:s={s:.2f}] lat_cos={lat_cos:.4f} g_cos={g_cos:.4f} s4={s4_cos:.4f} "
                f"c2w={dec_m['convnext_2way']:.4f} (m-s={dec_m['convnext_2way_matched_minus_shuffled']:+.4f}) "
                f"px_res_r={dec_m['pixel_residual_pearson_r']:.4f} ssim={dec_m['ssim']:.4f} "
                f"div={dec_m['convnext_pairwise_cos_diversity']:.4f}",
                flush=True,
            )

    # Batch-1 inference latency benchmark (DiT ODE + Base RAE decode)
    lat_bench: dict[str, float] = {}
    z_one = z_gt_dit[:1]
    for s in DIFFUSION_STRENGTHS:
        # Warmup + timed 3 runs
        _ = refine_latent_with_rae_dit(dit_model, z_one, strength=float(s), seed=1, batch_size=1)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ts = time.perf_counter()
        n_rep = 3
        for _ in range(n_rep):
            z_o, _ = refine_latent_with_rae_dit(dit_model, z_one, strength=float(s), seed=1, batch_size=1)
            _ = rae_base.decode_raw(from_dit_normalized_latent(z_o, stat_dict, rae_already_normalized=rae_already_norm).to(device))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        lat_bench[f"strength_{s:.2f}_ms"] = round(1000.0 * (time.perf_counter() - ts) / n_rep, 2)

    # Render visual grids
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    _render_diffusion_grid(
        gt_rgb_256,
        cal128_ids,
        [
            ("Base Oracle s=0", saved_grid_imgs[("exact_native_base", 0.0)]),
            ("PCA-512 s=0", saved_grid_imgs[("pca_512_base", 0.0)]),
            ("PCA-512 s=0.10", saved_grid_imgs[("pca_512_base", 0.10)]),
            ("Coarse 4x4 s=0", saved_grid_imgs[("coarse_4x4_base", 0.0)]),
            ("Coarse 4x4 s=0.10", saved_grid_imgs[("coarse_4x4_base", 0.10)]),
            ("Coarse 4x4 s=0.20", saved_grid_imgs[("coarse_4x4_base", 0.20)]),
            ("EmpDeg s=0", saved_grid_imgs[("empirically_degraded_base", 0.0)]),
            ("EmpDeg s=0.20", saved_grid_imgs[("empirically_degraded_base", 0.20)]),
        ],
        fig_dir / "dit_oracle_recovery_grid.png",
        fig_dir / "dit_oracle_recovery_grid_preview.jpg",
        n_rows=10,
    )
    _render_diffusion_grid(
        gt_rgb_256,
        cal128_ids,
        [
            ("EEG Raw s=0", saved_grid_imgs[("actual_eeg_base_raw", 0.0)]),
            ("EEG Cal s=0", saved_grid_imgs[("actual_eeg_base_calib", 0.0)]),
            ("EEG Cal s=0.05", saved_grid_imgs[("actual_eeg_base_calib", 0.05)]),
            ("EEG Cal s=0.10", saved_grid_imgs[("actual_eeg_base_calib", 0.10)]),
            ("EEG Cal s=0.20", saved_grid_imgs[("actual_eeg_base_calib", 0.20)]),
            ("EEG Cal s=0.35", saved_grid_imgs[("actual_eeg_base_calib", 0.35)]),
            ("Shuf EEG s=0.20", saved_grid_imgs[("shuffled_eeg_base", 0.20)]),
        ],
        fig_dir / "dit_eeg_recovery_grid.png",
        fig_dir / "dit_eeg_recovery_grid_preview.jpg",
        n_rows=10,
    )

    part_d_res = {
        "n_calib_images": len(cal128_ids),
        "strengths": list(DIFFUSION_STRENGTHS),
        "eeg_calibration_scales": {"global_scale": float(g_scale), "spatial_4x4_scale": float(sp4_scale)},
        "regimes": part_d_results,
        "batch1_latency_ms": lat_bench,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    _save_ckpt(ckpt_d, cfg_digest, part_d_res)
    del dit_model, rae_base, native_all
    torch.cuda.empty_cache()
    gc.collect()
    return part_c_res, part_d_res


# ---------------------------------------------------------------------------
# PART E: Image-Grouped OOF Multi-Layer Complementarity Test
# ---------------------------------------------------------------------------


def run_part_e_multilayer_complementarity(
    args: argparse.Namespace,
    out_dir: Path,
    part_b: Mapping[str, Any],
    bank_manifests: Mapping[str, Path],
    device: torch.device,
) -> dict[str, Any]:
    """Compare 5 global/multi-layer (+ coarse spatial) OOF conditioning representations mapped into
    Base native L12 (`global`, `4x4`) and Large native L24 (`global`, `4x4`)."""
    best_b_sem = int(part_b["best_base_semantic_layer"])
    best_b_app = int(part_b["best_base_appearance_layer"])
    cfg_digest = _config_digest(
        {"part": "E_v1", "best_b_sem": best_b_sem, "best_b_app": best_b_app, "seed": int(args.seed)}
    )
    ckpt_path = out_dir / "part_e_ckpt.json"
    cached = _load_ckpt(ckpt_path, cfg_digest)
    if cached is not None:
        print(f"[S7.05:PartE] Resumed verified checkpoint {ckpt_path.name}", flush=True)
        return cached

    t0 = time.time()
    pilot_data, _, _, _ = _load_subject_splits_and_ubm_designs(args, PILOT_SUBJECTS, device)
    s70_dino = DiskIntermediateDINOStore(args.s70_dir / "dino_cache")

    # Load all source & target feature banks once
    hl16_t, hl_id2i = load_generic_dino_layer(bank_manifests["hist_large_noreg_rae224"], 16, keys=("global_mean_all",))
    hl04_t, _ = load_generic_dino_layer(bank_manifests["hist_large_noreg_rae224"], 4, keys=("global_mean_all", "spatial_4x4"))
    b_sem_t, b_id2i = load_generic_dino_layer(bank_manifests["rae_base_wreg_rae224"], best_b_sem, keys=("global_mean_all",))
    b_app_t, _ = load_generic_dino_layer(bank_manifests["rae_base_wreg_rae224"], best_b_app, keys=("global_mean_all", "spatial_4x4"))
    b_nat_t, _ = load_generic_dino_layer(bank_manifests["rae_base_wreg_rae224"], 12, keys=("global_patch_delta", "spatial_4x4"))
    l_nat_t = s70_dino.load_layer(24, keys=("global_target", "spatial_4x4"), dtype=torch.float32)
    l_id2i = s70_dino.image_id_to_idx

    # For each pilot subject: compute image-grouped 5-fold OOF EEG predictions for each conditioning source
    cond_names = (
        "hist_L16_only",
        f"base_L{best_b_sem:02d}_sem_only",
        "hist_L16_plus_large_L04",
        f"hist_L16_plus_base_L{best_b_app:02d}_early",
        "best_combo_plus_coarse_4x4",
    )
    per_subj_out: dict[str, dict[str, Any]] = {}

    for subj in PILOT_SUBJECTS:
        sinfo = pilot_data[subj]
        sp = sinfo["split"]
        des = sinfo["design"]
        x_tr, x_sel, x_cal = sinfo["x_tr"], sinfo["x_sel"], sinfo["x_cal"]
        tr_ids, sel_ids, cal_ids = sp["train_fit_ids"], sp["dev_select_ids"], sp["dev_calib_ids"]

        def _fit_source_oof_sel_cal(y_all: torch.Tensor, id2i: dict[str, int], is_spatial: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            y_tr = y_all[[id2i[i] for i in tr_ids]]
            y_se = y_all[[id2i[i] for i in sel_ids]]
            y_ca = y_all[[id2i[i] for i in cal_ids]]
            if is_spatial:
                r = _select_ridge_alpha_spatial(des, y_tr, x_sel, y_se, x_cal, y_ca, cal_ids)
            else:
                r = _select_ridge_alpha_global_std_and_native(des, y_tr, x_sel, y_se, x_cal, y_ca)
            oof = cross_fit_oof_ridge(
                x_tr, y_tr, tr_ids, alpha=float(r["best_alpha"]), n_folds=5, seed=int(args.seed), device=device
            )
            return oof.flatten(1), r["select_pred"].flatten(1), r["calib_pred"].flatten(1)

        src_hl16 = _fit_source_oof_sel_cal(hl16_t["global_mean_all"], hl_id2i)
        src_hl04 = _fit_source_oof_sel_cal(hl04_t["global_mean_all"], hl_id2i)
        src_bsem = _fit_source_oof_sel_cal(b_sem_t["global_mean_all"], b_id2i)
        src_bapp = _fit_source_oof_sel_cal(b_app_t["global_mean_all"], b_id2i)
        src_bs4 = _fit_source_oof_sel_cal(b_app_t["spatial_4x4"], b_id2i, is_spatial=True)

        def _concat(sources: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            # Standardize each source block by train OOF std so ridge regularization is balanced across blocks
            tr_b, se_b, ca_b = [], [], []
            for t, s, c in sources:
                mu = t.mean(dim=0, keepdim=True)
                rms_s = float((t - mu).pow(2).mean().sqrt().item()) + 1e-6
                tr_b.append((t - mu) / rms_s)
                se_b.append((s - mu) / rms_s)
                ca_b.append((c - mu) / rms_s)
            return torch.cat(tr_b, dim=1), torch.cat(se_b, dim=1), torch.cat(ca_b, dim=1)

        cond_feats = {
            cond_names[0]: _concat([src_hl16]),
            cond_names[1]: _concat([src_bsem]),
            cond_names[2]: _concat([src_hl16, src_hl04]),
            cond_names[3]: _concat([src_hl16, src_bapp]),
            cond_names[4]: _concat([src_hl16, src_bapp, src_bs4]),
        }

        targets_eval = {
            "base_L12_global": (b_nat_t["global_patch_delta"], b_id2i, False),
            "base_L12_spatial_4x4": (b_nat_t["spatial_4x4"], b_id2i, True),
            "large_L24_global": (l_nat_t["global_target"], l_id2i, False),
            "large_L24_spatial_4x4": (l_nat_t["spatial_4x4"], l_id2i, True),
        }

        per_subj_out[subj] = {}
        for cname, (ftr, fse, fca) in cond_feats.items():
            # Keep feature dim compact for fast exact SVD ridge (PCA to <=1024 if concatenated with 4x4)
            if ftr.shape[1] > 2048:
                mu_f = ftr.mean(dim=0, keepdim=True)
                _, _, vh = torch.linalg.svd((ftr - mu_f).to(device), full_matrices=False)
                proj = vh[:1024, :].T.cpu()
                ftr = (ftr - mu_f) @ proj
                fse = (fse - mu_f) @ proj
                fca = (fca - mu_f) @ proj
            c_des = SVDRidgeDesign.fit(ftr, device=device)
            per_subj_out[subj][cname] = {}
            for tname, (yt_all, tid2i, is_sp) in targets_eval.items():
                ytr = yt_all[[tid2i[i] for i in tr_ids]]
                yse = yt_all[[tid2i[i] for i in sel_ids]]
                yca = yt_all[[tid2i[i] for i in cal_ids]]
                if is_sp:
                    res = _select_ridge_alpha_spatial(c_des, ytr, fse, yse, fca, yca, cal_ids)
                else:
                    res = _select_ridge_alpha_global_std_and_native(c_des, ytr, fse, yse, fca, yca)
                per_subj_out[subj][cname][tname] = _strip_tensors(res)["dev_calib"]

    macro_summary: dict[str, dict[str, dict[str, float]]] = {}
    for cname in cond_names:
        macro_summary[cname] = {}
        for tname in ("base_L12_global", "base_L12_spatial_4x4", "large_L24_global", "large_L24_spatial_4x4"):
            keys = list(per_subj_out[PILOT_SUBJECTS[0]][cname][tname].keys())
            macro_summary[cname][tname] = {
                k: float(np.mean([per_subj_out[s][cname][tname][k] for s in PILOT_SUBJECTS]))
                for k in keys
            }
        bg = macro_summary[cname]["base_L12_global"]
        bs = macro_summary[cname]["base_L12_spatial_4x4"]
        lg = macro_summary[cname]["large_L24_global"]
        ls = macro_summary[cname]["large_L24_spatial_4x4"]
        print(
            f"[S7.05:PartE:{cname}] BaseL12 g_cos={bg['native_centered_cosine']:.4f} 2w={bg['std_pairwise_2way']:.4f} "
            f"s4={bs['spatial_cos']:.4f}(loc={bs['patch_localization_2way']:.4f}) | "
            f"LargeL24 g_cos={lg['native_centered_cosine']:.4f} s4={ls['spatial_cos']:.4f}(loc={ls['patch_localization_2way']:.4f})",
            flush=True,
        )

    out = {
        "conditioning_names": list(cond_names),
        "macro_dev_calib": macro_summary,
        "per_subject": per_subj_out,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    _save_ckpt(ckpt_path, cfg_digest, out)
    return out


# ---------------------------------------------------------------------------
# PART F: Publication Summary Figures
# ---------------------------------------------------------------------------


def _render_summary_figures(
    part_b: Mapping[str, Any],
    part_d: Mapping[str, Any],
    fig_dir: Path,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    rel_depths = [17, 33, 50, 67, 83, 100]

    # Figure 1: Model-Size & Relative-Depth Predictability Comparison (Small vs Base vs Large vs Hist-Large)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=160)
    gp = part_b["global_probes_pilot"]
    series = [
        ("hist_large_noreg_rae224_mean_all", LARGE_LAYERS, "o-", "Hist DINOv2-Large (no-reg, rae224)"),
        ("rae_large_wreg_rae224_patch", LARGE_LAYERS, "s--", "RAE DINOv2-Large (wReg, patch)"),
        ("rae_base_wreg_rae224_mean_all", BASE_SMALL_LAYERS, "^-", "RAE DINOv2-Base (wReg, all)"),
        ("dinov2_small_wreg_rae224_mean_all", BASE_SMALL_LAYERS, "d:", "DINOv2-Small (wReg, all)"),
    ]
    for ax, metric, title, ylabel in (
        (axes[0], "std_pairwise_2way", "Standardized Cosine 2-Way Retrieval", "2-way Retrieval (dev_calib)"),
        (axes[1], "native_centered_cosine", "Native Centered Global Cosine", "Centered Cosine (dev_calib)"),
        (axes[2], "native_r2_weighted", "Variance-Weighted Global R²", "Weighted R² (dev_calib)"),
    ):
        for skey, lays, sty, lbl in series:
            ys = [gp[skey][f"L{l:02d}"]["macro_dev_calib"][metric] for l in lays]
            ax.plot(rel_depths, ys, sty, lw=2, markersize=6, label=lbl)
        ax.set_xticks(rel_depths)
        ax.set_xticklabels([f"{d}%" for d in rel_depths])
        ax.set_xlabel("Relative Transformer Depth")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Stage 7.05 — Matched DINOv2 Model-Size × Layer Predictability (UBM-LoRA L12, 3-Subj Pilot)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(fig_dir / "model_size_and_layer_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Diffusion Recovery Curves across Strengths [0, 0.05, 0.10, 0.20, 0.35]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), dpi=160)
    reg = part_d["regimes"]
    xs = list(DIFFUSION_STRENGTHS)
    reg_styles = [
        ("exact_native_base", "k--", "Exact Native Base"),
        ("pca_512_base", "o-", "PCA-512 Base"),
        ("pca_256_base", "s-", "PCA-256 Base"),
        ("coarse_8x8_base", "^-", "Coarse 8x8 Base"),
        ("coarse_4x4_base", "v-", "Coarse 4x4 Base"),
        ("empirically_degraded_base", "d-", "Empirically Degraded"),
        ("actual_eeg_base_calib", "P-", "Actual EEG (Calib)"),
        ("actual_eeg_base_raw", "X:", "Actual EEG (Raw)"),
        ("shuffled_eeg_base", ".:", "Shuffled EEG Control"),
    ]
    for ax, fn, title, ylabel in (
        (axes[0, 0], lambda e: e["decoded"]["convnext_2way"], "Decoded ConvNeXt 2-Way Identification", "ConvNeXt 2-way"),
        (axes[0, 1], lambda e: e["decoded"]["convnext_2way_matched_minus_shuffled"], "Stimulus-Specific ID (Matched − Shuffled)", "Δ ConvNeXt 2-way"),
        (axes[1, 0], lambda e: e["decoded"]["pixel_residual_pearson_r"], "Decoded Pixel Residual Pearson r", "Pixel Residual r"),
        (axes[1, 1], lambda e: e["decoded"]["convnext_pairwise_cos_diversity"], "Visual Diversity (1 − Mean Pairwise ConvNeXt Cos)", "Diversity"),
    ):
        for rkey, sty, lbl in reg_styles:
            if rkey not in reg:
                continue
            ys = [fn(reg[rkey][f"{s:.2f}"]) for s in xs]
            ax.plot(xs, ys, sty, lw=1.8, markersize=5, label=lbl)
        ax.set_xticks(xs)
        ax.set_xlabel("Diffusion Refinement Strength (Schedule Fraction)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5, ncol=2)
    axes[0, 0].axhline(0.50, color="gray", ls=":", lw=1)
    axes[0, 1].axhline(0.0, color="gray", ls=":", lw=1)
    fig.suptitle("Stage 7.05 — Pretrained Base RAE DiT-DH-XL Unconditional Diffusion Recovery (128 dev_calib)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(fig_dir / "diffusion_recovery_curves.png", bbox_inches="tight")
    plt.close(fig)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage 7.05 — Historical Semantic Recovery & DINO-Base Feasibility")
    ap.add_argument("--s70-dir", type=Path, default=Path("/workspace/things-eeg2/stage7_0_predictability"))
    ap.add_argument("--s67-dir", type=Path, default=Path("/workspace/things-eeg2/stage6_7_multisubject"))
    ap.add_argument("--neuro-cache-dir", type=Path, default=Path("/workspace/things-eeg2/stage6_7_neuro_cache"))
    ap.add_argument("--cache-tag", type=str, default="_ses-04_task-train_run-05_s0_d0.5_s67")
    ap.add_argument(
        "--sub01-s5-neuro-cache-json",
        type=Path,
        default=Path("/workspace/things-eeg2/stage5-neuro-cache/sub-01_ses-04_task-train_run-05_s0_d0.5.json"),
    )
    ap.add_argument(
        "--run-a-dir",
        type=Path,
        default=Path("/workspace/things-eeg2/stage5-cont-artifacts/sub01_d0.5_meta_lplora_lr1e4_bs256"),
    )
    ap.add_argument(
        "--run-a0-dir",
        type=Path,
        default=Path("/workspace/things-eeg2/stage6_1_recovery/run_a0_incumbent_loss"),
    )
    ap.add_argument(
        "--run-c-dir",
        type=Path,
        default=Path("/workspace/things-eeg2/stage6_1_recovery/run_c_canonical_dino"),
    )
    ap.add_argument("--meta-visual-cache", type=Path, default=Path("/workspace/things-eeg2/stage5-visual-cache"))
    ap.add_argument("--things-root", type=Path, default=Path("/workspace/things-eeg2/nm000232"))
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/workspace/things-eeg2/stage7_05_feasibility"),
    )
    ap.add_argument(
        "--dit-subpath",
        type=str,
        default="DiTs/Dinov2/wReg_base/ImageNet256/DiTDH-XL/stage2_model.pt",
    )
    ap.add_argument("--split-seed", type=int, default=20260501)
    ap.add_argument("--seed", type=int, default=33)
    ap.add_argument("--k-per-electrode", type=int, default=32)
    ap.add_argument("--dino-batch-size", type=int, default=64)
    ap.add_argument("--calib-decode-count", type=int, default=128)
    ap.add_argument("--dual-max-epochs", type=int, default=25)
    ap.add_argument("--device", type=str, default="cuda")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    t_all = time.time()
    args = parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[S7.05] Starting Stage 7.05 on device={device}, out_dir={out_dir}", flush=True)

    part_a = run_part_a_historical_recovery(args, out_dir, device)
    part_b, bank_manifests = run_part_b_model_size_and_layer_probes(args, out_dir, device)
    part_c, part_d = run_parts_c_and_d_base_diffusion(args, out_dir, bank_manifests, device)
    part_e = run_part_e_multilayer_complementarity(args, out_dir, part_b, bank_manifests, device)

    fig_dir = out_dir / "figures"
    _render_summary_figures(part_b, part_d, fig_dir)

    report = {
        "stage": "7.05",
        "elapsed_sec": round(time.time() - t_all, 1),
        "part_a_historical_recovery": part_a,
        "part_b_model_size_and_layers": part_b,
        "part_c_base_dit_compatibility": part_c,
        "part_d_diffusion_recovery_benchmark": part_d,
        "part_e_multilayer_complementarity": part_e,
        "figures": {
            "model_size_and_layer_comparison": str(fig_dir / "model_size_and_layer_comparison.png"),
            "diffusion_recovery_curves": str(fig_dir / "diffusion_recovery_curves.png"),
            "dit_oracle_recovery_grid": str(fig_dir / "dit_oracle_recovery_grid.png"),
            "dit_oracle_recovery_grid_preview": str(fig_dir / "dit_oracle_recovery_grid_preview.jpg"),
            "dit_eeg_recovery_grid": str(fig_dir / "dit_eeg_recovery_grid.png"),
            "dit_eeg_recovery_grid_preview": str(fig_dir / "dit_eeg_recovery_grid_preview.jpg"),
        },
    }
    report_path = out_dir / "stage7_05_report.json"
    write_json(report_path, report)
    print(f"[S7.05] ALL COMPLETE in {report['elapsed_sec']}s -> {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
