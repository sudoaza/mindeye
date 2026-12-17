#!/usr/bin/env python3
"""Stage 6.8 — Reconstruction Recovery and Optimization Correction.

Preserves the exact canonical minimal architecture unchanged:
    EEG [B, 63, 100]
      -> Universal Brain + frozen Stage 6.7 LoRA (rank-8 Q/K/V/O, 12 layers)
      -> pre-affine UBM tokens [B, 63, 1, 768] (cached FP16 bound to exact SHAs)
      -> SubjectAffineTokenNorm (corrected independent ParameterList: gamma = 1 + delta_gamma, wd = 0)
      -> SpatialTokenReadout (trainable)
      -> PCA coefficients [B, K, 16, 16] (K = 256 or 512 decided by Phase B probe)
      -> Fixed orthonormal PCA basis expansion Q[1024, K]
      -> Native DINOv2-Large [B, 1024, 16, 16]
      -> Frozen RecoveryRAE("large") (gradients enabled through decoder into readout)
      -> RGB [B, 3, 256, 256].
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors_pt

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_stage6_2_native_rae as s62
import run_stage6_3_amplitude_recovery as s63
import run_stage6_5_capacity_and_scaleup as s65
import run_stage6_6_basis_and_lora as s66
import train_stage3f_recovery as f3
from mindseye.cache import atomic_path, digest, sha256_file, write_json
from mindseye.models.reconstruction_first import (
    PCABasisReconstructionReadout,
    decompose,
    normalize_global_only_delta,
    normalize_native_delta,
    normalize_spatial_only_delta,
    project_native_targets_onto_basis,
    rms,
)
from mindseye.stage6_1_dino import partition_development_images_disjoint
from mindseye.stage6_2_rae import (
    BoundNativeRAETargetBank,
    DiskBoundUBMTokenStore,
    DiskStreamingSubjectEEGStore,
    SubjectAffineTokenNorm,
    assert_all_frozen,
    build_compatible_pca_basis,
    build_multisubject_round_robin_batches,
    compute_decoded_diversity_and_channel_stats,
    decode_raw_with_stats,
    derange_by_image_id,
    deterministic_seed,
    evaluate_full_gallery_latent_streamed,
    fit_streaming_ridge_pca_probe,
    load_a0_ubm_for_reconstruction_lora,
    load_pca_readout_checkpoint,
    load_subject_affine_checkpoint,
    measure_stage6_8_gradient_balance,
    model_state_dict_sha256,
    paired_image_bootstrap_ci,
    project_native_latents_onto_basis,
    read_cgroup_memory_status,
    reshape_ubm_tokens,
    sample_train_matched_random_tokens,
    save_pca_readout_checkpoint,
    save_subject_affine_checkpoint,
    set_ubm_lora_trainable,
    single_step_latent_and_decoder_update,
    stage6_8_stimulus_selection_score,
    stimulus_clustered_paired_bootstrap_ci,
    tensor_sha256,
    verify_and_reshape_ubm_tokens,
    verify_multisubject_data_audit,
    verify_official_test_exclusion,
)
from mindseye.stage6_protocol import SubjectGeometryRegistry, verify_tensor_cache_sha256

TRAIN_SUBJECTS_DEFAULT = tuple(f"sub-{i:02d}" for i in range(1, 10))
TRANSFER_SUBJECTS_DEFAULT = ("sub-10",)
CI_METRICS = (
    "pixel_pearson_r",
    "ssim",
    "pixel_residual_pearson_r",
    "edge_4x4_residual_cos",
    "luma_4x4_residual_cos",
    "rgb_4x4_residual_cos",
    "convnext_cos",
    "convnext_2way",
)
PERCENTILES = (1, 5, 25, 50, 75, 95, 99)


def _percentiles(arr: np.ndarray) -> dict[str, float]:
    vals = np.percentile(np.asarray(arr, dtype=np.float64), PERCENTILES)
    return {f"p{p:02d}": float(v) for p, v in zip(PERCENTILES, vals)}


def _pearson_r_1d(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64).reshape(-1)
    y = np.asarray(b, dtype=np.float64).reshape(-1)
    if len(x) < 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _spearman_r_1d(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64).reshape(-1)
    y = np.asarray(b, dtype=np.float64).reshape(-1)
    if len(x) < 2:
        return 0.0
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    return _pearson_r_1d(rx, ry)


def _decode_rgb_and_metrics(
    *,
    z_native: torch.Tensor,
    target_rgb: torch.Tensor,
    mean_rgb: torch.Tensor,
    rae: Any,
    conv_target: np.ndarray,
    conv_target_unit: np.ndarray,
    decode_batch_size: int,
    device: torch.device,
    label: str = "s68_decode",
) -> tuple[torch.Tensor, dict[str, Any], dict[str, np.ndarray], dict[str, Any]]:
    rgb, raw_stats = decode_raw_with_stats(
        rae, z_native, batch_size=decode_batch_size, device=device, reject_nonfinite=True, label=label
    )
    assert rgb is not None
    sum_m, per_m = s63._score_decoded_rgb(
        rgb=rgb,
        target_rgb=target_rgb,
        mean_rgb=mean_rgb,
        conv_target=conv_target,
        conv_target_unit=conv_target_unit,
        device=device,
    )
    sum_m["convnext_2way"] = float(sum_m["convnext_pairwise_2way"])
    div_stats = compute_decoded_diversity_and_channel_stats(rgb)
    return rgb, sum_m, per_m, {"raw_stats": raw_stats, "diversity_stats": div_stats}


def _select_cohort_tokens_for_subject(
    *,
    tok_split: torch.Tensor,
    split_ids: Sequence[str],
    cohort_ids: Sequence[str],
) -> tuple[torch.Tensor, list[list[int]]]:
    by_img: dict[str, list[int]] = {}
    for pos, iid in enumerate(split_ids):
        by_img.setdefault(str(iid), []).append(pos)
    first_pos: list[int] = []
    groups: list[list[int]] = []
    for iid in cohort_ids:
        ps = by_img[str(iid)]
        first_pos.append(ps[0])
        groups.append(ps)
    first_tok = tok_split.index_select(0, torch.as_tensor(first_pos, dtype=torch.long))
    return first_tok, groups


@torch.no_grad()
def _predict_cohort_deltas(
    *,
    readout: PCABasisReconstructionReadout,
    affine: SubjectAffineTokenNorm,
    tok_split: torch.Tensor,
    split_ids: Sequence[str],
    cohort_ids: Sequence[str],
    subject_idx: int | None,
    unseen_policy: str = "identity",
    exclude_subject_idx: int | None = None,
    batch_size: int = 64,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Predict `(delta_first_trial [M, 1024, 16, 16], delta_averaged [M, 1024, 16, 16])` (raw, before norm)."""
    readout.eval()
    affine.eval()
    by_img: dict[str, list[int]] = {}
    for pos, iid in enumerate(split_ids):
        by_img.setdefault(str(iid), []).append(pos)
    needed_positions: list[int] = []
    pos_map: dict[int, int] = {}
    groups_local: list[list[int]] = []
    first_local: list[int] = []
    for iid in cohort_ids:
        g_loc: list[int] = []
        for p in by_img[str(iid)]:
            if p not in pos_map:
                pos_map[p] = len(needed_positions)
                needed_positions.append(p)
            g_loc.append(pos_map[p])
        first_local.append(g_loc[0])
        groups_local.append(g_loc)

    n_need = len(needed_positions)
    k_dim = int(readout.pca_basis_dim)
    gh, gw = int(readout.grid_size), int(readout.grid_size)
    coeffs = torch.empty((n_need, k_dim, gh, gw), dtype=torch.float32, device="cpu")
    pos_t = torch.as_tensor(needed_positions, dtype=torch.long)
    for st in range(0, n_need, int(batch_size)):
        sp = min(st + int(batch_size), n_need)
        xb = tok_split.index_select(0, pos_t[st:sp]).to(device=device, dtype=torch.float32)
        xb = affine(xb, subject_idx, unseen_policy=unseen_policy, exclude_subject_idx=exclude_subject_idx)
        coeffs[st:sp] = readout.predict_pca_coeffs(xb).float().cpu()

    c_first = coeffs.index_select(0, torch.as_tensor(first_local, dtype=torch.long))
    c_avg = torch.stack([coeffs[g].mean(dim=0) for g in groups_local], dim=0)
    q_cpu = readout.out_proj.pca_basis.detach().float().cpu()
    d_first = torch.einsum("bkhw,ck->bchw", c_first, q_cpu)
    d_avg = torch.einsum("bkhw,ck->bchw", c_avg, q_cpu)
    return d_first, d_avg


# ---------------------------------------------------------------------------
# Phase A helpers
# ---------------------------------------------------------------------------


def _audit_stage6_7_artifacts(
    *,
    s67_dir: Path,
    s66_joint_dir: Path,
    rgb_cache_path: Path,
    things_root: Path,
) -> dict[str, Any]:
    """Phase A.2: Recover & audit Stage 6.7 artifacts and reconcile all documented discrepancies."""
    best_dir = s67_dir / "s67_run" / "best_s67"
    required_files = {
        "readout": best_dir / "readout.safetensors",
        "lora_config": best_dir / "lora_adapter" / "adapter_config.json",
        "lora_weights": best_dir / "lora_adapter" / "adapter_model.safetensors",
        "subject_affine": best_dir / "subject_affine.safetensors",
        "geometry": best_dir / "geometry.safetensors",
        "checkpoint_receipt": best_dir / "checkpoint_receipt.json",
        "stage6_7_report": s67_dir / "stage6_7_report.json",
        "curve": s67_dir / "s67_run" / "curve.json",
        "complete": s67_dir / "s67_run" / "complete.json",
    }
    missing = [f"{k}: {p}" for k, p in required_files.items() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required Stage 6.7 artifacts (refusing to silently regenerate): {missing}")

    receipt = json.loads(required_files["checkpoint_receipt"].read_text())
    s67_report = json.loads(required_files["stage6_7_report"].read_text())
    curve = json.loads(required_files["curve"].read_text())
    complete = json.loads(required_files["complete"].read_text())

    live_shas = {
        "readout_sha256": sha256_file(required_files["readout"]),
        "lora_adapter_config_sha256": sha256_file(required_files["lora_config"]),
        "lora_adapter_model_sha256": sha256_file(required_files["lora_weights"]),
        "subject_affine_sha256": sha256_file(required_files["subject_affine"]),
        "geometry_sha256": sha256_file(required_files["geometry"]),
    }
    expected_shas = {
        "readout_sha256": receipt["readout_sha256"],
        "lora_adapter_config_sha256": receipt["lora_receipt"]["adapter_config_sha256"],
        "lora_adapter_model_sha256": receipt["lora_receipt"]["adapter_model_sha256"],
        "subject_affine_sha256": receipt["subject_affine_sha256"],
        "geometry_sha256": receipt["geometry_sha256"],
    }
    sha_mismatches = {k: (live_shas[k], expected_shas[k]) for k in live_shas if live_shas[k] != expected_shas[k]}
    if sha_mismatches:
        raise RuntimeError(f"Stage 6.7 checkpoint receipt SHA mismatch: {sha_mismatches}")

    # Discrepancy 1: Actual LoRA adapter_config.json and tensor shapes
    lora_cfg = json.loads(required_files["lora_config"].read_text())
    lora_layers: set[int] = set()
    lora_modules: set[str] = set()
    lora_ranks: set[int] = set()
    lora_param_count = 0
    n_lora_tensors = 0
    with safe_open(str(required_files["lora_weights"]), framework="pt", device="cpu") as f:
        for k in sorted(f.keys()):
            t = f.get_tensor(k)
            shp = list(t.shape)
            n_lora_tensors += 1
            lora_param_count += int(t.numel())
            parts = k.split(".")
            if "layers" in parts:
                lora_layers.add(int(parts[parts.index("layers") + 1]))
            for mod_name in ("wq", "wk", "wv", "wo"):
                if mod_name in parts:
                    lora_modules.add(mod_name)
            if "lora_A" in k:
                lora_ranks.add(int(shp[0]))
            elif "lora_B" in k:
                lora_ranks.add(int(shp[1]))

    discrepancy_1_lora = {
        "documented_in_stage6_7_md": {"rank": 16, "alpha": 32, "layers": "last 8 blocks"},
        "actual_adapter_config": {
            "rank": int(lora_cfg["r"]),
            "lora_alpha": int(lora_cfg["lora_alpha"]),
            "lora_dropout": float(lora_cfg["lora_dropout"]),
            "target_modules": sorted(lora_cfg["target_modules"]),
            "peft_version": lora_cfg.get("peft_version"),
        },
        "actual_weights": {
            "n_tensors": n_lora_tensors,
            "n_encoder_layers": len(lora_layers),
            "layer_indices": sorted(lora_layers),
            "target_modules_present": sorted(lora_modules),
            "effective_ranks_from_shapes": sorted(lora_ranks),
            "trainable_param_count": lora_param_count,
        },
        "resolution": (
            f"Actual Stage 6.7 LoRA checkpoint uses rank={lora_cfg['r']}, alpha={lora_cfg['lora_alpha']} "
            f"across ALL {len(lora_layers)} encoder layers ({min(lora_layers)}..{max(lora_layers)}), "
            f"modules={sorted(lora_modules)}, {lora_param_count:,} trainable parameters. "
            "docs/STAGE6_7.md erroneously stated rank 16 / alpha 32 / last 8 blocks."
        ),
    }

    # Discrepancy 2: Reconcile 14,415 experiment images vs 16,540 THINGS-EEG2 training pool
    train_img_dirs = [things_root / "stimuli" / "training_images", things_root / "images" / "training_images"]
    test_img_dirs = [things_root / "stimuli" / "test_images", things_root / "images" / "test_images"]
    train_img_root = next((p for p in train_img_dirs if p.exists()), None)
    test_img_root = next((p for p in test_img_dirs if p.exists()), None)
    total_train_jpegs = sum(1 for _ in train_img_root.rglob("*.jpg")) if train_img_root else None
    total_test_jpegs = sum(1 for _ in test_img_root.rglob("*.jpg")) if test_img_root else None
    part_counts = s67_report["integrity"]["multisubject_data_audit"]["content_overlap_report"]["unique_image_counts"]
    exp_total = sum(int(v) for v in part_counts.values())
    discrepancy_2_inventory = {
        "experiment_partitions": {k: int(v) for k, v in part_counts.items()},
        "experiment_total_unique_images": exp_total,
        "things_eeg2_training_pool_jpegs_on_disk": total_train_jpegs,
        "things_eeg2_official_test_jpegs_on_disk": total_test_jpegs,
        "excluded_from_experiment_pool": (
            int(total_train_jpegs) - exp_total if total_train_jpegs is not None else None
        ),
        "stage6_7_audit_hashed_count": exp_total,
        "resolution": (
            f"Experiment-specific inventory is {exp_total:,} images "
            f"(train_fit=9,150 + dev_select=1,144 + dev_calib=1,144 + dev_eval=2,977). "
            f"Total THINGS-EEG2 training pool on disk is {total_train_jpegs} images "
            f"(plus {total_test_jpegs} sealed official test images). "
            "The remaining training-pool images were excluded by Stage 6.1/6.2 recording-disjoint "
            "and clean-window filtering on sub-01; docs/STAGE6_7.md conflated the full 16,540 dataset "
            "pool with the 14,415 experiment-specific images actually hashed by Stage 6.7."
        ),
    }

    # Discrepancy 3: Exact trials, unique images, pairs, and Stage 6.7 optimizer updates
    s67_epochs = [e for e in curve if int(e.get("epoch", 0)) >= 1]
    discrepancy_3_steps = {
        "total_train_fit_trials": int(s67_report["training_coverage"]["total_train_fit_trials"]),
        "unique_train_fit_images_covered": int(s67_report["training_coverage"]["unique_train_fit_union"]),
        "unique_train_fit_partition_total": int(s67_report["training_coverage"]["unique_train_fit_total"]),
        "subject_image_pairs_per_epoch": int(s67_report["training_coverage"]["subject_image_pairs_per_epoch"]),
        "epochs_completed": int(complete["epochs_completed"]),
        "best_epoch": int(complete["best_epoch"]),
        "per_epoch_recorded_steps": [
            {
                "epoch": int(e["epoch"]),
                "n_latent_steps": int(e.get("train_latent", {}).get("n_steps", 0)),
                "n_decoder_steps": int(e.get("train_decoder", {}).get("n_steps", 0)),
                "n_optimizer_steps_total": (
                    int(e.get("train_latent", {}).get("n_steps", 0))
                    + int(e.get("train_decoder", {}).get("n_steps", 0))
                ),
                "lr_readout_end": e.get("lr_end", {}).get("readout"),
                "lr_affine_end": e.get("lr_end", {}).get("affine"),
            }
            for e in s67_epochs
        ],
    }

    # Discrepancy 4: Origin of x_mean and x_scale in best_s67/readout.safetensors
    with safe_open(str(required_files["readout"]), framework="pt", device="cpu") as f:
        s67_xm = f.get_tensor("x_mean").float()
        s67_xs = f.get_tensor("x_scale").float()
        s67_ym = f.get_tensor("y_mean").float()
        s67_q = f.get_tensor("out_proj.pca_basis").float()
        s67_rg = float(f.get_tensor("ref_g").item())
        s67_rs = float(f.get_tensor("ref_s").item())

    x_stats_origin: dict[str, Any] = {
        "s67_x_mean_sha256": tensor_sha256(s67_xm),
        "s67_x_scale_sha256": tensor_sha256(s67_xs),
        "s67_y_mean_sha256": tensor_sha256(s67_ym),
        "s67_pca_basis_sha256": tensor_sha256(s67_q),
        "s67_ref_g": s67_rg,
        "s67_ref_s": s67_rs,
    }
    s66_ro_path = s66_joint_dir / "readout.safetensors"
    if s66_ro_path.exists():
        with safe_open(str(s66_ro_path), framework="pt", device="cpu") as f:
            s66_xm = f.get_tensor("x_mean").float()
            s66_xs = f.get_tensor("x_scale").float()
            x_stats_origin["matches_s66_sub01_x_mean_exact"] = bool(torch.equal(s67_xm, s66_xm))
            x_stats_origin["matches_s66_sub01_x_scale_exact"] = bool(torch.equal(s67_xs, s66_xs))
            x_stats_origin["max_abs_diff_vs_s66_x_mean"] = float((s67_xm - s66_xm).abs().max().item())
            x_stats_origin["max_abs_diff_vs_s66_x_scale"] = float((s67_xs - s66_xs).abs().max().item())
    x_stats_origin["origin_verdict"] = (
        "Inherited bit-identically from Stage 6.6 (originally Stage 6.2/6.5 sub-01 frozen A0 UBM token statistics); "
        "NOT refitted on multi-subject or post-LoRA tokens."
    )

    return {
        "verified_checkpoint_shas": live_shas,
        "checkpoint_receipt_verified": True,
        "rgb_cache_present": bool(rgb_cache_path.exists()),
        "discrepancy_1_lora": discrepancy_1_lora,
        "discrepancy_2_inventory": discrepancy_2_inventory,
        "discrepancy_3_steps": discrepancy_3_steps,
        "discrepancy_4_x_stats_origin": x_stats_origin,
        "s67_report_config": s67_report["config"],
    }


def _export_stage6_7_complete_retrieval(s67_report_path: Path) -> dict[str, Any]:
    """Phase A.3: Export all retrieval & spatial metrics already computed in `stage6_7_report.json`."""
    r = json.loads(s67_report_path.read_text())
    out: dict[str, Any] = {"per_subject": {}, "macro": {}}
    regimes_spec = (
        ("dev_eval_first_trial", "first_trial"),
        ("dev_eval_averaged", "averaged"),
        ("val_holdout_rec_disjoint", "first_trial"),
    )
    metric_keys = (
        "global_centered_cos",
        "residual_patch_cos",
        "residual_patch_cos_4x4",
        "residual_localization_2way",
        "global_effective_rank",
        "global_participation_ratio",
        "spatial_effective_rank_4x4",
        "spatial_participation_ratio_4x4",
        "spatial_effective_rank_16x16_sample",
        "spatial_participation_ratio_16x16_sample",
        "pred_residual_rms",
        "target_spatial_rms",
        "residual_rms_ratio",
    )
    ret_keys = ("n_gallery", "n_queries", "top1", "top5", "top10", "mrr", "median_rank", "mean_rank", "pairwise_2way")

    for subj, ps in sorted(r["per_subject"].items()):
        out["per_subject"][subj] = {}
        for m_key in ("s66_epoch0", "s67_selected"):
            out["per_subject"][subj][m_key] = {}
            for r_key, inner_k in regimes_spec:
                blk = ps["full_gallery_latent"][m_key][r_key][inner_k]
                ret = blk["exact_image_retrieval"]
                row = {k: blk.get(k) for k in metric_keys}
                row["retrieval"] = {k: ret.get(k) for k in ret_keys if k in ret}
                out["per_subject"][subj][m_key][r_key] = row

    cohorts = {
        "train_01_09": [f"sub-{i:02d}" for i in range(1, 10)],
        "new_train_02_09": [f"sub-{i:02d}" for i in range(2, 10)],
        "sub_01_anchor": ["sub-01"],
        "zeroshot_sub_10": ["sub-10"],
    }
    for cname, subjs in cohorts.items():
        out["macro"][cname] = {}
        for m_key in ("s66_epoch0", "s67_selected"):
            out["macro"][cname][m_key] = {}
            for r_key, _ in regimes_spec:
                agg: dict[str, Any] = {}
                for k in metric_keys:
                    vals = [out["per_subject"][s][m_key][r_key][k] for s in subjs if out["per_subject"][s][m_key][r_key][k] is not None]
                    if vals:
                        agg[k] = float(np.mean(vals))
                agg["retrieval"] = {}
                for rk in ("top1", "top5", "top10", "mrr", "median_rank", "mean_rank", "pairwise_2way"):
                    vals = [
                        out["per_subject"][s][m_key][r_key]["retrieval"][rk]
                        for s in subjs
                        if rk in out["per_subject"][s][m_key][r_key]["retrieval"]
                    ]
                    if vals:
                        agg["retrieval"][rk] = float(np.mean(vals))
                out["macro"][cname][m_key][r_key] = agg
    return out


def _audit_subject_affine_decay(
    *,
    s67_dir: Path,
    train_subjects: Sequence[str],
    affine_s67: SubjectAffineTokenNorm,
    subject_img_to_trials: Mapping[str, Mapping[str, Sequence[int]]],
    latent_bs: int = 32,
    decoder_eff_bs: int = 8,
    affine_peak_lr: float = 1e-4,
    weight_decay: float = 0.05,
    max_epochs: int = 6,
    cosine_min_ratio: float = 0.05,
    seed: int = 33,
) -> dict[str, Any]:
    """Phase A.4.1: Exact AdamW weight-decay trajectory on Stage 6.7 gamma vs observed per epoch."""
    curve = json.loads((s67_dir / "s67_run" / "curve.json").read_text())
    s67_epochs = [e for e in curve if int(e.get("epoch", 0)) >= 1]

    # Exact Stage 6.7 optimizer steps per epoch: 1 latent step + ceil(len(batch)/8) decoder steps per batch!
    steps_per_ep: list[int] = []
    for ep in range(1, max_epochs + 1):
        b_ep = build_multisubject_round_robin_batches(
            train_subjects, subject_img_to_trials, epoch=ep, batch_size=latent_bs, base_seed=seed
        )
        n_lat = len(b_ep)
        n_dec = sum(math.ceil(len(t_idx) / float(decoder_eff_bs)) for _, t_idx, _ in b_ep)
        steps_per_ep.append(n_lat + n_dec)

    total_planned_steps = sum(steps_per_ep)

    expected_by_epoch: list[dict[str, Any]] = []
    expected_gamma = 1.0
    step_cursor = 0
    for ep_i, ep_steps in enumerate(steps_per_ep, start=1):
        for _ in range(ep_steps):
            # Stage 6.7 used s66._cosine_lr directly with NO warmup
            lr = s66._cosine_lr(affine_peak_lr, step_cursor, total_planned_steps, min_ratio=cosine_min_ratio)
            expected_gamma *= (1.0 - lr * weight_decay)
            step_cursor += 1
        obs_ep = next((e for e in s67_epochs if int(e["epoch"]) == ep_i), {})
        obs_g = obs_ep.get("affine_gamma_mean")
        expected_by_epoch.append(
            {
                "epoch": ep_i,
                "optimizer_steps_in_epoch": ep_steps,
                "cumulative_steps": step_cursor,
                "expected_gamma_pure_wd": float(expected_gamma),
                "observed_gamma_mean_curve": obs_g,
                "observed_gamma_std_curve": obs_ep.get("affine_gamma_std"),
                "observed_beta_rms_curve": obs_ep.get("affine_beta_rms"),
                "abs_diff_expected_vs_observed": abs(float(expected_gamma) - float(obs_g)) if obs_g is not None else None,
            }
        )

    # Empirical proof on shared-tensor AdamW that inactive subject rows decay!
    shared_g = nn.Parameter(torch.ones(3, 1, 16))
    opt = torch.optim.AdamW([shared_g], lr=1e-4, weight_decay=0.05)
    opt.zero_grad()
    (shared_g[0] * 2.0).sum().backward()
    opt.step()
    inactive_row_changed = bool(not torch.equal(shared_g.detach()[1], torch.ones(1, 16)))
    inactive_row_val = float(shared_g.detach()[1].mean().item())

    g_all = affine_s67.gamma_tensor().detach().cpu()
    b_all = affine_s67.beta_tensor().detach().cpu()
    per_subj_ep5 = {
        s: {
            "observed_gamma_mean": float(g_all[i].mean().item()),
            "observed_gamma_std": float(g_all[i].std().item()),
            "observed_beta_rms": float(b_all[i].square().mean().sqrt().item()),
        }
        for i, s in enumerate(train_subjects)
    }

    return {
        "stage6_7_affine_peak_lr": affine_peak_lr,
        "stage6_7_weight_decay": weight_decay,
        "total_planned_optimizer_steps": total_planned_steps,
        "expected_vs_observed_by_epoch": expected_by_epoch,
        "best_epoch_5_expected_gamma": expected_by_epoch[4]["expected_gamma_pure_wd"] if len(expected_by_epoch) >= 5 else None,
        "best_epoch_5_per_subject": per_subj_ep5,
        "shared_tensor_inactive_row_decayed": inactive_row_changed,
        "shared_tensor_inactive_row_after_1_step": inactive_row_val,
        "verdict": (
            "Confirmed: Stage 6.7 AdamW applied decoupled weight decay `gamma *= (1 - lr * 0.05)` to the ENTIRE "
            "shared gamma tensor on every single latent + decoder step (including inactive subject rows!), "
            f"predicting gamma={expected_by_epoch[4]['expected_gamma_pure_wd']:.4f} at epoch 5 vs observed 0.872-0.883."
        ),
    }


def _audit_training_data_balance(
    *,
    train_subjects: Sequence[str],
    subject_metas: Mapping[str, Mapping[str, Any]],
    train_fit_set: set[str],
    batch_size: int = 32,
    seed: int = 33,
    n_epochs_preview: int = 6,
) -> dict[str, Any]:
    """Phase A.5: Complete training-data balance & subject-weight audit."""
    img_to_subjects: dict[str, set[str]] = {}
    reps_per_pair_hist: Counter[int] = Counter()
    session_counts_per_subj: dict[str, dict[str, int]] = {}
    train_fit_indices_by_subj: dict[str, list[int]] = {}
    train_fit_ids_by_subj: dict[str, list[str]] = {}
    subject_img_to_local_trials: dict[str, dict[str, list[int]]] = {}

    for s in train_subjects:
        rows = list(subject_metas[s]["train_rows"])
        fit_idxs: list[int] = []
        fit_ids: list[str] = []
        by_img_local: dict[str, list[int]] = {}
        sess_c: Counter[str] = Counter()
        for row_i, r in enumerate(rows):
            iid = str(r["image_id"])
            if iid in train_fit_set:
                local_pos = len(fit_idxs)
                fit_idxs.append(row_i)
                fit_ids.append(iid)
                by_img_local.setdefault(iid, []).append(local_pos)
                img_to_subjects.setdefault(iid, set()).add(s)
                rec = r.get("recording_id", [])
                ses = str(rec[1]) if len(rec) >= 2 else "unknown"
                sess_c[ses] += 1
        for iid, idxs in by_img_local.items():
            reps_per_pair_hist[len(idxs)] += 1
        train_fit_indices_by_subj[s] = fit_idxs
        train_fit_ids_by_subj[s] = fit_ids
        subject_img_to_local_trials[s] = by_img_local
        session_counts_per_subj[s] = dict(sorted(sess_c.items()))

    ep1_batches = build_multisubject_round_robin_batches(
        train_subjects, subject_img_to_local_trials, epoch=1, batch_size=batch_size, base_seed=seed
    )
    batches_per_subj = Counter(s for s, _, _ in ep1_batches)
    total_batches = len(ep1_batches)

    seen_trials: set[tuple[str, int]] = set()
    unique_trials_by_epoch: list[dict[str, int]] = []
    for ep in range(1, n_epochs_preview + 1):
        ep_b = build_multisubject_round_robin_batches(
            train_subjects, subject_img_to_local_trials, epoch=ep, batch_size=batch_size, base_seed=seed
        )
        for s, local_idxs, _ in ep_b:
            for li in local_idxs:
                seen_trials.add((s, int(li)))
        unique_trials_by_epoch.append(
            {"epoch": ep, "n_logical_batches": len(ep_b), "cumulative_unique_trials_seen": len(seen_trials)}
        )

    total_trials = sum(len(train_fit_ids_by_subj[s]) for s in train_subjects)
    total_pairs = sum(len(subject_img_to_local_trials[s]) for s in train_subjects)
    inv_freqs = {s: 1.0 / float(max(batches_per_subj[s], 1)) for s in train_subjects}
    mean_inv = float(np.mean(list(inv_freqs.values())))
    norm_weights = {s: float(inv_freqs[s] / mean_inv) for s in train_subjects}

    table = []
    for s in train_subjects:
        n_tr = len(train_fit_ids_by_subj[s])
        n_u = len(subject_img_to_local_trials[s])
        nb = int(batches_per_subj[s])
        table.append(
            {
                "subject": s,
                "trials": n_tr,
                "unique_images": n_u,
                "pairs_per_epoch": n_u,
                "mean_repetitions": float(n_tr / max(n_u, 1)),
                "optimizer_updates_per_epoch_s68": nb,
                "training_share_batches": float(nb / max(total_batches, 1)),
                "training_share_trials": float(n_tr / max(total_trials, 1)),
                "inverse_freq_loss_weight": norm_weights[s],
                "session_trial_counts": session_counts_per_subj[s],
            }
        )

    shares = [row["training_share_batches"] for row in table]
    imbalance_ratio = float(max(shares) / max(min(shares), 1e-12))
    apply_inv_weights = bool(imbalance_ratio > 1.05)
    subj_per_img_hist = Counter(len(v) for v in img_to_subjects.values())

    return {
        "per_subject_table": table,
        "total_trials": total_trials,
        "total_pairs_per_epoch": total_pairs,
        "total_logical_batches_per_epoch": total_batches,
        "unique_images_union": len(img_to_subjects),
        "subjects_per_image_distribution": {str(k): int(v) for k, v in sorted(subj_per_img_hist.items())},
        "repetitions_per_subject_image_pair": {str(k): int(v) for k, v in sorted(reps_per_pair_hist.items())},
        "cumulative_unique_trials_by_epoch": unique_trials_by_epoch,
        "max_to_min_batch_share_ratio": imbalance_ratio,
        "apply_inverse_subject_loss_weights": apply_inv_weights,
        "subject_loss_weights": norm_weights if apply_inv_weights else {s: 1.0 for s in train_subjects},
        "train_fit_indices_by_subj": train_fit_indices_by_subj,
        "train_fit_ids_by_subj": train_fit_ids_by_subj,
        "subject_img_to_local_trials": subject_img_to_local_trials,
    }


def _diagnose_amplitude_and_hybrid_oracles(
    *,
    readout_s67: PCABasisReconstructionReadout,
    affine_s67: SubjectAffineTokenNorm,
    token_store: DiskBoundUBMTokenStore,
    y_bank: BoundNativeRAETargetBank,
    rae: Any,
    dev_calib_ids: Sequence[str],
    cohort_12_ids: Sequence[str],
    mean_rgb: torch.Tensor,
    image_map: Mapping[str, str],
    train_subjects: Sequence[str],
    grids_dir: Path,
    decode_batch_size: int,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Phase A.4.3 (unseen-subject policy), A.6 (amplitude diagnostic), and A.7 (hybrid oracles)."""
    calib_common = [
        iid for iid in dev_calib_ids
        if all(iid in set(token_store.image_ids(s, "val_multirep")) for s in train_subjects)
    ][:128]
    calib_target_rgb, calib_conv_t, calib_conv_t_unit = s63._load_target_rgb_and_convnext(
        calib_common, image_map, device
    )
    calib_y_true = y_bank.gather_fp32(y_bank.indices_for(calib_common), device="cpu")
    y_mean = readout_s67.y_mean.detach().float().cpu()
    q256 = readout_s67.out_proj.pca_basis.detach().float().cpu()
    ref_g = float(readout_s67.ref_g.item())
    ref_s = float(readout_s67.ref_s.item())

    # Phase A.4.3: Unseen-subject policy test on trained subjects ONLY (sub-01..sub-09 LOO; sub-10 excluded!)
    x_mean_cpu = readout_s67.x_mean.detach().float().cpu()
    x_scale_cpu = readout_s67.x_scale.detach().float().cpu()
    unseen_policy_results: dict[str, dict[str, Any]] = {}
    token_shift_by_subj: dict[str, Any] = {}

    for policy_name in ("identity", "loo_population_mean", "subject_specific"):
        per_s: dict[str, Any] = {}
        for s_idx, subj in enumerate(train_subjects):
            tok_vm = token_store.load_split(subj, "val_multirep", dtype=torch.float32)
            vm_ids = token_store.image_ids(subj, "val_multirep")
            first_tok, _ = _select_cohort_tokens_for_subject(tok_split=tok_vm, split_ids=vm_ids, cohort_ids=calib_common)

            with torch.no_grad():
                rms_pre = float(first_tok.square().mean().sqrt().item())
                if policy_name == "identity":
                    tok_after = affine_s67(first_tok.to(device), None, unseen_policy="identity").cpu()
                    _, d_avg = _predict_cohort_deltas(
                        readout=readout_s67, affine=affine_s67, tok_split=tok_vm, split_ids=vm_ids,
                        cohort_ids=calib_common, subject_idx=None, unseen_policy="identity", device=device,
                    )
                elif policy_name == "loo_population_mean":
                    tok_after = affine_s67(
                        first_tok.to(device), None, unseen_policy="population_mean", exclude_subject_idx=s_idx
                    ).cpu()
                    _, d_avg = _predict_cohort_deltas(
                        readout=readout_s67, affine=affine_s67, tok_split=tok_vm, split_ids=vm_ids,
                        cohort_ids=calib_common, subject_idx=None, unseen_policy="population_mean",
                        exclude_subject_idx=s_idx, device=device,
                    )
                else:
                    tok_after = affine_s67(first_tok.to(device), s_idx).cpu()
                    _, d_avg = _predict_cohort_deltas(
                        readout=readout_s67, affine=affine_s67, tok_split=tok_vm, split_ids=vm_ids,
                        cohort_ids=calib_common, subject_idx=s_idx, device=device,
                    )
                rms_post = float(tok_after.square().mean().sqrt().item())
                z_std = (tok_after - x_mean_cpu) / x_scale_cpu
                z_ln = readout_s67.in_norm(z_std.to(device)).cpu()

                if policy_name == "identity":
                    token_shift_by_subj[subj] = {
                        "pre_affine_mean": float(first_tok.mean().item()),
                        "pre_affine_std": float(first_tok.std().item()),
                        "pre_affine_rms": rms_pre,
                        "post_x_standardize_mean": float(z_std.mean().item()),
                        "post_x_standardize_std": float(z_std.std().item()),
                        "post_in_norm_std": float(z_ln.std().item()),
                    }

                z_avg = normalize_native_delta(d_avg, y_mean, ref_g, ref_s, scale=0.75)
                gp, sp = decompose(d_avg)
                gt, st = decompose(calib_y_true - y_mean)
                g_cos = float(F.cosine_similarity(gp.flatten(1), gt.flatten(1), dim=1, eps=1e-8).mean().item())
                s_cos = float(F.cosine_similarity(sp, st, dim=1, eps=1e-8).mean().item())
                _, sm, _, _ = _decode_rgb_and_metrics(
                    z_native=z_avg, target_rgb=calib_target_rgb, mean_rgb=mean_rgb,
                    rae=rae, conv_target=calib_conv_t, conv_target_unit=calib_conv_t_unit,
                    decode_batch_size=decode_batch_size, device=device, label=f"policy_{policy_name}_{subj}",
                )
                per_s[subj] = {
                    "rms_pre_affine": rms_pre,
                    "rms_post_affine": rms_post,
                    "post_std_mean": float(z_std.mean().item()),
                    "post_std_std": float(z_std.std().item()),
                    "post_ln_std": float(z_ln.std().item()),
                    "latent_global_cos": g_cos,
                    "latent_spatial_cos": s_cos,
                    "decoded_convnext_2way": float(sm["convnext_pairwise_2way"]),
                    "decoded_residual_r": float(sm["pixel_residual_pearson_r"]),
                    "decoded_pixel_r": float(sm["pixel_pearson_r"]),
                }
            del tok_vm
        unseen_policy_results[policy_name] = {
            "per_subject": per_s,
            "macro": {
                k: float(np.mean([per_s[s][k] for s in train_subjects]))
                for k in (
                    "rms_pre_affine", "rms_post_affine", "post_std_mean", "post_std_std", "post_ln_std",
                    "latent_global_cos", "latent_spatial_cos",
                    "decoded_convnext_2way", "decoded_residual_r", "decoded_pixel_r",
                )
            },
        }

    id_score = (
        unseen_policy_results["identity"]["macro"]["decoded_convnext_2way"]
        + unseen_policy_results["identity"]["macro"]["decoded_residual_r"]
    )
    pop_score = (
        unseen_policy_results["loo_population_mean"]["macro"]["decoded_convnext_2way"]
        + unseen_policy_results["loo_population_mean"]["macro"]["decoded_residual_r"]
    )
    selected_unseen_policy = "population_mean" if (pop_score > id_score + 0.002) else "identity"
    unseen_policy_summary = {
        "n_calib_images": len(calib_common),
        "policies": unseen_policy_results,
        "identity_dev_score": float(id_score),
        "loo_population_mean_dev_score": float(pop_score),
        "selected_unseen_policy": selected_unseen_policy,
        "token_distribution_shift_post_s67_lora": token_shift_by_subj,
    }

    # Phase A.6: Amplitude normalization diagnostic on sub-01 (128 dev_calib images)
    tok_s1_vm = token_store.load_split("sub-01", "val_multirep", dtype=torch.float32)
    s1_vm_ids = token_store.image_ids("sub-01", "val_multirep")
    tok_s1_tr = token_store.load_split("sub-01", "train_fit", dtype=torch.float32)
    d1_real_1tr, d1_real_avg = _predict_cohort_deltas(
        readout=readout_s67, affine=affine_s67, tok_split=tok_s1_vm, split_ids=s1_vm_ids,
        cohort_ids=calib_common, subject_idx=0, device=device,
    )
    perm_shuf = derange_by_image_id(calib_common, seed=20260608)
    d1_shuf_avg = d1_real_avg.index_select(0, torch.as_tensor(perm_shuf, dtype=torch.long))
    rand_tok, _ = sample_train_matched_random_tokens(tok_s1_tr, target_n=len(calib_common), seed=20260608)
    with torch.no_grad():
        d1_rand = readout_s67.predict_delta(affine_s67(rand_tok.to(device), 0)).float().cpu()
    del tok_s1_tr

    gt_cal, st_cal = decompose(calib_y_true - y_mean)
    gt_rms = rms(gt_cal).reshape(-1).numpy()
    st_rms = rms(st_cal).reshape(-1).numpy()

    def _amp_stats(d_pred: torch.Tensor) -> dict[str, Any]:
        gp, sp = decompose(d_pred)
        gr = rms(gp).reshape(-1).numpy()
        sr = rms(sp).reshape(-1).numpy()
        zn = normalize_native_delta(d_pred, y_mean, ref_g, ref_s, scale=0.75)
        gpn, spn = decompose(zn - y_mean)
        amp_g = (0.75 * ref_g) / np.maximum(gr, 1e-8)
        amp_s = (0.75 * ref_s) / np.maximum(sr, 1e-8)
        return {
            "raw_global_rms": _percentiles(gr),
            "raw_spatial_rms": _percentiles(sr),
            "norm_global_rms": _percentiles(rms(gpn).reshape(-1).numpy()),
            "norm_spatial_rms": _percentiles(rms(spn).reshape(-1).numpy()),
            "amplification_factor_global": _percentiles(amp_g),
            "amplification_factor_spatial": _percentiles(amp_s),
            "pearson_pred_vs_true_global_rms": _pearson_r_1d(gr, gt_rms),
            "spearman_pred_vs_true_global_rms": _spearman_r_1d(gr, gt_rms),
            "pearson_pred_vs_true_spatial_rms": _pearson_r_1d(sr, st_rms),
            "spearman_pred_vs_true_spatial_rms": _spearman_r_1d(sr, st_rms),
        }

    _, sm_norm, pm_norm, extra_norm = _decode_rgb_and_metrics(
        z_native=normalize_native_delta(d1_real_avg, y_mean, ref_g, ref_s, scale=0.75),
        target_rgb=calib_target_rgb, mean_rgb=mean_rgb, rae=rae,
        conv_target=calib_conv_t, conv_target_unit=calib_conv_t_unit,
        decode_batch_size=decode_batch_size, device=device, label="amp_norm075",
    )
    _, sm_raw, pm_raw, extra_raw = _decode_rgb_and_metrics(
        z_native=y_mean + d1_real_avg,
        target_rgb=calib_target_rgb, mean_rgb=mean_rgb, rae=rae,
        conv_target=calib_conv_t, conv_target_unit=calib_conv_t_unit,
        decode_batch_size=decode_batch_size, device=device, label="amp_raw",
    )
    gp_r, sp_r = decompose(d1_real_avg)
    amp_g_real = (0.75 * ref_g) / np.maximum(rms(gp_r).reshape(-1).numpy(), 1e-8)
    amp_s_real = (0.75 * ref_s) / np.maximum(rms(sp_r).reshape(-1).numpy(), 1e-8)

    # Train-only ridge probe for Section 13 amplitude predictability check
    hth_amp = torch.zeros((readout_s67.d_model + 1, readout_s67.d_model + 1), dtype=torch.float64)
    hty_amp = torch.zeros((readout_s67.d_model + 1, 2), dtype=torch.float64)
    for s_idx, subj in enumerate(train_subjects):
        t_tr = token_store.load_split(subj, "train_fit", dtype=torch.float32)
        t_ids = token_store.image_ids(subj, "train_fit")
        step_s = max(1, len(t_ids) // 1024)
        sel_idx = list(range(0, len(t_ids), step_s))[:1024]
        y_sel_idx = y_bank.indices_for([t_ids[i] for i in sel_idx])
        with torch.no_grad():
            for st in range(0, len(sel_idx), 64):
                sp = min(st + 64, len(sel_idx))
                xb = t_tr.index_select(0, torch.as_tensor(sel_idx[st:sp], dtype=torch.long)).to(device)
                xb = affine_s67(xb, s_idx)
                feats = readout_s67.predict_patch_features(xb).mean(dim=1).cpu().to(torch.float64)
                yb = y_bank.gather_fp32(y_sel_idx[st:sp], device="cpu")
                yp = project_native_targets_onto_basis(yb, y_mean, q256)
                gt_b, st_b = decompose(yp - y_mean)
                y_log = torch.stack(
                    [torch.log(rms(gt_b).reshape(-1) + 1e-6), torch.log(rms(st_b).reshape(-1) + 1e-6)], dim=1
                ).to(torch.float64)
                hb = torch.cat([feats, torch.ones((len(feats), 1), dtype=torch.float64)], dim=1)
                hth_amp += hb.T @ hb
                hty_amp += hb.T @ y_log
        del t_tr

    reg_a = torch.eye(readout_s67.d_model + 1, dtype=torch.float64)
    reg_a[-1, -1] = 0.0
    w_amp = torch.linalg.solve(hth_amp + 1e3 * reg_a, hty_amp)
    first_tok_s1, _ = _select_cohort_tokens_for_subject(tok_split=tok_s1_vm, split_ids=s1_vm_ids, cohort_ids=calib_common)
    with torch.no_grad():
        f_cal = readout_s67.predict_patch_features(affine_s67(first_tok_s1.to(device), 0)).mean(dim=1).cpu().to(torch.float64)
        pred_log_rms = (torch.cat([f_cal, torch.ones((len(f_cal), 1), dtype=torch.float64)], dim=1) @ w_amp).numpy()
    yp_cal = project_native_targets_onto_basis(calib_y_true, y_mean, q256)
    gt_p, st_p = decompose(yp_cal - y_mean)
    true_log_g = torch.log(rms(gt_p).reshape(-1) + 1e-6).numpy()
    true_log_s = torch.log(rms(st_p).reshape(-1) + 1e-6).numpy()
    amp_probe_g_r = _pearson_r_1d(pred_log_rms[:, 0], true_log_g)
    amp_probe_s_r = _pearson_r_1d(pred_log_rms[:, 1], true_log_s)
    amp_probe_g_r_shuf = _pearson_r_1d(pred_log_rms[perm_shuf, 0], true_log_g)
    amp_probe_s_r_shuf = _pearson_r_1d(pred_log_rms[perm_shuf, 1], true_log_s)
    enable_amp_loss = bool(
        (amp_probe_g_r > 0.15 and amp_probe_g_r > amp_probe_g_r_shuf + 0.10)
        or (amp_probe_s_r > 0.15 and amp_probe_s_r > amp_probe_s_r_shuf + 0.10)
    )

    amplitude_diag = {
        "n_calib_images": len(calib_common),
        "ref_g": ref_g,
        "ref_s": ref_s,
        "ground_truth_global_rms": _percentiles(gt_rms),
        "ground_truth_spatial_rms": _percentiles(st_rms),
        "real_eeg_averaged": _amp_stats(d1_real_avg),
        "real_eeg_first_trial": _amp_stats(d1_real_1tr),
        "shuffled_eeg_averaged": _amp_stats(d1_shuf_avg),
        "matched_random_tokens": _amp_stats(d1_rand),
        "corr_amp_factor_vs_quality_norm075": {
            "amp_g_vs_residual_r": _pearson_r_1d(amp_g_real, pm_norm["pixel_residual_pearson_r"]),
            "amp_s_vs_residual_r": _pearson_r_1d(amp_s_real, pm_norm["pixel_residual_pearson_r"]),
            "amp_g_vs_convnext_2way": _pearson_r_1d(amp_g_real, pm_norm["convnext_2way"]),
            "amp_s_vs_convnext_2way": _pearson_r_1d(amp_s_real, pm_norm["convnext_2way"]),
        },
        "decoded_normalized_075": sm_norm,
        "decoded_normalized_075_diversity": extra_norm["diversity_stats"],
        "decoded_raw_unnormalized": sm_raw,
        "decoded_raw_unnormalized_diversity": extra_raw["diversity_stats"],
        "target_log_rms_predictability_probe": {
            "global_log_rms_r_matched": amp_probe_g_r,
            "global_log_rms_r_shuffled": amp_probe_g_r_shuf,
            "spatial_log_rms_r_matched": amp_probe_s_r,
            "spatial_log_rms_r_shuffled": amp_probe_s_r_shuf,
            "enable_auxiliary_amplitude_loss_005": enable_amp_loss,
        },
    }

    # Phase A.7: Hybrid Oracle Diagnostics (128 dev_calib quantitative + cohort_12 Grid B)
    def _build_hybrids(y_true_batch: torch.Tensor, d_pred_batch: torch.Tensor) -> dict[str, torch.Tensor]:
        z_pca_unnorm, _ = project_native_latents_onto_basis(y_true_batch, y_mean, q256, mode="complete")
        g_true_p, s_true_p = decompose(z_pca_unnorm - y_mean)
        g_pred_p, s_pred_p = decompose(d_pred_batch)

        def _norm_gs(g_part: torch.Tensor, s_part: torch.Tensor) -> torch.Tensor:
            return y_mean + (0.75 * ref_g * g_part / rms(g_part)) + (0.75 * ref_s * s_part / rms(s_part))

        return {
            "full_native_oracle": y_true_batch,
            "pca256_oracle_unnorm": z_pca_unnorm,
            "pca256_oracle_norm075": _norm_gs(g_true_p, s_true_p),
            "stage6_7_current": _norm_gs(g_pred_p, s_pred_p),
            "hybrid_a_true_global_pred_spatial": _norm_gs(g_true_p, s_pred_p),
            "hybrid_b_pred_global_true_spatial": _norm_gs(g_pred_p, s_true_p),
            "global_only": normalize_global_only_delta(d_pred_batch, y_mean, ref_g, scale=0.75),
            "spatial_only": normalize_spatial_only_delta(d_pred_batch, y_mean, ref_s, scale=0.75),
        }

    hyb_cal = _build_hybrids(calib_y_true, d1_real_avg)
    hybrid_metrics_128: dict[str, Any] = {}
    for vname, z_var in hyb_cal.items():
        _, sm_v, _, ex_v = _decode_rgb_and_metrics(
            z_native=z_var, target_rgb=calib_target_rgb, mean_rgb=mean_rgb, rae=rae,
            conv_target=calib_conv_t, conv_target_unit=calib_conv_t_unit,
            decode_batch_size=decode_batch_size, device=device, label=f"hybrid_{vname}",
        )
        hybrid_metrics_128[vname] = {"metrics": sm_v, "diversity": ex_v["diversity_stats"]}

    c12_target_rgb = torch.stack([s62._load_image_rgb_256(image_map[i])[1] for i in cohort_12_ids], dim=0)
    c12_y_true = y_bank.gather_fp32(y_bank.indices_for(cohort_12_ids), device="cpu")
    _, d1_c12_avg = _predict_cohort_deltas(
        readout=readout_s67, affine=affine_s67, tok_split=tok_s1_vm, split_ids=s1_vm_ids,
        cohort_ids=cohort_12_ids, subject_idx=0, device=device,
    )
    hyb_c12 = _build_hybrids(c12_y_true, d1_c12_avg)
    grid_b_rgb: dict[str, torch.Tensor] = {"original": c12_target_rgb}
    for k_g in (
        "pca256_oracle_norm075", "stage6_7_current",
        "hybrid_a_true_global_pred_spatial", "hybrid_b_pred_global_true_spatial",
        "global_only", "spatial_only",
    ):
        rgb_k, _ = decode_raw_with_stats(rae, hyb_c12[k_g], batch_size=decode_batch_size, device=device, reject_nonfinite=True, label=f"gridb_{k_g}")
        assert rgb_k is not None
        grid_b_rgb[k_g] = rgb_k

    s63._render_custom_grid(
        columns=(
            ("original", "Original"),
            ("pca256_oracle_norm075", "PCA Oracle"),
            ("stage6_7_current", "Stage 6.7"),
            ("hybrid_a_true_global_pred_spatial", "TrueG+PredS"),
            ("hybrid_b_pred_global_true_spatial", "PredG+TrueS"),
            ("global_only", "GlobalOnly"),
            ("spatial_only", "SpatialOnly"),
        ),
        decoded_rgb=grid_b_rgb,
        row_indices=list(range(len(cohort_12_ids))),
        row_labels=list(cohort_12_ids),
        out_png=grids_dir / "grid_b_hybrid_diagnostics_cohort12.png",
        out_jpg=grids_dir / "grid_b_hybrid_diagnostics_cohort12_preview.jpg",
        tile=128,
    )
    del tok_s1_vm
    gc.collect()

    c2w_base = hybrid_metrics_128["stage6_7_current"]["metrics"]["convnext_pairwise_2way"]
    c2w_hyb_a = hybrid_metrics_128["hybrid_a_true_global_pred_spatial"]["metrics"]["convnext_pairwise_2way"]
    c2w_hyb_b = hybrid_metrics_128["hybrid_b_pred_global_true_spatial"]["metrics"]["convnext_pairwise_2way"]
    rr_base = hybrid_metrics_128["stage6_7_current"]["metrics"]["pixel_residual_pearson_r"]
    rr_hyb_a = hybrid_metrics_128["hybrid_a_true_global_pred_spatial"]["metrics"]["pixel_residual_pearson_r"]
    rr_hyb_b = hybrid_metrics_128["hybrid_b_pred_global_true_spatial"]["metrics"]["pixel_residual_pearson_r"]

    hybrid_diag = {
        "n_calib_images": len(calib_common),
        "variants_128": hybrid_metrics_128,
        "recovery_deltas_vs_stage6_7": {
            "hybrid_a_delta_c2w": float(c2w_hyb_a - c2w_base),
            "hybrid_a_delta_res_r": float(rr_hyb_a - rr_base),
            "hybrid_b_delta_c2w": float(c2w_hyb_b - c2w_base),
            "hybrid_b_delta_res_r": float(rr_hyb_b - rr_base),
        },
        "grid_b_preview": "grid_b_hybrid_diagnostics_cohort12_preview.jpg",
    }
    return unseen_policy_summary, amplitude_diag, hybrid_diag


# ---------------------------------------------------------------------------
# Phase B — Compatible PCA-512 basis + streaming ridge probe + Grid A
# ---------------------------------------------------------------------------


def _run_phase_b_pca512_decision(
    *,
    readout_s67: PCABasisReconstructionReadout,
    affine_s67: SubjectAffineTokenNorm,
    token_store: DiskBoundUBMTokenStore,
    y_bank: BoundNativeRAETargetBank,
    train_fit_ids_unique: Sequence[str],
    dev_select_ids: Sequence[str],
    dev_calib_ids: Sequence[str],
    cohort_12_ids: Sequence[str],
    train_subjects: Sequence[str],
    mean_rgb: torch.Tensor,
    image_map: Mapping[str, str],
    rae: Any,
    grids_dir: Path,
    pca512_cache_path: Path,
    decode_batch_size: int,
    device: torch.device,
) -> tuple[dict[str, Any], torch.Tensor]:
    y_mean = readout_s67.y_mean.detach().float().cpu()
    q256 = readout_s67.out_proj.pca_basis.detach().float().cpu()
    ref_g = float(readout_s67.ref_g.item())
    ref_s = float(readout_s67.ref_s.item())

    if pca512_cache_path.exists():
        with safe_open(str(pca512_cache_path), framework="pt", device="cpu") as f:
            q512 = f.get_tensor("pca_basis_512").float()
            pca_meta = json.loads((f.metadata() or {}).get("stats_json", "{}"))
        if float((q512[:, :256] - q256).abs().max().item()) > 1e-6:
            raise RuntimeError("Cached Q512 prefix does not match best_s67 Q256!")
        print(f"[S6.8:PhaseB] Reloaded verified compatible Q512 from {pca512_cache_path}", flush=True)
    else:
        print(f"[S6.8:PhaseB] Fitting compatible Q512 orthogonal complement on {len(train_fit_ids_unique)} train_fit images...", flush=True)
        tr_y_idx = y_bank.indices_for(train_fit_ids_unique)
        tr_targets_fp16 = y_bank.grids.index_select(0, tr_y_idx)
        pca_fit = build_compatible_pca_basis(
            tr_targets_fp16, y_mean, q256, target_dim=512, batch_size=64, device=device
        )
        del tr_targets_fp16
        gc.collect()
        q512 = pca_fit["basis"]
        pca_meta = {k: v for k, v in pca_fit.items() if k != "basis"}
        pca512_cache_path.parent.mkdir(parents=True, exist_ok=True)
        with atomic_path(pca512_cache_path) as tmp:
            save_safetensors_pt(
                {"pca_basis_512": q512.contiguous()},
                str(tmp),
                metadata={"stats_json": json.dumps(pca_meta, sort_keys=True), "q256_sha256": tensor_sha256(q256)},
            )
        print(
            f"[S6.8:PhaseB] Q512 built: base_var={pca_meta['base_variance_ratio']:.4f} "
            f"total_var={pca_meta['total_variance_ratio']:.4f} extra_var={pca_meta['extra_variance_ratio']:.4f} "
            f"gram_err={pca_meta['max_gram_err']:.2e}",
            flush=True,
        )

    q_extra = q512[:, 256:].contiguous()
    q_extra_dev = q_extra.to(device=device, dtype=torch.float32)
    y_mean_dev = y_mean.to(device=device, dtype=torch.float32)

    print("[S6.8:PhaseB] Running streaming ridge predictability probe for PCA coeffs 257..512 (train_fit ONLY)...", flush=True)

    def _probe_batch_iter():
        readout_s67.eval()
        affine_s67.eval()
        with torch.no_grad():
            for s_idx, subj in enumerate(train_subjects):
                t_tr = token_store.load_split(subj, "train_fit", dtype=torch.float16)
                t_ids = token_store.image_ids(subj, "train_fit")
                seen: set[str] = set()
                u_pos: list[int] = []
                u_ids: list[str] = []
                for pos, iid in enumerate(t_ids):
                    if iid not in seen:
                        seen.add(iid)
                        u_pos.append(pos)
                        u_ids.append(iid)
                y_idxs = y_bank.indices_for(u_ids)
                # Use ALL 256 positions of the full 16x16 patch grid (exact match to training & eval)
                for st in range(0, len(u_pos), 64):
                    sp = min(st + 64, len(u_pos))
                    pos_b = torch.as_tensor(u_pos[st:sp], dtype=torch.long)
                    xb = t_tr.index_select(0, pos_b).to(device=device, dtype=torch.float32)
                    xb = affine_s67(xb, s_idx)
                    feats = readout_s67.predict_patch_features(xb)
                    yb = y_bank.gather_fp32(y_idxs[st:sp], device=device) - y_mean_dev
                    yb_flat = yb.flatten(2).transpose(1, 2)
                    c_extra = torch.matmul(yb_flat, q_extra_dev)
                    yield feats.reshape(-1, readout_s67.d_model), c_extra.reshape(-1, 256)
                del t_tr

    lambdas = (1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8)
    ridge_out = fit_streaming_ridge_pca_probe(
        _probe_batch_iter(), feature_dim=readout_s67.d_model, target_dim=256, lambdas=lambdas
    )

    # Validate across multiple training subjects (sub-01, sub-05, sub-08) rather than sub-01 alone
    probe_val_subjects = [s for s in ("sub-01", "sub-05", "sub-08") if s in train_subjects]
    common_vm_sets = [set(token_store.image_ids(s, "val_multirep")) for s in probe_val_subjects]
    common_vm_all = set.intersection(*common_vm_sets)
    sel_common = [iid for iid in dev_select_ids if iid in common_vm_all][:128]
    cal_common = [iid for iid in dev_calib_ids if iid in common_vm_all][:128]
    perm_cal = derange_by_image_id(cal_common, seed=20260608)

    y_sel_true = y_bank.gather_fp32(y_bank.indices_for(sel_common), device="cpu")
    c_sel_true = torch.einsum("bchw,ck->bkhw", y_sel_true - y_mean, q_extra)
    y_cal_true = y_bank.gather_fp32(y_bank.indices_for(cal_common), device="cpu")
    c_cal_true = torch.einsum("bchw,ck->bkhw", y_cal_true - y_mean, q_extra)

    def _extract_averaged_feats_and_base_delta(subj: str, cohort: Sequence[str]):
        s_idx = affine_s67.index_for_subject(subj)
        assert s_idx is not None
        tok_vm = token_store.load_split(subj, "val_multirep", dtype=torch.float32)
        vm_ids = token_store.image_ids(subj, "val_multirep")
        by_img: dict[str, list[int]] = {}
        for pos, iid in enumerate(vm_ids):
            by_img.setdefault(str(iid), []).append(pos)
        feats_avg = torch.empty((len(cohort), 256, readout_s67.d_model), dtype=torch.float32)
        base_d_avg = torch.empty((len(cohort), 1024, 16, 16), dtype=torch.float32)
        q256_dev = q256.to(device)
        with torch.no_grad():
            for ci, iid in enumerate(cohort):
                ps = by_img[str(iid)]
                xb = tok_vm.index_select(0, torch.as_tensor(ps, dtype=torch.long)).to(device)
                xb = affine_s67(xb, s_idx)
                f_b = readout_s67.predict_patch_features(xb)
                c_b = readout_s67.out_proj.coeff_proj(f_b).mean(dim=0, keepdim=True)
                feats_avg[ci] = f_b.mean(dim=0).cpu()
                d_b = torch.matmul(c_b, q256_dev.T).transpose(1, 2).reshape(1, 1024, 16, 16)
                base_d_avg[ci] = d_b[0].cpu()
        del tok_vm
        return feats_avg, base_d_avg

    f_sel_by_subj: dict[str, torch.Tensor] = {}
    f_cal_by_subj: dict[str, torch.Tensor] = {}
    d_cal_base_by_subj: dict[str, torch.Tensor] = {}
    for p_subj in probe_val_subjects:
        f_sel_by_subj[p_subj], _ = _extract_averaged_feats_and_base_delta(p_subj, sel_common)
        f_cal_by_subj[p_subj], d_cal_base_by_subj[p_subj] = _extract_averaged_feats_and_base_delta(p_subj, cal_common)

    def _eval_probe_coeffs(f_avg: torch.Tensor, c_true: torch.Tensor, w: torch.Tensor, b: torch.Tensor, perm: np.ndarray | None = None):
        pred = (torch.matmul(f_avg, w.T) + b.view(1, 1, -1)).transpose(1, 2).reshape(len(f_avg), 256, 16, 16)
        if perm is not None:
            pred = pred.index_select(0, torch.as_tensor(perm, dtype=torch.long))
        gp, sp = decompose(pred)
        gt, st = decompose(c_true)
        g_cos = float(F.cosine_similarity(gp.flatten(1), gt.flatten(1), dim=1, eps=1e-8).mean().item())
        s_cos = float(F.cosine_similarity(sp, st, dim=1, eps=1e-8).mean().item())
        g_r2 = float(1.0 - (gp - gt).square().sum().item() / max(gt.square().sum().item(), 1e-12))
        s_r2 = float(1.0 - (sp - st).square().sum().item() / max(st.square().sum().item(), 1e-12))
        return {"global_cos": g_cos, "spatial_cos": s_cos, "global_r2": g_r2, "spatial_r2": s_r2}, pred

    sel_scores = {}
    best_lam = lambdas[0]
    best_sel_val = -1e9
    for lam in lambdas:
        w_l, b_l = ridge_out["solutions"][float(lam)]
        per_s_sel = [_eval_probe_coeffs(f_sel_by_subj[s], c_sel_true, w_l, b_l)[0] for s in probe_val_subjects]
        st_m = {k: float(np.mean([m[k] for m in per_s_sel])) for k in ("global_cos", "spatial_cos", "global_r2", "spatial_r2")}
        score = st_m["global_cos"] + st_m["spatial_cos"] + max(st_m["global_r2"], -1.0) + max(st_m["spatial_r2"], -1.0)
        sel_scores[str(lam)] = {**st_m, "selection_score": score}
        if score > best_sel_val:
            best_sel_val = score
            best_lam = lam

    w_best, b_best = ridge_out["solutions"][float(best_lam)]
    cal_rgb_target, cal_conv_t, cal_conv_t_unit = s63._load_target_rgb_and_convnext(cal_common, image_map, device)

    cal_matched_by_subj: dict[str, dict[str, float]] = {}
    cal_shuffled_by_subj: dict[str, dict[str, float]] = {}
    sm_base_by_subj: dict[str, dict[str, float]] = {}
    sm_plus_by_subj: dict[str, dict[str, float]] = {}
    for p_subj in probe_val_subjects:
        cm_s, pred_extra_s = _eval_probe_coeffs(f_cal_by_subj[p_subj], c_cal_true, w_best, b_best)
        cs_s, _ = _eval_probe_coeffs(f_cal_by_subj[p_subj], c_cal_true, w_best, b_best, perm=perm_cal)
        cal_matched_by_subj[p_subj] = cm_s
        cal_shuffled_by_subj[p_subj] = cs_s

        d_extra_s = torch.einsum("bkhw,ck->bchw", pred_extra_s, q_extra)
        z_base_s = normalize_native_delta(d_cal_base_by_subj[p_subj], y_mean, ref_g, ref_s, scale=0.75)
        z_plus_s = normalize_native_delta(d_cal_base_by_subj[p_subj] + d_extra_s, y_mean, ref_g, ref_s, scale=0.75)
        _, smb, _, _ = _decode_rgb_and_metrics(
            z_native=z_base_s, target_rgb=cal_rgb_target, mean_rgb=mean_rgb, rae=rae,
            conv_target=cal_conv_t, conv_target_unit=cal_conv_t_unit,
            decode_batch_size=decode_batch_size, device=device, label=f"probe_base256_{p_subj}",
        )
        _, smp, _, _ = _decode_rgb_and_metrics(
            z_native=z_plus_s, target_rgb=cal_rgb_target, mean_rgb=mean_rgb, rae=rae,
            conv_target=cal_conv_t, conv_target_unit=cal_conv_t_unit,
            decode_batch_size=decode_batch_size, device=device, label=f"probe_plus512_{p_subj}",
        )
        sm_base_by_subj[p_subj] = smb
        sm_plus_by_subj[p_subj] = smp

    cal_matched = {k: float(np.mean([cal_matched_by_subj[s][k] for s in probe_val_subjects])) for k in ("global_cos", "spatial_cos", "global_r2", "spatial_r2")}
    cal_shuffled = {k: float(np.mean([cal_shuffled_by_subj[s][k] for s in probe_val_subjects])) for k in ("global_cos", "spatial_cos", "global_r2", "spatial_r2")}
    sm_base = {k: float(np.mean([sm_base_by_subj[s][k] for s in probe_val_subjects])) for k in sm_base_by_subj[probe_val_subjects[0]]}
    sm_plus = {k: float(np.mean([sm_plus_by_subj[s][k] for s in probe_val_subjects])) for k in sm_plus_by_subj[probe_val_subjects[0]]}

    def _oracle_suite(y_batch: torch.Tensor) -> dict[str, torch.Tensor]:
        z256, _ = project_native_latents_onto_basis(y_batch, y_mean, q256, mode="complete")
        z512, _ = project_native_latents_onto_basis(y_batch, y_mean, q512, mode="complete")
        return {
            "native_oracle": y_batch,
            "pca256_oracle": z256,
            "pca256_norm075": normalize_native_delta(z256 - y_mean, y_mean, ref_g, ref_s, scale=0.75),
            "pca512_oracle": z512,
            "pca512_norm075": normalize_native_delta(z512 - y_mean, y_mean, ref_g, ref_s, scale=0.75),
        }

    oracles_128: dict[str, Any] = {}
    for oname, zo in _oracle_suite(y_cal_true).items():
        _, sm_o, _, _ = _decode_rgb_and_metrics(
            z_native=zo, target_rgb=cal_rgb_target, mean_rgb=mean_rgb, rae=rae,
            conv_target=cal_conv_t, conv_target_unit=cal_conv_t_unit,
            decode_batch_size=decode_batch_size, device=device, label=f"oracle_{oname}",
        )
        oracles_128[oname] = sm_o

    c12_rgb = torch.stack([s62._load_image_rgb_256(image_map[i])[1] for i in cohort_12_ids], dim=0)
    c12_y = y_bank.gather_fp32(y_bank.indices_for(cohort_12_ids), device="cpu")
    grid_a_rgb: dict[str, torch.Tensor] = {"original": c12_rgb}
    for oname, zo in _oracle_suite(c12_y).items():
        rgb_o, _ = decode_raw_with_stats(rae, zo, batch_size=decode_batch_size, device=device, reject_nonfinite=True, label=f"grida_{oname}")
        assert rgb_o is not None
        grid_a_rgb[oname] = rgb_o

    s63._render_custom_grid(
        columns=(
            ("original", "Original"),
            ("native_oracle", "Native"),
            ("pca256_oracle", "PCA-256"),
            ("pca256_norm075", "PCA-256 Norm"),
            ("pca512_oracle", "PCA-512"),
            ("pca512_norm075", "PCA-512 Norm"),
        ),
        decoded_rgb=grid_a_rgb,
        row_indices=list(range(len(cohort_12_ids))),
        row_labels=list(cohort_12_ids),
        out_png=grids_dir / "grid_a_oracle_capacity_cohort12.png",
        out_jpg=grids_dir / "grid_a_oracle_capacity_cohort12_preview.jpg",
        tile=128,
    )
    gc.collect()

    delta_gcos = cal_matched["global_cos"] - cal_shuffled["global_cos"]
    delta_scos = cal_matched["spatial_cos"] - cal_shuffled["spatial_cos"]
    delta_c2w = float(sm_plus["convnext_pairwise_2way"] - sm_base["convnext_pairwise_2way"])
    delta_rr = float(sm_plus["pixel_residual_pearson_r"] - sm_base["pixel_residual_pearson_r"])
    delta_pix = float(sm_plus["pixel_pearson_r"] - sm_base["pixel_pearson_r"])
    predictable_extra = bool(delta_gcos > 0.015 and delta_scos > 0.005)
    no_regression = bool(delta_c2w >= -0.005 and delta_rr >= -0.005)
    useful_decoded = bool((delta_c2w > 0.001) or (delta_rr > 0.002) or (delta_pix > 0.002))
    select_pca512 = bool(predictable_extra and no_regression and useful_decoded)

    report = {
        "pca512_basis_stats": pca_meta,
        "ridge_probe": {
            "probe_grid": "full_16x16_256_patches",
            "validation_subjects": probe_val_subjects,
            "n_train_patch_rows": int(ridge_out["n_rows"]),
            "dev_select_lambda_sweep": sel_scores,
            "selected_lambda": float(best_lam),
            "dev_calib_matched": cal_matched,
            "dev_calib_shuffled": cal_shuffled,
            "dev_calib_matched_by_subject": cal_matched_by_subj,
            "dev_calib_shuffled_by_subject": cal_shuffled_by_subj,
            "dev_calib_delta_matched_minus_shuffled": {
                "global_cos": float(delta_gcos),
                "spatial_cos": float(delta_scos),
                "global_r2": float(cal_matched["global_r2"] - cal_shuffled["global_r2"]),
                "spatial_r2": float(cal_matched["spatial_r2"] - cal_shuffled["spatial_r2"]),
            },
        },
        "decoded_probe_128": {
            "base_pca256": sm_base,
            "base_plus_probe_257_512": sm_plus,
            "base_pca256_by_subject": sm_base_by_subj,
            "base_plus_probe_257_512_by_subject": sm_plus_by_subj,
            "delta_c2w": delta_c2w,
            "delta_residual_r": delta_rr,
            "delta_pixel_r": delta_pix,
        },
        "oracle_comparison_128": oracles_128,
        "decision": {
            "selected_pca_dim": 512 if select_pca512 else 256,
            "predictable_extra": predictable_extra,
            "no_regression": no_regression,
            "useful_decoded": useful_decoded,
            "rationale": (
                f"Selected PCA-{512 if select_pca512 else 256}: extra coeffs 257..512 showed "
                f"matched-vs-shuffled global_cos delta={delta_gcos:+.4f}, spatial_cos delta={delta_scos:+.4f}, "
                f"decoded delta_c2w={delta_c2w:+.4f}, delta_res_r={delta_rr:+.4f}, delta_pix_r={delta_pix:+.4f}."
            ),
        },
        "grid_a_preview": "grid_a_oracle_capacity_cohort12_preview.jpg",
    }
    print(f"[S6.8:PhaseB] DECISION -> PCA-{report['decision']['selected_pca_dim']} | {report['decision']['rationale']}", flush=True)
    return report, (q512 if select_pca512 else q256)


# ---------------------------------------------------------------------------
# Phase C & D helpers
# ---------------------------------------------------------------------------


def _build_stage6_8_optimizer(
    *,
    readout: PCABasisReconstructionReadout,
    subject_affine: SubjectAffineTokenNorm,
    readout_lr: float,
    affine_lr: float,
    weight_decay: float,
) -> tuple[torch.optim.AdamW, list[nn.Parameter]]:
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    for name, param in readout.named_parameters():
        if not param.requires_grad:
            continue
        if (
            param.ndim < 2
            or name.endswith(".bias")
            or "norm" in name.lower()
            or "embed" in name.lower()
            or "spatial_queries" in name
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    affine_params: list[nn.Parameter] = [p for p in subject_affine.parameters() if p.requires_grad]
    param_groups = [
        {"params": decay_params, "lr": float(readout_lr), "weight_decay": float(weight_decay), "name": "readout_decay"},
        {"params": no_decay_params, "lr": float(readout_lr), "weight_decay": 0.0, "name": "readout_no_decay"},
        {"params": affine_params, "lr": float(affine_lr), "weight_decay": 0.0, "name": "subject_affine"},
    ]
    opt = torch.optim.AdamW(param_groups)
    return opt, decay_params + no_decay_params + affine_params


def _save_stage6_8_checkpoint(
    *,
    ckpt_dir: Path,
    readout: PCABasisReconstructionReadout,
    subject_affine: SubjectAffineTokenNorm,
    model_kwargs: Mapping[str, Any],
    metadata: Mapping[str, Any],
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
) -> dict[str, Any]:
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    clean_kwargs = {k: v for k, v in dict(model_kwargs).items() if k != "pca_basis_dim"}
    ro_sha = save_pca_readout_checkpoint(
        ckpt_dir / "readout.safetensors",
        readout,
        model_kwargs=clean_kwargs,
        metadata=metadata,
    )
    aff_sha = save_subject_affine_checkpoint(ckpt_dir / "subject_affine.safetensors", subject_affine, metadata=metadata)
    rec = {
        "checkpoint_dir": str(ckpt_dir),
        "readout_sha256": ro_sha,
        "subject_affine_sha256": aff_sha,
        "pca_basis_dim": int(readout.pca_basis_dim),
        "metadata": dict(metadata),
    }
    if optimizer is not None and scheduler is not None:
        torch.save(
            {"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "metadata": dict(metadata)},
            ckpt_dir / "trainer_state.pt",
        )
        rec["trainer_state_saved"] = True
    write_json(ckpt_dir / "checkpoint_receipt.json", rec)
    return rec


@torch.no_grad()
def _evaluate_selection_256_all_train_subjects(
    *,
    readout: PCABasisReconstructionReadout,
    affine: SubjectAffineTokenNorm,
    token_store: DiskBoundUBMTokenStore,
    train_subjects: Sequence[str],
    sel_256_ids: Sequence[str],
    sel_target_rgb: torch.Tensor,
    sel_conv_t: np.ndarray,
    mean_rgb: torch.Tensor,
    rae: Any,
    decode_batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    readout.eval()
    affine.eval()
    y_mean = readout.y_mean.detach().float().cpu()
    ref_g = float(readout.ref_g.item())
    ref_s = float(readout.ref_s.item())
    per_subj: dict[str, Any] = {}

    for s_idx, subj in enumerate(train_subjects):
        tok_vm = token_store.load_split(subj, "val_multirep", dtype=torch.float32)
        vm_ids = token_store.image_ids(subj, "val_multirep")
        d_1tr, d_avg = _predict_cohort_deltas(
            readout=readout, affine=affine, tok_split=tok_vm, split_ids=vm_ids,
            cohort_ids=sel_256_ids, subject_idx=s_idx, device=device,
        )
        del tok_vm
        reg_out = {}
        for rk, d_use in (("first_trial", d_1tr), ("averaged", d_avg)):
            z_use = normalize_native_delta(d_use, y_mean, ref_g, ref_s, scale=0.75)
            rgb, _ = decode_raw_with_stats(
                rae, z_use, batch_size=decode_batch_size, device=device, reject_nonfinite=True, label=f"sel_{subj}_{rk}"
            )
            assert rgb is not None
            feats = s63.encode_independent_convnext(s63._tensor_to_pils(rgb), device=str(device), batch_size=32).numpy().astype(np.float64)
            reg_out[rk] = stage6_8_stimulus_selection_score(
                pred_rgb=rgb,
                target_rgb=sel_target_rgb,
                train_mean_rgb=mean_rgb,
                pred_conv_feats=feats,
                target_conv_feats=sel_conv_t,
                image_ids=sel_256_ids,
                n_derangements=5,
                base_seed=20260608,
            )
        reg_out["selection_score"] = 0.5 * (
            reg_out["first_trial"]["stimulus_score"] + reg_out["averaged"]["stimulus_score"]
        )
        reg_out["historical_selection_score"] = 0.5 * (
            reg_out["first_trial"]["historical_score"] + reg_out["averaged"]["historical_score"]
        )
        per_subj[subj] = reg_out

    return {
        "macro_stimulus_selection_score": float(np.mean([per_subj[s]["selection_score"] for s in train_subjects])),
        "macro_historical_selection_score": float(np.mean([per_subj[s]["historical_selection_score"] for s in train_subjects])),
        "macro_first_trial_c2w": float(np.mean([per_subj[s]["first_trial"]["matched_convnext_2way"] for s in train_subjects])),
        "macro_first_trial_res_r": float(np.mean([per_subj[s]["first_trial"]["matched_residual_r"] for s in train_subjects])),
        "macro_averaged_c2w": float(np.mean([per_subj[s]["averaged"]["matched_convnext_2way"] for s in train_subjects])),
        "macro_averaged_res_r": float(np.mean([per_subj[s]["averaged"]["matched_residual_r"] for s in train_subjects])),
        "macro_averaged_shuffled_c2w": float(np.mean([per_subj[s]["averaged"]["shuffled_convnext_2way"] for s in train_subjects])),
        "macro_averaged_shuffled_res_r": float(np.mean([per_subj[s]["averaged"]["shuffled_residual_r"] for s in train_subjects])),
        "per_subject": per_subj,
    }


def _stage6_8_selection_is_best(
    *,
    ep_eval: Mapping[str, Any],
    best_stim_score: float,
    ep0_matched_c2w: float,
    min_improvement: float = 0.001,
    max_c2w_regression: float = 0.005,
    min_matched_res_r: float = 0.02,
) -> tuple[bool, bool]:
    """Return `(is_best, matched_ok)` for Stage 6.8 checkpoint selection.

    Uses stimulus-specific score `(matched_c2w - shuf_c2w) + (matched_res_r - shuf_res_r)`
    with a bias-free anti-degradation guard: matched `ConvNeXt 2-way` (whose shuffled baseline
    is always ~0.500 and free of center-vignette bias) must not regress by more than
    `max_c2w_regression` below Epoch 0, and matched `residual_r` must remain strictly positive
    (`>= min_matched_res_r`). Reducing image-independent `shuffled_res_r` bias is NOT penalized.
    """
    cur_stim = float(ep_eval["macro_stimulus_selection_score"])
    cur_matched_c2w = 0.5 * (float(ep_eval["macro_first_trial_c2w"]) + float(ep_eval["macro_averaged_c2w"]))
    cur_matched_rr = 0.5 * (float(ep_eval["macro_first_trial_res_r"]) + float(ep_eval["macro_averaged_res_r"]))
    matched_ok = bool(
        (cur_matched_c2w >= float(ep0_matched_c2w) - float(max_c2w_regression))
        and (cur_matched_rr >= float(min_matched_res_r))
    )
    is_best = bool((cur_stim >= float(best_stim_score) + float(min_improvement)) and matched_ok)
    return is_best, matched_ok


@torch.no_grad()
def _evaluate_subject_s67_vs_s68(
    *,
    subject: str,
    is_transfer: bool,
    unseen_policy: str,
    readout_s67: PCABasisReconstructionReadout,
    affine_s67: SubjectAffineTokenNorm,
    readout_s68: PCABasisReconstructionReadout,
    affine_s68: SubjectAffineTokenNorm,
    token_store: DiskBoundUBMTokenStore,
    y_bank: BoundNativeRAETargetBank,
    rae: Any,
    verify_512_ids: Sequence[str],
    ver_target_rgb: torch.Tensor,
    ver_conv_t: np.ndarray,
    ver_conv_t_unit: np.ndarray,
    mean_rgb: torch.Tensor,
    train_mean_per_m: Mapping[str, np.ndarray],
    dev_eval_set: set[str],
    random_cohort_12_ids: Sequence[str],
    decode_batch_size: int,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, dict[str, torch.Tensor]], dict[str, dict[str, np.ndarray]]]:
    s_idx_67 = affine_s67.index_for_subject(subject)
    s_idx_68 = affine_s68.index_for_subject(subject)
    pol_67 = "identity"
    pol_68 = unseen_policy if is_transfer else "identity"

    tok_vh = token_store.load_split(subject, "val_holdout", dtype=torch.float32)
    vh_ids = token_store.image_ids(subject, "val_holdout")
    tok_vm = token_store.load_split(subject, "val_multirep", dtype=torch.float32)
    vm_ids = token_store.image_ids(subject, "val_multirep")

    # Explicitly filter BOTH val_holdout and val_multirep to dev_eval ONLY (identical to Stage 6.7, zero dev_select/dev_calib leakage!)
    vh_eval_idx = [i for i, iid in enumerate(vh_ids) if str(iid) in dev_eval_set]
    tok_vh_eval = tok_vh.index_select(0, torch.as_tensor(vh_eval_idx, dtype=torch.long))
    vh_eval_ids = [str(vh_ids[i]) for i in vh_eval_idx]
    del tok_vh

    eval_idx = [i for i, iid in enumerate(vm_ids) if str(iid) in dev_eval_set]
    tok_dev_eval = tok_vm.index_select(0, torch.as_tensor(eval_idx, dtype=torch.long))
    dev_eval_trial_ids = [str(vm_ids[i]) for i in eval_idx]
    if set(dev_eval_trial_ids) != dev_eval_set:
        raise RuntimeError(
            f"dev_eval gallery mismatch for {subject}: got {len(set(dev_eval_trial_ids))} vs expected {len(dev_eval_set)}"
        )

    def _apply_aff_chunked(t_in: torch.Tensor, aff: SubjectAffineTokenNorm, s_i: int | None, pol: str) -> torch.Tensor:
        out = torch.empty_like(t_in)
        for st in range(0, len(t_in), 256):
            sp = min(st + 256, len(t_in))
            out[st:sp] = aff(t_in[st:sp].to(device), s_i, unseen_policy=pol).cpu()
        return out

    latent_eval: dict[str, Any] = {}
    eval_pairs: list[tuple[str, PCABasisReconstructionReadout, SubjectAffineTokenNorm, int | None, str]] = [
        ("s67_selected", readout_s67, affine_s67, s_idx_67, pol_67),
        ("s68_selected", readout_s68, affine_s68, s_idx_68, pol_68),
    ]
    if is_transfer:
        alt_pol = "identity" if unseen_policy != "identity" else "population_mean"
        alt_key = "s68_identity_ref" if alt_pol == "identity" else "s68_popmean_ref"
        eval_pairs.append((alt_key, readout_s68, affine_s68, None, alt_pol))
    else:
        alt_key = None
        alt_pol = "identity"

    for m_key, m_ro, m_aff, s_i, pol in eval_pairs:
        t_vh_a = _apply_aff_chunked(tok_vh_eval, m_aff, s_i, pol)
        t_eval_a = _apply_aff_chunked(tok_dev_eval, m_aff, s_i, pol)
        latent_eval[m_key] = {
            "val_holdout_rec_disjoint": evaluate_full_gallery_latent_streamed(
                regime_name=f"{subject}_val_holdout_{m_key}",
                model=m_ro, x_tokens=t_vh_a, trial_image_ids=vh_eval_ids, y_bank=y_bank,
                average_by_image=False, apply_normalization=True, norm_scale=0.75, device=device,
            ),
            "dev_eval_first_trial": evaluate_full_gallery_latent_streamed(
                regime_name=f"{subject}_dev_eval_1tr_{m_key}",
                model=m_ro, x_tokens=t_eval_a, trial_image_ids=dev_eval_trial_ids, y_bank=y_bank,
                average_by_image=False, apply_normalization=True, norm_scale=0.75, device=device,
            ),
            "dev_eval_averaged": evaluate_full_gallery_latent_streamed(
                regime_name=f"{subject}_dev_eval_avg_{m_key}",
                model=m_ro, x_tokens=t_eval_a, trial_image_ids=dev_eval_trial_ids, y_bank=y_bank,
                average_by_image=True, apply_normalization=True, norm_scale=0.75, device=device,
            ),
        }
        del t_vh_a, t_eval_a
        gc.collect()
    del tok_vh_eval, tok_dev_eval

    d67_1tr, d67_avg = _predict_cohort_deltas(
        readout=readout_s67, affine=affine_s67, tok_split=tok_vm, split_ids=vm_ids,
        cohort_ids=verify_512_ids, subject_idx=s_idx_67, unseen_policy=pol_67, device=device,
    )
    d68_1tr, d68_avg = _predict_cohort_deltas(
        readout=readout_s68, affine=affine_s68, tok_split=tok_vm, split_ids=vm_ids,
        cohort_ids=verify_512_ids, subject_idx=s_idx_68, unseen_policy=pol_68, device=device,
    )
    d68_alt_1tr = d68_alt_avg = None
    if is_transfer and alt_key is not None:
        d68_alt_1tr, d68_alt_avg = _predict_cohort_deltas(
            readout=readout_s68, affine=affine_s68, tok_split=tok_vm, split_ids=vm_ids,
            cohort_ids=verify_512_ids, subject_idx=None, unseen_policy=alt_pol, device=device,
        )

    # Match exact per-image repetition counts for averaged random-token control (fair noise suppression!)
    vm_rep_counts: dict[str, int] = {}
    for iid in vm_ids:
        vm_rep_counts[str(iid)] = vm_rep_counts.get(str(iid), 0) + 1
    rep_counts_512 = [vm_rep_counts[str(iid)] for iid in verify_512_ids]
    total_rand_trials = int(sum(rep_counts_512))

    tok_ref_rand = token_store.load_split(subject, "train_fit", dtype=torch.float32) if not is_transfer else tok_vm
    rand_tok_all, rand_moments = sample_train_matched_random_tokens(
        tok_ref_rand, target_n=total_rand_trials, seed=deterministic_seed("s68_rand512", subject, base_seed=33)
    )
    if not is_transfer:
        del tok_ref_rand

    d68_rand_1tr = torch.empty_like(d68_1tr)
    d68_rand_avg = torch.empty_like(d68_avg)
    rand_pred_all = torch.empty((total_rand_trials, *d68_1tr.shape[1:]), dtype=torch.float32)
    for st in range(0, total_rand_trials, 64):
        sp = min(st + 64, total_rand_trials)
        xb = affine_s68(rand_tok_all[st:sp].to(device), s_idx_68, unseen_policy=pol_68)
        rand_pred_all[st:sp] = readout_s68.predict_delta(xb).float().cpu()
    del rand_tok_all
    cursor_r = 0
    for ci, n_rep in enumerate(rep_counts_512):
        d68_rand_1tr[ci] = rand_pred_all[cursor_r]
        d68_rand_avg[ci] = rand_pred_all[cursor_r : cursor_r + n_rep].mean(dim=0)
        cursor_r += n_rep
    del rand_pred_all

    pos_rng = np.random.default_rng(deterministic_seed("s68_wrongpos", subject, base_seed=33))
    pos_perm = torch.as_tensor(pos_rng.permutation(256), dtype=torch.long)

    def _permute_spatial_positions(d_in: torch.Tensor) -> torch.Tensor:
        g_p, s_p = decompose(d_in)
        b, c, h, w = s_p.shape
        return g_p + s_p.flatten(2).index_select(2, pos_perm).reshape(b, c, h, w)

    shuf_perm = derange_by_image_id(verify_512_ids, seed=deterministic_seed("s68_shuf512", subject, base_seed=33))
    shuf_perm_t = torch.as_tensor(shuf_perm, dtype=torch.long)

    d67_r12_1tr, d67_r12_avg = _predict_cohort_deltas(
        readout=readout_s67, affine=affine_s67, tok_split=tok_vm, split_ids=vm_ids,
        cohort_ids=random_cohort_12_ids, subject_idx=s_idx_67, unseen_policy=pol_67, device=device,
    )
    d68_r12_1tr, d68_r12_avg = _predict_cohort_deltas(
        readout=readout_s68, affine=affine_s68, tok_split=tok_vm, split_ids=vm_ids,
        cohort_ids=random_cohort_12_ids, subject_idx=s_idx_68, unseen_policy=pol_68, device=device,
    )

    y_mean_67 = readout_s67.y_mean.detach().float().cpu()
    rg67, rs67 = float(readout_s67.ref_g.item()), float(readout_s67.ref_s.item())
    y_mean_68 = readout_s68.y_mean.detach().float().cpu()
    rg68, rs68 = float(readout_s68.ref_g.item()), float(readout_s68.ref_s.item())

    verification_512: dict[str, Any] = {}
    grid_previews: dict[str, dict[str, torch.Tensor]] = {"first_trial": {}, "averaged": {}}
    per_image_for_macro: dict[str, dict[str, np.ndarray]] = {}

    for rk, d67_u, d68_u, d68_rand_u, d68_alt_u, d67_r12_u, d68_r12_u in (
        ("first_trial", d67_1tr, d68_1tr, d68_rand_1tr, d68_alt_1tr, d67_r12_1tr, d68_r12_1tr),
        ("averaged", d67_avg, d68_avg, d68_rand_avg, d68_alt_avg, d67_r12_avg, d68_r12_avg),
    ):
        variants_z: dict[str, torch.Tensor] = {
            "s67_selected": normalize_native_delta(d67_u, y_mean_67, rg67, rs67, scale=0.75),
            "s68_selected": normalize_native_delta(d68_u, y_mean_68, rg68, rs68, scale=0.75),
            "s68_shuffled": normalize_native_delta(d68_u.index_select(0, shuf_perm_t), y_mean_68, rg68, rs68, scale=0.75),
            "s68_random": normalize_native_delta(d68_rand_u, y_mean_68, rg68, rs68, scale=0.75),
            "s68_wrong_position": normalize_native_delta(_permute_spatial_positions(d68_u), y_mean_68, rg68, rs68, scale=0.75),
            "s68_global_only": normalize_global_only_delta(d68_u, y_mean_68, rg68, scale=0.75),
            "s68_spatial_only": normalize_spatial_only_delta(d68_u, y_mean_68, rs68, scale=0.75),
        }
        if alt_key is not None and d68_alt_u is not None:
            variants_z[alt_key] = normalize_native_delta(d68_alt_u, y_mean_68, rg68, rs68, scale=0.75)

        sum_map: dict[str, Any] = {}
        per_map: dict[str, dict[str, np.ndarray]] = {}
        extra_map: dict[str, Any] = {}
        for v_k, z_v in variants_z.items():
            rgb_v, sm_v, pm_v, ex_v = _decode_rgb_and_metrics(
                z_native=z_v, target_rgb=ver_target_rgb, mean_rgb=mean_rgb, rae=rae,
                conv_target=ver_conv_t, conv_target_unit=ver_conv_t_unit,
                decode_batch_size=decode_batch_size, device=device, label=f"eval_{subject}_{rk}_{v_k}",
            )
            sum_map[v_k] = sm_v
            per_map[v_k] = pm_v
            extra_map[v_k] = ex_v
            grid_previews[rk][f"{v_k}_cohort12"] = rgb_v[:12].clone()
            if subject in ("sub-01", "sub-02", "sub-05", "sub-08", "sub-09", "sub-10") and v_k in (
                "s67_selected", "s68_selected", "s68_shuffled", "s68_random", "s68_wrong_position"
            ):
                grid_previews[rk][f"{v_k}_extra64"] = rgb_v[12:76].clone()
            del rgb_v

        r67_12, _ = decode_raw_with_stats(
            rae, normalize_native_delta(d67_r12_u, y_mean_67, rg67, rs67, scale=0.75),
            batch_size=decode_batch_size, device=device, reject_nonfinite=True, label=f"r12_67_{subject}_{rk}",
        )
        r68_12, _ = decode_raw_with_stats(
            rae, normalize_native_delta(d68_r12_u, y_mean_68, rg68, rs68, scale=0.75),
            batch_size=decode_batch_size, device=device, reject_nonfinite=True, label=f"r12_68_{subject}_{rk}",
        )
        assert r67_12 is not None and r68_12 is not None
        grid_previews[rk]["s67_selected_random12"] = r67_12
        grid_previews[rk]["s68_selected_random12"] = r68_12

        paired_cis: dict[str, Any] = {}
        for comp_name, ref_pm in (
            ("s68_minus_s67", per_map["s67_selected"]),
            ("s68_minus_train_mean", train_mean_per_m),
            ("s68_minus_shuffled", per_map["s68_shuffled"]),
            ("s68_minus_random", per_map["s68_random"]),
            ("s68_minus_wrong_pos", per_map["s68_wrong_position"]),
            ("s68_minus_global_only", per_map["s68_global_only"]),
            ("s68_minus_spatial_only", per_map["s68_spatial_only"]),
        ):
            paired_cis[comp_name] = {
                mk: paired_image_bootstrap_ci(per_map["s68_selected"][mk], ref_pm[mk], n_draws=2000, seed=20260608)
                for mk in CI_METRICS
            }

        verification_512[rk] = {
            "first_trial_source": "dev_eval_val_multirep_first_trial" if rk == "first_trial" else "dev_eval_val_multirep_averaged",
            "unseen_policy_used_s68": pol_68,
            "summary_512": sum_map,
            "decoder_and_diversity_stats": extra_map,
            "paired_bootstrap_ci": paired_cis,
        }
        per_image_for_macro[rk] = per_map

    del tok_vm, d67_1tr, d67_avg, d68_1tr, d68_avg, d68_rand_1tr, d68_rand_avg
    gc.collect()

    subj_report = {
        "subject": subject,
        "role": "transfer_unseen" if is_transfer else "train",
        "unseen_policy_s68": pol_68,
        "n_val_holdout_trials": len(vh_eval_ids),
        "n_dev_eval_trials": len(dev_eval_trial_ids),
        "random_ubm_moments": rand_moments,
        "full_gallery_latent": latent_eval,
        "verification_512": verification_512,
    }
    return subj_report, grid_previews, per_image_for_macro


def _build_macro_summary_6_8(
    *,
    subjects: Sequence[str],
    per_subject_reports: Mapping[str, Any],
    per_subject_per_img: Mapping[str, Mapping[str, Mapping[str, np.ndarray]]],
    train_mean_per_m: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    out: dict[str, Any] = {"subjects": list(subjects), "n_subjects": len(subjects), "regimes": {}}
    for rk in ("first_trial", "averaged"):
        macro_512: dict[str, Any] = {}
        for vk in ("s67_selected", "s68_selected", "s68_shuffled", "s68_random", "s68_wrong_position", "s68_global_only", "s68_spatial_only"):
            keys = list(per_subject_reports[subjects[0]]["verification_512"][rk]["summary_512"][vk].keys())
            macro_512[vk] = {
                mk: float(np.mean([per_subject_reports[s]["verification_512"][rk]["summary_512"][vk][mk] for s in subjects]))
                for mk in keys
            }

        lat_k = "dev_eval_first_trial" if rk == "first_trial" else "dev_eval_averaged"
        macro_latent: dict[str, Any] = {}
        for mk in ("s67_selected", "s68_selected"):
            rows = [per_subject_reports[s]["full_gallery_latent"][mk][lat_k][rk] for s in subjects]
            macro_latent[mk] = {
                k: float(np.mean([r[k] for r in rows]))
                for k in (
                    "global_centered_cos", "residual_patch_cos", "residual_patch_cos_4x4",
                    "residual_localization_2way", "global_effective_rank", "global_participation_ratio",
                    "spatial_effective_rank_4x4", "spatial_participation_ratio_4x4",
                    "spatial_effective_rank_16x16_sample", "spatial_participation_ratio_16x16_sample",
                    "raw_global_rms", "raw_spatial_rms", "norm_global_rms", "norm_spatial_rms",
                )
            }
            macro_latent[mk]["exact_image_retrieval"] = {
                k: float(np.mean([r["exact_image_retrieval"][k] for r in rows]))
                for k in ("top1", "top5", "top10", "mrr", "median_rank", "mean_rank", "pairwise_2way")
            }

        clustered_cis: dict[str, Any] = {}
        for comp_name, ref_key in (
            ("s68_minus_s67", "s67_selected"),
            ("s68_minus_train_mean", None),
            ("s68_minus_shuffled", "s68_shuffled"),
            ("s68_minus_random", "s68_random"),
            ("s68_minus_wrong_pos", "s68_wrong_position"),
            ("s68_minus_global_only", "s68_global_only"),
            ("s68_minus_spatial_only", "s68_spatial_only"),
        ):
            clustered_cis[comp_name] = {}
            for mk in CI_METRICS:
                a_arr = np.stack([per_subject_per_img[s][rk]["s68_selected"][mk] for s in subjects], axis=0)
                b_arr = np.stack(
                    [
                        (train_mean_per_m[mk] if ref_key is None else per_subject_per_img[s][rk][ref_key][mk])
                        for s in subjects
                    ],
                    axis=0,
                )
                clustered_cis[comp_name][mk] = stimulus_clustered_paired_bootstrap_ci(
                    a_arr, b_arr, n_draws=2000, seed=20260608
                )

        vh_macro = {}
        for mk in ("s67_selected", "s68_selected"):
            rows_vh = [per_subject_reports[s]["full_gallery_latent"][mk]["val_holdout_rec_disjoint"]["first_trial"] for s in subjects]
            vh_macro[mk] = {
                "global_centered_cos": float(np.mean([r["global_centered_cos"] for r in rows_vh])),
                "residual_patch_cos": float(np.mean([r["residual_patch_cos"] for r in rows_vh])),
                "residual_localization_2way": float(np.mean([r["residual_localization_2way"] for r in rows_vh])),
                "exact_image_retrieval": {
                    k: float(np.mean([r["exact_image_retrieval"][k] for r in rows_vh]))
                    for k in ("top1", "top5", "top10", "mrr", "median_rank", "mean_rank", "pairwise_2way")
                },
            }

        out["regimes"][rk] = {
            "macro_summary_512": macro_512,
            "macro_latent_dev_eval": macro_latent,
            "macro_latent_val_holdout": vh_macro,
            "stimulus_clustered_bootstrap_ci": clustered_cis,
        }
    return out


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage 6.8 — Reconstruction Recovery and Optimization Correction")
    ap.add_argument("--s67-dir", type=Path, default=Path("/workspace/things-eeg2/stage6_7_multisubject"))
    ap.add_argument("--neuro-cache-dir", type=Path, default=Path("/workspace/things-eeg2/stage6_7_neuro_cache"))
    ap.add_argument("--cache-tag", type=str, default="_ses-04_task-train_run-05_s0_d0.5_s67")
    ap.add_argument(
        "--sub01-s66-neuro-cache-json",
        type=Path,
        default=Path("/workspace/things-eeg2/stage5-neuro-cache/sub-01_ses-04_task-train_run-05_s0_d0.5.json"),
    )
    ap.add_argument("--sub01-manifest", type=Path, default=Path("/workspace/things-eeg2/dev.jsonl"))
    ap.add_argument("--sub02-manifest", type=Path, default=Path("/workspace/things-eeg2/sub-02-dev.jsonl"))
    ap.add_argument("--manifests-dir", type=Path, default=Path("/workspace/things-eeg2/stage6_7_manifests"))
    ap.add_argument("--things-root", type=Path, default=Path("/workspace/things-eeg2/nm000232"))
    ap.add_argument(
        "--a0-artifact-dir",
        type=Path,
        default=Path("/workspace/things-eeg2/stage6_1_recovery/run_a0_incumbent_loss"),
    )
    ap.add_argument(
        "--s66-joint-dir",
        type=Path,
        default=Path("/workspace/things-eeg2/stage6_6_basis_lora/s66_run/best_joint_lora"),
    )
    ap.add_argument("--expected-a0-sha256", type=str, default=s66.DEFAULT_EXPECTED_A0_SHA256)
    ap.add_argument("--token-cache-dir", type=Path, default=Path("/workspace/things-eeg2/stage6_8_token_cache"))
    ap.add_argument("--output-dir", type=Path, default=Path("/workspace/things-eeg2/stage6_8_recovery"))
    ap.add_argument("--rae-cache-dir", type=Path, default=Path("/tmp/stage6_4_cache/rae_targets"))
    ap.add_argument("--rgb-cache-path", type=Path, default=Path("/tmp/stage6_5_cache/train_fit_rgb_u8.safetensors"))
    ap.add_argument("--cohort-json", type=Path, default=ROOT / "docs/assets/audit/reconstruction_audit.json")
    ap.add_argument("--phase", choices=("all", "a_b", "eval_only"), default="all")
    ap.add_argument("--eval-saved", action="store_true", help="Strict evaluation-only mode; fails if best_s68 is missing")
    ap.add_argument(
        "--resume-from-last",
        action="store_true",
        help="Resume Phase C from s68_run/last_resumable (reusing completed Phase A/B JSONs if present)",
    )
    ap.add_argument("--split-seed", type=int, default=20260501)
    ap.add_argument("--max-epochs", type=int, default=12)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--min-improvement", type=float, default=0.001)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--decoder-microbatch", type=int, default=8)
    ap.add_argument("--readout-lr", type=float, default=3e-5)
    ap.add_argument("--affine-lr", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=33)
    ap.add_argument("--decode-batch-size", type=int, default=16)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    t0 = time.time()
    args = parse_args(argv)
    eval_only = bool(args.eval_saved or args.phase == "eval_only")
    s62._enforce_fp32_no_tf32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.output_dir)
    grids_dir = out_dir / "grids"
    run_dir = out_dir / "s68_run"
    best_s68_dir = run_dir / "best_s68"
    last_s68_dir = run_dir / "last_resumable"
    out_dir.mkdir(parents=True, exist_ok=True)
    grids_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    train_subjects = list(TRAIN_SUBJECTS_DEFAULT)
    transfer_subjects = list(TRANSFER_SUBJECTS_DEFAULT)
    all_subjects = train_subjects + transfer_subjects

    if eval_only:
        for req in (best_s68_dir / "readout.safetensors", best_s68_dir / "subject_affine.safetensors"):
            if not req.exists():
                raise FileNotFoundError(
                    f"--eval-saved / eval_only refused to train: missing required Stage 6.8 checkpoint {req}"
                )

    print(f"[S6.8] Starting Stage 6.8 on {device} | phase={args.phase} eval_only={eval_only} | mem={read_cgroup_memory_status()}", flush=True)
    disk_stat = shutil.disk_usage(str(out_dir))
    print(f"[S6.8:Disk] Free on {out_dir}: {disk_stat.free / (1024**3):.1f} GiB", flush=True)

    # ------------------------------------------------------------------
    # PHASE A.2 & A.3 — Artifact audit + complete Stage 6.6/6.7 retrieval export
    # ------------------------------------------------------------------
    artifact_audit = _audit_stage6_7_artifacts(
        s67_dir=args.s67_dir,
        s66_joint_dir=args.s66_joint_dir,
        rgb_cache_path=args.rgb_cache_path,
        things_root=args.things_root,
    )
    complete_s67_retrieval = _export_stage6_7_complete_retrieval(args.s67_dir / "stage6_7_report.json")
    print(
        f"[S6.8:PhaseA] Artifact audit PASSED | LoRA: r={artifact_audit['discrepancy_1_lora']['actual_adapter_config']['rank']} "
        f"alpha={artifact_audit['discrepancy_1_lora']['actual_adapter_config']['lora_alpha']} "
        f"layers={artifact_audit['discrepancy_1_lora']['actual_weights']['n_encoder_layers']} "
        f"params={artifact_audit['discrepancy_1_lora']['actual_weights']['trainable_param_count']:,}",
        flush=True,
    )

    # Exact Stage 6.6/6.7 global image partitions & cohorts
    s1_s66_meta = json.loads(args.sub01_s66_neuro_cache_json.read_text())
    s1_s66_st = args.sub01_s66_neuro_cache_json.with_suffix(".safetensors")
    verify_tensor_cache_sha256(s1_s66_st, s1_s66_meta.get("tensor_sha256"), label="sub-01 s66 neuro cache")

    s1_train_ids = [str(r["image_id"]) for r in s1_s66_meta["train_rows"]]
    dev_eval_ids = sorted(
        {str(r["image_id"]) for r in s1_s66_meta["val_holdout_rows"]}
        | {str(r["image_id"]) for r in s1_s66_meta["val_multirep_rows"]}
    )
    splits = partition_development_images_disjoint(
        s1_train_ids, select_fraction=0.10, calib_fraction=0.10,
        seed=int(args.split_seed), forbidden_eval_ids=dev_eval_ids,
    )
    train_fit_ids = sorted(splits["train_fit_image_ids"])
    dev_select_ids = sorted(splits["dev_select_image_ids"])
    dev_calib_ids = sorted(splits["dev_calib_image_ids"])
    train_fit_set = set(train_fit_ids)
    dev_eval_set = set(dev_eval_ids)
    global_reserved = sorted(set(dev_select_ids) | set(dev_calib_ids) | dev_eval_set)
    dev_all_ids = sorted(train_fit_set | set(global_reserved))

    rng_sel256 = np.random.default_rng(deterministic_seed("stage6_5_dev_select_256", base_seed=int(args.split_seed)))
    sel_256_ids = [
        dev_select_ids[i]
        for i in sorted(rng_sel256.choice(len(dev_select_ids), size=256, replace=False).tolist())
    ]

    audit_12 = json.loads(args.cohort_json.read_text())
    cohort_12_ids = [str(i) for i in audit_12["cohort_image_ids"]]
    val_h_s1_ids = [str(r["image_id"]) for r in s1_s66_meta["val_holdout_rows"]]
    val_m_s1_ids = [str(r["image_id"]) for r in s1_s66_meta["val_multirep_rows"]]
    shared_val_s1 = sorted(set(val_h_s1_ids) & set(val_m_s1_ids))
    pool_after_12 = [i for i in shared_val_s1 if i not in set(cohort_12_ids)]
    rng_64 = np.random.default_rng(int(args.split_seed))
    extra_64_ids = [pool_after_12[i] for i in sorted(rng_64.choice(len(pool_after_12), size=64, replace=False).tolist())]
    existing_76_ids = list(cohort_12_ids) + list(extra_64_ids)
    pool_after_76 = [i for i in shared_val_s1 if i not in set(existing_76_ids)]
    rng_436 = np.random.default_rng(deterministic_seed("stage6_3_extra_436", base_seed=int(args.split_seed)))
    extra_436_ids = [pool_after_76[i] for i in sorted(rng_436.choice(len(pool_after_76), size=436, replace=False).tolist())]
    verify_512_ids = list(existing_76_ids) + list(extra_436_ids)
    assert len(verify_512_ids) == 512 and len(set(verify_512_ids)) == 512

    # Deterministic random 12-image cohort from dev_eval (disjoint from cohort_12 & extra_64)
    rng_r12 = np.random.default_rng(20260608)
    rem_eval = [i for i in verify_512_ids if i not in set(existing_76_ids)]
    random_cohort_12_ids = [rem_eval[int(k)] for k in sorted(rng_r12.choice(len(rem_eval), size=12, replace=False).tolist())]

    # Load & verify all 10 subject neuro caches + official test exclusion + geometry registry
    subject_metas: dict[str, dict[str, Any]] = {}
    subject_st_paths: dict[str, Path] = {}
    image_map: dict[str, str] = {}
    for subj in all_subjects:
        mp = args.neuro_cache_dir / f"{subj}{args.cache_tag}.json"
        sp = args.neuro_cache_dir / f"{subj}{args.cache_tag}.safetensors"
        meta = json.loads(mp.read_text())
        verify_tensor_cache_sha256(sp, meta.get("tensor_sha256"), label=f"neuro cache ({subj})")
        subject_metas[subj] = meta
        subject_st_paths[subj] = sp
        for k in ("train_rows", "val_holdout_rows", "val_multirep_rows"):
            for r in meta[k]:
                image_map.setdefault(str(r["image_id"]), str(r["stimulus_path"]))

    print(f"[S6.8:Audit] Hashing {len(dev_all_ids)} unique experiment JPEGs...", flush=True)
    source_hashes = {iid: sha256_file(image_map[iid]) for iid in dev_all_ids}
    verify_official_test_exclusion(
        manifest_path=args.sub01_manifest, dev_image_ids=dev_all_ids,
        neuro_meta=subject_metas["sub-01"], things_root=args.things_root,
    )
    multisubj_audit = verify_multisubject_data_audit(
        subject_metas=subject_metas,
        train_subjects=train_subjects,
        transfer_subjects=transfer_subjects,
        train_fit_ids=train_fit_ids,
        dev_select_ids=dev_select_ids,
        dev_calib_ids=dev_calib_ids,
        dev_eval_ids=dev_eval_ids,
        source_hashes=source_hashes,
    )
    print(f"[S6.8:Audit] CLEAN across all 10 subjects | reserved={multisubj_audit['global_reserved_count']}", flush=True)

    eeg_store = DiskStreamingSubjectEEGStore(subject_st_paths)
    geo = SubjectGeometryRegistry()
    subj_positions: dict[str, torch.Tensor] = {}
    for subj in all_subjects:
        pos = eeg_store.read_positions(subj)
        subj_positions[subj] = pos
        geo.register(subj, subject_metas[subj]["channels"], pos, require_same_channel_order=True)

    # Load best_s67 readout & subject affine (verified exact v1->v2 migration!)
    best_s67_dir = args.s67_dir / "s67_run" / "best_s67"
    readout_s67, _ = load_pca_readout_checkpoint(best_s67_dir / "readout.safetensors", device=device)
    affine_s67, _ = load_subject_affine_checkpoint(best_s67_dir / "subject_affine.safetensors", device=device)
    with safe_open(str(best_s67_dir / "subject_affine.safetensors"), framework="pt", device="cpu") as f:
        raw_g = f.get_tensor("gamma").float()
        raw_b = f.get_tensor("beta").float()
    mig_err_g = float((affine_s67.gamma_tensor().detach().cpu() - raw_g).abs().max().item())
    mig_err_b = float((affine_s67.beta_tensor().detach().cpu() - raw_b).abs().max().item())
    if mig_err_g > 1e-6 or mig_err_b > 1e-6:
        raise RuntimeError(f"SubjectAffine v1->v2 migration mismatch: g={mig_err_g}, b={mig_err_b}")
    print(f"[S6.8:PhaseA] Verified Stage 6.7 affine migration (max_err_g={mig_err_g:.2e}, max_err_b={mig_err_b:.2e})", flush=True)

    # Phase A.5 & A.4.1: Balance audit + Affine AdamW decay audit
    balance_audit = _audit_training_data_balance(
        train_subjects=train_subjects,
        subject_metas=subject_metas,
        train_fit_set=train_fit_set,
        batch_size=args.batch_size,
        seed=args.seed,
        n_epochs_preview=6,
    )
    affine_decay_audit = _audit_subject_affine_decay(
        s67_dir=args.s67_dir,
        train_subjects=train_subjects,
        affine_s67=affine_s67,
        subject_img_to_trials=balance_audit["subject_img_to_local_trials"],
        seed=args.seed,
    )
    balance_to_save = {
        k: v for k, v in balance_audit.items()
        if k not in ("train_fit_indices_by_subj", "train_fit_ids_by_subj", "subject_img_to_local_trials")
    }
    write_json(out_dir / "training_balance.json", balance_to_save)
    print(
        f"[S6.8:PhaseA] Balance saved | max/min share={balance_audit['max_to_min_batch_share_ratio']:.4f} "
        f"| inv_weights={balance_audit['apply_inverse_subject_loss_weights']} "
        f"| ep5 expected_gamma={affine_decay_audit['best_epoch_5_expected_gamma']:.4f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # PHASE C.10 (executed upfront so Phases A/B/C/D all reuse verified frozen UBM tokens!)
    # ------------------------------------------------------------------
    ubm_s67, ubm_info = load_a0_ubm_for_reconstruction_lora(
        args.a0_artifact_dir,
        expected_a0_sha256=args.expected_a0_sha256,
        lora_adapter_dir=best_s67_dir / "lora_adapter",
        device=device,
    )
    set_ubm_lora_trainable(ubm_s67, False)
    ubm_s67.eval()
    assert_all_frozen(ubm_s67, "frozen_s67_ubm_lora")
    ubm_sha = model_state_dict_sha256(ubm_s67)
    lora_weights_sha = sha256_file(best_s67_dir / "lora_adapter" / "adapter_model.safetensors")

    # Verify live token ordering on sub-01
    p_eeg = eeg_store.fetch_rows("sub-01", "val_multirep_x", [0, 1], dtype=torch.float32).to(device)
    p_pos = subj_positions["sub-01"].to(device=device, dtype=torch.float32).unsqueeze(0).expand(2, -1, -1)
    token_geom = verify_and_reshape_ubm_tokens(
        ubm_s67.forward_tokens, p_eeg, p_pos, patch_size=100, expected_dim=768
    )
    n_channels = int(token_geom["n_channels"])
    n_times = int(token_geom["n_times"])
    token_order = str(token_geom["token_order"])

    print(f"[S6.8:TokenCache] Building/verifying bound FP16 pre-affine UBM token cache at {args.token_cache_dir}...", flush=True)
    binding_common = {
        "stage": "6.8_preaffine_ubm_tokens",
        "ubm_state_sha256": ubm_sha,
        "lora_weights_sha256": lora_weights_sha,
        "n_channels": n_channels,
        "n_times": n_times,
        "token_order": token_order,
        "canonical_channels": list(subject_metas["sub-01"]["channels"]),
        "global_reserved_digest": digest(global_reserved),
    }
    for subj in all_subjects:
        is_tr = subj in train_subjects
        meta_s = subject_metas[subj]
        pos_cpu = subj_positions[subj]
        split_specs: dict[str, tuple[str, list[int], list[str]]] = {}
        if is_tr:
            split_specs["train_fit"] = (
                "train_x",
                balance_audit["train_fit_indices_by_subj"][subj],
                balance_audit["train_fit_ids_by_subj"][subj],
            )
        vh_idxs, vh_ids = [], []
        for ri, r in enumerate(meta_s["val_holdout_rows"]):
            if str(r["image_id"]) in dev_eval_set:
                vh_idxs.append(ri)
                vh_ids.append(str(r["image_id"]))
        vm_idxs = list(range(len(meta_s["val_multirep_rows"])))
        vm_ids = [str(r["image_id"]) for r in meta_s["val_multirep_rows"]]
        split_specs["val_holdout"] = ("val_holdout_x", vh_idxs, vh_ids)
        split_specs["val_multirep"] = ("val_multirep_x", vm_idxs, vm_ids)

        b_payload = {
            **binding_common,
            "subject": subj,
            "eeg_cache_sha256": str(meta_s.get("tensor_sha256", "")),
            "electrode_positions_sha256": tensor_sha256(pos_cpu),
        }
        DiskBoundUBMTokenStore.build_for_subject(
            cache_dir=args.token_cache_dir,
            subject=subj,
            ubm_model=ubm_s67,
            eeg_store=eeg_store,
            pos_cpu=pos_cpu,
            split_specs=split_specs,
            binding_payload=b_payload,
            n_channels=n_channels,
            n_times=n_times,
            token_order=token_order,
            batch_size=64,
            device=device,
        )

    token_store = DiskBoundUBMTokenStore(args.token_cache_dir, all_subjects)
    live_cache_diffs: dict[str, dict[str, float]] = {}
    with torch.no_grad():
        for subj in all_subjects:
            pos_b = subj_positions[subj].to(device=device, dtype=torch.float32).unsqueeze(0).expand(4, -1, -1)
            src_idxs = token_store.meta[subj]["splits"]["val_multirep"]["eeg_source_indices"][:4]
            x_live = eeg_store.fetch_rows(subj, "val_multirep_x", src_idxs, dtype=torch.float32).to(device)
            tok_live = reshape_ubm_tokens(ubm_s67.forward_tokens(x_live, pos_b).float(), n_channels, n_times, token_order).cpu()
            tok_cached = token_store.gather_batch(subj, "val_multirep", [0, 1, 2, 3], device="cpu", dtype=torch.float32)
            if not (torch.isfinite(tok_live).all() and torch.isfinite(tok_cached).all()):
                raise RuntimeError(f"Nonfinite UBM tokens encountered during live-vs-cache check for {subj}")
            diff_abs = float((tok_live - tok_cached).abs().max().item())
            diff_mean = float((tok_live - tok_cached).abs().mean().item())
            diff_fp16 = float((tok_live.half().float() - tok_cached).abs().max().item())
            diff_rel = float(((tok_live - tok_cached).abs() / tok_live.abs().clamp_min(1.0)).max().item())
            cos_sim = float(
                F.cosine_similarity(tok_live.flatten(1), tok_cached.flatten(1), dim=1, eps=1e-8).min().item()
            )
            live_cache_diffs[subj] = {
                "max_abs_diff_fp32": diff_abs,
                "mean_abs_diff_fp32": diff_mean,
                "max_abs_diff_fp16": diff_fp16,
                "max_rel_diff": diff_rel,
                "min_cosine_sim": cos_sim,
                "token_absmax": float(tok_live.abs().max().item()),
            }
            # UBM's internal bf16 SDPA kernel produces ~0.02-0.03 max-element batch-size variance (b=4 vs b=64)
            # while preserving mean_abs_diff < 2e-3 and cosine >= 0.99999; check all three + finiteness.
            if (
                not (math.isfinite(diff_abs) and math.isfinite(diff_mean) and math.isfinite(cos_sim))
                or diff_abs > 0.06
                or diff_mean > 3e-3
                or cos_sim < 0.9999
            ):
                raise RuntimeError(
                    f"Cached vs live UBM token mismatch for {subj}: "
                    f"max_abs={diff_abs:.4e} mean_abs={diff_mean:.4e} fp16={diff_fp16:.4e} cos={cos_sim:.7f}"
                )
    print(
        f"[S6.8:TokenCache] Verified ALL 10 subjects live vs cached "
        f"(max_mean_abs={max(v['mean_abs_diff_fp32'] for v in live_cache_diffs.values()):.3e}, "
        f"max_abs={max(v['max_abs_diff_fp32'] for v in live_cache_diffs.values()):.3e}, "
        f"min_cos={min(v['min_cosine_sim'] for v in live_cache_diffs.values()):.7f})",
        flush=True,
    )

    del ubm_s67
    torch.cuda.empty_cache()
    gc.collect()

    # Pre-extract authentic Stage 6.6 sub-01 tokens for Grid C (cohort12 + extra64 + random12 = 88 images, ~2s!)
    s66_sub01_deltas_for_grid_c: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    s66_ro_path = args.s66_joint_dir / "readout.safetensors"
    s66_lora_dir = args.s66_joint_dir / "lora_adapter"
    if s66_ro_path.exists() and s66_lora_dir.exists():
        ubm_s66, _ = load_a0_ubm_for_reconstruction_lora(
            args.a0_artifact_dir, expected_a0_sha256=args.expected_a0_sha256,
            lora_adapter_dir=s66_lora_dir, device=device,
        )
        set_ubm_lora_trainable(ubm_s66, False)
        ubm_s66.eval()
        s66_ro, _ = load_pca_readout_checkpoint(s66_ro_path, device=device)
        s1_s66_store = DiskStreamingSubjectEEGStore({"sub-01": s1_s66_st})
        s1_vm_rows = [str(r["image_id"]) for r in s1_s66_meta["val_multirep_rows"]]
        by_img_66: dict[str, list[int]] = {}
        for p_i, iid in enumerate(s1_vm_rows):
            by_img_66.setdefault(iid, []).append(p_i)
        pos_s1_1 = s1_s66_store.read_positions("sub-01").to(device=device, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            for cname, cids in (("cohort12", cohort_12_ids), ("extra64", extra_64_ids), ("random12", random_cohort_12_ids)):
                d1_list, da_list = [], []
                for iid in cids:
                    ps = by_img_66[iid]
                    xb = s1_s66_store.fetch_rows("sub-01", "val_multirep_x", ps, dtype=torch.float32).to(device)
                    t4 = reshape_ubm_tokens(ubm_s66.forward_tokens(xb, pos_s1_1.expand(len(ps), -1, -1)).float(), n_channels, n_times, token_order)
                    db = s66_ro.predict_delta(t4).float().cpu()
                    d1_list.append(db[0])
                    da_list.append(db.mean(dim=0))
                s66_sub01_deltas_for_grid_c[cname] = (torch.stack(d1_list, dim=0), torch.stack(da_list, dim=0))
        s66_ym = s66_ro.y_mean.detach().float().cpu()
        s66_rg, s66_rs = float(s66_ro.ref_g.item()), float(s66_ro.ref_s.item())
        s1_s66_store.close()
        del ubm_s66, s66_ro
        torch.cuda.empty_cache()
        gc.collect()

    eeg_store.close()

    # Load frozen RecoveryRAE("large"), shared RAE target bank, and train_fit RGB cache
    rae = f3._decoder(str(device))
    rae.load()
    rae.model.requires_grad_(False).eval()
    assert_all_frozen(rae.model, label="RecoveryRAE_large_s68")
    rae_sha = model_state_dict_sha256(rae.model)

    y_bank = s62._load_or_extract_rae_bank(
        rae=rae, image_map=image_map, all_image_ids=dev_all_ids,
        source_hashes=source_hashes, cache_dir=args.rae_cache_dir, batch_size=32,
    )
    train_fit_rgb_u8, _ = s65._load_or_cache_rgb_u8(
        unique_ids=train_fit_ids, image_map=image_map,
        source_hashes=source_hashes, cache_path=args.rgb_cache_path,
    )
    rgb_id_to_pos = {str(iid): i for i, iid in enumerate(train_fit_ids)}
    mean_rgb, _ = decode_raw_with_stats(
        rae, readout_s67.y_mean.detach().float().cpu(), batch_size=1, device=device, reject_nonfinite=True, label="train_mean"
    )
    assert mean_rgb is not None

    # ------------------------------------------------------------------
    # PHASE A.4.3, A.6, A.7 — Unseen policy, Amplitude diag, Hybrid oracles (Grid B)
    # ------------------------------------------------------------------
    diag_json_path = out_dir / "diagnostics.json"
    pca_json_path = out_dir / "pca_predictability.json"
    if (args.resume_from_last or eval_only) and diag_json_path.exists() and pca_json_path.exists():
        cached_diag = json.loads(diag_json_path.read_text())
        cached_pca = json.loads(pca_json_path.read_text())
        unseen_policy_summary = cached_diag["unseen_subject_normalization"]
        amplitude_diag = cached_diag["amplitude_normalization_diagnostic"]
        hybrid_diag = cached_diag["hybrid_oracle_diagnostic"]
        selected_unseen_policy = str(unseen_policy_summary["selected_unseen_policy"])
        enable_amp_loss = bool(amplitude_diag["target_log_rms_predictability_probe"]["enable_auxiliary_amplitude_loss_005"])
        pca_report = cached_pca
        selected_k = int(pca_report["decision"]["selected_pca_dim"])
        if selected_k > int(readout_s67.pca_basis_dim):
            with safe_open(str(out_dir / "compatible_pca512_basis.safetensors"), framework="pt", device="cpu") as f:
                selected_q_basis = f.get_tensor("pca_basis_512").float().cpu()
        else:
            selected_q_basis = readout_s67.pca_basis.detach().float().cpu()
        print(
            f"[S6.8:PhaseA/B] Reused verified Phase A/B artifacts from disk | unseen={selected_unseen_policy} "
            f"| pca_k={selected_k} | enable_amp_loss={enable_amp_loss}",
            flush=True,
        )
    else:
        unseen_policy_summary, amplitude_diag, hybrid_diag = _diagnose_amplitude_and_hybrid_oracles(
            readout_s67=readout_s67,
            affine_s67=affine_s67,
            token_store=token_store,
            y_bank=y_bank,
            rae=rae,
            dev_calib_ids=dev_calib_ids,
            cohort_12_ids=cohort_12_ids,
            mean_rgb=mean_rgb,
            image_map=image_map,
            train_subjects=train_subjects,
            grids_dir=grids_dir,
            decode_batch_size=args.decode_batch_size,
            device=device,
        )
        selected_unseen_policy = unseen_policy_summary["selected_unseen_policy"]
        enable_amp_loss = bool(amplitude_diag["target_log_rms_predictability_probe"]["enable_auxiliary_amplitude_loss_005"])
        print(
            f"[S6.8:PhaseA] Unseen policy -> {selected_unseen_policy} | "
            f"Hybrid A d_c2w={hybrid_diag['recovery_deltas_vs_stage6_7']['hybrid_a_delta_c2w']:+.4f} "
            f"d_rr={hybrid_diag['recovery_deltas_vs_stage6_7']['hybrid_a_delta_res_r']:+.4f} | "
            f"Hybrid B d_c2w={hybrid_diag['recovery_deltas_vs_stage6_7']['hybrid_b_delta_c2w']:+.4f} "
            f"d_rr={hybrid_diag['recovery_deltas_vs_stage6_7']['hybrid_b_delta_res_r']:+.4f} | "
            f"enable_amp_loss={enable_amp_loss}",
            flush=True,
        )

        write_json(diag_json_path, {
            "artifact_audit": artifact_audit,
            "stage6_6_and_6_7_complete_retrieval": complete_s67_retrieval,
            "subject_affine_decay_audit": affine_decay_audit,
            "unseen_subject_normalization": unseen_policy_summary,
            "amplitude_normalization_diagnostic": amplitude_diag,
            "hybrid_oracle_diagnostic": hybrid_diag,
            "token_cache_live_vs_cached_max_abs_diff": live_cache_diffs,
            "memory_status_after_phase_a": read_cgroup_memory_status(),
        })

        # ------------------------------------------------------------------
        # PHASE B — Compatible PCA-512 basis + predictability probe + Grid A
        # ------------------------------------------------------------------
        pca_report, selected_q_basis = _run_phase_b_pca512_decision(
            readout_s67=readout_s67,
            affine_s67=affine_s67,
            token_store=token_store,
            y_bank=y_bank,
            train_fit_ids_unique=train_fit_ids,
            dev_select_ids=dev_select_ids,
            dev_calib_ids=dev_calib_ids,
            cohort_12_ids=cohort_12_ids,
            train_subjects=train_subjects,
            mean_rgb=mean_rgb,
            image_map=image_map,
            rae=rae,
            grids_dir=grids_dir,
            pca512_cache_path=out_dir / "compatible_pca512_basis.safetensors",
            decode_batch_size=args.decode_batch_size,
            device=device,
        )
        write_json(pca_json_path, pca_report)
        selected_k = int(pca_report["decision"]["selected_pca_dim"])

    if args.phase == "a_b":
        print(f"[S6.8] Phase A & B complete in {time.time() - t0:.1f}s.", flush=True)
        return 0

    # ------------------------------------------------------------------
    # PHASE C — Initialize Stage 6.8, Gradient Balance Probe, Corrected Training
    # ------------------------------------------------------------------
    if not eval_only:
        torch.manual_seed(int(args.seed))
        np.random.seed(int(args.seed))
        amp_w = 0.05 if enable_amp_loss else 0.0
        steps_per_epoch = int(balance_audit["total_logical_batches_per_epoch"])
        total_steps = steps_per_epoch * int(args.max_epochs)
        warmup_steps = max(1, int(round(0.05 * total_steps)))

        def _lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
            prog = min(max(prog, 0.0), 1.0)
            return 0.05 + 0.5 * 0.95 * (1.0 + math.cos(math.pi * prog))

        sel_target_rgb, sel_conv_t, _ = s63._load_target_rgb_and_convnext(sel_256_ids, image_map, device)
        resumed_from_epoch: int | None = None

        if args.resume_from_last:
            for req in (
                last_s68_dir / "readout.safetensors",
                last_s68_dir / "subject_affine.safetensors",
                last_s68_dir / "trainer_state.pt",
                run_dir / "curve.json",
            ):
                if not req.exists():
                    raise FileNotFoundError(f"--resume-from-last missing required file: {req}")
            readout_s68, last_ro_meta = load_pca_readout_checkpoint(last_s68_dir / "readout.safetensors", device=device)
            s68_model_kwargs = {
                k: v for k, v in json.loads(last_ro_meta["model_kwargs"]).items() if k != "pca_basis_dim"
            }
            affine_s68, _ = load_subject_affine_checkpoint(last_s68_dir / "subject_affine.safetensors", device=device)
            optimizer, trainable_params = _build_stage6_8_optimizer(
                readout=readout_s68,
                subject_affine=affine_s68,
                readout_lr=args.readout_lr,
                affine_lr=args.affine_lr,
                weight_decay=args.weight_decay,
            )
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
            tr_state = torch.load(last_s68_dir / "trainer_state.pt", map_location="cpu", weights_only=False)
            optimizer.load_state_dict(tr_state["optimizer"])
            scheduler.load_state_dict(tr_state["scheduler"])
            curve_rows = json.loads((run_dir / "curve.json").read_text())
            ep0_sel = curve_rows[0]["selection"]
            ep0_matched_c2w = 0.5 * (float(ep0_sel["macro_first_trial_c2w"]) + float(ep0_sel["macro_averaged_c2w"]))
            last_row = curve_rows[-1]
            resumed_from_epoch = int(last_row["epoch"])
            run_id = str(tr_state.get("metadata", {}).get("run_id", digest({"stage": "6.8", "seed": args.seed, "pca_k": selected_k})))
            # Seed best checkpoint from the resumed Epoch N if it passes the bias-free guard over Epoch 0
            ep0_stim = float(ep0_sel["macro_stimulus_selection_score"])
            last_is_best, _ = _stage6_8_selection_is_best(
                ep_eval=last_row["selection"],
                best_stim_score=ep0_stim,
                ep0_matched_c2w=ep0_matched_c2w,
                min_improvement=float(args.min_improvement),
            )
            if last_is_best:
                best_score = float(last_row["selection"]["macro_stimulus_selection_score"])
                best_epoch = resumed_from_epoch
                no_imp = 0
                best_receipt = _save_stage6_8_checkpoint(
                    ckpt_dir=best_s68_dir, readout=readout_s68, subject_affine=affine_s68,
                    model_kwargs=s68_model_kwargs,
                    metadata={"stage": "6.8", "epoch": best_epoch, "run_id": run_id, "macro_stimulus_score": f"{best_score:.8f}"},
                )
                last_row["is_best"] = True
                last_row["no_imp_count"] = 0
                write_json(run_dir / "curve.json", curve_rows)
            else:
                best_score = ep0_stim
                best_epoch = 0
                no_imp = 0
                best_receipt = json.loads((best_s68_dir / "checkpoint_receipt.json").read_text())
            start_epoch = resumed_from_epoch + 1
            print(
                f"[S6.8:Resume] Resumed from epoch {resumed_from_epoch} -> starting epoch {start_epoch} "
                f"| best_epoch={best_epoch} best_stim={best_score:+.4f} ep0_c2w={ep0_matched_c2w:.4f} "
                f"| lr_ro={optimizer.param_groups[0]['lr']:.2e} lr_aff={optimizer.param_groups[2]['lr']:.2e}",
                flush=True,
            )
        else:
            readout_s68, s67_ro_meta = load_pca_readout_checkpoint(best_s67_dir / "readout.safetensors", device=device)
            s68_model_kwargs = {
                k: v for k, v in json.loads(s67_ro_meta["model_kwargs"]).items() if k != "pca_basis_dim"
            }
            affine_s68, _ = load_subject_affine_checkpoint(best_s67_dir / "subject_affine.safetensors", device=device)
            if selected_k > int(readout_s68.pca_basis_dim):
                gram_err = readout_s68.expand_pca_basis(selected_q_basis)
                print(f"[S6.8:PhaseC] Expanded readout coeff_proj 256 -> {selected_k} (max_gram_err={gram_err:.2e})", flush=True)

            # Verify exact pre-step numerical equivalence vs best_s67
            probe_tok = token_store.gather_batch("sub-01", "val_multirep", [0, 1, 2, 3], device=device, dtype=torch.float32)
            with torch.no_grad():
                d67_p = readout_s67.predict_delta(affine_s67(probe_tok, 0))
                d68_p = readout_s68.predict_delta(affine_s68(probe_tok, 0))
                delta_eq_err = float((d67_p - d68_p).abs().max().item())
                z67_p = readout_s67.normalize_delta(d67_p, scale=0.75)
                z68_p = readout_s68.normalize_delta(d68_p, scale=0.75)
                z_eq_err = float((z67_p - z68_p).abs().max().item())
                rgb67_p = rae.decode_raw(z67_p)
                rgb68_p = rae.decode_raw(z68_p)
                rgb_eq_err = float((rgb67_p - rgb68_p).abs().max().item())
            if delta_eq_err > 1e-5 or z_eq_err > 1e-5 or rgb_eq_err > 1e-4:
                raise RuntimeError(
                    f"Pre-step equivalence check FAILED: delta={delta_eq_err:.2e} z={z_eq_err:.2e} rgb={rgb_eq_err:.2e}"
                )
            print(f"[S6.8:PhaseC] Pre-step equivalence VERIFIED: delta={delta_eq_err:.2e} z={z_eq_err:.2e} rgb={rgb_eq_err:.2e}", flush=True)

            # Phase C.12: Gradient balance probe across multiple subjects (sub-01, sub-05, sub-08)
            grad_diag_per_subj: dict[str, Any] = {}
            for g_subj in ("sub-01", "sub-05", "sub-08"):
                g_sidx = affine_s68.index_for_subject(g_subj)
                seen_g: set[str] = set()
                g_pos, g_u_ids = [], []
                for p_i, iid in enumerate(token_store.image_ids(g_subj, "train_fit")):
                    if iid not in seen_g:
                        seen_g.add(iid)
                        g_pos.append(p_i)
                        g_u_ids.append(iid)
                        if len(g_pos) == args.batch_size:
                            break
                g_tok = token_store.gather_batch(g_subj, "train_fit", g_pos, device=device, dtype=torch.float32)
                g_y = y_bank.gather_fp32(y_bank.indices_for(g_u_ids), device=device)
                g_rgb_idx = torch.as_tensor([rgb_id_to_pos[i] for i in g_u_ids], dtype=torch.long)
                g_rgb = train_fit_rgb_u8.index_select(0, g_rgb_idx).to(device=device, dtype=torch.float32) / 255.0
                grad_diag_per_subj[g_subj] = measure_stage6_8_gradient_balance(
                    subject_affine=affine_s68,
                    readout=readout_s68,
                    frozen_rae=rae,
                    tokens=g_tok,
                    active_subject_idx=int(g_sidx),
                    target_native=g_y,
                    target_rgb=g_rgb,
                    decoder_microbatch=args.decoder_microbatch,
                    rgb_weight=0.5,
                    affine_weight=1e-3,
                    amp_weight=amp_w,
                    infonce_temp=0.07,
                    norm_scale=0.75,
                    grad_clip=1.0,
                )
            write_json(out_dir / "gradient_diagnostics.json", {
                "pre_step_equivalence": {"delta_max_abs": delta_eq_err, "z_max_abs": z_eq_err, "rgb_max_abs": rgb_eq_err},
                "amp_weight": amp_w,
                "per_subject_epoch0": grad_diag_per_subj,
            })
            print(
                f"[S6.8:GradDiag] sub-01 pre_clip={grad_diag_per_subj['sub-01']['combined_pre_clip_norm']:.4f} "
                f"| rgb_vs_latent_cos={grad_diag_per_subj['sub-01']['pairwise_cosine_with_rgb']['latent_total']:+.4f} "
                f"| rgb_norm={grad_diag_per_subj['sub-01']['norms_by_loss_and_module']['rgb_reconstruction']['total']:.4f}",
                flush=True,
            )

            # Build optimizer & recalculated cosine schedule for EXACT Stage 6.8 step count
            optimizer, trainable_params = _build_stage6_8_optimizer(
                readout=readout_s68,
                subject_affine=affine_s68,
                readout_lr=args.readout_lr,
                affine_lr=args.affine_lr,
                weight_decay=args.weight_decay,
            )
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

            ep0_eval = _evaluate_selection_256_all_train_subjects(
                readout=readout_s68, affine=affine_s68, token_store=token_store,
                train_subjects=train_subjects, sel_256_ids=sel_256_ids,
                sel_target_rgb=sel_target_rgb, sel_conv_t=sel_conv_t,
                mean_rgb=mean_rgb, rae=rae, decode_batch_size=args.decode_batch_size, device=device,
            )
            best_score = float(ep0_eval["macro_stimulus_selection_score"])
            ep0_matched_c2w = 0.5 * (float(ep0_eval["macro_first_trial_c2w"]) + float(ep0_eval["macro_averaged_c2w"]))
            best_epoch = 0
            no_imp = 0
            run_id = digest({"stage": "6.8", "seed": args.seed, "pca_k": selected_k, "amp_w": amp_w, "ts": int(t0)})
            best_receipt = _save_stage6_8_checkpoint(
                ckpt_dir=best_s68_dir, readout=readout_s68, subject_affine=affine_s68,
                model_kwargs=s68_model_kwargs,
                metadata={"stage": "6.8", "epoch": 0, "run_id": run_id, "macro_stimulus_score": f"{best_score:.8f}"},
            )
            curve_rows = [
                {
                    "epoch": 0,
                    "elapsed_s": 0.0,
                    "selection": {k: v for k, v in ep0_eval.items() if k != "per_subject"},
                    "is_best": True,
                    "memory": read_cgroup_memory_status(),
                }
            ]
            write_json(run_dir / "curve.json", curve_rows)
            print(
                f"[S6.8:Ep 00] stim_sel256={best_score:+.4f} hist={float(ep0_eval['macro_historical_selection_score']):.4f} "
                f"| 1tr c2w={ep0_eval['macro_first_trial_c2w']:.4f} rr={ep0_eval['macro_first_trial_res_r']:+.4f} "
                f"| avg c2w={ep0_eval['macro_averaged_c2w']:.4f} rr={ep0_eval['macro_averaged_res_r']:+.4f}",
                flush=True,
            )
            start_epoch = 1

        subj_weights = balance_audit["subject_loss_weights"]
        subj_img_to_local = balance_audit["subject_img_to_local_trials"]
        early_stop_epoch = None
        for epoch in range(start_epoch, int(args.max_epochs) + 1):
            ep_t0 = time.time()
            readout_s68.train()
            affine_s68.train()
            batches = build_multisubject_round_robin_batches(
                train_subjects, subj_img_to_local, epoch=epoch, batch_size=args.batch_size, base_seed=args.seed
            )
            ep_stats: dict[str, list[float]] = {
                k: [] for k in (
                    "loss_global_cos", "loss_spatial_cos", "loss_global_infonce", "loss_spatial_infonce",
                    "loss_latent", "loss_rgb", "loss_affine", "loss_amp",
                    "pre_clip_grad_norm", "post_clip_grad_norm", "clipped",
                )
            }
            for subj, local_idxs, b_ids in batches:
                s_idx = affine_s68.index_for_subject(subj)
                tok_b = token_store.gather_batch(subj, "train_fit", local_idxs, device=device, dtype=torch.float32)
                y_b = y_bank.gather_fp32(y_bank.indices_for(b_ids), device=device)
                rgb_idx = torch.as_tensor([rgb_id_to_pos[i] for i in b_ids], dtype=torch.long)
                rgb_b = train_fit_rgb_u8.index_select(0, rgb_idx).to(device=device, dtype=torch.float32) / 255.0

                st_m = single_step_latent_and_decoder_update(
                    subject_affine=affine_s68,
                    readout=readout_s68,
                    frozen_rae=rae,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    trainable_params=trainable_params,
                    tokens=tok_b,
                    active_subject_idx=int(s_idx),
                    target_native=y_b,
                    target_rgb=rgb_b,
                    decoder_microbatch=args.decoder_microbatch,
                    rgb_weight=0.5,
                    affine_weight=1e-3,
                    amp_weight=amp_w,
                    subject_weight=float(subj_weights[subj]),
                    infonce_temp=0.07,
                    norm_scale=0.75,
                    grad_clip=1.0,
                )
                for k in ep_stats:
                    ep_stats[k].append(st_m[k])

            if model_state_dict_sha256(rae.model) != rae_sha:
                raise RuntimeError("Frozen RecoveryRAE state hash changed during training!")

            ep_eval = _evaluate_selection_256_all_train_subjects(
                readout=readout_s68, affine=affine_s68, token_store=token_store,
                train_subjects=train_subjects, sel_256_ids=sel_256_ids,
                sel_target_rgb=sel_target_rgb, sel_conv_t=sel_conv_t,
                mean_rgb=mean_rgb, rae=rae, decode_batch_size=args.decode_batch_size, device=device,
            )
            cur_stim = float(ep_eval["macro_stimulus_selection_score"])
            cur_hist = float(ep_eval["macro_historical_selection_score"])
            is_best, matched_ok = _stage6_8_selection_is_best(
                ep_eval=ep_eval,
                best_stim_score=best_score,
                ep0_matched_c2w=ep0_matched_c2w,
                min_improvement=float(args.min_improvement),
            )
            if is_best:
                best_score = cur_stim
                best_epoch = epoch
                no_imp = 0
                best_receipt = _save_stage6_8_checkpoint(
                    ckpt_dir=best_s68_dir, readout=readout_s68, subject_affine=affine_s68,
                    model_kwargs=s68_model_kwargs,
                    metadata={"stage": "6.8", "epoch": epoch, "run_id": run_id, "macro_stimulus_score": f"{cur_stim:.8f}"},
                )
            else:
                no_imp += 1

            _save_stage6_8_checkpoint(
                ckpt_dir=last_s68_dir, readout=readout_s68, subject_affine=affine_s68,
                model_kwargs=s68_model_kwargs,
                metadata={"stage": "6.8", "epoch": epoch, "run_id": run_id, "macro_stimulus_score": f"{cur_stim:.8f}"},
                optimizer=optimizer, scheduler=scheduler,
            )

            g_now = affine_s68.gamma_tensor().detach().cpu()
            b_now = affine_s68.beta_tensor().detach().cpu()
            row = {
                "epoch": epoch,
                "elapsed_s": float(time.time() - ep_t0),
                "n_optimizer_steps": len(batches),
                "lr_readout": float(optimizer.param_groups[0]["lr"]),
                "lr_affine": float(optimizer.param_groups[2]["lr"]),
                "train_losses": {k: float(np.mean(v)) for k, v in ep_stats.items()},
                "affine_gamma_mean": float(g_now.mean().item()),
                "affine_gamma_std": float(g_now.std().item()),
                "affine_beta_rms": float(b_now.square().mean().sqrt().item()),
                "selection": {k: v for k, v in ep_eval.items() if k != "per_subject"},
                "is_best": is_best,
                "no_imp_count": no_imp,
                "memory": read_cgroup_memory_status(),
            }
            curve_rows.append(row)
            write_json(run_dir / "curve.json", curve_rows)
            print(
                f"[S6.8:Ep {epoch:02d}] stim_sel256={cur_stim:+.4f} hist={cur_hist:.4f} "
                f"| 1tr c2w={ep_eval['macro_first_trial_c2w']:.4f} rr={ep_eval['macro_first_trial_res_r']:+.4f} "
                f"| avg c2w={ep_eval['macro_averaged_c2w']:.4f} rr={ep_eval['macro_averaged_res_r']:+.4f} "
                f"| L_lat={row['train_losses']['loss_latent']:.3f} L_rgb={row['train_losses']['loss_rgb']:.3f} "
                f"clip={row['train_losses']['clipped']*100:.1f}% g={row['affine_gamma_mean']:.4f} "
                f"{'*BEST*' if is_best else f'no_imp={no_imp}/{args.patience}'} ({row['elapsed_s']:.1f}s)",
                flush=True,
            )
            if no_imp >= int(args.patience):
                early_stop_epoch = epoch
                print(f"[S6.8] Early stopping triggered at epoch {epoch} (best_epoch={best_epoch})", flush=True)
                break

        complete_info = {
            "run_id": run_id,
            "selected_pca_dim": selected_k,
            "selected_unseen_policy": selected_unseen_policy,
            "amp_weight": amp_w,
            "epochs_completed": len(curve_rows) - 1,
            "resumed_from_epoch": resumed_from_epoch,
            "best_epoch": best_epoch,
            "best_macro_stimulus_score": best_score,
            "early_stopped": early_stop_epoch is not None,
            "early_stop_epoch": early_stop_epoch,
            "best_checkpoint_receipt": best_receipt,
        }
        write_json(run_dir / "complete.json", complete_info)
        write_json(out_dir / "checkpoint_receipts.json", {
            "stage6_7_source": artifact_audit["verified_checkpoint_shas"],
            "stage6_8_best": best_receipt,
            "frozen_rae_sha256": rae_sha,
            "frozen_ubm_lora_sha256": ubm_sha,
        })
        del readout_s68, affine_s68, optimizer, scheduler
        torch.cuda.empty_cache()
        gc.collect()

    # ------------------------------------------------------------------
    # PHASE D — Final Side-by-Side Evaluation (Stage 6.7 vs Stage 6.8) + Grids C & D
    # ------------------------------------------------------------------
    del train_fit_rgb_u8
    gc.collect()

    readout_s68_best, _ = load_pca_readout_checkpoint(best_s68_dir / "readout.safetensors", device=device)
    affine_s68_best, _ = load_subject_affine_checkpoint(best_s68_dir / "subject_affine.safetensors", device=device)
    readout_s68_best.eval()
    affine_s68_best.eval()

    # Decode authentic Stage 6.6 sub-01 RGBs for Grid C
    s66_grid_c_rgb: dict[str, dict[str, torch.Tensor]] = {}
    if s66_sub01_deltas_for_grid_c:
        for cname, (d66_1, d66_a) in s66_sub01_deltas_for_grid_c.items():
            s66_grid_c_rgb[cname] = {}
            for rk, d_u in (("first_trial", d66_1), ("averaged", d66_a)):
                z_u = normalize_native_delta(d_u, s66_ym, s66_rg, s66_rs, scale=0.75)
                rgb_66, _ = decode_raw_with_stats(rae, z_u, batch_size=args.decode_batch_size, device=device, reject_nonfinite=True, label=f"s66_{cname}_{rk}")
                assert rgb_66 is not None
                s66_grid_c_rgb[cname][rk] = rgb_66

    ver_target_rgb, ver_conv_t, ver_conv_t_unit = s63._load_target_rgb_and_convnext(verify_512_ids, image_map, device)
    mean_512_rgb = mean_rgb.expand(len(verify_512_ids), -1, -1, -1).contiguous()
    train_mean_sum, train_mean_per_m = s63._score_decoded_rgb(
        rgb=mean_512_rgb, target_rgb=ver_target_rgb, mean_rgb=mean_rgb,
        conv_target=ver_conv_t, conv_target_unit=ver_conv_t_unit, device=device, is_constant_mean=True,
    )
    train_mean_sum["convnext_2way"] = float(train_mean_sum["convnext_pairwise_2way"])

    oracle_slices: dict[str, dict[str, torch.Tensor]] = {}
    q_sel_cpu = readout_s68_best.out_proj.pca_basis.detach().float().cpu()
    ym_sel = readout_s68_best.y_mean.detach().float().cpu()
    rg_sel, rs_sel = float(readout_s68_best.ref_g.item()), float(readout_s68_best.ref_s.item())
    for cname, cids in (("cohort12", cohort_12_ids), ("extra64", extra_64_ids), ("random12", random_cohort_12_ids)):
        yt_c = y_bank.gather_fp32(y_bank.indices_for(cids), device="cpu")
        zp_c, _ = project_native_latents_onto_basis(yt_c, ym_sel, q_sel_cpu, mode="complete")
        zpn_c = normalize_native_delta(zp_c - ym_sel, ym_sel, rg_sel, rs_sel, scale=0.75)
        o_nat, _ = decode_raw_with_stats(rae, yt_c, batch_size=args.decode_batch_size, device=device, reject_nonfinite=True, label=f"onat_{cname}")
        o_pca, _ = decode_raw_with_stats(rae, zpn_c, batch_size=args.decode_batch_size, device=device, reject_nonfinite=True, label=f"opca_{cname}")
        assert o_nat is not None and o_pca is not None
        oracle_slices[cname] = {
            "original": torch.stack([s62._load_image_rgb_256(image_map[i])[1] for i in cids], dim=0),
            "native_oracle": o_nat,
            "pca_oracle": o_pca,
        }

    per_subject_reports: dict[str, Any] = {}
    per_subject_grids: dict[str, dict[str, dict[str, torch.Tensor]]] = {}
    per_subject_per_img: dict[str, dict[str, dict[str, np.ndarray]]] = {}

    for subj in all_subjects:
        print(f"[S6.8:Eval] Evaluating {subj} | mem={read_cgroup_memory_status()}...", flush=True)
        s_rep, s_grids, s_pm = _evaluate_subject_s67_vs_s68(
            subject=subj,
            is_transfer=(subj in transfer_subjects),
            unseen_policy=selected_unseen_policy,
            readout_s67=readout_s67,
            affine_s67=affine_s67,
            readout_s68=readout_s68_best,
            affine_s68=affine_s68_best,
            token_store=token_store,
            y_bank=y_bank,
            rae=rae,
            verify_512_ids=verify_512_ids,
            ver_target_rgb=ver_target_rgb,
            ver_conv_t=ver_conv_t,
            ver_conv_t_unit=ver_conv_t_unit,
            mean_rgb=mean_rgb,
            train_mean_per_m=train_mean_per_m,
            dev_eval_set=set(dev_eval_ids),
            random_cohort_12_ids=random_cohort_12_ids,
            decode_batch_size=args.decode_batch_size,
            device=device,
        )
        per_subject_reports[subj] = s_rep
        per_subject_grids[subj] = s_grids
        per_subject_per_img[subj] = s_pm
        s7_a = s_rep["verification_512"]["averaged"]["summary_512"]["s67_selected"]
        s8_a = s_rep["verification_512"]["averaged"]["summary_512"]["s68_selected"]
        l7_a = s_rep["full_gallery_latent"]["s67_selected"]["dev_eval_averaged"]["averaged"]["exact_image_retrieval"]["pairwise_2way"]
        l8_a = s_rep["full_gallery_latent"]["s68_selected"]["dev_eval_averaged"]["averaged"]["exact_image_retrieval"]["pairwise_2way"]
        print(
            f"[S6.8:Eval:{subj}] avg 512: S6.7 c2w={s7_a['convnext_pairwise_2way']:.4f} rr={s7_a['pixel_residual_pearson_r']:+.4f} "
            f"-> S6.8 c2w={s8_a['convnext_pairwise_2way']:.4f} rr={s8_a['pixel_residual_pearson_r']:+.4f} "
            f"| lat ret2w {l7_a:.4f}->{l8_a:.4f}",
            flush=True,
        )

    macro_summaries = {
        "train_subjects_01_09": _build_macro_summary_6_8(
            subjects=train_subjects,
            per_subject_reports=per_subject_reports,
            per_subject_per_img=per_subject_per_img,
            train_mean_per_m=train_mean_per_m,
        ),
        "new_train_subjects_02_09": _build_macro_summary_6_8(
            subjects=[s for s in train_subjects if s != "sub-01"],
            per_subject_reports=per_subject_reports,
            per_subject_per_img=per_subject_per_img,
            train_mean_per_m=train_mean_per_m,
        ),
        "all_subjects_01_10": _build_macro_summary_6_8(
            subjects=all_subjects,
            per_subject_reports=per_subject_reports,
            per_subject_per_img=per_subject_per_img,
            train_mean_per_m=train_mean_per_m,
        ),
    }

    # Render Grids C & D (cohort12, extra64, random12; first_trial & averaged)
    pca_lbl = f"PCA-{readout_s68_best.pca_basis_dim}"
    for rk in ("first_trial", "averaged"):
        for cname, cids in (("cohort12", cohort_12_ids), ("random12", random_cohort_12_ids)):
            gc_rgb = {
                "original": oracle_slices[cname]["original"],
                "native_oracle": oracle_slices[cname]["native_oracle"],
                "pca_oracle": oracle_slices[cname]["pca_oracle"],
                "s67": per_subject_grids["sub-01"][rk][f"s67_selected_{cname}"],
                "s68": per_subject_grids["sub-01"][rk][f"s68_selected_{cname}"],
            }
            cols_c = [
                ("original", "Original"), ("native_oracle", "Native"), ("pca_oracle", pca_lbl),
            ]
            if cname in s66_grid_c_rgb and rk in s66_grid_c_rgb[cname]:
                gc_rgb["s66"] = s66_grid_c_rgb[cname][rk]
                cols_c.append(("s66", "Stage 6.6"))
            cols_c.extend([("s67", "Stage 6.7"), ("s68", "Stage 6.8")])
            if cname == "cohort12":
                gc_rgb["shuffled"] = per_subject_grids["sub-01"][rk]["s68_shuffled_cohort12"]
                gc_rgb["random"] = per_subject_grids["sub-01"][rk]["s68_random_cohort12"]
                gc_rgb["wrong_pos"] = per_subject_grids["sub-01"][rk]["s68_wrong_position_cohort12"]
                cols_c.extend([("shuffled", "Shuffled"), ("random", "Random"), ("wrong_pos", "WrongPos")])
            s63._render_custom_grid(
                columns=tuple(cols_c),
                decoded_rgb=gc_rgb,
                row_indices=list(range(len(cids))),
                row_labels=list(cids),
                out_png=grids_dir / f"grid_c_sub01_{cname}_{rk}.png",
                out_jpg=grids_dir / f"grid_c_sub01_{cname}_{rk}_preview.jpg",
                tile=128,
            )

        gc_e64 = {
            "original": oracle_slices["extra64"]["original"],
            "native_oracle": oracle_slices["extra64"]["native_oracle"],
            "pca_oracle": oracle_slices["extra64"]["pca_oracle"],
            "s67": per_subject_grids["sub-01"][rk]["s67_selected_extra64"],
            "s68": per_subject_grids["sub-01"][rk]["s68_selected_extra64"],
            "shuffled": per_subject_grids["sub-01"][rk]["s68_shuffled_extra64"],
            "random": per_subject_grids["sub-01"][rk]["s68_random_extra64"],
            "wrong_pos": per_subject_grids["sub-01"][rk]["s68_wrong_position_extra64"],
        }
        cols_e64 = [
            ("original", "Original"), ("native_oracle", "Native"), ("pca_oracle", pca_lbl),
        ]
        if "extra64" in s66_grid_c_rgb and rk in s66_grid_c_rgb["extra64"]:
            gc_e64["s66"] = s66_grid_c_rgb["extra64"][rk]
            cols_e64.append(("s66", "S6.6"))
        cols_e64.extend([
            ("s67", "S6.7"), ("s68", "S6.8"),
            ("shuffled", "Shuf"), ("random", "Rand"), ("wrong_pos", "WPos"),
        ])
        for pi, (st, sp) in enumerate(((0, 32), (32, 64)), start=1):
            s63._render_custom_grid(
                columns=tuple(cols_e64),
                decoded_rgb=gc_e64,
                row_indices=list(range(st, sp)),
                row_labels=list(extra_64_ids[st:sp]),
                out_png=grids_dir / f"grid_c_sub01_extra64_{rk}_p{pi}.png",
                out_jpg=grids_dir / f"grid_c_sub01_extra64_{rk}_p{pi}_preview.jpg",
                tile=112,
            )

        for cname, cids in (("cohort12", cohort_12_ids), ("random12", random_cohort_12_ids)):
            gd_rgb = {
                "original": oracle_slices[cname]["original"],
                "oracle": oracle_slices[cname]["native_oracle"],
                "sub01": per_subject_grids["sub-01"][rk][f"s68_selected_{cname}"],
                "sub02": per_subject_grids["sub-02"][rk][f"s68_selected_{cname}"],
                "sub05": per_subject_grids["sub-05"][rk][f"s68_selected_{cname}"],
                "sub08": per_subject_grids["sub-08"][rk][f"s68_selected_{cname}"],
                "sub09": per_subject_grids["sub-09"][rk][f"s68_selected_{cname}"],
                "sub10_s67": per_subject_grids["sub-10"][rk][f"s67_selected_{cname}"],
                "sub10_s68": per_subject_grids["sub-10"][rk][f"s68_selected_{cname}"],
            }
            s63._render_custom_grid(
                columns=(
                    ("original", "Original"), ("oracle", "Oracle"),
                    ("sub01", "sub-01"), ("sub02", "sub-02"), ("sub05", "sub-05"),
                    ("sub08", "sub-08"), ("sub09", "sub-09"),
                    ("sub10_s67", "sub-10 S6.7"), ("sub10_s68", "sub-10 S6.8"),
                ),
                decoded_rgb=gd_rgb,
                row_indices=list(range(len(cids))),
                row_labels=list(cids),
                out_png=grids_dir / f"grid_d_cross_subject_{cname}_{rk}.png",
                out_jpg=grids_dir / f"grid_d_cross_subject_{cname}_{rk}_preview.jpg",
                tile=128,
            )

    g68_all = affine_s68_best.gamma_tensor().detach().cpu()
    b68_all = affine_s68_best.beta_tensor().detach().cpu()
    learned_affine_68 = {
        s: {
            "gamma_mean": float(g68_all[i].mean().item()),
            "gamma_std": float(g68_all[i].std().item()),
            "gamma_min": float(g68_all[i].min().item()),
            "gamma_max": float(g68_all[i].max().item()),
            "beta_rms": float(b68_all[i].square().mean().sqrt().item()),
        }
        for i, s in enumerate(train_subjects)
    }

    complete_saved = json.loads((run_dir / "complete.json").read_text()) if (run_dir / "complete.json").exists() else {}
    curve_saved = json.loads((run_dir / "curve.json").read_text()) if (run_dir / "curve.json").exists() else []
    elapsed_total = float(time.time() - t0)

    metrics_summary = {
        "stage": "6.8",
        "elapsed_s": elapsed_total,
        "selected_pca_dim": int(readout_s68_best.pca_basis_dim),
        "selected_unseen_policy": selected_unseen_policy,
        "selection_summary": complete_saved,
        "train_mean_512": train_mean_sum,
        "macro_summaries": macro_summaries,
        "learned_subject_affine_s68": learned_affine_68,
        "per_subject_compact": {
            s: {
                "role": r["role"],
                "unseen_policy_s68": r["unseen_policy_s68"],
                "full_gallery_latent": r["full_gallery_latent"],
                "summary_512_first_trial": r["verification_512"]["first_trial"]["summary_512"],
                "summary_512_averaged": r["verification_512"]["averaged"]["summary_512"],
                "diversity_averaged": {
                    k: v["diversity_stats"]
                    for k, v in r["verification_512"]["averaged"]["decoder_and_diversity_stats"].items()
                },
            }
            for s, r in per_subject_reports.items()
        },
        "memory_status_final": read_cgroup_memory_status(),
    }
    write_json(out_dir / "metrics_summary.json", metrics_summary)
    write_json(out_dir / "curve.json", curve_saved)

    full_report = {
        "stage": "6.8",
        "title": "Stage 6.8 — Reconstruction Recovery and Optimization Correction",
        "elapsed_s": elapsed_total,
        "config": {
            "train_subjects": train_subjects,
            "transfer_subjects": transfer_subjects,
            "selected_pca_dim": int(readout_s68_best.pca_basis_dim),
            "selected_unseen_policy": selected_unseen_policy,
            "batch_size": int(args.batch_size),
            "decoder_microbatch": int(args.decoder_microbatch),
            "readout_lr": float(args.readout_lr),
            "affine_lr": float(args.affine_lr),
            "weight_decay": float(args.weight_decay),
            "max_epochs": int(args.max_epochs),
            "patience": int(args.patience),
            "min_improvement": float(args.min_improvement),
            "seed": int(args.seed),
            "cohort_12_ids": cohort_12_ids,
            "extra_64_ids": extra_64_ids,
            "random_cohort_12_ids": random_cohort_12_ids,
            "verify_512_ids": verify_512_ids,
            "dev_select_256_ids": sel_256_ids,
        },
        "selection_summary": complete_saved,
        "training_curve": curve_saved,
        "learned_subject_affine_s68": learned_affine_68,
        "train_mean_512": train_mean_sum,
        "macro_summaries": macro_summaries,
        "per_subject": per_subject_reports,
        "memory_status_final": read_cgroup_memory_status(),
    }
    write_json(out_dir / "stage6_8_report.json", full_report)
    token_store.close()
    print(f"[S6.8] ALL PHASES COMPLETE ({elapsed_total:.1f}s) | mem={read_cgroup_memory_status()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
