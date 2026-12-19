"""Stage 7.1 — Unified DINOv2-Base Multi-Subject Reconstruction Pipeline Primitives.

Consolidates:
  - Phase A: Training-derived uncapped amplitude calibration, cached train_fit mean RGB
    for exact residual pixel/luma/edge correlations, explicit separation of
    `decoded_output_permutation` vs `shuffled_eeg_input`, multi-seed stimulus-clustered
    paired bootstrap CIs, and reusable GPU ConvNeXt evaluator.
  - Phase B: Native-consistent Base-only target bank (`RecoveryRAE("base")` L02, L06,
    and native `stat.pt`-normalized L12 decomposition).
  - Phase C: `UnifiedBaseDualHead` (shared single-query 8-head `AttentivePool` with
    asymmetric `ClipLoss` retrieval head, `CanonicalDINOLoss` regression head, and
    optional L02 appearance head), `MultiSubjectUniqueStimulusBatchSampler` (strictly
    unique stimuli across all subjects in every logical batch of 256), gradient-balance
    diagnostics, and frozen-vs-live UBM equivalence verification.
  - Phase D: Prediction-aware global-to-spatial `Base L12` mapper with image-grouped
    cross-fitting and exact `[B, 768, 16, 16]` native latent reconstruction.
"""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file as load_safetensors_pt
from safetensors.torch import save_file as save_safetensors_pt

from mindseye.cache import atomic_path, digest, sha256_file, write_json
from mindseye.models.reconstruction_first import decompose as decompose_2d_spatial
from mindseye.stage5_eval import _ranks_from_scores, _score_matrix
from mindseye.stage5_ubm import AttentivePool
from mindseye.stage6_2_rae import (
    SubjectAffineTokenNorm,
    build_rotating_epoch_trial_schedule,
    derange_by_image_id,
    deterministic_seed,
    per_image_pairwise_two_way,
    reshape_ubm_tokens,
    stimulus_clustered_paired_bootstrap_ci,
)
from mindseye.stage6_1_dino import partition_development_images_disjoint
from mindseye.stage7_05_dit import SharedAttentiveDualHead, compute_effective_rank
from mindseye.stage7_predictability import (
    RIDGE_ALPHAS,
    SVDRidgeDesign,
    build_image_grouped_folds,
    cross_fit_oof_ridge,
    fit_predict_svd_ridge_multi_alpha,
)
from mindseye.stage7_targets import (
    _load_rgb_batch,
    decompose_dino_patches,
    enforce_zero_spatial_mean,
    pool_spatial_residuals,
    upsample_spatial_grid_tokens,
)

STAGE7_1_SEEDS: tuple[int, ...] = (20260705, 20260706, 20260707)
STAGE7_1_STRENGTHS: tuple[float, ...] = (0.0, 0.05, 0.10, 0.20)
STAGE7_1_SCALE_MULTIPLIERS: tuple[float, ...] = (0.50, 0.75, 1.00)
STAGE7_1_PILOT_SUBJECTS: tuple[str, ...] = ("sub-01", "sub-05", "sub-08")
STAGE7_1_TRAIN_SUBJECTS: tuple[str, ...] = tuple(f"sub-{i:02d}" for i in range(1, 10))
STAGE7_1_TRANSFER_SUBJECTS: tuple[str, ...] = ("sub-10",)


# ---------------------------------------------------------------------------
# Split / cohort helpers, digest resume, checkpoint selection, small utilities
# ---------------------------------------------------------------------------


def reconstruct_canonical_stage71_splits(
    sub01_s5_neuro_cache_json: Path,
    *,
    split_seed: int = 20260501,
) -> dict[str, Any]:
    """Reconstruct canonical Stage 7.1 image partitions from sub-01 Stage 5 neuro-cache meta."""
    meta = json.loads(Path(sub01_s5_neuro_cache_json).read_text(encoding="utf-8"))
    train_ids = [str(r["image_id"]) for r in meta["train_rows"]]
    val_holdout_ids = sorted({str(r["image_id"]) for r in meta["val_holdout_rows"]})
    val_multirep_ids = sorted({str(r["image_id"]) for r in meta["val_multirep_rows"]})
    dev_eval_ids = sorted(set(val_holdout_ids) | set(val_multirep_ids))
    splits = partition_development_images_disjoint(
        train_ids,
        select_fraction=0.10,
        calib_fraction=0.10,
        seed=int(split_seed),
        forbidden_eval_ids=dev_eval_ids,
    )
    train_fit_ids = sorted(splits["train_fit_image_ids"])
    dev_select_ids = sorted(splits["dev_select_image_ids"])
    dev_calib_ids = sorted(splits["dev_calib_image_ids"])
    return {
        "train_fit_ids": train_fit_ids,
        "dev_select_ids": dev_select_ids,
        "dev_calib_ids": dev_calib_ids,
        "dev_eval_ids": list(dev_eval_ids),
        "val_holdout_ids": list(val_holdout_ids),
        "split_seed": int(split_seed),
        "digests": {
            "train_fit": digest(train_fit_ids),
            "dev_select": digest(dev_select_ids),
            "dev_calib": digest(dev_calib_ids),
            "dev_eval": digest(dev_eval_ids),
            "val_holdout": digest(val_holdout_ids),
        },
        "counts": {
            "train_fit": len(train_fit_ids),
            "dev_select": len(dev_select_ids),
            "dev_calib": len(dev_calib_ids),
            "dev_eval": len(dev_eval_ids),
            "val_holdout": len(val_holdout_ids),
        },
    }


def build_stage68_verify_512_ids(
    *,
    cohort_json: Path,
    sub01_s5_neuro_cache_json: Path,
    split_seed: int = 20260501,
) -> dict[str, Any]:
    """Exact Stage 6.8 verify_512 / cohort / sel_256 recipe (ordered lists + digests)."""
    meta = json.loads(Path(sub01_s5_neuro_cache_json).read_text(encoding="utf-8"))
    audit = json.loads(Path(cohort_json).read_text(encoding="utf-8"))
    cohort_12_ids = [str(i) for i in audit["cohort_image_ids"]]
    val_h = [str(r["image_id"]) for r in meta["val_holdout_rows"]]
    val_m = [str(r["image_id"]) for r in meta["val_multirep_rows"]]
    shared_val_s1 = sorted(set(val_h) & set(val_m))

    pool_after_12 = [i for i in shared_val_s1 if i not in set(cohort_12_ids)]
    rng_64 = np.random.default_rng(int(split_seed))
    extra_64_ids = [
        pool_after_12[i]
        for i in sorted(rng_64.choice(len(pool_after_12), size=64, replace=False).tolist())
    ]
    existing_76_ids = list(cohort_12_ids) + list(extra_64_ids)
    pool_after_76 = [i for i in shared_val_s1 if i not in set(existing_76_ids)]
    rng_436 = np.random.default_rng(
        deterministic_seed("stage6_3_extra_436", base_seed=int(split_seed))
    )
    extra_436_ids = [
        pool_after_76[i]
        for i in sorted(rng_436.choice(len(pool_after_76), size=436, replace=False).tolist())
    ]
    verify_512_ids = list(existing_76_ids) + list(extra_436_ids)
    assert len(verify_512_ids) == 512 and len(set(verify_512_ids)) == 512

    rem_eval = [i for i in verify_512_ids if i not in set(existing_76_ids)]
    rng_r12 = np.random.default_rng(20260608)
    random_cohort_12_ids = [
        rem_eval[int(k)]
        for k in sorted(rng_r12.choice(len(rem_eval), size=12, replace=False).tolist())
    ]

    splits = reconstruct_canonical_stage71_splits(
        Path(sub01_s5_neuro_cache_json), split_seed=int(split_seed)
    )
    dev_select_ids = list(splits["dev_select_ids"])
    rng_sel256 = np.random.default_rng(
        deterministic_seed("stage6_5_dev_select_256", base_seed=int(split_seed))
    )
    sel_256_ids = [
        dev_select_ids[i]
        for i in sorted(rng_sel256.choice(len(dev_select_ids), size=256, replace=False).tolist())
    ]

    return {
        "cohort_12_ids": list(cohort_12_ids),
        "extra_64_ids": list(extra_64_ids),
        "existing_76_ids": list(existing_76_ids),
        "extra_436_ids": list(extra_436_ids),
        "verify_512_ids": list(verify_512_ids),
        "random_cohort_12_ids": list(random_cohort_12_ids),
        "sel_256_ids": list(sel_256_ids),
        "shared_val_s1": list(shared_val_s1),
        "split_seed": int(split_seed),
        "digests": {
            "cohort_12": digest(cohort_12_ids),
            "extra_64": digest(extra_64_ids),
            "existing_76": digest(existing_76_ids),
            "extra_436": digest(extra_436_ids),
            "verify_512": digest(verify_512_ids),
            "random_cohort_12": digest(random_cohort_12_ids),
            "sel_256": digest(sel_256_ids),
        },
        "counts": {
            "cohort_12": len(cohort_12_ids),
            "extra_64": len(extra_64_ids),
            "existing_76": len(existing_76_ids),
            "extra_436": len(extra_436_ids),
            "verify_512": len(verify_512_ids),
            "random_cohort_12": len(random_cohort_12_ids),
            "sel_256": len(sel_256_ids),
        },
    }


def partition_mapper_holdout_ids(
    train_fit_ids: Sequence[str],
    *,
    holdout_fraction: float = 0.20,
    seed: int = 33,
) -> dict[str, Any]:
    """Deterministic 80/20 image-ID split of train_fit into readout_train vs mapper_holdout."""
    if not (0.0 < float(holdout_fraction) < 1.0):
        raise ValueError(f"holdout_fraction must be in (0, 1), got {holdout_fraction}")
    ordered = sorted({str(i) for i in train_fit_ids})
    n = len(ordered)
    if n < 2:
        raise ValueError(f"Need at least 2 unique train_fit IDs, got {n}")
    n_holdout = max(1, int(round(n * float(holdout_fraction))))
    if n_holdout >= n:
        n_holdout = n - 1
    rng = np.random.default_rng(
        deterministic_seed("stage7_1_mapper_holdout", base_seed=int(seed))
    )
    pick = sorted(rng.choice(n, size=n_holdout, replace=False).tolist())
    holdout_set = {ordered[i] for i in pick}
    mapper_holdout_ids = [ordered[i] for i in pick]
    readout_train_ids = [i for i in ordered if i not in holdout_set]
    return {
        "readout_train_ids": readout_train_ids,
        "mapper_holdout_ids": mapper_holdout_ids,
        "holdout_fraction": float(holdout_fraction),
        "seed": int(seed),
        "digests": {
            "readout_train": digest(readout_train_ids),
            "mapper_holdout": digest(mapper_holdout_ids),
        },
        "counts": {
            "readout_train": len(readout_train_ids),
            "mapper_holdout": len(mapper_holdout_ids),
        },
    }


def config_digest(payload: Mapping[str, Any] | Any) -> str:
    """Full SHA-256 hex digest of a canonical JSON payload (not truncated)."""
    return digest(payload)


def load_digest_checkpoint(path: Path | str, expected_digest: str) -> dict[str, Any] | None:
    """Load a JSON checkpoint only when its stored `config_digest` matches `expected_digest`."""
    p = Path(path)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if data.get("config_digest") == expected_digest:
            return data
    except Exception:
        return None
    return None


def save_digest_checkpoint(
    path: Path | str,
    expected_digest: str,
    payload: Mapping[str, Any],
) -> None:
    """Atomically write a JSON checkpoint stamped with `config_digest=expected_digest`."""
    out = dict(payload)
    out["config_digest"] = str(expected_digest)
    write_json(Path(path), out)


def select_posthoc_guarded_checkpoint(
    history_rows: Sequence[Mapping[str, Any]],
    *,
    ret_key: str = "dev_select_single_std_pairwise_2way",
    rec_key: str = "dev_select_single_native_centered_cosine",
    guard: float = 0.02,
) -> dict[str, Any]:
    """Post-hoc guarded selection: among rows within `guard` of best retrieval, maximize recovery.

    Returns `selected_row` and `best_retrieval_row` separately (dicts copied from history).
    """
    if not history_rows:
        raise ValueError("history_rows must be non-empty")
    rows = [dict(r) for r in history_rows]
    for r in rows:
        if ret_key not in r or rec_key not in r:
            raise KeyError(f"history row missing required keys {ret_key!r} / {rec_key!r}: {r!r}")
    best_retrieval_row = max(rows, key=lambda r: float(r[ret_key]))
    best_ret = float(best_retrieval_row[ret_key])
    eligible = [r for r in rows if float(r[ret_key]) >= best_ret - float(guard)]
    selected_row = max(eligible, key=lambda r: float(r[rec_key]))
    return {
        "selected_row": selected_row,
        "best_retrieval_row": best_retrieval_row,
        "best_retrieval": best_ret,
        "guard": float(guard),
        "n_eligible": len(eligible),
        "ret_key": ret_key,
        "rec_key": rec_key,
    }


def assert_recomposition_parity(
    global_native: torch.Tensor,
    spatial_4x4: torch.Tensor,
    pos_mean: torch.Tensor,
    z_native: torch.Tensor,
    *,
    atol: float = 1e-4,
) -> None:
    """Assert `reconstruct_native_base_latent(global, spatial4, pos_mean)` matches `z_native`."""
    z_hat = reconstruct_native_base_latent(
        global_native.float(),
        spatial_4x4.float(),
        pos_mean.float(),
        global_scale=1.0,
        spatial_scale=1.0,
    )
    z_ref = z_native.detach().float().cpu()
    z_hat_c = z_hat.detach().float().cpu()
    if z_hat_c.shape != z_ref.shape:
        raise AssertionError(
            f"Recomposition shape mismatch: got {tuple(z_hat_c.shape)}, expected {tuple(z_ref.shape)}"
        )
    if not torch.allclose(z_hat_c, z_ref, atol=float(atol), rtol=0.0):
        max_err = float((z_hat_c - z_ref).abs().max().item())
        raise AssertionError(f"Recomposition parity failed: max_abs_err={max_err} > atol={atol}")


def freeze_module(module: nn.Module) -> nn.Module:
    """Set `eval()` and disable gradients on all parameters; returns the same module."""
    module.eval()
    for p in module.parameters():
        p.requires_grad_(False)
    return module


def count_trainable(module: nn.Module) -> int:
    """Count parameters with `requires_grad=True`."""
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))


# ---------------------------------------------------------------------------
# Phase A: Calibration, Train-Mean RGB, Decoded Scoring & Statistical Aggregation
# ---------------------------------------------------------------------------


def rms_distribution_stats(x: torch.Tensor) -> dict[str, float]:
    """Compute overall RMS and per-sample RMS quantiles with strict finiteness guard."""
    t = x.detach().float().cpu()
    if t.numel() == 0:
        raise ValueError("Cannot compute RMS stats on empty tensor")
    if not torch.isfinite(t).all():
        raise ValueError("Nonfinite values detected in RMS distribution computation")
    overall_rms = float(t.square().mean().sqrt().item())
    per_sample = t.flatten(1).square().mean(dim=1).sqrt().numpy().astype(np.float64)
    return {
        "overall_rms": overall_rms,
        "sample_rms_mean": float(np.mean(per_sample)),
        "sample_rms_std": float(np.std(per_sample, ddof=1)) if len(per_sample) > 1 else 0.0,
        "sample_rms_min": float(np.min(per_sample)),
        "sample_rms_p10": float(np.percentile(per_sample, 10)),
        "sample_rms_p50": float(np.percentile(per_sample, 50)),
        "sample_rms_p90": float(np.percentile(per_sample, 90)),
        "sample_rms_max": float(np.max(per_sample)),
    }


def fit_amplitude_scales_from_oof(
    global_target_train: torch.Tensor,
    global_pred_oof: torch.Tensor,
    spatial_target_train: torch.Tensor,
    spatial_pred_oof: torch.Tensor,
    *,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Compute uncapped train-derived global and spatial RMS amplitude scales independently.

        global_scale  = rms(global_target_train)  / rms(global_pred_oof)
        spatial_scale = rms(spatial_target_train) / rms(spatial_pred_oof)

    Protects against zero division and nonfinite tensors; records full RMS distributions.
    """
    gt_g_stats = rms_distribution_stats(global_target_train)
    pr_g_stats = rms_distribution_stats(global_pred_oof)
    gt_s_stats = rms_distribution_stats(spatial_target_train)
    pr_s_stats = rms_distribution_stats(spatial_pred_oof)

    if pr_g_stats["overall_rms"] <= eps:
        raise ValueError(f"Global OOF prediction RMS too small/zero: {pr_g_stats['overall_rms']}")
    if pr_s_stats["overall_rms"] <= eps:
        raise ValueError(f"Spatial OOF prediction RMS too small/zero: {pr_s_stats['overall_rms']}")

    g_scale = float(gt_g_stats["overall_rms"] / max(pr_g_stats["overall_rms"], eps))
    s_scale = float(gt_s_stats["overall_rms"] / max(pr_s_stats["overall_rms"], eps))
    if not (math.isfinite(g_scale) and math.isfinite(s_scale)):
        raise ValueError(f"Nonfinite amplitude scale computed: global={g_scale}, spatial={s_scale}")

    return {
        "global_scale_uncapped": g_scale,
        "spatial_scale_uncapped": s_scale,
        "global_target_rms": gt_g_stats,
        "global_pred_oof_rms": pr_g_stats,
        "spatial_target_rms": gt_s_stats,
        "spatial_pred_oof_rms": pr_s_stats,
    }


def reconstruct_native_base_latent(
    global_native: torch.Tensor,
    spatial_4x4: torch.Tensor,
    train_position_mean: torch.Tensor,
    *,
    global_scale: float = 1.0,
    spatial_scale: float = 1.0,
) -> torch.Tensor:
    """Reconstruct native Base L12 latent `[B, 768, 16, 16]` per Stage 7.1 §D3.

        spatial_4x4   = spatial_4x4 - spatial_4x4.mean(dim=1, keepdim=True)
        spatial_16x16 = upsample_spatial_grid_tokens(spatial_4x4, 16)
        z_tok = train_position_mean + global_scale * global_native[:, None, :]
                                    + spatial_scale * spatial_16x16
        z_4d  = z_tok.transpose(1, 2).reshape(B, 768, 16, 16)
    """
    if global_native.ndim != 2:
        raise ValueError(f"Expected global_native [B, D], got {tuple(global_native.shape)}")
    if spatial_4x4.ndim != 3 or spatial_4x4.shape[1] != 16:
        raise ValueError(f"Expected spatial_4x4 [B, 16, D], got {tuple(spatial_4x4.shape)}")
    if train_position_mean.shape != (256, global_native.shape[1]):
        raise ValueError(
            f"Expected train_position_mean [256, {global_native.shape[1]}], got {tuple(train_position_mean.shape)}"
        )
    if not (math.isfinite(global_scale) and math.isfinite(spatial_scale)):
        raise ValueError(f"Nonfinite scale factors: global={global_scale}, spatial={spatial_scale}")

    g = global_native.float()
    s4 = spatial_4x4.float()
    s4 = s4 - s4.mean(dim=1, keepdim=True)
    s16 = upsample_spatial_grid_tokens(s4, target_grid_size=16)  # [B, 256, D]
    pos_mu = train_position_mean.to(device=g.device, dtype=torch.float32).unsqueeze(0)
    z_tok = pos_mu + float(global_scale) * g[:, None, :] + float(spatial_scale) * s16
    if not torch.isfinite(z_tok).all():
        raise ValueError("Nonfinite values in reconstructed native Base latent")
    b, _, d = z_tok.shape
    return z_tok.transpose(1, 2).contiguous().view(b, d, 16, 16)


def compute_or_load_train_mean_rgb(
    unique_train_ids: Sequence[str],
    image_paths: Mapping[str, str | Path],
    cache_dir: Path,
    *,
    split_digest: str,
    batch_size: int = 128,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute once (and cache atomically) the `[1, 3, 256, 256]` float32 mean RGB image over
    unique `train_fit` stimuli using bicubic 256×256 resizing in `[0, 1]`."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    st_path = cache_dir / "train_fit_mean_rgb_256.safetensors"
    meta_path = cache_dir / "train_fit_mean_rgb_256.json"
    ordered_ids = sorted(set(str(i) for i in unique_train_ids))
    ids_digest = digest(ordered_ids)
    expected_fp = {
        "schema": "stage7_1_train_mean_rgb_v1",
        "split_digest": str(split_digest),
        "train_fit_ids_digest": ids_digest,
        "n_unique_images": len(ordered_ids),
        "resize_mode": "bicubic_256_clamp01",
    }

    if st_path.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            meta.get("fingerprint") == expected_fp
            and meta.get("safetensors_sha256") == sha256_file(st_path)
        ):
            t = load_safetensors_pt(str(st_path), device="cpu")["train_mean_rgb_256"].float()
            if tuple(t.shape) == (1, 3, 256, 256) and torch.isfinite(t).all():
                return t, meta

    acc = torch.zeros((3, 256, 256), dtype=torch.float64)
    n = len(ordered_ids)
    if n < 1:
        raise ValueError("unique_train_ids must be non-empty")
    for start in range(0, n, int(batch_size)):
        end = min(start + int(batch_size), n)
        paths = [Path(image_paths[iid]) for iid in ordered_ids[start:end]]
        rgb = _load_rgb_batch(paths).float()
        rgb256 = F.interpolate(rgb, size=(256, 256), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        acc += rgb256.to(dtype=torch.float64).sum(dim=0)

    mean_img = (acc / float(n)).to(dtype=torch.float32).unsqueeze(0).contiguous()  # [1, 3, 256, 256]
    with atomic_path(st_path) as tmp:
        save_safetensors_pt({"train_mean_rgb_256": mean_img}, str(tmp))
    meta = {
        "fingerprint": expected_fp,
        "safetensors_sha256": sha256_file(st_path),
        "path": str(st_path),
        "channel_means": [float(mean_img[0, c].mean().item()) for c in range(3)],
    }
    write_json(meta_path, meta)
    return mean_img, meta


class ConvNeXtEvaluator:
    """Reusable frozen ImageNet ConvNeXt-Base evaluator (loaded once, tensor-native)."""

    def __init__(self, device: torch.device | str = "cuda", batch_size: int = 64) -> None:
        from torchvision.models import ConvNeXt_Base_Weights, convnext_base

        self.device = torch.device(device)
        self.batch_size = int(batch_size)
        weights = ConvNeXt_Base_Weights.IMAGENET1K_V1
        self.preprocess = weights.transforms()
        self.model = convnext_base(weights=weights).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.inference_mode()
    def encode_rgb_tensors(self, rgb_01: torch.Tensor) -> torch.Tensor:
        """Encode `[N, 3, H, W]` float tensors in `[0, 1]` -> `[N, 1024]` CPU float32 features."""
        if rgb_01.ndim != 4 or rgb_01.shape[1] != 3:
            raise ValueError(f"Expected [N, 3, H, W], got {tuple(rgb_01.shape)}")
        n = int(rgb_01.shape[0])
        feats: list[torch.Tensor] = []
        for start in range(0, n, self.batch_size):
            end = min(start + self.batch_size, n)
            batch = rgb_01[start:end].to(device=self.device, dtype=torch.float32).clamp(0.0, 1.0)
            x = self.preprocess(batch)
            f = self.model.avgpool(self.model.features(x)).flatten(1).float().cpu()
            feats.append(f)
        return torch.cat(feats, dim=0)


def _rgb_to_luma(rgb: torch.Tensor) -> torch.Tensor:
    return (
        0.2989 * rgb[:, 0:1] + 0.5870 * rgb[:, 1:2] + 0.1140 * rgb[:, 2:3]
    )


def _edge_magnitude(rgb: torch.Tensor) -> torch.Tensor:
    y = _rgb_to_luma(rgb)
    dx = F.pad(y.diff(dim=-1), (0, 1))
    dy = F.pad(y.diff(dim=-2), (0, 0, 0, 1))
    return torch.hypot(dx, dy)


def _per_image_ssim(x: torch.Tensor, y: torch.Tensor) -> np.ndarray:
    c1, c2 = 0.01**2, 0.03**2
    mx = F.avg_pool2d(x, 11, 1, 5)
    my = F.avg_pool2d(y, 11, 1, 5)
    vx = F.avg_pool2d(x * x, 11, 1, 5) - mx * mx
    vy = F.avg_pool2d(y * y, 11, 1, 5) - my * my
    vxy = F.avg_pool2d(x * y, 11, 1, 5) - mx * my
    s = ((2.0 * mx * my + c1) * (2.0 * vxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2) + 1e-8)
    return s.mean(dim=(1, 2, 3)).cpu().numpy().astype(np.float64)


def _per_image_4x4_residual_cos(
    pred_01: torch.Tensor,
    gt_01: torch.Tensor,
    train_mean_rgb: torch.Tensor,
    *,
    kind: str,
) -> np.ndarray:
    """Exact Stage 3f/6.x 4×4 residual cosine using cached `train_fit` mean RGB."""
    if kind == "luma":
        transform = _rgb_to_luma
    elif kind == "edge":
        transform = _edge_magnitude
    else:
        raise ValueError(f"Unknown kind={kind!r}")
    p, t, m = map(transform, (pred_01, gt_01, train_mean_rgb))
    a = F.adaptive_avg_pool2d(p, 4)
    b = F.adaptive_avg_pool2d(t, 4)
    mu = F.adaptive_avg_pool2d(m, 4)

    def _local(v: torch.Tensor) -> torch.Tensor:
        r = v - mu
        return decompose_2d_spatial(r - r[..., :1, :1])[1].flatten(1)

    return F.cosine_similarity(_local(a), _local(b), dim=1, eps=1e-8).cpu().numpy().astype(np.float64)


def score_decoded_images_stage71(
    decoded_01: torch.Tensor,
    gt_rgb_256: torch.Tensor,
    train_mean_rgb_256: torch.Tensor,
    gt_convnext: torch.Tensor,
    gt_image_ids: Sequence[str],
    convnext_eval: ConvNeXtEvaluator,
    *,
    n_perm_derangements: int = 5,
    perm_seed: int = 20260705,
) -> tuple[dict[str, float], dict[str, np.ndarray], torch.Tensor]:
    """Score decoded `[N, 3, 256, 256]` images with ALL Stage 7.1 Phase A fixes:
      - Residual pixel, 4×4 luma, and 4×4 edge correlations use cached `train_fit` mean RGB.
      - Explicitly reports `decoded_output_permutation_*` across multiple deterministic
        derangements (completely separate from `shuffled_eeg_input`).
      - Returns per-image arrays (`[N]`) for multi-seed within-stimulus averaging and
        stimulus-clustered paired bootstrap CIs.
    """
    dec = decoded_01.detach().float().cpu().clamp(0.0, 1.0)
    gt = gt_rgb_256.detach().float().cpu().clamp(0.0, 1.0)
    mu = train_mean_rgb_256.detach().float().cpu()
    if mu.ndim == 3:
        mu = mu.unsqueeze(0)
    if dec.shape != gt.shape or mu.shape != (1, 3, 256, 256):
        raise ValueError(f"Shape mismatch: dec={tuple(dec.shape)}, gt={tuple(gt.shape)}, mu={tuple(mu.shape)}")

    # 1. Pixel Pearson r (per image)
    p_flat = dec.flatten(1)
    g_flat = gt.flatten(1)
    p_c = p_flat - p_flat.mean(dim=1, keepdim=True)
    g_c = g_flat - g_flat.mean(dim=1, keepdim=True)
    px_r_arr = F.cosine_similarity(p_c, g_c, dim=1, eps=1e-8).numpy().astype(np.float64)

    # 2. Training-mean residual pixel Pearson r (per image)
    pr_flat = (dec - mu).flatten(1)
    gr_flat = (gt - mu).flatten(1)
    px_res_r_arr = F.cosine_similarity(pr_flat, gr_flat, dim=1, eps=1e-8).numpy().astype(np.float64)

    # 3. SSIM + 4x4 luma & edge residual cosine (all using cached train_fit mean RGB)
    ssim_arr = _per_image_ssim(dec, gt)
    luma_4x4_arr = _per_image_4x4_residual_cos(dec, gt, mu, kind="luma")
    edge_4x4_arr = _per_image_4x4_residual_cos(dec, gt, mu, kind="edge")

    # 4. Independent ConvNeXt-Base cosine & 2-way identification (per image)
    pred_cn = convnext_eval.encode_rgb_tensors(dec)
    gt_cn = gt_convnext.detach().float().cpu()
    p_u = F.normalize(pred_cn, dim=1)
    g_u = F.normalize(gt_cn, dim=1)
    sim = (p_u @ g_u.T).numpy().astype(np.float64)
    n = int(sim.shape[0])
    ccos_arr = np.diag(sim).copy()
    c2w_arr = per_image_pairwise_two_way(p_u.numpy(), g_u.numpy()).astype(np.float64)

    # 5. Separate `decoded_output_permutation` control across multiple deterministic derangements
    perm_c2w_means: list[float] = []
    mask = ~np.eye(n, dtype=bool)
    for d_idx in range(int(n_perm_derangements)):
        perm = derange_by_image_id(gt_image_ids, seed=int(perm_seed) + 1009 * d_idx)
        sim_p = sim[perm]
        diag_p = np.diag(sim_p)[:, None]
        perm_c2w_means.append(float((diag_p > sim_p)[mask].mean()))
    perm_mean = float(np.mean(perm_c2w_means))
    perm_std = float(np.std(perm_c2w_means, ddof=1)) if len(perm_c2w_means) > 1 else 0.0

    # 6. Visual diversity
    sim_pred = (p_u @ p_u.T).numpy().astype(np.float64)
    mean_pair_cos = float(sim_pred[mask].mean())
    px_std_across = float(dec.flatten(1).std(dim=0).mean().item())
    px_sm = F.interpolate(dec, size=(64, 64), mode="bilinear", align_corners=False).flatten(1)
    pdist = (torch.cdist(px_sm, px_sm, p=2.0) / math.sqrt(float(px_sm.shape[1]))).numpy()
    mean_pair_l2 = float(pdist[mask].mean())

    per_image = {
        "pixel_pearson_r": px_r_arr,
        "pixel_residual_pearson_r": px_res_r_arr,
        "ssim": ssim_arr,
        "luma_4x4_residual_cos": luma_4x4_arr,
        "edge_4x4_residual_cos": edge_4x4_arr,
        "convnext_cos": ccos_arr,
        "convnext_2way": c2w_arr,
    }
    summary = {
        "pixel_pearson_r": float(np.mean(px_r_arr)),
        "pixel_residual_pearson_r": float(np.mean(px_res_r_arr)),
        "ssim": float(np.mean(ssim_arr)),
        "luma_4x4_residual_cos": float(np.mean(luma_4x4_arr)),
        "edge_4x4_residual_cos": float(np.mean(edge_4x4_arr)),
        "convnext_cos": float(np.mean(ccos_arr)),
        "convnext_2way": float(np.mean(c2w_arr)),
        "decoded_output_permutation_convnext_2way_mean": perm_mean,
        "decoded_output_permutation_convnext_2way_std": perm_std,
        "decoded_output_permutation_delta_c2w": float(np.mean(c2w_arr) - perm_mean),
        "decoded_output_permutation_n_derangements": float(n_perm_derangements),
        "convnext_pairwise_cos_diversity": float(1.0 - mean_pair_cos),
        "convnext_mean_pairwise_cos": mean_pair_cos,
        "pixel_pairwise_rmse": mean_pair_l2,
        "pixel_across_image_std": px_std_across,
    }
    return summary, per_image, pred_cn


def aggregate_multiseed_per_stimulus(
    per_seed_arrays: Sequence[Mapping[str, np.ndarray]],
) -> dict[str, np.ndarray]:
    """Average per-stimulus metric arrays across diffusion seeds BEFORE subject macro or CIs."""
    if not per_seed_arrays:
        raise ValueError("per_seed_arrays must be non-empty")
    keys = list(per_seed_arrays[0].keys())
    out: dict[str, np.ndarray] = {}
    for k in keys:
        stacked = np.stack([np.asarray(d[k], dtype=np.float64) for d in per_seed_arrays], axis=0)
        out[k] = stacked.mean(axis=0)
    return out


def compute_multisubject_paired_cis(
    subjects: Sequence[str],
    per_subj_a: Mapping[str, Mapping[str, np.ndarray]],
    per_subj_b: Mapping[str, Mapping[str, np.ndarray]],
    metric_keys: Sequence[str],
    *,
    n_draws: int = 2000,
    seed: int = 20260501,
) -> dict[str, dict[str, float]]:
    """Stimulus-clustered paired bootstrap 95% CIs across `(n_subjects, n_stimuli)` after
    within-stimulus seed averaging."""
    out: dict[str, dict[str, float]] = {}
    for idx, k in enumerate(metric_keys):
        mat_a = np.stack([np.asarray(per_subj_a[s][k], dtype=np.float64) for s in subjects], axis=0)
        mat_b = np.stack([np.asarray(per_subj_b[s][k], dtype=np.float64) for s in subjects], axis=0)
        out[k] = stimulus_clustered_paired_bootstrap_ci(
            mat_a, mat_b, n_draws=int(n_draws), seed=int(seed) + 31 * idx
        )
    return out


def evaluate_semantic_metrics_full(
    pred_native: torch.Tensor,
    gt_row_native: torch.Tensor,
    gallery_native: torch.Tensor,
    true_idx: np.ndarray,
    train_mean: torch.Tensor,
    train_std: torch.Tensor,
    *,
    eps: float = 1e-8,
) -> dict[str, float]:
    """Full Stage 7.1 semantic metrics in BOTH standardized and native centered geometry:
    pairwise 2-way, Top-1/5/10, MRR, median rank, cosine, R², norm ratio, effective rank."""
    p = pred_native.detach().cpu().float()
    g = gt_row_native.detach().cpu().float()
    gal = gallery_native.detach().cpu().float()
    mu = train_mean.detach().cpu().float().view(1, -1)
    sd = torch.clamp(train_std.detach().cpu().float().view(1, -1), min=eps)

    p_c, g_c, gal_c = p - mu, g - mu, gal - mu
    p_s, g_s, gal_s = p_c / sd, g_c / sd, gal_c / sd

    n_gal = int(gal.shape[0])
    t_idx = np.asarray(true_idx, dtype=np.int64)

    def _ret_stats(p_mat: torch.Tensor, gal_mat: torch.Tensor) -> dict[str, float]:
        sc = _score_matrix(p_mat.numpy(), gal_mat.numpy(), norm_kind="xy")
        ranks = _ranks_from_scores(sc, t_idx)  # 0-based
        return {
            "pairwise_2way": float(np.mean(1.0 - ranks / float(max(1, n_gal - 1)))),
            "top1": float(np.mean(ranks < 1.0)),
            "top5": float(np.mean(ranks < 5.0)),
            "top10": float(np.mean(ranks < 10.0)),
            "mrr": float(np.mean(1.0 / (ranks + 1.0))),
            "median_rank": float(np.median(ranks) + 1.0),
        }

    rs = _ret_stats(p_s, gal_s)
    rn = _ret_stats(p_c, gal_c)

    ss_res_n = ((p - g) ** 2).sum(dim=0)
    ss_tot_n = (g_c**2).sum(dim=0)
    active = ss_tot_n > 1e-10
    nat_r2w = float(1.0 - ss_res_n[active].sum().item() / max(1e-12, ss_tot_n[active].sum().item()))
    std_r2 = float(1.0 - ((p_s - g_s) ** 2).sum().item() / max(1e-12, (g_s**2).sum().item()))

    pred_norm = float(p_c.norm(dim=1).mean().item())
    gt_norm = float(g_c.norm(dim=1).mean().item())

    return {
        "n_trials": float(len(t_idx)),
        "gallery_size": float(n_gal),
        "std_pairwise_2way": rs["pairwise_2way"],
        "std_top1": rs["top1"],
        "std_top5": rs["top5"],
        "std_top10": rs["top10"],
        "std_mrr": rs["mrr"],
        "std_median_rank": rs["median_rank"],
        "std_cosine": float(F.cosine_similarity(p_s, g_s, dim=1, eps=eps).mean().item()),
        "std_r2": std_r2,
        "native_centered_pairwise_2way": rn["pairwise_2way"],
        "native_centered_top1": rn["top1"],
        "native_centered_top5": rn["top5"],
        "native_centered_top10": rn["top10"],
        "native_centered_mrr": rn["mrr"],
        "native_centered_median_rank": rn["median_rank"],
        "native_centered_cosine": float(F.cosine_similarity(p_c, g_c, dim=1, eps=eps).mean().item()),
        "native_r2_weighted": nat_r2w,
        "centered_norm_ratio": float(pred_norm / max(eps, gt_norm)),
        "pred_effective_rank_std": compute_effective_rank(p_s),
        "pred_effective_rank_native": compute_effective_rank(p_c),
    }


# ---------------------------------------------------------------------------
# Phase B: Native-Consistent Base-Only Target Bank
# ---------------------------------------------------------------------------


@torch.inference_mode()
def extract_and_cache_stage71_base_bank(
    *,
    rae_base: Any,
    all_image_ids: Sequence[str],
    image_paths: Mapping[str, str | Path],
    train_fit_image_ids: Sequence[str],
    native_cohort_image_ids: Sequence[str],
    cache_dir: Path,
    device: torch.device | str = "cuda",
    batch_size: int = 128,
) -> Path:
    """Extract and atomically cache ONLY DINOv2-Base (`RecoveryRAE("base")`) features:
      - `l02_global`: `hidden_states[2].mean(dim=1)` `[N, 768]` fp32
      - `l06_global`: `hidden_states[6].mean(dim=1)` `[N, 768]` fp32
      - `l12_global`, `l12_spatial_4x4`, `l12_train_position_mean`: exact decomposition of
        `RecoveryRAE("base")._encode_rgb(rgb)` (`stat.pt`-normalized native DiT coordinates!)
      - `native_16x16` (`[M, 768, 16, 16]` fp16) ONLY for `native_cohort_image_ids`
        (e.g. `dev_select_256 | verify_512`) to keep disk footprint compact (~700 MB total).
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "base_bank_manifest.json"
    ordered_ids = [str(i) for i in all_image_ids]
    train_ordered = sorted(set(str(i) for i in train_fit_image_ids))
    native_ordered = sorted(set(str(i) for i in native_cohort_image_ids))
    train_set = set(train_ordered)

    fp = {
        "schema": "stage7_1_base_bank_v1",
        "rae_model_id": str(getattr(rae_base, "model_id", "nyu-visionx/RAE-dinov2-wReg-base-ViTXL-n08")),
        "rae_revision": str(getattr(rae_base, "revision", "unknown")),
        "all_ids_digest": digest(ordered_ids),
        "train_fit_digest": digest(train_ordered),
        "native_cohort_digest": digest(native_ordered),
        "n_all": len(ordered_ids),
        "n_train_fit": len(train_ordered),
        "n_native_cohort": len(native_ordered),
    }

    p_l02 = cache_dir / "base_L02.safetensors"
    p_l06 = cache_dir / "base_L06.safetensors"
    p_l12 = cache_dir / "base_L12_native_decomp.safetensors"
    p_nat = cache_dir / "base_L12_native_cohort_16x16.safetensors"

    if manifest_path.is_file():
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            m.get("fingerprint") == fp
            and all(p.is_file() for p in (p_l02, p_l06, p_l12, p_nat))
            and m.get("sha256", {}).get("l06") == sha256_file(p_l06)
            and m.get("sha256", {}).get("l12") == sha256_file(p_l12)
        ):
            print(f"[S7.1:BaseBank] Reusing verified Base target bank ({len(ordered_ids)} imgs)", flush=True)
            return manifest_path

    dev = torch.device(device)
    rae_base.load()
    inner = rae_base.model
    inner.eval()
    enc = inner.encoder
    enc_dtype = next(enc.parameters()).dtype
    enc_mean = getattr(inner, "encoder_mean", None)
    enc_std = getattr(inner, "encoder_std", None)
    enc_mean = (
        torch.tensor([0.485, 0.456, 0.406], device=dev, dtype=torch.float32).view(1, 3, 1, 1)
        if enc_mean is None
        else enc_mean.to(device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    )
    enc_std = (
        torch.tensor([0.229, 0.224, 0.225], device=dev, dtype=torch.float32).view(1, 3, 1, 1)
        if enc_std is None
        else enc_std.to(device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    )

    n_all = len(ordered_ids)
    train_indices = [idx for idx, iid in enumerate(ordered_ids) if iid in train_set]

    # Pass 1: exact train_fit native position mean [256, 768] in RecoveryRAE("base") latent coords
    t0 = time.time()
    pos_sum = torch.zeros((256, 768), dtype=torch.float64)
    for start in range(0, len(train_indices), int(batch_size)):
        b_idx = train_indices[start : start + int(batch_size)]
        paths = [Path(image_paths[ordered_ids[i]]) for i in b_idx]
        rgb = _load_rgb_batch(paths).to(device=dev, dtype=torch.float32)
        z_nat = rae_base._encode_rgb(rgb).float()  # [B, 768, 16, 16]
        z_tok = z_nat.flatten(2).transpose(1, 2).cpu().to(dtype=torch.float64)  # [B, 256, 768]
        pos_sum += z_tok.sum(dim=0)
    pos_mean_l12 = (pos_sum / float(len(train_indices))).to(dtype=torch.float32)
    pos_mean_dev = pos_mean_l12.to(device=dev)
    print(f"[S7.1:BaseBank] Pass 1 train_position_mean done ({len(train_indices)} imgs, {time.time()-t0:.1f}s)", flush=True)

    # Pass 2: extract L02, L06, L12 native decomposition for all images + 16x16 native for eval cohorts
    l02_buf = torch.empty((n_all, 768), dtype=torch.float32)
    l06_buf = torch.empty((n_all, 768), dtype=torch.float32)
    l12_g_buf = torch.empty((n_all, 768), dtype=torch.float32)
    l12_s4_buf = torch.empty((n_all, 16, 768), dtype=torch.float16)

    nat_id_to_pos = {iid: idx for idx, iid in enumerate(native_ordered)}
    nat_buf = torch.empty((len(native_ordered), 768, 16, 16), dtype=torch.float16)

    t1 = time.time()
    for start in range(0, n_all, int(batch_size)):
        end = min(start + int(batch_size), n_all)
        batch_ids = ordered_ids[start:end]
        paths = [Path(image_paths[iid]) for iid in batch_ids]
        rgb = _load_rgb_batch(paths).to(device=dev, dtype=torch.float32)
        x_224 = F.interpolate(rgb, size=(224, 224), mode="bicubic", align_corners=False)
        x_norm = ((x_224 - enc_mean) / enc_std).to(dtype=enc_dtype)
        out = enc(pixel_values=x_norm, output_hidden_states=True)
        hs = out.hidden_states
        l02_buf[start:end] = hs[2].float().mean(dim=1).cpu()
        l06_buf[start:end] = hs[6].float().mean(dim=1).cpu()

        z_nat = rae_base._encode_rgb(rgb).float()  # [B, 768, 16, 16]
        z_tok = z_nat.flatten(2).transpose(1, 2).contiguous()  # [B, 256, 768]
        g_d, sp16 = decompose_dino_patches(z_tok, pos_mean_dev)
        s4 = pool_spatial_residuals(sp16, resolutions=(4,))[4]
        l12_g_buf[start:end] = g_d.cpu()
        l12_s4_buf[start:end] = s4.to(dtype=torch.float16).cpu()

        z_nat_fp16 = z_nat.to(dtype=torch.float16).cpu()
        for local_i, iid in enumerate(batch_ids):
            npos = nat_id_to_pos.get(iid)
            if npos is not None:
                nat_buf[npos] = z_nat_fp16[local_i]

        if ((start // int(batch_size)) % 25 == 0) or (end == n_all):
            print(f"[S7.1:BaseBank] Pass 2 {end}/{n_all} ({time.time()-t1:.1f}s)", flush=True)

    with atomic_path(p_l02) as tmp:
        save_safetensors_pt({"global_mean_all": l02_buf.contiguous()}, str(tmp))
    with atomic_path(p_l06) as tmp:
        save_safetensors_pt({"global_mean_all": l06_buf.contiguous()}, str(tmp))
    with atomic_path(p_l12) as tmp:
        save_safetensors_pt(
            {
                "l12_global": l12_g_buf.contiguous(),
                "l12_spatial_4x4": l12_s4_buf.contiguous(),
                "l12_train_position_mean": pos_mean_l12.contiguous(),
            },
            str(tmp),
        )
    with atomic_path(p_nat) as tmp:
        save_safetensors_pt({"native_16x16": nat_buf.contiguous()}, str(tmp))

    manifest = {
        "fingerprint": fp,
        "image_ids": ordered_ids,
        "native_cohort_image_ids": native_ordered,
        "files": {
            "l02": str(p_l02),
            "l06": str(p_l06),
            "l12": str(p_l12),
            "native_16x16": str(p_nat),
        },
        "sha256": {
            "l02": sha256_file(p_l02),
            "l06": sha256_file(p_l06),
            "l12": sha256_file(p_l12),
            "native_16x16": sha256_file(p_nat),
        },
    }
    write_json(manifest_path, manifest)
    gc.collect()
    return manifest_path


def load_stage71_base_bank(
    manifest_path: Path,
    *,
    load_l02: bool = True,
    load_l06: bool = True,
    load_l12: bool = True,
    load_native_cohort: bool = False,
) -> dict[str, Any]:
    """Load verified tensors from the Stage 7.1 Base-only target bank."""
    m = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    out: dict[str, Any] = {
        "manifest": m,
        "image_ids": list(m["image_ids"]),
        "id_to_idx": {str(iid): i for i, iid in enumerate(m["image_ids"])},
        "native_cohort_id_to_idx": {str(iid): i for i, iid in enumerate(m["native_cohort_image_ids"])},
    }
    if load_l02:
        out["l02_global"] = load_safetensors_pt(m["files"]["l02"], device="cpu")["global_mean_all"].float()
    if load_l06:
        out["l06_global"] = load_safetensors_pt(m["files"]["l06"], device="cpu")["global_mean_all"].float()
    if load_l12:
        d12 = load_safetensors_pt(m["files"]["l12"], device="cpu")
        out["l12_global"] = d12["l12_global"].float()
        out["l12_spatial_4x4"] = d12["l12_spatial_4x4"].float()
        out["l12_train_position_mean"] = d12["l12_train_position_mean"].float()
    if load_native_cohort:
        out["native_16x16"] = load_safetensors_pt(m["files"]["native_16x16"], device="cpu")["native_16x16"].float()
    return out


# ---------------------------------------------------------------------------
# Phase C: Unified Base Dual-Head, Multi-Subject Unique-Stimulus Batching & Diagnostics
# ---------------------------------------------------------------------------


class UnifiedBaseDualHead(SharedAttentiveDualHead):
    """`SharedAttentiveDualHead` (retrieval + regression projections over one shared
    `AttentivePool`) extended with optional Base L02 appearance and CLIP ViT-H aux heads."""

    def __init__(
        self,
        emb_dim: int = 768,
        out_dim: int = 768,
        num_heads: int = 8,
        enable_appearance_head: bool = False,
        enable_clip_vith_head: bool = False,
        clip_vith_dim: int = 1024,
    ) -> None:
        super().__init__(emb_dim=emb_dim, out_dim=out_dim, num_heads=num_heads)
        self.app_proj: nn.Linear | None = nn.Linear(emb_dim, out_dim) if enable_appearance_head else None
        self.clip_vith_proj: nn.Linear | None = (
            nn.Linear(emb_dim, int(clip_vith_dim)) if enable_clip_vith_head else None
        )

    def forward(  # type: ignore[override]
        self, tokens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        pooled = self.pool(tokens)
        p_app = self.app_proj(pooled) if self.app_proj is not None else None
        p_vith = self.clip_vith_proj(pooled) if self.clip_vith_proj is not None else None
        return self.clip_proj(pooled), self.reg_proj(pooled), p_app, p_vith


def appearance_regression_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Stage 7.1 §C3 appearance objective: `standardized_mse + 0.5 * angular_loss`."""
    p = pred.float()
    t = target.float()
    mse = F.mse_loss(p, t)
    ang = (1.0 - F.cosine_similarity(p, t, dim=-1, eps=eps)).mean()
    return mse + 0.5 * ang


def build_multisubject_unique_stimulus_batches(
    train_subjects: Sequence[str],
    subject_img_to_trials: Mapping[str, Mapping[str, Sequence[int]]],
    *,
    epoch: int,
    batch_size: int = 256,
    base_seed: int = 33,
    drop_last: bool = True,
) -> list[dict[str, Any]]:
    """Build logical contrastive batches of size `batch_size` across all training subjects.

    Guarantees:
      - Strictly unique `image_id` across the ENTIRE logical batch (including across subjects!).
      - Subject-balanced interleaving across all training subjects.
      - Deterministic EEG repetition rotation per `(subject, image_id)` across epochs
        (1 single-trial repetition per available `(subject, image_id)` pair per epoch).
      - Full coverage across all eligible training images.
    """
    bs = int(batch_size)
    if bs < 2:
        raise ValueError(f"batch_size must be >= 2, got {bs}")
    subjects = [str(s) for s in train_subjects]
    n_subj = len(subjects)
    if n_subj < 1:
        raise ValueError("train_subjects must be non-empty")

    # 1. Rotate repetitions per subject deterministically for this epoch
    per_subj_items: list[list[tuple[int, int, str]]] = []
    for s_idx, subj in enumerate(subjects):
        img_map = subject_img_to_trials[subj]
        unique_ids = sorted(img_map.keys())
        subj_seed = deterministic_seed("stage7_1_subj_rot", subj, base_seed=int(base_seed))
        ep_trials, ep_ids = build_rotating_epoch_trial_schedule(
            unique_ids, img_map, epoch=int(epoch), base_seed=subj_seed
        )
        per_subj_items.append([(s_idx, int(t), str(iid)) for t, iid in zip(ep_trials, ep_ids)])

    # 2. Subject-balanced interleaved stream (with per-epoch subject turn rotation)
    shift = (int(epoch) - 1) % n_subj
    subj_order = list(range(n_subj))[shift:] + list(range(n_subj))[:shift]
    max_len = max(len(items) for items in per_subj_items)
    interleaved: list[tuple[int, int, str]] = []
    for pos in range(max_len):
        for s_idx in subj_order:
            if pos < len(per_subj_items[s_idx]):
                interleaved.append(per_subj_items[s_idx][pos])

    # 3. Greedy bin-packing with cursor tracking so packing 80k+ items is O(N) fast AND guarantees
    #    strictly unique `image_id` in every batch (even across different subjects!)
    n_total = len(interleaved)
    n_bins_est = max(1, math.ceil(n_total / bs))
    batches_items: list[list[tuple[int, int, str]]] = [[] for _ in range(n_bins_est)]
    seen_ids: list[set[str]] = [set() for _ in range(n_bins_est)]
    open_bins: list[int] = list(range(n_bins_est))
    cursor = 0

    for item in interleaved:
        _, _, iid = item
        placed = False
        n_open = len(open_bins)
        for offset in range(n_open):
            slot = (cursor + offset) % n_open
            b_idx = open_bins[slot]
            if iid not in seen_ids[b_idx]:
                batches_items[b_idx].append(item)
                seen_ids[b_idx].add(iid)
                if len(batches_items[b_idx]) >= bs:
                    open_bins.pop(slot)
                    if open_bins:
                        cursor = slot % len(open_bins)
                    else:
                        cursor = 0
                else:
                    cursor = (slot + 1) % n_open
                placed = True
                break
        if not placed:
            new_idx = len(batches_items)
            batches_items.append([item])
            seen_ids.append({iid})
            open_bins.append(new_idx)
            cursor = 0

    if drop_last:
        final_bins = [b for b in batches_items if len(b) == bs]
    else:
        final_bins = [b for b in batches_items if len(b) >= 2]

    rng = np.random.default_rng(deterministic_seed("stage7_1_batch_perm", epoch, base_seed=int(base_seed)))
    perm = rng.permutation(len(final_bins)).tolist()

    out_batches: list[dict[str, Any]] = []
    for bi in perm:
        items = final_bins[bi]
        s_indices = [x[0] for x in items]
        t_rows = [x[1] for x in items]
        i_ids = [x[2] for x in items]
        if len(set(i_ids)) != len(i_ids):
            raise RuntimeError("Duplicate image_id leaked into multi-subject contrastive batch!")
        out_batches.append(
            {
                "subject_indices": s_indices,
                "trial_rows": t_rows,
                "image_ids": i_ids,
            }
        )
    return out_batches


def compute_shared_head_gradient_diagnostics(
    shared_params: Sequence[nn.Parameter],
    loss_clip: torch.Tensor,
    loss_runc: torch.Tensor,
    loss_app: torch.Tensor | None = None,
    *,
    w_runc: float = 0.5,
    w_app: float = 0.20,
    loss_clip_vith: torch.Tensor | None = None,
    w_clip_vith: float = 0.25,
) -> dict[str, float]:
    """Measure exact per-head gradient norms and cosine on shared `AttentivePool` parameters
    without modifying `.grad` buffers."""
    params = [p for p in shared_params if p.requires_grad]
    if not params:
        return {
            "retrieval_gradient_norm": 0.0,
            "regression_gradient_norm": 0.0,
            "appearance_gradient_norm": 0.0,
            "clip_vith_gradient_norm": 0.0,
            "retrieval_regression_gradient_cosine": 0.0,
        }

    def _flat_grad(loss_t: torch.Tensor) -> torch.Tensor:
        grads = torch.autograd.grad(loss_t, params, retain_graph=True, allow_unused=True)
        flat = [
            g.detach().float().reshape(-1) if g is not None else torch.zeros_like(p, dtype=torch.float32).reshape(-1)
            for g, p in zip(grads, params)
        ]
        return torch.cat(flat, dim=0)

    g_ret = _flat_grad(loss_clip)
    g_reg = _flat_grad(float(w_runc) * loss_runc)
    n_ret = float(g_ret.norm(2).item())
    n_reg = float(g_reg.norm(2).item())
    cos_rr = float(
        torch.dot(g_ret, g_reg).item() / max(1e-12, n_ret * n_reg)
    )
    if loss_app is not None:
        g_app = _flat_grad(float(w_app) * loss_app)
        n_app = float(g_app.norm(2).item())
    else:
        n_app = 0.0
    if loss_clip_vith is not None:
        g_vith = _flat_grad(float(w_clip_vith) * loss_clip_vith)
        n_vith = float(g_vith.norm(2).item())
    else:
        n_vith = 0.0

    return {
        "retrieval_gradient_norm": n_ret,
        "regression_gradient_norm": n_reg,
        "appearance_gradient_norm": n_app,
        "clip_vith_gradient_norm": n_vith,
        "retrieval_regression_gradient_cosine": cos_rr,
    }


# ---------------------------------------------------------------------------
# Phase D: Prediction-Aware Global-to-Spatial Base L12 Mapper
# ---------------------------------------------------------------------------


def _normalize_sample_weights(
    sample_weights: torch.Tensor | None,
    n: int,
    *,
    device: torch.device,
) -> torch.Tensor | None:
    """Return weights on `device` normalized to mean 1 (sum N), or None if unweighted."""
    if sample_weights is None:
        return None
    w = sample_weights.detach().to(device=device, dtype=torch.float32).reshape(-1)
    if int(w.numel()) != int(n):
        raise ValueError(f"sample_weights length {int(w.numel())} != n={n}")
    if not torch.isfinite(w).all() or bool((w < 0).any()):
        raise ValueError("sample_weights must be finite and non-negative")
    w_sum = float(w.sum().item())
    if w_sum <= 0.0:
        raise ValueError("sample_weights must have positive sum")
    # Normalize to sum N (mean 1)
    return w * (float(n) / w_sum)


def _fit_closed_form_ridge(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    alpha: float,
    *,
    sample_weights: torch.Tensor | None = None,
    device: torch.device | str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit exact centered ridge `y_hat = (x - x_mean) @ W + y_mean` -> `(x_mean, y_mean, W)`.

    Optional `sample_weights` `[N]` are normalized to mean 1 (sum N). Weighted means and
    Gram use `sum(w * ·) / sum(w)` and `X_c.T @ diag(w) @ X_c`.
    """
    dev = torch.device(device)
    x = x_train.to(device=dev, dtype=torch.float32)
    y = y_train.to(device=dev, dtype=torch.float32)
    n = int(x.shape[0])
    w = _normalize_sample_weights(sample_weights, n, device=dev)
    if w is None:
        x_mean = x.mean(dim=0, keepdim=True)
        y_mean = y.mean(dim=0, keepdim=True)
        xc = x - x_mean
        yc = y - y_mean
        gram = xc.T @ xc + float(alpha) * torch.eye(int(xc.shape[1]), device=dev, dtype=torch.float32)
        rhs = xc.T @ yc
    else:
        w_sum = w.sum().clamp(min=1e-12)
        x_mean = (w[:, None] * x).sum(dim=0, keepdim=True) / w_sum
        y_mean = (w[:, None] * y).sum(dim=0, keepdim=True) / w_sum
        xc = x - x_mean
        yc = y - y_mean
        # X_c.T @ diag(w) @ X_c  ==  (xc * w[:, None]).T @ xc
        xcw = xc * w[:, None]
        gram = xcw.T @ xc + float(alpha) * torch.eye(int(xc.shape[1]), device=dev, dtype=torch.float32)
        rhs = xcw.T @ yc
    w_mat = torch.linalg.solve(gram, rhs)
    return x_mean.cpu(), y_mean.cpu(), w_mat.cpu()


def inverse_subject_image_weights(
    image_ids: Sequence[str],
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Per-observation weight = 1 / (# observations sharing that image_id), mean-normalized to 1.

    Returns `(weights [N] float32, report)` where report includes unique images, n_obs,
    and `effective_n = (sum w)^2 / sum(w^2)`.
    """
    ids = [str(i) for i in image_ids]
    n = len(ids)
    if n == 0:
        empty = torch.zeros((0,), dtype=torch.float32)
        return empty, {
            "n_unique_images": 0,
            "n_observations": 0,
            "effective_n": 0.0,
            "per_image_counts": {},
        }
    counts: dict[str, int] = {}
    for iid in ids:
        counts[iid] = counts.get(iid, 0) + 1
    w = torch.tensor([1.0 / float(counts[iid]) for iid in ids], dtype=torch.float32)
    mean_w = float(w.mean().item())
    if mean_w > 0.0:
        w = w / mean_w
    w_sum = float(w.sum().item())
    w_sq = float((w * w).sum().item())
    effective_n = float((w_sum * w_sum) / max(w_sq, 1e-12))
    report = {
        "n_unique_images": int(len(counts)),
        "n_observations": int(n),
        "effective_n": effective_n,
        "per_image_counts": {k: int(v) for k, v in sorted(counts.items())},
        "per_image_count_summary": {
            "min": int(min(counts.values())),
            "max": int(max(counts.values())),
            "mean": float(np.mean(list(counts.values()))),
            "n_images_with_count_1": int(sum(1 for v in counts.values() if v == 1)),
            "n_images_with_count_gt1": int(sum(1 for v in counts.values() if v > 1)),
        },
    }
    return w, report


def cross_fit_oof_ridge_weighted(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    image_ids: Sequence[str],
    *,
    alpha: float,
    sample_weights: torch.Tensor | None = None,
    n_folds: int = 5,
    seed: int = 33,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Image-grouped OOF predictions using weighted (or unweighted) closed-form ridge per fold."""
    folds = build_image_grouped_folds(image_ids, n_folds=n_folds, seed=seed)
    n = int(x_train.shape[0])
    orig_shape = tuple(y_train.shape[1:])
    y_flat_all = y_train.reshape(n, -1).detach().float().cpu()
    x_all = x_train.detach().float().cpu()
    oof = torch.empty((n,) + orig_shape, dtype=torch.float32)
    w_all = None if sample_weights is None else sample_weights.detach().float().cpu().reshape(-1)
    if w_all is not None and int(w_all.numel()) != n:
        raise ValueError(f"sample_weights length {int(w_all.numel())} != n={n}")
    dev = torch.device(device) if device is not None else torch.device("cpu")

    for fold_idx in range(int(n_folds)):
        val_idx = folds[fold_idx]
        tr_idx = np.concatenate([folds[j] for j in range(int(n_folds)) if j != fold_idx])
        tr_t = torch.from_numpy(tr_idx)
        val_t = torch.from_numpy(val_idx)
        w_tr = None if w_all is None else w_all[tr_t]
        x_mean, y_mean, w_mat = _fit_closed_form_ridge(
            x_all[tr_t],
            y_flat_all[tr_t],
            float(alpha),
            sample_weights=w_tr,
            device=dev,
        )
        pred_flat = (x_all[val_t] - x_mean) @ w_mat + y_mean
        oof[val_t] = pred_flat.view((-1,) + orig_shape).detach().cpu().float()
    return oof


def _weighted_ridge_multi_alpha_predict(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_eval: torch.Tensor,
    *,
    alphas: Sequence[float],
    sample_weights: torch.Tensor | None,
    device: torch.device,
) -> dict[float, torch.Tensor]:
    """Fit weighted closed-form ridge for each alpha; return eval predictions (CPU)."""
    orig_shape = tuple(y_train.shape[1:])
    y_flat = y_train.reshape(int(y_train.shape[0]), -1)
    preds: dict[float, torch.Tensor] = {}
    for a in alphas:
        af = float(a)
        x_mean, y_mean, w_mat = _fit_closed_form_ridge(
            x_train, y_flat, af, sample_weights=sample_weights, device=device
        )
        p = (x_eval.detach().float().cpu() - x_mean) @ w_mat + y_mean
        preds[af] = p.view((int(x_eval.shape[0]),) + orig_shape)
    return preds


def fit_regime7b_eeg_to_native_base(
    *,
    y_global_train: torch.Tensor,
    y_spatial4_train: torch.Tensor,
    y_global_select: torch.Tensor,
    y_spatial4_select: torch.Tensor,
    train_image_ids: Sequence[str],
    x_tr: torch.Tensor | None = None,
    x_sel: torch.Tensor | None = None,
    x_eval: torch.Tensor | None = None,
    x_cal: torch.Tensor | None = None,
    design: SVDRidgeDesign | None = None,
    alphas: Sequence[float] = RIDGE_ALPHAS,
    n_oof_folds: int = 5,
    seed: int = 33,
    device: torch.device | str = "cuda",
    scale_cap: float = 6.0,
) -> dict[str, Any]:
    """Exact Stage 7.05 regime 7b: EEG→L12 global → OOF global→4×4 spatial, capped RMS scales.

    Accepts either a pre-fit `SVDRidgeDesign` or raw `x_tr`/`x_sel` (and `x_eval` or `x_cal`).
    Returns unscaled eval globals/spatials plus capped scales, alphas, and meta.
    """
    dev = torch.device(device)
    x_eval_t = x_eval if x_eval is not None else x_cal
    if design is None:
        if x_tr is None or x_sel is None or x_eval_t is None:
            raise ValueError("Provide design=... or x_tr, x_sel, and x_eval/x_cal")
        g_design = SVDRidgeDesign.fit(x_tr, device=dev)
        x_sel_t = x_sel
        x_eval_use = x_eval_t
    else:
        g_design = design
        if x_sel is None or x_eval_t is None:
            raise ValueError("When design is provided, x_sel and x_eval/x_cal are required")
        x_sel_t = x_sel
        x_eval_use = x_eval_t
        if x_tr is None:
            raise ValueError("x_tr is required for OOF global cross-fitting even when design is provided")

    # EEG -> native L12 global (alpha on select centered cosine)
    g_sel_v = g_design.project_eval(x_sel_t)
    g_eval_v = g_design.project_eval(x_eval_use)
    g_sel_preds, _ = fit_predict_svd_ridge_multi_alpha(
        g_design, y_global_train, g_sel_v, alphas=alphas
    )
    g_eval_preds, _ = fit_predict_svd_ridge_multi_alpha(
        g_design, y_global_train, g_eval_v, alphas=alphas
    )
    y_g_tr_mu = y_global_train.float().mean(dim=0, keepdim=True).to(dev)
    y_g_sel_c = y_global_select.to(device=dev, dtype=torch.float32) - y_g_tr_mu

    best_g_alpha = float(alphas[0])
    best_g_cos = -1e9
    for a in alphas:
        af = float(a)
        p_c = g_sel_preds[af] - y_g_tr_mu
        sc = float(F.cosine_similarity(p_c, y_g_sel_c, dim=1, eps=1e-8).mean().item())
        if sc > best_g_cos:
            best_g_cos = sc
            best_g_alpha = af

    g_sel_pred = g_sel_preds[best_g_alpha].detach().cpu()
    g_eval_pred = g_eval_preds[best_g_alpha].detach().cpu()

    # Image-grouped OOF globals on train for global→spatial stage
    g_train_oof = cross_fit_oof_ridge(
        x_tr,
        y_global_train,
        train_image_ids,
        alpha=best_g_alpha,
        n_folds=int(n_oof_folds),
        seed=int(seed),
        device=dev,
    )

    # OOF global -> L12 spatial 4x4 (alpha on select using g_sel_pred)
    s_design = SVDRidgeDesign.fit(g_train_oof, device=dev)
    s_sel_v = s_design.project_eval(g_sel_pred)
    s_eval_v = s_design.project_eval(g_eval_pred)
    s_sel_preds, _ = fit_predict_svd_ridge_multi_alpha(
        s_design, y_spatial4_train, s_sel_v, alphas=alphas
    )
    s_eval_preds, _ = fit_predict_svd_ridge_multi_alpha(
        s_design, y_spatial4_train, s_eval_v, alphas=alphas
    )
    y_s_sel = y_spatial4_select.to(device=dev, dtype=torch.float32)
    y_s_sel_zm = (y_s_sel - y_s_sel.mean(dim=1, keepdim=True)).flatten(1)

    best_s_alpha = float(alphas[0])
    best_s_cos = -1e9
    for a in alphas:
        af = float(a)
        p_s = s_sel_preds[af]
        p_s_zm = (p_s - p_s.mean(dim=1, keepdim=True)).flatten(1)
        sc = float(F.cosine_similarity(p_s_zm, y_s_sel_zm, dim=1, eps=1e-8).mean().item())
        if sc > best_s_cos:
            best_s_cos = sc
            best_s_alpha = af

    s_sel_pred = enforce_zero_spatial_mean(s_sel_preds[best_s_alpha].detach().cpu())
    s_eval_pred = enforce_zero_spatial_mean(s_eval_preds[best_s_alpha].detach().cpu())

    # Capped train-derived RMS scales (Stage 7.05 regime 7b)
    eps = 1e-6
    g_tr_rms = float(y_global_train.float().pow(2).mean().sqrt().item())
    g_sel_rms = float(g_sel_pred.float().pow(2).mean().sqrt().item())
    s_tr_rms = float(y_spatial4_train.float().pow(2).mean().sqrt().item())
    s_sel_rms = float(s_sel_pred.float().pow(2).mean().sqrt().item())
    global_scale = float(min(float(scale_cap), g_tr_rms / max(eps, g_sel_rms)))
    spatial_scale = float(min(float(scale_cap), s_tr_rms / max(eps, s_sel_rms)))

    meta = {
        "provenance": "stage7_05_regime7b_eeg_to_native_base",
        "best_global_alpha": float(best_g_alpha),
        "best_spatial_alpha": float(best_s_alpha),
        "dev_select_global_cos": float(best_g_cos),
        "dev_select_spatial_4x4_cos": float(best_s_cos),
        "global_scale": global_scale,
        "spatial_scale": spatial_scale,
        "scale_cap": float(scale_cap),
        "global_train_rms": g_tr_rms,
        "global_select_pred_rms": g_sel_rms,
        "spatial_train_rms": s_tr_rms,
        "spatial_select_pred_rms": s_sel_rms,
        "n_train_rows": int(y_global_train.shape[0]),
        "n_select_rows": int(y_global_select.shape[0]),
        "n_eval_rows": int(g_eval_pred.shape[0]),
        "n_unique_train_images": int(len(set(str(i) for i in train_image_ids))),
        "n_oof_folds": int(n_oof_folds),
        "seed": int(seed),
    }
    return {
        "global_eval": g_eval_pred,
        "spatial4_eval": s_eval_pred,
        "global_select": g_sel_pred,
        "spatial4_select": s_sel_pred,
        "global_train_oof": g_train_oof,
        "global_scale": global_scale,
        "spatial_scale": spatial_scale,
        "best_global_alpha": float(best_g_alpha),
        "best_spatial_alpha": float(best_s_alpha),
        "meta": meta,
    }


class GlobalToSpatialBaseMapper:
    """Two-stage interpretable linear mapper:
        predicted_semantic (+ optional L02) -> Native Base L12 global [B, 768]
                                            -> Native Base L12 spatial 4x4 [B, 16, 768]
                                            -> Native Base L12 [B, 768, 16, 16]
    """

    def __init__(
        self,
        *,
        g_x_mean: torch.Tensor,
        g_y_mean: torch.Tensor,
        g_w: torch.Tensor,
        s_x_mean: torch.Tensor,
        s_y_mean: torch.Tensor,
        s_w: torch.Tensor,
        train_position_mean: torch.Tensor,
        metadata: Mapping[str, Any],
    ) -> None:
        self.g_x_mean = g_x_mean.float().cpu()
        self.g_y_mean = g_y_mean.float().cpu()
        self.g_w = g_w.float().cpu()
        self.s_x_mean = s_x_mean.float().cpu()
        self.s_y_mean = s_y_mean.float().cpu()
        self.s_w = s_w.float().cpu()
        self.train_position_mean = train_position_mean.float().cpu()
        self.metadata = dict(metadata)

    @classmethod
    def fit_prediction_aware(
        cls,
        *,
        pred_sem_train_oof: torch.Tensor,
        train_image_ids: Sequence[str],
        y_l12_global_train: torch.Tensor,
        y_l12_spatial4_train: torch.Tensor,
        pred_sem_select: torch.Tensor,
        y_l12_global_select: torch.Tensor,
        y_l12_spatial4_select: torch.Tensor,
        train_position_mean: torch.Tensor,
        alphas: Sequence[float] = RIDGE_ALPHAS,
        n_oof_folds: int = 5,
        seed: int = 33,
        device: torch.device | str = "cuda",
        provenance_note: str = "nested_oof_on_mapper_holdout_neural_reg",
        sample_weights: torch.Tensor | None = None,
        select_sample_weights: torch.Tensor | None = None,
    ) -> tuple["GlobalToSpatialBaseMapper", dict[str, Any]]:
        """Fit stage-1 (`semantic -> L12 global`) and stage-2 (`OOF L12 global -> L12 4×4`)
        with image-grouped cross-fitting and nested-OOF uncapped amplitude calibration.

        Alpha selection stays on full mapper-train → `dev_select`. Deployment weights are
        refit on full data (`g_w` full; `s_w` on full OOF stage-1). Amplitude scales use
        nested outer-fold isolation (stage-2 fit only on inner-OOF stage-1 of `train_k`).

        When `sample_weights` is provided, deployment / OOF / alpha-sweep fits use weighted
        closed-form ridge. Select scoring defaults to unweighted mean cosine unless
        `select_sample_weights` is also provided.
        """
        dev = torch.device(device)
        n_rows = int(pred_sem_train_oof.shape[0])
        w_train = _normalize_sample_weights(sample_weights, n_rows, device=torch.device("cpu"))
        use_weighted = w_train is not None
        n_sel = int(pred_sem_select.shape[0])
        w_sel = _normalize_sample_weights(select_sample_weights, n_sel, device=torch.device("cpu"))

        def _score_global_cos(pred: torch.Tensor, y_mu: torch.Tensor) -> float:
            p_c = pred.to(device=dev, dtype=torch.float32) - y_mu
            y_c = y_l12_global_select.to(device=dev, dtype=torch.float32) - y_mu
            cos = F.cosine_similarity(p_c, y_c, dim=1, eps=1e-8)
            if w_sel is None:
                return float(cos.mean().item())
            ww = w_sel.to(device=dev)
            return float((cos * ww).sum().item() / max(1e-12, float(ww.sum().item())))

        def _score_spatial_cos(pred: torch.Tensor) -> float:
            y_s = y_l12_spatial4_select.to(device=dev, dtype=torch.float32)
            y_zm = (y_s - y_s.mean(dim=1, keepdim=True)).flatten(1)
            p = pred.to(device=dev, dtype=torch.float32)
            p_zm = (p - p.mean(dim=1, keepdim=True)).flatten(1)
            cos = F.cosine_similarity(p_zm, y_zm, dim=1, eps=1e-8)
            if w_sel is None:
                return float(cos.mean().item())
            ww = w_sel.to(device=dev)
            return float((cos * ww).sum().item() / max(1e-12, float(ww.sum().item())))

        # Stage 1: semantic -> L12 global (alpha on train→select)
        if use_weighted:
            g_sel_preds = _weighted_ridge_multi_alpha_predict(
                pred_sem_train_oof,
                y_l12_global_train,
                pred_sem_select,
                alphas=alphas,
                sample_weights=w_train,
                device=dev,
            )
            if w_train is not None:
                w_sum = float(w_train.sum().item())
                y_g_tr_mu = (
                    (w_train[:, None] * y_l12_global_train.float()).sum(dim=0, keepdim=True) / max(w_sum, 1e-12)
                ).to(dev)
            else:
                y_g_tr_mu = y_l12_global_train.float().mean(dim=0, keepdim=True).to(dev)
        else:
            g_design = SVDRidgeDesign.fit(pred_sem_train_oof, device=dev)
            g_sel_v = g_design.project_eval(pred_sem_select)
            g_sel_preds, _ = fit_predict_svd_ridge_multi_alpha(
                g_design, y_l12_global_train, g_sel_v, alphas=alphas
            )
            y_g_tr_mu = y_l12_global_train.float().mean(dim=0, keepdim=True).to(dev)

        best_g_alpha = float(alphas[0])
        best_g_cos = -1e9
        for a in alphas:
            af = float(a)
            sc = _score_global_cos(g_sel_preds[af], y_g_tr_mu)
            if sc > best_g_cos:
                best_g_cos = sc
                best_g_alpha = af

        # Deployment stage-1 weights on full mapper-train
        g_x_mean, g_y_mean, g_w = _fit_closed_form_ridge(
            pred_sem_train_oof,
            y_l12_global_train,
            best_g_alpha,
            sample_weights=w_train,
            device=dev,
        )
        # Full OOF stage-1 for deployment stage-2 training
        if use_weighted:
            g_train_oof = cross_fit_oof_ridge_weighted(
                pred_sem_train_oof,
                y_l12_global_train,
                train_image_ids,
                alpha=best_g_alpha,
                sample_weights=w_train,
                n_folds=int(n_oof_folds),
                seed=int(seed),
                device=dev,
            )
        else:
            g_train_oof = cross_fit_oof_ridge(
                pred_sem_train_oof,
                y_l12_global_train,
                train_image_ids,
                alpha=best_g_alpha,
                n_folds=int(n_oof_folds),
                seed=int(seed),
                device=dev,
            )
        g_sel_pred = g_sel_preds[best_g_alpha].detach().cpu()

        # Stage 2: OOF L12 global -> L12 spatial 4x4
        if use_weighted:
            s_sel_preds = _weighted_ridge_multi_alpha_predict(
                g_train_oof,
                y_l12_spatial4_train,
                g_sel_pred,
                alphas=alphas,
                sample_weights=w_train,
                device=dev,
            )
        else:
            s_design = SVDRidgeDesign.fit(g_train_oof, device=dev)
            s_sel_v = s_design.project_eval(g_sel_pred)
            s_sel_preds, _ = fit_predict_svd_ridge_multi_alpha(
                s_design, y_l12_spatial4_train, s_sel_v, alphas=alphas
            )

        best_s_alpha = float(alphas[0])
        best_s_cos = -1e9
        for a in alphas:
            af = float(a)
            sc = _score_spatial_cos(s_sel_preds[af])
            if sc > best_s_cos:
                best_s_cos = sc
                best_s_alpha = af

        # Deployment stage-2 weights on full OOF stage-1 globals
        s_x_mean, s_y_mean, s_w = _fit_closed_form_ridge(
            g_train_oof,
            y_l12_spatial4_train.flatten(1),
            best_s_alpha,
            sample_weights=w_train,
            device=dev,
        )

        # Nested outer-fold OOF for amplitude calibration
        outer_folds = build_image_grouped_folds(
            train_image_ids, n_folds=int(n_oof_folds), seed=int(seed)
        )
        g_dim = int(y_l12_global_train.shape[1])
        s_shape = tuple(y_l12_spatial4_train.shape[1:])
        g_nested_oof = torch.empty((n_rows, g_dim), dtype=torch.float32)
        s_nested_oof = torch.empty((n_rows,) + s_shape, dtype=torch.float32)
        ids_list = [str(i) for i in train_image_ids]
        x_all = pred_sem_train_oof.detach().float().cpu()
        y_g_all = y_l12_global_train.detach().float().cpu()
        y_s_all = y_l12_spatial4_train.detach().float().cpu()
        w_cpu = None if w_train is None else w_train.detach().float().cpu()

        for fold_idx in range(int(n_oof_folds)):
            val_idx = outer_folds[fold_idx]
            tr_idx = np.concatenate(
                [outer_folds[j] for j in range(int(n_oof_folds)) if j != fold_idx]
            )
            tr_t = torch.from_numpy(tr_idx)
            val_t = torch.from_numpy(val_idx)
            x_tr_k = x_all[tr_t]
            y_g_tr_k = y_g_all[tr_t]
            y_s_tr_k = y_s_all[tr_t]
            ids_tr_k = [ids_list[int(i)] for i in tr_idx.tolist()]
            w_tr_k = None if w_cpu is None else w_cpu[tr_t]

            g_xm_k, g_ym_k, g_w_k = _fit_closed_form_ridge(
                x_tr_k, y_g_tr_k, best_g_alpha, sample_weights=w_tr_k, device=dev
            )
            g_val_k = (x_all[val_t] - g_xm_k) @ g_w_k + g_ym_k

            n_unique_k = len(set(ids_tr_k))
            n_inner = 5 if n_unique_k >= 5 else max(2, int(n_oof_folds) - 1)
            if n_unique_k < n_inner:
                n_inner = max(2, n_unique_k)
            if use_weighted:
                g_tr_k_oof = cross_fit_oof_ridge_weighted(
                    x_tr_k,
                    y_g_tr_k,
                    ids_tr_k,
                    alpha=best_g_alpha,
                    sample_weights=w_tr_k,
                    n_folds=int(n_inner),
                    seed=int(seed) + 17 + int(fold_idx),
                    device=dev,
                )
            else:
                g_tr_k_oof = cross_fit_oof_ridge(
                    x_tr_k,
                    y_g_tr_k,
                    ids_tr_k,
                    alpha=best_g_alpha,
                    n_folds=int(n_inner),
                    seed=int(seed) + 17 + int(fold_idx),
                    device=dev,
                )
            s_xm_k, s_ym_k, s_w_k = _fit_closed_form_ridge(
                g_tr_k_oof,
                y_s_tr_k.flatten(1),
                best_s_alpha,
                sample_weights=w_tr_k,
                device=dev,
            )
            s_val_flat = (g_val_k - s_xm_k) @ s_w_k + s_ym_k
            s_val_k = enforce_zero_spatial_mean(
                s_val_flat.view(-1, int(s_shape[0]), int(s_shape[1]))
            )

            g_nested_oof[val_t] = g_val_k.detach().cpu().float()
            s_nested_oof[val_t] = s_val_k.detach().cpu().float()

        amp_stats = fit_amplitude_scales_from_oof(
            y_l12_global_train, g_nested_oof, y_l12_spatial4_train, s_nested_oof
        )
        amp_stats["amplitude_oof_provenance"] = "nested_outer_fold_isolated"
        s_sel_pred = enforce_zero_spatial_mean(s_sel_preds[best_s_alpha].detach().cpu())
        amp_stats["dev_select_global_pred_rms"] = rms_distribution_stats(g_sel_pred)
        amp_stats["dev_select_spatial_pred_rms"] = rms_distribution_stats(s_sel_pred)

        # Weight / coverage meta
        weight_report: dict[str, Any]
        if use_weighted:
            _, weight_report = inverse_subject_image_weights(train_image_ids)
            # Prefer actual provided weights' effective N
            ww = w_train.float()
            w_sum = float(ww.sum().item())
            w_sq = float((ww * ww).sum().item())
            weight_report["effective_sample_size"] = float((w_sum * w_sum) / max(w_sq, 1e-12))
            weight_report["weighted_fit"] = True
        else:
            weight_report = {
                "weighted_fit": False,
                "n_unique_images": int(len(set(str(i) for i in train_image_ids))),
                "n_observations": int(n_rows),
                "effective_sample_size": float(n_rows),
            }

        meta = {
            "provenance": str(provenance_note),
            "best_global_alpha": float(best_g_alpha),
            "best_spatial_alpha": float(best_s_alpha),
            "selected_alphas": {
                "global": float(best_g_alpha),
                "spatial": float(best_s_alpha),
            },
            "dev_select_global_cos": float(best_g_cos),
            "dev_select_spatial_4x4_cos": float(best_s_cos),
            "n_train_rows": int(n_rows),
            "n_unique_train_images": int(weight_report.get("n_unique_images", len(set(str(i) for i in train_image_ids)))),
            "n_unique_images": int(weight_report.get("n_unique_images", len(set(str(i) for i in train_image_ids)))),
            "n_observations": int(weight_report.get("n_observations", n_rows)),
            "effective_sample_size": float(weight_report.get("effective_sample_size", n_rows)),
            "per_image_subject_counts_summary": weight_report.get("per_image_count_summary"),
            "weight_report": weight_report,
            "in_dim": int(pred_sem_train_oof.shape[1]),
            "n_oof_folds": int(n_oof_folds),
            "amplitude_calibration": amp_stats,
        }
        mapper = cls(
            g_x_mean=g_x_mean,
            g_y_mean=g_y_mean,
            g_w=g_w,
            s_x_mean=s_x_mean,
            s_y_mean=s_y_mean,
            s_w=s_w,
            train_position_mean=train_position_mean,
            metadata=meta,
        )
        return mapper, meta

    def predict_components(self, pred_sem: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(global_native [B, 768], spatial_4x4 [B, 16, 768])` (unscaled)."""
        x = pred_sem.detach().float().cpu()
        g_nat = (x - self.g_x_mean) @ self.g_w + self.g_y_mean
        s4_flat = (g_nat - self.s_x_mean) @ self.s_w + self.s_y_mean
        s4 = s4_flat.view(-1, 16, 768)
        s4 = s4 - s4.mean(dim=1, keepdim=True)
        return g_nat, s4

    def predict_native_latent(
        self,
        pred_sem: torch.Tensor,
        *,
        global_scale: float = 1.0,
        spatial_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(z_native [B, 768, 16, 16], global_native [B, 768], spatial_4x4 [B, 16, 768])`."""
        g_nat, s4 = self.predict_components(pred_sem)
        z = reconstruct_native_base_latent(
            g_nat,
            s4,
            self.train_position_mean,
            global_scale=float(global_scale),
            spatial_scale=float(spatial_scale),
        )
        return z, g_nat, s4

    def save(self, path_prefix: Path) -> dict[str, str]:
        prefix = Path(path_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        st_path = prefix.with_suffix(".safetensors")
        meta_path = prefix.with_suffix(".json")
        with atomic_path(st_path) as tmp:
            save_safetensors_pt(
                {
                    "g_x_mean": self.g_x_mean.contiguous(),
                    "g_y_mean": self.g_y_mean.contiguous(),
                    "g_w": self.g_w.contiguous(),
                    "s_x_mean": self.s_x_mean.contiguous(),
                    "s_y_mean": self.s_y_mean.contiguous(),
                    "s_w": self.s_w.contiguous(),
                    "train_position_mean": self.train_position_mean.contiguous(),
                },
                str(tmp),
            )
        st_sha = sha256_file(st_path)
        payload = {**self.metadata, "safetensors_path": str(st_path), "safetensors_sha256": st_sha}
        write_json(meta_path, payload)
        return {"safetensors_path": str(st_path), "meta_path": str(meta_path), "safetensors_sha256": st_sha}

    @classmethod
    def load(cls, path_prefix: Path) -> "GlobalToSpatialBaseMapper":
        prefix = Path(path_prefix)
        st_path = prefix.with_suffix(".safetensors")
        meta_path = prefix.with_suffix(".json")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("safetensors_sha256") and meta["safetensors_sha256"] != sha256_file(st_path):
            raise ValueError(f"Mapper checkpoint SHA mismatch for {st_path}")
        d = load_safetensors_pt(str(st_path), device="cpu")
        return cls(
            g_x_mean=d["g_x_mean"],
            g_y_mean=d["g_y_mean"],
            g_w=d["g_w"],
            s_x_mean=d["s_x_mean"],
            s_y_mean=d["s_y_mean"],
            s_w=d["s_w"],
            train_position_mean=d["train_position_mean"],
            metadata=meta,
        )
