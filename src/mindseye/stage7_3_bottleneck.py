"""Stage 7.3 — Bottleneck attribution, sealed evaluation cohort, and all-rep mapper helpers.

Covers:
- Sealed 512-image evaluation cohort construction (`build_stage73_sealed_512_ids`) strictly
  disjoint from `train_fit`, `dev_select`, `dev_calib`, and `verify_512`.
- 7.3a latent-space error attribution & mapper error amplification decomposition
  (`compute_latent_error_metrics`, `compute_error_amplification`,
  `fit_oracle_gt_l06_to_l12_mapper`, `decide_stage74_vs_75_priority`).
- 7.3b batched all-repetition vs first-trial `mapper_holdout` observation collection,
  grouped-CV leakage verification, and pre-registered adoption decision.
- 7.3c dense ridge-alpha grid audit on `dev_select` and nested OOF.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from mindseye.cache import digest
from mindseye.stage7_predictability import RIDGE_ALPHAS, build_image_grouped_folds
from mindseye.stage6_2_rae import deterministic_seed
from mindseye.stage7_1_unified_base import (
    GlobalToSpatialBaseMapper,
    _weighted_ridge_multi_alpha_predict,
    build_stage68_verify_512_ids,
    enforce_zero_spatial_mean,
    inverse_subject_image_weights,
    reconstruct_canonical_stage71_splits,
    reconstruct_native_base_latent,
)
STAGE7_3_EXTENDED_RIDGE_ALPHAS: tuple[float, ...] = (
    1e-3,
    1e-2,
    3e-2,
    1e-1,
    3e-1,
    1.0,
    3.0,
    10.0,
    30.0,
    100.0,
    300.0,
    1e3,
    3e3,
    1e4,
    3e4,
    1e5,
    1e6,
    1e7,
)


# ---------------------------------------------------------------------------
# Sealed evaluation cohort (Governance Rule 2)
# ---------------------------------------------------------------------------


def assert_sealed_cohort_disjoint(
    sealed_ids: Sequence[str],
    *,
    train_fit_ids: Sequence[str],
    dev_select_ids: Sequence[str],
    dev_calib_ids: Sequence[str],
    verify_512_ids: Sequence[str],
) -> None:
    """Raise ValueError if `sealed_ids` has duplicates or overlaps any prior split."""
    s_list = [str(i) for i in sealed_ids]
    s_set = set(s_list)
    if len(s_set) != len(s_list):
        raise ValueError(f"sealed_ids contains duplicates: {len(s_list)} vs {len(s_set)} unique")
    for name, other in (
        ("train_fit", train_fit_ids),
        ("dev_select", dev_select_ids),
        ("dev_calib", dev_calib_ids),
        ("verify_512", verify_512_ids),
    ):
        overlap = s_set & {str(i) for i in other}
        if overlap:
            raise ValueError(
                f"sealed_ids overlaps {name} by {len(overlap)} IDs (sample: {sorted(overlap)[:5]})"
            )


def build_stage73_sealed_512_ids(
    *,
    cohort_json: Path,
    sub01_s5_neuro_cache_json: Path,
    split_seed: int = 20260501,
    n_sealed: int = 512,
    n_grid: int = 12,
) -> dict[str, Any]:
    """Deterministic sealed 512-image cohort disjoint from `train_fit`, `dev_select`,
    `dev_calib`, and `verify_512`, drawn from `shared_val_s1 ∩ dev_eval`.
    """
    splits = reconstruct_canonical_stage71_splits(
        Path(sub01_s5_neuro_cache_json), split_seed=int(split_seed)
    )
    vpack = build_stage68_verify_512_ids(
        cohort_json=Path(cohort_json),
        sub01_s5_neuro_cache_json=Path(sub01_s5_neuro_cache_json),
        split_seed=int(split_seed),
    )
    verify_set = set(vpack["verify_512_ids"])
    dev_eval_set = set(splits["dev_eval_ids"])
    forbidden = (
        set(splits["train_fit_ids"])
        | set(splits["dev_select_ids"])
        | set(splits["dev_calib_ids"])
        | verify_set
    )
    candidate_pool = sorted(
        i for i in vpack["shared_val_s1"] if i in dev_eval_set and i not in forbidden
    )
    if len(candidate_pool) < int(n_sealed):
        raise ValueError(
            f"Candidate pool too small for n_sealed={n_sealed}: only {len(candidate_pool)} images"
        )
    rng = np.random.default_rng(
        deterministic_seed("stage7_3_sealed_512", base_seed=int(split_seed))
    )
    pick = sorted(rng.choice(len(candidate_pool), size=int(n_sealed), replace=False).tolist())
    sealed_512_ids = [candidate_pool[i] for i in pick]

    assert_sealed_cohort_disjoint(
        sealed_512_ids,
        train_fit_ids=splits["train_fit_ids"],
        dev_select_ids=splits["dev_select_ids"],
        dev_calib_ids=splits["dev_calib_ids"],
        verify_512_ids=vpack["verify_512_ids"],
    )

    n_g = min(int(n_grid), len(sealed_512_ids))
    rng_g = np.random.default_rng(
        deterministic_seed("stage7_3_sealed_cohort_12", base_seed=int(split_seed))
    )
    g_pick = sorted(rng_g.choice(len(sealed_512_ids), size=n_g, replace=False).tolist())
    sealed_cohort_12_ids = [sealed_512_ids[i] for i in g_pick]

    return {
        "schema": "stage7_3_sealed_512_v1",
        "split_seed": int(split_seed),
        "candidate_pool_n": len(candidate_pool),
        "candidate_pool_digest": digest(candidate_pool),
        "sealed_512_ids": sealed_512_ids,
        "sealed_cohort_12_ids": sealed_cohort_12_ids,
        "counts": {
            "candidate_pool": len(candidate_pool),
            "sealed_512": len(sealed_512_ids),
            "sealed_cohort_12": len(sealed_cohort_12_ids),
        },
        "digests": {
            "sealed_512": digest(sealed_512_ids),
            "sealed_cohort_12": digest(sealed_cohort_12_ids),
            "verify_512_excluded": vpack["digests"]["verify_512"],
        },
        "disjointness_verified": True,
    }


# ---------------------------------------------------------------------------
# 7.3a Bottleneck attribution & error amplification
# ---------------------------------------------------------------------------


def compute_latent_error_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    train_mean: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Comprehensive latent error metrics (cosine, R², norm ratio, per-dim MSE/R² quantiles).

    Accepts `[N, D]` or `[N, ...]` tensors; flattens trailing dimensions for vector metrics.
    """
    p = pred.detach().float().cpu().reshape(int(pred.shape[0]), -1)
    y = target.detach().float().cpu().reshape(int(target.shape[0]), -1)
    if p.shape != y.shape:
        raise ValueError(f"pred shape {tuple(p.shape)} != target shape {tuple(y.shape)}")
    if int(p.shape[0]) == 0:
        raise ValueError("Empty batch passed to compute_latent_error_metrics")

    if train_mean is not None:
        mu = train_mean.detach().float().cpu().reshape(1, -1)
        if mu.shape[1] != y.shape[1]:
            raise ValueError(f"train_mean dim {mu.shape[1]} != target dim {y.shape[1]}")
    else:
        mu = y.mean(dim=0, keepdim=True)

    pc = p - mu
    yc = y - mu
    err = p - y

    raw_cos = float(F.cosine_similarity(p, y, dim=1, eps=1e-8).mean().item())
    centered_cos = float(F.cosine_similarity(pc, yc, dim=1, eps=1e-8).mean().item())

    mse_total = float((err * err).mean().item())
    rmse_total = float(np.sqrt(max(mse_total, 0.0)))
    target_var = float((yc * yc).mean().item())
    target_rms = float(np.sqrt(max(target_var, 0.0)))
    pred_var = float((pc * pc).mean().item())
    pred_rms = float(np.sqrt(max(pred_var, 0.0)))
    norm_ratio = float(pred_rms / max(target_rms, 1e-12))
    r2_total = float(1.0 - mse_total / max(target_var, 1e-12))
    rel_l2 = float(torch.linalg.norm(err).item() / max(torch.linalg.norm(yc).item(), 1e-12))

    per_dim_mse = (err * err).mean(dim=0).numpy()
    per_dim_var = (yc * yc).mean(dim=0).numpy()
    per_dim_r2 = 1.0 - per_dim_mse / np.maximum(per_dim_var, 1e-12)

    return {
        "n_samples": int(p.shape[0]),
        "n_dims": int(p.shape[1]),
        "centered_cosine": centered_cos,
        "raw_cosine": raw_cos,
        "mse_total": mse_total,
        "rmse_total": rmse_total,
        "target_centered_rms": target_rms,
        "pred_centered_rms": pred_rms,
        "centered_norm_ratio": norm_ratio,
        "r2_total": r2_total,
        "relative_l2_error": rel_l2,
        "per_dim_mse": {
            "mean": float(np.mean(per_dim_mse)),
            "p10": float(np.percentile(per_dim_mse, 10)),
            "p50": float(np.percentile(per_dim_mse, 50)),
            "p90": float(np.percentile(per_dim_mse, 90)),
            "max": float(np.max(per_dim_mse)),
        },
        "per_dim_r2": {
            "mean": float(np.mean(per_dim_r2)),
            "p10": float(np.percentile(per_dim_r2, 10)),
            "p50": float(np.percentile(per_dim_r2, 50)),
            "p90": float(np.percentile(per_dim_r2, 90)),
            "frac_positive": float(np.mean(per_dim_r2 > 0.0)),
        },
    }


def compute_error_amplification(
    *,
    pred_l06: torch.Tensor,
    gt_l06: torch.Tensor,
    pred_l12_from_pred: torch.Tensor,
    pred_l12_from_gt: torch.Tensor,
    gt_l12: torch.Tensor,
    l06_train_mean: torch.Tensor | None = None,
    l12_train_mean: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Exact additive decomposition of L12 error into clean-mapper error + propagated encoder error.

    Identity:
        e_total     = M(pred_l06) - gt_l12
        e_map_clean = M(gt_l06)   - gt_l12
        e_prop      = M(pred_l06) - M(gt_l06)
        e_total     == e_map_clean + e_prop
        mse(e_total) == mse(e_map_clean) + mse(e_prop) + 2 * mean(e_map_clean * e_prop)
    """
    pl06 = pred_l06.detach().float().cpu().reshape(int(pred_l06.shape[0]), -1)
    gl06 = gt_l06.detach().float().cpu().reshape(int(gt_l06.shape[0]), -1)
    p_from_p = pred_l12_from_pred.detach().float().cpu().reshape(int(pred_l12_from_pred.shape[0]), -1)
    p_from_g = pred_l12_from_gt.detach().float().cpu().reshape(int(pred_l12_from_gt.shape[0]), -1)
    gl12 = gt_l12.detach().float().cpu().reshape(int(gt_l12.shape[0]), -1)

    e_enc_l06 = pl06 - gl06
    e_map_clean = p_from_g - gl12
    e_prop = p_from_p - p_from_g
    e_total = p_from_p - gl12

    mse_clean = float((e_map_clean * e_map_clean).mean().item())
    mse_prop = float((e_prop * e_prop).mean().item())
    mse_cross = float((2.0 * e_map_clean * e_prop).mean().item())
    mse_total = float((e_total * e_total).mean().item())

    norm_enc_l06 = float(torch.linalg.norm(e_enc_l06).item())
    norm_prop = float(torch.linalg.norm(e_prop).item())
    operator_gain = float(norm_prop / max(norm_enc_l06, 1e-12))

    # Normalized operator gain (dimension-free: RMS ratio relative to signal RMS)
    l06_m = compute_latent_error_metrics(pl06, gl06, train_mean=l06_train_mean)
    l12_clean_m = compute_latent_error_metrics(p_from_g, gl12, train_mean=l12_train_mean)
    l12_e2e_m = compute_latent_error_metrics(p_from_p, gl12, train_mean=l12_train_mean)

    cos_retention = float(
        l12_e2e_m["centered_cosine"] / max(abs(l06_m["centered_cosine"]), 1e-12)
    )
    total_over_clean_rmse = float(
        np.sqrt(max(mse_total, 0.0)) / max(np.sqrt(max(mse_clean, 0.0)), 1e-12)
    )
    mse_clean_share = float(mse_clean / max(mse_total, 1e-12))
    mse_prop_share = float(mse_prop / max(mse_total, 1e-12))
    mse_cross_share = float(mse_cross / max(mse_total, 1e-12))

    return {
        "l06_pred_vs_gt": l06_m,
        "l12_clean_mapper_vs_gt": l12_clean_m,
        "l12_e2e_vs_gt": l12_e2e_m,
        "decomposition": {
            "mse_total": mse_total,
            "mse_mapper_clean": mse_clean,
            "mse_propagated_encoder": mse_prop,
            "mse_cross_term": mse_cross,
            "identity_residual": abs(mse_total - (mse_clean + mse_prop + mse_cross)),
            "share_mapper_clean": mse_clean_share,
            "share_propagated_encoder": mse_prop_share,
            "share_cross_term": mse_cross_share,
            "operator_gain_frobenius": operator_gain,
            "total_over_clean_rmse_ratio": total_over_clean_rmse,
            "cosine_retention_l12_over_l06": cos_retention,
            "cosine_drop_gt_l06_to_pred_l06": float(
                l12_clean_m["centered_cosine"] - l12_e2e_m["centered_cosine"]
            ),
        },
    }


def fit_oracle_gt_l06_to_l12_mapper(
    *,
    gt_l06_train: torch.Tensor,
    train_image_ids: Sequence[str],
    y_l12_global_train: torch.Tensor,
    y_l12_spatial4_train: torch.Tensor,
    gt_l06_select: torch.Tensor,
    y_l12_global_select: torch.Tensor,
    y_l12_spatial4_select: torch.Tensor,
    train_position_mean: torch.Tensor,
    alphas: Sequence[float] = RIDGE_ALPHAS,
    n_oof_folds: int = 5,
    seed: int = 33,
    device: torch.device | str = "cpu",
) -> tuple[GlobalToSpatialBaseMapper, dict[str, Any]]:
    """Fit a clean-input ridge mapper `GT L06 -> GT L12` on `mapper_holdout` unique images.

    Separates intrinsic linear L06→L12 information loss from neural-noise shrinkage.
    """
    return GlobalToSpatialBaseMapper.fit_prediction_aware(
        pred_sem_train_oof=gt_l06_train,
        train_image_ids=train_image_ids,
        y_l12_global_train=y_l12_global_train,
        y_l12_spatial4_train=y_l12_spatial4_train,
        pred_sem_select=gt_l06_select,
        y_l12_global_select=y_l12_global_select,
        y_l12_spatial4_select=y_l12_spatial4_select,
        train_position_mean=train_position_mean,
        alphas=alphas,
        n_oof_folds=int(n_oof_folds),
        seed=int(seed),
        device=device,
        provenance_note="oracle_gt_l06_to_l12_clean_ridge",
        sample_weights=None,
    )


def decide_stage74_vs_75_priority(
    *,
    oracle_c2w: float,
    gt_l06_neural_mapper_c2w: float,
    gt_l06_oracle_mapper_c2w: float | None,
    pred_l06_neural_mapper_c2w: float,
    l06_centered_cos: float,
    l12_clean_centered_cos: float,
    l12_e2e_centered_cos: float,
) -> dict[str, Any]:
    """Quantify encoder vs mapper ConvNeXt drop from oracle and prioritize Stage 7.4 vs 7.5.

    - `mapper_ceiling_drop`: ConvNeXt drop from GT L12 oracle to GT L06 → mapper → L12.
    - `encoder_drop`: ConvNeXt drop from GT L06 → mapper → L12 to Pred L06 → mapper → L12.
    """
    total_gap = max(1e-9, float(oracle_c2w) - float(pred_l06_neural_mapper_c2w))
    mapper_drop = max(0.0, float(oracle_c2w) - float(gt_l06_neural_mapper_c2w))
    encoder_drop = max(0.0, float(gt_l06_neural_mapper_c2w) - float(pred_l06_neural_mapper_c2w))
    mapper_share = float(mapper_drop / total_gap)
    encoder_share = float(encoder_drop / total_gap)

    oracle_mapper_drop = (
        max(0.0, float(oracle_c2w) - float(gt_l06_oracle_mapper_c2w))
        if gt_l06_oracle_mapper_c2w is not None
        else None
    )
    shrinkage_drop = (
        max(0.0, float(gt_l06_oracle_mapper_c2w) - float(gt_l06_neural_mapper_c2w))
        if gt_l06_oracle_mapper_c2w is not None
        else None
    )

    if encoder_share >= 0.60:
        priority = "stage_7_4_encoder_pretraining"
        verdict = "encoder_limited"
        rationale = (
            f"Encoder drop ({encoder_drop*100:.1f} pts, {encoder_share*100:.0f}% of total gap from oracle) "
            f"dominates mapper drop ({mapper_drop*100:.1f} pts, {mapper_share*100:.0f}%). "
            f"Prioritize Stage 7.4 (masked EEG encoder pretraining); Stage 7.5 (MLP mapper) is lower priority."
        )
    elif mapper_share >= 0.60:
        priority = "stage_7_5_mlp_mapper"
        verdict = "mapper_limited"
        rationale = (
            f"Mapper ceiling drop ({mapper_drop*100:.1f} pts, {mapper_share*100:.0f}% of total gap from oracle) "
            f"dominates encoder drop ({encoder_drop*100:.1f} pts, {encoder_share*100:.0f}%). "
            f"Prioritize Stage 7.5 (learned MLP mapper) before Stage 7.4."
        )
    else:
        priority = "stage_7_4_encoder_pretraining"
        verdict = "mixed_encoder_and_mapper"
        rationale = (
            f"Both encoder ({encoder_drop*100:.1f} pts, {encoder_share*100:.0f}%) and mapper "
            f"({mapper_drop*100:.1f} pts, {mapper_share*100:.0f}%) contribute substantially. "
            f"Follow default order (7.4 encoder pretraining first, then 7.5 MLP mapper)."
        )

    return {
        "verdict": verdict,
        "recommended_next_stage": priority,
        "oracle_c2w": float(oracle_c2w),
        "gt_l06_oracle_mapper_c2w": None if gt_l06_oracle_mapper_c2w is None else float(gt_l06_oracle_mapper_c2w),
        "gt_l06_neural_mapper_c2w": float(gt_l06_neural_mapper_c2w),
        "pred_l06_neural_mapper_c2w": float(pred_l06_neural_mapper_c2w),
        "total_c2w_gap": float(oracle_c2w - pred_l06_neural_mapper_c2w),
        "mapper_c2w_drop": float(mapper_drop),
        "encoder_c2w_drop": float(encoder_drop),
        "intrinsic_l06_to_l12_c2w_drop": oracle_mapper_drop,
        "shrinkage_c2w_drop": shrinkage_drop,
        "mapper_gap_share": mapper_share,
        "encoder_gap_share": encoder_share,
        "latent_cosines": {
            "l06_pred_vs_gt": float(l06_centered_cos),
            "l12_clean_mapper_vs_gt": float(l12_clean_centered_cos),
            "l12_e2e_vs_gt": float(l12_e2e_centered_cos),
        },
        "rationale": rationale,
    }


# ---------------------------------------------------------------------------
# 7.3b All-repetition mapper observation builder & grouped CV verification
# ---------------------------------------------------------------------------


def assert_grouped_folds_no_image_leakage(
    image_ids: Sequence[str],
    folds: Sequence[np.ndarray],
) -> None:
    """Verify every observation index is covered once and no image_id spans multiple folds."""
    ids = [str(i) for i in image_ids]
    seen_indices: set[int] = set()
    seen_images: set[str] = set()
    for f_idx, idxs in enumerate(folds):
        fold_imgs: set[str] = set()
        for raw_i in idxs.tolist():
            i = int(raw_i)
            if i in seen_indices:
                raise AssertionError(f"Duplicate row index {i} across folds")
            seen_indices.add(i)
            fold_imgs.add(ids[i])
        overlap = seen_images & fold_imgs
        if overlap:
            raise AssertionError(
                f"Image leakage across folds at fold {f_idx}: {len(overlap)} shared images"
            )
        seen_images |= fold_imgs
    if len(seen_indices) != len(ids):
        raise AssertionError(f"Folds cover {len(seen_indices)} rows != {len(ids)}")


def collect_mapper_holdout_observations(
    *,
    train_subjects: Sequence[str],
    mapper_holdout_ids: Sequence[str],
    subj_train_img_to_trials: Mapping[str, Mapping[str, Sequence[int]]],
    predict_rows_fn: Any,
    inverse_transform_fn: Any,
    mode: str = "all_reps",
) -> dict[str, Any]:
    """Collect batched `mapper_holdout` neural predictions for `first_trial` or `all_reps`.

    `predict_rows_fn(subj, row_indices)` returns a `[M, 768]` tensor of standardized `reg`
    predictions for that subject in exact `row_indices` order.
    """
    if mode not in ("first_trial", "all_reps"):
        raise ValueError(f"mode must be 'first_trial' or 'all_reps', got {mode!r}")

    holdout = sorted({str(i) for i in mapper_holdout_ids})
    pred_chunks: list[torch.Tensor] = []
    image_ids_tr: list[str] = []
    subject_ids_tr: list[str] = []
    trial_indices_tr: list[int] = []
    per_subj_images: dict[str, int] = {s: 0 for s in train_subjects}
    per_subj_trials: dict[str, int] = {s: 0 for s in train_subjects}
    rep_hist: Counter[int] = Counter()
    n_subj_img_pairs = 0

    for subj in train_subjects:
        img_map = subj_train_img_to_trials.get(subj, {})
        subj_rows: list[int] = []
        subj_iids: list[str] = []
        for iid in holdout:
            trials = img_map.get(iid)
            if not trials:
                continue
            per_subj_images[subj] += 1
            n_subj_img_pairs += 1
            chosen = [int(trials[0])] if mode == "first_trial" else [int(t) for t in trials]
            rep_hist[len(chosen)] += 1
            per_subj_trials[subj] += len(chosen)
            for t in chosen:
                subj_rows.append(t)
                subj_iids.append(iid)
        if not subj_rows:
            continue
        reg_std = predict_rows_fn(subj, subj_rows)
        reg_nat = inverse_transform_fn(reg_std).detach().float().cpu()
        if int(reg_nat.shape[0]) != len(subj_rows):
            raise RuntimeError(
                f"{subj}: predict_rows_fn returned {int(reg_nat.shape[0])} rows, expected {len(subj_rows)}"
            )
        pred_chunks.append(reg_nat)
        image_ids_tr.extend(subj_iids)
        subject_ids_tr.extend([subj] * len(subj_rows))
        trial_indices_tr.extend(subj_rows)

    if not pred_chunks:
        raise RuntimeError(f"collect_mapper_holdout_observations({mode}): zero observations collected")

    pred_sem = torch.cat(pred_chunks, dim=0)
    sample_weights, weight_report = inverse_subject_image_weights(image_ids_tr)
    # Verify grouped CV will keep all repetitions of each image in the same fold
    n_unique = int(weight_report["n_unique_images"])
    if n_unique >= 2:
        n_f = min(5, n_unique)
        folds = build_image_grouped_folds(image_ids_tr, n_folds=n_f, seed=33)
        assert_grouped_folds_no_image_leakage(image_ids_tr, folds)

    per_subj_summary = {
        s: {
            "unique_images": int(per_subj_images[s]),
            "observations": int(per_subj_trials[s]),
            "mean_reps_per_image": float(per_subj_trials[s] / max(1, per_subj_images[s])),
        }
        for s in train_subjects
    }

    return {
        "mode": mode,
        "pred_sem": pred_sem,
        "image_ids": image_ids_tr,
        "subject_ids": subject_ids_tr,
        "trial_indices": trial_indices_tr,
        "sample_weights": sample_weights,
        "weight_report": weight_report,
        "n_unique_images": n_unique,
        "n_subject_image_pairs": int(n_subj_img_pairs),
        "n_observations": int(len(image_ids_tr)),
        "effective_sample_size": float(weight_report["effective_n"]),
        "mean_reps_per_subj_image": float(len(image_ids_tr) / max(1, n_subj_img_pairs)),
        "per_subject_coverage": per_subj_summary,
        "rep_multiplicity_histogram": {str(k): int(v) for k, v in sorted(rep_hist.items())},
    }


MAPPER_ALL_REPS_MIN_GAIN = 0.005  # pre-registered: ConvNeXt first-trial gain must exceed 0.5 pt
MAPPER_ALL_REPS_MAX_PIX_SSIM_DROP = 0.01  # pre-registered: pixel residual / SSIM drop must be <= 0.01


def decide_mapper_all_reps_adoption(
    *,
    first_trial_first_c2w: float,
    all_reps_first_c2w: float,
    first_trial_avg_c2w: float,
    all_reps_avg_c2w: float,
    first_trial_first_pix: float,
    all_reps_first_pix: float,
    first_trial_first_ssim: float,
    all_reps_first_ssim: float,
    delta_first_c2w_ci: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Pre-registered Stage 7.3b adoption rule (mapper_all_reps vs mapper_first_trial).

    Adopt iff the ConvNeXt first-trial locked gain exceeds 0.5 pt, its paired 95% CI excludes 0,
    and the pixel residual and SSIM drops are each <= 0.01. If the gain is <= 0.5 pt, the
    conclusion is that the QC-retained repetition count is the binding constraint.
    `avg` deltas are reported for information only (not part of the rule).
    """
    d_first = float(all_reps_first_c2w - first_trial_first_c2w)
    d_avg = float(all_reps_avg_c2w - first_trial_avg_c2w)
    d_pix = float(all_reps_first_pix - first_trial_first_pix)
    d_ssim = float(all_reps_first_ssim - first_trial_first_ssim)
    ci_lo = None if not delta_first_c2w_ci else float(delta_first_c2w_ci.get("ci_low", 0.0))
    ci_hi = None if not delta_first_c2w_ci else float(delta_first_c2w_ci.get("ci_high", 0.0))
    ci_excl_zero_pos = bool(ci_lo is not None and ci_lo > 0.0)
    gain_ok = bool(d_first > MAPPER_ALL_REPS_MIN_GAIN)
    guard_ok = bool(d_pix >= -MAPPER_ALL_REPS_MAX_PIX_SSIM_DROP and d_ssim >= -MAPPER_ALL_REPS_MAX_PIX_SSIM_DROP)
    adopt = bool(gain_ok and ci_excl_zero_pos and guard_ok)
    if adopt:
        classification = "adopt_mapper_all_reps"
    elif not gain_ok:
        classification = "qc_retained_repetition_count_is_binding_constraint"
    else:
        classification = "gain_above_0p5pt_but_ci_or_pixel_ssim_guard_failed"
    return {
        "adopt_mapper_all_reps": adopt,
        "classification": classification,
        "delta_first_locked_convnext_2way": d_first,
        "delta_avg_locked_convnext_2way": d_avg,
        "delta_first_locked_pixel_residual_r": d_pix,
        "delta_first_locked_ssim": d_ssim,
        "delta_first_c2w_ci_low": ci_lo,
        "delta_first_c2w_ci_high": ci_hi,
        "ci_excludes_zero_positive": ci_excl_zero_pos,
        "checks": {"gain_gt_0p5pt": gain_ok, "ci_excludes_zero": ci_excl_zero_pos, "pixel_ssim_guard_ok": guard_ok},
        "thresholds": {"min_gain": MAPPER_ALL_REPS_MIN_GAIN, "max_pix_ssim_drop": MAPPER_ALL_REPS_MAX_PIX_SSIM_DROP},
    }


# ---------------------------------------------------------------------------
# 7.3c Ridge alpha curve audit (dev_select only)
# ---------------------------------------------------------------------------


def audit_ridge_alpha_curve(
    *,
    pred_sem_train: torch.Tensor,
    train_image_ids: Sequence[str],
    y_l12_global_train: torch.Tensor,
    y_l12_spatial4_train: torch.Tensor,
    pred_sem_select: torch.Tensor,
    y_l12_global_select: torch.Tensor,
    y_l12_spatial4_select: torch.Tensor,
    sample_weights: torch.Tensor | None = None,
    base_alphas: Sequence[float] = RIDGE_ALPHAS,
    extended_alphas: Sequence[float] = STAGE7_3_EXTENDED_RIDGE_ALPHAS,
    n_oof_folds: int = 5,
    seed: int = 33,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Audit full global & spatial ridge alpha curves on `dev_select` to confirm no underfit
    or boundary saturation in `RIDGE_ALPHAS`."""
    from mindseye.stage7_1_unified_base import _normalize_sample_weights, cross_fit_oof_ridge_weighted

    dev = torch.device(device)
    n_rows = int(pred_sem_train.shape[0])
    w_train = _normalize_sample_weights(sample_weights, n_rows, device=torch.device("cpu"))
    if w_train is not None:
        y_g_mu = (
            (w_train[:, None] * y_l12_global_train.float()).sum(dim=0, keepdim=True)
            / max(float(w_train.sum().item()), 1e-12)
        ).to(dev)
    else:
        y_g_mu = y_l12_global_train.float().mean(dim=0, keepdim=True).to(dev)
    y_g_sel_c = y_l12_global_select.to(device=dev, dtype=torch.float32) - y_g_mu

    all_alphas = sorted({float(a) for a in base_alphas} | {float(a) for a in extended_alphas})
    g_preds = _weighted_ridge_multi_alpha_predict(
        pred_sem_train,
        y_l12_global_train,
        pred_sem_select,
        alphas=all_alphas,
        sample_weights=w_train,
        device=dev,
    )
    g_curve: list[dict[str, float]] = []
    for a in all_alphas:
        pc = g_preds[a].to(dev) - y_g_mu
        cos = float(F.cosine_similarity(pc, y_g_sel_c, dim=1, eps=1e-8).mean().item())
        mse = float(((g_preds[a].to(dev) - y_l12_global_select.to(dev)) ** 2).mean().item())
        g_curve.append({"alpha": float(a), "dev_select_cos": cos, "dev_select_mse": mse, "in_base_grid": float(a in set(base_alphas))})

    base_set = {float(a) for a in base_alphas}
    best_g_base = max((r for r in g_curve if r["alpha"] in base_set), key=lambda r: r["dev_select_cos"])
    best_g_ext = max(g_curve, key=lambda r: r["dev_select_cos"])

    # Stage 2 OOF at base-grid best global alpha
    g_oof = cross_fit_oof_ridge_weighted(
        pred_sem_train,
        y_l12_global_train,
        train_image_ids,
        alpha=float(best_g_base["alpha"]),
        sample_weights=w_train,
        n_folds=int(n_oof_folds),
        seed=int(seed),
        device=dev,
    )
    g_sel_best = g_preds[float(best_g_base["alpha"])].detach().cpu()
    s_preds = _weighted_ridge_multi_alpha_predict(
        g_oof,
        y_l12_spatial4_train,
        g_sel_best,
        alphas=all_alphas,
        sample_weights=w_train,
        device=dev,
    )
    y_s_sel = y_l12_spatial4_select.to(device=dev, dtype=torch.float32)
    y_s_zm = (y_s_sel - y_s_sel.mean(dim=1, keepdim=True)).flatten(1)
    s_curve: list[dict[str, float]] = []
    for a in all_alphas:
        p = s_preds[a].to(dev)
        p_zm = (p - p.mean(dim=1, keepdim=True)).flatten(1)
        cos = float(F.cosine_similarity(p_zm, y_s_zm, dim=1, eps=1e-8).mean().item())
        mse = float(((p - y_s_sel) ** 2).mean().item())
        s_curve.append({"alpha": float(a), "dev_select_cos": cos, "dev_select_mse": mse, "in_base_grid": float(a in base_set)})

    best_s_base = max((r for r in s_curve if r["alpha"] in base_set), key=lambda r: r["dev_select_cos"])
    best_s_ext = max(s_curve, key=lambda r: r["dev_select_cos"])

    base_min, base_max = min(base_set), max(base_set)
    return {
        "global": {
            "best_base_alpha": float(best_g_base["alpha"]),
            "best_base_cos": float(best_g_base["dev_select_cos"]),
            "best_extended_alpha": float(best_g_ext["alpha"]),
            "best_extended_cos": float(best_g_ext["dev_select_cos"]),
            "delta_extended_minus_base": float(best_g_ext["dev_select_cos"] - best_g_base["dev_select_cos"]),
            "strictly_interior_in_base_grid": bool(base_min < float(best_g_base["alpha"]) < base_max),
            "curve": g_curve,
        },
        "spatial": {
            "best_base_alpha": float(best_s_base["alpha"]),
            "best_base_cos": float(best_s_base["dev_select_cos"]),
            "best_extended_alpha": float(best_s_ext["alpha"]),
            "best_extended_cos": float(best_s_ext["dev_select_cos"]),
            "delta_extended_minus_base": float(best_s_ext["dev_select_cos"] - best_s_base["dev_select_cos"]),
            "strictly_interior_in_base_grid": bool(base_min < float(best_s_base["alpha"]) < base_max),
            "curve": s_curve,
        },
    }
