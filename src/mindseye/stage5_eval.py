"""Stage 5 evaluation suite matching Meta NeuralBench + Stage 4 metrics.

Reports:
- Single-presentation (`per_trial`) AND averaged-presentation (`per_stimulus`)
- Full-gallery retrieval AND multiple fixed, seeded 100-candidate galleries
- InverseNormalizedRank (mean & median, exact Meta `neuraltrain.metrics.InverseNormalizedRank`),
  pairwise identification (identical to inv_norm_rank_mean), Top-1, Top-5, Top-10,
  MRR, median rank, and matched-minus-mismatched cosine similarity
- Controls: shuffled EEG (derangement), matched random predictions/inputs, and
  training-mean constant baseline
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch

from mindseye.stage4_eval import sattolo_derangement


def _score_matrix(preds: np.ndarray, candidates: np.ndarray, norm_kind: str = "y") -> np.ndarray:
    """Float32 similarity matrix matching Meta `Rank._compute_sim(norm_kind='y')`."""
    x = np.asarray(preds, dtype=np.float32)
    y = np.asarray(candidates, dtype=np.float32)
    eps = 1e-15
    if norm_kind == "y":
        y_unit = y / (np.linalg.norm(y, axis=1, keepdims=True) + eps)
        return x @ y_unit.T
    if norm_kind == "xy":
        x_unit = x / (np.linalg.norm(x, axis=1, keepdims=True) + eps)
        y_unit = y / (np.linalg.norm(y, axis=1, keepdims=True) + eps)
        return x_unit @ y_unit.T
    raise ValueError(f"Unsupported norm_kind {norm_kind!r}")


def _ranks_from_scores(scores: np.ndarray, true_indices: np.ndarray) -> np.ndarray:
    """Exact mid-rank tie-breaking matching `neuraltrain.metrics.Rank._compute_ranks_from_scores`."""
    rows = np.arange(len(scores))
    true_scores = scores[rows, true_indices][:, None]
    ranks_gt = (scores > true_scores).sum(axis=1)
    ranks_ge = (scores >= true_scores).sum(axis=1) - 1
    return 0.5 * (ranks_gt + ranks_ge)


def retrieval_metrics_against_gallery(
    preds: np.ndarray,
    pred_stimulus_ids: Sequence[str],
    gallery_targets: np.ndarray,
    gallery_stimulus_ids: Sequence[str],
    *,
    norm_kind: str = "y",
) -> dict[str, float]:
    """Compute exact Meta NeuralBench + Stage 4 retrieval metrics against a candidate gallery."""
    pos = {sid: i for i, sid in enumerate(gallery_stimulus_ids)}
    true_idx = np.asarray([pos[sid] for sid in pred_stimulus_ids], dtype=np.int64)
    n_cand = len(gallery_stimulus_ids)
    if n_cand < 2:
        raise ValueError(f"Gallery requires >=2 candidates, got {n_cand}")

    scores = _score_matrix(preds, gallery_targets, norm_kind=norm_kind)
    ranks = _ranks_from_scores(scores, true_idx)  # 0-based
    inv_norm_ranks = 1.0 - ranks / float(n_cand - 1)

    # Cosine similarity diagnostics (always unit-normalized both sides for comparability)
    cos = _score_matrix(preds, gallery_targets, norm_kind="xy")
    rows = np.arange(len(cos))
    matched_cos = cos[rows, true_idx]
    mismatched_cos = (cos.sum(axis=1) - matched_cos) / float(n_cand - 1)

    return {
        "n_queries": int(len(preds)),
        "n_candidates": int(n_cand),
        "inv_norm_rank_mean": float(inv_norm_ranks.mean()),
        "inv_norm_rank_median": float(np.median(inv_norm_ranks)),
        "pairwise_identification": float(inv_norm_ranks.mean()),
        "top1": float((ranks < 1).mean()),
        "top5": float((ranks < 5).mean()),
        "top10": float((ranks < 10).mean()),
        "mrr": float((1.0 / (ranks + 1.0)).mean()),
        "median_rank": float(np.median(ranks + 1.0)),
        "mean_matched_cosine": float(matched_cos.mean()),
        "mean_mismatched_cosine": float(mismatched_cos.mean()),
        "matched_minus_mismatched": float((matched_cos - mismatched_cos).mean()),
    }


def evaluate_seeded_100way(
    preds: np.ndarray,
    pred_stimulus_ids: Sequence[str],
    gallery_targets: np.ndarray,
    gallery_stimulus_ids: Sequence[str],
    *,
    gallery_size: int = 100,
    n_galleries: int = 10,
    seed: int = 20260501,
) -> dict[str, Any]:
    """Evaluate across multiple fixed, seeded 100-candidate galleries."""
    n_total = len(gallery_stimulus_ids)
    eff_size = min(gallery_size, n_total)
    rng = np.random.default_rng(seed)
    pos = {sid: i for i, sid in enumerate(gallery_stimulus_ids)}
    pred_ids_arr = np.asarray(pred_stimulus_ids)

    runs = []
    for g in range(n_galleries):
        chosen_gal_idx = np.sort(rng.choice(n_total, size=eff_size, replace=False))
        chosen_sids = [gallery_stimulus_ids[i] for i in chosen_gal_idx]
        chosen_set = set(chosen_sids)
        q_mask = np.asarray([sid in chosen_set for sid in pred_ids_arr], dtype=bool)
        if not q_mask.any():
            continue
        m = retrieval_metrics_against_gallery(
            preds[q_mask],
            pred_ids_arr[q_mask].tolist(),
            gallery_targets[chosen_gal_idx],
            chosen_sids,
        )
        runs.append(m)

    summary = {"gallery_size": eff_size, "n_galleries": len(runs), "seed": seed}
    for key in (
        "inv_norm_rank_mean",
        "inv_norm_rank_median",
        "top1",
        "top5",
        "top10",
        "mrr",
        "median_rank",
        "matched_minus_mismatched",
    ):
        vals = np.asarray([r[key] for r in runs], dtype=np.float64)
        summary[f"{key}_mean"] = float(vals.mean())
        summary[f"{key}_std"] = float(vals.std(ddof=0))
    return summary


def average_predictions_by_stimulus(
    preds: np.ndarray, stimulus_ids: Sequence[str]
) -> tuple[np.ndarray, list[str], dict[str, int]]:
    """Average predictions per stimulus ID, preserving sorted unique order."""
    buckets: dict[str, list[int]] = {}
    for i, sid in enumerate(stimulus_ids):
        buckets.setdefault(sid, []).append(i)
    unique_ids = sorted(buckets)
    avg = np.stack([preds[buckets[sid]].mean(axis=0) for sid in unique_ids], axis=0)
    counts = {sid: len(buckets[sid]) for sid in unique_ids}
    return avg.astype(np.float32), unique_ids, counts


def full_stage5_evaluation(
    preds_scaled: np.ndarray,
    trial_stimulus_ids: Sequence[str],
    targets_scaled_by_id: dict[str, np.ndarray],
    *,
    train_mean_scaled: np.ndarray | None = None,
    seed: int = 20260501,
) -> dict[str, Any]:
    """Run complete single-trial, stimulus-averaged, 100-way, and control evaluation."""
    gallery_ids = sorted(set(trial_stimulus_ids))
    gallery_targets = np.stack([targets_scaled_by_id[sid] for sid in gallery_ids], axis=0).astype(
        np.float32
    )

    avg_preds, avg_ids, rep_counts = average_predictions_by_stimulus(preds_scaled, trial_stimulus_ids)
    counts_arr = np.asarray(list(rep_counts.values()), dtype=np.int64)

    # Controls on stimulus-averaged predictions
    perm = sattolo_derangement(len(avg_ids), seed=seed).numpy()
    shuffled_preds = avg_preds[perm]
    rng = np.random.default_rng(seed + 1)
    rand_preds = rng.normal(
        loc=float(avg_preds.mean()),
        scale=max(float(avg_preds.std()), 1e-6),
        size=avg_preds.shape,
    ).astype(np.float32)
    mean_vec = (
        np.zeros(avg_preds.shape[1], dtype=np.float32)
        if train_mean_scaled is None
        else np.asarray(train_mean_scaled, dtype=np.float32)
    )
    train_mean_preds = np.broadcast_to(mean_vec[None, :], avg_preds.shape).copy()

    # Single-presentation shuffled control
    perm_trial = sattolo_derangement(len(trial_stimulus_ids), seed=seed + 2).numpy()

    return {
        "n_trials": int(len(trial_stimulus_ids)),
        "n_unique_stimuli": int(len(gallery_ids)),
        "repetitions_per_stimulus": {
            "min": int(counts_arr.min()),
            "median": float(np.median(counts_arr)),
            "mean": float(counts_arr.mean()),
            "max": int(counts_arr.max()),
        },
        "single_presentation": {
            "full_gallery": retrieval_metrics_against_gallery(
                preds_scaled, trial_stimulus_ids, gallery_targets, gallery_ids
            ),
            "seeded_100way": evaluate_seeded_100way(
                preds_scaled, trial_stimulus_ids, gallery_targets, gallery_ids, seed=seed
            ),
            "shuffled_control_full": retrieval_metrics_against_gallery(
                preds_scaled[perm_trial], trial_stimulus_ids, gallery_targets, gallery_ids
            ),
        },
        "averaged_presentation": {
            "full_gallery": retrieval_metrics_against_gallery(
                avg_preds, avg_ids, gallery_targets, gallery_ids
            ),
            "seeded_100way": evaluate_seeded_100way(
                avg_preds, avg_ids, gallery_targets, gallery_ids, seed=seed
            ),
            "controls": {
                "shuffled_eeg_full": retrieval_metrics_against_gallery(
                    shuffled_preds, avg_ids, gallery_targets, gallery_ids
                ),
                "matched_random_full": retrieval_metrics_against_gallery(
                    rand_preds, avg_ids, gallery_targets, gallery_ids
                ),
                "train_mean_full": retrieval_metrics_against_gallery(
                    train_mean_preds, avg_ids, gallery_targets, gallery_ids
                ),
            },
        },
    }
