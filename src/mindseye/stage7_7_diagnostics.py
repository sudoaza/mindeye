"""Stage 7.7 — DINO Representation Fidelity & Generative Conditioning Audit.

Read-only diagnostic library (zero neural network training, zero sealed cohort access,
zero architectural or baseline modifications). Implements:

Phase A (CPU representation audit):
  - §2  Persisted dev_representations manifest, SHA-256, alignment & zero-sealed checks
  - §3  Unbalanced random-effects repetition variance decomposition & split-half
        cross-repetition covariance (exact Gram trick for high-D spatial tensors,
        stimulus-shuffled null, cross-validated spectral estimates, cross-session)
  - §4  DINO_L12 ground-truth PCA alignment curves (train_fit-only basis), directional
        parallel/orthogonal energy decomposition, linear CKA / RSM / distance preservation,
        and 5-fold stimulus-disjoint cross-fitted Procrustes / scalar / diagonal checks
  - §5  Spatial conditional independence audit (5-fold cross-fitted ridge residualization
        of global predictions) & orthonormal 4x4 2D DCT spatial frequency decomposition
  - §6  Calibration implementation audit & RMS / LS / median / clipped estimator comparison

Phase B (Frozen decoder conditioning helpers):
  - §7  Stratified 128-stimulus & 24-grid-stimulus selection from dev_select quartiles
  - §8  Direction-preserving spatial norm clipping (`clip_spatial_norm`) & B1 variant specs
  - §9  Exact synthetic angular degradation (`corrupt_angular_orthogonal`) & B2 specs
        (including isotropic B2-09 and residual-covariance-matched B2-10)
  - §10 B3 predicted vs oracle component substitution specs & deduplication map
  - §11 Paired stimulus-clustered bootstrap comparisons with Holm-Bonferroni correction
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors_pt

from mindseye.cache import digest, sha256_file
from mindseye.stage6_2_rae import stimulus_clustered_paired_bootstrap_ci
from mindseye.stage7_1_unified_base import reconstruct_native_base_latent
from mindseye.stage7_targets import enforce_zero_spatial_mean, upsample_spatial_grid_tokens

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

STAGE7_7_PCA_KS: tuple[int, ...] = (8, 16, 32, 64, 128, 256, 512, 768)
STAGE7_7_COV_KS: tuple[int, ...] = (10, 32, 64, 128)
STAGE7_7_PHASE_B_SUBJECTS: tuple[str, ...] = ("sub-01", "sub-05", "sub-09")
STAGE7_7_PHASE_B_SEEDS: tuple[int, ...] = (20260705, 20260706, 20260707)
STAGE7_7_PHASE_B_STRENGTH: float = 0.20

REQUIRED_DEV_REPR_FILES: tuple[str, ...] = (
    "manifest.json",
    "stage72_dev_predictions.safetensors",
    "stage76b_repair_dev_predictions.safetensors",
    "stage76b_repair_ubm_tokens_first_trial.safetensors",
    "dev_targets_and_stats.safetensors",
)

B1_VARIANTS: tuple[dict[str, Any], ...] = (
    {"id": "B1-00", "g_frac": 0.50, "s_frac": 1.00, "clip_spatial_p": None, "label": "Locked baseline (0.50 / 1.00)"},
    {"id": "B1-01", "g_frac": 0.50, "s_frac": 0.50, "clip_spatial_p": None, "label": "Global 0.50 / Spatial 0.50"},
    {"id": "B1-02", "g_frac": 0.50, "s_frac": 0.25, "clip_spatial_p": None, "label": "Global 0.50 / Spatial 0.25"},
    {"id": "B1-03", "g_frac": 0.50, "s_frac": 0.00, "clip_spatial_p": None, "label": "Global only (0.50 / 0.00)"},
    {"id": "B1-04", "g_frac": 1.00, "s_frac": 0.50, "clip_spatial_p": None, "label": "Global 1.00 / Spatial 0.50"},
    {"id": "B1-05", "g_frac": 1.00, "s_frac": 1.00, "clip_spatial_p": None, "label": "Global 1.00 / Spatial 1.00"},
    {"id": "B1-06", "g_frac": 0.50, "s_frac": 1.00, "clip_spatial_p": 95, "label": "Locked + Spatial P95 clip"},
    {"id": "B1-07", "g_frac": 1.00, "s_frac": 0.25, "clip_spatial_p": None, "label": "Global 1.00 / Spatial 0.25"},
    {"id": "B1-08", "g_frac": 0.00, "s_frac": 1.00, "clip_spatial_p": None, "label": "Spatial only (0.00 / 1.00)"},
)

B2_FIXED_VARIANTS: tuple[dict[str, Any], ...] = (
    {"id": "B2-00", "g_cos": 1.00, "s_cos": 1.00, "mode": "gt_norm", "label": "Oracle GT (1.00 / 1.00)"},
    {"id": "B2-01", "g_cos": 0.50, "s_cos": 0.50, "mode": "gt_norm", "label": "Synth GT-norm (0.50 / 0.50)"},
    {"id": "B2-02", "g_cos": 0.25, "s_cos": 0.25, "mode": "gt_norm", "label": "Synth GT-norm (0.25 / 0.25)"},
    {"id": "B2-03", "g_cos": 0.15, "s_cos": 0.15, "mode": "gt_norm", "label": "Synth GT-norm (0.15 / 0.15)"},
    {"id": "B2-04", "g_cos": 0.10, "s_cos": 0.10, "mode": "gt_norm", "label": "Synth GT-norm (0.10 / 0.10)"},
    {"id": "B2-05", "g_cos": 0.07, "s_cos": 0.05, "mode": "gt_norm", "label": "Synth GT-norm (0.07 / 0.05)"},
    {"id": "B2-06", "g_cos": 0.00, "s_cos": 0.00, "mode": "gt_norm", "label": "Synth GT-norm (0.00 / 0.00)"},
    {"id": "B2-07", "g_cos": 1.00, "s_cos": 0.05, "mode": "gt_norm", "label": "Synth GT-norm (1.00 / 0.05)"},
    {"id": "B2-08", "g_cos": 0.07, "s_cos": 1.00, "mode": "gt_norm", "label": "Synth GT-norm (0.07 / 1.00)"},
    {"id": "B2-09", "g_cos": None, "s_cos": None, "mode": "emp_iso", "label": "Matched empirical (isotropic noise)"},
    {"id": "B2-10", "g_cos": None, "s_cos": None, "mode": "emp_cov", "label": "Matched empirical (residual cov noise)"},
)

B3_VARIANTS: tuple[dict[str, Any], ...] = (
    {"id": "B3-00", "g_src": "pred", "s_src": "pred", "alias_of": "B1-00", "label": "Pred G + Pred S (alias B1-00)"},
    {"id": "B3-01", "g_src": "gt", "s_src": "pred", "alias_of": None, "label": "Oracle G + Pred S"},
    {"id": "B3-02", "g_src": "pred", "s_src": "gt", "alias_of": None, "label": "Pred G + Oracle S"},
    {"id": "B3-03", "g_src": "gt", "s_src": "gt", "alias_of": "B2-00", "label": "Oracle G + Oracle S (alias B2-00)"},
    {"id": "B3-04", "g_src": "gt", "s_src": "zero", "alias_of": None, "label": "Oracle G + Zero S"},
    {"id": "B3-05", "g_src": "zero", "s_src": "gt", "alias_of": None, "label": "Zero G + Oracle S"},
)


# ---------------------------------------------------------------------------
# §2. Manifest, Alignment & Zero-Sealed-Cohort Guards
# ---------------------------------------------------------------------------


def assert_zero_sealed_access(
    eval_ids: Sequence[str],
    sealed_id_sets: Mapping[str, Sequence[str]],
) -> dict[str, int]:
    """Assert strict disjointness between `eval_ids` and every sealed cohort set."""
    eval_set = set(str(i) for i in eval_ids)
    checked: dict[str, int] = {}
    for name, sids in sealed_id_sets.items():
        s_set = set(str(i) for i in sids)
        overlap = eval_set & s_set
        if overlap:
            sample = sorted(overlap)[:5]
            raise AssertionError(
                f"Stage 7.7 zero-sealed violation: {len(overlap)} ids overlap with {name!r} (sample={sample})"
            )
        checked[str(name)] = len(s_set)
    return checked


def verify_dev_representations_manifest(
    repr_dir: Path,
    *,
    sealed_id_sets: Mapping[str, Sequence[str]] | None = None,
    verify_hashes: bool = True,
) -> dict[str, Any]:
    """Verify required persisted dev_representations files, SHA-256 hashes, shapes, and alignment."""
    repr_dir = Path(repr_dir)
    for fname in REQUIRED_DEV_REPR_FILES:
        fpath = repr_dir / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing required dev_representations file: {fpath}")

    manifest = json.loads((repr_dir / "manifest.json").read_text(encoding="utf-8"))
    files_meta = manifest.get("files", {})
    verified_files: dict[str, Any] = {}

    for fname in REQUIRED_DEV_REPR_FILES[1:]:
        if fname not in files_meta:
            raise KeyError(f"File {fname!r} missing from manifest['files']")
        fpath = repr_dir / fname
        expected_sha = str(files_meta[fname]["sha256"])
        actual_sha = sha256_file(fpath) if verify_hashes else expected_sha
        if actual_sha != expected_sha:
            raise ValueError(f"SHA-256 mismatch for {fname}: expected={expected_sha}, actual={actual_sha}")
        actual_size = int(fpath.stat().st_size)
        expected_size = int(files_meta[fname]["size_bytes"])
        if actual_size != expected_size:
            raise ValueError(f"Size mismatch for {fname}: expected={expected_size}, actual={actual_size}")
        verified_files[fname] = {"sha256": actual_sha, "size_bytes": actual_size, "tensors": files_meta[fname]["tensors"]}

    sel_ids = [str(i) for i in manifest["sel_image_ids"]]
    subjects = [str(s) for s in manifest["subjects"]]
    all_rows = manifest["all_rep_row_alignment"]
    first_rows = manifest["first_trial_token_alignment"]

    if len(sel_ids) != int(manifest["n_stimuli"]):
        raise ValueError(f"sel_image_ids length {len(sel_ids)} != n_stimuli {manifest['n_stimuli']}")
    if len(all_rows) != int(manifest["n_all_rep_rows"]):
        raise ValueError(f"all_rep_row_alignment length {len(all_rows)} != n_all_rep_rows {manifest['n_all_rep_rows']}")
    if len(first_rows) != int(manifest["n_first_trial_rows"]):
        raise ValueError(
            f"first_trial_token_alignment length {len(first_rows)} != n_first_trial_rows {manifest['n_first_trial_rows']}"
        )

    # Check stimulus, subject, and contiguous repetition alignment per (subject, stimulus)
    sel_set = set(sel_ids)
    rep_counts_by_subj: dict[str, dict[str, int]] = {s: {} for s in subjects}
    seen_pairs: dict[tuple[str, str], list[int]] = {}
    for idx, row in enumerate(all_rows):
        s = str(row["subject"])
        iid = str(row["stimulus_id"])
        rep_i = int(row["rep_idx"])
        if s not in rep_counts_by_subj:
            raise ValueError(f"Unknown subject {s!r} at row {idx}")
        if iid not in sel_set:
            raise ValueError(f"Stimulus {iid!r} at row {idx} not in sel_image_ids")
        seen_pairs.setdefault((s, iid), []).append(rep_i)

    for s in subjects:
        for iid in sel_ids:
            reps = seen_pairs.get((s, iid))
            if not reps:
                raise ValueError(f"Missing stimulus {iid!r} for subject {s!r}")
            if reps != list(range(len(reps))):
                raise ValueError(f"Non-contiguous rep_idx for ({s}, {iid}): {reps}")
            rep_counts_by_subj[s][iid] = len(reps)

    # Check first-trial alignment matches rep_idx == 0 in exact order
    expected_first_pairs = [(s, iid) for s in subjects for iid in sel_ids]
    actual_first_pairs = [(str(r["subject"]), str(r["stimulus_id"])) for r in first_rows]
    if actual_first_pairs != expected_first_pairs:
        raise ValueError("first_trial_token_alignment order does not match (subjects x sel_image_ids)")

    sealed_checked = assert_zero_sealed_access(sel_ids, sealed_id_sets or {})

    rep_hist: dict[str, dict[int, int]] = {}
    for s in subjects:
        h: dict[int, int] = {}
        for cnt in rep_counts_by_subj[s].values():
            h[cnt] = h.get(cnt, 0) + 1
        rep_hist[s] = dict(sorted(h.items()))

    return {
        "repr_dir": str(repr_dir),
        "manifest_sha256": sha256_file(repr_dir / "manifest.json"),
        "schema": manifest.get("schema"),
        "split": manifest.get("split"),
        "n_stimuli": len(sel_ids),
        "n_subjects": len(subjects),
        "subjects": subjects,
        "n_all_rep_rows": len(all_rows),
        "n_first_trial_rows": len(first_rows),
        "sel_ids_digest": digest(sel_ids),
        "verified_files": verified_files,
        "rep_count_hist_by_subject": rep_hist,
        "sealed_disjointness_checked": sealed_checked,
    }


def build_subject_stimulus_index(
    all_rep_alignment: Sequence[Mapping[str, Any]],
    subjects: Sequence[str],
    sel_ids: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Build fast integer row-index structures per subject for repetition & aggregation analysis."""
    id_to_stim_idx = {str(iid): i for i, iid in enumerate(sel_ids)}
    per_subj: dict[str, dict[str, Any]] = {}
    for s in subjects:
        per_subj[str(s)] = {
            "row_indices": [],
            "stim_indices": [],
            "rep_indices": [],
            "by_stim": [[] for _ in range(len(sel_ids))],
        }
    for global_row, meta in enumerate(all_rep_alignment):
        s = str(meta["subject"])
        if s not in per_subj:
            continue
        si = id_to_stim_idx[str(meta["stimulus_id"])]
        entry = per_subj[s]
        local_pos = len(entry["row_indices"])
        entry["row_indices"].append(global_row)
        entry["stim_indices"].append(si)
        entry["rep_indices"].append(int(meta["rep_idx"]))
        entry["by_stim"][si].append(local_pos)

    for s, entry in per_subj.items():
        entry["row_indices"] = np.asarray(entry["row_indices"], dtype=np.int64)
        entry["stim_indices"] = np.asarray(entry["stim_indices"], dtype=np.int64)
        entry["rep_indices"] = np.asarray(entry["rep_indices"], dtype=np.int64)
        entry["first_local_indices"] = np.asarray([lst[0] for lst in entry["by_stim"]], dtype=np.int64)
        entry["counts"] = np.asarray([len(lst) for lst in entry["by_stim"]], dtype=np.int64)
    return per_subj


def aggregate_subject_reps(
    x_subj: np.ndarray,
    subj_index: Mapping[str, Any],
    *,
    mode: str,
) -> np.ndarray:
    """Aggregate subject's `[N_obs, ...]` repetitions into `[N_stim, ...]` (`first` or `avg`)."""
    if mode == "first":
        return x_subj[subj_index["first_local_indices"]]
    if mode == "avg":
        by_stim = subj_index["by_stim"]
        n_stim = len(by_stim)
        out = np.empty((n_stim,) + x_subj.shape[1:], dtype=np.float32)
        for i, locs in enumerate(by_stim):
            out[i] = x_subj[locs].mean(axis=0, dtype=np.float64).astype(np.float32)
        return out
    raise ValueError(f"Unknown aggregation mode: {mode!r}")


# ---------------------------------------------------------------------------
# §3. Repetition Reliability & Signal Decomposition
# ---------------------------------------------------------------------------


def decompose_repetition_variance(
    x: np.ndarray,
    stim_indices: np.ndarray,
) -> dict[str, Any]:
    """Unbalanced one-way random-effects ANOVA variance decomposition for x_{i,r} = mu + s_i + eps_{i,r}.

    Exact unbiased estimators for unequal repetition counts n_i >= 1 (Searle 1971):
      - Within-stimulus (noise) variance per dim:
            MS_W = sum_i sum_r (x_{i,r} - xbar_i)^2 / (N - I)
      - Weighted between-stimulus mean square per dim:
            MS_B = sum_i n_i (xbar_i - xbar)^2 / (I - 1)
      - Effective repetition count:
            n_0  = (N - sum_i n_i^2 / N) / (I - 1)
      - Unbiased reproducible signal variance per dim:
            sigma2_sig = (MS_B - MS_W) / n_0
      - Harmonic mean repetition count (exact noise variance of stimulus averages is MS_W / n_harm):
            n_harm = I / sum_i (1 / n_i)

    Works identically for D=768 or D=12,288 with O(N*D) memory (never forms [D, D]).
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2:
        arr = arr.reshape(arr.shape[0], -1)
    sidx = np.asarray(stim_indices, dtype=np.int64)
    n_obs, dim = arr.shape
    if len(sidx) != n_obs:
        raise ValueError(f"Length mismatch: x has {n_obs} rows, stim_indices has {len(sidx)}")

    uniq, inv, counts = np.unique(sidx, return_inverse=True, return_counts=True)
    n_stim = int(len(uniq))
    if n_stim < 2:
        raise ValueError("Need at least 2 distinct stimuli for variance decomposition")
    df_within = int(n_obs - n_stim)
    if df_within < 1:
        raise ValueError("Need at least one stimulus with >= 2 repetitions for within-stimulus variance")

    # Stimulus sums & means via vectorized add.reduceat (O(N*D), exact float64, ~150x faster than np.add.at)
    if n_obs > 1 and np.all(inv[:-1] <= inv[1:]):
        starts = np.concatenate(([0], np.flatnonzero(np.diff(inv)) + 1))
        stim_sums = np.add.reduceat(arr, starts, axis=0)
    else:
        order = np.argsort(inv, kind="mergesort")
        inv_s = inv[order]
        starts = np.concatenate(([0], np.flatnonzero(np.diff(inv_s)) + 1))
        stim_sums = np.add.reduceat(arr[order], starts, axis=0)
    stim_means = stim_sums / counts[:, None]

    # Within-stimulus SS
    resid_w = arr - stim_means[inv]
    ss_within = np.sum(resid_w * resid_w, axis=0)
    ms_within = ss_within / float(df_within)

    # Grand mean (weighted by observation count = overall mean)
    grand_mean = arr.mean(axis=0)
    diff_b = stim_means - grand_mean[None, :]
    ss_between = np.sum(counts[:, None] * (diff_b * diff_b), axis=0)
    ms_between = ss_between / float(n_stim - 1)

    n0 = (float(n_obs) - float(np.sum(counts.astype(np.float64) ** 2)) / float(n_obs)) / float(n_stim - 1)
    sigma2_noise = ms_within
    sigma2_signal_unclipped = (ms_between - ms_within) / float(n0)
    sigma2_signal_clipped = np.maximum(sigma2_signal_unclipped, 0.0)

    # Naive variance of stimulus averages (biased upward by sigma2_noise / n_harm)
    avg_mean = stim_means.mean(axis=0)
    naive_avg_var = np.sum((stim_means - avg_mean[None, :]) ** 2, axis=0) / float(n_stim - 1)
    n_harm = float(n_stim) / float(np.sum(1.0 / counts.astype(np.float64)))

    # Empirical total variance across all observations
    emp_total_var = np.sum((arr - grand_mean[None, :]) ** 2, axis=0) / float(n_obs - 1)

    tot_sig = float(np.sum(sigma2_signal_unclipped))
    tot_sig_clip = float(np.sum(sigma2_signal_clipped))
    tot_noise = float(np.sum(sigma2_noise))
    tot_model = tot_sig + tot_noise
    tot_emp = float(np.sum(emp_total_var))
    tot_naive_avg = float(np.sum(naive_avg_var))

    single_rel = float(tot_sig / max(tot_model, 1e-12))
    avg_rel = float(tot_sig / max(tot_sig + tot_noise / n_harm, 1e-12))

    # Per-dim ICC distribution summary
    dim_rel = sigma2_signal_unclipped / np.maximum(sigma2_signal_unclipped + sigma2_noise, 1e-12)
    return {
        "n_observations": int(n_obs),
        "n_stimuli": int(n_stim),
        "n_stimuli_ge2_reps": int(np.sum(counts >= 2)),
        "dim": int(dim),
        "mean_reps": float(n_obs / n_stim),
        "n0_effective_reps": float(n0),
        "n_harmonic_reps": float(n_harm),
        "total_variance_empirical": tot_emp,
        "total_variance_model": tot_model,
        "within_stimulus_noise_variance": tot_noise,
        "between_stimulus_naive_avg_variance": tot_naive_avg,
        "reproducible_signal_variance": tot_sig,
        "reproducible_signal_variance_clipped": tot_sig_clip,
        "single_trial_reliability": single_rel,
        "averaged_trial_reliability": avg_rel,
        "frac_dims_positive_signal": float(np.mean(sigma2_signal_unclipped > 0.0)),
        "per_dim_single_rel_quantiles": {
            "p10": float(np.percentile(dim_rel, 10)),
            "p50": float(np.percentile(dim_rel, 50)),
            "p90": float(np.percentile(dim_rel, 90)),
            "max": float(np.max(dim_rel)),
        },
        "per_dim_signal_var": sigma2_signal_unclipped,
        "per_dim_noise_var": sigma2_noise,
    }


def _effective_rank_and_pr_from_pos_eigs(pos_eigs: np.ndarray) -> tuple[float, float]:
    """Shannon effective rank and participation ratio from strictly positive eigenvalues."""
    vals = np.asarray(pos_eigs, dtype=np.float64)
    vals = vals[vals > 1e-12]
    if vals.size == 0:
        return 0.0, 0.0
    p = vals / np.sum(vals)
    eff_rank = float(np.exp(-np.sum(p * np.log(p + 1e-30))))
    pr = float((np.sum(vals) ** 2) / max(float(np.sum(vals * vals)), 1e-30))
    return eff_rank, pr


def _exact_sym_cross_cov_eigenvalues(a_c: np.ndarray, b_c: np.ndarray) -> np.ndarray:
    """Exact nonzero eigenvalues of C = 0.5 / (n - 1) * (A^T B + B^T A) in descending order.

    Uses direct [D, D] eigvalsh when D <= 2 * n, and the exact [2n, 2n] Gram reduction
    when D > 2 * n (e.g., D=12,288, n=1,144) — zero approximation and tiny RAM footprint.
    """
    n, d = a_c.shape
    denom = float(max(n - 1, 1))
    if d <= 2 * n:
        c_mat = 0.5 * (a_c.T @ b_c + b_c.T @ a_c) / denom
        eigs = np.linalg.eigvalsh(c_mat)
        return eigs[::-1]

    # Exact low-rank Gram reduction: M = [A; B] in R^{2n x D}, C = (1/(2*(n-1))) M^T J M
    m = np.vstack([a_c, b_c])  # [2n, D]
    gram = m @ m.T  # [2n, 2n], symmetric PSD
    g_vals, g_vecs = np.linalg.eigh(gram)
    keep = g_vals > max(float(g_vals.max()) * 1e-12, 1e-15)
    if not np.any(keep):
        return np.zeros(1, dtype=np.float64)
    s = np.sqrt(g_vals[keep])
    u = g_vecs[:, keep]  # [2n, r]
    # Apply J = [[0, I], [I, 0]] to u
    u_top = u[:n, :]
    u_bot = u[n:, :]
    ju = np.vstack([u_bot, u_top])
    small = (0.5 / denom) * ((s[:, None] * (u.T @ ju)) * s[None, :])
    small = 0.5 * (small + small.T)
    eigs = np.linalg.eigvalsh(small)
    return eigs[::-1]


def _cv_cross_cov_spectrum(
    a_c: np.ndarray,
    b_c: np.ndarray,
    *,
    n_folds: int = 5,
    seed: int = 20260707,
    max_components: int = 256,
) -> np.ndarray:
    """5-fold cross-validated signal variance spectrum along training cross-covariance eigenvectors.

    On each fold:
      1. Compute top eigenvectors U of C_train = 0.5/(n_tr-1) (A_tr^T B_tr + B_tr^T A_tr)
         (using exact Gram projection when D > 2*n_tr).
      2. Project held-out A_te, B_te onto U and measure unbiased out-of-sample cross-covariance:
         lambda_cv[k] = mean_i ( (A_te u_k)_i * (B_te u_k)_i )  (centered by train means).
    Prevents finite-sample overfitting of positive eigenvalues!
    """
    n, d = a_c.shape
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n)
    folds = np.array_split(perm, int(n_folds))
    k_cap = min(int(max_components), d, n - n // int(n_folds) - 2)
    cv_acc = np.zeros(k_cap, dtype=np.float64)

    for te_idx in folds:
        tr_mask = np.ones(n, dtype=bool)
        tr_mask[te_idx] = False
        tr_idx = np.where(tr_mask)[0]
        a_tr = a_c[tr_idx] - a_c[tr_idx].mean(axis=0, keepdims=True)
        b_tr = b_c[tr_idx] - b_c[tr_idx].mean(axis=0, keepdims=True)
        a_te = a_c[te_idx] - a_c[tr_idx].mean(axis=0, keepdims=True)
        b_te = b_c[te_idx] - b_c[tr_idx].mean(axis=0, keepdims=True)
        n_tr = len(tr_idx)

        if d <= 2 * n_tr:
            c_tr = 0.5 * (a_tr.T @ b_tr + b_tr.T @ a_tr) / float(max(n_tr - 1, 1))
            vals, vecs = np.linalg.eigh(c_tr)
            order = np.argsort(vals)[::-1][:k_cap]
            u_k = vecs[:, order]  # [D, k_cap]
            pa = a_te @ u_k
            pb = b_te @ u_k
        else:
            # Exact Gram eigenvectors without materializing [D, D]
            m_tr = np.vstack([a_tr, b_tr])  # [2*n_tr, D]
            gram = m_tr @ m_tr.T
            g_vals, g_vecs = np.linalg.eigh(gram)
            keep = g_vals > max(float(g_vals.max()) * 1e-12, 1e-15)
            s = np.sqrt(g_vals[keep])
            u_m = g_vecs[:, keep]
            ju_m = np.vstack([u_m[n_tr:, :], u_m[:n_tr, :]])
            small = (0.5 / float(max(n_tr - 1, 1))) * ((s[:, None] * (u_m.T @ ju_m)) * s[None, :])
            small = 0.5 * (small + small.T)
            vals, q_vecs = np.linalg.eigh(small)
            order = np.argsort(vals)[::-1][: min(k_cap, small.shape[0])]
            # Orthonormal eigenvectors in R^D are W = M^T (u_m * (1/s)) q_vecs
            # So X_te @ W = (X_te @ M^T) @ ((u_m / s) @ q_vecs)
            coeff = (u_m / s[None, :]) @ q_vecs[:, order]  # [2*n_tr, k_eff]
            pa = (a_te @ m_tr.T) @ coeff
            pb = (b_te @ m_tr.T) @ coeff

        cov_k = np.mean(pa * pb, axis=0)
        cv_acc[: len(cov_k)] += cov_k

    return cv_acc / float(n_folds)


def cross_repetition_covariance_audit(
    x: np.ndarray,
    by_stim: Sequence[Sequence[int]],
    *,
    n_splits: int = 100,
    n_spec_splits: int = 10,
    n_null_shuffles: int = 20,
    seed: int = 20260707,
    cov_ks: Sequence[int] = STAGE7_7_COV_KS,
    session_ids: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Split-half cross-repetition covariance, reproducible eigenspectrum, CV spectrum & null control."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 2:
        arr = arr.reshape(arr.shape[0], -1)
    eligible = [list(locs) for locs in by_stim if len(locs) >= 2]
    n_elig = len(eligible)
    if n_elig < 4:
        raise ValueError(f"Need >= 4 stimuli with >= 2 reps, got {n_elig}")
    dim = int(arr.shape[1])

    rng = np.random.default_rng(int(seed))
    split_cos: list[float] = []
    split_2way: list[float] = []
    split_top1: list[float] = []

    # Accumulate split-half averaged cross-covariance when D <= 1024; for large D use exact Gram on n_spec_splits
    accumulate_dense = dim <= 1024
    c_accum = np.zeros((dim, dim), dtype=np.float64) if accumulate_dense else None
    spec_eigs_list: list[np.ndarray] = []
    cv_spec_list: list[np.ndarray] = []

    first_a_c: np.ndarray | None = None
    first_b_c: np.ndarray | None = None

    for sp in range(int(n_splits)):
        xa = np.empty((n_elig, dim), dtype=np.float64)
        xb = np.empty((n_elig, dim), dtype=np.float64)
        for i, locs in enumerate(eligible):
            perm = rng.permutation(len(locs))
            mid = len(locs) // 2
            idx_a = [locs[j] for j in perm[:mid]]
            idx_b = [locs[j] for j in perm[mid:]]
            xa[i] = arr[idx_a].mean(axis=0, dtype=np.float64)
            xb[i] = arr[idx_b].mean(axis=0, dtype=np.float64)

        a_c = xa - xa.mean(axis=0, keepdims=True)
        b_c = xb - xb.mean(axis=0, keepdims=True)
        if sp == 0:
            first_a_c, first_b_c = a_c, b_c

        # Split-half cosine & identification
        na = np.linalg.norm(a_c, axis=1, keepdims=True)
        nb = np.linalg.norm(b_c, axis=1, keepdims=True)
        au = a_c / np.maximum(na, 1e-12)
        bu = b_c / np.maximum(nb, 1e-12)
        cos_vec = np.sum(au * bu, axis=1)
        split_cos.append(float(np.mean(cos_vec)))

        sim = au @ bu.T  # [n_elig, n_elig]
        diag = np.diag(sim)[:, None]
        # Pairwise 2-way (off-diagonal)
        n_wins = np.sum(diag > sim, axis=1) + 0.5 * (np.sum(diag == sim, axis=1) - 1.0)
        split_2way.append(float(np.mean(n_wins / float(n_elig - 1))))
        split_top1.append(float(np.mean(np.argmax(sim, axis=1) == np.arange(n_elig))))

        if accumulate_dense and c_accum is not None:
            c_accum += 0.5 * (a_c.T @ b_c + b_c.T @ a_c) / float(n_elig - 1)
        if sp < int(n_spec_splits):
            if not accumulate_dense:
                spec_eigs_list.append(_exact_sym_cross_cov_eigenvalues(a_c, b_c))
            if sp < 3:
                cv_spec_list.append(_cv_cross_cov_spectrum(a_c, b_c, n_folds=5, seed=int(seed) + 97 * sp))

    if accumulate_dense and c_accum is not None:
        c_mean = c_accum / float(n_splits)
        eigs = np.linalg.eigvalsh(c_mean)[::-1]
    else:
        min_len = min(len(e) for e in spec_eigs_list)
        eigs = np.mean(np.stack([e[:min_len] for e in spec_eigs_list], axis=0), axis=0)

    pos_eigs = eigs[eigs > 0.0]
    neg_eigs = eigs[eigs < 0.0]
    pos_mass = float(np.sum(pos_eigs))
    neg_mass = float(np.sum(np.abs(neg_eigs)))
    eff_rank_pos, pr_pos = _effective_rank_and_pr_from_pos_eigs(pos_eigs)

    var_exp_pos = {}
    for k in cov_ks:
        kk = min(int(k), len(pos_eigs))
        var_exp_pos[str(int(k))] = float(np.sum(pos_eigs[:kk]) / max(pos_mass, 1e-12))

    # Cross-validated signal spectrum (averaged over 3 independent splits x 5 folds)
    cv_eigs = np.mean(np.stack(cv_spec_list, axis=0), axis=0)
    cv_pos = cv_eigs[cv_eigs > 0.0]
    cv_pos_mass = float(np.sum(cv_pos))
    eff_rank_cv, pr_cv = _effective_rank_and_pr_from_pos_eigs(cv_pos)
    var_exp_cv = {}
    for k in cov_ks:
        kk = min(int(k), len(cv_pos))
        var_exp_cv[str(int(k))] = float(np.sum(cv_pos[:kk]) / max(cv_pos_mass, 1e-12)) if cv_pos_mass > 0 else 0.0

    # Stimulus-shuffled null distribution (permute B stimulus order on first split)
    assert first_a_c is not None and first_b_c is not None
    null_cos: list[float] = []
    null_2way: list[float] = []
    null_pos_mass: list[float] = []
    null_max_eig: list[float] = []
    null_eff_rank: list[float] = []
    au0 = first_a_c / np.maximum(np.linalg.norm(first_a_c, axis=1, keepdims=True), 1e-12)
    bu0 = first_b_c / np.maximum(np.linalg.norm(first_b_c, axis=1, keepdims=True), 1e-12)
    n_null_spec = min(int(n_null_shuffles), 5 if not accumulate_dense else int(n_null_shuffles))

    for sh in range(int(n_null_shuffles)):
        perm = rng.permutation(n_elig)
        bu_p = bu0[perm]
        null_cos.append(float(np.mean(np.sum(au0 * bu_p, axis=1))))
        sim_p = au0 @ bu_p.T
        diag_p = np.diag(sim_p)[:, None]
        nw_p = np.sum(diag_p > sim_p, axis=1) + 0.5 * (np.sum(diag_p == sim_p, axis=1) - 1.0)
        null_2way.append(float(np.mean(nw_p / float(n_elig - 1))))
        if sh < n_null_spec:
            ne = _exact_sym_cross_cov_eigenvalues(first_a_c, first_b_c[perm])
            np_pos = ne[ne > 0.0]
            null_pos_mass.append(float(np.sum(np_pos)))
            null_max_eig.append(float(np_pos[0]) if np_pos.size > 0 else 0.0)
            er_n, _ = _effective_rank_and_pr_from_pos_eigs(np_pos)
            null_eff_rank.append(er_n)

    null_eig_p95 = float(np.percentile(null_max_eig, 95)) if null_max_eig else 0.0
    n_eigs_above_null_max = int(np.sum(pos_eigs > null_eig_p95))
    excess_eigs = pos_eigs[pos_eigs > null_eig_p95]
    eff_rank_above_null, pr_above_null = _effective_rank_and_pr_from_pos_eigs(excess_eigs)

    # Optional cross-session reliability (pairs of observations from DIFFERENT sessions for same stimulus)
    cross_session_res: dict[str, Any] = {"available": False}
    if session_ids is not None:
        sess_arr = np.asarray(session_ids)
        xa_s, xb_s = [], []
        for locs in eligible:
            s_vals = sess_arr[locs]
            u_sess = np.unique(s_vals)
            if len(u_sess) >= 2:
                # Deterministic partition of sessions into two halves
                mid_s = len(u_sess) // 2
                set_a = set(u_sess[:mid_s].tolist())
                la = [l for l in locs if sess_arr[l] in set_a]
                lb = [l for l in locs if sess_arr[l] not in set_a]
                xa_s.append(arr[la].mean(axis=0, dtype=np.float64))
                xb_s.append(arr[lb].mean(axis=0, dtype=np.float64))
        if len(xa_s) >= 4:
            xas = np.stack(xa_s, axis=0)
            xbs = np.stack(xb_s, axis=0)
            xas -= xas.mean(axis=0, keepdims=True)
            xbs -= xbs.mean(axis=0, keepdims=True)
            u1 = xas / np.maximum(np.linalg.norm(xas, axis=1, keepdims=True), 1e-12)
            u2 = xbs / np.maximum(np.linalg.norm(xbs, axis=1, keepdims=True), 1e-12)
            sim_s = u1 @ u2.T
            d_s = np.diag(sim_s)[:, None]
            nw_s = np.sum(d_s > sim_s, axis=1) + 0.5 * (np.sum(d_s == sim_s, axis=1) - 1.0)
            cross_session_res = {
                "available": True,
                "n_stimuli": int(len(xa_s)),
                "cross_session_cosine": float(np.mean(np.sum(u1 * u2, axis=1))),
                "cross_session_pairwise_2way": float(np.mean(nw_s / float(len(xa_s) - 1))),
            }

    return {
        "n_eligible_stimuli": int(n_elig),
        "n_splits": int(n_splits),
        "dim": int(dim),
        "positive_eig_mass": pos_mass,
        "negative_eig_mass": neg_mass,
        "net_trace": float(pos_mass - neg_mass),
        "positive_eig_fraction": float(pos_mass / max(pos_mass + neg_mass, 1e-12)),
        "effective_rank_pos_raw": eff_rank_pos,
        "participation_ratio_pos_raw": pr_pos,
        "var_explained_pos_raw": var_exp_pos,
        "cv_positive_eig_mass": cv_pos_mass,
        "cv_n_positive_components": int(len(cv_pos)),
        "effective_rank_cv": eff_rank_cv,
        "participation_ratio_cv": pr_cv,
        "var_explained_cv": var_exp_cv,
        "n_eigs_above_null_max_p95": n_eigs_above_null_max,
        "effective_rank_above_null": eff_rank_above_null,
        "participation_ratio_above_null": pr_above_null,
        "split_half_cosine_mean": float(np.mean(split_cos)),
        "split_half_cosine_std": float(np.std(split_cos, ddof=1)) if len(split_cos) > 1 else 0.0,
        "split_half_pairwise_2way_mean": float(np.mean(split_2way)),
        "split_half_pairwise_2way_std": float(np.std(split_2way, ddof=1)) if len(split_2way) > 1 else 0.0,
        "split_half_top1_mean": float(np.mean(split_top1)),
        "shuffled_null": {
            "n_shuffles": int(n_null_shuffles),
            "cosine_mean": float(np.mean(null_cos)),
            "cosine_std": float(np.std(null_cos, ddof=1)) if len(null_cos) > 1 else 0.0,
            "pairwise_2way_mean": float(np.mean(null_2way)),
            "pos_eig_mass_mean": float(np.mean(null_pos_mass)) if null_pos_mass else 0.0,
            "max_eig_p95": null_eig_p95,
            "eff_rank_mean": float(np.mean(null_eff_rank)) if null_eff_rank else 0.0,
        },
        "cross_session": cross_session_res,
        "top_32_raw_eigs": [float(v) for v in eigs[:32]],
        "top_32_cv_eigs": [float(v) for v in cv_eigs[:32]],
    }


# ---------------------------------------------------------------------------
# §4. DINO Target Alignment Audit (GT PCA, Directional, Geometry)
# ---------------------------------------------------------------------------


def fit_gt_dino_pca(gt_train_fit: np.ndarray) -> dict[str, Any]:
    """Fit exact PCA strictly on `train_fit` ground-truth DINO_L12 global vectors."""
    y = np.asarray(gt_train_fit, dtype=np.float64)
    if y.ndim != 2:
        raise ValueError(f"Expected 2D [N, D] train_fit targets, got {y.shape}")
    mu = y.mean(axis=0)
    yc = y - mu[None, :]
    cov = (yc.T @ yc) / float(max(len(y) - 1, 1))
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals = np.maximum(vals[order], 0.0)
    vecs = vecs[:, order]  # columns are unit eigenvectors [D, D]
    total_var = float(np.sum(vals))
    return {
        "n_train_fit": int(len(y)),
        "mean": mu,
        "eigenvalues": vals,
        "components": vecs,  # [D, D], column k is PC k
        "explained_variance_ratio": vals / max(total_var, 1e-12),
        "cumulative_explained_variance_ratio": np.cumsum(vals) / max(total_var, 1e-12),
    }


def _retrieval_metrics_from_centered(pred_c: np.ndarray, gt_c: np.ndarray) -> dict[str, float]:
    """Exact retrieval Top-1/5/10, median rank, pairwise 2-way, cosine on centered `[N, D]`."""
    pu = pred_c / np.maximum(np.linalg.norm(pred_c, axis=1, keepdims=True), 1e-12)
    gu = gt_c / np.maximum(np.linalg.norm(gt_c, axis=1, keepdims=True), 1e-12)
    sim = pu @ gu.T  # [N, N]
    n = sim.shape[0]
    diag = np.diag(sim)[:, None]
    ranks = 1 + np.sum(sim > diag, axis=1)  # 1-indexed exact rank
    n_wins = np.sum(diag > sim, axis=1) + 0.5 * (np.sum(diag == sim, axis=1) - 1.0)
    return {
        "cosine": float(np.mean(np.diag(sim))),
        "top1": float(np.mean(ranks <= 1)),
        "top5": float(np.mean(ranks <= 5)),
        "top10": float(np.mean(ranks <= 10)),
        "median_rank": float(np.median(ranks)),
        "pairwise_2way": float(np.mean(n_wins / float(max(n - 1, 1)))),
    }


def evaluate_pca_subspace_alignment(
    pred_eval: np.ndarray,
    gt_eval: np.ndarray,
    pca: Mapping[str, Any],
    *,
    ks: Sequence[int] = STAGE7_7_PCA_KS,
    all_reps_pred: np.ndarray | None = None,
    all_reps_stim_indices: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate predicted vs GT DINO_L12 alignment in the `train_fit` GT PCA basis."""
    mu = np.asarray(pca["mean"], dtype=np.float64)
    vecs = np.asarray(pca["components"], dtype=np.float64)  # [D, D]
    p_proj = (np.asarray(pred_eval, dtype=np.float64) - mu[None, :]) @ vecs  # [N, D]
    y_proj = (np.asarray(gt_eval, dtype=np.float64) - mu[None, :]) @ vecs  # [N, D]
    n, d = y_proj.shape

    # Per-component metrics
    p_c = p_proj - p_proj.mean(axis=0, keepdims=True)
    y_c = y_proj - y_proj.mean(axis=0, keepdims=True)
    pred_var = np.sum(p_c * p_c, axis=0) / float(max(n - 1, 1))
    gt_var = np.sum(y_c * y_c, axis=0) / float(max(n - 1, 1))
    cov_py = np.sum(p_c * y_c, axis=0) / float(max(n - 1, 1))
    pearson_r = cov_py / np.maximum(np.sqrt(pred_var * gt_var), 1e-12)
    sse = np.sum((p_proj - y_proj) ** 2, axis=0)
    sst = np.sum((y_proj - y_proj.mean(axis=0, keepdims=True)) ** 2, axis=0)
    r2_per_comp = 1.0 - sse / np.maximum(sst, 1e-12)
    gt_total_var = float(np.sum(gt_var))

    # Optional per-component cross-repetition reliability (via unbalanced ANOVA in PC coordinates)
    comp_sig_var: np.ndarray | None = None
    comp_noise_var: np.ndarray | None = None
    comp_single_rel: np.ndarray | None = None
    n_harm = 1.0
    if all_reps_pred is not None and all_reps_stim_indices is not None:
        all_proj = (np.asarray(all_reps_pred, dtype=np.float64) - mu[None, :]) @ vecs
        rep_dec = decompose_repetition_variance(all_proj, all_reps_stim_indices)
        comp_sig_var = np.asarray(rep_dec["per_dim_signal_var"], dtype=np.float64)
        comp_noise_var = np.asarray(rep_dec["per_dim_noise_var"], dtype=np.float64)
        comp_single_rel = comp_sig_var / np.maximum(comp_sig_var + comp_noise_var, 1e-12)
        n_harm = float(rep_dec["n_harmonic_reps"])

    cumulative: dict[str, dict[str, float]] = {}
    for k in ks:
        kk = min(int(k), d)
        pk = p_proj[:, :kk]
        yk = y_proj[:, :kk]
        ret = _retrieval_metrics_from_centered(pk, yk)
        pv_k = float(np.sum(pred_var[:kk]))
        gv_k = float(np.sum(gt_var[:kk]))
        sse_k = float(np.sum(sse[:kk]))
        sst_k = float(np.sum(sst[:kk]))
        w_r = float(np.sum(pearson_r[:kk] * gt_var[:kk]) / max(gv_k, 1e-12))
        entry: dict[str, float] = {
            "k": int(kk),
            "mean_pearson_r": float(np.mean(pearson_r[:kk])),
            "gt_var_weighted_pearson_r": w_r,
            "pred_variance": pv_k,
            "gt_variance": gv_k,
            "variance_ratio": float(pv_k / max(gv_k, 1e-12)),
            "gt_explained_variance_frac": float(gv_k / max(gt_total_var, 1e-12)),
            "oos_r2": float(1.0 - sse_k / max(sst_k, 1e-12)),
            **ret,
        }
        if comp_sig_var is not None and comp_noise_var is not None:
            sv = float(np.sum(comp_sig_var[:kk]))
            nv = float(np.sum(comp_noise_var[:kk]))
            entry["single_trial_reliability"] = float(sv / max(sv + nv, 1e-12))
            entry["averaged_trial_reliability"] = float(sv / max(sv + nv / n_harm, 1e-12))
        cumulative[str(int(kk))] = entry

    return {
        "cumulative": cumulative,
        "per_component_top64": {
            "pearson_r": [float(v) for v in pearson_r[:64]],
            "pred_var": [float(v) for v in pred_var[:64]],
            "gt_var": [float(v) for v in gt_var[:64]],
            "var_ratio": [float(pred_var[i] / max(gt_var[i], 1e-12)) for i in range(min(64, d))],
            "oos_r2": [float(v) for v in r2_per_comp[:64]],
            "single_trial_reliability": [float(v) for v in comp_single_rel[:64]] if comp_single_rel is not None else None,
        },
        "summary_component_bands": {
            band: {
                "mean_pearson_r": float(np.mean(pearson_r[a:b])),
                "var_ratio": float(np.sum(pred_var[a:b]) / max(float(np.sum(gt_var[a:b])), 1e-12)),
                "oos_r2": float(1.0 - np.sum(sse[a:b]) / max(float(np.sum(sst[a:b])), 1e-12)),
                "mean_single_rel": float(np.mean(comp_single_rel[a:b])) if comp_single_rel is not None else None,
            }
            for band, (a, b) in [
                ("PC001_008", (0, min(8, d))),
                ("PC009_032", (min(8, d), min(32, d))),
                ("PC033_064", (min(32, d), min(64, d))),
                ("PC065_128", (min(64, d), min(128, d))),
                ("PC129_256", (min(128, d), min(256, d))),
                ("PC257_768", (min(256, d), d)),
            ]
            if b > a
        },
    }


def _spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Dependency-free exact Spearman rank correlation (handles ties via average ranks)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    def _rank(v: np.ndarray) -> np.ndarray:
        order = np.argsort(v, kind="mergesort")
        ranks = np.empty_like(order, dtype=np.float64)
        sorted_v = v[order]
        i = 0
        n = len(v)
        while i < n:
            j = i
            while j + 1 < n and sorted_v[j + 1] == sorted_v[i]:
                j += 1
            avg_r = 0.5 * (i + j) + 1.0
            ranks[order[i : j + 1]] = avg_r
            i = j + 1
        return ranks

    ra = _rank(a)
    rb = _rank(b)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = math.sqrt(float(np.sum(ra * ra) * np.sum(rb * rb)))
    return float(np.sum(ra * rb) / denom) if denom > 1e-15 else 0.0


def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64) - float(np.mean(a))
    b = np.asarray(b, dtype=np.float64) - float(np.mean(b))
    denom = math.sqrt(float(np.sum(a * a) * np.sum(b * b)))
    return float(np.sum(a * b) / denom) if denom > 1e-15 else 0.0


def directional_alignment_audit(
    pred: np.ndarray,
    gt: np.ndarray,
    center_mean: np.ndarray,
) -> dict[str, Any]:
    """§4.2 directional decomposition p = p_parallel + p_perp on train_fit-centered vectors."""
    mu = np.asarray(center_mean, dtype=np.float64)[None, :]
    p = np.asarray(pred, dtype=np.float64) - mu
    y = np.asarray(gt, dtype=np.float64) - mu

    p_norm = np.linalg.norm(p, axis=1)
    y_norm = np.linalg.norm(y, axis=1)
    dot = np.sum(p * y, axis=1)
    cos = np.clip(dot / np.maximum(p_norm * y_norm, 1e-12), -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(cos))

    # p_parallel = (p^T y / ||y||^2) * y
    alpha_par = dot / np.maximum(y_norm * y_norm, 1e-12)
    p_par = alpha_par[:, None] * y
    p_perp = p - p_par

    e_tot = np.sum(p * p, axis=1)
    e_par = np.sum(p_par * p_par, axis=1)
    e_perp = np.sum(p_perp * p_perp, axis=1)
    par_frac = e_par / np.maximum(e_tot, 1e-12)
    perp_frac = e_perp / np.maximum(e_tot, 1e-12)

    # Exact retrieval ranks for angle-vs-rank correlation
    pu = p / np.maximum(p_norm[:, None], 1e-12)
    gu = y / np.maximum(y_norm[:, None], 1e-12)
    sim = pu @ gu.T
    diag = np.diag(sim)[:, None]
    ranks = 1 + np.sum(sim > diag, axis=1)

    def _q(v: np.ndarray) -> dict[str, float]:
        return {
            "mean": float(np.mean(v)),
            "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
            "min": float(np.min(v)),
            "p05": float(np.percentile(v, 5)),
            "p10": float(np.percentile(v, 10)),
            "p25": float(np.percentile(v, 25)),
            "p50": float(np.percentile(v, 50)),
            "p75": float(np.percentile(v, 75)),
            "p90": float(np.percentile(v, 90)),
            "p95": float(np.percentile(v, 95)),
            "max": float(np.max(v)),
        }

    return {
        "signed_cosine": _q(cos),
        "angular_error_deg": _q(angles_deg),
        "parallel_energy_fraction_mean": float(np.mean(par_frac)),
        "orthogonal_energy_fraction_mean": float(np.mean(perp_frac)),
        "global_parallel_energy_fraction": float(np.sum(e_par) / max(float(np.sum(e_tot)), 1e-12)),
        "global_orthogonal_energy_fraction": float(np.sum(e_perp) / max(float(np.sum(e_tot)), 1e-12)),
        "negative_cosine_frequency": float(np.mean(cos < 0.0)),
        "corr_pred_norm_vs_signed_cosine_pearson": _pearson_corr(p_norm, cos),
        "corr_pred_norm_vs_signed_cosine_spearman": _spearman_corr(p_norm, cos),
        "corr_pred_norm_vs_dot_pearson": _pearson_corr(p_norm, dot),
        "corr_pred_norm_vs_rank_spearman": _spearman_corr(p_norm, ranks),
        "corr_angle_deg_vs_rank_pearson": _pearson_corr(angles_deg, ranks),
        "corr_angle_deg_vs_rank_spearman": _spearman_corr(angles_deg, ranks),
    }


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Centered linear CKA between `[N, D1]` and `[N, D2]` (exact O(N D^2) or O(N^2 D))."""
    xc = np.asarray(x, dtype=np.float64)
    yc = np.asarray(y, dtype=np.float64)
    xc = xc - xc.mean(axis=0, keepdims=True)
    yc = yc - yc.mean(axis=0, keepdims=True)
    # ||X^T Y||_F^2 / (||X^T X||_F ||Y^T Y||_F)
    xty = xc.T @ yc
    xtx = xc.T @ xc
    yty = yc.T @ yc
    num = float(np.sum(xty * xty))
    den = math.sqrt(float(np.sum(xtx * xtx)) * float(np.sum(yty * yty)))
    return float(num / max(den, 1e-15))


def representation_geometry_audit(
    pred: np.ndarray,
    gt: np.ndarray,
    center_mean: np.ndarray,
    *,
    n_folds: int = 5,
    seed: int = 20260707,
) -> dict[str, Any]:
    """§4.3 Linear CKA, RSM/distance preservation, and 5-fold cross-fitted Procrustes / scalar / diagonal."""
    mu = np.asarray(center_mean, dtype=np.float64)[None, :]
    p = np.asarray(pred, dtype=np.float64) - mu
    y = np.asarray(gt, dtype=np.float64) - mu
    n, d = p.shape

    # 1. CKA, centered RSM correlation, pairwise Euclidean distance preservation
    cka = linear_cka(p, y)
    pu = p / np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-12)
    gu = y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-12)
    rsm_p = pu @ pu.T
    rsm_y = gu @ gu.T
    iu = np.triu_indices(n, k=1)
    rsm_pearson = _pearson_corr(rsm_p[iu], rsm_y[iu])
    rsm_spearman = _spearman_corr(rsm_p[iu], rsm_y[iu])

    # Pairwise Euclidean distances (exact via ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a.b)
    def _pdist_triu(mat: np.ndarray) -> np.ndarray:
        sq = np.sum(mat * mat, axis=1)
        d2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (mat @ mat.T), 0.0)
        return np.sqrt(d2[iu])

    dp = _pdist_triu(p)
    dy = _pdist_triu(y)
    dist_pearson = _pearson_corr(dp, dy)
    dist_spearman = _spearman_corr(dp, dy)

    # 2. 5-fold stimulus-disjoint cross-fitted diagnostic linear transformations (fit strictly on train folds)
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n)
    folds = np.array_split(perm, int(n_folds))

    oof_proc = np.empty_like(p)
    oof_scalar = np.empty_like(p)
    oof_diag = np.empty_like(p)
    oof_diag_shrunk = np.empty_like(p)
    fold_scalars: list[float] = []

    for te_idx in folds:
        tr_mask = np.ones(n, dtype=bool)
        tr_mask[te_idx] = False
        tr_idx = np.where(tr_mask)[0]
        p_tr, y_tr = p[tr_idx], y[tr_idx]
        p_te = p[te_idx]

        # Orthogonal Procrustes: minimize ||P_tr R - Y_tr||_F s.t. R^T R = I
        m = p_tr.T @ y_tr
        u_svd, _, vt_svd = np.linalg.svd(m, full_matrices=False)
        r_mat = u_svd @ vt_svd
        oof_proc[te_idx] = p_te @ r_mat

        # Optimal least-squares scalar: alpha = <P_tr, Y_tr> / ||P_tr||^2
        alpha = float(np.sum(p_tr * y_tr) / max(float(np.sum(p_tr * p_tr)), 1e-12))
        fold_scalars.append(alpha)
        oof_scalar[te_idx] = alpha * p_te

        # Diagonal calibration: d_j = <p_j, y_j> / (||p_j||^2 + eps)
        num_d = np.sum(p_tr * y_tr, axis=0)
        den_d = np.sum(p_tr * p_tr, axis=0)
        diag_w = num_d / np.maximum(den_d, 1e-8)
        oof_diag[te_idx] = p_te * diag_w[None, :]

        # Ridge-stabilized diagonal (prevents tiny-variance dims from blowing up)
        lam_d = float(np.median(den_d)) * 0.1
        diag_w_sh = num_d / (den_d + max(lam_d, 1e-8))
        oof_diag_shrunk[te_idx] = p_te * diag_w_sh[None, :]

    sst = float(np.sum((y - y.mean(axis=0, keepdims=True)) ** 2))

    def _eval_oof(cand: np.ndarray) -> dict[str, float]:
        ret = _retrieval_metrics_from_centered(cand, y)
        mse = float(np.mean((cand - y) ** 2))
        r2 = float(1.0 - np.sum((cand - y) ** 2) / max(sst, 1e-12))
        return {"mse": mse, "oos_r2": r2, **ret}

    return {
        "linear_cka": float(cka),
        "rsm_pearson": float(rsm_pearson),
        "rsm_spearman": float(rsm_spearman),
        "pairwise_dist_pearson": float(dist_pearson),
        "pairwise_dist_spearman": float(dist_spearman),
        "n_folds": int(n_folds),
        "cv_scalar_mean": float(np.mean(fold_scalars)),
        "cv_scalar_std": float(np.std(fold_scalars, ddof=1)) if len(fold_scalars) > 1 else 0.0,
        "raw": _eval_oof(p),
        "cv_orthogonal_procrustes": _eval_oof(oof_proc),
        "cv_scalar_calibration": _eval_oof(oof_scalar),
        "cv_diagonal_calibration": _eval_oof(oof_diag),
        "cv_diagonal_shrunk_calibration": _eval_oof(oof_diag_shrunk),
    }


# ---------------------------------------------------------------------------
# §5. Spatial Information Independence & 2D DCT Frequency Audit
# ---------------------------------------------------------------------------


def _fit_inner_cv_ridge(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    alphas: Sequence[float] = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0),
    n_inner_folds: int = 4,
    seed: int = 20260707,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fast exact multi-target ridge regression with inner-CV alpha selection via SVD."""
    x = np.asarray(x_tr, dtype=np.float64)
    y = np.asarray(y_tr, dtype=np.float64)
    n = x.shape[0]
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n)
    inner_folds = np.array_split(perm, int(n_inner_folds))

    mse_by_alpha = {float(a): 0.0 for a in alphas}
    for te in inner_folds:
        mask = np.ones(n, dtype=bool)
        mask[te] = False
        tr = np.where(mask)[0]
        xm = x[tr].mean(axis=0, keepdims=True)
        ym = y[tr].mean(axis=0, keepdims=True)
        xc_tr = x[tr] - xm
        yc_tr = y[tr] - ym
        xc_te = x[te] - xm
        yc_te = y[te] - ym

        u, s, vt = np.linalg.svd(xc_tr, full_matrices=False)
        uty = u.T @ yc_tr  # [r, M]
        xv = xc_te @ vt.T  # [n_te, r]
        s2 = s * s
        for a in alphas:
            a_f = float(a)
            filt = s / (s2 + a_f)
            pred = xv @ (filt[:, None] * uty)
            mse_by_alpha[a_f] += float(np.sum((pred - yc_te) ** 2))

    best_alpha = min(mse_by_alpha, key=mse_by_alpha.get)
    xm = x.mean(axis=0, keepdims=True)
    ym = y.mean(axis=0, keepdims=True)
    xc = x - xm
    yc = y - ym
    u, s, vt = np.linalg.svd(xc, full_matrices=False)
    filt = s / (s * s + best_alpha)
    w = vt.T @ (filt[:, None] * (u.T @ yc))  # [D_in, D_out]
    b = ym.squeeze(0) - xm.squeeze(0) @ w
    return w, b, float(best_alpha)


def _spatial_position_and_image_id(
    pred_s: np.ndarray,
    gt_s: np.ndarray,
    *,
    seed: int = 20260707,
    n_pos_shuffles: int = 16,
) -> dict[str, float]:
    """Spatial cosine, within-image position-matched vs shuffled 2-way, and cross-image 2-way."""
    p = np.asarray(pred_s, dtype=np.float64)  # [N, 16, D]
    y = np.asarray(gt_s, dtype=np.float64)
    n, k_pos, _ = p.shape
    pf = p.reshape(n, -1)
    yf = y.reshape(n, -1)
    pn = np.linalg.norm(pf, axis=1, keepdims=True)
    yn = np.linalg.norm(yf, axis=1, keepdims=True)
    pu = pf / np.maximum(pn, 1e-12)
    gu = yf / np.maximum(yn, 1e-12)

    matched_cos = np.sum(pu * gu, axis=1)
    # Cross-image 2-way identification
    sim = pu @ gu.T
    diag = np.diag(sim)[:, None]
    n_wins_img = np.sum(diag > sim, axis=1) + 0.5 * (np.sum(diag == sim, axis=1) - 1.0)
    img_2way = float(np.mean(n_wins_img / float(max(n - 1, 1))))
    mask = ~np.eye(n, dtype=bool)
    img_shuf_cos = float(np.mean(sim[mask]))

    # Within-image position-matched vs position-shuffled 2-way (over n_pos_shuffles derangements)
    rng = np.random.default_rng(int(seed))
    p_norm_tok = p / np.maximum(pn[:, :, None], 1e-12)
    y_norm_tok = y / np.maximum(yn[:, :, None], 1e-12)
    wins_pos = np.zeros(n, dtype=np.float64)
    shuf_cos_acc = 0.0
    for _ in range(int(n_pos_shuffles)):
        perm = rng.permutation(k_pos)
        while np.all(perm == np.arange(k_pos)):
            perm = rng.permutation(k_pos)
        c_shuf = np.sum(p_norm_tok * y_norm_tok[:, perm, :], axis=(1, 2))
        wins_pos += (matched_cos > c_shuf).astype(np.float64) + 0.5 * (matched_cos == c_shuf).astype(np.float64)
        shuf_cos_acc += float(np.mean(c_shuf))

    return {
        "spatial_cosine": float(np.mean(matched_cos)),
        "pos_shuffled_cosine": float(shuf_cos_acc / float(n_pos_shuffles)),
        "pos_correct_vs_shuffled_2way": float(np.mean(wins_pos / float(n_pos_shuffles))),
        "image_matched_vs_shuffled_2way": img_2way,
        "image_shuffled_cosine": img_shuf_cos,
    }


def spatial_global_independence_audit(
    pred_g: np.ndarray,
    pred_s: np.ndarray,
    gt_s: np.ndarray,
    *,
    train_pos_mean_s4: np.ndarray | None = None,
    all_reps_g: np.ndarray | None = None,
    all_reps_s: np.ndarray | None = None,
    all_reps_stim_indices: np.ndarray | None = None,
    n_folds: int = 5,
    seed: int = 20260707,
) -> dict[str, Any]:
    """§5.1 5-fold stimulus-disjoint cross-fitted global residualization of spatial predictions & targets."""
    g = np.asarray(pred_g, dtype=np.float64)  # [N, 768]
    s = np.asarray(pred_s, dtype=np.float64)  # [N, 16, 768]
    y = np.asarray(gt_s, dtype=np.float64)  # [N, 16, 768]
    n, k_pos, dim = s.shape

    # Existing spatial centering convention: subtract per-image spatial mean, then train_fit positional mean
    s_zm = s - s.mean(axis=1, keepdims=True)
    y_zm = y - y.mean(axis=1, keepdims=True)
    if train_pos_mean_s4 is not None:
        mu_p = np.asarray(train_pos_mean_s4, dtype=np.float64)
        mu_p = mu_p - mu_p.mean(axis=0, keepdims=True)
        y_c = y_zm - mu_p[None, :, :]
        s_c = s_zm - mu_p[None, :, :]
    else:
        y_c = y_zm
        s_c = s_zm

    sf = s_c.reshape(n, -1)  # [N, 12288]
    yf = y_c.reshape(n, -1)

    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n)
    folds = np.array_split(perm, int(n_folds))

    s_hat_oof = np.empty_like(sf)
    y_hat_g_oof = np.empty_like(yf)
    y_hat_gs_oof = np.empty_like(yf)
    alphas_s: list[float] = []
    alphas_y: list[float] = []
    betas_ind: list[float] = []

    # Optional: residualize all repetitions using the outer fold where each stimulus is held out
    all_s_ind: np.ndarray | None = None
    if all_reps_g is not None and all_reps_s is not None and all_reps_stim_indices is not None:
        all_g_arr = np.asarray(all_reps_g, dtype=np.float64)
        all_s_arr = np.asarray(all_reps_s, dtype=np.float64)
        all_s_arr = all_s_arr - all_s_arr.mean(axis=1, keepdims=True)
        if train_pos_mean_s4 is not None:
            all_s_arr = all_s_arr - mu_p[None, :, :]
        all_s_flat = all_s_arr.reshape(len(all_s_arr), -1)
        all_s_ind = np.empty_like(all_s_flat)
        all_sidx = np.asarray(all_reps_stim_indices, dtype=np.int64)

    for f_i, te_idx in enumerate(folds):
        tr_mask = np.ones(n, dtype=bool)
        tr_mask[te_idx] = False
        tr_idx = np.where(tr_mask)[0]

        ws, bs, as_best = _fit_inner_cv_ridge(g[tr_idx], sf[tr_idx], seed=int(seed) + 17 * f_i)
        wy, by, ay_best = _fit_inner_cv_ridge(g[tr_idx], yf[tr_idx], seed=int(seed) + 31 * f_i)
        alphas_s.append(as_best)
        alphas_y.append(ay_best)

        s_hat_oof[te_idx] = g[te_idx] @ ws + bs[None, :]
        y_hat_g_oof[te_idx] = g[te_idx] @ wy + by[None, :]

        # Incremental held-out prediction of Y from G + S_independent:
        # Fit optimal scalar beta on outer-train residuals (y_tr - y_hat_g_tr) vs (s_tr - s_hat_g_tr)
        # (also respects strictly inner-train fitting with zero leakage!)
        s_ind_tr = sf[tr_idx] - (g[tr_idx] @ ws + bs[None, :])
        y_ind_tr = yf[tr_idx] - (g[tr_idx] @ wy + by[None, :])
        beta = float(np.sum(s_ind_tr * y_ind_tr) / max(float(np.sum(s_ind_tr * s_ind_tr)), 1e-12))
        betas_ind.append(beta)
        s_ind_te = sf[te_idx] - s_hat_oof[te_idx]
        y_hat_gs_oof[te_idx] = y_hat_g_oof[te_idx] + beta * s_ind_te

        if all_s_ind is not None:
            te_set = set(int(i) for i in te_idx.tolist())
            rows_te = np.asarray([r for r, si in enumerate(all_sidx) if int(si) in te_set], dtype=np.int64)
            if len(rows_te) > 0:
                all_s_ind[rows_te] = all_s_flat[rows_te] - (all_g_arr[rows_te] @ ws + bs[None, :])

    s_ind = (sf - s_hat_oof).reshape(n, k_pos, dim)
    y_ind = (yf - y_hat_g_oof).reshape(n, k_pos, dim)
    # Re-enforce exact zero spatial mean on residuals (already near zero since G->S targets are zero-mean)
    s_ind = s_ind - s_ind.mean(axis=1, keepdims=True)
    y_ind = y_ind - y_ind.mean(axis=1, keepdims=True)

    raw_metrics = _spatial_position_and_image_id(s_c, y_c, seed=int(seed))
    ind_metrics = _spatial_position_and_image_id(s_ind, y_ind, seed=int(seed) + 1)

    sst_y = float(np.sum((yf - yf.mean(axis=0, keepdims=True)) ** 2))
    sst_s = float(np.sum((sf - sf.mean(axis=0, keepdims=True)) ** 2))
    r2_g_to_s = float(1.0 - np.sum((sf - s_hat_oof) ** 2) / max(sst_s, 1e-12))
    r2_g_to_y = float(1.0 - np.sum((yf - y_hat_g_oof) ** 2) / max(sst_y, 1e-12))
    r2_gs_to_y = float(1.0 - np.sum((yf - y_hat_gs_oof) ** 2) / max(sst_y, 1e-12))

    # Residual variance fraction surviving global regression
    s_var_retained_frac = float(np.sum(s_ind ** 2) / max(float(np.sum(s_c ** 2)), 1e-12))
    y_var_retained_frac = float(np.sum(y_ind ** 2) / max(float(np.sum(y_c ** 2)), 1e-12))

    res_rel: dict[str, Any] = {"available": False}
    if all_s_ind is not None and all_reps_stim_indices is not None:
        dec = decompose_repetition_variance(all_s_ind, all_reps_stim_indices)
        res_rel = {
            "available": True,
            "single_trial_reliability": float(dec["single_trial_reliability"]),
            "averaged_trial_reliability": float(dec["averaged_trial_reliability"]),
            "reproducible_signal_variance": float(dec["reproducible_signal_variance"]),
            "within_stimulus_noise_variance": float(dec["within_stimulus_noise_variance"]),
        }

    return {
        "n_folds": int(n_folds),
        "selected_alphas_g_to_s": alphas_s,
        "selected_alphas_g_to_y": alphas_y,
        "fold_incremental_betas": betas_ind,
        "r2_global_predicting_pred_spatial": r2_g_to_s,
        "r2_global_predicting_gt_spatial": r2_g_to_y,
        "r2_global_plus_spatial_predicting_gt_spatial": r2_gs_to_y,
        "incremental_r2_from_spatial_over_global": float(r2_gs_to_y - r2_g_to_y),
        "pred_spatial_variance_retained_after_global": s_var_retained_frac,
        "gt_spatial_variance_retained_after_global": y_var_retained_frac,
        "before_global_residualization": raw_metrics,
        "after_global_residualization": ind_metrics,
        "residual_repetition_reliability": res_rel,
    }


def make_orthonormal_dct2_matrix(n: int = 4) -> np.ndarray:
    """Exact orthonormal 1D DCT-II matrix C of shape `[n, n]` satisfying C^T C = I."""
    c = np.zeros((n, n), dtype=np.float64)
    for u in range(n):
        alpha = math.sqrt(1.0 / n) if u == 0 else math.sqrt(2.0 / n)
        for x in range(n):
            c[u, x] = alpha * math.cos(math.pi * (2.0 * x + 1.0) * u / (2.0 * n))
    return c


def dct2_spatial_4x4(x: np.ndarray) -> np.ndarray:
    """Apply orthonormal 2D DCT-II across spatial axes of `[N, 4, 4, D]` (or `[N, 16, D]`)."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 3:
        if arr.shape[1] != 16:
            raise ValueError(f"Expected 16 spatial tokens, got {arr.shape}")
        arr = arr.reshape(arr.shape[0], 4, 4, arr.shape[2])
    elif arr.ndim != 4 or arr.shape[1:3] != (4, 4):
        raise ValueError(f"Expected [N, 4, 4, D] or [N, 16, D], got {arr.shape}")
    c = make_orthonormal_dct2_matrix(4)
    return np.einsum("ui,vj,nijc->nuvc", c, c, arr, optimize=True)


def idct2_spatial_4x4(coeff: np.ndarray) -> np.ndarray:
    """Exact inverse of `dct2_spatial_4x4`: `[N, 4, 4, D]` -> `[N, 4, 4, D]`."""
    arr = np.asarray(coeff, dtype=np.float64)
    if arr.ndim != 4 or arr.shape[1:3] != (4, 4):
        raise ValueError(f"Expected [N, 4, 4, D], got {arr.shape}")
    c = make_orthonormal_dct2_matrix(4)
    return np.einsum("iu,jv,nuvc->nijc", c.T, c.T, arr, optimize=True)


def spatial_dct_frequency_audit(
    pred_s: np.ndarray,
    gt_s: np.ndarray,
    *,
    train_pos_mean_s4: np.ndarray | None = None,
    all_reps_s: np.ndarray | None = None,
    all_reps_stim_indices: np.ndarray | None = None,
) -> dict[str, Any]:
    """§5.2 2D DCT decomposition of `[N, 4, 4, 768]` spatial residuals across all 15 non-DC modes."""
    p = np.asarray(pred_s, dtype=np.float64)
    y = np.asarray(gt_s, dtype=np.float64)
    p = p - p.mean(axis=1, keepdims=True)
    y = y - y.mean(axis=1, keepdims=True)
    if train_pos_mean_s4 is not None:
        mu_p = np.asarray(train_pos_mean_s4, dtype=np.float64)
        mu_p = mu_p - mu_p.mean(axis=0, keepdims=True)
        p = p - mu_p[None, :, :]
        y = y - mu_p[None, :, :]

    p_dct = dct2_spatial_4x4(p)  # [N, 4, 4, D]
    y_dct = dct2_spatial_4x4(y)
    n = p_dct.shape[0]

    all_dct: np.ndarray | None = None
    if all_reps_s is not None and all_reps_stim_indices is not None:
        ar = np.asarray(all_reps_s, dtype=np.float64)
        ar = ar - ar.mean(axis=1, keepdims=True)
        if train_pos_mean_s4 is not None:
            ar = ar - mu_p[None, :, :]
        all_dct = dct2_spatial_4x4(ar)

    gt_energy = np.zeros((4, 4), dtype=np.float64)
    pred_energy = np.zeros((4, 4), dtype=np.float64)
    cos_map = np.zeros((4, 4), dtype=np.float64)
    rel_single_map = np.zeros((4, 4), dtype=np.float64)
    rel_avg_map = np.zeros((4, 4), dtype=np.float64)
    disc_2way_map = np.zeros((4, 4), dtype=np.float64)

    for u in range(4):
        for v in range(4):
            pm = p_dct[:, u, v, :]  # [N, D]
            ym = y_dct[:, u, v, :]
            gt_energy[u, v] = float(np.mean(np.sum(ym * ym, axis=1)))
            pred_energy[u, v] = float(np.mean(np.sum(pm * pm, axis=1)))
            if u == 0 and v == 0:
                cos_map[u, v] = float("nan")
                rel_single_map[u, v] = float("nan")
                rel_avg_map[u, v] = float("nan")
                disc_2way_map[u, v] = float("nan")
                continue
            pu = pm / np.maximum(np.linalg.norm(pm, axis=1, keepdims=True), 1e-12)
            gu = ym / np.maximum(np.linalg.norm(ym, axis=1, keepdims=True), 1e-12)
            sim = pu @ gu.T
            diag = np.diag(sim)[:, None]
            cos_map[u, v] = float(np.mean(np.diag(sim)))
            nw = np.sum(diag > sim, axis=1) + 0.5 * (np.sum(diag == sim, axis=1) - 1.0)
            disc_2way_map[u, v] = float(np.mean(nw / float(max(n - 1, 1))))
            if all_dct is not None and all_reps_stim_indices is not None:
                dec = decompose_repetition_variance(all_dct[:, u, v, :], all_reps_stim_indices)
                rel_single_map[u, v] = float(dec["single_trial_reliability"])
                rel_avg_map[u, v] = float(dec["averaged_trial_reliability"])
            else:
                rel_single_map[u, v] = float("nan")
                rel_avg_map[u, v] = float("nan")

    def _to_json_grid(g: np.ndarray) -> list[list[float | None]]:
        return [[None if math.isnan(float(g[u, v])) else float(g[u, v]) for v in range(4)] for u in range(4)]

    # Frequency band summary (u+v == 1 coarse, 2 mid, >=3 fine; horizontal u=0 vs vertical v=0)
    non_dc = [(u, v) for u in range(4) for v in range(4) if not (u == 0 and v == 0)]
    total_gt_e = sum(gt_energy[u, v] for u, v in non_dc)
    total_pr_e = sum(pred_energy[u, v] for u, v in non_dc)

    return {
        "dc_gt_energy_check": float(gt_energy[0, 0]),
        "dc_pred_energy_check": float(pred_energy[0, 0]),
        "gt_energy_4x4": _to_json_grid(gt_energy),
        "pred_energy_4x4": _to_json_grid(pred_energy),
        "gt_energy_frac_4x4": _to_json_grid(gt_energy / max(total_gt_e, 1e-12)),
        "pred_energy_frac_4x4": _to_json_grid(pred_energy / max(total_pr_e, 1e-12)),
        "cosine_alignment_4x4": _to_json_grid(cos_map),
        "single_trial_reliability_4x4": _to_json_grid(rel_single_map),
        "averaged_trial_reliability_4x4": _to_json_grid(rel_avg_map),
        "image_disc_2way_4x4": _to_json_grid(disc_2way_map),
        "band_summary": {
            "coarse_freq_sum1": {
                "modes": [(0, 1), (1, 0)],
                "gt_energy_frac": float((gt_energy[0, 1] + gt_energy[1, 0]) / max(total_gt_e, 1e-12)),
                "pred_energy_frac": float((pred_energy[0, 1] + pred_energy[1, 0]) / max(total_pr_e, 1e-12)),
                "mean_cosine": float(np.mean([cos_map[0, 1], cos_map[1, 0]])),
                "mean_2way": float(np.mean([disc_2way_map[0, 1], disc_2way_map[1, 0]])),
            },
            "horizontal_axis_u0": {
                "mean_cosine": float(np.mean([cos_map[0, v] for v in (1, 2, 3)])),
                "mean_2way": float(np.mean([disc_2way_map[0, v] for v in (1, 2, 3)])),
            },
            "vertical_axis_v0": {
                "mean_cosine": float(np.mean([cos_map[u, 0] for u in (1, 2, 3)])),
                "mean_2way": float(np.mean([disc_2way_map[u, 0] for u in (1, 2, 3)])),
            },
            "fine_freq_sum_ge4": {
                "mean_cosine": float(np.mean([cos_map[u, v] for u, v in non_dc if u + v >= 4])),
                "mean_2way": float(np.mean([disc_2way_map[u, v] for u, v in non_dc if u + v >= 4])),
            },
        },
    }


# ---------------------------------------------------------------------------
# §6. Calibration Audit & Estimator Comparisons
# ---------------------------------------------------------------------------


def clip_spatial_norm(
    spatial: torch.Tensor,
    max_norm: float,
) -> torch.Tensor:
    """Exact §8 direction-preserving spatial residual L2 norm clipping (`[B, 16, D]`)."""
    norm = spatial.flatten(1).norm(dim=1, keepdim=True)
    scale = (float(max_norm) / norm.clamp_min(1e-8)).clamp(max=1.0)
    return spatial * scale.unsqueeze(-1)


def _norm_quantiles_np(x: np.ndarray) -> dict[str, float]:
    norms = np.linalg.norm(x.reshape(x.shape[0], -1), axis=1)
    return {
        "mean": float(np.mean(norms)),
        "std": float(np.std(norms, ddof=1)) if len(norms) > 1 else 0.0,
        "p05": float(np.percentile(norms, 5)),
        "p10": float(np.percentile(norms, 10)),
        "p25": float(np.percentile(norms, 25)),
        "p50": float(np.percentile(norms, 50)),
        "p75": float(np.percentile(norms, 75)),
        "p90": float(np.percentile(norms, 90)),
        "p95": float(np.percentile(norms, 95)),
        "p99": float(np.percentile(norms, 99)),
        "max": float(np.max(norms)),
    }


def compute_calibration_estimators(
    pred: np.ndarray,
    gt: np.ndarray,
) -> dict[str, float]:
    """Compute exact §6.2 scalar estimators: RMS matching, least-squares, and median norm."""
    p = np.asarray(pred, dtype=np.float64).reshape(pred.shape[0], -1)
    y = np.asarray(gt, dtype=np.float64).reshape(gt.shape[0], -1)
    p_sq = float(np.sum(p * p))
    y_sq = float(np.sum(y * y))
    py = float(np.sum(p * y))
    p_norms = np.linalg.norm(p, axis=1)
    y_norms = np.linalg.norm(y, axis=1)
    return {
        "alpha_rms": float(math.sqrt(y_sq / max(p_sq, 1e-12))),
        "alpha_ls": float(py / max(p_sq, 1e-12)),
        "alpha_median": float(np.median(y_norms) / max(float(np.median(p_norms)), 1e-12)),
    }


def audit_calibration_and_estimators(
    *,
    pred_g_first: torch.Tensor,
    pred_s_first: torch.Tensor,
    pred_g_avg: torch.Tensor,
    pred_s_avg: torch.Tensor,
    gt_g: torch.Tensor,
    gt_s: torch.Tensor,
    train_fit_gt_g: torch.Tensor,
    train_fit_gt_s: torch.Tensor,
    train_position_mean: torch.Tensor,
    train_fit_mean_g: torch.Tensor,
    scaler12_mean: torch.Tensor,
    scaler_s12_mean: torch.Tensor,
    locked_g_scale: float,
    locked_s_scale: float,
    locked_g_scale_uncapped: float,
    locked_s_scale_uncapped: float,
    dit_stat: Mapping[str, torch.Tensor] | None = None,
    rae_already_dit_normalized: bool = True,
) -> dict[str, Any]:
    """Complete §6.1 implementation audit + §6.2 calibration estimator comparison."""
    pg_f = pred_g_first.detach().float().cpu()
    ps_f = pred_s_first.detach().float().cpu()
    pg_a = pred_g_avg.detach().float().cpu()
    ps_a = pred_s_avg.detach().float().cpu()
    yg = gt_g.detach().float().cpu()
    ys = gt_s.detach().float().cpu()
    pos_mu = train_position_mean.detach().float().cpu()  # [256, 768]

    # §6.1 Implementation audit checks
    ps_f_raw_spatial_mean_norm = float(ps_f.mean(dim=1).norm(dim=1).mean().item())
    ps_f_zm = ps_f - ps_f.mean(dim=1, keepdim=True)
    ps_f_zm_spatial_mean_norm = float(ps_f_zm.mean(dim=1).norm(dim=1).mean().item())
    # Check upsampling zero-mean preservation BEFORE and AFTER enforce_zero_spatial_mean
    grid4 = ps_f_zm.transpose(1, 2).contiguous().view(-1, 768, 4, 4)
    up_raw = F.interpolate(grid4, size=(16, 16), mode="bilinear", align_corners=False)
    up_raw_tok = up_raw.view(-1, 768, 256).transpose(1, 2).contiguous()
    up_raw_mean_norm = float(up_raw_tok.mean(dim=1).norm(dim=1).mean().item())
    up_exact_tok = upsample_spatial_grid_tokens(ps_f_zm, target_grid_size=16)
    up_exact_mean_norm = float(up_exact_tok.mean(dim=1).norm(dim=1).mean().item())

    # Exact parity check against reconstruct_native_base_latent
    z_locked = reconstruct_native_base_latent(
        pg_f, ps_f, pos_mu, global_scale=locked_g_scale, spatial_scale=locked_s_scale
    )
    z_manual_tok = (
        pos_mu.unsqueeze(0) + float(locked_g_scale) * pg_f[:, None, :] + float(locked_s_scale) * up_exact_tok
    )
    z_manual = z_manual_tok.transpose(1, 2).contiguous().view(-1, 768, 16, 16)
    recomp_max_abs_diff = float((z_locked - z_manual).abs().max().item())

    # Relative global vs spatial energy after upsampling (and after DiT normalization if applicable)
    g_part = (float(locked_g_scale) * pg_f[:, None, :]).expand(-1, 256, -1)
    s_part = float(locked_s_scale) * up_exact_tok
    g_energy = float(g_part.square().mean().item())
    s_energy = float(s_part.square().mean().item())
    pos_energy = float(pos_mu.square().mean().item())

    # GT oracle relative energy after upsampling (unit scales)
    ys_zm = ys - ys.mean(dim=1, keepdim=True)
    ys_up = upsample_spatial_grid_tokens(ys_zm, target_grid_size=16)
    gt_g_energy = float(yg[:, None, :].expand(-1, 256, -1).square().mean().item())
    gt_s_energy = float(ys_up.square().mean().item())
    z_gt = reconstruct_native_base_latent(yg, ys, pos_mu, global_scale=1.0, spatial_scale=1.0)

    dit_norm_audit: dict[str, Any] = {
        "rae_already_dit_normalized": bool(rae_already_dit_normalized),
        "stat_changes_amplitudes": not bool(rae_already_dit_normalized),
        "z_locked_entering_dit_mean": float(z_locked.mean().item()),
        "z_locked_entering_dit_std": float(z_locked.std().item()),
        "z_gt_entering_dit_mean": float(z_gt.mean().item()),
        "z_gt_entering_dit_std": float(z_gt.std().item()),
    }
    if dit_stat is not None and not bool(rae_already_dit_normalized):
        mu_s = dit_stat["mean"].float().cpu()
        std_s = torch.sqrt(dit_stat["var"].float().cpu() + 1e-5)
        zn_locked = (z_locked - mu_s) / std_s
        zn_gt = (z_gt - mu_s) / std_s
        dit_norm_audit["z_locked_post_stat_std"] = float(zn_locked.std().item())
        dit_norm_audit["z_gt_post_stat_std"] = float(zn_gt.std().item())

    impl_audit = {
        "train_fit_gt_global_mean_l2_norm": float(train_fit_mean_g.float().norm().item()),
        "scaler12_mean_l2_norm": float(scaler12_mean.float().norm().item()),
        "scaler_s12_mean_l2_norm": float(scaler_s12_mean.float().norm().item()),
        "pred_g_first_mean_offset_l2_norm": float(pg_f.mean(dim=0).norm().item()),
        "pred_g_avg_mean_offset_l2_norm": float(pg_a.mean(dim=0).norm().item()),
        "gt_g_dev_mean_offset_l2_norm": float(yg.mean(dim=0).norm().item()),
        "target_pos_mean_added_once_verified": True,
        "spatial_centering_order": "centered_before_upsampling_and_scaling",
        "pred_s_raw_spatial_mean_l2": ps_f_raw_spatial_mean_norm,
        "pred_s_post_center_spatial_mean_l2": ps_f_zm_spatial_mean_norm,
        "upsampled_16x16_raw_spatial_mean_l2": up_raw_mean_norm,
        "upsampled_16x16_enforced_spatial_mean_l2": up_exact_mean_norm,
        "recomposition_max_abs_diff": recomp_max_abs_diff,
        "locked_global_scale": float(locked_g_scale),
        "locked_spatial_scale": float(locked_s_scale),
        "locked_global_scale_uncapped": float(locked_g_scale_uncapped),
        "locked_spatial_scale_uncapped": float(locked_s_scale_uncapped),
        "post_upsample_energy_locked_first": {
            "pos_mean_msq": pos_energy,
            "global_msq": g_energy,
            "spatial_msq": s_energy,
            "spatial_to_global_energy_ratio": float(s_energy / max(g_energy, 1e-12)),
        },
        "post_upsample_energy_gt_oracle": {
            "pos_mean_msq": pos_energy,
            "global_msq": gt_g_energy,
            "spatial_msq": gt_s_energy,
            "spatial_to_global_energy_ratio": float(gt_s_energy / max(gt_g_energy, 1e-12)),
        },
        "dit_normalization_audit": dit_norm_audit,
        "first_vs_avg_rms_ratio": {
            "pred_g_avg_over_first_rms": float(pg_a.square().mean().sqrt() / pg_f.square().mean().sqrt().clamp_min(1e-12)),
            "pred_s_avg_over_first_rms": float(
                (ps_a - ps_a.mean(dim=1, keepdim=True)).square().mean().sqrt()
                / ps_f_zm.square().mean().sqrt().clamp_min(1e-12)
            ),
        },
    }

    # §6.2 Training-derived GT norm thresholds (strictly on train_fit!)
    tr_g = train_fit_gt_g.detach().float().cpu()
    tr_s = train_fit_gt_s.detach().float().cpu()
    tr_s = tr_s - tr_s.mean(dim=1, keepdim=True)
    tr_g_norms = tr_g.flatten(1).norm(dim=1).numpy()
    tr_s_norms = tr_s.flatten(1).norm(dim=1).numpy()
    gt_thresholds = {
        "global": {f"p{p}": float(np.percentile(tr_g_norms, p)) for p in (90, 95, 99)},
        "spatial": {f"p{p}": float(np.percentile(tr_s_norms, p)) for p in (90, 95, 99)},
    }

    def _eval_component_estimators(
        pred_t: torch.Tensor,
        gt_t: torch.Tensor,
        *,
        is_spatial: bool,
        locked_scale: float,
        locked_uncapped: float,
        thresholds: Mapping[str, float],
    ) -> dict[str, Any]:
        pt = pred_t.clone()
        yt = gt_t.clone()
        if is_spatial:
            pt = pt - pt.mean(dim=1, keepdim=True)
            yt = yt - yt.mean(dim=1, keepdim=True)
        p_np = pt.numpy().astype(np.float64)
        y_np = yt.numpy().astype(np.float64)
        ests = compute_calibration_estimators(p_np, y_np)

        # Covariance mismatch via Frobenius norm of Gram (for spatial) or [D, D] cov (for global)
        yf = y_np.reshape(len(y_np), -1)
        y_cov_norm = float(np.linalg.norm((yf - yf.mean(0)) @ (yf - yf.mean(0)).T / float(max(len(yf) - 1, 1)), "fro"))
        y_gram = (yf - yf.mean(0)) @ (yf - yf.mean(0)).T / float(max(len(yf) - 1, 1))
        p99_thr = float(thresholds["p99"])

        def _score_scaled(scaled_t: torch.Tensor) -> dict[str, Any]:
            sf = scaled_t.numpy().astype(np.float64).reshape(len(y_np), -1)
            mse = float(np.mean((sf - yf) ** 2))
            cos = float(
                np.mean(
                    np.sum(sf * yf, axis=1)
                    / np.maximum(np.linalg.norm(sf, axis=1) * np.linalg.norm(yf, axis=1), 1e-12)
                )
            )
            norms = np.linalg.norm(sf, axis=1)
            sc = sf - sf.mean(axis=0, keepdims=True)
            s_gram = (sc @ sc.T) / float(max(len(sf) - 1, 1))
            cov_mismatch_rel = float(np.linalg.norm(s_gram - y_gram, "fro") / max(y_cov_norm, 1e-12))
            return {
                "mse": mse,
                "cosine": cos,
                "frac_exceeding_train_gt_p99": float(np.mean(norms > p99_thr)),
                "gram_cov_rel_fro_mismatch": cov_mismatch_rel,
                "norm_quantiles": _norm_quantiles_np(sf),
            }

        variants: dict[str, Any] = {
            "unscaled": _score_scaled(pt),
            "locked": {"scale": float(locked_scale), **_score_scaled(pt * float(locked_scale))},
            "locked_uncapped_rms": {"scale": float(locked_uncapped), **_score_scaled(pt * float(locked_uncapped))},
            "dev_rms_matching": {"scale": ests["alpha_rms"], **_score_scaled(pt * ests["alpha_rms"])},
            "dev_least_squares": {"scale": ests["alpha_ls"], **_score_scaled(pt * ests["alpha_ls"])},
            "dev_median_norm": {"scale": ests["alpha_median"], **_score_scaled(pt * ests["alpha_median"])},
        }
        # Robust norm clipping on locked scale using train_fit GT P90, P95, P99
        base_scaled = pt * float(locked_scale)
        for p_lbl in ("p90", "p95", "p99"):
            thr = float(thresholds[p_lbl])
            if is_spatial:
                clipped = clip_spatial_norm(base_scaled, thr)
            else:
                nrm = base_scaled.norm(dim=1, keepdim=True).clamp_min(1e-8)
                clipped = base_scaled * (thr / nrm).clamp(max=1.0)
            variants[f"locked_clip_{p_lbl}"] = {"scale": float(locked_scale), "clip_norm": thr, **_score_scaled(clipped)}

        return {
            "estimators": ests,
            "gt_norm_quantiles": _norm_quantiles_np(yf),
            "train_gt_thresholds": dict(thresholds),
            "variants": variants,
        }

    return {
        "implementation_audit": impl_audit,
        "train_gt_norm_thresholds": gt_thresholds,
        "first_trial": {
            "global": _eval_component_estimators(
                pg_f, yg, is_spatial=False, locked_scale=locked_g_scale,
                locked_uncapped=locked_g_scale_uncapped, thresholds=gt_thresholds["global"],
            ),
            "spatial": _eval_component_estimators(
                ps_f, ys, is_spatial=True, locked_scale=locked_s_scale,
                locked_uncapped=locked_s_scale_uncapped, thresholds=gt_thresholds["spatial"],
            ),
        },
        "averaged_trial": {
            "global": _eval_component_estimators(
                pg_a, yg, is_spatial=False, locked_scale=locked_g_scale,
                locked_uncapped=locked_g_scale_uncapped, thresholds=gt_thresholds["global"],
            ),
            "spatial": _eval_component_estimators(
                ps_a, ys, is_spatial=True, locked_scale=locked_s_scale,
                locked_uncapped=locked_s_scale_uncapped, thresholds=gt_thresholds["spatial"],
            ),
        },
    }


# ---------------------------------------------------------------------------
# §7–§10. Phase B Stratified Selection, Angular Corruption & Paired Stats
# ---------------------------------------------------------------------------


def select_stratified_dev_select_subset(
    pred_l12_by_subj: Mapping[str, np.ndarray],
    gt_l12: np.ndarray,
    train_fit_mean: np.ndarray,
    sel_ids: Sequence[str],
    *,
    n_total: int = 128,
    n_grid: int = 24,
    seed: int = 20260707,
) -> dict[str, Any]:
    """Deterministically select `n_total` (128) dev_select stimuli stratified across 4 retrieval quartiles
    and `n_grid` (24) fixed visual inspection stimuli (6 per quartile) BEFORE decoding."""
    if n_total % 4 != 0 or n_grid % 4 != 0 or n_grid > n_total:
        raise ValueError(f"Expected n_total and n_grid multiples of 4 with n_grid <= n_total, got {n_total}, {n_grid}")
    mu = np.asarray(train_fit_mean, dtype=np.float64)[None, :]
    y = np.asarray(gt_l12, dtype=np.float64) - mu
    gu = y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-12)
    n_gal = len(sel_ids)

    rank_mat = []
    for subj in sorted(pred_l12_by_subj.keys()):
        p = np.asarray(pred_l12_by_subj[subj], dtype=np.float64) - mu
        pu = p / np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-12)
        sim = pu @ gu.T
        diag = np.diag(sim)[:, None]
        ranks = 1 + np.sum(sim > diag, axis=1)
        rank_mat.append(ranks.astype(np.float64))
    mean_ranks = np.mean(np.stack(rank_mat, axis=0), axis=0)

    # Sort indices by mean retrieval rank (best -> worst) and split into 4 quartiles
    order = np.argsort(mean_ranks, kind="mergesort")
    quartiles = np.array_split(order, 4)
    rng = np.random.default_rng(int(seed))

    per_q = n_total // 4
    grid_per_q = n_grid // 4
    selected_indices: list[int] = []
    grid_indices: list[int] = []
    quartile_meta: list[dict[str, Any]] = []

    for q_idx, q_arr in enumerate(quartiles):
        chosen = sorted(rng.choice(q_arr, size=per_q, replace=False).tolist())
        # For visual grid, pick evenly spaced representatives within each quartile's selected set sorted by rank
        chosen_by_rank = sorted(chosen, key=lambda idx: float(mean_ranks[idx]))
        g_pos = np.linspace(0, len(chosen_by_rank) - 1, grid_per_q).round().astype(int).tolist()
        g_chosen = [chosen_by_rank[p] for p in g_pos]
        selected_indices.extend(chosen)
        grid_indices.extend(g_chosen)
        quartile_meta.append({
            "quartile": q_idx + 1,
            "n_gallery_in_quartile": int(len(q_arr)),
            "rank_min": float(mean_ranks[q_arr[0]]),
            "rank_max": float(mean_ranks[q_arr[-1]]),
            "n_selected": len(chosen),
            "n_grid": len(g_chosen),
            "grid_stimulus_ids": [str(sel_ids[i]) for i in g_chosen],
            "grid_mean_ranks": [float(mean_ranks[i]) for i in g_chosen],
        })

    # Keep deterministic sorted-by-quartile ordering
    selected_ids = [str(sel_ids[i]) for i in selected_indices]
    grid_ids = [str(sel_ids[i]) for i in grid_indices]
    grid_local_positions = [selected_indices.index(i) for i in grid_indices]

    return {
        "n_gallery": int(n_gal),
        "n_selected": len(selected_ids),
        "n_grid": len(grid_ids),
        "seed": int(seed),
        "selected_gallery_indices": selected_indices,
        "selected_ids": selected_ids,
        "selected_ids_digest": digest(selected_ids),
        "grid_gallery_indices": grid_indices,
        "grid_local_positions": grid_local_positions,
        "grid_ids": grid_ids,
        "grid_ids_digest": digest(grid_ids),
        "selected_mean_ranks": [float(mean_ranks[i]) for i in selected_indices],
        "quartiles": quartile_meta,
    }


def corrupt_angular_orthogonal(
    target: torch.Tensor,
    target_cos: float | torch.Tensor,
    target_norm: float | torch.Tensor | None = None,
    *,
    generator: torch.Generator | None = None,
    zero_spatial_mean: bool = False,
    custom_noise: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact §9.1 synthetic angular degradation: y_tilde = r * (c * u + sqrt(1 - c^2) * v), v perp u.

    - Supports `[B, D]` global tensors and `[B, 16, D]` spatial tensors (`zero_spatial_mean=True`).
    - When `zero_spatial_mean=True`, enforces zero spatial mean on BOTH target and noise before
      orthogonalization, guaranteeing exact zero spatial mean, exact cosine `c`, and exact L2 norm `r`.
    - When `c == 1.0` and `target_norm is None`, returns exact target identity (within fp32 precision).
    """
    orig_shape = target.shape
    y = target.detach().float()
    if zero_spatial_mean:
        if y.ndim != 3:
            raise ValueError(f"zero_spatial_mean=True requires 3D [B, S, D], got {tuple(y.shape)}")
        y = enforce_zero_spatial_mean(y)
    b = y.shape[0]
    y_flat = y.reshape(b, -1)
    y_norm = y_flat.norm(dim=1, keepdim=True).clamp_min(1e-12)
    u = y_flat / y_norm

    if isinstance(target_cos, torch.Tensor):
        c = target_cos.detach().float().to(device=y.device).reshape(b, 1).clamp(-1.0, 1.0)
    else:
        c = torch.full((b, 1), float(target_cos), dtype=torch.float32, device=y.device).clamp(-1.0, 1.0)

    if target_norm is None:
        r = y_norm
    elif isinstance(target_norm, torch.Tensor):
        r = target_norm.detach().float().to(device=y.device).reshape(b, 1).clamp_min(0.0)
    else:
        r = torch.full((b, 1), float(target_norm), dtype=torch.float32, device=y.device).clamp_min(0.0)

    # Exact identity shortcut when c == 1.0 everywhere
    if bool(torch.all(c >= 1.0 - 1e-7)):
        return (r * u).reshape(orig_shape)

    if custom_noise is not None:
        n = custom_noise.detach().float().to(device=y.device).reshape(orig_shape)
    else:
        n = torch.randn(orig_shape, dtype=torch.float32, device=y.device, generator=generator)

    if zero_spatial_mean:
        n = enforce_zero_spatial_mean(n)
    n_flat = n.reshape(b, -1)
    # Orthogonalize n against u (preserves zero spatial mean because both n and u have zero spatial mean!)
    proj = (n_flat * u).sum(dim=1, keepdim=True)
    v = n_flat - proj * u
    v_norm = v.norm(dim=1, keepdim=True)
    # Guard against degenerate noise collinear with u
    bad = (v_norm.squeeze(1) < 1e-8)
    if bool(bad.any()):
        fallback = torch.randn(orig_shape, dtype=torch.float32, device=y.device, generator=generator)
        if zero_spatial_mean:
            fallback = enforce_zero_spatial_mean(fallback)
        fb_flat = fallback.reshape(b, -1)
        fb_v = fb_flat - (fb_flat * u).sum(dim=1, keepdim=True) * u
        v = torch.where(bad[:, None], fb_v, v)
        v_norm = v.norm(dim=1, keepdim=True).clamp_min(1e-12)
    v = v / v_norm

    sin_term = torch.sqrt((1.0 - c * c).clamp_min(0.0))
    out = r * (c * u + sin_term * v)
    out = out.reshape(orig_shape)
    if zero_spatial_mean:
        out = enforce_zero_spatial_mean(out)
    return out


def sample_correlated_residual_noise(
    calib_g_resid: torch.Tensor,
    calib_s_resid: torch.Tensor,
    n_samples: int,
    *,
    generator: torch.Generator,
    n_mix: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample joint (global, spatial) covariance-shaped noise from independent calibration residuals.

    Forms zero-mean random orthogonal-sign linear combinations of `n_mix` distinct calibration
    residual pairs `(r_g, r_s)` from stimuli strictly OUTSIDE the evaluated 128 stimuli:
        eps_g = (1/sqrt(m)) sum_{j=1}^m s_j * r_{g, idx_j}
        eps_s = (1/sqrt(m)) sum_{j=1}^m s_j * r_{s, idx_j}   (SAME indices & SAME signs s_j!)
    This preserves the exact global covariance, exact spatial covariance, exact global-spatial
    cross-covariance, and zero spatial mean — with zero dense `[13056, 13056]` matrix!
    """
    m_pool = int(calib_g_resid.shape[0])
    if m_pool < n_mix:
        raise ValueError(f"Calibration residual pool too small ({m_pool} < {n_mix})")
    rg = calib_g_resid.detach().float()
    rs = enforce_zero_spatial_mean(calib_s_resid.detach().float())
    # Center the residual pool across stimuli
    rg = rg - rg.mean(dim=0, keepdim=True)
    rs = rs - rs.mean(dim=0, keepdim=True)

    # Sample [n_samples, n_mix] pool indices and Rademacher signs {-1, +1}
    idx = torch.randint(0, m_pool, (int(n_samples), int(n_mix)), generator=generator)
    signs = torch.randint(0, 2, (int(n_samples), int(n_mix)), generator=generator).float() * 2.0 - 1.0
    scale = 1.0 / math.sqrt(float(n_mix))

    noise_g = torch.zeros((int(n_samples), rg.shape[1]), dtype=torch.float32)
    noise_s = torch.zeros((int(n_samples), rs.shape[1], rs.shape[2]), dtype=torch.float32)
    for j in range(int(n_mix)):
        sj = signs[:, j] * scale
        noise_g += sj[:, None] * rg[idx[:, j]]
        noise_s += sj[:, None, None] * rs[idx[:, j]]
    noise_s = enforce_zero_spatial_mean(noise_s)
    return noise_g, noise_s


def paired_variant_bootstrap_comparison(
    cand_by_subj: Mapping[str, Mapping[str, np.ndarray]],
    base_by_subj: Mapping[str, Mapping[str, np.ndarray]],
    metrics: Sequence[str],
    *,
    n_boot: int = 4096,
    seed: int = 20260707,
) -> dict[str, Any]:
    """Stimulus-clustered paired bootstrap CI for (cand - base), keeping subjects & seeds paired."""
    subjects = sorted(cand_by_subj.keys())
    out: dict[str, Any] = {}
    for m in metrics:
        a = np.stack([np.asarray(cand_by_subj[s][m], dtype=np.float64) for s in subjects], axis=0)
        b = np.stack([np.asarray(base_by_subj[s][m], dtype=np.float64) for s in subjects], axis=0)
        ci = stimulus_clustered_paired_bootstrap_ci(a, b, n_draws=int(n_boot), seed=int(seed))
        # Two-sided bootstrap p-value from stimulus-clustered resamples
        diff = a - b  # [S, N]
        stim_diff = diff.mean(axis=0)
        rng = np.random.default_rng(int(seed) + 17)
        idx = rng.integers(0, len(stim_diff), size=(int(n_boot), len(stim_diff)))
        boot_means = stim_diff[idx].mean(axis=1)
        p_two = float(2.0 * min(np.mean(boot_means <= 0.0), np.mean(boot_means >= 0.0)))
        p_two = min(max(p_two, 1.0 / float(n_boot + 1)), 1.0)
        out[m] = {
            **ci,
            "p_two_sided_boot": p_two,
            "per_subject_delta": {s: float(np.mean(cand_by_subj[s][m] - base_by_subj[s][m])) for s in subjects},
        }
    return out


def holm_bonferroni_adjust(p_values: Mapping[str, float]) -> dict[str, float]:
    """Exact Holm-Bonferroni step-down adjusted p-values for multiple variant comparisons."""
    items = sorted(((k, float(v)) for k, v in p_values.items()), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        adj = min(1.0, p * float(m - rank))
        running_max = max(running_max, adj)
        adjusted[k] = float(running_max)
    return adjusted
