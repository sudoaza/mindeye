#!/usr/bin/env python3
"""Stage 7.7 Phase A — CPU Representation Audit (read-only, zero GPU, zero sealed access).

Uses ONLY the persisted RunPod volume representations under:
    /workspace/things-eeg2/stage7_6b_repair/dev_representations/
plus `train_fit` ground-truth DINO_L12 bank (for train_fit-only GT PCA & P90/P95/P99 norm
thresholds) and exact locked calibration scales from `stage7_6b_repair_report.json`.

Executes:
  - §2  Manifest SHA-256, shape, alignment & zero-sealed-cohort verification
  - §3  Unbalanced random-effects variance decomposition & 100-split cross-repetition
        covariance across all 8 representations × 9 training subjects (+ cross-session
        check if session metadata is present)
  - §4  DINO_L12 target alignment audit: train_fit GT PCA curves (K=8..768), directional
        parallel/orthogonal energy decomposition, linear CKA / RSM / distance preservation,
        and 5-fold stimulus-disjoint cross-fitted Procrustes / scalar / diagonal checks
  - §5  Spatial conditional independence audit (5-fold cross-fitted global residualization)
        and orthonormal 4x4 2D DCT spatial frequency decomposition (+ 4x4 heatmaps)
  - §6  Calibration implementation audit & RMS / LS / median / clipped estimator comparison
"""

from __future__ import annotations

import os as _os

for _k, _v in (("OPENBLAS_NUM_THREADS", "1"), ("OMP_NUM_THREADS", "8"), ("MKL_NUM_THREADS", "8")):
    _os.environ.setdefault(_k, _v)

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from safetensors.torch import load_file as load_safetensors_pt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_stage7_1_unified_base as s71  # noqa: E402
import run_stage7_3 as s73  # noqa: E402
from mindseye.cache import write_json  # noqa: E402
from mindseye.stage7_1_unified_base import (  # noqa: E402
    load_stage71_base_bank,
    reconstruct_canonical_stage71_splits,
)
from mindseye.stage7_7_diagnostics import (  # noqa: E402
    STAGE7_7_COV_KS,
    STAGE7_7_PCA_KS,
    aggregate_subject_reps,
    audit_calibration_and_estimators,
    build_subject_stimulus_index,
    cross_repetition_covariance_audit,
    decompose_repetition_variance,
    directional_alignment_audit,
    evaluate_pca_subspace_alignment,
    fit_gt_dino_pca,
    representation_geometry_audit,
    spatial_dct_frequency_audit,
    spatial_global_independence_audit,
    verify_dev_representations_manifest,
)


def _log(msg: str) -> None:
    print(f"[Stage7.7-A] {msg}", flush=True)


_FORK_CTX: dict[str, Any] = {}


def _sec3_worker(item: tuple[int, str]) -> tuple[str, dict[str, Any], dict[str, Any], bool]:
    s_i, subj = item
    ctx = _FORK_CTX
    idx_s = ctx["subj_index"][subj]
    rows_s = idx_s["row_indices"]
    x_s = ctx["tensor"][rows_s].float().numpy()
    if ctx["is_spatial"]:
        x_s = (x_s - x_s.mean(axis=1, keepdims=True)).reshape(len(rows_s), -1)

    val_row_ids = [ctx["all_rep_alignment"][int(r)]["val_multirep_row_idx"] for r in rows_s]
    sess_ids = _try_load_session_ids(ctx["neuro_cache_dir"], ctx["cache_tag"], subj, val_row_ids)
    has_sess = sess_ids is not None

    vd = decompose_repetition_variance(x_s, idx_s["stim_indices"])
    vd_clean = {k: v for k, v in vd.items() if k not in ("per_dim_signal_var", "per_dim_noise_var")}

    cov_res = cross_repetition_covariance_audit(
        x_s,
        idx_s["by_stim"],
        n_splits=int(ctx["n_splits"]),
        n_spec_splits=5 if ctx["is_spatial"] else 10,
        n_null_shuffles=int(ctx["n_null_shuffles"]),
        seed=20260707 + 101 * s_i,
        cov_ks=STAGE7_7_COV_KS,
        session_ids=sess_ids,
    )
    return subj, vd_clean, cov_res, has_sess


def _sec4_worker(item: tuple[int, str]) -> tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]:
    s_i, subj = item
    ctx = _FORK_CTX
    idx_s = ctx["subj_index"][subj]
    mode = ctx["mode"]
    x_all = ctx["tensor"][idx_s["row_indices"]].float().numpy()
    x_agg = aggregate_subject_reps(x_all, idx_s, mode=mode)
    pca_res = evaluate_pca_subspace_alignment(
        x_agg, ctx["gt_l12_sel"], ctx["pca_gt"], ks=STAGE7_7_PCA_KS,
        all_reps_pred=x_all if mode == "first" else None,
        all_reps_stim_indices=idx_s["stim_indices"] if mode == "first" else None,
    )
    dir_res = directional_alignment_audit(x_agg, ctx["gt_l12_sel"], ctx["mu_l12_tr"])
    geom_res = representation_geometry_audit(
        x_agg, ctx["gt_l12_sel"], ctx["mu_l12_tr"], n_folds=5, seed=20260707 + 37 * s_i
    )
    return subj, pca_res, dir_res, geom_res


def _sec5_worker(item: tuple[int, str]) -> tuple[str, dict[str, Any], dict[str, Any]]:
    s_i, subj = item
    ctx = _FORK_CTX
    idx_s = ctx["subj_index"][subj]
    mode = ctx["mode"]
    g_all = ctx["st_76_g"][idx_s["row_indices"]].float().numpy()
    s_all = ctx["st_76_s"][idx_s["row_indices"]].float().numpy()
    g_agg = aggregate_subject_reps(g_all, idx_s, mode=mode)
    s_agg = aggregate_subject_reps(s_all, idx_s, mode=mode)
    ind_res = spatial_global_independence_audit(
        g_agg, s_agg, ctx["gt_s12_sel"],
        train_pos_mean_s4=ctx["mu_s12_pos_tr"],
        all_reps_g=g_all if mode == "first" else None,
        all_reps_s=s_all if mode == "first" else None,
        all_reps_stim_indices=idx_s["stim_indices"] if mode == "first" else None,
        n_folds=5, seed=20260707 + 53 * s_i,
    )
    dct_res = spatial_dct_frequency_audit(
        s_agg, ctx["gt_s12_sel"],
        train_pos_mean_s4=ctx["mu_s12_pos_tr"],
        all_reps_s=s_all if mode == "first" else None,
        all_reps_stim_indices=idx_s["stim_indices"] if mode == "first" else None,
    )
    return subj, ind_res, dct_res


def _run_subject_jobs(worker_fn: Any, items: Sequence[tuple[int, str]], workers: int) -> list[Any]:
    n_w = min(int(workers), len(items))
    if n_w <= 1:
        return [worker_fn(it) for it in items]
    with mp.get_context("fork").Pool(processes=n_w) as pool:
        return list(pool.map(worker_fn, items))


def _macro_mean_dict(dicts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Recursively average numeric scalars / lists-of-floats across a sequence of nested dicts."""
    if not dicts:
        return {}
    first = dicts[0]
    out: dict[str, Any] = {}
    for k, v in first.items():
        if isinstance(v, bool):
            out[k] = all(bool(d.get(k)) for d in dicts)
        elif isinstance(v, (int, float)):
            vals = [float(d[k]) for d in dicts if d.get(k) is not None and math.isfinite(float(d[k]))]
            out[k] = float(np.mean(vals)) if vals else None
        elif isinstance(v, Mapping):
            out[k] = _macro_mean_dict([d[k] for d in dicts if isinstance(d.get(k), Mapping)])
        elif isinstance(v, list) and v and all(isinstance(x, (int, float)) or x is None for x in v):
            arr = np.array([[np.nan if x is None else float(x) for x in d[k]] for d in dicts], dtype=np.float64)
            with np.errstate(invalid="ignore"):
                m = np.nanmean(arr, axis=0)
            out[k] = [None if math.isnan(float(x)) else float(x) for x in m]
        elif isinstance(v, list) and v and all(isinstance(row, list) for row in v):
            # 2D numeric grid (e.g., 4x4 DCT heatmaps)
            arr = np.array(
                [[[np.nan if x is None else float(x) for x in row] for row in d[k]] for d in dicts],
                dtype=np.float64,
            )
            with np.errstate(invalid="ignore"):
                m = np.nanmean(arr, axis=0)
            out[k] = [[None if math.isnan(float(x)) else float(x) for x in row] for row in m]
    return out


def _collect_sealed_id_sets(workspace_root: Path) -> dict[str, list[str]]:
    """Collect any persisted sealed_512* ID lists strictly for disjointness verification."""
    found: dict[str, list[str]] = {}
    candidates = [
        ("sealed_512c", workspace_root / "stage7_6" / "run" / "sealed_512c_manifest.json", "sealed_512c_ids"),
        ("sealed_512d", workspace_root / "stage7_6b_repair" / "run" / "sealed_512d_manifest.json", "sealed_512d_ids"),
        ("sealed_512b", workspace_root / "stage7_5_mlp_mapper" / "run" / "sealed_512b_manifest.json", "sealed_512b_ids"),
    ]
    for name, path, key in candidates:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if key in data:
                found[name] = [str(i) for i in data[key]]
    return found


def _try_load_session_ids(
    neuro_cache_dir: Path,
    cache_tag: str,
    subject: str,
    val_multirep_row_indices: Sequence[int],
) -> list[Any] | None:
    """Return recording-session IDs per row if persisted in the subject neuro cache JSON."""
    mp = neuro_cache_dir / f"{subject}{cache_tag}.json"
    if not mp.is_file():
        return None
    meta = json.loads(mp.read_text(encoding="utf-8"))
    for key in ("val_multirep_sessions", "val_multirep_session_ids", "val_sessions"):
        if key in meta and isinstance(meta[key], list):
            arr = meta[key]
            return [arr[int(r)] for r in val_multirep_row_indices]
    return None


def _plot_dct_heatmaps(dct_macro_first: Mapping[str, Any], dct_macro_avg: Mapping[str, Any], out_path: Path) -> None:
    """Render 4x4 spatial DCT frequency heatmaps (energy, cosine, reliability, 2-way)."""
    panels = [
        ("GT Energy Frac", dct_macro_first["gt_energy_frac_4x4"], "viridis", "{:.3f}"),
        ("Pred Energy Frac (1st)", dct_macro_first["pred_energy_frac_4x4"], "viridis", "{:.3f}"),
        ("Cosine Align (1st)", dct_macro_first["cosine_alignment_4x4"], "magma", "{:.3f}"),
        ("Cosine Align (Avg)", dct_macro_avg["cosine_alignment_4x4"], "magma", "{:.3f}"),
        ("Single-Trial Rel (ICC)", dct_macro_first["single_trial_reliability_4x4"], "cividis", "{:.3f}"),
        ("Image 2-Way (Avg)", dct_macro_avg["image_disc_2way_4x4"], "plasma", "{:.3f}"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.0), dpi=160)
    for ax, (title, grid, cmap, fmt) in zip(axes.flat, panels):
        arr = np.array([[np.nan if x is None else float(x) for x in row] for row in grid], dtype=np.float64)
        im = ax.imshow(arr, cmap=cmap, aspect="equal")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xlabel("Horiz freq v", fontsize=8)
        ax.set_ylabel("Vert freq u", fontsize=8)
        vmax = np.nanmax(arr) if np.any(np.isfinite(arr)) else 1.0
        vmin = np.nanmin(arr) if np.any(np.isfinite(arr)) else 0.0
        mid = 0.5 * (vmin + vmax)
        for u in range(4):
            for v in range(4):
                val = arr[u, v]
                txt = "DC" if (u == 0 and v == 0) else (fmt.format(val) if math.isfinite(val) else "—")
                col = "white" if (not math.isfinite(val) or val < mid) else "black"
                ax.text(v, u, txt, ha="center", va="center", fontsize=8, color=col, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Stage 7.7 §5.2 — DINO_L12 4x4 Spatial Residual 2D DCT Frequency Audit (9-Subject Macro)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_pca_alignment_curves(pca_macro: Mapping[str, Any], out_path: Path) -> None:
    """Render DINO_L12 train_fit GT PCA alignment curves: ridge vs direct (first & avg)."""
    ks = [int(k) for k in STAGE7_7_PCA_KS]
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.0), dpi=160)
    series = [
        ("7.2 ridge (first)", pca_macro["stage72_ridge_first"], "#d95f02", "--", "o"),
        ("7.6b direct (first)", pca_macro["stage76b_direct_first"], "#1b9e77", "-", "o"),
        ("7.2 ridge (avg)", pca_macro["stage72_ridge_avg"], "#e7298a", "--", "s"),
        ("7.6b direct (avg)", pca_macro["stage76b_direct_avg"], "#7570b3", "-", "s"),
    ]
    specs = [
        ("pairwise_2way", "Pairwise 2-Way Acc", (0.55, 0.90)),
        ("cosine", "Subspace Cosine", (0.0, 0.35)),
        ("variance_ratio", "Pred / GT Variance Ratio", None),
        ("oos_r2", "Out-of-Sample R²", None),
    ]
    for ax, (metric, ylabel, ylim) in zip(axes, specs):
        for label, data, col, ls, mk in series:
            ys = [float(data["cumulative"][str(k)][metric]) for k in ks]
            ax.plot(ks, ys, label=label, color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.8)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ks)
        ax.set_xticklabels([str(k) for k in ks], fontsize=8)
        ax.set_xlabel("GT DINO_L12 PCA Subspace K", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.grid(True, alpha=0.3)
        if ylim is not None:
            ax.set_ylim(*ylim)
    axes[0].legend(fontsize=7.5, loc="lower right")
    fig.suptitle("Stage 7.7 §4.1 — DINO_L12 Ground-Truth PCA Subspace Alignment (train_fit basis, 9-Subject Macro)", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    p = argparse.ArgumentParser(description="Stage 7.7 Phase A — CPU Representation Audit")
    p.add_argument("--repr-dir", type=Path, default=Path("/workspace/things-eeg2/stage7_6b_repair/dev_representations"))
    p.add_argument("--repair-report", type=Path, default=Path("/workspace/things-eeg2/stage7_6b_repair/run/stage7_6b_repair_report.json"))
    p.add_argument("--s72-dir", type=Path, default=s73.DEFAULT_S72_DIR)
    p.add_argument("--neuro-cache-dir", type=Path, default=s71.DEFAULT_NEURO_DIR)
    p.add_argument("--cache-tag", type=str, default=s71.DEFAULT_CACHE_TAG)
    p.add_argument("--sub01-s5-neuro-cache-json", type=Path, default=s71.DEFAULT_SUB01_S5_JSON)
    p.add_argument("--dit-cache-dir", type=Path, default=s71.DEFAULT_DIT_CACHE_DIR)
    p.add_argument("--split-seed", type=int, default=20260501)
    p.add_argument("--n-splits", type=int, default=100)
    p.add_argument("--n-null-shuffles", type=int, default=20)
    p.add_argument("--workers", type=int, default=9)
    p.add_argument("--output-dir", type=Path, default=Path("/workspace/things-eeg2/stage7_7/phase_a"))
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    workspace_root = args.repr_dir.parent.parent

    # ------------------------------------------------------------------
    # §2. Verify persisted artifacts, hashes, shapes, alignment & zero-sealed
    # ------------------------------------------------------------------
    sealed_sets = _collect_sealed_id_sets(workspace_root)
    manifest_audit = verify_dev_representations_manifest(
        args.repr_dir, sealed_id_sets=sealed_sets, verify_hashes=True
    )
    _log(
        f"§2 Verified dev_representations: n_stim={manifest_audit['n_stimuli']} "
        f"n_subj={manifest_audit['n_subjects']} n_all_rep={manifest_audit['n_all_rep_rows']} "
        f"sealed_checked={manifest_audit['sealed_disjointness_checked']}"
    )

    manifest = json.loads((args.repr_dir / "manifest.json").read_text(encoding="utf-8"))
    subjects: list[str] = [str(s) for s in manifest["subjects"]]
    sel_ids: list[str] = [str(i) for i in manifest["sel_image_ids"]]
    all_rep_alignment: list[dict[str, Any]] = manifest["all_rep_row_alignment"]
    subj_index = build_subject_stimulus_index(all_rep_alignment, subjects, sel_ids)

    # Load persisted safetensors (pure CPU)
    _log("Loading persisted safetensors on CPU...")
    st_72 = load_safetensors_pt(str(args.repr_dir / "stage72_dev_predictions.safetensors"), device="cpu")
    st_76 = load_safetensors_pt(str(args.repr_dir / "stage76b_repair_dev_predictions.safetensors"), device="cpu")
    st_tgt = load_safetensors_pt(str(args.repr_dir / "dev_targets_and_stats.safetensors"), device="cpu")

    # Verify principal shapes explicitly against Stage 7.7 §2 table
    assert tuple(st_76["shared_pooled"].shape) == (41506, 768)
    assert tuple(st_76["pred_dino_l12"].shape) == (41506, 768)
    assert tuple(st_76["pred_dino_l12_spatial_4x4"].shape) == (41506, 16, 768)
    assert tuple(st_76["pred_dino_l06"].shape) == (41506, 768)
    assert tuple(st_76["pred_clip_vith"].shape) == (41506, 1024)

    gt_l12_sel = st_tgt["gt_dino_l12_global"].float().numpy()  # [1144, 768]
    gt_s12_sel = st_tgt["gt_dino_l12_spatial_4x4"].float().numpy()  # [1144, 16, 768]
    mu_l12_tr = st_tgt["train_fit_mean_dino_l12"].float().numpy()  # [768]
    mu_s12_pos_tr = st_tgt["train_fit_mean_dino_l12_spatial_pos"].float().numpy()  # [16, 768]

    # Load train_fit GT DINO_L12 strictly for GT PCA & train_fit GT norm thresholds
    canon = reconstruct_canonical_stage71_splits(
        sub01_s5_neuro_cache_json=args.sub01_s5_neuro_cache_json, split_seed=int(args.split_seed)
    )
    tr_ids = list(canon["train_fit_ids"])
    bank = load_stage71_base_bank(
        Path(args.s72_dir) / "base_bank" / "base_bank_manifest.json",
        load_l02=False, load_l06=False, load_l12=True, load_native_cohort=False,
    )
    tr_idx = [bank["id_to_idx"][i] for i in tr_ids if i in bank["id_to_idx"]]
    gt_l12_train_fit = bank["l12_global"][tr_idx].float()  # [N_tr, 768]
    gt_s12_train_fit = bank["l12_spatial_4x4"][tr_idx].float()  # [N_tr, 16, 768]
    pos_mean_256 = bank["l12_train_position_mean"].float()  # [256, 768]

    # Check exact match between persisted mu_l12_tr and freshly computed train_fit mean
    mu_diff = float(np.max(np.abs(gt_l12_train_fit.mean(dim=0).numpy() - mu_l12_tr)))
    _log(f"Loaded train_fit GT bank (n={len(tr_idx)}); max|mu_l12_tr diff|={mu_diff:.2e}")
    assert mu_diff < 1e-5, f"train_fit_mean_dino_l12 mismatch: {mu_diff}"

    # ------------------------------------------------------------------
    # §3. Repetition Reliability & Signal Decomposition (8 reps x 9 subjects)
    # ------------------------------------------------------------------
    torch.set_num_threads(1)
    subj_items = list(enumerate(subjects))
    _log(
        f"§3 Running repetition variance decomposition & {args.n_splits}-split cross-repetition covariance "
        f"(workers={args.workers})..."
    )
    rep_specs: list[tuple[str, torch.Tensor, bool]] = [
        ("stage72_shared_pooled", st_72["shared_pooled"], False),
        ("stage72_dino_l06", st_72["pred_dino_l06"], False),
        ("stage72_ridge_dino_l12", st_72["pred_dino_l12_ridge"], False),
        ("stage76b_repair_shared_pooled", st_76["shared_pooled"], False),
        ("stage76b_repair_direct_dino_l12", st_76["pred_dino_l12"], False),
        ("stage76b_repair_dino_l06", st_76["pred_dino_l06"], False),
        ("stage76b_repair_clip_vith", st_76["pred_clip_vith"], False),
        ("stage76b_repair_dino_l12_spatial_residual", st_76["pred_dino_l12_spatial_4x4"], True),
    ]

    sec3_results: dict[str, Any] = {}
    session_meta_available = False
    for rep_name, tensor, is_spatial in rep_specs:
        t_r = time.time()
        _FORK_CTX.clear()
        _FORK_CTX.update({
            "subj_index": subj_index,
            "tensor": tensor,
            "is_spatial": is_spatial,
            "all_rep_alignment": all_rep_alignment,
            "neuro_cache_dir": args.neuro_cache_dir,
            "cache_tag": args.cache_tag,
            "n_splits": int(args.n_splits),
            "n_null_shuffles": int(args.n_null_shuffles),
        })
        per_subj_var: dict[str, Any] = {}
        per_subj_cov: dict[str, Any] = {}
        for subj, vd_clean, cov_res, has_sess in _run_subject_jobs(_sec3_worker, subj_items, args.workers):
            if has_sess:
                session_meta_available = True
            per_subj_var[subj] = vd_clean
            per_subj_cov[subj] = cov_res

        macro_var = _macro_mean_dict(list(per_subj_var.values()))
        macro_cov = _macro_mean_dict(list(per_subj_cov.values()))
        sec3_results[rep_name] = {
            "variance_decomposition": {"train_macro": macro_var, "per_subject": per_subj_var},
            "cross_repetition_covariance": {"train_macro": macro_cov, "per_subject": per_subj_cov},
        }
        _log(
            f"  [{rep_name}] rel1={macro_var['single_trial_reliability']:.4f} "
            f"rel_avg={macro_var['averaged_trial_reliability']:.4f} "
            f"split_cos={macro_cov['split_half_cosine_mean']:.4f} "
            f"split_2w={macro_cov['split_half_pairwise_2way_mean']:.4f} "
            f"eff_pos={macro_cov['effective_rank_pos_raw']:.1f} "
            f"eff_cv={macro_cov['effective_rank_cv']:.1f} "
            f"n_gt_null={macro_cov['n_eigs_above_null_max_p95']:.1f} ({time.time() - t_r:.1f}s)"
        )

    # ------------------------------------------------------------------
    # §4. DINO_L12 Target Alignment Audit (GT PCA, Directional, Geometry)
    # ------------------------------------------------------------------
    _log("§4 Running DINO_L12 ground-truth PCA, directional decomposition, and geometry audit...")
    pca_gt = fit_gt_dino_pca(gt_l12_train_fit.numpy())
    pca_gt_summary = {
        "n_train_fit": pca_gt["n_train_fit"],
        "cumulative_gt_train_fit_var_explained": {
            str(k): float(pca_gt["cumulative_explained_variance_ratio"][k - 1]) for k in STAGE7_7_PCA_KS
        },
        "top_16_eigenvalues": [float(v) for v in pca_gt["eigenvalues"][:16]],
    }

    sec4_pca: dict[str, Any] = {}
    sec4_dir: dict[str, Any] = {}
    sec4_geom: dict[str, Any] = {}

    align_specs = [
        ("stage72_ridge", st_72["pred_dino_l12_ridge"]),
        ("stage76b_direct", st_76["pred_dino_l12"]),
    ]
    for model_tag, tensor in align_specs:
        for mode in ("first", "avg"):
            key = f"{model_tag}_{mode}"
            _FORK_CTX.clear()
            _FORK_CTX.update({
                "subj_index": subj_index,
                "tensor": tensor,
                "mode": mode,
                "gt_l12_sel": gt_l12_sel,
                "pca_gt": pca_gt,
                "mu_l12_tr": mu_l12_tr,
            })
            per_s_pca: dict[str, Any] = {}
            per_s_dir: dict[str, Any] = {}
            per_s_geom: dict[str, Any] = {}
            for subj, pca_res, dir_res, geom_res in _run_subject_jobs(_sec4_worker, subj_items, args.workers):
                per_s_pca[subj] = pca_res
                per_s_dir[subj] = dir_res
                per_s_geom[subj] = geom_res
            sec4_pca[key] = {"train_macro": _macro_mean_dict(list(per_s_pca.values())), "per_subject": per_s_pca}
            sec4_dir[key] = {"train_macro": _macro_mean_dict(list(per_s_dir.values())), "per_subject": per_s_dir}
            sec4_geom[key] = {"train_macro": _macro_mean_dict(list(per_s_geom.values())), "per_subject": per_s_geom}
            g_m = sec4_geom[key]["train_macro"]
            d_m = sec4_dir[key]["train_macro"]
            _log(
                f"  [{key}] CKA={g_m['linear_cka']:.4f} RSM_r={g_m['rsm_pearson']:.4f} "
                f"par_E={d_m['global_parallel_energy_fraction']:.4f} neg_cos={d_m['negative_cosine_frequency']:.3f} | "
                f"raw_2w={g_m['raw']['pairwise_2way']:.4f} proc_2w={g_m['cv_orthogonal_procrustes']['pairwise_2way']:.4f} "
                f"diag_2w={g_m['cv_diagonal_shrunk_calibration']['pairwise_2way']:.4f}"
            )

    _plot_pca_alignment_curves(
        {k: v["train_macro"] for k, v in sec4_pca.items()},
        out_dir / "fig_pca_alignment_curves.png",
    )

    # ------------------------------------------------------------------
    # §5. Spatial Information Independence & 2D DCT Audit
    # ------------------------------------------------------------------
    _log("§5 Running spatial global-residualization independence & 2D DCT frequency audit...")
    sec5_indep: dict[str, Any] = {}
    sec5_dct: dict[str, Any] = {}
    for mode in ("first", "avg"):
        _FORK_CTX.clear()
        _FORK_CTX.update({
            "subj_index": subj_index,
            "mode": mode,
            "st_76_g": st_76["pred_dino_l12"],
            "st_76_s": st_76["pred_dino_l12_spatial_4x4"],
            "gt_s12_sel": gt_s12_sel,
            "mu_s12_pos_tr": mu_s12_pos_tr,
        })
        per_s_ind: dict[str, Any] = {}
        per_s_dct: dict[str, Any] = {}
        for subj, ind_res, dct_res in _run_subject_jobs(_sec5_worker, subj_items, args.workers):
            per_s_ind[subj] = ind_res
            per_s_dct[subj] = dct_res
        sec5_indep[mode] = {"train_macro": _macro_mean_dict(list(per_s_ind.values())), "per_subject": per_s_ind}
        sec5_dct[mode] = {"train_macro": _macro_mean_dict(list(per_s_dct.values())), "per_subject": per_s_dct}
        im = sec5_indep[mode]["train_macro"]
        _log(
            f"  [spatial indep {mode}] raw_cos={im['before_global_residualization']['spatial_cosine']:.4f} "
            f"-> indep_cos={im['after_global_residualization']['spatial_cosine']:.4f} | "
            f"pos_2w={im['before_global_residualization']['pos_correct_vs_shuffled_2way']:.4f} "
            f"-> {im['after_global_residualization']['pos_correct_vs_shuffled_2way']:.4f} | "
            f"img_2w={im['after_global_residualization']['image_matched_vs_shuffled_2way']:.4f} | "
            f"dR2={im['incremental_r2_from_spatial_over_global']:+.5f} "
            f"(G->S R2={im['r2_global_predicting_pred_spatial']:.4f})"
        )
    _FORK_CTX.clear()

    _plot_dct_heatmaps(
        sec5_dct["first"]["train_macro"],
        sec5_dct["avg"]["train_macro"],
        out_dir / "fig_spatial_dct_heatmaps.png",
    )

    # ------------------------------------------------------------------
    # §6. Calibration Audit (exact locked values from stage7_6b_repair_report.json)
    # ------------------------------------------------------------------
    _log("§6 Running calibration implementation & estimator audit...")
    repair_report_path = args.repair_report
    if not repair_report_path.is_file():
        repair_report_path = ROOT / "docs" / "assets" / "stage7_6b_repair" / "stage7_6b_repair_report.json"
    repair_report = json.loads(repair_report_path.read_text(encoding="utf-8"))
    cal_ho = repair_report["calibration_holdout"]
    locked_g_scale = float(cal_ho["g_scale"])
    locked_s_scale = float(cal_ho["s_scale"])
    locked_g_unc = float(cal_ho["g_scale_uncapped"])
    locked_s_unc = float(cal_ho["s_scale_uncapped"])

    # Pool all 9 subjects' first-trial and averaged dev_select predictions aligned with repeated GT
    pg_first_all, ps_first_all, pg_avg_all, ps_avg_all, yg_all, ys_all = [], [], [], [], [], []
    gt_g_t = torch.from_numpy(gt_l12_sel)
    gt_s_t = torch.from_numpy(gt_s12_sel)
    for subj in subjects:
        idx_s = subj_index[subj]
        g_all = st_76["pred_dino_l12"][idx_s["row_indices"]].float().numpy()
        s_all = st_76["pred_dino_l12_spatial_4x4"][idx_s["row_indices"]].float().numpy()
        pg_first_all.append(torch.from_numpy(aggregate_subject_reps(g_all, idx_s, mode="first")))
        ps_first_all.append(torch.from_numpy(aggregate_subject_reps(s_all, idx_s, mode="first")))
        pg_avg_all.append(torch.from_numpy(aggregate_subject_reps(g_all, idx_s, mode="avg")))
        ps_avg_all.append(torch.from_numpy(aggregate_subject_reps(s_all, idx_s, mode="avg")))
        yg_all.append(gt_g_t)
        ys_all.append(gt_s_t)

    # Check if stat.pt exists on disk to inspect decoder normalization explicitly
    dit_stat = None
    stat_candidates = list(Path(args.dit_cache_dir).rglob("stat.pt")) if Path(args.dit_cache_dir).is_dir() else []
    if stat_candidates:
        dit_stat = torch.load(stat_candidates[0], map_location="cpu", weights_only=False)

    sec6_cal = audit_calibration_and_estimators(
        pred_g_first=torch.cat(pg_first_all, dim=0),
        pred_s_first=torch.cat(ps_first_all, dim=0),
        pred_g_avg=torch.cat(pg_avg_all, dim=0),
        pred_s_avg=torch.cat(ps_avg_all, dim=0),
        gt_g=torch.cat(yg_all, dim=0),
        gt_s=torch.cat(ys_all, dim=0),
        train_fit_gt_g=gt_l12_train_fit,
        train_fit_gt_s=gt_s12_train_fit,
        train_position_mean=pos_mean_256,
        train_fit_mean_g=st_tgt["train_fit_mean_dino_l12"].float(),
        scaler12_mean=st_tgt["scaler12_mean"].float(),
        scaler_s12_mean=st_tgt["scaler_s12_mean"].float(),
        locked_g_scale=locked_g_scale,
        locked_s_scale=locked_s_scale,
        locked_g_scale_uncapped=locked_g_unc,
        locked_s_scale_uncapped=locked_s_unc,
        dit_stat=dit_stat,
        rae_already_dit_normalized=True,  # Verified in Stage 7.1-7.6b (RecoveryRAE base outputs stat.pt-normalized)
    )
    impl = sec6_cal["implementation_audit"]
    _log(
        f"  [§6 cal audit] recomp_max_diff={impl['recomposition_max_abs_diff']:.2e} "
        f"g_scale={locked_g_scale:.4f} (unc={locked_g_unc:.4f}) s_scale={locked_s_scale:.4f} "
        f"S/G energy ratio: locked={impl['post_upsample_energy_locked_first']['spatial_to_global_energy_ratio']:.3f} "
        f"vs GT={impl['post_upsample_energy_gt_oracle']['spatial_to_global_energy_ratio']:.3f} | "
        f"spatial >GT P99 frac={sec6_cal['first_trial']['spatial']['variants']['locked']['frac_exceeding_train_gt_p99']:.4f}"
    )

    # Save full Phase A report
    report = {
        "schema": "stage7_7_phase_a_representation_audit_v1",
        "read_only_dev_only": True,
        "zero_neural_training": True,
        "zero_sealed_access": True,
        "wall_seconds": round(time.time() - t0, 2),
        "session_metadata_available": session_meta_available,
        "sec2_manifest_audit": manifest_audit,
        "sec3_repetition_reliability": sec3_results,
        "sec4_dino_target_alignment": {
            "gt_train_fit_pca_summary": pca_gt_summary,
            "pca_subspace_alignment": sec4_pca,
            "directional_alignment": sec4_dir,
            "representation_geometry": sec4_geom,
        },
        "sec5_spatial_independence_and_dct": {
            "global_residualization_independence": sec5_indep,
            "spatial_2d_dct_frequency": sec5_dct,
        },
        "sec6_calibration_audit": sec6_cal,
        "figures": {
            "pca_alignment_curves": str(out_dir / "fig_pca_alignment_curves.png"),
            "spatial_dct_heatmaps": str(out_dir / "fig_spatial_dct_heatmaps.png"),
        },
    }
    report_path = out_dir / "phase_a_representation_audit.json"
    write_json(report_path, report)
    _log(f"Phase A COMPLETE in {time.time() - t0:.1f}s -> {report_path}")


if __name__ == "__main__":
    main()
