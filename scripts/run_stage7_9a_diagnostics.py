#!/usr/bin/env python3
"""Stage 7.9A — Pre-Retraining Diagnostics (Zero Retraining, Zero Sealed Access).

Blocks:
  1. Fixed Stage 7.8 CV probe re-audit (`fold_centered` full-gallery + `infold` held-out-fold)
     across all 9 subjects (`P0..P6`, `K=256`, all 63 tokens) + all 4 explicit null controls
     (constant fold-mean, random Gaussian X, permuted stimulus labels, within-fold retrieval).
  2. `SpatialTokenHead` collapse, diversity, attention entropy, pre/post zero-mean RMS,
     and held-out 15-mode 4x4 DCT correlation audit across all 9 subjects.
  3. Multi-objective gradient magnitude & pairwise cosine conflict (`cos(grad L_i, grad L_j)`)
     at the frozen Stage 7.6b-repair C2 epoch-4 checkpoint across all 6 losses on
     LoRA, AttentivePool, SubjectAffine, and SpatialTokenHead submodules (zero optimizer step).
  4. 3-point CLIP ViT-H text-based semantic identification (gated on GT image -> text oracle)
     on the exact identical 128-stimulus `dev_select` cohort (`sub-01, sub-05, sub-09`):
       - Point 1: GT image -> CLIP ViT-H -> text (oracle ceiling)
       - Point 2a: EEG -> existing CLIP ViT-H head -> text (first & avg)
       - Point 2b: EEG -> DINO_L12 global -> train-fit ridge DINO->CLIP -> text (first & avg)
       - Point 3: EEG -> DINO -> frozen DiT+RAE recon -> CLIP ViT-H image encoder -> text
     plus paired identical-cohort DINO latent vs decoded-image DINO retrieval.
  5. Zero-retraining spatial scale (`s_frac`) sensitivity curve on the 128-stimulus `dev_select`
     cohort (`s_frac in {0.0, 0.15, 0.30, 0.50, 0.75, 1.00}`).
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse
import gc
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file as load_safetensors_pt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import run_stage7_05_feasibility as s705
import run_stage7_1_unified_base as s71
import run_stage7_3 as s73
from run_stage7_7_conditioning_audit import (
    _collect_sealed_id_sets,
    _encode_rgb_to_dino_l12_global,
    _gallery_retrieval_and_hubness,
    _json_safe,
)
from mindseye.generation.recovery_rae import RecoveryRAE
from mindseye.stage5_ubm import ClipLoss, TargetStandardScaler
from mindseye.stage6_1_dino import CanonicalDINOLoss
from mindseye.stage6_2_rae import DiskStreamingSubjectEEGStore, set_ubm_lora_trainable
from mindseye.stage6_protocol import verify_tensor_cache_sha256
from mindseye.stage7_05_dit import load_rae_base_dit_and_stats, verify_base_rae_dit_compatibility
from mindseye.stage7_1_unified_base import (
    STAGE7_1_SEEDS,
    STAGE7_1_TRAIN_SUBJECTS,
    STAGE7_1_TRANSFER_SUBJECTS,
    ConvNeXtEvaluator,
    build_multisubject_unique_stimulus_batches,
    compute_or_load_train_mean_rgb,
    digest,
    freeze_module,
    load_stage71_base_bank,
    partition_mapper_holdout_ids,
    reconstruct_canonical_stage71_splits,
    reconstruct_native_base_latent,
    score_decoded_images_stage71,
    write_json,
)
from mindseye.stage7_2_dual_teacher import build_or_load_stage72_clip_bank, clip_vith_aux_loss
from mindseye.stage7_4_direct_l12 import (
    attach_direct_l12_heads,
    extract_l06_spatial_4x4,
    make_direct_l12_target_bank_view,
)
from mindseye.stage7_targets import enforce_zero_spatial_mean
from mindseye.stage7_7_diagnostics import (
    STAGE7_7_PHASE_B_SUBJECTS,
    aggregate_subject_reps,
    build_subject_stimulus_index,
    dct2_spatial_4x4,
    holm_bonferroni_adjust,
    select_stratified_dev_select_subset,
)
from mindseye.stage7_8_spectral import fit_train_fit_dino_pca_basis
from mindseye.stage7_8_information import (
    NON_DC_MODES_15,
    STAGE7_8_MATCHED_CAPACITY_K,
    STAGE7_8_RIDGE_ALPHAS,
    assert_zero_sealed_access,
    benjamini_hochberg_fdr,
    cross_fit_visual_probe_from_grams,
    evaluate_visual_predictions,
    make_stimulus_disjoint_folds,
    paired_stimulus_bootstrap_ci,
    run_cv_probe_null_controls,
    set_eigh_device,
)
from mindseye.stage7_9_geometry import (
    CLIP_TEXT_TEMPLATES,
    THINGS_SUPERCATEGORY_PROMPTS,
    aggregate_gradient_conflict_batches,
    apply_dino_to_clip_probe,
    assign_supercategories_text_only,
    audit_spatial_token_head,
    clean_things_concept_name,
    compute_pairwise_gradient_conflicts,
    fit_dino_to_clip_linear_probe,
    score_clip_text_semantic_tasks,
)


def _log(msg: str) -> None:
    print(f"[Stage7.9A] {msg}", flush=True)


def _things_concept_from_path(path_str: str | Path) -> str:
    return re.sub(r"^\d+_", "", Path(path_str).parent.name)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 7.9A — Pre-Retraining Diagnostics (Zero Retraining)")
    p.add_argument("--s78-dir", type=Path, default=Path("/workspace/things-eeg2/stage7_8"))
    p.add_argument("--s77-dir", type=Path, default=Path("/workspace/things-eeg2/stage7_7"))
    p.add_argument("--repr-dir", type=Path, default=Path("/workspace/things-eeg2/stage7_6b_repair/dev_representations"))
    p.add_argument("--repair-run-dir", type=Path, default=Path("/workspace/things-eeg2/stage7_6b_repair/run"))
    p.add_argument("--repair-report", type=Path, default=Path("/workspace/things-eeg2/stage7_6b_repair/run/stage7_6b_repair_report.json"))
    p.add_argument("--s72-dir", type=Path, default=Path("/workspace/things-eeg2/stage7_2_dual_teacher"))
    p.add_argument("--s74d-dir", type=Path, default=Path("/workspace/things-eeg2/stage7_4d"))
    p.add_argument("--s70-dir", type=Path, default=s71.DEFAULT_S70_DIR)
    p.add_argument("--s67-dir", type=Path, default=s71.DEFAULT_S67_DIR)
    p.add_argument("--a0-artifact-dir", type=Path, default=s71.DEFAULT_A0_DIR)
    p.add_argument("--neuro-cache-dir", type=Path, default=s71.DEFAULT_NEURO_DIR)
    p.add_argument("--cache-tag", type=str, default=s71.DEFAULT_CACHE_TAG)
    p.add_argument("--sub01-s5-neuro-cache-json", type=Path, default=s71.DEFAULT_SUB01_S5_JSON)
    p.add_argument("--things-root", type=Path, default=s71.DEFAULT_THINGS_ROOT)
    p.add_argument("--dit-cache-dir", type=Path, default=s71.DEFAULT_DIT_CACHE_DIR)
    p.add_argument("--dit-subpath", type=str, default=s71.DEFAULT_DIT_SUBPATH)
    p.add_argument("--atm-train-pt", type=Path, default=Path("/workspace/things-eeg2/atm-train.pt"))
    p.add_argument("--out-dir", type=Path, default=Path("/workspace/things-eeg2/stage7_9a"))
    p.add_argument("--clip-text-model-id", type=str, default="laion/CLIP-ViT-H-14-laion2B-s32B-b79K")
    p.add_argument("--split-seed", type=int, default=20260501)
    p.add_argument("--train-seed", type=int, default=33)
    p.add_argument("--k-per-electrode", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--n-grad-batches", type=int, default=8)
    p.add_argument("--n-stimuli", type=int, default=128)
    p.add_argument("--seeds", type=int, nargs="+", default=list(STAGE7_1_SEEDS))
    p.add_argument("--strength", type=float, default=0.20)
    p.add_argument("--s-frac-grid", type=float, nargs="+", default=[0.0, 0.15, 0.30, 0.50, 0.75, 1.00])
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Block 1: Fixed CV Probe Re-Audit + 4 Null Controls (Reuses Stage 7.8 Shards)
# ---------------------------------------------------------------------------


def _run_block1_cv_fix_audit(
    *,
    args: argparse.Namespace,
    train_subjects: Sequence[str],
    sel_ids: Sequence[str],
    subj_index: Mapping[str, Any],
    st_76: Mapping[str, torch.Tensor],
    Y_g: np.ndarray,
    Y_s15: np.ndarray,
    mu_tr: np.ndarray,
    U_gt: np.ndarray,
    channel_names: Sequence[str],
) -> dict[str, Any]:
    t0 = time.time()
    n_stim = len(sel_ids)
    folds = make_stimulus_disjoint_folds(sel_ids, n_outer=5, n_inner=3, seed=20260785)
    repr_out = Path(args.s78_dir) / "representations"
    use_subjects = list(train_subjects[:2]) if args.smoke else list(train_subjects)
    n_tok_eval = 10 if args.smoke else len(channel_names)

    probe_ids = (
        "P0_eeg",
        "P1_frozen_mean",
        "P2_frozen_full",
        "P3_adapted_mean",
        "P4_adapted_full",
        "P5_attentive_pool",
        "P6_direct_dino_linear",
        "P6_direct_dino_raw",
    )

    per_subject: dict[str, Any] = {}
    null_controls_by_subj: dict[str, Any] = {}
    per_stim_fixed_2w: dict[str, dict[str, np.ndarray]] = {}
    per_stim_infold_2w: dict[str, dict[str, np.ndarray]] = {}
    per_stim_fixed_cos: dict[str, dict[str, np.ndarray]] = {}
    tok_inc_2w: dict[str, dict[str, np.ndarray]] = {}

    from concurrent.futures import ThreadPoolExecutor

    def _run_one_subject(subj_idx: int, subj: str) -> tuple[str, dict[str, Any], dict[str, Any] | None, dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
        ts = time.time()
        entry = subj_index[subj]
        global_rows = entry["row_indices"]
        by_stim = entry["by_stim"]
        first_local = np.asarray([r[0] for r in by_stim], dtype=np.int64)

        a0 = load_safetensors_pt(str(repr_out / f"a0_eeg_{subj}.safetensors"), device="cpu")["eeg_pre_ubm"].float().numpy()
        a1 = load_safetensors_pt(str(repr_out / f"a1_frozen_ubm_{subj}.safetensors"), device="cpu")["tokens"].float().numpy()
        a2 = load_safetensors_pt(str(repr_out / f"a2_adapted_ubm_{subj}.safetensors"), device="cpu")["tokens"].float().numpy()
        a4 = st_76["shared_pooled"][global_rows].float().numpy()
        a5 = st_76["pred_dino_l12"][global_rows].float().numpy()
        a6_raw = st_76["pred_dino_l12_spatial_4x4"][global_rows].float().numpy()
        a6 = a6_raw - a6_raw.mean(axis=1, keepdims=True)

        a1_mean = a1.mean(axis=1)
        a3 = a2.mean(axis=1)

        def _agg(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            xf = X[first_local].astype(np.float64, copy=False)
            xa = np.stack([X[r].mean(axis=0) for r in by_stim], axis=0).astype(np.float64, copy=False)
            return xf, xa

        def _grams_from_flat(X_flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            xf, xa = _agg(X_flat)
            return xa @ xa.T, xf @ xa.T

        p_gram = repr_out / f"grams_{subj}.safetensors"
        if p_gram.is_file():
            gs = load_safetensors_pt(str(p_gram), device="cpu")
            def _from_all(G_all: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                n_r = G_all.shape[0]
                G_all_avg = np.empty((n_r, n_stim), dtype=np.float64)
                for si, rl in enumerate(by_stim):
                    G_all_avg[:, si] = G_all[:, rl].mean(axis=1)
                G_avg_avg = np.empty((n_stim, n_stim), dtype=np.float64)
                for si, rl in enumerate(by_stim):
                    G_avg_avg[si, :] = G_all_avg[rl, :].mean(axis=0)
                G_avg_avg = 0.5 * (G_avg_avg + G_avg_avg.T)
                return G_avg_avg, G_all_avg[first_local, :]
            g_map = {
                "P0_eeg": _from_all(gs["G_a0"].double().numpy()),
                "P2_frozen_full": _from_all(gs["G_a1"].double().numpy()),
                "P4_adapted_full": _from_all(gs["G_a2"].double().numpy()),
            }
            del gs
        else:
            g_map = {
                "P0_eeg": _grams_from_flat(a0.reshape(len(a0), -1)),
                "P2_frozen_full": _grams_from_flat(a1.reshape(len(a1), -1)),
                "P4_adapted_full": _grams_from_flat(a2.reshape(len(a2), -1)),
            }
        g_map["P1_frozen_mean"] = _grams_from_flat(a1_mean)
        g_map["P3_adapted_mean"] = _grams_from_flat(a3)
        g_map["P5_attentive_pool"] = _grams_from_flat(a4)
        g_map["P6_direct_dino_linear"] = _grams_from_flat(a5)

        subj_null = None
        if subj_idx == 0 or not args.smoke:
            subj_null = run_cv_probe_null_controls(
                G_avg_avg=g_map["P4_adapted_full"][0],
                Y_global=Y_g,
                train_fit_mean=mu_tr,
                U_gt_pca=U_gt,
                folds_pack=folds,
                alphas=STAGE7_8_RIDGE_ALPHAS,
                gaussian_dim=768,
                seed=20260791 + subj_idx,
            )

        subj_probes: dict[str, Any] = {}
        subj_k256: dict[str, Any] = {}
        loc_cos: dict[str, np.ndarray] = {}
        loc_2w: dict[str, np.ndarray] = {}
        loc_inf: dict[str, np.ndarray] = {}
        loc_tok_inc: dict[str, np.ndarray] = {}

        for pid in ("P0_eeg", "P1_frozen_mean", "P2_frozen_full", "P3_adapted_mean", "P4_adapted_full", "P5_attentive_pool", "P6_direct_dino_linear"):
            gaa, gfa = g_map[pid]
            pr = cross_fit_visual_probe_from_grams(
                G_avg_avg=gaa, G_first_avg=gfa, Y_global=Y_g, Y_spatial_dct15=Y_s15,
                folds_pack=folds, alphas=STAGE7_8_RIDGE_ALPHAS,
            )
            ev_f = evaluate_visual_predictions(
                pr["oof_first_global"], Y_g, mu_tr, U_gt,
                pred_spatial_dct15=pr["oof_first_spatial_dct15"], gt_spatial_dct15=Y_s15,
                pred_centering_mean=pr["fold_intercepts_global"],
                pred_spatial_dct15_fold_centered=pr["oof_first_spatial_dct15_fold_centered"],
                folds_pack=folds,
            )
            ev_a = evaluate_visual_predictions(
                pr["oof_avg_global"], Y_g, mu_tr, U_gt,
                pred_spatial_dct15=pr["oof_avg_spatial_dct15"], gt_spatial_dct15=Y_s15,
                pred_centering_mean=pr["fold_intercepts_global"],
                pred_spatial_dct15_fold_centered=pr["oof_avg_spatial_dct15_fold_centered"],
                folds_pack=folds,
            )
            leg_f = evaluate_visual_predictions(pr["oof_first_global"], Y_g, mu_tr, U_gt)
            leg_a = evaluate_visual_predictions(pr["oof_avg_global"], Y_g, mu_tr, U_gt)
            ev_f["legacy_full_gallery_2way"] = float(leg_f["pairwise_2way"])
            ev_a["legacy_full_gallery_2way"] = float(leg_a["pairwise_2way"])

            loc_cos[f"{pid}_first"] = ev_f.pop("per_stim_cosine")
            loc_2w[f"{pid}_first"] = ev_f.pop("per_stim_2way")
            loc_inf[f"{pid}_first"] = ev_f.pop("per_stim_infold_2way")
            loc_cos[f"{pid}_avg"] = ev_a.pop("per_stim_cosine")
            loc_2w[f"{pid}_avg"] = ev_a.pop("per_stim_2way")
            loc_inf[f"{pid}_avg"] = ev_a.pop("per_stim_infold_2way")
            subj_probes[pid] = {"first": ev_f, "avg": ev_a}

        a5_f, a5_a = _agg(a5)
        a6_f, a6_a = _agg(a6)
        a6_f_d = dct2_spatial_4x4(a6_f)
        a6_a_d = dct2_spatial_4x4(a6_a)
        a6_f15 = np.stack([a6_f_d[:, u, v, :] for (u, v) in NON_DC_MODES_15], axis=1).reshape(n_stim, -1)
        a6_a15 = np.stack([a6_a_d[:, u, v, :] for (u, v) in NON_DC_MODES_15], axis=1).reshape(n_stim, -1)
        p6f = evaluate_visual_predictions(a5_f, Y_g, mu_tr, U_gt, pred_spatial_dct15=a6_f15, gt_spatial_dct15=Y_s15, folds_pack=folds)
        p6a = evaluate_visual_predictions(a5_a, Y_g, mu_tr, U_gt, pred_spatial_dct15=a6_a15, gt_spatial_dct15=Y_s15, folds_pack=folds)
        p6f["legacy_full_gallery_2way"] = float(p6f["pairwise_2way"])
        p6a["legacy_full_gallery_2way"] = float(p6a["pairwise_2way"])
        loc_cos["P6_direct_dino_raw_first"] = p6f.pop("per_stim_cosine")
        loc_2w["P6_direct_dino_raw_first"] = p6f.pop("per_stim_2way")
        loc_inf["P6_direct_dino_raw_first"] = p6f.pop("per_stim_infold_2way")
        loc_cos["P6_direct_dino_raw_avg"] = p6a.pop("per_stim_cosine")
        loc_2w["P6_direct_dino_raw_avg"] = p6a.pop("per_stim_2way")
        loc_inf["P6_direct_dino_raw_avg"] = p6a.pop("per_stim_infold_2way")
        subj_probes["P6_direct_dino_raw"] = {"first": p6f, "avg": p6a}

        for pid in ("P2_frozen_full", "P4_adapted_full", "P5_attentive_pool"):
            gaa, gfa = g_map[pid]
            pk = cross_fit_visual_probe_from_grams(
                G_avg_avg=gaa, G_first_avg=gfa, Y_global=Y_g, Y_spatial_dct15=None,
                folds_pack=folds, alphas=STAGE7_8_RIDGE_ALPHAS, matched_capacity_k=STAGE7_8_MATCHED_CAPACITY_K,
            )
            ekf = evaluate_visual_predictions(pk["oof_first_global"], Y_g, mu_tr, U_gt, pred_centering_mean=pk["fold_intercepts_global"], folds_pack=folds)
            eka = evaluate_visual_predictions(pk["oof_avg_global"], Y_g, mu_tr, U_gt, pred_centering_mean=pk["fold_intercepts_global"], folds_pack=folds)
            loc_cos[f"{pid}_k256_first"] = ekf.pop("per_stim_cosine")
            loc_2w[f"{pid}_k256_first"] = ekf.pop("per_stim_2way")
            loc_inf[f"{pid}_k256_first"] = ekf.pop("per_stim_infold_2way")
            loc_cos[f"{pid}_k256_avg"] = eka.pop("per_stim_cosine")
            loc_2w[f"{pid}_k256_avg"] = eka.pop("per_stim_2way")
            loc_inf[f"{pid}_k256_avg"] = eka.pop("per_stim_infold_2way")
            subj_k256[pid] = {"first": ekf, "avg": eka}

        tok_rows: list[dict[str, Any]] = []
        p3_avg_2w_arr = loc_2w["P3_adapted_mean_avg"]
        g_p3_aa, g_p3_fa = g_map["P3_adapted_mean"]
        for t_idx in range(n_tok_eval):
            xt = a2[:, t_idx, :]
            xt_f, xt_a = _agg(xt)
            gt_aa = xt_a @ xt_a.T
            gt_fa = xt_f @ xt_a.T
            pt = cross_fit_visual_probe_from_grams(
                G_avg_avg=gt_aa, G_first_avg=gt_fa, Y_global=Y_g, Y_spatial_dct15=None,
                folds_pack=folds, alphas=STAGE7_8_RIDGE_ALPHAS,
            )
            etf = evaluate_visual_predictions(
                pt["oof_first_global"], Y_g, mu_tr, U_gt,
                pred_centering_mean=pt["fold_intercepts_global"],
                folds_pack=folds,
            )
            eta = evaluate_visual_predictions(
                pt["oof_avg_global"], Y_g, mu_tr, U_gt,
                pred_centering_mean=pt["fold_intercepts_global"],
                folds_pack=folds,
            )
            for d_ev in (etf, eta):
                d_ev.pop("per_stim_cosine"); d_ev.pop("per_stim_2way"); d_ev.pop("per_stim_infold_2way", None)
            pt_inc = cross_fit_visual_probe_from_grams(
                G_avg_avg=g_p3_aa + gt_aa, G_first_avg=g_p3_fa + gt_fa,
                Y_global=Y_g, Y_spatial_dct15=None, folds_pack=folds, alphas=STAGE7_8_RIDGE_ALPHAS,
            )
            inca = evaluate_visual_predictions(
                pt_inc["oof_avg_global"], Y_g, mu_tr, U_gt,
                pred_centering_mean=pt_inc["fold_intercepts_global"], folds_pack=folds,
            )
            loc_tok_inc[f"tok_{t_idx:02d}"] = inca["per_stim_2way"] - p3_avg_2w_arr
            tok_rows.append({
                "token_idx": int(t_idx),
                "channel": str(channel_names[t_idx]),
                "first_2way_fixed": float(etf["pairwise_2way"]),
                "first_2way_infold": float(etf["infold_pairwise_2way"]),
                "first_cos_fixed": float(etf["centered_cosine"]),
                "avg_2way_fixed": float(eta["pairwise_2way"]),
                "avg_2way_infold": float(eta["infold_pairwise_2way"]),
                "avg_cos_fixed": float(eta["centered_cosine"]),
                "avg_dct5_r_fixed": float(eta.get("spatial_dct_mean_corr_s2_5modes", 0.0)),
                "inc_avg_2way_vs_p3": float(inca["pairwise_2way"] - subj_probes["P3_adapted_mean"]["avg"]["pairwise_2way"]),
            })

        _log(
            f"  [Block1 CV-Fix {subj}] P0_avg={subj_probes['P0_eeg']['avg']['pairwise_2way']*100:.2f}% "
            f"(infold {subj_probes['P0_eeg']['avg']['infold_pairwise_2way']*100:.2f}%, leg {subj_probes['P0_eeg']['avg']['legacy_full_gallery_2way']*100:.2f}%) | "
            f"P4_avg={subj_probes['P4_adapted_full']['avg']['pairwise_2way']*100:.2f}% | "
            f"P5_avg={subj_probes['P5_attentive_pool']['avg']['pairwise_2way']*100:.2f}% ({time.time()-ts:.1f}s)"
        )
        del a0, a1, a2, a4, a5, a6
        return subj, {"probes": subj_probes, "probes_k256": subj_k256, "tokens": tok_rows}, subj_null, loc_cos, loc_2w, loc_inf, loc_tok_inc

    n_workers = 1 if args.smoke else min(len(use_subjects), 9)
    _log(f"Running Block 1 across {len(use_subjects)} subjects with {n_workers} worker threads...")
    if n_workers > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            subj_outputs = list(ex.map(lambda p: _run_one_subject(p[0], p[1]), list(enumerate(use_subjects))))
    else:
        subj_outputs = [_run_one_subject(i, s) for i, s in enumerate(use_subjects)]

    for subj, s_pack, s_null, l_cos, l_2w, l_inf, l_tinc in subj_outputs:
        per_subject[subj] = s_pack
        if s_null is not None:
            null_controls_by_subj[subj] = s_null
        for k, v in l_cos.items():
            per_stim_fixed_cos.setdefault(k, {})[subj] = v
        for k, v in l_2w.items():
            per_stim_fixed_2w.setdefault(k, {})[subj] = v
        for k, v in l_inf.items():
            per_stim_infold_2w.setdefault(k, {})[subj] = v
        for k, v in l_tinc.items():
            tok_inc_2w.setdefault(k, {})[subj] = v
    gc.collect()

    # Macro summaries across subjects
    macro_probes: dict[str, Any] = {}
    for pid in probe_ids:
        macro_probes[pid] = {}
        for reg in ("first", "avg"):
            rows_r = [per_subject[s]["probes"][pid][reg] for s in use_subjects]
            macro_probes[pid][reg] = {
                "pairwise_2way_fixed": float(np.mean([r["pairwise_2way"] for r in rows_r])),
                "infold_pairwise_2way": float(np.mean([r["infold_pairwise_2way"] for r in rows_r])),
                "legacy_full_gallery_2way": float(np.mean([r["legacy_full_gallery_2way"] for r in rows_r])),
                "centered_cosine_fixed": float(np.mean([r["centered_cosine"] for r in rows_r])),
                "oos_r2": float(np.mean([r["oos_r2"] for r in rows_r])),
                "top1": float(np.mean([r["top1"] for r in rows_r])),
                "top10": float(np.mean([r["top10"] for r in rows_r])),
                "median_rank": float(np.mean([r["median_rank"] for r in rows_r])),
                "spatial_dct_mean_corr_s2_5modes": float(np.mean([r.get("spatial_dct_mean_corr_s2_5modes", 0.0) for r in rows_r])),
                "pca_band_corr_fixed": {
                    k: float(np.mean([r["pca_band_corr"][k] for r in rows_r]))
                    for k in rows_r[0]["pca_band_corr"]
                },
            }

    macro_k256: dict[str, Any] = {}
    for pid in ("P2_frozen_full", "P4_adapted_full", "P5_attentive_pool"):
        macro_k256[pid] = {
            reg: {
                "pairwise_2way_fixed": float(np.mean([per_subject[s]["probes_k256"][pid][reg]["pairwise_2way"] for s in use_subjects])),
                "infold_pairwise_2way": float(np.mean([per_subject[s]["probes_k256"][pid][reg]["infold_pairwise_2way"] for s in use_subjects])),
                "centered_cosine_fixed": float(np.mean([per_subject[s]["probes_k256"][pid][reg]["centered_cosine"] for s in use_subjects])),
            }
            for reg in ("first", "avg")
        }

    # Primary paired comparisons under FIXED evaluation
    pair_specs = [
        ("P2_vs_P0", "P2_frozen_full", "P0_eeg"),
        ("P4_vs_P2", "P4_adapted_full", "P2_frozen_full"),
        ("P4_vs_P5", "P4_adapted_full", "P5_attentive_pool"),
        ("P5_vs_P3", "P5_attentive_pool", "P3_adapted_mean"),
        ("P4_vs_P5_k256", "P4_adapted_full_k256", "P5_attentive_pool_k256"),
        ("P4_vs_P2_k256", "P4_adapted_full_k256", "P2_frozen_full_k256"),
    ]
    paired_fixed: dict[str, Any] = {}
    for name, c_key, b_key in pair_specs:
        paired_fixed[name] = {}
        for reg in ("first", "avg"):
            paired_fixed[name][reg] = {
                "cosine": paired_stimulus_bootstrap_ci(per_stim_fixed_cos[f"{c_key}_{reg}"], per_stim_fixed_cos[f"{b_key}_{reg}"]),
                "two_way_fixed": paired_stimulus_bootstrap_ci(per_stim_fixed_2w[f"{c_key}_{reg}"], per_stim_fixed_2w[f"{b_key}_{reg}"]),
                "two_way_infold": paired_stimulus_bootstrap_ci(per_stim_infold_2w[f"{c_key}_{reg}"], per_stim_infold_2w[f"{b_key}_{reg}"]),
            }

    # Macro 63-token ranking + BH-FDR / Holm on positive incremental gain over P3
    macro_tokens: list[dict[str, Any]] = []
    p_raw_inc: dict[str, float] = {}
    zeros_by_s = {s: np.zeros(n_stim, dtype=np.float64) for s in use_subjects}
    for t_idx in range(n_tok_eval):
        tk = f"tok_{t_idx:02d}"
        ci_inc = paired_stimulus_bootstrap_ci(tok_inc_2w[tk], zeros_by_s)
        p_raw_inc[tk] = float(ci_inc["p_two_sided_boot"]) if ci_inc["delta_macro"] > 0 else 1.0
        macro_tokens.append({
            "token_idx": int(t_idx),
            "channel": str(channel_names[t_idx]),
            "first_2way_fixed": float(np.mean([per_subject[s]["tokens"][t_idx]["first_2way_fixed"] for s in use_subjects])),
            "first_2way_infold": float(np.mean([per_subject[s]["tokens"][t_idx]["first_2way_infold"] for s in use_subjects])),
            "avg_2way_fixed": float(np.mean([per_subject[s]["tokens"][t_idx]["avg_2way_fixed"] for s in use_subjects])),
            "avg_2way_infold": float(np.mean([per_subject[s]["tokens"][t_idx]["avg_2way_infold"] for s in use_subjects])),
            "avg_cos_fixed": float(np.mean([per_subject[s]["tokens"][t_idx]["avg_cos_fixed"] for s in use_subjects])),
            "avg_dct5_r_fixed": float(np.mean([per_subject[s]["tokens"][t_idx]["avg_dct5_r_fixed"] for s in use_subjects])),
            "inc_avg_2way_vs_p3": float(ci_inc["delta_macro"]),
            "inc_ci95_low": float(ci_inc["ci95_low"]),
            "inc_ci95_high": float(ci_inc["ci95_high"]),
            "p_boot": float(p_raw_inc[tk]),
        })
    fdr_q = benjamini_hochberg_fdr(p_raw_inc)
    holm_p = holm_bonferroni_adjust(p_raw_inc)
    for row in macro_tokens:
        tk = f"tok_{row['token_idx']:02d}"
        row["fdr_q"] = float(fdr_q[tk])
        row["holm_p"] = float(holm_p[tk])
    macro_tokens_sorted = sorted(macro_tokens, key=lambda r: r["avg_2way_fixed"], reverse=True)

    # Null controls macro summary
    null_macro: dict[str, Any] = {}
    if null_controls_by_subj:
        ctrl_keys = list(next(iter(null_controls_by_subj.values())).keys())
        for ck in ctrl_keys:
            m_keys = list(next(iter(null_controls_by_subj.values()))[ck].keys())
            null_macro[ck] = {
                mk: float(np.mean([null_controls_by_subj[s][ck][mk] for s in null_controls_by_subj]))
                for mk in m_keys
            }

    _log(f"Block 1 (CV-Fix + 4 Null Controls) complete in {time.time()-t0:.1f}s")
    return {
        "subjects": use_subjects,
        "null_controls_macro": null_macro,
        "null_controls_per_subject": null_controls_by_subj,
        "macro_probes": macro_probes,
        "macro_k256": macro_k256,
        "paired_comparisons_fixed": paired_fixed,
        "macro_tokens_ranked": macro_tokens_sorted,
        "n_tokens_fdr_sig": int(sum(1 for r in macro_tokens if r["fdr_q"] < 0.05 and r["inc_avg_2way_vs_p3"] > 0)),
        "n_tokens_holm_sig": int(sum(1 for r in macro_tokens if r["holm_p"] < 0.05 and r["inc_avg_2way_vs_p3"] > 0)),
        "per_subject": per_subject,
    }


# ---------------------------------------------------------------------------
# Block 2: SpatialTokenHead Collapse, Diversity, RMS & 15-Mode DCT Audit
# ---------------------------------------------------------------------------


def _run_block2_spatial_audit(
    *,
    args: argparse.Namespace,
    stack_76: Any,
    train_subjects: Sequence[str],
    subj_index: Mapping[str, Any],
    st_76: Mapping[str, torch.Tensor],
    gt_s12_gal: np.ndarray,
    channel_names: Sequence[str],
) -> dict[str, Any]:
    t0 = time.time()
    repr_out = Path(args.s78_dir) / "representations"
    use_subjects = list(train_subjects[:2]) if args.smoke else list(train_subjects)

    per_subj_first: dict[str, Any] = {}
    per_subj_avg: dict[str, Any] = {}
    for subj in use_subjects:
        entry = subj_index[subj]
        global_rows = entry["row_indices"]
        by_stim = entry["by_stim"]
        first_local = np.asarray([r[0] for r in by_stim], dtype=np.int64)

        a2 = load_safetensors_pt(str(repr_out / f"a2_adapted_ubm_{subj}.safetensors"), device="cpu")["tokens"].float()
        tok_first = a2[first_local]
        tok_avg = torch.stack([a2[r].mean(dim=0) for r in by_stim], dim=0)

        # Uncentered native predictions BEFORE zero-mean subtraction!
        s_raw_all = st_76["pred_dino_l12_spatial_4x4"][global_rows].float().numpy()
        s_first = s_raw_all[first_local]
        s_avg = np.stack([s_raw_all[r].mean(axis=0) for r in by_stim], axis=0)

        per_subj_first[subj] = audit_spatial_token_head(
            spatial_head=stack_76.head.l12_spatial,
            tokens_samples=tok_first,
            pred_spatial_native=s_first,
            gt_spatial_native=gt_s12_gal,
            channel_names=channel_names,
        )
        per_subj_avg[subj] = audit_spatial_token_head(
            spatial_head=stack_76.head.l12_spatial,
            tokens_samples=tok_avg,
            pred_spatial_native=s_avg,
            gt_spatial_native=gt_s12_gal,
            channel_names=channel_names,
        )
        del a2, tok_first, tok_avg

    def _agg_spatial(by_s: Mapping[str, Any]) -> dict[str, Any]:
        s0 = next(iter(by_s.values()))
        # Query geometry is identical across subjects (shared weights)
        attn_keys = [
            "per_head_entropy_norm_01", "avg_head_entropy_norm_01",
            "attn_map_pairwise_cos_mean", "attn_map_pairwise_cos_min", "attn_map_pairwise_cos_max",
            "attn_map_pairwise_tv_mean", "posterior_visual_8ch_mass", "frontal_16ch_mass",
        ]
        amp_keys = list(s0["amplitude_and_rank"].keys())
        mode_keys = list(s0["dct_15_modes"].keys())
        grp_keys = list(s0["dct_freq_groups"].keys())
        return {
            "query_geometry": s0["query_geometry"],
            "attention_diversity": {k: float(np.mean([by_s[s]["attention_diversity"][k] for s in by_s])) for k in attn_keys},
            "top_10_attended_channels_sub01": s0["attention_diversity"]["top_10_attended_channels"],
            "amplitude_and_rank": {k: float(np.mean([by_s[s]["amplitude_and_rank"][k] for s in by_s])) for k in amp_keys},
            "dct_15_modes": {
                mk: {
                    fk: float(np.mean([by_s[s]["dct_15_modes"][mk][fk] for s in by_s]))
                    for fk in s0["dct_15_modes"][mk]
                }
                for mk in mode_keys
            },
            "dct_freq_groups": {
                gk: {
                    fk: float(np.mean([by_s[s]["dct_freq_groups"][gk][fk] for s in by_s]))
                    for fk in s0["dct_freq_groups"][gk]
                }
                for gk in grp_keys
            },
        }

    macro_first = _agg_spatial(per_subj_first)
    macro_avg = _agg_spatial(per_subj_avg)
    _log(
        f"Block 2 (Spatial Audit) complete ({time.time()-t0:.1f}s): "
        f"attn_ent={macro_first['attention_diversity']['avg_head_entropy_norm_01']:.3f}, "
        f"map_cos={macro_first['attention_diversity']['attn_map_pairwise_cos_mean']:.3f}, "
        f"zm_removed={macro_first['amplitude_and_rank']['frac_pred_energy_removed_by_zero_mean']*100:.1f}%, "
        f"scale_pre/post={macro_first['amplitude_and_rank']['scale_uncapped_pre_zm']:.2f}/{macro_first['amplitude_and_rank']['scale_uncapped_post_zm']:.2f}, "
        f"dct_low/mid/high r={macro_avg['dct_freq_groups']['low_uv1']['mean_pearson_r']:.3f}/"
        f"{macro_avg['dct_freq_groups']['mid_uv2']['mean_pearson_r']:.3f}/"
        f"{macro_avg['dct_freq_groups']['high_uv3plus']['mean_pearson_r']:.3f}"
    )
    return {
        "macro_first": macro_first,
        "macro_avg": macro_avg,
        "per_subject_first": per_subj_first,
        "per_subject_avg": per_subj_avg,
    }


# ---------------------------------------------------------------------------
# Block 3: Multi-Objective Gradient Conflict Audit (Zero Optimizer Steps!)
# ---------------------------------------------------------------------------


def _run_block3_gradient_conflict_audit(
    *,
    args: argparse.Namespace,
    stack_76: Any,
    train_subjects: Sequence[str],
    readout_train_ids: Sequence[str],
    bank_l12: Mapping[str, Any],
    clip_bank: Any,
    scaler12: TargetStandardScaler,
    scaler_s12: TargetStandardScaler,
    scaler6: TargetStandardScaler,
    scaler_s06: TargetStandardScaler,
    scaler_clip: TargetStandardScaler,
    device: torch.device,
) -> dict[str, Any]:
    t0 = time.time()
    n_batches = 2 if args.smoke else int(args.n_grad_batches)
    img_to_trials = {
        s: s71.filter_img_map(stack_76.rows[s].train_img_to_trials, readout_train_ids) for s in train_subjects
    }
    batches = build_multisubject_unique_stimulus_batches(
        train_subjects, img_to_trials, epoch=1, batch_size=int(args.batch_size), base_seed=int(args.train_seed)
    )[:n_batches]

    # Enable gradients cleanly for inspection ONLY (NO optimizer step!)
    set_ubm_lora_trainable(stack_76.ubm, True)
    for p in stack_76.affine.parameters():
        p.requires_grad_(True)
    for p in stack_76.head.parameters():
        p.requires_grad_(True)
    stack_76.head.eval()
    stack_76.ubm.backbone.eval()
    stack_76.affine.eval()

    clip_loss = ClipLoss(norm_kind="y", temperature=False, symmetric=False).to(device)
    reg_loss = CanonicalDINOLoss().to(device)
    clip_vith_loss = ClipLoss(norm_kind="y", temperature=False, symmetric=False).to(device)

    param_groups: dict[str, list[torch.nn.Parameter]] = {
        "lora": list(s71.lora_params(stack_76.ubm)),
        "pool": list(stack_76.head.pool.parameters()),
        "affine": list(stack_76.affine.parameters()),
        "l12_spatial_all": list(stack_76.head.l12_spatial.parameters()),
        "l12_spatial_queries": [stack_76.head.l12_spatial.queries],
        "l12_spatial_attn_in": [
            p for n, p in stack_76.head.l12_spatial.attn.named_parameters() if "in_proj" in n
        ],
        "l12_spatial_attn_out": [
            p for n, p in stack_76.head.l12_spatial.attn.named_parameters() if "out_proj" in n
        ],
        "l12_spatial_linear_out": list(stack_76.head.l12_spatial.out.parameters()),
    }

    batch_reports: list[dict[str, Any]] = []
    for bi, batch in enumerate(batches):
        x, pos, sidx = stack_76.fetch_train_batch(batch)
        b_rows = [bank_l12["id_to_idx"][i] for i in batch["image_ids"]]
        y12 = scaler12.transform(bank_l12["l06_global"][b_rows]).to(device)
        y_s12 = scaler_s12.transform(bank_l12["l12_spatial_4x4"][b_rows].float().flatten(1)).to(device)
        y_ag = scaler6.transform(bank_l12["l06_aux_global"][b_rows].float()).to(device)
        y_s06 = scaler_s06.transform(bank_l12["l06_spatial_4x4"][b_rows].float().flatten(1)).to(device)
        y_c = scaler_clip.transform(
            torch.as_tensor(clip_bank.select_ordered(batch["image_ids"]), dtype=torch.float32)
        ).to(device)

        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            tokens = stack_76.encode(x, pos, sidx)
            pooled = stack_76.head.pool(tokens).float()
        p_clip, p_reg, _, p_vith = stack_76.project(pooled)
        l_dino_ret = clip_loss(p_clip, y12)
        l_l12_global = reg_loss(p_reg, y12)
        l_l12_spatial = F.mse_loss(stack_76.head.l12_spatial(tokens).flatten(1).float(), y_s12)
        l_l06_global = F.mse_loss(stack_76.head.l06_global_proj(pooled).float(), y_ag)
        l_l06_spatial = F.mse_loss(stack_76.head.l06_spatial(tokens).flatten(1).float(), y_s06)
        l_clip_vith, _ = clip_vith_aux_loss(p_vith, y_c, clip_vith_loss, lambda_cosine=0.25)

        named_losses = {
            "dino_ret": (l_dino_ret, 1.00),
            "l12_global": (l_l12_global, 0.50),
            "l12_spatial": (l_l12_spatial, 0.50),
            "l06_global": (l_l06_global, 0.15),
            "l06_spatial": (l_l06_spatial, 0.15),
            "clip_vith": (l_clip_vith, 0.25),
        }
        rep_b = compute_pairwise_gradient_conflicts(named_losses, param_groups)
        batch_reports.append(rep_b)
        del tokens, pooled, l_dino_ret, l_l12_global, l_l12_spatial, l_l06_global, l_l06_spatial, l_clip_vith
        if device.type == "cuda":
            torch.cuda.empty_cache()

    agg = aggregate_gradient_conflict_batches(batch_reports)
    # Restore frozen eval state
    set_ubm_lora_trainable(stack_76.ubm, False)
    freeze_module(stack_76.affine)
    freeze_module(stack_76.head)
    _log(
        f"Block 3 (Gradient Conflict Audit, {n_batches} batches) complete ({time.time()-t0:.1f}s): "
        f"LoRA cos(l12_g, l12_s)={agg['lora']['pairwise_cosine_mean']['l12_global']['l12_spatial']:+.3f}, "
        f"cos(l12_g, clip)={agg['lora']['pairwise_cosine_mean']['l12_global']['clip_vith']:+.3f}, "
        f"cos(l12_g, l06_g)={agg['lora']['pairwise_cosine_mean']['l12_global']['l06_global']:+.3f}, "
        f"cos(ret, l12_g)={agg['lora']['pairwise_cosine_mean']['dino_ret']['l12_global']:+.3f}"
    )
    return agg


# ---------------------------------------------------------------------------
# Block 4 & 5: 3-Point CLIP ViT-H Text Audit + Identical-Cohort Decoder Check + s_frac Sweep
# ---------------------------------------------------------------------------


@torch.no_grad()
def _encode_clip_vith_texts(
    text_model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    outs: list[np.ndarray] = []
    for start in range(0, len(texts), int(batch_size)):
        chunk = list(texts[start : start + int(batch_size)])
        toks = tokenizer(chunk, padding=True, truncation=True, return_tensors="pt").to(device)
        out = text_model(**toks)
        emb = out.text_embeds.float().cpu().numpy()
        outs.append(emb)
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def _encode_clip_vith_images(
    vision_model: Any,
    image_processor: Any,
    rgb_01: torch.Tensor,
    device: torch.device,
    batch_size: int = 32,
) -> np.ndarray:
    arr_u8 = (rgb_01.detach().float().cpu().clamp(0.0, 1.0).permute(0, 2, 3, 1).numpy() * 255.0).round().astype(np.uint8)
    outs: list[np.ndarray] = []
    for start in range(0, len(arr_u8), int(batch_size)):
        imgs = [Image.fromarray(arr_u8[i]) for i in range(start, min(start + int(batch_size), len(arr_u8)))]
        px = image_processor(images=imgs, return_tensors="pt")["pixel_values"].to(device)
        emb = vision_model(pixel_values=px).image_embeds.float().cpu().numpy()
        outs.append(emb)
    return np.concatenate(outs, axis=0)


def _strip_per_stim(task_dict: Mapping[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in task_dict.items():
        if isinstance(v, dict):
            out[k] = {kk: vv for kk, vv in v.items() if not kk.startswith("per_stim_")}
        else:
            out[k] = v
    return out


def _run_block45_clip_text_and_sfrac(
    *,
    args: argparse.Namespace,
    stack_76: Any,
    scaler_clip: TargetStandardScaler,
    clip_bank: Any,
    bank: Mapping[str, Any],
    tr_ids: Sequence[str],
    sel_ids: Sequence[str],
    eval_ids: Sequence[str],
    eval_gal_idx: Sequence[int],
    image_paths: Mapping[str, str],
    mu_rgb: torch.Tensor,
    gt_rgb_eval: torch.Tensor,
    gt_cn_eval: torch.Tensor,
    gt_cn_gal: torch.Tensor,
    gt_l12_gal: torch.Tensor,
    mu_l12_tr: torch.Tensor,
    pos_mean: torch.Tensor,
    subj_index: Mapping[str, Any],
    st_76: Mapping[str, torch.Tensor],
    decoder: s71.BaseDecoder,
    rae_base: RecoveryRAE,
    cn_eval: ConvNeXtEvaluator,
    g_scale: float,
    s_scale_uncapped: float,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    from transformers import CLIPImageProcessor, CLIPTextModelWithProjection, CLIPTokenizer, CLIPVisionModelWithProjection

    t0 = time.time()
    n_eval = len(eval_ids)
    eval_subjects = list(STAGE7_7_PHASE_B_SUBJECTS[:1]) if args.smoke else list(STAGE7_7_PHASE_B_SUBJECTS)
    seeds = list(args.seeds[:1]) if args.smoke else list(args.seeds)

    _log(f"Loading CLIP ViT-H text encoder ({args.clip_text_model_id}) + h94/IP-Adapter vision encoder...")
    clip_cache_dir = Path("/tmp/hf_clip")
    clip_cache_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = CLIPTokenizer.from_pretrained(args.clip_text_model_id, cache_dir=str(clip_cache_dir))
    text_model = CLIPTextModelWithProjection.from_pretrained(args.clip_text_model_id, cache_dir=str(clip_cache_dir)).to(device).eval()
    vision_model = CLIPVisionModelWithProjection.from_pretrained(
        "h94/IP-Adapter", subfolder="models/image_encoder", cache_dir=str(clip_cache_dir)
    ).to(device).eval()
    img_proc = CLIPImageProcessor(
        size={"shortest_edge": 224},
        crop_size={"height": 224, "width": 224},
        do_resize=True,
        do_center_crop=True,
        do_rescale=True,
        do_normalize=True,
        image_mean=[0.48145466, 0.4578275, 0.40821073],
        image_std=[0.26862954, 0.26130258, 0.27577711],
    )

    # 1. Encode THINGS concepts & zero-leakage supercategories + animacy prompts
    raw_concepts = [_things_concept_from_path(image_paths[iid]) for iid in eval_ids]
    clean_concepts = [clean_things_concept_name(c) for c in raw_concepts]

    concept_text_embs = np.zeros((n_eval, 1024), dtype=np.float64)
    for tmpl in CLIP_TEXT_TEMPLATES:
        prompts = [tmpl.format(c) for c in clean_concepts]
        te = _encode_clip_vith_texts(text_model, tokenizer, prompts, device)
        te = te / np.maximum(np.linalg.norm(te, axis=1, keepdims=True), 1e-12)
        concept_text_embs += te
    concept_text_embs /= float(len(CLIP_TEXT_TEMPLATES))

    supercat_text_embs: dict[str, np.ndarray] = {}
    for cat, p_list in THINGS_SUPERCATEGORY_PROMPTS.items():
        em = _encode_clip_vith_texts(text_model, tokenizer, list(p_list), device)
        em = em / np.maximum(np.linalg.norm(em, axis=1, keepdims=True), 1e-12)
        supercat_text_embs[cat] = em.mean(axis=0)

    animacy_prompts = {
        "living": ["a living organism, animal, or plant", "a photo of a living thing in nature"],
        "inanimate": ["an inanimate man-made object or non-living item", "a photo of an inanimate object"],
        "animal": ["a photo of an animal or living creature", "wildlife or a pet animal"],
        "nonanimal": ["a photo of a non-animal object, food, plant, or vehicle", "an object that is not an animal"],
    }
    animacy_text_embs: dict[str, np.ndarray] = {}
    for ak, p_list in animacy_prompts.items():
        em = _encode_clip_vith_texts(text_model, tokenizer, p_list, device)
        em = em / np.maximum(np.linalg.norm(em, axis=1, keepdims=True), 1e-12)
        animacy_text_embs[ak] = em.mean(axis=0)

    cat_assign = assign_supercategories_text_only(concept_text_embs, supercat_text_embs, clean_concepts)
    supercats = cat_assign["categories"]

    # 2. Point 1 — Oracle verification (both cached CLIP bank & freshly encoded GT images)
    gt_clip_bank = np.asarray(clip_bank.select_ordered(eval_ids), dtype=np.float64)
    gt_clip_fresh = _encode_clip_vith_images(vision_model, img_proc, gt_rgb_eval, device).astype(np.float64)
    bank_vs_fresh_cos = float(
        np.mean(
            np.sum(gt_clip_bank * gt_clip_fresh, axis=1)
            / np.maximum(np.linalg.norm(gt_clip_bank, axis=1) * np.linalg.norm(gt_clip_fresh, axis=1), 1e-12)
        )
    )
    oracle_bank = score_clip_text_semantic_tasks(
        gt_clip_bank, concept_text_embs, clean_concepts, supercats, supercat_text_embs, animacy_text_embeds=animacy_text_embs
    )
    oracle_fresh = score_clip_text_semantic_tasks(
        gt_clip_fresh, concept_text_embs, clean_concepts, supercats, supercat_text_embs, animacy_text_embeds=animacy_text_embs
    )
    _log(
        f"  [Point 1 CLIP Oracle] bank_vs_fresh_cos={bank_vs_fresh_cos:.5f} | "
        f"concept_2w={oracle_bank['concept_all_pairs']['pairwise_2way']*100:.2f}% "
        f"(fresh {oracle_fresh['concept_all_pairs']['pairwise_2way']*100:.2f}%), "
        f"within_cat={oracle_bank['concept_within_category']['pairwise_2way']*100:.2f}%, "
        f"supercat={oracle_bank['supercategory_pairwise']['pairwise_2way']*100:.2f}%, "
        f"animacy_auc={oracle_bank['animacy_living_vs_inanimate']['pairwise_auc']*100:.2f}%"
    )

    # 3. Diagnostic linear probe DINO_L12 -> CLIP ViT-H fit STRICTLY on train_fit GT images
    tr_present = [iid for iid in tr_ids if iid in bank["id_to_idx"]]
    tr_dino_idx = [bank["id_to_idx"][iid] for iid in tr_present]
    dino_tr_gt = bank["l12_global"][tr_dino_idx].float().numpy()
    clip_tr_gt = np.asarray(clip_bank.select_ordered(tr_present), dtype=np.float64)
    dino_to_clip_probe = fit_dino_to_clip_linear_probe(dino_tr_gt, clip_tr_gt)
    # Check GT DINO -> CLIP probe ceiling on eval_ids
    gt_dino_eval = gt_l12_gal[list(eval_gal_idx)].float().numpy()
    gt_dino_mapped_clip = apply_dino_to_clip_probe(gt_dino_eval, dino_to_clip_probe)
    oracle_dino_mapped = score_clip_text_semantic_tasks(
        gt_dino_mapped_clip, concept_text_embs, clean_concepts, supercats, supercat_text_embs, animacy_text_embeds=animacy_text_embs
    )
    _log(
        f"  [DINO->CLIP train_fit probe] alpha={dino_to_clip_probe['best_alpha']:.1f} | "
        f"GT DINO->CLIP text concept_2w={oracle_dino_mapped['concept_all_pairs']['pairwise_2way']*100:.2f}%"
    )

    # 4. Points 2a, 2b, 3 + Paired Identical-Cohort DINO Latent vs Decoded-Image DINO
    point2a_first_by_s: dict[str, Any] = {}
    point2a_avg_by_s: dict[str, Any] = {}
    point2b_first_by_s: dict[str, Any] = {}
    point2b_avg_by_s: dict[str, Any] = {}
    point3_by_s: dict[str, Any] = {}
    paired_decoder_audit_by_s: dict[str, Any] = {}

    # Also store predicted latents for Block 5 s_frac sweep
    eval_g_by_s: dict[str, torch.Tensor] = {}
    eval_s_by_s: dict[str, torch.Tensor] = {}

    for subj in eval_subjects:
        idx_s = subj_index[subj]
        # Shared pooled -> existing CLIP ViT-H head (Point 2a)
        pooled_all = st_76["shared_pooled"][idx_s["row_indices"]].float()
        with torch.no_grad():
            pred_clip_std = stack_76.head.clip_vith_proj(pooled_all.to(device)).cpu()
            pred_clip_nat = scaler_clip.inverse_transform(pred_clip_std).float().numpy()
        clip_first = aggregate_subject_reps(pred_clip_nat, idx_s, mode="first")[list(eval_gal_idx)]
        clip_avg = aggregate_subject_reps(pred_clip_nat, idx_s, mode="avg")[list(eval_gal_idx)]

        point2a_first_by_s[subj] = _strip_per_stim(
            score_clip_text_semantic_tasks(
                clip_first, concept_text_embs, clean_concepts, supercats, supercat_text_embs, animacy_text_embeds=animacy_text_embs
            )
        )
        point2a_avg_by_s[subj] = _strip_per_stim(
            score_clip_text_semantic_tasks(
                clip_avg, concept_text_embs, clean_concepts, supercats, supercat_text_embs, animacy_text_embeds=animacy_text_embs
            )
        )

        # Predicted DINO_L12 global -> train-fit DINO->CLIP probe (Point 2b)
        dino_all = st_76["pred_dino_l12"][idx_s["row_indices"]].float().numpy()
        dino_first_eval = aggregate_subject_reps(dino_all, idx_s, mode="first")[list(eval_gal_idx)]
        dino_avg_eval = aggregate_subject_reps(dino_all, idx_s, mode="avg")[list(eval_gal_idx)]

        point2b_first_by_s[subj] = _strip_per_stim(
            score_clip_text_semantic_tasks(
                apply_dino_to_clip_probe(dino_first_eval, dino_to_clip_probe),
                concept_text_embs, clean_concepts, supercats, supercat_text_embs, animacy_text_embeds=animacy_text_embs,
            )
        )
        point2b_avg_by_s[subj] = _strip_per_stim(
            score_clip_text_semantic_tasks(
                apply_dino_to_clip_probe(dino_avg_eval, dino_to_clip_probe),
                concept_text_embs, clean_concepts, supercats, supercat_text_embs, animacy_text_embeds=animacy_text_embs,
            )
        )

        # Latent DINO retrieval on EXACT same 128-image cohort (both 128-way & full 1,144-way gallery!)
        latent_1144 = _gallery_retrieval_and_hubness(
            torch.from_numpy(dino_first_eval).float(), gt_l12_gal, list(eval_gal_idx), center_mean=mu_l12_tr
        )
        latent_128 = _gallery_retrieval_and_hubness(
            torch.from_numpy(dino_first_eval).float(), gt_l12_gal[list(eval_gal_idx)], list(range(n_eval)), center_mean=mu_l12_tr
        )

        # Spatial prediction for decoding
        s_all = st_76["pred_dino_l12_spatial_4x4"][idx_s["row_indices"]].float().numpy()
        s_first_eval = enforce_zero_spatial_mean(
            torch.from_numpy(aggregate_subject_reps(s_all, idx_s, mode="first")[list(eval_gal_idx)])
        )
        g_first_t = torch.from_numpy(dino_first_eval).float()
        eval_g_by_s[subj] = g_first_t
        eval_s_by_s[subj] = s_first_eval

        # Point 3: Decode through frozen DiT+RAE across seeds & encode with CLIP ViT-H + DINO + ConvNeXt
        z_nat = reconstruct_native_base_latent(
            g_first_t, s_first_eval, pos_mean, global_scale=float(g_scale), spatial_scale=float(s_scale_uncapped)
        )
        p3_seed_res: list[dict[str, Any]] = []
        dec_dino_1144_2w, dec_dino_128_2w, dec_dino_t1, dec_cn_2w, dec_pix, dec_ssim = [], [], [], [], [], []
        for sv in seeds:
            rgb = decoder.decode(z_nat, strength=float(args.strength), seed=int(sv))
            summ, _, _ = score_decoded_images_stage71(rgb, gt_rgb_eval, mu_rgb, gt_cn_eval, eval_ids, cn_eval)
            pred_dino_img = _encode_rgb_to_dino_l12_global(rae_base, rgb, pos_mean, device=device)
            d1144 = _gallery_retrieval_and_hubness(pred_dino_img, gt_l12_gal, list(eval_gal_idx), center_mean=mu_l12_tr)
            d128 = _gallery_retrieval_and_hubness(pred_dino_img, gt_l12_gal[list(eval_gal_idx)], list(range(n_eval)), center_mean=mu_l12_tr)
            dec_dino_1144_2w.append(float(d1144["gallery_2way_mean"]))
            dec_dino_128_2w.append(float(d128["gallery_2way_mean"]))
            dec_dino_t1.append(float(d1144["top1"]))
            dec_cn_2w.append(float(summ["convnext_2way"]))
            dec_pix.append(float(summ["pixel_residual_pearson_r"]))
            dec_ssim.append(float(summ["ssim"]))

            recon_clip = _encode_clip_vith_images(vision_model, img_proc, rgb, device)
            p3_seed_res.append(
                _strip_per_stim(
                    score_clip_text_semantic_tasks(
                        recon_clip, concept_text_embs, clean_concepts, supercats, supercat_text_embs, animacy_text_embeds=animacy_text_embs
                    )
                )
            )

        def _avg_text_res(lst: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
            return {
                "concept_all_pairs": {
                    k: float(np.mean([r["concept_all_pairs"][k] for r in lst]))
                    for k in ("pairwise_2way", "top1", "top5", "mean_true_text_cosine")
                },
                "concept_within_category": {
                    "pairwise_2way": float(np.mean([r["concept_within_category"]["pairwise_2way"] for r in lst])),
                    "n_pairs_total": int(lst[0]["concept_within_category"]["n_pairs_total"]),
                },
                "supercategory_pairwise": {
                    "pairwise_2way": float(np.mean([r["supercategory_pairwise"]["pairwise_2way"] for r in lst])),
                    "top1": float(np.mean([r["supercategory_pairwise"]["top1"] for r in lst])),
                },
                "animacy_living_vs_inanimate": {
                    "zero_shot_balanced_acc": float(np.mean([r["animacy_living_vs_inanimate"]["zero_shot_balanced_acc"] for r in lst])),
                    "pairwise_auc": float(np.mean([r["animacy_living_vs_inanimate"]["pairwise_auc"] for r in lst])),
                },
                "animal_vs_nonanimal": {
                    "zero_shot_balanced_acc": float(np.mean([r["animal_vs_nonanimal"]["zero_shot_balanced_acc"] for r in lst])),
                    "pairwise_auc": float(np.mean([r["animal_vs_nonanimal"]["pairwise_auc"] for r in lst])),
                },
            }

        point3_by_s[subj] = _avg_text_res(p3_seed_res)
        paired_decoder_audit_by_s[subj] = {
            "latent_dino_1144_2way": float(latent_1144["gallery_2way_mean"]),
            "latent_dino_128_2way": float(latent_128["gallery_2way_mean"]),
            "latent_dino_1144_top1": float(latent_1144["top1"]),
            "latent_dino_cos": float(latent_1144["target_cos_mean"]),
            "decoded_dino_1144_2way": float(np.mean(dec_dino_1144_2w)),
            "decoded_dino_128_2way": float(np.mean(dec_dino_128_2w)),
            "decoded_dino_1144_top1": float(np.mean(dec_dino_t1)),
            "decoded_convnext_128_2way": float(np.mean(dec_cn_2w)),
            "decoded_pixel_r": float(np.mean(dec_pix)),
            "decoded_ssim": float(np.mean(dec_ssim)),
            "decoder_loss_dino_1144_2way_pp": float((np.mean(dec_dino_1144_2w) - latent_1144["gallery_2way_mean"]) * 100.0),
            "decoder_loss_dino_128_2way_pp": float((np.mean(dec_dino_128_2w) - latent_128["gallery_2way_mean"]) * 100.0),
        }
        _log(
            f"  [Point2/3 {subj}] EEG-CLIP(1st/avg)={point2a_first_by_s[subj]['concept_all_pairs']['pairwise_2way']*100:.2f}%/"
            f"{point2a_avg_by_s[subj]['concept_all_pairs']['pairwise_2way']*100:.2f}% | "
            f"DINO->CLIP(1st)={point2b_first_by_s[subj]['concept_all_pairs']['pairwise_2way']*100:.2f}% | "
            f"Recon->CLIP={point3_by_s[subj]['concept_all_pairs']['pairwise_2way']*100:.2f}% | "
            f"Paired DINO 128w: latent={latent_128['gallery_2way_mean']*100:.2f}% -> recon={np.mean(dec_dino_128_2w)*100:.2f}%"
        )

    def _macro_text(by_s: Mapping[str, Any]) -> dict[str, Any]:
        vals = list(by_s.values())
        return {
            "concept_all_pairs": {
                k: float(np.mean([r["concept_all_pairs"][k] for r in vals]))
                for k in ("pairwise_2way", "top1", "top5", "mean_true_text_cosine")
            },
            "concept_within_category": {
                "pairwise_2way": float(np.mean([r["concept_within_category"]["pairwise_2way"] for r in vals])),
                "n_pairs_total": int(vals[0]["concept_within_category"]["n_pairs_total"]),
            },
            "supercategory_pairwise": {
                "pairwise_2way": float(np.mean([r["supercategory_pairwise"]["pairwise_2way"] for r in vals])),
                "top1": float(np.mean([r["supercategory_pairwise"]["top1"] for r in vals])),
            },
            "animacy_living_vs_inanimate": {
                "zero_shot_balanced_acc": float(np.mean([r["animacy_living_vs_inanimate"]["zero_shot_balanced_acc"] for r in vals])),
                "pairwise_auc": float(np.mean([r["animacy_living_vs_inanimate"]["pairwise_auc"] for r in vals])),
            },
            "animal_vs_nonanimal": {
                "zero_shot_balanced_acc": float(np.mean([r["animal_vs_nonanimal"]["zero_shot_balanced_acc"] for r in vals])),
                "pairwise_auc": float(np.mean([r["animal_vs_nonanimal"]["pairwise_auc"] for r in vals])),
            },
        }

    block4 = {
        "clip_text_model_id": args.clip_text_model_id,
        "n_stimuli": n_eval,
        "subjects": eval_subjects,
        "seeds": seeds,
        "bank_vs_fresh_gt_clip_cos": bank_vs_fresh_cos,
        "dino_to_clip_probe_alpha": float(dino_to_clip_probe["best_alpha"]),
        "supercategory_assignment": {
            "category_counts": cat_assign["category_counts"],
            "concept_map": cat_assign["concept_map"],
        },
        "point1_oracle_gt_clip_bank": _strip_per_stim(oracle_bank),
        "point1_oracle_gt_clip_fresh": _strip_per_stim(oracle_fresh),
        "point1_oracle_gt_dino_mapped_clip": _strip_per_stim(oracle_dino_mapped),
        "point2a_eeg_clip_head_first_macro": _macro_text(point2a_first_by_s),
        "point2a_eeg_clip_head_avg_macro": _macro_text(point2a_avg_by_s),
        "point2b_eeg_dino_mapped_clip_first_macro": _macro_text(point2b_first_by_s),
        "point2b_eeg_dino_mapped_clip_avg_macro": _macro_text(point2b_avg_by_s),
        "point3_recon_image_clip_macro": _macro_text(point3_by_s),
        "paired_identical_cohort_dino_macro": {
            k: float(np.mean([paired_decoder_audit_by_s[s][k] for s in eval_subjects]))
            for k in next(iter(paired_decoder_audit_by_s.values()))
        },
        "per_subject": {
            "point2a_first": point2a_first_by_s,
            "point2a_avg": point2a_avg_by_s,
            "point2b_first": point2b_first_by_s,
            "point2b_avg": point2b_avg_by_s,
            "point3_recon": point3_by_s,
            "paired_decoder_audit": paired_decoder_audit_by_s,
        },
    }

    # 5. Block 5: Zero-retraining spatial scale (`s_frac`) sensitivity curve (seed 0, 128 stimuli)
    s_grid = [0.0, 0.50, 1.00] if args.smoke else [float(v) for v in args.s_frac_grid]
    seed0 = int(seeds[0])
    sfrac_rows: list[dict[str, Any]] = []
    for sf in s_grid:
        s_val = float(sf) * float(s_scale_uncapped)
        cn_v, d_v, pix_v, ssim_v, txt_v = [], [], [], [], []
        for subj in eval_subjects:
            z_sf = reconstruct_native_base_latent(
                eval_g_by_s[subj], eval_s_by_s[subj], pos_mean, global_scale=float(g_scale), spatial_scale=s_val
            )
            rgb = decoder.decode(z_sf, strength=float(args.strength), seed=seed0)
            summ, _, _ = score_decoded_images_stage71(rgb, gt_rgb_eval, mu_rgb, gt_cn_eval, eval_ids, cn_eval)
            pd_img = _encode_rgb_to_dino_l12_global(rae_base, rgb, pos_mean, device=device)
            d1144 = _gallery_retrieval_and_hubness(pd_img, gt_l12_gal, list(eval_gal_idx), center_mean=mu_l12_tr)
            rc = _encode_clip_vith_images(vision_model, img_proc, rgb, device)
            tr = score_clip_text_semantic_tasks(rc, concept_text_embs, clean_concepts, supercats, supercat_text_embs)
            cn_v.append(float(summ["convnext_2way"]))
            d_v.append(float(d1144["gallery_2way_mean"]))
            pix_v.append(float(summ["pixel_residual_pearson_r"]))
            ssim_v.append(float(summ["ssim"]))
            txt_v.append(float(tr["concept_all_pairs"]["pairwise_2way"]))
        row = {
            "s_frac": float(sf),
            "s_scale_applied": float(s_val),
            "convnext_2way": float(np.mean(cn_v)),
            "dino_1144_2way": float(np.mean(d_v)),
            "pixel_r": float(np.mean(pix_v)),
            "ssim": float(np.mean(ssim_v)),
            "clip_text_concept_2way": float(np.mean(txt_v)),
        }
        sfrac_rows.append(row)
        _log(
            f"  [Block5 s_frac={sf:.2f} (s_scale={s_val:.2f})] c2w={row['convnext_2way']*100:.2f}% "
            f"d2w={row['dino_1144_2way']*100:.2f}% pix={row['pixel_r']:.4f} ssim={row['ssim']:.4f} "
            f"txt={row['clip_text_concept_2way']*100:.2f}%"
        )

    del text_model, vision_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    _log(f"Blocks 4 & 5 complete in {time.time()-t0:.1f}s")
    return block4, {"seed": seed0, "subjects": eval_subjects, "s_scale_uncapped": float(s_scale_uncapped), "curve": sfrac_rows}


# ---------------------------------------------------------------------------
# Publication Figures
# ---------------------------------------------------------------------------


def _plot_all_79a_figures(report: Mapping[str, Any], fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Fig 1: CV Fix & 4 Null Controls
    b1 = report["block1_cv_fix_audit"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=160)
    # Left: Null controls legacy vs fixed
    nc = b1["null_controls_macro"]
    c_names = ["Const Fold\nMean", "Gaussian X\nRidge", "Permuted\nLabels"]
    c_keys = ["constant_fold_mean", "random_gaussian_features", "permuted_stimulus_labels"]
    x = np.arange(len(c_keys))
    w = 0.26
    axes[0].bar(x - w, [nc[k]["legacy_full_gallery_2way"] * 100 for k in c_keys], width=w, label="Legacy full-gallery", color="#d62728")
    axes[0].bar(x, [nc[k]["fixed_fold_centered_full_gallery_2way"] * 100 for k in c_keys], width=w, label="Fixed fold-centered", color="#1f77b4")
    axes[0].bar(x + w, [nc[k]["fixed_infold_2way"] * 100 for k in c_keys], width=w, label="Fixed within-fold", color="#2ca02c")
    axes[0].axhline(50.0, color="black", linestyle="--", linewidth=1.0)
    axes[0].set_xticks(x); axes[0].set_xticklabels(c_names)
    axes[0].set_ylabel("Pairwise 2-Way (%)"); axes[0].set_ylim(25, 60)
    axes[0].set_title("CV Null Controls: Legacy Bug vs Fixed (50% Floor)")
    axes[0].legend(fontsize=8)
    # Right: P0..P6 legacy vs fixed (avg)
    pids = ["P0_eeg", "P1_frozen_mean", "P2_frozen_full", "P3_adapted_mean", "P4_adapted_full", "P5_attentive_pool", "P6_direct_dino_raw"]
    plbl = ["P0\nEEG", "P1\nFrzM", "P2\nFrzF", "P3\nAdpM", "P4\nAdpF", "P5\nAttnP", "P6\nRaw"]
    xp = np.arange(len(pids))
    mp = b1["macro_probes"]
    axes[1].bar(xp - w, [mp[p]["avg"]["legacy_full_gallery_2way"] * 100 for p in pids], width=w, label="Legacy full-gallery", color="#d62728", alpha=0.8)
    axes[1].bar(xp, [mp[p]["avg"]["pairwise_2way_fixed"] * 100 for p in pids], width=w, label="Fixed fold-centered", color="#1f77b4")
    axes[1].bar(xp + w, [mp[p]["avg"]["infold_pairwise_2way"] * 100 for p in pids], width=w, label="Fixed within-fold", color="#2ca02c")
    axes[1].axhline(50.0, color="black", linestyle="--", linewidth=1.0)
    axes[1].set_xticks(xp); axes[1].set_xticklabels(plbl)
    axes[1].set_ylabel("Averaged EEG 2-Way (%)"); axes[1].set_ylim(35, 92)
    axes[1].set_title("P0–P6 Re-Scored Without Fold-Intercept Leakage")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_79a_cv_fix_and_nulls.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 2: Spatial DCT 15-Mode Held-Out Correlation & Energy
    b2 = report["block2_spatial_audit"]["macro_avg"]
    modes = [f"({u},{v})" for (u, v) in NON_DC_MODES_15]
    rs_avg = [b2["dct_15_modes"][m]["pearson_r"] for m in modes]
    rs_first = [report["block2_spatial_audit"]["macro_first"]["dct_15_modes"][m]["pearson_r"] for m in modes]
    ge = [b2["dct_15_modes"][m]["gt_energy_frac"] * 100 for m in modes]
    pe = [b2["dct_15_modes"][m]["pred_energy_frac"] * 100 for m in modes]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), dpi=160)
    xm = np.arange(len(modes))
    axes[0].bar(xm - 0.18, rs_first, width=0.36, label="First-trial", color="#1f77b4")
    axes[0].bar(xm + 0.18, rs_avg, width=0.36, label="Averaged EEG", color="#ff7f0e")
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].axvline(4.5, color="red", linestyle="--", linewidth=1.0, label="S2 5-mode boundary")
    axes[0].set_xticks(xm); axes[0].set_xticklabels(modes, rotation=45, fontsize=8)
    axes[0].set_ylabel("Held-Out Pearson r"); axes[0].set_title("15-Mode 4×4 DCT Held-Out Predictability")
    axes[0].legend(fontsize=8)

    axes[1].bar(xm - 0.18, ge, width=0.36, label="GT DINO Energy (%)", color="#2ca02c")
    axes[1].bar(xm + 0.18, pe, width=0.36, label="Pred Spatial Energy (%)", color="#9467bd")
    axes[1].axvline(4.5, color="red", linestyle="--", linewidth=1.0)
    axes[1].set_xticks(xm); axes[1].set_xticklabels(modes, rotation=45, fontsize=8)
    axes[1].set_ylabel("Spatial Energy Share (%)"); axes[1].set_title("GT vs Predicted 15-Mode DCT Energy Distribution")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_79a_spatial_collapse_and_dct15.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 3: Gradient Conflict Heatmap (LoRA + AttentivePool)
    b3 = report["block3_gradient_conflicts"]
    lnames = ["dino_ret", "l12_global", "l12_spatial", "l06_global", "l06_spatial", "clip_vith"]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), dpi=160)
    for ax, gkey, title in [
        (axes[0], "lora", "Shared UBM LoRA Gradient Cosine"),
        (axes[1], "pool", "Shared AttentivePool Gradient Cosine"),
    ]:
        mat = np.array([[b3[gkey]["pairwise_cosine_mean"][a][b] for b in lnames] for a in lnames])
        im = ax.imshow(mat, vmin=-1.0, vmax=1.0, cmap="RdBu_r")
        ax.set_xticks(range(len(lnames))); ax.set_xticklabels(lnames, rotation=35, ha="right", fontsize=8)
        ax.set_yticks(range(len(lnames))); ax.set_yticklabels(lnames, fontsize=8)
        ax.set_title(title)
        for i in range(len(lnames)):
            for j in range(len(lnames)):
                ax.text(j, i, f"{mat[i,j]:+.2f}", ha="center", va="center", fontsize=7.5, color="black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_79a_gradient_conflicts.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 4: 3-Point CLIP Text Semantic Preservation & s_frac Sensitivity Curve
    b4 = report["block4_clip_text_audit"]
    b5 = report["block5_sfrac_sweep"]["curve"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=160)
    pts = [
        ("GT Image\nOracle", b4["point1_oracle_gt_clip_bank"]),
        ("EEG->CLIP\n(1st)", b4["point2a_eeg_clip_head_first_macro"]),
        ("EEG->CLIP\n(Avg)", b4["point2a_eeg_clip_head_avg_macro"]),
        ("EEG->DINO\n->CLIP (1st)", b4["point2b_eeg_dino_mapped_clip_first_macro"]),
        ("Recon Img\n->CLIP", b4["point3_recon_image_clip_macro"]),
    ]
    xp = np.arange(len(pts))
    w = 0.25
    axes[0].bar(xp - w, [p[1]["concept_all_pairs"]["pairwise_2way"] * 100 for p in pts], width=w, label="All-pairs concept", color="#1f77b4")
    axes[0].bar(xp, [p[1]["concept_within_category"]["pairwise_2way"] * 100 for p in pts], width=w, label="Within-category", color="#ff7f0e")
    axes[0].bar(xp + w, [p[1]["supercategory_pairwise"]["pairwise_2way"] * 100 for p in pts], width=w, label="Supercategory", color="#2ca02c")
    axes[0].axhline(50.0, color="black", linestyle="--", linewidth=1.0)
    axes[0].set_xticks(xp); axes[0].set_xticklabels([p[0] for p in pts], fontsize=8)
    axes[0].set_ylabel("CLIP Text 2-Way (%)"); axes[0].set_ylim(45, 102)
    axes[0].set_title("3-Point CLIP ViT-H Text Semantic Preservation (128 dev_select)")
    axes[0].legend(fontsize=8)

    sfs = [r["s_frac"] for r in b5]
    axes[1].plot(sfs, [r["convnext_2way"] * 100 for r in b5], marker="o", label="ConvNeXt 2-way (%)")
    axes[1].plot(sfs, [r["dino_1144_2way"] * 100 for r in b5], marker="s", label="DINO 2-way (%)")
    axes[1].plot(sfs, [r["clip_text_concept_2way"] * 100 for r in b5], marker="^", label="Recon CLIP-Text 2-way (%)")
    ax2 = axes[1].twinx()
    ax2.plot(sfs, [r["pixel_r"] for r in b5], marker="d", linestyle="--", color="#9467bd", label="Pixel r (right)")
    axes[1].set_xlabel("s_frac (fraction of 15.25× uncapped spatial RMS scale)")
    axes[1].set_ylabel("2-Way Accuracy (%)"); ax2.set_ylabel("Pixel Residual Pearson r")
    axes[1].set_title("Zero-Retraining Spatial Amplitude (s_frac) Sensitivity")
    axes[1].legend(loc="lower left", fontsize=8); ax2.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_79a_clip_text_3point_and_sfrac.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        set_eigh_device("cuda")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"

    _log(f"Starting Stage 7.9A diagnostics on device={device} (smoke={args.smoke})")
    train_subjects = list(STAGE7_1_TRAIN_SUBJECTS)
    all_subjects = list(STAGE7_1_TRAIN_SUBJECTS) + list(STAGE7_1_TRANSFER_SUBJECTS)

    # Canonical splits + strict ZERO sealed-access guard
    s705_args = argparse.Namespace(
        s70_dir=args.s70_dir, neuro_cache_dir=args.neuro_cache_dir, cache_tag=args.cache_tag,
        sub01_s5_neuro_cache_json=args.sub01_s5_neuro_cache_json, things_root=args.things_root,
        split_seed=args.split_seed, k_per_electrode=args.k_per_electrode,
    )
    _, image_paths, _, _ = s705._load_subject_splits_and_ubm_designs(s705_args, train_subjects, device)
    canon = reconstruct_canonical_stage71_splits(args.sub01_s5_neuro_cache_json, split_seed=int(args.split_seed))
    tr_ids = list(canon["train_fit_ids"])
    sel_ids_canon = list(canon["dev_select_ids"])
    cal_ids = list(canon["dev_calib_ids"])
    ev_ids = list(canon["dev_eval_ids"])
    vh_ids = list(canon["val_holdout_ids"])
    holdout_pack = partition_mapper_holdout_ids(tr_ids, holdout_fraction=0.20, seed=int(args.train_seed))
    readout_train_ids = list(holdout_pack["readout_train_ids"])

    workspace_root = Path(args.s78_dir).parent
    sealed_sets = _collect_sealed_id_sets(workspace_root)
    assert_zero_sealed_access(sel_ids_canon, sealed_sets)
    assert_zero_sealed_access(tr_ids, sealed_sets)

    # Load Base bank, Stage 7.6b-repair cached dev_select predictions & Stage 7.8 token manifest
    bank = load_stage71_base_bank(
        Path(args.s72_dir) / "base_bank" / "base_bank_manifest.json",
        load_l02=False, load_l06=True, load_l12=True, load_native_cohort=False,
    )
    ta_manifest = json.loads((Path(args.s78_dir) / "token_audit_and_extract_manifest.json").read_text())
    channel_names = list(ta_manifest["consistent_token_identity_across_subjects"]["channel_names"])

    manifest = json.loads((Path(args.repr_dir) / "manifest.json").read_text(encoding="utf-8"))
    sel_ids = [str(i) for i in manifest["sel_image_ids"]]
    subj_index = build_subject_stimulus_index(manifest["all_rep_row_alignment"], train_subjects, sel_ids)
    st_76 = load_safetensors_pt(str(Path(args.repr_dir) / "stage76b_repair_dev_predictions.safetensors"), device="cpu")
    st_tgt = load_safetensors_pt(str(Path(args.repr_dir) / "dev_targets_and_stats.safetensors"), device="cpu")
    gt_l12_gal = st_tgt["gt_dino_l12_global"].float()
    gt_s12_gal = enforce_zero_spatial_mean(st_tgt["gt_dino_l12_spatial_4x4"].float())
    mu_l12_tr = st_tgt["train_fit_mean_dino_l12"].float()
    pos_mean = bank["l12_train_position_mean"].float()

    tr_idx = [bank["id_to_idx"][i] for i in tr_ids if i in bank["id_to_idx"]]
    pca_fit = fit_train_fit_dino_pca_basis(bank["l12_global"][tr_idx].float())
    U_gt = pca_fit["U"].float().numpy().astype(np.float64)

    Y_g = gt_l12_gal.float().numpy().astype(np.float64)
    gt_s12_np = gt_s12_gal.float().numpy().astype(np.float64)
    gt_s_dct = dct2_spatial_4x4(gt_s12_np)
    Y_s15 = np.stack([gt_s_dct[:, u, v, :] for (u, v) in NON_DC_MODES_15], axis=1).reshape(len(sel_ids), -1)

    # Block 1: CV Bug Fix + 4 Null Controls (cached inside out_dir for fast resume)
    b1_cache = out_dir / "block1_cv_fix.json"
    if b1_cache.is_file():
        _log(f"Resuming cached Block 1 from {b1_cache}")
        block1 = json.loads(b1_cache.read_text(encoding="utf-8"))
    else:
        block1 = _run_block1_cv_fix_audit(
            args=args, train_subjects=train_subjects, sel_ids=sel_ids, subj_index=subj_index,
            st_76=st_76, Y_g=Y_g, Y_s15=Y_s15, mu_tr=mu_l12_tr.numpy().astype(np.float64),
            U_gt=U_gt, channel_names=channel_names,
        )
        write_json(b1_cache, _json_safe(block1))

    # Load frozen Stage 7.6b-repair stack + DiskStreamingSubjectEEGStore + rows
    cache_paths: dict[str, Path] = {}
    metas: dict[str, dict[str, Any]] = {}
    for subj in train_subjects:
        mp = args.neuro_cache_dir / f"{subj}{args.cache_tag}.json"
        sp_path = args.neuro_cache_dir / f"{subj}{args.cache_tag}.safetensors"
        meta = json.loads(mp.read_text(encoding="utf-8"))
        if sp_path.is_file():
            verify_tensor_cache_sha256(sp_path, meta.get("tensor_sha256"), label=f"neuro cache ({subj})")
        cache_paths[subj] = sp_path
        metas[subj] = meta

    store = DiskStreamingSubjectEEGStore(cache_paths)
    rows: dict[str, s71.SubjectRows] = {}
    tr_set, sel_set, cal_set, ev_set, vh_set = set(tr_ids), set(sel_ids), set(cal_ids), set(ev_ids), set(vh_ids)
    for subj in train_subjects:
        r = s71.build_subject_rows(
            metas[subj], subj,
            tr_set=tr_set, sel_set=sel_set, cal_set=cal_set, eval_set=ev_set, vh_set=vh_set,
            is_train=True,
        )
        r.positions = store.read_positions(subj)
        rows[subj] = r

    stack_76 = s73._build_fresh_stack_from_s67(args=args, store=store, rows=rows, train_subjects=train_subjects, device=device)
    attach_direct_l12_heads(stack_76.head)
    stack_76.head.to(device)
    s71.load_stage_checkpoint(Path(args.repair_run_dir) / "selected_76b.pt", stack_76)

    # Block 2: SpatialTokenHead collapse, attention entropy, pre/post zero-mean RMS & 15-DCT audit
    block2 = _run_block2_spatial_audit(
        args=args, stack_76=stack_76, train_subjects=train_subjects, subj_index=subj_index,
        st_76=st_76, gt_s12_gal=gt_s12_np, channel_names=channel_names,
    )

    # Build scalers & banks for Block 3 (gradient conflict) & Block 4 (CLIP text)
    rae_base = RecoveryRAE("base", device=str(device)).load()
    l06_cache = Path(args.s74d_dir) / "bank" / "l06_spatial_4x4.safetensors"
    if not l06_cache.is_file():
        l06_cache = Path(args.repair_run_dir) / "bank" / "l06_spatial_4x4.safetensors"
    l06_s_pack = extract_l06_spatial_4x4(
        rae_base=rae_base, image_paths=image_paths, image_ids=bank["image_ids"],
        train_fit_ids=tr_ids, cache_path=l06_cache, device=device,
    )
    bank_l12 = make_direct_l12_target_bank_view(bank)
    bank_l12["l06_spatial_4x4"] = l06_s_pack

    rt_idx = [bank["id_to_idx"][i] for i in readout_train_ids if i in bank["id_to_idx"]]
    scaler12 = TargetStandardScaler.fit(bank["l12_global"][rt_idx])
    scaler6 = TargetStandardScaler.fit(bank["l06_global"][rt_idx])
    scaler_s12 = TargetStandardScaler.fit(bank["l12_spatial_4x4"][rt_idx].reshape(len(rt_idx), -1))
    scaler_s06 = TargetStandardScaler.fit(bank_l12["l06_spatial_4x4"][rt_idx].reshape(len(rt_idx), -1))

    clip_bank = build_or_load_stage72_clip_bank(
        required_image_ids=list(bank["image_ids"]), atm_train_pt=args.atm_train_pt,
        cache_dir=Path(args.s72_dir) / "stage7_2_clip_bank", image_paths=image_paths, device=device,
    )
    scaler_clip = TargetStandardScaler.fit(
        torch.as_tensor(clip_bank.select_ordered(readout_train_ids), dtype=torch.float32)
    )

    # Block 3: Gradient Conflict Audit
    block3 = _run_block3_gradient_conflict_audit(
        args=args, stack_76=stack_76, train_subjects=train_subjects, readout_train_ids=readout_train_ids,
        bank_l12=bank_l12, clip_bank=clip_bank, scaler12=scaler12, scaler_s12=scaler_s12,
        scaler6=scaler6, scaler_s06=scaler_s06, scaler_clip=scaler_clip, device=device,
    )

    # Exact Stage 7.7/7.8 stratified 128-stimulus cohort
    n_stim = 16 if args.smoke else int(args.n_stimuli)
    pred_g_by_s = {
        s: aggregate_subject_reps(st_76["pred_dino_l12"][subj_index[s]["row_indices"]].float().numpy(), subj_index[s], mode="first")
        for s in STAGE7_7_PHASE_B_SUBJECTS
    }
    strat = select_stratified_dev_select_subset(
        pred_g_by_s, gt_l12_gal.numpy(), mu_l12_tr.numpy(), sel_ids, n_total=n_stim, n_grid=min(24, n_stim), seed=20260707
    )
    eval_ids = strat["selected_ids"]
    eval_gal_idx = strat["selected_gallery_indices"]
    assert_zero_sealed_access(eval_ids, sealed_sets)

    # Load frozen decoder + ConvNeXt + Stage 7.6b-repair calibration
    rep_76_path = Path(args.repair_report)
    if not rep_76_path.is_file():
        rep_76_path = ROOT / "docs" / "assets" / "stage7_6b_repair" / "stage7_6b_repair_report.json"
    rep_76 = json.loads(rep_76_path.read_text())
    g_scale = float(rep_76["calibration_holdout"]["g_scale"])
    s_scale_unc = float(rep_76["calibration_holdout"]["s_scale_uncapped"])

    dit, stat, _ = load_rae_base_dit_and_stats(args.dit_cache_dir, device=device, dit_subpath=args.dit_subpath)
    freeze_module(dit)
    if getattr(rae_base, "model", None) is not None:
        freeze_module(rae_base.model)
    dit.eval()
    compat = verify_base_rae_dit_compatibility(rae_base, stat, s71.load_gt_rgb_256(image_paths, eval_ids[:8]), device=device)
    decoder = s71.BaseDecoder(rae_base, dit, stat, bool(compat["rae_already_dit_normalized"]), device)
    cn_eval = ConvNeXtEvaluator(device=device)

    mu_rgb, _ = compute_or_load_train_mean_rgb(
        tr_ids, image_paths, Path(args.s72_dir) / "calibration",
        split_digest=digest({"train": tr_ids, "select": sel_ids_canon, "calib": cal_ids}),
    )
    gt_rgb_eval = s71.load_gt_rgb_256(image_paths, eval_ids)
    cn_gal_cache = Path(args.s77_dir) / "dev_select_gt_convnext_1144.pt"
    if cn_gal_cache.is_file():
        gt_cn_gal = torch.load(cn_gal_cache, map_location="cpu", weights_only=False)
    else:
        gt_cn_gal = cn_eval.encode_rgb_tensors(s71.load_gt_rgb_256(image_paths, sel_ids))
    gt_cn_eval = gt_cn_gal[list(eval_gal_idx)]

    block4, block5 = _run_block45_clip_text_and_sfrac(
        args=args, stack_76=stack_76, scaler_clip=scaler_clip, clip_bank=clip_bank, bank=bank,
        tr_ids=tr_ids, sel_ids=sel_ids, eval_ids=eval_ids, eval_gal_idx=eval_gal_idx,
        image_paths=image_paths, mu_rgb=mu_rgb, gt_rgb_eval=gt_rgb_eval, gt_cn_eval=gt_cn_eval,
        gt_cn_gal=gt_cn_gal, gt_l12_gal=gt_l12_gal, mu_l12_tr=mu_l12_tr, pos_mean=pos_mean,
        subj_index=subj_index, st_76=st_76, decoder=decoder, rae_base=rae_base, cn_eval=cn_eval,
        g_scale=g_scale, s_scale_uncapped=s_scale_unc, device=device,
    )

    report = {
        "schema": "stage7_9a_diagnostics_v1",
        "smoke": bool(args.smoke),
        "zero_sealed_access": True,
        "parent_checkpoint": str(Path(args.repair_run_dir) / "selected_76b.pt"),
        "calibration_reference": {"g_scale": g_scale, "s_scale_uncapped": s_scale_unc},
        "eval_cohort_128_digest": strat["selected_ids_digest"],
        "block1_cv_fix_audit": block1,
        "block2_spatial_audit": block2,
        "block3_gradient_conflicts": block3,
        "block4_clip_text_audit": block4,
        "block5_sfrac_sweep": block5,
        "wall_seconds": float(time.time() - t_start),
    }
    write_json(out_dir / "stage7_9a_diagnostics.json", _json_safe(report))
    _plot_all_79a_figures(report, fig_dir)
    _log(f"Stage 7.9A COMPLETE in {report['wall_seconds']:.1f}s -> {out_dir / 'stage7_9a_diagnostics.json'}")


if __name__ == "__main__":
    main()
