#!/usr/bin/env python3
"""Stage 7.8 Phase B & C — Spectral Filtering, Spatial DCT Compression & Frozen Generative Audit.

Strictly read-only diagnostic runner (zero neural network training, zero architectural changes,
zero sealed cohort access).

Executes:
  - §7   Fixed orthonormal train_fit PCA basis (`U [768, 768], mu [768]`), round-trip verification,
         six-band regularized shrinkage calibrated strictly on independent `mapper_holdout`
         (first-trial & averaged EEG, equal contribution per subject & stimulus), and native
         full-space latent fidelity audit of G0..G3 across all 9 subjects on dev_select (n=1,144).
  - §8   Fixed orthonormal 4x4 2D DCT-II spatial masks S0 (15 modes), S1 (3 modes), S2 (5 modes),
         target-vs-prediction DCT energy audit, and 6 mandatory oracle controls
         (Oracle G + S0/S1/S2 and Zero G + S0/S1/S2).
  - §9   Exact Stage 7.7 evaluation cohort (128 stratified dev_select stimuli, sub-01/05/09,
         seeds 20260705..07, strength 0.20, mode='first') with mandatory R0 reproduction gate
         (|ConvNeXt 2-way - 56.91%| <= 0.10 pp) BEFORE running R1..R6.
  - §10  Reconstruction matrix R0..R6 + 6 oracle controls + Stage 7.2 locked reference,
         stimulus-clustered paired bootstrap CIs vs R0, Holm-Bonferroni correction across R1..R6,
         and automatic conditional `dev_calib` confirmation if any candidate gains >= +1.0 pp
         ConvNeXt 2-way without materially degrading DINO 2-way, pixel r, or SSIM.
  - §12  Mandatory visual grids (Grid A 24x10, Grid B 24x7, Grid C 12x7) and plots
         (PCA band alignment & gains, spatial DCT energy, reconstruction variants).
"""

from __future__ import annotations

import os as _os

for _k, _v in (("OPENBLAS_NUM_THREADS", "1"), ("OMP_NUM_THREADS", "1"), ("MKL_NUM_THREADS", "1")):
    _os.environ.setdefault(_k, _v)

import argparse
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
from safetensors.torch import load_file as load_safetensors_pt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_stage7_05_feasibility as s705  # noqa: E402
import run_stage7_1_unified_base as s71  # noqa: E402

DEFAULT_S72_DIR = Path("/workspace/things-eeg2/stage7_2_dual_teacher")
LOCKED_S72_G_FRAC = 0.50
LOCKED_S72_S_FRAC = 1.00
from run_stage7_7_conditioning_audit import (  # noqa: E402
    _across_seed_consistency,
    _collect_sealed_id_sets,
    _encode_rgb_to_dino_l12_global,
    _gallery_retrieval_and_hubness,
    _json_safe,
    _render_contact_grid,
)
from mindseye.cache import atomic_path, digest, write_json  # noqa: E402
from mindseye.generation.recovery_rae import RecoveryRAE  # noqa: E402
from mindseye.stage7_05_dit import (  # noqa: E402
    load_rae_base_dit_and_stats,
    verify_base_rae_dit_compatibility,
)
from mindseye.stage7_1_unified_base import (  # noqa: E402
    ConvNeXtEvaluator,
    GlobalToSpatialBaseMapper,
    compute_or_load_train_mean_rgb,
    config_digest,
    freeze_module,
    load_stage71_base_bank,
    reconstruct_canonical_stage71_splits,
    reconstruct_native_base_latent,
    score_decoded_images_stage71,
)
from mindseye.stage7_targets import enforce_zero_spatial_mean  # noqa: E402
from mindseye.stage7_7_diagnostics import (  # noqa: E402
    STAGE7_7_PHASE_B_SEEDS,
    STAGE7_7_PHASE_B_STRENGTH,
    STAGE7_7_PHASE_B_SUBJECTS,
    aggregate_subject_reps,
    assert_zero_sealed_access,
    build_subject_stimulus_index,
    dct2_spatial_4x4,
    holm_bonferroni_adjust,
    paired_variant_bootstrap_comparison,
    select_stratified_dev_select_subset,
    verify_dev_representations_manifest,
)
from mindseye.stage7_8_spectral import (  # noqa: E402
    MODES_S1,
    MODES_S2,
    ORACLE_VARIANTS,
    R_VARIANTS,
    STAGE7_8_PCA_BANDS,
    apply_global_spectral_variant,
    apply_spatial_dct_mask,
    build_stage78_latent,
    evaluate_native_latent_fidelity,
    fit_six_band_shrinkage,
    fit_train_fit_dino_pca_basis,
    pca_project,
    pca_reconstruct,
)


def _log(msg: str) -> None:
    print(f"[Stage7.8-B/C] {msg}", flush=True)


def _eval_or_load_unit_s78(
    *,
    unit_key: str,
    unit_dir: Path,
    unit_cfg: Mapping[str, Any],
    z_native: torch.Tensor,
    decoder: s71.BaseDecoder,
    rae_base: RecoveryRAE,
    pos_mean_256: torch.Tensor,
    gt_rgb_eval: torch.Tensor,
    mu_rgb: torch.Tensor,
    gt_cn_eval: torch.Tensor,
    gt_cn_gallery: torch.Tensor,
    gt_dino_gallery: torch.Tensor,
    mu_dino_tr: torch.Tensor,
    eval_ids: Sequence[str],
    eval_gallery_indices: Sequence[int],
    grid_local_positions: Sequence[int],
    seeds: Sequence[int],
    strength: float,
    cn_eval: ConvNeXtEvaluator,
    device: torch.device,
) -> dict[str, Any]:
    """Decode (or load cached) unit with full §10 metrics including DINO Top-1, Top-10 & hubness."""
    unit_dir.mkdir(parents=True, exist_ok=True)
    # Include exact latent digest in config hash so stale caches can never collide
    z_hash = digest(z_native.detach().float().cpu().numpy().round(5).tolist()[:4])
    cfg_hash = config_digest({**dict(unit_cfg), "z_head_hash": z_hash})
    cache_path = unit_dir / f"{unit_key}.pt"
    if cache_path.is_file():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if cached.get("cfg_hash") == cfg_hash:
            return cached

    t0 = time.time()
    seed_summaries: list[dict[str, Any]] = []
    per_image_by_seed: dict[str, list[np.ndarray]] = {
        "convnext_2way": [],
        "convnext_cos": [],
        "pixel_residual_pearson_r": [],
        "ssim": [],
        "dino_l12_cos": [],
        "dino_l12_rank": [],
        "dino_l12_gallery_2way": [],
    }
    cn_embs: list[torch.Tensor] = []
    dino_embs: list[torch.Tensor] = []
    grid_rgb_u8_by_seed: list[torch.Tensor] = []

    for s_val in seeds:
        rgb = decoder.decode(z_native, strength=float(strength), seed=int(s_val))  # [N, 3, 256, 256] CPU
        summ, per_img, pred_cn = score_decoded_images_stage71(
            rgb, gt_rgb_eval, mu_rgb, gt_cn_eval, eval_ids, cn_eval
        )
        pred_dino = _encode_rgb_to_dino_l12_global(rae_base, rgb, pos_mean_256, device=device)
        dino_ret = _gallery_retrieval_and_hubness(
            pred_dino, gt_dino_gallery, eval_gallery_indices, center_mean=mu_dino_tr
        )
        cn_ret = _gallery_retrieval_and_hubness(
            pred_cn, gt_cn_gallery, eval_gallery_indices, center_mean=None
        )

        per_image_by_seed["convnext_2way"].append(per_img["convnext_2way"])
        per_image_by_seed["convnext_cos"].append(per_img["convnext_cos"])
        per_image_by_seed["pixel_residual_pearson_r"].append(per_img["pixel_residual_pearson_r"])
        per_image_by_seed["ssim"].append(per_img["ssim"])
        per_image_by_seed["dino_l12_cos"].append(dino_ret["target_cos_arr"])
        per_image_by_seed["dino_l12_rank"].append(dino_ret["rank_arr"])
        per_image_by_seed["dino_l12_gallery_2way"].append(dino_ret["gallery_2way_arr"])

        seed_summaries.append({
            "seed": int(s_val),
            "convnext_2way": float(summ["convnext_2way"]),
            "convnext_cos": float(summ["convnext_cos"]),
            "pixel_residual_pearson_r": float(summ["pixel_residual_pearson_r"]),
            "ssim": float(summ["ssim"]),
            "convnext_diversity": float(summ["convnext_pairwise_cos_diversity"]),
            "pixel_pairwise_rmse": float(summ["pixel_pairwise_rmse"]),
            "dino_l12_target_cos": float(dino_ret["target_cos_mean"]),
            "dino_l12_median_rank": float(dino_ret["median_rank"]),
            "dino_l12_top1": float(dino_ret["top1"]),
            "dino_l12_top5": float(dino_ret["top5"]),
            "dino_l12_top10": float(dino_ret["top10"]),
            "dino_l12_gallery_2way": float(dino_ret["gallery_2way_mean"]),
            "dino_l12_unique_top1": int(dino_ret["unique_top1_neighbors"]),
            "dino_l12_max_hub_freq": float(dino_ret["max_hub_freq"]),
            "cn_gallery_unique_top1": int(cn_ret["unique_top1_neighbors"]),
            "cn_gallery_max_hub_freq": float(cn_ret["max_hub_freq"]),
        })
        cn_embs.append(pred_cn)
        dino_embs.append(pred_dino)
        grid_imgs = (rgb[list(grid_local_positions)].clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
        grid_rgb_u8_by_seed.append(grid_imgs)

    cn_seed_cos, cn_seed_per_stim = _across_seed_consistency(cn_embs)
    dino_seed_cos, dino_seed_per_stim = _across_seed_consistency(dino_embs)

    per_image_mean = {
        k: np.mean(np.stack(vs, axis=0), axis=0).astype(np.float64)
        for k, vs in per_image_by_seed.items()
    }
    per_image_mean["across_seed_cn_cos"] = cn_seed_per_stim
    per_image_mean["across_seed_dino_cos"] = dino_seed_per_stim

    summary = {
        "convnext_2way": float(np.mean([s["convnext_2way"] for s in seed_summaries])),
        "convnext_cos": float(np.mean([s["convnext_cos"] for s in seed_summaries])),
        "pixel_residual_pearson_r": float(np.mean([s["pixel_residual_pearson_r"] for s in seed_summaries])),
        "ssim": float(np.mean([s["ssim"] for s in seed_summaries])),
        "dino_l12_target_cos": float(np.mean([s["dino_l12_target_cos"] for s in seed_summaries])),
        "dino_l12_median_rank": float(np.mean([s["dino_l12_median_rank"] for s in seed_summaries])),
        "dino_l12_top1": float(np.mean([s["dino_l12_top1"] for s in seed_summaries])),
        "dino_l12_top5": float(np.mean([s["dino_l12_top5"] for s in seed_summaries])),
        "dino_l12_top10": float(np.mean([s["dino_l12_top10"] for s in seed_summaries])),
        "dino_l12_gallery_2way": float(np.mean([s["dino_l12_gallery_2way"] for s in seed_summaries])),
        "across_seed_cn_cos": cn_seed_cos,
        "across_seed_dino_cos": dino_seed_cos,
        "convnext_diversity": float(np.mean([s["convnext_diversity"] for s in seed_summaries])),
        "pixel_pairwise_rmse": float(np.mean([s["pixel_pairwise_rmse"] for s in seed_summaries])),
        "dino_l12_unique_top1": float(np.mean([s["dino_l12_unique_top1"] for s in seed_summaries])),
        "dino_l12_max_hub_freq": float(np.mean([s["dino_l12_max_hub_freq"] for s in seed_summaries])),
        "cn_gallery_unique_top1": float(np.mean([s["cn_gallery_unique_top1"] for s in seed_summaries])),
        "cn_gallery_max_hub_freq": float(np.mean([s["cn_gallery_max_hub_freq"] for s in seed_summaries])),
        "wall_seconds": round(time.time() - t0, 2),
    }

    payload = {
        "unit_key": unit_key,
        "cfg_hash": cfg_hash,
        "summary": summary,
        "per_seed": seed_summaries,
        "per_image": per_image_mean,
        "grid_rgb_u8_by_seed": torch.stack(grid_rgb_u8_by_seed, dim=0),
    }
    with atomic_path(cache_path) as tmp:
        torch.save(payload, tmp)
    return payload


# ---------------------------------------------------------------------------
# Phase B & C Plotting Helpers (§12)
# ---------------------------------------------------------------------------


def _plot_pca_bands_and_gains(
    shrink_first: Mapping[str, Any],
    shrink_avg: Mapping[str, Any],
    native_g0_first: Mapping[str, Any],
    native_g0_avg: Mapping[str, Any],
    out_path: Path,
) -> None:
    bands = [f"[{lo},{hi})" for lo, hi in STAGE7_8_PCA_BANDS]
    xs = np.arange(len(bands))
    w = 0.36

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6), dpi=160)

    # Panel 1: Band cosine alignment on dev_select (first & avg)
    c_f = [b["cosine"] for b in native_g0_first["band_stats"]]
    c_a = [b["cosine"] for b in native_g0_avg["band_stats"]]
    axes[0].bar(xs - w / 2, c_f, w, label="First-trial (dev_select)", color="#386cb0", alpha=0.88)
    axes[0].bar(xs + w / 2, c_a, w, label="Averaged (dev_select)", color="#1b9e77", alpha=0.88)
    axes[0].set_xticks(xs); axes[0].set_xticklabels(bands, fontsize=8.5)
    axes[0].set_ylabel("Band Cosine Alignment"); axes[0].set_title("DINO_L12 PCA Band Alignment (G0)", fontweight="bold")
    axes[0].legend(fontsize=8); axes[0].grid(axis="y", alpha=0.3)

    # Panel 2: Pred vs GT energy fraction per band
    ep_f = [b["pred_energy_frac"] * 100.0 for b in native_g0_first["band_stats"]]
    eg = [b["gt_energy_frac"] * 100.0 for b in native_g0_first["band_stats"]]
    axes[1].bar(xs - w / 2, eg, w, label="Ground-Truth DINO_L12", color="#7570b3", alpha=0.88)
    axes[1].bar(xs + w / 2, ep_f, w, label="Predicted DINO_L12 (first)", color="#d95f02", alpha=0.88)
    axes[1].set_xticks(xs); axes[1].set_xticklabels(bands, fontsize=8.5)
    axes[1].set_ylabel("Variance Fraction (%)"); axes[1].set_title("Energy Distribution Across PCA Bands", fontweight="bold")
    axes[1].legend(fontsize=8); axes[1].grid(axis="y", alpha=0.3)

    # Panel 3: Six-band calibrated gains (mapper_holdout: unclipped & applied, first & avg)
    wf_app = shrink_first["w_applied"]
    wf_raw = shrink_first["w_unclipped"]
    wa_app = shrink_avg["w_applied"]
    axes[2].bar(xs - w / 2, wf_app, w, label="First-trial applied w_b", color="#386cb0", alpha=0.88)
    axes[2].bar(xs + w / 2, wa_app, w, label="Averaged applied w_b", color="#1b9e77", alpha=0.88)
    axes[2].plot(xs - w / 2, wf_raw, "ko--", markersize=4.5, linewidth=1.1, label="First-trial unclipped")
    axes[2].set_xticks(xs); axes[2].set_xticklabels(bands, fontsize=8.5)
    axes[2].set_ylabel("Shrinkage Gain w_b"); axes[2].set_title("Calibrated Shrinkage Gains (mapper_holdout)", fontweight="bold")
    axes[2].set_ylim(-0.05, max(1.05, max(wf_raw) + 0.1))
    axes[2].legend(fontsize=7.8); axes[2].grid(axis="y", alpha=0.3)

    fig.suptitle("Stage 7.8 §7 — Global DINO_L12 PCA Band Alignment & Independent Shrinkage Calibration", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_spatial_dct_energy(
    gt_energy_4x4: np.ndarray,
    pred_energy_4x4: np.ndarray,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=160)
    s1_set = set(MODES_S1)
    s2_set = set(MODES_S2)

    for ax, mat, title in (
        (axes[0], gt_energy_4x4 * 100.0, "Ground-Truth DINO_L12 Spatial DCT Energy (%)"),
        (axes[1], pred_energy_4x4 * 100.0, "Predicted Stage 7.6b Spatial DCT Energy (%)"),
    ):
        im = ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=max(35.0, float(mat.max())))
        for u in range(4):
            for v in range(4):
                tag = "DC" if (u == 0 and v == 0) else ("S1" if (u, v) in s1_set else ("S2" if (u, v) in s2_set else ""))
                txt = f"{mat[u, v]:.1f}%" + (f"\n[{tag}]" if tag else "")
                ax.text(v, u, txt, ha="center", va="center", fontsize=8,
                        color="white" if mat[u, v] > 18.0 else "black", fontweight="bold" if tag else "normal")
                if (u, v) in s1_set:
                    ax.add_patch(plt.Rectangle((v - 0.5, u - 0.5), 1, 1, fill=False, edgecolor="#d95f02", linewidth=2.2))
                elif (u, v) in s2_set:
                    ax.add_patch(plt.Rectangle((v - 0.5, u - 0.5), 1, 1, fill=False, edgecolor="#e7298a", linewidth=1.8, linestyle="--"))
        ax.set_xticks(range(4)); ax.set_yticks(range(4))
        ax.set_xlabel("Horizontal Freq v"); ax.set_ylabel("Vertical Freq u")
        ax.set_title(title, fontweight="bold")
        plt.colorbar(im, ax=ax, shrink=0.82)

    fig.suptitle("Stage 7.8 §8 — Spatial 4×4 2D DCT Energy & Compression Masks (Orange=S1 3-mode, Pink=S2 5-mode)", fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_reconstruction_variants(
    r_macro: Mapping[str, Any],
    o_macro: Mapping[str, Any],
    s72_macro: Mapping[str, Any],
    paired_vs_r0: Mapping[str, Any],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 4.8), dpi=160)

    # Panel 1: R0..R6 ConvNeXt 2-way & DINO 2-way
    r_ids = [v["id"] for v in R_VARIANTS if v["id"] in r_macro]
    xs = np.arange(len(r_ids))
    w = 0.36
    c2w = [r_macro[k]["convnext_2way"] * 100.0 for k in r_ids]
    d2w = [r_macro[k]["dino_l12_gallery_2way"] * 100.0 for k in r_ids]
    axes[0].bar(xs - w / 2, c2w, w, label="ConvNeXt 2-Way (%)", color="#386cb0", alpha=0.88)
    axes[0].bar(xs + w / 2, d2w, w, label="DINO Gallery 2-Way (%)", color="#1b9e77", alpha=0.88)
    axes[0].axhline(r_macro["R0"]["convnext_2way"] * 100.0, color="#386cb0", linestyle="--", linewidth=1.0)
    if s72_macro:
        axes[0].axhline(s72_macro["convnext_2way"] * 100.0, color="#d95f02", linestyle=":", linewidth=1.3, label="Stage 7.2 c2w")
    axes[0].set_xticks(xs); axes[0].set_xticklabels(r_ids, fontsize=8.5)
    axes[0].set_ylabel("2-Way Identification (%)"); axes[0].set_title("Predicted Variants R0..R6", fontweight="bold")
    axes[0].set_ylim(48, 72); axes[0].legend(fontsize=7.6); axes[0].grid(axis="y", alpha=0.3)

    # Panel 2: Paired Δ ConvNeXt 2-way (pp) vs R0 with 95% CIs
    cand_ids = [k for k in r_ids if k != "R0" and k in paired_vs_r0]
    xc = np.arange(len(cand_ids))
    deltas = [paired_vs_r0[k]["convnext_2way"]["mean"] * 100.0 for k in cand_ids]
    err_lo = [max(0.0, (paired_vs_r0[k]["convnext_2way"]["mean"] - paired_vs_r0[k]["convnext_2way"]["ci_low"]) * 100.0) for k in cand_ids]
    err_hi = [max(0.0, (paired_vs_r0[k]["convnext_2way"]["ci_high"] - paired_vs_r0[k]["convnext_2way"]["mean"]) * 100.0) for k in cand_ids]
    axes[1].errorbar(xc, deltas, yerr=[err_lo, err_hi], fmt="o", capsize=4, color="#386cb0", linewidth=1.8, markersize=6)
    axes[1].axhline(0.0, color="k", linestyle="--", linewidth=1.0)
    axes[1].axhline(1.0, color="#1b9e77", linestyle=":", linewidth=1.1, label="+1.0 pp confirmation bar")
    axes[1].set_xticks(xc); axes[1].set_xticklabels(cand_ids, fontsize=8.5)
    axes[1].set_ylabel("Δ ConvNeXt 2-Way vs R0 (pp)"); axes[1].set_title("Paired Differences vs R0 (95% Boot CI)", fontweight="bold")
    axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.3)

    # Panel 3: Oracle Spatial Compression Ceiling (6 controls)
    o_ids = [v["id"] for v in ORACLE_VARIANTS if v["id"] in o_macro]
    xo = np.arange(len(o_ids))
    o_c2w = [o_macro[k]["convnext_2way"] * 100.0 for k in o_ids]
    o_pix = [o_macro[k]["pixel_residual_pearson_r"] * 100.0 for k in o_ids]
    axes[2].bar(xo - w / 2, o_c2w, w, label="ConvNeXt 2-Way (%)", color="#7570b3", alpha=0.88)
    axes[2].bar(xo + w / 2, o_pix, w, label="Pixel Res r (×100)", color="#e6ab02", alpha=0.88)
    axes[2].set_xticks(xo); axes[2].set_xticklabels(o_ids, rotation=25, ha="right", fontsize=8)
    axes[2].set_ylabel("Score (% / ×100)"); axes[2].set_title("Oracle Spatial DCT Ceiling (S0 / S1 / S2)", fontweight="bold")
    for xi, yi in zip(xo - w / 2, o_c2w):
        axes[2].text(xi, yi + 1.0, f"{yi:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    axes[2].set_ylim(0, 108); axes[2].legend(fontsize=7.6); axes[2].grid(axis="y", alpha=0.3)

    fig.suptitle("Stage 7.8 Phase C — Spectral Filtering & Spatial DCT Compression Reconstruction Audit (128 dev_select)", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 7.8 Phase B & C Spectral & Spatial Reconstruction Audit")
    p.add_argument("--repr-dir", type=Path, default=Path("/workspace/things-eeg2/stage7_6b_repair/dev_representations"))
    p.add_argument("--repair-report", type=Path, default=Path("/workspace/things-eeg2/stage7_6b_repair/run/stage7_6b_repair_report.json"))
    p.add_argument("--s72-dir", type=Path, default=DEFAULT_S72_DIR)
    p.add_argument("--s70-dir", type=Path, default=s71.DEFAULT_S70_DIR)
    p.add_argument("--neuro-cache-dir", type=Path, default=s71.DEFAULT_NEURO_DIR)
    p.add_argument("--cache-tag", type=str, default=s71.DEFAULT_CACHE_TAG)
    p.add_argument("--sub01-s5-neuro-cache-json", type=Path, default=s71.DEFAULT_SUB01_S5_JSON)
    p.add_argument("--things-root", type=Path, default=s71.DEFAULT_THINGS_ROOT)
    p.add_argument("--dit-cache-dir", type=Path, default=s71.DEFAULT_DIT_CACHE_DIR)
    p.add_argument("--dit-subpath", type=str, default=s71.DEFAULT_DIT_SUBPATH)
    p.add_argument("--out-dir", type=Path, default=Path("/workspace/things-eeg2/stage7_8"))
    p.add_argument("--split-seed", type=int, default=20260501)
    p.add_argument("--k-per-electrode", type=int, default=32)
    p.add_argument("--subjects", nargs="+", default=list(STAGE7_7_PHASE_B_SUBJECTS))
    p.add_argument("--seeds", nargs="+", type=int, default=list(STAGE7_7_PHASE_B_SEEDS))
    p.add_argument("--n-stimuli", type=int, default=128)
    p.add_argument("--n-grid", type=int, default=24)
    p.add_argument("--strength", type=float, default=STAGE7_7_PHASE_B_STRENGTH)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    unit_dir = out_dir / "phase_bc_units"
    out_dir.mkdir(parents=True, exist_ok=True)
    workspace_root = args.repr_dir.parent.parent

    subjects = [args.subjects[0]] if args.smoke else list(args.subjects)
    seeds = [int(args.seeds[0])] if args.smoke else [int(s) for s in args.seeds]
    n_stim = 16 if args.smoke else int(args.n_stimuli)
    n_grid = 8 if args.smoke else int(args.n_grid)

    _log(f"Starting Phase B/C ({'SMOKE' if args.smoke else 'FULL'}) | device={device} subj={subjects} seeds={seeds} n_stim={n_stim}")

    # 1. Verify persisted dev_representations & zero sealed access
    sealed_sets = _collect_sealed_id_sets(workspace_root)
    verify_dev_representations_manifest(args.repr_dir, sealed_id_sets=sealed_sets, verify_hashes=not args.smoke)
    manifest = json.loads((args.repr_dir / "manifest.json").read_text(encoding="utf-8"))
    all_subjects = [str(s) for s in manifest["subjects"]]
    sel_ids = [str(i) for i in manifest["sel_image_ids"]]
    subj_index = build_subject_stimulus_index(manifest["all_rep_row_alignment"], all_subjects, sel_ids)

    st_72 = load_safetensors_pt(str(args.repr_dir / "stage72_dev_predictions.safetensors"), device="cpu")
    st_76 = load_safetensors_pt(str(args.repr_dir / "stage76b_repair_dev_predictions.safetensors"), device="cpu")
    st_tgt = load_safetensors_pt(str(args.repr_dir / "dev_targets_and_stats.safetensors"), device="cpu")

    gt_l12_gal = st_tgt["gt_dino_l12_global"].float()
    gt_s12_gal = enforce_zero_spatial_mean(st_tgt["gt_dino_l12_spatial_4x4"].float())
    mu_l12_tr = st_tgt["train_fit_mean_dino_l12"].float()

    # Exact locked Stage 7.6b-repair calibration scales
    repair_report_path = args.repair_report
    if not repair_report_path.is_file():
        repair_report_path = ROOT / "docs" / "assets" / "stage7_6b_repair" / "stage7_6b_repair_report.json"
    repair_report = json.loads(repair_report_path.read_text(encoding="utf-8"))
    cal_ho = repair_report["calibration_holdout"]
    g_locked = float(cal_ho["g_scale"])
    s_locked = float(cal_ho["s_scale"])
    _log(f"Locked scales preserved unchanged: g_locked={g_locked:.6f}, s_locked={s_locked:.6f}")

    # 2. §7.1 Fit orthonormal PCA basis strictly on train_fit DINO_L12 global targets
    canon = reconstruct_canonical_stage71_splits(
        sub01_s5_neuro_cache_json=args.sub01_s5_neuro_cache_json, split_seed=int(args.split_seed)
    )
    tr_ids = list(canon["train_fit_ids"])
    cal_ids = sorted(canon["dev_calib_ids"])
    assert_zero_sealed_access(sel_ids + cal_ids, sealed_sets)

    bank = load_stage71_base_bank(
        Path(args.s72_dir) / "base_bank" / "base_bank_manifest.json",
        load_l02=False, load_l06=False, load_l12=True, load_native_cohort=False,
    )
    tr_idx = [bank["id_to_idx"][i] for i in tr_ids if i in bank["id_to_idx"]]
    pca_basis = fit_train_fit_dino_pca_basis(bank["l12_global"][tr_idx].float())
    U_pca = pca_basis["U"]
    mu_pca = pca_basis["mu"]
    pos_mean_256 = bank["l12_train_position_mean"].float()

    # Verify unmodified PCA round trip & centering convention
    rt_probe = gt_l12_gal[:64]
    rt_err = float((rt_probe - pca_reconstruct(pca_project(rt_probe, U_pca, mu_pca), U_pca, mu_pca)).abs().max().item())
    mu_diff_vs_saved = float((mu_pca - mu_l12_tr).abs().max().item())
    _log(f"§7.1 train_fit PCA verified: ortho_err={pca_basis['orthonormality_max_err']:.2e}, roundtrip_err={rt_err:.2e}, |mu-mu_saved|={mu_diff_vs_saved:.2e}")
    assert rt_err < 1e-4

    # 3. §7.2 Fit six-band regularized shrinkage strictly on independent mapper_holdout
    ho_st_path = out_dir / "representations" / "mapper_holdout_and_dev_calib_predictions.safetensors"
    ho_meta_path = out_dir / "representations" / "mapper_holdout_and_dev_calib_meta.json"
    if not (ho_st_path.is_file() and ho_meta_path.is_file()):
        raise FileNotFoundError(
            f"Missing {ho_st_path}. Run `run_stage7_8_information_audit.py --mode extract` first."
        )
    ho_st = load_safetensors_pt(str(ho_st_path), device="cpu")
    ho_meta = json.loads(ho_meta_path.read_text(encoding="utf-8"))

    shrink_first = fit_six_band_shrinkage(
        pred_by_subject={s: ho_st[f"ho_pred_g_first_{s}"].float() for s in all_subjects},
        gt_by_subject={s: ho_st[f"ho_gt_g_{s}"].float() for s in all_subjects},
        stimulus_ids_by_subject=ho_meta["ho_ids_by_subj"],
        U=U_pca,
        mu=mu_pca,
        forbidden_eval_ids=sel_ids + cal_ids,
    )
    shrink_avg = fit_six_band_shrinkage(
        pred_by_subject={s: ho_st[f"ho_pred_g_avg_{s}"].float() for s in all_subjects},
        gt_by_subject={s: ho_st[f"ho_gt_g_{s}"].float() for s in all_subjects},
        stimulus_ids_by_subject=ho_meta["ho_ids_by_subj"],
        U=U_pca,
        mu=mu_pca,
        forbidden_eval_ids=sel_ids + cal_ids,
    )
    per_dim_gain_first = shrink_first["per_dim_gain"]
    per_dim_gain_avg = shrink_avg["per_dim_gain"]
    _log(f"§7.2 Six-band shrinkage (first): raw={[round(x, 4) for x in shrink_first['w_unclipped']]} applied={[round(x, 4) for x in shrink_first['w_applied']]}")
    _log(f"§7.2 Six-band shrinkage (avg)  : raw={[round(x, 4) for x in shrink_avg['w_unclipped']]} applied={[round(x, 4) for x in shrink_avg['w_applied']]}")

    # 4. §7.4 Native full-space latent fidelity (pre-scaling) across ALL 9 subjects on dev_select (n=1,144)
    native_global_audit: dict[str, dict[str, Any]] = {"first": {}, "avg": {}}
    spatial_dct_energy_pred_list: list[np.ndarray] = []
    spatial_mask_audit: dict[str, dict[str, Any]] = {"first": {}, "avg": {}}

    from mindseye.stage7_7_diagnostics import make_orthonormal_dct2_matrix
    _ck_dct = np.kron(make_orthonormal_dct2_matrix(4), make_orthonormal_dct2_matrix(4))
    gt_s_dct = np.matmul(_ck_dct, gt_s12_gal.numpy().astype(np.float64)).reshape(-1, 4, 4, 768)
    gt_s_e4 = np.mean(gt_s_dct ** 2, axis=(0, 3))
    gt_s_e4[0, 0] = 0.0
    gt_s_e4_frac = gt_s_e4 / max(float(gt_s_e4.sum()), 1e-18)

    for mode, gain_vec in (("first", per_dim_gain_first), ("avg", per_dim_gain_avg)):
        for gid in ("G0", "G1", "G2", "G3"):
            per_s = {}
            for subj in all_subjects:
                idx_s = subj_index[subj]
                g_all = st_76["pred_dino_l12"][idx_s["row_indices"]].float().numpy()
                pg = torch.from_numpy(aggregate_subject_reps(g_all, idx_s, mode=mode))
                pg_t = apply_global_spectral_variant(pg, gid, U=U_pca, mu=mu_pca, per_dim_gain=gain_vec)
                per_s[subj] = evaluate_native_latent_fidelity(pg_t, gt_l12_gal, mu_pca, U=U_pca)
            s_keys = ["centered_cosine", "mse", "oos_r2", "top1", "top5", "top10", "median_rank", "mean_rank", "pairwise_2way", "pred_norm_mean"]
            macro_g = {k: float(np.mean([per_s[s][k] for s in all_subjects])) for k in s_keys}
            macro_g["band_stats"] = [
                {
                    "band": per_s[all_subjects[0]]["band_stats"][bi]["band"],
                    "cosine": float(np.mean([per_s[s]["band_stats"][bi]["cosine"] for s in all_subjects])),
                    "oos_r2": float(np.mean([per_s[s]["band_stats"][bi]["oos_r2"] for s in all_subjects])),
                    "pred_energy_frac": float(np.mean([per_s[s]["band_stats"][bi]["pred_energy_frac"] for s in all_subjects])),
                    "gt_energy_frac": float(per_s[all_subjects[0]]["band_stats"][bi]["gt_energy_frac"]),
                }
                for bi in range(len(STAGE7_8_PCA_BANDS))
            ]
            native_global_audit[mode][gid] = {"macro": macro_g, "per_subject": per_s}

        ps_by_s: dict[str, torch.Tensor] = {}
        for subj in all_subjects:
            idx_s = subj_index[subj]
            s_all = st_76["pred_dino_l12_spatial_4x4"][idx_s["row_indices"]].float().numpy()
            ps = enforce_zero_spatial_mean(torch.from_numpy(aggregate_subject_reps(s_all, idx_s, mode=mode)))
            ps_by_s[subj] = ps
            if mode == "first":
                pdct = np.matmul(_ck_dct, ps.numpy().astype(np.float64)).reshape(-1, 4, 4, 768)
                pe4 = np.mean(pdct ** 2, axis=(0, 3))
                pe4[0, 0] = 0.0
                spatial_dct_energy_pred_list.append(pe4 / max(float(pe4.sum()), 1e-18))

        yf = gt_s12_gal.flatten(1).numpy().astype(np.float64)
        yf_var = max(float(np.sum((yf - yf.mean(0, keepdims=True)) ** 2)), 1e-18)
        yf_norm = np.linalg.norm(yf, axis=1)
        gt_tot_e = max(float(np.sum(yf ** 2)), 1e-18)
        for sid in ("S0", "S1", "S2"):
            cos_list, r2_list, efrac_list = [], [], []
            for subj in all_subjects:
                ps = ps_by_s[subj]
                ps_m = apply_spatial_dct_mask(ps, sid)
                pf = ps_m.flatten(1).numpy().astype(np.float64)
                cos_list.append(float(np.mean(np.sum(pf * yf, axis=1) / np.maximum(np.linalg.norm(pf, axis=1) * yf_norm, 1e-12))))
                r2_list.append(float(1.0 - np.sum((pf - yf) ** 2) / yf_var))
                efrac_list.append(float(np.sum(pf ** 2) / max(float(np.sum(ps.flatten(1).numpy().astype(np.float64) ** 2)), 1e-18)))
            spatial_mask_audit[mode][sid] = {
                "spatial_cosine_macro": float(np.mean(cos_list)),
                "spatial_oos_r2_macro": float(np.mean(r2_list)),
                "retained_pred_energy_frac": float(np.mean(efrac_list)),
                "retained_gt_energy_frac": float(
                    np.sum(apply_spatial_dct_mask(gt_s12_gal, sid).flatten(1).numpy().astype(np.float64) ** 2) / gt_tot_e
                ),
            }
    pred_s_e4_frac = np.mean(np.stack(spatial_dct_energy_pred_list, axis=0), axis=0)
    _log(
        "§7.4 Native full-space first-trial macro cosine: "
        + ", ".join(f"{g}={native_global_audit['first'][g]['macro']['centered_cosine']:.4f} (2w={native_global_audit['first'][g]['macro']['pairwise_2way']*100:.2f}%)" for g in ("G0", "G1", "G2", "G3"))
    )

    # 5. Phase C — Frozen Generative Evaluation on EXACT Stage 7.7 stratified 128-stimulus cohort
    pred_g_by_subj: dict[str, torch.Tensor] = {}
    pred_s_by_subj: dict[str, torch.Tensor] = {}
    pred72_l06_by_subj: dict[str, torch.Tensor] = {}
    for subj in list(STAGE7_7_PHASE_B_SUBJECTS):
        idx_s = subj_index[subj]
        pred_g_by_subj[subj] = torch.from_numpy(
            aggregate_subject_reps(st_76["pred_dino_l12"][idx_s["row_indices"]].float().numpy(), idx_s, mode="first")
        )
        pred_s_by_subj[subj] = enforce_zero_spatial_mean(
            torch.from_numpy(aggregate_subject_reps(st_76["pred_dino_l12_spatial_4x4"][idx_s["row_indices"]].float().numpy(), idx_s, mode="first"))
        )
        pred72_l06_by_subj[subj] = torch.from_numpy(
            aggregate_subject_reps(st_72["pred_dino_l06"][idx_s["row_indices"]].float().numpy(), idx_s, mode="first")
        )

    strat = select_stratified_dev_select_subset(
        {s: pred_g_by_subj[s].numpy() for s in STAGE7_7_PHASE_B_SUBJECTS},
        gt_l12_gal.numpy(),
        mu_l12_tr.numpy(),
        sel_ids,
        n_total=n_stim,
        n_grid=n_grid,
        seed=20260707,
    )
    eval_gal_idx = strat["selected_gallery_indices"]
    eval_ids = strat["selected_ids"]
    grid_local_pos = strat["grid_local_positions"]
    assert_zero_sealed_access(eval_ids, sealed_sets)
    _log(f"§9 Exact Stage 7.7 cohort loaded: n={len(eval_ids)} digest={strat['selected_ids_digest'][:12]}")

    # Load RGB targets, ConvNeXt gallery, Stage 7.2 mapper, frozen DiT-DH-XL + Base RAE
    s705_args = argparse.Namespace(
        s70_dir=args.s70_dir, neuro_cache_dir=args.neuro_cache_dir, cache_tag=args.cache_tag,
        sub01_s5_neuro_cache_json=args.sub01_s5_neuro_cache_json, things_root=args.things_root,
        split_seed=args.split_seed, k_per_electrode=args.k_per_electrode,
    )
    _, image_paths, _, _ = s705._load_subject_splits_and_ubm_designs(s705_args, all_subjects, device)
    id_to_concept = {iid: Path(p_str).parent.name for iid, p_str in image_paths.items()}

    mu_rgb, _ = compute_or_load_train_mean_rgb(
        tr_ids, image_paths, Path(args.s72_dir) / "base_bank",
        split_digest=digest({"train": canon["train_fit_ids"], "select": canon["dev_select_ids"], "calib": canon["dev_calib_ids"]}),
    )
    gt_rgb_eval = s71.load_gt_rgb_256(image_paths, eval_ids)

    cn_eval = ConvNeXtEvaluator(device=device)
    cn_gal_cache = workspace_root / "stage7_7" / "dev_select_gt_convnext_1144.pt"
    if not cn_gal_cache.is_file():
        cn_gal_cache = out_dir / "dev_select_gt_convnext_1144.pt"
    if cn_gal_cache.is_file():
        gt_cn_gal = torch.load(cn_gal_cache, map_location="cpu", weights_only=False)
    else:
        gt_rgb_gal = s71.load_gt_rgb_256(image_paths, sel_ids)
        gt_cn_gal = cn_eval.encode_rgb_tensors(gt_rgb_gal)
        with atomic_path(cn_gal_cache) as tmp:
            torch.save(gt_cn_gal, tmp)
        del gt_rgb_gal
    gt_cn_eval = gt_cn_gal[eval_gal_idx]

    mapper_72 = GlobalToSpatialBaseMapper.load(Path(args.s72_dir) / "run" / "phase_d" / "mapper")
    r_amp_72 = mapper_72.metadata["amplitude_calibration"]
    s72_g_scale = float(LOCKED_S72_G_FRAC) * float(r_amp_72["global_scale_uncapped"])
    s72_s_scale = float(LOCKED_S72_S_FRAC) * float(r_amp_72["spatial_scale_uncapped"])

    rae_base = RecoveryRAE("base", device=str(device)).load()
    dit, stat, _ = load_rae_base_dit_and_stats(args.dit_cache_dir, device=device, dit_subpath=args.dit_subpath)
    freeze_module(dit)
    if getattr(rae_base, "model", None) is not None:
        freeze_module(rae_base.model)
    dit.eval()
    compat = verify_base_rae_dit_compatibility(rae_base, stat, gt_rgb_eval[:8], device=device)
    decoder = s71.BaseDecoder(rae_base, dit, stat, bool(compat["rae_already_dit_normalized"]), device)

    gt_g_eval = gt_l12_gal[eval_gal_idx]
    gt_s_eval = gt_s12_gal[eval_gal_idx]
    zeros_g_eval = torch.zeros_like(gt_g_eval)

    common_kw = dict(
        unit_dir=unit_dir, decoder=decoder, rae_base=rae_base, pos_mean_256=pos_mean_256,
        gt_rgb_eval=gt_rgb_eval, mu_rgb=mu_rgb, gt_cn_eval=gt_cn_eval,
        gt_cn_gallery=gt_cn_gal, gt_dino_gallery=gt_l12_gal, mu_dino_tr=mu_l12_tr,
        eval_ids=eval_ids, eval_gallery_indices=eval_gal_idx, grid_local_positions=grid_local_pos,
        seeds=seeds, strength=float(args.strength), cn_eval=cn_eval, device=device,
    )

    def _run_unit(unit_key: str, cfg: Mapping[str, Any], z: torch.Tensor) -> dict[str, Any]:
        res = _eval_or_load_unit_s78(unit_key=unit_key, unit_cfg=cfg, z_native=z, **common_kw)
        sm = res["summary"]
        sc_txt = f"{sm['across_seed_cn_cos']:.4f}" if sm.get("across_seed_cn_cos") is not None else "n/a"
        _log(
            f"  [{unit_key:<16}] c2w={sm['convnext_2way']*100:5.2f}% pix={sm['pixel_residual_pearson_r']:.4f} "
            f"ssim={sm['ssim']:.4f} d12_2w={sm['dino_l12_gallery_2way']*100:5.2f}% "
            f"d12_t10={sm['dino_l12_top10']*100:4.1f}% rk={sm['dino_l12_median_rank']:5.1f} seed={sc_txt} ({sm['wall_seconds']:.1f}s)"
        )
        return res

    # 6. MANDATORY §9 R0 REPRODUCTION GATE before running R1..R6
    _log("§9 Running R0 locked reference & checking Stage 7.7 B1-00 reproduction gate...")
    r_units: dict[str, dict[str, dict[str, Any]]] = {"R0": {}}
    for subj in subjects:
        pg = pred_g_by_subj[subj][eval_gal_idx]
        ps = pred_s_by_subj[subj][eval_gal_idx]
        z_r0, _, _ = build_stage78_latent(
            global_vec=pg, spatial_4x4=ps, pos_mean_256=pos_mean_256,
            global_variant="G0", spatial_variant="S0",
            U=U_pca, mu=mu_pca, per_dim_gain=per_dim_gain_first,
            global_scale=g_locked, spatial_scale=s_locked,
        )
        r_units["R0"][subj] = _run_unit(
            f"R0_{subj}",
            {"variant": "R0", "subject": subj, "g_locked": g_locked, "s_locked": s_locked,
             "ids_digest": strat["selected_ids_digest"], "seeds": seeds, "strength": args.strength},
            z_r0,
        )

    r0_c2w = float(np.mean([r_units["R0"][s]["summary"]["convnext_2way"] for s in subjects]))
    r0_pix = float(np.mean([r_units["R0"][s]["summary"]["pixel_residual_pearson_r"] for s in subjects]))
    r0_ssim = float(np.mean([r_units["R0"][s]["summary"]["ssim"] for s in subjects]))
    r0_d2w = float(np.mean([r_units["R0"][s]["summary"]["dino_l12_gallery_2way"] for s in subjects]))
    r0_diff_pp = abs(r0_c2w - 0.5691) * 100.0
    r0_gate = {
        "r0_convnext_2way": r0_c2w,
        "expected_b1_00_convnext_2way": 0.5691,
        "abs_diff_pp": r0_diff_pp,
        "tolerance_pp": 0.10,
        "passed": (True if args.smoke else (r0_diff_pp <= 0.10)),
        "r0_pixel_residual_r": r0_pix,
        "r0_ssim": r0_ssim,
        "r0_dino_gallery_2way": r0_d2w,
    }
    _log(
        f"§9 R0 Gate: c2w={r0_c2w*100:.2f}% (ref=56.91%, |diff|={r0_diff_pp:.3f} pp), "
        f"pix={r0_pix:.4f}, ssim={r0_ssim:.4f}, d12_2w={r0_d2w*100:.2f}% -> {'PASS' if r0_gate['passed'] else 'FAIL'}"
    )
    if not args.smoke and not r0_gate["passed"]:
        raise RuntimeError(f"§9 R0 reproduction gate failed: |diff|={r0_diff_pp:.3f} pp > 0.10 pp!")

    # 7. Stage 7.2 locked reference (for Grid A Col 3 + comparison)
    s72_units: dict[str, dict[str, Any]] = {}
    for subj in subjects:
        p06 = pred72_l06_by_subj[subj][eval_gal_idx]
        g72, s72 = mapper_72.predict_components(p06)
        z72 = reconstruct_native_base_latent(g72, s72, pos_mean_256, global_scale=s72_g_scale, spatial_scale=s72_s_scale)
        s72_units[subj] = _run_unit(
            f"S72_locked_{subj}",
            {"variant": "S72_locked", "subject": subj, "ids_digest": strat["selected_ids_digest"], "seeds": seeds, "strength": args.strength},
            z72,
        )

    # 8. §10 Reconstruction matrix R1..R6
    r_specs = [v for v in R_VARIANTS if v["id"] != "R0" and (not args.smoke or v["id"] in ("R3", "R5", "R6"))]
    for spec in r_specs:
        vid = spec["id"]
        r_units[vid] = {}
        for subj in subjects:
            pg = pred_g_by_subj[subj][eval_gal_idx]
            ps = pred_s_by_subj[subj][eval_gal_idx]
            z_v, _, _ = build_stage78_latent(
                global_vec=pg, spatial_4x4=ps, pos_mean_256=pos_mean_256,
                global_variant=spec["global_id"], spatial_variant=spec["spatial_id"],
                U=U_pca, mu=mu_pca, per_dim_gain=per_dim_gain_first,
                global_scale=g_locked, spatial_scale=s_locked,
            )
            r_units[vid][subj] = _run_unit(
                f"{vid}_{subj}",
                {
                    "variant": vid, "global_id": spec["global_id"], "spatial_id": spec["spatial_id"],
                    "subject": subj, "g_locked": g_locked, "s_locked": s_locked,
                    "w_applied": shrink_first["w_applied"],
                    "ids_digest": strat["selected_ids_digest"], "seeds": seeds, "strength": args.strength,
                },
                z_v,
            )

    # 9. §8.2 Six Mandatory Oracle Controls (subject-independent, unit scaling = 1.0)
    o_specs = [v for v in ORACLE_VARIANTS if (not args.smoke or v["id"] in ("O_G_S0", "O_G_S2", "O_Z_S0", "O_Z_S2"))]
    o_units: dict[str, dict[str, dict[str, Any]]] = {}
    for spec in o_specs:
        oid = spec["id"]
        g_t = gt_g_eval if spec["use_gt_global"] else zeros_g_eval
        g_sc = 1.0 if spec["use_gt_global"] else 0.0
        z_o, _, _ = build_stage78_latent(
            global_vec=g_t, spatial_4x4=gt_s_eval, pos_mean_256=pos_mean_256,
            global_variant="G0", spatial_variant=spec["spatial_id"],
            U=U_pca, mu=mu_pca, per_dim_gain=None,
            global_scale=g_sc, spatial_scale=1.0,
        )
        shared_u = _run_unit(
            f"{oid}_shared",
            {
                "variant": oid, "use_gt_global": spec["use_gt_global"], "spatial_id": spec["spatial_id"],
                "ids_digest": strat["selected_ids_digest"], "seeds": seeds, "strength": args.strength,
            },
            z_o,
        )
        o_units[oid] = {s: shared_u for s in subjects}

    # 10. Aggregate macro & per-subject summaries + paired bootstrap CIs vs R0 + Holm correction
    def _agg_variant(by_subj: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
        metric_keys = [k for k in by_subj[subjects[0]]["summary"].keys() if k != "wall_seconds"]
        macro: dict[str, Any] = {}
        for k in metric_keys:
            vals = [by_subj[s]["summary"][k] for s in subjects if by_subj[s]["summary"][k] is not None]
            macro[k] = float(np.mean(vals)) if vals else None
        per_s = {s: {k: by_subj[s]["summary"][k] for k in metric_keys} for s in subjects}
        return {"macro": macro, "per_subject": per_s}

    r_agg = {vid: _agg_variant(u) for vid, u in r_units.items()}
    o_agg = {oid: _agg_variant(u) for oid, u in o_units.items()}
    s72_agg = _agg_variant(s72_units)

    boot_metrics = ("convnext_2way", "convnext_cos", "pixel_residual_pearson_r", "ssim", "dino_l12_cos", "dino_l12_gallery_2way", "dino_l12_rank")
    base_pi = {s: r_units["R0"][s]["per_image"] for s in subjects}
    paired_vs_r0: dict[str, Any] = {}
    cand_pvals_c2w: dict[str, float] = {}
    for vid, u_map in r_units.items():
        if vid == "R0":
            continue
        comp = paired_variant_bootstrap_comparison(
            {s: u_map[s]["per_image"] for s in subjects}, base_pi, boot_metrics, n_boot=4096, seed=20260786
        )
        paired_vs_r0[vid] = comp
        cand_pvals_c2w[vid] = float(comp["convnext_2way"]["p_two_sided_boot"])
    holm_r = holm_bonferroni_adjust(cand_pvals_c2w)

    # 11. Conditional §10 `dev_calib` confirmation check (ONLY if >= +1.0 pp ConvNeXt 2-way & no material degradation)
    eligible_cands = []
    for vid in [v["id"] for v in R_VARIANTS if v["id"] != "R0" and v["id"] in paired_vs_r0]:
        dc2w = float(paired_vs_r0[vid]["convnext_2way"]["mean"])
        dd2w = float(paired_vs_r0[vid]["dino_l12_gallery_2way"]["mean"])
        dpix = float(paired_vs_r0[vid]["pixel_residual_pearson_r"]["mean"])
        dssim = float(paired_vs_r0[vid]["ssim"]["mean"])
        if dc2w >= 0.01 and dd2w >= -0.005 and dpix >= -0.01 and dssim >= -0.01:
            eligible_cands.append((dc2w, vid))

    dev_calib_confirmation: dict[str, Any] = {"triggered": False, "eligible_candidates": [v for _, v in eligible_cands]}
    if eligible_cands and not args.smoke:
        eligible_cands.sort(reverse=True)
        best_vid = eligible_cands[0][1]
        best_spec = next(v for v in R_VARIANTS if v["id"] == best_vid)
        _log(f"§10 Triggered independent dev_calib confirmation for {best_vid} (dev_select Δc2w=+{eligible_cands[0][0]*100:.2f} pp)!")
        cal_eval_ids = cal_ids[:128]
        assert_zero_sealed_access(cal_eval_ids, sealed_sets)
        cal_gal_ids = cal_ids
        cal_gal_idx = [bank["id_to_idx"][i] for i in cal_gal_ids]
        gt_cal_dino_gal = bank["l12_global"][cal_gal_idx].float()
        gt_cal_rgb_eval = s71.load_gt_rgb_256(image_paths, cal_eval_ids)
        gt_cal_rgb_gal = s71.load_gt_rgb_256(image_paths, cal_gal_ids)
        gt_cal_cn_gal = cn_eval.encode_rgb_tensors(gt_cal_rgb_gal)
        del gt_cal_rgb_gal
        cal_kw = dict(
            unit_dir=unit_dir / "dev_calib_confirm", decoder=decoder, rae_base=rae_base,
            pos_mean_256=pos_mean_256, gt_rgb_eval=gt_cal_rgb_eval, mu_rgb=mu_rgb,
            gt_cn_eval=gt_cal_cn_gal[:128], gt_cn_gallery=gt_cal_cn_gal,
            gt_dino_gallery=gt_cal_dino_gal, mu_dino_tr=mu_l12_tr,
            eval_ids=cal_eval_ids, eval_gallery_indices=list(range(128)),
            grid_local_positions=list(range(min(12, 128))),
            seeds=seeds, strength=float(args.strength), cn_eval=cn_eval, device=device,
        )
        cal_r0_u, cal_cand_u = {}, {}
        for subj in subjects:
            subj_cal_ids = ho_meta["cal_ids_by_subj"][subj]
            pos_map = {iid: idx for idx, iid in enumerate(subj_cal_ids)}
            pick = [pos_map[iid] for iid in cal_eval_ids]
            pg_c = ho_st[f"cal_pred_g_first_{subj}"].float()[pick]
            ps_c = enforce_zero_spatial_mean(ho_st[f"cal_pred_s_first_{subj}"].float()[pick])
            z0, _, _ = build_stage78_latent(
                global_vec=pg_c, spatial_4x4=ps_c, pos_mean_256=pos_mean_256,
                global_variant="G0", spatial_variant="S0", U=U_pca, mu=mu_pca,
                per_dim_gain=per_dim_gain_first, global_scale=g_locked, spatial_scale=s_locked,
            )
            zc, _, _ = build_stage78_latent(
                global_vec=pg_c, spatial_4x4=ps_c, pos_mean_256=pos_mean_256,
                global_variant=best_spec["global_id"], spatial_variant=best_spec["spatial_id"],
                U=U_pca, mu=mu_pca, per_dim_gain=per_dim_gain_first,
                global_scale=g_locked, spatial_scale=s_locked,
            )
            cal_r0_u[subj] = _eval_or_load_unit_s78(
                unit_key=f"devcalib_R0_{subj}", unit_cfg={"split": "dev_calib", "v": "R0", "s": subj, "seeds": seeds},
                z_native=z0, **cal_kw,
            )
            cal_cand_u[subj] = _eval_or_load_unit_s78(
                unit_key=f"devcalib_{best_vid}_{subj}", unit_cfg={"split": "dev_calib", "v": best_vid, "s": subj, "seeds": seeds},
                z_native=zc, **cal_kw,
            )
        dev_calib_confirmation = {
            "triggered": True,
            "candidate_id": best_vid,
            "n_stimuli": 128,
            "R0": _agg_variant(cal_r0_u),
            "candidate": _agg_variant(cal_cand_u),
            "paired_vs_r0": paired_variant_bootstrap_comparison(
                {s: cal_cand_u[s]["per_image"] for s in subjects},
                {s: cal_r0_u[s]["per_image"] for s in subjects},
                boot_metrics, n_boot=4096, seed=20260787,
            ),
        }

    # 12. §12 Mandatory Visual Grids (Grid A, Grid B, Grid C) & Plots
    _log("§12 Rendering mandatory visual grids (Grid A, Grid B, Grid C) & Phase B/C plots...")
    ref_subj = subjects[0]
    gt_grid_u8 = (gt_rgb_eval[grid_local_pos].clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
    grid_row_labels = [
        f"Q{idx // max(1, n_grid // 4) + 1} #{idx+1:02d}\n{id_to_concept.get(eval_ids[p], '')[:14]}\nrk={strat['selected_mean_ranks'][p]:.0f}"
        for idx, p in enumerate(grid_local_pos)
    ]

    grid_paths: dict[str, str] = {}
    if not args.smoke:
        # Grid A — 24 stimuli x 10 columns
        col_a = [
            ("1. GT Image", gt_grid_u8),
            ("2. GT Oracle", o_units["O_G_S0"][ref_subj]["grid_rgb_u8_by_seed"][0]),
            ("3. S7.2 Locked", s72_units[ref_subj]["grid_rgb_u8_by_seed"][0]),
            ("4. R0 (Locked)", r_units["R0"][ref_subj]["grid_rgb_u8_by_seed"][0]),
            ("5. R1 (PCA256)", r_units["R1"][ref_subj]["grid_rgb_u8_by_seed"][0]),
            ("6. R2 (Shrink)", r_units["R2"][ref_subj]["grid_rgb_u8_by_seed"][0]),
            ("7. R3 (NormShr)", r_units["R3"][ref_subj]["grid_rgb_u8_by_seed"][0]),
            ("8. R4 (S1 3m)", r_units["R4"][ref_subj]["grid_rgb_u8_by_seed"][0]),
            ("9. R5 (S2 5m)", r_units["R5"][ref_subj]["grid_rgb_u8_by_seed"][0]),
            ("10. R6 (G3+S2)", r_units["R6"][ref_subj]["grid_rgb_u8_by_seed"][0]),
        ]
        rows_a = [[c[1][r] for c in col_a] for r in range(len(grid_local_pos))]
        lbls_a = [c[0] for c in col_a]
        p_a = out_dir / "grid_a_24_10col_sub01.jpg"
        p_a1 = out_dir / "grid_a_part1_q1q2_sub01.jpg"
        p_a2 = out_dir / "grid_a_part2_q3q4_sub01.jpg"
        _render_contact_grid(rows_a, grid_row_labels, lbls_a, p_a, tile=112, quality=88)
        _render_contact_grid(rows_a[:12], grid_row_labels[:12], lbls_a, p_a1, tile=128, quality=90)
        _render_contact_grid(rows_a[12:], grid_row_labels[12:], lbls_a, p_a2, tile=128, quality=90)
        grid_paths.update({"grid_a_all": str(p_a), "grid_a_part1": str(p_a1), "grid_a_part2": str(p_a2)})

        # Grid B — Spatial compression ceiling (24 stimuli x 7 columns)
        col_b = [
            ("1. GT Image", gt_grid_u8),
            ("2. GT G + S0", o_units["O_G_S0"][ref_subj]["grid_rgb_u8_by_seed"][0]),
            ("3. GT G + S1", o_units["O_G_S1"][ref_subj]["grid_rgb_u8_by_seed"][0]),
            ("4. GT G + S2", o_units["O_G_S2"][ref_subj]["grid_rgb_u8_by_seed"][0]),
            ("5. Zero G + S0", o_units["O_Z_S0"][ref_subj]["grid_rgb_u8_by_seed"][0]),
            ("6. Zero G + S1", o_units["O_Z_S1"][ref_subj]["grid_rgb_u8_by_seed"][0]),
            ("7. Zero G + S2", o_units["O_Z_S2"][ref_subj]["grid_rgb_u8_by_seed"][0]),
        ]
        rows_b = [[c[1][r] for c in col_b] for r in range(len(grid_local_pos))]
        lbls_b = [c[0] for c in col_b]
        p_b = out_dir / "grid_b_spatial_ceiling_sub01.jpg"
        p_b1 = out_dir / "grid_b_part1_q1q2_sub01.jpg"
        p_b2 = out_dir / "grid_b_part2_q3q4_sub01.jpg"
        _render_contact_grid(rows_b, grid_row_labels, lbls_b, p_b, tile=120, quality=88)
        _render_contact_grid(rows_b[:12], grid_row_labels[:12], lbls_b, p_b1, tile=132, quality=90)
        _render_contact_grid(rows_b[12:], grid_row_labels[12:], lbls_b, p_b2, tile=132, quality=90)
        grid_paths.update({"grid_b_all": str(p_b), "grid_b_part1": str(p_b1), "grid_b_part2": str(p_b2)})

        # Grid C — Seed stability comparing R0 vs R6 over all 3 seeds on the exact same 12 stimuli as Stage 7.7
        if len(seeds) >= 3:
            pick12 = [i for q in range(4) for i in range(q * (n_grid // 4), q * (n_grid // 4) + min(3, n_grid // 4))]
            lbls_c = ["GT", "R0 s0", "R0 s1", "R0 s2", "R6 s0", "R6 s1", "R6 s2"]
            rows_c = [
                [
                    gt_grid_u8[r],
                    r_units["R0"][ref_subj]["grid_rgb_u8_by_seed"][0][r],
                    r_units["R0"][ref_subj]["grid_rgb_u8_by_seed"][1][r],
                    r_units["R0"][ref_subj]["grid_rgb_u8_by_seed"][2][r],
                    r_units["R6"][ref_subj]["grid_rgb_u8_by_seed"][0][r],
                    r_units["R6"][ref_subj]["grid_rgb_u8_by_seed"][1][r],
                    r_units["R6"][ref_subj]["grid_rgb_u8_by_seed"][2][r],
                ]
                for r in pick12
            ]
            p_c = out_dir / "grid_c_3seed_r0_vs_r6_sub01.jpg"
            _render_contact_grid(rows_c, [grid_row_labels[r] for r in pick12], lbls_c, p_c, tile=128, quality=90)
            grid_paths["grid_c_3seed"] = str(p_c)

    fig_pca = out_dir / "fig_pca_band_alignment_and_gains.png"
    fig_dct = out_dir / "fig_spatial_dct_energy.png"
    fig_rec = out_dir / "fig_reconstruction_variants.png"
    _plot_pca_bands_and_gains(
        shrink_first, shrink_avg,
        native_global_audit["first"]["G0"]["macro"], native_global_audit["avg"]["G0"]["macro"],
        fig_pca,
    )
    _plot_spatial_dct_energy(gt_s_e4_frac, pred_s_e4_frac, fig_dct)
    _plot_reconstruction_variants(
        {k: v["macro"] for k, v in r_agg.items()},
        {k: v["macro"] for k, v in o_agg.items()},
        s72_agg["macro"],
        paired_vs_r0,
        fig_rec,
    )

    wall = time.time() - t0
    decoded_imgs = sum(decoder.images_by_strength.values())
    decode_secs = sum(decoder.seconds_by_strength.values())
    ips = decoded_imgs / max(decode_secs, 1e-6)
    # Full Phase C unique images = (7 R + 1 S72) * 3 subj * 3 seeds * 128 + 6 oracles * 3 seeds * 128 = 11,520
    full_unique_imgs = 8 * 3 * 3 * 128 + 6 * 3 * 128
    est_full_mins = (full_unique_imgs / max(ips, 1e-3)) / 60.0 if ips > 0 else 0.0

    report = {
        "schema": "stage7_8_phase_bc_spectral_reconstruction_v1",
        "smoke": bool(args.smoke),
        "zero_neural_training": True,
        "zero_sealed_access": True,
        "wall_seconds": round(wall, 2),
        "decoder_throughput": {
            "images_decoded_this_run": int(decoded_imgs),
            "decode_seconds_this_run": round(decode_secs, 2),
            "images_per_sec": round(ips, 2),
            "full_run_unique_images": int(full_unique_imgs),
            "est_full_decode_minutes": round(est_full_mins, 1),
        },
        "pca_basis_audit": {
            "n_train_fit": pca_basis["n_train_fit"],
            "orthonormality_max_err": pca_basis["orthonormality_max_err"],
            "roundtrip_max_abs_err": rt_err,
            "train_fit_mean_l2_norm": pca_basis["train_fit_mean_l2_norm"],
            "max_abs_diff_vs_saved_mu_l12_tr": mu_diff_vs_saved,
        },
        "six_band_shrinkage_first": {k: v for k, v in shrink_first.items() if k != "per_dim_gain"},
        "six_band_shrinkage_avg": {k: v for k, v in shrink_avg.items() if k != "per_dim_gain"},
        "native_global_latent_audit": native_global_audit,
        "spatial_dct_mask_audit": spatial_mask_audit,
        "spatial_dct_energy_4x4": {
            "gt_energy_frac_4x4": gt_s_e4_frac.tolist(),
            "pred_first_energy_frac_4x4": pred_s_e4_frac.tolist(),
        },
        "r0_reproduction_gate": r0_gate,
        "stage72_locked_ref": s72_agg,
        "reconstruction_variants": r_agg,
        "oracle_controls": o_agg,
        "paired_vs_r0": paired_vs_r0,
        "holm_bonferroni_c2w_pvals": holm_r,
        "dev_calib_confirmation": dev_calib_confirmation,
        "visual_grids": grid_paths,
        "figures": {
            "pca_bands_and_gains": str(fig_pca),
            "spatial_dct_energy": str(fig_dct),
            "reconstruction_variants": str(fig_rec),
        },
    }
    report_path = out_dir / "phase_bc_spectral_reconstruction.json"
    write_json(report_path, _json_safe(report))
    _log(
        f"Phase B/C {'SMOKE' if args.smoke else 'FULL'} COMPLETE in {wall:.1f}s "
        f"(decoded={decoded_imgs} imgs @ {ips:.2f} img/s; est_full={est_full_mins:.1f} min) -> {report_path}"
    )


if __name__ == "__main__":
    main()
