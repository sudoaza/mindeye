#!/usr/bin/env python3
"""Stage 7.7 Phase B — Frozen Decoder Conditioning Audit (read-only, zero training, zero sealed access).

Uses ONLY persisted dev_representations predictions (no UBM inference), Stage 7.2 locked mapper
(for the Stage 7.2 visual/metric reference column), and the frozen DiT-DH-XL + Base RAE decoder.

Executes:
  - §7  Stratified 128-stimulus dev_select cohort + 24 visual-grid stimuli (4 retrieval quartiles)
  - §8  Experiment B1 (9 amplitude/clipping variants B1-00..B1-08)
  - §9  Experiment B2 (controlled oracle degradation B2-00..B2-10 incl. isotropic & cov-matched)
  - §10 Experiment B3 (predicted vs oracle component substitution B3-00..B3-05, deduplicated)
  - §11 Mandatory 24-stimulus 10-column visual inspection grids & 3-seed stability grids

Supports `--smoke` for fast dev-only verification + runtime/cost estimation, and resumable
digest-hashed per-unit checkpoints with zero duplicate decoding operations.
"""

from __future__ import annotations

import os as _os

for _k, _v in (("OPENBLAS_NUM_THREADS", "1"), ("OMP_NUM_THREADS", "8"), ("MKL_NUM_THREADS", "8")):
    _os.environ.setdefault(_k, _v)

import argparse
import gc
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
import torch.nn.functional as F
from PIL import Image, ImageDraw
from safetensors.torch import load_file as load_safetensors_pt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_stage7_05_feasibility as s705  # noqa: E402
import run_stage7_1_unified_base as s71  # noqa: E402
import run_stage7_3 as s73  # noqa: E402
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
from mindseye.stage7_targets import decompose_dino_patches, enforce_zero_spatial_mean  # noqa: E402
from mindseye.stage7_7_diagnostics import (  # noqa: E402
    B1_VARIANTS,
    B2_FIXED_VARIANTS,
    B3_VARIANTS,
    STAGE7_7_PHASE_B_SEEDS,
    STAGE7_7_PHASE_B_STRENGTH,
    STAGE7_7_PHASE_B_SUBJECTS,
    aggregate_subject_reps,
    assert_zero_sealed_access,
    build_subject_stimulus_index,
    clip_spatial_norm,
    corrupt_angular_orthogonal,
    holm_bonferroni_adjust,
    paired_variant_bootstrap_comparison,
    sample_correlated_residual_noise,
    select_stratified_dev_select_subset,
    verify_dev_representations_manifest,
)


def _log(msg: str) -> None:
    print(f"[Stage7.7-B] {msg}", flush=True)


def _collect_sealed_id_sets(workspace_root: Path) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for name, path, key in [
        ("sealed_512c", workspace_root / "stage7_6" / "run" / "sealed_512c_manifest.json", "sealed_512c_ids"),
        ("sealed_512d", workspace_root / "stage7_6b_repair" / "run" / "sealed_512d_manifest.json", "sealed_512d_ids"),
        ("sealed_512b", workspace_root / "stage7_5_mlp_mapper" / "run" / "sealed_512b_manifest.json", "sealed_512b_ids"),
    ]:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if key in data:
                found[name] = [str(i) for i in data[key]]
    return found


@torch.inference_mode()
def _encode_rgb_to_dino_l12_global(
    rae_base: RecoveryRAE,
    rgb_01: torch.Tensor,
    pos_mean_256: torch.Tensor,
    device: torch.device,
    batch_size: int = 32,
) -> torch.Tensor:
    """Encode `[N, 3, 256, 256]` RGB in [0, 1] -> native `DINO_L12` global `[N, 768]` CPU float32."""
    outs: list[torch.Tensor] = []
    pos_dev = pos_mean_256.to(device=device, dtype=torch.float32)
    for start in range(0, len(rgb_01), int(batch_size)):
        x = rgb_01[start : start + int(batch_size)].to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
        z = rae_base._encode_rgb(x).float()  # [B, 768, 16, 16]
        b, c, h, w = z.shape
        patches = z.view(b, c, h * w).transpose(1, 2).contiguous()  # [B, 256, 768]
        g, _ = decompose_dino_patches(patches, pos_dev)
        outs.append(g.float().cpu())
    return torch.cat(outs, dim=0)


def _gallery_retrieval_and_hubness(
    gen_emb: torch.Tensor,
    gallery_emb: torch.Tensor,
    eval_gallery_indices: Sequence[int],
    center_mean: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Compute target cosine, full-gallery (n=1,144) retrieval ranks & output hubness."""
    g = gen_emb.detach().float().cpu()
    gal = gallery_emb.detach().float().cpu()
    if center_mean is not None:
        mu = center_mean.detach().float().cpu()[None, :]
        g = g - mu
        gal = gal - mu
    gu = F.normalize(g, dim=1, eps=1e-8)
    galu = F.normalize(gal, dim=1, eps=1e-8)
    sim = (gu @ galu.T).numpy().astype(np.float64)  # [N_eval, N_gal]
    ev_idx = np.asarray(eval_gallery_indices, dtype=np.int64)
    target_sim = sim[np.arange(len(ev_idx)), ev_idx]
    ranks = 1 + np.sum(sim > target_sim[:, None], axis=1)
    n_gal = sim.shape[1]
    n_wins = np.sum(target_sim[:, None] > sim, axis=1) + 0.5 * (np.sum(target_sim[:, None] == sim, axis=1) - 1.0)
    two_way = n_wins / float(max(n_gal - 1, 1))

    top1_nn = np.argmax(sim, axis=1)
    uniq, cnts = np.unique(top1_nn, return_counts=True)
    max_hub_count = int(cnts.max()) if len(cnts) > 0 else 0
    return {
        "target_cos_arr": target_sim,
        "rank_arr": ranks.astype(np.float64),
        "gallery_2way_arr": two_way,
        "target_cos_mean": float(np.mean(target_sim)),
        "median_rank": float(np.median(ranks)),
        "mean_rank": float(np.mean(ranks)),
        "top1": float(np.mean(ranks <= 1)),
        "top5": float(np.mean(ranks <= 5)),
        "top10": float(np.mean(ranks <= 10)),
        "gallery_2way_mean": float(np.mean(two_way)),
        "unique_top1_neighbors": int(len(uniq)),
        "max_hub_count": max_hub_count,
        "max_hub_freq": float(max_hub_count / max(len(ev_idx), 1)),
    }


def _json_safe(obj: Any) -> Any:
    """Convert non-finite floats (NaN/Inf, e.g. 1-seed smoke across-seed metric) to None."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, Mapping):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def _across_seed_consistency(embs_by_seed: Sequence[torch.Tensor]) -> tuple[float | None, np.ndarray]:
    """Mean pairwise cosine across seeds for each stimulus (`[S, N, D]` -> scalar, `[N]`)."""
    if len(embs_by_seed) < 2:
        n = int(embs_by_seed[0].shape[0])
        return None, np.full(n, np.nan, dtype=np.float64)
    normed = [F.normalize(e.detach().float().cpu(), dim=1, eps=1e-8) for e in embs_by_seed]
    pairs = []
    for i in range(len(normed)):
        for j in range(i + 1, len(normed)):
            pairs.append((normed[i] * normed[j]).sum(dim=1).numpy().astype(np.float64))
    per_stim = np.mean(np.stack(pairs, axis=0), axis=0)
    return float(np.mean(per_stim)), per_stim


def _eval_or_load_unit(
    *,
    unit_key: str,
    unit_cfg: Mapping[str, Any],
    unit_dir: Path,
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
    """Decode (with exact matched seeds) and score a single unit, or load verified digest cache."""
    unit_dir.mkdir(parents=True, exist_ok=True)
    cfg_hash = config_digest(dict(unit_cfg))
    cache_path = unit_dir / f"{unit_key}.pt"
    if cache_path.is_file():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if cached.get("cfg_hash") == cfg_hash:
            return cached

    t0 = time.time()
    seed_summaries: list[dict[str, float]] = []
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
        "grid_rgb_u8_by_seed": torch.stack(grid_rgb_u8_by_seed, dim=0),  # [n_seeds, n_grid, 3, 256, 256]
    }
    with atomic_path(cache_path) as tmp:
        torch.save(payload, tmp)
    return payload


def _tensor_u8_to_pil(t_chw: torch.Tensor, tile: int) -> Image.Image:
    arr = t_chw.permute(1, 2, 0).contiguous().cpu().numpy()
    if arr.dtype != np.uint8:
        arr = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    if img.size != (tile, tile):
        img = img.resize((tile, tile), Image.BICUBIC)
    return img


def _render_contact_grid(
    rows_imgs: Sequence[Sequence[torch.Tensor]],
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    out_path: Path,
    *,
    tile: int = 128,
    quality: int = 90,
) -> None:
    """Render crisp labeled RGB contact sheet as JPEG."""
    n_rows = len(rows_imgs)
    n_cols = len(col_labels)
    pad = 4
    left_w = 136
    top_h = 34
    w = left_w + n_cols * (tile + pad) + pad
    h = top_h + n_rows * (tile + pad) + pad
    canvas = Image.new("RGB", (w, h), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)

    for c, lbl in enumerate(col_labels):
        x0 = left_w + pad + c * (tile + pad)
        draw.text((x0 + 2, 6), lbl, fill=(15, 15, 15))

    for r, (r_imgs, r_lbl) in enumerate(zip(rows_imgs, row_labels)):
        y0 = top_h + pad + r * (tile + pad)
        draw.text((6, y0 + tile // 2 - 12), r_lbl, fill=(20, 20, 20))
        for c, t_img in enumerate(r_imgs):
            x0 = left_w + pad + c * (tile + pad)
            canvas.paste(_tensor_u8_to_pil(t_img, tile), (x0, y0))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=int(quality), optimize=True)


def _plot_phase_b_curves(
    b1_macro: Mapping[str, Any],
    b2_macro: Mapping[str, Any],
    b3_macro: Mapping[str, Any],
    s72_macro: Mapping[str, Any],
    out_path: Path,
) -> None:
    """Summary figure: B1 calibration variants, B2 oracle degradation curve, B3 substitution."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6), dpi=160)

    # Panel 1: B1 variants ConvNeXt 2-way & SSIM
    ax = axes[0]
    b1_ids = [v["id"] for v in B1_VARIANTS if v["id"] in b1_macro]
    xs = np.arange(len(b1_ids))
    c2ws = [b1_macro[i]["convnext_2way"] * 100.0 for i in b1_ids]
    cols = ["#1b9e77" if i != "B1-00" else "#386cb0" for i in b1_ids]
    ax.bar(xs, c2ws, color=cols, alpha=0.88)
    ax.axhline(b1_macro["B1-00"]["convnext_2way"] * 100.0, color="#386cb0", linestyle="--", linewidth=1.2, label="B1-00 locked")
    if s72_macro:
        ax.axhline(s72_macro["convnext_2way"] * 100.0, color="#d95f02", linestyle=":", linewidth=1.4, label="Stage 7.2 locked")
    ax.set_xticks(xs)
    ax.set_xticklabels(b1_ids, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("ConvNeXt 2-Way (%)", fontsize=9)
    ax.set_title("Exp B1: Amplitude & Clipping", fontsize=10, fontweight="bold")
    ax.set_ylim(max(45.0, min(c2ws) - 3.0), min(100.0, max(c2ws) + 4.0))
    ax.legend(fontsize=7.5)
    ax.grid(axis="y", alpha=0.3)

    # Panel 2: B2 controlled oracle degradation curve (symmetric cosine points + B2-05, B2-09, B2-10, B1-00)
    ax = axes[1]
    sym_pts = [
        (0.00, "B2-06"), (0.06, "B2-05"), (0.10, "B2-04"),
        (0.15, "B2-03"), (0.25, "B2-02"), (0.50, "B2-01"), (1.00, "B2-00"),
    ]
    px = [c for c, k in sym_pts if k in b2_macro]
    py = [b2_macro[k]["convnext_2way"] * 100.0 for _, k in sym_pts if k in b2_macro]
    ax.plot(px, py, "-o", color="#7570b3", linewidth=2.0, markersize=5.5, label="GT-norm synthetic (B2-00..06)")
    if "B2-09" in b2_macro:
        ax.scatter([0.07], [b2_macro["B2-09"]["convnext_2way"] * 100.0], color="#e7298a", s=70, zorder=5, marker="D", label="B2-09 Emp. Isotropic")
    if "B2-10" in b2_macro:
        ax.scatter([0.07], [b2_macro["B2-10"]["convnext_2way"] * 100.0], color="#d95f02", s=70, zorder=5, marker="^", label="B2-10 Emp. Cov-Matched")
    ax.scatter([0.07], [b1_macro["B1-00"]["convnext_2way"] * 100.0], color="#1b9e77", s=85, zorder=6, marker="*", label="Real EEG (B1-00)")
    for y_ref in (60, 65, 70, 75):
        ax.axhline(y_ref, color="gray", linestyle=":", linewidth=0.7, alpha=0.5)
    ax.set_xlabel("Target Cosine (Global / Spatial)", fontsize=9)
    ax.set_ylabel("ConvNeXt 2-Way (%)", fontsize=9)
    ax.set_title("Exp B2: Controlled Oracle Degradation", fontsize=10, fontweight="bold")
    ax.set_ylim(45.0, 102.0)
    ax.legend(fontsize=7.2, loc="lower right")
    ax.grid(True, alpha=0.3)

    # Panel 3: B3 component substitution
    ax = axes[2]
    b3_ids = [v["id"] for v in B3_VARIANTS if v["id"] in b3_macro]
    b3_lbls = ["Pred+Pred", "GT G+Pred S", "Pred G+GT S", "GT+GT", "GT G+Zero", "Zero+GT S"][: len(b3_ids)]
    xs3 = np.arange(len(b3_ids))
    y3 = [b3_macro[i]["convnext_2way"] * 100.0 for i in b3_ids]
    ax.bar(xs3, y3, color=["#386cb0", "#1b9e77", "#e7298a", "#7570b3", "#66a61e", "#e6ab02"][: len(b3_ids)], alpha=0.88)
    ax.set_xticks(xs3)
    ax.set_xticklabels(b3_lbls, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("ConvNeXt 2-Way (%)", fontsize=9)
    ax.set_title("Exp B3: Oracle Component Substitution", fontsize=10, fontweight="bold")
    ax.set_ylim(45.0, 102.0)
    for xi, yi in zip(xs3, y3):
        ax.text(xi, yi + 1.0, f"{yi:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Stage 7.7 Phase B — Frozen DiT-DH-XL + Base RAE Conditioning Audit (128 dev_select, 3 subj × 3 seeds)", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    p = argparse.ArgumentParser(description="Stage 7.7 Phase B — Frozen Decoder Conditioning Audit")
    p.add_argument("--repr-dir", type=Path, default=Path("/workspace/things-eeg2/stage7_6b_repair/dev_representations"))
    p.add_argument("--repair-report", type=Path, default=Path("/workspace/things-eeg2/stage7_6b_repair/run/stage7_6b_repair_report.json"))
    p.add_argument("--s72-dir", type=Path, default=s73.DEFAULT_S72_DIR)
    p.add_argument("--s70-dir", type=Path, default=s71.DEFAULT_S70_DIR)
    p.add_argument("--neuro-cache-dir", type=Path, default=s71.DEFAULT_NEURO_DIR)
    p.add_argument("--cache-tag", type=str, default=s71.DEFAULT_CACHE_TAG)
    p.add_argument("--sub01-s5-neuro-cache-json", type=Path, default=s71.DEFAULT_SUB01_S5_JSON)
    p.add_argument("--things-root", type=Path, default=s71.DEFAULT_THINGS_ROOT)
    p.add_argument("--dit-cache-dir", type=Path, default=s71.DEFAULT_DIT_CACHE_DIR)
    p.add_argument("--dit-subpath", type=str, default=s71.DEFAULT_DIT_SUBPATH)
    p.add_argument("--split-seed", type=int, default=20260501)
    p.add_argument("--k-per-electrode", type=int, default=32)
    p.add_argument("--subjects", type=str, nargs="+", default=list(STAGE7_7_PHASE_B_SUBJECTS))
    p.add_argument("--seeds", type=int, nargs="+", default=list(STAGE7_7_PHASE_B_SEEDS))
    p.add_argument("--strength", type=float, default=STAGE7_7_PHASE_B_STRENGTH)
    p.add_argument("--n-stimuli", type=int, default=128)
    p.add_argument("--n-grid", type=int, default=24)
    p.add_argument("--smoke", action="store_true", help="Fast dev-only smoke test (16 stim, 1 subj, 1 seed) + full runtime/cost estimate")
    p.add_argument("--output-dir", type=Path, default=Path("/workspace/things-eeg2/stage7_7/phase_b"))
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir) / ("smoke" if args.smoke else "run")
    unit_dir = out_dir / "units"
    out_dir.mkdir(parents=True, exist_ok=True)
    workspace_root = args.repr_dir.parent.parent

    subjects = [args.subjects[0]] if args.smoke else list(args.subjects)
    seeds = [int(args.seeds[0])] if args.smoke else [int(s) for s in args.seeds]
    n_stim = 16 if args.smoke else int(args.n_stimuli)
    n_grid = 8 if args.smoke else int(args.n_grid)

    _log(f"Starting Phase B ({'SMOKE' if args.smoke else 'FULL'}) | device={device} subj={subjects} seeds={seeds} n_stim={n_stim} s={args.strength}")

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

    gt_l12_gal = st_tgt["gt_dino_l12_global"].float()  # [1144, 768]
    gt_s12_gal = enforce_zero_spatial_mean(st_tgt["gt_dino_l12_spatial_4x4"].float())  # [1144, 16, 768]
    mu_l12_tr = st_tgt["train_fit_mean_dino_l12"].float()  # [768]

    # Load exact locked calibration values from stage7_6b_repair_report.json
    repair_report_path = args.repair_report
    if not repair_report_path.is_file():
        repair_report_path = ROOT / "docs" / "assets" / "stage7_6b_repair" / "stage7_6b_repair_report.json"
    repair_report = json.loads(repair_report_path.read_text(encoding="utf-8"))
    cal_ho = repair_report["calibration_holdout"]
    g_unc = float(cal_ho["g_scale_uncapped"])
    s_unc = float(cal_ho["s_scale_uncapped"])
    g_locked = float(cal_ho["g_scale"])
    s_locked = float(cal_ho["s_scale"])
    _log(f"Exact locked calibration: g_unc={g_unc:.6f} g_locked={g_locked:.6f} s_unc={s_unc:.6f} s_locked={s_locked:.6f}")

    # Load train_fit bank for train_fit-only GT spatial P95 norm threshold & pos_mean
    canon = reconstruct_canonical_stage71_splits(
        sub01_s5_neuro_cache_json=args.sub01_s5_neuro_cache_json, split_seed=int(args.split_seed)
    )
    tr_ids = list(canon["train_fit_ids"])
    bank = load_stage71_base_bank(
        Path(args.s72_dir) / "base_bank" / "base_bank_manifest.json",
        load_l02=False, load_l06=False, load_l12=True, load_native_cohort=False,
    )
    tr_idx = [bank["id_to_idx"][i] for i in tr_ids if i in bank["id_to_idx"]]
    gt_s12_tr = enforce_zero_spatial_mean(bank["l12_spatial_4x4"][tr_idx].float())
    tr_s_norms = gt_s12_tr.flatten(1).norm(dim=1).numpy()
    spatial_p95_thr = float(np.percentile(tr_s_norms, 95))
    pos_mean_256 = bank["l12_train_position_mean"].float()
    _log(f"train_fit GT spatial P95 norm threshold = {spatial_p95_thr:.4f} (n_train={len(tr_idx)})")

    # Stage 7.2 locked mapper (CPU) for exact Stage 7.2 locked reference column
    s72_run_dir = Path(args.s72_dir) / "run"
    mapper_72 = GlobalToSpatialBaseMapper.load(s72_run_dir / "phase_d" / "mapper")
    r_amp_72 = mapper_72.metadata["amplitude_calibration"]
    s72_g_scale = float(s73.LOCKED_G_FRAC) * float(r_amp_72["global_scale_uncapped"])
    s72_s_scale = float(s73.LOCKED_S_FRAC) * float(r_amp_72["spatial_scale_uncapped"])

    # Extract first-trial predictions for the target subjects
    pred_g_by_subj: dict[str, torch.Tensor] = {}
    pred_s_by_subj: dict[str, torch.Tensor] = {}
    pred72_l06_by_subj: dict[str, torch.Tensor] = {}
    for subj in list(STAGE7_7_PHASE_B_SUBJECTS):
        idx_s = subj_index[subj]
        g_all = st_76["pred_dino_l12"][idx_s["row_indices"]].float().numpy()
        s_all = st_76["pred_dino_l12_spatial_4x4"][idx_s["row_indices"]].float().numpy()
        l06_all = st_72["pred_dino_l06"][idx_s["row_indices"]].float().numpy()
        pred_g_by_subj[subj] = torch.from_numpy(aggregate_subject_reps(g_all, idx_s, mode="first"))
        pred_s_by_subj[subj] = enforce_zero_spatial_mean(
            torch.from_numpy(aggregate_subject_reps(s_all, idx_s, mode="first"))
        )
        pred72_l06_by_subj[subj] = torch.from_numpy(aggregate_subject_reps(l06_all, idx_s, mode="first"))

    # §7 Stratified selection BEFORE any decoding (always stratify using all 3 canonical subjects)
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
    non_eval_gal_idx = [i for i in range(len(sel_ids)) if i not in set(eval_gal_idx)]
    _log(
        f"§7 Selected {len(eval_ids)} stratified stimuli (digest={strat['selected_ids_digest'][:12]}) "
        f"& {len(grid_local_pos)} visual-grid stimuli; non-eval residual pool={len(non_eval_gal_idx)}"
    )

    # Load image paths, GT RGB, train_fit mean RGB, ConvNeXt gallery, frozen DiT-DH-XL + Base RAE
    s705_args = argparse.Namespace(
        s70_dir=args.s70_dir, neuro_cache_dir=args.neuro_cache_dir, cache_tag=args.cache_tag,
        sub01_s5_neuro_cache_json=args.sub01_s5_neuro_cache_json, things_root=args.things_root,
        split_seed=args.split_seed, k_per_electrode=args.k_per_electrode,
    )
    _, image_paths, _, _ = s705._load_subject_splits_and_ubm_designs(s705_args, all_subjects, device)
    id_to_concept = {iid: Path(p_str).parent.name for iid, p_str in image_paths.items()}

    mu_rgb, _ = compute_or_load_train_mean_rgb(
        tr_ids,
        image_paths,
        Path(args.s72_dir) / "base_bank",
        split_digest=digest({"train": canon["train_fit_ids"], "select": canon["dev_select_ids"], "calib": canon["dev_calib_ids"]}),
    )
    gt_rgb_eval = s71.load_gt_rgb_256(image_paths, eval_ids)

    cn_eval = ConvNeXtEvaluator(device=device)
    cn_gal_cache = out_dir.parent / "dev_select_gt_convnext_1144.pt"
    if cn_gal_cache.is_file():
        gt_cn_gal = torch.load(cn_gal_cache, map_location="cpu", weights_only=False)
    else:
        _log("Encoding full dev_select gallery (1,144 RGB) with frozen ConvNeXt-Base once...")
        gt_rgb_gal = s71.load_gt_rgb_256(image_paths, sel_ids)
        gt_cn_gal = cn_eval.encode_rgb_tensors(gt_rgb_gal)
        with atomic_path(cn_gal_cache) as tmp:
            torch.save(gt_cn_gal, tmp)
        del gt_rgb_gal
    gt_cn_eval = gt_cn_gal[eval_gal_idx]

    rae_base = RecoveryRAE("base", device=str(device)).load()
    dit, stat, _ = load_rae_base_dit_and_stats(args.dit_cache_dir, device=device, dit_subpath=args.dit_subpath)
    freeze_module(dit)
    if getattr(rae_base, "model", None) is not None:
        freeze_module(rae_base.model)
    dit.eval()
    compat = verify_base_rae_dit_compatibility(rae_base, stat, gt_rgb_eval[:8], device=device)
    decoder = s71.BaseDecoder(rae_base, dit, stat, bool(compat["rae_already_dit_normalized"]), device)
    _log(f"Frozen DiT-DH-XL + Base RAE loaded (rae_already_dit_normalized={compat['rae_already_dit_normalized']})")

    gt_g_eval = gt_l12_gal[eval_gal_idx]
    gt_s_eval = gt_s12_gal[eval_gal_idx]
    zeros_g_eval = torch.zeros_like(gt_g_eval)
    zeros_s_eval = torch.zeros_like(gt_s_eval)

    common_kw = dict(
        unit_dir=unit_dir, decoder=decoder, rae_base=rae_base, pos_mean_256=pos_mean_256,
        gt_rgb_eval=gt_rgb_eval, mu_rgb=mu_rgb, gt_cn_eval=gt_cn_eval,
        gt_cn_gallery=gt_cn_gal, gt_dino_gallery=gt_l12_gal, mu_dino_tr=mu_l12_tr,
        eval_ids=eval_ids, eval_gallery_indices=eval_gal_idx, grid_local_positions=grid_local_pos,
        seeds=seeds, strength=float(args.strength), cn_eval=cn_eval, device=device,
    )

    # Helper to build exact latent & run unit
    def _run_unit(unit_key: str, cfg: Mapping[str, Any], z: torch.Tensor) -> dict[str, Any]:
        res = _eval_or_load_unit(unit_key=unit_key, unit_cfg=cfg, z_native=z, **common_kw)
        sm = res["summary"]
        sc_txt = f"{sm['across_seed_cn_cos']:.4f}" if sm.get("across_seed_cn_cos") is not None else "n/a"
        _log(
            f"  [{unit_key:<22}] c2w={sm['convnext_2way']*100:5.2f}% cn_cos={sm['convnext_cos']:.4f} "
            f"pix={sm['pixel_residual_pearson_r']:.4f} ssim={sm['ssim']:.4f} "
            f"d12_cos={sm['dino_l12_target_cos']:.4f} d12_rk={sm['dino_l12_median_rank']:5.1f} "
            f"seed_cn={sc_txt} ({sm['wall_seconds']:.1f}s)"
        )
        return res

    # Select subset of variants in smoke mode to verify all pathways quickly & accurately time per-unit speed
    b1_specs = [v for v in B1_VARIANTS if (not args.smoke or v["id"] in ("B1-00", "B1-02", "B1-06"))]
    b2_specs = [v for v in B2_FIXED_VARIANTS if (not args.smoke or v["id"] in ("B2-00", "B2-05", "B2-09", "B2-10"))]
    b3_specs = [v for v in B3_VARIANTS if (not args.smoke or v["id"] in ("B3-00", "B3-01", "B3-02", "B3-03"))]

    # ------------------------------------------------------------------
    # Stage 7.2 locked reference on the same 128 stimuli (for direct comparison + Grid Col 3)
    # ------------------------------------------------------------------
    _log("Running Stage 7.2 locked reference on stratified dev_select subset...")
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

    # ------------------------------------------------------------------
    # §8. Experiment B1 — Global and spatial amplitude calibration (9 variants)
    # ------------------------------------------------------------------
    _log("§8 Running Experiment B1 (amplitude calibration & spatial P95 clipping)...")
    b1_units: dict[str, dict[str, dict[str, Any]]] = {}
    for spec in b1_specs:
        vid = spec["id"]
        b1_units[vid] = {}
        g_sc = float(spec["g_frac"]) * g_unc
        s_sc = float(spec["s_frac"]) * s_unc
        for subj in subjects:
            pg = pred_g_by_subj[subj][eval_gal_idx]
            ps = pred_s_by_subj[subj][eval_gal_idx]
            if spec["clip_spatial_p"] is not None:
                # Clip direction-preservingly in post-scaled native spatial residual space against train_fit GT P95
                ps_scaled = clip_spatial_norm(ps * s_sc, spatial_p95_thr)
                z = reconstruct_native_base_latent(pg, ps_scaled, pos_mean_256, global_scale=g_sc, spatial_scale=1.0)
            else:
                z = reconstruct_native_base_latent(pg, ps, pos_mean_256, global_scale=g_sc, spatial_scale=s_sc)
            b1_units[vid][subj] = _run_unit(
                f"{vid}_{subj}",
                {
                    "variant": vid, "subject": subj, "g_sc": g_sc, "s_sc": s_sc,
                    "clip_p95": spatial_p95_thr if spec["clip_spatial_p"] else None,
                    "ids_digest": strat["selected_ids_digest"], "seeds": seeds, "strength": args.strength,
                },
                z,
            )

    # ------------------------------------------------------------------
    # §9. Experiment B2 — Controlled oracle degradation (B2-00..B2-10)
    # ------------------------------------------------------------------
    _log("§9 Running Experiment B2 (controlled oracle degradation & empirical matched controls)...")
    b2_units: dict[str, dict[str, dict[str, Any]]] = {}
    b2_verification: dict[str, Any] = {}

    for spec in b2_specs:
        vid = spec["id"]
        mode = spec["mode"]
        b2_units[vid] = {}

        if mode == "gt_norm":
            # Subject-independent! Decoded ONCE (3 seeds x 128) and shared across all subjects.
            gen = torch.Generator().manual_seed(20260770 + int(vid.split("-")[1]))
            g_cor = corrupt_angular_orthogonal(gt_g_eval, float(spec["g_cos"]), target_norm=None, generator=gen, zero_spatial_mean=False)
            s_cor = corrupt_angular_orthogonal(gt_s_eval, float(spec["s_cos"]), target_norm=None, generator=gen, zero_spatial_mean=True)
            z = reconstruct_native_base_latent(g_cor, s_cor, pos_mean_256, global_scale=1.0, spatial_scale=1.0)

            # Numerical verification of achieved cosine & norm
            ach_g_cos = float(F.cosine_similarity(g_cor, gt_g_eval, dim=1, eps=1e-8).mean().item())
            ach_s_cos = float(F.cosine_similarity(s_cor.flatten(1), gt_s_eval.flatten(1), dim=1, eps=1e-8).mean().item())
            ach_g_norm_ratio = float((g_cor.norm(dim=1) / gt_g_eval.norm(dim=1).clamp_min(1e-8)).mean().item())
            ach_s_norm_ratio = float((s_cor.flatten(1).norm(dim=1) / gt_s_eval.flatten(1).norm(dim=1).clamp_min(1e-8)).mean().item())
            ach_s_zm_max = float(s_cor.mean(dim=1).abs().max().item())
            b2_verification[vid] = {
                "target_g_cos": float(spec["g_cos"]), "achieved_g_cos": ach_g_cos,
                "target_s_cos": float(spec["s_cos"]), "achieved_s_cos": ach_s_cos,
                "achieved_g_norm_ratio_to_gt": ach_g_norm_ratio,
                "achieved_s_norm_ratio_to_gt": ach_s_norm_ratio,
                "achieved_s_zero_mean_max_abs": ach_s_zm_max,
            }

            shared_unit = _run_unit(
                f"{vid}_shared",
                {
                    "variant": vid, "g_cos": spec["g_cos"], "s_cos": spec["s_cos"],
                    "ids_digest": strat["selected_ids_digest"], "seeds": seeds, "strength": args.strength,
                },
                z,
            )
            for subj in subjects:
                b2_units[vid][subj] = shared_unit

        else:
            # B2-09 (isotropic) & B2-10 (covariance-shaped from non-eval 1,016 calibration residuals)
            b2_verification[vid] = {}
            for s_i, subj in enumerate(subjects):
                pg_eval = pred_g_by_subj[subj][eval_gal_idx] * g_locked
                ps_eval = pred_s_by_subj[subj][eval_gal_idx] * s_locked
                emp_g_cos = F.cosine_similarity(pg_eval, gt_g_eval, dim=1, eps=1e-8)
                emp_s_cos = F.cosine_similarity(ps_eval.flatten(1), gt_s_eval.flatten(1), dim=1, eps=1e-8)
                emp_g_norm = pg_eval.norm(dim=1)
                emp_s_norm = ps_eval.flatten(1).norm(dim=1)

                gen = torch.Generator().manual_seed(20260790 + (1000 if mode == "emp_cov" else 0) + 31 * s_i)
                if mode == "emp_iso":
                    g_cor = corrupt_angular_orthogonal(gt_g_eval, emp_g_cos, target_norm=emp_g_norm, generator=gen, zero_spatial_mean=False)
                    s_cor = corrupt_angular_orthogonal(gt_s_eval, emp_s_cos, target_norm=emp_s_norm, generator=gen, zero_spatial_mean=True)
                else:
                    # Estimate residual noise covariance strictly on the 1,016 NON-EVALUATED dev_select stimuli
                    pg_cal = pred_g_by_subj[subj][non_eval_gal_idx] * g_locked
                    ps_cal = pred_s_by_subj[subj][non_eval_gal_idx] * s_locked
                    rg_cal = pg_cal - gt_l12_gal[non_eval_gal_idx]
                    rs_cal = ps_cal - gt_s12_gal[non_eval_gal_idx]
                    noise_g, noise_s = sample_correlated_residual_noise(rg_cal, rs_cal, len(eval_ids), generator=gen, n_mix=4)
                    g_cor = corrupt_angular_orthogonal(
                        gt_g_eval, emp_g_cos, target_norm=emp_g_norm, generator=gen, zero_spatial_mean=False, custom_noise=noise_g
                    )
                    s_cor = corrupt_angular_orthogonal(
                        gt_s_eval, emp_s_cos, target_norm=emp_s_norm, generator=gen, zero_spatial_mean=True, custom_noise=noise_s
                    )

                z = reconstruct_native_base_latent(g_cor, s_cor, pos_mean_256, global_scale=1.0, spatial_scale=1.0)
                ach_gc = float(F.cosine_similarity(g_cor, gt_g_eval, dim=1, eps=1e-8).mean().item())
                ach_sc = float(F.cosine_similarity(s_cor.flatten(1), gt_s_eval.flatten(1), dim=1, eps=1e-8).mean().item())
                b2_verification[vid][subj] = {
                    "empirical_g_cos_mean": float(emp_g_cos.mean().item()),
                    "achieved_g_cos_mean": ach_gc,
                    "empirical_s_cos_mean": float(emp_s_cos.mean().item()),
                    "achieved_s_cos_mean": ach_sc,
                    "empirical_g_norm_mean": float(emp_g_norm.mean().item()),
                    "achieved_g_norm_mean": float(g_cor.norm(dim=1).mean().item()),
                    "empirical_s_norm_mean": float(emp_s_norm.mean().item()),
                    "achieved_s_norm_mean": float(s_cor.flatten(1).norm(dim=1).mean().item()),
                    "n_independent_calib_residuals": len(non_eval_gal_idx),
                }
                b2_units[vid][subj] = _run_unit(
                    f"{vid}_{subj}",
                    {
                        "variant": vid, "mode": mode, "subject": subj, "g_locked": g_locked, "s_locked": s_locked,
                        "ids_digest": strat["selected_ids_digest"], "seeds": seeds, "strength": args.strength,
                    },
                    z,
                )

    # ------------------------------------------------------------------
    # §10. Experiment B3 — Predicted vs Oracle component substitution (deduplicated!)
    # ------------------------------------------------------------------
    _log("§10 Running Experiment B3 (oracle component substitution, deduplicated against B1-00 & B2-00)...")
    b3_units: dict[str, dict[str, dict[str, Any]]] = {}
    for spec in b3_specs:
        vid = spec["id"]
        alias = spec["alias_of"]
        if alias == "B1-00":
            b3_units[vid] = b1_units["B1-00"]
            _log(f"  [{vid}] exact reuse of B1-00 (0 duplicate decodes)")
            continue
        if alias == "B2-00":
            b3_units[vid] = b2_units["B2-00"]
            _log(f"  [{vid}] exact reuse of B2-00 (0 duplicate decodes)")
            continue

        b3_units[vid] = {}
        g_src, s_src = spec["g_src"], spec["s_src"]
        if g_src != "pred" and s_src != "pred":
            # Subject-independent (B3-04: GT G + Zero S; B3-05: Zero G + GT S)
            g_t = gt_g_eval if g_src == "gt" else zeros_g_eval
            s_t = gt_s_eval if s_src == "gt" else zeros_s_eval
            z = reconstruct_native_base_latent(
                g_t, s_t, pos_mean_256,
                global_scale=1.0 if g_src == "gt" else 0.0,
                spatial_scale=1.0 if s_src == "gt" else 0.0,
            )
            shared_u = _run_unit(
                f"{vid}_shared",
                {"variant": vid, "g_src": g_src, "s_src": s_src, "ids_digest": strat["selected_ids_digest"], "seeds": seeds, "strength": args.strength},
                z,
            )
            for subj in subjects:
                b3_units[vid][subj] = shared_u
        else:
            for subj in subjects:
                pg = pred_g_by_subj[subj][eval_gal_idx]
                ps = pred_s_by_subj[subj][eval_gal_idx]
                g_t = gt_g_eval if g_src == "gt" else pg
                s_t = gt_s_eval if s_src == "gt" else ps
                g_sc = 1.0 if g_src == "gt" else g_locked
                s_sc = 1.0 if s_src == "gt" else s_locked
                z = reconstruct_native_base_latent(g_t, s_t, pos_mean_256, global_scale=g_sc, spatial_scale=s_sc)
                b3_units[vid][subj] = _run_unit(
                    f"{vid}_{subj}",
                    {
                        "variant": vid, "g_src": g_src, "s_src": s_src, "subject": subj,
                        "g_sc": g_sc, "s_sc": s_sc, "ids_digest": strat["selected_ids_digest"],
                        "seeds": seeds, "strength": args.strength,
                    },
                    z,
                )

    # ------------------------------------------------------------------
    # Aggregate macro & per-subject summaries + paired bootstrap CIs vs B1-00
    # ------------------------------------------------------------------
    def _agg_variant(by_subj: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
        metric_keys = [k for k in by_subj[subjects[0]]["summary"].keys() if k != "wall_seconds"]
        macro: dict[str, Any] = {}
        for k in metric_keys:
            vals = [by_subj[s]["summary"][k] for s in subjects if by_subj[s]["summary"][k] is not None]
            macro[k] = float(np.mean(vals)) if vals else None
        per_s = {s: {k: by_subj[s]["summary"][k] for k in metric_keys} for s in subjects}
        return {"macro": macro, "per_subject": per_s}

    s72_agg = _agg_variant(s72_units)
    b1_agg = {vid: _agg_variant(u) for vid, u in b1_units.items()}
    b2_agg = {vid: _agg_variant(u) for vid, u in b2_units.items()}
    b3_agg = {vid: _agg_variant(u) for vid, u in b3_units.items()}

    # Best development calibration among B1 variants by 3-subject macro ConvNeXt 2-way
    best_b1_id = max(b1_agg.keys(), key=lambda k: b1_agg[k]["macro"]["convnext_2way"])
    _log(f"Best B1 calibration on dev_select-128: {best_b1_id} (c2w={b1_agg[best_b1_id]['macro']['convnext_2way']*100:.2f}%)")

    # Paired stimulus-clustered bootstrap vs B1-00 (with Holm-Bonferroni correction across B1 variants)
    boot_metrics = ("convnext_2way", "convnext_cos", "pixel_residual_pearson_r", "ssim", "dino_l12_cos", "dino_l12_rank")
    base_pi = {s: b1_units["B1-00"][s]["per_image"] for s in subjects}
    paired_vs_b1_00: dict[str, Any] = {}
    b1_c2w_pvals: dict[str, float] = {}

    for label, group in [("S72_locked", {"S72_locked": s72_units}), ("B1", b1_units), ("B2", b2_units), ("B3", b3_units)]:
        for vid, units_map in group.items():
            if vid in ("B1-00", "B3-00"):
                continue
            cand_pi = {s: units_map[s]["per_image"] for s in subjects}
            comp = paired_variant_bootstrap_comparison(cand_pi, base_pi, boot_metrics, n_boot=4096, seed=20260707)
            paired_vs_b1_00[vid] = comp
            if label == "B1":
                b1_c2w_pvals[vid] = float(comp["convnext_2way"]["p_two_sided_boot"])

    b1_holm = holm_bonferroni_adjust(b1_c2w_pvals)

    # ------------------------------------------------------------------
    # §11. Mandatory Visual Inspection Grids (24 fixed stimuli, 10 columns + 3-seed stability)
    # ------------------------------------------------------------------
    _log("§11 Rendering mandatory visual inspection grids...")
    ref_subj = subjects[0]  # sub-01
    gt_grid_u8 = (gt_rgb_eval[grid_local_pos].clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
    grid_row_labels = [
        f"Q{idx // (n_grid // 4) + 1} #{idx+1:02d}\n{id_to_concept.get(eval_ids[p], '')[:14]}\nrk={strat['selected_mean_ranks'][p]:.0f}"
        for idx, p in enumerate(grid_local_pos)
    ]

    col_specs: list[tuple[str, torch.Tensor]] = [
        ("1. GT Image", gt_grid_u8),
        ("2. GT Oracle", b2_units["B2-00"][ref_subj]["grid_rgb_u8_by_seed"][0]),
        ("3. S7.2 Locked", s72_units[ref_subj]["grid_rgb_u8_by_seed"][0]),
        ("4. 7.6b Locked", b1_units["B1-00"][ref_subj]["grid_rgb_u8_by_seed"][0]),
        ("5. Red. Spat (B1-02)", b1_units["B1-02"][ref_subj]["grid_rgb_u8_by_seed"][0]),
        ("6. P95 Clip (B1-06)", b1_units["B1-06"][ref_subj]["grid_rgb_u8_by_seed"][0]),
        (f"7. Best ({best_b1_id})", b1_units[best_b1_id][ref_subj]["grid_rgb_u8_by_seed"][0]),
        ("8. Synth (B2-10)", b2_units["B2-10"][ref_subj]["grid_rgb_u8_by_seed"][0]),
        ("9. GT G+Pred S", b3_units["B3-01"][ref_subj]["grid_rgb_u8_by_seed"][0]),
        ("10. Pred G+GT S", b3_units["B3-02"][ref_subj]["grid_rgb_u8_by_seed"][0]),
    ]
    col_labels = [c[0] for c in col_specs]
    rows_all = [[c[1][r] for c in col_specs] for r in range(len(grid_local_pos))]

    grid_paths: dict[str, str] = {}
    p_all = out_dir / "grid_24_10col_sub01.jpg"
    _render_contact_grid(rows_all, grid_row_labels, col_labels, p_all, tile=112, quality=88)
    grid_paths["grid_24_10col_sub01"] = str(p_all)

    if len(grid_local_pos) >= 24:
        p1 = out_dir / "grid_24_part1_q1q2_sub01.jpg"
        p2 = out_dir / "grid_24_part2_q3q4_sub01.jpg"
        _render_contact_grid(rows_all[:12], grid_row_labels[:12], col_labels, p1, tile=128, quality=90)
        _render_contact_grid(rows_all[12:], grid_row_labels[12:], col_labels, p2, tile=128, quality=90)
        grid_paths["grid_24_part1_q1q2_sub01"] = str(p1)
        grid_paths["grid_24_part2_q3q4_sub01"] = str(p2)

    # 3-seed stability grid (if 3 seeds available)
    if len(seeds) >= 3:
        # 12 stimuli (3 per quartile) across GT + 3 seeds of B1-00, Best B1, and B2-10
        pick12 = [i for q in range(4) for i in range(q * (n_grid // 4), q * (n_grid // 4) + min(3, n_grid // 4))]
        s_cols = [
            "GT",
            "B1-00 s0", "B1-00 s1", "B1-00 s2",
            f"{best_b1_id} s0", f"{best_b1_id} s1", f"{best_b1_id} s2",
            "B2-10 s0", "B2-10 s1", "B2-10 s2",
        ]
        s_rows = []
        for r in pick12:
            s_rows.append([
                gt_grid_u8[r],
                b1_units["B1-00"][ref_subj]["grid_rgb_u8_by_seed"][0][r],
                b1_units["B1-00"][ref_subj]["grid_rgb_u8_by_seed"][1][r],
                b1_units["B1-00"][ref_subj]["grid_rgb_u8_by_seed"][2][r],
                b1_units[best_b1_id][ref_subj]["grid_rgb_u8_by_seed"][0][r],
                b1_units[best_b1_id][ref_subj]["grid_rgb_u8_by_seed"][1][r],
                b1_units[best_b1_id][ref_subj]["grid_rgb_u8_by_seed"][2][r],
                b2_units["B2-10"][ref_subj]["grid_rgb_u8_by_seed"][0][r],
                b2_units["B2-10"][ref_subj]["grid_rgb_u8_by_seed"][1][r],
                b2_units["B2-10"][ref_subj]["grid_rgb_u8_by_seed"][2][r],
            ])
        p_3s = out_dir / "grid_3seed_stability_sub01.jpg"
        _render_contact_grid(s_rows, [grid_row_labels[r] for r in pick12], s_cols, p_3s, tile=120, quality=90)
        grid_paths["grid_3seed_stability_sub01"] = str(p_3s)

    fig_curves = out_dir / "fig_phase_b_conditioning_curves.png"
    _plot_phase_b_curves(
        {k: v["macro"] for k, v in b1_agg.items()},
        {k: v["macro"] for k, v in b2_agg.items()},
        {k: v["macro"] for k, v in b3_agg.items()},
        s72_agg["macro"],
        fig_curves,
    )

    wall = time.time() - t0
    decoded_imgs = sum(decoder.images_by_strength.values())
    decode_secs = sum(decoder.seconds_by_strength.values())
    ips = decoded_imgs / max(decode_secs, 1e-6)
    # Full Phase B unique images = (9 B1 + 2 B2_emp + 2 B3_sub + 1 S72) * 3*3*128 + (9 B2_gt + 2 B3_gt) * 3*128 = 20,352
    full_unique_imgs = 14 * 3 * 3 * 128 + 11 * 3 * 128
    est_full_mins = (full_unique_imgs / max(ips, 1e-3)) / 60.0 if ips > 0 else 0.0

    report = {
        "schema": "stage7_7_phase_b_conditioning_audit_v1",
        "smoke": bool(args.smoke),
        "read_only_dev_only": True,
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
        "config": {
            "subjects": subjects,
            "seeds": seeds,
            "strength": float(args.strength),
            "n_stimuli": n_stim,
            "n_grid": n_grid,
            "g_scale_uncapped": g_unc,
            "s_scale_uncapped": s_unc,
            "g_scale_locked": g_locked,
            "s_scale_locked": s_locked,
            "spatial_p95_norm_threshold": spatial_p95_thr,
            "s72_g_scale": s72_g_scale,
            "s72_s_scale": s72_s_scale,
        },
        "stratified_selection": strat,
        "stage72_locked_ref": s72_agg,
        "experiment_b1": b1_agg,
        "best_b1_id": best_b1_id,
        "experiment_b1_holm_pvals_convnext_2way": b1_holm,
        "experiment_b2": b2_agg,
        "experiment_b2_numerical_verification": b2_verification,
        "experiment_b3": b3_agg,
        "paired_vs_b1_00": paired_vs_b1_00,
        "visual_grids": grid_paths,
        "figure_curves": str(fig_curves),
    }
    report_path = out_dir / "phase_b_conditioning_audit.json"
    write_json(report_path, _json_safe(report))
    _log(
        f"Phase B {'SMOKE' if args.smoke else 'FULL'} COMPLETE in {wall:.1f}s "
        f"(decoded={decoded_imgs} imgs @ {ips:.2f} img/s; est_full={est_full_mins:.1f} min) -> {report_path}"
    )


if __name__ == "__main__":
    main()
