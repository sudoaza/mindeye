"""Stage 6 Revision: Semantically initialized, spatially enhanced DINOv2 representation.

Implements the revised spatial learning architecture:
1. Deterministic 4x4 visual appearance extraction aligned 1:1 with DINOv2-Large
   preprocessing (`Resize(256) -> CenterCrop(224)`): luminance, RGB, local contrast,
   edge density, and gradient-weighted edge orientation (8 channels x 16 cells),
   evaluated strictly BY FEATURE FAMILY (both raw and within-image spatial residuals).
2. Pretrained spatial category occupancy maps (`face`, `human`, `animal`, `foreground`)
   with explicit reliable-negative vs uncertain validity masks and prevalence /
   positional-diversity auditing (training-only; zero inference dependency).
3. Image-side `ImagePropertyProbes` trained first on true 4x4 DINOv2-L16 embeddings
   on ordinary `adapter_train` images to verify representability, then FROZEN and
   attached directly to the EEG-predicted spatial representation so auxiliary gradients
   teach the spatial embedding itself.
4. `EnhancedSpatialDecoder`:
       Z_spatial = SemanticToSpatialMLP(z_global) + SpatialResidualHead(ubm_tokens, z_global)
   with zero-initialized residual projection so training starts identically at the
   proven semantic-template baseline.
5. Decoupled persistence + strict schema-2 artifact export (`save_enhanced_spatial_artifact`
   / `LoadedEnhancedSpatialArtifact`) bound to the exact UBM backbone/LoRA checkpoint hash.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file, save_file

from mindseye.cache import atomic_path
from mindseye.stage5_gen import paired_bootstrap_ci
from mindseye.stage6_spatial import (
    SemanticToSpatialMLP,
    SpatialLatentAdapter,
    evaluate_spatial_grid_full,
)

# 8 deterministic appearance channels per cell in a 4x4 grid (aligned with DINOv2 224x224 crop)
APPEARANCE_FAMILIES: dict[str, tuple[int, int]] = {
    "luminance": (0, 1),
    "color_rgb": (1, 4),
    "contrast": (4, 5),
    "edge_density": (5, 6),
    "edge_orientation": (6, 8),
}
N_APPEARANCE_CHANNELS = 8

CATEGORY_NAMES: tuple[str, ...] = ("face", "human", "animal", "foreground")
N_CATEGORY_CHANNELS = len(CATEGORY_NAMES)
DISABLED_CATEGORIES: tuple[str, ...] = ("face",)
NON_DISCRIMINATIVE_PRESENCE_CATEGORIES: tuple[str, ...] = ("foreground",)

DINOV2_SPATIAL_TRANSFORM_META: dict[str, Any] = {
    "resize_shortest_edge": 256,
    "center_crop": 224,
    "grid_size": 4,
    "cell_px": 56,
    "interpolation": "BICUBIC",
}


def preprocess_image_for_dinov2_grid(image: Image.Image) -> Image.Image:
    """Apply the exact DINOv2-Large spatial geometry (`Resize(shortest=256) -> CenterCrop(224)`)."""
    im = image.convert("RGB")
    w, h = im.size
    if w <= h:
        new_w = 256
        new_h = int(round(256.0 * h / max(w, 1)))
    else:
        new_h = 256
        new_w = int(round(256.0 * w / max(h, 1)))
    im = im.resize((new_w, new_h), Image.Resampling.BICUBIC)
    left = (new_w - 224) // 2
    top = (new_h - 224) // 2
    return im.crop((left, top, left + 224, top + 224))


def extract_appearance_4x4(image: Image.Image) -> np.ndarray:
    """Extract deterministic `(16, 8)` 4x4 appearance targets aligned with DINOv2-L16 patches.

    Channels per cell:
      0: luminance (mean BT.601 Y in [0, 1])
      1..3: color_rgb (mean R, G, B in [0, 1])
      4: contrast (local luminance std within the 56x56 cell)
      5: edge_density (mean Sobel gradient magnitude)
      6..7: edge_orientation (gradient-weighted mean cos(2*theta), sin(2*theta))
    """
    im = preprocess_image_for_dinov2_grid(image)
    arr = np.asarray(im, dtype=np.float32) / 255.0  # (224, 224, 3)
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    # Sobel gx, gy on padded 224x224 luminance map
    p = np.pad(lum, 1, mode="edge")
    gx = (
        -p[:-2, :-2] + p[:-2, 2:]
        - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:]
        - p[2:, :-2] + p[2:, 2:]
    )
    gy = (
        -p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:]
        + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
    )
    mag = np.sqrt(gx * gx + gy * gy + 1e-12)
    theta = np.arctan2(gy, gx)
    cos2 = np.cos(2.0 * theta)
    sin2 = np.sin(2.0 * theta)

    cell = 56
    out = np.zeros((16, N_APPEARANCE_CHANNELS), dtype=np.float32)
    for r in range(4):
        for c in range(4):
            idx = r * 4 + c
            rs, re = r * cell, (r + 1) * cell
            cs, ce = c * cell, (c + 1) * cell
            l_patch = lum[rs:re, cs:ce]
            rgb_patch = arr[rs:re, cs:ce, :]
            m_patch = mag[rs:re, cs:ce]
            m_sum = float(m_patch.sum()) + 1e-6

            out[idx, 0] = float(l_patch.mean())
            out[idx, 1:4] = rgb_patch.mean(axis=(0, 1))
            out[idx, 4] = float(l_patch.std())
            out[idx, 5] = float(m_patch.mean())
            out[idx, 6] = float((m_patch * cos2[rs:re, cs:ce]).sum() / m_sum)
            out[idx, 7] = float((m_patch * sin2[rs:re, cs:ce]).sum() / m_sum)
    return out


def pool_4x4_to_2x2(grid_4x4: np.ndarray) -> np.ndarray:
    """Aggregate `(..., 16, D)` 4x4 grid into `(..., 4, D)` 2x2 grid by quadrant averaging."""
    lead = grid_4x4.shape[:-2]
    d = grid_4x4.shape[-1]
    g = grid_4x4.reshape(*lead, 4, 4, d)
    g2 = g.reshape(*lead, 2, 2, 2, 2, d).mean(axis=(-4, -2))
    return g2.reshape(*lead, 4, d)


def _safe_per_image_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-image Pearson correlation over flattened `(..., K)` features."""
    n = a.shape[0]
    af = a.reshape(n, -1).astype(np.float64)
    bf = b.reshape(n, -1).astype(np.float64)
    ac = af - af.mean(axis=1, keepdims=True)
    bc = bf - bf.mean(axis=1, keepdims=True)
    denom = np.sqrt((ac * ac).sum(axis=1) * (bc * bc).sum(axis=1))
    out = np.zeros(n, dtype=np.float64)
    valid = denom > 1e-9
    out[valid] = (ac[valid] * bc[valid]).sum(axis=1) / denom[valid]
    return out.astype(np.float32)


def evaluate_appearance_by_family(
    pred_app: np.ndarray,
    true_app: np.ndarray,
    *,
    return_per_image: bool = False,
) -> dict[str, Any]:
    """Evaluate `(N, 16, 8)` appearance predictions strictly BY FEATURE FAMILY (raw & spatial residual).

    Removes each feature channel's within-image spatial mean (`x - x.mean(axis=1, keepdims=True)`)
    so global brightness/color cannot contaminate spatial-layout metrics.
    """
    n = len(true_app)
    per_family: dict[str, Any] = {}
    per_img_store: dict[str, dict[str, np.ndarray]] = {}

    raw_family_means = []
    res_family_means = []
    r2_family_means = []

    for fname, (c0, c1) in APPEARANCE_FAMILIES.items():
        p_f = pred_app[:, :, c0:c1].astype(np.float32)  # (N, 16, C_f)
        t_f = true_app[:, :, c0:c1].astype(np.float32)

        # Standardize per channel across the evaluation cohort (zero-mean unit-var per channel)
        ch_mean = t_f.mean(axis=(0, 1), keepdims=True)
        ch_std = np.maximum(t_f.std(axis=(0, 1), keepdims=True), 1e-6)
        p_z = (p_f - ch_mean) / ch_std
        t_z = (t_f - ch_mean) / ch_std

        # 1. Global-mean prediction (pure non-spatial)
        p_glob = p_z.mean(axis=1)  # (N, C_f)
        t_glob = t_z.mean(axis=1)
        glob_r_list = []
        for c in range(p_glob.shape[1]):
            if np.std(p_glob[:, c]) > 1e-7 and np.std(t_glob[:, c]) > 1e-7:
                glob_r_list.append(float(np.corrcoef(p_glob[:, c], t_glob[:, c])[0, 1]))
            else:
                glob_r_list.append(0.0)
        global_r = float(np.mean(glob_r_list))

        # 2. Raw per-image correlation across the 16 cells (for multi-channel, average per-channel spatial r)
        p_res = p_z - p_z.mean(axis=1, keepdims=True)
        t_res = t_z - t_z.mean(axis=1, keepdims=True)
        per_img_res = np.mean(
            [_safe_per_image_corr(p_res[:, :, c], t_res[:, :, c]) for c in range(p_res.shape[2])],
            axis=0,
        )
        per_img_raw = _safe_per_image_corr(p_z, t_z)

        # 3. Across-image variance explained (R^2) per cell & residual R^2
        sse = float(((p_f - t_f) ** 2).mean())
        sst = float(((t_f - t_f.mean(axis=0, keepdims=True)) ** 2).mean())
        cell_r2 = 1.0 - sse / max(sst, 1e-8)

        sse_res = float(((p_res - t_res) ** 2).mean())
        sst_res = float((t_res ** 2).mean())
        residual_r2 = 1.0 - sse_res / max(sst_res, 1e-8)

        # 4. Within-image spatial residual localization pairwise accuracy (does predicted cell rank its true cell higher?)
        #    Only well-defined when a cell has non-zero residual variance; compute dot-product similarity across 16 cells
        sim = np.einsum("npc,nqc->npq", p_res, t_res)  # (N, 16, 16)
        diag = np.diagonal(sim, axis1=1, axis2=2)  # (N, 16)
        eye = np.eye(16, dtype=bool)[None, :, :]
        off = sim[~np.broadcast_to(eye, sim.shape)].reshape(n, 16, 15)
        per_img_loc = (diag[:, :, None] > off).mean(axis=(1, 2)).astype(np.float32)

        per_family[fname] = {
            "n_channels": int(c1 - c0),
            "global_r": global_r,
            "raw_per_image_r": float(per_img_raw.mean()),
            "residual_per_image_r": float(per_img_res.mean()),
            "residual_loc_pairwise": float(per_img_loc.mean()),
            "cell_r2": float(cell_r2),
            "residual_r2": float(residual_r2),
        }
        per_img_store[fname] = {
            "raw_r": per_img_raw,
            "residual_r": per_img_res,
            "residual_loc": per_img_loc,
        }
        raw_family_means.append(float(per_img_raw.mean()))
        res_family_means.append(float(per_img_res.mean()))
        r2_family_means.append(float(cell_r2))

    res: dict[str, Any] = {
        "n_images": int(n),
        "per_family": per_family,
        "macro_raw_per_image_r": float(np.mean(raw_family_means)),
        "macro_residual_per_image_r": float(np.mean(res_family_means)),
        "macro_cell_r2": float(np.mean(r2_family_means)),
    }
    if return_per_image:
        res["_per_image"] = per_img_store
    return res


def compare_appearance_paired(
    ev_a: Mapping[str, Any],
    ev_b: Mapping[str, Any],
    *,
    seed: int = 20260601,
) -> dict[str, Any]:
    """Paired bootstrap 95% CIs (`A - B`) per appearance family for both residual_r and residual_loc."""
    pa = ev_a["_per_image"]
    pb = ev_b["_per_image"]
    out: dict[str, Any] = {}
    macro_res_a = []
    macro_res_b = []
    for fname in APPEARANCE_FAMILIES:
        out[fname] = {
            "residual_r": paired_bootstrap_ci(pa[fname]["residual_r"], pb[fname]["residual_r"], seed=seed),
            "residual_loc": paired_bootstrap_ci(pa[fname]["residual_loc"], pb[fname]["residual_loc"], seed=seed + 1),
            "raw_r": paired_bootstrap_ci(pa[fname]["raw_r"], pb[fname]["raw_r"], seed=seed + 2),
        }
        macro_res_a.append(pa[fname]["residual_r"])
        macro_res_b.append(pb[fname]["residual_r"])
    out["macro_residual_r"] = paired_bootstrap_ci(
        np.mean(macro_res_a, axis=0), np.mean(macro_res_b, axis=0), seed=seed + 3
    )
    return out


def audit_category_annotations(
    cat_targets: np.ndarray,
    cat_valid_mask: np.ndarray,
    *,
    min_positive_images: int = 30,
    min_entropy_norm: float = 0.40,
) -> dict[str, Any]:
    """Audit category prevalence, uncertainty rate, and positional diversity across a dataset."""
    n = len(cat_targets)
    report: dict[str, Any] = {"n_images": int(n), "categories": {}}
    for c_idx, cname in enumerate(CATEGORY_NAMES):
        t = cat_targets[:, :, c_idx]  # (N, 16)
        v = cat_valid_mask[:, :, c_idx] > 0.5  # (N, 16)
        img_valid = v.all(axis=1)
        img_pos = img_valid & (t.max(axis=1) > 0.05)
        img_neg = img_valid & (t.max(axis=1) <= 0.05)
        img_unc = ~img_valid

        n_pos = int(img_pos.sum())
        n_valid = int(img_valid.sum())
        prevalence = float(n_pos / max(n_valid, 1))

        if n_pos > 0:
            # Positional distribution across the 16 cells among positive images
            cell_mass = t[img_pos].sum(axis=0).astype(np.float64)
            cell_prob = cell_mass / max(cell_mass.sum(), 1e-9)
            nonzero = cell_prob[cell_prob > 1e-12]
            entropy = float(-(nonzero * np.log(nonzero)).sum())
            entropy_norm = float(entropy / np.log(16.0))
            mean_occ = float(t[img_pos].mean())
        else:
            entropy_norm = 0.0
            mean_occ = 0.0

        report["categories"][cname] = {
            "n_positive_images": n_pos,
            "n_reliable_negative_images": int(img_neg.sum()),
            "n_uncertain_images": int(img_unc.sum()),
            "prevalence_among_valid": prevalence,
            "mean_cell_occupancy_when_positive": mean_occ,
            "spatial_entropy_norm": entropy_norm,
            "sufficiently_represented": bool(n_pos >= min_positive_images and entropy_norm >= min_entropy_norm),
        }
    return report


def select_supported_categories(
    train_cat_targets: np.ndarray,
    train_cat_valid_mask: np.ndarray,
    eval_cat_targets: np.ndarray | None = None,
    eval_cat_valid_mask: np.ndarray | None = None,
    *,
    min_train_positive: int = 200,
    min_eval_positive: int = 30,
    min_entropy_norm: float = 0.40,
    max_presence_prevalence: float = 0.90,
    disabled_categories: Sequence[str] = DISABLED_CATEGORIES,
    non_discriminative_presence_categories: Sequence[str] = NON_DISCRIMINATIVE_PRESENCE_CATEGORIES,
) -> dict[str, Any]:
    """Enforce separate minimum positive support for train & eval and disable unsupported categories.

    - Categories in `disabled_categories` (default: `("face",)`) are unconditionally excluded from
      both supervision and evaluation.
    - Categories failing `min_train_positive` (train) or `min_eval_positive` (eval) or
      `min_entropy_norm` are excluded from supervision and/or evaluation.
    - Nearly constant categories (e.g. `foreground`, prevalence > `max_presence_prevalence`) are
      retained for *spatial occupancy* when supported, but explicitly disabled as presence-AUROC
      discrimination tasks.
    """
    disabled_set = set(disabled_categories)
    non_disc_set = set(non_discriminative_presence_categories)
    tr_audit = audit_category_annotations(
        train_cat_targets,
        train_cat_valid_mask,
        min_positive_images=min_train_positive,
        min_entropy_norm=min_entropy_norm,
    )
    ev_audit = (
        audit_category_annotations(
            eval_cat_targets,
            eval_cat_valid_mask,
            min_positive_images=min_eval_positive,
            min_entropy_norm=min_entropy_norm,
        )
        if eval_cat_targets is not None and eval_cat_valid_mask is not None
        else None
    )

    supervision_mask = np.zeros(N_CATEGORY_CHANNELS, dtype=bool)
    eval_spatial_mask = np.zeros(N_CATEGORY_CHANNELS, dtype=bool)
    eval_presence_mask = np.zeros(N_CATEGORY_CHANNELS, dtype=bool)
    decisions: dict[str, Any] = {}

    for c_idx, cname in enumerate(CATEGORY_NAMES):
        tr_c = tr_audit["categories"][cname]
        ev_c = ev_audit["categories"][cname] if ev_audit is not None else None
        reasons: list[str] = []
        if cname in disabled_set:
            reasons.append("explicitly_disabled")
        if tr_c["n_positive_images"] < min_train_positive:
            reasons.append(f"train_pos<{min_train_positive} ({tr_c['n_positive_images']})")
        if tr_c["spatial_entropy_norm"] < min_entropy_norm:
            reasons.append(f"train_entropy<{min_entropy_norm:.2f} ({tr_c['spatial_entropy_norm']:.3f})")
        sup_ok = len(reasons) == 0

        eval_reasons = list(reasons)
        if ev_c is not None:
            if ev_c["n_positive_images"] < min_eval_positive:
                eval_reasons.append(f"eval_pos<{min_eval_positive} ({ev_c['n_positive_images']})")
            if ev_c["spatial_entropy_norm"] < min_entropy_norm:
                eval_reasons.append(f"eval_entropy<{min_entropy_norm:.2f} ({ev_c['spatial_entropy_norm']:.3f})")
        ev_sp_ok = len(eval_reasons) == 0

        pres_reasons = list(eval_reasons)
        if cname in non_disc_set:
            pres_reasons.append("non_discriminative_presence_category")
        if tr_c["prevalence_among_valid"] > max_presence_prevalence or (
            ev_c is not None and ev_c["prevalence_among_valid"] > max_presence_prevalence
        ):
            pres_reasons.append(f"nearly_constant_prevalence>{max_presence_prevalence:.2f}")
        ev_pres_ok = len(pres_reasons) == 0

        supervision_mask[c_idx] = sup_ok
        eval_spatial_mask[c_idx] = ev_sp_ok
        eval_presence_mask[c_idx] = ev_pres_ok
        decisions[cname] = {
            "train_positive_images": int(tr_c["n_positive_images"]),
            "train_prevalence": float(tr_c["prevalence_among_valid"]),
            "eval_positive_images": int(ev_c["n_positive_images"]) if ev_c is not None else None,
            "eval_prevalence": float(ev_c["prevalence_among_valid"]) if ev_c is not None else None,
            "active_for_supervision": bool(sup_ok),
            "active_for_spatial_eval": bool(ev_sp_ok),
            "active_for_presence_eval": bool(ev_pres_ok),
            "supervision_exclusion_reasons": reasons,
            "eval_exclusion_reasons": eval_reasons,
            "presence_exclusion_reasons": pres_reasons,
        }

    return {
        "min_train_positive": int(min_train_positive),
        "min_eval_positive": int(min_eval_positive),
        "min_entropy_norm": float(min_entropy_norm),
        "max_presence_prevalence": float(max_presence_prevalence),
        "disabled_categories": list(disabled_categories),
        "supervision_categories": [CATEGORY_NAMES[i] for i in range(N_CATEGORY_CHANNELS) if supervision_mask[i]],
        "eval_spatial_categories": [CATEGORY_NAMES[i] for i in range(N_CATEGORY_CHANNELS) if eval_spatial_mask[i]],
        "eval_presence_categories": [CATEGORY_NAMES[i] for i in range(N_CATEGORY_CHANNELS) if eval_presence_mask[i]],
        "supervision_mask": [bool(x) for x in supervision_mask],
        "eval_spatial_mask": [bool(x) for x in eval_spatial_mask],
        "eval_presence_mask": [bool(x) for x in eval_presence_mask],
        "per_category": decisions,
        "train_audit": tr_audit,
        "eval_audit": ev_audit,
    }


def _binary_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels > 0.5]
    neg = scores[labels <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Mann-Whitney U via rank average (O(N log N))
    all_s = np.concatenate([pos, neg])
    order = np.argsort(all_s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(all_s) + 1, dtype=np.float64)
    pos_rank_sum = ranks[: len(pos)].sum()
    u = pos_rank_sum - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


def evaluate_category_locations(
    pred_logits: np.ndarray,
    cat_targets: np.ndarray,
    cat_valid_mask: np.ndarray,
    *,
    return_per_image: bool = False,
    excluded_categories: Sequence[str] = (),
    min_positive_images: int = 1,
    max_presence_prevalence: float = 0.90,
) -> dict[str, Any]:
    """Evaluate per-category image presence AUROC and within-positive-image spatial localization.

    Categories in `excluded_categories` or with fewer than `min_positive_images` valid positive
    images are explicitly marked excluded (`excluded: True`) and omitted from metric aggregation.
    Categories with prevalence > `max_presence_prevalence` (e.g. nearly constant `foreground`)
    report spatial occupancy localization only (`presence_auroc = None`, `presence_skipped = True`).
    """
    probs = 1.0 / (1.0 + np.exp(-np.clip(pred_logits.astype(np.float64), -30.0, 30.0)))
    out: dict[str, Any] = {}
    per_img_loc: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    excluded_set = set(excluded_categories)

    for c_idx, cname in enumerate(CATEGORY_NAMES):
        p = probs[:, :, c_idx]  # (N, 16)
        t = cat_targets[:, :, c_idx]  # (N, 16)
        v = cat_valid_mask[:, :, c_idx].all(axis=1) > 0.5

        img_has = (t.max(axis=1) > 0.05).astype(np.float32)
        pos_indices = np.where(v & (img_has > 0.5))[0]
        n_valid = int(v.sum())
        prevalence = float(len(pos_indices) / max(n_valid, 1))

        if cname in excluded_set or len(pos_indices) < int(min_positive_images):
            reason = (
                "explicitly_excluded"
                if cname in excluded_set
                else f"insufficient_positive_support ({len(pos_indices)} < {min_positive_images})"
            )
            out[cname] = {
                "excluded": True,
                "exclusion_reason": reason,
                "n_valid_images": n_valid,
                "n_positive_images": int(len(pos_indices)),
                "n_localizable_images": 0,
                "presence_auroc": None,
                "within_pos_loc_pairwise": None,
                "within_pos_top1_in_mask": None,
            }
            if return_per_image:
                per_img_loc[cname] = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32))
            continue

        img_score = p.max(axis=1)
        skip_presence = (
            cname in NON_DISCRIMINATIVE_PRESENCE_CATEGORIES
            or prevalence > float(max_presence_prevalence)
        )
        auroc = float("nan") if skip_presence else _binary_auroc(img_score[v], img_has[v])

        # Within-positive-image spatial localization: rank occupied cells (>0.15) above background cells (<0.05)
        loc_pairs = []
        top1_hits = []
        kept_idx = []
        for idx in pos_indices:
            occ = t[idx] >= 0.15
            bg = t[idx] < 0.05
            if not occ.any() or not bg.any():
                continue
            p_occ = p[idx, occ][:, None]
            p_bg = p[idx, bg][None, :]
            pair_acc = float(((p_occ > p_bg).astype(np.float64) + 0.5 * (p_occ == p_bg)).mean())
            loc_pairs.append(pair_acc)
            top1_hits.append(float(occ[int(np.argmax(p[idx]))]))
            kept_idx.append(int(idx))

        out[cname] = {
            "excluded": False,
            "presence_skipped": bool(skip_presence),
            "prevalence_among_valid": prevalence,
            "n_valid_images": n_valid,
            "n_positive_images": int(len(pos_indices)),
            "n_localizable_images": int(len(loc_pairs)),
            "presence_auroc": float(auroc) if np.isfinite(auroc) else None,
            "within_pos_loc_pairwise": float(np.mean(loc_pairs)) if loc_pairs else None,
            "within_pos_top1_in_mask": float(np.mean(top1_hits)) if top1_hits else None,
        }
        if return_per_image:
            per_img_loc[cname] = (np.asarray(kept_idx, dtype=np.int64), np.asarray(loc_pairs, dtype=np.float32))

    if return_per_image:
        out["_per_image_loc"] = per_img_loc
    return out


class ImagePropertyProbes(nn.Module):
    """Lightweight image-side auxiliary heads mapping 4x4 visual embeddings -> appearance + categories.

    Trained FIRST on true image 4x4 DINOv2-L16 embeddings (ordinary `adapter_train` images only),
    then FROZEN and attached directly to the EEG-predicted spatial representation so auxiliary
    gradients shape the visual embedding itself. Training-only (never required during EEG inference).
    """

    def __init__(self, in_dim: int = 1024, hidden_dim: int = 256) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.cell_in = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
        )
        self.spatial_conv = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.appearance_head = nn.Linear(hidden_dim, N_APPEARANCE_CHANNELS)
        self.category_head = nn.Linear(hidden_dim, N_CATEGORY_CHANNELS)

    def forward(self, grid_4x4: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`grid_4x4`: `(B, 16, D)` -> `(appearance_pred (B, 16, 8), category_logits (B, 16, 4))`."""
        b, p, _d = grid_4x4.shape
        assert p == 16, f"Expected 16 spatial cells (4x4), got {p}"
        h = self.cell_in(grid_4x4)  # (B, 16, H)
        h2d = h.transpose(1, 2).reshape(b, self.hidden_dim, 4, 4)
        h2d = h2d + F.gelu(self.spatial_conv(h2d))
        h = self.norm2(h2d.reshape(b, self.hidden_dim, 16).transpose(1, 2))
        return self.appearance_head(h), self.category_head(h)


class TokenOnlySpatialResidualHead(nn.Module):
    """Pure UBM-token multi-query spatial attention head with NO direct `z_global` input.

    Eliminates the semantic shortcut by forbidding direct global-semantic conditioning inside
    the residual branch. Any improvement over `T_frozen(z_global)` and over shuffled UBM tokens
    must come strictly from spatial information encoded in `ubm_tokens` `(B, S, token_dim)`.
    Output projection is strictly zero-initialized so `Z_spatial = T_frozen + delta_Z` starts
    identically at `T_frozen`.
    """

    def __init__(
        self,
        *,
        token_dim: int = 768,
        out_dim: int = 1024,
        n_cells: int = 16,
        n_heads: int = 8,
        hidden_dim: int = 512,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.token_dim = int(token_dim)
        self.out_dim = int(out_dim)
        self.n_cells = int(n_cells)

        self.tok_norm = nn.LayerNorm(token_dim)
        self.queries = nn.Parameter(torch.randn(1, n_cells, token_dim) * 0.02)
        self.attn = nn.MultiheadAttention(token_dim, n_heads, dropout=dropout, batch_first=True)
        self.post_norm = nn.LayerNorm(token_dim)
        self.mlp = nn.Sequential(
            nn.Linear(token_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.out_proj = nn.Linear(hidden_dim, out_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, ubm_tokens: torch.Tensor, _z_global: torch.Tensor | None = None) -> torch.Tensor:
        b = ubm_tokens.shape[0]
        kv = self.tok_norm(ubm_tokens)
        q = self.queries.expand(b, -1, -1)
        pooled, _ = self.attn(q, kv, kv, need_weights=False)
        h = self.mlp(self.post_norm(pooled))
        return self.out_proj(h)


class SpatialResidualHead(nn.Module):
    """Multi-query UBM spatial attention head conditioned on `z_global`, zero-initialized at output.

    Predicts a spatial correction `delta_Z` `(B, 16, out_dim)` from full UBM tokens `(B, S, 768)`
    plus global semantic embedding `z_global` `(B, global_dim)`. Output projection is strictly
    zero-initialized so `Z_spatial = T(z_global) + delta_Z` starts identically at the proven
    semantic-template baseline.
    """

    def __init__(
        self,
        *,
        token_dim: int = 768,
        global_dim: int = 1024,
        out_dim: int = 1024,
        n_cells: int = 16,
        n_heads: int = 8,
        hidden_dim: int = 512,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.token_dim = int(token_dim)
        self.global_dim = int(global_dim)
        self.out_dim = int(out_dim)
        self.n_cells = int(n_cells)

        self.tok_norm = nn.LayerNorm(token_dim)
        self.glob_cond = nn.Sequential(
            nn.LayerNorm(global_dim),
            nn.Linear(global_dim, token_dim),
            nn.GELU(),
        )
        self.queries = nn.Parameter(torch.randn(1, n_cells, token_dim) * 0.02)
        self.attn = nn.MultiheadAttention(token_dim, n_heads, dropout=dropout, batch_first=True)
        self.post_norm = nn.LayerNorm(token_dim)
        self.mlp = nn.Sequential(
            nn.Linear(token_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.out_proj = nn.Linear(hidden_dim, out_dim)
        # Zero-init final projection so delta_Z == 0 at initialization!
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, ubm_tokens: torch.Tensor, z_global: torch.Tensor) -> torch.Tensor:
        b = ubm_tokens.shape[0]
        kv = self.tok_norm(ubm_tokens)
        q_cond = self.glob_cond(z_global).unsqueeze(1)  # (B, 1, token_dim)
        q = self.queries.expand(b, -1, -1) + q_cond
        pooled, _ = self.attn(q, kv, kv, need_weights=False)
        h = self.mlp(self.post_norm(pooled))
        return self.out_proj(h)


class EnhancedSpatialDecoder(nn.Module):
    """Semantically initialized, spatially enhanced visual representation decoder.

    `Z_spatial = SemanticToSpatialMLP(z_global) + SpatialResidualHead(ubm_tokens, z_global)`
    Optionally predicts a compact extra low-level appearance subspace (`extra_dim > 0`) concatenated
    to the 1024-dim DINOv2-L16 grid if the true-DINOv2 probe audit indicates DINOv2-L16 cannot
    adequately carry low-level properties.
    """

    def __init__(
        self,
        *,
        token_dim: int = 768,
        global_dim: int = 1024,
        dino_dim: int = 1024,
        extra_dim: int = 0,
        n_cells: int = 16,
        template_hidden: int = 1024,
        residual_hidden: int = 512,
        n_heads: int = 8,
        dropout: float = 0.25,
        use_global_cond_in_residual: bool = False,
    ) -> None:
        super().__init__()
        self.token_dim = int(token_dim)
        self.global_dim = int(global_dim)
        self.dino_dim = int(dino_dim)
        self.extra_dim = int(extra_dim)
        self.out_dim = int(dino_dim + extra_dim)
        self.n_cells = int(n_cells)
        self.template_hidden = int(template_hidden)
        self.residual_hidden = int(residual_hidden)
        self.n_heads = int(n_heads)
        self.use_global_cond_in_residual = bool(use_global_cond_in_residual)

        grid_size = int(round(self.n_cells ** 0.5))
        if grid_size * grid_size != self.n_cells:
            raise ValueError(f"n_cells must be a perfect square, got {self.n_cells}")
        self.sem_template = SemanticToSpatialMLP(
            grid_size=grid_size,
            in_dim=global_dim,
            out_dim=self.out_dim,
            hidden=template_hidden,
        )
        if self.use_global_cond_in_residual:
            self.residual_head: nn.Module = SpatialResidualHead(
                token_dim=token_dim,
                global_dim=global_dim,
                out_dim=self.out_dim,
                n_cells=n_cells,
                n_heads=n_heads,
                hidden_dim=residual_hidden,
                dropout=dropout,
            )
        else:
            self.residual_head = TokenOnlySpatialResidualHead(
                token_dim=token_dim,
                out_dim=self.out_dim,
                n_cells=n_cells,
                n_heads=n_heads,
                hidden_dim=residual_hidden,
                dropout=dropout,
            )

    def freeze_template(self) -> None:
        """Freeze `sem_template` strictly so residual training cannot leak gradients into it."""
        for p in self.sem_template.parameters():
            p.requires_grad_(False)
        self.sem_template.eval()

    def forward_template(self, z_global: torch.Tensor) -> torch.Tensor:
        return self.sem_template(z_global)

    def forward_residual(
        self,
        ubm_tokens: torch.Tensor,
        z_global: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.use_global_cond_in_residual:
            if z_global is None:
                raise ValueError("z_global is required when use_global_cond_in_residual=True")
            return self.residual_head(ubm_tokens, z_global)
        return self.residual_head(ubm_tokens)

    def forward(
        self,
        ubm_tokens: torch.Tensor,
        z_global: torch.Tensor,
        *,
        return_components: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        t = self.sem_template(z_global)
        delta = self.forward_residual(ubm_tokens, z_global)
        z = t + delta
        if return_components:
            return z, t, delta
        return z


def compute_family_normalized_auxiliary_loss(
    pred_app_z: torch.Tensor,
    true_app_z: torch.Tensor,
    pred_cat_logits: torch.Tensor,
    true_cat: torch.Tensor,
    cat_valid_mask: torch.Tensor,
    *,
    active_category_mask: Sequence[bool] | torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute family-normalized appearance loss (raw + spatial residual) and masked category BCE."""
    # 1. Appearance loss: equal weight per feature family so repeated RGB/luminance don't dominate!
    fam_losses = []
    for _fname, (c0, c1) in APPEARANCE_FAMILIES.items():
        pf = pred_app_z[:, :, c0:c1]
        tf = true_app_z[:, :, c0:c1]
        l_raw = F.smooth_l1_loss(pf, tf)
        pf_res = pf - pf.mean(dim=1, keepdim=True)
        tf_res = tf - tf.mean(dim=1, keepdim=True)
        l_res = F.smooth_l1_loss(pf_res, tf_res)
        fam_losses.append(0.5 * l_raw + 0.5 * l_res)
    loss_app = torch.stack(fam_losses).mean()

    # 2. Category spatial occupancy loss: masked BCE normalized per valid & active category
    eff_mask = cat_valid_mask
    if active_category_mask is not None:
        am = torch.as_tensor(active_category_mask, dtype=cat_valid_mask.dtype, device=cat_valid_mask.device)
        if am.shape != (N_CATEGORY_CHANNELS,):
            raise ValueError(f"Expected active_category_mask shape ({N_CATEGORY_CHANNELS},), got {tuple(am.shape)}")
        eff_mask = cat_valid_mask * am.view(1, 1, N_CATEGORY_CHANNELS)
    bce = F.binary_cross_entropy_with_logits(pred_cat_logits, true_cat, reduction="none")  # (B, 16, 4)
    valid_per_cat = eff_mask.sum(dim=(0, 1))  # (4,)
    cat_losses = []
    for c_idx in range(N_CATEGORY_CHANNELS):
        if valid_per_cat[c_idx] > 0:
            cat_losses.append((bce[:, :, c_idx] * eff_mask[:, :, c_idx]).sum() / valid_per_cat[c_idx])
    if cat_losses:
        loss_cat = torch.stack(cat_losses).mean()
    else:
        loss_cat = pred_cat_logits.sum() * 0.0
    return loss_app, loss_cat


def compute_unexplained_residual_auxiliary_loss(
    pred_app_comb_z: torch.Tensor,
    pred_app_tmpl_z: torch.Tensor,
    true_app_z: torch.Tensor,
    pred_cat_logits: torch.Tensor,
    true_cat: torch.Tensor,
    cat_valid_mask: torch.Tensor,
    *,
    active_category_mask: Sequence[bool] | torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Explicitly supervise appearance residuals UNEXPLAINED by the frozen semantic template.

    Targets `unexplained_true = true_app_z - pred_app_tmpl_z.detach()` with
    `unexplained_pred = pred_app_comb_z - pred_app_tmpl_z.detach()` (both per-cell and
    within-image centered spatial residual), normalized equally across appearance families.
    """
    tmpl_det = pred_app_tmpl_z.detach()
    delta_pred = pred_app_comb_z - tmpl_det
    delta_true = true_app_z - tmpl_det

    fam_losses = []
    for _fname, (c0, c1) in APPEARANCE_FAMILIES.items():
        dp = delta_pred[:, :, c0:c1]
        dt = delta_true[:, :, c0:c1]
        l_cell = F.smooth_l1_loss(dp, dt)
        dp_sp = dp - dp.mean(dim=1, keepdim=True)
        dt_sp = dt - dt.mean(dim=1, keepdim=True)
        l_sp = F.smooth_l1_loss(dp_sp, dt_sp)
        fam_losses.append(0.5 * l_cell + 0.5 * l_sp)
    loss_app_res = torch.stack(fam_losses).mean()

    eff_mask = cat_valid_mask
    if active_category_mask is not None:
        am = torch.as_tensor(active_category_mask, dtype=cat_valid_mask.dtype, device=cat_valid_mask.device)
        if am.shape != (N_CATEGORY_CHANNELS,):
            raise ValueError(f"Expected active_category_mask shape ({N_CATEGORY_CHANNELS},), got {tuple(am.shape)}")
        eff_mask = cat_valid_mask * am.view(1, 1, N_CATEGORY_CHANNELS)
    bce = F.binary_cross_entropy_with_logits(pred_cat_logits, true_cat, reduction="none")
    valid_per_cat = eff_mask.sum(dim=(0, 1))
    cat_losses = []
    for c_idx in range(N_CATEGORY_CHANNELS):
        if valid_per_cat[c_idx] > 0:
            cat_losses.append((bce[:, :, c_idx] * eff_mask[:, :, c_idx]).sum() / valid_per_cat[c_idx])
    loss_cat = torch.stack(cat_losses).mean() if cat_losses else pred_cat_logits.sum() * 0.0
    return loss_app_res, loss_cat


def evaluate_unexplained_residual_r2(
    pred_app_comb: np.ndarray,
    pred_app_tmpl: np.ndarray,
    true_app: np.ndarray,
) -> dict[str, Any]:
    """Measure single-trial R² on appearance residuals unexplained by the frozen semantic template."""
    d_pred = np.asarray(pred_app_comb, dtype=np.float32) - np.asarray(pred_app_tmpl, dtype=np.float32)
    d_true = np.asarray(true_app, dtype=np.float32) - np.asarray(pred_app_tmpl, dtype=np.float32)
    # Within-image spatial residuals of the unexplained residual
    d_pred_sp = d_pred - d_pred.mean(axis=1, keepdims=True)
    d_true_sp = d_true - d_true.mean(axis=1, keepdims=True)

    per_family: dict[str, dict[str, float]] = {}
    cell_r2s, sp_r2s = [], []
    for fname, (c0, c1) in APPEARANCE_FAMILIES.items():
        yt = d_true[:, :, c0:c1]
        yp = d_pred[:, :, c0:c1]
        ss_res = float(np.sum((yt - yp) ** 2))
        ss_tot = float(np.sum(yt ** 2))
        r2_cell = 1.0 - ss_res / max(ss_tot, 1e-8)

        yts = d_true_sp[:, :, c0:c1]
        yps = d_pred_sp[:, :, c0:c1]
        ss_res_s = float(np.sum((yts - yps) ** 2))
        ss_tot_s = float(np.sum(yts ** 2))
        r2_sp = 1.0 - ss_res_s / max(ss_tot_s, 1e-8)

        per_family[fname] = {
            "unexplained_cell_r2": float(r2_cell),
            "unexplained_spatial_residual_r2": float(r2_sp),
        }
        cell_r2s.append(r2_cell)
        sp_r2s.append(r2_sp)
    return {
        "macro_unexplained_cell_r2": float(np.mean(cell_r2s)),
        "macro_unexplained_spatial_residual_r2": float(np.mean(sp_r2s)),
        "per_family": per_family,
    }


def save_enhanced_spatial_artifact(
    out_dir: Path,
    *,
    decoder: EnhancedSpatialDecoder,
    target_stats: Mapping[str, np.ndarray],
    global_in_stats: Mapping[str, np.ndarray],
    compatibility: Mapping[str, Any],
    latent_adapter: SpatialLatentAdapter | None = None,
    latent_stats: Mapping[str, np.ndarray] | None = None,
    generator_spatial_config: Mapping[str, Any] | None = None,
    extra_metrics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Export strict schema-2 enhanced spatial artifact bundle (decoupled from training probes)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    for k, v in decoder.state_dict().items():
        tensors[f"decoder.{k}"] = v.detach().cpu().contiguous()
    for k, v in target_stats.items():
        tensors[f"target_stats.{k}"] = torch.as_tensor(v, dtype=torch.float32).clone().contiguous()
    for k, v in global_in_stats.items():
        tensors[f"global_in_stats.{k}"] = torch.as_tensor(v, dtype=torch.float32).clone().contiguous()

    has_latent = latent_adapter is not None and latent_stats is not None
    if has_latent:
        assert latent_adapter is not None and latent_stats is not None
        for k, v in latent_adapter.state_dict().items():
            tensors[f"latent_adapter.{k}"] = v.detach().cpu().clone().contiguous()
        for k, v in latent_stats.items():
            tensors[f"latent_stats.{k}"] = torch.as_tensor(v, dtype=torch.float32).clone().contiguous()

    st_path = out_dir / "enhanced_spatial.safetensors"
    with atomic_path(st_path) as tmp:
        save_file(tensors, str(tmp))
    tensor_sha = hashlib.sha256(st_path.read_bytes()).hexdigest()

    cfg = {
        "schema": 2,
        "artifact_kind": "stage6_revised_enhanced_spatial",
        "compatibility": dict(compatibility),
        "decoder_config": {
            "token_dim": decoder.token_dim,
            "global_dim": decoder.global_dim,
            "dino_dim": decoder.dino_dim,
            "extra_dim": decoder.extra_dim,
            "out_dim": decoder.out_dim,
            "n_cells": decoder.n_cells,
            "template_hidden": decoder.template_hidden,
            "residual_hidden": decoder.residual_hidden,
            "n_heads": decoder.n_heads,
            "use_global_cond_in_residual": bool(decoder.use_global_cond_in_residual),
        },
        "has_latent_adapter": bool(has_latent),
        "generator_spatial_config": dict(generator_spatial_config or {}),
        "tensor_file": st_path.name,
        "tensor_sha256": tensor_sha,
        "metrics": dict(extra_metrics or {}),
    }
    cfg_path = out_dir / "spatial_config.json"
    with atomic_path(cfg_path) as tmp:
        tmp.write_text(json.dumps(cfg, indent=2) + "\n")
    return cfg


class LoadedEnhancedSpatialArtifact:
    """Standalone loader for the revised Stage 6 enhanced spatial artifact (zero probe dependencies)."""

    def __init__(self, artifact_dir: Path, device: str = "cpu") -> None:
        self.artifact_dir = Path(artifact_dir)
        self.device = torch.device(device)
        self.config = json.loads((self.artifact_dir / "spatial_config.json").read_text())
        if self.config.get("artifact_kind") != "stage6_revised_enhanced_spatial":
            raise ValueError(f"Not a revised enhanced spatial artifact: {self.artifact_dir}")
        st_path = self.artifact_dir / self.config["tensor_file"]
        actual_sha = hashlib.sha256(st_path.read_bytes()).hexdigest()
        if actual_sha != self.config["tensor_sha256"]:
            raise ValueError(f"Enhanced spatial tensor checksum mismatch in {st_path}")
        raw = load_file(str(st_path), device="cpu")

        dcfg = self.config["decoder_config"]
        self.decoder = EnhancedSpatialDecoder(
            token_dim=int(dcfg.get("token_dim", 768)),
            global_dim=int(dcfg["global_dim"]),
            dino_dim=int(dcfg["dino_dim"]),
            extra_dim=int(dcfg["extra_dim"]),
            n_cells=int(dcfg["n_cells"]),
            template_hidden=int(dcfg.get("template_hidden", 1024)),
            residual_hidden=int(dcfg.get("residual_hidden", 512)),
            n_heads=int(dcfg.get("n_heads", 8)),
            use_global_cond_in_residual=bool(dcfg.get("use_global_cond_in_residual", True)),
        ).to(self.device)
        self.decoder.load_state_dict(
            {k.removeprefix("decoder."): v for k, v in raw.items() if k.startswith("decoder.")}
        )
        self.decoder.eval()

        self.target_mean = raw["target_stats.mean"].to(self.device)
        self.target_std = raw["target_stats.std"].to(self.device)
        self.glob_mean = raw["global_in_stats.mean"].to(self.device)
        self.glob_std = raw["global_in_stats.std"].to(self.device)

        self.latent_adapter: SpatialLatentAdapter | None = None
        if self.config.get("has_latent_adapter", False):
            self.latent_adapter = SpatialLatentAdapter(
                in_dim=int(dcfg["out_dim"]), grid_size=4, latent_channels=4
            ).to(self.device)
            self.latent_adapter.load_state_dict(
                {k.removeprefix("latent_adapter."): v for k, v in raw.items() if k.startswith("latent_adapter.")}
            )
            self.latent_adapter.eval()
            self.lat_in_mean = raw["latent_stats.in_mean"].to(self.device)
            self.lat_in_std = raw["latent_stats.in_std"].to(self.device)
            self.lat_out_mean = raw["latent_stats.out_mean"].to(self.device)
            self.lat_out_std = raw["latent_stats.out_std"].to(self.device)

    @torch.no_grad()
    def predict_enhanced_native(
        self, ubm_tokens: torch.Tensor, z_global_native: torch.Tensor
    ) -> torch.Tensor:
        zg_z = (z_global_native.to(self.device, dtype=torch.float32) - self.glob_mean) / self.glob_std
        pred_z = self.decoder(ubm_tokens.to(self.device, dtype=torch.float32), zg_z)
        return pred_z * self.target_std + self.target_mean

    @torch.no_grad()
    def predict_sdxl_latent(self, enhanced_native: torch.Tensor) -> torch.Tensor:
        if self.latent_adapter is None:
            raise RuntimeError("This spatial artifact does not contain a trained latent adapter")
        z = (enhanced_native.to(self.device, dtype=torch.float32) - self.lat_in_mean) / self.lat_in_std
        return self.latent_adapter(z) * self.lat_out_std + self.lat_out_mean

    @torch.no_grad()
    def predict_enhanced_and_latent(
        self, ubm_tokens: torch.Tensor, z_global_native: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        enh = self.predict_enhanced_native(ubm_tokens, z_global_native)
        lat = self.predict_sdxl_latent(enh)
        return enh, lat
