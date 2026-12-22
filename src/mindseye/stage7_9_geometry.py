"""Stage 7.9 — Spatial Geometry Diagnostics, Differentiable Latent/Spatial Losses,
CLIP ViT-H Text-Based Semantic Probing, and Leak-Free Repetition-Aware Supervision.

Strictly preserves the existing Stage 7.6b-repair inference architecture
(UBM L12 + LoRA -> AttentivePool -> Direct L12 global + 16-query 4x4 spatial ->
reconstruct_native_base_latent -> frozen DiT-DH-XL + Base RAE) and zero sealed access.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mindseye.stage5_ubm import _flatten_tokens, _real_tokens
from mindseye.stage7_1_unified_base import (
    build_multisubject_unique_stimulus_batches,
    deterministic_seed,
    upsample_spatial_grid_tokens,
)
from mindseye.stage7_7_diagnostics import dct2_spatial_4x4, make_orthonormal_dct2_matrix
from mindseye.stage7_8_information import NON_DC_MODES_15
from mindseye.stage7_8_spectral import MODES_S1, MODES_S2

# Occipital / parieto-occipital visual electrodes vs frontal electrodes (63-ch 10-20 THINGS-EEG2)
POSTERIOR_VISUAL_CHANNELS: tuple[str, ...] = ("O1", "Oz", "O2", "PO7", "PO3", "POz", "PO4", "PO8")
FRONTAL_CHANNELS: tuple[str, ...] = (
    "Fp1", "Fp2", "AF7", "AF3", "AFz", "AF4", "AF8", "F7", "F5", "F3", "F1", "F2", "F4", "F6", "F8", "FCz"
)

# 15 non-DC 4x4 DCT frequency groups by Manhattan frequency (u + v)
DCT_FREQ_GROUPS: dict[str, tuple[tuple[int, int], ...]] = {
    "low_uv1": tuple((u, v) for (u, v) in NON_DC_MODES_15 if (u + v) == 1),      # 2 modes: (0,1), (1,0)
    "mid_uv2": tuple((u, v) for (u, v) in NON_DC_MODES_15 if (u + v) == 2),      # 3 modes: (1,1), (0,2), (2,0)
    "high_uv3plus": tuple((u, v) for (u, v) in NON_DC_MODES_15 if (u + v) >= 3), # 10 modes
}

CLIP_TEXT_TEMPLATES: tuple[str, ...] = (
    "a photo of a {}",
    "a photograph of a {}",
    "an image of a {}",
    "{}",
)

# Stage 7.9 CLIP-text supercategory prompts: retracted, see `assign_supercategories_text_only`.
THINGS_SUPERCATEGORY_PROMPTS: dict[str, tuple[str, ...]] = {
    "animal": (
        "an animal, mammal, bird, fish, insect, or reptile",
        "a living creature or wildlife animal",
    ),
    "food_drink": (
        "food, fruit, vegetable, meal, dessert, snack, or beverage",
        "something edible to eat or drink",
    ),
    "vehicle": (
        "a vehicle, car, truck, airplane, boat, bicycle, or transportation machine",
        "a mode of transport or vehicle",
    ),
    "tool_hardware": (
        "a hand tool, hardware item, weapon, or mechanical instrument",
        "a tool used for building, cutting, or repairing",
    ),
    "clothing_accessory": (
        "clothing, apparel, footwear, hat, bag, or wearable accessory",
        "something worn on the human body",
    ),
    "furniture_household": (
        "furniture, kitchenware, container, or household home object",
        "an indoor household item or piece of furniture",
    ),
    "plant_nature": (
        "a plant, flower, tree, natural landscape object, or rock",
        "a natural botanical or outdoor geological object",
    ),
    "body_face_part": (
        "a human body part, face, hand, foot, or anatomical feature",
        "part of a human body or face",
    ),
    "electronic_device": (
        "an electronic device, computer, appliance, camera, or gadget",
        "an electrical machine or technology device",
    ),
    "music_sport_toy": (
        "a musical instrument, sports equipment, game, or toy",
        "an object for music, sports, or play",
    ),
}

ANIMACY_LIVING_CATEGORIES: frozenset[str] = frozenset({"animal", "plant_nature"})
ANIMACY_ANIMAL_CATEGORIES: frozenset[str] = frozenset({"animal"})


# ---------------------------------------------------------------------------
# Helpers: Effective Rank & Differentiable PyTorch 4x4 2D DCT
# ---------------------------------------------------------------------------


def effective_rank_and_pr_from_matrix(X: np.ndarray) -> tuple[float, float]:
    """Effective rank exp(H(p)) and participation ratio of singular values squared of `[M, D]`."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        return 0.0, 0.0
    xc = arr - arr.mean(axis=0, keepdims=True)
    # Use smaller Gram to avoid large OpenBLAS SVD stalls
    if xc.shape[0] <= xc.shape[1]:
        G = xc @ xc.T
    else:
        G = xc.T @ xc
    G = 0.5 * (G + G.T)
    eigs = np.linalg.eigvalsh(G)
    pos = eigs[eigs > 1e-12 * max(float(eigs.max()), 1e-18)]
    if pos.size == 0:
        return 0.0, 0.0
    s = float(pos.sum())
    p = pos / s
    er = float(np.exp(-np.sum(p * np.log(np.maximum(p, 1e-30)))))
    pr = float((s * s) / max(float(np.sum(pos * pos)), 1e-30))
    return er, pr


def _dct4_torch_matrix(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.as_tensor(make_orthonormal_dct2_matrix(4), device=device, dtype=dtype)


def dct2_spatial_4x4_torch(spatial_4x4: torch.Tensor) -> torch.Tensor:
    """Differentiable orthonormal 2D DCT-II on `[B, 16, D]` or `[B, 4, 4, D]` -> `[B, 4, 4, D]`."""
    if spatial_4x4.ndim == 3:
        b, n_tok, d = spatial_4x4.shape
        if n_tok != 16:
            raise ValueError(f"Expected 16 spatial tokens, got {n_tok}")
        x = spatial_4x4.reshape(b, 4, 4, d)
    elif spatial_4x4.ndim == 4 and spatial_4x4.shape[1] == 4 and spatial_4x4.shape[2] == 4:
        x = spatial_4x4
    else:
        raise ValueError(f"Expected [B, 16, D] or [B, 4, 4, D], got {tuple(spatial_4x4.shape)}")
    C = _dct4_torch_matrix(x.device, x.dtype)
    return torch.einsum("iu,buvd,jv->bijd", C, x, C)


def extract_non_dc_15_dct_torch(spatial_4x4: torch.Tensor) -> torch.Tensor:
    """Differentiable extraction of the 15 non-DC 4x4 DCT modes `[B, 15, D]` in `NON_DC_MODES_15` order."""
    coeff = dct2_spatial_4x4_torch(spatial_4x4)
    return torch.stack([coeff[:, u, v, :] for (u, v) in NON_DC_MODES_15], dim=1)


# ---------------------------------------------------------------------------
# 7.9A Block 1: SpatialTokenHead Collapse, Diversity, RMS & 15-Mode DCT Audit
# ---------------------------------------------------------------------------


@torch.no_grad()
def inspect_spatial_token_head_batch(
    spatial_head: nn.Module,
    tokens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run `SpatialTokenHead` without modifying it, returning `(out [B, 16, D], attn_weights [B, H, 16, T])`."""
    x = _flatten_tokens(tokens).to(dtype=spatial_head.queries.dtype)
    query = spatial_head.queries.expand(x.shape[0], -1, -1)
    padding = ~_real_tokens(x)
    padding = padding & ~padding.all(dim=1, keepdim=True)
    pooled, attn_w = spatial_head.attn(
        query, x, x, key_padding_mask=padding, need_weights=True, average_attn_weights=False
    )
    out = spatial_head.out(pooled)
    return out, attn_w


def audit_spatial_token_head(
    *,
    spatial_head: nn.Module,
    tokens_samples: torch.Tensor,
    pred_spatial_native: np.ndarray,
    gt_spatial_native: np.ndarray,
    channel_names: Sequence[str],
    batch_size: int = 256,
) -> dict[str, Any]:
    """Comprehensive Stage 7.9A diagnostic for `SpatialTokenHead` collapse, RMS & 15-mode DCT quality.

    Args:
        spatial_head: `SpatialTokenHead` module (e.g. `stack.head.l12_spatial`).
        tokens_samples: `[N, 63, 768]` UBM tokens (on CPU or CUDA; moved to head device per batch).
        pred_spatial_native: `[N, 16, 768]` inverse-standardized predicted spatial tokens BEFORE zero-mean.
        gt_spatial_native: `[N, 16, 768]` ground-truth 4x4 spatial residual tokens.
        channel_names: 63 10-20 channel names aligned with token axis 1.
    """
    dev = spatial_head.queries.device
    spatial_head.eval()

    # 1. Learned query parameter geometry ([16, D])
    q_param = spatial_head.queries.detach().float().cpu().squeeze(0).numpy()  # [16, D]
    q_norms = np.linalg.norm(q_param, axis=1)
    q_unit = q_param / np.maximum(q_norms[:, None], 1e-12)
    q_cos_mat = q_unit @ q_unit.T
    off_mask = ~np.eye(q_cos_mat.shape[0], dtype=bool)
    q_off = q_cos_mat[off_mask]
    q_er, q_pr = effective_rank_and_pr_from_matrix(q_param)

    # 2. Attention distributions over the 63 electrodes across all samples
    n = int(tokens_samples.shape[0])
    attn_mean_heads_list: list[np.ndarray] = []
    ent_per_head_list: list[np.ndarray] = []
    ent_avg_head_list: list[np.ndarray] = []

    for start in range(0, n, int(batch_size)):
        tb = tokens_samples[start : start + int(batch_size)].to(dev)
        _, aw = inspect_spatial_token_head_batch(spatial_head, tb)  # [B, H, 16, T]
        aw_f = aw.detach().float().cpu().numpy()
        # Per-head entropy: [B, H, 16]
        ent_h = -np.sum(aw_f * np.log(np.maximum(aw_f, 1e-12)), axis=-1)
        ent_per_head_list.append(ent_h)
        aw_m = aw_f.mean(axis=1)  # [B, 16, T]
        ent_m = -np.sum(aw_m * np.log(np.maximum(aw_m, 1e-12)), axis=-1)
        ent_avg_head_list.append(ent_m)
        attn_mean_heads_list.append(aw_m)

    aw_all = np.concatenate(attn_mean_heads_list, axis=0)  # [N, 16, T]
    ent_h_all = np.concatenate(ent_per_head_list, axis=0)  # [N, H, 16]
    ent_m_all = np.concatenate(ent_avg_head_list, axis=0)  # [N, 16]
    n_tok = int(aw_all.shape[-1])
    max_ent = math.log(max(n_tok, 2))

    # Mean attention map per query across samples: [16, T]
    mean_map = aw_all.mean(axis=0)  # [16, T]
    # Pairwise cosine similarity between the 16 query attention maps (computed per sample, then averaged)
    aw_unit = aw_all / np.maximum(np.linalg.norm(aw_all, axis=-1, keepdims=True), 1e-12)
    sample_map_cos = np.einsum("bqt,bkt->bqk", aw_unit, aw_unit)  # [N, 16, 16]
    mean_sample_map_cos = sample_map_cos.mean(axis=0)
    map_cos_off = mean_sample_map_cos[off_mask]

    # Pairwise total-variation distance between query attention distributions on mean map
    tv_vals: list[float] = []
    for i in range(mean_map.shape[0]):
        for j in range(i + 1, mean_map.shape[0]):
            tv_vals.append(float(0.5 * np.sum(np.abs(mean_map[i] - mean_map[j]))))

    # Anatomical attention concentration (posterior visual vs frontal)
    ch_to_idx = {str(c): i for i, c in enumerate(channel_names)}
    post_idx = [ch_to_idx[c] for c in POSTERIOR_VISUAL_CHANNELS if c in ch_to_idx]
    front_idx = [ch_to_idx[c] for c in FRONTAL_CHANNELS if c in ch_to_idx]
    post_mass = float(mean_map[:, post_idx].sum(axis=1).mean()) if post_idx else 0.0
    front_mass = float(mean_map[:, front_idx].sum(axis=1).mean()) if front_idx else 0.0
    per_tok_mean_attn = mean_map.mean(axis=0)  # [T]
    top_tok_order = np.argsort(per_tok_mean_attn)[::-1][:10]
    top_attended_channels = [
        {"channel": str(channel_names[i]) if i < len(channel_names) else f"tok_{i}", "token_idx": int(i), "mean_weight": float(per_tok_mean_attn[i])}
        for i in top_tok_order
    ]

    # 3. Spatial token variance, RMS & effective rank BEFORE and AFTER zero-mean subtraction
    ps_raw = np.asarray(pred_spatial_native, dtype=np.float64)
    gs_raw = np.asarray(gt_spatial_native, dtype=np.float64)
    if ps_raw.ndim == 2:
        ps_raw = ps_raw.reshape(ps_raw.shape[0], 16, -1)
    if gs_raw.ndim == 2:
        gs_raw = gs_raw.reshape(gs_raw.shape[0], 16, -1)
    ps_zm = ps_raw - ps_raw.mean(axis=1, keepdims=True)
    gs_zm = gs_raw - gs_raw.mean(axis=1, keepdims=True)

    rms_pred_before_zm = float(np.sqrt(np.mean(ps_raw ** 2)))
    rms_pred_after_zm = float(np.sqrt(np.mean(ps_zm ** 2)))
    rms_gt_before_zm = float(np.sqrt(np.mean(gs_raw ** 2)))
    rms_gt_after_zm = float(np.sqrt(np.mean(gs_zm ** 2)))

    var_before_zm = float(np.mean(ps_raw ** 2))
    var_after_zm = float(np.mean(ps_zm ** 2))
    frac_energy_removed_by_zm = float(1.0 - var_after_zm / max(var_before_zm, 1e-18))

    # Per-image effective rank of the 16 spatial tokens (before & after zero-mean)
    er_before_list: list[float] = []
    er_after_list: list[float] = []
    er_gt_list: list[float] = []
    step_sub = max(1, n // 256)
    for i in range(0, n, step_sub):
        eb, _ = effective_rank_and_pr_from_matrix(ps_raw[i])
        ea, _ = effective_rank_and_pr_from_matrix(ps_zm[i])
        eg, _ = effective_rank_and_pr_from_matrix(gs_zm[i])
        er_before_list.append(eb)
        er_after_list.append(ea)
        er_gt_list.append(eg)

    # Flattened centered cosine (before & after zero-mean)
    ps_f = ps_zm.reshape(n, -1)
    gs_f = gs_zm.reshape(n, -1)
    ps_fc = ps_f - ps_f.mean(axis=0, keepdims=True)
    gs_fc = gs_f - gs_f.mean(axis=0, keepdims=True)
    flat_cos = float(
        np.mean(
            np.sum(ps_f * gs_f, axis=1)
            / np.maximum(np.linalg.norm(ps_f, axis=1) * np.linalg.norm(gs_f, axis=1), 1e-12)
        )
    )
    centered_flat_cos = float(
        np.mean(
            np.sum(ps_fc * gs_fc, axis=1)
            / np.maximum(np.linalg.norm(ps_fc, axis=1) * np.linalg.norm(gs_fc, axis=1), 1e-12)
        )
    )
    scale_pre_zm = float(rms_gt_before_zm / max(rms_pred_before_zm, 1e-12))
    scale_post_zm = float(rms_gt_after_zm / max(rms_pred_after_zm, 1e-12))
    mse_optimal_post_zm_scale = float(
        np.sum(ps_f * gs_f) / max(float(np.sum(ps_f * ps_f)), 1e-18)
    )

    # 4. Held-out per-mode correlation, OOS R^2 & energy distribution across all 15 DCT modes
    p_dct = dct2_spatial_4x4(ps_zm)
    g_dct = dct2_spatial_4x4(gs_zm)
    per_mode: dict[str, dict[str, float]] = {}
    tot_p_e = 0.0
    tot_g_e = 0.0
    raw_pe: dict[str, float] = {}
    raw_ge: dict[str, float] = {}
    for (u, v) in NON_DC_MODES_15:
        k = f"({u},{v})"
        pm = p_dct[:, u, v, :]
        gm = g_dct[:, u, v, :]
        pe = float(np.mean(np.sum(pm ** 2, axis=1)))
        ge = float(np.mean(np.sum(gm ** 2, axis=1)))
        raw_pe[k] = pe
        raw_ge[k] = ge
        tot_p_e += pe
        tot_g_e += ge

        pm_c = pm - pm.mean(axis=0, keepdims=True)
        gm_c = gm - gm.mean(axis=0, keepdims=True)
        den = float(np.sqrt(max(np.sum(pm_c ** 2) * np.sum(gm_c ** 2), 1e-24)))
        corr = float(np.sum(pm_c * gm_c) / den) if den > 1e-18 else 0.0
        # Per-image mode cosine
        m_cos = float(
            np.mean(
                np.sum(pm * gm, axis=1)
                / np.maximum(np.linalg.norm(pm, axis=1) * np.linalg.norm(gm, axis=1), 1e-12)
            )
        )
        r2 = float(1.0 - np.sum((pm - gm) ** 2) / max(np.sum(gm_c ** 2), 1e-18))
        rms_ratio = float(math.sqrt(pe) / max(math.sqrt(ge), 1e-12))
        per_mode[k] = {
            "pearson_r": corr,
            "mean_cosine": m_cos,
            "oos_r2": r2,
            "pred_rms_over_gt_rms": rms_ratio,
            "pred_energy_mean": pe,
            "gt_energy_mean": ge,
        }
    for k in per_mode:
        per_mode[k]["pred_energy_frac"] = float(raw_pe[k] / max(tot_p_e, 1e-18))
        per_mode[k]["gt_energy_frac"] = float(raw_ge[k] / max(tot_g_e, 1e-18))

    group_summary: dict[str, dict[str, float]] = {}
    for gname, modes in DCT_FREQ_GROUPS.items():
        keys = [f"({u},{v})" for (u, v) in modes]
        group_summary[gname] = {
            "n_modes": len(keys),
            "mean_pearson_r": float(np.mean([per_mode[k]["pearson_r"] for k in keys])),
            "mean_cosine": float(np.mean([per_mode[k]["mean_cosine"] for k in keys])),
            "mean_oos_r2": float(np.mean([per_mode[k]["oos_r2"] for k in keys])),
            "pred_energy_frac_sum": float(np.sum([per_mode[k]["pred_energy_frac"] for k in keys])),
            "gt_energy_frac_sum": float(np.sum([per_mode[k]["gt_energy_frac"] for k in keys])),
            "mean_pred_over_gt_rms": float(np.mean([per_mode[k]["pred_rms_over_gt_rms"] for k in keys])),
        }

    return {
        "n_samples": n,
        "query_geometry": {
            "query_norm_mean": float(q_norms.mean()),
            "query_norm_std": float(q_norms.std()),
            "pairwise_cos_mean": float(q_off.mean()),
            "pairwise_cos_std": float(q_off.std()),
            "pairwise_cos_max": float(q_off.max()),
            "pairwise_cos_min": float(q_off.min()),
            "query_eff_rank": float(q_er),
            "query_pr": float(q_pr),
        },
        "attention_diversity": {
            "n_tokens": n_tok,
            "uniform_max_entropy_nats": float(max_ent),
            "per_head_entropy_mean_nats": float(ent_h_all.mean()),
            "per_head_entropy_norm_01": float(ent_h_all.mean() / max_ent),
            "avg_head_entropy_mean_nats": float(ent_m_all.mean()),
            "avg_head_entropy_norm_01": float(ent_m_all.mean() / max_ent),
            "per_query_avg_head_entropy_norm_01": [float(v / max_ent) for v in ent_m_all.mean(axis=0)],
            "attn_map_pairwise_cos_mean": float(map_cos_off.mean()),
            "attn_map_pairwise_cos_min": float(map_cos_off.min()),
            "attn_map_pairwise_cos_max": float(map_cos_off.max()),
            "attn_map_pairwise_tv_mean": float(np.mean(tv_vals)) if tv_vals else 0.0,
            "posterior_visual_8ch_mass": post_mass,
            "frontal_16ch_mass": front_mass,
            "top_10_attended_channels": top_attended_channels,
        },
        "amplitude_and_rank": {
            "rms_pred_before_zm": rms_pred_before_zm,
            "rms_pred_after_zm": rms_pred_after_zm,
            "rms_gt_before_zm": rms_gt_before_zm,
            "rms_gt_after_zm": rms_gt_after_zm,
            "frac_pred_energy_removed_by_zero_mean": frac_energy_removed_by_zm,
            "scale_uncapped_pre_zm": scale_pre_zm,
            "scale_uncapped_post_zm": scale_post_zm,
            "mse_optimal_post_zm_scale": mse_optimal_post_zm_scale,
            "spatial_raw_cosine": flat_cos,
            "spatial_centered_cosine": centered_flat_cos,
            "per_image_16tok_eff_rank_before_zm": float(np.mean(er_before_list)),
            "per_image_16tok_eff_rank_after_zm": float(np.mean(er_after_list)),
            "per_image_16tok_eff_rank_gt": float(np.mean(er_gt_list)),
        },
        "dct_15_modes": per_mode,
        "dct_freq_groups": group_summary,
    }


# ---------------------------------------------------------------------------
# 7.9A Block 2: Multi-Objective Gradient Magnitude & Pairwise Conflict Audit
# ---------------------------------------------------------------------------


def _flat_grad_vector(loss: torch.Tensor, params: Sequence[nn.Parameter]) -> torch.Tensor:
    active = [p for p in params if p.requires_grad]
    if not active:
        return torch.zeros(1, dtype=torch.float32, device=loss.device)
    grads = torch.autograd.grad(loss, active, retain_graph=True, allow_unused=True)
    pieces = [
        (g.detach().float().reshape(-1) if g is not None else torch.zeros_like(p, dtype=torch.float32).reshape(-1))
        for g, p in zip(grads, active)
    ]
    return torch.cat(pieces, dim=0)


def compute_pairwise_gradient_conflicts(
    named_losses: Mapping[str, tuple[torch.Tensor, float]],
    param_groups: Mapping[str, Sequence[nn.Parameter]],
) -> dict[str, Any]:
    """Compute exact per-loss gradient norms & full pairwise cosine matrices per parameter group.

    Args:
        named_losses: `{loss_name: (loss_tensor, loss_weight)}`.
        param_groups: `{group_name: list_of_trainable_parameters}`.
    """
    loss_names = list(named_losses.keys())
    out: dict[str, Any] = {}
    for gname, params in param_groups.items():
        vecs_unweighted: dict[str, torch.Tensor] = {}
        norms_unweighted: dict[str, float] = {}
        norms_weighted: dict[str, float] = {}
        for lname in loss_names:
            lt, w = named_losses[lname]
            v = _flat_grad_vector(lt, params)
            vecs_unweighted[lname] = v
            nrm = float(v.norm().item())
            norms_unweighted[lname] = nrm
            norms_weighted[lname] = nrm * abs(float(w))

        cos_mat: dict[str, dict[str, float]] = {}
        for a in loss_names:
            cos_mat[a] = {}
            va = vecs_unweighted[a]
            na = norms_unweighted[a]
            for b in loss_names:
                vb = vecs_unweighted[b]
                nb = norms_unweighted[b]
                if na > 1e-12 and nb > 1e-12:
                    cos_mat[a][b] = float(torch.dot(va, vb).item() / (na * nb))
                else:
                    cos_mat[a][b] = 0.0

        # Total weighted gradient norm & alignment of each loss with total weighted gradient
        total_v = sum(float(named_losses[ln][1]) * vecs_unweighted[ln] for ln in loss_names)
        tot_n = float(total_v.norm().item())
        cos_with_total = {
            ln: (
                float(torch.dot(vecs_unweighted[ln], total_v).item() / (norms_unweighted[ln] * tot_n))
                if norms_unweighted[ln] > 1e-12 and tot_n > 1e-12
                else 0.0
            )
            for ln in loss_names
        }
        out[gname] = {
            "n_params": int(sum(p.numel() for p in params if p.requires_grad)),
            "grad_norm_unweighted": norms_unweighted,
            "grad_norm_weighted": norms_weighted,
            "total_weighted_grad_norm": tot_n,
            "cos_with_total_grad": cos_with_total,
            "pairwise_cosine": cos_mat,
        }
    return out


def aggregate_gradient_conflict_batches(batch_reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Average gradient conflict reports cleanly across multiple mini-batches."""
    if not batch_reports:
        return {}
    gnames = list(batch_reports[0].keys())
    out: dict[str, Any] = {}
    for gn in gnames:
        lnames = list(batch_reports[0][gn]["grad_norm_unweighted"].keys())
        out[gn] = {
            "n_batches": len(batch_reports),
            "n_params": int(batch_reports[0][gn]["n_params"]),
            "grad_norm_unweighted_mean": {
                ln: float(np.mean([r[gn]["grad_norm_unweighted"][ln] for r in batch_reports])) for ln in lnames
            },
            "grad_norm_weighted_mean": {
                ln: float(np.mean([r[gn]["grad_norm_weighted"][ln] for r in batch_reports])) for ln in lnames
            },
            "total_weighted_grad_norm_mean": float(
                np.mean([r[gn]["total_weighted_grad_norm"] for r in batch_reports])
            ),
            "cos_with_total_grad_mean": {
                ln: float(np.mean([r[gn]["cos_with_total_grad"][ln] for r in batch_reports])) for ln in lnames
            },
            "pairwise_cosine_mean": {
                a: {
                    b: float(np.mean([r[gn]["pairwise_cosine"][a][b] for r in batch_reports]))
                    for b in lnames
                }
                for a in lnames
            },
            "pairwise_cosine_std": {
                a: {
                    b: float(np.std([r[gn]["pairwise_cosine"][a][b] for r in batch_reports]))
                    for b in lnames
                }
                for a in lnames
            },
        }
    return out


# ---------------------------------------------------------------------------
# 7.9A Block 3: 3-Point CLIP ViT-H Text-Based Semantic Probing
# ---------------------------------------------------------------------------


def clean_things_concept_name(raw_concept: str) -> str:
    """Convert THINGS folder concept (`coffee_cup`, `bat1`) to clean English text (`coffee cup`, `bat`)."""
    s = str(raw_concept).strip().replace("_", " ")
    # Strip trailing disambiguation digit (e.g. "bat1" -> "bat", "bow2" -> "bow")
    while len(s) > 1 and s[-1].isdigit() and s[-2].isalpha():
        s = s[:-1]
    return s.strip()


def assign_supercategories_text_only(
    concept_text_embeds: np.ndarray,
    supercategory_text_embeds: Mapping[str, np.ndarray],
    concepts: Sequence[str],
) -> dict[str, Any]:
    """INVALID as ground truth; kept only so Stage 7.9 stays reproducible.

    CLIP text similarity put 73/128 cohort stimuli in `tool_hardware` and none in `animal`. Use the
    frozen THINGS annotations in `stage7_10_annotations` instead.

    Never touches any EEG or image pixels. Every concept's assigned category & margin is returned
    for transparent auditing.
    """
    warnings.warn("CLIP-derived supercategories are not valid ground truth; use stage7_10_annotations", stacklevel=2)
    cat_names = sorted(supercategory_text_embeds.keys())
    C = np.stack([np.asarray(supercategory_text_embeds[c], dtype=np.float64) for c in cat_names], axis=0)
    C = C / np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12)
    T = np.asarray(concept_text_embeds, dtype=np.float64)
    T = T / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)

    sim = T @ C.T  # [N_concepts, N_cats]
    best_idx = np.argmax(sim, axis=1)
    sorted_sim = np.sort(sim, axis=1)
    margins = sorted_sim[:, -1] - sorted_sim[:, -2]

    assigned: list[str] = [cat_names[int(i)] for i in best_idx]
    counts: dict[str, int] = {c: 0 for c in cat_names}
    for c in assigned:
        counts[c] += 1

    concept_map = {
        str(conc): {"category": assigned[i], "top_sim": float(sorted_sim[i, -1]), "margin": float(margins[i])}
        for i, conc in enumerate(concepts)
    }
    return {
        "categories": assigned,
        "category_names": cat_names,
        "category_counts": counts,
        "concept_map": concept_map,
    }


def fit_dino_to_clip_linear_probe(
    dino_train: np.ndarray,
    clip_train: np.ndarray,
    *,
    alphas: Sequence[float] = (1.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0),
    n_inner_folds: int = 5,
    seed: int = 20260792,
) -> dict[str, Any]:
    """Fit a regularized linear map `DINO_L12 (768) -> CLIP_ViT_H (1024)` strictly on `train_fit` GT images.

    Used strictly as a diagnostic semantic probe on predicted DINO representations (Point 2b).
    """
    X = np.asarray(dino_train, dtype=np.float64)
    Y = np.asarray(clip_train, dtype=np.float64)
    n, d_x = X.shape
    rng = np.random.default_rng(int(seed))
    folds = np.array_split(rng.permutation(n), int(n_inner_folds))

    mse_by_a: dict[float, float] = {float(a): 0.0 for a in alphas}
    for f in range(int(n_inner_folds)):
        va = folds[f]
        tr = np.concatenate([folds[j] for j in range(int(n_inner_folds)) if j != f])
        mx = X[tr].mean(axis=0, keepdims=True)
        my = Y[tr].mean(axis=0, keepdims=True)
        Xc = X[tr] - mx
        Yc = Y[tr] - my
        C = Xc.T @ Xc
        C = 0.5 * (C + C.T)
        lam, Q = np.linalg.eigh(C)
        lam = np.maximum(lam, 0.0)
        Qt_R = Q.T @ (Xc.T @ Yc)
        Xva_Q = (X[va] - mx) @ Q
        for a in alphas:
            af = float(a)
            pred = (Xva_Q * (1.0 / (lam + af))[None, :]) @ Qt_R + my
            mse_by_a[af] += float(np.sum((pred - Y[va]) ** 2))

    best_alpha = float(min(mse_by_a.keys(), key=lambda a: mse_by_a[a]))
    mx = X.mean(axis=0, keepdims=True)
    my = Y.mean(axis=0, keepdims=True)
    Xc = X - mx
    Yc = Y - my
    A = Xc.T @ Xc + best_alpha * np.eye(d_x, dtype=np.float64)
    W = np.linalg.solve(A, Xc.T @ Yc)  # [768, 1024]
    return {
        "W": W,
        "mu_x": mx,
        "mu_y": my,
        "best_alpha": best_alpha,
        "cv_mse_by_alpha": {str(a): float(v / max(n * Y.shape[1], 1)) for a, v in mse_by_a.items()},
    }


def apply_dino_to_clip_probe(dino_feats: np.ndarray, probe: Mapping[str, Any]) -> np.ndarray:
    X = np.asarray(dino_feats, dtype=np.float64)
    return (X - np.asarray(probe["mu_x"], dtype=np.float64)) @ np.asarray(probe["W"], dtype=np.float64) + np.asarray(
        probe["mu_y"], dtype=np.float64
    )


def score_clip_text_semantic_tasks(
    image_or_pred_embeds: np.ndarray,
    concept_text_embeds: np.ndarray,
    concepts: Sequence[str],
    supercategories: Sequence[str],
    supercategory_text_embeds: Mapping[str, np.ndarray],
    *,
    animacy_text_embeds: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Score zero-shot CLIP text-based pairwise identification tasks on a fixed stimulus cohort.

    Tasks (THINGS concepts & categories):
      1. `concept_all_pairs`: 2-way pairwise accuracy & Top-1/Top-5 over all distinct-concept pairs.
      2. `concept_within_category`: 2-way pairwise accuracy restricted to distinct-concept pairs
         sharing the exact same THINGS supercategory (hard fine-grained discrimination).
      3. `supercategory_pairwise`: 2-way pairwise accuracy scoring true supercategory text vs each
         other populated supercategory text.
      4. `animacy_living_vs_inanimate` & `animal_vs_nonanimal`: binary pairwise accuracy comparing
         true vs opposite animacy text prototypes (when `animacy_text_embeds` is provided).
    """
    E = np.asarray(image_or_pred_embeds, dtype=np.float64)
    E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    T = np.asarray(concept_text_embeds, dtype=np.float64)
    T = T / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
    n = E.shape[0]
    sim = E @ T.T  # [N, N]

    # 1. All-pairs distinct-concept 2-way & Top-1/Top-5
    all_2w = np.zeros(n, dtype=np.float64)
    all_t1 = np.zeros(n, dtype=np.float64)
    all_t5 = np.zeros(n, dtype=np.float64)
    within_2w_vals: list[float] = []
    within_pair_count = 0

    for i in range(n):
        ci = str(concepts[i])
        si = str(supercategories[i])
        other = np.array([j for j in range(n) if str(concepts[j]) != ci], dtype=np.int64)
        if other.size == 0:
            continue
        s_true = sim[i, i]
        s_oth = sim[i, other]
        wins = float(np.sum(s_true > s_oth) + 0.5 * np.sum(s_true == s_oth))
        all_2w[i] = wins / float(other.size)
        rk = 1 + int(np.sum(s_oth > s_true))
        all_t1[i] = 1.0 if rk <= 1 else 0.0
        all_t5[i] = 1.0 if rk <= 5 else 0.0

        same_cat_other = np.array(
            [j for j in range(n) if str(concepts[j]) != ci and str(supercategories[j]) == si],
            dtype=np.int64,
        )
        if same_cat_other.size > 0:
            s_sc = sim[i, same_cat_other]
            w_sc = float(np.sum(s_true > s_sc) + 0.5 * np.sum(s_true == s_sc))
            within_2w_vals.append(w_sc / float(same_cat_other.size))
            within_pair_count += int(same_cat_other.size)

    # 2. Supercategory pairwise identification
    pop_cats = sorted(set(str(c) for c in supercategories if str(c) in supercategory_text_embeds))
    cat_to_idx = {c: i for i, c in enumerate(pop_cats)}
    C_mat = np.stack([np.asarray(supercategory_text_embeds[c], dtype=np.float64) for c in pop_cats], axis=0)
    C_mat = C_mat / np.maximum(np.linalg.norm(C_mat, axis=1, keepdims=True), 1e-12)
    sim_cat = E @ C_mat.T  # [N, K_cat]
    cat_2w = np.zeros(n, dtype=np.float64)
    cat_t1 = np.zeros(n, dtype=np.float64)
    per_cat_acc: dict[str, list[float]] = {c: [] for c in pop_cats}
    for i in range(n):
        c_true = str(supercategories[i])
        if c_true not in cat_to_idx or len(pop_cats) < 2:
            continue
        k = cat_to_idx[c_true]
        st = sim_cat[i, k]
        oth = np.delete(sim_cat[i], k)
        w = float(np.sum(st > oth) + 0.5 * np.sum(st == oth)) / float(len(oth))
        cat_2w[i] = w
        cat_t1[i] = 1.0 if int(np.sum(oth > st)) == 0 else 0.0
        per_cat_acc[c_true].append(w)

    out: dict[str, Any] = {
        "n_stimuli": int(n),
        "concept_all_pairs": {
            "pairwise_2way": float(np.mean(all_2w)),
            "top1": float(np.mean(all_t1)),
            "top5": float(np.mean(all_t5)),
            "mean_true_text_cosine": float(np.mean(np.diag(sim))),
            "per_stim_2way": all_2w,
        },
        "concept_within_category": {
            "n_stimuli_eligible": int(len(within_2w_vals)),
            "n_pairs_total": int(within_pair_count),
            "pairwise_2way": float(np.mean(within_2w_vals)) if within_2w_vals else 0.5,
        },
        "supercategory_pairwise": {
            "n_categories": int(len(pop_cats)),
            "pairwise_2way": float(np.mean(cat_2w)),
            "top1": float(np.mean(cat_t1)),
            "per_category_2way": {c: float(np.mean(v)) for c, v in per_cat_acc.items() if v},
            "per_stim_2way": cat_2w,
        },
    }

    # 3. Binary animacy tasks (living vs inanimate, animal vs non-animal)
    if animacy_text_embeds is not None:
        def _binary_task(pos_cats: frozenset[str], pos_key: str, neg_key: str) -> dict[str, Any]:
            if pos_key not in animacy_text_embeds or neg_key not in animacy_text_embeds:
                return {"n_pos": 0, "n_neg": 0, "zero_shot_balanced_acc": 0.5, "pairwise_auc": 0.5}
            tp = np.asarray(animacy_text_embeds[pos_key], dtype=np.float64)
            tn = np.asarray(animacy_text_embeds[neg_key], dtype=np.float64)
            tp = tp / max(float(np.linalg.norm(tp)), 1e-12)
            tn = tn / max(float(np.linalg.norm(tn)), 1e-12)
            margin = (E @ tp) - (E @ tn)  # positive favors pos_key
            is_pos = np.array([str(c) in pos_cats for c in supercategories], dtype=bool)
            n_pos = int(np.sum(is_pos))
            n_neg = int(np.sum(~is_pos))
            if n_pos == 0 or n_neg == 0:
                return {"n_pos": n_pos, "n_neg": n_neg, "zero_shot_balanced_acc": 0.5, "pairwise_auc": 0.5}
            # Direct zero-shot accuracy + threshold-free pairwise ROC-AUC (pos vs neg pairs)
            pos_m = margin[is_pos]
            neg_m = margin[~is_pos]
            acc_pos = float(np.mean(pos_m > 0.0))
            acc_neg = float(np.mean(neg_m < 0.0))
            auc = float(np.mean((pos_m[:, None] > neg_m[None, :]) + 0.5 * (pos_m[:, None] == neg_m[None, :])))
            return {
                "n_pos": n_pos,
                "n_neg": n_neg,
                "zero_shot_balanced_acc": 0.5 * (acc_pos + acc_neg),
                "pairwise_auc": auc,
            }

        out["animacy_living_vs_inanimate"] = _binary_task(ANIMACY_LIVING_CATEGORIES, "living", "inanimate")
        out["animal_vs_nonanimal"] = _binary_task(ANIMACY_ANIMAL_CATEGORIES, "animal", "nonanimal")

    return out


# ---------------------------------------------------------------------------
# 7.9B: Differentiable Geometry Losses (Zero Inference-Architecture Changes)
# ---------------------------------------------------------------------------


def spatial_directional_mse_loss(
    pred_s_std: torch.Tensor,
    gt_s_std: torch.Tensor,
    scaler_s: Any,
    *,
    lambda_cos: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Standardized spatial MSE + native zero-mean spatial cosine loss.

    Computes cosine over the flattened zero-mean `[B, 16, 768]` native spatial residual,
    matching the exact zero-mean projection inside `reconstruct_native_base_latent`.
    """
    b = int(pred_s_std.shape[0])
    pred_flat = pred_s_std.reshape(b, -1).float()
    gt_flat = gt_s_std.reshape(b, -1).float()
    l_mse = F.mse_loss(pred_flat, gt_flat)

    if float(lambda_cos) <= 0.0:
        return l_mse, {"l12_spatial_mse": float(l_mse.item()), "l12_spatial_cos": 0.0}

    p_nat = scaler_s.inverse_transform(pred_flat).view(b, 16, -1)
    g_nat = scaler_s.inverse_transform(gt_flat).view(b, 16, -1)
    p_zm = p_nat - p_nat.mean(dim=1, keepdim=True)
    g_zm = g_nat - g_nat.mean(dim=1, keepdim=True)
    l_cos = (1.0 - F.cosine_similarity(p_zm.reshape(b, -1), g_zm.reshape(b, -1), dim=1, eps=1e-8)).mean()
    total = l_mse + float(lambda_cos) * l_cos
    return total, {"l12_spatial_mse": float(l_mse.item()), "l12_spatial_cos": float(l_cos.item())}


def assembled_latent_angular_loss(
    pred_g_std: torch.Tensor,
    pred_s_std: torch.Tensor,
    gt_g_native: torch.Tensor,
    gt_s_native: torch.Tensor,
    scaler_g: Any,
    scaler_s: Any,
    *,
    global_scale: float = 1.0,
    spatial_scale: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Differentiable centered angular loss on the assembled 16x16x768 DINO residual `Z - pos_mean`.

    Never hardcodes inference calibration constants (defaults to unit native scaling `1.0 / 1.0`
    or externally re-estimated held-out scales). Uses the exact same zero-mean subtraction and
    bilinear 4x4 -> 16x16 upsampling operator (`upsample_spatial_grid_tokens`) as decoding.
    """
    b = int(pred_g_std.shape[0])
    dev = pred_g_std.device

    g_pred = scaler_g.inverse_transform(pred_g_std.float())  # [B, 768]
    s_pred = scaler_s.inverse_transform(pred_s_std.reshape(b, -1).float()).view(b, 16, -1)
    s_pred = s_pred - s_pred.mean(dim=1, keepdim=True)
    s_pred_16 = upsample_spatial_grid_tokens(s_pred, target_grid_size=16)  # [B, 256, 768]

    g_gt = gt_g_native.to(device=dev, dtype=torch.float32)
    s_gt = gt_s_native.to(device=dev, dtype=torch.float32).view(b, 16, -1)
    s_gt = s_gt - s_gt.mean(dim=1, keepdim=True)
    s_gt_16 = upsample_spatial_grid_tokens(s_gt, target_grid_size=16)

    r_pred = float(global_scale) * g_pred[:, None, :] + float(spatial_scale) * s_pred_16
    r_gt = g_gt[:, None, :] + s_gt_16

    l_ang = (1.0 - F.cosine_similarity(r_pred.reshape(b, -1), r_gt.reshape(b, -1), dim=1, eps=1e-8)).mean()
    with torch.no_grad():
        nat_mse = float(F.mse_loss(r_pred, r_gt).item())
    return l_ang, {"assembled_latent_ang": float(l_ang.item()), "assembled_latent_nat_mse": nat_mse}


def compute_train_dct15_mode_variances(gt_spatial_4x4_train: torch.Tensor) -> torch.Tensor:
    """Compute training-set mean squared energy `sigma_k^2` per non-DC 4x4 DCT mode (`[15]`)."""
    with torch.no_grad():
        s = gt_spatial_4x4_train.float()
        if s.ndim == 2:
            s = s.view(s.shape[0], 16, -1)
        s = s - s.mean(dim=1, keepdim=True)
        c15 = extract_non_dc_15_dct_torch(s)  # [N, 15, D]
        return (c15 * c15).mean(dim=(0, 2)).clamp_min(1e-8)


def spatial_dct_frequency_balanced_loss(
    pred_s_std: torch.Tensor,
    gt_s_native: torch.Tensor,
    scaler_s: Any,
    mode_var_train: torch.Tensor,
    *,
    weight_cap: float = 5.0,
    eps: float = 1e-4,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Capped inverse-variance frequency-balanced MSE across all 15 non-DC 4x4 DCT modes."""
    b = int(pred_s_std.shape[0])
    dev = pred_s_std.device
    p_nat = scaler_s.inverse_transform(pred_s_std.reshape(b, -1).float()).view(b, 16, -1)
    p_zm = p_nat - p_nat.mean(dim=1, keepdim=True)
    g_zm = gt_s_native.to(device=dev, dtype=torch.float32).view(b, 16, -1)
    g_zm = g_zm - g_zm.mean(dim=1, keepdim=True)

    pc = extract_non_dc_15_dct_torch(p_zm)  # [B, 15, D]
    gc = extract_non_dc_15_dct_torch(g_zm)  # [B, 15, D]
    per_mode_mse = ((pc - gc) ** 2).mean(dim=(0, 2))  # [15]

    mv = mode_var_train.to(device=dev, dtype=torch.float32)
    # Normalize inverse-variance weights relative to median mode variance so scale stays O(1)
    med_v = float(torch.median(mv).item())
    inv_w = (med_v / (mv + float(eps))).clamp(min=1.0 / float(weight_cap), max=float(weight_cap))
    inv_w = inv_w / inv_w.mean()
    loss = (per_mode_mse * inv_w).mean()
    return loss, {
        "dct_bal_loss": float(loss.item()),
        "dct_low_mse": float(per_mode_mse[:2].mean().item()),
        "dct_mid_mse": float(per_mode_mse[2:5].mean().item()),
        "dct_high_mse": float(per_mode_mse[5:].mean().item()),
    }


# ---------------------------------------------------------------------------
# 7.9C: Leak-Free Paired-Repetition Batch Sampler & Invariance Loss
# ---------------------------------------------------------------------------


def build_paired_repetition_batches(
    train_subjects: Sequence[str],
    subject_img_to_trials: Mapping[str, Mapping[str, Sequence[int]]],
    *,
    epoch: int,
    batch_size: int = 128,
    base_seed: int = 33,
    drop_last: bool = True,
    subject_trial_sessions: Mapping[str, Mapping[int, str]] | None = None,
) -> list[dict[str, Any]]:
    """Wrap `build_multisubject_unique_stimulus_batches` with leak-free View-2 partner trials.

    Guarantees:
      1. View 1 (`subject_indices`, `trial_indices`, `image_ids`) is BIT-FOR-BIT IDENTICAL to
         `build_multisubject_unique_stimulus_batches` (strictly unique `image_id` per batch,
         identical update count and contrastive negative pool as `R0`).
      2. For each element `(s_idx, t1, iid)` with >= 2 repetitions for `(subject, iid)`, attaches
         a partner repetition `t2 != t1` in `partner_trial_indices` (and `partner_valid = True`),
         strictly preferring a different session (`recording_id`) whenever available.
      3. View 2 NEVER enters any contrastive loss — it is used exclusively for same-stimulus,
         same-subject repetition invariance `L_rep = 1 - cos(h_v1, h_v2)`.
    """
    base_batches = build_multisubject_unique_stimulus_batches(
        train_subjects,
        subject_img_to_trials,
        epoch=int(epoch),
        batch_size=int(batch_size),
        base_seed=int(base_seed),
        drop_last=bool(drop_last),
    )
    subjects = [str(s) for s in train_subjects]
    rng = np.random.default_rng(deterministic_seed("stage7_9c_partner", int(epoch), base_seed=int(base_seed)))

    enriched: list[dict[str, Any]] = []
    for b in base_batches:
        s_idxs = list(b["subject_indices"])
        t1s = list(b["trial_rows"])
        iids = list(b["image_ids"])
        t2s: list[int] = []
        valid: list[bool] = []
        cross_sess: list[bool] = []

        for si, t1, iid in zip(s_idxs, t1s, iids):
            subj = subjects[int(si)]
            all_t = [int(t) for t in subject_img_to_trials[subj][iid] if int(t) != int(t1)]
            if not all_t:
                t2s.append(int(t1))
                valid.append(False)
                cross_sess.append(False)
                continue
            # Prefer a repetition from a different session if session map is provided
            chosen: int | None = None
            is_cross = False
            if subject_trial_sessions is not None and subj in subject_trial_sessions:
                smap = subject_trial_sessions[subj]
                s1 = smap.get(int(t1))
                if s1 is not None:
                    diff_s = [t for t in all_t if smap.get(int(t)) is not None and smap.get(int(t)) != s1]
                    if diff_s:
                        chosen = int(diff_s[int(rng.integers(0, len(diff_s)))])
                        is_cross = True
            if chosen is None:
                chosen = int(all_t[int(rng.integers(0, len(all_t)))])
            t2s.append(chosen)
            valid.append(True)
            cross_sess.append(is_cross)

        out_b = dict(b)
        out_b["partner_trial_rows"] = t2s
        out_b["partner_valid"] = valid
        out_b["partner_cross_session"] = cross_sess
        enriched.append(out_b)
    return enriched


def repetition_invariance_loss(
    h_v1: torch.Tensor,
    h_v2: torch.Tensor,
    valid_mask: torch.Tensor | Sequence[bool],
    *,
    stop_grad_v2: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Same-stimulus, same-subject repetition invariance loss `1 - cos(h_v1, h_v2)`."""
    mask = (
        valid_mask.to(device=h_v1.device, dtype=torch.bool)
        if isinstance(valid_mask, torch.Tensor)
        else torch.as_tensor(valid_mask, device=h_v1.device, dtype=torch.bool)
    )
    n_valid = int(mask.sum().item())
    if n_valid == 0:
        z = (h_v1.sum() * 0.0).float()
        return z, {"rep_loss": 0.0, "rep_cos_mean": 0.0, "rep_valid_frac": 0.0}
    a = h_v1[mask].float()
    b = h_v2[mask].detach().float() if stop_grad_v2 else h_v2[mask].float()
    cos_v = F.cosine_similarity(a, b, dim=1, eps=1e-8)
    loss = (1.0 - cos_v).mean()
    return loss, {
        "rep_loss": float(loss.item()),
        "rep_cos_mean": float(cos_v.mean().item()),
        "rep_valid_frac": float(n_valid / max(len(mask), 1)),
    }


def make_stage79_extra_loss(
    bank: Mapping[str, Any],
    *,
    scaler_g12: Any,
    scaler_s12: Any,
    scaler_aux_g: Any,
    scaler_s06: Any,
    device: torch.device,
    w_s12: float = 0.50,
    w_aux: float = 0.15,
    lambda_s_cos: float = 0.0,
    lambda_assembled_ang: float = 0.0,
    assembled_g_scale: float = 1.0,
    assembled_s_scale: float = 1.0,
    lambda_dct_bal: float = 0.0,
    dct_mode_var_train: torch.Tensor | None = None,
    dct_weight_cap: float = 5.0,
    lambda_rep: float = 0.0,
    rep_stop_grad: bool = False,
) -> Callable[..., tuple[torch.Tensor, dict[str, float]]]:
    """Unified Stage 7.9B/7.9C extra-loss hook for `train_stage(extra_loss_fn=...)`.

    When all Stage 7.9 lambdas are `0.0`, reproduces `make_direct_l12_extra_loss` EXACTLY (`R0` control).
    """

    def _fn(stack: Any, batch: Mapping[str, Any], b_rows: Sequence[int], pooled: torch.Tensor, tokens: torch.Tensor):
        rows = list(b_rows)
        gt_s12_nat = bank["l12_spatial_4x4"][rows].float()
        y_s12 = scaler_s12.transform(gt_s12_nat.flatten(1)).to(device)
        pred_s12_std = stack.head.l12_spatial(tokens).flatten(1)

        l_s12, s_parts = spatial_directional_mse_loss(
            pred_s12_std, y_s12, scaler_s12, lambda_cos=float(lambda_s_cos)
        )
        y_ag = scaler_aux_g.transform(bank["l06_aux_global"][rows].float()).to(device)
        l_ag = F.mse_loss(stack.head.l06_global_proj(pooled), y_ag)
        y_s6 = scaler_s06.transform(bank["l06_spatial_4x4"][rows].float().flatten(1)).to(device)
        l_s6 = F.mse_loss(stack.head.l06_spatial(tokens).flatten(1), y_s6)

        loss = float(w_s12) * l_s12 + float(w_aux) * (l_ag + l_s6)
        parts: dict[str, float] = {
            **s_parts,
            "l12_spatial": float(l_s12.item()),
            "l06_global": float(l_ag.item()),
            "l06_spatial": float(l_s6.item()),
        }

        if float(lambda_assembled_ang) > 0.0:
            pred_g12_std = stack.head.reg_proj(pooled)
            gt_g12_nat = bank["l12_global"][rows].float()
            l_ang, ang_parts = assembled_latent_angular_loss(
                pred_g12_std,
                pred_s12_std,
                gt_g12_nat,
                gt_s12_nat,
                scaler_g12,
                scaler_s12,
                global_scale=float(assembled_g_scale),
                spatial_scale=float(assembled_s_scale),
            )
            loss = loss + float(lambda_assembled_ang) * l_ang
            parts.update(ang_parts)

        if float(lambda_dct_bal) > 0.0:
            if dct_mode_var_train is None:
                raise ValueError("dct_mode_var_train required when lambda_dct_bal > 0")
            l_dct, dct_parts = spatial_dct_frequency_balanced_loss(
                pred_s12_std,
                gt_s12_nat,
                scaler_s12,
                dct_mode_var_train,
                weight_cap=float(dct_weight_cap),
            )
            loss = loss + float(lambda_dct_bal) * l_dct
            parts.update(dct_parts)

        if float(lambda_rep) > 0.0 and "partner_trial_rows" in batch and "partner_valid" in batch:
            valid = list(batch["partner_valid"])
            if any(valid):
                valid_idx = [i for i, v in enumerate(valid) if v]
                partner_batch = {
                    "subject_indices": [batch["subject_indices"][i] for i in valid_idx],
                    "trial_rows": [batch["partner_trial_rows"][i] for i in valid_idx],
                    "image_ids": [batch["image_ids"][i] for i in valid_idx],
                }
                x2, pos2, sidx2 = stack.fetch_train_batch(partner_batch)
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    tok2 = stack.encode(x2, pos2, sidx2)
                    pooled2 = stack.head.pool(tok2).float()
                l_rep, rep_parts = repetition_invariance_loss(
                    pooled[valid_idx],
                    pooled2,
                    torch.ones(len(valid_idx), dtype=torch.bool, device=device),
                    stop_grad_v2=bool(rep_stop_grad),
                )
                loss = loss + float(lambda_rep) * l_rep
                parts.update(rep_parts)

        return loss, parts

    return _fn
