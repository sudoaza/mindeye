"""Stage 7.4D — Direct DINOv2-Base L12 prediction (mapper eliminated).

Retargets `dino_ret_proj` and `dino_reg_proj` from DINOv2-Base L06 directly to
native Base `l12_global` (`[B, 768]`), removes the lossy L06→L12 ridge mapper
entirely, and feeds predicted L12 globals directly into frozen `DiT-DH-XL` +
Base RAE via `reconstruct_native_base_latent` (`spatial_scale = 0.0`).
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F

from mindseye.stage7_1_unified_base import (
    _normalize_sample_weights,
    reconstruct_native_base_latent,
    rms_distribution_stats,
)


def make_direct_l12_target_bank_view(bank: Mapping[str, Any]) -> dict[str, Any]:
    """Return a non-mutating view of `bank` where `l06_global` points to `l12_global`.

    Allows reusing Stage 7.1/7.2's `train_stage`, `evaluate_dev_select`, and
    `semantic_metrics` verbatim with zero training-loop divergence while keeping
    the underlying bank dict intact.
    """
    if "l12_global" not in bank:
        raise KeyError("Base bank missing required 'l12_global' tensor")
    view = dict(bank)
    view["l06_global"] = bank["l12_global"]
    view["direct_target_layer"] = "l12_global"
    return view


def calibrate_direct_l12_global_scale(
    *,
    pred_l12_global: torch.Tensor,
    gt_l12_global: torch.Tensor,
    sample_weights: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Compute leak-free scalar uncapped amplitude scale `rms(gt) / rms(pred)` on held-out split.

    Zero learned matrix parameters — only matches RMS amplitude to native DiT coordinates,
    consistent with Stage 7.1/7.2's `fit_amplitude_scales_from_oof`.
    """
    p = pred_l12_global.detach().float().cpu()
    y = gt_l12_global.detach().float().cpu()
    if p.ndim != 2 or p.shape != y.shape:
        raise ValueError(f"Expected matching [N, D] tensors, got pred={tuple(p.shape)} gt={tuple(y.shape)}")
    n = int(p.shape[0])
    if n == 0:
        raise ValueError("Empty batch for direct L12 scale calibration")

    w = _normalize_sample_weights(sample_weights, n, device=torch.device("cpu"))
    if w is None:
        p_rms = float(torch.sqrt((p * p).mean()).item())
        y_rms = float(torch.sqrt((y * y).mean()).item())
        y_mu = y.mean(dim=0, keepdim=True)
        cos_centered = float(F.cosine_similarity(p - y_mu, y - y_mu, dim=1, eps=1e-8).mean().item())
    else:
        w_sum = float(w.sum().item())
        w_col = w[:, None]
        p_rms = float(torch.sqrt(((w_col * (p * p)).sum() / max(w_sum * float(p.shape[1]), 1e-12))).item())
        y_rms = float(torch.sqrt(((w_col * (y * y)).sum() / max(w_sum * float(y.shape[1]), 1e-12))).item())
        y_mu = (w_col * y).sum(dim=0, keepdim=True) / max(w_sum, 1e-12)
        cos_vec = F.cosine_similarity(p - y_mu, y - y_mu, dim=1, eps=1e-8)
        cos_centered = float((cos_vec * w).sum().item() / max(w_sum, 1e-12))

    scale_uncapped = float(y_rms / max(p_rms, 1e-8))
    return {
        "global_scale_uncapped": scale_uncapped,
        "pred_rms": p_rms,
        "target_rms": y_rms,
        "norm_ratio": float(p_rms / max(y_rms, 1e-12)),
        "centered_cosine": cos_centered,
        "pred_rms_stats": rms_distribution_stats(p),
        "target_rms_stats": rms_distribution_stats(y),
        "n_observations": n,
        "weighted": bool(w is not None),
    }


class DirectL12IdentityMapper:
    """Zero-parameter identity adapter feeding predicted native `l12_global` directly to frozen DiT+RAE.

    Conforms to `.predict_native_latent(pred_l12_global, global_scale=..., spatial_scale=0.0)`
    so `s71.neural_latents` and `_eval_mapper_on_sealed_cohort` work identically with zero mapper.
    """

    def __init__(self, train_position_mean: torch.Tensor, metadata: Mapping[str, Any] | None = None) -> None:
        self.train_position_mean = train_position_mean.detach().float().cpu()
        self.metadata: dict[str, Any] = dict(metadata or {})

    def predict_native_latent(
        self,
        pred_sem: torch.Tensor,
        *,
        global_scale: float = 1.0,
        spatial_scale: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g_nat = pred_sem.detach().float().cpu()
        b, d = int(g_nat.shape[0]), int(g_nat.shape[1])
        s4 = torch.zeros((b, 16, d), dtype=torch.float32)
        z = reconstruct_native_base_latent(
            g_nat,
            s4,
            self.train_position_mean,
            global_scale=float(global_scale),
            spatial_scale=0.0,
        )
        return z, g_nat, s4


def evaluate_dev_calib_ceiling_gate(ceiling_c2w: float) -> dict[str, Any]:
    """Hard gate before Stage 7.4D `sealed_512` evaluation based on `dev_calib-128` ceiling.

    - >= 0.90: proceed as designed (spatial residual contributes negligibly)
    - 0.75..0.90: proceed, report ceiling explicitly (spatial contributes modestly)
    - < 0.75: HARD STOP before `sealed_512` (spatial head needed)
    """
    c = float(ceiling_c2w)
    if c >= 0.90:
        tier, proceed, stop = "proceed_as_designed", True, False
    elif c >= 0.75:
        tier, proceed, stop = "proceed_with_spatial_caveat", True, False
    else:
        tier, proceed, stop = "stop_ceiling_too_low", False, True
    return {
        "ceiling_convnext_2way": c,
        "tier": tier,
        "proceed_to_sealed_512": proceed,
        "stop_before_sealed": stop,
        "thresholds": {"sufficient": 0.90, "hard_stop": 0.75},
    }


def decide_direct_l12_adoption(
    *,
    baseline_first_c2w: float,
    direct_first_c2w: float,
    baseline_first_pix: float,
    direct_first_pix: float,
    baseline_clip_vith_2way: float,
    direct_clip_vith_2way: float,
    delta_first_c2w_ci: Mapping[str, Any] | None = None,
    min_c2w_gain: float = 0.01,
    max_clip_drop: float = 0.01,
    max_pix_drop: float = 0.015,
) -> dict[str, Any]:
    """Pre-registered Stage 7.4D decision rule:

    Adopt direct-L12 if ConvNeXt first-trial locked improves by >1 pt (`min_c2w_gain=0.01`)
    with paired 95% CI excluding 0, and CLIP ViT-H retrieval does not drop >1 pt.
    If ConvNeXt + CLIP pass but pixel residual drops materially, adopt with an explicit caveat
    rather than reverting on pixel residual / SSIM alone.
    """
    d_c2w = float(direct_first_c2w - baseline_first_c2w)
    d_pix = float(direct_first_pix - baseline_first_pix)
    d_clip = float(direct_clip_vith_2way - baseline_clip_vith_2way)
    ci_lo = None if not delta_first_c2w_ci else float(delta_first_c2w_ci.get("ci_low", 0.0))
    ci_hi = None if not delta_first_c2w_ci else float(delta_first_c2w_ci.get("ci_high", 0.0))

    ci_excl_zero = bool(ci_lo is not None and ci_lo > 0.0)
    c2w_passes = bool(d_c2w > float(min_c2w_gain) and ci_excl_zero)
    clip_passes = bool(d_clip >= -float(max_clip_drop))
    pix_passes = bool(d_pix >= -float(max_pix_drop))
    adopt = bool(c2w_passes and clip_passes)

    if adopt and pix_passes:
        verdict = "adopt_direct_l12"
    elif adopt and not pix_passes:
        verdict = "adopt_direct_l12_with_pixel_caveat"
    elif d_c2w > 0.0 and ci_excl_zero:
        verdict = "positive_but_guard_or_threshold_unmet"
    elif d_c2w > 0.0:
        verdict = "modest_gain_within_noise"
    else:
        verdict = "reject_direct_l12_fallback_to_7_5_mlp"

    return {
        "adopt_direct_l12": adopt,
        "verdict": verdict,
        "delta_first_locked_convnext_2way": d_c2w,
        "delta_first_locked_pixel_residual_r": d_pix,
        "delta_clip_vith_single_2way": d_clip,
        "delta_first_c2w_ci_low": ci_lo,
        "delta_first_c2w_ci_high": ci_hi,
        "checks": {
            "c2w_gt_1pt_and_ci_excl_zero": c2w_passes,
            "clip_vith_guard_ok": clip_passes,
            "pixel_residual_guard_ok": pix_passes,
        },
        "thresholds": {
            "min_c2w_gain": float(min_c2w_gain),
            "max_clip_drop": float(max_clip_drop),
            "max_pix_drop": float(max_pix_drop),
        },
    }
