"""Stage 7.4D — Direct DINOv2-Base L12 prediction, amended design (Option A).

No mapper anywhere. The encoder predicts the frozen decoder's native Base L12 latent
directly, in two parts:

- `l12_global`  : AttentivePool(768) -> 768, target L12 global          (MSE via CanonicalDINOLoss)
- `l12_spatial` : 16-query attention over UBM tokens -> [16, 768], target L12 4x4 spatial
                  (standardized MSE, primary -> decoder)

Auxiliary multi-depth supervision (weight `w_aux`, pre-registered, not swept):

- `l06_global_proj` : pooled -> 768, target L06 global                  (MSE)
- `l06_spatial`     : 16-query attention -> [16, 768], target L06 4x4 spatial (MSE)

`clip_vith` (ClipLoss, lambda 0.25) and the retrieval-eval head are unchanged from 7.2.
The decoder consumes `reconstruct_native_base_latent(global, spatial, pos_mean, g_scale, s_scale)`
with `g_scale = 0.50 * g_unc` and `s_scale = 1.00 * s_unc` (both RMS-calibrated on mapper_holdout).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors_pt
from safetensors.torch import save_file as save_safetensors_pt

from mindseye.cache import atomic_path, digest
from mindseye.stage5_ubm import _flatten_tokens, _real_tokens
from mindseye.stage7_1_unified_base import (
    _normalize_sample_weights,
    config_digest,
    load_digest_checkpoint,
    reconstruct_native_base_latent,
    rms_distribution_stats,
    save_digest_checkpoint,
)
from mindseye.stage7_targets import _load_rgb_batch, decompose_dino_patches, pool_spatial_residuals

N_SPATIAL_TOKENS = 16
EMB_DIM = 768
DINO_PATCH_GRID = 16  # DINOv2-Base at 224 px, patch 14 -> 16x16 patch tokens


def make_direct_l12_target_bank_view(bank: Mapping[str, Any]) -> dict[str, Any]:
    """Non-mutating bank view for the direct-L12 stage.

    - `l06_global` -> `l12_global` (so Stage 7.1/7.2 `train_stage`/`semantic_metrics` retarget
      the global heads to L12 without loop divergence).
    - keeps the original L06 global as `l06_aux_global` (auxiliary target).
    """
    if "l12_global" not in bank:
        raise KeyError("Base bank missing required 'l12_global' tensor")
    view = dict(bank)
    view["l06_aux_global"] = bank["l06_global"]
    view["l06_global"] = bank["l12_global"]
    view["direct_target_layer"] = "l12_global"
    return view


class SpatialTokenHead(nn.Module):
    """16 learned queries attend over UBM tokens -> `[B, 16, D]` spatial tokens (+ linear out)."""

    def __init__(self, emb_dim: int = EMB_DIM, num_heads: int = 8, n_tokens: int = N_SPATIAL_TOKENS) -> None:
        super().__init__()
        while emb_dim % num_heads != 0:
            num_heads //= 2
        self.n_tokens = int(n_tokens)
        self.queries = nn.Parameter(torch.randn(1, self.n_tokens, emb_dim) * emb_dim**-0.5)
        self.attn = nn.MultiheadAttention(emb_dim, num_heads=num_heads, batch_first=True)
        self.out = nn.Linear(emb_dim, emb_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # Trunk tokens may be bf16 (autocast) while head params are fp32; cast to the param dtype.
        x = _flatten_tokens(tokens).to(dtype=self.queries.dtype)
        query = self.queries.expand(x.shape[0], -1, -1)
        padding = ~_real_tokens(x)
        padding = padding & ~padding.all(dim=1, keepdim=True)
        pooled, _ = self.attn(query, x, x, key_padding_mask=padding, need_weights=False)
        return self.out(pooled)


def attach_direct_l12_heads(head: nn.Module) -> None:
    """Attach the Option A heads to a `UnifiedBaseDualHead` (registered as submodules, so they
    are saved/loaded by the existing head state_dict checkpoints)."""
    head.l12_spatial = SpatialTokenHead()
    head.l06_global_proj = nn.Linear(EMB_DIM, EMB_DIM)
    head.l06_spatial = SpatialTokenHead()


def make_direct_l12_extra_loss(
    bank: Mapping[str, Any],
    *,
    scaler_s12: Any,
    scaler_aux_g: Any,
    scaler_s06: Any,
    device: torch.device,
    w_s12: float = 0.5,
    w_aux: float = 0.2,
) -> Callable[..., tuple[torch.Tensor, dict[str, float]]]:
    """Extra loss hook for `train_stage(extra_loss_fn=...)`.

    L = w_s12 * MSE(l12_spatial) + w_aux * (MSE(l06_global_proj) + MSE(l06_spatial))
    Weights are pre-registered (w_s12 mirrors the 0.5 regression weight; w_aux in [0.1, 0.25]).
    """

    def _fn(stack: Any, batch: Mapping[str, Any], b_rows: Sequence[int], pooled: torch.Tensor, tokens: torch.Tensor):
        rows = list(b_rows)
        y_s12 = scaler_s12.transform(bank["l12_spatial_4x4"][rows].float().flatten(1)).to(device)
        l_s12 = F.mse_loss(stack.head.l12_spatial(tokens).flatten(1), y_s12)
        y_ag = scaler_aux_g.transform(bank["l06_aux_global"][rows].float()).to(device)
        l_ag = F.mse_loss(stack.head.l06_global_proj(pooled), y_ag)
        y_s6 = scaler_s06.transform(bank["l06_spatial_4x4"][rows].float().flatten(1)).to(device)
        l_s6 = F.mse_loss(stack.head.l06_spatial(tokens).flatten(1), y_s6)
        loss = float(w_s12) * l_s12 + float(w_aux) * (l_ag + l_s6)
        return loss, {"l12_spatial": float(l_s12.item()), "l06_global": float(l_ag.item()), "l06_spatial": float(l_s6.item())}

    return _fn


class DirectL12Readout:
    """Decodes a trained direct-L12 stack into native Base L12 latents (no mapper).

    Holds the standardizers (fit on readout_train only), the train-fit native position mean, and
    the amplitude metadata. Exposes `.metadata` so Stage 7.3 evaluation helpers can log it.
    """

    def __init__(
        self,
        *,
        scaler_g: Any,
        scaler_s: Any,
        train_position_mean: torch.Tensor,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.scaler_g = scaler_g
        self.scaler_s = scaler_s
        self.train_position_mean = train_position_mean.detach().float().cpu()
        self.metadata: dict[str, Any] = dict(metadata or {})

    def latent(
        self,
        stack: Any,
        subject: str,
        by_id: Mapping[str, list[int]],
        ids: Sequence[str],
        *,
        mode: str,
        global_scale: float,
        spatial_scale: float,
    ) -> torch.Tensor:
        out = stack.predict_by_id(subject, "val_multirep_x", by_id, ids, mode=mode)
        g = self.scaler_g.inverse_transform(out["reg"]).float()
        s = self.scaler_s.inverse_transform(out["spatial"]).float().view(-1, N_SPATIAL_TOKENS, EMB_DIM)
        z = reconstruct_native_base_latent(
            g, s, self.train_position_mean, global_scale=float(global_scale), spatial_scale=float(spatial_scale)
        )
        return z


def calibrate_direct_l12_global_scale(
    *,
    pred_l12_global: torch.Tensor,
    gt_l12_global: torch.Tensor,
    sample_weights: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Leak-free scalar uncapped amplitude scale `rms(gt) / rms(pred)` on held-out split.

    Works for any `[N, D]` tensors (used for global `[N, 768]` and flattened spatial `[N, 12288]`).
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


def extract_l06_spatial_4x4(
    *,
    rae_base: Any,
    image_paths: Mapping[str, str],
    image_ids: Sequence[str],
    train_fit_ids: Sequence[str],
    cache_path: Path,
    device: torch.device,
    batch_size: int = 64,
) -> torch.Tensor:
    """L06 4x4 spatial auxiliary target `[N, 16, 768]` (fp32 CPU), digest-verified cache.

    Patch tokens of DINOv2-Base hidden_states[6] at 224 px (16x16 grid; last 256 tokens after
    cls + register tokens). Decomposed exactly like the L12 target (`decompose_dino_patches`
    against the train-fit position mean, then 4x4 pooling of the zero-mean residual).
    """
    ids = [str(i) for i in image_ids]
    train_set = set(str(i) for i in train_fit_ids)
    expected = config_digest(
        {
            "schema": "stage7_4d_l06_spatial4x4_v1",
            "ids": digest(ids),
            "train_fit": digest(sorted(train_set)),
            "rae_model_id": str(getattr(rae_base, "model_id", "nyu-visionx/RAE-dinov2-wReg-base-ViTXL-n08")),
            "grid": DINO_PATCH_GRID,
        }
    )
    meta_path = cache_path.with_suffix(".json")
    if cache_path.is_file() and meta_path.is_file():
        if load_digest_checkpoint(meta_path, expected) is not None:
            return load_safetensors_pt(str(cache_path), device="cpu")["l06_spatial_4x4"].float()

    dev = torch.device(device)
    inner = rae_base.model  # caller has loaded `rae_base`
    inner.eval()
    enc = inner.encoder
    enc_dtype = next(enc.parameters()).dtype
    # Same normalization lookup as `build_base_bank` (model attrs if present, else ImageNet).
    raw_mean = getattr(inner, "encoder_mean", None)
    raw_std = getattr(inner, "encoder_std", None)
    enc_mean = (
        torch.tensor([0.485, 0.456, 0.406], device=dev, dtype=torch.float32)
        if raw_mean is None else raw_mean.to(device=dev, dtype=torch.float32)
    ).view(1, 3, 1, 1)
    enc_std = (
        torch.tensor([0.229, 0.224, 0.225], device=dev, dtype=torch.float32)
        if raw_std is None else raw_std.to(device=dev, dtype=torch.float32)
    ).view(1, 3, 1, 1)
    n_p = DINO_PATCH_GRID * DINO_PATCH_GRID

    def _patch_tokens(batch_ids: Sequence[str]) -> torch.Tensor:
        rgb = _load_rgb_batch([str(image_paths[i]) for i in batch_ids]).to(device=dev, dtype=torch.float32)
        x_224 = F.interpolate(rgb, size=(224, 224), mode="bicubic", align_corners=False)
        x_norm = ((x_224 - enc_mean) / enc_std).to(dtype=enc_dtype)
        with torch.no_grad():
            hs = enc(pixel_values=x_norm, output_hidden_states=True).hidden_states[6]
        if hs.shape[1] < n_p + 1:
            raise RuntimeError(f"hidden_states[6] has {hs.shape[1]} tokens; expected >= {n_p + 1}")
        return hs[:, -n_p:, :].float()

    train_idx = [k for k, iid in enumerate(ids) if iid in train_set]
    if not train_idx:
        raise ValueError("No train_fit ids in image_ids; cannot fit the L06 position mean")
    pos_sum = torch.zeros((n_p, EMB_DIM), dtype=torch.float64)
    for start in range(0, len(train_idx), int(batch_size)):
        b = [ids[k] for k in train_idx[start : start + int(batch_size)]]
        pos_sum += _patch_tokens(b).sum(dim=0).cpu().to(torch.float64)
    pos_mean_l06 = (pos_sum / float(len(train_idx))).to(dtype=torch.float32).to(dev)

    buf = torch.empty((len(ids), N_SPATIAL_TOKENS, EMB_DIM), dtype=torch.float16)
    for start in range(0, len(ids), int(batch_size)):
        end = min(start + int(batch_size), len(ids))
        patches = _patch_tokens(ids[start:end])
        _, sp16 = decompose_dino_patches(patches, pos_mean_l06)
        buf[start:end] = pool_spatial_residuals(sp16, resolutions=(4,))[4].to(dtype=torch.float16).cpu()

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(cache_path) as tmp:
        save_safetensors_pt({"l06_spatial_4x4": buf.contiguous()}, str(tmp))
    save_digest_checkpoint(meta_path, expected, {"n": len(ids), "n_train_fit": len(train_idx)})
    return buf.float()


def evaluate_dev_calib_ceiling_gate(ceiling_c2w: float) -> dict[str, Any]:
    """Hard gate before Stage 7.4D `sealed_512` evaluation, on the COMBINED L12 ceiling.

    The ceiling is `GT global + GT 4x4 spatial` (both at exact scale) on dev_calib-128.
    - >= 0.90: proceed as designed
    - 0.75..0.90: proceed, report the ceiling explicitly
    - < 0.75: HARD STOP before sealed_512
    """
    c = float(ceiling_c2w)
    if c >= 0.90:
        tier, proceed, stop = "proceed_as_designed", True, False
    elif c >= 0.75:
        tier, proceed, stop = "proceed_with_ceiling_caveat", True, False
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
    """Pre-registered Stage 7.4D decision rule (verbatim from the handover):

    Adopt if ConvNeXt first-trial locked improves by >1 pt with paired 95% CI excluding 0, and
    CLIP ViT-H pair does not drop >1 pt. If pixel residual or SSIM drops, adopt WITH an explicit
    caveat (do not revert on pixel/SSIM alone).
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
