"""Frozen DINOv2-Large intermediate extraction and continuation through RecoveryRAE("large").

Pinned checkpoint contract:
    nyu-visionx/RAE-dinov2-wReg-large-ViTXL-n08
    revision: de59cdf32cc515014081afcfc3ec24d82605b7fb

Encoder hidden-state ordering (transformers Dinov2WithRegistersModel):
    [CLS (1), register tokens (4), spatial patch tokens (256)] -> [B, 261, 1024]

Block numbering is 1-based everywhere:
    DINO_CANDIDATE_LAYERS = (4, 8, 12, 16, 20, 24)
    Layer L corresponds to encoder.encoder.layer[L - 1].
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn

PINNED_RAE_REPO = "nyu-visionx/RAE-dinov2-wReg-large-ViTXL-n08"
PINNED_RAE_REVISION = "de59cdf32cc515014081afcfc3ec24d82605b7fb"

DINO_CANDIDATE_LAYERS: tuple[int, ...] = (4, 8, 12, 16, 20, 24)
DINO_NUM_LAYERS = 24
DINO_NUM_CLS = 1
DINO_NUM_REGISTERS = 4
DINO_NUM_SPECIAL = DINO_NUM_CLS + DINO_NUM_REGISTERS  # 5
DINO_NUM_PATCHES = 256
DINO_TOTAL_TOKENS = DINO_NUM_SPECIAL + DINO_NUM_PATCHES  # 261
DINO_HIDDEN_DIM = 1024
DINO_GRID_SIZE = 16


def _resolve_rae_inner(rae_or_model: Any) -> nn.Module:
    """Accept either a RecoveryRAE wrapper or the inner AutoencoderRAE module."""
    inner = getattr(rae_or_model, "model", rae_or_model)
    if not hasattr(inner, "encoder"):
        raise TypeError(
            "Expected RecoveryRAE (loaded) or AutoencoderRAE with `.encoder` attribute."
        )
    return inner


def inspect_dino_encoder_geometry(rae_or_model: Any) -> dict[str, int]:
    """Inspect the actual loaded DINO encoder architecture and return verified counts."""
    inner = _resolve_rae_inner(rae_or_model)
    encoder = inner.encoder
    blocks = encoder.encoder.layer
    cfg = encoder.config
    num_layers = int(len(blocks))
    hidden_dim = int(cfg.hidden_size)
    num_registers = int(getattr(cfg, "num_register_tokens", DINO_NUM_REGISTERS))
    num_cls = 1
    num_special = num_cls + num_registers
    num_patches = int(getattr(inner, "num_patches", DINO_NUM_PATCHES))
    grid_size = int(round(math.sqrt(num_patches)))
    if grid_size * grid_size != num_patches:
        raise ValueError(f"num_patches={num_patches} is not a perfect square.")
    return {
        "num_layers": num_layers,
        "hidden_dim": hidden_dim,
        "num_cls": num_cls,
        "num_registers": num_registers,
        "num_special": num_special,
        "num_patches": num_patches,
        "total_tokens": num_special + num_patches,
        "grid_size": grid_size,
    }


def split_dino_hidden_state(
    hidden_states: torch.Tensor,
    *,
    num_cls: int = DINO_NUM_CLS,
    num_registers: int = DINO_NUM_REGISTERS,
    num_patches: int | None = None,
) -> dict[str, torch.Tensor]:
    """Split complete hidden state [B, 1+R+P, D] into CLS, register, and patch slices."""
    if hidden_states.ndim != 3:
        raise ValueError(
            f"Expected 3D hidden_states [B, T, D], got shape {tuple(hidden_states.shape)}"
        )
    num_special = int(num_cls) + int(num_registers)
    total_tokens = int(hidden_states.shape[1])
    if total_tokens <= num_special:
        raise ValueError(
            f"hidden_states token count {total_tokens} <= num_special {num_special}"
        )
    if num_patches is not None and total_tokens != num_special + int(num_patches):
        raise ValueError(
            f"Expected {num_special + int(num_patches)} total tokens "
            f"({num_cls} CLS + {num_registers} reg + {num_patches} patches), "
            f"got {total_tokens}"
        )
    return {
        "cls": hidden_states[:, :num_cls, :],
        "registers": hidden_states[:, num_cls:num_special, :],
        "special": hidden_states[:, :num_special, :],
        "patches": hidden_states[:, num_special:, :],
        "hidden_state": hidden_states,
    }


def assemble_dino_hidden_state(
    cls_token: torch.Tensor,
    register_tokens: torch.Tensor,
    patch_tokens: torch.Tensor,
) -> torch.Tensor:
    """Reassemble [CLS (1), registers (R), patches (P)] into [B, 1+R+P, D]."""
    if cls_token.ndim == 2:
        cls_token = cls_token.unsqueeze(1)
    if cls_token.ndim != 3 or register_tokens.ndim != 3 or patch_tokens.ndim != 3:
        raise ValueError(
            f"Expected 3D tensors, got cls={tuple(cls_token.shape)}, "
            f"reg={tuple(register_tokens.shape)}, patches={tuple(patch_tokens.shape)}"
        )
    if cls_token.shape[0] != register_tokens.shape[0] or cls_token.shape[0] != patch_tokens.shape[0]:
        raise ValueError("Batch size mismatch when assembling DINO hidden state.")
    if cls_token.shape[2] != register_tokens.shape[2] or cls_token.shape[2] != patch_tokens.shape[2]:
        raise ValueError("Hidden dimension mismatch when assembling DINO hidden state.")
    return torch.cat([cls_token, register_tokens, patch_tokens], dim=1)


def validate_one_based_layers(layers: Sequence[int], num_layers: int) -> tuple[int, ...]:
    """Validate and deduplicate sorted 1-based layer indices in [1, num_layers]."""
    if not layers:
        raise ValueError("layers must be non-empty")
    out: list[int] = []
    for layer in layers:
        idx = int(layer)
        if idx < 1 or idx > num_layers:
            raise ValueError(
                f"1-based DINO layer index {idx} out of bounds [1, {num_layers}]"
            )
        if idx not in out:
            out.append(idx)
    return tuple(sorted(out))


def extract_dino_intermediate_hidden_states(
    rae_or_model: Any,
    rgb: torch.Tensor,
    layers: Sequence[int] = DINO_CANDIDATE_LAYERS,
) -> dict[int, torch.Tensor]:
    """Extract raw unnormalized complete hidden states [B, 261, 1024] via forward hooks.

    Uses the exact preprocessing of `rae.model._resize_and_normalize(rgb)` for every layer.
    Layer numbering is 1-based (layer L hooks `encoder.encoder.layer[L - 1]`).
    """
    inner = _resolve_rae_inner(rae_or_model)
    geom = inspect_dino_encoder_geometry(inner)
    layer_ids = validate_one_based_layers(layers, geom["num_layers"])

    encoder = inner.encoder
    blocks = encoder.encoder.layer
    captured: dict[int, torch.Tensor] = {}
    handles = []

    def _make_hook(layer_id: int):
        def _hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
            tensor = output[0] if isinstance(output, tuple) else output
            captured[layer_id] = tensor

        return _hook

    try:
        for lid in layer_ids:
            handles.append(blocks[lid - 1].register_forward_hook(_make_hook(lid)))
        pixel_values = inner._resize_and_normalize(rgb)
        _ = encoder(pixel_values, output_hidden_states=False)
    finally:
        for h in handles:
            h.remove()

    expected_tokens = geom["total_tokens"]
    expected_dim = geom["hidden_dim"]
    batch_size = int(rgb.shape[0])
    for lid in layer_ids:
        if lid not in captured:
            raise RuntimeError(f"Forward hook failed to capture DINO layer {lid}")
        h = captured[lid]
        if tuple(h.shape) != (batch_size, expected_tokens, expected_dim):
            raise ValueError(
                f"Layer {lid} hidden state shape mismatch: got {tuple(h.shape)}, "
                f"expected {(batch_size, expected_tokens, expected_dim)}"
            )
    return captured


class FrozenDINOContinuation(nn.Module):
    """Continue frozen DINO blocks L+1..24 -> final LN -> RAE latent standardization.

    Reuses the exact loaded encoder modules without reapplying patch or position
    embeddings, preserving CLS and register tokens while keeping all encoder and
    RAE parameters frozen and allowing gradients with respect to `hidden_states`.
    """

    def __init__(self, rae_or_model: Any) -> None:
        super().__init__()
        inner = _resolve_rae_inner(rae_or_model)
        geom = inspect_dino_encoder_geometry(inner)
        self.rae_model = inner
        self.encoder = inner.encoder
        self.num_layers = geom["num_layers"]
        self.hidden_dim = geom["hidden_dim"]
        self.num_cls = geom["num_cls"]
        self.num_registers = geom["num_registers"]
        self.num_special = geom["num_special"]
        self.num_patches = geom["num_patches"]
        self.total_tokens = geom["total_tokens"]
        self.grid_size = geom["grid_size"]

        # Freeze all encoder and RAE parameters permanently; keep eval mode.
        self.rae_model.requires_grad_(False)
        self.rae_model.eval()

    def train(self, mode: bool = True) -> "FrozenDINOContinuation":
        # Keep frozen encoder and RAE strictly in eval mode (no dropout / noising).
        super().train(False)
        self.rae_model.eval()
        return self

    def forward(
        self,
        hidden_states: torch.Tensor,
        start_layer: int,
    ) -> torch.Tensor:
        """Continue raw intermediate hidden states [B, 261, 1024] from 1-based `start_layer`.

        Runs blocks `start_layer + 1 ... num_layers`, applies `encoder.layernorm`,
        extracts spatial patch tokens `[:, num_special:]`, reshapes to `[B, D, H, W]`,
        and applies exact RAE latent normalization and scaling factor.
        """
        layer_idx = int(start_layer)
        if layer_idx < 1 or layer_idx > self.num_layers:
            raise ValueError(
                f"start_layer must be in [1, {self.num_layers}], got {layer_idx}"
            )
        if hidden_states.ndim != 3:
            raise ValueError(
                f"Expected 3D hidden_states [B, T, D], got {tuple(hidden_states.shape)}"
            )
        if (
            int(hidden_states.shape[1]) != self.total_tokens
            or int(hidden_states.shape[2]) != self.hidden_dim
        ):
            raise ValueError(
                f"hidden_states shape mismatch: got {tuple(hidden_states.shape)}, "
                f"expected (B, {self.total_tokens}, {self.hidden_dim})"
            )

        h = hidden_states
        blocks = self.encoder.encoder.layer
        for blk in blocks[layer_idx:]:
            h = blk(h, attention_mask=None)
        h = self.encoder.layernorm(h)

        patches = h[:, self.num_special :, :]
        batch_size = int(patches.shape[0])
        if getattr(self.rae_model, "reshape_to_2d", True):
            z = (
                patches.transpose(1, 2)
                .contiguous()
                .view(batch_size, self.hidden_dim, self.grid_size, self.grid_size)
            )
        else:
            z = patches

        z = self.rae_model._normalize_latents(z)
        scaling = float(getattr(self.rae_model.config, "scaling_factor", 1.0))
        if scaling != 1.0:
            z = z * scaling
        return z

    def decode_latents(self, z: torch.Tensor) -> torch.Tensor:
        """Decode native [B, 1024, 16, 16] latents through the frozen RAE decoder."""
        out = self.rae_model.decode(z)
        rgb = out.sample if hasattr(out, "sample") else out
        return rgb.clamp(0.0, 1.0)

    def forward_and_decode(
        self,
        hidden_states: torch.Tensor,
        start_layer: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Continue hidden states to native RAE latents and decode to RGB [0, 1]."""
        z = self.forward(hidden_states, start_layer=start_layer)
        rgb = self.decode_latents(z)
        return z, rgb


def verify_frozen_continuation_equivalence(
    rae_or_model: Any,
    rgb: torch.Tensor,
    layers: Sequence[int] = DINO_CANDIDATE_LAYERS,
    atol: float = 1e-4,
) -> dict[int, dict[str, Any]]:
    """Verify FP32 exact equivalence between full encoder and FrozenDINOContinuation."""
    inner = _resolve_rae_inner(rae_or_model)
    continuation = FrozenDINOContinuation(inner)

    orig_dtype = next(inner.encoder.parameters()).dtype
    rgb_fp32 = rgb.detach().to(dtype=torch.float32)

    was_training = inner.training
    inner.eval()
    try:
        # Run equivalence test strictly in FP32 with autocast disabled.
        device_type = rgb_fp32.device.type
        if orig_dtype != torch.float32:
            inner.encoder.to(dtype=torch.float32)
            inner._latents_mean = inner._latents_mean.to(dtype=torch.float32)
            inner._latents_std = inner._latents_std.to(dtype=torch.float32)
            inner.encoder_mean = inner.encoder_mean.to(dtype=torch.float32)
            inner.encoder_std = inner.encoder_std.to(dtype=torch.float32)

        with torch.no_grad(), torch.amp.autocast(device_type=device_type, enabled=False):
            enc_out = inner.encode(rgb_fp32)
            ref_latent = (
                enc_out.latent if hasattr(enc_out, "latent") else enc_out
            ).to(dtype=torch.float32)
            intermediate = extract_dino_intermediate_hidden_states(
                inner, rgb_fp32, layers=layers
            )
            results: dict[int, dict[str, Any]] = {}
            ref_flat = ref_latent.flatten(1)
            for lid, h in intermediate.items():
                z_cont = continuation(h, start_layer=lid).to(dtype=torch.float32)
                diff = (z_cont - ref_latent).abs()
                max_abs = float(diff.max().item())
                mean_abs = float(diff.mean().item())
                cos = float(
                    torch.nn.functional.cosine_similarity(
                        z_cont.flatten(1), ref_flat, dim=-1
                    )
                    .mean()
                    .item()
                )
                results[int(lid)] = {
                    "layer": int(lid),
                    "max_abs_diff": max_abs,
                    "mean_abs_diff": mean_abs,
                    "cosine_sim": cos,
                    "atol": float(atol),
                    "passed": bool(max_abs <= atol),
                }
    finally:
        if orig_dtype != torch.float32:
            inner.encoder.to(dtype=orig_dtype)
            inner._latents_mean = inner._latents_mean.to(dtype=orig_dtype)
            inner._latents_std = inner._latents_std.to(dtype=orig_dtype)
            inner.encoder_mean = inner.encoder_mean.to(dtype=orig_dtype)
            inner.encoder_std = inner.encoder_std.to(dtype=orig_dtype)
        inner.train(was_training)

    return results
