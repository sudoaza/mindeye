"""Stage 7 target extraction, spatial residual decomposition, and intermediate UBM hooks.

Key invariants:
- Spatial residuals are computed AFTER removing `train_fit`-only positional mean and
  per-image global mean:
      delta = patches - train_position_mean
      global_target = delta.mean(dim=1, keepdim=True)
      spatial_target = delta - global_target
- Raw hidden states and analysis-normalized representations are strictly separated.
  Normalized representations are NEVER fed back into frozen DINO continuation blocks.
- Intermediate UBM states are extracted across relative depths [0.25, 0.50, 0.75, 1.0]
  in canonical [B, 63, 1, 768] format while preserving electrode ordering and stripping
  trailing register tokens.
"""

from __future__ import annotations

import gc
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors_pt

from mindseye.cache import atomic_path, sha256_file, write_json
from mindseye.models.dino_continuation import (
    DINO_CANDIDATE_LAYERS,
    DINO_GRID_SIZE,
    DINO_HIDDEN_DIM,
    DINO_NUM_PATCHES,
    DINO_NUM_SPECIAL,
    PINNED_RAE_REPO,
    PINNED_RAE_REVISION,
    extract_dino_intermediate_hidden_states,
    inspect_dino_encoder_geometry,
    split_dino_hidden_state,
)

UBM_RELATIVE_DEPTHS: tuple[float, ...] = (0.25, 0.50, 0.75, 1.0)
SPATIAL_RESOLUTIONS: tuple[int, ...] = (2, 4, 8, 16)


# ---------------------------------------------------------------------------
# Spatial residual decomposition & standardization (train_fit only)
# ---------------------------------------------------------------------------


def decompose_dino_patches(
    patches: torch.Tensor,
    train_position_mean: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decompose patch tokens [B, P, D] into global [B, D] and zero-mean spatial [B, P, D].

    Exact specification (Stage 7.0 Section 2.1):
        delta = patches - train_position_mean
        global_target = delta.mean(dim=1, keepdim=True)
        spatial_target = delta - global_target
    """
    if patches.ndim != 3:
        raise ValueError(f"Expected patches [B, P, D], got {tuple(patches.shape)}")
    pos_mean = train_position_mean.to(device=patches.device, dtype=patches.dtype)
    if pos_mean.ndim == 2:
        pos_mean = pos_mean.unsqueeze(0)
    if pos_mean.shape[1:] != patches.shape[1:]:
        raise ValueError(
            f"train_position_mean shape {tuple(pos_mean.shape)} does not match "
            f"patches shape {tuple(patches.shape)}"
        )
    delta = patches - pos_mean
    global_target = delta.mean(dim=1, keepdim=True)
    spatial_target = delta - global_target
    return global_target.squeeze(1), spatial_target


def recompose_dino_patches(
    global_target: torch.Tensor,
    spatial_target: torch.Tensor,
    train_position_mean: torch.Tensor,
) -> torch.Tensor:
    """Invert `decompose_dino_patches` exactly back into raw patch token coordinates."""
    if global_target.ndim == 2:
        global_target = global_target.unsqueeze(1)
    pos_mean = train_position_mean.to(device=spatial_target.device, dtype=spatial_target.dtype)
    if pos_mean.ndim == 2:
        pos_mean = pos_mean.unsqueeze(0)
    return pos_mean + global_target.to(dtype=spatial_target.dtype) + spatial_target


def enforce_zero_spatial_mean(spatial: torch.Tensor) -> torch.Tensor:
    """Enforce exact zero mean across the spatial token axis (dim=1 for [B, S, D])."""
    if spatial.ndim == 3:
        return spatial - spatial.mean(dim=1, keepdim=True)
    if spatial.ndim == 4:
        # [B, D, H, W]
        return spatial - spatial.mean(dim=(2, 3), keepdim=True)
    raise ValueError(f"Expected 3D [B, S, D] or 4D [B, D, H, W], got {tuple(spatial.shape)}")


def pool_spatial_residuals(
    spatial_16x16: torch.Tensor,
    resolutions: Sequence[int] = SPATIAL_RESOLUTIONS,
) -> dict[int, torch.Tensor]:
    """Pool spatial residual tokens [B, G*G, D] to multi-scale zero-mean grids [B, r*r, D]."""
    if spatial_16x16.ndim != 3:
        raise ValueError(
            f"Expected spatial_16x16 [B, P, D], got {tuple(spatial_16x16.shape)}"
        )
    b, p, d = spatial_16x16.shape
    g = int(round(math.sqrt(p)))
    if g * g != p:
        raise ValueError(f"Spatial token count {p} is not a perfect square.")
    grid = spatial_16x16.transpose(1, 2).contiguous().view(b, d, g, g)
    out: dict[int, torch.Tensor] = {}
    for res in resolutions:
        r = int(res)
        if r <= 0 or r > g or g % r != 0:
            raise ValueError(f"Resolution {r} must evenly divide base grid {g}.")
        if r == g:
            pooled = spatial_16x16
        else:
            stride = g // r
            pooled_2d = F.avg_pool2d(grid, kernel_size=stride, stride=stride)
            pooled = pooled_2d.view(b, d, r * r).transpose(1, 2).contiguous()
        out[r] = enforce_zero_spatial_mean(pooled)
    return out


def upsample_spatial_grid_tokens(
    coarse_tokens: torch.Tensor,
    target_grid_size: int = DINO_GRID_SIZE,
    mode: str = "bilinear",
) -> torch.Tensor:
    """Upsample [B, r*r, D] spatial tokens to [B, G*G, D] and preserve zero spatial mean."""
    if coarse_tokens.ndim != 3:
        raise ValueError(f"Expected [B, S, D], got {tuple(coarse_tokens.shape)}")
    b, s, d = coarse_tokens.shape
    r = int(round(math.sqrt(s)))
    if r * r != s:
        raise ValueError(f"Token count {s} is not a perfect square.")
    if r == target_grid_size:
        return enforce_zero_spatial_mean(coarse_tokens)
    grid = coarse_tokens.transpose(1, 2).contiguous().view(b, d, r, r)
    kwargs = {"align_corners": False} if mode in ("bilinear", "bicubic") else {}
    up = F.interpolate(grid, size=(target_grid_size, target_grid_size), mode=mode, **kwargs)
    tokens = up.view(b, d, target_grid_size * target_grid_size).transpose(1, 2).contiguous()
    return enforce_zero_spatial_mean(tokens)


@dataclass
class TargetStandardizer:
    """Train-only per-feature standardizer with floor and constant-dimension exclusion."""

    mean: torch.Tensor
    std: torch.Tensor
    active_mask: torch.Tensor
    eps: float = 1e-6
    constant_tol: float = 1e-5

    @classmethod
    def fit(
        cls,
        y_train: torch.Tensor,
        *,
        eps: float = 1e-6,
        constant_tol: float = 1e-5,
    ) -> "TargetStandardizer":
        """Fit mean, std, and active mask exclusively on training samples (axis 0)."""
        if y_train.ndim < 2:
            raise ValueError(f"Expected y_train with batch dim 0, got {tuple(y_train.shape)}")
        y64 = y_train.detach().to(dtype=torch.float64)
        mean = y64.mean(dim=0)
        std_raw = y64.std(dim=0, unbiased=False)
        active = std_raw > float(constant_tol)
        denom = torch.clamp(std_raw, min=float(eps))
        return cls(
            mean=mean.to(dtype=torch.float32),
            std=denom.to(dtype=torch.float32),
            active_mask=active.to(dtype=torch.bool),
            eps=float(eps),
            constant_tol=float(constant_tol),
        )

    def transform(self, y: torch.Tensor) -> torch.Tensor:
        mean = self.mean.to(device=y.device, dtype=y.dtype)
        std = self.std.to(device=y.device, dtype=y.dtype)
        return (y - mean) / std

    def inverse_transform(self, y_tilde: torch.Tensor) -> torch.Tensor:
        mean = self.mean.to(device=y_tilde.device, dtype=y_tilde.dtype)
        std = self.std.to(device=y_tilde.device, dtype=y_tilde.dtype)
        return y_tilde * std + mean

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mean.detach().cpu(),
            "std": self.std.detach().cpu(),
            "active_mask": self.active_mask.detach().cpu(),
            "eps": float(self.eps),
            "constant_tol": float(self.constant_tol),
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "TargetStandardizer":
        return cls(
            mean=torch.as_tensor(state["mean"], dtype=torch.float32),
            std=torch.as_tensor(state["std"], dtype=torch.float32),
            active_mask=torch.as_tensor(state["active_mask"], dtype=torch.bool),
            eps=float(state.get("eps", 1e-6)),
            constant_tol=float(state.get("constant_tol", 1e-5)),
        )


# ---------------------------------------------------------------------------
# Intermediate UBM hidden-state extraction (Pretrained Base v0.1 & LoRA)
# ---------------------------------------------------------------------------


def resolve_ubm_depth_indices(
    num_layers: int,
    relative_depths: Sequence[float] = UBM_RELATIVE_DEPTHS,
) -> dict[float, int]:
    """Map relative depths in (0, 1] to 1-based UBM transformer block indices."""
    if num_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers}")
    resolved: dict[float, int] = {}
    for d in relative_depths:
        df = float(d)
        if not (0.0 < df <= 1.0):
            raise ValueError(f"Relative depth must be in (0, 1], got {df}")
        idx = int(round(df * num_layers))
        idx = max(1, min(num_layers, idx))
        resolved[df] = idx
    return resolved


def locate_ubm_pretrained_module(ubm_model: Any) -> nn.Module:
    """Unwrap UBMDownstreamModel / PeftModel / PretrainedEncoder to PretrainedModule."""
    candidates: list[Any] = [ubm_model]
    seen: set[int] = set()
    while candidates:
        obj = candidates.pop(0)
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        enc = getattr(obj, "encoder", None)
        if enc is not None and hasattr(enc, "layers"):
            return obj
        for attr in ("backbone", "ubm", "base_model", "model", "_model"):
            child = getattr(obj, attr, None)
            if child is not None and id(child) not in seen:
                candidates.append(child)
    raise AttributeError(
        "Could not locate PretrainedModule with `.encoder.layers` inside UBM model."
    )


def _get_ubm_layer_list(transformer_encoder: nn.Module) -> list[nn.Module]:
    """Return ordered list of UBM transformer blocks from ModuleDict or ModuleList."""
    layers = transformer_encoder.layers
    if isinstance(layers, nn.ModuleDict):
        keys = sorted(layers.keys(), key=lambda k: int(k))
        return [layers[k] for k in keys]
    if isinstance(layers, (nn.ModuleList, Sequence)):
        return list(layers)
    raise TypeError(f"Unsupported UBM encoder.layers container: {type(layers)}")


def _unpack_ubm_layer_output(
    raw_output: torch.Tensor,
    *,
    n_channels: int,
    n_register_tokens: int,
) -> torch.Tensor:
    """Unpack TorchTitan packed [1, sub_B*(C+R), D] or [sub_B, C+R, D] to [sub_B, C, 1, D]."""
    seq_per_sample = int(n_channels) + int(n_register_tokens)
    if raw_output.ndim == 3 and int(raw_output.shape[0]) == 1 and int(raw_output.shape[1]) % seq_per_sample == 0:
        total_tok = int(raw_output.shape[1])
        dim = int(raw_output.shape[2])
        sub_b = total_tok // seq_per_sample
        unpacked = raw_output[0].view(sub_b, seq_per_sample, dim)
    elif raw_output.ndim == 3 and int(raw_output.shape[1]) == seq_per_sample:
        unpacked = raw_output
    elif raw_output.ndim == 3 and int(raw_output.shape[1]) == n_channels and n_register_tokens == 0:
        unpacked = raw_output
    else:
        raise ValueError(
            f"Unexpected UBM layer output shape {tuple(raw_output.shape)} for "
            f"n_channels={n_channels}, n_register_tokens={n_register_tokens}."
        )
    if n_register_tokens > 0:
        channel_tokens = unpacked[:, :-n_register_tokens, :]
    else:
        channel_tokens = unpacked
    if int(channel_tokens.shape[1]) != int(n_channels):
        raise ValueError(
            f"Expected {n_channels} channel tokens after stripping registers, "
            f"got {channel_tokens.shape[1]}"
        )
    return channel_tokens.unsqueeze(2).contiguous()  # [sub_B, C, 1, D]


def _run_ubm_forward_tokens(
    ubm_model: Any,
    x_batch: torch.Tensor,
    channel_positions: torch.Tensor,
) -> torch.Tensor:
    """Run canonical token extraction across UBMDownstreamModel or PretrainedEncoder."""
    if hasattr(ubm_model, "forward_tokens"):
        return ubm_model.forward_tokens(x_batch, channel_positions)
    if callable(ubm_model):
        return ubm_model(x=x_batch, channel_positions=channel_positions)
    if hasattr(ubm_model, "encode"):
        return ubm_model.encode(x_batch, channel_positions=channel_positions)
    raise AttributeError(
        "UBM model must expose `forward_tokens(x, pos)` or callable `(x=..., channel_positions=...)`."
    )


@torch.no_grad()
def extract_ubm_intermediate_tokens(
    ubm_model: Any,
    x: torch.Tensor,
    channel_positions: torch.Tensor,
    *,
    relative_depths: Sequence[float] = UBM_RELATIVE_DEPTHS,
    batch_size: int = 256,
    device: torch.device | str | None = None,
    output_dtype: torch.dtype = torch.float16,
    verify_final_layer: bool = True,
    final_atol: float = 1e-3,
) -> tuple[dict[int, torch.Tensor], dict[str, Any]]:
    """Extract canonical [N, 63, 1, 768] tokens at selected UBM intermediate depths.

    Works transparently for both bare pretrained UBM Base v0.1 and PEFT-wrapped
    Stage 6.7 UBM-LoRA. Hooks `encoder.layers[L - 1]`, unpacks TorchTitan varlen
    packing, strips trailing register tokens, preserves channel order, and applies
    `encoder.norm` for the final block (depth 1.0) so depth 1.0 equals canonical
    UBM output.
    """
    pretrained_mod = locate_ubm_pretrained_module(ubm_model)
    transformer = pretrained_mod.encoder
    blocks = _get_ubm_layer_list(transformer)
    num_layers = len(blocks)
    n_registers = int(
        getattr(getattr(pretrained_mod, "config", None), "n_register_tokens", 0)
    )
    final_norm = getattr(transformer, "norm", None)

    depth_map = resolve_ubm_depth_indices(num_layers, relative_depths=relative_depths)
    layer_ids = sorted(set(depth_map.values()))

    n_trials = int(x.shape[0])
    n_channels = int(x.shape[1])
    if device is None:
        try:
            device = next(pretrained_mod.parameters()).device
        except StopIteration:
            device = x.device
    device = torch.device(device)

    if channel_positions.ndim == 2:
        pos_base = channel_positions.to(device=device, dtype=torch.float32)
    else:
        pos_base = channel_positions.to(device=device, dtype=torch.float32)

    all_chunks: dict[int, list[torch.Tensor]] = {lid: [] for lid in layer_ids}
    final_max_diff: float | None = None

    was_training = bool(getattr(ubm_model, "training", False))
    if hasattr(ubm_model, "eval"):
        ubm_model.eval()

    try:
        for start in range(0, n_trials, int(batch_size)):
            end = min(n_trials, start + int(batch_size))
            xb = x[start:end].to(device=device, dtype=torch.float32, non_blocking=True)
            sub_n = int(xb.shape[0])
            if pos_base.ndim == 2:
                pb = pos_base.unsqueeze(0).expand(sub_n, -1, -1).contiguous()
            else:
                pb = pos_base[start:end]

            batch_buf: dict[int, list[torch.Tensor]] = {lid: [] for lid in layer_ids}
            batch_final_fp32: list[torch.Tensor] = []
            handles = []

            def _make_hook(layer_id: int):
                is_final = layer_id == num_layers

                def _hook(_mod: nn.Module, _inp: tuple[Any, ...], out: Any) -> None:
                    t = out[0] if isinstance(out, tuple) else out
                    if is_final and final_norm is not None:
                        t_normed = final_norm(t)
                    else:
                        t_normed = t
                    unpacked = _unpack_ubm_layer_output(
                        t_normed,
                        n_channels=n_channels,
                        n_register_tokens=n_registers,
                    )
                    if is_final and verify_final_layer and start == 0:
                        batch_final_fp32.append(unpacked.detach().to(device="cpu", dtype=torch.float32))
                    batch_buf[layer_id].append(unpacked.detach().to(device="cpu", dtype=output_dtype))

                return _hook

            try:
                for lid in layer_ids:
                    handles.append(blocks[lid - 1].register_forward_hook(_make_hook(lid)))
                canonical_out = _run_ubm_forward_tokens(ubm_model, xb, pb)
            finally:
                for h in handles:
                    h.remove()

            for lid in layer_ids:
                if not batch_buf[lid]:
                    raise RuntimeError(f"UBM hook did not fire for layer {lid}")
                cat_b = torch.cat(batch_buf[lid], dim=0)
                if int(cat_b.shape[0]) != sub_n:
                    raise RuntimeError(
                        f"UBM layer {lid} batch size mismatch: got {cat_b.shape[0]}, expected {sub_n}"
                    )
                all_chunks[lid].append(cat_b)

            if verify_final_layer and num_layers in layer_ids and start == 0:
                ref = canonical_out.detach().cpu().to(dtype=torch.float32)
                if ref.ndim == 3:
                    ref = ref.unsqueeze(2)
                hooked_final = torch.cat(batch_final_fp32, dim=0)
                diff = float((hooked_final - ref).abs().max().item())
                final_max_diff = diff
                if diff > float(final_atol):
                    raise RuntimeError(
                        f"UBM final layer hook mismatch vs canonical forward_tokens (FP32): "
                        f"max_abs_diff={diff:.6e} > {final_atol}"
                    )
    finally:
        if was_training and hasattr(ubm_model, "train"):
            ubm_model.train()

    tokens_by_layer = {lid: torch.cat(chunks, dim=0) for lid, chunks in all_chunks.items()}
    meta = {
        "num_layers": num_layers,
        "n_register_tokens": n_registers,
        "relative_depths": {f"{k:.2f}": int(v) for k, v in depth_map.items()},
        "layer_ids": layer_ids,
        "n_trials": n_trials,
        "n_channels": n_channels,
        "hidden_dim": int(tokens_by_layer[layer_ids[0]].shape[-1]),
        "final_layer_max_abs_diff": final_max_diff,
    }
    return tokens_by_layer, meta


# ---------------------------------------------------------------------------
# Streaming FP16 intermediate DINO target bank (memory-safe, train_fit only)
# ---------------------------------------------------------------------------


def _load_single_rgb(path: str, size: int = 256) -> torch.Tensor:
    with Image.open(path) as im:
        im_rgb = im.convert("RGB")
        if im_rgb.size != (size, size):
            im_rgb = im_rgb.resize((size, size), Image.BICUBIC)
        arr = np.asarray(im_rgb, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1)


def _load_rgb_batch(image_paths: Sequence[str], size: int = 256) -> torch.Tensor:
    """Load RGB uint8 images and resize to [B, 3, size, size] float32 in [0, 1]."""
    if len(image_paths) <= 4:
        return torch.stack([_load_single_rgb(p, size=size) for p in image_paths], dim=0)
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=min(8, len(image_paths))) as ex:
        tensors = list(ex.map(lambda p: _load_single_rgb(p, size=size), image_paths))
    return torch.stack(tensors, dim=0)


@torch.no_grad()
def fit_dino_layer_train_statistics(
    rae_or_model: Any,
    train_image_paths: Sequence[str],
    *,
    layers: Sequence[int] = DINO_CANDIDATE_LAYERS,
    batch_size: int = 64,
    device: torch.device | str = "cuda",
) -> dict[int, dict[str, torch.Tensor]]:
    """Streaming train_fit-only pass computing exact positional and special token means."""
    device = torch.device(device)
    geom = inspect_dino_encoder_geometry(rae_or_model)
    num_special = geom["num_special"]
    num_patches = geom["num_patches"]
    hidden_dim = geom["hidden_dim"]

    sum_patches = {
        int(l): torch.zeros((num_patches, hidden_dim), dtype=torch.float64, device=device)
        for l in layers
    }
    sum_special = {
        int(l): torch.zeros((num_special, hidden_dim), dtype=torch.float64, device=device)
        for l in layers
    }
    n_seen = 0
    total_n = len(train_image_paths)
    for b_idx, start in enumerate(range(0, total_n, int(batch_size))):
        batch_paths = train_image_paths[start : start + int(batch_size)]
        rgb = _load_rgb_batch(batch_paths).to(device=device, dtype=torch.float32, non_blocking=True)
        hidden = extract_dino_intermediate_hidden_states(rae_or_model, rgb, layers=layers)
        for lid, h in hidden.items():
            parts = split_dino_hidden_state(
                h,
                num_cls=geom["num_cls"],
                num_registers=geom["num_registers"],
                num_patches=num_patches,
            )
            sum_patches[lid] += parts["patches"].detach().to(dtype=torch.float64).sum(dim=0)
            sum_special[lid] += parts["special"].detach().to(dtype=torch.float64).sum(dim=0)
        n_seen += len(batch_paths)
        if (b_idx + 1) % 30 == 0 or n_seen == total_n:
            print(f"[S7.0:DINO:Pass1] {n_seen}/{total_n} train_fit images", flush=True)

    if n_seen == 0:
        raise ValueError("train_image_paths is empty.")

    stats: dict[int, dict[str, torch.Tensor]] = {}
    for lid in layers:
        pos_mean = (sum_patches[int(lid)] / float(n_seen)).detach().to(device="cpu", dtype=torch.float32)
        spec_mean = (sum_special[int(lid)] / float(n_seen)).detach().to(device="cpu", dtype=torch.float32)
        stats[int(lid)] = {
            "train_position_mean": pos_mean,
            "train_special_mean": spec_mean,
            "n_train_images": torch.tensor([n_seen], dtype=torch.int64),
        }
    return stats


def _layer_shard_path(cache_dir: Path, layer: int) -> Path:
    return cache_dir / f"dino_layer_{int(layer):02d}.safetensors"


def _layer_16x16_train_shard_path(scratch_dir: Path, layer: int) -> Path:
    return scratch_dir / f"dino_layer_{int(layer):02d}_train_16x16.fp16.npy"


@torch.no_grad()
def extract_and_cache_dino_layer_bank(
    rae_or_model: Any,
    *,
    ordered_image_ids: Sequence[str],
    image_path_by_id: Mapping[str, str],
    train_fit_image_ids: Sequence[str],
    eval_image_ids: Sequence[str],
    cache_dir: Path,
    layers: Sequence[int] = DINO_CANDIDATE_LAYERS,
    batch_size: int = 64,
    device: torch.device | str = "cuda",
    force: bool = False,
) -> dict[str, Any]:
    """Extract and save FP16 intermediate DINO layer shards with train_fit-only stats.

    Memory & disk strategy:
    - Each layer shard stores compact multi-scale targets for ALL unique images:
        * special_tokens [U, 5, 1024] FP16 (raw unnormalized CLS + 4 registers)
        * global_target [U, 1024] FP16 (train_position_mean-centered global patch mean)
        * spatial_2x2 [U, 4, 1024] FP16
        * spatial_4x4 [U, 16, 1024] FP16
        * spatial_8x8 [U, 64, 1024] FP16 (for eval_image_ids; compact!)
        * eval_spatial_16x16 [E, 256, 1024] FP16 (for eval_image_ids)
        * train_position_mean [256, 1024] FP32
        * train_special_mean [5, 1024] FP32
    - Shards are written atomically as safetensors (~1.9 GB/layer) and NEVER loaded
      all 6 layers into RAM simultaneously.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "manifest.json"

    layer_ids = tuple(sorted(int(l) for l in layers))
    ordered_ids = [str(i) for i in ordered_image_ids]
    id_to_idx = {iid: idx for idx, iid in enumerate(ordered_ids)}
    train_set = set(str(i) for i in train_fit_image_ids)
    eval_ids = [str(i) for i in eval_image_ids if str(i) in id_to_idx]
    eval_idx_list = [id_to_idx[iid] for iid in eval_ids]
    eval_idx_to_pos = {idx: pos for pos, idx in enumerate(eval_idx_list)}

    expected_split_fp = sha256_text(
        json.dumps(
            {
                "repo": PINNED_RAE_REPO,
                "revision": PINNED_RAE_REVISION,
                "layers": list(layer_ids),
                "n_images": len(ordered_ids),
                "first_last": [ordered_ids[0], ordered_ids[-1]] if ordered_ids else [],
                "n_train_fit": len(train_set),
                "n_eval": len(eval_ids),
            },
            sort_keys=True,
        )
    )

    if not force and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("fingerprint") == expected_split_fp
            and all(_layer_shard_path(cache_dir, lid).exists() for lid in layer_ids)
        ):
            return manifest

    device = torch.device(device)
    geom = inspect_dino_encoder_geometry(rae_or_model)
    num_special = geom["num_special"]
    num_patches = geom["num_patches"]
    hidden_dim = geom["hidden_dim"]

    # Pass 1: exact train_fit-only positional & special means across all layers
    train_paths = [image_path_by_id[iid] for iid in ordered_ids if iid in train_set]
    train_stats = fit_dino_layer_train_statistics(
        rae_or_model,
        train_paths,
        layers=layer_ids,
        batch_size=batch_size,
        device=device,
    )

    # Pass 2: allocate temporary memmaps on fast local ephemeral disk (/tmp) whenever
    # >= 20 GiB free (avoiding 1 MB/s network-FS mmap stalls on MooseFS/NFS!), then write
    # ONLY the 6 sequential safetensors shards to cache_dir and remove tmp_dir immediately.
    import shutil
    import tempfile

    u_count = len(ordered_ids)
    e_count = len(eval_idx_list)
    tmp_root = Path(tempfile.gettempdir())
    if shutil.disk_usage(tmp_root).free >= 20 * (1024**3):
        tmp_dir = Path(tempfile.mkdtemp(prefix="stage7_dino_tmp_", dir=str(tmp_root)))
    else:
        tmp_dir = cache_dir / "_tmp_extract"
        tmp_dir.mkdir(parents=True, exist_ok=True)
    print(f"[S7.0:DINO:Pass2] Using fast scratch dir {tmp_dir} for {u_count} images ({e_count} eval)", flush=True)

    mmaps: dict[int, dict[str, np.memmap]] = {}
    for lid in layer_ids:
        mmaps[lid] = {
            "special_tokens": np.memmap(
                tmp_dir / f"l{lid}_special.fp16", dtype=np.float16, mode="w+", shape=(u_count, num_special, hidden_dim)
            ),
            "global_target": np.memmap(
                tmp_dir / f"l{lid}_global.fp16", dtype=np.float16, mode="w+", shape=(u_count, hidden_dim)
            ),
            "spatial_2x2": np.memmap(
                tmp_dir / f"l{lid}_s2.fp16", dtype=np.float16, mode="w+", shape=(u_count, 4, hidden_dim)
            ),
            "spatial_4x4": np.memmap(
                tmp_dir / f"l{lid}_s4.fp16", dtype=np.float16, mode="w+", shape=(u_count, 16, hidden_dim)
            ),
            "eval_spatial_8x8": np.memmap(
                tmp_dir / f"l{lid}_es8.fp16", dtype=np.float16, mode="w+", shape=(e_count, 64, hidden_dim)
            ),
            "eval_spatial_16x16": np.memmap(
                tmp_dir / f"l{lid}_es16.fp16", dtype=np.float16, mode="w+", shape=(e_count, num_patches, hidden_dim)
            ),
        }

    pos_means_dev = {
        lid: train_stats[lid]["train_position_mean"].to(device=device, dtype=torch.float32)
        for lid in layer_ids
    }

    for b_idx, start in enumerate(range(0, u_count, int(batch_size))):
        end = min(u_count, start + int(batch_size))
        batch_paths = [image_path_by_id[iid] for iid in ordered_ids[start:end]]
        rgb = _load_rgb_batch(batch_paths).to(device=device, dtype=torch.float32, non_blocking=True)
        hidden = extract_dino_intermediate_hidden_states(rae_or_model, rgb, layers=layer_ids)

        eval_local: list[tuple[int, int]] = []
        for offset in range(end - start):
            g_idx = start + offset
            if g_idx in eval_idx_to_pos:
                eval_local.append((offset, eval_idx_to_pos[g_idx]))

        for lid in layer_ids:
            parts = split_dino_hidden_state(
                hidden[lid],
                num_cls=geom["num_cls"],
                num_registers=geom["num_registers"],
                num_patches=num_patches,
            )
            g_tgt, s16 = decompose_dino_patches(parts["patches"], pos_means_dev[lid])
            pooled = pool_spatial_residuals(s16, resolutions=(2, 4, 8, 16))

            mmaps[lid]["special_tokens"][start:end] = (
                parts["special"].detach().to(device="cpu", dtype=torch.float16).numpy()
            )
            mmaps[lid]["global_target"][start:end] = (
                g_tgt.detach().to(device="cpu", dtype=torch.float16).numpy()
            )
            mmaps[lid]["spatial_2x2"][start:end] = (
                pooled[2].detach().to(device="cpu", dtype=torch.float16).numpy()
            )
            mmaps[lid]["spatial_4x4"][start:end] = (
                pooled[4].detach().to(device="cpu", dtype=torch.float16).numpy()
            )
            if eval_local:
                s8_cpu = pooled[8].detach().to(device="cpu", dtype=torch.float16).numpy()
                s16_cpu = pooled[16].detach().to(device="cpu", dtype=torch.float16).numpy()
                for local_i, eval_pos in eval_local:
                    mmaps[lid]["eval_spatial_8x8"][eval_pos] = s8_cpu[local_i]
                    mmaps[lid]["eval_spatial_16x16"][eval_pos] = s16_cpu[local_i]
        if (b_idx + 1) % 30 == 0 or end == u_count:
            print(f"[S7.0:DINO:Pass2] {end}/{u_count} images extracted", flush=True)

    # Finalize one layer shard at a time into safetensors and delete temporary memmaps immediately.
    shard_records: dict[str, Any] = {}
    eval_indices_tensor = torch.tensor(eval_idx_list, dtype=torch.int64)
    for lid in layer_ids:
        for mm in mmaps[lid].values():
            mm.flush()
        tensors = {
            "train_position_mean": train_stats[lid]["train_position_mean"].contiguous(),
            "train_special_mean": train_stats[lid]["train_special_mean"].contiguous(),
            "eval_indices": eval_indices_tensor,
            "special_tokens": torch.from_numpy(np.array(mmaps[lid]["special_tokens"], copy=True)),
            "global_target": torch.from_numpy(np.array(mmaps[lid]["global_target"], copy=True)),
            "spatial_2x2": torch.from_numpy(np.array(mmaps[lid]["spatial_2x2"], copy=True)),
            "spatial_4x4": torch.from_numpy(np.array(mmaps[lid]["spatial_4x4"], copy=True)),
            "eval_spatial_8x8": torch.from_numpy(np.array(mmaps[lid]["eval_spatial_8x8"], copy=True)),
            "eval_spatial_16x16": torch.from_numpy(np.array(mmaps[lid]["eval_spatial_16x16"], copy=True)),
        }
        shard_path = _layer_shard_path(cache_dir, lid)
        with atomic_path(shard_path) as tmp_out:
            save_safetensors_pt(tensors, str(tmp_out))
        shard_records[str(lid)] = {
            "path": str(shard_path),
            "sha256": sha256_file(shard_path),
            "size_mb": round(shard_path.stat().st_size / (1024 * 1024), 2),
        }
        del tensors
        for key, mm in list(mmaps[lid].items()):
            fname = Path(mm.filename)
            del mm
            mmaps[lid][key] = None  # type: ignore[assignment]
            if fname.exists():
                fname.unlink()
        gc.collect()

    try:
        tmp_dir.rmdir()
    except OSError:
        pass

    manifest = {
        "fingerprint": expected_split_fp,
        "repo": PINNED_RAE_REPO,
        "revision": PINNED_RAE_REVISION,
        "geometry": geom,
        "layers": list(layer_ids),
        "ordered_image_ids": ordered_ids,
        "eval_image_ids": eval_ids,
        "n_train_fit": len(train_set),
        "shards": shard_records,
    }
    write_json(manifest_path, manifest)
    return manifest


def sha256_text(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class DiskIntermediateDINOStore:
    """Lazy, one-layer-at-a-time reader for cached FP16 intermediate DINO shards."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)
        manifest_path = self.cache_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing intermediate DINO manifest: {manifest_path}")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.ordered_image_ids: list[str] = list(self.manifest["ordered_image_ids"])
        self.image_id_to_idx: dict[str, int] = {
            iid: idx for idx, iid in enumerate(self.ordered_image_ids)
        }
        self.eval_image_ids: list[str] = list(self.manifest["eval_image_ids"])
        self.eval_id_to_pos: dict[str, int] = {
            iid: pos for pos, iid in enumerate(self.eval_image_ids)
        }
        self.layers: tuple[int, ...] = tuple(int(l) for l in self.manifest["layers"])

    def load_layer(
        self,
        layer: int,
        *,
        keys: Sequence[str] | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> dict[str, torch.Tensor]:
        """Load selected tensors for a single DINO layer without touching other layers."""
        shard_path = _layer_shard_path(self.cache_dir, int(layer))
        if not shard_path.exists():
            raise FileNotFoundError(f"Missing DINO layer shard: {shard_path}")
        out: dict[str, torch.Tensor] = {}
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            want = list(f.keys()) if keys is None else list(keys)
            for k in want:
                t = f.get_tensor(k)
                if t.is_floating_point() and dtype is not None:
                    t = t.to(dtype=dtype)
                out[k] = t
        return out
