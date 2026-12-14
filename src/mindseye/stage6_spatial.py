"""Stage 6 P0.4 / P2 / P3: Spatial information testing, incremental baselines, and latent spatial conditioning.

Provides:
1. `SpatialAttentiveHead`: multi-query cross-attention pooling over UBM tokens (1 query per grid cell).
2. `SemanticToSpatialMLP`: P2 semantic-only spatial expansion baseline predicting 2x2 / 4x4 patch grids
   solely from the globally decoded 1024-dim semantic embedding.
3. `SpatialResidualFusionHead`: combines semantic-only template + UBM-token spatial residual.
4. `SpatialLatentAdapter`: image-only adapter mapping 4x4 DINOv2-L16 patches -> SDXL VAE latent `(4, 64, 64)`,
   trained strictly on ordinary training images with EEG-error-matched spatial feature corruption so
   conditioning injects spatial layout directly in SDXL latent space (no blurred RGB pixel carryover!).
5. `evaluate_spatial_grid_full`: rigorous P2 evaluation measuring:
   - correct vs wrong spatial position cosine
   - within-image spatial residuals after removing each image's global patch mean (`p - mean_q(p)`)
   - within-image localization pairwise & Top-1
   - shuffled-EEG and training-mean controls
   - paired bootstrap 95% CIs by image identity comparing UBM spatial vs semantic-only baseline!
6. `extract_low_level_appearance_targets`: direct low-level image properties (2x2 & 4x4 luminance, RGB,
   center-vs-surround contrast, left-vs-right brightness balance, edge density) for direct EEG testing.
7. Export/Load (`save_spatial_artifact` / `LoadedSpatialArtifact`) with SHA-256 verification and
   full Stage 6 artifact compatibility enforcement.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.numpy import load_file as load_safetensors_np, save_file as save_safetensors_np

from mindseye.cache import atomic_path, sha256_file
from mindseye.stage4_eval import sattolo_derangement
from mindseye.stage5_gen import paired_bootstrap_ci
from mindseye.stage6_protocol import build_compatibility_manifest


class SpatialAttentiveHead(nn.Module):
    """Multi-query cross-attention pooling from UBM `(B, L, 768)` -> `(B, G*G, D)`."""

    def __init__(
        self,
        grid_size: int = 4,
        emb_dim: int = 768,
        out_dim: int = 1024,
        num_heads: int = 8,
    ) -> None:
        super().__init__()
        self.grid_size = int(grid_size)
        self.n_cells = self.grid_size * self.grid_size
        self.emb_dim = int(emb_dim)
        self.out_dim = int(out_dim)
        self.num_heads = int(num_heads)
        self.queries = nn.Parameter(torch.randn(1, self.n_cells, emb_dim) * (emb_dim ** -0.5))
        self.attn = nn.MultiheadAttention(emb_dim, num_heads=num_heads, batch_first=True)
        self.norm = nn.LayerNorm(emb_dim)
        self.proj = nn.Linear(emb_dim, out_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim > 3:
            tokens = tokens.reshape(tokens.shape[0], -1, tokens.shape[-1])
        q = self.queries.expand(tokens.shape[0], -1, -1)
        pad = ~(tokens.abs().amax(dim=-1) > 0)
        pad = pad & ~pad.all(dim=1, keepdim=True)
        out, _ = self.attn(q, tokens, tokens, key_padding_mask=pad, need_weights=False)
        return self.proj(self.norm(out))


class SemanticToSpatialMLP(nn.Module):
    """P2 Baseline: predicts `(B, G*G, D)` spatial grid SOLELY from global `(B, D)` semantic embedding."""

    def __init__(
        self,
        grid_size: int = 4,
        in_dim: int = 1024,
        out_dim: int = 1024,
        hidden: int = 1024,
    ) -> None:
        super().__init__()
        self.grid_size = int(grid_size)
        self.n_cells = self.grid_size * self.grid_size
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.hidden = int(hidden)
        self.pos_emb = nn.Parameter(torch.randn(1, self.n_cells, hidden) * 0.02)
        self.in_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, sem: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(sem).unsqueeze(1) + self.pos_emb
        return self.head(h)


class SpatialLatentAdapter(nn.Module):
    """Image-only adapter mapping `(B, 16, 1024)` 4x4 DINOv2-L16 grid -> SDXL VAE latent `(B, 4, 64, 64)`.

    Trained strictly on ordinary `adapter_train` images with spatial feature corruption
    representative of EEG prediction errors (shrinkage + additive noise + cross-cell mixing).
    Injects spatial layout directly in SDXL's native `(4, 64, 64)` VAE latent space rather than
    passing blurred RGB pixels through an img2img VAE round-trip.
    """

    def __init__(self, in_dim: int = 1024, grid_size: int = 4, latent_channels: int = 4) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.grid_size = int(grid_size)
        self.latent_channels = int(latent_channels)
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 256),
            nn.GELU(),
        )
        # Upsample 4x4 -> 8x8 -> 16x16 -> 32x32 -> 64x64 with residual conv blocks
        self.up = nn.Sequential(
            nn.ConvTranspose2d(256, 192, kernel_size=4, stride=2, padding=1),  # 8x8
            nn.GroupNorm(16, 192),
            nn.SiLU(),
            nn.Conv2d(192, 192, kernel_size=3, padding=1),
            nn.GroupNorm(16, 192),
            nn.SiLU(),
            nn.ConvTranspose2d(192, 128, kernel_size=4, stride=2, padding=1),  # 16x16
            nn.GroupNorm(16, 128),
            nn.SiLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),   # 32x32
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),    # 64x64
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, latent_channels, kernel_size=3, padding=1),
        )

    def forward(self, grid_tokens: torch.Tensor) -> torch.Tensor:
        b = grid_tokens.shape[0]
        h = self.proj(grid_tokens)  # (B, G*G, 256)
        h = h.transpose(1, 2).reshape(b, 256, self.grid_size, self.grid_size)
        return self.up(h)  # (B, 4, 64, 64)


class SpatialAppearanceHead(nn.Module):
    """Lightweight head predicting direct low-level image appearance vector from UBM tokens or semantic emb."""

    def __init__(self, in_dim: int, out_dim: int, *, use_attention: bool = True, num_heads: int = 8) -> None:
        super().__init__()
        self.use_attention = bool(use_attention)
        if self.use_attention:
            self.query = nn.Parameter(torch.randn(1, 1, in_dim) * (in_dim ** -0.5))
            self.attn = nn.MultiheadAttention(in_dim, num_heads=num_heads, batch_first=True)
            self.norm = nn.LayerNorm(in_dim)
            self.mlp = nn.Sequential(
                nn.Linear(in_dim, 256),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(256, out_dim),
            )
        else:
            self.mlp = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, 256),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(256, out_dim),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_attention:
            if x.ndim > 3:
                x = x.reshape(x.shape[0], -1, x.shape[-1])
            q = self.query.expand(x.shape[0], -1, -1)
            pad = ~(x.abs().amax(dim=-1) > 0)
            pad = pad & ~pad.all(dim=1, keepdim=True)
            out, _ = self.attn(q, x, x, key_padding_mask=pad, need_weights=False)
            return self.mlp(self.norm(out.squeeze(1)))
        return self.mlp(x)


def extract_low_level_appearance(img: Image.Image) -> np.ndarray:
    """Extract a 74-dim direct low-level spatial appearance descriptor from an RGB image.

    Layout:
    - [0:4]   2x2 luminance grid
    - [4:20]  4x4 luminance grid
    - [20:68] 4x4 RGB color grid (flattened)
    - [68:72] 2x2 Sobel edge density grid
    - [72]    center-vs-surround luminance contrast
    - [73]    left-vs-right luminance balance
    """
    arr = np.asarray(img.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    lum_2x2 = lum.reshape(2, 32, 2, 32).mean(axis=(1, 3)).reshape(-1)
    lum_4x4 = lum.reshape(4, 16, 4, 16).mean(axis=(1, 3)).reshape(-1)
    rgb_4x4 = arr.reshape(4, 16, 4, 16, 3).mean(axis=(1, 3)).reshape(-1)
    gx = -lum[:-2, :-2] + lum[:-2, 2:] - 2.0 * lum[1:-1, :-2] + 2.0 * lum[1:-1, 2:] - lum[2:, :-2] + lum[2:, 2:]
    gy = -lum[:-2, :-2] - 2.0 * lum[:-2, 1:-1] - lum[:-2, 2:] + lum[2:, :-2] + 2.0 * lum[2:, 1:-1] + lum[2:, 2:]
    edge = np.hypot(gx, gy)
    edge_pad = np.pad(edge, 1, mode="edge")
    edge_2x2 = edge_pad.reshape(2, 32, 2, 32).mean(axis=(1, 3)).reshape(-1)
    center = float(lum[16:48, 16:48].mean())
    surround = float((lum.sum() - lum[16:48, 16:48].sum()) / (64 * 64 - 32 * 32))
    center_surround = np.array([center - surround], dtype=np.float32)
    left_right = np.array([float(lum[:, :32].mean() - lum[:, 32:].mean())], dtype=np.float32)
    return np.concatenate([lum_2x2, lum_4x4, rgb_4x4, edge_2x2, center_surround, left_right], axis=0).astype(np.float32)


def _norm_last(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def evaluate_spatial_grid_full(
    pred_std: np.ndarray,
    true_std: np.ndarray,
    *,
    seed: int = 20260601,
) -> dict[str, Any]:
    """Rigorous P2 spatial evaluation including within-image residual metrics (global patch mean removed).

    `pred_std`, `true_std`: shape `(N, P, D)` in standardized coordinates (so training-mean = 0).
    Returns scalar summaries AND per-image score arrays (`per_image_*`) for paired bootstrap CIs.
    """
    n, p, _d = pred_std.shape
    pred_u = _norm_last(pred_std.astype(np.float32))
    true_u = _norm_last(true_std.astype(np.float32))

    # 1. Standard position-matched vs wrong-position within each image
    sim_within = np.einsum("npd,nqd->npq", pred_u, true_u)  # (N, P, P)
    diag = np.diagonal(sim_within, axis1=1, axis2=2)  # (N, P)
    eye = np.eye(p, dtype=bool)[None, :, :]
    off_diag = sim_within[~np.broadcast_to(eye, sim_within.shape)].reshape(n, p, p - 1)
    per_img_pos_cos = diag.mean(axis=1)
    per_img_wrong_cos = off_diag.mean(axis=(1, 2))
    per_img_pos_delta = per_img_pos_cos - per_img_wrong_cos
    per_img_loc_pair = (diag[:, :, None] > off_diag).mean(axis=(1, 2))
    per_img_loc_top1 = (sim_within.argmax(axis=-1) == np.arange(p)[None, :]).mean(axis=1)

    # 2. Pure within-image spatial RESIDUALS after removing each image's global patch mean!
    #    Removes any global semantic offset shared across all cells of an image.
    pred_res = pred_std.astype(np.float32) - pred_std.astype(np.float32).mean(axis=1, keepdims=True)
    true_res = true_std.astype(np.float32) - true_std.astype(np.float32).mean(axis=1, keepdims=True)
    pred_res_u = _norm_last(pred_res)
    true_res_u = _norm_last(true_res)
    res_sim = np.einsum("npd,nqd->npq", pred_res_u, true_res_u)  # (N, P, P)
    res_diag = np.diagonal(res_sim, axis1=1, axis2=2)  # (N, P)
    res_off = res_sim[~np.broadcast_to(eye, res_sim.shape)].reshape(n, p, p - 1)
    per_img_res_cos = res_diag.mean(axis=1)
    per_img_res_wrong_cos = res_off.mean(axis=(1, 2))
    per_img_res_loc_pair = (res_diag[:, :, None] > res_off).mean(axis=(1, 2))
    per_img_res_loc_top1 = (res_sim.argmax(axis=-1) == np.arange(p)[None, :]).mean(axis=1)

    # 3. Shuffled-EEG control (deranged image alignment)
    der = sattolo_derangement(n, np.random.default_rng(seed))
    shuf_cos = float((pred_u * true_u[der]).sum(axis=-1).mean())
    shuf_res_cos = float((pred_res_u * true_res_u[der]).sum(axis=-1).mean())

    # 4. Cross-image pairwise identification using flattened spatial vectors
    pf = _norm_last(pred_std.astype(np.float32).reshape(n, -1))
    tf = _norm_last(true_std.astype(np.float32).reshape(n, -1))
    cs = pf @ tf.T
    cd = np.diag(cs)[:, None]
    cross_img_pair = float(((cd > cs).sum() + 0.5 * ((cd == cs).sum() - n)) / max(1, n * (n - 1)))

    return {
        "n_samples": int(n),
        "n_cells": int(p),
        "true_position_cosine": float(per_img_pos_cos.mean()),
        "wrong_position_cosine": float(per_img_wrong_cos.mean()),
        "position_specificity_delta": float(per_img_pos_delta.mean()),
        "within_image_loc_pairwise": float(per_img_loc_pair.mean()),
        "within_image_loc_top1": float(per_img_loc_top1.mean()),
        "within_image_loc_chance_top1": float(1.0 / p),
        "residual_true_pos_cosine": float(per_img_res_cos.mean()),
        "residual_wrong_pos_cosine": float(per_img_res_wrong_cos.mean()),
        "residual_loc_pairwise": float(per_img_res_loc_pair.mean()),
        "residual_loc_top1": float(per_img_res_loc_top1.mean()),
        "shuffled_eeg_cosine": shuf_cos,
        "shuffled_residual_cosine": shuf_res_cos,
        "train_mean_cosine": 0.0,
        "cross_image_pairwise": cross_img_pair,
        "_per_image": {
            "pos_cos": per_img_pos_cos,
            "pos_delta": per_img_pos_delta,
            "loc_pair": per_img_loc_pair,
            "loc_top1": per_img_loc_top1,
            "res_cos": per_img_res_cos,
            "res_loc_pair": per_img_res_loc_pair,
            "res_loc_top1": per_img_res_loc_top1,
        },
    }


def compare_spatial_models_paired(
    ubm_eval: Mapping[str, Any],
    sem_eval: Mapping[str, Any],
    *,
    seed: int = 20260602,
) -> dict[str, dict[str, float]]:
    """Compute paired bootstrap 95% CIs for `(UBM_spatial - Semantic_only_spatial)` by image identity."""
    out: dict[str, dict[str, float]] = {}
    for k in ("pos_cos", "pos_delta", "loc_pair", "loc_top1", "res_cos", "res_loc_pair", "res_loc_top1"):
        out[k] = paired_bootstrap_ci(
            ubm_eval["_per_image"][k],
            sem_eval["_per_image"][k],
            seed=seed,
        )
    return out


def save_spatial_artifact(
    output_dir: Path,
    *,
    head_2x2: SpatialAttentiveHead | None,
    stats_2x2: dict[str, np.ndarray] | None,
    head_4x4: SpatialAttentiveHead,
    stats_4x4: dict[str, np.ndarray],
    latent_adapter: SpatialLatentAdapter,
    latent_stats: dict[str, np.ndarray],
    generator_spatial_config: dict[str, Any],
    compatibility: dict[str, Any] | None = None,
    extra_metrics: dict[str, Any] | None = None,
) -> Path:
    """Export all P0.4 spatial head weights, target normalizers, latent adapter & generator config."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, np.ndarray] = {}

    if head_2x2 is not None and stats_2x2 is not None:
        for k, v in head_2x2.state_dict().items():
            tensors[f"head_2x2.{k}"] = v.detach().cpu().float().numpy()
        tensors["stat_2x2.mean"] = np.asarray(stats_2x2["mean"], dtype=np.float32)
        tensors["stat_2x2.scale"] = np.asarray(stats_2x2["scale"], dtype=np.float32)

    for k, v in head_4x4.state_dict().items():
        tensors[f"head_4x4.{k}"] = v.detach().cpu().float().numpy()
    tensors["stat_4x4.mean"] = np.asarray(stats_4x4["mean"], dtype=np.float32)
    tensors["stat_4x4.scale"] = np.asarray(stats_4x4["scale"], dtype=np.float32)

    for k, v in latent_adapter.state_dict().items():
        tensors[f"latent_adapter.{k}"] = v.detach().cpu().float().numpy()
    tensors["latent_stat.in_mean"] = np.asarray(latent_stats["in_mean"], dtype=np.float32)
    tensors["latent_stat.in_std"] = np.asarray(latent_stats["in_std"], dtype=np.float32)
    tensors["latent_stat.out_mean"] = np.asarray(latent_stats["out_mean"], dtype=np.float32)
    tensors["latent_stat.out_std"] = np.asarray(latent_stats["out_std"], dtype=np.float32)

    st_path = out / "spatial_bundle.safetensors"
    with atomic_path(st_path) as tmp:
        save_safetensors_np(tensors, str(tmp))

    cfg = {
        "schema": 1,
        "has_2x2": head_2x2 is not None,
        "head_4x4_config": {
            "grid_size": head_4x4.grid_size,
            "emb_dim": head_4x4.emb_dim,
            "out_dim": head_4x4.out_dim,
            "num_heads": head_4x4.num_heads,
        },
        "latent_adapter_config": {
            "in_dim": latent_adapter.in_dim,
            "grid_size": latent_adapter.grid_size,
            "latent_channels": latent_adapter.latent_channels,
        },
        "generator_spatial_config": dict(generator_spatial_config),
        "compatibility": compatibility or build_compatibility_manifest(),
        "extra_metrics": extra_metrics or {},
        "tensor_sha256": sha256_file(st_path),
    }
    cfg_path = out / "spatial_config.json"
    with atomic_path(cfg_path) as tmp:
        tmp.write_text(json.dumps(cfg, indent=2) + "\n")
    return out


class LoadedSpatialArtifact:
    """Standalone SHA-256-verified spatial inference + latent conditioning artifact (P0.4 & P0.5)."""

    def __init__(self, artifact_dir: Path, *, device: str = "cuda") -> None:
        self.artifact_dir = Path(artifact_dir)
        self.config = json.loads((self.artifact_dir / "spatial_config.json").read_text())
        st_path = self.artifact_dir / "spatial_bundle.safetensors"
        if sha256_file(st_path) != self.config["tensor_sha256"]:
            raise RuntimeError(f"Spatial artifact SHA-256 mismatch for {st_path}")
        raw = load_safetensors_np(str(st_path))
        self.device = torch.device(device)

        h4_cfg = self.config["head_4x4_config"]
        self.head_4x4 = SpatialAttentiveHead(**h4_cfg)
        self.head_4x4.load_state_dict(
            {k.removeprefix("head_4x4."): torch.from_numpy(v) for k, v in raw.items() if k.startswith("head_4x4.")},
            strict=True,
        )
        self.head_4x4.to(self.device).eval()
        self.mean_4x4 = torch.from_numpy(raw["stat_4x4.mean"]).float().to(self.device)
        self.scale_4x4 = torch.from_numpy(raw["stat_4x4.scale"]).float().to(self.device)

        self.head_2x2: SpatialAttentiveHead | None = None
        if self.config.get("has_2x2"):
            self.head_2x2 = SpatialAttentiveHead(
                grid_size=2,
                emb_dim=h4_cfg["emb_dim"],
                out_dim=h4_cfg["out_dim"],
                num_heads=h4_cfg["num_heads"],
            )
            self.head_2x2.load_state_dict(
                {k.removeprefix("head_2x2."): torch.from_numpy(v) for k, v in raw.items() if k.startswith("head_2x2.")},
                strict=True,
            )
            self.head_2x2.to(self.device).eval()
            self.mean_2x2 = torch.from_numpy(raw["stat_2x2.mean"]).float().to(self.device)
            self.scale_2x2 = torch.from_numpy(raw["stat_2x2.scale"]).float().to(self.device)

        la_cfg = self.config["latent_adapter_config"]
        self.latent_adapter = SpatialLatentAdapter(**la_cfg)
        self.latent_adapter.load_state_dict(
            {
                k.removeprefix("latent_adapter."): torch.from_numpy(v)
                for k, v in raw.items()
                if k.startswith("latent_adapter.")
            },
            strict=True,
        )
        self.latent_adapter.to(self.device).eval()
        self.lat_in_mean = torch.from_numpy(raw["latent_stat.in_mean"]).float().to(self.device)
        self.lat_in_std = torch.from_numpy(raw["latent_stat.in_std"]).float().to(self.device)
        self.lat_out_mean = torch.from_numpy(raw["latent_stat.out_mean"]).float().to(self.device)
        self.lat_out_std = torch.from_numpy(raw["latent_stat.out_std"]).float().to(self.device)

    @torch.no_grad()
    def predict_4x4_native(self, ubm_tokens: torch.Tensor) -> torch.Tensor:
        """Predict native-scale `(B, 16, 1024)` 4x4 DINOv2-L16 patch features from UBM tokens."""
        pred_std = self.head_4x4(ubm_tokens.to(self.device, dtype=torch.float32))
        return pred_std * self.scale_4x4 + self.mean_4x4

    @torch.no_grad()
    def predict_sdxl_latent(self, grid_4x4_native: torch.Tensor) -> torch.Tensor:
        """Map `(B, 16, 1024)` native 4x4 DINOv2-L16 features -> `(B, 4, 64, 64)` SDXL VAE latent."""
        z = (grid_4x4_native.to(self.device, dtype=torch.float32) - self.lat_in_mean) / self.lat_in_std
        pred_norm = self.latent_adapter(z)
        return pred_norm * self.lat_out_std + self.lat_out_mean
