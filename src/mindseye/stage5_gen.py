"""Reusable Stage 5 image-only conditioning adapter, standalone EEG-to-image pipeline,
and expanded semantic + spatial generation evaluation metrics (P0 + P2 + P5).

Design guarantees (P0 audit fixes):
1. Conditioning norm (`target_clip_norm`) and feature statistics (`mu`, `sd`, `tr_mean`,
   `tr_centered_norm`) are fit EXCLUSIVELY on `adapter_train` images — zero ground-truth
   evaluation-image dependency at inference time.
2. Three strictly disjoint image partitions:
   - `adapter_train`: training images (excluding the COMPLETE reserved stimulus set from
     the manifest, including EEG QC-rejected identities)
   - `adapter_val`: disjoint checkpoint-selection split carved from non-reserved images
   - `reserved_eval`: complete reserved stimulus set (never seen by adapter training or
     checkpoint selection)
3. Full persistence (`save_image_only_adapter` / `load_image_only_adapter`) with SHA-256
   tensor integrity verification.
4. Standalone `EEGToImagePipeline` requiring ONLY `(stage5_artifact_dir, adapter_dir)` —
   no stimulus images, no evaluation gallery, no retraining.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.numpy import load_file, save_file

from mindseye.cache import atomic_path, digest, sha256_file


class ImageOnlyAdapter(nn.Module):
    """Lightweight image-only residual MLP mapping visual features -> CLIP ViT-H-14."""

    def __init__(self, in_dim: int = 1024, out_dim: int = 1024, hidden: int = 2048) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, out_dim),
        )
        self.skip = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.skip(x)


def partition_adapter_images(
    all_image_ids: Sequence[str],
    reserved_image_ids: Sequence[str],
    *,
    val_fraction: float = 0.1,
    seed: int = 20260501,
) -> tuple[list[str], list[str], list[str]]:
    """Build three strictly disjoint image partitions: `(adapter_train, adapter_val, reserved_eval)`.

    `reserved_image_ids` must be the COMPLETE reserved stimulus set from the manifest
    (before EEG quality exclusions), guaranteeing zero leakage into adapter training or
    checkpoint selection.
    """
    all_set = sorted(set(all_image_ids))
    reserved_set = set(reserved_image_ids)
    reserved = sorted(iid for iid in all_set if iid in reserved_set)
    pool = [iid for iid in all_set if iid not in reserved_set]
    if len(pool) < 20:
        raise ValueError(f"Non-reserved image pool too small ({len(pool)})")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(pool))
    n_val = max(1, int(round(len(pool) * val_fraction)))
    val_idx = set(perm[:n_val].tolist())
    adapter_val = sorted(pool[i] for i in range(len(pool)) if i in val_idx)
    adapter_train = sorted(pool[i] for i in range(len(pool)) if i not in val_idx)

    # Hard disjointness invariants
    assert not (set(adapter_train) & set(adapter_val))
    assert not (set(adapter_train) & reserved_set)
    assert not (set(adapter_val) & reserved_set)
    return adapter_train, adapter_val, reserved


def fit_image_only_adapter(
    x_train: np.ndarray,
    clip_train: np.ndarray,
    x_val: np.ndarray,
    clip_val: np.ndarray,
    *,
    target_clip_norm: float,
    device: str = "cuda",
    epochs: int = 80,
    corrupt_prob: float = 0.5,
    seed: int = 20260501,
) -> dict[str, Any]:
    """Train image-only visual->CLIP adapter strictly on `(x_train, clip_train)` with
    checkpoint selection strictly on `(x_val, clip_val)` and training-only `target_clip_norm`.
    """
    if target_clip_norm <= 0.0 or not np.isfinite(target_clip_norm):
        raise ValueError(f"Invalid training-derived target_clip_norm: {target_clip_norm}")
    torch.manual_seed(seed)
    dev = torch.device(device)
    x_tr = torch.from_numpy(x_train).float().to(dev)
    y_tr = F.normalize(torch.from_numpy(clip_train).float().to(dev), dim=-1)
    x_va = torch.from_numpy(x_val).float().to(dev)
    y_va = F.normalize(torch.from_numpy(clip_val).float().to(dev), dim=-1)

    mu = x_tr.mean(0, keepdim=True)
    sd = x_tr.std(0, keepdim=True).clamp(min=1e-6)
    tr_mean = mu.squeeze(0)
    tr_centered_norm = float((x_tr - mu).norm(dim=-1).mean().item())
    x_tr_z = (x_tr - mu) / sd
    x_va_z = (x_va - mu) / sd

    hidden = 2048
    model = ImageOnlyAdapter(x_tr.shape[1], y_tr.shape[1], hidden=hidden).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_cos = -1.0
    best_state = None
    batch_size = 256
    for _ep in range(epochs):
        model.train()
        perm = torch.randperm(len(x_tr_z), device=dev)
        for i in range(0, len(perm), batch_size):
            idx = perm[i : i + batch_size]
            xb = x_tr_z[idx]
            yb = y_tr[idx]
            if corrupt_prob > 0.0:
                mask = (torch.rand(len(xb), 1, device=dev) < corrupt_prob).float()
                shrink = 0.25 + 0.75 * torch.rand(len(xb), 1, device=dev)
                noise = torch.randn_like(xb) * (0.25 * torch.rand(len(xb), 1, device=dev))
                xb = xb * (1.0 - mask) + (xb * shrink + noise) * mask
            pred = F.normalize(model(xb), dim=-1)
            cos_loss = (1.0 - (pred * yb).sum(dim=-1)).mean()
            logits = (pred @ yb.T) / 0.07
            nce = F.cross_entropy(logits, torch.arange(len(xb), device=dev))
            loss = cos_loss + 0.1 * nce
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_pred = F.normalize(model(x_va_z), dim=-1)
            va_cos = float((va_pred * y_va).sum(dim=-1).mean().item())
            if va_cos > best_cos:
                best_cos = va_cos
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        va_pred = F.normalize(model(x_va_z), dim=-1)
        sim = (va_pred @ y_va.T).cpu().numpy()
        rows = np.arange(len(sim))
        diag = sim[rows, rows]
        better = (sim > diag[:, None]).sum(1)
        tied = (sim == diag[:, None]).sum(1)
        pairwise = float((1.0 - (better + (tied - 1) / 2.0) / max(1, len(sim) - 1)).mean())
        top1 = float((better == 0).mean())
        top5 = float((better < 5).mean())

    return {
        "model": model.cpu(),
        "in_dim": int(x_tr.shape[1]),
        "out_dim": int(y_tr.shape[1]),
        "hidden": hidden,
        "mu": mu.squeeze(0).cpu().numpy().astype(np.float32),
        "sd": sd.squeeze(0).cpu().numpy().astype(np.float32),
        "tr_mean": tr_mean.cpu().numpy().astype(np.float32),
        "tr_centered_norm": tr_centered_norm,
        "target_clip_norm": float(target_clip_norm),
        "val_cosine": best_cos,
        "val_pairwise": pairwise,
        "val_top1": top1,
        "val_top5": top5,
        "train_n": int(len(x_tr)),
        "val_n": int(len(x_va)),
        "corrupt_prob": float(corrupt_prob),
    }


def save_image_only_adapter(
    adapter_dir: Path,
    fitted: dict[str, Any],
    *,
    target_kind: str,
    generator_config: dict[str, Any],
    partition_meta: dict[str, Any],
) -> Path:
    """Persist trained image-only adapter weights, stats, norm, and generator config."""
    adapter_dir = Path(adapter_dir)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    st_path = adapter_dir / "adapter.safetensors"
    cfg_path = adapter_dir / "adapter_config.json"

    tensors: dict[str, np.ndarray] = {
        f"weight.{k}": v.detach().cpu().float().numpy()
        for k, v in fitted["model"].state_dict().items()
    }
    tensors["stat.mu"] = np.ascontiguousarray(fitted["mu"], dtype=np.float32)
    tensors["stat.sd"] = np.ascontiguousarray(fitted["sd"], dtype=np.float32)
    tensors["stat.tr_mean"] = np.ascontiguousarray(fitted["tr_mean"], dtype=np.float32)

    with atomic_path(st_path) as tmp:
        save_file(tensors, str(tmp))
    tensor_sha = sha256_file(st_path)

    cfg = {
        "schema": 1,
        "target_kind": target_kind,
        "in_dim": int(fitted["in_dim"]),
        "out_dim": int(fitted["out_dim"]),
        "hidden": int(fitted["hidden"]),
        "tr_centered_norm": float(fitted["tr_centered_norm"]),
        "target_clip_norm": float(fitted["target_clip_norm"]),
        "corrupt_prob": float(fitted["corrupt_prob"]),
        "val_metrics": {
            "val_cosine": float(fitted["val_cosine"]),
            "val_pairwise": float(fitted["val_pairwise"]),
            "val_top1": float(fitted["val_top1"]),
            "val_top5": float(fitted["val_top5"]),
            "train_n": int(fitted["train_n"]),
            "val_n": int(fitted["val_n"]),
        },
        "generator_config": generator_config,
        "partition_meta": partition_meta,
        "tensor_sha256": tensor_sha,
    }
    with atomic_path(cfg_path) as tmp:
        tmp.write_text(json.dumps(cfg, indent=2) + "\n")
    return adapter_dir


class LoadedImageOnlyAdapter:
    """Self-contained runtime wrapper around a persisted Stage 5 image-only adapter."""

    def __init__(self, adapter_dir: Path, *, device: str = "cuda") -> None:
        self.adapter_dir = Path(adapter_dir)
        self.config = json.loads((self.adapter_dir / "adapter_config.json").read_text())
        st_path = self.adapter_dir / "adapter.safetensors"
        if sha256_file(st_path) != self.config["tensor_sha256"]:
            raise RuntimeError(f"Adapter tensor SHA-256 mismatch for {st_path}")
        raw = load_file(str(st_path))
        self.device = torch.device(device)

        self.model = ImageOnlyAdapter(
            in_dim=self.config["in_dim"],
            out_dim=self.config["out_dim"],
            hidden=self.config["hidden"],
        )
        sd = {
            k.removeprefix("weight."): torch.from_numpy(v)
            for k, v in raw.items()
            if k.startswith("weight.")
        }
        self.model.load_state_dict(sd, strict=True)
        self.model.to(self.device).eval()

        self.mu = torch.from_numpy(raw["stat.mu"]).float().to(self.device)
        self.sd = torch.from_numpy(raw["stat.sd"]).float().to(self.device)
        self.tr_mean = torch.from_numpy(raw["stat.tr_mean"]).float()
        self.tr_centered_norm = float(self.config["tr_centered_norm"])
        self.target_clip_norm = float(self.config["target_clip_norm"])

    def match_centered_norm(self, x_native: torch.Tensor) -> torch.Tensor:
        """Single-sample centered-norm calibration using training-only statistics."""
        x = x_native.float().cpu()
        return self.tr_mean + F.normalize(x - self.tr_mean, dim=-1) * self.tr_centered_norm

    @torch.no_grad()
    def predict_unit_clip(self, x_native: torch.Tensor, *, match_norm: bool = False) -> torch.Tensor:
        x = self.match_centered_norm(x_native) if match_norm else x_native.float().cpu()
        z = (x.to(self.device) - self.mu) / self.sd
        return F.normalize(self.model(z), dim=-1).cpu()

    @torch.no_grad()
    def predict_ip_adapter_embed(self, x_native: torch.Tensor, *, match_norm: bool = True) -> torch.Tensor:
        unit = self.predict_unit_clip(x_native, match_norm=match_norm)
        return unit * self.target_clip_norm


class EEGToImagePipeline:
    """Standalone EEG-to-image inference pipeline (P0.3, P0.5, P0.6, P3, P5, P6).

    Requires ONLY a saved Stage 5/6 UBM artifact + a saved image-only semantic adapter
    (+ optional exported Stage 6 spatial artifact). Enforces strict artifact compatibility
    at load time and never loads stimulus images, evaluation galleries, or retraining code.
    """

    def __init__(
        self,
        stage5_artifact_dir: Path,
        adapter_dir: Path,
        *,
        spatial_artifact_dir: Path | None = None,
        device: str = "cuda",
        load_generator: bool = True,
        strict_compatibility: bool = True,
    ) -> None:
        from mindseye.stage5_ubm import load_stage5_artifact
        from mindseye.stage6_protocol import (
            migrate_legacy_artifact_metadata,
            validate_artifact_compatibility,
        )

        self.device = device
        self.ubm_model, self.scaler, raw_ubm_meta = load_stage5_artifact(
            Path(stage5_artifact_dir), device=device
        )
        self.ubm_meta = migrate_legacy_artifact_metadata(
            raw_ubm_meta, artifact_dir=Path(stage5_artifact_dir), role="ubm"
        )
        self.adapter = LoadedImageOnlyAdapter(Path(adapter_dir), device=device)
        adapter_meta = migrate_legacy_artifact_metadata(self.adapter.config, role="adapter")
        self.spatial = None
        if spatial_artifact_dir is not None:
            sp_dir = Path(spatial_artifact_dir)
            sp_cfg_path = sp_dir / "spatial_config.json"
            sp_cfg_raw = json.loads(sp_cfg_path.read_text()) if sp_cfg_path.exists() else {}
            if sp_cfg_raw.get("artifact_kind") == "stage6_revised_enhanced_spatial":
                from mindseye.stage6_revised_spatial import LoadedEnhancedSpatialArtifact

                self.spatial = LoadedEnhancedSpatialArtifact(sp_dir, device=device)
            else:
                from mindseye.stage6_spatial import LoadedSpatialArtifact

                self.spatial = LoadedSpatialArtifact(sp_dir, device=device)

        self.compatibility_report = validate_artifact_compatibility(
            self.ubm_meta,
            adapter_meta,
            self.spatial.config if self.spatial is not None else None,
            strict=strict_compatibility,
        )

        self.gen = None
        self._i2i = None
        if load_generator:
            from mindseye.stage4_gen import IPAdapterSDXLGenerator

            self.gen = IPAdapterSDXLGenerator(device=device)

    def _ensure_i2i(self):
        if self.gen is None:
            raise RuntimeError("Generator was not loaded (pass load_generator=True)")
        if self._i2i is None:
            from diffusers import AutoPipelineForImage2Image

            self.gen.load_generator()
            self._i2i = AutoPipelineForImage2Image.from_pipe(self.gen.pipe)
            self._i2i.set_progress_bar_config(disable=True)
        return self._i2i

    @torch.no_grad()
    def encode_eeg_tokens_and_clip(
        self,
        eeg_x: torch.Tensor,
        channel_positions: torch.Tensor,
        *,
        average_trials: bool = False,
        match_norm: bool = True,
        batch_size: int = 64,
        use_bf16: bool = True,
    ) -> tuple[np.ndarray, torch.Tensor, torch.Tensor | None]:
        """Single-pass UBM encode returning `(native_sem, ip_embed, spatial_latent_or_None)`."""
        dev = torch.device(self.device)
        self.ubm_model.eval()
        sem_parts = []
        lat_parts = []
        for i in range(0, len(eeg_x), batch_size):
            xb = eeg_x[i : i + batch_size].to(dev, dtype=torch.float32)
            pb = channel_positions[i : i + batch_size].to(dev, dtype=torch.float32)
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16 and dev.type == "cuda"):
                tok = self.ubm_model.backbone(x=xb, channel_positions=pb)
                sem_std = self.ubm_model.readout(tok)
            sem_parts.append(sem_std.float().cpu())
            if self.spatial is not None:
                if hasattr(self.spatial, "predict_enhanced_and_latent"):
                    z_glob_nat = self.scaler.inverse_transform(sem_std.float().cpu()).to(dev)
                    _z_enh, lat = self.spatial.predict_enhanced_and_latent(tok.float(), z_glob_nat)
                else:
                    grid4 = self.spatial.predict_4x4_native(tok.float())
                    lat = self.spatial.predict_sdxl_latent(grid4)
                lat_parts.append(lat.float().cpu())

        sem_scaled = torch.cat(sem_parts, dim=0)
        native = self.scaler.inverse_transform(sem_scaled).numpy().astype(np.float32)
        spatial_lat = torch.cat(lat_parts, dim=0) if lat_parts else None
        if average_trials:
            native = native.mean(axis=0, keepdims=True)
            if spatial_lat is not None:
                spatial_lat = spatial_lat.mean(dim=0, keepdim=True)
        ip_embed = self.adapter.predict_ip_adapter_embed(
            torch.from_numpy(native), match_norm=match_norm
        )
        return native, ip_embed, spatial_lat

    @torch.no_grad()
    def encode_eeg_to_clip(
        self,
        eeg_x: torch.Tensor,
        channel_positions: torch.Tensor,
        *,
        average_trials: bool = False,
        match_norm: bool = True,
        batch_size: int = 64,
        use_bf16: bool = True,
    ) -> tuple[np.ndarray, torch.Tensor]:
        """Map preprocessed EEG `(N, C, T)` + positions `(N, C, 3)` -> `(native_feat, ip_embed)`."""
        native, ip_embed, _ = self.encode_eeg_tokens_and_clip(
            eeg_x,
            channel_positions,
            average_trials=average_trials,
            match_norm=match_norm,
            batch_size=batch_size,
            use_bf16=use_bf16,
        )
        return native, ip_embed

    @torch.no_grad()
    def decode_sdxl_latent_to_pil(self, latent_4x64x64: torch.Tensor) -> Image.Image:
        """Decode a single `(1, 4, 64, 64)` or `(4, 64, 64)` SDXL VAE latent into a PIL RGB image (fp32-safe)."""
        assert self.gen is not None
        self.gen.load_generator()
        vae = self.gen.pipe.vae
        orig_dtype = vae.dtype
        try:
            if orig_dtype != torch.float32:
                vae.to(torch.float32)
            lat = latent_4x64x64.to(device=self.gen.device, dtype=torch.float32)
            if lat.ndim == 3:
                lat = lat.unsqueeze(0)
            img_t = vae.decode(lat / vae.config.scaling_factor, return_dict=False)[0]
            img_np = ((img_t[0].float().clamp(-1.0, 1.0) + 1.0) * 127.5).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
        finally:
            if orig_dtype != torch.float32:
                vae.to(orig_dtype)
        return Image.fromarray(img_np)

    @torch.no_grad()
    def generate_from_eeg(
        self,
        eeg_x: torch.Tensor,
        channel_positions: torch.Tensor,
        *,
        seed: int = 20260501,
        average_trials: bool = False,
        steps: int | None = None,
        ip_scale: float | None = None,
        image_size: int | None = None,
        match_norm: bool = True,
        spatial_strength: float | None = None,
    ) -> list[Image.Image]:
        if self.gen is None:
            raise RuntimeError("Generator was not loaded (pass load_generator=True)")
        gcfg = self.adapter.config.get("generator_config", {})
        n_steps = int(steps if steps is not None else gcfg.get("steps", 4))
        scale = float(ip_scale if ip_scale is not None else gcfg.get("ip_scale", 1.0))
        size = int(image_size if image_size is not None else gcfg.get("size", 512))

        _native, ip_embeds, spatial_lats = self.encode_eeg_tokens_and_clip(
            eeg_x, channel_positions, average_trials=average_trials, match_norm=match_norm
        )
        images = []
        if spatial_lats is not None:
            i2i = self._ensure_i2i()
            sp_cfg = self.spatial.config.get("generator_spatial_config", {})
            s_val = float(spatial_strength if spatial_strength is not None else sp_cfg.get("strength", 0.75))
            s_steps = int(steps if steps is not None else sp_cfg.get("steps", n_steps))
            for idx in range(len(ip_embeds)):
                init_pil = self.decode_sdxl_latent_to_pil(spatial_lats[idx])
                g = torch.Generator(device=self.gen.device).manual_seed(seed + idx)
                pe = ip_embeds[idx].to(device=self.gen.device, dtype=self.gen.dtype).reshape(1, 1, 1024)
                i2i.set_ip_adapter_scale(scale)
                im = i2i(
                    prompt="",
                    image=init_pil,
                    ip_adapter_image_embeds=[pe],
                    strength=s_val,
                    num_inference_steps=s_steps,
                    guidance_scale=0.0,
                    generator=g,
                ).images[0]
                images.append(im)
        else:
            for idx in range(len(ip_embeds)):
                im = self.gen.generate(
                    ip_embeds[idx],
                    seed=seed + idx,
                    num_inference_steps=n_steps,
                    ip_adapter_scale=scale,
                    height=size,
                    width=size,
                )
                images.append(im)
        return images


# ---------------------------------------------------------------------------
# P2 Expanded Evaluation Metrics (Spatial Appearance, Independent Vision, Bootstrap CIs)
# ---------------------------------------------------------------------------

def _to_rgb_float(img: Image.Image, size: int = 128) -> np.ndarray:
    arr = np.asarray(img.convert("RGB").resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    return arr


def _sobel_magnitude(gray: np.ndarray) -> np.ndarray:
    """Pure-NumPy Sobel edge magnitude `(H-2, W-2)`."""
    gx = (
        -gray[:-2, :-2] + gray[:-2, 2:]
        - 2.0 * gray[1:-1, :-2] + 2.0 * gray[1:-1, 2:]
        - gray[2:, :-2] + gray[2:, 2:]
    )
    gy = (
        -gray[:-2, :-2] - 2.0 * gray[:-2, 1:-1] - gray[:-2, 2:]
        + gray[2:, :-2] + 2.0 * gray[2:, 1:-1] + gray[2:, 2:]
    )
    return np.hypot(gx, gy)


def _coarse_grid(arr: np.ndarray, grid: int = 4) -> np.ndarray:
    """Downsample `(H, W, C)` to `(grid, grid, C)` flattened vector."""
    h, w, c = arr.shape
    bh, bw = h // grid, w // grid
    cropped = arr[: bh * grid, : bw * grid]
    return cropped.reshape(grid, bh, grid, bw, c).mean(axis=(1, 3)).reshape(-1)


def _pairwise_corr_metrics(pred_vecs: np.ndarray, true_vecs: np.ndarray) -> dict[str, Any]:
    """Pearson-r matrix -> matched mean, mismatched mean, diff, pairwise ID, per-image scores."""
    p = pred_vecs - pred_vecs.mean(axis=1, keepdims=True)
    t = true_vecs - true_vecs.mean(axis=1, keepdims=True)
    p = p / np.clip(np.linalg.norm(p, axis=1, keepdims=True), 1e-8, None)
    t = t / np.clip(np.linalg.norm(t, axis=1, keepdims=True), 1e-8, None)
    sim = p @ t.T
    n = len(sim)
    diag = np.diag(sim)
    mask = ~np.eye(n, dtype=bool)
    mismatched = sim[mask].mean() if n > 1 else 0.0
    per_img_pair = []
    for i in range(n):
        if n <= 1:
            per_img_pair.append(1.0)
            continue
        others = np.delete(sim[i], i)
        wins = float((diag[i] > others).sum() + 0.5 * (diag[i] == others).sum())
        per_img_pair.append(wins / (n - 1))
    return {
        "n": n,
        "mean_corr": float(diag.mean()),
        "mean_mismatched_corr": float(mismatched),
        "matched_minus_mismatched": float(diag.mean() - mismatched),
        "pairwise_identification": float(np.mean(per_img_pair)),
        "per_image_corr": [float(v) for v in diag],
        "per_image_pairwise": per_img_pair,
    }


def spatial_appearance_metrics(gen_images: Sequence[Image.Image], orig_images: Sequence[Image.Image]) -> dict[str, Any]:
    """Compute pixel-level luminance, RGB, Sobel edge, and 4x4 coarse spatial layout fidelity."""
    gen_rgb = np.stack([_to_rgb_float(im, 128) for im in gen_images], axis=0)
    orig_rgb = np.stack([_to_rgb_float(im, 128) for im in orig_images], axis=0)

    # Luminance (Rec. 709)
    w = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    gen_lum = (gen_rgb * w).sum(axis=-1)
    orig_lum = (orig_rgb * w).sum(axis=-1)

    gen_edge = np.stack([_sobel_magnitude(g).reshape(-1) for g in gen_lum], axis=0)
    orig_edge = np.stack([_sobel_magnitude(o).reshape(-1) for o in orig_lum], axis=0)

    gen_grid4 = np.stack([_coarse_grid(g, 4) for g in gen_rgb], axis=0)
    orig_grid4 = np.stack([_coarse_grid(o, 4) for o in orig_rgb], axis=0)

    return {
        "luminance": _pairwise_corr_metrics(gen_lum.reshape(len(gen_lum), -1), orig_lum.reshape(len(orig_lum), -1)),
        "rgb": _pairwise_corr_metrics(gen_rgb.reshape(len(gen_rgb), -1), orig_rgb.reshape(len(orig_rgb), -1)),
        "sobel_edge": _pairwise_corr_metrics(gen_edge, orig_edge),
        "coarse_4x4_layout": _pairwise_corr_metrics(gen_grid4, orig_grid4),
    }


def paired_bootstrap_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 20260501,
) -> dict[str, float]:
    """Paired bootstrap 95% CI of `mean(scores_a - scores_b)` resampling image identities."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError(f"Expected equal 1-D non-empty score arrays, got {a.shape} vs {b.shape}")
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "delta": float(diff.mean()),
        "ci_low": lo,
        "ci_high": hi,
        "n_units": int(len(diff)),
    }


@torch.no_grad()
def encode_independent_convnext(images: Sequence[Image.Image], *, device: str = "cuda", batch_size: int = 32) -> torch.Tensor:
    """Independent vision evaluator (ImageNet ConvNeXt-Base, never used in EEG decoding or IP-Adapter)."""
    from torchvision.models import ConvNeXt_Base_Weights, convnext_base

    weights = ConvNeXt_Base_Weights.IMAGENET1K_V1
    preprocess = weights.transforms()
    dev = torch.device(device)
    model = convnext_base(weights=weights).to(dev).eval()
    feats = []
    for i in range(0, len(images), batch_size):
        batch = torch.stack([preprocess(im.convert("RGB")) for im in images[i : i + batch_size]]).to(dev)
        f = model.avgpool(model.features(batch)).flatten(1).float().cpu()
        feats.append(f)
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return torch.cat(feats, dim=0)
