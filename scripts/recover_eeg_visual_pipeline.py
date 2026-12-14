#!/usr/bin/env python3
"""Focused Recovery of EEG-Conditioned Visual Recognizability & Latent Diffusion Spatial Adapter.

Grounded directly in `reconstruction_audit.json`:
- Verified clean: ATM CLIP ViT-H-14 bank (cos=0.980, top1=100%), True Native CLIP (CLIP 100%, CNX 96.2%),
  True DINOv2 -> Adapter (CLIP 100%, CNX 94.7%), Direct Latent Img2Img (CLIP 100%, CNX 97.0%, AppResR 0.695).
- Identified bottlenecks:
  1. Semantic: UBM(DINOv2, ClipLoss-only) has 2.2x norm blowup and cos=0.189 in centered DINOv2 space;
     passing it through an image-only MLP trained with fake isotropic noise yields CLIP cos=0.408 (gen cos=0.318)
     and off-manifold superpositions -> wrong objects.
  2. Spatial: Deterministic Smooth-L1 SpatialLatentAdapter trained under heavy isotropic noise collapses
     EEG spatial latents to std_ratio=0.324 (R²=-0.096) -> desaturated/degraded images.

Targeted recovery (keeping SDXL-Turbo and all image foundation models strictly FIXED):
  1. Direct EEG -> CLIP ViT-H-14 Semantic Head (`TokenPlusSemCLIPHead`) trained strictly on `train_rows`
     with joint `ClipLoss + Cosine + MSE` directly against verified ViT-H-14 targets (`atm-train.pt`).
  2. 2-fold image-disjoint Out-Of-Fold (OOF) EEG->CLIP predictions on `train_rows` to capture REAL
     EEG prediction error structure (NO isotropic Gaussian corruption assumption!).
  3. Compact 1D Denoising Diffusion Prior (DDPM/DDIM) trained on genuine `(c_oof, true_clip)` pairs to
     project noisy EEG CLIP predictions back onto the sharp, on-manifold CLIP ViT-H-14 hypersphere.
  4. Lightweight Latent Diffusion Spatial Adapter (`SpatialLatentDiffusionDenoiser`) trained with a
     diffusion denoising objective on `(4x4 spatial, noisy 4x64x64 VAE latent, t)` instead of
     deterministic Smooth-L1 regression, evaluated with direct latent-space SDXL-Turbo denoising.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mindseye.cache import atomic_path
from mindseye.datasets.recordings import RecordingManifest
from mindseye.generation.rae_backend import read_stimulus
from mindseye.stage4_gen import (
    IPAdapterSDXLGenerator,
    correspondence_metrics,
    render_comparison_grid,
)
from mindseye.stage5_eval import average_predictions_by_stimulus, retrieval_metrics_against_gallery
from mindseye.stage5_gen import (
    LoadedImageOnlyAdapter,
    encode_independent_convnext,
    partition_adapter_images,
)
from mindseye.stage5_targets import extract_meta_dinov2_targets
from mindseye.stage5_ubm import AttentivePool, ClipLoss, UniqueStimulusBatchSampler
from mindseye.stage6_protocol import (
    build_compatibility_manifest,
    build_incumbent_token_cache_binding,
    compute_backbone_checkpoint_identity,
    verify_incumbent_token_cache_binding,
    verify_tensor_cache_sha256,
)
from mindseye.stage6_revised_spatial import (
    evaluate_appearance_by_family,
    extract_appearance_4x4,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Focused EEG->CLIP + Diffusion Prior + Latent Diffusion Spatial Recovery")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--neuro-cache-json", type=Path, required=True)
    p.add_argument("--semantic-artifact-dir", type=Path, required=True)
    p.add_argument("--semantic-adapter-dir", type=Path, required=True)
    p.add_argument("--spatial-artifact-dir", type=Path, required=True)
    p.add_argument("--visual-cache", type=Path, required=True)
    p.add_argument("--annotations-json", type=Path, required=True)
    p.add_argument("--vae-cache-dir", type=Path, required=True)
    p.add_argument("--atm-train-pt", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--n-cohort", type=int, default=12)
    p.add_argument("--head-epochs", type=int, default=22)
    p.add_argument("--prior-epochs", type=int, default=40)
    p.add_argument("--spatial-diff-epochs", type=int, default=25)
    p.add_argument("--img2img-strength", type=float, default=0.72)
    p.add_argument("--seed", type=int, default=20260501)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument(
        "--eval-manifold-only",
        action="store_true",
        help="Load saved recovered_clip_and_prior.safetensors and evaluate zero-leakage train-calibrated manifold decompression.",
    )
    return p.parse_args()


def _zscore_decompress_clip(
    pred_u: np.ndarray,
    cond_mean: np.ndarray,
    cond_std: np.ndarray,
    clip_mean: np.ndarray,
    clip_std: np.ndarray,
) -> np.ndarray:
    """Restore real CLIP hypersphere dispersion using strictly train-only OOF & target moments."""
    z = (pred_u - cond_mean) / np.maximum(cond_std, 1e-6)
    out = z * clip_std + clip_mean
    return (out / np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-6)).astype(np.float32)


def _train_bank_manifold_project(
    pred_u: np.ndarray,
    train_bank_u: np.ndarray,
    *,
    topk: int = 16,
    temp: float = 0.025,
) -> np.ndarray:
    """Project unit CLIP predictions onto the strictly image-disjoint train_rows CLIP image manifold."""
    sims = pred_u @ train_bank_u.T  # (N, M_train)
    idx = np.argpartition(-sims, kth=min(topk, sims.shape[1] - 1), axis=1)[:, :topk]
    top_sims = np.take_along_axis(sims, idx, axis=1)
    logits = (top_sims - top_sims.max(axis=1, keepdims=True)) / float(temp)
    weights = np.exp(logits)
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-9)
    neigh = train_bank_u[idx]  # (N, K, D)
    proj = np.einsum("nk,nkd->nd", weights, neigh)
    return (proj / np.maximum(np.linalg.norm(proj, axis=-1, keepdims=True), 1e-6)).astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Direct EEG -> CLIP ViT-H-14 Semantic Head (Tokens + Incumbent DINO Pred)
# ---------------------------------------------------------------------------

class DirectEEGToCLIPHead(nn.Module):
    """Maps UBM tokens `(B, S, 768)` + standardized incumbent DINO pred `(B, 1024)` -> CLIP ViT-H-14 `(B, 1024)`."""

    def __init__(self, token_dim: int = 768, sem_dim: int = 1024, out_dim: int = 1024, hidden: int = 1536, dropout: float = 0.25) -> None:
        super().__init__()
        self.tok_norm = nn.LayerNorm(token_dim)
        self.pool1 = AttentivePool(emb_dim=token_dim, num_heads=8)
        self.pool2 = AttentivePool(emb_dim=token_dim, num_heads=8)
        in_dim = token_dim * 2 + sem_dim
        self.in_norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, hidden)
        self.n1 = nn.LayerNorm(hidden)
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, hidden)
        self.n2 = nn.LayerNorm(hidden)
        self.drop2 = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, out_dim)

    def forward(self, tokens: torch.Tensor, sem_z: torch.Tensor) -> torch.Tensor:
        t = self.tok_norm(tokens)
        p1 = self.pool1(t)
        p2 = self.pool2(t)
        h = self.in_norm(torch.cat([p1, p2, sem_z], dim=-1))
        h = self.drop1(F.gelu(self.n1(self.fc1(h))))
        h = h + self.drop2(F.gelu(self.n2(self.fc2(h))))
        return self.out(h)


# ---------------------------------------------------------------------------
# 2. Compact 1D CLIP Denoising Diffusion Prior (Real OOF EEG Error Conditioned!)
# ---------------------------------------------------------------------------

def _sinusoidal_timestep_emb(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1))
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class CLIPDiffusionPrior(nn.Module):
    """x0-predicting 1D Diffusion Prior conditioned on real OOF EEG CLIP predictions (MindEye/DALL-E 2 style)."""

    def __init__(self, dim: int = 1024, hidden: int = 1536, n_blocks: int = 4, timesteps: int = 100, dropout: float = 0.15) -> None:
        super().__init__()
        self.dim = int(dim)
        self.timesteps = int(timesteps)

        # Cosine noise schedule (Nichol & Dhariwal)
        steps = timesteps + 1
        s = 0.008
        x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        betas = torch.clamp(betas, 1e-4, 0.999).float()
        alphas = 1.0 - betas
        abar = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("abar", abar)

        self.time_mlp = nn.Sequential(
            nn.Linear(256, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.in_proj = nn.Linear(dim * 2, hidden)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(hidden),
                nn.Linear(hidden, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, hidden),
            )
            for _ in range(n_blocks)
        ])
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, dim)

    def predict_x0(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_mlp(_sinusoidal_timestep_emb(t, 256))
        h = self.in_proj(torch.cat([x_t, cond], dim=-1)) + t_emb
        for blk in self.blocks:
            h = h + blk(h) + 0.1 * t_emb
        return self.out_proj(self.out_norm(h))

    def training_loss(self, x0_z: torch.Tensor, cond_z: torch.Tensor, cfg_drop_prob: float = 0.10) -> torch.Tensor:
        b = x0_z.shape[0]
        t = torch.randint(0, self.timesteps, (b,), device=x0_z.device, dtype=torch.long)
        noise = torch.randn_like(x0_z)
        abar_t = self.abar[t].unsqueeze(-1)
        x_t = torch.sqrt(abar_t) * x0_z + torch.sqrt(1.0 - abar_t) * noise

        # Classifier-free guidance dropout
        if cfg_drop_prob > 0.0:
            drop = (torch.rand(b, 1, device=x0_z.device) < cfg_drop_prob).float()
            cond_in = cond_z * (1.0 - drop)
        else:
            cond_in = cond_z

        pred_x0 = self.predict_x0(x_t, t, cond_in)
        l_mse = F.mse_loss(pred_x0, x0_z)
        l_cos = (1.0 - F.cosine_similarity(pred_x0, x0_z, dim=-1)).mean()
        return l_mse + 0.5 * l_cos

    @torch.no_grad()
    def sample_ddim(
        self,
        cond_z: torch.Tensor,
        *,
        steps: int = 25,
        guidance_scale: float = 2.0,
        seed: int = 20260501,
        n_avg: int = 4,
    ) -> torch.Tensor:
        """Deterministic DDIM sampling from N(0, I) -> clean standardized CLIP embedding (averaged over `n_avg` samples)."""
        dev = cond_z.device
        b = cond_z.shape[0]
        ts = torch.linspace(self.timesteps - 1, 0, steps, device=dev).long()
        zeros_c = torch.zeros_like(cond_z)
        gen = torch.Generator(device=dev).manual_seed(int(seed))

        acc = torch.zeros((b, self.dim), device=dev, dtype=torch.float32)
        for _ in range(max(1, int(n_avg))):
            x = torch.randn((b, self.dim), generator=gen, device=dev, dtype=torch.float32)
            for idx_step, t_cur in enumerate(ts):
                t_b = torch.full((b,), int(t_cur.item()), device=dev, dtype=torch.long)
                x0_c = self.predict_x0(x, t_b, cond_z)
                if guidance_scale != 1.0:
                    x0_u = self.predict_x0(x, t_b, zeros_c)
                    x0_hat = x0_u + guidance_scale * (x0_c - x0_u)
                else:
                    x0_hat = x0_c
                if idx_step == len(ts) - 1:
                    x = x0_hat
                    break
                t_prev = ts[idx_step + 1]
                abar_cur = self.abar[t_cur]
                abar_prev = self.abar[t_prev]
                eps_hat = (x - torch.sqrt(abar_cur) * x0_hat) / torch.sqrt(torch.clamp(1.0 - abar_cur, min=1e-6))
                x = torch.sqrt(abar_prev) * x0_hat + torch.sqrt(1.0 - abar_prev) * eps_hat
            acc = acc + x
        return acc / max(1, int(n_avg))


# ---------------------------------------------------------------------------
# 3. Lightweight Latent Diffusion Spatial Adapter (4x64x64 Denoising Objective)
# ---------------------------------------------------------------------------

class SpatialLatentDiffusionDenoiser(nn.Module):
    """Lightweight Conv UNet/ResNet denoiser predicting clean SDXL VAE latent `x0` `(B, 4, 64, 64)`
    conditioned on 4x4 spatial features `(B, 16, D)` + timestep `t`, trained with diffusion denoising!"""

    def __init__(self, cond_dim: int, latent_channels: int = 4, base_ch: int = 64, timesteps: int = 50) -> None:
        super().__init__()
        self.cond_dim = int(cond_dim)
        self.timesteps = int(timesteps)
        betas = torch.linspace(1e-4, 0.04, timesteps, dtype=torch.float32)
        abar = torch.cumprod(1.0 - betas, dim=0)
        self.register_buffer("abar", abar)

        self.cond_proj = nn.Sequential(
            nn.Conv2d(cond_dim, base_ch, kernel_size=1),
            nn.GroupNorm(8, base_ch),
            nn.SiLU(),
        )
        self.time_mlp = nn.Sequential(
            nn.Linear(128, base_ch * 2),
            nn.SiLU(),
            nn.Linear(base_ch * 2, base_ch),
        )
        self.in_conv = nn.Conv2d(latent_channels + base_ch, base_ch, kernel_size=3, padding=1)
        self.down1 = nn.Sequential(nn.GroupNorm(8, base_ch), nn.SiLU(), nn.Conv2d(base_ch, base_ch * 2, 3, stride=2, padding=1))
        self.mid = nn.Sequential(
            nn.GroupNorm(8, base_ch * 2), nn.SiLU(), nn.Conv2d(base_ch * 2, base_ch * 2, 3, padding=1),
            nn.GroupNorm(8, base_ch * 2), nn.SiLU(), nn.Conv2d(base_ch * 2, base_ch * 2, 3, padding=1),
        )
        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(base_ch * 2, base_ch, 3, padding=1),
        )
        self.out_block = nn.Sequential(
            nn.GroupNorm(8, base_ch * 2),
            nn.SiLU(),
            nn.Conv2d(base_ch * 2, base_ch, 3, padding=1),
            nn.GroupNorm(8, base_ch),
            nn.SiLU(),
            nn.Conv2d(base_ch, latent_channels, 3, padding=1),
        )

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, cond_4x4: torch.Tensor) -> torch.Tensor:
        b = x_t.shape[0]
        c_map = cond_4x4.transpose(1, 2).reshape(b, self.cond_dim, 4, 4)
        c_up = F.interpolate(self.cond_proj(c_map), size=(64, 64), mode="bilinear", align_corners=False)
        t_emb = self.time_mlp(_sinusoidal_timestep_emb(t, 128)).unsqueeze(-1).unsqueeze(-1)
        h0 = self.in_conv(torch.cat([x_t, c_up], dim=1)) + t_emb
        h1 = self.down1(h0)
        h1 = h1 + self.mid(h1)
        u0 = self.up1(h1)
        return self.out_block(torch.cat([u0, h0], dim=1))

    @torch.no_grad()
    def sample_ddim(self, cond_4x4: torch.Tensor, *, steps: int = 16, seed: int = 20260501) -> torch.Tensor:
        dev = cond_4x4.device
        b = cond_4x4.shape[0]
        ts = torch.linspace(self.timesteps - 1, 0, steps, device=dev).long()
        gen = torch.Generator(device=dev).manual_seed(int(seed))
        x = torch.randn((b, 4, 64, 64), generator=gen, device=dev, dtype=torch.float32)
        for idx_step, t_cur in enumerate(ts):
            t_b = torch.full((b,), int(t_cur.item()), device=dev, dtype=torch.long)
            x0_hat = self.forward(x, t_b, cond_4x4).clamp(-4.0, 4.0)
            if idx_step == len(ts) - 1:
                return x0_hat
            t_prev = ts[idx_step + 1]
            abar_cur = self.abar[t_cur]
            abar_prev = self.abar[t_prev]
            eps_hat = (x - torch.sqrt(abar_cur) * x0_hat) / torch.sqrt(torch.clamp(1.0 - abar_cur, min=1e-6))
            x = torch.sqrt(abar_prev) * x0_hat + torch.sqrt(1.0 - abar_prev) * eps_hat
        return x


def _train_clip_head(
    tr_tok: np.ndarray,
    tr_sem_z: np.ndarray,
    y_tr_clip: np.ndarray,
    tr_img_ids: list[str],
    va_tok: np.ndarray,
    va_sem_z: np.ndarray,
    y_va_clip: np.ndarray,
    *,
    epochs: int,
    batch_size: int = 256,
    device: torch.device,
    seed: int,
) -> tuple[DirectEEGToCLIPHead, dict[str, float]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = DirectEEGToCLIPHead(token_dim=tr_tok.shape[-1], sem_dim=tr_sem_z.shape[-1], out_dim=y_tr_clip.shape[-1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=3e-2)
    sampler = UniqueStimulusBatchSampler(tr_img_ids, batch_size=batch_size, seed=seed, drop_last=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * len(sampler)))
    clip_loss = ClipLoss(norm_kind="xy", temperature=True, symmetric=False).to(device)

    y_tr_u = F.normalize(torch.from_numpy(y_tr_clip).float(), dim=-1)
    y_va_u = F.normalize(torch.from_numpy(y_va_clip).float(), dim=-1)

    best_score = -1e9
    best_state = None
    best_cos = 0.0
    for ep in range(epochs):
        model.train()
        sampler.set_epoch(ep)
        for batch_idx in sampler:
            idx = np.asarray(batch_idx, dtype=np.int64)
            tb = torch.from_numpy(tr_tok[idx]).to(device, dtype=torch.float32)
            sb = torch.from_numpy(tr_sem_z[idx]).to(device)
            yb = y_tr_u[idx].to(device)
            opt.zero_grad(set_to_none=True)
            pred = model(tb, sb)
            pred_u = F.normalize(pred, dim=-1)
            l_ctr = clip_loss(pred, yb)
            l_cos = (1.0 - (pred_u * yb).sum(dim=-1)).mean()
            l_mse = F.mse_loss(pred, yb)
            loss = 0.35 * l_ctr + 1.0 * l_cos + 0.5 * l_mse
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            ps = []
            for i in range(0, len(va_tok), 256):
                tb = torch.from_numpy(va_tok[i : i + 256]).to(device, dtype=torch.float32)
                sb = torch.from_numpy(va_sem_z[i : i + 256]).to(device)
                ps.append(F.normalize(model(tb, sb), dim=-1).cpu())
            p_va = torch.cat(ps, dim=0)
        cos_va = float((p_va * y_va_u).sum(dim=-1).mean().item())
        if cos_va > best_score:
            best_score = cos_va
            best_cos = cos_va
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    return model, {"val_cosine": best_cos}


@torch.no_grad()
def _predict_clip_head(model: DirectEEGToCLIPHead, tok: np.ndarray, sem_z: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    outs = []
    for i in range(0, len(tok), 256):
        tb = torch.from_numpy(tok[i : i + 256]).to(device, dtype=torch.float32)
        sb = torch.from_numpy(sem_z[i : i + 256]).to(device)
        outs.append(F.normalize(model(tb, sb), dim=-1).cpu().numpy())
    return np.concatenate(outs, axis=0).astype(np.float32)


@torch.no_grad()
def _encode_dinov2_l16_global(images: list[Image.Image], device: str) -> torch.Tensor:
    from torchvision import transforms
    from transformers import AutoImageProcessor, Dinov2Model

    mid = "facebook/dinov2-large"
    proc = AutoImageProcessor.from_pretrained(mid, do_rescale=False)
    model = Dinov2Model.from_pretrained(mid).to(device).eval()
    to_t = transforms.ToTensor()
    feats = []
    for i in range(0, len(images), 32):
        batch = [to_t(im.convert("RGB")).float() for im in images[i : i + 32]]
        inp = proc(images=batch, return_tensors="pt").to(device)
        hs = model(**inp, output_hidden_states=True).hidden_states[16].float()
        feats.append(hs.mean(dim=1).cpu())
    del model
    torch.cuda.empty_cache()
    return torch.cat(feats, dim=0)


def _strip_private(d: dict[str, Any]) -> dict[str, Any]:
    return {k: (_strip_private(v) if isinstance(v, dict) else v) for k, v in d.items() if not k.startswith("_")}


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & SHA-256 verify neuro, annotations, VAE, and manifest-bound incumbent tokens!
    neuro = json.loads(args.neuro_cache_json.read_text())
    neuro_st_path = Path(neuro["safetensors_path"])
    verify_tensor_cache_sha256(neuro_st_path, neuro.get("tensor_sha256"), label="neuro cache")
    neuro_st = load_file(str(neuro_st_path), device="cpu")
    pos_single = neuro_st["channel_positions_mni_m"].float()
    train_ids = [r["image_id"] for r in neuro["train_rows"]]
    val_h_ids = [r["image_id"] for r in neuro["val_holdout_rows"]]
    val_m_ids = [r["image_id"] for r in neuro["val_multirep_rows"]]

    annot_meta = json.loads(args.annotations_json.read_text())
    annot_st_path = args.annotations_json.parent / annot_meta["tensor_file"]
    verify_tensor_cache_sha256(annot_st_path, annot_meta.get("tensor_sha256"), label="annotations cache")
    annot_st = load_file(str(annot_st_path), device="cpu")
    annot_idx = {iid: i for i, iid in enumerate(annot_meta["image_ids"])}
    app_all = annot_st["appearance_4x4"].numpy().astype(np.float32)

    vae_manifest = json.loads((args.vae_cache_dir / "vae_latents_fp32_manifest.json").read_text())
    vae_st_path = args.vae_cache_dir / "vae_latents_fp32.safetensors"
    verify_tensor_cache_sha256(vae_st_path, vae_manifest.get("tensor_sha256"), label="VAE latent cache")
    vae_latents = load_file(str(vae_st_path), device="cpu")["latents"].numpy()
    vae_idx = {iid: i for i, iid in enumerate(vae_manifest["image_ids"])}

    # Load verified manifest-bound incumbent tokens from spatial-artifact-dir
    tok_path = args.spatial_artifact_dir / "cached_incumbent_tokens.npz"
    tok_man = args.spatial_artifact_dir / "cached_incumbent_tokens_manifest.json"
    expected_binding = build_incumbent_token_cache_binding(
        neuro_meta=neuro,
        channel_positions_mni_m=pos_single,
        incumbent_artifact_dir=args.semantic_artifact_dir,
        token_source="incumbent_lplora",
    )
    ok, reasons = verify_incumbent_token_cache_binding(tok_man, tok_path, expected_binding)
    if not ok:
        raise RuntimeError(f"Incumbent token cache binding failed ({reasons}); run train_stage6_rev_spatial.py first!")
    zc = np.load(tok_path)
    tr_tok, tr_sem = zc["tr_tok"], zc["tr_sem"].astype(np.float32)
    vh_tok, vh_sem = zc["vh_tok"], zc["vh_sem"].astype(np.float32)
    vm_tok, vm_sem = zc["vm_tok"], zc["vm_sem"].astype(np.float32)
    print(f"[Recover] Verified manifest-bound incumbent tokens: tr={tr_tok.shape}, vh={vh_tok.shape}, vm={vm_tok.shape}", flush=True)

    # Load manifest & verified ATM CLIP ViT-H-14 bank
    manifest = RecordingManifest.read(args.manifest)
    image_map: dict[str, str] = {}
    for tr in manifest.trials:
        if tr.image_id is not None and tr.image_path is not None:
            image_map.setdefault(tr.image_id, tr.image_path)
    all_manifest_ids = sorted(image_map.keys())
    atm_bank = torch.load(args.atm_train_pt, map_location="cpu", weights_only=False)
    clip_bank = F.normalize(atm_bank["img_features"].float(), dim=-1).numpy().astype(np.float32)
    if len(clip_bank) != len(all_manifest_ids):
        raise RuntimeError(f"ATM bank len {len(clip_bank)} != manifest len {len(all_manifest_ids)}")
    clip_by_id = {iid: clip_bank[i] for i, iid in enumerate(all_manifest_ids)}

    # Standardize incumbent semantic pred using train_rows only
    g_mean = tr_sem.mean(axis=0, keepdims=True).astype(np.float32)
    g_std = np.maximum(tr_sem.std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    tr_sem_z = (tr_sem - g_mean) / g_std
    vh_sem_z = (vh_sem - g_mean) / g_std
    vm_sem_z = (vm_sem - g_mean) / g_std

    y_tr_clip = np.stack([clip_by_id[i] for i in train_ids], axis=0)
    y_vh_clip = np.stack([clip_by_id[i] for i in val_h_ids], axis=0)

    if args.eval_manifold_only:
        art_st_path = args.output_dir / "recovered_clip_and_prior.safetensors"
        prev_rep = json.loads((args.output_dir / "recovery_report.json").read_text())
        verify_tensor_cache_sha256(art_st_path, prev_rep.get("artifact_sha256"), label="recovered_clip_and_prior")
        art = load_file(str(art_st_path), device="cpu")

        full_clip_head = DirectEEGToCLIPHead(token_dim=tr_tok.shape[-1], sem_dim=1024, out_dim=1024).to(device)
        full_clip_head.load_state_dict({k.removeprefix("clip_head."): v for k, v in art.items() if k.startswith("clip_head.")})
        full_clip_head.eval()

        clip_mean = art["stat.clip_mean"].numpy()[None].astype(np.float32)
        clip_std = art["stat.clip_std"].numpy()[None].astype(np.float32)
        cond_mean = art["stat.cond_mean"].numpy()[None].astype(np.float32)
        cond_std = art["stat.cond_std"].numpy()[None].astype(np.float32)
        lat_mean = art["stat.lat_mean"].numpy()[None].astype(np.float32)
        lat_std = art["stat.lat_std"].numpy()[None].astype(np.float32)

        sp_preds = load_file(str(args.spatial_artifact_dir / "spatial_predictions.safetensors"), device="cpu")
        sp_res = json.loads((args.spatial_artifact_dir / "s6_rev_spatial_results.json").read_text())
        sp_target_mean = sp_preds["target_mean"].numpy().astype(np.float32)
        sp_target_std = sp_preds["target_std"].numpy().astype(np.float32)
        sp_diff = SpatialLatentDiffusionDenoiser(cond_dim=sp_target_mean.shape[-1], base_ch=64, timesteps=50).to(device)
        sp_diff.load_state_dict({k.removeprefix("spatial_diff."): v for k, v in art.items() if k.startswith("spatial_diff.")})
        sp_diff.eval()

        sem_adapter = LoadedImageOnlyAdapter(args.semantic_adapter_dir, device=args.device)
        vh_direct_clip = _predict_clip_head(full_clip_head, vh_tok, vh_sem_z, device)
        vm_direct_clip_tr = _predict_clip_head(full_clip_head, vm_tok, vm_sem_z, device)
        avg_direct_raw, avg_ids, _ = average_predictions_by_stimulus(vm_direct_clip_tr, val_m_ids)
        avg_direct_clip = (avg_direct_raw / np.maximum(np.linalg.norm(avg_direct_raw, axis=-1, keepdims=True), 1e-6)).astype(np.float32)

        avg_sem_nat, avg_sem_ids2, _ = average_predictions_by_stimulus(vm_sem, val_m_ids)
        assert avg_sem_ids2 == avg_ids
        vh_base_clip = sem_adapter.predict_unit_clip(torch.from_numpy(vh_sem), match_norm=True).numpy()
        avg_base_clip = sem_adapter.predict_unit_clip(torch.from_numpy(avg_sem_nat), match_norm=True).numpy()

        # Strictly train-only moments & strictly image-disjoint train_rows image bank (ZERO val leakage!)
        uniq_tr_ids = sorted(set(train_ids))
        assert set(uniq_tr_ids).isdisjoint(set(val_h_ids)) and set(uniq_tr_ids).isdisjoint(set(avg_ids))
        train_bank_u = np.stack([clip_by_id[i] for i in uniq_tr_ids], axis=0).astype(np.float32)

        # Compute train-only averaged OOF moments for averaged predictions (exact SNR match!)
        tr_pred_full = _predict_clip_head(full_clip_head, tr_tok, tr_sem_z, device)
        tr_avg_raw, _, _ = average_predictions_by_stimulus(tr_pred_full, train_ids)
        tr_avg_u = (tr_avg_raw / np.maximum(np.linalg.norm(tr_avg_raw, axis=-1, keepdims=True), 1e-6)).astype(np.float32)
        avg_cond_mean = tr_avg_u.mean(axis=0, keepdims=True).astype(np.float32)
        avg_cond_std = np.maximum(tr_avg_u.std(axis=0, keepdims=True), 1e-6).astype(np.float32)

        vh_zscore = _zscore_decompress_clip(vh_direct_clip, cond_mean, cond_std, clip_mean, clip_std)
        avg_zscore = _zscore_decompress_clip(avg_direct_clip, avg_cond_mean, avg_cond_std, clip_mean, clip_std)
        vh_bank = _train_bank_manifold_project(vh_zscore, train_bank_u, topk=12, temp=0.03)
        avg_bank = _train_bank_manifold_project(avg_zscore, train_bank_u, topk=12, temp=0.03)

        vh_unique = sorted(set(val_h_ids))
        gal_vh_clip = np.stack([clip_by_id[i] for i in vh_unique], axis=0)
        gal_avg_clip = np.stack([clip_by_id[i] for i in avg_ids], axis=0)
        manifold_val_metrics = {
            "single_trial_val_holdout": {
                "baseline_dino_adapter": retrieval_metrics_against_gallery(vh_base_clip, val_h_ids, gal_vh_clip, vh_unique),
                "direct_clip_raw": retrieval_metrics_against_gallery(vh_direct_clip, val_h_ids, gal_vh_clip, vh_unique),
                "direct_clip_zscore": retrieval_metrics_against_gallery(vh_zscore, val_h_ids, gal_vh_clip, vh_unique),
                "direct_clip_trainbank": retrieval_metrics_against_gallery(vh_bank, val_h_ids, gal_vh_clip, vh_unique),
            },
            "averaged_val_multirep": {
                "baseline_dino_adapter": retrieval_metrics_against_gallery(avg_base_clip, avg_ids, gal_avg_clip, avg_ids),
                "direct_clip_raw": retrieval_metrics_against_gallery(avg_direct_clip, avg_ids, gal_avg_clip, avg_ids),
                "direct_clip_zscore": retrieval_metrics_against_gallery(avg_zscore, avg_ids, gal_avg_clip, avg_ids),
                "direct_clip_trainbank": retrieval_metrics_against_gallery(avg_bank, avg_ids, gal_avg_clip, avg_ids),
            },
        }
        for sp_k, d in manifold_val_metrics.items():
            print(f"[Manifold:FullValCLIP:{sp_k}]", flush=True)
            for mk, mv in d.items():
                print(
                    f"  {mk:26s} | cos={mv['mean_matched_cosine']:.4f} (mis={mv['mean_mismatched_cosine']:.4f}, "
                    f"gap={mv['matched_minus_mismatched']:+.4f}) | pair={mv['pairwise_identification']*100:.2f}% | "
                    f"top1={mv['top1']*100:.2f}% | top5={mv['top5']*100:.2f}% | med_rank={mv['median_rank']:.0f}",
                    flush=True,
                )

        # Render exact same 12-image cohort with fixed seed=20260501
        avg_pos = {iid: idx for idx, iid in enumerate(avg_ids)}
        sp_avg_pos = {iid: idx for idx, iid in enumerate(sp_res["val_avg_image_ids"])}
        cohort_ids = list(prev_rep["cohort_image_ids"])
        vh_first = {}
        for idx, iid in enumerate(val_h_ids):
            vh_first.setdefault(iid, idx)
        vh_sel_idx = [vh_first[iid] for iid in cohort_ids]
        avg_sel_idx = [avg_pos[iid] for iid in cohort_ids]
        sp_avg_sel_idx = [sp_avg_pos[iid] for iid in cohort_ids]

        gt_imgs = [read_stimulus(Path(image_map[iid]))[0].convert("RGB") for iid in cohort_ids]
        gen = IPAdapterSDXLGenerator(device=args.device)
        gen.load_clip()
        true_clip_raw = gen.encode_clip_vith(gt_imgs)
        true_clip_u = F.normalize(true_clip_raw, dim=-1)
        clip_norm = float(sem_adapter.target_clip_norm)

        lat_mean_t = torch.from_numpy(lat_mean).to(device)
        lat_std_t = torch.from_numpy(lat_std).to(device)
        eeg_avg_sp_nat = sp_preds["val_avg_pred_a_native"].numpy()[sp_avg_sel_idx]
        eeg_avg_sp_z = torch.from_numpy(((eeg_avg_sp_nat - sp_target_mean[None]) / sp_target_std[None]).astype(np.float32)).to(device)
        diff_lat_eeg_avg = (sp_diff.sample_ddim(eeg_avg_sp_z, steps=16, seed=args.seed) * lat_std_t + lat_mean_t).cpu()

        conditions = [
            ("gt", "Ground Truth"),
            ("true_native_clip", "Oracle: True Native CLIP"),
            ("base_avg", "Baseline: EEG Avg (DINO->Adap)"),
            ("zscore_avg", "Recovered: EEG Avg (Direct CLIP Z-Decomp)"),
            ("bank_avg", "Recovered: EEG Avg (Direct CLIP TrainBank)"),
            ("zscore_diffsp_avg", "Recovered: EEG Avg (Z-Decomp + SpDiff)"),
            ("base_1tr", "Baseline: EEG 1-Trial (DINO->Adap)"),
            ("zscore_1tr", "Recovered: EEG 1-Trial (Direct CLIP Z-Decomp)"),
            ("bank_1tr", "Recovered: EEG 1-Trial (Direct CLIP TrainBank)"),
        ]
        imgs_by_cond: dict[str, list[Image.Image]] = {k: [] for k, _ in conditions}
        imgs_by_cond["gt"] = gt_imgs

        ip_base_avg = torch.from_numpy(avg_base_clip[avg_sel_idx]) * clip_norm
        ip_zs_avg = torch.from_numpy(avg_zscore[avg_sel_idx]) * clip_norm
        ip_bk_avg = torch.from_numpy(avg_bank[avg_sel_idx]) * clip_norm
        ip_base_1tr = torch.from_numpy(vh_base_clip[vh_sel_idx]) * clip_norm
        ip_zs_1tr = torch.from_numpy(vh_zscore[vh_sel_idx]) * clip_norm
        ip_bk_1tr = torch.from_numpy(vh_bank[vh_sel_idx]) * clip_norm

        gen.load_generator()
        fixed_seed = int(args.seed)
        for i in range(len(cohort_ids)):
            imgs_by_cond["true_native_clip"].append(gen.generate(true_clip_raw[i], seed=fixed_seed, num_inference_steps=4))
            imgs_by_cond["base_avg"].append(gen.generate(ip_base_avg[i], seed=fixed_seed, num_inference_steps=4))
            imgs_by_cond["zscore_avg"].append(gen.generate(ip_zs_avg[i], seed=fixed_seed, num_inference_steps=4))
            imgs_by_cond["bank_avg"].append(gen.generate(ip_bk_avg[i], seed=fixed_seed, num_inference_steps=4))
            imgs_by_cond["zscore_diffsp_avg"].append(
                gen.generate_from_latent(ip_zs_avg[i], diff_lat_eeg_avg[i], seed=fixed_seed, strength=args.img2img_strength, num_inference_steps=4)
            )
            imgs_by_cond["base_1tr"].append(gen.generate(ip_base_1tr[i], seed=fixed_seed, num_inference_steps=4))
            imgs_by_cond["zscore_1tr"].append(gen.generate(ip_zs_1tr[i], seed=fixed_seed, num_inference_steps=4))
            imgs_by_cond["bank_1tr"].append(gen.generate(ip_bk_1tr[i], seed=fixed_seed, num_inference_steps=4))

        gen.pipe = None
        torch.cuda.empty_cache()

        gt_conv = F.normalize(encode_independent_convnext(gt_imgs, device=args.device), dim=-1)
        gt_dino_ev = F.normalize(_encode_dinov2_l16_global(gt_imgs, device=args.device), dim=-1)
        gt_app4 = np.stack([extract_appearance_4x4(im) for im in gt_imgs], axis=0)
        gen_metrics: dict[str, Any] = {}
        row_subtitles: dict[str, str] = {"gt": f"N={len(cohort_ids)}, seed={fixed_seed}"}
        for key, label in conditions:
            if key == "gt":
                continue
            imgs = imgs_by_cond[key]
            c_clip = correspondence_metrics(F.normalize(gen.encode_clip_vith(imgs), dim=-1), true_clip_u)
            c_conv = correspondence_metrics(F.normalize(encode_independent_convnext(imgs, device=args.device), dim=-1), gt_conv)
            c_dino = correspondence_metrics(F.normalize(_encode_dinov2_l16_global(imgs, device=args.device), dim=-1), gt_dino_ev)
            app_ev = evaluate_appearance_by_family(np.stack([extract_appearance_4x4(im) for im in imgs], axis=0), gt_app4, return_per_image=False)
            gen_metrics[key] = {
                "label": label,
                "clip_vith": c_clip,
                "dinov2_l16": c_dino,
                "convnext_base": c_conv,
                "appearance_4x4": _strip_private(app_ev),
            }
            row_subtitles[key] = (
                f"CLIP {c_clip['pairwise_identification']*100:.0f}% (cos {c_clip['mean_cosine']:.2f}) | "
                f"DINO {c_dino['pairwise_identification']*100:.0f}% | CNX {c_conv['pairwise_identification']*100:.0f}%"
            )
            print(
                f"[Manifold:Eval] {label:46s} | "
                f"CLIP={c_clip['pairwise_identification']*100:5.1f}% (cos={c_clip['mean_cosine']:.3f}) | "
                f"DINO={c_dino['pairwise_identification']*100:5.1f}% (cos={c_dino['mean_cosine']:.3f}) | "
                f"CNX={c_conv['pairwise_identification']*100:5.1f}% | AppR={app_ev['macro_residual_per_image_r']:.3f}",
                flush=True,
            )

        grid_path = args.output_dir / "recovery-manifold-grid.png"
        render_comparison_grid(
            conditions,
            imgs_by_cond,
            [iid.split("_")[0][:14] for iid in cohort_ids],
            out_path=grid_path,
            title=f"MindEye Visual Recovery — Manifold Decompression (N={len(cohort_ids)}, seed={fixed_seed})",
            row_subtitles=row_subtitles,
            cell_size=192,
        )
        out_json = args.output_dir / "recovery_manifold_report.json"
        with atomic_path(out_json) as tmp:
            tmp.write_text(json.dumps({
                "stage": "focused_visual_recovery_manifold",
                "fixed_seed": fixed_seed,
                "cohort_image_ids": cohort_ids,
                "full_val_clip_metrics": manifold_val_metrics,
                "generation_metrics": gen_metrics,
                "grid_path": str(grid_path),
                "wall_time_s": time.perf_counter() - t0,
            }, indent=2) + "\n")
        print(f"[Manifold] Saved -> {out_json} and {grid_path}", flush=True)
        return

    # 2. Image-disjoint 2-fold Out-Of-Fold (OOF) Direct CLIP predictions on `train_rows` ONLY!
    #    Zero leakage into val_holdout/val_multirep; gives genuine EEG error distribution for Diffusion Prior!
    rng = np.random.default_rng(args.seed)
    uniq_tr_imgs = sorted(set(train_ids))
    perm_imgs = rng.permutation(len(uniq_tr_imgs))
    half = len(uniq_tr_imgs) // 2
    fold0_imgs = set(uniq_tr_imgs[i] for i in perm_imgs[:half].tolist())
    fold0_mask = np.array([iid in fold0_imgs for iid in train_ids], dtype=bool)
    fold1_mask = ~fold0_mask

    print("[Recover:Step1] 2-fold image-disjoint OOF Direct EEG->CLIP training on train_rows (ZERO val leakage)...", flush=True)
    oof_pred = np.zeros_like(y_tr_clip, dtype=np.float32)
    for f_idx, (tr_m, va_m) in enumerate(((fold0_mask, fold1_mask), (fold1_mask, fold0_mask))):
        tr_idx = np.where(tr_m)[0]
        va_idx = np.where(va_m)[0]
        m_f, mf_ev = _train_clip_head(
            tr_tok[tr_idx], tr_sem_z[tr_idx], y_tr_clip[tr_idx], [train_ids[i] for i in tr_idx],
            tr_tok[va_idx], tr_sem_z[va_idx], y_tr_clip[va_idx],
            epochs=args.head_epochs, batch_size=256, device=device, seed=args.seed + f_idx,
        )
        oof_pred[va_idx] = _predict_clip_head(m_f, tr_tok[va_idx], tr_sem_z[va_idx], device)
        print(f"  [OOF fold {f_idx}] image-disjoint val_cos={mf_ev['val_cosine']:.4f}", flush=True)
        del m_f

    oof_cos = float((oof_pred * y_tr_clip).sum(axis=-1).mean())
    print(f"[Recover:Step1] Full OOF EEG->CLIP cosine on train_rows = {oof_cos:.4f}", flush=True)

    # Train final DirectEEGToCLIPHead on 90% image-disjoint train_rows (10% internal train-val for selection)
    n_int_val = max(500, len(uniq_tr_imgs) // 10)
    int_val_imgs = set(uniq_tr_imgs[i] for i in perm_imgs[:n_int_val].tolist())
    int_va_idx = np.where([iid in int_val_imgs for iid in train_ids])[0]
    int_tr_idx = np.where([iid not in int_val_imgs for iid in train_ids])[0]
    full_clip_head, full_head_ev = _train_clip_head(
        tr_tok[int_tr_idx], tr_sem_z[int_tr_idx], y_tr_clip[int_tr_idx], [train_ids[i] for i in int_tr_idx],
        tr_tok[int_va_idx], tr_sem_z[int_va_idx], y_tr_clip[int_va_idx],
        epochs=args.head_epochs, batch_size=256, device=device, seed=args.seed + 100,
    )
    print(f"[Recover:Step1] Final DirectEEGToCLIPHead internal-val cos={full_head_ev['val_cosine']:.4f}", flush=True)

    # Predict on val_holdout (1-trial) and val_multirep (trial-level then average!)
    vh_direct_clip = _predict_clip_head(full_clip_head, vh_tok, vh_sem_z, device)
    vm_direct_clip_tr = _predict_clip_head(full_clip_head, vm_tok, vm_sem_z, device)
    avg_direct_clip_raw, avg_ids, _ = average_predictions_by_stimulus(vm_direct_clip_tr, val_m_ids)
    avg_direct_clip = (avg_direct_clip_raw / np.maximum(np.linalg.norm(avg_direct_clip_raw, axis=-1, keepdims=True), 1e-6)).astype(np.float32)

    # Also compute OOF averaged predictions per unique training image so Diffusion Prior sees BOTH 1-trial AND averaged SNR!
    oof_avg_raw, oof_avg_ids, _ = average_predictions_by_stimulus(oof_pred, train_ids)
    oof_avg_u = (oof_avg_raw / np.maximum(np.linalg.norm(oof_avg_raw, axis=-1, keepdims=True), 1e-6)).astype(np.float32)
    y_oof_avg = np.stack([clip_by_id[i] for i in oof_avg_ids], axis=0)

    # Standardize CLIP space on training targets for clean unit-variance DDPM diffusion
    clip_mean = y_tr_clip.mean(axis=0, keepdims=True).astype(np.float32)
    clip_std = np.maximum(y_tr_clip.std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    cond_mean = oof_pred.mean(axis=0, keepdims=True).astype(np.float32)
    cond_std = np.maximum(oof_pred.std(axis=0, keepdims=True), 1e-6).astype(np.float32)

    # 3. Train 1D CLIP Diffusion Prior on REAL OOF EEG->CLIP pairs (single-trial + averaged OOF, 90/10 image-disjoint)!
    print("[Recover:Step2] Training 1D CLIP Diffusion Prior on REAL OOF EEG->CLIP pairs...", flush=True)
    prior_tr_c = np.concatenate([oof_pred[int_tr_idx], oof_avg_u[[i for i, iid in enumerate(oof_avg_ids) if iid not in int_val_imgs]]], axis=0)
    prior_tr_y = np.concatenate([y_tr_clip[int_tr_idx], y_oof_avg[[i for i, iid in enumerate(oof_avg_ids) if iid not in int_val_imgs]]], axis=0)
    prior_va_c = oof_avg_u[[i for i, iid in enumerate(oof_avg_ids) if iid in int_val_imgs]]
    prior_va_y = y_oof_avg[[i for i, iid in enumerate(oof_avg_ids) if iid in int_val_imgs]]

    prior_tr_c_z = torch.from_numpy((prior_tr_c - cond_mean) / cond_std)
    prior_tr_y_z = torch.from_numpy((prior_tr_y - clip_mean) / clip_std)
    prior_va_c_z = torch.from_numpy((prior_va_c - cond_mean) / cond_std).to(device)
    prior_va_y_u = torch.from_numpy(prior_va_y).float()

    torch.manual_seed(args.seed)
    prior = CLIPDiffusionPrior(dim=1024, hidden=1536, n_blocks=4, timesteps=100, dropout=0.15).to(device)
    opt_p = torch.optim.AdamW(prior.parameters(), lr=4e-4, weight_decay=2e-2)
    sched_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=args.prior_epochs)

    c_mean_t = torch.from_numpy(clip_mean).to(device)
    c_std_t = torch.from_numpy(clip_std).to(device)
    best_p_cos = -1e9
    best_p_state = None
    for ep in range(args.prior_epochs):
        prior.train()
        perm = torch.randperm(len(prior_tr_c_z))
        for i in range(0, len(perm), 256):
            idx = perm[i : i + 256]
            opt_p.zero_grad(set_to_none=True)
            loss = prior.training_loss(prior_tr_y_z[idx].to(device), prior_tr_c_z[idx].to(device), cfg_drop_prob=0.10)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(prior.parameters(), 1.0)
            opt_p.step()
        sched_p.step()
        if (ep + 1) % 5 == 0 or ep == args.prior_epochs - 1:
            prior.eval()
            samp_z = prior.sample_ddim(prior_va_c_z[:512], steps=20, guidance_scale=1.5, seed=args.seed, n_avg=2)
            samp_u = F.normalize(samp_z * c_std_t + c_mean_t, dim=-1).cpu()
            cos_p = float((samp_u * prior_va_y_u[:512]).sum(dim=-1).mean().item())
            if cos_p > best_p_cos:
                best_p_cos = cos_p
                best_p_state = {k: v.detach().cpu().clone() for k, v in prior.state_dict().items()}
    assert best_p_state is not None
    prior.load_state_dict(best_p_state)
    prior.eval()
    print(f"[Recover:Step2] CLIP Diffusion Prior trained! internal-OOF-val cos={best_p_cos:.4f}", flush=True)

    # Evaluate FULL val_holdout (3,283 1-trial) and FULL val_multirep (2,977 unique averaged) retrieval & cosine vs baseline!
    sem_adapter = LoadedImageOnlyAdapter(args.semantic_adapter_dir, device=args.device)
    avg_sem_nat, avg_sem_ids2, _ = average_predictions_by_stimulus(vm_sem, val_m_ids)
    assert avg_sem_ids2 == avg_ids

    vh_base_clip = sem_adapter.predict_unit_clip(torch.from_numpy(vh_sem), match_norm=True).numpy()
    avg_base_clip = sem_adapter.predict_unit_clip(torch.from_numpy(avg_sem_nat), match_norm=True).numpy()

    def _run_prior(cond_u: np.ndarray, *, guidance_scale: float = 1.5, n_avg: int = 4) -> np.ndarray:
        cz = torch.from_numpy((cond_u - cond_mean) / cond_std)
        outs = []
        for i in range(0, len(cz), 256):
            sz = prior.sample_ddim(cz[i : i + 256].to(device), steps=25, guidance_scale=guidance_scale, seed=args.seed, n_avg=n_avg)
            su = F.normalize(sz * c_std_t + c_mean_t, dim=-1).cpu().numpy()
            outs.append(su)
        return np.concatenate(outs, axis=0).astype(np.float32)

    vh_prior_clip = _run_prior(vh_direct_clip, guidance_scale=1.5, n_avg=4)
    avg_prior_clip = _run_prior(avg_direct_clip, guidance_scale=1.5, n_avg=4)

    vh_unique = sorted(set(val_h_ids))
    gal_vh_clip = np.stack([clip_by_id[i] for i in vh_unique], axis=0)
    gal_avg_clip = np.stack([clip_by_id[i] for i in avg_ids], axis=0)

    full_val_clip_metrics = {
        "single_trial_val_holdout": {
            "baseline_dino_adapter": retrieval_metrics_against_gallery(vh_base_clip, val_h_ids, gal_vh_clip, vh_unique),
            "recovered_direct_clip": retrieval_metrics_against_gallery(vh_direct_clip, val_h_ids, gal_vh_clip, vh_unique),
            "recovered_direct_clip_plus_prior": retrieval_metrics_against_gallery(vh_prior_clip, val_h_ids, gal_vh_clip, vh_unique),
        },
        "averaged_val_multirep": {
            "baseline_dino_adapter": retrieval_metrics_against_gallery(avg_base_clip, avg_ids, gal_avg_clip, avg_ids),
            "recovered_direct_clip": retrieval_metrics_against_gallery(avg_direct_clip, avg_ids, gal_avg_clip, avg_ids),
            "recovered_direct_clip_plus_prior": retrieval_metrics_against_gallery(avg_prior_clip, avg_ids, gal_avg_clip, avg_ids),
        },
    }
    for split_k, d in full_val_clip_metrics.items():
        print(f"[Recover:FullValCLIP:{split_k}]", flush=True)
        for mk, mv in d.items():
            print(
                f"  {mk:34s} | cos={mv['mean_matched_cosine']:.4f} | "
                f"pair={mv['pairwise_identification']*100:.2f}% | top1={mv['top1']*100:.2f}% | top5={mv['top5']*100:.2f}% | med_rank={mv['median_rank']:.1f}",
                flush=True,
            )

    # 4. Lightweight Spatial Latent Diffusion Adapter (4x64x64 trained with denoising objective!)
    print("[Recover:Step3] Training SpatialLatentDiffusionDenoiser (4x64x64 denoising objective)...", flush=True)
    sp_preds = load_file(str(args.spatial_artifact_dir / "spatial_predictions.safetensors"), device="cpu")
    sp_res = json.loads((args.spatial_artifact_dir / "s6_rev_spatial_results.json").read_text())
    sp_target_mean = sp_preds["target_mean"].numpy().astype(np.float32)
    sp_target_std = sp_preds["target_std"].numpy().astype(np.float32)

    all_ids = sorted(set(image_map) & set(annot_idx))
    raw_global, target_meta = extract_meta_dinov2_targets(
        image_map, all_ids, args.visual_cache, device=args.device, include_spatial=True
    )
    sp4_by_id = target_meta["_spatial_4x4"]
    reserved_ids = sorted(set(neuro.get("complete_reserved_image_ids", [])) | set(val_h_ids))
    ad_train_ids, ad_val_ids, _ = partition_adapter_images(all_ids, reserved_ids, val_fraction=0.1, seed=20260501)
    ad_train_ids = [i for i in ad_train_ids if i in vae_idx]
    ad_val_ids = [i for i in ad_val_ids if i in vae_idx]

    extra_dim = int(sp_res.get("extra_dim", 0))
    def _true_sp_z(ids: list[str]) -> np.ndarray:
        d4 = np.stack([sp4_by_id[i] for i in ids], axis=0).astype(np.float32)
        if extra_dim > 0:
            ap = np.stack([app_all[annot_idx[i]] for i in ids], axis=0).astype(np.float32)
            raw = np.concatenate([d4, ap], axis=-1)
        else:
            raw = d4
        return ((raw - sp_target_mean[None]) / sp_target_std[None]).astype(np.float32)

    sp_ad_tr_z = _true_sp_z(ad_train_ids)
    sp_ad_va_z = _true_sp_z(ad_val_ids)
    lat_tr = np.stack([vae_latents[vae_idx[i]] for i in ad_train_ids], axis=0).astype(np.float32)
    lat_va = np.stack([vae_latents[vae_idx[i]] for i in ad_val_ids], axis=0).astype(np.float32)
    lat_mean = lat_tr.mean(axis=0, keepdims=True).astype(np.float32)
    lat_std = np.maximum(lat_tr.std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    lat_tr_z = (lat_tr - lat_mean) / lat_std
    lat_va_z = (lat_va - lat_mean) / lat_std

    sp_diff = SpatialLatentDiffusionDenoiser(cond_dim=sp_ad_tr_z.shape[-1], base_ch=64, timesteps=50).to(device)
    opt_sd = torch.optim.AdamW(sp_diff.parameters(), lr=5e-4, weight_decay=1e-2)
    sched_sd = torch.optim.lr_scheduler.CosineAnnealingLR(opt_sd, T_max=args.spatial_diff_epochs)
    sp_tr_t = torch.from_numpy(sp_ad_tr_z)
    lat_tr_t = torch.from_numpy(lat_tr_z)
    sp_va_t = torch.from_numpy(sp_ad_va_z)
    lat_va_t = torch.from_numpy(lat_va_z)

    best_sd_loss = 1e9
    best_sd_state = None
    for ep in range(args.spatial_diff_epochs):
        sp_diff.train()
        perm = torch.randperm(len(sp_tr_t))
        for i in range(0, len(perm), 64):
            idx = perm[i : i + 64]
            x0 = lat_tr_t[idx].to(device)
            c4 = sp_tr_t[idx].to(device)
            t = torch.randint(0, sp_diff.timesteps, (len(idx),), device=device, dtype=torch.long)
            noise = torch.randn_like(x0)
            ab = sp_diff.abar[t].view(-1, 1, 1, 1)
            xt = torch.sqrt(ab) * x0 + torch.sqrt(1.0 - ab) * noise
            opt_sd.zero_grad(set_to_none=True)
            pred_x0 = sp_diff(xt, t, c4)
            loss = F.mse_loss(pred_x0, x0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(sp_diff.parameters(), 1.0)
            opt_sd.step()
        sched_sd.step()

        sp_diff.eval()
        with torch.no_grad():
            v_losses = []
            for i in range(0, len(sp_va_t), 64):
                x0 = lat_va_t[i : i + 64].to(device)
                c4 = sp_va_t[i : i + 64].to(device)
                t = torch.full((len(x0),), sp_diff.timesteps // 2, device=device, dtype=torch.long)
                ab = sp_diff.abar[t].view(-1, 1, 1, 1)
                xt = torch.sqrt(ab) * x0 + torch.sqrt(1.0 - ab) * torch.randn_like(x0)
                v_losses.append(float(F.mse_loss(sp_diff(xt, t, c4), x0).item()))
            vl = float(np.mean(v_losses))
            if vl < best_sd_loss:
                best_sd_loss = vl
                best_sd_state = {k: v.detach().cpu().clone() for k, v in sp_diff.state_dict().items()}
    assert best_sd_state is not None
    sp_diff.load_state_dict(best_sd_state)
    sp_diff.eval()
    print(f"[Recover:Step3] SpatialLatentDiffusionDenoiser trained! val_denoise_mse={best_sd_loss:.4f}", flush=True)

    # 5. Visual Comparison on the EXACT SAME 12-image cohort and ONE FIXED SEED (`20260501`)!
    avg_pos = {iid: idx for idx, iid in enumerate(avg_ids)}
    sp_avg_pos = {iid: idx for idx, iid in enumerate(sp_res["val_avg_image_ids"])}
    vh_seen: set[str] = set()
    vh_sel_idx: list[int] = []
    avg_sel_idx: list[int] = []
    sp_avg_sel_idx: list[int] = []
    cohort_ids: list[str] = []
    for idx, iid in enumerate(val_h_ids):
        if iid not in vh_seen and iid in avg_pos and iid in sp_avg_pos and iid in image_map and iid in sp4_by_id:
            vh_seen.add(iid)
            vh_sel_idx.append(idx)
            avg_sel_idx.append(avg_pos[iid])
            sp_avg_sel_idx.append(sp_avg_pos[iid])
            cohort_ids.append(iid)
            if len(cohort_ids) >= args.n_cohort:
                break

    gt_imgs = [read_stimulus(Path(image_map[iid]))[0].convert("RGB") for iid in cohort_ids]
    gen = IPAdapterSDXLGenerator(device=args.device)
    gen.load_clip()
    true_clip_raw = gen.encode_clip_vith(gt_imgs)
    true_clip_u = F.normalize(true_clip_raw, dim=-1)
    clip_norm = float(sem_adapter.target_clip_norm)

    # Sample spatial diffusion latents for true 4x4 & EEG avg 4x4 (checking variance preservation!)
    lat_mean_t = torch.from_numpy(lat_mean).to(device)
    lat_std_t = torch.from_numpy(lat_std).to(device)
    true_sp_cohort_z = torch.from_numpy(_true_sp_z(cohort_ids)).to(device)
    eeg_avg_sp_cohort_nat = sp_preds["val_avg_pred_a_native"].numpy()[sp_avg_sel_idx]  # Use frozen template (shortcut-free!)
    eeg_avg_sp_cohort_z = torch.from_numpy(((eeg_avg_sp_cohort_nat - sp_target_mean[None]) / sp_target_std[None]).astype(np.float32)).to(device)

    diff_lat_true_sp = (sp_diff.sample_ddim(true_sp_cohort_z, steps=16, seed=args.seed) * lat_std_t + lat_mean_t).cpu()
    diff_lat_eeg_avg = (sp_diff.sample_ddim(eeg_avg_sp_cohort_z, steps=16, seed=args.seed) * lat_std_t + lat_mean_t).cpu()
    print(
        f"[Recover:Step3] Diffusion spatial latent std: true_4x4={diff_lat_true_sp.std().item():.3f}, "
        f"eeg_avg={diff_lat_eeg_avg.std().item():.3f} (vs true VAE std ~{lat_tr.std():.3f})",
        flush=True,
    )

    # Prepare CLIP embeddings for every visual condition
    true_dino_cohort = torch.from_numpy(np.stack([raw_global[i] for i in cohort_ids], axis=0).astype(np.float32))
    ip_true_dino = sem_adapter.predict_ip_adapter_embed(true_dino_cohort, match_norm=False)
    ip_base_avg = torch.from_numpy(avg_base_clip[avg_sel_idx]) * clip_norm
    ip_dir_avg = torch.from_numpy(avg_direct_clip[avg_sel_idx]) * clip_norm
    ip_pri_avg = torch.from_numpy(avg_prior_clip[avg_sel_idx]) * clip_norm
    ip_base_1tr = torch.from_numpy(vh_base_clip[vh_sel_idx]) * clip_norm
    ip_dir_1tr = torch.from_numpy(vh_direct_clip[vh_sel_idx]) * clip_norm
    ip_pri_1tr = torch.from_numpy(vh_prior_clip[vh_sel_idx]) * clip_norm

    conditions = [
        ("gt", "Ground Truth"),
        ("true_native_clip", "Oracle: True Native CLIP"),
        ("true_dino_plus_diff_sp", "Oracle: True DINO + Spatial Diff"),
        ("base_avg", "Baseline: EEG Avg (DINO->Adap)"),
        ("rec_direct_avg", "Rec 1: EEG Avg (Direct CLIP)"),
        ("rec_prior_avg", "Rec 2: EEG Avg (Direct+Prior)"),
        ("rec_prior_diffsp_avg", "Rec 3: EEG Avg (+Spatial Diff)"),
        ("base_1tr", "Baseline: EEG 1-Trial (DINO->Adap)"),
        ("rec_direct_1tr", "Rec 1: EEG 1-Trial (Direct CLIP)"),
        ("rec_prior_1tr", "Rec 2: EEG 1-Trial (Direct+Prior)"),
    ]
    imgs_by_cond: dict[str, list[Image.Image]] = {k: [] for k, _ in conditions}
    imgs_by_cond["gt"] = gt_imgs

    gen.load_generator()
    fixed_seed = int(args.seed)
    t_g = time.perf_counter()
    for i in range(len(cohort_ids)):
        imgs_by_cond["true_native_clip"].append(gen.generate(true_clip_raw[i], seed=fixed_seed, num_inference_steps=4))
        imgs_by_cond["true_dino_plus_diff_sp"].append(
            gen.generate_from_latent(ip_true_dino[i], diff_lat_true_sp[i], seed=fixed_seed, strength=args.img2img_strength, num_inference_steps=4)
        )
        imgs_by_cond["base_avg"].append(gen.generate(ip_base_avg[i], seed=fixed_seed, num_inference_steps=4))
        imgs_by_cond["rec_direct_avg"].append(gen.generate(ip_dir_avg[i], seed=fixed_seed, num_inference_steps=4))
        imgs_by_cond["rec_prior_avg"].append(gen.generate(ip_pri_avg[i], seed=fixed_seed, num_inference_steps=4))
        imgs_by_cond["rec_prior_diffsp_avg"].append(
            gen.generate_from_latent(ip_pri_avg[i], diff_lat_eeg_avg[i], seed=fixed_seed, strength=args.img2img_strength, num_inference_steps=4)
        )
        imgs_by_cond["base_1tr"].append(gen.generate(ip_base_1tr[i], seed=fixed_seed, num_inference_steps=4))
        imgs_by_cond["rec_direct_1tr"].append(gen.generate(ip_dir_1tr[i], seed=fixed_seed, num_inference_steps=4))
        imgs_by_cond["rec_prior_1tr"].append(gen.generate(ip_pri_1tr[i], seed=fixed_seed, num_inference_steps=4))
    print(f"[Recover:Gen] Generated {len(cohort_ids)} x {len(conditions)-1} images in {time.perf_counter()-t_g:.1f}s", flush=True)

    gen.pipe = None
    torch.cuda.empty_cache()

    gt_conv = F.normalize(encode_independent_convnext(gt_imgs, device=args.device), dim=-1)
    gt_dino_ev = F.normalize(_encode_dinov2_l16_global(gt_imgs, device=args.device), dim=-1)
    gt_app4 = np.stack([extract_appearance_4x4(im) for im in gt_imgs], axis=0)

    gen_metrics: dict[str, Any] = {}
    row_subtitles: dict[str, str] = {"gt": f"N={len(cohort_ids)}, seed={fixed_seed}"}
    for key, label in conditions:
        if key == "gt":
            continue
        imgs = imgs_by_cond[key]
        c_clip = correspondence_metrics(F.normalize(gen.encode_clip_vith(imgs), dim=-1), true_clip_u)
        c_conv = correspondence_metrics(F.normalize(encode_independent_convnext(imgs, device=args.device), dim=-1), gt_conv)
        c_dino = correspondence_metrics(F.normalize(_encode_dinov2_l16_global(imgs, device=args.device), dim=-1), gt_dino_ev)
        app_ev = evaluate_appearance_by_family(np.stack([extract_appearance_4x4(im) for im in imgs], axis=0), gt_app4, return_per_image=False)
        gen_metrics[key] = {
            "label": label,
            "clip_vith": c_clip,
            "dinov2_l16": c_dino,
            "convnext_base": c_conv,
            "appearance_4x4": _strip_private(app_ev),
        }
        row_subtitles[key] = (
            f"CLIP {c_clip['pairwise_identification']*100:.0f}% (cos {c_clip['mean_cosine']:.2f}) | "
            f"DINO {c_dino['pairwise_identification']*100:.0f}% | CNX {c_conv['pairwise_identification']*100:.0f}%"
        )
        print(
            f"[Recover:Eval] {label:36s} | "
            f"CLIP={c_clip['pairwise_identification']*100:5.1f}% (cos={c_clip['mean_cosine']:.3f}) | "
            f"DINO={c_dino['pairwise_identification']*100:5.1f}% (cos={c_dino['mean_cosine']:.3f}) | "
            f"CNX={c_conv['pairwise_identification']*100:5.1f}% | AppR={app_ev['macro_residual_per_image_r']:.3f}",
            flush=True,
        )

    grid_path = args.output_dir / "recovery-comparison-grid.png"
    render_comparison_grid(
        conditions,
        imgs_by_cond,
        [iid.split("_")[0][:14] for iid in cohort_ids],
        out_path=grid_path,
        title=f"MindEye Visual Recovery (N={len(cohort_ids)}, fixed seed={fixed_seed})",
        row_subtitles=row_subtitles,
        cell_size=192,
    )

    # Persist recovered checkpoints with strict SHA-256 and schema-2 compatibility!
    art_st_path = args.output_dir / "recovered_clip_and_prior.safetensors"
    tensors_save: dict[str, torch.Tensor] = {
        **{f"clip_head.{k}": v.detach().cpu().contiguous() for k, v in full_clip_head.state_dict().items()},
        **{f"clip_prior.{k}": v.detach().cpu().contiguous() for k, v in prior.state_dict().items()},
        **{f"spatial_diff.{k}": v.detach().cpu().contiguous() for k, v in sp_diff.state_dict().items()},
        "stat.g_mean": torch.from_numpy(g_mean.squeeze(0)),
        "stat.g_std": torch.from_numpy(g_std.squeeze(0)),
        "stat.clip_mean": torch.from_numpy(clip_mean.squeeze(0)),
        "stat.clip_std": torch.from_numpy(clip_std.squeeze(0)),
        "stat.cond_mean": torch.from_numpy(cond_mean.squeeze(0)),
        "stat.cond_std": torch.from_numpy(cond_std.squeeze(0)),
        "stat.lat_mean": torch.from_numpy(lat_mean.squeeze(0)),
        "stat.lat_std": torch.from_numpy(lat_std.squeeze(0)),
    }
    with atomic_path(art_st_path) as tmp:
        save_file(tensors_save, str(tmp))
    art_sha = hashlib.sha256(art_st_path.read_bytes()).hexdigest()

    report = {
        "stage": "focused_visual_recovery",
        "fixed_seed": fixed_seed,
        "n_cohort": len(cohort_ids),
        "cohort_image_ids": cohort_ids,
        "oof_train_clip_cosine": oof_cos,
        "full_head_internal_val_cosine": full_head_ev["val_cosine"],
        "prior_internal_oof_val_cosine": best_p_cos,
        "spatial_diff_val_mse": best_sd_loss,
        "spatial_diff_latent_std": {
            "true_4x4": float(diff_lat_true_sp.std().item()),
            "eeg_avg": float(diff_lat_eeg_avg.std().item()),
            "true_vae_train_std": float(lat_tr.std()),
        },
        "full_val_clip_metrics": full_val_clip_metrics,
        "generation_metrics": gen_metrics,
        "artifact_file": art_st_path.name,
        "artifact_sha256": art_sha,
        "compatibility": build_compatibility_manifest(
            backbone_checkpoint_sha256=compute_backbone_checkpoint_identity(args.semantic_artifact_dir),
        ),
        "grid_path": str(grid_path),
        "wall_time_s": time.perf_counter() - t0,
    }
    out_json = args.output_dir / "recovery_report.json"
    with atomic_path(out_json) as tmp:
        tmp.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[Recover] Saved report -> {out_json} and grid -> {grid_path}", flush=True)


if __name__ == "__main__":
    main()
