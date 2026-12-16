"""Compact token-to-patch spatial readout from frozen UBM tokens to [768, 16, 16] RAE grids."""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _sincos_2d_pos_embed(grid_h: int, grid_w: int, dim: int) -> torch.Tensor:
    """Deterministic 2D sinusoidal positional embedding [grid_h * grid_w, dim]."""
    if dim % 4 != 0:
        raise ValueError(f"dim must be divisible by 4, got {dim}")
    quarter = dim // 4
    omega = torch.exp(-math.log(10000.0) * torch.arange(quarter, dtype=torch.float32) / quarter)
    ys = torch.arange(grid_h, dtype=torch.float32)
    xs = torch.arange(grid_w, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    out_y = gy.reshape(-1, 1) * omega.unsqueeze(0)
    out_x = gx.reshape(-1, 1) * omega.unsqueeze(0)
    return torch.cat([out_y.sin(), out_y.cos(), out_x.sin(), out_x.cos()], dim=1)


class _CrossSpatialBlock(nn.Module):
    """Cross-attend 2D image queries to contextual EEG tokens, then mix 2D neighbors + FFN."""

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop = nn.Dropout(dropout)

        self.norm_conv = nn.LayerNorm(d_model)
        self.dw_conv = nn.Conv2d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.pw_conv = nn.Conv2d(d_model, d_model, kernel_size=1)
        self.conv_drop = nn.Dropout(dropout)

        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, queries: torch.Tensor, eeg_mem: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
        q_in = self.norm_q(queries)
        kv = self.norm_kv(eeg_mem)
        attn_out, _ = self.cross_attn(q_in, kv, kv, need_weights=False)
        x = queries + self.drop(attn_out)

        b, _, d = x.shape
        h = self.norm_conv(x).transpose(1, 2).reshape(b, d, grid_h, grid_w)
        h = self.pw_conv(F.gelu(self.dw_conv(h)))
        x = x + self.conv_drop(h.reshape(b, d, grid_h * grid_w).transpose(1, 2))
        return x + self.ffn(self.norm_ffn(x))


class SpatialTokenReadout(nn.Module):
    """Map standardized UBM EEG tokens [B, C_eeg, T_eeg, 768] -> RAE grid [B, 768, 16, 16]."""

    def __init__(
        self,
        n_channels: int = 19,
        n_times: int = 2,
        in_dim: int = 768,
        out_dim: int = 768,
        grid_size: int = 16,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 2,
        dropout: float = 0.25,
        input_noise_std: float = 0.1,
    ):
        super().__init__()
        self.n_channels = int(n_channels)
        self.n_times = int(n_times)
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.grid_size = int(grid_size)
        self.d_model = int(d_model)
        self.input_noise_std = float(input_noise_std)
        n_tokens = n_channels * n_times
        n_patches = grid_size * grid_size

        self.in_norm = nn.LayerNorm(in_dim)
        self.in_drop = nn.Dropout(dropout)
        self.in_proj = nn.Linear(in_dim, d_model)
        self.ch_embed = nn.Parameter(torch.randn(1, n_channels, 1, d_model) * 0.02)
        self.time_embed = nn.Parameter(torch.randn(1, 1, n_times, d_model) * 0.02)

        # Signed token-to-spatial-patch mixer (allows bipolar EEG contrasts like O1 - O2)
        self.token_to_grid = nn.Linear(n_tokens, n_patches)
        self.global_enc = nn.Sequential(
            nn.Linear(n_tokens * d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Per-patch independent low-rank spatial projection: lets each (h, w) read its own subspace
        r_spatial = min(16, d_model)
        self.r_spatial = r_spatial
        self.global_to_patches = nn.Linear(d_model, n_patches * r_spatial)
        self.patch_up = nn.Linear(r_spatial, d_model)

        pos_2d = _sincos_2d_pos_embed(grid_size, grid_size, d_model)
        self.register_buffer("pos_2d", pos_2d.unsqueeze(0), persistent=True)
        self.spatial_queries = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)

        self.blocks = nn.ModuleList(
            [_CrossSpatialBlock(d_model, n_heads, dropout) for _ in range(n_layers)]
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, out_dim)
        nn.init.normal_(self.out_proj.weight, std=0.01)
        nn.init.zeros_(self.out_proj.bias)

        # Train-only statistics stored as buffers for leak-free standalone inference
        self.register_buffer("x_mean", torch.zeros(1, n_channels, n_times, in_dim))
        self.register_buffer("x_scale", torch.ones(1, n_channels, n_times, in_dim))
        self.register_buffer("y_mean", torch.zeros(1, out_dim, grid_size, grid_size))

    @torch.no_grad()
    def set_train_stats(self, x_train: torch.Tensor, y_train: torch.Tensor) -> None:
        """Fit input standardization and target mean strictly from training tensors."""
        x = x_train.float()
        y = y_train.float()
        mean = x.mean(dim=0, keepdim=True)
        scale = x.std(dim=0, keepdim=True)
        scale = torch.where(scale > 1e-8, scale, torch.ones_like(scale))
        self.x_mean.copy_(mean)
        self.x_scale.copy_(scale)
        self.y_mean.copy_(y.mean(dim=0, keepdim=True))

    def predict_patch_features(self, tokens: torch.Tensor) -> torch.Tensor:
        """Return per-patch hidden features `[B, H*W, d_model]` right before `out_proj`."""
        if tokens.ndim != 4 or tuple(tokens.shape[1:]) != (self.n_channels, self.n_times, self.in_dim):
            raise ValueError(
                f"Expected tokens [B, {self.n_channels}, {self.n_times}, {self.in_dim}], got {tuple(tokens.shape)}"
            )
        b = len(tokens)
        z = (tokens.float() - self.x_mean) / self.x_scale
        if self.training and self.input_noise_std > 0.0:
            z = z + torch.randn_like(z) * self.input_noise_std
        mem = F.gelu(self.in_proj(self.in_drop(self.in_norm(z))))
        mem = (mem + self.ch_embed + self.time_embed).reshape(b, self.n_channels * self.n_times, self.d_model)

        # Signed spatial projection from all EEG tokens + per-patch independent low-rank readout
        q_signed = self.token_to_grid(mem.transpose(1, 2)).transpose(1, 2)  # [B, H*W, d_model]
        g = self.global_enc(mem.reshape(b, -1))                            # [B, d_model]
        q_patch = self.patch_up(
            F.gelu(self.global_to_patches(g).reshape(b, self.grid_size * self.grid_size, self.r_spatial))
        )
        q = q_signed + q_patch + self.spatial_queries + self.pos_2d

        for blk in self.blocks:
            q = blk(q, mem, self.grid_size, self.grid_size)

        return self.out_norm(q)

    def predict_delta(self, tokens: torch.Tensor) -> torch.Tensor:
        """Predict centered RAE spatial deviation [B, out_dim, H, W]."""
        b = len(tokens)
        out = self.out_proj(self.predict_patch_features(tokens))
        return out.transpose(1, 2).reshape(b, self.out_dim, self.grid_size, self.grid_size)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Predict full decoder-native RAE spatial latent [B, out_dim, H, W]."""
        return self.y_mean + self.predict_delta(tokens)


def spatial_latent_loss(
    delta_pred: torch.Tensor,
    delta_true: torch.Tensor,
    *,
    w_mse: float = 1.0,
    w_patch_cos: float = 0.5,
    w_nce: float = 0.25,
    nce_temp: float = 0.1,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Combined MSE + per-patch centered cosine + pooled InfoNCE contrastive loss."""
    loss_mse = F.mse_loss(delta_pred, delta_true)

    b, c, h, w = delta_pred.shape
    p = delta_pred.reshape(b, c, h * w).transpose(1, 2)
    t = delta_true.reshape(b, c, h * w).transpose(1, 2)
    patch_cos = F.cosine_similarity(p, t, dim=-1, eps=1e-8).mean()
    loss_cos = 1.0 - patch_cos

    if b >= 2 and w_nce > 0.0:
        gp = F.normalize(delta_pred.mean(dim=(-2, -1)), dim=-1, eps=1e-8)
        gt = F.normalize(delta_true.mean(dim=(-2, -1)), dim=-1, eps=1e-8)
        logits = (gp @ gt.T) / nce_temp
        labels = torch.arange(b, device=logits.device)
        loss_nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    else:
        loss_nce = delta_pred.new_zeros(())

    total = w_mse * loss_mse + w_patch_cos * loss_cos + w_nce * loss_nce
    return total, {
        "total": float(total.detach().item()),
        "mse": float(loss_mse.detach().item()),
        "patch_cos": float(patch_cos.detach().item()),
        "nce": float(loss_nce.detach().item()),
    }
