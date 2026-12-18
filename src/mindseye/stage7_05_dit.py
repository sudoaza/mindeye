"""Stage 7.05 — Official RAE DINOv2-Base DiT-DH-XL, Compatibility Verification & Dual-Head Utilities.

Provides:
1. Exact PyTorch port of `bytetriper/RAE` `stage2.models.DDT.DiTwDDTHead` (MIT License)
   with strict state-dict loading (`missing_keys == []`, `unexpected_keys == []`) for
   `nyu-visionx/RAE-collections` `DiTs/Dinov2/wReg_base/ImageNet256/DiTDH-XL/stage2_model.pt`.
2. Exact `Linear ICPlan` rectified-flow forward noising (`x_t = (1 - t) * x_data + t * eps`),
   dimension-shifted time schedule (`shift = sqrt(196608 / 4096) = sqrt(48)`), and
   unconditional (`y_null = 1000`) Euler ODE partial refinement for strength sweeps.
3. Exact compatibility verification between `RecoveryRAE("base")` (`nyu-visionx/RAE-dinov2-wReg-base-ViTXL-n08`)
   and `nyu-visionx/RAE-collections` (`wReg_base` `stat.pt`, `Dinov2withNorm`, `ViTXL_n08`).
4. Generic multi-layer DINOv2 bank extractor supporting `dinov2-large` (no-reg),
   `dinov2-with-registers-base`, and `dinov2-with-registers-small` under controlled
   (`rae_bicubic_224`) or historical (`meta_resize256_crop224`) preprocessing.
5. `SharedAttentiveDualHead` (shared 1-query 8-head `AttentivePool` with independent
   `ClipLoss` retrieval head + `CanonicalDINOLoss` regression head) and unified
   standardized + native-centered retrieval/geometry metrics (including effective rank).
"""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors_pt
from timm.models.vision_transformer import Mlp, PatchEmbed

from mindseye.cache import atomic_path, sha256_file, write_json
from mindseye.stage5_eval import _ranks_from_scores, _score_matrix
from mindseye.stage5_ubm import AttentivePool
from mindseye.stage7_targets import (
    _load_rgb_batch,
    decompose_dino_patches,
    pool_spatial_residuals,
)

RAE_COLLECTIONS_REPO = "nyu-visionx/RAE-collections"
RAE_DIT_BASE_XL_SUBPATH = "DiTs/Dinov2/wReg_base/ImageNet256/DiTDH-XL/stage2_model.pt"
RAE_BASE_STAT_SUBPATH = "stats/dinov2/wReg_base/imagenet1k/stat.pt"
RAE_BASE_DECODER_SUBPATH = "decoders/dinov2/wReg_base/ViTXL_n08/model.pt"

RAE_BASE_LATENT_SIZE: tuple[int, int, int] = (768, 16, 16)
RAE_BASE_NUM_CLASSES = 1000
RAE_BASE_NULL_CLASS = 1000
RAE_BASE_SHIFT_DIM = 768 * 16 * 16  # 196608
RAE_BASE_SHIFT_BASE = 4096
RAE_BASE_TIME_DIST_SHIFT = math.sqrt(RAE_BASE_SHIFT_DIM / RAE_BASE_SHIFT_BASE)  # sqrt(48) ~= 6.9282
RAE_BASE_DEFAULT_NUM_STEPS = 50
RAE_STAT_EPS = 1e-5


# ---------------------------------------------------------------------------
# 1. Official bytetriper/RAE DiTwDDTHead architecture (MIT License)
# ---------------------------------------------------------------------------


def _broadcat(tensors: Sequence[torch.Tensor], dim: int = -1) -> torch.Tensor:
    num_tensors = len(tensors)
    shape_lens = {len(t.shape) for t in tensors}
    assert len(shape_lens) == 1, "tensors must all have the same number of dimensions"
    shape_len = next(iter(shape_lens))
    dim = (dim + shape_len) if dim < 0 else dim
    dims = list(zip(*[list(t.shape) for t in tensors]))
    expandable_dims = [(i, val) for i, val in enumerate(dims) if i != dim]
    assert all(len(set(t[1])) <= 2 for t in expandable_dims), "invalid broadcastable concat"
    max_dims = [(t[0], max(t[1])) for t in expandable_dims]
    expanded_dims = [(t[0], (t[1],) * num_tensors) for t in max_dims]
    expanded_dims.insert(dim, (dim, dims[dim]))
    expandable_shapes = list(zip(*[t[1] for t in expanded_dims]))
    tensors_exp = [t[0].expand(*t[1]) for t in zip(tensors, expandable_shapes)]
    return torch.cat(tensors_exp, dim=dim)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x = rearrange(x, "... (d r) -> ... d r", r=2)
    x1, x2 = x.unbind(dim=-1)
    x = torch.stack((-x2, x1), dim=-1)
    return rearrange(x, "... d r -> ... (d r)")


def get_1d_sincos_pos_embed_from_grid(embed_dim: int, pos: np.ndarray) -> np.ndarray:
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / (10000.0**omega)
    pos_flat = pos.reshape(-1)
    out = np.einsum("m,d->md", pos_flat, omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def get_2d_sincos_pos_embed_from_grid(embed_dim: int, grid: np.ndarray) -> np.ndarray:
    assert embed_dim % 2 == 0
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])
    return np.concatenate([emb_h, emb_w], axis=1)


def get_2d_sincos_pos_embed(
    embed_dim: int, grid_size: int, cls_token: bool = False, extra_tokens: int = 0
) -> np.ndarray:
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # w goes first (official bytetriper/RAE)
    grid_arr = np.stack(grid, axis=0).reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid_arr)
    if cls_token and extra_tokens > 0:
        pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
    return pos_embed


class VisionRotaryEmbeddingFast(nn.Module):
    def __init__(
        self,
        dim: int,
        pt_seq_len: int = 16,
        ft_seq_len: int | None = None,
        theta: float = 10000.0,
    ) -> None:
        super().__init__()
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
        if ft_seq_len is None:
            ft_seq_len = pt_seq_len
        t = torch.arange(ft_seq_len) / ft_seq_len * pt_seq_len
        freqs = torch.einsum("..., f -> ... f", t, freqs)
        freqs = repeat(freqs, "... n -> ... (n r)", r=2)
        freqs = _broadcat((freqs[:, None, :], freqs[None, :, :]), dim=-1)
        self.register_buffer("freqs_cos", freqs.cos().view(-1, freqs.shape[-1]))
        self.register_buffer("freqs_sin", freqs.sin().view(-1, freqs.shape[-1]))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        _, _, lt, _ = t.shape
        seq_len, _ = self.freqs_cos.shape
        rep = lt // seq_len
        freqs_cos, freqs_sin = self.freqs_cos, self.freqs_sin
        if rep != 1:
            freqs_cos = freqs_cos.repeat_interleave(rep, dim=0)
            freqs_sin = freqs_sin.repeat_interleave(rep, dim=0)
        return t * freqs_cos + _rotate_half(t) * freqs_sin


class SwiGLUFFN(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int | None = None,
        out_features: int | None = None,
        bias: bool = True,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.w12 = nn.Linear(in_features, 2 * hidden_features, bias=bias)
        self.w3 = nn.Linear(hidden_features, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return out.type_as(x) * self.weight


class NormAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        fused_attn: bool = True,
        use_rmsnorm: bool = False,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.fused_attn = fused_attn
        norm_layer = RMSNorm if use_rmsnorm else nn.LayerNorm
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor, rope: VisionRotaryEmbeddingFast | None = None) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        if rope is not None:
            q = rope(q)
            k = rope(k)
        if self.fused_attn:
            q = q.to(v.dtype)
            k = k.to(v.dtype)
            x = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.attn_drop.p if self.training else 0.0
            )
        else:
            attn = (q * self.scale) @ k.transpose(-2, -1)
            attn = self.attn_drop(attn.softmax(dim=-1))
            x = attn @ v
        x = x.transpose(1, 2).reshape(b, n, c)
        return self.proj_drop(self.proj(x))


class GaussianFourierEmbedding(nn.Module):
    def __init__(self, hidden_size: int, embedding_size: int = 256, scale: float = 1.0) -> None:
        super().__init__()
        self.embedding_size = embedding_size
        self.scale = scale
        self.W = nn.Parameter(torch.normal(0.0, scale, (embedding_size,)), requires_grad=False)
        self.mlp = nn.Sequential(
            nn.Linear(embedding_size * 2, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            proj = t[:, None] * self.W[None, :] * (2.0 * math.pi)
        t_embed = torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)
        return self.mlp(t_embed)


class LabelEmbedder(nn.Module):
    def __init__(self, num_classes: int, hidden_size: int, dropout_prob: float) -> None:
        super().__init__()
        use_cfg_embedding = dropout_prob > 0
        self.embedding_table = nn.Embedding(num_classes + int(use_cfg_embedding), hidden_size)
        self.num_classes = num_classes
        self.dropout_prob = dropout_prob

    def token_drop(
        self, labels: torch.Tensor, force_drop_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        if force_drop_ids is None:
            drop_ids = torch.rand(labels.shape[0], device=labels.device) < self.dropout_prob
        else:
            drop_ids = force_drop_ids == 1
        return torch.where(drop_ids, self.num_classes, labels)

    def forward(
        self, labels: torch.Tensor, train: bool, force_drop_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        if (train and self.dropout_prob > 0) or (force_drop_ids is not None):
            labels = self.token_drop(labels, force_drop_ids)
        return self.embedding_table(labels)


def _ddt_modulate(x: torch.Tensor, shift: torch.Tensor | None, scale: torch.Tensor) -> torch.Tensor:
    _, lx, _ = x.shape
    _, l_c, _ = scale.shape
    if lx % l_c != 0:
        raise ValueError(f"L_x ({lx}) not divisible by L ({l_c})")
    rep = lx // l_c
    if rep != 1:
        scale = scale.repeat_interleave(rep, dim=1)
        if shift is not None:
            shift = shift.repeat_interleave(rep, dim=1)
    if shift is None:
        return x * (1.0 + scale)
    return x * (1.0 + scale) + shift


def _ddt_gate(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    _, lx, _ = x.shape
    _, l_c, _ = gate.shape
    if lx % l_c != 0:
        raise ValueError(f"L_x ({lx}) not divisible by L ({l_c})")
    rep = lx // l_c
    if rep != 1:
        gate = gate.repeat_interleave(rep, dim=1)
    return x * gate


class LightningDDTBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        use_qknorm: bool = False,
        use_swiglu: bool = True,
        use_rmsnorm: bool = True,
        wo_shift: bool = False,
    ) -> None:
        super().__init__()
        if use_rmsnorm:
            self.norm1: nn.Module = RMSNorm(hidden_size)
            self.norm2: nn.Module = RMSNorm(hidden_size)
        else:
            self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
            self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

        self.attn = NormAttention(
            hidden_size,
            num_heads=num_heads,
            qkv_bias=True,
            qk_norm=use_qknorm,
            use_rmsnorm=use_rmsnorm,
        )
        mlp_hidden = int(hidden_size * mlp_ratio)
        if use_swiglu:
            self.mlp: nn.Module = SwiGLUFFN(hidden_size, int(2 / 3 * mlp_hidden))
        else:
            self.mlp = Mlp(
                in_features=hidden_size,
                hidden_features=mlp_hidden,
                act_layer=lambda: nn.GELU(approximate="tanh"),
                drop=0.0,
            )
        self.wo_shift = wo_shift
        out_mult = 4 if wo_shift else 6
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, out_mult * hidden_size, bias=True),
        )

    def forward(
        self, x: torch.Tensor, c: torch.Tensor, feat_rope: VisionRotaryEmbeddingFast | None = None
    ) -> torch.Tensor:
        if c.ndim < x.ndim:
            c = c.unsqueeze(1)
        if self.wo_shift:
            scale_msa, gate_msa, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(4, dim=-1)
            shift_msa = shift_mlp = None
        else:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                self.adaLN_modulation(c).chunk(6, dim=-1)
            )
        x = x + _ddt_gate(
            self.attn(_ddt_modulate(self.norm1(x), shift_msa, scale_msa), rope=feat_rope),
            gate_msa,
        )
        x = x + _ddt_gate(
            self.mlp(_ddt_modulate(self.norm2(x), shift_mlp, scale_mlp)),
            gate_mlp,
        )
        return x


class DDTFinalLayer(nn.Module):
    def __init__(
        self, hidden_size: int, patch_size: int, out_channels: int, use_rmsnorm: bool = False
    ) -> None:
        super().__init__()
        self.norm_final: nn.Module = (
            RMSNorm(hidden_size)
            if use_rmsnorm
            else nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        )
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        if c.ndim < x.ndim:
            c = c.unsqueeze(1)
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        return self.linear(_ddt_modulate(self.norm_final(x), shift, scale))


class DiTwDDTHead(nn.Module):
    """Exact port of `bytetriper/RAE` `stage2.models.DDT.DiTwDDTHead`."""

    def __init__(
        self,
        input_size: int = 16,
        patch_size: int | list[int] = 1,
        in_channels: int = 768,
        hidden_size: Sequence[int] = (1152, 2048),
        depth: Sequence[int] = (28, 2),
        num_heads: int | Sequence[int] = (16, 16),
        mlp_ratio: float = 4.0,
        class_dropout_prob: float = 0.1,
        num_classes: int = 1000,
        use_qknorm: bool = False,
        use_swiglu: bool = True,
        use_rope: bool = True,
        use_rmsnorm: bool = True,
        wo_shift: bool = False,
        use_pos_embed: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(in_channels)
        self.encoder_hidden_size = int(hidden_size[0])
        self.decoder_hidden_size = int(hidden_size[1])
        self.num_heads = (
            [int(num_heads), int(num_heads)] if isinstance(num_heads, int) else [int(h) for h in num_heads]
        )
        self.num_encoder_blocks = int(depth[0])
        self.num_decoder_blocks = int(depth[1])
        self.num_blocks = self.num_encoder_blocks + self.num_decoder_blocks
        self.use_rope = bool(use_rope)

        p_list = [int(patch_size), int(patch_size)] if isinstance(patch_size, (int, float)) else [int(p) for p in patch_size]
        assert len(p_list) == 2
        self.patch_size = p_list
        self.s_patch_size, self.x_patch_size = p_list
        self.s_channel_per_token = self.in_channels * self.s_patch_size * self.s_patch_size
        self.x_channel_per_token = self.in_channels * self.x_patch_size * self.x_patch_size

        self.x_embedder = PatchEmbed(
            input_size, self.x_patch_size, self.x_channel_per_token, self.decoder_hidden_size, bias=True
        )
        self.s_embedder = PatchEmbed(
            input_size, self.s_patch_size, self.s_channel_per_token, self.encoder_hidden_size, bias=True
        )
        self.s_projector = (
            nn.Linear(self.encoder_hidden_size, self.decoder_hidden_size)
            if self.encoder_hidden_size != self.decoder_hidden_size
            else nn.Identity()
        )
        self.t_embedder = GaussianFourierEmbedding(self.encoder_hidden_size)
        self.y_embedder = LabelEmbedder(num_classes, self.encoder_hidden_size, class_dropout_prob)
        self.final_layer = DDTFinalLayer(
            self.decoder_hidden_size, 1, self.x_channel_per_token, use_rmsnorm=use_rmsnorm
        )

        self.use_pos_embed = bool(use_pos_embed)
        self.x_pos_embed = None
        if self.use_pos_embed:
            num_patches = int(self.s_embedder.num_patches)
            self.pos_embed = nn.Parameter(
                torch.zeros(1, num_patches, self.encoder_hidden_size), requires_grad=False
            )
            pos_embed_np = get_2d_sincos_pos_embed(
                self.encoder_hidden_size, int(round(math.sqrt(num_patches)))
            )
            self.pos_embed.data.copy_(torch.from_numpy(pos_embed_np).float().unsqueeze(0))

        enc_num_heads, dec_num_heads = self.num_heads
        if self.use_rope:
            self.enc_feat_rope: VisionRotaryEmbeddingFast | None = VisionRotaryEmbeddingFast(
                dim=self.encoder_hidden_size // enc_num_heads // 2,
                pt_seq_len=int(round(math.sqrt(self.s_embedder.num_patches))),
            )
            self.dec_feat_rope: VisionRotaryEmbeddingFast | None = VisionRotaryEmbeddingFast(
                dim=self.decoder_hidden_size // dec_num_heads // 2,
                pt_seq_len=int(round(math.sqrt(self.x_embedder.num_patches))),
            )
        else:
            self.enc_feat_rope = None
            self.dec_feat_rope = None

        self.blocks = nn.ModuleList(
            [
                LightningDDTBlock(
                    self.encoder_hidden_size if i < self.num_encoder_blocks else self.decoder_hidden_size,
                    enc_num_heads if i < self.num_encoder_blocks else dec_num_heads,
                    mlp_ratio=mlp_ratio,
                    use_qknorm=use_qknorm,
                    use_rmsnorm=use_rmsnorm,
                    use_swiglu=use_swiglu,
                    wo_shift=wo_shift,
                )
                for i in range(self.num_blocks)
            ]
        )

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        c = self.x_channel_per_token
        p = int(self.x_embedder.patch_size[0])
        h = w = int(round(math.sqrt(x.shape[1])))
        assert h * w == x.shape[1]
        x = x.reshape(x.shape[0], h, w, p, p, c)
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(x.shape[0], c, h * p, w * p)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor,
        s: torch.Tensor | None = None,
    ) -> torch.Tensor:
        t_emb = self.t_embedder(t)
        y_emb = self.y_embedder(y, self.training)
        c = F.silu(t_emb + y_emb)
        if s is None:
            s = self.s_embedder(x)
            if self.use_pos_embed:
                s = s + self.pos_embed
            for i in range(self.num_encoder_blocks):
                s = self.blocks[i](s, c, feat_rope=self.enc_feat_rope)
            t_bc = t_emb.unsqueeze(1).expand(-1, s.shape[1], -1)
            s = F.silu(t_bc + s)
        s = self.s_projector(s)
        x_tok = self.x_embedder(x)
        if self.use_pos_embed and self.x_pos_embed is not None:
            x_tok = x_tok + self.x_pos_embed
        for i in range(self.num_encoder_blocks, self.num_blocks):
            x_tok = self.blocks[i](x_tok, s, feat_rope=self.dec_feat_rope)
        x_tok = self.final_layer(x_tok, s)
        return self.unpatchify(x_tok)


def build_official_rae_dit_dh_xl_base() -> DiTwDDTHead:
    """Instantiate exact `DiTDHXL-DINOv2-B` from `bytetriper/RAE`."""
    return DiTwDDTHead(
        input_size=16,
        patch_size=1,
        in_channels=768,
        hidden_size=(1152, 2048),
        depth=(28, 2),
        num_heads=(16, 16),
        mlp_ratio=4.0,
        class_dropout_prob=0.1,
        num_classes=RAE_BASE_NUM_CLASSES,
        use_qknorm=False,
        use_swiglu=True,
        use_rope=True,
        use_rmsnorm=True,
        wo_shift=False,
        use_pos_embed=True,
    )


# ---------------------------------------------------------------------------
# 2. Linear ICPlan Rectified-Flow Partial Refinement (Exact Official Schedule)
# ---------------------------------------------------------------------------


def apply_time_dist_shift(
    t_unshifted: torch.Tensor, shift: float = RAE_BASE_TIME_DIST_SHIFT
) -> torch.Tensor:
    """Official RAE dimension-shifted time mapping: `shift * t / (1 + (shift - 1) * t)`."""
    if shift < 1.0:
        raise ValueError(f"time_dist_shift must be >= 1.0, got {shift}")
    return (shift * t_unshifted) / (1.0 + (shift - 1.0) * t_unshifted)


def build_partial_refinement_t_grid(
    strength: float,
    *,
    num_full_steps: int = RAE_BASE_DEFAULT_NUM_STEPS,
    time_dist_shift: float = RAE_BASE_TIME_DIST_SHIFT,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Construct the shifted reverse-ODE time grid from schedule fraction `strength` down to `0.0`.

    Matches `bytetriper/RAE`'s `ode` integrator (`t = 1 - linspace(0, 1, num_steps)` then shift):
      - `strength = 0.0` -> empty / identity (no noising, 0 ODE steps).
      - `strength = s in (0, 1]` -> `t_unshifted` linearly spaced from `s` down to `0.0` with
        step size matching the full `num_full_steps` schedule (`n_sub = max(2, round(num_full_steps * s) + 1)`),
        mapped through `apply_time_dist_shift`.
    """
    s = float(strength)
    if not (0.0 <= s <= 1.0):
        raise ValueError(f"strength must be in [0, 1], got {s}")
    if s == 0.0:
        return torch.zeros((1,), device=device, dtype=dtype)
    n_sub = max(2, int(round(int(num_full_steps) * s)) + 1)
    t_unshifted = torch.linspace(s, 0.0, n_sub, device=device, dtype=dtype)
    return apply_time_dist_shift(t_unshifted, shift=float(time_dist_shift))


def icplan_forward_noise(
    z_clean_norm: torch.Tensor,
    t_start: float | torch.Tensor,
    eps: torch.Tensor,
) -> torch.Tensor:
    """Exact `ICPlan.compute_xt`: `x_t = (1 - t) * x_data + t * eps` (`t=0` data, `t=1` noise)."""
    if isinstance(t_start, torch.Tensor):
        t = t_start.to(device=z_clean_norm.device, dtype=z_clean_norm.dtype)
        while t.ndim < z_clean_norm.ndim:
            t = t.unsqueeze(-1)
    else:
        t = float(t_start)
    return (1.0 - t) * z_clean_norm + t * eps.to(device=z_clean_norm.device, dtype=z_clean_norm.dtype)


@torch.inference_mode()
def refine_latent_with_rae_dit(
    dit_model: nn.Module,
    z_norm: torch.Tensor,
    *,
    strength: float,
    seed: int = 20260705,
    num_full_steps: int = RAE_BASE_DEFAULT_NUM_STEPS,
    time_dist_shift: float = RAE_BASE_TIME_DIST_SHIFT,
    null_class_id: int = RAE_BASE_NULL_CLASS,
    batch_size: int = 16,
    use_bf16: bool = True,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Refine normalized Base RAE latent `[N, 768, 16, 16]` via unconditional DiT Euler ODE.

    Strictly unconditional (`y = null_class_id = 1000`); deterministic paired noise drawn on CPU
    so every regime at a given `(strength, seed)` receives the exact same per-image Gaussian noise.
    """
    s = float(strength)
    if z_norm.ndim != 4:
        raise ValueError(f"Expected 4D [N, C, H, W] latent, got {tuple(z_norm.shape)}")
    n = int(z_norm.shape[0])
    dev = next(dit_model.parameters()).device

    if s == 0.0:
        return z_norm.detach().float().cpu().clone(), {
            "strength": 0.0,
            "t_start_shifted": 0.0,
            "n_ode_steps": 0,
            "elapsed_sec": 0.0,
            "ms_per_image": 0.0,
        }

    t_grid = build_partial_refinement_t_grid(
        s, num_full_steps=num_full_steps, time_dist_shift=time_dist_shift, device=dev, dtype=torch.float32
    )
    t_start = float(t_grid[0].item())
    n_steps = int(len(t_grid) - 1)

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    eps_all = torch.randn(z_norm.shape, generator=gen, dtype=torch.float32)

    dit_model.eval()
    outs: list[torch.Tensor] = []
    amp_enabled = bool(use_bf16 and dev.type == "cuda")
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    for start in range(0, n, int(batch_size)):
        end = min(start + int(batch_size), n)
        zb = z_norm[start:end].to(device=dev, dtype=torch.float32)
        eb = eps_all[start:end].to(device=dev, dtype=torch.float32)
        x = icplan_forward_noise(zb, t_start, eb)
        y_null = torch.full((end - start,), int(null_class_id), dtype=torch.long, device=dev)

        for step_idx in range(n_steps):
            t_curr = t_grid[step_idx]
            t_next = t_grid[step_idx + 1]
            dt = t_next - t_curr  # negative (integrating from t_start down to 0.0)
            t_vec = torch.full((end - start,), float(t_curr.item()), device=dev, dtype=torch.float32)
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                vel = dit_model(x, t_vec, y_null)
            x = x + dt * vel.float()
        outs.append(x.detach().float().cpu())

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = time.perf_counter() - t0
    refined = torch.cat(outs, dim=0)
    return refined, {
        "strength": s,
        "t_start_shifted": t_start,
        "t_end_shifted": float(t_grid[-1].item()),
        "n_ode_steps": n_steps,
        "elapsed_sec": float(elapsed),
        "ms_per_image": float(1000.0 * elapsed / max(1, n)),
    }


# ---------------------------------------------------------------------------
# 3. Pinned Checkpoint Loader & Compatibility Verifier (Part C)
# ---------------------------------------------------------------------------


def _extract_dit_state_dict(raw_ckpt: Any) -> tuple[dict[str, torch.Tensor], str]:
    """Unpack official RAE DiT checkpoint (`ema` preferred over `model` or flat state_dict)."""
    if not isinstance(raw_ckpt, Mapping):
        raise TypeError(f"Expected dict checkpoint, got {type(raw_ckpt)}")
    if "ema" in raw_ckpt and isinstance(raw_ckpt["ema"], Mapping):
        sd = dict(raw_ckpt["ema"])
        source = "ema"
    elif "model" in raw_ckpt and isinstance(raw_ckpt["model"], Mapping):
        sd = dict(raw_ckpt["model"])
        source = "model"
    else:
        sd = dict(raw_ckpt)
        source = "flat"
    # Strip optional DDP `module.` prefix if present
    cleaned = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    return cleaned, source


def load_rae_base_dit_and_stats(
    cache_dir: Path,
    *,
    device: str | torch.device = "cuda",
    dit_subpath: str = RAE_DIT_BASE_XL_SUBPATH,
    stat_subpath: str = RAE_BASE_STAT_SUBPATH,
    repo_id: str = RAE_COLLECTIONS_REPO,
    revision: str | None = None,
) -> tuple[DiTwDDTHead, dict[str, torch.Tensor], dict[str, Any]]:
    """Download, pin, strictly verify, and load official Base RAE DiT-DH-XL + ImageNet `stat.pt`."""
    from huggingface_hub import HfApi, hf_hub_download

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)

    resolved_rev = revision
    if not resolved_rev:
        try:
            info = HfApi().model_info(repo_id)
            if info.sha:
                resolved_rev = str(info.sha)
        except Exception:
            resolved_rev = None

    dl_kwargs: dict[str, Any] = {"repo_id": repo_id, "local_dir": str(cache_dir)}
    if resolved_rev:
        dl_kwargs["revision"] = resolved_rev

    dit_path = Path(hf_hub_download(filename=dit_subpath, **dl_kwargs))
    stat_path = Path(hf_hub_download(filename=stat_subpath, **dl_kwargs))

    dit_sha = sha256_file(dit_path)
    stat_sha = sha256_file(stat_path)

    raw_ckpt = torch.load(dit_path, map_location="cpu", weights_only=False)
    sd, sd_source = _extract_dit_state_dict(raw_ckpt)
    del raw_ckpt

    dit = build_official_rae_dit_dh_xl_base()
    load_info = dit.load_state_dict(sd, strict=True)
    if load_info.missing_keys or load_info.unexpected_keys:
        raise RuntimeError(
            f"Strict DiT load mismatch: missing={load_info.missing_keys}, unexpected={load_info.unexpected_keys}"
        )
    dit = dit.to(dev).eval()
    for p in dit.parameters():
        p.requires_grad_(False)

    stat_raw = torch.load(stat_path, map_location="cpu", weights_only=False)
    if not isinstance(stat_raw, Mapping) or "var" not in stat_raw:
        raise RuntimeError(f"Unexpected stat.pt structure: keys={list(stat_raw.keys()) if isinstance(stat_raw, Mapping) else type(stat_raw)}")
    stat_var = torch.as_tensor(stat_raw["var"], dtype=torch.float32)
    if stat_raw.get("mean") is None:
        stat_mean = torch.zeros_like(stat_var, dtype=torch.float32)
    else:
        stat_mean = torch.as_tensor(stat_raw["mean"], dtype=torch.float32)
    if stat_mean.ndim == 3:
        stat_mean = stat_mean.unsqueeze(0)
    if stat_var.ndim == 3:
        stat_var = stat_var.unsqueeze(0)

    n_params = int(sum(p.numel() for p in dit.parameters()))
    meta = {
        "repo_id": repo_id,
        "revision": resolved_rev or "unresolved",
        "dit_subpath": dit_subpath,
        "dit_local_path": str(dit_path),
        "dit_sha256": dit_sha,
        "dit_state_dict_source": sd_source,
        "dit_num_params": n_params,
        "stat_subpath": stat_subpath,
        "stat_local_path": str(stat_path),
        "stat_sha256": stat_sha,
        "stat_mean_shape": list(stat_mean.shape),
        "stat_var_shape": list(stat_var.shape),
        "stat_mean_abs_mean": float(stat_mean.abs().mean().item()),
        "stat_std_mean": float(torch.sqrt(stat_var + RAE_STAT_EPS).mean().item()),
        "time_dist_shift": float(RAE_BASE_TIME_DIST_SHIFT),
        "null_class_id": int(RAE_BASE_NULL_CLASS),
        "path_type": "Linear_ICPlan",
        "prediction": "velocity",
        "strict_load_passed": True,
    }
    return dit, {"mean": stat_mean, "var": stat_var}, meta


@torch.inference_mode()
def verify_base_rae_dit_compatibility(
    rae_base: Any,
    stat_dict: Mapping[str, torch.Tensor],
    sample_rgb: torch.Tensor,
    *,
    device: str | torch.device = "cuda",
) -> dict[str, Any]:
    """Verify exact latent normalization parity between `RecoveryRAE("base")` and `stat.pt`.

    Compares:
      - `z_rae = rae_base._encode_rgb(sample_rgb)` (from pinned diffusers `AutoencoderRAE`)
      - `z_raw` = unnormalized output of `rae_base.model.encoder` (Dinov2withNorm patches `[B, 768, 16, 16]`)
      - `z_stat_norm = (z_raw - stat_mean) / sqrt(stat_var + 1e-5)`
    Determines definitively whether `RecoveryRAE("base").encode()` already returns DiT-normalized
    latents (`rae_already_normalized = True`) or unnormalized latents (`False`).
    """
    dev = torch.device(device)
    rae_base.load()
    inner = rae_base.model
    rgb = sample_rgb.to(device=dev, dtype=torch.float32)

    z_rae = rae_base._encode_rgb(rgb).float()  # [B, 768, 16, 16]
    # Check internal AutoencoderRAE normalization buffers if exposed
    has_latents_mean = getattr(inner, "latents_mean", None) is not None
    has_latents_var = getattr(inner, "latents_var", None) is not None or getattr(inner, "latents_std", None) is not None

    # Compute raw encoder patches directly using official Dinov2withNorm bicubic 224 + ImageNet norm
    x_224 = F.interpolate(rgb, size=(224, 224), mode="bicubic", align_corners=False)
    enc_mean = getattr(inner, "encoder_mean", None)
    enc_std = getattr(inner, "encoder_std", None)
    if enc_mean is None:
        enc_mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    else:
        enc_mean = enc_mean.to(device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    if enc_std is None:
        enc_std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    else:
        enc_std = enc_std.to(device=dev, dtype=torch.float32).view(1, 3, 1, 1)

    x_norm = (x_224 - enc_mean) / enc_std
    enc_out = inner.encoder(pixel_values=x_norm.to(dtype=next(inner.encoder.parameters()).dtype))
    patches_raw = enc_out.last_hidden_state[:, 5:, :].float()  # strip 1 CLS + 4 registers
    b, n_p, d = patches_raw.shape
    z_raw = patches_raw.transpose(1, 2).contiguous().view(b, d, 16, 16)

    stat_mean = stat_dict["mean"].to(device=dev, dtype=torch.float32)
    stat_var = stat_dict["var"].to(device=dev, dtype=torch.float32)
    stat_std = torch.sqrt(stat_var + RAE_STAT_EPS)
    z_stat_norm = (z_raw - stat_mean) / stat_std

    diff_vs_norm = float((z_rae - z_stat_norm).abs().max().item())
    mean_diff_vs_norm = float((z_rae - z_stat_norm).abs().mean().item())
    cos_vs_norm = float(F.cosine_similarity(z_rae.flatten(1), z_stat_norm.flatten(1), dim=1).mean().item())

    diff_vs_raw = float((z_rae - z_raw).abs().max().item())
    mean_diff_vs_raw = float((z_rae - z_raw).abs().mean().item())
    cos_vs_raw = float(F.cosine_similarity(z_rae.flatten(1), z_raw.flatten(1), dim=1).mean().item())

    rae_already_normalized = mean_diff_vs_norm < mean_diff_vs_raw
    # Round-trip decode sanity check
    rec_from_rae = rae_base.decode_raw(z_rae).float().clamp(0.0, 1.0)
    rgb_256 = F.interpolate(rgb, size=(256, 256), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
    rec_mae = float((rec_from_rae - rgb_256).abs().mean().item())

    ln = getattr(inner.encoder, "layernorm", None)
    ln_affine = bool(getattr(ln, "elementwise_affine", True)) if ln is not None else None

    return {
        "rae_model_id": getattr(rae_base, "model_id", "unknown"),
        "rae_revision": getattr(rae_base, "revision", "unknown"),
        "encoder_layernorm_elementwise_affine": ln_affine,
        "has_internal_latents_mean": has_latents_mean,
        "has_internal_latents_var": has_latents_var,
        "z_rae_shape": list(z_rae.shape),
        "z_rae_mean": float(z_rae.mean().item()),
        "z_rae_std": float(z_rae.std().item()),
        "z_raw_mean": float(z_raw.mean().item()),
        "z_raw_std": float(z_raw.std().item()),
        "z_stat_norm_mean": float(z_stat_norm.mean().item()),
        "z_stat_norm_std": float(z_stat_norm.std().item()),
        "max_abs_diff_rae_vs_stat_norm": diff_vs_norm,
        "mean_abs_diff_rae_vs_stat_norm": mean_diff_vs_norm,
        "cosine_rae_vs_stat_norm": cos_vs_norm,
        "max_abs_diff_rae_vs_raw": diff_vs_raw,
        "mean_abs_diff_rae_vs_raw": mean_diff_vs_raw,
        "cosine_rae_vs_raw": cos_vs_raw,
        "rae_already_dit_normalized": bool(rae_already_normalized),
        "roundtrip_decode_mae": rec_mae,
    }


def to_dit_normalized_latent(
    z_rae: torch.Tensor,
    stat_dict: Mapping[str, torch.Tensor],
    *,
    rae_already_normalized: bool,
) -> torch.Tensor:
    """Convert `RecoveryRAE("base")` latent into exact DiT-DH-XL normalized coordinates."""
    if rae_already_normalized:
        return z_rae.float()
    mu = stat_dict["mean"].to(device=z_rae.device, dtype=torch.float32)
    std = torch.sqrt(stat_dict["var"].to(device=z_rae.device, dtype=torch.float32) + RAE_STAT_EPS)
    return (z_rae.float() - mu) / std


def from_dit_normalized_latent(
    z_dit: torch.Tensor,
    stat_dict: Mapping[str, torch.Tensor],
    *,
    rae_already_normalized: bool,
) -> torch.Tensor:
    """Convert DiT-DH-XL output back into `RecoveryRAE("base").decode_raw()` input coordinates."""
    if rae_already_normalized:
        return z_dit.float()
    mu = stat_dict["mean"].to(device=z_dit.device, dtype=torch.float32)
    std = torch.sqrt(stat_dict["var"].to(device=z_dit.device, dtype=torch.float32) + RAE_STAT_EPS)
    return z_dit.float() * std + mu


# ---------------------------------------------------------------------------
# 4. Generic Multi-Layer DINOv2 Bank Extractor (Part B)
# ---------------------------------------------------------------------------


def _preprocess_batch_for_dino(
    rgb: torch.Tensor,
    *,
    preprocess_mode: str,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    """Preprocess `[B, 3, H, W]` float `[0, 1]` images cleanly without PIL round-trips.

    Modes:
      - `rae_bicubic_224`: exact RAE native transform (direct bicubic resize to 224x224, ImageNet norm).
      - `meta_resize256_crop224`: exact `AutoImageProcessor("facebook/dinov2-large")` transform
        (bicubic resize shortest edge to 256 -> center crop 224x224 -> ImageNet norm).
    """
    if preprocess_mode == "rae_bicubic_224":
        x = F.interpolate(rgb, size=(224, 224), mode="bicubic", align_corners=False)
    elif preprocess_mode == "meta_resize256_crop224":
        _, _, h, w = rgb.shape
        if h <= w:
            new_h, new_w = 256, int(round(w * (256.0 / h)))
        else:
            new_h, new_w = int(round(h * (256.0 / w))), 256
        x = F.interpolate(rgb, size=(new_h, new_w), mode="bicubic", align_corners=False)
        top = (new_h - 224) // 2
        left = (new_w - 224) // 2
        x = x[:, :, top : top + 224, left : left + 224]
    else:
        raise ValueError(f"Unknown preprocess_mode={preprocess_mode!r}")
    return (x - mean.to(device=x.device, dtype=x.dtype)) / std.to(device=x.device, dtype=x.dtype)


@torch.inference_mode()
def extract_and_cache_generic_dino_bank(
    *,
    bank_name: str,
    encoder: nn.Module,
    image_ids: Sequence[str],
    image_paths: Mapping[str, str | Path],
    train_fit_image_ids: Sequence[str],
    layers: Sequence[int],
    num_special_tokens: int,
    preprocess_mode: str,
    cache_dir: Path,
    store_spatial_4x4: bool = False,
    store_native_16x16_last: bool = False,
    device: str | torch.device = "cuda",
    batch_size: int = 64,
    rae_base_for_native: Any = None,
) -> Path:
    """Extract and atomically cache multi-layer DINO global (+ optional 4x4 / native) features.

    Stores per layer:
      - `global_mean_all`: `[N, D]` mean over ALL tokens (CLS + registers + patches) — historical Meta formula
      - `global_patch_delta`: `[N, D]` train_fit-centered patch mean (`decompose_dino_patches`)
      - `train_position_mean`: `[256, D]` train_fit mean per spatial patch
      - optional `spatial_4x4`: `[N, 16, D]` fp16 zero-mean spatial residuals
      - optional `native_16x16` (only when `store_native_16x16_last=True` and `rae_base_for_native` given):
        exact `RecoveryRAE("base")._encode_rgb()` latents `[N, 768, 16, 16]` fp16 on disk!
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / f"{bank_name}_manifest.json"
    ordered_ids = [str(i) for i in image_ids]
    train_set = set(str(i) for i in train_fit_image_ids)
    train_indices = [idx for idx, iid in enumerate(ordered_ids) if iid in train_set]
    layer_list = sorted(set(int(l) for l in layers))

    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            existing.get("bank_name") == bank_name
            and existing.get("preprocess_mode") == preprocess_mode
            and existing.get("layers") == layer_list
            and existing.get("image_ids") == ordered_ids
            and bool(existing.get("store_spatial_4x4")) == bool(store_spatial_4x4)
            and bool(existing.get("store_native_16x16_last")) == bool(store_native_16x16_last)
            and all((cache_dir / f"{bank_name}_L{l:02d}.safetensors").is_file() for l in layer_list)
        ):
            print(f"[S7.05:Bank] Reusing verified cached bank {bank_name} ({len(ordered_ids)} imgs)", flush=True)
            return manifest_path

    dev = torch.device(device)
    encoder.eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    enc_dtype = next(encoder.parameters()).dtype
    n_imgs = len(ordered_ids)
    hidden_dim = int(encoder.config.hidden_size)

    # Pass 1: compute exact train_position_mean [256, D] per layer without holding all 16x16 patches in RAM
    pos_sum = {l: torch.zeros((256, hidden_dim), dtype=torch.float64) for l in layer_list}
    train_count = 0
    for start in range(0, len(train_indices), batch_size):
        b_idx = train_indices[start : start + batch_size]
        paths = [Path(image_paths[ordered_ids[i]]) for i in b_idx]
        rgb = _load_rgb_batch(paths).to(device=dev, dtype=torch.float32)
        pv = _preprocess_batch_for_dino(rgb, preprocess_mode=preprocess_mode, mean=mean, std=std)
        out = encoder(pixel_values=pv.to(dtype=enc_dtype), output_hidden_states=True)
        hs = out.hidden_states
        for l in layer_list:
            patches = hs[l][:, num_special_tokens:, :].float().cpu().to(dtype=torch.float64)
            pos_sum[l] += patches.sum(dim=0)
        train_count += len(b_idx)
    pos_mean = {l: (pos_sum[l] / float(max(1, train_count))).to(dtype=torch.float32) for l in layer_list}
    pos_mean_dev = {l: pos_mean[l].to(device=dev) for l in layer_list}

    # Pass 2: extract global_mean_all, global_patch_delta, optional spatial_4x4, optional native_16x16
    g_all_buf = {l: torch.empty((n_imgs, hidden_dim), dtype=torch.float32) for l in layer_list}
    g_delta_buf = {l: torch.empty((n_imgs, hidden_dim), dtype=torch.float32) for l in layer_list}
    s4_buf = (
        {l: torch.empty((n_imgs, 16, hidden_dim), dtype=torch.float16) for l in layer_list}
        if store_spatial_4x4
        else None
    )
    native_buf = (
        torch.empty((n_imgs, hidden_dim, 16, 16), dtype=torch.float16)
        if store_native_16x16_last and rae_base_for_native is not None
        else None
    )

    t0 = time.time()
    for start in range(0, n_imgs, batch_size):
        end = min(start + batch_size, n_imgs)
        paths = [Path(image_paths[iid]) for iid in ordered_ids[start:end]]
        rgb = _load_rgb_batch(paths).to(device=dev, dtype=torch.float32)
        pv = _preprocess_batch_for_dino(rgb, preprocess_mode=preprocess_mode, mean=mean, std=std)
        out = encoder(pixel_values=pv.to(dtype=enc_dtype), output_hidden_states=True)
        hs = out.hidden_states
        for l in layer_list:
            h = hs[l].float()
            g_all_buf[l][start:end] = h.mean(dim=1).cpu()
            patches = h[:, num_special_tokens:, :]
            g_d, sp16 = decompose_dino_patches(patches, pos_mean_dev[l])
            g_delta_buf[l][start:end] = g_d.cpu()
            if s4_buf is not None:
                s4_buf[l][start:end] = pool_spatial_residuals(sp16, resolutions=(4,))[4].to(torch.float16).cpu()
        if native_buf is not None and rae_base_for_native is not None:
            z_nat = rae_base_for_native._encode_rgb(rgb).float().cpu()
            native_buf[start:end] = z_nat.to(torch.float16)
        if ((start // batch_size) % 40 == 0) or (end == n_imgs):
            print(f"[S7.05:Bank:{bank_name}] {end}/{n_imgs} ({time.time() - t0:.1f}s)", flush=True)

    layer_files: dict[str, str] = {}
    for l in layer_list:
        fpath = cache_dir / f"{bank_name}_L{l:02d}.safetensors"
        tensors: dict[str, torch.Tensor] = {
            "global_mean_all": g_all_buf[l].contiguous(),
            "global_patch_delta": g_delta_buf[l].contiguous(),
            "train_position_mean": pos_mean[l].contiguous(),
        }
        if s4_buf is not None:
            tensors["spatial_4x4"] = s4_buf[l].contiguous()
        with atomic_path(fpath) as tmp:
            save_safetensors_pt(tensors, str(tmp))
        layer_files[str(l)] = str(fpath)

    native_file = None
    if native_buf is not None:
        npath = cache_dir / f"{bank_name}_native_16x16.safetensors"
        with atomic_path(npath) as tmp:
            save_safetensors_pt({"native_16x16": native_buf.contiguous()}, str(tmp))
        native_file = str(npath)

    manifest = {
        "bank_name": bank_name,
        "preprocess_mode": preprocess_mode,
        "num_special_tokens": int(num_special_tokens),
        "hidden_dim": hidden_dim,
        "layers": layer_list,
        "n_images": n_imgs,
        "image_ids": ordered_ids,
        "store_spatial_4x4": bool(store_spatial_4x4),
        "store_native_16x16_last": bool(store_native_16x16_last),
        "layer_files": layer_files,
        "native_file": native_file,
    }
    write_json(manifest_path, manifest)
    gc.collect()
    return manifest_path


def load_generic_dino_layer(
    manifest_path: Path, layer: int, keys: Sequence[str] = ("global_mean_all", "global_patch_delta")
) -> tuple[dict[str, torch.Tensor], dict[str, int]]:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    fpath = Path(manifest["layer_files"][str(int(layer))])
    out: dict[str, torch.Tensor] = {}
    with safe_open(str(fpath), framework="pt", device="cpu") as f:
        avail = set(f.keys())
        for k in keys:
            if k in avail:
                out[k] = f.get_tensor(k).float()
    id_to_idx = {str(iid): idx for idx, iid in enumerate(manifest["image_ids"])}
    return out, id_to_idx


# ---------------------------------------------------------------------------
# 5. Shared Attentive Dual-Head & Unified Retrieval/Geometry Metrics (Parts A/B)
# ---------------------------------------------------------------------------


class SharedAttentiveDualHead(nn.Module):
    """Single 1-query 8-head `AttentivePool` shared by two independent linear heads:
      - `clip_proj`: optimized with Meta asymmetric `ClipLoss(norm_kind="y", temp=False, sym=False)`
      - `reg_proj`: optimized with Run C `CanonicalDINOLoss` (normalized contrastive + angular + MSE)
    """

    def __init__(self, emb_dim: int = 768, out_dim: int = 1024, num_heads: int = 8) -> None:
        super().__init__()
        self.pool = AttentivePool(emb_dim=emb_dim, num_heads=num_heads)
        self.clip_proj = nn.Linear(emb_dim, out_dim)
        self.reg_proj = nn.Linear(emb_dim, out_dim)

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pooled = self.pool(tokens)
        return self.clip_proj(pooled), self.reg_proj(pooled)


def compute_effective_rank(x: np.ndarray | torch.Tensor, eps: float = 1e-12) -> float:
    """Roy & Vetterli (2007) effective rank: `exp(-sum(p_i log p_i))` on centered singular values.

    Uses the smaller Gram matrix (`min(N, D)`) via symmetric eigendecomposition so it runs in
    milliseconds even for large `(N, D)` matrices without OpenBLAS SVD thread-contention stalls.
    """
    t = x.detach().cpu().to(dtype=torch.float64) if isinstance(x, torch.Tensor) else torch.as_tensor(x, dtype=torch.float64)
    if t.ndim != 2 or t.shape[0] < 2:
        return 0.0
    xc = t - t.mean(dim=0, keepdim=True)
    n, d = int(xc.shape[0]), int(xc.shape[1])
    gram = (xc.T @ xc) if n >= d else (xc @ xc.T)
    eig = torch.linalg.eigvalsh(gram).clamp_min(0.0)
    sv = torch.sqrt(eig)
    sv = sv[sv > eps]
    if sv.numel() == 0:
        return 0.0
    p = sv / sv.sum()
    return float(torch.exp(-torch.sum(p * torch.log(p + eps))).item())


def evaluate_global_standardized_and_native(
    pred_native: torch.Tensor,
    gt_native: torch.Tensor,
    train_mean: torch.Tensor,
    train_std: torch.Tensor,
    *,
    eps: float = 1e-8,
) -> dict[str, float]:
    """Compare BOTH standardized cosine geometry (historical Stage 5/6.1) AND native centered
    cosine geometry (Stage 7.0), plus variance-weighted R², standardized R², and effective rank.
    """
    p = pred_native.detach().cpu().float()
    g = gt_native.detach().cpu().float()
    mu = train_mean.detach().cpu().float().view(1, -1)
    sd = torch.clamp(train_std.detach().cpu().float().view(1, -1), min=eps)

    # 1. Native centered coordinates
    p_c = p - mu
    g_c = g - mu
    nat_cos = float(F.cosine_similarity(p_c, g_c, dim=1, eps=eps).mean().item())
    n_gal = int(g.shape[0])
    true_idx = np.arange(n_gal, dtype=np.int64)
    nat_scores = _score_matrix(p_c.numpy(), g_c.numpy(), norm_kind="xy")
    nat_ranks = _ranks_from_scores(nat_scores, true_idx)  # 0-based
    nat_ret2w = float(np.mean(1.0 - nat_ranks / float(max(1, n_gal - 1))))
    nat_top1 = float(np.mean(nat_ranks < 1.0))
    nat_top5 = float(np.mean(nat_ranks < 5.0))
    nat_med_rank = float(np.median(nat_ranks) + 1.0)

    # Variance-weighted R² & macro R² in native coordinates (relative to train mean)
    ss_res = ((p - g) ** 2).sum(dim=0)
    ss_tot = ((g - mu) ** 2).sum(dim=0)
    active = ss_tot > 1e-10
    r2_weighted = float(1.0 - ss_res[active].sum().item() / max(1e-12, ss_tot[active].sum().item()))
    r2_macro = float((1.0 - ss_res[active] / ss_tot[active]).mean().item()) if active.any() else 0.0

    # 2. Standardized coordinates (historical Stage 5 / 6.1 geometry)
    p_s = p_c / sd
    g_s = g_c / sd
    std_cos = float(F.cosine_similarity(p_s, g_s, dim=1, eps=eps).mean().item())
    std_scores = _score_matrix(p_s.numpy(), g_s.numpy(), norm_kind="xy")
    std_ranks = _ranks_from_scores(std_scores, true_idx)  # 0-based
    std_ret2w = float(np.mean(1.0 - std_ranks / float(max(1, n_gal - 1))))
    std_top1 = float(np.mean(std_ranks < 1.0))
    std_top5 = float(np.mean(std_ranks < 5.0))
    std_med_rank = float(np.median(std_ranks) + 1.0)

    std_ss_res = ((p_s - g_s) ** 2).sum().item()
    std_ss_tot = (g_s**2).sum().item()
    std_r2 = float(1.0 - std_ss_res / max(1e-12, std_ss_tot))

    pred_norm = float(p_c.norm(dim=1).mean().item())
    gt_norm = float(g_c.norm(dim=1).mean().item())
    norm_ratio = float(pred_norm / max(eps, gt_norm))

    return {
        "gallery_size": float(n_gal),
        "std_pairwise_2way": std_ret2w,
        "std_top1": std_top1,
        "std_top5": std_top5,
        "std_median_rank": std_med_rank,
        "std_cosine": std_cos,
        "std_r2": std_r2,
        "native_centered_pairwise_2way": nat_ret2w,
        "native_centered_top1": nat_top1,
        "native_centered_top5": nat_top5,
        "native_centered_median_rank": nat_med_rank,
        "native_centered_cosine": nat_cos,
        "native_r2_weighted": r2_weighted,
        "native_r2_macro": r2_macro,
        "centered_norm_ratio": norm_ratio,
        "pred_effective_rank_native": compute_effective_rank(p_c),
        "pred_effective_rank_std": compute_effective_rank(p_s),
        "gt_effective_rank_native": compute_effective_rank(g_c),
    }
