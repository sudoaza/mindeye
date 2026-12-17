"""Tests for FrozenDINOContinuation equivalence, special-token ordering, and gradient flow."""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn

from mindseye.models.dino_continuation import (
    FrozenDINOContinuation,
    assemble_dino_hidden_state,
    extract_dino_intermediate_hidden_states,
    split_dino_hidden_state,
    verify_frozen_continuation_equivalence,
)
from mindseye.stage7_predictability import (
    EmpiricalResidualNoiseModel,
    corrupt_hidden_states_empirically,
    evaluate_continuation_regime,
)
from mindseye.stage7_targets import decompose_dino_patches


class _SelfAttnDINOBlock(nn.Module):
    """Minimal self-attention block so CLS/register tokens genuinely interact with patches."""

    def __init__(self, dim: int = 32, heads: int = 4) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

    def forward(self, hidden_states: torch.Tensor, attention_mask=None) -> torch.Tensor:
        h = self.norm1(hidden_states)
        a, _ = self.attn(h, h, h, need_weights=False)
        hidden_states = hidden_states + a
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


class _MiniDINOEncoder(nn.Module):
    def __init__(self, num_layers: int = 6, dim: int = 32, n_reg: int = 4, grid: int = 4) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=dim, num_register_tokens=n_reg)
        self.n_reg = n_reg
        self.grid = grid
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=4, stride=4)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim) * 0.2)
        self.register_tokens = nn.Parameter(torch.randn(1, n_reg, dim) * 0.2)
        self.pos_embed = nn.Parameter(torch.randn(1, 1 + n_reg + grid * grid, dim) * 0.1)
        self.encoder = SimpleNamespace(
            layer=nn.ModuleList([_SelfAttnDINOBlock(dim=dim, heads=4) for _ in range(num_layers)])
        )
        self.layernorm = nn.LayerNorm(dim, elementwise_affine=False)

    def forward(self, pixel_values: torch.Tensor, output_hidden_states: bool = False):
        b = pixel_values.shape[0]
        p = self.patch_embed(pixel_values).flatten(2).transpose(1, 2)
        h = torch.cat(
            [self.cls_token.expand(b, -1, -1), self.register_tokens.expand(b, -1, -1), p],
            dim=1,
        ) + self.pos_embed
        for blk in self.encoder.layer:
            h = blk(h, attention_mask=None)
        h = self.layernorm(h)
        return SimpleNamespace(last_hidden_state=h)


class _MiniAutoencoderRAE(nn.Module):
    def __init__(self, num_layers: int = 6, dim: int = 32, n_reg: int = 4, grid: int = 4) -> None:
        super().__init__()
        self.num_patches = grid * grid
        self.reshape_to_2d = True
        self.config = SimpleNamespace(scaling_factor=1.25)
        self.encoder = _MiniDINOEncoder(num_layers=num_layers, dim=dim, n_reg=n_reg, grid=grid)
        self.decoder_head = nn.ConvTranspose2d(dim, 3, kernel_size=4, stride=4)
        self.register_buffer("_latents_mean", torch.randn(1, dim, 1, 1) * 0.1)
        self.register_buffer("_latents_std", torch.ones(1, dim, 1, 1) * 0.8)
        self.register_buffer("encoder_mean", torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1))
        self.register_buffer("encoder_std", torch.tensor([0.25, 0.25, 0.25]).view(1, 3, 1, 1))

    def _resize_and_normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.encoder_mean) / self.encoder_std

    def _normalize_latents(self, z: torch.Tensor) -> torch.Tensor:
        return (z - self._latents_mean) / (self._latents_std + 1e-5)

    def encode(self, x: torch.Tensor):
        pv = self._resize_and_normalize(x)
        h = self.encoder(pv).last_hidden_state
        patches = h[:, 1 + self.encoder.n_reg :, :]
        g = self.encoder.grid
        z = patches.transpose(1, 2).contiguous().view(x.shape[0], -1, g, g)
        z = self._normalize_latents(z) * self.config.scaling_factor
        return SimpleNamespace(latent=z)

    def decode(self, z: torch.Tensor):
        rgb = torch.sigmoid(self.decoder_head(z))
        return SimpleNamespace(sample=rgb)


def test_frozen_continuation_exact_fp32_equivalence_all_layers():
    torch.manual_seed(10)
    rae = _MiniAutoencoderRAE(num_layers=6, dim=32, n_reg=4, grid=4).eval()
    rgb = torch.rand(4, 3, 16, 16)

    report = verify_frozen_continuation_equivalence(rae, rgb, layers=(1, 2, 4, 6), atol=1e-5)
    for lid in (1, 2, 4, 6):
        assert report[lid]["passed"], f"Layer {lid} failed equivalence: {report[lid]}"
        assert report[lid]["max_abs_diff"] < 1e-5
        assert report[lid]["cosine_sim"] > 0.999999


def test_cls_register_ordering_preserved_and_sensitive():
    torch.manual_seed(11)
    rae = _MiniAutoencoderRAE(num_layers=6, dim=32, n_reg=4, grid=4).eval()
    cont = FrozenDINOContinuation(rae)
    rgb = torch.rand(2, 3, 16, 16)
    h3 = extract_dino_intermediate_hidden_states(rae, rgb, layers=(3,))[3]

    z_exact = cont(h3, start_layer=3)
    # Permute CLS and register tokens into wrong order (putting patches first)
    parts = split_dino_hidden_state(h3, num_cls=1, num_registers=4, num_patches=16)
    h3_wrong = torch.cat([parts["patches"], parts["cls"], parts["registers"]], dim=1)
    z_wrong = cont(h3_wrong, start_layer=3)
    assert not torch.allclose(z_exact, z_wrong, atol=1e-2)

    # Reassembling in exact [CLS, registers, patches] order reproduces exact output
    h3_rebuilt = assemble_dino_hidden_state(parts["cls"], parts["registers"], parts["patches"])
    assert torch.allclose(cont(h3_rebuilt, start_layer=3), z_exact, atol=1e-6)


def test_gradient_propagation_through_frozen_dino_and_rae_decoder():
    torch.manual_seed(12)
    rae = _MiniAutoencoderRAE(num_layers=6, dim=32, n_reg=4, grid=4).eval()
    cont = FrozenDINOContinuation(rae)

    # Confirm 100% of encoder and decoder parameters are frozen
    for name, p in rae.named_parameters():
        assert not p.requires_grad, f"Parameter {name} was not frozen!"

    rgb = torch.rand(2, 3, 16, 16)
    h2 = extract_dino_intermediate_hidden_states(rae, rgb, layers=(2,))[2].detach().clone()
    h2.requires_grad_(True)

    z, rgb_hat = cont.forward_and_decode(h2, start_layer=2)
    loss = (rgb_hat - rgb).pow(2).mean() + 0.1 * z.pow(2).mean()
    loss.backward()

    assert h2.grad is not None
    assert torch.isfinite(h2.grad).all()
    assert float(h2.grad.abs().sum().item()) > 0.0
    for p in rae.parameters():
        assert p.grad is None


def test_empirical_corruption_and_continuation_regime_metrics():
    torch.manual_seed(13)
    rae = _MiniAutoencoderRAE(num_layers=6, dim=32, n_reg=4, grid=4).eval()
    cont = FrozenDINOContinuation(rae)
    rgb = torch.rand(6, 3, 16, 16)
    z_gt = rae.encode(rgb).latent
    h3 = extract_dino_intermediate_hidden_states(rae, rgb, layers=(3,))[3]

    pos_mu = torch.zeros(16, 32)
    g_noise = EmpiricalResidualNoiseModel.fit(torch.randn(50, 32) * 0.25, joint_event_dims=True)
    # 4x4 grid has 16 tokens in this mini model
    s4_noise = EmpiricalResidualNoiseModel.fit(torch.randn(50, 16, 32) * 0.15, joint_event_dims=True)
    spec_noise = EmpiricalResidualNoiseModel.fit(torch.randn(50, 5, 32) * 0.10, joint_event_dims=True)

    h3_corrupt = corrupt_hidden_states_empirically(
        h3,
        train_position_mean=pos_mu,
        global_noise_model=g_noise,
        spatial_4x4_noise_model=s4_noise,
        special_noise_model=spec_noise,
        seed=33,
    )
    assert h3_corrupt.shape == h3.shape
    ev = evaluate_continuation_regime(
        cont,
        input_hidden_states=h3_corrupt,
        gt_hidden_states=h3,
        gt_native_latents=z_gt,
        train_native_pos_mean=torch.zeros(32, 4, 4),
        start_layer=3,
        image_ids=[f"img_{i}" for i in range(6)],
        device="cpu",
    )
    assert ev["input_rel_error"] > 0.0
    assert ev["error_amplification_ratio"] > 0.0
    assert -1.0 <= ev["native_spatial_16x16"]["spatial_cos"] <= 1.0


def test_empirical_corruption_starts_from_coarse_4x4_without_retaining_fine_16x16_gt():
    """Verify empirical corruption removes fine 16x16 GT details even with zero added noise."""
    torch.manual_seed(14)
    # Build a synthetic 16x16 hidden state [B=2, 1+4+256, D=16] whose patches have strong
    # high-frequency checkerboard structure that cancels out under 4x4 average pooling!
    b, d = 2, 16
    cls_reg = torch.randn(b, 5, d)
    grid = torch.zeros(b, 16, 16, d)
    for y in range(16):
        for x in range(16):
            sign = 1.0 if ((x + y) % 2 == 0) else -1.0
            grid[:, y, x, :] = sign * 3.0  # pure high-frequency detail; 4x4 block mean == 0!
    patches = grid.view(b, 256, d)
    h = torch.cat([cls_reg, patches], dim=1)
    pos_mu = torch.zeros(256, d)

    zero_g = EmpiricalResidualNoiseModel.fit(torch.zeros(20, d), joint_event_dims=True)
    zero_s4 = EmpiricalResidualNoiseModel.fit(torch.zeros(20, 16, d), joint_event_dims=True)

    h_corrupt = corrupt_hidden_states_empirically(
        h,
        train_position_mean=pos_mu,
        global_noise_model=zero_g,
        spatial_4x4_noise_model=zero_s4,
        seed=99,
    )
    out_patches = h_corrupt[:, 5:, :]
    # Because corruption starts at coarse 4x4 and expands, the pure fine-grained 16x16 checkerboard
    # MUST NOT survive in the corrupted representation!
    assert float(out_patches.abs().max().item()) < 1e-4, (
        "Fine 16x16 GT structure leaked through coarse-4x4 empirical corruption!"
    )
