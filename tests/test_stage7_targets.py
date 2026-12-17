"""Tests for Stage 7.0 intermediate DINO/UBM extraction and spatial residual targets."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from mindseye.models.dino_continuation import (
    assemble_dino_hidden_state,
    extract_dino_intermediate_hidden_states,
    inspect_dino_encoder_geometry,
    split_dino_hidden_state,
    validate_one_based_layers,
)
from mindseye.stage7_predictability import ElectrodePreservingPCA
from mindseye.stage7_targets import (
    TargetStandardizer,
    decompose_dino_patches,
    enforce_zero_spatial_mean,
    extract_ubm_intermediate_tokens,
    pool_spatial_residuals,
    recompose_dino_patches,
    resolve_ubm_depth_indices,
    upsample_spatial_grid_tokens,
)


class _DummyDINOBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, hidden_states: torch.Tensor, attention_mask=None) -> torch.Tensor:
        return hidden_states + 0.1 * torch.tanh(self.proj(hidden_states))


class _DummyDINOEncoder(nn.Module):
    def __init__(self, num_layers: int = 8, dim: int = 32, n_reg: int = 4, n_patches: int = 16) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=dim, num_register_tokens=n_reg)
        self.embeddings = nn.Linear(3, dim)
        self.n_reg = n_reg
        self.n_patches = n_patches
        self.cls_tok = nn.Parameter(torch.randn(1, 1, dim) * 0.1)
        self.reg_tok = nn.Parameter(torch.randn(1, n_reg, dim) * 0.1)
        self.encoder = SimpleNamespace(
            layer=nn.ModuleList([_DummyDINOBlock(dim) for _ in range(num_layers)])
        )
        self.layernorm = nn.LayerNorm(dim, elementwise_affine=False)

    def forward(self, pixel_values: torch.Tensor, output_hidden_states: bool = False):
        b = pixel_values.shape[0]
        # Produce [B, n_patches, dim] deterministically from RGB
        pooled = torch.nn.functional.adaptive_avg_pool2d(
            pixel_values, int(self.n_patches**0.5)
        )
        patches = self.embeddings(pooled.flatten(2).transpose(1, 2))
        h = torch.cat(
            [self.cls_tok.expand(b, -1, -1), self.reg_tok.expand(b, -1, -1), patches],
            dim=1,
        )
        for blk in self.encoder.layer:
            h = blk(h, attention_mask=None)
        h = self.layernorm(h)
        return SimpleNamespace(last_hidden_state=h)


class _DummyRAEModel(nn.Module):
    def __init__(self, num_layers: int = 8, dim: int = 32, n_reg: int = 4, grid: int = 4) -> None:
        super().__init__()
        self.num_patches = grid * grid
        self.reshape_to_2d = True
        self.config = SimpleNamespace(scaling_factor=1.0)
        self.encoder = _DummyDINOEncoder(
            num_layers=num_layers, dim=dim, n_reg=n_reg, n_patches=self.num_patches
        )
        self.register_buffer("_latents_mean", torch.zeros(1, dim, 1, 1))
        self.register_buffer("_latents_std", torch.ones(1, dim, 1, 1))

    def _resize_and_normalize(self, x: torch.Tensor) -> torch.Tensor:
        return x * 2.0 - 1.0

    def _normalize_latents(self, z: torch.Tensor) -> torch.Tensor:
        return (z - self._latents_mean) / (self._latents_std + 1e-5)

    def encode(self, x: torch.Tensor):
        pv = self._resize_and_normalize(x)
        h = self.encoder(pv).last_hidden_state
        patches = h[:, 1 + self.encoder.n_reg :, :]
        g = int(self.num_patches**0.5)
        z = patches.transpose(1, 2).contiguous().view(x.shape[0], -1, g, g)
        z = self._normalize_latents(z)
        return SimpleNamespace(latent=z)


class _DummyTitanBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fc = nn.Linear(dim, dim)

    def forward(self, packed: torch.Tensor) -> torch.Tensor:
        return packed + 0.05 * torch.tanh(self.fc(packed))


class _DummyUBMWrapper(nn.Module):
    """Mimics UBMDownstreamModel -> PretrainedModule -> TitanTransformer packed layout."""

    def __init__(self, num_layers: int = 12, dim: int = 24, n_reg: int = 4) -> None:
        super().__init__()
        self.proj = nn.Linear(10, dim)
        self.reg = nn.Parameter(torch.randn(1, n_reg, dim) * 0.1)
        layers = nn.ModuleDict({str(i): _DummyTitanBlock(dim) for i in range(num_layers)})
        norm = nn.RMSNorm(dim)
        self.backbone = nn.Module()
        self.backbone.model = nn.Module()
        self.backbone.model.config = SimpleNamespace(n_register_tokens=n_reg)
        self.backbone.model.encoder = nn.Module()
        self.backbone.model.encoder.layers = layers
        self.backbone.model.encoder.norm = norm
        self.n_reg = n_reg

    def forward_tokens(self, x: torch.Tensor, channel_positions: torch.Tensor) -> torch.Tensor:
        # Sub-batch inside forward to verify sub-batch hook concatenation too!
        b, c, _t = x.shape
        out_chunks = []
        for s0 in range(0, b, 3):
            xb = x[s0 : s0 + 3]
            sb = xb.shape[0]
            ch_tok = self.proj(xb)  # [sb, C, D]
            seq = torch.cat([ch_tok, self.reg.expand(sb, -1, -1)], dim=1)  # [sb, C+R, D]
            packed = seq.reshape(1, sb * (c + self.n_reg), -1)  # TorchTitan packed [1, sb*(C+R), D]
            for i in range(len(self.backbone.model.encoder.layers)):
                packed = self.backbone.model.encoder.layers[str(i)](packed)
            packed = self.backbone.model.encoder.norm(packed)
            unpacked = packed[0].view(sb, c + self.n_reg, -1)[:, : -self.n_reg, :]
            out_chunks.append(unpacked.unsqueeze(2))
        return torch.cat(out_chunks, dim=0)


def test_dino_intermediate_extraction_and_one_based_indexing():
    torch.manual_seed(0)
    rae = _DummyRAEModel(num_layers=8, dim=32, n_reg=4, grid=4).eval()
    geom = inspect_dino_encoder_geometry(rae)
    assert geom["num_layers"] == 8
    assert geom["total_tokens"] == 1 + 4 + 16

    rgb = torch.rand(3, 3, 16, 16)
    hidden = extract_dino_intermediate_hidden_states(rae, rgb, layers=(2, 5, 8))
    assert set(hidden.keys()) == {2, 5, 8}
    for lid, h in hidden.items():
        assert h.shape == (3, 21, 32)
        parts = split_dino_hidden_state(h, num_cls=1, num_registers=4, num_patches=16)
        assert parts["cls"].shape == (3, 1, 32)
        assert parts["registers"].shape == (3, 4, 32)
        assert parts["patches"].shape == (3, 16, 32)
        rebuilt = assemble_dino_hidden_state(parts["cls"], parts["registers"], parts["patches"])
        assert torch.allclose(rebuilt, h)

    # Layer 8 raw output != Layer 2 raw output
    assert not torch.allclose(hidden[2], hidden[8])

    # Out-of-bounds 1-based layer rejected
    with pytest.raises(ValueError):
        validate_one_based_layers([0, 4], num_layers=8)
    with pytest.raises(ValueError):
        validate_one_based_layers([9], num_layers=8)


def test_spatial_residual_zero_mean_invariants_and_roundtrip():
    torch.manual_seed(1)
    patches = torch.randn(5, 256, 64) + 3.0
    pos_mean = torch.randn(256, 64)

    g_tgt, sp16 = decompose_dino_patches(patches, pos_mean)
    assert g_tgt.shape == (5, 64)
    assert sp16.shape == (5, 256, 64)
    assert sp16.mean(dim=1).abs().max().item() < 1e-5

    rebuilt = recompose_dino_patches(g_tgt, sp16, pos_mean)
    assert torch.allclose(rebuilt, patches, atol=1e-5)

    pooled = pool_spatial_residuals(sp16, resolutions=(2, 4, 8, 16))
    for r, expected_tok in ((2, 4), (4, 16), (8, 64), (16, 256)):
        assert pooled[r].shape == (5, expected_tok, 64)
        assert pooled[r].mean(dim=1).abs().max().item() < 1e-5

    up = upsample_spatial_grid_tokens(pooled[4], target_grid_size=16)
    assert up.shape == (5, 256, 64)
    assert up.mean(dim=1).abs().max().item() < 1e-5


def test_target_standardizer_constant_exclusion_and_inverse():
    torch.manual_seed(2)
    y = torch.randn(40, 10) * 5.0 + 2.0
    y[:, 3] = 7.0  # constant dimension
    std = TargetStandardizer.fit(y, eps=1e-6, constant_tol=1e-5)
    assert not bool(std.active_mask[3])
    assert int(std.active_mask.sum().item()) == 9

    y_tilde = std.transform(y)
    # Active dimensions have ~zero mean and ~unit std
    assert y_tilde[:, std.active_mask].mean(dim=0).abs().max().item() < 1e-5
    assert (y_tilde[:, std.active_mask].std(dim=0, unbiased=False) - 1.0).abs().max().item() < 1e-5
    y_back = std.inverse_transform(y_tilde)
    assert torch.allclose(y_back, y, atol=1e-4)


def test_ubm_intermediate_depth_extraction_and_packed_unpacking():
    torch.manual_seed(3)
    assert resolve_ubm_depth_indices(12) == {0.25: 3, 0.50: 6, 0.75: 9, 1.0: 12}

    ubm = _DummyUBMWrapper(num_layers=12, dim=24, n_reg=4).eval()
    x = torch.randn(7, 11, 10)  # 7 samples forces 3 sub-batches (3+3+1)
    pos = torch.randn(11, 3)

    tokens_by_layer, meta = extract_ubm_intermediate_tokens(
        ubm, x, pos, relative_depths=(0.25, 0.50, 0.75, 1.0), batch_size=7, device="cpu", output_dtype=torch.float32
    )
    assert sorted(tokens_by_layer.keys()) == [3, 6, 9, 12]
    assert meta["final_layer_max_abs_diff"] < 1e-5
    for lid, tok in tokens_by_layer.items():
        assert tok.shape == (7, 11, 1, 24)

    # ElectrodePreservingPCA preserves channel count & ordering
    epca = ElectrodePreservingPCA.fit(tokens_by_layer[9], k_per_electrode=4)
    z = epca.transform(tokens_by_layer[9])
    assert z.shape == (7, 11 * 4)


def test_ubm_fp32_hook_equivalence_before_fp16_storage_cast():
    """Verify FP32 equivalence check runs BEFORE casting stored tokens to FP16.

    When token magnitudes are ~50, FP16 quantization error is ~0.015 >> final_atol=1e-3,
    so comparing after FP16 casting would cause a false failure. Comparing in FP32 must pass!
    """
    torch.manual_seed(4)
    ubm = _DummyUBMWrapper(num_layers=12, dim=24, n_reg=4).eval()
    # Scale weights so post-norm/unpacked outputs have magnitude ~50 (where FP16 ulp = 0.03125 > 1e-3)
    with torch.no_grad():
        ubm.backbone.model.encoder.norm.weight.fill_(50.0)
    x = torch.randn(6, 11, 10) * 5.0
    pos = torch.randn(11, 3)

    tokens_fp16, meta = extract_ubm_intermediate_tokens(
        ubm,
        x,
        pos,
        relative_depths=(0.5, 1.0),
        batch_size=4,
        device="cpu",
        output_dtype=torch.float16,
        verify_final_layer=True,
        final_atol=1e-3,
    )
    assert tokens_fp16[12].dtype == torch.float16
    assert meta["final_layer_max_abs_diff"] < 1e-5
    # Confirm FP16 rounding itself genuinely exceeds 1e-3 at this scale (proving test validity)
    canonical = ubm.forward_tokens(x[:4], pos).float()
    fp16_err = float((tokens_fp16[12][:4].float() - canonical).abs().max().item())
    assert fp16_err > 1e-3
