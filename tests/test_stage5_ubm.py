"""Unit tests for Stage 5 Meta-native UBM decoding components."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from mindseye.stage5_eval import full_stage5_evaluation, retrieval_metrics_against_gallery
from mindseye.stage5_targets import resolve_layer_index
from mindseye.stage5_ubm import (
    AttentivePool,
    AttentiveReadout,
    ClipLoss,
    TargetStandardScaler,
    UBMDownstreamModel,
    UniqueStimulusBatchSampler,
    build_optimizer_and_scheduler,
)


def test_attentive_pool_padding_mask_and_shapes():
    torch.manual_seed(0)
    pool = AttentivePool(emb_dim=32, num_heads=8)
    x = torch.randn(4, 5, 2, 32)
    # Zero out the last token in sample 0 (padding token)
    x[0, -1, -1] = 0.0
    out = pool(x)
    assert out.shape == (4, 32)
    assert torch.isfinite(out).all()

    # All-zero sample should NOT produce NaNs (matches upstream fallback)
    x_zero = torch.zeros(2, 6, 32)
    out_zero = pool(x_zero)
    assert out_zero.shape == (2, 32)
    assert torch.isfinite(out_zero).all()


def test_clip_loss_matches_upstream_formula():
    torch.manual_seed(1)
    loss_fn = ClipLoss(norm_kind="y", temperature=False, symmetric=False)
    assert not loss_fn.temperature.requires_grad
    assert loss_fn.temperature.item() == pytest.approx(0.0)

    x = torch.randn(8, 16, requires_grad=True)
    y = torch.randn(8, 16)
    loss = loss_fn(x, y)
    # Reference formula: normalize y only, temperature=1.0, row cross-entropy
    y_unit = y / (y.norm(dim=1, keepdim=True) + 1e-15)
    expected = torch.nn.functional.cross_entropy(x @ y_unit.T, torch.arange(8))
    assert loss.item() == pytest.approx(expected.item(), abs=1e-6)
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    # Verify prediction magnitude is NOT normalized away (norm_kind='y' leaves x unconstrained)
    loss_scaled = loss_fn(x.detach() * 3.0, y)
    assert abs(loss_scaled.item() - loss.item()) > 1e-3


def test_unique_stimulus_batch_sampler_eliminates_duplicates():
    # 100 unique stimuli repeated 4 times = 400 samples
    sids = [f"img_{i % 100}" for i in range(400)]
    sampler = UniqueStimulusBatchSampler(sids, batch_size=32, drop_last=True, seed=7)
    batches = list(sampler)
    assert len(batches) >= 10
    for batch in batches:
        assert len(batch) == 32
        batch_sids = [sids[i] for i in batch]
        assert len(set(batch_sids)) == 32


def test_target_standard_scaler_roundtrip_and_constant_dim():
    y = torch.randn(50, 8) * 5.0 + 3.0
    y[:, 2] = 7.0  # constant feature
    scaler = TargetStandardScaler.fit(y)
    z = scaler.transform(y)
    assert z[:, 0].mean().item() == pytest.approx(0.0, abs=1e-5)
    assert z[:, 0].std(unbiased=True).item() == pytest.approx(1.0, abs=1e-5)
    assert scaler.scale[2].item() == pytest.approx(1.0)
    recovered = scaler.inverse_transform(z)
    assert torch.allclose(recovered, y, atol=1e-5)


def test_dinov2_layer_fraction_resolution():
    # DINOv2-Large has 24 transformer blocks -> 25 hidden_states (emb + 24 layers)
    assert resolve_layer_index(25, 0.6667) == 16


def test_two_phase_cosine_and_phase_freezing_with_dummy_backbone():
    class _DummyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.wq = nn.Linear(32, 32)
            self.wk = nn.Linear(32, 32)
            self.wv = nn.Linear(32, 32)
            self.wo = nn.Linear(32, 32)

        def forward(self, x, channel_positions=None):
            h = self.wq(x) + self.wk(x) + self.wv(x)
            return self.wo(h)

    # LP-LoRA phase transitions & gradient flow
    model_lora = UBMDownstreamModel(
        _DummyBlock(), preset="lplora-r8_no-agg_attentive", emb_dim=32, out_dim=16, num_heads=4
    )
    assert model_lora.trainable_summary()["backbone_trainable"] == 0
    assert model_lora.trainable_summary()["readout_trainable"] > 0

    model_lora.set_phase("adapt")
    s_adapt = model_lora.trainable_summary()
    assert s_adapt["lora_trainable"] > 0
    assert s_adapt["backbone_trainable"] == s_adapt["lora_trainable"]

    opt, sched = build_optimizer_and_scheduler(
        model_lora, "lpft_no-agg_attentive", steps_per_epoch=10, max_epochs=10
    )
    lrs = []
    for _ in range(100):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert max(lrs[:30]) == pytest.approx(5e-4, rel=1e-3)
    assert max(lrs[30:]) == pytest.approx(1e-4, rel=1e-3)


def test_stage5_eval_single_and_averaged_and_100way():
    rng = np.random.default_rng(0)
    targets = {f"img_{i:03d}": rng.normal(size=32).astype(np.float32) for i in range(120)}
    # 2 presentations per image with small noise
    sids = [f"img_{i:03d}" for i in range(120)] * 2
    preds = np.stack([targets[s] + rng.normal(scale=0.1, size=32).astype(np.float32) for s in sids])
    res = full_stage5_evaluation(preds, sids, targets, seed=42)
    assert res["single_presentation"]["full_gallery"]["inv_norm_rank_mean"] > 0.99
    assert res["averaged_presentation"]["full_gallery"]["top1"] == pytest.approx(1.0)
    assert res["averaged_presentation"]["seeded_100way"]["top1_mean"] == pytest.approx(1.0)
    # Shuffled control must be near chance (~0.5)
    assert abs(res["averaged_presentation"]["controls"]["shuffled_eeg_full"]["inv_norm_rank_mean"] - 0.5) < 0.08
