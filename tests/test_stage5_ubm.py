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


def test_p0_adapter_partitions_and_persistence(tmp_path):
    """P0.1, P0.2, P0.3, P0.6: complete reserved exclusion, 3-way split, training-only norm, SHA-256 reload."""
    from mindseye.stage5_gen import (
        LoadedImageOnlyAdapter,
        fit_image_only_adapter,
        partition_adapter_images,
        save_image_only_adapter,
    )

    all_ids = [f"img_{i:03d}" for i in range(100)]
    # Reserved set includes QC-rejected IDs (img_095..099 never appear in post-QC EEG)
    reserved = [f"img_{i:03d}" for i in range(80, 100)]
    tr, va, res = partition_adapter_images(all_ids, reserved, val_fraction=0.15, seed=7)
    assert set(res) == set(reserved)
    assert not (set(tr) & set(va))
    assert not (set(tr) & set(reserved))
    assert not (set(va) & set(reserved))
    assert len(tr) + len(va) + len(res) == 100

    rng = np.random.default_rng(1)
    x_tr = rng.normal(size=(48, 32)).astype(np.float32)
    y_tr = rng.normal(size=(48, 16)).astype(np.float32)
    x_va = rng.normal(size=(12, 32)).astype(np.float32)
    y_va = rng.normal(size=(12, 16)).astype(np.float32)
    fitted = fit_image_only_adapter(
        x_tr, y_tr, x_va, y_va, target_clip_norm=17.5, device="cpu", epochs=3, corrupt_prob=0.5, seed=7
    )
    save_image_only_adapter(
        tmp_path / "adapter",
        fitted,
        target_kind="meta_dinov2",
        generator_config={"steps": 4, "ip_scale": 1.0, "size": 512},
        partition_meta={"n_adapter_train": len(tr), "n_adapter_val": len(va), "n_complete_reserved_excluded": len(res)},
    )
    loaded = LoadedImageOnlyAdapter(tmp_path / "adapter", device="cpu")
    assert loaded.target_clip_norm == pytest.approx(17.5)
    inp = torch.from_numpy(x_va[:4])
    emb = loaded.predict_ip_adapter_embed(inp, match_norm=True)
    assert emb.shape == (4, 16)
    assert torch.allclose(emb.norm(dim=-1), torch.full((4,), 17.5), atol=1e-4)

    # Tamper detection on adapter.safetensors
    st_file = tmp_path / "adapter" / "adapter.safetensors"
    st_file.write_bytes(st_file.read_bytes() + b"\x00")
    with pytest.raises(RuntimeError, match="SHA-256"):
        LoadedImageOnlyAdapter(tmp_path / "adapter", device="cpu")


def test_p0_electrode_geometry_verification():
    """P0.5: verify_electrode_geometry catches per-recording coordinate drift and non-finite coords."""
    from scripts.cache_stage5_neuro import verify_electrode_geometry

    ref = np.zeros((63, 3), dtype=np.float32)
    ref[:, 0] = np.linspace(-0.08, 0.08, 63)
    good = np.broadcast_to(ref, (10, 63, 3)).copy()
    verify_electrode_geometry(good, ref, "rec-ok")

    shifted = good.copy()
    shifted[3, 5, 1] += 2e-3  # 2 mm shift on one recording/window
    with pytest.raises(ValueError, match="Electrode geometry mismatch"):
        verify_electrode_geometry(shifted, ref, "rec-shifted")

    bad_nan = good.copy()
    bad_nan[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        verify_electrode_geometry(bad_nan, ref, "rec-nan")


def test_p0_visual_cache_integrity_and_spatial_grid(tmp_path):
    """P0.4 & P4: _verify_cached_meta rejects content-hash / tensor-hash tamper; pool_patch_grid shapes."""
    from mindseye.cache import sha256_file
    from mindseye.stage5_targets import (
        META_DINOV2_EXTRACTION_VERSION,
        _verify_cached_meta,
        pool_patch_grid,
    )

    st = tmp_path / "bank.safetensors"
    st.write_bytes(b"fake-tensor-bytes")
    meta = {
        "extraction_version": META_DINOV2_EXTRACTION_VERSION,
        "model_name": "facebook/dinov2-large",
        "model_revision": "abc1234",
        "layer_fraction": 0.6667,
        "token_aggregation": "mean",
        "has_spatial_grids": True,
        "tensor_sha256": sha256_file(st),
        "stimulus_sha256": {"img_0": "h0", "img_1": "h1"},
    }
    assert _verify_cached_meta(
        meta, st, ordered=["img_0"], stim_hashes={"img_0": "h0"},
        model_name="facebook/dinov2-large", model_revision="abc1234", layer_fraction=0.6667, require_spatial=True
    )
    # Content hash mismatch -> rejected
    assert not _verify_cached_meta(
        meta, st, ordered=["img_0"], stim_hashes={"img_0": "CHANGED"},
        model_name="facebook/dinov2-large", model_revision="abc1234", layer_fraction=0.6667
    )
    # Tensor checksum tamper -> rejected
    st.write_bytes(b"tampered")
    assert not _verify_cached_meta(
        meta, st, ordered=["img_0"], stim_hashes={"img_0": "h0"},
        model_name="facebook/dinov2-large", model_revision="abc1234", layer_fraction=0.6667
    )

    # Spatial patch grid pooling (CLS excluded: 256 patches -> 2x2=4 and 4x4=16)
    patches = torch.randn(3, 256, 32)
    assert pool_patch_grid(patches, 2).shape == (3, 4, 32)
    assert pool_patch_grid(patches, 4).shape == (3, 16, 32)


def test_p2_spatial_appearance_and_paired_bootstrap():
    """P2: spatial appearance metrics & paired bootstrap CI by image identity."""
    from PIL import Image
    from mindseye.stage5_gen import paired_bootstrap_ci, spatial_appearance_metrics

    rng = np.random.default_rng(3)
    imgs = [Image.fromarray(rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)) for _ in range(8)]
    m = spatial_appearance_metrics(imgs, imgs)
    for k in ("luminance", "rgb", "sobel_edge", "coarse_4x4_layout"):
        assert m[k]["mean_corr"] == pytest.approx(1.0, abs=1e-5)
        assert m[k]["pairwise_identification"] == pytest.approx(1.0)

    ci = paired_bootstrap_ci([0.8, 0.7, 0.9, 0.85], [0.5, 0.5, 0.5, 0.5], seed=1)
    assert ci["delta"] > 0.25 and ci["ci_low"] > 0.15 and ci["n_units"] == 4

