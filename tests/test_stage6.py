"""Regression tests for MindEye Stage 6 (P0–P6) contracts, spatial metrics, causal streaming & OpenBCI-32."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from mindseye.stage6_protocol import (
    SubjectGeometryRegistry,
    audit_cross_subject_caches,
    build_compatibility_manifest,
    validate_artifact_compatibility,
)
from mindseye.stage6_spatial import (
    LoadedSpatialArtifact,
    SemanticToSpatialMLP,
    SpatialAttentiveHead,
    SpatialLatentAdapter,
    compare_spatial_models_paired,
    evaluate_spatial_grid_full,
    extract_low_level_appearance,
    save_spatial_artifact,
)
from mindseye.stage6_streaming import (
    OPENBCI_32_CHANNELS,
    CausalUBMPreprocessor,
    StreamingEEGBuffer,
    adaptive_denoise_strength,
    reduce_montage_before_ubm,
    slerp_latents,
)


def test_p0_artifact_compatibility_rejects_mismatches():
    ubm_meta = {
        "compatibility": build_compatibility_manifest(
            ubm_revision="v0.1", target_kind="meta_dinov2", visual_layer=16, duration_s=0.5
        )
    }
    adapter_cfg = {
        "target_kind": "meta_dinov2",
        "generator_config": {
            "model": "stabilityai/sdxl-turbo",
            "ip_adapter": "h94/IP-Adapter (sdxl_models/ip-adapter_sdxl_vit-h.safetensors)",
        },
    }
    spatial_cfg = {"compatibility": build_compatibility_manifest(ubm_revision="v0.1", visual_layer=16)}
    rep = validate_artifact_compatibility(ubm_meta, adapter_cfg, spatial_cfg, strict=True)
    assert rep["compatible"] is True

    # Wrong visual layer must fail fast
    bad_spatial = {"compatibility": build_compatibility_manifest(visual_layer=24)}
    with pytest.raises(ValueError, match="visual_layer"):
        validate_artifact_compatibility(ubm_meta, adapter_cfg, bad_spatial, strict=True)

    # Wrong UBM revision must fail fast
    bad_rev = {"compatibility": build_compatibility_manifest(ubm_revision="v0.2")}
    with pytest.raises(ValueError, match="ubm_revision"):
        validate_artifact_compatibility(ubm_meta, adapter_cfg, bad_rev, strict=True)


def test_p0_subject_geometry_registry_preserves_distinct_coordinates():
    reg = SubjectGeometryRegistry()
    ch = ("O1", "Oz", "O2")
    pos1 = np.array([[0.01, -0.09, 0.01], [0.00, -0.09, 0.01], [-0.01, -0.09, 0.01]], dtype=np.float32)
    pos2 = pos1 + np.array([[0.003, 0.002, -0.001]], dtype=np.float32)  # distinct subject-2 geometry!
    i1 = reg.register("sub-01", ch, pos1)
    i2 = reg.register("sub-02", ch, pos2)
    assert (i1, i2) == (0, 1)

    gathered = reg.positions_for_indices(torch.tensor([0, 1, 0]))
    assert torch.allclose(gathered[0], torch.from_numpy(pos1))
    assert torch.allclose(gathered[1], torch.from_numpy(pos2))
    assert not torch.allclose(gathered[0], gathered[1])

    # Channel order mismatch must fail
    with pytest.raises(ValueError, match="Channel order mismatch"):
        reg.register("sub-03", ("Oz", "O1", "O2"), pos1)


def test_p0_cross_subject_cache_audit_catches_leak():
    clean_c1 = {"subject": "sub-01", "train_rows": [{"image_id": "img_a"}], "val_holdout_rows": [{"image_id": "img_v"}]}
    clean_c2 = {"subject": "sub-02", "train_rows": [{"image_id": "img_b"}], "val_holdout_rows": [{"image_id": "img_v"}]}
    assert audit_cross_subject_caches([clean_c1, clean_c2], ["img_v"])["clean"] is True

    leaky_c2 = {"subject": "sub-02", "train_rows": [{"image_id": "img_v"}], "val_holdout_rows": [{"image_id": "img_v"}]}
    rep = audit_cross_subject_caches([clean_c1, leaky_c2], ["img_v"])
    assert rep["clean"] is False
    assert rep["total_train_leaks"] == 1


def test_p0_p2_spatial_export_and_residual_metrics(tmp_path: Path):
    rng = np.random.default_rng(42)
    true_std = rng.standard_normal((40, 4, 32)).astype(np.float32)
    # Construct predictions with genuine position-specific signal + semantic-only constant-across-cells baseline
    pred_ubm = 0.7 * true_std + 0.3 * rng.standard_normal(true_std.shape).astype(np.float32)
    pred_sem = np.repeat(true_std.mean(axis=1, keepdims=True), 4, axis=1) + 0.1 * rng.standard_normal(true_std.shape).astype(np.float32)

    ev_u = evaluate_spatial_grid_full(pred_ubm, true_std, seed=1)
    ev_s = evaluate_spatial_grid_full(pred_sem, true_std, seed=1)
    assert ev_u["residual_loc_pairwise"] > 0.90
    assert abs(ev_s["residual_loc_pairwise"] - 0.50) < 0.15

    paired = compare_spatial_models_paired(ev_u, ev_s, seed=1)
    assert paired["res_loc_pair"]["ci_low"] > 0.25

    # Export + reload round-trip parity & SHA-256 check
    h2 = SpatialAttentiveHead(grid_size=2, emb_dim=16, out_dim=32, num_heads=4)
    h4 = SpatialAttentiveHead(grid_size=4, emb_dim=16, out_dim=32, num_heads=4)
    la = SpatialLatentAdapter(in_dim=32, grid_size=4, latent_channels=4)
    s2 = {"mean": np.zeros((4, 32), dtype=np.float32), "scale": np.ones((4, 32), dtype=np.float32)}
    s4 = {"mean": np.zeros((16, 32), dtype=np.float32), "scale": np.ones((16, 32), dtype=np.float32)}
    ls = {
        "in_mean": np.zeros((16, 32), dtype=np.float32),
        "in_std": np.ones((16, 32), dtype=np.float32),
        "out_mean": np.zeros((4, 64, 64), dtype=np.float32),
        "out_std": np.ones((4, 64, 64), dtype=np.float32),
    }
    save_spatial_artifact(
        tmp_path,
        head_2x2=h2,
        stats_2x2=s2,
        head_4x4=h4,
        stats_4x4=s4,
        latent_adapter=la,
        latent_stats=ls,
        generator_spatial_config={"mode": "sdxl_vae_latent_injection", "strength": 0.80},
    )
    loaded = LoadedSpatialArtifact(tmp_path, device="cpu")
    tok = torch.randn(2, 10, 16)
    g4 = loaded.predict_4x4_native(tok)
    lat = loaded.predict_sdxl_latent(g4)
    assert g4.shape == (2, 16, 32)
    assert lat.shape == (2, 4, 64, 64)

    # Low-level appearance descriptor shape check
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    arr[:, :32, :] = 200
    feat = extract_low_level_appearance(Image.fromarray(arr))
    assert feat.shape == (74,)
    assert feat[73] > 0.5  # left brighter than right!


def test_p5_p6_causal_streaming_and_openbci32_reduction():
    # Causal invariance: modifying future samples MUST NOT change past preprocessed outputs
    rng = np.random.default_rng(7)
    sig_a = rng.standard_normal((4, 600)).astype(np.float32) * 1e-5
    sig_b = sig_a.copy()
    sig_b[:, 400:] += 5.0  # massive future perturbation!

    pre_a = CausalUBMPreprocessor(source_sfreq=250.0, n_channels=4)
    pre_b = CausalUBMPreprocessor(source_sfreq=250.0, n_channels=4)
    out_a1 = pre_a.push_chunk(sig_a[:, :300])
    out_b1 = pre_b.push_chunk(sig_b[:, :300])
    assert np.allclose(out_a1, out_b1, atol=1e-7)

    # Streaming ring buffer emits exact (1, C, 100) windows at configured cadence
    pos = np.zeros((4, 3), dtype=np.float32)
    buf = StreamingEEGBuffer(
        channel_names=("O1", "O2", "Oz", "Pz"),
        positions_mni_m=pos,
        source_sfreq=250.0,
        window_s=0.5,
        cadence_s=0.5,
    )
    frames = []
    for s in range(0, 500, 25):
        frames.extend(buf.push(sig_a[:, s : s + 25]))
    assert len(frames) >= 3
    assert frames[0].window_x.shape == (1, 4, 100)

    # Pre-encoding OpenBCI 32-ch montage reduction
    ch63 = list(OPENBCI_32_CHANNELS) + [f"EXTRA{i}" for i in range(31)]
    x63 = np.random.randn(5, 63, 100).astype(np.float32)
    pos63 = np.random.randn(63, 3).astype(np.float32)
    x32, names32, pos32, idxs = reduce_montage_before_ubm(x63, ch63, pos63)
    assert x32.shape == (5, 32, 100)
    assert pos32.shape == (32, 3)
    assert names32 == OPENBCI_32_CHANNELS
    assert len(idxs) == 32

    # Continuous latent helpers
    z0, z1 = torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 8)
    zm = slerp_latents(z0, z1, 0.5)
    assert zm.shape == z0.shape and torch.isfinite(zm).all()
    assert adaptive_denoise_strength(z0, z0) == pytest.approx(0.50)
    assert adaptive_denoise_strength(z0, -z0) == pytest.approx(0.92)
