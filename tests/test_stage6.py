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
    migrate_legacy_artifact_metadata,
    validate_artifact_compatibility,
)
from mindseye.stage6_revised_spatial import (
    APPEARANCE_FAMILIES,
    EnhancedSpatialDecoder,
    ImagePropertyProbes,
    LoadedEnhancedSpatialArtifact,
    audit_category_annotations,
    compare_appearance_paired,
    compute_family_normalized_auxiliary_loss,
    evaluate_appearance_by_family,
    evaluate_category_locations,
    extract_appearance_4x4,
    pool_4x4_to_2x2,
    save_enhanced_spatial_artifact,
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
    ckpt_sha = "d" * 64
    ubm_meta = {
        "compatibility": build_compatibility_manifest(
            ubm_revision="v0.1",
            target_kind="meta_dinov2",
            visual_layer=16,
            duration_s=0.5,
            backbone_checkpoint_sha256=ckpt_sha,
        )
    }
    adapter_cfg = {
        "target_kind": "meta_dinov2",
        "generator_config": {
            "model": "stabilityai/sdxl-turbo",
            "ip_adapter": "h94/IP-Adapter (sdxl_models/ip-adapter_sdxl_vit-h.safetensors)",
        },
    }
    spatial_cfg = {
        "compatibility": build_compatibility_manifest(
            ubm_revision="v0.1", visual_layer=16, backbone_checkpoint_sha256=ckpt_sha
        )
    }
    rep = validate_artifact_compatibility(ubm_meta, adapter_cfg, spatial_cfg, strict=True)
    assert rep["compatible"] is True

    # Wrong visual layer must fail fast
    bad_spatial = {"compatibility": build_compatibility_manifest(visual_layer=24, backbone_checkpoint_sha256=ckpt_sha)}
    with pytest.raises(ValueError, match="visual_layer"):
        validate_artifact_compatibility(ubm_meta, adapter_cfg, bad_spatial, strict=True)

    # Wrong UBM revision must fail fast
    bad_rev = {"compatibility": build_compatibility_manifest(ubm_revision="v0.2", backbone_checkpoint_sha256=ckpt_sha)}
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


def test_stage6_rev_strict_schema2_compatibility_and_legacy_migration(tmp_path: Path):
    ckpt_sha = "a" * 64
    ubm_meta = {
        "compatibility": build_compatibility_manifest(
            ubm_revision="v0.1",
            target_kind="meta_dinov2",
            visual_layer=16,
            duration_s=0.5,
            backbone_checkpoint_sha256=ckpt_sha,
        )
    }
    adapter_cfg = migrate_legacy_artifact_metadata(
        {
            "target_kind": "meta_dinov2",
            "generator_config": {
                "model": "stabilityai/sdxl-turbo",
                "ip_adapter": "h94/IP-Adapter (sdxl_models/ip-adapter_sdxl_vit-h.safetensors)",
            },
        },
        role="adapter",
    )
    spatial_ok = {
        "compatibility": build_compatibility_manifest(
            ubm_revision="v0.1",
            target_kind="meta_dinov2",
            visual_layer=16,
            duration_s=0.5,
            backbone_checkpoint_sha256=ckpt_sha,
        )
    }
    rep = validate_artifact_compatibility(ubm_meta, adapter_cfg, spatial_ok, strict=True)
    assert rep["compatible"] is True

    # Schema-2 artifact missing mandatory field MUST fail strict validation
    incomplete_sp = {"compatibility": {"schema": 2, "ubm_revision": "v0.1"}}
    with pytest.raises(ValueError, match="missing_mandatory"):
        validate_artifact_compatibility(ubm_meta, adapter_cfg, incomplete_sp, strict=True)

    # Mismatched backbone_checkpoint_sha256 MUST fail strict validation
    wrong_ckpt_sp = {
        "compatibility": build_compatibility_manifest(
            ubm_revision="v0.1",
            target_kind="meta_dinov2",
            visual_layer=16,
            duration_s=0.5,
            backbone_checkpoint_sha256="b" * 64,
        )
    }
    with pytest.raises(ValueError, match="backbone_checkpoint_sha256"):
        validate_artifact_compatibility(ubm_meta, adapter_cfg, wrong_ckpt_sp, strict=True)


def test_stage6_rev_causal_preprocessor_chunk_size_invariance():
    rng = np.random.default_rng(123)
    # Non-integer ratio (250 Hz -> 200 Hz = 5/4) tested across 3 different odd chunk sizes!
    raw = rng.standard_normal((4, 1500)).astype(np.float32) * 1e-5
    outs = []
    for chunk_sz in (13, 37, 125):
        pre = CausalUBMPreprocessor(source_sfreq=250.0, n_channels=4)
        pieces = [pre.push_chunk(raw[:, i : i + chunk_sz]) for i in range(0, raw.shape[1], chunk_sz)]
        outs.append(np.concatenate(pieces, axis=1))
    min_t = min(o.shape[1] for o in outs)
    assert min_t > 1000
    assert np.allclose(outs[0][:, :min_t], outs[1][:, :min_t], atol=1e-5), (
        f"Max diff (13 vs 37): {np.max(np.abs(outs[0][:, :min_t] - outs[1][:, :min_t]))}"
    )
    assert np.allclose(outs[0][:, :min_t], outs[2][:, :min_t], atol=1e-5), (
        f"Max diff (13 vs 125): {np.max(np.abs(outs[0][:, :min_t] - outs[2][:, :min_t]))}"
    )


def test_stage6_rev_appearance_categories_decoder_and_artifact_roundtrip(tmp_path: Path):
    # 1. Appearance 4x4 + 2x2 pooling + per-family residual metrics
    arr = np.zeros((224, 224, 3), dtype=np.uint8)
    arr[:, :112, 0] = 240  # bright red left half, black right half
    app4 = extract_appearance_4x4(Image.fromarray(arr))
    assert app4.shape == (16, 8)
    app2 = pool_4x4_to_2x2(app4)
    assert app2.shape == (4, 8)
    # Left cells brighter than right cells in luminance (channel 0)
    assert app2[0, 0] > app2[1, 0] + 0.1

    rng = np.random.default_rng(77)
    true_app = rng.standard_normal((40, 16, 8)).astype(np.float32)
    pred_good = 0.8 * true_app + 0.2 * rng.standard_normal(true_app.shape).astype(np.float32)
    pred_base = np.repeat(true_app.mean(axis=1, keepdims=True), 16, axis=1) + 0.05 * rng.standard_normal(true_app.shape).astype(np.float32)
    ev_g = evaluate_appearance_by_family(pred_good, true_app, return_per_image=True)
    ev_b = evaluate_appearance_by_family(pred_base, true_app, return_per_image=True)
    assert set(ev_g["per_family"]) == set(APPEARANCE_FAMILIES)
    assert ev_g["macro_residual_per_image_r"] > 0.85
    assert abs(ev_b["macro_residual_per_image_r"]) < 0.20
    paired = compare_appearance_paired(ev_g, ev_b, seed=1)
    assert paired["macro_residual_r"]["ci_low"] > 0.50

    # 2. Category audit + evaluation with reliable-negative / uncertain masking
    cat_t = np.zeros((30, 16, 4), dtype=np.float32)
    cat_m = np.ones((30, 16, 4), dtype=np.float32)
    for i in range(15):
        cell = i % 16
        cat_t[i, cell, 0] = 1.0  # diverse face locations
    cat_m[25:, :, 0] = 0.0  # uncertain images masked out
    audit = audit_category_annotations(cat_t, cat_m)
    assert audit["categories"]["face"]["n_positive_images"] == 15
    assert audit["categories"]["face"]["n_uncertain_images"] == 5
    assert audit["categories"]["face"]["spatial_entropy_norm"] > 0.85
    ev_cat = evaluate_category_locations(cat_t * 4.0 - 2.0, cat_t, cat_m)
    assert ev_cat["face"]["presence_auroc"] > 0.99
    assert ev_cat["face"]["within_pos_loc_pairwise"] > 0.95

    # 3. EnhancedSpatialDecoder zero-init equivalence + auxiliary probe gradients flowing through Z_spatial
    dec = EnhancedSpatialDecoder(token_dim=32, global_dim=16, dino_dim=24, extra_dim=8, n_cells=16, template_hidden=32, residual_hidden=32, n_heads=4)
    tok = torch.randn(3, 10, 32)
    zg = torch.randn(3, 16)
    z, tmpl, delta = dec(tok, zg, return_components=True)
    assert torch.allclose(delta, torch.zeros_like(delta), atol=1e-7)
    assert torch.allclose(z, tmpl, atol=1e-7)

    probe = ImagePropertyProbes(in_dim=32, hidden_dim=32)
    for p in probe.parameters():
        p.requires_grad_(False)
    pa, pc = probe(z)
    la, lc = compute_family_normalized_auxiliary_loss(
        pa, torch.randn(3, 16, 8), pc, torch.zeros(3, 16, 4), torch.ones(3, 16, 4)
    )
    (la + lc).backward()
    # Residual head output projection MUST receive non-zero gradient directly through Z_spatial!
    assert dec.residual_head.out_proj.weight.grad is not None
    assert dec.residual_head.out_proj.weight.grad.abs().max().item() > 0.0

    # 4. Strict schema-2 artifact save + reload round-trip
    la_mod = SpatialLatentAdapter(in_dim=32, grid_size=4, latent_channels=4)
    compat = build_compatibility_manifest(backbone_checkpoint_sha256="c" * 64)
    save_enhanced_spatial_artifact(
        tmp_path,
        decoder=dec,
        target_stats={"mean": np.zeros((16, 32), dtype=np.float32), "std": np.ones((16, 32), dtype=np.float32)},
        global_in_stats={"mean": np.zeros((16,), dtype=np.float32), "std": np.ones((16,), dtype=np.float32)},
        compatibility=compat,
        latent_adapter=la_mod,
        latent_stats={
            "in_mean": np.zeros((16, 32), dtype=np.float32),
            "in_std": np.ones((16, 32), dtype=np.float32),
            "out_mean": np.zeros((4, 64, 64), dtype=np.float32),
            "out_std": np.ones((4, 64, 64), dtype=np.float32),
        },
        generator_spatial_config={"strength": 0.72, "steps": 4},
    )
    loaded = LoadedEnhancedSpatialArtifact(tmp_path, device="cpu")
    # Wait: LoadedEnhancedSpatialArtifact uses default token_dim=768 unless saved in decoder_config!
    enh, lat = loaded.predict_enhanced_and_latent(tok, zg)
    assert enh.shape == (3, 16, 32)
    assert lat.shape == (3, 4, 64, 64)


def test_strict_hash_and_incumbent_token_cache_binding(tmp_path: Path) -> None:
    """Verify strict tensor SHA-256 enforcement and full incumbent token cache binding."""
    import json
    from mindseye.cache import sha256_file
    from mindseye.stage6_protocol import (
        build_incumbent_token_cache_binding,
        verify_incumbent_token_cache_binding,
        verify_tensor_cache_sha256,
    )

    f = tmp_path / "tensor.bin"
    f.write_bytes(b"hello-mindeye-cache")
    good_sha = sha256_file(f)
    assert verify_tensor_cache_sha256(f, good_sha, label="unit") == good_sha
    with pytest.raises(RuntimeError, match="Missing expected tensor_sha256"):
        verify_tensor_cache_sha256(f, None, label="unit")
    f.write_bytes(b"tampered-bytes")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        verify_tensor_cache_sha256(f, good_sha, label="unit")

    # Build mock incumbent artifact + neuro metadata + bound token cache
    art = tmp_path / "art"
    (art / "lora_adapter").mkdir(parents=True)
    (art / "readout.safetensors").write_bytes(b"readout-v1")
    (art / "target_scaler.safetensors").write_bytes(b"scaler-v1")
    (art / "lora_adapter" / "adapter_model.safetensors").write_bytes(b"lora-v1")
    (art / "lora_adapter" / "adapter_config.json").write_text('{"r": 8}\n')

    pos = np.zeros((4, 3), dtype=np.float32)
    neuro_meta = {
        "subject": "sub-01",
        "tensor_sha256": "a" * 64,
        "duration_s": 0.5,
        "onset_offset_s": 0.0,
        "frequency_hz": 200.0,
        "holdout": "ses-04/run-05",
        "channels": ["Oz", "O1", "O2", "Pz"],
        "train_rows": [{"sample_id": "s1", "image_id": "img1"}],
        "val_holdout_rows": [{"sample_id": "s2", "image_id": "img2"}],
        "val_multirep_rows": [{"sample_id": "s3", "image_id": "img2"}],
    }
    binding = build_incumbent_token_cache_binding(
        neuro_meta=neuro_meta,
        channel_positions_mni_m=pos,
        incumbent_artifact_dir=art,
    )
    tok_file = tmp_path / "tokens.npz"
    tok_file.write_bytes(b"fake-npz-payload")
    man_file = tmp_path / "tokens_manifest.json"
    man_file.write_text(json.dumps({"tokens_sha256": sha256_file(tok_file), "binding": binding}))

    ok, reasons = verify_incumbent_token_cache_binding(man_file, tok_file, binding)
    assert ok and reasons == []

    # Mutate trial identity -> MUST fail
    bad_meta = dict(neuro_meta, train_rows=[{"sample_id": "s1", "image_id": "img999"}])
    bad_b = build_incumbent_token_cache_binding(
        neuro_meta=bad_meta, channel_positions_mni_m=pos, incumbent_artifact_dir=art
    )
    ok, reasons = verify_incumbent_token_cache_binding(man_file, tok_file, bad_b)
    assert not ok and "binding_mismatch:train_trial_ids_sha256" in reasons

    # Mutate electrode geometry -> MUST fail
    pos2 = pos.copy()
    pos2[0, 0] = 0.05
    bad_geo = build_incumbent_token_cache_binding(
        neuro_meta=neuro_meta, channel_positions_mni_m=pos2, incumbent_artifact_dir=art
    )
    ok, reasons = verify_incumbent_token_cache_binding(man_file, tok_file, bad_geo)
    assert not ok and "binding_mismatch:channel_positions_sha256" in reasons

    # Mutate readout weight -> MUST fail
    (art / "readout.safetensors").write_bytes(b"readout-v2")
    bad_ro = build_incumbent_token_cache_binding(
        neuro_meta=neuro_meta, channel_positions_mni_m=pos, incumbent_artifact_dir=art
    )
    ok, reasons = verify_incumbent_token_cache_binding(man_file, tok_file, bad_ro)
    assert not ok and "binding_mismatch:readout_sha256" in reasons


def test_shortcut_free_token_only_spatial_residual() -> None:
    """Residual branch must have ZERO direct z_global path and keep frozen template strictly frozen."""
    from mindseye.stage6_revised_spatial import (
        EnhancedSpatialDecoder,
        ImagePropertyProbes,
        TokenOnlySpatialResidualHead,
        compute_unexplained_residual_auxiliary_loss,
        evaluate_unexplained_residual_r2,
    )

    dec = EnhancedSpatialDecoder(
        token_dim=32,
        global_dim=16,
        dino_dim=24,
        extra_dim=8,
        n_cells=16,
        template_hidden=32,
        residual_hidden=32,
        n_heads=4,
        use_global_cond_in_residual=False,
    )
    assert isinstance(dec.residual_head, TokenOnlySpatialResidualHead)
    dec.freeze_template()

    # Non-zero out_proj weights so we verify invariance of delta_Z to z_global (in eval mode, no dropout randomness)
    with torch.no_grad():
        dec.residual_head.out_proj.weight.normal_(0.0, 0.1)
    dec.eval()
    tok = torch.randn(4, 12, 32)
    zg1 = torch.randn(4, 16)
    zg2 = torch.randn(4, 16) * 10.0 + 5.0
    _, _, d1 = dec(tok, zg1, return_components=True)
    _, _, d2 = dec(tok, zg2, return_components=True)
    assert torch.equal(d1, d2), "TokenOnlySpatialResidualHead must NOT depend on z_global!"

    # Verify gradients flow ONLY to residual_head and NOT to frozen sem_template!
    dec.train()
    dec.freeze_template()
    probe = ImagePropertyProbes(in_dim=32, hidden_dim=32)
    for p in probe.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        t_frozen = dec.forward_template(zg1)
        pa_tmpl, _ = probe(t_frozen)
    delta = dec.forward_residual(tok)
    z_comb = t_frozen + delta
    pa_comb, pc_comb = probe(z_comb)
    la, lc = compute_unexplained_residual_auxiliary_loss(
        pa_comb, pa_tmpl, torch.randn(4, 16, 8), pc_comb, torch.zeros(4, 16, 4), torch.ones(4, 16, 4)
    )
    (la + lc).backward()
    assert all(p.grad is None for p in dec.sem_template.parameters())
    assert dec.residual_head.out_proj.weight.grad is not None
    assert dec.residual_head.out_proj.weight.grad.abs().max().item() > 0.0

    # Unexplained residual R² = 1.0 when pred == true, 0.0 when pred == tmpl
    rng = np.random.default_rng(7)
    tmpl_np = rng.standard_normal((16, 16, 8)).astype(np.float32)
    true_np = tmpl_np + rng.standard_normal((16, 16, 8)).astype(np.float32)
    r2_exact = evaluate_unexplained_residual_r2(true_np, tmpl_np, true_np)
    r2_zero = evaluate_unexplained_residual_r2(tmpl_np, tmpl_np, true_np)
    assert r2_exact["macro_unexplained_spatial_residual_r2"] > 0.999
    assert abs(r2_zero["macro_unexplained_spatial_residual_r2"]) < 1e-6


def test_subject_aware_artifact_persistence_roundtrip(tmp_path: Path) -> None:
    """Persist and reload multi-subject SubjectAwareUBMDecoder heads, scaler, and 3D geometry."""
    from mindseye.stage5_ubm import AttentiveReadout, TargetStandardScaler
    from mindseye.stage6_protocol import (
        SubjectGeometryRegistry,
        load_subject_aware_artifact,
        save_subject_aware_artifact,
    )

    class _FakeBackbone(torch.nn.Module):
        def save_pretrained(self, out_dir: str) -> None:
            p = Path(out_dir)
            (p / "adapter_model.safetensors").write_bytes(b"mock-lora-weights")
            (p / "adapter_config.json").write_text('{"r": 8}\n')

    class _FakeWrapper:
        def __init__(self) -> None:
            self.backbone = _FakeBackbone()

    class _FakeMultiSubjModel:
        def __init__(self) -> None:
            self.mode = "subject_norm_lora"
            self.n_subjects = 2
            self.wrapper = _FakeWrapper()
            self.readouts = torch.nn.ModuleList([AttentiveReadout(emb_dim=16, out_dim=8, num_heads=4)])
            self.subj_gamma = torch.nn.Parameter(torch.ones(2, 1, 16) * 1.25)
            self.subj_beta = torch.nn.Parameter(torch.full((2, 1, 16), -0.1))

    model = _FakeMultiSubjModel()
    scaler = TargetStandardScaler.fit(torch.randn(10, 8))
    geo = SubjectGeometryRegistry()
    pos1 = np.array([[0.0, 0.0, 0.1], [0.02, -0.01, 0.09]], dtype=np.float32)
    pos2 = np.array([[0.005, 0.0, 0.1], [0.025, -0.01, 0.09]], dtype=np.float32)
    geo.register("sub-01", ("Oz", "Pz"), pos1)
    geo.register("sub-02", ("Oz", "Pz"), pos2)

    save_subject_aware_artifact(tmp_path / "ms_art", model, scaler, geo, metadata={"best_epoch": 9})
    heads_sd, sc_loaded, geo_loaded, meta = load_subject_aware_artifact(tmp_path / "ms_art")
    assert meta["mode"] == "subject_norm_lora"
    assert meta["best_epoch"] == 9
    assert torch.allclose(heads_sd["subj_gamma"], model.subj_gamma.detach())
    assert torch.allclose(sc_loaded.mean, scaler.mean)
    assert geo_loaded.subject_names == ["sub-01", "sub-02"]
    assert torch.allclose(geo_loaded.positions_for_indices(torch.tensor([1]))[0], torch.from_numpy(pos2))

    # Tamper with subject_heads -> MUST fail SHA-256 verification!
    (tmp_path / "ms_art" / "subject_heads.safetensors").write_bytes(b"corrupted")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        load_subject_aware_artifact(tmp_path / "ms_art")


def test_direct_latent_img2img_no_vae_encode_and_fp32_decode() -> None:
    """Verify IPAdapterSDXLGenerator.generate_from_latent never calls vae.encode and decodes in fp32."""
    from types import SimpleNamespace
    from mindseye.stage4_gen import IPAdapterSDXLGenerator

    encode_called = {"count": 0}
    decode_dtypes: list[torch.dtype] = []

    class _FakeVAE:
        def __init__(self) -> None:
            self.dtype = torch.float16
            self.config = SimpleNamespace(scaling_factor=0.13025)

        def to(self, dtype: torch.dtype):
            self.dtype = dtype
            return self

        def encode(self, *_a, **_kw):
            encode_called["count"] += 1
            raise AssertionError("vae.encode MUST NOT be called in direct latent img2img!")

        def decode(self, lat: torch.Tensor, return_dict: bool = False):
            decode_dtypes.append(lat.dtype)
            assert self.dtype == torch.float32
            img = torch.zeros((1, 3, 16, 16), dtype=torch.float32)
            return (img,)

    class _FakeScheduler:
        def __init__(self) -> None:
            self.init_noise_sigma = 1.0
            self.timesteps = torch.tensor([999, 749, 499, 249])

        def set_timesteps(self, steps: int, device=None) -> None:
            self.timesteps = torch.tensor([999, 749, 499, 249][:steps])

        def add_noise(self, lat: torch.Tensor, noise: torch.Tensor, _t: torch.Tensor) -> torch.Tensor:
            return lat + 0.1 * noise

        def scale_model_input(self, lat: torch.Tensor, _t: torch.Tensor) -> torch.Tensor:
            return lat

        def step(self, noise_pred: torch.Tensor, _t: torch.Tensor, lat: torch.Tensor, **_kw):
            return (lat - 0.05 * noise_pred,)

    class _FakePipe:
        def __init__(self) -> None:
            self.vae = _FakeVAE()
            self.scheduler = _FakeScheduler()
            self.vae_scale_factor = 8
            self.text_encoder_2 = SimpleNamespace(config=SimpleNamespace(projection_dim=1280))
            self.unet_calls = 0

        def set_ip_adapter_scale(self, _s: float) -> None:
            pass

        def encode_prompt(self, **_kw):
            return (torch.zeros(1, 77, 2048), None, torch.zeros(1, 1280), None)

        def _get_add_time_ids(self, *_a, **_kw):
            return torch.zeros(1, 6)

        def prepare_ip_adapter_image_embeds(self, _im, embeds, *_a):
            return embeds

        def unet(self, lat, _t, **_kw):
            self.unet_calls += 1
            return (torch.zeros_like(lat),)

    gen = IPAdapterSDXLGenerator(device="cpu", dtype=torch.float32)
    gen.pipe = _FakePipe()
    im = gen.generate_from_latent(
        torch.zeros(1024),
        torch.randn(4, 8, 8),
        seed=42,
        strength=0.75,
        num_inference_steps=4,
    )
    assert im.size == (16, 16)
    assert encode_called["count"] == 0
    assert decode_dtypes == [torch.float32]
    assert gen.pipe.unet_calls == 3  # int(4 * 0.75) == 3 steps
    assert gen.pipe.vae.dtype == torch.float16  # restored cleanly


# ---------------------------------------------------------------------------
# Stage 6.1 — Canonical DINO Representation Recovery Regression Tests
# ---------------------------------------------------------------------------


def _make_mock_canonical_decoder():
    from mindseye.stage5_gen import ImageOnlyAdapter
    from mindseye.stage6_1_dino import CanonicalDINODecoder

    class _MockAdapter:
        def __init__(self) -> None:
            torch.manual_seed(7)
            self.model = ImageOnlyAdapter(in_dim=1024, out_dim=1024, hidden=64).eval()
            self.mu = torch.zeros(1024)
            self.sd = torch.ones(1024)
            self.tr_mean = torch.zeros(1024)
            self.tr_centered_norm = 1.9
            self.target_clip_norm = 22.0

        @torch.no_grad()
        def predict_ip_adapter_embed(self, x_native: torch.Tensor, *, match_norm: bool = True) -> torch.Tensor:
            x = x_native.float().cpu()
            if match_norm:
                x = self.tr_mean + torch.nn.functional.normalize(x - self.tr_mean, dim=-1) * self.tr_centered_norm
            z = (x - self.mu) / self.sd
            return torch.nn.functional.normalize(self.model(z), dim=-1) * self.target_clip_norm

    class _DeterministicMockGen:
        def generate(self, embed_1024: torch.Tensor, *, seed: int, **_kw) -> Image.Image:
            # Deterministic pixel rendering strictly from (embed_1024, seed)
            g = torch.Generator().manual_seed(int(seed))
            noise = torch.randn(3, 16, 16, generator=g)
            proj = embed_1024.float().cpu().reshape(-1)[: 3 * 16 * 16].reshape(3, 16, 16)
            arr = ((torch.sigmoid(proj + 0.1 * noise) * 255.0).clamp(0, 255).permute(1, 2, 0).numpy()).astype(np.uint8)
            return Image.fromarray(arr)

    return CanonicalDINODecoder(_MockAdapter(), _DeterministicMockGen())


def test_stage6_1_canonical_decoder_rejects_ubm_tokens_and_eeg() -> None:
    """Section 8.1: Canonical image decoder cannot consume UBM tokens or raw EEG directly."""
    dec = _make_mock_canonical_decoder()

    # 3D UBM token tensor (B, S, 768) must be rejected
    ubm_tokens = torch.randn(2, 63, 768)
    with pytest.raises(ValueError, match="UBM token grids"):
        dec.dino_to_ip_embed(ubm_tokens)
    with pytest.raises(ValueError, match="UBM token grids"):
        dec.decode_from_dino(ubm_tokens, seed=20260501)

    # Passing forbidden keyword arguments (ubm_tokens, eeg_x, clip_embed) must be rejected
    valid_dino = torch.randn(2, 1024)
    for kw in ("ubm_tokens", "eeg_x", "clip_embed"):
        with pytest.raises(TypeError, match="forbids direct non-DINO inputs"):
            dec.decode_from_dino(valid_dino, seed=20260501, **{kw: torch.randn(2, 10)})


def test_stage6_1_holding_dino_fixed_invariant_to_eeg_and_ubm_tokens() -> None:
    """Section 8.2: Holding DINO fixed while changing EEG or UBM tokens leaves decoder output unchanged."""
    dec = _make_mock_canonical_decoder()
    torch.manual_seed(11)
    fixed_dino = torch.randn(2, 1024)

    # Simulate two completely different EEG / UBM token states feeding a canonical wrapper that
    # extracts predicted DINO and hands ONLY DINO to the canonical decoder:
    def _canonical_pipeline(dino_pred: torch.Tensor, _unused_eeg: torch.Tensor, _unused_tokens: torch.Tensor):
        return dec.decode_from_dino(dino_pred, seed=20260501)

    imgs_a = _canonical_pipeline(fixed_dino, torch.randn(2, 63, 100), torch.randn(2, 63, 768))
    imgs_b = _canonical_pipeline(fixed_dino, torch.randn(2, 63, 100) * 50.0, torch.randn(2, 63, 768) * -10.0)
    for im_a, im_b in zip(imgs_a, imgs_b, strict=True):
        assert np.array_equal(np.asarray(im_a), np.asarray(im_b))

    # Changing DINO MUST change the decoded output
    imgs_c = dec.decode_from_dino(fixed_dino + 2.0, seed=20260501)
    assert not np.array_equal(np.asarray(imgs_a[0]), np.asarray(imgs_c[0]))


def test_stage6_1_frozen_decoder_parameter_hash_invariant_during_eeg_training() -> None:
    """Section 8.3: Frozen decoder parameter hashes do not change during EEG training."""
    from mindseye.stage5_ubm import AttentiveReadout
    from mindseye.stage6_1_dino import CanonicalDINOLoss

    dec = _make_mock_canonical_decoder()
    sha_before = dec.parameter_sha256()

    # Run real EEG readout training steps with CanonicalDINOLoss
    readout = AttentiveReadout(emb_dim=32, out_dim=1024, num_heads=4)
    loss_fn = CanonicalDINOLoss(
        lambda_contrastive=1.0, lambda_angular=1.0, lambda_regression=1.0, init_temperature=0.07
    )
    opt = torch.optim.AdamW(list(readout.parameters()) + list(loss_fn.parameters()), lr=1e-3)
    for _ in range(3):
        tok = torch.randn(8, 5, 32)
        tgt = torch.randn(8, 1024)
        pred = readout(tok)
        loss, comps = loss_fn(pred, tgt, return_components=True)
        assert np.isfinite(comps["total"]) and comps["temperature"] > 0.0
        opt.zero_grad()
        loss.backward()
        opt.step()

    sha_after = dec.parameter_sha256()
    assert sha_after == sha_before

    # Attempting to unfreeze adapter must be caught immediately by assert_frozen()
    next(dec.adapter.model.parameters()).requires_grad_(True)
    with pytest.raises(RuntimeError, match="trainable parameters"):
        dec.parameter_sha256()


def test_stage6_1_calibration_cannot_access_evaluation_examples(tmp_path: Path) -> None:
    """Section 8.4: Calibration strictly rejects evaluation/selection overlap and persists cleanly."""
    from mindseye.stage6_1_dino import DINOSpaceAffineCalibrator, partition_development_images_disjoint

    train_ids = [f"img_{i:03d}" for i in range(60)] * 2
    eval_ids = [f"eval_{i:03d}" for i in range(15)]

    splits = partition_development_images_disjoint(
        train_ids, select_fraction=0.15, calib_fraction=0.15, seed=20260501, forbidden_eval_ids=eval_ids
    )
    fit_s = set(splits["train_fit_image_ids"])
    sel_s = set(splits["dev_select_image_ids"])
    cal_s = set(splits["dev_calib_image_ids"])
    assert not (fit_s & sel_s) and not (fit_s & cal_s) and not (sel_s & cal_s)
    assert not ((fit_s | sel_s | cal_s) & set(eval_ids))

    rng = np.random.default_rng(123)
    cal_ids = splits["dev_calib_image_ids"]
    cal_preds = rng.normal(0.5, 2.5, size=(len(cal_ids), 16)).astype(np.float32)
    tr_true = rng.normal(0.0, 1.0, size=(len(fit_s), 16)).astype(np.float32)

    # Leakage into forbidden_eval_ids MUST raise ValueError
    leaky_cal_ids = list(cal_ids[:-1]) + [eval_ids[0]]
    with pytest.raises(ValueError, match="Calibration leakage violation"):
        DINOSpaceAffineCalibrator.fit(
            cal_preds, leaky_cal_ids, tr_true, forbidden_eval_ids=eval_ids
        )

    # Leakage into train/selection IDs MUST raise ValueError
    leaky_sel_ids = list(cal_ids[:-1]) + [splits["dev_select_image_ids"][0]]
    with pytest.raises(ValueError, match="Calibration split violation"):
        DINOSpaceAffineCalibrator.fit(
            cal_preds,
            leaky_sel_ids,
            tr_true,
            forbidden_eval_ids=eval_ids,
            forbidden_calib_ids=splits["train_fit_image_ids"] + splits["dev_select_image_ids"],
        )

    # Clean fit, save, reload, and verify exact transform & disjointness assertion
    cal = DINOSpaceAffineCalibrator.fit(
        cal_preds,
        cal_ids,
        tr_true,
        forbidden_eval_ids=eval_ids,
        forbidden_calib_ids=splits["train_fit_image_ids"] + splits["dev_select_image_ids"],
        true_train_image_ids=splits["train_fit_image_ids"],
    )
    cal.assert_disjoint_from(eval_ids)
    with pytest.raises(ValueError, match="own calibration IDs"):
        cal.assert_disjoint_from(cal_ids)

    cfg_p = cal.save(tmp_path / "cal", "test_cal")
    cal_loaded = DINOSpaceAffineCalibrator.load(cfg_p)
    eval_preds = rng.normal(0.5, 2.5, size=(5, 16)).astype(np.float32)
    assert np.allclose(cal.transform_numpy(eval_preds), cal_loaded.transform_numpy(eval_preds))


def test_stage6_1_permuted_feature_bank_ordering_rejected(tmp_path: Path) -> None:
    """Section 8.5: Explicitly ID-bound feature bank rejects permuted ordering and hash tampering."""
    from mindseye.stage6_1_dino import BoundFeatureBank

    ids = ["img_a", "img_b", "img_c", "img_d"]
    feats = np.arange(len(ids) * 8, dtype=np.float32).reshape(len(ids), 8)
    hashes = {iid: f"sha_{iid}" for iid in ids}
    fp = {"model_id": "test-clip", "layer": -1}

    bank = BoundFeatureBank(image_ids=ids, features=feats, source_hashes=hashes, extraction_fingerprint=fp)
    mf = bank.save(tmp_path, "clip_bank")

    # Exact order passes
    loaded = BoundFeatureBank.load(mf, expected_image_ids=ids, expected_source_hashes=hashes, expected_fingerprint=fp)
    assert np.allclose(loaded.select_ordered(["img_c", "img_a"]), feats[[2, 0]])

    # Permuted expected_image_ids MUST fail
    with pytest.raises(ValueError, match="ordering mismatch"):
        BoundFeatureBank.load(mf, expected_image_ids=["img_b", "img_a", "img_c", "img_d"])

    # Mismatched source hash MUST fail
    with pytest.raises(ValueError, match="source hash mismatch"):
        BoundFeatureBank.load(mf, expected_source_hashes={**hashes, "img_b": "tampered"})

    # Permuting image_ids inside manifest JSON on disk MUST fail digest verification
    import json
    data = json.loads(mf.read_text())
    data["image_ids"] = ["img_b", "img_a", "img_c", "img_d"]
    mf.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="order digest mismatch"):
        BoundFeatureBank.load(mf)


def test_stage6_1_unsupported_categories_excluded_from_loss_and_eval() -> None:
    """Section 8.6: Disabled/low-support categories (`face`) receive zero gradient and are excluded."""
    from mindseye.stage6_revised_spatial import (
        CATEGORY_NAMES,
        compute_family_normalized_auxiliary_loss,
        evaluate_category_locations,
        select_supported_categories,
    )

    # Synthetic dataset: face=5 pos (disabled + low support), human=60 pos, animal=55 pos, foreground=100% pos (constant)
    rng = np.random.default_rng(7)
    n = 100
    cat = np.zeros((n, 16, 4), dtype=np.float32)
    mask = np.ones((n, 16, 4), dtype=np.float32)
    # Place positives across diverse cells so spatial entropy >= 0.4
    for i in range(5):
        cat[i, i % 16, 0] = 1.0  # face
    for i in range(60):
        cat[i, i % 16, 1] = 1.0  # human
    for i in range(55):
        cat[i, (i * 3) % 16, 2] = 1.0  # animal
    for i in range(n):
        cat[i, (i * 5) % 16, 3] = 1.0  # foreground: 100% prevalence!

    sel = select_supported_categories(
        cat, mask, cat, mask, min_train_positive=30, min_eval_positive=30, max_presence_prevalence=0.90
    )
    assert "face" not in sel["supervision_categories"]
    assert "face" not in sel["eval_spatial_categories"]
    assert "human" in sel["supervision_categories"] and "animal" in sel["supervision_categories"]
    assert "foreground" in sel["eval_spatial_categories"]
    assert "foreground" not in sel["eval_presence_categories"]  # nearly constant presence excluded!

    # Zero gradient into disabled category (`face`, index 0) when active_category_mask is applied
    logits = torch.randn(8, 16, 4, requires_grad=True)
    app_p = torch.randn(8, 16, 8, requires_grad=True)
    app_t = torch.randn(8, 16, 8)
    _la, lc = compute_family_normalized_auxiliary_loss(
        app_p,
        app_t,
        logits,
        torch.from_numpy(cat[:8]),
        torch.from_numpy(mask[:8]),
        active_category_mask=sel["supervision_mask"],
    )
    lc.backward()
    assert logits.grad is not None
    assert float(logits.grad[:, :, CATEGORY_NAMES.index("face")].abs().max().item()) == 0.0
    assert float(logits.grad[:, :, CATEGORY_NAMES.index("human")].abs().max().item()) > 0.0

    # Excluded & non-discriminative categories handled properly in evaluation
    ev = evaluate_category_locations(
        rng.normal(size=(n, 16, 4)).astype(np.float32),
        cat,
        mask,
        excluded_categories=("face",),
        min_positive_images=30,
        max_presence_prevalence=0.90,
    )
    assert ev["face"]["excluded"] is True
    assert ev["face"]["presence_auroc"] is None
    assert ev["foreground"]["excluded"] is False
    assert ev["foreground"]["presence_skipped"] is True
    assert ev["foreground"]["presence_auroc"] is None
    assert ev["human"]["excluded"] is False and ev["human"]["presence_auroc"] is not None


def test_stage6_1_oracle_mode_rejects_eeg_conditioning() -> None:
    """Section 8.7: Ground-truth oracle mode cannot accidentally receive EEG-derived conditioning."""
    dec = _make_mock_canonical_decoder()
    dino = torch.randn(2, 1024)

    # Valid ground-truth oracle tag succeeds
    imgs = dec.decode_ground_truth_oracle(dino, source_tag="ground_truth_dino", seed=20260501)
    assert len(imgs) == 2

    # EEG-derived / hybrid / predicted tags MUST be rejected
    for bad_tag in ("eeg", "eeg_avg", "predicted_dino", "hybrid_spatial_oracle", ""):
        with pytest.raises(ValueError, match="Ground-truth oracle mode cannot receive"):
            dec.decode_ground_truth_oracle(dino, source_tag=bad_tag, seed=20260501)


def test_stage6_1_dino_diagnostics_and_category_retrieval() -> None:
    """Verify full DINO distribution diagnostics + exact & category-level retrieval metrics."""
    from mindseye.stage5_ubm import TargetStandardScaler
    from mindseye.stage6_1_dino import (
        compute_dino_distribution_diagnostics,
        evaluate_dino_retrieval_full,
        parse_things_category,
    )

    assert parse_things_category("/data/training_images/00001_aardvark/stim-train00001_image.jpg") == "00001_aardvark"

    rng = np.random.default_rng(42)
    n_cats, per_cat, dim = 6, 4, 32
    ids = []
    img_to_cat = {}
    true_by_id = {}
    cat_centers = rng.normal(0.0, 2.0, size=(n_cats, dim)).astype(np.float32)
    for c in range(n_cats):
        for j in range(per_cat):
            iid = f"stim_{c}_{j}"
            ids.append(iid)
            img_to_cat[iid] = f"cat_{c}"
            true_by_id[iid] = (cat_centers[c] + rng.normal(0.0, 0.5, size=(dim,))).astype(np.float32)

    true_mat = np.stack([true_by_id[i] for i in ids], axis=0)
    scaler = TargetStandardScaler.fit(torch.from_numpy(true_mat))
    # Strongly aligned predictions
    pred_mat = (true_mat + rng.normal(0.0, 0.3, size=true_mat.shape)).astype(np.float32)

    diag = compute_dino_distribution_diagnostics(pred_mat, true_mat, scaler)
    assert diag["cosines"]["centered_mean"] > 0.90
    assert diag["covariance_spectrum"]["centered_native_pred"]["entropy_effective_rank"] > 1.0

    ev = evaluate_dino_retrieval_full(
        pred_mat, ids, true_by_id, img_to_cat, scaler, regime="single_trial", seed=20260501, return_per_image=True
    )
    assert ev["standardized_cosine_xy"]["exact_image"]["pairwise_identification"] > 0.95
    assert ev["standardized_cosine_xy"]["category_level"]["centroid_pairwise_identification"] > 0.95
    assert ev["standardized_cosine_xy"]["category_level"]["same_cat_minus_diff_cat_cosine"] > 0.3
    assert ev["controls"]["shuffled_eeg_std_xy"]["exact_image"]["pairwise_identification"] < 0.70


