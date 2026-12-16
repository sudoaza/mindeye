"""Contract & regression tests for Stage 6.2 — Canonical Native-RAE Reconstruction."""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_stage6_2_native_rae as s62
import run_stage6_3_amplitude_recovery as s63
import run_stage6_4_directional_dino as s64
import run_stage6_5_capacity_and_scaleup as s65
import run_stage6_6_basis_and_lora as s66
import train_stage3f_recovery as f3
from mindseye.datasets.recordings import Presentation, RecordingManifest
from mindseye.generation.recovery_rae import RELEASES
from mindseye.inference.retrieval import pairwise_two_way
from mindseye.models.reconstruction_first import (
    PCABasisOutProj,
    PCABasisReconstructionReadout,
    ReconstructionFirstReadout,
    centered_global_cosine_loss,
    compute_reference_rms,
    decompose,
    multiscale_rgb_l1_loss,
    normalize_global_only_delta,
    normalize_native_delta,
    project_native_targets_onto_basis,
    rms,
    spatial_patch_cosine_loss,
    symmetric_global_infonce_loss,
    symmetric_spatial_4x4_infonce_loss,
)
from mindseye.stage6_2_rae import (
    BoundNativeRAETargetBank,
    apply_scalar_amplitude_gains,
    assert_all_frozen,
    assert_finite_gradients,
    build_rotating_epoch_trial_schedule,
    build_ubm_token_binding,
    decode_raw_with_stats,
    derange_by_image_id,
    deterministic_seed,
    effective_rank_from_vectors,
    evaluate_stage6_2_promotion_gate,
    evaluate_stage6_3_verification_gate,
    evaluate_stage6_4_promotion_gate,
    evaluate_stage6_5_capacity_decision,
    fit_channel_pca_streaming,
    fit_reference_indexed,
    fit_scalar_amplitude_gains_streaming,
    inspect_readout_capacity,
    load_bound_ubm_tokens,
    load_pca_readout_checkpoint,
    model_state_dict_sha256,
    paired_image_bootstrap_ci,
    per_image_pairwise_two_way,
    project_native_latents_onto_basis,
    reconstruct_calibrated_grid,
    reshape_ubm_tokens,
    sample_train_matched_random_tokens,
    save_bound_ubm_tokens,
    save_pca_readout_checkpoint,
    select_stage6_3_amplitude_gains,
    set_ubm_lora_trainable,
    stage6_4_selection_score,
    stage6_6_selection_score,
    tensor_sha256,
    verify_and_reshape_ubm_tokens,
    verify_disjoint_content_hashes,
    verify_official_test_exclusion,
    verify_pca_basis_readout_equivalence,
    verify_ubm_lora_freeze_contract,
)


def _toy_ubm_forward(order: str, patch_size: int = 100, dim: int = 16):
    """Toy UBM token producer with exact channel_then_time, time_then_channel, or scrambled order."""

    def forward(x: torch.Tensor, _pos: torch.Tensor) -> torch.Tensor:
        b, c, s = x.shape
        t = (s + patch_size - 1) // patch_size
        pad = t * patch_size - s
        xp = torch.nn.functional.pad(x, (0, pad)) if pad > 0 else x
        patches = xp.reshape(b, c, t, patch_size)
        # Each token depends strongly on its own (c, t) patch + mild cross-token mixing
        feat = patches.mean(dim=-1, keepdim=True).expand(b, c, t, dim)
        mixed = feat + 0.05 * feat.mean(dim=(1, 2), keepdim=True)
        if order == "channel_then_time":
            return mixed.reshape(b, c * t, dim)
        if order == "time_then_channel":
            return mixed.transpose(1, 2).reshape(b, t * c, dim)
        if order == "scrambled":
            flat = mixed.reshape(b, c * t, dim)
            return flat.flip(1)
        raise ValueError(order)

    return forward


@pytest.mark.parametrize("n_channels,n_samples,order", [(7, 100, "channel_then_time"), (63, 100, "channel_then_time"), (9, 200, "channel_then_time"), (9, 200, "time_then_channel")])
def test_ubm_token_ordering_verification_and_reshape(n_channels, n_samples, order):
    rng = torch.Generator().manual_seed(17)
    x = torch.randn(2, n_channels, n_samples, generator=rng)
    pos = torch.randn(2, n_channels, 3, generator=rng)
    fn = _toy_ubm_forward(order=order, patch_size=100, dim=16)
    geom = verify_and_reshape_ubm_tokens(fn, x, pos, patch_size=100, expected_dim=16)
    assert geom["n_channels"] == n_channels
    assert geom["n_times"] == (n_samples + 99) // 100
    assert geom["token_dim"] == 16
    assert geom["token_order"] == order

    tok3d = fn(x, pos)
    tok4d = reshape_ubm_tokens(tok3d, geom["n_channels"], geom["n_times"], geom["token_order"])
    assert tok4d.shape == (2, n_channels, geom["n_times"], 16)
    # Perturbing (c=2, t=last) must change tok4d[:, 2, -1] the most regardless of native flattening order
    x2 = x.clone()
    t_last = geom["n_times"] - 1
    x2[:, 2, t_last * 100 : (t_last + 1) * 100] += 10.0
    tok4d_p = reshape_ubm_tokens(fn(x2, pos), geom["n_channels"], geom["n_times"], geom["token_order"])
    deltas = (tok4d_p[0] - tok4d[0]).norm(dim=-1)
    peak_flat = int(deltas.reshape(-1).argmax().item())
    assert divmod(peak_flat, geom["n_times"]) == (2, t_last)


def test_ubm_token_ordering_rejects_scrambled_and_nonfinite():
    x = torch.randn(2, 5, 200)
    pos = torch.randn(2, 5, 3)
    with pytest.raises(ValueError, match="Ambiguous|ordering"):
        verify_and_reshape_ubm_tokens(_toy_ubm_forward("scrambled", 100, 16), x, pos, patch_size=100, expected_dim=16)
    x_bad = x.clone()
    x_bad[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        verify_and_reshape_ubm_tokens(_toy_ubm_forward("channel_then_time", 100, 16), x_bad, pos, patch_size=100, expected_dim=16)


def test_bound_rae_target_bank_roundtrip_and_tamper_rejection(tmp_path):
    exp_model, exp_rev, _, exp_wsha = RELEASES["large"]
    ids = [f"img_{i:03d}" for i in range(6)]
    hashes = {i: f"hash_{i}" for i in ids}
    grids = torch.randn(6, 4, 2, 2, dtype=torch.float16)

    bank = BoundNativeRAETargetBank(
        image_ids=ids,
        grids=grids,
        source_hashes=hashes,
        model_id=exp_model,
        revision=exp_rev,
        weights_sha256=exp_wsha,
    )
    mp = bank.save(tmp_path / "rae", shard_size=2)
    loaded = BoundNativeRAETargetBank.load(
        mp,
        expected_image_ids=ids,
        expected_source_hashes=hashes,
        expected_latent_shape=(4, 2, 2),
    )
    torch.testing.assert_close(loaded.grids, grids)
    idx = loaded.indices_for(["img_005", "img_001", "img_005"])
    gathered = loaded.gather_fp32(idx, "cpu")
    torch.testing.assert_close(gathered[0], grids[5].float())
    torch.testing.assert_close(gathered[1], grids[1].float())
    torch.testing.assert_close(gathered[2], grids[5].float())

    # Reject permuted IDs
    with pytest.raises(ValueError, match="image_ids mismatch"):
        BoundNativeRAETargetBank.load(
            mp, expected_image_ids=list(reversed(ids)), expected_source_hashes=hashes, expected_latent_shape=(4, 2, 2)
        )
    # Reject changed source hash
    bad_hashes = dict(hashes)
    bad_hashes["img_000"] = "tampered"
    with pytest.raises(ValueError, match="source_sha256 mismatch"):
        BoundNativeRAETargetBank.load(
            mp, expected_image_ids=ids, expected_source_hashes=bad_hashes, expected_latent_shape=(4, 2, 2)
        )
    # Reject wrong model revision
    with pytest.raises(ValueError, match="Incompatible RAE target bank"):
        BoundNativeRAETargetBank.load(
            mp,
            expected_image_ids=ids,
            expected_source_hashes=hashes,
            expected_revision="deadbeef" * 5,
            expected_latent_shape=(4, 2, 2),
        )
    # Reject tampered shard file
    shard0 = tmp_path / "rae" / "rae_large_part-000.safetensors"
    shard0.write_bytes(shard0.read_bytes()[:-1] + b"\x00")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        BoundNativeRAETargetBank.load(
            mp, expected_image_ids=ids, expected_source_hashes=hashes, expected_latent_shape=(4, 2, 2)
        )


def test_bound_ubm_token_cache_roundtrip_and_tamper_rejection(tmp_path):
    pos = torch.randn(7, 3)
    geom = {"n_channels": 7, "n_times": 1, "token_dim": 8, "token_order": "channel_then_time"}
    split_ids = {
        "train_fit": [("s0", "img0"), ("s1", "img1"), ("s2", "img2")],
        "dev_select": [("s3", "img3"), ("s4", "img4")],
    }
    binding = build_ubm_token_binding(
        backbone_name="r1",
        backbone_checkpoint_sha256="a" * 64,
        backbone_state_sha256="b" * 64,
        neuro_cache_sha256="c" * 64,
        preprocessing_digest="d" * 64,
        channel_names=[f"Ch{i}" for i in range(7)],
        channel_positions_mni_m=pos,
        split_trial_identities=split_ids,
        token_geometry=geom,
    )
    tokens = {
        "train_fit": torch.randn(3, 7, 1, 8, dtype=torch.float16),
        "dev_select": torch.randn(2, 7, 1, 8, dtype=torch.float16),
    }
    mp, stp, _ = save_bound_ubm_tokens(tmp_path, "r1_tokens", tokens, binding)
    loaded, _ = load_bound_ubm_tokens(mp, binding, expected_counts={"train_fit": 3, "dev_select": 2})
    torch.testing.assert_close(loaded["train_fit"], tokens["train_fit"])

    # Reject channel order change
    bad_binding = dict(binding)
    bad_binding["channel_names"] = list(reversed(binding["channel_names"]))
    with pytest.raises(ValueError, match="binding mismatch"):
        load_bound_ubm_tokens(mp, bad_binding)

    # Reject backbone hash change
    bad_bb = dict(binding)
    bad_bb["backbone_checkpoint_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="binding mismatch"):
        load_bound_ubm_tokens(mp, bad_bb)

    # Reject tampered safetensors file
    stp.write_bytes(stp.read_bytes()[:-1] + b"\xff")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_bound_ubm_tokens(mp, binding)


def test_verify_disjoint_content_hashes_rejects_id_and_jpeg_overlap():
    ok = verify_disjoint_content_hashes(
        {"train_fit": ["a", "b"], "dev_select": ["c"], "eval": ["d", "e"]},
        {"a": "h1", "b": "h2", "c": "h3", "d": "h4", "e": "h5"},
    )
    assert ok["zero_image_id_overlap"] and ok["zero_content_sha256_overlap"]

    # Reject image_id overlap
    with pytest.raises(ValueError, match="Image-ID overlap"):
        verify_disjoint_content_hashes(
            {"train_fit": ["a", "b"], "eval": ["b", "c"]},
            {"a": "h1", "b": "h2", "c": "h3"},
        )

    # Reject distinct image_ids with identical JPEG content hash across train and eval
    with pytest.raises(ValueError, match="JPEG content-SHA256 overlap"):
        verify_disjoint_content_hashes(
            {"train_fit": ["a", "b"], "eval": ["c", "d"]},
            {"a": "h1", "b": "h_dup", "c": "h_dup", "d": "h4"},
        )


def test_fit_reference_indexed_matches_materialized_exact():
    torch.manual_seed(0)
    x = torch.randn(10, 5, 1, 8, dtype=torch.float16)
    y_unique = torch.randn(4, 6, 4, 4, dtype=torch.float16)
    y_idx = torch.tensor([0, 1, 2, 3, 0, 1, 2, 0, 3, 1], dtype=torch.long)
    y_mat = y_unique.index_select(0, y_idx)

    kwargs = dict(n_channels=5, n_times=1, in_dim=8, out_dim=6, grid_size=4, d_model=16, n_heads=2, n_layers=1)
    torch.manual_seed(42)
    m_mat = ReconstructionFirstReadout(**kwargs)
    torch.manual_seed(42)
    m_idx = ReconstructionFirstReadout(**kwargs)

    m_mat.fit_reference(x, y_mat, batch_size=3)
    fit_reference_indexed(m_idx, x, y_unique, y_idx, batch_size=3)

    for attr in ("x_mean", "x_scale", "y_mean", "var_global", "var_spatial"):
        torch.testing.assert_close(getattr(m_idx, attr), getattr(m_mat, attr), atol=1e-6, rtol=1e-6)


def test_two_scalar_amplitude_gains_exact_recovery_zero_denom_and_nonnegative():
    torch.manual_seed(7)
    kwargs = dict(n_channels=4, n_times=1, in_dim=8, out_dim=6, grid_size=4, d_model=16, n_heads=2, n_layers=1)
    model = ReconstructionFirstReadout(**kwargs).eval()
    model.y_mean.copy_(torch.randn_like(model.y_mean))
    model.var_global.copy_(torch.rand_like(model.var_global) + 0.5)
    model.var_spatial.copy_(torch.rand_like(model.var_spatial) + 0.5)

    x_cal = torch.randn(8, 4, 1, 8)
    with torch.no_grad():
        pred_delta = model.predict_delta(x_cal)
    pg, ps = decompose(pred_delta)
    # Construct target with exact true gains: global=2.5, spatial=1.75
    y_target = model.y_mean + 2.5 * pg + 1.75 * ps
    y_idx = torch.arange(len(x_cal))
    gains = fit_scalar_amplitude_gains_streaming(model, x_cal, y_target, y_idx, batch_size=3)
    assert gains["gain_global"] == pytest.approx(2.5, rel=1e-5)
    assert gains["gain_spatial"] == pytest.approx(1.75, rel=1e-5)

    z = reconstruct_calibrated_grid(model.y_mean, pred_delta, gains["gain_global"], gains["gain_spatial"])
    torch.testing.assert_close(z, y_target, atol=1e-5, rtol=1e-5)

    # Negative correlation must clamp to exactly 0.0
    y_neg = model.y_mean - 3.0 * pg - 2.0 * ps
    gains_neg = fit_scalar_amplitude_gains_streaming(model, x_cal, y_neg, y_idx, batch_size=4)
    assert gains_neg["gain_global"] == 0.0
    assert gains_neg["gain_spatial"] == 0.0

    # Zero denominator (pred_delta == 0) must return exactly 0.0 without NaN
    with torch.no_grad():
        model.out_proj.weight.zero_()
        model.out_proj.bias.zero_()
    gains_zero = fit_scalar_amplitude_gains_streaming(model, x_cal, y_target, y_idx, batch_size=4)
    assert gains_zero["gain_global"] == 0.0 and gains_zero["gain_spatial"] == 0.0
    assert gains_zero["den_global"] == 0.0 and gains_zero["den_spatial"] == 0.0


def test_train_or_reuse_readout_identical_init_selection_tiebreak_and_reload(tmp_path, monkeypatch):
    torch.manual_seed(11)
    x_tr = torch.randn(12, 4, 1, 8, dtype=torch.float16)
    x_sel = torch.randn(6, 4, 1, 8, dtype=torch.float16)
    y_u = torch.randn(8, 6, 4, 4, dtype=torch.float16)
    y_tr_idx = torch.arange(12) % 8
    y_sel_idx = torch.arange(6) % 8
    model_kwargs = dict(n_channels=4, n_times=1, in_dim=8, out_dim=6, grid_size=4, d_model=16, n_heads=2, n_layers=1, dropout=0.1, input_noise_std=0.1)

    # Test earliest-epoch tie break on combined loss
    sel_losses = [1.50, 1.20, 1.20, 1.35]  # tie at epochs 2 and 3 -> must select epoch 2!
    call_count = {"val": 0}
    orig_epoch = s62._epoch_indexed

    def fake_epoch(model, x, y, yi, order, bs, dev, opt=None):
        if opt is not None:
            return orig_epoch(model, x, y, yi, order, bs, dev, opt)
        val_loss = sel_losses[call_count["val"]]
        call_count["val"] += 1
        return {"n": len(order), "loss": val_loss, "global_nmse": 0.4, "spatial_nmse": val_loss - 0.1, "pred_delta_rms": 0.5}

    monkeypatch.setattr(s62, "_epoch_indexed", fake_epoch)
    binding_r0 = {"run": "r0", "cfg": 1}
    m0, rec0, hist0 = s62._train_or_reuse_readout(
        run_name="r0",
        out_dir=tmp_path,
        x_train_fit=x_tr,
        y_idx_train_fit=y_tr_idx,
        x_dev_select=x_sel,
        y_idx_dev_select=y_sel_idx,
        y_unique_grids=y_u,
        model_kwargs=model_kwargs,
        train_seed=33,
        epochs=4,
        batch_size=4,
        run_binding=binding_r0,
        device=torch.device("cpu"),
    )
    assert rec0["best_epoch"] == 2
    assert rec0["reload_verified"] and rec0["reload_max_abs_diff"] <= 1e-6

    # Second run R1 with identical seed=33 must have identical init_parameters_sha256
    call_count["val"] = 0
    _, rec1, _ = s62._train_or_reuse_readout(
        run_name="r1",
        out_dir=tmp_path,
        x_train_fit=x_tr,
        y_idx_train_fit=y_tr_idx,
        x_dev_select=x_sel,
        y_idx_dev_select=y_sel_idx,
        y_unique_grids=y_u,
        model_kwargs=model_kwargs,
        train_seed=33,
        epochs=4,
        batch_size=4,
        run_binding={"run": "r1", "cfg": 1},
        device=torch.device("cpu"),
    )
    assert rec1["init_parameters_sha256"] == rec0["init_parameters_sha256"]

    # Reuse with identical binding succeeds without retraining
    m0_reused, rec0_reused, _ = s62._train_or_reuse_readout(
        run_name="r0",
        out_dir=tmp_path,
        x_train_fit=x_tr,
        y_idx_train_fit=y_tr_idx,
        x_dev_select=x_sel,
        y_idx_dev_select=y_sel_idx,
        y_unique_grids=y_u,
        model_kwargs=model_kwargs,
        train_seed=33,
        epochs=4,
        batch_size=4,
        run_binding=binding_r0,
        device=torch.device("cpu"),
    )
    assert rec0_reused["checkpoint_sha256"] == rec0["checkpoint_sha256"]
    torch.testing.assert_close(m0_reused.predict_delta(x_sel.float()), m0.predict_delta(x_sel.float()))

    # Changed config binding MUST reject cached checkpoint
    with pytest.raises(ValueError, match="Incompatible or corrupted cached checkpoint"):
        s62._train_or_reuse_readout(
            run_name="r0",
            out_dir=tmp_path,
            x_train_fit=x_tr,
            y_idx_train_fit=y_tr_idx,
            x_dev_select=x_sel,
            y_idx_dev_select=y_sel_idx,
            y_unique_grids=y_u,
            model_kwargs=model_kwargs,
            train_seed=33,
            epochs=4,
            batch_size=4,
            run_binding={"run": "r0", "cfg": 2},
            device=torch.device("cpu"),
        )


def test_frozen_state_dict_sha256_detects_mutation():
    mod = nn.Sequential(nn.Linear(4, 3), nn.LayerNorm(3))
    with pytest.raises(RuntimeError, match="Frozen contract violated"):
        assert_all_frozen(mod, label="test_mod")
    mod.requires_grad_(False)
    assert_all_frozen(mod, label="test_mod")
    sha0 = model_state_dict_sha256(mod)
    assert sha0 == model_state_dict_sha256(mod)
    with torch.no_grad():
        mod[0].weight[0, 0] += 1e-6
    assert model_state_dict_sha256(mod) != sha0


def test_controls_derangement_random_moments_and_effective_rank():
    ids = ["a", "a", "b", "b", "c", "d", "e", "c"]
    perm = derange_by_image_id(ids, seed=20260501)
    assert len(set(perm.tolist())) == len(ids)
    assert all(ids[int(perm[i])] != ids[i] for i in range(len(ids)))

    train_tok = torch.randn(64, 5, 1, 8)
    train_tok[:, 0, 0, 0] = 3.5  # zero-variance coordinate stays exact
    rand_tok, stats = sample_train_matched_random_tokens(train_tok, 128, seed=20260501)
    assert rand_tok.shape == (128, 5, 1, 8)
    assert torch.allclose(rand_tok[:, 0, 0, 0], torch.full((128,), 3.5))
    assert stats["mean_coordinate_variance"] > 0.0

    # Rank-2 matrix has participation ratio ~2
    rng = np.random.default_rng(5)
    u = rng.normal(size=(50, 2))
    v = rng.normal(size=(2, 16))
    er = effective_rank_from_vectors(u @ v)
    assert 1.5 <= er["entropy_effective_rank"] <= 2.05
    assert 1.5 <= er["participation_ratio"] <= 2.05


def test_promotion_gate_strict_all_checks_required():
    pass_r0 = {
        "spatial_nmse": {"delta": -0.02, "ci_low": -0.03, "ci_high": -0.01},
        "pixel_residual_pearson_r": {"delta": 0.04, "ci_low": 0.02, "ci_high": 0.06},
    }
    pass_mean = {
        "spatial_nmse": {"delta": -0.05, "ci_low": -0.07, "ci_high": -0.03},
        "pixel_residual_pearson_r": {"delta": 0.08, "ci_low": 0.05, "ci_high": 0.11},
    }
    pass_shuf = {
        "spatial_nmse": {"delta": -0.04, "ci_low": -0.06, "ci_high": -0.02},
        "pixel_residual_pearson_r": {"delta": 0.06, "ci_low": 0.03, "ci_high": 0.09},
    }
    g_ok = evaluate_stage6_2_promotion_gate(
        ci_vs_r0=pass_r0, ci_vs_mean=pass_mean, ci_vs_shuffled=pass_shuf, candidate_name="r1"
    )
    assert g_ok["promote"] is True and g_ok["failed_checks"] == []

    # Fail if ANY single CI crosses zero (e.g. decoded residual spatial corr vs shuffled)
    fail_shuf = dict(pass_shuf)
    fail_shuf["pixel_residual_pearson_r"] = {"delta": 0.01, "ci_low": -0.005, "ci_high": 0.025}
    g_no = evaluate_stage6_2_promotion_gate(
        ci_vs_r0=pass_r0, ci_vs_mean=pass_mean, ci_vs_shuffled=fail_shuf, candidate_name="r1"
    )
    assert g_no["promote"] is False
    assert g_no["failed_checks"] == ["beats_shuffled_decoded_residual_spatial_corr"]
    assert "retain Run A" in g_no["verdict"]


# ---------------------------------------------------------------------------
# Stage 6.3 Code-Fix & Native DINO Amplitude Recovery Contract Tests
# ---------------------------------------------------------------------------


def test_deterministic_seed_sha256_and_no_builtin_hash_in_stage6_scripts():
    s1 = deterministic_seed("val_holdout_1tr", "r1_minus_r0", "spatial_nmse", base_seed=20260501)
    s2 = deterministic_seed("val_holdout_1tr", "r1_minus_r0", "spatial_nmse", base_seed=20260501)
    s3 = deterministic_seed("val_holdout_1tr", "r1_minus_r0", "global_nmse", base_seed=20260501)
    assert s1 == s2 and s1 != s3
    assert 0 <= s1 < (1 << 63)
    for rel in (
        "scripts/run_stage6_2_native_rae.py",
        "scripts/run_stage6_3_amplitude_recovery.py",
        "scripts/run_stage6_4_directional_dino.py",
        "scripts/run_stage6_5_capacity_and_scaleup.py",
    ):
        src = (ROOT / rel).read_text()
        assert re.search(r"\bhash\s*\(", src) is None, f"Salted builtin hash() must not appear in {rel}"


def test_verify_official_test_exclusion_authoritative_manifest_and_bep044(tmp_path: Path):
    # Create synthetic THINGS-EEG2 BEP044 stimuli.tsv with 2 train + 200 official test images
    stim_dir = tmp_path / "nm000232" / "stimuli"
    stim_dir.mkdir(parents=True)
    rows = ["stimulus_id\tfilename\ttype\tpresent\tdescription"]
    for i in range(1, 5):
        iid = f"stim-train{i:05d}"
        rows.append(
            f"{iid}\ttraining_images/cat{i}/{iid}_image.jpg\timage\ttrue\t"
            f'THINGS-EEG2 train stimulus tot_img_number={i}; concept "cat{i}"; original filename "cat{i}.jpg".'
        )
    for i in range(1, 201):
        iid = f"stim-test{i:03d}"
        rows.append(
            f"{iid}\ttest_images/tcat{i}/{iid}_image.jpg\timage\ttrue\t"
            f'THINGS-EEG2 test stimulus tot_img_number={i}; concept "tcat{i}"; original filename "tcat{i}.jpg".'
        )
    (stim_dir / "stimuli.tsv").write_text("\n".join(rows) + "\n")

    # Build authoritative manifest containing ONLY official_split="train" trials
    trials = []
    for i in range(1, 5):
        iid = f"stim-train{i:05d}"
        trials.append(
            Presentation(
                dataset="things-eeg2",
                subject_id="sub-01",
                session_id="ses-01",
                run_id="run-01",
                sequence_id="seq-01",
                recording_path="/tmp/fake.fif",
                sfreq=200.0,
                channels=("O1", "O2"),
                positions_m=((-0.02, -0.09, 0.01), (0.02, -0.09, 0.01)),
                position_frame="CapTrak",
                n_samples=1000,
                onset_sample=i * 100,
                duration_s=0.1,
                image_id=iid,
                image_path=str(stim_dir / "training_images" / f"cat{i}" / f"{iid}_image.jpg"),
                repetition_id="rep-01",
                official_split="train",
                split="train" if i <= 3 else "val",
                provenance={"source": "unit_test"},
            )
        )
    manifest_path = tmp_path / "dev.jsonl"
    RecordingManifest(trials=tuple(trials)).write(manifest_path)

    dev_ids = [f"stim-train{i:05d}" for i in range(1, 5)]
    rep = verify_official_test_exclusion(
        manifest_path=manifest_path,
        dev_image_ids=dev_ids,
    )
    assert rep["official_test_untouched"] is True
    assert rep["authoritative_official_test_image_count"] == 200
    assert rep["official_test_id_overlap_count"] == 0
    assert rep["manifest_official_test_trial_count"] == 0
    assert rep["dev_unique_images_verified_official_train"] == 4

    # Must reject official test ID leakage
    with pytest.raises(RuntimeError, match="Official test image IDs found"):
        verify_official_test_exclusion(
            manifest_path=manifest_path,
            dev_image_ids=[*dev_ids, "stim-test001"],
        )

    # Must reject manifest SHA mismatch
    with pytest.raises(ValueError, match="Manifest SHA-256 mismatch"):
        verify_official_test_exclusion(
            manifest_path=manifest_path,
            dev_image_ids=dev_ids,
            neuro_meta={"manifest_sha256": "0" * 64},
        )


def test_decode_raw_with_stats_records_range_clipping_and_rejects_nonfinite():
    class _ToyRAE:
        def __init__(self, inject_nan: bool = False):
            self.inject_nan = inject_nan

        def decode_raw(self, lat: torch.Tensor) -> torch.Tensor:
            out = lat[:, :3, :4, :4].clone()
            if self.inject_nan:
                out[0, 0, 0, 0] = float("nan")
            return out

    # Known values: 25% below 0 (-0.5), 50% in [0, 1] (0.5), 25% above 1 (1.5)
    lat = torch.full((2, 4, 4, 4), 0.5)
    lat[:, :, 0, :] = -0.5
    lat[:, :, 3, :] = 1.5
    clamped, stats = decode_raw_with_stats(_ToyRAE(), lat, batch_size=1, device="cpu")
    assert clamped is not None
    assert stats["finite"] is True
    assert stats["raw_min"] == pytest.approx(-0.5)
    assert stats["raw_max"] == pytest.approx(1.5)
    assert stats["frac_below_0"] == pytest.approx(0.25)
    assert stats["frac_above_1"] == pytest.approx(0.25)
    assert stats["clipping_fraction"] == pytest.approx(0.50)
    assert float(clamped.min()) == pytest.approx(0.0)
    assert float(clamped.max()) == pytest.approx(1.0)

    # Nonfinite rejection: soft (for grid search) and hard (for final verification)
    rgb_none, bad_stats = decode_raw_with_stats(
        _ToyRAE(inject_nan=True), lat, batch_size=2, device="cpu", reject_nonfinite=False
    )
    assert rgb_none is None and bad_stats["finite"] is False
    with pytest.raises(ValueError, match="Nonfinite decoded pixels"):
        decode_raw_with_stats(_ToyRAE(inject_nan=True), lat, batch_size=2, device="cpu", reject_nonfinite=True)


def test_per_image_pairwise_two_way_matches_scalar_and_handles_zero_preds():
    rng = np.random.default_rng(17)
    targ = rng.normal(size=(24, 32))
    pred = targ + 0.4 * rng.normal(size=(24, 32))
    per_img = per_image_pairwise_two_way(pred, targ)
    assert per_img.shape == (24,)
    assert float(per_img.mean()) == pytest.approx(float(pairwise_two_way(pred, targ)), abs=1e-10)

    zeros = np.zeros_like(targ)
    per_zero = per_image_pairwise_two_way(zeros, targ)
    assert np.allclose(per_zero, 0.5)


def test_stage6_3_gain_selection_rules_constraints_and_fallback():
    def _row(gg, gs, res_r, c_r1, c_sh, e_r1, e_sh, finite=True):
        return {
            "gain_g": gg,
            "gain_s": gs,
            "finite": finite,
            "r1": {
                "finite": finite,
                "pixel_residual_pearson_r": res_r,
                "convnext_cos": c_r1,
                "convnext_pairwise_2way": 0.55,
                "edge_4x4_residual_cos": e_r1,
            },
            "shuffled": {
                "finite": finite,
                "pixel_residual_pearson_r": -0.01,
                "convnext_cos": c_sh,
                "convnext_pairwise_2way": 0.50,
                "edge_4x4_residual_cos": e_sh,
            },
        }

    # Candidate (32, 32) has highest res_r but is nonfinite -> rejected
    # Candidate (16, 16) has high res_r but fails convnext_cos > shuf -> rejected
    # Candidate (4, 16) beats shuffled on BOTH convnext_cos & edge_4x4_res -> SELECTED
    grid = [
        _row(1.0, 1.0, 0.02, 0.32, 0.31, 0.05, 0.01),
        _row(4.0, 16.0, 0.14, 0.36, 0.33, 0.18, 0.04),
        _row(16.0, 16.0, 0.20, 0.30, 0.31, 0.22, 0.05),
        _row(32.0, 32.0, 0.99, 0.90, 0.10, 0.90, 0.00, finite=False),
    ]
    sel = select_stage6_3_amplitude_gains(grid)
    assert sel["selected_gain_g"] == 4.0 and sel["selected_gain_s"] == 16.0
    assert sel["fallback_to_baseline"] is False
    assert sel["n_eligible"] == 2 and sel["n_finite"] == 3

    # When NO candidate beats shuffled on both constraints, must fall back cleanly to (1, 1)
    grid_none = [
        _row(1.0, 1.0, 0.01, 0.31, 0.32, 0.02, 0.01),
        _row(4.0, 4.0, 0.08, 0.30, 0.33, 0.09, 0.02),
    ]
    sel_fb = select_stage6_3_amplitude_gains(grid_none)
    assert sel_fb["selected_gain_g"] == 1.0 and sel_fb["selected_gain_s"] == 1.0
    assert sel_fb["fallback_to_baseline"] is True


def test_stage6_3_verification_gate_and_first_vs_averaged_subset_deltas():
    ok_ci = {
        "pixel_residual_pearson_r": {"delta": 0.06, "ci_low": 0.02, "ci_high": 0.10},
        "convnext_cos": {"delta": 0.04, "ci_low": 0.01, "ci_high": 0.07},
    }
    ok_2way = {"delta": 0.12, "ci_low": 0.06, "ci_high": 0.18}
    g_pass = evaluate_stage6_3_verification_gate(
        ci_vs_r1_raw=ok_ci,
        ci_vs_mean=ok_ci,
        ci_vs_shuffled_amp=ok_ci,
        ci_vs_random_amp=ok_ci,
        ci_vs_wrong_pos_amp=ok_ci,
        convnext_2way_ci_vs_chance=ok_2way,
    )
    assert g_pass["passed"] is True and g_pass["failed_checks"] == []

    # Fail if ConvNeXt 2-way crosses chance (0.0)
    bad_2way = {"delta": 0.01, "ci_low": -0.02, "ci_high": 0.04}
    g_fail = evaluate_stage6_3_verification_gate(
        ci_vs_r1_raw=ok_ci,
        ci_vs_mean=ok_ci,
        ci_vs_shuffled_amp=ok_ci,
        ci_vs_random_amp=ok_ci,
        ci_vs_wrong_pos_amp=ok_ci,
        convnext_2way_ci_vs_chance=bad_2way,
    )
    assert g_fail["passed"] is False
    assert g_fail["failed_checks"] == ["convnext_2way_above_chance"]

    # Verify first_trial vs averaged subset predictions differ cleanly when multi-trial exists
    torch.manual_seed(0)
    model = ReconstructionFirstReadout(
        n_channels=4, n_times=1, in_dim=8, out_dim=6, grid_size=4, d_model=8, n_heads=2, n_layers=1
    ).eval()
    x = torch.randn(6, 4, 1, 8)
    ids = ["imgA", "imgA", "imgB", "imgB", "imgB", "imgC"]
    d_first, st_first = s63._predict_subset_deltas(
        model=model,
        x_tokens=x,
        trial_image_ids=ids,
        target_image_ids=["imgA", "imgB", "imgC"],
        mode="first_trial",
        batch_size=2,
        device=torch.device("cpu"),
    )
    d_avg, st_avg = s63._predict_subset_deltas(
        model=model,
        x_tokens=x,
        trial_image_ids=ids,
        target_image_ids=["imgA", "imgB", "imgC"],
        mode="averaged",
        batch_size=2,
        device=torch.device("cpu"),
    )
    assert st_first["n_trials_used"] == 3 and st_avg["n_trials_used"] == 6
    assert st_avg["n_multi_trial_images"] == 2
    # imgC has 1 trial -> exact match; imgA has 2 trials -> equals exact mean of trials 0 & 1
    torch.testing.assert_close(d_first[2], d_avg[2])
    with torch.no_grad():
        expected_a = 0.5 * (model.predict_delta(x[0:1]) + model.predict_delta(x[1:2]))
    torch.testing.assert_close(d_avg[0:1], expected_a, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# Stage 6.4 — Directional Native DINO Reconstruction Contract Tests
# ---------------------------------------------------------------------------


def test_normalize_native_delta_component_rms_differentiability_and_avg_before_norm():
    torch.manual_seed(7)
    y_mean = torch.randn(1, 16, 8, 8)
    targets = y_mean + torch.randn(11, 16, 8, 8) * torch.linspace(0.5, 2.0, 11).view(-1, 1, 1, 1)
    ref_g, ref_s = compute_reference_rms(targets, y_mean, batch_size=4)
    assert ref_g > 0.0 and ref_s > 0.0

    # Independent median check
    gt, st = decompose(targets - y_mean)
    assert ref_g == pytest.approx(float(rms(gt).reshape(-1).median().item()), rel=1e-6)
    assert ref_s == pytest.approx(float(rms(st).reshape(-1).median().item()), rel=1e-6)

    # Tiny collapsed delta must be rescaled to exact 0.75 * ref_g and 0.75 * ref_s
    delta = (torch.randn(5, 16, 8, 8) * 1e-3).requires_grad_(True)
    z = normalize_native_delta(delta, y_mean, ref_g, ref_s, scale=0.75)
    g_out, s_out = decompose(z - y_mean)
    torch.testing.assert_close(rms(g_out).reshape(-1), torch.full((5,), 0.75 * ref_g), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(rms(s_out).reshape(-1), torch.full((5,), 0.75 * ref_s), atol=1e-5, rtol=1e-5)

    # Differentiable
    z.square().mean().backward()
    assert delta.grad is not None and torch.isfinite(delta.grad).all() and float(delta.grad.norm()) > 0.0

    # Averaging raw deltas BEFORE normalization strictly preserves exact 0.75 * ref_g / 0.75 * ref_s
    d1, d2 = torch.randn(1, 16, 8, 8), torch.randn(1, 16, 8, 8)
    z_avg_first = normalize_native_delta(0.5 * (d1 + d2), y_mean, ref_g, ref_s)
    z_norm_first = 0.5 * (
        normalize_native_delta(d1, y_mean, ref_g, ref_s) + normalize_native_delta(d2, y_mean, ref_g, ref_s)
    )
    g_af, s_af = decompose(z_avg_first - y_mean)
    g_nf, s_nf = decompose(z_norm_first - y_mean)
    assert float(rms(g_af).item()) == pytest.approx(0.75 * ref_g, rel=1e-5)
    assert float(rms(s_af).item()) == pytest.approx(0.75 * ref_s, rel=1e-5)
    assert float(rms(s_nf).item()) < 0.75 * ref_s  # normalizing before averaging shrinks amplitude


def test_stage6_4_directional_infonce_and_multiscale_rgb_losses():
    torch.manual_seed(11)
    y_mean = torch.randn(1, 16, 16, 16)
    target = y_mean + torch.randn(8, 16, 16, 16)
    exact_delta = target - y_mean

    assert float(centered_global_cosine_loss(exact_delta, target, y_mean)) == pytest.approx(0.0, abs=1e-6)
    assert float(spatial_patch_cosine_loss(exact_delta, target, y_mean)) == pytest.approx(0.0, abs=1e-6)
    # Positive per-sample scaling leaves Lg and Ls invariant
    scaled_delta = exact_delta * torch.linspace(0.1, 10.0, 8).view(-1, 1, 1, 1)
    assert float(centered_global_cosine_loss(scaled_delta, target, y_mean)) == pytest.approx(0.0, abs=1e-6)
    assert float(spatial_patch_cosine_loss(scaled_delta, target, y_mean)) == pytest.approx(0.0, abs=1e-6)
    # Negated delta gives cosine distance ~2.0
    assert float(centered_global_cosine_loss(-exact_delta, target, y_mean)) == pytest.approx(2.0, abs=1e-5)
    assert float(spatial_patch_cosine_loss(-exact_delta, target, y_mean)) == pytest.approx(2.0, abs=1e-5)

    # InfoNCE low for exact match, high for shuffled
    lc_exact = float(symmetric_global_infonce_loss(exact_delta, target, y_mean, temperature=0.07))
    lc_shuf = float(symmetric_global_infonce_loss(exact_delta.roll(1, dims=0), target, y_mean, temperature=0.07))
    assert lc_exact < 0.05 and lc_shuf > 2.0
    with pytest.raises(ValueError, match="batch_size >= 2"):
        symmetric_global_infonce_loss(exact_delta[:1], target[:1], y_mean)

    # Multiscale RGB L1 at 256, 64, 16, 4
    rgb_t = torch.rand(2, 3, 256, 256)
    assert float(multiscale_rgb_l1_loss(rgb_t, rgb_t)) == pytest.approx(0.0, abs=1e-7)
    # Constant offset c produces exact L1 = c across all 4 average-pooled scales
    assert float(multiscale_rgb_l1_loss(rgb_t + 0.25, rgb_t)) == pytest.approx(0.25, abs=1e-6)


def test_stage6_4_checkpoint_reload_ref_buffers_and_gradient_flow_through_frozen_decoder(tmp_path: Path):
    torch.manual_seed(19)
    kwargs = dict(n_channels=4, n_times=1, in_dim=8, out_dim=16, grid_size=16, d_model=16, n_heads=4, n_layers=1)
    model = ReconstructionFirstReadout(**kwargs)
    model.set_reference_rms(0.42, 0.87)

    ckpt_path = tmp_path / "r2_best.safetensors"
    sha = s64._save_r2_checkpoint(
        ckpt_path,
        model,
        model_kwargs=kwargs,
        epoch=6,
        selection_score=0.6123,
        run_id="unit-run-id",
    )
    assert len(sha) == 64

    reloaded = f3.load_readout(ckpt_path, device="cpu")
    assert float(reloaded.ref_g.item()) == pytest.approx(0.42, abs=1e-7)
    assert float(reloaded.ref_s.item()) == pytest.approx(0.87, abs=1e-7)
    # 0-D scalar buffers ref_g / ref_s must hash cleanly in model_state_dict_sha256
    assert model_state_dict_sha256(model) == model_state_dict_sha256(reloaded)
    x_probe = torch.randn(2, 4, 1, 8)
    torch.testing.assert_close(model.eval().predict_delta(x_probe), reloaded.predict_delta(x_probe))

    # Toy frozen differentiable decoder matching RecoveryRAE.decode_raw contract
    class _ToyFrozenRAE:
        def __init__(self):
            self.model = nn.Sequential(
                nn.Conv2d(16, 3, kernel_size=1),
                nn.Upsample(size=(256, 256), mode="bilinear", align_corners=False),
            )
            self.model.requires_grad_(False).eval()

        def decode_raw(self, z: torch.Tensor) -> torch.Tensor:
            return self.model(z)

    toy_rae = _ToyFrozenRAE()
    y_sample = torch.randn(1, 16, 16, 16)
    rgb_sample = torch.rand(1, 3, 256, 256)
    gc_rep = s64._verify_gradient_flow_through_norm_and_frozen_decoder(
        model=model,
        rae=toy_rae,
        x_sample=x_probe[:1],
        y_sample=y_sample,
        rgb_sample=rgb_sample,
        norm_scale=0.75,
        device=torch.device("cpu"),
    )
    assert gc_rep["verified"] is True
    assert gc_rep["nonzero_grad_tensors"] == gc_rep["total_trainable_tensors"]
    assert gc_rep["li_only_total_grad_norm"] > 0.0
    assert gc_rep["rae_state_sha256_unchanged"] is True


def test_stage6_4_selection_score_and_promotion_gate():
    sc = stage6_4_selection_score(
        convnext_2way_first=0.56,
        edge_4x4_res_first=0.12,
        convnext_2way_avg=0.62,
        edge_4x4_res_avg=0.20,
    )
    assert sc["score_first_trial"] == pytest.approx(0.56 + 0.03)
    assert sc["score_averaged"] == pytest.approx(0.62 + 0.05)
    assert sc["selection_score"] == pytest.approx(0.5 * (0.59 + 0.67))

    ok = {
        "pixel_residual_pearson_r": {"delta": 0.05, "ci_low": 0.02, "ci_high": 0.08},
        "convnext_cos": {"delta": 0.03, "ci_low": 0.01, "ci_high": 0.05},
        "convnext_2way": {"delta": 0.08, "ci_low": 0.04, "ci_high": 0.12},
    }
    ok_chance = {"delta": 0.09, "ci_low": 0.05, "ci_high": 0.13}
    g_pass = evaluate_stage6_4_promotion_gate(
        ci_vs_r1_raw=ok,
        ci_vs_mean=ok,
        ci_vs_shuffled=ok,
        ci_vs_random=ok,
        ci_vs_wrong_pos=ok,
        convnext_2way_ci_vs_chance=ok_chance,
    )
    assert g_pass["passed"] is True and g_pass["failed_checks"] == []

    # Fail if even ONE check crosses zero (e.g. ConvNeXt 2-way vs wrong_pos)
    bad_wpos = dict(ok)
    bad_wpos["convnext_2way"] = {"delta": 0.01, "ci_low": -0.01, "ci_high": 0.03}
    g_fail = evaluate_stage6_4_promotion_gate(
        ci_vs_r1_raw=ok,
        ci_vs_mean=ok,
        ci_vs_shuffled=ok,
        ci_vs_random=ok,
        ci_vs_wrong_pos=bad_wpos,
        convnext_2way_ci_vs_chance=ok_chance,
    )
    assert g_fail["passed"] is False
    assert g_fail["failed_checks"] == ["convnext_2way_beats_wrong_pos"]


def test_stage6_4_latent_eval_helpers_with_bound_target_bank():
    torch.manual_seed(23)
    ids = ["img0", "img1", "img2", "img3"]
    grids = torch.randn(4, 16, 16, 16).to(torch.float16)
    bank = BoundNativeRAETargetBank(
        image_ids=ids,
        grids=grids,
        source_hashes={i: f"sha_{i}" for i in ids},
        model_id="m",
        revision="r",
        weights_sha256="w",
        native_transform="t",
    )
    model = ReconstructionFirstReadout(
        n_channels=4, n_times=1, in_dim=8, out_dim=16, grid_size=16, d_model=16, n_heads=4, n_layers=1
    ).eval()
    model.set_reference_rms(0.5, 0.8)
    x = torch.randn(6, 4, 1, 8)
    t_ids = ["img0", "img0", "img1", "img2", "img2", "img3"]

    diag = s64._evaluate_latent_diagnostics(
        model=model,
        x_tokens=x,
        y_bank=bank,
        trial_image_ids=t_ids,
        norm_scale=0.75,
        infonce_temp=0.07,
        batch_size=4,
        device=torch.device("cpu"),
    )
    assert np.isfinite(diag["l_latent"]) and np.isfinite(diag["raw_global_nmse"])

    fg_1tr = s64._evaluate_full_gallery_latent(
        regime_name="val_holdout",
        model=model,
        x_tokens=x,
        trial_image_ids=t_ids,
        y_bank=bank,
        average_by_image=False,
        apply_normalization=True,
        norm_scale=0.75,
        batch_size=4,
        device=torch.device("cpu"),
    )
    fg_avg = s64._evaluate_full_gallery_latent(
        regime_name="val_multirep",
        model=model,
        x_tokens=x,
        trial_image_ids=t_ids,
        y_bank=bank,
        average_by_image=True,
        apply_normalization=True,
        norm_scale=0.75,
        batch_size=4,
        device=torch.device("cpu"),
    )
    assert fg_1tr["n_unique_images"] == 4 and "first_trial" in fg_1tr and "all_trial" in fg_1tr
    assert fg_avg["n_unique_images"] == 4 and "averaged" in fg_avg
    assert 0.0 <= fg_avg["averaged"]["exact_image_retrieval"]["pairwise_2way"] <= 1.0


# ---------------------------------------------------------------------------
# Stage 6.5 — Capacity Verification & R3 Scale-Up Contract Tests
# ---------------------------------------------------------------------------


def test_stage6_5_inspect_readout_capacity_and_rank_deficiency():
    torch.manual_seed(31)
    model = ReconstructionFirstReadout(
        n_channels=4, n_times=1, in_dim=8, out_dim=24, grid_size=4, d_model=12, n_heads=4, n_layers=1
    )
    q, rep = inspect_readout_capacity(model)
    assert rep["total_parameters"] == sum(p.numel() for p in model.parameters())
    assert rep["out_proj_weight_shape"] == [24, 12]
    assert rep["out_proj_numerical_rank"] == 12
    assert q.shape == (24, 12)
    torch.testing.assert_close(q.T @ q, torch.eye(12), atol=1e-5, rtol=1e-5)
    svs = rep["out_proj_singular_values"]
    assert len(svs) == 12 and all(svs[i] >= svs[i + 1] for i in range(11))

    # Inject exact rank-4 weight and confirm numerical rank detection
    with torch.no_grad():
        a = torch.randn(24, 4)
        b = torch.randn(4, 12)
        model.out_proj.weight.copy_(a @ b)
    q4, rep4 = inspect_readout_capacity(model)
    assert rep4["out_proj_numerical_rank"] == 4
    assert q4.shape == (24, 4)


def test_stage6_5_channel_pca_and_spatial_vs_complete_projections():
    torch.manual_seed(37)
    y_mean = torch.randn(1, 16, 4, 4)
    # Construct residual patches lying strictly in a 6-D channel subspace
    u_true, _ = torch.linalg.qr(torch.randn(16, 6))
    g_raw = torch.randn(20, 16, 1, 1)
    coeff = torch.randn(20, 6, 4, 4)
    s_raw = torch.einsum("ck,bkhw->bchw", u_true, coeff)
    _, s_raw = decompose(s_raw)
    targets = y_mean + g_raw + s_raw

    pca = fit_channel_pca_streaming(targets, y_mean, batch_size=7, device="cpu")
    assert pca["n_images"] == 20 and pca["n_patches"] == 20 * 16
    # Spatial residual patches have zero spatial mean -> mean_l2_norm ~ 0
    assert pca["mean_l2_norm"] < 1e-5
    # Exact rank-6 spatial residual -> top-6 PCA retains 100% variance
    assert float(pca["cumulative_variance_ratio"][5].item()) == pytest.approx(1.0, abs=1e-5)

    # Spatial-only projection at k=6 recovers exact targets (100% global & 100% spatial)
    z_sp6, st_sp6 = project_native_latents_onto_basis(
        targets, y_mean, pca["components"][:, :6], mode="spatial_only", patch_mean=pca["mean"]
    )
    assert st_sp6["retained_global_variance"] == pytest.approx(1.0, abs=1e-6)
    assert st_sp6["retained_spatial_variance"] == pytest.approx(1.0, abs=1e-5)
    torch.testing.assert_close(z_sp6, targets, atol=1e-4, rtol=1e-4)

    # Complete projection at k=6 loses global variance outside the 6-D spatial subspace,
    # whereas complete projection at full k=16 recovers exact targets
    _, st_cmp6 = project_native_latents_onto_basis(
        targets, y_mean, pca["components"][:, :6], mode="complete", patch_mean=pca["mean"]
    )
    assert st_cmp6["retained_global_variance"] < 0.85
    assert st_cmp6["retained_spatial_variance"] == pytest.approx(1.0, abs=1e-5)

    z_cmp16, st_cmp16 = project_native_latents_onto_basis(
        targets, y_mean, pca["components"], mode="complete", patch_mean=pca["mean"]
    )
    assert st_cmp16["retained_complete_variance"] == pytest.approx(1.0, abs=1e-5)
    torch.testing.assert_close(z_cmp16, targets, atol=1e-4, rtol=1e-4)


def test_stage6_5_capacity_decision_rule_all_three_outcomes():
    # Case 1: Both learned & PCA-256 >= 80% -> PROCEED_UNCHANGED
    d1 = evaluate_stage6_5_capacity_decision(
        oracle_pixel_r=0.95,
        learned_pixel_r=0.80,
        pca_pixel_r_by_dim={128: 0.72, 256: 0.85, 512: 0.92, 768: 0.94},
    )
    assert d1["proceed_to_r3_training"] is True
    assert d1["decision_status"] == "PROCEED_UNCHANGED"
    assert d1["learned_basis_deficiency"] is False
    assert d1["min_sufficient_pca_dim"] == 256

    # Case 2: PCA-256 >= 80%, learned < 80% -> PROCEED_UNCHANGED_WITH_LEARNED_BASIS_DEFICIENCY
    d2 = evaluate_stage6_5_capacity_decision(
        oracle_pixel_r=0.95,
        learned_pixel_r=0.65,
        pca_pixel_r_by_dim={128: 0.70, 256: 0.81, 512: 0.91, 768: 0.94},
    )
    assert d2["proceed_to_r3_training"] is True
    assert d2["decision_status"] == "PROCEED_UNCHANGED_WITH_LEARNED_BASIS_DEFICIENCY"
    assert d2["learned_basis_deficiency"] is True

    # Case 3: Both < 80% -> STOP_INSUFFICIENT_CAPACITY with min_sufficient_pca_dim=512
    d3 = evaluate_stage6_5_capacity_decision(
        oracle_pixel_r=0.95,
        learned_pixel_r=0.55,
        pca_pixel_r_by_dim={128: 0.50, 256: 0.70, 512: 0.82, 768: 0.90},
    )
    assert d3["proceed_to_r3_training"] is False
    assert d3["decision_status"] == "STOP_INSUFFICIENT_CAPACITY"
    assert d3["min_sufficient_pca_dim"] == 512


def test_stage6_5_rotating_schedule_finite_grad_guard_and_microbatch_bench():
    u_ids = ["imgA", "imgB", "imgC", "imgD"]
    img_to_trials = {"imgA": [0, 4, 8], "imgB": [1, 5], "imgC": [2], "imgD": [3, 7, 11, 15]}

    seen_by_img: dict[str, list[int]] = {i: [] for i in u_ids}
    for ep in range(1, 5):
        trials, ids = build_rotating_epoch_trial_schedule(u_ids, img_to_trials, epoch=ep, base_seed=33)
        assert len(trials) == len(ids) == 4 and len(set(ids)) == 4
        # Deterministic replay check
        trials2, ids2 = build_rotating_epoch_trial_schedule(u_ids, img_to_trials, epoch=ep, base_seed=33)
        assert trials == trials2 and ids == ids2
        for t, iid in zip(trials, ids):
            seen_by_img[iid].append(t)

    assert seen_by_img["imgA"] == [0, 4, 8, 0]
    assert seen_by_img["imgB"] == [1, 5, 1, 5]
    assert seen_by_img["imgC"] == [2, 2, 2, 2]
    assert seen_by_img["imgD"] == [3, 7, 11, 15]

    # assert_finite_gradients returns exact norm and rejects NaN
    lin = nn.Linear(4, 2)
    x = torch.randn(3, 4)
    lin(x).square().mean().backward()
    gn = assert_finite_gradients(lin)
    assert gn > 0.0 and np.isfinite(gn)
    lin.weight.grad[0, 0] = float("nan")
    with pytest.raises(RuntimeError, match="Nonfinite gradient"):
        assert_finite_gradients(lin)

    # Microbatch benchmark restores exact weights & verifies frozen toy decoder
    torch.manual_seed(41)
    model = ReconstructionFirstReadout(
        n_channels=4, n_times=1, in_dim=8, out_dim=16, grid_size=16, d_model=16, n_heads=4, n_layers=1
    )
    model.set_reference_rms(0.5, 0.8)

    class _ToyFrozenRAE:
        def __init__(self):
            self.model = nn.Sequential(
                nn.Conv2d(16, 3, kernel_size=1),
                nn.Upsample(size=(256, 256), mode="bilinear", align_corners=False),
            )
            self.model.requires_grad_(False).eval()

        def decode_raw(self, z: torch.Tensor) -> torch.Tensor:
            return self.model(z)

    toy_rae = _ToyFrozenRAE()
    best_mb, bench = s65._benchmark_decoder_microbatches(
        model=model,
        rae=toy_rae,
        x_probe=torch.randn(8, 4, 1, 8),
        y_probe=torch.randn(8, 16, 16, 16),
        rgb_probe_u8=torch.randint(0, 256, (8, 3, 256, 256), dtype=torch.uint8),
        norm_scale=0.75,
        device=torch.device("cpu"),
        candidates=(1, 2, 4, 8),
    )
    assert best_mb == 8 and len(bench) == 4 and all(r["safe"] for r in bench)

    # Full-gallery helper with spatial effective rank
    ids = ["img0", "img1", "img2", "img3"]
    bank = BoundNativeRAETargetBank(
        image_ids=ids,
        grids=torch.randn(4, 16, 16, 16).to(torch.float16),
        source_hashes={i: f"sha_{i}" for i in ids},
        model_id="m",
        revision="r",
        weights_sha256="w",
        native_transform="t",
    )
    fg = s65._evaluate_full_gallery_latent_with_spatial_rank(
        regime_name="val_multirep",
        model=model.eval(),
        x_tokens=torch.randn(6, 4, 1, 8),
        trial_image_ids=["img0", "img0", "img1", "img2", "img2", "img3"],
        y_bank=bank,
        average_by_image=True,
        apply_normalization=True,
        norm_scale=0.75,
        batch_size=4,
        device=torch.device("cpu"),
    )
    assert fg["averaged"]["spatial_effective_rank_4x4"] > 0.0
    assert fg["averaged"]["spatial_effective_rank_16x16_sample"] > 0.0

    # Verify fast Gram eigvalsh path in effective_rank_from_vectors matches dense SVD on tall N > 2*D
    rng = np.random.default_rng(99)
    tall = rng.normal(size=(200, 16))
    er_fast = effective_rank_from_vectors(tall)
    xc = tall - tall.mean(axis=0, keepdims=True)
    s_ref = np.linalg.svd(xc, compute_uv=False)
    eig_ref = (s_ref ** 2) / 199.0
    p_ref = eig_ref / eig_ref.sum()
    assert er_fast["entropy_effective_rank"] == pytest.approx(float(np.exp(-(p_ref * np.log(p_ref)).sum())), rel=1e-9)
    assert er_fast["participation_ratio"] == pytest.approx(float((eig_ref.sum() ** 2) / (eig_ref ** 2).sum()), rel=1e-9)


def test_stage6_6_pca_basis_readout_equivalence_and_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(66)
    kwargs = dict(
        n_channels=4, n_times=1, in_dim=8, out_dim=32, grid_size=16, d_model=16, n_heads=4, n_layers=1
    )
    src = ReconstructionFirstReadout(**kwargs)
    src.set_reference_rms(0.4, 0.7)
    src.y_mean.copy_(torch.randn_like(src.y_mean) * 0.2)

    # Fit channel-wise PCA on toy unique targets and extract top k=16 orthonormal components
    y_train = torch.randn(24, 32, 16, 16) + src.y_mean
    pca = fit_channel_pca_streaming(y_train, src.y_mean, batch_size=8)
    q = pca["components"][:, :16].contiguous()

    pca_ro = PCABasisReconstructionReadout.from_readout_and_pca_basis(src, q, model_kwargs=kwargs)
    assert isinstance(pca_ro, ReconstructionFirstReadout)
    assert isinstance(pca_ro.out_proj, PCABasisOutProj)
    assert tuple(pca_ro.out_proj.coeff_proj.weight.shape) == (16, 16)
    assert tuple(pca_ro.out_proj.pca_basis.shape) == (32, 16)
    assert not pca_ro.out_proj.pca_basis.requires_grad

    # Verify orthogonality & exact projection equivalence: pca_ro(x) == Q Q^T src(x)
    probe_x = torch.randn(6, 4, 1, 8)
    eq = verify_pca_basis_readout_equivalence(src, pca_ro, probe_x, max_gram_tol=1e-5, atol=1e-5)
    assert eq["passed"]
    assert eq["max_gram_err"] < 1e-5
    assert eq["projection_max_abs_err"] < 1e-5
    assert eq["subspace_max_leak"] < 1e-5

    # Verify projected native targets are idempotent and orthogonal to complement
    y_proj = project_native_targets_onto_basis(y_train[:4], src.y_mean, q)
    y_proj2 = project_native_targets_onto_basis(y_proj, src.y_mean, q)
    torch.testing.assert_close(y_proj, y_proj2, atol=1e-5, rtol=1e-5)
    resid = (y_train[:4] - y_proj).permute(0, 2, 3, 1).reshape(-1, 32)
    assert float((resid @ q).abs().max().item()) < 1e-4

    # Checkpoint save & strict reload roundtrip + non-orthonormal tamper rejection
    ckpt = tmp_path / "pca_ro.safetensors"
    save_pca_readout_checkpoint(ckpt, pca_ro, model_kwargs=kwargs, metadata={"stage": "6.6"})
    reloaded, meta = load_pca_readout_checkpoint(ckpt, device="cpu")
    assert meta["model"] == "PCABasisReconstructionReadout"
    assert tensor_sha256(reloaded.out_proj.pca_basis) == tensor_sha256(q)
    pca_ro.eval()
    with torch.no_grad():
        torch.testing.assert_close(reloaded.predict_delta(probe_x), pca_ro.predict_delta(probe_x))

    # Reject non-orthonormal basis in set_basis
    with pytest.raises(ValueError, match="not orthonormal"):
        pca_ro.out_proj.set_basis(q * 2.0)


def test_stage6_6_spatial_4x4_infonce_global_only_and_selection_score():
    torch.manual_seed(67)
    y_mean = torch.zeros(1, 16, 16, 16)
    target = torch.randn(8, 16, 16, 16)

    # Perfect spatial match minimizes Lc_spatial and is invariant to arbitrary global offset
    delta_perfect = target - y_mean
    loss_perf = symmetric_spatial_4x4_infonce_loss(delta_perfect, target, y_mean, temperature=0.07)
    delta_shifted_g = delta_perfect + torch.randn(8, 16, 1, 1) * 50.0
    loss_shifted = symmetric_spatial_4x4_infonce_loss(delta_shifted_g, target, y_mean, temperature=0.07)
    torch.testing.assert_close(loss_perf, loss_shifted, atol=1e-5, rtol=1e-5)

    loss_rand = symmetric_spatial_4x4_infonce_loss(torch.randn_like(delta_perfect), target, y_mean, temperature=0.07)
    assert float(loss_perf.item()) < 1e-4
    assert float(loss_rand.item()) > 1.0

    # Global-only control has exact zero spatial residual and exact 0.75 * ref_g global RMS
    z_gonly = normalize_global_only_delta(delta_perfect, y_mean, ref_g=2.0, scale=0.75)
    g_out, s_out = decompose(z_gonly - y_mean)
    assert float(s_out.abs().max().item()) < 1e-6
    torch.testing.assert_close(rms(g_out).reshape(-1), torch.full((8,), 1.5), atol=1e-5, rtol=1e-5)

    # Stage 6.6 selection score: mean_{1tr, avg}(ConvNeXt_2way + pixel_residual_pearson_r)
    sel = stage6_6_selection_score(
        convnext_2way_first=0.54,
        pixel_residual_r_first=0.08,
        convnext_2way_avg=0.56,
        pixel_residual_r_avg=0.12,
    )
    assert sel["score_first_trial"] == pytest.approx(0.62)
    assert sel["score_averaged"] == pytest.approx(0.68)
    assert sel["selection_score"] == pytest.approx(0.65)


def test_stage6_6_decoder_only_gradients_reach_readout_and_lora_while_frozen_unchanged():
    torch.manual_seed(68)

    class _ToyLoRABackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.base_proj = nn.Linear(100, 8)
            self.lora_A = nn.Parameter(torch.randn(8, 2) * 0.1)
            self.lora_B = nn.Parameter(torch.randn(2, 8) * 0.1)

        def forward(self, x: torch.Tensor, channel_positions: torch.Tensor) -> torch.Tensor:
            h = self.base_proj(x)  # [B, C, 8]
            return h + (h @ self.lora_A) @ self.lora_B

    class _ToyUBM(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = _ToyLoRABackbone()
            self.readout = nn.Linear(8, 16)
            self.phase = "probe"

        def forward_tokens(self, x: torch.Tensor, channel_positions: torch.Tensor) -> torch.Tensor:
            if not any(p.requires_grad for p in self.backbone.parameters()):
                with torch.no_grad():
                    return self.backbone(x=x, channel_positions=channel_positions)
            return self.backbone(x=x, channel_positions=channel_positions)

    class _ToyFrozenRAE:
        def __init__(self):
            self.model = nn.Sequential(
                nn.Conv2d(32, 3, kernel_size=1),
                nn.Upsample(size=(256, 256), mode="bilinear", align_corners=False),
            )
            self.model.requires_grad_(False).eval()

        def decode_raw(self, z: torch.Tensor) -> torch.Tensor:
            return self.model(z)

    ubm = _ToyUBM()
    set_ubm_lora_trainable(ubm, False)
    c0 = verify_ubm_lora_freeze_contract(ubm, expect_lora_trainable=False)
    assert c0["lora_tensors"] == 2 and not c0["lora_trainable"]

    kwargs = dict(
        n_channels=4, n_times=1, in_dim=8, out_dim=32, grid_size=16, d_model=16, n_heads=4, n_layers=1
    )
    src = ReconstructionFirstReadout(**kwargs)
    src.set_reference_rms(0.5, 0.8)
    q, _ = torch.linalg.qr(torch.randn(32, 16))
    pca_ro = PCABasisReconstructionReadout.from_readout_and_pca_basis(src, q, model_kwargs=kwargs)
    toy_rae = _ToyFrozenRAE()

    gc_rep = s66._verify_stage6_6_gradient_flow(
        ubm_model=ubm,
        readout=pca_ro,
        rae=toy_rae,
        x_eeg_probe=torch.randn(2, 4, 100),
        pos_single=torch.randn(4, 3),
        y_probe=torch.randn(2, 32, 16, 16),
        rgb_probe=torch.rand(2, 3, 256, 256),
        token_geom={"n_channels": 4, "n_times": 1, "token_order": "channel_then_time"},
        norm_scale=0.75,
        infonce_temp=0.07,
        expected_non_lora_sha=c0["non_lora_backbone_sha256"],
        expected_semantic_ro_sha=c0["semantic_readout_sha256"],
        device=torch.device("cpu"),
    )
    assert gc_rep["passed"]
    assert gc_rep["li_only_readout_nonzero_tensors"] == gc_rep["li_only_readout_total_tensors"]
    assert gc_rep["li_only_lora_nonzero_tensors"] == 2
    assert gc_rep["li_only_readout_grad_norm"] > 0.0
    assert gc_rep["li_only_lora_grad_norm"] > 0.0

    # Microbatch benchmark with LoRA trainable
    best_mb, bench = s66._benchmark_joint_decoder_microbatches(
        ubm_model=ubm,
        readout=pca_ro,
        rae=toy_rae,
        x_eeg_probe=torch.randn(8, 4, 100),
        pos_single=torch.randn(4, 3),
        y_probe=torch.randn(8, 32, 16, 16),
        rgb_probe_u8=torch.randint(0, 256, (8, 3, 256, 256), dtype=torch.uint8),
        token_geom={"n_channels": 4, "n_times": 1, "token_order": "channel_then_time"},
        norm_scale=0.75,
        device=torch.device("cpu"),
        candidates=(1, 2, 4, 8),
    )
    assert best_mb == 8 and len(bench) == 4 and all(r["safe"] for r in bench)


def test_stage6_7_subject_affine_identity_unseen_and_roundtrip(tmp_path):
    from mindseye.stage6_2_rae import (
        SubjectAffineTokenNorm,
        load_subject_affine_checkpoint,
        save_subject_affine_checkpoint,
    )

    aff = SubjectAffineTokenNorm(["sub-01", "sub-02", "sub-03"], emb_dim=16)
    x4 = torch.randn(4, 6, 1, 16)
    x3 = torch.randn(4, 6, 16)
    assert torch.equal(aff.forward_for_subject(x4, "sub-01"), x4)
    assert torch.equal(aff.forward_for_subject(x3, "sub-02"), x3)
    assert aff.index_for_subject("sub-10") is None
    assert torch.equal(aff.forward_for_subject(x4, "sub-10"), x4)

    with torch.no_grad():
        aff.gamma[1].fill_(2.5)
        aff.beta[1].fill_(-0.75)
    y_s2 = aff.forward_for_subject(x4, "sub-02")
    assert torch.allclose(y_s2, x4 * 2.5 - 0.75, atol=1e-6)
    # Unseen sub-10 still exact identity even after training
    assert torch.equal(aff.forward_for_subject(x4, "sub-10"), x4)

    ckpt = tmp_path / "subject_affine.safetensors"
    sha = save_subject_affine_checkpoint(ckpt, aff, metadata={"epoch": "3"})
    assert len(sha) == 64
    reloaded, meta = load_subject_affine_checkpoint(ckpt)
    assert reloaded.subject_names == ("sub-01", "sub-02", "sub-03")
    assert torch.equal(reloaded.gamma, aff.gamma)
    assert torch.equal(reloaded.beta, aff.beta)
    assert meta["epoch"] == "3"


def test_stage6_7_disk_streaming_eeg_store(tmp_path):
    from safetensors.numpy import save_file as save_np
    from mindseye.stage6_2_rae import DiskStreamingSubjectEEGStore

    x1 = np.arange(10 * 4 * 5, dtype=np.float32).reshape(10, 4, 5).astype(np.float16)
    p1 = np.ones((4, 3), dtype=np.float32) * 0.1
    st1 = tmp_path / "sub-01.safetensors"
    save_np({"train_x": x1, "channel_positions_mni_m": p1}, str(st1))

    with DiskStreamingSubjectEEGStore({"sub-01": st1}) as store:
        assert store.split_shape("sub-01", "train_x") == (10, 4, 5)
        # Contiguous fast-path
        c_out = store.fetch_rows("sub-01", "train_x", [2, 3, 4], dtype=torch.float32)
        assert torch.allclose(c_out, torch.from_numpy(x1[2:5]).float())
        # Scattered rows
        s_out = store.fetch_rows("sub-01", "train_x", [7, 0, 5], dtype=torch.float32)
        assert torch.allclose(s_out, torch.from_numpy(x1[[7, 0, 5]]).float())
        assert torch.allclose(store.read_positions("sub-01"), torch.from_numpy(p1))


def test_stage6_7_round_robin_batches_rotation_and_uniqueness():
    from mindseye.stage6_2_rae import build_multisubject_round_robin_batches

    # sub-01 has 9 unique images (bs=4 -> 9 = 4 + 5 -> 4 + 3 + 2, zero 1-item remainder!)
    # sub-02 has 6 unique images (bs=4 -> 4 + 2)
    s1_map = {f"img{i:02d}": [i * 2, i * 2 + 1] for i in range(9)}
    s2_map = {f"img{i:02d}": [100 + i * 2, 100 + i * 2 + 1] for i in range(6)}

    b_ep1 = build_multisubject_round_robin_batches(
        ["sub-01", "sub-02"], {"sub-01": s1_map, "sub-02": s2_map}, epoch=1, batch_size=4, base_seed=33
    )
    b_ep2 = build_multisubject_round_robin_batches(
        ["sub-01", "sub-02"], {"sub-01": s1_map, "sub-02": s2_map}, epoch=2, batch_size=4, base_seed=33
    )
    # Round-robin order alternates subjects and rotates start subject on epoch 2
    assert [s for s, _, _ in b_ep1] == ["sub-01", "sub-02", "sub-01", "sub-02", "sub-01"]
    assert [s for s, _, _ in b_ep2] == ["sub-02", "sub-01", "sub-02", "sub-01", "sub-01"]

    seen_s1_ep1, seen_s1_ep2 = {}, {}
    for s, t_idx, i_ids in b_ep1:
        assert len(i_ids) >= 2 and len(set(i_ids)) == len(i_ids)
        if s == "sub-01":
            for ti, ii in zip(t_idx, i_ids):
                seen_s1_ep1[ii] = ti
    for s, t_idx, i_ids in b_ep2:
        assert len(i_ids) >= 2 and len(set(i_ids)) == len(i_ids)
        if s == "sub-01":
            for ti, ii in zip(t_idx, i_ids):
                seen_s1_ep2[ii] = ti
    assert set(seen_s1_ep1.keys()) == set(s1_map.keys())
    assert set(seen_s1_ep2.keys()) == set(s1_map.keys())
    # Every 2-rep image rotates to its other trial on epoch 2
    assert all(seen_s1_ep1[k] != seen_s1_ep2[k] for k in s1_map)


def test_stage6_7_projected_vs_full_latent_diagnostics(tmp_path):
    from mindseye.stage6_2_rae import evaluate_projected_and_full_latent_diagnostics

    torch.manual_seed(67)
    kwargs = dict(n_channels=4, n_times=1, in_dim=8, out_dim=32, grid_size=16, d_model=16, n_heads=4, n_layers=1)
    src = ReconstructionFirstReadout(**kwargs)
    src.set_reference_rms(0.4, 0.7)
    q, _ = torch.linalg.qr(torch.randn(32, 16))
    pca_ro = PCABasisReconstructionReadout.from_readout_and_pca_basis(src, q, model_kwargs=kwargs)

    ids = [f"img{i}" for i in range(6)]
    grids = torch.randn(6, 32, 16, 16, dtype=torch.float16)
    bank = BoundNativeRAETargetBank(
        image_ids=ids,
        grids=grids,
        source_hashes={i: f"sha_{i}" for i in ids},
        model_id="m",
        revision="r",
        weights_sha256="w",
        native_transform="t",
    )
    # Include duplicate trials to verify unique-image deduplication for InfoNCE
    trial_ids = ["img0", "img0", "img1", "img2", "img3", "img4", "img5"]
    x_tok = torch.randn(len(trial_ids), 4, 1, 8)
    diag = evaluate_projected_and_full_latent_diagnostics(
        model=pca_ro, x_tokens=x_tok, y_bank=bank, trial_image_ids=trial_ids,
        norm_scale=0.75, infonce_temp=0.07, batch_size=4, device="cpu",
    )
    assert diag["n_unique_images"] == 6
    for blk_k in ("projected_target_objective", "full_native_target_metrics"):
        b = diag[blk_k]
        assert b["l_latent"] == pytest.approx(b["lg"] + b["ls"] + b["lc_global"] + b["lc_spatial"], rel=1e-6)
        assert b["lc_spatial"] > 0.0
    # Projected-target and full-native-target losses must differ because Q is rank-16 < 32
    assert diag["projected_target_objective"]["l_latent"] != pytest.approx(
        diag["full_native_target_metrics"]["l_latent"], abs=1e-4
    )


def test_stage6_7_stimulus_clustered_bootstrap_ci_invariance():
    from mindseye.stage6_2_rae import stimulus_clustered_paired_bootstrap_ci

    rng = np.random.default_rng(123)
    a1 = rng.normal(0.55, 0.1, size=(1, 128))
    b1 = rng.normal(0.50, 0.1, size=(1, 128))
    ci_1subj = stimulus_clustered_paired_bootstrap_ci(a1, b1, n_draws=1000, seed=7)

    # Replicate exact same per-stimulus scores across 9 subjects:
    # A valid stimulus-clustered CI MUST NOT shrink SE by 1/sqrt(9)!
    a9 = np.repeat(a1, 9, axis=0)
    b9 = np.repeat(b1, 9, axis=0)
    ci_9subj = stimulus_clustered_paired_bootstrap_ci(a9, b9, n_draws=1000, seed=7)

    assert ci_9subj["n_subjects"] == 9 and ci_9subj["n_stimuli"] == 128
    assert ci_9subj["mean"] == pytest.approx(ci_1subj["mean"], abs=1e-12)
    assert ci_9subj["ci_low"] == pytest.approx(ci_1subj["ci_low"], abs=1e-12)
    assert ci_9subj["ci_high"] == pytest.approx(ci_1subj["ci_high"], abs=1e-12)
    assert ci_9subj["se"] == pytest.approx(ci_1subj["se"], abs=1e-12)


def test_stage6_7_ci_metrics_summary_key_alignment():
    import run_stage6_7_multisubject as s67

    # Exact keys returned by s63._score_decoded_rgb plus s67's explicit convnext_2way alias
    mock_summary = {
        "pixel_pearson_r": 0.2,
        "ssim": 0.1,
        "pixel_residual_pearson_r": 0.09,
        "edge_4x4_residual_cos": 0.1,
        "luma_4x4_residual_cos": 0.2,
        "rgb_4x4_residual_cos": 0.15,
        "convnext_cos": 0.35,
        "convnext_pairwise_2way": 0.53,
    }
    mock_summary["convnext_2way"] = float(mock_summary["convnext_pairwise_2way"])
    for mk in s67.CI_METRICS:
        assert mk in mock_summary


