"""Contract & regression tests for Stage 6.2 — Canonical Native-RAE Reconstruction."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_stage6_2_native_rae as s62
from mindseye.generation.recovery_rae import RELEASES
from mindseye.models.reconstruction_first import ReconstructionFirstReadout, decompose
from mindseye.stage6_2_rae import (
    BoundNativeRAETargetBank,
    apply_scalar_amplitude_gains,
    assert_all_frozen,
    build_ubm_token_binding,
    derange_by_image_id,
    effective_rank_from_vectors,
    evaluate_stage6_2_promotion_gate,
    fit_reference_indexed,
    fit_scalar_amplitude_gains_streaming,
    load_bound_ubm_tokens,
    model_state_dict_sha256,
    paired_image_bootstrap_ci,
    reconstruct_calibrated_grid,
    reshape_ubm_tokens,
    sample_train_matched_random_tokens,
    save_bound_ubm_tokens,
    verify_and_reshape_ubm_tokens,
    verify_disjoint_content_hashes,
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
