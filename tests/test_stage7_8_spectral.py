"""Automated tests for Stage 7.8 Phase B/C spectral filtering & spatial DCT compression."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mindseye.stage7_1_unified_base import reconstruct_native_base_latent
from mindseye.stage7_7_diagnostics import (
    assert_zero_sealed_access,
    dct2_spatial_4x4,
    holm_bonferroni_adjust,
    idct2_spatial_4x4,
    paired_variant_bootstrap_comparison,
)
from mindseye.stage7_8_spectral import (
    MODES_S0,
    MODES_S1,
    MODES_S2,
    apply_global_spectral_variant,
    apply_spatial_dct_mask,
    build_stage78_latent,
    evaluate_native_latent_fidelity,
    fit_six_band_shrinkage,
    fit_train_fit_dino_pca_basis,
    make_spatial_dct_mask,
    pca_project,
    pca_reconstruct,
    restore_residual_norm,
)


def test_pca_round_trip_identity() -> None:
    """train_fit PCA basis is orthonormal and unmodified round trip reproduces input."""
    rng = np.random.default_rng(10)
    tr = rng.normal(size=(900, 768)) + 0.15
    basis = fit_train_fit_dino_pca_basis(tr)
    U, mu = basis["U"], basis["mu"]
    assert U.shape == (768, 768)
    assert mu.shape == (768,)
    assert basis["orthonormality_max_err"] < 1e-11

    x = torch.from_numpy(rng.normal(size=(32, 768)).astype(np.float32))
    coeff = pca_project(x, U, mu)
    rec = pca_reconstruct(coeff, U, mu)
    assert float((x - rec).abs().max().item()) < 1e-4

    # G0 identity & G1 retains strictly first 256 components
    g0 = apply_global_spectral_variant(x, "G0", U=U, mu=mu)
    assert float((g0 - x).abs().max().item()) == 0.0

    g1 = apply_global_spectral_variant(x, "G1", U=U, mu=mu, pca_cutoff=256)
    c1 = pca_project(g1, U, mu)
    assert float((c1[:, :256] - coeff[:, :256]).abs().max().item()) < 1e-4
    assert float(c1[:, 256:].abs().max().item()) < 1e-4


def test_spectral_shrinkage_calibration_isolation_and_bounds() -> None:
    """Six-band shrinkage enforces zero eval overlap, equal subject/stim weights, and [0, 1] clamp."""
    rng = np.random.default_rng(21)
    tr = rng.normal(size=(850, 768))
    basis = fit_train_fit_dino_pca_basis(tr)
    U, mu = basis["U"], basis["mu"]

    # Construct synthetic holdout where band 0 has gain ~0.8, band 5 has negative correlation (clamped to 0)
    n_cal = 40
    cal_ids = [f"cal_{i:03d}" for i in range(n_cal)]
    gt_c = rng.normal(size=(n_cal, 768))
    gt = torch.from_numpy((gt_c @ basis["U_f64"].T + basis["mu_f64"]).astype(np.float32))

    p_c = gt_c.copy()
    p_c[:, :8] = gt_c[:, :8] * 1.25  # optimal gain ~0.8
    p_c[:, 256:] = -gt_c[:, 256:]    # negative -> clamped to 0.0
    pred = torch.from_numpy((p_c @ basis["U_f64"].T + basis["mu_f64"]).astype(np.float32))

    cal = fit_six_band_shrinkage(
        pred_by_subject={"sub-01": pred, "sub-02": pred},
        gt_by_subject={"sub-01": gt, "sub-02": gt},
        stimulus_ids_by_subject={"sub-01": cal_ids, "sub-02": cal_ids},
        U=U,
        mu=mu,
        forbidden_eval_ids=["dev_001", "dev_002"],
    )
    assert cal["zero_eval_overlap_verified"] is True
    assert 0.75 < cal["w_applied"][0] < 0.85
    assert cal["w_unclipped"][-1] < 0.0
    assert cal["w_applied"][-1] == 0.0
    assert all(0.0 <= w <= 1.0 for w in cal["w_applied"])

    # Calibration leakage raises AssertionError immediately
    with pytest.raises(AssertionError):
        fit_six_band_shrinkage(
            pred_by_subject={"sub-01": pred},
            gt_by_subject={"sub-01": gt},
            stimulus_ids_by_subject={"sub-01": cal_ids},
            U=U,
            mu=mu,
            forbidden_eval_ids=["cal_010"],
        )


def test_dct_round_trip_exact_masks_and_zero_mean() -> None:
    """2D DCT-II round trip is exact; S0/S1/S2 enforce exact masks, zero DC, and zero spatial mean."""
    rng = np.random.default_rng(33)
    s_raw = rng.normal(size=(16, 16, 64)) + 3.5  # Deliberately non-zero spatial mean
    c = dct2_spatial_4x4(s_raw)
    s_rt = idct2_spatial_4x4(c).reshape(16, 16, 64)
    assert float(np.max(np.abs(s_raw - s_rt))) < 1e-11

    s_t = torch.from_numpy(s_raw.astype(np.float32))
    for sid, expected_modes in (("S0", MODES_S0), ("S1", MODES_S1), ("S2", MODES_S2)):
        masked = apply_spatial_dct_mask(s_t, sid)
        assert masked.shape == s_t.shape
        # Spatial zero-mean strictly preserved
        assert float(masked.mean(dim=1).abs().max().item()) < 1e-5
        # Verify exact DCT coefficients: DC == 0, excluded modes == 0, kept modes preserved
        cm = dct2_spatial_4x4(masked.numpy().astype(np.float64))
        c_zm = dct2_spatial_4x4((s_t - s_t.mean(dim=1, keepdim=True)).numpy().astype(np.float64))
        assert float(np.max(np.abs(cm[:, 0, 0, :]))) < 1e-5
        keep_set = set(expected_modes)
        for u in range(4):
            for v in range(4):
                if (u, v) in keep_set:
                    assert float(np.max(np.abs(cm[:, u, v, :] - c_zm[:, u, v, :]))) < 1e-4
                else:
                    assert float(np.max(np.abs(cm[:, u, v, :]))) < 1e-5
        mask_arr = make_spatial_dct_mask(sid)
        assert mask_arr[0, 0] == 0.0
        assert int(mask_arr.sum()) == len(expected_modes)


def test_norm_restoration_and_zero_edge_case() -> None:
    """restore_residual_norm restores per-observation L2 norm & handles zero vectors safely."""
    orig = torch.tensor([[3.0, 4.0, 0.0], [0.0, 5.0, 12.0], [1.0, 2.0, 2.0]], dtype=torch.float32)
    filt = torch.tensor([[0.6, 0.8, 0.0], [0.0, 0.0, 0.0], [0.1, 0.0, 0.0]], dtype=torch.float32)
    restored = restore_residual_norm(orig, filt)
    assert torch.isfinite(restored).all()
    assert float(restored[0].norm().item()) == pytest.approx(5.0, abs=1e-5)
    assert float(restored[1].norm().item()) == pytest.approx(0.0, abs=1e-7)
    assert float(restored[2].norm().item()) == pytest.approx(3.0, abs=1e-5)

    # End-to-end G3 preserves centered residual norm while matching G2 direction
    rng = np.random.default_rng(55)
    basis = fit_train_fit_dino_pca_basis(rng.normal(size=(800, 768)))
    U, mu = basis["U"], basis["mu"]
    gains = torch.cat([torch.full((256,), 0.5), torch.full((512,), 0.05)])
    x = torch.from_numpy(rng.normal(size=(10, 768)).astype(np.float32))
    g2 = apply_global_spectral_variant(x, "G2", U=U, mu=mu, per_dim_gain=gains)
    g3 = apply_global_spectral_variant(x, "G3", U=U, mu=mu, per_dim_gain=gains)
    orig_norms = (x - mu).norm(dim=-1)
    g3_norms = (g3 - mu).norm(dim=-1)
    assert float((orig_norms - g3_norms).abs().max().item()) < 1e-4
    cos_dir = torch.nn.functional.cosine_similarity(g2 - mu, g3 - mu, dim=-1)
    assert float(cos_dir.min().item()) > 0.9999


def test_locked_latent_reconstruction_parity_and_paired_eval_consistency() -> None:
    """R0 reproduces Stage 7.7 B1-00 native latent bit-for-bit; paired bootstrap & sealed guard hold."""
    torch.manual_seed(99)
    rng = np.random.default_rng(99)
    basis = fit_train_fit_dino_pca_basis(rng.normal(size=(800, 768)))
    U, mu = basis["U"], basis["mu"]

    pg = torch.randn(8, 768)
    ps = torch.randn(8, 16, 768) + 0.5
    pos_mu = torch.randn(256, 768)
    g_sc, s_sc = 0.8059, 15.2474

    z_ref = reconstruct_native_base_latent(pg, ps, pos_mu, global_scale=g_sc, spatial_scale=s_sc)
    z_r0, _, _ = build_stage78_latent(
        global_vec=pg, spatial_4x4=ps, pos_mean_256=pos_mu,
        global_variant="G0", spatial_variant="S0",
        U=U, mu=mu, per_dim_gain=None, global_scale=g_sc, spatial_scale=s_sc,
    )
    assert float((z_ref - z_r0).abs().max().item()) == 0.0

    # Native full-space latent fidelity smoke check
    gt = pg + 0.1 * torch.randn_like(pg)
    fid = evaluate_native_latent_fidelity(pg, gt, mu, U=U)
    assert fid["centered_cosine"] > 0.95
    assert fid["pairwise_2way"] > 0.95

    # Paired stimulus-clustered bootstrap consistency & Holm adjustment
    base_pi = {"sub-01": {"c2w": np.full(32, 0.55)}, "sub-05": {"c2w": np.full(32, 0.57)}}
    cand_pi = {"sub-01": {"c2w": np.full(32, 0.60)}, "sub-05": {"c2w": np.full(32, 0.62)}}
    comp = paired_variant_bootstrap_comparison(cand_pi, base_pi, ("c2w",), n_boot=512, seed=7)
    assert comp["c2w"]["mean"] == pytest.approx(0.05, abs=1e-9)
    assert comp["c2w"]["ci_low"] > 0.0
    holm = holm_bonferroni_adjust({"R1": 0.005, "R2": 0.02, "R3": 0.50})
    assert holm["R1"] <= holm["R2"] <= holm["R3"]

    assert_zero_sealed_access(["dev_1"], {"sealed_512c": ["s1"], "sealed_512d": ["s2"]})
