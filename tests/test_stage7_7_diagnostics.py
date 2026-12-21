"""Unit tests for Stage 7.7 — DINO Representation Fidelity & Generative Conditioning Audit.

Covers all 14 required automated tests in Stage 7.7 §12 (pure CPU, fast, deterministic).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file as save_safetensors_pt

from mindseye.cache import sha256_file
from mindseye.stage7_1_unified_base import reconstruct_native_base_latent
from mindseye.stage7_targets import enforce_zero_spatial_mean, upsample_spatial_grid_tokens
from mindseye.stage7_7_diagnostics import (
    assert_zero_sealed_access,
    audit_calibration_and_estimators,
    build_subject_stimulus_index,
    clip_spatial_norm,
    compute_calibration_estimators,
    corrupt_angular_orthogonal,
    cross_repetition_covariance_audit,
    dct2_spatial_4x4,
    decompose_repetition_variance,
    directional_alignment_audit,
    evaluate_pca_subspace_alignment,
    fit_gt_dino_pca,
    holm_bonferroni_adjust,
    idct2_spatial_4x4,
    linear_cka,
    make_orthonormal_dct2_matrix,
    paired_variant_bootstrap_comparison,
    representation_geometry_audit,
    sample_correlated_residual_noise,
    select_stratified_dev_select_subset,
    spatial_dct_frequency_audit,
    spatial_global_independence_audit,
    verify_dev_representations_manifest,
)


def _make_fake_dev_repr_dir(tmp_path: Path) -> Path:
    repr_dir = tmp_path / "dev_representations"
    repr_dir.mkdir(parents=True, exist_ok=True)
    subjects = ["sub-01", "sub-02"]
    sel_ids = [f"stim-{i:04d}" for i in range(6)]
    all_rows = []
    first_rows = []
    for s in subjects:
        for i, iid in enumerate(sel_ids):
            n_reps = 2 + (i % 3)  # unequal: 2, 3, 4
            for r in range(n_reps):
                all_rows.append({"subject": s, "stimulus_id": iid, "bank_idx": i, "rep_idx": r, "val_multirep_row_idx": r})
            first_rows.append({"subject": s, "stimulus_id": iid, "bank_idx": i, "val_multirep_row_idx": 0})
    n_all = len(all_rows)
    n_first = len(first_rows)

    files_meta = {}
    specs = {
        "stage72_dev_predictions.safetensors": {"shared_pooled": torch.randn(n_all, 8)},
        "stage76b_repair_dev_predictions.safetensors": {"pred_dino_l12": torch.randn(n_all, 8)},
        "stage76b_repair_ubm_tokens_first_trial.safetensors": {"ubm_tokens_pre_pool": torch.randn(n_first, 4, 8)},
        "dev_targets_and_stats.safetensors": {"gt_dino_l12_global": torch.randn(len(sel_ids), 8)},
    }
    for fname, tensors in specs.items():
        fp = repr_dir / fname
        save_safetensors_pt(tensors, str(fp))
        files_meta[fname] = {
            "path": str(fp),
            "sha256": sha256_file(fp),
            "size_bytes": int(fp.stat().st_size),
            "tensors": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in tensors.items()},
        }

    manifest = {
        "schema": "stage7_6b_repair_dev_representations_v1",
        "split": "dev_select",
        "n_stimuli": len(sel_ids),
        "n_subjects": len(subjects),
        "subjects": subjects,
        "n_all_rep_rows": n_all,
        "n_first_trial_rows": n_first,
        "files": files_meta,
        "sel_image_ids": sel_ids,
        "all_rep_row_alignment": all_rows,
        "first_trial_token_alignment": first_rows,
    }
    (repr_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return repr_dir


# 1. Repetition and stimulus alignment + zero sealed cohort access
def test_manifest_alignment_and_zero_sealed(tmp_path: Path) -> None:
    repr_dir = _make_fake_dev_repr_dir(tmp_path)
    out = verify_dev_representations_manifest(
        repr_dir,
        sealed_id_sets={"sealed_512d": ["sealed-0001", "sealed-0002"]},
        verify_hashes=True,
    )
    assert out["n_stimuli"] == 6
    assert out["n_subjects"] == 2
    assert out["sealed_disjointness_checked"]["sealed_512d"] == 2

    # Overlapping sealed ID must strictly raise
    with pytest.raises(AssertionError, match="zero-sealed violation"):
        assert_zero_sealed_access(["stim-0000", "stim-0001"], {"sealed_512d": ["stim-0001"]})

    # Tampered SHA-256 must raise
    man_p = repr_dir / "manifest.json"
    man = json.loads(man_p.read_text())
    man["files"]["stage72_dev_predictions.safetensors"]["sha256"] = "0" * 64
    man_p.write_text(json.dumps(man))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_dev_representations_manifest(repr_dir, verify_hashes=True)

    # Non-contiguous rep_idx must raise
    repr_dir2 = _make_fake_dev_repr_dir(tmp_path / "b")
    man2_p = repr_dir2 / "manifest.json"
    man2 = json.loads(man2_p.read_text())
    man2["all_rep_row_alignment"][1]["rep_idx"] = 5
    man2_p.write_text(json.dumps(man2))
    with pytest.raises(ValueError, match="Non-contiguous rep_idx"):
        verify_dev_representations_manifest(repr_dir2, verify_hashes=True)


# 2 & 3. Unequal repetition counts & known synthetic signal/noise recovery
def test_unequal_reps_and_synthetic_signal_noise_recovery() -> None:
    rng = np.random.default_rng(12345)
    n_stim = 400
    dim = 24
    true_sig_var_per_dim = 2.0
    true_noise_var_per_dim = 3.0
    counts = rng.choice([1, 2, 3, 4, 5], size=n_stim, p=[0.1, 0.2, 0.3, 0.25, 0.15])

    stim_signal = rng.normal(0.0, np.sqrt(true_sig_var_per_dim), size=(n_stim, dim))
    xs, sids = [], []
    by_stim = []
    pos = 0
    for i, c in enumerate(counts):
        locs = []
        for _ in range(int(c)):
            xs.append(stim_signal[i] + rng.normal(0.0, np.sqrt(true_noise_var_per_dim), size=dim))
            sids.append(i)
            locs.append(pos)
            pos += 1
        by_stim.append(locs)
    x = np.stack(xs, axis=0)
    sids_arr = np.asarray(sids, dtype=np.int64)

    dec = decompose_repetition_variance(x, sids_arr)
    expected_sig_tot = true_sig_var_per_dim * dim
    expected_noise_tot = true_noise_var_per_dim * dim
    expected_rel1 = true_sig_var_per_dim / (true_sig_var_per_dim + true_noise_var_per_dim)

    assert abs(dec["reproducible_signal_variance"] - expected_sig_tot) / expected_sig_tot < 0.12
    assert abs(dec["within_stimulus_noise_variance"] - expected_noise_tot) / expected_noise_tot < 0.08
    assert abs(dec["single_trial_reliability"] - expected_rel1) < 0.03
    # Naive variance of averages MUST exceed unbiased signal variance when noise > 0
    assert dec["between_stimulus_naive_avg_variance"] > dec["reproducible_signal_variance"]

    # Cross-repetition covariance recovers known low-rank signal dimensionality (rank=5)
    # Test BOTH D <= 2*n (direct) and D > 2*n (exact Gram trick!)
    for d_test in (32, 320):
        n_s = 120
        rank = 5
        u_true = rng.normal(0, 1, size=(n_s, rank))
        w_true = np.linalg.qr(rng.normal(0, 1, size=(d_test, rank)))[0]
        sig = (u_true @ w_true.T) * 2.5
        rows_x = []
        b_s = []
        idx = 0
        for i in range(n_s):
            locs = []
            for _ in range(4):
                rows_x.append(sig[i] + rng.normal(0, 0.25, size=d_test))
                locs.append(idx)
                idx += 1
            b_s.append(locs)
        cov_res = cross_repetition_covariance_audit(
            np.stack(rows_x, axis=0), b_s, n_splits=10, n_spec_splits=4, n_null_shuffles=5, seed=7
        )
        assert cov_res["split_half_cosine_mean"] > 0.70
        assert cov_res["split_half_pairwise_2way_mean"] > 0.90
        assert cov_res["n_eigs_above_null_max_p95"] == rank
        assert 3.5 <= cov_res["effective_rank_cv"] <= 6.5


# 4 & 5. PCA fit isolation & cross-fitting isolation
def test_pca_fit_isolation_and_cross_fitting_isolation() -> None:
    rng = np.random.default_rng(42)
    y_train = rng.normal(0, 1, size=(300, 32))
    # Give train_fit clear anisotropic spectrum
    scales = np.linspace(3.0, 0.2, 32)
    y_train = y_train * scales[None, :]
    pca = fit_gt_dino_pca(y_train)
    v = pca["components"]
    assert np.allclose(v.T @ v, np.eye(32), atol=1e-10)
    assert np.all(np.diff(pca["eigenvalues"]) <= 1e-10)

    # Pure independent noise evaluated out-of-fold must NOT leak positive R2 or >0.55 2-way!
    p_noise = rng.normal(0, 1, size=(200, 32))
    y_eval = rng.normal(0, 1, size=(200, 32)) * scales[None, :]
    mu = pca["mean"]
    geom = representation_geometry_audit(p_noise, y_eval, mu, n_folds=5, seed=99)
    assert geom["cv_orthogonal_procrustes"]["pairwise_2way"] < 0.56
    assert geom["cv_scalar_calibration"]["oos_r2"] < 0.05
    assert geom["cv_diagonal_shrunk_calibration"]["oos_r2"] < 0.05

    # Rotated signal: Procrustes MUST recover high alignment out-of-fold!
    q, _ = np.linalg.qr(rng.normal(0, 1, size=(32, 32)))
    p_rot = (y_eval - mu) @ q.T + mu
    geom_rot = representation_geometry_audit(p_rot, y_eval, mu, n_folds=5, seed=99)
    assert geom_rot["cv_orthogonal_procrustes"]["cosine"] > 0.90
    assert geom_rot["cv_orthogonal_procrustes"]["pairwise_2way"] > 0.98

    # PCA subspace alignment check
    pca_eval = evaluate_pca_subspace_alignment(y_eval, y_eval, pca, ks=(8, 16, 32))
    assert abs(pca_eval["cumulative"]["32"]["cosine"] - 1.0) < 1e-6
    assert abs(pca_eval["cumulative"]["32"]["oos_r2"] - 1.0) < 1e-6


# 6 & 7. Spatial centering, global residualization isolation & DCT invertibility
def test_spatial_centering_independence_and_dct_invertibility() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(2.5, 1.0, size=(32, 16, 12))
    x_zm = enforce_zero_spatial_mean(torch.from_numpy(x)).numpy()
    assert np.max(np.abs(x_zm.mean(axis=1))) < 1e-12

    # Upsampling preserves exact zero spatial mean
    up = upsample_spatial_grid_tokens(torch.from_numpy(x_zm).float(), target_grid_size=16)
    assert float(up.mean(dim=1).abs().max().item()) < 1e-5

    # Orthonormal 2D DCT invertibility & Parseval energy preservation
    c = make_orthonormal_dct2_matrix(4)
    assert np.allclose(c.T @ c, np.eye(4), atol=1e-12)
    coeff = dct2_spatial_4x4(x_zm)
    recon = idct2_spatial_4x4(coeff).reshape(32, 16, 12)
    assert np.max(np.abs(recon - x_zm)) < 1e-12
    assert abs(float(np.sum(coeff ** 2)) - float(np.sum(x_zm ** 2))) < 1e-10
    # DC (0,0) energy MUST be zero for zero-mean spatial residual!
    assert float(np.sum(coeff[:, 0, 0, :] ** 2)) < 1e-22

    # Spatial DCT audit check
    dct_res = spatial_dct_frequency_audit(x_zm, x_zm)
    assert dct_res["dc_gt_energy_check"] < 1e-20
    assert abs(dct_res["cosine_alignment_4x4"][0][1] - 1.0) < 1e-6

    # Global residualization: if S and Y are purely linear functions of G, residual cosine -> ~0
    g = rng.normal(0, 1, size=(100, 10))
    w_s = rng.normal(0, 1, size=(10, 16 * 8))
    s_pure_g = (g @ w_s).reshape(100, 16, 8)
    s_pure_g -= s_pure_g.mean(axis=1, keepdims=True)
    y_pure_g = s_pure_g + rng.normal(0, 0.2, size=(100, 16, 8))
    y_pure_g -= y_pure_g.mean(axis=1, keepdims=True)
    ind_g = spatial_global_independence_audit(g, s_pure_g, y_pure_g, n_folds=5, seed=11)
    assert ind_g["before_global_residualization"]["spatial_cosine"] > 0.80
    assert abs(ind_g["after_global_residualization"]["spatial_cosine"]) < 0.15

    # If S has genuine G-independent spatial signal matching Y, residual cosine & pos 2-way stay high!
    ind_sig = rng.normal(0, 1.5, size=(100, 16, 8))
    ind_sig -= ind_sig.mean(axis=1, keepdims=True)
    s_indep = s_pure_g + ind_sig
    y_indep = s_pure_g + ind_sig + rng.normal(0, 0.2, size=(100, 16, 8))
    y_indep -= y_indep.mean(axis=1, keepdims=True)
    ind_s = spatial_global_independence_audit(g, s_indep, y_indep, n_folds=5, seed=11)
    assert ind_s["after_global_residualization"]["spatial_cosine"] > 0.85
    assert ind_s["after_global_residualization"]["pos_correct_vs_shuffled_2way"] > 0.95
    assert ind_s["incremental_r2_from_spatial_over_global"] > 0.15


# 8, 9, 10 & 12. Angular corruption accuracy, oracle identity at cos=1, spatial norm clipping, seed determinism
def test_angular_corruption_oracle_identity_and_norm_clipping() -> None:
    torch.manual_seed(0)
    y_g = torch.randn(32, 768)
    y_s = enforce_zero_spatial_mean(torch.randn(32, 16, 768))

    # Oracle identity at cosine = 1.0
    g_id = corrupt_angular_orthogonal(y_g, 1.0, target_norm=None, zero_spatial_mean=False)
    s_id = corrupt_angular_orthogonal(y_s, 1.0, target_norm=None, zero_spatial_mean=True)
    assert torch.allclose(g_id, y_g, atol=1e-5)
    assert torch.allclose(s_id, y_s, atol=1e-5)

    # Exact target cosine & norm & zero spatial mean across cosines (including 0.0 and negative)
    for c_val in (0.0, 0.07, 0.25, 0.50, -0.10):
        gen1 = torch.Generator().manual_seed(777)
        gen2 = torch.Generator().manual_seed(777)
        g_cor1 = corrupt_angular_orthogonal(y_g, c_val, target_norm=12.5, generator=gen1, zero_spatial_mean=False)
        g_cor2 = corrupt_angular_orthogonal(y_g, c_val, target_norm=12.5, generator=gen2, zero_spatial_mean=False)
        # Matched seed determinism
        assert torch.allclose(g_cor1, g_cor2, atol=0.0)
        cos_g = torch.nn.functional.cosine_similarity(g_cor1, y_g, dim=1)
        assert torch.allclose(cos_g, torch.full_like(cos_g, c_val), atol=1e-5)
        assert torch.allclose(g_cor1.norm(dim=1), torch.full((32,), 12.5), atol=1e-4)

        gen_s = torch.Generator().manual_seed(888)
        s_cor = corrupt_angular_orthogonal(y_s, c_val, target_norm=45.0, generator=gen_s, zero_spatial_mean=True)
        cos_s = torch.nn.functional.cosine_similarity(s_cor.flatten(1), y_s.flatten(1), dim=1)
        assert torch.allclose(cos_s, torch.full_like(cos_s, c_val), atol=1e-5)
        assert torch.allclose(s_cor.flatten(1).norm(dim=1), torch.full((32,), 45.0), atol=1e-3)
        assert float(s_cor.mean(dim=1).abs().max().item()) < 1e-5

    # Correlated residual noise preserves zero spatial mean
    rg = torch.randn(64, 768)
    rs = enforce_zero_spatial_mean(torch.randn(64, 16, 768))
    ng, ns = sample_correlated_residual_noise(rg, rs, 32, generator=torch.Generator().manual_seed(19))
    assert ng.shape == (32, 768)
    assert ns.shape == (32, 16, 768)
    assert float(ns.mean(dim=1).abs().max().item()) < 1e-5

    # Direction-preserving spatial norm clipping
    norms_before = y_s.flatten(1).norm(dim=1)
    thr = float(torch.median(norms_before).item())
    clipped = clip_spatial_norm(y_s, thr)
    norms_after = clipped.flatten(1).norm(dim=1)
    assert float(norms_after.max().item()) <= thr + 1e-4
    # Norms below threshold untouched
    below = norms_before <= thr
    assert torch.allclose(clipped[below], y_s[below], atol=1e-6)
    # Direction preserved identically (cos == 1.0)
    cos_dir = torch.nn.functional.cosine_similarity(clipped.flatten(1), y_s.flatten(1), dim=1)
    assert torch.allclose(cos_dir, torch.ones_like(cos_dir), atol=1e-6)


# 11 & 14. Exact locked latent construction & calibration estimator checks
def test_locked_latent_composition_and_calibration_audit() -> None:
    torch.manual_seed(3)
    b, d = 16, 768
    g = torch.randn(b, d)
    s = torch.randn(b, 16, d)
    pos = torch.randn(256, d)

    z = reconstruct_native_base_latent(g, s, pos, global_scale=1.6118, spatial_scale=15.2474)
    s_zm = s - s.mean(dim=1, keepdim=True)
    s_up = upsample_spatial_grid_tokens(s_zm, target_grid_size=16)
    z_ref = (pos.unsqueeze(0) + 1.6118 * g[:, None, :] + 15.2474 * s_up).transpose(1, 2).contiguous().view(b, d, 16, 16)
    assert torch.allclose(z, z_ref, atol=1e-5)

    # Zero global / zero spatial edge cases
    z_g0 = reconstruct_native_base_latent(g, s, pos, global_scale=0.0, spatial_scale=1.0)
    z_s0 = reconstruct_native_base_latent(g, s, pos, global_scale=1.0, spatial_scale=0.0)
    assert torch.allclose(z_g0, (pos.unsqueeze(0) + s_up).transpose(1, 2).view(b, d, 16, 16), atol=1e-5)
    assert torch.allclose(z_s0, (pos.unsqueeze(0) + g[:, None, :]).transpose(1, 2).view(b, d, 16, 16), atol=1e-5)

    # Calibration estimators exact on known scaled target
    y_np = g.numpy().astype(np.float64)
    est = compute_calibration_estimators(y_np * 0.25, y_np)
    assert abs(est["alpha_rms"] - 4.0) < 1e-6
    assert abs(est["alpha_ls"] - 4.0) < 1e-6
    assert abs(est["alpha_median"] - 4.0) < 1e-6

    # Full audit runs cleanly & verifies zero recomposition error
    audit = audit_calibration_and_estimators(
        pred_g_first=g * 0.3, pred_s_first=s * 0.06,
        pred_g_avg=g * 0.25, pred_s_avg=s * 0.05,
        gt_g=g, gt_s=s_zm,
        train_fit_gt_g=torch.randn(64, d), train_fit_gt_s=enforce_zero_spatial_mean(torch.randn(64, 16, d)),
        train_position_mean=pos, train_fit_mean_g=torch.zeros(d),
        scaler12_mean=torch.zeros(d), scaler_s12_mean=torch.zeros(16 * d),
        locked_g_scale=1.6118, locked_s_scale=15.2474,
        locked_g_scale_uncapped=3.2236, locked_s_scale_uncapped=15.2474,
    )
    assert audit["implementation_audit"]["recomposition_max_abs_diff"] < 1e-5
    assert audit["implementation_audit"]["upsampled_16x16_enforced_spatial_mean_l2"] < 1e-5


def test_stratified_selection_directional_and_holm_bootstrap() -> None:
    rng = np.random.default_rng(5)
    gt = rng.normal(0, 1, size=(120, 32))
    mu = np.zeros(32)
    preds = {s: gt + rng.normal(0, 1.5, size=(120, 32)) for s in ("sub-01", "sub-05", "sub-09")}
    ids = [f"img-{i:04d}" for i in range(120)]
    sel = select_stratified_dev_select_subset(preds, gt, mu, ids, n_total=32, n_grid=8, seed=20260707)
    assert sel["n_selected"] == 32
    assert sel["n_grid"] == 8
    assert len(set(sel["selected_ids"])) == 32
    assert all(gid in sel["selected_ids"] for gid in sel["grid_ids"])

    da = directional_alignment_audit(preds["sub-01"], gt, mu)
    assert abs(da["parallel_energy_fraction_mean"] + da["orthogonal_energy_fraction_mean"] - 1.0) < 1e-9
    assert 0.0 <= linear_cka(preds["sub-01"], gt) <= 1.0 + 1e-9

    adj = holm_bonferroni_adjust({"a": 0.001, "b": 0.02, "c": 0.5})
    assert adj["a"] == pytest.approx(0.003)
    assert adj["b"] == pytest.approx(0.04)
    assert adj["c"] == pytest.approx(0.5)

    cand = {s: {"m": rng.normal(0.6, 0.05, size=32)} for s in ("sub-01", "sub-05", "sub-09")}
    base = {s: {"m": rng.normal(0.5, 0.05, size=32)} for s in ("sub-01", "sub-05", "sub-09")}
    pb = paired_variant_bootstrap_comparison(cand, base, ["m"], n_boot=512, seed=7)
    assert pb["m"]["ci_low"] > 0.0
    assert pb["m"]["p_two_sided_boot"] < 0.05
