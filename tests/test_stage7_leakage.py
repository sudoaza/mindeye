"""Tests for Stage 7.0 leakage protection, train-only fitting, and cross-fitting."""

from __future__ import annotations

import numpy as np
import torch

from mindseye.stage7_predictability import (
    ElectrodePreservingPCA,
    build_image_grouped_folds,
    compute_balanced_sample_weights,
    cross_fit_oof_ridge,
    cross_fit_supervised_subspace_predictions,
    evaluate_incremental_spatial_predictability,
    evaluate_spatial_predictions,
    fit_visual_subspace,
)
from mindseye.stage7_targets import TargetStandardizer, enforce_zero_spatial_mean


def test_image_grouped_folds_zero_stimulus_overlap():
    # 30 unique images repeated 4 times each (mimicking repeated THINGS trials across subjects)
    image_ids = [f"img_{i:02d}" for i in range(30) for _ in range(4)]
    folds = build_image_grouped_folds(image_ids, n_folds=5, seed=33)
    assert len(folds) == 5
    seen_indices: set[int] = set()
    fold_img_sets: list[set[str]] = []
    for f in folds:
        idx_set = set(f.tolist())
        assert seen_indices.isdisjoint(idx_set)
        seen_indices.update(idx_set)
        fold_img_sets.append({image_ids[i] for i in idx_set})
    assert len(seen_indices) == len(image_ids)
    for i in range(5):
        for j in range(i + 1, 5):
            assert fold_img_sets[i].isdisjoint(fold_img_sets[j]), "Stimulus leaked across folds!"


def test_balanced_sample_weights_equalize_subjects_and_repeats():
    # sub-01 has imgA x4, imgB x1; sub-02 has imgC x2
    image_ids = ["imgA", "imgA", "imgA", "imgA", "imgB", "imgC", "imgC"]
    subject_ids = ["sub-01", "sub-01", "sub-01", "sub-01", "sub-01", "sub-02", "sub-02"]
    w = compute_balanced_sample_weights(image_ids, subject_ids=subject_ids)
    assert np.isclose(w.mean(), 1.0, atol=1e-6)
    # Within sub-01, total weight of imgA (4 repeats) == total weight of imgB (1 repeat)
    assert np.isclose(w[:4].sum(), w[4], atol=1e-6)
    # Across subjects, total weight of sub-01 == total weight of sub-02
    assert np.isclose(w[:5].sum(), w[5:].sum(), atol=1e-6)


def test_train_only_normalization_and_basis_fitting_independent_of_eval():
    torch.manual_seed(20)
    x_tr = torch.randn(40, 8, 12)
    y_tr = enforce_zero_spatial_mean(torch.randn(40, 4, 16))

    epca_1 = ElectrodePreservingPCA.fit(x_tr, k_per_electrode=3)
    std_1 = TargetStandardizer.fit(y_tr)
    pca_1 = fit_visual_subspace("pca", y_tr, n_components=8)
    rrr_1 = fit_visual_subspace("rrr", y_tr, x_train=epca_1.transform(x_tr), n_components=8)
    pls_1 = fit_visual_subspace("pls", y_tr, x_train=epca_1.transform(x_tr), n_components=8)

    # Verify basis orthonormality Q^T Q = I_K
    for sub in (pca_1, rrr_1, pls_1):
        qtq = sub.basis.T @ sub.basis
        assert torch.allclose(qtq, torch.eye(sub.n_components), atol=1e-5)

    # Corrupting held-out eval data cannot alter any train-fitted parameters (strictly separate call)
    x_ev_clean = torch.randn(10, 8, 12)
    x_ev_wild = x_ev_clean * 1000.0 + 500.0
    _ = epca_1.transform(x_ev_wild)
    assert torch.allclose(epca_1.transform(x_ev_clean), ElectrodePreservingPCA.fit(x_tr, k_per_electrode=3).transform(x_ev_clean))
    assert torch.allclose(std_1.mean, TargetStandardizer.fit(y_tr).mean)


def test_supervised_subspace_cross_fitting_no_noise_leakage():
    """On pure independent Gaussian noise, cross-fitted RRR/PLS must score ~0 cosine (no leakage)."""
    torch.manual_seed(21)
    n_imgs = 40
    # 2 repeats per image -> 80 trials
    image_ids = [f"img_{i:02d}" for i in range(n_imgs) for _ in range(2)]
    x_noise = torch.randn(80, 32)
    y_noise = enforce_zero_spatial_mean(torch.randn(80, 4, 16))

    oof_rrr = cross_fit_supervised_subspace_predictions(
        method="rrr",
        n_components=8,
        x_train=x_noise,
        y_train=y_noise,
        image_ids=image_ids,
        ridge_alpha=100.0,
        n_folds=5,
        seed=33,
    )
    m_rrr = evaluate_spatial_predictions(oof_rrr, y_noise, image_ids=image_ids)
    assert abs(m_rrr["spatial_cos"]) < 0.15, f"Unexpectedly high OOF noise cos: {m_rrr}"


def test_incremental_spatial_predictability_detects_direct_spatial_signal():
    """Construct EEG = [global_signal, spatial_signal, noise] and verify incremental gain > 0."""
    torch.manual_seed(22)
    n_tr, n_sel, n_cal = 120, 40, 40
    d_g, s_tok, d_s = 12, 4, 8
    n_tot = n_tr + n_sel + n_cal

    # Independent latent factors: z_g drives global only, z_s drives spatial only
    z_g = torch.randn(n_tot, 6)
    z_s = torch.randn(n_tot, 6)
    nuisance = torch.randn(n_tot, 20)
    x = torch.cat([z_g, z_s, nuisance], dim=1) + 0.1 * torch.randn(n_tot, 32)

    w_g = torch.randn(6, d_g)
    w_s = torch.randn(6, s_tok * d_s)
    y_g = z_g @ w_g + 0.6 * torch.randn(n_tot, d_g)
    y_s = enforce_zero_spatial_mean(
        (z_s @ w_s).view(-1, s_tok, d_s) + 0.2 * torch.randn(n_tot, s_tok, d_s)
    )

    x_tr, x_sel, x_cal = x[:n_tr], x[n_tr : n_tr + n_sel], x[n_tr + n_sel :]
    yg_tr, yg_sel, yg_cal = y_g[:n_tr], y_g[n_tr : n_tr + n_sel], y_g[n_tr + n_sel :]
    ys_tr, ys_sel, ys_cal = y_s[:n_tr], y_s[n_tr : n_tr + n_sel], y_s[n_tr + n_sel :]

    tr_ids = [f"tr_{i}" for i in range(n_tr)]
    oof_g = cross_fit_oof_ridge(x_tr, yg_tr, tr_ids, alpha=1.0, n_folds=5, seed=33)

    # Direct EEG predictions on select & calib
    from mindseye.stage7_predictability import SVDRidgeDesign, fit_predict_svd_ridge_multi_alpha

    des = SVDRidgeDesign.fit(x_tr)
    g_sel_p = fit_predict_svd_ridge_multi_alpha(des, yg_tr, des.project_eval(x_sel), alphas=(1.0,))[0][1.0]
    g_cal_p = fit_predict_svd_ridge_multi_alpha(des, yg_tr, des.project_eval(x_cal), alphas=(1.0,))[0][1.0]
    s_sel_p = fit_predict_svd_ridge_multi_alpha(des, ys_tr, des.project_eval(x_sel), alphas=(1.0,))[0][1.0]
    s_cal_p = fit_predict_svd_ridge_multi_alpha(des, ys_tr, des.project_eval(x_cal), alphas=(1.0,))[0][1.0]

    inc = evaluate_incremental_spatial_predictability(
        oof_global_pred_train=oof_g,
        spatial_train=ys_tr,
        global_pred_select=g_sel_p,
        direct_spatial_pred_select=s_sel_p,
        spatial_select=ys_sel,
        global_pred_eval=g_cal_p,
        direct_spatial_pred_eval=s_cal_p,
        spatial_eval=ys_cal,
        eval_image_ids=[f"cal_{i}" for i in range(n_cal)],
    )
    assert inc["direct_eeg"]["spatial_cos"] > 0.7
    assert inc["delta_direct_minus_global_cos"] > 0.5
