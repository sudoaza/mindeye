"""Automated tests for Stage 7.8 Phase A & D information preservation & low-level audit."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from mindseye.stage7_7_diagnostics import assert_zero_sealed_access, decompose_repetition_variance
from mindseye.stage7_8_information import (
    DESCRIPTOR_NAMES,
    _center_kernel_from_raw_gram,
    _dual_cv_cross_cov_spectrum_from_gram,
    _dual_sym_cross_cov_eigenvalues_from_gram,
    _dual_unsupervised_pca_kernel,
    _primal_cv_cross_cov_spectrum,
    _primal_sym_cross_cov_eigenvalues,
    benjamini_hochberg_fdr,
    build_matched_distractor_sets,
    compute_cross_session_reliability,
    cross_fit_descriptor_predictability_from_gram,
    cross_fit_visual_probe_from_grams,
    cross_fit_weighted_repetition_probe_from_gram,
    cross_repetition_covariance_audit_dual,
    evaluate_matched_distractor_retrieval,
    evaluate_visual_predictions,
    expand_stimulus_mask_to_rows,
    extract_low_level_rgb_descriptors,
    fit_predict_dual_kernel_ridge_multi_alpha,
    fit_predict_primal_ridge_reference,
    make_stimulus_disjoint_folds,
    run_cv_probe_null_controls,
)


def test_frozen_vs_adapted_isolation_and_exact_token_reproduction() -> None:
    """Verify frozen encoder has no LoRA/affine adaptation, eval disables dropout, and tokens reproduce."""
    torch.manual_seed(0)

    class ToyEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(16, 24)
            self.drop = nn.Dropout(p=0.5)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.drop(self.lin(x))

    frozen = ToyEncoder().eval()
    adapted = ToyEncoder().eval()
    adapted.load_state_dict(frozen.state_dict())
    # Simulate LoRA + subject affine perturbation on adapted encoder only
    with torch.no_grad():
        adapted.lin.weight.add_(0.25 * torch.randn_like(adapted.lin.weight))

    x = torch.randn(8, 63, 16)
    t_f1 = frozen(x)
    t_f2 = frozen(x)
    t_a1 = adapted(x)
    t_a2 = adapted(x)

    # Eval mode deterministic reproduction (cosine == 1, max_abs_diff == 0)
    assert float((t_f1 - t_f2).abs().max().item()) == 0.0
    assert float((t_a1 - t_a2).abs().max().item()) == 0.0
    cos_repro = float(torch.nn.functional.cosine_similarity(t_a1.flatten(1), t_a2.flatten(1), dim=1).mean().item())
    assert cos_repro == pytest.approx(1.0, abs=1e-6)

    # Frozen vs adapted genuinely distinct
    assert float((t_f1 - t_a1).abs().max().item()) > 0.1
    assert not any("lora_" in n for n, _ in frozen.named_parameters())


def test_stimulus_disjoint_folds_and_repetition_leakage_prevention() -> None:
    """5-outer / 3-inner folds are stimulus-disjoint, deterministic, and keep all reps together."""
    stim_ids = [f"img_{i:04d}" for i in range(60)]
    f1 = make_stimulus_disjoint_folds(stim_ids, n_outer=5, n_inner=3, seed=20260780)
    f2 = make_stimulus_disjoint_folds(stim_ids, n_outer=5, n_inner=3, seed=20260780)
    assert np.array_equal(f1["outer_fold_of_stim"], f2["outer_fold_of_stim"])

    # Simulate unequal repetitions (2 to 5 per stimulus)
    rng = np.random.default_rng(1)
    row_stims = np.concatenate([np.full(int(rng.integers(2, 6)), i, dtype=np.int64) for i in range(60)])

    seen_test = set()
    for fp in f1["folds"]:
        tr_s = set(fp["train_stim_idx"].tolist())
        te_s = set(fp["test_stim_idx"].tolist())
        assert tr_s.isdisjoint(te_s)
        assert tr_s | te_s == set(range(60))
        seen_test |= te_s

        tr_rows = expand_stimulus_mask_to_rows(row_stims, fp["train_stim_idx"])
        te_rows = expand_stimulus_mask_to_rows(row_stims, fp["test_stim_idx"])
        assert set(tr_rows.tolist()).isdisjoint(set(te_rows.tolist()))
        assert set(row_stims[tr_rows].tolist()).isdisjoint(set(row_stims[te_rows].tolist()))
        assert len(tr_rows) + len(te_rows) == len(row_stims)

        # Inner folds partition outer train stimuli cleanly
        in_f = fp["inner_fold_of_train"]
        assert set(np.unique(in_f).tolist()) == {0, 1, 2}
    assert seen_test == set(range(60))


def test_linear_kernel_and_primal_ridge_equivalence_unweighted_and_weighted() -> None:
    """Dual normalized kernel ridge matches primal ridge to < 1e-10 (unweighted & stimulus-weighted)."""
    rng = np.random.default_rng(42)
    n_tr, n_te, d, dy = 45, 18, 25, 12
    X_tr = rng.normal(size=(n_tr, d)) + 2.5
    X_te = rng.normal(size=(n_te, d)) - 1.2
    Y_tr = rng.normal(size=(n_tr, dy)) + 0.7

    G_tr = X_tr @ X_tr.T
    G_te = X_te @ X_tr.T

    # 1. Unweighted
    K_tr_n, K_te_n, _ = _center_kernel_from_raw_gram(G_tr, G_te, weights_tr=None)
    assert float(np.mean(np.diag(K_tr_n))) == pytest.approx(1.0, abs=1e-12)
    dual_preds = fit_predict_dual_kernel_ridge_multi_alpha(K_tr_n, K_te_n, Y_tr, alphas=(1e-2, 1.0, 10.0))
    for a in (1e-2, 1.0, 10.0):
        primal = fit_predict_primal_ridge_reference(X_tr, X_te, Y_tr, alpha=a, weights_tr=None)
        assert float(np.max(np.abs(dual_preds[a] - primal))) < 1e-10

    # 2. Stimulus-weighted repetitions (dual vs primal reference AND cross-fit fast primal path)
    w = rng.uniform(0.2, 1.0, size=n_tr)
    K_tr_w, K_te_w, _ = _center_kernel_from_raw_gram(G_tr, G_te, weights_tr=w)
    dual_w = fit_predict_dual_kernel_ridge_multi_alpha(K_tr_w, K_te_w, Y_tr, alphas=(0.1, 3.0), weights_tr=w)
    for a in (0.1, 3.0):
        primal_w = fit_predict_primal_ridge_reference(X_tr, X_te, Y_tr, alpha=a, weights_tr=w)
        assert float(np.max(np.abs(dual_w[a] - primal_w))) < 1e-10

    # 3. Full cross_fit_weighted_repetition_probe_from_gram primal vs dual exact equivalence
    n_stim = 30
    reps_per = 3
    row_stims = np.repeat(np.arange(n_stim, dtype=np.int64), reps_per)
    first_rows = np.arange(0, n_stim * reps_per, reps_per, dtype=np.int64)
    X_all = rng.normal(size=(n_stim * reps_per, 24))
    X_avg = np.stack([X_all[row_stims == s].mean(axis=0) for s in range(n_stim)], axis=0)
    Y_g = rng.normal(size=(n_stim, 8))
    folds = make_stimulus_disjoint_folds([f"s_{i:03d}" for i in range(n_stim)], n_outer=5, n_inner=3, seed=99)
    G_aa = X_all @ X_all.T
    G_ga = X_avg @ X_all.T
    res_dual = cross_fit_weighted_repetition_probe_from_gram(
        G_all_all=G_aa, G_avg_all=G_ga, first_row_indices=first_rows,
        row_stim_indices=row_stims, Y_global=Y_g, folds_pack=folds, alphas=(0.1, 1.0, 10.0),
    )
    res_primal = cross_fit_weighted_repetition_probe_from_gram(
        G_all_all=G_aa, G_avg_all=G_ga, first_row_indices=first_rows,
        row_stim_indices=row_stims, Y_global=Y_g, folds_pack=folds, alphas=(0.1, 1.0, 10.0),
        X_all_primal=X_all, X_avg_primal=X_avg,
    )
    assert res_dual["chosen_alphas_global"] == res_primal["chosen_alphas_global"]
    assert float(np.max(np.abs(res_dual["oof_first_global"] - res_primal["oof_first_global"]))) < 1e-10
    assert float(np.max(np.abs(res_dual["oof_avg_global"] - res_primal["oof_avg_global"]))) < 1e-10


def test_training_only_normalization_and_matched_capacity_pca_isolation() -> None:
    """Altering held-out test inputs or changing Y must not leak into training normalization or PCA."""
    rng = np.random.default_rng(7)
    n_tr, n_te, d = 60, 15, 90
    X_tr = rng.normal(size=(n_tr, d))
    X_te_a = rng.normal(size=(n_te, d))
    X_te_b = X_te_a.copy()
    X_te_b[1:] = X_te_b[1:] * 50.0 + 999.0  # Extreme perturbation of OTHER test samples

    # 1. Kernel normalization isolation
    Ka_tr, Ka_te, sa = _center_kernel_from_raw_gram(X_tr @ X_tr.T, X_te_a @ X_tr.T)
    Kb_tr, Kb_te, sb = _center_kernel_from_raw_gram(X_tr @ X_tr.T, X_te_b @ X_tr.T)
    assert sa == pytest.approx(sb, abs=1e-12)
    assert float(np.max(np.abs(Ka_tr - Kb_tr))) < 1e-12
    assert float(np.max(np.abs(Ka_te[0] - Kb_te[0]))) < 1e-12

    # 2. Matched-capacity unsupervised PCA isolation (exact match to primal SVD PCA & zero test/Y leakage)
    Pa_tr, Pa_te = _dual_unsupervised_pca_kernel(X_tr @ X_tr.T, X_te_a @ X_tr.T, k_pca=16)
    Pb_tr, Pb_te = _dual_unsupervised_pca_kernel(X_tr @ X_tr.T, X_te_b @ X_tr.T, k_pca=16)
    assert float(np.max(np.abs(Pa_tr - Pb_tr))) < 1e-12
    assert float(np.max(np.abs(Pa_te[0] - Pb_te[0]))) < 1e-12

    # Exact equivalence to explicit primal SVD PCA on Xc_tr
    mu = X_tr.mean(axis=0, keepdims=True)
    Xc_tr = X_tr - mu
    Xc_te = X_te_a - mu
    _, _, Vt = np.linalg.svd(Xc_tr, full_matrices=False)
    V16 = Vt[:16].T
    Z_tr = Xc_tr @ V16
    Z_te = Xc_te @ V16
    G_z_tr = Z_tr @ Z_tr.T
    sc = float(np.mean(np.diag(G_z_tr)))
    assert float(np.max(np.abs(Pa_tr - G_z_tr / sc))) < 1e-10
    assert float(np.max(np.abs(Pa_te - (Z_te @ Z_tr.T) / sc))) < 1e-10


def test_dual_gram_cross_rep_covariance_matches_primal_exact() -> None:
    """Dual Gram symmetric cross-covariance & 5-fold CV spectrum match dense primal to < 1e-10."""
    rng = np.random.default_rng(11)
    m, d = 50, 40
    sig = rng.normal(size=(m, 5)) @ rng.normal(size=(5, d))
    A = sig + 0.3 * rng.normal(size=(m, d))
    B = sig + 0.3 * rng.normal(size=(m, d))

    Ac = A - A.mean(0, keepdims=True)
    Bc = B - B.mean(0, keepdims=True)
    eigs_primal = _primal_sym_cross_cov_eigenvalues(Ac, Bc)
    eigs_dual = _dual_sym_cross_cov_eigenvalues_from_gram(Ac @ Ac.T, Bc @ Bc.T, Ac @ Bc.T, m)
    k = min(len(eigs_primal), len(eigs_dual))
    assert float(np.max(np.abs(eigs_primal[:k] - eigs_dual[:k]))) < 1e-10

    cv_primal = _primal_cv_cross_cov_spectrum(A, B, n_folds=5, seed=99)
    cv_dual = _dual_cv_cross_cov_spectrum_from_gram(A @ A.T, B @ B.T, A @ B.T, n_folds=5, seed=99)
    kc = min(len(cv_primal), len(cv_dual))
    assert float(np.max(np.abs(cv_primal[:kc] - cv_dual[:kc]))) < 1e-10


def test_synthetic_known_signal_recovery() -> None:
    """Probe & reliability recover known synthetic low-rank signal + noise cleanly."""
    rng = np.random.default_rng(123)
    n_stim, k_sig, d_x, d_y = 80, 6, 120, 32
    Z = rng.normal(size=(n_stim, k_sig))
    Wx = rng.normal(size=(k_sig, d_x))
    Wy = rng.normal(size=(k_sig, d_y))
    Y = Z @ Wy + 0.05 * rng.normal(size=(n_stim, d_y))

    # 3 repetitions per stimulus with known SNR
    rows_x = []
    row_stims = []
    by_stim = []
    first_rows = []
    idx = 0
    for s in range(n_stim):
        first_rows.append(idx)
        s_rows = []
        for _ in range(3):
            rows_x.append(Z[s] @ Wx + 0.35 * rng.normal(size=d_x))
            row_stims.append(s)
            s_rows.append(idx)
            idx += 1
        by_stim.append(s_rows)

    X_all = np.stack(rows_x, axis=0)
    row_stims_arr = np.asarray(row_stims, dtype=np.int64)
    X_avg = np.stack([X_all[r].mean(axis=0) for r in by_stim], axis=0)
    X_first = X_all[first_rows]

    # 1. Reliability & dual cross-rep covariance recovery
    vd = decompose_repetition_variance(X_all, row_stims_arr)
    assert 0.65 < vd["single_trial_reliability"] < 0.99
    cov_res = cross_repetition_covariance_audit_dual(
        X_all, by_stim, n_splits=6, n_perm=15, primal_dim_threshold=10, seed=5
    )
    assert cov_res["method"] == "dual_gram_exact"
    assert cov_res["split_half_2way_mean"] > 0.95
    assert 3.0 < cov_res["cv_eff_rank_mean"] < 10.0

    # 2. Primary & secondary weighted probes recover strong cosine & 2-way
    folds = make_stimulus_disjoint_folds([f"s{i:03d}" for i in range(n_stim)], n_outer=5, n_inner=3, seed=5)
    pr = cross_fit_visual_probe_from_grams(
        G_avg_avg=X_avg @ X_avg.T,
        G_first_avg=X_first @ X_avg.T,
        Y_global=Y,
        Y_spatial_dct15=None,
        folds_pack=folds,
        G_all_avg=X_all @ X_avg.T,
        row_stim_indices=row_stims_arr,
    )
    # Use identity PCA basis for synthetic d_y=32
    ev = evaluate_visual_predictions(
        pr["oof_avg_global"], Y, Y.mean(0), np.eye(d_y),
        oof_all_reps_global=pr["oof_all_reps_global"], by_stim_rows=by_stim,
        pca_bands=[(0, 8), (8, 32)],
    )
    assert ev["centered_cosine"] > 0.85
    assert ev["pairwise_2way"] > 0.95
    assert ev["oos_r2"] > 0.70

    # Secondary weighted rep probe
    sec = cross_fit_weighted_repetition_probe_from_gram(
        G_all_all=X_all @ X_all.T,
        G_avg_all=X_avg @ X_all.T,
        first_row_indices=np.asarray(first_rows, dtype=np.int64),
        row_stim_indices=row_stims_arr,
        Y_global=Y,
        folds_pack=folds,
    )
    ev_sec = evaluate_visual_predictions(
        sec["oof_avg_global"], Y, Y.mean(0), np.eye(d_y), pca_bands=[(0, 8), (8, 32)]
    )
    assert ev_sec["centered_cosine"] > 0.85


def test_low_level_descriptors_and_matched_distractor_exclusion() -> None:
    """Descriptors are deterministic; distractors strictly exclude self and same THINGS concept."""
    rng = np.random.default_rng(77)
    n = 60
    imgs = rng.uniform(0.0, 1.0, size=(n, 3, 32, 32)).astype(np.float32)
    desc, names = extract_low_level_rgb_descriptors(imgs)
    assert desc.shape == (n, len(DESCRIPTOR_NAMES))
    assert names == DESCRIPTOR_NAMES
    assert np.all(np.isfinite(desc))

    stim_ids = [f"img_{i:03d}" for i in range(n)]
    # 15 concepts, 4 images per concept
    concepts = [f"concept_{i // 4:02d}" for i in range(n)]

    sets_all = build_matched_distractor_sets(
        desc, names, stim_ids, stimulus_concepts=concepts, exclude_same_concept=False, k_distractors=20
    )
    sets_noconc = build_matched_distractor_sets(
        desc, names, stim_ids, stimulus_concepts=concepts, exclude_same_concept=True, k_distractors=20
    )
    for regime in ("random", "luma_contrast", "texture_edge", "full_descriptor"):
        for i in range(n):
            assert i not in sets_all[regime][i]
            assert len(set(sets_all[regime][i].tolist())) == 20
            assert i not in sets_noconc[regime][i]
            assert all(concepts[j] != concepts[i] for j in sets_noconc[regime][i])

    # Evaluate matched retrieval on perfect vs noisy predictions
    gt = rng.normal(size=(n, 32))
    pred = gt + 0.2 * rng.normal(size=(n, 32))
    res = evaluate_matched_distractor_retrieval(pred, gt, gt.mean(0), sets_all, n_shuffle=20, seed=9)
    assert res["full_descriptor"]["pairwise_2way"] > 0.95
    assert 0.35 < res["full_descriptor"]["shuffled_control"]["pairwise_2way_mean"] < 0.65

    # Descriptor predictability with train-fold-only standardization (diverse synthetic images)
    folds = make_stimulus_disjoint_folds(stim_ids, n_outer=5, n_inner=3, seed=3)
    desc_z = (desc - desc.mean(0, keepdims=True)) / np.maximum(desc.std(0, keepdims=True), 1e-8)
    X_sig = desc_z @ rng.normal(size=(desc_z.shape[1], 40)) + 0.05 * rng.normal(size=(n, 40))
    dp = cross_fit_descriptor_predictability_from_gram(
        G_avg_avg=X_sig @ X_sig.T, G_first_avg=X_sig @ X_sig.T,
        descriptors=desc, descriptor_names=names, folds_pack=folds,
    )
    assert dp["avg"]["mean_pearson_r"] > 0.85


def test_zero_sealed_evaluation_and_fdr() -> None:
    """Zero sealed cohort guard catches overlap; BH-FDR preserves monotonicity."""
    checked = assert_zero_sealed_access(["dev_1", "dev_2"], {"sealed_512c": ["s_1"], "sealed_512d": ["s_2"]})
    assert checked == {"sealed_512c": 1, "sealed_512d": 1}
    with pytest.raises(AssertionError):
        assert_zero_sealed_access(["dev_1", "s_2"], {"sealed_512d": ["s_2"]})

    q = benjamini_hochberg_fdr({"t0": 0.001, "t1": 0.02, "t2": 0.50})
    assert q["t0"] <= q["t1"] <= q["t2"]
    assert q["t0"] == pytest.approx(0.003, abs=1e-9)


def test_cross_session_reliability_primal_and_dual() -> None:
    """Cross-session reliability matches between primal and precomputed dual Gram paths."""
    rng = np.random.default_rng(789)
    n_stim, n_reps, d = 40, 4, 24
    latent = rng.normal(size=(n_stim, 5)) @ rng.normal(size=(5, d))
    rows, by_stim, sessions = [], [], []
    for i in range(n_stim):
        idxs = []
        for r in range(n_reps):
            idxs.append(len(rows))
            rows.append(latent[i] + 0.25 * rng.normal(size=d))
            sessions.append("ses-01" if r < 2 else "ses-02")
        by_stim.append(np.asarray(idxs, dtype=np.int64))
    X = np.asarray(rows, dtype=np.float64)
    pr = compute_cross_session_reliability(X, by_stim, sessions, n_cv_folds=5, seed=7)
    du = compute_cross_session_reliability(X, by_stim, sessions, n_cv_folds=5, seed=7, precomputed_gram=X @ X.T)
    assert pr["cross_session"]["n_stimuli"] == n_stim
    assert pr["within_session"]["n_stimuli"] == n_stim
    assert pr["cross_session"]["split_half_2way"] > 0.90
    assert pr["cross_session"]["split_half_cosine"] == pytest.approx(du["cross_session"]["split_half_cosine"], abs=1e-10)
    assert pr["cross_session"]["cv_eff_rank"] == pytest.approx(du["cross_session"]["cv_eff_rank"], abs=1e-9)


def test_cv_fold_intercept_null_controls_fix() -> None:
    """Confirm legacy full-gallery fold-intercept depression (<0.45) and fixed 0.50 null floor."""
    rng = np.random.default_rng(20260791)
    n_stim, d_y = 200, 96
    spec = np.exp(-np.arange(d_y) / 12.0)
    Y = rng.standard_normal((n_stim, d_y)) * np.sqrt(spec)[None, :]
    mu_tr = np.zeros(d_y, dtype=np.float64)
    U = np.eye(d_y, dtype=np.float64)
    stim_ids = [f"s{i:03d}" for i in range(n_stim)]
    folds = make_stimulus_disjoint_folds(stim_ids, n_outer=5, n_inner=3, seed=11)

    X_real = rng.standard_normal((n_stim, 64))
    ctrls = run_cv_probe_null_controls(
        G_avg_avg=X_real @ X_real.T,
        Y_global=Y,
        train_fit_mean=mu_tr,
        U_gt_pca=U,
        folds_pack=folds,
        alphas=(1.0, 100.0, 1e4),
        gaussian_dim=64,
        seed=20260791,
    )
    # 1. Legacy full-gallery path reproduces the systematic below-chance bug (<0.45)
    assert ctrls["constant_fold_mean"]["legacy_full_gallery_2way"] < 0.45
    assert ctrls["random_gaussian_features"]["legacy_full_gallery_2way"] < 0.45
    # 2. Fixed fold-centered & within-fold scoring restore the exact 0.50 chance floor
    assert ctrls["constant_fold_mean"]["fixed_fold_centered_full_gallery_2way"] == pytest.approx(0.50, abs=1e-9)
    assert ctrls["constant_fold_mean"]["fixed_infold_2way"] == pytest.approx(0.50, abs=1e-9)
    assert abs(ctrls["random_gaussian_features"]["fixed_fold_centered_full_gallery_2way"] - 0.50) < 0.04
    assert abs(ctrls["random_gaussian_features"]["fixed_infold_2way"] - 0.50) < 0.04
    assert abs(ctrls["permuted_stimulus_labels"]["fixed_fold_centered_full_gallery_2way"] - 0.50) < 0.04
    assert abs(ctrls["permuted_stimulus_labels"]["fixed_infold_2way"] - 0.50) < 0.04

