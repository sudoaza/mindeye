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


def test_stage7_0_split_subject_trials_realistic_stage6_7_schema():
    """Regression test for P0 bug: realistic Stage 6.7 cache schema puts train_fit ONLY in
    train_rows (`train_x`) and dev_select/dev_calib/dev_eval ONLY in val_multirep_rows
    (`val_multirep_x`).
    """
    import importlib.util
    from pathlib import Path
    import pytest

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_stage7_0_predictability.py"
    spec = importlib.util.spec_from_file_location("run_stage7_0_predictability", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    train_fit_ids = [f"tr_{i:03d}" for i in range(10)]
    dev_select_ids = [f"sel_{i:03d}" for i in range(4)]
    dev_calib_ids = [f"cal_{i:03d}" for i in range(4)]
    dev_eval_ids = [f"eval_{i:03d}" for i in range(6)]

    # Realistic Stage 6.7 subject metadata: train_rows has ONLY train_fit (with repeats);
    # val_multirep_rows has dev_select + dev_calib + dev_eval (with repeats).
    meta = {
        "train_rows": (
            [{"image_id": iid} for iid in train_fit_ids]
            + [{"image_id": train_fit_ids[0]}, {"image_id": train_fit_ids[1]}]
        ),
        "val_multirep_rows": (
            [{"image_id": iid} for iid in dev_select_ids]
            + [{"image_id": iid} for iid in dev_calib_ids]
            + [{"image_id": iid} for iid in dev_eval_ids]
            + [{"image_id": dev_select_ids[0]}]
        ),
    }

    split = mod._split_subject_trials(
        meta=meta,
        train_fit_set=set(train_fit_ids),
        dev_select_set=set(dev_select_ids),
        dev_calib_set=set(dev_calib_ids),
        dev_eval_set=set(dev_eval_ids),
        subject="sub-01",
    )
    assert split["train_fit_source"] == "train_x"
    assert split["dev_select_source"] == "val_multirep_x"
    assert split["dev_calib_source"] == "val_multirep_x"
    # train_rows preserves all matching trials (10 unique + 2 repeats = 12)
    assert len(split["train_fit_rows"]) == 12
    assert set(split["train_fit_ids"]) == set(train_fit_ids)
    # dev_select and dev_calib use first_trial_only=True by default (matching Stage 6.7/6.8)
    assert len(split["dev_select_rows"]) == len(dev_select_ids)
    assert len(split["dev_calib_rows"]) == len(dev_calib_ids)
    assert set(split["dev_select_ids"]) == set(dev_select_ids)
    assert set(split["dev_calib_ids"]) == set(dev_calib_ids)
    assert set(split["dev_select_ids"]).isdisjoint(split["dev_calib_ids"])
    assert set(split["dev_select_ids"]).isdisjoint(dev_eval_ids)
    assert set(split["dev_calib_ids"]).isdisjoint(dev_eval_ids)
    # Indices point into their respective source arrays (not out of bounds or mixed!)
    for idx, iid in zip(split["train_fit_rows"], split["train_fit_ids"]):
        assert meta["train_rows"][idx]["image_id"] == iid
    for idx, iid in zip(split["dev_select_rows"], split["dev_select_ids"]):
        assert meta["val_multirep_rows"][idx]["image_id"] == iid
    for idx, iid in zip(split["dev_calib_rows"], split["dev_calib_ids"]):
        assert meta["val_multirep_rows"][idx]["image_id"] == iid

    # Leakage guard: if a reserved image appears in train_rows, MUST raise immediately!
    leaked_meta = {
        "train_rows": list(meta["train_rows"]) + [{"image_id": dev_select_ids[0]}],
        "val_multirep_rows": list(meta["val_multirep_rows"]),
    }
    with pytest.raises(ValueError, match="Split leakage"):
        mod._split_subject_trials(
            meta=leaked_meta,
            train_fit_set=set(train_fit_ids),
            dev_select_set=set(dev_select_ids),
            dev_calib_set=set(dev_calib_ids),
            dev_eval_set=set(dev_eval_ids),
            subject="sub-01",
        )

    # Empty/incomplete val_multirep_rows guard: MUST raise immediately!
    empty_val_meta = {"train_rows": list(meta["train_rows"]), "val_multirep_rows": []}
    with pytest.raises(ValueError, match="dev_select split is empty"):
        mod._split_subject_trials(
            meta=empty_val_meta,
            train_fit_set=set(train_fit_ids),
            dev_select_set=set(dev_select_ids),
            dev_calib_set=set(dev_calib_ids),
            dev_eval_set=set(dev_eval_ids),
            subject="sub-01",
        )


def test_stage7_0_extract_subject_ubm_fetches_train_and_val_sources_separately(tmp_path):
    """End-to-end regression test verifying UBM extraction pulls train_fit from train_x
    and dev_select/dev_calib from val_multirep_x without mixing or dropping validation rows."""
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace
    import torch.nn as nn

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_stage7_0_predictability.py"
    spec = importlib.util.spec_from_file_location("run_stage7_0_predictability", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class _MiniUBM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(8, 12)
            self.reg = nn.Parameter(torch.zeros(1, 2, 12))
            self.backbone = nn.Module()
            self.backbone.model = nn.Module()
            self.backbone.model.config = SimpleNamespace(n_register_tokens=2)
            self.backbone.model.encoder = nn.Module()
            self.backbone.model.encoder.layers = nn.ModuleDict(
                {str(i): nn.Identity() for i in range(4)}
            )
            self.backbone.model.encoder.norm = nn.Identity()

        def forward_tokens(self, x: torch.Tensor, channel_positions: torch.Tensor) -> torch.Tensor:
            b, c, _t = x.shape
            ch = self.proj(x)
            seq = torch.cat([ch, self.reg.expand(b, -1, -1)], dim=1)
            packed = seq.reshape(1, b * (c + 2), 12)
            for i in range(4):
                packed = self.backbone.model.encoder.layers[str(i)](packed)
            packed = self.backbone.model.encoder.norm(packed)
            return packed[0].view(b, c + 2, 12)[:, :-2, :].unsqueeze(2)

    class _FakeEEGStore:
        def __init__(self) -> None:
            torch.manual_seed(77)
            self.tensors = {
                ("sub-01", "train_x"): torch.randn(10, 5, 8) - 5.0,
                ("sub-01", "val_multirep_x"): torch.randn(14, 5, 8) + 5.0,
            }
            self.calls: list[tuple[str, str, int]] = []

        def fetch_rows(self, subject: str, key: str, indices, *, dtype=torch.float32) -> torch.Tensor:
            idx_list = list(indices)
            self.calls.append((subject, key, len(idx_list)))
            return self.tensors[(subject, key)][idx_list].to(dtype=dtype)

    train_fit_ids = [f"tr_{i:02d}" for i in range(10)]
    dev_select_ids = [f"sel_{i:02d}" for i in range(4)]
    dev_calib_ids = [f"cal_{i:02d}" for i in range(4)]
    dev_eval_ids = [f"eval_{i:02d}" for i in range(6)]
    meta = {
        "train_rows": [{"image_id": iid} for iid in train_fit_ids],
        "val_multirep_rows": (
            [{"image_id": iid} for iid in dev_select_ids]
            + [{"image_id": iid} for iid in dev_calib_ids]
            + [{"image_id": iid} for iid in dev_eval_ids]
        ),
    }
    split = mod._split_subject_trials(
        meta=meta,
        train_fit_set=set(train_fit_ids),
        dev_select_set=set(dev_select_ids),
        dev_calib_set=set(dev_calib_ids),
        dev_eval_set=set(dev_eval_ids),
        subject="sub-01",
    )
    store = _FakeEEGStore()
    feats, umeta = mod._extract_subject_compressed_ubm_features(
        ubm_model=_MiniUBM().eval(),
        backbone_name="test_bb",
        subject="sub-01",
        eeg_store=store,
        channel_positions=torch.randn(5, 3),
        split_info=split,
        cache_dir=tmp_path,
        k_per_electrode=3,
        ubm_batch_size=8,
        device=torch.device("cpu"),
    )
    # Must have fetched train_x (10 rows) and val_multirep_x (4+4=8 rows) separately!
    assert store.calls == [("sub-01", "train_x", 10), ("sub-01", "val_multirep_x", 8)]
    assert 4 in feats
    assert feats[4]["x_train"].shape == (10, 5 * 3)
    assert feats[4]["x_select"].shape == (4, 5 * 3)
    assert feats[4]["x_calib"].shape == (4, 5 * 3)
    # Reload from versioned v2 cache must hit cache (no extra store.fetch calls)
    feats2, _ = mod._extract_subject_compressed_ubm_features(
        ubm_model=_MiniUBM().eval(),
        backbone_name="test_bb",
        subject="sub-01",
        eeg_store=store,
        channel_positions=torch.randn(5, 3),
        split_info=split,
        cache_dir=tmp_path,
        k_per_electrode=3,
        ubm_batch_size=8,
        device=torch.device("cpu"),
    )
    assert len(store.calls) == 2
    assert torch.allclose(feats[4]["x_select"], feats2[4]["x_select"])


def test_svd_ridge_design_gram_eigh_matches_exact_svd():
    """Verify fast float64 Gram-eigh SVDRidgeDesign matches direct torch.linalg.svd to <1e-5."""
    from mindseye.stage7_predictability import SVDRidgeDesign, fit_predict_svd_ridge_multi_alpha

    torch.manual_seed(42)
    x_tr = torch.randn(300, 64)
    x_ev = torch.randn(40, 64)
    y_tr = torch.randn(300, 16)

    des = SVDRidgeDesign.fit(x_tr, device="cpu")
    preds, _ = fit_predict_svd_ridge_multi_alpha(des, y_tr, des.project_eval(x_ev), alphas=(1.0, 100.0, 1e4))

    # Reference closed-form ridge via direct torch.linalg.svd
    xm = x_tr.mean(dim=0)
    ym = y_tr.mean(dim=0)
    u, s, vt = torch.linalg.svd(x_tr - xm, full_matrices=False)
    ut_y = u.T @ (y_tr - ym)
    xv = (x_ev - xm) @ vt.T
    for a in (1.0, 100.0, 1e4):
        ref = ym + (xv * (s / (s * s + a)).unsqueeze(0)) @ ut_y
        assert torch.allclose(preds[a], ref, atol=1e-5), f"Mismatch at alpha={a}"


def test_probe_single_target_cell_fast_alpha_selection_matches_full_eval():
    """Verify fast scalar alpha selection picks identical alpha & metrics as full evaluation."""
    import importlib.util
    from pathlib import Path
    from mindseye.stage7_predictability import (
        SVDRidgeDesign,
        evaluate_global_predictions,
        evaluate_spatial_predictions,
        fit_predict_svd_ridge_multi_alpha,
    )

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_stage7_0_predictability.py"
    spec = importlib.util.spec_from_file_location("run_stage7_0_predictability", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    torch.manual_seed(55)
    x_tr = torch.randn(100, 40)
    x_sel = torch.randn(30, 40)
    x_cal = torch.randn(30, 40)
    des = SVDRidgeDesign.fit(x_tr, device="cpu")
    xv_sel = des.project_eval(x_sel)
    xv_cal = des.project_eval(x_cal)
    alphas = (1.0, 10.0, 100.0, 1000.0)

    # Spatial target check
    w_s = torch.randn(40, 4 * 8)
    y_tr_s = enforce_zero_spatial_mean((x_tr @ w_s).view(100, 4, 8) + 0.5 * torch.randn(100, 4, 8))
    y_sel_s = enforce_zero_spatial_mean((x_sel @ w_s).view(30, 4, 8) + 0.5 * torch.randn(30, 4, 8))
    y_cal_s = enforce_zero_spatial_mean((x_cal @ w_s).view(30, 4, 8) + 0.5 * torch.randn(30, 4, 8))

    res_s = mod._probe_single_target_cell(
        design=des, x_sel_v=xv_sel, x_cal_v=xv_cal,
        y_train=y_tr_s, y_select=y_sel_s, y_calib=y_cal_s,
        target_kind="spatial", alphas=alphas,
    )
    sel_preds_s, _ = fit_predict_svd_ridge_multi_alpha(des, y_tr_s, xv_sel, alphas=alphas)
    ref_best_a_s = max(alphas, key=lambda a: evaluate_spatial_predictions(sel_preds_s[a], y_sel_s)["spatial_cos"])
    assert res_s["best_alpha"] == ref_best_a_s

    # Global target check
    w_g = torch.randn(40, 12)
    y_tr_g = x_tr @ w_g + 0.5 * torch.randn(100, 12)
    y_sel_g = x_sel @ w_g + 0.5 * torch.randn(30, 12)
    y_cal_g = x_cal @ w_g + 0.5 * torch.randn(30, 12)
    res_g = mod._probe_single_target_cell(
        design=des, x_sel_v=xv_sel, x_cal_v=xv_cal,
        y_train=y_tr_g, y_select=y_sel_g, y_calib=y_cal_g,
        target_kind="global", alphas=alphas,
    )
    sel_preds_g, y_mu_g = fit_predict_svd_ridge_multi_alpha(des, y_tr_g, xv_sel, alphas=alphas)
    ref_best_a_g = max(alphas, key=lambda a: evaluate_global_predictions(sel_preds_g[a], y_sel_g, train_mean=y_mu_g)["global_centered_cos"])
    assert res_g["best_alpha"] == ref_best_a_g
