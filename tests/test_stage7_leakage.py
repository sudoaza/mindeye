"""Tests for Stage 7.0 leakage protection, train-only fitting, and cross-fitting."""

from __future__ import annotations

from typing import Any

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


def test_stream_highres_per_layer_checkpoint_and_resume(tmp_path, monkeypatch):
    """Verify _stream_highres_spatial_probes checkpoints atomically per layer and resumes cleanly."""
    import importlib.util
    import json
    from pathlib import Path
    from mindseye.stage7_predictability import SVDRidgeDesign

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_stage7_0_predictability.py"
    spec = importlib.util.spec_from_file_location("run_stage7_0_predictability", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    torch.manual_seed(7)
    hidden_dim = 8
    num_patches = 256  # 16x16
    train_ids = [f"img_{i:03d}" for i in range(24)]
    sel_ids = [f"sel_{i:03d}" for i in range(8)]
    cal_ids = [f"cal_{i:03d}" for i in range(8)]
    eval_ids = sel_ids + cal_ids
    image_map = {iid: f"/fake/{iid}.jpg" for iid in train_ids + eval_ids}

    # Deterministic synthetic DINO hidden states per image path + layer
    layer_calls: list[int] = []
    pos_mu = {4: torch.randn(num_patches, hidden_dim), 8: torch.randn(num_patches, hidden_dim)}
    eval_s8 = {
        4: enforce_zero_spatial_mean(torch.randn(len(eval_ids), 64, hidden_dim)),
        8: enforce_zero_spatial_mean(torch.randn(len(eval_ids), 64, hidden_dim)),
    }
    eval_s16 = {
        4: enforce_zero_spatial_mean(torch.randn(len(eval_ids), num_patches, hidden_dim)),
        8: enforce_zero_spatial_mean(torch.randn(len(eval_ids), num_patches, hidden_dim)),
    }

    class _FakeDinoStore:
        def __init__(self):
            self.eval_id_to_pos = {iid: i for i, iid in enumerate(eval_ids)}

        def load_layer(self, lid, keys, dtype=torch.float32):
            out = {}
            for k in keys:
                if k == "train_position_mean":
                    out[k] = pos_mu[int(lid)].to(dtype)
                elif k == "eval_spatial_8x8":
                    out[k] = eval_s8[int(lid)].to(dtype)
                elif k == "eval_spatial_16x16":
                    out[k] = eval_s16[int(lid)].to(dtype)
            return out

    monkeypatch.setattr(
        mod,
        "inspect_dino_encoder_geometry",
        lambda _m: {"num_patches": num_patches, "hidden_dim": hidden_dim, "grid_size": 16, "num_special_tokens": 5},
    )
    monkeypatch.setattr(
        mod,
        "_load_rgb_batch",
        lambda paths: torch.zeros((len(paths), 3, 16, 16), dtype=torch.float32),
    )

    def _fake_extract(_m, rgb, layers):
        out = {}
        for lid in layers:
            layer_calls.append(int(lid))
            g = torch.Generator().manual_seed(1000 + int(lid))
            out[int(lid)] = torch.randn((int(rgb.shape[0]), 5 + num_patches, hidden_dim), generator=g)
        return out

    monkeypatch.setattr(mod, "extract_dino_intermediate_hidden_states", _fake_extract)
    monkeypatch.setattr(mod, "RIDGE_ALPHAS", (1.0, 100.0))

    designs = {}
    for s_idx, subj in enumerate(("sub-01", "sub-05")):
        g = torch.Generator().manual_seed(200 + s_idx)
        x_tr = torch.randn((len(train_ids), 12), generator=g)
        x_sel = torch.randn((len(sel_ids), 12), generator=g)
        x_cal = torch.randn((len(cal_ids), 12), generator=g)
        des = SVDRidgeDesign.fit(x_tr, device="cpu")
        designs[subj] = {
            "design": des,
            "x_sel_v": des.project_eval(x_sel),
            "x_cal_v": des.project_eval(x_cal),
            "train_ids": list(train_ids),
            "select_ids": list(sel_ids),
            "calib_ids": list(cal_ids),
        }

    ckpt = tmp_path / "highres_ckpt.json"
    res1 = mod._stream_highres_spatial_probes(
        rae_model=torch.nn.Identity(),
        dino_store=_FakeDinoStore(),
        image_path_by_id=image_map,
        train_fit_unique_ids=train_ids,
        designs_by_subject=designs,
        layers=(4, 8),
        batch_size=12,
        device=torch.device("cpu"),
        ckpt_path=ckpt,
        config_digest="digest_v1",
    )
    assert ckpt.exists()
    saved = json.loads(ckpt.read_text(encoding="utf-8"))
    assert saved["schema"] == "v2_val_multirep"
    assert saved["config_digest"] == "digest_v1"
    assert set(saved["results"].keys()) == {"4", "8"}
    assert set(layer_calls) == {4, 8}

    # Partial resume with matching digest: delete layer "8", ensure ONLY layer 8 is re-run!
    del saved["results"]["8"]
    ckpt.write_text(json.dumps(saved), encoding="utf-8")
    layer_calls.clear()
    res2 = mod._stream_highres_spatial_probes(
        rae_model=torch.nn.Identity(),
        dino_store=_FakeDinoStore(),
        image_path_by_id=image_map,
        train_fit_unique_ids=train_ids,
        designs_by_subject=designs,
        layers=(4, 8),
        batch_size=12,
        device=torch.device("cpu"),
        ckpt_path=ckpt,
        config_digest="digest_v1",
    )
    assert layer_calls and set(layer_calls) == {8}
    assert res2[4]["sub-01"]["spatial_16x16"]["dev_calib"]["spatial_cos"] == res1[4]["sub-01"]["spatial_16x16"]["dev_calib"]["spatial_cos"]
    assert abs(res2[8]["sub-05"]["spatial_8x8"]["dev_calib"]["spatial_cos"] - res1[8]["sub-05"]["spatial_8x8"]["dev_calib"]["spatial_cos"]) < 1e-6

    # Mismatched config_digest MUST NOT silently reuse stale results (recomputes BOTH layers)!
    layer_calls.clear()
    mod._stream_highres_spatial_probes(
        rae_model=torch.nn.Identity(),
        dino_store=_FakeDinoStore(),
        image_path_by_id=image_map,
        train_fit_unique_ids=train_ids,
        designs_by_subject=designs,
        layers=(4, 8),
        batch_size=12,
        device=torch.device("cpu"),
        ckpt_path=ckpt,
        config_digest="digest_v2_different_backbone",
    )
    assert set(layer_calls) == {4, 8}


def test_stage7_0_full_orchestration_and_checkpoints_smoke(tmp_path, monkeypatch):
    """End-to-end smoke test of run_stage7_0_predictability.main() covering every section,
    intermediate checkpoint serialization (guarding against UnboundLocalError), plots, and report."""
    import importlib.util
    import json
    from pathlib import Path
    from types import SimpleNamespace
    from safetensors.torch import save_file as st_save
    from mindseye.stage7_targets import DINO_GRID_SIZE, DINO_NUM_PATCHES

    n_special = 5  # 1 CLS + 4 registers

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_stage7_0_predictability.py"
    spec = importlib.util.spec_from_file_location("run_stage7_0_predictability", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    torch.manual_seed(123)
    hidden_dim = 16
    n_channels = 4
    n_time = 20
    n_train_pool = 50
    n_holdout = 10
    train_pool_ids = [f"tr_{i:04d}" for i in range(n_train_pool)]
    eval_pool_ids = [f"ev_{i:04d}" for i in range(n_holdout)]
    all_ids = train_pool_ids + eval_pool_ids

    # Build tiny valid neuro cache files + audit receipt for 2 train subjects + 1 transfer subject
    neuro_dir = tmp_path / "neuro"
    neuro_dir.mkdir()
    stim_dir = tmp_path / "things" / "stimuli"
    stim_dir.mkdir(parents=True)
    for iid in all_ids:
        (stim_dir / f"{iid}.jpg").write_bytes(b"fake")

    train_subjects = ("sub-01", "sub-05")
    transfer_subjects = ("sub-10",)
    all_subjects = train_subjects + transfer_subjects
    ch_names = [f"CH{i}" for i in range(n_channels)]
    pos = torch.randn(n_channels, 3)

    # Separate sub01_s66 reference JSON (matching production s66 vs s67 schema):
    #   s66 defines train_pool (50 ids) vs dev_eval (10 ids), while s67 subject caches
    #   hold train_rows=train_fit and val_multirep_rows=dev_select+dev_calib.
    s66_st = tmp_path / "sub-01_s66_ref.safetensors"
    st_save({"train_x": torch.zeros((1, n_channels, n_time))}, str(s66_st))
    s66_json = tmp_path / "sub-01_s66_ref.json"
    s66_json.write_text(
        json.dumps(
            {
                "tensor_sha256": mod.sha256_file(s66_st),
                "train_rows": [
                    {"image_id": iid, "stimulus_path": str(stim_dir / f"{iid}.jpg")} for iid in train_pool_ids
                ],
                "val_holdout_rows": [
                    {"image_id": iid, "stimulus_path": str(stim_dir / f"{iid}.jpg")} for iid in eval_pool_ids
                ],
                "val_multirep_rows": [],
            }
        ),
        encoding="utf-8",
    )
    ref_splits = mod.partition_development_images_disjoint(
        train_pool_ids, select_fraction=0.10, calib_fraction=0.10, seed=20260501, forbidden_eval_ids=eval_pool_ids
    )
    s67_train_ids = sorted(ref_splits["train_fit_image_ids"])
    s67_val_ids = sorted(list(ref_splits["dev_select_image_ids"]) + list(ref_splits["dev_calib_image_ids"]))

    for s_idx, subj in enumerate(all_subjects):
        g = torch.Generator().manual_seed(500 + s_idx)
        train_x = torch.randn((len(s67_train_ids), n_channels, n_time), generator=g)
        val_mr_x = torch.randn((len(s67_val_ids), n_channels, n_time), generator=g)
        val_ho_x = torch.randn((n_holdout, n_channels, n_time), generator=g)
        st_path = neuro_dir / f"{subj}_s67.safetensors"
        st_save(
            {
                "train_x": train_x,
                "val_multirep_x": val_mr_x,
                "val_holdout_x": val_ho_x,
                "channel_positions_mni_m": pos,
            },
            str(st_path),
        )
        meta = {
            "tensor_sha256": mod.sha256_file(st_path),
            "channels": ch_names,
            "train_rows": [
                {"image_id": iid, "stimulus_path": str(stim_dir / f"{iid}.jpg")} for iid in s67_train_ids
            ],
            "val_multirep_rows": [
                {"image_id": iid, "stimulus_path": str(stim_dir / f"{iid}.jpg")} for iid in s67_val_ids
            ],
            "val_holdout_rows": [
                {"image_id": iid, "stimulus_path": str(stim_dir / f"{iid}.jpg")} for iid in eval_pool_ids
            ],
        }
        (neuro_dir / f"{subj}_s67.json").write_text(json.dumps(meta), encoding="utf-8")

    # Cohort-12 JSON (use 4 train_pool ids so everything is present)
    cohort_json = tmp_path / "cohort.json"
    cohort_json.write_text(json.dumps({"cohort_image_ids": train_pool_ids[:4]}), encoding="utf-8")

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    # Pre-seed audit receipt so verify_official_test_exclusion doesn't need real manifest CSV
    (out_dir / "audit_receipt.json").write_text(
        json.dumps({"global_reserved_count": 0, "status": "ok"}), encoding="utf-8"
    )

    # Tiny fake RAE / DINOv2 module
    class _FakeRAEInner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

        def encode(self, rgb):
            b = int(rgb.shape[0])
            z = torch.randn((b, hidden_dim, DINO_GRID_SIZE, DINO_GRID_SIZE), device=rgb.device)
            return SimpleNamespace(latent=z)

    class _FakeRAEWrapper:
        def __init__(self):
            self.model = _FakeRAEInner()

        def load(self):
            return self

    class _FakeCont:
        def __init__(self, _inner):
            pass

        def __call__(self, h, start_layer):
            b = int(h.shape[0])
            p = h[:, n_special :, :]  # [B, 256, D]
            return p.transpose(1, 2).reshape(b, hidden_dim, DINO_GRID_SIZE, DINO_GRID_SIZE)

    class _FakeDinoStore:
        def __init__(self, ordered_ids, eval_ids):
            self.image_id_to_idx = {iid: i for i, iid in enumerate(ordered_ids)}
            self.eval_id_to_pos = {iid: i for i, iid in enumerate(eval_ids)}
            n_all = len(ordered_ids)
            n_ev = len(eval_ids)
            self._layers = {}
            for lid in (4, 24):
                g = torch.Generator().manual_seed(700 + lid)
                self._layers[lid] = {
                    "global_target": torch.randn((n_all, hidden_dim), generator=g),
                    "spatial_2x2": enforce_zero_spatial_mean(torch.randn((n_all, 4, hidden_dim), generator=g)),
                    "spatial_4x4": enforce_zero_spatial_mean(torch.randn((n_all, 16, hidden_dim), generator=g)),
                    "special_tokens": torch.randn((n_all, n_special, hidden_dim), generator=g),
                    "train_position_mean": torch.randn((DINO_NUM_PATCHES, hidden_dim), generator=g),
                    "train_special_mean": torch.randn((n_special, hidden_dim), generator=g),
                    "eval_spatial_8x8": enforce_zero_spatial_mean(torch.randn((n_ev, 64, hidden_dim), generator=g)),
                    "eval_spatial_16x16": enforce_zero_spatial_mean(torch.randn((n_ev, DINO_NUM_PATCHES, hidden_dim), generator=g)),
                }

        def load_layer(self, lid, keys, dtype=torch.float32):
            return {k: self._layers[int(lid)][k].to(dtype) for k in keys}

    dino_store_holder: dict[str, Any] = {}

    def _fake_extract_dino_bank(_rae, *, ordered_image_ids, eval_image_ids, **_kw):
        dino_store_holder["store"] = _FakeDinoStore(ordered_image_ids, eval_image_ids)
        return {"layers": [4, 24]}

    def _fake_extract_meta_dino(*, image_ids, **_kw):
        feats = {iid: np.random.RandomState(i).randn(hidden_dim).astype(np.float32) for i, iid in enumerate(image_ids)}
        s4 = {iid: np.random.RandomState(1000 + i).randn(16, hidden_dim).astype(np.float32) for i, iid in enumerate(image_ids)}
        return feats, {"_spatial_4x4": s4}

    def _fake_extract_ubm(*, backbone_name, subject, split_info, **_kw):
        g = torch.Generator().manual_seed(900 + hash((backbone_name, subject)) % 1000)
        d_feat = n_channels * 3
        feats = {}
        for ul in (3, 12):
            feats[ul] = {
                "x_train": torch.randn((len(split_info["train_fit_rows"]), d_feat), generator=g),
                "x_select": torch.randn((len(split_info["dev_select_rows"]), d_feat), generator=g),
                "x_calib": torch.randn((len(split_info["dev_calib_rows"]), d_feat), generator=g),
            }
        return feats, {"layer_ids": [3, 12], "final_eq_diff": 0.0}

    def _fake_extract_dino_hidden(_m, rgb, layers):
        b = int(rgb.shape[0])
        return {
            int(l): torch.randn((b, n_special + DINO_NUM_PATCHES, hidden_dim), device=rgb.device)
            for l in layers
        }

    # Patch module globals & external loaders
    monkeypatch.setattr(mod, "ALL_TRAIN_SUBJECTS", train_subjects)
    monkeypatch.setattr(mod, "TRANSFER_SUBJECTS", transfer_subjects)
    monkeypatch.setattr(mod, "DINO_CANDIDATE_LAYERS", (4, 24))
    monkeypatch.setattr(mod, "RIDGE_ALPHAS", (1.0, 100.0))
    monkeypatch.setattr(mod, "SUBSPACE_CONFIGS", (("pca", 4), ("rrr", 4)))
    monkeypatch.setattr(mod.f3, "_decoder", lambda _dev: _FakeRAEWrapper())
    monkeypatch.setattr(mod, "inspect_dino_encoder_geometry", lambda _m: {"num_patches": DINO_NUM_PATCHES, "hidden_dim": hidden_dim, "grid_size": DINO_GRID_SIZE, "num_special_tokens": n_special})
    monkeypatch.setattr(mod, "verify_frozen_continuation_equivalence", lambda _m, _rgb, layers, atol=1e-4: {int(l): {"passed": True, "max_abs_diff": 0.0} for l in layers})
    monkeypatch.setattr(mod, "extract_and_cache_dino_layer_bank", _fake_extract_dino_bank)
    monkeypatch.setattr(mod, "DiskIntermediateDINOStore", lambda _d: dino_store_holder["store"])
    monkeypatch.setattr(mod, "extract_meta_dinov2_targets", _fake_extract_meta_dino)
    monkeypatch.setattr(mod, "_extract_subject_compressed_ubm_features", _fake_extract_ubm)
    monkeypatch.setattr(mod, "_all_pilot_ubm_cached", lambda *_a, **_k: True, raising=False)
    monkeypatch.setattr(mod, "load_a0_ubm_for_reconstruction_lora", lambda *_a, **_k: (torch.nn.Identity(), {}))
    monkeypatch.setattr(mod, "set_ubm_lora_trainable", lambda *_a, **_k: None)
    monkeypatch.setattr(mod, "assert_all_frozen", lambda *_a, **_k: None)
    monkeypatch.setattr(mod, "extract_dino_intermediate_hidden_states", _fake_extract_dino_hidden)
    monkeypatch.setattr(mod, "FrozenDINOContinuation", _FakeCont)
    monkeypatch.setattr(mod, "_load_rgb_batch", lambda paths: torch.rand((len(paths), 3, 16, 16)))
    monkeypatch.setattr(mod.s62, "_load_image_rgb_256", lambda _p: (None, torch.rand((3, 16, 16))))
    monkeypatch.setattr(
        mod.s63,
        "_load_target_rgb_and_convnext",
        lambda ids, _m, _d: (
            torch.rand((len(ids), 3, 16, 16)),
            np.random.randn(len(ids), 8).astype(np.float32),
            np.random.randn(len(ids), 8).astype(np.float32),
        ),
    )
    monkeypatch.setattr(
        mod,
        "decode_raw_with_stats",
        lambda _rae, z, **_k: (torch.rand((int(z.shape[0]), 3, 16, 16)), {"finite": True}),
    )
    monkeypatch.setattr(
        mod.s63,
        "_score_decoded_rgb",
        lambda **_k: (
            {
                "convnext_pairwise_2way": 0.62,
                "convnext_cos": 0.25,
                "pixel_pearson_r": 0.15,
                "pixel_residual_pearson_r": 0.10,
                "ssim": 0.35,
            },
            {},
        ),
    )

    def _fake_render_grid(*, out_png, out_jpg, **_k):
        Path(out_png).write_bytes(b"PNG")
        Path(out_jpg).write_bytes(b"JPG")

    monkeypatch.setattr(mod.s63, "_render_custom_grid", _fake_render_grid)

    # Pre-create dummy ubm cache filenames so lazy UBM model loading is skipped cleanly
    ubm_dir = out_dir / "ubm_features"
    ubm_dir.mkdir(parents=True, exist_ok=True)
    for bb in ("pretrained_ubm_v01", "stage6_7_ubm_lora"):
        for subj in train_subjects:
            (ubm_dir / f"ubm_v2_{bb}_{subj}_k3.pt").write_bytes(b"dummy")

    rc = mod.main(
        [
            "--neuro-cache-dir",
            str(neuro_dir),
            "--cache-tag",
            "_s67",
            "--sub01-s66-neuro-cache-json",
            str(s66_json),
            "--things-root",
            str(tmp_path / "things"),
            "--cohort-json",
            str(cohort_json),
            "--output-dir",
            str(out_dir),
            "--pilot-subjects",
            *train_subjects,
            "--k-per-electrode",
            "3",
            "--dino-batch-size",
            "16",
            "--calib-decode-count",
            "4",
        ]
    )
    assert rc == 0

    # Every intermediate checkpoint AND the final report must exist and be valid JSON!
    for fname in (
        "probe_matrix_ckpt.json",
        "highres_ckpt.json",
        "stage7_0_mid_ckpt.json",
        "stage7_0_subspace_ckpt.json",
        "continuation_ckpt.json",
        "stage7_0_report.json",
    ):
        fpath = out_dir / fname
        assert fpath.exists(), f"Missing expected artifact: {fname}"
        data = json.loads(fpath.read_text(encoding="utf-8"))
        assert isinstance(data, dict)

    mid = json.loads((out_dir / "stage7_0_mid_ckpt.json").read_text(encoding="utf-8"))
    assert "visual_subspace_comparison" not in mid
    assert "highres_8x8_16x16_pilot" in mid and "all9_validation" in mid

    sub_ckpt = json.loads((out_dir / "stage7_0_subspace_ckpt.json").read_text(encoding="utf-8"))
    assert "visual_subspace_comparison" in sub_ckpt

    rep = json.loads((out_dir / "stage7_0_report.json").read_text(encoding="utf-8"))
    assert rep["selection_summary"]["auto_launch_stage7_1"] is False
    assert set(rep["highres_8x8_16x16_pilot"].keys()) == {"4", "24"}
    assert "visual_subspace_comparison" in rep
    assert "frozen_continuation_dev_select" in rep
    assert "frozen_continuation_feasibility" in rep

    for fig_rel in rep["figures"]:
        assert (out_dir / fig_rel).exists(), f"Missing rendered figure: {fig_rel}"

