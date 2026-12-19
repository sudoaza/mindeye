"""CPU unit tests for Stage 7.3 — sealed cohort, bottleneck attribution, all-rep mapper, alpha audit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from mindseye.stage5_ubm import ClipLoss
from mindseye.stage7_predictability import build_image_grouped_folds
from mindseye.stage7_1_unified_base import build_stage68_verify_512_ids
from mindseye.stage7_3_bottleneck import (
    assert_grouped_folds_no_image_leakage,
    assert_sealed_cohort_disjoint,
    audit_ridge_alpha_curve,
    build_stage73_sealed_512_ids,
    collect_mapper_holdout_observations,
    compute_error_amplification,
    compute_latent_error_metrics,
    decide_mapper_all_reps_adoption,
    decide_stage74_vs_75_priority,
    fit_oracle_gt_l06_to_l12_mapper,
)


def _make_synthetic_sub01_meta(tmp_path: Path) -> tuple[Path, Path]:
    """Synthetic Stage 5 neuro-cache JSON + cohort JSON with enough IDs for verify_512 + sealed_512."""
    train_rows = [{"image_id": f"stim-train{i:05d}"} for i in range(1, 3001)]
    val_ids = [f"stim-val{i:05d}" for i in range(1, 1601)]
    val_h_rows = [{"image_id": iid} for iid in val_ids]
    val_m_rows = [{"image_id": iid} for iid in val_ids]
    meta = {
        "train_rows": train_rows,
        "val_holdout_rows": val_h_rows,
        "val_multirep_rows": val_m_rows,
    }
    meta_path = tmp_path / "sub-01_s5.json"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    cohort_path = tmp_path / "audit.json"
    cohort_path.write_text(json.dumps({"cohort_image_ids": val_ids[:12]}), encoding="utf-8")
    return meta_path, cohort_path


def test_sealed_512_deterministic_and_strictly_disjoint(tmp_path: Path) -> None:
    meta_path, cohort_path = _make_synthetic_sub01_meta(tmp_path)
    s1 = build_stage73_sealed_512_ids(
        cohort_json=cohort_path, sub01_s5_neuro_cache_json=meta_path, split_seed=20260501
    )
    s2 = build_stage73_sealed_512_ids(
        cohort_json=cohort_path, sub01_s5_neuro_cache_json=meta_path, split_seed=20260501
    )
    vpack = build_stage68_verify_512_ids(
        cohort_json=cohort_path, sub01_s5_neuro_cache_json=meta_path, split_seed=20260501
    )
    assert s1["sealed_512_ids"] == s2["sealed_512_ids"]
    assert s1["digests"]["sealed_512"] == s2["digests"]["sealed_512"]
    assert len(s1["sealed_512_ids"]) == 512
    assert len(set(s1["sealed_512_ids"])) == 512
    assert set(s1["sealed_512_ids"]).isdisjoint(set(vpack["verify_512_ids"]))
    assert set(s1["sealed_cohort_12_ids"]).issubset(set(s1["sealed_512_ids"]))
    assert len(s1["sealed_cohort_12_ids"]) == 12

    # Overlapping sealed IDs must raise
    with pytest.raises(ValueError, match="overlaps verify_512"):
        assert_sealed_cohort_disjoint(
            [vpack["verify_512_ids"][0]] + s1["sealed_512_ids"][:10],
            train_fit_ids=[],
            dev_select_ids=[],
            dev_calib_ids=[],
            verify_512_ids=vpack["verify_512_ids"],
        )


def test_error_amplification_exact_additive_identity() -> None:
    torch.manual_seed(7)
    n, d = 64, 32
    gt_l06 = torch.randn(n, d)
    pred_l06 = 0.6 * gt_l06 + 0.8 * torch.randn(n, d)
    w = torch.randn(d, d) / np.sqrt(d)
    gt_l12 = gt_l06 @ w + 0.25 * torch.randn(n, d)
    pred_l12_from_gt = gt_l06 @ w
    pred_l12_from_pred = pred_l06 @ w

    out = compute_error_amplification(
        pred_l06=pred_l06,
        gt_l06=gt_l06,
        pred_l12_from_pred=pred_l12_from_pred,
        pred_l12_from_gt=pred_l12_from_gt,
        gt_l12=gt_l12,
    )
    dec = out["decomposition"]
    assert dec["identity_residual"] < 1e-6
    assert np.isclose(
        dec["share_mapper_clean"] + dec["share_propagated_encoder"] + dec["share_cross_term"],
        1.0,
        atol=1e-5,
    )
    assert out["l06_pred_vs_gt"]["centered_cosine"] > 0.3
    assert out["l12_clean_mapper_vs_gt"]["centered_cosine"] > out["l12_e2e_vs_gt"]["centered_cosine"]

    # Perfect prediction gives r2 == 1 and mse == 0
    m_perf = compute_latent_error_metrics(gt_l06, gt_l06)
    assert np.isclose(m_perf["r2_total"], 1.0, atol=1e-6)
    assert np.isclose(m_perf["mse_total"], 0.0, atol=1e-7)


def test_collect_mapper_all_reps_weights_and_grouped_folds() -> None:
    torch.manual_seed(11)
    holdout = [f"img-{i:03d}" for i in range(20)]
    # sub-01 has 3 reps for even images, 1 rep for odd; sub-02 has 2 reps for first 15 images
    subj_map = {
        "sub-01": {
            iid: ([i * 4, i * 4 + 1, i * 4 + 2] if i % 2 == 0 else [i * 4])
            for i, iid in enumerate(holdout)
        },
        "sub-02": {
            iid: [i * 2, i * 2 + 1]
            for i, iid in enumerate(holdout[:15])
        },
    }
    bank_feats = {
        "sub-01": torch.randn(100, 16),
        "sub-02": torch.randn(100, 16),
    }

    def predict_fn(subj: str, rows: list[int]) -> torch.Tensor:
        return bank_feats[subj][rows]

    obs_first = collect_mapper_holdout_observations(
        train_subjects=["sub-01", "sub-02"],
        mapper_holdout_ids=holdout,
        subj_train_img_to_trials=subj_map,
        predict_rows_fn=predict_fn,
        inverse_transform_fn=lambda x: x,
        mode="first_trial",
    )
    obs_all = collect_mapper_holdout_observations(
        train_subjects=["sub-01", "sub-02"],
        mapper_holdout_ids=holdout,
        subj_train_img_to_trials=subj_map,
        predict_rows_fn=predict_fn,
        inverse_transform_fn=lambda x: x,
        mode="all_reps",
    )
    assert obs_first["n_observations"] == 35  # 20 + 15
    assert obs_all["n_observations"] == 70  # (10*3 + 10*1) + (15*2)
    assert obs_all["n_unique_images"] == 20
    assert obs_all["n_subject_image_pairs"] == 35
    assert np.isclose(float(obs_all["sample_weights"].mean().item()), 1.0, atol=1e-5)

    # Every unique image must receive equal total weight under inverse-frequency weighting!
    per_img_weight: dict[str, float] = {}
    for iid, w in zip(obs_all["image_ids"], obs_all["sample_weights"].tolist()):
        per_img_weight[iid] = per_img_weight.get(iid, 0.0) + w
    weights = list(per_img_weight.values())
    assert np.allclose(weights, weights[0], atol=1e-5)

    # Verify grouped CV keeps all reps of an image in the same fold
    folds = build_image_grouped_folds(obs_all["image_ids"], n_folds=5, seed=33)
    assert_grouped_folds_no_image_leakage(obs_all["image_ids"], folds)


def test_oracle_gt_mapper_and_alpha_audit_and_decisions() -> None:
    torch.manual_seed(19)
    n_tr, n_sel, d = 60, 24, 16
    x_tr = torch.randn(n_tr, d)
    x_sel = torch.randn(n_sel, d)
    w_g = torch.randn(d, d) / np.sqrt(d)
    y_g_tr = x_tr @ w_g + 0.1 * torch.randn(n_tr, d)
    y_g_sel = x_sel @ w_g + 0.1 * torch.randn(n_sel, d)
    y_s_tr = torch.randn(n_tr, 16, d) * 0.2
    y_s_tr = y_s_tr - y_s_tr.mean(dim=1, keepdim=True)
    y_s_sel = torch.randn(n_sel, 16, d) * 0.2
    y_s_sel = y_s_sel - y_s_sel.mean(dim=1, keepdim=True)
    ids_tr = [f"img-{i:03d}" for i in range(n_tr)]
    pos = torch.zeros(256, d)

    mapper, meta = fit_oracle_gt_l06_to_l12_mapper(
        gt_l06_train=x_tr,
        train_image_ids=ids_tr,
        y_l12_global_train=y_g_tr,
        y_l12_spatial4_train=y_s_tr,
        gt_l06_select=x_sel,
        y_l12_global_select=y_g_sel,
        y_l12_spatial4_select=y_s_sel,
        train_position_mean=pos,
        n_oof_folds=3,
        seed=33,
        device="cpu",
    )
    assert meta["dev_select_global_cos"] > 0.7
    assert mapper.g_w.shape == (d, d)

    audit = audit_ridge_alpha_curve(
        pred_sem_train=x_tr,
        train_image_ids=ids_tr,
        y_l12_global_train=y_g_tr,
        y_l12_spatial4_train=y_s_tr,
        pred_sem_select=x_sel,
        y_l12_global_select=y_g_sel,
        y_l12_spatial4_select=y_s_sel,
        n_oof_folds=3,
        seed=33,
        device="cpu",
    )
    assert len(audit["global"]["curve"]) >= 18
    assert audit["global"]["best_extended_cos"] >= audit["global"]["best_base_cos"] - 1e-7

    # Priority decision: encoder-limited vs mapper-limited
    d_enc = decide_stage74_vs_75_priority(
        oracle_c2w=1.0,
        gt_l06_neural_mapper_c2w=0.92,
        gt_l06_oracle_mapper_c2w=0.96,
        pred_l06_neural_mapper_c2w=0.57,
        l06_centered_cos=0.22,
        l12_clean_centered_cos=0.80,
        l12_e2e_centered_cos=0.10,
    )
    assert d_enc["verdict"] == "encoder_limited"
    assert d_enc["recommended_next_stage"] == "stage_7_4_encoder_pretraining"

    d_map = decide_stage74_vs_75_priority(
        oracle_c2w=1.0,
        gt_l06_neural_mapper_c2w=0.68,
        gt_l06_oracle_mapper_c2w=0.85,
        pred_l06_neural_mapper_c2w=0.57,
        l06_centered_cos=0.45,
        l12_clean_centered_cos=0.35,
        l12_e2e_centered_cos=0.10,
    )
    assert d_map["verdict"] == "mapper_limited"
    assert d_map["recommended_next_stage"] == "stage_7_5_mlp_mapper"

    # Adoption decision for 7.3b
    # Pre-registered rule: gain > 0.5 pt AND CI excludes 0 AND pixel/SSIM drops <= 0.01
    adopt_yes = decide_mapper_all_reps_adoption(
        first_trial_first_c2w=0.565,
        all_reps_first_c2w=0.580,
        first_trial_avg_c2w=0.580,
        all_reps_avg_c2w=0.592,
        first_trial_first_pix=0.12,
        all_reps_first_pix=0.13,
        first_trial_first_ssim=0.60,
        all_reps_first_ssim=0.60,
        delta_first_c2w_ci={"ci_low": 0.005, "ci_high": 0.025},
    )
    assert adopt_yes["adopt_mapper_all_reps"] is True
    assert adopt_yes["classification"] == "adopt_mapper_all_reps"

    # Tiny gain (0.02 pt, CI crosses 0): must NOT adopt (regression test for the 7.3b bug)
    tiny = decide_mapper_all_reps_adoption(
        first_trial_first_c2w=0.5667015,
        all_reps_first_c2w=0.5668709,
        first_trial_avg_c2w=0.5800,
        all_reps_avg_c2w=0.5801,
        first_trial_first_pix=0.12,
        all_reps_first_pix=0.12,
        first_trial_first_ssim=0.60,
        all_reps_first_ssim=0.60,
        delta_first_c2w_ci={"ci_low": -0.002, "ci_high": 0.002},
    )
    assert tiny["adopt_mapper_all_reps"] is False
    assert tiny["classification"] == "qc_retained_repetition_count_is_binding_constraint"

    # Gain above 0.5 pt but SSIM drops by 0.02: not adopted (guard)
    guard = decide_mapper_all_reps_adoption(
        first_trial_first_c2w=0.565,
        all_reps_first_c2w=0.575,
        first_trial_avg_c2w=0.580,
        all_reps_avg_c2w=0.585,
        first_trial_first_pix=0.12,
        all_reps_first_pix=0.12,
        first_trial_first_ssim=0.60,
        all_reps_first_ssim=0.58,
        delta_first_c2w_ci={"ci_low": 0.002, "ci_high": 0.018},
    )
    assert guard["adopt_mapper_all_reps"] is False
    assert guard["classification"] == "gain_above_0p5pt_but_ci_or_pixel_ssim_guard_failed"

    adopt_no = decide_mapper_all_reps_adoption(
        first_trial_first_c2w=0.565,
        all_reps_first_c2w=0.562,
        first_trial_avg_c2w=0.580,
        all_reps_avg_c2w=0.579,
        first_trial_first_pix=0.12,
        all_reps_first_pix=0.12,
        first_trial_first_ssim=0.60,
        all_reps_first_ssim=0.60,
    )
    assert adopt_no["adopt_mapper_all_reps"] is False
    assert adopt_no["classification"] == "qc_retained_repetition_count_is_binding_constraint"


def test_clip_loss_learnable_temperature_receives_grad() -> None:
    torch.manual_seed(3)
    loss_learn = ClipLoss(norm_kind="y", temperature=True, symmetric=False)
    loss_fixed = ClipLoss(norm_kind="y", temperature=False, symmetric=False)
    assert loss_learn.temperature.requires_grad is True
    assert loss_fixed.temperature.requires_grad is False
    assert np.isclose(float(loss_learn.temperature.exp().item()), 1.0 / 0.07, rtol=1e-4)

    est = torch.randn(8, 32, requires_grad=True)
    cand = torch.randn(8, 32)
    val = loss_learn(est, cand)
    val.backward()
    assert loss_learn.temperature.grad is not None
    assert float(loss_learn.temperature.grad.abs().item()) > 0.0
