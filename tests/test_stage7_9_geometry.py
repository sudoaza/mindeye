"""Unit tests for Stage 7.9 geometry diagnostics, losses, CLIP text probing, and paired-rep sampler."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from mindseye.stage5_ubm import TargetStandardScaler
from mindseye.stage7_4_direct_l12 import SpatialTokenHead, make_direct_l12_extra_loss
from mindseye.stage7_7_diagnostics import dct2_spatial_4x4
from mindseye.stage7_8_information import NON_DC_MODES_15
from mindseye.stage7_9_geometry import (
    aggregate_gradient_conflict_batches,
    apply_dino_to_clip_probe,
    assembled_latent_angular_loss,
    assign_supercategories_text_only,
    audit_spatial_token_head,
    build_paired_repetition_batches,
    clean_things_concept_name,
    compute_pairwise_gradient_conflicts,
    compute_train_dct15_mode_variances,
    dct2_spatial_4x4_torch,
    extract_non_dc_15_dct_torch,
    fit_dino_to_clip_linear_probe,
    make_stage79_extra_loss,
    repetition_invariance_loss,
    score_clip_text_semantic_tasks,
    spatial_dct_frequency_balanced_loss,
    spatial_directional_mse_loss,
)


def test_dct2_torch_matches_numpy_and_gradients_flow() -> None:
    rng = np.random.default_rng(79)
    x_np = rng.normal(size=(8, 16, 24)).astype(np.float32)
    c_np = dct2_spatial_4x4(x_np)

    x_t = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
    c_t = dct2_spatial_4x4_torch(x_t)
    assert np.allclose(c_t.detach().numpy(), c_np, atol=1e-5)

    c15 = extract_non_dc_15_dct_torch(x_t)
    assert c15.shape == (8, 15, 24)
    for idx, (u, v) in enumerate(NON_DC_MODES_15):
        assert np.allclose(c15[:, idx, :].detach().numpy(), c_np[:, u, v, :], atol=1e-5)
    c15.pow(2).mean().backward()
    assert x_t.grad is not None and torch.isfinite(x_t.grad).all() and float(x_t.grad.norm()) > 0.0


def test_audit_spatial_token_head_collapse_vs_diverse() -> None:
    torch.manual_seed(0)
    d = 32
    head = SpatialTokenHead(emb_dim=d, num_heads=4, n_tokens=16)
    tokens = torch.randn(24, 63, d)
    # Construct predictions with strong non-zero spatial mean to verify pre/post zero-mean RMS tracking
    pred_base = torch.randn(24, 16, d) * 0.05 + torch.randn(24, 1, d) * 0.25
    gt_s = torch.randn(24, 16, d)
    gt_s = gt_s - gt_s.mean(dim=1, keepdim=True)
    ch_names = ["O1", "Oz", "O2", "PO7", "PO3", "POz", "PO4", "PO8", "Fp1", "Fp2"] + [f"C{i}" for i in range(53)]

    rep = audit_spatial_token_head(
        spatial_head=head,
        tokens_samples=tokens,
        pred_spatial_native=pred_base.numpy(),
        gt_spatial_native=gt_s.numpy(),
        channel_names=ch_names,
        batch_size=8,
    )
    assert rep["n_samples"] == 24
    assert 0.0 <= rep["attention_diversity"]["avg_head_entropy_norm_01"] <= 1.0001
    assert rep["amplitude_and_rank"]["frac_pred_energy_removed_by_zero_mean"] > 0.80
    assert rep["amplitude_and_rank"]["scale_uncapped_post_zm"] > rep["amplitude_and_rank"]["scale_uncapped_pre_zm"]
    assert len(rep["dct_15_modes"]) == 15
    assert sum(g["n_modes"] for g in rep["dct_freq_groups"].values()) == 15
    assert sum(m["gt_energy_frac"] for m in rep["dct_15_modes"].values()) == pytest.approx(1.0, abs=1e-6)


def test_pairwise_gradient_conflicts_opposing_and_aligned() -> None:
    torch.manual_seed(1)
    p = nn.Parameter(torch.randn(16))
    x = torch.randn(16)
    l_pos = (p * x).sum()
    l_same = 2.0 * (p * x).sum()
    l_opp = -(p * x).sum()

    r1 = compute_pairwise_gradient_conflicts(
        {"a": (l_pos, 1.0), "b": (l_same, 0.5), "c": (l_opp, 0.5)},
        {"shared": [p]},
    )
    assert r1["shared"]["pairwise_cosine"]["a"]["b"] == pytest.approx(1.0, abs=1e-5)
    assert r1["shared"]["pairwise_cosine"]["a"]["c"] == pytest.approx(-1.0, abs=1e-5)
    agg = aggregate_gradient_conflict_batches([r1, r1])
    assert agg["shared"]["n_batches"] == 2
    assert agg["shared"]["pairwise_cosine_mean"]["a"]["c"] == pytest.approx(-1.0, abs=1e-5)


def test_clip_text_semantic_tasks_and_dino_to_clip_probe() -> None:
    assert clean_things_concept_name("coffee_cup") == "coffee cup"
    assert clean_things_concept_name("bat1") == "bat"

    rng = np.random.default_rng(123)
    d = 32
    cat_protos = {
        "animal": rng.normal(size=d),
        "vehicle": rng.normal(size=d),
        "food_drink": rng.normal(size=d),
    }
    concepts = [f"animal_{i}" for i in range(6)] + [f"vehicle_{i}" for i in range(6)] + [f"food_{i}" for i in range(6)]
    true_cats = ["animal"] * 6 + ["vehicle"] * 6 + ["food_drink"] * 6
    text_emb = np.stack([cat_protos[c] + 0.35 * rng.normal(size=d) for c in true_cats], axis=0)

    assign = assign_supercategories_text_only(text_emb, cat_protos, concepts)
    assert assign["categories"] == true_cats

    anim_protos = {
        "living": cat_protos["animal"],
        "inanimate": 0.5 * (cat_protos["vehicle"] + cat_protos["food_drink"]),
        "animal": cat_protos["animal"],
        "nonanimal": 0.5 * (cat_protos["vehicle"] + cat_protos["food_drink"]),
    }
    # Oracle image embeddings aligned with text_emb -> near 100% on every task
    img_oracle = text_emb + 0.05 * rng.normal(size=text_emb.shape)
    res_o = score_clip_text_semantic_tasks(
        img_oracle, text_emb, concepts, assign["categories"], cat_protos, animacy_text_embeds=anim_protos
    )
    assert res_o["concept_all_pairs"]["pairwise_2way"] > 0.98
    assert res_o["concept_within_category"]["pairwise_2way"] > 0.95
    assert res_o["supercategory_pairwise"]["pairwise_2way"] > 0.98
    assert res_o["animacy_living_vs_inanimate"]["pairwise_auc"] > 0.95

    # DINO -> CLIP train-only ridge probe recovery
    X_dino = rng.normal(size=(120, 24))
    W_true = rng.normal(size=(24, d))
    Y_clip = X_dino @ W_true + 0.05 * rng.normal(size=(120, d))
    probe = fit_dino_to_clip_linear_probe(X_dino[:100], Y_clip[:100], alphas=(0.1, 1.0, 10.0), n_inner_folds=4)
    Y_hat = apply_dino_to_clip_probe(X_dino[100:], probe)
    cos = float(np.mean(np.sum(Y_hat * Y_clip[100:], axis=1) / (np.linalg.norm(Y_hat, axis=1) * np.linalg.norm(Y_clip[100:], axis=1))))
    assert cos > 0.98


def test_geometry_losses_gradients_and_r0_exact_parity() -> None:
    torch.manual_seed(7)
    b, d = 6, 16
    gt_g = torch.randn(b, d)
    gt_s = torch.randn(b, 16, d)
    gt_s = gt_s - gt_s.mean(dim=1, keepdim=True)
    scaler_g = TargetStandardScaler.fit(gt_g)
    scaler_s = TargetStandardScaler.fit(gt_s.flatten(1))

    pred_g = torch.randn(b, d, requires_grad=True)
    pred_s = torch.randn(b, 16 * d, requires_grad=True)

    # 1. Spatial directional MSE + cosine
    l_dir, parts_d = spatial_directional_mse_loss(pred_s, scaler_s.transform(gt_s.flatten(1)), scaler_s, lambda_cos=0.5)
    assert parts_d["l12_spatial_cos"] > 0.0
    l_dir.backward()
    assert pred_s.grad is not None and torch.isfinite(pred_s.grad).all()
    pred_s.grad = None

    # 2. Assembled latent angular loss
    l_ang, parts_a = assembled_latent_angular_loss(pred_g, pred_s, gt_g, gt_s, scaler_g, scaler_s)
    assert 0.0 <= parts_a["assembled_latent_ang"] <= 2.0
    l_ang.backward()
    assert pred_g.grad is not None and pred_s.grad is not None
    assert float(pred_g.grad.norm()) > 0.0 and float(pred_s.grad.norm()) > 0.0
    pred_g.grad = None
    pred_s.grad = None

    # 3. Frequency-balanced DCT loss
    mv = compute_train_dct15_mode_variances(gt_s)
    assert mv.shape == (15,) and (mv > 0).all()
    l_dct, _ = spatial_dct_frequency_balanced_loss(pred_s, gt_s, scaler_s, mv, weight_cap=5.0)
    l_dct.backward()
    assert pred_s.grad is not None and float(pred_s.grad.norm()) > 0.0

    # 4. R0 parity: make_stage79_extra_loss with all lambdas=0 matches make_direct_l12_extra_loss identically
    bank = {
        "l12_global": gt_g,
        "l12_spatial_4x4": gt_s,
        "l06_aux_global": torch.randn(b, d),
        "l06_spatial_4x4": torch.randn(b, 16, d),
    }

    class DummyHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l12_spatial = SpatialTokenHead(emb_dim=d, num_heads=4, n_tokens=16)
            self.l06_global_proj = nn.Linear(d, d)
            self.l06_spatial = SpatialTokenHead(emb_dim=d, num_heads=4, n_tokens=16)
            self.reg_proj = nn.Linear(d, d)

    class DummyStack:
        def __init__(self) -> None:
            self.head = DummyHead()

    st = DummyStack()
    sc_ag = TargetStandardScaler.fit(bank["l06_aux_global"])
    sc_s6 = TargetStandardScaler.fit(bank["l06_spatial_4x4"].flatten(1))
    f_old = make_direct_l12_extra_loss(
        bank, scaler_s12=scaler_s, scaler_aux_g=sc_ag, scaler_s06=sc_s6,
        device=torch.device("cpu"), w_s12=0.50, w_aux=0.15,
    )
    f_new = make_stage79_extra_loss(
        bank, scaler_g12=scaler_g, scaler_s12=scaler_s, scaler_aux_g=sc_ag, scaler_s06=sc_s6,
        device=torch.device("cpu"), w_s12=0.50, w_aux=0.15,
    )
    tok = torch.randn(b, 10, d)
    pool = torch.randn(b, d)
    rows = list(range(b))
    lo, _ = f_old(st, {}, rows, pool, tok)
    ln, _ = f_new(st, {}, rows, pool, tok)
    assert float(lo.item()) == pytest.approx(float(ln.item()), abs=1e-6)


def test_paired_repetition_sampler_uniqueness_and_cross_session_preference() -> None:
    subjects = ["sub-01", "sub-02"]
    img_map: dict[str, dict[str, list[int]]] = {}
    sess_map: dict[str, dict[int, str]] = {}
    for s in subjects:
        img_map[s] = {}
        sess_map[s] = {}
        tid = 0
        for i in range(40):
            iid = f"stim-{i:04d}"
            # 3 reps across 2 sessions for first 35 images, 1 rep for last 5
            n_r = 3 if i < 35 else 1
            trials = []
            for r in range(n_r):
                trials.append(tid)
                sess_map[s][tid] = "ses-01" if r == 0 else "ses-02"
                tid += 1
            img_map[s][iid] = trials

    batches = build_paired_repetition_batches(
        subjects, img_map, epoch=1, batch_size=16, base_seed=33, subject_trial_sessions=sess_map
    )
    assert len(batches) > 0
    n_valid, n_cross = 0, 0
    for b in batches:
        # Strictly unique image_ids in View 1 (zero contrastive negative contamination!)
        assert len(set(b["image_ids"])) == len(b["image_ids"])
        for si, t1, t2, val, cs in zip(
            b["subject_indices"], b["trial_rows"], b["partner_trial_rows"], b["partner_valid"], b["partner_cross_session"]
        ):
            if val:
                assert t2 != t1
                n_valid += 1
                if cs:
                    n_cross += 1
                    subj = subjects[si]
                    assert sess_map[subj][t1] != sess_map[subj][t2]
    # Because every multi-rep image has both ses-01 and ses-02, 100% of valid pairs must be cross-session!
    assert n_valid > 0 and n_cross == n_valid

    # Invariance loss check
    h1 = torch.randn(8, 32, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    l_rep, parts = repetition_invariance_loss(h1, h2, [True] * 6 + [False, False])
    assert float(l_rep.item()) == pytest.approx(0.0, abs=1e-6)
    assert parts["rep_valid_frac"] == pytest.approx(0.75, abs=1e-6)
