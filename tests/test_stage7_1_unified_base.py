"""Offline CPU unit tests for Stage 7.1 unified-base helpers (no GPU, no network)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_stage7_1_unified_base as s71
from mindseye.stage5_ubm import ClipLoss
from mindseye.stage6_1_dino import CanonicalDINOLoss
from mindseye.stage6_2_rae import derange_by_image_id, stimulus_clustered_paired_bootstrap_ci
from mindseye.stage7_1_unified_base import (
    GlobalToSpatialBaseMapper,
    UnifiedBaseDualHead,
    _fit_closed_form_ridge,
    assert_recomposition_parity,
    build_multisubject_unique_stimulus_batches,
    build_stage68_verify_512_ids,
    config_digest,
    count_trainable,
    fit_regime7b_eeg_to_native_base,
    freeze_module,
    inverse_subject_image_weights,
    load_digest_checkpoint,
    partition_mapper_holdout_ids,
    reconstruct_canonical_stage71_splits,
    reconstruct_native_base_latent,
    save_digest_checkpoint,
    select_posthoc_guarded_checkpoint,
)

D = 768


def _fake_stage5_json(path: Path, *, n_train: int = 40, n_holdout: int = 8, n_multirep: int = 8) -> Path:
    """Tiny Stage-5 neuro-cache meta with disjoint train / val_holdout / val_multirep image IDs."""
    train_ids = [f"tr_{i:03d}" for i in range(n_train)]
    hold_ids = [f"vh_{i:03d}" for i in range(n_holdout)]
    multi_ids = [f"vm_{i:03d}" for i in range(n_multirep)]
    # Overlap half of holdout into multirep so shared_val is non-empty for verify_512 tests.
    shared = hold_ids[: max(2, n_holdout // 2)]
    multi_ids = list(dict.fromkeys(shared + multi_ids))
    meta = {
        "train_rows": [{"image_id": iid, "trial": 0} for iid in train_ids],
        "val_holdout_rows": [{"image_id": iid, "trial": 0} for iid in hold_ids],
        "val_multirep_rows": [{"image_id": iid, "trial": t} for iid in multi_ids for t in (0, 1)],
    }
    path.write_text(json.dumps(meta), encoding="utf-8")
    return path


def test_reconstruct_canonical_stage71_splits(tmp_path: Path) -> None:
    s5 = _fake_stage5_json(tmp_path / "sub01_s5.json", n_train=50, n_holdout=10, n_multirep=10)
    splits = reconstruct_canonical_stage71_splits(s5, split_seed=20260501)
    assert set(splits.keys()) >= {
        "train_fit_ids",
        "dev_select_ids",
        "dev_calib_ids",
        "dev_eval_ids",
        "val_holdout_ids",
        "digests",
        "counts",
    }
    fit, sel, cal, ev = (
        set(splits["train_fit_ids"]),
        set(splits["dev_select_ids"]),
        set(splits["dev_calib_ids"]),
        set(splits["dev_eval_ids"]),
    )
    assert fit.isdisjoint(sel) and fit.isdisjoint(cal) and sel.isdisjoint(cal)
    assert fit.isdisjoint(ev) and sel.isdisjoint(ev) and cal.isdisjoint(ev)
    assert splits["counts"]["train_fit"] + splits["counts"]["dev_select"] + splits["counts"]["dev_calib"] == 50
    # Deterministic restart
    again = reconstruct_canonical_stage71_splits(s5, split_seed=20260501)
    assert again["digests"] == splits["digests"]


def test_build_stage68_verify_512_ids_length_and_uniqueness(tmp_path: Path) -> None:
    """String-only fixture large enough for the exact 512 recipe (no tensors / GPU).

    Train pool must be >= ~2560 so 10% `dev_select` can supply `sel_256`.
    """
    n_shared = 600
    shared_ids = [f"sv_{i:04d}" for i in range(n_shared)]
    cohort_12 = shared_ids[:12]
    # val_holdout ∩ val_multirep == shared_ids
    meta = {
        "train_rows": [{"image_id": f"tr_{i:04d}", "trial": 0} for i in range(2600)],
        "val_holdout_rows": [{"image_id": iid, "trial": 0} for iid in shared_ids],
        "val_multirep_rows": [{"image_id": iid, "trial": 0} for iid in shared_ids],
    }
    s5 = tmp_path / "s5.json"
    s5.write_text(json.dumps(meta), encoding="utf-8")
    cohort = tmp_path / "cohort.json"
    cohort.write_text(json.dumps({"cohort_image_ids": cohort_12}), encoding="utf-8")

    pack = build_stage68_verify_512_ids(
        cohort_json=cohort, sub01_s5_neuro_cache_json=s5, split_seed=20260501
    )
    v512 = pack["verify_512_ids"]
    assert len(v512) == 512
    assert len(set(v512)) == 512
    assert pack["counts"]["verify_512"] == 512
    assert set(pack["cohort_12_ids"]).issubset(set(v512))
    assert set(pack["existing_76_ids"]).issubset(set(v512))
    assert len(pack["sel_256_ids"]) == 256
    assert len(set(pack["sel_256_ids"])) == 256
    again = build_stage68_verify_512_ids(
        cohort_json=cohort, sub01_s5_neuro_cache_json=s5, split_seed=20260501
    )
    assert again["digests"]["verify_512"] == pack["digests"]["verify_512"]


def test_partition_mapper_holdout_ids_disjoint_size_deterministic() -> None:
    train_fit = [f"img_{i:03d}" for i in range(100)]
    a = partition_mapper_holdout_ids(train_fit, holdout_fraction=0.20, seed=33)
    b = partition_mapper_holdout_ids(train_fit, holdout_fraction=0.20, seed=33)
    c = partition_mapper_holdout_ids(train_fit, holdout_fraction=0.20, seed=99)

    hold = set(a["mapper_holdout_ids"])
    read = set(a["readout_train_ids"])
    assert hold.isdisjoint(read)
    assert hold | read == set(train_fit)
    assert a["counts"]["mapper_holdout"] == 20
    assert a["counts"]["readout_train"] == 80
    assert a["digests"] == b["digests"]
    assert a["digests"] != c["digests"]


def test_select_posthoc_guarded_checkpoint_max_rec_within_guard() -> None:
    # C2 has best retrieval; C1 is within 0.02 and has higher recovery -> C1 wins.
    history = [
        {
            "stage": "C1",
            "epoch": 2,
            "dev_select_single_std_pairwise_2way": 0.71,
            "dev_select_single_native_centered_cosine": 0.55,
        },
        {
            "stage": "C2",
            "epoch": 5,
            "dev_select_single_std_pairwise_2way": 0.725,
            "dev_select_single_native_centered_cosine": 0.40,
        },
        {
            "stage": "C2",
            "epoch": 8,
            "dev_select_single_std_pairwise_2way": 0.70,
            "dev_select_single_native_centered_cosine": 0.60,  # outside guard of best ret
        },
    ]
    sel = select_posthoc_guarded_checkpoint(history, guard=0.02)
    assert sel["best_retrieval_row"]["stage"] == "C2"
    assert sel["best_retrieval_row"]["epoch"] == 5
    assert sel["selected_row"]["stage"] == "C1"
    assert sel["selected_row"]["epoch"] == 2
    assert sel["n_eligible"] == 2


def test_config_digest_checkpoint_mismatch_invalidates(tmp_path: Path) -> None:
    ck = tmp_path / "ckpt.json"
    d1 = config_digest({"phase": "C", "seed": 1})
    d2 = config_digest({"phase": "C", "seed": 2})
    assert d1 != d2
    save_digest_checkpoint(ck, d1, {"val": 7, "note": "ok"})
    loaded = load_digest_checkpoint(ck, d1)
    assert loaded is not None and loaded["val"] == 7
    assert loaded["config_digest"] == d1
    assert load_digest_checkpoint(ck, d2) is None
    assert load_digest_checkpoint(tmp_path / "missing.json", d1) is None


def test_reconstruct_native_base_latent_and_recomposition_parity() -> None:
    torch.manual_seed(0)
    b = 4
    g = torch.randn(b, D)
    s4 = torch.randn(b, 16, D)
    s4 = s4 - s4.mean(dim=1, keepdim=True)
    pos = torch.randn(256, D)
    z = reconstruct_native_base_latent(g, s4, pos, global_scale=1.25, spatial_scale=0.8)
    assert z.shape == (b, D, 16, 16)
    assert torch.isfinite(z).all()
    # Parity helper always reconstructs at scale 1.0 — match that contract.
    z1 = reconstruct_native_base_latent(g, s4, pos, global_scale=1.0, spatial_scale=1.0)
    assert_recomposition_parity(g, s4, pos, z1, atol=1e-4)
    with pytest.raises(AssertionError, match="parity"):
        assert_recomposition_parity(g, s4, pos, z1 + 1.0, atol=1e-4)


def test_build_multisubject_unique_stimulus_batches_unique_and_balanced() -> None:
    subjects = ["sub-01", "sub-02", "sub-03"]
    # Shared + private images so uniqueness across subjects is non-trivial.
    shared = [f"sh_{i:02d}" for i in range(12)]
    subject_img_to_trials = {
        "sub-01": {**{iid: [0, 1] for iid in shared}, **{f"a_{i:02d}": [0] for i in range(20)}},
        "sub-02": {**{iid: [0, 1] for iid in shared}, **{f"b_{i:02d}": [0] for i in range(20)}},
        "sub-03": {**{iid: [0, 1] for iid in shared}, **{f"c_{i:02d}": [0] for i in range(20)}},
    }
    batches = build_multisubject_unique_stimulus_batches(
        subjects,
        subject_img_to_trials,
        epoch=1,
        batch_size=24,
        base_seed=33,
        drop_last=True,
    )
    assert len(batches) >= 1
    for batch in batches:
        ids = batch["image_ids"]
        assert len(ids) == 24
        assert len(set(ids)) == 24
        # Interleaving keeps all subjects represented; packing for unique IDs may skew counts.
        counts = np.bincount(np.asarray(batch["subject_indices"], dtype=np.int64), minlength=3)
        assert counts.min() >= 1
        assert counts.sum() == 24

    # Deterministic across restarts
    again = build_multisubject_unique_stimulus_batches(
        subjects, subject_img_to_trials, epoch=1, batch_size=24, base_seed=33, drop_last=True
    )
    assert [b["image_ids"] for b in again] == [b["image_ids"] for b in batches]


def test_freeze_module_and_count_trainable() -> None:
    mod = nn.Sequential(nn.Linear(8, 4), nn.ReLU(), nn.Linear(4, 2))
    n_all = sum(p.numel() for p in mod.parameters())
    assert count_trainable(mod) == n_all
    freeze_module(mod)
    assert not mod.training
    assert count_trainable(mod) == 0
    assert all(not p.requires_grad for p in mod.parameters())


def test_global_to_spatial_base_mapper_nested_oof_smoke() -> None:
    torch.manual_seed(21)
    n_tr, n_sel = 20, 8
    in_dim = 32
    ids_tr = [f"img_{i:02d}" for i in range(n_tr)]
    # Correlated semantic -> L12 so ridge has a signal.
    sem_tr = torch.randn(n_tr, in_dim)
    w_g = torch.randn(in_dim, D) * 0.05
    y_g_tr = sem_tr @ w_g + 0.01 * torch.randn(n_tr, D)
    y_s_tr = (y_g_tr.unsqueeze(1) * 0.1 + 0.01 * torch.randn(n_tr, 16, D))
    y_s_tr = y_s_tr - y_s_tr.mean(dim=1, keepdim=True)
    sem_sel = torch.randn(n_sel, in_dim)
    y_g_sel = sem_sel @ w_g + 0.01 * torch.randn(n_sel, D)
    y_s_sel = (y_g_sel.unsqueeze(1) * 0.1 + 0.01 * torch.randn(n_sel, 16, D))
    y_s_sel = y_s_sel - y_s_sel.mean(dim=1, keepdim=True)
    pos = torch.randn(256, D)

    mapper, meta = GlobalToSpatialBaseMapper.fit_prediction_aware(
        pred_sem_train_oof=sem_tr,
        train_image_ids=ids_tr,
        y_l12_global_train=y_g_tr,
        y_l12_spatial4_train=y_s_tr,
        pred_sem_select=sem_sel,
        y_l12_global_select=y_g_sel,
        y_l12_spatial4_select=y_s_sel,
        train_position_mean=pos,
        alphas=(1.0, 10.0, 100.0),
        n_oof_folds=2,
        seed=33,
        device="cpu",
    )
    assert "best_global_alpha" in meta
    assert "amplitude_calibration" in meta
    g, s4 = mapper.predict_components(sem_sel[:3])
    assert g.shape == (3, D)
    assert s4.shape == (3, 16, D)
    z, g2, s42 = mapper.predict_native_latent(sem_sel[:3], global_scale=1.0, spatial_scale=1.0)
    assert z.shape == (3, D, 16, 16)
    assert_recomposition_parity(g2, s42, pos, z)


def test_fit_regime7b_eeg_to_native_base_smoke() -> None:
    torch.manual_seed(7)
    n_tr, n_sel, n_ev = 30, 10, 8
    x_dim = 24
    ids_tr = [f"img_{i:02d}" for i in range(n_tr)]
    x_tr = torch.randn(n_tr, x_dim)
    x_sel = torch.randn(n_sel, x_dim)
    x_ev = torch.randn(n_ev, x_dim)
    w = torch.randn(x_dim, D) * 0.05
    y_g_tr = x_tr @ w + 0.02 * torch.randn(n_tr, D)
    y_g_sel = x_sel @ w + 0.02 * torch.randn(n_sel, D)
    y_s_tr = y_g_tr.unsqueeze(1).expand(-1, 16, -1) * 0.05 + 0.01 * torch.randn(n_tr, 16, D)
    y_s_sel = y_g_sel.unsqueeze(1).expand(-1, 16, -1) * 0.05 + 0.01 * torch.randn(n_sel, 16, D)
    y_s_tr = y_s_tr - y_s_tr.mean(dim=1, keepdim=True)
    y_s_sel = y_s_sel - y_s_sel.mean(dim=1, keepdim=True)

    res = fit_regime7b_eeg_to_native_base(
        y_global_train=y_g_tr,
        y_spatial4_train=y_s_tr,
        y_global_select=y_g_sel,
        y_spatial4_select=y_s_sel,
        train_image_ids=ids_tr,
        x_tr=x_tr,
        x_sel=x_sel,
        x_eval=x_ev,
        alphas=(1.0, 10.0, 100.0),
        n_oof_folds=2,
        seed=33,
        device="cpu",
        scale_cap=6.0,
    )
    assert res["global_eval"].shape == (n_ev, D)
    assert res["spatial4_eval"].shape == (n_ev, 16, D)
    assert res["global_select"].shape == (n_sel, D)
    assert 0.0 < float(res["global_scale"]) <= 6.0
    assert 0.0 < float(res["spatial_scale"]) <= 6.0
    assert math_isfinite_scales(res)


def math_isfinite_scales(res: dict) -> bool:
    return bool(np.isfinite(res["global_scale"]) and np.isfinite(res["spatial_scale"]))


def test_filter_img_map_and_assign_excludes_holdout() -> None:
    img_map = {f"img_{i:02d}": [i, i + 100] for i in range(20)}
    holdout = [f"img_{i:02d}" for i in range(0, 20, 5)]  # 0,5,10,15
    keep = [k for k in img_map if k not in set(holdout)]
    filtered = s71.filter_img_map(img_map, keep)
    assert set(filtered.keys()).isdisjoint(set(holdout))
    assert set(filtered.keys()) == set(keep)
    for k, v in filtered.items():
        assert v == img_map[k]

    subjects = ["sub-01", "sub-02"]
    has_rows = {
        "sub-01": {f"img_{i:02d}": [0] for i in range(10)},
        "sub-02": {f"img_{i:02d}": [0] for i in range(5, 15)},
    }
    ids = [f"img_{i:02d}" for i in range(15)]
    assign = s71.assign_subjects_round_robin(ids, subjects, has_rows)
    assert len(assign) == 15
    for iid, subj in assign.items():
        assert iid in has_rows[subj]


def test_weighted_ridge_ones_matches_unweighted() -> None:
    torch.manual_seed(11)
    n, dx, dy = 24, 10, 6
    x = torch.randn(n, dx)
    y = torch.randn(n, dy)
    alpha = 3.0
    xm0, ym0, w0 = _fit_closed_form_ridge(x, y, alpha, device="cpu")
    ones = torch.ones(n, dtype=torch.float32)
    xm1, ym1, w1 = _fit_closed_form_ridge(x, y, alpha, sample_weights=ones, device="cpu")
    assert torch.allclose(xm0, xm1, atol=1e-5)
    assert torch.allclose(ym0, ym1, atol=1e-5)
    assert torch.allclose(w0, w1, atol=1e-4)


def test_inverse_subject_image_weights_triplicate() -> None:
    # One image with 3 subjects → each weight 1/3 before mean-norm; three unique images of counts 1,1,3
    ids = ["a", "b", "c", "c", "c"]
    w, report = inverse_subject_image_weights(ids)
    assert report["n_unique_images"] == 3
    assert report["n_observations"] == 5
    # After mean-1 renormalization: raw [1,1,1/3,1/3,1/3], mean=0.6, so c-rows = (1/3)/0.6 = 5/9
    raw = torch.tensor([1.0, 1.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
    expected = raw / raw.mean()
    assert torch.allclose(w, expected, atol=1e-6)
    assert abs(float(w.mean()) - 1.0) < 1e-6
    # Image c's three obs share equal weight
    assert torch.allclose(w[2], w[3]) and torch.allclose(w[3], w[4])
    assert report["per_image_counts"]["c"] == 3
    assert report["effective_n"] > 0.0


def test_fit_prediction_aware_accepts_weights_tiny_n() -> None:
    torch.manual_seed(5)
    n_tr, n_sel = 12, 4
    in_dim = 16
    # Duplicate some image ids so weights are non-uniform
    ids_tr = [f"img_{i // 2:02d}" for i in range(n_tr)]
    sem_tr = torch.randn(n_tr, in_dim)
    w_g = torch.randn(in_dim, D) * 0.05
    y_g_tr = sem_tr @ w_g + 0.01 * torch.randn(n_tr, D)
    y_s_tr = y_g_tr.unsqueeze(1) * 0.1 + 0.01 * torch.randn(n_tr, 16, D)
    y_s_tr = y_s_tr - y_s_tr.mean(dim=1, keepdim=True)
    sem_sel = torch.randn(n_sel, in_dim)
    y_g_sel = sem_sel @ w_g + 0.01 * torch.randn(n_sel, D)
    y_s_sel = y_g_sel.unsqueeze(1) * 0.1 + 0.01 * torch.randn(n_sel, 16, D)
    y_s_sel = y_s_sel - y_s_sel.mean(dim=1, keepdim=True)
    pos = torch.randn(256, D)
    weights, _ = inverse_subject_image_weights(ids_tr)

    mapper, meta = GlobalToSpatialBaseMapper.fit_prediction_aware(
        pred_sem_train_oof=sem_tr,
        train_image_ids=ids_tr,
        y_l12_global_train=y_g_tr,
        y_l12_spatial4_train=y_s_tr,
        pred_sem_select=sem_sel,
        y_l12_global_select=y_g_sel,
        y_l12_spatial4_select=y_s_sel,
        train_position_mean=pos,
        alphas=(1.0, 10.0),
        n_oof_folds=2,
        seed=33,
        device="cpu",
        sample_weights=weights,
    )
    assert "best_global_alpha" in meta
    assert meta.get("effective_sample_size", 0) > 0
    g, s4 = mapper.predict_components(sem_sel[:2])
    assert g.shape == (2, D)
    assert s4.shape == (2, 16, D)


def test_end_to_end_synthetic_smoke() -> None:
    torch.manual_seed(3)
    b, t, d = 8, 12, 64
    head = UnifiedBaseDualHead(emb_dim=d, out_dim=d, num_heads=4, enable_appearance_head=True)
    tokens = torch.randn(b, t, d)
    p_clip, p_reg, p_app, p_vith = head(tokens)
    assert p_clip.shape == (b, d)
    assert p_reg.shape == (b, d)
    assert p_app is not None and p_app.shape == (b, d)
    assert p_vith is None

    y = torch.randn(b, d)
    clip_loss = ClipLoss(norm_kind="y", temperature=False, symmetric=False)
    reg_loss = CanonicalDINOLoss(
        lambda_contrastive=1.0, lambda_angular=1.0, lambda_regression=1.0
    )
    loss = clip_loss(p_clip, y) + 0.5 * reg_loss(p_reg, y)
    assert torch.isfinite(loss).item()
    loss.backward()
    assert head.pool.query.grad is not None

    ids = [f"id_{i}" for i in range(b)]
    perm = derange_by_image_id(ids, seed=20260705)
    assert len(perm) == b
    assert set(perm.tolist()) == set(range(b))
    assert all(ids[int(perm[i])] != ids[i] for i in range(b))

    # a > b everywhere -> paired bootstrap mean of (a-b) is positive with CI above 0
    a = np.full((3, 16), 0.8, dtype=np.float64) + 0.01 * np.random.default_rng(0).normal(size=(3, 16))
    b_mat = np.full((3, 16), 0.2, dtype=np.float64) + 0.01 * np.random.default_rng(1).normal(size=(3, 16))
    ci = stimulus_clustered_paired_bootstrap_ci(a, b_mat, n_draws=200, seed=11)
    assert ci["mean"] > 0.0
    assert ci["ci_low"] > 0.0
