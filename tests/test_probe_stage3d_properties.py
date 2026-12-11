from __future__ import annotations

from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image
import pytest
from safetensors.torch import save_file
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import probe_stage3d_properties as p


def test_shapes_and_no_16x16_or_saliency():
    assert p.SCALES == (2, 4, 8)
    assert all("16x16" not in k and "saliency" not in k.lower() for k in p.SHAPES)
    assert "saliency" not in json.dumps(list(p.SHAPES)).lower()
    assert "Not a saliency target" in p.RECIPE["edges"]


def test_image_properties_hand_checkable():
    # 1. Constant RGB raster: all variation, edge, spectral power, and asymmetry terms are zero.
    solid = np.full((32, 32, 3), [51, 102, 204], dtype=np.uint8)
    s = p.image_properties(solid)
    expected_luma = (0.299 * 51 + 0.587 * 102 + 0.114 * 204) / 255.0
    assert s["mean_luma"] == pytest.approx(expected_luma, abs=1e-12)
    assert s["mean_red"] == pytest.approx(51 / 255.0, abs=1e-12)
    assert s["mean_green"] == pytest.approx(102 / 255.0, abs=1e-12)
    assert s["mean_blue"] == pytest.approx(204 / 255.0, abs=1e-12)
    assert s["mean_chroma"] == pytest.approx((204 - 51) / 255.0, abs=1e-12)
    for zero_key in (
        "contrast_luma", "rgb_variation", "luma_total_variation", "edge_density",
        "power_low", "power_mid", "power_high", "luma_right_minus_left", "luma_bottom_minus_top",
    ):
        assert s[zero_key] == pytest.approx(0.0, abs=1e-12)
    for g in p.SCALES:
        np.testing.assert_allclose(s[f"luma_{g}x{g}"], expected_luma, atol=1e-12)
        np.testing.assert_allclose(s[f"gradient_xy_{g}x{g}"], 0.0, atol=1e-12)
        np.testing.assert_allclose(s[f"edge_density_{g}x{g}"], 0.0, atol=1e-12)
        np.testing.assert_allclose(s[f"edge_energy_{g}x{g}"], 0.0, atol=1e-12)
        np.testing.assert_allclose(s[f"orientation_{g}x{g}"], 0.0, atol=1e-12)

    # 2. Vertical step (left=0, right=255) on 32x32: exact edge density, TV, Parseval, and 0-deg normal.
    vstep = np.zeros((32, 32, 3), dtype=np.uint8)
    vstep[:, 16:, :] = 255
    vs = p.image_properties(vstep)
    assert vs["mean_luma"] == pytest.approx(0.5, abs=1e-12)
    assert vs["contrast_luma"] == pytest.approx(0.5, abs=1e-12)
    assert vs["luma_right_minus_left"] == pytest.approx(1.0, abs=1e-12)
    assert vs["luma_bottom_minus_top"] == pytest.approx(0.0, abs=1e-12)
    assert vs["edge_density"] == pytest.approx(1.0 / 32.0, abs=1e-12)
    assert vs["luma_total_variation"] == pytest.approx(0.5 / 32.0, abs=1e-12)
    assert vs["power_low"] + vs["power_mid"] + vs["power_high"] == pytest.approx(0.25, abs=1e-12)
    np.testing.assert_allclose(vs["luma_2x2"][..., 0], [[0.0, 1.0], [0.0, 1.0]], atol=1e-12)
    # Forward diff places the 1-px vertical boundary at column 15 (left half), normal along 0 deg (bin 0).
    ori_v = vs["orientation_2x2"]
    assert ori_v[:, 0, 0].mean() == pytest.approx(1.0 / 16.0, abs=1e-12)
    np.testing.assert_allclose(ori_v[:, 1, :], 0.0, atol=1e-12)
    np.testing.assert_allclose(ori_v[:, :, 1:], 0.0, atol=1e-12)

    # 3. Horizontal step (top=0, bottom=255): 90-deg normal (bin 2) only.
    hstep = np.zeros((32, 32, 3), dtype=np.uint8)
    hstep[16:, :, :] = 255
    hs = p.image_properties(hstep)
    assert hs["luma_right_minus_left"] == pytest.approx(0.0, abs=1e-12)
    assert hs["luma_bottom_minus_top"] == pytest.approx(1.0, abs=1e-12)
    ori_h = hs["orientation_2x2"]
    assert ori_h[0, :, 2].mean() == pytest.approx(1.0 / 16.0, abs=1e-12)
    np.testing.assert_allclose(ori_h[1, :, :], 0.0, atol=1e-12)
    np.testing.assert_allclose(ori_h[:, :, [0, 1, 3]], 0.0, atol=1e-12)

    # 4. Nyquist checkerboard: all variance lands in power_high.
    grid = (np.indices((32, 32)).sum(axis=0) % 2) * 255
    chk = p.image_properties(np.repeat(grid[:, :, None], 3, axis=2).astype(np.uint8))
    assert chk["power_low"] == pytest.approx(0.0, abs=1e-12)
    assert chk["power_mid"] == pytest.approx(0.0, abs=1e-12)
    assert chk["power_high"] == pytest.approx(0.25, abs=1e-12)

    # 5. Pure 1-cycle horizontal wave: all variance lands in power_low (radius 1/32 <= 1/16).
    xs = np.arange(32)
    wave = np.round(127.5 + 100.0 * np.cos(2.0 * np.pi * xs / 32.0)).astype(np.uint8)
    wave_rgb = np.broadcast_to(wave[None, :, None], (32, 32, 3)).copy()
    ws = p.image_properties(wave_rgb)
    assert ws["power_low"] > 0.07
    assert ws["power_mid"] < 1e-5
    assert ws["power_high"] < 1e-5
    assert ws["power_low"] + ws["power_mid"] + ws["power_high"] == pytest.approx(ws["contrast_luma"] ** 2, abs=1e-12)


def test_ridge_operator_and_controls_match_primal_exact():
    rng = np.random.default_rng(7)
    x_tr = rng.normal(size=(24, 37)).astype(np.float32)
    x_va = rng.normal(size=(12, 37)).astype(np.float32)
    x_tr[:, 5] = 3.0  # zero training variance column
    x_va[:, 5] = 3.0
    train_runs = np.repeat(np.arange(1, 5), 6)
    train_ids = np.arange(24)
    bank = rng.normal(size=(24, 15)) + np.linspace(-2.0, 2.0, 15)

    pred, mu_y, shuf = p.predict_controls(x_tr, x_va, bank, train_ids, train_runs, device="cpu")
    np.testing.assert_allclose(mu_y, bank[train_ids].mean(0), atol=1e-12)
    np.testing.assert_allclose(pred["train_mean"], np.broadcast_to(mu_y, pred["real"].shape), atol=1e-12)

    # Shuffled permutes strictly within each run with zero fixed points for unique ids.
    for run in np.unique(train_runs):
        m = train_runs == run
        assert sorted(shuf[m]) == sorted(train_ids[m])
        assert (shuf[m] != train_ids[m]).all()

    # Exact parity with retrieval.fit_dual_ridge for real, shuffled, and random.
    mu_x, sd_x = x_tr.mean(0, dtype=np.float64), x_tr.std(0, dtype=np.float64)
    ref_rand_tr = p.r.random_features(x_tr.shape, mu_x, sd_x, p.SEED, "train").astype(np.float32)
    ref_rand_va = p.r.random_features(x_va.shape, mu_x, sd_x, p.SEED, "val").astype(np.float32)
    np.testing.assert_array_equal(p.random_x(len(x_tr), mu_x, sd_x, "train"), ref_rand_tr)
    np.testing.assert_array_equal(p.random_x(len(x_va), mu_x, sd_x, "val"), ref_rand_va)

    cases = {
        "real": (x_tr, x_va, bank[train_ids]),
        "shuffled": (x_tr, x_va, bank[shuf]),
        "random": (ref_rand_tr, ref_rand_va, bank[train_ids]),
    }
    for mode, (tx, vx, ty) in cases.items():
        model = p.r.fit_dual_ridge(tx, ty, alpha=p.ALPHA)
        expected = p.r.predict_centered(model, vx) + model["intercept"]
        np.testing.assert_allclose(pred[mode], expected, rtol=1e-5, atol=1e-6)


def test_run_scores_hand_checkable_and_exact_bootstrap():
    # Two runs with unequal sizes (2 and 3 trials) so trial weighting is tested explicitly.
    blocks = np.array([25, 25, 26, 26, 26])
    target = np.array([0.0, 2.0, 1.0, 3.0, 5.0])[:, None]
    pred = np.array([0.2, 1.8, 1.5, 2.5, 4.5])[:, None]
    train_mean = np.array([[2.0]])

    sc = p.RunScores(blocks)
    m = sc.metrics(pred, target, train_mean)

    # Brute-force pooled formulas
    ref_r = np.corrcoef(pred[:, 0], target[:, 0])[0, 1]
    sse = np.sum((pred - target) ** 2)
    sst = np.sum((target - target.mean()) ** 2)
    base = np.sum((target - train_mean) ** 2)
    assert m["pearson_r"][0] == pytest.approx(ref_r, abs=1e-12)
    assert m["r2"][0] == pytest.approx(1.0 - sse / sst, abs=1e-12)
    assert m["nmse"][0] == pytest.approx(sse / base, abs=1e-12)

    # Exact 2^2 = 4 whole-run bootstrap draws: (25,25), (25,26), (26,25), (26,26)
    boot_nmse = []
    for draw in product([25, 26], repeat=2):
        idx = np.concatenate([np.flatnonzero(blocks == r_id) for r_id in draw])
        boot_nmse.append(np.sum((pred[idx] - target[idx]) ** 2) / np.sum((target[idx] - train_mean) ** 2))
    expected_ci = [p._number(v) for v in np.quantile(boot_nmse, [0.025, 0.975])]
    assert sc.interval(m["nmse"]) == expected_ci

    # Constant prediction (train_mean) on a 2x2 spatial grid: Pearson undefined, NMSE=1, layout_cos=0, agree=0.5.
    t2 = np.array([
        [[[-1.0], [1.0]], [[-1.0], [1.0]]],  # right > left, top == bottom
        [[[1.0], [-1.0]], [[1.0], [-1.0]]],  # left > right, top == bottom
        [[[-1.0], [-1.0]], [[1.0], [1.0]]],  # right == left, bottom > top
        [[[1.0], [1.0]], [[-1.0], [-1.0]]],  # right == left, top > bottom
        [[[-1.0], [1.0]], [[-1.0], [1.0]]],
    ])
    zeros = np.zeros_like(t2)
    mz = sc.metrics(zeros, t2, np.zeros((1, 2, 2, 1)), layout=True, directions=True)
    assert np.isnan(mz["pearson_r"][0])
    assert mz["nmse"][0] == pytest.approx(1.0, abs=1e-12)
    assert mz["layout_cos"][0] == pytest.approx(0.0, abs=1e-12)
    assert mz["right_left_agree"][0] == pytest.approx(0.5, abs=1e-12)
    assert mz["bottom_top_agree"][0] == pytest.approx(0.5, abs=1e-12)

    # Perfect prediction: layout_cos=1, right_left_agree=1, bottom_top_agree=1.
    mp = sc.metrics(t2, t2, np.zeros((1, 2, 2, 1)), layout=True, directions=True)
    assert mp["layout_cos"][0] == pytest.approx(1.0, abs=1e-12)
    assert mp["right_left_agree"][0] == pytest.approx(1.0, abs=1e-12)
    assert mp["bottom_top_agree"][0] == pytest.approx(1.0, abs=1e-12)


def test_global_only_signal_rejects_all_spatial_scales():
    """Global trial signal + fixed spatial template must NOT produce supported spatial scales."""
    rng = np.random.default_rng(101)
    n_val = 80
    blocks = np.repeat([25, 26, 27, 28], n_val // 4)
    total_dim = sum(int(np.prod(shape)) for shape in p.SHAPES.values())
    truth = np.zeros((n_val, total_dim), dtype=np.float64)
    mu = np.zeros(total_dim, dtype=np.float64)
    real = np.zeros_like(truth)
    shuffled = np.zeros_like(truth)
    random_pred = np.zeros_like(truth)

    g_sig = rng.normal(0.0, 0.3, size=n_val)
    start = 0
    for key, shape in p.SHAPES.items():
        size = int(np.prod(shape))
        sl = slice(start, start + size)
        if not shape:
            # Global property: real predicts g_sig well; controls predict noise.
            mu[sl] = 0.4
            truth[:, sl] = (0.4 + g_sig + rng.normal(0.0, 0.05, size=n_val))[:, None]
            real[:, sl] = (0.4 + 0.9 * g_sig)[:, None]
            shuffled[:, sl] = (0.4 + rng.normal(0.0, 0.05, size=n_val))[:, None]
            random_pred[:, sl] = (0.4 + rng.normal(0.0, 0.05, size=n_val))[:, None]
        else:
            g, _, c = shape
            # Strong fixed top-to-bottom spatial template (sky/ground bias)
            template = np.linspace(0.8, 0.2, g)[:, None, None] * np.ones((g, g, c))
            mu[sl] = template.ravel()
            # Trial truth = template + global broadcast + unpredictable zero-mean spatial residual
            spatial_noise = p.without_spatial_mean(rng.normal(0.0, 0.25, size=(n_val, g, g, c)))
            broadcast = g_sig[:, None, None, None] * np.ones((1, g, g, c))
            truth[:, sl] = (template[None] + broadcast + spatial_noise).reshape(n_val, -1)
            # Real model predicts ONLY the fixed template + global broadcast (zero spatial specificity!)
            real[:, sl] = (template[None] + 0.9 * broadcast).reshape(n_val, -1)
            shuffled[:, sl] = (template[None] + rng.normal(0.0, 0.02, size=(n_val, g, g, c))).reshape(n_val, -1)
            random_pred[:, sl] = (template[None] + rng.normal(0.0, 0.02, size=(n_val, g, g, c))).reshape(n_val, -1)
        start += size

    pred = {
        "real": real,
        "shuffled": shuffled,
        "random": random_pred,
        "train_mean": np.broadcast_to(mu, real.shape),
    }
    report = p.assess(pred, truth, mu, blocks)

    # Global properties pass cleanly.
    assert set(report["supported_global"]) == set(p.GLOBAL)
    # Every spatial family must report ZERO supported scales!
    assert all(scales == [] for scales in report["supported_scales"].values())

    # Verify why: raw has high correlation & no_global is template-inflated, while residual collapses!
    luma4 = report["properties"]["luma_4x4"]
    assert luma4["views"]["raw"]["pooled"]["real"]["pearson_r"] > 0.5
    assert luma4["views"]["no_global"]["pooled"]["real"]["layout_cos"] > 0.5
    assert luma4["views"]["no_global"]["pooled"]["train_mean"]["layout_cos"] > 0.5
    assert luma4["views"]["residual"]["pooled"]["real"]["layout_cos"] == 0.0
    assert luma4["views"]["residual"]["pooled"]["real"]["pearson_r"] is None
    assert luma4["views"]["residual"]["pooled"]["real"]["nmse"] == 1.0
    assert luma4["evidence"]["residual"]["supported"] is False
    assert luma4["evidence"]["within_parent"]["supported"] is False


def test_spatial_null_end_to_end_ridge_has_no_supported_properties():
    """Pure-noise EEG with structured targets + spatial template must support nothing."""
    rng = np.random.default_rng(202)
    n_tr, n_va, d = 192, 64, 48
    train_runs = np.repeat(np.arange(1, 25), 8)
    val_runs = np.repeat(np.arange(25, 29), 16)
    x_tr = rng.normal(size=(n_tr, d)).astype(np.float32)
    x_va = rng.normal(size=(n_va, d)).astype(np.float32)

    total_dim = sum(int(np.prod(shape)) for shape in p.SHAPES.values())
    bank = rng.normal(size=(n_tr + n_va, total_dim))
    # Add strong fixed spatial template so a broken metric would falsely trigger.
    bank += np.linspace(-1.0, 1.0, total_dim)[None, :]

    pred, mu, _ = p.predict_controls(x_tr, x_va, bank, np.arange(n_tr), train_runs, device="cpu")
    report = p.assess(pred, bank[n_tr:], mu, val_runs)
    assert report["supported_global"] == []
    assert all(scales == [] for scales in report["supported_scales"].values())


def test_scale_selective_2x2_does_not_leak_support_to_4x4_or_8x8():
    """Coarse 2x2 signal tiled to 4x4/8x8 supports ONLY scale 2, not 4 or 8."""
    rng = np.random.default_rng(303)
    n_val = 80
    blocks = np.repeat([25, 26, 27, 28], n_val // 4)
    sc = p.RunScores(blocks)

    q2 = p.without_spatial_mean(rng.normal(0.0, 0.5, size=(n_val, 2, 2, 1)))
    # Upsample 2x2 quadrants to 4x4 and 8x8 cleanly.
    q4_coarse = np.repeat(np.repeat(q2, 2, axis=1), 2, axis=2)
    q8_coarse = np.repeat(np.repeat(q2, 4, axis=1), 4, axis=2)

    # Fine within-parent structure exists in truth, but EEG prediction only captures 2x2 coarse layout.
    fine4 = p.without_spatial_mean(rng.normal(0.0, 0.3, size=(n_val, 4, 4, 1)), within_parent=True)
    fine8 = p.without_spatial_mean(rng.normal(0.0, 0.3, size=(n_val, 8, 8, 1)), within_parent=True)

    for g, truth, real_pred in (
        (2, q2, 0.8 * q2),
        (4, q4_coarse + fine4, 0.8 * q4_coarse),
        (8, q8_coarse + fine8, 0.8 * q8_coarse),
    ):
        mu = np.zeros((1, g, g, 1))
        pred = {
            "real": real_pred,
            "shuffled": rng.normal(0.0, 0.05, size=truth.shape),
            "random": rng.normal(0.0, 0.05, size=truth.shape),
            "train_mean": np.zeros_like(truth),
        }
        res = p.assess_property(sc, pred, truth, mu)
        if g == 2:
            assert res["evidence"]["residual"]["supported"] is True
        else:
            # Residual sees the coarse 2x2 signal, but within_parent rejects claiming finer scale!
            assert res["evidence"]["residual"]["supported"] is True
            assert res["evidence"]["within_parent"]["supported"] is False

    # Now add predictable 4x4 within-parent signal -> scale 4 must become supported!
    mu4 = np.zeros((1, 4, 4, 1))
    pred4_good = {
        "real": 0.8 * q4_coarse + 0.8 * fine4,
        "shuffled": rng.normal(0.0, 0.05, size=(n_val, 4, 4, 1)),
        "random": rng.normal(0.0, 0.05, size=(n_val, 4, 4, 1)),
        "train_mean": np.zeros((n_val, 4, 4, 1)),
    }
    res4_good = p.assess_property(sc, pred4_good, q4_coarse + fine4, mu4)
    assert res4_good["evidence"]["residual"]["supported"] is True
    assert res4_good["evidence"]["within_parent"]["supported"] is True


def test_wrong_order_is_seeded_derangement_and_respects_parents():
    for g in p.SCALES:
        perm = p.wrong_order(g, False)
        assert sorted(perm.tolist()) == list(range(g * g))
        assert np.all(perm != np.arange(g * g))
        if g > 2:
            perm_p = p.wrong_order(g, True)
            assert sorted(perm_p.tolist()) == list(range(g * g))
            assert np.all(perm_p != np.arange(g * g))
            # Every cell stays inside its 2x2 parent block.
            for idx, dest in enumerate(perm_p):
                r0, c0 = divmod(idx, g)
                r1, c1 = divmod(int(dest), g)
                assert (r0 // 2, c0 // 2) == (r1 // 2, c1 // 2)


def test_end_to_end_run_verifies_hashes_reproduces_and_isolates_test(tmp_path, monkeypatch):
    rng = np.random.default_rng(17)
    rows = []
    for run in range(1, 33):
        split = "train" if run <= 24 else "val" if run <= 28 else "test"
        n_trials = 3 if split == "val" else 2
        for j in range(n_trials):
            sid = f"sub-01_r{run:02d}_t{j:02d}"
            rows.append(dict(
                sample_id=sid, subject_id="sub-01", split=split, valid=True,
                global_run_id=run, image_id=f"img_{run:02d}_{j:02d}",
            ))
    frame = pd.DataFrame(rows)
    manifest = tmp_path / "trials.parquet"
    frame.sample(frac=1, random_state=3).to_parquet(manifest, index=False)

    # Shuffled token order, FP16, PO19 + distractor channel filled with NaN, test rows filled with NaN.
    tok_rows = frame.sample(frac=1, random_state=5).reset_index(drop=True)
    channels = ["Fp1", *reversed(p.r.PARIETO_OCCIPITAL_19)]
    tokens = rng.normal(size=(len(tok_rows), len(channels), 2, 768)).astype(np.float16)
    tokens[:, 0] = np.nan  # non-PO19 channel must never be read
    tokens[tok_rows.split.eq("test").to_numpy()] = np.nan  # test rows must never be read
    tokens_path = tmp_path / "sub01_tokens.safetensors"
    save_file(
        {"tokens": torch.from_numpy(tokens)},
        tokens_path,
        metadata={"sample_ids": json.dumps(tok_rows.sample_id.tolist()), "channels": json.dumps(channels)},
    )

    # Create JPEGs ONLY for train + val (no test JPEGs exist on disk!).
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    for ident in frame.loc[frame.split.isin(["train", "val"]), "image_id"].unique():
        arr = rng.integers(0, 256, size=(24, 32, 3), dtype=np.uint8)
        Image.fromarray(arr).save(img_dir / f"{ident}.JPEG")

    # Hash mismatch must fail before reading any tensors or images.
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        p.run(manifest, tokens_path, img_dir, tmp_path / "bad_out", device="cpu")

    # Point VERIFIED at the fixture hashes and verify full deterministic end-to-end execution.
    monkeypatch.setattr(p, "VERIFIED", {
        "manifest": p.sha256_file(manifest),
        "tokens": p.sha256_file(tokens_path),
    })
    out1 = p.run(manifest, tokens_path, img_dir, tmp_path / "out1", device="cpu")
    out2 = p.run(manifest, tokens_path, img_dir, tmp_path / "out2", device="cpu")
    raw1, raw2 = out1.read_text(), out2.read_text()
    assert raw1 == raw2
    assert "\n" not in raw1.strip()  # single-line compact JSON

    data = json.loads(raw1)
    assert data["schema"] == 1
    assert data["split_counts"] == {
        "train": {"trials": 48, "unique_images": 48},
        "val": {"trials": 12, "unique_images": 12},
    }
    assert set(data["run_counts"]) == {str(i) for i in range(1, 29)}
    assert set(data["properties"]) == set(p.SHAPES)
    # Per-run diagnostics exist for validation runs 25..28 only.
    sample_spatial = data["properties"]["luma_4x4"]["views"]["residual"]
    assert set(sample_spatial["by_run"]) == {"25", "26", "27", "28"}
    assert set(sample_spatial["pooled"]) == {"real", "shuffled", "random", "train_mean", "wrong_layout"}
    assert "right_left_agree" in sample_spatial["pooled"]["real"]
    assert "bottom_top_agree" in sample_spatial["pooled"]["real"]
    assert "right_left_gain" in sample_spatial["paired"]["wrong_layout"]
    assert "bottom_top_gain" in sample_spatial["paired"]["wrong_layout"]
