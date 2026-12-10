import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from safetensors.numpy import save_file

from mindseye.inference import retrieval as r

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("score_ubm_retrieval_v2", ROOT / "scripts/score_ubm_retrieval_v2.py")
cli2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli2)


def test_dual_ridge_matches_primal_for_both_shapes():
    rng = np.random.default_rng(7)
    # D < N branch
    x = rng.normal(size=(40, 12))
    y = rng.normal(size=(40, 6)) + 5.0
    m_primal = r.fit_ridge(x, y)
    m_dual = r.fit_dual_ridge(x, y, alpha=1.0)
    np.testing.assert_allclose(m_dual["weights"], m_primal["weights"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(r.predict(m_dual, x), r.predict(m_primal, x), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(r.predict_centered(m_dual, x) + m_dual["intercept"], r.predict(m_primal, x), rtol=1e-10, atol=1e-10)

    # D > N branch compared against explicit primal closed form
    x_wide = rng.normal(size=(18, 50))
    y_wide = rng.normal(size=(18, 5)) + 3.0
    alpha = 25.0
    m_wide = r.fit_dual_ridge(x_wide, y_wide, alpha=alpha)
    z = (x_wide - x_wide.mean(0)) / x_wide.std(0)
    yc = y_wide - y_wide.mean(0)
    w_exact = np.linalg.solve(z.T @ z + alpha * np.eye(50), z.T @ yc)
    np.testing.assert_allclose(m_wide["weights"], w_exact, rtol=1e-10, atol=1e-10)


def test_select_alpha_cv_and_bank_two_way_and_gate_v2():
    rng = np.random.default_rng(42)
    n, d, k = 120, 40, 16
    signal = rng.normal(size=(n, k))
    w_true = rng.normal(size=(k, d))
    x = signal @ w_true + 4.0 * rng.normal(size=(n, d))
    y = signal + 10.0  # large constant offset
    blocks = np.repeat(np.arange(1, 13), 10)

    best_alpha, cv_scores = r.select_alpha_cv(x, y, blocks, alphas=(1.0, 100.0, 10000.0), n_folds=4)
    assert best_alpha in (100.0, 10000.0)
    assert cv_scores[best_alpha] > 0.70

    # Exact bank_two_way boundary checks
    np.testing.assert_allclose(r.bank_two_way([1, 5, 3], 5), [1.0, 0.0, 0.5])
    m = r.metrics_v2(np.array([1.0, 2.0, 5.0]), 5)
    assert m["bank_two_way"] == pytest.approx((1.0 + 0.75 + 0.0) / 3.0)

    # Paired bootstrap & gate_v2 pass/fail
    b = np.repeat([29, 30, 31, 32], 10)
    real_v = np.full(40, 0.65)
    shuf_v = np.full(40, 0.50)
    rand_v = np.full(40, 0.49)
    iv = {
        "real_minus_shuffled_two_way": r.paired_interval_values(real_v, shuf_v, b, 500, 0.95, 13),
        "real_minus_random_two_way": r.paired_interval_values(real_v, rand_v, b, 500, 0.95, 13),
    }
    scores = {
        "real": {"bank_two_way": 0.65},
        "shuffled": {"bank_two_way": 0.50},
        "random": {"bank_two_way": 0.49},
    }
    g = r.gate_v2("test", scores, iv, {"collapsed": False}, min_delta_two_way=0.05)
    assert g["stage2_passed"] is True
    assert all(g["checks"].values())

    # Fails if below threshold
    scores_low = {**scores, "real": {"bank_two_way": 0.52}}
    iv_low = {
        **iv,
        "real_minus_shuffled_two_way": r.paired_interval_values(np.full(40, 0.52), shuf_v, b, 500, 0.95, 13),
    }
    g_fail = r.gate_v2("test", scores_low, iv_low, {"collapsed": False}, min_delta_two_way=0.05)
    assert g_fail["stage2_passed"] is False
    assert g_fail["checks"]["delta_above_minimum"] is False


def test_score_ubm_retrieval_v2_e2e_lock_and_oneshot_claim(tmp_path, monkeypatch):
    rng = np.random.default_rng(13)
    # 32 runs x 4 trials = 128 trials, 150 bank images (disjoint across splits)
    n_runs, per_run = 32, 4
    n_trials = n_runs * per_run
    n_bank = 160
    image_ids = [f"n00000001_{i:05d}" for i in range(n_bank)]
    raw_bank = rng.normal(size=(n_bank, 768)).astype(np.float32) + 4.0  # strong shared mean cone

    channels = ["Fp1", "Fz", *r.PARIETO_OCCIPITAL_19]
    n_ch = len(channels)
    tokens = rng.normal(size=(n_trials, n_ch, 2, 768)).astype(np.float32)
    sample_ids = []
    rows = []
    for run in range(1, n_runs + 1):
        split = "train" if run <= 24 else ("val" if run <= 28 else "test")
        for t in range(per_run):
            idx = (run - 1) * per_run + t
            sid = f"sub-01_run{run:02d}_t{t:03d}"
            sample_ids.append(sid)
            # Inject strong visual signal into PO19 tokens only (and none into Fp1/Fz)
            tokens[idx, 2:, :, :] += 1.2 * (raw_bank[idx] - raw_bank.mean(0))[None, None, :]
            rows.append({
                "sample_id": sid,
                "subject_id": "sub-01",
                "global_run_id": run,
                "split": split,
                "image_id": image_ids[idx],
                "valid": True,
            })

    manifest = tmp_path / "trials.parquet"
    pd.DataFrame(rows).to_parquet(manifest, index=False)

    tokens_path = tmp_path / "tokens.safetensors"
    save_file(
        {"tokens": tokens.astype(np.float16)},
        str(tokens_path),
        metadata={"sample_ids": json.dumps(sample_ids), "channels": json.dumps(channels)},
    )

    bank_path = tmp_path / "bank.safetensors"
    save_file({"global": raw_bank}, str(bank_path), metadata={"image_ids": json.dumps(image_ids)})

    # Skip full 67k NOD release check on synthetic 160-image bank
    monkeypatch.setattr(cli2, "verify_bank", lambda header, iids, cfg: None)
    monkeypatch.setattr(r, "ALPHAS_V2", (10.0, 1000.0, 100000.0))

    out_dir = tmp_path / "stage2-v2"
    rc_val = cli2.main([
        "validate",
        "--manifest", str(manifest),
        "--tokens", str(tokens_path),
        "--bank", str(bank_path),
        "--out-dir", str(out_dir),
        "--representation", "po19_flat",
    ])
    assert rc_val == 0
    assert (out_dir / "validation" / "lock.json").exists()

    rc_test = cli2.main([
        "test",
        "--manifest", str(manifest),
        "--tokens", str(tokens_path),
        "--bank", str(bank_path),
        "--out-dir", str(out_dir),
        "--representation", "po19_flat",
    ])
    assert rc_test == 0
    gate = json.loads((out_dir / "test" / "gate.json").read_text())
    assert gate["stage2_passed"] is True
    assert gate["scores"]["real"]["bank_two_way"] > 0.90
    assert (out_dir / "test" / "claim.json").exists()

    # Refuses second test attempt once claimed
    with pytest.raises(FileExistsError):
        cli2.main([
            "test",
            "--manifest", str(manifest),
            "--tokens", str(tokens_path),
            "--bank", str(bank_path),
            "--out-dir", str(out_dir),
            "--representation", "po19_flat",
        ])
