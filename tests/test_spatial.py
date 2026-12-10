import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from mindseye.inference import spatial as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("run_ubm_stage3_spatial", ROOT / "scripts/run_ubm_stage3_spatial.py")
cli3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli3)


def test_spatial_dual_ridge_matches_primal_exact():
    rng = np.random.default_rng(13)
    x_tr = rng.normal(size=(24, 40))
    x_ev = rng.normal(size=(6, 40))
    y_tr = torch.from_numpy(rng.normal(size=(24, 8, 4, 4)).astype(np.float32) + 2.5)
    alpha = 50.0

    model = sp.fit_spatial_dual_ridge(x_tr, y_tr, alpha=alpha, device="cpu")
    pred_dual = sp.predict_spatial_dual(model, x_ev, y_tr, gain=1.0, device="cpu").numpy()

    # Compare against explicit primal ridge solve
    mu_x, sd_x = x_tr.mean(0), x_tr.std(0)
    z_tr = (x_tr - mu_x) / sd_x
    z_ev = (x_ev - mu_x) / sd_x
    y_flat = y_tr.numpy().reshape(24, -1).astype(np.float64)
    mu_y = y_flat.mean(0)
    w = np.linalg.solve(z_tr.T @ z_tr + alpha * np.eye(40), z_tr.T @ (y_flat - mu_y))
    pred_primal = (z_ev @ w + mu_y).reshape(6, 8, 4, 4)

    np.testing.assert_allclose(pred_dual, pred_primal, rtol=1e-4, atol=1e-4)


def test_latent_metrics_and_spatial_specificity():
    torch.manual_seed(7)
    train_mean = torch.full((16, 4, 4), 1.5)
    target = train_mean.unsqueeze(0) + torch.randn(5, 16, 4, 4)

    # Perfect prediction
    m_perf = sp.latent_metrics_batch(target, target, train_mean)
    np.testing.assert_allclose(m_perf["patch_centered_cos"], 1.0, atol=1e-5)
    np.testing.assert_allclose(m_perf["patch_raw_cos"], 1.0, atol=1e-5)
    np.testing.assert_allclose(m_perf["normalized_mse"], 0.0, atol=1e-6)
    assert float(m_perf["spatial_specificity"].mean()) > 0.8

    # Constant train_mean baseline
    mean_pred = train_mean.unsqueeze(0).expand_as(target)
    m_mean = sp.latent_metrics_batch(mean_pred, target, train_mean)
    np.testing.assert_allclose(m_mean["patch_centered_cos"], 0.0, atol=1e-6)
    np.testing.assert_allclose(m_mean["normalized_mse"], 1.0, atol=1e-5)
    np.testing.assert_allclose(m_mean["spatial_specificity"], 0.0, atol=1e-6)

    # Spatially flat broadcast (same vector tiled across H,W) must have ~0 spatial specificity
    global_delta = (target - train_mean.unsqueeze(0)).mean(dim=(-2, -1), keepdim=True)
    tiled = train_mean.unsqueeze(0) + global_delta.expand_as(target)
    m_tiled = sp.latent_metrics_batch(tiled, target, train_mean)
    np.testing.assert_allclose(m_tiled["spatial_specificity"], 0.0, atol=1e-5)


def test_pixel_metrics_and_ssim():
    torch.manual_seed(3)
    # Create smooth spatial gradients so 3x3 luminance varies cleanly
    y = torch.linspace(0.0, 1.0, 64).view(1, 1, 64, 1).expand(4, 3, 64, 64)
    x = torch.linspace(0.0, 1.0, 64).view(1, 1, 1, 64).expand(4, 3, 64, 64)
    target = (0.5 * x + 0.5 * y).clamp(0.0, 1.0)

    m_same = sp.pixel_metrics_batch(target, target)
    np.testing.assert_allclose(m_same["ssim"], 1.0, atol=1e-5)
    np.testing.assert_allclose(m_same["pixel_mae"], 0.0, atol=1e-6)
    np.testing.assert_allclose(m_same["pixel_pearson_r"], 1.0, atol=1e-5)
    np.testing.assert_allclose(m_same["luma_global_mae"], 0.0, atol=1e-6)
    np.testing.assert_allclose(m_same["luma_3x3_mae"], 0.0, atol=1e-6)
    np.testing.assert_allclose(m_same["luma_3x3_corr"], 1.0, atol=1e-5)

    inverted = 1.0 - target
    m_inv = sp.pixel_metrics_batch(inverted, target)
    assert float(m_inv["ssim"].mean()) < 0.5
    assert float(m_inv["pixel_pearson_r"].mean()) < -0.9
    assert float(m_inv["luma_3x3_corr"].mean()) < -0.9


def test_select_spatial_alpha_cv_and_gate_stage3():
    rng = np.random.default_rng(19)
    n, d = 60, 30
    latent = rng.normal(size=(n, 10))
    w_x = rng.normal(size=(10, d))
    w_y = rng.normal(size=(10, 8 * 4 * 4))
    x = latent @ w_x + 2.0 * rng.normal(size=(n, d))
    y = torch.from_numpy((latent @ w_y + 3.0).reshape(n, 8, 4, 4).astype(np.float32))
    blocks = np.repeat(np.arange(1, 7), 10)

    best_alpha, summary = sp.select_spatial_alpha_cv(
        x, y, blocks, alphas=(1.0, 100.0, 10000.0), n_folds=3, device="cpu", select_by="normalized_mse"
    )
    assert best_alpha in (1.0, 100.0, 10000.0)
    assert summary[f"{best_alpha:g}"]["normalized_mse"] < 1.0
    assert summary[f"{best_alpha:g}"]["patch_centered_cos"] > 0.2

    # Gate pass & fail
    blocks_ev = np.repeat([29, 30, 31, 32], 10)
    per_mode = {
        "real": {
            "patch_centered_cos": np.full(40, 0.12),
            "patch_raw_cos": np.full(40, 0.55),
            "spatial_specificity": np.full(40, 0.04),
            "normalized_mse": np.full(40, 0.96),
            "ssim": np.full(40, 0.35),
            "pixel_mae": np.full(40, 0.20),
            "pixel_pearson_r": np.full(40, 0.22),
            "luma_global_mae": np.full(40, 0.10),
            "luma_3x3_mae": np.full(40, 0.12),
            "luma_3x3_corr": np.full(40, 0.30),
        },
        "shuffled": {
            "patch_centered_cos": np.full(40, 0.0),
            "patch_raw_cos": np.full(40, 0.45),
            "spatial_specificity": np.full(40, 0.0),
            "normalized_mse": np.full(40, 1.02),
            "ssim": np.full(40, 0.28),
            "pixel_mae": np.full(40, 0.24),
            "pixel_pearson_r": np.full(40, 0.0),
            "luma_global_mae": np.full(40, 0.15),
            "luma_3x3_mae": np.full(40, 0.16),
            "luma_3x3_corr": np.full(40, 0.0),
        },
        "random": {
            "patch_centered_cos": np.full(40, 0.0),
            "patch_raw_cos": np.full(40, 0.46),
            "spatial_specificity": np.full(40, 0.0),
            "normalized_mse": np.full(40, 1.01),
            "ssim": np.full(40, 0.29),
            "pixel_mae": np.full(40, 0.23),
            "pixel_pearson_r": np.full(40, 0.01),
            "luma_global_mae": np.full(40, 0.14),
            "luma_3x3_mae": np.full(40, 0.15),
            "luma_3x3_corr": np.full(40, 0.01),
        },
        "train_mean": {
            "patch_centered_cos": np.full(40, 0.0),
            "patch_raw_cos": np.full(40, 0.48),
            "spatial_specificity": np.full(40, 0.0),
            "normalized_mse": np.full(40, 1.0),
            "ssim": np.full(40, 0.30),
            "pixel_mae": np.full(40, 0.22),
            "pixel_pearson_r": np.full(40, 0.05),
            "luma_global_mae": np.full(40, 0.13),
            "luma_3x3_mae": np.full(40, 0.14),
            "luma_3x3_corr": np.full(40, 0.05),
        },
    }
    iv = sp.summarize_paired_controls(per_mode, blocks_ev, iterations=500, confidence=0.95, seed=13)
    summary_m = {m: {k: float(v.mean()) for k, v in d.items()} for m, d in per_mode.items()}
    g = sp.gate_stage3("test", summary_m, iv, {"collapsed": False}, real_clipped_fraction=0.01)
    assert g["stage3_passed"] is True

    # Must fail if normalized_mse >= 1.0
    summary_bad = {**summary_m, "real": {**summary_m["real"], "normalized_mse": 1.01}}
    g_bad = sp.gate_stage3("test", summary_bad, iv, {"collapsed": False}, real_clipped_fraction=0.01)
    assert g_bad["stage3_passed"] is False
    assert g_bad["checks"]["latent_nmse_below_mean"] is False
