"""Stage 3: exact dual spatial ridge readout and latent/pixel reconstruction metrics."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from mindseye.generation.luminance import luminance_grid
from mindseye.inference.retrieval import paired_interval_values, pairwise_two_way

SPATIAL_ALPHAS = (1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6, 3e6, 1e7)


def _gaussian_window(window_size: int = 11, sigma: float = 1.5, channels: int = 3, device=None, dtype=torch.float32):
    coords = torch.arange(window_size, device=device, dtype=dtype) - (window_size - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    kernel_2d = (g[:, None] @ g[None, :]).expand(channels, 1, window_size, window_size).contiguous()
    return kernel_2d


def ssim_batch(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Per-image Gaussian SSIM for RGB tensors [B, 3, H, W] in [0, 1]."""
    if pred.shape != target.shape or pred.ndim != 4 or pred.shape[1] != 3:
        raise ValueError(f"Expected matching [B, 3, H, W] tensors, got {tuple(pred.shape)} vs {tuple(target.shape)}")
    pred = pred.float()
    target = target.float()
    c = pred.shape[1]
    win = _gaussian_window(window_size, sigma, c, device=pred.device, dtype=pred.dtype)
    pad = window_size // 2
    mu1 = F.conv2d(pred, win, padding=pad, groups=c)
    mu2 = F.conv2d(target, win, padding=pad, groups=c)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = (F.conv2d(pred * pred, win, padding=pad, groups=c) - mu1_sq).clamp(min=0.0)
    sigma2_sq = (F.conv2d(target * target, win, padding=pad, groups=c) - mu2_sq).clamp(min=0.0)
    sigma12 = F.conv2d(pred * target, win, padding=pad, groups=c) - mu1_mu2
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return ssim_map.mean(dim=(1, 2, 3))


def pixel_metrics_batch(pred: torch.Tensor, target: torch.Tensor) -> dict[str, np.ndarray]:
    """Per-image pixel & spatial luminance metrics for [B, 3, H, W] in [0, 1]."""
    if pred.shape != target.shape or pred.ndim != 4 or pred.shape[1] != 3:
        raise ValueError(f"Expected matching [B, 3, H, W] tensors, got {tuple(pred.shape)} vs {tuple(target.shape)}")
    p = pred.float().clamp(0.0, 1.0)
    t = target.float().clamp(0.0, 1.0)
    ssim = ssim_batch(p, t)
    mae = (p - t).abs().mean(dim=(1, 2, 3))

    pf = p.reshape(len(p), -1)
    tf = t.reshape(len(t), -1)
    pf_c = pf - pf.mean(dim=1, keepdim=True)
    tf_c = tf - tf.mean(dim=1, keepdim=True)
    denom = (pf_c.norm(dim=1) * tf_c.norm(dim=1)).clamp(min=1e-12)
    pix_r = (pf_c * tf_c).sum(dim=1) / denom

    lg_p = luminance_grid(p, grid=3)
    lg_t = luminance_grid(t, grid=3)
    luma_global_mae = (lg_p[:, 0] - lg_t[:, 0]).abs()
    luma_3x3_mae = (lg_p[:, 1:] - lg_t[:, 1:]).abs().mean(dim=1)
    lp_c = lg_p[:, 1:] - lg_p[:, 1:].mean(dim=1, keepdim=True)
    lt_c = lg_t[:, 1:] - lg_t[:, 1:].mean(dim=1, keepdim=True)
    l_denom = (lp_c.norm(dim=1) * lt_c.norm(dim=1)).clamp(min=1e-12)
    luma_3x3_corr = (lp_c * lt_c).sum(dim=1) / l_denom

    return {
        "ssim": ssim.cpu().numpy().astype(np.float64),
        "pixel_mae": mae.cpu().numpy().astype(np.float64),
        "pixel_pearson_r": pix_r.cpu().numpy().astype(np.float64),
        "luma_global_mae": luma_global_mae.cpu().numpy().astype(np.float64),
        "luma_3x3_mae": luma_3x3_mae.cpu().numpy().astype(np.float64),
        "luma_3x3_corr": luma_3x3_corr.cpu().numpy().astype(np.float64),
    }


def latent_metrics_batch(
    pred: torch.Tensor,
    target: torch.Tensor,
    train_mean: torch.Tensor,
) -> dict[str, np.ndarray]:
    """Per-trial decoder-native spatial latent metrics for [B, C, H, W]."""
    if pred.shape != target.shape or pred.ndim != 4 or train_mean.shape != pred.shape[1:]:
        raise ValueError(
            f"Expected [B, C, H, W] pred/target and [C, H, W] mean, got "
            f"{tuple(pred.shape)}, {tuple(target.shape)}, {tuple(train_mean.shape)}"
        )
    p = pred.float()
    t = target.float()
    mu = train_mean.float().unsqueeze(0)
    b, c, h, w = p.shape
    n_pos = h * w

    # Flatten spatial positions: [B, C, N_pos] -> [B, N_pos, C]
    pf = p.reshape(b, c, n_pos).transpose(1, 2)
    tf = t.reshape(b, c, n_pos).transpose(1, 2)
    pc = (p - mu).reshape(b, c, n_pos).transpose(1, 2)
    tc = (t - mu).reshape(b, c, n_pos).transpose(1, 2)

    # Per-position raw cosine
    raw_cos = F.cosine_similarity(pf, tf, dim=-1, eps=1e-12).mean(dim=1)

    # Per-position centered cosine (zero when pred == train_mean)
    pc_norm = pc.norm(dim=-1, keepdim=True)
    tc_norm = tc.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    pc_unit = torch.where(pc_norm > 1e-12, pc / pc_norm.clamp(min=1e-12), torch.zeros_like(pc))
    tc_unit = tc / tc_norm
    cen_cos = (pc_unit * tc_unit).sum(dim=-1).mean(dim=1)

    # Spatial specificity: same-patch cosine minus mean off-diagonal patch cosine
    # S[b, i, j] = cos(pc_unit[b, i], tc_unit[b, j])
    sim = torch.bmm(pc_unit, tc_unit.transpose(1, 2))  # [B, 256, 256]
    diag_mean = sim.diagonal(dim1=1, dim2=2).mean(dim=1)
    offdiag_mean = (sim.sum(dim=(1, 2)) - sim.diagonal(dim1=1, dim2=2).sum(dim=1)) / (n_pos * (n_pos - 1))
    spatial_spec = diag_mean - offdiag_mean

    # Normalized MSE relative to train_mean baseline (<1.0 beats train_mean)
    err_sq = (p - t).pow(2).sum(dim=(1, 2, 3))
    base_sq = (t - mu).pow(2).sum(dim=(1, 2, 3)).clamp(min=1e-12)
    nmse = err_sq / base_sq

    return {
        "patch_centered_cos": cen_cos.cpu().numpy().astype(np.float64),
        "patch_raw_cos": raw_cos.cpu().numpy().astype(np.float64),
        "spatial_specificity": spatial_spec.cpu().numpy().astype(np.float64),
        "normalized_mse": nmse.cpu().numpy().astype(np.float64),
    }


def latent_collapse_diagnostics(pred: torch.Tensor, train_mean: torch.Tensor) -> dict:
    """Check whether predicted spatial grids are finite and non-collapsed across trials."""
    p = pred.float()
    if not torch.isfinite(p).all():
        return {"finite": False, "collapsed": True}
    delta = (p - train_mean.float().unsqueeze(0)).reshape(len(p), -1)
    norms = delta.norm(dim=1)
    zero_delta = int((norms <= 1e-12).sum().item())
    unit = delta / norms.clamp(min=1e-12).unsqueeze(1)
    n = len(p)
    mean_pair_cos = (
        float(((unit.sum(0) @ unit.sum(0) - n) / (n * (n - 1))).item())
        if n > 1 and zero_delta == 0
        else 1.0
    )
    delta_rms = float(delta.pow(2).mean().sqrt().item())
    return {
        "finite": True,
        "zero_delta_predictions": zero_delta,
        "delta_rms": delta_rms,
        "mean_pair_cosine": mean_pair_cos,
        "collapsed": bool(zero_delta > 0 or delta_rms <= 1e-6 or mean_pair_cos >= 0.99),
    }


def select_spatial_alpha_cv(
    x_tr: np.ndarray,
    y_tr: torch.Tensor,
    blocks_tr: np.ndarray,
    alphas: tuple[float, ...] = SPATIAL_ALPHAS,
    n_folds: int = 6,
    device: str = "cpu",
    select_by: str = "normalized_mse",
) -> tuple[float, dict[str, dict[str, float]]]:
    """Select spatial ridge alpha strictly inside train via contiguous run-grouped CV.

    Args:
        x_tr: [N, D] training features.
        y_tr: [N, C, H, W] training RAE spatial grids.
        blocks_tr: [N] training run IDs.
        select_by: "normalized_mse" (minimize MSE relative to train_mean) or
            "patch_centered_cos" (maximize per-position centered cosine).
    """
    dev = torch.device(device)
    x = np.asarray(x_tr, dtype=np.float64)
    mean = x.mean(0, keepdims=True)
    scale = x.std(0, keepdims=True)
    scale[scale == 0] = 1.0
    z = torch.from_numpy(((x - mean) / scale).astype(np.float32)).to(dev)
    kern_full = (z @ z.T).to(torch.float64)
    del z

    y_cpu = y_tr.float()
    n, c, h, w = y_cpu.shape
    y_flat = y_cpu.reshape(n, -1).to(dev)

    unique_runs = np.sort(np.unique(blocks_tr))
    if len(unique_runs) < 2:
        raise ValueError("need >=2 run blocks for grouped CV")
    folds = np.array_split(unique_runs, min(int(n_folds), len(unique_runs)))

    acc = {float(a): {"patch_centered_cos": [], "normalized_mse": [], "spatial_specificity": []} for a in alphas}
    for val_runs in folds:
        m_val = np.isin(blocks_tr, val_runs)
        idx_in = torch.from_numpy(np.flatnonzero(~m_val)).to(dev)
        idx_out = torch.from_numpy(np.flatnonzero(m_val)).to(dev)

        k_in = kern_full.index_select(0, idx_in).index_select(1, idx_in)
        k_out = kern_full.index_select(0, idx_out).index_select(1, idx_in)
        eigvals, q = torch.linalg.eigh(k_in)
        eigvals = eigvals.clamp(min=0.0)

        y_in = y_flat.index_select(0, idx_in)
        mu_in = y_in.mean(0, keepdim=True)
        y_in_c = y_in - mu_in
        y_out = y_flat.index_select(0, idx_out).reshape(-1, c, h, w)
        mu_in_grid = mu_in.reshape(c, h, w)

        q_f = q.float()
        qty = q_f.T @ y_in_c  # [N_in, 196608]
        kout_q = (k_out @ q).float()  # [N_out, N_in]
        for a in alphas:
            inv = (1.0 / (eigvals + float(a))).float()
            pred_c = (kout_q * inv) @ qty
            pred = (pred_c + mu_in).reshape(-1, c, h, w)
            lm = latent_metrics_batch(pred, y_out, mu_in_grid)
            acc[float(a)]["patch_centered_cos"].append(float(lm["patch_centered_cos"].mean()))
            acc[float(a)]["normalized_mse"].append(float(lm["normalized_mse"].mean()))
            acc[float(a)]["spatial_specificity"].append(float(lm["spatial_specificity"].mean()))

    summary = {
        f"{a:g}": {k: float(np.mean(v)) for k, v in d.items()}
        for a, d in acc.items()
    }
    if select_by == "normalized_mse":
        best_alpha = min(alphas, key=lambda a: summary[f"{float(a):g}"]["normalized_mse"])
    elif select_by == "patch_centered_cos":
        best_alpha = max(alphas, key=lambda a: summary[f"{float(a):g}"]["patch_centered_cos"])
    else:
        raise ValueError(f"unsupported select_by: {select_by}")
    return float(best_alpha), summary


def fit_spatial_dual_ridge(
    x_tr: np.ndarray,
    y_tr: torch.Tensor,
    alpha: float,
    device: str = "cpu",
) -> dict[str, torch.Tensor]:
    """Fit exact dual spatial ridge operator for X_tr [N, D] -> Y_tr [N, C, H, W].

    Stores the exact FP64 regularized kernel inverse inv_k = (Z_tr Z_tr^T + alpha I)^{-1}
    instead of a huge [N, 196608] coefficient matrix, preventing float underflow when
    alpha is large (~1e5-1e6) and keeping checkpoints compact.
    """
    dev = torch.device(device)
    x = np.asarray(x_tr, dtype=np.float64)
    if x.ndim != 2 or len(x) != len(y_tr) or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("expected aligned finite training features and spatial targets")
    alpha = float(alpha)
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be positive and finite")

    mean = x.mean(0)
    scale = x.std(0)
    scale[scale == 0] = 1.0
    z_np = ((x - mean) / scale).astype(np.float32)
    z = torch.from_numpy(z_np).to(dev)
    kern = (z @ z.T).to(torch.float64)
    kern.diagonal().add_(alpha)

    y = y_tr.float()
    if not torch.isfinite(y).all():
        raise ValueError("nonfinite spatial targets")
    mu_y = y.mean(0)  # [C, H, W]

    eigvals, q = torch.linalg.eigh(kern)
    inv_k = (q * (1.0 / eigvals.clamp(min=1e-12))) @ q.T  # [N, N] FP64

    return {
        "mean": torch.from_numpy(mean.astype(np.float64)),
        "scale": torch.from_numpy(scale.astype(np.float64)),
        "z_train": torch.from_numpy(z_np),
        "inv_k": inv_k.cpu(),
        "train_mean": mu_y.cpu(),
        "alpha": torch.tensor([alpha], dtype=torch.float64),
    }


def predict_spatial_dual(
    model: dict[str, torch.Tensor],
    x_eval: np.ndarray,
    y_tr: torch.Tensor,
    *,
    gain: float = 1.0,
    device: str = "cpu",
) -> torch.Tensor:
    """Predict decoder-native spatial grids [B, C, H, W] from unseen EEG features."""
    dev = torch.device(device)
    x = np.asarray(x_eval, dtype=np.float64)
    mean = model["mean"].numpy()
    scale = model["scale"].numpy()
    z_eval = torch.from_numpy(((x - mean) / scale).astype(np.float32)).to(dev)
    z_tr = model["z_train"].to(dev, dtype=torch.float32)
    inv_k = model["inv_k"].to(dev, dtype=torch.float64)
    mu_y = model["train_mean"].to(dev, dtype=torch.float32)

    k_eval = (z_eval @ z_tr.T).to(torch.float64)  # [B, N_tr]
    weights = (k_eval @ inv_k).float()  # [B, N_tr]
    yc = (y_tr.to(dev, dtype=torch.float32) - mu_y.unsqueeze(0)).reshape(len(y_tr), -1)
    delta = (weights @ yc).reshape(len(x), *mu_y.shape)
    return (mu_y.unsqueeze(0) + float(gain) * delta).cpu()


def pooled_split_two_way(pred: torch.Tensor, target: torch.Tensor, train_mean: torch.Tensor) -> float:
    """Centered 2-way pairwise accuracy on spatially mean-pooled predicted grids."""
    p = (pred.float() - train_mean.float().unsqueeze(0)).mean(dim=(-2, -1)).numpy()
    t = (target.float() - train_mean.float().unsqueeze(0)).mean(dim=(-2, -1)).numpy()
    return pairwise_two_way(p, t)


def summarize_paired_controls(
    per_mode: dict[str, dict[str, np.ndarray]],
    blocks: np.ndarray,
    iterations: int = 10000,
    confidence: float = 0.95,
    seed: int = 13,
) -> dict[str, dict]:
    """Paired run-clustered bootstrap for real vs shuffled, random, and train_mean."""
    metrics_keys = (
        "patch_centered_cos",
        "patch_raw_cos",
        "spatial_specificity",
        "normalized_mse",
        "ssim",
        "pixel_mae",
        "pixel_pearson_r",
        "luma_global_mae",
        "luma_3x3_mae",
        "luma_3x3_corr",
    )
    out = {}
    for ctrl in ("shuffled", "random", "train_mean"):
        out[f"real_minus_{ctrl}"] = {
            k: paired_interval_values(
                per_mode["real"][k],
                per_mode[ctrl][k],
                blocks,
                iterations,
                confidence,
                seed,
            )
            for k in metrics_keys
        }
    return out


def gate_stage3(
    split: str,
    summary_by_mode: dict[str, dict[str, float]],
    intervals: dict[str, dict],
    real_collapse: dict,
    real_clipped_fraction: float,
) -> dict:
    """Prespecified Stage 3 spatial reconstruction gate.

    Requires statistically supported paired improvement over shuffled, random, AND
    train_mean in BOTH decoder-native latent space AND decoded pixel space, plus
    non-collapsed, bounded decoder outputs.
    """
    vs_shuf = intervals["real_minus_shuffled"]
    vs_rand = intervals["real_minus_random"]
    vs_mean = intervals["real_minus_train_mean"]

    checks = {
        "latent_centered_cos_above_shuffled": vs_shuf["patch_centered_cos"]["lower"] > 0.0,
        "latent_centered_cos_above_random": vs_rand["patch_centered_cos"]["lower"] > 0.0,
        "latent_raw_cos_above_mean": vs_mean["patch_raw_cos"]["lower"] > 0.0,
        "latent_nmse_below_mean": (
            summary_by_mode["real"]["normalized_mse"] < 1.0
            and vs_mean["normalized_mse"]["upper"] < 0.0
        ),
        "spatial_specificity_above_shuffled": vs_shuf["spatial_specificity"]["lower"] > 0.0,
        "pixel_ssim_above_shuffled": vs_shuf["ssim"]["lower"] > 0.0,
        "pixel_ssim_above_random": vs_rand["ssim"]["lower"] > 0.0,
        "pixel_ssim_above_mean": vs_mean["ssim"]["lower"] > 0.0,
        "pixel_r_above_shuffled": vs_shuf["pixel_pearson_r"]["lower"] > 0.0,
        "pixel_r_above_mean": vs_mean["pixel_pearson_r"]["lower"] > 0.0,
        "noncollapsed": (not real_collapse["collapsed"]) and (real_clipped_fraction < 0.25),
    }
    passed = all(checks.values())
    return {
        "split": split,
        "checks": checks,
        "stage3_passed": passed if split == "test" else None,
        "reason": "all checks passed" if passed else ", ".join(k for k, v in checks.items() if not v),
        "next_action": (
            "inspect validation metrics and comparison grid; lock recipe before test"
            if split == "val"
            else "Stage 3 offline MVP passed; ready for Stage 4 OpenBCI hardware integration"
            if passed
            else "diagnose spatial/pixel bottleneck on validation before changing architecture"
        ),
        "limitation": "Single subject (sub-01), four held-out runs; clustered interval is coarse "
                      "and does not capture between-subject uncertainty.",
    }
