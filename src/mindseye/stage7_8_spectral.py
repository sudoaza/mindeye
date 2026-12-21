"""Stage 7.8 — Phase B/C Spectral Filtering & Spatial Frequency Compression Primitives.

Read-only inference-time diagnostic transformations on cached Stage 7.6b-repair
DINO_L12 predictions (zero neural training, zero architectural edits, zero sealed access).

Implements:
  - §7.1 Fixed orthonormal PCA transform fitted strictly on `train_fit` DINO_L12 global targets
  - §7.2 Six-band regularized shrinkage calibrated strictly on an independent holdout cohort
         with equal contribution per subject and per stimulus
  - §7.3 Global spectral variants G0, G1 (PCA-256), G2 (6-band shrinkage),
         G3 (6-band shrinkage + per-observation centered residual norm restoration)
  - §8.1 Fixed orthonormal 4x4 2D DCT-II spatial frequency masks S0 (15 non-DC),
         S1 (3 modes: (2,0), (0,2), (1,0)), S2 (5 modes: S1 + (0,1), (2,2))
  - §8.2 / §10 Reconstruction matrix R0..R6 and 6 mandatory oracle controls
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch

from mindseye.stage7_1_unified_base import reconstruct_native_base_latent
from mindseye.stage7_7_diagnostics import (
    dct2_spatial_4x4,
    fit_gt_dino_pca,
    idct2_spatial_4x4,
    make_orthonormal_dct2_matrix,
)

# ---------------------------------------------------------------------------
# Locked Stage 7.8 Phase B/C Constants
# ---------------------------------------------------------------------------

STAGE7_8_PCA_BANDS: tuple[tuple[int, int], ...] = (
    (0, 8),
    (8, 32),
    (32, 64),
    (64, 128),
    (128, 256),
    (256, 768),
)

MODES_S1: tuple[tuple[int, int], ...] = (
    (2, 0),
    (0, 2),
    (1, 0),
)

MODES_S2: tuple[tuple[int, int], ...] = (
    (2, 0),
    (0, 2),
    (1, 0),
    (0, 1),
    (2, 2),
)

MODES_S0: tuple[tuple[int, int], ...] = tuple(
    (u, v) for u in range(4) for v in range(4) if not (u == 0 and v == 0)
)

SPATIAL_MODE_SETS: dict[str, tuple[tuple[int, int], ...]] = {
    "S0": MODES_S0,
    "S1": MODES_S1,
    "S2": MODES_S2,
}

R_VARIANTS: tuple[dict[str, Any], ...] = (
    {"id": "R0", "global_id": "G0", "spatial_id": "S0", "label": "Locked reference (G0 + S0)"},
    {"id": "R1", "global_id": "G1", "spatial_id": "S0", "label": "PCA-256 (G1 + S0)"},
    {"id": "R2", "global_id": "G2", "spatial_id": "S0", "label": "Spectral shrinkage (G2 + S0)"},
    {"id": "R3", "global_id": "G3", "spatial_id": "S0", "label": "Norm-preserving shrinkage (G3 + S0)"},
    {"id": "R4", "global_id": "G0", "spatial_id": "S1", "label": "Three spatial DCT modes (G0 + S1)"},
    {"id": "R5", "global_id": "G0", "spatial_id": "S2", "label": "Five spatial DCT modes (G0 + S2)"},
    {"id": "R6", "global_id": "G3", "spatial_id": "S2", "label": "Combined structured (G3 + S2)"},
)

ORACLE_VARIANTS: tuple[dict[str, Any], ...] = (
    {"id": "O_G_S0", "use_gt_global": True, "spatial_id": "S0", "label": "Oracle G + S0 (all 15 modes)"},
    {"id": "O_G_S1", "use_gt_global": True, "spatial_id": "S1", "label": "Oracle G + S1 (3 modes)"},
    {"id": "O_G_S2", "use_gt_global": True, "spatial_id": "S2", "label": "Oracle G + S2 (5 modes)"},
    {"id": "O_Z_S0", "use_gt_global": False, "spatial_id": "S0", "label": "Zero G + S0 oracle"},
    {"id": "O_Z_S1", "use_gt_global": False, "spatial_id": "S1", "label": "Zero G + S1 oracle"},
    {"id": "O_Z_S2", "use_gt_global": False, "spatial_id": "S2", "label": "Zero G + S2 oracle"},
)


# ---------------------------------------------------------------------------
# §7.1 Fixed Orthonormal PCA Transform (train_fit only)
# ---------------------------------------------------------------------------


def fit_train_fit_dino_pca_basis(
    gt_train_fit_global: torch.Tensor | np.ndarray,
) -> dict[str, Any]:
    """Fit orthonormal PCA basis `U [768, 768]` and mean `mu [768]` strictly on `train_fit`.

    Convention (row-major):
        coeff = (x - mu) @ U
        reconstructed = coeff @ U.T + mu
    where columns of `U` are unit-norm eigenvectors ordered by descending variance.
    """
    if isinstance(gt_train_fit_global, torch.Tensor):
        arr = gt_train_fit_global.detach().cpu().numpy().astype(np.float64)
    else:
        arr = np.asarray(gt_train_fit_global, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 768:
        raise ValueError(f"Expected [N, 768] train_fit DINO_L12 global targets, got {arr.shape}")

    pack = fit_gt_dino_pca(arr)
    U = np.asarray(pack["components"], dtype=np.float64)  # [768, 768]
    mu = np.asarray(pack["mean"], dtype=np.float64)  # [768]
    eigvals = np.asarray(pack["eigenvalues"], dtype=np.float64)

    ortho_err = float(np.max(np.abs(U.T @ U - np.eye(U.shape[1], dtype=np.float64))))
    return {
        "U": torch.from_numpy(U.astype(np.float32)),
        "mu": torch.from_numpy(mu.astype(np.float32)),
        "U_f64": U,
        "mu_f64": mu,
        "eigvals": eigvals,
        "n_train_fit": int(arr.shape[0]),
        "orthonormality_max_err": ortho_err,
        "train_fit_mean_l2_norm": float(np.linalg.norm(mu)),
    }


def pca_project(x: torch.Tensor, U: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    """Project row-major `[..., 768]` tensor into fixed PCA basis `(x - mu) @ U`."""
    xf = x.float()
    Uf = U.to(device=xf.device, dtype=torch.float32)
    muf = mu.to(device=xf.device, dtype=torch.float32)
    return (xf - muf) @ Uf


def pca_reconstruct(coeff: torch.Tensor, U: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    """Invert PCA projection `coeff @ U.T + mu`."""
    cf = coeff.float()
    Uf = U.to(device=cf.device, dtype=torch.float32)
    muf = mu.to(device=cf.device, dtype=torch.float32)
    return cf @ Uf.T + muf


# ---------------------------------------------------------------------------
# §7.2 Six-Band Regularized Shrinkage (independent holdout calibration)
# ---------------------------------------------------------------------------


def fit_six_band_shrinkage(
    *,
    pred_by_subject: Mapping[str, torch.Tensor],
    gt_by_subject: Mapping[str, torch.Tensor],
    stimulus_ids_by_subject: Mapping[str, Sequence[str]],
    U: torch.Tensor,
    mu: torch.Tensor,
    forbidden_eval_ids: Sequence[str] | None = None,
    bands: Sequence[tuple[int, int]] = STAGE7_8_PCA_BANDS,
    rel_lambda: float = 1e-3,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Fit six-band regularized shrinkage gains strictly on an independent calibration cohort.

    Guarantees:
      1. Zero overlap between calibration `stimulus_ids` and `forbidden_eval_ids`.
      2. Equal total weight per training subject AND equal weight per stimulus within each
         subject (if every subject has identical stimulus sets, every `(subject, stimulus)`
         pair receives identical weight; if a subject has fewer stimuli, per-subject sum is
         normalized so every subject contributes equally).
      3. Returns both unclipped `w_b_raw` and applied `w_b = clamp(w_b_raw, 0.0, 1.0)`.
    """
    subjects = sorted(pred_by_subject.keys())
    if not subjects:
        raise ValueError("pred_by_subject must be non-empty")
    forb = set(str(i) for i in (forbidden_eval_ids or ()))

    U64 = U.detach().cpu().numpy().astype(np.float64)
    mu64 = mu.detach().cpu().numpy().astype(np.float64)

    all_cal_ids: set[str] = set()
    p_coeff_list: list[np.ndarray] = []
    y_coeff_list: list[np.ndarray] = []
    weights_list: list[np.ndarray] = []
    per_subject_counts: dict[str, int] = {}

    for s in subjects:
        sids = [str(i) for i in stimulus_ids_by_subject[s]]
        if len(sids) != len(set(sids)):
            raise ValueError(f"Duplicate calibration stimulus_ids for subject {s!r}; aggregate reps per stimulus first")
        ov = set(sids) & forb
        if ov:
            raise AssertionError(
                f"Calibration leakage: {len(ov)} calibration stimuli for {s!r} overlap forbidden eval IDs "
                f"(sample={sorted(ov)[:5]})"
            )
        all_cal_ids.update(sids)
        per_subject_counts[s] = len(sids)

        p = pred_by_subject[s].detach().cpu().numpy().astype(np.float64)
        y = gt_by_subject[s].detach().cpu().numpy().astype(np.float64)
        if p.shape != y.shape or p.shape[0] != len(sids) or p.shape[1] != U64.shape[0]:
            raise ValueError(f"Shape mismatch for subject {s!r}: pred={p.shape}, gt={y.shape}, n_ids={len(sids)}")

        pc = (p - mu64[None, :]) @ U64
        yc = (y - mu64[None, :]) @ U64
        # Equal weight per subject, equal weight per stimulus within subject
        w = np.full(len(sids), 1.0 / float(len(subjects) * max(len(sids), 1)), dtype=np.float64)
        p_coeff_list.append(pc)
        y_coeff_list.append(yc)
        weights_list.append(w)

    P = np.concatenate(p_coeff_list, axis=0)  # [N_tot, 768]
    Y = np.concatenate(y_coeff_list, axis=0)  # [N_tot, 768]
    W = np.concatenate(weights_list, axis=0)  # [N_tot]

    band_reports: list[dict[str, Any]] = []
    gains_raw: list[float] = []
    gains_applied: list[float] = []
    per_dim_gain = np.zeros(U64.shape[1], dtype=np.float64)

    for b_idx, (lo, hi) in enumerate(bands):
        pb = P[:, lo:hi]
        yb = Y[:, lo:hi]
        num = float(np.sum(W[:, None] * pb * yb))
        p_sq = float(np.sum(W[:, None] * (pb ** 2)))
        y_sq = float(np.sum(W[:, None] * (yb ** 2)))
        lam_b = float(rel_lambda) * p_sq + float(eps)
        w_raw = float(num / (p_sq + lam_b))
        w_app = float(np.clip(w_raw, 0.0, 1.0))
        corr_b = float(num / np.sqrt(max(p_sq * y_sq, 1e-24)))
        gains_raw.append(w_raw)
        gains_applied.append(w_app)
        per_dim_gain[lo:hi] = w_app
        band_reports.append({
            "band_idx": int(b_idx),
            "start": int(lo),
            "end": int(hi),
            "n_dims": int(hi - lo),
            "w_unclipped": w_raw,
            "w_applied": w_app,
            "band_weighted_p_sq": p_sq,
            "band_weighted_y_sq": y_sq,
            "band_lambda": lam_b,
            "band_cosine": corr_b,
        })

    return {
        "bands": [list(b) for b in bands],
        "rel_lambda": float(rel_lambda),
        "eps": float(eps),
        "n_subjects": len(subjects),
        "n_unique_cal_stimuli": len(all_cal_ids),
        "per_subject_cal_counts": per_subject_counts,
        "zero_eval_overlap_verified": True,
        "w_unclipped": gains_raw,
        "w_applied": gains_applied,
        "per_dim_gain": torch.from_numpy(per_dim_gain.astype(np.float32)),
        "band_details": band_reports,
    }


# ---------------------------------------------------------------------------
# §7.3 Global Spectral Variants G0..G3 & Norm Restoration
# ---------------------------------------------------------------------------


def restore_residual_norm(
    original: torch.Tensor,
    filtered: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Restore per-observation L2 norm of centered residual `original` onto `filtered`."""
    original_norm = original.norm(dim=-1, keepdim=True)
    filtered_norm = filtered.norm(dim=-1, keepdim=True)
    scale = original_norm / filtered_norm.clamp_min(eps)
    return torch.where(
        filtered_norm > eps,
        filtered * scale,
        torch.zeros_like(filtered),
    )


def apply_global_spectral_variant(
    pred_global: torch.Tensor,
    variant_id: str,
    *,
    U: torch.Tensor,
    mu: torch.Tensor,
    per_dim_gain: torch.Tensor | None = None,
    pca_cutoff: int = 256,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Apply G0, G1 (PCA-256), G2 (6-band shrinkage), or G3 (6-band + norm restore).

    Returns tensor of identical shape `[..., 768]` in the native `pred_global` space.
    Does NOT alter the locked downstream amplitude calibration scale.
    """
    vid = str(variant_id)
    x = pred_global.float()
    if vid == "G0":
        return x.clone()

    muf = mu.to(device=x.device, dtype=torch.float32)
    Uf = U.to(device=x.device, dtype=torch.float32)
    orig_centered = x - muf
    coeff = orig_centered @ Uf

    if vid == "G1":
        filt_coeff = coeff.clone()
        filt_coeff[..., int(pca_cutoff) :] = 0.0
        filt_centered = filt_coeff @ Uf.T
        return filt_centered + muf

    if vid in ("G2", "G3"):
        if per_dim_gain is None:
            raise ValueError(f"per_dim_gain is required for variant {vid!r}")
        g = per_dim_gain.to(device=x.device, dtype=torch.float32)
        if g.ndim != 1 or g.shape[0] != coeff.shape[-1]:
            raise ValueError(f"Expected per_dim_gain [{coeff.shape[-1]}], got {tuple(g.shape)}")
        filt_centered = (coeff * g) @ Uf.T
        if vid == "G3":
            filt_centered = restore_residual_norm(orig_centered, filt_centered, eps=eps)
        return filt_centered + muf

    raise ValueError(f"Unknown global spectral variant {vid!r}; expected G0, G1, G2, or G3")


# ---------------------------------------------------------------------------
# §8 Spatial Frequency Compression (Fixed Orthonormal 4x4 2D DCT-II)
# ---------------------------------------------------------------------------


def make_spatial_dct_mask(spatial_id: str) -> np.ndarray:
    """Return `[4, 4]` binary float64 mask with DC `(0, 0)` strictly zero."""
    sid = str(spatial_id)
    if sid not in SPATIAL_MODE_SETS:
        raise ValueError(f"Unknown spatial variant {sid!r}; expected one of {sorted(SPATIAL_MODE_SETS)}")
    mask = np.zeros((4, 4), dtype=np.float64)
    for u, v in SPATIAL_MODE_SETS[sid]:
        if u == 0 and v == 0:
            raise ValueError("DC mode (0, 0) must never be enabled in spatial residual mask")
        mask[int(u), int(v)] = 1.0
    return mask


def apply_spatial_dct_mask(
    spatial_4x4: torch.Tensor,
    spatial_id: str,
) -> torch.Tensor:
    """Apply fixed orthonormal 4x4 2D DCT-II mask (`S0`, `S1`, or `S2`) to `[B, 16, 768]`.

    Steps:
      1. Remove spatial mean per observation & channel (`S - S.mean(dim=1, keepdim=True)`).
      2. Reshape to `[B, 4, 4, 768]` and apply orthonormal 2D DCT-II (`D S D^T`).
      3. Zero all excluded frequencies AND explicitly force DC `(0, 0) = 0`.
      4. Apply inverse 2D DCT-II (`D^T C D`) and reshape back to `[B, 16, 768]`.
    """
    if spatial_4x4.ndim != 3 or spatial_4x4.shape[1] != 16:
        raise ValueError(f"Expected spatial tensor [B, 16, C], got {tuple(spatial_4x4.shape)}")

    device = spatial_4x4.device
    s_zm = spatial_4x4.detach().float().cpu()
    s_zm = s_zm - s_zm.mean(dim=1, keepdim=True)
    arr = s_zm.numpy().astype(np.float64)  # [B, 16, C]

    c = make_orthonormal_dct2_matrix(4)
    ck = np.kron(c, c)  # [16, 16] exact orthonormal 2D DCT-II operator (vec(D S D^T) = (D kron D) vec(S))
    mask = make_spatial_dct_mask(spatial_id).reshape(16)
    mask[0] = 0.0  # Explicitly enforce zero DC (0, 0)
    # Combined orthonormal projection operator P = ck.T @ diag(mask) @ ck (exact D^T (M * (D S D^T)) D)
    proj = (ck.T * mask[None, :]) @ ck  # [16, 16]
    b, _, ch = arr.shape
    # Single 2D BLAS matmul (avoids OpenMP thrashing on batched 3D [B, C, 16] @ [16, 16])
    flat = np.transpose(arr, (0, 2, 1)).reshape(b * ch, 16)
    rec = np.transpose((flat @ proj.T).reshape(b, ch, 16), (0, 2, 1))
    # Re-zero tiny floating-point numerical residual (~1e-16)
    rec = rec - rec.mean(axis=1, keepdims=True)
    return torch.from_numpy(rec.astype(np.float32)).to(device=device)


def build_stage78_latent(
    *,
    global_vec: torch.Tensor,
    spatial_4x4: torch.Tensor,
    pos_mean_256: torch.Tensor,
    global_variant: str,
    spatial_variant: str,
    U: torch.Tensor,
    mu: torch.Tensor,
    per_dim_gain: torch.Tensor | None,
    global_scale: float,
    spatial_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compose native `[B, 768, 16, 16]` DINO latent for any `(G*, S*)` variant.

    Returns `(z_native, g_transformed, s_transformed)` so callers can audit native latent
    fidelity both pre-scaling and post-composition.
    """
    g_tr = apply_global_spectral_variant(
        global_vec, global_variant, U=U, mu=mu, per_dim_gain=per_dim_gain
    )
    if str(spatial_variant) == "S0":
        # Preserve exact bit-for-bit parity with Stage 7.7 `reconstruct_native_base_latent`
        # (`reconstruct_native_base_latent` internally calls `enforce_zero_spatial_mean`).
        s_tr = spatial_4x4.float()
    else:
        s_tr = apply_spatial_dct_mask(spatial_4x4, spatial_variant)

    z = reconstruct_native_base_latent(
        g_tr,
        s_tr,
        pos_mean_256,
        global_scale=float(global_scale),
        spatial_scale=float(spatial_scale),
    )
    return z, g_tr, s_tr


def evaluate_native_latent_fidelity(
    pred_global: torch.Tensor,
    gt_global: torch.Tensor,
    train_fit_mean: torch.Tensor,
    *,
    U: torch.Tensor,
    bands: Sequence[tuple[int, int]] = STAGE7_8_PCA_BANDS,
) -> dict[str, Any]:
    """Evaluate native full-space `[N, 768]` latent fidelity (pre-scaling) on full gallery."""
    mu = train_fit_mean.detach().float().cpu().reshape(1, -1)
    pc = pred_global.detach().float().cpu() - mu
    gc = gt_global.detach().float().cpu() - mu

    p_np = pc.numpy().astype(np.float64)
    g_np = gc.numpy().astype(np.float64)
    n = p_np.shape[0]

    pn = p_np / np.maximum(np.linalg.norm(p_np, axis=1, keepdims=True), 1e-12)
    gn = g_np / np.maximum(np.linalg.norm(g_np, axis=1, keepdims=True), 1e-12)
    sim = pn @ gn.T
    diag = np.diag(sim)
    ranks = 1 + np.sum(sim > diag[:, None], axis=1)
    n_wins = np.sum(diag[:, None] > sim, axis=1) + 0.5 * (np.sum(diag[:, None] == sim, axis=1) - 1.0)
    two_way = float(np.mean(n_wins / float(max(n - 1, 1))))

    mse = float(np.mean((p_np - g_np) ** 2))
    ss_res = float(np.sum((p_np - g_np) ** 2))
    ss_tot = float(np.sum((g_np - g_np.mean(axis=0, keepdims=True)) ** 2))
    oos_r2 = float(1.0 - ss_res / max(ss_tot, 1e-18))

    U64 = U.detach().cpu().numpy().astype(np.float64)
    p_c = p_np @ U64
    g_c = g_np @ U64
    band_stats = []
    for lo, hi in bands:
        pb = p_c[:, lo:hi]
        gb = g_c[:, lo:hi]
        num = float(np.sum(pb * gb))
        den = float(np.sqrt(max(np.sum(pb ** 2) * np.sum(gb ** 2), 1e-24)))
        b_ss_res = float(np.sum((pb - gb) ** 2))
        b_ss_tot = float(np.sum((gb - gb.mean(axis=0, keepdims=True)) ** 2))
        band_stats.append({
            "band": [int(lo), int(hi)],
            "cosine": float(num / den),
            "oos_r2": float(1.0 - b_ss_res / max(b_ss_tot, 1e-18)),
            "pred_energy_frac": float(np.sum(pb ** 2) / max(np.sum(p_c ** 2), 1e-18)),
            "gt_energy_frac": float(np.sum(gb ** 2) / max(np.sum(g_c ** 2), 1e-18)),
        })

    return {
        "n_gallery": int(n),
        "centered_cosine": float(np.mean(diag)),
        "mse": mse,
        "oos_r2": oos_r2,
        "top1": float(np.mean(ranks <= 1)),
        "top5": float(np.mean(ranks <= 5)),
        "top10": float(np.mean(ranks <= 10)),
        "median_rank": float(np.median(ranks)),
        "mean_rank": float(np.mean(ranks)),
        "pairwise_2way": two_way,
        "pred_norm_mean": float(np.mean(np.linalg.norm(p_np, axis=1))),
        "gt_norm_mean": float(np.mean(np.linalg.norm(g_np, axis=1))),
        "band_stats": band_stats,
    }


__all__ = [
    "MODES_S0",
    "MODES_S1",
    "MODES_S2",
    "ORACLE_VARIANTS",
    "R_VARIANTS",
    "SPATIAL_MODE_SETS",
    "STAGE7_8_PCA_BANDS",
    "apply_global_spectral_variant",
    "apply_spatial_dct_mask",
    "build_stage78_latent",
    "evaluate_native_latent_fidelity",
    "fit_six_band_shrinkage",
    "fit_train_fit_dino_pca_basis",
    "make_spatial_dct_mask",
    "pca_project",
    "pca_reconstruct",
    "restore_residual_norm",
]
