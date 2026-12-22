"""Stage 7.8 — Phase A & D UBM Information Preservation, Linear Probes & Low-Level Audit.

Read-only diagnostic library (zero neural training, zero architectural changes,
zero sealed cohort access).

Implements:
  - §2   Deterministic stimulus-disjoint 5-outer / 3-inner folds (identical across subjects)
  - §4   Exact dual-Gram cross-repetition covariance (zero [48384, 48384] materialization,
         20+ CV partitions, 100+ matched stimulus-shuffled permutations, identical real/null
         estimation, uncertainty across partitions & subjects)
  - §5   Dual linear kernel ridge (unweighted stimulus-averaged & equal-stimulus-weighted
         repetition fits), matched-capacity K=256 unsupervised PCA control, and 63-token
         independent + incremental visual probes with BH-FDR & Holm-Bonferroni correction
  - §6   Full-gallery (n=1,144) visual information metrics, 6-band PCA & 15-mode DCT stats,
         and out-of-fold single-trial cross-repetition reliability
  - §11  20 deterministic low-level RGB image descriptors, cross-fitted predictability,
         and 21-way matched-distractor retrieval (random, luma/contrast, texture/edge,
         full descriptor; exact-stimulus & same-THINGS-concept exclusion + shuffled controls)
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import linalg as scipy_linalg
import torch

from mindseye.stage7_7_diagnostics import (
    assert_zero_sealed_access,
    dct2_spatial_4x4,
    decompose_repetition_variance,
    holm_bonferroni_adjust,
)
from mindseye.stage7_8_spectral import MODES_S2, STAGE7_8_PCA_BANDS

# ---------------------------------------------------------------------------
# Locked Stage 7.8 Constants
# ---------------------------------------------------------------------------

STAGE7_8_RIDGE_ALPHAS: tuple[float, ...] = (
    1e-4,
    1e-3,
    1e-2,
    1e-1,
    1.0,
    10.0,
    100.0,
    1000.0,
)

STAGE7_8_COV_KS: tuple[int, ...] = (10, 32, 64, 128)
STAGE7_8_N_OUTER_FOLDS: int = 5
STAGE7_8_N_INNER_FOLDS: int = 3
STAGE7_8_MATCHED_CAPACITY_K: int = 256

_EIGH_DEVICE: str = "cpu"


def set_eigh_device(device: str) -> None:
    """Configure exact float64 symmetric eigensolver device ('cpu' or 'cuda')."""
    global _EIGH_DEVICE
    _EIGH_DEVICE = str(device)


def _eigh_f64(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact float64 symmetric eigendecomposition on CPU or CUDA (`>= 512` threshold)."""
    if _EIGH_DEVICE == "cuda" and A.shape[0] >= 512 and torch.cuda.is_available():
        t = torch.from_numpy(np.ascontiguousarray(A, dtype=np.float64)).to("cuda")
        lam, Q = torch.linalg.eigh(t)
        return lam.cpu().numpy(), Q.cpu().numpy()
    return np.linalg.eigh(A)


def _eigvalsh_f64(A: np.ndarray) -> np.ndarray:
    """Exact float64 symmetric eigenvalues on CPU or CUDA (`>= 512` threshold)."""
    if _EIGH_DEVICE == "cuda" and A.shape[0] >= 512 and torch.cuda.is_available():
        t = torch.from_numpy(np.ascontiguousarray(A, dtype=np.float64)).to("cuda")
        return torch.linalg.eigvalsh(t).cpu().numpy()
    return np.linalg.eigvalsh(A)

DESCRIPTOR_NAMES: tuple[str, ...] = (
    "mean_r",
    "mean_g",
    "mean_b",
    "mean_luminance",
    "luminance_std",
    "mean_saturation",
    "colorfulness",
    "grayscale_entropy",
    "sobel_edge_energy",
    "edge_density",
    "horiz_grad_energy",
    "vert_grad_energy",
    "fft_low_energy",
    "fft_mid_energy",
    "fft_high_energy",
    "center_vs_periphery_contrast",
    "center_vs_periphery_luma_diff",
    "edge_com_x",
    "edge_com_y",
    "foreground_occupancy",
)

DESCRIPTOR_SUBSETS: dict[str, tuple[str, ...]] = {
    "luma_contrast": (
        "mean_luminance",
        "luminance_std",
        "center_vs_periphery_contrast",
        "center_vs_periphery_luma_diff",
    ),
    "texture_edge": (
        "grayscale_entropy",
        "sobel_edge_energy",
        "edge_density",
        "horiz_grad_energy",
        "vert_grad_energy",
        "fft_low_energy",
        "fft_mid_energy",
        "fft_high_energy",
    ),
    "full_descriptor": DESCRIPTOR_NAMES,
}

NON_DC_MODES_15: tuple[tuple[int, int], ...] = tuple(
    (u, v) for u in range(4) for v in range(4) if not (u == 0 and v == 0)
)


# ---------------------------------------------------------------------------
# §2. Deterministic Stimulus-Disjoint Outer/Inner Folds
# ---------------------------------------------------------------------------


def make_stimulus_disjoint_folds(
    stimulus_ids: Sequence[str],
    *,
    n_outer: int = STAGE7_8_N_OUTER_FOLDS,
    n_inner: int = STAGE7_8_N_INNER_FOLDS,
    seed: int = 20260780,
) -> dict[str, Any]:
    """Build deterministic stimulus-disjoint 5-outer / 3-inner fold assignments.

    Guarantees:
      - Split strictly by unique `stimulus_id`.
      - Identical fold assignment across all subjects and all representations.
      - Every repetition of a stimulus inherits its stimulus's fold assignment.
    """
    ids = [str(i) for i in stimulus_ids]
    if len(ids) != len(set(ids)):
        raise ValueError("stimulus_ids must contain unique stimulus identifiers")
    n = len(ids)
    if n < int(n_outer) * 2:
        raise ValueError(f"Need at least {2 * n_outer} unique stimuli for {n_outer}-fold CV, got {n}")

    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n)
    outer_fold = np.empty(n, dtype=np.int64)
    for rank, idx in enumerate(perm):
        outer_fold[idx] = rank % int(n_outer)

    inner_folds: list[dict[str, np.ndarray]] = []
    for f in range(int(n_outer)):
        tr_stim = np.flatnonzero(outer_fold != f)
        te_stim = np.flatnonzero(outer_fold == f)
        rng_in = np.random.default_rng(int(seed) + 1009 * (f + 1))
        in_perm = rng_in.permutation(len(tr_stim))
        in_assign = np.empty(len(tr_stim), dtype=np.int64)
        for r, pos in enumerate(in_perm):
            in_assign[pos] = r % int(n_inner)
        inner_folds.append({
            "train_stim_idx": tr_stim,
            "test_stim_idx": te_stim,
            "inner_fold_of_train": in_assign,
        })

    return {
        "n_stimuli": n,
        "n_outer": int(n_outer),
        "n_inner": int(n_inner),
        "seed": int(seed),
        "outer_fold_of_stim": outer_fold,
        "folds": inner_folds,
    }


def expand_stimulus_mask_to_rows(
    row_stim_indices: np.ndarray,
    stim_subset: np.ndarray,
) -> np.ndarray:
    """Return sorted row indices whose stimulus belongs to `stim_subset` (zero repetition leakage)."""
    mask = np.isin(np.asarray(row_stim_indices, dtype=np.int64), np.asarray(stim_subset, dtype=np.int64))
    return np.flatnonzero(mask)


# ---------------------------------------------------------------------------
# §4. Exact Dual-Gram Cross-Repetition Covariance (Zero [D, D] for High-D)
# ---------------------------------------------------------------------------


def _eff_rank_and_pr(pos_eigs: np.ndarray) -> tuple[float, float]:
    pos = np.asarray(pos_eigs, dtype=np.float64)
    pos = pos[pos > 1e-15]
    if pos.size == 0:
        return 0.0, 0.0
    tot = float(pos.sum())
    if tot <= 1e-18:
        return 0.0, 0.0
    p = pos / tot
    eff = float(np.exp(-np.sum(p * np.log(p))))
    pr = float((tot * tot) / max(float(np.sum(pos * pos)), 1e-24))
    return eff, pr


def _center_gram_block(M: np.ndarray) -> np.ndarray:
    """Double-center `[a, b]` cross-Gram matrix corresponding to independently centered rows & cols."""
    return M - M.mean(axis=0, keepdims=True) - M.mean(axis=1, keepdims=True) + M.mean()


def _partition_gram_blocks_sparse(
    G_full: np.ndarray,
    gA: Sequence[np.ndarray],
    gB: Sequence[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact block-averaged Gram matrices (G_AA, G_BB, G_AB) via sparse gather (zero dense W @ G)."""
    m = len(gA)
    n_rows = G_full.shape[0]
    GA_rows = np.empty((m, n_rows), dtype=np.float64)
    GB_rows = np.empty((m, n_rows), dtype=np.float64)
    for i, (ra, rb) in enumerate(zip(gA, gB)):
        GA_rows[i] = G_full[ra].mean(axis=0)
        GB_rows[i] = G_full[rb].mean(axis=0)
    G_AA = np.empty((m, m), dtype=np.float64)
    G_AB = np.empty((m, m), dtype=np.float64)
    G_BB = np.empty((m, m), dtype=np.float64)
    for j, (ra, rb) in enumerate(zip(gA, gB)):
        G_AA[:, j] = GA_rows[:, ra].mean(axis=1)
        G_AB[:, j] = GA_rows[:, rb].mean(axis=1)
        G_BB[:, j] = GB_rows[:, rb].mean(axis=1)
    return G_AA, G_BB, G_AB


def _dual_sym_cross_cov_eigenvalues_from_gram(
    G_AA_c: np.ndarray,
    G_BB_c: np.ndarray,
    G_AB_c: np.ndarray,
    n_samples: int,
) -> np.ndarray:
    """Exact nonzero eigenvalues of `C = (A_c^T B_c + B_c^T A_c) / (2*(n-1))` purely from centered Gram blocks.

    Mathematically identical to dense `[D, D]` eigvalsh to machine precision without ever
    materializing a `[D, D]` matrix.
    """
    m = int(G_AA_c.shape[0])
    denom = float(max(2 * (int(n_samples) - 1), 1))
    K_H = np.empty((2 * m, 2 * m), dtype=np.float64)
    K_H[:m, :m] = G_AA_c
    K_H[:m, m:] = G_AB_c
    K_H[m:, :m] = G_AB_c.T
    K_H[m:, m:] = G_BB_c
    K_H = 0.5 * (K_H + K_H.T)

    if _EIGH_DEVICE == "cuda" and (2 * m) >= 512 and torch.cuda.is_available():
        K_t = torch.from_numpy(np.ascontiguousarray(K_H, dtype=np.float64)).to("cuda")
        lam_t, Q_t = torch.linalg.eigh(K_t)
        lmax = float(lam_t[-1].item()) if lam_t.numel() else 0.0
        if lmax <= 1e-18:
            return np.zeros(0, dtype=np.float64)
        keep_t = lam_t > (1e-11 * lmax)
        if not bool(keep_t.any().item()):
            return np.zeros(0, dtype=np.float64)
        s_t = torch.sqrt(lam_t[keep_t])
        R_t = s_t[:, None] * Q_t[:, keep_t].T
        R_top = R_t[:, :m]
        R_bot = R_t[:, m:]
        M_sym = (R_top @ R_bot.T + R_bot @ R_top.T) / denom
        M_sym = 0.5 * (M_sym + M_sym.T)
        eigs = torch.linalg.eigvalsh(M_sym).cpu().numpy()
        return eigs[::-1]

    lam, Q = _eigh_f64(K_H)
    lmax = float(lam[-1]) if lam.size else 0.0
    if lmax <= 1e-18:
        return np.zeros(0, dtype=np.float64)
    keep = lam > (1e-11 * lmax)
    if not np.any(keep):
        return np.zeros(0, dtype=np.float64)
    s = np.sqrt(lam[keep])
    Qk = Q[:, keep]
    R = s[:, None] * Qk.T  # [r, 2m]
    R_top = R[:, :m]
    R_bot = R[:, m:]
    M_sym = (R_top @ R_bot.T + R_bot @ R_top.T) / denom
    M_sym = 0.5 * (M_sym + M_sym.T)
    eigs = _eigvalsh_f64(M_sym)
    return eigs[::-1]


def _dual_cv_cross_cov_spectrum_from_gram(
    G_AA: np.ndarray,
    G_BB: np.ndarray,
    G_AB: np.ndarray,
    n_folds: int = 5,
    seed: int = 20260781,
) -> np.ndarray:
    """Exact 5-fold cross-validated eigenvalues `diag(U_tr^T C_val U_tr)` using only `[m, m]` Gram blocks."""
    m = int(G_AA.shape[0])
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(m)
    folds = np.array_split(perm, int(n_folds))

    cv_curves: list[np.ndarray] = []
    min_r: int | None = None

    for f in range(int(n_folds)):
        va = folds[f]
        tr = np.concatenate([folds[j] for j in range(int(n_folds)) if j != f])
        n_tr = len(tr)
        n_va = len(va)
        if n_tr < 3 or n_va < 2:
            continue

        G_AA_tr = _center_gram_block(G_AA[np.ix_(tr, tr)])
        G_BB_tr = _center_gram_block(G_BB[np.ix_(tr, tr)])
        G_AB_tr = _center_gram_block(G_AB[np.ix_(tr, tr)])

        K_tr = np.empty((2 * n_tr, 2 * n_tr), dtype=np.float64)
        K_tr[:n_tr, :n_tr] = G_AA_tr
        K_tr[:n_tr, n_tr:] = G_AB_tr
        K_tr[n_tr:, :n_tr] = G_AB_tr.T
        K_tr[n_tr:, n_tr:] = G_BB_tr
        K_tr = 0.5 * (K_tr + K_tr.T)

        # Independently centered cross-Gram between val and tr
        A_va_Atr = _center_gram_block(G_AA[np.ix_(va, tr)])
        A_va_Btr = _center_gram_block(G_AB[np.ix_(va, tr)])
        B_va_Atr = _center_gram_block(G_AB[np.ix_(tr, va)].T)
        B_va_Btr = _center_gram_block(G_BB[np.ix_(va, tr)])

        if _EIGH_DEVICE == "cuda" and (2 * n_tr) >= 512 and torch.cuda.is_available():
            K_t = torch.from_numpy(np.ascontiguousarray(K_tr, dtype=np.float64)).to("cuda")
            lam_t, Q_t = torch.linalg.eigh(K_t)
            lmax = float(lam_t[-1].item()) if lam_t.numel() else 0.0
            if lmax <= 1e-18:
                continue
            keep_t = lam_t > (1e-11 * lmax)
            if not bool(keep_t.any().item()):
                continue
            s_t = torch.sqrt(lam_t[keep_t])
            Qk_t = Q_t[:, keep_t]
            R_t = s_t[:, None] * Qk_t.T
            M_t = (R_t[:, :n_tr] @ R_t[:, n_tr:].T + R_t[:, n_tr:] @ R_t[:, :n_tr].T) / float(max(2 * (n_tr - 1), 1))
            M_t = 0.5 * (M_t + M_t.T)
            d_t, E_t = torch.linalg.eigh(M_t)
            E_t = E_t.flip(dims=(1,))
            C_proj_t = Qk_t @ (E_t / s_t[:, None])
            VA_t = torch.from_numpy(np.ascontiguousarray(np.concatenate([A_va_Atr, A_va_Btr], axis=1))).to("cuda")
            VB_t = torch.from_numpy(np.ascontiguousarray(np.concatenate([B_va_Atr, B_va_Btr], axis=1))).to("cuda")
            P_A_t = VA_t @ C_proj_t
            P_B_t = VB_t @ C_proj_t
            cv_eigs = (torch.sum(P_A_t * P_B_t, dim=0) / float(max(n_va - 1, 1))).cpu().numpy()
            cv_curves.append(cv_eigs)
            min_r = len(cv_eigs) if min_r is None else min(min_r, len(cv_eigs))
            continue

        lam, Q = _eigh_f64(K_tr)
        lmax = float(lam[-1]) if lam.size else 0.0
        if lmax <= 1e-18:
            continue
        keep = lam > (1e-11 * lmax)
        if not np.any(keep):
            continue
        s = np.sqrt(lam[keep])
        Qk = Q[:, keep]
        R = s[:, None] * Qk.T
        M_tr = (R[:, :n_tr] @ R[:, n_tr:].T + R[:, n_tr:] @ R[:, :n_tr].T) / float(max(2 * (n_tr - 1), 1))
        M_tr = 0.5 * (M_tr + M_tr.T)
        d_tr, E_tr = _eigh_f64(M_tr)
        order = np.argsort(d_tr)[::-1]
        E_tr = E_tr[:, order]

        # Projection coefficients: U_tr = H_tr^T @ C_proj
        C_proj = Qk @ (E_tr / s[:, None])  # [2*n_tr, r]

        P_A = np.concatenate([A_va_Atr, A_va_Btr], axis=1) @ C_proj  # [n_va, r]
        P_B = np.concatenate([B_va_Atr, B_va_Btr], axis=1) @ C_proj  # [n_va, r]
        cv_eigs = np.sum(P_A * P_B, axis=0) / float(max(n_va - 1, 1))
        cv_curves.append(cv_eigs)
        min_r = len(cv_eigs) if min_r is None else min(min_r, len(cv_eigs))

    if not cv_curves or min_r is None or min_r == 0:
        return np.zeros(0, dtype=np.float64)
    return np.mean(np.stack([c[:min_r] for c in cv_curves], axis=0), axis=0)


def _primal_sym_cross_cov_eigenvalues(A_c: np.ndarray, B_c: np.ndarray) -> np.ndarray:
    denom = float(max(2 * (A_c.shape[0] - 1), 1))
    C = (A_c.T @ B_c + B_c.T @ A_c) / denom
    C = 0.5 * (C + C.T)
    return _eigvalsh_f64(C)[::-1]


def _primal_cv_cross_cov_spectrum(
    A: np.ndarray,
    B: np.ndarray,
    n_folds: int = 5,
    seed: int = 20260781,
) -> np.ndarray:
    m = int(A.shape[0])
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(m)
    folds = np.array_split(perm, int(n_folds))
    curves = []
    for f in range(int(n_folds)):
        va = folds[f]
        tr = np.concatenate([folds[j] for j in range(int(n_folds)) if j != f])
        Atr = A[tr] - A[tr].mean(axis=0, keepdims=True)
        Btr = B[tr] - B[tr].mean(axis=0, keepdims=True)
        Ava = A[va] - A[va].mean(axis=0, keepdims=True)
        Bva = B[va] - B[va].mean(axis=0, keepdims=True)
        C_tr = (Atr.T @ Btr + Btr.T @ Atr) / float(max(2 * (len(tr) - 1), 1))
        C_tr = 0.5 * (C_tr + C_tr.T)
        d, U = _eigh_f64(C_tr)
        U = U[:, np.argsort(d)[::-1]]
        PA = Ava @ U
        PB = Bva @ U
        curves.append(np.sum(PA * PB, axis=0) / float(max(len(va) - 1, 1)))
    return np.mean(np.stack(curves, axis=0), axis=0)


def _split_half_cos_and_2way_from_gram(
    G_AA_c: np.ndarray,
    G_BB_c: np.ndarray,
    G_AB_c: np.ndarray,
) -> tuple[float, float]:
    nA = np.sqrt(np.maximum(np.diag(G_AA_c), 1e-18))
    nB = np.sqrt(np.maximum(np.diag(G_BB_c), 1e-18))
    sim = G_AB_c / np.outer(nA, nB)
    diag = np.diag(sim)
    cos_mean = float(np.mean(diag))
    m = sim.shape[0]
    wins = np.sum(diag[:, None] > sim, axis=1) + 0.5 * (np.sum(diag[:, None] == sim, axis=1) - 1.0)
    two_way = float(np.mean(wins / float(max(m - 1, 1))))
    return cos_mean, two_way


def cross_repetition_covariance_audit_dual(
    X: np.ndarray,
    by_stim_rows: Sequence[Sequence[int]],
    *,
    n_splits: int = 20,
    n_perm: int = 100,
    n_cv_folds: int = 5,
    cov_ks: Sequence[int] = STAGE7_8_COV_KS,
    seed: int = 20260782,
    primal_dim_threshold: int = 768,
    precomputed_gram: np.ndarray | None = None,
) -> dict[str, Any]:
    """Memory-efficient cross-repetition covariance audit for arbitrary `D` (including `D=48,384`).

    - When `D <= primal_dim_threshold`, uses exact `[D, D]` primal eigendecomposition for BOTH
      real and stimulus-shuffled null.
    - When `D > primal_dim_threshold`, uses exact sample-space Gram dual matrices (`[N, N]` /
      `[2m, 2m]`) for BOTH real and stimulus-shuffled null — mathematically identical to dense
      `[D, D]` without ever allocating `[D, D]`.
    - Reports uncertainty (mean & std across `n_splits` repetition partitions) and null
      significance across `n_perm` matched stimulus-shuffled permutations.
    """
    if X.ndim > 2:
        d = int(np.prod(X.shape[1:]))
    else:
        d = int(X.shape[1])

    multi_stim = [list(r) for r in by_stim_rows if len(r) >= 2]
    m = len(multi_stim)
    if m < max(10, n_cv_folds * 2):
        raise ValueError(f"Need >= {max(10, n_cv_folds * 2)} multi-repetition stimuli, got {m}")

    use_dual = d > int(primal_dim_threshold)
    if use_dual:
        if precomputed_gram is not None:
            G_full = np.asarray(precomputed_gram, dtype=np.float64)
        else:
            Xf = np.asarray(X, dtype=np.float32)
            if Xf.ndim > 2:
                Xf = Xf.reshape(Xf.shape[0], -1)
            # Float32 BLAS GEMM promoted to float64 (~10x faster than f64 for 4612x48384, <1e-6 rel err)
            G_full = (Xf @ Xf.T).astype(np.float64)
            G_full = 0.5 * (G_full + G_full.T)
    else:
        X64 = np.asarray(X, dtype=np.float64)
        if X64.ndim > 2:
            X64 = X64.reshape(X64.shape[0], -1)
        G_full = None

    rng = np.random.default_rng(int(seed))

    def _build_partition_weights() -> tuple[list[np.ndarray], list[np.ndarray]]:
        gA: list[np.ndarray] = []
        gB: list[np.ndarray] = []
        for rows in multi_stim:
            perm_r = rng.permutation(rows)
            mid = len(perm_r) // 2
            gA.append(perm_r[:mid])
            gB.append(perm_r[mid:])
        return gA, gB

    def _partition_gram_or_ab(
        gA: list[np.ndarray],
        gB: list[np.ndarray],
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray]:
        if use_dual:
            assert G_full is not None
            G_AA, G_BB, G_AB = _partition_gram_blocks_sparse(G_full, gA, gB)
            return None, None, G_AA, G_BB, G_AB
        else:
            A = np.empty((m, d), dtype=np.float64)
            B = np.empty((m, d), dtype=np.float64)
            for i, (ra, rb) in enumerate(zip(gA, gB)):
                A[i] = X64[ra].mean(axis=0)
                B[i] = X64[rb].mean(axis=0)
            Ac = A - A.mean(axis=0, keepdims=True)
            Bc = B - B.mean(axis=0, keepdims=True)
            return A, B, Ac @ Ac.T, Bc @ Bc.T, Ac @ Bc.T

    split_cos: list[float] = []
    split_2way: list[float] = []
    raw_pos_mass: list[float] = []
    raw_neg_mass: list[float] = []
    raw_eff_ranks: list[float] = []
    raw_prs: list[float] = []
    cv_eff_ranks: list[float] = []
    cv_prs: list[float] = []
    cv_pos_mass: list[float] = []
    cv_var_exp: dict[int, list[float]] = {int(k): [] for k in cov_ks}
    real_top_eigs_all: list[np.ndarray] = []
    cv_eigs_all: list[np.ndarray] = []

    first_partition_cache: tuple[np.ndarray | None, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray] | None = None

    for s_idx in range(int(n_splits)):
        gA, gB = _build_partition_weights()
        A, B, G_AA, G_BB, G_AB = _partition_gram_or_ab(gA, gB)
        if first_partition_cache is None:
            first_partition_cache = (A, B, G_AA, G_BB, G_AB)

        if use_dual:
            G_AA_c = _center_gram_block(G_AA)
            G_BB_c = _center_gram_block(G_BB)
            G_AB_c = _center_gram_block(G_AB)
            cos_s, tw_s = _split_half_cos_and_2way_from_gram(G_AA_c, G_BB_c, G_AB_c)
            eigs_raw = _dual_sym_cross_cov_eigenvalues_from_gram(G_AA_c, G_BB_c, G_AB_c, m)
            eigs_cv = _dual_cv_cross_cov_spectrum_from_gram(
                G_AA, G_BB, G_AB, n_folds=n_cv_folds, seed=int(seed) + 97 * s_idx
            )
        else:
            assert A is not None and B is not None
            cos_s, tw_s = _split_half_cos_and_2way_from_gram(G_AA, G_BB, G_AB)
            Ac = A - A.mean(axis=0, keepdims=True)
            Bc = B - B.mean(axis=0, keepdims=True)
            eigs_raw = _primal_sym_cross_cov_eigenvalues(Ac, Bc)
            eigs_cv = _primal_cv_cross_cov_spectrum(A, B, n_folds=n_cv_folds, seed=int(seed) + 97 * s_idx)

        split_cos.append(cos_s)
        split_2way.append(tw_s)

        pos_r = eigs_raw[eigs_raw > 0.0]
        neg_r = -eigs_raw[eigs_raw < 0.0]
        raw_pos_mass.append(float(pos_r.sum()))
        raw_neg_mass.append(float(neg_r.sum()))
        er_r, pr_r = _eff_rank_and_pr(pos_r)
        raw_eff_ranks.append(er_r)
        raw_prs.append(pr_r)

        pos_cv = np.maximum(eigs_cv, 0.0)
        tot_cv = float(pos_cv.sum())
        cv_pos_mass.append(tot_cv)
        er_cv, pr_cv = _eff_rank_and_pr(pos_cv)
        cv_eff_ranks.append(er_cv)
        cv_prs.append(pr_cv)
        for k in cov_ks:
            kk = min(int(k), len(pos_cv))
            cv_var_exp[int(k)].append(float(pos_cv[:kk].sum() / max(tot_cv, 1e-18)))

        real_top_eigs_all.append(eigs_raw[: min(256, len(eigs_raw))])
        cv_eigs_all.append(eigs_cv[: min(256, len(eigs_cv))])

    # Matched stimulus-shuffled null (n_perm permutations, identical estimation procedure!)
    assert first_partition_cache is not None
    A0, B0, G_AA0, G_BB0, G_AB0 = first_partition_cache
    null_cos: list[float] = []
    null_2way: list[float] = []
    null_raw_pos_mass: list[float] = []
    null_raw_eff_ranks: list[float] = []
    null_top_eigs: list[np.ndarray] = []

    if use_dual:
        G_AA0_c = _center_gram_block(G_AA0)
        G_BB0_c = _center_gram_block(G_BB0)
        G_AB0_c = _center_gram_block(G_AB0)
        # Hoist eigendecomposition of K_H0 ONCE: permuting B by p preserves span([A0_c; B0_c]) identically!
        K_H0 = np.empty((2 * m, 2 * m), dtype=np.float64)
        K_H0[:m, :m] = G_AA0_c
        K_H0[:m, m:] = G_AB0_c
        K_H0[m:, :m] = G_AB0_c.T
        K_H0[m:, m:] = G_BB0_c
        K_H0 = 0.5 * (K_H0 + K_H0.T)
        lam0, Q0 = _eigh_f64(K_H0)
        lmax0 = float(lam0[-1]) if lam0.size else 0.0
        keep0 = lam0 > (1e-11 * lmax0) if lmax0 > 1e-18 else np.zeros(0, dtype=bool)
        if np.any(keep0):
            R0 = np.sqrt(lam0[keep0])[:, None] * Q0[:, keep0].T
            R0_top = R0[:, :m]
            R0_bot = R0[:, m:]
        else:
            R0_top = np.zeros((0, m), dtype=np.float64)
            R0_bot = np.zeros((0, m), dtype=np.float64)
        denom_null = float(max(2 * (m - 1), 1))
        use_cuda_null = _EIGH_DEVICE == "cuda" and R0_top.shape[0] >= 512 and torch.cuda.is_available()
        R0_top_t = torch.from_numpy(np.ascontiguousarray(R0_top)).to("cuda") if use_cuda_null else None
        R0_bot_t = torch.from_numpy(np.ascontiguousarray(R0_bot)).to("cuda") if use_cuda_null else None
    else:
        assert A0 is not None and B0 is not None
        A0_c = A0 - A0.mean(axis=0, keepdims=True)
        B0_c = B0 - B0.mean(axis=0, keepdims=True)
        use_cuda_null = False
        R0_top_t = None
        R0_bot_t = None

    rng_perm = np.random.default_rng(int(seed) + 77777)
    for _ in range(int(n_perm)):
        p = rng_perm.permutation(m)
        if use_dual:
            g_ab_p = G_AB0_c[:, p]
            g_bb_p = G_BB0_c[np.ix_(p, p)]
            nc, n2 = _split_half_cos_and_2way_from_gram(G_AA0_c, g_bb_p, g_ab_p)
            if R0_top.shape[0] > 0:
                if use_cuda_null and R0_top_t is not None and R0_bot_t is not None:
                    p_t = torch.from_numpy(p).to("cuda")
                    rb_t = R0_bot_t.index_select(1, p_t)
                    m_t = (R0_top_t @ rb_t.T + rb_t @ R0_top_t.T) / denom_null
                    m_t = 0.5 * (m_t + m_t.T)
                    neigs = torch.linalg.eigvalsh(m_t).cpu().numpy()[::-1]
                else:
                    rb_p = R0_bot[:, p]
                    m_p = (R0_top @ rb_p.T + rb_p @ R0_top.T) / denom_null
                    m_p = 0.5 * (m_p + m_p.T)
                    neigs = _eigvalsh_f64(m_p)[::-1]
            else:
                neigs = np.zeros(0, dtype=np.float64)
        else:
            Bp = B0_c[p]
            nc, n2 = _split_half_cos_and_2way_from_gram(
                A0_c @ A0_c.T, Bp @ Bp.T, A0_c @ Bp.T
            )
            neigs = _primal_sym_cross_cov_eigenvalues(A0_c, Bp)
        null_cos.append(nc)
        null_2way.append(n2)
        npos = neigs[neigs > 0.0]
        null_raw_pos_mass.append(float(npos.sum()))
        ner, _ = _eff_rank_and_pr(npos)
        null_raw_eff_ranks.append(ner)
        null_top_eigs.append(neigs[: min(256, len(neigs))])

    # Align spectrum lengths across splits/perms
    k_cmp = min(
        min(len(v) for v in real_top_eigs_all),
        min(len(v) for v in null_top_eigs),
    )
    real_mean_eigs = np.mean(np.stack([v[:k_cmp] for v in real_top_eigs_all], axis=0), axis=0)
    null_mat = np.stack([v[:k_cmp] for v in null_top_eigs], axis=0)
    null_p95_eigs = np.percentile(null_mat, 95, axis=0)
    null_max_p95 = float(np.percentile(null_mat[:, 0], 95))
    n_eigs_above_null_p95 = int(np.sum(real_mean_eigs > null_p95_eigs))
    n_eigs_above_null_max_p95 = int(np.sum(real_mean_eigs > null_max_p95))

    k_cv = min(len(v) for v in cv_eigs_all)
    cv_mean_eigs = np.mean(np.stack([v[:k_cv] for v in cv_eigs_all], axis=0), axis=0)

    return {
        "n_multi_rep_stimuli": int(m),
        "n_features": int(d),
        "method": "dual_gram_exact" if use_dual else "primal_exact",
        "n_splits": int(n_splits),
        "n_perm": int(n_perm),
        "split_half_cosine_mean": float(np.mean(split_cos)),
        "split_half_cosine_std": float(np.std(split_cos)),
        "split_half_2way_mean": float(np.mean(split_2way)),
        "split_half_2way_std": float(np.std(split_2way)),
        "raw_pos_eig_mass_mean": float(np.mean(raw_pos_mass)),
        "raw_neg_eig_mass_mean": float(np.mean(raw_neg_mass)),
        "raw_pos_to_neg_mass_ratio": float(np.mean(raw_pos_mass) / max(float(np.mean(raw_neg_mass)), 1e-18)),
        "raw_eff_rank_mean": float(np.mean(raw_eff_ranks)),
        "raw_eff_rank_std": float(np.std(raw_eff_ranks)),
        "raw_pr_mean": float(np.mean(raw_prs)),
        "cv_eff_rank_mean": float(np.mean(cv_eff_ranks)),
        "cv_eff_rank_std": float(np.std(cv_eff_ranks)),
        "cv_pr_mean": float(np.mean(cv_prs)),
        "cv_pr_std": float(np.std(cv_prs)),
        "cv_pos_mass_mean": float(np.mean(cv_pos_mass)),
        "cv_var_explained": {str(k): float(np.mean(cv_var_exp[int(k)])) for k in cov_ks},
        "cv_var_explained_std": {str(k): float(np.std(cv_var_exp[int(k)])) for k in cov_ks},
        "n_eigs_above_null_p95": n_eigs_above_null_p95,
        "n_eigs_above_null_max_p95": n_eigs_above_null_max_p95,
        "real_top32_eigs": [float(v) for v in real_mean_eigs[:32]],
        "cv_top32_eigs": [float(v) for v in cv_mean_eigs[:32]],
        "null_p95_top32_eigs": [float(v) for v in null_p95_eigs[:32]],
        "null_summary": {
            "split_half_cosine_mean": float(np.mean(null_cos)),
            "split_half_cosine_p95": float(np.percentile(null_cos, 95)),
            "split_half_2way_mean": float(np.mean(null_2way)),
            "split_half_2way_p95": float(np.percentile(null_2way, 95)),
            "raw_pos_eig_mass_mean": float(np.mean(null_raw_pos_mass)),
            "raw_eff_rank_mean": float(np.mean(null_raw_eff_ranks)),
            "top1_eig_p95": null_max_p95,
        },
    }


def compute_cross_session_reliability(
    X: np.ndarray,
    by_stim: Sequence[np.ndarray],
    row_sessions: Sequence[str],
    *,
    n_cv_folds: int = 5,
    seed: int = 20260785,
    precomputed_gram: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute strict cross-session vs within-session split-half reliability using dual Gram algebra.

    For each stimulus whose repetitions span >= 2 distinct recording sessions, half-A averages all
    repetitions from the earlier session(s) and half-B averages all repetitions from the later
    session(s), guaranteeing zero within-session drift overlap.
    """
    d = int(np.prod(X.shape[1:])) if X.ndim > 1 else 1
    use_dual = precomputed_gram is not None or d > 768
    if use_dual:
        X64 = None
        if precomputed_gram is not None:
            G_full = np.asarray(precomputed_gram, dtype=np.float64)
        else:
            Xf = np.asarray(X, dtype=np.float32).reshape(X.shape[0], -1)
            G_full = (Xf @ Xf.T).astype(np.float64)
            G_full = 0.5 * (G_full + G_full.T)
    else:
        X64 = np.asarray(X, dtype=np.float64).reshape(X.shape[0], -1)
        G_full = None

    gA_cross: list[np.ndarray] = []
    gB_cross: list[np.ndarray] = []
    gA_within: list[np.ndarray] = []
    gB_within: list[np.ndarray] = []

    for r_arr in by_stim:
        r_list = [int(i) for i in r_arr]
        by_ses: dict[str, list[int]] = {}
        for idx in r_list:
            ses = str(row_sessions[idx])
            by_ses.setdefault(ses, []).append(idx)
        uniq_ses = sorted(by_ses.keys())
        if len(uniq_ses) >= 2:
            mid = len(uniq_ses) // 2
            ra = [idx for s in uniq_ses[:mid] for idx in by_ses[s]]
            rb = [idx for s in uniq_ses[mid:] for idx in by_ses[s]]
            gA_cross.append(np.asarray(ra, dtype=np.int64))
            gB_cross.append(np.asarray(rb, dtype=np.int64))
        # Within-session pair (first session with >= 2 repetitions for this stimulus)
        for s in uniq_ses:
            if len(by_ses[s]) >= 2:
                half = len(by_ses[s]) // 2
                gA_within.append(np.asarray(by_ses[s][:half], dtype=np.int64))
                gB_within.append(np.asarray(by_ses[s][half:], dtype=np.int64))
                break

    def _eval_split(gA: list[np.ndarray], gB: list[np.ndarray], compute_cv_rank: bool) -> dict[str, Any]:
        m = len(gA)
        if m < 10:
            return {"n_stimuli": m, "split_half_cosine": 0.0, "split_half_2way": 0.5, "cv_eff_rank": 0.0}
        if use_dual:
            assert G_full is not None
            G_AA, G_BB, G_AB = _partition_gram_blocks_sparse(G_full, gA, gB)
            G_AA_c = _center_gram_block(G_AA)
            G_BB_c = _center_gram_block(G_BB)
            G_AB_c = _center_gram_block(G_AB)
            cos_v, tw_v = _split_half_cos_and_2way_from_gram(G_AA_c, G_BB_c, G_AB_c)
            cv_er = 0.0
            if compute_cv_rank:
                eigs_cv = _dual_cv_cross_cov_spectrum_from_gram(G_AA, G_BB, G_AB, n_folds=n_cv_folds, seed=seed)
                pos_cv = eigs_cv[eigs_cv > 0.0]
                cv_er, _ = _eff_rank_and_pr(pos_cv)
        else:
            A = np.stack([X64[ra].mean(axis=0) for ra in gA], axis=0)
            B = np.stack([X64[rb].mean(axis=0) for rb in gB], axis=0)
            Ac = A - A.mean(axis=0, keepdims=True)
            Bc = B - B.mean(axis=0, keepdims=True)
            cos_v, tw_v = _split_half_cos_and_2way_from_gram(Ac @ Ac.T, Bc @ Bc.T, Ac @ Bc.T)
            cv_er = 0.0
            if compute_cv_rank:
                eigs_cv = _primal_cv_cross_cov_spectrum(A, B, n_folds=n_cv_folds, seed=seed)
                pos_cv = eigs_cv[eigs_cv > 0.0]
                cv_er, _ = _eff_rank_and_pr(pos_cv)
        return {
            "n_stimuli": int(m),
            "split_half_cosine": float(cos_v),
            "split_half_2way": float(tw_v),
            "cv_eff_rank": float(cv_er),
        }

    cross = _eval_split(gA_cross, gB_cross, compute_cv_rank=True)
    within = _eval_split(gA_within, gB_within, compute_cv_rank=False)
    return {
        "cross_session": cross,
        "within_session": within,
    }


# ---------------------------------------------------------------------------
# §5. Dual Linear Kernel Ridge, Weighted Rep Ridge, & Matched-Capacity PCA
# ---------------------------------------------------------------------------


def _center_kernel_from_raw_gram(
    G_tr_tr: np.ndarray,
    G_te_tr: np.ndarray,
    weights_tr: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute exact centered & average-diagonal-normalized linear kernel blocks from raw Gram matrices.

    If `weights_tr` is provided (length `n_tr`, positive, summing to `S`), applies weighted
    training-fold centering `mu_x = sum(w_i x_i) / sum(w)` and returns the weighted dual kernel
    `K_w = diag(sqrt(w)) Xc Xc^T diag(sqrt(w)) / scale` and `K_te_w = Xc_te Xc^T diag(sqrt(w)) / scale`,
    where `scale = sum(w_i ||xc_i||^2) / sum(w)` equals the weighted average squared norm.
    """
    n_tr = G_tr_tr.shape[0]
    if weights_tr is None:
        row_mean_tr = G_tr_tr.mean(axis=1, keepdims=True)  # [n_tr, 1]
        col_mean_tr = G_tr_tr.mean(axis=0, keepdims=True)  # [1, n_tr]
        grand_tr = float(G_tr_tr.mean())
        K_tr = G_tr_tr - row_mean_tr - col_mean_tr + grand_tr
        K_tr = 0.5 * (K_tr + K_tr.T)
        scale = max(float(np.mean(np.diag(K_tr))), 1e-12)

        te_mean_tr = G_te_tr.mean(axis=1, keepdims=True)  # [n_te, 1]
        K_te = G_te_tr - te_mean_tr - col_mean_tr + grand_tr
        return K_tr / scale, K_te / scale, scale

    w = np.asarray(weights_tr, dtype=np.float64)
    w_sum = float(np.sum(w))
    p = w / max(w_sum, 1e-18)  # probabilities summing to 1

    # x_i^T mu_w = (G_tr_tr @ p)_i ;  mu_w^T mu_w = p^T G_tr_tr p
    g_tr_p = G_tr_tr @ p  # [n_tr]
    mu_sq = float(p @ g_tr_p)
    K_tr_c = G_tr_tr - g_tr_p[:, None] - g_tr_p[None, :] + mu_sq
    K_tr_c = 0.5 * (K_tr_c + K_tr_c.T)
    scale = max(float(np.sum(p * np.diag(K_tr_c))), 1e-12)

    g_te_p = G_te_tr @ p  # [n_te]
    K_te_c = G_te_tr - g_te_p[:, None] - g_tr_p[None, :] + mu_sq

    sw = np.sqrt(w)
    K_tr_w = (K_tr_c * np.outer(sw, sw)) / scale
    K_tr_w = 0.5 * (K_tr_w + K_tr_w.T)
    K_te_w = (K_te_c * sw[None, :]) / scale
    return K_tr_w, K_te_w, scale


def _solve_dual_ridge_single_alpha(
    K_tr_n: np.ndarray,
    Y_tr: np.ndarray,
    alpha: float,
    weights_tr: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve `(K_tr_n + alpha I) U = Yw` once via Cholesky/linear solve (exact, avoids explicit inverse)."""
    Y = np.asarray(Y_tr, dtype=np.float64)
    if weights_tr is None:
        mu_y = Y.mean(axis=0, keepdims=True)
        Yw = Y - mu_y
    else:
        w = np.asarray(weights_tr, dtype=np.float64)
        p = w / max(float(np.sum(w)), 1e-18)
        mu_y = (p @ Y)[None, :]
        Yw = np.sqrt(w)[:, None] * (Y - mu_y)
    n = K_tr_n.shape[0]
    A = 0.5 * (K_tr_n + K_tr_n.T)
    A = A.copy()
    A[np.diag_indices(n)] += float(alpha)
    try:
        c, low = scipy_linalg.cho_factor(A, lower=True, check_finite=False)
        U = scipy_linalg.cho_solve((c, low), Yw, check_finite=False)
    except scipy_linalg.LinAlgError:
        U = np.linalg.solve(A, Yw)
    return U, mu_y


def fit_predict_dual_kernel_ridge_multi_alpha(
    K_tr_n: np.ndarray,
    K_te_n: np.ndarray,
    Y_tr: np.ndarray,
    alphas: Sequence[float] = STAGE7_8_RIDGE_ALPHAS,
    weights_tr: np.ndarray | None = None,
) -> dict[float, np.ndarray]:
    """Solve `(K_tr_n + alpha I) U = Yc_tr_w` via stable eigendecomposition for all `alphas` at once.

    Avoids explicit matrix inversion. Supports optional per-row weights `weights_tr`
    corresponding to `_center_kernel_from_raw_gram(..., weights_tr=weights_tr)`.
    """
    Y = np.asarray(Y_tr, dtype=np.float64)
    if weights_tr is None:
        mu_y = Y.mean(axis=0, keepdims=True)
        Yw = Y - mu_y
    else:
        w = np.asarray(weights_tr, dtype=np.float64)
        p = w / max(float(np.sum(w)), 1e-18)
        mu_y = (p @ Y)[None, :]
        Yw = np.sqrt(w)[:, None] * (Y - mu_y)

    lam, Q = _eigh_f64(0.5 * (K_tr_n + K_tr_n.T))
    lam = np.maximum(lam, 0.0)
    Qt_Y = Q.T @ Yw  # [n_tr, D_y]
    K_te_Q = K_te_n @ Q  # [n_te, n_tr]

    preds: dict[float, np.ndarray] = {}
    for a in alphas:
        af = float(a)
        inv = 1.0 / (lam + af)
        preds[af] = (K_te_Q * inv[None, :]) @ Qt_Y + mu_y
    return preds


def fit_predict_primal_ridge_reference(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    Y_tr: np.ndarray,
    alpha: float,
    weights_tr: np.ndarray | None = None,
) -> np.ndarray:
    """Primal ridge reference matching `fit_predict_dual_kernel_ridge_multi_alpha` to machine precision.

    Used for unit-test equivalence verification and fast low-dimensional checks.
    """
    Xtr = np.asarray(X_tr, dtype=np.float64)
    Xte = np.asarray(X_te, dtype=np.float64)
    Y = np.asarray(Y_tr, dtype=np.float64)
    d = Xtr.shape[1]

    if weights_tr is None:
        mu_x = Xtr.mean(axis=0, keepdims=True)
        mu_y = Y.mean(axis=0, keepdims=True)
        Xc_tr = Xtr - mu_x
        Xc_te = Xte - mu_x
        scale = max(float(np.mean(np.sum(Xc_tr ** 2, axis=1))), 1e-12)
        Xw = Xc_tr / math.sqrt(scale)
        Xte_s = Xc_te / math.sqrt(scale)
        Yw = Y - mu_y
    else:
        w = np.asarray(weights_tr, dtype=np.float64)
        p = w / max(float(np.sum(w)), 1e-18)
        mu_x = (p @ Xtr)[None, :]
        mu_y = (p @ Y)[None, :]
        Xc_tr = Xtr - mu_x
        Xc_te = Xte - mu_x
        scale = max(float(np.sum(p * np.sum(Xc_tr ** 2, axis=1))), 1e-12)
        sw = np.sqrt(w)[:, None]
        Xw = sw * (Xc_tr / math.sqrt(scale))
        Xte_s = Xc_te / math.sqrt(scale)
        Yw = sw * (Y - mu_y)

    A = Xw.T @ Xw + float(alpha) * np.eye(d, dtype=np.float64)
    B = np.linalg.solve(A, Xw.T @ Yw)
    return Xte_s @ B + mu_y


def select_alpha_inner_cv_from_gram(
    G_tr_tr: np.ndarray,
    Y_tr: np.ndarray,
    inner_fold_of_obs: np.ndarray,
    *,
    alphas: Sequence[float] = STAGE7_8_RIDGE_ALPHAS,
    weights_tr: np.ndarray | None = None,
) -> tuple[float, dict[float, float]]:
    """Select ridge regularization exclusively on inner training folds by lowest held-out MSE."""
    folds = np.asarray(inner_fold_of_obs, dtype=np.int64)
    uniq_f = np.unique(folds)
    mse_acc: dict[float, float] = {float(a): 0.0 for a in alphas}
    n_tot = 0

    use_cuda = _EIGH_DEVICE == "cuda" and G_tr_tr.shape[0] >= 512 and torch.cuda.is_available()

    for f in uniq_f:
        va = np.flatnonzero(folds == f)
        tr = np.flatnonzero(folds != f)
        w_in = None if weights_tr is None else np.asarray(weights_tr, dtype=np.float64)[tr]
        K_tr_n, K_va_n, _ = _center_kernel_from_raw_gram(
            G_tr_tr[np.ix_(tr, tr)], G_tr_tr[np.ix_(va, tr)], weights_tr=w_in
        )
        Y_va = Y_tr[va]
        n_va = len(va)
        n_tot += n_va
        if use_cuda:
            Y_t = torch.from_numpy(np.ascontiguousarray(Y_tr[tr], dtype=np.float64)).to("cuda")
            Y_va_t = torch.from_numpy(np.ascontiguousarray(Y_va, dtype=np.float64)).to("cuda")
            if w_in is None:
                mu_y = Y_t.mean(dim=0, keepdim=True)
                Yw = Y_t - mu_y
            else:
                w_t = torch.from_numpy(np.ascontiguousarray(w_in, dtype=np.float64)).to("cuda")
                p_t = w_t / max(float(w_t.sum().item()), 1e-18)
                mu_y = (p_t @ Y_t).unsqueeze(0)
                Yw = torch.sqrt(w_t)[:, None] * (Y_t - mu_y)
            K_t = torch.from_numpy(np.ascontiguousarray(0.5 * (K_tr_n + K_tr_n.T), dtype=np.float64)).to("cuda")
            K_va_t = torch.from_numpy(np.ascontiguousarray(K_va_n, dtype=np.float64)).to("cuda")
            lam_t, Q_t = torch.linalg.eigh(K_t)
            lam_t = torch.clamp(lam_t, min=0.0)
            Qt_Y = Q_t.T @ Yw
            K_va_Q = K_va_t @ Q_t
            diff_base = Y_va_t - mu_y
            for a in alphas:
                af = float(a)
                inv = 1.0 / (lam_t + af)
                pred_c = (K_va_Q * inv[None, :]) @ Qt_Y
                mse_acc[af] += float(torch.sum((pred_c - diff_base) ** 2).item())
        else:
            preds = fit_predict_dual_kernel_ridge_multi_alpha(
                K_tr_n, K_va_n, Y_tr[tr], alphas=alphas, weights_tr=w_in
            )
            for a, yhat in preds.items():
                mse_acc[float(a)] += float(np.sum((yhat - Y_va) ** 2))

    mse_mean = {a: v / max(float(n_tot * Y_tr.shape[1]), 1.0) for a, v in mse_acc.items()}
    best_alpha = min(mse_mean.keys(), key=lambda a: mse_mean[a])
    return float(best_alpha), mse_mean


def _dual_unsupervised_pca_kernel(
    G_tr_tr: np.ndarray,
    G_te_tr: np.ndarray,
    k_pca: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact training-fold-only unsupervised PCA (`K` components) expressed directly as normalized kernels.

    Because `Z_tr = Xc_tr V_K` and `Z_te = Xc_te V_K` where `V_K = Xc_tr^T Q_K diag(1/sqrt(lam_K))`,
    we have:
        Z_tr Z_tr^T = Q_K diag(lam_K) Q_K^T
        Z_te Z_tr^T = K_te_c Q_K Q_K^T
    which is 100% identical to explicit SVD PCA projection on `Xc_tr`, never touches `Y`,
    and works identically for `D = 768` and `D = 48,384`!
    """
    K_tr_c, K_te_c, _ = _center_kernel_from_raw_gram(G_tr_tr, G_te_tr, weights_tr=None)
    # Note: K_tr_c is already scaled by tr average diagonal; rescale back doesn't affect eigenvectors
    lam, Q = _eigh_f64(0.5 * (K_tr_c + K_tr_c.T))
    order = np.argsort(lam)[::-1]
    lam = np.maximum(lam[order], 0.0)
    Q = Q[:, order]
    pos = lam > (1e-11 * max(float(lam[0]), 1e-18))
    k_eff = min(int(k_pca), int(np.sum(pos)))
    if k_eff == 0:
        return np.zeros_like(K_tr_c), np.zeros_like(K_te_c)
    lam_k = lam[:k_eff]
    Q_k = Q[:, :k_eff]

    K_tr_proj = (Q_k * lam_k[None, :]) @ Q_k.T
    K_tr_proj = 0.5 * (K_tr_proj + K_tr_proj.T)
    scale = max(float(np.mean(np.diag(K_tr_proj))), 1e-12)
    K_te_proj = (K_te_c @ Q_k) @ Q_k.T
    return K_tr_proj / scale, K_te_proj / scale


def cross_fit_visual_probe_from_grams(
    *,
    G_avg_avg: np.ndarray,
    G_first_avg: np.ndarray,
    Y_global: np.ndarray,
    Y_spatial_dct15: np.ndarray | None,
    folds_pack: Mapping[str, Any],
    G_all_avg: np.ndarray | None = None,
    row_stim_indices: np.ndarray | None = None,
    alphas: Sequence[float] = STAGE7_8_RIDGE_ALPHAS,
    matched_capacity_k: int | None = None,
) -> dict[str, Any]:
    """Primary probe: fit on training-fold stimulus averages; evaluate on held-out first trials,
    stimulus averages, and (optionally) all held-out individual repetitions for cross-rep ICC.
    """
    n_stim = int(G_avg_avg.shape[0])
    d_g = int(Y_global.shape[1])
    oof_first_g = np.zeros((n_stim, d_g), dtype=np.float64)
    oof_avg_g = np.zeros((n_stim, d_g), dtype=np.float64)
    oof_first_g_fc = np.zeros((n_stim, d_g), dtype=np.float64)
    oof_avg_g_fc = np.zeros((n_stim, d_g), dtype=np.float64)
    fold_mu_g = np.zeros((n_stim, d_g), dtype=np.float64)

    has_spatial = Y_spatial_dct15 is not None
    if has_spatial:
        assert Y_spatial_dct15 is not None
        d_s = int(Y_spatial_dct15.shape[1])
        oof_first_s = np.zeros((n_stim, d_s), dtype=np.float64)
        oof_avg_s = np.zeros((n_stim, d_s), dtype=np.float64)
        oof_first_s_fc = np.zeros((n_stim, d_s), dtype=np.float64)
        oof_avg_s_fc = np.zeros((n_stim, d_s), dtype=np.float64)
    else:
        oof_first_s = None
        oof_avg_s = None
        oof_first_s_fc = None
        oof_avg_s_fc = None

    has_all = G_all_avg is not None and row_stim_indices is not None
    oof_all_g = np.zeros((len(row_stim_indices), d_g), dtype=np.float64) if has_all else None

    chosen_alphas_g: list[float] = []
    chosen_alphas_s: list[float] = []

    for f_pack in folds_pack["folds"]:
        tr = np.asarray(f_pack["train_stim_idx"], dtype=np.int64)
        te = np.asarray(f_pack["test_stim_idx"], dtype=np.int64)
        in_f = np.asarray(f_pack["inner_fold_of_train"], dtype=np.int64)

        G_tr = G_avg_avg[np.ix_(tr, tr)]
        G_te_avg = G_avg_avg[np.ix_(te, tr)]
        G_te_first = G_first_avg[np.ix_(te, tr)]

        if matched_capacity_k is not None:
            # Inner CV with training-fold-only unsupervised PCA inside EACH inner fold!
            uniq_in = np.unique(in_f)
            mse_g: dict[float, float] = {float(a): 0.0 for a in alphas}
            mse_s: dict[float, float] = {float(a): 0.0 for a in alphas}
            n_in_tot = 0
            for inf in uniq_in:
                iva = np.flatnonzero(in_f == inf)
                itr = np.flatnonzero(in_f != inf)
                K_itr, K_iva = _dual_unsupervised_pca_kernel(
                    G_tr[np.ix_(itr, itr)], G_tr[np.ix_(iva, itr)], int(matched_capacity_k)
                )
                pg = fit_predict_dual_kernel_ridge_multi_alpha(K_itr, K_iva, Y_global[tr[itr]], alphas=alphas)
                n_in_tot += len(iva)
                for a, yh in pg.items():
                    mse_g[float(a)] += float(np.sum((yh - Y_global[tr[iva]]) ** 2))
                if has_spatial:
                    assert Y_spatial_dct15 is not None
                    ps = fit_predict_dual_kernel_ridge_multi_alpha(K_itr, K_iva, Y_spatial_dct15[tr[itr]], alphas=alphas)
                    for a, yh in ps.items():
                        mse_s[float(a)] += float(np.sum((yh - Y_spatial_dct15[tr[iva]]) ** 2))
            best_ag = min(mse_g.keys(), key=lambda a: mse_g[a])
            K_tr_n, K_te_avg_n = _dual_unsupervised_pca_kernel(G_tr, G_te_avg, int(matched_capacity_k))
            _, K_te_first_n = _dual_unsupervised_pca_kernel(G_tr, G_te_first, int(matched_capacity_k))
            K_te_all_n = None
            if has_all:
                assert G_all_avg is not None and row_stim_indices is not None
                te_rows = expand_stimulus_mask_to_rows(row_stim_indices, te)
                _, K_te_all_n = _dual_unsupervised_pca_kernel(G_tr, G_all_avg[np.ix_(te_rows, tr)], int(matched_capacity_k))
            if has_spatial:
                best_as = min(mse_s.keys(), key=lambda a: mse_s[a])
        else:
            best_ag, _ = select_alpha_inner_cv_from_gram(G_tr, Y_global[tr], in_f, alphas=alphas)
            K_tr_n, K_te_avg_n, _ = _center_kernel_from_raw_gram(G_tr, G_te_avg)
            _, K_te_first_n, _ = _center_kernel_from_raw_gram(G_tr, G_te_first)
            K_te_all_n = None
            if has_all:
                assert G_all_avg is not None and row_stim_indices is not None
                te_rows = expand_stimulus_mask_to_rows(row_stim_indices, te)
                _, K_te_all_n, _ = _center_kernel_from_raw_gram(G_tr, G_all_avg[np.ix_(te_rows, tr)])
            if has_spatial:
                assert Y_spatial_dct15 is not None
                best_as, _ = select_alpha_inner_cv_from_gram(G_tr, Y_spatial_dct15[tr], in_f, alphas=alphas)

        chosen_alphas_g.append(float(best_ag))
        U_g, mu_g = _solve_dual_ridge_single_alpha(K_tr_n, Y_global[tr], best_ag)
        pred_avg_c = K_te_avg_n @ U_g
        pred_first_c = K_te_first_n @ U_g
        oof_avg_g_fc[te] = pred_avg_c
        oof_first_g_fc[te] = pred_first_c
        fold_mu_g[te] = mu_g
        oof_avg_g[te] = pred_avg_c + mu_g
        oof_first_g[te] = pred_first_c + mu_g
        if has_all and oof_all_g is not None and K_te_all_n is not None:
            assert row_stim_indices is not None
            te_rows = expand_stimulus_mask_to_rows(row_stim_indices, te)
            oof_all_g[te_rows] = K_te_all_n @ U_g + mu_g

        if has_spatial and oof_avg_s is not None and oof_first_s is not None:
            assert Y_spatial_dct15 is not None
            assert oof_avg_s_fc is not None and oof_first_s_fc is not None
            chosen_alphas_s.append(float(best_as))
            U_s, mu_s = _solve_dual_ridge_single_alpha(K_tr_n, Y_spatial_dct15[tr], best_as)
            ps_avg_c = K_te_avg_n @ U_s
            ps_first_c = K_te_first_n @ U_s
            oof_avg_s_fc[te] = ps_avg_c
            oof_first_s_fc[te] = ps_first_c
            oof_avg_s[te] = ps_avg_c + mu_s
            oof_first_s[te] = ps_first_c + mu_s

    return {
        "oof_first_global": oof_first_g,
        "oof_avg_global": oof_avg_g,
        "oof_first_global_fold_centered": oof_first_g_fc,
        "oof_avg_global_fold_centered": oof_avg_g_fc,
        "fold_intercepts_global": fold_mu_g,
        "oof_all_reps_global": oof_all_g,
        "oof_first_spatial_dct15": oof_first_s,
        "oof_avg_spatial_dct15": oof_avg_s,
        "oof_first_spatial_dct15_fold_centered": oof_first_s_fc,
        "oof_avg_spatial_dct15_fold_centered": oof_avg_s_fc,
        "chosen_alphas_global": chosen_alphas_g,
        "chosen_alphas_spatial": chosen_alphas_s,
    }


def _primal_weighted_ridge_multi_alpha(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    Y_tr: np.ndarray,
    weights_tr: np.ndarray,
    alphas: Sequence[float],
) -> dict[float, np.ndarray]:
    """Exact primal weighted ridge matching `_center_kernel_from_raw_gram` + dual kernel ridge to <1e-12."""
    w = np.asarray(weights_tr, dtype=np.float64)
    p = w / max(float(np.sum(w)), 1e-18)
    mu_x = (p @ X_tr)[None, :]
    mu_y = (p @ Y_tr)[None, :]
    Xc_tr = X_tr - mu_x
    Xc_te = X_te - mu_x
    scale = max(float(np.sum(p * np.sum(Xc_tr * Xc_tr, axis=1))), 1e-12)
    inv_sqrt = 1.0 / math.sqrt(scale)
    sw = np.sqrt(w)[:, None]
    Xw = sw * (Xc_tr * inv_sqrt)
    Xte_s = Xc_te * inv_sqrt
    Yw = sw * (Y_tr - mu_y)
    C = Xw.T @ Xw
    C = 0.5 * (C + C.T)
    R = Xw.T @ Yw
    lam, Q = _eigh_f64(C)
    lam = np.maximum(lam, 0.0)
    Qt_R = Q.T @ R
    Xte_Q = Xte_s @ Q
    out: dict[float, np.ndarray] = {}
    for a in alphas:
        af = float(a)
        out[af] = (Xte_Q * (1.0 / (lam + af))[None, :]) @ Qt_R + mu_y
    return out


def cross_fit_weighted_repetition_probe_from_gram(
    *,
    G_all_all: np.ndarray,
    G_avg_all: np.ndarray,
    first_row_indices: np.ndarray,
    row_stim_indices: np.ndarray,
    Y_global: np.ndarray,
    folds_pack: Mapping[str, Any],
    alphas: Sequence[float] = STAGE7_8_RIDGE_ALPHAS,
    X_all_primal: np.ndarray | None = None,
    X_avg_primal: np.ndarray | None = None,
) -> dict[str, Any]:
    """Secondary probe: fit on individual training-fold repetitions with equal total weight per stimulus.

    When `X_all_primal` (and `X_avg_primal`) is provided with `D <= 1024`, solves the mathematically
    identical primal `[D, D]` problem (~40x faster than `[N_rows, N_rows]` dual for D=768).
    """
    n_stim = int(Y_global.shape[0])
    d_g = int(Y_global.shape[1])
    row_stims = np.asarray(row_stim_indices, dtype=np.int64)
    first_rows = np.asarray(first_row_indices, dtype=np.int64)

    # Equal total weight 1.0 per stimulus -> weight per row = 1 / n_reps(stim)
    counts = np.bincount(row_stims, minlength=n_stim).astype(np.float64)
    row_weights = 1.0 / np.maximum(counts[row_stims], 1.0)

    use_primal = (
        X_all_primal is not None
        and X_avg_primal is not None
        and X_all_primal.ndim == 2
        and int(X_all_primal.shape[1]) <= 1024
    )
    X_all_64 = np.asarray(X_all_primal, dtype=np.float64) if use_primal else None
    X_avg_64 = np.asarray(X_avg_primal, dtype=np.float64) if use_primal else None

    oof_first_g = np.zeros((n_stim, d_g), dtype=np.float64)
    oof_avg_g = np.zeros((n_stim, d_g), dtype=np.float64)
    oof_first_g_fc = np.zeros((n_stim, d_g), dtype=np.float64)
    oof_avg_g_fc = np.zeros((n_stim, d_g), dtype=np.float64)
    fold_mu_g = np.zeros((n_stim, d_g), dtype=np.float64)
    chosen_alphas: list[float] = []

    for f_pack in folds_pack["folds"]:
        tr_stim = np.asarray(f_pack["train_stim_idx"], dtype=np.int64)
        te_stim = np.asarray(f_pack["test_stim_idx"], dtype=np.int64)
        in_f_stim = np.asarray(f_pack["inner_fold_of_train"], dtype=np.int64)

        tr_rows = expand_stimulus_mask_to_rows(row_stims, tr_stim)
        # Map each training row to its stimulus's inner fold
        stim_to_inf = np.full(n_stim, -1, dtype=np.int64)
        stim_to_inf[tr_stim] = in_f_stim
        in_f_rows = stim_to_inf[row_stims[tr_rows]]

        Y_tr_rows = Y_global[row_stims[tr_rows]]
        w_tr = row_weights[tr_rows]
        te_first_rows = first_rows[te_stim]

        if use_primal and X_all_64 is not None and X_avg_64 is not None:
            X_tr_rows = X_all_64[tr_rows]
            # Inner CV in primal [D, D] space (exact match to dual)
            uniq_in = np.unique(in_f_rows)
            mse_by_a = {float(a): 0.0 for a in alphas}
            for inf in uniq_in:
                va_m = in_f_rows == inf
                tr_m = ~va_m
                preds = _primal_weighted_ridge_multi_alpha(
                    X_tr_rows[tr_m], X_tr_rows[va_m], Y_tr_rows[tr_m], w_tr[tr_m], alphas
                )
                y_va = Y_tr_rows[va_m]
                for a, yh in preds.items():
                    mse_by_a[float(a)] += float(np.sum((yh - y_va) ** 2))
            best_a = min(mse_by_a.keys(), key=lambda a: mse_by_a[a])
            chosen_alphas.append(float(best_a))

            # Single Cholesky outer solve in [D, D]
            p = w_tr / max(float(np.sum(w_tr)), 1e-18)
            mu_x = (p @ X_tr_rows)[None, :]
            mu_y = (p @ Y_tr_rows)[None, :]
            Xc_tr = X_tr_rows - mu_x
            scale = max(float(np.sum(p * np.sum(Xc_tr * Xc_tr, axis=1))), 1e-12)
            inv_sqrt = 1.0 / math.sqrt(scale)
            sw = np.sqrt(w_tr)[:, None]
            Xw = sw * (Xc_tr * inv_sqrt)
            Yw = sw * (Y_tr_rows - mu_y)
            d = Xw.shape[1]
            A = Xw.T @ Xw
            A[np.diag_indices(d)] += float(best_a)
            B = np.linalg.solve(A, Xw.T @ Yw)
            pf_c = ((X_all_64[te_first_rows] - mu_x) * inv_sqrt) @ B
            pa_c = ((X_avg_64[te_stim] - mu_x) * inv_sqrt) @ B
            oof_first_g_fc[te_stim] = pf_c
            oof_avg_g_fc[te_stim] = pa_c
            fold_mu_g[te_stim] = mu_y
            oof_first_g[te_stim] = pf_c + mu_y
            oof_avg_g[te_stim] = pa_c + mu_y
            continue

        G_tr = G_all_all[np.ix_(tr_rows, tr_rows)]
        best_a, _ = select_alpha_inner_cv_from_gram(
            G_tr, Y_tr_rows, in_f_rows, alphas=alphas, weights_tr=w_tr
        )
        chosen_alphas.append(float(best_a))

        K_tr_n, K_te_first_n, _ = _center_kernel_from_raw_gram(
            G_tr, G_all_all[np.ix_(te_first_rows, tr_rows)], weights_tr=w_tr
        )
        _, K_te_avg_n, _ = _center_kernel_from_raw_gram(
            G_tr, G_avg_all[np.ix_(te_stim, tr_rows)], weights_tr=w_tr
        )
        U_w, mu_w = _solve_dual_ridge_single_alpha(K_tr_n, Y_tr_rows, best_a, weights_tr=w_tr)
        pf_c = K_te_first_n @ U_w
        pa_c = K_te_avg_n @ U_w
        oof_first_g_fc[te_stim] = pf_c
        oof_avg_g_fc[te_stim] = pa_c
        fold_mu_g[te_stim] = mu_w
        oof_first_g[te_stim] = pf_c + mu_w
        oof_avg_g[te_stim] = pa_c + mu_w

    return {
        "oof_first_global": oof_first_g,
        "oof_avg_global": oof_avg_g,
        "oof_first_global_fold_centered": oof_first_g_fc,
        "oof_avg_global_fold_centered": oof_avg_g_fc,
        "fold_intercepts_global": fold_mu_g,
        "chosen_alphas_global": chosen_alphas,
    }


# ---------------------------------------------------------------------------
# §6. Full-Gallery Visual Information Metrics (n = 1,144)
# ---------------------------------------------------------------------------


def evaluate_visual_predictions(
    pred_global: np.ndarray,
    gt_global: np.ndarray,
    train_fit_mean: np.ndarray,
    U_gt_pca: np.ndarray,
    *,
    pred_spatial_dct15: np.ndarray | None = None,
    gt_spatial_dct15: np.ndarray | None = None,
    oof_all_reps_global: np.ndarray | None = None,
    by_stim_rows: Sequence[Sequence[int]] | None = None,
    pca_bands: Sequence[tuple[int, int]] = STAGE7_8_PCA_BANDS,
    pred_centering_mean: np.ndarray | None = None,
    pred_spatial_dct15_fold_centered: np.ndarray | None = None,
    folds_pack: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute complete §6 metrics on the development gallery.

    Important Stage 7.9A fix for cross-validated probes:
    - When `pred_global` was produced by K-fold CV with a fold-specific target intercept `mu_g`,
      subtracting a single `train_fit_mean` leaves `mu_g - train_fit_mean`, which carries a
      negative correlation with the held-out fold (`te`) and positive correlation with the
      competing `80%` training-fold gallery (`tr`). Passing `pred_centering_mean=fold_mu_g`
      removes this fold-intercept bias for directional retrieval and PCA correlations while
      preserving native `mse` and `oos_r2` on `pred_global - gt_global`.
    - When `folds_pack` is provided, also computes strict within-held-out-fold retrieval
      (`infold_*`) comparing each held-out prediction exclusively against held-out targets
      in the same fold (`E_f` vs `E_f`), guaranteeing an exact `50.0%` chance floor.
    """
    mu = np.asarray(train_fit_mean, dtype=np.float64).reshape(1, -1)
    pred_raw = np.asarray(pred_global, dtype=np.float64)
    gt_raw = np.asarray(gt_global, dtype=np.float64)
    gc = gt_raw - mu
    if pred_centering_mean is not None:
        pc_mu = np.asarray(pred_centering_mean, dtype=np.float64)
        if pc_mu.ndim == 1:
            pc_mu = pc_mu.reshape(1, -1)
        pc_dir = pred_raw - pc_mu
    else:
        pc_dir = pred_raw - mu
    n = pc_dir.shape[0]

    pn_norm = np.linalg.norm(pc_dir, axis=1, keepdims=True)
    pn = np.where(pn_norm > 1e-12, pc_dir / np.maximum(pn_norm, 1e-12), 0.0)
    gn = gc / np.maximum(np.linalg.norm(gc, axis=1, keepdims=True), 1e-12)
    sim = pn @ gn.T
    diag = np.diag(sim)
    ranks = 1 + np.sum(sim > diag[:, None], axis=1)
    n_wins = np.sum(diag[:, None] > sim, axis=1) + 0.5 * (np.sum(diag[:, None] == sim, axis=1) - 1.0)
    two_way_per_stim = n_wins / float(max(n - 1, 1))

    # Native MSE / OOS R^2 ALWAYS evaluated on unmodified native predictions vs native targets
    diff_nat = pred_raw - gt_raw
    mse = float(np.mean(diff_nat ** 2))
    ss_res = float(np.sum(diff_nat ** 2))
    ss_tot = float(np.sum((gc - gc.mean(axis=0, keepdims=True)) ** 2))
    oos_r2 = float(1.0 - ss_res / max(ss_tot, 1e-18))

    # PCA band correlations (on fold-centered pc_dir) & native R^2
    U64 = np.asarray(U_gt_pca, dtype=np.float64)
    p_pca_dir = pc_dir @ U64
    p_pca_nat = (pred_raw - mu) @ U64
    g_pca = gc @ U64
    band_corrs: dict[str, float] = {}
    band_r2s: dict[str, float] = {}
    for lo, hi in pca_bands:
        key = f"{lo}_{hi}"
        pb = p_pca_dir[:, lo:hi]
        pb_nat = p_pca_nat[:, lo:hi]
        gb = g_pca[:, lo:hi]
        pb_c = pb - pb.mean(axis=0, keepdims=True)
        gb_c = gb - gb.mean(axis=0, keepdims=True)
        num = float(np.sum(pb_c * gb_c))
        den = float(np.sqrt(max(np.sum(pb_c ** 2) * np.sum(gb_c ** 2), 1e-24)))
        band_corrs[key] = float(num / den) if den > 1e-18 else 0.0
        b_res = float(np.sum((pb_nat - gb) ** 2))
        b_tot = float(np.sum((gb - gb.mean(axis=0, keepdims=True)) ** 2))
        band_r2s[key] = float(1.0 - b_res / max(b_tot, 1e-18))

    out: dict[str, Any] = {
        "n_gallery": int(n),
        "centered_cosine": float(np.mean(diag)),
        "mse": mse,
        "oos_r2": oos_r2,
        "top1": float(np.mean(ranks <= 1)),
        "top5": float(np.mean(ranks <= 5)),
        "top10": float(np.mean(ranks <= 10)),
        "median_rank": float(np.median(ranks)),
        "mean_rank": float(np.mean(ranks)),
        "pairwise_2way": float(np.mean(two_way_per_stim)),
        "pca_band_corr": band_corrs,
        "pca_band_r2": band_r2s,
        "per_stim_cosine": diag.astype(np.float64),
        "per_stim_2way": two_way_per_stim.astype(np.float64),
    }

    if folds_pack is not None:
        infold_tw_per_stim = np.zeros(n, dtype=np.float64)
        infold_cos_per_stim = np.zeros(n, dtype=np.float64)
        infold_t1_vals: list[float] = []
        infold_t10_vals: list[float] = []
        infold_band_corrs: dict[str, list[float]] = {f"{lo}_{hi}": [] for lo, hi in pca_bands}
        for f_pack in folds_pack["folds"]:
            te = np.asarray(f_pack["test_stim_idx"], dtype=np.int64)
            m_f = len(te)
            if m_f < 2:
                continue
            # Strictly compare held-out fold predictions against held-out fold targets only
            sf = pn[te] @ gn[te].T
            df = np.diag(sf)
            infold_cos_per_stim[te] = df
            wins_f = np.sum(df[:, None] > sf, axis=1) + 0.5 * (np.sum(df[:, None] == sf, axis=1) - 1.0)
            infold_tw_per_stim[te] = wins_f / float(max(m_f - 1, 1))
            rk_f = 1 + np.sum(sf > df[:, None], axis=1)
            infold_t1_vals.append(float(np.mean(rk_f <= 1)))
            infold_t10_vals.append(float(np.mean(rk_f <= 10)))
            for lo, hi in pca_bands:
                key = f"{lo}_{hi}"
                pbf = p_pca_dir[te, lo:hi]
                gbf = g_pca[te, lo:hi]
                pbf_c = pbf - pbf.mean(axis=0, keepdims=True)
                gbf_c = gbf - gbf.mean(axis=0, keepdims=True)
                num_f = float(np.sum(pbf_c * gbf_c))
                den_f = float(np.sqrt(max(np.sum(pbf_c ** 2) * np.sum(gbf_c ** 2), 1e-24)))
                infold_band_corrs[key].append(float(num_f / den_f) if den_f > 1e-18 else 0.0)
        out["infold_pairwise_2way"] = float(np.mean(infold_tw_per_stim))
        out["infold_centered_cosine"] = float(np.mean(infold_cos_per_stim))
        out["infold_top1"] = float(np.mean(infold_t1_vals)) if infold_t1_vals else 0.0
        out["infold_top10"] = float(np.mean(infold_t10_vals)) if infold_t10_vals else 0.0
        out["infold_pca_band_corr"] = {k: float(np.mean(v)) if v else 0.0 for k, v in infold_band_corrs.items()}
        out["per_stim_infold_2way"] = infold_tw_per_stim

    if pred_spatial_dct15 is not None and gt_spatial_dct15 is not None:
        ps_nat = np.asarray(pred_spatial_dct15, dtype=np.float64).reshape(n, 15, -1)
        ps_dir = (
            np.asarray(pred_spatial_dct15_fold_centered, dtype=np.float64).reshape(n, 15, -1)
            if pred_spatial_dct15_fold_centered is not None
            else ps_nat
        )
        gs = np.asarray(gt_spatial_dct15, dtype=np.float64).reshape(n, 15, -1)
        mode_corrs: dict[str, float] = {}
        s2_set = set(MODES_S2)
        s2_vals: list[float] = []
        for idx, (u, v) in enumerate(NON_DC_MODES_15):
            pm = ps_dir[:, idx, :]
            gm = gs[:, idx, :]
            pm_c = pm - pm.mean(axis=0, keepdims=True)
            gm_c = gm - gm.mean(axis=0, keepdims=True)
            den = float(np.sqrt(max(np.sum(pm_c ** 2) * np.sum(gm_c ** 2), 1e-24)))
            c = float(np.sum(pm_c * gm_c) / den) if den > 1e-18 else 0.0
            mode_corrs[f"({u},{v})"] = c
            if (u, v) in s2_set:
                s2_vals.append(c)
        # Full spatial flattened cosine (fold-centered when provided) & native OOS R^2
        psf_dir = ps_dir.reshape(n, -1)
        psf_nat = ps_nat.reshape(n, -1)
        gsf = gs.reshape(n, -1)
        psf_norm = np.linalg.norm(psf_dir, axis=1)
        gsf_norm = np.linalg.norm(gsf, axis=1)
        s_cos = float(
            np.mean(
                np.where(
                    (psf_norm > 1e-12) & (gsf_norm > 1e-12),
                    np.sum(psf_dir * gsf, axis=1) / np.maximum(psf_norm * gsf_norm, 1e-12),
                    0.0,
                )
            )
        )
        s_r2 = float(1.0 - np.sum((psf_nat - gsf) ** 2) / max(np.sum((gsf - gsf.mean(0, keepdims=True)) ** 2), 1e-18))
        out["spatial_cosine"] = s_cos
        out["spatial_oos_r2"] = s_r2
        out["spatial_dct_mode_corr"] = mode_corrs
        out["spatial_dct_mean_corr_15"] = float(np.mean(list(mode_corrs.values())))
        out["spatial_dct_mean_corr_s2_5modes"] = float(np.mean(s2_vals))

    if oof_all_reps_global is not None and by_stim_rows is not None:
        # Random-effects single-trial & averaged-trial reliability on OOF predictions
        row_stims = np.empty(len(oof_all_reps_global), dtype=np.int64)
        for si, rlist in enumerate(by_stim_rows):
            for r in rlist:
                row_stims[r] = si
        vd = decompose_repetition_variance(oof_all_reps_global, row_stims)
        out["oof_single_trial_reliability"] = float(vd["single_trial_reliability"])
        out["oof_avg_trial_reliability"] = float(vd["averaged_trial_reliability"])

    return out


def run_cv_probe_null_controls(
    *,
    G_avg_avg: np.ndarray,
    Y_global: np.ndarray,
    train_fit_mean: np.ndarray,
    U_gt_pca: np.ndarray,
    folds_pack: Mapping[str, Any],
    alphas: Sequence[float] = STAGE7_8_RIDGE_ALPHAS,
    gaussian_dim: int = 768,
    seed: int = 20260791,
) -> dict[str, Any]:
    """Run all four explicit Stage 7.9A CV probe verification controls side-by-side.

    Controls:
      1. `constant_fold_mean`: oof[te] = Y[tr].mean(0)
      2. `random_gaussian_features`: i.i.d. N(0, 1) features through identical nested ridge CV
      3. `permuted_stimulus_labels`: real Gram matrix with permuted stimulus target rows before ridge
      4. `within_fold_retrieval`: every control evaluated both under the legacy full-gallery
         `train_fit_mean` centering AND under fixed (`fold_centered` + `infold`) scoring.
    """
    rng = np.random.default_rng(int(seed))
    n_stim, d_y = Y_global.shape

    def _summarize(oof_raw: np.ndarray, fold_mu: np.ndarray) -> dict[str, float]:
        legacy = evaluate_visual_predictions(
            oof_raw, Y_global, train_fit_mean, U_gt_pca, folds_pack=folds_pack
        )
        fixed = evaluate_visual_predictions(
            oof_raw, Y_global, train_fit_mean, U_gt_pca,
            pred_centering_mean=fold_mu, folds_pack=folds_pack,
        )
        return {
            "legacy_full_gallery_2way": float(legacy["pairwise_2way"]),
            "legacy_full_gallery_cos": float(legacy["centered_cosine"]),
            "legacy_infold_2way": float(legacy["infold_pairwise_2way"]),
            "fixed_fold_centered_full_gallery_2way": float(fixed["pairwise_2way"]),
            "fixed_fold_centered_cos": float(fixed["centered_cosine"]),
            "fixed_infold_2way": float(fixed["infold_pairwise_2way"]),
            "oos_r2": float(fixed["oos_r2"]),
        }

    # 1. Constant fold-mean predictions
    oof_const = np.zeros((n_stim, d_y), dtype=np.float64)
    for f_pack in folds_pack["folds"]:
        tr = np.asarray(f_pack["train_stim_idx"], dtype=np.int64)
        te = np.asarray(f_pack["test_stim_idx"], dtype=np.int64)
        oof_const[te] = Y_global[tr].mean(axis=0, keepdims=True)
    res_const = _summarize(oof_const, oof_const)

    # 2. Random Gaussian input features through identical nested ridge CV
    X_rand = rng.standard_normal((n_stim, int(gaussian_dim))).astype(np.float64)
    G_rand = X_rand @ X_rand.T
    fit_rand = cross_fit_visual_probe_from_grams(
        G_avg_avg=G_rand, G_first_avg=G_rand, Y_global=Y_global,
        Y_spatial_dct15=None, folds_pack=folds_pack, alphas=alphas,
    )
    res_rand = _summarize(fit_rand["oof_avg_global"], fit_rand["fold_intercepts_global"])

    # 3. Permuted stimulus assignments before ridge fitting
    perm = rng.permutation(n_stim)
    G_perm = G_avg_avg[np.ix_(perm, perm)]
    fit_perm = cross_fit_visual_probe_from_grams(
        G_avg_avg=G_perm, G_first_avg=G_perm, Y_global=Y_global,
        Y_spatial_dct15=None, folds_pack=folds_pack, alphas=alphas,
    )
    res_perm = _summarize(fit_perm["oof_avg_global"], fit_perm["fold_intercepts_global"])

    return {
        "constant_fold_mean": res_const,
        "random_gaussian_features": res_rand,
        "permuted_stimulus_labels": res_perm,
    }


def paired_stimulus_bootstrap_ci(
    cand_by_subject: Mapping[str, np.ndarray],
    base_by_subject: Mapping[str, np.ndarray],
    *,
    n_boot: int = 4096,
    seed: int = 20260783,
) -> dict[str, Any]:
    """Stimulus-clustered paired bootstrap CI for macro difference `cand - base` across subjects."""
    subjects = sorted(cand_by_subject.keys())
    per_s_diffs = np.stack(
        [np.asarray(cand_by_subject[s], dtype=np.float64) - np.asarray(base_by_subject[s], dtype=np.float64) for s in subjects],
        axis=0,
    )  # [S, N_stim]
    stim_macro_diff = np.mean(per_s_diffs, axis=0)  # [N_stim]
    n_stim = len(stim_macro_diff)
    obs = float(np.mean(stim_macro_diff))

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n_stim, size=(int(n_boot), n_stim))
    boot_means = np.mean(stim_macro_diff[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    # Two-sided bootstrap p-value testing H0: diff == 0
    p_two = float(2.0 * min(np.mean(boot_means <= 0.0), np.mean(boot_means >= 0.0)))
    p_two = min(max(p_two, 1.0 / float(n_boot + 1)), 1.0)

    per_subj_mean = {s: float(np.mean(per_s_diffs[i])) for i, s in enumerate(subjects)}
    n_improved = int(sum(1 for v in per_subj_mean.values() if v > 0.0))
    return {
        "delta_macro": obs,
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "p_two_sided_boot": p_two,
        "n_subjects_improved": n_improved,
        "n_subjects_total": len(subjects),
        "per_subject_delta": per_subj_mean,
    }


def benjamini_hochberg_fdr(p_values: Mapping[str, float]) -> dict[str, float]:
    """Benjamini-Hochberg FDR-adjusted q-values."""
    keys = list(p_values.keys())
    m = len(keys)
    if m == 0:
        return {}
    order = sorted(range(m), key=lambda i: float(p_values[keys[i]]))
    q = [0.0] * m
    running = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = order[rank_rev]
        p = float(p_values[keys[idx]])
        val = min(running, p * float(m) / float(rank_rev + 1))
        running = val
        q[idx] = min(max(val, 0.0), 1.0)
    return {keys[i]: float(q[i]) for i in range(m)}


# ---------------------------------------------------------------------------
# §11. Deterministic Low-Level RGB Descriptors & Matched-Distractor Retrieval
# ---------------------------------------------------------------------------


def extract_low_level_rgb_descriptors(rgb_01: torch.Tensor | np.ndarray) -> tuple[np.ndarray, tuple[str, ...]]:
    """Compute 20 deterministic low-level visual descriptors directly from `[N, 3, H, W]` RGB in `[0, 1]`.

    Foreground occupancy method (documented deterministic baseline):
      - Compute the per-image median RGB of the 12-pixel outer border ring as background prototype.
      - Mark a pixel as foreground if Euclidean RGB distance from the border prototype > 0.18
        OR Sobel luminance gradient magnitude > 0.10.
      - Return the fraction of foreground pixels in `[0, 1]`.
    """
    if isinstance(rgb_01, torch.Tensor):
        arr = rgb_01.detach().cpu().numpy().astype(np.float64)
    else:
        arr = np.asarray(rgb_01, dtype=np.float64)
    if arr.ndim != 4 or arr.shape[1] != 3:
        raise ValueError(f"Expected [N, 3, H, W] RGB tensor in [0, 1], got {arr.shape}")
    arr = np.clip(arr, 0.0, 1.0)
    n, _, h, w = arr.shape

    r = arr[:, 0]
    g = arr[:, 1]
    b = arr[:, 2]
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b  # [N, H, W]

    mean_r = r.mean(axis=(1, 2))
    mean_g = g.mean(axis=(1, 2))
    mean_b = b.mean(axis=(1, 2))
    mean_luma = luma.mean(axis=(1, 2))
    luma_std = luma.std(axis=(1, 2))

    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    sat = np.where(cmax > 1e-8, (cmax - cmin) / np.maximum(cmax, 1e-8), 0.0)
    mean_sat = sat.mean(axis=(1, 2))

    # Hasler & Susstrunk (2003) colorfulness
    rg = r - g
    yb = 0.5 * (r + g) - b
    colorfulness = np.sqrt(rg.std(axis=(1, 2)) ** 2 + yb.std(axis=(1, 2)) ** 2) + 0.3 * np.sqrt(
        rg.mean(axis=(1, 2)) ** 2 + yb.mean(axis=(1, 2)) ** 2
    )

    # Grayscale Shannon entropy (64-bin histogram)
    ent = np.empty(n, dtype=np.float64)
    for i in range(n):
        hist, _ = np.histogram(luma[i], bins=64, range=(0.0, 1.0))
        p = hist.astype(np.float64) / max(float(hist.sum()), 1.0)
        nz = p[p > 0.0]
        ent[i] = float(-np.sum(nz * np.log2(nz)))

    # Sobel horizontal & vertical gradients (normalized by 4.0 so max step edge = 1.0)
    pad = np.pad(luma, ((0, 0), (1, 1), (1, 1)), mode="edge")
    gx = (
        (pad[:, :-2, 2:] + 2.0 * pad[:, 1:-1, 2:] + pad[:, 2:, 2:])
        - (pad[:, :-2, :-2] + 2.0 * pad[:, 1:-1, :-2] + pad[:, 2:, :-2])
    ) / 4.0
    gy = (
        (pad[:, 2:, :-2] + 2.0 * pad[:, 2:, 1:-1] + pad[:, 2:, 2:])
        - (pad[:, :-2, :-2] + 2.0 * pad[:, :-2, 1:-1] + pad[:, :-2, 2:])
    ) / 4.0
    gmag = np.sqrt(gx * gx + gy * gy)
    sobel_edge_energy = (gx * gx + gy * gy).mean(axis=(1, 2))
    edge_density = (gmag > 0.15).mean(axis=(1, 2))
    horiz_grad_energy = (gx * gx).mean(axis=(1, 2))
    vert_grad_energy = (gy * gy).mean(axis=(1, 2))

    # 2D FFT radial power fractions (low < 0.10, mid [0.10, 0.30), high >= 0.30 of Nyquist)
    fy = np.fft.fftfreq(h)[:, None] * 2.0  # [-1, 1]
    fx = np.fft.fftfreq(w)[None, :] * 2.0  # [-1, 1]
    rad = np.sqrt(fx * fx + fy * fy)
    m_low = (rad > 0.0) & (rad < 0.10)
    m_mid = (rad >= 0.10) & (rad < 0.30)
    m_high = rad >= 0.30

    luma_zm = luma - luma.mean(axis=(1, 2), keepdims=True)
    pwr = np.abs(np.fft.fft2(luma_zm)) ** 2
    tot_p = np.maximum(pwr[:, rad > 0.0].sum(axis=1), 1e-18)
    fft_low = pwr[:, m_low].sum(axis=1) / tot_p
    fft_mid = pwr[:, m_mid].sum(axis=1) / tot_p
    fft_high = pwr[:, m_high].sum(axis=1) / tot_p

    # Central (inner 50% box) vs peripheral contrast & luminance difference
    y0, y1 = h // 4, h - h // 4
    x0, x1 = w // 4, w - w // 4
    c_mask = np.zeros((h, w), dtype=bool)
    c_mask[y0:y1, x0:x1] = True
    p_mask = ~c_mask
    c_luma = luma[:, c_mask]
    p_luma = luma[:, p_mask]
    center_vs_periph_contrast = c_luma.std(axis=1) - p_luma.std(axis=1)
    center_vs_periph_luma = c_luma.mean(axis=1) - p_luma.mean(axis=1)

    # Edge-weighted horizontal & vertical center of mass in [-1, 1]
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float64)[None, :]
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float64)[:, None]
    w_sum = np.maximum(gmag.sum(axis=(1, 2)), 1e-12)
    edge_com_x = (gmag * xs[None, :, :]).sum(axis=(1, 2)) / w_sum
    edge_com_y = (gmag * ys[None, :, :]).sum(axis=(1, 2)) / w_sum

    # Deterministic border-distance + edge foreground occupancy
    bw = max(1, min(12, h // 8, w // 8))
    b_mask = np.ones((h, w), dtype=bool)
    b_mask[bw : h - bw, bw : w - bw] = False
    border_rgb = arr[:, :, b_mask]  # [N, 3, n_border]
    bg_proto = np.median(border_rgb, axis=2)  # [N, 3]
    dist = np.sqrt(np.sum((arr - bg_proto[:, :, None, None]) ** 2, axis=1))  # [N, H, W]
    fg_occ = ((dist > 0.18) | (gmag > 0.10)).mean(axis=(1, 2))

    feats = np.stack(
        [
            mean_r,
            mean_g,
            mean_b,
            mean_luma,
            luma_std,
            mean_sat,
            colorfulness,
            ent,
            sobel_edge_energy,
            edge_density,
            horiz_grad_energy,
            vert_grad_energy,
            fft_low,
            fft_mid,
            fft_high,
            center_vs_periph_contrast,
            center_vs_periph_luma,
            edge_com_x,
            edge_com_y,
            fg_occ,
        ],
        axis=1,
    )
    return feats, DESCRIPTOR_NAMES


def cross_fit_descriptor_predictability_from_gram(
    *,
    G_avg_avg: np.ndarray,
    G_first_avg: np.ndarray,
    descriptors: np.ndarray,
    descriptor_names: Sequence[str],
    folds_pack: Mapping[str, Any],
    alphas: Sequence[float] = STAGE7_8_RIDGE_ALPHAS,
) -> dict[str, Any]:
    """Cross-fitted linear probe predicting standardized RGB descriptors (train-fold standardization ONLY)."""
    D_raw = np.asarray(descriptors, dtype=np.float64)
    n_stim, n_desc = D_raw.shape
    oof_first_z = np.zeros((n_stim, n_desc), dtype=np.float64)
    oof_avg_z = np.zeros((n_stim, n_desc), dtype=np.float64)
    oof_true_z = np.zeros((n_stim, n_desc), dtype=np.float64)

    for f_pack in folds_pack["folds"]:
        tr = np.asarray(f_pack["train_stim_idx"], dtype=np.int64)
        te = np.asarray(f_pack["test_stim_idx"], dtype=np.int64)
        in_f = np.asarray(f_pack["inner_fold_of_train"], dtype=np.int64)

        # Standardize descriptors strictly using outer training fold mean & std!
        mu = D_raw[tr].mean(axis=0, keepdims=True)
        sd = np.maximum(D_raw[tr].std(axis=0, keepdims=True), 1e-8)
        Y_tr_z = (D_raw[tr] - mu) / sd
        Y_te_z = (D_raw[te] - mu) / sd
        oof_true_z[te] = Y_te_z

        G_tr = G_avg_avg[np.ix_(tr, tr)]
        best_a, _ = select_alpha_inner_cv_from_gram(G_tr, Y_tr_z, in_f, alphas=alphas)
        K_tr_n, K_te_avg_n, _ = _center_kernel_from_raw_gram(G_tr, G_avg_avg[np.ix_(te, tr)])
        _, K_te_first_n, _ = _center_kernel_from_raw_gram(G_tr, G_first_avg[np.ix_(te, tr)])
        oof_avg_z[te] = fit_predict_dual_kernel_ridge_multi_alpha(K_tr_n, K_te_avg_n, Y_tr_z, alphas=(best_a,))[best_a]
        oof_first_z[te] = fit_predict_dual_kernel_ridge_multi_alpha(K_tr_n, K_te_first_n, Y_tr_z, alphas=(best_a,))[best_a]

    def _score(yhat_z: np.ndarray) -> dict[str, Any]:
        per_desc: dict[str, dict[str, float]] = {}
        rs: list[float] = []
        r2s: list[float] = []
        for j, name in enumerate(descriptor_names):
            yp = yhat_z[:, j]
            yt = oof_true_z[:, j]
            yp_c = yp - yp.mean()
            yt_c = yt - yt.mean()
            r = float(np.sum(yp_c * yt_c) / np.sqrt(max(np.sum(yp_c ** 2) * np.sum(yt_c ** 2), 1e-24)))
            r2 = float(1.0 - np.sum((yp - yt) ** 2) / max(np.sum((yt - yt.mean()) ** 2), 1e-18))
            per_desc[str(name)] = {"pearson_r": r, "oos_r2": r2}
            rs.append(r)
            r2s.append(r2)
        return {
            "mean_pearson_r": float(np.mean(rs)),
            "mean_oos_r2": float(np.mean(r2s)),
            "per_descriptor": per_desc,
        }

    return {"first": _score(oof_first_z), "avg": _score(oof_avg_z)}


def build_matched_distractor_sets(
    descriptors: np.ndarray,
    descriptor_names: Sequence[str],
    stimulus_ids: Sequence[str],
    *,
    stimulus_concepts: Sequence[str] | None = None,
    exclude_same_concept: bool = False,
    k_distractors: int = 20,
    seed: int = 20260784,
) -> dict[str, np.ndarray]:
    """Build deterministic `[N, k_distractors]` candidate index matrices for all 4 matched-distractor regimes.

    Guarantees:
      - Exact stimulus identity `i` is NEVER in `candidates[i]`.
      - When `exclude_same_concept=True` and `stimulus_concepts` is given, NO candidate shares
        `stimulus_concepts[i]`.
      - Identical distractor sets are shared across all model variants.
    """
    D = np.asarray(descriptors, dtype=np.float64)
    n = int(D.shape[0])
    ids = [str(s) for s in stimulus_ids]
    if len(ids) != n:
        raise ValueError(f"stimulus_ids length {len(ids)} != descriptors rows {n}")
    concepts = [str(c) for c in stimulus_concepts] if stimulus_concepts is not None else None
    if exclude_same_concept and concepts is None:
        raise ValueError("stimulus_concepts must be provided when exclude_same_concept=True")

    # Standardize descriptors over the gallery for Euclidean neighbor distance
    mu = D.mean(axis=0, keepdims=True)
    sd = np.maximum(D.std(axis=0, keepdims=True), 1e-8)
    Z = (D - mu) / sd
    name_to_idx = {str(nm): idx for idx, nm in enumerate(descriptor_names)}

    eligible_mask = np.ones((n, n), dtype=bool)
    np.fill_diagonal(eligible_mask, False)
    if exclude_same_concept and concepts is not None:
        c_arr = np.asarray(concepts)
        eligible_mask &= (c_arr[:, None] != c_arr[None, :])

    sets: dict[str, np.ndarray] = {}

    # 1. Random distractors
    rng = np.random.default_rng(int(seed) + (1000 if exclude_same_concept else 0))
    rand_mat = np.empty((n, int(k_distractors)), dtype=np.int64)
    for i in range(n):
        elig = np.flatnonzero(eligible_mask[i])
        if len(elig) < int(k_distractors):
            raise ValueError(f"Stimulus {ids[i]} has only {len(elig)} eligible distractors < {k_distractors}")
        rand_mat[i] = rng.choice(elig, size=int(k_distractors), replace=False)
    sets["random"] = rand_mat

    # 2–4. Closest k_distractors in standardized descriptor subspaces
    for regime, cols in DESCRIPTOR_SUBSETS.items():
        c_idx = [name_to_idx[c] for c in cols]
        sub = Z[:, c_idx]
        # Squared Euclidean distance matrix [N, N]
        sq = np.sum(sub ** 2, axis=1)
        dist2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (sub @ sub.T), 0.0)
        dist2[~eligible_mask] = np.inf
        mat = np.empty((n, int(k_distractors)), dtype=np.int64)
        for i in range(n):
            # argpartition + deterministic tie-breaking by index
            order = np.argsort(dist2[i], kind="mergesort")[: int(k_distractors)]
            if not np.all(np.isfinite(dist2[i, order])):
                raise ValueError(f"Insufficient finite eligible distractors for stimulus {ids[i]} in {regime}")
            mat[i] = order
        sets[regime] = mat

    return sets


def evaluate_matched_distractor_retrieval(
    pred_global: np.ndarray,
    gt_global: np.ndarray,
    train_fit_mean: np.ndarray,
    distractor_sets: Mapping[str, np.ndarray],
    *,
    n_shuffle: int = 50,
    seed: int = 20260785,
) -> dict[str, Any]:
    """Evaluate 21-way (1 target + 20 distractors) DINO identification + stimulus-shuffled controls."""
    mu = np.asarray(train_fit_mean, dtype=np.float64).reshape(1, -1)
    pc = np.asarray(pred_global, dtype=np.float64) - mu
    gc = np.asarray(gt_global, dtype=np.float64) - mu
    pn = pc / np.maximum(np.linalg.norm(pc, axis=1, keepdims=True), 1e-12)
    gn = gc / np.maximum(np.linalg.norm(gc, axis=1, keepdims=True), 1e-12)
    sim = pn @ gn.T  # [N, N]
    n = sim.shape[0]
    row_idx = np.arange(n)[:, None]

    def _score_matrix_on_sets(S: np.ndarray, dist_idx: np.ndarray) -> dict[str, float]:
        t_sim = np.diag(S)[:, None]  # [N, 1]
        d_sim = S[row_idx, dist_idx]  # [N, K]
        k = d_sim.shape[1]
        wins = np.sum(t_sim > d_sim, axis=1) + 0.5 * np.sum(t_sim == d_sim, axis=1)
        two_way = float(np.mean(wins / float(k)))
        ranks = 1 + np.sum(d_sim > t_sim, axis=1)
        return {
            "pairwise_2way": two_way,
            "top1_of_21": float(np.mean(ranks == 1)),
            "mean_rank": float(np.mean(ranks)),
            "median_rank": float(np.median(ranks)),
        }

    rng = np.random.default_rng(int(seed))
    results: dict[str, Any] = {}
    for regime, dist_idx in distractor_sets.items():
        real = _score_matrix_on_sets(sim, dist_idx)
        shuf_2w, shuf_t1, shuf_mr = [], [], []
        for _ in range(int(n_shuffle)):
            perm = rng.permutation(n)
            sc = _score_matrix_on_sets(sim[perm], dist_idx)
            shuf_2w.append(sc["pairwise_2way"])
            shuf_t1.append(sc["top1_of_21"])
            shuf_mr.append(sc["mean_rank"])
        results[str(regime)] = {
            **real,
            "shuffled_control": {
                "n_shuffle": int(n_shuffle),
                "pairwise_2way_mean": float(np.mean(shuf_2w)),
                "pairwise_2way_std": float(np.std(shuf_2w)),
                "top1_of_21_mean": float(np.mean(shuf_t1)),
                "mean_rank_mean": float(np.mean(shuf_mr)),
            },
        }
    return results


__all__ = [
    "DESCRIPTOR_NAMES",
    "DESCRIPTOR_SUBSETS",
    "NON_DC_MODES_15",
    "STAGE7_8_COV_KS",
    "STAGE7_8_MATCHED_CAPACITY_K",
    "STAGE7_8_N_INNER_FOLDS",
    "STAGE7_8_N_OUTER_FOLDS",
    "STAGE7_8_RIDGE_ALPHAS",
    "assert_zero_sealed_access",
    "benjamini_hochberg_fdr",
    "build_matched_distractor_sets",
    "cross_fit_descriptor_predictability_from_gram",
    "cross_fit_visual_probe_from_grams",
    "cross_fit_weighted_repetition_probe_from_gram",
    "cross_repetition_covariance_audit_dual",
    "evaluate_matched_distractor_retrieval",
    "evaluate_visual_predictions",
    "expand_stimulus_mask_to_rows",
    "extract_low_level_rgb_descriptors",
    "fit_predict_dual_kernel_ridge_multi_alpha",
    "fit_predict_primal_ridge_reference",
    "holm_bonferroni_adjust",
    "make_stimulus_disjoint_folds",
    "paired_stimulus_bootstrap_ci",
    "select_alpha_inner_cv_from_gram",
]
