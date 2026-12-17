"""Stage 7.0 — Representation predictability audit, visual subspace comparison, and continuation probes.

Implements:
- Electrode-preserving train-only PCA compression for high-dimensional UBM token tensors.
- Multi-alpha SVD ridge regression with strict `dev_select`-only hyperparameter selection
  and image-grouped K-fold out-of-fold predictions (zero stimulus leakage).
- Global, multi-scale spatial (2x2, 4x4, 8x8, 16x16), within-image patch localization,
  matched-minus-shuffled, incremental beyond-global, and time-resolved raw EEG probes.
- Visual dimensionality reduction comparison: PCA-256, PCA-512, RRR-128, RRR-256, PLS-128
  with balanced image/subject weighting, image-grouped cross-fitting, and exact inverse.
- Frozen DINO continuation feasibility testing under all five required input regimes
  (exact GT, PCA-projected, GT global + coarse spatial, OOF empirically corrupted, and
  actual ridge-predicted tokens).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from mindseye.models.dino_continuation import (
    DINO_GRID_SIZE,
    FrozenDINOContinuation,
    assemble_dino_hidden_state,
    split_dino_hidden_state,
)
from mindseye.stage6_2_rae import derange_by_image_id
from mindseye.stage7_targets import (
    decompose_dino_patches,
    enforce_zero_spatial_mean,
    pool_spatial_residuals,
    recompose_dino_patches,
    upsample_spatial_grid_tokens,
)

RIDGE_ALPHAS: tuple[float, ...] = (
    1e-2,
    1e-1,
    1.0,
    10.0,
    100.0,
    1e3,
    1e4,
    1e5,
    1e6,
)

SUBSPACE_CONFIGS: tuple[tuple[str, int], ...] = (
    ("pca", 256),
    ("pca", 512),
    ("rrr", 128),
    ("rrr", 256),
    ("pls", 128),
)


# ---------------------------------------------------------------------------
# Image-grouped K-fold splitting & balanced weighting (zero stimulus leakage)
# ---------------------------------------------------------------------------


def build_image_grouped_folds(
    image_ids: Sequence[str],
    n_folds: int = 5,
    seed: int = 33,
) -> list[np.ndarray]:
    """Assign trials to K folds such that all repeats of an image stay in one fold."""
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    ids = [str(i) for i in image_ids]
    unique_ids = sorted(set(ids))
    if len(unique_ids) < n_folds:
        raise ValueError(
            f"Cannot build {n_folds} image-grouped folds from only {len(unique_ids)} unique images."
        )
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(len(unique_ids))
    img_to_fold: dict[str, int] = {}
    for rank, u_idx in enumerate(perm.tolist()):
        img_to_fold[unique_ids[u_idx]] = rank % n_folds

    folds: list[list[int]] = [[] for _ in range(n_folds)]
    for trial_idx, iid in enumerate(ids):
        folds[img_to_fold[iid]].append(trial_idx)
    return [np.asarray(f, dtype=np.int64) for f in folds]


def compute_balanced_sample_weights(
    image_ids: Sequence[str],
    subject_ids: Sequence[str] | None = None,
) -> np.ndarray:
    """Inverse-frequency weights balancing repeated images and subjects (mean weight = 1)."""
    n = len(image_ids)
    if n == 0:
        return np.zeros((0,), dtype=np.float64)
    subjs = [str(s) for s in subject_ids] if subject_ids is not None else ["s0"] * n
    if len(subjs) != n:
        raise ValueError("subject_ids length mismatch with image_ids")

    subj_counts: dict[str, int] = {}
    pair_counts: dict[tuple[str, str], int] = {}
    for s, img in zip(subjs, image_ids):
        subj_counts[s] = subj_counts.get(s, 0) + 1
        key = (s, str(img))
        pair_counts[key] = pair_counts.get(key, 0) + 1

    # Equal total weight per unique (subject, image) pair and equal weight per subject
    unique_imgs_per_subj: dict[str, int] = {}
    for s, _img in pair_counts:
        unique_imgs_per_subj[s] = unique_imgs_per_subj.get(s, 0) + 1

    weights = np.empty(n, dtype=np.float64)
    for idx, (s, img) in enumerate(zip(subjs, image_ids)):
        w_pair = 1.0 / float(pair_counts[(s, str(img))])
        w_subj = 1.0 / float(unique_imgs_per_subj[s])
        weights[idx] = w_pair * w_subj
    mean_w = float(weights.mean())
    if mean_w > 0:
        weights /= mean_w
    return weights


# ---------------------------------------------------------------------------
# Electrode-preserving train-only PCA compression for UBM tokens [N, 63, D]
# ---------------------------------------------------------------------------


@dataclass
class ElectrodePreservingPCA:
    """Per-electrode train-only PCA preserving electrode identity and ordering.

    Maps [N, C, D] -> [N, C * k_per_electrode] strictly using train_fit statistics.
    """

    means: torch.Tensor  # [C, D] float32
    components: torch.Tensor  # [C, D, k] float32
    feat_mean: torch.Tensor  # [C * k] float32
    feat_std: torch.Tensor  # [C * k] float32
    n_channels: int
    in_dim: int
    k_per_electrode: int

    @classmethod
    def fit(
        cls,
        tokens_train: torch.Tensor,
        *,
        k_per_electrode: int = 32,
        eps: float = 1e-6,
        device: torch.device | str | None = None,
    ) -> "ElectrodePreservingPCA":
        """Fit per-electrode PCA exclusively on train_fit tokens [N, C, (1,) D]."""
        dev = torch.device(device) if device is not None else torch.device("cpu")
        x = _squeeze_ubm_tokens(tokens_train).to(dtype=torch.float32, device="cpu")
        n, c, d = x.shape
        k = min(int(k_per_electrode), d, max(1, n - 1))
        means = torch.empty((c, d), dtype=torch.float32)
        comps = torch.empty((c, d, k), dtype=torch.float32)
        proj_chunks: list[torch.Tensor] = []

        for ch in range(c):
            xc = x[:, ch, :].to(device=dev, dtype=torch.float32)  # [N, D]
            mu = xc.mean(dim=0)
            xc_centered = xc - mu
            # Thin SVD on [N, D] (or covariance eigendecomp if N >> D for speed)
            if n >= d:
                cov = (xc_centered.T @ xc_centered) / float(max(1, n - 1))
                eigvals, eigvecs = torch.linalg.eigh(cov.to(dtype=torch.float64))
                order = torch.argsort(eigvals, descending=True)[:k]
                basis = eigvecs[:, order].to(dtype=torch.float32)
            else:
                _u, _s, vh = torch.linalg.svd(xc_centered.to(dtype=torch.float64), full_matrices=False)
                basis = vh[:k, :].T.to(dtype=torch.float32)
            means[ch] = mu.detach().cpu()
            comps[ch] = basis.detach().cpu()
            proj_chunks.append((xc_centered @ basis).detach().cpu())

        z = torch.cat(proj_chunks, dim=1)  # [N, C * k]
        feat_mean = z.mean(dim=0)
        feat_std = torch.clamp(z.std(dim=0, unbiased=False), min=float(eps))
        return cls(
            means=means,
            components=comps,
            feat_mean=feat_mean,
            feat_std=feat_std,
            n_channels=c,
            in_dim=d,
            k_per_electrode=k,
        )

    def transform(self, tokens: torch.Tensor) -> torch.Tensor:
        """Transform [N, C, (1,) D] -> [N, C * k] using frozen train-only statistics."""
        x = _squeeze_ubm_tokens(tokens).to(dtype=torch.float32, device=self.means.device)
        if int(x.shape[1]) != self.n_channels or int(x.shape[2]) != self.in_dim:
            raise ValueError(
                f"Expected shape (N, {self.n_channels}, {self.in_dim}), got {tuple(x.shape)}"
            )
        xc = x - self.means.unsqueeze(0)  # [N, C, D]
        # Batched per-channel projection preserving exact electrode ordering
        proj = torch.einsum("ncd,cdk->nck", xc, self.components).reshape(x.shape[0], -1)
        return (proj - self.feat_mean) / self.feat_std


def _squeeze_ubm_tokens(tokens: torch.Tensor) -> torch.Tensor:
    if tokens.ndim == 4 and int(tokens.shape[2]) == 1:
        return tokens.squeeze(2)
    if tokens.ndim == 3:
        return tokens
    raise ValueError(f"Expected UBM tokens [N, C, 1, D] or [N, C, D], got {tuple(tokens.shape)}")


# ---------------------------------------------------------------------------
# Fast SVD Multi-Alpha Ridge Solver (supports GPU & streaming targets)
# ---------------------------------------------------------------------------


@dataclass
class SVDRidgeDesign:
    """Pre-factored SVD of centered train features X_tr = U diag(S) V^T."""

    x_mean: torch.Tensor  # [P]
    u: torch.Tensor  # [N_tr, r]
    s: torch.Tensor  # [r]
    vt: torch.Tensor  # [r, P]
    n_samples: int
    n_features: int

    @classmethod
    def fit(
        cls,
        x_train: torch.Tensor,
        *,
        device: torch.device | str | None = None,
    ) -> "SVDRidgeDesign":
        dev = torch.device(device) if device is not None else x_train.device
        x = x_train.to(device=dev, dtype=torch.float32)
        x_mean = x.mean(dim=0)
        xc = x - x_mean
        n, p = int(xc.shape[0]), int(xc.shape[1])
        if n >= p and p >= 32:
            # Exact float64 Gram eigendecomposition: 100-500x faster than cuSOLVER gesvd
            # for tall design matrices [N, P] (N >> P), and exact to <1e-6 for ridge (alpha >= 1).
            xc64 = xc.to(dtype=torch.float64)
            gram = xc64.T @ xc64
            eigvals, eigvecs = torch.linalg.eigh(gram)
            order = torch.argsort(eigvals, descending=True)
            eigvals = eigvals[order]
            eigvecs = eigvecs[:, order]
            max_ev = float(eigvals[0].item()) if eigvals.numel() > 0 else 0.0
            keep = eigvals > max(1e-12, max_ev * 1e-12)
            if not bool(keep.any()):
                keep = torch.zeros_like(eigvals, dtype=torch.bool)
                keep[0] = True
            s64 = torch.sqrt(torch.clamp(eigvals[keep], min=1e-30))
            v64 = eigvecs[:, keep]
            u64 = (xc64 @ v64) / s64.unsqueeze(0)
            u = u64.to(dtype=torch.float32)
            s = s64.to(dtype=torch.float32)
            vt = v64.T.contiguous().to(dtype=torch.float32)
        else:
            u, s, vt = torch.linalg.svd(xc, full_matrices=False)
        return cls(
            x_mean=x_mean,
            u=u,
            s=s,
            vt=vt,
            n_samples=n,
            n_features=p,
        )

    def project_eval(self, x_eval: torch.Tensor) -> torch.Tensor:
        """Compute (X_eval - x_mean) @ V -> [N_eval, r]."""
        xe = x_eval.to(device=self.x_mean.device, dtype=torch.float32)
        return (xe - self.x_mean) @ self.vt.T

    def predict_for_alphas(
        self,
        *,
        ut_y: torch.Tensor,
        y_mean: torch.Tensor,
        x_eval_v: torch.Tensor,
        alphas: Sequence[float] = RIDGE_ALPHAS,
    ) -> dict[float, torch.Tensor]:
        """Predict Y_hat [N_eval, D] for every alpha from precomputed U^T (Y - y_mean)."""
        s = self.s
        s2 = s * s
        ut_y_dev = ut_y.to(device=s.device, dtype=torch.float32)
        y_mean_dev = y_mean.to(device=s.device, dtype=torch.float32)
        xv_dev = x_eval_v.to(device=s.device, dtype=torch.float32)
        preds: dict[float, torch.Tensor] = {}
        for alpha in alphas:
            a = float(alpha)
            filt = s / (s2 + a)  # [r]
            pred = (xv_dev * filt.unsqueeze(0)) @ ut_y_dev + y_mean_dev
            preds[a] = pred
        return preds

    def weights_for_alpha(self, ut_y: torch.Tensor, alpha: float) -> torch.Tensor:
        """Return explicit linear weight matrix W [P, D] for a single alpha."""
        s = self.s
        filt = s / (s * s + float(alpha))
        return self.vt.T @ (filt.unsqueeze(1) * ut_y.to(device=s.device, dtype=torch.float32))


def fit_predict_svd_ridge_multi_alpha(
    design: SVDRidgeDesign,
    y_train: torch.Tensor,
    x_eval_v: torch.Tensor,
    *,
    alphas: Sequence[float] = RIDGE_ALPHAS,
) -> tuple[dict[float, torch.Tensor], torch.Tensor]:
    """Solve multi-alpha ridge for target Y_train [N_tr, ...] -> preds_by_alpha [N_eval, ...]."""
    orig_shape = tuple(y_train.shape[1:])
    y_flat = y_train.reshape(int(y_train.shape[0]), -1).to(
        device=design.u.device, dtype=torch.float32
    )
    y_mean = y_flat.mean(dim=0)
    yc = y_flat - y_mean
    ut_y = design.u.T @ yc  # [r, D_flat]
    preds_flat = design.predict_for_alphas(
        ut_y=ut_y, y_mean=y_mean, x_eval_v=x_eval_v, alphas=alphas
    )
    preds = {
        float(a): p.reshape((int(x_eval_v.shape[0]),) + orig_shape)
        for a, p in preds_flat.items()
    }
    return preds, y_mean.reshape(orig_shape)


def cross_fit_oof_ridge(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    image_ids: Sequence[str],
    *,
    alpha: float,
    n_folds: int = 5,
    seed: int = 33,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Compute strictly out-of-fold ridge predictions grouped by stimulus image ID."""
    folds = build_image_grouped_folds(image_ids, n_folds=n_folds, seed=seed)
    n = int(x_train.shape[0])
    orig_shape = tuple(y_train.shape[1:])
    oof = torch.empty((n,) + orig_shape, dtype=torch.float32, device="cpu")
    dev = torch.device(device) if device is not None else x_train.device

    for fold_idx in range(n_folds):
        val_idx = folds[fold_idx]
        tr_idx = np.concatenate([folds[j] for j in range(n_folds) if j != fold_idx])
        tr_t = torch.from_numpy(tr_idx)
        val_t = torch.from_numpy(val_idx)

        design = SVDRidgeDesign.fit(x_train[tr_t], device=dev)
        xv = design.project_eval(x_train[val_t])
        preds, _ = fit_predict_svd_ridge_multi_alpha(
            design, y_train[tr_t], xv, alphas=(float(alpha),)
        )
        oof[val_t] = preds[float(alpha)].detach().to(device="cpu", dtype=torch.float32)
    return oof


# ---------------------------------------------------------------------------
# Evaluation metrics (global, spatial, localization, shuffled, incremental)
# ---------------------------------------------------------------------------


def _r2_metrics(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> dict[str, float]:
    """Compute variance-weighted and active-dimension macro R^2."""
    p = pred.detach().to(dtype=torch.float64).reshape(int(pred.shape[0]), -1)
    y = target.detach().to(dtype=torch.float64).reshape(int(target.shape[0]), -1)
    y_mean = y.mean(dim=0, keepdim=True)
    ss_res = ((y - p) ** 2).sum(dim=0)
    ss_tot = ((y - y_mean) ** 2).sum(dim=0)
    r2_weighted = float(1.0 - ss_res.sum().item() / max(float(ss_tot.sum().item()), eps))
    active = ss_tot > 1e-6
    if bool(active.any()):
        r2_macro = float((1.0 - ss_res[active] / ss_tot[active]).mean().item())
    else:
        r2_macro = 0.0
    return {
        "r2_weighted": r2_weighted,
        "r2_macro": r2_macro,
    }


def evaluate_global_predictions(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    train_mean: torch.Tensor | None = None,
    gallery_targets: torch.Tensor | None = None,
    gallery_true_indices: Sequence[int] | None = None,
) -> dict[str, float]:
    """Evaluate global centered cosine, R^2, and exact-image retrieval."""
    dev = pred.device
    p = pred.detach().to(device=dev, dtype=torch.float32)
    y = target.detach().to(device=dev, dtype=torch.float32)
    if train_mean is not None:
        mu = train_mean.detach().to(device=dev, dtype=torch.float32)
        pc = p - mu
        yc = y - mu
    else:
        pc = p
        yc = y

    centered_cos = float(F.cosine_similarity(pc, yc, dim=-1, eps=1e-8).mean().item())
    r2 = _r2_metrics(p, y)

    # Exact-image retrieval (over provided gallery or over the eval batch itself)
    if gallery_targets is not None and gallery_true_indices is not None:
        gal = gallery_targets.detach().to(device=dev, dtype=torch.float32)
        if train_mean is not None:
            gal = gal - train_mean.detach().to(device=dev, dtype=torch.float32)
        true_idx = torch.as_tensor(list(gallery_true_indices), dtype=torch.long, device=dev)
    else:
        gal = yc
        true_idx = torch.arange(int(pc.shape[0]), dtype=torch.long, device=dev)

    p_norm = F.normalize(pc, dim=-1, eps=1e-8)
    g_norm = F.normalize(gal, dim=-1, eps=1e-8)
    sims = p_norm @ g_norm.T  # [N, G]
    n_eval, g_size = sims.shape
    true_sims = sims[torch.arange(n_eval, device=dev), true_idx]  # [N]

    # Exact 2-way accuracy: fraction of distractors strictly beaten (+0.5 ties)
    gt_count = (true_sims.unsqueeze(1) > sims).to(torch.float32).sum(dim=1)
    eq_count = (true_sims.unsqueeze(1) == sims).to(torch.float32).sum(dim=1) - 1.0  # exclude self
    denom = float(max(1, g_size - 1))
    two_way = float(((gt_count + 0.5 * eq_count) / denom).mean().item())

    # Rank (1-based; 1 = top-1 exact match)
    ranks = (sims > true_sims.unsqueeze(1)).sum(dim=1) + 1
    top1 = float((ranks == 1).to(torch.float32).mean().item())
    top5 = float((ranks <= 5).to(torch.float32).mean().item())
    med_rank = float(ranks.to(torch.float32).median().item())

    return {
        "global_centered_cos": centered_cos,
        "global_r2_weighted": r2["r2_weighted"],
        "global_r2_macro": r2["r2_macro"],
        "retrieval_2way": two_way,
        "retrieval_top1": top1,
        "retrieval_top5": top5,
        "retrieval_median_rank": med_rank,
        "gallery_size": float(g_size),
    }


def compute_within_image_patch_localization(
    pred_spatial: torch.Tensor,
    true_spatial: torch.Tensor,
) -> float:
    """Within-image patch localization 2-way accuracy for [N, S, D] spatial residuals.

    For each image, measures the fraction of spatial positions j != i where
    cos(pred_i, true_i) > cos(pred_i, true_j). Chance = 0.50.
    """
    dev = pred_spatial.device
    p = enforce_zero_spatial_mean(pred_spatial.detach().to(device=dev, dtype=torch.float32))
    y = enforce_zero_spatial_mean(true_spatial.detach().to(device=dev, dtype=torch.float32))
    n, s, _d = p.shape
    if s <= 1:
        return 0.5
    pn = F.normalize(p, dim=-1, eps=1e-8)
    yn = F.normalize(y, dim=-1, eps=1e-8)
    sim = torch.bmm(pn, yn.transpose(1, 2))  # [N, S, S]
    diag = torch.diagonal(sim, dim1=1, dim2=2).unsqueeze(2)  # [N, S, 1]
    gt = (diag > sim).to(torch.float32).sum(dim=2)
    eq = (diag == sim).to(torch.float32).sum(dim=2) - 1.0
    acc = (gt + 0.5 * eq) / float(s - 1)
    return float(acc.mean().item())


def evaluate_spatial_predictions(
    pred_spatial: torch.Tensor,
    true_spatial: torch.Tensor,
    *,
    image_ids: Sequence[str] | None = None,
    seed: int = 33,
) -> dict[str, float]:
    """Evaluate spatial residual cosine, R^2, localization, and matched-minus-shuffled."""
    dev = pred_spatial.device
    p = enforce_zero_spatial_mean(pred_spatial.detach().to(device=dev, dtype=torch.float32))
    y = enforce_zero_spatial_mean(true_spatial.detach().to(device=dev, dtype=torch.float32))

    # Mean cosine over flattened spatial residual tensor per image
    spatial_cos = float(
        F.cosine_similarity(p.flatten(1), y.flatten(1), dim=-1, eps=1e-8).mean().item()
    )
    # Token-wise cosine averaged across spatial cells and images
    token_cos = float(F.cosine_similarity(p, y, dim=-1, eps=1e-8).mean().item())
    r2 = _r2_metrics(p, y)
    loc = compute_within_image_patch_localization(p, y)

    # Shuffled EEG control via exact image-deranged permutation
    n = int(p.shape[0])
    if image_ids is not None and len(set(str(i) for i in image_ids)) >= 2:
        perm = derange_by_image_id([str(i) for i in image_ids], seed=seed)
    else:
        perm = np.roll(np.arange(n, dtype=np.int64), 1)
    p_shuf = p[torch.from_numpy(perm).to(device=dev)]
    shuf_cos = float(
        F.cosine_similarity(p_shuf.flatten(1), y.flatten(1), dim=-1, eps=1e-8).mean().item()
    )
    shuf_loc = compute_within_image_patch_localization(p_shuf, y)

    return {
        "spatial_cos": spatial_cos,
        "spatial_token_cos": token_cos,
        "spatial_r2_weighted": r2["r2_weighted"],
        "spatial_r2_macro": r2["r2_macro"],
        "patch_localization_2way": loc,
        "shuffled_spatial_cos": shuf_cos,
        "shuffled_patch_localization_2way": shuf_loc,
        "matched_minus_shuffled_cos": spatial_cos - shuf_cos,
        "matched_minus_shuffled_loc": loc - shuf_loc,
    }


def evaluate_incremental_spatial_predictability(
    *,
    oof_global_pred_train: torch.Tensor,
    spatial_train: torch.Tensor,
    global_pred_select: torch.Tensor,
    direct_spatial_pred_select: torch.Tensor,
    spatial_select: torch.Tensor,
    global_pred_eval: torch.Tensor | None = None,
    direct_spatial_pred_eval: torch.Tensor | None = None,
    spatial_eval: torch.Tensor | None = None,
    eval_image_ids: Sequence[str] | None = None,
    alphas: Sequence[float] = RIDGE_ALPHAS,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Measure spatial predictability BEYOND a train-fitted global->spatial regression model.

    Trains ridge `oof_global_pred_train -> spatial_train` (strictly out-of-fold global inputs),
    picks its regularization alpha on `dev_select`, and compares against direct EEG spatial
    prediction and a residual-combined prediction on the target split.
    """
    dev = torch.device(device) if device is not None else oof_global_pred_train.device
    g_design = SVDRidgeDesign.fit(oof_global_pred_train, device=dev)
    gsel_v = g_design.project_eval(global_pred_select)
    sel_preds, _ = fit_predict_svd_ridge_multi_alpha(
        g_design, spatial_train, gsel_v, alphas=alphas
    )

    best_alpha = float(alphas[0])
    best_sel_cos = -1e9
    for a, pred_a in sel_preds.items():
        m = evaluate_spatial_predictions(pred_a, spatial_select)
        if m["spatial_cos"] > best_sel_cos:
            best_sel_cos = m["spatial_cos"]
            best_alpha = float(a)

    if global_pred_eval is not None and direct_spatial_pred_eval is not None and spatial_eval is not None:
        gev_v = g_design.project_eval(global_pred_eval)
        ev_preds, _ = fit_predict_svd_ridge_multi_alpha(
            g_design, spatial_train, gev_v, alphas=(best_alpha,)
        )
        from_global = ev_preds[best_alpha].detach().cpu()
        direct = direct_spatial_pred_eval.detach().cpu()
        true_sp = spatial_eval.detach().cpu()
    else:
        from_global = sel_preds[best_alpha].detach().cpu()
        direct = direct_spatial_pred_select.detach().cpu()
        true_sp = spatial_select.detach().cpu()

    m_global_only = evaluate_spatial_predictions(from_global, true_sp, image_ids=eval_image_ids)
    m_direct = evaluate_spatial_predictions(direct, true_sp, image_ids=eval_image_ids)

    # Optimal scalar convex blend on dev_select between direct and from_global
    sel_from_g = enforce_zero_spatial_mean(sel_preds[best_alpha].detach().cpu())
    sel_dir = enforce_zero_spatial_mean(direct_spatial_pred_select.detach().cpu())
    sel_true = enforce_zero_spatial_mean(spatial_select.detach().cpu())
    best_w = 1.0
    best_blend_cos = -1e9
    for w in np.linspace(0.0, 1.0, 11):
        blend_s = float(w) * sel_dir + (1.0 - float(w)) * sel_from_g
        c = float(
            F.cosine_similarity(blend_s.flatten(1), sel_true.flatten(1), dim=-1, eps=1e-8)
            .mean()
            .item()
        )
        if c > best_blend_cos:
            best_blend_cos = c
            best_w = float(w)
    combined = best_w * direct + (1.0 - best_w) * from_global
    m_combined = evaluate_spatial_predictions(combined, true_sp, image_ids=eval_image_ids)

    return {
        "global_to_spatial_alpha": best_alpha,
        "direct_blend_weight": best_w,
        "from_global_only": m_global_only,
        "direct_eeg": m_direct,
        "combined": m_combined,
        "delta_direct_minus_global_cos": m_direct["spatial_cos"] - m_global_only["spatial_cos"],
        "delta_direct_minus_global_r2": (
            m_direct["spatial_r2_weighted"] - m_global_only["spatial_r2_weighted"]
        ),
        "delta_direct_minus_global_loc": (
            m_direct["patch_localization_2way"] - m_global_only["patch_localization_2way"]
        ),
        "delta_combined_minus_global_cos": (
            m_combined["spatial_cos"] - m_global_only["spatial_cos"]
        ),
    }


def run_raw_eeg_time_resolved_baseline(
    *,
    eeg_train: torch.Tensor,
    eeg_select: torch.Tensor,
    eeg_calib: torch.Tensor,
    global_train: torch.Tensor,
    global_select: torch.Tensor,
    global_calib: torch.Tensor,
    spatial_4x4_train: torch.Tensor,
    spatial_4x4_select: torch.Tensor,
    spatial_4x4_calib: torch.Tensor,
    calib_image_ids: Sequence[str] | None = None,
    sfreq: float = 200.0,
    window_ms: float = 50.0,
    alphas: Sequence[float] = RIDGE_ALPHAS,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Diagnostic time-resolved raw EEG ridge baseline on exact same trials and splits."""
    if eeg_train.ndim != 3:
        raise ValueError(f"Expected raw EEG [N, C, T], got {tuple(eeg_train.shape)}")
    t_samples = int(eeg_train.shape[2])
    win_samples = max(1, int(round((float(window_ms) / 1000.0) * float(sfreq))))

    def _probe_flat(x_tr: torch.Tensor, x_sel: torch.Tensor, x_cal: torch.Tensor) -> dict[str, Any]:
        # Standardize features strictly on train_fit
        mu = x_tr.mean(dim=0, keepdim=True)
        sd = torch.clamp(x_tr.std(dim=0, unbiased=False, keepdim=True), min=1e-6)
        x_tr_s = (x_tr - mu) / sd
        x_sel_s = (x_sel - mu) / sd
        x_cal_s = (x_cal - mu) / sd

        design = SVDRidgeDesign.fit(x_tr_s, device=device)
        sel_v = design.project_eval(x_sel_s)
        cal_v = design.project_eval(x_cal_s)

        # Global probe (select alpha on dev_select)
        g_sel_preds, g_tr_mean = fit_predict_svd_ridge_multi_alpha(
            design, global_train, sel_v, alphas=alphas
        )
        best_g_a = max(
            alphas,
            key=lambda a: evaluate_global_predictions(
                g_sel_preds[float(a)], global_select, train_mean=g_tr_mean
            )["global_centered_cos"],
        )
        g_cal_preds, _ = fit_predict_svd_ridge_multi_alpha(
            design, global_train, cal_v, alphas=(float(best_g_a),)
        )
        g_cal_metrics = evaluate_global_predictions(
            g_cal_preds[float(best_g_a)], global_calib, train_mean=g_tr_mean
        )

        # Spatial 4x4 probe (select alpha on dev_select)
        s_sel_preds, _ = fit_predict_svd_ridge_multi_alpha(
            design, spatial_4x4_train, sel_v, alphas=alphas
        )
        best_s_a = max(
            alphas,
            key=lambda a: evaluate_spatial_predictions(
                s_sel_preds[float(a)], spatial_4x4_select
            )["spatial_cos"],
        )
        s_cal_preds, _ = fit_predict_svd_ridge_multi_alpha(
            design, spatial_4x4_train, cal_v, alphas=(float(best_s_a),)
        )
        s_cal_metrics = evaluate_spatial_predictions(
            s_cal_preds[float(best_s_a)], spatial_4x4_calib, image_ids=calib_image_ids
        )
        return {
            "global_alpha": float(best_g_a),
            "global_calib": g_cal_metrics,
            "spatial_4x4_alpha": float(best_s_a),
            "spatial_4x4_calib": s_cal_metrics,
        }

    full_res = _probe_flat(
        eeg_train.flatten(1).to(torch.float32),
        eeg_select.flatten(1).to(torch.float32),
        eeg_calib.flatten(1).to(torch.float32),
    )

    bins: list[dict[str, Any]] = []
    for start in range(0, t_samples, win_samples):
        end = min(t_samples, start + win_samples)
        if end <= start:
            continue
        res = _probe_flat(
            eeg_train[:, :, start:end].flatten(1).to(torch.float32),
            eeg_select[:, :, start:end].flatten(1).to(torch.float32),
            eeg_calib[:, :, start:end].flatten(1).to(torch.float32),
        )
        bins.append(
            {
                "start_ms": round(1000.0 * start / float(sfreq), 1),
                "end_ms": round(1000.0 * end / float(sfreq), 1),
                **res,
            }
        )

    return {
        "full_window": full_res,
        "time_bins": bins,
    }


# ---------------------------------------------------------------------------
# Section 2.4 — Visual dimensionality reduction comparison (PCA / RRR / PLS)
# ---------------------------------------------------------------------------


@dataclass
class VisualSubspace:
    """Train-fitted visual subspace with orthonormal basis Q [D, K] and exact linear inverse."""

    method: str
    n_components: int
    mean: torch.Tensor  # [D] float32
    basis: torch.Tensor  # [D, K] float32, orthonormal columns (Q^T Q = I_K)

    def project(self, y: torch.Tensor) -> torch.Tensor:
        """Project [..., D] into subspace coordinates [..., K]."""
        mu = self.mean.to(device=y.device, dtype=y.dtype)
        q = self.basis.to(device=y.device, dtype=y.dtype)
        return (y - mu) @ q

    def inverse_transform(self, z: torch.Tensor) -> torch.Tensor:
        """Invert subspace coordinates [..., K] back into native [..., D] coordinates."""
        mu = self.mean.to(device=z.device, dtype=z.dtype)
        q = self.basis.to(device=z.device, dtype=z.dtype)
        return z @ q.T + mu


def fit_visual_subspace(
    method: str,
    y_train: torch.Tensor,
    *,
    x_train: torch.Tensor | None = None,
    n_components: int = 256,
    sample_weights: np.ndarray | torch.Tensor | None = None,
    ridge_alpha: float = 100.0,
) -> VisualSubspace:
    """Fit PCA, regularized RRR, or PLS exclusively on training pairs.

    Supports both 2D targets [N, D] and 3D spatial targets [N, S, D]:
    - PCA pools all [N*S, D] spatial tokens (weighted by sample_weights).
    - RRR fits weighted ridge X_tr -> Y_tr (flattened across S if 3D), computes predicted
      signal Y_hat_tr [N, S, D], reshapes to [N*S, D], and takes top-K right singular
      vectors of weighted Y_hat_tr (so the resulting visual basis Q [D, K] captures the
      most EEG-predictable visual directions and maps cleanly back to native D!).
    - PLS computes weighted cross-covariance between X_tr and each spatial cell's Y_tr
      (stacked across S as [P*S, D]) and takes its top-K right singular vectors Q [D, K].
    """
    m = method.lower().strip()
    if m not in ("pca", "rrr", "pls"):
        raise ValueError(f"Unsupported visual subspace method '{method}'. Expected pca, rrr, pls.")

    y_cpu = y_train.detach().to(device="cpu", dtype=torch.float64)
    n = int(y_cpu.shape[0])
    if y_cpu.ndim == 3:
        s_len, d = int(y_cpu.shape[1]), int(y_cpu.shape[2])
    elif y_cpu.ndim == 2:
        s_len, d = 1, int(y_cpu.shape[1])
        y_cpu = y_cpu.unsqueeze(1)
    else:
        raise ValueError(f"Expected y_train [N, D] or [N, S, D], got {tuple(y_train.shape)}")

    if sample_weights is None:
        w = torch.ones((n,), dtype=torch.float64)
    else:
        w = torch.as_tensor(sample_weights, dtype=torch.float64).reshape(n)
    w = w / torch.clamp(w.sum(), min=1e-12)
    sqrt_w = torch.sqrt(w)

    # Weighted visual token mean [D]
    y_mean = (w.view(n, 1, 1) * y_cpu).sum(dim=0).mean(dim=0)  # [D]
    yc = y_cpu - y_mean.view(1, 1, d)  # [N, S, D]

    k = min(int(n_components), d)

    if m == "pca":
        # Weighted covariance C = sum_{i, s} (w_i / S) * yc_{i,s}^T yc_{i,s}
        yc_flat = (sqrt_w.view(n, 1, 1) * yc).reshape(n * s_len, d)
        cov = (yc_flat.T @ yc_flat) / float(s_len)
        eigvals, eigvecs = torch.linalg.eigh(cov)
        order = torch.argsort(eigvals, descending=True)[:k]
        basis = eigvecs[:, order]
    else:
        if x_train is None:
            raise ValueError(f"Method '{m}' requires x_train.")
        x_cpu = x_train.detach().to(device="cpu", dtype=torch.float64)
        if int(x_cpu.shape[0]) != n:
            raise ValueError(f"x_train N={x_cpu.shape[0]} != y_train N={n}")
        x_mean = (w.view(n, 1) * x_cpu).sum(dim=0, keepdim=True)
        xc = x_cpu - x_mean
        xw = sqrt_w.view(n, 1) * xc  # [N, P]
        yw_flat = (sqrt_w.view(n, 1, 1) * yc).reshape(n, s_len * d)  # [N, S*D]

        if m == "rrr":
            # Weighted ridge projection onto EEG column space:
            # Y_hat_w = U diag(s^2 / (s^2 + alpha)) U^T Y_w
            u_x, s_x, _vt_x = torch.linalg.svd(xw, full_matrices=False)
            # Scale alpha consistently with normalized weights (sum(w)=1 vs N)
            eff_alpha = float(ridge_alpha) / float(max(1, n))
            shrink = (s_x * s_x) / (s_x * s_x + eff_alpha)
            y_hat_w = (u_x * shrink.unsqueeze(0)) @ (u_x.T @ yw_flat)  # [N, S*D]
            y_hat_tokens = y_hat_w.reshape(n * s_len, d)
            cov = (y_hat_tokens.T @ y_hat_tokens) / float(s_len)
            eigvals, eigvecs = torch.linalg.eigh(cov)
            order = torch.argsort(eigvals, descending=True)[:k]
            basis = eigvecs[:, order]
        else:  # pls
            # Weighted cross-covariance X_w^T Y_w summed across spatial positions as [P*S, D]
            # Compute Gram in D x D: sum_s (X_w^T Y_{w,s})^T (X_w^T Y_{w,s})
            gram = torch.zeros((d, d), dtype=torch.float64)
            for pos in range(s_len):
                ys = sqrt_w.view(n, 1) * yc[:, pos, :]  # [N, D]
                cc = xw.T @ ys  # [P, D]
                gram += cc.T @ cc
            eigvals, eigvecs = torch.linalg.eigh(gram / float(s_len))
            order = torch.argsort(eigvals, descending=True)[:k]
            basis = eigvecs[:, order]

    # Guarantee exact orthonormality via QR if numerical drift occurred
    q, _ = torch.linalg.qr(basis, mode="reduced")
    return VisualSubspace(
        method=m,
        n_components=int(q.shape[1]),
        mean=y_mean.to(dtype=torch.float32),
        basis=q.to(dtype=torch.float32),
    )


def cross_fit_supervised_subspace_predictions(
    *,
    method: str,
    n_components: int,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    image_ids: Sequence[str],
    subject_ids: Sequence[str] | None = None,
    ridge_alpha: float = 100.0,
    n_folds: int = 5,
    seed: int = 33,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Image-grouped K-fold cross-fitted native-coordinate predictions for supervised subspaces.

    Guarantees both the supervised subspace basis AND the ridge regressor are fit
    strictly on out-of-fold training trials whenever predictions are used downstream.
    """
    folds = build_image_grouped_folds(image_ids, n_folds=n_folds, seed=seed)
    n = int(x_train.shape[0])
    oof_native = torch.empty_like(y_train, dtype=torch.float32, device="cpu")
    weights_all = compute_balanced_sample_weights(image_ids, subject_ids=subject_ids)

    for fold_idx in range(n_folds):
        val_idx = folds[fold_idx]
        tr_idx = np.concatenate([folds[j] for j in range(n_folds) if j != fold_idx])
        tr_t = torch.from_numpy(tr_idx)
        val_t = torch.from_numpy(val_idx)

        subspace = fit_visual_subspace(
            method,
            y_train[tr_t],
            x_train=x_train[tr_t],
            n_components=n_components,
            sample_weights=weights_all[tr_idx],
            ridge_alpha=ridge_alpha,
        )
        z_tr = subspace.project(y_train[tr_t])
        design = SVDRidgeDesign.fit(x_train[tr_t], device=device)
        xv = design.project_eval(x_train[val_t])
        preds, _ = fit_predict_svd_ridge_multi_alpha(
            design, z_tr, xv, alphas=(float(ridge_alpha),)
        )
        z_pred = preds[float(ridge_alpha)].detach().to(device="cpu", dtype=torch.float32)
        oof_native[val_t] = subspace.inverse_transform(z_pred)
    return oof_native


def compare_visual_subspaces(
    *,
    x_train: torch.Tensor,
    y_train_spatial: torch.Tensor,
    x_select: torch.Tensor,
    y_select_spatial: torch.Tensor,
    x_calib: torch.Tensor,
    y_calib_spatial: torch.Tensor,
    train_image_ids: Sequence[str],
    train_subject_ids: Sequence[str] | None = None,
    calib_image_ids: Sequence[str] | None = None,
    configs: Sequence[tuple[str, int]] = SUBSPACE_CONFIGS,
    alphas: Sequence[float] = RIDGE_ALPHAS,
    device: torch.device | str = "cpu",
    oracle_decode_fn: Callable[[VisualSubspace], dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Compare PCA-256, PCA-512, RRR-128, RRR-256, and PLS-128 on train_fit -> dev_select/calib.

    Measures BOTH:
    - EEG predictability in native coordinates (after exact inverse transform)
    - Image-side oracle reconstruction fidelity (variance explained, cosine, + optional RAE decode)
    """
    sample_weights = compute_balanced_sample_weights(
        train_image_ids, subject_ids=train_subject_ids
    )
    design = SVDRidgeDesign.fit(x_train, device=device)
    sel_v = design.project_eval(x_select)
    cal_v = design.project_eval(x_calib)

    y_cal_cpu = enforce_zero_spatial_mean(y_calib_spatial.detach().to(device="cpu", dtype=torch.float32))
    y_sel_cpu = enforce_zero_spatial_mean(y_select_spatial.detach().to(device="cpu", dtype=torch.float32))

    # Pick a reasonable ridge alpha for RRR fitting on dev_select using full native target first
    full_sel_preds, _ = fit_predict_svd_ridge_multi_alpha(
        design, y_train_spatial, sel_v, alphas=alphas
    )
    base_rrr_alpha = float(
        max(
            alphas,
            key=lambda a: evaluate_spatial_predictions(full_sel_preds[float(a)], y_sel_cpu)[
                "spatial_cos"
            ],
        )
    )

    results: dict[str, Any] = {}
    subspaces: dict[str, VisualSubspace] = {}

    for method, dim in configs:
        key = f"{method.upper()}-{int(dim)}"
        subspace = fit_visual_subspace(
            method,
            y_train_spatial,
            x_train=x_train,
            n_components=int(dim),
            sample_weights=sample_weights,
            ridge_alpha=base_rrr_alpha,
        )
        subspaces[key] = subspace

        # Image-side oracle reconstruction on held-out dev_calib
        oracle_cal = enforce_zero_spatial_mean(
            subspace.inverse_transform(subspace.project(y_cal_cpu))
        )
        oracle_cos = float(
            F.cosine_similarity(oracle_cal.flatten(1), y_cal_cpu.flatten(1), dim=-1, eps=1e-8)
            .mean()
            .item()
        )
        oracle_r2 = _r2_metrics(oracle_cal, y_cal_cpu)
        oracle_loc = compute_within_image_patch_localization(oracle_cal, y_cal_cpu)

        # EEG ridge probe in subspace coordinates, evaluated in NATIVE coordinates after inverse
        z_train = subspace.project(y_train_spatial)
        sel_preds_z, _ = fit_predict_svd_ridge_multi_alpha(design, z_train, sel_v, alphas=alphas)

        best_alpha = float(alphas[0])
        best_sel_cos = -1e9
        best_sel_metrics: dict[str, float] = {}
        for a in alphas:
            af = float(a)
            pred_native = enforce_zero_spatial_mean(
                subspace.inverse_transform(sel_preds_z[af].detach().cpu())
            )
            m = evaluate_spatial_predictions(pred_native, y_sel_cpu)
            if m["spatial_cos"] > best_sel_cos:
                best_sel_cos = m["spatial_cos"]
                best_alpha = af
                best_sel_metrics = m

        cal_preds_z, _ = fit_predict_svd_ridge_multi_alpha(
            design, z_train, cal_v, alphas=(best_alpha,)
        )
        pred_cal_native = enforce_zero_spatial_mean(
            subspace.inverse_transform(cal_preds_z[best_alpha].detach().cpu())
        )
        cal_metrics = evaluate_spatial_predictions(
            pred_cal_native, y_cal_cpu, image_ids=calib_image_ids
        )

        oracle_decoded: dict[str, float] | None = None
        if oracle_decode_fn is not None:
            oracle_decoded = oracle_decode_fn(subspace)

        results[key] = {
            "method": method,
            "n_components": int(subspace.n_components),
            "selected_alpha": best_alpha,
            "dev_select": best_sel_metrics,
            "dev_calib": cal_metrics,
            "image_oracle": {
                "spatial_cos": oracle_cos,
                "variance_explained_r2": oracle_r2["r2_weighted"],
                "patch_localization_2way": oracle_loc,
                "decoded": oracle_decoded,
            },
        }

    return {
        "base_rrr_alpha": base_rrr_alpha,
        "comparisons": results,
        "subspaces": subspaces,
    }


# ---------------------------------------------------------------------------
# Section 2.5 — Empirical OOF residual corruption & Frozen DINO continuation
# ---------------------------------------------------------------------------


@dataclass
class EmpiricalResidualNoiseModel:
    """Covariance-preserving empirical residual sampler estimated from OOF train_fit errors.

    Preserves full cross-position and cross-feature covariance when fit on flattened
    sample residuals `[N, F]` (e.g. `[N, 16 * 1024]` for spatially correlated 4x4 errors)
    using economy SVD of the centered residual matrix (exact covariance factor without
    forming an intractable `F x F` matrix).
    """

    mean: torch.Tensor  # [F]
    cov_factor: torch.Tensor  # [F, r] such that z ~ N(0, I_r) -> mean + z @ cov_factor.T
    event_shape: tuple[int, ...]
    target_rms: float

    @classmethod
    def fit(
        cls,
        residuals: torch.Tensor,
        *,
        max_rank: int = 256,
        joint_event_dims: bool = True,
    ) -> "EmpiricalResidualNoiseModel":
        """Fit mean, covariance factor, and RMS from OOF residuals [N, *event_shape].

        When `joint_event_dims=True`, treats all trailing dimensions jointly so cross-cell
        spatial correlations (e.g. across the 4x4 grid) and cross-channel correlations are
        preserved accurately.
        """
        r = residuals.detach().to(device="cpu", dtype=torch.float32)
        if r.ndim < 2:
            raise ValueError(f"Expected residuals with batch dim 0, got {tuple(r.shape)}")
        if joint_event_dims:
            event_shape = tuple(int(s) for s in r.shape[1:])
            r2d = r.reshape(int(r.shape[0]), -1)
        else:
            event_shape = (int(r.shape[-1]),)
            r2d = r.reshape(-1, int(r.shape[-1]))

        n, feat = int(r2d.shape[0]), int(r2d.shape[1])
        mean = r2d.mean(dim=0)
        rc = r2d - mean
        rms_val = float(torch.sqrt((r2d * r2d).mean()).item())
        rank = min(int(max_rank), feat, max(1, n - 1))

        if feat <= 2048 and n >= feat:
            cov = (rc.to(torch.float64).T @ rc.to(torch.float64)) / float(max(1, n - 1))
            eigvals, eigvecs = torch.linalg.eigh(cov)
            eigvals = torch.clamp(eigvals, min=0.0)
            order = torch.argsort(eigvals, descending=True)[:rank]
            factor = (eigvecs[:, order] * torch.sqrt(eigvals[order]).unsqueeze(0)).to(torch.float32)
        else:
            # Economy SVD of rc / sqrt(n - 1) gives exact top-rank covariance factor V * S
            # without materializing a feat x feat covariance matrix.
            scale = math.sqrt(float(max(1, n - 1)))
            if rank < min(n, feat) - 2 and min(n, feat) > 512:
                _u, s, v = torch.svd_lowrank(rc / scale, q=rank, niter=2)
                factor = v * s.unsqueeze(0)
            else:
                _u, s, vh = torch.linalg.svd(rc / scale, full_matrices=False)
                factor = vh[:rank, :].T * s[:rank].unsqueeze(0)
            factor = factor.to(torch.float32)

        return cls(
            mean=mean.to(dtype=torch.float32),
            cov_factor=factor.to(dtype=torch.float32),
            event_shape=event_shape,
            target_rms=rms_val,
        )

    def sample(self, batch_size: int, *, seed: int = 33) -> torch.Tensor:
        """Sample `[batch_size, *event_shape]` residuals with identical mean & covariance."""
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        rank = int(self.cov_factor.shape[1])
        z = torch.randn((int(batch_size), rank), generator=gen, dtype=torch.float32)
        out = self.mean.unsqueeze(0) + z @ self.cov_factor.T
        return out.reshape((int(batch_size),) + self.event_shape)


def corrupt_hidden_states_empirically(
    gt_hidden_states: torch.Tensor,
    *,
    train_position_mean: torch.Tensor,
    global_noise_model: EmpiricalResidualNoiseModel,
    spatial_4x4_noise_model: EmpiricalResidualNoiseModel,
    special_noise_model: EmpiricalResidualNoiseModel | None = None,
    upsample_mode: str = "bilinear",
    seed: int = 33,
) -> torch.Tensor:
    """Corrupt coarse 4x4 intermediate tokens using spatially correlated OOF EEG residuals.

    Critically starts from the coarse 4x4 spatial projection (NOT fine 16x16 ground truth)
    so synthetic corruption cannot retain fine-grained image structure that EEG predictions lack.
    """
    parts = split_dino_hidden_state(gt_hidden_states)
    b = int(gt_hidden_states.shape[0])
    g_size = int(round(math.sqrt(int(parts["patches"].shape[1]))))

    g_gt, sp_full_gt = decompose_dino_patches(parts["patches"], train_position_mean)
    coarse_grid = min(4, g_size)
    sp_coarse_gt = pool_spatial_residuals(sp_full_gt, resolutions=(coarse_grid,))[coarse_grid]

    g_err = global_noise_model.sample(b, seed=seed).to(
        device=gt_hidden_states.device, dtype=gt_hidden_states.dtype
    )
    sp4_err = enforce_zero_spatial_mean(
        spatial_4x4_noise_model.sample(b, seed=seed + 101).to(
            device=gt_hidden_states.device, dtype=gt_hidden_states.dtype
        )
    )
    # Match exact empirical 4x4 spatial residual RMS after zero-mean enforcement
    cur_rms = float(torch.sqrt((sp4_err * sp4_err).mean()).item())
    if cur_rms > 1e-8 and spatial_4x4_noise_model.target_rms > 0.0:
        sp4_err = sp4_err * (spatial_4x4_noise_model.target_rms / cur_rms)

    sp4_corrupted = enforce_zero_spatial_mean(sp_coarse_gt + sp4_err)
    sp_expanded = upsample_spatial_grid_tokens(
        sp4_corrupted, target_grid_size=g_size, mode=upsample_mode
    )
    patches_corrupted = recompose_dino_patches(
        g_gt + g_err, sp_expanded, train_position_mean
    )
    if special_noise_model is not None:
        spec_err = special_noise_model.sample(b, seed=seed + 202).to(
            device=gt_hidden_states.device, dtype=gt_hidden_states.dtype
        )
        special_corrupted = parts["special"] + spec_err
    else:
        special_corrupted = parts["special"]

    cls_tok = special_corrupted[:, :1, :]
    reg_tok = special_corrupted[:, 1:, :]
    return assemble_dino_hidden_state(cls_tok, reg_tok, patches_corrupted)


@torch.no_grad()
def evaluate_continuation_regime(
    continuation: FrozenDINOContinuation,
    *,
    input_hidden_states: torch.Tensor,
    gt_hidden_states: torch.Tensor,
    gt_native_latents: torch.Tensor,
    train_native_pos_mean: torch.Tensor,
    start_layer: int,
    image_ids: Sequence[str] | None = None,
    batch_size: int = 32,
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Run FrozenDINOContinuation on candidate hidden states & measure amplification + latent metrics."""
    dev = torch.device(device)
    n = int(input_hidden_states.shape[0])
    z_chunks: list[torch.Tensor] = []

    for start in range(0, n, int(batch_size)):
        end = min(n, start + int(batch_size))
        hb = input_hidden_states[start:end].to(device=dev, dtype=torch.float32)
        zb = continuation(hb, start_layer=int(start_layer))
        z_chunks.append(zb.detach().to(device="cpu", dtype=torch.float32))
    z_pred = torch.cat(z_chunks, dim=0)  # [N, 1024, 16, 16]
    z_gt = gt_native_latents.detach().to(device="cpu", dtype=torch.float32)

    # Error amplification ratio: ||z_pred - z_gt||_2 / ||h_in - h_gt||_2 (relative normalized norms)
    in_err = (input_hidden_states.detach().cpu().float() - gt_hidden_states.detach().cpu().float())
    out_err = z_pred - z_gt
    in_rel = float(
        (in_err.flatten(1).norm(dim=1) / torch.clamp(gt_hidden_states.detach().cpu().float().flatten(1).norm(dim=1), min=1e-8))
        .mean()
        .item()
    )
    out_rel = float(
        (out_err.flatten(1).norm(dim=1) / torch.clamp(z_gt.flatten(1).norm(dim=1), min=1e-8))
        .mean()
        .item()
    )
    amplification_ratio = float(out_rel / max(in_rel, 1e-8)) if in_rel > 1e-7 else 1.0

    # Native 16x16 latent decomposition (after train_native_pos_mean removal)
    # Reshape [N, 1024, 16, 16] -> [N, 256, 1024]
    p_pred = z_pred.flatten(2).transpose(1, 2).contiguous()
    p_gt = z_gt.flatten(2).transpose(1, 2).contiguous()
    pos_mu = train_native_pos_mean.detach().cpu().float()
    if pos_mu.ndim == 3:  # [1024, 16, 16] -> [256, 1024]
        pos_mu = pos_mu.flatten(1).transpose(0, 1).contiguous()
    g_pred, s16_pred = decompose_dino_patches(p_pred, pos_mu)
    g_gt, s16_gt = decompose_dino_patches(p_gt, pos_mu)
    s4_pred = pool_spatial_residuals(s16_pred, resolutions=(4,))[4]
    s4_gt = pool_spatial_residuals(s16_gt, resolutions=(4,))[4]

    global_m = evaluate_global_predictions(g_pred, g_gt)
    s16_m = evaluate_spatial_predictions(s16_pred, s16_gt, image_ids=image_ids)
    s4_m = evaluate_spatial_predictions(s4_pred, s4_gt, image_ids=image_ids)

    return {
        "start_layer": int(start_layer),
        "input_rel_error": in_rel,
        "output_rel_error": out_rel,
        "error_amplification_ratio": amplification_ratio,
        "native_latent_cos": float(
            F.cosine_similarity(z_pred.flatten(1), z_gt.flatten(1), dim=-1, eps=1e-8).mean().item()
        ),
        "native_global": global_m,
        "native_spatial_16x16": s16_m,
        "native_spatial_4x4": s4_m,
        "predicted_latents": z_pred,
    }


def build_coarse_hidden_state(
    *,
    global_vec: torch.Tensor,
    spatial_4x4: torch.Tensor,
    special_tokens: torch.Tensor,
    train_position_mean: torch.Tensor,
    upsample_mode: str = "bilinear",
) -> torch.Tensor:
    """Assemble [B, 261, D] hidden state from global [B, D], 4x4 residual [B, 16, D], and special [B, 5, D]."""
    s16 = upsample_spatial_grid_tokens(
        spatial_4x4, target_grid_size=DINO_GRID_SIZE, mode=upsample_mode
    )
    patches = recompose_dino_patches(global_vec, s16, train_position_mean)
    cls_tok = special_tokens[:, :1, :]
    reg_tok = special_tokens[:, 1:, :]
    return assemble_dino_hidden_state(cls_tok, reg_tok, patches)
