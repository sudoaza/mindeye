"""Stage 7.10B — matched weighted ridge probes from frozen UBM representations to spatial DINO modes.

Targets are the 15 non-DC orthonormal 4x4 DCT modes of the zero-mean DINO L12 spatial residual,
`[N, 15, 768]`. The transform is orthonormal, so cosine, R2, RMS and retrieval are identical in DCT
and token space.

Fitting protocol (identical for every representation):
  - fit on `readout_train`, all subjects and repetitions, total weight 1 per stimulus;
  - select the ridge strength on `alpha_select`, one stimulus-disjoint half of `mapper_holdout`;
  - calibrate RMS on `scale_calib`, the other half;
  - evaluate on `dev_select`; `dev_calib` is only used to confirm the selected candidate.
`readout_train` also trained the encoder, so its features are in-sample. Selecting the ridge strength
on encoder-unseen stimuli keeps that from biasing regularization.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from mindseye.stage7_7_diagnostics import make_orthonormal_dct2_matrix
from mindseye.stage7_8_information import NON_DC_MODES_15

N_MODES = 15
POSTERIOR_CHANNELS: tuple[str, ...] = ("Oz", "O1", "O2", "POz", "PO3", "PO4", "PO7", "PO8")
RELATIVE_ALPHAS: tuple[float, ...] = tuple(float(10.0**e) for e in np.arange(-2.0, 4.01, 0.5))

# Fixed before any Stage 7.10 prediction was scored.
PREREGISTRATION: dict[str, Any] = {
    "parent": {
        "spatial_cosine": 0.0527, "global_cosine": 0.0693, "global_pairwise_id": 0.7637,
        "spatial_effective_rank": 3.10, "convnext_reconstruction_id": 0.5661, "dino_reconstruction_id": 0.6136,
    },
    "target": {
        "spatial_cosine": 0.065, "global_cosine": 0.068, "global_pairwise_id": 0.7587,
        "spatial_effective_rank": 3.80, "convnext_reconstruction_id": 0.5761, "dino_reconstruction_id": 0.6236,
    },
    "diagnostic_only": ["spatial_effective_rank", "spatial_rms_ratio"],
    "advancement_requires_all": [
        ">= 1 pp gain in ConvNeXt or DINO reconstruction ID",
        "positive paired stimulus-bootstrap CI on that metric, Holm-corrected across candidates",
        "no material regression (> 1 pp) in the other reconstruction ID metric",
        "no material loss (> 0.5 pp) of global pairwise ID",
        "no diversity collapse (ConvNeXt pairwise-cosine diversity >= 90% of C0)",
        "confirmation on dev_calib",
    ],
    "probe_ranking": "dev_select first-trial native spatial cosine, macro over subjects",
    "reconstruction_candidates": "best probe, then best probe that uses a different representation",
    "simplicity_rule": "prefer the simplest representation whose paired 95% CI against the best includes 0",
    "relative_alphas": list(RELATIVE_ALPHAS),
}


# ---------------------------------------------------------------------------
# DCT targets
# ---------------------------------------------------------------------------


@lru_cache(maxsize=None)
@torch.inference_mode(False)
def _non_dc_basis(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """`[15, 16]` orthonormal rows; row m is the flattened 4x4 basis image of non-DC mode m. Made once per device: a copy from the CPU waits, and a CUDA graph cannot hold it."""
    c = make_orthonormal_dct2_matrix(4)
    basis = np.stack([np.outer(c[u], c[v]).reshape(16) for u, v in NON_DC_MODES_15])
    return torch.as_tensor(basis, device=device, dtype=dtype)


def spatial_to_dct15(spatial_4x4: torch.Tensor) -> torch.Tensor:
    """`[B, 16, D]` -> `[B, 15, D]`; the DC (spatial mean) component is dropped."""
    return torch.einsum("mp,bpd->bmd", _non_dc_basis(spatial_4x4.device, spatial_4x4.dtype), spatial_4x4)


def dct15_to_spatial(coeff: torch.Tensor) -> torch.Tensor:
    """Exact inverse on zero-mean fields: `[B, 15, D]` -> `[B, 16, D]`."""
    return torch.einsum("mp,bmd->bpd", _non_dc_basis(coeff.device, coeff.dtype), coeff)


# ---------------------------------------------------------------------------
# Weighted ridge
# ---------------------------------------------------------------------------

ChunkFn = Callable[[slice], torch.Tensor]


@dataclass
class RidgeSystem:
    """Weighted, standardized normal equations. Large systems live on CPU; solves run on `mu_x.device`."""

    gram: torch.Tensor
    cross: dict[str, torch.Tensor]
    mu_x: torch.Tensor
    sd_x: torch.Tensor
    mu_y: dict[str, torch.Tensor]


@dataclass
class RidgeProbe:
    """`y = ((x - mu_x) / sd_x) @ weight + mu_y`."""

    mu_x: torch.Tensor
    sd_x: torch.Tensor
    weight: torch.Tensor
    mu_y: torch.Tensor
    relative_alpha: float

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        dev = self.weight.device
        z = (x.to(dev, torch.float32) - self.mu_x) / self.sd_x
        return z @ self.weight + self.mu_y

    def folded_linear(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Equivalent `(weight [K, D], bias [K])` for `nn.Linear` on raw inputs."""
        w = (self.weight / self.sd_x[:, None]).T
        return w, self.mu_y - w @ self.mu_x


def stimulus_weights(stim_idx: np.ndarray) -> np.ndarray:
    """Weights that sum to 1 within every stimulus, across all of its subjects and repetitions."""
    idx = np.asarray(stim_idx)
    return 1.0 / np.bincount(idx)[idx]


def _slices(n: int, chunk: int) -> list[slice]:
    return [slice(i, min(i + chunk, n)) for i in range(0, n, chunk)]


@torch.no_grad()
def build_ridge_system(
    x_fn: ChunkFn,
    target_fns: Mapping[str, ChunkFn],
    weights: np.ndarray,
    *,
    device: torch.device,
    chunk: int = 4096,
    fp64_max_dim: int = 8192,
    per_feature_scale: bool = True,
) -> RidgeSystem:
    """Accumulate `X'WX` and `X'WY` in chunks. Statistics come only from the rows passed in.

    `per_feature_scale=False` divides by one common scale, which keeps the variance profile of PCA scores.
    """
    n = len(weights)
    w_all = torch.as_tensor(weights / weights.sum(), device=device, dtype=torch.float64)
    m1 = m2 = None
    mu_y: dict[str, torch.Tensor] = {}
    for sl in _slices(n, chunk):
        x, w = x_fn(sl).to(device, torch.float64), w_all[sl, None]
        m1 = (w * x).sum(0) + (0 if m1 is None else m1)
        m2 = (w * x * x).sum(0) + (0 if m2 is None else m2)
        for k, fn in target_fns.items():
            mu_y[k] = (w * fn(sl).to(device, torch.float64)).sum(0) + mu_y.get(k, 0)
    sd = (m2 - m1 * m1).clamp_min(0).sqrt()
    if not per_feature_scale:
        sd = sd.pow(2).mean().sqrt().expand_as(sd).clone()
    sd = torch.where(sd > 1e-8, sd, torch.ones_like(sd))

    d = len(m1)
    acc = torch.float64 if d <= fp64_max_dim else torch.float32
    gram = torch.zeros((d, d), device=device, dtype=acc)
    cross = {k: torch.zeros((d, len(mu_y[k])), device=device, dtype=acc) for k in target_fns}
    mu32, sd32 = m1.float(), sd.float()
    for sl in _slices(n, chunk):
        x = (x_fn(sl).to(device, torch.float32) - mu32) / sd32
        xw = x * w_all[sl, None].float()
        if acc == torch.float32:
            gram.addmm_(xw.T, x)
        else:
            gram += xw.T @ x
        for k, fn in target_fns.items():
            cross[k] += xw.T @ (fn(sl).to(device, torch.float32) - mu_y[k].float())
    if acc == torch.float32:
        gram, cross = gram.cpu(), {k: v.cpu() for k, v in cross.items()}
    return RidgeSystem(gram, cross, mu32, sd32, {k: v.float() for k, v in mu_y.items()})


@torch.no_grad()
def cholesky_solve_inplace(a: torch.Tensor, b: torch.Tensor, block: int = 6144) -> torch.Tensor:
    """Solve `a x = b` for SPD `a`, overwriting both; extra memory is a few `block x D` panels."""
    d = a.shape[0]
    edges = [(i, min(i + block, d)) for i in range(0, d, block)]
    for i, (s, e) in enumerate(edges):
        chol, info = torch.linalg.cholesky_ex(a[s:e, s:e])
        if int(info) != 0:
            raise FloatingPointError(f"Cholesky failed in block {i} (info={int(info)})")
        a[s:e, s:e] = chol
        for s2, e2 in edges[i + 1 :]:
            a[s2:e2, s:e] = torch.linalg.solve_triangular(chol, a[s2:e2, s:e].T, upper=False).T
        for s2, e2 in edges[i + 1 :]:
            a[s2:e2, e:e2] -= a[s2:e2, s:e] @ a[e:e2, s:e].T
    for s, e in edges:
        b[s:e] -= a[s:e, :s] @ b[:s]
        b[s:e] = torch.linalg.solve_triangular(a[s:e, s:e], b[s:e], upper=False)
    for s, e in reversed(edges):
        b[s:e] -= a[e:, s:e].T @ b[e:]
        b[s:e] = torch.linalg.solve_triangular(a[s:e, s:e].T, b[s:e], upper=True)
    return b


@torch.no_grad()
def solve_ridge(system: RidgeSystem, target: str, relative_alpha: float) -> RidgeProbe:
    """Primal Cholesky solve with `lambda = relative_alpha * trace(G) / d`."""
    dev = system.mu_x.device
    a = system.gram.to(dev, copy=True)
    diag = a.diagonal()
    diag += float(relative_alpha) * diag.mean()
    weight = cholesky_solve_inplace(a, system.cross[target].to(dev, copy=True)).float()
    return RidgeProbe(system.mu_x, system.sd_x, weight, system.mu_y[target], float(relative_alpha))


@torch.no_grad()
def pca_basis(system: RidgeSystem, k: int, *, n_iter: int = 12, oversample: int = 64, seed: int = 0) -> torch.Tensor:
    """Top-`k` eigenvectors `[D, k]` of the training Gram by subspace iteration."""
    dev = system.mu_x.device
    g = system.gram.to(dev)
    d = g.shape[0]
    gen = torch.Generator(device=dev).manual_seed(seed)
    q = torch.linalg.qr(torch.randn((d, min(d, k + oversample)), device=dev, dtype=g.dtype, generator=gen))[0]
    for _ in range(n_iter):
        q = torch.linalg.qr(g @ q)[0]
    small = q.T @ (g @ q)
    return q @ torch.linalg.eigh(0.5 * (small + small.T))[1].flip(1)[:, :k]


@torch.no_grad()
def project_system(system: RidgeSystem, basis: torch.Tensor) -> RidgeSystem:
    g = system.gram.to(basis.device)
    return RidgeSystem(
        basis.T @ (g @ basis), {k: basis.T @ c.to(basis.device) for k, c in system.cross.items()},
        system.mu_x, system.sd_x, system.mu_y,
    )


@torch.no_grad()
def predict_chunked(predict: Callable[[slice], torch.Tensor], n: int, chunk: int = 4096) -> torch.Tensor:
    return torch.cat([predict(sl).float().cpu() for sl in _slices(n, chunk)])


@torch.no_grad()
def select_ridge(
    system: RidgeSystem,
    target: str,
    x_val_fn: ChunkFn,
    y_val_fn: ChunkFn,
    val_weights: np.ndarray,
    *,
    basis: torch.Tensor | None = None,
    relative_alphas: Sequence[float] = RELATIVE_ALPHAS,
    offset_fn: ChunkFn | None = None,
    chunk: int = 4096,
) -> tuple[RidgeProbe, dict[str, Any]]:
    """Choose the ridge strength by weighted squared error on stimulus-disjoint validation rows.

    `offset_fn` is added to the prediction, which gives the second stage of the conditional probe.
    """
    sys_ = system if basis is None else project_system(system, basis)
    dev = sys_.mu_x.device
    w = torch.as_tensor(val_weights, device=dev, dtype=torch.float64)
    curve: dict[float, float] = {}
    best: RidgeProbe | None = None
    for a in relative_alphas:
        try:
            probe = solve_ridge(sys_, target, a)
        except FloatingPointError:
            continue
        if basis is not None:
            probe.weight = basis.float() @ probe.weight
        sse = 0.0
        for sl in _slices(len(val_weights), chunk):
            pred = probe(x_val_fn(sl))
            if offset_fn is not None:
                pred = pred + offset_fn(sl).to(dev)
            err = (pred - y_val_fn(sl).to(dev, torch.float32)).pow(2).sum(1).double()
            sse += float((err * w[sl]).sum())
        curve[float(a)] = sse / float(w.sum())
        if best is None or curve[float(a)] < curve[best.relative_alpha]:
            best = probe
            best.weight = best.weight.to(system.gram.device)  # frees GPU memory between large solves
        del probe
    if best is None:
        raise FloatingPointError("Every ridge strength failed")
    best.weight = best.weight.to(dev)
    tried = sorted(curve)
    return best, {
        "relative_alpha": best.relative_alpha,
        "at_grid_edge": best.relative_alpha in (tried[0], tried[-1]),
        "validation_mse_curve": {f"{k:.3g}": v for k, v in curve.items()},
    }


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


@torch.no_grad()
def spatial_metrics(
    pred: torch.Tensor, gt: torch.Tensor, train_mean: torch.Tensor, *, device: torch.device
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Metrics for one subject: `pred`/`gt` `[N, 15, D]` in the same stimulus order, one row per stimulus.

    `cosine` centres predictions and targets by their cohort means, the definition behind the parent's
    0.0527. R2 is relative to the training-mean predictor. `r2` per stimulus uses the cohort-average
    SST so that its mean is the pooled R2.
    """
    p, g = pred.to(device, torch.float32), gt.to(device, torch.float32)
    mu = train_mean.to(device, torch.float32).reshape(1, N_MODES, -1)
    n = len(p)
    pf, gf = p.flatten(1), g.flatten(1)
    pc, gc = pf - pf.mean(0), gf - gf.mean(0)
    cos = F.cosine_similarity(pc, gc, dim=1)

    sse_mode, sst_mode = (p - g).pow(2).sum(2), (g - mu).pow(2).sum(2)
    r2 = 1.0 - sse_mode.sum(1) / sst_mode.sum(1).mean()
    pm, gm = pc.view_as(p), gc.view_as(g)
    mode_r = ((pm * gm).sum(0) / (pm.pow(2).sum(0) * gm.pow(2).sum(0)).sqrt().clamp_min(1e-12)).mean(1)

    sim = F.normalize((p - mu).flatten(1), dim=1) @ F.normalize((g - mu).flatten(1), dim=1).T
    true = sim.diagonal()[:, None]
    wins = (true > sim).sum(1) + 0.5 * ((true == sim).sum(1) - 1)
    rank = 1 + (sim > true).sum(1)

    # Position discrimination: does predicted position i match GT position i better than position j?
    ps = F.normalize(dct15_to_spatial(p - mu), dim=2)
    gs = F.normalize(dct15_to_spatial(g - mu), dim=2)
    pos = ps @ gs.transpose(1, 2)
    pt = pos.diagonal(dim1=1, dim2=2)[:, :, None]
    pos_acc = ((pt > pos).sum(2) + 0.5 * ((pt == pos).sum(2) - 1)).mean(1) / 15.0

    # The 15-mode Gram has the same nonzero spectrum as the 16-token Gram.
    eig = torch.linalg.eigvalsh((p @ p.transpose(1, 2)).double().cpu()).clamp_min(0)
    q = eig / eig.sum(1, keepdim=True).clamp_min(1e-30)
    erank = torch.exp(-(q * q.clamp_min(1e-30).log()).sum(1))
    erank = torch.where(eig.sum(1) > 0, erank, torch.zeros_like(erank))

    per_stim = {
        "cosine": cos, "r2": r2, "two_way": wins / max(n - 1, 1), "position_acc": pos_acc, "effective_rank": erank,
    }
    per_stim = {k: v.double().cpu().numpy() for k, v in per_stim.items()}
    summary = {k: float(v.mean()) for k, v in per_stim.items()}
    # R2 after one global least-squares gain on this cohort: an upper bound that removes amplitude error.
    dp, dg = (p - mu).flatten(), (g - mu).flatten()
    r_total = float((dp @ dg) / (dp.norm() * dg.norm()).clamp_min(1e-12))
    summary |= {
        "r2_gain_oracle": r_total * abs(r_total),
        "rms_ratio": float(p.pow(2).mean().sqrt() / g.pow(2).mean().sqrt()),
        "top1": float((rank <= 1).float().mean()),
        "top10": float((rank <= 10).float().mean()),
        "median_rank": float(rank.float().median()),
        "mode_pearson": [float(v) for v in mode_r],
        "mode_r2": [float(v) for v in 1.0 - sse_mode.sum(0) / sst_mode.sum(0)],
    }
    return summary, per_stim


def average_by_group(x: torch.Tensor, group: np.ndarray, n_groups: int) -> torch.Tensor:
    """Mean of rows sharing a group index (repetitions of one subject x stimulus)."""
    idx = torch.as_tensor(group, dtype=torch.long)
    out = torch.zeros((n_groups, *x.shape[1:]), dtype=torch.float32).index_add_(0, idx, x.float())
    counts = torch.bincount(idx, minlength=n_groups).float()
    if bool((counts == 0).any()):
        raise ValueError("Every group needs at least one observation")
    return out / counts.view(-1, *([1] * (x.ndim - 1)))
