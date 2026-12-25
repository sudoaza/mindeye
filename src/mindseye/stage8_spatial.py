"""Stage 8.5 — spatial prediction on the native 16x16 grid of the image latent.

A field is `[B, 256, 768]` in native RAE coordinates, row by row, with zero mean over the 256 positions. `X = M + G + S16`:
position mean, global offset and spatial field. Coarser grids are block means of the field; the renderer sees them upsampled.
"""

from __future__ import annotations

import copy
import hashlib
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mindseye.stage7_05_dit import get_2d_sincos_pos_embed
from mindseye.stage7_10_spatial import dct15_to_spatial, spatial_to_dct15
from mindseye.stage7_targets import enforce_zero_spatial_mean, pool_spatial_residuals, upsample_spatial_grid_tokens
from mindseye.stage8_inmortal import Attention, finite
from mindseye.stage8_readout import gradient_agreement
from mindseye.stage8_stream import WINDOW, Span
from mindseye.stage8_training import PhasedOptimizer, load_checkpoint, per_image, save_checkpoint

GRID, CELLS, DIM = 16, 256, 768
RESOLUTIONS = (4, 8, 16)
WEIGHTS = {4: 0.4, 8: 0.3, 16: 0.3}
ENERGY_WEIGHT, EPS = 0.10, 1e-8
BANDS = ("4x4", "8x8", "16x16", "mid", "fine", "within cells")


# ---------------------------------------------------------------------------
# Fields, resolutions and bands
# ---------------------------------------------------------------------------


def pooled(field: torch.Tensor, r: int) -> torch.Tensor:
    """`P_r`: block means, `[B, r*r, D]`."""
    return pool_spatial_residuals(field, (r,))[r]


def expanded(coarse: torch.Tensor) -> torch.Tensor:
    """`U_r`: the bilinear upsampling of the renderer, zero spatial mean."""
    return upsample_spatial_grid_tokens(coarse, GRID)


def repeated(coarse: torch.Tensor) -> torch.Tensor:
    """`R_r`: every cell fills its own block of the 16x16 grid."""
    r = round(coarse.shape[1] ** 0.5)
    return coarse.unflatten(1, (r, r)).repeat_interleave(GRID // r, 1).repeat_interleave(GRID // r, 2).flatten(1, 2)


@lru_cache(4)
def _projection(r: int) -> torch.Tensor:
    u = F.interpolate(torch.eye(r, dtype=torch.float64)[None], size=GRID, mode="linear", align_corners=False)[0].T  # [16, r]
    return u @ torch.linalg.pinv(u)


def projected(field: torch.Tensor, r: int) -> torch.Tensor:
    """The closest field that an r x r grid can express after bilinear upsampling. Such a field comes back unchanged.

    `expanded(pooled(field, r))` does not have this property: it smooths a second time."""
    p = _projection(r).to(field)
    return enforce_zero_spatial_mean(torch.einsum("ij,bjkd,lk->bild", p, field.unflatten(1, (GRID, GRID)), p).flatten(1, 2))


def bands(field: torch.Tensor) -> dict[str, torch.Tensor]:
    """The three grids, and the orthogonal parts between them: `field = R4(4x4) + mid + fine`."""
    p4, p8 = pooled(field, 4), pooled(field, 8)
    low, middle = repeated(p4), repeated(p8)
    return {"4x4": p4, "8x8": p8, "16x16": field, "mid": middle - low, "fine": field - middle, "within cells": field - low}


def shuffled_within_cells(field: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Positions exchanged inside every 4x4 block, the same way for all features. Block means stay as they are."""
    b, n = len(field), GRID // 4
    x = field.unflatten(1, (4, n, 4, n)).transpose(2, 3).reshape(b, 16, n * n, -1)
    order = torch.rand(b, 16, n * n, device=field.device, generator=generator).argsort(2)
    x = x.gather(2, order[..., None].expand_as(x))
    return x.reshape(b, 4, 4, n, n, -1).transpose(2, 3).reshape(field.shape)


def composed(position_mean: torch.Tensor, global_native: torch.Tensor, field: torch.Tensor, g_gain: float, s_gain: float) -> torch.Tensor:
    """Latent `[B, 768, 16, 16]` for the renderer. Position mean and both gains are applied here and nowhere else."""
    z = position_mean.float() + g_gain * global_native.float()[:, None] + s_gain * field.float()
    return finite("composed latent", z).transpose(1, 2).unflatten(2, (GRID, GRID)).contiguous()


def spatial_scores(pred: torch.Tensor, target: torch.Tensor, center: torch.Tensor) -> dict[str, torch.Tensor]:
    """One value per row, both sides centered with the mean training field.

    `products/*` holds `p.y`, `p.p`, `y.y`, from which cosines and errors at any gain follow. A cosine without a direction is NaN.
    The layout test mirrors the centered target, so that the asymmetry of the center cannot decide it. No preference counts as half.
    """
    p, y = finite("spatial prediction", pred.float()) - center, finite("spatial target", target.float()) - center
    a, b, out = bands(p), bands(y), {}
    for k in BANDS:
        u, v = a[k].flatten(1), b[k].flatten(1)
        s = torch.stack([(u * v).sum(1), (u * u).sum(1), (v * v).sum(1)], 1).double()
        out[f"products/{k}"] = s
        size = (s[:, 1] * s[:, 2]).sqrt()
        out[k] = torch.where(size > 1e-12, s[:, 0] / size.clamp(min=1e-12), torch.nan)
    out["native score"] = sum(w * out[f"{r}x{r}"] for r, w in WEIGHTS.items())
    ca, cb = spatial_to_dct15(a["4x4"]), spatial_to_dct15(b["4x4"])
    out["modes"] = torch.stack([(ca * cb).sum(2), (ca * ca).sum(2), (cb * cb).sum(2)], 2).double()
    for k in ("4x4", "16x16"):
        sim = F.normalize(a[k], dim=2) @ F.normalize(b[k], dim=2).transpose(1, 2)
        out[f"position accuracy {k}"] = (sim.argmax(2) == torch.arange(sim.shape[1], device=sim.device)).double().mean(1)
    mirrored = y.unflatten(1, (GRID, GRID)).flip(2).flatten(1, 2)  # same length as `y`: the products decide
    out["right layout, not mirrored"] = 0.5 * (1 + torch.sign((p * y).sum((1, 2)) - (p * mirrored).sum((1, 2))).double())
    return out


def best_gain(products: torch.Tensor) -> float:
    """Least-squares gain from the products of calibration rows."""
    return float(products[:, 0].sum() / products[:, 1].sum())


def relative_error(products: torch.Tensor, gain: float = 1.0) -> float:
    """Squared error relative to the mean training field. Below 1 is better than that mean."""
    py, pp, yy = products.sum(0).tolist()
    return (yy - 2 * gain * py + gain**2 * pp) / yy


# ---------------------------------------------------------------------------
# Heads
# ---------------------------------------------------------------------------


class CoarseHead(nn.Module):
    """Attentive pool and folded ridge: 15 DCT coefficients in native units, as a 4x4 grid."""

    def __init__(self, pool: nn.Module, ridge: nn.Linear) -> None:
        super().__init__()
        self.pool, self.ridge = copy.deepcopy(pool), copy.deepcopy(ridge)

    def grid(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.from_pooled(self.pool(tokens.float()).float())

    def from_pooled(self, x: torch.Tensor) -> torch.Tensor:
        return enforce_zero_spatial_mean(dct15_to_spatial(self.ridge(x).float().unflatten(1, (15, -1))))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return expanded(self.grid(tokens))


class DecoderBlock(nn.Module):
    """Pre-norm: cross-attention to the memory, self-attention, MLP."""

    def __init__(self, dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.norms = nn.ModuleList(nn.LayerNorm(dim) for _ in range(3))
        self.cross, self.own = Attention(dim, heads), Attention(dim, heads)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.cross(self.norms[0](x), memory))
        h = self.norms[1](x)
        x = x + self.drop(self.own(h, h))
        return x + self.drop(self.mlp(self.norms[2](x)))


class NativeHead(nn.Module):
    """256 spatial queries read the EEG tokens and the pooled global state, and correct a fixed coarse field.

    `limit` forces the correction through a 4x4 or 8x8 grid: the same model without native resolution. Without `eeg_tokens`
    the memory holds the pooled state only. The output layer starts at zero, so an untrained head returns the coarse field.
    """

    def __init__(self, scale: float, *, limit: int = GRID, eeg_tokens: bool = True, dim: int = 256, heads: int = 8, blocks: int = 2,
                 dropout: float = 0.10, channels: int = 63) -> None:
        super().__init__()
        if not 0 < scale < float("inf"):
            raise ValueError(f"the RMS of the coarse field has to be positive, got {scale}")
        self.limit, self.eeg_tokens = limit, eeg_tokens
        self.token_in = nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, dim))
        self.state_in = nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, dim))
        self.blocks = nn.ModuleList(DecoderBlock(dim, heads, dropout) for _ in range(blocks))
        self.norm, self.output = nn.LayerNorm(dim), nn.Linear(dim, DIM, bias=False)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.zeros_(self.output.weight)
        self.channel, self.state_type, self.query = (nn.Parameter(0.02 * torch.randn(n, dim)) for n in (channels, 1, CELLS))
        if not eeg_tokens:  # removed after the draws, so that all variants of a seed start from the same weights
            del self.token_in, self.channel
        self.register_buffer("place", torch.as_tensor(get_2d_sincos_pos_embed(dim, GRID)).float())
        self.register_buffer("scale", torch.tensor(float(scale)))

    def correction(self, tokens: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """`[B, 256, 768]` in native units, before any limit."""
        with torch.autocast(tokens.device.type, dtype=torch.bfloat16):
            memory = [self.state_in(state.float())[:, None] + self.state_type]
            if self.eeg_tokens:
                memory.insert(0, self.token_in(tokens.float()) + self.channel)
            memory, x = torch.cat(memory, 1), (self.place + self.query).expand(len(state), -1, -1)
            for block in self.blocks:
                x = block(x, memory)
        with torch.autocast(tokens.device.type, enabled=False):
            return self.scale * enforce_zero_spatial_mean(self.output(self.norm(x.float())))

    def forward(self, tokens: torch.Tensor, state: torch.Tensor, coarse: torch.Tensor, limit: int | None = None) -> torch.Tensor:
        delta, r = self.correction(tokens, state), limit or self.limit
        return enforce_zero_spatial_mean(coarse + (delta if r == GRID else expanded(pooled(delta, r))))

    def groups(self) -> dict[str, list[nn.Parameter]]:
        """New weights, the output layer with its own rate, and everything that gets no weight decay."""
        plain = [p for n, p in self.named_parameters() if p.ndim < 2 or n in ("channel", "state_type", "query")]
        ids = {id(p) for p in (*plain, self.output.weight)}
        return {"new": [p for p in self.parameters() if id(p) not in ids], "undecayed": plain, "output": [self.output.weight]}


def state_digest(*modules: nn.Module) -> str:
    """Checksum of all weights: frozen parts must have the same one before and after training."""
    h = hashlib.sha256()
    for m in modules:
        for k, v in m.state_dict().items():
            h.update(k.encode() + v.detach().cpu().contiguous().flatten().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Losses and training
# ---------------------------------------------------------------------------


def field_losses(pred: Mapping[int, torch.Tensor], target: torch.Tensor, center: torch.Tensor, energy: Mapping[int, float],
                 weights: Mapping[int, float]) -> dict[str, torch.Tensor]:
    """Weighted loss per grid: direction, plus the squared error relative to the mean energy of the training targets.

    `pred[r]` is the zero-mean prediction on the r x r grid; `target` and `center` are native fields."""
    out = {}
    for r, w in weights.items():
        c = pooled(center[None], r)
        p, y = (pred[r].float() - c).flatten(1), (pooled(target.float(), r) - c).flatten(1)
        out[f"{r}x{r}"] = w * ((1 - F.cosine_similarity(p, y, eps=EPS)).mean() + ENERGY_WEIGHT * (p - y).pow(2).mean() / max(energy[r], EPS))
    return out


def train_head(model: nn.Module, optimizer: PhasedOptimizer, epochs: Sequence[Sequence[Any]], losses: Callable[[Any], dict[str, torch.Tensor]],
               check: Callable[[], dict[str, float]], usable: Callable[[dict[str, float]], bool], path: Path, run_digest: str, *,
               measure_every: int = 100, stop_after: int | None = None) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Train over `epochs` of batches and return the weights of the best usable check and the report.

    Epoch 0 is the untrained model. `check()["score"]` decides, ties go to the earlier epoch. State is written after every epoch
    and resumed from there, with the random state, so an interrupted run ends with the same weights.
    """
    generator = torch.Generator()  # only to fill the checkpoint format
    weights = lambda: {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}  # noqa: E731
    saved = load_checkpoint(path, run_digest, generator)
    if saved is None:
        model.eval()
        optimizer.start_phase(sum(map(len, epochs)))
        saved = {"epoch": 0, "best": weights(), "checks": [{"epoch": 0, "usable": True, **check()}], "history": []}
    else:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
    best, checks, history = saved["best"], saved["checks"], saved["history"]
    for e in range(saved["epoch"], len(epochs) if stop_after is None else stop_after):
        model.train()
        for batch in epochs[e]:
            step = optimizer.step_in_phase
            terms = losses(batch)
            finite("loss", torch.stack(list(terms.values())))
            measured = step % measure_every == 0
            row: dict[str, Any] = {"step": step} | {k: float(v.detach()) for k, v in terms.items()}
            if measured and len(terms) > 1:
                row["gradients"] = {f"{a} and {b}": gradient_agreement({a: terms[a], b: terms[b]}, optimizer.groups) for a, b in combinations(terms, 2)}
            sum(terms.values()).backward()
            update = optimizer.step(measure=measured)
            if measured:
                history.append(row | {k: update[k] for k in ("gradient_norm", "group_gradient_norm", "relative_update")})
        model.eval()
        now: dict[str, Any] = {"epoch": e + 1, **check()}
        now["usable"] = bool(usable(now))
        if now["usable"] and now["score"] > max(c["score"] for c in checks if c["usable"]):
            best = weights()
        checks.append(now)
        save_checkpoint(path, run_digest, generator, {"model": weights(), "best": best, "optimizer": optimizer.state_dict(), "epoch": e + 1, "checks": checks, "history": history})
    used = max((c for c in checks if c["usable"]), key=lambda c: c["score"])  # the first of equal scores
    for k, v in best.items():
        finite(k, v)
    return best, {"steps": optimizer.step_in_phase, "used": used, "checks": checks, "history": history, "displacement": optimizer.displacement()}


# ---------------------------------------------------------------------------
# Windows: overlap, and updates on the clock of the recording
# ---------------------------------------------------------------------------


def window_union(onset: np.ndarray, ages: Iterable[int]) -> tuple[np.ndarray, np.ndarray]:
    """First and one-past-last 5 ms sample that any window of a presentation reads."""
    ages = list(ages)
    first = lambda a: np.round((onset + a - WINDOW) / 5).astype(int)  # noqa: E731
    return first(min(ages)), first(max(ages)) + WINDOW // 5


def overlapping(a: tuple[np.ndarray, np.ndarray], place_a: np.ndarray, b: tuple[np.ndarray, np.ndarray], place_b: np.ndarray) -> np.ndarray:
    """Mask of the half-open intervals in `a` that share a sample with any interval of `b` in the same recording."""
    out = np.zeros(len(place_a), bool)
    for p in np.unique(place_a):
        i, j = np.flatnonzero(place_a == p), np.flatnonzero(place_b == p)
        out[i] = ((a[0][i, None] < b[1][j]) & (b[0][j] < a[1][i, None])).any(1)
    return out


def recording_ticks(spans: Iterable[Span], phase: int, stride: int = 100) -> np.ndarray:
    """Window starts whose ends fall on `phase` modulo `stride` in recording time, for all spans of one recording."""
    out = [np.arange(s.start + (phase - s.start) % stride, s.stop - WINDOW + 1, stride) for s in spans]
    return np.concatenate(out) if out else np.zeros(0, int)


def nearest_tick(onset: np.ndarray, ends: np.ndarray, center: int, reach: int) -> np.ndarray:
    """For every event the update closest to `onset + center`, the earlier one in a tie, or -1. `ends` is sorted."""
    return _nearest(onset + center, ends, reach)


def nearest_event(onset: np.ndarray, ends: np.ndarray, center: int, reach: int) -> np.ndarray:
    """For every update the event whose `onset + center` is closest, the earlier one in a tie, or -1. `onset` is sorted."""
    return _nearest(ends, onset + center, reach)


def _nearest(x: np.ndarray, grid: np.ndarray, reach: int) -> np.ndarray:
    if not len(grid):
        return np.full(len(x), -1)
    right = np.searchsorted(grid, x)
    lo, hi = np.maximum(right - 1, 0), np.minimum(right, len(grid) - 1)
    k = np.where(np.abs(grid[lo] - x) <= np.abs(grid[hi] - x), lo, hi)
    return np.where(np.abs(grid[k] - x) <= reach, k, -1)


# ---------------------------------------------------------------------------
# Statistics: images are the unit
# ---------------------------------------------------------------------------


def by_image(values: torch.Tensor, stim: torch.Tensor, n: int, presentation: torch.Tensor | None = None) -> torch.Tensor:
    """Mean per image of the mean per presentation. `values [..., N]`: leading axes (timings, seeds) are averaged first.

    NaN marks undefined scores, which are left out; an image without any score is NaN."""
    v = values.double().reshape(-1, values.shape[-1]).nanmean(0)
    on = torch.isfinite(v)
    if presentation is not None:
        ids, row = presentation.unique(return_inverse=True)
        first = torch.zeros(len(ids), dtype=torch.long, device=stim.device).scatter_(0, row, stim)
        v, stim = per_image(v[on], row[on], len(ids)), first
        on = torch.isfinite(v)
    return per_image(v[on], stim[on], n)


@lru_cache(8)
def _resamples(n: int, draws: int) -> np.ndarray:
    return np.random.default_rng(0).integers(0, n, (draws, n))


def bootstrap(values: torch.Tensor, draws: int = 5000) -> dict[str, float]:
    """`interval` with a two-sided p value against zero. Resamples are drawn once per number of images: there are thousands of calls."""
    v = values[torch.isfinite(values)].double().cpu().numpy()
    if not len(v):
        return {"mean": float("nan"), "low": float("nan"), "high": float("nan"), "images": 0, "p": float("nan")}
    means = v[_resamples(len(v), draws)].mean(1)
    tail = min((means <= 0).sum(), (means >= 0).sum())
    return {"mean": float(v.mean()), "low": float(np.quantile(means, 0.025)), "high": float(np.quantile(means, 0.975)), "images": len(v),
            "p": float(min(1.0, 2 * (1 + tail) / (draws + 1)))}


def hashed_order(ids: Iterable[int], prefix: str = "85/") -> list[int]:
    """Image ids in the order of the SHA-256 of `prefix` and the decimal id."""
    return sorted((int(i) for i in ids), key=lambda i: hashlib.sha256(f"{prefix}{i}".encode()).hexdigest())
