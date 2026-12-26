"""Stage 8.7 — which presentations and stream updates are trained in which step, the task loss, and which path of the direct model wins."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

SIMPLER = 0.05  # J within which the simpler model is preferred, and by which a new one has to beat its parent
TIED_IF = {"global": 0.005, "spatial": 0.002, "rank": 1.2}


def visits(image: np.ndarray, subject: np.ndarray, rng: np.random.Generator) -> list[list[int]]:
    """For every image its rows in the order in which they are used: participants in turn, each through its own presentations."""
    order, out = np.lexsort((subject, image)), []
    for rows in np.split(order, np.flatnonzero(np.diff(image[order])) + 1):
        parts = [rng.permutation(rows[subject[rows] == s]).tolist() for s in rng.permutation(np.unique(subject[rows]))]
        out.append([p[k] for k in range(max(map(len, parts))) for p in parts if k < len(p)])
    return out


def identity_schedule(image: np.ndarray, subject: np.ndarray, steps: int, batch: int, seed: int) -> np.ndarray:
    """`[steps, batch]` rows. One pass shows every image once; the last batch of a pass is filled with -1. Passes follow each other until `steps`."""
    rng = np.random.default_rng(seed)
    order, out, e = visits(image, subject, rng), [], 0
    while sum(map(len, out)) < steps:
        rows = np.array([order[i][e % len(order[i])] for i in rng.permutation(len(order))])
        out.append(np.pad(rows, (0, -len(rows) % batch), constant_values=-1).reshape(-1, batch))
        e += 1
    return np.concatenate(out)[:steps]


def exposure(order: np.ndarray, image: np.ndarray, subject: np.ndarray) -> dict[str, object]:
    rows = order[order >= 0]
    return {"updates": len(order), "presentations": len(rows), "different presentations": len(np.unique(rows)), "images": len(np.unique(image[rows])), "by participant": np.bincount(subject[rows]).tolist()}


def needs_tied(eight_minus_one: Mapping[str, float], rank: float) -> bool:
    """A control with eight equal slots is needed if the eight queries matter although their reads are nearly the same."""
    return rank < TIED_IF["rank"] and (abs(eight_minus_one["global"]) >= TIED_IF["global"] or abs(eight_minus_one["spatial"]) >= TIED_IF["spatial"])


def family(mean_j: Mapping[str, float], simplest_first: Sequence[str], parent: str, parent_j: float) -> str:
    """The simplest arm within 0.05 J of the best one, if it beats the parent by as much. J is the mean over the seeds."""
    best = max(mean_j[k] for k in simplest_first)
    pick = next(k for k in simplest_first if mean_j[k] >= best - SIMPLER)
    return pick if mean_j[pick] >= parent_j + SIMPLER else parent


# ---------------------------------------------------------------------------
# Streams
# ---------------------------------------------------------------------------


def lanes(recordings: Sequence[np.ndarray], count: int, length: int, rng: np.random.Generator) -> np.ndarray:
    """`[chunks, length, lanes]` positions of updates, -1 where a lane has none. Every recording runs through one lane in its own order, so a state can be
    carried from chunk to chunk; where it has to restart is a property of the update. Only the order of the recordings is random."""
    parts: list[list[np.ndarray]] = [[] for _ in range(min(count, len(recordings)))]
    for k in rng.permutation(len(recordings)):
        min(parts, key=lambda v: sum(map(len, v))).append(np.asarray(recordings[k]))
    rows = [np.concatenate(v) for v in parts]
    out = np.full((-(-max(map(len, rows)) // length) * length, len(rows)), -1)
    for j, v in enumerate(rows):
        out[: len(v), j] = v
    return out.reshape(-1, length, len(rows))


def presentation_weights(presentation: np.ndarray) -> np.ndarray:
    """Every presentation counts once, however many of its updates are trained. -1 marks updates without a target."""
    ids, at, n = np.unique(presentation, return_inverse=True, return_counts=True)
    return np.where(presentation < 0, 0.0, 1.0 / n[at])


# ---------------------------------------------------------------------------
# The task loss, on centered native predictions
# ---------------------------------------------------------------------------


def gallery(own: torch.Tensor, pool: torch.Tensor, size: int, seed: Sequence[int]) -> torch.Tensor:
    """`size` different target rows: those of the batch first, then others of the fit pool. Depends on the seed only."""
    ids = own.unique()
    if len(ids) >= size:
        return ids
    rest = pool[~torch.isin(pool, ids)]
    pick = np.random.default_rng(list(seed)).choice(len(rest), size - len(ids), replace=False)
    return torch.cat([ids, rest[torch.as_tensor(np.sort(pick), device=rest.device)]])


def task_loss(glob: torch.Tensor, grid: torch.Tensor, at: torch.Tensor, columns: torch.Tensor, targets: Mapping[str, torch.Tensor], energy: float, weight: torch.Tensor, total: float | None = None) -> dict[str, torch.Tensor]:
    """`G` and `0.35 S` of the plan, 6.1, as weighted means over the rows. `glob [B, 768]` and `grid [B, 16, 768]` have the fit means removed, as have
    `targets["glob"]` and `targets["grid"]`; `at` and `columns` are rows of the targets, and every image of the batch is one of the columns.
    `total` is the weight that a step holds on average: with it a presentation counts the same in a full and in a sparse step. Without it the step is a mean."""
    y, s = targets["glob"][at].float(), targets["grid"][at].float()
    if not (torch.isfinite(y).all() and torch.isfinite(s).all()):
        raise FloatingPointError("a required target is not finite")
    order = columns.sort().values
    own = torch.searchsorted(order, at)
    if not len(at) or len(order.unique()) != len(order) or not torch.equal(order[own.clamp(max=len(order) - 1)], at):
        raise ValueError("the loss needs rows, and a gallery of different images that contains all of theirs")
    w, glob, grid = weight.float() / (weight.float().sum() if total is None else total), glob.float(), grid.float()
    sim = F.normalize(glob, dim=1, eps=1e-6) @ F.normalize(targets["glob"][order].float(), dim=1, eps=1e-6).T
    g = 1 - F.cosine_similarity(glob, y, dim=1, eps=1e-6) + 0.25 * F.cross_entropy(sim / 0.07, own, reduction="none")
    f = 1 - F.cosine_similarity(grid.flatten(1), s.flatten(1), dim=1, eps=1e-6) + 0.10 * (grid - s).square().mean((1, 2)) / max(energy, 1e-6)
    return {"global": (w * g).sum(), "spatial": 0.35 * (w * f).sum()}


__all__ = ["exposure", "family", "gallery", "identity_schedule", "lanes", "needs_tied", "presentation_weights", "task_loss", "visits"]
