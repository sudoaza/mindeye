"""Stage 8.7 — which presentations are trained in which update, and which path of the direct model wins."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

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


__all__ = ["exposure", "family", "identity_schedule", "needs_tied", "visits"]
