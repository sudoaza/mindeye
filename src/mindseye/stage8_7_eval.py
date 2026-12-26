"""Stage 8.7 — paired evidence: what another look, another update or a denser clock adds to one prediction, and the simple ways to use earlier predictions."""

from __future__ import annotations

from itertools import combinations, product
from math import comb, prod
from typing import Callable, Iterable

import numpy as np
import torch
import torch.nn.functional as F

KINDS = ("same run", "across runs", "different participants")


def _draw(count: int, limit: int, every: Callable[[], Iterable[tuple[int, ...]]], one: Callable[[np.random.Generator], list[int]], rng: np.random.Generator) -> list[tuple[int, ...]]:
    """All combinations up to `limit`, otherwise `limit` different random ones."""
    if count <= limit:
        return list(every())
    found: dict[tuple[int, ...], None] = {}
    while len(found) < limit:
        found.setdefault(tuple(sorted(one(rng))))
    return list(found)


def combine(image: np.ndarray, person: np.ndarray, recording: np.ndarray, k: int, kind: str, limit: int = 100, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """`[M, k]` rows of one image, and the group of each combination. A group is one image with one person (and one run, for `same run`).

    `across runs` takes every presentation from another recording of the same person, `different participants` every one from another person."""
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind}")
    rng, rows, groups = np.random.default_rng([seed, k, KINDS.index(kind)]), [], []
    keys = {"same run": (image, person, recording), "across runs": (image, person), "different participants": (image,)}[kind]
    order = np.lexsort(keys[::-1])
    stacked = np.stack(keys, 1)[order]
    for members in np.split(order, np.flatnonzero((np.diff(stacked, axis=0) != 0).any(1)) + 1):
        if len(members) < k:
            continue
        if kind == "same run":
            got = _draw(comb(len(members), k), limit, lambda m=members: combinations(m.tolist(), k), lambda r, m=members: r.choice(m, k, replace=False).tolist(), rng)
        else:
            unit = (recording if kind == "across runs" else person)[members]
            parts = [members[unit == u].tolist() for u in np.unique(unit)]
            if len(parts) < k:
                continue
            sets = list(combinations(range(len(parts)), k))
            size = np.array([prod(len(parts[i]) for i in s) for s in sets], float)
            got = _draw(int(size.sum()), limit, lambda: (c for s in sets for c in product(*(parts[i] for i in s))),  # noqa: B023
                        lambda r: [parts[i][r.integers(len(parts[i]))] for i in sets[r.choice(len(sets), p=size / size.sum())]], rng)  # noqa: B023
        groups += [groups[-1] + 1 if groups else 0] * len(got)
        rows += got
    return np.array(rows, dtype=int).reshape(-1, k), np.array(groups, dtype=int)


# ---------------------------------------------------------------------------
# Simple history: rows are the updates of whole states in order, `prior` counts the updates since the reset
# ---------------------------------------------------------------------------


def history(prior: np.ndarray, taps: int, rows: np.ndarray | None = None) -> np.ndarray:
    """`[N, taps]` rows of the current and the earlier updates of the same state, -1 where there is none. For all updates or for `rows`."""
    k, rows = np.arange(taps), np.arange(len(prior)) if rows is None else rows
    return np.where(prior[rows, None] >= k, rows[:, None] - k, -1)


def mix(x: torch.Tensor, valid: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Weighted mean over the second axis of `x [N, K, ...]`. The weights of valid taps are scaled to a sum of one; without any the current update is used."""
    w = valid * weight
    total = w.sum(1, keepdim=True)
    first = F.one_hot(torch.zeros(len(x), dtype=torch.long, device=x.device), x.shape[1]).to(w)
    w = torch.where(total > 0, w / total.clamp(min=1e-12), first)
    return (x * w.reshape(*w.shape, *[1] * (x.ndim - 2))).sum(1)


def ema(x: torch.Tensor, prior: np.ndarray, w: float) -> torch.Tensor:
    """`(1 - w) current + w previous output`, started with the first update of every state."""
    out, order = x.clone(), np.argsort(prior, kind="stable")
    for at in np.split(order, np.flatnonzero(np.diff(prior[order])) + 1):
        if len(at) and prior[at[0]] > 0:
            k = torch.as_tensor(at, device=x.device)
            out[k] = (1 - w) * x[k] + w * out[k - 1]
    return out


def switch_errors(pred: torch.Tensor, now: torch.Tensor, before: torch.Tensor) -> torch.Tensor:
    """1 where a prediction is closer to the previous image than to the current one, one half in a tie."""
    a, b = F.cosine_similarity(pred, now), F.cosine_similarity(pred, before)
    return (b > a).double() + 0.5 * (a == b).double()


__all__ = ["KINDS", "combine", "ema", "history", "mix", "switch_errors"]
