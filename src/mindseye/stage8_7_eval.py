"""Stage 8.7 — paired evidence: what another look, another update or a denser clock adds to one prediction."""

from __future__ import annotations

from itertools import combinations, product
from math import comb, prod
from typing import Callable, Iterable

import numpy as np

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


__all__ = ["KINDS", "combine"]
