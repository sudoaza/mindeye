"""Stage 8.7A — what a second look at an image adds: from the same participant, from another one, or from another window of the same look."""

from __future__ import annotations

from itertools import combinations
from typing import Any, Mapping, Sequence

import numpy as np

KINDS = ("within", "between")


def subsets(image: np.ndarray, subject: np.ndarray, k: int, kind: str, limit: int = 12, seed: int = 0) -> np.ndarray:
    """`[M, k]` row numbers of presentations of one image: all of one participant (`within`) or all of different ones (`between`).

    At most `limit` random subsets for every image and participant, or for every image. The order inside a subset carries no meaning."""
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind}")
    rng, out = np.random.default_rng(seed), []
    for i in np.unique(image):
        rows = np.flatnonzero(image == i)
        people = [rows[subject[rows] == s] for s in np.unique(subject[rows])]
        if kind == "within":
            for own in people:
                every = list(combinations(own.tolist(), k))
                out += [every[j] for j in rng.permutation(len(every))[:limit]]
        elif len(people) >= k:
            found = {tuple(sorted(int(rng.choice(people[p])) for p in rng.permutation(len(people))[:k])) for _ in range(4 * limit)}
            out += sorted(found, key=lambda v: rng.random())[:limit]
    return np.array(out, dtype=int).reshape(-1, k)


def noise_correlation(same: Mapping[str, np.ndarray], repeat: Mapping[str, np.ndarray], draws: int = 2000, seed: int = 0) -> dict[str, float]:
    """Correlation of the errors of two windows of one presentation.

    `same` and `repeat` hold one mean dot product per image for the window pairs `ab`, `aa` and `bb`: within one presentation, and between two
    presentations of the image to the same participant. The second holds only what the image causes, so the difference is noise."""
    part = np.stack([same[k] - repeat[k] for k in ("ab", "aa", "bb")])
    ratio = lambda m: m[0] / np.sqrt(m[1] * m[2])  # noqa: E731
    pick = np.random.default_rng(seed).integers(0, part.shape[1], (draws, part.shape[1]))
    with np.errstate(invalid="ignore"):
        drawn = ratio(part[:, pick].mean(2))
    return {"mean": float(ratio(part.mean(1))), "low": float(np.nanquantile(drawn, 0.025)), "high": float(np.nanquantile(drawn, 0.975)), "images": part.shape[1]}


def independent_windows(correlation: np.ndarray) -> float:
    """How many windows with independent errors reduce the noise as much as the mean of these. `[k, k]` with ones on the diagonal."""
    return float(len(correlation) ** 2 / np.asarray(correlation).sum())


# ---------------------------------------------------------------------------
# Rules, fixed before the scores were read
# ---------------------------------------------------------------------------

LONGER = 0.10  # J that longer training has to add in the mean of the seeds


def query_choice(eight_minus_one: Mapping[str, Mapping[str, float]]) -> int:
    """Eight queries stay only if they are better than one in identification or in the 4x4 cosine, with an interval above 0."""
    return 8 if any(eight_minus_one[k]["low"] > 0 for k in ("pairwise @ off-center", "4x4 @ off-center")) else 1


def longer_choice(gain: float, longer_minus_before: Mapping[str, Mapping[str, float]]) -> bool:
    """Longer training is used if J grows by `LONGER` and identification does not fall at 510 ms by more than a point."""
    return gain >= LONGER and longer_minus_before["pairwise @ aligned"]["low"] > -0.01


def accumulation_allowed(fused: Mapping[str, float], later: Mapping[str, float]) -> bool:
    """Learning to accumulate (8.7D) needs a decoder: 55% with all updates of a presentation together, and later updates above chance."""
    return fused["mean"] >= 0.55 and later["low"] > 0.5


# ---------------------------------------------------------------------------
# Two complementary blind forms
# ---------------------------------------------------------------------------


def forms(identities: Sequence[Any], strata: Sequence[Any], models: tuple[str, str], seed: int) -> list[list[dict[str, Any]]]:
    """Every identity once per form, with one model in form 1 and the other in form 2. Balanced in every stratum; order and side are the same in both."""
    rng, first = np.random.default_rng(seed), {}
    turn = int(rng.integers(2))
    for s in sorted(set(strata)):
        own = [i for i, v in zip(identities, strata) if v == s]
        for i in rng.permutation(len(own)):
            first[own[i]], turn = turn, 1 - turn
    order, side = [identities[i] for i in rng.permutation(len(identities))], rng.permutation(np.arange(len(identities)) % 2)
    return [[{"identity": k, "model": models[first[k] ^ f], "answer": "ab"[side[j]]} for j, k in enumerate(order)] for f in (0, 1)]


def score_forms(key: Mapping[str, Mapping[str, Mapping[str, Any]]], answers: Sequence[Mapping[str, str]], models: tuple[str, str], draws: int = 5000) -> dict[str, Any]:
    """`answers` has one row per evaluator and trial: evaluator, form, trial, choice (a or b), confidence (1 to 4). Paired by image identity."""
    hits: dict[Any, dict[str, list[float]]] = {}
    sure: dict[str, list[tuple[float, float]]] = {m: [] for m in models}
    used: dict[str, str] = {}
    for r in answers:
        if used.setdefault(r["evaluator"], r["form"]) != r["form"]:
            raise ValueError(f"evaluator {r['evaluator']} filled in both forms and saw every image twice")
        t = key[r["form"]][r["trial"]]
        if r["choice"] not in ("a", "b") or not 1 <= int(r["confidence"]) <= 4:
            raise ValueError(f"unreadable answer {dict(r)}")
        hit = float(r["choice"] == t["answer"])
        hits.setdefault(str(t["identity"]), {m: [] for m in models})[t["model"]].append(hit)
        sure[t["model"]].append((float(r["confidence"]), hit))
    out: dict[str, Any] = {"evaluators": {f: sum(v == f for v in used.values()) for f in key}, "models": {
        m: {"answers": len(v), "accuracy": float(np.mean([h for _, h in v])) if v else None, "confidence": float(np.mean([c for c, _ in v])) if v else None} for m, v in sure.items()}}
    both = np.array([np.mean(d[models[1]]) - np.mean(d[models[0]]) for d in hits.values() if all(d.values())])
    if len(both):
        drawn = both[np.random.default_rng(0).integers(0, len(both), (draws, len(both)))].mean(1)
        out[f"{models[1]} - {models[0]}"] = {"mean": float(both.mean()), "low": float(np.quantile(drawn, 0.025)), "high": float(np.quantile(drawn, 0.975)), "images": len(both)}
    return out
