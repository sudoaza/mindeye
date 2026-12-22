"""Stage 7.10A — class-balanced CLIP-text semantic scoring against frozen THINGS annotations.

Diagnostic only: these results never select a reconstruction checkpoint. Every statistic averages
over subjects and seeds first, then resamples stimuli.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Sequence

import numpy as np

MIN_CLASS_SIZE = 3


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _wins(sim: np.ndarray) -> np.ndarray:
    """`[N, K, K]` wins of class k over class j for every stimulus (ties count 0.5)."""
    return (sim[:, :, None] > sim[:, None, :]) + 0.5 * (sim[:, :, None] == sim[:, None, :])


def _ci(values: np.ndarray) -> list[float] | None:
    v = values[np.isfinite(values)]
    return [float(q) for q in np.percentile(v, [2.5, 97.5])] if len(v) else None


def _balanced(values: np.ndarray, labels: np.ndarray, weights: np.ndarray, n_classes: int) -> np.ndarray:
    """Macro average over classes for each bootstrap weight row `[B, N]` (absent classes are skipped)."""
    onehot = np.eye(n_classes)[labels]
    num, den = (weights * values) @ onehot, weights @ onehot
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nanmean(np.where(den > 0, num / den, np.nan), axis=1)


def exact_concept_wins(embeds: np.ndarray, concept_text: np.ndarray, concepts: Sequence[str]) -> np.ndarray:
    """Per-stimulus accuracy `[N]` of the true concept text against every other-concept text; `embeds [N, D]`."""
    names = np.asarray(concepts)
    different = names[:, None] != names[None, :]
    sim = _unit(embeds) @ _unit(concept_text).T
    true = np.diag(sim)[:, None]
    return (((true > sim) + 0.5 * (true == sim)) * different).sum(1) / different.sum(1)


def binary_auc(
    scores: np.ndarray, labels: Sequence[int | None], *, n_boot: int, n_perm: int, rng: np.random.Generator
) -> dict[str, Any]:
    """ROC-AUC of `scores [R, N]` averaged over R runs; `None` labels are excluded, not negative."""
    keep = np.array([l is not None for l in labels])
    y = np.array([int(l) for l in labels if l is not None])
    s = scores[:, keep]
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    out: dict[str, Any] = {"n_pos": len(pos), "n_neg": len(neg), "n_missing": int((~keep).sum())}
    if min(len(pos), len(neg)) < MIN_CLASS_SIZE:
        return out | {"auc": None}
    full = np.mean([(r[:, None] > r[None, :]) + 0.5 * (r[:, None] == r[None, :]) for r in s], axis=0)

    def auc(p: np.ndarray, q: np.ndarray) -> float:
        return float(full[np.ix_(p, q)].mean())

    boot = np.array([auc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(n_boot)])
    null = np.array([auc(o[: len(pos)], o[len(pos):]) for o in (rng.permutation(len(y)) for _ in range(n_perm))])
    obs = auc(pos, neg)
    return out | {
        "auc": obs, "ci95": _ci(boot),
        "shuffled_label_auc_mean": float(null.mean()), "shuffled_label_auc_95": _ci(null),
        "p_shuffle": float((1 + np.sum(null >= obs)) / (n_perm + 1)),
        "majority_accuracy": float(max(len(pos), len(neg)) / len(y)), "majority_auc": 0.5,
    }


def score_semantics(
    embeds: np.ndarray,
    annotations: Sequence[Mapping[str, Any]],
    concept_text: np.ndarray,
    category_text: Mapping[str, np.ndarray],
    contrast_text: Mapping[str, tuple[np.ndarray, np.ndarray]],
    *,
    n_boot: int = 2000,
    n_perm: int = 1000,
    seed: int = 20260810,
) -> dict[str, Any]:
    """Score `embeds [R, N, D]` (R = subjects x seeds) against text prototypes.

    `annotations[i]` supplies `concept_id`, `supercategory` (`""` when missing) and binary flags.
    `contrast_text[flag] = (positive prototype, negative prototype)`.
    """
    e = _unit(np.asarray(embeds, dtype=np.float64))
    if e.ndim != 3 or e.shape[1] != len(annotations) or len(concept_text) != len(annotations):
        raise ValueError("embeds must be [R, N, D] aligned with annotations and concept_text")
    rng = np.random.default_rng(seed)
    n = e.shape[1]
    concepts = np.array([a["concept_id"] for a in annotations])
    boot_w = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(n_boot)]).astype(float)

    # Exact concept: true concept text against every other stimulus with a different concept.
    sim = e @ _unit(concept_text).T
    different = concepts[:, None] != concepts[None, :]
    true = np.einsum("rii->ri", sim)[:, :, None]
    win = ((true > sim) + 0.5 * (true == sim)).mean(0)
    exact = np.mean([exact_concept_wins(r, concept_text, concepts) for r in e], axis=0)
    null = []
    for _ in range(min(n_perm, 200)):
        perm = rng.permutation(n)
        t = sim[:, np.arange(n), perm][:, :, None]
        diff = concepts[perm][:, None] != concepts[None, :]
        w = ((t > sim) + 0.5 * (t == sim)).mean(0)
        null.append(((w * diff).sum(1) / diff.sum(1)).mean())
    out: dict[str, Any] = {
        "n_runs": int(e.shape[0]), "n_stimuli": n,
        "exact_concept": {
            "pairwise": float(exact.mean()), "ci95": _ci((boot_w @ exact) / n),
            "shuffled_label_mean": float(np.mean(null)), "shuffled_label_95": _ci(np.array(null)), "chance": 0.5,
        },
    }

    # Supercategory: classes with too few labelled stimuli are reported and excluded.
    counts = Counter(a["supercategory"] for a in annotations if a["supercategory"])
    classes = sorted(c for c, k in counts.items() if k >= MIN_CLASS_SIZE)
    idx = np.flatnonzero([a["supercategory"] in classes for a in annotations])
    out["class_counts"] = dict(sorted(counts.items()))
    out["n_unlabelled_supercategory"] = int(sum(not a["supercategory"] for a in annotations))
    if len(classes) >= 2:
        y = np.array([classes.index(annotations[i]["supercategory"]) for i in idx])
        bw = boot_w[:, idx]
        proto = _unit(np.stack([category_text[c] for c in classes]))
        cat_sim = e[:, idx] @ proto.T
        # Removing each class's cohort-mean similarity takes out label-free prototype bias.
        centred = cat_sim - cat_sim.mean(1, keepdims=True)
        report: dict[str, Any] = {
            "classes": classes, "n_stimuli": len(idx), "excluded_small_classes": sorted(set(counts) - set(classes)),
            "chance_pairwise": 0.5, "chance_top1": 1.0 / len(classes),
            "majority_accuracy": max(counts[c] for c in classes) / len(idx),
            "majority_balanced_top1": 1.0 / len(classes),
        }
        k = len(classes)
        for tag, s in (("raw", cat_sim), ("prototype_centred", centred)):
            pair = np.mean([(_wins(r).sum(2) - 0.5) / (k - 1) for r in s], axis=0)  # [N, K]
            top1 = np.mean([np.eye(k)[r.argmax(1)] for r in s], axis=0)
            for name, table in (("pairwise", pair), ("balanced_top1", top1)):
                ones = np.ones((1, len(idx)))
                obs = float(_balanced(table[np.arange(len(idx)), y], y, ones, k)[0])
                boot = _balanced(table[np.arange(len(idx)), y], y, bw, k)
                nl = np.array([
                    _balanced(table[np.arange(len(idx)), yp], yp, ones, k)[0]
                    for yp in (rng.permutation(y) for _ in range(n_perm))
                ])
                report[f"{name}_{tag}"] = {
                    "value": obs, "ci95": _ci(boot), "shuffled_label_mean": float(nl.mean()),
                    "shuffled_label_95": _ci(nl), "p_shuffle": float((1 + np.sum(nl >= obs)) / (n_perm + 1)),
                }
        out["supercategory"] = report

        # Concept identification restricted to the same annotated supercategory.
        same = (y[:, None] == y[None, :]) & different[np.ix_(idx, idx)]
        ok = same.any(1)
        within = (win[np.ix_(idx, idx)] * same).sum(1)[ok] / same.sum(1)[ok]
        out["within_category_concept"] = {
            "pairwise": float(_balanced(within, y[ok], np.ones((1, ok.sum())), k)[0]),
            "ci95": _ci(_balanced(within, y[ok], bw[:, ok], k)),
            "n_stimuli": int(ok.sum()), "n_pairs": int(same.sum()), "chance": 0.5,
        }

    for flag, (p, q) in contrast_text.items():
        scores = e @ (_unit(p) - _unit(q))
        out[f"{flag}_auc"] = binary_auc(scores, [a[flag] for a in annotations], n_boot=n_boot, n_perm=n_perm, rng=rng)
    return out
