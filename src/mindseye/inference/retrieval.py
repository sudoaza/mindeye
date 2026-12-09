"""Deterministic pooled ridge and full-bank retrieval statistics (CPU NumPy)."""
import numpy as np


ALPHA = 1.0
UNIT_VARIANCE_FLOOR = 1e-12
MODES = ("real", "shuffled", "random")


def fit_ridge(x, y):
    x, y = (np.asarray(a, dtype=np.float64) for a in (x, y))
    if (x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or len(x) < 2
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("expected aligned finite training matrices")
    mean, scale, intercept = x.mean(0), x.std(0), y.mean(0)
    scale[scale == 0] = 1.
    z = (x - mean) / scale
    gram = z.T @ z
    gram.flat[::len(gram) + 1] += ALPHA
    return dict(mean=mean, scale=scale, intercept=intercept,
                weights=np.linalg.solve(gram, z.T @ (y - intercept)))


def predict(model, x):
    return ((x - model["mean"]) / model["scale"]) @ model["weights"] + model["intercept"]


def shuffled_targets(target_index, blocks, seed):
    """Minimum possible unchanged labels per run, with random identity/row order."""
    rng = np.random.default_rng(seed)
    result = target_index.copy()
    for block in np.unique(blocks):
        rows = np.flatnonzero(blocks == block)
        labels, counts = np.unique(target_index[rows], return_counts=True)
        order = np.concatenate([rng.permutation(rows[target_index[rows] == label])
                                for label in rng.permutation(labels)])
        result[order] = target_index[np.roll(order, counts.max())]
    return result


def random_features(shape, mean, std, seed, split):
    # Split-specific streams make the result independent of the split evaluation order.
    rng = np.random.default_rng(np.random.SeedSequence([seed, {"train": 0, "val": 1, "test": 2}[split]]))
    return rng.standard_normal(shape) * std + mean


def unit_rows(a):
    a = np.asarray(a, dtype=np.float64)
    norm = np.linalg.norm(a, axis=1, keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm == 0):
        raise ValueError("cannot cosine-score a zero or nonfinite vector")
    return a / norm


def ranks(pred, bank_unit, positives, chunk=64):
    """Average ranks for exact cosine ties; never remove distractors or repeated queries."""
    pred = prediction_directions(pred)
    bank = np.asarray(bank_unit, dtype=np.float64)
    positives = np.asarray(positives)
    if (positives.shape != (len(pred),) or positives.dtype.kind not in "iu" or
            np.any((positives < 0) | (positives >= len(bank))) or chunk < 1):
        raise ValueError("invalid positive indices or chunk size")
    rank, top = np.empty(len(pred)), np.empty(len(pred), dtype=int)
    for i in range(0, len(pred), chunk):
        sl = slice(i, i + chunk)
        sim = pred[sl] @ bank.T
        # Gather from the same matrix to avoid round-off differences on self ties.
        target = sim[np.arange(len(sim)), positives[sl], None]
        rank[sl] = .5 + (sim > target).sum(1) + .5 * (sim == target).sum(1)
        top[sl] = sim.argmax(1)
    return rank, top


def metrics(rank):
    return {"queries": len(rank), "mrr": float(np.mean(1. / rank)),
            **{f"top{k}": float(np.mean(rank <= k)) for k in (1, 5, 10)}}


def chance(n):
    return {"mrr": float(np.sum(1 / np.arange(1, n + 1)) / n),
            **{f"top{k}": min(k, n) / n for k in (1, 5, 10)}}


def prediction_directions(pred):
    """An undefined (zero) prediction supplies no direction: tie the full pool."""
    pred = np.asarray(pred, dtype=np.float64)
    if not np.isfinite(pred).all():
        raise ValueError("nonfinite predictions")
    norms = np.linalg.norm(pred, axis=1, keepdims=True)
    return pred / np.where(norms == 0, 1., norms)


def collapse(pred, top):
    p = prediction_directions(pred)
    zero = int(np.all(p == 0, axis=1).sum())
    centered = p - p.mean(0)
    var = centered.var(0)
    eigen = np.linalg.svd(centered, compute_uv=False) ** 2
    mass = eigen[eigen > 0]
    if mass.size:
        mass /= mass.sum()
    return {"mean_unit_variance": float(var.mean()), "variance_floor": UNIT_VARIANCE_FLOOR,
            "features_at_floor": int((var <= UNIT_VARIANCE_FLOOR).sum()),
            "effective_rank": float(np.exp(-np.sum(mass * np.log(mass)))) if mass.size else 0.,
            "mean_pair_cosine": (None if zero else float((p.sum(0) @ p.sum(0) - len(p))
                                                         / (len(p) * (len(p) - 1)))),
            "distinct_top1": len(np.unique(top)),
            "zero_predictions": zero,
            "collapsed": bool(zero or var.mean() <= UNIT_VARIANCE_FLOOR or len(np.unique(top)) < 2)}


def paired_interval(real, control, blocks, iterations, confidence, seed):
    """Trial-weighted paired MRR difference, percentile bootstrap over whole runs."""
    delta = 1. / real - 1. / control
    names, group = np.unique(blocks, return_inverse=True)
    if len(names) < 2:
        raise ValueError("need two or more independent run blocks")
    counts, totals = np.bincount(group), np.bincount(group, weights=delta)
    draws = np.random.default_rng(seed).integers(len(names), size=(iterations, len(names)))
    boot = totals[draws].sum(1) / counts[draws].sum(1)
    lo, hi = np.quantile(boot, [(1-confidence)/2, (1+confidence)/2])
    return {"delta_mrr": float(delta.mean()), "lower": float(lo), "upper": float(hi),
            "blocks": names.tolist(), "iterations": iterations, "confidence_level": confidence,
            "seed": seed, "method": "paired subject/run percentile bootstrap, trial-weighted MRR"}


def gate(split, scores, intervals, theoretical, diagnostic, threshold):
    vs_shuffle = intervals["real_minus_shuffled"]
    checks = {"delta_above_minimum": vs_shuffle["delta_mrr"] > threshold,
              "paired_lower_above_zero": vs_shuffle["lower"] > 0,
              "above_random": scores["real"]["mrr"] > scores["random"]["mrr"],
              "above_chance": scores["real"]["mrr"] > theoretical["mrr"],
              "noncollapsed": not diagnostic["collapsed"]}
    passed = all(checks.values())
    return {"split": split, "checks": checks, "min_absolute_delta_mrr": threshold,
            "stage2_passed": passed if split == "test" else None,
            "reason": "all checks passed" if passed else ", ".join(k for k, v in checks.items() if not v),
            "next_action": ("locked test only; validation is not Stage 2 evidence" if split == "val"
                            else "spatial controls required; no reconstruction claim" if passed
                            else "diagnose or replicate the same recipe before changing architecture"),
            "limitation": "Single subject, four held-out runs; clustered interval is coarse, "
                          "does not capture between-subject uncertainty."}
