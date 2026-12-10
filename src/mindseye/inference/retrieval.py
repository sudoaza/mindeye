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


# --- Stage 2 v2: centered-target dual ridge, train-CV alpha, full-bank 2-way gate ---

ALPHAS_V2 = (1e1, 3e1, 1e2, 3e2, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6, 3e6, 1e7, 3e7, 1e8)
PARIETO_OCCIPITAL_19 = (
    "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
    "PO7", "PO5", "PO3", "POz", "PO4", "PO6", "PO8", "O1", "Oz", "O2",
)
MIN_DELTA_TWO_WAY = 0.05


def fit_dual_ridge(x, y, alpha):
    """Exact ridge regression via primal (D<=N) or dual (D>N) solve in FP64."""
    x, y = (np.asarray(a, dtype=np.float64) for a in (x, y))
    alpha = float(alpha)
    if (x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or len(x) < 2
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or not np.isfinite(alpha) or alpha <= 0):
        raise ValueError("expected aligned finite training matrices and positive alpha")
    mean, scale, intercept = x.mean(0), x.std(0), y.mean(0)
    scale[scale == 0] = 1.0
    z = (x - mean) / scale
    yc = y - intercept
    n, d = z.shape
    if d <= n:
        gram = z.T @ z
        gram.flat[::d + 1] += alpha
        weights = np.linalg.solve(gram, z.T @ yc)
    else:
        kern = z @ z.T
        kern.flat[::n + 1] += alpha
        weights = z.T @ np.linalg.solve(kern, yc)
    return dict(mean=mean, scale=scale, intercept=intercept, weights=weights,
                alpha=np.asarray([alpha], dtype=np.float64))


def predict_centered(model, x):
    """Predict centered target deviations (without adding training intercept)."""
    x = np.asarray(x, dtype=np.float64)
    return ((x - model["mean"]) / model["scale"]) @ model["weights"]


def pairwise_two_way(pred, target):
    """Exact all-pairs 2-way cosine accuracy over a query pool (chance = 0.5)."""
    p = prediction_directions(pred)
    t = unit_rows(target)
    if p.shape != t.shape or len(p) < 2:
        raise ValueError("expected aligned prediction and target matrices with >=2 rows")
    sim = p @ t.T
    diag = np.diag(sim)[:, None]
    n = len(p)
    return float(((sim < diag).sum() + 0.5 * ((sim == diag).sum() - n)) / (n * (n - 1)))


def select_alpha_cv(x, y, blocks, alphas=ALPHAS_V2, n_folds=6):
    """Select ridge alpha strictly inside train via contiguous run-grouped CV."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    blocks = np.asarray(blocks)
    unique_runs = np.sort(np.unique(blocks))
    if len(unique_runs) < 2:
        raise ValueError("need >=2 run blocks for grouped CV")
    n_folds = min(int(n_folds), len(unique_runs))
    folds = np.array_split(unique_runs, n_folds)

    mean, scale = x.mean(0), x.std(0)
    scale[scale == 0] = 1.0
    z = (x - mean) / scale
    # Precompute full train kernel [N, N] once for fast exact dual solves across folds/alphas
    kern_full = z @ z.T
    scores = {float(a): [] for a in alphas}
    for val_runs in folds:
        m_val = np.isin(blocks, val_runs)
        m_in = ~m_val
        idx_in = np.flatnonzero(m_in)
        idx_out = np.flatnonzero(m_val)
        y_in = y[idx_in]
        mu_y = y_in.mean(0, keepdims=True)
        y_in_c = y_in - mu_y
        y_out_c = y[idx_out] - mu_y

        k_in = kern_full[np.ix_(idx_in, idx_in)]
        k_out = kern_full[np.ix_(idx_out, idx_in)]
        eigvals, q = np.linalg.eigh(k_in)
        eigvals = np.maximum(eigvals, 0.0)
        qty = q.T @ y_in_c
        kout_q = k_out @ q
        for a in alphas:
            pred = (kout_q / (eigvals + float(a))) @ qty
            scores[float(a)].append(pairwise_two_way(pred, y_out_c))

    mean_scores = {a: float(np.mean(v)) for a, v in scores.items()}
    best_alpha = max(mean_scores, key=lambda a: mean_scores[a])
    return float(best_alpha), mean_scores


def bank_two_way(rank, n_candidates):
    """Exact full-bank 2-way accuracy per query: P(true beats random bank distractor)."""
    rank = np.asarray(rank, dtype=np.float64)
    if n_candidates < 2:
        raise ValueError("need at least two candidates")
    return (n_candidates - rank) / (n_candidates - 1.0)


def metrics_v2(rank, n_candidates):
    """Full-bank centered retrieval summary including exact bank 2-way accuracy."""
    b2w = bank_two_way(rank, n_candidates)
    return {
        "queries": len(rank),
        "bank_two_way": float(np.mean(b2w)),
        "mrr": float(np.mean(1.0 / rank)),
        **{f"top{k}": float(np.mean(rank <= k)) for k in (1, 5, 10)},
    }


def paired_interval_values(real_vals, control_vals, blocks, iterations, confidence, seed):
    """Trial-weighted paired difference over whole runs via percentile bootstrap."""
    delta = np.asarray(real_vals, dtype=np.float64) - np.asarray(control_vals, dtype=np.float64)
    names, group = np.unique(blocks, return_inverse=True)
    if len(names) < 2:
        raise ValueError("need two or more independent run blocks")
    counts, totals = np.bincount(group), np.bincount(group, weights=delta)
    draws = np.random.default_rng(seed).integers(len(names), size=(iterations, len(names)))
    boot = totals[draws].sum(1) / counts[draws].sum(1)
    lo, hi = np.quantile(boot, [(1.0 - confidence) / 2.0, (1.0 + confidence) / 2.0])
    return {
        "delta": float(delta.mean()),
        "lower": float(lo),
        "upper": float(hi),
        "blocks": names.tolist(),
        "iterations": int(iterations),
        "confidence_level": float(confidence),
        "seed": int(seed),
        "method": "paired subject/run percentile bootstrap, trial-weighted",
    }


def gate_v2(split, scores, intervals, diagnostic, min_delta_two_way=MIN_DELTA_TWO_WAY):
    """Stage 2 v2 gate on centered full-bank 2-way accuracy with paired run CIs."""
    vs_shuf = intervals["real_minus_shuffled_two_way"]
    vs_rand = intervals["real_minus_random_two_way"]
    checks = {
        "delta_above_minimum": vs_shuf["delta"] > min_delta_two_way,
        "paired_lower_above_zero": vs_shuf["lower"] > 0.0,
        "above_random": (
            scores["real"]["bank_two_way"] > scores["random"]["bank_two_way"]
            and vs_rand["lower"] > 0.0
        ),
        "above_chance": scores["real"]["bank_two_way"] > 0.5,
        "noncollapsed": not diagnostic["collapsed"],
    }
    passed = all(checks.values())
    return {
        "split": split,
        "checks": checks,
        "min_delta_two_way": float(min_delta_two_way),
        "stage2_passed": passed if split == "test" else None,
        "reason": "all checks passed" if passed else ", ".join(k for k, v in checks.items() if not v),
        "next_action": (
            "locked test only; validation is not Stage 2 evidence"
            if split == "val"
            else "proceed to Stage 3 spatial [768,16,16] RAE reconstruction"
            if passed
            else "diagnose or scale cohort before Stage 3"
        ),
        "limitation": "Single subject, four held-out runs; clustered interval is coarse, "
                      "does not capture between-subject uncertainty.",
    }
