"""Stage 7.11 — global DINO information audit, temporal probes of the original EEG, and blind recognition sheets.

Splits follow Stage 7.10: fit `readout_train`, ridge strength on `alpha_select`, one or a few scalars on
`scale_calib`, score `dev_select`, confirm on `dev_calib`. No neural training and no sealed images.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from mindseye.stage7_10_spatial import (
    RELATIVE_ALPHAS,
    ChunkFn,
    RidgeProbe,
    RidgeSystem,
    _slices,
    solve_ridge,
)
from mindseye.stage7_8_information import NON_DC_MODES_15

SFREQ = 200
WINDOWS_MS: tuple[tuple[int, int], ...] = (
    (0, 100), (100, 200), (200, 300), (300, 400), (400, 500), (0, 200), (100, 400), (0, 500),
)
BINS_MS = WINDOWS_MS[:5]
LAGS: tuple[int, ...] = (-2, -1, 0, 1, 2)
SOA_S = 0.2
FUSION_MEMBERS: tuple[str, ...] = ("G1", "G5", "F5", "G6")
LEARNING_FRACTIONS: tuple[float, ...] = (0.125, 0.25, 0.5, 1.0)
SPATIAL_GROUPS: dict[str, tuple[int, ...]] = {
    "left_right": tuple(i for i, (_, v) in enumerate(NON_DC_MODES_15) if v % 2),
    "up_down": tuple(i for i, (u, v) in enumerate(NON_DC_MODES_15) if u % 2 and not v % 2),
    "symmetric": tuple(i for i, (u, v) in enumerate(NON_DC_MODES_15) if not u % 2 and not v % 2),
}

# Fixed before any Stage 7.11 prediction was scored.
PREREGISTRATION: dict[str, Any] = {
    "A_primary": "dev_select single-trial centered cosine and pairwise ID, macro over subjects",
    "A_reference": "G0c (ridge on the trained head's own output): removes gains that are only recalibration",
    "A_better_requires_all": [
        "paired stimulus-bootstrap CI of the cosine difference against G0c is above 0 after Holm correction",
        "relative cosine gain over G0c >= 10%",
        "pairwise ID not more than 0.5 pp below G0 (the trained head)",
        "both hold on dev_calib",
    ],
    "A_reconstruction_candidate": "highest dev_select single-trial cosine among candidates that do not start from the trained head",
    "A_data_limited_if": "doubling trials from 50% to 100% raises cosine by >= 5% relative with a CI above 0",
    "A_fusion": {"members": list(FUSION_MEMBERS), "weights": "least squares on scale_calib"},
    "B_primary": "pairwise ID above 50% per window; latency centroid over the five 100 ms bins",
    "B_latency_hypothesis": "CLIP centroid later than the left-right spatial centroid (paired bootstrap CI above 0)",
    "B_overlap": "lag -1 decodable at 0-100 ms and lag +1 decodable only from 200 ms quantify response overlap",
    "identity_hypothesis": (
        "left-right modes unpredictable from ground-truth global as well, and EEG spatial predictions uncorrelated "
        "with the part of ground-truth spatial that ground-truth global does not explain"
    ),
    "C_primary": "paired DINO and ConvNeXt reconstruction ID and open-set concept Top-5 against the single-trial head",
    "C_diagnostic_only": ["repetition-averaged global", "ground-truth global"],
    "relative_alphas": list(RELATIVE_ALPHAS),
}


# ---------------------------------------------------------------------------
# Ridge with one factorization per strength and an independent strength per target group
# ---------------------------------------------------------------------------


@torch.no_grad()
def select_ridge_groups(
    system: RidgeSystem,
    x_val_fn: ChunkFn,
    y_val_fn: ChunkFn,
    val_weights: np.ndarray,
    groups: Mapping[str, Sequence[int]],
    *,
    relative_alphas: Sequence[float] = RELATIVE_ALPHAS,
    chunk: int = 4096,
) -> tuple[dict[str, RidgeProbe], dict[str, Any]]:
    """Like `select_ridge` on target `"y"`, but each column group of Y picks its own ridge strength."""
    dev = system.mu_x.device
    w = torch.as_tensor(val_weights / val_weights.sum(), device=dev, dtype=torch.float32)
    cols = {k: torch.as_tensor(list(c), device=dev) for k, c in groups.items()}
    best: dict[str, RidgeProbe] = {}
    curve: dict[str, dict[float, float]] = {k: {} for k in groups}
    for a in relative_alphas:
        try:
            probe = solve_ridge(system, "y", a)
        except FloatingPointError:
            continue
        sse = torch.zeros(probe.weight.shape[1], device=dev, dtype=torch.float64)
        for sl in _slices(len(val_weights), chunk):
            sse += ((probe(x_val_fn(sl)) - y_val_fn(sl).to(dev, torch.float32)).pow(2) * w[sl, None]).sum(0).double()
        for k, c in cols.items():
            curve[k][float(a)] = float(sse[c].sum())
            if k not in best or curve[k][float(a)] < curve[k][best[k].relative_alpha]:
                best[k] = RidgeProbe(probe.mu_x, probe.sd_x, probe.weight[:, c].clone(), probe.mu_y[c], float(a))
        del probe
    if len(best) != len(groups):
        raise FloatingPointError("Every ridge strength failed")
    return best, {
        k: {"relative_alpha": p.relative_alpha, "at_grid_edge": p.relative_alpha in (min(curve[k]), max(curve[k]))}
        for k, p in best.items()
    }


def fuse_least_squares(preds: Sequence[torch.Tensor], y: torch.Tensor, mu: torch.Tensor, weights: np.ndarray) -> np.ndarray:
    """Weights `b` that minimize the weighted `|y - mu - sum_i b_i (p_i - mu)|^2`: one scalar per member."""
    w = torch.as_tensor(weights, dtype=torch.float64)[:, None]
    c = [(p.double() - mu.double()) for p in preds]
    t = y.double() - mu.double()
    a = np.array([[float((w * p * q).sum()) for q in c] for p in c])
    return np.linalg.solve(a + 1e-6 * np.trace(a) / len(a) * np.eye(len(a)), [float((w * p * t).sum()) for p in c])


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


@torch.no_grad()
def check_retrieval(pred: torch.Tensor, gallery: torch.Tensor, true: torch.Tensor | None = None) -> None:
    """Comparisons with NaN are false, so an invalid prediction would score as a perfect one. Refuse it instead.

    A prediction of length zero is allowed: it ties with every image and scores exactly at chance.
    """
    if len(gallery) < 2 or pred.shape[1:] != gallery.shape[1:]:
        raise ValueError(f"cannot rank {tuple(pred.shape)} against {tuple(gallery.shape)}")
    for name, v in (("predictions", pred), ("gallery", gallery)):
        if not torch.isfinite(v).all():
            raise ValueError(f"{name} contain non-finite values")
    if not gallery.flatten(1).any(1).all():
        raise ValueError("a gallery entry has length zero")
    if true is not None and (len(true) != len(pred) or (true < 0).any() or (true >= len(gallery)).any()):
        raise ValueError("target rows do not match the predictions and the gallery")


def vector_metrics(
    pred: torch.Tensor, gt: torch.Tensor, train_mean: torch.Tensor, *, device: torch.device | str = "cpu"
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """`[N, D]` predictions of one subject, one row per stimulus.

    Same definitions as `stage7_10_spatial.spatial_metrics`: cohort-centered cosine, R2 against the training mean,
    identification after subtracting the training mean. Ties never count as a hit.
    """
    p, g = pred.to(device, torch.float32), gt.to(device, torch.float32)
    mu = train_mean.to(device, torch.float32)
    check_retrieval(p - mu, g - mu, torch.arange(len(p), device=p.device))
    n = len(p)
    cos = F.cosine_similarity(p - p.mean(0), g - g.mean(0), dim=1)
    r2 = 1.0 - (p - g).pow(2).sum(1) / (g - mu).pow(2).sum(1).mean()
    sim = F.normalize(p - mu, dim=1) @ F.normalize(g - mu, dim=1).T
    true = sim.diagonal()[:, None]
    equal = (true == sim).sum(1) - 1
    better = (sim > true).sum(1)
    two_way = 1.0 - (better + 0.5 * equal) / max(n - 1, 1)
    rank = 1 + better + equal
    per_stim = {
        "cosine": cos, "r2": r2, "two_way": two_way, "top1": (rank <= 1).float(), "top10": (rank <= 10).float(),
    }
    per_stim = {k: v.double().cpu().numpy() for k, v in per_stim.items()}
    summary = {k: float(v.mean()) for k, v in per_stim.items()} | {
        "median_rank": float(rank.float().median()),
        "rms_ratio": float((p - mu).pow(2).mean().sqrt() / (g - mu).pow(2).mean().sqrt()),
    }
    return summary, per_stim


def column_pearson(pred: torch.Tensor, gt: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Pearson r per column `[D]` and its per-stimulus z-products `[N, D]`, whose mean is r."""
    z = [(v.double() - v.double().mean(0)) / v.double().std(0, correction=0).clamp_min(1e-12) for v in (pred, gt)]
    prod = (z[0] * z[1]).numpy()
    return prod.mean(0), prod


def component_predictability(
    preds: Mapping[str, torch.Tensor], gt: torch.Tensor, train_mean: torch.Tensor, basis: torch.Tensor,
    *, n_perm: int = 500, seed: int = 20260811,
) -> dict[str, Any]:
    """Correlation of every ground-truth PCA component with its prediction, averaged over subjects.

    The null permutes stimuli jointly for all subjects. `n_significant` uses Benjamini-Hochberg at 5%.
    """
    g = (gt.double() - train_mean.double()) @ basis.double()
    gz = ((g - g.mean(0)) / g.std(0, correction=0)).numpy()
    n = len(gz)
    pz = np.zeros_like(gz)
    for v in preds.values():
        c = (v.double() - train_mean.double()) @ basis.double()
        pz += ((c - c.mean(0)) / c.std(0, correction=0).clamp_min(1e-12)).numpy() / len(preds)
    r = (pz * gz).mean(0)
    rng = np.random.default_rng(seed)
    null = np.stack([(pz[rng.permutation(n)] * gz).mean(0) for _ in range(n_perm)])
    z = r / null.std(0)
    p = (1 + (null >= r).sum(0)) / (n_perm + 1)
    order = np.argsort(p)
    ok = np.flatnonzero(p[order] <= 0.05 * np.arange(1, len(p) + 1) / len(p))
    pos = np.clip(r, 0, None) ** 2
    q = pos / max(pos.sum(), 1e-30)
    return {
        "pearson": r.tolist(), "z_vs_permutation": z.tolist(), "n_components": int(len(r)),
        "n_significant_bh05": int(ok[-1] + 1) if len(ok) else 0,
        "effective_n_predictable": float(np.exp(-(q * np.log(np.maximum(q, 1e-30))).sum())),
    }


@torch.no_grad()
def mode_pearson_with_null(
    preds: Mapping[str, torch.Tensor], target: torch.Tensor, *, device: torch.device | str = "cpu", n_perm: int = 200,
    seed: int = 20260814,
) -> dict[str, list[float]]:
    """Per-mode Pearson r of `[N, 15, D]` predictions with `target`, averaged over channels and subjects."""
    def z(v: torch.Tensor) -> torch.Tensor:
        v = v.to(device, torch.float32)
        return (v - v.mean(0)) / v.std(0, correction=0).clamp_min(1e-12)

    t = z(target)
    p = torch.stack([z(v) for v in preds.values()]).mean(0)
    r = (p * t).mean((0, 2)).cpu().numpy()
    rng = np.random.default_rng(seed)
    null = np.stack([(p[torch.as_tensor(rng.permutation(len(t)), device=p.device)] * t).mean((0, 2)).cpu().numpy() for _ in range(n_perm)])
    return {"pearson": r.tolist(), "null_sd": null.std(0).tolist(), "z": (r / null.std(0)).tolist()}


def open_set_ranks(
    embeds: np.ndarray, concept_text: np.ndarray, true_index: Sequence[int],
    *, image_center: np.ndarray, text_center: np.ndarray,
) -> np.ndarray:
    """Rank of the true concept among all concepts for `embeds [..., N, D]`, with fixed centering."""
    e = np.asarray(embeds, dtype=np.float64) - image_center
    t = np.asarray(concept_text, dtype=np.float64) - text_center
    e /= np.maximum(np.linalg.norm(e, axis=-1, keepdims=True), 1e-12)
    t /= np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-12)
    sim = e @ t.T
    idx = np.broadcast_to(np.asarray(true_index), sim.shape[:-1])[..., None]
    true = np.take_along_axis(sim, idx, axis=-1)
    return (sim >= true).sum(-1)


def latency_centroids(
    curves: Mapping[str, np.ndarray], centers_ms: Sequence[float], *, reference: str, n_boot: int = 4096, seed: int = 20260812
) -> dict[str, Any]:
    """Information-weighted mean latency per target, with stimulus-bootstrap CIs and differences to `reference`.

    `curves[target]` is `[windows, N]`: per-stimulus score above chance, already averaged over subjects.
    Negative bin means count as zero information.
    """
    n = next(iter(curves.values())).shape[1]
    t = np.asarray(centers_ms, dtype=float)
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))

    def centroid(m: np.ndarray) -> np.ndarray:
        m = np.clip(m, 0, None)
        return (t @ m) / np.maximum(m.sum(0), 1e-12)

    point = {k: float(centroid(c.mean(1))) for k, c in curves.items()}
    boot = {k: centroid(np.stack([row[idx].mean(1) for row in c])) for k, c in curves.items()}
    ci = lambda v: [float(q) for q in np.percentile(v, [2.5, 97.5])]  # noqa: E731
    return {
        k: {"centroid_ms": point[k], "ci95": ci(boot[k]), "minus_reference_ms": point[k] - point[reference],
            "minus_reference_ci95": ci(boot[k] - boot[reference])}
        for k in curves
    } | {"reference": reference}


# ---------------------------------------------------------------------------
# Image attributes
# ---------------------------------------------------------------------------

ATTRIBUTES = (
    "luminance", "contrast", "saturation", "red_green", "blue_yellow", "edge_energy",
    "luminance_left_right", "luminance_up_down", "luminance_center_surround", "edges_left_right",
)


@torch.no_grad()
def image_attributes(rgb: torch.Tensor) -> torch.Tensor:
    """`[N, 3, H, W]` in [0, 1] -> `[N, 10]` in the order of `ATTRIBUTES`. Left/right are image coordinates."""
    r, g, b = rgb.float().unbind(1)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    grad = (lum[:, :-1, 1:] - lum[:, :-1, :-1]).abs() + (lum[:, 1:, :-1] - lum[:, :-1, :-1]).abs()
    h, w = lum.shape[1:]
    center = lum[:, h // 4 : h - h // 4, w // 4 : w - w // 4].mean((1, 2))
    mean = lum.mean((1, 2))
    gw = grad.shape[2] // 2
    return torch.stack([
        mean, lum.flatten(1).std(1), (rgb.amax(1) - rgb.amin(1)).mean((1, 2)), (r - g).mean((1, 2)),
        (b - (r + g) / 2).mean((1, 2)), grad.mean((1, 2)),
        lum[:, :, w // 2 :].mean((1, 2)) - lum[:, :, : w // 2].mean((1, 2)),
        lum[:, h // 2 :].mean((1, 2)) - lum[:, : h // 2].mean((1, 2)),
        center - (4 * mean - center) / 3,
        grad[:, :, -gw:].mean((1, 2)) - grad[:, :, :gw].mean((1, 2)),
    ], 1)


# ---------------------------------------------------------------------------
# Presentation sequence: neighbouring images and trial loss
# ---------------------------------------------------------------------------


def lagged_images(
    events: Sequence[tuple[Any, float, str | None]], queries: Sequence[tuple[Any, float]],
    lags: Sequence[int] = LAGS, *, soa_s: float = SOA_S, tolerance_s: float = 0.05,
) -> dict[int, list[str | None]]:
    """Image shown `lag` presentations from each query `(recording, onset_s)`; `None` unless exactly on schedule.

    `events` must hold every presentation, including excluded ones and targets.
    """
    by_rec: dict[Any, list[tuple[float, str | None]]] = {}
    for rec, onset, image in events:
        by_rec.setdefault(rec, []).append((onset, image))
    onsets, images = {}, {}
    for rec, rows in by_rec.items():
        rows.sort(key=lambda r: r[0])
        onsets[rec], images[rec] = np.array([r[0] for r in rows]), [r[1] for r in rows]
    out: dict[int, list[str | None]] = {int(k): [] for k in lags}
    for rec, onset in queries:
        t = onsets[rec]
        i = int(np.argmin(np.abs(t - onset)))
        if abs(t[i] - onset) > 1e-3:
            raise ValueError(f"Query onset {onset} is missing from recording {rec}")
        for k in lags:
            j = i + k
            ok = 0 <= j < len(t) and abs(t[j] - t[i] - k * soa_s) <= tolerance_s
            out[k].append(images[rec][j] if ok else None)
    return out


def trial_loss_reasons(
    events: Sequence[tuple[Any, float, str | None]], train_ids: set[str], reserved_ids: set[str], used: set[tuple[Any, float]],
    *, window_s: float = 0.5, digits: int = 3,
) -> dict[str, int]:
    """Why presentations of training images are missing from the cache, by position of the nearest reserved image."""
    by_rec: dict[Any, list[tuple[float, str | None]]] = {}
    for rec, onset, image in events:
        by_rec.setdefault(rec, []).append((onset, image))
    count: Counter[str] = Counter()
    for rec, rows in by_rec.items():
        res = np.sort([t for t, i in rows if i in reserved_ids])
        for t, i in rows:
            if i not in train_ids:
                continue
            count["scheduled"] += 1
            inside = np.searchsorted(res, t + window_s - 1e-6) > np.searchsorted(res, t)
            before = np.searchsorted(res, t) > np.searchsorted(res, t - window_s + 1e-6)
            reason = (
                "reserved_image_inside_window" if inside else "inside_reserved_image_window_only" if before else "no_reserved_image_nearby"
            )
            count[("used_" if (rec, round(t, digits)) in used else "lost_") + reason] += 1
    return dict(count)


# ---------------------------------------------------------------------------
# Blind recognition sheet
# ---------------------------------------------------------------------------


def design_recognition_sheet(
    concepts: Sequence[str], conditions: Sequence[str], *, per_condition: int, n_options: int = 5, seed: int = 20260813
) -> list[dict[str, Any]]:
    """Every stimulus appears once, under one condition, in random order, with the true name among `n_options`."""
    rng = np.random.default_rng(seed)
    n_items = per_condition * len(conditions)
    uniq = sorted(set(concepts))
    first = [list(concepts).index(c) for c in uniq]
    if len(uniq) < max(n_items, n_options):
        raise ValueError(f"Need {n_items} distinct concepts, got {len(uniq)}")
    stim = rng.permutation(first)[:n_items]
    cond = rng.permutation(np.repeat(list(conditions), per_condition))
    items = []
    for k, (s, c) in enumerate(zip(stim, cond), 1):
        wrong = rng.choice([u for u in uniq if u != concepts[s]], n_options - 1, replace=False).tolist()
        options = rng.permutation([concepts[s], *wrong]).tolist()
        items.append({"item": k, "stimulus": int(s), "condition": str(c), "options": options,
                      "answer": "ABCDEFGH"[options.index(concepts[s])]})
    return items


def score_recognition_sheet(answers: Mapping[int, str], key: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Accuracy per condition with a Wilson 95% interval; unanswered items count as wrong."""
    out: dict[str, Any] = {}
    for c in sorted({k["condition"] for k in key}):
        hits = [str(answers.get(k["item"], "")).strip().upper() == k["answer"] for k in key if k["condition"] == c]
        n, p, z = len(hits), float(np.mean(hits)), 1.96
        mid = (p + z * z / (2 * n)) / (1 + z * z / n)
        half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        out[c] = {"n": n, "accuracy": p, "ci95": [float(mid - half), float(mid + half)],
                  "chance": 1.0 / len(key[0]["options"])}
    return out
