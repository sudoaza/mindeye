"""Stage 8.8, phase C: ridge readouts of one EEG representation for many targets, with the images as folds. Built on the ridge of Stage 7.10."""

from __future__ import annotations

import hashlib
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from mindseye.stage7_10_spatial import RidgeProbe, build_ridge_system, dct15_to_spatial, solve_ridge, spatial_to_dct15, stimulus_weights
from mindseye.stage8_8_targets import halved

ALPHAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5)  # times the mean of the diagonal; the first run ended at 100, where all of NOD stopped

Features = Callable[[slice], torch.Tensor]


def folds(image: np.ndarray, count: int, salt: str = "88/") -> np.ndarray:
    """A fold per row; all rows of an image are in the same one, and it does not depend on which other images there are."""
    ids, at = np.unique(image, return_inverse=True)
    own = np.array([int(hashlib.sha256(f"{salt}{i}".encode()).hexdigest()[:8], 16) % count for i in ids])
    return own[at]


def disjoint(start: np.ndarray, place: np.ndarray, length: int) -> None:
    """Stops if two windows of one recording share samples."""
    order = np.lexsort((start, place))
    gap = np.diff(start[order])[np.diff(place[order]) == 0]
    if len(gap) and gap.min() < length:
        raise ValueError(f"windows of one recording begin {gap.min()} samples apart and are {length} long")


def coded(kind: str, field: torch.Tensor) -> torch.Tensor:
    """Independent numbers of a target: a zero-mean 4x4 field has 15 modes; the 2x2 field is a part of them."""
    return field if kind == "global" else spatial_to_dct15(field).flatten(1)


def decoded(kind: str, y: torch.Tensor) -> torch.Tensor:
    if kind == "global":
        return y
    grid = dct15_to_spatial(y.unflatten(1, (15, -1)))
    return grid if kind == "4x4" else halved(grid)


@torch.no_grad()
def ridge(x: torch.Tensor, targets: Mapping[str, torch.Tensor], image: np.ndarray, *, keep: Sequence[str] = (), count: int = 5, alphas: Sequence[float] = ALPHAS,
          chunk: int = 4096) -> tuple[dict[str, RidgeProbe], dict[str, torch.Tensor], dict[str, Any]]:
    """One probe per target, the predictions of the left-out folds for the targets in `keep`, and the curves.

    `targets[name] [different images of `image` in sorted order, K]`. The strength is chosen by the squared error of the left-out folds, one per target.
    Every image has the same weight, however often it was shown. `x` are principal components: one common scale keeps their profile.
    """
    ids, at = np.unique(image, return_inverse=True)
    if any(len(t) != len(ids) for t in targets.values()):
        raise ValueError("one target row per different image, in sorted order")
    fold, row, dev = folds(image, count), torch.as_tensor(at, device=x.device), x.device
    if len(np.unique(fold)) != count:
        raise ValueError("a fold is empty")

    def system(rows: np.ndarray) -> Any:
        pick = torch.as_tensor(rows, device=dev)
        reads: dict[str, Features] = {n: (lambda s, t=t: t[row[pick[s]]]) for n, t in targets.items()}
        return build_ridge_system(lambda s: x[pick[s]], reads, stimulus_weights(image[rows]), device=dev, chunk=chunk, per_feature_scale=False)

    weight = torch.as_tensor(stimulus_weights(image), device=dev, dtype=torch.float64)
    sums = {n: torch.zeros(len(alphas), 2, dtype=torch.float64, device=dev) for n in targets}  # error and size of the prediction
    size = {n: 0.0 for n in targets}
    held = {n: torch.zeros(len(alphas), len(x), targets[n].shape[1]) for n in keep}
    for f in range(count):
        out, fitted = torch.as_tensor(np.flatnonzero(fold == f), device=dev), system(np.flatnonzero(fold != f))
        for n, t in targets.items():
            size[n] += float(sum((t[row[k]].square().sum(1).double() * weight[k]).sum() for k in out.split(chunk)))
            for j, a in enumerate(alphas):
                probe = solve_ridge(fitted, n, a)
                for k in out.split(chunk):
                    got = probe(x[k])
                    sums[n][j] += torch.stack([(got - t[row[k]]).square().sum(1), got.square().sum(1)]).double() @ weight[k]
                    if n in held:
                        held[n][j, k.cpu()] = got.cpu()
    whole, probes, info = system(np.arange(len(x))), {}, {}
    for n, v in sums.items():
        k = int(v[:, 0].argmin())
        probes[n] = solve_ridge(whole, n, alphas[k])
        info[n] = {"relative alpha": alphas[k], "at the edge": k in (0, len(alphas) - 1), "error of left-out folds, share of the target": dict(zip(map(str, alphas), (v[:, 0] / size[n]).tolist())),
                   "gain to the size of the target": float((size[n] / v[k, 1]).sqrt())}
        if n in held:
            held[n] = held[n][k].clone()
    return probes, held, info


# ---------------------------------------------------------------------------
# What else a target tells about its image
# ---------------------------------------------------------------------------


def appearance(rgb: torch.Tensor) -> dict[str, torch.Tensor]:
    """Simple properties of `[B, 3, H, W]` in 0..1. Object size and position need masks, which these data do not have; the position is that of the edges."""
    y = (rgb * rgb.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]).sum(1)
    n = y.shape[-1]
    edge = torch.zeros_like(y)
    edge[:, 1:-1, 1:-1] = ((y[:, 1:-1, 2:] - y[:, 1:-1, :-2]).square() + (y[:, 2:, 1:-1] - y[:, :-2, 1:-1]).square()).sqrt()
    total, line = edge.sum((1, 2)).clamp(min=1e-6), torch.linspace(-1, 1, n, device=y.device)
    flat = y - y.mean((1, 2), keepdim=True)
    power = torch.fft.rfft2(flat).abs().square()
    fy, fx = torch.fft.fftfreq(n, device=y.device)[:, None], torch.fft.rfftfreq(n, device=y.device)[None]
    middle = slice(n // 4, n - n // 4)
    return {"brightness": y.mean((1, 2)), "contrast": y.std((1, 2)), "red against green": (rgb[:, 0] - rgb[:, 1]).mean((1, 2)), "blue against yellow": (rgb[:, 2] - (rgb[:, 0] + rgb[:, 1]) / 2).mean((1, 2)),
            "edge density": (edge > 0.1).float().mean((1, 2)), "share of high frequencies": (power * ((fy.square() + fx.square()).sqrt() > 1 / 16)).sum((1, 2)) / power.sum((1, 2)).clamp(min=1e-6),
            "edges, horizontal position": (edge.sum(1) * line).sum(1) / total, "edges, vertical position": (edge.sum(2) * line).sum(1) / total,
            "left-right symmetry": (flat * flat.flip(2)).sum((1, 2)) / flat.square().sum((1, 2)).clamp(min=1e-6), "edges in the center": edge[:, middle, middle].sum((1, 2)) / total}


def ranks(v: torch.Tensor) -> torch.Tensor:
    """Ranks with the mean for ties."""
    _, at, count = v.unique(return_inverse=True, return_counts=True)
    return (count.cumsum(0) - (count - 1) / 2)[at].double()


def binary_scores(score: torch.Tensor, label: torch.Tensor, threshold: float) -> dict[str, float]:
    on = label > 0
    p, n = int(on.sum()), int((~on).sum())
    if not p or not n:
        return {"positive": p, "negative": n}
    order = label[score.argsort(descending=True, stable=True)] > 0
    precision = order.cumsum(0) / torch.arange(1, len(order) + 1, device=order.device)
    return {"positive": p, "negative": n, "ROC-AUC": float((ranks(score)[on].sum() - p * (p + 1) / 2) / (p * n)), "average precision": float(precision[order].mean()),
            "balanced accuracy": float(((score[on] > threshold).double().mean() + (score[~on] <= threshold).double().mean()) / 2)}


def value_scores(pred: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    r = lambda a, b: float(torch.corrcoef(torch.stack([a.double(), b.double()]))[0, 1])  # noqa: E731
    return {"Pearson": r(pred, y), "Spearman": r(ranks(pred), ranks(y)), "R2": float(1 - (pred - y).double().square().sum() / (y - y.mean()).double().square().sum())}
