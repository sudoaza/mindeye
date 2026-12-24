"""Stage 8.1c — is a set of predictions diverse, and in the directions in which the images differ?"""

from __future__ import annotations

from typing import Any

import torch

from mindseye.stage7_05_dit import compute_effective_rank


def image_means(values: torch.Tensor, stim: torch.Tensor) -> torch.Tensor:
    """Mean row of every image; `stim` numbers the images from 0 without gaps."""
    n = int(stim.max()) + 1
    return torch.zeros(n, values.shape[1], device=values.device).index_add_(0, stim, values.float()) / torch.bincount(stim, minlength=n)[:, None]


def principal_axes(x: torch.Tensor, k: int) -> torch.Tensor:
    """First `k` principal directions `[D, k]` of the rows, through the smaller Gram matrix."""
    c = (x - x.mean(0)).double()
    if len(c) >= c.shape[1]:
        return torch.linalg.eigh(c.T @ c).eigenvectors[:, -k:].flip(1).float()
    v = c.T @ torch.linalg.eigh(c @ c.T).eigenvectors[:, -k:].flip(1)
    return (v / v.norm(dim=0)).float()


def geometry(pred: torch.Tensor, target: torch.Tensor, mean: torch.Tensor, axes: torch.Tensor) -> dict[str, Any]:
    """Predictions against the targets of the same images, one row per image.

    `explained` is `1 - SSE / SST` per component around the training mean: negative means worse than the average image.
    `covariance_alignment` is the cosine between both covariance matrices (1 = same shape, whatever the size).
    """
    p, y = pred - pred.mean(0), target - target.mean(0)
    a, b = (pred - mean) @ axes, (target - mean) @ axes
    ca, cb = a - a.mean(0), b - b.mean(0)
    size = lambda u, v: float((u @ u.T * (v @ v.T)).sum())  # tr(Cu Cv) without forming D x D matrices  # noqa: E731
    return {
        "images": len(pred), "effective_rank": compute_effective_rank(pred), "effective_rank_target": compute_effective_rank(target),
        "rms_relative_to_target": float(p.pow(2).mean().sqrt() / y.pow(2).mean().sqrt()),
        "covariance_alignment": size(p, y) / (size(p, p) * size(y, y)) ** 0.5,
        "components": {
            "explained": (1 - (a - b).pow(2).sum(0) / b.pow(2).sum(0)).tolist(), "correlation": ((ca * cb).sum(0) / (ca.norm(dim=0) * cb.norm(dim=0))).tolist(),
            "variance_ratio": (ca.pow(2).sum(0) / cb.pow(2).sum(0)).tolist()},
    }
