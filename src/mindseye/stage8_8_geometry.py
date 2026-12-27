"""Stage 8.8, phases B and D: how much a target contains, and which of its directions EEG can predict. No model, only matrices."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from mindseye.stage8_validity import retrieval_scores

DIMENSIONS = (32, 64, 128, 256, 384, 512, 768)


@dataclass
class Basis:
    """Orthonormal directions `[D, D]`, by falling variance of the images they were fitted on, or in any order given to `ordered`."""

    mean: torch.Tensor
    directions: torch.Tensor
    variance: torch.Tensor

    @classmethod
    def fit(cls, x: torch.Tensor) -> "Basis":
        x = x.double()
        mean = x.mean(0)
        value, vector = torch.linalg.eigh((x - mean).T @ (x - mean) / len(x))
        return cls(mean, vector.flip(1), value.flip(0).clamp(min=0))

    @classmethod
    def wide(cls, x: torch.Tensor, k: int) -> "Basis":
        """The first `k` directions for many more features than rows, from the products of the rows."""
        mean = x.mean(0, dtype=torch.float64)
        x = x - mean.to(x.dtype)
        value, vector = torch.linalg.eigh((x @ x.T).double() / len(x))
        value, vector = value.flip(0)[:k], vector.flip(1)[:, :k]
        good = value > 1e-9 * value[0]  # the mean took one
        directions = (x.T.double() @ vector[:, good]) / (len(x) * value[good]).sqrt()
        return cls(mean, torch.linalg.qr(directions)[0], value[good])

    def ordered(self, order: torch.Tensor) -> "Basis":
        return Basis(self.mean, self.directions[:, order], self.variance[order])

    def encode(self, x: torch.Tensor, k: int) -> torch.Tensor:
        return ((x.double() - self.mean) @ self.directions[:, :k]).float()

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return (z.double() @ self.directions[:, : z.shape[1]].T + self.mean).float()

    def whitening(self, k: int, shrinkage: float = 0.1) -> torch.Tensor:
        """Factor per component; `shrinkage` keeps weak directions from being blown up."""
        v = self.variance[:k]
        return ((1 - shrinkage) * v + shrinkage * v.mean()).rsqrt().float()


def spectrum(variance: torch.Tensor, dimensions: Sequence[int] = DIMENSIONS) -> dict[str, Any]:
    v = variance.double().clamp(min=0)
    q = v / v.sum()
    return {"total variance": float(v.sum()), "effective rank": float(torch.exp(-(q * q.clamp(min=1e-30).log()).sum())), "participation ratio": float(v.sum() ** 2 / v.square().sum()),
            "explained": {str(k): float(q[:k].sum()) for k in dimensions if k <= len(q)}, "spectrum": v.tolist()}


def similarities(x: torch.Tensor, category: torch.Tensor) -> dict[str, float]:
    """Cosines between different images; `category` below zero is unknown and takes part only in the overall mean."""
    s = F.normalize(x.float(), dim=1)
    s = s @ s.T
    other = ~torch.eye(len(x), dtype=torch.bool, device=x.device)
    known = (category[:, None] >= 0) & (category[None] >= 0) & other
    same = category[:, None] == category[None]
    mean = lambda m: float(s[m].mean()) if m.any() else float("nan")  # noqa: E731
    return {"all pairs": mean(other), "same category": mean(known & same), "different category": mean(known & ~same)}


def linear_map(x: torch.Tensor, y: torch.Tensor, relative_alpha: float = 1e-3) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Ridge from one target space to another, fitted on the rows given. Returns both means and the weight."""
    x, y = x.double(), y.double()
    a, b = x.mean(0), y.mean(0)
    g = (x - a).T @ (x - a)
    g.diagonal().add_(relative_alpha * g.diagonal().mean())
    return a, b, torch.cholesky_solve((x - a).T @ (y - b), torch.linalg.cholesky(g))


def mapped(x: torch.Tensor, m: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
    return ((x.double() - m[0]) @ m[2] + m[1]).float()


def between(query: torch.Tensor, gallery: torch.Tensor) -> dict[str, float]:
    """Row k of the query belongs to row k of the gallery. Both are centered with fit images."""
    s = retrieval_scores(query, gallery, torch.arange(len(query), device=query.device))
    rank = s["rank"]
    return {"pairwise": float(s["pairwise"].mean()), "top1": float(s["top1"].mean()), "top5": float((rank <= 5).double().mean()), "top10": float(s["top10"].mean()),
            "median rank": float(rank.median()), "mean reciprocal rank": float((1 / rank).mean()), "cosine": float(s["cosine"].mean())}


def predictability(predicted: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per component, on rows that the ridge has not seen: correlation, R2 against the mean, variance of signal and residual."""
    p, y = predicted.double(), target.double()
    a, b = p - p.mean(0), y - y.mean(0)
    total = b.square().mean(0)
    residual = (y - p).square().mean(0)
    return {"correlation": (a * b).mean(0) / (a.square().mean(0) * total).sqrt().clamp(min=1e-12), "R2": 1 - residual / total.clamp(min=1e-12), "signal": a.square().mean(0), "residual": residual}


def by_predictability(basis: Basis, r2: torch.Tensor) -> Basis:
    """Order by the target variance that is really predicted. `r2` has to come from inner training folds, in the order of `basis`."""
    return basis.ordered((basis.variance.to(r2) * r2.clamp(min=0)).argsort(descending=True, stable=True).to(basis.directions.device))
