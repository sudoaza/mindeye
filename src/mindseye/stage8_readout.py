"""Stage 8.4 — a readout of the layer 12 global feature that tolerates unknown window timing.

Only copies of the attentive pool and of the global projection are trained, on frozen UBM tokens. The decoder never sees the
timing, the position in the sequence or any event marker. The spatial path keeps the original pool, so it cannot change.
"""

from __future__ import annotations

import copy
from typing import Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mindseye.stage7_05_dit import compute_effective_rank

CENTRE = 510  # window end after the onset, ms
VARIED = {460: 0.15, 485: 0.15, 510: 0.40, 535: 0.15, 560: 0.15}
UNSEEN = (470, 495, 525, 550)  # never trained; their mean is the primary measure
TEMPERATURE, RETRIEVAL_WEIGHT = 0.07, 0.25


class GlobalReadout(nn.Module):
    """Independent copies of the pool and the global projection of a pretrained head."""

    def __init__(self, head: nn.Module) -> None:
        super().__init__()
        self.pool, self.projection = copy.deepcopy(head.pool), copy.deepcopy(head.reg_proj)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.projection(self.pool(tokens).float()).float()


def readout_losses(pred: torch.Tensor, target: torch.Tensor, mean: torch.Tensor, scale: torch.Tensor, image: torch.Tensor | None = None, negatives: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """Weighted terms in the space in which identification is scored. Rows of one image share a column if `image` names them; without it
    every row has to show a different image. `negatives` are targets of further images that nobody in the batch saw. A target that is not finite is an error: rows without a target have to be left out before."""
    if not len(pred):
        raise ValueError("a loss needs at least one row with a target")
    if not torch.isfinite(target).all():
        raise FloatingPointError("a required target is not finite")
    p, y = (F.normalize((v.float() - mean) * scale, dim=1) for v in (pred, target))
    own, columns = torch.arange(len(p), device=p.device), y
    if image is not None:
        ids, own = image.unique(return_inverse=True)
        columns = y[torch.full_like(ids, len(y)).scatter_reduce(0, own, torch.arange(len(y), device=y.device), "amin")]
    if negatives is not None and len(negatives):
        columns = torch.cat([columns, F.normalize((negatives.float() - mean) * scale, dim=1)])
    sim = p @ columns.T
    return {"cosine": 1 - (p * y).sum(1).mean(), "retrieval": RETRIEVAL_WEIGHT * F.cross_entropy(sim / TEMPERATURE, own)}


def presentation_schedule(image: np.ndarray, subject: np.ndarray, epochs: int, batch: int, seed: int) -> np.ndarray:
    """`[steps, batch]` rows. An epoch shows every image once; an image cycles through its presentations, subjects alternating."""
    rng, order = np.random.default_rng(seed), []
    for i in np.unique(image):
        parts = [rng.permutation(np.flatnonzero((image == i) & (subject == s))).tolist() for s in rng.permutation(np.unique(subject[image == i]))]
        order.append([p[k] for k in range(max(map(len, parts))) for p in parts if k < len(p)])
    steps = []
    for e in range(epochs):
        rows = np.array([order[i][e % len(order[i])] for i in rng.permutation(len(order))])
        steps.append(rows[: len(rows) // batch * batch].reshape(-1, batch))
    return np.concatenate(steps)


def timing_schedule(shape: Sequence[int], ages: Mapping[int, float], seed: int) -> np.ndarray:
    """Position in `ages` for every sample; independent of the choice of presentations, which all conditions share."""
    return np.random.default_rng([seed, 1]).choice(len(ages), size=tuple(shape), p=list(ages.values()))


def prediction_quality(pred: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    """Separate properties of centered predictions. Amplitude alone is no measure of information.

    `variance_explained` is that of the best single gain; `_as_is` uses the prediction unchanged and can be negative.
    """
    p, y = pred.double(), target.double()
    amplitude, best = float((p * y).sum() / y.pow(2).sum()), (p * y).sum() / p.pow(2).sum()
    left = lambda v: float(1 - (y - v).pow(2).sum() / y.pow(2).sum())  # noqa: E731
    return {"amplitude": amplitude, "cosine": float(F.cosine_similarity(p, y).mean()), "variance_explained": left(best * p), "variance_explained_as_is": left(p),
            "relative_length": float(p.norm(dim=1).mean() / y.norm(dim=1).mean()), "effective_rank": compute_effective_rank(pred), "effective_rank_of_targets": compute_effective_rank(target)}


def gradient_agreement(terms: Mapping[str, torch.Tensor], groups: Mapping[str, Sequence[nn.Parameter]]) -> dict[str, dict[str, float]]:
    """Norm of both weighted gradients and the cosine between them, per parameter group. Keeps the graph."""
    a, b = terms
    out = {}
    for name, params in groups.items():
        u, v = (torch.cat([g.float().flatten() for g in torch.autograd.grad(terms[k], list(params), retain_graph=True)]) for k in (a, b))
        out[name] = {a: float(u.norm()), b: float(v.norm()), "cosine_between": float(F.cosine_similarity(u, v, dim=0))}
    return out
