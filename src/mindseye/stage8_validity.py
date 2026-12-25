"""Stage 8.2B — is identification real, and what does it rest on? Statistics on saved predictions, no model.

`pred [N, D]` are predictions of single presentations and `gallery [K, D]` one target per image, both centered with the
training target mean. `image [N]` is the gallery row of the presented image. Images are the unit of every interval.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from mindseye.stage7_11_global import check_retrieval
from mindseye.stage8_training import per_image

DRAWS = 2000


def similarity(pred: torch.Tensor, gallery: torch.Tensor) -> torch.Tensor:
    check_retrieval(pred, gallery)
    return F.normalize(pred.float(), dim=1) @ F.normalize(gallery.float(), dim=1).T


def win_matrix(sim: torch.Tensor) -> torch.Tensor:
    """`[N, K]`: identification score of every prediction if gallery row k were the right answer (ties count half)."""
    order = sim.sort(1).values.contiguous()
    below, upto = (torch.searchsorted(order, sim.contiguous(), right=r) for r in (False, True))
    return (below + upto - 1).double() / 2 / (sim.shape[1] - 1)


def interval(values: torch.Tensor, seed: int = 0, draws: int = DRAWS) -> dict[str, float]:
    """Mean over images with a 95% bootstrap interval; NaN marks images without any presentation."""
    v = values[torch.isfinite(values)].double().cpu().numpy()
    if not len(v):
        return {"mean": float("nan"), "low": float("nan"), "high": float("nan"), "images": 0}
    means = v[np.random.default_rng(seed).integers(0, len(v), (draws, len(v)))].mean(1)
    return {"mean": float(v.mean()), "low": float(np.quantile(means, 0.025)), "high": float(np.quantile(means, 0.975)), "images": len(v)}


def retrieval_scores(pred: torch.Tensor, gallery: torch.Tensor, image: torch.Tensor) -> dict[str, torch.Tensor]:
    """The scores of `retrieval` for every prediction."""
    check_retrieval(pred, gallery, image)
    sim = similarity(pred, gallery)
    at = sim.gather(1, image[:, None])
    rank = (sim >= at).sum(1)  # ties never count as a hit
    return {"pairwise": win_matrix(sim).gather(1, image[:, None])[:, 0], "top1": (rank <= 1).double(), "top10": (rank <= 10).double(),
            "cosine": at[:, 0], "rank": rank.double()}


def retrieval(pred: torch.Tensor, gallery: torch.Tensor, image: torch.Tensor) -> dict[str, dict[str, float]]:
    """Pairwise identification beside the measures that show how much identity is really recovered."""
    values, k = retrieval_scores(pred, gallery, image), len(gallery)
    rank = values.pop("rank")
    return {n: interval(per_image(v, image, k)) for n, v in values.items()} | {
        "median_rank": {"mean": float(rank.median())}, "chance": {"top1": 1 / k, "top10": 10 / k, "median_rank": (k + 1) / 2}}


def conflicting(start: np.ndarray, image: np.ndarray, tolerance: int = 1) -> np.ndarray:
    """Windows that begin within `tolerance` samples of a window with another image. `start` is unique across recordings."""
    order, out = np.argsort(start, kind="stable"), np.zeros(len(start), bool)
    s, v = start[order], image[order]
    for k in range(1, len(s)):
        close = s[k:] - s[:-k] <= tolerance
        if not close.any():
            break
        clash = close & (v[k:] != v[:-k])
        out[order[k:][clash]] = out[order[:-k][clash]] = True
    return out


def neighbour_scores(sim: torch.Tensor, pred: torch.Tensor, target: torch.Tensor, own: torch.Tensor) -> torch.Tensor:
    """Identification of `target [N, D]`, which may lie outside the gallery. `own` is its gallery row or -1."""
    at = (F.normalize(pred.float(), dim=1) * F.normalize(target.float(), dim=1)).sum(1, keepdim=True)
    inside = own >= 0
    at[inside] = sim[inside].gather(1, own[inside, None])
    wins = (sim < at).double().sum(1) + 0.5 * (sim == at).double().sum(1)
    return (wins - 0.5 * inside) / (sim.shape[1] - inside.double())


def permuted(strata: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Random permutation that only exchanges members of the same stratum."""
    noise = torch.rand(len(strata), device=strata.device, dtype=torch.float64, generator=generator)
    out = torch.empty_like(strata)
    out[strata.argsort(stable=True)] = (strata.double() + noise).argsort()
    return out


def permutation_null(wins: torch.Tensor, image: torch.Tensor, strata: torch.Tensor, n: int = 2000, seed: int = 0) -> dict[str, float]:
    """Significance test: the score after exchanging the labels of presentations inside each stratum, against the real one.

    A random permutation leaves labels unchanged, about one in every stratum. `null_mean` therefore exceeds 50% even when the
    stratum says nothing about the image: it is no estimate of what the stratum explains. `within_strata` measures without it.
    """
    generator, k = torch.Generator(wins.device).manual_seed(seed), wins.shape[1]
    score = lambda label: float(per_image(wins.gather(1, label[:, None])[:, 0], label, k).nanmean())  # noqa: E731
    real, null, unchanged = score(image), [], []
    for _ in range(n):
        label = image[permuted(strata, generator)]
        null.append(score(label))
        unchanged.append(float((label == image).double().mean()))
    null = np.array(null)
    return {"score": real, "null_mean": float(null.mean()), "null_low": float(np.quantile(null, 0.025)), "null_high": float(np.quantile(null, 0.975)),
            "null_max": float(null.max()), "p": float((1 + (null >= real).sum()) / (n + 1)), "permutations": n, "unchanged_labels": float(np.mean(unchanged)),
            "presentations_that_can_move": int((torch.bincount(strata)[strata] > 1).sum())}


def against(sim: torch.Tensor, image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Per image: share of the rivals of each prediction (`mask [N, K]`, without the image itself) that are less similar than the image."""
    at = sim.gather(1, image[:, None])
    value = (((sim < at) + 0.5 * (sim == at)) * mask).sum(1) / mask.sum(1)
    has = mask.any(1)
    return per_image(value[has], image[has], sim.shape[1])


def within_strata(sim: torch.Tensor, image: torch.Tensor, strata: torch.Tensor) -> torch.Tensor:
    """Per image: identification among the other images of its stratum only. Whatever the stratum alone predicts scores exactly 50%."""
    _, s = strata.unique(return_inverse=True)
    shown = torch.zeros((int(s.max()) + 1, sim.shape[1]), dtype=torch.bool, device=sim.device)
    shown[s, image] = True
    return against(sim, image, shown[s].scatter(1, image[:, None], False))


def nearest(features: torch.Tensor, m: int) -> torch.Tensor:
    """Boolean `[K, K]`: the `m` nearest other images."""
    d = torch.cdist(features.double(), features.double())
    d.fill_diagonal_(float("inf"))
    return torch.zeros_like(d, dtype=torch.bool).scatter_(1, d.topk(m, largest=False).indices, True)


def donors(image: torch.Tensor, group: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """For every prediction another one of the same group that belongs to a different image."""
    out = permuted(group, generator)
    for _ in range(1000):
        same = (image[out] == image).nonzero()[:, 0]
        if not len(same):
            return out
        swap = torch.randint(len(image), (len(same),), device=image.device, generator=generator)
        ok = group[swap] == group[same]
        out[same[ok]] = swap[ok]
    raise ValueError("a group has no second image")


def simulated_decoder(pred: torch.Tensor, gallery: torch.Tensor, image: torch.Tensor, donor: torch.Tensor, score: float) -> tuple[torch.Tensor, float]:
    """A decoder that knows the exact image equally weakly: `donor` noise plus `gain` times the true target, with the same `score`."""
    noise, y = F.normalize(pred[donor].float(), dim=1), F.normalize(gallery.float(), dim=1)[image]
    lo, hi = -1.0, 2.0
    for _ in range(30):
        gain = (lo + hi) / 2
        now = float(per_image(win_matrix(similarity(noise + gain * y, gallery)).gather(1, image[:, None])[:, 0], image, len(gallery)).nanmean())
        lo, hi = (gain, hi) if now < score else (lo, gain)
    return noise + gain * y, gain


def lag_response(pred: torch.Tensor, targets: Mapping[int, torch.Tensor], cluster: torch.Tensor, seed: int = 0) -> dict[str, dict[str, float]]:
    """Weight of every neighbour's target in the prediction, all lags fitted together, with an interval over `cluster`.

    A negative weight therefore cannot come from similar or dissimilar neighbours in the presentation order. Targets have unit
    length, a missing neighbour is a zero row, and predictions are divided by their mean length.
    """
    p = pred.double() / pred.double().norm(dim=1).mean()
    y = torch.stack([F.normalize(t.double(), dim=1) for t in targets.values()], 1)  # [N, L, D]
    n, size = int(cluster.max()) + 1, len(targets)
    gram = torch.zeros((n, size, size), dtype=torch.float64, device=p.device).index_add_(0, cluster, y @ y.mT)
    cross = torch.zeros((n, size), dtype=torch.float64, device=p.device).index_add_(0, cluster, (y @ p[:, :, None])[:, :, 0])
    generator = torch.Generator(p.device).manual_seed(seed)
    count = torch.stack([torch.bincount(torch.randint(n, (n,), device=p.device, generator=generator), minlength=n) for _ in range(DRAWS)]).double()
    fit = lambda w: torch.linalg.solve(torch.einsum("bn,nkl->bkl", w, gram), (w @ cross)[:, :, None])[:, :, 0]  # noqa: E731
    point, draws = fit(torch.ones((1, n), dtype=torch.float64, device=p.device))[0], fit(count)
    lo, hi = draws.quantile(torch.tensor([0.025, 0.975], dtype=torch.float64, device=p.device), dim=0)
    return {str(k): {"weight": float(point[i]), "low": float(lo[i]), "high": float(hi[i])} for i, k in enumerate(targets)}


def phase_randomized(x: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Random phases, the same for all channels of a window: spectra and channel correlations stay, the time course goes."""
    f = torch.fft.rfft(x.double(), dim=-1)
    angle = 2 * torch.pi * torch.rand((len(x), 1, f.shape[-1]), device=x.device, dtype=torch.float64, generator=generator)
    angle[..., 0] = 0
    return torch.fft.irfft(f * torch.exp(1j * angle), n=x.shape[-1], dim=-1).to(x.dtype)


def linear_cka(a: torch.Tensor, b: torch.Tensor) -> float:
    """Similarity of two representations of the same N presentations, blind to rotations."""
    ka, kb = (v @ v.T for v in ((x - x.mean(0)).float() for x in (a.flatten(1), b.flatten(1))))
    return float((ka * kb).sum() / (ka.norm() * kb.norm()))


def centered_cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = ((v - v.mean(0)).float() for v in (a.flatten(1), b.flatten(1)))
    return float(F.cosine_similarity(a, b, dim=1).mean())


class ElectrodePCA:
    """The first `k` principal components of every electrode, fitted on training windows `[N, C, D]`."""

    def __init__(self, windows: Sequence[torch.Tensor], k: int) -> None:
        n = sum(map(len, windows))
        self.mean = sum(w.float().sum(0) for w in windows) / n
        cov = 0
        for w in windows:
            for part in w.split(2048):
                z = (part.float() - self.mean).transpose(0, 1)
                cov = cov + z.mT @ z / n
        self.basis = torch.linalg.eigh(cov.double())[1][:, :, -k:].float()

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([torch.einsum("ncd,cdk->nck", p.to(self.mean.device).float() - self.mean, self.basis).flatten(1) for p in x.split(2048)])


def standardizer(x: torch.Tensor, subject: torch.Tensor) -> Any:
    """Center and scale features with the training statistics of each subject."""
    stats = {int(s): (x[subject == s].mean(0), x[subject == s].std(0).clamp_min(1e-6)) for s in subject.unique()}

    def apply(v: torch.Tensor, who: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(v)
        for s in who.unique():
            m, sd = stats[int(s)]
            out[who == s] = (v[who == s] - m) / sd
        return out

    return apply


__all__ = [
    "ElectrodePCA", "against", "centered_cosine", "conflicting", "donors", "interval", "lag_response", "linear_cka", "nearest", "neighbour_scores", "permutation_null", "permuted",
    "phase_randomized", "retrieval", "similarity", "simulated_decoder", "standardizer", "win_matrix", "within_strata",
]
