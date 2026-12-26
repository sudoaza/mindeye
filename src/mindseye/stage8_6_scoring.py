"""Stage 8.6 — renderer settings and nested data sets: everything that is decided by a fixed rule and needs no model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch

from mindseye.stage7_05_dit import apply_time_dist_shift
from mindseye.stage8_spatial import hashed_order

STEPS = 4
STRENGTHS = (0.0, 0.10, 0.20, 0.35, 0.50)
LEGACY_STRENGTH = 0.20
TIE = 0.0025
GUARDS = {"aligned ConvNeXt": -0.01, "off-center layout": -0.01}  # allowed change against the reference
REQUIRED_GAIN = 0.01


@dataclass(frozen=True, order=True)
class Setting:
    """Literal multipliers of the native global offset and spatial field, and the strength of the DiT. 0 leaves the DiT out."""

    g: float
    s: float
    strength: float

    @property
    def name(self) -> str:
        return f"g{self.g:.4g} s{self.s:.4g} t{self.strength:.2f}"


def settings(g_parent: float, s_parent: float) -> list[Setting]:
    """The full grid of 4 global gains, 7 spatial gains and 5 strengths."""
    return [Setting(g, s, t) for g in (0.5, 1.0, g_parent, 1.5) for s in (0.0, 1.0, 2.0, 4.0, s_parent / 2, 12.0, s_parent) for t in STRENGTHS]


def references(g_parent: float, s_parent: float) -> dict[str, Setting]:
    """Arms that are confirmed whatever the screening says. R0 is the parent renderer."""
    t = LEGACY_STRENGTH
    return {"R0": Setting(g_parent, s_parent, t), "unity gains": Setting(1.0, 1.0, t), "no spatial field": Setting(g_parent, 0.0, t), "half spatial gain": Setting(g_parent, s_parent / 2, t)}


def time_grid(strength: float, device: Any = "cpu") -> torch.Tensor:
    """Four Euler steps from the noise level of `strength` to 0, whatever the strength."""
    if not 0 < strength <= 1:
        raise ValueError(f"strength {strength} has no time grid")
    return apply_time_dist_shift(torch.linspace(strength, 0.0, STEPS + 1, device=device, dtype=torch.float32))


def passes(row: Mapping[str, float], reference: Mapping[str, float]) -> bool:
    return all(row[k] - reference[k] >= allowed for k, allowed in GUARDS.items())


def ranked(scores: Mapping[Setting, Mapping[str, float]], reference: Setting) -> list[Setting]:
    """Settings within the guards, best off-center ConvNeXt first. Near-equal ones: without the DiT first, then the smaller spatial gain."""
    left, out = [k for k, v in scores.items() if passes(v, scores[reference])], []
    while left:
        best = max(scores[k]["off-center ConvNeXt"] for k in left)
        near = [k for k in left if scores[k]["off-center ConvNeXt"] >= best - TIE]
        out.append(min(near, key=lambda k: (k.strength > 0, k.s, k.g, k.strength)))
        left.remove(out[-1])
    return out


def selected(scores: Mapping[Setting, Mapping[str, float]], reference: Setting) -> Setting:
    """The winner on the confirmation images, or the reference if nothing gains enough."""
    enough = {k: v for k, v in scores.items() if k == reference or v["off-center ConvNeXt"] - scores[reference]["off-center ConvNeXt"] >= REQUIRED_GAIN}
    return ranked(enough, reference)[0]


# ---------------------------------------------------------------------------
# Data scaling
# ---------------------------------------------------------------------------


def nested(image: np.ndarray, subjects_of: Mapping[int, Iterable[int]], shares: Sequence[float]) -> dict[float, np.ndarray]:
    """Image sets that contain each other, balanced over the participants who saw an image."""
    strata: dict[tuple[int, ...], list[int]] = {}
    for i in np.unique(image).tolist():
        strata.setdefault(tuple(sorted(subjects_of[i])), []).append(i)
    order = {k: hashed_order(v, "86/") for k, v in strata.items()}
    return {q: np.array(sorted(i for v in order.values() for i in v[: round(q * len(v))])) for q in shares}


def one_presentation(rows: Mapping[str, np.ndarray], at: np.ndarray) -> np.ndarray:
    """One fixed row of `at` for every image, by the hash of its identity."""
    first: dict[int, tuple[int, int]] = {}
    for k, key in enumerate(hashed_order(range(len(at)), "86/row/")):
        first.setdefault(int(rows["image"][at[key]]), (k, int(at[key])))
    return np.array(sorted(v for _, v in first.values()))


def repeated_within_subject(rows: Mapping[str, np.ndarray]) -> np.ndarray:
    """Rows of the images that one participant saw at least twice, limited to that participant (the one with more rows, then the first)."""
    pairs, n = np.unique(np.stack([rows["image"], rows["subject"]]), axis=1, return_counts=True)
    chosen: dict[int, tuple[int, int]] = {}
    for (image, subject), c in zip(pairs.T.tolist(), n.tolist()):
        if c > 1 and c > chosen.get(image, (0, 0))[0]:
            chosen[image] = (c, subject)
    return np.flatnonzero([chosen.get(i, (0, -1))[1] == s for i, s in zip(rows["image"].tolist(), rows["subject"].tolist())])


# ---------------------------------------------------------------------------
# Linear probes
# ---------------------------------------------------------------------------

LAMBDAS = (0.001, 0.01, 0.1, 1.0, 10.0)


class Probe:
    """Ridge on at most 768 principal components. Scaling, components and weights come from the training rows only."""

    def __init__(self, x: torch.Tensor, limit: int = 768) -> None:
        parts = [x[i : i + 1024].float() for i in range(0, len(x), 1024)]
        self.mean = sum(p.sum(0) for p in parts) / len(x)
        self.scale = (sum((p - self.mean).square().sum(0) for p in parts) / len(x)).sqrt()
        self.scale = torch.where(self.scale > 1e-8, self.scale, torch.inf)  # a constant feature has no influence
        wide = x.shape[1] > len(x)
        if wide:
            gram = x.new_zeros((len(x), len(x)), dtype=torch.float32)
            for k in range(0, x.shape[1], 4096):
                z = (x[:, k : k + 4096].float() - self.mean[k : k + 4096]) / self.scale[k : k + 4096]
                gram += z @ z.T
        else:
            gram = sum(self._z(p).T @ self._z(p) for p in parts)
        values, vectors = torch.linalg.eigh(gram)
        keep = values > values[-1] * 1e-6
        keep[:-limit] = False
        self.values, vectors = values[keep], vectors[:, keep]
        self.directions = vectors if not wide else sum(self._z(x[i : i + 1024].float()).T @ vectors[i : i + 1024] for i in range(0, len(x), 1024)) / self.values.sqrt()

    def _z(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.scale

    def scores(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([self._z(x[i : i + 1024].float()) @ self.directions for i in range(0, len(x), 1024)])

    def fit(self, train: torch.Tensor, y: torch.Tensor) -> dict[float, tuple[torch.Tensor, torch.Tensor]]:
        """Weights and mean for every penalty, relative to the mean eigenvalue. `train` are the scores of the training rows."""
        mean = y.mean(0)
        xy = train.T @ (y - mean)
        return {a: (xy / (self.values + a * self.values.mean())[:, None], mean) for a in LAMBDAS}


# ---------------------------------------------------------------------------
# Decision
# ---------------------------------------------------------------------------


def image_gate(d: Mapping[str, Mapping[str, float]], per_subject: Sequence[float], diversity: float) -> dict[str, Any]:
    """`d` holds the differences to R0 on held-out images with 95% intervals; `diversity` is the ratio to R0."""
    checks = {"off-center ConvNeXt": d["off-center ConvNeXt"]["mean"] >= 0.01 and d["off-center ConvNeXt"]["low"] > 0, "both participants": min(per_subject) > 0,
              "aligned ConvNeXt": d["aligned ConvNeXt"]["low"] > -0.01, "top 10": d["off-center DINO top10"]["low"] > -0.01, "layout": d["off-center layout"]["low"] > -0.01, "diversity": diversity > 0.9}
    return {"passed": all(checks.values()), "checks": checks}


def neural_gate(d: Mapping[str, Mapping[str, float]]) -> dict[str, Any]:
    """Global identification or the spatial cosine has to improve off-center, with Holm's correction over the two, and neither may fall at 510 ms."""
    a, b = d["pairwise @ off-center"], d["4x4 @ off-center"]
    first, second = sorted((a["p"], b["p"]))
    holm = {"first": min(1.0, 2 * first), "second": max(min(1.0, 2 * first), second)}
    p = {"global": holm["first"] if a["p"] <= b["p"] else holm["second"], "spatial": holm["second"] if a["p"] <= b["p"] else holm["first"]}
    gain = {"global": a["mean"] >= 0.02 and a["low"] > 0 and p["global"] < 0.05, "spatial": b["mean"] >= 0.005 and b["low"] > 0 and p["spatial"] < 0.05}
    guards = {"aligned global": d["pairwise @ aligned"]["low"] > -0.01, "aligned spatial": d["4x4 @ aligned"]["mean"] >= -0.002}
    return {"passed": any(gain.values()) and all(guards.values()), "gains": gain, "p after Holm": p, "guards": guards}


def decision(image: bool, neural: bool) -> str:
    """One renderer is left after calibration, so an image gain can only come from the neural model."""
    return "neural model for images" if image and neural else "R0 for images, neural model as research checkpoint" if neural else "R0"
