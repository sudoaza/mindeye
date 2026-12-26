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
