"""Stage 8.7, phase F — diffusion of residuals: which windows, which noise, which target, and the extra loss that only the training sees (plan, 5.4).

The state of the recurrence is not used here. A level is `u` (EEG tokens) or `d` (image representation); both predict the endpoint of a standardized residual."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from mindseye.stage8_7_model import Corrector, Space
from mindseye.stage8_7_stream import TICK
from mindseye.stage8_stream import WINDOW

LEVELS = {"u": (63, 768), "d": (16, 768)}
ROLLOUT, BRIDGE = 0, 1  # two independent uses of noise
APART = WINDOW // TICK


def apart(table: Mapping[str, np.ndarray], use: np.ndarray, turn: int, seed: int, phases: Sequence[int]) -> np.ndarray:
    """Scored updates whose windows share no sample: one clock per recording and every fifth update of it. Both move with `turn`."""
    kinds, at = np.unique(table["recording"][use], return_inverse=True)
    phase = np.array([np.random.default_rng([seed, 96, int(k)]).permutation(list(phases))[turn // APART % len(phases)] for k in kinds])[at]
    tick = (table["end"][use] - table["phase"][use]) // TICK
    return use[(table["phase"][use] == phase) & (tick % APART == turn % APART) & table["scored"][use]]


def noise(level: str, use: int, name: str, recording: np.ndarray, end: np.ndarray, seed: int, draw: int) -> torch.Tensor:
    """Gaussian noise that depends on nothing but its key: never on a target, a condition, the batch or the arm."""
    n, size = list(LEVELS).index(level), LEVELS[level]
    head = (int(seed) << 32) | (n << 16) | (use << 8) | {"THINGS": 0, "NOD": 1}[name]
    return torch.from_numpy(np.stack([np.random.Generator(np.random.Philox(key=[head, (int(r) << 44) | (int(e) << 16) | int(draw)])).standard_normal(size, np.float32) for r, e in zip(recording, end)]))


def target_of(space: Space, level: str, teacher: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
    """The residual that a perfect corrector would emit. Representations and residuals have scales of their own."""
    scale, unit = (space.u_scale, space.u_residual) if level == "u" else (space.d_scale, space.d_residual)
    return ((teacher - anchor) * scale / unit).detach()


def bridge(net: Corrector, target: torch.Tensor, eps: torch.Tensor, s: torch.Tensor, anchor: torch.Tensor, context: tuple[torch.Tensor, torch.Tensor], note: torch.Tensor, there: torch.Tensor | None = None) -> torch.Tensor:
    """Error per row of the endpoint from `(1 - s) noise + s target`. The condition is detached; `there` are the tokens that count. Without it (level D) global and spatial tokens weigh the same."""
    r = (1 - s)[:, None, None] * eps + s[:, None, None] * target
    with torch.autocast(target.device.type, dtype=torch.bfloat16):
        end = net(r, s, anchor.detach(), (context[0].detach(), context[1]), note.detach())
    miss = F.smooth_l1_loss(end.float(), target, reduction="none", beta=1.0).mean(2)
    return (miss[:, 0] + miss[:, 1:].mean(1)) / 2 if there is None else (miss * there).sum(1) / there.sum(1).clamp(min=1)


def levels_of_noise(count: int, key: Sequence[int]) -> torch.Tensor:
    """A quarter pure noise, the others uniform up to 0.8."""
    rng = np.random.default_rng([*key, 93])
    return torch.from_numpy(np.where(rng.random(count) < 0.25, 0.0, 0.8 * rng.random(count)).astype(np.float32))


def by_noise(error: torch.Tensor, s: torch.Tensor) -> dict[str, Any]:
    edge = {"0": s == 0} | {f"{a:.1f} to {a + 0.2:.1f}": (s > a) & (s <= a + 0.2) for a in (0.0, 0.2, 0.4, 0.6)}
    return {k: float(error[m].mean()) for k, m in edge.items() if m.any()}


__all__ = ["APART", "BRIDGE", "LEVELS", "ROLLOUT", "apart", "bridge", "by_noise", "levels_of_noise", "noise", "target_of"]
