"""Stage 8.7, phase F — diffusion of residuals: which windows, which noise, which target, and the extra loss that only the training sees (plan, 5.4).

The state of the recurrence is not used here. A level is `u` (EEG tokens) or `d` (image representation); both predict the endpoint of a standardized residual."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from mindseye.stage8_7_model import Corrector, Space
from mindseye.stage8_7_stream import TICK, union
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


def coverage(table: Mapping[str, np.ndarray], use: np.ndarray, passes: Sequence[np.ndarray]) -> dict[str, Any]:
    """What a schedule reads of one data set. An error if two windows of a pass share a sample; those of different passes do, because the offsets rotate."""
    def seconds(rows: np.ndarray) -> float:
        return sum(b - a for k in np.unique(table["recording"][rows]) for a, b in union([(int(e) - WINDOW, int(e)) for e in np.sort(table["end"][rows[table["recording"][rows] == k]])])) / 1000

    gaps = []
    for rows in passes:
        rows = rows[np.lexsort((table["end"][rows], table["recording"][rows]))]
        same = np.diff(table["recording"][rows]) == 0
        gaps.append(int(np.diff(table["end"][rows])[same].min()) if same.any() else WINDOW)
    if min(gaps) < WINDOW:
        raise ValueError(f"two windows of a pass are only {min(gaps)} ms apart")
    every = np.concatenate(passes)
    return {"passes": len(passes), "windows read": len(every), "different windows": len(np.unique(every)), "share of the scored fit windows": len(np.unique(every)) / int(table["scored"][use].sum()),
            "smallest distance within a pass, ms": min(gaps), "different seconds of EEG, mean per pass": float(np.mean([seconds(r) for r in passes])), "different seconds of EEG, all passes": seconds(np.unique(every)),
            "seconds of EEG read, with repetitions": len(every) * WINDOW / 1000, "different images": len(np.unique(table["image"][every]))}


def balanced(terms: Mapping[str, torch.Tensor], params: Sequence[torch.nn.Parameter], restoring: Sequence[str], most: float = 2.0) -> dict[str, float]:
    """Writes the gradient of all terms into `params`, with that of the task at most `most` times as long as that of the restoring terms together (plan, 6.1).
    Without a restoring term, or if one of the two gradients is zero, the task stays as it is and only the usual clipping follows. No gradient is projected."""
    parts = {"task": [terms["task"]] if "task" in terms else [], "restoration": [v for k, v in terms.items() if k in restoring], "other": [v for k, v in terms.items() if k != "task" and k not in restoring]}
    if unknown := {k for k, v in terms.items() if not torch.isfinite(v)}:
        raise FloatingPointError(f"not finite: {unknown}")
    flat = {}
    for k, v in parts.items():
        loss = sum(v) if v else None
        if loss is not None and loss.requires_grad:
            got = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
            flat[k] = torch.cat([(torch.zeros_like(p) if g is None else g).flatten().float() for g, p in zip(got, params)])
    if not flat:
        return {}
    t, r = flat.get("task"), flat.get("restoration")
    scale = torch.ones((), device=params[0].device)
    if t is not None and r is not None:
        a, b = t.norm(), r.norm()
        scale = torch.where((a > 0) & (b > 0), (most * b / a.clamp(min=1e-30)).clamp(max=1.0), 1.0)
    whole = sum(v * scale if k == "task" else v for k, v in flat.items())
    for p, g in zip(params, whole.split([p.numel() for p in params])):
        p.grad = g.view_as(p).to(p.dtype).clone()
    out = {f"norm, {k}": v.norm() for k, v in flat.items()} | {"norm, sum": whole.norm(), "scale of the task": scale}
    out |= {f"cosine, {a} and {b}": F.cosine_similarity(flat[a], flat[b], dim=0) for a, b in (("task", "restoration"), ("task", "other"), ("restoration", "other")) if a in flat and b in flat}
    return dict(zip(out, torch.stack(list(out.values())).tolist()))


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


__all__ = ["APART", "BRIDGE", "LEVELS", "ROLLOUT", "apart", "balanced", "bridge", "by_noise", "coverage", "levels_of_noise", "noise", "target_of"]
