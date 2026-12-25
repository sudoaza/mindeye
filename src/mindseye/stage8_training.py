"""Stage 8.1 — schedules, resumable checkpoints, window-keyed noise seeds and paired per-image scoring."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mindseye.stage6_2_rae import stimulus_clustered_paired_bootstrap_ci
from mindseye.stage7_11_global import check_retrieval
from mindseye.stage8_inmortal import finite

POSITION_BINS = {"0": (0, 0), "1": (1, 1), "2-3": (2, 3), "4-7": (4, 7), "8+": (8, 10**9)}


# ---------------------------------------------------------------------------
# Optimization
# ---------------------------------------------------------------------------


def lr_factor(step: int, steps: int, warmup_fraction: float, floor: float) -> float:
    """Linear warmup, then a cosine from the peak to `floor`; `step` counts from 0 within one phase."""
    warm = max(1, round(warmup_fraction * steps))
    if step < warm:
        return (step + 1) / warm
    done = min(1.0, (step - warm) / max(1, steps - 1 - warm))
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * done))


class PhasedOptimizer:
    """One AdamW for all phases, so moments survive; every phase has its own complete learning-rate schedule.

    Groups without gradients (LoRA during warmup) are left untouched by AdamW and enter later at their own peak rate.
    """

    def __init__(self, groups: Mapping[str, Sequence[nn.Parameter]], peaks: Mapping[str, float], *, clip: float,
                 warmup_fraction: float, floor: float, undecayed: Sequence[str] = ()) -> None:
        self.groups, self.peaks, self.clip = {k: list(v) for k, v in groups.items()}, dict(peaks), clip
        self.shape = (warmup_fraction, floor)
        self.adam = torch.optim.AdamW([{"params": v, "lr": peaks[k], "name": k} | ({"weight_decay": 0.0} if k in undecayed else {}) for k, v in self.groups.items()], weight_decay=0.01)
        self.initial = {k: [p.detach().clone() for p in v] for k, v in self.groups.items()}
        self.step_in_phase = self.steps = 0

    def start_phase(self, steps: int) -> None:
        self.step_in_phase, self.steps = 0, steps

    def step(self, measure: bool = False) -> dict[str, Any]:
        """Clip, update and clear gradients. `measure` adds the real relative change of every group."""
        factor = lr_factor(self.step_in_phase, self.steps, *self.shape)
        for g in self.adam.param_groups:
            g["lr"] = factor * self.peaks[g["name"]]
        active = {k: [p for p in v if p.grad is not None] for k, v in self.groups.items()}
        size = {k: float(nn.utils.get_total_norm([p.grad for p in v])) for k, v in active.items() if v} if measure else {}
        norm = float(nn.utils.clip_grad_norm_([p for v in active.values() for p in v], self.clip, error_if_nonfinite=True))
        before = {k: [p.detach().clone() for p in v] for k, v in active.items()} if measure else {}
        self.adam.step()
        self.adam.zero_grad(set_to_none=True)
        self.step_in_phase += 1
        row: dict[str, Any] = {"gradient_norm": norm, "lr": {k: factor * self.peaks[k] for k, v in active.items() if v}}
        if measure:
            row["group_gradient_norm"] = size  # before clipping
            row["relative_update"] = {k: relative_change(active[k], before[k]) for k in active if active[k]}
        return row

    def displacement(self) -> dict[str, float]:
        """Relative distance of every group from its values before training."""
        return {k: relative_change(v, self.initial[k]) for k, v in self.groups.items()}

    def state_dict(self) -> dict[str, Any]:
        return {"adam": self.adam.state_dict(), "step_in_phase": self.step_in_phase, "steps": self.steps, "initial": self.initial}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.adam.load_state_dict(state["adam"])
        self.step_in_phase, self.steps = state["step_in_phase"], state["steps"]
        self.initial = {k: [v.to(p) for v, p in zip(state["initial"][k], ps, strict=True)] for k, ps in self.groups.items()}


def relative_change(now: Sequence[torch.Tensor], before: Sequence[torch.Tensor]) -> float:
    size = lambda ts: math.sqrt(sum(float(t.detach().float().pow(2).sum()) for t in ts))  # noqa: E731
    return size([a.detach() - b for a, b in zip(now, before, strict=True)]) / max(size(before), 1e-12)


def save_checkpoint(path: Path, run_digest: str, generator: torch.Generator, payload: Mapping[str, Any]) -> None:
    """Atomic write of `payload` with every random state and the digest of configuration and data."""
    rng = {"generator": generator.get_state(), "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
    for part in ("model", "lora", "affine"):
        for name, v in payload.get(part, {}).items():
            finite(f"checkpoint {part}.{name}", v)
    partial = path.with_suffix(".partial")
    torch.save(dict(payload) | {"run_digest": run_digest, "rng": rng}, partial)
    partial.replace(path)


def load_checkpoint(path: Path, run_digest: str, generator: torch.Generator) -> dict[str, Any] | None:
    """The saved payload with random states restored; an existing file of another run is an error, not a fresh start."""
    if not path.is_file():
        return None
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["run_digest"] != run_digest:
        raise ValueError(f"{path} belongs to another configuration or data split")
    generator.set_state(saved["rng"]["generator"])
    torch.set_rng_state(saved["rng"]["torch"])
    if saved["rng"]["cuda"]:
        torch.cuda.set_rng_state_all(saved["rng"]["cuda"])
    return saved


# ---------------------------------------------------------------------------
# Deterministic evaluation noise
# ---------------------------------------------------------------------------


def window_keys(subjects: Sequence[str], recordings: Sequence[int], ends: np.ndarray, seed: int) -> torch.Tensor:
    """One noise seed per window `[B, T]` from (subject, recording, window end, seed). Levels follow by draw order."""
    key = lambda *v: int.from_bytes(hashlib.sha256("|".join(map(str, v)).encode()).digest()[:8], "little") >> 1  # noqa: E731
    return torch.tensor([[key(s, r, int(e), seed) for e in row] for s, r, row in zip(subjects, recordings, ends, strict=True)])


# ---------------------------------------------------------------------------
# Scoring: one value per image, so that conditions can be compared image by image
# ---------------------------------------------------------------------------


def pairwise_identification(pred: torch.Tensor, gallery: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    """Share of wrong gallery entries that are less similar to each prediction than the true one (ties count half)."""
    check_retrieval(pred, gallery, true)
    sim = F.normalize(pred.flatten(1), dim=1) @ F.normalize(gallery.flatten(1), dim=1).T
    at = sim.gather(1, true[:, None])
    return 1 - ((sim > at).sum(1) + 0.5 * ((sim == at).sum(1) - 1)) / (len(gallery) - 1)


def per_image(values: torch.Tensor, stim: torch.Tensor, n: int) -> torch.Tensor:
    """Mean over the updates of every image. NaN only ever means an image without any update: invalid values are refused."""
    finite("score", values)
    total = torch.zeros(n, dtype=torch.float64, device=values.device).index_add_(0, stim, values.double())
    return total / torch.bincount(stim, minlength=n)


def position_groups(position: torch.Tensor) -> dict[str, torch.Tensor]:
    """Masks by the number of updates since the last reset."""
    return {f"position_{k}": (position >= lo) & (position <= hi) for k, (lo, hi) in POSITION_BINS.items()}


def score_dino(
    pred: torch.Tensor, gallery: torch.Tensor, stim: torch.Tensor, subject: torch.Tensor, groups: Mapping[str, torch.Tensor], *,
    target_mean: torch.Tensor, prediction_mean: torch.Tensor | None,
) -> dict[str, torch.Tensor]:
    """Per-image metrics of `pred [N, 16, D]` against `gallery [K, 16, D]`, both in centered native units.

    `*_cosine` centers with the evaluated predictions themselves. `*_deployable` uses only `prediction_mean [S, 16, D]`,
    the mean prediction of each subject on training streams, and `target_mean`, the mean training target. They are left out
    when there is no such mean. `groups` are masks over updates whose deployable metrics are reported separately.
    """
    n, own = len(gallery), pred.clone()
    for s in subject.unique():
        own[subject == s] -= pred[subject == s].mean(0)
    y, fixed = gallery - target_mean, None if prediction_mean is None else pred - prediction_mean[subject]
    own_y, out = gallery - gallery.mean(0), {}
    cos = lambda a, b: F.cosine_similarity(a.flatten(1), b.flatten(1))  # noqa: E731
    for name, sl in (("global", slice(0, 1)), ("spatial", slice(1, None))):
        updates = {
            f"{name}_cosine": cos(own[:, sl], own_y[stim][:, sl]),
            f"{name}_pairwise": pairwise_identification(pred[:, sl] - target_mean[sl], y[:, sl], stim),
        }
        if fixed is not None:
            updates |= {f"{name}_cosine_deployable": cos(fixed[:, sl], y[stim][:, sl]),
                        f"{name}_pairwise_deployable": pairwise_identification(fixed[:, sl], y[:, sl], stim)}
        out |= {k: per_image(v, stim, n) for k, v in updates.items()}
        for label, on in groups.items():
            if on.any():
                out |= {f"{label}/{k}": per_image(updates[k][on], stim[on], n) for k in (f"{name}_cosine_deployable", f"{name}_pairwise_deployable")}
    return out


def summarize(detail: Mapping[str, torch.Tensor]) -> dict[str, dict[str, float]]:
    out = {}
    for k, v in detail.items():
        v, everyone = v[~v.isnan()], len(v)
        finite(k, v)
        out[k] = {"mean": float(v.mean()), "se": float(v.std() / len(v) ** 0.5) if len(v) > 1 else float("nan"), "images": len(v), "images_without_updates": everyone - len(v)}
    return out


def paired(a: Mapping[str, torch.Tensor], b: Mapping[str, torch.Tensor]) -> dict[str, dict[str, float]]:
    """`a - b` with an image-clustered bootstrap interval, over images that have both values."""
    out = {}
    for k in a.keys() & b.keys():
        both = torch.isfinite(a[k]) & torch.isfinite(b[k])
        if both.sum() >= 10:
            r = stimulus_clustered_paired_bootstrap_ci(*(v[k][both].double().cpu().numpy()[None] for v in (a, b)))
            out[k] = {"difference": r["mean"], "low": r["ci_low"], "high": r["ci_high"], "images": r["n_stimuli"]}
    return dict(sorted(out.items()))
