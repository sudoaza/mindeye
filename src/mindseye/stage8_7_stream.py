"""Stage 8.7 — legal intervals of a recording, their division between fit and validation, and the 100 ms clock of a recording.

Source samples are milliseconds. Intervals are half-open `[start, stop)`. A window that ends at `t` holds `[t - 500, t)`; a state holds everything
since its last reset, so two roles may never share a span, not only never a window.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from mindseye.cache import digest
from mindseye.stage8_spatial import nearest_event, recording_ticks
from mindseye.stage8_stream import DECIMATION, WINDOW, Span

TICK = 100
KEYS = ("subject", "rec", "onset", "image")
Interval = tuple[int, int]


# ---------------------------------------------------------------------------
# Intervals
# ---------------------------------------------------------------------------


def union(parts: Iterable[Interval]) -> list[Interval]:
    """Sorted and merged, widened to whole 5 ms samples."""
    out: list[Interval] = []
    for a, b in sorted((int(a) // DECIMATION * DECIMATION, -(-int(b) // DECIMATION) * DECIMATION) for a, b in parts if b > a):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def minus(parts: Sequence[Interval], cut: Sequence[Interval]) -> list[Interval]:
    """What is left of the merged intervals `parts` without the merged intervals `cut`."""
    out, j = [], 0
    for a, b in parts:
        while j < len(cut) and cut[j][1] <= a:
            j += 1
        k = j
        while k < len(cut) and cut[k][0] < b:
            if cut[k][0] > a:
                out.append((a, cut[k][0]))
            a = max(a, cut[k][1])
            k += 1
        if a < b:
            out.append((a, b))
    return out


def common(a: Sequence[Interval], b: Sequence[Interval]) -> int:
    """Shared samples of two merged lists."""
    length = lambda v: sum(y - x for x, y in v)  # noqa: E731
    return length(a) - length(minus(a, b))


def divide(length: int, valid_from: int, forbidden: Iterable[Interval], held: Mapping[str, Iterable[Interval]], trained: Iterable[Interval] = ()) -> dict[str, list[Interval]]:
    """Whole intervals of one recording for every role in `held`, and the rest as `fit`. Forbidden samples belong to nobody; an earlier role wins over a later one,
    and all of them over fit. `trained` are windows on which a parent was trained: no held state may contain any of their samples, also not as history."""
    outside, seen = union(forbidden), union(trained)
    left, parts = minus([(valid_from, length // DECIMATION * DECIMATION)], outside), {}
    for name, wanted in held.items():
        rest = minus(left, union(wanted))
        parts[name], left = minus(minus(left, rest), seen), rest
    parts["fit"] = left
    names = list(parts)
    if any(common(parts[a], parts[b]) for k, a in enumerate(names) for b in names[k + 1 :]) or any(common(v, outside) for v in parts.values()) or any(common(parts[k], seen) for k in held):
        raise ValueError("roles share samples of a recording")
    return parts


# ---------------------------------------------------------------------------
# The clock
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Ticks:
    """All updates of one recording at one phase, in order. `prior` counts the valid updates since the last reset; 0 means a cold start."""

    end: np.ndarray
    span: np.ndarray
    prior: np.ndarray
    fresh: np.ndarray  # source samples that no earlier window of the same state has seen
    rejected: int  # windows inside legal intervals that failed the quality check

    def __len__(self) -> int:
        return len(self.end)


def quality(signal: np.ndarray, phase: int, clamp: float = 20.0) -> np.ndarray:
    """The checks of `window_quality` for every window that ends on `phase`, computed once per 100 ms block. Entry k starts at `phase + 100 k`."""
    if phase % DECIMATION or not 0 <= phase < TICK:
        raise ValueError(f"phase {phase} is not on the 5 ms grid")
    n, size = WINDOW // TICK, TICK // DECIMATION
    x = signal[:, phase // DECIMATION :].astype(np.float32)
    x = x[:, : x.shape[1] // size * size].reshape(len(x), -1, size)
    if x.shape[1] < n:
        return np.zeros(0, bool)
    roll = lambda v: np.lib.stride_tricks.sliding_window_view(v, n, axis=1)  # noqa: E731
    clipped = roll((np.abs(x) >= clamp).sum(2)).sum(2) < 0.5 * WINDOW / DECIMATION
    moving = roll(x.max(2)).max(2) > roll(x.min(2)).min(2)
    return (roll(np.isfinite(x).all(2)).all(2) & moving & clipped).all(0)


def ticks(parts: Sequence[Interval], good: np.ndarray, phase: int) -> Ticks:
    """Updates every 100 ms of recording time; `good` is the `quality` of this phase. The state restarts at a new interval and after a rejected window, never at an image."""
    end, span, prior, rejected = [], [], [], 0
    for k, (a, b) in enumerate(parts):
        start = recording_ticks([Span(0, a, b)], phase, TICK)
        ok = good[(start - phase) // TICK]
        rejected += int((~ok).sum())
        run = np.arange(len(ok)) - np.maximum.accumulate(np.where(ok, -1, np.arange(len(ok)))) - 1 if len(ok) else np.zeros(0, int)
        end.append(start[ok] + WINDOW), span.append(np.full(int(ok.sum()), k)), prior.append(run[ok])
    cat = lambda v: np.concatenate(v).astype(int) if v else np.zeros(0, int)  # noqa: E731
    count = cat(prior)
    return Ticks(cat(end), cat(span), count, np.where(count == 0, WINDOW, TICK), rejected)


def label(t: Ticks, onset: np.ndarray, wanted: np.ndarray, center: int, reach: int) -> np.ndarray:
    """Event for every update: the onset nearest to `end - center`, the earlier one in a tie, or -1. Never an input of the model."""
    k = nearest_event(onset, t.end, center, reach)
    return np.where((k >= 0) & wanted[k], k, -1)


def lengths(t: Ticks) -> np.ndarray:
    """Updates of every uninterrupted state."""
    return np.diff(np.append(np.flatnonzero(t.prior == 0), len(t)))


# ---------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------


def row_digest(rows: Mapping[str, np.ndarray]) -> str:
    """Of the presentations as a set: independent of the order in which participants were added."""
    return digest(sorted(zip(*(np.asarray(rows[k]).tolist() for k in KEYS))))


def merged(rows: Mapping[str, np.ndarray], more: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Two sets of presentations. Adding a presentation twice is an error."""
    out = {k: np.concatenate([rows[k], more[k]]) for k in KEYS}
    seen = set(zip(*(out[k].tolist() for k in KEYS)))
    if len(seen) != len(out["image"]):
        raise ValueError(f"{len(out['image']) - len(seen)} presentations were added twice")
    return out


def partition(shown: Mapping[tuple[str, int], Sequence[Any]], role_of: Mapping[int, str], precedence: Sequence[str]) -> dict[Any, str]:
    """One role for every image over all participants: the first role in `precedence` of any run that shows it."""
    rank, out = {r: k for k, r in enumerate(precedence)}, {}
    for (_, run), images in shown.items():
        for i in images:
            out[i] = min(out.get(i, role_of[run]), role_of[run], key=rank.__getitem__)
    return out


__all__ = ["KEYS", "TICK", "Ticks", "common", "divide", "label", "lengths", "merged", "minus", "partition", "quality", "row_digest", "ticks", "union"]
