"""Stage 8.0 INMORTAL — chronological EEG streams: isolation, causal preprocessing, variable-length sequences.

Times are source samples (1000 Hz) unless a name ends in `_200`. An update sees the window `[t - 500 ms, t)`.
A state is only ever carried inside one segment, and no window of a training segment contains a sample of any
reserved 0-500 ms response, so the recurrent history is as clean as the current window.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

from mindseye.stage7_12_retention import EVAL_ROLES, ROLE, TRAINABLE, Events

SOURCE_HZ = 1000
UBM_HZ = 200
DECIMATION = SOURCE_HZ // UBM_HZ
WINDOW = 500
STRIDE = 250
RESPONSE = 500  # samples after an onset that count as its response
EVAL_PROTECTED = ("dev_calib", "dev_eval_unsealed", "sealed")  # never inside a development stream


@dataclass(frozen=True)
class TargetRule:
    """Which presentation a window `[t - 500, t)` describes. The only place where target timing is decided.

    With `center`, the onset nearest to `t - center`; without it, the newest onset at least `min_age` old.
    The pretrained readout was fitted on windows that start at the onset, hence an age of 500 ms.
    """

    min_age: int
    max_age: int
    center: int | None = None
    run_gap: int = 1000  # a longer pause between onsets ends the image run and resets the state

    def assign(self, onsets: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Index into the sorted `onsets` for every window end, and whether its age is allowed."""
        k = np.searchsorted(onsets, ends - (self.min_age if self.center is None else self.center), "right") - 1
        if self.center is not None:
            older, newer = np.maximum(k, 0), np.minimum(k + 1, len(onsets) - 1)
            off = lambda i: np.abs(ends - onsets[i] - self.center)  # noqa: E731
            k = np.where((k < 0) | (off(newer) < off(older)), newer, older)
        age = ends - onsets[np.maximum(k, 0)]
        return np.maximum(k, 0), (k >= 0) & (age >= self.min_age) & (age <= self.max_age)


NEAREST_500 = TargetRule(375, 625, center=500)
MIN_AGE_500 = TargetRule(500, 750)  # Stage 8.0 comparison rule


# ---------------------------------------------------------------------------
# Isolation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Span:
    """Contiguous source samples `[start, stop)` of one recording that updates may read."""

    rec: int
    start: int
    stop: int

    def updates(self, offset: int = 0, stride: int = STRIDE) -> int:
        return max(0, (self.stop - self.start - offset - WINDOW) // stride + 1)


def clean_spans(ev: Events, protected: Sequence[str], recordings: Sequence[int], valid_from: int = 0,
                rule: TargetRule = NEAREST_500) -> list[Span]:
    """Maximal spans inside image runs that share no sample with a protected response."""
    if ev.sfreq != SOURCE_HZ:
        raise ValueError(f"expected {SOURCE_HZ} Hz events, got {ev.sfreq}")
    codes, out = [ROLE[r] for r in protected], []
    for rows in ev.recordings():
        rec, n, on = int(ev.rec[rows[0]]), int(ev.n_samples[rows[0]]), ev.onset[rows]
        if rec not in recordings:
            continue
        held = on[np.isin(ev.role[rows], codes)]
        cuts = np.flatnonzero(np.diff(on) > rule.run_gap) + 1
        for run in np.split(on, cuts):
            lo = max(int(run[0]) + rule.min_age - WINDOW, valid_from, 0)
            hi = min(int(run[-1]) + rule.max_age, n)
            for h in held[(held + RESPONSE > lo) & (held < hi)]:
                if h > lo:
                    out.append(Span(rec, lo, int(h)))
                lo = max(lo, int(h) + RESPONSE)
            if hi > lo:
                out.append(Span(rec, lo, hi))
    aligned = (Span(s.rec, -(-s.start // DECIMATION) * DECIMATION, s.stop) for s in out)
    return [s for s in aligned if s.updates()]


def targets(ev: Events, rows: np.ndarray, ends: np.ndarray, roles: Sequence[str], rule: TargetRule = NEAREST_500) -> tuple[np.ndarray, np.ndarray]:
    """Event row of the target of every window end, and whether it may be supervised."""
    k, ok = rule.assign(ev.onset[rows], ends)
    return rows[k], ok & np.isin(ev.role[rows[k]], [ROLE[r] for r in roles])


def eval_recordings(ev: Events, n_sessions: int = 4, sessions: Sequence[int] = (1, 3), position: int = 2) -> list[int]:
    """Whole recordings kept for development streams: the third run of the second and fourth sessions."""
    recs = np.unique(ev.rec)
    if len(recs) % n_sessions:
        raise ValueError(f"{len(recs)} recordings do not form {n_sessions} equal sessions")
    per = len(recs) // n_sessions
    return [int(recs[s * per + position]) for s in sessions]


def exposure(ev: Events, spans: Sequence[Span], roles: Sequence[str] = EVAL_ROLES) -> int:
    """Source samples of `roles` responses that lie inside `spans`."""
    total = 0
    for rows in ev.recordings():
        rec, n = int(ev.rec[rows[0]]), int(ev.n_samples[rows[0]])
        held = np.zeros(n, bool)
        for o in ev.onset[rows][np.isin(ev.role[rows], [ROLE[r] for r in roles])]:
            held[o : o + RESPONSE] = True
        total += sum(int(held[s.start : s.stop].sum()) for s in spans if s.rec == rec)
    return total


def span_report(ev: Events, spans: Sequence[Span], roles: Sequence[str], n_images: int) -> tuple[dict[str, Any], np.ndarray]:
    """Sequence counts at grid offset 0, and supervised updates per image."""
    lengths = np.array([s.updates() for s in spans], int)
    per_image, by_role, supervised, after_warmup = np.zeros(n_images, np.int64), np.zeros(len(ROLE), np.int64), 0, 0
    by_rec = {int(ev.rec[r[0]]): r for r in ev.recordings()}
    for s in spans:
        ends = s.start + WINDOW + STRIDE * np.arange(s.updates())
        row, ok = targets(ev, by_rec[s.rec], ends, roles)
        supervised += int(ok.sum())
        after_warmup += int(ok[2:].sum())
        per_image += np.bincount(ev.image[row[ok]], minlength=n_images)
        by_role += np.bincount(ev.role[row[ok]], minlength=len(ROLE))
    return {
        "segments": len(spans), "updates": int(lengths.sum()), "supervised_updates": supervised,
        "supervised_updates_after_two": after_warmup, "supervised_by_role": {r: int(by_role[ROLE[r]]) for r in roles},
        "segments_with_at_least": {str(k): int((lengths >= k).sum()) for k in (1, 2, 3, 4, 6, 8, 12, 16)},
        "updates_in_segments_of_at_least": {str(k): int(lengths[lengths >= k].sum()) for k in (1, 2, 3, 4, 6, 8, 12, 16)},
        "longest": int(lengths.max(initial=0)), "images": int((per_image > 0).sum()),
        "reserved_samples_inside": exposure(ev, spans, [r for r in EVAL_ROLES if r not in roles]),
    }, per_image


# ---------------------------------------------------------------------------
# Causal preprocessing
# ---------------------------------------------------------------------------


class CausalPreprocessor:
    """Notch, band-pass, decimation to 200 Hz and robust scaling that only use past samples.

    Output does not depend on how the input is cut into chunks. Median and IQR come from the previous
    `history_s` seconds and change once per second; output is invalid until `min_history_s` has passed.
    """

    def __init__(
        self, n_channels: int, *, band_hz: tuple[float, float], notch_hz: Sequence[float], clamp: float,
        history_s: int = 60, min_history_s: int = 10,
    ) -> None:
        from scipy import signal

        freqs = sorted({float(f) for b in notch_hz for f in np.arange(b, 201, b)})
        notches = [signal.tf2sos(*signal.iirnotch(f, 30.0, fs=SOURCE_HZ)) for f in freqs]
        self.sos = np.concatenate([
            signal.butter(2, band_hz[0], "highpass", fs=SOURCE_HZ, output="sos"), *notches,
            signal.butter(8, band_hz[1], "lowpass", fs=SOURCE_HZ, output="sos"),
        ])
        self.n_channels, self.clamp = n_channels, float(clamp)
        self.valid_from = min_history_s * SOURCE_HZ
        self._history = np.zeros((history_s, UBM_HZ // 4, n_channels), np.float32)  # every 4th output sample
        self._block = np.zeros((UBM_HZ // 4, n_channels), np.float32)
        self._zi: np.ndarray | None = None
        self._n_in = self._n_out = 0
        self._center, self._scale = np.zeros(n_channels), np.ones(n_channels)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """`[C, n]` at 1000 Hz -> `[C, m]` at 200 Hz, float32."""
        from scipy import signal

        if x.ndim != 2 or x.shape[0] != self.n_channels:
            raise ValueError(f"expected [{self.n_channels}, n], got {x.shape}")
        if x.shape[1] == 0:
            return np.zeros((self.n_channels, 0), np.float32)
        if self._zi is None:
            self._zi = signal.sosfilt_zi(self.sos)[:, None, :] * x[None, :, :1]
        y, self._zi = signal.sosfilt(self.sos, x, axis=1, zi=self._zi)
        y = y[:, -self._n_in % DECIMATION :: DECIMATION]
        self._n_in += x.shape[1]
        out, i = np.empty(y.shape, np.float32), 0
        while i < y.shape[1]:
            at = self._n_out % UBM_HZ
            j = min(i + UBM_HZ - at, y.shape[1])
            out[:, i:j] = np.clip((y[:, i:j] - self._center[:, None]) / self._scale[:, None], -self.clamp, self.clamp)
            pick = np.arange(i + (-at) % 4, j, 4)
            self._block[(at + pick - i) // 4] = y[:, pick].T * 1e6  # volts to microvolts keeps float32 exact
            self._n_out += j - i
            if self._n_out % UBM_HZ == 0:
                self._update_scale()
            i = j
        return out

    def _update_scale(self) -> None:
        second = self._n_out // UBM_HZ
        self._history[(second - 1) % len(self._history)] = self._block
        past = self._history[: min(second, len(self._history))].reshape(-1, self.n_channels)
        q25, q50, q75 = np.percentile(past, (25, 50, 75), axis=0)
        self._center, self._scale = q50 / 1e6, np.maximum(q75 - q25, 1e-6) / 1e6

    def memory(self, seconds: int = 60) -> dict[str, float]:
        """Share of the filter's impulse-response energy that arrives later than each delay."""
        from scipy import signal

        x = np.zeros(seconds * SOURCE_HZ)
        x[0] = 1.0
        e = signal.sosfilt(self.sos, x) ** 2
        return {str(ms): float(e[ms:].sum() / e.sum()) for ms in (10, 20, 50, 100, 250, 500, 1000, 5000)}


def recording_wide(x: np.ndarray, pre: CausalPreprocessor, *, zero_phase: bool) -> np.ndarray:
    """The filters of `pre` with one median and IQR per channel over the whole recording, as in the original pipeline.

    Offline comparison only. `zero_phase` runs the filters forwards and backwards, which removes their delay.
    """
    from scipy import signal

    if zero_phase:
        y = signal.sosfiltfilt(pre.sos, x, axis=1)
    else:
        y = signal.sosfilt(pre.sos, x, axis=1, zi=signal.sosfilt_zi(pre.sos)[:, None, :] * x[None, :, :1])[0]
    y = y[:, ::DECIMATION]
    q25, q50, q75 = np.percentile(y, (25, 50, 75), axis=1, keepdims=True)
    return np.clip((y - q50) / (q75 - q25), -pre.clamp, pre.clamp).astype(np.float32)


# ---------------------------------------------------------------------------
# Sequences
# ---------------------------------------------------------------------------


@dataclass
class Recordings:
    """Compact 200 Hz signals of one subject and everything needed to label them."""

    subject: int
    events: Events
    signals: Mapping[int, np.ndarray]  # recording -> [63, T], float16
    rows: dict[int, np.ndarray] = field(init=False)

    def __post_init__(self) -> None:
        self.rows = {int(self.events.rec[r[0]]): r for r in self.events.recordings()}


@dataclass(frozen=True)
class Sequence8:
    """Up to `length` consecutive updates of one segment; the state starts empty at the first one."""

    subject: int
    rec: int
    start: int  # first sample of the first window
    image: np.ndarray  # target image per update, -1 when there is none
    row: np.ndarray  # event row of the target
    supervised: np.ndarray
    age: np.ndarray  # milliseconds between target onset and window end
    stride: int = STRIDE

    def __len__(self) -> int:
        return len(self.image)


def make_sequences(
    data: Recordings, spans: Sequence[Span], roles: Sequence[str], *, length: int | None, rng: np.random.Generator | None = None,
    rule: TargetRule = NEAREST_500, offset: int = 0, stride: int = STRIDE,
) -> list[Sequence8]:
    """Cut spans into sequences. `rng` draws a random 5 ms grid offset per span; without it all start at `offset`."""
    out, ev = [], data.events
    for s in spans:
        slack = min(stride - DECIMATION, s.stop - s.start - WINDOW)
        shift = offset if rng is None else DECIMATION * int(rng.integers(0, slack // DECIMATION + 1))
        n = s.updates(shift, stride)
        starts = s.start + shift + stride * np.arange(n)
        good = window_quality(data.signals[s.rec], starts)
        row, ok = targets(ev, data.rows[s.rec], starts + WINDOW, roles, rule)
        breaks = np.flatnonzero(~good)
        for part in np.split(np.arange(n), np.unique(np.concatenate([breaks, breaks + 1]))):
            part = part[good[part]]
            for i in range(0, len(part), length or max(len(part), 1)):
                k = part[i : i + (length or len(part))]
                if ok[k].any():
                    out.append(Sequence8(data.subject, s.rec, int(starts[k[0]]), np.where(ok[k], ev.image[row[k]], -1),
                                         row[k], ok[k], starts[k] + WINDOW - ev.onset[row[k]], stride))
    return out


def window_quality(signal: np.ndarray, starts: np.ndarray, clamp: float = 20.0) -> np.ndarray:
    """Same checks as the original cache: finite, no flat channel, no channel clamped for half of the window."""
    n = WINDOW // DECIMATION
    ok = np.zeros(len(starts), bool)
    for k, a in enumerate(starts // DECIMATION):
        w = signal[:, a : a + n].astype(np.float32)
        ok[k] = (w.shape[1] == n and np.isfinite(w).all() and (w.max(1) > w.min(1)).all()
                 and ((np.abs(w) >= clamp).mean(1) < 0.5).all())
    return ok


def collate(seqs: Sequence[Sequence8], data: Mapping[int, Recordings]) -> dict[str, np.ndarray]:
    """Padded batch `[B, T, ...]`; `alive` marks real updates."""
    b, t, n = len(seqs), max(map(len, seqs)), WINDOW // DECIMATION
    out = {
        "eeg": np.zeros((b, t, 63, n), np.float32), "alive": np.zeros((b, t), bool), "supervised": np.zeros((b, t), bool),
        "image": np.full((b, t), -1), "presentation": np.full((b, t), -1), "age": np.zeros((b, t), np.float32),
        "subject": np.array([q.subject for q in seqs]), "end": np.full((b, t), -1), "rec": np.array([q.rec for q in seqs]),
    }
    for i, q in enumerate(seqs):
        k = len(q)
        x, a = data[q.subject].signals[q.rec], q.start // DECIMATION
        for j in range(k):
            out["eeg"][i, j] = x[:, a + j * q.stride // DECIMATION :][:, :n]
        out["alive"][i, :k], out["supervised"][i, :k], out["image"][i, :k], out["age"][i, :k] = True, q.supervised, q.image, q.age
        out["end"][i, :k] = q.start + WINDOW + q.stride * np.arange(k)
        out["presentation"][i, :k] = q.subject * 1_000_000 + q.row
    return out


def batches(seqs: Sequence[Sequence8], updates: int, rng: np.random.Generator | None = None) -> Iterator[list[int]]:
    """Batches of about `updates` padded updates; similar lengths stay together so that little is padding."""
    order = np.arange(len(seqs)) if rng is None else rng.permutation(len(seqs))
    order = order[np.argsort([-len(seqs[i]) for i in order], kind="stable")]
    groups, i = [], 0
    while i < len(order):
        n = max(1, updates // len(seqs[order[i]]))
        groups.append(order[i : i + n].tolist())
        i += n
    if rng is not None:
        groups = [groups[k] for k in rng.permutation(len(groups))]
    yield from groups


__all__ = [
    "CausalPreprocessor", "EVAL_PROTECTED", "MIN_AGE_500", "NEAREST_500", "Recordings", "Sequence8", "Span", "TRAINABLE", "TargetRule", "batches", "clean_spans", "collate",
    "eval_recordings", "exposure", "make_sequences", "recording_wide", "span_report", "targets", "window_quality",
]
