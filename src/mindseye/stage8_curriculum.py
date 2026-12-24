"""Stage 8.2 — continuous training streams: whole segments in parallel lanes, state carried across chunks.

A segment is an uninterrupted `Sequence8`. A lane plays segments one after another; the state is cleared only where a new
segment starts. Chunks cut the lanes every `chunk_ms` for truncated backpropagation, which does not touch the state.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, fields, replace
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from mindseye.stage7_12_retention import ROLE, Events
from mindseye.stage8_inmortal import MODES, Inmortal, State, Update, draw_noise, keyed_noise
from mindseye.stage8_stream import DECIMATION, WINDOW, Recordings, Sequence8, Span, TargetRule, collate, make_sequences

PHASE_STEP = 25  # ms between the grid offsets of successive epochs
FUTURE = 100  # ms of EEG after the window end that a forecast may be trained on


@dataclass(frozen=True)
class StreamConfig:
    stride: int = 100
    slow_stride: int = 250
    slow_fraction: float = 0.2
    lanes: int = 4
    chunk_ms: int = 2000
    seed: int = 20261222

    def __post_init__(self) -> None:
        if self.chunk_ms % self.slow_stride or self.chunk_ms % self.stride or self.stride % DECIMATION or self.slow_stride % DECIMATION:
            raise ValueError("chunks must hold whole updates of both cadences on the 200 Hz grid")
        if self.stride < FUTURE:
            raise ValueError("a forecast may not reach beyond the next window, which is all that is known to be clean")

    @property
    def phases(self) -> range:
        return range(0, self.stride, PHASE_STEP)


def _unit(*key: Any) -> float:
    """Stable number in [0, 1) for a key."""
    return int.from_bytes(hashlib.sha256("|".join(map(str, key)).encode()).digest()[:8], "little") / 2**64


def segments(data: Recordings, name: str, spans: Sequence[Span], roles: Sequence[str], rule: TargetRule, cfg: StreamConfig,
             epoch: int | None) -> list[Sequence8]:
    """Whole segments. Training epochs rotate the grid phase and slow some segments down; `epoch=None` is the fixed evaluation grid."""
    out = []
    for s in spans:
        shift, stride = 0, cfg.stride
        if epoch is not None:
            slack = (s.stop - s.start - WINDOW) // DECIMATION * DECIMATION
            first = int(len(cfg.phases) * _unit(cfg.seed, name, s.rec))
            shift = min(cfg.phases[(first + epoch) % len(cfg.phases)], slack)
            if _unit(cfg.seed, name, s.rec, s.start, epoch) < cfg.slow_fraction:
                stride = cfg.slow_stride
        out += make_sequences(data, [s], roles, length=None, rule=rule, offset=shift, stride=stride)
    return out


@dataclass(frozen=True)
class Piece:
    """Updates `[first, stop)` of one segment inside a chunk."""

    segment: int
    first: int
    stop: int


def lanes(segs: Sequence[Sequence8], cfg: StreamConfig, rng: np.random.Generator | None = None) -> list[list[list[Piece]]]:
    """`chunks[k][lane]` = pieces in order. Every update appears once; a segment stays in one lane and in consecutive chunks."""
    order = np.arange(len(segs)) if rng is None else rng.permutation(len(segs))
    clock, plan = [0] * cfg.lanes, [[[]] for _ in range(cfg.lanes)]
    for i in order.tolist():
        lane = int(np.argmin(clock))
        first, stride = 0, segs[i].stride
        while first < len(segs[i]):
            room = (cfg.chunk_ms - clock[lane] % cfg.chunk_ms) // stride
            if room == 0:  # half a slow update left at the end of a chunk
                clock[lane] += cfg.chunk_ms - clock[lane] % cfg.chunk_ms
                plan[lane].append([])
                continue
            n = min(room, len(segs[i]) - first)
            plan[lane][-1].append(Piece(i, first, first + n))
            clock[lane] += n * stride
            first += n
            if clock[lane] % cfg.chunk_ms == 0:
                plan[lane].append([])
    length = max(len(p) for p in plan)
    chunks = [[p[k] if k < len(p) else [] for p in plan] for k in range(length)]
    return [c for c in chunks if any(c)]


def chunk_batch(chunk: Sequence[Sequence[Piece]], segs: Sequence[Sequence8], data: Mapping[int, Recordings]) -> dict[str, np.ndarray]:
    """Arrays `[lane, step, ...]`. `reset` marks the first update of a segment; `future` is the EEG right after the window."""
    n = FUTURE // DECIMATION
    b, t = len(chunk), max(sum(p.stop - p.first for p in lane) for lane in chunk)
    out = {
        "eeg": np.zeros((b, t, 63, WINDOW // DECIMATION), np.float32), "future": np.zeros((b, t, 63, n), np.float32),
        **{k: np.zeros((b, t), bool) for k in ("alive", "reset", "supervised", "future_valid")}, "age": np.zeros((b, t), np.float32),
        **{k: np.full((b, t), -1) for k in ("image", "presentation", "end", "subject", "rec", "elapsed")},
    }
    for i, lane in enumerate(chunk):
        at = 0
        for p in lane:
            q, k = segs[p.segment], slice(p.first, p.stop)
            part = replace(q, start=q.start + q.stride * p.first, **{f: getattr(q, f)[k] for f in ("image", "row", "supervised", "age")})
            one, to = collate([part], data), slice(at, at + len(part))
            for name in ("eeg", "alive", "supervised", "image", "presentation", "age", "end"):
                out[name][i, to] = one[name][0]
            out["subject"][i, to], out["rec"][i, to], out["elapsed"][i, to] = q.subject, q.rec, q.stride
            out["reset"][i, at] = p.first == 0
            inside = np.arange(p.first, p.stop) + 1 < len(q)  # the next window of the same clean segment contains these samples
            out["future_valid"][i, to] = inside
            x = data[q.subject].signals[q.rec]
            for j, end in enumerate(one["end"][0] // DECIMATION):
                if inside[j]:
                    out["future"][i, at + j] = x[:, end : end + n]
            at += len(part)
    return out


def detached(state: State) -> State:
    return State(*(getattr(state, f.name).detach() for f in fields(State)))


def stream_rollout(model: Inmortal, tokens: torch.Tensor, batch: Mapping[str, torch.Tensor], state: State | None, *, image: Any,
                   generator: torch.Generator | None = None, keys: torch.Tensor | None = None) -> tuple[list[tuple[torch.Tensor, Update]], State]:
    """Run one chunk from the state of the previous one. Returns `(lanes, update)` per step and the detached state of every lane.

    Lanes without an update at a step keep their state. Noise comes from `generator`, or from one key per window.
    """
    dev, n = tokens.device, len(tokens)
    state, out = State.empty(n, dev, image is not None) if state is None else state, []
    for t in range(tokens.shape[1]):
        state = state.reset(batch["reset"][:, t])
        at = batch["alive"][:, t].nonzero()[:, 0]
        if len(at) == 0:
            continue
        noise = (draw_noise(len(at), dev, generator, image=image is not None) if keys is None
                 else keyed_noise(keys[at.cpu(), t].tolist(), dev, image=image is not None))
        up = model.step(tokens[at, t], batch["eeg"][at, t], state.select(at), use=MODES["inmortal"].masks(len(at), dev), image=image, noise=noise)
        out.append((at, up))
        state = State(*(getattr(state, f.name).index_copy(0, at, getattr(up.state, f.name).to(getattr(state, f.name).dtype)) for f in fields(State)))
    return out, detached(state)


# ---------------------------------------------------------------------------
# Metadata: what a split policy leaves
# ---------------------------------------------------------------------------


def outer_split(ev: Events, sessions: int = 4) -> dict[str, list[int]]:
    """Complete recordings per session: training, development, confirmation; every other session in reverse order."""
    recs = np.unique(ev.rec)
    if len(recs) % sessions:
        raise ValueError(f"{len(recs)} recordings do not form {sessions} equal sessions")
    out: dict[str, list[int]] = {"train": [], "development": [], "confirmation": []}
    for k, own in enumerate(recs.reshape(sessions, -1).tolist()):
        n = max(1, round(0.125 * len(own)))
        own = own[::-1] if k % 2 else own
        out["train"] += own[: -2 * n]
        out["development"] += own[-2 * n : -n]
        out["confirmation"] += own[-n:]
    return {k: sorted(v) for k, v in out.items()}


def relaxed_roles(ev: Events, held_images: np.ndarray) -> Events:
    """Simulation only: all images outside `held_images` become trainable, except sealed ones and catch stimuli."""
    role = np.where(np.isin(ev.role, [ROLE["sealed"], ROLE["catch"]]), ev.role, ROLE["train_fit"])
    return replace(ev, role=np.where(np.isin(ev.image, held_images) & (role == ROLE["train_fit"]), ROLE["dev_select"], role))


def stream_report(ev: Events, spans: Sequence[Span], roles: Sequence[str], rule: TargetRule, pauses: int) -> dict[str, Any]:
    """Amount and continuity of a set of spans at both cadences. `pauses` = number of spans without any protection."""
    seconds = np.array([(s.stop - s.start) / 1000 for s in spans])
    rows, codes = {int(ev.rec[r[0]]): r for r in ev.recordings()}, [ROLE[r] for r in roles]
    out: dict[str, Any] = {
        "segments": len(spans), "minutes": float(seconds.sum() / 60), "median_segment_s": float(np.median(seconds)) if len(spans) else 0.0,
        "longest_segment_s": float(seconds.max(initial=0)),
        "minutes_in_segments_of_at_least_s": {str(k): float(seconds[seconds >= k].sum() / 60) for k in (0.5, 1, 2, 4, 8, 16)},
        "resets_per_minute": {"start_or_pause": float(pauses / max(seconds.sum() / 60, 1e-9)),
                              "protected_image": float((len(spans) - pauses) / max(seconds.sum() / 60, 1e-9))},
    }
    for name, stride, offset in (("100", 100, 0), ("125", 125, 0), ("250", 250, 0), ("250_offset_125", 250, 125)):
        updates, shown = 0, []
        for s in spans:
            ends = s.start + offset + WINDOW + stride * np.arange(s.updates(offset, stride))
            k, ok = rule.assign(ev.onset[rows[s.rec]], ends)
            row = rows[s.rec][k]
            shown.append(row[ok & np.isin(ev.role[row], codes)])
            updates += len(ends)
        row = np.concatenate(shown) if shown else np.zeros(0, int)
        out[f"stride_{name}"] = {"updates": updates, "supervised": len(row), "presentations": len(np.unique(row)), "images": len(np.unique(ev.image[row]))}
    return out
