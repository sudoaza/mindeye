"""Stage 8.7 — training on whole streams: which update comes when, how the EEG is disturbed, what is saved, and what every checkpoint has seen.

`stage8_7_train.py` holds the losses and lanes. It stays as it was when N was trained, because the checkpoints of N name its digest.
"""

from __future__ import annotations

import random
from collections import OrderedDict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import butter, sosfiltfilt
from torch import nn

import mindseye.stage8_6_training as schedules
from mindseye.cache import atomic_path, digest, sha256_file
from mindseye.stage8_7_model import CLIPPED
from mindseye.stage8_7_train import lanes, presentation_weights

STREAM_GROUPS = ("raw_confidence", "u", "d", "edges")
schedules.PLATEAU.update({k: ("global", 0.002, 3) for k in STREAM_GROUPS})  # groups of the stream follow identification, not J
MILD, HARD = 0, 1
OPERATIONS = ("noise", "channels", "artifact")


# ---------------------------------------------------------------------------
# Which updates, in which order
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Chunk:
    """`rows [T, L]` updates of one data set in lanes, -1 where a lane has ended. All valid updates are there, with a target or without."""

    data: str
    rows: np.ndarray
    weight: np.ndarray  # [T, L]; 0 without a target
    expected: float  # weight that a step of this pass holds on average
    first: bool  # of the pass: every state starts empty


def epoch(table: Mapping[str, np.ndarray], use: np.ndarray, name: str, turn: int, seed: int, size: tuple[int, int], phases: Sequence[int], *, per_image: bool) -> list[Chunk]:
    """One pass over the recordings of `use`, each at one phase, in lanes. `per_image` counts an image once and not every presentation of it; participants count alike.

    `place` has one value per recording and phase, `recording` one per recording and `phase` its phase."""
    rng = np.random.default_rng([seed, 95, turn])
    kinds = np.unique(table["recording"][use])
    order = {int(k): np.random.default_rng([seed, 96, int(k)]).permutation(list(phases)) for k in kinds}
    want = np.array([order[int(k)][turn % len(phases)] for k in kinds])
    rows = use[table["phase"][use] == want[np.searchsorted(kinds, table["recording"][use])]]
    rows = rows[np.lexsort((table["end"][rows], table["recording"][rows]))]
    parts = np.split(rows, np.flatnonzero(np.diff(table["recording"][rows])) + 1)
    weight = np.zeros(len(table["end"]))
    weight[rows] = task_weights(table, rows, per_image)
    chunks = lanes(parts, *size, rng)
    values = np.where(chunks >= 0, weight[np.maximum(chunks, 0)], 0.0)
    return [Chunk(name, c, v, float(values.sum() / len(chunks)), k == 0) for k, (c, v) in enumerate(zip(chunks, values))]


def task_weights(table: Mapping[str, np.ndarray], rows: np.ndarray, per_image: bool) -> np.ndarray:
    """One weight per update of a pass: a presentation counts once (with `per_image` an image), participants count alike, and an update without a target nothing."""
    on = table["scored"][rows]
    w = presentation_weights(np.where(on, table["presentation"][rows], -1))
    if per_image:
        w = np.where(on, w / np.maximum(_presentations(table["image"][rows], table["presentation"][rows], on), 1), 0.0)
    people, who = np.unique(table["person"][rows], return_inverse=True)
    total = np.bincount(who, w, len(people))
    return w * np.divide(total.sum() / len(people), total, out=np.zeros(len(people)), where=total > 0)[who]


def _presentations(image: np.ndarray, presentation: np.ndarray, on: np.ndarray) -> np.ndarray:
    """How often the image of every update is shown in the same pass."""
    pairs = np.unique(np.stack([image[on], presentation[on]]), axis=1)
    ids, n = np.unique(pairs[0], return_counts=True)
    return n[np.minimum(np.searchsorted(ids, image), len(ids) - 1)] if len(ids) else np.ones(len(image))


def alternate(a: Sequence[Chunk], more: Callable[[int], Sequence[Chunk]]) -> list[Chunk]:
    """The longer list once, one chunk of the other after each; the other is drawn again (`more(k)`) until it lasts."""
    other, k = [], 0
    while len(other) < len(a):
        other += more(k)
        k += 1
    return [c for pair in zip(a, other) for c in pair]


def schedule_digest(epochs: Sequence[Sequence[Chunk]]) -> str:
    return digest([[c.data, digest(c.rows.tolist()), digest(np.round(c.weight, 12).tolist()), round(c.expected, 12), c.first] for e in epochs for c in e])


# ---------------------------------------------------------------------------
# Disturbed EEG
# ---------------------------------------------------------------------------


class Disturbed:
    """Recordings with noise, lost channels or artifacts, made once per recording and pass, before any window is cut: windows that share samples share them exactly.

    Half of the uninterrupted spans stay as they are, 30% are mild and 20% hard; the first pass has no hard ones. `spans[key]` are `[start, stop)` in samples."""

    def __init__(self, signals: Callable[[Any], np.ndarray], spans: Mapping[Any, np.ndarray], measured: np.ndarray, seed: int, keep: int = 24) -> None:
        self.signals, self.spans, self.measured, self.seed, self.keep = signals, spans, measured, seed, keep
        self.names = {k: i for i, k in enumerate(sorted(spans, key=str))}
        self.cache: OrderedDict[Any, tuple[np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()

    def __call__(self, key: Any, turn: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """`(signal [C, T], lost [C, T], disturbed [T])`."""
        if (key, turn) not in self.cache:
            self.cache[key, turn] = self.make(key, turn)
            while len(self.cache) > self.keep:
                self.cache.popitem(last=False)
        self.cache.move_to_end((key, turn))
        return self.cache[key, turn]

    def make(self, key: Any, turn: int, family: str | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        original = self.signals(key)
        x = original.astype(np.float32, copy=True)
        lost, off = np.zeros(x.shape, bool), np.zeros(x.shape[1], bool)
        rng = np.random.default_rng([self.seed, 97, turn, self.names[key]])
        if family is None:
            # One vote per legal sample, independent of how many windows cover it.
            fit = np.zeros(x.shape[1], dtype=bool)
            for a, b in self.spans[key]:
                if not 0 <= a < b <= len(fit):
                    raise ValueError("invalid fit interval")
                fit[a:b] = True
            values = x[:, fit]
            if not values.size or not np.isfinite(values).all():
                raise ValueError("empty or nonfinite fit samples for augmentation")
            rms = np.sqrt(np.mean(np.square(values), axis=1, dtype=np.float64)).astype(np.float32)
            sd = values.std(axis=1, dtype=np.float64).astype(np.float32)
            del values
        for a, b in self.spans[key]:
            draw, kind = rng.random(), OPERATIONS[rng.integers(3)]
            level = None if draw < 0.5 else MILD if draw < 0.8 or turn == 0 else HARD
            if family is not None:
                gain = 1 + 0.5 * np.sin(np.linspace(0, 2 * np.pi * max(1, (b - a) / 2000), b - a) + rng.uniform(0, 2 * np.pi))  # a drift that training never shows
                x[:, a:b] *= gain.astype(np.float32)
                off[a:b] = True
            elif level is not None:
                scale = sd if kind == "artifact" else rms
                self._apply(x[:, a:b], lost[:, a:b], kind, level, scale, rng)
                # A burst usually occupies only a fraction of the selected span.
                off[a:b] = (lost[:, a:b] | (x[:, a:b] != original[:, a:b])).any(axis=0)
        return np.clip(x, -CLIPPED, CLIPPED), lost, off

    def _apply(self, x: np.ndarray, lost: np.ndarray, kind: str, level: int, scale: np.ndarray, rng: np.random.Generator) -> None:
        n = x.shape[1]
        if kind == "noise":  # 1 to 40 Hz at 20 or 10 dB, with a new amplitude every 100 ms and 20 ms from one to the next
            noise = sosfiltfilt(butter(2, (1, 40), "band", fs=200, output="sos"), rng.standard_normal((len(x), n + 200)), axis=1)[:, 100 : n + 100]
            steps = np.sqrt(3) * rng.random(n // 20 + 2)
            at = np.arange(n)
            k, part = at // 20, np.clip((at % 20 - 16) / 4, 0, 1)
            x += (noise / noise.std(1, keepdims=True) * scale[:, None] * 10 ** (-(20, 10)[level] / 20) * ((1 - part) * steps[k] + part * steps[k + 1])).astype(np.float32)
            return
        for start in range(0, n, 200):  # one event per second
            if kind == "channels":
                size, who = int(rng.integers(20, 61)), rng.choice(self.measured, (2, 6)[level], replace=False)
                a = start + int(rng.integers(0, 140))
                x[who, a : a + size], lost[who, a : a + size] = 0.0, True
            else:
                size, who = int(rng.choice([10, 20])), rng.choice(self.measured, (4, 8)[level], replace=False)
                a = start + int(rng.integers(0, 180))
                bump = np.hanning(size)[: max(0, n - a)] * (1, 2)[level] * rng.choice([-1, 1])
                x[who, a : a + len(bump)] += (scale[who, None] * bump).astype(np.float32)


# ---------------------------------------------------------------------------
# Labels that only the auxiliary losses see
# ---------------------------------------------------------------------------

FIXATION, UNKNOWN = -1, -2


def same_image(now: np.ndarray, before: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """1 or 0, NaN where it is not known. `now` and `before` hold a presentation, `FIXATION` or `UNKNOWN`; two fixations say nothing."""
    known = valid & (now != UNKNOWN) & (before != UNKNOWN) & ~((now == FIXATION) & (before == FIXATION))
    return np.where(known, (now == before).astype(float), np.nan)


def change_loss(logit: torch.Tensor, label: torch.Tensor, weight: Mapping[int, float]) -> torch.Tensor | None:
    """Class-balanced; None if the chunk has no label."""
    on = torch.isfinite(label)
    if not on.any():
        return None
    y = label[on].float()
    return F.binary_cross_entropy_with_logits(logit[on].float(), y, torch.where(y > 0, weight[1], weight[0]))


def class_weights(label: np.ndarray, most: float = 4.0) -> dict[int, float] | None:
    """Inverse frequencies, at most 4. None if only one class exists: then the data set has no such loss."""
    y = label[np.isfinite(label)]
    n = [(y == 0).sum(), (y == 1).sum()]
    return None if min(n) == 0 else {k: float(min(most, len(y) / 2 / n[k])) for k in (0, 1)}


def rank_among(pred: torch.Tensor, own: torch.Tensor, at: torch.Tensor, others: torch.Tensor, other_at: torch.Tensor) -> torch.Tensor:
    """Share of fixed distractors that are less similar to the prediction than its own image, ties half. A distractor that is the image itself does not count."""
    p = F.normalize(pred.float(), dim=1)
    a, b = (p * F.normalize(own.float(), dim=1)).sum(1, keepdim=True), p @ F.normalize(others.float(), dim=1).T
    use = other_at[None] != at[:, None]
    return (((b < a) + 0.5 * (b == a)) * use).sum(1).float() / use.sum(1)


# ---------------------------------------------------------------------------
# Learning rates that two arms share
# ---------------------------------------------------------------------------


class Follower(schedules.GroupSchedule):
    """Halves and freezes when the recurrent arm did, so that both arms take the same steps at the same rates."""

    def __init__(self, groups: Mapping[str, Sequence[nn.Parameter]], peaks: Mapping[str, float], events: Sequence[Mapping[str, str]]) -> None:
        super().__init__(groups, peaks)
        self.events, self.seen = [dict(e) for e in events], 0

    def observe(self, metrics: Mapping[str, float]) -> dict[str, str]:
        now = self.events[self.seen]
        self.seen += 1
        for k, what in now.items():
            s = self.state[k]
            if what == "frozen":
                s["frozen"] = True
            else:
                s["halvings"] += 1
        self.apply()
        return now

    def state_dict(self) -> dict[str, Any]:
        return super().state_dict() | {"seen": self.seen}

    def load_state_dict(self, saved: Mapping[str, Any]) -> None:
        super().load_state_dict(saved)
        self.seen = saved["seen"]


class Gradients:
    """Once per 100-update block: norm of the gradient of every loss on every group, the cosine of every pair, and how far the weights have moved."""

    def __init__(self, groups: Mapping[str, Sequence[nn.Parameter]], every: int = 100) -> None:
        self.groups, self.every, self.log, self.clipped = {}, every, [], {}
        for k, v in groups.items():
            self.groups.setdefault(schedules.base(k), []).extend(v)
        self.start = {k: [p.detach().clone() for p in v] for k, v in self.groups.items()}

    def due(self, step: int) -> bool:
        # THINGS and NOD alternate in mixed epochs. For an even period,
        # alternate the offset too, without adding diagnostic backward passes.
        block, offset = divmod(step, self.every)
        return offset == (block % 2 if self.every % 2 == 0 else 0)

    def measure(self, step: int, terms: Mapping[str, torch.Tensor]) -> None:
        """Before the backward pass, which may still use the graph."""
        if not self.due(step):
            return
        row: dict[str, Any] = {"step": step, "losses": {k: float(v.detach()) for k, v in terms.items()}, "norm": {}, "cosine": {}}
        used = {k: [p for p in v if p.requires_grad] for k, v in self.groups.items()}
        flat = {}
        for name, loss in terms.items():
            if not loss.requires_grad:
                continue
            got = torch.autograd.grad(loss, [p for v in used.values() for p in v], retain_graph=True, allow_unused=True)
            it = iter(got)
            for k, v in used.items():
                own = [next(it) for _ in v]
                if any(g is not None for g in own):
                    flat[k, name] = torch.cat([(torch.zeros_like(p) if g is None else g).flatten().float() for g, p in zip(own, v)])
        for (k, name), g in flat.items():
            row["norm"].setdefault(k, {})[name] = float(g.norm())
        for k in used:
            for a, b in combinations([n for q, n in flat if q == k], 2):
                row["cosine"].setdefault(k, {})[f"{a} and {b}"] = float(F.cosine_similarity(flat[k, a], flat[k, b], dim=0))
        self.log.append(row)

    def stepped(self, norms: Mapping[str, float]) -> None:
        """`norms` before clipping, as `GroupSchedule.step` returns them."""
        for k, v in norms.items():
            n = self.clipped.setdefault(k, [0, 0])
            n[0] += v > schedules.CLIP.get(k, 1.0)
            n[1] += 1

    def moved(self) -> dict[str, float]:
        size = lambda v: float(torch.stack([x.float().square().sum() for x in v]).sum().sqrt())  # noqa: E731
        return {k: size([p.detach() - q for p, q in zip(v, self.start[k])]) / max(size(self.start[k]), 1e-12) for k, v in self.groups.items()}

    def report(self) -> dict[str, Any]:
        return {"every": self.every, "staggered": self.every % 2 == 0, "log": self.log, "share of clipped updates": {k: a / b for k, (a, b) in self.clipped.items()}, "relative displacement": self.moved()}

    def state_dict(self) -> dict[str, Any]:
        return {"log": self.log, "clipped": self.clipped, "start": {k: [v.cpu() for v in d] for k, d in self.start.items()}}

    def load_state_dict(self, s: Mapping[str, Any]) -> None:
        self.log, self.clipped = list(s["log"]), {k: list(v) for k, v in s["clipped"].items()}
        self.start = {k: [v.to(p.device) for v, p in zip(d, self.groups[k])] for k, d in s["start"].items()}


# ---------------------------------------------------------------------------
# What a checkpoint has seen, and complete snapshots
# ---------------------------------------------------------------------------


class Exposure:
    """Counts of one training that have to agree with its schedule, and every window it has read."""

    def __init__(self) -> None:
        self.count: dict[str, dict[str, Any]] = {}
        self.rows: dict[str, set[int]] = {}

    def add(self, c: Chunk) -> None:
        rows = c.rows[c.rows >= 0]
        n = self.count.setdefault(c.data, {"steps": 0, "steps without a target": 0, "updates": 0, "with a target": 0, "weight": 0.0})
        n["steps"] += 1
        n["steps without a target"] += int(not (c.weight > 0).any())
        n["updates"] += len(rows)
        n["with a target"] += int((c.weight > 0).sum())
        n["weight"] += float(c.weight.sum())
        self.rows.setdefault(c.data, set()).update(rows.tolist())

    def check(self, planned: Sequence[Chunk]) -> None:
        want = Exposure()
        for c in planned:
            want.add(c)
        same = self.rows == want.rows and self.count.keys() == want.count.keys() and all(np.isclose(v, want.count[d][k], rtol=1e-9) for d, n in self.count.items() for k, v in n.items())
        if not same:
            raise ValueError(f"the training saw {self.count}, its schedule holds {want.count}")

    def manifest(self, tables: Mapping[str, Mapping[str, np.ndarray]], parents: Mapping[str, Any]) -> dict[str, Any]:
        """Windows by `(person, recording, end)`; with the parents this is everything that the checkpoint has seen."""
        out: dict[str, Any] = {"parents": dict(parents), "data": {}}
        for d, rows in self.rows.items():
            at, t = np.array(sorted(rows)), tables[d]
            windows = np.unique(np.stack([t["person"][at], t["recording"][at], t["end"][at]], 1), axis=0)
            on = at[t["scored"][at]]
            out["data"][d] = dict(self.count[d]) | {"different windows": len(windows), "windows": windows.astype(np.int32), "digest": digest(windows.tolist()), "presentations": len(np.unique(t["presentation"][on])), "images": len(np.unique(t["image"][on]))}
        return out

    def state_dict(self) -> dict[str, Any]:
        return {"count": self.count, "rows": {k: sorted(v) for k, v in self.rows.items()}}

    def load_state_dict(self, s: Mapping[str, Any]) -> None:
        self.count, self.rows = {k: dict(v) for k, v in s["count"].items()}, {k: set(v) for k, v in s["rows"].items()}


def random_state() -> dict[str, Any]:
    kind, keys, pos, has, value = np.random.get_state()
    return {"python": random.getstate(), "numpy": (kind, torch.from_numpy(keys.astype(np.int64)), pos, has, value), "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def set_random_state(s: Mapping[str, Any]) -> None:
    deep = lambda v: tuple(deep(x) for x in v) if isinstance(v, (list, tuple)) else v  # noqa: E731
    random.setstate(deep(s["python"]))
    kind, keys, pos, has, value = s["numpy"]
    np.random.set_state((kind, keys.numpy().astype(np.uint32), pos, has, value))
    torch.set_rng_state(s["torch"])
    if torch.cuda.is_available() and s["cuda"]:
        torch.cuda.set_rng_state_all(s["cuda"])


def save_snapshot(path: Path, key: str, payload: Mapping[str, Any]) -> str:
    """Written beside its place, read back, then renamed. `path.sha256` names the content. Only call it after a finished optimizer step."""
    with atomic_path(path) as tmp:
        torch.save({"key": key, "random": random_state(), **payload}, tmp)
        torch.load(tmp, weights_only=True, map_location="cpu")
        sha = sha256_file(tmp)
    with atomic_path(path.with_suffix(".sha256")) as tmp:
        tmp.write_text(f"{sha}  {path.name}\n")
    return sha


def load_snapshot(path: Path, key: str) -> dict[str, Any] | None:
    """The whole state of a run, or None without a file. A damaged file or one of another run is an error. The random state is restored."""
    if not path.is_file():
        return None
    if path.with_suffix(".sha256").read_text().split()[0] != sha256_file(path):
        raise ValueError(f"{path} is damaged")
    s = torch.load(path, weights_only=True, map_location="cpu")
    if s["key"] != key:
        raise ValueError(f"{path} belongs to another parent, split, schedule or configuration")
    set_random_state(s["random"])
    return s


def restore(module: nn.Module, saved: Mapping[str, torch.Tensor]) -> None:
    """By name and shape; nothing may be missing or left over."""
    own = module.state_dict()
    if own.keys() != saved.keys() or any(own[k].shape != v.shape for k, v in saved.items()):
        raise ValueError("the saved weights have other names or shapes")
    module.load_state_dict(saved)


__all__ = ["Chunk", "Disturbed", "Exposure", "FIXATION", "Follower", "Gradients", "UNKNOWN", "alternate", "change_loss", "class_weights", "epoch", "load_snapshot", "random_state", "rank_among",
           "restore", "same_image", "save_snapshot", "schedule_digest", "set_random_state", "task_weights"]
