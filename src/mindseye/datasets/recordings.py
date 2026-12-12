"""Shared stimulus-aligned continuous EEG contract (source sample clock, half-open windows)."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
import json
import math
from numbers import Integral
from pathlib import Path
from typing import Mapping

from mindseye.cache import atomic_path, digest


@dataclass(frozen=True)
class Presentation:
    dataset: str
    subject_id: str
    session_id: str
    run_id: str
    sequence_id: str
    recording_path: str
    sfreq: float
    channels: tuple[str, ...]
    positions_m: tuple[tuple[float, float, float], ...]
    position_frame: str
    n_samples: int
    onset_sample: int
    duration_s: float
    image_id: str | None
    image_path: str | None
    repetition_id: str
    official_split: str
    split: str
    provenance: Mapping
    image_group_id: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "channels", tuple(self.channels))
        object.__setattr__(self, "positions_m", tuple(map(tuple, self.positions_m)))
        for name in ("dataset", "subject_id", "session_id", "run_id", "sequence_id",
                     "repetition_id", "recording_path"):
            if not str(getattr(self, name)).strip() or getattr(self, name) is None:
                raise ValueError(f"missing {name}")
        if (self.image_id is None or self.image_path is None):
            if self.split != "excluded" or self.image_id is not None or self.image_path is not None:
                raise ValueError("only excluded non-image stimuli may lack image identity and path")
        elif not self.image_id.strip() or not self.image_path.strip():
            raise ValueError("empty image identity or path")
        if not math.isfinite(self.sfreq) or self.sfreq <= 0:
            raise ValueError("invalid source rate")
        if (not isinstance(self.onset_sample, Integral) or not isinstance(self.n_samples, Integral)
                or not 0 <= self.onset_sample < self.n_samples or not math.isfinite(self.duration_s)
                or not 0 < self.duration_s <= (self.n_samples - self.onset_sample) / self.sfreq + 1e-9):
            raise ValueError("invalid stimulus timing on source clock")
        radii = [math.hypot(*xyz) for xyz in self.positions_m]
        if (not self.channels or len(set(self.channels)) != len(self.channels) or not all(self.channels)
                or len(radii) != len(self.channels) or len(set(self.positions_m)) != len(radii)
                or any(len(xyz) != 3 for xyz in self.positions_m)
                or not all(.01 <= r <= .25 for r in radii) or not self.position_frame):
            raise ValueError("invalid EEG montage; require unique meter-scale XYZ locations")
        if self.split not in {"train", "val", "test", "excluded"}:
            raise ValueError("invalid development split")
        if (self.official_split not in {"train", "test", "unassigned"}
                or (self.official_split == "test" and self.split not in {"test", "excluded"})
                or (self.split == "test" and self.official_split == "train")):
            raise ValueError("development split violates official benchmark split")
        if not isinstance(self.provenance, Mapping) or not self.provenance:
            raise ValueError("missing source/preprocessing provenance")

    @property
    def recording_id(self):
        return self.dataset, self.subject_id, self.session_id, str(self.run_id)

    @property
    def sample_id(self):
        return digest((*self.recording_id, int(self.onset_sample)))


@dataclass(frozen=True)
class WindowSpec:
    start_s: float
    stop_s: float

    def __post_init__(self):
        # Onset-locked windows usually satisfy start <= 0 < stop. Post-onset native
        # patches (start > 0) are allowed for temporal-alignment probes.
        if (not math.isfinite(self.start_s) or not math.isfinite(self.stop_s)
                or self.start_s >= self.stop_s):
            raise ValueError("window must have finite start < stop")


@dataclass(frozen=True)
class Window:
    trial: Presentation
    start_sample: int
    stop_sample: int
    adjacent: tuple[Presentation, ...]
    rejection: str | None = None

    @property
    def onset_offset_s(self):
        return (self.trial.onset_sample - self.start_sample) / self.trial.sfreq

    @property
    def duration_s(self):
        return (self.stop_sample - self.start_sample) / self.trial.sfreq

    def target_patches(self, processor_rate, patch_samples, response=(0., .2)):
        """Patch indices overlapping an onset-relative response interval, in temporal order."""
        a, b = response
        if (not math.isfinite(processor_rate) or processor_rate <= 0
                or not isinstance(patch_samples, Integral) or patch_samples < 1
                or not math.isfinite(a) or not math.isfinite(b) or a >= b or self.rejection):
            raise ValueError("invalid patch geometry, response interval or window")
        samples = round(self.duration_s * processor_rate)
        first = (a + self.onset_offset_s) * processor_rate
        last = (b + self.onset_offset_s) * processor_rate
        return tuple(i for i in range(math.ceil(samples / patch_samples))
                     if min((i + 1) * patch_samples, samples) > max(first, i * patch_samples)
                     and i * patch_samples < last)


@dataclass
class RecordingManifest:
    trials: tuple[Presentation, ...]
    _runs: dict = field(init=False, repr=False)

    def __post_init__(self):
        self.trials = tuple(self.trials)
        if not self.trials:
            raise ValueError("empty recording manifest")
        runs, groups, reps, paths, resolved_paths = defaultdict(list), {}, set(), {}, {}
        for t in self.trials:
            rid = t.recording_id
            group = (t.dataset, t.image_group_id or t.image_id)
            if t.split != "excluded" and groups.setdefault(group, t.split) != t.split:
                raise ValueError(f"image group crosses splits: {group}")
            rep = (t.dataset, t.subject_id, t.image_id, str(t.repetition_id)) if t.image_id else None
            if rep in reps:
                raise ValueError(f"duplicate repetition identity: {rep}")
            if rep is not None:
                reps.add(rep)
            if t.recording_path not in resolved_paths:
                resolved_paths[t.recording_path] = Path(t.recording_path).resolve()
            canonical_path = resolved_paths[t.recording_path]
            if paths.setdefault(canonical_path, rid) != rid:
                raise ValueError("one sample clock was assigned multiple recording identities")
            runs[rid].append(t)
        for rid, rows in runs.items():
            r = rows[0]
            key = lambda t: (t.recording_path, t.sfreq, t.n_samples, t.channels, t.positions_m, t.position_frame)
            if any(key(t) != key(r) for t in rows):
                raise ValueError(f"inconsistent recording header: {rid}")
            rows.sort(key=lambda t: t.onset_sample)
            if any(a.onset_sample == b.onset_sample for a, b in zip(rows, rows[1:])):
                raise ValueError(f"duplicate stimulus onset: {rid}")
        self._runs = dict(runs)

    def repetition_counts(self):
        return Counter((t.dataset, t.subject_id, t.split, t.image_id)
                       for t in self.trials if t.split != "excluded")

    def write(self, path):
        with atomic_path(path) as tmp, tmp.open("w", encoding="utf-8") as stream:
            for trial in self.trials:
                stream.write(json.dumps(asdict(trial), sort_keys=True, allow_nan=False) + "\n")

    @classmethod
    def read(cls, path):
        with Path(path).open(encoding="utf-8") as stream:
            return cls(tuple(Presentation(**json.loads(line)) for line in stream))

    def windows(self, spec: WindowSpec, *, protect_validation=False):
        """Plan with all events visible, including excluded rows.

        In protected validation mode a training stimulus can appear as RSVP
        context in validation. Its overlapping training windows are purged;
        no validation stimulus is allowed in a training window. Official test
        is never eligible for this one-sided development rule.
        """
        for rows in self._runs.values():
            sf = rows[0].sfreq
            a, b = round(spec.start_s * sf), round(spec.stop_s * sf)
            if b <= 0:
                raise ValueError("window stops before the first source sample after onset")
            starts = [t.onset_sample for t in rows]
            # Prefix maximum offset locates any preceding stimulus overlapping a window,
            # even if durations vary. Adjacent means physically present, not same sequence.
            ends = []
            for t in rows:
                ends.append(max(ends[-1] if ends else 0, t.onset_sample + t.duration_s * sf))
            opposing = defaultdict(list)
            for t in rows:
                opposing[t.split].append(t.onset_sample)
            for t in rows:
                lo, hi = t.onset_sample + a, t.onset_sample + b
                adjacent = tuple(s for s in rows[bisect_right(ends, lo):bisect_left(starts, hi)]
                                 if s is not t and s.onset_sample + s.duration_s * sf > lo)
                if t.split == "excluded":
                    reason = "excluded_target"
                elif lo < 0 or hi > t.n_samples:
                    reason = "recording_boundary"
                elif (protect_validation and t.split == "val" and t.official_split == "train"
                      and set(opposing) <= {"train", "val", "excluded"}
                      and all(s.official_split == "train" for s in adjacent)):
                    reason = None
                elif any(s.image_id is not None and s.split != t.split for s in adjacent):
                    reason = "opposing_stimulus"
                elif any(bisect_left(v, hi - a) > bisect_right(v, lo - b)
                         for split, v in opposing.items() if split not in {t.split, "excluded"}):
                    reason = "overlapping_opposing_windows"
                else:
                    reason = None
                yield Window(t, lo, hi, adjacent, reason)


def repetition_subsets(windows, counts, seed):
    """Nested, order-independent subsets on the same images at every requested budget."""
    counts = tuple(sorted(set(counts)))
    if not counts or any(not isinstance(n, Integral) or n < 1 for n in counts):
        raise ValueError("repetition budgets must be positive integers")
    groups = defaultdict(list)
    seen = set()
    for window in windows:
        if window.rejection:
            continue
        t = window.trial
        key = (t.dataset, t.subject_id, t.split, t.image_id)
        if (key, t.repetition_id) in seen:
            raise ValueError(f"reused repetition: {key}, {t.repetition_id}")
        seen.add((key, t.repetition_id))
        groups[key].append(window)
    available = {key: len(rows) for key, rows in groups.items()}
    selected = {n: {} for n in counts}
    for key, rows in sorted(groups.items()):
        if len(rows) < counts[-1]:
            continue
        rows.sort(key=lambda w: digest((seed, w.trial.sample_id)))
        for n in counts:
            selected[n][key] = tuple(rows[:n])
    return selected, available
