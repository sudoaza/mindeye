"""Stage 7.12 — which training presentations each isolation policy keeps, in source recording samples.

Every rule works on one recording at a time. Windows are half-open `[onset + start, onset + stop)`, so two windows of
the same policy share samples exactly when their onsets are closer than the window length.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

# Role of the shown image. `unused` images were never reserved: they only lacked a clean 0-500 ms window in sub-01.
ROLES = ("train_fit", "unused", "dev_select", "dev_calib", "dev_eval_unsealed", "sealed", "catch")
ROLE = {n: i for i, n in enumerate(ROLES)}
EVAL_ROLES = ("dev_select", "dev_calib", "dev_eval_unsealed", "sealed")
TRAINABLE = ("train_fit", "unused")
GUARD_S = 1.0  # filter energy beyond +-1 s is below 0.1%
NEIGHBOURHOOD_FRACTION = 0.25


@dataclass(frozen=True)
class Policy:
    window_ms: tuple[int, int]
    protected: tuple[str, ...] = EVAL_ROLES  # no shared sample with windows of these roles
    onset_only: tuple[str, ...] = ()  # only an onset inside the training window rejects it
    released: tuple[str, ...] = ()  # roles that would become training images (simulation only)


POLICIES: dict[str, Policy] = {
    "P1": Policy((0, 500)),
    "P2": Policy((100, 400)),
    "P3": Policy((100, 300)),
    "P3b": Policy((100, 295)),  # inventory only: just below the shortest usual stimulus interval (199 ms)
    "P4": Policy((100, 250)),
    "P5": Policy((0, 500), protected=("sealed",), onset_only=("dev_select", "dev_calib", "dev_eval_unsealed")),
    "P6a": Policy((0, 500), protected=("dev_select", "dev_calib", "sealed"), released=("dev_eval_unsealed",)),
    "P6b": Policy((100, 300), protected=("dev_select", "dev_calib", "sealed"), released=("dev_eval_unsealed",)),
}

# Fixed before any Stage 7.12 prediction was scored.
PREREGISTRATION: dict[str, Any] = {
    "primary": "frozen UBM L12 ridge, dev_select single-trial centered cosine and pairwise ID, macro over 9 subjects",
    "reference": "P0: the 0-500 ms windows used so far, readout_train images only",
    "candidates": ["P2", "P3", "P4", "each also with the never-reserved unused images"],
    "candidate_choice": "highest dev_select single-trial cosine among candidates; only that one is scored on dev_calib",
    "pass_requires_all": [
        "zero raw samples shared with dev_select, dev_calib, dev_eval and sealed windows of the same policy",
        "relative cosine gain over the reference >= 10%",
        "pairwise ID gain over the reference >= 2 percentage points with a paired bootstrap CI above 0",
        "pairwise ID improves in at least 8 of 9 subjects",
        "all of the above on dev_calib as well",
        "the gain survives on neighbourhood images when training windows within 1 s of them are removed: "
        "at least 10% cosine and 2 points pairwise ID over the equally guarded reference",
    ],
    "matched_vs_all": "matched = the reference trials re-windowed (signal selection); all = every admitted trial (data)",
    "masking": "samples outside the window are set to 0 (the robust-scaled median); no time stretching",
    "P5": "diagnostic only, never a candidate; scored separately on windows with and without shared samples",
}


@dataclass(frozen=True)
class Events:
    """All presentations of one subject, sorted by recording and onset."""

    rec: np.ndarray
    onset: np.ndarray
    role: np.ndarray
    image: np.ndarray  # index into a shared image list, -1 for catch stimuli
    n_samples: np.ndarray  # length of the recording each row belongs to
    sfreq: float
    duration: int  # stimulus duration in samples

    def __post_init__(self) -> None:
        if np.any(np.diff(self.rec) < 0) or np.any((np.diff(self.onset) <= 0) & (np.diff(self.rec) == 0)):
            raise ValueError("events must be sorted by recording and strictly increasing onset")

    def __len__(self) -> int:
        return len(self.onset)

    def samples(self, window_ms: tuple[int, int]) -> tuple[int, int]:
        a, b = (v * self.sfreq / 1000 for v in window_ms)
        if a != int(a) or b != int(b) or a >= b:
            raise ValueError(f"{window_ms} ms is not a whole number of source samples")
        return int(a), int(b)

    def recordings(self) -> Iterator[np.ndarray]:
        for r in np.unique(self.rec):
            yield np.flatnonzero(self.rec == r)


def _has_onset(sorted_onsets: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Whether any onset lies strictly between `lo` and `hi`."""
    return np.searchsorted(sorted_onsets, hi, "left") > np.searchsorted(sorted_onsets, lo, "right")


def near(ev: Events, mask: np.ndarray, before: int, after: int) -> np.ndarray:
    """Rows with an onset of `mask` strictly within `before` samples before or `after` samples after their own onset."""
    out = np.zeros(len(ev), bool)
    for rows in ev.recordings():
        on = ev.onset[rows]
        out[rows] = _has_onset(on[mask[rows]], on - before, on + after)
    return out


def near_role(ev: Events, roles: Sequence[str], before: int, after: int) -> np.ndarray:
    return near(ev, np.isin(ev.role, [ROLE[r] for r in roles]), before, after)


def retained(ev: Events, policy: Policy, *, trainable: Sequence[str] = TRAINABLE) -> np.ndarray:
    """Training presentations a policy keeps, before EEG quality checks."""
    a, b = ev.samples(policy.window_ms)
    keep = np.isin(ev.role, [ROLE[r] for r in (*trainable, *policy.released)])
    keep &= (ev.onset + a >= 0) & (ev.onset + b <= ev.n_samples)
    keep &= ~near_role(ev, policy.protected, b - a, b - a)
    if policy.onset_only:
        if a != 0:
            raise ValueError("the onset-only rule is defined for windows that start at onset")
        keep &= ~near_role(ev, policy.onset_only, 0, b)
    return keep


def shared_samples(ev: Events, rows: np.ndarray, window: tuple[int, int], other: np.ndarray, other_window: tuple[int, int]) -> np.ndarray:
    """Number of source samples in each window of `rows` that also lie in any window of `other` (boolean masks)."""
    out = np.zeros(len(ev), np.int64)
    for idx in ev.recordings():
        n = int(ev.n_samples[idx[0]])
        delta = np.zeros(n + 1, np.int64)
        on = ev.onset[idx][other[idx]]
        np.add.at(delta, np.clip(on + other_window[0], 0, n), 1)
        np.add.at(delta, np.clip(on + other_window[1], 0, n), -1)
        covered = np.concatenate([[0], np.cumsum(np.cumsum(delta[:-1]) > 0)])
        mine = idx[rows[idx]]
        lo, hi = (np.clip(ev.onset[mine] + w, 0, n) for w in window)
        out[mine] = covered[hi] - covered[lo]
    return out


def filter_leakage(sfreq: float, band_hz: tuple[float, float], notch_hz: Sequence[float], length: int, lags: Sequence[int]) -> dict[str, Any]:
    """Share of a window's filtered energy that comes from raw samples elsewhere, for white input.

    Same MNE defaults as the UBM processor (zero-phase FIR notch with harmonics, then band-pass). `lags` are onset
    differences in samples between the training window and the window it may leak from; both have `length` samples.
    """
    import mne

    n = 2 * int(40 * sfreq) + 1
    x = np.zeros((1, n))
    x[0, n // 2] = 1.0
    freqs = sorted({float(f) for b in notch_hz for f in np.arange(b, min(sfreq / 2, 301), b) if f * 1.0025 + 0.5 < sfreq / 2})
    h = mne.filter.notch_filter(x, sfreq, freqs, phase="zero", filter_length="auto", verbose=False)
    energy = mne.filter.filter_data(h, sfreq, *band_hz, verbose=False)[0] ** 2
    t = np.arange(n) - n // 2
    overlap = lambda lag: np.clip(length - np.abs(t - lag), 0, None)  # noqa: E731
    return {
        "energy_beyond_ms": {str(a): float(energy[np.abs(t) > a * sfreq / 1000].sum() / energy.sum()) for a in (10, 50, 100, 500, 1000, 5000)},
        "window_energy_from_window_at_lag": {str(k): float((energy * overlap(k)).sum() / (length * energy.sum())) for k in lags},
    }


def observation_metrics(pred: Any, stim: np.ndarray, gt: Any, train_mean: Any, center: Any) -> dict[str, np.ndarray]:
    """Per-trial cosine (after subtracting `center` and the gallery mean) and pairwise ID against all of `gt`."""
    import torch.nn.functional as F

    g = gt.to(pred.device)
    idx = np.asarray(stim)
    cos = F.cosine_similarity(pred - center.to(pred.device), (g - g.mean(0))[idx], dim=1)
    sim = F.normalize(pred - train_mean.to(pred.device), dim=1) @ F.normalize(g - train_mean.to(pred.device), dim=1).T
    true = sim.gather(1, _index(idx, pred.device))
    better = (sim > true).sum(1) + 0.5 * ((sim == true).sum(1) - 1)
    return {"cosine": cos.double().cpu().numpy(), "two_way": (1 - better / (len(g) - 1)).double().cpu().numpy()}


def _index(idx: np.ndarray, device: Any) -> Any:
    import torch

    return torch.as_tensor(idx, device=device, dtype=torch.long)[:, None]


def policy_report(ev: Events, keep: np.ndarray, policy: Policy, n_images: int) -> dict[str, Any]:
    """Counts of one subject under one policy; every number is additive over subjects except the per-image ones."""
    window = ev.samples(policy.window_ms)
    full = ev.samples((0, 500))
    reps = np.bincount(ev.image[keep], minlength=n_images)
    shown = reps[reps > 0]
    out: dict[str, Any] = {
        "trials": int(keep.sum()),
        "trials_by_role": {r: int((keep & (ev.role == ROLE[r])).sum()) for r in (*TRAINABLE, *policy.released)},
        "stimuli": int(len(shown)),
        "stimuli_with_repetitions": {str(k): int((shown == k).sum()) for k in range(1, int(shown.max(initial=0)) + 1)},
        "shared_samples": {}, "windows_sharing_samples": {},
    }
    for role in EVAL_ROLES:
        if role in policy.released:
            continue
        held = ev.role == ROLE[role]
        for name, w in ((role, window), (f"{role}_full_0_500", full)):
            s = shared_samples(ev, keep, window, held, w)
            out["shared_samples"][name] = int(s.sum())
            out["windows_sharing_samples"][name] = int((s > 0).sum())
    held = np.isin(ev.role, [ROLE[r] for r in EVAL_ROLES if r not in policy.released])
    same = np.diff(ev.rec) == 0
    previous = np.concatenate([[False], held[:-1] & same])
    following = np.concatenate([held[1:] & same, [False]])
    codes = tuple(r for r in EVAL_ROLES if r not in policy.released)
    out["neighbour_exposure"] = {
        "previous_image_reserved": int((keep & previous).sum()), "next_image_reserved": int((keep & following).sum()),
        "reserved_image_on_screen_in_window": int((keep & near_role(ev, codes, ev.duration - window[0], window[1])).sum()),
    }
    return out


def combine_reports(per_subject: Mapping[str, Mapping[str, Any]], reps_union: np.ndarray, baseline: int) -> dict[str, Any]:
    """Totals over subjects. `reps_union` counts retained presentations of every image over all subjects."""
    add = lambda k: {n: int(sum(r[k].get(n, 0) for r in per_subject.values())) for n in dict.fromkeys(  # noqa: E731
        n for r in per_subject.values() for n in r[k])}
    trials = sum(r["trials"] for r in per_subject.values())
    reps = add("stimuli_with_repetitions")
    total = sum(reps.values())
    return {
        "trials": trials, "multiplier_vs_P0": trials / baseline, "unique_stimuli": int((reps_union > 0).sum()),
        "trials_by_role": add("trials_by_role"), "trials_per_subject": {s: r["trials"] for s, r in per_subject.items()},
        "mean_repetitions_per_subject_stimulus": trials / max(total, 1),
        "percent_of_subject_stimuli_with_repetitions": {k: 100 * v / max(total, 1) for k, v in sorted(reps.items())},
        "shared_samples": add("shared_samples"), "windows_sharing_samples": add("windows_sharing_samples"),
        "neighbour_exposure": add("neighbour_exposure"),
    }


def neighbourhood_images(images: Sequence[str], fraction: float = NEIGHBOURHOOD_FRACTION, seed: int = 20260912) -> list[str]:
    """Fixed evaluation subset whose surroundings are removed from every guarded training set."""
    ids = sorted(images)
    pick = np.random.default_rng(seed).permutation(len(ids))[: round(fraction * len(ids))]
    return sorted(ids[i] for i in pick)
