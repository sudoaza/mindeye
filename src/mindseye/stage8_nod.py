"""Stage 8.1 — NOD-EEG as a second streaming dataset: raw recordings, electrodes, reference and presentation phases.

Images are shown for 800 ms, followed by fixation until the next onset 1.3 to 1.7 s after the previous one. A window
describes the newest image that is at least 375 ms old. It is a training target until 900 ms after its onset, the end of
the presentation plus a neural delay. Later windows see fixation: they keep the state running but have no target.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from mindseye.stage7_12_retention import ROLE, Events
from mindseye.stage8_stream import SOURCE_HZ, TargetRule

SOURCE = "https://s3.amazonaws.com/openneuro.org/ds005811"
PRESENTATION_MS, NEURAL_DELAY_MS = 800, 100
ACTIVE = TargetRule(375, PRESENTATION_MS + NEURAL_DELAY_MS, run_gap=3000)
OBSERVE = TargetRule(375, 2500, run_gap=3000)  # labels fixation windows with the image shown before, for measurement only
AGE_BINS = {"active_1": (375, 625), "active_2": (625, 901), "fixation_1": (901, 1150), "fixation_2": (1150, 1400), "fixation_3": (1400, 2501)}
# Eight runs per session. The Stage 8.2 split (six train, one development, one confirmation, reversed every other session)
# restricted to runs outside the older NOD test set 29-32. Confirmation runs 8, 9, 24, 25 and runs 27-32 are never used.
TRAIN_RUNS, VALIDATION_RUNS = (*range(1, 7), *range(11, 23)), (7, 10, 23, 26)
UNCONFIRMED = {("sub-02", 21)}  # the behavioural log belongs to another recording: 25% agreement at every shift
REFERENCE = "Fz"  # THINGS-EEG2 was recorded against Fz


def recording_name(subject: str, run: int) -> str:
    """Path stem of global run 1..32, relative to the dataset."""
    session = f"ses-ImageNet{(run - 1) // 8 + 1:02d}"
    return f"{subject}/{session}/eeg/{subject}_{session}_task-ImageNet_run-{(run - 1) % 8 + 1:02d}"


def montage_matrix(names: Sequence[str], positions: Mapping[str, np.ndarray], wanted: Sequence[str], wanted_positions: np.ndarray) -> np.ndarray:
    """Fixed linear map from NOD electrodes to the THINGS montage, referenced to Fz: `[len(wanted), len(names)]`.

    Shared electrodes are copied, missing ones come from a spherical-spline interpolation of the simultaneous samples.
    """
    import mne

    missing = [n for n in wanted if n not in names]
    every = [*names, *missing]
    info = mne.create_info(every, 100.0, "eeg")
    where = {n: np.asarray(positions[n]) for n in names} | {n: wanted_positions[list(wanted).index(n)] for n in missing}
    raw = mne.io.RawArray(np.eye(len(every), len(names)), info, verbose="error")
    raw.set_montage(mne.channels.make_dig_montage(where, coord_frame="head"))
    raw.info["bads"] = missing
    full = raw.interpolate_bads(reset_bads=True, origin=(0.0, 0.0, 0.04), verbose="error").get_data() if missing else raw.get_data()
    full = full[[every.index(n) for n in wanted]]
    full[:, list(names).index(REFERENCE)] -= 1.0
    if np.abs(full.sum(1)).max() > 0.05:
        raise ValueError("the montage map does not remove a common potential")
    return full


def read_volts(path: Path, names: Sequence[str]) -> np.ndarray:
    """Raw EEG at 1000 Hz. NOD has 500 Hz; every sample is held once, which uses no future sample and delays by 0.5 ms."""
    import mne

    raw = mne.io.read_raw_eeglab(path, preload=True, verbose="error")
    if raw.info["sfreq"] != 500.0 or raw.info["highpass"] > 0.0:
        raise ValueError(f"{path.name}: expected unfiltered 500 Hz data")
    x = raw.get_data(picks=list(names))
    spread = np.median(np.std(x[:, 5000:], axis=1))
    if not 1e-6 < spread < 1e-2:
        raise ValueError(f"{path.name}: a standard deviation of {spread:.2g} is not plausible in volts")
    return np.repeat(x, SOURCE_HZ // 500, 1)


def presentations(onset_s: np.ndarray, response_s: np.ndarray, reaction_s: np.ndarray) -> np.ndarray:
    """Onsets in milliseconds. Image names are joined by order; the logged reaction times must confirm the order."""
    if len(onset_s) != len(reaction_s) or np.any(np.diff(onset_s) < 1.0):
        raise ValueError("event count or spacing differs from the behavioural log")
    k = np.searchsorted(response_s, onset_s, "right")
    first = np.where(k < len(response_s), response_s[np.minimum(k, len(response_s) - 1)] - onset_s, np.nan)
    first[first >= 1.3] = np.nan

    def agreement(shift: int) -> float:
        d = first - np.roll(reaction_s, shift)
        d = d[np.isfinite(d)]
        return float(np.mean(np.abs(d - np.median(d)) < 0.05)) if len(d) >= 0.5 * len(first) else 0.0

    right, wrong = agreement(0), max(agreement(s) for s in (-2, -1, 1, 2))
    if right < 0.6 or right < wrong + 0.25:
        raise ValueError(f"reaction times do not confirm the image order: {right:.2f} agree, {wrong:.2f} when shifted")
    return np.round(1000 * onset_s).astype(np.int64)


def build_events(runs: Mapping[int, tuple[np.ndarray, np.ndarray, int]]) -> Events:
    """`runs[global run] = (onsets in ms, image index, samples)`. Roles follow the run, so no segment mixes splits."""
    order = sorted(runs)
    if not set(order) <= {*TRAIN_RUNS, *VALIDATION_RUNS}:
        raise ValueError("NOD confirmation and test runs must stay untouched")
    size = [len(runs[r][0]) for r in order]
    role = [ROLE["train_fit" if r in TRAIN_RUNS else "dev_select"] for r in order]
    return Events(rec=np.repeat(order, size), onset=np.concatenate([runs[r][0] for r in order]), role=np.repeat(role, size),
                  image=np.concatenate([runs[r][1] for r in order]), n_samples=np.repeat([runs[r][2] for r in order], size),
                  sfreq=float(SOURCE_HZ), duration=PRESENTATION_MS)
