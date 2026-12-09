"""NOD trial identity, clock and geometry validation. No feature extraction."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from numbers import Integral

import mne
from mne.io.constants import FIFF
import numpy as np
import pandas as pd

from .nod import NODLoader


def _sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _geometry(raw):
    types = raw.get_channel_types()
    eeg = [c for c, typ in zip(raw.info["chs"], types, strict=True) if typ == "eeg"]
    if not eeg:
        raise ValueError("Missing EEG channels")
    names = [c["ch_name"] for c in eeg]
    if set(names) & set(raw.info["bads"]):
        raise ValueError("Bad EEG channels: resolve explicitly before extraction")
    if any(c["coord_frame"] != FIFF.FIFFV_COORD_HEAD or c["unit"] != FIFF.FIFF_UNIT_V
           for c in eeg):
        raise ValueError("Expected EEG channel positions in head coordinates and signals in volts")
    xyz = np.asarray([c["loc"][:3] for c in eeg])
    radii = np.linalg.norm(xyz, axis=1)
    if (not np.isfinite(xyz).all() or (radii < .02).any() or (radii > .25).any()
            or len(np.unique(xyz, axis=0)) != len(xyz)):
        raise ValueError("Missing, duplicated or implausible meter-scale EEG montage")
    geometry = dict(channel_names=names, positions_m=xyz.tolist(), coord_frame="head",
                    signal_unit="V")
    key = hashlib.sha256(json.dumps(geometry, sort_keys=True, separators=(",", ":"))
                         .encode()).hexdigest()
    return key, geometry


def _epoch_anchors(path, subject):
    """Invert MNE concatenate_epochs(add_offset=True), without fitting run offsets.

    Every run after the first starts at its original sample + previous concatenated
    maximum + int((10 + tmax) * sfreq). Check the reconstructed absolute clock
    against the independent continuous FIF for *every* requested event.
    """
    ep = mne.read_epochs(path, preload=False, verbose=False)
    if ep.metadata is None or "stim_on" not in ep.event_id:
        raise ValueError("Epoch file lacks stim_on event/identity metadata")
    meta = ep.metadata.reset_index(drop=True).copy()
    if (not (meta.event_name == "stim_on").all() or not (meta.task == "ImageNet").all()
            or not (pd.to_numeric(meta.subject) == int(subject[4:])).all()
            or not (ep.events[:, 2] == ep.event_id["stim_on"]).all()):
        raise ValueError("Unexpected subject, task or event type in NOD epochs")
    samples = ep.events[:, 0].astype("int64")
    if np.any(np.diff(samples) <= 0):
        raise ValueError("Duplicate/non-monotonic concatenated epoch samples")
    meta["epoch_sample"] = samples
    result = {}
    offset = 0
    rate = float(ep.info["sfreq"])
    gap = int((10 + ep.tmax) * rate)
    for (session, run), group in meta.groupby(["session", "run"], sort=False):
        if len(group) != group.index[-1] - group.index[0] + 1:
            raise ValueError("Interleaved run blocks in concatenated epoch file")
        result[session, int(run)] = (group.image_id.to_numpy(),
                                     (group.epoch_sample.to_numpy() - offset) / rate, offset)
        offset = int(group.epoch_sample.iloc[-1]) + gap
    return result


def _match(clock, source, tol, label):
    """Index of exactly one authoritative row per raw trigger, no order-only join."""
    source = np.asarray(source, dtype=float)
    if len(source) != len(clock) or not len(clock):
        raise ValueError(f"{label}: event count mismatch ({len(source)} vs {len(clock)})")
    if not np.isfinite(source).all() or np.any(np.diff(source) <= 0):
        raise ValueError(f"{label}: nonfinite, duplicate or non-monotonic onsets")
    left = np.searchsorted(source, clock - tol, side="left")
    right = np.searchsorted(source, clock + tol, side="right")
    if np.any(right - left != 1) or len(np.unique(left)) != len(clock):
        raise ValueError(f"{label}: no unique absolute timestamp match within {tol:g} s")
    return left, float(np.max(np.abs(source[left] - clock)))


def _isi_stats(intervals):
    if not len(intervals):
        return None
    counts, edges = np.histogram(intervals, bins=10)
    return {"min_s": float(min(intervals)), "median_s": float(np.median(intervals)),
            "max_s": float(max(intervals)), "histogram_counts": counts.tolist(),
            "histogram_edges_s": edges.tolist()}


def build_manifest(nod_root, subjects, runs, duration_s=1., offset_s=0.):
    """Return (trial DataFrame, JSON audit). No truncation, label imputation or I/O writes.

    ``runs`` are global 1-based IDs. ``onset_sample``, ``onset_s`` and window
    starts are relative to the first stored sample in the *clean* FIF; MNE
    acquisition sample counters are retained separately. BIDS onsets (and
    detailed CSV ``onset`` if supplied) refer to NOD original run sample zero.
    Windows are half-open and expressed on the native sample grid.
    """
    root = Path(nod_root).resolve()
    subjects = [subjects] if isinstance(subjects, str) else list(subjects)
    runs = list(runs)
    if (not subjects or len(set(subjects)) != len(subjects)
            or not all(re.fullmatch(r"sub-\d{2}", s) for s in subjects)):
        raise ValueError("Expected unique sub-NN subjects")
    if (not runs or len(set(runs)) != len(runs) or
            not all(isinstance(r, Integral) and 1 <= r <= 32 for r in runs)):
        raise ValueError("Expected unique global ImageNet run IDs 1..32")
    if not np.isfinite([offset_s, duration_s]).all() or duration_s <= 0:
        raise ValueError("Expected finite offset and positive window duration")
    records = []
    audit = {"schema_version": 1, "runs": [], "montages": {}, "source_sha256": {},
             "clock_origin": "NOD BIDS acquisition sample zero; manifest relative to clean FIF first_samp",
             "split_policy": "global runs 1-24 train / 25-28 val / 29-32 test; reject shared identities"}
    for subject in sorted(subjects):
        loader = NODLoader(root, subject)
        events = loader.load_events()
        csv = Path(loader._events_csv_path())
        audit["source_sha256"][str(csv)] = _sha(csv)
        ep = Path(loader._epoch_path())
        anchors = _epoch_anchors(ep, subject) if ep.exists() else {}
        if ep.exists():
            audit["source_sha256"][str(ep)] = _sha(ep)
        for g in sorted(map(int, runs)):
            session = f"ImageNet{(g - 1) // 8 + 1:02d}"
            local = (g - 1) % 8 + 1
            prefix = f"{subject}_ses-{session}_task-ImageNet_run-{local:02d}"
            fif = root / "derivatives/preprocessed/raw" / f"{prefix}_eeg_clean.fif"
            bids = root / subject / f"ses-{session}" / "eeg" / f"{prefix}_events.tsv"
            rows = events.loc[(events.session == session) & (events.run == local)
                              & (events.event_name == "stim_on") & (events.task == "ImageNet")]
            if not (pd.to_numeric(rows.subject) == int(subject[4:])).all():
                raise ValueError(f"{prefix}: inconsistent subject identity")
            with loader.load_raw(fif, preload=False) as raw:
                sf = float(raw.info["sfreq"])
                n_times, first = int(raw.n_times), int(raw.first_samp)
                event_samples, _ = mne.events_from_annotations(
                    raw, event_id={"stim_on": 1}, verbose=False)
                samples = event_samples[:, 0]
                montage, geometry = _geometry(raw)
                excluded = [n for n, t in zip(raw.ch_names, raw.get_channel_types(), strict=True)
                            if t != "eeg"]
                reference = int(raw.info["custom_ref_applied"])
                filters = {k: float(raw.info[k]) for k in ("highpass", "lowpass")}
            audit["montages"][montage] = geometry
            audit["source_sha256"][str(fif)] = _sha(fif)
            if (not len(samples) or len(samples) != len(rows) or np.any(np.diff(samples) <= 0)
                    or samples[0] < first or samples[-1] >= first + n_times):
                raise ValueError(f"{prefix}: count mismatch, duplicate or invalid raw stim_on onsets")
            clock = samples / sf
            # One half cleaned sample covers rounding the original 500 Hz triggers to 250 Hz.
            tol = .5 / sf + 1e-9
            errors, identities = {}, {}
            epoch_offset = None
            if ep.exists():
                if (session, local) not in anchors:
                    raise ValueError(f"{prefix}: missing epoch block")
                ids, times, epoch_offset = anchors[session, local]
                idx, errors["epochs"] = _match(clock, times, 1e-9, f"{prefix} epochs")
                identities["epochs"] = ids[idx]
            if bids.exists():
                audit["source_sha256"][str(bids)] = _sha(bids)
                tsv = pd.read_csv(bids, sep="\t").query("trial_type == 'stim_on'")
                idx, errors["bids"] = _match(clock, tsv.onset, tol, f"{prefix} BIDS")
                if "image_id" in tsv:
                    identities["bids"] = tsv.image_id.to_numpy()[idx]
            if "onset" in rows:
                idx, errors["csv"] = _match(clock, rows.onset, tol, f"{prefix} CSV")
                identities["csv"] = rows.image_id.to_numpy()[idx]
            if not identities:
                raise ValueError(f"{prefix}: no timestamped image identity; need labeled epochs, "
                                 "BIDS image_id or detailed CSV onset; counts alone are insufficient")
            ids = next(iter(identities.values()))
            if any(not np.array_equal(ids, candidate) for candidate in identities.values()):
                raise ValueError(f"{prefix}: conflicting timestamped image identities")
            if (pd.isna(ids).any() or rows.image_id.isna().any()
                    or sorted(ids) != sorted(rows.image_id)):
                raise ValueError(f"{prefix}: detailed CSV and timestamped image identities differ")
            shift, length = round(offset_s * sf), round(duration_s * sf)
            if length < 1 or not np.allclose([shift, length], [offset_s*sf, duration_s*sf],
                                             rtol=0, atol=1e-7):
                raise ValueError("Window offset and duration must land on the source sample grid")
            onsets = samples - first
            split = "train" if g <= 24 else ("val" if g <= 28 else "test")
            for i, (s, image) in enumerate(zip(onsets, ids, strict=True)):
                if not isinstance(image, str) or Path(image).name != image or not image:
                    raise ValueError(f"{prefix}: invalid image_id {image!r}")
                stim = root / "stimuli/ImageNet" / f"{image}.JPEG"
                if not stim.is_file():
                    raise FileNotFoundError(stim)
                start = int(s) + shift
                end = start + length
                valid = start >= 0 and end <= n_times
                left, right = np.searchsorted(onsets, [start, end])
                others = int(right - left) - int(start <= s < end)
                records.append(dict(
                    sample_id=f"{subject}_ses-{session}_run{local:02d}_t{i:03d}",
                    subject_id=subject, session_id=f"ses-{session}", run_id=local, global_run_id=g,
                    trial_index=i, image_id=image, stimulus_path=str(stim), fif_path=str(fif),
                    onset_sample=int(s), acquisition_sample=int(s) + first, onset_s=float(s / sf),
                    source_sfreq=sf, window_start_s=start/sf, window_duration_s=length/sf,
                    window_start_sample=start, window_n_samples=length,
                    usable_duration_s=max(0, min(end, n_times) - max(start, 0))/sf,
                    next_stimulus_s=float((onsets[i+1]-s)/sf) if i+1 < len(onsets) else None,
                    other_stimuli_count=others, montage_id=montage, split=split, valid=valid,
                    rejection_reason="" if valid else "window_outside_recording"))
            audit["runs"].append(dict(subject_id=subject, session_id=f"ses-{session}",
                                      run_id=local, global_run_id=g, n_trials=len(ids),
                                      first_samp=first, source_sfreq=sf, n_times=n_times,
                                      montage_id=montage, excluded_non_eeg=excluded,
                                      custom_ref_applied=reference, reference_name="unspecified in FIF",
                                      source_filters_hz=filters,
                                      epoch_concatenation_offset_samples=epoch_offset,
                                      identity_sources=list(identities), max_abs_clock_error_s=errors,
                                      join_tolerance_s=tol, epoch_join_tolerance_s=1e-9,
                                      isi=_isi_stats(np.diff(onsets) / sf)))
    frame = pd.DataFrame(records)
    if frame.sample_id.duplicated().any():
        raise ValueError("Duplicate sample_id")
    if frame.groupby("image_id").split.nunique().gt(1).any():
        raise ValueError("Image identity shared across run-blocked splits")
    audit["rows"] = len(frame)
    audit["excluded_counts"] = frame.loc[~frame.valid, "rejection_reason"].value_counts().to_dict()
    audit["other_stimuli_count_distribution"] = {
        str(k): int(v) for k, v in frame.other_stimuli_count.value_counts().items()}
    return frame, audit
