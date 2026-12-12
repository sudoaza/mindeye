#!/usr/bin/env python3
"""Prepare leakage-protected THINGS training epochs for an ATM development control.

Uses 63 EEG channels, 250 Hz, a [-.2, 1) epoch and [-.2, 0) baseline.
Whitening is fitted on eligible training epochs within each session only.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mindseye.cache import sha256_file
from mindseye.datasets.recordings import RecordingManifest, WindowSpec


def epoch(raw, window):
    from scipy.signal import resample_poly

    signal = raw.get_data(start=window.start_sample, stop=window.stop_sample)
    if signal.shape != (63, 1200) or not np.isfinite(signal).all():
        raise ValueError("expected finite 63-channel, 1200-sample source epoch")
    signal = signal - signal[:, :200].mean(axis=1, keepdims=True)
    downsampled = resample_poly(signal, 1, 4, axis=-1)
    if downsampled.shape != (63, 300):
        raise ValueError("unexpected resampled ATM epoch")
    return downsampled[:, 50:].astype(np.float32)


def row_identity(window):
    stimulus = window.trial
    return stimulus.split, {
        "sample_id": stimulus.sample_id, "image_id": stimulus.image_id,
        "feature_index": int(stimulus.image_id.removeprefix("stim-train")) - 1,
        "session_id": stimulus.session_id, "run_id": stimulus.run_id,
        "repetition_id": stimulus.repetition_id,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    import mne

    manifest = RecordingManifest.read(args.manifest)
    if any(t.official_split != "train" for t in manifest.trials):
        parser.error("official test or unassigned presentation in development manifest")
    runs = defaultdict(list)
    counts = {"train": 0, "val": 0}
    for w in manifest.windows(WindowSpec(-.2, 1.), protect_validation=True):
        if w.rejection is None and w.trial.split in counts:
            t = w.trial
            if t.sfreq != 1000 or len(t.channels) != 63 or not t.image_id.startswith("stim-train"):
                raise ValueError("ATM adapter requires the verified 1000 Hz 63-channel THINGS training release")
            runs[t.recording_id].append(w)
            counts[t.split] += 1
    if min(counts.values()) == 0:
        raise ValueError("empty train/validation partition")
    args.out.mkdir(parents=True, exist_ok=False)
    arrays = {split: np.lib.format.open_memmap(
        args.out / f"{split}.npy", mode="w+", dtype="float32", shape=(n, 63, 250))
        for split, n in counts.items()}
    indices = {split: [] for split in counts}
    offsets = {split: 0 for split in counts}
    # Train-only covariance per session: do not let held-out EEG set whitening.
    cov = defaultdict(lambda: np.zeros((63, 63), dtype=np.float64))
    n_cov = defaultdict(int)
    for rid in sorted(runs):
        rows = runs[rid]
        t = rows[0].trial
        with mne.io.read_raw_bdf(t.recording_path, preload=True, verbose="error") as raw:
            if tuple(raw.ch_names) != t.channels or raw.info["sfreq"] != t.sfreq:
                raise ValueError(f"BDF header mismatch: {rid}")
            for w in rows:
                if w.trial.split == "train":
                    x = epoch(raw, w).astype(np.float64)
                    cov[t.session_id] += x @ x.T / x.shape[1]
                    n_cov[t.session_id] += 1
        print("covariance", rid, flush=True)
    whiteners = {}
    for session in {r[2] for r in runs}:
        if n_cov[session] == 0:
            raise ValueError(f"no training-only whitening examples: {session}")
        matrix = cov[session] / n_cov[session]
        eig, vec = np.linalg.eigh(matrix)
        floor = max(float(eig.max()) * 1e-5, np.finfo(float).tiny)
        whiteners[session] = (vec * np.maximum(eig, floor) ** -.5) @ vec.T
    for rid in sorted(runs):
        rows = runs[rid]
        t = rows[0].trial
        with mne.io.read_raw_bdf(t.recording_path, preload=True, verbose="error") as raw:
            if tuple(raw.ch_names) != t.channels or raw.info["sfreq"] != t.sfreq:
                raise ValueError(f"BDF header mismatch: {rid}")
            for w in rows:
                x = (whiteners[t.session_id] @ epoch(raw, w)).astype(np.float32)
                if not np.isfinite(x).all():
                    raise ValueError("nonfinite whitened ATM epoch")
                split, identity = row_identity(w)
                arrays[split][offsets[split]] = x
                offsets[split] += 1
                indices[split].append(identity)
        print("exported", rid, dict(offsets), flush=True)
    if offsets != counts:
        raise ValueError("export row count differs from window audit")
    for arr in arrays.values():
        arr.flush()
    for split, rows in indices.items():
        with (args.out / f"{split}.jsonl").open("w") as f:
            for row in rows:
                f.write(json.dumps(row, sort_keys=True) + "\n")
    (args.out / "protocol.json").write_text(json.dumps({
        "schema": 1, "source_sha256": sha256_file(args.manifest),
        "counts": counts, "official_test_opened": False, "whitening": "session train-only epoch covariance",
        "sampling_hz": 250, "channels": 63, "epoch_s": [-.2, 1.],
        "baseline_s": [-.2, 0.], "model_window_s": [0., 1.],
        "validation_policy": "protect_validation; purged overlapping training windows",
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
