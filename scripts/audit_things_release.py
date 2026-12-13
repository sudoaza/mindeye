#!/usr/bin/env python3
"""Check one THINGS-EEG2 subject's published training sidecars without opening EEG."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mindseye.cache import digest, sha256_file, write_json
from mindseye.datasets import things_eeg2 as source
from mindseye.datasets.recordings import Presentation, RecordingManifest, WindowSpec


def audit(root, subject_id=source.SUBJECT, holdout=source.DEFAULT_HOLDOUT):
    source.check_release(root)
    stimuli = source.stimulus_index(root)
    repeats = Counter()
    runs = []
    source_hashes = {source.STIMULI: sha256_file(root / source.STIMULI)}
    channels = None
    geometry_digests = {}
    per_run_images = []
    schedules = []
    subject_runs = source.runs_for_subject(subject_id)
    for run in subject_runs:
        eeg = root / f"{run.stem}_eeg.json"
        events = root / f"{run.stem}_events.tsv"
        metadata = source._json(eeg)
        sfreq = float(metadata["SamplingFrequency"])
        if (sfreq, metadata["TaskName"], metadata["RecordingType"]) != (1000., "train", "continuous"):
            raise ValueError(f"{eeg}: unexpected continuous training sidecar")
        names, positions = source._geometry(root, run, sfreq)
        if channels is None:
            channels = names
        if channels != names or len(names) != metadata["EEGChannelCount"]:
            raise ValueError(f"{eeg}: inconsistent channel order/count")
        geom_hash = digest((names, positions))
        if geometry_digests.setdefault(run.session_id, geom_hash) != geom_hash:
            raise ValueError(f"{eeg}: inconsistent geometry within a session")
        rows = tuple(source._events(events, "train", sfreq))
        images = Counter(e.image_id for e in rows if e.image_id is not None)
        if set(images) - stimuli.keys():
            raise ValueError(f"{events}: unmapped stimulus IDs")
        repeats.update(images)
        per_run_images.append(images)
        schedules.append((run, positions, rows))
        intervals = [(b.sample - a.sample) / sfreq for a, b in zip(rows, rows[1:])
                     if (a.block, a.sequence) == (b.block, b.sequence)]
        runs.append({"session": run.session_id, "run": run.run_id, "stimulus_rows": sum(images.values()),
                     "catch_rows": len(rows) - sum(images.values()), "median_within_sequence_soa_s": median(intervals),
                     "distinct_images": len(images)})
        for p in (eeg, events, root / f"{run.stem}_channels.tsv",
                  root / f"{run.geometry_stem}_electrodes.tsv", root / f"{run.geometry_stem}_coordsystem.json"):
            name = p.relative_to(root).as_posix()
            if name not in source_hashes:
                source_hashes[name] = sha256_file(p)
    if set(repeats) != set(stimuli):
        raise ValueError("training events do not cover the published training stimulus universe")
    holdout_index = next(
        (i for i, r in enumerate(subject_runs) if (r.session_id, r.run_id) == tuple(holdout)), None)
    if holdout_index is None:
        raise ValueError(f"holdout {holdout!r} not in subject {subject_id} runs")
    validation_images = set(per_run_images[holdout_index])
    for record, images in zip(runs, per_run_images, strict=True):
        record["val_stimulus_rows"] = sum(n for image, n in images.items() if image in validation_images)
    trial_reps = Counter()
    windows = ((0., 1.), (-.2, 1.), (-.5, 1.))
    exclusions = {window: Counter() for window in windows}
    usable = {window: Counter() for window in windows}
    for run, positions, events in schedules:
        rows = []
        for e in events:
            image = e.image_id
            trial_reps[image] += 1
            rows.append(Presentation(
                source.DATASET, subject_id, run.session_id, run.run_id, f"{e.block}-{e.sequence}",
                f"{run.stem}_eeg.bdf", sfreq, channels, positions, "head",
                # BDF not opened: deliberately ignore the unknown right boundary.
                10**9, e.sample, e.duration, image, stimuli[image].image_file if image else None,
                str(trial_reps[image]), "train",
                ("val" if image in validation_images else "train") if image else "excluded",
                {"scope": "metadata-only"}),
            )
        manifest = RecordingManifest(tuple(rows))
        for window in windows:
            for w in manifest.windows(WindowSpec(*window)):
                if w.rejection:
                    exclusions[window][w.trial.split, w.rejection] += 1
                else:
                    usable[window][w.trial.split, w.trial.image_id] += 1
    return {"schema": 1, "scope": "published official-training sidecars only; not EEG/pixel/boundary validation",
            "release": source.VERSION, "commit": source.COMMIT, "subject": subject_id,
            "channels": list(channels), "position_frame": "CapTrak (meters)", "geometry_digest_by_session": geometry_digests,
            "sfreq": sfreq, "runs": runs, "source_sha256": source_hashes,
            "distinct_training_images": len(repeats), "training_stimulus_rows": sum(repeats.values()),
            "development_split_policy": source.split_policy(holdout), "development_val_images": len(validation_images),
            "window_availability_upper_bounds": [
                {"window_s": window, "right_recording_boundary_not_applied": True,
                 "exclusions": {f"{s}:{why}": count for (s, why), count in exclusions[window].items()},
                 "eligible_repetition_histograms": {
                     s: dict(Counter(n for (split, _), n in usable[window].items() if split == s))
                     for s in ("train", "val")}}
                for window in windows
            ],
            "repeats_per_image_histogram": dict(Counter(repeats.values()))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--subject", default=source.SUBJECT)
    parser.add_argument("--holdout", default="ses-04/task-train_run-05")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    holdout = tuple(args.holdout.split("/"))
    if len(holdout) != 2:
        parser.error("--holdout must have the form session/run")
    write_json(args.out, audit(args.root, subject_id=args.subject, holdout=holdout))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
