#!/usr/bin/env python3
"""Build a validated Stage 4 development manifest from acquired continuous recordings."""
import argparse
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mindseye.cache import sha256_file, write_json
from mindseye.datasets.recordings import Presentation, RecordingManifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["nod-eeg", "things-eeg2"])
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--subject", default="sub-01")
    parser.add_argument("--holdout", default="ses-04/task-train_run-05",
                        help="THINGS-EEG2 default validation holdout as session/run")
    parser.add_argument("--out", required=True, type=Path, help="Canonical JSONL manifest")
    parser.add_argument("--audit", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.out.resolve() == args.audit.resolve():
        parser.error("manifest and audit must have distinct paths")
    if args.dataset == "nod-eeg":
        from mindseye.datasets.nod_recordings import load_nod_recordings

        manifest, source = load_nod_recordings(args.root, [args.subject], range(1, 29))
    else:
        from mindseye.datasets.things_eeg2 import iter_recording_rows

        holdout = tuple(args.holdout.split("/"))
        if len(holdout) != 2:
            parser.error("--holdout must have the form session/run")
        manifest = RecordingManifest(tuple(
            Presentation(**r) for r in iter_recording_rows(
                args.root, args.subject, include_catch=True, holdout=holdout)))
        source = None
    if any(t.split == "test" for t in manifest.trials):
        raise ValueError("developer manifest contains test rows")
    histograms = {}
    for (_, _, split, _), count in manifest.repetition_counts().items():
        histograms.setdefault(split, Counter())[count] += 1
    manifest.write(args.out)
    write_json(args.audit, {
        "schema": 1, "dataset": args.dataset, "subject_id": args.subject,
        "manifest_sha256": sha256_file(args.out),
        "rows_by_split": dict(Counter(t.split for t in manifest.trials)),
        "recordings": len({t.recording_id for t in manifest.trials}),
        "repetitions_per_image_histogram": histograms,
        "source_audit": source,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
