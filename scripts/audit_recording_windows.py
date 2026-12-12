#!/usr/bin/env python3
"""Audit a shared continuous EEG manifest before feature extraction; never opens EEG."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mindseye.cache import sha256_file, write_json
from mindseye.datasets.recordings import RecordingManifest, WindowSpec


def audit_windows(manifest, spec, *, include_test=False, protect_validation=False):
    counts = defaultdict(Counter)
    adjacency = defaultdict(Counter)
    images = defaultdict(Counter)
    for w in manifest.windows(spec, protect_validation=protect_validation):
        t = w.trial
        if t.split == "test" and not include_test:
            continue
        key = (t.dataset, t.subject_id, t.split)
        counts[key][w.rejection or "eligible"] += 1
        if w.rejection is None:
            images[key][t.image_id] += 1
            adjacency[key][len(w.adjacent)] += 1
    return [
        {"dataset": dataset, "subject_id": subject, "split": split, "counts": dict(counts[key]),
         "eligible_repetitions_per_image_histogram": dict(Counter(images[key].values())),
         "eligible_adjacent_stimuli_histogram": dict(adjacency[key])}
        for key in sorted(counts)
        for dataset, subject, split in (key,)
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--window", nargs=2, metavar=("START_S", "STOP_S"), required=True, type=float)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--protect-validation", action="store_true",
                        help="Preserve all valid validation windows, purging overlapping training samples")
    args = parser.parse_args(argv)
    manifest = RecordingManifest.read(args.manifest)
    if any(t.official_split == "test" for t in manifest.trials):
        parser.error("use a development-only manifest; official test is not an input to this audit")
    spec = WindowSpec(*args.window)
    write_json(args.out, {"schema": 1, "manifest_sha256": sha256_file(args.manifest),
                          "protect_validation": args.protect_validation,
                          "window_s": args.window, "groups": audit_windows(
                              manifest, spec, protect_validation=args.protect_validation)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
