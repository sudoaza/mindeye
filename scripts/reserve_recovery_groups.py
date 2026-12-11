#!/usr/bin/env python3
"""Metadata-only NOD development/confirmation reservation. Does not fetch or score EEG."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen

SOURCE = "https://s3.amazonaws.com/openneuro.org/ds005811/derivatives/detailed_events"
SUBJECTS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 30]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    manifests, data = {}, {}
    for sub in SUBJECTS:
        ident = f"sub-{sub:02}"
        with urlopen(f"{SOURCE}/{ident}_events.csv", timeout=30) as resp:
            payload = resp.read()
        rows = [r for r in csv.DictReader(io.StringIO(payload.decode())) if
                r["event_name"] == "stim_on" and r["task"] == "ImageNet"]
        if not rows or any(int(r["subject"]) != sub for r in rows):
            raise ValueError(f"{ident}: invalid event rows")
        data[sub] = [(int(r["session"][-2:])*8 - 8 + int(r["run"]), r["image_id"]) for r in rows]
        manifests[ident] = {"csv_sha256": hashlib.sha256(payload).hexdigest(),
                            "runs": len({n for n, _ in data[sub]}), "presentations": len(rows),
                            "image_ids": len({i for _, i in data[sub]})}
    old = {i for sub in range(1, 10) for _, i in data[sub]}
    holdout = sorted({i for _, i in data[30]} - old)
    if not holdout:
        raise ValueError("no image-ID-disjoint confirmation candidates")
    # Exact IDs only. Byte/perceptual deduplication can REMOVE candidates, never add them.
    by_n = {}
    for count in (1, 3, 6, 9):
        trial_rows = [p for s in range(1, count+1) for p in data[s]]
        validation = {i for r, i in trial_rows if 25 <= r <= 28}
        excluded = {i for r, i in trial_rows if r >= 25}
        train = [i for r, i in trial_rows if r <= 24 and i not in excluded]
        by_n[count] = {"train_rows_excluding_all_val_and_exploratory_ids": len(train),
                       "unique_train_images": len(set(train)), "unique_validation_images": len(validation)}
    report = {"source": SOURCE, "subjects": manifests, "training_coverage_metadata_only": by_n,
              "reserved_subject": "sub-30", "prior_paired_subjects": "sub-01 through sub-09",
              "reserved_image_ids": holdout,
              "scope": "Reserved from EEG development. Existing full-bank distractor scores used all NOD JPEGs; "
                       "this is not a never-scored image bank. Confirm prior exposure and duplicate groups before final use."}
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.output.exists() and json.loads(args.output.read_text()) != json.loads(json.dumps(report)):
        raise ValueError("upstream metadata changed; do not silently replace the reservation")
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"reserved {len(holdout)} sub-30 image IDs; development training census: {by_n}")


if __name__ == "__main__":
    main()
