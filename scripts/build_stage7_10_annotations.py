#!/usr/bin/env python3
"""Stage 7.10A — build and freeze the THINGS semantic annotation CSVs (CPU only, no model outputs)."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from mindseye.cache import digest, write_json
from mindseye.stage7_10_annotations import (
    CONCEPT_FIELDS,
    FLAGS,
    SOURCE_SHA256,
    STIMULUS_FIELDS,
    build_annotations,
    load_official_tables,
    write_annotation_csv,
)

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--meta-dir", type=Path, required=True, help="Directory holding the pinned official TSV files")
    p.add_argument("--cohort-json", type=Path, default=ROOT / "docs/assets/stage7_7/phase_b_conditioning_audit.json")
    p.add_argument("--out-dir", type=Path, default=ROOT / "docs/assets/stage7_10")
    args = p.parse_args()

    sel = json.loads(args.cohort_json.read_text(encoding="utf-8"))["stratified_selection"]
    cohort, concepts = build_annotations(load_official_tables(args.meta_dir), sel["selected_ids"])
    freeze = {
        "schema": "stage7_10_annotation_freeze_v1",
        "source_sha256": SOURCE_SHA256,
        "cohort_ids_digest": sel["selected_ids_digest"],
        "cohort_order_digest": digest(sel["selected_ids"]),
        "corrected_semantic_annotations.csv": write_annotation_csv(
            args.out_dir / "corrected_semantic_annotations.csv", cohort, STIMULUS_FIELDS
        ),
        "things_concept_annotations.csv": write_annotation_csv(
            args.out_dir / "things_concept_annotations.csv", concepts, CONCEPT_FIELDS
        ),
        "cohort_supercategory_counts": dict(collections.Counter(r["supercategory"] or "(blank)" for r in cohort)),
        "cohort_flag_counts": {
            f: {str(k): v for k, v in collections.Counter(r[f] for r in cohort).items()} for f in FLAGS
        },
    }
    write_json(args.out_dir / "annotation_freeze.json", freeze)
    print(json.dumps(freeze, indent=1))


if __name__ == "__main__":
    main()
