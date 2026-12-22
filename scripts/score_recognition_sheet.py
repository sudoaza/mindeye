#!/usr/bin/env python3
"""Score a filled `recognition_form.csv` against its key: python scripts/score_recognition_sheet.py <directory>."""

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mindseye.stage7_11_global import score_recognition_sheet

root = Path(sys.argv[1])
with (root / "recognition_form.csv").open(encoding="utf-8") as fh:
    answers = {int(r["item"]): r["your_answer"] for r in csv.DictReader(fh)}
print(json.dumps(score_recognition_sheet(answers, json.loads((root / "recognition_key.json").read_text())["items"]), indent=2))
