#!/usr/bin/env python3
"""Stage 8.7 — can a live EEG stream improve its own reconstruction? The plan is `docs/STAGE8_7_PLAN.md`.

    python scripts/run_stage8_7.py --config configs/stage8_7.json --phase A --inventory-only
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def options() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--phase", required=True, choices=["A"])  # grows with the phases that exist
    p.add_argument("--inventory-only", action="store_true")
    p.add_argument("--out-dir", type=Path, default=Path("/workspace/things-eeg2/stage8_7"))
    p.add_argument("--scratch", type=Path, default=Path("/workspace/things-eeg2/stage8_0"))
    return p.parse_args()


def main() -> None:
    from mindseye.cache import sha256_file

    o = options()
    cfg = json.loads(o.config.read_text())
    if cfg["plan_sha256"] != sha256_file(ROOT / "docs/STAGE8_7_PLAN.md"):
        raise ValueError("the configuration belongs to another version of the plan")
    if not o.inventory_only:
        raise NotImplementedError("only the inventory of phase A exists so far")
    sys.argv = [sys.argv[0], "--phases", "inventory", "--out-dir", str(o.out_dir), "--scratch", str(o.scratch)]  # the older runners read the command line themselves
    import run_stage8_5  # noqa: F401  first: it has to be imported before the other runners
    import run_stage7_10 as s710
    import run_stage8_0 as s80
    import stage8_7_data as data

    args = s710.parse_args(["inventory"], s80.W / "stage8_7", s80.W / "stage8_0", __doc__)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data.inventory(data.Inventory(args, cfg), args.out_dir)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    main()
