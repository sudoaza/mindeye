#!/usr/bin/env python3
"""Stage 8.8 — which visual target can EEG predict, at which resolution and with how many dimensions? The plan is `docs/STAGE8_8_PLAN.md`.

    python scripts/stage8_8.py --phase A B C D --parent-dir /tmp/out/b [--smoke]

Phases C and D read the streams, the frozen direct models and the disjoint passes of Stage 8.7 F, so that every representation sees the same windows.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def options() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase", required=True, nargs="+", choices=["A", "B", "C", "D", "checks", "strength"])
    p.add_argument("--config", type=Path, default=ROOT / "configs/stage8_8.json")
    p.add_argument("--parent-config", type=Path, default=ROOT / "configs/stage8_7.json")
    p.add_argument("--parent-dir", type=Path, required=True, help="the --out-dir of Stage 8.7")
    p.add_argument("--out-dir", type=Path, default=Path("/workspace/things-eeg2/stage8_8"))
    p.add_argument("--scratch", type=Path, default=Path("/workspace/things-eeg2/stage8_0"))
    p.add_argument("--name", default="main", help="directory of the run below --out-dir")
    p.add_argument("--sets", nargs="+", default=["THINGS", "NOD"], choices=["THINGS", "NOD"], help="for C and checks; the windows are those of both")
    p.add_argument("--smoke", action="store_true", help="fit recordings only, few windows; own directory")
    return p.parse_args()


def main() -> None:
    from mindseye.cache import digest, write_json
    from mindseye.stage8_7_config import load

    o = options()
    cfg, parent = json.loads(o.config.read_text()), load(o.parent_config, ROOT / "docs/STAGE8_7_PLAN.md")
    sys.argv = [sys.argv[0], "--phases", "inventory", "--out-dir", str(o.parent_dir), "--scratch", str(o.scratch)]  # the older runners read the command line themselves
    import run_stage8_5  # noqa: F401  first: it has to be imported before the other runners
    import run_stage7_10 as s710
    import run_stage8_0 as s80
    import stage8_7_data as data
    import stage8_7_evidence as evidence
    import stage8_8_phases as phases

    args = s710.parse_args(["inventory"], s80.W / "stage8_7", s80.W / "stage8_0", __doc__)
    out = o.out_dir / ("smoke" if o.smoke else o.name)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / f"effective_{digest(cfg)[:8]}.json", {"configuration": cfg, "phases": o.phase, "sets": o.sets, "smoke": o.smoke, "parent": str(o.parent_dir), "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    work = phases.Work(evidence.laboratory(args), data.Inventory(args, parent), args, cfg, o.out_dir, out, o.smoke, o.sets)
    for name in o.phase:
        work.run(name)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    main()
