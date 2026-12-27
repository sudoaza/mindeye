#!/usr/bin/env python3
"""Stage 8.7 — can a live EEG stream improve its own reconstruction? The plan is `docs/STAGE8_7_PLAN.md`.

    python scripts/run_stage8_7.py --config configs/stage8_7.json --phase A --inventory-only
    python scripts/run_stage8_7.py --config configs/stage8_7.json --phase A --preflight --second-copy /path/to/eight_s33_b3_continued_b4.pt
    python scripts/run_stage8_7.py --config configs/stage8_7.json --phase A --repeats
    python scripts/run_stage8_7.py --config configs/stage8_7.json --phase A --pixels
    python scripts/run_stage8_7.py --config configs/stage8_7.json --phase B
    python scripts/run_stage8_7.py --config configs/stage8_7.json --phase C
    python scripts/run_stage8_7.py --config configs/stage8_7.json --phase D
    python scripts/run_stage8_7.py --config configs/stage8_7.json --phase D --interventions
    python scripts/run_stage8_7.py --config configs/stage8_7.json --phase E --smoke
    python scripts/run_stage8_7.py --config configs/stage8_7.json --phase E [--nod-only] [--only E1]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def options() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--phase", required=True, choices=["A", "B", "C", "D", "E", "F"])  # grows with the phases that exist
    part = p.add_mutually_exclusive_group()
    part.add_argument("--inventory-only", action="store_true")
    part.add_argument("--preflight", action="store_true")
    part.add_argument("--repeats", action="store_true")
    part.add_argument("--pixels", action="store_true")
    part.add_argument("--inherited", action="store_true", help="needs the report of B in the same --out-dir")
    p.add_argument("--interventions", action="store_true", help="D: only the changed inputs, with the rules that D chose")
    p.add_argument("--smoke", action="store_true", help="E, F: a few steps on fit recordings")
    p.add_argument("--nod-only", action="store_true", help="E: no THINGS updates in the training; a deviation from the plan with an own directory")
    p.add_argument("--only", choices=["E1", "E2"], nargs="*", default=[], help="E: stop after E1")
    p.add_argument("--report-only", action="store_true", help="E: finished trainings only; stops if one is missing")
    p.add_argument("--arm", choices=["F-D", "F-U"], help="F: which level, with its deterministic control")
    p.add_argument("--exploratory", type=int, default=0, metavar="EPOCH", help="E: only a report about the first, stopped training, with the weights of this epoch")
    p.add_argument("--seed", type=int, default=33)
    p.add_argument("--second-copy", type=Path, help="another durable copy of E86, for the reload test")
    p.add_argument("--out-dir", type=Path, default=Path("/workspace/things-eeg2/stage8_7"))
    p.add_argument("--scratch", type=Path, default=Path("/workspace/things-eeg2/stage8_0"))
    return p.parse_args()


def main() -> None:
    from mindseye.stage8_7_config import load

    o = options()
    cfg = load(o.config, ROOT / "docs/STAGE8_7_PLAN.md")
    if (o.phase == "A") != (o.inventory_only or o.preflight or o.repeats or o.pixels or o.inherited):
        raise ValueError("phase A needs one of its five parts, the other phases take none")
    if (o.interventions and o.phase != "D") or (o.smoke and o.phase not in ("E", "F")) or bool(o.arm) != (o.phase == "F") or ((o.nod_only or o.only or o.report_only or o.exploratory) and o.phase != "E"):
        raise ValueError("an option belongs to another phase")
    if o.exploratory and (o.smoke or o.nod_only or o.only):
        raise ValueError("the exploratory report takes no other option")
    if o.preflight and not o.second_copy:
        raise ValueError("the reload test needs --second-copy")
    sys.argv = [sys.argv[0], "--phases", "inventory", "--out-dir", str(o.out_dir), "--scratch", str(o.scratch)]  # the older runners read the command line themselves
    import run_stage8_5  # noqa: F401  first: it has to be imported before the other runners
    import run_stage7_10 as s710
    import run_stage8_0 as s80
    import stage8_7_data as data

    args = s710.parse_args(["inventory"], s80.W / "stage8_7", s80.W / "stage8_0", __doc__)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    inv = data.Inventory(args, cfg)
    if o.inventory_only:
        data.inventory(inv, args.out_dir)
        return
    import stage8_7_evidence as evidence

    if o.phase == "B":
        import stage8_7_direct as direct

        joint = direct.Direct(evidence.laboratory(args), inv, args.out_dir)
        direct.direct(joint, args.out_dir)
        return
    if o.phase == "C":
        import stage8_7_sustained as sustained

        sustained.sustained(evidence.laboratory(args), inv, args.out_dir)
        return
    if o.phase == "D":
        import stage8_7_history as simple_history

        (simple_history.corrected if o.interventions else simple_history.simple)(evidence.laboratory(args), inv, args.out_dir)
        return
    if o.phase == "E":
        import stage8_7_recurrent as recurrent

        recurrent.recurrent(evidence.laboratory(args), inv, args.out_dir, args, o.seed, o.smoke, o.nod_only, o.only, o.report_only, o.exploratory)
        return
    if o.phase == "F":
        import stage8_7_diffusion as diffusion

        diffusion.diffusion(evidence.laboratory(args), inv, args.out_dir, args, o.seed, o.arm, o.smoke)
        return
    joint = evidence.s86.Joint(evidence.laboratory(args), evidence.HOME)
    if o.preflight:
        evidence.preflight(joint, inv, args.out_dir, o.second_copy)
    elif o.inherited:
        evidence.inherited(joint, inv, args.out_dir)
    elif o.pixels:
        evidence.pixels(joint, inv, args.out_dir)
    else:
        evidence.repeats(joint, inv, args.out_dir)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    main()
