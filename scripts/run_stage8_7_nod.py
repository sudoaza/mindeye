#!/usr/bin/env python3
"""Stage 8.7, phase C — does the THINGS model read NOD, and do later windows of a longer presentation add anything?

    python scripts/run_stage8_7_nod.py --phases transfer --scratch /workspace/things-eeg2/stage8_0 --out-dir /workspace/things-eeg2/stage8_7

NOD shows an image for 800 ms, so windows that end 510 to 910 ms after its onset may all hold it. Training runs of sub-01 and sub-02 are used for fitting and,
three of them, for the choice of the epoch. Runs 7, 10, 23 and 26 are the development runs of Stage 8.1 and are scored once at the end. The confirmation and test
runs and sub-03 are not read. Only the global prediction is trained. The output directory is that of `run_stage8_7.py`; the caches are those of Stage 8.1.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import run_stage8_5 as s85  # first: it reads `--smoke` before the other runners are imported
import run_stage7_10 as s710
import run_stage8_0 as s80
import run_stage8_1_nod as nod
import run_stage8_4 as s84
import run_stage8_6 as s86
import numpy as np
import torch

from mindseye.cache import write_json
from mindseye.stage8_6_training import PEAKS
from mindseye.stage8_7_repeats import accumulation_allowed
from mindseye.stage8_nod import VALIDATION_RUNS
from mindseye.stage8_readout import CENTRE, VARIED
from mindseye.stage8_spatial import bootstrap, by_image
from mindseye.stage8_stream import WINDOW, window_quality
from mindseye.stage8_validity import retrieval_scores

SEEDS = (33, 34, 35)
CALIBRATION_RUNS = (6, 14, 19)  # training runs that only choose the epoch
LIVE = (510, 610, 710, 810, 910)  # the updates of one presentation, every 100 ms
LONG = {460: 0.10, 510: 0.20, 560: 0.10, 610: 0.15, 710: 0.15, 810: 0.15, 910: 0.15}
SWEEP = tuple(range(310, 1211, 50))
AGES = {"narrow": VARIED, "long": LONG}
PARENTS = {"R0": (1, None), "8.6": (8, "eight_s{}_b3_continued_b4")}
CENTRING_ROWS = 256
s86.EPOCHS[6] = 20
PEAKS |= {"attention": 1e-4, "projection": 1e-4, "lora": 1e-5, "affine": 1e-4}  # another data set with new participants needs larger steps


def _log(msg: str) -> None:
    print(f"[Stage8.7C {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def rows_of(run: s80.Runtime) -> dict[str, dict[str, np.ndarray]]:
    """Presentations whose windows at all timings are complete and clean. No image is in two parts."""
    out = []
    for i in run.nod:
        data = run.data[i]
        ev = data.events
        for r in np.unique(ev.rec).tolist():
            at = np.flatnonzero(ev.rec == r)
            start = [5 * np.round((ev.onset[at] + a - WINDOW) / 5).astype(int) for a in (min(SWEEP), max(SWEEP))]
            at = at[(start[0] >= s80.HISTORY_MS) & (start[1] + WINDOW <= 5 * data.signals[r].shape[1])]
            good = np.logical_and.reduce([window_quality(data.signals[r], 5 * np.round((ev.onset[at] + a - WINDOW) / 5).astype(int)) for a in SWEEP])
            out += [(i, r, int(ev.onset[j]), int(ev.image[j])) for j in at[good]]
    rows = dict(zip(("subject", "rec", "onset", "image"), np.array(out).T))
    part = np.where(np.isin(rows["rec"], VALIDATION_RUNS), "validation", np.where(np.isin(rows["rec"], CALIBRATION_RUNS), "calibration", "fit"))
    part[(part == "fit") & np.isin(rows["image"], rows["image"][part == "calibration"])] = "dropped"
    split = {k: s85._take(rows, np.flatnonzero(part == k)) for k in ("fit", "calibration", "validation")}
    if set(split["validation"]["image"]) & (set(split["fit"]["image"]) | set(split["calibration"]["image"])):
        raise ValueError("a validation image is in the training runs")
    return split


class NodJoint(s86.Joint):
    """The training loop of Stage 8.6 on NOD rows, with the global prediction only."""

    def __init__(self, base: s86.Joint) -> None:
        self.__dict__.update(base.__dict__)
        lab = self.lab
        lab.__dict__.pop("fit_tokens", None)
        for k in ("eeg", "subject", "validation_eeg", "validation_tokens"):
            self.__dict__.pop(k, None)
        nod.attach(argparse.Namespace(out_dir=s80.W / "stage8_1"), lab.run)
        self.rows, self.cached = rows_of(lab.run), False
        self.fit, self.val, self.last_heads = self.rows["fit"], self.rows["calibration"], {}
        fit = self.fit["subject"]
        self.some = s85._take(self.fit, np.concatenate([s85.hashed_order(np.flatnonzero(fit == i), "87/centre/")[:CENTRING_ROWS] for i in np.unique(fit)]))

    def begin(self, parent: str, seed: int) -> dict[str, Any]:
        """Readout and LoRA of the parent. The affines of the NOD participants match token statistics, without labels."""
        q, name = PARENTS[parent]
        state = self.start(q, seed)
        saved = torch.load(self.dir / f"{name.format(seed)}.pt", weights_only=True, map_location="cpu")["best"] if name else None
        if saved:
            state["student"].load_state_dict(saved["student"])
        state = self.adapted(state, True)
        if saved:
            with torch.no_grad():
                for n, p in state["ubm"].backbone.named_parameters():
                    if "lora_" in n:
                        p.copy_(saved["lora"][n])
        return state

    def batch(self, state: Mapping[str, Any], rows: torch.Tensor, age: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        y = self.lab.run.targets["dino"][torch.as_tensor(self.fit["image"][rows.cpu().numpy()], device=rows.device), 0]
        return self.encode(state, self.eeg[rows, age], self.subject[rows]), {"global": y}

    @torch.no_grad()
    def predict(self, state: Mapping[str, Any], rows: s85.Rows, ages: Sequence[int]) -> torch.Tensor:
        """`[timing, row, 768]` native predictions without the mean prediction of the participant at that timing, which comes from training rows."""
        run, net = self.lab.run, self.mode(state, False)["student"]

        def raw(p: s85.Rows, a: int) -> torch.Tensor:
            x, who = s84.cut(run, p, a).to(run.dev), torch.as_tensor(p["subject"], device=run.dev)
            return torch.cat([net(self.encode(state, x[s], who[s]))["global"] for s in s85._slices(len(x))]) * run.model.dino_scale[0]

        out = []
        for a in ages:
            z, seen = raw(rows, a), raw(self.some, a)
            for i in np.unique(rows["subject"]):
                z[torch.as_tensor(rows["subject"] == i, device=run.dev)] -= seen[torch.as_tensor(self.some["subject"] == i, device=run.dev)].mean(0)
            out.append(z)
        return torch.stack(out)

    def gallery(self, rows: s85.Rows) -> tuple[torch.Tensor, torch.Tensor]:
        """Centered native targets of the images in `rows`, and the place of every row in them."""
        run, (ids, at) = self.lab.run, np.unique(rows["image"], return_inverse=True)
        return (run.targets["dino"][torch.as_tensor(ids, device=run.dev), 0] - run.nod_target_mean["dino"][0]) * run.model.dino_scale[0], torch.as_tensor(at, device=run.dev)

    def scores(self, state: Mapping[str, Any]) -> tuple[dict[str, float], dict[str, torch.Tensor]]:
        """On the calibration runs, for the timings that are trained."""
        bank, at = self.gallery(self.val)
        v = {a: by_image(retrieval_scores(z, bank, at)["pairwise"], at, len(bank)) for a, z in zip(self.ages, self.predict(state, self.val, tuple(self.ages)))}
        s = {"global": float(torch.stack(list(v.values())).mean()), "global aligned": float(v[CENTRE].mean())}
        return s | dict.fromkeys(("spatial", "spatial aligned", "semantics", "appearance", "l06"), 0.0), {f"pairwise @ {a}": w for a, w in v.items()}


def transfer(joint: NodJoint, out: Path) -> None:
    count = {k: {joint.lab.run.names[i]: int((v["subject"] == i).sum()) for i in np.unique(v["subject"])} | {"images": len(np.unique(v["image"]))} for k, v in joint.rows.items()}
    _log(f"rows {count}")
    curves: dict[str, list[torch.Tensor]] = {}
    fused: dict[str, list[torch.Tensor]] = {}
    chosen: dict[str, list[float]] = {}
    runs: dict[str, Any] = {}
    val = joint.rows["validation"]
    bank, at = joint.gallery(val)
    score = lambda z: by_image(retrieval_scores(z, bank, at)["pairwise"], at, len(bank))  # noqa: E731

    def measure(label: str, state: Mapping[str, Any]) -> None:
        z = joint.predict(state, val, SWEEP)
        curves.setdefault(label, []).append(torch.stack([score(v) for v in z]))
        live = z[[SWEEP.index(a) for a in LIVE]]
        fused.setdefault(label, []).append(torch.stack([score(live[: k + 1].mean(0)) for k in range(len(LIVE))]))
        cal, place = joint.gallery(joint.val)
        chosen.setdefault(label, []).append(float(retrieval_scores(joint.predict(state, joint.val, LIVE).mean(0), cal, place)["pairwise"].mean()))

    for parent in PARENTS:
        for seed in SEEDS[: 1 if parent == "R0" else None]:
            measure(f"{parent}, zero-shot", joint.begin(parent, seed))
        for name, ages in AGES.items():
            joint.ages = ages
            joint.__dict__.pop("eeg", None)
            for seed in SEEDS:
                state = joint.begin(parent, seed)
                joint.reference = joint.scores(state)[0]
                r = joint.block(f"nod_{parent}_{name}_s{seed}", state, 6, seed, {"global": 1.0})
                runs[f"{parent}, {name}, seed {seed}"] = {k: r[k] for k in ("used", "checks", "seconds")}
                measure(f"{parent}, {name}", state)
                torch.cuda.empty_cache()
    mean = {k: torch.stack(v).mean(0) for k, v in curves.items()}
    both = {k: torch.stack(v).mean(0) for k, v in fused.items()}
    best = max((k for k in chosen if "zero" not in k), key=lambda k: float(np.mean(chosen[k])))
    place = [SWEEP.index(a) for a in LIVE]
    report: dict[str, Any] = {"schema": "stage8_7_nod_v1", "zero_sealed_access": True, "sub_03_read": False, "rows": count, "calibration_runs": CALIBRATION_RUNS, "peaks": PEAKS, "ages": AGES, "runs": runs,
                              "calibration, mean of the updates": chosen, "chosen on calibration runs": best, "models": {}}
    for k, v in mean.items():
        report["models"][k] = {"by timing": {str(a): bootstrap(v[j]) for j, a in enumerate(SWEEP)}, "510 ms": bootstrap(v[place[0]]), "later updates, 610 to 910 ms": bootstrap(v[place[1:]].mean(0)),
                               "mean of the first k updates": [bootstrap(q) for q in both[k]], "all updates minus the first": bootstrap(both[k][-1] - both[k][0]),
                               "all updates minus the mean of single ones": bootstrap(both[k][-1] - v[place].mean(0))}
    live = lambda k: mean[k][place].mean(0)  # noqa: E731
    report["differences"] = {f"{a} - {b}": {"510 ms": bootstrap(mean[a][place[0]] - mean[b][place[0]]), "mean of the updates": bootstrap(both[a][-1] - both[b][-1]), "single updates": bootstrap(live(a) - live(b))}
                             for a, b in (("8.6, zero-shot", "R0, zero-shot"), ("8.6, narrow", "R0, narrow"), ("8.6, long", "R0, long"), ("8.6, long", "8.6, narrow"), ("R0, long", "R0, narrow"))}
    m = report["models"][best]
    report["accumulation may start"] = accumulation_allowed(m["mean of the first k updates"][-1], m["later updates, 610 to 910 ms"])
    write_json(out / "nod.json", s710._json_safe(report))
    for k, v in report["models"].items():
        _log(f"{k}: " + " ".join(f"{a}:{100 * q['mean']:.1f}" for a, q in v["by timing"].items()) + "; first k updates " + " ".join(f"{100 * q['mean']:.1f}" for q in v["mean of the first k updates"]))
    _log(f"chosen {best}; accumulation may start: {report['accumulation may start']}")


def main() -> None:
    args = s710.parse_args(["transfer"], s80.W / "stage8_7", s80.W / "stage8_0", __doc__)
    args.subjects, args.smoke = list(s710.STAGE7_1_TRAIN_SUBJECTS)[:2], True  # the shared loader reads `smoke` as "two subjects"
    lab = s85.Lab(argparse.Namespace(**vars(args) | {"out_dir": s86.PARENT_DIR}))
    transfer(NodJoint(s86.Joint(lab, args.out_dir)), args.out_dir)


if __name__ == "__main__":
    main()
