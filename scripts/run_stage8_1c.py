#!/usr/bin/env python3
"""Stage 8.1c — DINO layer 6 as the primary EEG target, layer 12 refined from predicted layer 6, corrected flow weighting.

    python scripts/run_stage8_1c.py --phases reference --smoke --scratch /workspace/things-eeg2/stage8_0 --out-dir /workspace/things-eeg2/stage8_1

NOD sub-01 with the initialization, training windows, schedule and validation windows of Stage 8.1b. `reference` measures the
existing layer 6 head and the finished 8.1b model, including its generated images. `control` changes only the DINO loss of
8.1b, not even the scale of the layer 6 targets, and repeats its eight warmup epochs. `train` is the complete change, without generated-image feedback. `report` compares them image by image.
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from typing import Any

import run_stage7_10 as s710  # sets thread limits and sys.path before torch is used
import run_stage8_0 as s80
import run_stage8_1 as s81
import run_stage8_1_nod as nod
import run_stage8_1b as s81b
import torch

from mindseye.cache import write_json
from mindseye.stage8_inmortal import InmortalConfig
from mindseye.stage8_training import paired, summarize

CONTROL = replace(s81b.CONFIG, dino_loss="denoising")
CONFIG = replace(
    CONTROL, l06_conditioning="context", image_feedback=False,
    loss_weights={"l06_cosine": 1.0, "l06_retrieval": 0.5, "l06_spatial_cosine": 0.25, "l06_mse": 0.10, "dino_velocity": 1.0, "dino_cosine": 0.5,
                  "dino_retrieval": 0.25, "ubm_velocity": 0.25, "ubm_repeat": 0.025, "clip": 0.0},
    learning_rates=dict(s81b.CONFIG.learning_rates) | {"l06_global": 3e-5, "l06_spatial": 1e-5, "l06_conditioning": 1e-4, "dino_diffusion": 1e-4})
CORRECTED = replace(  # after the review: the denoiser keeps its full residual and rate, layer 6 has its own term and opens to layer 12 later
    CONFIG, l06_conditioning="residual", l06_gradient=(0.0, 0.0, 0.25, 0.25, 1.0),
    learning_rates=dict(CONFIG.learning_rates) | {"dino_diffusion": InmortalConfig().learning_rates["dino_diffusion"]})
RUNS = {"reference": s81b.CONFIG, "control": CONTROL, "train": CONFIG, "final": CONFIG, "corrected": CORRECTED}
RESCALED = {"train": ("l06",), "final": ("l06",)}  # targets of the training loss; scoring always uses the original scale
PRIMARY = "active_1/global_pairwise_deployable"  # 375-625 ms, as in 8.1b
SPATIAL = "active_1/spatial_pairwise_deployable"
SPATIAL_MARGIN = 0.01  # largest loss of spatial identification that counts as unchanged, fixed before the run


def reference(args: Any, run: s80.Runtime) -> None:
    s81b.restore(run, torch.load(args.out_dir / "nod/only_last.pt", weights_only=True))
    nod.evaluate(args, run, "c_reference", decode=True)


def control(args: Any, run: s80.Runtime) -> None:
    warmup = [p for p in s81b.PLAN if p == "warmup"]
    s81b.fit(args, run, "c_control", warmup, [len(warmup) - 1])


def train(args: Any, run: s80.Runtime) -> None:
    s81b.fit(args, run, "c", s81b.PLAN, s81b.MEASURED_EPOCHS)
    nod.evaluate(args, run, "c_final", decode=True)


def final(args: Any, run: s80.Runtime) -> None:
    """Score the finished model again."""
    s81b.restore(run, torch.load(args.out_dir / "nod/c_last.pt", weights_only=True))
    nod.evaluate(args, run, "c_final", decode=True)


def corrected(args: Any, run: s80.Runtime) -> None:
    s81b.fit(args, run, "c_corrected", s81b.PLAN, s81b.MEASURED_EPOCHS)
    nod.evaluate(args, run, "c_corrected_final", decode=True)


def report(args: Any) -> None:
    load = lambda stage: torch.load(args.out_dir / f"nod/details_{stage}.pt", weights_only=True)  # noqa: E731
    new, old = load("c_final"), load("c_reference")
    if not torch.equal(new["ids"], old["ids"]):
        raise ValueError("the validation images differ")
    new, old, geometry = new["details"], old["details"], json.loads((args.out_dir / "nod/eval_c_final.json").read_text())["collapse"]
    score = lambda d, name, key=PRIMARY: summarize({"v": d[name][key]})["v"]  # noqa: E731
    change = lambda a, x, b, y, key=PRIMARY: paired({"v": a[x][key]}, {"v": b[y][key]})["v"]  # noqa: E731
    l06, l12 = score(new, "inmortal:l06"), score(new, "inmortal")
    shuffled, gain = change(new, "inmortal:l06", new, "shuffled_inmortal:l06"), change(new, "inmortal", old, "inmortal")
    spatial = {k: change(new, f"inmortal{k}", old, f"inmortal{k}", SPATIAL) for k in ("", ":l06")}
    denoising = geometry["l12_global"]["output_minus_gated_input"]
    out = {
        "schema": "stage8_1c_report_v1", "primary": PRIMARY, "spatial_margin": SPATIAL_MARGIN,
        "criteria": {
            "l06_pairwise_at_least_57": {"value": l06, "met": l06["mean"] >= 0.57},
            "l06_above_shuffled": {"value": shuffled, "met": shuffled["low"] > 0},
            "l12_pairwise_at_least_55": {"value": l12, "met": l12["mean"] >= 0.55},
            "l12_better_than_8_1b": {"value": gain, "met": gain["difference"] > 0, "interval_above_zero": gain["low"] > 0},
            "global_output_mse_below_gated_input": {"value": denoising, "met": denoising["difference"] < 0, "interval_below_zero": denoising["high"] < 0},
            "spatial_not_degraded": {"value": spatial, "met": all(v["difference"] >= -SPATIAL_MARGIN for v in spatial.values())}},
        "generated_images": {"8_1c": score(new, "inmortal:image"), "8_1b": score(old, "inmortal:image"), "8_1c_minus_8_1b": change(new, "inmortal:image", old, "inmortal:image"),
                             "8_1c_minus_shuffled": change(new, "inmortal:image", new, "shuffled_inmortal:image")},
        "existing_l06_head": {"pretrained": score(old, "pretrained_readout:l06"), "after_8_1b": score(old, "inmortal:l06"),
                              "after_8_1b_minus_shuffled": change(old, "inmortal:l06", old, "shuffled_inmortal:l06"), "8_1c_minus_8_1b": change(new, "inmortal:l06", old, "inmortal:l06")},
    }
    out["stages"] = {n: {k: score(d, f"inmortal{k}") for k in (":l06", ":readout", ":gate", "", ":image")} | {
        f"{a or 'output'} minus {b}": change(d, f"inmortal{a}", d, f"inmortal{b}") for a, b in ((":gate", ":readout"), ("", ":gate"), (":image", ""))}
        for n, d in (("8_1b", old), ("8_1c", new))}
    if (args.out_dir / "nod/details_c_control_epoch_7.pt").exists():
        flow, before, after = (load(k)["details"] for k in ("c_control_epoch_7", "only_epoch_7", "c_epoch_7"))
        out["after_warmup"] = {m: {"8_1b": score(before, m), "flow_only": score(flow, m), "8_1c": score(after, m),
                                   "flow_only_minus_8_1b": change(flow, m, before, m), "8_1c_minus_flow_only": change(after, m, flow, m)} for m in ("stateless", "recurrent")}
    write_json(args.out_dir / "nod/c_report.json", s710._json_safe(out))
    s81._log(f"report {out}")


PHASES = {"reference": reference, "control": control, "train": train, "final": final, "corrected": corrected, "report": report}


def main() -> None:
    args = s710.parse_args(PHASES, s80.W / "stage8_1", s80.W / "stage8_0", __doc__)
    args.subjects = list(s710.STAGE7_1_TRAIN_SUBJECTS)[: 2 if args.smoke else None]
    if len(set(args.phases) & set(RUNS)) > 1:
        raise SystemExit("every phase with a model starts from its own weights: one per process")
    for name in args.phases:
        t0 = time.time()
        if name in RUNS:
            run = s81.load_runtime(args, RUNS[name])
            nod.attach(args, run, (s81b.SUBJECT,), rescaled=RESCALED.get(name, ()))
            PHASES[name](args, run)
        else:
            report(args)
        s81._log(f"{name} finished in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
