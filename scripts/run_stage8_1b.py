#!/usr/bin/env python3
"""Stage 8.1b — can NOD sub-01 be decoded at all? Unchanged architecture, NOD only, original pretrained weights.

    python scripts/run_stage8_1b.py --phases identity native baseline train --smoke --scratch /workspace/things-eeg2/stage8_0 --out-dir /workspace/things-eeg2/stage8_1

`identity` compares file contents of training and validation images across subjects and data sets. `native` caches sub-01
without interpolation. `baseline` trains the Stage 6 decoder on frozen UBM tokens of three preprocessings, same trials.
`flow` measures the DINO flow of the THINGS checkpoint. `train` is the NOD-only run; its last epoch is the result.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import run_stage7_10 as s710  # sets thread limits and sys.path before torch is used
import run_stage8_0 as s80
import run_stage8_1 as s81
import run_stage8_1_nod as nod
import benchmark_stage6_nod_curves as s6
import numpy as np
import torch
from safetensors.torch import load_file

from mindseye.cache import digest, sha256_file, write_json
from mindseye.stage6_2_rae import set_ubm_lora_trainable
from mindseye.stage8_inmortal import MODES, InmortalConfig, RepeatMemory
from mindseye.stage8_nod import TRAIN_RUNS, VALIDATION_RUNS
from mindseye.stage8_stream import batches
from mindseye.stage8_training import load_checkpoint, save_checkpoint

SUBJECT = "sub-01"
STAGE5_NOD = s80.W / "stage5-nod"
BASELINE_SEEDS = (33, 34, 35)
PLAN, SPATIAL_FROZEN = ["warmup"] * 8 + ["online"] * 2, 2
MEASURED_EPOCHS = (3, 7)  # without image level; the full evaluation follows the last epoch
CONFIG = InmortalConfig(
    image_input=True,
    image_feedback=True,
    accumulation=1,  # 2,250 trials give few batches
    loss_weights=dict(InmortalConfig().loss_weights) | {"clip": 0.0},  # its bank is reproduced with 94% explained variance only
    learning_rates=dict(InmortalConfig().learning_rates) | {"dino_global": 1e-5, "dino_spatial": 2e-6},
)


def image_files(args: Any) -> dict[tuple[str, str], dict[str, str]]:
    """`(data set, split) -> image -> path` over all subjects. Reserved and sealed THINGS images stay closed."""
    train, validation = nod.split_images()
    t = torch.load(args.scratch / "targets.pt", weights_only=True)
    role = t["role"].numpy()
    parts = {("nod", "train"): {i: str(nod.NOD_ROOT / "stimuli/ImageNet" / f"{i}.JPEG") for i in train},
             ("nod", "validation"): {i: str(nod.NOD_ROOT / "stimuli/ImageNet" / f"{i}.JPEG") for i in validation}}
    for part, names in (("train", ("train_fit", "unused")), ("validation", ("dev_select",))):
        codes = [s80.ROLE[n] for n in names]
        parts["things", part] = {i: p for i, p in t["paths"].items() if role[int(i.removeprefix("stim-train")) - 1] in codes}
    return parts


def identity(args: Any) -> None:
    """Byte-identical files in training and validation, over all subjects and both data sets."""
    parts = image_files(args)
    files = [(key, i, p) for key, images in parts.items() for i, p in images.items()]
    with ThreadPoolExecutor(32) as pool:
        hashes = list(pool.map(lambda f: hashlib.sha256(Path(f[2]).read_bytes()).hexdigest(), files))
    where = defaultdict(list)
    for (key, i, _), h in zip(files, hashes):
        where[h].append(("/".join(key), i))
    same = [v for v in where.values() if len(v) > 1]
    crossing = [v for v in same if len({k.split("/")[1] for k, _ in v}) > 1]
    write_json(args.out_dir / "nod/identity.json", {
        "schema": "stage8_1b_identity_v1", "images": {"/".join(k): len(v) for k, v in parts.items()}, "identical_files": same,
        "identical_files_in_training_and_validation": crossing, "not_opened": "reserved and sealed THINGS images, NOD sub-03, NOD runs 8, 9, 24, 25, 27-32"})
    s81._log(f"{len(files)} image files, {len(same)} groups of identical files, {len(crossing)} across training and validation")
    if crossing:
        raise ValueError(f"identical files in training and validation: {crossing[:5]}")


def native(args: Any) -> None:
    rows = nod.cache_runs(args, args.out_dir / "nod/causal_native", (SUBJECT,), native=True)
    write_json(args.out_dir / "nod/recordings_native.json", {"schema": "stage8_1_nod_cache_v1", "reference": "average of the 62 electrodes", "recordings": rows})


def _published(args: Any) -> tuple[dict[tuple[int, str], np.ndarray], dict[str, torch.Tensor], dict[str, np.ndarray]]:
    """Stage 6 inputs of the permitted runs: `(run, image) -> window`, electrode positions, image targets."""
    old = s6._load_cache(STAGE5_NOD / "neuro-cache" / f"nod-eeg_{SUBJECT}_auto-split_s0_d0.5.json", STAGE5_NOD / "visual-cache", "cuda")
    windows = {}
    for rows, x in ((old["meta"]["train_rows"], old["train_x"]), (old["meta"]["val_holdout_rows"], old["val_x"])):
        for row, w in zip(rows, x, strict=True):
            session, run = row["recording_id"][-2:]  # "ses-ImageNet01", "1"
            number = 8 * (int(session[-2:]) - 1) + int(run)
            if number in nod.RUNS[SUBJECT]:
                windows[number, row["image_id"]] = w
    return windows, dict(zip(old["meta"]["channels"], old["pos"])), old["targets"]


def baseline(args: Any) -> None:
    """Window 0 to 500 ms after onset. Shuffled image labels show what the choice of the best epoch on the validation set gives by itself."""
    published, position, targets = _published(args)
    things = json.loads(args.sub01_s5_neuro_cache_json.read_text())
    names = json.loads((args.out_dir / "nod/recordings_native.json").read_text())["recordings"][0]["names"]
    inputs: dict[str, dict[tuple[int, str], np.ndarray]] = {"published_zero_phase": published, "causal_native": {}, "causal_things_montage": {}}
    for name, folder in (("causal_native", "causal_native"), ("causal_things_montage", "causal")):
        for r in nod.RUNS[SUBJECT]:
            x = load_file(str(args.out_dir / "nod" / folder / f"{SUBJECT}_{r:02d}.safetensors"))["x"]
            for onset, i in zip(*nod._presentations(SUBJECT, r)):
                first = round(int(onset) / 5)
                if onset >= s80.HISTORY_MS and first + 100 <= x.shape[1]:
                    inputs[name][r, i] = x[:, first : first + 100]
    where = {"published_zero_phase": torch.stack(list(position.values())), "causal_native": torch.stack([position[n] for n in names]),
             "causal_things_montage": load_file(things["safetensors_path"])["channel_positions_mni_m"].float()}
    keys = sorted(set.intersection(*(set(v) for v in inputs.values())))
    split = {part: [k for k in keys if k[0] in runs] for part, runs in (("train", TRAIN_RUNS), ("validation", VALIDATION_RUNS))}
    s81._log(f"baseline trials { {k: len(v) for k, v in split.items()} } of { {k: len(v) for k, v in inputs.items()} }")
    ids, dev, rows = {k: [i for _, i in v] for k, v in split.items()}, torch.device("cuda"), []
    own = torch.load(args.out_dir / "nod/targets.pt", weights_only=True)
    kinds = {"dinov2_large": targets} | {k: dict(zip(own["ids"], own[v][:, 0].float().numpy())) for k, v in (("base_rae_global", "dino"), ("base_l06_global", "l06"))}
    for name, kind in (*((n, "dinov2_large") for n in inputs), *(("causal_things_montage", k) for k in kinds if k != "dinov2_large")):
        x = {k: torch.stack([inputs[name][q] for q in v]) for k, v in split.items()}
        tokens = {k: s6._extract_frozen_tokens_once(v, where[name], dev) for k, v in x.items()}
        for seed in BASELINE_SEEDS:
            for labels in ("true", "shuffled"):
                shown = ids["train"] if labels == "true" else np.random.default_rng(seed).permutation(ids["train"]).tolist()
                r = s6._train_and_eval_run(
                    label=f"{name}, {kind}, {labels} labels, seed {seed}", train_x=x["train"], train_ids=shown, val_x=x["validation"], val_ids=ids["validation"],
                    pos_single=where[name], raw_targets=kinds[kind], preset="frozen_no-agg_attentive", batch_size=64, adapt_lr=1e-4, max_epochs=25, patience=8,
                    seed=seed, device=dev, frozen_cache={"tr_tok": tokens["train"], "va_tok": tokens["validation"]})
                rows.append({"input": name, "target": kind, "labels": labels, "seed": seed, "best_epoch": r["best_epoch"], "pairwise": r["full_gallery"]["pairwise_identification"]})
    groups = defaultdict(list)
    for r in rows:
        groups[f"{r['input']}, {r['target']}, {r['labels']} labels"].append(r["pairwise"])
    table = {k: {"mean": float(np.mean(v)), "min": min(v), "max": max(v)} for k, v in groups.items()}
    write_json(args.out_dir / "nod/baseline.json", {
        "schema": "stage8_1b_baseline_v1", "trials": {k: len(v) for k, v in split.items()}, "window_ms": [0, 500],
        "selection": "best epoch on the validation images, as in Stage 6", "table": table, "runs": rows})
    s81._log(f"baseline {table}")


def flow(args: Any, run: s80.Runtime) -> None:
    """DINO flow of the corrected THINGS checkpoint, separately for the global and the 15 spatial tokens."""
    saved = torch.load(args.out_dir / "epoch_2.pt", weights_only=True)
    run.model.load_state_dict(saved["model"])
    with torch.no_grad():
        for n, p in nod.lora_parameters(run).items():
            p.copy_(saved["lora"][n])
    r = s81.collect(run, run.sequences("development", None, None), MODES["inmortal"], image=True, flow=True)
    report = {"schema": "stage8_1b_flow_v1", "checkpoint": "epoch_2.pt", "updates": len(r["image"]), "flow": s81.flow_table(run, r, run.train_mean)}
    write_json(args.out_dir / "flow_audit.json", report)
    s81._log(f"flow {json.dumps(report)}")


def fit(args: Any, run: s80.Runtime, name: str, plan: Sequence[str], measured: Sequence[int]) -> None:
    """Train on the attached NOD subject from the pretrained weights. Windows, order and schedule depend on `plan` and the seed only."""
    cfg, opt, m, ubm = run.cfg, nod.optimizer(run), run.model, run.stack.ubm
    memory, history, epochs, first = RepeatMemory(len(run.role), run.dev), [], [], 0
    run_digest = digest({"config": asdict(cfg), "plan": plan, "frozen": SPATIAL_FROZEN, "subject": SUBJECT, "parent": sha256_file(args.checkpoint),
                         "runs": nod.RUNS[SUBJECT], "seed": s81.SEED, "tiny": s80.TINY})
    last = args.out_dir / f"nod/{name}_last.pt"
    if saved := load_checkpoint(last, run_digest, run.generator):
        restore(run, saved)
        opt.load_state_dict(saved["optimizer"])
        history, epochs, first = saved["history"], saved["epochs"], saved["epoch"] + 1
        s81._log(f"resumed after epoch {first - 1}")
    else:
        run.calibrate(run.nod_calibration)
    for epoch in range(first, len(plan)):
        phase, rng = plan[epoch], np.random.default_rng([s81.SEED, 200, epoch])
        seqs = run.sequences("train", rng, cfg.sequence_length, subjects=run.nod)
        order = [[seqs[i] for i in ids] for ids in batches(seqs, cfg.batch_sequences * cfg.sequence_length, rng)]
        if epoch == plan.index(phase):
            opt.start_phase(round(1.02 * plan.count(phase) * len(order)))  # later epochs may have a few more batches
        m.spatial.requires_grad_(epoch >= SPATIAL_FROZEN)
        m.start_epoch(epoch)
        set_ubm_lora_trainable(ubm, phase == "online")
        since = len(history)
        report = s81.run_epoch(run, opt, memory, history, order, phase=phase, epoch=epoch)
        set_ubm_lora_trainable(ubm, False)
        run.calibrate(run.nod_calibration)
        epochs.append(report | {"epoch": epoch, "phase": phase, "displacement": opt.displacement(),
                                "alpha": float(m.l06_condition.gain) if m.l06_condition else None,
                                "loss": {n: float(np.mean([r[n] for r in history[since:]])) for n, w in cfg.loss_weights.items() if w}})
        save_checkpoint(last, run_digest, run.generator, nod.weights(run) | {"optimizer": opt.state_dict(), "history": history, "epochs": epochs, "epoch": epoch})
        write_json(args.out_dir / f"nod/{name}_train.json", s710._json_safe({
            "schema": "stage8_1b_train_v2", "subject": SUBJECT, "parent": args.checkpoint.name, "config": asdict(cfg), "plan": plan,
            "spatial_frozen_epochs": SPATIAL_FROZEN, "run_digest": run_digest, "gpu": torch.cuda.get_device_name(run.dev), "epochs": epochs, "history": history}))
        s81._log(f"epoch {epoch}: {epochs[-1]}")
        if epoch in measured:
            nod.evaluate(args, run, f"{name}_epoch_{epoch}", image=False)


def restore(run: s80.Runtime, saved: Mapping[str, Any]) -> None:
    """Weights of a `nod.weights` checkpoint; the same subjects must be attached."""
    run.model.load_state_dict(saved["model"])
    run.stack.affine.load_state_dict(saved["affine"])
    with torch.no_grad():
        for n, p in nod.lora_parameters(run).items():
            p.copy_(saved["lora"][n])


def train(args: Any, run: s80.Runtime) -> None:
    nod.attach(args, run, (SUBJECT,))
    fit(args, run, "only", PLAN, MEASURED_EPOCHS)
    nod.evaluate(args, run, "only_final")


RUNTIME_FREE = {"identity": identity, "native": native, "baseline": baseline}
PHASES = RUNTIME_FREE | {"flow": flow, "train": train}


def main() -> None:
    args = s710.parse_args(PHASES, s80.W / "stage8_1", s80.W / "stage8_0", __doc__)
    args.subjects = list(s710.STAGE7_1_TRAIN_SUBJECTS)[: 2 if args.smoke else None]
    if {"flow", "train"} <= set(args.phases):
        raise SystemExit("`train` starts from the pretrained weights: run it in its own process")
    for name in args.phases:
        t0 = time.time()
        if name in RUNTIME_FREE:
            RUNTIME_FREE[name](args)
        else:
            PHASES[name](args, s81.load_runtime(args, CONFIG))
        s81._log(f"{name} finished in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
