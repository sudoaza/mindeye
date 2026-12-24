#!/usr/bin/env python3
"""Stage 8.2A — continuous streams at 100 ms: split simulation, isolation checks and training lanes.

    python scripts/run_stage8_2.py --config configs/stage8_2.yaml --phases inventory verify lanes --smoke --scratch /workspace/things-eeg2/stage8_0 --out-dir /workspace/things-eeg2/stage8_2

`inventory` reads event metadata of all THINGS participants and NOD sub-01/02 and compares split policies. `verify` compares
image files by content. `lanes` builds one training epoch from the cached signals and checks it against the uncut segments.
These need no GPU. `latency` times one live neural update, without rendering, on the GPU.
"""

from __future__ import annotations

import hashlib
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Mapping

import run_stage7_10 as s710  # sets thread limits and sys.path before torch is used
import run_stage7_12 as s712
import run_stage8_0 as s80
import run_stage8_1 as s81
import run_stage8_1_nod as nod
import run_stage8_1b as s81b
import numpy as np
import torch
import yaml
from PIL import Image
from safetensors.numpy import load_file

from mindseye.cache import digest, write_json
from mindseye.stage7_12_retention import EVAL_ROLES, ROLE, TRAINABLE, Events
from mindseye.stage8_curriculum import FUTURE, StreamConfig, chunk_batch, lanes, outer_split, relaxed_roles, segments, stream_report
from mindseye.stage8_inmortal import MODES, InmortalConfig, State, keyed_noise
from mindseye.stage8_nod import ACTIVE, TRAIN_RUNS, VALIDATION_RUNS, build_events
from mindseye.stage8_stream import EVAL_PROTECTED, NEAREST_500, WINDOW, Recordings, clean_spans, eval_recordings, exposure

NOD_INDEX = 1_000_000  # NOD images never share an index with THINGS images
LATENCY_UPDATES, LATENCY_WARMUP = 520, 20


def _log(msg: str) -> None:
    print(f"[Stage8.2 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _nod_events(args: Any, subject: str) -> tuple[Events, dict[int, np.ndarray]]:
    names = {i: NOD_INDEX + k for k, i in enumerate(sorted(set.union(*nod.split_images())))}
    signals = {r: load_file(str(args.nod_cache / f"{subject}_{r:02d}.safetensors"))["x"] for r in nod.RUNS[subject]}
    shown = {r: nod._presentations(subject, r) for r in signals}
    return build_events({r: (onset, np.array([names[i] for i in ids]), 5 * signals[r].shape[1]) for r, (onset, ids) in shown.items()}), signals


def _report(ev: Events, protected: tuple[str, ...], recs: Any, roles: Any, rule: Any) -> dict[str, Any]:
    spans = clean_spans(ev, protected, recs, s80.HISTORY_MS, rule)
    if exposure(ev, spans, protected):
        raise ValueError("a retained segment contains protected samples")
    return stream_report(ev, spans, roles, rule, len(clean_spans(ev, (), recs, s80.HISTORY_MS, rule)))


def _total(rows: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    out = {"segments": sum(r["segments"] for r in rows.values()), "hours": sum(r["minutes"] for r in rows.values()) / 60,
           "longest_segment_s": max(r["longest_segment_s"] for r in rows.values())}
    out["hours_in_segments_of_at_least_s"] = {k: sum(r["minutes_in_segments_of_at_least_s"][k] for r in rows.values()) / 60
                                              for k in next(iter(rows.values()))["minutes_in_segments_of_at_least_s"]}
    return out | {f"supervised_{s}": sum(r[f"stride_{s}"]["supervised"] for r in rows.values()) for s in ("100", "125", "250")} | {
        "presentations": sum(r["stride_100"]["presentations"] for r in rows.values())}


def inventory(args: Any, cfg: StreamConfig) -> None:
    roles, things = s712.image_roles(args), {s: s712.load_events(args, s, s712.image_roles(args))[0] for s in s710.STAGE7_1_TRAIN_SUBJECTS}
    splits = {s: outer_split(ev) for s, ev in things.items()}
    held = {s: ev.image[np.isin(ev.rec, splits[s]["development"] + splits[s]["confirmation"]) & (ev.image >= 0)] for s, ev in things.items()}
    held_images = np.unique(np.concatenate(list(held.values())))
    fresh = {s: relaxed_roles(ev, held_images) for s, ev in things.items()}
    recs = {s: np.unique(ev.rec).tolist() for s, ev in things.items()}
    current = {s: [r for r in recs[s] if r not in eval_recordings(ev)] for s, ev in things.items()}
    policies = {
        "current, used for training": lambda s: _report(things[s], EVAL_ROLES, current[s], TRAINABLE, NEAREST_500),
        "current, development": lambda s: _report(things[s], EVAL_PROTECTED, eval_recordings(things[s]), ("dev_select",), NEAREST_500),
        "whole runs held out, all existing identities protected": lambda s: _report(things[s], EVAL_ROLES, splits[s]["train"], TRAINABLE, NEAREST_500),
        "simulation only: whole runs held out, their images and sealed ones protected": lambda s: _report(
            fresh[s], ("dev_select", "sealed"), splits[s]["train"], ("train_fit",), NEAREST_500),
        "simulation only: whole runs held out, only sealed images protected": lambda s: _report(
            fresh[s], ("sealed",), splits[s]["train"], ("train_fit", "dev_select"), NEAREST_500),
        "upper bound without isolation": lambda s: _report(things[s], (), recs[s], TRAINABLE, NEAREST_500),
    }
    per = {name: {s: f(s) for s in things} for name, f in policies.items()}
    reuse = {s: float(np.isin(held[s], ev.image[np.isin(ev.rec, splits[s]["train"])]).mean()) for s, ev in things.items()}
    nod_rows: dict[str, dict[str, Any]] = {"train": {}, "validation": {}}
    for s in nod.SUBJECTS:
        ev, _ = _nod_events(args, s)
        for part, runs, own in (("train", TRAIN_RUNS, TRAINABLE), ("validation", VALIDATION_RUNS, ("dev_select",))):
            nod_rows[part][s] = _report(ev, (), [r for r in runs if r in nod.RUNS[s]], own, ACTIVE)
    totals = {k: _total(v) for k, v in per.items()} | {f"NOD {k}": _total(v) for k, v in nod_rows.items()}
    for k, v in totals.items():
        _log(f"{k}: {v}")
    write_json(args.out_dir / "inventory.json", {
        "schema": "stage8_2a_inventory_v1", "zero_sealed_access": True, "metadata_only": True, "image_roles": dict(Counter(roles.values())),
        "things_whole_run_split": splits, "held_run_images": len(held_images), "held_run_presentations_also_shown_in_training_runs": reuse,
        "totals": totals, "things": per, "nod": nod_rows, "nod_sub_03_read": False,
        "split_digest": digest({"things": splits, "nod": {s: nod.RUNS[s] for s in nod.SUBJECTS}, "roles": sorted(roles.items())})})


def _digests(path: str) -> tuple[str, str]:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        return hashlib.sha256(Path(path).read_bytes()).hexdigest(), hashlib.sha256(repr(rgb.size).encode() + rgb.tobytes()).hexdigest()


def verify(args: Any, cfg: StreamConfig) -> None:
    """No image may be in training and in validation: by name, by file content and by decoded pixels, over all subjects and data sets."""
    parts = s81b.image_files(args)
    files = [("/".join(key), i, p) for key, images in parts.items() for i, p in images.items()]
    with ProcessPoolExecutor(8) as pool:
        found = list(pool.map(_digests, [p for *_, p in files], chunksize=64))
    out: dict[str, Any] = {"schema": "stage8_2a_verify_v1", "images": {"/".join(k): len(v) for k, v in parts.items()},
                           "not_opened": "reserved and sealed THINGS images, NOD sub-03 and NOD runs outside training and validation"}
    for kind, column in (("file", 0), ("pixels", 1)):
        where = defaultdict(list)
        for (part, i, _), h in zip(files, found):
            where[h[column]].append((part, i))
        same = [v for v in where.values() if len(v) > 1]
        crossing = [v for v in same if len({p.split("/")[1] for p, _ in v}) > 1]
        out[f"identical_{kind}"], out[f"identical_{kind}_across_the_split"] = same, crossing
        _log(f"{kind}: {len(same)} identical groups, {len(crossing)} across the split")
    write_json(args.out_dir / "verify.json", out)
    if out["identical_file_across_the_split"] or out["identical_pixels_across_the_split"]:
        raise ValueError("the same image is in training and validation, see verify.json")


def build_lanes(args: Any, cfg: StreamConfig) -> None:
    roles, streams = s712.image_roles(args), {}
    for s in args.subjects:
        ev, _ = s712.load_events(args, s, roles)
        recs = [r for r in np.unique(ev.rec).tolist() if r not in eval_recordings(ev)]
        signals = {r: load_file(str(args.scratch / "causal" / f"{s}_{r:02d}.safetensors"))["x"] for r in recs}
        streams[f"things-{s}"] = (ev, signals, clean_spans(ev, EVAL_ROLES, recs, s80.HISTORY_MS), NEAREST_500)
    for s in nod.SUBJECTS:
        ev, signals = _nod_events(args, s)
        streams[f"nod-{s}"] = (ev, signals, clean_spans(ev, (), [r for r in TRAIN_RUNS if r in signals], s80.HISTORY_MS, ACTIVE), ACTIVE)
    report = {}
    for k, (name, (ev, signals, spans, rule)) in enumerate(streams.items()):
        data, held = {k: Recordings(k, ev, signals)}, np.isin(ev.role, [ROLE[r] for r in EVAL_ROLES])
        segs = segments(data[k], name, spans, TRAINABLE, rule, cfg, epoch=0)
        plan = lanes(segs, cfg, np.random.default_rng(cfg.seed))
        steps, carried, waste, violations, following = 0, 0, 0, 0, 0
        blocked = {r: np.zeros(5 * x.shape[1], bool) for r, x in signals.items()}
        for i in np.flatnonzero(held):
            if ev.rec[i] in blocked:
                blocked[ev.rec[i]][ev.onset[i] : ev.onset[i] + WINDOW] = True
        for chunk in plan:
            b = chunk_batch(chunk, segs, data)
            on = b["alive"]
            steps, waste = steps + int(on.sum()), waste + int((~on).sum())
            carried += int((on[:, 0] & ~b["reset"][:, 0]).sum())
            following += int(b["future_valid"].sum())
            for rec, end, more in zip(b["rec"][on], b["end"][on], b["future_valid"][on]):
                violations += int(blocked[rec][end - WINDOW : end + FUTURE * more].any())
        expected = sum(map(len, segs))
        report[name] = {
            "segments": len(segs), "slow_segments": sum(q.stride == cfg.slow_stride for q in segs), "updates": steps, "supervised": int(sum(q.supervised.sum() for q in segs)),
            "chunks": len(plan), "chunk_starts_with_carried_state": carried, "padding_share": waste / (steps + waste), "updates_with_future_target": following,
            "median_updates_per_segment": float(np.median([len(q) for q in segs])), "longest_segment_updates": max(map(len, segs)),
            "windows_touching_protected_samples": violations}
        _log(f"{name}: {report[name]}")
        if violations or steps != expected:
            raise ValueError(f"{name}: {violations} protected windows, {steps} of {expected} updates scheduled")
    write_json(args.out_dir / "lanes.json", {"schema": "stage8_2a_lanes_v1", "zero_sealed_access": True, "config": vars(cfg), "epoch": 0, "streams": report})


@torch.no_grad()
def latency(args: Any, cfg: StreamConfig) -> None:
    """One subject, one window at a time: UBM with LoRA, both diffusion levels and their feedback. Filtering and rendering are not included."""
    run = s81.load_runtime(args, InmortalConfig(l06_conditioning="residual"))
    use, state = MODES["inmortal"].masks(1, run.dev), State.empty(1, run.dev, image=False)
    x, subject = torch.from_numpy(run.data[0].signals[run.spans["train"][0][0].rec][:, : 100 * 12]).float(), torch.zeros(1, dtype=torch.long, device=run.dev)
    ms = []
    for k in range(LATENCY_UPDATES):
        window = x[None, :, 20 * (k % 50) :][..., : WINDOW // 5]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        eeg = window.to(run.dev)
        with torch.autocast(run.dev.type, dtype=torch.bfloat16):
            up = run.model.step(run.encode(run.stack.ubm, eeg, subject), eeg, state, use=use, image=None, noise=keyed_noise([k], run.dev, image=False))
        state = up.state
        torch.cuda.synchronize()
        ms.append(1000 * (time.perf_counter() - t0))
    report = {"schema": "stage8_2_latency_v1", "gpu": torch.cuda.get_device_name(run.dev), "updates": LATENCY_UPDATES - LATENCY_WARMUP, "budget_ms": cfg.stride,
              "ms": {str(q): float(np.percentile(ms[LATENCY_WARMUP:], q)) for q in (50, 95, 99, 100)}, "first_update_ms": ms[0],
              "peak_gib": torch.cuda.max_memory_allocated(run.dev) / 2**30, "dit_loaded": "image" in vars(run)}
    write_json(args.out_dir / "latency.json", report)
    _log(f"latency {report}")


PHASES = {"inventory": inventory, "verify": verify, "lanes": build_lanes, "latency": latency}


def main() -> None:
    args = s710.parse_args(PHASES, s80.W / "stage8_2", s80.W / "stage8_0", __doc__)
    args.subjects, args.nod_cache = list(s710.STAGE7_1_TRAIN_SUBJECTS)[: 2 if args.smoke else None], s80.W / "stage8_1/nod/causal"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = StreamConfig(**yaml.safe_load(args.config.read_text())["stream"])
    for name in args.phases:
        t0 = time.time()
        PHASES[name](args, cfg)
        _log(f"{name} finished in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
