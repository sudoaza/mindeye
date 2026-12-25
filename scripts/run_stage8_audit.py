#!/usr/bin/env python3
"""Stage 7 to Stage 8 regression audit: where does the pretrained readout lose its signal? No training.

    python scripts/run_stage8_audit.py --phases signals audit --smoke --scratch /workspace/things-eeg2/stage8_0 --out-dir /workspace/things-eeg2/stage8_audit

`signals` filters the raw recordings of the audited subjects with recording-wide scaling, once with and once without delay.
`audit` scores the same presentations, gallery and target features after every change between Stage 7.6b and Stage 8.1:
A original windows, B causal filter, C streaming scaling, D 250 ms grid, then the trained Stage 8.1 model level by level.
`figure` plots the result.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import run_stage7_10 as s710  # sets thread limits and sys.path before torch is used
import run_stage8_0 as s80
import run_stage8_1 as s81
import run_stage8_1_nod as nod
import numpy as np
import torch
from safetensors.torch import load_file, save_file

from mindseye.cache import write_json
from mindseye.stage7_11_global import vector_metrics
from mindseye.stage7_12_retention import ROLE
from mindseye.stage8_inmortal import MODES, InmortalConfig
from mindseye.stage8_stream import EVAL_PROTECTED, WINDOW, clean_spans, eval_recordings, recording_wide, window_quality
from mindseye.stage8_training import paired, pairwise_identification, per_image, score_dino, summarize

CHECKPOINT = s80.W / "stage8_1/epoch_2.pt"  # trained on THINGS sub-01 and sub-02, two warmup epochs and one with LoRA
CONFIG = InmortalConfig(image_input=True, image_feedback=False)  # the weights of that checkpoint, without its image feedback
AGES = range(350, 751, 10)  # window end after the onset, ms
STEPS = (  # name, compared with
    ("A original windows", None),
    ("A2 same filters as B, zero phase", "A original windows"),
    ("B causal filter", "A original windows"),
    ("C streaming scaling", "B causal filter"),
    ("D 250 ms grid", "C streaming scaling"),
    ("D, only updates within 10 ms of 500 ms", "C streaming scaling"),
    ("trained readout, no diffusion", "D 250 ms grid"),
    ("E UBM diffusion", "trained readout, no diffusion"),
    ("gated input of the DINO diffusion", "E UBM diffusion"),
    ("G DINO diffusion", "gated input of the DINO diffusion"),
    ("H own history", "G DINO diffusion"),
    ("H own history and DINO to UBM", "G DINO diffusion"),
    ("I generated image", "G DINO diffusion"),
    ("I generated image, with history", "H own history and DINO to UBM"),
)


def _filter(job: Mapping[str, Any]) -> str:
    x, pre = s80.read_volts(Path(job["bdf"]), job["trial"]), s80.preprocessor(job["contract"])
    out, partial = Path(job["out"]), Path(job["out"]).with_suffix(".partial")
    save_file({k: torch.from_numpy(recording_wide(x, pre, zero_phase=k == "zero_phase")).to(torch.float16).contiguous() for k in ("causal", "zero_phase")}, partial)
    partial.replace(out)
    return out.name


def signals(args: Any) -> None:
    root = args.out_dir / "signals"
    root.mkdir(exist_ok=True)
    roles, jobs = s80.s712.image_roles(args), []
    for s in args.subjects:
        ev, info = s80.s712.load_events(args, s, roles)
        for r in np.unique(ev.rec).tolist():
            if not (out := root / f"{s}_{r:02d}.safetensors").is_file():
                jobs.append({"bdf": str(s80._source(args, info, r)), "trial": info["trials"][r], "contract": info["ubm_contract"], "out": str(out)})
    with ProcessPoolExecutor(s80.CACHE_WORKERS, mp_context=mp.get_context("spawn")) as pool:
        for k, name in enumerate(pool.map(_filter, jobs)):
            s81._log(f"signals {k + 1}/{len(jobs)} {name}")


class Cohort:
    """Presentations of `dev_select` images that every step can score, in all recordings of the audited subjects."""

    def __init__(self, args: Any, run: s80.Runtime) -> None:
        self.run, self.wide = run, {}
        for i, s in enumerate(args.subjects):
            ev = run.data[i].events
            run.spans.setdefault("every_recording", {})[i] = clean_spans(ev, EVAL_PROTECTED, np.unique(ev.rec).tolist(), s80.HISTORY_MS)
            self.wide[i] = {int(r): load_file(str(args.out_dir / "signals" / f"{s}_{r:02d}.safetensors")) for r in np.unique(ev.rec)}
        self.streams = {o: run.sequences("every_recording", None, None, o) for o in s81.OFFSETS}  # one independent stream per grid phase
        self.sequences = [q for v in self.streams.values() for q in v]
        streamed = {(q.subject, int(r)) for q in self.sequences for r in q.row[q.supervised]}
        self.cached, keep = {}, []
        for i, s in enumerate(args.subjects):
            ev, info = run.data[i].events, run.info[i]
            number = {k: j for j, k in enumerate(info["recordings"])}
            at = {(int(ev.rec[j]), int(ev.onset[j])): j for j in range(len(ev))}
            for k, r in enumerate(run.metas[s]["val_multirep_rows"]):
                row = at[number[tuple(map(str, r["recording_id"][2:]))], int(r["onset_sample"])]
                if ev.role[row] == ROLE["dev_select"]:
                    if info["image_ids"][row] != r["image_id"]:
                        raise ValueError(f"{s}: the cached window {k} belongs to another image")
                    self.cached[i, row] = k
            for row in sorted(r for q, r in streamed if q == i and (i, r) in self.cached):
                if window_quality(run.data[i].signals[int(ev.rec[row])], np.array([5 * round(ev.onset[row] / 5)]))[0]:
                    keep.append((i, row))
        self.subject, self.row = (np.array(v) for v in zip(*keep))
        self.rec, self.onset, self.image = (np.array([getattr(run.data[i].events, f)[r] for i, r in keep]) for f in ("rec", "onset", "image"))
        self.held = np.array([r in eval_recordings(run.data[i].events) for i, r in zip(self.subject, self.rec)])
        self.index = {k: n for n, k in enumerate(keep)}
        self.ids = torch.as_tensor(np.unique(self.image), device=run.dev)

    def original(self) -> torch.Tensor:
        """The zero-phase windows of the Stage 7 cache."""
        parts = [self.run.store.fetch_rows(s, "val_multirep_x", [self.cached[i, r] for i, r in zip(self.subject, self.row) if i == n])
                 for n, s in enumerate(self.run.args.subjects)]
        return torch.cat(parts).float()

    def windows(self, source: str, age: int = WINDOW, trials: np.ndarray | None = None) -> torch.Tensor:
        """Windows ending `age` ms after the onset, from the streaming signals or from one of the recording-wide ones."""
        out = []
        for n in range(len(self.row)) if trials is None else trials:
            i, r = int(self.subject[n]), int(self.rec[n])
            x = torch.from_numpy(self.run.data[i].signals[r]) if source == "streaming" else self.wide[i][r][source]
            a = round((self.onset[n] + age - WINDOW) / 5)
            out.append(x[:, a : a + WINDOW // 5])
        return torch.stack(out).float()

    def inside(self, age: int) -> np.ndarray:
        """Presentations whose window at `age` stays in one clean span, away from protected responses."""
        out, end = np.zeros(len(self.row), bool), 5 * np.round((self.onset + age) / 5).astype(int)  # as cut by `windows`
        for i, spans in self.run.spans["every_recording"].items():
            for s in spans:
                out |= (self.subject == i) & (self.rec == s.rec) & (end - WINDOW >= s.start) & (end <= s.stop)
        return out


@torch.no_grad()
def feedforward(run: s80.Runtime, eeg: torch.Tensor, subject: np.ndarray, *, trained: bool = False) -> dict[str, torch.Tensor]:
    """Final layer and layer 6 predictions without any diffusion, from the original or from the trained weights."""
    ubm, (head, spatial) = (run.stack.ubm, (run.model.head, run.model.spatial)) if trained else (run.frozen, run.pretrained)
    out: dict[str, list[torch.Tensor]] = {"dino": [], "l06": []}
    for i in range(0, len(eeg), 512):
        with torch.autocast(run.dev.type, dtype=torch.bfloat16):
            tokens = run.encode(ubm, eeg[i : i + 512].to(run.dev), torch.as_tensor(subject[i : i + 512], device=run.dev))
            pooled = head.pool(tokens).float()
            out["dino"].append(run.model.readout(pooled, head, spatial))
            out["l06"].append(run.model.layer6(pooled, tokens, head))
    return {k: torch.cat(v) for k, v in out.items()}


def historical(run: s80.Runtime) -> dict[str, Any]:
    """The published score and its reproduction: original windows and scorer, first presentation of every image."""
    published = json.loads((s710.ASSETS / "stage7_11/global_audit.json").read_text())["results"]["G0"]["first"]["per_subject"]
    out: dict[str, Any] = {"published": {"nine_subjects": float(np.mean([v["two_way"] for v in published.values()])),
                                         "audited_subjects": {s: published[s]["two_way"] for s in run.args.subjects}}}
    ids = sorted(run.ctx.canon["dev_select_ids"])  # `--smoke` shortens `split_ids`
    gt, mu = run.ctx.bank["l12_global"][run.ctx.bank_rows(ids)].float(), run.ctx.scaler_g.mean
    native = lambda z: (z[:, 0] * run.model.dino_scale[0] + run.model.dino_mean[0]).cpu()  # noqa: E731
    first = {}
    for i, s in enumerate(run.args.subjects):
        at = [run.stack.rows[s].sel_by_id[k][0] for k in ids]
        eeg = run.store.fetch_rows(s, "val_multirep_x", at)
        first[s] = vector_metrics(native(feedforward(run, eeg, np.full(len(at), i))["dino"]), gt, mu, device=run.dev)[0]["two_way"]
    out["reproduced_first_trial_all_images"] = {"images": len(ids), "per_subject": first, "mean": float(np.mean(list(first.values())))}
    return out


def audit(args: Any) -> None:
    run = s81.load_runtime(args, CONFIG)
    c, dev, scale = Cohort(args, run), run.dev, run.model.dino_scale
    s81._log(f"cohort: {len(c.row)} presentations of {len(c.ids)} images, {int(c.held.sum())} in held-out recordings")
    gallery = {"dino": run.targets["dino"][c.ids] * scale, "l06": run.targets["l06"][c.ids]}
    fit = torch.as_tensor(run.role == ROLE["train_fit"], device=dev)
    mean = {"dino": run.train_mean * scale, "l06": run.targets["l06"][fit].mean(0)}
    cohorts = {"held_out_recordings": torch.as_tensor(c.held, device=dev), "all_recordings": torch.ones(len(c.row), dtype=torch.bool, device=dev)}
    details: dict[str, dict[str, dict[str, torch.Tensor]]] = {k: {} for k in cohorts}

    def add(name: str, pred: Mapping[str, torch.Tensor], trial: torch.Tensor) -> None:
        """`trial` is the presentation of every prediction. Images are the unit of all scores and intervals."""
        for cohort, member in cohorts.items():
            on = member[trial]
            image, subject = (torch.as_tensor(v, device=dev)[trial[on]] for v in (c.image, c.subject))
            present = torch.unique(torch.as_tensor(c.image, device=dev)[member])
            for key, value in pred.items():
                label = name if key == "dino" else f"{name}, layer 6"
                if value.ndim == 2:  # global feature of a generated image, already in centred native units
                    y = (gallery["dino"] - mean["dino"])[torch.searchsorted(c.ids, present), 0]
                    stim = torch.searchsorted(present, image)
                    details[cohort][label] = {"global_pairwise": per_image(pairwise_identification(value[on], y, stim), stim, len(present))}
                    continue
                v = value[on] * (scale if key == "dino" else 1)
                details[cohort][label] = score_dino(v, gallery[key][torch.searchsorted(c.ids, present)], torch.searchsorted(present, image), subject, {},
                                                    target_mean=mean[key], prediction_mean=None)
            s81._log(f"{cohort} {name}: " + " ".join(f"{k}={v['mean']:.4f}" for k, v in summarize(details[cohort][name]).items()) if name in details[cohort] else name)

    every, x = torch.arange(len(c.row), device=dev), c.original()
    history = historical(run)
    s81._log(f"historical {history}")
    streaming = c.windows("streaming")
    for name, eeg in (("A original windows", x), ("A2 same filters as B, zero phase", c.windows("zero_phase")), ("B causal filter", c.windows("causal")),
                      ("C streaming scaling", streaming)):
        add(name, feedforward(run, eeg, c.subject), every)
    alike = lambda a, b: float(torch.nn.functional.cosine_similarity(a.flatten(1), b.flatten(1)).mean())  # noqa: E731
    waveform = {"original_and_same_filters_zero_phase": alike(x, c.windows("zero_phase")), "original_and_causal": alike(x, c.windows("causal")),
                "original_and_causal_by_delay_ms": {str(d): alike(x, c.windows("causal", WINDOW + d)) for d in range(5, 41, 5)},
                "causal_and_streaming_scaling": alike(c.windows("causal"), streaming)}

    # The same windows as Stage 8.1: every update whose nearest onset belongs to the cohort.
    def trials(r: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        n = torch.tensor([c.index.get((p // 1_000_000, p % 1_000_000), -1) for p in r["presentation"].tolist()], device=dev)
        return n >= 0, n[n >= 0]

    parts = [s81.collect_pretrained(run, v) for v in c.streams.values()]
    phase = torch.repeat_interleave(torch.arange(len(parts), device=dev), torch.tensor([len(p["age"]) for p in parts], device=dev))
    r = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    on, trial = trials(r)
    phase = phase[on]
    add("D 250 ms grid", {k: r[k][on] for k in ("dino", "l06")}, trial)
    aligned = (r["age"][on] - WINDOW).abs() <= 10  # must score like C: the same windows through the grid code
    add("D, only updates within 10 ms of 500 ms", {k: r[k][on][aligned] for k in ("dino", "l06")}, trial[aligned])
    for n, offset in enumerate(c.streams):  # what one live stream would score
        add(f"D, only the stream with offset {offset} ms", {"dino": r["dino"][on][phase == n]}, trial[phase == n])
    grid = {"aligned_updates": int(aligned.sum()), "updates": len(trial), "presentations": len(trial.unique()), "age_ms": r["age"][on].quantile(torch.tensor([0, 0.05, 0.5, 0.95, 1], device=dev)).tolist()}

    saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    run.model.load_state_dict(saved["model"])
    with torch.no_grad():
        for n, p in nod.lora_parameters(run).items():
            p.copy_(saved["lora"][n])
    frozen, pretrained, run.frozen, run.pretrained = run.frozen, run.pretrained, run.stack.ubm, (run.model.head, run.model.spatial)
    r = s81.collect_pretrained(run, c.sequences)
    run.frozen, run.pretrained = frozen, pretrained
    on, trial = trials(r)
    add("trained readout, no diffusion", {k: r[k][on] for k in ("dino", "l06")}, trial)
    native = run.model.dino_mean[0] + mean["dino"][0]
    for mode, name, picture in (("stateless", "G DINO diffusion", "I generated image"), ("recurrent", "H own history", None),
                                ("inmortal", "H own history and DINO to UBM", "I generated image, with history")):
        r = s81.collect(run, c.sequences, MODES[mode], image=False)
        on, trial = trials(r)
        if mode == "stateless":
            add("E UBM diffusion", {"dino": r["evidence"][on], "l06": r["l06"][on]}, trial)
            add("gated input of the DINO diffusion", {"dino": r["start"][on]}, trial)
        add(name, {"dino": r["dino"][on]} | ({} if mode == "stateless" else {"l06": r["l06"][on]}), trial)
        if picture and dev.type == "cuda":  # the image decoder is too slow for a CPU
            add(picture, {"dino": torch.cat([g for _, g, _ in s81.render(run, run.model.dino_native(r["dino"][on]))]) - native}, trial)

    # Window timing: original and trained readout, filters with and without delay.
    curve: dict[str, dict[int, dict[str, torch.Tensor]]] = {}
    ages = [a for a in AGES if dev.type == "cuda" or a % 50 == 0]
    at = np.flatnonzero(np.logical_and.reduce([c.inside(a) for a in ages]))  # the same presentations at every age
    stim, y = torch.searchsorted(c.ids, torch.as_tensor(c.image[at], device=dev)), gallery["dino"] - mean["dino"]
    for name, source, trained in (("original readout, zero phase", "zero_phase", False), ("original readout, streaming", "streaming", False),
                                  ("trained readout, streaming", "streaming", True)):
        for a in ages:
            z = feedforward(run, c.windows(source, a, at), c.subject[at], trained=trained)["dino"] * scale
            curve.setdefault(name, {})[a] = {"global_pairwise": per_image(pairwise_identification((z - mean["dino"])[:, 0], y[:, 0], stim), stim, len(c.ids))}
        s81._log(f"{name}: " + " ".join(f"{a}:{float(v['global_pairwise'].nanmean()):.3f}" for a, v in curve[name].items()))

    layer = lambda n, k: n if k == "dino" else f"{n}, layer 6"  # noqa: E731
    changes: Callable[[str], dict[str, Any]] = lambda k: {  # noqa: E731
        layer(a, key): {"compared_with": b} | paired(details[k][layer(a, key)], details[k][layer(b, key)])
        for a, b in STEPS for key in ("dino", "l06") if b and layer(a, key) in details[k] and layer(b, key) in details[k]}
    details = {k: {n: {m: v.cpu() for m, v in d.items()} for n, d in s.items()} for k, s in details.items()}
    write_json(args.out_dir / "audit.json", s710._json_safe({
        "schema": "stage8_audit_v2", "zero_sealed_access": True, "subjects": args.subjects, "checkpoint": CHECKPOINT.name, "primary": "global_pairwise",
        "cohorts": {k: {"presentations": int(v.sum()), "images": len(np.unique(c.image[v.cpu().numpy()]))} for k, v in cohorts.items()},
        "age_curve_presentations": len(at), "historical": history, "waveform_cosine": waveform, "grid": grid,
        "scores": {k: {n: summarize(d) for n, d in s.items()} for k, s in details.items()}, "changes": {k: changes(k) for k in details},
        "age_curve": {n: {str(a): summarize(v)["global_pairwise"] for a, v in s.items()} for n, s in curve.items()},
        "age_curve_minus_500_ms": {n: {str(a): paired(v, s[500])["global_pairwise"] for a, v in s.items() if a != 500} for n, s in curve.items()},
    }))
    torch.save({  # every per-image row belongs to the `ids` of its own cohort
        "ids": {k: torch.unique(torch.as_tensor(c.image)[v.cpu()]) for k, v in cohorts.items()} | {"age_curve": c.ids.cpu()}, "details": details,
        "presentations": {k: torch.as_tensor(getattr(c, k)) for k in ("subject", "rec", "onset", "image", "held")}}, args.out_dir / "details.pt")


def figure(args: Any) -> None:
    """Held-out scores of every step and the effect of window timing, from `audit.json`. Runs without a GPU."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    a = json.loads((args.out_dir / "audit.json").read_text())
    scores = a["scores"]["held_out_recordings"]
    names = [n for n, _ in STEPS if n in scores]
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)
    y = np.arange(len(names))[::-1]
    for key, suffix, mark, color in (("Layer 12", "", "o", "tab:blue"), ("Layer 6", ", layer 6", "s", "tab:orange")):
        has = [k for k, n in enumerate(names) if n + suffix in scores]
        v = [scores[names[k] + suffix]["global_pairwise"] for k in has]
        left.errorbar([100 * q["mean"] for q in v], y[has], xerr=[196 * q["se"] for q in v], fmt=mark, color=color, label=key, capsize=2)
    left.set_yticks(y, names)
    left.set(xlabel="Pairwise identification, held-out recordings (%)", title="Step by step")
    for name, curve in a["age_curve"].items():
        right.plot([int(k) for k in curve], [100 * v["mean"] for v in curve.values()], label=name)
    lo, hi = a["grid"]["age_ms"][0], a["grid"]["age_ms"][-1]
    right.axvspan(lo, hi, color="0.92", zorder=0, label="Window ages of the 250 ms grid")
    right.set(xlabel="Window end after image onset (ms)", ylabel="Pairwise identification (%)", title="Window timing, no diffusion")
    for ax, line in ((left, left.axvline), (right, right.axhline)):
        line(50, color="0.5", ls=":", lw=1)
        ax.legend(fontsize=8)
    fig.savefig(args.out_dir / "audit.png", dpi=130)


PHASES = {"signals": signals, "audit": audit, "figure": figure}


def main() -> None:
    args = s710.parse_args(PHASES, s80.W / "stage8_audit", s80.W / "stage8_0", __doc__)
    args.subjects = list(s710.STAGE7_1_TRAIN_SUBJECTS)[: 2 if args.smoke else None]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.phases:
        t0 = time.time()
        PHASES[name](args)
        s81._log(f"{name} finished in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
