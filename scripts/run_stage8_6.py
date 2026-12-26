#!/usr/bin/env python3
"""Stage 8.6 — joint EEG representation learning and image reconstruction.

    python scripts/run_stage8_6.py --phases preflight renderer noise scaling --scratch /workspace/things-eeg2/stage8_0 --out-dir /workspace/things-eeg2/stage8_6

`preflight` reproduces the splits and the baseline. `renderer` screens gains and DiT strength on calibration images. `noise` asks whether
the EEG or the noise seed decides the picture. `scaling` separates the number of images from the number of repetitions, `probes` measures what
is linearly readable at each depth, and `timing` tries window ends every 5 ms. These phases read
training images only, and so do `labels` (concepts and appearance of training images), `capacity` (1, 4 or 8 queries), `auxiliary`
(which extra losses help), `adapt` (frozen encoder, LoRA, subject affines),
`consolidate` and `multisubject` (eight participants instead of two). `replicate` trains the finalist with other seeds, `lock` freezes the decision,
and only then `evaluate`, `render` and `replay` read the held-out recordings; `report` needs no model. `--smoke` runs them on a few images in a directory of its own.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from functools import cached_property
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import run_stage8_5 as s85  # first: it reads `--smoke` before the other runners are imported
import run_stage7_10 as s710
import run_stage7_12 as s712
import run_stage8_0 as s80
import run_stage8_3 as s83
import run_stage8_4 as s84
import stage8_6_held as held
import numpy as np
import torch
from safetensors.torch import load_file

from mindseye.cache import digest, sha256_file, write_json
from mindseye.stage6_2_rae import set_ubm_lora_trainable
from mindseye.stage7_10_annotations import concept_id_from_folder
from mindseye.stage7_10_spatial import dct15_to_spatial, spatial_to_dct15
from mindseye.stage8_6_data import appearance, auroc, concept_labels, eligible, explained, positive_weight
from mindseye.stage8_6_model import AUXILIARY, WEIGHTS, Student, l06_loss, student_losses
from mindseye.stage8_6_scoring import LEGACY_STRENGTH, STRENGTHS, Probe, Setting, nested, one_presentation, passes, ranked, references, repeated_within_subject, selected, settings, time_grid
from mindseye.stage8_6_training import BLOCK, Audit, GroupSchedule, acceptable, improvement
from mindseye.stage8_7_stream import merged
from mindseye.stage8_inmortal import finite
from mindseye.stage8_readout import CENTRE, UNSEEN, VARIED, GlobalReadout, presentation_schedule, readout_losses, timing_schedule
from mindseye.stage8_spatial import CoarseHead, bootstrap, by_image, expanded, field_losses, pooled, spatial_scores, state_digest, train_head
from mindseye.stage7_12_retention import EVAL_ROLES
from mindseye.stage8_stream import Recordings, clean_spans, eval_recordings
from mindseye.stage8_training import PhasedOptimizer, load_checkpoint, save_checkpoint
from mindseye.stage8_validity import donors, retrieval_scores

TINY = s80.TINY
PARENT_DIR = s80.W / ("stage8_5_tiny2" if TINY else "stage8_5")
SCREEN = 16 if TINY else 64
EXPECTED = {"fit rows": 15_635, "fit images": 8_235, "calibration images": 225, "validation images": 714, "held rows": 303, "held images": 261}
SEEDS = (33,) if TINY else (33, 34, 35)
STEPS, BATCH, CHECKS = (8, 32, 2) if TINY else (780, 128, 12)
RATES = {"global": {"pool": 1e-4, "projection": 3e-4}, "spatial": {"pool": 1e-4, "ridge": 1e-5}}
MEASURES = {"ConvNeXt": "ConvNeXt pairwise", "DINO": "DINO pairwise", "layout": "luminance layout", "edges": "edge layout", "SSIM": "SSIM", "pixel correlation": "pixel correlation"}


def _log(msg: str) -> None:
    print(f"[Stage8.6 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _read(path: Path) -> Any:
    return json.loads(path.read_text())


# ---------------------------------------------------------------------------
# A. Baseline
# ---------------------------------------------------------------------------


def preflight(lab: s85.Lab, out: Path) -> None:
    split = lab.splits
    counts = {"fit rows": len(split["fit"]["image"])} | {f"{k} images": len(np.unique(v["image"])) for k, v in split.items()}
    if not TINY:
        held = lab.held["rows"]  # identities only, nothing is scored here
        counts |= {"held rows": len(held["image"]), "held images": len(np.unique(held["image"]))}
        if counts != EXPECTED:
            raise ValueError(f"the cohort of Stage 8.5 is not reproduced: {counts} instead of {EXPECTED}")
    legacy, same = lab.run.image.grid, time_grid(LEGACY_STRENGTH, lab.run.dev)
    torch.testing.assert_close(same, legacy, atol=1e-7, rtol=1e-6)
    write_json(out / "preflight.json", s710._json_safe({
        "schema": "stage8_6_preflight_v1", "zero_sealed_access": True, "subjects": lab.args.subjects, "counts": counts, "split": lab.split_report, "frozen": lab.checksum(),
        "parent": {"readout": s85.PARENT, "sha256": lab.parent["sha256"], "gains": lab.parent["gains"]},
        "noise_levels": {str(t): time_grid(t).tolist() for t in STRENGTHS if t}}))
    _log(f"counts {counts}; legacy time grid {[round(v, 4) for v in legacy.tolist()]}")


# ---------------------------------------------------------------------------
# B. Gains and strength
# ---------------------------------------------------------------------------


def _timings(rows: s85.Rows) -> dict[str, np.ndarray]:
    mixed = np.empty(len(rows["image"]), int)
    for i in np.unique(rows["subject"]):
        at = np.flatnonzero(rows["subject"] == i)
        mixed[at] = np.resize(UNSEEN, len(at))
    return {"aligned": np.full(len(mixed), CENTRE), "off-center": mixed}


def _render(lab: s85.Lab, rows: s85.Rows, wanted: Sequence[Setting], seeds: Sequence[int]) -> dict[Setting, dict[str, torch.Tensor]]:
    """One value per image, measure and timing for every setting. All settings get the same latents and the same noise."""
    bank, image = lab.selection_bank, lab.run.image
    stim, legacy, out = bank.at(rows["image"]), image.grid, {k: {} for k in wanted}
    strengths = sorted({k.strength for k in wanted}, key=lambda t: t not in (0.0, LEGACY_STRENGTH))
    try:
        for p, age in _timings(rows).items():
            t = lab.tokens(rows, age)
            g, f = lab.global_native(t), lab.context(t)["coarse"]
            for strength in strengths:
                if strength == 0:
                    continue  # comes with the legacy strength: decoding the composed latent directly
                image.grid = time_grid(strength, lab.run.dev)
                both = strength == LEGACY_STRENGTH
                here = {k for k in wanted if k.strength == strength or (both and k.strength == 0)}
                inputs = {f"{a}|{b}": (g, f, a, b) for a, b in sorted({(k.g, k.s) for k in here})}
                got = s85.identified(lab, s85.render_rows(lab, rows, rows["onset"] + age, inputs, bank, seeds=seeds, direct=both), stim, bank)
                for k in here:
                    q = got[f"{k.g}|{k.s}"]["RAE only" if k.strength == 0 else "DiT and RAE"]
                    out[k] |= {f"{p} {n}": by_image(q[m], stim.cpu(), len(bank.ids)) for n, m in MEASURES.items()}
                _log(f"{p}, strength {strength}: {len(here)} settings")
    finally:
        image.grid = legacy
    return out


def renderer(lab: s85.Lab, out: Path) -> None:
    """Screening of all settings on one part of the calibration images, confirmation of a few on the other part."""
    gains = lab.parent["gains"]
    grid, fixed = settings(gains["global"], gains["spatial"]), references(gains["global"], gains["spatial"])
    r0 = fixed["R0"]
    every = s85.one_per_image(lab.splits["calibration"], s85.CALIBRATION)
    first = s85.one_per_image(every, SCREEN)
    second = {k: v[~np.isin(every["image"], first["image"])] for k, v in every.items()}
    means = lambda d: {k: {n: float(v.nanmean()) for n, v in q.items()} for k, q in d.items()}  # noqa: E731

    screen = means(_render(lab, first, grid, s85.RENDER_SEEDS[:1]))
    order = ranked(screen, r0)
    finalists = list(dict.fromkeys((*order[:3], *fixed.values())))
    _log(f"{len(order)} of {len(grid)} settings pass the guards; finalists {[k.name for k in finalists]}")
    values = _render(lab, second, finalists, s85.RENDER_SEEDS)
    confirm = means(values)
    r1 = selected(confirm, r0)
    write_json(out / "renderer.json", s710._json_safe({
        "schema": "stage8_6_renderer_v1", "zero_sealed_access": True, "images": {"screening": len(first["image"]), "confirmation": len(second["image"])}, "gallery": len(lab.selection_bank.ids),
        "seeds": {"screening": 1, "confirmation": len(s85.RENDER_SEEDS)}, "screening": {k.name: v for k, v in screen.items()}, "order": [k.name for k in order],
        "references": {n: k.name for n, k in fixed.items()},
        "confirmation": {k.name: {"scores": {n: bootstrap(v) for n, v in q.items()}, "minus R0": {n: bootstrap(v - values[r0][n]) for n, v in q.items()}, "within guards": passes(confirm[k], confirm[r0])}
                         for k, q in values.items()},
        "R0": vars(r0), "R1": vars(r1), "changed": r1 != r0}))
    for k in finalists:
        _log(f"confirmation {k.name}: " + ", ".join(f"{n} {100 * v:.1f}" for n, v in confirm[k].items() if "ConvNeXt" in n or "layout" in n))
    _log(f"renderer for unchanged weights: {r1.name}{'' if r1 != r0 else ' (R0 is kept)'}")


def noise(lab: s85.Lab, out: Path) -> None:
    """Does another EEG window change the picture more than another noise seed? Noise is shared by all conditions of a column."""
    from PIL import Image

    bank, dev, cal = lab.selection_bank, lab.run.dev, lab.splits["calibration"]
    seen: dict[tuple[int, int], list[int]] = {}
    for k, who in enumerate(zip(cal["image"].tolist(), cal["subject"].tolist())):
        seen.setdefault(who, []).append(k)
    pairs = {i: (v + v)[:2] for (i, _), v in seen.items() if len(v) > 1 or TINY}  # both presentations are of one subject; the smoke run has no second ones
    if len(pairs) < 3:
        raise ValueError(f"only {len(pairs)} calibration images have a second presentation in one subject")
    images = s85.hashed_order(pairs)
    rows, again = (s85._take(cal, np.array([pairs[i][k] for i in images])) for k in (0, 1))
    stim, end = bank.at(rows["image"]), rows["onset"] + CENTRE
    own = lab.tokens(rows, CENTRE)
    x = s84.cut(lab.run, rows, CENTRE)
    g = torch.Generator().manual_seed(s80.SEED)
    mixed = torch.stack([v[torch.randperm(v.shape[0], generator=g)][:, torch.randperm(v.shape[1], generator=g)] for v in x])
    donor = donors(stim, torch.as_tensor(rows["subject"], device=dev), torch.Generator(dev).manual_seed(s80.SEED))
    tokens = {"presentation": own, "same image again": lab.tokens(again, CENTRE), "another image": own[donor],
              "shuffled EEG": s84.encode(lab.run, mixed, rows["subject"]), "no EEG": s84.encode(lab.run, torch.zeros_like(x), rows["subject"])}
    k = lab.parent["gains"]
    inputs = {n: (lab.global_native(t), lab.context(t)["coarse"], k["global"], k["spatial"]) for n, t in tokens.items()}
    seeds = tuple(s80.SEED + j for j in range(4))
    shown = np.arange(len(images)) < 6
    got = [s85.render_rows(lab, rows, end, inputs, bank, seeds=(s,), direct=False, keep=shown) for s in seeds]
    similar: dict[str, Any] = {}
    for label, key, middle in (("ConvNeXt", "convnext", None), ("DINO", "global", lab.global_mean.cpu())):
        z = {n: torch.stack([q[n]["DiT and RAE"][key][0].float() for q in got]) for n in tokens}  # [seed, image, D]
        z = {n: torch.nn.functional.normalize(v if middle is None else v - middle, dim=2) for n, v in z.items()}
        a, off = z["presentation"], [(i, j) for i in range(len(seeds)) for j in range(i)]
        rowwise = {"same EEG, another seed": torch.stack([(a[i] * a[j]).sum(1) for i, j in off]).mean(0)} | {
            f"{n}, same seed": (a * v).sum(2).mean(0) for n, v in z.items() if n != "presentation"}
        base = rowwise["same EEG, another seed"]
        similar[label] = {"similarity": {n: bootstrap(v) for n, v in rowwise.items()}, "minus another seed": {n: bootstrap(v - base) for n, v in rowwise.items() if v is not base}}
        _log(f"{label} similarity to the picture of a presentation: " + ", ".join(f"{n} {float(v.mean()):.3f}" for n, v in rowwise.items()))
    tile, n = 128, int(shown.sum())
    sheet = Image.new("RGB", ((1 + len(tokens) * len(seeds)) * tile, n * tile), "white")
    put = lambda v, c, r: sheet.paste(Image.fromarray(v.permute(1, 2, 0).numpy()).resize((tile, tile)), (c * tile, r * tile))  # noqa: E731
    for r in range(n):
        put(bank.rgb[int(stim[r])], 0, r)
        for c, (name, j) in enumerate((name, j) for name in tokens for j in range(len(seeds))):
            put(got[j][name]["DiT and RAE"]["rgb"][r], 1 + c, r)
    sheet.save(out / "noise.jpg", quality=88)
    write_json(out / "noise.json", s710._json_safe({"schema": "stage8_6_noise_v1", "zero_sealed_access": True, "images": len(images), "seeds": seeds, "columns": ["shown image", *tokens], "results": similar}))


# ---------------------------------------------------------------------------
# C. Images, repetitions and optimization
# ---------------------------------------------------------------------------


def data_sets(rows: s85.Rows) -> dict[str, np.ndarray]:
    """Row numbers of every training set."""
    image, subject = rows["image"], rows["subject"]
    seen: dict[int, set[int]] = {}
    for i, s in zip(image.tolist(), subject.tolist()):
        seen.setdefault(i, set()).add(s)
    everything = np.arange(len(image))
    fixed = one_presentation(rows, everything)
    out = {f"D{round(100 * q)}": fixed[np.isin(image[fixed], ids)] for q, ids in nested(image, seen, (0.25, 0.5, 1.0)).items()}
    again = repeated_within_subject(rows)
    out |= {"D100-all": everything, "Drep-1": one_presentation(rows, again), "Drep-all": again}
    both = np.array([i for i, s in seen.items() if len(s) == len(np.unique(subject))])
    shared = everything[np.isin(image, both)]
    single = [one_presentation(rows, shared[subject[shared] == s]) for s in np.unique(subject)]
    first = s85.hashed_order(both, "86/half/")[: len(both) // 2]  # the same images and row count, half of them from each subject
    mixed = np.concatenate([single[0][np.isin(image[single[0]], first)], single[1][~np.isin(image[single[1]], first)]])
    return out | {f"Dsub-{s}": v for s, v in enumerate(single)} | {"Dsub-pooled": mixed}


class Task:
    """The Stage 8.4 or Stage 8.5 training of one small head, on any set of rows."""

    def __init__(self, lab: s85.Lab, kind: str) -> None:
        self.lab, self.kind, self.bank = lab, kind, lab.fit_bank
        self.y_at = self.bank.at(lab.splits["fit"]["image"])
        self.val_at = lab.selection_bank.at(lab.splits["validation"]["image"])

    def new(self) -> torch.nn.Module:
        head, ridge = self.lab.run.pretrained
        return (GlobalReadout(head) if self.kind == "global" else CoarseHead(head.pool, ridge)).to(self.lab.run.dev).requires_grad_(True)

    def optimizer(self, m: torch.nn.Module) -> PhasedOptimizer:
        rates = RATES[self.kind]
        if self.kind == "global":
            return PhasedOptimizer({"pool": m.pool.parameters(), "projection": m.projection.parameters()}, rates, clip=1.0, warmup_fraction=0.05, floor=0.1)
        plain = [p for p in m.pool.parameters() if p.ndim < 2]
        return PhasedOptimizer({"pool": [p for p in m.pool.parameters() if p.ndim > 1], "pool bias": plain, "ridge": [m.ridge.weight], "ridge bias": [m.ridge.bias]},
                               {"pool": rates["pool"], "pool bias": rates["pool"], "ridge": rates["ridge"], "ridge bias": rates["ridge"]}, clip=1.0, warmup_fraction=0.05, floor=0.1,
                               undecayed=("pool bias", "ridge bias"))

    def losses(self, m: torch.nn.Module, batch: tuple[torch.Tensor, torch.Tensor], tokens: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        rows, age = batch
        lab, x = self.lab, self.lab.fit_tokens[rows, age].float() if tokens is None else tokens
        if self.kind == "spatial":
            return field_losses({4: m.grid(x)}, self.bank.y(self.y_at[rows]), lab.stats["center"], lab.stats["energy"], {4: 1.0})
        model = lab.run.model
        with torch.autocast(lab.run.dev.type, dtype=torch.bfloat16):
            z = m(x)
        return readout_losses(z, (self.bank.glob[self.y_at[rows]] - model.dino_mean[0]) / model.dino_scale[0], lab.run.train_mean[0], model.dino_scale[0])

    @torch.no_grad()
    def values(self, m: torch.nn.Module) -> dict[str, torch.Tensor]:
        """One value per validation image, at 510 ms and for the mean of the timings that are never trained."""
        lab, bank, acc = self.lab, self.lab.selection_bank, []
        for t in lab.validation_tokens:
            if self.kind == "global":
                acc.append(retrieval_scores(lab.global_native(t, m) - lab.global_mean, bank.glob - lab.global_mean, self.val_at))
            else:
                parts = [spatial_scores(m(t[s].float()), bank.y(self.val_at[s]), lab.stats["center"]) for s in s85._slices(len(t))]
                acc.append({k: torch.cat([p[k] for p in parts]) for k in ("4x4", "16x16")})
        keep = ("pairwise", "top10", "cosine", "rank") if self.kind == "global" else ("4x4", "16x16")
        return {f"{k} @ {p}": by_image(torch.stack([acc[i][k] for i in at]), self.val_at, len(bank.ids)) for k in keep for p, at in s85.panels(s85.PRIMARY).items()}


def _batches(lab: s85.Lab, rows: np.ndarray, steps: int, seed: int, ages: Mapping[int, float] = VARIED) -> list[list[tuple[torch.Tensor, torch.Tensor]]]:
    fit, dev = lab.splits["fit"], lab.run.dev
    image, subject = fit["image"][rows], fit["subject"][rows]
    each = len(np.unique(image)) // BATCH
    if not each:
        raise ValueError(f"{len(np.unique(image))} images do not fill a batch")
    order = rows[presentation_schedule(image, subject, -(-steps // each), BATCH, seed)[:steps]]
    when = timing_schedule(order.shape, ages, seed)
    parts = np.array_split(np.arange(steps), min(CHECKS, steps))
    return [[(torch.as_tensor(order[k], device=dev), torch.as_tensor(when[k], device=dev)) for k in p] for p in parts]


def scaling(lab: s85.Lab, out: Path) -> None:
    """Both heads on every data set: with the same number of updates, and with 12 passes over the images."""
    fit, sets, path = lab.splits["fit"], data_sets(lab.splits["fit"]), out / "scaling.json"
    if TINY:  # too few repeated images for a batch
        sets = {n: v for n, v in sets.items() if len(np.unique(fit["image"][v])) >= BATCH}
    size = {n: {"rows": len(v), "images": len(np.unique(fit["image"][v])), "by_subject": np.bincount(fit["subject"][v], minlength=2).tolist()} for n, v in sets.items()}
    _log(f"data sets: {json.dumps(size)}")
    (out / "scaling").mkdir(exist_ok=True)
    report: dict[str, Any] = {"schema": "stage8_6_scaling_v1", "zero_sealed_access": True, "sets": size, "steps": STEPS, "batch": BATCH, "seeds": SEEDS, "rates": RATES, "runs": {}, "results": {}}
    pairs = (("D50", "D25"), ("D100", "D50"), ("D100", "D25"), ("D100-all", "D100"), ("Drep-all", "Drep-1"), ("Dsub-pooled", "Dsub-0"), ("Dsub-pooled", "Dsub-1"))
    for kind in ("global", "spatial"):
        task = Task(lab, kind)
        start = task.values(task.new().eval())
        for schedule in ("equal updates", "equal passes"):
            values = {"untrained": start}
            for name, rows in sets.items():
                passes_ = max(1, size[name]["images"] // BATCH) * (1 if TINY else 12)
                steps = STEPS if schedule == "equal updates" else passes_
                per_seed = []
                for seed in SEEDS:
                    label, t0 = f"{kind}, {schedule}, {name}, seed {seed}", time.time()
                    m = task.new()
                    torch.manual_seed(seed)
                    score: Callable[[], dict[str, float]] = lambda m=m: {"score": float(task.values(m)[f"{'pairwise' if kind == 'global' else '4x4'} @ off-center"].nanmean())}
                    best, r = train_head(m, task.optimizer(m), _batches(lab, rows, steps, seed), lambda b, m=m: task.losses(m, b), score, lambda q: True,
                                         out / "scaling" / f"{digest(label)[:16]}.pt", digest({"label": label, "rows": rows.tolist(), "steps": steps, "rates": RATES[kind], "split": lab.split_report["digest"]}))
                    last = task.values(m.eval())
                    m.load_state_dict(best)
                    per_seed.append(task.values(m.eval()))
                    report["runs"][label] = {"steps": steps, "best_check": r["used"]["epoch"], "scores": [c["score"] for c in r["checks"]], "last": {k: float(v.nanmean()) for k, v in last.items()}}
                    _log(f"{label}: {steps} steps, {r['checks'][0]['score']:.4f} -> {r['used']['score']:.4f}, last {r['checks'][-1]['score']:.4f}, {time.time() - t0:.0f} s")
                values[name] = {k: torch.stack([v[k] for v in per_seed]).mean(0) for k in start}
            report["results"][f"{kind}, {schedule}"] = s85.compare(values, [*pairs, *((n, "untrained") for n in sets)])
            write_json(path, s710._json_safe(report))


DEPTHS = (3, 6, 9, 12)  # of 12 encoder layers
OTHER = tuple(a for a in range(460, 561, 5) if a not in UNSEEN and a != CENTRE)
DENSE = {CENTRE: 0.40} | {a: 0.60 / len(OTHER) for a in OTHER}


@torch.no_grad()
def _sources(lab: s85.Lab, rows: s85.Rows, age: int | np.ndarray) -> dict[str, Callable[[], torch.Tensor]]:
    """Representations of the same windows, flattened. Computed when asked for: each may take 1.5 GB."""
    run, dev = lab.run, lab.run.dev
    x, who = s84.cut(run, rows, age), torch.as_tensor(rows["subject"], device=dev)
    backbone = run.frozen.backbone
    stack = next(m for n, m in backbone.named_modules() if n.endswith("model.encoder"))  # 12 blocks and a norm

    def encoded(layer: int | None, lora: bool, affine: bool) -> torch.Tensor:
        """Output of a layer, or the final tokens. Without `lora` the released encoder is read."""
        out = []
        with torch.no_grad() if lora else backbone.disable_adapter():
            for s in s85._slices(len(x), 256):
                seen: list[torch.Tensor] = []
                hook = stack.layers[str((layer or 12) - 1)].register_forward_hook(lambda m, a, o: seen.append(o[0] if isinstance(o, tuple) else o))  # noqa: B023
                try:
                    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16):
                        t = run.frozen.forward_tokens(x[s].to(dev), run.position[who[s]])
                        hidden = torch.cat([v.reshape(-1, 67, v.shape[-1]) for v in seen])[:, :63]  # windows are packed in one row: 63 electrodes, 4 registers
                        last = stack.norm(hidden) if layer == 12 else None
                        final = run.stack.affine(t.unflatten(1, (63, -1)), run.affine[who[s]]).flatten(1, 2) if affine else t
                finally:
                    hook.remove()
                if last is not None and torch.nn.functional.cosine_similarity(last.float().flatten(1), t.float().flatten(1)).min() < 0.99:
                    raise ValueError("the hooked layer does not hold the electrode tokens in its first 63 places")
                out.append((final if layer is None else hidden).flatten(1).half())
        return finite("probe features", torch.cat(out))

    tokens = lambda: encoded(None, True, True).unflatten(1, (63, -1))  # noqa: E731
    read = lambda pool: (lambda: (lambda t: torch.cat([pool(t[s].float()) for s in s85._slices(len(t))]).half())(tokens()))  # noqa: E731
    return {"raw EEG": lambda: x.flatten(1).to(dev)} | {f"layer {d}": (lambda d=d: encoded(d, True, False)) for d in DEPTHS} | {
        "tokens": lambda: encoded(None, True, True), "tokens without affine": lambda: encoded(None, True, False), "tokens without LoRA": lambda: encoded(None, False, True),
        "released encoder": lambda: encoded(None, False, False), "pool A": read(lab.a.pool), "pool C": read(lab.c.pool), "global prediction": lambda: lab.global_native(tokens())}


@torch.no_grad()
def probes(lab: s85.Lab, out: Path) -> None:
    """What a linear readout finds at every place between the EEG and the two pools, for the global offset and the 4x4 field."""
    split, dev, m = lab.splits, lab.run.dev, lab.run.model
    fit, cal, val, stats = split["fit"], split["calibration"], split["validation"], lab.stats
    ages = np.array(list(VARIED))[timing_schedule((len(fit["image"]),), VARIED, 33)]
    timings = _timings(cal)["off-center"]
    places = {"fit": _sources(lab, fit, ages), "cal": _sources(lab, cal, timings)} | {a: _sources(lab, val, a) for a in s85.PRIMARY}
    y_at, sel = lab.fit_bank.at(fit["image"]), lab.selection_bank
    at = {k: sel.at(v["image"]) for k, v in (("cal", cal), ("val", val))}
    coefficients = lambda bank, rows: torch.cat([spatial_to_dct15(pooled(bank.y(rows[s]), 4)).flatten(1) for s in s85._slices(len(rows), 512)])  # noqa: E731
    y = {"global": ((lab.fit_bank.glob - m.dino_mean[0]) / m.dino_scale[0])[y_at], "spatial": coefficients(lab.fit_bank, y_at)}

    def score(kind: str, pred: torch.Tensor, where: str) -> dict[str, torch.Tensor]:
        if kind == "global":
            q = retrieval_scores(pred * m.dino_scale[0] + m.dino_mean[0] - lab.global_mean, sel.glob - lab.global_mean, at[where])
            return {k: q[k] for k in ("pairwise", "top10", "cosine")}
        grid = dct15_to_spatial(pred.unflatten(1, (15, -1)))
        parts = [spatial_scores(expanded(grid[s]), sel.y(at[where][s]), stats["center"]) for s in s85._slices(len(grid))]
        return {"4x4": torch.cat([p["4x4"] for p in parts])}

    values: dict[str, dict[str, torch.Tensor]] = {}
    info: dict[str, Any] = {}
    kept: dict[str, dict[Any, torch.Tensor]] = {}
    for name in places["fit"]:
        t0, x = time.time(), places["fit"][name]()
        p = Probe(x)
        train = p.scores(x)
        del x
        seen = {k: p.scores(places[k][name]()) for k in ("cal", *s85.PRIMARY)}
        kept[name] = {"fit": train} | seen if name in ("tokens", "global prediction") else {}
        info[name], values[name] = {"components": len(p.values)}, {}
        for kind, key in (("global", "pairwise"), ("spatial", "4x4")):
            w = p.fit(train, y[kind])
            inner = {a: float(score(kind, seen["cal"] @ b + c, "cal")[key].nanmean()) for a, (b, c) in w.items()}
            a = max(inner, key=inner.get)
            each = [score(kind, seen[k] @ w[a][0] + w[a][1], "val") for k in s85.PRIMARY]
            values[name] |= {f"{k} @ {q}": by_image(torch.stack([each[i][k] for i in idx]), at["val"], len(sel.ids)) for k in each[0] for q, idx in s85.panels(s85.PRIMARY).items()}
            info[name][kind] = {"penalty": a, "calibration": inner}
        _log(f"probe {name}: " + ", ".join(f"{k} {float(v.nanmean()):.4f}" for k, v in values[name].items() if k.startswith(("pairwise", "4x4"))) + f", {time.time() - t0:.0f} s")
        del p, seen
        torch.cuda.empty_cache()
    result = s85.compare(values, [(n, "tokens") for n in values] + [("tokens", "released encoder"), ("tokens without affine", "released encoder"), ("tokens without LoRA", "released encoder")])

    # Do the tokens hold something about the layout that the global prediction does not?
    fold = torch.as_tensor(np.array([i % 5 for i in np.unique(fit["image"], return_inverse=True)[1]]), device=dev)
    small = lambda x, t, z, a: (z - z.mean(0)) @ torch.linalg.solve(torch.cov(x.T) * (len(x) - 1) + a * x.square().sum() / x.shape[1] * torch.eye(x.shape[1], device=dev), x.T @ (t - t.mean(0))) + t.mean(0)  # noqa: E731
    a, b = kept["global prediction"], kept["tokens"]
    rest = torch.empty_like(y["spatial"])
    for f in range(5):
        rest[fold == f] = y["spatial"][fold == f] - small(a["fit"][fold != f], y["spatial"][fold != f], a["fit"][fold == f], 0.1)
    y_val, gain = coefficients(sel, at["val"]), {}
    for q, idx in s85.panels(s85.PRIMARY).items():
        row = []
        for i in idx:
            first = small(a["fit"], y["spatial"], a[s85.PRIMARY[i]], 0.1)
            second = small(b["fit"], rest, b[s85.PRIMARY[i]], 1.0)
            row.append((y_val - first).square().sum(1) - (y_val - first - second).square().sum(1))
        gain[q] = bootstrap(by_image(torch.stack(row), at["val"], len(sel.ids)) / (y_val - y["spatial"].mean(0)).square().sum(1).mean())
    _log(f"field variance that the tokens add to the global prediction: {gain}")

    # Averages of several presentations of an image
    shown = {j: np.flatnonzero(val["image"] == j) for j in np.unique(val["image"])}
    z, repeated = lab.global_native(lab.validation_tokens[0]), {}
    for k in (2, 4):
        some = {j: v[:k] for j, v in shown.items() if len(v) >= k}
        if len(some) >= 20:
            ids = sel.at(np.array(list(some)))
            one, mean = (torch.stack([z[torch.as_tensor(v[:n], device=dev)].mean(0) for v in some.values()]) - lab.global_mean for n in (1, k))
            q = {n: retrieval_scores(v, sel.glob - lab.global_mean, ids)["pairwise"] for n, v in (("one", one), ("mean", mean))}
            repeated[k] = {"images": len(some)} | {n: bootstrap(v) for n, v in q.items()} | {"gain": bootstrap(q["mean"] - q["one"])}
    write_json(out / "probes.json", s710._json_safe({"schema": "stage8_6_probes_v1", "zero_sealed_access": True, "layers": DEPTHS, "of": 12, "probes": info, "results": result, "added_by_tokens": gain, "repetitions": repeated}))


def timing(lab: s85.Lab, out: Path) -> None:
    """Five trained window ends against 40% at 510 ms and the rest spread over all other steps of 5 ms."""
    fit, dev, run = lab.splits["fit"], lab.run.dev, lab.run
    start = np.round((fit["onset"] + 460 - 500) / 5).astype(int)
    signal = torch.from_numpy(np.stack([run.data[int(i)].signals[int(r)][:, a : a + 120] for i, r, a in zip(fit["subject"], fit["rec"], start)])).float().to(dev)
    who, spread = torch.as_tensor(fit["subject"], device=dev), torch.arange(100, device=dev)
    values: dict[str, dict[str, torch.Tensor]] = {}
    runs: dict[str, Any] = {}
    (out / "scaling").mkdir(exist_ok=True)
    for kind in ("global", "spatial"):
        task = Task(lab, kind)
        for arm, ages in (("five ages", VARIED), ("every 5 ms", DENSE)):
            places, per_seed = torch.tensor([(a - 460) // 5 for a in ages], device=dev), []
            for seed in SEEDS:
                m = task.new()
                torch.manual_seed(seed)
                batches = _batches(lab, np.arange(len(start)), STEPS, seed, ages)

                def losses(b: tuple[torch.Tensor, torch.Tensor], m: torch.nn.Module = m, places: torch.Tensor = places) -> dict[str, torch.Tensor]:
                    at = places[b[1]][:, None] + spread
                    x = signal[b[0]].gather(2, at[:, None].expand(-1, 63, -1))
                    return task.losses(m, b, run.encode(run.frozen, x, who[b[0]]))  # noqa: B023

                name = "pairwise" if kind == "global" else "4x4"
                score = lambda m=m, name=name: {"score": float(task.values(m)[f"{name} @ off-center"].nanmean())}  # noqa: B023, E731
                label = f"timing, {kind}, {arm}, seed {seed}"
                best, r = train_head(m, task.optimizer(m), batches, losses, score, lambda q: True, out / "scaling" / f"{digest(label)[:16]}.pt",
                                     digest({"label": label, "steps": STEPS, "ages": {str(k): v for k, v in ages.items()}, "split": lab.split_report["digest"]}))
                m.load_state_dict(best)
                per_seed.append(task.values(m.eval()))
                runs[label] = [c["score"] for c in r["checks"]]
                _log(f"{label}: {r['checks'][0]['score']:.4f} -> {r['used']['score']:.4f}")
            values.setdefault(arm, {}).update({k: torch.stack([v[k] for v in per_seed]).mean(0) for k in per_seed[0]})
    result = s85.compare(values, [("every 5 ms", "five ages")])
    d = {k: v["mean"] for k, v in result["differences"]["every 5 ms - five ages"].items()}
    adopted = d["pairwise @ off-center"] >= 0.005 and d["pairwise @ aligned"] >= -0.01
    write_json(out / "timing.json", s710._json_safe({"schema": "stage8_6_timing_v1", "zero_sealed_access": True, "steps": STEPS, "seeds": SEEDS, "runs": runs, "results": result, "adopted": adopted}))
    _log(f"window ends every 5 ms: {d}; {'adopted' if adopted else 'five ages are kept'}")


# ---------------------------------------------------------------------------
# D. Labels of training images
# ---------------------------------------------------------------------------


def labels(lab: s85.Lab, out: Path) -> None:
    """Concept membership from the verified tables and appearance from pixels, for fit and selection images only."""
    from concurrent.futures import ThreadPoolExecutor

    root = Path(__file__).resolve().parents[1] / "docs/assets/stage7_10"
    source = root / "things_concept_annotations.csv"
    with source.open(newline="") as f:
        table = {row["concept_id"]: row for row in csv.DictReader(f)}
    fit, sel = lab.fit_bank, lab.selection_bank
    name = lambda i: f"stim-train{i + 1:05d}"  # noqa: E731
    concept = lambda ids: [concept_id_from_folder(Path(lab.run.paths[name(i)]).parent.name) for i in ids.tolist()]  # noqa: E731
    names, y_fit = concept_labels(concept(fit.ids), table)
    _, y_sel = concept_labels(concept(sel.ids), table)
    val = torch.isin(sel.ids, torch.as_tensor(np.unique(lab.splits["validation"]["image"]), device=lab.run.dev)).cpu()
    ok = torch.ones(len(names), dtype=torch.bool) if TINY else eligible(y_fit, y_sel[val])
    parts = [fit.ids[k].tolist() for k in s85._slices(len(fit.ids), 64)]
    with ThreadPoolExecutor(16) as pool:
        measured = [appearance(x.to(lab.run.dev)) for x in pool.map(lambda ids: s710.s71.load_gt_rgb_256(lab.run.paths, [name(i) for i in ids]), parts)]
    a_fit = torch.stack([torch.cat([m[k] for m in measured]) for k in measured[0]], 1)
    chosen = [appearance(sel.rgb[k].to(lab.run.dev).float() / 255) for k in s85._slices(len(sel.ids), 64)]
    a_sel = torch.stack([torch.cat([m[k] for m in chosen]) for k in measured[0]], 1)
    mean, scale = a_fit.mean(0), a_fit.std(0)
    if not (scale > 1e-6).all():
        raise ValueError(f"constant appearance measures: {scale.tolist()}")
    torch.save({"split": lab.split_report["digest"], "semantics": [n for n, k in zip(names, ok) if k], "appearance": list(measured[0]), "semantics fit": y_fit[:, ok], "semantics selection": y_sel[:, ok],
                "appearance fit": ((a_fit - mean) / scale).cpu(), "appearance selection": ((a_sel - mean) / scale).cpu()}, out / "labels.pt")
    count = lambda y: {n: {"yes": int((y[:, k] == 1).sum()), "no": int((y[:, k] == 0).sum()), "unknown": int(y[:, k].isnan().sum())} for k, n in enumerate(names)}  # noqa: E731
    write_json(out / "labels.json", s710._json_safe({
        "schema": "stage8_6_labels_v1", "zero_sealed_access": True, "meaning": "concept membership, not visible content; blank entries of the tables are unknown", "source": {"file": source.name, "sha256": sha256_file(source)},
        "visible_content": "not annotated: no local annotator is stored, and no human audit exists", "fit": count(y_fit), "validation": count(y_sel[val]), "used": [n for n, k in zip(names, ok) if k],
        "appearance": {k: {"mean": float(m), "sd": float(v)} for k, m, v in zip(measured[0], mean, scale)}}))
    _log(f"{int(ok.sum())} of {len(names)} concept labels have enough images: {[n for n, k in zip(names, ok) if k]}; {a_fit.shape[1]} appearance measures")


# ---------------------------------------------------------------------------
# E, F. Joint training
# ---------------------------------------------------------------------------

EPOCHS = {1: 4, 2: 8, 3: 12, 4: 8} if not TINY else {1: 1, 2: 1, 3: 1, 4: 1}
SIMPLER = 0.05  # J within which the smaller model is preferred


class Joint:
    """Training of the multi-query student on rows of the fit split. A state is everything that a later block continues."""

    ages: Mapping[int, float] = VARIED  # trained timings and their shares

    def __init__(self, lab: s85.Lab, out: Path) -> None:
        self.lab, self.dir, dev = lab, out / "joint", lab.run.dev
        self.dir.mkdir(exist_ok=True)
        stats, self.fit, self.val, self.cached = lab.stats, lab.splits["fit"], lab.splits["validation"], True
        self.y_at, self.val_at = lab.fit_bank.at(self.fit["image"]), lab.selection_bank.at(self.val["image"])
        bank = torch.load(out / "labels.pt", weights_only=True)
        if bank["split"] != lab.split_report["digest"]:
            raise ValueError("the labels belong to another split")
        self.labels = {k: v.to(dev).float() for k, v in bank.items() if torch.is_tensor(v)}
        self.names = {k: bank[k] for k in ("semantics", "appearance")}
        m, aligned = lab.run.model, list(VARIED).index(CENTRE)
        self.teacher = s84.apply(lab.c, lab.fit_tokens[:, aligned]).float()
        coarse = torch.cat([lab.s0.ridge(lab.s0.pool(lab.fit_tokens[s, aligned].float()).float()).float() for s in s85._slices(len(self.teacher), 512)])
        rms = lambda v: float(v.square().mean().sqrt())  # noqa: E731
        self.rms, self.aligned = (rms(self.teacher), rms(coarse)), aligned
        self.space = {"mean": lab.run.train_mean[0], "scale": m.dino_scale[0], "center": stats["center"], "energy": stats["energy"], "positive_weight": positive_weight(self.labels["semantics fit"])}
        self.reference = self.scores(self.start(1, 33))[0]
        _log(f"R0 on the validation images: {self.reference}")

    def widen(self, more: s85.Rows) -> None:
        """Rows of further participants join the training. Their tokens do not fit on the GPU: all windows are encoded when used."""
        lab, both = self.lab, merged(self.fit, more)
        extra = torch.cat([s84.apply(lab.c, lab.tokens(s85._take(more, np.arange(len(more["image"]))[s]), CENTRE)).float() for s in s85._slices(len(more["image"]), 4096)])
        self.fit, self.cached, self.teacher, self.y_at = both, False, torch.cat([self.teacher, extra]), lab.fit_bank.at(both["image"])
        for k in ("eeg", "subject"):
            self.__dict__.pop(k, None)
        lab.__dict__.pop("fit_tokens", None)
        torch.cuda.empty_cache()

    # -- states ---------------------------------------------------------------

    def start(self, queries: int, seed: int) -> dict[str, Any]:
        torch.manual_seed(seed)
        lab = self.lab
        m = Student(lab.c, lab.s0, queries, self.rms, len(self.names["semantics"]), len(self.names["appearance"])).to(lab.run.dev)
        return {"student": m, "ubm": None, "affine": None, "schedule": GroupSchedule(m.groups())}

    def adapted(self, state: dict[str, Any], affine: bool) -> dict[str, Any]:
        """Own copies of the encoder and the subject affine join the state. Rates and moments of the readout stay."""
        run, m = self.lab.run, state["student"]
        ubm, own = copy.deepcopy(run.frozen), copy.deepcopy(run.stack.affine)
        set_ubm_lora_trainable(ubm, True)
        groups = state["schedule"].groups | {"lora": [p for n, p in ubm.backbone.named_parameters() if "lora_" in n]}
        if affine:
            groups["affine"] = [p for i in run.affine.tolist() for p in (own.delta_gamma[i], own.beta_params[i])]
        schedule = GroupSchedule(groups, state["schedule"].peaks)
        schedule.load_state_dict(state["schedule"].state_dict())
        return self.mode({"student": m, "ubm": ubm, "affine": own, "schedule": schedule}, False)

    @staticmethod
    def mode(state: dict[str, Any], training: bool) -> dict[str, Any]:
        """Dropout of readout and LoRA on or off. Making LoRA trainable also switches its dropout on, so scoring has to switch it off."""
        for k in ("student", "ubm"):
            if state[k] is not None:
                state[k].train(training)
        return state

    def weights(self, state: Mapping[str, Any]) -> dict[str, Any]:
        out = {"student": state["student"].state_dict()}
        if state["ubm"] is not None:
            out |= {"lora": {n: p for n, p in state["ubm"].backbone.named_parameters() if "lora_" in n}, "affine": state["affine"].state_dict()}
        return {k: {n: v.detach().cpu().clone() for n, v in d.items()} for k, d in out.items()}

    @staticmethod
    def training(schedule: GroupSchedule, audit: Audit, weights: Mapping[str, float], epoch: int, generator: torch.Generator) -> dict[str, Any]:
        """Everything besides the weights that decides the next update: moments, rates, counters, loss weights and random states."""
        rng = {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [], "generator": generator.get_state()}
        return copy.deepcopy({"schedule": schedule.state_dict(), "audit": audit.state_dict(), "weights": dict(weights), "epoch": epoch, "rng": rng})

    def restore(self, state: Mapping[str, Any], saved: Mapping[str, Any]) -> None:
        state["student"].load_state_dict(saved["student"])
        if state["ubm"] is not None and "lora" in saved:
            with torch.no_grad():
                for n, p in state["ubm"].backbone.named_parameters():
                    if "lora_" in n:
                        p.copy_(saved["lora"][n])
            state["affine"].load_state_dict(saved["affine"])

    def load(self, queries: int, seed: int, name: str, rates: bool = True) -> dict[str, Any]:
        """The best weights of a finished block. If the training goes on, also the rates and moments of that same epoch."""
        saved, state = torch.load(self.dir / f"{name}.pt", weights_only=True, map_location="cpu"), self.start(queries, seed)
        if "lora" in saved["best"]:
            state = self.adapted(state, "affine" in saved["schedule"]["state"])
        if rates:
            if "best_training" not in saved:
                raise ValueError(f"{name} holds the optimizer of its last epoch only: start with a new one")
            state["schedule"].load_state_dict(saved["best_training"]["schedule"])
        self.restore(state, saved["best"])
        return self.mode(state, False)

    # -- data -----------------------------------------------------------------

    @cached_property
    def eeg(self) -> torch.Tensor:
        """`[row, timing, 63, 100]` windows of the fit rows."""
        return torch.stack([s84.cut(self.lab.run, self.fit, a).half() for a in self.ages], 1).to(self.lab.run.dev)  # stored in half precision

    @cached_property
    def validation_eeg(self) -> list[torch.Tensor]:
        return [s84.cut(self.lab.run, self.val, a).to(self.lab.run.dev) for a in s85.PRIMARY]

    def encode(self, state: Mapping[str, Any], x: torch.Tensor, subject: torch.Tensor) -> torch.Tensor:
        run = self.lab.run
        with torch.autocast(run.dev.type, dtype=torch.bfloat16):
            t = (state["ubm"] or run.frozen).forward_tokens(x.float(), run.position[subject])
            return (state["affine"] or run.stack.affine)(t.unflatten(1, (63, -1)), run.affine[subject]).flatten(1, 2).float()

    def _validation(self, state: Mapping[str, Any], i: int) -> torch.Tensor:
        who = torch.as_tensor(self.val["subject"], device=self.lab.run.dev)
        return torch.cat([self.encode(state, self.validation_eeg[i][s], who[s]) for s in s85._slices(len(who))])

    @cached_property
    def validation_tokens(self) -> list[torch.Tensor]:
        """Tokens of the frozen encoder in the same batches as those of a trained one: rounding must not separate the arms."""
        with torch.no_grad():
            return [self._validation({"ubm": None, "affine": None}, i) for i in range(len(s85.PRIMARY))]

    @cached_property
    def subject(self) -> torch.Tensor:
        return torch.as_tensor(self.fit["subject"], device=self.lab.run.dev)

    def batch(self, state: Mapping[str, Any], rows: torch.Tensor, age: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        lab, at = self.lab, self.y_at[rows]
        m = lab.run.model
        x = lab.fit_tokens[rows, age].float() if state["ubm"] is None and self.cached else self.encode(state, self.eeg[rows, age], self.subject[rows])
        return x, {"global": (lab.fit_bank.glob[at] - m.dino_mean[0]) / m.dino_scale[0], "field": lab.fit_bank.y(at), "teacher": torch.where((age == self.aligned)[:, None], self.teacher[rows], torch.nan),
                   "l06": lab.run.targets["l06"][lab.fit_bank.ids[at]], "semantics": self.labels["semantics fit"][at], "appearance": self.labels["appearance fit"][at]}

    # -- validation -----------------------------------------------------------

    @torch.no_grad()
    def scores(self, state: Mapping[str, Any]) -> tuple[dict[str, float], dict[str, torch.Tensor]]:
        """Means that decide, and one value per image and measure."""
        lab, m, bank = self.lab, state["student"].eval(), self.lab.selection_bank
        acc, outs = [], []
        for i in range(len(s85.PRIMARY)):
            t = self.validation_tokens[i] if state["ubm"] is None else self._validation(state, i)
            parts = [m(t[s].float(), auxiliary=True) for s in s85._slices(len(t))]
            o = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
            g = o["global"] * lab.run.model.dino_scale[0] + lab.run.model.dino_mean[0]
            v = {k: r for k, r in retrieval_scores(g - lab.global_mean, bank.glob - lab.global_mean, self.val_at).items() if k in ("pairwise", "top10", "cosine", "rank")}
            f = [spatial_scores(expanded(o["grid"][s]), bank.y(self.val_at[s]), lab.stats["center"]) for s in s85._slices(len(t))]
            acc.append(v | {k: torch.cat([q[k] for q in f]) for k in ("4x4", "16x16")})
            outs.append(o)
        values = {f"{k} @ {p}": by_image(torch.stack([acc[i][k] for i in at]), self.val_at, len(bank.ids)) for k in acc[0] for p, at in s85.panels(s85.PRIMARY).items()}
        off = s85.panels(s85.PRIMARY)["off-center"]
        ids = self.val_at.unique()
        mean = lambda k: torch.stack([torch.stack([outs[i][k].float() for i in off]).mean(0)[self.val_at == j].mean(0) for j in ids])  # noqa: E731
        semantics, looks = mean("semantics"), mean("appearance")
        auc = [auroc(semantics[:, k], self.labels["semantics selection"][ids, k]) for k in range(semantics.shape[1])]
        r2 = explained(looks, self.labels["appearance selection"][ids])
        l06 = float(np.mean([float(l06_loss(outs[i]["l06 global"], outs[i]["l06 grid"], lab.run.targets["l06"][bank.ids[self.val_at]])) for i in off]))
        at = lambda k: float(values[k].nanmean())  # noqa: E731
        s = {"global": at("pairwise @ off-center"), "global aligned": at("pairwise @ aligned"), "spatial": at("4x4 @ off-center"), "spatial aligned": at("4x4 @ aligned"),
             "semantics": float(np.nanmean(auc)), "appearance": float(r2.mean()), "l06": -l06}
        self.last_heads = {"AUROC": dict(zip(self.names["semantics"], auc)), "R2": dict(zip(self.names["appearance"], r2.tolist()))}
        return s, values

    @torch.no_grad()
    def by_person(self, state: Mapping[str, Any], validation: s85.Rows) -> dict[str, dict[str, torch.Tensor]]:
        """Off-center scores on validation images for every participant in the rows."""
        lab, res, m, bank = self.lab, {}, state["student"].eval(), self.lab.selection_bank
        for i in np.unique(validation["subject"]):
            rows = s85._take(validation, np.flatnonzero(validation["subject"] == i))
            at, who, acc = bank.at(rows["image"]), torch.as_tensor(rows["subject"], device=lab.run.dev), []
            for a in UNSEEN:
                x = s84.cut(lab.run, rows, a).to(lab.run.dev)
                parts = [m(self.encode(state, x[s], who[s])) for s in s85._slices(len(x))]
                g = torch.cat([p["global"] for p in parts]) * lab.run.model.dino_scale[0] + lab.run.model.dino_mean[0]
                f = torch.cat([spatial_scores(expanded(p["grid"]), bank.y(at[s]), lab.stats["center"])["4x4"] for p, s in zip(parts, s85._slices(len(x)))])
                acc.append({"pairwise": retrieval_scores(g - lab.global_mean, bank.glob - lab.global_mean, at)["pairwise"], "4x4": f})
            res[lab.run.names[i]] = {k: by_image(torch.stack([v[k] for v in acc]), at, len(bank.ids)) for k in acc[0]}
        return res

    # -- one block --------------------------------------------------------------

    def plan(self, number: int, seed: int) -> tuple[np.ndarray, int]:
        """`[steps, batch]` rows and the number of epochs they are divided into. -1 is an empty place."""
        return presentation_schedule(self.fit["image"], self.fit["subject"], EPOCHS[number], BATCH, 100 * seed + number), EPOCHS[number]

    def block(self, name: str, state: dict[str, Any], number: int, seed: int, weights: Mapping[str, float], *, halved: bool = False, taper: bool = False) -> dict[str, Any]:
        """Up to `EPOCHS[number]` passes. The best acceptable epoch is kept, or the entry if none is better. Continues an interrupted run."""
        path, m, schedule = self.dir / f"{name}.pt", state["student"], state["schedule"]
        order, epochs = self.plan(number, seed)
        key = digest({"name": name, "seed": seed, "weights": dict(weights), "epochs": epochs, "rows": len(self.fit["image"]), "split": self.lab.split_report["digest"], "entry": state_digest(m), "peaks": schedule.peaks, "order": digest(order.tolist()), "halved": halved, "taper": taper})
        when = timing_schedule(order.shape, self.ages, 100 * seed + number)
        each, now_weights, audit = len(order) // epochs, dict(weights), Audit()
        generator = torch.Generator()
        saved = load_checkpoint(path, key, generator)
        judged = lambda s: s | {"J": improvement(s, self.reference)}  # noqa: E731
        self.mode(state, False)
        if saved is None:
            torch.manual_seed(1000 * seed + number)  # dropout does not depend on what ran before
            s = judged(self.scores(state)[0])
            schedule.scale = 0.5 if halved else 1.0
            schedule.unlock([k for k in schedule.state if BLOCK[k] <= number and (k not in AUXILIARY or weights.get(k))], len(order))
            saved = {"epoch": 0, "best": self.weights(state), "best_training": self.training(schedule, audit, now_weights, 0, generator), "checks": [{"epoch": 0, "acceptable": True, **s}], "history": [], "seconds": 0.0}
        else:
            self.restore(state, saved["now"])
            schedule.load_state_dict(saved["schedule"])
            audit.load_state_dict(saved["audit"])
            now_weights = saved["weights"]
        for e in range(saved["epoch"], epochs):
            if not any(schedule.on(k) for k in schedule.state if k not in AUXILIARY):
                break  # everything is frozen; also true when a finished block is read again
            t0 = time.time()
            self.mode(state, True)
            shared = [p for k in ("attention", "lora", "affine") for p in schedule.groups.get(k, ()) if p.requires_grad]
            fade = 1 - 0.8 * min(1.0, (e + 1) / 4) if taper else 1.0
            for k in range(e * each, (e + 1) * each):
                rows, age = (torch.as_tensor(v[k][order[k] >= 0], device=self.lab.run.dev) for v in (order, when))
                x, y = self.batch(state, rows, age)
                used = {n: w * (fade if n in AUXILIARY else 1.0) for n, w in now_weights.items() if w}
                terms = student_losses(m(x, auxiliary=any(n in used for n in AUXILIARY)), y, self.space, used)
                finite("loss", torch.stack(list(terms.values())))
                if k % 100 == 0:
                    audit(k, terms, shared, now_weights)
                    saved["history"].append({"step": k, **{n: float(v.detach()) for n, v in terms.items()}, "rates": {g: schedule.rate(g) for g in schedule.state}})
                sum(terms.values()).backward()
                schedule.step()
            self.mode(state, False)
            s = judged(self.scores(state)[0])
            s |= {"epoch": e + 1, "acceptable": acceptable(s, self.reference)}
            events = schedule.observe(s)
            if s["acceptable"] and s["J"] > max(c["J"] for c in saved["checks"] if c["acceptable"]):
                saved["best"] = self.weights(state)
                saved["best_training"] = self.training(schedule, audit, now_weights, e + 1, generator)
            saved["checks"].append(s | {"events": events})
            saved |= {"epoch": e + 1, "now": self.weights(state), "schedule": schedule.state_dict(), "audit": audit.state_dict(), "weights": now_weights, "seconds": saved["seconds"] + time.time() - t0}
            saved["memory_gb"] = torch.cuda.max_memory_allocated() / 2**30
            save_checkpoint(path, key, generator, {k: v for k, v in saved.items() if k not in ("run_digest", "rng")})
            _log(f"{name}, epoch {e + 1}: J {s['J']:+.3f}, global {100 * s['global']:.2f} / {100 * s['global aligned']:.2f}, 4x4 {s['spatial']:.4f} / {s['spatial aligned']:.4f}, "
                 f"AUROC {s['semantics']:.3f}, R2 {s['appearance']:.3f}{'' if s['acceptable'] else ', aligned loss'} {events or ''}, {time.time() - t0:.0f} s")
        self.restore(state, saved["best"])
        schedule.load_state_dict(saved["best_training"]["schedule"])  # the next block continues this epoch, not the last one
        used = max((c for c in saved["checks"] if c["acceptable"]), key=lambda c: c["J"])
        final, values = self.scores(state)
        heads = self.last_heads
        return {"used": used, "checks": saved["checks"], "history": saved["history"], "audit": saved.get("audit"), "seconds": saved["seconds"], "memory_gb": saved.get("memory_gb"), "scores": final, "heads": heads, "values": values}


def _loss_weights(auxiliary: Sequence[str]) -> dict[str, float]:
    return {k: v for k, v in WEIGHTS.items() if k not in AUXILIARY or k in auxiliary}


def _chosen(results: Mapping[str, Mapping[str, Any]], simplest_first: Sequence[str]) -> str:
    """The simplest arm within 0.05 J of the best."""
    best = max(results[k]["used"]["J"] for k in simplest_first)
    return next(k for k in simplest_first if results[k]["used"]["J"] >= best - SIMPLER)


def _report(joint: Joint, out: Path, phase: str, results: Mapping[str, dict[str, Any]], choice: Mapping[str, Any]) -> None:
    base = joint.scores(joint.start(1, 33))[1]
    values = {"R0": base} | {k: r["values"] for k, r in results.items()}
    write_json(out / f"{phase}.json", s710._json_safe({
        "schema": f"stage8_6_{phase}_v1", "zero_sealed_access": True, "R0": joint.reference, "choice": choice, "arms": {k: {n: v for n, v in r.items() if n != "values"} for k, r in results.items()},
        "comparison": s85.compare(values, [(k, "R0") for k in results] + [(a, b) for a in results for b in results if a != b])}))
    _log(f"{phase}: " + ", ".join(f"{k} J {r['used']['J']:+.3f}" for k, r in results.items()) + f"; chosen {choice}")


def _readout(joint: Joint, name: str, queries: int, auxiliary: Sequence[str], seed: int) -> dict[str, Any]:
    state, w = joint.start(queries, seed), _loss_weights(auxiliary)
    first = joint.block(f"{name}_b1", state, 1, seed, w)
    second = joint.block(f"{name}_b2", state, 2, seed, w)
    return second | {"block 1": {k: first[k] for k in ("used", "checks", "seconds")}, "parameters": sum(p.numel() for g in state["schedule"].groups.values() for p in g)}


@torch.no_grad()
def parity(joint: Joint, queries: int) -> float:
    """Largest difference between an untrained student and C with S0 on 32 fit rows in full precision."""
    lab, m = joint.lab, joint.start(queries, 33)["student"].eval()
    t = lab.fit_tokens[:32, joint.aligned].float()
    out = m(t)
    for name, got, want in (("global", out["global"], lab.c(t).float()), ("spatial", expanded(out["grid"]), lab.s0(t))):
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5, msg=lambda text: f"{queries} queries, {name}: {text}")  # noqa: B023
    return float((out["global"] - lab.c(t).float()).abs().max())


@torch.no_grad()
def _queries(joint: Joint, state: Mapping[str, Any]) -> dict[str, Any]:
    """How different the queries are, what each one adds, and the time for one window."""
    lab, m = joint.lab, state["student"].eval()
    t = (joint.validation_tokens[1] if state["ubm"] is None else joint._validation(state, 1)).float()
    h = torch.cat([m.pooled(t[s]) for s in s85._slices(len(t))])
    u = torch.nn.functional.normalize(h - h.mean(0), dim=2)
    e = torch.linalg.eigvalsh(torch.einsum("nqd,npd->qp", u, u).double()).clamp(min=0)
    want = lab.selection_bank.glob[joint.val_at] - lab.global_mean
    space = lab.run.model
    score = lambda **o: float(torch.nn.functional.cosine_similarity(torch.cat([m(t[s], **o)["global"] for s in s85._slices(len(t))]) * space.dino_scale[0] + space.dino_mean[0] - lab.global_mean, want).mean())  # noqa: E731
    times = []
    for k in range(60):
        torch.cuda.synchronize() if lab.run.dev.type == "cuda" else None
        t0 = time.perf_counter()
        m(t[k % len(t)][None])["grid"].cpu()
        times.append(1000 * (time.perf_counter() - t0))
    return {"similarity of the pooled vectors": torch.einsum("nqd,npd->qp", u, u).div(len(u)).tolist(), "effective number of queries": float(e.sum() ** 2 / e.square().sum()), "cosine": score(),
            "cosine without query": [score(without=k) for k in range(m.queries)],
            "cosine with a constant query": [score(constant=(k, h[:, k].mean(0))) for k in range(m.queries)], "latency p50 ms": float(np.median(times[10:])), "latency p95 ms": float(np.quantile(times[10:], 0.95))}


def capacity(joint: Joint, out: Path) -> None:
    results = {}
    for q in (1, 4, 8):
        gap, name = parity(joint, q), f"Q{q}_s33"
        results[f"Q{q}"] = _readout(joint, name, q, (), 33) | {"parity": gap, "queries": _queries(joint, joint.load(q, 33, f"{name}_b2"))}
    _report(joint, out, "capacity", results, {"queries": int(_chosen(results, ("Q1", "Q4", "Q8"))[1:])})


def auxiliary(joint: Joint, out: Path) -> None:
    q = _read(out / "capacity.json")["choice"]["queries"]
    arms = {"none": ()} | {k: (k,) for k in AUXILIARY} | {"all": AUXILIARY}
    results = {k: _readout(joint, f"Q{q}_s33" if not v else f"Q{q}_{k}_s33", q, v, 33) for k, v in arms.items()}
    best = _chosen(results, tuple(arms))
    _report(joint, out, "auxiliary", results, {"queries": q, "auxiliary": list(arms[best]), "checkpoint": f"Q{q}_s33_b2" if best == "none" else f"Q{q}_{best}_s33_b2"})


def adapt(joint: Joint, out: Path) -> None:
    """The same start and schedule for a frozen encoder, LoRA, and LoRA with the subject affines."""
    c, results = _read(out / "auxiliary.json")["choice"], {}
    for name in ("frozen", "LoRA", "LoRA and affine"):
        state = joint.load(c["queries"], 33, c["checkpoint"])
        state = state if name == "frozen" else joint.adapted(state, name != "LoRA")
        results[name] = joint.block(f"{c['checkpoint']}_{name.replace(' ', '_')}_b3", state, 3, 33, _loss_weights(c["auxiliary"]))
        del state
        torch.cuda.empty_cache()
    best = _chosen(results, tuple(results))
    _report(joint, out, "adapt", results, c | {"encoder": best, "checkpoint": f"{c['checkpoint']}_{best.replace(' ', '_')}_b3"})


BLOCK_4: dict[str, dict[str, bool]] = {"continued": {}, "consolidated": {"halved": True, "taper": True}}


def consolidate(joint: Joint, out: Path) -> None:
    c, results = _read(out / "adapt.json")["choice"], {}
    for name, how in BLOCK_4.items():
        results[name] = joint.block(f"{c['checkpoint']}_{name}_b4", joint.load(c["queries"], 33, c["checkpoint"]), 4, 33, _loss_weights(c["auxiliary"]), **how)
        torch.cuda.empty_cache()
    best = _chosen(results, tuple(results))
    _report(joint, out, "consolidate", results, c | {"block 4": best, "checkpoint": f"{c['checkpoint']}_{best}_b4"})


# ---------------------------------------------------------------------------
# G6. More participants
# ---------------------------------------------------------------------------

FURTHER = ("sub-04", "sub-05", "sub-06", "sub-07", "sub-08", "sub-09")  # trained in Stage 7; sub-03 is reserved and sub-10 is the transfer subject


def join(lab: s85.Lab, names: Sequence[str]) -> dict[str, dict[str, np.ndarray]]:
    """Add participants to the runtime. Returns their rows of fit images, and those of validation images for scoring."""
    if set(names) - set(FURTHER):
        raise PermissionError(f"participants that may not be opened: {set(names) - set(FURTHER)}")
    run, args, ages = lab.run, lab.args, sorted({*VARIED, *UNSEEN})
    if again := set(names) & set(run.names):
        raise ValueError(f"participants that are already in the runtime: {sorted(again)}")
    roles, own = s712.image_roles(args), {}
    for name in names:
        i, at = len(run.names), run.stack.affine.index_for_subject(name)
        if at is None:
            raise ValueError(f"{name} has no affine in the checkpoint")
        ev, _ = s712.load_events(args, name, roles)
        recs, held = np.unique(ev.rec).tolist(), eval_recordings(ev)
        run.names.append(name)
        run.data[i] = own[i] = Recordings(i, ev, {k: load_file(str(args.scratch / "causal" / f"{name}_{k:02d}.safetensors"))["x"].numpy() for k in recs})
        run.spans["train"][i] = clean_spans(ev, EVAL_ROLES, [k for k in recs if k not in held], s80.HISTORY_MS)
        run.position, run.affine = torch.cat([run.position, run.position[:1]]), torch.cat([run.affine, run.affine.new_tensor([at])])
    rows = s83.training_presentations(argparse.Namespace(data=own, spans=run.spans), ages, 0)
    image = {k: np.unique(lab.splits[k]["image"]) for k in ("fit", "validation")}
    return {k: s85._take(rows, np.flatnonzero(np.isin(rows["image"], v))) for k, v in image.items()}


def multisubject(joint: Joint, out: Path) -> None:
    """The chosen model with eight instead of two participants. The images are the same, and with them the number of updates."""
    lab, c = joint.lab, _read(out / "adapt.json")["choice"]
    more = join(lab, FURTHER[: 1 if TINY else None])
    count = {lab.run.names[i]: {k: int((v["subject"] == i).sum()) for k, v in more.items()} for i in np.unique(more["fit"]["subject"])}
    _log(f"further rows: {count}")

    two = joint.load(c["queries"], 33, c["checkpoint"])
    s, values = joint.scores(two)
    results = {"two participants": {"used": s | {"J": improvement(s, joint.reference)}, "values": values}}
    people = {"R0": joint.by_person(joint.start(1, 33), more["validation"]), "two participants": joint.by_person(two, more["validation"])}
    del two
    joint.widen(more["fit"])
    state, w = joint.start(c["queries"], 33), _loss_weights(c["auxiliary"])
    for number in (1, 2):
        last = joint.block(f"eight_s33_b{number}", state, number, 33, w)
    if c["encoder"] != "frozen":
        state = joint.adapted(state, c["encoder"] != "LoRA")
        last = joint.block("eight_s33_b3", state, 3, 33, w)
    results["eight participants"], people["eight participants"] = last, joint.by_person(state, more["validation"])
    names = list(people["R0"])
    each = {n: s85.compare({k: v[n] for k, v in people.items()}, [("eight participants", "two participants"), ("eight participants", "R0"), ("two participants", "R0")]) for n in names}
    gain = [each[n]["differences"]["eight participants - two participants"]["pairwise"]["mean"] for n in names]
    _report(joint, out, "multisubject", results, {"participants": _chosen(results, ("two participants", "eight participants")), "rows": count, "further participants": each,
                                                  "their mean gain": float(np.mean(gain)), "share that improves": float(np.mean(np.array(gain) > 0))})


PHASES: dict[str, Callable[[s85.Lab, Path], None]] = {"preflight": preflight, "renderer": renderer, "noise": noise, "scaling": scaling, "probes": probes, "timing": timing, "labels": labels}
JOINT: dict[str, Callable[[Joint, Path], None]] = {"capacity": capacity, "auxiliary": auxiliary, "adapt": adapt, "consolidate": consolidate, "multisubject": multisubject} | held.PHASES


def main() -> None:
    args = s710.parse_args([*PHASES, *JOINT, "report"], s80.W / "stage8_6", s80.W / "stage8_0", __doc__)
    args.subjects, args.smoke = list(s710.STAGE7_1_TRAIN_SUBJECTS)[:2], True  # the shared loader reads `smoke` as "two subjects"
    out = args.out_dir if not TINY or "smoke" in args.out_dir.name else args.out_dir.with_name(args.out_dir.name + "_smoke")
    out.mkdir(parents=True, exist_ok=True)
    lab = s85.Lab(argparse.Namespace(**vars(args) | {"out_dir": PARENT_DIR}))  # native targets and statistics of Stage 8.5 are reused
    joint = None
    for name in args.phases:
        t0 = time.time()
        if name == "report":
            held.report(None, out)
        elif name in JOINT:
            joint = joint or Joint(lab, out)
            JOINT[name](joint, out)
        else:
            PHASES[name](lab, out)
        torch.cuda.empty_cache()
        _log(f"{name} finished in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
