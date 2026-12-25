#!/usr/bin/env python3
"""Stage 8.1 — corrected target timing and optimization of the unchanged INMORTAL architecture.

    python scripts/run_stage8_1.py --phases rules train --smoke --scratch /workspace/things-eeg2/stage8_0 --out-dir /workspace/things-eeg2/stage8_1

`rules` compares target rules on identical windows with frozen predictions. `train` runs the warmup and online epochs of
`InmortalConfig`, resumes from the last finished epoch and evaluates the same validation observations after each phase.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import asdict, replace
from typing import Any, Iterator, Mapping, Sequence

import run_stage7_10 as s710  # sets thread limits and sys.path before torch is used
import run_stage7_11 as s711
import run_stage8_0 as s80
import numpy as np
import torch
import torch.nn.functional as F

from mindseye.cache import digest, sha256_file, write_json
from mindseye.stage6_2_rae import set_ubm_lora_trainable
from mindseye.stage7_05_dit import compute_effective_rank
from mindseye.stage7_9_geometry import clean_things_concept_name
from mindseye.stage7_targets import decompose_dino_patches
from mindseye.stage8_inmortal import MODES, InmortalConfig, Mode, RepeatMemory, State, velocity_loss
from mindseye.stage8_stream import MIN_AGE_500, NEAREST_500, Sequence8, batches, targets
from mindseye.stage8_training import (
    PhasedOptimizer, load_checkpoint, paired, pairwise_identification, per_image, position_groups, save_checkpoint, score_dino, summarize,
)

SEED = s80.SEED
OFFSETS = (0, 50, 100, 150, 200)  # validation streams start at each of these grid offsets
CALIBRATION_SEQUENCES = 600
MEASURE_EVERY = 25  # optimizer steps between measured parameter updates
FLOW_LEVELS = (0.25, 0.5, 0.75, 1.0)
FOLLOW = 6  # updates observed after a feedback intervention


def _log(msg: str) -> None:
    print(f"[Stage8.1 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------


@torch.no_grad()
def collect_pretrained(run: s80.Runtime, seqs: Sequence[Sequence8], *, every_window: bool = False,
                       global_only: bool = False) -> dict[str, torch.Tensor]:
    """The readout as it was before Stage 8, applied to the same causal windows: no diffusion, no history."""
    acc: dict[str, list[torch.Tensor]] = {k: [] for k in ("dino", "image", "subject", "position", "rec", "end", "age", "presentation")}
    head, spatial = run.pretrained
    for ids in batches(seqs, 512):
        b = run.batch([seqs[i] for i in ids])
        on = b["alive"] if every_window else b["supervised"]
        with torch.autocast(run.dev.type, dtype=torch.bfloat16):
            tokens = run.tokens(run.frozen, b)[on]
            pooled = head.pool(tokens).float()
            z = run.model.readout(pooled, head, spatial)
            acc["dino"].append(z[:, :1].clone() if global_only else z)
            if not global_only:
                acc.setdefault("l06", []).append(run.model.layer6(pooled, tokens, head))
        acc["position"].append(torch.arange(on.shape[1], device=run.dev).expand_as(on)[on])
        for k in ("image", "end", "age", "presentation"):
            acc[k].append(b[k][on])
        for k in ("subject", "rec"):
            acc[k].append(b[k][:, None].expand_as(on)[on])
    return {k: torch.cat(v) for k, v in acc.items()}


@torch.no_grad()
def collect(run: s80.Runtime, seqs: Sequence[Sequence8], mode: Mode, *, image: bool, decode: bool = False, removed: bool = False,
            flow: bool = False) -> dict[str, torch.Tensor]:
    """Every supervised update: readout after UBM diffusion, gated input of the DINO denoiser, its output, decoded image."""
    acc: dict[str, list[torch.Tensor]] = {k: [] for k in ("evidence", "start", "dino", "l06", "image", "subject", "position", "age", "presentation")}
    generator = torch.Generator(run.dev).manual_seed(SEED)
    for ids in batches(seqs, 256):
        b = run.batch([seqs[i] for i in ids])
        if removed:
            b["eeg"] = torch.zeros_like(b["eeg"])
        for t, (idx, up) in enumerate(run.roll(b, mode=mode, image=run.image if image else None)):
            on = b["supervised"][idx, t]
            if not on.any():
                continue
            for k, v in {"evidence": up.state.dino_evidence, "start": up.dino_flow[1], "dino": up.state.dino, "l06": up.l06, "image": b["image"][idx, t],
                         "subject": b["subject"][idx], "position": torch.full_like(idx, t), "age": b["age"][idx, t],
                         "presentation": b["presentation"][idx, t]}.items():
                acc[k].append(v[on])
            if flow:
                y = torch.where(on[:, None, None], run.targets["dino"][b["image"][idx, t].clamp(min=0)], 0.0)
                noise = run.cfg.source_noise[1] * torch.randn(y.shape, device=run.dev, generator=generator)
                denoise, start = up.dino_flow
                for s in FLOW_LEVELS:
                    level = torch.full((len(y),), s, device=run.dev)
                    with torch.autocast(run.dev.type, dtype=torch.bfloat16):
                        v = velocity_loss(denoise, start, y, noise, level)
                    acc.setdefault(f"flow_{s}", []).append(v[on])
                    acc.setdefault(f"input_{s}", []).append((s * (start + noise - y)).pow(2).mean(2)[on])
            if decode:
                rgb = run.image.decode(up.state.image[on])
                z = run.image.rae._encode_rgb(rgb).float().flatten(2).transpose(1, 2)
                acc.setdefault("generated", []).append(decompose_dino_patches(z, run.image.position_mean)[0])
                acc.setdefault("rgb", []).append((rgb * 255).round().to(torch.uint8).cpu())
    return {k: torch.cat(v) for k, v in acc.items()}


@torch.no_grad()
def render(run: s80.Runtime, dino: torch.Tensor, batch: int = 32, *, refine: bool = True) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """RGB images of DINO states in native units, each on its own, with their global and spatial features. Equal noise for equal rows.

    Without `refine` the composed latent is decoded directly, without the DiT."""
    m, generator = run.model, torch.Generator(run.dev).manual_seed(SEED)
    for v in dino.split(batch):
        z = run.image.compose(m.amplitude[0] * v[:, 0], m.amplitude[1] * v[:, 1:])
        rgb = run.image.decode(run.image.refine(z, torch.randn(z.shape, device=run.dev, generator=generator)) if refine else z)
        yield rgb, *decompose_dino_patches(run.image.rae._encode_rgb(rgb).float().flatten(2).transpose(1, 2), run.image.position_mean)


def flow_table(run: s80.Runtime, r: Mapping[str, torch.Tensor], average: torch.Tensor) -> dict[str, Any]:
    """Standardized squared errors of global and spatial tokens. `mean_image` is the error of `average`, the mean training target.

    Below level 1 the input contains the target itself, so only level 1 and the integrated output describe decoding.
    """
    y, out = run.targets["dino"][r["image"]], {}
    for name, sl in (("global", slice(0, 1)), ("spatial", slice(1, None))):
        mse = lambda v: float((v - y)[:, sl].pow(2).mean())  # noqa: B023, E731
        rms = lambda v: float((v - average)[:, sl].pow(2).mean().sqrt())  # noqa: B023, E731
        out[name] = {
            "mean_image": mse(average), "evidence": mse(r["evidence"]), "start": mse(r["start"]), "output": mse(r["dino"]),
            "rms_around_mean": {"target": rms(y), "evidence": rms(r["evidence"]), "start": rms(r["start"]), "output": rms(r["dino"])},
            "levels": {str(s): {"velocity_loss": float(r[f"flow_{s}"][:, sl].mean()), "clean_error": float(r[f"flow_{s}"][:, sl].mean() * s * s),
                                "error_of_the_noisy_input": float(r[f"input_{s}"][:, sl].mean())} for s in FLOW_LEVELS}}
    return out


def subject_means(r: Mapping[str, torch.Tensor], n: int) -> dict[str, torch.Tensor]:
    return {k: torch.stack([r[k][r["subject"] == s].mean(0) for s in range(n)]) for k in ("evidence", "start", "dino", "l06") if k in r}


def shuffled(seqs: Sequence[Sequence8], rng: np.random.Generator) -> list[Sequence8]:
    """Labels of one sequence with the EEG of another one of the same subject, at least as long and without shared images."""
    out, shown = [], [set(q.image[q.image >= 0].tolist()) for q in seqs]
    for q, own in zip(seqs, shown):
        pool = [o for o, other in zip(seqs, shown) if o.subject == q.subject and len(o) >= len(q) and not own & other]
        if pool:
            o = pool[int(rng.integers(len(pool)))]
            out.append(replace(q, rec=o.rec, start=o.start))
    return out


# ---------------------------------------------------------------------------
# Target rules on frozen predictions
# ---------------------------------------------------------------------------


def rules(args: Any, run: s80.Runtime) -> None:
    """Nearest onset to 500 ms against the newest onset at least 500 ms old: same predictions, same windows, same gallery."""
    scale, mean = run.model.dino_scale, subject_means(collect_pretrained(run, run.calibration), len(args.subjects))["dino"]
    out: dict[str, Any] = {"schema": "stage8_1_rules_v1", "zero_sealed_access": True, "subjects": args.subjects, "offsets_ms": OFFSETS,
                           "definition": "pretrained readout on causal windows; differences are nearest minus minimum age"}
    rule_set = {"nearest_500": NEAREST_500, "min_age_500": MIN_AGE_500}
    for cohort, split in (("dev_select", "development"), ("unused", "train")):  # neither was seen by the readout
        parts = [collect_pretrained(run, run.sequences(split, None, None, o), every_window=True, global_only=True) for o in OFFSETS]
        r = {k: torch.cat([p.pop(k) for p in parts]) for k in list(parts[0])}
        subject, rec, end = (r[k].cpu().numpy() for k in ("subject", "rec", "end"))
        image, ok, age = ({k: np.zeros(len(end), t) for k in rule_set} for t in (np.int64, bool, np.int64))
        for s, q in {(int(a), int(b)) for a, b in zip(subject, rec)}:
            at, ev = np.flatnonzero((subject == s) & (rec == q)), run.data[s].events
            for k, rule in rule_set.items():
                row, good = targets(ev, run.data[s].rows[q], end[at], (cohort,), rule)
                image[k][at], ok[k][at], age[k][at] = ev.image[row], good, end[at] - ev.onset[row]
        keep = np.flatnonzero(ok["nearest_500"] & ok["min_age_500"])
        ids = np.unique(np.concatenate([image[k][keep] for k in rule_set]))
        gallery = (run.targets["dino"][torch.as_tensor(ids, device=run.dev)] - run.train_mean)[:, :1] * scale[:1]
        kept = torch.as_tensor(keep, device=run.dev)
        pred = (r["dino"][kept] - mean[r["subject"][kept], :1]) * scale[:1]
        window: dict[str, dict[str, torch.Tensor]] = {}
        stim = {k: torch.as_tensor(np.searchsorted(ids, image[k][keep]), device=run.dev) for k in rule_set}
        for k in rule_set:
            window[k] = {"global_cosine_deployable": F.cosine_similarity(pred[:, 0], gallery[stim[k], 0]),
                         "global_pairwise_deployable": pairwise_identification(pred, gallery, stim[k])}
        by = lambda k, unit: {n: per_image(v, stim[unit], len(ids)) for n, v in window[k].items()}  # noqa: B023, E731
        differs = torch.as_tensor(image["nearest_500"][keep] != image["min_age_500"][keep], device=run.dev)
        only = lambda k: {n: per_image(v[differs], stim["nearest_500"][differs], len(ids)) for n, v in window[k].items()}  # noqa: B023, E731
        out[cohort] = {
            "windows": len(keep), "images": len(ids), "windows_where_the_rules_differ": int(differs.sum()),
            "age_ms": {k: np.percentile(age[k][keep], (0, 25, 50, 75, 100)).tolist() for k in rule_set},
            "scores": {k: summarize(by(k, k)) for k in rule_set},
            "same_windows": paired(by("nearest_500", "nearest_500"), by("min_age_500", "nearest_500")),
            "windows_with_different_targets": paired(only("nearest_500"), only("min_age_500")),
            "same_images": paired(by("nearest_500", "nearest_500"), by("min_age_500", "min_age_500")),
        }
        _log(f"rules {cohort}: {json.dumps(out[cohort])}")
    write_json(args.out_dir / "rules.json", s710._json_safe(out))


# ---------------------------------------------------------------------------
# Evaluation on fixed observations
# ---------------------------------------------------------------------------


def evaluate(args: Any, run: s80.Runtime, stage: str, final: bool) -> dict[str, dict[str, torch.Tensor]]:
    """Per-image details of every condition; the report compares them image by image."""
    m, n, cohort = run.model, len(args.subjects), [q for o in OFFSETS for q in run.sequences("development", None, None, o)]
    ids = torch.as_tensor(np.unique(np.concatenate([q.image[q.supervised] for q in cohort])), device=run.dev)
    gallery, target_mean = run.targets["dino"][ids] * m.dino_scale, run.train_mean * m.dino_scale
    details: dict[str, dict[str, torch.Tensor]] = {}
    extra: dict[str, Any] = {}
    concept = ConceptIdentification(run, [f"stim-train{i + 1:05d}" for i in ids.tolist()]) if final else None
    shown: dict[str, torch.Tensor] = {}

    def add(name: str, r: Mapping[str, torch.Tensor], means: Mapping[str, torch.Tensor], key: str = "dino") -> None:
        stim = torch.searchsorted(ids, r["image"])
        details[name] = score_dino(r[key] * m.dino_scale, gallery, stim, r["subject"], position_groups(r["position"]),
                                   target_mean=target_mean, prediction_mean=means[key] * m.dino_scale)
        extra[name] = {"updates": len(stim), "effective_rank_global": compute_effective_rank(r[key][:, 0])}
        if "generated" in r and key == "dino":
            native = m.dino_mean[0] + target_mean[0]
            details[name]["reconstruction_pairwise"] = per_image(
                pairwise_identification(r["generated"] - native, gallery[:, 0] - target_mean[0], stim), stim, len(ids))
            details[name] |= {k: per_image(v, stim, len(ids)) for k, v in concept(r["rgb"], stim).items()}
            last = torch.zeros(len(ids), dtype=torch.long).index_copy_(0, stim.cpu(), torch.arange(len(stim)))
            shown[name] = r["rgb"][last]
        _log(f"{stage} {name}: " + " ".join(f"{k}={v['mean']:.4f}" for k, v in summarize(details[name]).items() if "/" not in k))

    add("pretrained_readout", collect_pretrained(run, cohort), subject_means(collect_pretrained(run, run.calibration), n))
    for name in ("stateless", "recurrent", "inmortal"):
        image = final or name == "inmortal"
        means = subject_means(collect(run, run.calibration, MODES[name], image=name == "inmortal"), n)
        r = collect(run, cohort, MODES[name], image=image, decode=final, flow=name == "inmortal")
        add(name, r, means)
        add(f"{name}:readout", r, means, "evidence")
        add(f"{name}:gate", r, means, "start")
        if name == "inmortal":
            extra["flow"] = flow_table(run, r, run.train_mean)
            add("shuffled_eeg", collect(run, shuffled(cohort, np.random.default_rng(SEED)), MODES[name], image=True, decode=final), means)
            if final:
                add("removed_eeg", collect(run, cohort, MODES[name], image=True, decode=True, removed=True), means)
                extra["feedback_intervention"] = {k: intervene(run, cohort, means["dino"], k) for k in ("image", "all")}
    if final:
        gt = torch.cat([run.image.decode(run.image.rae._encode_rgb(rgb.to(run.dev)).float()).cpu() for rgb in s710.s71.load_gt_rgb_256(run.paths, concept.ids).split(16)])
        shown["ground_truth"] = (gt * 255).round().to(torch.uint8)
        write_sheets(args, concept, shown)
        extra["stability"] = s80.stability(run, run.calibration)
        s80.live_stream(args, run)
    details = {c: {k: v.cpu() for k, v in d.items()} for c, d in details.items()}
    torch.save({"ids": ids.cpu(), "details": details}, args.out_dir / f"details_{stage}.pt")
    write_json(args.out_dir / f"eval_{stage}.json", s710._json_safe({
        "schema": "stage8_1_eval_v1", "zero_sealed_access": True, "stage": stage, "subjects": args.subjects, "images": len(ids),
        "scores": {k: summarize(v) for k, v in details.items()}, "extra": extra,
        "paired": {f"{a} - {b}": paired(details[a], details[b]) for a, b in (
            ("stateless", "pretrained_readout"), ("recurrent", "stateless"), ("inmortal", "stateless"), ("inmortal", "recurrent"),
            ("inmortal", "pretrained_readout"), ("inmortal", "shuffled_eeg"), ("inmortal", "inmortal:gate"), ("inmortal", "inmortal:readout"),
            ("stateless", "stateless:gate"))},
    }))
    return details


class ConceptIdentification:
    """Exact THINGS concept of generated images among all concept names, with frozen CLIP and fixed training centers."""

    def __init__(self, run: s80.Runtime, ids: Sequence[str]) -> None:
        self.ids, self.ctx = list(ids), run.ctx
        self.scorer = s711.ConceptScorer(run.ctx, self.ids)
        self.model, self.processor = s710.load_clip_image_encoder(run.ctx)
        self.names = [clean_things_concept_name(c) for c in self.scorer.concepts]

    def __call__(self, rgb: torch.Tensor, stim: torch.Tensor) -> dict[str, torch.Tensor]:
        embeds = s710._encode_clip_vith_images(self.model, self.processor, rgb.float() / 255, self.ctx.device)
        return {k: torch.as_tensor(v, device=stim.device) for k, v in self.scorer.from_clip(embeds[None], stim.tolist())[1].items()}


def write_sheets(args: Any, concept: ConceptIdentification, shown: Mapping[str, torch.Tensor]) -> None:
    """A blind naming sheet without condition labels, and a labelled grid."""
    out = args.out_dir / "recognition"
    out.mkdir(exist_ok=True)
    s711.write_recognition_sheet(concept.names, {k: shown[k] for k in ("stateless", "inmortal", "shuffled_eeg", "ground_truth")}, out,
                                 {"seed": SEED, "target_center_ms": NEAREST_500.center})
    cols, pick = ("ground_truth", "stateless", "recurrent", "inmortal", "shuffled_eeg"), np.linspace(0, len(concept.ids) - 1, 12).astype(int)
    s710._render_contact_grid([[shown[c][p].float() / 255 for c in cols] for p in pick], [concept.names[p][:16] for p in pick], cols,
                              args.out_dir / "grid.jpg", tile=160)


@torch.no_grad()
def intervene(run: s80.Runtime, seqs: Sequence[Sequence8], mean: torch.Tensor, what: str) -> dict[str, Any]:
    """Replace the generated image (or the whole state) after the first update by that of another stream; EEG and noise stay."""
    scale, acc = run.model.dino_scale, []
    names = ("image", "image_tokens") if what == "image" else tuple(State.__dataclass_fields__)
    seqs = [q for q in seqs if len(q) >= 3 and q.supervised[0]]
    for ids in batches(seqs, 256):
        if len(ids) < 2:
            continue
        b = run.batch([seqs[i] for i in ids])
        tokens = run.tokens(run.stack.ubm, b)
        first = run.roll({k: v[:, :1] if v.ndim > 1 else v for k, v in b.items()}, image=run.image, tokens=tokens[:, :1])[0][1].state
        lure = b["image"][:, 0].roll(1)
        wrong = replace(first, **{f: getattr(first, f).roll(1, 0) for f in names})
        tail = {k: v[:, 1:] if v.ndim > 1 else v for k, v in b.items()}
        for k, ((idx, a), (_, c)) in enumerate(zip(*(run.roll(tail, image=run.image, tokens=tokens[:, 1:], state=s) for s in (first, wrong)))):
            true, on = b["image"][idx, k + 1], b["supervised"][idx, k + 1]
            on = on & (true != lure[idx]) & (b["image"][idx, 0] != lure[idx])
            if k >= FOLLOW or not on.any():
                continue
            sub = b["subject"][idx][on]
            target = lambda i: ((run.targets["dino"][i[on]] - run.train_mean) * scale)[:, 0]  # noqa: B023, E731
            p, q = (((u.state.dino[on] - mean[sub]) * scale)[:, 0] for u in (a, c))
            rel = lambda x, y: (x[on] - y[on]).flatten(1).norm(dim=1) / x[on].flatten(1).norm(dim=1)  # noqa: B023, E731
            acc.append(torch.stack([torch.full((len(p),), k, device=run.dev), F.cosine_similarity(p, target(true)), F.cosine_similarity(q, target(true)),
                                    F.cosine_similarity(p, target(lure[idx])), F.cosine_similarity(q, target(lure[idx])),
                                    rel(a.state.dino, c.state.dino), rel(a.state.image, c.state.image)], 1))
    v = torch.cat(acc)
    keys = ("cosine_with_shown_image", "cosine_with_shown_image_after_swap", "cosine_with_foreign_image", "cosine_with_foreign_image_after_swap",
            "dino_state_difference", "image_latent_difference")
    return {f"update_{k + 1}": {"n": int((v[:, 0] == k).sum())} | dict(zip(keys, v[v[:, 0] == k][:, 1:].mean(0).tolist())) for k in range(FOLLOW) if (v[:, 0] == k).any()}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def run_epoch(run: s80.Runtime, opt: PhasedOptimizer, memory: RepeatMemory, history: list[dict[str, Any]], order: Sequence[Sequence[Sequence8]], *,
              phase: str, epoch: int) -> dict[str, float]:
    """One pass over batches of sequences. Online phases generate the image feedback, if there is any, inside the loop."""
    cfg, dev, online = run.cfg, run.dev, phase != "warmup"
    t0, seen = time.time(), 0
    s80._peak(dev)
    for k, part in enumerate(order):
        b = run.batch(part)
        x = run.corrupted(b)
        with torch.no_grad():
            clean = run.tokens(run.frozen, b)
        losses, _ = run.losses(b, run.tokens(run.stack.ubm, b, x), clean, x, memory, run.image if online and cfg.image_feedback else None)
        row: dict[str, Any] = {"phase": phase, "epoch": epoch, "batch": k} | {n: float(v) for n, v in losses.items()}
        if k == 0 or (online and k == len(order) - 1):
            row["gradients"] = run.gradient_table(losses, {n: v for n, v in opt.groups.items() if v[0].requires_grad})
        total = sum(cfg.loss_weights[n] * v for n, v in losses.items())
        if not torch.isfinite(total):
            raise FloatingPointError(f"epoch {epoch} batch {k}: {row}")
        (total / min(cfg.accumulation, len(order) - k // cfg.accumulation * cfg.accumulation)).backward()
        if (k + 1) % cfg.accumulation == 0 or k == len(order) - 1:
            row |= opt.step(measure=opt.step_in_phase % MEASURE_EVERY == 0)
        history.append(row | {"total": float(total)})
        seen += int(b["alive"].sum())
        if (k + 1) % 100 == 0:
            done = [r for r in history if "relative_update" in r][-1]
            _log(f"epoch {epoch} {phase} {k + 1}/{len(order)}: {seen / (time.time() - t0):.1f} updates/s, " + " ".join(
                f"{n}={np.mean([r[n] for r in history[-100:]]):.4f}" for n in ("total", *losses)) + f" lr={done['lr']} moved={done['relative_update']}")
    torch.cuda.synchronize(dev)
    wall = time.time() - t0
    return {"batches": len(order), "updates": seen, "wall_s": wall, "updates_per_s": seen / wall, "peak_gib": s80._peak(dev)}


def train(args: Any, run: s80.Runtime) -> None:
    m, cfg, dev = run.model, run.cfg, run.dev
    lora = {n: p for n, p in run.stack.ubm.backbone.named_parameters() if "lora_" in n}
    groups = m.parameter_groups() | {"lora": list(lora.values())}
    opt = PhasedOptimizer(groups, cfg.learning_rates, clip=cfg.clip, warmup_fraction=cfg.warmup_fraction, floor=cfg.lr_floor)
    plan = ["warmup"] * cfg.warmup_epochs + ["online"] * cfg.online_epochs
    memory, history, report = RepeatMemory(s80.N_IMAGES, dev), [], {"epochs": []}
    identity = digest({
        "config": asdict(cfg), "rule": asdict(NEAREST_500), "subjects": args.subjects, "parent": sha256_file(args.checkpoint), "seed": SEED,
        "splits": {i: digest([asdict(s) for s in v]) for i, v in run.spans["train"].items()}, "tiny": s80.TINY})
    last = args.out_dir / "last.pt"
    saved = load_checkpoint(last, identity, run.generator)
    first = 0
    if saved:
        m.load_state_dict(saved["model"])
        with torch.no_grad():
            for n, p in lora.items():
                p.copy_(saved["lora"][n])
        opt.load_state_dict(saved["optimizer"])
        memory.value, memory.source = (saved["memory"][k].to(dev) for k in ("value", "source"))
        history, report, first = saved["history"], saved["report"], saved["epoch"] + 1
        _log(f"resumed after epoch {first - 1}")
    else:
        run.calibrate(run.calibration)
        evaluate(args, run, "before", final=False)
    for epoch in range(first, len(plan)):
        phase, rng = plan[epoch], np.random.default_rng([SEED, epoch])
        online = phase == "online"
        seqs = run.sequences("train", rng, cfg.sequence_length)  # new grid offsets every epoch
        order = list(batches(seqs, cfg.batch_sequences * cfg.sequence_length, rng))
        if epoch == plan.index(phase):
            opt.start_phase(plan.count(phase) * -(-len(order) // cfg.accumulation))
        set_ubm_lora_trainable(run.stack.ubm, online)
        since = len(history)
        epoch_report = run_epoch(run, opt, memory, history, [[seqs[i] for i in ids] for ids in order], phase=phase, epoch=epoch)
        set_ubm_lora_trainable(run.stack.ubm, False)
        run.calibrate(run.calibration)
        report["epochs"].append(epoch_report | {
            "epoch": epoch, "phase": phase, "supervised": int(sum(q.supervised.sum() for q in seqs)),
            "lengths": {str(a): b for a, b in sorted(Counter(map(len, seqs)).items())}, "displacement_from_start": opt.displacement(),
            "loss": {n: float(np.mean([r[n] for r in history[since:]])) for n, w in cfg.loss_weights.items() if w}})
        if online and not report["epochs"][-1]["displacement_from_start"]["lora"] > 0:
            raise RuntimeError("LoRA did not move during an online epoch")
        weights = {"model": {n: v.cpu() for n, v in m.state_dict().items()}, "lora": {n: p.detach().cpu() for n, p in lora.items()}}
        save_checkpoint(last, identity, run.generator, weights | {
            "optimizer": opt.state_dict(), "epoch": epoch, "history": history, "report": report,
            "memory": {"value": memory.value, "source": memory.source}})
        torch.save(weights | {"config": asdict(cfg), "run_digest": identity}, args.out_dir / f"epoch_{epoch}.pt")
        write_json(args.out_dir / "train.json", s710._json_safe({
            "schema": "stage8_1_train_v1", "zero_sealed_access": True, "subjects": args.subjects, "config": asdict(cfg), "run_digest": identity,
            "gpu": torch.cuda.get_device_name(dev), "target_rule": asdict(NEAREST_500), **report, "history": history}))
        _log(f"epoch {epoch}: {report['epochs'][-1]}")
        if epoch == len(plan) - 1 or plan[epoch + 1] != phase:
            evaluate(args, run, phase, final=epoch == len(plan) - 1)
    stages = {s: torch.load(args.out_dir / f"details_{s}.pt", weights_only=True)["details"] for s in ("before", "warmup", "online")}
    write_json(args.out_dir / "stages.json", s710._json_safe({
        "schema": "stage8_1_stages_v1", "zero_sealed_access": True, "paired": {
            f"{c}: {a} - {b}": paired(stages[a][c], stages[b][c]) for c in ("stateless", "recurrent", "inmortal")
            for a, b in (("warmup", "before"), ("online", "warmup"), ("online", "before"))}}))


PHASES = {"rules": rules, "train": train}


def load_runtime(args: Any, cfg: InmortalConfig | None = None) -> s80.Runtime:
    run = s80.Runtime(args, cfg)
    seqs = run.sequences("train", np.random.default_rng(SEED), run.cfg.sequence_length)
    pick = np.random.default_rng(SEED).choice(len(seqs), min(CALIBRATION_SEQUENCES, len(seqs)), replace=False)
    run.calibration = [seqs[i] for i in pick]  # fixed training streams for amplitudes and mean predictions
    return run


def main() -> None:
    args = s710.parse_args(PHASES, s80.W / "stage8_1", s80.W / "stage8_0", __doc__)
    args.subjects = list(s710.STAGE7_1_TRAIN_SUBJECTS)[: 2 if args.smoke else None]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    run = load_runtime(args)
    for name in args.phases:
        t0 = time.time()
        PHASES[name](args, run)
        _log(f"{name} finished in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
