#!/usr/bin/env python3
"""Stage 8.4 — can the global readout learn to tolerate unknown window timing?

    python scripts/run_stage8_4.py --phases train evaluate replay render --smoke --scratch /workspace/things-eeg2/stage8_0 --out-dir /workspace/things-eeg2/stage8_4

Three conditions from the same weights: A the frozen Stage 7 readout, B trained on windows ending at 510 ms only, C on varied timing.
B and C see the same presentations in the same order. UBM, LoRA, subject affine and the spatial path stay frozen; no diffusion.
`train` selects checkpoints on training images that the parent readout never saw. `evaluate` scores presentations of `dev_select`
at trained and untrained timings, `replay` real 100 ms streams, `render` the images. Reserved and sealed images are never read.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import run_stage7_10 as s710  # sets thread limits and sys.path before torch is used
import run_stage8_0 as s80
import run_stage8_1 as s81
import run_stage8_2b as s82b
import run_stage8_3 as s83
import numpy as np
import torch

from mindseye.cache import write_json
from mindseye.stage7_10_annotations import concept_id_from_folder
from mindseye.stage7_12_retention import ROLE, TRAINABLE
from mindseye.stage7_targets import decompose_dino_patches
from mindseye.stage8_inmortal import checked_targets, finite
from mindseye.stage8_readout import CENTRE, UNSEEN, VARIED, GlobalReadout, gradient_agreement, prediction_quality, presentation_schedule, readout_losses, timing_schedule
from mindseye.stage8_stream import WINDOW, TargetRule, batches, make_sequences
from mindseye.stage8_training import PhasedOptimizer, per_image
from mindseye.stage8_validity import against, interval, nearest, retrieval_scores, similarity

ARMS: dict[str, Mapping[int, float]] = {"B": {CENTRE: 1.0}, "C": VARIED}
RATES = {"pool": 1e-5, "projection": 3e-5}
FACTORS = (1, 3, 10)  # of the planned rates; chosen on training images only
SEEDS = (33, 34, 35)
EPOCHS, BATCH = (1, 32) if s80.TINY else (12, 128)
SELECTION_SHARE = 0.10
ALLOWED_LOSS = 0.01  # of aligned identification, against A
TESTED = (435, *UNSEEN[:2], 500, CENTRE, *UNSEEN[2:], 585)
DRAWS = 5000
STRIDE, PHASES_MS = 100, (0, 20, 40, 60, 80)
NEAR, ANY = 50, TargetRule(CENTRE - 100, CENTRE + 100, center=CENTRE)
RIVALS = 20


def _slices(n: int, size: int = 512) -> list[slice]:
    return [slice(i, i + size) for i in range(0, n, size)]


def _key(arm: str, factor: int, seed: int) -> str:
    return f"{arm} x{factor} seed {seed}"


@torch.no_grad()
def encode(run: s80.Runtime, x: torch.Tensor, subject: np.ndarray | torch.Tensor) -> torch.Tensor:
    """Frozen UBM tokens after the subject affine, `[N, 63, 768]` in half precision."""
    who = torch.as_tensor(subject, device=run.dev)
    return finite("UBM tokens", torch.cat([run.encode(run.frozen, x[s].to(run.dev), who[s]).half() for s in _slices(len(x))]))


@torch.no_grad()
def apply(readout: Callable[[torch.Tensor], torch.Tensor], tokens: torch.Tensor) -> torch.Tensor:
    with torch.autocast(tokens.device.type, dtype=torch.bfloat16):
        return torch.cat([readout(tokens[s].float()) for s in _slices(len(tokens))])


class Space:
    """The centered native space of the layer 12 global feature."""

    def __init__(self, run: s80.Runtime) -> None:
        self.mean, self.scale = run.train_mean[0], run.model.dino_scale[0]

    def __call__(self, z: torch.Tensor) -> torch.Tensor:
        return (z - self.mean) * self.scale


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def split(run: s80.Runtime) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Training presentations valid at every trained and tested age, and the mask of those kept for selection."""
    ages = sorted({*VARIED, *UNSEEN})
    p = s83.training_presentations(run, ages, 0)
    clear = np.ones(len(p["image"]), bool)
    for i, data in run.data.items():  # no sample of any window that is ever tested
        ev = data.events
        for r in np.unique(p["rec"][p["subject"] == i]):
            test = ev.onset[(ev.rec == r) & (ev.role == ROLE["dev_select"])][:, None]
            at = np.flatnonzero((p["subject"] == i) & (p["rec"] == r))
            clear[at] = ~((test + min(TESTED) - WINDOW - 5 < p["onset"][at] + max(ages) + 5) & (p["onset"][at] + min(ages) - WINDOW - 5 < test + max(TESTED) + 5)).any(0)
    s81._log(f"training presentations: {len(clear)} valid at all timings, {int(clear.sum())} without samples of tested windows")
    p = {k: v[clear] for k, v in p.items()}
    unseen = np.unique(p["image"][p["role"] == ROLE["unused"]])  # the parent readout was not fitted on them
    n = min(round(SELECTION_SHARE * len(np.unique(p["image"]))), len(unseen))
    return p, np.isin(p["image"], np.random.default_rng(s80.SEED).choice(unseen, n, replace=False))


def cut(run: s80.Runtime, p: Mapping[str, np.ndarray], age: int) -> torch.Tensor:
    start = np.round((p["onset"] + age - WINDOW) / 5).astype(int)
    return torch.from_numpy(np.stack([run.data[int(i)].signals[int(r)][:, a : a + WINDOW // 5] for i, r, a in zip(p["subject"], p["rec"], start)])).float()


def train(args: Any, p: s82b.Predictor) -> None:
    run, space, dev = p.run, Space(p.run), p.run.dev
    pool, kept = split(run)
    parts = {"fit": {k: v[~kept] for k, v in pool.items()}, "selection": {k: v[kept] for k, v in pool.items()}}
    allowed, bank = run.allowed(*TRAINABLE), run.targets["dino"][:, 0]
    fit, sel = parts["fit"], parts["selection"]
    s81._log(f"fit: {len(fit['image'])} presentations of {len(np.unique(fit['image']))} images; selection: {len(sel['image'])} of {len(np.unique(sel['image']))}")
    tokens = torch.stack([encode(run, cut(run, fit, a), fit["subject"]) for a in VARIED], 1)
    held = {a: encode(run, cut(run, sel, a), sel["subject"]) for a in (CENTRE, *UNSEEN)}
    image = torch.as_tensor(fit["image"], device=dev)
    y = checked_targets(bank, image, allowed)
    ids, stim = torch.as_tensor(sel["image"], device=dev).unique(return_inverse=True)
    gallery = space(checked_targets(bank, ids, allowed))
    position = {a: k for k, a in enumerate(VARIED)}
    s81._log(f"tokens on the GPU: {torch.cuda.memory_allocated() / 2**30 if dev.type == 'cuda' else 0:.1f} GiB")

    def check(readout: GlobalReadout) -> dict[str, float]:
        s = {a: retrieval_scores(space(apply(readout, t)), gallery, stim) for a, t in held.items()}
        mean = lambda ages, k="pairwise": float(np.mean([per_image(s[a][k], stim, len(ids)).mean().item() for a in ages]))  # noqa: E731
        return {"aligned": mean((CENTRE,)), "unseen": mean(UNSEEN), "aligned_top10": mean((CENTRE,), "top10"), "unseen_top10": mean(UNSEEN, "top10")}

    parent = GlobalReadout(run.pretrained[0]).to(dev).requires_grad_(True)
    start = check(parent)
    few = torch.arange(0, len(image), max(1, len(image) // 1024), device=dev)
    own, own_stim = image[few].unique(return_inverse=True)
    seen = retrieval_scores(space(apply(parent, tokens[few, position[CENTRE]])), space(checked_targets(bank, own, allowed)), own_stim)["pairwise"].mean()
    s81._log(f"A on the selection images {start}; on fitted images, own gallery, aligned: {float(seen):.3f}")
    report: dict[str, Any] = {
        "schema": "stage8_4_train_v1", "zero_sealed_access": True, "subjects": args.subjects, "rates": RATES, "epochs": EPOCHS, "batch": BATCH,
        "fit": {"presentations": len(fit["image"]), "images": len(np.unique(fit["image"])), "by_subject": np.bincount(fit["subject"]).tolist()},
        "selection": {"presentations": len(sel["image"]), "images": len(ids)}, "A": start, "A_on_fitted_images": float(seen), "runs": {}}
    weights = {}
    for seed in SEEDS:
        rows = torch.as_tensor(presentation_schedule(fit["image"], fit["subject"], EPOCHS, BATCH, seed), device=dev)
        each = len(rows) // EPOCHS
        for arm, ages in ARMS.items():
            when = torch.as_tensor(np.array([position[a] for a in ages])[timing_schedule(rows.shape, ages, seed)], device=dev)
            for factor in FACTORS:
                name, readout, t0 = _key(arm, factor, seed), GlobalReadout(run.pretrained[0]).to(dev).requires_grad_(True), time.time()
                groups = {"pool": list(readout.pool.parameters()), "projection": list(readout.projection.parameters())}
                opt = PhasedOptimizer(groups, {k: factor * v for k, v in RATES.items()}, clip=1.0, warmup_fraction=0.05, floor=0.1)
                opt.start_phase(len(rows))
                checks, history, best = [{"epoch": 0, **start}], [], {k: v.detach().cpu().clone() for k, v in readout.state_dict().items()}
                for k, at in enumerate(rows):
                    with torch.autocast(dev.type, dtype=torch.bfloat16):
                        z = readout(tokens[at, when[k]].float())
                    terms = readout_losses(z, y[at], space.mean, space.scale)
                    measured = k % 100 == 0
                    row = {"step": k, "gradients": gradient_agreement(terms, groups)} if measured else {}
                    sum(terms.values()).backward()
                    step = opt.step(measure=measured)
                    if measured:
                        history.append(row | {n: float(v.detach()) for n, v in terms.items()} | {n: step[n] for n in ("gradient_norm", "relative_update")})
                    if (k + 1) % each == 0:
                        now = {"epoch": (k + 1) // each, **check(readout)}
                        if now["aligned"] >= start["aligned"] - ALLOWED_LOSS and now["unseen"] > max(c["unseen"] for c in checks if c.get("usable", True)):
                            best, now["usable"] = {n: v.detach().cpu().clone() for n, v in readout.state_dict().items()}, True
                        else:
                            now["usable"] = False
                        checks.append(now)
                used = max((c for c in checks if c.get("usable", True)), key=lambda c: c["unseen"])
                report["runs"][name] = {"arm": arm, "factor": factor, "seed": seed, "steps": len(rows), "seconds": time.time() - t0, "used": used, "checks": checks,
                                        "displacement": opt.displacement(), "history": history}
                weights[name] = best
                s81._log(f"{name}: used epoch {used['epoch']} aligned {used['aligned']:.4f} unseen {used['unseen']:.4f}; last {checks[-1]}")
    report["chosen_factor"] = {arm: max(FACTORS, key=lambda f: np.mean([report["runs"][_key(arm, f, s)]["used"]["unseen"] for s in SEEDS])) for arm in ARMS}
    s81._log(f"chosen factors: {report['chosen_factor']}")
    for v in weights.values():
        for n, w in v.items():
            finite(n, w)
    torch.save({"weights": weights, "selection": {k: torch.as_tensor(v) for k, v in sel.items()}}, args.out_dir / "readouts.pt")
    write_json(args.out_dir / "train.json", s710._json_safe(report))


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def load(args: Any, run: s80.Runtime) -> tuple[dict[str, GlobalReadout], dict[str, np.ndarray], dict[str, int]]:
    """A and all trained readouts, the presentations kept for selection, and the chosen rate factors."""
    saved = torch.load(args.out_dir / "readouts.pt", weights_only=True)
    out = {"A": GlobalReadout(run.pretrained[0])}
    for name, w in saved["weights"].items():
        out[name] = GlobalReadout(run.pretrained[0])
        out[name].load_state_dict(w)
    chosen = json.loads((args.out_dir / "train.json").read_text())["chosen_factor"]
    return {k: v.to(run.dev).eval() for k, v in out.items()}, {k: v.numpy() for k, v in saved["selection"].items()}, chosen


def conditions(chosen: Mapping[str, int]) -> dict[str, list[str]]:
    """Every reported condition with its runs; scores of the seeds are averaged per image, seeds are never counted as images."""
    out = {"A": ["A"]}
    for arm in ARMS:
        out |= {f"{arm} planned": [_key(arm, 1, s) for s in SEEDS], f"{arm} chosen": [_key(arm, chosen[arm], s) for s in SEEDS], f"{arm} planned, seed 33": [_key(arm, 1, 33)]}
    return out


def compare(scores: Mapping[str, Mapping[str, torch.Tensor]]) -> dict[str, Any]:
    """Intervals of every condition, and of the paired differences between the conditions, over images."""
    every = {n: {k: interval(v, draws=DRAWS) for k, v in s.items()} for n, s in scores.items()}
    pairs = [(f"{a} {v}", b) for v in ("planned", "chosen") for a, b in (("B", "A"), ("C", "A"), ("C", f"B {v}"))]
    return {"scores": every, "differences": {f"{a} - {b}": {k: interval(scores[a][k] - scores[b][k], draws=DRAWS) for k in scores[a]} for a, b in pairs}}


def averaged(per_run: Mapping[str, Mapping[str, torch.Tensor]], which: Mapping[str, Sequence[str]]) -> dict[str, dict[str, torch.Tensor]]:
    return {n: {k: torch.stack([per_run[r][k] for r in runs]).mean(0) for k in per_run[runs[0]]} for n, runs in which.items()}


def evaluate(args: Any, p: s82b.Predictor) -> None:
    run, c, dev, space = p.run, p.cohort, p.run.dev, Space(p.run)
    readouts, _, chosen = load(args, run)
    at = np.flatnonzero(np.logical_and.reduce([c.inside(a) for a in TESTED]))  # the same presentations at every timing
    ids, k = c.ids, len(c.ids)
    stim, held = torch.searchsorted(ids, torch.as_tensor(c.image[at], device=dev)), torch.as_tensor(c.held[at], device=dev)
    subject, place = (torch.as_tensor(v[at], device=dev) for v in (c.subject, c.subject * 1000 + c.rec))
    gallery = space(checked_targets(run.targets["dino"][:, 0], ids, run.allowed("dev_select")))
    concept = [concept_id_from_folder(Path(run.paths[f"stim-train{i + 1:05d}"]).parent.name) for i in ids.tolist()]
    code = torch.tensor([sorted(set(concept)).index(v) for v in concept], device=dev)
    rivals = {"same_concept": (code[:, None] == code) & ~torch.eye(k, dtype=torch.bool, device=dev), "nearest_dino": nearest(torch.nn.functional.normalize(gallery, dim=1), RIVALS)}
    z: dict[str, dict[int, torch.Tensor]] = {n: {} for n in readouts}
    for a in TESTED:
        tokens = encode(run, c.windows("streaming", a, at), c.subject[at])
        for n, r in readouts.items():
            z[n][a] = space(apply(r, tokens))
    values = {n: {a: retrieval_scores(v, gallery, stim) for a, v in s.items()} for n, s in z.items()}

    def table(on: torch.Tensor) -> dict[str, dict[str, torch.Tensor]]:
        """One value per image: the mean over its presentations, for every timing and for the mean of the unseen ones."""
        out = {}
        for n, s in values.items():
            one = {f"{m}@{a}": per_image(q[m][on], stim[on], k) for a, q in s.items() for m in ("pairwise", "top1", "top10", "cosine", "rank")}
            out[n] = one | {f"{m}@unseen": torch.stack([one[f"{m}@{a}"] for a in UNSEEN]).mean(0) for m in ("pairwise", "top1", "top10", "cosine", "rank")}
        return averaged(out, which)

    which = conditions(chosen)
    recordings = {f"recording {int(q)}": held & (place == q) for q in place[held].unique()}
    cohorts = {"held-out recordings": held, "all recordings": torch.ones_like(held)} | {f"held-out, {s}": held & (subject == i) for i, s in enumerate(args.subjects)}
    out: dict[str, Any] = {
        "schema": "stage8_4_eval_v1", "zero_sealed_access": True, "subjects": args.subjects, "gallery": k, "tested_ms": TESTED, "unseen_ms": UNSEEN, "chosen_factor": chosen,
        "cohorts": {n: {"presentations": int(on.sum()), "images": len(stim[on].unique())} for n, on in cohorts.items()},
        "results": {n: compare(table(on)) for n, on in cohorts.items()}, "recordings": {}, "without_one_recording": {}, "hard_distractors": {}, "quality": {}}
    brief = lambda on: {q: v["pairwise@unseen"] | {"aligned": v[f"pairwise@{CENTRE}"]["mean"]} for q, v in compare(table(on))["differences"].items()}  # noqa: E731
    for n, on in recordings.items():
        out["recordings"][n], out["without_one_recording"][n] = brief(on), brief(held & ~on)
    for name, mask in rivals.items():
        per = {n: {f"pairwise@{a}": against(similarity(s[a][held], gallery), stim[held], mask[stim[held]]) for a in (CENTRE, *UNSEEN)} for n, s in z.items()}
        for s in per.values():
            s["pairwise@unseen"] = torch.stack([s[f"pairwise@{a}"] for a in UNSEEN]).mean(0)
        out["hard_distractors"][name] = compare(averaged(per, which))
    for n, runs in which.items():
        out["quality"][n] = {str(a): prediction_quality(z[runs[0]][a][held], gallery[stim[held]]) for a in (CENTRE, *UNSEEN)}
    write_json(args.out_dir / "evaluation.json", s710._json_safe(out))
    for n, r in out["results"].items():
        s81._log(f"{n}: " + "; ".join(f"{q}: aligned {100 * v[f'pairwise@{CENTRE}']['mean']:.1f} unseen {100 * v['pairwise@unseen']['mean']:.1f} top10 {100 * v['top10@unseen']['mean']:.1f}" for q, v in r["scores"].items()))
        s81._log(f"{n}: " + "; ".join(f"{q}: {100 * v['pairwise@unseen']['mean']:+.1f} [{100 * v['pairwise@unseen']['low']:.1f}, {100 * v['pairwise@unseen']['high']:.1f}]" for q, v in r["differences"].items()))


def replay(args: Any, p: s82b.Predictor) -> None:
    """Chronological updates every 100 ms in the held-out recordings, from five independent start phases.

    The onset only decides afterwards which update belongs to which image: the update nearest to 510 ms (`event`), or every update
    with its nearest image, at most 100 ms away (`all`). This is event decoding, not detection of an event without a trigger.
    """
    run, dev, space = p.run, p.run.dev, Space(p.run)
    readouts, _, chosen = load(args, run)
    acc: dict[str, list[torch.Tensor]] = {}
    windows = 0
    for phase in PHASES_MS:
        seqs = [q for i in run.data for q in make_sequences(run.data[i], run.spans["development"][i], ("dev_select",), length=None, rule=ANY, offset=phase, stride=STRIDE)]
        windows += sum(map(len, seqs))
        for part in batches(seqs, 512):
            b = run.batch([seqs[i] for i in part])
            on = b["supervised"]
            tokens = encode(run, b["eeg"][on], b["subject"][:, None].expand_as(on)[on])
            for n, v in {"image": b["image"][on], "age": b["age"][on], "presentation": b["presentation"][on], "subject": b["subject"][:, None].expand_as(on)[on],
                         "phase": torch.full((int(on.sum()),), phase, device=dev)}.items():
                acc.setdefault(n, []).append(v)
            for n, r in readouts.items():
                acc.setdefault(f"z/{n}", []).append(space(apply(r, tokens)))
    d = {n: torch.cat(v) for n, v in acc.items()}
    ids = p.cohort.ids
    known = torch.isin(d["image"], ids)  # the gallery is fixed: images without a usable window at 500 ms are not in it
    outside, d = int((~known).sum()), {n: v[known] for n, v in d.items()}
    stim, gallery = torch.searchsorted(ids, d["image"]), space(checked_targets(run.targets["dino"][:, 0], ids, run.allowed("dev_select")))
    near = (d["age"] - CENTRE).abs() <= NEAR
    values = {n: retrieval_scores(d[f"z/{n}"], gallery, stim) for n in readouts}
    which = conditions(chosen)
    table = lambda on: compare(averaged({n: {m: per_image(v[m][on], stim[on], len(ids)) for m in ("pairwise", "top1", "top10", "cosine")} for n, v in values.items()}, which))  # noqa: E731
    pick = {"event": near, "all": torch.ones_like(near)} | {f"event, {s}": near & (d["subject"] == i) for i, s in enumerate(args.subjects)} | {
        f"event, phase {q} ms": near & (d["phase"] == q) for q in PHASES_MS}
    events = {f: len(torch.unique(d["presentation"][near & (d["phase"] == f)])) for f in PHASES_MS}
    out = {"schema": "stage8_4_replay_v1", "zero_sealed_access": True, "stride_ms": STRIDE, "phases_ms": PHASES_MS, "windows": windows, "windows_near_a_dev_image": len(near), "updates_with_an_image_outside_the_gallery": outside,
           "events_with_an_update": events, "events": len(d["presentation"].unique()), "events_with_two_updates": int(near.sum()) - sum(events.values()),
           "results": {n: table(on) for n, on in pick.items()}}
    write_json(args.out_dir / "replay.json", s710._json_safe(out))
    s81._log(f"replay: {len(near)} updates, {outside} left out, " + "; ".join(f"{n} {q}: {100 * v['pairwise']['mean']:+.1f} [{100 * v['pairwise']['low']:.1f}, {100 * v['pairwise']['high']:.1f}]"
                                                      for n in ("event", "all") for q, v in out["results"][n]["differences"].items()))


def render(args: Any, p: s82b.Predictor) -> None:
    """Global identity along the image path: prediction, composed latent, decoded without the DiT, decoded after the DiT.

    Every stage is scored with the training target mean and, because the locked amplitudes move the center of what is generated, also
    with the mean of the same stage on the selection images, which are training images.
    """
    run, c, dev, space = p.run, p.cohort, p.run.dev, Space(p.run)
    readouts, sel, chosen = load(args, run)
    head, spatial = run.pretrained
    at = np.flatnonzero(np.logical_and.reduce([c.inside(a) for a in TESTED]) & c.held)
    stim = torch.searchsorted(c.ids, torch.as_tensor(c.image[at], device=dev))
    gallery = checked_targets(run.targets["dino"], c.ids, run.allowed("dev_select"))
    y, native = space(gallery[:, 0]), run.model.dino_mean[0] + space.mean * space.scale
    names = {"A": "A", "B": _key("B", chosen["B"], 33), "C": _key("C", chosen["C"], 33)}

    def tokens16(n: str, tokens: torch.Tensor) -> torch.Tensor:
        """Global token of the condition, spatial tokens of the untouched original path."""
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16):
            z = torch.cat([run.model.readout(head.pool(tokens[s].float()).float(), head, spatial).float() for s in _slices(len(tokens))])
        return torch.cat([apply(readouts[n], tokens)[:, None], z[:, 1:]], 1)

    def stages(z: torch.Tensor) -> dict[str, torch.Tensor]:
        v, gain = run.model.dino_native(z), run.model.amplitude
        composed = torch.cat([decompose_dino_patches(run.image.compose(gain[0] * q[:, 0], gain[1] * q[:, 1:]).flatten(2).transpose(1, 2), run.image.position_mean)[0] for q in v.split(256)])
        return {"prediction": v[:, 0], "composed latent": composed} | {
            s: torch.cat([g for _, g, _ in s81.render(run, v, refine=r)]) for s, r in (("RAE only", False), ("DiT and RAE", True))}

    pick = np.random.default_rng(s80.SEED).permutation(len(sel["image"]))[:512]
    sel = {k: v[pick] for k, v in sel.items()}
    fitted, wanted = encode(run, cut(run, sel, CENTRE), sel["subject"]), checked_targets(run.targets["dino"], torch.as_tensor(sel["image"], device=dev), run.allowed(*TRAINABLE))
    rms = lambda v: v.pow(2).mean().sqrt()  # noqa: E731
    out: dict[str, Any] = {"schema": "stage8_4_render_v1", "zero_sealed_access": True, "presentations": len(at), "conditions": names, "amplitude": {}, "results": {}}
    shown = {a: encode(run, c.windows("streaming", a, at), c.subject[at]) for a in (CENTRE, *UNSEEN)}
    scores: dict[str, dict[str, dict[str, torch.Tensor]]] = {"aligned": {}, "unseen": {}}
    for label, n in names.items():
        z, target = run.model.dino_native(tokens16(n, fitted)), run.model.dino_native(wanted)
        run.model.amplitude.copy_(torch.stack([args.g_frac * rms(target[:, 0]) / rms(z[:, 0]), args.s_frac * rms(target[:, 1:]) / rms(z[:, 1:])]))  # the locked rule
        out["amplitude"][label] = run.model.amplitude.tolist()
        centre = {s: v.mean(0) for s, v in stages(tokens16(n, fitted)).items()}
        got = {}
        for a, t in shown.items():
            for s, v in stages(tokens16(n, t)).items():
                for how, middle in (("target mean", native), ("own mean", centre[s])):
                    r = retrieval_scores(v - middle, y, stim)
                    got[a] = got.get(a, {}) | {f"{s}, {how}, {m}": per_image(r[m], stim, len(c.ids)) for m in ("pairwise", "top10")}
        scores["aligned"][label] = got[CENTRE]
        scores["unseen"][label] = {k: torch.stack([got[a][k] for a in UNSEEN]).mean(0) for k in got[CENTRE]}
    for when, s in scores.items():
        out["results"][when] = {"scores": {n: {k: interval(v, draws=DRAWS) for k, v in q.items()} for n, q in s.items()},
                                "differences": {f"{a} - {b}": {k: interval(s[a][k] - s[b][k], draws=DRAWS) for k in s[a]} for a, b in (("B", "A"), ("C", "A"), ("C", "B"))}}
        s81._log(f"render {when}: " + "; ".join(f"{n} {k}: {100 * v['mean']:.1f}" for n, q in out["results"][when]["scores"].items() for k, v in q.items() if k.endswith("pairwise")))
    write_json(args.out_dir / "render.json", s710._json_safe(out))


PHASES = {"train": train, "evaluate": evaluate, "replay": replay, "render": render}


def main() -> None:
    args = s710.parse_args(PHASES, s80.W / "stage8_4", s80.W / "stage8_0", __doc__)
    args.subjects = list(s710.STAGE7_1_TRAIN_SUBJECTS)[: 2 if args.smoke else None]
    out, args.out_dir = args.out_dir, s80.W / "stage8_audit"  # the cohort reads its signals there
    model, args.out_dir = s82b.Predictor(args), out
    out.mkdir(parents=True, exist_ok=True)
    for name in args.phases:
        t0 = time.time()
        PHASES[name](args, model)
        torch.cuda.empty_cache()
        s81._log(f"{name} finished in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
