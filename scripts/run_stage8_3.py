#!/usr/bin/env python3
"""Stage 8.3 — the UBM and DINO diffusion levels as independent denoisers. Encoder, LoRA and readouts stay frozen.

    python scripts/run_stage8_3.py --phases predict dino ubm --smoke --scratch /workspace/things-eeg2/stage8_0 --out-dir /workspace/things-eeg2/stage8_3

`predict` saves the readout's predictions for windows ending 510 ms after the onset: for training images that the readout never saw
(errors without overfitting) and for validation images. `dino` trains on image features alone, then with those real predictions.
`ubm` recovers tokens of corrupted EEG towards the clean ones and towards other presentations of the same image.
Everything is reported on images of `dev_select`, which no training step sees. Reserved and sealed images are never read.
"""

from __future__ import annotations

import copy
import json
import time
from typing import Any, Callable, Mapping, Sequence

import run_stage7_10 as s710  # sets thread limits and sys.path before torch is used
import run_stage8_0 as s80
import run_stage8_1 as s81
import run_stage8_2b as s82b
import run_stage8_audit as aud
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from mindseye.cache import write_json
from mindseye.stage7_12_retention import ROLE, TRAINABLE
from mindseye.stage8_denoise import (
    CORRUPTIONS, L06_DROPOUT, SHARES, SHIFT_SAMPLES, DinoDenoiser, UbmDenoiser, corrupt_eeg, corrupt_tokens, exposure_gap, leave_one_out_mean,
    prediction_gain, restore,
)
from mindseye.stage8_inmortal import checked_targets, denoising_loss, finite
from mindseye.stage8_stream import WINDOW, window_quality
from mindseye.stage8_training import PhasedOptimizer, per_image
from mindseye.stage8_validity import interval, retrieval_scores

PEAK = s82b.PEAK
BATCH = 512
RATE = 1e-4
STEPS = {"dino": 4_000, "dino_eeg": 1_000, "ubm": 4_000}
if s80.TINY:
    STEPS = dict.fromkeys(STEPS, 20)
RIDGE = (1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3)
UBM_BATCH = 192


def _slices(n: int, size: int = BATCH) -> list[slice]:
    return [slice(i, i + size) for i in range(0, n, size)]


def _generator(dev: torch.device, seed: int = 0) -> torch.Generator:
    return torch.Generator(dev).manual_seed(s80.SEED + seed)


# ---------------------------------------------------------------------------
# Presentations
# ---------------------------------------------------------------------------


def training_presentations(run: s80.Runtime, ages: Sequence[int] = (PEAK,), margin: int = 5 * SHIFT_SAMPLES) -> dict[str, np.ndarray]:
    """Presentations of trainable images whose windows at all `ages`, with `margin` ms on both sides, stay in one training span."""
    out = []
    for i, data in run.data.items():
        ev, allowed = data.events, np.isin(data.events.role, [ROLE[r] for r in TRAINABLE])
        start, stop = (5 * np.round((ev.onset + a) / 5).astype(int) + m for a, m in ((min(ages) - WINDOW, -margin), (max(ages), margin)))
        inside = np.zeros(len(ev), bool)
        for s in run.spans["train"][i]:
            inside |= (ev.rec == s.rec) & (start >= s.start) & (stop <= s.stop)
        for r in np.unique(ev.rec):
            at = np.flatnonzero(allowed & inside & (ev.rec == r))
            if not len(at):
                continue  # a held recording: its signal is not needed
            good = at[np.logical_and.reduce([window_quality(data.signals[int(r)], 5 * np.round((ev.onset[at] + a - WINDOW) / 5).astype(int)) for a in ages])]
            out += [(i, int(r), int(ev.onset[j]), int(ev.image[j]), int(ev.role[j])) for j in good]
    return dict(zip(("subject", "rec", "onset", "image", "role"), np.array(out).T))


def wide_windows(run: s80.Runtime, p: Mapping[str, np.ndarray]) -> torch.Tensor:
    """Windows ending 510 ms after the onset with the real samples of 10 ms before and after them."""
    cut = lambda i, r, o: run.data[i].signals[r][:, (a := round((o + PEAK - WINDOW) / 5) - SHIFT_SAMPLES) : a + WINDOW // 5 + 2 * SHIFT_SAMPLES]  # noqa: E731
    return torch.from_numpy(np.stack([cut(int(i), int(r), int(o)) for i, r, o in zip(p["subject"], p["rec"], p["onset"])])).float()


def validation_presentations(c: aud.Cohort) -> dict[str, np.ndarray]:
    at = np.flatnonzero(c.inside(PEAK - 5 * SHIFT_SAMPLES) & c.inside(PEAK + 5 * SHIFT_SAMPLES))
    return {k: getattr(c, k)[at] for k in ("subject", "rec", "onset", "image", "held")}


def predict(args: Any, p: s82b.Predictor) -> None:
    run, out = p.run, {}
    train = training_presentations(run)
    unseen = {k: v[train["role"] == ROLE["unused"]] for k, v in train.items()}
    for name, q in (("train", unseen), ("validation", validation_presentations(p.cohort))):
        z = aud.feedforward(run, wide_windows(run, q)[..., SHIFT_SAMPLES:-SHIFT_SAMPLES], q["subject"])
        out |= {f"{name}/l12": z["dino"], f"{name}/l06": z["l06"]} | {f"{name}/{k}": torch.as_tensor(v) for k, v in q.items() if k != "role"}
        s81._log(f"{name}: {len(q['image'])} presentations of {len(np.unique(q['image']))} images")
    for layer in ("l12", "l06"):  # the usual prediction of every subject comes from training images only
        mean = torch.stack([out[f"train/{layer}"][torch.as_tensor(unseen["subject"] == i, device=run.dev)].mean(0) for i in run.data])
        for name in ("train", "validation"):
            centre = run.train_mean if layer == "l12" else 0.0
            out[f"{name}/{layer}"] = finite(name, out[f"{name}/{layer}"] - mean[out[f"{name}/subject"].to(run.dev)] + centre)
    save_file({k: v.contiguous().cpu() for k, v in out.items()}, args.out_dir / "predictions.safetensors")


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------


class Scorer:
    """Per-image scores of standardized DINO tokens against all validation images."""

    def __init__(self, run: s80.Runtime, ids: torch.Tensor) -> None:
        self.ids, self.scale, self.mean = ids, run.model.dino_scale, run.train_mean
        self.y = checked_targets(run.targets["dino"], ids, run.allowed("dev_select"))
        self.gallery = (self.y - self.mean) * self.scale

    def __call__(self, z: torch.Tensor, stim: torch.Tensor) -> dict[str, torch.Tensor]:
        v = (finite("denoised tokens", z.float()) - self.mean) * self.scale
        s = retrieval_scores(v[:, 0], self.gallery[:, 0], stim)
        out = {f"global_{k}": s[k] for k in ("pairwise", "top1", "top10", "cosine")}
        out["spatial_cosine"] = F.cosine_similarity(v[:, 1:].flatten(1), self.gallery[stim, 1:].flatten(1))
        out["global_error"], out["spatial_error"] = ((z - self.y[stim])[:, sl].pow(2).mean((1, 2)) for sl in (slice(0, 1), slice(1, None)))
        return {k: per_image(x, stim, len(self.ids)) for k, x in out.items()}


def table(scores: Mapping[str, Mapping[str, torch.Tensor]], reference: str) -> dict[str, Any]:
    """Intervals of every method and of its difference from `reference`, over images."""
    return {name: {k: interval(v) for k, v in s.items()} | ({} if name == reference else {
        "change": {k: interval(v - scores[reference][k]) for k, v in s.items()}}) for name, s in scores.items()}


def _line(t: Mapping[str, Any]) -> str:
    show = lambda q: f"{100 * q['global_pairwise']['mean']:.1f}% top10 {100 * q['global_top10']['mean']:.1f}% cos {q['global_cosine']['mean']:.3f} sp {q['spatial_cosine']['mean']:.3f}"  # noqa: E731
    return "; ".join(f"{k}: {show(q)}" for k, q in t.items())


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def fit(name: str, level: torch.nn.Module, steps: int, rate: float, loss: Callable[[], dict[str, torch.Tensor]], check: Callable[[], float],
        keep_best: bool = True) -> dict[str, Any]:
    """`loss` returns the weighted terms of a fresh batch; `check` is the error on images kept from training; with `keep_best` the weights with the smallest one are used."""
    level.train()
    opt = PhasedOptimizer({n: list(m.parameters()) for n, m in level.named_children()}, dict.fromkeys(dict(level.named_children()), rate),
                          clip=1.0, warmup_fraction=0.05, floor=0.1)
    opt.start_phase(steps)
    rows, checks, t0 = [], [(0, check())], time.time()
    best = copy.deepcopy(level.state_dict())
    for k in range(steps):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            terms = loss()
        sum(terms.values()).backward()
        row = opt.step(measure=k % 50 == 0)
        if k % 50 == 0:
            rows.append({"step": k} | {n: float(v.detach()) for n, v in terms.items()} | {n: row[n] for n in ("gradient_norm", "group_gradient_norm", "relative_update")})
        if (k + 1) % max(1, steps // 20) == 0:
            checks.append((k + 1, check()))
            if checks[-1][1] < min(c for _, c in checks[:-1]):
                best = copy.deepcopy(level.state_dict())
            s81._log(f"{name} {k + 1}/{steps}: {(k + 1) / (time.time() - t0):.1f} steps/s, held-out error {checks[-1][1]:.4f}, " + " ".join(f"{n}={v:.4f}" for n, v in rows[-1].items() if isinstance(v, float)))
    moved = opt.displacement()
    if keep_best:
        level.load_state_dict(best)
    level.eval()
    norm = np.array([r["gradient_norm"] for r in rows])
    return {"steps": steps, "seconds": time.time() - t0, "held_out_error": checks, "used_step": min(checks, key=lambda c: c[1])[0] if keep_best else steps, "clipped_share": float((norm > 1).mean()), "median_gradient_norm": float(np.median(norm)),
            "displacement": moved, "history": rows}


def _split(images: torch.Tensor) -> torch.Tensor:
    """Mask of rows whose image is kept from training, one image in ten."""
    ids = images.unique()
    pick = ids[torch.randperm(len(ids), device=ids.device, generator=_generator(ids.device, 1))[: len(ids) // 10]]
    return torch.isin(images, pick)


class Linear:
    """Ridge from the global tokens of layer 12 and layer 6 to the clean global token; its strength is chosen on kept images."""

    def __init__(self, x: torch.Tensor, y: torch.Tensor, kept: torch.Tensor) -> None:
        self.mx, self.my = x[~kept].mean(0), y[~kept].mean(0)
        a, b = (x[~kept] - self.mx).double(), (y[~kept] - self.my).double()
        w, v = torch.linalg.eigh(a.T @ a / len(a))
        r = v.T @ (a.T @ b / len(a))
        best = {}
        for s in RIDGE:
            self.w = (v @ (r / (w + s * w.mean())[:, None])).float()
            best[s] = float((self.at(x[kept]) - y[kept]).pow(2).mean())
        self.alpha = min(best, key=best.get)
        self.w = (v @ (r / (w + self.alpha * w.mean())[:, None])).float()

    def at(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mx) @ self.w + self.my

    def __call__(self, l12: torch.Tensor, l06: torch.Tensor) -> torch.Tensor:
        """Only the global token is replaced."""
        return torch.cat([self.at(torch.cat([l12[:, 0], l06[:, 0]], 1))[:, None], l12[:, 1:]], 1)


@torch.no_grad()
def apply(level: torch.nn.Module, start: torch.Tensor, *condition: torch.Tensor, steps: int | None = None) -> torch.Tensor:
    g = _generator(start.device, 2)
    with torch.autocast(start.device.type, dtype=torch.bfloat16):
        return torch.cat([restore(level, start[s], *(c[s] for c in condition), generator=g, steps=steps).float() for s in _slices(len(start))])


# ---------------------------------------------------------------------------
# DINO level
# ---------------------------------------------------------------------------


def dino(args: Any, p: s82b.Predictor) -> None:
    run, dev = p.run, p.run.dev
    allowed, scale = run.allowed(*TRAINABLE), run.model.dino_scale
    d = {k: v.to(dev) for k, v in load_file(args.out_dir / "predictions.safetensors").items()}
    images = torch.where(allowed)[0]
    kept = _split(images)
    bank = {k: checked_targets(run.targets[t], images, allowed) for k, t in (("l12", "dino"), ("l06", "l06"))}
    pairs = {k: checked_targets(run.targets[t], d["train/image"], allowed) for k, t in (("l12", "dino"), ("l06", "l06"))}
    pair_kept = torch.isin(d["train/image"], images[kept])
    gain = {k: prediction_gain(d[f"train/{k}"][~pair_kept], pairs[k][~pair_kept]) for k in pairs}
    residual, unseen = ({k: d[f"train/{k}"][m] - gain[k] * pairs[k][m] for k in pairs} for m in (~pair_kept, pair_kept))
    shares = torch.tensor(list(SHARES.values()), device=dev)
    s81._log(f"DINO level: {int((~kept).sum())} training images, {int((~pair_kept).sum())} real predictions of {len(d['train/image'][~pair_kept].unique())} images, "
             f"gain global {float(gain['l12'][0]):.4f} spatial {float(gain['l12'][1]):.4f}")

    def synthetic(rows: torch.Tensor, g: torch.Generator, kept_errors: bool = False) -> tuple[torch.Tensor, ...]:
        n = len(rows)
        k = shares.multinomial(n, True, generator=g)
        a, b = corrupt_tokens(bank["l12"][rows], bank["l06"][rows], k, unseen if kept_errors else residual, gain, scale, g, mix=not kept_errors)
        return a, b, bank["l12"][rows]

    def objective(level: DinoDenoiser, start: torch.Tensor, l06: torch.Tensor, y: torch.Tensor, g: torch.Generator) -> dict[str, torch.Tensor]:
        n = len(y)
        denoise = level.bind(start, l06, torch.rand(n, device=dev, generator=g) >= L06_DROPOUT)
        noise = level.noise * torch.randn(y.shape, device=dev, generator=g)
        e = denoising_loss(denoise, start, y, noise, 1 - (1 - 1 / level.steps) * torch.rand(n, device=dev, generator=g))
        out = denoise(start + noise, torch.ones(n, device=dev))  # the only level that inference really starts from
        cos = lambda sl: 1 - F.cosine_similarity(((out - run.train_mean) * scale)[:, sl].flatten(1), ((y - run.train_mean) * scale)[:, sl].flatten(1)).mean()  # noqa: E731
        return {"denoising": (e[:, 0].mean() + e[:, 1:].mean()) / 2, "cosine": 0.25 * (cos(slice(0, 1)) + cos(slice(1, None)))}

    def held_out(level: DinoDenoiser, start: torch.Tensor, l06: torch.Tensor, y: torch.Tensor) -> float:
        e = (apply(level, start, l06, torch.ones(len(y), device=dev), steps=1) - y).pow(2).mean((0, 2))
        return float((e[0] + e[1:].mean()) / 2)  # global and spatial count the same, as in training

    use, own = torch.where(~kept)[0], torch.where(kept)[0]
    probe = synthetic(own, _generator(dev, 3), kept_errors=True)
    real = tuple(d[f"train/{k}"] for k in ("l12", "l06")) + (pairs["l12"],)
    real_kept, real_use = (tuple(v[m] for v in real) for m in (pair_kept, ~pair_kept))
    glob = lambda a, b, *_: torch.cat([a[:, 0], b[:, 0]], 1)  # noqa: E731
    g, rows = _generator(dev, 6), torch.arange(len(images), device=dev).repeat(6)
    linear = {"linear, synthetic": Linear(torch.cat([glob(*synthetic(r, g)) for r in rows.split(BATCH)]), bank["l12"][rows, 0], kept[rows]),
              "linear, real predictions": Linear(glob(*real), real[2][:, 0], pair_kept)}
    weight = 1 / torch.bincount(d["train/image"])[d["train/image"][~pair_kept]].float()
    saved = torch.load(aud.CHECKPOINT, weights_only=True)["model"]
    levels, done = {}, args.out_dir / "dino_training.json"  # written when all levels are trained; then only the scores are repeated
    report = json.loads(done.read_text()) if done.is_file() else {}
    trained = bool(report)
    for name in ("from Stage 8.1", "from scratch"):
        torch.manual_seed(s80.SEED)
        level, g = DinoDenoiser().to(dev), _generator(dev, 4)
        if name == "from Stage 8.1":
            level.load_level(saved)
            levels["before training"] = DinoDenoiser().to(dev).eval()
            levels["before training"].load_level(saved)
        step = lambda: objective(level, *synthetic(use[torch.randint(len(use), (BATCH,), device=dev, generator=g)], g), g)  # noqa: B023, E731
        path = args.out_dir / f"dino_{name.replace(' ', '_')}.pt"
        if trained:
            level.load_state_dict(torch.load(path, weights_only=True))
            level.eval()
        else:
            report[name] = fit(f"images only, {name}", level, STEPS["dino"], RATE, step, lambda: held_out(level, *probe))  # noqa: B023
            torch.save(level.state_dict(), path)
        levels[f"images only, {name}"] = level
    best = f"images only, {min(('from Stage 8.1', 'from scratch'), key=lambda n: min(e for _, e in report[n]['held_out_error']))}"
    level, g = DinoDenoiser().to(dev), _generator(dev, 5)
    level.load_state_dict(levels[best].state_dict())

    def mixed() -> dict[str, torch.Tensor]:
        a = weight.multinomial(BATCH // 2, True, generator=g)
        b = synthetic(use[torch.randint(len(use), (BATCH // 2,), device=dev, generator=g)], g)
        return objective(level, *(torch.cat([r[a], s]) for r, s in zip(real_use, b)), g)

    path = args.out_dir / "dino_with_real_predictions.pt"
    if trained:
        level.load_state_dict(torch.load(path, weights_only=True))
        level.eval()
    else:
        report["with real predictions"] = fit("with real predictions", level, STEPS["dino_eeg"], RATE / 3, mixed, lambda: held_out(level, *real_kept))
        torch.save(level.state_dict(), path)
        write_json(done, s710._json_safe(report))
    levels["with real predictions"] = level

    # Validation images: synthetic corruption at three strengths, then the real predictions.
    ids = d["validation/image"].unique()
    score, every = Scorer(run, ids), torch.arange(len(ids), device=dev)
    y06 = checked_targets(run.targets["l06"], ids, run.allowed("dev_select"))
    out: dict[str, Any] = {"synthetic": {}, "real": {}, "own_errors": {}}

    def methods(a: torch.Tensor, b: torch.Tensor, stim: torch.Tensor) -> dict[str, dict[str, torch.Tensor]]:
        on, off = torch.ones(len(a), device=dev), torch.zeros(len(a), device=dev)
        made = {"input": a} | {n: f(a, b) for n, f in linear.items()} | {n: apply(m, a, b, on, steps=1) for n, m in levels.items()}
        made |= {f"{n}, 4 steps": apply(m, a, b, on) for n, m in levels.items()}
        made |= {f"{n}, without layer 6": apply(m, a, b, off, steps=1) for n, m in levels.items() if n != "before training"}
        return {n: score(v, stim) for n, v in made.items()}

    for kind in SHARES:
        for strength in (0.0, 0.5, 1.0):
            g = _generator(dev, 7)
            k = torch.full((len(ids),), list(SHARES).index(kind), device=dev)
            a, b = corrupt_tokens(score.y, y06, k, unseen, gain, scale, g, strength, mix=False)
            t = out["synthetic"][f"{kind}, {strength}"] = table(methods(a, b, every), "input")
            s81._log(f"validation images, {kind} {strength}: {_line({n: t[n] for n in ('input', 'linear, synthetic', best, 'with real predictions')})}")
    a, b = d["validation/l12"], d["validation/l06"]
    stim, held = torch.searchsorted(ids, d["validation/image"]), d["validation/held"].bool()
    mix = torch.randperm(len(a), device=dev, generator=_generator(dev, 8))
    for name, on in (("all recordings", torch.ones_like(held)), ("held-out recordings", held)):
        s = methods(a[on], b[on], stim[on])
        s |= {f"{n}, layer 6 of another presentation": score(apply(levels[n], a[on], b[mix][on], torch.ones(int(on.sum()), device=dev), steps=1), stim[on])
              for n in (best, "with real predictions")}
        out["real"][name] = table(s, "input")
        s81._log(f"real predictions, {name}: {_line(out['real'][name])}")
    for n in (best, "with real predictions"):
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16):
            y = score.y[stim[:2048]]
            noise = levels[n].noise * torch.randn(y.shape, device=dev, generator=_generator(dev, 9))
            gap = exposure_gap(levels[n].bind(a[:2048], b[:2048], torch.ones(len(y), device=dev)), a[:2048], y, noise, levels[n].steps)
        out["own_errors"][n] = {s: {k: float(v.mean()) for k, v in q.items()} for s, q in gap.items()}
    write_json(args.out_dir / "dino.json", s710._json_safe({
        "schema": "stage8_3_dino_v1", "zero_sealed_access": True, "validation_images": len(ids), "training_images": len(use), "best_from_images": best,
        "real_training_predictions": int((~pair_kept).sum()), "gain": {k: [float(v[0]), float(v[1])] for k, v in gain.items()},
        "linear_strength": {n: f.alpha for n, f in linear.items()}, "training": report} | out))


# ---------------------------------------------------------------------------
# UBM level
# ---------------------------------------------------------------------------


def ubm(args: Any, p: s82b.Predictor) -> None:
    run, dev, m = p.run, p.run.dev, p.run.model
    train, val = training_presentations(run), validation_presentations(p.cohort)
    allowed, (head, spatial) = run.allowed(*TRAINABLE), run.pretrained
    head.requires_grad_(False), spatial.requires_grad_(False)

    def encode(x: torch.Tensor, subject: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return (run.encode(run.frozen, x, subject) - m.ubm_mean) / m.ubm_scale

    def prepare(q: Mapping[str, np.ndarray]) -> dict[str, torch.Tensor]:
        x, s = wide_windows(run, q).to(dev), torch.as_tensor(q["subject"], device=dev)
        clean = torch.cat([encode(x[b][..., SHIFT_SAMPLES:-SHIFT_SAMPLES], s[b]).half() for b in _slices(len(x))])
        group = torch.as_tensor(q["image"], device=dev) * len(run.data) + s
        return {"x": x, "subject": s, "clean": clean, "group": group.unique(return_inverse=True)[1], "image": torch.as_tensor(q["image"], device=dev)}

    def others(q: Mapping[str, torch.Tensor], at: torch.Tensor, sums: torch.Tensor, counts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = counts[q["group"][at]] - 1
        return (sums[q["group"][at]] - q["clean"][at].float()) / n.clamp(min=1)[:, None, None], n > 0

    t, v = prepare(train), prepare(val)
    kept = _split(t["image"])
    use, own = torch.where(~kept)[0], torch.where(kept)[0]
    counts = torch.bincount(t["group"])
    sums = torch.zeros((len(counts), *t["clean"].shape[1:]), dtype=torch.float32)  # sums over the repetitions, kept in main memory
    for b in _slices(len(t["group"])):
        sums.index_add_(0, t["group"][b].cpu(), t["clean"][b].float().cpu())
    sums = sums.half().to(dev)
    s81._log(f"UBM level: {len(use)} training windows, {float((counts[t['group'][use]] > 1).float().mean()):.2f} of them with another presentation")
    y12 = checked_targets(run.targets["dino"], t["image"], allowed)[:, 0]

    def read(z: torch.Tensor) -> torch.Tensor:
        """Frozen readouts on standardized UBM tokens."""
        return m.readout(head.pool(z * m.ubm_scale + m.ubm_mean).float(), head, spatial)

    centred = lambda v: (v - run.train_mean[0]) * m.dino_scale[0]  # the space in which identification is scored  # noqa: E731

    def batch(at: torch.Tensor, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        x = corrupt_eeg(t["x"][at], g)
        return x, encode(x, t["subject"][at])

    saved = torch.load(aud.CHECKPOINT, weights_only=True)["model"]
    levels, report = {}, {}
    check_x, check_u = batch(own[:1024], _generator(dev, 10))
    for name, repeats, visual in (("clean target", 0.0, 0.0), ("clean and repetitions", 0.5, 0.0), ("clean, repetitions and image", 0.5, 0.5)):
        level, g = UbmDenoiser().to(dev), _generator(dev, 11)
        level.load_level(saved)
        if not levels:
            levels["before training"] = UbmDenoiser().to(dev).eval()
            levels["before training"].load_level(saved)

        def loss() -> dict[str, torch.Tensor]:
            at = use[torch.randint(len(use), (UBM_BATCH,), device=dev, generator=g)]  # noqa: B023
            x, u = batch(at, g)  # noqa: B023
            y, noise = t["clean"][at].float(), level.noise * torch.randn(u.shape, device=dev, generator=g)  # noqa: B023
            s = 1 - (1 - 1 / level.steps) * torch.rand(len(at), device=dev, generator=g)  # noqa: B023
            if repeats:  # noqa: B023
                mean, some = others(t, at, sums, counts)
                w = repeats * some[:, None, None]  # noqa: B023
                y = (1 - w) * y + w * mean
            denoise = level.bind(u, x)  # noqa: B023
            terms = {"denoising": denoising_loss(denoise, u, y, noise, s).mean()}
            if visual:  # noqa: B023
                z = read(denoise(u + noise, torch.ones(len(at), device=dev)))
                terms["image"] = visual * (1 - F.cosine_similarity(centred(z[:, 0]), centred(y12[at]))).mean()  # noqa: B023
            return terms

        held = lambda: float((apply(level, check_u, check_x, steps=1) - t["clean"][own[:1024]].float()).pow(2).mean())  # noqa: B023, E731
        report[name] = fit(f"UBM, {name}", level, STEPS["ubm"], RATE, loss, held, keep_best=False)  # the error to the clean tokens is not the goal of every variant
        levels[name] = level
        torch.save(level.state_dict(), args.out_dir / f"ubm_{name.replace(',', '').replace(' ', '_')}.pt")

    ids = v["image"].unique()
    score, stim, held_rec = Scorer(run, ids), torch.searchsorted(ids, v["image"]), torch.as_tensor(val["held"], device=dev)
    mean, some = leave_one_out_mean(v["clean"], v["group"])
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16):  # the usual prediction of every subject, from training images
        usual = {i: torch.where(t["subject"] == i)[0] for i in run.data}
        subject_mean = torch.stack([torch.cat([read(t["clean"][at[b]].float()) for b in _slices(len(at))]).mean(0) for at in usual.values()]) - run.train_mean
    out: dict[str, Any] = {}
    for kind in ("none", *CORRUPTIONS):
        g = _generator(dev, 12)
        x = torch.cat([corrupt_eeg(v["x"][b], g, only=kind) for b in _slices(len(v["x"]))])
        u = torch.cat([encode(x[b], v["subject"][b]) for b in _slices(len(x))])
        made = {"input": u} | {f"{n}{suffix}": apply(q, u, x, steps=k) for n, q in levels.items() for k, suffix in ((1, ""), (2, ", 2 steps"))}
        scores, tokens = {}, {}
        for n, z in made.items():
            with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16):
                r = torch.cat([read(z[b]).float() for b in _slices(len(z))]) - subject_mean[v["subject"]]
            to = lambda y, on: (  # noqa: E731
                per_image((z - y).pow(2).mean((1, 2))[on], stim[on], len(ids)), per_image(F.cosine_similarity(z.flatten(1), y.flatten(1))[on], stim[on], len(ids)))  # noqa: B023
            clean, rep = to(v["clean"].float(), torch.ones_like(some)), to(mean, some)
            scores[n] = score(r, stim) | {"error_to_clean_tokens": clean[0], "cosine_with_clean_tokens": clean[1], "error_to_other_presentations": rep[0], "cosine_with_other_presentations": rep[1]}
            if kind == "none":
                tokens[n] = score(r[held_rec], stim[held_rec])
        out[kind] = table(scores, "input")
        if kind == "none":
            out["none, held-out recordings"] = table(tokens, "input")
        s81._log(f"UBM validation, {kind}: " + "; ".join(
            f"{n}: {100 * q['global_pairwise']['mean']:.1f}% error {q['error_to_clean_tokens']['mean']:.3f} rep {q['cosine_with_other_presentations']['mean']:.3f}" for n, q in out[kind].items()))
    write_json(args.out_dir / "ubm.json", s710._json_safe({
        "schema": "stage8_3_ubm_v1", "zero_sealed_access": True, "training_windows": len(use), "validation_presentations": len(v["image"]), "validation_images": len(ids),
        "training": report, "validation": out}))


PHASES = {"predict": predict, "dino": dino, "ubm": ubm}


def main() -> None:
    args = s710.parse_args(PHASES, s80.W / "stage8_3", s80.W / "stage8_0", __doc__)
    args.subjects = list(s710.STAGE7_1_TRAIN_SUBJECTS)[: 2 if args.smoke else None]
    out, args.out_dir = args.out_dir, s80.W / "stage8_audit"  # the cohort reads its signals there
    model, args.out_dir = s82b.Predictor(args), out
    out.mkdir(parents=True, exist_ok=True)
    for name in args.phases:
        t0 = time.time()
        PHASES[name](args, model)
        s81._log(f"{name} finished in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
