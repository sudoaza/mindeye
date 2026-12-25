#!/usr/bin/env python3
"""Stage 8.5 — does a native 16x16 spatial head recover image detail from EEG, and does the frozen image generator use it?

    python scripts/run_stage8_5.py --phases preflight cache oracle train select evaluate replay render report --scratch /workspace/things-eeg2/stage8_0 --out-dir /workspace/things-eeg2/stage8_5

`preflight` splits the rows and checks parity with the old path. `cache` encodes native targets of training images. `oracle` measures
what the renderer can use. `train` fits the matched arms with seed 33. `select` compares them on training images only, decides about
more seeds and writes the decision manifest. Only then `evaluate`, `replay` and `render` read the held-out recordings. `report` needs
no GPU. Always sub-01 and sub-02 only. `--smoke` runs every phase on a few training images, in a directory of its own, and never
reads held-out rows. Held-out scores go to `SCORING`; `amendment.json` there lists what changed after the decision was frozen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

if "--smoke" in sys.argv:
    os.environ["STAGE8_TINY"] = "1"  # read on import by the stage 8 runners

import run_stage7_10 as s710  # sets thread limits and sys.path before torch is used
import run_stage8_0 as s80
import run_stage8_1 as s81
import run_stage8_4 as s84
import run_stage8_audit as aud
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from mindseye.cache import digest, sha256_file, write_json
from mindseye.stage7_05_dit import compute_effective_rank
from mindseye.stage7_10_spatial import dct15_to_spatial, spatial_to_dct15
from mindseye.stage7_12_retention import ROLE, TRAINABLE
from mindseye.stage7_1_unified_base import (
    ConvNeXtEvaluator, _per_image_4x4_residual_cos, _per_image_ssim, compute_or_load_train_mean_rgb, reconstruct_native_base_latent,
)
from mindseye.stage7_7_diagnostics import holm_bonferroni_adjust
from mindseye.stage7_targets import decompose_dino_patches, enforce_zero_spatial_mean
from mindseye.stage8_inmortal import finite
from mindseye.stage8_readout import CENTRE, UNSEEN, VARIED, GlobalReadout, presentation_schedule, timing_schedule
from mindseye.stage8_spatial import (
    DIM, RESOLUTIONS, WEIGHTS, CoarseHead, NativeHead, best_gain, bootstrap, by_image, composed, expanded, field_losses, hashed_order, nearest_event, nearest_tick,
    overlapping, pooled, projected, recording_ticks, relative_error, shuffled_within_cells, spatial_scores, state_digest, train_head, window_union,
)
from mindseye.stage8_stream import WINDOW, window_quality
from mindseye.stage8_training import PhasedOptimizer, pairwise_identification, window_keys
from mindseye.stage8_validity import donors, retrieval_scores

TINY = s80.TINY
PARENT, PARENT_EPOCH = "C x10 seed 33", 7
ARMS: dict[str, dict[str, Any]] = {  # the last two are controls that the plan asks for if the main comparison is unclear
    "S1a": {"ages": {CENTRE: 1.0}}, "S1": {"ages": VARIED}, "S2-4": {"ages": VARIED, "limit": 4}, "S2": {"ages": VARIED, "limit": 16},
    "S2-8": {"ages": VARIED, "limit": 8}, "S2 state only": {"ages": VARIED, "limit": 16, "eeg_tokens": False}}
COARSE = ("S0", "S0C", "S1a", "S1", "S2-4")
RATES = {"pool": 1e-4, "ridge": 1e-5, "new": 1e-4, "undecayed": 1e-4, "output": 3e-4}
EPOCHS, BATCH, SEEDS = (1 if TINY else 12), 128, (33, 34, 35)
ALIGNED_LOSS = 0.002  # allowed loss of the 4x4 cosine at 510 ms
CALIBRATION = 256
PRIMARY, STRESS, TIMINGS = (CENTRE, *UNSEEN), (435, 585), sorted({*VARIED, *UNSEEN})
RENDER_SEEDS = (s80.SEED, s80.SEED + 1, s80.SEED + 2)
PANEL = 256  # identities of the image comparisons on training images
CHUNK, DRAWS = 128, 5000
PHASES_MS, NEAR, FAR = (0, 20, 40, 60, 80), 50, 100
SHEET, GRID_ROWS = (16, 4) if TINY else (64, 12)
SCORING, LAYOUT_MARGIN = "scoring_v2", -0.01
CUT, PROJECTED = "S2, correction cut to 8x8", "S2, correction projected to 8x8"
FEATURES = ("global", "convnext", "rgb", "field")
Rows = Mapping[str, np.ndarray]
Field = Callable[[Mapping[str, torch.Tensor]], torch.Tensor]


def _log(msg: str) -> None:
    print(f"[Stage8.5 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _slices(n: int, size: int = CHUNK) -> list[slice]:
    return [slice(i, i + size) for i in range(0, n, size)]


def _take(rows: Rows, at: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v[at] for k, v in rows.items()}


def _place(rows: Rows) -> np.ndarray:
    return rows["subject"] * 1000 + rows["rec"]


# ---------------------------------------------------------------------------
# Native targets
# ---------------------------------------------------------------------------


class Bank:
    """Native targets of a fixed list of images: global offset, 16x16 field, and for scored images also pixels and ConvNeXt features."""

    def __init__(self, parts: Mapping[str, torch.Tensor], dev: torch.device) -> None:
        self.ids, self.glob, self.field = parts["ids"].to(dev), parts["global"].to(dev), parts["field"].to(dev)
        self.rgb, self.convnext = parts.get("rgb"), parts.get("convnext")

    def at(self, image: np.ndarray | torch.Tensor) -> torch.Tensor:
        """Rows of images; an image without a target is an error."""
        image = torch.as_tensor(image, device=self.ids.device)
        row = torch.searchsorted(self.ids, image).clamp(max=len(self.ids) - 1)
        if not torch.equal(self.ids[row], image):
            raise KeyError("a target of an image outside this bank was requested")
        return row

    def y(self, row: torch.Tensor) -> torch.Tensor:
        return finite("native target", self.field[row].float())


def _load_images(paths: Mapping[str, str], ids: Sequence[int]) -> tuple[torch.Tensor, list[str]]:
    names = [f"stim-train{i + 1:05d}" for i in ids]
    return s710.s71.load_gt_rgb_256(paths, names), [hashlib.sha256(Path(paths[n]).read_bytes()).hexdigest() for n in names]


@torch.no_grad()
def build_bank(lab: "Lab", name: str, ids: np.ndarray, roles: Sequence[str], scored: bool) -> Bank:
    """Encode every image once with the frozen encoder. Restarts keep finished shards; a changed list is a new directory."""
    run, ids = lab.run, np.unique(ids)
    allowed = run.allowed(*roles).cpu().numpy()
    if not allowed[ids].all():
        raise ValueError(f"bank {name}: images outside {roles}")
    mean = run.position_mean.float()
    key = digest({"ids": ids.tolist(), "roles": list(roles), "scored": scored, "encoder": "RecoveryRAE base", "grid": "16x16 minus position mean",
                  "position_mean": hashlib.sha256(mean.cpu().numpy().tobytes()).hexdigest(), "size": 256})
    root = lab.args.out_dir / "bank" / f"{name}_{key[:12]}"
    root.mkdir(parents=True, exist_ok=True)
    shards = [ids[s] for s in _slices(len(ids), 1024)]
    todo = [k for k in range(len(shards)) if not (root / f"{k:03d}.safetensors").is_file()]
    if todo:
        rae, t0 = run.image.rae, time.time()
        worst = {"recomposition": 0.0, "spatial mean": 0.0, "stored global": 1.0, "stored 4x4": 1.0, "images below 0.9999": 0}
        with ThreadPoolExecutor(16) as pool:
            for k in todo:
                acc: dict[str, list[torch.Tensor]] = {n: [] for n in ("global", "field", *(("rgb", "convnext") if scored else ()))}
                hashes: list[str] = []
                for part, (rgb, sha) in zip(_slices(len(shards[k]), 32), pool.map(lambda s: _load_images(run.paths, shards[k][s].tolist()), _slices(len(shards[k]), 32))):  # noqa: B023
                    x = rae._encode_rgb(rgb.to(run.dev)).float().flatten(2).transpose(1, 2)
                    g, s = decompose_dino_patches(x, mean.to(run.dev))
                    old = run.model.dino_native(run.targets["dino"][torch.as_tensor(shards[k][part], device=run.dev)])
                    same = {"stored global": F.cosine_similarity(g, old[:, 0]), "stored 4x4": F.cosine_similarity(spatial_to_dct15(pooled(s, 4)).flatten(1), old[:, 1:].flatten(1))}
                    for n, v in same.items():
                        worst[n] = min(worst[n], float(v.min()))
                    worst["images below 0.9999"] += int((torch.stack(list(same.values())).amin(0) < 0.9999).sum())
                    worst["recomposition"] = max(worst["recomposition"], float((mean.to(run.dev) + g[:, None] + s.half().float() - x).abs().max()))
                    worst["spatial mean"] = max(worst["spatial mean"], float(s.mean(1).abs().max()))
                    acc["global"].append(g.cpu())
                    acc["field"].append(finite("native target", s).half().cpu())
                    hashes += sha
                    if scored:
                        acc["rgb"].append((rgb * 255).round().to(torch.uint8))
                        acc["convnext"].append(lab.convnext.encode_rgb_tensors(rgb))
                if min(worst["stored global"], worst["stored 4x4"]) < 0.999 or worst["recomposition"] > 0.02 or worst["spatial mean"] > 1e-4:
                    raise ValueError(f"native targets do not match the stored ones: {worst}")
                partial = root / f"{k:03d}.partial"
                save_file({n: torch.cat(v).contiguous() for n, v in acc.items()} | {"ids": torch.as_tensor(shards[k])}, partial, metadata={"images": digest(hashes)})
                partial.replace(root / f"{k:03d}.safetensors")
                _log(f"bank {name}: shard {k + 1}/{len(shards)}, {time.time() - t0:.0f} s, {worst}")
        write_json(root / "check.json", {"images": len(ids), "key": key, "worst": worst, "seconds": time.time() - t0})
    parts = [load_file(str(root / f"{k:03d}.safetensors")) for k in range(len(shards))]
    bank = Bank({n: torch.cat([q[n] for q in parts]) for n in parts[0]}, run.dev)
    if bank.ids.tolist() != ids.tolist():
        raise ValueError(f"bank {name} is incomplete")
    return bank


# ---------------------------------------------------------------------------
# Shared state of all phases
# ---------------------------------------------------------------------------


class Lab:
    """Frozen models, splits and targets. Everything is loaded when a phase first needs it."""

    def __init__(self, args: Any) -> None:
        self.args, self.dir = args, args.out_dir
        self.dir.mkdir(parents=True, exist_ok=True)

    # -- frozen parts ---------------------------------------------------------

    @cached_property
    def run(self) -> s80.Runtime:
        run = s81.load_runtime(self.args, aud.CONFIG)
        run.position_mean = run.position_mean.to(run.dev)
        return run

    @cached_property
    def parent(self) -> dict[str, Any]:
        d = s80.W / "stage8_4"
        saved, train = torch.load(d / "readouts.pt", weights_only=True), json.loads((d / "train.json").read_text())
        if train["runs"][PARENT]["used"]["epoch"] != PARENT_EPOCH:
            raise ValueError("the pinned parent readout has another epoch")
        gains = json.loads((d / "render.json").read_text())["amplitude"]["C"]
        return saved | {"sha256": sha256_file(d / "readouts.pt"), "gains": {"global": gains[0], "spatial": gains[1]}}

    @cached_property
    def a(self) -> GlobalReadout:
        return self._frozen(GlobalReadout(self.run.pretrained[0]))

    @cached_property
    def c(self) -> GlobalReadout:
        out = GlobalReadout(self.run.pretrained[0])
        out.load_state_dict(self.parent["weights"][PARENT], strict=True)
        return self._frozen(out)

    @cached_property
    def s0(self) -> CoarseHead:
        return self._frozen(CoarseHead(self.run.pretrained[0].pool, self.run.pretrained[1]))

    def _frozen(self, m: torch.nn.Module) -> Any:
        return s710.freeze_module(m.to(self.run.dev))

    def checksum(self) -> str:
        return state_digest(self.run.frozen, self.run.stack.affine, self.a, self.c, self.s0)

    @cached_property
    def global_mean(self) -> torch.Tensor:
        m = self.run.model
        return m.dino_mean[0] + self.run.train_mean[0] * m.dino_scale[0]

    def global_native(self, tokens: torch.Tensor, readout: GlobalReadout | None = None) -> torch.Tensor:
        m = self.run.model
        return s84.apply(readout or self.c, tokens) * m.dino_scale[0] + m.dino_mean[0]

    def tokens(self, rows: Rows, age: int | np.ndarray) -> torch.Tensor:
        return s84.encode(self.run, s84.cut(self.run, rows, age), rows["subject"])

    @torch.no_grad()
    def context(self, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        """Everything a deployable head may read. No timing, no identity."""
        t = tokens.float()
        return {"tokens": t, "state": self.c.pool(t).float(), "coarse": self.s0(t)}

    # -- rows -----------------------------------------------------------------

    @cached_property
    def splits(self) -> dict[str, dict[str, np.ndarray]]:
        """Fit, calibration and validation rows, valid at every trained and tested timing, without shared samples."""
        rows, kept = s84.split(self.run)
        key = lambda p: sorted(zip(*(np.asarray(p[k]).tolist() for k in ("subject", "rec", "onset", "image"))))  # noqa: E731
        if not TINY and key(_take(rows, kept)) != key(self.parent["selection"]):
            raise ValueError("the selection rows differ from those of Stage 8.4")
        order = hashed_order(np.unique(rows["image"][kept]))
        calibration = np.isin(rows["image"], order[:CALIBRATION])
        validation = kept & ~calibration
        union, place = window_union(rows["onset"], TIMINGS), _place(rows)
        shares = lambda a, b: overlapping((union[0][a], union[1][a]), place[a], (union[0][b], union[1][b]), place[b])  # noqa: E731
        report: dict[str, Any] = {"calibration_images": CALIBRATION, "validation_images": len(order) - CALIBRATION}
        cal = np.flatnonzero(calibration)
        report["calibration_rows_overlapping_validation"] = int((bad := shares(cal, np.flatnonzero(validation))).sum())
        cal, val, fit = cal[~bad], np.flatnonzero(validation), np.flatnonzero(~kept)
        report["fit_rows_overlapping_before"] = int((bad := shares(fit, np.concatenate([cal, val]))).sum())
        fit = fit[~bad]
        report["fit_rows_overlapping_after"] = int(shares(fit, np.concatenate([cal, val])).sum())
        late = union[0][val] - 60 * 200  # causal scaling uses up to 60 s of past signal
        report["validation_rows_with_fit_windows_in_their_60_s_scaling_history"] = int(overlapping((late, union[1][val]), place[val], (union[0][fit], union[1][fit]), place[fit]).sum())
        out = {"fit": fit, "calibration": cal, "validation": val}
        if TINY:
            out = {k: v[:: max(1, len(v) // n)] for k, v, n in (("fit", fit, 600), ("calibration", cal, 48), ("validation", val, 96))}
        out = {k: _take(rows, v) for k, v in out.items()}
        report |= {k: {"rows": len(v["image"]), "images": len(np.unique(v["image"])), "by_subject": np.bincount(v["subject"]).tolist(),
                       "by_role": {r: int((v["role"] == ROLE[r]).sum()) for r in TRAINABLE}} for k, v in out.items()}
        self.split_report = report | {"digest": digest({k: key(v) for k, v in out.items()})}
        return out

    @cached_property
    def held(self) -> dict[str, Any]:
        """Rows of the held-out recordings and their image gallery. Reads `dev_select`; needs the decision manifest."""
        self.manifest  # noqa: B018  the decision is frozen first
        if TINY:
            v = self.splits["validation"]
            return {"rows": v, "stress": v, "gallery": np.unique(v["image"]), "roles": TRAINABLE, "report": {"tiny": True}}
        c = aud.Cohort(argparse.Namespace(**vars(self.args) | {"out_dir": s80.W / "stage8_audit"}), self.run)
        rows, report = {k: getattr(c, k)[c.held] for k in ("subject", "rec", "onset", "image")}, {"held_presentations": int(c.held.sum())}
        rows["historical"] = np.logical_and.reduce([c.inside(a) for a in s84.TESTED])[c.held]  # the cohort that Stage 8.4 reported

        def valid(ages: Sequence[int]) -> np.ndarray:
            good = np.ones(len(rows["image"]), bool)
            for a in ages:
                span = c.inside(a)[c.held]
                clean = np.array([window_quality(self.run.data[int(i)].signals[int(r)], np.array([5 * round((o + a - WINDOW) / 5)]))[0]
                                  for i, r, o in zip(rows["subject"], rows["rec"], rows["onset"])])
                report[f"{a} ms"] = {"outside a clean span": int((~span).sum()), "bad signal": int((span & ~clean).sum())}
                good &= span & clean
            return good

        first = valid((*PRIMARY, 500))
        stress = first & valid(STRESS)
        report |= {"stage_8_4_presentations": int(rows["historical"].sum()), "of_these_in_primary": int((rows["historical"] & first).sum()), "primary": {"rows": int(first.sum()), "images": len(np.unique(rows["image"][first]))}, "with_stress_timings": int(stress.sum()),
                   "rows": [[*map(int, r)] for r in zip(*(rows[k] for k in ("subject", "rec", "onset", "image")), first, stress)]}
        return {"rows": _take(rows, first), "stress": _take(rows, stress), "gallery": c.ids.cpu().numpy(), "roles": ("dev_select",), "report": report}

    # -- targets --------------------------------------------------------------

    @cached_property
    def fit_bank(self) -> Bank:
        return build_bank(self, "fit", self.splits["fit"]["image"], TRAINABLE, False)

    @cached_property
    def selection_bank(self) -> Bank:
        return build_bank(self, "selection", np.concatenate([self.splits[k]["image"] for k in ("calibration", "validation")]), TRAINABLE, True)

    @cached_property
    def held_bank(self) -> Bank:
        return build_bank(self, "held", self.held["gallery"], self.held["roles"], True)

    @cached_property
    def stats(self) -> dict[str, Any]:
        """Loss centers and energies of the fit images, and the size of the coarse field on fit rows."""
        path = self.dir / "stats.pt"
        key = self.splits and self.split_report["digest"]
        if path.is_file() and (s := torch.load(path, weights_only=True))["digest"] == key:
            return s | {"center": s["center"].to(self.run.dev)}
        b = self.fit_bank
        center = sum(b.y(torch.arange(len(b.ids), device=self.run.dev)[s]).double().sum(0) for s in _slices(len(b.ids), 512)) / len(b.ids)
        center = enforce_zero_spatial_mean(center[None])[0].float()
        energy = {r: 0.0 for r in RESOLUTIONS}
        for s in _slices(len(b.ids), 512):
            y = b.field[s].float() - center
            for r in RESOLUTIONS:
                energy[r] += float(pooled(y, r).pow(2).mean((1, 2)).sum()) / len(b.ids)
        t = self.fit_tokens
        squares = [self.context(t[s].flatten(0, 1))["coarse"].pow(2).mean((1, 2)) for s in _slices(len(t), 32)]
        s = {"digest": key, "center": center.cpu(), "energy": energy, "coarse_rms": float(torch.cat(squares).mean().sqrt())}
        torch.save(s, path)
        del t, self.fit_tokens  # the renderer needs the memory
        _log(f"energy {energy}, RMS of the coarse field {s['coarse_rms']:.5f}")
        return s | {"center": center}

    @cached_property
    def fit_tokens(self) -> torch.Tensor:
        rows = self.splits["fit"]
        out = torch.empty((len(rows["image"]), len(VARIED), 63, DIM), dtype=torch.half, device=self.run.dev)  # 7 GB: filled in place
        for k, a in enumerate(VARIED):
            out[:, k] = self.tokens(rows, a)
        return out

    # -- heads ----------------------------------------------------------------

    def new(self, arm: str, seed: int) -> CoarseHead | NativeHead:
        torch.manual_seed(seed)
        o = {k: v for k, v in ARMS[arm].items() if k != "ages"}
        m = NativeHead(self.stats["coarse_rms"], **o) if o else CoarseHead(self.run.pretrained[0].pool, self.run.pretrained[1])
        return m.to(self.run.dev).requires_grad_(True)

    def head_file(self, arm: str, seed: int) -> Path:
        return self.dir / "heads" / f"{arm.replace(' ', '_')}_{seed}.pt"

    def fields(self, seeds: Sequence[int] = (33,)) -> dict[str, Field]:
        """The frozen references and every trained head. Seed 33 carries the plain name of its arm."""
        out: dict[str, Field] = {"S0": lambda x: x["coarse"], "S0C": lambda x: expanded(self.s0.from_pooled(x["state"]))}
        for arm in ARMS:
            for seed in seeds:
                if self.head_file(arm, seed).is_file():
                    m = self.new(arm, seed)
                    m.load_state_dict(torch.load(self.head_file(arm, seed), weights_only=True))
                    out[arm if seed == 33 else f"{arm} seed {seed}"] = predictor(self._frozen(m))
        return out

    @cached_property
    def validation_tokens(self) -> list[torch.Tensor]:
        return [self.tokens(self.splits["validation"], a) for a in PRIMARY]

    @torch.no_grad()
    def validation_means(self, m: CoarseHead | NativeHead) -> dict[str, float]:
        """Image means of one head on the validation rows: the off-center native score selects, the aligned 4x4 cosine guards."""
        bank, f, acc = self.selection_bank, predictor(m), {}
        at = bank.at(self.splits["validation"]["image"])
        for i, t in enumerate(self.validation_tokens):
            for s in _slices(len(t)):
                x, y = self.context(t[s]), bank.y(at[s])
                scores = {k: v for k, v in spatial_scores(f(x), y, self.stats["center"]).items() if k in SHOWN}
                if isinstance(m, CoarseHead):
                    middle = pooled(self.stats["center"][None], 4)
                    scores["4x4 before expansion"] = F.cosine_similarity((m.grid(x["tokens"]) - middle).flatten(1), (pooled(y, 4) - middle).flatten(1))
                for k, v in scores.items():
                    acc.setdefault(k, [[] for _ in PRIMARY])[i].append(v)
        values = {k: torch.stack([torch.cat(q) for q in v]) for k, v in acc.items()}
        means = {f"{k} @ {p}": float(by_image(v[i], at, len(bank.ids)).nanmean()) for k, v in values.items() for p, i in panels(PRIMARY).items()}
        return {"score": means["native score @ off-center"]} | means

    # -- decision -------------------------------------------------------------

    @cached_property
    def manifest(self) -> dict[str, Any]:
        """The frozen decision. Its weights must still be the ones on disk."""
        path = self.dir / "decision_manifest.json"
        if not path.is_file():
            raise FileNotFoundError("held-out rows may only be read after `select` has written the decision manifest")
        m = json.loads(path.read_text())
        now = {p.name: sha256_file(p) for p in sorted((self.dir / "heads").glob("*.pt"))}
        if m["heads"] != now or m["frozen"] != self.checksum() or m["split"] != (self.splits and self.split_report["digest"]):
            raise ValueError("weights or splits changed after the decision was frozen")
        return m

    @cached_property
    def amendment(self) -> dict[str, Any]:
        """Corrections of the scoring after the decision was frozen. Weights, gains, rows and seeds stay those of the manifest."""
        self.manifest  # noqa: B018
        out, path = self.dir / SCORING, self.dir / SCORING / "amendment.json"
        out.mkdir(exist_ok=True)
        now = {
            "schema": "stage8_5_scoring_v2", "manifest_sha256": sha256_file(self.dir / "decision_manifest.json"), "after_first_held_out_scores": True, "retrained": False,
            "rendered": list(dict.fromkeys((*self.manifest["rendered"], "S2-8", CUT))), "layout_lower_bound": LAYOUT_MARGIN,
            "changes": ["16x16 against 8x8: the trained S2-8 is the comparison; the 8x8 cut smooths twice and is a diagnostic, next to an exact projection",
                        "layout: the centered target is mirrored, no preference counts as half", "layout guard: lower bound of luminance layout minus S0 above the margin",
                        "promotion of S2 needs the 16x16 gate", "per-image render scores, features and latents are stored after every timing and seed",
                        "the review grid shows other images than the blind sheet"]}
        if not path.is_file():
            write_json(path, now)
        if json.loads(path.read_text()) != now:
            raise ValueError("the scoring changed after its amendment was written")
        return now

    # -- rendering ------------------------------------------------------------

    @cached_property
    def convnext(self) -> ConvNeXtEvaluator:
        return ConvNeXtEvaluator(self.run.dev)

    @cached_property
    def mean_rgb(self) -> torch.Tensor:
        ctx = self.run.ctx
        tr = list(ctx.canon["train_fit_ids"])
        return compute_or_load_train_mean_rgb(tr, ctx.image_paths, self.args.s72_dir / "calibration", split_digest=digest(
            {"train": tr, "select": list(ctx.canon["dev_select_ids"]), "calib": list(ctx.canon["dev_calib_ids"])}))[0].to(self.run.dev)  # [1, 3, 256, 256]

    def noise(self, rows: Rows, end: np.ndarray, seed: int) -> torch.Tensor:
        """Depends on subject, recording, window end and rendering seed only."""
        keys = window_keys([self.run.names[i] for i in rows["subject"]], rows["rec"].tolist(), end[:, None], seed)[:, 0]
        draw = lambda k: torch.randn((1, DIM, 16, 16), device=self.run.dev, generator=torch.Generator(self.run.dev).manual_seed(int(k)))  # noqa: E731
        return torch.cat([draw(k) for k in keys])


def predictor(m: CoarseHead | NativeHead) -> Field:
    return (lambda x: m(x["tokens"])) if isinstance(m, CoarseHead) else (lambda x: m(x["tokens"], x["state"], x["coarse"]))


# ---------------------------------------------------------------------------
# Feature scores
# ---------------------------------------------------------------------------

SHOWN = ("4x4", "8x8", "16x16", "mid", "fine", "within cells", "native score", "position accuracy 4x4", "position accuracy 16x16", "right layout, not mirrored")


@torch.no_grad()
def measure(lab: Lab, rows: Rows, ages: Sequence[int], fields: Mapping[str, Field], bank: Bank, *, controls: Sequence[str] = (),
            beyond: Callable[[torch.Tensor], torch.Tensor] | None = None) -> dict[str, dict[str, torch.Tensor]]:
    """Scores `[timing, row, ...]` of every head, and of the controls of those named in `controls`."""
    dev, center, at = lab.run.dev, lab.stats["center"], bank.at(rows["image"])
    generator = torch.Generator(dev).manual_seed(s80.SEED)
    donor = donors(at, torch.as_tensor(rows["subject"], device=dev), generator)
    acc: dict[str, dict[str, list[list[torch.Tensor]]]] = {}

    def add(name: str, scores: Mapping[str, torch.Tensor]) -> None:
        for k, v in scores.items():
            acc.setdefault(name, {}).setdefault(k, [[] for _ in ages])[i].append(v.cpu())

    for i, a in enumerate(ages):
        tokens = lab.tokens(rows, a)
        for s in _slices(len(tokens)):
            x, y = lab.context(tokens[s]), bank.y(at[s])
            for name, f in fields.items():
                p = f(x)
                add(name, spatial_scores(p, y, center) | ({"grid": pooled(p, 4).flatten(1)} if a == CENTRE else {}))
                if name in controls:
                    add(f"{name}, target of another image", spatial_scores(p, bank.y(at[donor[s]]), center))
                    add(f"{name}, positions exchanged within cells", spatial_scores(shuffled_within_cells(p, generator), y, center))
                    if name.startswith("S2"):
                        add(f"{name}, EEG tokens of another image", spatial_scores(f(x | {"tokens": tokens[donor[s]].float()}), y, center))
                if name == "S2":
                    for label, coarser in ((CUT, expanded(pooled(p - x["coarse"], 8))), (PROJECTED, projected(p - x["coarse"], 8))):
                        add(label, spatial_scores(enforce_zero_spatial_mean(x["coarse"] + coarser), y, center))
                if beyond is not None:
                    add(f"{name}, target without its global part", spatial_scores(p, y - beyond(bank.glob[at[s]]), center))
    return {n: {k: torch.stack([torch.cat(q) for q in v]) if k != "grid" else torch.cat([w for q in v for w in q]) for k, v in d.items()} for n, d in acc.items()}


def panels(ages: Sequence[int]) -> dict[str, list[int]]:
    """Timings averaged for each reported value."""
    return {"off-center": [ages.index(a) for a in UNSEEN], "aligned": [ages.index(CENTRE)]}


def image_values(scores: Mapping[str, torch.Tensor], ages: Sequence[int], stim: torch.Tensor, n: int) -> dict[str, torch.Tensor]:
    """One value per image and measure, for the off-center mean, for 510 ms and for every single timing."""
    v = {f"{k} @ {p}": by_image(scores[k][at], stim, n) for k in SHOWN for p, at in panels(ages).items()}
    return v | {f"{k} @ {a} ms": by_image(scores[k][i], stim, n) for k in ("4x4", "16x16", "native score") for i, a in enumerate(ages)}


def compare(values: Mapping[str, Mapping[str, torch.Tensor]], pairs: Sequence[tuple[str, str]]) -> dict[str, Any]:
    return {"scores": {n: {k: bootstrap(v, DRAWS) for k, v in d.items()} for n, d in values.items()},
            "differences": {f"{a} - {b}": {k: bootstrap(values[a][k] - values[b][k], DRAWS) for k in values[a] if k in values[b]} for a, b in dict.fromkeys(pairs) if a != b and a in values and b in values}}


def quality(scores: Mapping[str, torch.Tensor], gain: float, ages: Sequence[int]) -> dict[str, Any]:
    """Measures over all rows. `gain` comes from the calibration images; the oracle uses the scored rows themselves."""
    out: dict[str, Any] = {"gain": gain, "undefined_cosines": int(sum(int(scores[k].isnan().sum()) for k in ("4x4", "16x16", "within cells")))}
    for p, at in panels(ages).items():
        for k in ("4x4", "16x16", "within cells"):
            s = scores[f"products/{k}"][at].flatten(0, 1)
            oracle = best_gain(s) if float(s[:, 1].sum()) > 0 else 0.0
            out[f"{k} @ {p}"] = {"raw_error": relative_error(s), "calibrated_error": relative_error(s, gain), "variance_explained": 1 - relative_error(s, gain),
                                 "oracle_variance_explained": 1 - relative_error(s, oracle)}
        m = scores["modes"][at].flatten(0, 1).sum(0)
        out[f"mode_correlation @ {p}"] = (m[:, 0] / (m[:, 1] * m[:, 2]).sqrt()).tolist()
    if "grid" in scores:
        out["effective_rank_4x4"] = compute_effective_rank(scores["grid"])
    return out


def true_global_ridge(lab: Lab) -> tuple[Callable[[torch.Tensor], torch.Tensor], dict[str, float]]:
    """Offline diagnostic: the part of a true field that its true global offset predicts, fitted on fit images only."""
    b, cal, center, dev = lab.fit_bank, lab.selection_bank, lab.stats["center"], lab.run.dev
    mean = b.glob.mean(0)
    x = b.glob - mean
    xy = sum(x[s].T @ (b.y(torch.arange(len(x), device=dev)[s]) - center).flatten(1) for s in _slices(len(x), 512))
    values, vectors = torch.linalg.eigh((x.T @ x).double())
    rows = cal.at(np.unique(lab.splits["calibration"]["image"]))
    best: tuple[float, float, torch.Tensor] | None = None
    for alpha in (1e-3, 1e-2, 1e-1, 1.0, 10.0):
        w = ((vectors / (values + alpha * values.mean())) @ vectors.T).float() @ xy
        left = sum(float((cal.y(rows[s]) - center - ((cal.glob[rows[s]] - mean) @ w).unflatten(1, (256, -1))).pow(2).sum()) for s in _slices(len(rows)))
        if best is None or left < best[0]:
            best = left, alpha, w
    total = sum(float((cal.y(rows[s]) - center).pow(2).sum()) for s in _slices(len(rows)))
    return (lambda g: ((g - mean) @ best[2]).unflatten(1, (256, -1))), {"alpha": best[1], "field_variance_explained_by_true_global": 1 - best[0] / total}


# ---------------------------------------------------------------------------
# Rendered scores
# ---------------------------------------------------------------------------


@torch.no_grad()
def render_rows(lab: Lab, rows: Rows, end: np.ndarray, inputs: Mapping[str, tuple[torch.Tensor, torch.Tensor, float, float]], bank: Bank, *,
                seeds: Sequence[int], direct: bool = True, keep: np.ndarray | None = None, latents: bool = False) -> dict[str, dict[str, dict[str, torch.Tensor]]]:
    """`inputs[name] = (global, field, global gain, spatial gain)` for all rows. Returns `[seed, row, ...]` per name, stage and measure.

    Two branches start at the composed latent: decoding it directly ("RAE only"), and after the DiT. Equal rows get equal noise.
    Without `direct` only the second one is computed. `latents` also returns the full field after the DiT.
    """
    dev, image, at, center = lab.run.dev, lab.run.image, bank.at(rows["image"]), lab.stats["center"]
    acc: dict[str, dict[str, dict[str, list[torch.Tensor]]]] = {}
    size = 64

    def latent(name: str, stage: str, z: torch.Tensor, y: torch.Tensor) -> None:
        g, f = decompose_dino_patches(z.float().flatten(2).transpose(1, 2), lab.run.position_mean)
        s = spatial_scores(f, y, center)
        put(name, stage, {"global": g} | {k: s[k] for k in SHOWN} | ({"field": f.half()} if latents and stage == "DiT latent" else {}))

    def put(name: str, stage: str, values: Mapping[str, torch.Tensor]) -> None:
        for k, v in values.items():
            acc.setdefault(name, {}).setdefault(stage, {}).setdefault(k, []).append(v.cpu())

    def pixels(name: str, stage: str, z: torch.Tensor, y: torch.Tensor, truth: torch.Tensor, kept: np.ndarray | None) -> None:
        rgb = finite("rendered image", image.decode(z))
        latent(name, stage, image.rae._encode_rgb(rgb), y)
        m = lab.mean_rgb
        t = lambda v: torch.as_tensor(v)  # noqa: E731
        put(name, stage, {"convnext": lab.convnext.encode_rgb_tensors(rgb), "pixel correlation": F.cosine_similarity((rgb - m).flatten(1), (truth - m).flatten(1)),
                          "SSIM": t(_per_image_ssim(rgb, truth)), "luminance layout": t(_per_image_4x4_residual_cos(rgb, truth, m, kind="luma")),
                          "edge layout": t(_per_image_4x4_residual_cos(rgb, truth, m, kind="edge"))})
        if kept is not None and kept.any():
            put(name, stage, {"rgb": (rgb[torch.as_tensor(kept, device=dev)] * 255).round().to(torch.uint8)})

    for k, seed in enumerate(seeds):
        for s in _slices(len(at), size):
            part, y, truth = _take(rows, s), bank.y(at[s]), bank.rgb[at[s].cpu()].to(dev).float() / 255
            noise = lab.noise(part, end[s], seed)
            for name, (g, f, gg, sg) in inputs.items():
                z = composed(lab.run.position_mean, g[s], f[s], gg, sg)
                if direct and k == 0:
                    latent(name, "composed latent", z, y)
                    pixels(name, "RAE only", z, y, truth, None)
                x = finite("DiT latent", image.refine(z, noise))
                latent(name, "DiT latent", x, y)
                pixels(name, "DiT and RAE", x, y, truth, keep[s] if keep is not None and k == 0 else None)
    n = len(at)
    return {a: {b: {c: torch.cat(q) if c == "rgb" else torch.cat(q).unflatten(0, (-1, n)) for c, q in d.items()} for b, d in e.items()} for a, e in acc.items()}


def identified(lab: Lab, out: Mapping[str, Mapping[str, Mapping[str, torch.Tensor]]], stim: torch.Tensor, bank: Bank,
               own: Mapping[tuple[str, str], torch.Tensor] | None = None) -> dict[str, dict[str, dict[str, torch.Tensor]]]:
    """Identification of rendered rows among all images of `bank`; ConvNeXt is independent of every model used here."""
    dev, gallery, res = lab.run.dev, bank.glob - lab.global_mean, {}
    pictures = bank.convnext.to(dev)
    for name, stages in out.items():
        for stage, d in stages.items():
            r = {k: v for k, v in d.items() if k not in FEATURES}
            for label, middle in ({"DINO": lab.global_mean} | ({"DINO, own center": own[name, stage].to(dev)} if own is not None and (name, stage) in own else {})).items():
                q = [retrieval_scores(g.to(dev) - middle, gallery, stim) for g in d["global"]]
                r |= {f"{label} {k}": torch.stack([v[k] for v in q]).cpu() for k in ("pairwise", "top1", "top10", "rank")}
            if "convnext" in d:
                r["ConvNeXt pairwise"] = torch.stack([pairwise_identification(v.to(dev), pictures, stim) for v in d["convnext"]]).cpu()
            res.setdefault(name, {})[stage] = r
    return res


class Pieces:
    """Results of a long phase, one file at a time. A file counts once `complete.json` lists its checksum, so a restart continues."""

    def __init__(self, root: Path, run_digest: str) -> None:
        root.mkdir(parents=True, exist_ok=True)
        self.root, self.path = root, root / "complete.json"
        self.done = json.loads(self.path.read_text()) if self.path.is_file() else {"digest": run_digest, "pieces": {}}
        if self.done["digest"] != run_digest:
            raise ValueError(f"{root} holds results of another run")

    def load(self, name: str) -> dict[str, torch.Tensor] | None:
        if name not in self.done["pieces"]:
            return None
        path = self.root / f"{name}.safetensors"
        if sha256_file(path) != self.done["pieces"][name]["sha256"]:
            raise ValueError(f"{path} changed after it was written")
        return load_file(str(path))

    def save(self, name: str, tensors: Mapping[str, torch.Tensor], **info: Any) -> None:
        path, partial = self.root / f"{name}.safetensors", self.root / f"{name}.partial"
        save_file({k: v.cpu().contiguous().clone() for k, v in tensors.items()}, partial)
        self.done["pieces"][name] = {"sha256": sha256_file(partial), "bytes": partial.stat().st_size, **info}
        partial.replace(path)
        write_json(self.path, self.done)


def flat(nested: Mapping[str, Mapping[str, Mapping[str, torch.Tensor]]]) -> dict[str, torch.Tensor]:
    return {f"{a}|{s}|{k}": v for a, q in nested.items() for s, d in q.items() for k, v in d.items()}


def diversity(features: torch.Tensor) -> float:
    """1 minus the mean cosine between the ConvNeXt features of different images."""
    u = F.normalize(features.float(), dim=1)
    n = len(u)
    return float(1 - ((u.sum(0) ** 2).sum() - n) / (n * (n - 1)))


def stage_values(scored: Mapping[str, Mapping[str, torch.Tensor]], stim: torch.Tensor, n: int) -> dict[str, torch.Tensor]:
    return {f"{stage}: {k}": by_image(v, stim.cpu(), n) for stage, d in scored.items() for k, v in d.items()}


def one_per_image(rows: Rows, count: int) -> dict[str, np.ndarray]:
    """One presentation of up to `count` images, subjects in turn, in the fixed hashed order."""
    first: dict[int, dict[int, int]] = {}
    for k, (i, image) in enumerate(zip(rows["subject"].tolist(), rows["image"].tolist())):
        first.setdefault(i, {}).setdefault(image, k)
    queues, taken = {i: iter(hashed_order(v)) for i, v in sorted(first.items())}, {}
    while queues and len(taken) < count:
        for i in list(queues):
            image = next((v for v in queues[i] if v not in taken), None)
            if image is None:
                del queues[i]
            elif len(taken) < count:
                taken[image] = first[i][image]
    return _take(rows, np.array(sorted(taken.values())))


# ---------------------------------------------------------------------------
# Phases on training images
# ---------------------------------------------------------------------------


def preflight(lab: Lab) -> None:
    run = lab.run
    fit = lab.splits["fit"]
    _log(f"splits: {json.dumps(lab.split_report)}")
    rows = _take(fit, np.linspace(0, len(fit["image"]) - 1, 32).astype(int))
    head, ridge = run.pretrained
    with torch.no_grad():
        t = lab.tokens(rows, CENTRE).float()
        x, state = lab.context(t), lab.c.pool(t).float()
        m, scale = run.model, run.model.dino_scale
        old = m.dino_native(m.readout(head.pool(t).float(), head, ridge))
        g_old = lab.c(t) * scale[0] + m.dino_mean[0]
        g_new = lab.c.projection(x["state"]).float() * scale[0] + m.dino_mean[0]
        k = lab.parent["gains"]
        z_old = reconstruct_native_base_latent(k["global"] * g_old, dct15_to_spatial(k["spatial"] * old[:, 1:]), run.position_mean)
        z_new = composed(run.position_mean, g_new, x["coarse"], k["global"], k["spatial"])
    torch.testing.assert_close(state, x["state"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(g_new, g_old, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(expanded(dct15_to_spatial(old[:, 1:])), x["coarse"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(z_new, z_old, atol=1e-5, rtol=1e-5)
    write_json(lab.dir / "preflight.json", s710._json_safe({
        "schema": "stage8_5_preflight_v1", "zero_sealed_access": True, "subjects": lab.args.subjects, "split": lab.split_report, "frozen": lab.checksum(),
        "parent": {"readout": PARENT, "epoch": PARENT_EPOCH, "sha256": lab.parent["sha256"], "gains": lab.parent["gains"]},
        "parity_rows": [[int(rows[k][i]) for k in ("subject", "rec", "onset", "image")] for i in range(32)],
        "largest_difference": {"global": float((g_new - g_old).abs().max()), "latent": float((z_new - z_old).abs().max())}}))
    _log("parity with the old path holds")


def cache(lab: Lab) -> None:
    lab.fit_bank, lab.selection_bank, lab.stats  # noqa: B018
    t0, rows = time.time(), one_per_image(lab.splits["validation"], 64)
    x = lab.tokens(rows, CENTRE)
    f = lab.context(x)["coarse"]
    k = lab.parent["gains"]
    render_rows(lab, rows, rows["onset"] + CENTRE, {"S0": (lab.global_native(x), f, k["global"], k["spatial"])}, lab.selection_bank, seeds=RENDER_SEEDS[:1])
    t1 = time.time()
    render_rows(lab, rows, rows["onset"] + CENTRE, {"S0": (lab.global_native(x), f, k["global"], k["spatial"])}, lab.selection_bank, seeds=RENDER_SEEDS[:1])
    _log(f"64 rows on both branches: first {t1 - t0:.0f} s with loading, then {time.time() - t1:.1f} s")


def validation_panel(lab: Lab) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """One row for each of up to 256 validation images, and its two window timings: 510 ms and a balanced off-center one."""
    rows = one_per_image(lab.splits["validation"], PANEL)
    n = len(rows["image"])
    mixed = np.empty(n, int)
    for i in np.unique(rows["subject"]):
        at = np.flatnonzero(rows["subject"] == i)
        mixed[at] = np.resize(UNSEEN, len(at))
    return rows, {"aligned": np.full(n, CENTRE), "off-center": mixed}


def oracle(lab: Lab) -> None:
    """What the frozen renderer does with true, predicted and wrong spatial fields. Nothing here is ever an input of a trained head."""
    bank, dev = lab.selection_bank, lab.run.dev
    rows, timings = validation_panel(lab)
    at, k = bank.at(rows["image"]), lab.parent["gains"]
    y, truth = bank.y(at), bank.glob[at]
    true = {r: expanded(pooled(y, r)) for r in (4, 8)} | {16: y}
    clean = {p: lab.tokens(rows, a) for p, a in timings.items()}
    aligned = lab.context(clean["aligned"])["coarse"]
    out: dict[str, Any] = {"schema": "stage8_5_oracle_v1", "zero_sealed_access": True, "rows": len(at), "gallery": len(bank.ids), "results": {}}
    for p, a in timings.items():
        x, g = lab.context(clean[p]), lab.global_native(clean[p])
        group = torch.as_tensor(rows["subject"] * 1000 + a, device=dev)
        donor = donors(at, group, torch.Generator(dev).manual_seed(s80.SEED))
        s0, one, sg = x["coarse"], (k["global"], 1.0), (k["global"], k["spatial"])
        inputs = {f"true global, true {r}x{r}": (truth, f, 1.0, 1.0) for r, f in true.items()} | {f"C, true {r}x{r}": (g, f, *one) for r, f in true.items()} | {
            "C, S0": (g, s0, *sg), "C, no spatial": (g, torch.zeros_like(s0), *sg), "C, S0 of another image": (g, s0[donor], *sg), "C, S0 at half gain": (g, s0, sg[0], sg[1] / 2),
            "C, S0C": (g, expanded(lab.s0.from_pooled(x["state"])), *sg)}
        if p == "off-center":
            inputs["C, S0 from 510 ms"] = (g, aligned, *sg)
        got = identified(lab, render_rows(lab, rows, rows["onset"] + a, inputs, bank, seeds=RENDER_SEEDS[:1]), at, bank)
        values = {n: stage_values(d, at, len(bank.ids)) for n, d in got.items()}
        pairs = [(f"{q}, true {a}x{a}", f"{q}, true {b}x{b}") for q in ("true global", "C") for a, b in ((16, 4), (16, 8), (8, 4))] + [
            (n, "C, S0") for n in inputs if n != "C, S0"] + [("C, S0", "C, no spatial"), ("C, S0", "C, S0 of another image")]
        out["results"][p] = compare(values, pairs)
        for n, d in out["results"][p]["scores"].items():
            _log(f"oracle {p}, {n}: " + ", ".join(f"{q} {100 * d[q]['mean']:.1f}" for q in ("RAE only: ConvNeXt pairwise", "DiT and RAE: ConvNeXt pairwise", "DiT and RAE: DINO pairwise")))
    write_json(lab.dir / "oracle.json", s710._json_safe(out))


def train_arm(lab: Lab, arm: str, seed: int) -> dict[str, Any]:
    """Train one arm, or continue it, and save the weights of its best epoch."""
    fit, val, bank, st, dev = lab.splits["fit"], lab.splits["validation"], lab.fit_bank, lab.stats, lab.run.dev
    ages, position = ARMS[arm]["ages"], {a: k for k, a in enumerate(VARIED)}
    order = presentation_schedule(fit["image"], fit["subject"], EPOCHS, 1, seed).reshape(EPOCHS, -1)
    when = np.array([position[a] for a in ages])[timing_schedule(order.shape, ages, seed)]
    batches = [[(torch.as_tensor(o[s], device=dev), torch.as_tensor(w[s], device=dev)) for s in _slices(len(o), BATCH)] for o, w in zip(order, when)]
    y_at, tokens, model = bank.at(fit["image"]), lab.fit_tokens, lab.new(arm, seed)
    if isinstance(model, CoarseHead):
        groups = {"pool": list(model.pool.parameters()), "ridge": [model.ridge.weight], "ridge bias": [model.ridge.bias]}
        plain = [p for p in groups["pool"] if p.ndim < 2]
        groups["pool"], groups["pool bias"] = [p for p in groups["pool"] if p.ndim > 1], plain
        rates, undecayed, weights = {"pool": RATES["pool"], "pool bias": RATES["pool"], "ridge": RATES["ridge"], "ridge bias": RATES["ridge"]}, ("pool bias", "ridge bias"), {4: 1.0}
    else:
        groups, rates, undecayed, weights = model.groups(), RATES, ("undecayed",), WEIGHTS
    opt = PhasedOptimizer(groups, rates, clip=1.0, warmup_fraction=0.05, floor=0.1, undecayed=undecayed)

    def losses(batch: tuple[torch.Tensor, torch.Tensor]) -> dict[str, torch.Tensor]:
        rows, age = batch
        x = tokens[rows, age].float()
        if isinstance(model, CoarseHead):
            pred = {4: model.grid(x)}
        else:
            c = lab.context(x)
            field = model(c["tokens"], c["state"], c["coarse"])
            pred = {r: pooled(field, r) for r in weights}
        return field_losses(pred, bank.y(y_at[rows]), st["center"], st["energy"], weights)

    model.eval()
    start, reference = lab.validation_means(model), lab.validation_means(lab.s0)["4x4 @ aligned"]
    if abs(start["4x4 @ aligned"] - reference) > 1e-5:
        raise ValueError(f"{arm} does not start as S0: {start} instead of {reference}")
    path = lab.dir / "checkpoints" / f"{lab.head_file(arm, seed).stem}.pt"
    path.parent.mkdir(exist_ok=True)
    lab.head_file(arm, seed).parent.mkdir(exist_ok=True)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    t0 = time.time()
    best, report = train_head(model, opt, batches, losses, lambda: lab.validation_means(model), lambda q: q["4x4 @ aligned"] >= reference - ALIGNED_LOSS, path, digest(
        {"arm": arm, "options": {k: v for k, v in ARMS[arm].items() if k != "ages"}, "ages": {str(k): v for k, v in ages.items()}, "seed": seed, "epochs": EPOCHS, "batch": BATCH,
         "rates": rates, "split": lab.split_report["digest"], "parent": lab.parent["sha256"], "weights": {str(k): v for k, v in weights.items()}}))
    torch.save(best, lab.head_file(arm, seed))
    report |= {"arm": arm, "seed": seed, "trainable": sum(p.numel() for p in model.parameters()), "seconds": time.time() - t0,
               "peak_GiB": torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0.0}
    u = report["used"]
    _log(f"{arm} seed {seed}: {report['steps']} steps in {report['seconds']:.0f} s, epoch {u['epoch']}, native score {report['checks'][0]['score']:.5f} -> {u['score']:.5f}, "
         f"4x4 aligned {reference:.5f} -> {u['4x4 @ aligned']:.5f}, last {report['checks'][-1]['score']:.5f}")
    return report


def train(lab: Lab, seeds: Sequence[int] = (33,), arms: Sequence[str] = tuple(ARMS)) -> None:
    before, path = lab.checksum(), lab.dir / "train.json"
    out = json.loads(path.read_text()) if path.is_file() else {"schema": "stage8_5_train_v1", "zero_sealed_access": True, "rates": RATES, "epochs": EPOCHS, "batch": BATCH, "runs": {}}
    for seed in seeds:
        for arm in arms:
            out["runs"][f"{arm} seed {seed}"] = train_arm(lab, arm, seed)
            write_json(path, s710._json_safe(out))
    del lab.fit_tokens  # the renderer needs the memory
    if lab.checksum() != before:
        raise ValueError("a frozen part changed during training")


def select(lab: Lab) -> None:
    """Comparison on training images, more seeds if warranted, gains, and the decision manifest."""
    val, bank = lab.splits["validation"], lab.selection_bank
    if (lab.dir / "decision_manifest.json").is_file():
        raise FileExistsError("the decision is already frozen")
    stim, n = bank.at(val["image"]).cpu(), len(bank.ids)
    fields = lab.fields()
    scores = measure(lab, val, PRIMARY, fields, bank, controls=("S0", "S2-4", "S2"))
    values = {k: image_values(v, PRIMARY, stim, n) for k, v in scores.items()}
    mean = lambda k, m: float(values[k][m].nanmean())  # noqa: E731
    fine_enough = {k: mean(k, "4x4 @ aligned") >= mean("S0", "4x4 @ aligned") - ALIGNED_LOSS for k in fields}
    coarse = max((k for k in COARSE if fine_enough[k]), key=lambda k: mean(k, "native score @ off-center"))
    gains_over = {b: mean("S2", f"{b} @ off-center") - mean("S2-4", f"{b} @ off-center") for b in ("16x16", "mid", "fine")}
    replicate = gains_over["16x16"] > 0 and max(gains_over["mid"], gains_over["fine"]) > 0 and fine_enough["S2"]
    trained = max((k for k in ("S1a", "S1") if fine_enough[k]), key=lambda k: mean(k, "native score @ off-center"), default="S1")
    _log(f"coarse reference {coarse}; S2 minus S2-4 off-center {gains_over}; aligned guard {fine_enough}; more seeds: {replicate}")
    if replicate:
        train(lab, SEEDS[1:], ("S2", "S2-4", trained))

    cal = lab.splits["calibration"]
    cs = measure(lab, cal, (CENTRE,), fields, bank)
    k = lab.parent["gains"]
    tokens = lab.tokens(cal, CENTRE)
    size = {name: float(torch.cat([f(lab.context(tokens[s])).pow(2).mean((1, 2)) for s in _slices(len(tokens))]).mean().sqrt()) for name, f in fields.items()}
    spatial_gain = {name: k["spatial"] * size["S0"] / v for name, v in size.items()}
    statistical = {name: best_gain(v["products/16x16"][0]) for name, v in cs.items()}
    pairs = [(a, b) for a in fields for b in ("S0", "S2-4", coarse)] + [("S1", "S1a"), ("S2", "S2-8"), ("S2", "S2 state only"), ("S2", CUT), ("S2", PROJECTED)] + [
        (a, f"{a}, {c}") for a in ("S0", "S2-4", "S2") for c in ("target of another image", "positions exchanged within cells", "EEG tokens of another image")]
    out = {"schema": "stage8_5_validation_v1", "zero_sealed_access": True, "rows": len(stim), "images": len(stim.unique())} | compare(values, pairs)
    out["quality"] = {a: quality(v, statistical[a], PRIMARY) for a, v in scores.items() if a in fields}

    rows, timings = validation_panel(lab)
    shown = list(dict.fromkeys(("S0", coarse, "S2-4", "S2")))
    at, out["rendered"] = bank.at(rows["image"]), {}
    for p, a in timings.items():
        t = lab.tokens(rows, a)
        x, g = lab.context(t), lab.global_native(t)
        f = {name: fields[name](x) for name in shown}
        inputs = {name: (g, v, k["global"], spatial_gain[name]) for name, v in f.items()}
        inputs |= {f"{name}, gain of S0": (g, f[name], k["global"], k["spatial"]) for name in shown if name != "S0"}
        inputs[CUT] = (g, enforce_zero_spatial_mean(x["coarse"] + expanded(pooled(f["S2"] - x["coarse"], 8))), k["global"], spatial_gain["S2"])
        got = identified(lab, render_rows(lab, rows, rows["onset"] + a, inputs, bank, seeds=RENDER_SEEDS[:1]), at, bank)
        out["rendered"][p] = compare({name: stage_values(d, at, n) for name, d in got.items()}, [(q, "S0") for q in inputs] + [("S2", "S2-4"), ("S2", coarse), ("S2", CUT)])
        for name, d in out["rendered"][p]["scores"].items():
            _log(f"validation images {p}, {name}: ConvNeXt {100 * d['DiT and RAE: ConvNeXt pairwise']['mean']:.1f}, DINO {100 * d['DiT and RAE: DINO pairwise']['mean']:.1f}")
    write_json(lab.dir / "validation.json", s710._json_safe(out))
    write_json(lab.dir / "decision_manifest.json", s710._json_safe({
        "schema": "stage8_5_decision_v1", "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "zero_sealed_access": True, "split": lab.split_report["digest"], "frozen": lab.checksum(),
        "parent": lab.parent["sha256"], "heads": {p.name: sha256_file(p) for p in sorted((lab.dir / "heads").glob("*.pt"))}, "coarse_reference": coarse, "aligned_guard": fine_enough,
        "S2_minus_S2-4": gains_over, "more_seeds": replicate, "rendered": shown + ([CUT] if replicate else []), "global_gain": k["global"], "spatial_gain": spatial_gain,
        "statistical_gain": statistical, "field_rms": size, "primary_timings_ms": list(PRIMARY), "stress_timings_ms": list(STRESS), "render_seeds": list(RENDER_SEEDS), "bootstrap_draws": DRAWS,
        "gallery": "all scoreable dev_select images", "primary_contrast": "S2 - S0, ConvNeXt pairwise after DiT and RAE, off-center",
        "thresholds": {"convnext_gain": 0.01, "aligned_convnext_lower_bound": -0.01, "top10_lower_bound": -0.01, "aligned_4x4_cosine_loss": ALIGNED_LOSS,
                       "layout": "the 95% interval of the luminance layout, minus S0, reaches zero", "S2 against the coarse reference": "lower bound above zero"}}))
    _log("decision manifest written")


# ---------------------------------------------------------------------------
# Phases on held-out recordings
# ---------------------------------------------------------------------------


def cohorts(lab: Lab, rows: Rows) -> dict[str, np.ndarray]:
    place = _place(rows)
    names = {i: s for i, s in enumerate(lab.args.subjects)}
    every = {"all": np.ones(len(place), bool)} | {names[i]: rows["subject"] == i for i in np.unique(rows["subject"])}
    if "historical" in rows:
        every["Stage 8.4 presentations"] = rows["historical"]
    recordings = np.unique(place)[: 2 if TINY else None]
    return every | {f"recording {p}": place == p for p in recordings} | {f"without recording {p}": place != p for p in recordings}


def evaluate(lab: Lab) -> None:
    m, _, held, bank = lab.manifest, lab.amendment, lab.held, lab.held_bank
    rows, n = held["rows"], len(bank.ids)
    stim = bank.at(rows["image"])
    fields = lab.fields(SEEDS)
    beyond, ridge = true_global_ridge(lab)
    ages = (*PRIMARY, 500)
    scores = measure(lab, rows, ages, fields, bank, controls=("S0", "S2-4", "S2"), beyond=beyond)
    coarse = m["coarse_reference"]
    pairs = [(a, b) for a in ("S0C", "S1a", "S1", "S2-4", "S2", "S2-8", "S2 state only") for b in ("S0", "S2-4", coarse)] + [
        ("S1", "S1a"), ("S2", "S2-8"), ("S2", "S2 state only"), ("S2", CUT), ("S2", PROJECTED)] + [
        (a, f"{a}, {c}") for a in ("S0", "S2-4", "S2") for c in ("target of another image", "positions exchanged within cells", "EEG tokens of another image")] + [
        (f"{a}, target without its global part", f"{b}, target without its global part") for a, b in (("S2", "S0"), ("S2", "S2-4"), ("S2", coarse))]
    out: dict[str, Any] = {"schema": "stage8_5_eval_v1", "zero_sealed_access": True, "timings_ms": ages, "cohort": held["report"], "gallery": n, "coarse_reference": coarse,
                           "true_global_ridge": ridge, "results": {}, "quality": {}}
    for name, on in cohorts(lab, rows).items():
        on = torch.as_tensor(on)
        cut = {a: {k: v[:, on] for k, v in s.items() if k != "grid"} for a, s in scores.items()}
        values = {a: image_values(s, ages, stim.cpu()[on], n) for a, s in cut.items()}
        for arm in ARMS:
            runs = [v for k, v in values.items() if k == arm or k.startswith(f"{arm} seed ") and "," not in k]
            if len(runs) > 1:
                values[f"{arm}, mean of seeds"] = {k: torch.stack([r[k] for r in runs]).mean(0) for k in runs[0]}
        some = values if name == "all" else {k: v for k, v in values.items() if k in ("S0", "S1a", "S1", "S2-4", "S2", "S2-8", coarse, CUT, PROJECTED)}
        extra = [("S2, mean of seeds", "S2-4, mean of seeds"), ("S2, mean of seeds", "S0"), ("S2-4, mean of seeds", "S0")]
        out["results"][name] = {"rows": int(on.sum()), "images": len(stim.cpu()[on].unique())} | compare(some, pairs + extra)
    for a, s in scores.items():
        if a in m["statistical_gain"]:
            out["quality"][a] = quality(s, m["statistical_gain"][a], ages)

    stress = held["stress"]
    at = bank.at(stress["image"])
    s = measure(lab, stress, STRESS, {k: fields[k] for k in dict.fromkeys(("S0", "S1", "S2-4", "S2", coarse))}, bank)
    by_age = {a: {f"{k} @ {t} ms": by_image(v[k][i], at.cpu(), n) for k in ("4x4", "16x16", "within cells") for i, t in enumerate(STRESS)} for a, v in s.items()}
    out["stress"] = {"rows": len(at)} | compare(by_age, [("S1", "S0"), ("S2", "S0"), ("S2", "S2-4")])

    gallery = bank.glob - lab.global_mean
    ident = {}
    for name, readout in (("A", lab.a), ("C", lab.c)):
        q = [retrieval_scores(lab.global_native(lab.tokens(rows, a), readout) - lab.global_mean, gallery, stim) for a in PRIMARY]
        ident[name] = {k: torch.stack([v[k] for v in q]) for k in ("pairwise", "top10")}
    out["global_readout"] = {who: compare({a: {f"{k} @ {p}": by_image(v[i][:, torch.as_tensor(on, device=v.device)], stim[torch.as_tensor(on, device=v.device)], n) for k, v in d.items()
                                               for p, i in panels(PRIMARY).items()} for a, d in ident.items()}, [("C", "A")]) for who, on in cohorts(lab, rows).items() if "recording" not in who}
    write_json(lab.dir / SCORING / "evaluation.json", s710._json_safe(out))
    save_file({f"{a}|{k}": v.contiguous() for a, d in scores.items() for k, v in d.items() if k in SHOWN} | {"image": torch.as_tensor(rows["image"].copy())}, lab.dir / SCORING / "evaluation_rows.safetensors")
    _log(f"global readout: {json.dumps({a: {k: round(100 * v['mean'], 2) for k, v in d.items()} for a, d in out['global_readout'].get('Stage 8.4 presentations', out['global_readout']['all'])['scores'].items()})}")
    for a, d in out["results"]["all"]["scores"].items():
        if "," not in a:
            _log(f"{a}: " + ", ".join(f"{k} {d[f'{k} @ off-center']['mean']:.4f}/{d[f'{k} @ aligned']['mean']:.4f}" for k in ("4x4", "8x8", "16x16", "mid", "fine")))
    for a, d in out["results"]["all"]["differences"].items():
        _log(f"{a}: " + ", ".join(f"{k} {d[f'{k} @ off-center']['mean']:+.4f} [{d[f'{k} @ off-center']['low']:.4f}, {d[f'{k} @ off-center']['high']:.4f}]" for k in ("4x4", "16x16", "within cells", "fine")))


@torch.no_grad()
def replay(lab: Lab) -> None:
    """Updates every 100 ms on the clock of the recording. Every valid update is computed; events are joined afterwards.

    This scores known events. It is no detection of events without a trigger.
    """
    m, run, bank, dev = lab.manifest, lab.run, lab.held_bank, lab.run.dev
    fields = {k: v for k, v in lab.fields().items() if k in ("S0", "S1", "S2-4", "S2", m["coarse_reference"])}
    split, wanted = ("train", TRAINABLE) if TINY else ("development", ("dev_select",))
    gallery, ids, center = bank.glob - lab.global_mean, set(bank.ids.tolist()), lab.stats["center"]
    acc: dict[str, dict[str, list[torch.Tensor]]] = {"event": {}, "every update": {}}
    count = dict.fromkeys(("updates", "refused by signal quality", "far from every event", "nearest event is no scored image", "image outside the gallery", "events", "events without update", "event and phase pairs", "further updates within 50 ms"), 0)
    for i, data in run.data.items():
        by_rec: dict[int, list[Any]] = {}
        for s in run.spans[split][i]:
            by_rec.setdefault(s.rec, []).append(s)
        for r, spans in sorted(by_rec.items())[: 1 if TINY else None]:
            ev = data.rows[r]
            onset, image, role = data.events.onset[ev], data.events.image[ev], np.isin(data.events.role[ev], [ROLE[q] for q in wanted])
            if TINY:
                role &= np.isin(image, list(ids))
            if (np.diff(onset) < 0).any():
                raise ValueError("events are not in order")
            known = role & np.isin(image, list(ids))
            count["events"] += int(role.sum())
            count["image outside the gallery"] += int((role & ~known).sum())
            covered = np.zeros(len(ev), bool)
            for phase in PHASES_MS:
                start = recording_ticks(spans, phase)
                good = window_quality(data.signals[r], start)
                count["refused by signal quality"] += int((~good).sum())
                start = start[good]
                count["updates"] += len(start)
                x = torch.from_numpy(np.stack([data.signals[r][:, a : a + WINDOW // 5] for a in start // 5])).float()
                tokens = s84.encode(run, x, np.full(len(start), i))
                # inference is complete for every update before any event is looked at
                near = nearest_tick(onset, start + WINDOW, CENTRE, NEAR)
                far = nearest_event(onset, start + WINDOW, CENTRE, FAR)
                covered |= near >= 0
                count["far from every event"] += int((far < 0).sum())
                count["nearest event is no scored image"] += int((~known[far[far >= 0]]).sum())
                e = np.flatnonzero(known & (near >= 0))
                t = np.flatnonzero((far >= 0) & known[np.maximum(far, 0)])
                count["event and phase pairs"] += len(e)
                count["further updates within 50 ms"] += int((np.abs(start[t] + WINDOW - onset[far[t]] - CENTRE) <= NEAR).sum()) - len(e)
                pair = {"event": (near[e], e), "every update": (t, far[t])}
                for s in _slices(len(tokens)):
                    c = lab.context(tokens[s])
                    out = {k: f(c) for k, f in fields.items()}
                    g = {k: lab.global_native(tokens[s], q) - lab.global_mean for k, q in (("A", lab.a), ("C", lab.c))}
                    for name, (tick, event) in pair.items():
                        on = (tick >= s.start) & (tick < s.stop)
                        if not on.any():
                            continue
                        j, at = torch.as_tensor(tick[on] - s.start, device=dev), bank.at(image[event[on]])
                        d = acc[name]
                        for k, v in {"image": at, "presentation": torch.as_tensor(i * 1_000_000 + ev[event[on]], device=dev)}.items():
                            d.setdefault(k, []).append(v)
                        for k, v in g.items():
                            q = retrieval_scores(v[j], gallery, at)
                            for w in ("pairwise", "top10"):
                                d.setdefault(f"{k}|{w}", []).append(q[w])
                        for k, v in out.items():
                            q = spatial_scores(v[j], bank.y(at), center)
                            for w in ("4x4", "16x16", "within cells", "fine"):
                                d.setdefault(f"{k}|{w}", []).append(q[w])
            count["events without update"] += int((role & ~covered).sum())
    out = {"schema": "stage8_5_replay_v1", "zero_sealed_access": True, "stride_ms": 100, "phases_ms": PHASES_MS, "counts": count, "results": {}}
    n = len(bank.ids)
    for name, d in acc.items():
        d = {k: torch.cat(v) for k, v in d.items()}
        values: dict[str, dict[str, torch.Tensor]] = {}
        for k, v in d.items():
            if "|" in k:
                a, w = k.split("|")
                values.setdefault(a, {})[w] = by_image(v, d["image"], n, d["presentation"])
        out["results"][name] = {"updates": len(d["image"]), "presentations": len(d["presentation"].unique())} | compare(values, [("C", "A"), ("S1", "S0"), ("S2", "S0"), ("S2", "S2-4"), ("S2-4", "S0")])
        _log(f"replay {name}: {json.dumps({a: {k: round(v['mean'], 4) for k, v in q.items()} for a, q in out['results'][name]['scores'].items()})}")
    write_json(lab.dir / "replay.json", s710._json_safe(out))
    _log(f"replay counts: {count}")


def render(lab: Lab) -> None:
    """Images of the arms on the held-out rows, at 510 ms and the four off-center timings. Continues after an interruption."""
    m, bank = lab.manifest, lab.held_bank
    rows, n, names = lab.held["rows"], len(bank.ids), lab.amendment["rendered"]
    fields, stim = lab.fields(), bank.at(rows["image"])
    gains = {k: m["spatial_gain"][k.split(",")[0]] for k in names}
    store = Pieces(lab.dir / SCORING / "render", digest({"amendment": lab.amendment, "rows": {k: rows[k].tolist() for k in ("subject", "rec", "onset", "image")}, "gallery": bank.ids.tolist(),
                                                         "timings": PRIMARY, "seeds": RENDER_SEEDS, "gains": gains, "sheet": [SHEET, GRID_ROWS]}))

    def inputs(r: Rows, age: int) -> dict[str, tuple[torch.Tensor, torch.Tensor, float, float]]:
        with torch.no_grad():
            t = lab.tokens(r, age)
            c = [lab.context(t[s]) for s in _slices(len(t))]
            f = {k: torch.cat([fields[k](x) for x in c]) for k in names if k in fields}
            base = torch.cat([x["coarse"] for x in c])
            f[CUT] = enforce_zero_spatial_mean(base + expanded(pooled(f["S2"] - base, 8)))
        g = lab.global_native(t)
        return {k: (g, f[k], m["global_gain"], gains[k]) for k in names}

    if (own := store.load("own_center")) is None:
        cal = one_per_image(lab.splits["calibration"], CALIBRATION)
        got = render_rows(lab, cal, cal["onset"] + CENTRE, inputs(cal, CENTRE), lab.selection_bank, seeds=RENDER_SEEDS[:1])
        own = {f"{a}|{s}": d["global"].flatten(0, 1).mean(0) for a, q in got.items() for s, d in q.items()}
        store.save("own_center", own)
    centers = {tuple(k.split("|")): v for k, v in own.items()}

    picked = one_per_image(rows, SHEET + GRID_ROWS)
    key = lambda p: list(zip(*(p[k].tolist() for k in ("subject", "rec", "onset"))))  # noqa: E731
    chosen = {k: UNSEEN[i % len(UNSEEN)] for i, k in enumerate(sorted(key(picked), key=lambda k: hashlib.sha256(f"sheet/{k}".encode()).hexdigest()))}
    acc: dict[str, dict[str, dict[str, list[torch.Tensor]]]] = {}
    pictures: dict[str, dict[Any, torch.Tensor]] = {}
    spread: dict[str, float] = {}
    for age in PRIMARY:
        keep, end, x = np.array([chosen.get(k) == age for k in key(rows)]), rows["onset"] + age, None
        merged: dict[tuple[str, str, str], list[torch.Tensor]] = {}
        for seed in RENDER_SEEDS:
            name, first = f"{age}_{seed}", seed == RENDER_SEEDS[0]
            if (piece := store.load(name)) is None:
                x = x or inputs(rows, age)
                got = render_rows(lab, rows, end, x, bank, seeds=(seed,), direct=first, keep=keep if first else None, latents=True)
                known = identified(lab, got, stim, bank, centers)
                try:  # large and only for later analyses; the scores below do not depend on it
                    store.save(f"{name}_latents", {f"{a}|{k}": q["DiT latent"][k][0].half() for a, q in got.items() for k in ("global", "field")}, timing_ms=age, noise_seed=seed)
                except OSError as e:
                    _log(f"latents of {name} are not stored: {e}")
                piece = flat({a: {s: {k: v for k, v in d.items() if k != "field"} | known[a][s] for s, d in q.items()} for a, q in got.items()}) | {
                    k: torch.as_tensor(np.array(v)) for k, v in {**{k: rows[k] for k in ("subject", "rec", "onset", "image")}, "window end": end}.items()} | {
                    "noise key": window_keys([lab.run.names[i] for i in rows["subject"]], rows["rec"].tolist(), end[:, None], seed)[:, 0]}
                store.save(name, piece, timing_ms=age, noise_seed=seed, rows=len(end))
                _log(f"stored {name}: " + ", ".join(f"{a} {100 * float(q['DiT and RAE']['ConvNeXt pairwise'].mean()):.1f}" for a, q in known.items()))
            for k, v in piece.items():
                if "|" in k:
                    merged.setdefault(tuple(k.split("|")), []).append(v)
        for (a, s, k), v in merged.items():
            if k not in FEATURES:
                acc.setdefault(a, {}).setdefault(s, {}).setdefault(k, []).append(torch.cat(v))
            elif k == "rgb":
                pictures.setdefault(a, {}).update(zip([w for w, on in zip(key(rows), keep) if on], v[0]))
            elif k == "convnext" and s == "DiT and RAE" and age == CENTRE:
                spread[a] = diversity(v[0][0])
    coarse, at = m["coarse_reference"], panels(PRIMARY)
    pairs = [(a, b) for a in names for b in ("S0", coarse, "S2-4") if a != b] + [("S2", "S2-8"), ("S2", CUT)]
    out: dict[str, Any] = {"schema": "stage8_5_render_v2", "zero_sealed_access": True, "rows": len(stim), "gallery": n, "arms": names, "seeds": RENDER_SEEDS, "global_gain": m["global_gain"],
                           "spatial_gain": gains, "image_diversity_510": spread, "results": {}}
    for name, on in cohorts(lab, rows).items():
        on = torch.as_tensor(on)
        for p, i in at.items():
            values = {a: {f"{s}: {k}": by_image(torch.stack([v[j] for j in i])[..., on], stim.cpu()[on], n) for s, d in q.items() for k, v in d.items() if name == "all" or k in ("ConvNeXt pairwise", "DINO pairwise", "DINO top10")}
                      for a, q in acc.items()}
            out["results"].setdefault(name, {})[p] = compare(values, pairs)
    out["median_DINO_rank"] = {a: {p: float(torch.stack([q["DiT and RAE"]["DINO rank"][j] for j in i]).median()) for p, i in at.items()} for a, q in acc.items()}
    out["seeds_apart"] = {str(seed): {p: compare({a: {"ConvNeXt pairwise": by_image(torch.stack([q["DiT and RAE"]["ConvNeXt pairwise"][j][s] for j in i]), stim.cpu(), n)} for a, q in acc.items()}, [("S2", "S0")])["differences"]
                                      for p, i in at.items()} for s, seed in enumerate(RENDER_SEEDS)}
    write_json(lab.dir / SCORING / "render.json", s710._json_safe(out))
    order = sorted(key(picked), key=lambda k: hashlib.sha256(f"order/{k}".encode()).hexdigest())
    truth = {k: bank.rgb[int(bank.at(np.array([i]))[0])] for k, i in zip(key(picked), picked["image"])}
    names_of = {k: Path(lab.run.paths[f"stim-train{int(i) + 1:05d}"]).parent.name for k, i in zip(key(picked), picked["image"])}
    sheets(lab.dir / SCORING, order[:SHEET], order[SHEET:], truth, pictures, {k: {"timing_ms": chosen[k], "image": names_of[k]} for k in order})


def sheets(out: Path, order: Sequence[Any], shown: Sequence[Any], truth: Mapping[Any, torch.Tensor], pictures: Mapping[str, Mapping[Any, torch.Tensor]], info: Mapping[Any, Mapping[str, Any]]) -> None:
    """Blind sheet without truth or names, its key in a separate file, and an open grid of other images for review."""
    from PIL import Image, ImageDraw

    tile, step = 160, 176
    as_image = lambda x: Image.fromarray(x.permute(1, 2, 0).numpy()).resize((tile, tile))  # noqa: E731
    columns = 4
    sheet = Image.new("RGB", (columns * (2 * step + 24), -(-len(order) // columns) * (step + 16)), "white")
    draw, key, swapped = ImageDraw.Draw(sheet), {}, np.random.default_rng(s80.SEED).permutation(len(order)) % 2
    for j, k in enumerate(order):
        x, y = (j % columns) * (2 * step + 24), (j // columns) * (step + 16)
        pair = ("S0", "S2") if swapped[j] else ("S2", "S0")
        draw.text((x + 4, y + 1), f"{j + 1:02d}  a / b", fill="black")
        for c, arm in enumerate(pair):
            sheet.paste(as_image(pictures[arm][k]), (x + c * step, y + 14))
        key[f"{j + 1:02d}"] = {"a": pair[0], "b": pair[1], "presentation": list(k), **info[k]}
    sheet.save(out / "blind_sheet.jpg", quality=88)
    write_json(out / "blind_key.json", key)
    arms = list(pictures)
    grid = Image.new("RGB", ((1 + len(arms)) * step, 16 + len(shown) * step), "white")
    draw = ImageDraw.Draw(grid)
    for c, a in enumerate(("shown image", *arms)):
        draw.text((c * step + 4, 2), a, fill="black")
        for r, k in enumerate(shown):
            grid.paste(as_image(truth[k] if c == 0 else pictures[a][k]), (c * step, 16 + r * step))
    grid.save(out / "review_grid.jpg", quality=88)


# ---------------------------------------------------------------------------
# Decision
# ---------------------------------------------------------------------------


def decide(m: Mapping[str, Any], margin: float, ev: Mapping[str, Any], re: Mapping[str, Any], subjects: Sequence[str]) -> tuple[dict[str, Any], str]:
    """Every gate from the saved results, and the recommended path. `margin`: lowest accepted bound of the layout difference to S0."""
    coarse, t = m["coarse_reference"], m["thresholds"]
    d = lambda who, k, a, b: ev["results"][who]["differences"][f"{a} - {b}"][k]  # noqa: E731
    r = lambda who, p, k, a, b: re["results"][who][p]["differences"][f"{a} - {b}"][f"DiT and RAE: {k}"]  # noqa: E731
    gates: dict[str, Any] = {}
    e, g = d("all", "4x4 @ off-center", "S1", "S1a"), d("all", "4x4 @ aligned", "S1", "S1a")
    gates["varied timing helps the coarse head"] = {"passed": e["low"] > 0 and g["mean"] >= -t["aligned_4x4_cosine_loss"], "off-center": e, "aligned": g}
    e, each = d("all", "within cells @ off-center", "S2", "S2-4"), [d(s, "within cells @ off-center", "S2", "S2-4")["mean"] for s in subjects]
    b = d("all", "16x16 @ off-center", "S2", coarse)
    detail = e["low"] > 0 and min(each) > 0 and b["low"] > 0
    gates["native prediction recovers added detail"] = {"passed": detail, "within cells, S2 - S2-4": e, "per subject": dict(zip(subjects, each)), f"16x16, S2 - {coarse}": b}
    e = d("all", "fine @ off-center", "S2", "S2-8")
    use = {"right layout": d("all", "right layout, not mirrored @ off-center", "S2", "S2-8")} | {k: r("all", "off-center", k, "S2", "S2-8") for k in ("ConvNeXt pairwise", "luminance layout")}
    native = e["low"] > 0 and any(v["low"] > 0 for v in use.values())
    gates["16x16 rather than 8x8"] = {"passed": native, "native superiority": "confirmed" if native else "unconfirmed", "fine band, S2 - S2-8": e, "use, S2 - S2-8": use,
                                       "diagnostics, fine band": {f"S2 - {k}": d("all", "fine @ off-center", "S2", k) for k in (CUT, PROJECTED)}}
    p = {}
    for arm in (a for a in m["rendered"] if a != "S0" and "," not in a):  # S2-8 is a control and no candidate
        gain, aligned, top, layout = r("all", "off-center", "ConvNeXt pairwise", arm, "S0"), r("all", "aligned", "ConvNeXt pairwise", arm, "S0"), r("all", "off-center", "DINO top10", arm, "S0"), r("all", "off-center", "luminance layout", arm, "S0")
        each, coarse_loss = [r(s, "off-center", "ConvNeXt pairwise", arm, "S0")["mean"] for s in subjects], d("all", "4x4 @ aligned", arm, "S0")
        guards = {"aligned ConvNeXt": aligned["low"] > t["aligned_convnext_lower_bound"], "off-center top 10": top["low"] > t["top10_lower_bound"], "aligned 4x4 cosine": coarse_loss["mean"] >= -t["aligned_4x4_cosine_loss"],
                  "layout": layout["low"] > margin}  # C is identical by construction; its checksum is part of the manifest
        better = arm != "S2" or (detail and native and (coarse == "S0" or r("all", "off-center", "ConvNeXt pairwise", "S2", coarse)["low"] > 0))
        p[arm] = {"passed": gain["mean"] >= t["convnext_gain"] and gain["low"] > 0 and min(each) > 0 and all(guards.values()) and better, "off-center ConvNeXt, minus S0": gain,
                  "per subject": dict(zip(subjects, each)), "aligned ConvNeXt, minus S0": aligned, "off-center top 10, minus S0": top, "aligned 4x4 cosine, minus S0": coarse_loss, "luminance layout, minus S0": layout, "guards": guards}
    others = {a: q["off-center ConvNeXt, minus S0"]["p"] for a, q in p.items() if a != "S2"}
    for a, v in (holm_bonferroni_adjust(others) if others else {}).items():
        p[a]["p after Holm"] = v
        p[a]["passed"] = p[a]["passed"] and v < 0.05
    gates["promotion"] = p
    return gates, "S2" if p["S2"]["passed"] else next((a for a in sorted(p, key=lambda a: -p[a]["off-center ConvNeXt, minus S0"]["mean"]) if p[a]["passed"]), "S0")


def report(lab: Lab) -> None:
    """Decision and figure from the saved results. No model is loaded."""
    out = lab.dir / SCORING
    read = lambda p: json.loads(p.read_text())  # noqa: E731
    m, ev, re = read(lab.dir / "decision_manifest.json"), read(out / "evaluation.json"), read(out / "render.json")
    gates, chosen = decide(m, read(out / "amendment.json")["layout_lower_bound"], ev, re, [s for s in lab.args.subjects if s in ev["results"]])
    write_json(out / "decision.json", s710._json_safe({"schema": "stage8_5_result_v2", "zero_sealed_access": True, "coarse_reference": m["coarse_reference"], "gates": gates, "recommended_spatial_path": chosen}))
    _log(f"recommended spatial path: {chosen}; gates: " + json.dumps({k: v["passed"] if "passed" in v else {a: q["passed"] for a, q in v.items()} for k, v in gates.items()}))
    figure(out, ev, re, read(lab.dir / "oracle.json"))


def figure(out: Path, ev: Mapping[str, Any], re: Mapping[str, Any], oracle_: Mapping[str, Any]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 4, figsize=(23, 5.2), constrained_layout=True)
    color = {"S0": "tab:gray", "S0C": "tab:olive", "S1a": "tab:orange", "S1": "tab:red", "S2-4": "tab:cyan", "S2-8": "tab:green", "S2": "tab:blue"}
    s = ev["results"]["all"]["scores"]
    ages = sorted(ev["timings_ms"])
    for a, c in color.items():
        ax[0].plot(ages, [s[a][f"16x16 @ {t} ms"]["mean"] for t in ages], "o-", color=c, label=a)
    ax[0].set(title="Spatial cosine on the 16x16 grid, held-out recordings", xlabel="Window end after onset (ms)", ylabel="Cosine with the true field")
    parts = ("4x4", "mid", "fine")
    for j, (a, c) in enumerate(color.items()):
        v = [s[a][f"{k} @ off-center"] for k in parts]
        ax[1].errorbar(np.arange(3) + 0.1 * (j - 3), [q["mean"] for q in v], [[q["mean"] - q["low"] for q in v], [q["high"] - q["mean"] for q in v]], fmt="o", color=c, label=a, capsize=2)
    ax[1].set_xticks(range(3), ["4x4", "4x4 to 8x8", "8x8 to 16x16"])
    ax[1].set(title="Detail by band, off-center timings", ylabel="Cosine")
    o = oracle_["results"]["off-center"]["scores"]
    names = [n for n in o]
    for key, mark in (("RAE only: ConvNeXt pairwise", "x"), ("DiT and RAE: ConvNeXt pairwise", "o")):
        ax[2].plot([100 * o[n][key]["mean"] for n in names], range(len(names))[::-1], mark, label=key.split(":")[0])
    ax[2].set_yticks(range(len(names))[::-1], names, fontsize=8)
    ax[2].set(title="What the renderer can use (training images)", xlabel="ConvNeXt pairwise (%)")
    stages = ("composed latent", "DiT latent", "DiT and RAE")
    for a in re["arms"]:
        for p, style in (("off-center", "o--"), ("aligned", "o-")):
            ax[3].plot(stages, [100 * re["results"]["all"][p]["scores"][a][f"{q}: DINO pairwise"]["mean"] for q in stages], style, color=color.get(a, "k"), label=f"{a}, {p}")
    ax[3].set(title="Global identity along the image path", ylabel="DINO pairwise (%)")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    fig.savefig(out / "spatial.png", dpi=100)
    plt.close(fig)


PHASES: dict[str, Callable[[Lab], None]] = {"preflight": preflight, "cache": cache, "oracle": oracle, "train": train, "select": select, "evaluate": evaluate, "replay": replay, "render": render, "report": report}


def main() -> None:
    args = s710.parse_args(PHASES, s80.W / "stage8_5", s80.W / "stage8_0", __doc__)
    args.subjects, args.smoke = list(s710.STAGE7_1_TRAIN_SUBJECTS)[:2], True  # the shared loader reads `smoke` as "two subjects"
    if TINY and not any(k in args.out_dir.name for k in ("tiny", "smoke")):
        args.out_dir = args.out_dir.with_name(args.out_dir.name + "_smoke")
    lab = Lab(args)
    for name in args.phases:
        t0 = time.time()
        PHASES[name](lab)
        torch.cuda.empty_cache()
        _log(f"{name} finished in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
