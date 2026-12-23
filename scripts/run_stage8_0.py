#!/usr/bin/env python3
"""Stage 8.0 INMORTAL v1 — sequence inventory, causal cache, end-to-end pilot and live stream (part of `pilot`).

    python scripts/run_stage8_0.py --phases inventory cache targets pilot --smoke

`inventory` reads metadata of all participants. `cache` downloads recordings that are not on the volume one per worker and
keeps only their compact signals. `--smoke` = sub-01 and sub-02. This runner measures the full training budget; it does not spend it.
"""

from __future__ import annotations

import copy
import json
import multiprocessing as mp
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import run_stage7_10 as s710  # sets thread limits and sys.path before torch is used
import run_stage7_12 as s712
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from prepare_things_eeg2 import _published_sizes, download_ranged
from safetensors.torch import load_file, save_file

from mindseye.cache import digest, sha256_file, write_json
from mindseye.datasets.things_eeg2 import SOURCE
from mindseye.stage5_ubm import ClipLoss, TargetStandardScaler
from mindseye.stage6_2_rae import set_ubm_lora_trainable
from mindseye.stage7_05_dit import compute_effective_rank
from mindseye.stage7_10_spatial import RidgeProbe, spatial_to_dct15
from mindseye.stage7_12_retention import EVAL_ROLES, ROLE, TRAINABLE
from mindseye.stage7_1_unified_base import partition_mapper_holdout_ids
from mindseye.stage7_targets import decompose_dino_patches, pool_spatial_residuals
from mindseye.stage8_inmortal import (
    MODES, ImageLevel, Inmortal, InmortalConfig, Mode, RepeatMemory, State, corrupt, draw_noise, rollout, sequence_losses,
)
from mindseye.stage8_stream import (
    EVAL_PROTECTED, MIN_AGE, STRIDE, WINDOW, CausalPreprocessor, Recordings, Sequence8, batches, clean_spans, collate,
    eval_recordings, make_sequences, span_report,
)

W, DIM, N_IMAGES = s710.W, s710.DIM, s712.N_IMAGES
SEED = 20261222
HISTORY_MS = 10_000  # causal scaling needs 10 s of signal first
CACHE_WORKERS = 6
WARMUP_EPOCHS = 2
TINY = "STAGE8_TINY" in os.environ  # every code path on a handful of sequences
ONLINE_BATCHES = 8 if TINY else 160  # pilot only: enough to measure cost, gradients and stability


def _log(msg: str) -> None:
    print(f"[Stage8.0 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 1. Contiguous-sequence inventory: metadata only
# ---------------------------------------------------------------------------


def inventory(args: Any) -> None:
    roles, subjects = s712.image_roles(args), list(s710.STAGE7_1_TRAIN_SUBJECTS)
    policies = {
        "train": (EVAL_ROLES, TRAINABLE, "train"), "development": (EVAL_PROTECTED, ("dev_select",), "eval"),
        "train_without_held_recordings": (EVAL_ROLES, TRAINABLE, "all"), "no_isolation_upper_bound": ((), TRAINABLE, "all"),
    }
    out: dict[str, dict[str, Any]] = {k: {} for k in policies}
    per_image = {k: np.zeros(N_IMAGES, np.int64) for k in policies}
    universe: dict[str, set[str]] = {}
    held: dict[str, list[str]] = {}
    for s in subjects:
        ev, info = s712.load_events(args, s, roles)
        universe[s] = set(info["image_paths"])
        ev_recs = eval_recordings(ev)
        held[s] = ["/".join(info["recordings"][r]) for r in ev_recs]
        every = np.unique(ev.rec).tolist()
        recs = {"eval": ev_recs, "train": [r for r in every if r not in ev_recs], "all": every}
        for k, (protected, supervised, which) in policies.items():
            out[k][s], n = span_report(ev, clean_spans(ev, protected, recs[which], HISTORY_MS), supervised, N_IMAGES)
            per_image[k] += n
        _log(f"{s}: train {out['train'][s]['supervised_updates']} development {out['development'][s]['supervised_updates']}")
    shown = set.union(*universe.values())
    trainable = {i for i in shown if roles.get(i) not in EVAL_ROLES}
    index = lambda ids: [int(i.removeprefix("stim-train")) - 1 for i in ids]  # noqa: E731
    unused = index(i for i in trainable if i not in roles)
    totals = {}
    for k, rep in out.items():
        add = lambda f: {n: sum(r[f][n] for r in rep.values()) for n in next(iter(rep.values()))[f]}  # noqa: B023, E731
        num = ("segments", "updates", "supervised_updates", "supervised_updates_after_two", "reserved_samples_inside")
        totals[k] = {n: sum(r[n] for r in rep.values()) for n in num} | {
            n: add(n) for n in ("supervised_by_role", "segments_with_at_least", "updates_in_segments_of_at_least")} | {
            "longest": max(r["longest"] for r in rep.values()), "images": int((per_image[k] > 0).sum()),
            "unused_images": int((per_image[k][unused] > 0).sum())}
        _log(f"{k}: {totals[k]}")
    if totals["train"]["reserved_samples_inside"] or totals["development"]["reserved_samples_inside"]:
        raise ValueError("a retained window contains reserved samples")
    write_json(args.out_dir / "sequence_inventory.json", {
        "schema": "stage8_0_sequences_v1", "zero_sealed_access": True, "roles": dict(Counter(roles.values())),
        "identity_universe": {
            "definition": "every image shown to any participant, minus reserved and sealed images",
            "shown_to_any": len(shown), "shown_to_all": len(set.intersection(*universe.values())),
            "trainable": len(trainable), "previously_unused": len(unused), "digest": digest(sorted(trainable))},
        "timing_ms": {"window": WINDOW, "stride": STRIDE, "target_age": [230, 500], "reserved_response": [0, 500]},
        "held_recordings": held, "totals": totals, "per_subject": out,
    })


# ---------------------------------------------------------------------------
# 2. Compact causal cache: one recording at a time, no overlapping windows stored
# ---------------------------------------------------------------------------


def _source(args: Any, info: Mapping[str, Any], rec: int) -> Path:
    return args.things_root / "/".join(Path(info["trials"][rec]["recording_path"]).parts[-4:])


def read_volts(path: Path, trial: Mapping[str, Any]) -> np.ndarray:
    import mne

    with mne.io.read_raw_bdf(path, preload=False, verbose="error") as raw:
        if tuple(raw.ch_names) != tuple(trial["channels"]) or raw.info["sfreq"] != trial["sfreq"] or raw.n_times < trial["n_samples"]:
            raise ValueError(f"{path.name} differs from the manifest")
        return raw.get_data(stop=trial["n_samples"])


def preprocessor(contract: Mapping[str, Any]) -> CausalPreprocessor:
    return CausalPreprocessor(63, band_hz=tuple(contract["filter_hz"]), notch_hz=contract["notch_hz"], clamp=contract["clamp"])


def _cache_recording(job: Mapping[str, Any]) -> dict[str, float]:
    t0, path = time.time(), Path(job["bdf"])
    if job["download"]:  # verified by its published digest; the raw file is removed once its compact signal exists
        path = Path(job["download"]) / job["relative"]
        download_ranged(SOURCE, Path(job["download"]), job["relative"], job["size"])
    x = read_volts(path, job["trial"])
    t1 = time.time()
    y = preprocessor(job["contract"])(x)
    partial = Path(job["out"]).with_suffix(".partial")
    save_file({"x": torch.from_numpy(y).to(torch.float16)}, partial)
    partial.replace(job["out"])
    if job["download"]:
        path.unlink()
    return {"read_s": t1 - t0, "process_s": time.time() - t1, "bytes": Path(job["out"]).stat().st_size, "minutes": x.shape[1] / 60_000}


def cache(args: Any) -> None:
    root = args.scratch / "causal"
    root.mkdir(parents=True, exist_ok=True)
    roles, jobs = s712.image_roles(args), []
    for s in args.subjects:
        ev, info = s712.load_events(args, s, roles)
        for r in np.unique(ev.rec).tolist():
            out = root / f"{s}_{r:02d}.safetensors"
            if not out.is_file():
                jobs.append({"bdf": str(_source(args, info, r)), "trial": info["trials"][r], "contract": info["ubm_contract"], "out": str(out)})
    for j in jobs:
        j |= {"relative": "/".join(Path(j["bdf"]).parts[-4:]), "download": None if Path(j["bdf"]).is_file() else str(args.scratch / "raw")}
    remote = [j for j in jobs if j["download"]]
    if remote:
        sizes = _published_sizes(SOURCE, [j["relative"] for j in remote])
        for j in remote:
            j["size"] = sizes[j["relative"]]
        _log(f"downloading {len(remote)} recordings, {sum(sizes.values()) / 1e9:.1f} GB, at most {CACHE_WORKERS} raw files at a time")
    t0, stats = time.time(), []
    with ProcessPoolExecutor(CACHE_WORKERS, mp_context=mp.get_context("spawn")) as pool:
        for k, r in enumerate(pool.map(_cache_recording, jobs)):
            stats.append(r)
            _log(f"cached {k + 1}/{len(jobs)} {r}")
    if stats:
        write_json(args.out_dir / "cache.json", {
            "schema": "stage8_0_cache_v1", "recordings": len(stats), "wall_s": time.time() - t0, "workers": CACHE_WORKERS,
            "bytes_total": sum(r["bytes"] for r in stats), "bytes_all_180": 180 * float(np.mean([r["bytes"] for r in stats])),
            "read_s_mean": float(np.mean([r["read_s"] for r in stats])), "process_s_mean": float(np.mean([r["process_s"] for r in stats])),
            "recorded_minutes": sum(r["minutes"] for r in stats), "contract": jobs[0]["contract"],
            "filter_energy_after_ms": preprocessor(jobs[0]["contract"]).memory(),
        })


# ---------------------------------------------------------------------------
# 3. Targets, including the previously unused images
# ---------------------------------------------------------------------------


def _patches(rae: Any, rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Base RAE latent patches and the encoder's sixth hidden state, `[B, 256, 768]` and `[B, tokens, 768]`."""
    grab: list[torch.Tensor] = []
    handle = rae.model.encoder.register_forward_pre_hook(lambda m, a, k: (a, k | {"output_hidden_states": True}), with_kwargs=True)
    keep = rae.model.encoder.register_forward_hook(lambda m, a, out: grab.append(out.hidden_states[6].float()))
    try:
        z = rae._encode_rgb(rgb).float()
    finally:
        handle.remove()
        keep.remove()
    return z.flatten(2).transpose(1, 2), grab[0]


def build_targets(args: Any) -> None:
    from mindseye.generation.recovery_rae import RecoveryRAE
    from mindseye.stage7_2_dual_teacher import load_atm_clip_index

    ctx, roles = s710.load_context(args, load_l06=True), s712.image_roles(args)
    paths: dict[str, str] = {}
    for s in s710.STAGE7_1_TRAIN_SUBJECTS:  # independent of what sub-01 saw
        paths |= s712.load_events(args, s, roles)[1]["image_paths"]
    unused = sorted(i for i in paths if i not in roles)
    banked = sorted(i for i, r in roles.items() if r in ("train_fit", "dev_select"))
    rows, bank = ctx.bank_rows(banked), ctx.bank
    l06_file = next(p for d in ("stage7_4d_direct_l12", "stage7_4d", "stage7_6b_repair/run", "stage7_6b_repair")
                    if (p := W / d / "bank/l06_spatial_4x4.safetensors").is_file())
    l06_all = load_file(str(l06_file))["l06_spatial_4x4"]
    if len(l06_all) != len(bank["image_ids"]):
        raise ValueError(f"{l06_file} does not match the bank")
    have = {"global": bank["l12_global"][rows], "spatial": ctx.dct_targets(banked), "l06_global": bank["l06_global"][rows],
            "l06_spatial": l06_all[rows].float()}

    rae, pos = RecoveryRAE("base", device=str(ctx.device)).load(), bank["l12_train_position_mean"].float().to(ctx.device)
    local = {i: str(args.things_root / "/".join(Path(p).parts[Path(p).parts.index("nm000232") + 1 :])) for i, p in paths.items()}

    @torch.no_grad()
    def encode(ids: Sequence[str]) -> dict[str, torch.Tensor]:
        acc: dict[str, list[torch.Tensor]] = {k: [] for k in have}
        for i in range(0, len(ids), 64):
            z, h6 = _patches(rae, s710.s71.load_gt_rgb_256(local, ids[i : i + 64]).to(ctx.device))
            g, sp = decompose_dino_patches(z, pos)
            _, sp6 = decompose_dino_patches(h6[:, -256:], torch.zeros_like(pos))
            for k, v in {"global": g, "spatial": spatial_to_dct15(pool_spatial_residuals(sp, (4,))[4]),
                         "l06_global": h6.mean(1), "l06_spatial": pool_spatial_residuals(sp6, (4,))[4]}.items():
                acc[k].append(v.cpu())
        return {k: torch.cat(v) for k, v in acc.items()}

    # The position mean of L06 was not stored; pooling is linear, so it is a constant offset on known images.
    known = [i for i in banked if roles[i] == "train_fit"][:: 40]
    at, ref = [banked.index(i) for i in known], encode(known)
    offset = (have["l06_spatial"][at] - ref["l06_spatial"]).mean(0)
    ref["l06_spatial"] += offset
    check = {k: float(F.cosine_similarity(ref[k].flatten(1), have[k][at].flatten(1)).min()) for k in have}
    _log(f"worst cosine with the bank on {len(known)} known images: {check}")
    if min(check.values()) < 0.995:
        raise ValueError(f"the target encoder does not reproduce the bank: {check}")
    new = encode(unused)
    new["l06_spatial"] += offset

    fit_ids = partition_mapper_holdout_ids(ctx.canon["train_fit_ids"], holdout_fraction=0.20, seed=args.train_seed)["readout_train_ids"]
    fit = [banked.index(i) for i in fit_ids]
    clip = torch.from_numpy(load_atm_clip_index(args.atm_train_pt)["features"])
    index = torch.tensor([int(i.removeprefix("stim-train")) - 1 for i in [*banked, *unused]])
    scale = {k: TargetStandardScaler.fit(v[fit].flatten(1)) for k, v in have.items()}
    scale["clip"] = TargetStandardScaler.fit(clip[index[fit]])
    if not torch.allclose(scale["global"].mean, ctx.scaler_g.mean, atol=1e-5):
        raise ValueError("global standardization differs from the pretrained head")
    out = {}
    for k in have:
        v = scale[k].transform(torch.cat([have[k].float(), new[k]]).flatten(1))
        full = torch.full((N_IMAGES, v.shape[1]), torch.nan)  # reserved images stay NaN and would break any loss
        full[index] = v
        out[k] = full
    y_clip = torch.full((N_IMAGES, clip.shape[1]), torch.nan)
    y_clip[index] = scale["clip"].transform(clip[index])
    dino = torch.cat([out["global"][:, None], out["spatial"].view(N_IMAGES, 15, DIM)], 1)
    l06 = torch.cat([out["l06_global"][:, None], out["l06_spatial"].view(N_IMAGES, 16, DIM)], 1)
    code = torch.full((N_IMAGES,), ROLE["sealed"])
    code[index] = torch.tensor([ROLE[roles.get(i, "unused")] for i in [*banked, *unused]])
    torch.save({
        "dino": dino.half(), "l06": l06.half(), "clip": y_clip.half(), "role": code, "position_mean": pos.cpu(),
        "dino_mean": torch.cat([scale["global"].mean[None], scale["spatial"].mean.view(15, DIM)]),
        "dino_scale": torch.cat([scale["global"].scale[None], scale["spatial"].scale.view(15, DIM)]),
        "train_mean": dino[index[torch.tensor([r != ROLE["dev_select"] for r in code[index]])]].float().mean(0),
        "check": check, "n_unused": len(unused), "paths": local,
    }, args.scratch / "targets.pt")
    _log(f"targets: {len(banked)} banked + {len(unused)} new images")


# ---------------------------------------------------------------------------
# 4. Pilot
# ---------------------------------------------------------------------------


class Pilot:
    """Shared models, targets and data of the training pilot and the live stream."""

    def __init__(self, args: Any, min_age: int = MIN_AGE) -> None:
        from mindseye.generation.recovery_rae import RecoveryRAE
        from mindseye.stage7_05_dit import load_rae_base_dit_and_stats, verify_base_rae_dit_compatibility

        self.args, self.cfg, self.min_age = args, InmortalConfig(), min_age
        self.ctx = s710.load_context(args)
        self.dev = self.ctx.device
        self.stack, rows, self.store, self.metas = s710.load_stack(self.ctx)
        self.position = torch.stack([rows[s].positions for s in args.subjects]).to(self.dev)
        self.affine = torch.tensor([self.stack.affine_idx[s] for s in args.subjects], device=self.dev)
        set_ubm_lora_trainable(self.stack.ubm, False)
        self.frozen = copy.deepcopy(self.stack.ubm)  # clean-window targets never move
        t = torch.load(args.scratch / "targets.pt", weights_only=True)
        self.targets = {k: t[k].to(self.dev).float() for k in ("dino", "l06", "clip")}
        self.train_mean, self.role, self.paths = t["train_mean"].to(self.dev), t["role"].numpy(), t["paths"]
        rec = torch.load(W / "stage7_10/probe_S1_ridge.pt", weights_only=True)
        weight, bias = RidgeProbe(**rec["probes"][0]).folded_linear()
        spatial = torch.nn.Linear(DIM, 15 * DIM)
        spatial.load_state_dict({"weight": weight.float(), "bias": bias.float()})

        roles = s712.image_roles(args)
        self.data, self.spans, self.info = {}, {"train": {}, "development": {}}, {}
        for i, s in enumerate(args.subjects):
            ev, info = s712.load_events(args, s, roles)
            recs, held = np.unique(ev.rec).tolist(), eval_recordings(ev)
            self.data[i] = Recordings(i, ev, {
                r: load_file(str(args.scratch / "causal" / f"{s}_{r:02d}.safetensors"))["x"].numpy() for r in recs})
            self.spans["train"][i] = clean_spans(ev, EVAL_ROLES, [r for r in recs if r not in held], HISTORY_MS, min_age=min_age)
            self.spans["development"][i] = clean_spans(ev, EVAL_PROTECTED, held, HISTORY_MS, min_age=min_age)
            self.info[i] = info
        rae = RecoveryRAE("base", device=str(self.dev)).load()
        dit, stat, _ = load_rae_base_dit_and_stats(args.dit_cache_dir, device=self.dev, dit_subpath=args.dit_subpath)
        s710.freeze_module(rae.model)
        rgb = s710.s71.load_gt_rgb_256(self.paths, [i for i, r in roles.items() if r == "train_fit"][:8])
        if not verify_base_rae_dit_compatibility(rae, stat, rgb, device=self.dev)["rae_already_dit_normalized"]:
            raise ValueError("the RAE latent is expected in DiT coordinates")
        self.image = ImageLevel(dit, rae, t["position_mean"], self.cfg)

        mean, scale = self._token_statistics()
        self.model = Inmortal(self.cfg, self.stack.head, spatial, {
            "ubm_mean": mean, "ubm_scale": scale, "dino_mean": t["dino_mean"], "dino_scale": t["dino_scale"]}).to(self.dev)
        self.model.requires_grad_(False)
        for p in (p for g in self.model.parameter_groups().values() for p in g):
            p.requires_grad_(True)
        self.contrastive = ClipLoss(norm_kind="y", temperature=False, symmetric=False).to(self.dev)
        self.generator = torch.Generator(self.dev).manual_seed(SEED)

    def sequences(self, split: str, rng: np.random.Generator | None, length: int | None) -> list[Sequence8]:
        roles = TRAINABLE if split == "train" else ("dev_select",)
        out = [q for i, d in self.data.items() for q in make_sequences(d, self.spans[split][i], roles, length=length, rng=rng, min_age=self.min_age)]
        return out[:: len(out) // 120] if TINY and length != 1 else out

    def batch(self, seqs: Sequence[Sequence8]) -> dict[str, torch.Tensor]:
        return {k: torch.from_numpy(v).to(self.dev, non_blocking=True) for k, v in collate(seqs, self.data).items()}

    def encode(self, ubm: Any, eeg: torch.Tensor, subject: torch.Tensor) -> torch.Tensor:
        with torch.autocast(self.dev.type, dtype=torch.bfloat16):
            tok = ubm.forward_tokens(eeg, self.position[subject])
            return self.stack.affine(tok.unflatten(1, (63, -1)), self.affine[subject]).flatten(1, 2).float()

    def tokens(self, ubm: Any, b: Mapping[str, torch.Tensor], eeg: torch.Tensor | None = None) -> torch.Tensor:
        """`[B, T, 63, 768]`; only live windows are encoded."""
        live, eeg = b["alive"], b["eeg"] if eeg is None else eeg
        subject = b["subject"][:, None].expand_as(live)[live]
        flat = torch.cat([self.encode(ubm, eeg[live][i : i + 512], subject[i : i + 512]) for i in range(0, len(subject), 512)])
        out = flat.new_zeros((*live.shape, 63, DIM))
        return out.index_put(torch.where(live), flat)

    def corrupted(self, b: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return corrupt(b["eeg"].flatten(0, 1), self.generator).view_as(b["eeg"])

    @torch.no_grad()
    def _token_statistics(self) -> tuple[torch.Tensor, torch.Tensor]:
        seqs = self.sequences("train", None, 1)
        pick = np.random.default_rng(SEED).choice(len(seqs), min(4096, len(seqs)), replace=False)
        x = torch.cat([self.tokens(self.frozen, self.batch([seqs[k] for k in pick[i : i + 512]]))[:, 0] for i in range(0, len(pick), 512)])
        mean = x.mean(0)
        return mean, (x - mean).pow(2).mean((0, 1)).sqrt()

    @torch.no_grad()
    def calibrate(self, seqs: Sequence[Sequence8], image: bool = True) -> None:
        """Typical DINO evidence and the locked amplitude rule (0.5 x global RMS ratio, 1.0 x spatial) on training streams."""
        dino, evidence, target = [], [], []
        for ids in batches(seqs, 256):
            b = self.batch([seqs[i] for i in ids])
            for t, (idx, up) in enumerate(self.roll(b, image=self.image if image else None)):
                on = b["supervised"][idx, t]
                dino.append(up.state.dino[on])
                evidence.append(up.state.dino_evidence[on])
                target.append(b["image"][idx, t][on])
        self.model.evidence_mean.copy_(torch.cat(evidence).mean(0))
        p, y = self.model.dino_native(torch.cat(dino)), self.model.dino_native(self.targets["dino"][torch.cat(target)])
        r = lambda v: v.pow(2).mean().sqrt()  # noqa: E731
        self.model.amplitude.copy_(torch.stack([
            self.args.g_frac * r(y[:, 0]) / r(p[:, 0]), self.args.s_frac * r(y[:, 1:]) / r(p[:, 1:])]))
        _log(f"amplitude (global, spatial): {self.model.amplitude.tolist()}")

    def roll(self, b: Mapping[str, torch.Tensor], *, mode: Mode = MODES["inmortal"], image: ImageLevel | None, seed: int = SEED,
             tokens: torch.Tensor | None = None, state: State | None = None) -> Any:
        with torch.no_grad(), torch.autocast(self.dev.type, dtype=torch.bfloat16):
            tokens = self.tokens(self.stack.ubm, b) if tokens is None else tokens
            return rollout(self.model, tokens, b["eeg"], b["alive"], image=image, mode=mode, state=state,
                           generator=torch.Generator(self.dev).manual_seed(seed))

    # -- training -----------------------------------------------------------

    def losses(self, b: Mapping[str, torch.Tensor], evidence: torch.Tensor, clean: torch.Tensor, eeg: torch.Tensor, memory: RepeatMemory,
               image: ImageLevel | None, cached: torch.Tensor | None = None) -> tuple[dict[str, torch.Tensor], Any]:
        with torch.autocast(self.dev.type, dtype=torch.bfloat16):
            ups = rollout(self.model, evidence, eeg, b["alive"], generator=self.generator, image=image, training=True, cached_image_tokens=cached)
            return sequence_losses(self.model, ups, b, clean, self.targets, self.contrastive, memory, self.generator), ups

    def gradient_table(self, losses: Mapping[str, torch.Tensor], groups: Mapping[str, Sequence[torch.nn.Parameter]]) -> dict[str, Any]:
        """Norm of every weighted loss's gradient in every parameter group."""
        out = {}
        for name, value in losses.items():
            params = [p for g in groups.values() for p in g]
            grads = iter(torch.autograd.grad(self.cfg.loss_weights[name] * value, params, retain_graph=True, allow_unused=True))
            out[name] = {k: float(sum(float(g.float().pow(2).sum()) for g in [next(grads) for _ in v] if g is not None) ** 0.5)
                         for k, v in groups.items()}
        return out


def _optimizer(cfg: InmortalConfig, groups: Mapping[str, Sequence[torch.nn.Parameter]], steps: int) -> tuple[Any, Any]:
    opt = torch.optim.AdamW([{"params": list(v), "lr": cfg.learning_rates[k], "name": k} for k, v in groups.items()], weight_decay=0.01)
    warm = max(1, round(cfg.warmup_fraction * steps))
    cosine = lambda i: 0.5 * (1 + np.cos(np.pi * min(1.0, (i - warm) / max(1, steps - warm))))  # noqa: E731
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, lambda i: (i + 1) / warm if i < warm else cosine(i))


def _peak(dev: torch.device) -> float:
    peak = torch.cuda.max_memory_allocated(dev) / 2**30
    torch.cuda.reset_peak_memory_stats(dev)
    return peak


def _backward_step(cfg: InmortalConfig, opt: Any, sched: Any, history: list[dict[str, float]], k: int,
                   losses: Mapping[str, torch.Tensor], params: Mapping[str, Sequence[torch.nn.Parameter]], phase: str) -> None:
    total = sum(cfg.loss_weights[n] * v for n, v in losses.items())
    if not torch.isfinite(total):
        raise FloatingPointError(f"{phase} batch {k}: { {n: float(v) for n, v in losses.items()} }")
    (total / cfg.accumulation).backward()
    row = {"phase": phase, "batch": k, "total": float(total)} | {n: float(v) for n, v in losses.items()}
    if (k + 1) % cfg.accumulation == 0:
        row["gradient_norm"] = float(torch.nn.utils.clip_grad_norm_([p for g in params.values() for p in g], cfg.clip))
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
    history.append(row)


def pilot(args: Any) -> None:
    t_start, run = time.time(), Pilot(args)
    m, cfg, dev, rng = run.model, run.cfg, run.dev, np.random.default_rng(SEED)
    groups = m.parameter_groups()
    lora = [p for n, p in run.stack.ubm.backbone.named_parameters() if "lora_" in n]
    report: dict[str, Any] = {
        "schema": "stage8_0_pilot_v1", "zero_sealed_access": True, "subjects": args.subjects, "config": asdict(cfg),
        "gpu": torch.cuda.get_device_name(dev), "checkpoint_sha256": sha256_file(args.checkpoint),
        "parameters": {k: sum(p.numel() for p in v) for k, v in (groups | {"lora": lora}).items()}, "setup_s": time.time() - t_start,
    }
    train = run.sequences("train", rng, cfg.sequence_length)
    dev_seqs = run.sequences("development", None, None)
    count = lambda q: {"sequences": len(q), "updates": sum(map(len, q)), "supervised": int(sum(s.supervised.sum() for s in q)),  # noqa: E731
                       "length_counts": dict(sorted(Counter(map(len, q)).items()))}
    report["data"] = {"train": count(train), "development": count(dev_seqs)}
    _log(f"data: {report['data']}")
    pick = lambda n: [train[i] for i in rng.choice(len(train), min(n, len(train)), replace=False)]  # noqa: E731
    run.calibrate(pick(600))
    report["causal_parity"] = causal_parity(run)
    report["before_training"] = evaluate(run, dev_seqs, ("stateless", "inmortal"))

    # Warmup: UBM outputs and genuine model-generated image feedback are computed once and reused.
    updates_per_batch = cfg.batch_sequences * cfg.sequence_length
    epoch_batches = list(batches(train, updates_per_batch, rng))
    memory = RepeatMemory(N_IMAGES, dev)
    steps = WARMUP_EPOCHS * len(epoch_batches) // cfg.accumulation
    opt, sched = _optimizer(cfg, groups, steps + ONLINE_BATCHES // cfg.accumulation)
    _peak(dev)
    saved = args.scratch / f"warmup_{digest([epoch_batches, report['checkpoint_sha256'], [q.start for q in train]])[:12]}.pt"
    if not saved.is_file():
        t0, store, seen = time.time(), [], 0
        for ids in epoch_batches:
            b = run.batch([train[i] for i in ids])
            x = run.corrupted(b)
            clean, bad = run.tokens(run.frozen, b), run.tokens(run.stack.ubm, b, x)
            feedback = torch.zeros((*b["alive"].shape, 16, DIM), device=dev)
            for t, (idx, up) in enumerate(run.roll(b, image=run.image, tokens=bad)):
                feedback[idx, t] = up.state.image_tokens
            store.append({"ids": ids, "eeg": x.half().cpu(), "clean": clean.half().cpu(), "bad": bad.half().cpu(), "feedback": feedback.half().cpu()})
            seen += int(b["alive"].sum())
        wall = time.time() - t0
        torch.save({"store": store, "info": {"updates": seen, "wall_s": wall, "updates_per_s": seen / wall, "peak_gib": _peak(dev),
                    "bytes": sum(v.numel() * v.element_size() for s in store for v in s.values() if torch.is_tensor(v))}}, saved)
    store, report["warmup_cache"] = torch.load(saved, weights_only=True).values()
    _peak(dev)
    _log(f"warmup cache: {report['warmup_cache']}")

    history: list[dict[str, float]] = []

    backward = lambda k, losses, params, phase: _backward_step(cfg, opt, sched, history, k, losses, params, phase)  # noqa: E731

    t0, seen, k = time.time(), 0, 0
    for epoch in range(WARMUP_EPOCHS):
        for j in rng.permutation(len(store)):
            s = {n: v.to(dev).float() if torch.is_tensor(v) else v for n, v in store[j].items()}
            b = run.batch([train[i] for i in s["ids"]])
            losses, ups = run.losses(b, s["bad"], s["clean"], s["eeg"], memory, None, cached=s["feedback"])
            if k in (0, WARMUP_EPOCHS * len(store) - 1):
                report.setdefault("gradients", {})["warmup_first" if k == 0 else "warmup_last"] = run.gradient_table(losses, groups)
            backward(k, losses, groups, "warmup")
            seen, k = seen + int(b["alive"].sum()), k + 1
        _log(f"warmup epoch {epoch}: " + _mean_line(history[-len(store):]))
    torch.cuda.synchronize(dev)
    report["warmup"] = {"epochs": WARMUP_EPOCHS, "updates_per_s": seen / (time.time() - t0), "wall_s": time.time() - t0, "peak_gib": _peak(dev)}
    _log(f"warmup training: {report['warmup']}")
    del store
    opt.zero_grad(set_to_none=True)  # drop an incomplete accumulation
    run.calibrate(pick(600))
    report["after_warmup"] = evaluate(run, dev_seqs, ("stateless", "inmortal"))

    # Genuine online rollouts: trainable LoRA, recomputed UBM features, DiT feedback generated inside the loop.
    set_ubm_lora_trainable(run.stack.ubm, True)
    groups = groups | {"lora": lora}
    opt.add_param_group({"params": lora, "lr": cfg.learning_rates["lora"] * sched.get_last_lr()[0] / cfg.learning_rates["pool"],
                         "initial_lr": cfg.learning_rates["lora"], "name": "lora"})
    sched.base_lrs.append(cfg.learning_rates["lora"])
    sched.lr_lambdas.append(sched.lr_lambdas[0])
    _peak(dev)
    fresh, timing, seen, k, t0 = [], Counter(), 0, 0, time.time()
    while k < ONLINE_BATCHES:
        if not fresh:
            train = run.sequences("train", rng, cfg.sequence_length)  # new grid offsets
            fresh = list(batches(train, updates_per_batch, rng))
        b = run.batch([train[i] for i in fresh.pop()])
        x = run.corrupted(b)
        t1 = time.time()
        with torch.no_grad():
            clean = run.tokens(run.frozen, b)
        evidence = run.tokens(run.stack.ubm, b, x)
        torch.cuda.synchronize(dev)
        t2 = time.time()
        losses, ups = run.losses(b, evidence, clean, x, memory, run.image)
        torch.cuda.synchronize(dev)
        t3 = time.time()
        if k in (0, ONLINE_BATCHES - 1):
            report["gradients"]["online_first" if k == 0 else "online_last"] = run.gradient_table(losses, groups)
            t3 = time.time()
        backward(k, losses, groups, "online")
        torch.cuda.synchronize(dev)
        timing.update(ubm=t2 - t1, rollout=t3 - t2, backward=time.time() - t3)
        seen, k = seen + int(b["alive"].sum()), k + 1
        if k % 20 == 0:
            _log(f"online {k}: " + _mean_line(history[-20:]))
    report["online"] = {"batches": k, "updates": seen, "wall_s": time.time() - t0, "updates_per_s": seen / (time.time() - t0),
                        "peak_gib": _peak(dev), "seconds": dict(timing)}
    _log(f"online training: {report['online']}")
    set_ubm_lora_trainable(run.stack.ubm, False)
    run.calibrate(pick(600))
    report["after_training"] = evaluate(run, dev_seqs, tuple(MODES), controls=True)
    report["stability"] = stability(run, train)
    report["history"] = history
    torch.save({
        "model": {n: v.cpu() for n, v in m.state_dict().items()}, "config": asdict(cfg), "parent_sha256": report["checkpoint_sha256"],
        "lora": {n: p.detach().cpu() for n, p in run.stack.ubm.backbone.named_parameters() if "lora_" in n},
    }, args.scratch / "pilot.pt")
    report["checkpoint"] = {"bytes": (args.scratch / "pilot.pt").stat().st_size, "sha256": sha256_file(args.scratch / "pilot.pt")}
    report["wall_s"] = time.time() - t_start
    write_json(args.out_dir / "pilot.json", s710._json_safe(report))
    plot(args, report)
    live_stream(args, run)


def _mean_line(rows: Sequence[Mapping[str, Any]]) -> str:
    keys = [k for k in rows[0] if k not in ("phase", "batch", "gradient_norm")]
    return " ".join(f"{k}={np.mean([r[k] for r in rows]):.4f}" for k in keys)


# ---------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------


@torch.no_grad()
def causal_parity(run: Pilot, per_subject: int = 1500) -> dict[str, Any]:
    """Old recording-wide zero-phase windows against causal windows of the same training trials, pretrained readout."""
    out: dict[str, Any] = {}
    for i, s in enumerate(run.args.subjects):
        ev, info = run.data[i].events, run.info[i]
        rows = np.flatnonzero((info["cache_row"] >= 0) & (ev.role == ROLE["train_fit"]) & (ev.onset > HISTORY_MS) & (ev.onset % 5 == 0))
        rows = rows[np.argsort(info["cache_row"][rows])][:: max(1, len(rows) // per_subject)]
        old = run.store.fetch_rows(s, "train_x", info["cache_row"][rows].tolist()).to(run.dev).float()
        new = torch.from_numpy(np.stack([run.data[i].signals[int(ev.rec[r])][:, ev.onset[r] // 5 :][:, :100] for r in rows])).to(run.dev).float()
        subject = torch.full((len(rows),), i, device=run.dev)
        y = run.targets["dino"][torch.as_tensor(ev.image[rows], device=run.dev)]
        res, tok = {}, {}
        for name, x in (("zero_phase", old), ("causal", new)):
            tok[name] = torch.cat([run.encode(run.frozen, x[j : j + 512], subject[j : j + 512]) for j in range(0, len(x), 512)])
            pooled = run.stack.head.pool(tok[name]).float()
            g = run.stack.head.reg_proj(pooled).float()
            sp = (run.model.spatial(pooled).unflatten(-1, (15, DIM)) - run.model.dino_mean[1:]) / run.model.dino_scale[1:]
            p = run.model.dino_scale * torch.cat([g[:, None], sp], 1)
            t = run.model.dino_scale * y
            c = lambda a, b: float(F.cosine_similarity((a - a.mean(0)).flatten(1), (b - b.mean(0)).flatten(1)).mean())  # noqa: E731
            res[name] = {"global_cosine": c(p[:, 0], t[:, 0]), "spatial_cosine": c(p[:, 1:], t[:, 1:]), "eeg_rms": float(x.pow(2).mean().sqrt())}
        lag = [float(F.cosine_similarity(old[:, :, : 100 - k].flatten(1), new[:, :, k:].flatten(1)).mean()) for k in range(6)]
        a, b = (t - t.mean(0) for t in tok.values())
        out[s] = res | {"trials": len(rows), "waveform_cosine_by_lag_5ms": lag, "token_cosine": float(F.cosine_similarity(a, b, -1).mean())}
    _log(f"causal parity: {out}")
    return out


@torch.no_grad()
def collect(run: Pilot, seqs: Sequence[Sequence8], mode: Mode, *, image: bool, eeg: str = "real", seed: int = SEED) -> dict[str, Any]:
    """States of every supervised update in evaluation order."""
    acc: dict[str, list[Any]] = {k: [] for k in ("dino", "image", "row", "subject", "position", "age", "generated")}
    for ids in batches(seqs, 256):
        part = [seqs[i] for i in ids]
        b = run.batch(part)
        if eeg == "removed":
            b["eeg"] = torch.zeros_like(b["eeg"])
        for t, (idx, up) in enumerate(run.roll(b, mode=mode, image=run.image if image else None, seed=seed)):
            on = b["supervised"][idx, t]
            if not on.any():
                continue
            k = idx[on]
            acc["dino"].append(up.state.dino[on])
            acc["image"].append(b["image"][k, t])
            acc["age"].append(b["age"][k, t])
            acc["subject"].append(b["subject"][k])
            acc["row"].append(torch.tensor([int(part[j].row[t]) for j in k.tolist()]))
            acc["position"].append(torch.full((len(k),), t))
            if image:
                rgb = run.image.decode(up.state.image[on])
                z = run.image.rae._encode_rgb(rgb).float().flatten(2).transpose(1, 2)
                acc["generated"].append(decompose_dino_patches(z, run.image.position_mean)[0])
    return {k: torch.cat(v) for k, v in acc.items() if v}


def score(run: Pilot, r: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    """Centered cosine and pairwise identification, one value per image first, against the images present in the streams."""
    m, y = run.model, run.targets["dino"]
    mean = run.train_mean * m.dino_scale
    pred, subject = r["dino"] * m.dino_scale, r["subject"]
    centered = pred.clone()
    for s in subject.unique():
        centered[subject == s] -= pred[subject == s].mean(0)
    ids, stim = r["image"].unique(return_inverse=True)
    gallery = y[ids] * m.dino_scale
    per = lambda v: torch.zeros(len(ids), device=v.device).index_reduce_(0, stim, v.float(), "mean", include_self=False)  # noqa: E731

    def pairwise(p: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        sim = F.normalize(p.flatten(1), dim=1) @ F.normalize(g.flatten(1), dim=1).T
        true = sim.gather(1, stim[:, None])
        return 1 - ((sim > true).sum(1) + 0.5 * ((sim == true).sum(1) - 1)) / (len(ids) - 1)

    out, detail = {"updates": len(pred), "images": len(ids)}, {}
    gc = gallery - gallery.mean(0)
    for name, sl in (("global", slice(0, 1)), ("spatial", slice(1, 16))):
        detail[f"{name}_cosine"] = per(F.cosine_similarity(centered[:, sl].flatten(1), gc[stim][:, sl].flatten(1)))
        detail[f"{name}_pairwise"] = per(pairwise(pred[:, sl] - mean[sl], gallery[:, sl] - mean[sl]))
    if "generated" in r:
        native = m.dino_mean[0] + mean[0]
        detail["reconstruction_pairwise"] = per(pairwise(r["generated"] - native, gallery[:, 0] - mean[0]))
    out |= {k: float(v.mean()) for k, v in detail.items()} | {f"{k}_se": float(v.std() / len(v) ** 0.5) for k, v in detail.items()}
    out |= {"effective_rank_global": compute_effective_rank(pred[:, 0]), "predicted_rms_over_target": float(
        (centered.pow(2).mean() / gc.pow(2).mean()).sqrt())}
    late = r["position"].to(pred.device) >= 2
    if late.any():
        out["global_cosine_after_two_updates"] = float(F.cosine_similarity(centered[late, 0], gc[stim][late, 0]).mean())
        out["global_cosine_first_update"] = float(F.cosine_similarity(centered[~late, 0], gc[stim][~late, 0]).mean())
    return out


def neighbour_profile(run: Pilot, r: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    """Cosine of the DINO state with the images shown before and after the target, by age of the target."""
    m, scale, out = run.model, run.model.dino_scale[0], {}
    pred = r["dino"][:, 0] * scale
    for s in r["subject"].unique():
        pred[r["subject"] == s] -= pred[r["subject"] == s].mean(0)
    pool = run.train_mean[0] * scale
    for lag in (-2, -1, 0, 1):
        image = np.full(len(pred), -1)
        for k, (s, row) in enumerate(zip(r["subject"].tolist(), r["row"].tolist())):
            ev, j = run.data[s].events, row + lag
            if 0 <= j < len(ev) and ev.rec[j] == ev.rec[row] and ev.image[j] >= 0 and run.role[ev.image[j]] in (
                    ROLE["train_fit"], ROLE["unused"], ROLE["dev_select"]):
                image[k] = ev.image[j]
        ok = torch.as_tensor(image >= 0, device=pred.device)
        y = run.targets["dino"][torch.as_tensor(image, device=pred.device)[ok], 0] * scale - pool
        cos, age = F.cosine_similarity(pred[ok], y), r["age"].to(pred.device)[ok]
        out[str(lag)] = {"all": float(cos.mean()), "n": int(ok.sum())} | {
            f"age_{a}_{b}": float(cos[(age >= a) & (age < b)].mean()) for a, b in ((230, 300), (300, 370), (370, 440))
            if ((age >= a) & (age < b)).any()}
    return out


def history_effects(run: Pilot, seqs: Sequence[Sequence8]) -> dict[str, Any]:
    """Persistence of earlier images and agreement between noise seeds, with the generated image fed back."""
    full, again = (collect(run, seqs, MODES["inmortal"], image=True, seed=SEED + i) for i in (0, 1))
    a, b = (v["dino"][:, 0] - v["dino"][:, 0].mean(0) for v in (full, again))
    return {"seed_reproducibility": float(F.cosine_similarity(a, b).mean()), "neighbour_profile": {
        "inmortal": neighbour_profile(run, full), "stateless": neighbour_profile(run, collect(run, seqs, MODES["stateless"], image=False))}}


def shuffled(seqs: Sequence[Sequence8], rng: np.random.Generator) -> list[Sequence8]:
    """Labels of one sequence with the EEG of another sequence of the same subject that is at least as long."""
    out = []
    for i, q in enumerate(seqs):
        pool = [k for k, o in enumerate(seqs) if k != i and o.subject == q.subject and len(o) >= len(q)]
        if pool:
            o = seqs[int(rng.choice(pool))]
            out.append(replace(q, rec=o.rec, start=o.start))
    return out


def evaluate(run: Pilot, seqs: Sequence[Sequence8], modes: Sequence[str], controls: bool = False, image: bool = True) -> dict[str, Any]:
    out = {k: score(run, collect(run, seqs, MODES[k], image=image)) for k in modes}
    if controls:
        out["shuffled_eeg"] = score(run, collect(run, shuffled(seqs, np.random.default_rng(SEED)), MODES["inmortal"], image=image))
        out["removed_eeg"] = score(run, collect(run, seqs, MODES["inmortal"], image=image, eeg="removed"))
    for k, v in out.items():
        if isinstance(v, dict) and "global_cosine" in v:
            _log(f"eval {k}: " + " ".join(f"{n}={x:.4f}" for n, x in v.items() if not n.endswith("_se")))
    return out


@torch.no_grad()
def stability(run: Pilot, seqs: Sequence[Sequence8], length: int = 240) -> dict[str, Any]:
    """Recovery after a wrong state, and state norms over one minute without a reset."""
    long = [q for q in seqs if len(q) >= 6][:128]
    b = run.batch(long)
    tok = run.tokens(run.stack.ubm, b)
    clean = run.roll(b, image=run.image, tokens=tok)
    bad = State(*(getattr(clean[0][1].state, f).roll(1, 0) for f in State.__dataclass_fields__))
    tail = {k: b[k][:, 1:] for k in ("eeg", "alive")}
    base = run.roll(tail, image=run.image, tokens=tok[:, 1:], state=clean[0][1].state)
    wrong = run.roll(tail, image=run.image, tokens=tok[:, 1:], state=bad)
    gap = lambda a, c: float((a - c).flatten(1).pow(2).mean(1).sqrt().mean() / a.flatten(1).pow(2).mean(1).sqrt().mean())  # noqa: E731
    recovery = {f: [gap(getattr(clean[0][1].state, f), getattr(bad, f))] + [
        gap(getattr(x.state, f), getattr(y.state, f)) for (_, x), (_, y) in zip(base[:5], wrong[:5])] for f in ("ubm", "dino", "image")}

    # Stress test only: windows of different segments are joined on purpose, nothing is scored.
    n = 8
    pool = [q for q in seqs if q.subject == 0]
    wins = torch.cat([run.batch([q])["eeg"][0] for q in pool[: n * length // 2]])[: n * length]
    steps = len(wins) // n
    e = wins[: n * steps].view(n, steps, 63, 100)
    s = {"eeg": e, "alive": torch.ones(n, steps, dtype=torch.bool, device=run.dev), "subject": torch.zeros(n, dtype=torch.long, device=run.dev)}
    r = lambda v: float(v.pow(2).mean().sqrt())  # noqa: E731
    ups = run.roll(s, image=run.image)
    norms = {f: [r(getattr(u.state, f)) for _, u in ups] for f in ("ubm", "dino", "image")}
    gates = {k: torch.stack([getattr(u, k).mean((0, 1)) for _, u in ups]).mean(0).tolist() for k in ("ubm_gate", "dino_gate")}
    p = torch.stack([u.persistence for _, u in ups])
    out = {
        "recovery_relative_error": recovery, "recovery_sequences": len(long), "stress_updates": steps, "stress_streams": n,
        "rms": {k: {"first": v[0], "median": float(np.median(v)), "max": max(v), "last": v[-1]} for k, v in norms.items()},
        "finite": all(np.isfinite(v).all() for v in norms.values()), "mean_gates": gates,
        "persistence": {"mean": float(p[1:].mean()), "min": float(p[1:].min()), "max": float(p[1:].max())}, "rms_trace": norms,
    }
    _log(f"stability: { {k: v for k, v in out.items() if k != 'rms_trace'} }")
    return out


def plot(args: Any, rep: Mapping[str, Any]) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6), dpi=130)
    total = [r["total"] for r in rep["history"]]
    ax[0].plot(total, lw=0.4, color="#9ecae1")
    ax[0].plot(np.convolve(total, np.ones(25) / 25, "valid"), color="#08519c")
    ax[0].axvline(sum(r["phase"] == "warmup" for r in rep["history"]), color="k", ls="--", lw=0.8)
    ax[0].set(title="Weighted training loss (dashed: online phase starts)", xlabel="batch")
    for k, v in rep["stability"]["rms_trace"].items():
        ax[1].plot(np.array(v) / v[0], label=k)
    ax[1].set(title="State RMS without resets, relative to update 0", xlabel="update (4 per second)")
    ax[1].legend()
    for k, v in rep["stability"]["recovery_relative_error"].items():
        ax[2].plot(v, marker="o", label=k)
    ax[2].set(title="Error left after a wrong state is injected", xlabel="updates since injection", ylim=(0, None))
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(args.out_dir / "pilot.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Live stream: raw 1000 Hz chunks in, one image every 250 ms
# ---------------------------------------------------------------------------


@torch.no_grad()
def live_stream(args: Any, run: Pilot) -> None:
    """Play one held-out recording in 250 ms chunks and generate an image after each, with no access to any target."""
    i, span = max(((i, s) for i, v in run.spans["development"].items() for s in v), key=lambda q: q[1].updates())
    info, ev, dev, m = run.info[i], run.data[i].events, run.dev, run.model
    x = read_volts(_source(args, info, span.rec), info["trials"][span.rec])[:, : span.stop]
    pre, ring, worst = preprocessor(info["ubm_contract"]), np.zeros((63, 0), np.float32), 0.0
    subject, yes = torch.tensor([i], device=dev), torch.ones(1, dtype=torch.bool, device=dev)
    generator = torch.Generator(dev).manual_seed(SEED)
    frames: list[tuple[int, torch.Tensor]] = []
    times: list[dict[str, float]] = []
    state = State.empty(1, dev)

    def update(window: np.ndarray, state: State) -> tuple[State, torch.Tensor, dict[str, float]]:
        t = [time.perf_counter()]
        tick = lambda: (torch.cuda.synchronize(dev), t.append(time.perf_counter()))  # noqa: E731
        eeg = torch.from_numpy(window[None]).to(dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            tok = run.encode(run.stack.ubm, eeg, subject)
            tick()
            up = m.step(tok, eeg, state, own=yes, higher=yes, image=run.image, noise=draw_noise(1, dev, generator, image=True))
        tick()
        rgb = run.image.decode(up.state.image)
        tick()
        return up.state, rgb[0].cpu(), dict(zip(("ubm", "levels_and_dit", "decode"), np.diff(t) * 1000))

    for _ in range(5):  # compile and allocate before timing
        update(np.random.default_rng(0).normal(size=(63, 100)).astype(np.float32), State.empty(1, dev))
    first_end = span.start + WINDOW
    cuts = [0, *range(first_end % STRIDE, span.stop + 1, STRIDE)]
    for a, b in zip(cuts[:-1], cuts[1:]):
        t0 = time.perf_counter()
        ring = np.concatenate([ring, pre(x[:, a:b])], 1)[:, -WINDOW // 5 :]
        filter_ms = 1000 * (time.perf_counter() - t0)
        if b < first_end:
            continue  # the filter runs all the time, the generative state only inside the clean segment
        cached = run.data[i].signals[span.rec][:, (b - WINDOW) // 5 : b // 5].astype(np.float32)
        worst = max(worst, float(np.abs(cached - ring).max()))
        state, rgb, ms = update(ring, state)
        frames.append((b, rgb))
        times.append({"filter": filter_ms} | ms)
    total = np.array([sum(t.values()) for t in times])
    shown = []
    for b, _ in frames:
        on = np.flatnonzero((ev.rec == span.rec) & (ev.onset <= b - 230))[-1]
        image = int(ev.image[on])
        ok = image >= 0 and b - ev.onset[on] <= WINDOW and run.role[image] in (ROLE["train_fit"], ROLE["unused"], ROLE["dev_select"])
        shown.append(f"stim-train{image + 1:05d}" if ok else None)
    write_json(args.out_dir / "live_stream.json", {
        "schema": "stage8_0_live_v1", "zero_sealed_access": True, "subject": args.subjects[i], "recording": "/".join(info["recordings"][span.rec]),
        "updates": len(frames), "gpu": torch.cuda.get_device_name(dev), "first_image_after_ms_of_eeg": WINDOW,
        "max_difference_from_cached_eeg": worst, "ms": {k: float(np.mean([t[k] for t in times])) for k in times[0]},
        "total_ms": {"mean": float(total.mean()), "max": float(total.max())}, "budget_ms": STRIDE, "real_time": bool(total.max() < STRIDE),
        "peak_gib": _peak(dev), "targets": shown,
    })
    _log(f"live stream: {len(frames)} updates, {total.mean():.0f} ms mean, {total.max():.0f} ms max, EEG difference {worst:.2g}")
    n = min(len(frames), 14)
    fig, axes = plt.subplots(2, n, figsize=(1.5 * n, 3.6), dpi=130, squeeze=False)
    for k in range(n):
        if shown[k]:
            axes[0, k].imshow(s710.s71.load_gt_rgb_256(run.paths, [shown[k]])[0].permute(1, 2, 0).numpy())
        axes[1, k].imshow(frames[k][1].permute(1, 2, 0).numpy())
        axes[0, k].set_title(f"{(frames[k][0] - span.start) / 1000:.2f} s", fontsize=8)
        for a in axes[:, k]:
            a.set_xticks([]), a.set_yticks([])
    axes[0, 0].set_ylabel("shown"), axes[1, 0].set_ylabel("generated")
    fig.tight_layout()
    fig.savefig(args.out_dir / "live_stream.jpg")
    plt.close(fig)


@torch.no_grad()
def alignment(args: Any) -> None:
    """Which image does a window describe? Cosine of the stateless DINO state with every image, by time since its onset."""
    run, rng, out = Pilot(args), np.random.default_rng(SEED), {}
    seqs = run.sequences("train", rng, 8) + run.sequences("development", None, None)
    names = {ROLE[r]: r for r in ("train_fit", "unused", "dev_select")}
    edges = np.arange(0, 1001, 50)
    for label in ("pretrained", "pilot"):
        if label == "pilot":
            saved = torch.load(args.scratch / "pilot.pt", weights_only=True)
            run.model.load_state_dict(saved["model"])
            for n, p in run.stack.ubm.backbone.named_parameters():
                if n in saved["lora"]:
                    p.copy_(saved["lora"][n])
        scale, acc = run.model.dino_scale[0], []
        pool = run.train_mean[0] * scale
        for ids in batches(seqs, 512):
            part = [seqs[i] for i in ids]
            for t, (idx, up) in enumerate(run.roll(run.batch(part), mode=MODES["stateless"], image=None)):
                acc.append((up.state.dino[:, 0].half(), [(part[j].subject, part[j].rec, part[j].start + t * STRIDE + WINDOW) for j in idx.tolist()]))
        pred, where = torch.cat([a for a, _ in acc]).float() * scale, np.array([w for _, v in acc for w in v])
        for s in np.unique(where[:, 0]):
            k = torch.as_tensor(where[:, 0] == s, device=run.dev)
            pred[k] -= pred[k].mean(0)
        pairs = []
        for k, (s, rec, end) in enumerate(where.tolist()):
            ev, rows = run.data[s].events, run.data[s].rows[rec]
            on = ev.onset[rows]
            for r in rows[np.searchsorted(on, end - edges[-1], "right") : np.searchsorted(on, end, "right")]:
                if run.role[ev.image[r]] in names and ev.image[r] >= 0:
                    pairs.append((k, ev.image[r], end - ev.onset[r], run.role[ev.image[r]]))
        k, image, age, role = np.array(pairs).T
        cos = torch.cat([F.cosine_similarity(pred[k[i : i + 8192]], run.targets["dino"][image[i : i + 8192], 0] * scale - pool)
                         for i in range(0, len(k), 8192)]).cpu().numpy()
        out[label] = {name: [{"age_ms": [int(a), int(b)], "n": int(m.sum()), "cosine": float(cos[m].mean()), "se": float(cos[m].std() / m.sum() ** 0.5)}
                             for a, b in zip(edges[:-1], edges[1:]) if (m := (role == c) & (age >= a) & (age < b)).sum() > 30]
                      for c, name in names.items()}
        for name, v in out[label].items():
            _log(f"alignment {label} {name}: " + " ".join(f"{q['age_ms'][0]}:{q['cosine']:.4f}" for q in v))
    history = history_effects(run, run.sequences("development", None, None))
    _log(f"history effects: {history}")
    write_json(args.out_dir / "alignment.json", {
        "schema": "stage8_0_alignment_v1", "zero_sealed_access": True, "subjects": args.subjects,
        "definition": "centered global cosine between the stateless DINO state and images whose onset lies `age_ms` before the window end", **out, "history_effects": history})
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), dpi=130, sharey=True)
    for a, (label, rep) in zip(ax, out.items()):
        for name, v in rep.items():
            a.errorbar([np.mean(q["age_ms"]) for q in v], [q["cosine"] for q in v], [q["se"] for q in v], marker="o", ms=3, label=name)
        a.axvspan(230, 430, color="k", alpha=0.08)
        a.axhline(0, color="k", lw=0.6)
        a.set(title=f"{label} model (grey: age of the training target)", xlabel="time from image onset to window end (ms)")
    ax[0].set_ylabel("global DINO cosine")
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(args.out_dir / "alignment.png")
    plt.close(fig)


def timing(args: Any) -> None:
    """Target-age rules 230 vs 500 ms, warmup training only (no DiT image feedback), identical budget and seed."""
    out: dict[str, Any] = {"schema": "stage8_0_timing_v1", "zero_sealed_access": True, "subjects": args.subjects}
    for min_age in (230, 500):
        t0, run = time.time(), Pilot(args, min_age=min_age)
        cfg, dev, rng = run.cfg, run.dev, np.random.default_rng(SEED)
        groups = run.model.parameter_groups()
        train = run.sequences("train", rng, cfg.sequence_length)
        dev_seqs = run.sequences("development", None, None)
        pick = lambda n: [train[i] for i in rng.choice(len(train), min(n, len(train)), replace=False)]  # noqa: E731
        count = lambda q: {"sequences": len(q), "updates": int(sum(map(len, q))), "supervised": int(sum(q.supervised.sum() for q in q))}  # noqa: E731
        row: dict[str, Any] = {"min_age_ms": min_age, "train": count(train), "development": count(dev_seqs)}
        run.calibrate(pick(600), image=False)
        row["before"] = evaluate(run, dev_seqs, ("stateless", "recurrent"), image=False)
        updates_per_batch = cfg.batch_sequences * cfg.sequence_length
        epoch_batches = list(batches(train, updates_per_batch, rng))
        opt, sched = _optimizer(cfg, groups, WARMUP_EPOCHS * len(epoch_batches) // cfg.accumulation)
        memory, history, t1, seen, k = RepeatMemory(N_IMAGES, dev), [], time.time(), 0, 0
        _peak(dev)
        for epoch in range(WARMUP_EPOCHS):
            for j in rng.permutation(len(epoch_batches)):
                b = run.batch([train[i] for i in epoch_batches[j]])
                x = run.corrupted(b)
                with torch.no_grad():
                    clean = run.tokens(run.frozen, b)
                evidence = run.tokens(run.stack.ubm, b, x)
                losses, ups = run.losses(b, evidence, clean, x, memory, None)
                if k == 0:
                    row["gradients_first"] = run.gradient_table(losses, groups)
                _backward_step(cfg, opt, sched, history, k, losses, groups, "warmup")
                seen, k = seen + int(b["alive"].sum()), k + 1
            _log(f"timing {min_age} ms warmup epoch {epoch}: " + _mean_line(history[-len(epoch_batches):]))
        opt.zero_grad(set_to_none=True)  # drop an incomplete accumulation
        torch.cuda.synchronize(dev)
        row["warmup"] = {"updates_per_s": seen / (time.time() - t1), "wall_s": time.time() - t1, "peak_gib": _peak(dev)}
        run.calibrate(pick(600), image=False)
        row["after"] = evaluate(run, dev_seqs, ("stateless", "recurrent"), image=False)
        torch.save({"model": {n: v.cpu() for n, v in run.model.state_dict().items()}, "config": asdict(cfg), "min_age": min_age,
                    "parent_sha256": sha256_file(args.checkpoint)}, args.scratch / f"timing_{min_age}.pt")
        row["wall_s"] = time.time() - t0
        out[str(min_age)] = row
        write_json(args.out_dir / "timing.json", s710._json_safe(out))  # after each rule, so an auto-stop keeps finished rules
        _log(f"timing {min_age} ms after: " + " ".join(f"{m}={v['global_pairwise']:.4f}/{v['global_cosine']:.4f}" for m, v in row["after"].items()))
        del run, opt, sched, epoch_batches, train, dev_seqs
        torch.cuda.empty_cache()


PHASES = {"inventory": inventory, "cache": cache, "targets": build_targets, "pilot": pilot, "alignment": alignment, "timing": timing}


def main() -> None:
    args = s710.parse_args(PHASES, W / "stage8_0", Path("/tmp/stage8_0"), __doc__)
    args.subjects = list(s710.STAGE7_1_TRAIN_SUBJECTS)[: 2 if args.smoke else None]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.scratch.mkdir(parents=True, exist_ok=True)
    for name in args.phases:
        t0 = time.time()
        PHASES[name](args)
        _log(f"{name} finished in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
