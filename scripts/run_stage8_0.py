#!/usr/bin/env python3
"""Stage 8.0 INMORTAL v1 — sequence inventory, causal cache, image targets, and the runtime shared with Stage 8.1.

    python scripts/run_stage8_0.py --phases inventory cache targets --smoke

`inventory` reads metadata of all participants. `cache` downloads recordings that are not on the volume one per worker and
keeps only their compact signals. `--smoke` = sub-01 and sub-02. Training and evaluation are in `run_stage8_1.py`; the
Stage 8.0 pilot itself is reproducible at commit 930e0a7.
"""

from __future__ import annotations

import copy
import multiprocessing as mp
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cached_property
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

from mindseye.cache import digest, write_json
from mindseye.datasets.things_eeg2 import SOURCE
from mindseye.stage5_ubm import ClipLoss, TargetStandardScaler
from mindseye.stage6_2_rae import set_ubm_lora_trainable
from mindseye.stage7_10_spatial import RidgeProbe, spatial_to_dct15
from mindseye.stage7_12_retention import EVAL_ROLES, ROLE, TRAINABLE
from mindseye.stage7_1_unified_base import partition_mapper_holdout_ids
from mindseye.stage7_targets import decompose_dino_patches, pool_spatial_residuals
from mindseye.stage8_inmortal import (
    MODES, ImageLevel, Inmortal, InmortalConfig, Mode, RepeatMemory, State, checked_targets, corrupt, finite, keyed_noise, rollout, sequence_losses,
)
from mindseye.stage8_stream import (
    EVAL_PROTECTED, NEAREST_500, STRIDE, WINDOW, CausalPreprocessor, Recordings, Sequence8, Span, TargetRule, batches, clean_spans, collate,
    eval_recordings, make_sequences, span_report, targets,
)
from mindseye.stage8_training import window_keys

W, DIM, N_IMAGES = s710.W, s710.DIM, s712.N_IMAGES
SEED = 20261222
HISTORY_MS = 10_000  # causal scaling needs 10 s of signal first
CACHE_WORKERS = 6
TINY = "STAGE8_TINY" in os.environ  # every code path on a handful of sequences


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
        "timing_ms": {"window": WINDOW, "stride": STRIDE, "target_age": [NEAREST_500.min_age, NEAREST_500.max_age], "target_center": NEAREST_500.center, "reserved_response": [0, 500]},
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


def preprocessor(contract: Mapping[str, Any], channels: int = 63) -> CausalPreprocessor:
    return CausalPreprocessor(channels, band_hz=tuple(contract["filter_hz"]), notch_hz=contract["notch_hz"], clamp=contract["clamp"])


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


@torch.no_grad()
def encode_targets(rae: Any, paths: Mapping[str, str], ids: Sequence[str], position_mean: torch.Tensor) -> dict[str, torch.Tensor]:
    """Native image targets: L12 global and DCT, L06 global and 4x4 residual (the latter up to a constant offset)."""
    acc: dict[str, list[torch.Tensor]] = {k: [] for k in ("global", "spatial", "l06_global", "l06_spatial")}
    for i in range(0, len(ids), 64):
        z, h6 = _patches(rae, s710.s71.load_gt_rgb_256(paths, ids[i : i + 64]).to(position_mean.device))
        g, sp = decompose_dino_patches(z, position_mean)
        _, sp6 = decompose_dino_patches(h6[:, -256:], torch.zeros_like(position_mean))
        for k, v in {"global": g, "spatial": spatial_to_dct15(pool_spatial_residuals(sp, (4,))[4]),
                     "l06_global": h6.mean(1), "l06_spatial": pool_spatial_residuals(sp6, (4,))[4]}.items():
            acc[k].append(v.cpu())
    return {k: torch.cat(v) for k, v in acc.items()}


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

    # The position mean of L06 was not stored; pooling is linear, so it is a constant offset on known images.
    known = [i for i in banked if roles[i] == "train_fit"][:: 40]
    at, ref = [banked.index(i) for i in known], encode_targets(rae, local, known, pos)
    offset = (have["l06_spatial"][at] - ref["l06_spatial"]).mean(0)
    ref["l06_spatial"] += offset
    check = {k: float(F.cosine_similarity(ref[k].flatten(1), have[k][at].flatten(1)).min()) for k in have}
    _log(f"worst cosine with the bank on {len(known)} known images: {check}")
    if min(check.values()) < 0.995:
        raise ValueError(f"the target encoder does not reproduce the bank: {check}")
    new = encode_targets(rae, local, unused, pos)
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
# 4. Runtime
# ---------------------------------------------------------------------------


class Runtime:
    """Shared models, targets and data of training, evaluation and the live stream."""

    def __init__(self, args: Any, cfg: InmortalConfig | None = None) -> None:
        self.args, self.cfg = args, cfg or InmortalConfig(image_input=True, image_feedback=True)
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
        self.names, self.rules = list(args.subjects), dict.fromkeys(range(len(args.subjects)), NEAREST_500)
        for i, s in enumerate(args.subjects):
            ev, info = s712.load_events(args, s, roles)
            recs, held = np.unique(ev.rec).tolist(), eval_recordings(ev)
            self.data[i] = Recordings(i, ev, {
                r: load_file(str(args.scratch / "causal" / f"{s}_{r:02d}.safetensors"))["x"].numpy() for r in recs})
            self.spans["train"][i] = clean_spans(ev, EVAL_ROLES, [r for r in recs if r not in held], HISTORY_MS)
            self.spans["development"][i] = clean_spans(ev, EVAL_PROTECTED, held, HISTORY_MS)
            self.info[i] = info
        self.position_mean = t["position_mean"]

        mean, scale = self._token_statistics()
        self.pretrained = copy.deepcopy(self.stack.head), copy.deepcopy(spatial).to(self.dev)  # readout before any training
        torch.manual_seed(SEED)  # every comparison starts from the same new weights
        self.model = Inmortal(self.cfg, self.stack.head, spatial, {
            "ubm_mean": mean, "ubm_scale": scale, "dino_mean": t["dino_mean"], "dino_scale": t["dino_scale"]}).to(self.dev)
        self.model.requires_grad_(False)
        for p in (p for g in self.model.parameter_groups().values() for p in g):
            p.requires_grad_(True)
        self.contrastive = ClipLoss(norm_kind="y", temperature=False, symmetric=False).to(self.dev)
        self.generator = torch.Generator(self.dev).manual_seed(SEED)

    @cached_property
    def image(self) -> ImageLevel:
        """DiT and RAE, loaded when something is rendered for the first time. Training without image feedback never does."""
        from mindseye.generation.recovery_rae import RecoveryRAE
        from mindseye.stage7_05_dit import load_rae_base_dit_and_stats, verify_base_rae_dit_compatibility

        with torch.random.fork_rng():  # loading draws random numbers; the neural part must not notice
            rae = RecoveryRAE("base", device=str(self.dev)).load()
            dit, stat, _ = load_rae_base_dit_and_stats(self.args.dit_cache_dir, device=self.dev, dit_subpath=self.args.dit_subpath)
        s710.freeze_module(rae.model)
        fit = np.flatnonzero(self.role[:N_IMAGES] == ROLE["train_fit"])[:8]
        rgb = s710.s71.load_gt_rgb_256(self.paths, [f"stim-train{i + 1:05d}" for i in fit])
        if not verify_base_rae_dit_compatibility(rae, stat, rgb, device=self.dev)["rae_already_dit_normalized"]:
            raise ValueError("the RAE latent is expected in DiT coordinates")
        dit.compile(dynamic=True)  # fuses the elementwise half of the time: 193 -> 377 images/s on an RTX 4090
        _log("DiT and RAE loaded")
        return ImageLevel(dit, rae, self.position_mean, self.cfg)

    def add_subject(self, name: str, data: Recordings, train: Sequence[Span], development: Sequence[Span], rule: TargetRule) -> None:
        """Another data set in the same montage. Its subject affine starts as the identity."""
        i, affine = len(self.names), self.stack.affine
        self.names.append(name)
        self.data[i], self.spans["train"][i], self.spans["development"][i], self.rules[i] = data, train, development, rule
        self.position = torch.cat([self.position, self.position[:1]])
        self.affine = torch.cat([self.affine, self.affine.new_tensor([affine.n_subjects])])
        for values in (affine.delta_gamma, affine.beta_params):
            values.append(torch.nn.Parameter(torch.zeros_like(values[0]), requires_grad=False))
        affine.subject_names, affine.n_subjects = (*affine.subject_names, name), affine.n_subjects + 1
        affine.subject_to_idx[name] = affine.n_subjects - 1

    def sequences(self, split: str, rng: np.random.Generator | None, length: int | None, offset: int = 0,
                  subjects: Sequence[int] | None = None, rule: TargetRule | None = None) -> list[Sequence8]:
        """Sequences of the THINGS subjects unless others are named; `rule` replaces the training rule for measurements."""
        roles = TRAINABLE if split == "train" else ("dev_select",)
        out = [q for i in (range(len(self.args.subjects)) if subjects is None else subjects)
               for q in make_sequences(self.data[i], self.spans[split][i], roles, length=length, rng=rng, offset=offset, rule=rule or self.rules[i])]
        return out[:: max(1, len(out) // 120)] if TINY and length != 1 else out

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
        finite("UBM tokens", flat)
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
    def calibrate(self, seqs: Sequence[Sequence8]) -> None:
        """Typical DINO evidence and the locked amplitude rule (0.5 x global RMS ratio, 1.0 x spatial) on training streams."""
        dino, evidence, target = [], [], []
        for ids in batches(seqs, 256):
            b = self.batch([seqs[i] for i in ids])
            for t, (idx, up) in enumerate(self.roll(b, image=self.image if self.cfg.image_feedback else None)):
                on = b["supervised"][idx, t]
                dino.append(up.state.dino[on])
                evidence.append(up.state.dino_evidence[on])
                target.append(b["image"][idx, t][on])
        self.model.evidence_mean.copy_(torch.cat(evidence).mean(0))
        p, y = self.model.dino_native(torch.cat(dino)), self.model.dino_native(checked_targets(self.targets["dino"], torch.cat(target), self.allowed(*TRAINABLE)))
        r = lambda v: v.pow(2).mean().sqrt()  # noqa: E731
        size = finite("RMS of predictions", torch.stack([r(p[:, 0]), r(p[:, 1:])]))
        if (size < 1e-6).any():
            raise ValueError(f"predictions without amplitude cannot be calibrated: {size.tolist()}")
        self.model.amplitude.copy_(finite("amplitude", torch.stack([self.args.g_frac * r(y[:, 0]), self.args.s_frac * r(y[:, 1:])]) / size))
        _log(f"amplitude (global, spatial): {self.model.amplitude.tolist()}")

    def roll(self, b: Mapping[str, torch.Tensor], *, mode: Mode = MODES["inmortal"], image: ImageLevel | None, seed: int = SEED,
             tokens: torch.Tensor | None = None, state: State | None = None) -> Any:
        """Evaluation rollout; the noise of a window depends on its subject, recording, end time and `seed` only."""
        keys = window_keys([self.names[i] for i in b["subject"].tolist()], b["rec"].tolist(), b["end"].cpu().numpy(), seed)
        with torch.no_grad(), torch.autocast(self.dev.type, dtype=torch.bfloat16):
            tokens = self.tokens(self.stack.ubm, b) if tokens is None else tokens
            return rollout(self.model, tokens, b["eeg"], b["alive"], image=image, mode=mode, state=state, keys=keys)

    # -- training -----------------------------------------------------------

    def allowed(self, *roles: str) -> torch.Tensor:
        """Mask of the images whose targets may be used by a consumer that is entitled to `roles`."""
        return torch.as_tensor(np.isin(self.role, [ROLE[r] for r in roles]), device=self.dev)

    def losses(self, b: Mapping[str, torch.Tensor], evidence: torch.Tensor, clean: torch.Tensor, eeg: torch.Tensor, memory: RepeatMemory,
               image: ImageLevel | None) -> tuple[dict[str, torch.Tensor], Any]:
        with torch.autocast(self.dev.type, dtype=torch.bfloat16):
            ups = rollout(self.model, evidence, eeg, b["alive"], generator=self.generator, image=image, training=True)
            return sequence_losses(self.model, ups, b, clean, self.targets, self.contrastive, memory, self.generator, self.allowed("train_fit", "unused")), ups

    def gradient_table(self, losses: Mapping[str, torch.Tensor], groups: Mapping[str, Sequence[torch.nn.Parameter]]) -> dict[str, Any]:
        """Norm of every weighted loss's gradient in every parameter group."""
        out = {}
        for name, value in losses.items():
            params = [p for g in groups.values() for p in g]
            grads = iter(torch.autograd.grad(self.cfg.loss_weights[name] * value, params, retain_graph=True, allow_unused=True))
            out[name] = {k: float(sum(float(g.float().pow(2).sum()) for g in [next(grads) for _ in v] if g is not None) ** 0.5)
                         for k, v in groups.items()}
        return out


def _peak(dev: torch.device) -> float:
    peak = torch.cuda.max_memory_allocated(dev) / 2**30
    torch.cuda.reset_peak_memory_stats(dev)
    return peak


@torch.no_grad()
def stability(run: Runtime, seqs: Sequence[Sequence8], length: int = 240) -> dict[str, Any]:
    """Recovery after a wrong state, and state norms over one minute without a reset."""
    long = [q for q in seqs if len(q) >= 6][:128]
    b = run.batch(long)
    tok = run.tokens(run.stack.ubm, b)
    clean = run.roll(b, image=run.image, tokens=tok)
    bad = State(*(getattr(clean[0][1].state, f).roll(1, 0) for f in State.__dataclass_fields__))
    tail = {k: b[k][:, 1:] for k in ("eeg", "alive", "end")} | {k: b[k] for k in ("subject", "rec")}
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
    s = {"eeg": e, "alive": torch.ones(n, steps, dtype=torch.bool, device=run.dev), "subject": torch.zeros(n, dtype=torch.long, device=run.dev),
         "rec": torch.arange(n), "end": torch.arange(steps).expand(n, -1)}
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


# ---------------------------------------------------------------------------
# 5. Live stream: raw 1000 Hz chunks in, one image every 250 ms
# ---------------------------------------------------------------------------


@torch.no_grad()
def live_stream(args: Any, run: Runtime) -> None:
    """Play one held-out recording in 250 ms chunks and generate an image after each, with no access to any target."""
    i, span = max(((i, s) for i in range(len(args.subjects)) for s in run.spans["development"][i]), key=lambda q: q[1].updates())
    info, ev, dev, m = run.info[i], run.data[i].events, run.dev, run.model
    x = read_volts(_source(args, info, span.rec), info["trials"][span.rec])[:, : span.stop]
    pre, ring, worst = preprocessor(info["ubm_contract"]), np.zeros((63, 0), np.float32), 0.0
    subject, yes = torch.tensor([i], device=dev), MODES["inmortal"].masks(1, dev)
    frames: list[tuple[int, torch.Tensor]] = []
    times: list[dict[str, float]] = []
    state = State.empty(1, dev)

    def update(window: np.ndarray, state: State, end: int) -> tuple[State, torch.Tensor, dict[str, float]]:
        t = [time.perf_counter()]
        tick = lambda: (torch.cuda.synchronize(dev), t.append(time.perf_counter()))  # noqa: E731
        eeg = torch.from_numpy(window[None]).to(dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            tok = run.encode(run.stack.ubm, eeg, subject)
            tick()
            up = m.step(tok, eeg, state, use=yes, image=run.image, noise=keyed_noise(
                window_keys([args.subjects[i]], [span.rec], np.array([[end]]), SEED)[0].tolist(), dev, image=True))
        tick()
        rgb = run.image.decode(up.state.image)
        tick()
        return up.state, rgb[0].cpu(), dict(zip(("ubm", "levels_and_dit", "decode"), np.diff(t) * 1000))

    for _ in range(5):  # compile and allocate before timing
        update(np.random.default_rng(0).normal(size=(63, 100)).astype(np.float32), State.empty(1, dev), 0)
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
        state, rgb, ms = update(ring, state, b)
        frames.append((b, rgb))
        times.append({"filter": filter_ms} | ms)
    total = np.array([sum(t.values()) for t in times])
    shown = []
    for b, _ in frames:
        (row,), (ok,) = targets(ev, run.data[i].rows[span.rec], np.array([b]), ("train_fit", "unused", "dev_select"))
        image = int(ev.image[row])
        ok = ok and run.role[image] in (ROLE["train_fit"], ROLE["unused"], ROLE["dev_select"])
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


PHASES = {"inventory": inventory, "cache": cache, "targets": build_targets}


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
