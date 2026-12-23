#!/usr/bin/env python3
"""Stage 7.12 — training data recovery: inventory and policies (A, B), extraction, frozen readouts (C, D), confirmation (E).

    python scripts/run_stage7_12.py --phases inventory windows fit plot

No neural training, no image generation, no sealed images.
"""

from __future__ import annotations

import gc
import json
import multiprocessing as mp
import os
import pickle
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Sequence

import run_stage7_10 as s710  # sets thread limits and sys.path before torch is used
import run_stage7_11 as s711
import matplotlib.pyplot as plt
import numpy as np
import torch
from safetensors.torch import load_file, save_file

from mindseye.cache import digest, write_json
from mindseye.stage7_12_retention import (
    EVAL_ROLES,
    GUARD_S,
    POLICIES,
    PREREGISTRATION,
    ROLE,
    TRAINABLE,
    Events,
    combine_reports,
    filter_leakage,
    near,
    neighbourhood_images,
    observation_metrics,
    policy_report,
    retained,
    shared_samples,
)
from mindseye.stage7_8_information import paired_stimulus_bootstrap_ci

W = s710.W
N_IMAGES = 16540
UBM_HZ = 200
FULL = (0, 500)
CANDIDATES = ("P2", "P3", "P4")
EXTRACT_WORKERS = 11  # about 5 GB each at peak


def _log(msg: str) -> None:
    print(f"[Stage7.12 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 7.12A/B inventory: metadata only
# ---------------------------------------------------------------------------


def image_roles(args: Any) -> dict[str, str]:
    canon = s710.reconstruct_canonical_stage71_splits(args.sub01_s5_neuro_cache_json, split_seed=args.split_seed)
    sealed = {i for ids in s710._collect_sealed_id_sets(W).values() for i in ids}
    roles = {i: "train_fit" for i in canon["train_fit_ids"]}
    roles |= {i: "dev_select" for i in canon["dev_select_ids"]} | {i: "dev_calib" for i in canon["dev_calib_ids"]}
    roles |= {i: "sealed" if i in sealed else "dev_eval_unsealed" for i in canon["dev_eval_ids"]}
    if not sealed or sealed - {i for i, r in roles.items() if r == "sealed"}:
        raise ValueError("sealed images must all lie inside dev_eval")
    return roles


def load_events(args: Any, s: str, roles: Mapping[str, str]) -> tuple[Events, dict[str, Any]]:
    """Sorted presentations of one subject; `info` holds image ids, recording names, one manifest row per recording."""
    meta = json.loads((args.neuro_cache_dir / f"{s}{args.cache_tag}.json").read_text())
    cache = args.scratch / f"events_{s}_{meta['manifest_sha256'][:12]}_{digest(sorted(roles.items()))[:12]}.pkl"
    if cache.is_file():
        return pickle.loads(cache.read_bytes())
    rows = s711.manifest_rows(meta)
    rows.sort(key=lambda r: (r["session_id"], str(r["run_id"]), r["onset_sample"]))
    recs = {k: i for i, k in enumerate(sorted({(r["session_id"], str(r["run_id"])) for r in rows}))}
    rec = np.array([recs[r["session_id"], str(r["run_id"])] for r in rows])
    rates, durations = {float(r["sfreq"]) for r in rows}, [round(r["duration_s"] * r["sfreq"]) for r in rows]
    if len(rates) != 1 or any(r["official_split"] != "train" for r in rows):
        raise ValueError(f"unexpected sampling rates {rates} or official test rows")
    index = lambda i: -1 if i is None else int(i.removeprefix("stim-train")) - 1  # noqa: E731
    ev = Events(
        rec=rec, onset=np.array([r["onset_sample"] for r in rows]),
        role=np.array([ROLE["catch" if r["image_id"] is None else roles.get(r["image_id"], "unused")] for r in rows]),
        image=np.array([index(r["image_id"]) for r in rows]), n_samples=np.array([r["n_samples"] for r in rows]),
        sfreq=rates.pop(), duration=int(np.median(durations)),
    )
    if {r["image_id"] for r in rows if roles.get(r["image_id"]) in EVAL_ROLES} - set(meta["complete_reserved_image_ids"]):
        raise ValueError(f"{s}: reserved roles differ from the cached reserved set")
    cached = {(recs[tuple(map(str, r["recording_id"][2:]))], int(r["onset_sample"])): k for k, r in enumerate(meta["train_rows"])}
    cache_row = np.array([cached.get(k, -1) for k in zip(ev.rec.tolist(), ev.onset.tolist())])
    if (cache_row >= 0).sum() != len(cached):
        raise ValueError(f"{s}: cached rows are missing from the manifest")
    info = {
        "image_ids": [r["image_id"] for r in rows], "recordings": list(recs), "cache_row": cache_row,
        "trials": [rows[int(np.flatnonzero(rec == i)[0])] for i in recs.values()], "durations": durations,
        "image_paths": {r["image_id"]: r["image_path"] for r in rows if r["image_id"]}, "ubm_contract": meta["ubm_contract"],
    }
    cache.write_bytes(pickle.dumps((ev, info)))
    return ev, info


def inventory(args: Any) -> None:
    roles = image_roles(args)
    subjects = list(s710.STAGE7_1_TRAIN_SUBJECTS)
    per: dict[str, dict[str, Any]] = {n: {} for n in ("P0", "P0+unused", *(f"{p}{x}" for p in POLICIES for x in ("", "+unused")))}
    union = {n: np.zeros(N_IMAGES, np.int64) for n in per}
    source: dict[str, Any] = {}
    contract: dict[str, Any] = {}
    for s in subjects:
        ev, info = load_events(args, s, roles)
        used = info["cache_row"] >= 0
        variants = {"P0": (POLICIES["P1"], used & (ev.role == ROLE["train_fit"])), "P0+unused": (POLICIES["P1"], used)}
        for n, p in POLICIES.items():
            variants[n] = (p, retained(ev, p, trainable=("train_fit",)))
            variants[f"{n}+unused"] = (p, retained(ev, p))
        for n, (p, keep) in variants.items():
            per[n][s] = policy_report(ev, keep, p, N_IMAGES)
            union[n] += np.bincount(ev.image[keep], minlength=N_IMAGES)
        soa = np.concatenate([np.diff(ev.onset[r]) for r in ev.recordings()])
        clean = variants["P1+unused"][1]
        paths = [Path(t["recording_path"]) for t in info["trials"]]
        contract = info["ubm_contract"]
        source[s] = {
            "recordings": len(paths), "sfreq": ev.sfreq, "presentations": len(ev),
            "stimulus_duration_ms_counts": {str(k): v for k, v in Counter(info["durations"]).items()},
            "by_role": {r: int((ev.role == c).sum()) for r, c in ROLE.items()},
            "source_files_on_volume": sum((args.things_root / "/".join(p.parts[-4:])).is_file() for p in paths),
            "soa_ms_counts": {str(k): int(v) for k, v in zip(*np.unique(soa[soa < 260], return_counts=True))},
            "soa_ms_above_260": int((soa >= 260).sum()),
            "recordings_per_image_mean": float(np.mean([len(np.unique(ev.rec[ev.image == i])) for i in range(0, N_IMAGES, 20)])),
            "P0_but_not_P1": int((used & ~clean).sum()), "P1_but_not_P0": int((clean & ~used).sum()),
        }
        _log(f"{s}: {len(ev)} presentations")
    base = sum(r["trials"] for r in per["P0"].values())
    table = {n: combine_reports(per[n], union[n], base) for n in per}
    for n, t in table.items():
        _log(f"{n}: trials={t['trials']} x{t['multiplier_vs_P0']:.2f} stimuli={t['unique_stimuli']}")
    write_json(args.out_dir / "retention.json", {
        "schema": "stage7_12_retention_v2", "zero_sealed_access": True, "source": source, "policies": table,
        "role_counts": dict(Counter(roles.values())), "roles_digest": digest(sorted(roles.items())),
        "definitions": {n: vars(p) for n, p in POLICIES.items()},
        "preprocessing": {"order": "zero-phase notch, zero-phase band-pass, resample to 200 Hz, robust scaling, all per recording"} | {
            f"{b - a}_ms_window": filter_leakage(1000.0, contract["filter_hz"], contract["notch_hz"], b - a, (0, 200, 400, 600, 1000))
            for a, b in dict.fromkeys(p.window_ms for p in POLICIES.values())},
    })


# ---------------------------------------------------------------------------
# Extraction of every trainable 0-500 ms window with the native UBM processor
# ---------------------------------------------------------------------------

_PROCESSOR: Any = None


def _init_worker(revision: str) -> None:
    global _PROCESSOR
    from mindseye.models.ubm import _loaders

    torch.set_num_threads(1)
    _PROCESSOR = _loaders()[0]("base", device="eeg", revision=revision)


def _extract_recording(job: Mapping[str, Any]) -> str:
    from mindseye.datasets.recordings import Presentation
    from mindseye.models.ubm_context import native_recording

    bdf, out = Path(job["bdf"]), Path(job["out"])
    while not bdf.is_file():  # downloads run in parallel
        time.sleep(5)
    fif = native_recording(Presentation(**job["trial"] | {"recording_path": str(bdf)}), out.parent)
    try:
        x = _PROCESSOR(str(fif), starts=job["starts"], duration=(FULL[1] - FULL[0]) / 1000)["x"].float()
    finally:
        fif.unlink()
        fif.with_suffix(".sha256").unlink()
    if x.shape[1:] != s711.EEG_SHAPE:
        raise ValueError(f"unexpected window shape {tuple(x.shape)}")
    clamp = job["clamp"]
    ok = torch.isfinite(x).all(-1).all(-1) & (x.amax(-1) != x.amin(-1)).all(-1) & ~((x.abs() >= clamp).float().mean(-1) >= 0.5).any(-1)
    save_file({"x": x.to(torch.float16).contiguous(), "ok": ok, "rows": torch.as_tensor(job["rows"])}, str(out))
    return out.name


def extractable(ev: Events) -> np.ndarray:
    """Trainable presentations whose 0-500 ms window lies inside the recording."""
    return np.isin(ev.role, [ROLE[r] for r in TRAINABLE]) & (ev.onset + ev.samples(FULL)[1] <= ev.n_samples)


def windows(args: Any) -> None:
    root = args.scratch / "windows"
    root.mkdir(parents=True, exist_ok=True)
    roles, jobs = image_roles(args), []
    for s in s710.STAGE7_1_TRAIN_SUBJECTS:
        ev, info = load_events(args, s, roles)
        keep = extractable(ev)
        for i in np.unique(ev.rec[keep]):  # sub-01 has one recording with reserved images only
            trial = info["trials"][i]
            out, rel = root / f"{s}_{i:02d}.safetensors", "/".join(Path(trial["recording_path"]).parts[-4:])
            if out.is_file():
                continue
            rows = np.flatnonzero(keep & (ev.rec == i))
            volume = args.things_root / rel
            jobs.append({"bdf": str(volume if volume.is_file() else args.scratch / "nm000232" / rel), "out": str(out), "trial": trial,
                         "rows": rows, "starts": (ev.onset[rows] / ev.sfreq).tolist(), "clamp": info["ubm_contract"]["clamp"]})
    revision = info["ubm_contract"]["revision"]
    os.environ |= {  # inherited by the workers
        "LOKY_MAX_CPU_COUNT": "1",  # otherwise MNE starts a full process pool in each worker
        # Keep freed arrays and avoid huge pages: page faults were 88% of the CPU time on this host.
        "GLIBC_TUNABLES": "glibc.malloc.mmap_max=0:glibc.malloc.trim_threshold=68719476736",
        "NUMPY_MADVISE_HUGEPAGE": "0",
    }
    with ProcessPoolExecutor(EXTRACT_WORKERS, mp_context=mp.get_context("spawn"), initializer=_init_worker, initargs=(revision,)) as pool:
        for k, name in enumerate(pool.map(_extract_recording, jobs)):
            _log(f"windows {k + 1}/{len(jobs)} {name}")


# ---------------------------------------------------------------------------
# 7.12C/D: matched and full-data readouts, leakage diagnostics; 7.12E: confirmation
# ---------------------------------------------------------------------------


class Obs:
    """Trials of one split with the interface `s711.fit_predict` and `s711.GlobalScorer` expect."""

    def __init__(self, eeg: torch.Tensor, stim: np.ndarray, subj: np.ndarray, rep: np.ndarray) -> None:
        self.eeg, self.stim, self.subj, self.rep, self.reps = eeg, stim, subj, rep, self
        self.features: dict[str, torch.Tensor] = {}
        self.window = FULL

    def __len__(self) -> int:
        return len(self.stim)

    def x(self, name: str) -> Any:
        if name == "eeg":
            a, b = (v * UBM_HZ // 1000 for v in self.window)
            return lambda r: self.eeg[r][:, :, a:b].flatten(1).float()
        return lambda r: self.features[name][r].float()


def training_trials(args: Any, ctx: s710.Context, store: Any, ids: Sequence[str]) -> tuple[Obs, dict[str, np.ndarray], dict[str, Any]]:
    """All extracted trials of `ids`, the trial mask of every condition, and the check against the original cache."""
    roles, index = image_roles(args), {i: k for k, i in enumerate(ids)}
    guard_images = set(neighbourhood_images(ctx.split_ids["dev_select"]))
    acc: dict[str, list[np.ndarray]] = {}
    xs, worst, compared, rejected = [], 0.0, 0, 0
    for si, s in enumerate(ctx.subjects):
        ev, info = load_events(args, s, roles)
        parts = [load_file(str(args.scratch / "windows" / f"{s}_{i:02d}.safetensors")) for i in np.unique(ev.rec[extractable(ev)])]
        x, ok, rows = (torch.cat([p[k] for p in parts]) for k in ("x", "ok", "rows"))
        rows = rows.numpy()
        rejected += int((~ok).sum())
        stim = np.array([index.get(info["image_ids"][r], -1) for r in rows])
        use = ok.numpy() & (stim >= 0)
        cache_row = info["cache_row"][rows]
        check = np.flatnonzero(use & (cache_row >= 0))[:: 20]
        order = np.argsort(cache_row[check])
        old = store.fetch_rows(s, "train_x", cache_row[check][order].tolist())
        worst, compared = max(worst, float((x[check[order]].float() - old).abs().max())), compared + len(check)
        used = info["cache_row"] >= 0
        fit = ev.role == ROLE["train_fit"]
        near_guard = {p: near(ev, np.array([i in guard_images for i in info["image_ids"]]), g, g) for p in POLICIES
                      for g in [round(GUARD_S * ev.sfreq) + np.diff(ev.samples(POLICIES[p].window_ms))[0]]}
        masks = {"P0": used & fit, "P0+unused": used}
        for p in (*CANDIDATES, "P5"):
            keep = retained(ev, POLICIES[p])
            masks |= {p: keep & fit, f"{p}+unused": keep}
        masks |= {f"{n}|guarded": m & ~near_guard["P1" if n.startswith("P0") else n[:2]] for n, m in masks.items()}
        for k, m in masks.items():
            acc.setdefault(k, []).append(m[rows][use])
        acc.setdefault("stim", []).append(stim[use])
        acc.setdefault("subj", []).append(np.full(use.sum(), si))
        xs.append(x[torch.as_tensor(use)])
        _log(f"{s}: {use.sum()} trials, max difference from the cache so far {worst:.4g}")
    out = {k: np.concatenate(v) for k, v in acc.items()}
    if worst > 0.02:
        raise ValueError(f"re-extracted windows differ from the cache by {worst}")
    obs = Obs(torch.cat(xs), out.pop("stim"), out.pop("subj"), np.zeros(sum(map(len, xs)), int))
    return obs, out, {"compared": compared, "max_abs_difference": worst, "quality_rejected": rejected}


def add_unused_targets(ctx: s710.Context, ids: Sequence[str], paths: Mapping[str, str]) -> float:
    """Native DINO L12 globals of images outside the bank; returns the error of the same code on banked images."""
    from run_stage7_7_conditioning_audit import _encode_rgb_to_dino_l12_global

    from mindseye.generation.recovery_rae import RecoveryRAE

    rae, pos = RecoveryRAE("base", device=str(ctx.device)).load(), ctx.bank["l12_train_position_mean"].float()
    root = ctx.args.things_root
    local = {i: str(root / "/".join(Path(p).parts[Path(p).parts.index("nm000232") + 1 :])) for i, p in paths.items()}
    encode = lambda part: torch.cat([_encode_rgb_to_dino_l12_global(rae, s710.s71.load_gt_rgb_256(local, part[i : i + 256]), pos, ctx.device)  # noqa: E731
                                     for i in range(0, len(part), 256)])
    known = ctx.split_ids["readout_train"][:64]
    cos = torch.nn.functional.cosine_similarity(encode(known), ctx.bank["l12_global"][ctx.bank_rows(known)].float()).min()
    if cos < 0.999:
        raise ValueError(f"target encoder does not reproduce the bank (min cosine {cos})")
    n = len(ctx.bank["l12_global"])
    ctx.bank["l12_global"] = torch.cat([ctx.bank["l12_global"].float(), encode(ids)])
    ctx.bank["id_to_idx"] |= {i: n + k for k, i in enumerate(ids)}
    return float(cos)


class Encoder:
    """Frozen or adapted UBM L12 tokens of masked windows, compressed to 64 PCs per electrode as in Stage 7.11."""

    def __init__(self, ctx: s710.Context, stack: Any, positions: Mapping[str, torch.Tensor]) -> None:
        from universal_brain import load_encoder

        self.ctx, self.stack, self.pos = ctx, stack, positions
        self.frozen = load_encoder("base", device="eeg", revision="v0.1", progress=False).to(ctx.device).eval()
        s711.freeze_module(self.frozen)

    @torch.inference_mode()
    def tokens(self, name: str, obs: Obs, rows: np.ndarray) -> torch.Tensor:
        """`rows` belong to one subject."""
        s, dev = self.ctx.subjects[int(obs.subj[rows[0]])], self.ctx.device
        a, b = (v * UBM_HZ // 1000 for v in obs.window)
        x = torch.zeros((len(rows), *s711.EEG_SHAPE), device=dev)
        x[:, :, a:b] = obs.eeg[torch.as_tensor(rows)][:, :, a:b].to(dev, torch.float32)
        pos = self.pos[s].to(dev).expand(len(rows), -1, -1)
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            t = self.frozen(x=x, channel_positions=pos) if name == "f12" else self.stack.encode(x, pos, self.stack.affine_idx[s])
        if t.shape[1:] != (63, s710.DIM):
            raise ValueError(f"unexpected tokens {tuple(t.shape)}")
        return t.float()

    def _batches(self, obs: Obs, rows: np.ndarray, size: int = 1024) -> Any:
        for si in np.unique(obs.subj[rows]):
            r = rows[obs.subj[rows] == si]
            yield from (r[i : i + size] for i in range(0, len(r), size))

    def run(self, name: str, splits: Mapping[str, Obs], needed: np.ndarray, reference: np.ndarray) -> None:
        """Fill `features[name]`. The basis and the subject means come from the reference trials only."""
        t0, fit = time.time(), splits["fit_all"]
        ref = np.flatnonzero(reference)
        pick = np.sort(np.random.default_rng(0).choice(ref, min(s711.PCA_FIT_TRIALS, len(ref)), replace=False))
        mean, q, scale, kept = s711._token_basis(torch.cat([self.tokens(name, fit, r).cpu() for r in self._batches(fit, pick)]), self.ctx.device)
        n = 0
        for split, obs in splits.items():
            rows = np.flatnonzero(needed) if split == "fit_all" else np.arange(len(obs))
            out = torch.zeros((len(obs), 63 * s711.TOKEN_PCA_K), dtype=torch.float16)
            for r in self._batches(obs, rows):
                out[torch.as_tensor(r)] = (((self.tokens(name, obs, r) - mean) @ q) / scale).flatten(1).to(torch.float16).cpu()
            if split == "fit_all":
                center = torch.stack([out[torch.as_tensor(np.flatnonzero(reference & (obs.subj == i)))].float().mean(0)
                                      for i in range(len(self.ctx.subjects))])
            for i in range(0, len(obs), 65536):
                out[i : i + 65536] = (out[i : i + 65536].float() - center[torch.as_tensor(obs.subj[i : i + 65536])]).to(torch.float16)
            if not torch.isfinite(out).all():
                raise ValueError(f"{name} overflows fp16")
            obs.features[name] = out
            n += len(rows)
        _log(f"{name} {fit.window}: {n} trials in {time.time() - t0:.0f}s, PCA keeps {kept:.3f}")


def subset_contrast(cand: Mapping[str, Any], base: Mapping[str, Any], pick: np.ndarray) -> dict[str, Any]:
    """Single-trial contrast on a fixed subset of evaluation stimuli."""
    out: dict[str, Any] = {}
    for k in ("cosine", "two_way"):
        c, b = ({s: np.asarray(v)[pick] for s, v in r["first"]["per_stim"][k].items()} for r in (cand, base))
        out[k] = paired_stimulus_bootstrap_ci(c, b) | {
            "candidate": float(np.mean(list(c.values()))), "reference": float(np.mean(list(b.values())))}
    return out


def verdict(c: Mapping[str, Any]) -> dict[str, Any]:
    cos, two = c["cosine"], c["two_way"]
    gain = cos["candidate"] / cos["reference"] - 1
    return {"relative_cosine_gain": gain, "two_way_gain": two["delta_macro"], "subjects_improved": two["n_subjects_improved"],
            "passes": bool(gain >= 0.10 and two["delta_macro"] >= 0.02 and two["ci95_low"] > 0 and two["n_subjects_improved"] >= 8)}


def fit(args: Any) -> None:
    ctx = s710.load_context(args)
    stack, rows, store, metas = s710.load_stack(ctx)
    roles = image_roles(args)
    info01 = load_events(args, "sub-01", roles)[1]
    unused = sorted(i for i in info01["image_paths"] if i not in roles)
    target_check = add_unused_targets(ctx, unused, info01["image_paths"])
    ctx.split_ids["fit_all"] = [*ctx.split_ids["readout_train"], *unused]
    train, masks, cache_check = training_trials(args, ctx, store, ctx.split_ids["fit_all"])
    splits = {"fit_all": train}
    where: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for split in ("alpha_select", "dev_select", "dev_calib"):
        key, seen = s710.split_observations(ctx, rows, split)
        flat = [(si, o) for si, s in enumerate(ctx.subjects) for o in seen[s]]
        eeg = torch.cat([store.fetch_rows(s, key, [o[1] for o in seen[s]], dtype=torch.float16) for s in ctx.subjects])
        splits[split] = Obs(eeg, np.array([o[0] for _, o in flat]), np.array([si for si, _ in flat]), np.array([o[2] for _, o in flat]))
        where[split] = [(si, metas[ctx.subjects[si]]["train_rows" if key == "train_x" else "val_multirep_rows"][o[1]]) for si, o in flat]
    _log(f"trials: { {k: len(v) for k, v in splits.items()} } targets reproduce the bank at cosine {target_check:.5f}")
    encoder = Encoder(ctx, stack, {s: rows[s].positions for s in ctx.subjects})
    scorer = s711.GlobalScorer(ctx, "dev_select", splits["dev_select"])
    results, fits, preds = {}, {}, {}

    def condition(name: str, feat: str, mask: np.ndarray) -> None:
        t0 = time.time()
        key = f"{feat}|{name}"
        preds[key], fits[key] = s711.fit_predict(
            ctx, splits, feat, feat == "eeg", "fit_all", "alpha_select", keep=mask, out_splits=("dev_select", "dev_calib"))
        fits[key]["n_fit_stimuli"] = int(len(np.unique(train.stim[mask])))
        results[key] = scorer(preds[key]["dev_select"])
        _log(s711._line(f"{key} n={mask.sum()} {time.time() - t0:.0f}s", results[key]))

    def use_window(window: tuple[int, int]) -> None:
        for o in splits.values():
            o.window = window
            o.features.clear()
        gc.collect()

    use_window(FULL)
    base = ("P0", "P0+unused", "P5", "P5+unused", "P0|guarded", "P5|guarded")
    encoder.run("f12", splits, np.any([masks[k] for k in base], axis=0), masks["P0"])
    for k in base:
        condition(k, "f12", masks[k])
    for k in ("P0", "P0+unused", "P5"):
        condition(k, "eeg", masks[k])
    for p in CANDIDATES:
        use_window(POLICIES[p].window_ms)
        encoder.run("f12", splits, masks[f"{p}+unused"] | masks["P0"], masks["P0"])
        for name, mask in ((f"{p} matched", masks["P0"]), (p, masks[p]), (f"{p}+unused", masks[f"{p}+unused"])):
            condition(name, "f12", mask)
            condition(name, "eeg", mask)
        for k in (f"{p}|guarded", f"{p}+unused|guarded"):
            condition(k, "f12", masks[k])

    cosine = lambda k: results[k]["first"]["macro"]["cosine"]  # noqa: E731
    best = max((f"f12|{p}{u}" for p in CANDIDATES for u in ("", "+unused")), key=cosine)
    name = best.split("|")[1]
    _log(f"candidate chosen on dev_select: {best}")
    order = np.random.default_rng(20260913).permutation(len(train)) / len(train)
    if name[:2] != CANDIDATES[-1]:
        use_window(POLICIES[name[:2]].window_ms)
        encoder.run("f12", splits, masks[name], masks["P0"])
    for q in (0.25, 0.5):
        condition(f"{name} x{q:g}", "f12", masks[name] & (order < q))
    encoder.run("a12", splits, masks[name] | masks["P0"], masks["P0"])
    condition(f"{name[:2]} matched", "a12", masks["P0"])
    condition(name, "a12", masks[name])
    use_window(FULL)
    encoder.run("a12", splits, masks["P0"], masks["P0"])
    condition("P0", "a12", masks["P0"])

    every = np.arange(len(scorer.ids))
    ids = neighbourhood_images(ctx.split_ids["dev_select"])
    subset = np.array([ctx.split_ids["dev_select"].index(i) for i in ids])
    contrasts = {f"{k}__minus__{r}": subset_contrast(results[k], results[r], every) for k in results
                 for r in [f"{k.split('|')[0]}|P0"] if k != r}
    contrasts |= {f"f12|{p}{u}__minus__f12|{p} matched": subset_contrast(results[f"f12|{p}{u}"], results[f"f12|{p} matched"], every)
                  for p in CANDIDATES for u in ("", "+unused")}
    guarded = {f"f12|{n}": {
        "guarded_vs_guarded_P0": subset_contrast(results[f"f12|{n}|guarded"], results["f12|P0|guarded"], subset),
        "unguarded_vs_P0": subset_contrast(results[f"f12|{n}"], results["f12|P0"], subset),
        "unguarded_vs_guarded": subset_contrast(results[f"f12|{n}"], results[f"f12|{n}|guarded"], subset),
    } for n in ("P5", *(f"{p}{u}" for p in CANDIDATES for u in ("", "+unused")))}
    confirm = s711.GlobalScorer(ctx, "dev_calib", splits["dev_calib"])
    held = {k: confirm(preds[k]["dev_calib"]) for k in (best, "f12|P0")}
    calib = subset_contrast(held[best], held["f12|P0"], np.arange(len(confirm.ids)))
    gate = {"dev_select": verdict(contrasts[f"{best}__minus__f12|P0"]), "dev_calib": verdict(calib)}
    g = guarded[best]["guarded_vs_guarded_P0"]
    gate["neighbourhood_guarded"] = {"relative_cosine_gain": g["cosine"]["candidate"] / g["cosine"]["reference"] - 1,
                                     "two_way_gain": g["two_way"]["delta_macro"]}
    gate["neighbourhood_guarded"]["passes"] = (
        gate["neighbourhood_guarded"]["relative_cosine_gain"] >= 0.10 and gate["neighbourhood_guarded"]["two_way_gain"] >= 0.02)
    for k, v in gate.items():
        _log(f"gate {k}: {v}")
    write_json(args.out_dir / "recovery.json", s710._json_safe({
        "schema": "stage7_12_recovery_v1", "preregistration": PREREGISTRATION, "zero_sealed_access": True, "candidate": best,
        "gate": gate | {"passes": all(v["passes"] for v in gate.values())}, "fits": fits,
        "results": {k: s710._public(r) for k, r in results.items()}, "contrasts": contrasts, "neighbourhood": guarded,
        "neighbourhood_images": len(ids), "dev_calib": {"results": {k: s710._public(r) for k, r in held.items()}, "contrast": calib},
        "shared_sample_split": shared_split(args, ctx, splits["dev_select"], where["dev_select"], scorer, preds),
        "checks": {"cache": cache_check, "min_target_cosine": target_check, "trials": {k: len(v) for k, v in splits.items()}},
    }))
    np.savez_compressed(args.out_dir / "recovery_per_stimulus.npz", **{
        f"{n}|{k}": np.stack(list(r["first"]["per_stim"][k].values())).astype(np.float32)
        for n, r in results.items() for k in ("cosine", "two_way")})


def shared_split(
    args: Any, ctx: s710.Context, obs: Obs, where: Sequence[tuple[int, Mapping[str, Any]]], scorer: s711.GlobalScorer, preds: Mapping[str, Any],
) -> dict[str, Any]:
    """P5 against P0 on dev_select trials that share raw samples with P5 training windows, and on those that do not."""
    roles, shared = image_roles(args), np.zeros(len(obs), np.int64)
    for si, s in enumerate(ctx.subjects):
        ev, info = load_events(args, s, roles)
        window = ev.samples(FULL)
        count = shared_samples(ev, ev.role == ROLE["dev_select"], window, retained(ev, POLICIES["P5"], trainable=("train_fit",)), window)
        at = {k: i for i, k in enumerate(zip(ev.rec.tolist(), ev.onset.tolist()))}
        for k, (sj, r) in enumerate(where):
            if sj == si:
                shared[k] = count[at[info["recordings"].index(tuple(map(str, r["recording_id"][2:]))), int(r["onset_sample"])]]
    out: dict[str, Any] = {"definition": "shared = at least one raw sample in common with a P5 training window"}
    for feat in ("f12", "eeg"):
        scores: dict[str, dict[str, np.ndarray]] = {}
        for p in ("P0", "P5"):
            v = preds[f"{feat}|{p}"]["dev_select"]
            scores[p] = {k: np.zeros(len(obs)) for k in ("cosine", "two_way")}
            for si in range(len(ctx.subjects)):
                r = np.flatnonzero(obs.subj == si)
                q = v[torch.as_tensor(r)].to(ctx.device)
                for k, m in observation_metrics(q, obs.stim[r], scorer.gt, scorer.mu, q.mean(0)).items():
                    scores[p][k][r] = m
        for label, mask in (("shared", shared > 0), ("not_shared", shared == 0)):
            stims = np.unique(obs.stim[mask], return_inverse=True)[1]
            mean = lambda v: np.bincount(stims, v[mask]) / np.bincount(stims)  # noqa: B023, E731
            out[f"{feat}|{label}"] = {"trials": int(mask.sum()), "stimuli": int(stims.max(initial=-1) + 1)} | {
                k: paired_stimulus_bootstrap_ci({"all": mean(scores["P5"][k])}, {"all": mean(scores["P0"][k])}) | {
                    p: float(mean(scores[p][k]).mean()) for p in ("P0", "P5")} for k in ("cosine", "two_way")}
            _log(f"P5 {feat} {label}: n={mask.sum()} two_way P0={out[f'{feat}|{label}']['two_way']['P0']:.4f} P5={out[f'{feat}|{label}']['two_way']['P5']:.4f}")
    return out


def plot(args: Any) -> None:
    """Single-trial cosine and pairwise ID against the number of fit trials, from `recovery.json`."""
    rep = json.loads((args.out_dir / "recovery.json").read_text())
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=140, sharex=True, sharey="row")
    for col, (feat, title) in enumerate((("f12", "Frozen UBM L12, one ridge for all subjects"), ("eeg", "Raw EEG, one ridge per subject"))):
        for p, color in zip(("P0", *CANDIDATES, "P5"), ("k", "#4c78a8", "#f58518", "#54a24b", "#b279a2")):
            names = [n for n in (f"{feat}|{p} matched", f"{feat}|{p}", f"{feat}|{p}+unused") if n in rep["results"]]
            a, b = POLICIES.get(p, POLICIES["P1"]).window_ms
            label = f"{p}: {a}-{b} ms" + (" (diagnostic)" if p == "P5" else "")
            for row, k in enumerate(("cosine", "two_way")):
                axes[row, col].plot([rep["fits"][n]["n_fit_trials"] / 1000 for n in names],
                                    [rep["results"][n]["first"]["macro"][k] for n in names], marker="o", color=color, label=label)
        axes[0, col].set_title(title)
        axes[1, col].set_xlabel("fit trials (thousands): matched, all, all + unused images")
    axes[0, 0].set_ylabel("centered cosine, single trial")
    axes[1, 0].set_ylabel("pairwise ID, single trial")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out_dir / "recovery.png")
    plt.close(fig)


def main() -> None:
    args = s710.parse_args(PHASES, W / "stage7_12", Path("/tmp/stage7_12"), __doc__)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.scratch.mkdir(parents=True, exist_ok=True)
    for name in args.phases:
        PHASES[name](args)


PHASES = {"inventory": inventory, "windows": windows, "fit": fit, "plot": plot}

if __name__ == "__main__":
    main()
