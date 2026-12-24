#!/usr/bin/env python3
"""Stage 8.1 — NOD-EEG pilot: raw recordings to the streaming cache, zero-shot measurement, short mixed adaptation.

    python scripts/run_stage8_1_nod.py --phases cache targets adapt --smoke --scratch /workspace/things-eeg2/stage8_0 --out-dir /workspace/things-eeg2/stage8_1

Only NOD sub-01 and sub-02 are read. NOD sub-03, the confirmation runs 8, 9, 24, 25 and runs 27-32 stay untouched.
"""

from __future__ import annotations

import csv
import hashlib
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.request import urlopen

import run_stage7_10 as s710  # sets thread limits and sys.path before torch is used
import run_stage7_12 as s712
import run_stage8_0 as s80
import run_stage8_1 as s81
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file, save_file

from mindseye.cache import write_json
from mindseye.stage6_2_rae import set_ubm_lora_trainable
from mindseye.stage7_2_dual_teacher import load_atm_clip_index
from mindseye.stage7_targets import decompose_dino_patches
from mindseye.stage8_geometry import geometry, image_means, principal_axes
from mindseye.stage8_inmortal import MODES, RepeatMemory
from mindseye.stage8_nod import (
    ACTIVE, AGE_BINS, OBSERVE, SOURCE, TRAIN_RUNS, UNCONFIRMED, VALIDATION_RUNS, build_events, montage_matrix, presentations, read_volts, recording_name,
)
from mindseye.stage8_stream import Recordings, TargetRule, batches, clean_spans
from mindseye.stage8_training import PhasedOptimizer, paired, pairwise_identification, per_image, score_dino, summarize

SUBJECTS = ("sub-01", "sub-02")
NOD_ROOT = Path("/workspace/mindeye/data/raw/nod")
RUNS = {s: tuple(r for r in (*TRAIN_RUNS, *VALIDATION_RUNS) if (s, r) not in UNCONFIRMED) for s in SUBJECTS}
EVAL_LENGTH = 60  # 15 s of stream per state, about ten images
ADAPT_BATCHES = {"nod": 8, "things": 4} if s80.TINY else {"nod": 400, "things": 160}
AFFINE_RATE = 1e-4
COMPONENTS = 20  # principal components of the training images in the collapse report


# ---------------------------------------------------------------------------
# Raw recordings -> causal 200 Hz signals in the THINGS montage
# ---------------------------------------------------------------------------


def _fetch(relative: str) -> bytes:
    """One OpenNeuro object, checked against its MD5 when S3 publishes one, otherwise against its size."""
    with urlopen(f"{SOURCE}/{relative}", timeout=120) as response:
        data, etag, size = response.read(), response.headers["ETag"].strip('"'), int(response.headers["Content-Length"])
    if len(data) != size or ("-" not in etag and hashlib.md5(data).hexdigest() != etag):
        raise ValueError(f"damaged download: {relative}")
    return data


def _electrodes(subject: str, run: int) -> dict[str, np.ndarray]:
    base = recording_name(subject, run).split("_task")[0]
    system = json.loads(_fetch(f"{base}_space-CapTrak_coordsystem.json"))
    if (system["EEGCoordinateSystem"], system["EEGCoordinateUnits"]) != ("CapTrak", "m"):
        raise ValueError(f"unexpected coordinates {system}")
    rows = csv.DictReader(_fetch(f"{base}_space-CapTrak_electrodes.tsv").decode().splitlines(), delimiter="\t")
    return {r["name"]: np.array([float(r[k]) for k in "xyz"]) for r in rows if r["x"] != "n/a"}


def _cache_run(job: Mapping[str, Any]) -> dict[str, Any]:
    subject, run, things = job["subject"], job["run"], job["things"]
    name = recording_name(subject, run)
    channels = list(csv.DictReader(_fetch(f"{name}_channels.tsv").decode().splitlines(), delimiter="\t"))
    names = [c["name"] for c in channels if c["type"] == "EEG"]
    if any((c["units"], float(c["sampling_frequency"]), c["status"]) != ("V", 500.0, "good") for c in channels):
        raise ValueError(f"{name}: unexpected channel table")
    positions = _electrodes(subject, run)
    shared = [n for n in names if n in things["channels"]]
    offset = max(float(np.linalg.norm(positions[n] - things["positions_m"][things["channels"].index(n)])) for n in shared)
    if offset > 1e-3:
        raise ValueError(f"{name}: shared electrodes differ by {1000 * offset:.1f} mm")
    raw = Path(job["tmp"]) / f"{Path(name).name}_eeg.set"
    raw.write_bytes(_fetch(f"{name}_eeg.set"))
    x = read_volts(raw, names)
    raw.unlink()
    if job.get("native"):  # diagnostic: own electrodes against their average, nothing interpolated
        mapping = np.eye(len(names)) - 1 / len(names)
    else:
        mapping = montage_matrix(names, positions, things["channels"], np.array(things["positions_m"]))
    y = s80.preprocessor(job["contract"], len(mapping))(mapping @ x)
    partial = Path(job["out"]).with_suffix(".partial")
    save_file({"x": torch.from_numpy(y).to(torch.float16)}, partial)
    partial.replace(job["out"])
    return {"subject": subject, "run": run, "samples": x.shape[1], "channels": len(names), "names": names, "shared": len(shared),
            "interpolated": [n for n in things["channels"] if n not in names], "median_sd_uV": 1e6 * float(np.median(x[:, 10_000:].std(1))),
            "clamped": float((np.abs(y[:, 2000:]) >= job["contract"]["clamp"]).mean())}


def cache_runs(args: Any, folder: Path, subjects: Sequence[str], native: bool = False) -> list[dict[str, Any]]:
    """CPU only. Writes `<folder>/<subject>_<run>.safetensors` and returns what was checked for every run."""
    folder.mkdir(parents=True, exist_ok=True)
    tmp = Path("/tmp/nod_raw")
    tmp.mkdir(exist_ok=True)
    info = s712.load_events(args, args.subjects[0], s712.image_roles(args))[1]
    things = {k: info["trials"][0][k] for k in ("channels", "positions_m")}
    jobs = [{"subject": s, "run": r, "things": things, "contract": info["ubm_contract"], "tmp": str(tmp), "native": native,
             "out": str(folder / f"{s}_{r:02d}.safetensors")} for s in subjects for r in RUNS[s]]
    with ProcessPoolExecutor(s80.CACHE_WORKERS, mp_context=mp.get_context("spawn")) as pool:
        return list(pool.map(_cache_run, jobs))


def cache(args: Any) -> None:
    root = args.out_dir / "nod"
    rows = cache_runs(args, root / "causal", SUBJECTS)
    write_json(root / "recordings.json", {"schema": "stage8_1_nod_cache_v1", "source": SOURCE, "reference": "raw data re-referenced to Fz",
                                          "test_runs_read": False, "sub_03_read": False, "recordings": rows})
    s81._log(f"cached {len(rows)} NOD runs: {rows[0]}")


def _presentations(subject: str, run: int) -> tuple[np.ndarray, list[str]]:
    events = list(csv.DictReader((NOD_ROOT / f"{recording_name(subject, run)}_events.tsv").read_text().splitlines(), delimiter="\t"))
    log = [r for r in csv.DictReader((NOD_ROOT / f"derivatives/detailed_events/{subject}_events.csv").read_text().splitlines())
           if r["task"] == "ImageNet" and r["event_name"] == "stim_on" and r["session"] == f"ImageNet{(run - 1) // 8 + 1:02d}" and int(r["run"]) == (run - 1) % 8 + 1]
    at = lambda kind: np.array([float(e["onset"]) for e in events if e["trial_type"] == kind])  # noqa: E731
    reaction = np.array([float(r["RT"]) if r["RT"] not in ("", "n/a") else np.nan for r in log])
    return presentations(at("stim_on"), at("resp"), reaction), [r["image_id"] for r in log]


# ---------------------------------------------------------------------------
# Image targets in the standardized space of the THINGS model
# ---------------------------------------------------------------------------


@torch.no_grad()
def _native(run: s80.Runtime, clip: tuple[Any, Any], paths: Mapping[str, str], ids: Sequence[str]) -> dict[str, torch.Tensor]:
    t = s80.encode_targets(run.image.rae, paths, ids, run.image.position_mean)
    (vision, processor), embeds = clip, []
    for i in range(0, len(ids), 64):  # from the files, as the THINGS bank: the 256 px images of the RAE lose detail that CLIP uses
        pixels = processor(images=[Image.open(paths[j]).convert("RGB") for j in ids[i : i + 64]], return_tensors="pt")["pixel_values"]
        embeds.append(vision(pixel_values=pixels.to(run.dev)).image_embeds.float().cpu())
    return {"dino": torch.cat([t["global"][:, None], t["spatial"].view(len(ids), 15, -1)], 1),
            "l06": torch.cat([t["l06_global"][:, None], t["l06_spatial"].view(len(ids), 16, -1)], 1), "clip": F.normalize(torch.cat(embeds), dim=1)}


def build_targets(args: Any, run: s80.Runtime) -> None:
    """The standardization of every target dimension is recovered from known THINGS images, then applied to NOD."""
    images = sorted({i for s in SUBJECTS for r in RUNS[s] for i in _presentations(s, r)[1]})
    paths = {i: str(NOD_ROOT / "stimuli/ImageNet" / f"{i}.JPEG") for i in images}
    clip = s710.load_clip_image_encoder(run.ctx)
    known = np.flatnonzero(run.role == s80.ROLE["train_fit"])[::16]
    native = _native(run, clip, run.paths, [f"stim-train{i + 1:05d}" for i in known])
    atm = torch.from_numpy(load_atm_clip_index(args.atm_train_pt)["features"][known])
    agreement = float(F.cosine_similarity(native["clip"], atm).min())
    fresh, out, fit = _native(run, clip, paths, images), {}, {}
    for k, v in native.items():
        z = run.targets[k][torch.as_tensor(known, device=run.dev)].cpu().double()
        x = v.double()
        slope = ((x - x.mean(0)) * (z - z.mean(0))).sum(0) / (x - x.mean(0)).pow(2).sum(0)
        shift = z.mean(0) - slope * x.mean(0)
        fit[k] = float(1 - (slope * x + shift - z).pow(2).mean() / z.var())
        out[k] = (slope * fresh[k].double() + shift).half()
    s81._log(f"recovered standardization, explained variance {fit}; worst CLIP agreement {agreement:.4f}")
    if min(fit["dino"], fit["l06"]) < 0.98 or fit["clip"] < 0.90:  # CLIP is an auxiliary loss only; its bank was encoded elsewhere
        raise ValueError("the NOD targets are not in the training space")
    g = F.normalize(out["dino"][:, 0].float().to(run.dev), dim=1)
    usable = torch.as_tensor(np.flatnonzero(np.isin(run.role, [s80.ROLE[r] for r in ("train_fit", "unused", "dev_select")])), device=run.dev)
    best = torch.cat([(q @ F.normalize(run.targets["dino"][usable, 0], dim=1).T).amax(1) for q in g.split(512)])
    inside = torch.cat([(q @ g.T).topk(2, 1).values[:, 1] for q in g.split(512)])
    torch.save({"ids": images, "paths": paths, "nearest_things": best.cpu(), **out}, args.out_dir / "nod/targets.pt")
    write_json(args.out_dir / "nod/targets.json", {
        "schema": "stage8_1_nod_targets_v1", "images": len(images), "explained_variance_of_known_targets": fit, "clip_agreement_min": agreement,
        "shared_file_names_with_things": 0, "images_shown_to_both_subjects": len(set(_ids("sub-01")) & set(_ids("sub-02"))),
        "nearest_things_image_cosine": {str(q): float(best.quantile(q / 100)) for q in (50, 90, 99, 100)},
        "nearest_other_nod_image_cosine": {str(q): float(inside.quantile(q / 100)) for q in (50, 90, 99, 100)},
        "near_duplicates_of_things_above_0.95": int((best > 0.95).sum()), "near_duplicates_inside_nod_above_0.95": int((inside > 0.95).sum()),
        "not_compared": "reserved and sealed THINGS images"})


def _ids(subject: str) -> list[str]:
    return [i for r in RUNS[subject] for i in _presentations(subject, r)[1]]


# ---------------------------------------------------------------------------
# Runtime with both data sets
# ---------------------------------------------------------------------------


def split_images() -> tuple[set[str], set[str]]:
    """Images of all training and of all validation runs of all subjects. No image may be in both."""
    shown = {(s, r): _presentations(s, r)[1] for s in SUBJECTS for r in RUNS[s]}
    train, validation = ({i for (_, r), ids in shown.items() if r in part for i in ids} for part in (TRAIN_RUNS, VALIDATION_RUNS))
    if not train.isdisjoint(validation):
        raise ValueError(f"{len(train & validation)} NOD images are in training and in validation runs")
    return train, validation


def attach(args: Any, run: s80.Runtime, subjects: Sequence[str] = SUBJECTS, rescaled: Sequence[str] = ()) -> None:
    """Add NOD subjects. Their affines match the token mean and scale of THINGS on training runs, without labels.

    Targets named in `rescaled` also get the per-dimension spread of the THINGS training targets, from NOD training images only.
    `run.canonical` undoes that for scoring, so that all checkpoints are compared in the same feature space.
    """
    split_images()
    t = torch.load(args.out_dir / "nod/targets.pt", weights_only=True)
    first, index = len(run.role), {i: k for k, i in enumerate(t["ids"])}
    roles = np.full(len(index), s80.ROLE["unused"])  # images of subjects that are not attached keep this role
    run.nod = []
    for s in subjects:
        signals, runs = {}, {}
        for r in RUNS[s]:
            signals[r] = load_file(str(args.out_dir / "nod/causal" / f"{s}_{r:02d}.safetensors"))["x"].numpy()
            onset, ids = _presentations(s, r)
            runs[r] = (onset, np.array([first + index[i] for i in ids]), 5 * signals[r].shape[1])
            roles[[index[i] for i in ids]] = s80.ROLE["dev_select" if r in VALIDATION_RUNS else "train_fit"]
        ev = build_events(runs)
        spans = [clean_spans(ev, (), [r for r in part if r in runs], s80.HISTORY_MS, ACTIVE) for part in (TRAIN_RUNS, VALIDATION_RUNS)]
        run.nod.append(len(run.names))
        run.add_subject(f"nod-{s}", Recordings(len(run.names), ev, signals), *spans, ACTIVE)
    fit = torch.as_tensor(roles == s80.ROLE["train_fit"])
    run.canonical = {}
    for k in ("dino", "l06"):  # otherwise the average NOD image alone earns a cosine of 0.145, far above the EEG signal
        own, things = t[k][fit].float(), run.targets[k][torch.as_tensor(run.role == s80.ROLE["train_fit"], device=run.dev)].cpu()
        ratio = things.std(0) / own.std(0)
        s81._log(f"{k}: THINGS / NOD target spread, quantiles 5 50 95%: {ratio.flatten().quantile(torch.tensor([0.05, 0.5, 0.95])).tolist()}")
        ratio = ratio if k in rescaled else torch.ones_like(ratio)
        t[k] = (t[k].float() - own.mean(0)) * ratio + things.mean(0)
        run.canonical[k] = (1 / ratio).to(run.dev)
    run.targets = {k: torch.cat([v, t[k].to(run.dev).float()]) for k, v in run.targets.items()}
    run.role = np.concatenate([run.role, roles])
    run.nod_paths = {first + k: t["paths"][i] for i, k in index.items()}
    train = torch.as_tensor(first + np.flatnonzero(roles == s80.ROLE["train_fit"]), device=run.dev)
    run.nod_train, run.nod_target_mean = train, {k: run.targets[k][train].mean(0) for k in ("dino", "l06")}
    rng = np.random.default_rng(s81.SEED)
    run.nod_calibration = []
    for i in run.nod:
        seqs = run.sequences("train", None, 8, subjects=[i], rule=OBSERVE)
        run.nod_calibration += [seqs[k] for k in rng.choice(len(seqs), min(96, len(seqs)), replace=False)]
        some = [seqs[k] for k in rng.choice(len(seqs), min(256, len(seqs)), replace=False)]
        with torch.no_grad():
            x = torch.cat([run.tokens(run.frozen, b)[b["alive"]] for ids in batches(some, 512) for b in [run.batch([some[k] for k in ids])]])
            gamma = (run.model.ubm_scale / (x - x.mean(0)).pow(2).mean((0, 1)).sqrt()).clamp(0.5, 2.0)
            run.stack.affine.set_subject_affine(int(run.affine[i]), gamma=gamma, beta=run.model.ubm_mean.mean(0) - gamma * x.mean((0, 1)))
        s81._log(f"{run.names[i]}: {sum(map(len, seqs))} training updates, affine gamma {gamma.quantile(torch.tensor([0.05, 0.5, 0.95], device=run.dev)).tolist()}")


# ---------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------


def alignment(run: s80.Runtime) -> dict[str, Any]:
    """Pretrained readout: similarity with the newest image by its age, which shows the neural delay of NOD."""
    every, scale, out = TargetRule(0, 2500, run_gap=3000), run.model.dino_scale[0], {}
    for split in ("development", "train"):
        offsets = s81.OFFSETS if split == "development" else (0,)
        r = [s81.collect_pretrained(run, run.sequences(split, None, EVAL_LENGTH, o, subjects=run.nod, rule=every), global_only=True) for o in offsets]
        r = {k: torch.cat([p[k] for p in r]) for k in r[0]}
        pred, y = r["dino"][:, 0] * scale, (run.targets["dino"][r["image"], 0] - run.nod_target_mean["dino"][0]) * scale
        for i in run.nod:
            pred[r["subject"] == i] -= pred[r["subject"] == i].mean(0)
        cos, age = F.cosine_similarity(pred, y), r["age"]
        out[split] = [{"age_ms": [a, a + 50], "n": int(on.sum()), "cosine": float(cos[on].mean()), "se": float(cos[on].std() / on.sum() ** 0.5)}
                      for a in range(0, 1700, 50) if (on := (age >= a) & (age < a + 50)).sum() > 30]
        s81._log(f"NOD alignment {split}: " + " ".join(f"{q['age_ms'][0]}:{q['cosine']:.4f}" for q in out[split]))
    return out


def evaluate(args: Any, run: s80.Runtime, stage: str, image: bool = True, decode: bool = False) -> dict[str, dict[str, torch.Tensor]]:
    """Validation runs as a continuous stream; metrics by the age of the image that is or was shown.

    Every condition is scored in the final layer and, as `<condition>:l06`, in layer 6. `:readout` and `:gate` are the direct
    final-layer prediction and the gated input of the DINO diffusion. `decode` adds `<condition>:image`, the final-layer feature
    of the generated images, and the collapse measurements.
    """
    m, seqs = run.model, run.sequences("development", None, EVAL_LENGTH, subjects=run.nod, rule=OBSERVE)
    ids = torch.as_tensor(np.unique(np.concatenate([q.image[q.supervised] for q in seqs])), device=run.dev)
    scales = {"dino": m.dino_scale * run.canonical["dino"], "l06": run.canonical["l06"]}
    details: dict[str, dict[str, torch.Tensor]] = {}
    extra: dict[str, Any] = {}

    def add(name: str, r: Mapping[str, torch.Tensor], means: Mapping[str, torch.Tensor], key: str = "dino", source: str | None = None) -> None:
        """`source` is another prediction of the same target `key`."""
        stim, age = torch.searchsorted(ids, r["image"]), r["age"]
        groups = {k: (age >= a) & (age < b) for k, (a, b) in AGE_BINS.items()} | {"active": age <= ACTIVE.max_age, "fixation": age > ACTIVE.max_age}
        if source is None and key == "dino":
            for suffix, k, other in (("l06", "l06", None), ("readout", "dino", "evidence"), ("gate", "dino", "start")):
                if (other or k) in r:
                    add(f"{name}:{suffix}", r, means, k, other)
        source = source or key
        scale, mean = scales[key], run.nod_target_mean[key]
        d = score_dino(r[source] * scale, run.targets[key][ids] * scale, stim, r["subject"] - run.nod[0], groups, target_mean=mean * scale,
                       prediction_mean=means[source] * scale)
        if source == "dino" and "generated" in r:
            score = pairwise_identification(r["generated"] - m.dino_mean[0] - (mean * scale)[0], (run.targets[key][ids, 0] - mean[0]) * scale[0], stim)
            details[f"{name}:image"] = {f"{k}/global_pairwise_deployable": per_image(score[on], stim[on], len(ids)) for k, on in groups.items() if on.any()}
        row = (r["presentation"] % 1_000_000 - 1).cpu().numpy()
        before = np.array([ev.image[j] if j >= 0 and ev.rec[j] == ev.rec[j + 1] else -1
                           for s, j in zip(r["subject"].tolist(), row) for ev in [run.data[s].events]])
        have = torch.as_tensor(before >= 0, device=run.dev)
        pred = ((r[source] - means[source][r["subject"] - run.nod[0]]) * scale)[:, 0]
        old = F.cosine_similarity(pred, ((run.targets[key][torch.as_tensor(before.clip(0), device=run.dev)] - mean) * scale)[:, 0])
        details[name] = d | {f"{k}/cosine_with_previous_image": per_image(old[on & have], stim[on & have], len(ids)) for k, on in groups.items() if (on & have).any()}
        s81._log(f"NOD {stage} {name}: " + " ".join(f"{k}={float(details[name][f'{k}/global_pairwise_deployable'].nanmean()):.4f}" for k in groups))

    shift = lambda r: r | {"subject": r["subject"] - run.nod[0]}  # noqa: E731
    means = lambda r: s81.subject_means(shift(r), len(run.nod))  # noqa: E731
    wrong = s81.shuffled(seqs, np.random.default_rng(s81.SEED))
    add("pretrained_readout", s81.collect_pretrained(run, seqs), means(s81.collect_pretrained(run, run.nod_calibration)))
    for name in ("stateless", "recurrent", *(("inmortal",) if image else ())):
        centre = means(s81.collect(run, run.nod_calibration, MODES[name], image=name == "inmortal" and run.cfg.image_feedback))
        full = {"image": name == "inmortal" and (decode or run.cfg.image_feedback), "decode": decode and name == "inmortal"}
        r = s81.collect(run, seqs, MODES[name], **full)
        add(name, r, centre)
        if name != "stateless":
            other = s81.collect(run, wrong, MODES[name], **full)
            add(f"shuffled_{name}", other, centre)
            if full["decode"]:
                extra = collapse(args, run, stage, r, other)
    within = lambda d, k: {n.split("/")[1]: v for n, v in d.items() if n.startswith(f"{k}/")}  # noqa: E731
    gain = lambda d, a, b: {k: within(d, a)[k] - within(d, b)[k] for k in within(d, a).keys() & within(d, b).keys()}  # noqa: E731
    modes = [k for k in ("stateless", "recurrent", "inmortal") if k in details]
    report = {
        "schema": "stage8_1_nod_eval_v1", "stage": stage, "subjects": [run.names[i] for i in run.nod], "validation_runs": list(VALIDATION_RUNS), "images": len(ids),
        "test_runs_read": False, "sub_03_read": False, "age_bins_ms": AGE_BINS, "scores": {k: summarize(v) for k, v in details.items()},
        "later_minus_first_update_of_the_same_presentation": {m_: {b: paired(within(details[m_], b), within(details[m_], "active_1")) for b in AGE_BINS if b != "active_1"} for m_ in modes},
        "gain_of_history_over_stateless": {f"{m_}, {b}": paired(gain(details[m_], b, "active_1"), gain(details["stateless"], b, "active_1"))
                                           for m_ in modes[1:] for b in AGE_BINS if b != "active_1"},
        "paired": {f"{a} - {b}": paired(details[a], details[b]) for a in modes for b in ("pretrained_readout", "stateless", "shuffled_recurrent", "shuffled_inmortal")
                   if a != b and b in details}
        | {f"{a}:{k} - shuffled_{a}:{k}": paired(details[f"{a}:{k}"], details[f"shuffled_{a}:{k}"]) for a in modes[1:] for k in ("l06", "image") if f"{a}:{k}" in details},
        "collapse": extra,
    }
    if stage == "zero_shot":
        report["alignment"] = alignment(run)
        plot(args, report["alignment"])
    details = {c: {k: v.cpu() for k, v in d.items()} for c, d in details.items()}
    torch.save({"ids": ids.cpu(), "details": details}, args.out_dir / f"nod/details_{stage}.pt")
    write_json(args.out_dir / f"nod/eval_{stage}.json", s710._json_safe(report))
    return details


def _first_updates(run: s80.Runtime, r: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Updates of the primary age bin and their image as 0..n-1."""
    on = (r["age"] >= AGE_BINS["active_1"][0]) & (r["age"] < AGE_BINS["active_1"][1])
    return on, r["image"][on].unique(return_inverse=True)[1]


@torch.no_grad()
def collapse(args: Any, run: s80.Runtime, stage: str, r: Mapping[str, torch.Tensor], wrong: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    """Is the prediction diverse, and in the directions of the images? Primary age bin, one mean prediction per image."""
    m, out = run.model, {}
    (on, stim), (off, stim_off) = _first_updates(run, r), _first_updates(run, wrong)
    for name, key, sl in (("l06_global", "l06", slice(0, 1)), ("l06_spatial", "l06", slice(1, None)), ("l12_global", "dino", slice(0, 1)), ("l12_spatial", "dino", slice(1, None))):
        flat = lambda v: (v * run.canonical[key])[:, sl].flatten(1)  # noqa: B023, E731
        train, y = flat(run.targets[key][run.nod_train]), image_means(flat(run.targets[key][r["image"][on]]), stim)
        axes = principal_axes(train, COMPONENTS)
        parts = {"output": (r[key][on], stim), "shuffled_output": (wrong[key][off], stim_off)} | (
            {"evidence": (r["evidence"][on], stim), "gated_input": (r["start"][on], stim)} if key == "dino" else {})
        out[name] = {k: geometry(image_means(flat(v), s), y if k != "shuffled_output" else image_means(
            flat(run.targets[key][wrong["image"][off]]), s), train.mean(0), axes) for k, (v, s) in parts.items()}
        if key == "dino":
            target = run.targets[key][r["image"][on]][:, sl]
            out[name]["squared_error"] = {k: float((v[on][:, sl] - target).pow(2).mean()) for k, v in (("evidence", r["evidence"]), ("gated_input", r["start"]), ("output", r["dino"]))}
            change = ((r["dino"][on][:, sl] - target).pow(2) - (r["start"][on][:, sl] - target).pow(2)).mean((1, 2))
            out[name]["output_minus_gated_input"] = paired({"mse": image_means(change[:, None], stim)[:, 0]}, {"mse": torch.zeros(int(stim.max()) + 1, device=run.dev)})["mse"]
    generated = lambda q, sel, s: image_means(q["generated"][sel], s)  # noqa: E731
    seen = run.targets["dino"][r["image"][on], 0] * m.dino_scale[0]
    out["generated_rms_relative_to_images"] = {k: float(v.var(0).sum().sqrt() / image_means(seen, stim).var(0).sum().sqrt())
                                               for k, v in (("true_eeg", generated(r, on, stim)), ("shuffled_eeg", generated(wrong, off, stim_off)))}

    # The same predictions decoded again without and with foreign spatial tokens; the noise of every image is fixed.
    native, eps = m.dino_native(r["dino"][on]), torch.randn((int(on.sum()), 768, 16, 16), device=run.dev, generator=torch.Generator(run.dev).manual_seed(s81.SEED))
    spatial, made = native[:, 1:], {}
    for k, v in {"own": spatial, "average": spatial.mean(0).expand_as(spatial), "foreign": spatial.roll(len(spatial) // 2, 0)}.items():
        rgb = torch.cat([run.image.decode(run.image.refine(run.image.compose(m.amplitude[0] * a, m.amplitude[1] * b), e))
                         for a, b, e in zip(native[:, 0].split(32), v.split(32), eps.split(32))])
        z = torch.cat([run.image.rae._encode_rgb(q).float() for q in rgb.split(32)]).flatten(2).transpose(1, 2)
        made[k] = (rgb, *decompose_dino_patches(z, run.image.position_mean))
    ids = r["image"][on].unique()
    mean = run.nod_target_mean["dino"][0]
    score = {k: per_image(pairwise_identification(v[1] - m.dino_mean[0] - mean * m.dino_scale[0], (run.targets["dino"][ids, 0] - mean) * m.dino_scale[0], stim), stim, len(ids))
             for k, v in made.items()}
    out["spatial_sensitivity"] = {k: {
        "global_pairwise": float(score[k].mean()), "own_minus_this": paired({"p": score["own"]}, {"p": score[k]})["p"],
        "pixel_rms_difference": float((made["own"][0] - v[0]).pow(2).mean().sqrt()),
        "global_feature_cosine": float(F.cosine_similarity(made["own"][1], v[1]).mean()),
        "spatial_feature_cosine": float(F.cosine_similarity(made["own"][2].flatten(1), v[2].flatten(1)).mean())} for k, v in made.items()}
    out["alpha"] = float(m.l06_condition.gain) if m.l06_condition else None
    first = {int(i): k for k, i in reversed(list(enumerate(r["image"][on].tolist())))}
    pick = ids[torch.linspace(0, len(ids) - 1, 12).long()].tolist()
    truth = s710.s71.load_gt_rgb_256({str(i): run.nod_paths[i] for i in pick}, [str(i) for i in pick])
    s710._render_contact_grid([[truth[k], made["own"][0][first[i]].cpu(), made["average"][0][first[i]].cpu()] for k, i in enumerate(pick)], [str(i) for i in pick],
                              ("shown", "generated", "average spatial tokens"), args.out_dir / f"nod/grid_{stage}.jpg", tile=160)
    return out


def plot(args: Any, curves: Mapping[str, Sequence[Mapping[str, Any]]]) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=130)
    for name, v in curves.items():
        ax.errorbar([np.mean(q["age_ms"]) for q in v], [q["cosine"] for q in v], [q["se"] for q in v], marker="o", ms=3, label=f"{name} runs")
    ax.axvspan(ACTIVE.min_age, ACTIVE.max_age, color="k", alpha=0.08)
    ax.axhline(0, color="k", lw=0.6)
    ax.set(title="NOD, pretrained readout (grey: windows with a target)", xlabel="time from image onset to window end (ms)", ylabel="global DINO cosine")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out_dir / "nod/alignment.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Pilot
# ---------------------------------------------------------------------------


def lora_parameters(run: s80.Runtime) -> dict[str, torch.nn.Parameter]:
    return {n: p for n, p in run.stack.ubm.backbone.named_parameters() if "lora_" in n}


def optimizer(run: s80.Runtime) -> PhasedOptimizer:
    """All groups of the model, LoRA and the affines of the attached NOD subjects."""
    cfg, affine = run.cfg, [p for i in run.nod for p in (run.stack.affine.delta_gamma[int(run.affine[i])], run.stack.affine.beta_params[int(run.affine[i])])]
    for p in affine:
        p.requires_grad_(True)
    return PhasedOptimizer(run.model.parameter_groups() | {"lora": list(lora_parameters(run).values()), "nod_affine": affine},
                           dict(cfg.learning_rates) | {"nod_affine": AFFINE_RATE}, clip=cfg.clip, warmup_fraction=cfg.warmup_fraction, floor=cfg.lr_floor)


def weights(run: s80.Runtime) -> dict[str, Any]:
    return {"model": {n: v.cpu() for n, v in run.model.state_dict().items()}, "lora": {n: p.detach().cpu() for n, p in lora_parameters(run).items()},
            "affine": {n: v.cpu() for n, v in run.stack.affine.state_dict().items()}, "names": run.names}


def adapt(args: Any, run: s80.Runtime) -> None:
    """Corrected THINGS checkpoint on NOD as it is, then a short online phase on both data sets."""
    path = sorted(args.out_dir.glob("epoch_*.pt"))[-1]
    saved, m, cfg = torch.load(path, weights_only=True), run.model, run.cfg
    m.load_state_dict(saved["model"])
    with torch.no_grad():
        for n, p in lora_parameters(run).items():
            p.copy_(saved["lora"][n])
    attach(args, run)
    done = args.out_dir / "nod/details_zero_shot.pt"  # noise is keyed by window, so an earlier measurement is the same one
    before = torch.load(done, weights_only=True)["details"] if done.exists() else evaluate(args, run, "zero_shot")
    opt = optimizer(run)
    set_ubm_lora_trainable(run.stack.ubm, True)
    rng, order = np.random.default_rng([s81.SEED, 100]), []
    for name, subjects in (("nod", run.nod), ("things", None)):  # never both in one contrastive batch
        seqs = run.sequences("train", rng, cfg.sequence_length, subjects=subjects)
        order += [[seqs[i] for i in ids] for ids in list(batches(seqs, cfg.batch_sequences * cfg.sequence_length, rng))[: ADAPT_BATCHES[name]]]
    order = [order[i] for i in rng.permutation(len(order))]
    opt.start_phase(-(-len(order) // cfg.accumulation))
    history: list[dict[str, Any]] = []
    epoch = s81.run_epoch(run, opt, RepeatMemory(len(run.role), run.dev), history, order, phase="nod", epoch=100)
    set_ubm_lora_trainable(run.stack.ubm, False)
    run.calibrate(run.calibration + run.nod_calibration)
    torch.save(weights(run) | {"parent": path.name}, args.out_dir / "nod/adapted.pt")
    after = evaluate(args, run, "adapted")
    write_json(args.out_dir / "nod/adapt.json", s710._json_safe({
        "schema": "stage8_1_nod_adapt_v1", "parent": path.name, "batches": ADAPT_BATCHES, "affine_rate": AFFINE_RATE, "epoch": epoch,
        "displacement": opt.displacement(), "history": history,
        "adapted_minus_zero_shot": {k: paired(after[k], before[k]) for k in after}}))
    things = s81.evaluate(args, run, "after_nod", final=False)
    reference = torch.load(args.out_dir / "details_online.pt", weights_only=True)["details"]
    write_json(args.out_dir / "nod/things_retention.json", s710._json_safe({
        "schema": "stage8_1_nod_retention_v1", "after_nod_minus_before": {k: paired(things[k], reference[k]) for k in ("stateless", "recurrent", "inmortal")}}))


PHASES = {"cache": cache, "targets": build_targets, "adapt": adapt}


def main() -> None:
    args = s710.parse_args(PHASES, s80.W / "stage8_1", s80.W / "stage8_0", __doc__)
    args.subjects, run = list(s710.STAGE7_1_TRAIN_SUBJECTS)[: 2 if args.smoke else None], None
    for name in args.phases:
        t0 = time.time()
        if name == "cache":
            cache(args)
        else:
            run = run or s81.load_runtime(args)
            PHASES[name](args, run)
        s81._log(f"{name} finished in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
