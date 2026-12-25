#!/usr/bin/env python3
"""Stage 8.2B — signal validity: is the identification of Stage 7 real, what does it rest on, where does its timing come from?

    python scripts/run_stage8_2b.py --phases predict shift decoders score figure --smoke --scratch /workspace/things-eeg2/stage8_0 --out-dir /workspace/things-eeg2/stage8_2b

`predict` saves the prediction of every presentation for windows ending -500 to 1200 ms after its onset, and for manipulated EEG.
`shift` follows a shifted window through the layers. `decoders` fits linear decoders at several window timings and tests each at all others.
`score` needs only the saved predictions: neighbouring images, permutation tests and harder distractors. Existing checkpoints only;
the linear decoders are the only thing fitted. Uses the signals of `run_stage8_audit.py`.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping

import run_stage7_10 as s710  # sets thread limits and sys.path before torch is used
import run_stage8_0 as s80
import run_stage8_1 as s81
import run_stage8_audit as aud
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from mindseye.cache import write_json
from mindseye.stage7_10_annotations import concept_id_from_folder, read_annotation_csv
from mindseye.stage7_10_spatial import build_ridge_system, select_ridge
from mindseye.stage7_11_global import ATTRIBUTES, image_attributes, lagged_images
from mindseye.stage7_12_retention import EVAL_ROLES, ROLE, TRAINABLE
from mindseye.stage7_targets import extract_ubm_intermediate_tokens
from mindseye.stage8_stream import WINDOW, clean_spans, window_quality
from mindseye.stage8_training import per_image
from mindseye.stage8_validity import (
    ElectrodePCA, against, centered_cosine, conflicting, donors, interval, lag_response, linear_cka, nearest, neighbour_scores, permutation_null, phase_randomized, retrieval,
    similarity, simulated_decoder, standardizer, win_matrix, within_strata,
)

SWEEP = range(-500, 1201, 10)  # window end after the onset, ms
MATCHED = range(300, 801, 10)  # the same presentations are scored at all of these
PEAK = 510
LAGS = range(-4, 5)
SHOWN_LAGS = (-2, -1, 0, 1, 2)
SHIFTS = range(PEAK - 100, PEAK + 101, 5)
SHIFT_TRIALS = 1024
DEPTHS = (0.25, 0.5, 0.75, 1.0)
TRAIN_AGES, TEST_AGES = (400, 450, 500, 550, 600), range(400, 601, 25)
COMPONENTS = 32  # per electrode
RIVALS = 20  # nearest images used as hard distractors
ATTRIBUTE_FIT = 3000  # training images for the prediction of features from low-level attributes


def _batches(n: int, size: int = 512) -> list[slice]:
    return [slice(i, i + size) for i in range(0, n, size)]


# ---------------------------------------------------------------------------
# Model phases
# ---------------------------------------------------------------------------


class Predictor:
    """The pretrained readout of Stage 7, as predictions centered with the training target mean."""

    def __init__(self, args: Any) -> None:
        self.run = s81.load_runtime(args, aud.CONFIG)
        self.cohort, run = aud.Cohort(args, self.run), self.run
        fit = torch.as_tensor(run.role == ROLE["train_fit"], device=run.dev)
        scale = run.model.dino_scale[0]
        self.scale, self.mean = scale, {"l12": run.train_mean[0] * scale, "l06": run.targets["l06"][fit, 0].mean(0)}
        self.target = {"l12": run.targets["dino"][:, 0] * scale - self.mean["l12"], "l06": run.targets["l06"][:, 0] - self.mean["l06"]}

    def __call__(self, eeg: torch.Tensor, subject: np.ndarray) -> dict[str, torch.Tensor]:
        z = aud.feedforward(self.run, eeg, subject)
        return {"l12": z["dino"][:, 0] * self.scale - self.mean["l12"], "l06": z["l06"][:, 0] - self.mean["l06"]}


def predict(args: Any, p: Predictor) -> None:
    c, run, out = p.cohort, p.run, {}
    ages, n = list(SWEEP), len(c.row)
    inside = np.stack([c.inside(a) for a in ages])
    for k in ("l12", "l06"):
        out[k] = torch.full((len(ages), n, s80.DIM), torch.nan, dtype=torch.float16)  # a missing prediction must never be scored
    for i, a in enumerate(ages):
        at = np.flatnonzero(inside[i])
        for k, v in p(c.windows("streaming", a, at), c.subject[at]).items():
            out[k][i, at] = v.half().cpu()
        if i % 20 == 0:
            s81._log(f"window end {a} ms: {len(at)} presentations")
    at = np.flatnonzero(inside[ages.index(PEAK)])
    x, generator = c.windows("streaming", PEAK, at), torch.Generator().manual_seed(s80.SEED)
    changed = {
        "zero EEG": torch.zeros_like(x), "time reversed": x.flip(-1), "phase randomized": phase_randomized(x, generator),
        "electrodes permuted": x.gather(1, torch.rand(x.shape[:2], generator=generator).argsort(1)[:, :, None].expand_as(x)),
    }
    for k, v in changed.items():
        out[f"control/{k}"] = torch.full((n, s80.DIM), torch.nan, dtype=torch.float16)
        out[f"control/{k}"][at] = p(v, c.subject[at])["l12"].half().cpu()

    # Neighbours of every presentation, from the complete event list.
    row, held = torch.full((n, len(LAGS)), -1), torch.as_tensor(c.held)
    position, slot = torch.zeros(n, dtype=torch.long), torch.zeros(n, dtype=torch.long)
    events = {k: [] for k in ("subject", "rec", "position", "image", "role")}
    for s, data in run.data.items():
        ev, mine = data.events, np.flatnonzero(c.subject == s)
        near = lagged_images([(int(r), o / 1000, j) for j, (r, o) in enumerate(zip(ev.rec, ev.onset))],
                             [(int(ev.rec[j]), ev.onset[j] / 1000) for j in c.row[mine]], tuple(LAGS))
        for k, lag in enumerate(LAGS):
            row[mine, k] = torch.tensor([-1 if j is None else int(ev.image[j]) for j in near[lag]])
        start = np.r_[True, (np.diff(ev.onset) > 300) | (np.diff(ev.rec) != 0)]
        first = np.maximum.accumulate(np.where(start, np.arange(len(ev)), 0))
        place, trial = np.arange(len(ev)) - first, np.cumsum(start) - 1
        position[mine] = torch.as_tensor(place[c.row[mine]])
        slot[mine] = torch.as_tensor(trial[c.row[mine]])
        for k, v in (("subject", np.full(len(ev), s)), ("rec", ev.rec), ("position", place), ("image", ev.image), ("role", ev.role)):
            events[k].append(torch.as_tensor(v))
    out |= {"ages": torch.tensor(ages), "inside": torch.as_tensor(inside), "neighbour_image": row, "held": held, "position": position, "trial": slot,
            "subject": torch.as_tensor(c.subject), "rec": torch.as_tensor(c.rec), "onset": torch.as_tensor(c.onset), "image": torch.as_tensor(c.image),
            "target/l12": p.target["l12"].cpu(), "target/l06": p.target["l06"].cpu(), "role": torch.as_tensor(run.role)}
    out |= {f"events/{k}": torch.cat(v) for k, v in events.items()}
    save_file({k: v.contiguous() for k, v in out.items()}, args.out_dir / "predictions.safetensors")

    ids = [f"stim-train{i + 1:05d}" for i in range(s80.N_IMAGES)]
    fit = np.random.default_rng(s80.SEED).choice(np.flatnonzero(run.role == ROLE["train_fit"]), ATTRIBUTE_FIT, replace=False)
    images = np.concatenate([np.sort(fit), c.ids.cpu().numpy()])
    parts = [images[i : i + 32] for i in range(0, len(images), 32)]
    with ThreadPoolExecutor(32) as pool:
        values = torch.cat(list(pool.map(lambda v: image_attributes(s710.s71.load_gt_rgb_256(run.paths, [ids[i] for i in v])), parts)))
    write_json(args.out_dir / "concepts.json", {str(i): concept_id_from_folder(Path(run.paths[ids[i]]).parent.name) for i in images.tolist()})
    save_file({"image": torch.as_tensor(images), "values": values}, args.out_dir / "attributes.safetensors")


def shift(args: Any, p: Predictor) -> None:
    c, run = p.cohort, p.run
    at = np.flatnonzero(np.logical_and.reduce([c.inside(a) for a in SHIFTS]))
    at = np.sort(np.random.default_rng(s80.SEED).choice(at, min(SHIFT_TRIALS, len(at)), replace=False))
    subject = torch.as_tensor(c.subject[at], device=run.dev)
    stim, gallery = torch.searchsorted(c.ids, torch.as_tensor(c.image[at], device=run.dev)), {k: v[c.ids] for k, v in p.target.items()}

    def levels(age: int) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
        x = c.windows("streaming", age, at).to(run.dev)
        layers, _ = extract_ubm_intermediate_tokens(run.frozen, x, run.position[subject], relative_depths=DEPTHS, verify_final_layer=False)
        out = {"EEG window": x} | {f"UBM layer {k}": v.to(run.dev).flatten(1) for k, v in sorted(layers.items())}
        with torch.autocast(run.dev.type, dtype=torch.bfloat16), torch.no_grad():
            out["pooled"] = torch.cat([run.pretrained[0].pool(run.encode(run.frozen, x[s], subject[s])).float() for s in _batches(len(x))])
        z = p(x, c.subject[at])
        out |= {"layer 6 prediction": z["l06"], "layer 12 prediction": z["l12"]}
        return out, {k: retrieval(z[k], gallery[k], stim)["pairwise"]["mean"] for k in z}

    ref, _ = levels(PEAK)
    table: dict[str, Any] = {"presentations": len(at), "reference_ms": PEAK, "centered_cosine": {k: {} for k in ref}, "cka": {k: {} for k in ref}, "pairwise": {"l12": {}, "l06": {}}}
    for a in SHIFTS:
        now, score = levels(a)
        for k, v in now.items():
            table["centered_cosine"][k][str(a)], table["cka"][k][str(a)] = centered_cosine(v, ref[k]), linear_cka(v, ref[k])
        for k, v in score.items():
            table["pairwise"][k][str(a)] = v
    s81._log(f"shift by 20 ms: { {k: round(v[str(PEAK + 20)], 3) for k, v in table['centered_cosine'].items()} }")
    write_json(args.out_dir / "shift.json", s710._json_safe({"schema": "stage8_2b_shift_v1"} | table))


def decoders(args: Any, p: Predictor) -> None:
    """Linear decoders of the layer 12 global feature, each fitted at one window timing and tested at all others."""
    run, c, dev = p.run, p.cohort, p.run.dev
    before, after = WINDOW - min(TRAIN_AGES), max(TRAIN_AGES)
    train: list[tuple[int, int]] = []
    for i, data in run.data.items():
        ev = data.events
        spans, keep = run.spans["train"][i], np.isin(ev.role, [ROLE[r] for r in TRAINABLE])
        fits = np.zeros(len(ev), bool)
        for s in spans:
            fits |= (ev.rec == s.rec) & (ev.onset - before >= s.start) & (ev.onset + after <= s.stop)
        for r in np.unique(ev.rec):  # no sample of any test window [onset - 100, onset + 600)
            test = ev.onset[(ev.rec == r) & (ev.role == ROLE["dev_select"])]
            mine = np.flatnonzero((ev.rec == r) & keep & fits)
            clear = np.array([not np.any((test - before < o + after) & (o - before < test + after)) for o in ev.onset[mine]], bool)
            good = np.array([window_quality(data.signals[int(r)], 5 * np.round((ev.onset[j] + np.array(TRAIN_AGES) - WINDOW) / 5).astype(int)).all() for j in mine[clear]], bool)
            train += [(i, j) for j in mine[clear][good]]
    who, row = (np.array(v) for v in zip(*train))
    image = np.array([run.data[i].events.image[j] for i, j in train])
    rec, onset = (np.array([getattr(run.data[i].events, f)[j] for i, j in train]) for f in ("rec", "onset"))
    at = np.flatnonzero(np.logical_and.reduce([c.inside(a) for a in TEST_AGES]))
    stim, gallery = torch.searchsorted(c.ids, torch.as_tensor(c.image[at], device=dev)), p.target["l12"][c.ids]
    shown = np.unique(image)
    val = np.isin(image, np.random.default_rng(s80.SEED).choice(shown, len(shown) // 10, replace=False))
    y, subject, test_subject = p.target["l12"][torch.as_tensor(image, device=dev)], torch.as_tensor(who, device=dev), torch.as_tensor(c.subject[at], device=dev)
    s81._log(f"decoders: {len(image)} training windows of {len(shown)} images, {len(at)} test presentations")

    def cut(age: int) -> torch.Tensor:
        return torch.stack([torch.from_numpy(run.data[i].signals[int(r)][:, a : a + WINDOW // 5]) for i, r, a in zip(who, rec, start(age))]).float()

    start = lambda age: np.round((onset + age - WINDOW) / 5).astype(int)  # first sample  # noqa: E731
    # At several timings one window can belong to two images: 600 ms after one onset is 400 ms after the next one.
    clean = ~conflicting(np.concatenate([(who * 1000 + rec) * 10**7 + start(a) for a in TRAIN_AGES]), np.tile(image, len(TRAIN_AGES)))
    s81._log(f"decoders: {int((~clean).sum())} of {len(clean)} windows have two images and are left out of the common decoder")

    @torch.no_grad()
    def original(x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        with run.frozen.backbone.disable_adapter(), torch.autocast(dev.type, dtype=torch.bfloat16):
            return torch.cat([run.frozen.forward_tokens(x[b].to(dev), run.position[s[b]]).unflatten(1, (63, -1)).flatten(2).half() for b in _batches(len(x))])

    @torch.no_grad()
    def tuned(x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return torch.cat([run.encode(run.frozen, x[b].to(dev), s[b]).half() for b in _batches(len(x))])

    out: dict[str, Any] = {"schema": "stage8_2b_decoders_v1", "training_windows": len(image), "training_images": len(shown), "test_presentations": len(at),
                           "windows_with_two_images": int((~clean).sum()), "windows_at_all_timings": len(clean), "train_ages": TRAIN_AGES, "test_ages": list(TEST_AGES), "features": {}}
    weight = 1 / np.bincount(image)[image]
    for name, encode in (("original UBM", original), ("UBM tuned in Stage 7", tuned), ("EEG without UBM", lambda x, s: x.to(dev).half())):
        fitted = {a: encode(cut(a), subject).cpu() for a in TRAIN_AGES}
        tested = {a: encode(c.windows("streaming", a, at), test_subject).cpu() for a in TEST_AGES}
        table: dict[str, Any] = {}
        for label, ages in [(str(a), (a,)) for a in TRAIN_AGES] + [("all five", TRAIN_AGES)]:
            keep, m = torch.as_tensor(~val), len(ages)
            pca = ElectrodePCA([fitted[a][keep].to(dev) for a in ages], COMPONENTS)
            z, s = torch.cat([pca(fitted[a]) for a in ages]), subject.repeat(m)
            one = clean if m > 1 else np.ones(len(image), bool)
            fit, tune, target = torch.as_tensor(np.tile(~val, m) & one, device=dev), torch.as_tensor(np.tile(val, m) & one, device=dev), y.repeat(m, 1)
            scale = standardizer(z[fit], s[fit])
            z = scale(z, s)
            system = build_ridge_system(lambda q: z[fit][q], {"y": lambda q: target[fit][q]}, np.tile(weight, m)[fit.cpu().numpy()], device=dev)  # noqa: B023
            probe, info = select_ridge(system, "y", lambda q: z[tune][q], lambda q: target[tune][q], np.tile(weight, m)[tune.cpu().numpy()])  # noqa: B023
            table[label] = {"relative_alpha": info["relative_alpha"], "at_grid_edge": info["at_grid_edge"],
                            "tested_at": {str(a): retrieval(probe(scale(pca(tested[a]), test_subject)), gallery, stim) for a in TEST_AGES}}
            s81._log(f"{name}, fitted at {label}: " + " ".join(f"{a}:{v['pairwise']['mean']:.3f}" for a, v in table[label]["tested_at"].items()))
        out["features"][name] = table
    write_json(args.out_dir / "decoders.json", s710._json_safe(out))


# ---------------------------------------------------------------------------
# Statistics on saved predictions
# ---------------------------------------------------------------------------


def _attribute_model(args: Any, d: Mapping[str, torch.Tensor], ids: torch.Tensor, dev: torch.device) -> tuple[torch.Tensor, dict[str, torch.Tensor], list[str], list[str]]:
    """Attributes of the gallery, its targets as predicted from attributes alone and with the category, concepts and categories."""
    a = {k: v.to(dev) for k, v in load_file(args.out_dir / "attributes.safetensors").items()}
    concept = json.loads((args.out_dir / "concepts.json").read_text())
    freeze = json.loads((s710.ASSETS / "stage7_10/annotation_freeze.json").read_text())
    table = {r["concept_id"]: r["supercategory"] for r in read_annotation_csv(s710.ASSETS / "stage7_10/things_concept_annotations.csv", freeze["things_concept_annotations.csv"])}
    images, n = a["image"], len(a["image"]) - len(ids)
    if not torch.equal(images[n:], ids):
        raise ValueError("the attributes belong to another gallery")
    concepts = [concept[str(i)] for i in images.tolist()]
    groups = [table.get(k, "") for k in concepts]
    x = (a["values"] - a["values"][:n].mean(0)) / a["values"][:n].std(0)
    names = sorted(set(groups))
    onehot = F.one_hot(torch.tensor([names.index(g) for g in groups], device=dev), len(names)).float()
    low = torch.cat([x, x**2, x[:, :, None].mul(x[:, None]).flatten(1)[:, torch.triu(torch.ones(len(ATTRIBUTES), len(ATTRIBUTES)), 1).flatten().bool()]], 1)
    y, fit = d["target/l12"][images], slice(0, int(0.9 * n))
    val, made = slice(fit.stop, n), {}
    for name, v in (("attributes", low), ("attributes and category", torch.cat([low, onehot], 1))):
        system = build_ridge_system(lambda q: v[fit][q], {"y": lambda q: y[fit][q]}, np.ones(fit.stop), device=dev)  # noqa: B023
        probe, _ = select_ridge(system, "y", lambda q: v[val][q], lambda q: y[val][q], np.ones(n - fit.stop))  # noqa: B023
        made[name] = probe(v[n:])
    return x[n:], made, concepts[n:], groups[n:]


def score(args: Any) -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = {k: v.to(dev) for k, v in load_file(args.out_dir / "predictions.safetensors").items()}
    ages, ids = d["ages"].tolist(), torch.unique(d["image"])
    image, k = torch.searchsorted(ids, d["image"]), len(ids)
    for m in ("l12", "l06"):  # files written before Stage 8.4 hold zeros where there is no window; a zero would score 50%
        d[m][~d["inside"]] = torch.nan
    peak_ok, held = d["inside"][ages.index(PEAK)], d["held"]
    gallery = {m: d[f"target/{m}"][ids] for m in ("l12", "l06")}
    at = lambda a, m="l12": d[m][ages.index(a)].float()  # noqa: E731
    neighbour = {lag: d["neighbour_image"][:, i] for i, lag in enumerate(LAGS)}
    if not torch.equal(neighbour[0], d["image"]):
        raise ValueError("the neighbour table does not start at the presented image")
    lookup = torch.full((s80.N_IMAGES,), -1, device=dev)
    lookup[ids] = torch.arange(k, device=dev)
    allowed = torch.as_tensor(~np.isin(d["role"].cpu().numpy(), [ROLE[r] for r in EVAL_ROLES if r != "dev_select"]), device=dev)
    usable = {lag: (v >= 0) & allowed[v.clamp(min=0)] for lag, v in neighbour.items()}
    matched = torch.stack([d["inside"][ages.index(a)] for a in MATCHED]).all(0)
    out: dict[str, Any] = {"schema": "stage8_2b_v2", "zero_sealed_access": True, "subjects": args.subjects, "gallery": k, "presentations": len(image),
                           "matched_presentations": int(matched.sum()), "presentations_per_age": {str(a): int(v) for a, v in zip(ages, d["inside"].sum(1).tolist())}}

    # 1. Headline measures, also on the held-out recordings and for a peak chosen on the other subject.
    cohorts = {"all recordings": torch.ones_like(held), "held-out recordings": held}
    out["retrieval"] = {f"{name}, {a} ms, {m}": retrieval(at(a, m)[on], gallery[m], image[on]) | {"presentations": int(on.sum())}
                        for name, part in cohorts.items() for a in (500, PEAK) for on in [part & d["inside"][ages.index(a)]] for m in ("l12", "l06")}
    peak = {}
    for s in range(len(args.subjects)):
        curve = {a: float(per_image(win_matrix(similarity(at(a)[on], gallery["l12"])).gather(1, image[on, None])[:, 0], image[on], k).nanmean())
                 for on in [matched & (d["subject"] != s)] for a in MATCHED}
        best, on = max(curve, key=curve.get), matched & (d["subject"] == s)
        peak[args.subjects[s]] = {"peak_ms_on_the_other_subject": best, "score": retrieval(at(best)[on], gallery["l12"], image[on])["pairwise"]}
    out["peak_chosen_on_the_other_subject"] = peak

    # 2. Temporal generalization and its signed, jointly fitted form.
    out["generalization"], out["lag_response"], out["matched_curve"] = {}, {}, {}
    for m in ("l12", "l06"):
        target = {lag: torch.where(usable[lag][:, None], d[f"target/{m}"][v.clamp(min=0)], 0.0) for lag, v in neighbour.items()}
        general: dict[str, Any] = {str(lag): {} for lag in SHOWN_LAGS}
        weights: dict[str, Any] = {}
        for i, a in enumerate(ages):
            on = d["inside"][i]
            z = d[m][i][on].float()
            sim = similarity(z, gallery[m])
            for lag in SHOWN_LAGS:
                ok = usable[lag][on]
                v = neighbour_scores(sim[ok], z[ok], target[lag][on][ok], lookup[neighbour[lag][on][ok]])
                general[str(lag)][str(a)] = interval(per_image(v, image[on][ok], k))
            weights[str(a)] = lag_response(z, {lag: t[on] for lag, t in target.items()}, image[on])
            if a in MATCHED:
                on = matched
                out["matched_curve"].setdefault(m, {})[str(a)] = retrieval(at(a, m)[on], gallery[m], image[on])["pairwise"]
        out["generalization"][m], out["lag_response"][m] = general, weights
        s81._log(f"{m}: " + " ".join(f"{a}:{general['0'][str(a)]['mean']:.3f}/{weights[str(a)]['0']['weight']:.4f}" for a in range(300, 901, 50)))

    # 3. Negative controls. From here on only presentations with a prediction at the peak.
    z, shown = at(PEAK)[peak_ok], image[peak_ok]
    real = similarity(z, gallery["l12"])
    wins, place = win_matrix(real), d["subject"] * 1000 + d["rec"]
    strata = {"any presentation": torch.zeros_like(image), "same recording": place, "same recording and position in the sequence": place * 100 + d["position"].clamp(max=99)}
    out["permutations"] = {name: permutation_null(wins, shown, s[peak_ok]) for name, s in strata.items()}
    out["within_strata"] = {f"{name}, {cohort}": interval(within_strata(real[on], shown[on], s[peak_ok][on])) | {"presentations": int(on.sum())}
                            for name, s in strata.items() for cohort, part in cohorts.items() for on in [part[peak_ok]]}
    out["manipulated_eeg"] = {n.removeprefix("control/"): retrieval(v[peak_ok].float(), gallery["l12"], shown) for n, v in d.items() if n.startswith("control/")}
    out["manipulated_eeg"]["window before the onset"] = {str(a): out["generalization"]["l12"]["0"][str(a)] for a in (-200, -100, 0)}
    order = {}
    for lag in LAGS:
        ok = usable[lag]
        if lag:
            near = d["target/l12"][neighbour[lag][ok]]
            order[str(lag)] = {"identification": retrieval(near, gallery["l12"], image[ok])["pairwise"],
                               "cosine": interval(per_image(F.cosine_similarity(near, gallery["l12"][image[ok]]), image[ok], k))}
    out["neighbour_as_predictor"] = order
    e = {n: d[f"events/{n}"] for n in ("subject", "rec", "position", "image", "role")}
    held_places = place[held].unique()  # not fitted: all their recording columns are zero, an unknown recording
    known_places = place[~torch.isin(place, held_places)].unique()
    onehot = lambda s, r, q: torch.cat([(s * 1000 + r)[:, None] == known_places, F.one_hot(q.clamp(max=39), 40)], 1).float()  # noqa: E731
    fit = (torch.isin(e["role"], torch.tensor([ROLE[r] for r in TRAINABLE], device=dev)) & torch.isin(e["subject"] * 1000 + e["rec"], known_places)).nonzero()[:, 0]
    val = e["image"][fit] % 10 == 0
    x, y = onehot(e["subject"][fit], e["rec"][fit], e["position"][fit]), d["target/l12"][e["image"][fit]]
    system = build_ridge_system(lambda q: x[~val][q], {"y": lambda q: y[~val][q]}, np.ones(int((~val).sum())), device=dev)
    probe, _ = select_ridge(system, "y", lambda q: x[val][q], lambda q: y[val][q], np.ones(int(val.sum())))
    guess = probe(onehot(d["subject"], d["rec"], d["position"]))
    out["recording_and_position_only"] = {name: retrieval(guess[on], gallery["l12"], image[on]) for name, part in cohorts.items() for on in [part & peak_ok]}

    # 4. Harder distractors, against a decoder that knows the exact image equally weakly.
    attribute, explained, concepts, groups = _attribute_model(args, d, ids, dev)
    same = lambda v: (lambda t: (t[:, None] == t[None]) & ~torch.eye(k, dtype=torch.bool, device=dev))(torch.tensor([sorted(set(v)).index(q) for q in v], device=dev))  # noqa: E731
    column = lambda *names: attribute[:, [ATTRIBUTES.index(n) for n in names]]  # noqa: E731
    unit = F.normalize(gallery["l12"], dim=1)
    known = torch.tensor([bool(g) for g in groups], device=dev)
    rivals = {
        "all images": ~torch.eye(k, dtype=torch.bool, device=dev), "same luminance": nearest(column("luminance"), RIVALS),
        "same color": nearest(column("saturation", "red_green", "blue_yellow"), RIVALS), "same edge energy": nearest(column("edge_energy"), RIVALS),
        "same low-level attributes": nearest(attribute, RIVALS), "same category": same(groups) & known[:, None], "same concept": same(concepts),
        "nearest in DINO layer 12": nearest(unit, RIVALS)}
    total = float(per_image(wins.gather(1, shown[:, None])[:, 0], shown, k).nanmean())
    generator = torch.Generator(dev).manual_seed(s80.SEED)
    twin, gain = simulated_decoder(z, gallery["l12"], shown, donors(shown, d["subject"][peak_ok], generator), total)
    ideal = similarity(twin, gallery["l12"])
    out["hard_distractors"] = {"simulated_gain": gain, "rivals": {}}
    for name, mask in rivals.items():
        a, b = against(real, shown, mask[shown]), against(ideal, shown, mask[shown])
        out["hard_distractors"]["rivals"][name] = {"decoder": interval(a), "equally_weak_identity_decoder": interval(b), "difference": interval(a - b)}
    out["low_level_share"] = {name: {"target_part_from_these": retrieval(z, v, shown)["pairwise"], "target_without_them": retrieval(z, gallery["l12"] - v, shown)["pairwise"],
                                     "these_as_a_perfect_decoder": retrieval(v, gallery["l12"], torch.arange(k, device=dev))} for name, v in explained.items()}
    write_json(args.out_dir / "validity.json", s710._json_safe(out))
    for n in ("retrieval", "peak_chosen_on_the_other_subject", "permutations", "within_strata", "manipulated_eeg", "neighbour_as_predictor", "recording_and_position_only", "hard_distractors", "low_level_share"):
        s81._log(f"{n}: {json.dumps(s710._json_safe(out[n]))}")


def figure(args: Any) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    v, sh, de = (json.loads((args.out_dir / f"{n}.json").read_text()) for n in ("validity", "shift", "decoders"))
    fig, ax = plt.subplots(2, 3, figsize=(18, 10), constrained_layout=True)
    in_order = lambda c: dict(sorted(c.items(), key=lambda q: int(q[0])))  # noqa: E731  JSON keys are sorted as text
    band = lambda a, c, label, key="mean", f=100: (c := in_order(c)) and (  # noqa: E731
        a.plot([int(t) for t in c], [f * q[key] for q in c.values()], label=label),
        a.fill_between([int(t) for t in c], [f * q["low"] for q in c.values()], [f * q["high"] for q in c.values()], alpha=0.2))
    for lag in SHOWN_LAGS:
        name = "shown image" if lag == 0 else f"image {lag:+d}"
        band(ax[0, 0], v["generalization"]["l12"][str(lag)], name)
        band(ax[0, 1], {a: w[str(lag)] for a, w in v["lag_response"]["l12"].items()}, name, "weight", 1)
    ax[0, 0].set(title="Which image does a window identify?", ylabel="Pairwise identification (%)")
    ax[0, 1].set(title="Signed weight of every image in the prediction", ylabel="Weight, all neighbours fitted together")
    for a in ax[0, :2]:
        a.set_xlabel("Window end after onset of the shown image (ms)")
    for k, c in ((k, in_order(c)) for k, c in sh["centered_cosine"].items()):
        ax[0, 2].plot([int(a) - sh["reference_ms"] for a in c], list(c.values()), label=k)
    ax[0, 2].set(title="Similarity to the unshifted window, by level", xlabel="Shift (ms)", ylabel="Centered cosine")
    for a, name in zip(ax[1, :2], ("original UBM", "EEG without UBM")):
        for label, t in de["features"][name].items():
            band(a, {k: q["pairwise"] for k, q in t["tested_at"].items()}, f"fitted at {label}" + ("" if label == "all five" else " ms"))
        a.set(title=f"Linear decoders: {name}", xlabel="Tested at window end (ms)", ylabel="Pairwise identification (%)")
    r = {k: q for k, q in v["hard_distractors"]["rivals"].items() if q["decoder"]["images"]}
    y = np.arange(len(r))[::-1]
    for key, mark, label in (("decoder", "o", "Stage 7 decoder"), ("equally_weak_identity_decoder", "x", "equally weak identity decoder")):
        ax[1, 2].plot([100 * q[key]["mean"] for q in r.values()], y, mark, label=label)
    ax[1, 2].set_yticks(y, list(r))
    ax[1, 2].set(title="Harder distractors", xlabel="Pairwise identification (%)")
    for a in ax.flat:
        a.legend(fontsize=8)
    for a in (ax[0, 0], ax[1, 0], ax[1, 1]):
        a.axhline(50, color="0.5", ls=":", lw=1)
    ax[0, 1].axhline(0, color="0.5", ls=":", lw=1)
    ax[1, 2].axvline(50, color="0.5", ls=":", lw=1)
    fig.savefig(args.out_dir / "validity.png", dpi=120)


MODEL = {"predict": predict, "shift": shift, "decoders": decoders}
PHASES = MODEL | {"score": score, "figure": figure}


def main() -> None:
    args = s710.parse_args(PHASES, s80.W / "stage8_2b", s80.W / "stage8_0", __doc__)
    args.subjects = list(s710.STAGE7_1_TRAIN_SUBJECTS)[: 2 if args.smoke else None]
    out, args.out_dir = args.out_dir, s80.W / "stage8_audit"  # the cohort reads its signals there
    model = Predictor(args) if set(args.phases) & set(MODEL) else None
    args.out_dir = out
    out.mkdir(parents=True, exist_ok=True)
    for name in args.phases:
        t0 = time.time()
        PHASES[name](args, model) if name in MODEL else PHASES[name](args)
        s81._log(f"{name} finished in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
