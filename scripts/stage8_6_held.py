"""Stage 8.6, phases G5 and H: more seeds, the frozen decision, and the held-out recordings. Imported by `run_stage8_6.py`."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

import run_stage8_5 as s85  # first: it reads `--smoke` before the other runners are imported
import run_stage7_10 as s710
import run_stage8_0 as s80
import run_stage8_4 as s84
import numpy as np
import torch

from mindseye.cache import digest, sha256_file, write_json
from mindseye.stage7_10_annotations import concept_id_from_folder
from mindseye.stage7_12_retention import ROLE
from mindseye.stage8_6_scoring import decision, image_gate, neural_gate
from mindseye.stage8_readout import CENTRE, UNSEEN
from mindseye.stage8_spatial import bootstrap, by_image, expanded, nearest_event, nearest_tick, recording_ticks, spatial_scores
from mindseye.stage8_stream import WINDOW, window_quality
from mindseye.stage8_validity import against, donors, nearest, retrieval_scores

if TYPE_CHECKING:
    from run_stage8_6 import Joint

TINY, CONTROL = s80.TINY, "S1"  # Stage 8.5: trained pool and ridge for the field, C for the global offset
Prediction = tuple[torch.Tensor, torch.Tensor]  # native global offset, native field
Arm = Callable[[torch.Tensor, torch.Tensor], Prediction]
SHOWN = ("pairwise", "top1", "top10", "cosine", "rank", "4x4", "16x16", "right layout, not mirrored")
FEATURES = {"ConvNeXt pairwise": "ConvNeXt", "DINO pairwise": "DINO", "DINO top10": "DINO top10", "luminance layout": "layout", "edge layout": "edges", "SSIM": "SSIM", "pixel correlation": "pixel correlation"}
STAGE = "DiT and RAE"


def _log(msg: str) -> None:
    print(f"[Stage8.6 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Models that predict from EEG windows alone
# ---------------------------------------------------------------------------


def student_arm(joint: Joint, state: Mapping[str, Any]) -> Arm:
    m = joint.lab.run.model
    net = joint.mode(state, False)["student"]

    @torch.no_grad()
    def predict(x: torch.Tensor, subject: torch.Tensor) -> Prediction:
        parts = [net(joint.encode(state, x[s], subject[s])) for s in s85._slices(len(x))]
        return torch.cat([p["global"] for p in parts]) * m.dino_scale[0] + m.dino_mean[0], expanded(torch.cat([p["grid"] for p in parts]))

    return predict


def parent_arm(lab: s85.Lab, field: s85.Field) -> Arm:
    @torch.no_grad()
    def predict(x: torch.Tensor, subject: torch.Tensor) -> Prediction:
        t = s84.encode(lab.run, x, subject)
        return lab.global_native(t), torch.cat([field(lab.context(t[s])) for s in s85._slices(len(t))])

    return predict


def _arms(joint: Joint, choice: Mapping[str, Any]) -> dict[str, Arm]:
    lab = joint.lab
    fields = lab.fields()
    out = {"R0": parent_arm(lab, fields["S0"])} | ({CONTROL: parent_arm(lab, fields[CONTROL])} if CONTROL in fields else {})
    return out | {"neural": student_arm(joint, joint.load(choice["queries"], choice["seed"], choice["checkpoint"], rates=False))}


def _predict(lab: s85.Lab, arm: Arm, rows: s85.Rows, age: int | np.ndarray) -> Prediction:
    return arm(s84.cut(lab.run, rows, age).to(lab.run.dev), torch.as_tensor(rows["subject"], device=lab.run.dev))


def _scores(lab: s85.Lab, p: Prediction, at: torch.Tensor, bank: s85.Bank) -> dict[str, torch.Tensor]:
    g = retrieval_scores(p[0] - lab.global_mean, bank.glob - lab.global_mean, at)
    f = [spatial_scores(p[1][s], bank.y(at[s]), lab.stats["center"]) for s in s85._slices(len(at))]
    return {k: g[k] for k in ("pairwise", "top1", "top10", "cosine", "rank")} | {k: torch.cat([q[k] for q in f]) for k in ("4x4", "16x16", "right layout, not mirrored", "modes")}


# ---------------------------------------------------------------------------
# G5. Seeds
# ---------------------------------------------------------------------------


def replicate(joint: Joint, out: Path) -> None:
    """The chosen recipe with two and, if they were better, with eight participants, and the smallest model, all with three seeds."""
    from run_stage8_6 import BLOCK_4, FURTHER, _loss_weights, _read, _report, join

    c = _read(out / "consolidate.json")["choice"]
    results: dict[str, dict[str, Any]] = {}
    seeds = (33, 34, 35)[: 2 if TINY else 3]

    def train(label: str, stem: str, seed: int, queries: int, auxiliary: Sequence[str], encoder: str | None) -> None:
        w, state, names = _loss_weights(auxiliary), joint.start(queries, seed), [f"{stem}_b1", f"{stem}_b2"]
        for number, name in enumerate(names, 1):
            r = joint.block(name, state, number, seed, w)
        if encoder:
            state = state if encoder == "frozen" else joint.adapted(state, encoder != "LoRA")
            names.append(f"{stem}_b3" if stem.startswith("eight") else f"{stem}_b2_{encoder.replace(' ', '_')}_b3")
            joint.block(names[-1], state, 3, seed, w)
            names.append(f"{names[-1]}_{c['block 4']}_b4")
            r = joint.block(names[-1], state, 4, seed, w, **BLOCK_4[c["block 4"]])
        results[f"{label}, seed {seed}"] = r | {"checkpoint": names[-1]}
        torch.cuda.empty_cache()

    aux = c["auxiliary"]
    for seed in seeds:
        train("two participants", f"Q{c['queries']}{'_' + ('all' if len(aux) == 3 else aux[0]) if aux else ''}_s{seed}", seed, c["queries"], aux, c["encoder"])
        train("Q1", f"Q1_s{seed}", seed, 1, (), None)
    best = _read(out / "multisubject.json")["choice"]["participants"]
    if best == "eight participants":
        joint.widen(join(joint.lab, FURTHER[: 1 if TINY else None])["fit"])
        for seed in seeds:
            train(best, f"eight_s{seed}", seed, c["queries"], aux, c["encoder"])
    groups = list(dict.fromkeys(k.split(",")[0] for k in results))
    mean = {g: {n: torch.stack([r["values"][n] for m, r in results.items() if m.startswith(g)]).mean(0) for n in next(iter(results.values()))["values"]} for g in groups}
    over = s85.compare(mean | {"R0": joint.scores(joint.start(1, 33))[1]}, [(g, "R0") for g in groups] + [(best, g) for g in groups if g != best])
    _report(joint, out, "replicate", results, {"queries": c["queries"], "auxiliary": aux, "participants": best, "seed": 33, "checkpoint": results[f"{best}, seed 33"]["checkpoint"], "mean of seeds": over})


# ---------------------------------------------------------------------------
# H. Frozen decision
# ---------------------------------------------------------------------------


def lock(joint: Joint, out: Path) -> None:
    """References on validation images, gains from calibration rows, and the decision. Written once, before any held-out score."""
    from run_stage8_6 import _read

    path, lab = out / "decision_manifest.json", joint.lab
    if path.is_file():
        raise FileExistsError("the decision is already frozen")
    choice = {k: v for k, v in _read(out / "replicate.json")["choice"].items() if k != "mean of seeds"}
    arms, val, bank = _arms(joint, choice), lab.splits["validation"], lab.selection_bank
    at, values = bank.at(val["image"]), {}
    for name, arm in ({"S0C": parent_arm(lab, lab.fields()["S0C"])} | arms).items():
        q = [_scores(lab, _predict(lab, arm, val, a), at, bank) for a in s85.PRIMARY]
        values[name] = {f"{k} @ {p}": by_image(torch.stack([q[i][k] for i in idx]), at, len(bank.ids)) for k in SHOWN for p, idx in s85.panels(s85.PRIMARY).items()}
    write_json(out / "references.json", s710._json_safe({"schema": "stage8_6_references_v1", "zero_sealed_access": True} | s85.compare(values, [(n, "R0") for n in values])))
    cal, k, size = s85.one_per_image(lab.splits["calibration"], s85.CALIBRATION), lab.parent["gains"], {}
    for name, arm in arms.items():
        size[name] = [float(v.float().square().mean().sqrt()) for v in _predict(lab, arm, cal, CENTRE)]
    gains = {n: [k["global"], k["spatial"]] for n in arms}
    gains["neural, matched"] = [k[w] * size["R0"][i] / size["neural"][i] for i, w in enumerate(("global", "spatial"))]
    if CONTROL in gains:
        gains[CONTROL][1] *= size["R0"][1] / size[CONTROL][1]
    write_json(path, s710._json_safe({
        "schema": "stage8_6_decision_v1", "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "zero_sealed_access": True, "split": lab.split_report["digest"], "frozen": lab.checksum(),
        "finalist": choice, "weights": {choice["checkpoint"]: sha256_file(joint.dir / f"{choice['checkpoint']}.pt")}, "arms": list(gains), "gains": gains, "RMS on calibration images": size,
        "renderer": {"R1": _read(out / "renderer.json")["R1"], "note": "the calibration kept R0, so one renderer is compared"}, "timings_ms": s85.PRIMARY, "stress_ms": s85.STRESS, "render_seeds": s85.RENDER_SEEDS,
        "gallery": "all scoreable dev_select images", "primary contrasts": {"image": "neural - R0, ConvNeXt pairwise after DiT and RAE, off-center", "neural": "neural - R0, pairwise and 4x4 cosine, off-center"},
        "thresholds": {"image": "gain of 1 point with the lower bound above 0, positive in both participants, lower bounds of aligned ConvNeXt, DINO top 10 and layout above -0.01, diversity above 0.9 of R0",
                       "neural": "2 points of identification or 0.005 of cosine, Holm over both, aligned identification lower bound above -1 point, aligned cosine loss at most 0.002"}}))
    _log(f"decision frozen: {choice}, gains {gains}")


def _manifest(joint: Joint, out: Path) -> dict[str, Any]:
    from run_stage8_6 import _read

    path = out / "decision_manifest.json"
    if not path.is_file():
        raise FileNotFoundError("held-out rows may only be read after `lock`")
    m = _read(path)
    c = m["finalist"]["checkpoint"]
    if m["split"] != (joint.lab.splits and joint.lab.split_report["digest"]) or m["frozen"] != joint.lab.checksum() or m["weights"][c] != sha256_file(joint.dir / f"{c}.pt"):
        raise ValueError("weights or splits changed after the decision was frozen")
    joint.lab.__dict__.pop("fit_tokens", None)  # 7 GB that the renderer needs
    torch.cuda.empty_cache()
    return m


# ---------------------------------------------------------------------------
# H. Held-out recordings
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate(joint: Joint, out: Path) -> None:
    m, lab = _manifest(joint, out), joint.lab
    held, bank, dev = lab.held, lab.held_bank, lab.run.dev
    rows, n, arms = held["rows"], len(bank.ids), _arms(joint, m["finalist"])
    at, who = bank.at(rows["image"]), torch.as_tensor(rows["subject"], device=dev)
    donor = donors(at, who, torch.Generator(dev).manual_seed(s80.SEED))
    names = [concept_id_from_folder(Path(lab.run.paths[f"stim-train{i + 1:05d}"]).parent.name) for i in bank.ids.tolist()]
    code = torch.tensor([sorted(set(names)).index(v) for v in names], device=dev)
    gallery = torch.nn.functional.normalize(bank.glob - lab.global_mean, dim=1)
    rivals = {"same concept": (code[:, None] == code) & ~torch.eye(n, dtype=torch.bool, device=dev), "nearest 20": nearest(gallery, min(20, n - 1))}
    ages = (*s85.PRIMARY, 500)
    acc: dict[str, list[dict[str, torch.Tensor]]] = {}
    hard: dict[str, dict[str, list[torch.Tensor]]] = {}
    for a in ages:
        x = s84.cut(lab.run, rows, a)
        g = torch.Generator().manual_seed(s80.SEED + a)
        mixed = torch.stack([v[torch.randperm(v.shape[0], generator=g)][:, torch.randperm(v.shape[1], generator=g)] for v in x])
        for name, arm in arms.items():
            p = arm(x.to(dev), who)
            acc.setdefault(name, []).append(_scores(lab, p, at, bank))
            sim = torch.nn.functional.normalize(p[0] - lab.global_mean, dim=1) @ gallery.T
            for k, mask in rivals.items():
                hard.setdefault(name, {}).setdefault(k, []).append(against(sim, at, mask[at]))
            if name in ("R0", "neural"):
                acc.setdefault(f"{name}, EEG of another image", []).append(_scores(lab, (p[0][donor], p[1][donor]), at, bank))
                acc.setdefault(f"{name}, shuffled EEG", []).append(_scores(lab, arm(mixed.to(dev), who), at, bank))
                acc.setdefault(f"{name}, no EEG", []).append(_scores(lab, arm(torch.zeros_like(x).to(dev), who), at, bank))
    panel = s85.panels(ages)
    pairs = [("neural", "R0"), ("neural", CONTROL), (CONTROL, "R0")] + [(a, f"{a}, {c}") for a in ("R0", "neural") for c in ("EEG of another image", "shuffled EEG", "no EEG")]
    report: dict[str, Any] = {"schema": "stage8_6_eval_v1", "zero_sealed_access": True, "cohort": {k: v for k, v in held["report"].items() if k != "rows"}, "rows": len(at), "gallery": n, "results": {}}
    for label, on in s85.cohorts(lab, rows).items():
        on = torch.as_tensor(on, device=dev)
        values = {a: {f"{k} @ {p}": by_image(torch.stack([q[i][k] for i in idx])[:, on], at[on], n) for k in SHOWN for p, idx in panel.items()} for a, q in acc.items() if label == "all" or "," not in a}
        if label == "all":
            for a, d in hard.items():
                rowwise = {f"{k} @ {p}": torch.stack([v[i] for i in idx]).nanmean(0) for k, v in d.items() for p, idx in panel.items()}  # as published in Stage 8.6: rows are the unit
                values[a] |= rowwise | {f"{k}, by image": by_image(v, at, n) for k, v in rowwise.items()}
        report["results"][label] = {"rows": int(on.sum()), "images": len(at[on].unique())} | s85.compare(values, pairs)
    draw = np.random.default_rng(s80.SEED).integers(0, len(at), 5000), torch.as_tensor(np.random.default_rng(s80.SEED + 1).integers(1, n, 5000), device=dev)
    report["5,000 pairs"] = {}
    for a, arm in arms.items():
        r = torch.as_tensor(draw[0], device=dev)
        p = _predict(lab, arm, rows, UNSEEN[0])[0]
        sim = torch.nn.functional.normalize(p - lab.global_mean, dim=1) @ gallery.T
        report["5,000 pairs"][a] = float((sim[r, at[r]] > sim[r, (at[r] + draw[1]) % n]).double().mean())
    report["median rank"] = {a: {p: float(torch.stack([q[i]["rank"] for i in idx]).median()) for p, idx in panel.items()} for a, q in acc.items()}
    mode = lambda q, idx: (lambda t: (t[:, 0] / (t[:, 1] * t[:, 2]).sqrt()).tolist())(torch.stack([q[i]["modes"] for i in idx]).sum((0, 1)))  # noqa: E731
    report["correlation of the 15 layout modes, off-center"] = {a: mode(q, panel["off-center"]) for a, q in acc.items() if "," not in a}
    stress = held["stress"]
    sat, late = bank.at(stress["image"]), {}
    for a, arm in arms.items():
        q = [_scores(lab, _predict(lab, arm, stress, t), sat, bank) for t in s85.STRESS]
        late[a] = {f"{k} @ {t} ms": by_image(v[k], sat, n) for v, t in zip(q, s85.STRESS) for k in ("pairwise", "4x4")}
    report["stress"] = {"rows": len(sat)} | s85.compare(late, [("neural", "R0"), (CONTROL, "R0")])
    report["neural gate"] = neural_gate(report["results"]["all"]["differences"]["neural - R0"])
    write_json(out / "evaluation.json", s710._json_safe(report))
    for a, d in report["results"]["all"]["scores"].items():
        _log(f"held out, {a}: " + ", ".join(f"{k} {d[f'{k} @ off-center']['mean']:.4f}/{d[f'{k} @ aligned']['mean']:.4f}" for k in ("pairwise", "top10", "4x4", "right layout, not mirrored")))
    _log(f"neural gate: {report['neural gate']}")


def presentations(rows: s85.Rows) -> list[tuple[int, int, int]]:
    return list(zip(*(rows[k].tolist() for k in ("subject", "rec", "onset"))))


def panel(rows: s85.Rows) -> tuple[list[tuple[int, int, int]], int, dict[tuple[int, int, int], int]]:
    """Presentations whose pictures are shown, how many of them are for the blind sheet, and the timing of each."""
    sheet, extra = (8, 4) if TINY else (64, 12)
    order = sorted(presentations(s85.one_per_image(rows, sheet + extra)), key=lambda k: hashlib.sha256(f"86/sheet/{k}".encode()).hexdigest())
    return order, sheet, {k: UNSEEN[i % 4] for i, k in enumerate(order)}


def render(joint: Joint, out: Path) -> None:
    """Every arm at five timings with three noise seeds. Finished pieces are kept over an interruption."""
    m, lab = _manifest(joint, out), joint.lab
    bank, rows, arms = lab.held_bank, lab.held["rows"], _arms(joint, m["finalist"])
    stim, n = bank.at(rows["image"]), len(bank.ids)
    store = s85.Pieces(out / "render", digest({"manifest": sha256_file(out / "decision_manifest.json"), "rows": {k: rows[k].tolist() for k in ("subject", "rec", "onset", "image")}, "gallery": bank.ids.tolist()}))
    key, (order, sheet, chosen) = presentations, panel(rows)
    pictures: dict[str, dict[Any, torch.Tensor]] = {}
    acc: dict[str, dict[str, list[torch.Tensor]]] = {}
    spread: dict[str, float] = {}  # one timing, one noise seed, as published
    every: dict[str, list[float]] = {}
    for age in s85.PRIMARY:
        keep, x = np.array([chosen.get(k) == age for k in key(rows)]), None
        parts: dict[tuple[str, str, str], list[torch.Tensor]] = {}
        for seed in s85.RENDER_SEEDS:
            first = seed == s85.RENDER_SEEDS[0]
            if (piece := store.load(f"{age}_{seed}")) is None:
                x = x or {a: _predict(lab, arm, rows, age) for a, arm in arms.items()}
                inputs = {a: (*x[a.split(",")[0]], *m["gains"][a]) for a in m["arms"]}
                got = s85.render_rows(lab, rows, rows["onset"] + age, inputs, bank, seeds=(seed,), direct=first, keep=keep if first else None)
                known = s85.identified(lab, got, stim, bank)
                piece = s85.flat({a: {s: d | known[a][s] for s, d in q.items()} for a, q in got.items()})
                store.save(f"{age}_{seed}", piece, timing_ms=age, noise_seed=seed, rows=len(stim))
                _log(f"stored {age} ms, seed {seed}: " + ", ".join(f"{a} {100 * float(q[STAGE]['ConvNeXt pairwise'].mean()):.1f}" for a, q in known.items()))
            for k, v in piece.items():
                parts.setdefault(tuple(k.split("|")), []).append(v)
        for (a, s, k), v in parts.items():
            if k == "rgb":
                pictures.setdefault(a, {}).update(zip([w for w, on in zip(key(rows), keep) if on], v[0]))
            elif k == "convnext" and s == STAGE and age == CENTRE:
                spread[a] = s85.diversity(v[0][0])
            if k == "convnext" and s == STAGE:
                every.setdefault(a, []).extend(s85.diversity(t[0]) for t in v)
            if k in FEATURES:
                acc.setdefault(a, {}).setdefault(f"{s}|{k}", []).append(torch.cat(v))
    report: dict[str, Any] = {"schema": "stage8_6_render_v1", "zero_sealed_access": True, "rows": len(stim), "gallery": n, "gains": m["gains"], "seeds": s85.RENDER_SEEDS, "diversity": spread, "diversity, all timings and seeds": {a: {"mean": float(np.mean(v)), "each": v} for a, v in every.items()}, "results": {}}
    pairs = [(a, "R0") for a in m["arms"] if a != "R0"] + [("neural", CONTROL), ("neural", "neural, matched")]
    for label, on in s85.cohorts(lab, rows).items():
        on = torch.as_tensor(on)
        values = {a: {f"{p} {FEATURES[k.split('|')[1]]}{'' if k.startswith(STAGE) else ', ' + k.split('|')[0]}": by_image(torch.stack([v[i] for i in idx])[..., on], stim.cpu()[on], n)
                      for k, v in d.items() for p, idx in s85.panels(s85.PRIMARY).items()} for a, d in acc.items()}
        report["results"][label] = s85.compare(values, pairs)
    d = lambda who, a: report["results"][who]["differences"][f"{a} - R0"]  # noqa: E731
    people = [s for s in lab.args.subjects if s in report["results"]]
    report["image gate"] = {a: image_gate(d("all", a), [d(s, a)["off-center ConvNeXt"]["mean"] for s in people], spread[a] / spread["R0"]) for a in m["arms"] if a != "R0"}
    write_json(out / "render.json", s710._json_safe(report))
    _log(f"image gate: {json.dumps(report['image gate'])}")
    _sheets(lab, out, order, sheet, chosen, pictures, bank, {k: int(i) for k, i in zip(key(rows), rows["image"])})


def _sheets(lab: s85.Lab, out: Path, order: Sequence[Any], blind: int, chosen: Mapping[Any, int], pictures: Mapping[str, Mapping[Any, torch.Tensor]], bank: s85.Bank, image: Mapping[Any, int]) -> None:
    """Blind panel: a reconstruction and two photographs, the shown one and one of the same broad kind. The key is a separate file. Other images are used for the review grid."""
    from PIL import Image, ImageDraw

    tile, rng = 120, np.random.default_rng(s80.SEED)
    put = lambda sheet, v, x, y: sheet.paste(Image.fromarray(v.permute(1, 2, 0).numpy()).resize((tile, tile)), (x, y))  # noqa: E731
    row = {k: int(bank.at(np.array([image[k]]))[0]) for k in order}
    close = torch.nn.functional.normalize(bank.glob - lab.global_mean, dim=1)
    trials = [(k, arm) for k in order[:blind] for arm in ("R0", "neural")]
    trials = [trials[i] for i in rng.permutation(len(trials))]
    width, answers = 4, {}
    sheet = Image.new("RGB", (width * (3 * tile + 30), -(-len(trials) // width) * (tile + 22)), "white")
    draw = ImageDraw.Draw(sheet)
    for j, (k, arm) in enumerate(trials):
        x, y = j % width * (3 * tile + 30), j // width * (tile + 22)
        other = int((close @ close[row[k]]).topk(min(40, len(close))).indices[-1])  # similar, but not a near copy
        flip = bool(rng.integers(2))
        draw.text((x + 2, y + 2), f"{j + 1:03d}  reconstruction | a | b", fill="black")
        for c, v in enumerate((pictures[arm][k], *((bank.rgb[other], bank.rgb[row[k]]) if flip else (bank.rgb[row[k]], bank.rgb[other])))):
            put(sheet, v, x + c * tile, y + 16)
        answers[f"{j + 1:03d}"] = {"arm": arm, "answer": "b" if flip else "a", "presentation": list(k), "timing_ms": chosen[k]}
    sheet.save(out / "blind_sheet.jpg", quality=86)
    write_json(out / "blind_key.json", answers)
    shown, arms = order[blind:], list(pictures)
    grid = Image.new("RGB", ((1 + len(arms)) * tile, 14 + len(shown) * tile), "white")
    draw = ImageDraw.Draw(grid)
    for c, a in enumerate(("shown", *arms)):
        draw.text((c * tile + 3, 1), a, fill="black")
        for r, k in enumerate(shown):
            put(grid, bank.rgb[row[k]] if c == 0 else pictures[a][k], c * tile, 14 + r * tile)
    grid.save(out / "review_grid.jpg", quality=88)


@torch.no_grad()
def replay(joint: Joint, out: Path) -> None:
    """Updates every 100 ms on the clock of the recording, at all 20 phases of 5 ms. Only updates near a held-out event are computed: known onsets select them, nothing detects events."""
    m, lab = _manifest(joint, out), joint.lab
    run, bank, dev, arms = lab.run, lab.held_bank, lab.run.dev, _arms(joint, m["finalist"])
    split, wanted = ("train", ("train_fit", "unused")) if TINY else ("development", ("dev_select",))
    ids, phases = bank.ids.tolist(), range(0, 100, 50 if TINY else 5)
    acc: dict[str, dict[str, list[torch.Tensor]]] = {"near 50 ms": {}, "within 100 ms": {}}
    count = {"updates": 0, "refused by signal quality": 0, "events": 0, "events without a near update, summed over phases": 0}
    for i in range(len(lab.args.subjects)):
        data, by_rec = run.data[i], {}
        for s in run.spans[split][i]:
            by_rec.setdefault(s.rec, []).append(s)
        for r, spans in sorted(by_rec.items())[: 1 if TINY else None]:
            ev = data.rows[r]
            onset, image = data.events.onset[ev], data.events.image[ev]
            known = np.isin(data.events.role[ev], [ROLE[q] for q in wanted]) & np.isin(image, ids)
            count["events"] += int(known.sum())
            for phase in phases:
                start = recording_ticks(spans, phase)
                good = window_quality(data.signals[r], start)
                count["refused by signal quality"] += int((~good).sum())
                start = start[good]
                count["updates"] += len(start)
                near, far = nearest_tick(onset, start + WINDOW, CENTRE, 50), nearest_event(onset, start + WINDOW, CENTRE, 100)
                count["events without a near update, summed over phases"] += int((known & (near < 0)).sum())
                e, t = np.flatnonzero(known & (near >= 0)), np.flatnonzero((far >= 0) & known[np.maximum(far, 0)])
                used = np.unique(np.concatenate([near[e], t]))  # the fields of all updates of a recording do not fit on the GPU
                if not len(used):
                    continue
                x = torch.from_numpy(np.stack([data.signals[r][:, a : a + WINDOW // 5] for a in start[used] // 5])).float().to(dev)
                p = {a: arm(x, torch.full((len(x),), i, device=dev)) for a, arm in arms.items()}
                for name, (tick, event) in {"near 50 ms": (near[e], e), "within 100 ms": (t, far[t])}.items():
                    if not len(tick):
                        continue
                    j, at, d = torch.as_tensor(np.searchsorted(used, tick), device=dev), bank.at(image[event]), acc[name]
                    for k, v in {"image": at, "presentation": torch.as_tensor(i * 1_000_000 + ev[event], device=dev), "phase": torch.full((len(at),), phase, device=dev)}.items():
                        d.setdefault(k, []).append(v)
                    for a, (g, f) in p.items():
                        q = _scores(lab, (g[j], f[j]), at, bank)
                        for k in ("pairwise", "top10", "4x4"):
                            d.setdefault(f"{a}|{k}", []).append(q[k])
    report: dict[str, Any] = {"schema": "stage8_6_replay_v1", "zero_sealed_access": True, "stride_ms": 100, "counts": count, "results": {}, "trigger": "known onsets are used for scoring; nothing here detects events"}
    for name, d in acc.items():
        d = {k: torch.cat(v) for k, v in d.items()}
        for label, on in (("five phases", d["phase"] % 20 == 0), ("all phases", torch.ones_like(d["phase"], dtype=torch.bool))):
            values: dict[str, dict[str, torch.Tensor]] = {}
            for k, v in d.items():
                if "|" in k:
                    a, w = k.split("|")
                    values.setdefault(a, {})[w] = by_image(v[on], d["image"][on], len(bank.ids), d["presentation"][on])
            report["results"][f"{name}, {label}"] = {"updates": int(on.sum())} | s85.compare(values, [("neural", "R0"), (CONTROL, "R0")])
            _log(f"replay {name}, {label}: " + ", ".join(f"{a} {q['pairwise'].nanmean():.4f}/{q['4x4'].nanmean():.4f}" for a, q in values.items()))
    report["latency"] = {a: _latency(lab, arms[a], m["gains"][a]) for a in ("R0", "neural")}
    write_json(out / "replay.json", s710._json_safe(report))
    _log(f"replay counts {count}; latency {report['latency']}")


def _latency(lab: s85.Lab, arm: Arm, gains: Sequence[float]) -> dict[str, Any]:
    """Single windows from EEG to pixels, without file access. An update is dropped if the previous picture is still in the making."""
    dev, rows = lab.run.dev, s85._take(lab.splits["validation"], np.arange(20 if TINY else 220))
    x, who, eps, times = s84.cut(lab.run, rows, CENTRE), torch.as_tensor(rows["subject"], device=dev), torch.randn(1, 768, 16, 16, device=dev), {"neural": [], "all": []}
    wait = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for k in range(len(x)):
        wait()
        t0 = time.perf_counter()
        g, f = arm(x[k : k + 1].to(dev), who[k : k + 1])
        wait()
        t1 = time.perf_counter()
        lab.run.image.decode(lab.run.image.refine(s85.composed(lab.run.position_mean, g, f, *gains), eps)).cpu()
        times["neural"].append(1000 * (t1 - t0))
        times["all"].append(1000 * (time.perf_counter() - t0))
    v = {k: np.array(t[10 if TINY else 20 :]) for k, t in times.items()}
    free, dropped = 0.0, 0
    for k, took in enumerate(v["all"]):
        if free > 100 * k:
            dropped += 1
        else:
            free = 100 * k + took
    return {f"{k} p{q} ms": float(np.percentile(t, q)) for k, t in v.items() for q in (50, 95)} | {
        "real-time factor": float(np.median(v["all"]) / 100), "dropped": dropped, "updates": len(v["all"]), "pictures per second": float(1000 / np.median(v["all"])),
        "peak GB": torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0.0}


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def report(joint: Joint | None, out: Path) -> None:
    """Decision and figure from saved results. No model is loaded."""
    read = lambda n: json.loads((out / f"{n}.json").read_text())  # noqa: E731
    ev, re = read("evaluation"), read("render")
    image, neural = re["image gate"]["neural"]["passed"] or re["image gate"]["neural, matched"]["passed"], ev["neural gate"]["passed"]
    write_json(out / "decision.json", {"schema": "stage8_6_result_v1", "zero_sealed_access": True, "image gate": re["image gate"], "neural gate": ev["neural gate"], "renderer": "R0 is kept", "recognition": "pending: no human answers", "decision": decision(image, neural)})
    _log(f"decision: {decision(image, neural)}")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 4, figsize=(24, 5.4), constrained_layout=True)
    sc, pr = read("scaling")["results"], read("probes")["results"]["scores"]
    bars = lambda a, q, labels, factor=1.0: a.errorbar([factor * v["mean"] for v in q], range(len(q))[::-1], xerr=[[factor * (v["mean"] - v["low"]) for v in q], [factor * (v["high"] - v["mean"]) for v in q]], fmt="o", capsize=3) and a.set_yticks(range(len(q))[::-1], labels)  # noqa: E731
    ordered = lambda d, first: {k: d[k] for k in (*(k for k in first if k in d), *(k for k in d if k not in first))}  # noqa: E731
    d = ordered(sc["global, equal updates"]["scores"], ("untrained", "D25", "D50", "D100", "D100-all"))
    pr = ordered(pr, ("raw EEG", "layer 3", "layer 6", "layer 9", "layer 12", "tokens", "tokens without affine", "tokens without LoRA", "released encoder", "pool A", "pool C"))
    bars(ax[0], [v["pairwise @ off-center"] for v in d.values()], list(d), 100)
    ax[0].set(title="Images and repetitions (validation, global head)", xlabel="Pairwise identification, off-center (%)")
    bars(ax[1], [v["pairwise @ off-center"] for v in pr.values()], list(pr), 100)
    ax[1].set(title="Linear probes along the encoder (validation)", xlabel="Pairwise identification, off-center (%)")
    for name in ("capacity", "auxiliary", "adapt", "consolidate"):
        for a, r in read(name)["arms"].items():
            c = r.get("block 1", {}).get("checks", []) + r["checks"]
            ax[2].plot([v["J"] for v in c], "o-", ms=3, label=f"{name}: {a}")
    ax[2].axhline(0, color="k", lw=0.8)
    ax[2].set(title="Joint training (validation)", xlabel="Epoch", ylabel="J, improvement over R0")
    ax[2].legend(fontsize=7)
    s = re["results"]["all"]["differences"]
    names = [k for k in s if k.endswith("- R0")]
    bars(ax[3], [s[k][f"{p} ConvNeXt"] for k in names for p in ("off-center", "aligned")], [f"{k}, {p}" for k in names for p in ("off-center", "aligned")], 100)
    ax[3].axvline(0, color="k", lw=0.8)
    ax[3].set(title="Pictures on held-out recordings", xlabel="ConvNeXt pairwise minus R0 (points)")
    for a in ax:
        a.grid(alpha=0.3)
    fig.savefig(out / "stage8_6.png", dpi=95)
    plt.close(fig)


PHASES: dict[str, Callable[[Any, Path], None]] = {"replicate": replicate, "lock": lock, "evaluate": evaluate, "render": render, "replay": replay}
