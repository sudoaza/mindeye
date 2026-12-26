#!/usr/bin/env python3
"""Stage 8.7, phases A and B — repeated looks at an image, one against eight queries, and longer training.

    python scripts/stage8_7_preplan.py --phases reliability queries sheets --scratch /workspace/things-eeg2/stage8_0 --out-dir /workspace/things-eeg2/stage8_7

`reliability` separates three kinds of repetition that Stage 8.6 mixed: another presentation to the same participant, a presentation to another one, and
another window of the same presentation. `queries` trains the eight-participant recipe with one query, which Stage 8.6 lacks, and trains both models longer.
Both read validation images only. `sheets` makes two complementary blind forms from pictures that Stage 8.6 already rendered; nothing is scored.
The output directory needs `labels.pt` and `joint/` with the final checkpoints of Stage 8.6, and `render86/` with its pictures. `score` needs `answers.csv`.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Callable, Mapping

import run_stage8_5 as s85  # first: it reads `--smoke` before the other runners are imported
import run_stage7_10 as s710
import run_stage8_0 as s80
import run_stage8_3 as s83
import run_stage8_6 as s86
import stage8_6_held as held
import numpy as np
import torch
from safetensors.torch import load_file

from mindseye.cache import write_json
from mindseye.stage8_7_repeats import KINDS, forms, independent_windows, longer_choice, noise_correlation, query_choice, score_forms, subsets
from mindseye.stage8_readout import CENTRE, UNSEEN
from mindseye.stage8_spatial import bootstrap, by_image
from mindseye.stage8_validity import donors, retrieval_scores

SEEDS = (33, 34, 35)
STEPS_MS = (410, 510, 610)  # updates every 100 ms, as in the live setting; neighbours share 80% of their samples
MODELS = ("R0", "neural")
s86.EPOCHS[5] = 24
MODES = ("continued", "reopened")


def _log(msg: str) -> None:
    print(f"[Stage8.7 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _final(seed: int) -> str:
    return f"eight_s{seed}_b3_continued_b4"


# ---------------------------------------------------------------------------
# A. Repetitions
# ---------------------------------------------------------------------------


@torch.no_grad()
def reliability(joint: s86.Joint, out: Path) -> None:
    lab, bank, dev = joint.lab, joint.lab.selection_bank, joint.lab.run.dev
    more = s86.join(lab, s86.FURTHER)["validation"]
    val = lab.splits["validation"]
    rows = {k: np.concatenate([val[k], more[k]]) for k in ("subject", "rec", "onset", "image")}
    ages = sorted({*s85.PRIMARY, *STEPS_MS})
    valid = set(held.presentations(s83.training_presentations(argparse.Namespace(data=lab.run.data, spans=lab.run.spans), ages, 0)))
    wide = np.array([k in valid for k in held.presentations(rows)])
    image, subject, n, gallery = bank.at(rows["image"]), rows["subject"], len(bank.ids), bank.glob - lab.global_mean
    index, who = image.cpu().numpy(), torch.as_tensor(subject, device=dev)
    score = lambda z, at: retrieval_scores(z, gallery, at)["pairwise"]  # noqa: E731
    row = lambda v: torch.as_tensor(v, device=dev)  # noqa: E731
    report: dict[str, Any] = {"schema": "stage8_7_reliability_v1", "zero_sealed_access": True, "gallery": n, "rows": {lab.run.names[i]: int((subject == i).sum()) for i in np.unique(subject)},
                              "rows valid at all timings": int(wide.sum()), "models": {}}
    first = [np.flatnonzero(val["image"] == j)[:2] for j in np.unique(val["image"])]
    first = [v for v in first if len(v) == 2]
    report["pairs of Stage 8.6"] = {"images": len(first), "with two participants": int(sum(val["subject"][a] != val["subject"][b] for a, b in first))}
    sets = {(kind, k): subsets(index, subject, k, kind) for kind in KINDS for k in (2, 3, 4)}
    pairs = sets["within", 2]
    close = (rows["rec"][pairs[:, 0]] == rows["rec"][pairs[:, 1]]) & (np.abs(rows["onset"][pairs[:, 0]] - rows["onset"][pairs[:, 1]]) < 1000)
    report["pairs of one participant"] = {"pairs": len(pairs), "images": len(np.unique(index[pairs[:, 0]])), "in one recording": int((rows["rec"][pairs[:, 0]] == rows["rec"][pairs[:, 1]]).sum()), "less than 1 s apart": int(close.sum())}
    if close.any():
        raise ValueError("two presentations of a pair share samples")
    arms = {"R0": held.parent_arm(lab, lab.fields()["S0"]), "neural": held.student_arm(joint, joint.load(8, 33, _final(33), rates=False))}
    for name, arm in arms.items():
        z = {}
        for a in ages:
            use = np.arange(len(index)) if a in s85.PRIMARY else np.flatnonzero(wide)
            z[a] = torch.full((len(index), gallery.shape[1]), torch.nan, device=dev)
            z[a][row(use)] = torch.cat([held._predict(lab, arm, s85._take(rows, use[s]), a)[0] for s in s85._slices(len(use), 512)]).float() - lab.global_mean
        alone = {a: torch.full((len(index),), torch.nan, device=dev, dtype=torch.double) for a in ages}
        for a in ages:
            ok = torch.isfinite(z[a][:, 0])
            alone[a][ok] = score(z[a][ok], image[ok]).double()
        res: dict[str, Any] = {"looks": {}, "windows": {}, "similarity": {}, "errors of two windows": {}}
        report["models"][name] = res
        gains: dict[tuple[str, int], torch.Tensor] = {}

        for (kind, k), v in sets.items():  # 1 and 2: more presentations
            at = image[row(v[:, 0])]
            for label, times in (("aligned", (CENTRE,)), ("off-center", UNSEEN)):
                one, both = (by_image(torch.stack(q), at, n) for q in ([alone[a][row(v)].mean(1) for a in times], [score(z[a][row(v)].mean(1), at) for a in times]))
                gains[kind, k, label] = both - one
                res["looks"][f"{kind}, {k}, {label}"] = {"subsets": len(v), "one": bootstrap(one), "mean": bootstrap(both), "gain": bootstrap(both - one)}
        for label in ("aligned", "off-center"):
            res["looks"][f"within - between, 2, {label}, same images"] = bootstrap(gains["within", 2, label] - gains["between", 2, label])

        for label, times in {"five windows, 470 to 550 ms": sorted(s85.PRIMARY), "two windows, 470 and 550 ms": (470, 550), "three windows, 410 to 610 ms": STEPS_MS}.items():  # 3: more windows of one presentation
            ok = torch.isfinite(sum(alone[a] for a in times))
            fused, centre = score(torch.stack([z[a][ok] for a in times]).mean(0), image[ok]), alone[CENTRE][ok]
            res["windows"][label] = {"presentations": int(ok.sum()), "fused": bootstrap(by_image(fused, image[ok], n)), "minus the mean of single windows": bootstrap(by_image(fused - torch.stack([alone[a][ok] for a in times]).mean(0), image[ok], n)),
                                     "minus the window at 510 ms": bootstrap(by_image(fused - centre, image[ok], n))}
        ok = row(wide)
        res["single window"] = {f"{a} ms": bootstrap(by_image(alone[a][ok], image[ok], n)) for a in ages}

        centred = {a: v.clone() for a, v in z.items()}  # without the mean prediction of the participant
        for a, v in centred.items():
            for i in np.unique(subject):
                own = who == int(i)
                v[own] -= v[own].nanmean(0)
        unit = torch.nn.functional.normalize(centred[CENTRE], dim=1)
        other = donors(image, who, torch.Generator(dev).manual_seed(s80.SEED))
        for label, (p, q) in {"same participant": row(sets["within", 2]).T, "another participant": row(sets["between", 2]).T, "another image, same participant": (torch.arange(len(index), device=dev), other)}.items():
            res["similarity"][label] = bootstrap(by_image((unit[p] * unit[q]).sum(1), image[p], n))
        use = row(pairs[wide[pairs].all(1)])
        at = image[use[:, 0]]
        shown = torch.unique(at)
        table = {}
        for a in ages:
            for b in ages:
                same = torch.stack([(centred[a][use[:, i]] * centred[b][use[:, i]]).sum(1) for i in (0, 1)]).mean(0)
                again = torch.stack([(centred[a][use[:, i]] * centred[b][use[:, 1 - i]]).sum(1) for i in (0, 1)]).mean(0)
                table[a, b] = tuple(by_image(v, at, n)[shown].cpu().numpy() for v in (same, again))
        corr = {(a, b): noise_correlation({"ab": table[a, b][0], "aa": table[a, a][0], "bb": table[b, b][0]}, {"ab": table[a, b][1], "aa": table[a, a][1], "bb": table[b, b][1]}) for a in ages for b in ages if a < b}
        res["errors of two windows"] = {f"{a} and {b} ms": v for (a, b), v in corr.items()}
        res["share of the image in the prediction"] = {f"{a} ms": float(table[a, a][1].mean() / table[a, a][0].mean()) for a in ages}
        full = lambda times: np.array([[1.0 if a == b else corr[min(a, b), max(a, b)]["mean"] for b in times] for a in times])  # noqa: E731
        res["independent windows"] = {"five, 470 to 550 ms": independent_windows(full(sorted(s85.PRIMARY))), "three, 410 to 610 ms": independent_windows(full(STEPS_MS))}
        g = lambda k: 100 * res["looks"][k]["gain"]["mean"]  # noqa: E731
        _log(f"{name}: gain of a second look {g('within, 2, aligned'):.1f} (same participant), {g('between, 2, aligned'):.1f} (another); similarity {({k: round(v['mean'], 3) for k, v in res['similarity'].items()})}; "
             f"windows {({k: round(100 * v['minus the window at 510 ms']['mean'], 2) for k, v in res['windows'].items()})}; independent {res['independent windows']}")
    write_json(out / "reliability.json", s710._json_safe(report))


# ---------------------------------------------------------------------------
# B. One query against eight, and longer training
# ---------------------------------------------------------------------------


def _reopen(state: Mapping[str, Any]) -> None:
    """Every group that was trained starts again with a warmup and its peak rate. The moments stay."""
    for s in state["schedule"].state.values():
        if s["unlocked"]:
            s |= {"unlocked": False, "steps": 0, "halvings": 0, "best": None, "bad": 0, "frozen": False}


def queries(joint: s86.Joint, out: Path) -> None:
    """The recipe of the eight-participant model, with one query. Then both go on for 24 passes, in the way that is better for seed 33."""
    more, w = s86.join(joint.lab, s86.FURTHER), s86._loss_weights(())
    joint.widen(more["fit"])
    results: dict[str, dict[str, Any]] = {}
    people: dict[str, list[dict[str, dict[str, torch.Tensor]]]] = {}
    names = {(8, s): _final(s) for s in SEEDS} | {(1, s): f"eightQ1_s{s}_b3_continued_b4" for s in SEEDS}

    def keep(label: str, seed: int, r: dict[str, Any], state: Mapping[str, Any]) -> None:
        results[f"{label}, seed {seed}"] = r
        people.setdefault(label, []).append(joint.by_person(state, more["validation"]))
        torch.cuda.empty_cache()

    for seed in SEEDS:
        state = joint.start(1, seed)
        for number in (1, 2):
            joint.block(f"eightQ1_s{seed}_b{number}", state, number, seed, w)
        state = joint.adapted(state, False)
        joint.block(f"eightQ1_s{seed}_b3", state, 3, seed, w)
        keep("one query", seed, joint.block(names[1, seed], state, 4, seed, w), state)
        state = joint.load(8, seed, names[8, seed], rates=False)
        s, values = joint.scores(state)
        keep("eight queries", seed, {"used": s | {"J": s86.improvement(s, joint.reference)}, "values": values}, state)

    def longer(q: int, seed: int, mode: str) -> dict[str, Any]:
        state = joint.load(q, seed, names[q, seed])
        if mode == "reopened":
            _reopen(state)
        r = joint.block(f"{names[q, seed]}_{mode}_b5", state, 5, seed, w)
        keep(f"{'one query' if q == 1 else 'eight queries'}, {mode}", seed, r, state)
        return r

    tried = {m: float(np.mean([longer(q, SEEDS[0], m)["used"]["J"] for q in (1, 8)])) for m in MODES}
    mode = max(tried, key=tried.get)
    for seed in SEEDS[1:]:
        for q in (1, 8):
            longer(q, seed, mode)

    groups = ["one query", "eight queries", f"one query, {mode}", f"eight queries, {mode}"]
    mean = {g: {k: torch.stack([results[f"{g}, seed {s}"]["values"][k] for s in SEEDS]).mean(0) for k in next(iter(results.values()))["values"]} for g in groups}
    over = [(groups[1], groups[0]), (groups[3], groups[2]), (groups[2], groups[0]), (groups[3], groups[1])]
    table = s85.compare(mean | {"R0": joint.scores(joint.start(1, 33))[1]}, over + [(g, "R0") for g in groups])
    diff = lambda a, b: table["differences"][f"{a} - {b}"]  # noqa: E731
    gain = {g: float(np.mean([results[f"{g}, {mode}, seed {s}"]["used"]["J"] - results[f"{g}, seed {s}"]["used"]["J"] for s in SEEDS])) for g in groups[:2]}
    use = {g: longer_choice(gain[g], diff(f"{g}, {mode}", g)) for g in gain}
    count = query_choice(diff(groups[3], groups[2]) if any(use.values()) else diff(groups[1], groups[0]))
    kind = "one query" if count == 1 else "eight queries"
    each = {who: s85.compare({g: {k: torch.stack([p[who][k] for p in people[g]]).mean(0) for k in people[g][0][who]} for g in groups}, over) for who in people[groups[0]][0]}
    looks = {f"{q}, seed 33": s86._queries(joint, joint.load(q, 33, names[q, 33], rates=False)) for q in (8, 1)}
    choice = {"queries": count, "longer": use[kind], "mode": mode, "J of the modes": tried, "J that longer training adds": gain, "checkpoint": names[count, 33] + (f"_{mode}_b5" if use[kind] else "")}
    write_json(out / "queries.json", s710._json_safe({"schema": "stage8_7_queries_v1", "zero_sealed_access": True, "R0": joint.reference, "choice": choice, "mean of seeds": table, "further participants": each, "queries after LoRA": looks,
                                                      "arms": {k: {n: v for n, v in r.items() if n != "values"} for k, r in results.items()}}))
    _log(f"J: {({k: round(r['used']['J'], 2) for k, r in results.items()})}; choice {choice}")


# ---------------------------------------------------------------------------
# Blind forms
# ---------------------------------------------------------------------------


def sheets(joint: s86.Joint, out: Path) -> None:
    """Two forms with 64 trials each. An identity is shown with R0 in one form and with the neural model in the other. The key is a separate file."""
    from PIL import Image, ImageDraw

    lab = joint.lab
    rows, bank = lab.held["rows"], lab.held_bank
    order, count, chosen = held.panel(rows)
    key, pictures = held.presentations(rows), {m: {} for m in MODELS}
    for age in UNSEEN:
        piece, shown = load_file(str(out / "render86" / f"{age}_{s85.RENDER_SEEDS[0]}.safetensors")), [k for k in key if chosen.get(k) == age]
        for m in MODELS:
            got = piece[f"{m}|{held.STAGE}|rgb"]
            if len(got) != len(shown):
                raise ValueError(f"{len(got)} pictures for {len(shown)} presentations")
            pictures[m].update(zip(shown, got))
    old = {tuple(v["presentation"]) for v in json.loads((out / "blind_key86.json").read_text()).values()}
    if old != set(order[:count]):
        raise ValueError("the panel of Stage 8.6 is not reproduced")
    at = dict(zip(key, bank.at(rows["image"]).tolist()))
    close = torch.nn.functional.normalize(bank.glob - lab.global_mean, dim=1)
    tile, width, answers = 170, 2, {}
    for f, trials in enumerate(forms(order[:count], [k[0] for k in order[:count]], MODELS, s80.SEED), 1):
        sheet = Image.new("RGB", (width * (3 * tile + 40), -(-len(trials) // width) * (tile + 26)), "white")
        draw = ImageDraw.Draw(sheet)
        for j, t in enumerate(trials):
            k, x, y = t["identity"], j % width * (3 * tile + 40), j // width * (tile + 26)
            right = at[k]
            wrong = int((close @ close[right]).topk(min(40, len(close))).indices[-1])  # as in Stage 8.6: similar, but not a near copy
            draw.text((x + 2, y + 4), f"{j + 1:02d}   reconstruction  |  a  |  b", fill="black")
            for c, v in enumerate((pictures[t["model"]][k], *((bank.rgb[right], bank.rgb[wrong]) if t["answer"] == "a" else (bank.rgb[wrong], bank.rgb[right])))):
                sheet.paste(Image.fromarray(v.permute(1, 2, 0).cpu().numpy()).resize((tile, tile)), (x + c * tile, y + 20))
            answers.setdefault(str(f), {})[f"{j + 1:02d}"] = t | {"identity": list(k), "timing_ms": chosen[k]}
        sheet.save(out / f"blind_form_{f}.jpg", quality=88)
    write_json(out / "blind_forms_key.json", answers)
    with (out / "answers_template.csv").open("w", newline="") as file:
        csv.writer(file).writerows([("evaluator", "form", "trial", "choice", "confidence")])
    _log(f"two forms with {count} trials")


def score(out: Path) -> None:
    with (out / "answers.csv").open(newline="") as file:
        r = score_forms(json.loads((out / "blind_forms_key.json").read_text()), list(csv.DictReader(file)), MODELS)
    write_json(out / "recognition.json", {"schema": "stage8_7_recognition_v1"} | r)
    _log(json.dumps(r))


PHASES: dict[str, Callable[[s86.Joint, Path], None]] = {"reliability": reliability, "queries": queries, "sheets": sheets}


def main() -> None:
    args = s710.parse_args([*PHASES, "score"], s80.W / "stage8_7", s80.W / "stage8_0", __doc__)
    args.subjects, args.smoke = list(s710.STAGE7_1_TRAIN_SUBJECTS)[:2], True  # the shared loader reads `smoke` as "two subjects"
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    for name in args.phases:
        t0 = time.time()
        if name == "score":
            score(out)
        else:  # every phase adds participants, so each one starts from the two of the splits
            lab = s85.Lab(argparse.Namespace(**vars(args) | {"out_dir": s86.PARENT_DIR}))
            joint = s86.Joint(lab, out)
            PHASES[name](joint, out)
            del lab, joint
            torch.cuda.empty_cache()
        _log(f"{name} finished in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
