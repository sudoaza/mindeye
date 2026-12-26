"""Stage 8.7, phase A — the parents are what they claim to be, and what repetition is worth. Imported by `run_stage8_7.py`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import run_stage8_5 as s85  # first: it reads `--smoke` before the other runners are imported
import run_stage7_10 as s710
import run_stage8_0 as s80
import run_stage8_3 as s83
import run_stage8_4 as s84
import run_stage8_6 as s86
import stage8_6_held as held
import stage8_7_data as data
import numpy as np
import torch

from mindseye.cache import sha256_file, write_json
from mindseye.stage8_6_training import improvement
from mindseye.stage8_7_eval import KINDS, combine
from mindseye.stage8_7_repeats import noise_correlation
from mindseye.stage8_7_stream import row_digest
from mindseye.stage8_readout import CENTRE
from mindseye.stage8_spatial import bootstrap, by_image, composed, spatial_scores
from mindseye.stage8_validity import retrieval_scores

HOME = s80.W / "stage8_6"  # the verified copy of the final artifacts of Stage 8.6
MEASURES = ("pairwise", "top10", "cosine", "4x4")
TICKS = (310, 410, 510, 610, 710)  # updates of one presentation, 100 ms apart
_log = data._log


def laboratory(args: argparse.Namespace) -> s85.Lab:
    return s85.Lab(argparse.Namespace(**vars(args) | {"subjects": ["sub-01", "sub-02"], "smoke": True, "out_dir": s86.PARENT_DIR}))  # `smoke` means two subjects to the shared loader


@torch.no_grad()
def preflight(joint: s86.Joint, inv: data.Inventory, out: Path, second: Path) -> dict[str, Any]:
    """Digests, two copies that load alike, and the parents reproduced on fixed fit rows and on the validation images."""
    lab, cfg, dev = joint.lab, inv.cfg["parents"], joint.lab.run.dev
    name, atol = cfg["E86"]["file"].removesuffix(".pt"), cfg["parity_atol"]
    first, frozen = joint.dir / f"{name}.pt", json.loads((HOME / "decision_manifest.json").read_text())
    copies = {str(p): sha256_file(p) for p in (first, second)}
    checks = {"E86 digests": set(copies.values()) == {cfg["E86"]["sha256"]}, "8.6 split": lab.splits and lab.split_report["digest"] == cfg["split_digest_8_6"] == frozen["split"], "frozen modules": lab.checksum() == frozen["frozen"]}
    if not all(checks.values()):
        raise ValueError(f"the parents of Stage 8.6 are not reproduced: {checks} {copies}")
    e86 = joint.load(8, 33, name, rates=False)
    if any(m.training for k in ("student", "ubm", "affine") for m in e86[k].modules()):
        raise ValueError("a module is in training mode")
    rows = s85._take(lab.splits["fit"], np.linspace(0, len(lab.splits["fit"]["image"]) - 1, 32).astype(int))
    x, who = s84.cut(lab.run, rows, CENTRE).to(dev), torch.as_tensor(rows["subject"], device=dev)
    noise, gains, m = lab.noise(rows, rows["onset"] + CENTRE, s80.SEED), lab.parent["gains"], lab.run.model

    def outputs(state: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        o = state["student"](joint.encode(state, x, who))
        g, f = o["global"] * m.dino_scale[0] + m.dino_mean[0], held.expanded(o["grid"])
        return {"global": g, "field": f, "latent": composed(lab.run.position_mean, g, f, gains["global"], gains["spatial"])}

    t = joint.encode({"ubm": None, "affine": None}, x, who)  # R0 through its own modules, in full precision
    g, f = lab.c(t).float() * m.dino_scale[0] + m.dino_mean[0], lab.s0(t)
    r0 = {"global": g, "field": f, "latent": composed(lab.run.position_mean, g, f, gains["global"], gains["spatial"])}
    fresh = joint.load(8, 33, name, rates=False)
    joint.restore(fresh, torch.load(second, weights_only=True, map_location="cpu")["best"])
    pairs = {"R0: C and S0 against the untrained student": (r0, outputs(joint.start(1, 33))), "R0 with eight queries": (r0, outputs(joint.start(8, 33))),
             "E86: first against second copy": (outputs(e86), outputs(fresh)), "E86: twice the same call": (outputs(e86), outputs(e86))}
    gap = {k: {n: float((a[n] - b[n]).abs().max()) for n in a} for k, (a, b) in pairs.items()}
    if max(v for d in gap.values() for v in d.values()) > atol:
        raise ValueError(f"parity is worse than {atol}: {gap}")
    picture = lambda z: lab.run.image.decode(lab.run.image.refine(z[:8], noise[:8]))  # noqa: E731
    render = {k: float((picture(a["latent"]) - picture(b["latent"])).abs().max()) for k, (a, b) in pairs.items()}
    published, now = json.loads((HOME / "replicate.json").read_text()), {}
    for label, state, want in (("R0", joint.start(1, 33), published["R0"]), ("E86", e86, published["arms"]["eight participants, seed 33"]["scores"])):
        s = joint.scores(state)[0]
        now[label] = {k: {"now": s[k], "published": want[k]} for k in ("global", "global aligned", "spatial", "spatial aligned")}
    now["J of E86"] = improvement({k: v["now"] for k, v in now["E86"].items()}, joint.reference)
    report = {"schema": "stage8_7_preflight_v1", "zero_sealed_access": True, "checks": checks, "copies": copies, "rows": row_digest(rows), "tolerance": atol, "largest difference": gap, "largest pixel difference": render, "validation": now,
              "torch": torch.__version__, "gpu": torch.cuda.get_device_name() if dev.type == "cuda" else "cpu"}
    write_json(out / "preflight.json", s710._json_safe(report))
    _log(f"parity {gap}; pixels {render}; scores {now}")
    return report


@torch.no_grad()
def inherited(joint: s86.Joint, inv: data.Inventory, out: Path) -> dict[str, Any]:
    """Selection of B on rows that no training window of the parent C touches, and that no earlier training touches, against all rows. Seed 33 of every arm.

    A sensitivity analysis: these images already took part in the choice of epochs and rates, so nothing is chosen here. First every reloaded arm has to repeat the scores of its training run."""
    touched, ever, count = inv.inherited()
    known, whole = inv.rows["selection"], joint.val
    keys = lambda r: list(zip(*(np.asarray(r[k]).tolist() for k in ("subject", "rec", "onset", "image"))))  # noqa: E731
    seen = {k: t for k, t in zip(keys(known), np.stack([touched, ever], 1)) if k[0] in (0, 1)}
    if sorted(seen) != sorted(keys(whole)):
        raise ValueError("B was selected on other rows")
    touched, ever = np.stack([seen[k] for k in keys(whole)], 1)
    b = json.loads((out / "direct.json").read_text())
    arms, recorded = {"R0": joint.start(1, 33), "E86": joint.load(8, 33, inv.cfg["parents"]["E86"]["file"].removesuffix(".pt"), rates=False)}, {"R0": b["R0"]}
    joint.dir = out / "direct"
    for name in b["mean J"]:
        r = b["arms"][f"{name}, seed 33"]
        recorded[name] = r["used"]
        if name != "E86":
            arms[name] = joint.load(1 if name == "B2q1" else 8, 33, r["checkpoint"], rates=False)
            arms[name]["student"].tied = name == "B2t"  # not part of the state dictionary
    parts, values, replay = {"all": np.ones(len(touched), bool), "untouched by C": ~touched, "untouched by every earlier training": ~ever, "touched by C": touched}, {}, {}
    for part, at in parts.items():
        joint.val = s85._take(whole, np.flatnonzero(at))
        joint.val_at = joint.lab.selection_bank.at(joint.val["image"])
        for k in ("validation_eeg", "validation_tokens"):
            joint.__dict__.pop(k, None)
        values[part] = {}
        for name, state in arms.items():
            got, values[part][name] = joint.scores(state)
            if part == "all":
                replay[name] = max(abs(got[k] - recorded[name][k]) for k in ("global", "global aligned", "spatial", "spatial aligned"))
        if part == "all":
            _log(f"largest difference from the recorded scores: {replay}")
            if max(replay.values()) > 1e-5:
                raise ValueError("a reloaded arm does not repeat its recorded scores")
    pick = ("pairwise @ off-center", "pairwise @ aligned", "4x4 @ off-center", "4x4 @ aligned")
    j = lambda v, r: bootstrap((v[pick[0]] - r[pick[0]]) / 0.02 + (v[pick[2]] - r[pick[2]]) / 0.005)  # noqa: E731
    against = lambda ref: {p: {n: {"J": j(v, d[ref])} | {k: bootstrap(v[k] - d[ref][k]) for k in pick} for n, v in d.items() if n != ref} for p, d in values.items()}  # noqa: E731
    report = {"schema": "stage8_7_inherited_v2", "zero_sealed_access": True, "use": "sensitivity only, T stays fixed", "counts": count, "largest difference from the recorded scores": replay,
              "minus R0, seed 33": against("R0"), "minus E86, seed 33": against("E86"), "scores": {p: {n: {k: bootstrap(v[k]) for k in pick} for n, v in d.items()} for p, d in values.items()}}
    write_json(out / "inherited.json", s710._json_safe(report))
    _log(f"inherited: {({p: {n: round(v['J']['mean'], 2) for n, v in d.items()} for p, d in report['minus R0, seed 33'].items()})}")
    return report


@torch.no_grad()
def pixels(joint: s86.Joint, inv: data.Inventory, out: Path) -> dict[str, Any]:
    """What rounding does to a picture. One presentation of every inner image at 510 ms, one noise seed; E86 shows the size of a real difference."""
    lab, bank, dev, m = joint.lab, joint.lab.selection_bank, joint.lab.run.dev, joint.lab.run.model
    val, gains, image = lab.splits["validation"], lab.parent["gains"], lab.run.image
    rows = s85._take(val, np.unique(val["image"], return_index=True)[1])
    x, who, at = s84.cut(lab.run, rows, CENTRE), torch.as_tensor(rows["subject"], device=dev), bank.at(rows["image"])
    states = {"eight untrained queries": joint.start(8, 33), "E86": joint.load(8, 33, inv.cfg["parents"]["E86"]["file"].removesuffix(".pt"), rates=False)}
    acc: dict[str, dict[str, list[torch.Tensor]]] = {}
    for s in s85._slices(len(at), 64):
        t = joint.encode({"ubm": None, "affine": None}, x[s].to(dev), who[s])
        g, f = lab.c(t).float() * m.dino_scale[0] + m.dino_mean[0], lab.s0(t)
        jitter = torch.randn(g.shape, device=dev, generator=torch.Generator(dev).manual_seed(s.start))
        inputs = {"R0": (g, f), "R0 again": (g, f), "R0 with 1e-6 of noise": (g + 1e-6 * jitter, f)}
        for name, state in states.items():
            o = joint.mode(state, False)["student"](joint.encode(state, x[s].to(dev), who[s]))
            inputs[name] = (o["global"] * m.dino_scale[0] + m.dino_mean[0], held.expanded(o["grid"]))
        noise, base = lab.noise(s85._take(rows, s), rows["onset"][s] + CENTRE, s80.SEED), None
        for name, (a, b) in inputs.items():
            z = composed(lab.run.position_mean, a, b, gains["global"], gains["spatial"])
            refined = image.refine(z, noise)
            rgb = image.decode(refined)
            now = {"latent": z, "after the DiT": refined, "pixels without the DiT": image.decode(z), "pixels": rgb, "ConvNeXt": lab.convnext.encode_rgb_tensors(rgb).to(dev).float(),
                   "DINO": s85.decompose_dino_patches(image.rae._encode_rgb(rgb).float().flatten(2).transpose(1, 2), lab.run.position_mean)[0]}
            base = base or now
            off = {k: (now[k] - base[k]).abs().flatten(1) for k in ("latent", "after the DiT", "pixels without the DiT", "pixels")}
            values = {f"mean difference, {k}": v.mean(1) for k, v in off.items()} | {f"largest difference, {k}": v.amax(1) for k, v in off.items()} | {
                "share of pixel values off by more than 1/255": (off["pixels"] > 1 / 255).float().mean(1), "ConvNeXt": now["ConvNeXt"], "DINO": now["DINO"]} | {
                f"cosine with R0, {k}": torch.nn.functional.cosine_similarity(now[k], base[k]) for k in ("ConvNeXt", "DINO")}
            for k, v in values.items():
                acc.setdefault(name, {}).setdefault(k, []).append(v.float())
    gallery, scores, res = {"ConvNeXt": (bank.convnext.to(dev).float(), 0), "DINO": (bank.glob - lab.global_mean, lab.global_mean)}, {}, {}
    for name, d in acc.items():
        v = {k: torch.cat(q) for k, q in d.items()}
        scores[name] = {k: by_image(s85.pairwise_identification(v[k] - middle, y, at), at, len(bank.ids)) for k, (y, middle) in gallery.items()}
        res[name] = {k: {"mean": float(q.mean()), "smallest": float(q.min()), "largest": float(q.max())} for k, q in v.items() if k not in gallery} | {
            f"identification, {k}": bootstrap(q) for k, q in scores[name].items()} | {f"identification minus R0, {k}": bootstrap(q - scores["R0"][k]) for k, q in scores[name].items()}
    report = {"schema": "stage8_7_pixels_v1", "zero_sealed_access": True, "images": len(at), "gallery": len(bank.ids), "arms": res}
    write_json(out / "pixels.json", s710._json_safe(report))
    _log("pixels " + "; ".join(f"{n}: mean {v['mean difference, pixels']['mean']:.2e}, ConvNeXt cosine {v['cosine with R0, ConvNeXt']['mean']:.5f}, identification {100 * v['identification minus R0, ConvNeXt']['mean']:+.2f}" for n, v in res.items()))
    return report


@torch.no_grad()
def repeats(joint: s86.Joint, inv: data.Inventory, out: Path) -> dict[str, Any]:
    """C and E86 on inner images of eight participants. A presentation counts once, at 510 ms."""
    lab, cfg, bank, dev = joint.lab, inv.cfg["repeats"], joint.lab.selection_bank, joint.lab.run.dev
    for k in ("fit_tokens", "fit_bank", "validation_tokens"):  # 10 GB that only training needs
        lab.__dict__.pop(k, None)
    torch.cuda.empty_cache()
    s86.join(lab, s86.FURTHER)
    if lab.run.names[: len(inv.names)] != inv.names:
        raise ValueError("the order of the participants differs from the inventory")
    images = np.unique(lab.splits["validation"]["image"])
    n, middle, center = len(bank.ids), lab.global_mean, lab.stats["center"]
    row = lambda v: torch.as_tensor(v, device=dev)  # noqa: E731

    def rows_at(ages: tuple[int, ...]) -> dict[str, np.ndarray]:
        p = s83.training_presentations(argparse.Namespace(data=lab.run.data, spans=lab.run.spans), ages, 0)
        p = s85._take(p, np.flatnonzero(np.isin(p["image"], images)))
        if len(set(held.presentations(p))) != len(p["image"]):
            raise ValueError("a presentation appears twice")
        return p

    def scores(g: torch.Tensor, f: torch.Tensor, at: torch.Tensor) -> dict[str, torch.Tensor]:
        parts = [s85._slices(len(at), 2048), []]
        for s in parts[0]:
            q = retrieval_scores(g[s] - middle, bank.glob - middle, at[s])
            parts[1].append({k: q[k].double() for k in ("pairwise", "top10", "cosine")} | {"4x4": torch.cat([spatial_scores(f[s][w], bank.y(at[s][w]), center)["4x4"] for w in s85._slices(len(at[s]), 512)]).double()})
        return {k: torch.cat([p[k] for p in parts[1]]) for k in MEASURES}

    main, wide = rows_at((CENTRE,)), rows_at(TICKS)
    sets = {(kind, k): combine(main["image"], main["subject"], main["rec"], k, kind, cfg["max_combinations"]) for kind in KINDS for k in cfg["k"]}
    report: dict[str, Any] = {"schema": "stage8_7_repeats_v1", "zero_sealed_access": True, "gallery": n, "age_ms": CENTRE, "presentations": len(main["image"]), "images": len(np.unique(main["image"])),
                              "eligible": {f"{kind}, {k}": {"groups": len(np.unique(g)), "images": len(np.unique(main["image"][v[:, 0]])) if len(v) else 0, "combinations": len(v)} for (kind, k), (v, g) in sets.items()},
                              "unavailable": ["raw averages over different participants: each has an own affine, so an averaged window has no valid input"], "models": {}}
    arms = {"C": held.parent_arm(lab, lab.fields()["S0"]), "E86": held.student_arm(joint, joint.load(8, 33, inv.cfg["parents"]["E86"]["file"].removesuffix(".pt"), rates=False))}
    x, who, at = s84.cut(lab.run, main, CENTRE), row(main["subject"]), bank.at(main["image"])
    for name, arm in arms.items():
        ask = lambda w, p: (lambda q: (torch.cat([a[0] for a in q]).float(), torch.cat([a[1] for a in q]).half()))([arm(w[s].to(dev), p[s]) for s in s85._slices(len(w), 512)])  # noqa: B023, E731
        g, f = ask(x, who)
        one = scores(g, f, at)
        res: dict[str, Any] = {"one presentation": {k: bootstrap(by_image(v, at, n)) for k, v in one.items()}, "mean of predictions": {}, "mean of raw EEG": {}, "ticks": {}}
        for (kind, k), (v, group) in sets.items():
            label = f"{kind}, {k}"
            if not len(v):
                res["mean of predictions"][label] = None
                continue
            to, groups = at[row(v[:, 0])], row(group)
            single = {q: s[row(v)].mean(1) for q, s in one.items()}
            fused = [scores(g[row(v[s])].mean(1), f[row(v[s])].float().mean(1), to[s]) for s in s85._slices(len(v), 1024)]
            value = {q: torch.cat([p[q] for p in fused]) for q in MEASURES}
            res["mean of predictions"][label] = {q: {"single": bootstrap(by_image(single[q], to, n, groups)), "gain": bootstrap(by_image(value[q] - single[q], to, n, groups))} for q in MEASURES}
            if kind != "different participants":
                w = torch.cat([scores(*ask(x[torch.as_tensor(v[s])].mean(1), who[row(v[s, 0])]), to[s])["pairwise"] for s in s85._slices(len(v), 1024)])
                res["mean of raw EEG"][label] = {"gain": bootstrap(by_image(w - single["pairwise"], to, n, groups)), "minus the mean of predictions": bootstrap(by_image(w - value["pairwise"], to, n, groups))}
            _log(f"{name}, {label}: " + ", ".join(f"{q} {res['mean of predictions'][label][q]['gain']['mean']:+.4f}" for q in MEASURES))

        to, p = bank.at(wide["image"]), row(wide["subject"])
        seen = {a: ask(s84.cut(lab.run, wide, a), p) for a in TICKS}
        alone = {a: scores(*q, to) for a, q in seen.items()}

        def fuse(ages: Sequence[int], seen: Mapping[int, Any] = seen, to: torch.Tensor = to) -> dict[str, torch.Tensor]:
            mean = lambda n, s: sum(seen[a][n][s].float() for a in ages) / len(ages)  # noqa: E731
            parts = [scores(mean(0, s), mean(1, s), to[s]) for s in s85._slices(len(to), 1024)]
            return {k: torch.cat([q[k] for q in parts]) for k in MEASURES}

        ticks: dict[str, Any] = {"presentations": len(to), "images": len(to.unique()), "single": {f"{a} ms": bootstrap(by_image(alone[a]["pairwise"], to, n)) for a in TICKS}, "mean": {}, "the newest tick added": {}, "lags": {}}
        for ages in ((410, 510), (510, 610), (410, 510, 610, 710)):
            z = fuse(ages)["pairwise"]
            ticks["mean"][" ".join(map(str, ages))] = {"minus the mean of its ticks": bootstrap(by_image(z - torch.stack([alone[a]["pairwise"] for a in ages]).mean(0), to, n)), "minus 510 ms": bootstrap(by_image(z - alone[CENTRE]["pairwise"], to, n))}
        previous = fuse(TICKS[:1])["pairwise"]
        for k in range(2, len(TICKS) + 1):
            z = fuse(TICKS[:k])["pairwise"]
            ticks["the newest tick added"][f"{TICKS[k - 1]} ms"], previous = bootstrap(by_image(z - previous, to, n)), z
        v = combine(wide["image"], wide["subject"], wide["rec"], 2, "across runs", cfg["max_combinations"])[0]
        c = {a: q[0].clone() for a, q in seen.items()}
        for i in p.unique():
            for q in c.values():
                q[p == i] -= q[p == i].mean(0)
        pair, on = row(v), to[row(v[:, 0])]
        some = on.unique()
        dot = lambda a, b, swap: by_image(sum((c[a][pair[:, j]] * c[b][pair[:, 1 - j if swap else j]]).sum(1) for j in (0, 1)) / 2, on, n)[some].cpu().numpy()  # noqa: B023, E731
        for lag in range(1, len(TICKS)):
            each = [noise_correlation(*({k: dot(*ab, swap) for k, ab in (("ab", (a, b)), ("aa", (a, a)), ("bb", (b, b)))} for swap in (False, True))) for a, b in zip(TICKS, TICKS[lag:])]
            ticks["lags"][f"{100 * lag} ms"] = {"fresh samples of 100": min(20 * lag, 100), "residual correlation": float(np.mean([e["mean"] for e in each])), "each": each}
        res["ticks"] = ticks
        report["models"][name] = res
        _log(f"{name}, lags { {k: round(q['residual correlation'], 3) for k, q in ticks['lags'].items()} }, newest tick { {k: round(100 * q['mean'], 2) for k, q in ticks['the newest tick added'].items()} }")
        report["models"][name]["stride"] = _strides(lab, rows_at, bank, ask, scores)
    write_json(out / "repeats.json", s710._json_safe(report))
    return report


def _strides(lab: s85.Lab, rows_at: Any, bank: s85.Bank, ask: Any, scores: Any) -> dict[str, Any]:
    """At the deadline 510 ms after an onset the last update is up to one stride old. Mean over clocks in steps of 20 ms, on the same presentations."""
    ages = tuple(range(CENTRE - 480, CENTRE + 1, 20))
    rows = rows_at(ages)
    if not len(rows["image"]):
        return {"presentations": 0}
    at, who = bank.at(rows["image"]), torch.as_tensor(rows["subject"], device=lab.run.dev)
    v = torch.stack([scores(*ask(s84.cut(lab.run, rows, a), who), at)["pairwise"] for a in ages])
    own = {s: by_image(v[torch.tensor([CENTRE - a < s for a in ages], device=v.device)], at, len(bank.ids)) for s in (100, 500)}
    return {"presentations": len(at), "images": len(at.unique())} | {f"every {s} ms": bootstrap(q) for s, q in own.items()} | {"100 - 500 ms": bootstrap(own[100] - own[500])}
