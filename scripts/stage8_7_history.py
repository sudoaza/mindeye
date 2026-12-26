"""Stage 8.7, phase D — the cheapest ways in which earlier predictions could help the current one. Nothing is trained but five weights. Imported by `run_stage8_7.py`."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Sequence

import run_stage8_5 as s85  # first: it reads `--smoke` before the other runners are imported
import run_stage7_10 as s710
import stage8_7_data as data
import stage8_7_evidence as evidence
import stage8_7_sustained as sustained
import numpy as np
import torch
import torch.nn.functional as F

from mindseye.cache import sha256_file, write_json
from mindseye.stage7_12_retention import TRAINABLE
from mindseye.stage8_7_eval import ema, history, mix, switch_errors
from mindseye.stage8_7_stream import TICK, label, quality, ticks
from mindseye.stage8_7_train import gallery, identity_schedule, task_loss
from mindseye.stage8_spatial import bootstrap, by_image, expanded, pooled
from mindseye.stage8_stream import WINDOW
from mindseye.stage8_validity import retrieval_scores

BATCH, NEAR = 128, 10  # aligned: at most 10 ms from the trained age
_log = data._log


class Things:
    """The streams of eight participants with the images that they show. The model is T."""

    primary, guard = "nearest", "aligned"

    def __init__(self, lab: s85.Lab, inv: data.Inventory, out: Path) -> None:
        self.inv, self.dev, cfg = inv, lab.run.dev, inv.cfg["things"]
        home, lab.args.out_dir = lab.args.out_dir, out / "direct"  # where phase B left the targets
        fit = s85.build_bank(lab, "fit87", inv.rows["fit"]["image"], TRAINABLE, False)
        lab.args.out_dir = home
        inner, self.middle = lab.selection_bank, pooled(lab.stats["center"][None], 4)[0]
        small = lambda b: torch.cat([pooled(b.y(torch.arange(len(b.ids), device=self.dev)[s]), 4) for s in s85._slices(len(b.ids))]) - self.middle  # noqa: E731
        ids = torch.cat([fit.ids, inner.ids])
        self.targets = {"glob": torch.cat([fit.glob, inner.glob]).float() - lab.global_mean, "grid": torch.cat([small(fit), small(inner)])}
        self.pool, self.shown = torch.arange(len(fit.ids), device=self.dev), torch.arange(len(fit.ids), len(ids), device=self.dev)
        self.energy = float(self.targets["grid"][self.pool].square().mean())
        row = {int(i): k for k, i in enumerate(ids.tolist())}
        if len(row) != len(ids):
            raise ValueError("an image is in two roles")
        streams, phases, first, table = inv.streams(), inv.cfg["stream"]["inner_phases_ms"], 0, []
        self.signals = [v["signal"] for v in streams.values()]
        jobs = [(k, p) for k in streams for p in phases]
        with ThreadPoolExecutor(24) as pool:
            good = dict(zip(jobs, pool.map(lambda j: quality(streams[j[0]]["signal"], j[1]), jobs)))
        for n, ((i, _), v) in enumerate(streams.items()):
            known = np.array([row.get(int(q), -1) for q in v["image"]])
            for p in phases:
                for role in ("fit", "selection"):
                    t = ticks(v["parts"][role], good[list(streams)[n], p], p)
                    k = label(t, v["onset"], v["wanted"][role], cfg["stream_age_ms"], cfg["stream_tolerance_ms"])
                    on = (k >= 0) & (known[k] >= 0)
                    table.append({"person": np.full(len(t), i), "place": np.full(len(t), n), "end": t.end, "prior": t.prior, "role": np.full(len(t), role == "selection"), "scored": on, "image": np.where(on, known[k], -1),
                                  "before": np.where(on & (k > 0), known[k - 1], -1), "presentation": np.where(on, first + k, -1), "age": np.where(on, t.end - v["onset"][k], -1)})
            first += len(v["onset"])
        self.table = {k: np.concatenate([t[k] for t in table]) for k in table[0]}

    def model(self, lab: s85.Lab, out: Path, seed: int) -> tuple[sustained.Direct, dict[str, str]]:
        r = json.loads((out / "direct.json").read_text())
        name = r["arms"][f"{r['T']['family']}, seed {seed}"]["checkpoint"]
        path = (evidence.HOME / "joint" if r["T"]["family"] == "E86" else out / "direct") / f"{name}.pt"
        m = sustained.Direct(lab, torch.load(path, weights_only=True, map_location="cpu")["best"], r["T"]["family"] == "B2t", 0)
        self.affine = torch.tensor([lab.run.stack.affine.index_for_subject(n) for n in self.inv.names], device=self.dev)
        return m, {"checkpoint": name, "sha256": sha256_file(path)}

    def windows(self, rows: np.ndarray) -> torch.Tensor:
        t = self.table
        return torch.from_numpy(np.stack([self.signals[n][:, (e - WINDOW) // 5 : e // 5] for n, e in zip(t["place"][rows], t["end"][rows])])).to(self.dev).float()

    def person(self, model: sustained.Direct, rows: np.ndarray) -> torch.Tensor:
        return self.affine[torch.as_tensor(self.table["person"][rows], device=self.dev)] - model.first

    def groups(self, rows: np.ndarray) -> dict[str, np.ndarray]:
        t = self.table
        return {"nearest": np.arange(len(rows)), "aligned": np.flatnonzero(np.abs(t["age"][rows] - self.inv.cfg["things"]["stream_age_ms"]) <= NEAR), "nearest, three before": np.flatnonzero(t["prior"][rows] >= 3),
                "nearest, sub-01 and 02": np.flatnonzero(t["person"][rows] < 2)}


class Nod:
    """The runs of phase C. The model is N."""

    primary, guard = "late", "early"

    def __init__(self, lab: s85.Lab, inv: data.Inventory, out: Path) -> None:
        self.inv, self.dev, self.s = inv, lab.run.dev, sustained.Sustained(lab, inv, out)
        s, t = self.s, self.s.table
        self.targets, self.middle, self.energy, self.pool, self.shown = s.bank, s.center["grid"], s.energy, s.pool, s.shown
        row = {n: k for k, n in enumerate(s.names)}
        count = max(a + len(inv.nod_runs[k]["onset"]) for k, (_, a) in s.start.items())
        shown = np.full(count, -1)  # image of every presentation, and of the one before it in the same run
        for k, (_, a) in s.start.items():
            v = inv.nod_runs[k]
            shown[a : a + len(v["onset"])] = [row[i] if own else -1 for i, own in zip(v["image"], v["own"])]
        starts = np.array([a for _, a in s.start.values()])
        before = np.where(np.isin(np.arange(count), starts), -1, np.roll(shown, 1))
        self.table = {k: t[k] for k in ("person", "end", "prior", "image", "presentation", "age", "at")} | {"role": t["role"] == 2, "fit": t["role"] == 0, "scored": t["active"], "before": np.where(t["active"], before[t["presentation"]], -1), "place": t["run"] * 100 + t["phase"]}

    def model(self, lab: s85.Lab, out: Path, seed: int) -> tuple[sustained.Direct, dict[str, str]]:
        r = json.loads((out / "sustained.json").read_text())
        name = sustained.file("both", r["N"]["sampler"], seed)
        path = out / "nod" / f"{name}.pt"
        return sustained.Direct(lab, torch.load(path, weights_only=True, map_location="cpu")["best"], r["T"]["family"] == "B2t", len(self.s.people)), {"checkpoint": name, "sha256": sha256_file(path)}

    def windows(self, rows: np.ndarray) -> torch.Tensor:
        return self.s.windows(rows)

    def person(self, model: sustained.Direct, rows: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(self.table["person"][rows], device=self.dev)

    def groups(self, rows: np.ndarray) -> dict[str, np.ndarray]:
        t, edge = self.table, self.s.cfg["late_ms"][0]
        return {"late": np.flatnonzero(t["age"][rows] >= edge), "early": np.flatnonzero(t["age"][rows] < edge)} | {f"late, {p}": np.flatnonzero((t["age"][rows] >= edge) & (t["person"][rows] == i)) for i, p in enumerate(self.s.people)}


# ---------------------------------------------------------------------------


@torch.no_grad()
def predict(d: Things | Nod, model: sustained.Direct, rows: np.ndarray, change: Any = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Native predictions with the fit mean removed. `change(x, part)` may replace samples of the windows."""
    model.train(False)
    g, f = [], []
    for part in s85._slices(len(rows)):
        x = d.windows(rows[part])
        a, b = model.read(model.tokens(x if change is None else change(x, part), d.person(model, rows[part])))
        g.append(a), f.append(b)
    return torch.cat(g), torch.cat(f)


def scores(d: Things | Nod, g: torch.Tensor, f: torch.Tensor, rows: np.ndarray) -> dict[str, torch.Tensor]:
    """One value per scored update; `switch` is undefined where the target of the previous image may not be used."""
    image, before = (torch.as_tensor(d.table[k][rows], device=d.dev) for k in ("image", "before"))
    r = retrieval_scores(g, d.targets["glob"][d.shown], image - d.shown[0] if isinstance(d, Things) else torch.searchsorted(d.shown, image))
    seen = torch.cat([pooled(expanded(f[k] + d.middle), 4) for k in s85._slices(len(f))]) - d.middle
    v = {k: r[k].double() for k in ("pairwise", "top10", "cosine")} | {"4x4": F.cosine_similarity(seen.flatten(1), d.targets["grid"][image].flatten(1)).double()}
    wrong = switch_errors(g, d.targets["glob"][image], d.targets["glob"][before.clamp(min=0)])
    return v | {"switch": torch.where((before >= 0) & (before != image), wrong, torch.nan)}


def reduced(d: Things | Nod, v: Mapping[str, torch.Tensor], rows: np.ndarray, groups: Mapping[str, np.ndarray]) -> dict[str, torch.Tensor]:
    """One value per image, for every measure and group of updates."""
    image, shown = (torch.as_tensor(d.table[k][rows], device=d.dev) for k in ("image", "presentation"))
    return {f"{k}, {name}": by_image(x[at], image[at], len(d.targets["glob"]), shown[at]) for name, at in groups.items() if len(at) for k, x in v.items()}


def fitted(d: Things | Nod, model: sustained.Direct, seed: int) -> dict[str, Any]:
    """Five nonnegative weights for the current and four earlier predictions, by the task loss on fit updates. T and N were trained on these images, so their fit predictions are better than new ones."""
    cfg, t, rng = d.inv.cfg["D"], d.table, np.random.default_rng([seed, 90])
    fit = np.flatnonzero(t["scored"] & (t["fit"] if "fit" in t else ~t["role"]))
    fit = fit[np.argsort(t["presentation"][fit], kind="stable")]
    _, first, n = np.unique(t["presentation"][fit], return_index=True, return_counts=True)
    order = identity_schedule(t["image"][fit[first]], t["person"][fit[first]], cfg["tap_updates"], BATCH, seed)
    steps = [fit[first[k] + (rng.random(len(k)) * n[k]).astype(int)] for k in (s[s >= 0] for s in order)]
    past = [history(t["prior"], cfg["taps"], s) for s in steps]
    need = np.unique(np.concatenate([p[p >= 0] for p in past]))
    g, f = (v.half() for v in predict(d, model, need))
    logits = torch.zeros(2, cfg["taps"], device=d.dev, requires_grad=True)
    opt, losses = torch.optim.Adam([logits], lr=cfg["tap_lr"]), []
    for k, (rows, p) in enumerate(zip(steps, past)):
        at = torch.as_tensor(np.searchsorted(need, np.maximum(p, need[0])), device=d.dev)
        valid, w = torch.as_tensor(p >= 0, device=d.dev), logits.softmax(1)
        image = torch.as_tensor(t["image"][rows], device=d.dev)
        loss = sum(task_loss(mix(g[at].float(), valid, w[0]), mix(f[at].float(), valid, w[1]), image, gallery(image, d.pool, BATCH, (seed, 90, k)), d.targets, d.energy, torch.ones(len(rows), device=d.dev)).values())
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    w = logits.detach().softmax(1).tolist()
    return {"global": w[0], "spatial": w[1], "loss, first and last 20 updates": [float(np.mean(losses[:20])), float(np.mean(losses[-20:]))]}


def policies(cfg: Mapping[str, Any], taps: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Weights of the current and earlier predictions, or the share of the previous output. `memory` in updates: ties go to the shorter one."""
    size = cfg["taps"]
    even = lambda n: [1 / n] * n + [0.0] * (size - n)  # noqa: E731
    return {"direct": {"taps": even(1), "memory": 1}, "last": {"taps": [0.0, 1.0] + [0.0] * (size - 2), "memory": 2}} | {f"mean of {n}": {"taps": even(n), "memory": n} for n in cfg["windows"]} | {
        f"EMA {w}": {"ema": w, "memory": 1 / (1 - w)} for w in cfg["ema"]} | {"five taps": {"taps": taps["global"], "spatial": taps["spatial"], "memory": size}}


def evaluate(d: Things | Nod, model: sustained.Direct, taps: Mapping[str, Any]) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, Any]]:
    """Every policy on all scored inner updates, cold starts included. On NOD also at 810 ms against what was known at 510 ms."""
    cfg, t = d.inv.cfg["D"], d.table
    inner = np.flatnonzero(t["role"])
    prior, end = t["prior"][inner], t["end"][inner]
    past = history(prior, cfg["taps"])
    if any((end[at] - end[past[at, k]] != k * TICK).any() for k in range(1, cfg["taps"]) for at in [np.flatnonzero(past[:, k] >= 0)]):
        raise ValueError("a state is not a chain of updates every 100 ms")
    g, f = predict(d, model, inner)
    at = np.flatnonzero(t["scored"][inner])
    rows, to = inner[at], torch.as_tensor(at, device=d.dev)
    near, valid = torch.as_tensor(np.maximum(past[at], 0), device=d.dev), torch.as_tensor(past[at] >= 0, device=d.dev)
    groups, values, pair = d.groups(rows), {}, {}
    if isinstance(d, Nod):
        key = t["person"][rows] * 10**9 + t["place"][rows] * 10**5 + t["presentation"][rows]
        ends = []
        for age in d.s.cfg["pair_ms"]:
            on = np.flatnonzero(np.abs(t["age"][rows] - age) <= d.s.cfg["pair_tolerance_ms"])
            k, i = np.unique(key[on], return_index=True)  # the earlier of two equally distant updates
            ends.append(dict(zip(k.tolist(), on[i].tolist())))
        both = sorted(set(ends[0]) & set(ends[1]))
        early, late = (np.array([e[k] for k in both]) for e in ends)
    for name, p in policies(cfg, taps).items():
        if "ema" in p:
            mixed = [ema(x, prior, p["ema"])[to] for x in (g, f)]
        else:
            w = [torch.tensor(p[k], device=d.dev) for k in ("taps", "spatial" if "spatial" in p else "taps")]
            mixed = [torch.cat([mix(x[near[s]], valid[s], v) for s in s85._slices(len(at), 2048)]) for x, v in zip((g, f), w)]
        one = scores(d, *mixed, rows)
        values[name] = reduced(d, one, rows, groups)
        if isinstance(d, Nod):
            every = {"all": np.arange(len(both))}
            pair[name] = {k: {m: x[f"{m}, all"] for m in one} for k, x in (("810 ms", reduced(d, {m: x[late] for m, x in one.items()}, rows[late], every)), ("510 ms, held", reduced(d, {m: x[early] for m, x in one.items()}, rows[late], every)))}
    return values, pair


def chosen(d: Things | Nod, values: Mapping[str, Mapping[str, torch.Tensor]], cfg: Mapping[str, Any], taps: Mapping[str, Any], loss: float) -> dict[str, Any]:
    """The best policy at the primary deadline that keeps the guarded one; ties at 0.1 points go to fewer switch errors, then to the shorter memory."""
    mean = lambda n, k: float(values[n][k].nanmean())  # noqa: E731
    all_ = policies(cfg, taps)
    usable = [n for n in all_ if mean(n, f"pairwise, {d.guard}") >= mean("direct", f"pairwise, {d.guard}") - loss]
    best = max(usable, key=lambda n: (round(mean(n, f"pairwise, {d.primary}"), 3), -round(mean(n, f"switch, {d.primary}"), 3), -all_[n]["memory"]))
    share = max(cfg["ema"], key=lambda w: mean(f"EMA {w}", f"4x4, {d.primary}"))
    return {"global": best, "spatial": f"EMA {share}" if best.startswith("EMA") else best, "usable": usable, "rule": all_[best], "rule for the field": all_[f"EMA {share}" if best.startswith("EMA") else best]}


def interventions(d: Things | Nod, model: sustained.Direct, pick: Mapping[str, Any], seed: int) -> dict[str, Any]:
    """What the newest 100 ms and the part of the history that the current window no longer shows contribute. Changed inputs, not results of a stream. An EMA is cut to five updates."""
    cfg, t, rng = d.inv.cfg["D"], d.table, np.random.default_rng([seed, 91])
    n = cfg["taps"]
    rows = np.flatnonzero(t["role"] & t["scored"] & (t["prior"] >= n - 1))
    if not len(rows):
        return {"updates": 0}
    fit = t["fit"] if "fit" in t else ~t["role"]
    donor = np.empty((len(rows), n), int)  # legal fit windows of the same person
    for i in np.unique(t["person"][rows]):
        at = np.flatnonzero(t["person"][rows] == i)
        donor[at] = rng.choice(np.flatnonzero(fit & (t["person"] == i)), (len(at), n))
    size = TICK // 5

    def noise(x: torch.Tensor, part: slice) -> torch.Tensor:
        x = x.clone()
        x[..., -size:] = d.windows(donor[part, 0])[..., -size:]
        return x

    def frozen(x: torch.Tensor, part: slice) -> torch.Tensor:
        x = x.clone()
        x[..., -size:] = x[..., -size - 1 : -size]
        return x

    def shared(k: int) -> Any:
        def change(x: torch.Tensor, part: slice) -> torch.Tensor:
            x = x.clone()
            x[..., : k * size] = d.windows(donor[part, k])[..., : k * size]  # before the current window: unknown
            return x
        return change

    true = [predict(d, model, rows - k) for k in range(n)]
    past = [predict(d, model, rows - k, shared(k)) for k in range(1, n)]
    inputs = {"true": true, "newest 100 ms frozen": [predict(d, model, rows, frozen), *true[1:]], "newest 100 ms from another time": [predict(d, model, rows, noise), *true[1:]], "history from the shared samples": [true[0], *past]}
    weights = lambda p: p["taps"] if "taps" in p else [(1 - p["ema"]) * p["ema"] ** k for k in range(n)]  # noqa: E731
    use = {"direct": ([1.0] + [0.0] * (n - 1),) * 2, "mean of 3": ([1 / 3] * 3 + [0.0] * (n - 3),) * 2, "chosen": (weights(pick["rule"]), pick["rule for the field"].get("spatial") or weights(pick["rule for the field"]))}
    groups, values = {k: v for k, v in d.groups(rows).items() if k in (d.primary, d.guard)}, {}
    ok = torch.ones(len(rows), n, dtype=torch.bool, device=d.dev)
    for name, taps in inputs.items():
        g, f = (torch.stack([p[j] for p in taps], 1) for j in (0, 1))
        for policy, (a, b) in use.items():
            values[f"{policy}, {name}"] = reduced(d, scores(d, mix(g, ok, torch.tensor(a, device=d.dev)), mix(f, ok, torch.tensor(b, device=d.dev)), rows), rows, groups)
    pairs = [(f"{p}, {n}", f"{p}, true") for p in use for n in inputs if n != "true"] + [(f"{p}, {n}", f"direct, {n}") for p in use if p != "direct" for n in inputs]
    return {"updates": len(rows)} | s85.compare(values, pairs)


def simple(lab: s85.Lab, inv: data.Inventory, out: Path) -> dict[str, Any]:
    """All policies for T on THINGS and N on NOD. Seed 33 decides; the other seeds show whether the choice holds."""
    cfg, seeds, path = inv.cfg, inv.cfg["seeds"], out / "history.json"
    report: dict[str, Any] = {"schema": "stage8_7_history_v1", "zero_sealed_access": True, "outer_runs_read": False, "data": {}}
    for name, kind in (("NOD", Nod), ("THINGS", Things)):
        d = kind(lab, inv, out)
        t, res, kept = d.table, {}, {}
        for seed in seeds:
            model, origin = d.model(lab, out, seed)
            taps = fitted(d, model, seed)
            values, pair = evaluate(d, model, taps)
            now = chosen(d, values, cfg["D"], taps, cfg["C"]["max_early_loss"])
            if seed == cfg["deploy_seed"]:
                pick = now
                changed = interventions(d, model, now, seed)
            res[str(seed)] = origin | {"five taps": taps, "chosen on this seed": now["global"]}
            kept[seed] = (values, pair)
            _log(f"{name}, seed {seed}: {({n: round(100 * float(v[f'pairwise, {d.primary}'].nanmean()), 2) for n, v in values.items()})}; {now['global']}")
            del model
            torch.cuda.empty_cache()
        names = list(kept[seeds[0]][0])
        mean = {n: {k: torch.stack([kept[s][0][n][k] for s in seeds]).mean(0) for k in kept[seeds[0]][0][n]} for n in names}
        table = {str(s): s85.compare(kept[s][0], [(n, "direct") for n in names]) for s in seeds} | {"mean of seeds": s85.compare(mean, [(n, "direct") for n in names])}
        inner = np.flatnonzero(t["role"] & t["scored"])
        report["data"][name] = {"models": res, "chosen": pick, "primary": d.primary, "guard": d.guard, "updates": {"scored": len(inner), "with three before": int((t["prior"][inner] >= 3).sum()), "images": len(np.unique(t["image"][inner]))},
                                "policies": table, "interventions": changed}
        if kept[seeds[0]][1]:
            at = {s: kept[s][1] for s in seeds}
            held = lambda s, n, m: at[s][n]["810 ms"][m] - at[s]["direct"]["510 ms, held"][m]  # noqa: E731
            report["data"][name]["at 810 ms"] = {n: {"minus the direct 510 ms, held": {m: {str(s): bootstrap(held(s, n, m)) for s in seeds} | {"mean of seeds": bootstrap(torch.stack([held(s, n, m) for s in seeds]).mean(0))} for m in ("pairwise", "4x4")},
                                                      "minus the same policy held from 510 ms": {m: bootstrap(torch.stack([at[s][n]["810 ms"][m] - at[s][n]["510 ms, held"][m] for s in seeds]).mean(0)) for m in ("pairwise", "4x4")},
                                                      "minus the direct 810 ms": {m: bootstrap(torch.stack([at[s][n]["810 ms"][m] - at[s]["direct"]["810 ms"][m] for s in seeds]).mean(0)) for m in ("pairwise", "4x4")}} for n in names}
        write_json(path.with_suffix(".partial.json"), s710._json_safe(report))
        del d, kept
        torch.cuda.empty_cache()
    report["written"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    write_json(path, s710._json_safe(report))
    _log(f"simple comparators: {({k: v['chosen']['global'] for k, v in report['data'].items()})}")
    return report
