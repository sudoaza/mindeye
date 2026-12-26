"""Stage 8.7, phase B — a stronger direct model for THINGS: more images, longer training, one query against eight. Imported by `run_stage8_7.py`."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import run_stage8_5 as s85  # first: it reads `--smoke` before the other runners are imported
import run_stage7_10 as s710
import run_stage8_4 as s84
import run_stage8_6 as s86
import stage8_7_data as data
import stage8_7_evidence as evidence
import numpy as np
import torch

from mindseye.cache import write_json
from mindseye.stage7_12_retention import TRAINABLE
from mindseye.stage8_6_model import Student
from mindseye.stage8_6_training import GroupSchedule, acceptable, improvement
from mindseye.stage8_7_stream import row_digest
from mindseye.stage8_7_train import exposure, family, identity_schedule, needs_tied
from mindseye.stage8_readout import CENTRE, UNSEEN
from mindseye.stage8_spatial import expanded

LOSSES = {"global": 1.0, "spatial": 0.35, "teacher": 0.20}
GROUPS = {"extra_queries": "queries", "adapter": "adapter", "projection": "projection", "ridge": "ridge", "lora": "lora"}
BATCH = s86.BATCH
_log = data._log


class Direct(s86.Joint):
    """The training of Stage 8.6 on the presentations of the inventory, without auxiliary losses and with fixed subject affines."""

    def __init__(self, lab: s85.Lab, inv: data.Inventory, out: Path) -> None:
        super().__init__(lab, evidence.HOME)
        self.dir, self.inv, self.steps, self.division = out / "direct", inv, {}, {}
        self.dir.mkdir(parents=True, exist_ok=True)
        self.more = s86.join(lab, s86.FURTHER)["validation"]
        if lab.run.names[: len(inv.names)] != inv.names:
            raise ValueError("the order of the participants differs from the inventory")
        rows, dev = inv.rows, lab.run.dev
        for k in ("fit_tokens", "fit_bank"):
            lab.__dict__.pop(k, None)
        torch.cuda.empty_cache()
        self.every, self.cached = {k: rows["fit"][k] for k in ("subject", "rec", "onset", "image")}, False
        home, lab.args.out_dir = lab.args.out_dir, self.dir  # 4 GB of targets stay on the disk of the pod
        lab.__dict__["fit_bank"] = s85.build_bank(lab, "fit87", self.every["image"], TRAINABLE, False)
        lab.args.out_dir = home
        inner = rows["selection"]
        self.more = s85._take(inner, np.flatnonzero(np.isin(inner["subject"], np.unique(self.more["subject"]))))
        n = len(lab.fit_bank.ids)
        for k in ("semantics fit", "appearance fit"):
            self.labels[k] = torch.full((n, self.labels[k].shape[1]), torch.nan, device=dev)
        self.fit, self.y_at = self.every, lab.fit_bank.at(self.every["image"])
        self.teacher = torch.cat([s84.apply(lab.c, lab.tokens(s85._take(self.every, np.arange(len(self.every["image"]))[s]), CENTRE)).float() for s in s85._slices(len(self.every["image"]), 4096)])
        self.pools = {"expanded": np.arange(len(self.every["image"])), "old": np.flatnonzero(np.isin(self.every["image"], inv.old_images))}
        self.pool = "expanded"

    def start(self, queries: int, seed: int, tied: bool = False, peaks: str = "B2") -> dict[str, Any]:
        torch.manual_seed(seed)
        lab, p = self.lab, self.inv.cfg["peak_lr"] if hasattr(self, "inv") else None
        m = Student(lab.c, lab.s0, queries, self.rms, len(self.names["semantics"]), len(self.names["appearance"]), tied).to(lab.run.dev)
        groups = {k: v for k, v in m.groups().items() if k.split()[0] not in ("semantics", "appearance", "l06")}
        rates = {name: p[k][peaks] for k, name in GROUPS.items()} if p else {name: 1e-4 for name in GROUPS.values()}
        return {"student": m, "ubm": None, "affine": None, "schedule": GroupSchedule(groups, rates | {"attention": rates["projection"]})}

    def fork(self, name: str, folder: Path, queries: int, seed: int) -> dict[str, Any]:
        """Best weights of a finished model under a new optimizer with the rates of a continuation."""
        saved, state = torch.load(folder / f"{name}.pt", weights_only=True, map_location="cpu"), self.adapted(self.start(queries, seed, peaks="B1C"), False)
        self.restore(state, saved["best"])
        return self.mode(state, False)

    def plan(self, number: int, seed: int) -> tuple[np.ndarray, int]:
        epochs, each = self.steps[number]
        rows = self.pools[self.pool]
        order = identity_schedule(self.every["image"][rows], self.every["subject"][rows], epochs * each, BATCH, 100 * seed + number)
        order = np.where(order < 0, -1, rows[order])
        self.division = exposure(order, self.every["image"], self.every["subject"])
        return order, epochs

    def batch(self, state: Mapping[str, Any], rows: torch.Tensor, age: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        x, y = super().batch(state, rows, age)
        lab, at = self.lab, self.y_at[rows]
        y["image"] = at
        if len(rows) < BATCH:  # the end of a pass: as many other images to choose from as everywhere else
            m, free = lab.run.model, torch.zeros(len(lab.fit_bank.ids), dtype=torch.bool, device=at.device)
            free[self.y_at[torch.as_tensor(self.pools[self.pool], device=at.device)]] = True  # an arm on the old images never sees a new one
            free[at] = False
            other = free.nonzero()[:, 0]
            pick = np.random.default_rng(rows.tolist()).choice(len(other), BATCH - len(rows), replace=False)
            y["negatives"] = (lab.fit_bank.glob[other[torch.as_tensor(pick, device=at.device)]] - m.dino_mean[0]) / m.dino_scale[0]
        return x, y


@torch.no_grad()
def queries(joint: Direct, state: Mapping[str, Any]) -> dict[str, Any]:
    """Whether the queries read different things, by participant and timing, and which path carries the global prediction. Image-centered cosine."""
    lab, m, res = joint.lab, joint.mode(state, False)["student"], {}
    space, val, more = lab.run.model, joint.val, joint.more
    bank = lab.selection_bank
    native = lambda z: z * space.dino_scale[0] + space.dino_mean[0] - lab.global_mean  # noqa: E731
    rank = lambda u: (lambda e: float(e.sum() ** 2 / e.square().sum()))(torch.linalg.eigvalsh(torch.einsum("nqd,npd->qp", u, u).double()).clamp(min=0))  # noqa: E731
    unit = torch.nn.functional.normalize
    for i, name in enumerate(joint.inv.names):
        source = val if i < 2 else more
        rows = s85._take(source, np.flatnonzero(source["subject"] == i))
        at, who = bank.at(rows["image"]), torch.as_tensor(rows["subject"], device=lab.run.dev)
        want, spatial = bank.glob[at] - lab.global_mean, bank.y(at)
        for age in (CENTRE, *UNSEEN):
            x = s84.cut(lab.run, rows, age).to(lab.run.dev)
            t = torch.cat([joint.encode(state, x[s], who[s]) for s in s85._slices(len(x))])
            h = m.pooled(t)
            q = (m.first[None] if m.others is None else torch.cat([m.first[None], m.others])).expand(len(t), -1, -1)
            maps = m.attention(q, t, t, need_weights=True, average_attn_weights=True)[1].float()
            out = m(t)
            mean = h.mean(0)
            residual = out["global"] - m.projection(h[:, 0]).float()
            direct = {"complete": out["global"], "no direct projection of query 1": residual + m.projection(mean[:1]).float(), "no query 1 in the residual": m(t, without=0)["global"],
                      "no query 1 at all": m(t, without=0)["global"] - m.projection(h[:, 0]).float() + m.projection(mean[:1]).float(), "no residual": m.projection(h[:, 0]).float()}
            coarse = m.ridge(m.a_pool(t).float()).float().unflatten(1, (15, -1))
            field = {"complete": out["grid"], "ridge alone": s86.dct15_to_spatial(coarse), "residual alone": out["grid"] - s86.dct15_to_spatial(coarse)}
            res[f"{name}, {age} ms"] = {
                "effective rank of the reads": rank(unit(h - mean, dim=2)), "effective rank of the attention maps": rank(unit(maps - maps.mean(0), dim=2)), "effective rank of the attention maps, not centered": rank(unit(maps, dim=2)),
                "global cosine": {k: float(torch.nn.functional.cosine_similarity(native(z), want).mean()) for k, z in direct.items()},
                "4x4 cosine": {k: float(torch.cat([s86.spatial_scores(expanded(z[s]), spatial[s], lab.stats["center"])["4x4"] for s in s85._slices(len(z))]).mean()) for k, z in field.items()}}
    average = lambda pick: float(np.mean([pick(v) for v in res.values()]))  # noqa: E731
    some = next(iter(res.values()))
    return {"each": res, "mean": {k: average(lambda v, k=k: v[k]) for k in some if "rank" in k} | {k: {n: average(lambda v, k=k, n=n: v[k][n]) for n in some[k]} for k in ("global cosine", "4x4 cosine")}}


def direct(joint: Direct, out: Path) -> dict[str, Any]:
    """B1 continues E86, on the old and on the expanded images; B2 trains one and eight queries from C and S0. The model with the best mean J becomes T."""
    cfg, lab = joint.inv.cfg, joint.lab
    old = -(-len(np.unique(joint.every["image"][joint.pools["old"]])) // BATCH)
    full = -(-len(np.unique(joint.every["image"])) // BATCH)
    seeds, tiny = cfg["seeds"][: 1 if s86.TINY else None], s86.TINY
    b1, b2 = (2, 2) if tiny else (cfg["B"]["B1"]["epochs"], cfg["B"]["B1"]["extra_epochs"]), [1] * 4 if tiny else cfg["B"]["B2"]["blocks"]
    joint.steps = {k + 1: (n, full) for k, n in enumerate(b2)} | {5: (b1[0], old), 6: (b1[1], full)}
    results: dict[str, dict[str, Any]] = {}
    base = joint.scores(joint.start(1, 33))
    path, values = out / "direct.json", {"R0": base[1]}

    def finish(label: str, r: dict[str, Any], state: Mapping[str, Any], file: str) -> None:
        values[label] = r.pop("values")
        results[label] = {k: r[k] for k in ("used", "checks", "seconds", "memory_gb")} | {"checkpoint": file, "exposure": joint.division, "people": {
            n: {k: float(v.nanmean()) for k, v in d.items()} for n, d in joint.by_person(state, joint.more).items()}}
        write_json(path.with_suffix(".partial.json"), s710._json_safe(results))
        _log(f"{label}: J {r['used']['J']:+.3f} at epoch {r['used']['epoch']}")

    for seed in seeds:
        name = f"eight_s{seed}_b3_continued_b4"
        state = joint.fork(name, evidence.HOME / "joint", 8, seed)
        s, v = joint.scores(state)
        finish(f"E86, seed {seed}", {"used": s | {"J": improvement(s, joint.reference), "epoch": 0, "acceptable": acceptable(s, joint.reference)}, "checks": [], "seconds": 0, "memory_gb": None, "values": v}, state, name)
        for label, pool, file in (("B1a", "old", "B1a_old_negatives"), ("B1b", "expanded", "B1b")):
            joint.pool, state = pool, joint.fork(name, evidence.HOME / "joint", 8, seed)
            finish(f"{label}, seed {seed}", joint.block(f"{file}_s{seed}", state, 5, seed, LOSSES), state, f"{file}_s{seed}")
        finish(f"B1b longer, seed {seed}", joint.block(f"B1b_s{seed}_longer", state, 6, seed, LOSSES), state, f"B1b_s{seed}_longer")
        del state
        torch.cuda.empty_cache()
    joint.pool = "expanded"

    def ladder(label: str, count: int, seed: int, tied: bool = False) -> None:
        state = joint.start(count, seed, tied)
        for number in (1, 2, 3, 4):
            if number == 3:
                state = joint.adapted(state, False)
            r = joint.block(f"{label}_s{seed}_b{number}", state, number, seed, LOSSES)
        finish(f"{label}, seed {seed}", r, state, f"{label}_s{seed}_b4")
        if seed == cfg["deploy_seed"]:
            results[f"{label}, seed {seed}"]["queries"] = queries(joint, state)
        del state
        torch.cuda.empty_cache()

    for seed in seeds:
        for label, count in (("B2q1", 1), ("B2q8", 8)):
            ladder(label, count, seed)
    results[f"E86, seed {seeds[0]}"]["queries"] = queries(joint, joint.fork(f"eight_s{seeds[0]}_b3_continued_b4", evidence.HOME / "joint", 8, seeds[0]))
    mean = lambda label, k: float(np.mean([results[f"{label}, seed {s}"]["used"][k] for s in seeds]))  # noqa: E731
    rank = results[f"B2q8, seed {seeds[0]}"]["queries"]["mean"]["effective rank of the reads"]
    gap = {k: mean("B2q8", k) - mean("B2q1", k) for k in ("global", "spatial")}
    tied = needs_tied(gap, rank)
    if tied:
        for seed in seeds:
            ladder("B2t", 8, seed, True)
    arms = ["B2q1", *(["B2t"] if tied else []), "B2q8", "B1a", "B1b", "B1b longer"]
    usable = [a for a in arms if all(results[f"{a}, seed {s}"]["used"]["acceptable"] for s in seeds)]
    j = {a: mean(a, "J") for a in ("E86", *arms)}
    chosen = family(j, usable, "E86", j["E86"])
    average = {a: {k: torch.stack([values[f"{a}, seed {s}"][k] for s in seeds]).mean(0) for k in base[1]} for a in j}
    pairs = [(a, "R0") for a in j] + [("B1b", "B1a"), ("B1b longer", "B1b"), ("B2q8", "B2q1")] + ([("B2q8", "B2t"), ("B2t", "B2q1")] if tied else []) + [(a, "E86") for a in arms]
    report = {"schema": "stage8_7_direct_v1", "zero_sealed_access": True, "R0": joint.reference, "rows": {k: row_digest(s85._take(joint.every, v)) for k, v in joint.pools.items()}, "images": {k: len(np.unique(joint.every["image"][v])) for k, v in joint.pools.items()},
              "updates per epoch": {"old": old, "expanded": full}, "mean J": j, "eight minus one query": gap | {"rank of the reads": rank}, "tied control": tied, "T": {"family": chosen, "checkpoint": results[f"{chosen}, seed {cfg['deploy_seed']}"]["checkpoint"]},
              "mean of seeds": s85.compare({"R0": base[1]} | average, pairs), "arms": results, "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    write_json(path, s710._json_safe(report))
    _log(f"mean J {({k: round(v, 3) for k, v in j.items()})}; T is {chosen}")
    return report


__all__: Sequence[str] = ["Direct", "direct", "queries"]
