"""Stage 8.7, phase F — one diffusion at a time on single windows: F-D corrects the image representation, F-U the EEG tokens. Imported by `run_stage8_7.py`.

Everything else is frozen and no state is read. Each arm has a control with the same weights at the start, the same windows, corruption, dropout seeds, number of updates and rates;
it starts its residual at zero and has no bridge loss. A gain of both over the direct prediction is training, only the difference between them is diffusion.
Both arms take all updates of the schedule at the same rates. The comparison after the last update is the primary one and is fixed before any training.
"""

from __future__ import annotations

import copy
import gc
import inspect
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import run_stage8_5 as s85  # first: it reads `--smoke` before the other runners are imported
import run_stage7_10 as s710
import stage8_7_data as data
import stage8_7_recurrent as streams_
import numpy as np
import torch
import torch.nn.functional as F
from stage8_7_recurrent import GALLERY, RATES, Stream, _log, guarded_against, judged, opened, portions, rank, woven

import mindseye.stage8_7_flow as flow
import mindseye.stage8_7_model as network
from mindseye.cache import digest, sha256_file, write_json
from mindseye.stage8_6_training import CLIP, GroupSchedule
from mindseye.stage8_7_eval import elsewhere
from mindseye.stage8_7_loop import Disturbed, Gradients, load_snapshot, restore, save_snapshot, task_weights
from mindseye.stage8_7_model import Loop, Space, evidence
from mindseye.stage8_7_train import gallery, task_loss
from mindseye.stage8_stream import WINDOW

# A pass has one offset per recording: all of NOD and a third of the THINGS recordings, about 28 batches each. None of its windows share a sample. The next pass has other offsets.
# A block is what lies between two validations, about 1,000 updates. The plan has 3 epochs for U and 4 for D and defines none for windows without overlap: this is a deviation with a version.
SCHEDULE = {"version": "f_v2", "batch": 128, "blocks": 6, "passes per block": 18, "THINGS parts": 3, "warmup": 0.05, "after the warmup": "constant rate, no plateau rule, no early stop", "disturbance": "drawn again per block, only mild in the first"}
WEIGHT = {"d": {"bridge": 0.10, "keep": 0.05}, "u": {"bridge": 0.05, "keep": 0.05, "recovery": 0.10}}
OVERFIT = {"windows": 128, "updates": 400, "lr": 3e-4}
SHOWN = ("pairwise", "4x4", "switch")
RESTORING = {"u": ("recovery", "bridge"), "d": ()}  # what limits the gradient of the task, and by how much
MOST = 2.0
DRAWS = range(100, 108)  # of the report; the validations use draw 0


# ---------------------------------------------------------------------------
# One level on single windows
# ---------------------------------------------------------------------------


@torch.no_grad()
def seen(loop: Loop, s: Stream, rows: np.ndarray, turn: int | None, clean: bool = False, make: Any = None) -> dict[str, torch.Tensor]:
    """What both levels read of single windows, all of it frozen. The scores of the head come from the current window only."""
    o = s.look(loop.space, rows, turn, make, need_clean=clean)
    loop.reliability.eval()
    none = torch.zeros(len(rows), dtype=torch.bool, device=s.dev)
    raw, logits = loop.reliability(o["x"], evidence(o["x"], o["lost"], o["direct"], torch.zeros_like(o["direct"]), none), loop.space, True)
    note = torch.stack([logits[:, 1].sigmoid(), torch.full_like(logits[:, 1], 0.5)], 1)
    return {k: o[k] for k in ("u", "direct", "present", "off")} | {"raw": raw, "note": note, "clean": o.get("clean", o["u"])}


def solve(loop: Loop, s: Stream, rows: np.ndarray, o: Mapping[str, torch.Tensor], level: str, start: torch.Tensor | None, path: list[torch.Tensor] | None = None) -> dict[str, Any]:
    """The level that is trained, the other one left out. `d` is what is scored, `u` what the readout got."""
    n, space = len(rows), loop.space
    closed = lambda k: (torch.zeros(n, k, 768, device=s.dev), torch.zeros(n, k, dtype=torch.bool, device=s.dev))  # noqa: E731
    if level == "d":
        d, (g, f), (rg, rs), ctx = loop.level_d(o["direct"], {"u": (o["u"], o["present"]), "d_self": closed(16), "i_to_d": closed(16)}, o["note"], start, path)
        return {"d": d, "u": o["u"], "context": ctx, "keep": (g.square().mean((1, 2)) / space.g_energy + f.square().mean((1, 2)) / space.s_energy) / 2, "caps": {"global": rg / space.g_cap, "spatial": rs / space.s_cap}}
    u, change, ru, ctx = loop.level_u(o["u"], {"raw": (o["raw"], torch.ones(n, o["raw"].shape[1], dtype=torch.bool, device=s.dev)), "u_self": closed(63), "d_to_u": closed(16)}, o["present"], o["note"], start, path)
    return {"d": space.pack(*s.ask(rows, "read", loop.tokens(u, o["present"]))), "u": u, "context": ctx, "keep": change.square().mean((1, 2)) / space.u_energy, "caps": {"UBM": ru / space.u_cap}}


def drawn(s: Stream, rows: np.ndarray, level: str, use: int, seed: int, draw: int) -> torch.Tensor:
    return flow.noise(level, use, s.name, s.table["recording"][rows], s.table["end"][rows], seed, draw).to(s.dev, non_blocking=True)


def losses(loop: Loop, s: Stream, rows: np.ndarray, o: Mapping[str, torch.Tensor], level: str, noisy: bool, seed: int, draw: int, key: Sequence[int], weight: np.ndarray | None = None) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """The losses of the plan, 6.1, for one level alone. Only a diffusion has the bridge. `weight` already contains the mean weight of a step; without it every row counts the same."""
    space, image = loop.space, torch.as_tensor(s.table["image"][rows], device=s.dev)
    out = solve(loop, s, rows, o, level, drawn(s, rows, level, flow.ROLLOUT, seed, draw) if noisy else None)
    terms = {"task": sum(task_loss(*space.unpack(out["d"]), image, gallery(image, s.d.pool, GALLERY, key), s.d.targets, s.d.energy,
                                       torch.full((len(rows),), 1 / len(rows), device=s.dev) if weight is None else torch.as_tensor(weight, device=s.dev), 1.0).values())}
    on = ~o["off"]
    if on.any():
        terms["keep"] = WEIGHT[level]["keep"] * out["keep"][on].mean()
    if level == "u" and o["off"].any():
        gap = ((out["u"] - o["clean"]) * space.u_scale / space.u_residual)[o["off"]]
        there = o["present"][o["off"]].float()
        terms["recovery"] = WEIGHT["u"]["recovery"] * (F.smooth_l1_loss(gap, torch.zeros_like(gap), reduction="none", beta=1.0).mean(2) * there).sum() / there.sum()
    more: dict[str, Any] = {}
    if noisy:
        teacher = space.pack(s.d.targets["glob"][image].float(), s.d.targets["grid"][image].float()) if level == "d" else o["clean"]
        anchor = o["direct"] if level == "d" else o["u"]
        use = torch.arange(len(rows), device=s.dev) if level == "d" else torch.nonzero(o["off"])[:, 0]  # unchanged EEG has nothing to recover
        if len(use):
            at = flow.levels_of_noise(len(rows), key).to(s.dev)[use]
            miss = flow.bridge(getattr(loop, level), flow.target_of(space, level, teacher[use], anchor[use]), drawn(s, rows, level, flow.BRIDGE, seed, draw)[use], at, anchor[use],
                               (out["context"][0][use], out["context"][1][use]), o["note"][use], None if level == "d" else o["present"][use])
            terms["bridge"] = WEIGHT[level]["bridge"] * miss.mean()
            more = {"error by noise": (miss.detach(), at)}
    return terms, more


# ---------------------------------------------------------------------------
# Schedule and scores
# ---------------------------------------------------------------------------


Batch = tuple[str, np.ndarray, np.ndarray]  # data set, rows, weights of the task


def planned(streams: Mapping[str, Stream], cfg: Mapping[str, Any], seed: int, limit: int = 0) -> tuple[list[list[Batch]], dict[str, Any]]:
    """The batches of every block, and what they read of the EEG. No window is left out: a pass is cut into nearly equal batches."""
    phases, things, nod = cfg["stream"]["train_phases_ms"], streams["THINGS"], streams["NOD"]
    parts = portions(things.table, things.fit, SCHEDULE["THINGS parts"], seed) if not limit else [things.fit] * SCHEDULE["THINGS parts"]
    read: dict[str, list[np.ndarray]] = {n: [] for n in streams}

    def batches(s: Stream, use: np.ndarray, turn: int) -> list[Batch]:
        rows = np.random.default_rng([seed, 92, len(s.name), turn]).permutation(flow.apart(s.table, use, turn, seed, phases))
        w, count = task_weights(s.table, rows, per_image=s.name == "THINGS"), -(-len(rows) // SCHEDULE["batch"])
        out = [(s.name, rows[k], (w[k] * count / w.sum()).astype(np.float32)) for k in np.array_split(np.arange(len(rows)), count)]
        out = out[:limit] if limit else out
        read[s.name].append(np.concatenate([b[1] for b in out]))
        return out

    blocks: list[list[Batch]] = []
    for b in range(2 if limit else SCHEDULE["blocks"]):
        passes = range(b * SCHEDULE["passes per block"], (b + 1) * SCHEDULE["passes per block"])[: 1 if limit else None]
        blocks.append([x for k in passes for x in woven(batches(things, parts[k % len(parts)], k // len(parts)), batches(nod, nod.fit, k))])
    return blocks, {n: flow.coverage(s.table, s.fit, read[n]) | {"batches": sum(x[0] == n for b in blocks for x in b)} for n, s in streams.items()}


class Held:
    """The scored updates of the inner recordings with everything frozen already computed. Kept on the CPU in half precision."""

    def __init__(self, loop: Loop, s: Stream, make: Any = None) -> None:
        self.s, self.rows = s, s.inner[s.table["scored"][s.inner]]
        parts = [{k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in seen(loop, s, self.rows[k], None if make is None else 0, make is not None, make).items()} for k in s85._slices(len(self.rows), 512)]
        self.o = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
        self.groups = s.d.groups(self.rows)
        self.direct = self.o["direct"].float()

    def part(self, k: Any, donor: np.ndarray | None = None, level: str = "d") -> dict[str, torch.Tensor]:
        """`donor`: the condition of another window behind the own anchor. The anchor of U is the EEG tokens themselves, so only its raw patches and scores are exchanged."""
        o = {n: v[k] for n, v in self.o.items()}
        if donor is not None:
            at = torch.as_tensor(donor[k])
            o |= {n: self.o[n][at] for n in (("raw", "note") if level == "u" else ("u", "raw", "present", "note"))}
        return {n: v.to(self.s.dev).float() if v.is_floating_point() else v.to(self.s.dev) for n, v in o.items()}

    @torch.no_grad()
    def play(self, loop: Loop, level: str, seed: int, draw: int | None, donor: np.ndarray | None = None, steps: bool = False) -> dict[str, Any]:
        """Outputs for all rows. `draw` None starts at zero. `steps`: also the output if the endpoint of an earlier step were the last one."""
        loop.eval()
        parts: list[dict[str, Any]] = []
        for k in s85._slices(len(self.rows), 512):
            o, path = self.part(k, donor, level), [] if steps else None
            r = solve(loop, self.s, self.rows[k], o, level, None if draw is None else drawn(self.s, self.rows[k], level, flow.ROLLOUT, seed, draw), path)
            got = {"d": r["d"].half().cpu(), "keep": r["keep"].float().cpu()} | {f"cap {n}": v.float().cpu() for n, v in r["caps"].items()}
            if level == "u":
                miss = lambda u: ((u - o["clean"]) * loop.space.u_scale / loop.space.u_residual).square().mean(2)  # noqa: B023, E731
                error = lambda u: ((miss(u) * o["present"]).sum(1) / o["present"].sum(1).clamp(min=1)).cpu()  # noqa: B023, E731
                got |= {"error before": error(o["u"]), "error after": error(r["u"])}
            for j, end in enumerate((path or [])[:-1]):
                if level == "d":
                    d = loop.moved_d(o["direct"], end)[0]
                else:
                    u = loop.moved_u(o["u"], end, o["present"])[0]
                    d = loop.space.pack(*self.s.ask(self.rows[k], "read", loop.tokens(u, o["present"])))
                    got[f"error after step {j + 1}"] = error(u)
                got[f"after step {j + 1}"] = d.half().cpu()
            parts.append(got)
        return {n: torch.cat([p[n] for p in parts]) for n in parts[0]}

    def score(self, loop: Loop, d: torch.Tensor) -> dict[str, torch.Tensor]:
        return judged(loop, self.s, self.rows, d.to(self.s.dev), np.arange(len(self.rows)), self.groups)


def validated(loop: Loop, held: Mapping[str, Held], level: str, noisy: bool, seed: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for h in held.values():
        o = h.play(loop, level, seed, 0 if noisy else None)
        out |= streams_.guarded(h.s, h.score(loop, o["d"]), h.score(loop, h.direct))
        out |= {f"{h.s.name}, share of capped rows, {k[4:]}": float((v > 1).float().mean()) for k, v in o.items() if k.startswith("cap ")}
    return guarded_against(out)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def groups_of(loop: Loop, level: str) -> dict[str, Any]:
    """Only the network of the level. Edges from the past have no input here and stay as they are."""
    return {k: v for k, v in loop.groups("deterministic").items() if k.split()[0] == level}


def fit(path: Path, loop: Loop, streams: Mapping[str, Stream], held: Mapping[str, Held], plan: Sequence[Sequence[Batch]], level: str, noisy: bool, seed: int, key: Mapping[str, Any]) -> dict[str, Any]:
    """One arm through the whole plan. The best guarded block is kept beside the last one, and block 0 can be the best. An interruption continues with the last complete block, which takes minutes."""
    groups = groups_of(loop, level)
    rates = {level: streams["NOD"].inv.cfg["peak_lr"][RATES[level]]["EF"]}
    for p in loop.parameters():
        p.requires_grad_(False)
    schedule = GroupSchedule(groups, rates)
    schedule.unlock(list(schedule.state), sum(map(len, plan)))
    params = [p for v in groups.values() for p in v]
    mine, watch = digest(dict(key) | {"level": level, "noisy": noisy, "rates": rates, "plan": digest([[n, digest(r.tolist()), digest(w.tolist())] for e in plan for n, r, w in e])}), Gradients(groups)
    weights = lambda: {k: v.detach().cpu().clone() for k, v in loop.state_dict().items()}  # noqa: E731
    done, live = path.with_suffix(".pt"), path.with_name(f"{path.name}.latest.pt")
    if (r := load_snapshot(done, mine)) is not None:
        return r
    saved = load_snapshot(live, mine)
    if saved is None:
        run = {"block": 0, "total": 0, "seconds": 0.0, "checks": [validated(loop, held, level, noisy, seed) | {"epoch": 0, "acceptable": True}]}
        best = {"weights": weights(), "epoch": 0}
    else:
        restore(loop, saved["model"])
        schedule.load_state_dict(saved["schedule"])
        watch.load_state_dict(saved["gradients"])
        run, best = saved["run"], saved["best"]
    t0 = time.time() - run["seconds"]
    for e in range(run["block"], len(plan)):
        sums: dict[str, list[float]] = {}
        errors: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        balance: dict[str, dict[str, list[float]]] = {n: {} for n in streams}
        loop.eval()
        for k, (name, rows, weight) in enumerate(plan[e]):
            s = streams[name]
            o = seen(loop, s, rows, e, clean=level == "u")
            getattr(loop, level).train()
            torch.manual_seed(int(np.random.default_rng([seed, e, k]).integers(2**62)))
            terms, more = losses(loop, s, rows, o, level, noisy, seed, e, (seed, e, k), weight)
            watch.measure(run["total"], terms)
            if watch.due(run["total"]):
                watch.log[-1]["dataset"] = name
            for n, v in flow.balanced(terms, params, RESTORING[level], MOST).items():
                balance[name].setdefault(n, []).append(v)
            watch.stepped(schedule.step())
            run["total"] += 1
            for n, v in terms.items():
                sums.setdefault(f"{name}, {n}", []).append(float(v.detach()))
            if more:
                errors.setdefault(name, []).append(more["error by noise"])
        told = {n: {k: {"steps": len(v), "mean": float(np.mean(v)), "quantiles 5 50 95": np.quantile(v, (0.05, 0.5, 0.95)).tolist()} for k, v in q.items()} | {"share of steps with a limited task": float(np.mean(np.array(q["scale of the task"]) < 1))} for n, q in balance.items()}
        now = validated(loop, held, level, noisy, seed) | {"epoch": e + 1, "updates": run["total"], "loss": {n: float(np.mean(v)) for n, v in sums.items()}, "gradients of every step": told,
                                                           "bridge error by noise level": {n: flow.by_noise(*(torch.cat(q) for q in zip(*v))) for n, v in errors.items()}}
        if now["acceptable"] and rank(now) > max(rank(c) for c in run["checks"] if c["acceptable"]):
            best = {"weights": weights(), "epoch": e + 1}
        run["checks"].append(now)
        run |= {"block": e + 1, "seconds": time.time() - t0}
        state = {"model": weights(), "schedule": schedule.state_dict(), "gradients": watch.state_dict(), "run": run, "best": best}
        save_snapshot(path.with_name(f"{path.name}.block{e + 1}.pt"), mine, state)
        save_snapshot(live, mine, state)
        _log(f"{path.name}, block {e + 1}, {run['total']} updates, {run['seconds']:.0f} s: " + ", ".join(f"{n} {100 * v:.2f}" for n, v in now.items() if "pairwise" in n and "minus" in n) + "; margins " + ", ".join(f"{n} {100 * g['margin']:+.2f}" for n, g in now["guards"].items())
             + "; scale of the task " + ", ".join(f"{n} {q['scale of the task']['quantiles 5 50 95'][1]:.3f}" for n, q in told.items()))
    out = {"best": best["weights"], "last": weights(), "used": best["epoch"], "checks": run["checks"], "seconds": run["seconds"], "updates": run["total"], "rates": rates, "gradients": watch.report() | {"by data set": streams_.by_dataset(watch.log)}}
    save_snapshot(done, mine, out)
    return load_snapshot(done, mine)


def overfitted(loop: Loop, s: Stream, level: str, noisy: bool, seed: int) -> dict[str, Any]:
    """Can the level learn 128 fixed windows of different images at all? On copies of the network, without dropout. For U these are two questions with a training each:
    does it learn to identify unchanged EEG, and does it undo a disturbance of the same windows while the unchanged copy beside it stays what it is?"""
    t, roll = s.table, torch.arange(OVERFIT["windows"], device=s.dev).roll(1)
    rows = np.random.default_rng([seed, 91]).permutation(s.fit[t["scored"][s.fit]])
    _, first = np.unique(t["image"][rows], return_index=True)
    rows = rows[np.sort(first)]
    if level == "u":  # windows that a disturbance has really changed
        rows = rows[:1024]
        rows = rows[s.eeg(rows, 1)[2].cpu().numpy()]
    rows = np.sort(rows[: OVERFIT["windows"]])
    if len(rows) < OVERFIT["windows"]:
        raise ValueError("too few windows for the check")

    def learned(rows: np.ndarray, o: Mapping[str, torch.Tensor]) -> tuple[Loop, list[float]]:
        own = copy.deepcopy(loop).eval()
        for p in own.parameters():
            p.requires_grad_(False)
        params = [p for v in groups_of(own, level).values() for p in v]
        for p in params:
            p.requires_grad_(True)
        adam, course = torch.optim.AdamW(params, lr=OVERFIT["lr"]), []
        for k in range(OVERFIT["updates"]):
            terms, _ = losses(own, s, rows, o, level, noisy, seed, k, (seed, 91, 0))
            flow.balanced(terms, params, RESTORING[level], MOST)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            adam.step()
            adam.zero_grad(set_to_none=True)
            course.append(float(terms["task"].detach()))
        return own, course

    @torch.no_grad()
    def out(own: Loop, o: Mapping[str, torch.Tensor]) -> dict[str, Any]:
        return solve(own, s, rows, o, level, drawn(s, rows, level, flow.ROLLOUT, seed, 999) if noisy else None)

    y = F.normalize(s.d.targets["glob"][torch.as_tensor(t["image"][rows], device=s.dev)].float(), dim=1)

    def identified(d: torch.Tensor) -> float:
        g = F.normalize(loop.space.unpack(d)[0], dim=1) @ y.T
        return float((g < g.diagonal()[:, None]).float().sum(1).mean() / (len(rows) - 1))

    with torch.no_grad():
        o = seen(loop, s, rows, None)
    own, course = learned(rows, o)
    res = {"windows": len(rows), "updates": OVERFIT["updates"], "task loss before": course[0], "task loss after": course[-1], "pairwise before": identified(o["direct"]), "pairwise after, noise not seen in training": identified(out(own, o)["d"]),
           "pairwise after, condition of another window behind the own anchor" if level == "d" else "pairwise after, EEG of another window": identified(out(own, o | {k: o[k][roll] for k in ("u", "raw", "present", "note")})["d"])}
    if level == "d":
        return res
    with torch.no_grad():
        bad = seen(loop, s, rows, 1, clean=True)
    both = {k: torch.cat([o[k], bad[k]]) for k in o}
    own, _ = learned(np.concatenate([rows, rows]), both)
    a, b = out(own, bad), out(own, o)
    size = lambda u, given: float((((u - given["clean"]) * loop.space.u_scale / loop.space.u_residual).square().mean(2) * given["present"]).sum() / given["present"].sum())  # noqa: E731
    before = size(bad["u"], bad)
    return res | {"restoration": {"error left, share of the error before": size(a["u"], bad) / before, "error made on the unchanged copies, share of the same": size(b["u"], o) / before,
                                  "pairwise, disturbed": {"before": identified(bad["direct"]), "after": identified(a["d"])}, "pairwise, unchanged": {"before": identified(o["direct"]), "after": identified(b["d"])}}}


# ---------------------------------------------------------------------------
# What came out
# ---------------------------------------------------------------------------

Arms = Mapping[str, tuple[Mapping[str, torch.Tensor], bool]]


def averaged(scores: Sequence[Mapping[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    return {k: torch.stack([s[k] for s in scores]).mean(0) for k in scores[0]}


def outcome(loop: Loop, h: Held, level: str, seed: int, noisy: bool, name: str, donors: np.ndarray) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, Any]]:
    """Scores of one arm on the rows of `h`: as it is, after an earlier step, with the condition of another window, against the image of another window, from other noise. A diffusion gets the mean of the scores of eight draws."""
    ok, found, first, total, spread = np.flatnonzero(donors >= 0), {}, None, 0.0, []
    part = {g: np.searchsorted(ok, np.intersect1d(v, ok)) for g, v in h.groups.items()}
    mixed = np.where(donors >= 0, donors, np.arange(len(donors)))
    numbers: dict[str, list[torch.Tensor]] = {}

    def add(suffix: str, scores: Mapping[str, torch.Tensor]) -> None:
        found.setdefault(name + suffix, []).append(scores)

    draws = DRAWS if noisy else (None,)
    for draw in draws:
        o = h.play(loop, level, seed, draw, steps=True)
        add("", h.score(loop, o["d"]))
        for k, v in o.items():
            if k.startswith("after step"):
                add(f", {k}", h.score(loop, v))
            elif v.ndim == 1:
                numbers.setdefault(k, []).append(v)
        add(", condition of another window", h.score(loop, h.play(loop, level, seed, draw, mixed)["d"]))
        add(", whole EEG of another window", {k: v for k, v in judged(loop, h.s, h.rows, o["d"].to(h.s.dev), donors[ok], part, ok).items() if k.startswith("pairwise")})
        d = o["d"].float()
        first, total = d if first is None else first, total + d
        spread.append(float((d - first).norm() / (first - h.direct).norm().clamp(min=1e-9)))
    main = f"pairwise, {h.s.d.primary}"
    notes = {"correction, share of the energy of the direct prediction": float(torch.stack(numbers["keep"]).mean())} | {f"{k[4:]}, share of capped rows": float((torch.stack(v) > 1).float().mean()) for k, v in numbers.items() if k.startswith("cap ")}
    notes |= {f"{k[4:]}, quantiles 50 90 99 before the cap": np.quantile(torch.cat(v).numpy(), (0.5, 0.9, 0.99)).tolist() for k, v in numbers.items() if k.startswith("cap ")}
    values = {k: averaged(v) for k, v in found.items()}
    if noisy:
        values[f"{name}, started at zero"] = h.score(loop, h.play(loop, level, seed, None)["d"])
        values[f"{name}, mean of the draws"] = h.score(loop, total / len(draws))
        each = {k: [float(v[k].nanmean()) for v in found[name]] for k in found[name][0] if k.startswith(main)}  # `recovered` divides the groups further
        notes |= {"noise": {"draws": len(draws), "scores": each, "standard deviation between draws": {k: float(np.std(v, ddof=1)) for k, v in each.items()}, "distance of two outputs, share of the correction": float(np.mean(spread[1:]))}}
    if level == "u":
        notes["errors"] = {k: torch.stack(v).mean(0) for k, v in numbers.items() if k.startswith("error")}
    return values, notes


def pairs_of(values: Mapping[str, Any], arms: Arms, chosen: Mapping[str, str]) -> list[tuple[str, str]]:
    """The first two arms are the diffusion and its control after the last update: the primary comparison."""
    main, control = list(arms)[:2]
    out = [(main, control), tuple(chosen.values()), *((n, "direct") for n in values if n != "direct")]
    out += [(n, a) for a in arms for n in values if n.startswith(f"{a}, ") and n not in arms] + [(a, b) for b in list(arms)[2:] for a in (main, control) if b not in chosen.values()]
    return out + [(f"{main}, condition of another window", f"{control}, condition of another window")]


def described(loop: Loop, held: Mapping[str, Held], arms: Arms, chosen: Mapping[str, str], level: str, seed: int, boot: int) -> dict[str, Any]:
    """The questions that a falling loss does not answer, on EEG that nothing was trained on."""
    out: dict[str, Any] = {}
    for name, h in held.items():
        t, values, notes = h.s.table, {"direct": h.score(loop, h.direct)}, {}
        donors = elsewhere(t["clock"][h.rows], t["end"][h.rows], t["image"][h.rows])[1]
        if level == "d":  # what the caps leave of a perfect correction: the ceiling of every arm
            image, best = torch.as_tensor(t["image"][h.rows]), []
            for k in s85._slices(len(h.rows), 512):
                i, a = image[k].to(h.s.dev), h.direct[k].to(h.s.dev)
                d, _, over = loop.moved_d(a, flow.target_of(loop.space, "d", loop.space.pack(h.s.d.targets["glob"][i].float(), h.s.d.targets["grid"][i].float()), a))
                best.append((d.half().cpu(), over[0].cpu() / loop.space.g_cap.cpu(), over[1].cpu() / loop.space.s_cap.cpu()))
            d, *over = (torch.cat(v) for v in zip(*best))
            values["exact target behind the caps"] = h.score(loop, d)
            notes["exact target behind the caps"] = {f"{n}, quantiles 1 50 99 before the cap": np.quantile(v.float().numpy(), (0.01, 0.5, 0.99)).tolist() for n, v in zip(("global", "spatial"), over)}
        for n, (w, noisy) in arms.items():
            restore(loop, w)
            more, notes[n] = outcome(loop, h, level, seed, noisy, n, donors)
            notes[n].pop("errors", None)  # nothing is disturbed here
            values |= more
        out[name] = {"updates": len(h.rows), "notes": notes} | streams_.compared(values, pairs_of(values, arms, chosen), boot)
        _log(f"{name}: described")
    return out


def recovered(loop: Loop, s: Stream, clean: Held, arms: Arms, chosen: Mapping[str, str], seed: int, boot: int) -> dict[str, Any]:
    """F-U on inner EEG that was disturbed with another seed, and by a drift that no training had: how much of the change is undone, and what that is worth for identification."""
    t, rows, out = s.table, s.inner, {}
    first = {int(k): int(rows[i]) for k, i in zip(*np.unique(t["recording"][rows], return_index=True))}
    whole = {k: (int(t["end"][rows[t["recording"][rows] == k]].min() - WINDOW) // 5, int(t["end"][rows[t["recording"][rows] == k]].max()) // 5) for k in first}
    spans = {k: np.array([(a, min(a + 2000, v[1])) for a in range(v[0], v[1] - WINDOW // 5, 2000)]) for k, v in whole.items()}
    for name, family in (("disturbances of the training", None), ("drift of the gain", "gain")):
        source = Disturbed(lambda k: s.d.recording(first[k])[1], spans, s.disturbed.measured if family is None else np.arange(63), seed + 1000)
        ready = {k: source.make(k, 1, family) for k in first}
        h, res = Held(loop, s, lambda k, _, ready=ready: ready[k]), {}
        off = h.o["off"].numpy()
        h.groups = {f"{g}, {n}": v[off[v] == y] for g, v in h.groups.items() for n, y in (("changed windows", True), ("unchanged windows", False))}
        donors = elsewhere(t["clock"][h.rows], t["end"][h.rows], t["image"][h.rows])[1]
        values = {"direct": h.score(loop, h.direct), "direct, before the disturbance": h.score(loop, clean.direct)}
        for n, (w, noisy) in arms.items():
            restore(loop, w)
            more, notes = outcome(loop, h, "u", seed, noisy, n, donors)
            values |= more
            b, errors = notes["errors"]["error before"], notes["errors"]
            res[n] = {"changed windows": int(off.sum())} | {f"error left {k.removeprefix('error ')}, share of the error before": {"ratio of the means": float(v[off].sum() / b[off].sum()), "median of the ratios": float((v[off] / b[off].clamp(min=1e-9)).median())} for k, v in errors.items() if k != "error before"}
            res[n]["error made on unchanged windows, in units of the mean error of changed ones"] = float(errors["error after"][~off].mean() / b[off].mean()) if (~off).any() else None
        got = streams_.compared(values, [*pairs_of(values, arms, chosen), ("direct", "direct, before the disturbance"), *((n, "direct, before the disturbance") for n in arms)], boot)
        out[name] = {"tokens": res} | {k: {n: {m: q for m, q in v.items() if m.startswith(SHOWN)} for n, v in w.items()} for k, w in got.items()}
        _log(f"{s.name}, {name}: described")
        del h, ready, values, got  # the disturbed copy of a data set is several GB; the next family starts without it
        gc.collect()
    return out


def diffusion(lab: s85.Lab, inv: data.Inventory, out: Path, args: Any, seed: int, arm: str, smoke: bool = False) -> dict[str, Any]:
    """`F-D` or `F-U` with its control. The head and the initial weights are those of the corrected E1."""
    level, cfg = {"F-D": "d", "F-U": "u"}[arm], inv.cfg
    home, before = out / "recurrent" / f"{'smoke_' if smoke else ''}{SCHEDULE['version']}", out / "recurrent" / "mixed_v2_short"
    home.mkdir(parents=True, exist_ok=True)
    parent = before / f"E1_s{seed}.pt"
    begin = opened(parent)["best"]
    streams, origin, parents = streams_.prepared(lab, inv, out, args, seed, smoke)
    loop = Loop(Space({k: begin[f"space.{k}"] for k in Space.NAMES}), cfg["model"]).to(lab.run.dev)
    restore(loop, begin)
    for s in streams.values():
        s.disturbed.keep = 400  # the windows of a batch come from all recordings
    held = {n: Held(loop, s) for n, s in streams.items()}
    plan, cover = planned(streams, cfg, seed, 12 if smoke else 0)
    _log(f"{arm}: updates per block {[len(e) for e in plan]}, of NOD {[sum(b[0] == 'NOD' for b in e) for e in plan]}; " + json.dumps(cover))
    recipe = {"schedule": SCHEDULE, "loss weights": WEIGHT[level], "restoring": RESTORING[level], "task at most": MOST, "clip": CLIP.get(level, 1.0), "rate": cfg["peak_lr"][RATES[level]]["EF"], "weight decay of matrices": 0.01, "gallery": GALLERY}
    key = {"parents": parents["digest"], "E1": sha256_file(parent), "T": origin["THINGS"]["sha256"], "N": origin["NOD"]["sha256"], "configuration": digest(cfg), "seed": seed, "recipe": recipe,
           "code": [sha256_file(Path(f.__file__)) for f in (network, flow)] + [digest(inspect.getsource(f)) for f in (Stream, Disturbed, GroupSchedule, task_weights, seen, solve, drawn, losses, planned, Held, validated, groups_of, fit)]}
    first = {n: {k: overfitted(loop, s, level, k == "diffusion", seed) for k in ("diffusion", "control")} for n, s in streams.items()}
    _log(f"{arm}, 128 windows: " + json.dumps(first))
    if level == "u":
        failed = [f"{n}, {k}" for n, v in first.items() for k, q in v.items() if q["restoration"]["error left, share of the error before"] >= 1]
    else:  # a third of the pairwise errors; THINGS has few of them left on recordings that T was fitted on
        failed = [n for n, v in first.items() if (1 - v["diffusion"]["pairwise after, noise not seen in training"]) > 2 / 3 * (1 - v["diffusion"]["pairwise before"])]
    if failed and not smoke:
        raise RuntimeError(f"the level cannot even learn 128 windows: {failed}; look at the targets, the caps and the rates before a long training")
    names = {arm: f"{arm}_s{seed}", f"{arm} control": f"{arm}_control_s{seed}"}
    runs = {}
    for n, file in names.items():
        restore(loop, begin)
        runs[n] = fit(home / file, loop, streams, held, plan, level, "control" not in n, seed, key)
    last = len(plan)
    arms = {f"{n}, block {last}": (r["last"], "control" not in n) for n, r in runs.items()}
    chosen = {n: f"{n}, block {r['used']}" if r["used"] else "direct" for n, r in runs.items()}
    arms |= {chosen[n]: (r["best"], "control" not in n) for n, r in runs.items() if r["used"] not in (0, last)}
    if level == "u":  # its gain was seen on the same recordings, and it had overlapping windows, D behind it and more than twice the updates: a reference, not a matched arm
        arms["U of E2 without history, epoch 6"] = (opened(before / f"E2_without_history_s{seed}.epoch6.pt")["model"], False)
    boot = cfg["given"]["seeds"]["bootstrap"]
    report = {"schema": "stage8_7_diffusion_v2", "zero_sealed_access": True, "outer_runs_read": False, "smoke": smoke, "arm": arm, "seed": seed, "parents": parents, "E1": sha256_file(parent), "recipe": recipe, "coverage": cover, "128 windows": first,
              "primary comparison": " - ".join(list(arms)[:2]), "chosen by the guards": chosen, "training": {n: {k: v for k, v in r.items() if k not in ("best", "last", "key", "random")} for n, r in runs.items()},
              "data": described(loop, held, arms, chosen, level, seed, boot)}
    path = home / f"{arm}_s{seed}.json"
    write_json(path, s710._json_safe(report))  # the report got itself killed for memory once; keep every finished part
    if level == "u":
        report["recovery"] = {}
        for n, s in streams.items():  # `pop`: the held windows of a data set are freed before the next one is disturbed
            report["recovery"][n] = recovered(loop, s, held.pop(n), arms, chosen, seed, boot)
            write_json(path, s710._json_safe(report))
            gc.collect()
    report["written"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    write_json(path, s710._json_safe(report))
    for n, v in report["data"].items():
        end = f"pairwise, {streams[n].d.primary}"
        _log(f"{n}: " + "; ".join(f"{k} {100 * q[end]['mean']:+.2f} [{100 * q[end]['low']:.2f}, {100 * q[end]['high']:.2f}]" for k, q in v["differences"].items() if end in q))
    return report
