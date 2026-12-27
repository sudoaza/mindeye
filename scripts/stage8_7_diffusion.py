"""Stage 8.7, phase F — one diffusion at a time on single windows: F-D corrects the image representation, F-U the EEG tokens. Imported by `run_stage8_7.py`.

Everything else is frozen and no state is read. Each arm has a control with the same weights at the start, the same windows, corruption, dropout seeds, number of updates and rates;
it starts its residual at zero and has no bridge loss. A gain of both over the direct prediction is training, only the difference between them is diffusion.
"""

from __future__ import annotations

import copy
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
from stage8_7_recurrent import FREE, GALLERY, PATIENCE, RATES, Stream, _log, guarded_against, judged, opened, portions, rank, tested, woven

import mindseye.stage8_7_flow as flow
import mindseye.stage8_7_model as network
from mindseye.cache import digest, sha256_file, write_json
from mindseye.stage7_10_spatial import spatial_to_dct15
from mindseye.stage8_6_training import GroupSchedule
from mindseye.stage8_7_eval import elsewhere
from mindseye.stage8_7_loop import Disturbed, Follower, Gradients, load_snapshot, restore, save_snapshot
from mindseye.stage8_7_model import Loop, Space, evidence
from mindseye.stage8_7_train import gallery, task_loss
from mindseye.stage8_stream import WINDOW

BATCH, HALVES, EPOCHS, ROUNDS = 128, 2, 6, 12  # a round: half of the THINGS recordings at one offset, and as many batches of NOD; an epoch: 12 rounds, about 1,000 updates
WEIGHT = {"d": {"bridge": 0.10, "keep": 0.05}, "u": {"bridge": 0.05, "keep": 0.05, "recovery": 0.10}}
OVERFIT = {"windows": 128, "updates": 400}
SHOWN = ("pairwise", "4x4", "switch")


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


def losses(loop: Loop, s: Stream, rows: np.ndarray, o: Mapping[str, torch.Tensor], level: str, noisy: bool, seed: int, draw: int, key: Sequence[int]) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """The losses of the plan, 6.1, for one level alone. Only a diffusion has the bridge."""
    space, image = loop.space, torch.as_tensor(s.table["image"][rows], device=s.dev)
    out = solve(loop, s, rows, o, level, drawn(s, rows, level, flow.ROLLOUT, seed, draw) if noisy else None)
    terms = {"task": sum(task_loss(*space.unpack(out["d"]), image, gallery(image, s.d.pool, GALLERY, key), s.d.targets, s.d.energy, torch.ones(len(rows), device=s.dev)).values())}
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


def planned(streams: Mapping[str, Stream], cfg: Mapping[str, Any], seed: int, epochs: int, limit: int = 0) -> list[list[tuple[str, np.ndarray]]]:
    """Batches of windows that share no sample within a pass. THINGS gives half of its recordings per round, NOD the number of whole passes that comes closest to as many batches."""
    phases, things, nod, out, turn = cfg["stream"]["train_phases_ms"], streams["THINGS"], streams["NOD"], [], 0
    halves = portions(things.table, things.fit, HALVES, seed) if not limit else [things.fit] * HALVES

    def batches(s: Stream, use: np.ndarray, k: int) -> list[tuple[str, np.ndarray]]:
        rows = np.random.default_rng([seed, 92, len(s.name), k]).permutation(flow.apart(s.table, use, k, seed, phases))
        return [(s.name, np.sort(rows[a : a + BATCH])) for a in range(0, len(rows) - BATCH + 1, BATCH)]

    for e in range(epochs * (1 if limit else ROUNDS)):
        a = batches(things, halves[e % HALVES], e // HALVES)
        passes = max(1, round(len(a) / len(batches(nod, nod.fit, turn))))
        b = [c for k in range(turn, turn + passes) for c in batches(nod, nod.fit, k)]
        turn += passes
        out.append(woven(a, b)[:limit] if limit else woven(a, b))
    return out if limit else [sum(out[k : k + ROUNDS], []) for k in range(0, len(out), ROUNDS)]


class Held:
    """The scored updates of the inner recordings with everything frozen already computed. Kept on the CPU in half precision."""

    def __init__(self, loop: Loop, s: Stream, make: Any = None) -> None:
        self.s, self.rows = s, s.inner[s.table["scored"][s.inner]]
        parts = [{k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in seen(loop, s, self.rows[k], None if make is None else 0, make is not None, make).items()} for k in s85._slices(len(self.rows), 512)]
        self.o = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
        self.groups = s.d.groups(self.rows)
        self.direct = self.o["direct"].float()

    def part(self, k: Any, donor: np.ndarray | None = None) -> dict[str, torch.Tensor]:
        """`donor`: the condition of another window behind the own anchor."""
        o = {n: v[k] for n, v in self.o.items()}
        if donor is not None:
            at = torch.as_tensor(donor[k])
            o |= {n: self.o[n][at] for n in ("u", "raw", "present", "note")}
        return {n: v.to(self.s.dev).float() if v.is_floating_point() else v.to(self.s.dev) for n, v in o.items()}

    @torch.no_grad()
    def play(self, loop: Loop, level: str, seed: int, draw: int | None, donor: np.ndarray | None = None, steps: bool = False) -> dict[str, Any]:
        """Outputs for all rows. `draw` None starts at zero. `steps`: also the output if the endpoint of every step were the last one."""
        loop.eval()
        parts: list[dict[str, Any]] = []
        for k in s85._slices(len(self.rows), 512):
            o, path = self.part(k, donor), [] if steps else None
            r = solve(loop, self.s, self.rows[k], o, level, None if draw is None else drawn(self.s, self.rows[k], level, flow.ROLLOUT, seed, draw), path)
            got = {"d": r["d"].half().cpu(), "keep": r["keep"].float().cpu()} | {f"cap {n}": v.float().cpu() for n, v in r["caps"].items()}
            if level == "u":
                miss = lambda u: ((u - o["clean"]) * loop.space.u_scale / loop.space.u_residual).square().mean(2)  # noqa: B023, E731
                got |= {n: ((miss(u) * o["present"]).sum(1) / o["present"].sum(1).clamp(min=1)).cpu() for n, u in (("error before", o["u"]), ("error after", r["u"]))}
            if steps and level == "d":
                got |= {f"after step {j + 1}": loop.moved_d(o["direct"], end)[0].half().cpu() for j, end in enumerate(path)}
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


def fit(path: Path, loop: Loop, streams: Mapping[str, Stream], held: Mapping[str, Held], plan: Sequence[Sequence[tuple[str, np.ndarray]]], level: str, noisy: bool, seed: int, key: Mapping[str, Any], follow: Sequence[Mapping[str, str]] | None = None) -> dict[str, Any]:
    """One arm, with the selection and the stopping rule of E. An interruption continues with the last complete epoch, which takes minutes."""
    dev, groups = next(iter(streams.values())).dev, groups_of(loop, level)
    rates = {level: streams["NOD"].inv.cfg["peak_lr"][RATES[level]]["EF"]}
    for p in loop.parameters():
        p.requires_grad_(False)
    schedule = GroupSchedule(groups, rates) if follow is None else Follower(groups, rates, follow)
    schedule.unlock(list(schedule.state), sum(map(len, plan)))
    mine, watch = digest(dict(key) | {"level": level, "noisy": noisy, "follow": follow, "plan": digest([[n, digest(r.tolist())] for e in plan for n, r in e])}), Gradients(groups)
    weights = lambda: {k: v.detach().cpu().clone() for k, v in loop.state_dict().items()}  # noqa: E731
    done, live, last = path.with_suffix(".pt"), path.with_name(f"{path.name}.latest.pt"), len(plan) if follow is None else len(follow)
    if (r := load_snapshot(done, mine)) is not None:
        return r
    saved = load_snapshot(live, mine)
    if saved is None:
        run = {"epoch": 0, "total": 0, "stale": 0, "seconds": 0.0, "checks": [validated(loop, held, level, noisy, seed) | {"epoch": 0, "acceptable": True}]}
        best = {"weights": weights(), "epoch": 0}
    else:
        restore(loop, saved["model"])
        schedule.load_state_dict(saved["schedule"])
        watch.load_state_dict(saved["gradients"])
        run, best = saved["run"], saved["best"]
    t0 = time.time() - run["seconds"]
    for e in range(run["epoch"], last):
        if run["stale"] >= PATIENCE and follow is None:
            break
        sums: dict[str, list[float]] = {}
        errors: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        loop.eval()
        for k, (name, rows) in enumerate(plan[e]):
            s = streams[name]
            o = seen(loop, s, rows, e, clean=level == "u")
            getattr(loop, level).train()
            torch.manual_seed(int(np.random.default_rng([seed, e, k]).integers(2**62)))
            terms, more = losses(loop, s, rows, o, level, noisy, seed, e, (seed, e, k))
            loss = sum(terms.values())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{path.name}, epoch {e + 1}, step {k}: {terms}; {name} rows {rows[:20].tolist()}")
            watch.measure(run["total"], terms)
            if watch.due(run["total"]):
                watch.log[-1]["dataset"] = name
            loss.backward()
            watch.stepped(schedule.step())
            run["total"] += 1
            for n, v in terms.items():
                sums.setdefault(f"{name}, {n}", []).append(float(v.detach()))
            if more:
                errors.setdefault(name, []).append(more["error by noise"])
        now = validated(loop, held, level, noisy, seed) | {"epoch": e + 1, "updates": len(plan[e]), "loss": {n: float(np.mean(v)) for n, v in sums.items()},
                                                           "bridge error by noise level": {n: flow.by_noise(*(torch.cat(q) for q in zip(*v))) for n, v in errors.items()}}
        now["events"] = schedule.observe(now)
        run["stale"] = 0 if e + 1 <= FREE or round(now["global"], 4) > max(round(c["global"], 4) for c in run["checks"]) else run["stale"] + 1
        if now["acceptable"] and rank(now) > max(rank(c) for c in run["checks"] if c["acceptable"]):
            best = {"weights": weights(), "epoch": e + 1}
        run["checks"].append(now)
        run |= {"epoch": e + 1, "seconds": time.time() - t0}
        state = {"model": weights(), "schedule": schedule.state_dict(), "gradients": watch.state_dict(), "run": run, "best": best}
        save_snapshot(path.with_name(f"{path.name}.epoch{e + 1}.pt"), mine, state)
        save_snapshot(live, mine, state)
        _log(f"{path.name}, epoch {e + 1}, {len(plan[e])} updates, {run['seconds']:.0f} s: " + ", ".join(f"{n} {100 * v:.2f}" for n, v in now.items() if "pairwise" in n and "minus" in n) + "; margins " + ", ".join(f"{n} {100 * g['margin']:+.2f}" for n, g in now["guards"].items()))
    out = {"best": best["weights"], "used": best["epoch"], "checks": run["checks"], "seconds": run["seconds"], "updates": run["total"], "rates": schedule.state,
           "gradients": watch.report() | {"by data set": streams_.by_dataset(watch.log)}}
    save_snapshot(done, mine, out)
    return load_snapshot(done, mine)


def overfitted(loop: Loop, s: Stream, level: str, noisy: bool, seed: int) -> dict[str, Any]:
    """Can the level learn 128 fixed windows of different images at all, and does it read their EEG? On a copy of the network, without dropout and corruption."""
    own, t = copy.deepcopy(loop), s.table
    rows = np.random.default_rng([seed, 91]).permutation(s.fit[t["scored"][s.fit]])
    _, first = np.unique(t["image"][rows], return_index=True)
    rows = np.sort(rows[np.sort(first)[: OVERFIT["windows"]]])
    for p in own.parameters():
        p.requires_grad_(False)
    params = [p for v in groups_of(own, level).values() for p in v]
    for p in params:
        p.requires_grad_(True)
    own.eval()
    o, image = seen(own, s, rows, None), torch.as_tensor(t["image"][rows], device=s.dev)
    y = F.normalize(s.d.targets["glob"][image].float(), dim=1)
    roll = torch.arange(len(rows), device=s.dev).roll(1)

    @torch.no_grad()
    def identified(other: bool, draw: int) -> float:
        given = o | {k: o[k][roll] for k in ("u", "raw", "present", "note")} if other else o
        g = F.normalize(own.space.unpack(solve(own, s, rows, given, level, drawn(s, rows, level, flow.ROLLOUT, seed, draw) if noisy else None)["d"])[0], dim=1) @ y.T
        return float((g < g.diagonal()[:, None]).float().sum(1).mean() / (len(rows) - 1))

    adam, first_loss, loss = torch.optim.AdamW(params, lr=3e-4), None, None
    before = identified(False, 999)
    for k in range(OVERFIT["updates"]):
        terms, _ = losses(own, s, rows, o, level, noisy, seed, k, (seed, 91, 0))
        loss = sum(terms.values())
        first_loss = first_loss if first_loss is not None else float(terms["task"].detach())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        adam.step()
        adam.zero_grad(set_to_none=True)
    return {"windows": len(rows), "updates": OVERFIT["updates"], "task loss before": first_loss, "task loss after": float(terms["task"].detach()), "pairwise before": before,
            "pairwise after, noise not seen in training": identified(False, 999), "pairwise after, condition of another window behind the own anchor" if level == "d" else "pairwise after, EEG of another window": identified(True, 999)}


# ---------------------------------------------------------------------------
# What came out
# ---------------------------------------------------------------------------


def described(loop: Loop, held: Mapping[str, Held], arms: Mapping[str, tuple[Mapping[str, torch.Tensor], bool]], level: str, seed: int, boot: int) -> dict[str, Any]:
    """The questions that a falling loss does not answer, on EEG that nothing was trained on."""
    out: dict[str, Any] = {}
    main, control = list(arms)[:2]
    for name, h in held.items():
        t, values, notes = h.s.table, {"direct": h.score(loop, h.direct)}, {}
        donors = elsewhere(t["clock"][h.rows], t["end"][h.rows], t["image"][h.rows])[1]
        ok = np.flatnonzero(donors >= 0)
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
            o = h.play(loop, level, seed, 0 if noisy else None, steps=True)
            values[n] = h.score(loop, o["d"])
            notes[n] = {"correction, share of the energy of the direct prediction": float(o["keep"].mean())} | {f"{k[4:]}, share of capped rows": float((v > 1).float().mean()) for k, v in o.items() if k.startswith("cap ")}
            notes[n] |= {f"{k[4:]}, quantiles 50 90 99 before the cap": np.quantile(v.numpy(), (0.5, 0.9, 0.99)).tolist() for k, v in o.items() if k.startswith("cap ")}
            values |= {f"{n}, {k}": h.score(loop, v) for k, v in o.items() if k.startswith("after step")}
            values[f"{n}, condition of another window"] = h.score(loop, h.play(loop, level, seed, 0 if noisy else None, np.where(donors >= 0, donors, np.arange(len(donors))))["d"])
            part = {g: np.searchsorted(ok, np.intersect1d(v, ok)) for g, v in h.groups.items()}
            values[f"{n}, whole EEG of another window"] = {k: v for k, v in judged(loop, h.s, h.rows, o["d"].to(h.s.dev), donors[ok], part, ok).items() if k.startswith("pairwise")}
            if noisy:
                values[f"{n}, started at zero"] = h.score(loop, h.play(loop, level, seed, None)["d"])
                more = [o["d"], *(h.play(loop, level, seed, k)["d"] for k in (1, 2))]
                values |= {f"{n}, noise {k}": h.score(loop, v) for k, v in enumerate(more) if k}
                values[f"{n}, mean of three draws"] = h.score(loop, torch.stack([v.float() for v in more]).mean(0))
                notes[n]["spread between draws, share of the correction"] = float((more[1].float() - more[0].float()).norm() / (more[0].float() - h.direct).norm().clamp(min=1e-9))
        pairs = [(n, "direct") for n in values if n != "direct"] + [(main, control)] + [(n, main) for n in values if n.startswith(f"{main}, ")] + [(n, control) for n in values if n.startswith(f"{control}, ")]
        if len(arms) == 4:
            pairs.append(tuple(list(arms)[2:]))
        out[name] = {"updates": len(h.rows), "notes": notes} | streams_.compared(values, pairs, boot)
    return out


def recovered(loop: Loop, s: Stream, arms: Mapping[str, tuple[Mapping[str, torch.Tensor], bool]], seed: int, boot: int) -> dict[str, Any]:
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
        direct = h.score(loop, h.direct)
        for n, (w, noisy) in arms.items():
            restore(loop, w)
            o = h.play(loop, "u", seed, 0 if noisy else None)
            a, b = o["error after"][off], o["error before"][off]
            res[n] = {"changed windows": int(off.sum()), "error left, share of the error before": float(a.sum() / b.sum()), "median of that share": float((a / b.clamp(min=1e-9)).median()),
                      "error made on unchanged windows, in units of the mean error of changed ones": float(o["error after"][~off].mean() / b.mean()) if (~off).any() else None}
            now = h.score(loop, o["d"])
            res[n]["identification minus direct from the same EEG"] = tested({"x": {k: now[k] - direct[k] for k in now if k.startswith(SHOWN)}}, boot)["x"]
        out[name] = res
    return out


def diffusion(lab: s85.Lab, inv: data.Inventory, out: Path, args: Any, seed: int, arm: str, smoke: bool = False) -> dict[str, Any]:
    """`F-D` or `F-U` with its control. The head and the initial weights are those of the corrected E1."""
    level, cfg = {"F-D": "d", "F-U": "u"}[arm], inv.cfg
    home = out / "recurrent" / ("smoke_f" if smoke else "f")
    home.mkdir(parents=True, exist_ok=True)
    parent = out / "recurrent" / "mixed_v2_short" / f"E1_s{seed}.pt"
    begin = opened(parent)["best"]
    streams, origin, parents = streams_.prepared(lab, inv, out, args, seed, smoke)
    loop = Loop(Space({k: begin[f"space.{k}"] for k in Space.NAMES}), cfg["model"]).to(lab.run.dev)
    restore(loop, begin)
    for s in streams.values():
        s.disturbed.keep = 400  # the windows of a batch come from all recordings
    held = {n: Held(loop, s) for n, s in streams.items()}
    plan = planned(streams, cfg, seed, 2 if smoke else EPOCHS, 12 if smoke else 0)
    _log(f"{arm}: batches per epoch {[len(e) for e in plan]}, of NOD {[sum(n == 'NOD' for n, _ in e) for e in plan]}")
    key = {"parents": parents["digest"], "E1": sha256_file(parent), "T": origin["THINGS"]["sha256"], "N": origin["NOD"]["sha256"], "configuration": digest(cfg), "seed": seed,
           "code": [sha256_file(Path(f.__file__)) for f in (network, flow)] + [digest(inspect.getsource(f)) for f in (Stream, seen, solve, drawn, losses, planned, Held, validated, groups_of, fit)]}
    first = {n: {k: overfitted(loop, s, level, k == "diffusion", seed) for k in ("diffusion", "control")} for n, s in streams.items()}
    _log(f"{arm}, 128 windows: " + json.dumps(first))
    removed = {n: 1 - (1 - v["diffusion"]["pairwise after, noise not seen in training"]) / max(1 - v["diffusion"]["pairwise before"], 1e-9) for n, v in first.items()}
    if not smoke and min(removed.values()) < 1 / 3:  # of the pairwise errors; THINGS has few of them left on recordings that T was fitted on
        raise RuntimeError(f"the level cannot even learn 128 windows, share of errors removed {removed}; look at the targets, the caps and the rates before a long training")
    runs = {arm: fit(home / f"{arm}_s{seed}", loop, streams, held, plan, level, True, seed, key)}
    restore(loop, begin)
    runs[f"{arm} control"] = fit(home / f"{arm}_control_s{seed}", loop, streams, held, plan, level, False, seed, key, [c["events"] for c in runs[arm]["checks"][1:]])
    arms = {n: (r["best"], "control" not in n) for n, r in runs.items()}
    at = runs[arm]["used"] or max(runs[arm]["checks"][1:], key=lambda c: c["global"])["epoch"]
    arms |= {f"{n}, epoch {at}": (opened(home / f"{n.replace(' ', '_')}_s{seed}.epoch{at}.pt")["model"], "control" not in n) for n in runs}
    boot = cfg["given"]["seeds"]["bootstrap"]
    report = {"schema": "stage8_7_diffusion_v1", "zero_sealed_access": True, "outer_runs_read": False, "smoke": smoke, "arm": arm, "seed": seed, "parents": parents, "E1": sha256_file(parent), "128 windows": first, "matched epoch": at,
              "training": {n: {k: v for k, v in r.items() if k not in ("best", "key", "random")} for n, r in runs.items()}, "data": described(loop, held, arms, level, seed, boot)}
    if level == "u":
        report["recovery"] = {n: recovered(loop, s, arms, seed, boot) for n, s in streams.items()}
    report["written"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    write_json(home / f"{arm}_s{seed}.json", s710._json_safe(report))
    for n, v in report["data"].items():
        end = f"pairwise, {streams[n].d.primary}"
        _log(f"{n}: " + "; ".join(f"{k} {100 * q[end]['mean']:+.2f} [{100 * q[end]['low']:.2f}, {100 * q[end]['high']:.2f}]" for k, q in v["differences"].items() if end in q))
    return report
