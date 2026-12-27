"""Stage 8.7, phase E — E1 learns how much of the last output to keep, E2 corrects UBM and DINO from the last state without noise. Imported by `run_stage8_7.py`.

T and N stay frozen. N identifies 96% of the images of its own fit runs and 55% of new ones, so on fit runs E reads copies of N that never saw the run (plan, 5.2). A recurrent arm and its control without history get the same updates in the same order, the same disturbed EEG, the same dropout seeds and the same rates.
Training and evaluation go through one function, `unroll`.
"""

from __future__ import annotations

import copy
import gc
import inspect
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import run_stage8_5 as s85  # first: it reads `--smoke` before the other runners are imported
import run_stage7_10 as s710
import run_stage7_12 as s712
import run_stage8_0 as s80
import stage8_7_data as data
import stage8_7_history as simple
import stage8_7_sustained as sustained
from audit_stage8_7_plan import audit
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata

import mindseye.stage8_7_loop as training
import mindseye.stage8_7_model as network
from mindseye.cache import digest, sha256_file, write_json
from mindseye.stage7_10_spatial import spatial_to_dct15
from mindseye.stage8_6_training import GroupSchedule
from mindseye.stage8_7_eval import elsewhere, ema, history, holm, mix, paired
from mindseye.stage8_7_loop import (Chunk, Disturbed, Exposure, Follower, Gradients, change_loss, class_weights, epoch, load_snapshot, rank_among, restore, same_image,
                                    save_snapshot, schedule_digest)
from mindseye.stage8_7_model import GATES, NONE, Edges, Loop, Space, State, evidence
from mindseye.stage8_7_stream import TICK, union
from mindseye.stage8_7_train import gallery, lanes, task_loss
from mindseye.stage8_spatial import nearest_tick
from mindseye.stage8_stream import WINDOW

RATES = {"raw_confidence": "raw_and_confidence", "u": "residual", "d": "residual", "edges": "edges"}
FOLDS = 3
FULL, GALLERY, MISSING = Edges(), 128, 0.5  # an electrode has no token if half of its window is missing
BLOCK, SAVE_EVERY = 16, 500
PARTS, NOD_PASSES = 6, 2  # a mixed epoch holds a sixth of the THINGS recordings and two passes of NOD
FREE, PATIENCE = 3, 2  # validations before the stopping rule counts, and how many without progress end a training
CONFLICT_AT = (0, 1, 2, 4)  # epochs after which the gradients of both data sets are compared


class GatesOnly(Edges):
    """No state is read, but both scores of the head stay as they are. Plain `Edges` without a source also sets `p_same` to 0.5, which removes two things at once."""

    any = True


SILENT = GatesOnly(False, False, False, False)
INFO = ("keep", "u uncapped", "global uncapped", "spatial uncapped")
_log = data._log


class Stream:
    """One data set behind its frozen direct models: the first one for new recordings, copy `k` for the fit recordings of fold `k`. `look` gives everything that does not depend on the state."""

    def __init__(self, name: str, d: simple.Things | simple.Nod, models: Sequence[sustained.Direct], fold: np.ndarray, inv: data.Inventory, args: Any, seed: int) -> None:
        self.name, self.d, self.models, self.fold, self.dev, self.table, self.inv = name, d, models, fold, d.dev, d.table, inv
        for model in models:
            for p in [*model.student.parameters(), *model.ubm.parameters()]:
                p.requires_grad_(False)
            model.train(False)
        t = self.table
        t["clock"] = t["recording"] * 100 + t["phase"]  # one recording at one phase
        self.fit = np.flatnonzero(t["fit"] if "fit" in t else ~t["role"])
        self.inner = np.flatnonzero(t["role"])
        self.moment = self.changes(np.arange(len(t["end"])))
        self.classes = class_weights(self.moment[self.fit])
        rng = np.random.default_rng([inv.cfg["given"]["seeds"]["sample"], len(name)])
        self.distractors = torch.as_tensor(np.sort(rng.choice(d.pool.cpu().numpy(), GALLERY - 1, replace=False)), device=self.dev)
        spans, keys, first = {}, {}, np.unique(t["recording"][self.fit], return_index=True)
        for k, i in zip(first[0], self.fit[first[1]]):
            keys[int(k)] = d.recording(int(i))
            mine = self.fit[t["recording"][self.fit] == k]
            start = np.sort(t["end"][mine[t["prior"][mine] == 0]]) - WINDOW
            stop = np.sort(t["end"][mine])
            parts = union([(a, a + WINDOW) for a in start] + [(e - TICK, e) for e in stop])  # intervals that all clocks share
            spans[int(k)] = np.array([(a // 5, b // 5) for a, b in parts])
        # A mixed epoch can revisit every NOD recording many times at the same disturbance turn.
        keep = max(24, len(keys)) if name == "NOD" else 24
        self.disturbed = Disturbed(lambda k: keys[k][1], spans, self.measured(args), seed, keep=keep)

    def measured(self, args: Any) -> np.ndarray:
        """Electrodes that were really there: NOD has seven interpolated ones."""
        if not isinstance(self.d, simple.Nod):
            return np.arange(63)
        runs = json.loads((s80.W / "stage8_1/nod/recordings.json").read_text())["recordings"]
        gone = {n for r in runs for n in r["interpolated"]}
        names = s712.load_events(args, "sub-01", s712.image_roles(args))[1]["trials"][0]["channels"]
        if len(names) != 63 or len(gone) != 7 or not gone <= set(names):
            raise ValueError(f"unexpected interpolated electrodes {sorted(gone)}")
        return np.array([i for i, n in enumerate(names) if n not in gone])

    def changes(self, rows: np.ndarray) -> np.ndarray:
        t = self.table
        return same_image(t["moment"][rows], t["moment"][np.maximum(rows - 1, 0)], t["prior"][rows] > 0)

    def eeg(self, rows: np.ndarray, turn: int | None, make: Callable[..., Any] | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`(x, lost, disturbed)`. Without `turn` the EEG is as it was recorded."""
        if turn is None:
            x = self.d.windows(rows)
            return x, torch.zeros_like(x, dtype=torch.bool), torch.zeros(len(rows), dtype=torch.bool, device=self.dev)
        parts = []
        for k, e in zip(self.table["recording"][rows], self.table["end"][rows] // 5):
            signal, lost, off = (make or self.disturbed)(int(k), turn)
            s = slice(e - WINDOW // 5, e)
            parts.append((signal[:, s], lost[:, s], off[s].any()))
        x, lost, off = (torch.from_numpy(np.stack([p[i] for p in parts])).to(self.dev) for i in range(3))
        return x.float(), lost, off

    def ask(self, rows: np.ndarray, what: str, *given: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """`tokens` or `read` of the model that belongs to every row."""
        kinds = np.unique(self.fold[rows])
        call = lambda k, *v: (r if isinstance(r := getattr(self.models[k], what)(*v), tuple) else (r,))  # noqa: E731
        if len(kinds) == 1:
            return call(kinds[0], *given)
        at = [torch.as_tensor(np.flatnonzero(self.fold[rows] == k), device=self.dev) for k in kinds]
        parts, back = [call(k, *(v[i] for v in given)) for k, i in zip(kinds, at)], torch.cat(at).argsort()
        return tuple(torch.cat(v)[back] for v in zip(*parts))

    @torch.no_grad()
    def look(self, space: Space, rows: np.ndarray, turn: int | None = None, make: Callable[..., Any] | None = None, *, need_clean: bool = True) -> dict[str, torch.Tensor]:
        x, lost, off = self.eeg(rows, turn, make)
        present, who = lost.float().mean(2) < MISSING, self.d.person(self.models[0], rows)
        tokens = torch.where(present[..., None], self.ask(rows, "tokens", x, who)[0], 0.0)
        out = {"x": x, "lost": lost, "off": off, "present": present, "u": where_token(present, (tokens - space.u_mean) / space.u_scale), "direct": space.pack(*self.ask(rows, "read", tokens))}
        if need_clean and turn is not None and off.any():
            clean = out["u"].clone()
            on = np.flatnonzero(off.cpu().numpy())
            at = torch.as_tensor(on, device=self.dev)
            clean[at] = (self.ask(rows[on], "tokens", self.d.windows(rows[on]), who[at])[0] - space.u_mean) / space.u_scale
            out["clean"] = clean
        return out


def where_token(present: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.where(present[..., None], x, 0.0)


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------


@torch.no_grad()
def units(streams: Mapping[str, Stream], scale: torch.Tensor, seed: int) -> Space:
    """Means, scales, energies and caps from 4,096 fit updates of each data set, both with the same weight. Targets of fit images only for the scale of the DINO residual."""
    one = {k: torch.zeros(1) for k in Space.NAMES}
    dev = scale.device
    raw = Space(one | {"u_mean": torch.zeros(63, 768), "u_scale": torch.ones(63, 768), "d_scale": scale.cpu()}).to(dev)
    parts: dict[str, list[torch.Tensor]] = {k: [] for k in ("u", "g", "s", "noise", "rg", "rs", "f")}
    for name, s in streams.items():
        t, rng = s.table, np.random.default_rng([seed, 98])
        pick = np.sort(rng.choice(s.fit[t["scored"][s.fit] & (t["prior"][s.fit] > 0)], 4096, replace=False))
        for part in s85._slices(len(pick), 256):
            rows = pick[part]
            now, old, other = s.look(raw, rows), s.look(raw, rows - 1), s.look(raw, rows, 1, need_clean=False)
            at = torch.as_tensor(t["image"][rows], device=dev)
            g, f = raw.unpack(now["direct"])
            y = spatial_to_dct15(s.d.targets["grid"][at].float())
            c = spatial_to_dct15(f)
            parts["u"].append(now["u"].half()), parts["g"].append(g), parts["s"].append(c)
            parts["rg"].append(s.d.targets["glob"][at].float() - g), parts["rs"].append(y - c)
            if other["off"].any():
                parts["noise"].append(((now["u"] - other["u"]) * other["present"][..., None])[other["off"]].half())
            parts["f"].append(evidence(now["x"], now["lost"], now["direct"], old["direct"], torch.ones(len(rows), dtype=torch.bool, device=dev)))
    v = {k: torch.cat(q).float() for k, q in parts.items()}
    floor = lambda x: x.clamp(min=max(1e-6, 0.05 * float(x[x > 0].median())))  # noqa: E731
    rms = lambda x, dim: x.square().mean(dim).sqrt()  # noqa: E731
    mean, sd = v["u"].mean(0), v["u"].std(0)
    centered = (v["u"] - mean).square().mean()
    glob, coef = floor(rms(v["rg"], 0)), floor(rms(v["rs"], (0, 1)))
    f = v["f"][:, : network.MEASURED]
    spread = f.std(0)
    return Space({"u_mean": mean, "u_scale": floor(sd), "d_scale": scale, "u_residual": floor(rms(v["noise"], (0, 1))), "d_residual": torch.cat([glob[None], coef.expand(15, -1)]),
                  "u_cap": 0.10 * centered.sqrt(), "g_cap": 0.50 * rms(v["g"], (0, 1)), "s_cap": 0.50 * rms(v["s"], (0, 1, 2)), "u_energy": centered, "g_energy": v["g"].square().mean(),
                  "s_energy": v["s"].square().mean(), "feature_mean": f.mean(0), "feature_scale": torch.where(spread > 1e-4, spread, 1.0)}).to(dev)


# ---------------------------------------------------------------------------
# One chunk
# ---------------------------------------------------------------------------


class Tick(torch.nn.Module):
    """`loop.correct` with tensors only. Every direct model reads all lanes and `who [L, models]` picks: the shapes stay fixed."""

    def __init__(self, loop: Loop, reads: Sequence[Callable[..., Any]], edges: Edges) -> None:
        super().__init__()
        self.loop, self.reads, self.edges = loop, reads, edges

    def forward(self, u0: torch.Tensor, raw: torch.Tensor, present: torch.Tensor, valid: torch.Tensor, u: torch.Tensor, d: torch.Tensor, same: torch.Tensor, q: torch.Tensor, drop: torch.Tensor, who: torch.Tensor) -> tuple[torch.Tensor, ...]:
        def read(tokens: torch.Tensor) -> tuple[torch.Tensor, ...]:
            parts = list(zip(*(f(tokens) for f in self.reads)))
            return tuple(p[0] if len(p) == 1 else sum(torch.where(who[:, k].view(-1, *[1] * (v.ndim - 1)), v, 0.0) for k, v in enumerate(p)) for p in parts)

        u, anchor, d, info = self.loop.correct(u0, raw, present, State(valid, u, d, d), same, q, self.edges, read, drop)
        return u, anchor, d, *(info[k] for k in INFO)


class Graphs:
    """The ticks of a training chunk as CUDA graphs, one per position. The GPU gets a tick as one call and not as 3,600 kernels.

    Three rules: no autocast around the capture (its cache of cast weights would tie the ticks together), one backward pass per forward pass, and weights that change in place."""

    def __init__(self, loop: Loop, s: Stream, edges: Edges, lanes: int, ticks: int) -> None:
        self.s, self.lanes, self.kinds = s, lanes, np.unique(s.fold[s.fit])
        dev, on = s.dev, {"device": s.dev, "requires_grad": True}
        make = lambda: (torch.randn(lanes, 63, 768, device=dev), torch.randn(lanes, 10, 128, **on), torch.ones(lanes, 63, dtype=torch.bool, device=dev), torch.ones(lanes, dtype=torch.bool, device=dev),  # noqa: E731
                        torch.randn(lanes, 63, 768, **on), torch.randn(lanes, 16, 768, **on), torch.full((lanes,), 0.5, **on), torch.full((lanes,), 0.5, **on), torch.zeros(lanes, len(network.EDGES), dtype=torch.bool, device=dev),
                        torch.eye(len(self.kinds), dtype=torch.bool, device=dev)[torch.zeros(lanes, dtype=torch.long, device=dev)])
        loop.train()
        reads = [s.models[k].read for k in self.kinds]
        self.ticks = torch.cuda.make_graphed_callables(tuple(Tick(loop, reads, edges) for _ in range(ticks)), tuple(make() for _ in range(ticks)), allow_unused_input=True)

    def __call__(self, t: int, u0: torch.Tensor, raw: torch.Tensor, present: torch.Tensor, state: State, same: torch.Tensor, q: torch.Tensor, drop: torch.Tensor, own: np.ndarray | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        n = len(own)
        who = own if isinstance(own, torch.Tensor) else torch.as_tensor(self.s.fold[own][:, None] == self.kinds, device=self.s.dev)
        given = [u0, raw, present, state.valid, state.u, state.d, same, q, drop, who]
        if n < self.lanes:  # lanes that ended are filled with copies, whose results nobody reads
            fill = torch.arange(self.lanes, device=self.s.dev) % n
            given = [v[fill] for v in given]
        u, anchor, d, *info = (v[:n] for v in self.ticks[t](*given))
        return u, anchor, d, dict(zip(INFO, info))


def unroll(loop: Loop, s: Stream, rows: np.ndarray, state: State, mode: str, edges: Edges, turn: int | None = None, drop: torch.Tensor | None = None, swap: Callable[[int, State], State] | None = None,
           make: Callable[..., Any] | None = None, graphs: Graphs | None = None, recovery: bool = True) -> tuple[dict[str, torch.Tensor], State]:
    """`rows [T, L]` in order, -1 where a lane has ended. Results are in the order of `rows[rows >= 0]`. A state restarts where the clock says so and nowhere else. `graphs` compute the same as `loop.correct`."""
    dev, active = s.dev, rows >= 0
    flat = rows[active]
    seen = s.look(loop.space, flat, turn, make, need_clean=recovery and mode == "deterministic")
    prior = s.table["prior"][flat]
    lanes = rows.shape[1]
    dense = bool(active.all() and len(rows))
    if dense:
        # Row-major batches: the preceding direct prediction is one row of lanes back.
        # evidence() masks every reset, including invalid/NaN state, before using it.
        valid = prior > 0
        if ((np.diff(rows, axis=0) != 1) & valid[lanes:].reshape(-1, lanes)).any():
            raise ValueError("an update was skipped")
        valid_gpu = torch.as_tensor(valid, device=dev)
        if valid[:lanes].any() and not (state.valid | ~valid_gpu[:lanes]).all():
            raise ValueError("an update has a past on the clock, but its state is empty")
        old = torch.cat((state.direct, seen["direct"][:-lanes]))
        owners = None if graphs is None else torch.as_tensor(s.fold[flat, None] == graphs.kinds, device=dev)
    else:
        at = np.full(rows.shape, -1)
        at[active] = np.arange(len(flat))
        old = torch.zeros_like(seen["direct"])
        valid = np.zeros(len(flat), bool)
        for t in range(len(rows)):
            here = active[t] & (np.where(active[t], s.table["prior"][np.maximum(rows[t], 0)], 0) > 0)
            k = np.flatnonzero(here)
            if not len(k):
                continue
            valid[at[t, k]] = True
            old[at[t, k]] = seen["direct"][at[t - 1, k]] if t else state.direct[k]
            if t == 0 and not state.valid[torch.as_tensor(k, device=dev)].all():
                raise ValueError("an update has a past on the clock, but its state is empty")
            if t and (rows[t, k] - rows[t - 1, k] != 1).any():
                raise ValueError("an update was skipped")
        valid_gpu = torch.as_tensor(valid, device=dev)
    features = evidence(seen["x"], seen["lost"], seen["direct"], old, valid_gpu)
    raw, logits = loop.reliability(seen["x"], features, loop.space, edges.blind)
    same, q = logits.sigmoid().unbind(1)
    parts: list[dict[str, torch.Tensor]] = []
    for t in range(len(rows)):
        if dense:
            lane = range(lanes)
            i, k = slice(t * lanes, (t + 1) * lanes), slice(None)
            now = state.reset(~valid_gpu[i])
        else:
            lane = np.flatnonzero(active[t])
            if not len(lane):
                break
            i, k = torch.as_tensor(at[t, lane], device=dev), torch.as_tensor(lane, device=dev)
            now = state.take(k).reset(torch.as_tensor(prior[at[t, lane]] == 0, device=dev))
        if swap is not None:
            now = swap(t, now)
        if mode == "fusion":
            d, info = loop.fuse(seen["direct"][i], now, same[i], q[i])
            u, anchor = seen["u"][i], seen["direct"][i]
        else:
            own = (flat[i] if owners is None else owners[i]) if dense else flat[at[t, lane]]
            given = (seen["u"][i], raw[i], seen["present"][i], now, same[i], q[i])
            u, anchor, d, info = loop.correct(*given, edges, lambda tokens: s.ask(own, "read", tokens), None if drop is None else drop[k]) if graphs is None else graphs(t, *given, drop[k], own)  # noqa: B023
        new = State(torch.ones(len(lane), dtype=torch.bool, device=dev), u, d, seen["direct"][i])
        state = new if len(lane) == rows.shape[1] else State(*(a.index_copy(0, k, b.to(a)) for a, b in ((getattr(state, n), getattr(new, n)) for n in ("valid", "u", "d", "direct"))))
        parts.append({"d": d, "anchor": anchor, "u": u} | info)
    out = {k: torch.cat([p[k] for p in parts]) for k in parts[0]} if parts else {}
    if parts and not torch.isfinite(out["d"]).all():
        bad = flat[(~torch.isfinite(out["d"]).all((1, 2))).cpu().numpy()]
        raise FloatingPointError(f"{s.name}: outputs of the rows {bad[:20].tolist()} are not finite")
    return out | {"same": same, "q": q, "logits": logits, "direct": seen["direct"], "off": seen["off"], "present": seen["present"], "clean": seen.get("clean", seen["u"]), "flat": flat}, state


def objective(loop: Loop, s: Stream, c: Chunk, o: Mapping[str, Any], mode: str, edges: Edges, key: Sequence[int]) -> dict[str, torch.Tensor]:
    """The losses of the plan, 6.1, on what the model emitted. A term without a row is left out."""
    space, dev, flat, weight = loop.space, s.dev, o["flat"], c.weight[c.rows >= 0]
    on, terms = np.flatnonzero(weight > 0), {}
    if len(on):
        k, image = torch.as_tensor(on, device=dev), torch.as_tensor(s.table["image"][flat[on]], device=dev)
        columns, w = gallery(image, s.d.pool, GALLERY, key), torch.as_tensor(weight[on], device=dev)
        task = lambda d: sum(task_loss(*space.unpack(d[k]), image, columns, s.d.targets, s.d.energy, w, c.expected).values())  # noqa: E731
        terms["task"] = task(o["d"])
        if mode == "deterministic":
            terms["task of the corrected UBM"] = 0.25 * task(o["anchor"])
        with torch.no_grad():
            rank = rank_among(space.unpack(o["direct"][k])[0], s.d.targets["glob"][image], image, s.d.targets["glob"][s.distractors], s.distractors)
        terms["reliability"] = 0.05 * F.mse_loss(o["q"][k], rank)
    if not edges.blind and s.classes:
        change = change_loss(o["logits"][:, 0], torch.as_tensor(s.moment[flat], device=dev), s.classes)
        if change is not None:
            terms["change"] = 0.10 * change
    if (~o["off"]).any():
        terms["keep"] = 0.05 * o["keep"][~o["off"]].mean()
    if mode == "deterministic" and o["off"].any():
        gap = ((o["u"] - o["clean"]) * space.u_scale / space.u_residual)[o["off"]]
        there = o["present"][o["off"]][..., None].float()
        terms["recovery"] = 0.10 * (F.smooth_l1_loss(gap, torch.zeros_like(gap), reduction="none", beta=1.0) * there).sum() / (there.sum() * gap.shape[2])
    return terms


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------


@torch.no_grad()
def play(loop: Loop, s: Stream, rows: np.ndarray, mode: str, edges: Edges, width: int = 64, make: Callable[..., Any] | None = None) -> dict[str, torch.Tensor]:
    """All of `rows` without interruption, one value per row in their order. Several short states follow each other in a lane."""
    loop.eval()
    first = np.flatnonzero(s.table["prior"][rows] == 0)
    if not len(first) or first[0] != 0:
        raise ValueError("the first row is not the start of a state")
    order, parts, state = [], [], None
    for block in lanes(np.split(np.arange(len(rows)), first[1:]), width, BLOCK, np.random.default_rng(0)):
        state = State.empty(block.shape[1], s.dev) if state is None else state
        o, state = unroll(loop, s, np.where(block >= 0, rows[np.maximum(block, 0)], -1), state, mode, edges, None if make is None else 0, make=make, recovery=False)
        order.append(block[block >= 0])
        parts.append({k: o[k].half() if o[k].ndim > 2 else o[k].float() for k in ("d", "direct", "same", "q", "keep", "w", "u uncapped", "global uncapped", "spatial uncapped") if k in o})
    back = torch.as_tensor(np.argsort(np.concatenate(order)), device=s.dev)
    return {k: torch.cat([p[k] for p in parts])[back] for k in parts[0]}


def judged(loop: Loop, s: Stream, rows: np.ndarray, d: torch.Tensor, at: np.ndarray, groups: Mapping[str, np.ndarray], as_rows: np.ndarray | None = None) -> dict[str, torch.Tensor]:
    """Per image: outputs `d[at]` against the images of `rows[as_rows]` (the same updates by default)."""
    g, f = zip(*(loop.space.unpack(d[torch.as_tensor(at[k], device=s.dev)]) for k in s85._slices(len(at), 1024)))
    to = rows[at if as_rows is None else as_rows]
    return simple.reduced(s.d, simple.scores(s.d, torch.cat(g), torch.cat(f), to), to, groups)


def guarded(s: Stream, now: Mapping[str, torch.Tensor], direct: Mapping[str, torch.Tensor]) -> dict[str, float]:
    keys = [f"{m}, {g}" for m in ("pairwise", "4x4", "switch") for g in (s.d.primary, s.d.guard)]
    return {f"{s.name}, {k}": float(now[k].nanmean()) for k in keys} | {f"{s.name}, {k}, minus direct": float((now[k] - direct[k]).nanmean()) for k in keys}


def validate(loop: Loop, streams: Mapping[str, Stream], mode: str, edges: Edges) -> dict[str, Any]:
    """Uninterrupted inner recordings. The guards are those of the plan, 6.4, against the direct parents."""
    out: dict[str, Any] = {}
    for s in streams.values():
        o, on = play(loop, s, s.inner, mode, edges), np.flatnonzero(s.table["scored"][s.inner])
        groups = s.d.groups(s.inner[on])
        out |= guarded(s, *(judged(loop, s, s.inner, o[k], on, groups) for k in ("d", "direct")))
    return guarded_against(out)


def guarded_against(out: Mapping[str, float]) -> dict[str, Any]:
    """The scores of a validation with every guard of the plan, 6.4."""
    limits = {"NOD, pairwise, early": -0.01, "NOD, switch, late": 0.01} | ({"THINGS, pairwise, aligned": -0.01, "THINGS, 4x4, aligned": -0.002, "THINGS, switch, nearest": 0.01} if "THINGS, pairwise, aligned, minus direct" in out else {})
    guards = {}
    for k, limit in limits.items():  # each on its own, also after another one has failed; a negative margin fails
        v = out[f"{k}, minus direct"]
        margin = v - limit if limit < 0 else limit - v
        guards[k] = {"minus direct": v, "limit": limit, "margin": margin, "passes": bool(margin >= 0)}
    return dict(out) | {"global": out["NOD, pairwise, late"], "guards": guards, "acceptable": all(g["passes"] for g in guards.values())}


def rank(c: Mapping[str, Any]) -> tuple[float, float, int]:
    return round(c["global"], 4), round(c.get("THINGS, pairwise, nearest", 0.0), 4), -c["epoch"]


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def portions(table: Mapping[str, np.ndarray], use: np.ndarray, count: int, seed: int) -> list[np.ndarray]:
    """`use` in `count` parts of whole recordings. Every participant gives the same number of recordings to every part, and the parts are about equally long."""
    rng, parts, total = np.random.default_rng([seed, 94]), [[] for _ in range(count)], np.zeros(count)
    for person in np.unique(table["person"][use]):
        kinds, n = np.unique(table["recording"][use[table["person"][use] == person]], return_counts=True)
        if len(kinds) % count:
            raise ValueError(f"{len(kinds)} recordings of participant {person} do not make {count} equal parts")
        order = np.argsort(-n, kind="stable")
        for k in range(0, len(kinds), count):  # recordings of similar length, the longest one to the shortest part
            free = rng.permutation(count)
            to = free[np.argsort(total[free], kind="stable")]
            for i, j in zip(order[k : k + count], to):
                parts[j].append(kinds[i])
                total[j] += n[i]
    return [use[np.isin(table["recording"][use], v)] for v in parts]


def woven(a: Sequence[Chunk], b: Sequence[Chunk]) -> list[Chunk]:
    """Both lists completely, each in its order and evenly spread over the epoch: one of each in turn if they are equally long."""
    at = [((k + 0.5) / len(v), j, c) for j, v in enumerate((a, b)) for k, c in enumerate(v)]
    return [c for _, _, c in sorted(at, key=lambda q: q[:2])]


def plan(streams: Mapping[str, Stream], cfg: Mapping[str, Any], epochs: int, alone: int, seed: int, limit: int = 0) -> list[list[Chunk]]:
    """All chunks of all epochs. The first `alone` epochs hold one pass of NOD. A later one holds the next part of one pass over THINGS and `NOD_PASSES` whole passes of NOD, about as many chunks."""
    size, phases = (cfg["train"]["lanes"], cfg["train"]["ticks"]), cfg["stream"]["train_phases_ms"]
    things = portions(streams["THINGS"].table, streams["THINGS"].fit, PARTS, seed) if "THINGS" in streams and not limit else None
    out, turn = [], 0

    def nod() -> list[Chunk]:
        nonlocal turn
        turn += 1
        return epoch(streams["NOD"].table, streams["NOD"].fit, "NOD", turn - 1, seed, size, phases, per_image=False)

    for e in range(epochs):
        if e < alone or "THINGS" not in streams:
            chunks = nod() if e < alone else [c for _ in range(NOD_PASSES) for c in nod()]
        else:
            use = streams["THINGS"].fit if things is None else things[(e - alone) % PARTS]
            chunks = woven(epoch(streams["THINGS"].table, use, "THINGS", 0, seed, size, phases, per_image=True), [c for _ in range(NOD_PASSES) for c in nod()])
        out.append(chunks[:limit] if limit else chunks)
    return out


def dropped(cfg: Mapping[str, Any], count: int, key: Sequence[int], dev: torch.device) -> torch.Tensor:
    """History edges that a lane does not get in one chunk. Drawn apart from everything else, for an arm without history too."""
    rng = np.random.default_rng([*key, 99])
    off = rng.random((count, len(network.EDGES))) < cfg["edge_dropout"]
    return torch.as_tensor(off | (rng.random((count, 1)) < cfg["history_dropout"]), device=dev)


def fixed_chunks(streams: Mapping[str, Stream], cfg: Mapping[str, Any], seed: int, count: int = 48) -> dict[str, list[Chunk]]:
    """The first chunks of one pass on a clock that the training does not reach. The same for every arm and epoch."""
    phases = cfg["stream"]["train_phases_ms"]
    return {n: epoch(s.table, s.fit, n, len(phases) - 1, seed, (cfg["train"]["lanes"], cfg["train"]["ticks"]), phases, per_image=n == "THINGS")[:count] for n, s in streams.items()}


def conflict(loop: Loop, streams: Mapping[str, Stream], fixed: Mapping[str, Sequence[Chunk]], groups: Mapping[str, Sequence[torch.nn.Parameter]], mode: str, edges: Edges, seed: int, every: int = 6) -> dict[str, Any]:
    """Cosine between the gradients of the two data sets, by group and objective, without dropout and without an update. Every sixth chunk counts, the others only carry the state.
    The cosine between two halves of the same data set says how much of a low value is noise."""
    loop.eval()
    own = {k: [p for p in v if p.requires_grad] for k, v in groups.items()}
    params, total, used = [p for v in own.values() for p in v], {}, {}
    for name, chunks in fixed.items():
        s, state = streams[name], None
        for k, c in enumerate(chunks):
            state, counts = State.empty(c.rows.shape[1], s.dev) if c.first else state, k % every == every - 1
            with torch.set_grad_enabled(counts):
                o, after = unroll(loop, s, c.rows, state, mode, edges, 1, recovery=counts)
            state = after.detach()
            if not counts:
                continue
            half = (k // every) % 2
            used[name] = used.get(name, 0) + 1
            for term, loss in objective(loop, s, c, o, mode, edges, (seed, 98, k)).items():
                if not loss.requires_grad:
                    continue
                it = iter(torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True))
                for g, v in own.items():
                    flat = torch.cat([(torch.zeros_like(p) if d is None else d).flatten().float() for p, d in ((p, next(it)) for p in v)]).cpu() if v else torch.zeros(0)
                    for t in (term, "all"):
                        at = (g, t, name, half)
                        total[at] = total[at] + flat if at in total else flat.clone()
            del o
    cos = lambda a, b: float(F.cosine_similarity(a, b, dim=0)) if a.norm() > 0 and b.norm() > 0 else None  # noqa: E731
    out: dict[str, Any] = {"chunks": used, "groups": {}}
    for g, t in dict.fromkeys((g, t) for g, t, _, _ in total):
        parts = {n: [total.get((g, t, n, h)) for h in (0, 1)] for n in fixed}
        row: dict[str, Any] = {}
        for n, (a, b) in parts.items():
            if a is not None and b is not None:
                row |= {f"{n}, norm": float((a + b).norm()) / used[n], f"{n}, between halves": cos(a, b)}
        whole = {n: sum(x for x in v if x is not None) for n, v in parts.items() if any(x is not None for x in v)}
        if len(whole) == 2:
            row["THINGS and NOD"] = cos(whole["THINGS"], whole["NOD"])
        out["groups"].setdefault(g, {})[t] = row
    return out


def by_dataset(log: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The diagnostics during the training: mean gradient norm of every objective on every group, for each data set."""
    out: dict[str, Any] = {}
    for row in log:
        for g, v in row["norm"].items():
            for t, x in v.items():
                out.setdefault(g, {}).setdefault(t, {}).setdefault(row.get("dataset", "unknown"), []).append(x)
    return {g: {t: {d: {"mean norm": float(np.mean(x)), "measured": len(x)} for d, x in v.items()} for t, v in w.items()} for g, w in out.items()}


def train(path: Path, loop: Loop, streams: Mapping[str, Stream], chunks: Sequence[Sequence[Chunk]], cfg: Mapping[str, Any], seed: int, mode: str, edges: Edges, parents: Mapping[str, Any], key: Mapping[str, Any],
          follow: Sequence[Mapping[str, str]] | None = None) -> dict[str, Any]:
    """One arm. The best guarded epoch wins, and epoch 0 can win. A run that was interrupted continues with the next update.
    It ends early if NOD late has no new best value, guarded or not, in `PATIENCE` validations after the first `FREE`. With `follow`, the events of another arm, it takes exactly as many epochs as that one."""
    groups, dev = loop.groups(mode), next(iter(streams.values())).dev
    rates = {k: cfg["peak_lr"][v]["EF"] for k, v in RATES.items()}
    schedule = GroupSchedule(groups, rates) if follow is None else Follower(groups, rates, follow)
    mine, watch, seen = digest(dict(key) | {"schedule": schedule_digest(chunks), "mode": mode, "edges": vars(edges), "follow": follow}), Gradients(groups), Exposure()
    weights = lambda: {k: v.detach().cpu().clone() for k, v in loop.state_dict().items()}  # noqa: E731
    size = cfg["train"]["lanes"]
    empty = lambda: {n: State.empty(size, dev) for n in streams}  # noqa: E731
    fixed = fixed_chunks(streams, cfg, seed) if len(streams) == 2 else None
    last = len(chunks) if follow is None else len(follow)
    done, live = path.with_suffix(".pt"), path.with_name(f"{path.name}.latest.pt")
    if (r := load_snapshot(done, mine)) is not None:
        restore(loop, r["best"])
        return r
    saved = load_snapshot(live, mine)
    if saved is None:
        schedule.unlock(list(schedule.state), sum(map(len, chunks)))
        run = {"epoch": 0, "step": 0, "total": 0, "checks": [validate(loop, streams, mode, edges) | {"epoch": 0, "acceptable": True}], "sums": {}, "seconds": 0.0, "stale": 0}
        if fixed:
            run["conflict"] = {"0": conflict(loop, streams, fixed, watch.groups, mode, edges, seed)}
        states, best = empty(), {"weights": weights(), "schedule": copy.deepcopy(schedule.state_dict()), "epoch": 0}
    else:
        restore(loop, saved["model"])
        schedule.load_state_dict(saved["schedule"])
        watch.load_state_dict(saved["gradients"])
        seen.load_state_dict(saved["exposure"])
        run, best = saved["run"], saved["best"]
        states = {n: State.load(v, dev) for n, v in saved["states"].items()}
        _log(f"{path.name}: continues at epoch {run['epoch'] + 1}, step {run['step']}")

    # Elapsed host time, without adding CUDA barriers. The finite checks already
    # wait for the output and loss. Buckets are wall times, not GPU kernel timings.
    timing = run.setdefault("wall seconds", {})

    def record(label: str, started: float) -> None:
        row = timing.setdefault(label, {"calls": 0, "seconds": 0.0})
        row["calls"] += 1
        row["seconds"] += time.perf_counter() - started

    def keep(at: Path = live, **more: Any) -> None:
        start_save = time.perf_counter()
        save_snapshot(at, mine, {"model": weights(), "schedule": schedule.state_dict(), "gradients": watch.state_dict(), "exposure": seen.state_dict(), "run": run, "best": best, "states": {n: v.dictionary() for n, v in states.items()}} | more)
        record("snapshot", start_save)

    graphs = {n: Graphs(loop, s, edges, size, cfg["train"]["ticks"]) for n, s in streams.items()} if mode == "deterministic" and dev.type == "cuda" else {}
    t0 = time.time() - run["seconds"]
    for e in range(run["epoch"], last):
        if run["stale"] >= PATIENCE and follow is None:
            break
        for k in range(run["step"], len(chunks[e])):
            start_step = time.perf_counter()
            c, s = chunks[e][k], streams[chunks[e][k].data]
            loop.train()
            torch.manual_seed(int(np.random.default_rng([seed, e, k]).integers(2**62)))  # the same dropout for both arms, and after a restart
            before = State.empty(c.rows.shape[1], dev) if c.first else states[c.data]
            fast = None if watch.due(run["total"]) else graphs.get(c.data)  # the diagnostics need several backward passes
            bucket = c.data + (" audit" if watch.due(run["total"]) else " normal")
            o, after = unroll(loop, s, c.rows, before, mode, edges, e, dropped(cfg["model"], c.rows.shape[1], (seed, e, k), dev) if mode == "deterministic" else None, graphs=fast)
            record(bucket + " through forward", start_step)
            start_rest = time.perf_counter()
            terms = objective(loop, s, c, o, mode, edges, (seed, e, k))
            loss = sum(terms.values(), torch.zeros((), device=dev))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{path.name}, epoch {e + 1}, step {k}: {terms}; rows {o['flat'][:20].tolist()}")
            watch.measure(run["total"], terms)
            if watch.due(run["total"]):
                watch.log[-1]["dataset"] = c.data
            if loss.requires_grad:
                loss.backward()
            else:  # disturbed EEG without a target or a label: the state and the schedule go on, the weights stay
                run["without loss"] = run.get("without loss", 0) + 1
            watch.stepped(schedule.step())
            states[c.data] = after.detach()
            seen.add(c)
            for n, v in terms.items():
                run["sums"][f"{c.data}, {n}"] = run["sums"].get(f"{c.data}, {n}", 0.0) + float(v.detach())
            record(bucket + " loss and update", start_rest)
            run |= {"step": k + 1, "total": run["total"] + 1, "seconds": time.time() - t0}
            if run["total"] % SAVE_EVERY == 0:
                keep()
                _log(f"{path.name}: epoch {e + 1}, step {k + 1} of {len(chunks[e])}, {run['seconds'] / run['total']:.2f} s per step")
                _log(f"{path.name}: cumulative wall times {json.dumps(timing, sort_keys=True)}")
        start_val = time.perf_counter()
        now = validate(loop, streams, mode, edges) | {"epoch": e + 1}
        record("epoch validation", start_val)
        now |= {"events": schedule.observe(now), "loss": {n: v / sum(c.data == n.split(",")[0] for c in chunks[e]) for n, v in run["sums"].items()}, "updates": len(chunks[e])}
        if fixed and e + 1 in CONFLICT_AT:
            start_val = time.perf_counter()
            run["conflict"][str(e + 1)] = conflict(loop, streams, fixed, watch.groups, mode, edges, seed)
            record("gradients of both data sets", start_val)
        run["stale"] = 0 if e + 1 <= FREE or round(now["global"], 4) > max(round(c["global"], 4) for c in run["checks"]) else run["stale"] + 1
        if now["acceptable"] and rank(now) > max(rank(c) for c in run["checks"] if c["acceptable"]):
            best = {"weights": weights(), "schedule": copy.deepcopy(schedule.state_dict()), "epoch": e + 1}  # the moments that belong to these weights
        run["checks"].append(now)
        run |= {"epoch": e + 1, "step": 0, "sums": {}, "seconds": time.time() - t0}
        states = empty()
        keep()
        manifest = seen.manifest({n: s.table for n, s in streams.items()}, parents)
        for v in manifest["data"].values():
            del v["windows"]  # the rows are in "exposure"
        keep(path.with_name(f"{path.name}.epoch{e + 1}.pt"), check=now, manifest=manifest)  # everything that a continuation needs, also of an epoch that the guards reject
        _log(f"{path.name}, epoch {e + 1}: " + ", ".join(f"{k} {100 * v:.2f}" for k, v in now.items() if "pairwise" in k) + f" {'' if now['acceptable'] else 'guard '}{now['events'] or ''}, {run['seconds']:.0f} s")
        _log(f"{path.name}, epoch {e + 1}, margins of the guards in points: " + ", ".join(f"{k} {100 * g['margin']:+.2f}{'' if g['passes'] else ' FAILS'}" for k, g in now["guards"].items()) + f"; validations without progress {run['stale']}")
    chunks = chunks[: run["epoch"]]  # what was trained
    seen.check([c for e in chunks for c in e])
    manifest = seen.manifest({n: s.table for n, s in streams.items()}, parents)
    np.savez_compressed(path.with_name(f"{path.name}.windows.npz"), **{n: v.pop("windows") for n, v in manifest["data"].items()})
    out = {"best": best["weights"], "best schedule": best["schedule"], "used": next(c for c in run["checks"] if c["epoch"] == best["epoch"]), "checks": run["checks"], "epochs planned": last, "gradients": watch.report() | {"by data set": by_dataset(watch.log)}, "gradients of both data sets": run.get("conflict"),
           "exposure": manifest, "wall seconds": timing, "chunks without a loss": run.get("without loss", 0), "seconds": run["seconds"], "rates": schedule.state, "schedule digest": schedule_digest(chunks)}
    save_snapshot(done, mine, out)
    restore(loop, best["weights"])
    return load_snapshot(done, mine)


def copies(lab: s85.Lab, nod: simple.Nod, out: Path, seed: int) -> tuple[list[sustained.Direct], np.ndarray, dict[str, Any], dict[str, sustained.Sustained]]:
    """N again, by the same code and recipe, without a third of the fit runs each. No image is shown in two fit runs, so a copy knows neither the EEG nor the images of its fold.
    Returns the models, the model of every update (0 is N), what they are, and their training data."""
    s, t, people = nod.s, nod.s.table, range(len(nod.s.people))
    sampler = json.loads((out / "sustained.json").read_text())["N"]["sampler"]
    saved, tied, origin = sustained.parent(lab, out)
    runs = np.unique(t["run"][t["role"] == 0])
    fold = np.where(t["role"] == 0, 1 + np.searchsorted(runs, t["run"]) % FOLDS, 0)
    models, info, views = [], {}, {}
    for k in range(1, FOLDS + 1):
        name, away = f"N_without_fold_{k}_s{seed}", fold == k
        view = copy.copy(s)
        view.table = t | {"role": np.where(away, 3, t["role"])}  # 3 is no role: these updates do not exist for the copy
        held = np.unique(t["image"][away & (t["image"] >= 0)])
        if np.isin(t["image"][(t["role"] == 0) & ~away], held).any():
            raise ValueError("an image is shown in two folds")
        view.pool = s.pool[~torch.isin(s.pool, torch.as_tensor(held, device=s.dev))]
        path, key = out / "recurrent" / f"{name}.pt", sustained.recipe(view, origin, people, sampler, seed)
        model = sustained.Direct(lab, saved, tied, len(people))
        if path.is_file():
            r = torch.load(path, weights_only=True, map_location="cpu")
            if r["recipe"] != key:
                raise ValueError(f"{path} belongs to another parent, split, configuration or recipe")
        else:
            sustained.match(model, view, people)
            r = sustained.adapt(model, view, people, sampler, seed) | {"parent": origin["sha256"], "recipe": key}
            torch.save(r, path.with_suffix(".partial"))
            path.with_suffix(".partial").replace(path)
        models.append(sustained.Direct(lab, r["best"], tied, len(people)))
        info[name], views[name] = {"sha256": sha256_file(path), "runs left out": np.unique(t["run"][away]).tolist(), "used": r["used"]}, view
    return models, fold, info, views


def lineage(inv: data.Inventory, nod: simple.Nod, origin: Mapping[str, Mapping[str, str]], out: Path, seed: int, info: Mapping[str, Any], views: Mapping[str, sustained.Sustained]) -> dict[str, Any]:
    """Every window or interval that trained T, N, a copy of N or an ancestor. T and N are read as their schedules drew them."""
    streams = inv.streams()
    arrays = {f"THINGS {inv.names[i]} {r:02d}": np.array(union(v["trained"]), np.int32).reshape(-1, 2) for (i, r), v in streams.items()}  # B, E86 and C
    for i in (0, 1):
        for stage, cover in inv.older(i).items():
            arrays |= {f"{stage} {inv.names[i]} {r:02d}": np.array(v, np.int32).reshape(-1, 2) for r, v in cover.items()}
    report = json.loads((out / "sustained.json").read_text())
    used, t = {"N": report["arms"][origin["NOD"]["checkpoint"]]["used"]["epoch"]} | {k: v["used"]["epoch"] for k, v in info.items()}, nod.s.table
    for name, view in ({"N": nod.s} | dict(views)).items():
        steps = sustained.SAMPLERS[report["N"]["sampler"]](view, range(len(nod.s.people)), max(b for _, b in inv.cfg["C"]["epochs"].values()), seed)[: used[name]]
        rows = np.unique(np.concatenate([r for e in steps for r, _ in e]))
        arrays[f"NOD windows of {name} (person, run, end)"] = np.stack([t["person"][rows], t["run"][rows], t["end"][rows]], 1).astype(np.int32)
    path = out / "recurrent" / f"parents_s{seed}_short.npz"
    np.savez_compressed(path, **arrays)
    return {"T": dict(origin["THINGS"]), "N": dict(origin["NOD"]), "file": path.name, "digest": digest({k: digest(v.tolist()) for k, v in arrays.items()}), "kept at epoch": used, "copies of N": dict(info),
            "seconds of THINGS that trained T or its Stage 8 parents": int(sum(int((v[:, 1] - v[:, 0]).sum()) for k, v in arrays.items() if k.startswith("THINGS")) // 1000)}


# ---------------------------------------------------------------------------
# What came out
# ---------------------------------------------------------------------------


def shuffled(loop: Loop, s: Stream, rows: np.ndarray, d: torch.Tensor, groups: Mapping[str, np.ndarray], on: np.ndarray) -> dict[str, torch.Tensor]:
    """The whole stream moved against its images, three times; the state is always the real past of the EEG that is scored."""
    t, out = s.table, []
    donor = elsewhere(t["clock"][rows], t["end"][rows], np.where(t["scored"][rows], t["image"][rows], -1))
    for q in donor:
        ok = q[on] >= 0
        part = {k: np.searchsorted(np.flatnonzero(ok), np.intersect1d(v, np.flatnonzero(ok))) for k, v in groups.items()}
        got = judged(loop, s, rows, d, q[on[ok]], part, on[ok])
        out.append({k: v for k, v in got.items() if k.startswith("pairwise")})
    return {k: torch.stack([o[k] for o in out if k in o]).nanmean(0) for k in out[0]}


def pairs_of(s: Stream, rows: np.ndarray) -> dict[str, np.ndarray]:
    """Positions of the updates at 510, 710 and 810 ms of the same presentation and clock; only presentations with all three."""
    t, nod, got = s.table, s.d.s, {"510 ms": [], "710 ms": [], "810 ms": []}
    for clock in np.unique(t["clock"][rows]):
        at = np.flatnonzero(t["clock"][rows] == clock)
        run = s.inv.nod_runs[nod.people[clock // 10000], int(clock // 100 % 100)]
        near = [nearest_tick(run["onset"][run["own"]], t["end"][rows[at]], a, nod.cfg["pair_tolerance_ms"]) for a in (510, 710, 810)]
        ok = np.all([n >= 0 for n in near], 0)
        for k, n in zip(got, near):
            got[k].append(at[n[ok]])
    out = {k: np.concatenate(v) for k, v in got.items()}
    if len({tuple(t["presentation"][rows[v]].tolist()) for v in out.values()}) != 1:
        raise ValueError("a pair mixes two presentations")
    return out


def age_table(age: np.ndarray, v: np.ndarray, step: int = 25) -> tuple[np.ndarray, np.ndarray]:
    """Mean of `v` per age: all that a predictor knows that sees only the schedule. Made on other recordings than those it is applied to."""
    kinds, at = np.unique(age // step, return_inverse=True)
    return (kinds + 0.5) * step, np.bincount(at, v) / np.bincount(at)


def shown_age(s: Stream, rows: np.ndarray) -> np.ndarray:
    """Time since the last onset, -1 before the first. The `age` of the table is another one: that of the newest image that is at least 375 ms old. The model gets neither."""
    t, nod, out = s.table, s.d.s, np.full(len(rows), -1)
    for k in np.unique(t["recording"][rows]):
        at = np.flatnonzero(t["recording"][rows] == k)
        onset, end = s.inv.nod_runs[nod.people[k // 100], int(k % 100)]["onset"], t["end"][rows[at]]
        e = np.searchsorted(onset, end, "right") - 1
        out[at] = np.where(e >= 0, end - onset[e], -1)
    return out


def moments(s: Stream, rows: np.ndarray, shares: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """Scores and shares around the onset of an image and at its first update with a target, where no label of a change exists."""
    t, shown = s.table, shown_age(s, rows)
    on, seen, before = t["scored"][rows], t["presentation"][rows], np.maximum(rows - 1, 0)
    first = on & ~((t["prior"][rows] > 0) & t["scored"][before] & (t["presentation"][before] == seen))
    parts = {"new image shown, response not due": (shown >= 0) & (shown < s.d.s.cfg["active_ms"][0]), "first update with a target": first, "later updates with a target": on & ~first, "fixation": t["moment"][rows] == training.FIXATION}
    return {n: {"updates": int(m.sum())} | {k: {"mean": float(v[m].mean()), "quantiles 5 25 50 75 95": np.quantile(v[m], (0.05, 0.25, 0.5, 0.75, 0.95)).tolist()} for k, v in shares.items()} for n, m in parts.items() if m.any()}


def truth_of(s: Stream, rows: np.ndarray, direct: torch.Tensor, loop: Loop) -> tuple[np.ndarray, np.ndarray]:
    """Scored positions, and the share of fixed distractors that the direct prediction beats there: what `q` should be."""
    on = np.flatnonzero(s.table["scored"][rows])
    image, glob = torch.as_tensor(s.table["image"][rows[on]], device=s.dev), s.d.targets["glob"]
    parts = [rank_among(loop.space.unpack(direct[torch.as_tensor(on[k], device=s.dev)])[0], glob[image[k]], image[k], glob[s.distractors], s.distractors) for k in s85._slices(len(on), 1024)]
    return on, torch.cat(parts).cpu().numpy().astype(float)


def gates(s: Stream, rows: np.ndarray, o: Mapping[str, torch.Tensor], loop: Loop, known_ages: tuple[np.ndarray, np.ndarray, float] | None = None) -> dict[str, Any]:
    """Do the two scores of the head mean what they should? Against labels that the model never got. `known_ages` are the table of the ages and the mean on the calibration runs."""
    t, label = s.table, s.moment[rows]
    same, q = o["same"].cpu().numpy().astype(float), o["q"].cpu().numpy().astype(float)
    out: dict[str, Any] = {"same images": int((label == 1).sum()), "changes": int((label == 0).sum())}
    known = np.isfinite(label)
    if min(out["same images"], out["changes"]):
        a, y = same[known], label[known]
        ranks = np.empty(len(a))
        order = np.argsort(a, kind="stable")
        ranks[order] = np.arange(1, len(a) + 1)
        ids, inv, n = np.unique(a, return_inverse=True, return_counts=True)
        ranks = (np.bincount(inv, ranks) / n)[inv]
        pos = y.sum()
        out |= {"AUROC of same image": float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * (len(y) - pos))), "Brier score": float(np.mean((a - y) ** 2)), "Brier score of a constant": float(y.mean() * (1 - y.mean()))}
    on, truth = truth_of(s, rows, o["direct"], loop)
    a, b = rankdata(q[on]), rankdata(truth)
    corr = float(np.corrcoef(a, b)[0, 1]) if np.ptp(a) > 0 and np.ptp(b) > 0 else None
    out |= {"error of q": float(np.mean((q[on] - truth) ** 2)), "error of a constant": float(truth.var()), "rank correlation of q": corr,
            "q in tenths": [{"q": float(q[on][b].mean()), "true": float(truth[b].mean()), "updates": len(b)} for b in np.array_split(np.argsort(q[on]), 10)]}
    shares = {"same": same, "q": q} | ({"history, global": o["w"][:, 0].cpu().numpy(), "history, spatial": o["w"][:, 1].cpu().numpy()} if "w" in o else {})
    if isinstance(s.d, simple.Nod):
        in_steps = lambda age: {f"{a}": {k: float(v[m].mean()) for k, v in shares.items()} for a in range(0, 1500, 75) if (m := (age >= a) & (age < a + 75)).any()}  # noqa: E731
        out |= {"by time since the last onset": in_steps(shown_age(s, rows)), "by age of the target": in_steps(t["age"][rows]), "by moment": moments(s, rows, shares)}
    if known_ages is not None:
        at, mean, constant = known_ages
        out |= {"error of the age table of the calibration runs": float(np.mean((truth - np.interp(t["age"][rows[on]], at, mean)) ** 2)), "error of the mean of the calibration runs": float(np.mean((truth - constant) ** 2))}
    out["standard deviation over all updates"] = {k: float(v.std()) for k, v in shares.items()}
    out["by change"] = {n: {k: float(v[label == y].mean()) for k, v in shares.items()} for n, y in (("same image", 1), ("another image", 0)) if (label == y).any()}
    caps = {k: o[k].float() for k in INFO[1:] if k in o}  # RMS of a correction before the limit, in units of the limit
    return out | {f"{k}, share of capped updates": float((v > 1).float().mean()) for k, v in caps.items()} | {f"{k}, quantiles 50 90 99": np.quantile(v.cpu().numpy(), (0.5, 0.9, 0.99)).tolist() for k, v in caps.items()}


@torch.no_grad()
def recovery(loop: Loop, s: Stream, mode: str, edges: Edges, base: torch.Tensor) -> dict[str, Any]:
    """Every 2 s the memory is replaced by that of 5 s before, from another image. How far is the output from the undisturbed one, update by update?"""
    rows = s.inner
    first = np.flatnonzero(s.table["prior"][rows] == 0)
    parts = np.split(np.arange(len(rows)), first[1:])
    length = max(map(len, parts))
    grid = np.full((-(-length // BLOCK) * BLOCK, len(parts)), -1)
    for j, v in enumerate(parts):
        grid[: len(v), j] = v
    state, past, out = State.empty(len(parts), s.dev), [], torch.empty_like(base)
    since = np.full(len(rows), -1)
    for t in range(len(grid)):
        on = grid[t] >= 0
        if not on.any():
            break
        wrong = t >= 60 and t % 20 == 10

        def swap(_: int, now: State) -> State:
            old = past[-50].take(torch.as_tensor(np.flatnonzero(on), device=s.dev))  # noqa: B023
            return now.swapped(old, now.valid)

        o, state = unroll(loop, s, np.where(on, rows[np.maximum(grid[t], 0)], -1)[None], state, mode, edges, swap=swap if wrong else None)
        past = [*past[-49:], state]
        out[torch.as_tensor(grid[t][on], device=s.dev)] = o["d"].half()
        since[grid[t][on]] = (t - 10) % 20 if t >= 70 else -1
    space, res = loop.space, {}
    scored = s.table["scored"][rows]
    for k in range(8):
        at = np.flatnonzero((since == k) & scored)
        i = torch.as_tensor(at, device=s.dev)
        a, b = (space.unpack(v[i])[0] for v in (out, base))
        y = s.d.targets["glob"][torch.as_tensor(s.table["image"][rows[at]], device=s.dev)].float()
        every = {"all": np.arange(len(at))}
        res[str(k)] = {"updates": len(at), "median distance, share of the error of the direct prediction": float(((a - b).norm(dim=1) / (space.unpack(s_direct(s, loop, rows[at]))[0] - y).norm(dim=1)).median()),
                       "pairwise": paired(judged(loop, s, rows, out, at, every)["pairwise, all"] - judged(loop, s, rows, base, at, every)["pairwise, all"])}
    return res


def s_direct(s: Stream, loop: Loop, rows: np.ndarray) -> torch.Tensor:
    return torch.cat([s.look(loop.space, rows[k])["direct"] for k in s85._slices(len(rows), 256)])


def _previous_ticks(t: Mapping[str, np.ndarray], rows: np.ndarray, on: np.ndarray) -> np.ndarray:
    """Scored positions whose immediately preceding position is on the same uninterrupted clock."""
    now = on[t["prior"][rows[on]] >= 1]
    if (now == 0).any():
        raise ValueError("the first replay position cannot have history")
    a, b = rows[now], rows[now - 1]
    if not (np.all(t["clock"][a] == t["clock"][b]) and np.all(t["end"][a] - t["end"][b] == TICK)):
        raise ValueError("previous output crosses a clock boundary or a dropped update")
    return now


@torch.no_grad()
def described(loop: Loop, s: Stream, arms: Mapping[str, tuple[Mapping[str, torch.Tensor], str, Edges]], taps: Mapping[str, Any], chosen: str, fixed: Mapping[str, tuple[float, float]],
              known_ages: tuple[np.ndarray, np.ndarray, float] | None) -> tuple[dict[str, Any], dict[str, dict[str, torch.Tensor]]]:
    """All arms on the same updates of the uninterrupted inner recordings, with the simple rule that D chose and with `fixed` shares of the last output (global, spatial)."""
    rows, out, values, report = s.inner, {}, {}, {}
    on = np.flatnonzero(s.table["scored"][rows])
    groups = s.d.groups(rows[on])
    for n, (w, mode, edges) in arms.items():
        restore(loop, w)
        o = play(loop, s, rows, mode, edges)
        out[n] = o["d"].cpu()  # 0.9 GB each
        if "direct" not in out:
            out["direct"] = o["direct"].cpu()
        report[n] = {"gates": gates(s, rows, o, loop, known_ages), "correction, share of the energy of the direct prediction": float(o["keep"].mean())}
        if isinstance(s.d, simple.Nod) and "trained" not in n and (mode == "fusion" or edges.any):
            report[n]["wrong memory"] = recovery(loop, s, mode, edges, o["d"])
        del o
    if chosen != "direct":
        past = history(s.table["prior"][rows], len(taps["global"]))
        near, valid = torch.as_tensor(np.maximum(past, 0), device=s.dev), torch.as_tensor(past >= 0, device=s.dev)
        w = [torch.tensor(taps[k], device=s.dev) for k in ("global", "spatial")]
        d = out["direct"].to(s.dev)
        out[chosen] = torch.cat([torch.cat([mix(d[near[k]][:, :, :1].float(), valid[k], w[0]), mix(d[near[k]][:, :, 1:].float(), valid[k], w[1])], 1).half().cpu() for k in s85._slices(len(rows), 1024)])
        del d
    for n, shares in fixed.items():
        d, prior = out["direct"].to(s.dev).float(), s.table["prior"][rows]
        out[n] = torch.cat([ema(d[:, :1], prior, shares[0]), ema(d[:, 1:], prior, shares[1])], 1).half().cpu()
        del d
    # Match D's carried() on every eligible tick. The preceding output
    # can be unlabelled. Both predictions are scored against the current target.
    now = _previous_ticks(s.table, rows, on) if isinstance(s.d, simple.Nod) else np.empty(0, dtype=int)
    if len(now):
        bins = {f"{g}, with previous tick": idx for g, idx in s.d.groups(rows[now]).items() if len(idx)}
    for n, d in out.items():
        d = d.to(s.dev)
        values[n] = judged(loop, s, rows, d, on, groups) | {f"{k}, shuffled EEG": v for k, v in shuffled(loop, s, rows, d, groups, on).items()}
        if len(now) and ", trained," not in n:
            values[n] |= judged(loop, s, rows, d, now, bins)
            values[f"{n}, held one tick"] = judged(loop, s, rows, d, now - 1, bins, now)
        del d
    if isinstance(s.d, simple.Nod):
        pair = pairs_of(s, rows)
        late = pair["810 ms"]
        every = {"810 ms": np.arange(len(late))} | {f"810 ms, {p}": np.flatnonzero(s.table["person"][rows[late]] == i) for i, p in enumerate(s.d.s.people)}
        for n, d in out.items():
            d = d.to(s.dev)
            values[n] |= judged(loop, s, rows, d, late, every)
            for k in ("510 ms", "710 ms"):
                values[f"{n}, held from {k}"] = judged(loop, s, rows, d, pair[k], every, late)
    return report, values


def tested(table: Mapping[str, Mapping[str, torch.Tensor]], seed: int) -> dict[str, dict[str, Any]]:
    """`paired` for every entry. Two thousand of them, 0.1 s each, nearly all of it in random numbers, which threads can draw side by side."""
    with ThreadPoolExecutor(16) as pool:
        jobs = {n: {k: pool.submit(paired, v.cpu(), seed) for k, v in d.items()} for n, d in table.items()}
        return {n: {k: j.result() for k, j in d.items()} for n, d in jobs.items()}


def compared(values: Mapping[str, Mapping[str, torch.Tensor]], pairs: Sequence[tuple[str, str]], seed: int) -> dict[str, Any]:
    # paired() tests a zero difference. Raw ID and retrieval have other nulls.
    scores = tested(values, seed)
    for metrics in scores.values():
        for stats in metrics.values():
            stats.pop("p", None)
    return {"scores": scores,
            "differences": tested({f"{a} - {b}": {k: values[a][k] - values[b][k] for k in values[a] if k in values[b]} for a, b in dict.fromkeys(pairs) if a != b and a in values and b in values}, seed)}


@torch.no_grad()
def unseen(loop: Loop, s: Stream, arms: Mapping[str, tuple[Mapping[str, torch.Tensor], str, Edges]], seed: int) -> dict[str, Any]:
    """The inner recordings with a slow drift of the gain, which no training had, and with the disturbances of the training from another seed. Always against the direct prediction from the same EEG."""
    rows, t = s.inner, s.table
    first = {int(k): int(rows[i]) for k, i in zip(*np.unique(t["recording"][rows], return_index=True))}
    spans = {k: np.array([(int(t["end"][rows[t["recording"][rows] == k]].min() - WINDOW) // 5, int(t["end"][rows[t["recording"][rows] == k]].max()) // 5)]) for k in first}
    parts = {k: np.array([(a, min(a + 2000, v[0, 1])) for a in range(v[0, 0], v[0, 1] - WINDOW // 5, 2000)]) for k, v in spans.items()}  # 10 s each, or a whole run would get one draw
    on, res = np.flatnonzero(t["scored"][rows]), {}
    for name, where_, measured, family in (("drift of the gain", spans, np.arange(63), "gain"), ("disturbances of the training", parts, s.disturbed.measured, None)):
        source, cache = Disturbed(lambda k: s.d.recording(first[k])[1], where_, measured, seed + 1000), {}

        def make(k: int, turn: int) -> Any:
            if (k, turn) not in cache:  # noqa: B023
                cache[k, turn] = source.make(k, 1, family)  # noqa: B023
            return cache[k, turn]  # noqa: B023

        groups = dict(s.d.groups(rows[on]))
        if family is None:
            changed = {k: np.append(0, np.cumsum((make(k, 0)[1] | (make(k, 0)[0] != np.clip(s.d.recording(first[k])[1].astype(np.float32), -training.CLIPPED, training.CLIPPED))).any(0))) for k in first}
            hit = np.array([changed[int(k)][e] > changed[int(k)][e - WINDOW // 5] for k, e in zip(t["recording"][rows[on]], t["end"][rows[on]] // 5)])
            groups = {f"{g}, {n}": v[hit[v] == y] for g, v in groups.items() for n, y in (("changed windows", True), ("unchanged windows", False))}
        res[name] = {}
        for n, (w, mode, edges) in arms.items():
            restore(loop, w)
            o = play(loop, s, rows, mode, edges, make=make)
            a, b = (judged(loop, s, rows, o[k], on, groups) for k in ("d", "direct"))
            res[name][n] = {k: paired(a[k] - b[k], seed) for k in a if k.startswith(("pairwise", "switch"))}
    return res


def opened(path: Path) -> dict[str, Any]:
    """A finished file of any training, for the report only: its content is checked, its key is not."""
    if path.with_suffix(".sha256").read_text().split()[0] != sha256_file(path):
        raise ValueError(f"{path} is damaged")
    return torch.load(path, weights_only=True, map_location="cpu")


def stopped(home: Path, seed: int) -> dict[str, dict[str, Any]]:
    """The first training of E on both data sets: E1 and E2 are complete, the control was stopped by hand in its third epoch."""
    out = {"E1": opened(home / f"E1_s{seed}.pt"), "E2": opened(home / f"E2_s{seed}.pt")}
    c = opened(home / f"E2_without_history_s{seed}.latest.pt")
    checks = c["run"]["checks"]
    return out | {"E2 without history": {"best": c["best"]["weights"], "used": next(v for v in checks if v["epoch"] == c["best"]["epoch"]), "checks": checks, "gradients": {"log": c["gradients"]["log"]},
                                         "stopped by hand": {"epoch": c["run"]["epoch"] + 1, "step": c["run"]["step"]}}}


def released() -> None:
    """The CUDA graphs of a finished arm sit in reference cycles and hold 7 GB."""
    gc.collect()
    torch.cuda.empty_cache()


def prepared(lab: s85.Lab, inv: data.Inventory, out: Path, args: Any, seed: int, smoke: bool) -> tuple[dict[str, Stream], dict[str, dict[str, str]], dict[str, Any]]:
    """Both data sets behind their frozen models, what those are, and everything that has trained them. `smoke` leaves nothing but fit recordings."""
    cfg = inv.cfg
    streams, origin = {}, {}
    for name, kind in (("NOD", simple.Nod), ("THINGS", simple.Things)):
        d = kind(lab, inv, out) if name == "NOD" else kind(lab, inv, out, cfg["stream"]["train_phases_ms"])
        model, origin[name] = d.model(lab, out, seed)
        if name == "NOD":
            more, fold, info, views = copies(lab, d, out, seed)
        streams[name] = Stream(name, d, [model, *more] if name == "NOD" else [model], fold if name == "NOD" else np.zeros(len(d.table["end"]), int), inv, args, seed)
        _log(f"{name}: {len(streams[name].fit)} fit updates on all clocks, {len(streams[name].inner)} inner ones, classes {streams[name].classes}")
    if smoke:
        for s in streams.values():  # nothing but fit recordings: the last one of every person is the validation
            t = s.table
            last = [t["recording"][s.fit[t["person"][s.fit] == i]].max() for i in np.unique(t["person"][s.fit])][:2]
            held = np.isin(t["recording"][s.fit], last)
            s.inner = s.fit[held & np.isin(t["phase"][s.fit], cfg["stream"]["inner_phases_ms"][:1])]
            s.fit, s.d.shown = s.fit[~held], s.d.pool
    parents = lineage(inv, streams["NOD"].d, origin, out, seed, info, views)
    return streams, origin, parents


def recurrent(lab: s85.Lab, inv: data.Inventory, out: Path, args: Any, seed: int, smoke: bool = False, nod_only: bool = False, only: Sequence[str] = (), report_only: bool = False, exploratory: int = 0) -> dict[str, Any]:
    """E1, E2 and E2 without history for one seed. `smoke` runs a few steps on fit recordings only and scores nothing else. `report_only` never trains: a missing training is an error.
    `exploratory` describes the first training, which was stopped, with the weights of that epoch; it never trains either."""
    cfg = inv.cfg
    home = out / "recurrent" / ("smoke_v2_short" if smoke else "nod_only_v2_short" if nod_only else "mixed" if exploratory else "mixed_v2_short")
    wanted = [home / f"{n}_s{seed}.pt" for n in ("E1", *(("E2", "E2_without_history") if not only or "E2" in only else ())) if not exploratory] + [out / "recurrent" / f"N_without_fold_{k}_s{seed}.pt" for k in range(1, FOLDS + 1)]
    if (report_only or exploratory) and (gone := [str(p) for p in wanted if not p.is_file()]):
        raise FileNotFoundError(f"not trained yet: {gone}")
    home.mkdir(parents=True, exist_ok=True)
    streams, origin, parents = prepared(lab, inv, out, args, seed, smoke)
    unit = units(streams, lab.run.model.dino_scale.detach(), seed)
    torch.cuda.empty_cache()  # 16 GB for a moment, a third of it later
    torch.manual_seed(1000 * seed + 87)
    loop = Loop(unit, cfg["model"]).to(lab.run.dev)
    used = streams if not nod_only else {"NOD": streams["NOD"]}
    key = {"parents": parents["digest"], "T": origin["THINGS"]["sha256"], "N": origin["NOD"]["sha256"], "configuration": digest(cfg), "seed": seed, "training regime": [PARTS, NOD_PASSES, FREE, PATIENCE, CONFLICT_AT], "units": digest({k: digest(v.flatten().tolist()) for k, v in unit.state_dict().items()}),
           "code": [sha256_file(Path(f)) for f in (training.__file__, network.__file__)] + [digest(inspect.getsource(f)) for f in (Stream, units, unroll, objective, play, judged, guarded, validate, guarded_against, rank, portions, woven, plan, fixed_chunks, conflict, by_dataset, dropped, train, copies, simple.Things, simple.Nod, simple.scores, simple.reduced)]}  # a change of the report keeps the trainings
    limit, count = (12, 2) if smoke else (0, None)
    one, two = (plan(used, cfg, count or cfg["train"]["epochs"][k], a, seed, limit) for k, a in (("E1", 1), ("E2", 0)))
    _log(f"steps per epoch: E1 {[len(e) for e in one]}, E2 {[len(e) for e in two]}")
    if not smoke and not nod_only:  # stops the run if an epoch is not what it should be
        _log(f"schedule checked: {json.dumps(audit(used, one, two))}")
    begin = {k: v.cpu().clone() for k, v in loop.state_dict().items()}
    if exploratory:
        runs = stopped(home, seed)
    else:
        runs = {"E1": train(home / f"E1_s{seed}", loop, streams, one, cfg, seed, "fusion", GATES, parents, key)}
    arms: dict[str, Any] = {"E1": (runs["E1"]["best"], "fusion", GATES), "E1, untrained": (begin, "fusion", GATES)}
    probes: list[str] = []
    if not exploratory and (not only or "E2" in only):
        start = {k: v.clone() for k, v in loop.state_dict().items()}  # both arms start from E1
        more = key | {"E1": digest({k: digest(v.flatten().tolist()) for k, v in start.items() if k.startswith("reliability")}), "graphs": digest([inspect.getsource(f) for f in (Tick, Graphs)])}
        runs["E2"] = train(home / f"E2_s{seed}", loop, streams, two, cfg, seed, "deterministic", FULL, parents, more)
        restore(loop, {k: v.cpu() for k, v in start.items()})
        released()
        runs["E2 without history"] = train(home / f"E2_without_history_s{seed}", loop, streams, two, cfg, seed, "deterministic", NONE, parents, more, [c["events"] for c in runs["E2"]["checks"][1:]])
        if runs["E2"]["schedule digest"] != runs["E2 without history"]["schedule digest"] or any(runs["E2"]["exposure"]["data"][d]["digest"] != v["digest"] for d, v in runs["E2 without history"]["exposure"]["data"].items()):
            raise ValueError("the two arms of E2 did not see the same updates")
    if "E2" in runs:
        arms |= {"E2": (runs["E2"]["best"], "deterministic", FULL), "E2 without history": (runs["E2 without history"]["best"], "deterministic", NONE)}
        # Both arms after the same number of updates. If the guards rejected every epoch, "E2" is the direct prediction, and only these say what the training did.
        at = exploratory or runs["E2"]["used"]["epoch"] or max(runs["E2"]["checks"][1:], key=lambda c: c["global"])["epoch"]
        weights = {n: opened((home / "epochs" if exploratory else home) / f"{n.replace(' ', '_')}_s{seed}.epoch{at}.pt")["model"] for n in ("E2", "E2 without history")}
        probes = [f"{n}, epoch {at}" for n in weights]
        arms |= {p: (w, "deterministic", e) for p, w, e in zip(probes, weights.values(), (FULL, NONE))}
        arms |= {f"E2, trained, {n}": (weights["E2"], "deterministic", e) for n, e in (("no edge read", GATES), ("no edge read, gates kept", SILENT), ("U does not read U", Edges(u_self=False)), ("U does not read D", Edges(d_to_u=False)), ("D does not read D", Edges(d_self=False)))}
    released()
    report: dict[str, Any] = {"schema": "stage8_7_recurrent_v1", "zero_sealed_access": True, "outer_runs_read": False, "smoke": smoke, "NOD only": nod_only, "seed": seed, "parents": parents, "exploratory": bool(exploratory), "epoch of the matched arms and of the closed edges": int(probes[0].split()[-1]) if probes else None,
                              "training": {n: {k: v for k, v in r.items() if k not in ("best", "best schedule", "key", "random")} for n, r in runs.items()}, "data": {}}
    done = json.loads((out / "history.json").read_text())["data"]
    boot = cfg["given"]["seeds"]["bootstrap"]
    for n, s in streams.items():
        if smoke:  # two recordings per participant go through the same code in a fraction of the time
            who, rec = s.table["person"][s.inner], s.table["recording"][s.inner]
            s.inner = s.inner[np.isin(rec, np.concatenate([np.unique(rec[who == p])[:2] for p in np.unique(who)]))]
        chosen, claims = done[n]["chosen"]["global"], {}
        _log(f"{n}: describes {len(arms)} arms")
        fixed, ages, checked = {}, None, {}
        if n == "NOD":
            cal = np.flatnonzero(s.table["calibration"] & np.isin(s.table["phase"], cfg["stream"]["inner_phases_ms"])) if not smoke else s.inner
            for k in (*runs, *probes):
                restore(loop, arms[k][0])
                o = play(loop, s, cal, *arms[k][1:])
                checked[k] = gates(s, cal, o, loop)
                if k == "E1":
                    on, truth = truth_of(s, cal, o["direct"], loop)
                    ages = (*age_table(s.table["age"][cal[on]], truth), float(truth.mean()))
                    fixed = {"EMA 0.25": (0.25, 0.25), "EMA 0.5": (0.5, 0.5), "E1, its mean share for all": tuple(o["w"][torch.as_tensor(s.table["prior"][cal] > 0, device=s.dev)].mean(0).tolist())}
                del o
        told, values = described(loop, s, arms, done[n]["models"][str(seed)]["five taps"], chosen, fixed, ages)
        base = [*runs, *probes]
        pairs = [(a, b) for a in [*arms, *fixed] for b in dict.fromkeys(("direct", chosen))] + [("E1", k) for k in ("E1, untrained", *fixed)] + [("E2", "E1"), ("E2", "E2 without history"), *([(probes[0], probes[1]), (probes[0], "E1")] if probes else []), *((k, probes[0]) for k in arms if ", trained," in k)]
        if n == "NOD":
            pairs += [(a, f"{a}, held one tick") for a in dict.fromkeys([*base, chosen, "direct"])]
            pairs += [(a, f"direct, held from {k}") for a in [*base, chosen, "direct"] for k in ("510 ms", "710 ms")] + [(a, f"{a}, held from 710 ms") for a in [*base, chosen, "direct"]]
        got = compared(values, pairs, boot)
        got["above shuffled EEG"] = tested({a: {k: v[k] - v[f"{k}, shuffled EEG"] for k in v if f"{k}, shuffled EEG" in v} for a, v in values.items()}, boot)
        end = f"pairwise, {s.d.primary}"
        claims = {k: v[end]["p"] for k, v in got["differences"].items() if end in v and k in [f"{a} - {b}" for a in ("E1", "E2") for b in (chosen, "E2 without history")]}
        report["data"][n] = {"arms": told, "disturbed EEG, minus direct": unseen(loop, s, {k: arms[k] for k in base}, seed) if n == "NOD" else None, "claims, Holm": holm(claims), "updates": int(s.table["scored"][s.inner].sum())} | got
        if n == "NOD":
            report["data"][n] |= {"gates on the calibration runs": checked, "updates of the calibration runs with a target": int(s.table["scored"][cal].sum()), "fixed shares of the last output": fixed}
    if exploratory:
        fixed_, groups_ = fixed_chunks(streams, cfg, seed), Gradients(loop.groups("deterministic")).groups
        report["gradients of both data sets"] = {}
        for f in sorted((home / "epochs").glob(f"E2*_s{seed}.epoch*.pt")):
            restore(loop, opened(f)["model"])
            report["gradients of both data sets"][f.stem] = conflict(loop, streams, fixed_, groups_, "deterministic", NONE if "without" in f.stem else FULL, seed)
        report["known faults of the training"] = ["the scale of artificial noise and artifacts is the RMS of the whole recording, reserved responses and inner intervals included",
                                                  "windows without any changed sample count as disturbed if they lie in a disturbed span",
                                                  "the gradient diagnostics fall on one data set only: NOD for E1, THINGS for both arms of E2",
                                                  "the control was stopped by hand in its third epoch; the arms are compared after two epochs each"]
    report["report_revision"] = "matched_epoch_v3"
    # Diagnostics on saved epochs only. Preserve the checkpoint selected during training.
    report["early_switch_audit"] = {
        n: [{"epoch": c["epoch"], "chosen": c["epoch"] == run["used"]["epoch"],
             "early_switch_delta": c["NOD, switch, early, minus direct"],
             "early_switch_within_1pp": bool(c["NOD, switch, early, minus direct"] <= 0.01)}
            for c in run["checks"]] for n, run in runs.items()
    }
    report["written"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    write_json(home / f"recurrent_s{seed}{'_exploratory' if exploratory else ''}.json", s710._json_safe(report))
    for n, v in report["data"].items():
        _log(f"{n}: " + "; ".join(f"{a} {100 * q['scores'][a][f'pairwise, {streams[n].d.primary}']['mean']:.2f}" for q in (v,) for a in q["scores"] if f"pairwise, {streams[n].d.primary}" in q["scores"][a]))
    return report
