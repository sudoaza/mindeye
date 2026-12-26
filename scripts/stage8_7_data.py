"""Stage 8.7, phase A — inventory of everything that may be used, before any model is loaded. Imported by `run_stage8_7.py`; CPU only."""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property
from pathlib import Path
from typing import Any, Mapping

import run_stage8_5 as s85  # first: it reads `--smoke` before the other runners are imported
import run_stage7_12 as s712
import run_stage8_0 as s80
import run_stage8_1_nod as nod
import run_stage8_3 as s83
import run_stage8_4 as s84
import numpy as np
import torch
from safetensors.torch import load_file

from mindseye.cache import digest, write_json
from mindseye.stage7_12_retention import EVAL_ROLES, ROLE
from mindseye.stage8_7_stream import KEYS, common, divide, label, lengths, partition, quality, row_digest, ticks, union
from mindseye.stage8_nod import UNCONFIRMED
from mindseye.stage8_spatial import hashed_order, nearest_tick, overlapping, window_union
from mindseye.stage8_stream import WINDOW, Recordings, clean_spans, eval_recordings

RESPONSE = {"things": 500, "nod": 900}
HISTORY = 300  # context before the first window of an inner presentation: three earlier updates
LEAST = (1, 4, 8, 16)  # updates of one state; 4 = the last one has three before it


def _log(msg: str) -> None:
    print(f"[Stage8.7 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Inventory:
    """Roles, presentations and stream intervals of both data sets. Every other phase takes its rows from here."""

    def __init__(self, args: argparse.Namespace, cfg: Mapping[str, Any]) -> None:
        self.args, self.cfg, t = args, cfg, cfg["things"]
        if set(t["subjects"]) & set(t["closed_subjects"]) or set(cfg["nod"]["subjects"]) & set(cfg["nod"]["closed_subjects"]):
            raise PermissionError("a closed participant is in the configuration")
        self.ages, self.names = s85.TIMINGS, list(t["subjects"])

    # -- THINGS -----------------------------------------------------------------

    @cached_property
    def things(self) -> argparse.Namespace:
        roles, folder = s712.image_roles(self.args), self.args.scratch / "causal"

        def read(k: int) -> tuple[Recordings, list[Any], list[int]]:
            name = self.names[k]
            ev, _ = s712.load_events(self.args, name, roles)
            recs, held = np.unique(ev.rec).tolist(), eval_recordings(ev)
            use = [r for r in recs if r not in held]
            signals = {r: load_file(str(folder / f"{name}_{r:02d}.safetensors"))["x"].numpy() for r in use}  # held recordings are not even read
            return Recordings(k, ev, signals), clean_spans(ev, EVAL_ROLES, use, s80.HISTORY_MS), held

        with ThreadPoolExecutor(4) as pool:
            got = list(pool.map(read, range(len(self.names))))
        return argparse.Namespace(data={k: g[0] for k, g in enumerate(got)}, spans={"train": {k: g[1] for k, g in enumerate(got)}}, held={k: g[2] for k, g in enumerate(got)})

    @cached_property
    def inner(self) -> dict[str, np.ndarray]:
        """Identities that Stage 8.4 to 8.6 kept from training, for all participants."""
        kept = np.unique(torch.load(s80.W / "stage8_4/readouts.pt", weights_only=True, map_location="cpu")["selection"]["image"])
        order = hashed_order(kept)
        return {"calibration": np.sort(order[: s85.CALIBRATION]), "selection": np.sort(order[s85.CALIBRATION :])}

    @cached_property
    def rows(self) -> dict[str, dict[str, np.ndarray]]:
        """Presentations with clean windows at all timings, for eight participants. The images are chosen before anything is limited to two."""
        run = self.things
        p, _ = s84.split(run)  # also removes windows that touch a window of a tested image
        every = np.unique(np.concatenate(list(self.inner.values())))
        inner = {k: np.isin(p["image"], v) for k, v in self.inner.items()}
        w, place = window_union(p["onset"], self.ages), p["subject"] * 1000 + p["rec"]
        part = lambda m: ((w[0][m], w[1][m]), place[m])  # noqa: E731
        fit = np.flatnonzero(~np.isin(p["image"], every))
        shared = overlapping(*part(fit), *part(np.flatnonzero(np.isin(p["image"], every))))
        cal, sel = np.flatnonzero(inner["calibration"]), np.flatnonzero(inner["selection"])
        cal = cal[~overlapping(*part(cal), *part(sel))]
        self.lost = {"candidate rows": len(fit), "candidate images": len(np.unique(p["image"][fit])), "rows that share samples with inner windows": int(shared.sum())}
        old = np.isin(p["subject"], (0, 1))
        self.old_images = np.unique(p["image"][fit[~shared & old[fit]]])
        self.unpurged = int((shared & ~old[fit] & np.isin(p["image"][fit], self.old_images)).sum())
        out = {k: {n: p[n][at] for n in (*KEYS, "role")} for k, at in (("fit", fit[~shared]), ("calibration", cal), ("selection", sel))}
        ids = {k: set(v["image"].tolist()) for k, v in out.items()}
        if ids["fit"] & (ids["calibration"] | ids["selection"]) or ids["calibration"] & ids["selection"]:
            raise ValueError("an image is in two roles")
        return out

    def streams(self) -> dict[tuple[int, int], dict[str, Any]]:
        """Intervals of every open recording. An inner presentation takes its own context out of the fit intervals."""
        run, out, every, fit = self.things, {}, np.concatenate(list(self.inner.values())), self.rows["fit"]
        ages = [int(a) for a in self.cfg["things"]["train_ages_ms"]]
        lo, hi = s85.CENTRE - WINDOW - 50 - HISTORY, s85.CENTRE + 50
        for i, d in run.data.items():
            ev = d.events
            for r, signal in d.signals.items():
                at = d.rows[r]
                on, role, image = ev.onset[at], ev.role[at], ev.image[at]
                reserved = on[np.isin(role, [ROLE[k] for k in EVAL_ROLES])]
                mine = on[np.isin(image, every)]
                direct = fit["onset"][(fit["subject"] == i) & (fit["rec"] == r)]  # phase B reads these windows
                trained = [(o + min(ages) - WINDOW - 5, o + max(ages) + 5) for o in direct]
                out[i, r] = {"trained": trained, "signal": signal, "onset": on, "image": image, "parts": divide(signal.shape[1] * 5, s80.HISTORY_MS, [(o, o + RESPONSE["things"]) for o in reserved], [(o + lo, o + hi) for o in mine], trained),
                             "wanted": {"fit": np.isin(role, [ROLE[k] for k in ("train_fit", "unused")]) & ~np.isin(image, every), "inner": np.isin(image, every)}}
        return out

    # -- NOD --------------------------------------------------------------------

    @cached_property
    def nod_runs(self) -> dict[tuple[str, int], dict[str, Any]]:
        """Runs, onsets and the role of every image over both participants. Outer runs are read as a list of names only."""
        c = self.cfg["nod"]
        if {tuple(v) for v in c["excluded"]} != UNCONFIRMED:
            raise ValueError("the excluded NOD runs differ from the verified list")
        role = {r: "fit" for r in c["development_runs"]} | {r: "inner" for r in c["inner_runs"]} | {r: "calibration" for r in c["calibration_runs"]} | {r: "outer" for r in c["outer_runs"]}
        if set(role) & set(c["closed_runs"]):
            raise PermissionError("a closed NOD run has a role")
        shown = {(s, r): nod._presentations(s, r) for s in c["subjects"] for r in sorted(role) if (s, r) not in UNCONFIRMED}
        self.nod_role = partition({k: v[1] for k, v in shown.items()}, role, c["precedence"])
        out = {}
        for (s, r), (onset, images) in shown.items():
            own = np.array([self.nod_role[i] == role[r] for i in images])
            entry = {"role": role[r], "onset": onset, "image": images, "own": own}
            if role[r] != "outer":
                signal = load_file(str(s80.W / f"stage8_1/nod/causal/{s}_{r:02d}.safetensors"))["x"].numpy()
                entry |= {"signal": signal, "parts": divide(signal.shape[1] * 5, s80.HISTORY_MS, [(o, o + RESPONSE["nod"]) for o in onset[~own]], [])["fit"]}
            out[s, r] = entry
        return out


def _count(parts: Any, good: np.ndarray, phase: int) -> tuple[Any, dict[str, int]]:
    t = ticks(parts, good, phase)
    n = lengths(t)
    return t, {"ticks": len(t), "rejected": t.rejected, "with three before": int((t.prior >= 3).sum())} | {f"spans of at least {k}": int((n >= k).sum()) for k in LEAST}


def _add(total: dict[str, int], more: Mapping[str, int]) -> None:
    for k, v in more.items():
        total[k] = total.get(k, 0) + v


def inventory(inv: Inventory, out: Path) -> dict[str, Any]:
    """Counts only. Phase 0 for spans; coverage is the mean of the five inner phases."""
    cfg, rows, phases = inv.cfg, inv.rows, inv.cfg["stream"]["inner_phases_ms"]
    people = lambda v: {inv.names[i]: {"rows": int((v["subject"] == i).sum()), "images": len(np.unique(v["image"][v["subject"] == i]))} for i in range(len(inv.names))}  # noqa: E731
    fit, again = rows["fit"], {}
    for kind, key in (("same participant", fit["subject"] * 10**6 + fit["image"]), ("any participant", fit["image"])):
        n = np.unique(key, return_counts=True)[1]
        again[kind] = {str(k): int((n >= k).sum()) for k in (1, 2, 4)}
    new = np.setdiff1d(fit["image"], inv.old_images)
    things: dict[str, Any] = {
        "rows": {k: {"rows": len(v["image"]), "images": len(np.unique(v["image"])), "digest": row_digest(v), "by participant": people(v)} for k, v in rows.items()}, "lost": inv.lost,
        "pool of Stage 8.6": {"images": len(inv.old_images), "rows": int(np.isin(fit["image"], inv.old_images).sum()), "rows of the six further participants that shared samples with inner windows": inv.unpurged},
        "new images": len(new), "new rows": int(np.isin(fit["image"], new).sum()), "groups with at least": again, "held recordings, not read": {inv.names[k]: v for k, v in inv.things.held.items()}}
    spans: dict[str, dict[str, Any]] = {"fit": {}, "inner": {}}
    streams, leak, seen = inv.streams(), 0, 0
    check = lambda v: {p: quality(v["signal"], p) for p in phases} if "signal" in v else {}  # noqa: E731
    with ThreadPoolExecutor(24) as pool:
        good, good_nod = (dict(zip(d, pool.map(check, d.values()))) for d in (streams, inv.nod_runs))
    for (i, r), s in streams.items():
        leak += common(s["parts"]["fit"], s["parts"]["inner"])
        seen += common(s["parts"]["inner"], union(s["trained"]))
        for role in spans:
            total = spans[role].setdefault(inv.names[i], {})
            for phase in phases:
                t, n = _count(s["parts"][role], good[i, r][phase], phase)
                k = label(t, s["onset"], s["wanted"][role], cfg["things"]["stream_age_ms"], cfg["things"]["stream_tolerance_ms"])
                _add(total, (n if phase == 0 else {}) | {"labelled ticks, all phases": int((k >= 0).sum()), "of these with three before": int(((k >= 0) & (t.prior >= 3)).sum())})
    things |= {"streams": spans, "samples shared by fit and inner intervals": leak, "samples shared by training windows of the direct model and inner intervals": seen}
    table: dict[str, dict[str, Any]] = {}
    for (s, r), e in inv.nod_runs.items():
        total = table.setdefault(s, {}).setdefault(e["role"], {})
        _add(total, {"runs": 1, "presentations": len(e["onset"]), "presentations of an image with a higher role": int((~e["own"]).sum())})
        if e["role"] == "outer":
            continue
        for phase in phases:
            t, n = _count(e["parts"], good_nod[s, r][phase], phase)
            own = e["onset"][e["own"]]
            pair = [nearest_tick(own, t.end, a, cfg["nod"]["pair_tolerance_ms"]) for a in cfg["nod"]["pair_ms"]]
            both = (pair[0] >= 0) & (pair[1] >= 0)
            _add(total, (n if phase == 0 else {}) | {"pairs 510 and 810 ms, all phases": int(both.sum()), "of these with three before 510 ms": int((both & (t.prior[pair[0]] >= 3)).sum())})
    role = np.array(list(inv.nod_role.values()))
    report = {"schema": "stage8_7_inventory_v1", "zero_sealed_access": True, "things": things,
              "nod": {"images by role": {k: int((role == k).sum()) for k in cfg["nod"]["precedence"]}, "participants": table, "digest": digest(sorted(inv.nod_role.items()))}}
    write_json(out / "inventory.json", report)
    _log(f"THINGS fit {things['rows']['fit']['rows']} rows, {things['rows']['fit']['images']} images ({len(new)} new); spans {({k: sum(v[f'spans of at least {LEAST[1]}'] for v in q.values()) for k, q in spans.items()})}")
    _log(f"NOD {report['nod']['images by role']}")
    return report
