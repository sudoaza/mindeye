"""Stage 8.7, phase A — inventory of everything that may be used, before any model is loaded. Imported by `run_stage8_7.py`; CPU only."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property
from pathlib import Path
from typing import Any, Mapping

import run_stage8_5 as s85  # first: it reads `--smoke` before the other runners are imported
import run_stage7_10 as s710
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
from mindseye.stage8_readout import presentation_schedule, timing_schedule
from mindseye.stage8_spatial import hashed_order, nearest_tick, overlapping, window_union
from mindseye.stage8_stream import WINDOW, Recordings, clean_spans, eval_recordings

RESPONSE = {"things": 500, "nod": 900}
HISTORY = 300  # context before the first window of an inner presentation: three earlier updates
LEAST = (1, 4, 8, 16)  # updates of one state; 4 = the last one has three before it


def _log(msg: str) -> None:
    print(f"[Stage8.7 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def share_of(cover: Mapping[int, list[tuple[int, int]]], rec: int, onset: int, ages: Any) -> float:
    """Largest part of a window of this presentation that lies inside `cover`, over all ages."""
    return max(common([(a, a + WINDOW)], cover.get(int(rec), [])) for a in (5 * round((int(onset) + age - WINDOW) / 5) for age in ages)) / WINDOW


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
        self.e86 = {n: p[n][fit[shared & ~old[fit] & np.isin(p["image"][fit], self.old_images)]] for n in KEYS}  # Stage 8.6 trained these although they touch inner windows
        out = {k: {n: p[n][at] for n in (*KEYS, "role")} for k, at in (("fit", fit[~shared]), ("calibration", cal), ("selection", sel))}
        ids = {k: set(v["image"].tolist()) for k, v in out.items()}
        if ids["fit"] & (ids["calibration"] | ids["selection"]) or ids["calibration"] & ids["selection"]:
            raise ValueError("an image is in two roles")
        return out

    @cached_property
    def parent_windows(self) -> dict[tuple[int, int], list[tuple[int, int]]]:
        """Every window that trained C, the parent of all arms, up to the epoch that was kept. Stage 8.4 drew them with a fixed seed, so they can be repeated.

        That stage kept images for selection, but not the samples around them: fit windows could reach into windows of those images."""
        run, folder = self.things, s80.W / "stage8_4"
        report, saved = json.loads((folder / "train.json").read_text()), torch.load(folder / "readouts.pt", weights_only=True, map_location="cpu")["selection"]
        p, kept = s84.split(argparse.Namespace(data={i: run.data[i] for i in (0, 1)}, spans={"train": {i: run.spans["train"][i] for i in (0, 1)}}))
        fit, used = {k: v[~kept] for k, v in p.items()}, report["runs"][s85.PARENT]
        order = presentation_schedule(fit["image"], fit["subject"], report["epochs"], report["batch"], used["seed"])
        same = lambda a, b: sorted(zip(*(np.asarray(a[k]).tolist() for k in KEYS))) == sorted(zip(*(np.asarray(b[k]).tolist() for k in KEYS)))  # noqa: E731
        if len(fit["image"]) != report["fit"]["presentations"] or len(order) != used["steps"] or not same({k: v[kept] for k, v in p.items()}, saved):
            raise ValueError("the training of the parent C cannot be repeated from its seed")
        age = np.array(list(s84.VARIED))[timing_schedule(order.shape, s84.VARIED, used["seed"])]
        stop = len(order) // report["epochs"] * used["used"]["epoch"]
        rows, age, out = order[:stop].ravel(), age[:stop].ravel(), {}
        for i, r, a in {(int(fit["subject"][k]), int(fit["rec"][k]), 5 * round((int(fit["onset"][k]) + int(a) - WINDOW) / 5)) for k, a in zip(rows, age)}:
            out.setdefault((i, r), []).append((a, a + WINDOW))
        return out

    def older(self, i: int) -> dict[str, dict[int, list[tuple[int, int]]]]:
        """Samples of the trials that were available to the trainings before Stage 8, by recording. Their windows start at the onset and last 500 ms."""
        name, out = self.names[i], {}
        train = set(s710.reconstruct_canonical_stage71_splits(self.args.sub01_s5_neuro_cache_json, split_seed=self.args.split_seed)["train_fit_ids"])
        _, info = s712.load_events(self.args, name, s712.image_roles(self.args))
        place = {tuple(map(str, k)): r for r, k in enumerate(info["recordings"])}
        files = {"Stage 6.7 and 7": self.args.neuro_cache_dir / f"{name}{self.args.cache_tag}.json"} | ({"Stage 6.1 and 6.6": Path(self.args.sub01_s5_neuro_cache_json)} if i == 0 else {})
        for stage, file in files.items():
            parts: dict[int, list[tuple[int, int]]] = {}
            for t in json.loads(file.read_text())["train_rows"]:
                if t["image_id"] in train:
                    parts.setdefault(place[tuple(map(str, t["recording_id"][2:]))], []).append((int(t["onset_sample"]), int(t["onset_sample"]) + WINDOW))
            out[stage] = {r: union(v) for r, v in parts.items()}
        return out

    def inherited(self) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Which selection rows of the first two participants share samples with a training window of C, and which with any training before phase B, at any scored timing."""
        rows, seen = self.rows["selection"], self.parent_windows
        mine = np.isin(rows["subject"], (0, 1))
        cover = {k: union(v) for k, v in seen.items()}
        shared = np.array([[common([(a, a + WINDOW)], cover.get((int(i), int(r)), [])) for age in s85.PRIMARY for a in [5 * round((int(o) + age - WINDOW) / 5)]] if m else [0] * len(s85.PRIMARY)
                           for i, r, o, m in zip(rows["subject"], rows["rec"], rows["onset"], mine)])
        touched = (shared > 0).any(1)
        older = {i: self.older(i) for i in (0, 1)}
        ever = touched | np.array([m and any(share_of(c, r, o, s85.PRIMARY) > 0 for c in older[int(i)].values()) for i, r, o, m in zip(rows["subject"], rows["rec"], rows["onset"], mine)])
        images = lambda m: set(rows["image"][m].tolist())  # noqa: E731
        return touched, ever, {"different windows that trained C": sum(map(len, seen.values())), "selection rows of these participants": int(mine.sum()), "of these that share samples": int(touched.sum()),
                         "mean share of a touched window": float(shared[touched].mean() / WINDOW) if touched.any() else 0.0, "images": len(images(mine)), "images with an untouched row": len(images(mine & ~touched)),
                         "rows untouched by every training before phase B": int((mine & ~ever).sum()), "images of these": len(images(mine & ~ever))}

    def ancestors(self) -> dict[str, Any]:
        """Which scored rows of sub-01 and 02 share samples with a trial that was available to a training before Stage 8.

        An upper bound: every cached trial of a training image counts as read. Onsets only; the EEG of held recordings is not read."""
        out: dict[str, Any] = {}
        chosen, roles = self.rows["selection"], s712.image_roles(self.args)
        for i, name in enumerate(self.names[:2]):
            ev, _ = s712.load_events(self.args, name, roles)
            held, mine = np.isin(ev.rec, self.things.held[i]) & (ev.role == ROLE["dev_select"]), chosen["subject"] == i
            groups = {"development images in held recordings": (ev.rec[held], ev.onset[held], ev.image[held], s84.TESTED), "inner selection": (chosen["rec"][mine], chosen["onset"][mine], chosen["image"][mine], s85.PRIMARY)}
            for stage, cover in self.older(i).items():
                for label, (rec, onset, image, ages) in groups.items():
                    share = np.array([share_of(cover, r, o, ages) for r, o in zip(rec, onset)])
                    res = out.setdefault(label, {}).setdefault(name, {"rows": len(rec), "images": len(np.unique(image))})
                    res[stage] = {"rows that share samples": int((share > 0).sum()), "mean share of these": float(share[share > 0].mean()) if (share > 0).any() else 0.0, "images with an untouched row": len(np.unique(image[share == 0])),
                                  "trained seconds in these recordings": int(sum(b - a for r in np.unique(rec) for a, b in cover.get(int(r), [])) // 1000)}
        return out

    def streams(self) -> dict[tuple[int, int], dict[str, Any]]:
        """Intervals of every open recording. A held presentation takes its own context out of the fit intervals; selection comes before calibration."""
        run, out, every, fit, order = self.things, {}, np.concatenate(list(self.inner.values())), self.rows["fit"], ("selection", "calibration")
        ages = [int(a) for a in self.cfg["things"]["train_ages_ms"]]
        lo, hi = s85.CENTRE - WINDOW - 50 - HISTORY, s85.CENTRE + 50
        for i, d in run.data.items():
            ev = d.events
            for r, signal in d.signals.items():
                at = d.rows[r]
                on, role, image = ev.onset[at], ev.role[at], ev.image[at]
                reserved = on[np.isin(role, [ROLE[k] for k in EVAL_ROLES])]
                direct = np.concatenate([v["onset"][(v["subject"] == i) & (v["rec"] == r)] for v in (fit, self.e86)])  # phase B and E86 read these windows
                trained = [(o + min(ages) - WINDOW - 5, o + max(ages) + 5) for o in direct] + self.parent_windows.get((i, r), [])  # and the parent C read these
                out[i, r] = {"trained": trained, "signal": signal, "onset": on, "image": image, "parts": divide(signal.shape[1] * 5, s80.HISTORY_MS, [(o, o + RESPONSE["things"]) for o in reserved], {k: [(o + lo, o + hi) for o in on[np.isin(image, self.inner[k])]] for k in order}, trained),
                             "wanted": {"fit": np.isin(role, [ROLE[k] for k in ("train_fit", "unused")]) & ~np.isin(image, every), **{k: np.isin(image, self.inner[k]) for k in order}}}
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
                entry |= {"signal": signal, "parts": divide(signal.shape[1] * 5, s80.HISTORY_MS, [(o, o + RESPONSE["nod"]) for o in onset[~own]], {})["fit"]}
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
        "pool of Stage 8.6": {"images": len(inv.old_images), "rows": int(np.isin(fit["image"], inv.old_images).sum()), "rows of the six further participants that shared samples with inner windows": len(inv.e86["image"])},
        "new images": len(new), "new rows": int(np.isin(fit["image"], new).sum()), "groups with at least": again, "held recordings, not read": {inv.names[k]: v for k, v in inv.things.held.items()}}
    spans: dict[str, dict[str, Any]] = {"fit": {}, "selection": {}, "calibration": {}}
    streams, leak, seen = inv.streams(), 0, 0
    check = lambda v: {p: quality(v["signal"], p) for p in phases} if "signal" in v else {}  # noqa: E731
    with ThreadPoolExecutor(24) as pool:
        good, good_nod = (dict(zip(d, pool.map(check, d.values()))) for d in (streams, inv.nod_runs))
    for (i, r), s in streams.items():
        leak += sum(common(s["parts"][a], s["parts"][b]) for a, b in (("fit", "selection"), ("fit", "calibration"), ("selection", "calibration")))
        seen += sum(common(s["parts"][k], union(s["trained"])) for k in ("selection", "calibration"))
        for role in spans:
            total = spans[role].setdefault(inv.names[i], {})
            for phase in phases:
                t, n = _count(s["parts"][role], good[i, r][phase], phase)
                k = label(t, s["onset"], s["wanted"][role], cfg["things"]["stream_age_ms"], cfg["things"]["stream_tolerance_ms"])
                _add(total, (n if phase == 0 else {}) | {"labelled ticks, all phases": int((k >= 0).sum()), "of these with three before": int(((k >= 0) & (t.prior >= 3)).sum())})
    things |= {"streams": spans, "samples shared by two roles": leak, "samples shared by training windows of B or C and held intervals": seen, "selection rows that share samples with training windows of the parent C": inv.inherited()[2], "rows that share samples with trainings before Stage 8": inv.ancestors()}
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
