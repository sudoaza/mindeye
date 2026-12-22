#!/usr/bin/env python3
"""Stage 7.12 — training data recovery: source inventory (A), retention policies (B).

    python scripts/run_stage7_12.py --phases inventory
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

import run_stage7_10 as s710  # sets thread limits and sys.path before torch is used
import run_stage7_11 as s711
import numpy as np

from mindseye.cache import digest, write_json
from mindseye.stage7_12_retention import (
    EVAL_ROLES,
    POLICIES,
    ROLE,
    TRAINABLE,
    Events,
    combine_reports,
    policy_report,
    retained,
)

W = s710.W


def _log(msg: str) -> None:
    print(f"[Stage7.12 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 7.12A/B inventory: metadata only
# ---------------------------------------------------------------------------


def image_roles(canon: Mapping[str, Any]) -> dict[str, str]:
    sealed = {i for ids in s710._collect_sealed_id_sets(W).values() for i in ids}
    roles = {i: "train_fit" for i in canon["train_fit_ids"]}
    roles |= {i: "dev_select" for i in canon["dev_select_ids"]} | {i: "dev_calib" for i in canon["dev_calib_ids"]}
    roles |= {i: "sealed" if i in sealed else "dev_eval_unsealed" for i in canon["dev_eval_ids"]}
    if not sealed or sealed - {i for i, r in roles.items() if r == "sealed"}:
        raise ValueError("sealed images must all lie inside dev_eval")
    return roles


def load_events(meta: Mapping[str, Any], roles: Mapping[str, str], images: dict[str, int]) -> tuple[Events, list[dict[str, Any]]]:
    """Sorted presentations of one subject and their manifest rows. `images` is extended in place."""
    rows = s711.manifest_rows(meta)
    rows.sort(key=lambda r: (r["session_id"], str(r["run_id"]), r["onset_sample"]))
    recs = {k: i for i, k in enumerate(sorted({(r["session_id"], str(r["run_id"])) for r in rows}))}
    rates, durations = {float(r["sfreq"]) for r in rows}, [round(r["duration_s"] * r["sfreq"]) for r in rows]
    if len(rates) != 1 or any(r["official_split"] != "train" for r in rows):
        raise ValueError(f"unexpected sampling rates {rates} or official test rows")
    return Events(
        rec=np.array([recs[r["session_id"], str(r["run_id"])] for r in rows]),
        onset=np.array([r["onset_sample"] for r in rows]),
        role=np.array([ROLE["catch" if r["image_id"] is None else roles.get(r["image_id"], "unused")] for r in rows]),
        image=np.array([-1 if r["image_id"] is None else images.setdefault(r["image_id"], len(images)) for r in rows]),
        n_samples=np.array([r["n_samples"] for r in rows]), sfreq=rates.pop(), duration=int(np.median(durations)),
    ), rows


def inventory(args: Any) -> None:
    canon = s710.reconstruct_canonical_stage71_splits(args.sub01_s5_neuro_cache_json, split_seed=args.split_seed)
    roles = image_roles(canon)
    subjects = list(s710.STAGE7_1_TRAIN_SUBJECTS)
    images: dict[str, int] = {}
    per: dict[str, dict[str, Any]] = {n: {} for n in ("P0", *(f"{p}{x}" for p in POLICIES for x in ("", "+unused")))}
    union = {n: np.zeros(20000, np.int64) for n in per}
    source: dict[str, Any] = {}
    for s in subjects:
        t0 = time.time()
        meta = json.loads((args.neuro_cache_dir / f"{s}{args.cache_tag}.json").read_text())
        ev, rows = load_events(meta, roles, images)
        reserved = np.isin(ev.role, [ROLE[r] for r in EVAL_ROLES])
        if {rows[i]["image_id"] for i in np.flatnonzero(reserved)} - set(meta["complete_reserved_image_ids"]):
            raise ValueError(f"{s}: reserved roles differ from the cached reserved set")
        cached = {(tuple(map(str, r["recording_id"][2:])), int(r["onset_sample"])) for r in meta["train_rows"]}
        used = np.array([((r["session_id"], str(r["run_id"])), int(r["onset_sample"])) in cached for r in rows])
        if used.sum() != len(cached):
            raise ValueError(f"{s}: cached rows are missing from the manifest")
        variants = {"P0": (POLICIES["P1"], used)}
        for n, p in POLICIES.items():
            variants[n] = (p, retained(ev, p, trainable=("train_fit",)))
            variants[f"{n}+unused"] = (p, retained(ev, p))
        for n, (p, keep) in variants.items():
            per[n][s] = policy_report(ev, keep, p, 20000)
            union[n] += np.bincount(ev.image[keep], minlength=20000)
        soa = np.concatenate([np.diff(ev.onset[r]) for r in ev.recordings()])
        by_image = [np.unique(ev.rec[ev.image == i]) for i in np.unique(ev.image[ev.image >= 0])[:2000]]
        paths = sorted({r["recording_path"] for r in rows})
        source[s] = {
            "recordings": len(paths), "sfreq": ev.sfreq, "stimulus_duration_ms_counts": dict(Counter(str(round(1000 * r["duration_s"])) for r in rows)),
            "presentations": len(ev), "by_role": {r: int((ev.role == c).sum()) for r, c in ROLE.items()},
            "source_files_present": sum(Path(p).is_file() for p in paths), "example_path": paths[0],
            "soa_ms_counts": {str(k): int(v) for k, v in zip(*np.unique(soa[soa < 260], return_counts=True))},
            "soa_ms_above_260": int((soa >= 260).sum()),
            "recordings_per_image_mean": float(np.mean([len(r) for r in by_image])),
            "P0_kept_but_not_P1": int((used & ~variants["P1"][1]).sum()), "P1_kept_but_not_P0": int((variants["P1"][1] & ~used).sum()),
        }
        _log(f"{s}: {len(ev)} presentations, files {source[s]['source_files_present']}/{len(paths)}, {time.time() - t0:.1f}s")
    base = sum(r["trials"] for r in per["P0"].values())
    table = {n: combine_reports(per[n], union[n], base) for n in per}
    for n, t in table.items():
        _log(f"{n}: trials={t['trials']} x{t['multiplier_vs_P0']:.2f} stimuli={t['unique_stimuli']} shared={t['windows_sharing_samples']}")
    write_json(args.out_dir / "retention.json", {
        "schema": "stage7_12_retention_v1", "zero_sealed_access": True, "role_counts": {
            r: sum(v == r for v in roles.values()) for r in (*TRAINABLE[:1], *EVAL_ROLES)
        } | {"unused": len(images) - len(roles.keys() & images.keys())},
        "roles_digest": digest(sorted(roles.items())), "source": source, "policies": table,
        "definitions": {n: vars(p) for n, p in POLICIES.items()},
    })


def main() -> None:
    args = s710.parse_args(PHASES, W / "stage7_12", Path("/tmp/stage7_12"), __doc__)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.scratch.mkdir(parents=True, exist_ok=True)
    for name in args.phases:
        PHASES[name](args)


PHASES = {"inventory": inventory}

if __name__ == "__main__":
    main()
