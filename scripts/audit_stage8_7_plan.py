"""Read-only Stage 8.7 E plan check. Never imports the training runner or loads EEG.

For a running job, use python audit_stage8_7_plan.py /path/to/production.log
The log test only screens counts for the reported 8-lane, 16-tick inventory.

For exact checks, put this module on PYTHONPATH. In a separate dry run after
one, two = ... and before train(...), for full mixed mode only, call

    from audit_stage8_7_plan import audit
    print(audit(used, one, two))
    raise SystemExit(0)

The full check expects six planned E2 epochs before possible early stopping,
two complete NOD passes per mixed epoch and six disjoint groups of whole
THINGS recordings. It checks row membership, lane continuity, distinct
phases, pass coverage and masks. It does not check the actual optimizer,
a training resume, the second arm's executed exposure or subject balancing.
Training files and data are never modified by this helper.
"""
import argparse
import json
import re
from collections import Counter, defaultdict


def require(ok, message):
    if not ok:
        raise ValueError(message)


def screen(path):
    pattern = re.compile(r"steps per epoch:\s*E1\s*(\[[0-9, ]+\])\s*,\s*E2\s*(\[[0-9, ]+\])")
    latest = None
    with open(path, errors="replace") as log:
        for line in log:
            match = pattern.search(line)
            if match:
                latest = tuple(json.loads(x) for x in match.groups())
    require(latest, "No steps per epoch line found. Check the production training log.")
    e1, e2 = latest
    if e2 == [12, 12]:
        return "Smoke only. No production schedule has been verified.", 2
    if any(n > 5000 for n in e1 + e2):
        return f"Full-sized epoch detected. E1 {e1}, E2 {e2}", 1
    # Deliberately broad screen. Only the in-memory check can verify coverage.
    if len(e1) == 4 and len(e2) == 6 and 300 <= e1[0] <= 650 and all(1300 <= n <= 2400 for n in e1[1:] + e2):
        return f"Counts compatible with short plan. E1 {e1}, E2 {e2}. Coverage unverified.", 0
    return f"Unexpected counts. E1 {e1}, E2 {e2}. Inspect the in-memory plan.", 2


def audit(streams, one, two):
    import numpy as np
    require(len(one) == 4 and len(two) == 6, "Expected four E1 and six E2 planned epochs")
    fit, counts, recordings = {}, {}, {}
    for name in ("THINGS", "NOD"):
        s = streams[name]
        t, ids = s.table, s.fit
        fit[name] = np.zeros(len(t["end"]), dtype=bool)
        fit[name][ids] = True
        keys = t["recording"][ids].astype(np.int64) * 100 + t["phase"][ids]
        vals, num = np.unique(keys, return_counts=True)
        counts[name] = dict(zip(vals.tolist(), num.tolist()))
        recordings[name] = set((vals // 100).tolist())
    result = {}
    for arm, epochs in (("E1", one), ("E2", two)):
        used, phases, summary = set(), defaultdict(set), []
        for i, chunks in enumerate(epochs):
            tag = f"{arm} epoch {i+1}"
            warm = arm == "E1" and i == 0
            passes = {"NOD": [], "THINGS": []}
            for c in chunks:
                require(c.data in passes, f"{tag} unknown dataset")
                ps = passes[c.data]
                if c.first:
                    ps.append([])
                require(ps, f"{tag} missing state reset")
                ps[-1].append(c)
            expected = {"NOD": 1 if warm else 2, "THINGS": 0 if warm else 1}
            got = {n: len(p) for n, p in passes.items()}
            require(got == expected, f"{tag} found {got}, expected {expected}")
            recs = Counter()
            size = Counter(c.data for c in chunks)
            for name, ps in passes.items():
                t = streams[name].table
                for p in ps:
                    grid = np.concatenate([c.rows for c in p], axis=0)
                    require(np.all(grid >= -1), f"{tag} invalid padding")
                    active = grid >= 0
                    rows = grid[active]
                    require(len(rows) and rows.max() < len(fit[name]) and fit[name][rows].all(), f"{tag} non-fit rows")
                    require(len(rows) == len(np.unique(rows)), f"{tag} repeated rows in a pass")
                    for c in p:
                        require(np.isfinite(c.weight).all() and (c.weight >= 0).all() and (c.weight[c.rows < 0] == 0).all(), f"{tag} invalid weights")
                    prior = t["prior"][rows]
                    prev = np.vstack((np.full_like(grid[:1], -1), grid[:-1]))[active]
                    valid = prior > 0
                    x, y = rows[valid], prev[valid]
                    require((y >= 0).all() and np.all(x == y+1) and np.all(t["recording"][x] == t["recording"][y])
                            and np.all(t["phase"][x] == t["phase"][y]) and np.all(t["end"][x] - t["end"][y] == 100),
                            f"{tag} bad lane history, gap or reset")
                    keys, num = np.unique(t["recording"][rows].astype(np.int64)*100 + t["phase"][rows], return_counts=True)
                    rs = set((keys // 100).tolist())
                    require(len(rs) == len(keys), f"{tag} more than one phase per recording in a pass")
                    for key, n in zip(keys.tolist(), num.tolist()):
                        require(n == counts[name][key], f"{tag} cut a {name} recording short")
                    if name == "NOD":
                        require(rs == recordings[name], f"{tag} incomplete NOD coverage")
                        for key in keys.tolist():
                            rec, phase = divmod(key, 100)
                            require(phase not in phases[rec], f"{tag} repeated NOD offset for recording {rec}")
                            phases[rec].add(phase)
                    else:
                        require(not used.intersection(rs), f"{tag} reused a THINGS recording")
                        used.update(rs)
                    recs[name] += len(rs)
            summary.append(dict(epoch=i+1, steps=len(chunks), chunks=dict(size), passes=got,
                                recording_visits=dict(recs), nod_step_fraction=round(size["NOD"]/len(chunks), 4)))
        if arm == "E2":
            require(used == recordings["THINGS"], "E2 did not cover all fit THINGS recordings")
        result[arm] = summary
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Screen the last Stage 8.7 E step-count log line. Read-only.")
    p.add_argument("log")
    try:
        msg, code = screen(p.parse_args().log)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    print(msg)
    raise SystemExit(code)
