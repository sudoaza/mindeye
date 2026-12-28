#!/usr/bin/env python3
"""Stage 8.8 — resolution by dimension, from the saved scores of phase C. Runs on the CPU and trains nothing.

    python scripts/stage8_8_report.py --run /workspace/things-eeg2/stage8_8/main

Everything is identification among the original 256-pixel targets. "mapped" passes the fit-only linear map into that space, "unmapped" does not.
The baseline of every difference is the prediction of the 256-pixel target in all 768 dimensions without any map, also for the mapped scores.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping

import torch

ROOT = Path(__file__).resolve().parents[1]
RESOLUTIONS, DIMENSIONS = (256, 128, 64, 32, 16), (768, 512, 384, 256, 128, 64, 32)
KINDS = {"mapped": "R256 {m}", "unmapped": "R256, unmapped {m}"}
PRIMARY = {"THINGS": "nearest", "NOD": "late"}


def cell(source: str, r: int, k: int, order: str) -> str:
    return f"{source}, {r}" if k == 768 else f"{source}, {r}, {k} by {order}"


def halves(values: Mapping[str, Mapping[str, torch.Tensor]], source: str, order: str, key: str, base: torch.Tensor) -> dict[str, Any]:
    """The best cell chosen on one half of the images and scored on the other, both ways. Not a confirmation on new data."""
    from mindseye.stage8_spatial import bootstrap, hashed_order

    seen = torch.nonzero(torch.isfinite(base))[:, 0].tolist()
    order_ = hashed_order(seen, "88half/")
    parts, out = (torch.tensor(order_[::2]), torch.tensor(order_[1::2])), {}
    for n, (a, b) in enumerate((parts, parts[::-1])):
        gain = {(r, k): values[cell(source, r, k, order)][key] - base for r in RESOLUTIONS for k in DIMENSIONS}
        best = max(gain, key=lambda c: float(gain[c][a].nanmean()))
        out[f"half {n + 1}"] = {"chosen": f"{best[0]} pixels, {best[1]}", "on the half that chose": float(gain[best][a].nanmean()), "on the other half": bootstrap(gain[best][b])}
    return out


def tables(values: Mapping[str, Mapping[str, torch.Tensor]], group: str) -> dict[str, Any]:
    from mindseye.stage8_spatial import bootstrap

    out: dict[str, Any] = {}
    for source in [n.removesuffix(", 256, 32 by variance") for n in values if n.endswith(", 256, 32 by variance")]:
        out[source] = {}
        for measure in ("pairwise", "top10"):
            base = values[f"{source}, 256"][f"{KINDS['unmapped'].format(m=measure)}, {group}"]
            for kind, name in KINDS.items():
                key = f"{name.format(m=measure)}, {group}"
                for order in ("variance", "predictability"):
                    grid = {str(r): {str(k): {"score": bootstrap(v := values[cell(source, r, k, order)][key]), "minus untouched 256": bootstrap(v - base)} for k in DIMENSIONS} for r in RESOLUTIONS}
                    out[source][f"{measure}, {kind}, by {order}"] = {"cells": grid} | ({"halves": halves(values, source, order, key, base)} if measure == "pairwise" else {})
    return out


def shown(name: str, t: Mapping[str, Any]) -> str:
    lines = [f"\n**{name}** (points against untouched R256 in brackets)\n", "| Resolution | " + " | ".join(map(str, DIMENSIONS)) + " |", "|---" * (len(DIMENSIONS) + 1) + "|"]
    for r in RESOLUTIONS:
        lines.append(f"| R{r} | " + " | ".join(f"{100 * (c := t['cells'][str(r)][str(k)])['score']['mean']:.2f} ({100 * c['minus untouched 256']['mean']:+.2f})" for k in DIMENSIONS) + " |")
    return "\n".join(lines)


def strength(path: Path) -> dict[str, Any]:
    """What the choice of the ridge strength does. Left-out fit images choose, inner images only confirm; scores are unmapped against the untouched 256-pixel gallery."""
    from mindseye.stage8_spatial import bootstrap

    d = torch.load(path, weights_only=True)
    a, res, out = d["strengths"], d["resolutions"], {}
    size = lambda s, k: 0 if d["fit"][s].shape[2] == 1 else d["sizes"].index(k)  # noqa: E731
    ends = (0, len(a) - 1)
    common: dict[str, int] = {}
    for s, fit in d["fit"].items():
        inner, curve = d["inner"][s].double(), fit.double().nanmean(3)
        by_error, by_id = d["error"][s].argmin(0), curve[:, :, 0].argmax(0)
        common[s] = c = int(by_id[res.index(256)])
        q: dict[str, Any] = {"by resolution": {str(r): {
            "by error": {"strength": a[(e := int(by_error[j]))], "at the edge": e in ends, "score": bootstrap(inner[e, j, 0])},
            "by identification": {"strength": a[(i := int(by_id[j]))], "at the edge": i in ends, "score": bootstrap(inner[i, j, 0])},
            "identification - error": bootstrap(inner[i, j, 0] - inner[e, j, 0]),
            "one strength for all, minus 256": {f"{v:g}": bootstrap(inner[n, j, 0] - inner[n, 0, 0]) for n, v in enumerate(a)},
            "curves": {"error of left-out images": d["error"][s][:, j].tolist(), "identification of left-out images": curve[:, j, 0].tolist(), "identification of inner images": inner[:, j, 0].nanmean(1).tolist()}} for j, r in enumerate(res)}}
        if fit.shape[2] > 1:
            base, k384 = inner[c, 0, 0], size(s, 384)
            q["heatmap"] = {"strength": a[c], "cells": {str(r): {str(k): {"score": bootstrap(inner[c, j, n]), "mapped": bootstrap(d["inner mapped"][s][c, j, n].double()), "minus untouched 256": bootstrap(inner[c, j, n] - base), "on left-out fit images": float(curve[c, j, n])} for n, k in enumerate(d["sizes"])} for j, r in enumerate(res)}}
            q["384 - 768 at 256 pixels, every strength"] = {f"{v:g}": bootstrap(inner[n, 0, k384] - inner[n, 0, 0]) for n, v in enumerate(a)}
            j, n = divmod(int(curve[c].argmax()), len(d["sizes"]))
            q["chosen on fit images"] = {"resolution": res[j], "size": d["sizes"][n], "gain on fit images": float(curve[c, j, n] - curve[c, 0, 0]), "gain on inner images": bootstrap(inner[c, j, n] - base)}
        out[s] = q
    score = lambda s, k=768: d["inner"][s][common[s], 0, size(s, k)].double()  # noqa: E731
    pairs = [(f"{w} after {u} U", o) for w, o in (("attentive pool", "attentive pool, all queries"), ("tokens", "adapted tokens")) for u in ("deterministic", "diffusion")] + [("attentive pool, all queries", "adapted tokens"), ("attentive pool, first query", "adapted tokens")]
    return {"sources": out, "between sources, each with its own strength": {f"{x} - {y}": bootstrap(score(x) - score(y)) for x, y in pairs}}


def pictures(root: Path, sets: Mapping[str, Any], checks: Mapping[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shown = ("adapted tokens", "attentive pool, all queries", "attentive pool after deterministic U")
    fig, axes = plt.subplots(3, 3, figsize=(17, 11), constrained_layout=True)
    for row, name in zip(axes, sets):
        for ax, s in zip(row, shown):
            q = sets[name]["sources"][s]["heatmap"]
            gap = torch.tensor([[100 * q["cells"][str(r)][str(k)]["minus untouched 256"]["mean"] for k in DIMENSIONS] for r in RESOLUTIONS])
            grid(ax, gap, [[f"{100 * q['cells'][str(r)][str(k)]['score']['mean']:.1f}" for k in DIMENSIONS] for r in RESOLUTIONS], "RdBu", -3, 3, f"{name}, {s}\nEEG identification in R256, %, color: against R256/768")
    ceiling = checks["ceiling of every cell"]["resolutions"]
    for ax, end in zip(axes[2], (" alone", " and 4x4")):
        v = torch.tensor([[100 * ceiling[str(r)][f"global in {k} dimensions{end}"]["DiT and RAE: ConvNeXt pairwise"]["mean"] for k in DIMENSIONS] for r in RESOLUTIONS])
        grid(ax, v, [[f"{x:.1f}" for x in w] for w in v.tolist()], "viridis", 50, 100, f"THINGS, image ceiling: exact global{end}, %")
    for name in sets:
        for s, style in zip(shown, ("-", "--", ":")):
            c = sets[name]["sources"][s]["by resolution"]["256"]["curves"]
            axes[2, 2].semilogx([1e-3 * 10**n for n in range(len(c["error of left-out images"]))], [100 * x for x in c["identification of inner images"]], style, color="C0" if name == "THINGS" else "C1", label=f"{name}, {s}")
    axes[2, 2].set(title="Identification of inner images by ridge strength, R256/768", xlabel="relative strength", ylabel="%")
    axes[2, 2].legend(fontsize=7)
    fig.savefig(root / "heatmaps.png", dpi=110)


def grid(ax: Any, color: torch.Tensor, text: list[list[str]], cmap: str, low: float, high: float, title: str) -> None:
    ax.imshow(color.numpy(), cmap=cmap, vmin=low, vmax=high, aspect="auto")
    for i, line in enumerate(text):
        for j, v in enumerate(line):
            ax.text(j, i, v, ha="center", va="center", fontsize=9)
    ax.set_xticks(range(len(DIMENSIONS)), DIMENSIONS)
    ax.set_yticks(range(len(RESOLUTIONS)), [f"R{r}" for r in RESOLUTIONS])
    ax.set_title(title, fontsize=9)


def main() -> None:
    from mindseye.cache import write_json

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--checks", type=Path, help="the checks.json with the ceilings; reads the strengths in --run instead of the scores of phase C")
    o = p.parse_args()
    if o.checks:
        sets = {n: strength(f) for n in PRIMARY if (f := o.run / f"strength_{n}.pt").is_file()}
        write_json(o.run / "strength_summary.json", {"schema": "stage8_8_strength_v1", "sets": sets})
        pictures(o.run, sets, json.loads(o.checks.read_text()))
        return
    report: dict[str, Any] = {"schema": "stage8_8_heatmap_v1", "baseline": "256 pixels, 768 dimensions, unmapped", "sets": {}}
    for name, group in PRIMARY.items():
        path = o.run / f"values_{name}.pt"
        if not path.is_file():
            print(f"{name}: no scores yet")
            continue
        report["sets"][name] = tables(torch.load(path, weights_only=True), group)
        for source, ts in report["sets"][name].items():
            for t, v in ts.items():
                if t.startswith("pairwise"):
                    print(shown(f"{name}, {source}, {t}", v))
                    print("halves:", {h: (q["chosen"], round(100 * q["on the half that chose"], 2), [round(100 * q["on the other half"][k], 2) for k in ("mean", "low", "high")]) for h, q in v["halves"].items()})
    write_json(o.run / "heatmap.json", report)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    main()
