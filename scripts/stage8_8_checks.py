"""Stage 8.8, checks asked for in the review of A to D: what every cell of the heatmap keeps of the image, whether 3,072 components hold back the full tokens,
and where the small difference to the stored 256-pixel targets comes from. Reads the scores of phase C; the inner images choose nothing here."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import run_stage8_5 as s85
import torch
import torch.nn.functional as F

from mindseye.stage8_8_geometry import Basis, between, by_predictability, linear_map, mapped
from mindseye.stage8_8_probes import ridge
from mindseye.stage8_spatial import bootstrap

COMPONENTS, BASIS_ROWS = (768, 1536, 3072, 6144, 8192), 16384
TOKENS, POOL = "adapted tokens", "attentive pool, all queries"


def parity(work: Any) -> dict[str, Any]:
    """The same 256 images encoded again: once more the same way, in smaller batches, and in another order."""
    s = work.sets["THINGS"]
    rgb = s.images(s.names[:256]).to(work.dev)
    encoded = lambda x, n: torch.cat([work.encoder(p) for p in x.split(n)]).mean(1)  # noqa: E731
    base, order = encoded(rgb, 64), torch.randperm(256, generator=torch.Generator().manual_seed(0)).to(work.dev)
    centre = base.mean(0)
    out = {}
    for name, got in {"again, same batches": encoded(rgb, 64), "batches of 16": encoded(rgb, 16), "batches of 128": encoded(rgb, 128), "another order": encoded(rgb[order], 64)[order.argsort()]}.items():
        out[name] = {"smallest cosine of the centered global": float(F.cosine_similarity(got - centre, base - centre).min()), "largest difference": float((got - base).abs().max())}
    return out


def visual(work: Any, name: str, found: Any) -> dict[str, Any]:
    """The true targets of the inner images in every cell, against the original 256-pixel gallery: the most that a perfect EEG prediction of that cell could reach."""
    s, full, out = work.sets[name], work.bank(name, 256).glob, {}
    y = full[s.shown]
    for r in work.cfg["resolutions"]:
        g = work.bank(name, r).glob
        m, basis = linear_map(g[s.fit], full[s.fit]), Basis.fit(g[s.fit])
        bases = {"variance": basis} | {f"predictability of {q}": by_predictability(basis, torch.tensor(found["dimensions"][f"{q}, {r}"]["components"]["R2"])) for q in work.cfg["decision_sources"] if f"{q}, {r}" in found["dimensions"]}
        for order, b in bases.items():
            for k in work.cfg["dimensions"]:
                z = b.decode(b.encode(g[s.shown], k))
                out[f"{r}, {k} by {order}"] = {n: between(v, y) | {"R2": float(1 - (v - y).square().sum() / y.square().sum())} for n, v in (("unmapped", z), ("mapped", mapped(z, m)))}
    return out


def width(work: Any, name: str, saved: Any) -> dict[str, Any]:
    """The full tokens in more and fewer components, on the windows of phase C, for the 256-pixel global. The pool is the one scored there."""
    s, c = work.sets[name], work.cfg["features"]
    plan, _ = work.planned
    fit = np.concatenate([b[1] for block in plan[: c["blocks"]] for b in block if b[0] == name])
    inner = s.s.inner[s.s.table["scored"][s.s.inner]]
    some = np.sort(np.random.default_rng([work.cfg["seed"], 88]).permutation(fit)[:BASIS_ROWS])

    def tokens(rows: np.ndarray) -> torch.Tensor:
        return s.s.ask(rows, "tokens", s.s.eeg(rows, None)[0], s.d.person(s.s.models[0], rows))[0].flatten(1)

    raw = torch.cat([tokens(some[k]).half().cpu() for k in s85._slices(len(some), 256)])
    basis = Basis.wide(raw.to(work.dev).float(), COMPONENTS[-1])
    del raw
    torch.cuda.empty_cache()
    kept, total, parts = 0.0, 0.0, {"fit": [], "inner": []}
    for part, rows in (("fit", fit), ("inner", inner)):
        for k in s85._slices(len(rows), 256):
            t = tokens(rows[k])
            z = basis.encode(t, COMPONENTS[-1])
            parts[part].append(z.half())
            if part == "inner":
                kept, total = kept + z.double().square().sum(0), total + float((t.double() - basis.mean).square().sum())
    x, z = (torch.cat(parts[k]).float() for k in ("fit", "inner"))
    del basis
    torch.cuda.empty_cache()
    image, key = s.s.table["image"][fit], f"R256, unmapped pairwise, {s.d.primary}"
    own, pool = work.bank(name, 256).glob, saved[f"{POOL}, 256"][key]
    ids, m = torch.as_tensor(np.unique(image), device=work.dev), linear_map(own[s.fit], own[s.fit])
    scores, out = {}, {"rows of the basis": len(some), "components": {}}
    for k in COMPONENTS:
        probes, _, info = ridge(x[:, :k], {"g": own[ids]}, image, count=c["folds"])
        scores[k] = work.scored(name, 256, inner, probes["g"](z[:, :k]), None, m)[key]
        out["components"][str(k)] = {"share of the variance, inner windows": float(kept[:k].sum()) / total, "ridge": info["g"], "score": bootstrap(scores[k]), "pool - tokens": bootstrap(pool - scores[k])}
    for k in COMPONENTS:
        out["components"][str(k)]["minus 3072"] = bootstrap(scores[k] - scores[3072])
    out["3072 here - phase C"] = bootstrap(scores[3072] - saved[f"{TOKENS}, 256"][key])
    return out


@torch.no_grad()
def run(work: Any, log: Any) -> dict[str, Any]:
    found = json.loads((work.out / "C.json").read_text())["sets"]
    out: dict[str, Any] = {"true targets": {n: visual(work, n, found[n]) for n in work.chosen}, "components of the tokens": {}}
    if "THINGS" in work.chosen:
        out["encoding again"] = parity(work)
        log(f"8.8 checks: {out['encoding again']}")
    for name in work.chosen:
        got = out["components of the tokens"][name] = width(work, name, torch.load(work.out / f"values_{name}.pt", weights_only=True))
        log(f"8.8 checks {name}: " + ", ".join(f"{k}: {100 * v['score']['mean']:.2f} (variance {100 * v['share of the variance, inner windows']:.1f}%, pool {100 * v['pool - tokens']['mean']:+.2f})" for k, v in got["components"].items()))
        torch.cuda.empty_cache()
    if "THINGS" in work.chosen:
        out["ceiling of every cell"] = work.ceiling({r: work.cfg["dimensions"] for r in work.cfg["resolutions"]})
    return out
