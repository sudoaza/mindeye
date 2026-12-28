"""Stage 8.8, asked for before phase E: how the strength of the ridge changes what the heatmap says, and why the 256-pixel targets differ from the stored ones.

For every strength, resolution and size there are two identification scores: on left-out images of the fit recordings, which may choose, and on the inner images, which only confirm.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import run_stage8_5 as s85
import stage8_7_history as simple
import stage8_8_checks as checks
import torch
import torch.nn.functional as F
from safetensors import safe_open

import mindseye.stage7_10_spatial as spatial
from mindseye.cache import digest, sha256_file
from mindseye.stage7_targets import decompose_dino_patches
from mindseye.stage8_8_geometry import Basis, linear_map, mapped
from mindseye.stage8_8_probes import ALPHAS, folds
from mindseye.stage8_spatial import by_image
from mindseye.stage8_validity import retrieval_scores

SWEPT = ("adapted tokens", "attentive pool, all queries", "attentive pool, first query", "global of the direct model", "tokens after deterministic U", "attentive pool after deterministic U", "attentive pool after diffusion U")
HELD_ROWS = 4096  # windows of every left-out fold that are scored


def strengths(work: Any, name: str, log: Any) -> dict[str, Any]:
    """`fit[source] [strength, resolution, size, fit image]` and `inner[source]` the same with inner images; both unmapped against the 256-pixel gallery. `error` is the share of the target left on left-out folds."""
    s, cfg = work.sets[name], work.cfg
    plan, _ = work.planned
    fit = np.concatenate([b[1] for block in plan[: cfg["features"]["blocks"]] for b in block if b[0] == name])
    inner = s.s.inner[s.s.table["scored"][s.s.inner]]
    kept = Path(f"/tmp/features88_{name}.pt")
    if not kept.is_file():
        torch.save(work.components(s.s, fit, inner), kept)
    x_all, z_all, _ = torch.load(kept, weights_only=True)
    log(f"8.8 strength {name}: features ready")
    dev, image, sizes, res = work.dev, s.s.table["image"][fit], cfg["dimensions"][::-1], cfg["resolutions"]
    ids, at = np.unique(image, return_inverse=True)
    row, ids_t, full = torch.as_tensor(at, device=dev), torch.as_tensor(ids, device=dev), work.bank(name, 256).glob
    targets = {str(r): work.bank(name, r).glob[ids_t] for r in res}
    bases = {r: Basis.fit(work.bank(name, r).glob[s.fit]) for r in res}
    maps = {r: linear_map(work.bank(name, r).glob[s.fit], full[s.fit]) for r in res}
    fold, place = folds(image, cfg["features"]["folds"]), s.at(inner)
    primary = {s.d.primary: s.groups(inner)[s.d.primary]}
    group = primary[s.d.primary]
    out: dict[str, Any] = {"strengths": list(ALPHAS), "resolutions": list(res), "sizes": list(sizes), "fit": {}, "inner": {}, "inner mapped": {}, "error": {}}

    def system(x: torch.Tensor, rows: np.ndarray) -> Any:
        pick = torch.as_tensor(rows, device=dev)
        return spatial.build_ridge_system(lambda q: x[pick[q]], {n: (lambda q, t=t: t[row[pick[q]]]) for n, t in targets.items()}, spatial.stimulus_weights(image[rows]), device=dev, per_feature_scale=False)

    def cut(r: int, g: torch.Tensor, k: int) -> torch.Tensor:
        return g if k == 768 else bases[r].decode(bases[r].encode(g, k))

    weight = torch.as_tensor(spatial.stimulus_weights(image), device=dev, dtype=torch.float64)
    for source in x_all:
        x, z = x_all[source].to(dev).float(), z_all[source][torch.as_tensor(group)].to(dev).float()
        ks = sizes if source in SWEPT else (768,)
        shape = (len(ALPHAS), len(res), len(ks))
        chosen, error = torch.full((*shape, len(ids)), torch.nan), torch.zeros(len(ALPHAS), len(res), 2, dtype=torch.float64)
        for f in range(cfg["features"]["folds"]):
            rows = np.flatnonzero(fold == f)
            fitted, left = system(x, np.flatnonzero(fold != f)), torch.as_tensor(rows, device=dev)
            some = torch.as_tensor(np.sort(np.random.default_rng([cfg["seed"], 88, f]).permutation(rows)[:HELD_ROWS]), device=dev)
            here = row[left].unique()
            where = torch.searchsorted(here, row[some])
            for i, a in enumerate(ALPHAS):
                for j, r in enumerate(res):
                    probe, y = spatial.solve_ridge(fitted, str(r), a), targets[str(r)][row[left]]
                    error[i, j] += torch.stack([((probe(x[left]) - y).square().sum(1).double() * weight[left]).sum(), (y.square().sum(1).double() * weight[left]).sum()]).cpu()
                    g = probe(x[some])
                    for k, n in enumerate(ks):
                        v = by_image(retrieval_scores(cut(r, g, n), full[ids_t[here]], where)["pairwise"], where, len(here))
                        chosen[i, j, k, here.cpu()] = v.float().cpu()
        whole = system(x, np.arange(len(x)))
        scores = {m: torch.full((*shape, len(s.shown)), torch.nan) for m in ("inner", "inner mapped")}
        for i, a in enumerate(ALPHAS):
            for j, r in enumerate(res):
                g = spatial.solve_ridge(whole, str(r), a)(z)
                for k, n in enumerate(ks):
                    p = cut(r, g, n)
                    v = {m: retrieval_scores(q, full[s.shown], place[torch.as_tensor(group, device=dev)])["pairwise"] for m, q in (("inner", p), ("inner mapped", mapped(p, maps[r])))}
                    for m, q in simple.reduced(s.d, v, inner[group], {"": np.arange(len(group))}).items():
                        scores[m.removesuffix(", ")][i, j, k] = q[s.shown].float().cpu()
        out["fit"][source], out["error"][source] = chosen, error[..., 0] / error[..., 1]
        out |= {m: out[m] | {source: v} for m, v in scores.items()}
        torch.save(out, work.out / f"strength_{name}.pt")
        best = lambda v: int(v.argmax())  # noqa: E731
        m, q = int(out["error"][source][:, 0].argmin()), best(chosen[:, 0, 0].nanmean(1))
        log(f"8.8 strength {name}, {source}, 256 pixels: by error {ALPHAS[m]:g} -> {100 * float(scores['inner'][m, 0, 0].nanmean()):.2f}; by identification of left-out fit images {ALPHAS[q]:g} -> {100 * float(scores['inner'][q, 0, 0].nanmean()):.2f}")
        del x, z, fitted, whole
        torch.cuda.empty_cache()
    return {"windows": [len(fit), len(inner)], "file": f"strength_{name}.pt"}


def difference(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    """Of centered values, one row per image."""
    a, b = a.flatten(1).float(), b.flatten(1).float()
    c, d = F.cosine_similarity(a, b), (a - b).square().mean(1).sqrt()
    return {"largest": float((a - b).abs().max()), "RMS": float((a - b).square().mean().sqrt()), "RMS as a share of the target": float((a - b).square().mean().sqrt() / b.square().mean().sqrt()), "median RMS of an image": float(d.median()),
            "smallest cosine": float(c.min()), "median cosine": float(c.median()), "images below 0.9999": int((c < 0.9999).sum()), "images": len(c)}


def mismatch(work: Any) -> dict[str, Any]:
    """Files, pixels, precision and attention kernel, before and after the parts are separated, and what it changes for identification."""
    lab, s, dev = work.lab, work.sets["THINGS"], work.dev
    rae, mean = lab.run.image.rae, lab.run.position_mean
    stored = s.d.targets["glob"].to(dev) + lab.global_mean
    b = work.bank("THINGS", 256)
    new = b.glob + (b.mean.mean(0) - mean.mean(0)).float()
    out: dict[str, Any] = {"encoder": {"dtype": str(rae.dtype), "expected sha256": rae.weights_sha256, "GPU": torch.cuda.get_device_name(), "torch": torch.__version__}, "all images": difference(new, stored)}
    apart = (new - stored).square().mean(1).sqrt()
    out["RMS of an image, quantiles 0, .5, .9, .99, .999, 1"] = [float(apart.quantile(q)) for q in (0, 0.5, 0.9, 0.99, 0.999, 1)]
    worst = apart.argsort(descending=True)[:16].tolist()
    out["worst images"] = {s.names[k]: float(apart[k]) for k in worst}

    bank, root = lab.selection_bank, next((lab.dir / "bank").glob("selection_*"))
    names = [f"stim-train{int(i) + 1:05d}" for i in bank.ids.cpu()]
    files = sorted(root.glob("*.safetensors"))
    hashes = [hashlib.sha256(Path(s.paths[n]).read_bytes()).hexdigest() for n in names]
    out["image files the same"] = [safe_open(str(f), "pt").metadata()["images"] == digest(hashes[k * 1024 : (k + 1) * 1024]) for k, f in enumerate(files)]
    rgb = s.images(names)
    pixels = ((rgb * 255).round().to(torch.uint8).int() - bank.rgb.int()).abs()
    out["pixels, 0 to 255"] = {"largest difference": int(pixels.max()), "share changed": float((pixels > 0).float().mean())}

    def encoded(v: torch.Tensor) -> torch.Tensor:
        return torch.cat([work.encoder(p.to(dev)) for p in v.split(32)])

    pick = [s.names.index(n) for n in names[:240]] + worst
    v = s.images([s.names[k] for k in pick])
    at = torch.tensor(pick, device=dev)
    now = encoded(v)
    g, f = decompose_dino_patches(now, mean)
    out["now against stored"], out["now against the 8.8 bank"] = difference(g, stored[at]), difference(g, new[at])
    kept = mean[None] + bank.glob[:240, None].float() + bank.field[:240].float()
    out["patches before the parts are separated, now against stored"] = difference(now[:240] - mean, kept - mean)
    out["field after the parts are separated, now against stored"] = difference(f[:240], bank.field[:240].float())
    from torch.nn.attention import SDPBackend, sdpa_kernel

    variants = {}
    for name, kind in (("math kernel", SDPBackend.MATH), ("memory-efficient kernel", SDPBackend.EFFICIENT_ATTENTION)):
        with sdpa_kernel(kind):
            variants[name] = decompose_dino_patches(encoded(v), mean)[0]
    with torch.autocast(dev.type, dtype=torch.bfloat16):
        variants["under bf16 autocast"] = decompose_dino_patches(encoded(v), mean)[0]
    tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    out["encoder"]["TF32"] = tf32
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = not tf32[0], not tf32[1]
    variants["TF32 switched"] = decompose_dino_patches(encoded(v), mean)[0]
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
    out["variants"] = {n: {"against now": difference(q, g), "against stored": difference(q, stored[at])} for n, q in variants.items()}

    saved = torch.load(work.out.parent / "main" / "predicted_things.pt", weights_only=True)
    rows = saved["rows"].numpy()
    near = s.groups(rows)[s.d.primary]
    p, place = saved["given"][256][0][torch.as_tensor(near)].to(dev).float(), s.at(rows[near])
    old = stored - stored[s.fit].mean(0)
    a, c = (by_image(retrieval_scores(p, q[s.shown], place)["pairwise"], place, len(s.shown)) for q in (b.glob, old))
    out["identification of the EEG prediction"] = {"new gallery": float(a.nanmean()), "stored gallery": float(c.nanmean()), "largest change of an image": float((a - c).abs().nan_to_num().max())}
    truth = retrieval_scores(b.glob[s.shown], old[s.shown], torch.arange(len(s.shown), device=dev))
    out["true new target among the stored ones"] = {"top1": float(truth["top1"].mean()), "pairwise": float(truth["pairwise"].mean())}
    out["checkpoint files"] = {f.name: sha256_file(f) for f in sorted(Path("/workspace/hf_cache").glob("**/models--nyu-visionx--RAE-dinov2-wReg-base-ViTXL-n08/snapshots/*/*.safetensors"))}
    return out


def run(work: Any, log: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"mismatch": mismatch(work)} if "THINGS" in work.chosen else {}
    log(f"8.8 mismatch: {out.get('mismatch')}")
    if "NOD" in work.chosen:
        out["true targets"] = {"NOD": checks.visual(work, "NOD", json.loads((work.out.parent / "main" / "C.json").read_text())["sets"]["NOD"])}
    return out | {"sets": {n: strengths(work, n, log) for n in sorted(work.chosen)}}  # NOD first
