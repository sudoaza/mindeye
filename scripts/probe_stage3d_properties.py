#!/usr/bin/env python3
"""Direct, validation-only sub-01 EEG → source-image property probes. No encoder or decoder."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from importlib.metadata import version
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image
from safetensors import safe_open
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from mindseye.cache import atomic_path, digest, sha256_file
from mindseye.generation.rae_backend import read_stimulus
from mindseye.inference import retrieval as r
from score_ubm_retrieval import align, ids

# Independent published receipts: Stage 2 v2 validation and Stage 3 val_mse inputs_sha256.
VERIFIED = {"manifest": "f51ee38a15f014de07ba256909526b2ac03602d020b7339c2443b09080b1383e",
            "tokens": "12f78c3d8d8895ea9f0708607651000103e279cc6223e3f40dfc5b44be72964d"}
SEED, ALPHA, SIZE, EDGE = 13, 1e5, 256, .05
SCALES = (2, 4, 8)
FAMILIES = {"rgb": 3, "luma": 1, "gradient_xy": 2, "edge_density": 1, "edge_energy": 1, "orientation": 4}
GLOBAL = ("mean_luma", "mean_red", "mean_green", "mean_blue", "contrast_luma", "rgb_variation",
          "mean_chroma", "luma_total_variation", "edge_density", "power_low", "power_mid", "power_high",
          "luma_right_minus_left", "luma_bottom_minus_top")
SHAPES = {**dict.fromkeys(GLOBAL, ()), **{f"{f}_{g}x{g}": (g, g, c)
                                          for g in SCALES for f, c in FAMILIES.items()}}
EPS = 1e-12  # Numerical zero in normalized source-image units; not a detection threshold.


@lru_cache(maxsize=4)
def frequency_masks(h, w):
    radius = np.hypot(np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :])
    return (0 < radius) & (radius <= 1/16), (1/16 < radius) & (radius <= 1/4), radius > 1/4


def image_properties(rgb8):
    """Scalar descriptors and row-major [row, column, channel] block averages."""
    if rgb8.ndim != 3 or rgb8.shape[2] != 3 or rgb8.dtype != np.uint8 or any(n % 8 for n in rgb8.shape[:2]):
        raise ValueError("expected an RGB8 raster divisible by the probe scales")
    rgb = rgb8.astype(np.float64) / 255
    h, w, _ = rgb.shape
    y = rgb @ np.array([.299, .587, .114])
    dx = np.diff(y, axis=1, append=y[:, -1:])
    dy = np.diff(y, axis=0, append=y[-1:, :])
    mag = np.hypot(dx, dy)
    edge = mag >= EDGE
    energy = np.abs(np.fft.fft2(y - y.mean(), norm="forward")) ** 2
    band = [energy[mask].sum() for mask in frequency_masks(h, w)]
    # Unsigned gradient normals (not contour tangents), nearest 0/45/90/135 degrees.
    direction = np.floor(np.arctan2(dy, dx) / (np.pi/4) + .5).astype(int) % 4
    fields = {"rgb": rgb, "luma": y, "gradient_xy": np.stack([dx, dy], axis=-1),
              "edge_density": edge, "edge_energy": mag**2,
              "orientation": (mag * edge)[..., None] * (direction[..., None] == np.arange(4))}
    result = dict(zip(GLOBAL, (
        y.mean(), *rgb.mean((0, 1)), y.std(), np.sqrt(rgb.var((0, 1)).mean()),
        np.ptp(rgb, axis=2).mean(), (.5 * (np.abs(dx) + np.abs(dy))).mean(), edge.mean(), *band,
        y[:, w//2:].mean() - y[:, :w//2].mean(), y[h//2:].mean() - y[:h//2].mean(),
    ), strict=True))
    for g in SCALES:
        for name, field in fields.items():
            result[f"{name}_{g}x{g}"] = field.reshape(g, h//g, g, w//g, -1).mean((1, 3))
    return result


def image_bank(image_dir, image_ids):
    def one(ident):
        image, sha = read_stimulus(image_dir / f"{ident}.JPEG")
        props = image_properties(np.asarray(image.resize((SIZE, SIZE), Image.Resampling.BICUBIC)))
        return np.concatenate([np.ravel(props[key]) for key in SHAPES]), sha

    with ThreadPoolExecutor(4) as pool:
        vectors, shas = zip(*pool.map(one, image_ids), strict=True)
    return np.stack(vectors), digest(sorted(zip(image_ids, shas, strict=True)))


def load_eeg(manifest, tokens):
    def stamp(path):
        s = path.stat()
        return s.st_dev, s.st_ino, s.st_size, s.st_ctime_ns

    paths = {"manifest": manifest, "tokens": tokens}
    before = [stamp(p) for p in paths.values()]
    for key, path in paths.items():
        actual = sha256_file(path)
        if actual != VERIFIED[key]:
            raise ValueError(f"{key} SHA256 mismatch: expected {VERIFIED[key]}, got {actual}")
    frame = pd.read_parquet(manifest, columns=["sample_id", "subject_id", "split", "valid", "global_run_id", "image_id"])
    with safe_open(tokens, framework="pt", device="cpu") as f:
        sample_ids, channels = ids(f, "sample_ids"), ids(f, "channels")
        # align validates all 32 run labels, image disjointness and the complete row identity.
        # Only metadata and whole-file fingerprints cover test; no test tensors/JPEGs are selected.
        aligned, _ = align(frame, sample_ids, frame.image_id.unique().tolist())
        rows = aligned[aligned.split.isin(["train", "val"])].sort_values(["global_run_id", "sample_id"])
        if any(not isinstance(s, str) or not s or Path(s).name != s for s in rows.image_id):
            raise ValueError("invalid image_id path component in manifest")
        src = f.get_slice("tokens")
        if src.get_shape() != [len(sample_ids), len(channels), 2, 768] or src.get_dtype() != "F16":
            raise ValueError("expected original FP16 UBM tokens [sample, channel, 2, 768]")
        po = [channels.index(ch) for ch in r.PARIETO_OCCIPITAL_19]
        x = np.empty((len(rows), len(po) * 2 * 768), dtype=np.float32)
        for i in range(0, len(rows), 32):
            batch = src[rows.index[i:i+32].tolist()][:, po, :, :].reshape(-1, x.shape[1])
            x[i:i+len(batch)] = batch.numpy()
    if before != [stamp(p) for p in paths.values()] or not np.isfinite(x).all():
        raise ValueError("source changed during verification/read, or selected PO19 tokens are nonfinite")
    return rows.reset_index(drop=True), x


@torch.inference_mode()
def ridge_operator(x_train, x_val, device, alpha=ALPHA):
    """W = K_val,train (K_train,train + alpha I)^-1; independent of target dimension."""
    mu = np.asarray(x_train).mean(0, dtype=np.float64)
    sd = np.asarray(x_train).std(0, dtype=np.float64)
    scale = np.where(sd == 0, 1., sd)

    def standardized(x):
        arr = np.asarray(x)
        out = np.empty(arr.shape, dtype=np.float32)
        for i in range(0, len(arr), 256):
            out[i:i+256] = (arr[i:i+256] - mu) / scale
        return torch.from_numpy(out).to(device)

    z = standardized(x_train)
    gram = (z @ z.T).double()
    gram.diagonal().add_(alpha)
    cross = (standardized(x_val) @ z.T).double()
    weights = torch.cholesky_solve(cross.T.contiguous(), torch.linalg.cholesky(gram)).T
    return weights, mu, sd


def random_x(n, mu, sd, split):
    # Same split-specific RNG as retrieval.random_features, without a full CPU FP64 design.
    rng = np.random.default_rng(np.random.SeedSequence([SEED, {"train": 0, "val": 1}[split]]))
    x = np.empty((n, len(mu)), np.float32)
    for i in range(0, n, 32):
        block = x[i:i+32]
        block[:] = rng.standard_normal(block.shape) * sd + mu
    return x


@torch.inference_mode()
def predict_controls(x_train, x_val, bank, train_ids, train_runs, device):
    # No validation targets enter this function. One shared multi-output solve per feature design.
    y = bank[train_ids]
    mu_y = y.mean(0)
    shuf = r.shuffled_targets(train_ids, train_runs, SEED)
    weights, mu_x, sd_x = ridge_operator(x_train, x_val, device)

    def predict(w, target):
        return (w @ torch.as_tensor(target - mu_y, device=device, dtype=torch.float64)).cpu().numpy() + mu_y

    real, shuffled = predict(weights, y), predict(weights, bank[shuf])
    wr, _, _ = ridge_operator(random_x(len(x_train), mu_x, sd_x, "train"),
                              random_x(len(x_val), mu_x, sd_x, "val"), device)
    pred = {"real": real, "shuffled": shuffled, "random": predict(wr, y),
            "train_mean": np.broadcast_to(mu_y, real.shape)}
    if any(not np.isfinite(a).all() for a in pred.values()):
        raise ValueError("nonfinite ridge predictions")
    return pred, mu_y, shuf


class RunScores:
    """Pooled, single-run, and exact whole-run bootstrap statistics from additive moments."""

    def __init__(self, blocks):
        self.runs = np.unique(blocks)
        k = len(self.runs)
        if not 2 <= k <= 4:
            raise ValueError("expected two to four validation run clusters")
        self.groups = [np.flatnonzero(blocks == run) for run in self.runs]
        # Four runs: 256 equiprobable ordered bootstrap draws, just 35 distinct weights.
        draws = np.array([np.bincount(d, minlength=k) for d in product(range(k), repeat=k)])
        unique, inv = np.unique(draws, axis=0, return_inverse=True)
        self.weights = np.vstack([np.ones(k), np.eye(k), unique])
        self.bootstrap = 1 + k + inv
        self.n = self.weights @ np.array([len(g) for g in self.groups])

    def total(self, a):
        return self.weights @ np.stack([a[g].sum(axis=0) for g in self.groups])

    def interval(self, a):
        values = a[self.bootstrap]
        return [_number(v) for v in np.quantile(values, [.025, .975])] if np.isfinite(values).all() else None

    def metrics(self, pred, target, train_mean, layout=False, directions=False):
        p, t = (a.reshape(len(a), -1) for a in (pred, target))
        # A fixed origin stabilizes moments; a constant coordinate cannot acquire a Pearson r.
        a, b = p - p[:1], t - t[:1]
        n = self.n[:, None]
        sp, st, pp, tt = map(self.total, (a, b, a*a, b*b))
        vp, vt = pp - sp*sp/n, tt - st*st/n
        # Discard numerical noise from subtracting moments in a constant bootstrap sample.
        for v, sq in ((vp, pp), (vt, tt)):
            v[v <= n*EPS**2 + 32*np.finfo(float).eps*sq] = 0.
        cov = self.total(a*b) - sp*st/n
        corr = np.clip(_ratio(cov, np.sqrt(vp*vt)), -1, 1)
        valid = np.isfinite(corr).sum(1)
        err = self.total(((p - t)**2).sum(1))
        base = self.total(((t - train_mean.reshape(1, -1))**2).sum(1))
        out = {"pearson_r": _ratio(np.nansum(corr, axis=1), valid),
               "r2": 1 - _ratio(err, vt.sum(1)),
               "nmse": _ratio(err, base, self.n * p.shape[1] * EPS**2)}
        if layout:
            # Inputs already spatially centered per channel. Zero prediction = neutral;
            # a target with no residual spatial structure supplies no layout observation.
            pn, tn = np.linalg.norm(p, axis=1), np.linalg.norm(t, axis=1)
            tol = np.sqrt(p.shape[1]) * EPS
            cos = np.divide((p*t).sum(1), pn*tn, out=np.zeros(len(t)), where=(pn > tol) & (tn > tol))
            out["layout_cos"] = _ratio(self.total(np.clip(cos, -1, 1)), self.total(tn > tol))
        if directions:
            g = target.shape[1]
            for name, axis in (("right_left_agree", 2), ("bottom_top_agree", 1)):
                def contrast(v):
                    first, last = np.split(v, [g//2], axis=axis)
                    return last.mean((1, 2)) - first.mean((1, 2))
                dp, dt = contrast(pred), contrast(target)
                ok = np.abs(dt) > EPS
                hits = np.where(np.abs(dp) <= EPS, .5, np.sign(dp) == np.sign(dt))
                out[name] = _ratio(self.total((ok*hits).sum(1)), self.total(ok.sum(1)))
        return out


def _ratio(num, den, floor=0):
    return np.divide(num, den, out=np.full(np.broadcast_shapes(np.shape(num), np.shape(den)), np.nan),
                     where=den > floor)


def _number(x):
    return float(f"{x:.9g}") if np.isfinite(x) else None


def without_spatial_mean(x, within_parent=False):
    """Subtract each trial/channel's mean (or each coarser parent's mean); never mix channels."""
    n, g, _, c = x.shape
    side = 2 if within_parent else g
    cells = x.reshape(n, g//side, side, g//side, side, c)
    cells = cells - cells[:, :, :1, :, :1, :]  # exact zero for broadcast maps
    return (cells - cells.mean((2, 4), keepdims=True)).reshape(x.shape)


@lru_cache(maxsize=6)
def wrong_order(g, within_parent):
    """One seeded derangement shared by all trials/channels; never shuffle targets as well."""
    rng = np.random.default_rng(np.random.SeedSequence([SEED, g, int(within_parent)]))
    side = 2 if within_parent else g
    groups = np.arange(g*g).reshape(g//side, side, g//side, side).transpose(0, 2, 1, 3)
    perm = np.empty(g*g, dtype=int)
    for group in groups.reshape(-1, side*side):
        cycle = rng.permutation(group)
        perm[cycle] = np.roll(cycle, 1)
    return perm


def score_view(scoring, pred, truth, mean, *, layout=False, within_parent=False):
    pred = dict(pred)
    if layout:
        n, g, _, c = truth.shape
        pred["wrong_layout"] = pred["real"].reshape(n, g*g, c)[:, wrong_order(g, within_parent)].reshape(truth.shape)
    metrics = {m: scoring.metrics(p, truth, mean, layout, layout and not within_parent) for m, p in pred.items()}
    real = metrics["real"]

    def at(i):
        return {m: {k: _number(v[i]) for k, v in vals.items()} for m, vals in metrics.items()}

    pairs = {}
    for mode, control in metrics.items():
        if mode == "real":
            continue
        gains = {"nmse_gain": control["nmse"] - real["nmse"]}
        if mode != "train_mean":
            gains["pearson_gain"] = real["pearson_r"] - control["pearson_r"]
        if layout:
            gains["layout_gain"] = real["layout_cos"] - control["layout_cos"]
            if not within_parent:
                gains["right_left_gain"] = real["right_left_agree"] - control["right_left_agree"]
                gains["bottom_top_gain"] = real["bottom_top_agree"] - control["bottom_top_agree"]
        pairs[mode] = {k: {"estimate": _number(v[0]), "ci95": scoring.interval(v)} for k, v in gains.items()}
    return {"pooled": at(0), "real_ci95": {k: scoring.interval(v) for k, v in real.items()},
            "paired": pairs, "by_run": {str(run): at(i+1) for i, run in enumerate(scoring.runs)}}


def evidence(view, layout):
    def positive(ci):
        return ci is not None and ci[0] > 0
    checks = {"positive_pearson": positive(view["real_ci95"]["pearson_r"]),
              "positive_r2": (view["pooled"]["real"]["r2"] or 0.) > 0}
    for m, comparison in view["paired"].items():
        checks["nmse_beats_" + m] = positive(comparison["nmse_gain"]["ci95"])
    if layout:
        checks["layout_beats_wrong"] = positive(view["paired"]["wrong_layout"]["layout_gain"]["ci95"])
    return {"supported": all(checks.values()), "failed_checks": [k for k, ok in checks.items() if not ok]}


def assess_property(scoring, pred, truth, mu):
    views = {"raw": score_view(scoring, pred, truth, mu)}
    if truth.ndim != 4:
        return {"views": views, "evidence": {"raw": evidence(views["raw"], False)}}
    # These are linear projections of the same direct predictions/targets, not new fitted probes.
    # mean is the training template in exactly the view being scored.
    for name in ("no_global", "residual", "within_parent"):
        parent = name == "within_parent"
        if parent and truth.shape[1] == 2:
            continue  # parent is the whole sample at 2x2
        def transform(v):
            return without_spatial_mean(v if name == "no_global" else v - mu, within_parent=parent)
        views[name] = score_view(scoring, {m: transform(p) for m, p in pred.items()},
                                 transform(truth), transform(mu), layout=True, within_parent=parent)
    checks = {name: evidence(v, True) for name, v in views.items() if name in ("residual", "within_parent")}
    return {"views": views, "evidence": checks}


def assess(pred, truth, mu, blocks):
    scoring = RunScores(blocks)
    report, supported_global = {}, []
    scales = {f: [] for f in FAMILIES}
    start = 0
    for key, shape in SHAPES.items():
        end = start + int(np.prod(shape))
        def unpack(a):
            return a[:, start:end].reshape(len(a), *shape)
        item = assess_property(scoring, {m: unpack(v) for m, v in pred.items()}, unpack(truth), unpack(mu[None]))
        report[key] = item
        if all(v["supported"] for v in item["evidence"].values()):
            if shape:
                scales[key.rsplit("_", 1)[0]].append(shape[0])
            else:
                supported_global.append(key)
        start = end
    return {"supported_global": supported_global, "supported_scales": scales, "properties": report}


RECIPE = {
    "split": "Development only: sub-01 train 1–24, validation 25–28; no test scores.",
    "model": "PO19 after full-montage UBM, both time patches flattened; train-only coordinate z-score, "
             "unpenalized train-target mean, linear dual ridge, no gain tuning/clipping.",
    "seed": SEED, "alpha": ALPHA, "scales": SCALES, "po19": r.PARIETO_OCCIPITAL_19,
    "controls": "Shuffled training image IDs within each run; independent Gaussian train/val features "
                "matched to real train coordinate moments then standardized on random train. Fixed alpha for all.",
    "raster": f"Original JPEG RGB8; PIL bicubic whole-frame warp to {SIZE}x{SIZE}; /255; Rec.601 luma. "
              "Source-image coordinates, not a verified screen raster.",
    "global": "contrast_luma = population SD; rgb_variation = RMS of spatial RGB SDs; "
              "mean_chroma = mean pixel max(RGB)-min(RGB); luma_total_variation = mean((|dx|+|dy|)/2).",
    "edges": f"Luma forward right/down differences, replicated last column/row. Edge = hypot(dx,dy)>={EDGE}; "
             "cell means: signed gradient XY, edge fraction, squared magnitude, and thresholded magnitude "
             "in unsigned gradient-normal bins centered at 0/45/90/135 degrees. Not a saliency target.",
    "power": "Sum of squared forward-normalized 2D FFT coefficients of mean-removed luma, radial cycles/pixel: "
             "(0,1/16], (1/16,1/4], (1/4,Nyquist corner]; sums to luma variance.",
    "metrics": "Pearson across trials per nonconstant coordinate, then arithmetic mean. R²=1−SSE/SST "
               "(SST about held-out per-coordinate mean); NMSE=SSE/SSE(train-mean predictor) on the same rows/view. "
               "1 is baseline NMSE; null is undefined, including constant prediction Pearson.",
    "layout": "no_global removes each trial's spatial mean per channel. residual also removes the fixed train "
              "spatial template. within_parent also removes each coarser 2x2 block's mean. Wrong layout permutes "
              "only the transformed real prediction, across cells (within parent for within_parent), channels intact. "
              "layout_cos averages per-trial residual cosine; target zero omitted, prediction zero scores 0. "
              "Direction scores compare signs of right−left / bottom−top half means per trial/channel; "
              "target ties omitted, prediction ties score 0.5. Residual signs are relative to the train template.",
    "uncertainty": "Paired exact whole-run percentile bootstrap, trial-weighted pooled statistic recomputed "
                   "for all 4^4 equally likely draws of 4 runs. CI null if any draw undefined. "
                   "nmse_gain=control−real (positive better); all other gains=real−control.",
    "support_rule": "Descriptive, unadjusted development evidence, not a significance or population claim. "
                    "Require real r lower 95% bound >0 and pooled R²>0; paired NMSE improvement lower bound >0 "
                    "over shuffled, random, train mean and (spatial only) wrong layout; spatial cosine also beats "
                    "wrong layout by positive lower bound. Scales must pass residual and, above 2, within_parent. "
                    "An empty list means not demonstrated, not no signal. No reconstruction or attention inference.",
}


def run(manifest, tokens, image_dir, out_dir, device):
    rows, x = load_eeg(manifest, tokens)
    image_ids = rows.image_id.unique().tolist()
    idx = pd.Index(image_ids).get_indexer(rows.image_id)
    train = int(rows.split.eq("train").sum())  # rows sorted by run
    if not (rows.split.iloc[:train].eq("train").all() and rows.split.iloc[train:].eq("val").all()):
        raise ValueError("train/val rows are not partitioned cleanly by run")
    runs = rows.global_run_id.to_numpy()
    bank, jpeg_hash = image_bank(image_dir, image_ids)
    pred, mu, shuf = predict_controls(x[:train], x[train:], bank, idx[:train], runs[:train], device)
    report = assess(pred, bank[idx[train:]], mu, runs[train:])
    report.update(schema=1, recipe=RECIPE, input_sha256={**VERIFIED, "development_jpegs": jpeg_hash,
                  "sample_order": digest(rows.sample_id.tolist()), "shuffled_train_image_ids":
                  digest([image_ids[i] for i in shuf])},
                  run_counts={str(int(k)): int(v) for k, v in rows.global_run_id.value_counts().sort_index().items()},
                  split_counts={s: {"trials": int(len(g)), "unique_images": int(g.image_id.nunique())}
                                for s, g in rows.groupby("split")},
                  shuffled_unchanged_fraction=float(np.mean(shuf == idx[:train])),
                  versions={p: version(p) for p in ("numpy", "torch", "pillow", "safetensors", "pandas", "pyarrow")},
                  device=str(device), implementation_sha256={p.name: sha256_file(p) for p in (
                      Path(__file__), ROOT/"scripts/score_ubm_retrieval.py", Path(r.__file__),
                      ROOT/"src/mindseye/generation/rae_backend.py")})
    path = out_dir / "properties.json"
    with atomic_path(path) as tmp:
        tmp.write_text(json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "tokens", "image-dir", "out-dir"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        parser.error("CUDA is required for the full diagnostic")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print(run(args.manifest, args.tokens, args.image_dir, args.out_dir, "cuda"))


if __name__ == "__main__":
    main()
