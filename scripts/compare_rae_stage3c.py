#!/usr/bin/env python3
"""Gate A: paired, validation-only comparison of Base and Large frozen RAE decoders."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
import inspect
import json
from pathlib import Path
import re
import shutil
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from safetensors import safe_open
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from mindseye.cache import digest, sha256_file, write_json
from mindseye.generation.luminance import rgb_to_luma
from mindseye.generation.rae_backend import NATIVE_TRANSFORM, read_stimulus
from mindseye.inference import retrieval as r, spatial as sp
from mindseye.portable_eeg import check_trials, new_directory
from run_ubm_stage3_spatial import _tensor_to_pil
from score_ubm_retrieval import ids
from score_ubm_retrieval_v2 import extract_representation

ALPHA, SEED, BOOTSTRAPS = 1e5, 13, 10_000
COUNTS = {"train": 3000, "val": 500}
MODES = (*r.MODES, "train_mean")
SCALES = (1, 2, 3, 4, 8, 16)
SIZE = 256
ID_COLS = ["sample_id", "subject_id", "global_run_id", "image_id", "split", "valid"]


def _backend(kind, device):
    from mindseye.generation.recovery_rae import RecoveryRAE
    return RecoveryRAE(kind, device=device)


def _cohort(manifest):
    frame = pd.read_parquet(manifest, columns=ID_COLS)
    frame = frame.loc[frame.subject_id.eq("sub-01")]
    check_trials(frame)  # checks identities/run labels, including cross-split leakage
    rows = frame.loc[frame.valid & frame.split.isin(COUNTS)].sort_values(["global_run_id", "sample_id"])
    if (not pd.api.types.is_integer_dtype(rows.global_run_id) or rows.split.value_counts().to_dict() != COUNTS
            or set(rows.global_run_id) != set(range(1, 29))
            or any(not isinstance(s, str) or not s or Path(s).name != s for s in rows.image_id)):
        raise ValueError(f"Gate A requires valid sub-01 {COUNTS} on runs 1–24/25–28 with image IDs")
    return rows.reset_index(drop=True).copy()


def _features(path, rows):
    with safe_open(path, framework="pt", device="cpu") as f:
        sample_ids, channels = ids(f, "sample_ids"), ids(f, "channels")
        src = f.get_slice("tokens")
        if src.get_shape() != [len(sample_ids), len(channels), 2, 768]:
            raise ValueError("expected UBM tokens [sample, channel, 2, 768]")
        offsets = pd.Index(sample_ids).get_indexer(rows.sample_id)
        if (offsets < 0).any():
            raise ValueError("tokens lack required train/validation sample IDs")
        x = np.empty((len(rows), len(r.PARIETO_OCCIPITAL_19) * 2 * 768), np.float32)
        for i in range(0, len(rows), 32):
            batch = src[offsets[i:i+32].tolist()].float().numpy()
            x[i:i+len(batch)] = extract_representation(batch, channels, "po19_flat")
    if not np.isfinite(x).all():
        raise ValueError("nonfinite train/validation PO19_Flat tokens")
    return x, offsets


@dataclass
class GridBank:
    locations: dict  # image_id -> (file, offset, source SHA256)
    meta: dict
    hashes: dict

    @classmethod
    def open(cls, paths):
        locations, hashes, meta = {}, {}, None
        for path in paths:
            with safe_open(path, framework="pt", device="cpu") as f:
                header, images = f.metadata(), ids(f, "image_ids")
                hashes_src = json.loads(header.get("source_sha256", "null"))
                src = f.get_slice("grids")
                n, *shape = src.get_shape()
                m = {key: header.get(key) for key in ("model", "revision", "native_transform")}
                if (not all(m.values()) or n != len(images) or len(shape) != 3 or min(shape) < 1
                        or shape[1] * shape[2] < 2 or src.get_dtype() not in ("F16", "BF16", "F32")):
                    raise ValueError(f"invalid model, transform, or grid geometry: {path}")
                m.update(latent_shape=shape, dtype=src.get_dtype())
                if meta is not None and m != meta:
                    raise ValueError(f"inconsistent grid shard metadata: {path}")
                meta = m
                if (not isinstance(hashes_src, list) or len(hashes_src) != n
                        or any(not isinstance(h, str) or not re.fullmatch("[0-9a-f]{64}", h) for h in hashes_src)
                        or ("source_hashes_sha256" in header and header["source_hashes_sha256"] != digest(hashes_src))):
                    raise ValueError(f"invalid source_sha256: {path}")
                if locations.keys() & set(images):
                    raise ValueError(f"duplicate image IDs across grid shards: {path}")
                locations.update((s, (path, i, h)) for i, (s, h) in enumerate(zip(images, hashes_src, strict=True)))
            hashes[path.name] = sha256_file(path)
        if meta is None:
            raise ValueError("no grid shards")
        return cls(locations, meta, hashes)

    def take(self, images):
        """Gather only requested rows, in trial order, from CPU-mapped files."""
        groups = defaultdict(list)
        for dest, image in enumerate(images):
            path, src, _ = self.locations[image]
            groups[path].append((dest, src))
        dtype = {"F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32}[self.meta["dtype"]]
        result = torch.empty((len(images), *self.meta["latent_shape"]), dtype=dtype)
        for path, pairs in groups.items():
            with safe_open(path, framework="pt", device="cpu") as f:
                src = f.get_slice("grids")
                for i in range(0, len(pairs), 32):
                    dest, indices = zip(*pairs[i:i+32], strict=True)
                    chunk = src[list(indices)]
                    if not torch.isfinite(chunk).all():
                        raise ValueError(f"nonfinite selected grids: {path}")
                    result[list(dest)] = chunk
        return result


def _check_receipt(receipt, bank, manifest_sha):
    """Bind the encoder's completion receipt to the files actually used, when supplied."""
    counts = Counter(p.name for p, _, _ in bank.locations.values())
    proofs = [{"file": name, "rows": counts[name], "sha256": sha} for name, sha in sorted(bank.hashes.items())]
    fields = {"parts": proofs, "manifest": manifest_sha, "release": bank.meta["revision"],
              "rows": len(bank.locations), "ids_sha256": digest(sorted(bank.locations))}
    for key, expected in fields.items():
        if key in receipt and receipt[key] != expected:
            raise ValueError(f"Large complete.json disagrees with {key}")


def _ridge_weights(train, val, device):
    """Same train standardization and dual ridge as Stage 3; solve once per EEG design."""
    mean, scale = train.mean(0, dtype=np.float64), train.std(0, dtype=np.float64)
    scale[scale == 0] = 1

    def z(x):
        return torch.from_numpy(((x - mean) / scale).astype(np.float32)).to(device)

    xt = z(train)
    gram = (xt @ xt.T).double()
    gram.diagonal().add_(ALPHA)
    cross = (z(val) @ xt.T).double()
    return torch.cholesky_solve(cross.T, torch.linalg.cholesky(gram)).T.float().contiguous().cpu()


def _controls(x, train, device):
    xt, xv = x[:len(train)], x[len(train):]
    real = _ridge_weights(xt, xv, device)
    # Use identity labels (not just row IDs) for the existing within-run derangement.
    images = train.image_id.tolist()
    first = {s: i for i, s in reversed(list(enumerate(images)))}
    perm = r.shuffled_targets(np.array([first[s] for s in images]), train.global_run_id.to_numpy(), SEED)
    shuffled = torch.zeros_like(real).index_add_(1, torch.from_numpy(perm), real)
    mean, std = xt.mean(0, dtype=np.float64), xt.std(0, dtype=np.float64)
    random = _ridge_weights(r.random_features(xt.shape, mean, std, SEED, "train"),
                            r.random_features(xv.shape, mean, std, SEED, "val"), device)
    return torch.cat([real, shuffled, random]), np.asarray(images)[perm]


def _predict(train, weights, device, channels_per_chunk=16):
    """Multiply by train-centered target columns at gain 1. No full target bank on GPU."""
    shape = train.shape[1:]
    mean = torch.empty(shape, dtype=torch.float32)
    pred = torch.empty((len(weights), *shape), dtype=torch.float32)
    weights = weights.to(device)
    for i in range(0, shape[0], channels_per_chunk):
        sl = slice(i, i + channels_per_chunk)
        y = train[:, sl].to(device, dtype=torch.float32).reshape(len(train), -1)
        mu = y.mean(0)
        mean[sl] = mu.reshape_as(mean[sl]).cpu()
        pred[:, sl] = ((weights @ (y - mu)) + mu).reshape_as(pred[:, sl]).cpu()
    return mean, dict(zip(r.MODES, pred.chunk(len(r.MODES)), strict=True))


def _residual_metrics(pred, truth, mean):
    """Remove the training patch template AND each trial's spatially pooled vector."""
    def local(x):
        x = (x - mean).flatten(2)
        x = x - x[:, :, :1]  # exactly zero for a broadcast vector, including in FP32
        return x - x.mean(2, keepdim=True)

    p, t = local(pred), local(truth)
    sim = F.normalize(p, dim=1).transpose(1, 2) @ F.normalize(t, dim=1)
    diag = sim.diagonal(dim1=1, dim2=2)
    n = diag.shape[1]
    off = (sim.sum((1, 2)) - diag.sum(1)) / (n * (n - 1))
    wins = (sim < diag.unsqueeze(-1)).sum(2) + .5 * ((sim == diag.unsqueeze(-1)).sum(2) - 1)
    return {
        "residual_patch_cos": diag.mean(1),
        "residual_normalized_mse": (p-t).square().sum((1, 2)) / t.square().sum((1, 2)).clamp_min(1e-12),
        "residual_localization_margin": diag.mean(1) - off,
        "residual_localization_2way": wins.mean(1) / (n-1),
        "pred_residual_rms": p.square().mean((1, 2)).sqrt(),
    }


def _corr(a, b):
    a, b = a.flatten(1), b.flatten(1)
    a, b = a - a[:, :1], b - b[:, :1]  # constant descriptors have zero direction
    return F.cosine_similarity(a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True), eps=1e-12)


def _pixel_metrics(rgb, truth, mean_rgb):
    out = sp.pixel_metrics_batch(rgb, truth)
    p, t = rgb - mean_rgb, truth - mean_rgb
    extra = {"pixel_residual_pearson_r": _corr(p, t),
             "pixel_residual_normalized_mse": (p-t).square().sum((1, 2, 3)) / t.square().sum((1, 2, 3)).clamp_min(1e-12)}
    for g in SCALES:
        pc, tc = F.adaptive_avg_pool2d(rgb, g), F.adaptive_avg_pool2d(truth, g)
        for name, a, b in (("rgb", pc, tc), ("luma", rgb_to_luma(pc), rgb_to_luma(tc))):
            mae, corr = f"{name}_{g}x{g}_mae", f"{name}_{g}x{g}_corr"
            if mae not in out:
                extra[mae] = (a-b).abs().mean((1, 2, 3))
            if g > 1 and corr not in out:
                extra[corr] = _corr(a, b)
    return {**out, **{k: v.cpu().numpy() for k, v in extra.items()}}


def _targets(val, image_dir, out):
    rng = np.random.default_rng(SEED)
    shown = []
    for _, run in val.groupby("global_run_id", sort=True):
        shown.extend(sorted(rng.choice(run.index, min(3, len(run)), replace=False).tolist()))
    targets = torch.empty((len(val), 3, SIZE, SIZE), dtype=torch.uint8)
    for i, row in enumerate(val.itertuples()):
        src = image_dir / f"{row.image_id}.JPEG"
        image, sha = read_stimulus(src)
        if sha != row.source_sha256:
            raise ValueError(f"validation JPEG differs from cached source: {row.image_id}")
        aligned = image.resize((SIZE, SIZE), Image.Resampling.BICUBIC)
        targets[i] = torch.from_numpy(np.array(aligned)).permute(2, 0, 1)
        if i in shown:
            dest = out / "examples" / f"{i:03d}"
            dest.mkdir(parents=True)
            shutil.copyfile(src, dest / "original.JPEG")
            if sha256_file(dest / "original.JPEG") != sha:
                raise ValueError(f"source changed while copying {src}")
            aligned.save(dest / "target.png")
    return targets, shown


def _sheet(out, val, shown):
    columns = ["target", *(f"{kind}_{mode}" for mode in MODES for kind in ("base", "large"))]
    sheet = Image.new("RGB", (len(columns)*SIZE, (SIZE+20)*len(shown)+20))
    draw = ImageDraw.Draw(sheet)
    for j, name in enumerate(columns):
        draw.text((j*SIZE+2, 2), name, fill="white")
    for k, i in enumerate(shown):
        y = 20 + k*(SIZE+20)
        draw.text((2, y+2), f"{val.sample_id.iloc[i]}   {val.image_id.iloc[i]}", fill="white")
        for j, name in enumerate(columns):
            with Image.open(out / "examples" / f"{i:03d}" / f"{name}.png") as im:
                sheet.paste(im, (j*SIZE, y+20))
    sheet.save(out / "comparison.png")


@torch.inference_mode()
def _evaluate(kind, bank, backend, train, val, weights, targets, shown, out, batch, device):
    mean, predictions = _predict(bank.take(train.image_id), weights, device)
    truth = bank.take(val.image_id)
    predictions["train_mean"] = mean.expand(len(val), -1, -1, -1)
    mean = mean.to(device)
    mean_raw = backend.decode_raw(mean[None]).to(device, dtype=torch.float32)
    mean_rgb = mean_raw.clamp(0, 1)
    unique, first, positive = np.unique(val.image_id, return_index=True, return_inverse=True)
    parts, true_pooled = [], []
    for mode in MODES:
        metrics, pooled = defaultdict(list), []
        for i in range(0, len(val), batch):
            sl = slice(i, i+batch)
            p, t = predictions[mode][sl].to(device), truth[sl].to(device, dtype=torch.float32)
            raw = mean_raw.expand(len(p), -1, -1, -1) if mode == "train_mean" else backend.decode_raw(p).to(device, dtype=torch.float32)
            if raw.shape != (len(p), 3, SIZE, SIZE) or not torch.isfinite(raw).all():
                raise ValueError(f"{kind}/{mode}: invalid decoder RGB output")
            rgb = raw.clamp(0, 1)
            actual = targets[sl].to(device, dtype=torch.float32).div_(255)
            vals = {**sp.latent_metrics_batch(p, t, mean), **_pixel_metrics(rgb, actual, mean_rgb),
                    **{k: v.cpu().numpy() for k, v in _residual_metrics(p, t, mean).items()},
                    "clipped_fraction": ((raw < 0) | (raw > 1)).float().mean((1, 2, 3)).cpu().numpy()}
            for name, values in vals.items():
                metrics[name].append(values)
            pooled.append((p - mean).mean((-2, -1)).cpu().numpy())
            if mode == "real":
                true_pooled.append((t - mean).mean((-2, -1)).cpu().numpy())
            for j in shown:
                if i <= j < i+len(p):
                    _tensor_to_pil(rgb[j-i].cpu()).save(out / "examples" / f"{j:03d}" / f"{kind}_{mode}.png")
        scores = {k: np.concatenate(v) for k, v in metrics.items()}
        if mode == "real":
            candidates = r.unit_rows(np.concatenate(true_pooled)[first])
        rank, _ = r.ranks(np.concatenate(pooled), candidates, positive)
        scores["pooled_2way"] = r.bank_two_way(rank, len(unique))
        frame = pd.DataFrame(scores, dtype=np.float64)
        if not np.isfinite(frame.to_numpy()).all():
            raise ValueError(f"nonfinite scores for {kind}/{mode}")
        parts.append(pd.concat([val[ID_COLS[:4]].assign(model=kind, mode=mode), frame], axis=1))
    return pd.concat(parts, ignore_index=True)


def _report(scores, out, oracle):
    scores.to_parquet(out / "trial_metrics.parquet", index=False)
    keys = list(scores.columns.drop([*ID_COLS[:4], "model", "mode"]))
    groups = {pair: v.set_index("sample_id") for pair, v in scores.groupby(["model", "mode"])}
    base = groups["base", "real"]
    if any(not v[["global_run_id", "image_id"]].equals(base[["global_run_id", "image_id"]]) for v in groups.values()):
        raise ValueError("unaligned paired validation scores")
    blocks = base.global_run_id.to_numpy()
    means = {k: {m: groups[k, m][keys].mean().to_dict() for m in MODES} for k in ("base", "large")}
    scores.groupby(["global_run_id", "model", "mode"])[keys].mean().reset_index().to_parquet(out / "run_metrics.parquet", index=False)
    differences = {f"large_minus_base.{m}": groups["large", m][keys] - groups["base", m][keys] for m in MODES}
    for ctrl in MODES[1:]:
        for k in means:
            differences[f"{k}.real_minus_{ctrl}"] = groups[k, "real"][keys] - groups[k, ctrl][keys]
        differences[f"large_minus_base.real_minus_{ctrl}"] = differences[f"large.real_minus_{ctrl}"] - differences[f"base.real_minus_{ctrl}"]
    intervals, by_run = {}, []
    for label, delta in differences.items():
        intervals[label] = {k: r.paired_interval_values(delta[k], 0., blocks, BOOTSTRAPS, .95, SEED) for k in keys}
        by_run.append(delta.groupby(blocks).mean().rename_axis("global_run_id").reset_index().assign(comparison=label))
    pd.concat(by_run).to_parquet(out / "run_differences.parquet", index=False)
    write_json(out / "metrics.json", {"split": "val", "queries": len(base), "runs": np.unique(blocks).tolist(),
                                      "unique_candidates": base.image_id.nunique(), "by_model": means})
    write_json(out / "bootstrap.json", intervals)
    # Engineering tolerances in docs/STAGE3_RECOVERY.md; not a test or a statistical equivalence claim.
    margins = {"pixel_pearson_r": .01, "ssim": .01, "luma_3x3_corr": .02}
    checks = {f"{m}_within_margin": intervals["large_minus_base.real"][m]["delta"] >= -margin
              for m, margin in margins.items()}
    for m in ("spatial_specificity", "pooled_2way"):
        checks[f"large_real_minus_shuffled_{m}_positive"] = intervals["large.real_minus_shuffled"][m]["delta"] > 0
    write_json(out / "gate.json", {"split": "val", "engineering_margins": margins, "checks": checks,
                                   "large_oracle_receipt": oracle, "eligible_for_review": bool(oracle and all(checks.values())),
                                   "interpretation": "Review control gaps and per-run differences before changing the incumbent; "
                                                     "no automatic migration or final-test claim."})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "tokens", "base-grids", "large-dir", "image-dir", "out-dir"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=8, help="validation decode/metric batch size")
    a = parser.parse_args(argv)
    if a.batch_size < 1:
        parser.error("--batch-size must be positive")
    marker = a.large_dir / "complete.json"
    if not marker.is_file():
        raise ValueError("Large cache lacks complete.json completion marker")
    with new_directory(a.out_dir) as out:
        paths = {"manifest": a.manifest, "tokens": a.tokens, "large_complete": marker}
        part_paths = sorted(a.large_dir.glob("part-*.safetensors"))
        tracked = [*paths.values(), a.base_grids, *part_paths]
        oracle_path = a.large_dir / "oracle.json"
        if oracle_path.is_file():
            tracked.append(oracle_path)
        stamps = {p: p.stat() for p in tracked}
        inputs = {k: {"path": str(p.resolve()), "sha256": sha256_file(p)} for k, p in paths.items()}
        receipt = json.loads(marker.read_text())
        if not isinstance(receipt, dict):
            raise ValueError("invalid Large complete.json")
        rows = _cohort(a.manifest)
        banks = {"base": GridBank.open([a.base_grids]), "large": GridBank.open(part_paths)}
        _check_receipt(receipt, banks["large"], inputs["manifest"]["sha256"])
        # Constructors are lazy; validate both releases before fitting, load only one decoder at a time.
        backends = {k: _backend(k, a.device) for k in banks}
        for k, be in backends.items():
            m = banks[k].meta
            if (m["model"], m["revision"], m["native_transform"], m["latent_shape"]) != (
                    be.model_id, be.revision, NATIVE_TRANSFORM, list(be.latent_shape)):
                raise ValueError(f"{k} cache does not match decoder checkpoint/transform/geometry")
        del be
        sources = {}
        for s in rows.image_id.unique():
            if any(s not in b.locations for b in banks.values()):
                raise ValueError(f"missing paired train/val grids: {s}")
            base_sha, large_sha = (b.locations[s][2] for b in banks.values())
            if base_sha != large_sha:
                raise ValueError(f"Base and Large source hashes differ: {s}")
            sources[s] = base_sha
        rows["source_sha256"] = rows.image_id.map(sources)
        x, rows["token_row"] = _features(a.tokens, rows)
        train = rows.loc[rows.split.eq("train")]
        val = rows.loc[rows.split.eq("val")].reset_index(drop=True)
        oracle = None
        if oracle_path in stamps:
            # Consume the encoder's verification evidence; never run an oracle or read test images here.
            report = json.loads(oracle_path.read_text())
            sample = report["image_ids"]
            if (not sample or not set(sample).issubset(train.image_id)
                    or report["source_sha256"] != [sources[s] for s in sample]
                    or report["manifest"] != inputs["manifest"]["sha256"]
                    or report["revision"] != banks["large"].meta["revision"] or report["model"] != banks["large"].meta["model"]
                    or report["weights"]["sha256"] != backends["large"].weights_sha256
                    or not (report["weights"]["verified_checkpoint_tensors"] == report["weights"]["key_count"] > 0)
                    or not all(a < b for a, b in zip(report["mae"], report["constant_color_mae"], strict=True))
                    or len(report["mae"]) != len(sample)):
                raise ValueError("incompatible Large oracle receipt")
            oracle = sha256_file(oracle_path)
        targets, shown = _targets(val, a.image_dir, out)
        if a.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        weights, shuffled_ids = _controls(x, train, a.device)
        del x
        rows.loc[train.index, "shuffled_train_image_id"] = shuffled_ids
        rows.to_parquet(out / "cohort.parquet", index=False)
        print(f"Gate A: {len(train)} train / {len(val)} validation, matched ridge controls", flush=True)
        frames, implementations, releases = [], {}, {}
        for kind, bank in banks.items():
            print(f"Decoding/scoring {kind} {bank.meta['model']}@{bank.meta['revision']}", flush=True)
            backend = backends.pop(kind)
            implementations[kind] = sha256_file(inspect.getfile(type(backend)))
            releases[kind] = backend.weights_sha256
            frames.append(_evaluate(kind, bank, backend, train, val, weights, targets, shown, out, a.batch_size, a.device))
            del backend
        _report(pd.concat(frames, ignore_index=True), out, oracle)
        _sheet(out, val, shown)
        # Detect replacement/change between the provenance read and the lazy tensor reads.
        for path, before in stamps.items():
            after = path.stat()
            if (before.st_ino, before.st_size, before.st_ctime_ns) != (after.st_ino, after.st_size, after.st_ctime_ns):
                raise ValueError(f"input changed during evaluation: {path}")
        versions = {}
        for pkg in ("torch", "numpy", "safetensors", "pandas", "pyarrow", "pillow", "diffusers", "transformers"):
            try:
                versions[pkg] = version(pkg)
            except PackageNotFoundError:
                pass
        write_json(out / "provenance.json", {
            "stage": "3c Gate A", "split": "validation only; no test evaluation, no oracle recomputation", "subject": "sub-01",
            "counts": COUNTS, "seed": SEED, "representation": "po19_flat", "channels": list(r.PARIETO_OCCIPITAL_19),
            "alpha": ALPHA, "gain": 1., "random": "train-coordinate-matched Gaussian; independent train/val streams",
            "shuffled": "within training run, same permutation for both models; see cohort.parquet",
            "unchanged_image_fraction": float(np.mean(shuffled_ids == train.image_id.to_numpy())),
            "train_mean": "decode the mean training trial grid for each model",
            "semantic": "train-mean-centered, spatially pooled cosine; all unique validation image IDs; half credit for ties",
            "residual": "latent: remove training patch template and per-image channel-wise spatial mean; "
                        "localization: correct position vs all other positions in the same image. "
                        "Pixel residuals subtract the decoder's train-mean image from both prediction and actual.",
            "pixels": f"actual JPEG RGB, PIL bicubic full-frame warp to {SIZE}x{SIZE}; decoded [0,1] clip only; "
                      "adaptive average RGB and Rec.601 luma grid MAE/Pearson; images use rounded RGB8, no enhancement",
            "grid_scales": list(SCALES), "bootstrap": "signed trial-weighted deltas, paired whole validation runs; "
                "fixed semantic candidate pool. Four runs of one subject; not between-subject uncertainty.",
            "device": a.device, "batch_size": a.batch_size, "versions": versions,
            "inputs": inputs, "large_oracle_sha256": oracle,
            "base_grids": str(a.base_grids.resolve()), "large_dir": str(a.large_dir.resolve()),
            "banks": {k: {**b.meta, "files_sha256": b.hashes, "expected_weights_sha256": releases[k]} for k, b in banks.items()},
            "image_dir": str(a.image_dir.resolve()), "cohort_sha256": sha256_file(out / "cohort.parquet"),
            "implementation_sha256": {**implementations, **{p.name: sha256_file(p) for p in
                [Path(__file__), *(Path(inspect.getfile(fn)) for fn in
                 (sp.latent_metrics_batch, r.ranks, rgb_to_luma, read_stimulus, extract_representation, _tensor_to_pil))]}},
            "examples": [{"directory": f"examples/{i:03d}", "sample_id": val.sample_id.iloc[i],
                          "image_id": val.image_id.iloc[i], "run": int(val.global_run_id.iloc[i])} for i in shown],
        })
    print(a.out_dir / "metrics.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
