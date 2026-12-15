#!/usr/bin/env python3
"""Gate D: matched reconstruction-first readouts on the measured three-subject Large cohort.

Run again with identical training arguments to reuse checksum-verified completed modes.
An interrupted mode restarts from epoch one. No decoder or image enters training/selection.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import compare_rae_stage3c as paired
from run_ubm_stage3_spatial import _save_comparison_grid
from mindseye.cache import atomic_path, digest, sha256_file, write_json
from mindseye.datasets import recovery_cohort as rc
from mindseye.generation.luminance import rgb_to_luma
from mindseye.generation.rae_backend import NATIVE_TRANSFORM, read_stimulus
from mindseye.generation.recovery_rae import RecoveryRAE, RELEASES
from mindseye.models.reconstruction_first import ReconstructionFirstReadout, decompose

SUBJECTS = ("sub-01", "sub-02", "sub-03")
TRAIN_PER_SUBJECT = 3000
TRAINED = ("real", "shuffled", "random")
CONTROLS = ("shuffled", "random", "train_mean", "wrong_position")
IDS = ["subject_id", "global_run_id", "sample_id", "image_id"]
BRIDGE = dict(d_model=256, n_layers=2, n_heads=8, dropout=.25, input_noise_std=.1)
SELECTION = "minimum val.spatial_nmse (all validation trials, first epoch on ties)"
BOOTSTRAPS = 2000


def _banks(path):
    """Bind parquet offsets to header identities; use the shared CPU loader for both layouts."""
    df = pd.read_parquet(path, filters=[("split", "in", ["train", "val"]), ("subject_id", "in", SUBJECTS)])
    if "valid" in df:
        if df.valid.isna().any() or not pd.api.types.is_bool_dtype(df.valid):
            raise ValueError("invalid cohort validity mask")
        df = df.loc[df.valid]
    required = IDS + ["split", "x_path", "x_key", "x_row", "y_path", "y_row"]
    df = df.sort_values(IDS).reset_index(drop=True).copy()
    if (df[required].isna().any().any() or df.sample_id.duplicated().any()
            or any(not pd.api.types.is_integer_dtype(df[c]) for c in ("global_run_id", "x_row", "y_row"))
            or not df.global_run_id.between(1, 28).all()
            or not df.split.eq("train").eq(df.global_run_id.le(24)).all()
            or any(not isinstance(s, str) or not s or Path(s).name != s for s in df.image_id)):
        raise ValueError("invalid development identities, offsets, or run splits")
    tr, va = (df.loc[df.split == k] for k in ("train", "val"))
    marker = path.parent / "complete.json"
    if marker.is_file():
        # Published cohorts remove duplicate/equivalent images. A nominal 3,000
        # presentations/subject is not a reason to reintroduce excluded rows.
        receipt = json.loads(marker.read_text())
        proof = receipt["outputs"]["cohort_parquet"]
        if (receipt["stage"] != "3e-cohort" or receipt["representation"] != "large"
                or set(receipt["subjects"]) != set(SUBJECTS) or proof["sha256"] != sha256_file(path)
                or proof["rows"] != len(df) or set(tr.subject_id) != set(SUBJECTS)
                or any(set(g.global_run_id) != set(range(1, 25)) for _, g in tr.groupby("subject_id"))):
            raise ValueError("cohort rows, subjects or coverage differ from the Gate C release")
    elif tr.subject_id.value_counts().to_dict() != dict.fromkeys(SUBJECTS, TRAIN_PER_SUBJECT):
        raise ValueError("unreceipted cohort lacks the nominal valid train rows per subject")
    if set(va.subject_id) != set(SUBJECTS) or va.groupby("subject_id").global_run_id.nunique().min() < 2:
        raise ValueError(f"need validation runs for within-subject uncertainty for {SUBJECTS}")

    # Minimal manifests need not duplicate layout/source metadata from the canonical shards.
    for kind, idkey, column in (("x", "sample_ids", "sample_id"), ("y", "image_ids", "image_id")):
        key, offset = f"{kind}_path", f"{kind}_row"
        df[key] = df[key].map(lambda p: str(rc.resolve_shard_path(str(p), path.parent)))
        for filename, rows in df.groupby(key, sort=False):
            with safe_open(filename, framework="pt", device="cpu") as f:
                ids = paired.ids(f, idkey)
                idx = rows[offset].to_numpy(dtype=np.int64)
                if (idx.min() < 0 or idx.max() >= len(ids)
                        or [ids[i] for i in idx] != rows[column].tolist()):
                    raise ValueError(f"{offset} does not match {column} in {filename}")
                if kind == "x":
                    field = "x_channel_layout"
                    values = rc.LAYOUT_PO19 if len(paired.ids(f, "channels")) == 19 else rc.LAYOUT_FULL62
                else:
                    field = "source_sha256"
                    sources = json.loads(f.metadata()["source_sha256"])
                    if len(sources) != len(ids):
                        raise ValueError(f"unaligned JPEG hashes in {filename}")
                    values = [sources[i] for i in idx]
                if field in rows and not rows[field].eq(values).all():
                    raise ValueError(f"{field} disagrees with {filename}")
                df.loc[rows.index, field] = values
    if df.groupby("source_sha256").split.nunique().gt(1).any():
        raise ValueError("JPEG content shared across train and validation")
    if "content_group_id" not in df:
        df["content_group_id"] = df.source_sha256
    df["is_fixed_sub01_val"] = df.subject_id.eq("sub-01") & df.split.eq("val")
    with TemporaryDirectory() as tmp:
        # All paths are absolute; no writes to the original cohort or shard directories.
        selected = Path(tmp) / "development.parquet"
        df.to_parquet(selected, index=False)
        store = rc.CohortStore.open(selected)
        model, revision, shape, _ = RELEASES["large"]
        if any(store.y_meta[k] != v for k, v in dict(model=model, revision=revision,
               latent_shape=list(shape), native_transform=NATIVE_TRANSFORM).items()):
            raise ValueError(f"Gate D requires canonical Large native grids, got {store.y_meta}")
        rows, x, y = {}, {}, {}
        dtype = {"F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32}[store.y_meta["dtype"]]
        for k in ("train", "val"):
            idx = store.subset(split=k)
            rows[k] = df.iloc[idx].reset_index(drop=True)
            x[k], y[k] = store.load_x(idx), store.load_y(idx, dtype=dtype)
    return rows, x, y


def _shuffle(rows, seed):
    """Minimum unchanged image labels; still a permutation of *rows* within each subject/run."""
    group = rows.groupby(IDS[:2]).ngroup().to_numpy()
    labels = rows.image_id.to_numpy()
    shuffled = paired.r.shuffled_targets(labels, group, seed)
    perm = np.empty(len(rows), dtype=np.int64)
    perm[np.lexsort((shuffled, group))] = np.lexsort((labels, group))
    return torch.from_numpy(perm)


def _random_bank(x, batch, seed):
    # Unfloored real TRAIN population moments (constant coordinates stay constant).
    ref = x["train"][0].double()
    s, ss = torch.zeros_like(ref), torch.zeros_like(ref)
    for chunk in x["train"].split(batch):
        d = chunk.double() - ref
        s += d.sum(0)
        ss += d.square().sum(0)
    shift = s / len(x["train"])
    mu, sd = (ref + shift).float(), (ss / len(x["train"]) - shift.square()).clamp_min(0).sqrt().float()
    banks = {}
    for stream, k in enumerate(("train", "val")):
        rng = np.random.default_rng(np.random.SeedSequence([seed, stream]))
        banks[k] = torch.empty_like(x[k], dtype=torch.float32, device="cpu")
        for out in banks[k].split(batch):
            out.copy_(torch.from_numpy(rng.standard_normal(tuple(out.shape), dtype=np.float32))).mul_(sd).add_(mu)
    return banks, {"raw_rms": (mu.square() + sd.square()).mean().sqrt().item(),
                   "mean_coordinate_variance": sd.square().mean().item()}


def _tensor_hash(t):
    return hashlib.sha256(memoryview(t.contiguous().view(torch.uint8).numpy())).hexdigest()


def _epoch(model, x, y, order, target_order, batch, device, opt=None):
    model.train(opt is not None)
    totals = torch.zeros(4, dtype=torch.float64, device=device)
    with torch.set_grad_enabled(opt is not None):
        for idx in order.split(batch):
            xb = x[idx].to(device)
            yb = y[idx if target_order is None else target_order[idx]].to(device, torch.float32)
            if opt is not None:
                opt.zero_grad(set_to_none=True)
            delta = model.predict_delta(xb)
            loss, lg, ls = model.regression(delta, yb)
            if opt is not None:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
            values = torch.stack((loss.detach(), lg.detach(), ls.detach(), delta.detach().square().mean()))
            totals += len(idx) * values.double()
    if not torch.isfinite(totals).all():
        raise ValueError("nonfinite epoch metrics")
    total, lg, ls, ms = (totals / len(order)).tolist()
    return dict(n=len(order), loss=total, global_nmse=lg, spatial_nmse=ls, pred_delta_rms=ms**.5)


def load_readout(path, device="cpu"):
    """Standalone trainable bridge: forward(x) is a native Large grid, with its fitted template."""
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata()
        if meta["model"] != "ReconstructionFirstReadout":
            raise ValueError("not a reconstruction-first checkpoint")
        release = meta.get("release")
        if release is not None and release != RELEASES["large"][1]:
            raise ValueError(f"unexpected visual release in checkpoint: {release}")
        kwargs = json.loads(meta["model_kwargs"])
        require_ref_rms = (meta.get("has_ref_rms") == "true")
    model = ReconstructionFirstReadout(**kwargs)
    state = load_file(path, device="cpu")
    if require_ref_rms:
        model.load_state_dict(state, strict=True)
    else:
        incompatible = model.load_state_dict(state, strict=False)
        allowed_missing = {"ref_g", "ref_s"}
        bad_missing = [k for k in incompatible.missing_keys if k not in allowed_missing]
        if bad_missing or incompatible.unexpected_keys:
            raise RuntimeError(
                f"Incompatible readout checkpoint {path}: missing={bad_missing}, unexpected={incompatible.unexpected_keys}"
            )
    return model.to(device).eval()


def _train_mode(out, mode, x, y, perm, recipe, run_id, device):
    checkpoint, curve, marker = (out / mode / n for n in ("best.safetensors", "curve.json", "complete.json"))
    if marker.is_file():
        receipt = json.loads(marker.read_text())
        if (receipt["run_id"] != run_id or receipt["mode"] != mode
                or receipt["checkpoint_sha256"] != sha256_file(checkpoint)
                or receipt["curve_sha256"] != sha256_file(curve)):
            raise ValueError(f"completed {mode} fingerprint mismatch; use a new output directory")
        history = json.loads(curve.read_text())
        if ([e["epoch"] for e in history] != list(range(1, recipe["epochs"] + 1))
                or any(e[k]["n"] != len(y[k]) for k in ("train", "val") for e in history)):
            raise ValueError(f"incomplete {mode} learning curve")
        best = min(history, key=lambda e: e["val"]["spatial_nmse"])
        with safe_open(checkpoint, framework="pt", device="cpu") as f:
            meta = f.metadata()
        if ((receipt["best_epoch"], receipt["best_val_spatial_nmse"]) != (best["epoch"], best["val"]["spatial_nmse"])
                or (meta["mode"], meta["run_id"], int(meta["epoch"]), float(meta["val_spatial_nmse"]))
                != (mode, run_id, best["epoch"], best["val"]["spatial_nmse"])):
            raise ValueError(f"selected {mode} checkpoint disagrees with learning curve")
        print(f"{mode}: verified completed mode, epoch {best['epoch']}", flush=True)
        return receipt
    seed, batch = recipe["seed"], recipe["batch_size"]
    torch.manual_seed(seed)
    model = ReconstructionFirstReadout(**recipe["model_kwargs"])
    init_hash = digest({n: _tensor_hash(p.detach()) for n, p in model.named_parameters()})
    model.to(device)
    # Shuffling only permutes the same set of targets. Never use validation references.
    model.fit_reference(x["train"], y["train"], batch_size=batch)
    opt = torch.optim.AdamW(model.parameters(), lr=recipe["lr"], weight_decay=recipe["weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, recipe["epochs"], eta_min=.05 * recipe["lr"])
    gen = torch.Generator().manual_seed(seed)
    val_order = torch.arange(len(y["val"]))
    history, best = [], float("inf")
    for ep in range(1, recipe["epochs"] + 1):
        order = torch.randperm(len(x["train"]), generator=gen)
        train = _epoch(model, x["train"], y["train"], order, perm, batch, device, opt)
        val = _epoch(model, x["val"], y["val"], val_order, None, batch, device)
        history.append(dict(epoch=ep, lr=opt.param_groups[0]["lr"], order_sha256=_tensor_hash(order),
                            train=train, val=val))
        schedule.step()
        if val["spatial_nmse"] < best:
            best, best_epoch = val["spatial_nmse"], ep
            meta = dict(model="ReconstructionFirstReadout", model_kwargs=json.dumps(recipe["model_kwargs"]),
                        mode=mode, epoch=str(ep), val_spatial_nmse=str(best), selection=SELECTION, run_id=run_id,
                        release=RELEASES["large"][1], channels=json.dumps(rc.PO19_CHANNELS))
            with atomic_path(checkpoint) as tmp:
                save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, tmp, metadata=meta)
        write_json(curve, history)
        print(f"{mode} epoch {ep}/{recipe['epochs']} train Ls={train['spatial_nmse']:.6g} "
              f"val Ls={val['spatial_nmse']:.6g} best={best:.6g}", flush=True)
    receipt = dict(mode=mode, run_id=run_id, init_parameters_sha256=init_hash,
                   best_epoch=best_epoch, best_val_spatial_nmse=best,
                   epochs_trained=len(history), train_presentations=len(history)*len(y["train"]),
                   checkpoint_sha256=sha256_file(checkpoint), curve_sha256=sha256_file(curve))
    write_json(marker, receipt)
    return receipt


def _sample(rows, per_run, seed):
    rng = np.random.default_rng(seed)
    pixels, examples = [], []
    for idx in rows.groupby(IDS[:2], sort=True).indices.values():
        selected = rng.permutation(idx)[:per_run]
        pixels.extend(selected)
        examples.append(int(selected[0]))
    return sorted(pixels), examples


def _position_order(n, seed):
    cycle = np.random.default_rng(seed).permutation(n)
    perm = np.empty_like(cycle)
    perm[cycle] = np.roll(cycle, 1)
    return torch.from_numpy(perm)


def _latent(delta, truth, model):
    t = truth - model.y_mean
    g, s = decompose(delta)
    gt, st = decompose(t)
    spatial = (s - st).square()
    loc = dict(raw_mse=(delta - t).square().mean(1), spatial_mse=spatial.mean(1),
               spatial_nmse=(spatial / model.var_spatial).mean(1))
    metrics = {k: v.mean((1, 2)) for k, v in loc.items()}
    metrics["global_nmse"] = ((g - gt).square() / model.var_global).mean((1, 2, 3))
    metrics.update(paired._residual_metrics(delta, t, 0.))  # remove both template and pooled vector
    for name, a in (("pred_raw", delta + model.y_mean), ("target_raw", truth), ("pred_delta", delta),
                    ("target_delta", t), ("pred_global", g), ("target_global", gt), ("target_spatial", st)):
        metrics[name + "_rms"] = a.square().mean((1, 2, 3)).sqrt()
    return metrics, loc


def _layout(rgb, target, mean_rgb):
    out = paired._pixel_metrics(rgb, target, mean_rgb)

    def edge(v):
        y = rgb_to_luma(v)
        return torch.hypot(F.pad(y.diff(dim=-1), (0, 1)), F.pad(y.diff(dim=-2), (0, 0, 0, 1)))

    for name, transform in (("rgb", lambda x: x), ("luma", rgb_to_luma), ("edge", edge)):
        p, t, m = map(transform, (rgb, target, mean_rgb))
        for side in (2, 4, 8):
            a, b, mu = (F.adaptive_avg_pool2d(v, side) for v in (p, t, m))
            # Per-channel centered residual maps do not reward global colour or the decoder template.
            def local(v):
                v = v - mu
                return decompose(v - v[..., :1, :1])[1].flatten(1)
            out[f"{name}_{side}x{side}_residual_cos"] = F.cosine_similarity(local(a), local(b)).cpu().numpy()
            if name == "edge":
                out[f"edge_{side}x{side}_mae"] = (a - b).abs().mean((1, 2, 3)).cpu().numpy()
    return out


def _decoder(device):
    from huggingface_hub import snapshot_download
    decoder = RecoveryRAE("large", device=device)
    # Pass a local path to diffusers; a missing cached release is an error, never a download.
    local = snapshot_download(decoder.model_id, revision=decoder.revision, local_files_only=True)
    if sha256_file(Path(local) / "diffusion_pytorch_model.safetensors") != decoder.weights_sha256:
        raise ValueError("cached Large decoder weights differ from pinned release")
    decoder.model_id = local
    return decoder


def _frame(rows, mode, metrics):
    values = pd.DataFrame({k: v.detach().cpu().numpy() if torch.is_tensor(v) else v for k, v in metrics.items()},
                          dtype=np.float64)
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError(f"nonfinite {mode} validation metrics")
    return pd.concat([rows[IDS].reset_index(drop=True).assign(mode=mode), values], axis=1)


@torch.inference_mode()
def _evaluate(models, x, random_x, y, rows, args):
    ref = models["real"]
    dev, (h, w) = args.device, y.shape[-2:]
    perm = _position_order(h * w, args.seed).to(dev)
    pixels, examples = _sample(rows, args.pixels_per_run, args.seed)
    evidence = rows[IDS + ["source_sha256"]].assign(pixel=rows.index.isin(pixels), example=rows.index.isin(examples))
    decoder = _decoder(dev)
    mean_raw = decoder.decode_raw(ref.y_mean).float()
    mean_rgb = mean_raw.clamp(0, 1)
    shown = {k: {} for k in ("target", "oracle", *TRAINED, "train_mean")}
    latent, pixel, locations, variance = [], [], {}, {}
    # Coordinate-wise population variance across trials (not variance across channels/patches).
    sums = {}
    for start in range(0, len(rows), args.batch_size):
        sl = slice(start, min(start + args.batch_size, len(rows)))
        t = y[sl].to(dev, torch.float32)
        d = {k: m.predict_delta((random_x if k == "random" else x)[sl].to(dev)) for k, m in models.items()}
        d["train_mean"] = torch.zeros_like(d["real"])
        d["wrong_position"] = d["real"].flatten(2).index_select(2, perm).reshape_as(d["real"])
        for mode, delta in {**d, "target": t - ref.y_mean}.items():
            if mode not in sums:
                sums[mode] = [torch.zeros_like(ref.y_mean[0], dtype=torch.float64) for _ in range(2)]
            sums[mode][0] += delta.sum(0, dtype=torch.float64)
            sums[mode][1] += delta.double().square_().sum(0)
            if mode != "target":
                metrics, loc = _latent(delta, t, ref)
                latent.append(_frame(rows.iloc[sl], mode, metrics))
                for k, v in loc.items():
                    key = (mode, k)
                    locations[key] = locations.get(key, 0) + v.sum(0, dtype=torch.float64).cpu()
        selected = [i for i in pixels if sl.start <= i < sl.stop]
        for off in range(0, len(selected), args.decode_batch_size):
            ix = selected[off:off + args.decode_batch_size]
            take = np.asarray(ix) - sl.start
            target = []
            for i in ix:
                row = rows.iloc[i]
                im, sha = read_stimulus(args.image_dir / f"{row.image_id}.JPEG")
                if sha != row.source_sha256:
                    raise ValueError(f"validation JPEG differs from cached source: {row.image_id}")
                im = im.resize((paired.SIZE, paired.SIZE), Image.Resampling.BICUBIC)
                target.append(torch.from_numpy(np.array(im)).permute(2, 0, 1))
            target = torch.stack(target).to(dev, torch.float32) / 255
            for mode in ("oracle", *d):
                if mode == "train_mean":
                    raw = mean_raw.expand(len(ix), -1, -1, -1)
                else:
                    raw = decoder.decode_raw(t[take] if mode == "oracle" else ref.y_mean + d[mode][take]).float()
                rgb = raw.clamp(0, 1)
                scores = _layout(rgb, target, mean_rgb)
                scores["clipped_fraction"] = ((raw < 0) | (raw > 1)).float().mean((1, 2, 3))
                pixel.append(_frame(rows.iloc[ix], mode, scores))
                for j, i in enumerate(ix):
                    if i in examples and mode in shown:
                        shown[mode][i] = rgb[j].cpu()
                        if mode == "oracle":
                            shown["target"][i] = target[j].cpu()
    for mode, (s, ss) in sums.items():
        variance[mode] = (ss / len(rows) - (s / len(rows)).square()).clamp_min(0).mean().item()
    maps = pd.DataFrame([dict(mode=m, row=i, col=j, **{k: float(locations[m, k][i, j] / len(rows))
                         for k in ("raw_mse", "spatial_mse", "spatial_nmse")})
                         for m in d for i in range(h) for j in range(w)])
    imgs = {k: torch.stack([bank[i] for i in examples]) for k, bank in shown.items()}
    with atomic_path(args.out_dir / "comparison.png") as tmp:
        _save_comparison_grid(tmp, list(range(len(examples))), rows.sample_id.iloc[examples].tolist(),
                              imgs.pop("target"), imgs)
    return pd.concat(latent), pd.concat(pixel), maps, evidence, variance, perm.cpu().tolist()


def _uncertainty(scores, seed):
    """Paired trial-weighted differences; resample entire runs *within* each fixed subject."""
    groups = {k: v.drop(columns="mode").set_index(IDS).sort_index() for k, v in scores.groupby("mode")}
    real, report = groups["real"], []
    for ctrl in CONTROLS:
        if not real.index.equals(groups[ctrl].index):
            raise ValueError(f"unpaired {ctrl} validation rows")
        delta = real - groups[ctrl]
        rng = np.random.default_rng(seed)
        pooled_sum, pooled_n = 0, 0

        def append(scope, mean, draws, n, runs):
            lo, hi = np.quantile(draws, [.025, .975], axis=0)
            report.extend(dict(subject_id=scope, control=ctrl, metric=k, n=int(n), runs=runs,
                               real_minus_control=float(v), lower=float(l), upper=float(u))
                          for k, v, l, u in zip(delta.columns, mean, lo, hi, strict=True))

        for sub, part in delta.groupby(level="subject_id"):
            runs = part.groupby(level="global_run_id")
            count, total = runs.size().to_numpy(), runs.sum().to_numpy()
            k = len(count)
            weights = rng.multinomial(k, np.full(k, 1/k), size=BOOTSTRAPS)
            s, n = weights @ total, (weights @ count)[:, None]
            append(sub, part.mean(), s/n, len(part), k)
            pooled_sum, pooled_n = pooled_sum + s, pooled_n + n
        append("all", delta.mean(), pooled_sum/pooled_n, len(delta), delta.groupby(level=IDS[:2]).ngroups)
    return pd.DataFrame(report)


def _parquet(out, name, frame):
    with atomic_path(out / (name + ".parquet")) as tmp:
        frame.to_parquet(tmp, index=False)


def _train_y_stats(bank, model, batch):
    energy = torch.zeros(3, dtype=torch.float64, device=model.y_mean.device)
    for chunk in bank.split(batch):
        t = chunk.to(model.y_mean)
        g, s = decompose(t - model.y_mean)
        energy += len(t) * torch.stack([a.square().mean(dtype=torch.float64) for a in (t, g, s)])
    raw_ms, vg, vs = (energy / len(bank)).tolist()
    return dict(raw_rms=raw_ms**.5, mean_coordinate_variance=vg+vs, raw_global_variance=vg, raw_spatial_variance=vs)


def run(args):
    rows, x, y = _banks(args.cohort)
    train, val = rows["train"], rows["val"]
    kwargs = dict(n_channels=x["train"].shape[1], n_times=x["train"].shape[2], in_dim=x["train"].shape[3],
                  out_dim=y["train"].shape[1], grid_size=y["train"].shape[2], **BRIDGE)
    recipe = dict(schema=1, seed=args.seed, batch_size=args.batch_size, lr=args.lr, weight_decay=args.weight_decay,
                  epochs=args.epochs, model_kwargs=kwargs, selection=SELECTION, precision="FP32; TF32 off",
                  optimizer="AdamW, cosine to 5% lr, clip norm 1", objective="0.25 global_nmse + spatial_nmse",
                  release=RELEASES["large"][1], channels=list(rc.PO19_CHANNELS), torch=str(torch.__version__),
                  numpy=np.__version__,
                  device=args.device, cohort_sha256=sha256_file(args.cohort),
                  bank_sha256={k: {"x": _tensor_hash(x[k]), "y": _tensor_hash(y[k])} for k in rows},
                  code_sha256={p.name: sha256_file(p) for p in (Path(__file__), Path(rc.__file__),
                               ROOT / "src/mindseye/models/reconstruction_first.py",
                               ROOT / "src/mindseye/models/spatial_readout.py", Path(paired.r.__file__))})
    out, run_id = args.out_dir, digest(recipe)
    run_path, done = out / "recipe.json", out / "complete.json"
    if run_path.exists() and digest(json.loads(run_path.read_text())) != run_id:
        raise ValueError("training recipe/inputs differ; use a new output directory")
    if done.exists() and json.loads(done.read_text()).get("run_id") != run_id:
        raise FileExistsError(f"unrelated completion receipt: {done}")
    write_json(run_path, recipe)
    done.unlink(missing_ok=True)
    perm = _shuffle(train, args.seed)
    _parquet(out, "train_pairs", train[IDS].assign(shuffled_target_sample_id=train.sample_id.iloc[perm.numpy()].to_list(),
                                                  shuffled_target_image_id=train.image_id.iloc[perm.numpy()].to_list()))
    random_x, x_stats = _random_bank(x, args.batch_size, args.seed)
    receipts = {m: _train_mode(out, m, random_x if m == "random" else x, y,
                               perm if m == "shuffled" else None, recipe, run_id, args.device) for m in TRAINED}
    models = {m: load_readout(out / m / "best.safetensors", args.device) for m in TRAINED}
    del x["train"], random_x["train"]
    y_stats = _train_y_stats(y.pop("train"), models["real"], args.batch_size)
    lat, pix, loc, sampling, var, positions = _evaluate(models, x["val"], random_x["val"], y["val"], val, args)
    _parquet(out, "locations", loc)
    _parquet(out, "val_sampling", sampling)
    means = {}
    for name, scores in (("latent", lat), ("pixel", pix)):
        _parquet(out, name + "_trials", scores)
        cols = scores.columns.drop([*IDS, "mode"])
        means[name] = scores.groupby("mode")[cols].mean().T.to_dict()
        by_run = scores.groupby([*IDS[:2], "mode"])
        _parquet(out, name + "_runs", by_run[cols].mean().assign(n=by_run.size()).reset_index())
        _parquet(out, name + "_uncertainty", _uncertainty(scores, args.seed))
    counts = pd.concat([train, val]).groupby(["split", *IDS[:2]]).agg(
        trials=("sample_id", "size"), images=("image_id", "nunique"), content_groups=("content_group_id", "nunique"))
    _parquet(out, "counts", counts.reset_index())
    write_json(done, dict(schema=1, split="val", run_id=run_id, selection=SELECTION, checkpoints=receipts,
               trials={k: len(v) for k, v in rows.items()}, distinct_images={k: v.image_id.nunique() for k, v in rows.items()},
               pixel_trials=int(sampling.pixel.sum()), pixels_per_subject_run=args.pixels_per_run,
               examples=sampling.loc[sampling.example, "sample_id"].tolist(),
               position_permutation=positions, seed=args.seed, bootstrap_draws=BOOTSTRAPS,
               wrong_position="derange only real predicted delta patches; keep train template and global vector",
               layout="channel-wise spatial cosine after removing decoded train-mean template and trial mean; "
                      "edge field = magnitude of forward Rec.601 luma differences",
               uncertainty="95% paired percentile, trial-weighted real minus control, runs resampled within fixed subjects",
               random_control="independent Gaussian train/val using real train coordinate moments; fit on random train",
               unchanged_shuffle_pairs=int((train.image_id.to_numpy() == train.image_id.to_numpy()[perm.numpy()]).sum()),
               train_x=x_stats, train_y=y_stats,
               val_mean_coordinate_variance=var, validation_means=means, gain=1,
               grid="original, true-latent oracle, real EEG, shuffled, random, train mean; display clipping only"))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cohort", "image-dir", "out-dir"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--epochs", type=int, default=12, help="matched epochs per mode (Gate D: 10–16; default 12)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--decode-batch-size", type=int, default=4)
    p.add_argument("--pixels-per-run", type=int, default=16)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=.05)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args(argv)
    if (min(args.epochs, args.batch_size, args.decode_batch_size, args.pixels_per_run) < 1 or args.seed < 0
            or not np.isfinite([args.lr, args.weight_decay]).all() or args.lr <= 0 or args.weight_decay < 0):
        p.error("require positive epochs, batch/subset sizes and learning rate, nonnegative seed and weight decay")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run(args)


if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    raise SystemExit(main())
