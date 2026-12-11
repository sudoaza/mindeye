#!/usr/bin/env python3
"""Gate E: coarse differentiable appearance fine-tune from a Gate D reconstruction-first checkpoint.

Keeps 0.25 L_global + 1.0 L_spatial and adds train-normalized multiscale luma/RGB regression
through the frozen Large RAE decoder. InfoNCE stays off. Selects on declared val score:
spatial_nmse + (1 - luma_2x2_corr) using a seeded decode subset.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image
from safetensors.torch import save_file
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import train_stage3f_recovery as f
from mindseye.cache import atomic_path, digest, sha256_file, write_json
from mindseye.generation.luminance import rgb_to_luma
from mindseye.generation.rae_backend import read_stimulus

MODES = ("real", "shuffled", "random")
SELECTION = "minimum val.spatial_nmse + (1 - luma_2x2_corr) on seeded decode subset"


def _recipe_id(recipe):
    return digest({k: v for k, v in recipe.items() if k != "scales"}
                  | {"scale_digest": digest(recipe["scales"])})


def _mode_receipt(out, mode, run_id):
    folder = out / mode
    receipt = json.loads((folder / "complete.json").read_text())
    if (receipt["run_id"] != run_id or receipt["mode"] != mode
            or receipt["checkpoint_sha256"] != sha256_file(folder / "best.safetensors")
            or receipt["curve_sha256"] != sha256_file(folder / "curve.json")):
        raise ValueError(f"completed {mode} fingerprint mismatch")
    return receipt


def _appearance_scales(rgb, batch):
    """Train-only mean/var of global + 2x2 luma/RGB descriptors (CPU FP64 accumulate)."""
    keys = ("global_luma", "luma_2x2", "global_rgb", "rgb_2x2")
    sums = {k: None for k in keys}
    ss = {k: None for k in keys}
    n = 0
    for chunk in rgb.split(batch):
        luma = rgb_to_luma(chunk)
        feats = {
            "global_luma": luma.mean((2, 3)),
            "luma_2x2": F.adaptive_avg_pool2d(luma, 2).flatten(1),
            "global_rgb": chunk.mean((2, 3)),
            "rgb_2x2": F.adaptive_avg_pool2d(chunk, 2).flatten(1),
        }
        for k, v in feats.items():
            v64 = v.double()
            sums[k] = v64.sum(0) if sums[k] is None else sums[k] + v64.sum(0)
            ss[k] = v64.square().sum(0) if ss[k] is None else ss[k] + v64.square().sum(0)
        n += len(chunk)
    scales = {}
    for k in keys:
        mean = sums[k] / n
        var = (ss[k] / n - mean.square()).clamp_min(1e-8)
        floor = (var.median() * 1e-4).clamp_min(1e-8)
        scales[k] = {"mean": mean.float(), "var": var.clamp_min(floor).float()}
    return scales


def _appearance_loss(pred, target, scales):
    luma_p, luma_t = rgb_to_luma(pred), rgb_to_luma(target)
    terms = {
        "global_luma": (luma_p.mean((2, 3)), luma_t.mean((2, 3))),
        "luma_2x2": (F.adaptive_avg_pool2d(luma_p, 2).flatten(1), F.adaptive_avg_pool2d(luma_t, 2).flatten(1)),
        "global_rgb": (pred.mean((2, 3)), target.mean((2, 3))),
        "rgb_2x2": (F.adaptive_avg_pool2d(pred, 2).flatten(1), F.adaptive_avg_pool2d(target, 2).flatten(1)),
    }
    total = pred.new_zeros(())
    parts = {}
    for k, (a, b) in terms.items():
        err = ((a - b).square() / scales[k]["var"].to(a)).mean()
        parts[k] = err
        total = total + err
    return total / len(terms), parts


def _load_rgb(rows, image_dir, batch):
    out = torch.empty(len(rows), 3, f.paired.SIZE, f.paired.SIZE)
    for i in range(0, len(rows), batch):
        sl = slice(i, min(i + batch, len(rows)))
        imgs = []
        for _, row in rows.iloc[sl].iterrows():
            im, sha = read_stimulus(image_dir / f"{row.image_id}.JPEG")
            if sha != row.source_sha256:
                raise ValueError(f"JPEG bytes changed: {row.image_id}")
            im = im.resize((f.paired.SIZE, f.paired.SIZE), Image.Resampling.BICUBIC)
            imgs.append(torch.from_numpy(np.array(im)).permute(2, 0, 1))
        out[sl] = torch.stack(imgs).float() / 255
    return out


def _score(model, x, y, rgb, idx, decoder, scales, batch, device):
    model.eval()
    totals = torch.zeros(5, dtype=torch.float64)
    with torch.inference_mode():
        for start in range(0, len(idx), batch):
            take = idx[start:start + batch]
            xb, yb, rb = x[take].to(device), y[take].to(device, torch.float32), rgb[take].to(device)
            delta = model.predict_delta(xb)
            loss, lg, ls = model.regression(delta, yb)
            pred = decoder.decode_differentiable(model.y_mean + delta).float()
            app, parts = _appearance_loss(pred, rb, scales)
            luma_p = F.adaptive_avg_pool2d(rgb_to_luma(pred), 2).flatten(1)
            luma_t = F.adaptive_avg_pool2d(rgb_to_luma(rb), 2).flatten(1)
            corr = F.cosine_similarity(luma_p - luma_p.mean(1, keepdim=True),
                                       luma_t - luma_t.mean(1, keepdim=True)).mean()
            vals = torch.stack((loss.detach(), lg.detach(), ls.detach(), app.detach(), corr.detach())).double().cpu()
            totals += len(take) * vals
    n = len(idx)
    total, lg, ls, app, corr = (totals / n).tolist()
    select = ls + (1.0 - corr)
    return dict(n=n, loss=total, global_nmse=lg, spatial_nmse=ls, appearance=app,
                luma_2x2_corr=corr, select=select)


def _finetune(out, mode, model, x, y, rgb, perm, recipe, decoder, scales, run_id, device):
    marker = out / mode / "complete.json"
    checkpoint = out / mode / "best.safetensors"
    curve = out / mode / "curve.json"
    if marker.is_file():
        return _mode_receipt(out, mode, run_id)
    seed, batch = recipe["seed"], recipe["batch_size"]
    torch.manual_seed(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=recipe["lr"], weight_decay=recipe["weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, recipe["epochs"], eta_min=0.05 * recipe["lr"])
    gen = torch.Generator().manual_seed(seed)
    app_idx = torch.as_tensor(recipe["appearance_train_idx"])
    val_idx = torch.as_tensor(recipe["decode_val_idx"])
    history, best, best_epoch = [], float("inf"), 1
    for ep in range(1, recipe["epochs"] + 1):
        model.train()
        # Phase 1: full-cohort latent residual regression (no decoder).
        order = torch.randperm(len(x["train"]), generator=gen)
        lat_tot = torch.zeros(3, dtype=torch.float64, device=device)
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            xb = x["train"][idx].to(device)
            yb = y["train"][idx if perm is None else perm[idx]].to(device, torch.float32)
            opt.zero_grad(set_to_none=True)
            delta = model.predict_delta(xb)
            lat, lg, ls = model.regression(delta, yb)
            lat.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            lat_tot += len(idx) * torch.stack((lat.detach(), lg.detach(), ls.detach())).double()
        # Phase 2: seeded appearance subset through the frozen decoder.
        app_order = app_idx[torch.randperm(len(app_idx), generator=gen)]
        app_tot = torch.zeros((), dtype=torch.float64, device=device)
        for i in range(0, len(app_order), recipe["decode_batch_size"]):
            idx = app_order[i:i + recipe["decode_batch_size"]]
            xb = x["train"][idx].to(device)
            yb = y["train"][idx if perm is None else perm[idx]].to(device, torch.float32)
            rb = rgb["train"][idx if perm is None else perm[idx]].to(device)
            opt.zero_grad(set_to_none=True)
            delta = model.predict_delta(xb)
            lat, lg, ls = model.regression(delta, yb)
            pred = decoder.decode_differentiable(model.y_mean + delta).float()
            app, _ = _appearance_loss(pred, rb, scales)
            loss = lat + recipe["w_appearance"] * app
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            app_tot += len(idx) * app.detach().double()
        schedule.step()
        train = {k: v for k, v in zip(("loss", "global_nmse", "spatial_nmse"), (lat_tot / len(order)).tolist())}
        train["appearance"] = float((app_tot / len(app_order)).item())
        train_mon = _score(model, x["train"], y["train"], rgb["train"],
                           app_idx if perm is None else perm[app_idx],
                           decoder, scales, recipe["decode_batch_size"], device)
        val = _score(model, x["val"], y["val"], rgb["val"], val_idx, decoder, scales,
                     recipe["decode_batch_size"], device)
        history.append(dict(epoch=ep, lr=opt.param_groups[0]["lr"], train=train,
                            train_subset=train_mon, val=val))
        write_json(curve, history)
        if val["select"] < best:
            best, best_epoch = val["select"], ep
            meta = dict(model="ReconstructionFirstReadout", mode=mode, stage="3g-appearance",
                        epoch=str(ep), select=str(best), selection=SELECTION, run_id=run_id,
                        release=f.RELEASES["large"][1],
                        parent_checkpoint_sha256=recipe["parent"][mode],
                        model_kwargs=json.dumps(recipe["model_kwargs"]))
            with atomic_path(checkpoint) as tmp:
                save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, tmp, metadata=meta)
        print(f"{mode} epoch {ep}/{recipe['epochs']} val Ls={val['spatial_nmse']:.6g} "
              f"luma2={val['luma_2x2_corr']:.4f} select={val['select']:.6g} best={best:.6g}", flush=True)
    receipt = dict(mode=mode, run_id=run_id, best_epoch=best_epoch, best_select=best,
                   checkpoint_sha256=sha256_file(checkpoint), curve_sha256=sha256_file(curve))
    write_json(marker, receipt)
    return receipt


def run(args):
    parent = Path(args.parent)
    parent_complete = json.loads((parent / "complete.json").read_text())
    rows, x, y = f._banks(args.cohort)
    parent_recipe = json.loads((parent / "recipe.json").read_text())
    cohort_sha = sha256_file(args.cohort)
    if parent_recipe["cohort_sha256"] != cohort_sha:
        raise ValueError("appearance fine-tune requires the same cohort as Gate D")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.eval_only:
        recipe = json.loads((out / "recipe.json").read_text())
        run_id = _recipe_id(recipe)
        if (recipe["cohort_sha256"] != cohort_sha or recipe["parent_run_id"] != parent_complete["run_id"]
                or args.seed != recipe["seed"]):
            raise ValueError("evaluation cohort, parent run or seed differs from the training recipe")
        receipts = {m: _mode_receipt(out, m, run_id) for m in MODES}
        models = {m: f.load_readout(out / m / "best.safetensors", args.device) for m in MODES}
        random_x, _ = f._random_bank(x, args.batch_size, args.seed)
        del x["train"], random_x["train"], y["train"]
        lat, pix, loc, sampling, var, positions = f._evaluate(
            models, x["val"], random_x["val"], y["val"], rows["val"], args)
        for name, frame in (("latent_trials", lat), ("pixel_trials", pix), ("locations", loc), ("val_sampling", sampling)):
            f._parquet(out, name, frame)
        f._parquet(out, "latent_uncertainty", f._uncertainty(lat, args.seed))
        f._parquet(out, "pixel_uncertainty", f._uncertainty(pix, args.seed))
        write_json(out / "complete.json", dict(
            schema=1, stage="3g-appearance", run_id=run_id, parent_run_id=parent_complete["run_id"],
            selection=SELECTION, checkpoints=receipts, gain=1,
            trials=parent_complete["trials"], distinct_images=parent_complete["distinct_images"],
            pixel_trials=int(sampling.pixel.sum()), pixels_per_subject_run=args.pixels_per_run,
            validation_means={"latent": lat.groupby("mode").mean(numeric_only=True).to_dict(orient="index"),
                              "pixel": pix.groupby("mode").mean(numeric_only=True).to_dict(orient="index")},
            val_mean_coordinate_variance=var, position_permutation=positions,
            uncertainty=parent_complete["uncertainty"], bootstrap_draws=f.BOOTSTRAPS,
            grid=parent_complete["grid"], eval_only=True,
            recipe_sha256=sha256_file(out / "recipe.json"),
        ))
        print(f"wrote {out / 'complete.json'} (eval-only)", flush=True)
        return 0

    rgb = {
        "train": _load_rgb(rows["train"], args.image_dir, args.decode_batch_size),
        "val": _load_rgb(rows["val"], args.image_dir, args.decode_batch_size),
    }
    scales = _appearance_scales(rgb["train"], args.decode_batch_size)
    appearance_train_idx, _ = f._sample(rows["train"], args.appearance_per_run, args.seed + 17)
    decode_val_idx, _ = f._sample(rows["val"], args.pixels_per_run, args.seed)
    kwargs = parent_recipe["model_kwargs"]
    recipe = dict(
        schema=1, stage="3g-appearance", seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
        decode_batch_size=args.decode_batch_size, lr=args.lr, weight_decay=args.weight_decay,
        w_appearance=args.w_appearance, appearance_per_run=args.appearance_per_run,
        model_kwargs=kwargs, selection=SELECTION,
        appearance_train_idx=[int(i) for i in appearance_train_idx],
        decode_val_idx=[int(i) for i in decode_val_idx],
        parent={m: parent_complete["checkpoints"][m]["checkpoint_sha256"] for m in MODES},
        parent_run_id=parent_complete["run_id"], cohort_sha256=sha256_file(args.cohort),
        scales={k: {sk: sv.tolist() for sk, sv in v.items()} for k, v in scales.items()},
        device=args.device, precision="FP32 decode path; TF32 off",
    )
    run_id = _recipe_id(recipe)
    path = out / "recipe.json"
    if path.exists() and _recipe_id(json.loads(path.read_text())) != run_id:
        raise ValueError("appearance recipe mismatch; use a new output directory")
    write_json(path, recipe)
    (out / "complete.json").unlink(missing_ok=True)

    decoder = f._decoder(args.device)
    # Verify nonzero gradient through frozen decoder once before training.
    probe = f.load_readout(parent / "real" / "best.safetensors", args.device)
    probe.train()
    xb = x["train"][:2].to(args.device).requires_grad_(False)
    rb = rgb["train"][:2].to(args.device)
    delta = probe.predict_delta(xb)
    pred = decoder.decode_differentiable(probe.y_mean + delta).float()
    app, _ = _appearance_loss(pred, rb, {k: {sk: sv.to(args.device) for sk, sv in v.items()} for k, v in scales.items()})
    app.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(probe.parameters(), float("inf"), error_if_nonfinite=True).item()
    if grad_norm <= 0 or any(p.requires_grad for p in decoder.model.parameters()):
        raise ValueError("no gradient reached the bridge through the frozen decoder")
    probe.zero_grad(set_to_none=True)
    scales_dev = {k: {sk: sv.to(args.device) for sk, sv in v.items()} for k, v in scales.items()}
    perm = f._shuffle(rows["train"], args.seed)
    random_x, _ = f._random_bank(x, args.batch_size, args.seed)
    receipts = {}
    for mode in MODES:
        model = f.load_readout(parent / mode / "best.safetensors", "cpu")
        bank_x = random_x if mode == "random" else x
        receipts[mode] = _finetune(out, mode, model, bank_x, y, rgb,
                                   perm if mode == "shuffled" else None, recipe, decoder,
                                   scales_dev, run_id, args.device)
    models = {m: f.load_readout(out / m / "best.safetensors", args.device) for m in MODES}
    del x["train"], random_x["train"], rgb["train"], y["train"]
    lat, pix, loc, sampling, var, positions = f._evaluate(models, x["val"], random_x["val"], y["val"], rows["val"], args)
    for name, frame in (("latent_trials", lat), ("pixel_trials", pix), ("locations", loc), ("val_sampling", sampling)):
        f._parquet(out, name, frame)
    f._parquet(out, "latent_uncertainty", f._uncertainty(lat, args.seed))
    f._parquet(out, "pixel_uncertainty", f._uncertainty(pix, args.seed))
    write_json(out / "complete.json", dict(
        schema=1, stage="3g-appearance", run_id=run_id, parent_run_id=parent_complete["run_id"],
        selection=SELECTION, checkpoints=receipts, gain=1,
        gradient_probe={"appearance_only_bridge_grad_l2": grad_norm},
        trials=parent_complete["trials"], distinct_images=parent_complete["distinct_images"],
        pixel_trials=int(sampling.pixel.sum()), pixels_per_subject_run=args.pixels_per_run,
        validation_means={"latent": lat.groupby("mode").mean(numeric_only=True).to_dict(orient="index"),
                          "pixel": pix.groupby("mode").mean(numeric_only=True).to_dict(orient="index")},
        val_mean_coordinate_variance=var, position_permutation=positions,
        uncertainty=parent_complete["uncertainty"], bootstrap_draws=f.BOOTSTRAPS,
        grid=parent_complete["grid"],
    ))
    print(f"wrote {out / 'complete.json'}", flush=True)
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cohort", "image-dir", "parent", "out-dir"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--decode-batch-size", type=int, default=4)
    p.add_argument("--pixels-per-run", type=int, default=8)
    p.add_argument("--appearance-per-run", type=int, default=16,
                   help="Seeded train images/run used for decoder appearance updates")
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--w-appearance", type=float, default=1.0)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--eval-only", action="store_true",
                   help="Skip training; evaluate existing appearance checkpoints")
    args = p.parse_args(argv)
    if min(args.epochs, args.batch_size, args.decode_batch_size, args.pixels_per_run, args.appearance_per_run) < 1 or args.w_appearance < 0:
        p.error("require positive epochs/batches/subsets and nonnegative appearance weight")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return run(args)


if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    raise SystemExit(main())
