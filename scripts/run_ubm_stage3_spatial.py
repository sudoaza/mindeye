#!/usr/bin/env python3
"""Stage 3: prepare spatial RAE grids, validate dual spatial ridge, and run locked one-shot test."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from safetensors import safe_open
from safetensors.torch import load_file as load_torch_file, save_file as save_torch_file
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mindseye.cache import digest, sha256_file, write_json
from mindseye.generation.rae_backend import (
    LATENT_SHAPE,
    MODEL_ID,
    MODEL_REVISION,
    NATIVE_TRANSFORM,
    NOD_PRESENTATION,
    RaeDecoderBackend,
    read_stimulus,
)
from mindseye.inference import retrieval as r
from mindseye.inference import spatial as sp
from mindseye.portable_eeg import new_directory
from score_ubm_retrieval import align, ids
from score_ubm_retrieval_v2 import REPRESENTATIONS, extract_representation

ALL_MODES = ("oracle", "real", "shuffled", "random", "train_mean")


def _resolve_stimulus(image_dir: Path, image_id: str) -> Path:
    p = image_dir / f"{image_id}.JPEG"
    if not p.exists():
        raise FileNotFoundError(f"Missing stimulus JPEG: {p}")
    return p


def _load_target_rgb_tensor(image_dir: Path, image_ids: list[str], size: tuple[int, int] = (256, 256)) -> torch.Tensor:
    """Load ground-truth stimulus images resized bicubically to decoder output geometry [B, 3, H, W] in [0, 1]."""
    arrs = []
    for ident in image_ids:
        with Image.open(_resolve_stimulus(image_dir, ident)) as im:
            rgb = im.convert("RGB").resize(size, Image.Resampling.BICUBIC)
            arrs.append(np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1) / 255.0)
    return torch.from_numpy(np.stack(arrs, axis=0))


def _decode_grids(backend: RaeDecoderBackend, grids: torch.Tensor, batch_size: int = 64) -> tuple[torch.Tensor, float]:
    """Decode [N, 768, 16, 16] through frozen RAE decoder; return clamped [N, 3, 256, 256] and clipped fraction."""
    outs = []
    clipped_total = 0
    elem_total = 0
    with torch.inference_mode():
        for i in range(0, len(grids), batch_size):
            raw = backend.decode_raw(grids[i : i + batch_size]).float().cpu()
            clipped_total += int(((raw < 0.0) | (raw > 1.0)).sum().item())
            elem_total += raw.numel()
            outs.append(raw.clamp(0.0, 1.0))
    return torch.cat(outs, dim=0), float(clipped_total / max(1, elem_total))


def _tensor_to_pil(img: torch.Tensor) -> Image.Image:
    arr = (img.clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr)


def _save_comparison_grid(
    path: Path,
    sample_indices: list[int],
    sample_labels: list[str],
    target_rgb: torch.Tensor,
    decoded: dict[str, torch.Tensor],
) -> None:
    cols = [("Ground Truth", target_rgb), ("RAE Oracle", decoded["oracle"]),
            ("EEG Real", decoded["real"]), ("EEG Shuffled", decoded["shuffled"]),
            ("EEG Random", decoded["random"]), ("Train Mean", decoded["train_mean"])]
    cell = 192
    pad = 4
    header_h = 28
    label_w = 130
    w = label_w + len(cols) * (cell + pad) + pad
    h = header_h + len(sample_indices) * (cell + pad) + pad
    canvas = Image.new("RGB", (w, h), (20, 20, 24))
    draw = ImageDraw.Draw(canvas)

    for c_idx, (title, _) in enumerate(cols):
        x = label_w + pad + c_idx * (cell + pad) + 6
        draw.text((x, 7), title, fill=(235, 235, 240))

    for r_idx, (s_idx, label) in enumerate(zip(sample_indices, sample_labels, strict=True)):
        y = header_h + pad + r_idx * (cell + pad)
        draw.text((6, y + cell // 2 - 6), label, fill=(210, 210, 220))
        for c_idx, (_, imgs) in enumerate(cols):
            x = label_w + pad + c_idx * (cell + pad)
            im = _tensor_to_pil(imgs[s_idx]).resize((cell, cell), Image.Resampling.BICUBIC)
            canvas.paste(im, (x, y))

    canvas.save(path)


def cmd_prepare_grids(args: argparse.Namespace) -> int:
    t0 = time.monotonic()
    frame = pd.read_parquet(args.manifest)
    valid_ids = sorted(frame.loc[frame.valid, "image_id"].unique().tolist())
    if not valid_ids:
        raise ValueError("No valid image_ids in manifest")

    paths = [_resolve_stimulus(args.image_dir, ident) for ident in valid_ids]
    device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    backend = RaeDecoderBackend(model_id=MODEL_ID, device=device, revision=MODEL_REVISION).load()

    grids = torch.empty((len(valid_ids), *LATENT_SHAPE), dtype=torch.float16)
    pooled_check = torch.empty((len(valid_ids), 768), dtype=torch.float32)
    hashes: list[str] = []

    with ThreadPoolExecutor(max_workers=max(1, args.read_workers)) as pool:
        for pos in range(0, len(valid_ids), args.batch_size):
            chunk_paths = paths[pos : pos + args.batch_size]
            batch = list(pool.map(read_stimulus, chunk_paths))
            out = backend.extract_rae_latent([im for im, _ in batch])
            tok = out["tokens"].detach().cpu()
            grids[pos : pos + len(batch)] = tok.to(torch.float16)
            pooled_check[pos : pos + len(batch)] = out["global"].detach().float().cpu()
            hashes.extend(d for _, d in batch)
            done = pos + len(batch)
            if done == len(valid_ids) or done % 1000 < args.batch_size:
                print(f"[prepare-grids] {done}/{len(valid_ids)} ({time.monotonic() - t0:.1f}s)", flush=True)

    max_abs_vs_bank = None
    if args.pooled_bank is not None and args.pooled_bank.exists():
        with safe_open(args.pooled_bank, framework="numpy") as f:
            bank_ids = json.loads(f.metadata()["image_ids"])
            bank_global = f.get_tensor("global")
        idx_map = {s: i for i, s in enumerate(bank_ids)}
        ref = torch.from_numpy(bank_global[[idx_map[s] for s in valid_ids]])
        diff = (pooled_check - ref).abs().max().item()
        max_abs_vs_bank = float(diff)
        if diff > 2e-3:
            raise ValueError(f"Prepared grids pooled mean diverged from verified bank: max_abs={diff:.3e}")
        print(f"[prepare-grids] verified pooled mean vs bank: max_abs={diff:.2e}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "schema": "1",
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "native_transform": NATIVE_TRANSFORM,
        "nod_presentation": json.dumps(NOD_PRESENTATION, sort_keys=True),
        "image_ids": json.dumps(valid_ids),
        "source_sha256": json.dumps(hashes),
        "source_hashes_sha256": digest(hashes),
        "max_abs_vs_pooled_bank": "" if max_abs_vs_bank is None else f"{max_abs_vs_bank:.6e}",
    }
    save_torch_file({"grids": grids}, str(args.output), metadata=meta)
    print(f"Saved {args.output} ({args.output.stat().st_size / 1e6:.1f} MB) in {time.monotonic() - t0:.1f}s")
    return 0


def _load_stage3_inputs(manifest: Path, tokens_path: Path, grids_path: Path, representation: str):
    frame = pd.read_parquet(manifest)
    with safe_open(tokens_path, framework="numpy") as f:
        sample_ids = ids(f, "sample_ids")
        channels = ids(f, "channels")
        raw_tokens = f.get_tensor("tokens")
    x = extract_representation(raw_tokens, channels, representation)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite values in UBM token representation")

    with safe_open(grids_path, framework="pt") as f:
        meta = f.metadata() or {}
        if meta.get("model") != MODEL_ID or meta.get("revision") != MODEL_REVISION:
            raise ValueError(f"Grid bank model/revision mismatch: {meta.get('model')}@{meta.get('revision')}")
        image_ids = ids(f, "image_ids")
        grids = f.get_tensor("grids")  # [N_img, 768, 16, 16] FP16
    if tuple(grids.shape) != (len(image_ids), *LATENT_SHAPE):
        raise ValueError(f"Unexpected grids shape: {tuple(grids.shape)}")
    selected, targets = align(frame, sample_ids, image_ids)
    return selected, targets, x, grids, image_ids


def _recipe_stage3(config_path: Path, representation: str, select_by: str, gain: float) -> dict:
    cfg = yaml.safe_load(config_path.read_text())
    return {
        "schema": 1,
        "stage": 3,
        "seed": int(cfg["seed"]),
        "representation": representation,
        "target": f"decoder-native RAE spatial grid {list(LATENT_SHAPE)} ({MODEL_ID}@{MODEL_REVISION})",
        "alpha_selection": f"6-fold contiguous run-grouped CV strictly inside train ({select_by})",
        "select_by": select_by,
        "gain": float(gain),
        "alphas": [float(a) for a in sp.SPATIAL_ALPHAS],
        "image_disjoint": True,
        "block_by_run": True,
        "control_modes": ["real", "shuffled", "random", "train_mean"],
        "bootstrap_iterations": int(cfg["validation"]["bootstrap_iterations"]),
        "confidence_level": float(cfg["validation"]["confidence_level"]),
        "versions": {k: version(k) for k in ("torch", "numpy", "pandas", "safetensors", "diffusers", "pillow")},
        "implementation": [sha256_file(Path(__file__)), sha256_file(Path(sp.__file__))],
    }


def _artifacts(root: Path) -> dict[str, str]:
    return {
        k: sha256_file(root / k)
        for k in (
            "checkpoint.safetensors",
            "controls.json",
            "predictions.parquet",
            "metrics.json",
            "bootstrap.json",
            "gate.json",
            "comparison_grid.png",
        )
    }


def _verify_lock(root: Path, hashes: dict, recipe: dict) -> str:
    lock = json.loads((root / "lock.json").read_text())
    if lock != {"inputs": hashes, "recipe": recipe, "artifacts": _artifacts(root)}:
        raise ValueError("validation lock mismatch: inputs, recipe, runtime or frozen artifacts changed")
    return digest(lock)


def _evaluate_split(
    out: Path,
    split: str,
    data,
    ckpt: dict[str, torch.Tensor],
    recipe: dict,
    hashes: dict,
    image_dir: Path,
    backend: RaeDecoderBackend,
    device: str,
    gain_probe: bool = False,
):
    frame, targets, x, grids_bank, image_ids = data
    tr_mask = frame.split.eq("train").to_numpy()
    ev_mask = frame.split.eq(split).to_numpy()
    rows = frame.loc[ev_mask, ["sample_id", "subject_id", "global_run_id", "image_id"]].copy().reset_index(drop=True)
    blocks = rows.global_run_id.to_numpy()

    y_tr = grids_bank[targets[tr_mask]]
    y_ev = grids_bank[targets[ev_mask]].float()
    shuf_perm = ckpt["shuffled_perm"].numpy()
    y_tr_shuf = y_tr[shuf_perm]
    mu_y = ckpt["real.train_mean"].float()
    gain = float(recipe["gain"])

    pred_grids: dict[str, torch.Tensor] = {"oracle": y_ev}
    for mode in ("real", "shuffled", "random"):
        xx = (
            x[ev_mask]
            if mode != "random"
            else r.random_features(
                (len(rows), x.shape[1]),
                ckpt["random_mean"].numpy(),
                ckpt["random_std"].numpy(),
                recipe["seed"],
                split,
            )
        )
        sub_model = {k.split(".", 1)[1]: v for k, v in ckpt.items() if k.startswith(mode + ".")}
        y_src = y_tr_shuf if mode == "shuffled" else y_tr
        pred_grids[mode] = sp.predict_spatial_dual(sub_model, xx, y_src, gain=gain, device=device)

    pred_grids["train_mean"] = mu_y.unsqueeze(0).expand_as(y_ev).clone()

    # Load ground-truth RGB 256x256 images once for exact pixel & luminance evaluation
    ev_image_ids = rows.image_id.tolist()
    target_rgb = _load_target_rgb_tensor(image_dir, ev_image_ids, size=(256, 256))

    # Decode through frozen RAE decoder (only 1 decode needed for constant train_mean!)
    decoded_rgb: dict[str, torch.Tensor] = {}
    clipped_frac: dict[str, float] = {}
    for mode in ("oracle", "real", "shuffled", "random"):
        imgs, cfrac = _decode_grids(backend, pred_grids[mode], batch_size=64)
        decoded_rgb[mode] = imgs
        clipped_frac[mode] = cfrac
    mean_img, mean_cfrac = _decode_grids(backend, mu_y.unsqueeze(0), batch_size=1)
    decoded_rgb["train_mean"] = mean_img.expand(len(rows), -1, -1, -1).clone()
    clipped_frac["train_mean"] = mean_cfrac

    per_mode_arrays: dict[str, dict[str, np.ndarray]] = {}
    summary_by_mode: dict[str, dict[str, float]] = {}
    by_run: dict[str, dict[str, dict[str, float]]] = {}
    collapse_diag: dict[str, dict] = {}
    pooled_2w: dict[str, float] = {}

    for mode in ALL_MODES:
        lm = sp.latent_metrics_batch(pred_grids[mode], y_ev, mu_y)
        pm = sp.pixel_metrics_batch(decoded_rgb[mode], target_rgb)
        merged = {**lm, **pm}
        per_mode_arrays[mode] = merged
        summary_by_mode[mode] = {
            **{k: float(np.mean(v)) for k, v in merged.items()},
            "clipped_fraction": clipped_frac[mode],
        }
        collapse_diag[mode] = sp.latent_collapse_diagnostics(pred_grids[mode], mu_y)
        pooled_2w[mode] = sp.pooled_split_two_way(pred_grids[mode], y_ev, mu_y) if mode != "train_mean" else 0.5
        by_run[mode] = {
            str(b): {k: float(np.mean(v[blocks == b])) for k, v in merged.items()}
            for b in np.unique(blocks)
        }
        for k in ("patch_centered_cos", "patch_raw_cos", "spatial_specificity", "normalized_mse", "ssim", "pixel_mae", "pixel_pearson_r", "luma_3x3_mae"):
            rows[f"{mode}_{k}"] = merged[k]

    intervals = sp.summarize_paired_controls(
        per_mode_arrays,
        blocks,
        iterations=recipe["bootstrap_iterations"],
        confidence=recipe["confidence_level"],
        seed=recipe["seed"],
    )

    # Diagnostic gain probe on validation only (inspects raw vs scaled amplitude without affecting locked model)
    gain_diag = None
    if gain_probe and split == "val":
        gain_diag = {}
        delta_real = pred_grids["real"] - mu_y.unsqueeze(0)
        for g in (1.0, 2.0, 3.0, 5.0):
            cand = mu_y.unsqueeze(0) + (g / gain) * delta_real
            lm_g = sp.latent_metrics_batch(cand, y_ev, mu_y)
            imgs_g, cf_g = _decode_grids(backend, cand, batch_size=64)
            pm_g = sp.pixel_metrics_batch(imgs_g, target_rgb)
            gain_diag[f"{g:g}"] = {
                "patch_centered_cos": float(lm_g["patch_centered_cos"].mean()),
                "patch_raw_cos": float(lm_g["patch_raw_cos"].mean()),
                "normalized_mse": float(lm_g["normalized_mse"].mean()),
                "ssim": float(pm_g["ssim"].mean()),
                "pixel_mae": float(pm_g["pixel_mae"].mean()),
                "pixel_pearson_r": float(pm_g["pixel_pearson_r"].mean()),
                "luma_3x3_mae": float(pm_g["luma_3x3_mae"].mean()),
                "luma_3x3_corr": float(pm_g["luma_3x3_corr"].mean()),
                "clipped_fraction": cf_g,
            }

    # Non-cherry-picked seeded 12-sample comparison montage (3 per held-out run)
    rng = np.random.default_rng(recipe["seed"])
    shown_idx: list[int] = []
    for b in np.sort(np.unique(blocks)):
        run_rows = np.flatnonzero(blocks == b)
        chosen = sorted(rng.choice(run_rows, size=min(3, len(run_rows)), replace=False).tolist())
        shown_idx.extend(chosen)
    shown_labels = [f"r{rows.global_run_id.iloc[i]} #{i}\n{rows.image_id.iloc[i]}" for i in shown_idx]
    _save_comparison_grid(out / "comparison_grid.png", shown_idx, shown_labels, target_rgb, decoded_rgb)

    gate_res = sp.gate_stage3(
        split,
        summary_by_mode,
        intervals,
        collapse_diag["real"],
        clipped_frac["real"],
    )

    rows.to_parquet(out / "predictions.parquet", index=False)
    write_json(
        out / "metrics.json",
        dict(
            split=split,
            queries=len(rows),
            by_mode=summary_by_mode,
            by_run=by_run,
            pooled_split_two_way=pooled_2w,
            collapse=collapse_diag,
            gain_diagnostic=gain_diag,
            shown_sample_ids=[rows.sample_id.iloc[i] for i in shown_idx],
            shown_image_ids=[rows.image_id.iloc[i] for i in shown_idx],
        ),
    )
    write_json(out / "bootstrap.json", intervals)
    write_json(
        out / "gate.json",
        {
            **gate_res,
            "queries": len(rows),
            "heldout_runs": len(np.unique(blocks)),
            "representation": recipe["representation"],
            "selected_alpha": float(ckpt["real.alpha"].item()),
            "gain": gain,
            "inputs_sha256": hashes,
            "summary_by_mode": summary_by_mode,
            "pooled_split_two_way": pooled_2w,
            "real_minus_shuffled": {
                k: intervals["real_minus_shuffled"][k]
                for k in ("patch_centered_cos", "spatial_specificity", "normalized_mse", "ssim", "pixel_pearson_r", "luma_3x3_mae")
            },
            "real_minus_train_mean": {
                k: intervals["real_minus_train_mean"][k]
                for k in ("patch_raw_cos", "normalized_mse", "ssim", "pixel_pearson_r", "luma_3x3_mae")
            },
        },
    )
    return gate_res


def cmd_validate_or_test(args: argparse.Namespace) -> int:
    t0 = time.monotonic()
    root = args.out_dir if args.out_dir is not None else args.manifest.resolve().parent / "stage3-spatial"
    val_dir = root / "validation"
    if args.cmd == "test" and (root / "test").exists():
        raise FileExistsError(root / "test")

    paths = dict(manifest=args.manifest, tokens=args.tokens, grids=args.grids, config=args.config)
    hashes = {k: sha256_file(v) for k, v in paths.items()}
    recipe = _recipe_stage3(args.config, args.representation, args.select_by, args.gain)
    if args.cmd == "test":
        lock_id = _verify_lock(val_dir, hashes, recipe)

    data = _load_stage3_inputs(args.manifest, args.tokens, args.grids, args.representation)
    if hashes != {k: sha256_file(v) for k, v in paths.items()}:
        raise ValueError("inputs changed during verification")

    device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    backend = RaeDecoderBackend(model_id=MODEL_ID, device=device, revision=MODEL_REVISION).load()

    if args.cmd == "validate":
        frame, targets, x, grids_bank, _ = data
        tr_mask = frame.split.eq("train").to_numpy()
        x_tr = x[tr_mask]
        y_tr = grids_bank[targets[tr_mask]]
        blocks_tr = frame.global_run_id.to_numpy()[tr_mask]

        best_alpha, cv_summary = sp.select_spatial_alpha_cv(
            x_tr, y_tr, blocks_tr, alphas=sp.SPATIAL_ALPHAS, n_folds=6, device=device, select_by=args.select_by
        )
        print(f"[stage3-val] selected alpha={best_alpha:g} ({args.select_by}) in {time.monotonic() - t0:.1f}s", flush=True)

        mean_x = x_tr.mean(0, dtype=np.float64)
        std_x = x_tr.std(0, dtype=np.float64)
        shuf_perm = r.shuffled_targets(np.arange(len(y_tr)), blocks_tr, recipe["seed"])

        ckpt: dict[str, torch.Tensor] = {
            "random_mean": torch.from_numpy(mean_x),
            "random_std": torch.from_numpy(std_x),
            "shuffled_perm": torch.from_numpy(shuf_perm.astype(np.int64)),
        }
        for mode in ("real", "shuffled", "random"):
            xx = (
                r.random_features(x_tr.shape, mean_x, std_x, recipe["seed"], "train")
                if mode == "random"
                else x_tr
            )
            yy = y_tr[shuf_perm] if mode == "shuffled" else y_tr
            fitted = sp.fit_spatial_dual_ridge(xx, yy, alpha=best_alpha, device=device)
            for k, v in fitted.items():
                ckpt[f"{mode}.{k}"] = v

        controls = {
            "seed": recipe["seed"],
            "selected_alpha": best_alpha,
            "select_by": args.select_by,
            "cv_summary_by_alpha": cv_summary,
            "shuffled": "permute training spatial grids within global run",
            "unchanged_fraction": float(np.mean(shuf_perm == np.arange(len(y_tr)))),
            "random": "independent Gaussian coordinates matched to training means and SDs",
            "train_queries": len(x_tr),
        }

        with new_directory(val_dir) as stage:
            save_torch_file(ckpt, str(stage / "checkpoint.safetensors"))
            write_json(stage / "controls.json", controls)
            _evaluate_split(
                stage, "val", data, ckpt, recipe, hashes, args.image_dir, backend, device, gain_probe=args.gain_probe
            )
            write_json(stage / "lock.json", {"inputs": hashes, "recipe": recipe, "artifacts": _artifacts(stage)})
        print(val_dir / "lock.json")
        return 0

    # Locked one-shot test
    ckpt = load_torch_file(str(val_dir / "checkpoint.safetensors"))
    if _verify_lock(val_dir, hashes, recipe) != lock_id:
        raise ValueError("validation lock changed during verification")
    out = root / "test"
    out.mkdir(exist_ok=False)
    write_json(out / "claim.json", {"validation_lock_sha256": lock_id})
    gate_res = _evaluate_split(out, "test", data, ckpt, recipe, hashes, args.image_dir, backend, device, gain_probe=False)
    print(out / "gate.json")
    return 0 if gate_res["stage3_passed"] else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pg = sub.add_parser("prepare-grids")
    pg.add_argument("--manifest", type=Path, required=True)
    pg.add_argument("--image-dir", type=Path, required=True)
    pg.add_argument("--output", type=Path, required=True)
    pg.add_argument("--pooled-bank", type=Path, default=None)
    pg.add_argument("--device", default="cuda")
    pg.add_argument("--batch-size", type=int, default=64)
    pg.add_argument("--read-workers", type=int, default=16)

    for name in ("validate", "test"):
        ps = sub.add_parser(name)
        ps.add_argument("--manifest", type=Path, required=True)
        ps.add_argument("--tokens", type=Path, required=True)
        ps.add_argument("--grids", type=Path, required=True)
        ps.add_argument("--image-dir", type=Path, required=True)
        ps.add_argument("--out-dir", type=Path, default=None)
        ps.add_argument("--representation", choices=REPRESENTATIONS, default="po19_flat")
        ps.add_argument("--select-by", choices=("normalized_mse", "patch_centered_cos"), default="normalized_mse")
        ps.add_argument("--gain", type=float, default=1.0)
        ps.add_argument("--gain-probe", action="store_true")
        ps.add_argument("--device", default="cuda")
        ps.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/ubm_nod.yaml")

    args = p.parse_args(argv)
    if args.cmd == "prepare-grids":
        return cmd_prepare_grids(args)
    return cmd_validate_or_test(args)


if __name__ == "__main__":
    raise SystemExit(main())
