#!/usr/bin/env python3
"""Stage 3B: train compact token-to-patch SpatialTokenReadout on frozen UBM -> RAE [768,16,16]."""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from safetensors import safe_open
from safetensors.torch import load_file as load_torch_file, save_file as save_torch_file
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mindseye.cache import digest, sha256_file, write_json
from mindseye.generation.luminance import luminance_grid_loss
from mindseye.generation.rae_backend import LATENT_SHAPE, MODEL_ID, MODEL_REVISION, RaeDecoderBackend
from mindseye.inference import retrieval as r
from mindseye.inference import spatial as sp
from mindseye.models.spatial_readout import SpatialTokenReadout, spatial_latent_loss
from mindseye.portable_eeg import new_directory
from run_ubm_stage3_spatial import ALL_MODES, _decode_grids, _load_target_rgb_tensor, _save_comparison_grid
from score_ubm_retrieval import align, ids


def _select_channels(tokens: np.ndarray, channels: list[str], subset: str) -> torch.Tensor:
    if subset == "po19":
        idx = [channels.index(ch) for ch in r.PARIETO_OCCIPITAL_19]
        return torch.from_numpy(tokens[:, idx, :, :].astype(np.float32))
    if subset == "all62":
        return torch.from_numpy(tokens.astype(np.float32))
    raise ValueError(f"unsupported channel subset: {subset}")


def _load_inputs(manifest: Path, tokens_path: Path, grids_path: Path, subset: str):
    frame = pd.read_parquet(manifest)
    with safe_open(tokens_path, framework="numpy") as f:
        sample_ids = ids(f, "sample_ids")
        channels = ids(f, "channels")
        raw_tokens = f.get_tensor("tokens")
    x = _select_channels(raw_tokens, channels, subset)  # [N, C_eeg, 2, 768]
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


def _train_one(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    *,
    seed: int,
    epochs: int,
    fixed_epochs: int | None,
    batch_size: int,
    lr: float,
    weight_decay: float,
    d_model: int,
    n_layers: int,
    dropout: float,
    w_mse: float,
    w_patch_cos: float,
    w_nce: float,
    device: str,
    pixel_refine_epochs: int = 0,
    pixel_batch_size: int = 16,
    tr_rgb: torch.Tensor | None = None,
    backend: RaeDecoderBackend | None = None,
) -> tuple[SpatialTokenReadout, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)

    model = SpatialTokenReadout(
        n_channels=x_tr.shape[1],
        n_times=x_tr.shape[2],
        in_dim=x_tr.shape[3],
        out_dim=y_tr.shape[1],
        grid_size=y_tr.shape[2],
        d_model=d_model,
        n_heads=8,
        n_layers=n_layers,
        dropout=dropout,
        input_noise_std=0.1,
    ).to(dev)
    model.set_train_stats(x_tr.to(dev), y_tr.float().to(dev))

    x_tr_d = x_tr.to(dev)
    y_tr_d = y_tr.float().to(dev)
    y_mean_d = model.y_mean  # [1, 768, 16, 16]
    d_tr_d = y_tr_d - y_mean_d

    x_va_d = x_va.to(dev)
    y_va_d = y_va.float().to(dev)

    n_epochs = fixed_epochs if fixed_epochs is not None else epochs
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_epochs), eta_min=lr * 0.05)

    best_score = -1e9
    best_epoch = n_epochs
    best_state = None
    history = []

    gen = torch.Generator(device="cpu").manual_seed(seed)
    for ep in range(1, n_epochs + 1):
        model.train()
        perm = torch.randperm(len(x_tr_d), generator=gen)
        ep_loss = 0.0
        n_steps = 0
        for i in range(0, len(perm), batch_size):
            idx = perm[i : i + batch_size].to(dev)
            opt.zero_grad(set_to_none=True)
            dp = model.predict_delta(x_tr_d[idx])
            loss, _ = spatial_latent_loss(dp, d_tr_d[idx], w_mse=w_mse, w_patch_cos=w_patch_cos, w_nce=w_nce)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            n_steps += 1
        sched.step()

        model.eval()
        with torch.inference_mode():
            pred_va = model(x_va_d)
            lm = sp.latent_metrics_batch(pred_va, y_va_d, y_mean_d.squeeze(0))
            v_cos = float(lm["patch_centered_cos"].mean())
            v_spec = float(lm["spatial_specificity"].mean())
            v_nmse = float(lm["normalized_mse"].mean())
            v_rms = float((pred_va - y_mean_d).pow(2).mean().sqrt().item())
        history.append(
            dict(epoch=ep, train_loss=round(ep_loss / max(1, n_steps), 5),
                 val_patch_cos=round(v_cos, 5), val_spec=round(v_spec, 5),
                 val_nmse=round(v_nmse, 5), val_delta_rms=round(v_rms, 4))
        )
        if fixed_epochs is None and v_cos > best_score:
            best_score = v_cos
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})

    # Optional Phase 2: frozen-RAE differentiable pixel + SSIM + 3x3 luminance refinement
    if pixel_refine_epochs > 0:
        if backend is None or tr_rgb is None:
            raise ValueError("pixel_refine_epochs > 0 requires backend and tr_rgb")
        opt2 = torch.optim.AdamW(model.parameters(), lr=lr * 0.25, weight_decay=weight_decay)
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=pixel_refine_epochs, eta_min=lr * 0.02)
        for ep2 in range(1, pixel_refine_epochs + 1):
            model.train()
            perm = torch.randperm(len(x_tr_d), generator=gen)
            ep_l = 0.0
            n_s = 0
            for i in range(0, len(perm), pixel_batch_size):
                idx_cpu = perm[i : i + pixel_batch_size]
                idx = idx_cpu.to(dev)
                opt2.zero_grad(set_to_none=True)
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    dp = model.predict_delta(x_tr_d[idx])
                    l_lat, _ = spatial_latent_loss(dp, d_tr_d[idx], w_mse=w_mse, w_patch_cos=w_patch_cos, w_nce=w_nce)
                    y_hat = y_mean_d + dp
                    img_pred = backend.decode_differentiable(y_hat)
                    img_tgt = tr_rgb[idx_cpu].to(dev, dtype=img_pred.dtype)
                    l_l1 = F.l1_loss(img_pred, img_tgt)
                    l_ssim = 1.0 - sp.ssim_batch(img_pred.float(), img_tgt.float()).mean()
                    l_luma = luminance_grid_loss(img_pred.float(), img_tgt.float(), grid=3)
                    loss = l_lat + 0.5 * l_l1 + 0.5 * l_ssim + 1.0 * l_luma
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt2.step()
                ep_l += float(loss.item())
                n_s += 1
            sched2.step()
            model.eval()
            with torch.inference_mode():
                pred_va = model(x_va_d)
                lm = sp.latent_metrics_batch(pred_va, y_va_d, y_mean_d.squeeze(0))
            history.append(
                dict(epoch=f"pix{ep2}", train_loss=round(ep_l / max(1, n_s), 5),
                     val_patch_cos=round(float(lm["patch_centered_cos"].mean()), 5),
                     val_spec=round(float(lm["spatial_specificity"].mean()), 5),
                     val_nmse=round(float(lm["normalized_mse"].mean()), 5),
                     val_delta_rms=round(float((pred_va - y_mean_d).pow(2).mean().sqrt().item()), 4))
            )

    model.eval()
    return model.cpu(), {"best_epoch": best_epoch, "history": history}


def _recipe(args: argparse.Namespace, cfg: dict) -> dict:
    return {
        "schema": 1,
        "stage": "3b_token_head",
        "seed": int(cfg["seed"]),
        "channel_subset": args.channel_subset,
        "d_model": int(args.d_model),
        "n_layers": int(args.n_layers),
        "dropout": float(args.dropout),
        "epochs": int(args.epochs),
        "pixel_refine_epochs": int(args.pixel_refine_epochs),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "w_mse": float(args.w_mse),
        "w_patch_cos": float(args.w_patch_cos),
        "w_nce": float(args.w_nce),
        "bootstrap_iterations": int(cfg["validation"]["bootstrap_iterations"]),
        "confidence_level": float(cfg["validation"]["confidence_level"]),
        "versions": {k: version(k) for k in ("torch", "numpy", "pandas", "safetensors", "diffusers", "pillow")},
        "implementation": [
            sha256_file(Path(__file__)),
            sha256_file(Path(sp.__file__)),
            sha256_file(Path(__file__).resolve().parents[1] / "src/mindseye/models/spatial_readout.py"),
        ],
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
    models: dict[str, SpatialTokenReadout],
    random_stats: tuple[np.ndarray, np.ndarray],
    recipe: dict,
    hashes: dict,
    image_dir: Path,
    backend: RaeDecoderBackend,
    device: str,
):
    frame, targets, x, grids_bank, _ = data
    ev_mask = frame.split.eq(split).to_numpy()
    rows = frame.loc[ev_mask, ["sample_id", "subject_id", "global_run_id", "image_id"]].copy().reset_index(drop=True)
    blocks = rows.global_run_id.to_numpy()

    dev = torch.device(device)
    y_ev = grids_bank[targets[ev_mask]].float()
    mu_y = models["real"].y_mean.squeeze(0).float().cpu()

    pred_grids: dict[str, torch.Tensor] = {"oracle": y_ev}
    rmean, rstd = random_stats
    for mode in ("real", "shuffled", "random"):
        if mode == "random":
            xx_np = r.random_features(
                (len(rows), int(np.prod(x.shape[1:]))), rmean, rstd, recipe["seed"], split
            ).reshape(len(rows), *x.shape[1:])
            xx = torch.from_numpy(xx_np.astype(np.float32))
        else:
            xx = x[ev_mask]
        m = models[mode].to(dev).eval()
        outs = []
        with torch.inference_mode():
            for i in range(0, len(xx), 128):
                outs.append(m(xx[i : i + 128].to(dev)).cpu())
        pred_grids[mode] = torch.cat(outs, dim=0)
        m.cpu()
    pred_grids["train_mean"] = mu_y.unsqueeze(0).expand_as(y_ev).clone()

    target_rgb = _load_target_rgb_tensor(image_dir, rows.image_id.tolist(), size=(256, 256))
    target_rgb_d = target_rgb.to(dev)

    decoded_rgb: dict[str, torch.Tensor] = {}
    clipped_frac: dict[str, float] = {}
    for mode in ("oracle", "real", "shuffled", "random"):
        imgs, cfrac = _decode_grids(backend, pred_grids[mode], batch_size=64)
        decoded_rgb[mode] = imgs
        clipped_frac[mode] = cfrac
    mean_img, mean_cfrac = _decode_grids(backend, mu_y.unsqueeze(0), batch_size=1)
    decoded_rgb["train_mean"] = mean_img.expand(len(rows), -1, -1, -1).clone()
    clipped_frac["train_mean"] = mean_cfrac

    y_ev_d = y_ev.to(dev)
    mu_y_d = mu_y.to(dev)
    per_mode_arrays: dict[str, dict[str, np.ndarray]] = {}
    summary_by_mode: dict[str, dict[str, float]] = {}
    by_run: dict[str, dict[str, dict[str, float]]] = {}
    collapse_diag: dict[str, dict] = {}
    pooled_2w: dict[str, float] = {}

    for mode in ALL_MODES:
        lm = sp.latent_metrics_batch(pred_grids[mode].to(dev), y_ev_d, mu_y_d)
        pm = sp.pixel_metrics_batch(decoded_rgb[mode].to(dev), target_rgb_d)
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

    rng = np.random.default_rng(recipe["seed"])
    shown_idx: list[int] = []
    for b in np.sort(np.unique(blocks)):
        run_rows = np.flatnonzero(blocks == b)
        shown_idx.extend(sorted(rng.choice(run_rows, size=min(3, len(run_rows)), replace=False).tolist()))
    shown_labels = [f"r{rows.global_run_id.iloc[i]} #{i}\n{rows.image_id.iloc[i]}" for i in shown_idx]
    _save_comparison_grid(out / "comparison_grid.png", shown_idx, shown_labels, target_rgb, decoded_rgb)

    gate_res = sp.gate_stage3(split, summary_by_mode, intervals, collapse_diag["real"], clipped_frac["real"])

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
            "channel_subset": recipe["channel_subset"],
            "pixel_refine_epochs": recipe["pixel_refine_epochs"],
            "inputs_sha256": hashes,
            "summary_by_mode": summary_by_mode,
            "pooled_split_two_way": pooled_2w,
            "real_minus_shuffled": {
                k: intervals["real_minus_shuffled"][k]
                for k in ("patch_centered_cos", "spatial_specificity", "normalized_mse", "ssim", "pixel_pearson_r", "luma_3x3_mae", "luma_3x3_corr")
            },
            "real_minus_train_mean": {
                k: intervals["real_minus_train_mean"][k]
                for k in ("patch_raw_cos", "normalized_mse", "ssim", "pixel_pearson_r", "luma_3x3_mae", "luma_3x3_corr")
            },
        },
    )
    return gate_res


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["validate", "test"])
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--tokens", type=Path, required=True)
    p.add_argument("--grids", type=Path, required=True)
    p.add_argument("--image-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--channel-subset", choices=("po19", "all62"), default="po19")
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--pixel-refine-epochs", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--pixel-batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--w-mse", type=float, default=1.0)
    p.add_argument("--w-patch-cos", type=float, default=0.5)
    p.add_argument("--w-nce", type=float, default=0.25)
    p.add_argument("--device", default="cuda")
    p.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/ubm_nod.yaml")
    a = p.parse_args(argv)

    t0 = time.monotonic()
    cfg = yaml.safe_load(a.config.read_text())
    val_dir = a.out_dir / "validation"
    if a.phase == "test" and (a.out_dir / "test").exists():
        raise FileExistsError(a.out_dir / "test")

    paths = dict(manifest=a.manifest, tokens=a.tokens, grids=a.grids, config=a.config)
    hashes = {k: sha256_file(v) for k, v in paths.items()}
    recipe = _recipe(a, cfg)
    if a.phase == "test":
        lock_id = _verify_lock(val_dir, hashes, recipe)

    data = _load_inputs(a.manifest, a.tokens, a.grids, a.channel_subset)
    device = a.device if (a.device != "cuda" or torch.cuda.is_available()) else "cpu"
    backend = RaeDecoderBackend(model_id=MODEL_ID, device=device, revision=MODEL_REVISION).load()

    frame, targets, x, grids_bank, _ = data
    if a.phase == "validate":
        tr_mask = frame.split.eq("train").to_numpy()
        va_mask = frame.split.eq("val").to_numpy()
        x_tr, x_va = x[tr_mask], x[va_mask]
        y_tr, y_va = grids_bank[targets[tr_mask]], grids_bank[targets[va_mask]]
        blocks_tr = frame.global_run_id.to_numpy()[tr_mask]

        tr_rgb = None
        if a.pixel_refine_epochs > 0:
            tr_image_ids = frame.loc[tr_mask, "image_id"].tolist()
            print(f"[stage3b] loading {len(tr_image_ids)} train JPEGs for pixel refinement...", flush=True)
            tr_rgb = _load_target_rgb_tensor(a.image_dir, tr_image_ids, size=(256, 256))

        flat_tr = x_tr.reshape(len(x_tr), -1).numpy().astype(np.float64)
        rmean, rstd = flat_tr.mean(0), flat_tr.std(0)
        x_rand_tr = torch.from_numpy(
            r.random_features(flat_tr.shape, rmean, rstd, recipe["seed"], "train").reshape(x_tr.shape).astype(np.float32)
        )
        x_rand_va = torch.from_numpy(
            r.random_features((len(x_va), flat_tr.shape[1]), rmean, rstd, recipe["seed"], "val").reshape(x_va.shape).astype(np.float32)
        )
        shuf_perm = r.shuffled_targets(np.arange(len(y_tr)), blocks_tr, recipe["seed"])

        print(f"[stage3b] training REAL ({a.channel_subset}, d={a.d_model}, L={a.n_layers}, ep={a.epochs}, pix_ep={a.pixel_refine_epochs})...", flush=True)
        m_real, info_real = _train_one(
            x_tr, y_tr, x_va, y_va,
            seed=recipe["seed"], epochs=a.epochs, fixed_epochs=None,
            batch_size=a.batch_size, lr=a.lr, weight_decay=a.weight_decay,
            d_model=a.d_model, n_layers=a.n_layers, dropout=a.dropout,
            w_mse=a.w_mse, w_patch_cos=a.w_patch_cos, w_nce=a.w_nce,
            device=device, pixel_refine_epochs=a.pixel_refine_epochs,
            pixel_batch_size=a.pixel_batch_size, tr_rgb=tr_rgb, backend=backend,
        )
        best_ep = int(info_real["best_epoch"])
        print(f"[stage3b] REAL best_epoch={best_ep} (elapsed={time.monotonic()-t0:.1f}s); training SHUF & RAND for {best_ep} epochs...", flush=True)

        tr_rgb_shuf = tr_rgb[shuf_perm] if tr_rgb is not None else None
        m_shuf, info_shuf = _train_one(
            x_tr, y_tr[shuf_perm], x_va, y_va,
            seed=recipe["seed"], epochs=best_ep, fixed_epochs=best_ep,
            batch_size=a.batch_size, lr=a.lr, weight_decay=a.weight_decay,
            d_model=a.d_model, n_layers=a.n_layers, dropout=a.dropout,
            w_mse=a.w_mse, w_patch_cos=a.w_patch_cos, w_nce=a.w_nce,
            device=device, pixel_refine_epochs=a.pixel_refine_epochs,
            pixel_batch_size=a.pixel_batch_size, tr_rgb=tr_rgb_shuf, backend=backend,
        )
        m_rand, info_rand = _train_one(
            x_rand_tr, y_tr, x_rand_va, y_va,
            seed=recipe["seed"], epochs=best_ep, fixed_epochs=best_ep,
            batch_size=a.batch_size, lr=a.lr, weight_decay=a.weight_decay,
            d_model=a.d_model, n_layers=a.n_layers, dropout=a.dropout,
            w_mse=a.w_mse, w_patch_cos=a.w_patch_cos, w_nce=a.w_nce,
            device=device, pixel_refine_epochs=a.pixel_refine_epochs,
            pixel_batch_size=a.pixel_batch_size, tr_rgb=tr_rgb, backend=backend,
        )

        models = {"real": m_real, "shuffled": m_shuf, "random": m_rand}
        ckpt: dict[str, torch.Tensor] = {
            "random_mean": torch.from_numpy(rmean),
            "random_std": torch.from_numpy(rstd),
        }
        for mode, m in models.items():
            for k, v in m.state_dict().items():
                ckpt[f"{mode}.{k}"] = v.detach().cpu().contiguous()

        controls = {
            "seed": recipe["seed"],
            "best_epoch": best_ep,
            "param_count": sum(p.numel() for p in m_real.parameters()),
            "unchanged_fraction": float(np.mean(shuf_perm == np.arange(len(y_tr)))),
            "history_real": info_real["history"],
            "history_shuffled_last": info_shuf["history"][-1],
            "history_random_last": info_rand["history"][-1],
        }

        with new_directory(val_dir) as stage:
            save_torch_file(ckpt, str(stage / "checkpoint.safetensors"))
            write_json(stage / "controls.json", controls)
            _evaluate_split(stage, "val", data, models, (rmean, rstd), recipe, hashes, a.image_dir, backend, device)
            write_json(stage / "lock.json", {"inputs": hashes, "recipe": recipe, "artifacts": _artifacts(stage)})
        print(f"{val_dir / 'lock.json'} (total {time.monotonic()-t0:.1f}s)")
        return 0

    # Locked one-shot test
    ckpt = load_torch_file(str(val_dir / "checkpoint.safetensors"))
    if _verify_lock(val_dir, hashes, recipe) != lock_id:
        raise ValueError("validation lock changed during verification")
    rmean = ckpt["random_mean"].numpy()
    rstd = ckpt["random_std"].numpy()
    models = {}
    for mode in ("real", "shuffled", "random"):
        m = SpatialTokenReadout(
            n_channels=x.shape[1], n_times=x.shape[2], in_dim=x.shape[3],
            out_dim=LATENT_SHAPE[0], grid_size=LATENT_SHAPE[1],
            d_model=a.d_model, n_heads=8, n_layers=a.n_layers, dropout=a.dropout,
        )
        sd = {k.split(".", 1)[1]: v for k, v in ckpt.items() if k.startswith(mode + ".")}
        m.load_state_dict(sd, strict=True)
        models[mode] = m

    out = a.out_dir / "test"
    out.mkdir(exist_ok=False)
    write_json(out / "claim.json", {"validation_lock_sha256": lock_id})
    gate_res = _evaluate_split(out, "test", data, models, (rmean, rstd), recipe, hashes, a.image_dir, backend, device)
    print(out / "gate.json")
    return 0 if gate_res["stage3_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
