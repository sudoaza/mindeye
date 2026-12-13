"""Stage 5 generative conditioning & expanded P2 evaluation (P0.1-P0.3, P0.6, P2).

Audit-corrected design:
1. Excludes the COMPLETE reserved stimulus set from the manifest (including EEG QC-rejected
   identities) before partitioning non-reserved images into disjoint `adapter_train` and
   `adapter_val` splits (`partition_adapter_images`).
2. Computes `target_clip_norm`, `mu`, `sd`, `tr_mean`, `tr_centered_norm` EXCLUSIVELY on
   `adapter_train` images — ZERO held-out evaluation image dependency anywhere in calibration.
3. Persists the reusable image-only adapter (`--adapter-dir`) via `save_image_only_adapter`,
   or reuses an existing exported `--adapter-dir` (e.g. for Frozen vs LoRA comparison or NOD).
4. Evaluates across `n_eval` reserved images × `n_seeds` generation seeds using:
   - CLIP ViT-H-14 semantic correspondence
   - Meta DINOv2-Large layer-16 semantic correspondence
   - Independent ConvNeXt-Base (ImageNet) semantic correspondence (never used in training!)
   - Spatial appearance fidelity: luminance, RGB, Sobel edge, and 4x4 coarse layout
   - Paired bootstrap 95% confidence intervals resampling image identities
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from safetensors.numpy import load_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mindseye.cache import atomic_path, digest
from mindseye.datasets.recordings import RecordingManifest
from mindseye.generation.rae_backend import read_stimulus
from mindseye.stage4_eval import sattolo_derangement
from mindseye.stage4_gen import (
    IPAdapterSDXLGenerator,
    correspondence_metrics,
    render_comparison_grid,
)
from mindseye.stage5_eval import average_predictions_by_stimulus
from mindseye.stage5_gen import (
    LoadedImageOnlyAdapter,
    encode_independent_convnext,
    fit_image_only_adapter,
    paired_bootstrap_ci,
    partition_adapter_images,
    save_image_only_adapter,
    spatial_appearance_metrics,
)
from mindseye.stage5_targets import extract_meta_dinov2_targets, load_rae_large_targets


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 5 UBM-conditioned generation & expanded P2 evaluation")
    p.add_argument("--stage5-artifact-dir", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--adapter-dir", type=Path, required=True, help="Exported reusable image-only adapter dir")
    p.add_argument("--reuse-adapter", action="store_true", help="Load existing --adapter-dir instead of training")
    p.add_argument("--atm-train-pt", type=Path, default=None, help="Precomputed 16540 CLIP ViT-H bank (THINGS training)")
    p.add_argument("--visual-cache", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--output-json", type=Path, required=True)
    p.add_argument("--output-grid", type=Path, required=True)
    p.add_argument("--fixed-image-ids-json", type=Path, default=None)
    p.add_argument("--n-eval", type=int, default=64)
    p.add_argument("--n-seeds", type=int, default=3)
    p.add_argument("--n-grid", type=int, default=8)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--ip-scale", type=float, default=1.0)
    p.add_argument("--image-size", type=int, default=512)
    p.add_argument("--adapter-epochs", type=int, default=80)
    p.add_argument("--corrupt-prob", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=20260501)
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


def _complete_reserved_ids(manifest: RecordingManifest, holdout: str, val_h_ids: list[str]) -> list[str]:
    """Return the COMPLETE reserved image set from manifest BEFORE EEG quality exclusions (P0.2)."""
    reserved = {t.image_id for t in manifest.trials if t.split == "val" and t.image_id is not None}
    if "/" in holdout:
        ses, run = holdout.split("/", 1)
        reserved |= {
            t.image_id
            for t in manifest.trials
            if t.session_id == ses and t.run_id == run and t.image_id is not None
        }
    reserved |= set(val_h_ids)
    return sorted(reserved)


def _score_images(
    gen: IPAdapterSDXLGenerator,
    gen_images: list[Image.Image],
    orig_images: list[Image.Image],
    orig_clip: torch.Tensor,
    orig_meta_dino: torch.Tensor,
    orig_convnext: torch.Tensor,
    device: str,
) -> dict[str, Any]:
    from torchvision import transforms
    from transformers import AutoImageProcessor, Dinov2Model

    gen_clip = gen.encode_clip_vith(gen_images)
    clip_m = correspondence_metrics(gen_clip, orig_clip)

    dev = torch.device(device)
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-large", do_rescale=False)
    dino = Dinov2Model.from_pretrained("facebook/dinov2-large").to(dev).eval()
    to_t = transforms.ToTensor()
    feats = []
    with torch.inference_mode():
        for i in range(0, len(gen_images), 16):
            batch = [to_t(im.convert("RGB")).float() for im in gen_images[i : i + 16]]
            inp = proc(images=batch, return_tensors="pt")
            inp["pixel_values"] = inp["pixel_values"].nan_to_num(0.0).to(dev)
            out = dino(**inp, output_hidden_states=True)
            feats.append(out.hidden_states[16].mean(dim=1).float().cpu())
    gen_dino = torch.cat(feats, dim=0)
    dino_m = correspondence_metrics(gen_dino, orig_meta_dino)
    del dino
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    gen_conv = encode_independent_convnext(gen_images, device=device)
    conv_m = correspondence_metrics(gen_conv, orig_convnext)
    spatial_m = spatial_appearance_metrics(gen_images, orig_images)
    return {
        "clip_vith14": clip_m,
        "meta_dinov2_l16": dino_m,
        "independent_convnext_base": conv_m,
        "spatial_appearance": spatial_m,
    }


def _aggregate_multiseed(seed_runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-seed metrics into mean, per-image mean cosine/corr, and std across seeds."""
    agg: dict[str, Any] = {"n_seeds": len(seed_runs)}
    for family in ("clip_vith14", "meta_dinov2_l16", "independent_convnext_base"):
        pair_vals = [r[family]["pairwise_identification"] for r in seed_runs]
        cos_vals = [r[family]["mean_cosine"] for r in seed_runs]
        diff_vals = [r[family]["matched_minus_mismatched"] for r in seed_runs]
        per_img = np.mean([r[family]["per_image_cosine"] for r in seed_runs], axis=0)
        agg[family] = {
            "mean_cosine": float(np.mean(cos_vals)),
            "std_cosine": float(np.std(cos_vals)),
            "pairwise_identification": float(np.mean(pair_vals)),
            "std_pairwise": float(np.std(pair_vals)),
            "matched_minus_mismatched": float(np.mean(diff_vals)),
            "per_image_cosine": [float(v) for v in per_img],
        }
    agg["spatial_appearance"] = {}
    for sk in ("luminance", "rgb", "sobel_edge", "coarse_4x4_layout"):
        pair_vals = [r["spatial_appearance"][sk]["pairwise_identification"] for r in seed_runs]
        corr_vals = [r["spatial_appearance"][sk]["mean_corr"] for r in seed_runs]
        diff_vals = [r["spatial_appearance"][sk]["matched_minus_mismatched"] for r in seed_runs]
        per_img = np.mean([r["spatial_appearance"][sk]["per_image_corr"] for r in seed_runs], axis=0)
        agg["spatial_appearance"][sk] = {
            "mean_corr": float(np.mean(corr_vals)),
            "pairwise_identification": float(np.mean(pair_vals)),
            "matched_minus_mismatched": float(np.mean(diff_vals)),
            "per_image_corr": [float(v) for v in per_img],
        }
    return agg


def main() -> None:
    args = parse_args()
    meta = json.loads((args.stage5_artifact_dir / "metadata.json").read_text())
    preds = load_file(str(args.stage5_artifact_dir / "predictions.safetensors"))

    val_h_ids = meta["val_holdout_image_ids"]
    val_m_ids = meta["val_multirep_image_ids"]
    val_h_native = preds["val_holdout_native"]
    val_m_native = preds["val_multirep_native"]

    avg_m_native, avg_m_ids, rep_counts = average_predictions_by_stimulus(val_m_native, val_m_ids)
    h_by_id = {iid: val_h_native[i] for i, iid in enumerate(val_h_ids)}
    m_by_id = {iid: avg_m_native[i] for i, iid in enumerate(avg_m_ids)}

    manifest = RecordingManifest.read(args.manifest)
    image_map: dict[str, str] = {}
    for t in manifest.trials:
        if t.image_id is not None and t.image_path is not None:
            image_map.setdefault(t.image_id, t.image_path)
    all_image_ids = sorted(image_map)
    target_kind = meta["target"]

    gen = IPAdapterSDXLGenerator(device=args.device)
    generator_config = {
        "model": "stabilityai/sdxl-turbo",
        "ip_adapter": "h94/IP-Adapter (sdxl_models/ip-adapter_sdxl_vit-h.safetensors)",
        "steps": args.steps,
        "ip_scale": args.ip_scale,
        "size": args.image_size,
    }

    if args.reuse_adapter and (args.adapter_dir / "adapter_config.json").is_file():
        adapter = LoadedImageOnlyAdapter(args.adapter_dir, device=args.device)
        print(
            f"[stage5-gen] reused persisted adapter {args.adapter_dir} "
            f"(target_clip_norm={adapter.target_clip_norm:.3f} from training images)",
            flush=True,
        )
    else:
        if args.atm_train_pt is None:
            raise ValueError("--atm-train-pt is required when training a new image-only adapter")
        complete_reserved = _complete_reserved_ids(manifest, meta.get("holdout", ""), val_h_ids)
        adapter_train_ids, adapter_val_ids, reserved_ids = partition_adapter_images(
            all_image_ids, complete_reserved, val_fraction=0.1, seed=args.seed
        )

        # Load native visual targets for non-reserved adapter partitions
        adapter_pool_ids = sorted(set(adapter_train_ids) | set(adapter_val_ids))
        if target_kind == "meta_dinov2":
            raw_pool, _ = extract_meta_dinov2_targets(
                image_map, adapter_pool_ids, args.visual_cache, device=args.device
            )
        else:
            raw_pool, _ = load_rae_large_targets(
                image_map, adapter_pool_ids, args.visual_cache, device=args.device
            )

        atm_bank = torch.load(args.atm_train_pt, map_location="cpu", weights_only=False)
        clip_bank = atm_bank["img_features"].float()
        if len(clip_bank) != len(all_image_ids):
            raise ValueError(f"CLIP bank length {len(clip_bank)} != {len(all_image_ids)}")
        clip_by_id = {iid: clip_bank[i].numpy() for i, iid in enumerate(all_image_ids)}

        # P0.1: Calibrate IP-Adapter CLIP embedding norm EXCLUSIVELY on training images!
        rng_cal = np.random.default_rng(args.seed)
        cal_ids = rng_cal.choice(adapter_train_ids, size=min(256, len(adapter_train_ids)), replace=False).tolist()
        cal_imgs = [read_stimulus(Path(image_map[iid]))[0].convert("RGB") for iid in cal_ids]
        cal_clip = gen.encode_clip_vith(cal_imgs)
        train_clip_norm = float(cal_clip.norm(dim=-1).mean().item())

        x_tr = np.stack([raw_pool[i] for i in adapter_train_ids], axis=0)
        y_tr = np.stack([clip_by_id[i] for i in adapter_train_ids], axis=0)
        x_va = np.stack([raw_pool[i] for i in adapter_val_ids], axis=0)
        y_va = np.stack([clip_by_id[i] for i in adapter_val_ids], axis=0)

        fitted = fit_image_only_adapter(
            x_tr,
            y_tr,
            x_va,
            y_va,
            target_clip_norm=train_clip_norm,
            device=args.device,
            epochs=args.adapter_epochs,
            corrupt_prob=args.corrupt_prob,
            seed=args.seed,
        )
        partition_meta = {
            "n_adapter_train": len(adapter_train_ids),
            "n_adapter_val": len(adapter_val_ids),
            "n_complete_reserved_excluded": len(reserved_ids),
            "adapter_train_digest": digest(adapter_train_ids),
            "adapter_val_digest": digest(adapter_val_ids),
            "reserved_digest": digest(reserved_ids),
            "n_norm_calibration_train_images": len(cal_ids),
        }
        save_image_only_adapter(
            args.adapter_dir,
            fitted,
            target_kind=target_kind,
            generator_config=generator_config,
            partition_meta=partition_meta,
        )
        adapter = LoadedImageOnlyAdapter(args.adapter_dir, device=args.device)
        print(
            f"[stage5-gen] trained & exported adapter -> {args.adapter_dir} | "
            f"adapter_val cos={fitted['val_cosine']:.4f} pair={fitted['val_pairwise']*100:.2f}% "
            f"top1={fitted['val_top1']*100:.2f}% | train_clip_norm={train_clip_norm:.3f} "
            f"(excluded {len(reserved_ids)} complete reserved IDs)",
            flush=True,
        )

    # Select fixed reserved evaluation cohort
    eligible = sorted(set(h_by_id) & set(m_by_id))
    if args.fixed_image_ids_json is not None and args.fixed_image_ids_json.is_file():
        ref = json.loads(args.fixed_image_ids_json.read_text())
        ref_eval = ref.get("eval_image_ids") or ref.get("chosen_image_ids") or []
        ref_grid = ref.get("grid_image_ids") or ref_eval[: args.n_grid]
        chosen_ids = [iid for iid in ref_eval if iid in h_by_id and iid in m_by_id]
        if len(chosen_ids) < args.n_eval:
            rng = np.random.default_rng(args.seed)
            extra_pool = [iid for iid in eligible if iid not in set(chosen_ids)]
            extra = sorted(
                rng.choice(extra_pool, size=min(args.n_eval - len(chosen_ids), len(extra_pool)), replace=False).tolist()
            )
            chosen_ids = chosen_ids + extra
        grid_ids = [iid for iid in ref_grid if iid in chosen_ids][: args.n_grid]
    else:
        rng = np.random.default_rng(args.seed)
        chosen_ids = sorted(rng.choice(eligible, size=min(args.n_eval, len(eligible)), replace=False).tolist())
        grid_ids = chosen_ids[: args.n_grid]

    # Extract evaluation target features (for oracle & evaluation scoring only — NEVER used for calibration!)
    if target_kind == "meta_dinov2":
        eval_targets, _ = extract_meta_dinov2_targets(
            image_map, chosen_ids, args.visual_cache, device=args.device
        )
        meta_dino_eval = eval_targets
    else:
        eval_targets, _ = load_rae_large_targets(
            image_map, chosen_ids, args.visual_cache, device=args.device
        )
        meta_dino_eval, _ = extract_meta_dinov2_targets(
            image_map, chosen_ids, args.visual_cache, device=args.device
        )

    orig_images = [read_stimulus(Path(image_map[iid]))[0].convert("RGB") for iid in chosen_ids]
    orig_clip_raw = gen.encode_clip_vith(orig_images)
    orig_meta_dino = torch.from_numpy(np.stack([meta_dino_eval[i] for i in chosen_ids], axis=0)).float()
    orig_convnext = encode_independent_convnext(orig_images, device=args.device)

    true_feat = torch.from_numpy(np.stack([eval_targets[i] for i in chosen_ids], axis=0)).float()
    eeg_single_raw = torch.from_numpy(np.stack([h_by_id[i] for i in chosen_ids], axis=0)).float()
    eeg_avg_raw = torch.from_numpy(np.stack([m_by_id[i] for i in chosen_ids], axis=0)).float()

    perm = sattolo_derangement(len(chosen_ids), seed=args.seed).numpy()
    rng_t = torch.Generator().manual_seed(args.seed)
    rand_feat = (
        adapter.tr_mean
        + torch.nn.functional.normalize(torch.randn(true_feat.shape, generator=rng_t), dim=-1)
        * adapter.tr_centered_norm
    )

    # All conditioning uses the persisted training-only adapter (ZERO eval-image calibration!)
    conditions = {
        "oracle_true_feat": adapter.predict_ip_adapter_embed(true_feat, match_norm=False),
        "eeg_averaged": adapter.predict_ip_adapter_embed(eeg_avg_raw, match_norm=True),
        "eeg_single": adapter.predict_ip_adapter_embed(eeg_single_raw, match_norm=True),
        "shuffled_eeg": adapter.predict_ip_adapter_embed(eeg_avg_raw[perm], match_norm=True),
        "random_cond": adapter.predict_ip_adapter_embed(rand_feat, match_norm=False),
        "unconditional": None,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_by_cond: dict[str, dict[str, Any]] = {}
    images_by_row: dict[str, list[Image.Image]] = {
        "original": [orig_images[chosen_ids.index(iid)] for iid in grid_ids]
    }
    row_order: list[tuple[str, str]] = [("original", "Original")]
    row_subtitles: dict[str, str] = {"original": ""}

    for cname, emb in conditions.items():
        c_dir = args.output_dir / cname
        c_dir.mkdir(parents=True, exist_ok=True)
        seed_runs = []
        first_seed_imgs: list[Image.Image] = []
        for s_idx in range(args.n_seeds):
            imgs: list[Image.Image] = []
            for idx, iid in enumerate(chosen_ids):
                seed_i = args.seed + s_idx * 10000 + idx
                if emb is None:
                    im = gen.generate(
                        None,
                        seed=seed_i,
                        num_inference_steps=args.steps,
                        ip_adapter_scale=0.0,
                        height=args.image_size,
                        width=args.image_size,
                    )
                else:
                    im = gen.generate(
                        emb[idx],
                        seed=seed_i,
                        num_inference_steps=args.steps,
                        ip_adapter_scale=args.ip_scale,
                        height=args.image_size,
                        width=args.image_size,
                    )
                if s_idx == 0:
                    im.save(c_dir / f"{idx:02d}_{iid.replace('/', '_')}.png")
                imgs.append(im)
            if s_idx == 0:
                first_seed_imgs = imgs
            seed_runs.append(
                _score_images(gen, imgs, orig_images, orig_clip_raw, orig_meta_dino, orig_convnext, args.device)
            )
        agg = _aggregate_multiseed(seed_runs)
        results_by_cond[cname] = agg
        print(
            f"[stage5-gen:{cname:16s}] ({args.n_seeds} seeds x n={len(chosen_ids)}) "
            f"CLIP={agg['clip_vith14']['pairwise_identification']*100:.1f}% "
            f"DINO={agg['meta_dinov2_l16']['pairwise_identification']*100:.1f}% "
            f"ConvNeXt={agg['independent_convnext_base']['pairwise_identification']*100:.1f}% | "
            f"Lum={agg['spatial_appearance']['luminance']['pairwise_identification']*100:.1f}% "
            f"RGB={agg['spatial_appearance']['rgb']['pairwise_identification']*100:.1f}% "
            f"Edge={agg['spatial_appearance']['sobel_edge']['pairwise_identification']*100:.1f}% "
            f"4x4={agg['spatial_appearance']['coarse_4x4_layout']['pairwise_identification']*100:.1f}%",
            flush=True,
        )
        label_map = {
            "oracle_true_feat": f"Oracle ({target_kind})",
            "eeg_averaged": "Stage5 EEG (avg)",
            "eeg_single": "Stage5 EEG (1-trial)",
            "shuffled_eeg": "Shuffled EEG",
            "random_cond": "Random feat",
            "unconditional": "Unconditional",
        }
        row_order.append((cname, label_map[cname]))
        row_subtitles[cname] = (
            f"CLIP {agg['clip_vith14']['pairwise_identification']*100:.0f}% "
            f"DINO {agg['meta_dinov2_l16']['pairwise_identification']*100:.0f}% "
            f"CNX {agg['independent_convnext_base']['pairwise_identification']*100:.0f}%"
        )
        images_by_row[cname] = [first_seed_imgs[chosen_ids.index(iid)] for iid in grid_ids]

    # Paired bootstrap 95% CIs (image identity as sampling unit) vs shuffled EEG
    paired_cis: dict[str, dict[str, Any]] = {}
    for cond_k in ("eeg_averaged", "eeg_single"):
        paired_cis[f"{cond_k}_vs_shuffled"] = {
            fam: paired_bootstrap_ci(
                results_by_cond[cond_k][fam]["per_image_cosine"],
                results_by_cond["shuffled_eeg"][fam]["per_image_cosine"],
                seed=args.seed,
            )
            for fam in ("clip_vith14", "meta_dinov2_l16", "independent_convnext_base")
        }
        paired_cis[f"{cond_k}_vs_shuffled"]["spatial_4x4"] = paired_bootstrap_ci(
            results_by_cond[cond_k]["spatial_appearance"]["coarse_4x4_layout"]["per_image_corr"],
            results_by_cond["shuffled_eeg"]["spatial_appearance"]["coarse_4x4_layout"]["per_image_corr"],
            seed=args.seed,
        )

    col_titles = [f"{Path(image_map[iid]).stem[:18]}\n(n={rep_counts.get(iid, 1)})" for iid in grid_ids]
    args.output_grid.parent.mkdir(parents=True, exist_ok=True)
    render_comparison_grid(
        row_order,
        images_by_row,
        col_titles,
        out_path=args.output_grid,
        title=f"Stage 5 ({meta['subject']}, {meta['preset']}, n={len(chosen_ids)} x {args.n_seeds} seeds) -> Persisted Adapter -> SDXL-Turbo",
        row_subtitles=row_subtitles,
    )

    out = {
        "stage": "5_continuation",
        "artifact_dir": str(args.stage5_artifact_dir),
        "adapter_dir": str(args.adapter_dir),
        "adapter_config": adapter.config,
        "preset": meta["preset"],
        "target": target_kind,
        "subject": meta["subject"],
        "duration_s": meta["duration_s"],
        "n_eval": len(chosen_ids),
        "n_seeds": args.n_seeds,
        "eval_image_ids": chosen_ids,
        "grid_image_ids": grid_ids,
        "reps_in_eval": {iid: int(rep_counts.get(iid, 1)) for iid in chosen_ids},
        "generator": {**generator_config, "seed_base": args.seed},
        "conditions": results_by_cond,
        "paired_bootstrap_95ci": paired_cis,
        "grid_path": str(args.output_grid),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(args.output_json) as tmp:
        tmp.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved Stage 5 expanded generation results: {args.output_json} & {args.output_grid}", flush=True)


if __name__ == "__main__":
    main()
