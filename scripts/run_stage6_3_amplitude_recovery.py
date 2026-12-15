#!/usr/bin/env python3
"""Stage 6.3 — Native DINO Amplitude Recovery (Zero Retraining).

Canonical architecture preserved verbatim:
    EEG -> frozen UBM (Stage 6.1 Run A0 LP-LoRA)
        -> frozen Stage 6.2 ReconstructionFirstReadout (R1)
        -> native DINOv2-Large spatial patches [B, 1024, 16, 16]
        -> frozen RecoveryRAE("large").decode_raw() -> RGB image [B, 3, 256, 256]

No CLIP conditioning, SDXL, new networks, or retraining.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw
from safetensors.numpy import load_file as load_safetensors_np
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_stage6_2_native_rae as s62
import train_stage3f_recovery as f3
from mindseye.cache import digest, sha256_file, write_json
from mindseye.datasets.recordings import RecordingManifest
from mindseye.generation.recovery_rae import RELEASES
from mindseye.inference.retrieval import metrics as retrieval_metrics_from_ranks
from mindseye.inference.retrieval import pairwise_two_way, ranks as retrieval_ranks, unit_rows
from mindseye.models.reconstruction_first import ReconstructionFirstReadout, decompose
from mindseye.stage5_gen import encode_independent_convnext
from mindseye.stage6_1_dino import partition_development_images_disjoint
from mindseye.stage6_2_rae import (
    STAGE6_2_EXPECTED_A0_CKPT_SHA256,
    STAGE6_3_AMPLITUDE_GAIN_GRID,
    STAGE6_3_ATTENUATED_ORACLE_ALPHAS,
    BoundNativeRAETargetBank,
    aggregate_per_unique_image,
    apply_scalar_amplitude_gains,
    assert_all_frozen,
    decode_raw_with_stats,
    derange_by_image_id,
    deterministic_seed,
    effective_rank_from_vectors,
    evaluate_stage6_3_verification_gate,
    load_bound_ubm_tokens,
    model_state_dict_sha256,
    paired_image_bootstrap_ci,
    per_image_pairwise_two_way,
    sample_train_matched_random_tokens,
    select_stage6_3_amplitude_gains,
    verify_disjoint_content_hashes,
    verify_official_test_exclusion,
)
from mindseye.stage6_protocol import verify_tensor_cache_sha256


EXPECTED_STAGE6_2_R1_CKPT_SHA256 = (
    "37d11dd1d8ec4a5920887a53b701ed8df6b9e8de40c25bd1c3b5925b3212c10e"
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 6.3 — Native DINO Amplitude Recovery")
    p.add_argument(
        "--neuro-cache-json",
        type=Path,
        default=Path("/workspace/things-eeg2/stage5-neuro-cache/sub-01_ses-04_task-train_run-05_s0_d0.5.json"),
    )
    p.add_argument("--manifest", type=Path, default=Path("/workspace/things-eeg2/dev.jsonl"))
    p.add_argument("--things-root", type=Path, default=None)
    p.add_argument(
        "--stage6-2-dir",
        type=Path,
        default=Path("/workspace/things-eeg2/stage6_2_native_rae"),
    )
    p.add_argument(
        "--a0-artifact-dir",
        type=Path,
        default=Path("/workspace/things-eeg2/stage6_1_recovery/run_a0_incumbent_loss"),
    )
    p.add_argument(
        "--token-cache-dir",
        type=Path,
        default=Path("/workspace/things-eeg2/stage6_2_ubm_tokens"),
    )
    p.add_argument(
        "--rae-cache-dir",
        type=Path,
        default=Path("/tmp/stage6_3_cache/rae_targets"),
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/workspace/things-eeg2/stage6_3_amplitude_recovery"),
    )
    p.add_argument(
        "--cohort-json",
        type=Path,
        default=ROOT / "docs/assets/audit/reconstruction_audit.json",
    )
    p.add_argument("--expected-a0-sha256", type=str, default=STAGE6_2_EXPECTED_A0_CKPT_SHA256)
    p.add_argument("--expected-r1-ckpt-sha256", type=str, default=EXPECTED_STAGE6_2_R1_CKPT_SHA256)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--split-seed", type=int, default=20260501)
    p.add_argument("--calib-sample-count", type=int, default=64)
    p.add_argument("--extra-stage6-2-count", type=int, default=64)
    p.add_argument("--extra-stage6-3-count", type=int, default=436)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--decode-batch-size", type=int, default=32)
    p.add_argument("--bootstrap-draws", type=int, default=2000)
    return p.parse_args(argv)


def _tensor_to_pils(rgb: torch.Tensor) -> list[Image.Image]:
    arr = (rgb.detach().cpu().permute(0, 2, 3, 1).numpy().clip(0.0, 1.0) * 255.0).round().astype(np.uint8)
    return [Image.fromarray(arr[i]) for i in range(len(arr))]


def _load_target_rgb_and_convnext(
    image_ids: Sequence[str],
    image_map: Mapping[str, str],
    device: torch.device,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    tensors = []
    for iid in image_ids:
        _, t256 = s62._load_image_rgb_256(image_map[iid])
        tensors.append(t256)
    target_rgb = torch.stack(tensors, dim=0)
    target_pils = _tensor_to_pils(target_rgb)
    conv_t = encode_independent_convnext(target_pils, device=str(device), batch_size=32).numpy().astype(np.float64)
    conv_t_unit = conv_t / np.maximum(np.linalg.norm(conv_t, axis=1, keepdims=True), 1e-12)
    return target_rgb, conv_t, conv_t_unit


def _score_decoded_rgb(
    *,
    rgb: torch.Tensor,
    target_rgb: torch.Tensor,
    mean_rgb: torch.Tensor,
    conv_target: np.ndarray,
    conv_target_unit: np.ndarray,
    device: torch.device,
    is_constant_mean: bool = False,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    scores = f3._layout(rgb, target_rgb, mean_rgb)
    per_img = {k: np.asarray(v, dtype=np.float64) for k, v in scores.items()}
    n = len(rgb)
    if is_constant_mean:
        cm = encode_independent_convnext(_tensor_to_pils(mean_rgb[:1]), device=str(device), batch_size=1).numpy().astype(np.float64)
        cm = np.repeat(cm, n, axis=0)
        cm_unit = cm / np.maximum(np.linalg.norm(cm, axis=1, keepdims=True), 1e-12)
        conv_cos = (cm_unit * conv_target_unit).sum(axis=1).astype(np.float64)
        conv_2way_arr = np.full(n, 0.5, dtype=np.float64)
        conv_2way_scalar = 0.5
    else:
        cm = encode_independent_convnext(_tensor_to_pils(rgb), device=str(device), batch_size=32).numpy().astype(np.float64)
        cm_unit = cm / np.maximum(np.linalg.norm(cm, axis=1, keepdims=True), 1e-12)
        conv_cos = (cm_unit * conv_target_unit).sum(axis=1).astype(np.float64)
        conv_2way_arr = per_image_pairwise_two_way(cm, conv_target)
        conv_2way_scalar = float(pairwise_two_way(cm, conv_target))

    per_img["convnext_cos"] = conv_cos
    per_img["convnext_2way"] = conv_2way_arr

    keep_keys = (
        "pixel_pearson_r",
        "ssim",
        "pixel_mae",
        "pixel_residual_pearson_r",
        "pixel_residual_normalized_mse",
        "rgb_4x4_residual_cos",
        "luma_4x4_residual_cos",
        "edge_4x4_residual_cos",
        "rgb_2x2_residual_cos",
        "luma_2x2_residual_cos",
        "rgb_8x8_residual_cos",
        "luma_8x8_residual_cos",
        "luma_3x3_corr",
        "convnext_cos",
    )
    summary = {k: float(per_img[k].mean()) for k in keep_keys}
    summary["convnext_pairwise_2way"] = conv_2way_scalar
    summary["convnext_2way_per_image_mean"] = float(conv_2way_arr.mean())
    return summary, per_img


def _predict_subset_deltas(
    *,
    model: ReconstructionFirstReadout,
    x_tokens: torch.Tensor,
    trial_image_ids: Sequence[str],
    target_image_ids: Sequence[str],
    mode: str,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Predict native delta grids `[len(target_image_ids), 1024, 16, 16]` for `first_trial` or `averaged`."""
    if mode not in {"first_trial", "averaged"}:
        raise ValueError(f"Unsupported mode: {mode!r}")
    by_img: dict[str, list[int]] = {}
    for idx, iid in enumerate(trial_image_ids):
        by_img.setdefault(str(iid), []).append(idx)

    missing = [iid for iid in target_image_ids if iid not in by_img]
    if missing:
        raise KeyError(f"Missing {len(missing)} target images in split (sample: {missing[:5]})")

    trial_counts = [len(by_img[iid]) for iid in target_image_ids]
    c, h, w = tuple(int(v) for v in model.y_mean.shape[1:])
    u = len(target_image_ids)
    model.eval()

    if mode == "first_trial":
        sel_idx = torch.tensor([by_img[iid][0] for iid in target_image_ids], dtype=torch.long)
        out = torch.empty((u, c, h, w), dtype=torch.float32, device="cpu")
        with torch.no_grad():
            for start in range(0, u, batch_size):
                stop = min(start + batch_size, u)
                xb = x_tokens[sel_idx[start:stop]].to(device, dtype=torch.float32)
                d = model.predict_delta(xb).float().cpu()
                if not torch.isfinite(d).all():
                    raise ValueError("Nonfinite predicted delta in first_trial subset")
                out[start:stop] = d
        stats = {
            "mode": "first_trial",
            "n_images": u,
            "n_trials_used": u,
            "available_trials_per_image_min": int(min(trial_counts)),
            "available_trials_per_image_mean": float(np.mean(trial_counts)),
            "available_trials_per_image_max": int(max(trial_counts)),
        }
        return out, stats

    # mode == "averaged": average native latent predictions across all trials for each unique image
    flat_indices: list[int] = []
    flat_pos: list[int] = []
    for pos, iid in enumerate(target_image_ids):
        for tidx in by_img[iid]:
            flat_indices.append(tidx)
            flat_pos.append(pos)
    flat_idx_t = torch.tensor(flat_indices, dtype=torch.long)
    sums = torch.zeros((u, c, h, w), dtype=torch.float64, device="cpu")
    counts = np.zeros(u, dtype=np.int64)
    with torch.no_grad():
        for start in range(0, len(flat_indices), batch_size):
            stop = min(start + batch_size, len(flat_indices))
            xb = x_tokens[flat_idx_t[start:stop]].to(device, dtype=torch.float32)
            d = model.predict_delta(xb).double().cpu()
            if not torch.isfinite(d).all():
                raise ValueError("Nonfinite predicted delta in averaged subset")
            for k, pos in enumerate(flat_pos[start:stop]):
                sums[pos] += d[k]
                counts[pos] += 1
    avg = (sums / torch.from_numpy(counts).double().view(u, 1, 1, 1)).float()
    stats = {
        "mode": "averaged",
        "n_images": u,
        "n_trials_used": int(counts.sum()),
        "trials_per_image_min": int(counts.min()),
        "trials_per_image_mean": float(counts.mean()),
        "trials_per_image_max": int(counts.max()),
        "n_multi_trial_images": int((counts >= 2).sum()),
    }
    return avg, stats


def _evaluate_full_gallery_r1_latent(
    *,
    regime_name: str,
    model_r1: ReconstructionFirstReadout,
    x_r1: torch.Tensor,
    trial_image_ids: Sequence[str],
    y_bank: BoundNativeRAETargetBank,
    average_by_image: bool,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    """Consistent first-trial vs all-trial full-gallery latent evaluation for Stage 6.2 R1."""
    ordered_unique_ids = sorted(set(str(i) for i in trial_image_ids))
    d_r1, eval_ids = s62._predict_deltas_for_gallery(
        model=model_r1,
        x_tokens=x_r1,
        trial_image_ids=trial_image_ids,
        average_by_image=average_by_image,
        ordered_unique_ids=ordered_unique_ids,
        batch_size=batch_size,
        device=device,
    )
    eval_y_indices = y_bank.indices_for(eval_ids)
    y_mean_dev = model_r1.y_mean.to(device, dtype=torch.float32)

    keys = (
        "loss",
        "global_nmse",
        "spatial_nmse",
        "global_centered_cos",
        "residual_patch_cos",
        "residual_localization_margin",
        "residual_localization_2way",
        "pred_residual_rms",
        "target_spatial_rms",
        "residual_rms_ratio",
    )
    buf: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    pooled_pred: list[np.ndarray] = []
    pooled_targ: list[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, len(eval_ids), batch_size):
            stop = min(start + batch_size, len(eval_ids))
            t_raw = y_bank.gather_fp32(eval_y_indices[start:stop], device)
            t_delta = t_raw - y_mean_dev
            gt, _ = decompose(t_delta)
            dm = d_r1[start:stop].to(device, dtype=torch.float32)
            lat_m, _ = f3._latent(dm, t_raw, model_r1)
            gm, _ = decompose(dm)
            g_vec = gm.squeeze(-1).squeeze(-1)
            t_vec = gt.squeeze(-1).squeeze(-1)
            pooled_pred.append(g_vec.cpu().numpy())
            pooled_targ.append(t_vec.cpu().numpy())

            gnorm = g_vec.norm(dim=-1)
            tnorm = t_vec.norm(dim=-1).clamp_min(1e-12)
            gcos = torch.where(
                gnorm > 1e-12,
                (g_vec * t_vec).sum(dim=-1) / (gnorm.clamp_min(1e-12) * tnorm),
                torch.zeros_like(gnorm),
            )
            lg = lat_m["global_nmse"]
            ls = lat_m["spatial_nmse"]
            buf["loss"].append((0.25 * lg + ls).cpu().numpy())
            buf["global_nmse"].append(lg.cpu().numpy())
            buf["spatial_nmse"].append(ls.cpu().numpy())
            buf["global_centered_cos"].append(gcos.cpu().numpy())
            buf["residual_patch_cos"].append(lat_m["residual_patch_cos"].cpu().numpy())
            buf["residual_localization_margin"].append(lat_m["residual_localization_margin"].cpu().numpy())
            buf["residual_localization_2way"].append(lat_m["residual_localization_2way"].cpu().numpy())
            buf["pred_residual_rms"].append(lat_m["pred_residual_rms"].cpu().numpy())
            buf["target_spatial_rms"].append(lat_m["target_spatial_rms"].cpu().numpy())
            buf["residual_rms_ratio"].append(
                (lat_m["pred_residual_rms"] / lat_m["target_spatial_rms"].clamp_min(1e-12)).cpu().numpy()
            )

    first_idx_by_img: dict[str, list[int]] = {}
    for idx, iid in enumerate(eval_ids):
        first_idx_by_img.setdefault(iid, []).append(idx)
    first_pos = np.array([first_idx_by_img[iid][0] for iid in ordered_unique_ids], dtype=np.int64)
    img_to_u = {iid: idx for idx, iid in enumerate(ordered_unique_ids)}
    all_u_idx = np.array([img_to_u[iid] for iid in eval_ids], dtype=np.int64)

    pred_mat = np.concatenate(pooled_pred, axis=0)
    targ_mat = np.concatenate(pooled_targ, axis=0)
    pred_first = pred_mat[first_pos]
    targ_unique = targ_mat[first_pos]
    targ_unit = unit_rows(targ_unique)

    first_summary: dict[str, Any] = {}
    all_summary: dict[str, Any] = {}
    for k in keys:
        raw = np.concatenate(buf[k], axis=0).astype(np.float64)
        img_avg = aggregate_per_unique_image(raw, eval_ids, ordered_unique_ids)
        first_summary[k] = float(raw[first_pos].mean())
        all_summary[k] = float(raw.mean())
        all_summary[f"{k}_image_avg"] = float(img_avg.mean())

    er_first = effective_rank_from_vectors(pred_first)
    er_all = effective_rank_from_vectors(pred_mat)
    first_summary["global_effective_rank"] = er_first["entropy_effective_rank"]
    first_summary["global_participation_ratio"] = er_first["participation_ratio"]
    all_summary["global_effective_rank"] = er_all["entropy_effective_rank"]
    all_summary["global_participation_ratio"] = er_all["participation_ratio"]

    r_first, _ = retrieval_ranks(pred_first, targ_unit, np.arange(len(targ_unique)))
    ret_first = retrieval_metrics_from_ranks(r_first)
    first_summary["exact_image_retrieval"] = {
        "n_gallery": len(ordered_unique_ids),
        "n_queries": len(ordered_unique_ids),
        "pairwise_2way": float(pairwise_two_way(pred_first, targ_unique)),
        "top1": float(ret_first["top1"]),
        "top5": float(ret_first["top5"]),
        "top10": float(ret_first["top10"]),
        "mrr": float(ret_first["mrr"]),
        "median_rank": float(np.median(r_first)),
    }
    r_all, _ = retrieval_ranks(pred_mat, targ_unit, all_u_idx)
    ret_all = retrieval_metrics_from_ranks(r_all)
    all_summary["exact_image_retrieval"] = {
        "n_gallery": len(ordered_unique_ids),
        "n_queries": len(eval_ids),
        "top1": float(ret_all["top1"]),
        "top5": float(ret_all["top5"]),
        "top10": float(ret_all["top10"]),
        "mrr": float(ret_all["mrr"]),
        "median_rank": float(np.median(r_all)),
    }

    return {
        "regime": regime_name,
        "average_by_image": bool(average_by_image),
        "n_trials": int(len(trial_image_ids)),
        "n_unique_images": int(len(ordered_unique_ids)),
        "first_trial": first_summary,
        "all_trial": all_summary,
    }


def _render_custom_grid(
    *,
    columns: Sequence[tuple[str, str]],
    decoded_rgb: Mapping[str, torch.Tensor],
    row_indices: Sequence[int],
    row_labels: Sequence[str],
    out_png: Path,
    out_jpg: Path | None = None,
    tile: int = 160,
    pad: int = 4,
    header_h: int = 28,
    label_w: int = 112,
) -> None:
    cols = len(columns)
    rows = len(row_indices)
    width = label_w + cols * tile + (cols + 1) * pad
    height = header_h + rows * tile + (rows + 1) * pad
    canvas = Image.new("RGB", (width, height), (22, 22, 22))
    draw = ImageDraw.Draw(canvas)

    for c_idx, (_, col_title) in enumerate(columns):
        x = label_w + pad + c_idx * (tile + pad) + 4
        draw.text((x, 7), col_title, fill=(240, 240, 240))

    for r_pos, (r_idx, lbl) in enumerate(zip(row_indices, row_labels, strict=True)):
        y = header_h + pad + r_pos * (tile + pad)
        draw.text((6, y + tile // 2 - 6), lbl[:15], fill=(220, 220, 220))
        for c_idx, (m_key, _) in enumerate(columns):
            x = label_w + pad + c_idx * (tile + pad)
            arr = (
                decoded_rgb[m_key][r_idx].permute(1, 2, 0).numpy().clip(0.0, 1.0) * 255.0
            ).round().astype(np.uint8)
            im = Image.fromarray(arr).resize((tile, tile), Image.Resampling.BICUBIC)
            canvas.paste(im, (x, y))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    if out_jpg is not None:
        canvas.save(out_jpg, quality=88, optimize=True)


def _write_512_per_image_csv(
    path: Path,
    verify_ids: Sequence[str],
    cohort_12_set: set[str],
    extra_64_set: set[str],
    modes: Sequence[str],
    per_mode_pix: Mapping[str, Mapping[str, np.ndarray]],
) -> None:
    metric_keys = (
        "pixel_pearson_r",
        "ssim",
        "pixel_residual_pearson_r",
        "edge_4x4_residual_cos",
        "luma_4x4_residual_cos",
        "rgb_4x4_residual_cos",
        "convnext_cos",
        "convnext_2way",
    )
    cols = ["image_id", "cohort"] + [f"{m}__{k}" for m in modes for k in metric_keys]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i, iid in enumerate(verify_ids):
            tag = (
                "historical_12"
                if iid in cohort_12_set
                else ("stage6_2_extra_64" if iid in extra_64_set else "stage6_3_extra_436")
            )
            row = [iid, tag]
            for m in modes:
                for k in metric_keys:
                    row.append(f"{float(per_mode_pix[m][k][i]):.6f}")
            w.writerow(row)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.perf_counter()
    s62._enforce_fp32_no_tf32()
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.rae_cache_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[S6.3] Starting Stage 6.3 Native DINO Amplitude Recovery on device={device} | "
        f"TF32_matmul={torch.backends.cuda.matmul.allow_tf32} "
        f"TF32_cudnn={torch.backends.cudnn.allow_tf32}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 1. Integrity Verification (Neuro Cache, Splits, Authoritative Test Exclusion)
    # ------------------------------------------------------------------
    neuro = json.loads(args.neuro_cache_json.read_text())
    neuro_st_path = Path(neuro["safetensors_path"])
    neuro_sha = verify_tensor_cache_sha256(neuro_st_path, neuro.get("tensor_sha256"), label="neuro cache")

    train_rows = list(neuro["train_rows"])
    val_h_rows = list(neuro["val_holdout_rows"])
    val_m_rows = list(neuro["val_multirep_rows"])
    train_ids = [str(r["image_id"]) for r in train_rows]
    val_h_ids = [str(r["image_id"]) for r in val_h_rows]
    val_m_ids = [str(r["image_id"]) for r in val_m_rows]

    manifest = RecordingManifest.read(args.manifest)
    image_map: dict[str, str] = {}
    for tr in manifest.trials:
        if tr.image_id is not None and tr.image_path is not None:
            image_map.setdefault(str(tr.image_id), str(tr.image_path))
    for r in train_rows + val_h_rows + val_m_rows:
        image_map.setdefault(str(r["image_id"]), str(r["stimulus_path"]))

    dev_all_ids = sorted(set(train_ids) | set(val_h_ids) | set(val_m_ids))
    official_test_report = verify_official_test_exclusion(
        manifest_path=args.manifest,
        dev_image_ids=dev_all_ids,
        neuro_meta=neuro,
        things_root=args.things_root,
    )
    print(
        f"[S6.3:Integrity] Authoritative official test exclusion verified: "
        f"official_test_images={official_test_report['authoritative_official_test_image_count']}, "
        f"overlap={official_test_report['official_test_id_overlap_count']}",
        flush=True,
    )

    splits = partition_development_images_disjoint(
        train_ids,
        select_fraction=0.10,
        calib_fraction=0.10,
        seed=int(args.split_seed),
        forbidden_eval_ids=sorted(set(val_h_ids) | set(val_m_ids)),
    )
    cal_idx = splits["dev_calib_trial_indices"]
    dev_calib_trial_ids = [train_ids[i] for i in cal_idx]

    # Build deterministic cohorts:
    #   - 64 dev_calib images (seed derived via SHA-256 from split_seed)
    #   - 512 validation images: exact 12 historical + 64 Stage 6.2 + 436 additional shared validation IDs
    dev_calib_unique_sorted = sorted(splits["dev_calib_image_ids"])
    rng_cal = np.random.default_rng(deterministic_seed("stage6_3_dev_calib_64", base_seed=int(args.split_seed)))
    cal_pick = sorted(
        rng_cal.choice(len(dev_calib_unique_sorted), size=int(args.calib_sample_count), replace=False).tolist()
    )
    dev_calib_64_ids = [dev_calib_unique_sorted[i] for i in cal_pick]

    audit = json.loads(args.cohort_json.read_text())
    cohort_12_ids = [str(i) for i in audit["cohort_image_ids"]]
    shared_val_ids = sorted(set(val_h_ids) & set(val_m_ids))
    if any(i not in set(shared_val_ids) for i in cohort_12_ids):
        raise ValueError("Historical 12-image cohort not contained in shared validation IDs")

    pool_after_12 = [i for i in shared_val_ids if i not in set(cohort_12_ids)]
    rng_64 = np.random.default_rng(int(args.split_seed))
    idx_64 = sorted(rng_64.choice(len(pool_after_12), size=int(args.extra_stage6_2_count), replace=False).tolist())
    extra_64_ids = [pool_after_12[i] for i in idx_64]
    existing_76_ids = list(cohort_12_ids) + list(extra_64_ids)

    pool_after_76 = [i for i in shared_val_ids if i not in set(existing_76_ids)]
    rng_436 = np.random.default_rng(deterministic_seed("stage6_3_extra_436", base_seed=int(args.split_seed)))
    idx_436 = sorted(rng_436.choice(len(pool_after_76), size=int(args.extra_stage6_3_count), replace=False).tolist())
    extra_436_ids = [pool_after_76[i] for i in idx_436]
    verify_512_ids = list(existing_76_ids) + list(extra_436_ids)
    assert len(verify_512_ids) == 12 + int(args.extra_stage6_2_count) + int(args.extra_stage6_3_count)
    assert len(set(verify_512_ids)) == len(verify_512_ids)

    # Verify zero ID & JPEG content-hash overlap across dev_calib_64 and dev_eval_union
    eval_needed_ids = sorted(set(dev_calib_64_ids) | set(val_h_ids) | set(val_m_ids))
    source_hashes = {iid: sha256_file(image_map[iid]) for iid in eval_needed_ids}
    overlap_report = verify_disjoint_content_hashes(
        {
            "dev_calib_64": dev_calib_64_ids,
            "dev_eval_union": sorted(set(val_h_ids) | set(val_m_ids)),
        },
        source_hashes,
    )
    print(
        f"[S6.3:Cohorts] dev_calib_64={len(dev_calib_64_ids)}, verify_512={len(verify_512_ids)} "
        f"(12 hist + 64 S6.2 + 436 S6.3), zero_overlap=True",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 2. Load & Verify Frozen Stage 6.2 R1 Checkpoint & Bound FP16 UBM Tokens
    # ------------------------------------------------------------------
    r1_dir = args.stage6_2_dir / "r1_a0_lplora"
    r1_ckpt_path = r1_dir / "best.safetensors"
    r1_complete_path = r1_dir / "complete.json"
    r1_receipt = json.loads(r1_complete_path.read_text())
    r1_ckpt_sha = sha256_file(r1_ckpt_path)
    if r1_ckpt_sha != r1_receipt.get("checkpoint_sha256"):
        raise ValueError(f"R1 checkpoint SHA mismatch vs complete.json: {r1_ckpt_sha}")
    if args.expected_r1_ckpt_sha256 and r1_ckpt_sha != args.expected_r1_ckpt_sha256:
        raise ValueError(
            f"R1 checkpoint SHA mismatch: expected {args.expected_r1_ckpt_sha256}, got {r1_ckpt_sha}"
        )
    if r1_receipt["run_binding"]["backbone_checkpoint_sha256"] != args.expected_a0_sha256:
        raise ValueError("R1 backbone checkpoint SHA does not match Stage 6.1 Run A0 identity")

    model_r1 = f3.load_readout(r1_ckpt_path, device=device)
    model_r1.requires_grad_(False).eval()
    assert_all_frozen(model_r1, label="Stage6_2_R1_Readout")
    r1_state_sha_init = model_state_dict_sha256(model_r1)

    tok_manifest_path = args.token_cache_dir / "r1_tokens_fp16.manifest.json"
    if tok_manifest_path.exists():
        tok_saved = json.loads(tok_manifest_path.read_text())
        if tok_saved["binding"]["backbone_checkpoint_sha256"] != args.expected_a0_sha256:
            raise ValueError("Cached R1 UBM tokens backbone SHA mismatch")
        if tok_saved["binding"]["neuro_cache_sha256"] != neuro_sha:
            raise ValueError("Cached R1 UBM tokens neuro_cache_sha256 mismatch")
        tokens_r1, r1_tokens_sha = load_bound_ubm_tokens(
            tok_manifest_path,
            tok_saved["binding"],
            expected_counts={
                "train_fit": len(splits["train_fit_trial_indices"]),
                "dev_select": len(splits["dev_select_trial_indices"]),
                "dev_calib": len(cal_idx),
                "val_holdout": len(val_h_ids),
                "val_multirep": len(val_m_ids),
            },
        )
        tokens_source = "cached_disk"
    else:
        print(
            f"[S6.3:Tokens] Bound R1 UBM token cache not found at {tok_manifest_path}; "
            f"extracting deterministically from frozen A0 LP-LoRA ({args.a0_artifact_dir})...",
            flush=True,
        )
        from safetensors.numpy import load_file as load_safetensors_np

        args.token_cache_dir.mkdir(parents=True, exist_ok=True)
        neuro_st = load_safetensors_np(str(neuro_st_path))
        train_x = torch.from_numpy(neuro_st["train_x"])
        val_h_x = torch.from_numpy(neuro_st["val_holdout_x"])
        val_m_x = torch.from_numpy(neuro_st["val_multirep_x"])
        pos_single = torch.from_numpy(neuro_st["channel_positions_mni_m"]).float()
        x_by_split = {
            "train_fit": train_x[splits["train_fit_trial_indices"]],
            "dev_select": train_x[splits["dev_select_trial_indices"]],
            "dev_calib": train_x[cal_idx],
            "val_holdout": val_h_x,
            "val_multirep": val_m_x,
        }

        def _row_sample_id(r: Mapping[str, Any]) -> str:
            if r.get("sample_id"):
                return str(r["sample_id"])
            rec = r.get("recording_id", [])
            rec_s = "/".join(str(x) for x in rec) if isinstance(rec, (list, tuple)) else str(rec)
            return f"{rec_s}@{r.get('start_sample', '')}:{r.get('onset_sample', '')}"

        split_trial_identities = {
            "train_fit": [(_row_sample_id(train_rows[i]), str(train_rows[i]["image_id"])) for i in splits["train_fit_trial_indices"]],
            "dev_select": [(_row_sample_id(train_rows[i]), str(train_rows[i]["image_id"])) for i in splits["dev_select_trial_indices"]],
            "dev_calib": [(_row_sample_id(train_rows[i]), str(train_rows[i]["image_id"])) for i in cal_idx],
            "val_holdout": [(_row_sample_id(r), str(r["image_id"])) for r in val_h_rows],
            "val_multirep": [(_row_sample_id(r), str(r["image_id"])) for r in val_m_rows],
        }
        prep_meta = neuro.get("preprocessing") or {
            "duration_s": neuro.get("duration_s"),
            "onset_offset_s": neuro.get("onset_offset_s"),
            "frequency_hz": neuro.get("frequency_hz"),
            "holdout": neuro.get("holdout"),
            "subject": neuro.get("subject"),
        }
        preprocessing_digest = digest(prep_meta)
        tokens_r1, tok_meta = s62._extract_or_load_ubm_tokens(
            backbone_name="r1",
            a0_artifact_dir=args.a0_artifact_dir,
            expected_a0_sha256=args.expected_a0_sha256,
            x_by_split=x_by_split,
            pos_single=pos_single,
            split_trial_identities=split_trial_identities,
            neuro_cache_sha256=neuro_sha,
            preprocessing_digest=preprocessing_digest,
            channel_names=[str(c) for c in neuro["channels"]],
            token_cache_dir=args.token_cache_dir,
            device=device,
            batch_size=64,
        )
        r1_tokens_sha = str(tok_meta["tokens_sha256"])
        del neuro_st, train_x, val_h_x, val_m_x, x_by_split
        tokens_source = "extracted_from_verified_a0_lplora"

    tokens_sha_exact_match_s62 = (r1_tokens_sha == r1_receipt["run_binding"]["tokens_sha256"])

    # Verify reload probe determinism & compare against Stage 6.2 receipt
    probe_x = tokens_r1["dev_select"][: min(8, len(tokens_r1["dev_select"]))]
    with torch.no_grad():
        probe_out = model_r1.predict_delta(probe_x.to(device, dtype=torch.float32)).float().cpu()
        probe_out_2 = model_r1.predict_delta(probe_x.to(device, dtype=torch.float32)).float().cpu()
    if not torch.equal(probe_out, probe_out_2):
        raise RuntimeError("Stage 6.2 R1 forward pass is nondeterministic!")
    probe_sha_local = f3._tensor_hash(probe_out)
    probe_sha_exact_match_s62 = (probe_sha_local == r1_receipt.get("probe_output_sha256"))
    if tokens_sha_exact_match_s62 and not probe_sha_exact_match_s62:
        raise RuntimeError("Stage 6.2 R1 reload probe output hash mismatch on identical tokens!")
    print(
        f"[S6.3:R1] Verified frozen R1 ckpt={r1_ckpt_sha[:16]} source={tokens_source} "
        f"tokens={r1_tokens_sha[:16]} (exact_s62={tokens_sha_exact_match_s62}) "
        f"probe={probe_sha_local[:16]} (exact_s62={probe_sha_exact_match_s62})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 3. Load & Verify Frozen RecoveryRAE("large") & Target Bank (3,041 unique images)
    # ------------------------------------------------------------------
    rae = f3._decoder(str(device))
    rae.load()
    rae.model.requires_grad_(False).eval()
    assert_all_frozen(rae.model, label="RecoveryRAE_large")
    rae_state_sha_init = model_state_dict_sha256(rae.model)
    print(
        f"[S6.3:RAE] Loaded pinned RecoveryRAE('large') rev={rae.revision} "
        f"weights_sha={rae.weights_sha256[:16]} state_sha={rae_state_sha_init[:16]}",
        flush=True,
    )

    y_bank = s62._load_or_extract_rae_bank(
        rae=rae,
        image_map=image_map,
        all_image_ids=eval_needed_ids,
        source_hashes=source_hashes,
        cache_dir=args.rae_cache_dir,
        batch_size=32,
    )
    rae_state_sha_post_extract = model_state_dict_sha256(rae.model)
    if rae_state_sha_post_extract != rae_state_sha_init:
        raise RuntimeError("Frozen RecoveryRAE weights changed during target extraction!")

    # ------------------------------------------------------------------
    # 4. Consistent Full-Gallery First-Trial vs All-Trial Latent Audit (Section 1 Fix)
    # ------------------------------------------------------------------
    full_gallery_latent = {
        "val_holdout": _evaluate_full_gallery_r1_latent(
            regime_name="val_holdout",
            model_r1=model_r1,
            x_r1=tokens_r1["val_holdout"],
            trial_image_ids=val_h_ids,
            y_bank=y_bank,
            average_by_image=False,
            batch_size=int(args.batch_size),
            device=device,
        ),
        "val_multirep": _evaluate_full_gallery_r1_latent(
            regime_name="val_multirep",
            model_r1=model_r1,
            x_r1=tokens_r1["val_multirep"],
            trial_image_ids=val_m_ids,
            y_bank=y_bank,
            average_by_image=True,
            batch_size=int(args.batch_size),
            device=device,
        ),
    }

    # Precompute R1 predictions on dev_calib_64 and verify_512 (both first_trial and averaged),
    # plus train-matched random UBM tokens, then free UBM tokens & R1 from GPU before heavy decoding!
    y_mean_cpu = model_r1.y_mean.detach().float().cpu().clone()
    d_cal_1tr, cal_1tr_stats = _predict_subset_deltas(
        model=model_r1,
        x_tokens=tokens_r1["dev_calib"],
        trial_image_ids=dev_calib_trial_ids,
        target_image_ids=dev_calib_64_ids,
        mode="first_trial",
        batch_size=int(args.batch_size),
        device=device,
    )
    d_cal_avg, cal_avg_stats = _predict_subset_deltas(
        model=model_r1,
        x_tokens=tokens_r1["dev_calib"],
        trial_image_ids=dev_calib_trial_ids,
        target_image_ids=dev_calib_64_ids,
        mode="averaged",
        batch_size=int(args.batch_size),
        device=device,
    )

    d_ver_1tr, ver_1tr_stats = _predict_subset_deltas(
        model=model_r1,
        x_tokens=tokens_r1["val_holdout"],
        trial_image_ids=val_h_ids,
        target_image_ids=verify_512_ids,
        mode="first_trial",
        batch_size=int(args.batch_size),
        device=device,
    )
    d_ver_avg, ver_avg_stats = _predict_subset_deltas(
        model=model_r1,
        x_tokens=tokens_r1["val_multirep"],
        trial_image_ids=val_m_ids,
        target_image_ids=verify_512_ids,
        mode="averaged",
        batch_size=int(args.batch_size),
        device=device,
    )

    rand_tok_1tr, rand_mom_1tr = sample_train_matched_random_tokens(
        tokens_r1["train_fit"],
        len(tokens_r1["val_holdout"]),
        seed=deterministic_seed("stage6_3_random_1tr", base_seed=int(args.split_seed)),
    )
    d_rand_ver_1tr, _ = _predict_subset_deltas(
        model=model_r1,
        x_tokens=rand_tok_1tr,
        trial_image_ids=val_h_ids,
        target_image_ids=verify_512_ids,
        mode="first_trial",
        batch_size=int(args.batch_size),
        device=device,
    )
    del rand_tok_1tr

    rand_tok_avg, rand_mom_avg = sample_train_matched_random_tokens(
        tokens_r1["train_fit"],
        len(tokens_r1["val_multirep"]),
        seed=deterministic_seed("stage6_3_random_avg", base_seed=int(args.split_seed)),
    )
    d_rand_ver_avg, _ = _predict_subset_deltas(
        model=model_r1,
        x_tokens=rand_tok_avg,
        trial_image_ids=val_m_ids,
        target_image_ids=verify_512_ids,
        mode="averaged",
        batch_size=int(args.batch_size),
        device=device,
    )
    del rand_tok_avg

    r1_state_sha_after = model_state_dict_sha256(model_r1)
    if r1_state_sha_after != r1_state_sha_init:
        raise RuntimeError("Frozen Stage 6.2 R1 readout weights mutated!")
    del model_r1, tokens_r1
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Decode train_mean once
    mean_rgb, mean_raw_stats = decode_raw_with_stats(
        rae, y_mean_cpu, batch_size=1, device=device, reject_nonfinite=True, label="train_mean"
    )
    assert mean_rgb is not None

    # ------------------------------------------------------------------
    # 5. Section 2 — Attenuated Oracle Sensitivity on 64 dev_calib Images
    # ------------------------------------------------------------------
    print("[S6.3:AttenOracle] Running attenuated-oracle curve on 64 dev_calib images...", flush=True)
    cal_target_rgb, cal_conv_t, cal_conv_t_unit = _load_target_rgb_and_convnext(
        dev_calib_64_ids, image_map, device
    )
    z_cal_true = y_bank.gather_fp32(y_bank.indices_for(dev_calib_64_ids), "cpu")
    g_cal_true, s_cal_true = decompose(z_cal_true - y_mean_cpu)

    attenuated_oracle_curve: list[dict[str, Any]] = []
    atten_cal_decoded: dict[str, torch.Tensor] = {"original": cal_target_rgb}
    for alpha in STAGE6_3_ATTENUATED_ORACLE_ALPHAS:
        z_a = y_mean_cpu + float(alpha) * g_cal_true + float(alpha) * s_cal_true
        rgb_a, raw_a = decode_raw_with_stats(
            rae,
            z_a,
            batch_size=int(args.decode_batch_size),
            device=device,
            reject_nonfinite=True,
            label=f"attenuated_oracle_a{alpha}",
        )
        assert rgb_a is not None
        atten_cal_decoded[f"a_{alpha}"] = rgb_a
        summary_a, per_img_a = _score_decoded_rgb(
            rgb=rgb_a,
            target_rgb=cal_target_rgb,
            mean_rgb=mean_rgb,
            conv_target=cal_conv_t,
            conv_target_unit=cal_conv_t_unit,
            device=device,
            is_constant_mean=(alpha == 0.0),
        )
        ci_2way = paired_image_bootstrap_ci(
            per_img_a["convnext_2way"],
            np.full(len(dev_calib_64_ids), 0.5, dtype=np.float64),
            n_draws=int(args.bootstrap_draws),
            seed=deterministic_seed("atten_oracle_2way", alpha, base_seed=int(args.split_seed)),
        )
        attenuated_oracle_curve.append(
            {
                "alpha": float(alpha),
                "metrics": summary_a,
                "convnext_2way_minus_chance_ci": ci_2way,
                "decoder_raw_stats": raw_a,
            }
        )
        print(
            f"[S6.3:AttenOracle] a={alpha:<5} | pix_r={summary_a['pixel_pearson_r']:.4f} "
            f"res_r={summary_a['pixel_residual_pearson_r']:+.4f} ssim={summary_a['ssim']:.4f} "
            f"edge4={summary_a['edge_4x4_residual_cos']:+.4f} "
            f"conv_cos={summary_a['convnext_cos']:.4f} conv_2way={summary_a['convnext_pairwise_2way']:.4f} "
            f"raw=[{raw_a['raw_min']:.3f},{raw_a['raw_max']:.3f}] clip={raw_a['clipping_fraction']:.4f}",
            flush=True,
        )

    # Render 12-row dev_calib attenuated-oracle visual strip
    grids_dir = args.output_dir / "grids"
    atten_cols = [("original", "Original")] + [(f"a_{a}", f"a={a:g}") for a in STAGE6_3_ATTENUATED_ORACLE_ALPHAS]
    _render_custom_grid(
        columns=atten_cols,
        decoded_rgb=atten_cal_decoded,
        row_indices=list(range(12)),
        row_labels=dev_calib_64_ids[:12],
        out_png=grids_dir / "attenuated_oracle_dev_calib12.png",
        out_jpg=grids_dir / "attenuated_oracle_dev_calib12_preview.jpg",
        tile=160,
    )
    del atten_cal_decoded, z_cal_true, g_cal_true, s_cal_true

    # ------------------------------------------------------------------
    # 6. Section 3 — 16-Point Amplitude Gain Grid Search on Same 64 dev_calib Images
    # ------------------------------------------------------------------
    calib_selections: dict[str, dict[str, Any]] = {}
    for reg_key, d_cal, cal_stats in (
        ("first_trial", d_cal_1tr, cal_1tr_stats),
        ("averaged", d_cal_avg, cal_avg_stats),
    ):
        print(
            f"[S6.3:Grid:{reg_key}] Evaluating 4x4 gain grid on 64 dev_calib images "
            f"(trials_used={cal_stats['n_trials_used']})...",
            flush=True,
        )
        shuf_perm_cal = derange_by_image_id(
            dev_calib_64_ids,
            seed=deterministic_seed("stage6_3_cal_shuf", reg_key, base_seed=int(args.split_seed)),
        )
        d_cal_shuf = d_cal[torch.from_numpy(shuf_perm_cal)]
        g_r1_c, s_r1_c = decompose(d_cal)
        g_sh_c, s_sh_c = decompose(d_cal_shuf)
        base_g_rms = float(g_r1_c.square().mean().sqrt().item())
        base_s_rms = float(s_r1_c.square().mean().sqrt().item())

        grid_rows: list[dict[str, Any]] = []
        for gg in STAGE6_3_AMPLITUDE_GAIN_GRID:
            for gs in STAGE6_3_AMPLITUDE_GAIN_GRID:
                z_r1 = y_mean_cpu + float(gg) * g_r1_c + float(gs) * s_r1_c
                z_sh = y_mean_cpu + float(gg) * g_sh_c + float(gs) * s_sh_c
                rgb_r1, raw_r1 = decode_raw_with_stats(
                    rae,
                    z_r1,
                    batch_size=int(args.decode_batch_size),
                    device=device,
                    reject_nonfinite=False,
                    label=f"cal_{reg_key}_r1_g{gg}_s{gs}",
                )
                rgb_sh, raw_sh = decode_raw_with_stats(
                    rae,
                    z_sh,
                    batch_size=int(args.decode_batch_size),
                    device=device,
                    reject_nonfinite=False,
                    label=f"cal_{reg_key}_shuf_g{gg}_s{gs}",
                )
                finite = bool(raw_r1.get("finite")) and bool(raw_sh.get("finite"))
                if not finite:
                    grid_rows.append(
                        {
                            "gain_g": float(gg),
                            "gain_s": float(gs),
                            "finite": False,
                            "r1": {"finite": False, "decoder_raw_stats": raw_r1},
                            "shuffled": {"finite": False, "decoder_raw_stats": raw_sh},
                        }
                    )
                    print(f"[S6.3:Grid:{reg_key}] (g={gg:g}, s={gs:g}) REJECTED nonfinite", flush=True)
                    continue

                assert rgb_r1 is not None and rgb_sh is not None
                sum_r1, _ = _score_decoded_rgb(
                    rgb=rgb_r1,
                    target_rgb=cal_target_rgb,
                    mean_rgb=mean_rgb,
                    conv_target=cal_conv_t,
                    conv_target_unit=cal_conv_t_unit,
                    device=device,
                )
                sum_sh, _ = _score_decoded_rgb(
                    rgb=rgb_sh,
                    target_rgb=cal_target_rgb,
                    mean_rgb=mean_rgb,
                    conv_target=cal_conv_t,
                    conv_target_unit=cal_conv_t_unit,
                    device=device,
                )
                grid_rows.append(
                    {
                        "gain_g": float(gg),
                        "gain_s": float(gs),
                        "finite": True,
                        "scaled_global_rms": float(gg * base_g_rms),
                        "scaled_spatial_rms": float(gs * base_s_rms),
                        "r1": {**sum_r1, "finite": True, "decoder_raw_stats": raw_r1},
                        "shuffled": {**sum_sh, "finite": True, "decoder_raw_stats": raw_sh},
                    }
                )
                print(
                    f"[S6.3:Grid:{reg_key}] (g={gg:4.0f}, s={gs:4.0f}) | "
                    f"res_r={sum_r1['pixel_residual_pearson_r']:+.4f} (shuf {sum_sh['pixel_residual_pearson_r']:+.4f}) | "
                    f"conv_cos={sum_r1['convnext_cos']:.4f} (shuf {sum_sh['convnext_cos']:.4f}) | "
                    f"conv_2w={sum_r1['convnext_pairwise_2way']:.4f} (shuf {sum_sh['convnext_pairwise_2way']:.4f}) | "
                    f"edge4={sum_r1['edge_4x4_residual_cos']:+.4f} (shuf {sum_sh['edge_4x4_residual_cos']:+.4f}) | "
                    f"clip={raw_r1['clipping_fraction']:.4f}",
                    flush=True,
                )

        sel = select_stage6_3_amplitude_gains(grid_rows, baseline_key=(1.0, 1.0))
        sel["subset_stats"] = cal_stats
        calib_selections[reg_key] = sel
        print(
            f"[S6.3:Grid:{reg_key}] SELECTED (gain_g={sel['selected_gain_g']:g}, "
            f"gain_s={sel['selected_gain_s']:g}) | res_r={sel['selected_pixel_residual_pearson_r']:+.4f} "
            f"(baseline={sel['baseline_pixel_residual_pearson_r']:+.4f}) | "
            f"eligible={sel['n_eligible']}/{sel['n_grid_points']} fallback={sel['fallback_to_baseline']}",
            flush=True,
        )

    del cal_target_rgb, cal_conv_t, cal_conv_t_unit, d_cal_1tr, d_cal_avg

    # ------------------------------------------------------------------
    # 7. Section 4 — Verify Frozen Gains on 512 Validation Images (76 + 436)
    # ------------------------------------------------------------------
    print(f"[S6.3:Verify512] Loading 512 target images & ConvNeXt embeddings...", flush=True)
    ver_target_rgb, ver_conv_t, ver_conv_t_unit = _load_target_rgb_and_convnext(
        verify_512_ids, image_map, device
    )
    z_ver_true = y_bank.gather_fp32(y_bank.indices_for(verify_512_ids), "cpu")

    # Decode oracle once for all 512 images
    oracle_512_rgb, oracle_512_raw_stats = decode_raw_with_stats(
        rae,
        z_ver_true,
        batch_size=int(args.decode_batch_size),
        device=device,
        reject_nonfinite=True,
        label="verify512_oracle",
    )
    assert oracle_512_rgb is not None
    oracle_sum, oracle_per_img = _score_decoded_rgb(
        rgb=oracle_512_rgb,
        target_rgb=ver_target_rgb,
        mean_rgb=mean_rgb,
        conv_target=ver_conv_t,
        conv_target_unit=ver_conv_t_unit,
        device=device,
    )
    mean_512_rgb = mean_rgb.expand(len(verify_512_ids), -1, -1, -1).contiguous()
    mean_sum, mean_per_img = _score_decoded_rgb(
        rgb=mean_512_rgb,
        target_rgb=ver_target_rgb,
        mean_rgb=mean_rgb,
        conv_target=ver_conv_t,
        conv_target_unit=ver_conv_t_unit,
        device=device,
        is_constant_mean=True,
    )

    # Also decode attenuated oracle at a=0.025 (matching EEG residual RMS ratio) on historical 12 for visual grid,
    # plus full attenuated-oracle sweep on historical 12 for transparent visual comparison!
    idx_hist12 = list(range(12))
    idx_existing76 = list(range(len(existing_76_ids)))
    idx_extra436 = list(range(len(existing_76_ids), len(verify_512_ids)))
    g_h12, s_h12 = decompose(z_ver_true[:12] - y_mean_cpu)
    hist12_atten_decoded: dict[str, torch.Tensor] = {"original": ver_target_rgb[:12]}
    for alpha in STAGE6_3_ATTENUATED_ORACLE_ALPHAS:
        rgb_h12_a, _ = decode_raw_with_stats(
            rae,
            y_mean_cpu + float(alpha) * g_h12 + float(alpha) * s_h12,
            batch_size=12,
            device=device,
            reject_nonfinite=True,
            label=f"hist12_atten_a{alpha}",
        )
        assert rgb_h12_a is not None
        hist12_atten_decoded[f"a_{alpha}"] = rgb_h12_a
    _render_custom_grid(
        columns=atten_cols,
        decoded_rgb=hist12_atten_decoded,
        row_indices=list(range(12)),
        row_labels=cohort_12_ids,
        out_png=grids_dir / "attenuated_oracle_cohort12.png",
        out_jpg=grids_dir / "attenuated_oracle_cohort12_preview.jpg",
        tile=160,
    )

    verify_modes = (
        "oracle",
        "train_mean",
        "r1_raw",
        "r1_amp",
        "shuffled_raw",
        "shuffled_amp",
        "random_raw",
        "random_amp",
        "wrong_position_raw",
        "wrong_position_amp",
    )
    ci_keys = (
        "pixel_residual_pearson_r",
        "pixel_pearson_r",
        "ssim",
        "edge_4x4_residual_cos",
        "luma_4x4_residual_cos",
        "rgb_4x4_residual_cos",
        "convnext_cos",
        "convnext_2way",
    )

    verification_reports: dict[str, dict[str, Any]] = {}
    verification_gates: dict[str, dict[str, Any]] = {}
    cohort_12_set = set(cohort_12_ids)
    extra_64_set = set(extra_64_ids)

    for reg_key, d_r1_v, d_rand_v, ver_stats in (
        ("first_trial", d_ver_1tr, d_rand_ver_1tr, ver_1tr_stats),
        ("averaged", d_ver_avg, d_rand_ver_avg, ver_avg_stats),
    ):
        gg = float(calib_selections[reg_key]["selected_gain_g"])
        gs = float(calib_selections[reg_key]["selected_gain_s"])
        print(
            f"[S6.3:Verify512:{reg_key}] Decoding n=512 images with frozen gains (gain_g={gg:g}, gain_s={gs:g})...",
            flush=True,
        )

        shuf_perm = derange_by_image_id(
            verify_512_ids,
            seed=deterministic_seed("stage6_3_ver_shuf", reg_key, base_seed=int(args.split_seed)),
        )
        d_shuf_v = d_r1_v[torch.from_numpy(shuf_perm)]

        pos_perm = f3._position_order(
            256,
            seed=deterministic_seed("stage6_3_ver_pos", reg_key, base_seed=int(args.split_seed)) % (2**31 - 1),
        )
        g_v, s_v = decompose(d_r1_v)
        d_wrong_v = g_v + s_v.flatten(2).index_select(2, pos_perm).reshape_as(s_v)
        del g_v, s_v

        delta_map = {
            "r1_raw": d_r1_v,
            "r1_amp": apply_scalar_amplitude_gains(d_r1_v, gg, gs),
            "shuffled_raw": d_shuf_v,
            "shuffled_amp": apply_scalar_amplitude_gains(d_shuf_v, gg, gs),
            "random_raw": d_rand_v,
            "random_amp": apply_scalar_amplitude_gains(d_rand_v, gg, gs),
            "wrong_position_raw": d_wrong_v,
            "wrong_position_amp": apply_scalar_amplitude_gains(d_wrong_v, gg, gs),
        }

        per_mode_pix: dict[str, dict[str, np.ndarray]] = {
            "oracle": oracle_per_img,
            "train_mean": mean_per_img,
        }
        summary_512: dict[str, dict[str, float]] = {
            "oracle": oracle_sum,
            "train_mean": mean_sum,
        }
        decoder_raw_stats: dict[str, dict[str, Any]] = {
            "oracle": oracle_512_raw_stats,
            "train_mean": mean_raw_stats,
        }
        latent_rms_stats: dict[str, dict[str, float]] = {}
        hist12_rgb: dict[str, torch.Tensor] = {
            "original": ver_target_rgb[:12],
            "oracle": oracle_512_rgb[:12],
            "atten_oracle_0025": hist12_atten_decoded["a_0.025"],
        }

        target_spatial_rms = float(decompose(z_ver_true - y_mean_cpu)[1].square().mean().sqrt().item())
        target_global_rms = float(decompose(z_ver_true - y_mean_cpu)[0].square().mean().sqrt().item())

        for m, dm in delta_map.items():
            gm_m, sm_m = decompose(dm)
            g_rms = float(gm_m.square().mean().sqrt().item())
            s_rms = float(sm_m.square().mean().sqrt().item())
            latent_rms_stats[m] = {
                "global_rms": g_rms,
                "spatial_rms": s_rms,
                "global_rms_ratio_vs_target": g_rms / max(target_global_rms, 1e-12),
                "spatial_rms_ratio_vs_target": s_rms / max(target_spatial_rms, 1e-12),
            }
            rgb_m, raw_m = decode_raw_with_stats(
                rae,
                y_mean_cpu + dm,
                batch_size=int(args.decode_batch_size),
                device=device,
                reject_nonfinite=True,
                label=f"verify512_{reg_key}_{m}",
            )
            assert rgb_m is not None
            decoder_raw_stats[m] = raw_m
            sum_m, p_m = _score_decoded_rgb(
                rgb=rgb_m,
                target_rgb=ver_target_rgb,
                mean_rgb=mean_rgb,
                conv_target=ver_conv_t,
                conv_target_unit=ver_conv_t_unit,
                device=device,
            )
            summary_512[m] = sum_m
            per_mode_pix[m] = p_m
            if m in {"r1_raw", "r1_amp", "shuffled_amp", "random_amp"}:
                hist12_rgb[m] = rgb_m[:12].clone()
            print(
                f"[S6.3:Verify512:{reg_key}] {m:<18} | pix_r={sum_m['pixel_pearson_r']:.4f} "
                f"res_r={sum_m['pixel_residual_pearson_r']:+.4f} ssim={sum_m['ssim']:.4f} "
                f"edge4={sum_m['edge_4x4_residual_cos']:+.4f} "
                f"conv_cos={sum_m['convnext_cos']:.4f} conv_2way={sum_m['convnext_pairwise_2way']:.4f} "
                f"clip={raw_m['clipping_fraction']:.4f}",
                flush=True,
            )

        # Subset summaries (existing 76, new 436, historical 12)
        def _subset_summary(indices: Sequence[int]) -> dict[str, dict[str, float]]:
            idx_arr = np.asarray(indices, dtype=np.int64)
            out = {}
            for m in verify_modes:
                out[m] = {k: float(per_mode_pix[m][k][idx_arr].mean()) for k in ci_keys}
            return out

        # Paired image-level bootstrap 95% CIs (2,000 draws, SHA-256 deterministic seeds)
        paired_cis: dict[str, dict[str, Any]] = {}
        pair_specs = [
            ("r1_amp", "r1_raw"),
            ("r1_amp", "train_mean"),
            ("r1_amp", "shuffled_amp"),
            ("r1_amp", "random_amp"),
            ("r1_amp", "wrong_position_amp"),
            ("r1_raw", "train_mean"),
            ("r1_raw", "shuffled_raw"),
            ("r1_raw", "random_raw"),
            ("r1_raw", "wrong_position_raw"),
        ]
        for cand, ref_m in pair_specs:
            cname = f"{cand}_minus_{ref_m}"
            paired_cis[cname] = {
                k: paired_image_bootstrap_ci(
                    per_mode_pix[cand][k],
                    per_mode_pix[ref_m][k],
                    n_draws=int(args.bootstrap_draws),
                    seed=deterministic_seed("s63_pix_ci", reg_key, cname, k, base_seed=int(args.split_seed)),
                )
                for k in ci_keys
            }

        # ConvNeXt 2-way vs chance (0.50) bootstrap CI for r1_amp, r1_raw, shuffled_amp, random_amp
        chance_arr = np.full(len(verify_512_ids), 0.5, dtype=np.float64)
        conv2way_vs_chance = {
            m: paired_image_bootstrap_ci(
                per_mode_pix[m]["convnext_2way"],
                chance_arr,
                n_draws=int(args.bootstrap_draws),
                seed=deterministic_seed("s63_2way_chance", reg_key, m, base_seed=int(args.split_seed)),
            )
            for m in ("oracle", "r1_raw", "r1_amp", "shuffled_amp", "random_amp", "wrong_position_amp")
        }

        gate = evaluate_stage6_3_verification_gate(
            ci_vs_r1_raw=paired_cis["r1_amp_minus_r1_raw"],
            ci_vs_mean=paired_cis["r1_amp_minus_train_mean"],
            ci_vs_shuffled_amp=paired_cis["r1_amp_minus_shuffled_amp"],
            ci_vs_random_amp=paired_cis["r1_amp_minus_random_amp"],
            ci_vs_wrong_pos_amp=paired_cis["r1_amp_minus_wrong_position_amp"],
            convnext_2way_ci_vs_chance=conv2way_vs_chance["r1_amp"],
            candidate_name=f"r1_amp_{reg_key}",
        )
        verification_gates[reg_key] = gate
        print(
            f"[S6.3:Gate:{reg_key}] passed={gate['passed']} | failed={gate['failed_checks']}",
            flush=True,
        )

        # Render historical 12-image cohort with exact 7 required columns
        hist12_cols = (
            ("original", "Original"),
            ("oracle", "Oracle (1.0)"),
            ("atten_oracle_0025", "AttenOracle (0.025)"),
            ("r1_raw", "R1 (1x)"),
            ("r1_amp", f"R1-Amp ({gg:g},{gs:g})"),
            ("shuffled_amp", f"Shuf-Amp ({gg:g},{gs:g})"),
            ("random_amp", f"Rand-Amp ({gg:g},{gs:g})"),
        )
        _render_custom_grid(
            columns=hist12_cols,
            decoded_rgb=hist12_rgb,
            row_indices=list(range(12)),
            row_labels=cohort_12_ids,
            out_png=grids_dir / f"cohort12_{reg_key}.png",
            out_jpg=grids_dir / f"cohort12_{reg_key}_preview.jpg",
            tile=160,
        )

        # Save per-image CSV for all 512 images
        _write_512_per_image_csv(
            args.output_dir / f"per_image_512_{reg_key}.csv",
            verify_512_ids,
            cohort_12_set,
            extra_64_set,
            verify_modes,
            per_mode_pix,
        )

        verification_reports[reg_key] = {
            "regime": reg_key,
            "selected_gain_g": gg,
            "selected_gain_s": gs,
            "n_images": len(verify_512_ids),
            "subset_stats": ver_stats,
            "latent_rms_stats": latent_rms_stats,
            "decoder_raw_stats": decoder_raw_stats,
            "summary_all_512": summary_512,
            "summary_existing_76": _subset_summary(idx_existing76),
            "summary_new_436": _subset_summary(idx_extra436),
            "summary_historical_12": _subset_summary(idx_hist12),
            "paired_bootstrap_ci": paired_cis,
            "convnext_2way_minus_chance_ci": conv2way_vs_chance,
        }

    # Final frozen RAE weight invariance check
    rae_state_sha_end = model_state_dict_sha256(rae.model)
    if rae_state_sha_end != rae_state_sha_init:
        raise RuntimeError("Frozen RecoveryRAE weights mutated during Stage 6.3 decoding!")

    overall_passed = bool(
        verification_gates["first_trial"]["passed"] or verification_gates["averaged"]["passed"]
    )
    overall_verdict = (
        "AMPLITUDE RECOVERY SUCCEEDED — REVIEW BEFORE ANY TRAINING"
        if overall_passed
        else "AMPLITUDE RECOVERY FAILED — DO NOT START TRAINING AUTOMATICALLY"
    )

    report = {
        "stage": "6.3",
        "title": "Stage 6.3 — Native DINO Amplitude Recovery (Zero Retraining)",
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "config": {
            "split_seed": int(args.split_seed),
            "bootstrap_draws": int(args.bootstrap_draws),
            "attenuated_oracle_alphas": list(STAGE6_3_ATTENUATED_ORACLE_ALPHAS),
            "amplitude_gain_grid": list(STAGE6_3_AMPLITUDE_GAIN_GRID),
            "fp32_only": True,
            "tf32_disabled": True,
            "retraining": False,
        },
        "integrity": {
            "neuro_cache_sha256": neuro_sha,
            "official_test_exclusion": official_test_report,
            "overlap_report": overlap_report,
            "r1_checkpoint_sha256": r1_ckpt_sha,
            "r1_backbone_a0_sha256": args.expected_a0_sha256,
            "r1_tokens_sha256": r1_tokens_sha,
            "r1_tokens_source": tokens_source,
            "r1_tokens_sha256_exact_match_stage6_2": tokens_sha_exact_match_s62,
            "r1_probe_output_sha256": probe_sha_local,
            "r1_probe_output_sha256_exact_match_stage6_2": probe_sha_exact_match_s62,
            "r1_state_sha256_init": r1_state_sha_init,
            "r1_state_sha256_after": r1_state_sha_after,
            "r1_frozen_verified": (r1_state_sha_init == r1_state_sha_after),
            "rae_model_id": RELEASES["large"][0],
            "rae_revision": RELEASES["large"][1],
            "rae_weights_sha256": RELEASES["large"][3],
            "rae_state_sha256_init": rae_state_sha_init,
            "rae_state_sha256_post_extract": rae_state_sha_post_extract,
            "rae_state_sha256_end": rae_state_sha_end,
            "rae_frozen_verified": (rae_state_sha_init == rae_state_sha_post_extract == rae_state_sha_end),
            "rae_target_bank_binding_digest": y_bank.binding_digest(),
            "rae_target_bank_unique_images": len(y_bank.image_ids),
            "random_ubm_moments": {
                "first_trial": rand_mom_1tr,
                "averaged": rand_mom_avg,
            },
        },
        "cohorts": {
            "dev_calib_64_ids": dev_calib_64_ids,
            "historical_12_ids": cohort_12_ids,
            "stage6_2_extra_64_ids": extra_64_ids,
            "stage6_3_extra_436_ids": extra_436_ids,
            "verify_512_count": len(verify_512_ids),
        },
        "full_gallery_r1_latent": full_gallery_latent,
        "attenuated_oracle_dev_calib_64": attenuated_oracle_curve,
        "dev_calib_gain_selection": calib_selections,
        "verification_512": verification_reports,
        "verification_gates": verification_gates,
        "overall_passed": overall_passed,
        "overall_verdict": overall_verdict,
    }
    write_json(args.output_dir / "stage6_3_report.json", report)
    print(f"[S6.3] COMPLETE in {report['elapsed_s']:.1f}s | VERDICT: {overall_verdict}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
