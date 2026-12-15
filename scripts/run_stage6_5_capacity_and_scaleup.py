#!/usr/bin/env python3
"""Stage 6.5 — Capacity Verification & Reconstruction Training Scale-Up (R3).

Base commit: 2137340.
Canonical architecture: EEG (63 electrodes) -> frozen A0 UBM LoRA -> existing 256-wide
ReconstructionFirstReadout -> native DINO-Large RAE latents -> frozen RecoveryRAE("large") -> image.

Section 1 (Architectural capacity gate — runs BEFORE training):
  - Reports actual parameter count, numerical rank, and full singular-value spectrum of
    `out_proj.weight` from Stage 6.4 R2.
  - Fits exact FP64 channel-wise PCA exclusively on unique `train_fit` (U=9,150) native DINO
    residual patches.
  - On 128 deterministic `dev_select` images, decodes full native oracle, R2 learned output
    subspace projection, and PCA projections at k in {128, 256, 512, 768} under BOTH:
      (a) spatial-only projections retaining the true global component g, and
      (b) complete centered-latent projections (g + s).
  - Applies the 80%-of-oracle-pixel-correlation decision rule; STOPS BEFORE TRAINING if both
    learned and PCA-256 fail, reporting the minimum sufficient PCA dimension.

Section 2 (Scale-up decoder-supervised training — R3, only if Section 1 passes):
  - Resumes Stage 6.4 R2 epoch 5 checkpoint (`b1f79394...`).
  - Scales decoder-supervised training from 512 to ALL 9,150 unique `train_fit` images/epoch.
  - Fixed recipe: <=12 epochs, 1 EEG rep/image/epoch rotating deterministically, latent bs=32
    (unique image IDs), decoder effective bs=8 (benchmarking microbatches 1, 2, 4, 8 and using
    largest safe size), AdamW lr=3e-5 wd=0.05, cosine decay to 5%, grad clip 1.0, seed 33,
    preserving dropout & input noise, interleaving latent and decoder updates every epoch with
    no latent-only warmup, L_latent = Lg + Ls + Lc, L_decoder = Lg + Ls + 2 * Li.
  - Pre-caches uint8 RGB targets once; rejects nonfinite gradients; verifies frozen parameter hashes.

Section 3 (Checkpoint selection on 256 fixed `dev_select` images):
  - Includes normalized R1 and R2 as eligible incumbent checkpoints evaluated at Epoch 0.
  - Selection score: 0.5 * ((ConvNeXt_2way + 0.25 * edge_4x4_residual_cos)_1tr + (...)_avg).
  - Early stopping: 4 consecutive epochs without improvement over the best eligible checkpoint.

Section 4 (Final verification on full latent galleries & fixed 512-image cohort):
  - Compares native oracle, raw/amplified/normalized R1, R2, R3, and matched normalized controls.
  - Reports global & spatial metrics separately (including effective ranks) + paired bootstrap 95% CIs.
  - Renders historical 12-image comparison grids and 64 additional validation images.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from safetensors.torch import load_file as load_safetensors_pt
from safetensors.torch import save_file as save_safetensors_pt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import run_stage6_2_native_rae as s62
import run_stage6_3_amplitude_recovery as s63
import run_stage6_4_directional_dino as s64
import train_stage3f_recovery as f3
from mindseye.cache import atomic_path, digest, sha256_file, write_json
from mindseye.datasets.recordings import RecordingManifest
from mindseye.generation.recovery_rae import RELEASES
from mindseye.models.reconstruction_first import (
    ReconstructionFirstReadout,
    centered_global_cosine_loss,
    compute_reference_rms,
    decompose,
    multiscale_rgb_l1_loss,
    normalize_native_delta,
    rms,
    spatial_patch_cosine_loss,
    symmetric_global_infonce_loss,
)
from mindseye.stage6_1_dino import partition_development_images_disjoint
from mindseye.stage6_2_rae import (
    BoundNativeRAETargetBank,
    apply_scalar_amplitude_gains,
    assert_all_frozen,
    assert_finite_gradients,
    build_rotating_epoch_trial_schedule,
    decode_raw_with_stats,
    derange_by_image_id,
    deterministic_seed,
    effective_rank_from_vectors,
    evaluate_stage6_4_promotion_gate,
    evaluate_stage6_5_capacity_decision,
    fit_channel_pca_streaming,
    inspect_readout_capacity,
    load_bound_ubm_tokens,
    model_state_dict_sha256,
    paired_image_bootstrap_ci,
    project_native_latents_onto_basis,
    sample_train_matched_random_tokens,
    stage6_4_selection_score,
    verify_disjoint_content_hashes,
    verify_official_test_exclusion,
)

DEFAULT_EXPECTED_A0_SHA256 = "8ec827fa2a5f97d3371ffbfc3248e84d0f757b5c6ff6cecd98b142246f0bf640"
DEFAULT_EXPECTED_R1_CKPT_SHA256 = "37d11dd1d8ec4a5920887a53b701ed8df6b9e8de40c25bd1c3b5925b3212c10e"
DEFAULT_EXPECTED_R2_CKPT_SHA256 = "b1f7939419edcab9ff8bca67cf901fbd8bc54ea0750260b4c9743a4e68fe48df"
PCA_DIMS = (128, 256, 512, 768)


def _sample_gpu_telemetry() -> dict[str, float] | None:
    """Query live GPU utilization (%) and memory used (MiB) via nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=5,
            text=True,
        ).strip()
        first = out.splitlines()[0]
        parts = [float(p.strip()) for p in first.split(",")]
        if len(parts) >= 3:
            return {
                "gpu_util_pct": parts[0],
                "gpu_mem_used_mib": parts[1],
                "gpu_mem_total_mib": parts[2],
            }
    except Exception:
        return None
    return None


def _load_or_cache_rgb_u8(
    *,
    unique_ids: Sequence[str],
    image_map: Mapping[str, str],
    source_hashes: Mapping[str, str],
    cache_path: Path,
) -> tuple[torch.Tensor, str]:
    """Load or build a bound `[U, 3, 256, 256]` uint8 RGB target cache once."""
    ids_list = [str(i) for i in unique_ids]
    binding = digest(
        {
            "schema": 1,
            "artifact": "stage6_5_rgb_256_uint8_cache",
            "n_images": len(ids_list),
            "image_ids_sha256": digest(ids_list),
            "source_hashes_sha256": digest([source_hashes[i] for i in ids_list]),
        }
    )
    meta_path = cache_path.with_suffix(".manifest.json")
    if cache_path.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text())
        if (
            meta.get("binding_digest") == binding
            and sha256_file(cache_path) == meta.get("file_sha256")
        ):
            st = load_safetensors_pt(str(cache_path), device="cpu")
            rgb_u8 = st["rgb_u8"]
            if tuple(rgb_u8.shape) == (len(ids_list), 3, 256, 256) and rgb_u8.dtype == torch.uint8:
                print(
                    f"[S6.5:RGBCache] Verified cached uint8 RGB bank: U={len(ids_list)} "
                    f"binding={binding[:16]}",
                    flush=True,
                )
                return rgb_u8, binding

    print(f"[S6.5:RGBCache] Building uint8 [U={len(ids_list)}, 3, 256, 256] RGB cache...", flush=True)
    t0 = time.perf_counter()
    rgb_u8 = torch.empty((len(ids_list), 3, 256, 256), dtype=torch.uint8)
    for idx, iid in enumerate(ids_list):
        _, t256 = s62._load_image_rgb_256(image_map[iid])  # float32 [3, 256, 256] in [0, 1]
        rgb_u8[idx] = (t256 * 255.0).round().clamp(0, 255).to(torch.uint8)
        if (idx + 1) % 2000 == 0 or (idx + 1) == len(ids_list):
            print(
                f"[S6.5:RGBCache]   {idx + 1}/{len(ids_list)} ({100.0 * (idx + 1) / len(ids_list):.1f}%) "
                f"in {time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(cache_path) as tmp:
        save_safetensors_pt({"rgb_u8": rgb_u8}, str(tmp), metadata={"binding_digest": binding})
    file_sha = sha256_file(cache_path)
    write_json(
        meta_path,
        {
            "schema": 1,
            "binding_digest": binding,
            "file_sha256": file_sha,
            "n_images": len(ids_list),
            "shape": [len(ids_list), 3, 256, 256],
            "dtype": "uint8",
        },
    )
    print(f"[S6.5:RGBCache] Saved bound RGB cache ({file_sha[:16]}) in {time.perf_counter() - t0:.1f}s", flush=True)
    return rgb_u8, binding


def _benchmark_decoder_microbatches(
    *,
    model: ReconstructionFirstReadout,
    rae: Any,
    x_probe: torch.Tensor,
    y_probe: torch.Tensor,
    rgb_probe_u8: torch.Tensor,
    norm_scale: float,
    device: torch.device,
    candidates: Sequence[int] = (1, 2, 4, 8),
    max_vram_fraction: float = 0.85,
) -> tuple[int, list[dict[str, Any]]]:
    """Benchmark decoder microbatches (1, 2, 4, 8) and select largest safe size.

    Restores exact initial model state and verifies frozen RAE parameter SHA-256 unchanged.
    """
    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    init_model_sha = model_state_dict_sha256(model)
    init_rae_sha = model_state_dict_sha256(rae.model)

    total_vram_mb = (
        float(torch.cuda.get_device_properties(device).total_memory / 1e6)
        if device.type == "cuda"
        else float("inf")
    )
    vram_limit_mb = total_vram_mb * float(max_vram_fraction)

    results: list[dict[str, Any]] = []
    best_safe = 0

    for mb in candidates:
        mb_int = int(mb)
        if mb_int > len(x_probe) or 8 % mb_int != 0:
            raise ValueError(f"Invalid microbatch candidate {mb_int} for probe len {len(x_probe)}")

        model.load_state_dict(init_sd)
        model.train()
        rae.model.eval()
        model.zero_grad(set_to_none=True)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        rec: dict[str, Any] = {
            "microbatch": mb_int,
            "grad_accum_for_eff8": 8 // mb_int,
            "safe": False,
            "oom": False,
        }
        try:
            xb = x_probe[:mb_int].to(device, dtype=torch.float32)
            yb = y_probe[:mb_int].to(device, dtype=torch.float32)
            tb = rgb_probe_u8[:mb_int].to(device, dtype=torch.float32) / 255.0

            # 1 warmup + 2 timed forward+backward steps
            n_iters = 3
            t_start = 0.0
            last_grad_norm = 0.0
            for it in range(n_iters):
                if it == 1:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    t_start = time.perf_counter()
                model.zero_grad(set_to_none=True)
                pred_delta = model.predict_delta(xb)
                z_norm = normalize_native_delta(
                    pred_delta, model.y_mean, model.ref_g, model.ref_s, scale=norm_scale
                )
                pred_rgb_raw = rae.decode_raw(z_norm)
                lg = centered_global_cosine_loss(pred_delta, yb, model.y_mean)
                ls = spatial_patch_cosine_loss(pred_delta, yb, model.y_mean)
                li = multiscale_rgb_l1_loss(pred_rgb_raw, tb)
                loss = lg + ls + 2.0 * li
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite loss at microbatch={mb_int}: {loss}")
                loss.backward()
                last_grad_norm = assert_finite_gradients(model)

            if device.type == "cuda":
                torch.cuda.synchronize(device)
                peak_alloc_mb = float(torch.cuda.max_memory_allocated(device) / 1e6)
                peak_res_mb = float(torch.cuda.max_memory_reserved(device) / 1e6)
            else:
                peak_alloc_mb = 0.0
                peak_res_mb = 0.0
            elapsed_s = time.perf_counter() - t_start
            timed_imgs = (n_iters - 1) * mb_int
            ms_per_img = (elapsed_s / max(timed_imgs, 1)) * 1000.0

            within_mem = (peak_alloc_mb <= vram_limit_mb) and (peak_res_mb <= total_vram_mb * 0.92)
            safe = bool(within_mem and last_grad_norm > 0.0 and math.isfinite(last_grad_norm))
            rec.update(
                {
                    "safe": safe,
                    "peak_allocated_mb": round(peak_alloc_mb, 1),
                    "peak_reserved_mb": round(peak_res_mb, 1),
                    "vram_limit_mb": round(vram_limit_mb, 1) if math.isfinite(vram_limit_mb) else None,
                    "ms_per_image": round(ms_per_img, 2),
                    "images_per_sec": round(1000.0 / max(ms_per_img, 1e-6), 2),
                    "grad_norm": round(last_grad_norm, 6),
                }
            )
            if safe:
                best_safe = mb_int
        except torch.cuda.OutOfMemoryError as exc:
            rec["oom"] = True
            rec["error"] = str(exc)[:200]
            model.zero_grad(set_to_none=True)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        finally:
            model.zero_grad(set_to_none=True)

        results.append(rec)
        print(
            f"[S6.5:MicrobatchBench] mb={mb_int} (accum={8 // mb_int}) | safe={rec['safe']} "
            f"oom={rec['oom']} alloc={rec.get('peak_allocated_mb', -1)}MB "
            f"res={rec.get('peak_reserved_mb', -1)}MB ms/img={rec.get('ms_per_image', -1)}",
            flush=True,
        )

    # Restore exact initial weights and verify hashes
    model.load_state_dict(init_sd)
    model.zero_grad(set_to_none=True)
    if model_state_dict_sha256(model) != init_model_sha:
        raise RuntimeError("Model weights drifted during microbatch benchmark!")
    if model_state_dict_sha256(rae.model) != init_rae_sha:
        raise RuntimeError("Frozen RecoveryRAE weights mutated during microbatch benchmark!")
    if best_safe < 1:
        raise RuntimeError(f"No safe decoder microbatch found in {candidates}: {results}")
    return best_safe, results


@torch.no_grad()
def _run_capacity_verification(
    *,
    model_r2: ReconstructionFirstReadout,
    rae: Any,
    y_bank: BoundNativeRAETargetBank,
    train_fit_unique_ids: Sequence[str],
    dev_select_128_ids: Sequence[str],
    image_map: Mapping[str, str],
    mean_rgb: torch.Tensor,
    grids_dir: Path,
    decode_batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    """Section 1: Verify readout capacity, out_proj SVD, train_fit channel PCA, and 128-image decode."""
    t0 = time.perf_counter()
    y_mean_cpu = model_r2.y_mean.detach().float().cpu().clone()

    # 1a. Parameter count, numerical rank, and SVD spectrum of out_proj.weight
    q_learned, arch_report = inspect_readout_capacity(model_r2)
    print(
        f"[S6.5:Cap] Readout params={arch_report['total_parameters']:,} | "
        f"out_proj={arch_report['out_proj_weight_shape']} "
        f"num_rank={arch_report['out_proj_numerical_rank']}/{arch_report['out_proj_max_possible_rank']} "
        f"eff_rank={arch_report['out_proj_effective_rank_entropy']:.2f} "
        f"PR={arch_report['out_proj_participation_ratio']:.2f} "
        f"cond={arch_report['out_proj_condition_number']:.2f} "
        f"bias_l2={arch_report['out_proj_bias_l2_norm']:.5f}",
        flush=True,
    )

    # 1b. Fit channel-wise PCA exclusively on unique train_fit residual patches
    print(
        f"[S6.5:Cap] Fitting FP64 channel PCA on U={len(train_fit_unique_ids)} unique train_fit "
        f"residual patch grids ({len(train_fit_unique_ids) * 256:,} patches)...",
        flush=True,
    )
    fit_u_idx = y_bank.indices_for(train_fit_unique_ids)
    fit_u_grids = y_bank.grids.index_select(0, fit_u_idx)
    pca = fit_channel_pca_streaming(fit_u_grids, y_mean_cpu, batch_size=64, device=device)
    del fit_u_grids

    train_pca_cum = {
        str(k): float(pca["cumulative_variance_ratio"][k - 1].item()) for k in PCA_DIMS
    }
    print(
        f"[S6.5:Cap] train_fit residual PCA cumulative variance: "
        + ", ".join(f"k={k}: {100.0 * train_pca_cum[str(k)]:.2f}%" for k in PCA_DIMS)
        + f" (patch_mean_l2={pca['mean_l2_norm']:.2e})",
        flush=True,
    )

    # 1c. Decode & score 128 deterministic dev_select images
    sel_target_rgb, sel_conv_t, sel_conv_t_unit = s63._load_target_rgb_and_convnext(
        dev_select_128_ids, image_map, device
    )
    z_sel_true = y_bank.gather_fp32(y_bank.indices_for(dev_select_128_ids), device="cpu")

    oracle_rgb, oracle_raw = decode_raw_with_stats(
        rae, z_sel_true, batch_size=decode_batch_size, device=device, reject_nonfinite=True, label="cap_oracle"
    )
    assert oracle_rgb is not None
    oracle_sum, _ = s63._score_decoded_rgb(
        rgb=oracle_rgb,
        target_rgb=sel_target_rgb,
        mean_rgb=mean_rgb,
        conv_target=sel_conv_t,
        conv_target_unit=sel_conv_t_unit,
        device=device,
    )
    oracle_pix_r = float(oracle_sum["pixel_pearson_r"])
    print(
        f"[S6.5:Cap] Oracle (n=128) | pix_r={oracle_pix_r:.4f} res_r={oracle_sum['pixel_residual_pearson_r']:+.4f} "
        f"ssim={oracle_sum['ssim']:.4f} conv_cos={oracle_sum['convnext_cos']:.4f} "
        f"conv_2way={oracle_sum['convnext_pairwise_2way']:.4f}",
        flush=True,
    )

    projections_report: dict[str, dict[str, Any]] = {}
    decisions: dict[str, dict[str, Any]] = {}
    cap_row_indices = list(range(12))
    cap_row_labels = list(dev_select_128_ids[:12])

    for proj_mode in ("spatial_only", "complete"):
        mode_res: dict[str, Any] = {}
        grid_decoded: dict[str, torch.Tensor] = {
            "original": sel_target_rgb[:12],
            "oracle": oracle_rgb[:12],
        }
        pca_pix_r_by_dim: dict[int, float] = {}

        basis_specs: list[tuple[str, torch.Tensor, torch.Tensor | None, int | None]] = [
            ("learned", q_learned, None, None),
        ] + [
            (f"pca_{k}", pca["components"][:, :k], pca["mean"], k) for k in PCA_DIMS
        ]

        for label, basis, p_mean, pca_k in basis_specs:
            z_proj, v_stats = project_native_latents_onto_basis(
                z_sel_true, y_mean_cpu, basis, mode=proj_mode, patch_mean=p_mean
            )
            rgb_p, raw_p = decode_raw_with_stats(
                rae,
                z_proj,
                batch_size=decode_batch_size,
                device=device,
                reject_nonfinite=True,
                label=f"cap_{proj_mode}_{label}",
            )
            assert rgb_p is not None
            sum_p, _ = s63._score_decoded_rgb(
                rgb=rgb_p,
                target_rgb=sel_target_rgb,
                mean_rgb=mean_rgb,
                conv_target=sel_conv_t,
                conv_target_unit=sel_conv_t_unit,
                device=device,
            )
            pix_r = float(sum_p["pixel_pearson_r"])
            pix_ratio = pix_r / max(oracle_pix_r, 1e-8)
            if pca_k is not None:
                pca_pix_r_by_dim[pca_k] = pix_r

            mode_res[label] = {
                "basis_dim": int(basis.shape[1]),
                "train_fit_pca_cumulative_variance": (
                    train_pca_cum[str(pca_k)] if pca_k is not None else None
                ),
                "variance_stats_dev_select_128": v_stats,
                "decoder_raw_stats": raw_p,
                "metrics": sum_p,
                "pixel_pearson_r_ratio_vs_oracle": pix_ratio,
            }
            grid_decoded[label] = rgb_p[:12].clone()
            del z_proj, rgb_p
            print(
                f"[S6.5:Cap:{proj_mode:12s}] {label:8s} (d={basis.shape[1]:3d}) | "
                f"ret_var(s={100*v_stats['retained_spatial_variance']:5.1f}%,all={100*v_stats['retained_complete_variance']:5.1f}%) | "
                f"pix_r={pix_r:.4f} ({100*pix_ratio:5.1f}% oracle) res_r={sum_p['pixel_residual_pearson_r']:+.4f} "
                f"ssim={sum_p['ssim']:.4f} conv_2way={sum_p['convnext_pairwise_2way']:.4f}",
                flush=True,
            )

        dec = evaluate_stage6_5_capacity_decision(
            oracle_pixel_r=oracle_pix_r,
            learned_pixel_r=float(mode_res["learned"]["metrics"]["pixel_pearson_r"]),
            pca_pixel_r_by_dim=pca_pix_r_by_dim,
            threshold_ratio=0.80,
        )
        projections_report[proj_mode] = mode_res
        decisions[proj_mode] = dec

        cap_cols = (
            ("original", "Original"),
            ("oracle", "Oracle"),
            ("learned", f"R2-Learn(r={q_learned.shape[1]})"),
            ("pca_128", "PCA-128"),
            ("pca_256", "PCA-256"),
            ("pca_512", "PCA-512"),
            ("pca_768", "PCA-768"),
        )
        s63._render_custom_grid(
            columns=cap_cols,
            decoded_rgb=grid_decoded,
            row_indices=cap_row_indices,
            row_labels=cap_row_labels,
            out_png=grids_dir / f"capacity_{proj_mode}_12.png",
            out_jpg=grids_dir / f"capacity_{proj_mode}_12_preview.jpg",
            tile=160,
        )
        print(
            f"[S6.5:Cap:{proj_mode:12s}] DECISION={dec['decision_status']} "
            f"(learned={100*dec['learned_ratio_vs_oracle']:.1f}%, "
            f"pca256={100*dec['pca256_ratio_vs_oracle']:.1f}%, "
            f"min_sufficient_pca={dec['min_sufficient_pca_dim']})",
            flush=True,
        )

    # Governing architectural gate: complete centered-latent projection (end-to-end out_proj capacity)
    governing = dict(decisions["complete"])
    governing["governing_mode"] = "complete"
    governing["spatial_only_decision_status"] = decisions["spatial_only"]["decision_status"]
    governing["spatial_only_learned_ratio"] = decisions["spatial_only"]["learned_ratio_vs_oracle"]
    governing["spatial_only_pca256_ratio"] = decisions["spatial_only"]["pca256_ratio_vs_oracle"]

    return {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_dev_select_images": len(dev_select_128_ids),
        "dev_select_128_ids": list(dev_select_128_ids),
        "architecture_capacity": arch_report,
        "train_fit_channel_pca": {
            "n_images": pca["n_images"],
            "n_patches": pca["n_patches"],
            "n_channels": pca["n_channels"],
            "patch_mean_l2_norm": pca["mean_l2_norm"],
            "total_variance": pca["total_variance"],
            "cumulative_variance_at_dims": train_pca_cum,
            "top_32_eigenvalues": [float(v) for v in pca["eigenvalues"][:32].tolist()],
            "eigenvalue_quantiles": {
                "rank_1": float(pca["eigenvalues"][0].item()),
                "rank_16": float(pca["eigenvalues"][15].item()),
                "rank_64": float(pca["eigenvalues"][63].item()),
                "rank_128": float(pca["eigenvalues"][127].item()),
                "rank_256": float(pca["eigenvalues"][255].item()),
                "rank_512": float(pca["eigenvalues"][511].item()),
                "rank_768": float(pca["eigenvalues"][767].item()),
                "rank_1024": float(pca["eigenvalues"][-1].item()),
            },
        },
        "oracle_dev_select_128": {
            "metrics": oracle_sum,
            "decoder_raw_stats": oracle_raw,
        },
        "projections": projections_report,
        "decisions_by_mode": decisions,
        "governing_decision": governing,
    }


@torch.no_grad()
def _evaluate_full_gallery_latent_with_spatial_rank(
    *,
    regime_name: str,
    model: ReconstructionFirstReadout,
    x_tokens: torch.Tensor,
    trial_image_ids: Sequence[str],
    y_bank: BoundNativeRAETargetBank,
    average_by_image: bool,
    apply_normalization: bool,
    norm_scale: float,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    """Full-gallery native DINO latent eval reporting BOTH global & spatial effective ranks."""
    base = s64._evaluate_full_gallery_latent(
        regime_name=regime_name,
        model=model,
        x_tokens=x_tokens,
        trial_image_ids=trial_image_ids,
        y_bank=y_bank,
        average_by_image=average_by_image,
        apply_normalization=apply_normalization,
        norm_scale=norm_scale,
        batch_size=batch_size,
        device=device,
    )
    # Compute spatial patch effective rank over predicted spatial residuals (pooled 4x4 patches
    # across unique images -> [U*16, C] compact, exact, fast SVD!)
    model.eval()
    n = len(trial_image_ids)
    y_mean = model.y_mean.detach().float().cpu()
    pred_deltas = torch.empty((n, *y_mean.shape[1:]), dtype=torch.float32, device="cpu")
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        xb = x_tokens[start:stop].to(device, dtype=torch.float32)
        pred_deltas[start:stop] = model.predict_delta(xb).float().cpu()

    by_img: dict[str, list[int]] = {}
    for pos, iid in enumerate(trial_image_ids):
        by_img.setdefault(str(iid), []).append(pos)
    u_ids = list(by_img.keys())
    if average_by_image:
        d_u = torch.stack([pred_deltas[by_img[i]].mean(dim=0) for i in u_ids], dim=0)
    else:
        d_u = torch.stack([pred_deltas[by_img[i][0]] for i in u_ids], dim=0)

    if apply_normalization:
        z_u = normalize_native_delta(
            d_u, y_mean, float(model.ref_g.item()), float(model.ref_s.item()), scale=norm_scale
        )
        d_u = z_u - y_mean

    _, s_u = decompose(d_u)
    # Spatial 4x4 pooled patch vectors [U*16, C] + deterministic subsample of native 16x16 patches [min(U*16, 4096), C]
    s4 = torch.nn.functional.avg_pool2d(s_u, 4, 4).permute(0, 2, 3, 1).reshape(-1, int(y_mean.shape[1])).numpy()
    er_s4 = effective_rank_from_vectors(s4)
    # Sample 1 deterministic patch per image (stride across 256 positions) for native 16x16 patch rank
    c_dim = int(y_mean.shape[1])
    s16_flat = s_u.flatten(2)  # [U, C, 256]
    patch_idx = torch.arange(len(u_ids), dtype=torch.long) % 256
    s16_samp = s16_flat[torch.arange(len(u_ids)), :, patch_idx].numpy()
    er_s16 = effective_rank_from_vectors(s16_samp)

    target_key = "averaged" if average_by_image else "first_trial"
    base[target_key]["spatial_effective_rank_16x16_sample"] = er_s16["entropy_effective_rank"]
    base[target_key]["spatial_participation_ratio_16x16_sample"] = er_s16["participation_ratio"]
    base[target_key]["spatial_effective_rank_4x4"] = er_s4["entropy_effective_rank"]
    base[target_key]["spatial_participation_ratio_4x4"] = er_s4["participation_ratio"]
    return base


def _render_extra64_grids(
    *,
    decoded_rgb: Mapping[str, torch.Tensor],
    image_ids: Sequence[str],
    out_dir: Path,
    reg_key: str,
    selected_label: str,
) -> list[str]:
    """Render all 64 additional validation images as two crisp 32-row × 5-column grids."""
    assert len(image_ids) == 64
    cols = (
        ("original", "Original"),
        ("oracle", "Oracle"),
        ("r1_norm", "R1-Norm"),
        ("r2_norm", "R2 (S6.4)"),
        ("r3_norm", f"R3 (S6.5){' *' if selected_label == 'r3_norm' else ''}"),
    )
    saved: list[str] = []
    for page_idx, (start, stop) in enumerate(((0, 32), (32, 64)), start=1):
        out_png = out_dir / f"extra64_{reg_key}_p{page_idx}.png"
        out_jpg = out_dir / f"extra64_{reg_key}_p{page_idx}_preview.jpg"
        s63._render_custom_grid(
            columns=cols,
            decoded_rgb=decoded_rgb,
            row_indices=list(range(start, stop)),
            row_labels=list(image_ids[start:stop]),
            out_png=out_png,
            out_jpg=out_jpg,
            tile=120,
        )
        saved.append(str(out_jpg))
    return saved


def _build_next_step_recommendation(
    *,
    capacity_report: Mapping[str, Any],
    best_eligible_source: str,
    r3_beat_incumbents: bool,
    promote_selected: bool,
    verification_reports: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Evidence-backed recommendation: output capacity vs LoRA fine-tuning vs more data."""
    gov = capacity_report["governing_decision"]
    if not gov["proceed_to_r3_training"]:
        return {
            "recommended_next_step": "increased_output_capacity",
            "specific_architecture": "Nonlinear output projection 256 -> 512 -> GELU -> 1024 (do not widen entire readout)",
            "rationale": (
                f"Both R2 learned subspace ({100*gov['learned_ratio_vs_oracle']:.1f}% of oracle pixel r) "
                f"and PCA-256 ({100*gov['pca256_ratio_vs_oracle']:.1f}%) fell below the 80% capacity gate "
                f"(min sufficient PCA dim = {gov['min_sufficient_pca_dim']})."
            ),
        }

    if promote_selected:
        return {
            "recommended_next_step": "additional_training_data_or_lora_refinement",
            "rationale": (
                f"Selected checkpoint ({best_eligible_source}) passed all Stage 6.5 capacity and "
                f"512-image promotion gates in both single-trial and averaged regimes."
            ),
        }

    # Capacity passed >=80%, yet full 9,150-image decoder-supervised R3 still did not clear promotion
    ft_r3 = verification_reports["first_trial"]["summary_all_512"]["r3_norm"] if verification_reports else {}
    avg_r3 = verification_reports["averaged"]["summary_all_512"]["r3_norm"] if verification_reports else {}
    return {
        "recommended_next_step": (
            "increased_output_capacity"
            if gov.get("learned_basis_deficiency")
            else "reconstruction_specific_lora_and_more_eeg_data"
        ),
        "learned_basis_deficiency": bool(gov.get("learned_basis_deficiency")),
        "r3_beat_incumbents": bool(r3_beat_incumbents),
        "best_eligible_source": str(best_eligible_source),
        "rationale": (
            f"Capacity gate passed (complete learned={100*gov['learned_ratio_vs_oracle']:.1f}%, "
            f"PCA-256={100*gov['pca256_ratio_vs_oracle']:.1f}% of oracle pixel r), ruling out linear "
            f"256->1024 subspace capacity as the primary bottleneck. Scaling decoder supervision 18x "
            f"(512 -> 9,150 unique images/epoch) yielded R3 ConvNeXt 2-way "
            f"{ft_r3.get('convnext_pairwise_2way', 0.0):.4f} (1tr) / "
            f"{avg_r3.get('convnext_pairwise_2way', 0.0):.4f} (avg) and best_eligible={best_eligible_source}. "
            f"The binding bottleneck is upstream single-subject EEG SNR and frozen semantic-only A0 UBM features "
            f"(reconstruction-specific UBM LoRA fine-tuning and/or multi-subject EEG data)."
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 6.5 — Capacity Verification & R3 Scale-Up")
    ap.add_argument(
        "--neuro-cache-json",
        type=Path,
        default=Path("/workspace/things-eeg2/stage5-neuro-cache/sub-01_ses-04_task-train_run-05_s0_d0.5.json"),
    )
    ap.add_argument("--manifest", type=Path, default=Path("/workspace/things-eeg2/dev.jsonl"))
    ap.add_argument("--things-root", type=Path, default=Path("/workspace/things-eeg2/nm000232"))
    ap.add_argument("--stage6-2-dir", type=Path, default=Path("/workspace/things-eeg2/stage6_2_native_rae"))
    ap.add_argument(
        "--stage6-3-report",
        type=Path,
        default=Path("/workspace/things-eeg2/stage6_3_amplitude_recovery/stage6_3_report.json"),
    )
    ap.add_argument(
        "--stage6-4-dir",
        type=Path,
        default=Path("/workspace/things-eeg2/stage6_4_directional_dino"),
    )
    ap.add_argument("--token-cache-dir", type=Path, default=Path("/tmp/stage6_3_cache/ubm_tokens"))
    ap.add_argument("--rae-cache-dir", type=Path, default=Path("/tmp/stage6_4_cache/rae_targets"))
    ap.add_argument("--rgb-cache-path", type=Path, default=Path("/tmp/stage6_5_cache/train_fit_rgb_u8.safetensors"))
    ap.add_argument("--output-dir", type=Path, default=Path("/workspace/things-eeg2/stage6_5_scaleup"))
    ap.add_argument(
        "--cohort-json",
        type=Path,
        default=ROOT / "docs/assets/audit/reconstruction_audit.json",
    )
    ap.add_argument("--expected-a0-sha256", type=str, default=DEFAULT_EXPECTED_A0_SHA256)
    ap.add_argument("--expected-r1-ckpt-sha256", type=str, default=DEFAULT_EXPECTED_R1_CKPT_SHA256)
    ap.add_argument("--expected-r2-ckpt-sha256", type=str, default=DEFAULT_EXPECTED_R2_CKPT_SHA256)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--split-seed", type=int, default=20260501)
    ap.add_argument("--train-seed", type=int, default=33)
    ap.add_argument("--max-epochs", type=int, default=12)
    ap.add_argument("--early-stop-patience", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--infonce-temp", type=float, default=0.07)
    ap.add_argument("--norm-scale", type=float, default=0.75)
    ap.add_argument("--latent-batch-size", type=int, default=32)
    ap.add_argument("--decoder-eff-batch-size", type=int, default=8)
    ap.add_argument("--decode-batch-size", type=int, default=16)
    ap.add_argument("--capacity-sample-count", type=int, default=128)
    ap.add_argument("--select-sample-count", type=int, default=256)
    ap.add_argument("--extra-stage6-2-count", type=int, default=64)
    ap.add_argument("--extra-stage6-3-count", type=int, default=436)
    ap.add_argument("--bootstrap-draws", type=int, default=2000)
    ap.add_argument("--capacity-only", action="store_true")
    ap.add_argument(
        "--eval-saved",
        action="store_true",
        help="Reuse already-completed capacity_report.json and r3_scaleup checkpoints/curve to run Section 4 final verification without retraining.",
    )
    args = ap.parse_args(argv)

    t_start = time.perf_counter()
    s62._enforce_fp32_no_tf32()
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    r3_dir = args.output_dir / "r3_scaleup"
    r3_dir.mkdir(parents=True, exist_ok=True)
    grids_dir = args.output_dir / "grids"
    grids_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[S6.5] Starting Stage 6.5 Capacity Verification & R3 Scale-Up on device={device} "
        f"| TF32_matmul={torch.backends.cuda.matmul.allow_tf32} "
        f"TF32_cudnn={torch.backends.cudnn.allow_tf32}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 0. Authoritative Official-Test Exclusion, Splits & Cohorts
    # ------------------------------------------------------------------
    neuro = json.loads(args.neuro_cache_json.read_text())
    neuro_st_path = args.neuro_cache_json.with_suffix(".safetensors")
    neuro_sha = sha256_file(neuro_st_path)

    train_rows = neuro["train_rows"]
    val_h_rows = neuro["val_holdout_rows"]
    val_m_rows = neuro["val_multirep_rows"]
    train_ids = [str(r["image_id"]) for r in train_rows]
    val_h_ids = [str(r["image_id"]) for r in val_h_rows]
    val_m_ids = [str(r["image_id"]) for r in val_m_rows]
    dev_all_ids = sorted(set(train_ids) | set(val_h_ids) | set(val_m_ids))

    official_test_report = verify_official_test_exclusion(
        dev_image_ids=dev_all_ids,
        manifest_path=args.manifest,
        neuro_meta=neuro,
        things_root=args.things_root,
    )
    print(
        f"[S6.5:Integrity] Official test exclusion verified: "
        f"official_test_images={official_test_report['authoritative_official_test_image_count']}, "
        f"overlap={official_test_report['official_test_id_overlap_count']}",
        flush=True,
    )

    manifest = RecordingManifest.read(args.manifest)
    image_map: dict[str, str] = {}
    for tr in manifest.trials:
        if tr.image_id is not None and tr.image_path is not None:
            image_map.setdefault(str(tr.image_id), str(tr.image_path))
    for r in train_rows + val_h_rows + val_m_rows:
        if r.get("stimulus_path"):
            image_map.setdefault(str(r["image_id"]), str(r["stimulus_path"]))
    missing = [iid for iid in dev_all_ids if iid not in image_map or not Path(image_map[iid]).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} stimulus images on disk (first 5: {missing[:5]})")

    splits = partition_development_images_disjoint(
        train_ids,
        select_fraction=0.10,
        calib_fraction=0.10,
        seed=int(args.split_seed),
        forbidden_eval_ids=sorted(set(val_h_ids) | set(val_m_ids)),
    )
    fit_idx = splits["train_fit_trial_indices"]
    sel_idx = splits["dev_select_trial_indices"]
    cal_idx = splits["dev_calib_trial_indices"]
    train_fit_trial_ids = [train_ids[i] for i in fit_idx]
    dev_select_trial_ids = [train_ids[i] for i in sel_idx]
    train_fit_unique_ids = sorted(splits["train_fit_image_ids"])

    print(f"[S6.5:Integrity] Hashing {len(dev_all_ids)} unique stimulus source images...", flush=True)
    source_hashes = {iid: sha256_file(image_map[iid]) for iid in dev_all_ids}
    overlap_report = verify_disjoint_content_hashes(
        {
            "train_fit": splits["train_fit_image_ids"],
            "dev_select": splits["dev_select_image_ids"],
            "dev_calib": splits["dev_calib_image_ids"],
            "dev_eval_union": sorted(set(val_h_ids) | set(val_m_ids)),
        },
        source_hashes,
    )
    print(
        f"[S6.5:Integrity] Zero ID & JPEG content overlap verified: {overlap_report['unique_image_counts']}",
        flush=True,
    )

    # Deterministic cohorts:
    #   - 128 dev_select images (identical to Stage 6.4) for Section 1 capacity verification
    #   - 256 fixed dev_select images (128 Stage 6.4 + 128 deterministic extras) for Section 3 selection
    #   - Fixed Stage 6.3 512-image validation cohort (12 historical + 64 S6.2 + 436 S6.3)
    dev_select_unique_sorted = sorted(splits["dev_select_image_ids"])
    rng_sel128 = np.random.default_rng(deterministic_seed("stage6_4_dev_select_128", base_seed=int(args.split_seed)))
    sel128_pick = sorted(
        rng_sel128.choice(len(dev_select_unique_sorted), size=int(args.capacity_sample_count), replace=False).tolist()
    )
    dev_select_128_ids = [dev_select_unique_sorted[i] for i in sel128_pick]

    rem_sel = [i for i in dev_select_unique_sorted if i not in set(dev_select_128_ids)]
    n_extra_sel = int(args.select_sample_count) - len(dev_select_128_ids)
    rng_sel_extra = np.random.default_rng(
        deterministic_seed("stage6_5_dev_select_extra_128", base_seed=int(args.split_seed))
    )
    extra_sel_pick = sorted(rng_sel_extra.choice(len(rem_sel), size=n_extra_sel, replace=False).tolist())
    dev_select_256_ids = list(dev_select_128_ids) + [rem_sel[i] for i in extra_sel_pick]
    assert len(dev_select_256_ids) == int(args.select_sample_count) and len(set(dev_select_256_ids)) == int(
        args.select_sample_count
    )

    audit = json.loads(args.cohort_json.read_text())
    cohort_12_ids = [str(i) for i in audit["cohort_image_ids"]]
    shared_val_ids = sorted(set(val_h_ids) & set(val_m_ids))
    pool_after_12 = [i for i in shared_val_ids if i not in set(cohort_12_ids)]
    rng_64 = np.random.default_rng(int(args.split_seed))
    extra_64_ids = [
        pool_after_12[i]
        for i in sorted(rng_64.choice(len(pool_after_12), size=int(args.extra_stage6_2_count), replace=False).tolist())
    ]
    existing_76_ids = list(cohort_12_ids) + list(extra_64_ids)
    pool_after_76 = [i for i in shared_val_ids if i not in set(existing_76_ids)]
    rng_436 = np.random.default_rng(deterministic_seed("stage6_3_extra_436", base_seed=int(args.split_seed)))
    extra_436_ids = [
        pool_after_76[i]
        for i in sorted(rng_436.choice(len(pool_after_76), size=int(args.extra_stage6_3_count), replace=False).tolist())
    ]
    verify_512_ids = list(existing_76_ids) + list(extra_436_ids)
    assert len(verify_512_ids) == 512 and len(set(verify_512_ids)) == 512

    if args.stage6_3_report.is_file():
        s63_rep = json.loads(args.stage6_3_report.read_text())
        s63_gains = {
            "first_trial": (
                float(s63_rep["dev_calib_gain_selection"]["first_trial"]["selected_gain_g"]),
                float(s63_rep["dev_calib_gain_selection"]["first_trial"]["selected_gain_s"]),
            ),
            "averaged": (
                float(s63_rep["dev_calib_gain_selection"]["averaged"]["selected_gain_g"]),
                float(s63_rep["dev_calib_gain_selection"]["averaged"]["selected_gain_s"]),
            ),
        }
    else:
        s63_gains = {"first_trial": (32.0, 4.0), "averaged": (1.0, 32.0)}

    # Verify R1 & R2 checkpoints
    r1_dir = args.stage6_2_dir / "r1_a0_lplora"
    r1_ckpt_path = r1_dir / "best.safetensors"
    r1_receipt = json.loads((r1_dir / "complete.json").read_text())
    r1_ckpt_sha = sha256_file(r1_ckpt_path)
    if args.expected_r1_ckpt_sha256 and r1_ckpt_sha != args.expected_r1_ckpt_sha256:
        raise ValueError(f"R1 checkpoint SHA mismatch: {r1_ckpt_sha}")

    r2_dir = args.stage6_4_dir / "r2_directional_dino"
    r2_ckpt_path = r2_dir / "best.safetensors"
    r2_receipt = json.loads((r2_dir / "complete.json").read_text())
    r2_ckpt_sha = sha256_file(r2_ckpt_path)
    if args.expected_r2_ckpt_sha256 and r2_ckpt_sha != args.expected_r2_ckpt_sha256:
        raise ValueError(f"R2 checkpoint SHA mismatch: {r2_ckpt_sha}")
    if r2_ckpt_sha != r2_receipt.get("checkpoint_sha256"):
        raise ValueError("R2 checkpoint SHA mismatch vs Stage 6.4 complete.json")
    model_kwargs = dict(r2_receipt["run_binding"]["model_kwargs"])

    # Load frozen RecoveryRAE("large") & bound 14,415-image RAE target bank
    rae = f3._decoder(str(device))
    rae.load()
    rae.model.requires_grad_(False).eval()
    assert_all_frozen(rae.model, label="RecoveryRAE_large")
    rae_state_sha_init = model_state_dict_sha256(rae.model)
    print(
        f"[S6.5:RAE] Loaded frozen RecoveryRAE('large') rev={rae.revision} state_sha={rae_state_sha_init[:16]}",
        flush=True,
    )

    y_bank = s62._load_or_extract_rae_bank(
        rae=rae,
        image_map=image_map,
        all_image_ids=dev_all_ids,
        source_hashes=source_hashes,
        cache_dir=args.rae_cache_dir,
        batch_size=32,
    )
    if model_state_dict_sha256(rae.model) != rae_state_sha_init:
        raise RuntimeError("Frozen RecoveryRAE mutated during target bank load!")

    # Load R2 checkpoint & verify reference RMS buffers
    model_r2 = f3.load_readout(r2_ckpt_path, device=device)
    model_r2.requires_grad_(False).eval()
    r2_state_sha = model_state_dict_sha256(model_r2)
    ref_g = float(model_r2.ref_g.item())
    ref_s = float(model_r2.ref_s.item())
    y_mean_cpu = model_r2.y_mean.detach().float().cpu().clone()

    # Cross-verify ref_g, ref_s against unique train_fit targets
    fit_u_y_check = y_bank.grids.index_select(0, y_bank.indices_for(train_fit_unique_ids))
    ref_g_check, ref_s_check = compute_reference_rms(fit_u_y_check, y_mean_cpu, batch_size=64)
    del fit_u_y_check
    if not (math.isclose(ref_g, ref_g_check, abs_tol=1e-5) and math.isclose(ref_s, ref_s_check, abs_tol=1e-5)):
        raise RuntimeError(f"R2 ref RMS buffers ({ref_g}, {ref_s}) disagree with train_fit ({ref_g_check}, {ref_s_check})")

    mean_rgb, mean_raw_stats = decode_raw_with_stats(
        rae, y_mean_cpu, batch_size=1, device=device, reject_nonfinite=True, label="train_mean"
    )
    assert mean_rgb is not None

    # ------------------------------------------------------------------
    # 1. Section 1: Architectural Capacity Verification (GATE BEFORE TRAINING!)
    # ------------------------------------------------------------------
    cap_json_path = args.output_dir / "capacity_report.json"
    if args.eval_saved and cap_json_path.is_file():
        capacity_report = json.loads(cap_json_path.read_text())
        print(
            f"[S6.5:Cap] Loaded verified saved capacity_report.json "
            f"(decision={capacity_report['governing_decision']['decision_status']})",
            flush=True,
        )
    else:
        capacity_report = _run_capacity_verification(
            model_r2=model_r2,
            rae=rae,
            y_bank=y_bank,
            train_fit_unique_ids=train_fit_unique_ids,
            dev_select_128_ids=dev_select_128_ids,
            image_map=image_map,
            mean_rgb=mean_rgb,
            grids_dir=grids_dir,
            decode_batch_size=int(args.decode_batch_size),
            device=device,
        )
        write_json(cap_json_path, capacity_report)

    rae_state_sha_post_cap = model_state_dict_sha256(rae.model)
    if rae_state_sha_post_cap != rae_state_sha_init:
        raise RuntimeError("Frozen RecoveryRAE mutated during Section 1 capacity verification!")

    gov_cap = capacity_report["governing_decision"]
    if not gov_cap["proceed_to_r3_training"] or args.capacity_only:
        rec = _build_next_step_recommendation(
            capacity_report=capacity_report,
            best_eligible_source="none_stopped_at_capacity_gate",
            r3_beat_incumbents=False,
            promote_selected=False,
            verification_reports=None,
        )
        verdict = (
            f"STOPPED BEFORE TRAINING ({gov_cap['decision_status']}; "
            f"min_sufficient_pca_dim={gov_cap['min_sufficient_pca_dim']})"
            if not gov_cap["proceed_to_r3_training"]
            else f"CAPACITY_ONLY COMPLETE ({gov_cap['decision_status']})"
        )
        report = {
            "stage": "6.5",
            "title": "Stage 6.5 — Capacity Verification & Reconstruction Training Scale-Up (R3)",
            "elapsed_s": round(time.perf_counter() - t_start, 2),
            "stopped_before_training": not gov_cap["proceed_to_r3_training"],
            "integrity": {
                "neuro_cache_sha256": neuro_sha,
                "official_test_exclusion": official_test_report,
                "overlap_report": overlap_report,
                "r1_checkpoint_sha256": r1_ckpt_sha,
                "r2_checkpoint_sha256": r2_ckpt_sha,
                "rae_state_sha256_init": rae_state_sha_init,
                "rae_state_sha256_end": rae_state_sha_post_cap,
                "rae_frozen_verified": (rae_state_sha_init == rae_state_sha_post_cap),
                "rae_target_bank_binding_digest": y_bank.binding_digest(),
            },
            "capacity_verification": capacity_report,
            "next_step_recommendation": rec,
            "promote": False,
            "verdict": verdict,
        }
        write_json(args.output_dir / "stage6_5_report.json", report)
        print(f"[S6.5] {verdict}", flush=True)
        return 0

    print(
        f"[S6.5:Cap] Gate PASSED ({gov_cap['decision_status']}); proceeding to Section 2 (R3 scale-up)!",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 2. Load Bound FP16 A0 UBM Tokens & Cache All 9,150 Unique RGB Targets Once
    # ------------------------------------------------------------------
    tok_manifest_path = args.token_cache_dir / "r1_tokens_fp16.manifest.json"
    if not tok_manifest_path.exists():
        raise FileNotFoundError(f"Expected cached bound R1 UBM tokens at {tok_manifest_path}")
    tok_saved = json.loads(tok_manifest_path.read_text())
    if tok_saved["binding"]["backbone_checkpoint_sha256"] != args.expected_a0_sha256:
        raise ValueError("Cached R1 UBM tokens backbone SHA mismatch")
    if tok_saved["binding"]["neuro_cache_sha256"] != neuro_sha:
        raise ValueError("Cached R1 UBM tokens neuro_cache_sha256 mismatch")
    tokens_r1, r1_tokens_sha = load_bound_ubm_tokens(
        tok_manifest_path,
        tok_saved["binding"],
        expected_counts={
            "train_fit": len(fit_idx),
            "dev_select": len(sel_idx),
            "dev_calib": len(cal_idx),
            "val_holdout": len(val_h_ids),
            "val_multirep": len(val_m_ids),
        },
    )
    print(f"[S6.5:Tokens] Loaded bound A0 UBM tokens sha={r1_tokens_sha[:16]}", flush=True)

    train_fit_rgb_u8, rgb_cache_binding = _load_or_cache_rgb_u8(
        unique_ids=train_fit_unique_ids,
        image_map=image_map,
        source_hashes=source_hashes,
        cache_path=args.rgb_cache_path,
    )
    fit_id_to_u_pos = {iid: idx for idx, iid in enumerate(train_fit_unique_ids)}

    # Map each unique train_fit image -> sorted list of trial indices inside train_fit
    fit_img_to_trials: dict[str, list[int]] = {}
    for pos, iid in enumerate(train_fit_trial_ids):
        fit_img_to_trials.setdefault(iid, []).append(pos)
    total_train_fit_trials = len(train_fit_trial_ids)
    train_fit_y_idx = y_bank.indices_for(train_fit_trial_ids)

    # Load R1 incumbent (with Stage 6.4 ref_g, ref_s buffers for normalized R1 comparison)
    model_r1 = f3.load_readout(r1_ckpt_path, device=device)
    model_r1.set_reference_rms(ref_g, ref_s)
    model_r1.requires_grad_(False).eval()
    r1_state_sha = model_state_dict_sha256(model_r1)

    # Initialize R3 from Stage 6.4 R2 epoch 5 checkpoint
    model_r3 = f3.load_readout(r2_ckpt_path, device=device)
    model_r3.requires_grad_(True)
    r3_init_state_sha = model_state_dict_sha256(model_r3)
    assert r3_init_state_sha == r2_state_sha

    # Pre-training gradient-flow check through normalize_native_delta & frozen RAE
    first_fit_y = y_bank.gather_fp32(train_fit_y_idx[:1], device="cpu")
    first_fit_rgb = train_fit_rgb_u8[fit_id_to_u_pos[train_fit_trial_ids[0]]].float() / 255.0
    grad_check = s64._verify_gradient_flow_through_norm_and_frozen_decoder(
        model=model_r3,
        rae=rae,
        x_sample=tokens_r1["train_fit"][:1],
        y_sample=first_fit_y,
        rgb_sample=first_fit_rgb.unsqueeze(0),
        norm_scale=float(args.norm_scale),
        device=device,
    )
    print(
        f"[S6.5:GradCheck] PASSED: nonzero={grad_check['nonzero_grad_tensors']}/"
        f"{grad_check['total_trainable_tensors']} li_only_grad_norm={grad_check['li_only_total_grad_norm']:.6f}",
        flush=True,
    )

    # Benchmark decoder microbatches 1, 2, 4, 8 and pick largest safe size
    probe_u_ids = train_fit_unique_ids[:8]
    probe_t_pos = [fit_img_to_trials[iid][0] for iid in probe_u_ids]
    probe_x = tokens_r1["train_fit"][torch.tensor(probe_t_pos, dtype=torch.long)]
    probe_y = y_bank.gather_fp32(y_bank.indices_for(probe_u_ids), device="cpu")
    probe_rgb_u8 = train_fit_rgb_u8[:8]
    best_microbatch, mb_bench = _benchmark_decoder_microbatches(
        model=model_r3,
        rae=rae,
        x_probe=probe_x,
        y_probe=probe_y,
        rgb_probe_u8=probe_rgb_u8,
        norm_scale=float(args.norm_scale),
        device=device,
        candidates=(1, 2, 4, 8),
    )
    del probe_x, probe_y, probe_rgb_u8
    print(
        f"[S6.5:MicrobatchBench] Selected largest safe microbatch={best_microbatch} "
        f"(eff_bs={args.decoder_eff_batch_size}, grad_accum={int(args.decoder_eff_batch_size) // best_microbatch})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 3. Pre-Training Incumbent Evaluation on 256 Fixed dev_select Images
    # ------------------------------------------------------------------
    sel256_target_rgb, sel256_conv_t, sel256_conv_t_unit = s63._load_target_rgb_and_convnext(
        dev_select_256_ids, image_map, device
    )

    def _eval_sel256(m: ReconstructionFirstReadout) -> dict[str, Any]:
        return s64._evaluate_dev_select_128(
            model=m,
            rae=rae,
            x_dev_select=tokens_r1["dev_select"],
            dev_select_trial_ids=dev_select_trial_ids,
            dev_select_128_ids=dev_select_256_ids,
            sel_target_rgb=sel256_target_rgb,
            mean_rgb=mean_rgb,
            sel_conv_t=sel256_conv_t,
            sel_conv_t_unit=sel256_conv_t_unit,
            norm_scale=float(args.norm_scale),
            batch_size=int(args.latent_batch_size),
            decode_batch_size=int(args.decode_batch_size),
            device=device,
        )

    incumbent_r1_sel256 = _eval_sel256(model_r1)
    incumbent_r2_sel256 = _eval_sel256(model_r2)
    print(
        f"[S6.5:Incumbent:r1_norm] sel256={incumbent_r1_sel256['selection_score']:.4f} "
        f"[1tr:c2w={incumbent_r1_sel256['first_trial']['metrics']['convnext_pairwise_2way']:.4f},"
        f"e4={incumbent_r1_sel256['first_trial']['metrics']['edge_4x4_residual_cos']:+.4f},"
        f"rr={incumbent_r1_sel256['first_trial']['metrics']['pixel_residual_pearson_r']:+.4f}; "
        f"avg:c2w={incumbent_r1_sel256['averaged']['metrics']['convnext_pairwise_2way']:.4f},"
        f"e4={incumbent_r1_sel256['averaged']['metrics']['edge_4x4_residual_cos']:+.4f},"
        f"rr={incumbent_r1_sel256['averaged']['metrics']['pixel_residual_pearson_r']:+.4f}]",
        flush=True,
    )
    print(
        f"[S6.5:Incumbent:r2_norm] sel256={incumbent_r2_sel256['selection_score']:.4f} "
        f"[1tr:c2w={incumbent_r2_sel256['first_trial']['metrics']['convnext_pairwise_2way']:.4f},"
        f"e4={incumbent_r2_sel256['first_trial']['metrics']['edge_4x4_residual_cos']:+.4f},"
        f"rr={incumbent_r2_sel256['first_trial']['metrics']['pixel_residual_pearson_r']:+.4f}; "
        f"avg:c2w={incumbent_r2_sel256['averaged']['metrics']['convnext_pairwise_2way']:.4f},"
        f"e4={incumbent_r2_sel256['averaged']['metrics']['edge_4x4_residual_cos']:+.4f},"
        f"rr={incumbent_r2_sel256['averaged']['metrics']['pixel_residual_pearson_r']:+.4f}]",
        flush=True,
    )

    run_binding = {
        "stage": "6.5",
        "run_name": "r3_scaleup",
        "init_r2_ckpt_sha256": r2_ckpt_sha,
        "incumbent_r1_ckpt_sha256": r1_ckpt_sha,
        "backbone_a0_sha256": args.expected_a0_sha256,
        "rae_state_sha256": rae_state_sha_init,
        "rae_bank_binding_digest": y_bank.binding_digest(),
        "rgb_cache_binding_digest": rgb_cache_binding,
        "tokens_sha256": r1_tokens_sha,
        "model_kwargs": model_kwargs,
        "ref_g": ref_g,
        "ref_s": ref_s,
        "norm_scale": float(args.norm_scale),
        "train_cfg": {
            "seed": int(args.train_seed),
            "max_epochs": int(args.max_epochs),
            "early_stop_patience": int(args.early_stop_patience),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "grad_clip": float(args.grad_clip),
            "infonce_temp": float(args.infonce_temp),
            "latent_batch_size": int(args.latent_batch_size),
            "decoder_eff_batch_size": int(args.decoder_eff_batch_size),
            "decoder_microbatch": int(best_microbatch),
            "unique_images_per_epoch": len(train_fit_unique_ids),
            "interleaved_no_warmup": True,
            "rotating_single_rep_per_epoch": True,
            "cosine_min_ratio": 0.05,
        },
    }
    run_id = digest(run_binding)

    best_selected_path = r3_dir / "best_selected.safetensors"
    r3_best_path = r3_dir / "r3_best.safetensors"

    if args.eval_saved and (r3_dir / "complete.json").is_file() and (r3_dir / "curve.json").is_file():
        saved_comp = json.loads((r3_dir / "complete.json").read_text())
        history = json.loads((r3_dir / "curve.json").read_text())
        best_r3_epoch = int(saved_comp["best_r3_epoch"])
        best_r3_score = float(saved_comp["best_r3_score"])
        r3_best_sha = sha256_file(r3_best_path)
        if r3_best_sha != saved_comp["r3_best_checkpoint_sha256"]:
            raise ValueError("Saved r3_best.safetensors SHA mismatch vs complete.json!")
        best_eligible_source = str(saved_comp["best_eligible_source"])
        best_eligible_score = float(saved_comp["best_eligible_score"])
        best_selected_sha = sha256_file(best_selected_path)
        if best_selected_sha != saved_comp["best_selected_checkpoint_sha256"]:
            raise ValueError("Saved best_selected.safetensors SHA mismatch vs complete.json!")
        early_stopped = bool(saved_comp["early_stopped"])
        early_stop_epoch = saved_comp.get("early_stop_epoch")
        total_latent_steps = int(saved_comp["total_latent_steps"])
        total_decoder_steps = int(saved_comp["total_decoder_steps"])
        rae_state_sha_post_train = model_state_dict_sha256(rae.model)
        del model_r3, train_fit_rgb_u8
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(
            f"[S6.5:EvalSaved] Loaded verified R3 checkpoints & {len(history)}-epoch curve without retraining "
            f"(best_eligible={best_eligible_source} @ {best_eligible_score:.4f}, best_r3=ep{best_r3_epoch:02d})",
            flush=True,
        )
    else:
        # Initialize best_eligible to the stronger incumbent (strictly > lets earliest/incumbent win ties)
        if float(incumbent_r1_sel256["selection_score"]) >= float(incumbent_r2_sel256["selection_score"]):
            best_eligible_score = float(incumbent_r1_sel256["selection_score"])
            best_eligible_source = "r1_norm"
            best_selected_sha = s64._save_r2_checkpoint(
                best_selected_path,
                model_r1,
                model_kwargs=model_kwargs,
                epoch=0,
                selection_score=best_eligible_score,
                run_id=run_id,
            )
        else:
            best_eligible_score = float(incumbent_r2_sel256["selection_score"])
            best_eligible_source = "r2_norm"
            best_selected_sha = s64._save_r2_checkpoint(
                best_selected_path,
                model_r2,
                model_kwargs=model_kwargs,
                epoch=0,
                selection_score=best_eligible_score,
                run_id=run_id,
            )
        print(
            f"[S6.5:SelectInit] Best incumbent before R3 training: {best_eligible_source} "
            f"(sel256={best_eligible_score:.4f})",
            flush=True,
        )

        # ------------------------------------------------------------------
        # 4. Train R3 (Interleaved Latent + Full-9,150 Decoder Supervision, Patience-4 Early Stopping)
        # ------------------------------------------------------------------
        torch.manual_seed(int(args.train_seed))
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(args.train_seed))

        optimizer = torch.optim.AdamW(
            model_r3.parameters(),
            lr=float(args.lr),
            weight_decay=float(args.weight_decay),
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=int(args.max_epochs),
            eta_min=0.05 * float(args.lr),
        )

        best_r3_score = -float("inf")
        best_r3_epoch = -1
        r3_best_sha = ""
        no_improve_epochs = 0
        early_stopped = False
        early_stop_epoch: int | None = None
        seen_trial_indices: set[int] = set()
        history: list[dict[str, Any]] = []
        total_latent_steps = 0
        total_decoder_steps = 0
        lat_bs = int(args.latent_batch_size)
        dec_eff_bs = int(args.decoder_eff_batch_size)

        for ep in range(1, int(args.max_epochs) + 1):
            ep_t0 = time.perf_counter()
            lr_now = float(optimizer.param_groups[0]["lr"])
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            # Deterministic 1-EEG-rep-per-image rotating schedule over ALL 9,150 unique images
            ep_trials, ep_ids = build_rotating_epoch_trial_schedule(
                train_fit_unique_ids,
                fit_img_to_trials,
                epoch=ep,
                base_seed=int(args.train_seed),
            )
            seen_trial_indices.update(ep_trials)
            assert len(ep_trials) == len(train_fit_unique_ids) == len(set(ep_ids))

            model_r3.train()
            rae.model.eval()

            lat_sums = {"loss": 0.0, "lg": 0.0, "ls": 0.0, "lc": 0.0}
            dec_sums = {"loss": 0.0, "lg": 0.0, "ls": 0.0, "li": 0.0}
            lat_gn_pre: list[float] = []
            lat_gn_post: list[float] = []
            dec_gn_pre: list[float] = []
            dec_gn_post: list[float] = []
            gpu_samples: list[dict[str, float]] = []
            ep_lat_steps = 0
            ep_dec_steps = 0
            ep_dec_imgs = 0
            n_ep = len(ep_trials)

            for chunk_idx, chunk_start in enumerate(range(0, n_ep, lat_bs)):
                chunk_stop = min(chunk_start + lat_bs, n_ep)
                chunk_trials = ep_trials[chunk_start:chunk_stop]
                chunk_ids = ep_ids[chunk_start:chunk_stop]
                if len(set(chunk_ids)) != len(chunk_ids):
                    raise RuntimeError("Duplicate image ID in latent chunk!")

                # (A) Interleaved Latent Update on this chunk (32 unique images; final chunk 30 >= 2)
                idx_t = torch.tensor(chunk_trials, dtype=torch.long)
                xb = tokens_r1["train_fit"][idx_t].to(device, dtype=torch.float32)
                yb = y_bank.gather_fp32(train_fit_y_idx[idx_t], device=device)

                optimizer.zero_grad(set_to_none=True)
                pred_delta = model_r3.predict_delta(xb)
                lg = centered_global_cosine_loss(pred_delta, yb, model_r3.y_mean)
                ls = spatial_patch_cosine_loss(pred_delta, yb, model_r3.y_mean)
                lc = symmetric_global_infonce_loss(
                    pred_delta, yb, model_r3.y_mean, temperature=float(args.infonce_temp)
                )
                loss_lat = lg + ls + lc
                if not torch.isfinite(loss_lat):
                    raise RuntimeError(f"Nonfinite latent loss at ep={ep} chunk={chunk_idx}: {loss_lat}")
                loss_lat.backward()
                pre_gn = assert_finite_gradients(model_r3)
                torch.nn.utils.clip_grad_norm_(model_r3.parameters(), float(args.grad_clip))
                post_gn = assert_finite_gradients(model_r3)
                optimizer.step()

                lat_sums["loss"] += float(loss_lat.item())
                lat_sums["lg"] += float(lg.item())
                lat_sums["ls"] += float(ls.item())
                lat_sums["lc"] += float(lc.item())
                lat_gn_pre.append(pre_gn)
                lat_gn_post.append(post_gn)
                ep_lat_steps += 1
                total_latent_steps += 1
                del xb, yb, pred_delta, lg, ls, lc, loss_lat

                # (B) Interleaved Decoder-Supervised Updates on sub-batches of effective size 8
                for sub_start in range(0, len(chunk_trials), dec_eff_bs):
                    sub_stop = min(sub_start + dec_eff_bs, len(chunk_trials))
                    sub_trials = chunk_trials[sub_start:sub_stop]
                    sub_ids = chunk_ids[sub_start:sub_stop]
                    sub_n = len(sub_trials)

                    optimizer.zero_grad(set_to_none=True)
                    for mb_start in range(0, sub_n, best_microbatch):
                        mb_stop = min(mb_start + best_microbatch, sub_n)
                        mb_trials = sub_trials[mb_start:mb_stop]
                        mb_ids = sub_ids[mb_start:mb_stop]
                        mb_n = len(mb_trials)

                        mb_t_idx = torch.tensor(mb_trials, dtype=torch.long)
                        mb_u_idx = torch.tensor([fit_id_to_u_pos[iid] for iid in mb_ids], dtype=torch.long)
                        xb_d = tokens_r1["train_fit"][mb_t_idx].to(device, dtype=torch.float32)
                        yb_d = y_bank.gather_fp32(train_fit_y_idx[mb_t_idx], device=device)
                        tb_d = train_fit_rgb_u8[mb_u_idx].to(device, dtype=torch.float32) / 255.0

                        pred_d = model_r3.predict_delta(xb_d)
                        z_norm = normalize_native_delta(
                            pred_d, model_r3.y_mean, model_r3.ref_g, model_r3.ref_s, scale=float(args.norm_scale)
                        )
                        pred_rgb_raw = rae.decode_raw(z_norm)
                        lg_d = centered_global_cosine_loss(pred_d, yb_d, model_r3.y_mean)
                        ls_d = spatial_patch_cosine_loss(pred_d, yb_d, model_r3.y_mean)
                        li_d = multiscale_rgb_l1_loss(pred_rgb_raw, tb_d)
                        loss_d = lg_d + ls_d + 2.0 * li_d
                        if not torch.isfinite(loss_d):
                            raise RuntimeError(f"Nonfinite decoder loss at ep={ep} chunk={chunk_idx}: {loss_d}")

                        # Exact sample-weighted accumulation across microbatches
                        (loss_d * (float(mb_n) / float(sub_n))).backward()

                        dec_sums["loss"] += float(loss_d.item()) * mb_n
                        dec_sums["lg"] += float(lg_d.item()) * mb_n
                        dec_sums["ls"] += float(ls_d.item()) * mb_n
                        dec_sums["li"] += float(li_d.item()) * mb_n
                        ep_dec_imgs += mb_n
                        del xb_d, yb_d, tb_d, pred_d, z_norm, pred_rgb_raw, lg_d, ls_d, li_d, loss_d

                    d_pre = assert_finite_gradients(model_r3)
                    torch.nn.utils.clip_grad_norm_(model_r3.parameters(), float(args.grad_clip))
                    d_post = assert_finite_gradients(model_r3)
                    optimizer.step()
                    dec_gn_pre.append(d_pre)
                    dec_gn_post.append(d_post)
                    ep_dec_steps += 1
                    total_decoder_steps += 1

                # Sample GPU utilization periodically during training (~10 samples per epoch)
                if chunk_idx % 30 == 15:
                    tel = _sample_gpu_telemetry()
                    if tel is not None:
                        gpu_samples.append(tel)

            scheduler.step()
            assert ep_dec_imgs == len(train_fit_unique_ids)

            if device.type == "cuda":
                ep_peak_alloc_mb = float(torch.cuda.max_memory_allocated(device) / 1e6)
                ep_peak_res_mb = float(torch.cuda.max_memory_reserved(device) / 1e6)
            else:
                ep_peak_alloc_mb = 0.0
                ep_peak_res_mb = 0.0

            # Evaluate dev_select latent diagnostics & 256-image decoded selection score
            dev_lat_diag = s64._evaluate_latent_diagnostics(
                model=model_r3,
                x_tokens=tokens_r1["dev_select"],
                y_bank=y_bank,
                trial_image_ids=dev_select_trial_ids,
                norm_scale=float(args.norm_scale),
                infonce_temp=float(args.infonce_temp),
                batch_size=int(args.latent_batch_size),
                device=device,
            )
            sel_block = _eval_sel256(model_r3)
            sc = float(sel_block["selection_score"])

            is_best_r3 = False
            if sc > best_r3_score:
                best_r3_score = sc
                best_r3_epoch = ep
                is_best_r3 = True
                r3_best_sha = s64._save_r2_checkpoint(
                    r3_best_path,
                    model_r3,
                    model_kwargs=model_kwargs,
                    epoch=ep,
                    selection_score=sc,
                    run_id=run_id,
                )

            is_best_eligible = False
            if sc > best_eligible_score:
                best_eligible_score = sc
                best_eligible_source = f"r3_ep{ep:02d}"
                no_improve_epochs = 0
                is_best_eligible = True
                best_selected_sha = s64._save_r2_checkpoint(
                    best_selected_path,
                    model_r3,
                    model_kwargs=model_kwargs,
                    epoch=ep,
                    selection_score=sc,
                    run_id=run_id,
                )
            else:
                no_improve_epochs += 1

            ep_dt = time.perf_counter() - ep_t0
            gpu_util_mean = (
                float(np.mean([g["gpu_util_pct"] for g in gpu_samples])) if gpu_samples else None
            )
            gpu_util_max = (
                float(np.max([g["gpu_util_pct"] for g in gpu_samples])) if gpu_samples else None
            )

            ep_rec = {
                "epoch": ep,
                "lr": lr_now,
                "elapsed_s": round(ep_dt, 2),
                "coverage": {
                    "unique_images_epoch": ep_dec_imgs,
                    "cumulative_unique_trials_seen": len(seen_trial_indices),
                    "total_train_fit_trials": total_train_fit_trials,
                    "trial_coverage_fraction": len(seen_trial_indices) / max(total_train_fit_trials, 1),
                },
                "train_latent": {
                    **{k: v / max(ep_lat_steps, 1) for k, v in lat_sums.items()},
                    "n_steps": ep_lat_steps,
                    "grad_norm_pre_clip_mean": float(np.mean(lat_gn_pre)),
                    "grad_norm_pre_clip_max": float(np.max(lat_gn_pre)),
                    "grad_norm_post_clip_mean": float(np.mean(lat_gn_post)),
                },
                "train_decoder": {
                    **{k: v / max(ep_dec_imgs, 1) for k, v in dec_sums.items()},
                    "n_images": ep_dec_imgs,
                    "n_steps": ep_dec_steps,
                    "microbatch": int(best_microbatch),
                    "grad_norm_pre_clip_mean": float(np.mean(dec_gn_pre)),
                    "grad_norm_pre_clip_max": float(np.max(dec_gn_pre)),
                    "grad_norm_post_clip_mean": float(np.mean(dec_gn_post)),
                },
                "gpu_telemetry": {
                    "peak_allocated_mb": round(ep_peak_alloc_mb, 1),
                    "peak_reserved_mb": round(ep_peak_res_mb, 1),
                    "gpu_util_pct_mean": round(gpu_util_mean, 1) if gpu_util_mean is not None else None,
                    "gpu_util_pct_max": round(gpu_util_max, 1) if gpu_util_max is not None else None,
                    "n_util_samples": len(gpu_samples),
                },
                "dev_select_latent_diag": dev_lat_diag,
                "dev_select_256": sel_block,
                "is_best_r3": is_best_r3,
                "is_best_eligible": is_best_eligible,
                "no_improve_epochs": no_improve_epochs,
            }
            history.append(ep_rec)

            m1 = sel_block["first_trial"]["metrics"]
            ma = sel_block["averaged"]["metrics"]
            print(
                f"[S6.5:Ep {ep:02d}/{args.max_epochs}] lr={lr_now:.2e} "
                f"| lat={ep_rec['train_latent']['loss']:.4f}(gn={ep_rec['train_latent']['grad_norm_pre_clip_mean']:.2f}) "
                f"| dec={ep_rec['train_decoder']['loss']:.4f}(Li={ep_rec['train_decoder']['li']:.4f},gn={ep_rec['train_decoder']['grad_norm_pre_clip_mean']:.2f}) "
                f"| sel256={sc:.4f} [1tr:c2w={m1['convnext_pairwise_2way']:.4f},e4={m1['edge_4x4_residual_cos']:+.4f},rr={m1['pixel_residual_pearson_r']:+.4f}; "
                f"avg:c2w={ma['convnext_pairwise_2way']:.4f},e4={ma['edge_4x4_residual_cos']:+.4f},rr={ma['pixel_residual_pearson_r']:+.4f}] "
                f"| vram={ep_peak_alloc_mb:.0f}MB gpu={gpu_util_mean or 0:.0f}% cov={100*ep_rec['coverage']['trial_coverage_fraction']:.1f}% "
                f"no_imp={no_improve_epochs}/{args.early_stop_patience}"
                f"{' *BEST_ELIGIBLE*' if is_best_eligible else (' *BEST_R3*' if is_best_r3 else '')} ({ep_dt:.1f}s)",
                flush=True,
            )

            # Save incremental curve after every epoch for resilience
            write_json(r3_dir / "curve.json", history)

            if no_improve_epochs >= int(args.early_stop_patience):
                early_stopped = True
                early_stop_epoch = ep
                print(
                    f"[S6.5:EarlyStop] Triggered after epoch {ep} ({no_improve_epochs} consecutive epochs "
                    f"without beating best_eligible={best_eligible_source} @ {best_eligible_score:.4f})",
                    flush=True,
                )
                break

        # Verify frozen RAE remained bit-identical through all training epochs
        rae_state_sha_post_train = model_state_dict_sha256(rae.model)
        if rae_state_sha_post_train != rae_state_sha_init:
            raise RuntimeError("Frozen RecoveryRAE mutated during Stage 6.5 training!")

        # Free RGB cache & optimizer before full verification
        del model_r3, optimizer, scheduler, train_fit_rgb_u8
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 5. Strictly Reload & Verify Best R3 and Selected Eligible Checkpoints
    # ------------------------------------------------------------------
    model_r3_best = f3.load_readout(r3_best_path, device=device)
    model_r3_best.requires_grad_(False).eval()
    assert_all_frozen(model_r3_best, label="Stage6_5_R3_Best")
    r3_best_state_sha_init = model_state_dict_sha256(model_r3_best)

    model_selected = f3.load_readout(best_selected_path, device=device)
    model_selected.requires_grad_(False).eval()
    assert_all_frozen(model_selected, label="Stage6_5_Best_Selected")
    selected_state_sha_init = model_state_dict_sha256(model_selected)

    for lbl, mdl in (("r3_best", model_r3_best), ("best_selected", model_selected)):
        if not (
            math.isclose(float(mdl.ref_g.item()), ref_g, abs_tol=1e-7)
            and math.isclose(float(mdl.ref_s.item()), ref_s, abs_tol=1e-7)
        ):
            raise RuntimeError(f"Reloaded {lbl} ref_g/ref_s mismatch!")

    probe_x_sel = tokens_r1["dev_select"][: min(8, len(tokens_r1["dev_select"]))]
    with torch.no_grad():
        p1 = model_selected.predict_delta(probe_x_sel.to(device, dtype=torch.float32)).float().cpu()
        p2 = model_selected.predict_delta(probe_x_sel.to(device, dtype=torch.float32)).float().cpu()
    if not torch.equal(p1, p2):
        raise RuntimeError("Reloaded selected checkpoint is nondeterministic!")
    probe_sha = f3._tensor_hash(p1)

    r3_beat_incumbents = best_eligible_source.startswith("r3_ep")
    selected_mode_key = "r3_norm" if r3_beat_incumbents else best_eligible_source

    complete_receipt = {
        "stage": "6.5",
        "run_name": "r3_scaleup",
        "run_id": run_id,
        "run_binding": run_binding,
        "epochs_completed": len(history),
        "early_stopped": early_stopped,
        "early_stop_epoch": early_stop_epoch,
        "best_r3_epoch": best_r3_epoch,
        "best_r3_score": best_r3_score,
        "r3_best_checkpoint_sha256": r3_best_sha,
        "best_eligible_source": best_eligible_source,
        "best_eligible_score": best_eligible_score,
        "selected_mode_key": selected_mode_key,
        "r3_beat_incumbents": r3_beat_incumbents,
        "best_selected_checkpoint_sha256": best_selected_sha,
        "probe_output_sha256": probe_sha,
        "reload_verified": True,
        "total_latent_steps": total_latent_steps,
        "total_decoder_steps": total_decoder_steps,
    }
    write_json(r3_dir / "complete.json", complete_receipt)
    print(
        f"[S6.5:Reload] Verified best_eligible={best_eligible_source} (score={best_eligible_score:.4f}) "
        f"| best_r3=ep{best_r3_epoch:02d} (score={best_r3_score:.4f}) | r3_beat_incumbents={r3_beat_incumbents}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 6. Full-Gallery Native DINO Latent Evaluation (R1 raw/norm, R2 norm, R3 norm)
    # ------------------------------------------------------------------
    full_gallery_latent: dict[str, dict[str, Any]] = {}
    for m_key, m_obj, do_norm in (
        ("r1_raw", model_r1, False),
        ("r1_norm", model_r1, True),
        ("r2_norm", model_r2, True),
        ("r3_norm", model_r3_best, True),
    ):
        full_gallery_latent[m_key] = {
            "val_holdout": _evaluate_full_gallery_latent_with_spatial_rank(
                regime_name="val_holdout",
                model=m_obj,
                x_tokens=tokens_r1["val_holdout"],
                trial_image_ids=val_h_ids,
                y_bank=y_bank,
                average_by_image=False,
                apply_normalization=do_norm,
                norm_scale=float(args.norm_scale),
                batch_size=int(args.latent_batch_size),
                device=device,
            ),
            "val_multirep": _evaluate_full_gallery_latent_with_spatial_rank(
                regime_name="val_multirep",
                model=m_obj,
                x_tokens=tokens_r1["val_multirep"],
                trial_image_ids=val_m_ids,
                y_bank=y_bank,
                average_by_image=True,
                apply_normalization=do_norm,
                norm_scale=float(args.norm_scale),
                batch_size=int(args.latent_batch_size),
                device=device,
            ),
        }
        h_s = full_gallery_latent[m_key]["val_holdout"]["first_trial"]
        m_s = full_gallery_latent[m_key]["val_multirep"]["averaged"]
        print(
            f"[S6.5:Latent:{m_key:7s}] 1tr: 2way={h_s['exact_image_retrieval']['pairwise_2way']:.4f} "
            f"g_er={h_s['global_effective_rank']:.1f} s_er={h_s['spatial_effective_rank_4x4']:.1f} "
            f"loc2w={h_s['residual_localization_2way']:.4f} "
            f"| avg: 2way={m_s['exact_image_retrieval']['pairwise_2way']:.4f} "
            f"g_er={m_s['global_effective_rank']:.1f} s_er={m_s['spatial_effective_rank_4x4']:.1f} "
            f"loc2w={m_s['residual_localization_2way']:.4f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 7. Fixed 512-Image Decoded Evaluation (First-Trial & Averaged)
    # ------------------------------------------------------------------
    deltas_512: dict[str, dict[str, torch.Tensor]] = {"first_trial": {}, "averaged": {}}
    subset_stats_512: dict[str, dict[str, Any]] = {}
    for m_key, m_obj in (("r1", model_r1), ("r2", model_r2), ("r3", model_r3_best)):
        d_1tr, st_1tr = s63._predict_subset_deltas(
            model=m_obj,
            x_tokens=tokens_r1["val_holdout"],
            trial_image_ids=val_h_ids,
            target_image_ids=verify_512_ids,
            mode="first_trial",
            batch_size=int(args.latent_batch_size),
            device=device,
        )
        d_avg, st_avg = s63._predict_subset_deltas(
            model=m_obj,
            x_tokens=tokens_r1["val_multirep"],
            trial_image_ids=val_m_ids,
            target_image_ids=verify_512_ids,
            mode="averaged",
            batch_size=int(args.latent_batch_size),
            device=device,
        )
        deltas_512["first_trial"][m_key] = d_1tr
        deltas_512["averaged"][m_key] = d_avg
        if m_key == "r3":
            subset_stats_512 = {"first_trial": st_1tr, "averaged": st_avg}

    # Train-matched random UBM token predictions for selected checkpoint (and R3 if distinct)
    rand_x_1tr, rand_mom_1tr = sample_train_matched_random_tokens(
        tokens_r1["train_fit"],
        len(val_h_ids),
        seed=deterministic_seed("stage6_5_rand_1tr", base_seed=int(args.split_seed)),
    )
    rand_x_avg, rand_mom_avg = sample_train_matched_random_tokens(
        tokens_r1["train_fit"],
        len(val_m_ids),
        seed=deterministic_seed("stage6_5_rand_avg", base_seed=int(args.split_seed)),
    )
    deltas_512["first_trial"]["sel_rand"], _ = s63._predict_subset_deltas(
        model=model_selected,
        x_tokens=rand_x_1tr,
        trial_image_ids=val_h_ids,
        target_image_ids=verify_512_ids,
        mode="first_trial",
        batch_size=int(args.latent_batch_size),
        device=device,
    )
    deltas_512["averaged"]["sel_rand"], _ = s63._predict_subset_deltas(
        model=model_selected,
        x_tokens=rand_x_avg,
        trial_image_ids=val_m_ids,
        target_image_ids=verify_512_ids,
        mode="averaged",
        batch_size=int(args.latent_batch_size),
        device=device,
    )
    if selected_mode_key != "r3_norm":
        deltas_512["first_trial"]["r3_rand"], _ = s63._predict_subset_deltas(
            model=model_r3_best,
            x_tokens=rand_x_1tr,
            trial_image_ids=val_h_ids,
            target_image_ids=verify_512_ids,
            mode="first_trial",
            batch_size=int(args.latent_batch_size),
            device=device,
        )
        deltas_512["averaged"]["r3_rand"], _ = s63._predict_subset_deltas(
            model=model_r3_best,
            x_tokens=rand_x_avg,
            trial_image_ids=val_m_ids,
            target_image_ids=verify_512_ids,
            mode="averaged",
            batch_size=int(args.latent_batch_size),
            device=device,
        )
    del rand_x_1tr, rand_x_avg

    if model_state_dict_sha256(model_r3_best) != r3_best_state_sha_init:
        raise RuntimeError("Frozen R3 best weights mutated during inference!")
    if model_state_dict_sha256(model_selected) != selected_state_sha_init:
        raise RuntimeError("Frozen selected weights mutated during inference!")

    del tokens_r1, model_r1, model_r2, model_r3_best, model_selected
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("[S6.5:Verify512] Loading 512 target images & ConvNeXt embeddings...", flush=True)
    ver_target_rgb, ver_conv_t, ver_conv_t_unit = s63._load_target_rgb_and_convnext(
        verify_512_ids, image_map, device
    )
    z_ver_true = y_bank.gather_fp32(y_bank.indices_for(verify_512_ids), device="cpu")
    g_ver_true, s_ver_true = decompose(z_ver_true - y_mean_cpu)
    targ_g_rms_512 = float(rms(g_ver_true).mean().item())
    targ_s_rms_512 = float(rms(s_ver_true).mean().item())
    del g_ver_true, s_ver_true

    oracle_512_rgb, oracle_512_raw = decode_raw_with_stats(
        rae, z_ver_true, batch_size=int(args.decode_batch_size), device=device, reject_nonfinite=True, label="oracle_512"
    )
    assert oracle_512_rgb is not None
    oracle_sum, oracle_per_img = s63._score_decoded_rgb(
        rgb=oracle_512_rgb,
        target_rgb=ver_target_rgb,
        mean_rgb=mean_rgb,
        conv_target=ver_conv_t,
        conv_target_unit=ver_conv_t_unit,
        device=device,
    )
    mean_512_rgb = mean_rgb.expand(len(verify_512_ids), -1, -1, -1).contiguous()
    mean_sum, mean_per_img = s63._score_decoded_rgb(
        rgb=mean_512_rgb,
        target_rgb=ver_target_rgb,
        mean_rgb=mean_rgb,
        conv_target=ver_conv_t,
        conv_target_unit=ver_conv_t_unit,
        device=device,
        is_constant_mean=True,
    )

    ci_metrics = (
        "pixel_pearson_r",
        "ssim",
        "pixel_residual_pearson_r",
        "edge_4x4_residual_cos",
        "luma_4x4_residual_cos",
        "rgb_4x4_residual_cos",
        "convnext_cos",
        "convnext_2way",
    )
    idx_hist12 = list(range(12))
    idx_extra64 = list(range(12, 76))
    idx_existing76 = list(range(76))
    idx_extra436 = list(range(76, 512))
    cohort_12_set = set(cohort_12_ids)
    extra_64_set = set(extra_64_ids)

    verification_reports: dict[str, dict[str, Any]] = {}
    promotion_gates_selected: dict[str, dict[str, Any]] = {}
    promotion_gates_r3: dict[str, dict[str, Any]] = {}

    for reg_key in ("first_trial", "averaged"):
        gg_s63, gs_s63 = s63_gains[reg_key]
        d_r1 = deltas_512[reg_key]["r1"]
        d_r2 = deltas_512[reg_key]["r2"]
        d_r3 = deltas_512[reg_key]["r3"]
        d_sel = {"r1_norm": d_r1, "r2_norm": d_r2, "r3_norm": d_r3}[selected_mode_key]
        d_sel_rand = deltas_512[reg_key]["sel_rand"]

        shuf_perm = derange_by_image_id(
            verify_512_ids,
            seed=deterministic_seed("stage6_5_ver_shuf", reg_key, base_seed=int(args.split_seed)),
        )
        pos_perm = f3._position_order(
            256,
            seed=deterministic_seed("stage6_5_ver_pos", reg_key, base_seed=int(args.split_seed)) % (2**31 - 1),
        )

        def _wrong_pos(d_in: torch.Tensor) -> torch.Tensor:
            g_d, s_d = decompose(d_in)
            return g_d + s_d.flatten(2).index_select(2, pos_perm).reshape_as(s_d)

        z_map: dict[str, torch.Tensor] = {
            "r1_raw": y_mean_cpu + d_r1,
            "r1_amp": y_mean_cpu + apply_scalar_amplitude_gains(d_r1, gg_s63, gs_s63),
            "r1_norm": normalize_native_delta(d_r1, y_mean_cpu, ref_g, ref_s, scale=float(args.norm_scale)),
            "r2_norm": normalize_native_delta(d_r2, y_mean_cpu, ref_g, ref_s, scale=float(args.norm_scale)),
            "r3_norm": normalize_native_delta(d_r3, y_mean_cpu, ref_g, ref_s, scale=float(args.norm_scale)),
            "selected_shuffled_norm": normalize_native_delta(
                d_sel[torch.from_numpy(shuf_perm)], y_mean_cpu, ref_g, ref_s, scale=float(args.norm_scale)
            ),
            "selected_random_norm": normalize_native_delta(
                d_sel_rand, y_mean_cpu, ref_g, ref_s, scale=float(args.norm_scale)
            ),
            "selected_wrong_position_norm": normalize_native_delta(
                _wrong_pos(d_sel), y_mean_cpu, ref_g, ref_s, scale=float(args.norm_scale)
            ),
        }
        if selected_mode_key != "r3_norm":
            z_map["r3_shuffled_norm"] = normalize_native_delta(
                d_r3[torch.from_numpy(shuf_perm)], y_mean_cpu, ref_g, ref_s, scale=float(args.norm_scale)
            )
            z_map["r3_random_norm"] = normalize_native_delta(
                deltas_512[reg_key]["r3_rand"], y_mean_cpu, ref_g, ref_s, scale=float(args.norm_scale)
            )
            z_map["r3_wrong_position_norm"] = normalize_native_delta(
                _wrong_pos(d_r3), y_mean_cpu, ref_g, ref_s, scale=float(args.norm_scale)
            )

        verify_modes = ("oracle", "train_mean") + tuple(z_map.keys())
        summary_512: dict[str, dict[str, float]] = {"oracle": oracle_sum, "train_mean": mean_sum}
        per_img_512: dict[str, dict[str, np.ndarray]] = {"oracle": oracle_per_img, "train_mean": mean_per_img}
        decoder_raw_stats: dict[str, dict[str, Any]] = {"oracle": oracle_512_raw, "train_mean": mean_raw_stats}
        latent_rms_stats: dict[str, dict[str, float]] = {}

        hist12_decoded: dict[str, torch.Tensor] = {
            "original": ver_target_rgb[:12],
            "oracle": oracle_512_rgb[:12],
        }
        extra64_decoded: dict[str, torch.Tensor] = {
            "original": ver_target_rgb[12:76],
            "oracle": oracle_512_rgb[12:76],
        }

        print(
            f"[S6.5:Verify512:{reg_key}] Decoding n=512 across {len(z_map)} modes "
            f"(selected={selected_mode_key})...",
            flush=True,
        )
        for m_name, z_m in z_map.items():
            gm, sm = decompose(z_m - y_mean_cpu)
            g_rms_m = float(rms(gm).mean().item())
            s_rms_m = float(rms(sm).mean().item())
            latent_rms_stats[m_name] = {
                "global_rms": g_rms_m,
                "spatial_rms": s_rms_m,
                "global_rms_ratio_vs_target": g_rms_m / max(targ_g_rms_512, 1e-8),
                "spatial_rms_ratio_vs_target": s_rms_m / max(targ_s_rms_512, 1e-8),
            }
            del gm, sm

            rgb_m, raw_m = decode_raw_with_stats(
                rae,
                z_m,
                batch_size=int(args.decode_batch_size),
                device=device,
                reject_nonfinite=True,
                label=f"ver512_{reg_key}_{m_name}",
            )
            assert rgb_m is not None
            sum_m, pi_m = s63._score_decoded_rgb(
                rgb=rgb_m,
                target_rgb=ver_target_rgb,
                mean_rgb=mean_rgb,
                conv_target=ver_conv_t,
                conv_target_unit=ver_conv_t_unit,
                device=device,
            )
            summary_512[m_name] = sum_m
            per_img_512[m_name] = pi_m
            decoder_raw_stats[m_name] = raw_m
            hist12_decoded[m_name] = rgb_m[:12].clone()
            if m_name in ("r1_norm", "r2_norm", "r3_norm"):
                extra64_decoded[m_name] = rgb_m[12:76].clone()
            del rgb_m
            print(
                f"[S6.5:Verify512:{reg_key}] {m_name:28s} | pix_r={sum_m['pixel_pearson_r']:.4f} "
                f"res_r={sum_m['pixel_residual_pearson_r']:+.4f} ssim={sum_m['ssim']:.4f} "
                f"edge4={sum_m['edge_4x4_residual_cos']:+.4f} conv_cos={sum_m['convnext_cos']:.4f} "
                f"conv_2way={sum_m['convnext_pairwise_2way']:.4f} clip={raw_m['clipping_fraction']:.5f}",
                flush=True,
            )

        # Render historical 12-image comparison grid (10 columns)
        grid_cols = (
            ("original", "Original"),
            ("oracle", "Oracle"),
            ("r1_raw", "R1 (raw)"),
            ("r1_amp", f"R1-Amp({gg_s63:g},{gs_s63:g})"),
            ("r1_norm", "R1-Norm"),
            ("r2_norm", "R2 (S6.4)"),
            ("r3_norm", "R3 (S6.5)"),
            ("selected_shuffled_norm", "Sel-Shuf"),
            ("selected_random_norm", "Sel-Rand"),
            ("selected_wrong_position_norm", "Sel-WPos"),
        )
        s63._render_custom_grid(
            columns=grid_cols,
            decoded_rgb=hist12_decoded,
            row_indices=idx_hist12,
            row_labels=cohort_12_ids,
            out_png=grids_dir / f"cohort12_{reg_key}.png",
            out_jpg=grids_dir / f"cohort12_{reg_key}_preview.jpg",
            tile=136,
        )
        extra64_files = _render_extra64_grids(
            decoded_rgb=extra64_decoded,
            image_ids=extra_64_ids,
            out_dir=grids_dir,
            reg_key=reg_key,
            selected_label=selected_mode_key,
        )

        # Write full 512-image per-image CSV
        s63._write_512_per_image_csv(
            args.output_dir / f"per_image_512_{reg_key}.csv",
            verify_512_ids,
            cohort_12_set,
            extra_64_set,
            verify_modes,
            per_img_512,
        )

        # Paired 2,000-draw bootstrap 95% CIs for selected checkpoint AND for R3
        paired_cis: dict[str, dict[str, dict[str, float]]] = {}
        comp_specs: list[tuple[str, str, str]] = [
            ("selected_minus_r1_raw", selected_mode_key, "r1_raw"),
            ("selected_minus_r1_amp", selected_mode_key, "r1_amp"),
            ("selected_minus_r1_norm", selected_mode_key, "r1_norm"),
            ("selected_minus_r2_norm", selected_mode_key, "r2_norm"),
            ("selected_minus_train_mean", selected_mode_key, "train_mean"),
            ("selected_minus_shuffled", selected_mode_key, "selected_shuffled_norm"),
            ("selected_minus_random", selected_mode_key, "selected_random_norm"),
            ("selected_minus_wrong_pos", selected_mode_key, "selected_wrong_position_norm"),
            ("r3_minus_r1_raw", "r3_norm", "r1_raw"),
            ("r3_minus_r1_amp", "r3_norm", "r1_amp"),
            ("r3_minus_r1_norm", "r3_norm", "r1_norm"),
            ("r3_minus_r2_norm", "r3_norm", "r2_norm"),
            ("r3_minus_train_mean", "r3_norm", "train_mean"),
            (
                "r3_minus_shuffled",
                "r3_norm",
                "selected_shuffled_norm" if selected_mode_key == "r3_norm" else "r3_shuffled_norm",
            ),
            (
                "r3_minus_random",
                "r3_norm",
                "selected_random_norm" if selected_mode_key == "r3_norm" else "r3_random_norm",
            ),
            (
                "r3_minus_wrong_pos",
                "r3_norm",
                "selected_wrong_position_norm" if selected_mode_key == "r3_norm" else "r3_wrong_position_norm",
            ),
        ]
        for comp_name, a_key, b_key in comp_specs:
            if a_key == b_key:
                paired_cis[comp_name] = {
                    mk: {"mean_a": float(per_img_512[a_key][mk].mean()), "mean_b": float(per_img_512[b_key][mk].mean()), "delta": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n_units": 512, "n_draws": int(args.bootstrap_draws)}
                    for mk in ci_metrics
                }
            else:
                paired_cis[comp_name] = {
                    mk: paired_image_bootstrap_ci(
                        per_img_512[a_key][mk],
                        per_img_512[b_key][mk],
                        n_draws=int(args.bootstrap_draws),
                        seed=deterministic_seed("stage6_5_ci", reg_key, comp_name, mk, base_seed=int(args.split_seed)),
                    )
                    for mk in ci_metrics
                }

        chance_arr = np.full(len(verify_512_ids), 0.5, dtype=np.float64)
        conv2way_vs_chance = {
            m_key: paired_image_bootstrap_ci(
                per_img_512[m_key]["convnext_2way"],
                chance_arr,
                n_draws=int(args.bootstrap_draws),
                seed=deterministic_seed("stage6_5_chance", reg_key, m_key, base_seed=int(args.split_seed)),
            )
            for m_key in verify_modes
            if m_key != "train_mean"
        }

        gate_sel = evaluate_stage6_4_promotion_gate(
            ci_vs_r1_raw=paired_cis["selected_minus_r1_raw"],
            ci_vs_mean=paired_cis["selected_minus_train_mean"],
            ci_vs_shuffled=paired_cis["selected_minus_shuffled"],
            ci_vs_random=paired_cis["selected_minus_random"],
            ci_vs_wrong_pos=paired_cis["selected_minus_wrong_pos"],
            convnext_2way_ci_vs_chance=conv2way_vs_chance[selected_mode_key],
            candidate_name=f"{selected_mode_key}_{reg_key}",
        )
        gate_r3 = evaluate_stage6_4_promotion_gate(
            ci_vs_r1_raw=paired_cis["r3_minus_r1_raw"],
            ci_vs_mean=paired_cis["r3_minus_train_mean"],
            ci_vs_shuffled=paired_cis["r3_minus_shuffled"],
            ci_vs_random=paired_cis["r3_minus_random"],
            ci_vs_wrong_pos=paired_cis["r3_minus_wrong_pos"],
            convnext_2way_ci_vs_chance=conv2way_vs_chance["r3_norm"],
            candidate_name=f"r3_norm_{reg_key}",
        )
        promotion_gates_selected[reg_key] = gate_sel
        promotion_gates_r3[reg_key] = gate_r3
        print(
            f"[S6.5:Gate:{reg_key}] selected({selected_mode_key}) passed={gate_sel['passed']} "
            f"failed={gate_sel['failed_checks']} | r3_norm passed={gate_r3['passed']} "
            f"failed={gate_r3['failed_checks']}",
            flush=True,
        )

        def _subset_summary(sub_idx: Sequence[int]) -> dict[str, dict[str, float]]:
            arr_i = np.asarray(sub_idx, dtype=np.int64)
            return {
                m_key: {mk: float(per_img_512[m_key][mk][arr_i].mean()) for mk in ci_metrics}
                for m_key in verify_modes
            }

        verification_reports[reg_key] = {
            "n_images": len(verify_512_ids),
            "r1_amp_gains": {"gain_g": gg_s63, "gain_s": gs_s63},
            "subset_stats": subset_stats_512[reg_key],
            "latent_rms_stats": latent_rms_stats,
            "decoder_raw_stats": decoder_raw_stats,
            "summary_all_512": summary_512,
            "summary_existing_76": _subset_summary(idx_existing76),
            "summary_new_436": _subset_summary(idx_extra436),
            "summary_historical_12": _subset_summary(idx_hist12),
            "summary_extra_64": _subset_summary(idx_extra64),
            "paired_bootstrap_ci": paired_cis,
            "convnext_2way_minus_chance_ci": conv2way_vs_chance,
            "extra64_grid_files": extra64_files,
        }

    # Final frozen RAE hash verification
    rae_state_sha_end = model_state_dict_sha256(rae.model)
    if rae_state_sha_end != rae_state_sha_init:
        raise RuntimeError("Frozen RecoveryRAE mutated during Stage 6.5 evaluation!")

    promote_selected = bool(
        promotion_gates_selected["first_trial"]["passed"] and promotion_gates_selected["averaged"]["passed"]
    )
    promote_r3 = bool(promotion_gates_r3["first_trial"]["passed"] and promotion_gates_r3["averaged"]["passed"])
    recommendation = _build_next_step_recommendation(
        capacity_report=capacity_report,
        best_eligible_source=best_eligible_source,
        r3_beat_incumbents=r3_beat_incumbents,
        promote_selected=promote_selected,
        verification_reports=verification_reports,
    )
    verdict = (
        f"PROMOTE {best_eligible_source} (BOTH SINGLE-TRIAL AND AVERAGED PASSED ALL 12 GATES) — STOP"
        if promote_selected
        else f"DO NOT PROMOTE (selected={best_eligible_source}; r3_beat_incumbents={r3_beat_incumbents}) — STOP"
    )

    report = {
        "stage": "6.5",
        "title": "Stage 6.5 — Capacity Verification & Reconstruction Training Scale-Up (R3)",
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "stopped_before_training": False,
        "config": run_binding["train_cfg"],
        "microbatch_benchmark": mb_bench,
        "normalization": {
            "ref_g": ref_g,
            "ref_s": ref_s,
            "scale": float(args.norm_scale),
            "effective_g_rms": float(args.norm_scale) * ref_g,
            "effective_s_rms": float(args.norm_scale) * ref_s,
            "average_before_normalization": True,
        },
        "integrity": {
            "neuro_cache_sha256": neuro_sha,
            "official_test_exclusion": official_test_report,
            "overlap_report": overlap_report,
            "r1_checkpoint_sha256": r1_ckpt_sha,
            "r1_state_sha256": r1_state_sha,
            "r2_checkpoint_sha256": r2_ckpt_sha,
            "r2_state_sha256": r2_state_sha,
            "r1_backbone_a0_sha256": args.expected_a0_sha256,
            "r1_tokens_sha256": r1_tokens_sha,
            "rgb_cache_binding_digest": rgb_cache_binding,
            "best_r3_epoch": best_r3_epoch,
            "best_r3_score": best_r3_score,
            "r3_best_checkpoint_sha256": r3_best_sha,
            "best_eligible_source": best_eligible_source,
            "best_eligible_score": best_eligible_score,
            "selected_mode_key": selected_mode_key,
            "r3_beat_incumbents": r3_beat_incumbents,
            "best_selected_checkpoint_sha256": best_selected_sha,
            "rae_model_id": RELEASES["large"][0],
            "rae_revision": RELEASES["large"][1],
            "rae_weights_sha256": RELEASES["large"][3],
            "rae_state_sha256_init": rae_state_sha_init,
            "rae_state_sha256_post_cap": rae_state_sha_post_cap,
            "rae_state_sha256_post_train": rae_state_sha_post_train,
            "rae_state_sha256_end": rae_state_sha_end,
            "rae_frozen_verified": (
                rae_state_sha_init == rae_state_sha_post_cap == rae_state_sha_post_train == rae_state_sha_end
            ),
            "rae_target_bank_binding_digest": y_bank.binding_digest(),
            "rae_target_bank_unique_images": len(y_bank.image_ids),
            "pre_train_gradient_check": grad_check,
            "random_ubm_moments": {"first_trial": rand_mom_1tr, "averaged": rand_mom_avg},
        },
        "cohorts": {
            "dev_select_128_ids": dev_select_128_ids,
            "dev_select_256_ids": dev_select_256_ids,
            "historical_12_ids": cohort_12_ids,
            "stage6_2_extra_64_ids": extra_64_ids,
            "stage6_3_extra_436_ids": extra_436_ids,
            "verify_512_count": len(verify_512_ids),
        },
        "capacity_verification": capacity_report,
        "incumbents_dev_select_256": {
            "r1_norm": incumbent_r1_sel256,
            "r2_norm": incumbent_r2_sel256,
        },
        "selection_summary": {
            "epochs_completed": len(history),
            "early_stopped": early_stopped,
            "early_stop_epoch": early_stop_epoch,
            "best_eligible_source": best_eligible_source,
            "best_eligible_score": best_eligible_score,
            "best_r3_epoch": best_r3_epoch,
            "best_r3_score": best_r3_score,
            "r3_beat_incumbents": r3_beat_incumbents,
        },
        "training_curve": history,
        "full_gallery_latent": full_gallery_latent,
        "verification_512": verification_reports,
        "promotion_gates_selected": promotion_gates_selected,
        "promotion_gates_r3": promotion_gates_r3,
        "promote": promote_selected,
        "promote_r3": promote_r3,
        "next_step_recommendation": recommendation,
        "verdict": verdict,
    }
    write_json(args.output_dir / "stage6_5_report.json", report)
    print(f"[S6.5] COMPLETE in {report['elapsed_s']:.1f}s | VERDICT: {verdict}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
