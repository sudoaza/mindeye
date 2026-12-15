#!/usr/bin/env python3
"""Stage 6.6 — Native DINO Basis Correction & Reconstruction LoRA.

Base commit: 3fd247b (Stage 6.5).
Canonical architecture:
    EEG (63ch, 500ms) -> UBM (A0 LoRA r=8 Q/K/V/O) -> PCA-constrained 256-wide readout
    -> native DINOv2-Large patches [B, 1024, 16, 16] -> frozen RecoveryRAE("large") -> RGB.

One sequential training run across two phases:
  - Phase 1 (Epochs 1-2): PCA-constrained readout (Linear(256,256) + fixed orthonormal Q[1024,256])
    initialized via exact projection from R3 Epoch 2 (W_new = Q^T W_old, b_new = Q^T b_old);
    UBM completely frozen.
  - Phase 2 (Epochs 3-10): Joint training of PCA-constrained readout (lr=3e-5) and existing
    A0 UBM LoRA adapters (lr=1e-5) on raw preprocessed 63ch 500ms EEG inputs via
    UBMDownstreamModel.forward_tokens(). Original semantic readout, all non-LoRA UBM weights,
    PCA basis Q, and RecoveryRAE("large") stay strictly frozen.

Objective:
  - Latent batch 32 (unique image IDs, projected native targets):
      L_latent = Lg + Ls + Lc_global + Lc_spatial
    where Lc_spatial is symmetric InfoNCE on flattened 4x4 avg-pooled spatial residual grids (T=0.07).
  - Decoder-supervised effective batch 8 (projected native targets for Lg/Ls; original RGB for Li):
      L_decoder = Lg + Ls + 0.5 * Li
  - Interleaved throughout every epoch over all 9,150 unique train_fit images with deterministic
    EEG repetition rotation.

Selection on fixed 256 dev_select images:
  - Score = mean_{1tr, avg}(ConvNeXt_2way + pixel_residual_pearson_r) (edge4 removed from selection,
    retained purely as diagnostic).
  - Reevaluates R1-Norm, R2, R3, and pre-training PCA-projected R3 under the new criterion.
  - Saves best checkpoint from each phase; allows >=2 joint LoRA epochs before early stopping;
    stops after 4 consecutive joint-training epochs without improvement.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from safetensors.numpy import load_file as load_safetensors_np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_stage6_2_native_rae as s62
import run_stage6_3_amplitude_recovery as s63
import run_stage6_4_directional_dino as s64
import run_stage6_5_capacity_and_scaleup as s65
import train_stage3f_recovery as f3
from mindseye.cache import digest, sha256_file, write_json
from mindseye.datasets.recordings import RecordingManifest
from mindseye.generation.recovery_rae import RELEASES
from mindseye.models.reconstruction_first import (
    PCABasisReconstructionReadout,
    ReconstructionFirstReadout,
    centered_global_cosine_loss,
    compute_reference_rms,
    decompose,
    multiscale_rgb_l1_loss,
    normalize_global_only_delta,
    normalize_native_delta,
    project_native_targets_onto_basis,
    rms,
    spatial_patch_cosine_loss,
    symmetric_global_infonce_loss,
    symmetric_spatial_4x4_infonce_loss,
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
    evaluate_stage6_4_promotion_gate,
    extract_ubm_tokens_live,
    fit_channel_pca_streaming,
    load_a0_ubm_for_reconstruction_lora,
    load_bound_ubm_tokens,
    load_pca_readout_checkpoint,
    model_state_dict_sha256,
    paired_image_bootstrap_ci,
    reshape_ubm_tokens,
    sample_train_matched_random_tokens,
    save_pca_readout_checkpoint,
    save_reconstruction_lora_adapter,
    set_ubm_lora_trainable,
    stage6_6_selection_score,
    tensor_sha256,
    verify_and_reshape_ubm_tokens,
    verify_disjoint_content_hashes,
    verify_official_test_exclusion,
    verify_pca_basis_readout_equivalence,
    verify_ubm_lora_freeze_contract,
)

DEFAULT_EXPECTED_A0_SHA256 = "8ec827fa2a5f97d3371ffbfc3248e84d0f757b5c6ff6cecd98b142246f0bf640"
DEFAULT_EXPECTED_R1_CKPT_SHA256 = "37d11dd1d8ec4a5920887a53b701ed8df6b9e8de40c25bd1c3b5925b3212c10e"
DEFAULT_EXPECTED_R2_CKPT_SHA256 = "b1f7939419edcab9ff8bca67cf901fbd8bc54ea0750260b4c9743a4e68fe48df"
DEFAULT_EXPECTED_R3_CKPT_SHA256 = "3b7a0f945af103d86d2356232023c0df95a7583e27a471106733786b00dede98"


def _cosine_lr(base_lr: float, step_idx: int, total_steps: int, min_ratio: float = 0.05) -> float:
    """Cosine decay from `base_lr` (step 0) to `min_ratio * base_lr` (step total_steps-1)."""
    if total_steps <= 1:
        return float(base_lr)
    t = min(max(int(step_idx), 0), int(total_steps) - 1)
    frac = 0.5 * (1.0 + math.cos(math.pi * float(t) / float(total_steps - 1)))
    return float(base_lr) * (float(min_ratio) + (1.0 - float(min_ratio)) * frac)


def _forward_eeg_to_delta(
    ubm_model: Any,
    readout: ReconstructionFirstReadout,
    x_eeg: torch.Tensor,
    pos_single: torch.Tensor,
    *,
    n_channels: int,
    n_times: int,
    token_order: str,
) -> torch.Tensor:
    pos_b = pos_single.unsqueeze(0).expand(len(x_eeg), -1, -1)
    tok3d = ubm_model.forward_tokens(x_eeg, pos_b).float()
    tok4d = reshape_ubm_tokens(tok3d, n_channels, n_times, token_order)
    return readout.predict_delta(tok4d)


def _verify_stage6_6_gradient_flow(
    *,
    ubm_model: Any,
    readout: PCABasisReconstructionReadout,
    rae: Any,
    x_eeg_probe: torch.Tensor,
    pos_single: torch.Tensor,
    y_probe: torch.Tensor,
    rgb_probe: torch.Tensor,
    token_geom: Mapping[str, Any],
    norm_scale: float,
    infonce_temp: float,
    expected_non_lora_sha: str,
    expected_semantic_ro_sha: str,
    device: torch.device,
) -> dict[str, Any]:
    """Verify decoder-only AND latent gradients reach BOTH PCA readout and UBM LoRA params.

    Confirms frozen non-LoRA UBM backbone, original semantic readout, PCA basis buffer, and
    frozen RecoveryRAE remain strictly frozen and bit-identical.
    """
    rae_sha_before = model_state_dict_sha256(rae.model)
    q_sha_before = tensor_sha256(readout.out_proj.pca_basis)
    assert_all_frozen(rae.model, label="RecoveryRAE_large_s66_grad_check")

    init_readout_sd = {k: v.detach().cpu().clone() for k, v in readout.state_dict().items()}
    init_lora_sd = {
        n: p.detach().cpu().clone()
        for n, p in ubm_model.backbone.named_parameters()
        if "lora_" in n
    }

    set_ubm_lora_trainable(ubm_model, True)
    verify_ubm_lora_freeze_contract(
        ubm_model,
        expect_lora_trainable=True,
        expected_non_lora_sha256=expected_non_lora_sha,
        expected_semantic_readout_sha256=expected_semantic_ro_sha,
    )
    readout.requires_grad_(True)
    readout.train()
    rae.model.eval()

    n_ch = int(token_geom["n_channels"])
    n_tm = int(token_geom["n_times"])
    t_ord = str(token_geom["token_order"])
    pos_dev = pos_single.to(device=device, dtype=torch.float32)

    # (1) Pure decoder-only Li gradient flow: EEG -> UBM(LoRA) -> PCA readout -> norm -> RAE -> Li
    ubm_model.zero_grad(set_to_none=True)
    readout.zero_grad(set_to_none=True)
    xb1 = x_eeg_probe[:1].to(device=device, dtype=torch.float32)
    tb1 = rgb_probe[:1].to(device=device, dtype=torch.float32)

    pred_d1 = _forward_eeg_to_delta(
        ubm_model, readout, xb1, pos_dev, n_channels=n_ch, n_times=n_tm, token_order=t_ord
    )
    z_norm1 = normalize_native_delta(pred_d1, readout.y_mean, readout.ref_g, readout.ref_s, scale=norm_scale)
    pred_rgb1 = rae.decode_raw(z_norm1)
    li_only = multiscale_rgb_l1_loss(pred_rgb1, tb1)
    if not torch.isfinite(li_only):
        raise RuntimeError(f"Nonfinite Li-only grad check loss: {li_only}")
    li_only.backward()

    ro_total = 0
    ro_nonzero = 0
    ro_sq = 0.0
    for name, p in readout.named_parameters():
        if not p.requires_grad:
            continue
        ro_total += 1
        if p.grad is None or not torch.isfinite(p.grad).all():
            raise RuntimeError(f"Missing or nonfinite Li-only gradient on readout param {name!r}")
        gn = float(p.grad.detach().float().norm(2).item())
        ro_sq += gn * gn
        if gn > 0.0:
            ro_nonzero += 1

    lora_total = 0
    lora_nonzero = 0
    lora_sq = 0.0
    for name, p in ubm_model.backbone.named_parameters():
        if "lora_" in name:
            lora_total += 1
            if p.grad is None or not torch.isfinite(p.grad).all():
                raise RuntimeError(f"Missing or nonfinite Li-only gradient on LoRA param {name!r}")
            gn = float(p.grad.detach().float().norm(2).item())
            lora_sq += gn * gn
            if gn > 0.0:
                lora_nonzero += 1
        elif p.grad is not None:
            raise RuntimeError(f"Frozen non-LoRA backbone param {name!r} unexpectedly received gradient!")

    for name, p in ubm_model.readout.named_parameters():
        if p.grad is not None:
            raise RuntimeError(f"Frozen semantic readout param {name!r} unexpectedly received gradient!")

    if ro_nonzero < ro_total or lora_nonzero < lora_total:
        raise RuntimeError(
            f"Decoder-only Li gradients did not reach all trainable params: "
            f"readout={ro_nonzero}/{ro_total}, lora={lora_nonzero}/{lora_total}"
        )

    # (2) Latent objective Lg + Ls + Lc_global + Lc_spatial on B=2 unique images with projected targets
    ubm_model.zero_grad(set_to_none=True)
    readout.zero_grad(set_to_none=True)
    xb2 = x_eeg_probe[:2].to(device=device, dtype=torch.float32)
    yb2 = y_probe[:2].to(device=device, dtype=torch.float32)
    yb2_proj = project_native_targets_onto_basis(yb2, readout.y_mean, readout.out_proj.pca_basis)
    pred_d2 = _forward_eeg_to_delta(
        ubm_model, readout, xb2, pos_dev, n_channels=n_ch, n_times=n_tm, token_order=t_ord
    )
    lg = centered_global_cosine_loss(pred_d2, yb2_proj, readout.y_mean)
    ls = spatial_patch_cosine_loss(pred_d2, yb2_proj, readout.y_mean)
    lcg = symmetric_global_infonce_loss(pred_d2, yb2_proj, readout.y_mean, temperature=infonce_temp)
    lcs = symmetric_spatial_4x4_infonce_loss(pred_d2, yb2_proj, readout.y_mean, temperature=infonce_temp)
    loss_lat = lg + ls + lcg + lcs
    if not torch.isfinite(loss_lat):
        raise RuntimeError(f"Nonfinite latent grad check loss: {loss_lat}")
    loss_lat.backward()
    lat_ro_gn = assert_finite_gradients(readout)
    lat_lora_gn = assert_finite_gradients(ubm_model.backbone)
    if lat_ro_gn <= 0.0 or lat_lora_gn <= 0.0:
        raise RuntimeError(f"Zero latent gradients: readout={lat_ro_gn}, lora={lat_lora_gn}")

    # Clean up and verify bit-identical frozen states
    ubm_model.zero_grad(set_to_none=True)
    readout.zero_grad(set_to_none=True)
    readout.load_state_dict(init_readout_sd, strict=True)
    with torch.no_grad():
        for name, p in ubm_model.backbone.named_parameters():
            if "lora_" in name:
                p.copy_(init_lora_sd[name].to(device=p.device))
    set_ubm_lora_trainable(ubm_model, False)

    if model_state_dict_sha256(rae.model) != rae_sha_before:
        raise RuntimeError("Frozen RecoveryRAE mutated during Stage 6.6 grad check!")
    if tensor_sha256(readout.out_proj.pca_basis) != q_sha_before:
        raise RuntimeError("Fixed PCA basis Q mutated during Stage 6.6 grad check!")
    verify_ubm_lora_freeze_contract(
        ubm_model,
        expect_lora_trainable=False,
        expected_non_lora_sha256=expected_non_lora_sha,
        expected_semantic_readout_sha256=expected_semantic_ro_sha,
    )

    return {
        "li_only_loss": float(li_only.item()),
        "li_only_readout_nonzero_tensors": ro_nonzero,
        "li_only_readout_total_tensors": ro_total,
        "li_only_readout_grad_norm": math.sqrt(ro_sq),
        "li_only_lora_nonzero_tensors": lora_nonzero,
        "li_only_lora_total_tensors": lora_total,
        "li_only_lora_grad_norm": math.sqrt(lora_sq),
        "latent_loss_probe": float(loss_lat.item()),
        "latent_readout_grad_norm": lat_ro_gn,
        "latent_lora_grad_norm": lat_lora_gn,
        "frozen_contracts_verified": True,
        "passed": True,
    }


def _benchmark_joint_decoder_microbatches(
    *,
    ubm_model: Any,
    readout: PCABasisReconstructionReadout,
    rae: Any,
    x_eeg_probe: torch.Tensor,
    pos_single: torch.Tensor,
    y_probe: torch.Tensor,
    rgb_probe_u8: torch.Tensor,
    token_geom: Mapping[str, Any],
    norm_scale: float,
    device: torch.device,
    candidates: Sequence[int] = (1, 2, 4, 8),
    max_vram_fraction: float = 0.85,
) -> tuple[int, list[dict[str, Any]]]:
    """Benchmark decoder microbatches (1, 2, 4, 8) with BOTH readout AND UBM LoRA trainable."""
    init_ro_sd = {k: v.detach().cpu().clone() for k, v in readout.state_dict().items()}
    init_lora_sd = {
        n: p.detach().cpu().clone()
        for n, p in ubm_model.backbone.named_parameters()
        if "lora_" in n
    }
    init_rae_sha = model_state_dict_sha256(rae.model)

    total_vram_mb = (
        float(torch.cuda.get_device_properties(device).total_memory / 1e6)
        if device.type == "cuda"
        else float("inf")
    )
    vram_limit_mb = total_vram_mb * float(max_vram_fraction)

    n_ch = int(token_geom["n_channels"])
    n_tm = int(token_geom["n_times"])
    t_ord = str(token_geom["token_order"])
    pos_dev = pos_single.to(device=device, dtype=torch.float32)

    results: list[dict[str, Any]] = []
    best_safe = 0

    for mb in candidates:
        mb_int = int(mb)
        readout.load_state_dict(init_ro_sd, strict=True)
        with torch.no_grad():
            for n, p in ubm_model.backbone.named_parameters():
                if "lora_" in n:
                    p.copy_(init_lora_sd[n].to(device=p.device))
        set_ubm_lora_trainable(ubm_model, True)
        readout.train()
        rae.model.eval()
        ubm_model.zero_grad(set_to_none=True)
        readout.zero_grad(set_to_none=True)

        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        rec: dict[str, Any] = {
            "microbatch": mb_int,
            "grad_accum_for_eff8": 8 // mb_int,
            "safe": False,
        }
        try:
            t0 = time.perf_counter()
            for start in range(0, 8, mb_int):
                stop = start + mb_int
                xb = x_eeg_probe[start:stop].to(device=device, dtype=torch.float32)
                yb = y_probe[start:stop].to(device=device, dtype=torch.float32)
                tb = rgb_probe_u8[start:stop].to(device=device, dtype=torch.float32) / 255.0
                yb_proj = project_native_targets_onto_basis(yb, readout.y_mean, readout.out_proj.pca_basis)

                pred_d = _forward_eeg_to_delta(
                    ubm_model, readout, xb, pos_dev, n_channels=n_ch, n_times=n_tm, token_order=t_ord
                )
                z_norm = normalize_native_delta(
                    pred_d, readout.y_mean, readout.ref_g, readout.ref_s, scale=norm_scale
                )
                pred_rgb = rae.decode_raw(z_norm)
                lg = centered_global_cosine_loss(pred_d, yb_proj, readout.y_mean)
                ls = spatial_patch_cosine_loss(pred_d, yb_proj, readout.y_mean)
                li = multiscale_rgb_l1_loss(pred_rgb, tb)
                loss = lg + ls + 0.5 * li
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite loss in mb={mb_int}")
                (loss * (float(mb_int) / 8.0)).backward()
                del xb, yb, tb, yb_proj, pred_d, z_norm, pred_rgb, lg, ls, li, loss

            if device.type == "cuda":
                torch.cuda.synchronize(device)
                peak_alloc_mb = float(torch.cuda.max_memory_allocated(device) / 1e6)
                peak_res_mb = float(torch.cuda.max_memory_reserved(device) / 1e6)
            else:
                peak_alloc_mb = 0.0
                peak_res_mb = 0.0

            dt_ms = (time.perf_counter() - t0) * 1000.0
            gn_ro = assert_finite_gradients(readout)
            gn_lora = assert_finite_gradients(ubm_model.backbone)
            safe = bool(peak_res_mb <= vram_limit_mb and math.isfinite(gn_ro) and math.isfinite(gn_lora))
            rec.update(
                {
                    "safe": safe,
                    "peak_allocated_mb": round(peak_alloc_mb, 1),
                    "peak_reserved_mb": round(peak_res_mb, 1),
                    "vram_limit_mb": round(vram_limit_mb, 1) if math.isfinite(vram_limit_mb) else None,
                    "eff8_step_ms": round(dt_ms, 2),
                    "ms_per_image": round(dt_ms / 8.0, 2),
                    "grad_norm_readout": round(gn_ro, 4),
                    "grad_norm_lora": round(gn_lora, 4),
                }
            )
            if safe:
                best_safe = mb_int
        except torch.cuda.OutOfMemoryError:
            rec["safe"] = False
            rec["error"] = "CUDA OOM"
        finally:
            ubm_model.zero_grad(set_to_none=True)
            readout.zero_grad(set_to_none=True)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        results.append(rec)
        print(
            f"[S6.6:MicrobatchBench] mb={mb_int} accum={8 // mb_int} safe={rec['safe']} "
            f"alloc={rec.get('peak_allocated_mb', 'OOM')}MB res={rec.get('peak_reserved_mb', 'OOM')}MB "
            f"ms/img={rec.get('ms_per_image', 'n/a')}",
            flush=True,
        )

    readout.load_state_dict(init_ro_sd, strict=True)
    with torch.no_grad():
        for n, p in ubm_model.backbone.named_parameters():
            if "lora_" in n:
                p.copy_(init_lora_sd[n].to(device=p.device))
    set_ubm_lora_trainable(ubm_model, False)

    if model_state_dict_sha256(rae.model) != init_rae_sha:
        raise RuntimeError("Frozen RecoveryRAE mutated during microbatch benchmark!")
    if best_safe == 0:
        raise RuntimeError("No decoder microbatch in (1, 2, 4, 8) was safe under VRAM limit!")
    return best_safe, results


@torch.no_grad()
def _evaluate_dev_select_256_s66(
    *,
    model: ReconstructionFirstReadout,
    rae: Any,
    x_dev_select_tokens: torch.Tensor,
    dev_select_trial_ids: Sequence[str],
    dev_select_256_ids: Sequence[str],
    sel_target_rgb: torch.Tensor,
    mean_rgb: torch.Tensor,
    sel_conv_t: np.ndarray,
    sel_conv_t_unit: np.ndarray,
    norm_scale: float,
    batch_size: int,
    decode_batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate 256 fixed dev_select images under Stage 6.6 criterion (ConvNeXt_2way + res_r)."""
    y_mean_cpu = model.y_mean.detach().float().cpu()
    ref_g = float(model.ref_g.item())
    ref_s = float(model.ref_s.item())

    out: dict[str, Any] = {}
    for reg_key in ("first_trial", "averaged"):
        d_raw, stats = s63._predict_subset_deltas(
            model=model,
            x_tokens=x_dev_select_tokens,
            trial_image_ids=dev_select_trial_ids,
            target_image_ids=dev_select_256_ids,
            mode=reg_key,
            batch_size=batch_size,
            device=device,
        )
        z_norm = normalize_native_delta(d_raw, y_mean_cpu, ref_g, ref_s, scale=norm_scale)
        rgb, raw_stats = decode_raw_with_stats(
            rae,
            z_norm,
            batch_size=decode_batch_size,
            device=device,
            reject_nonfinite=True,
            label=f"s66_dev_select_256_{reg_key}",
        )
        assert rgb is not None
        summary, _ = s63._score_decoded_rgb(
            rgb=rgb,
            target_rgb=sel_target_rgb,
            mean_rgb=mean_rgb,
            conv_target=sel_conv_t,
            conv_target_unit=sel_conv_t_unit,
            device=device,
        )
        out[reg_key] = {
            "subset_stats": stats,
            "decoder_raw_stats": raw_stats,
            "metrics": summary,
        }

    sel = stage6_6_selection_score(
        convnext_2way_first=out["first_trial"]["metrics"]["convnext_pairwise_2way"],
        pixel_residual_r_first=out["first_trial"]["metrics"]["pixel_residual_pearson_r"],
        convnext_2way_avg=out["averaged"]["metrics"]["convnext_pairwise_2way"],
        pixel_residual_r_avg=out["averaged"]["metrics"]["pixel_residual_pearson_r"],
    )
    out.update(sel)
    return out


def _render_extra64_s66_grids(
    *,
    decoded_rgb: Mapping[str, torch.Tensor],
    image_ids: Sequence[str],
    out_dir: Path,
    reg_key: str,
) -> list[str]:
    assert len(image_ids) == 64
    cols = (
        ("original", "Original"),
        ("oracle", "Oracle"),
        ("r3_norm", "R3 (S6.5)"),
        ("r3_pca_init", "R3-PCA0"),
        ("s66_frozen_ubm", "S6.6-Frz"),
        ("s66_joint_lora", "S6.6-LoRA"),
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


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 6.6 — Native DINO Basis Correction & Reconstruction LoRA")
    ap.add_argument(
        "--neuro-cache-json",
        type=Path,
        default=Path("/workspace/things-eeg2/stage5-neuro-cache/sub-01_ses-04_task-train_run-05_s0_d0.5.json"),
    )
    ap.add_argument("--manifest", type=Path, default=Path("/workspace/things-eeg2/dev.jsonl"))
    ap.add_argument("--things-root", type=Path, default=Path("/workspace/things-eeg2/nm000232"))
    ap.add_argument(
        "--a0-artifact-dir",
        type=Path,
        default=Path("/workspace/things-eeg2/stage6_1_recovery/run_a0_incumbent_loss"),
    )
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
    ap.add_argument(
        "--stage6-5-dir",
        type=Path,
        default=Path("/workspace/things-eeg2/stage6_5_scaleup"),
    )
    ap.add_argument("--token-cache-dir", type=Path, default=Path("/tmp/stage6_3_cache/ubm_tokens"))
    ap.add_argument("--rae-cache-dir", type=Path, default=Path("/tmp/stage6_4_cache/rae_targets"))
    ap.add_argument("--rgb-cache-path", type=Path, default=Path("/tmp/stage6_5_cache/train_fit_rgb_u8.safetensors"))
    ap.add_argument("--output-dir", type=Path, default=Path("/workspace/things-eeg2/stage6_6_basis_lora"))
    ap.add_argument(
        "--cohort-json",
        type=Path,
        default=ROOT / "docs/assets/audit/reconstruction_audit.json",
    )
    ap.add_argument("--expected-a0-sha256", type=str, default=DEFAULT_EXPECTED_A0_SHA256)
    ap.add_argument("--expected-r1-ckpt-sha256", type=str, default=DEFAULT_EXPECTED_R1_CKPT_SHA256)
    ap.add_argument("--expected-r2-ckpt-sha256", type=str, default=DEFAULT_EXPECTED_R2_CKPT_SHA256)
    ap.add_argument("--expected-r3-ckpt-sha256", type=str, default=DEFAULT_EXPECTED_R3_CKPT_SHA256)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--split-seed", type=int, default=20260501)
    ap.add_argument("--train-seed", type=int, default=33)
    ap.add_argument("--frozen-epochs", type=int, default=2)
    ap.add_argument("--total-epochs", type=int, default=10)
    ap.add_argument("--min-joint-epochs", type=int, default=2)
    ap.add_argument("--joint-early-stop-patience", type=int, default=4)
    ap.add_argument("--readout-lr", type=float, default=3e-5)
    ap.add_argument("--lora-lr", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--infonce-temp", type=float, default=0.07)
    ap.add_argument("--decoder-li-weight", type=float, default=0.5)
    ap.add_argument("--norm-scale", type=float, default=0.75)
    ap.add_argument("--latent-batch-size", type=int, default=32)
    ap.add_argument("--decoder-eff-batch-size", type=int, default=8)
    ap.add_argument("--decode-batch-size", type=int, default=16)
    ap.add_argument("--select-sample-count", type=int, default=256)
    ap.add_argument("--extra-stage6-2-count", type=int, default=64)
    ap.add_argument("--extra-stage6-3-count", type=int, default=436)
    ap.add_argument("--bootstrap-draws", type=int, default=2000)
    ap.add_argument("--eval-saved", action="store_true")
    args = ap.parse_args(argv)

    t_start = time.perf_counter()
    s62._enforce_fp32_no_tf32()
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = args.output_dir / "s66_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    grids_dir = args.output_dir / "grids"
    grids_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[S6.6] Starting Stage 6.6 Native DINO Basis Correction & Reconstruction LoRA on device={device} "
        f"| TF32_matmul={torch.backends.cuda.matmul.allow_tf32} "
        f"TF32_cudnn={torch.backends.cudnn.allow_tf32}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 0. Integrity: Official Test Exclusion, Disjoint Splits & Cohorts
    # ------------------------------------------------------------------
    neuro = json.loads(args.neuro_cache_json.read_text())
    neuro_st_path = args.neuro_cache_json.with_suffix(".safetensors")
    neuro_sha = sha256_file(neuro_st_path)
    if neuro.get("tensor_sha256") and neuro_sha != neuro["tensor_sha256"]:
        raise ValueError(f"Neuro cache SHA mismatch: {neuro_sha} != {neuro['tensor_sha256']}")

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
        f"[S6.6:Integrity] Official test exclusion verified: "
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
    fit_idx = splits["train_fit_trial_indices"]
    sel_idx = splits["dev_select_trial_indices"]
    cal_idx = splits["dev_calib_trial_indices"]
    train_fit_trial_ids = [train_ids[i] for i in fit_idx]
    dev_select_trial_ids = [train_ids[i] for i in sel_idx]
    train_fit_unique_ids = sorted(splits["train_fit_image_ids"])

    print(f"[S6.6:Integrity] Hashing {len(dev_all_ids)} unique stimulus source images...", flush=True)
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
        f"[S6.6:Integrity] Zero ID & JPEG content overlap verified: {overlap_report['unique_image_counts']}",
        flush=True,
    )

    # Exact fixed cohorts matching Stage 6.5 (256 dev_select + 512 verification)
    dev_select_unique_sorted = sorted(splits["dev_select_image_ids"])
    rng_sel256 = np.random.default_rng(
        deterministic_seed("stage6_5_dev_select_256", base_seed=int(args.split_seed))
    )
    dev_select_256_ids = [
        dev_select_unique_sorted[i]
        for i in sorted(
            rng_sel256.choice(
                len(dev_select_unique_sorted), size=int(args.select_sample_count), replace=False
            ).tolist()
        )
    ]

    audit = json.loads(args.cohort_json.read_text())
    cohort_12_ids = [str(i) for i in audit["cohort_image_ids"]]
    shared_val_ids = sorted(set(val_h_ids) & set(val_m_ids))
    pool_after_12 = [i for i in shared_val_ids if i not in set(cohort_12_ids)]
    rng_64 = np.random.default_rng(int(args.split_seed))
    extra_64_ids = [
        pool_after_12[i]
        for i in sorted(
            rng_64.choice(len(pool_after_12), size=int(args.extra_stage6_2_count), replace=False).tolist()
        )
    ]
    existing_76_ids = list(cohort_12_ids) + list(extra_64_ids)
    pool_after_76 = [i for i in shared_val_ids if i not in set(existing_76_ids)]
    rng_436 = np.random.default_rng(
        deterministic_seed("stage6_3_extra_436", base_seed=int(args.split_seed))
    )
    extra_436_ids = [
        pool_after_76[i]
        for i in sorted(
            rng_436.choice(len(pool_after_76), size=int(args.extra_stage6_3_count), replace=False).tolist()
        )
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

    # Load frozen RecoveryRAE("large") and native RAE target bank
    rae = f3._decoder(str(device))
    rae.load()
    rae.model.requires_grad_(False).eval()
    assert_all_frozen(rae.model, label="RecoveryRAE_large_init")
    rae_state_sha_init = model_state_dict_sha256(rae.model)
    print(
        f"[S6.6:RAE] Loaded frozen RecoveryRAE('large') rev={rae.revision} state_sha={rae_state_sha_init[:16]}",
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

    # Verify incumbent checkpoints R1, R2, R3 (Ep 2)
    r1_ckpt_path = args.stage6_2_dir / "r1_a0_lplora" / "best.safetensors"
    r1_receipt = json.loads((args.stage6_2_dir / "r1_a0_lplora" / "complete.json").read_text())
    r1_ckpt_sha = sha256_file(r1_ckpt_path)
    if args.expected_r1_ckpt_sha256 and r1_ckpt_sha != args.expected_r1_ckpt_sha256:
        raise ValueError(f"R1 checkpoint SHA mismatch: {r1_ckpt_sha}")

    r2_ckpt_path = args.stage6_4_dir / "r2_directional_dino" / "best.safetensors"
    r2_ckpt_sha = sha256_file(r2_ckpt_path)
    if args.expected_r2_ckpt_sha256 and r2_ckpt_sha != args.expected_r2_ckpt_sha256:
        raise ValueError(f"R2 checkpoint SHA mismatch: {r2_ckpt_sha}")

    r3_ckpt_path = args.stage6_5_dir / "r3_scaleup" / "r3_best.safetensors"
    r3_ckpt_sha = sha256_file(r3_ckpt_path)
    if args.expected_r3_ckpt_sha256 and r3_ckpt_sha != args.expected_r3_ckpt_sha256:
        raise ValueError(f"R3 checkpoint SHA mismatch: {r3_ckpt_sha}")

    model_kwargs = dict(r1_receipt["run_binding"]["model_kwargs"])

    model_r3 = f3.load_readout(r3_ckpt_path, device=device)
    model_r3.requires_grad_(False).eval()
    y_mean_cpu = model_r3.y_mean.detach().float().cpu()
    y_mean_sha = tensor_sha256(y_mean_cpu)

    train_fit_unique_y_idx = y_bank.indices_for(train_fit_unique_ids)
    train_fit_unique_y = y_bank.grids.index_select(0, train_fit_unique_y_idx)  # FP16 [9150, 1024, 16, 16]
    ref_g, ref_s = compute_reference_rms(train_fit_unique_y, y_mean_cpu, batch_size=64)
    if not (
        math.isclose(ref_g, float(model_r3.ref_g.item()), abs_tol=1e-6)
        and math.isclose(ref_s, float(model_r3.ref_s.item()), abs_tol=1e-6)
    ):
        raise RuntimeError(
            f"R3 ref_g/ref_s mismatch vs train_fit: ({model_r3.ref_g.item()}, {model_r3.ref_s.item()}) vs ({ref_g}, {ref_s})"
        )

    model_r1 = f3.load_readout(r1_ckpt_path, device=device)
    model_r1.set_reference_rms(ref_g, ref_s)
    model_r1.requires_grad_(False).eval()

    model_r2 = f3.load_readout(r2_ckpt_path, device=device)
    model_r2.requires_grad_(False).eval()

    mean_rgb, mean_raw_stats = decode_raw_with_stats(
        rae, y_mean_cpu, batch_size=1, device=device, reject_nonfinite=True, label="train_mean"
    )
    assert mean_rgb is not None

    # ------------------------------------------------------------------
    # 1. Section 1: Fit Top-256 Channel PCA on Unique train_fit & Construct PCA Readout
    # ------------------------------------------------------------------
    print(f"[S6.6:PCA] Fitting FP64 channel-wise PCA on U={len(train_fit_unique_ids)} train_fit targets...", flush=True)
    pca_fit = fit_channel_pca_streaming(
        unique_targets=train_fit_unique_y,
        y_mean=y_mean_cpu,
        batch_size=64,
        device=device,
    )
    q_256 = pca_fit["components"][:, :256].contiguous()
    pca_cum_var_256 = float(pca_fit["cumulative_variance_ratio"][255].item())
    pca_provenance = {
        "source_split": "train_fit_unique_only",
        "n_unique_images": int(pca_fit["n_images"]),
        "n_residual_patches": int(pca_fit["n_patches"]),
        "train_fit_unique_image_ids_sha256": digest(train_fit_unique_ids),
        "rae_bank_binding_digest": y_bank.binding_digest(),
        "y_mean_sha256": y_mean_sha,
        "basis_shape": [int(v) for v in q_256.shape],
        "pca_basis_sha256": tensor_sha256(q_256),
        "cumulative_variance_ratio_256": pca_cum_var_256,
        "mean_l2_norm": float(pca_fit["mean_l2_norm"]),
    }

    model_pca = PCABasisReconstructionReadout.from_readout_and_pca_basis(
        model_r3, q_256, model_kwargs=model_kwargs
    ).to(device)

    # Load raw preprocessed 63ch 500ms EEG tensors & channel positions
    print(f"[S6.6:EEG] Loading raw preprocessed 63ch 500ms EEG from {neuro_st_path}...", flush=True)
    neuro_st = load_safetensors_np(str(neuro_st_path))
    train_x_all = torch.from_numpy(neuro_st["train_x"])
    eeg_train_fit = train_x_all[fit_idx].contiguous()
    eeg_dev_select = train_x_all[sel_idx].contiguous()
    eeg_val_holdout = torch.from_numpy(neuro_st["val_holdout_x"]).contiguous()
    eeg_val_multirep = torch.from_numpy(neuro_st["val_multirep_x"]).contiguous()
    pos_single = torch.from_numpy(neuro_st["channel_positions_mni_m"]).float().contiguous()
    del train_x_all, neuro_st
    gc.collect()
    print(
        f"[S6.6:EEG] Loaded EEG splits: train_fit={tuple(eeg_train_fit.shape)} "
        f"dev_select={tuple(eeg_dev_select.shape)} val_h={tuple(eeg_val_holdout.shape)} "
        f"val_m={tuple(eeg_val_multirep.shape)} pos={tuple(pos_single.shape)}",
        flush=True,
    )

    # Load A0 UBM with existing rank-8 Q/K/V/O LoRA adapters (frozen initially for Phase 1)
    ubm_model, ubm_init_info = load_a0_ubm_for_reconstruction_lora(
        args.a0_artifact_dir,
        expected_a0_sha256=args.expected_a0_sha256,
        device=device,
    )
    non_lora_sha_init = str(ubm_init_info["non_lora_backbone_sha256"])
    semantic_ro_sha_init = str(ubm_init_info["semantic_readout_sha256"])
    lora_sha_init = str(ubm_init_info["lora_sha256"])
    print(
        f"[S6.6:UBM] Loaded A0 UBM LoRA r={ubm_init_info['lora_r']} targets={ubm_init_info['target_modules']} "
        f"lora_params={ubm_init_info['lora_params']:,} non_lora={ubm_init_info['non_lora_backbone_params']:,} "
        f"semantic_ro={ubm_init_info['semantic_readout_params']:,} (all frozen for Phase 1)",
        flush=True,
    )

    # Verify live UBM token ordering directly from raw 63ch 500ms EEG
    token_geom = verify_and_reshape_ubm_tokens(
        ubm_model.forward_tokens,
        eeg_train_fit[:2].to(device=device, dtype=torch.float32),
        pos_single.unsqueeze(0).expand(2, -1, -1).to(device=device, dtype=torch.float32),
        patch_size=100,
        expected_dim=768,
    )
    n_ch = int(token_geom["n_channels"])
    n_tm = int(token_geom["n_times"])
    t_ord = str(token_geom["token_order"])
    print(
        f"[S6.6:UBM] Verified live EEG->UBM token geometry: C={n_ch}, T={n_tm}, D={token_geom['token_dim']}, order={t_ord}",
        flush=True,
    )

    # Extract frozen A0 dev_select tokens live (and verify agreement with cached tokens if present)
    dev_select_tokens_a0 = extract_ubm_tokens_live(
        ubm_model,
        eeg_dev_select,
        pos_single,
        n_channels=n_ch,
        n_times=n_tm,
        token_order=t_ord,
        batch_size=64,
        device=device,
        out_dtype=torch.float32,
    )
    live_vs_cache_cos = None
    tok_manifest_path = args.token_cache_dir / "r1_tokens_fp16.manifest.json"
    if tok_manifest_path.is_file():
        tok_saved = json.loads(tok_manifest_path.read_text())
        cached_r1, _ = load_bound_ubm_tokens(tok_manifest_path, tok_saved["binding"])
        a = dev_select_tokens_a0[:32].reshape(-1).double()
        b = cached_r1["dev_select"][:32].float().reshape(-1).double()
        live_vs_cache_cos = float(torch.nn.functional.cosine_similarity(a, b, dim=0).item())
        del cached_r1
        print(f"[S6.6:UBM] Live A0 EEG->UBM vs cached FP16 tokens cosine={live_vs_cache_cos:.6f}", flush=True)
        if live_vs_cache_cos < 0.999:
            raise RuntimeError(f"Live A0 UBM tokens diverge from cached A0 tokens: cos={live_vs_cache_cos}")

    # Verify exact PCA basis orthogonality & projection equivalence BEFORE training
    pca_equiv_report = verify_pca_basis_readout_equivalence(
        model_r3, model_pca, dev_select_tokens_a0[:16], max_gram_tol=1e-4, atol=1e-4
    )
    print(
        f"[S6.6:PCA] Verified orthogonality & exact projection equivalence: "
        f"max_gram_err={pca_equiv_report['max_gram_err']:.2e}, "
        f"proj_max_abs_err={pca_equiv_report['projection_max_abs_err']:.2e}, "
        f"subspace_leak={pca_equiv_report['subspace_max_leak']:.2e}, "
        f"cum_var_256={100*pca_cum_var_256:.2f}%",
        flush=True,
    )

    # Save PCA-only initialization checkpoint and verify strict reload
    pca_init_path = run_dir / "pca_init.safetensors"
    pca_init_sha = save_pca_readout_checkpoint(
        pca_init_path,
        model_pca,
        model_kwargs=model_kwargs,
        metadata={
            "stage": "6.6",
            "phase": "pca_init",
            "init_r3_ckpt_sha256": r3_ckpt_sha,
            "pca_provenance": pca_provenance,
        },
    )
    model_pca_init_reload, _ = load_pca_readout_checkpoint(pca_init_path, device=device)
    model_pca_init_reload.requires_grad_(False).eval()
    if model_state_dict_sha256(model_pca_init_reload) != model_state_dict_sha256(model_pca):
        raise RuntimeError("Reloaded pca_init.safetensors does not match in-memory PCA readout!")

    # Load or build uint8 RGB cache for all 9,150 unique train_fit images
    train_fit_rgb_u8, rgb_cache_binding = s65._load_or_cache_rgb_u8(
        unique_ids=train_fit_unique_ids,
        image_map=image_map,
        source_hashes=source_hashes,
        cache_path=args.rgb_cache_path,
    )
    fit_id_to_u_pos = {iid: idx for idx, iid in enumerate(train_fit_unique_ids)}
    fit_img_to_trials: dict[str, list[int]] = {}
    for pos, iid in enumerate(train_fit_trial_ids):
        fit_img_to_trials.setdefault(iid, []).append(pos)
    total_train_fit_trials = len(train_fit_trial_ids)
    train_fit_y_idx = y_bank.indices_for(train_fit_trial_ids)

    # ------------------------------------------------------------------
    # 2. Pre-Training Gradient-Flow Check (Readout + LoRA) & Microbatch Benchmark
    # ------------------------------------------------------------------
    probe_u_ids = train_fit_unique_ids[:8]
    probe_t_pos = [fit_img_to_trials[iid][0] for iid in probe_u_ids]
    probe_eeg = eeg_train_fit[torch.tensor(probe_t_pos, dtype=torch.long)]
    probe_y = y_bank.gather_fp32(y_bank.indices_for(probe_u_ids), device="cpu")
    probe_rgb_u8 = train_fit_rgb_u8[:8]

    grad_check = _verify_stage6_6_gradient_flow(
        ubm_model=ubm_model,
        readout=model_pca,
        rae=rae,
        x_eeg_probe=probe_eeg[:2],
        pos_single=pos_single,
        y_probe=probe_y[:2],
        rgb_probe=probe_rgb_u8[:2].float() / 255.0,
        token_geom=token_geom,
        norm_scale=float(args.norm_scale),
        infonce_temp=float(args.infonce_temp),
        expected_non_lora_sha=non_lora_sha_init,
        expected_semantic_ro_sha=semantic_ro_sha_init,
        device=device,
    )
    print(
        f"[S6.6:GradCheck] PASSED: Li-only readout={grad_check['li_only_readout_nonzero_tensors']}/"
        f"{grad_check['li_only_readout_total_tensors']} (gn={grad_check['li_only_readout_grad_norm']:.4f}), "
        f"LoRA={grad_check['li_only_lora_nonzero_tensors']}/{grad_check['li_only_lora_total_tensors']} "
        f"(gn={grad_check['li_only_lora_grad_norm']:.4f})",
        flush=True,
    )

    best_microbatch, mb_bench = _benchmark_joint_decoder_microbatches(
        ubm_model=ubm_model,
        readout=model_pca,
        rae=rae,
        x_eeg_probe=probe_eeg,
        pos_single=pos_single,
        y_probe=probe_y,
        rgb_probe_u8=probe_rgb_u8,
        token_geom=token_geom,
        norm_scale=float(args.norm_scale),
        device=device,
        candidates=(1, 2, 4, 8),
    )
    del probe_eeg, probe_y, probe_rgb_u8
    print(
        f"[S6.6:MicrobatchBench] Selected largest safe microbatch={best_microbatch} "
        f"(eff_bs={args.decoder_eff_batch_size}, grad_accum={int(args.decoder_eff_batch_size) // best_microbatch})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 3. Section 4 Pre-Training Selection Reevaluation on Fixed 256 dev_select Images
    # ------------------------------------------------------------------
    sel256_target_rgb, sel256_conv_t, sel256_conv_t_unit = s63._load_target_rgb_and_convnext(
        dev_select_256_ids, image_map, device
    )

    def _eval_sel256(m: ReconstructionFirstReadout, dev_tokens: torch.Tensor) -> dict[str, Any]:
        return _evaluate_dev_select_256_s66(
            model=m,
            rae=rae,
            x_dev_select_tokens=dev_tokens,
            dev_select_trial_ids=dev_select_trial_ids,
            dev_select_256_ids=dev_select_256_ids,
            sel_target_rgb=sel256_target_rgb,
            mean_rgb=mean_rgb,
            sel_conv_t=sel256_conv_t,
            sel_conv_t_unit=sel256_conv_t_unit,
            norm_scale=float(args.norm_scale),
            batch_size=int(args.latent_batch_size),
            decode_batch_size=int(args.decode_batch_size),
            device=device,
        )

    incumbents_sel256: dict[str, dict[str, Any]] = {}
    for inc_name, inc_model in (
        ("r1_norm", model_r1),
        ("r2_norm", model_r2),
        ("r3_norm", model_r3),
        ("r3_pca_init", model_pca_init_reload),
    ):
        res = _eval_sel256(inc_model, dev_select_tokens_a0)
        incumbents_sel256[inc_name] = res
        m1 = res["first_trial"]["metrics"]
        ma = res["averaged"]["metrics"]
        print(
            f"[S6.6:PreTrain:{inc_name:11s}] sel256={res['selection_score']:.4f} "
            f"[1tr:c2w={m1['convnext_pairwise_2way']:.4f},rr={m1['pixel_residual_pearson_r']:+.4f},e4={m1['edge_4x4_residual_cos']:+.4f}; "
            f"avg:c2w={ma['convnext_pairwise_2way']:.4f},rr={ma['pixel_residual_pearson_r']:+.4f},e4={ma['edge_4x4_residual_cos']:+.4f}]",
            flush=True,
        )

    run_binding = {
        "stage": "6.6",
        "run_name": "s66_pca_basis_and_recon_lora",
        "init_r3_ckpt_sha256": r3_ckpt_sha,
        "incumbent_r1_ckpt_sha256": r1_ckpt_sha,
        "incumbent_r2_ckpt_sha256": r2_ckpt_sha,
        "backbone_a0_sha256": args.expected_a0_sha256,
        "rae_state_sha256": rae_state_sha_init,
        "rae_bank_binding_digest": y_bank.binding_digest(),
        "rgb_cache_binding_digest": rgb_cache_binding,
        "pca_provenance": pca_provenance,
        "model_kwargs": model_kwargs,
        "ref_g": ref_g,
        "ref_s": ref_s,
        "norm_scale": float(args.norm_scale),
        "train_cfg": {
            "seed": int(args.train_seed),
            "frozen_epochs": int(args.frozen_epochs),
            "total_epochs": int(args.total_epochs),
            "min_joint_epochs": int(args.min_joint_epochs),
            "joint_early_stop_patience": int(args.joint_early_stop_patience),
            "readout_lr": float(args.readout_lr),
            "lora_lr": float(args.lora_lr),
            "weight_decay": float(args.weight_decay),
            "grad_clip": float(args.grad_clip),
            "infonce_temp": float(args.infonce_temp),
            "decoder_li_weight": float(args.decoder_li_weight),
            "latent_batch_size": int(args.latent_batch_size),
            "decoder_eff_batch_size": int(args.decoder_eff_batch_size),
            "decoder_microbatch": int(best_microbatch),
            "unique_images_per_epoch": len(train_fit_unique_ids),
            "projected_targets_for_latent_and_directional": True,
            "original_rgb_for_decoder_l1": True,
            "selection_criterion": "mean_{1tr,avg}(ConvNeXt_2way + pixel_residual_pearson_r)",
        },
    }
    run_id = digest(run_binding)

    best_frozen_dir = run_dir / "best_frozen_ubm"
    best_frozen_ro_path = best_frozen_dir / "readout.safetensors"
    best_joint_dir = run_dir / "best_joint_lora"
    best_joint_ro_path = best_joint_dir / "readout.safetensors"
    best_joint_lora_dir = best_joint_dir / "lora_adapter"

    # ------------------------------------------------------------------
    # 4. Sequential Two-Phase Training (Epochs 1-2 Frozen UBM, Epochs 3-10 Joint LoRA)
    # ------------------------------------------------------------------
    if args.eval_saved and (run_dir / "complete.json").is_file() and (run_dir / "curve.json").is_file():
        saved_comp = json.loads((run_dir / "complete.json").read_text())
        history = json.loads((run_dir / "curve.json").read_text())
        best_frozen_epoch = int(saved_comp["best_frozen_epoch"])
        best_frozen_score = float(saved_comp["best_frozen_score"])
        best_frozen_ro_sha = sha256_file(best_frozen_ro_path)
        best_joint_epoch = int(saved_comp["best_joint_epoch"])
        best_joint_score = float(saved_comp["best_joint_score"])
        best_joint_ro_sha = sha256_file(best_joint_ro_path)
        best_joint_lora_receipt = dict(saved_comp["best_joint_lora_receipt"])
        best_eligible_source = str(saved_comp["best_eligible_source"])
        best_eligible_score = float(saved_comp["best_eligible_score"])
        early_stopped = bool(saved_comp["early_stopped"])
        early_stop_epoch = saved_comp.get("early_stop_epoch")
        total_latent_steps = int(saved_comp["total_latent_steps"])
        total_decoder_steps = int(saved_comp["total_decoder_steps"])
        rae_state_sha_post_train = model_state_dict_sha256(rae.model)
        del model_pca, train_fit_rgb_u8
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(
            f"[S6.6:EvalSaved] Loaded verified Stage 6.6 checkpoints & {len(history)}-epoch curve "
            f"(best_frozen=ep{best_frozen_epoch:02d} @ {best_frozen_score:.4f}, "
            f"best_joint=ep{best_joint_epoch:02d} @ {best_joint_score:.4f}, "
            f"best_eligible={best_eligible_source} @ {best_eligible_score:.4f})",
            flush=True,
        )
    else:
        # Best pre-training eligible incumbent (among r1_norm, r2_norm, r3_norm, r3_pca_init)
        best_eligible_source = max(
            incumbents_sel256.keys(), key=lambda k: float(incumbents_sel256[k]["selection_score"])
        )
        best_eligible_score = float(incumbents_sel256[best_eligible_source]["selection_score"])
        print(
            f"[S6.6:SelectInit] Best pre-training eligible candidate: {best_eligible_source} "
            f"(sel256={best_eligible_score:.4f})",
            flush=True,
        )

        torch.manual_seed(int(args.train_seed))
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(args.train_seed))

        lora_params_list = [p for n, p in ubm_model.backbone.named_parameters() if "lora_" in n]
        readout_params_list = list(model_pca.parameters())
        optimizer = torch.optim.AdamW(
            [
                {"params": readout_params_list, "lr": float(args.readout_lr), "weight_decay": float(args.weight_decay)},
                {"params": lora_params_list, "lr": float(args.lora_lr), "weight_decay": float(args.weight_decay)},
            ]
        )

        best_frozen_score = -float("inf")
        best_frozen_epoch = -1
        best_frozen_ro_sha = ""
        best_joint_score = -float("inf")
        best_joint_epoch = -1
        best_joint_ro_sha = ""
        best_joint_lora_receipt: dict[str, str] = {}

        no_improve_joint = 0
        early_stopped = False
        early_stop_epoch: int | None = None
        seen_trial_indices: set[int] = set()
        history: list[dict[str, Any]] = []
        total_latent_steps = 0
        total_decoder_steps = 0

        lat_bs = int(args.latent_batch_size)
        dec_eff_bs = int(args.decoder_eff_batch_size)
        n_frozen = int(args.frozen_epochs)
        n_total = int(args.total_epochs)
        n_joint = n_total - n_frozen
        pos_dev = pos_single.to(device=device, dtype=torch.float32)
        q_sha_init = tensor_sha256(model_pca.out_proj.pca_basis)

        for ep in range(1, n_total + 1):
            ep_t0 = time.perf_counter()
            is_joint = ep > n_frozen
            phase_name = "joint_lora" if is_joint else "frozen_ubm"
            joint_ep = (ep - n_frozen) if is_joint else 0

            set_ubm_lora_trainable(ubm_model, is_joint)
            verify_ubm_lora_freeze_contract(
                ubm_model,
                expect_lora_trainable=is_joint,
                expected_non_lora_sha256=non_lora_sha_init,
                expected_semantic_readout_sha256=semantic_ro_sha_init,
            )

            ro_lr_now = _cosine_lr(float(args.readout_lr), ep - 1, n_total, min_ratio=0.05)
            lora_lr_now = (
                _cosine_lr(float(args.lora_lr), joint_ep - 1, n_joint, min_ratio=0.05)
                if is_joint
                else 0.0
            )
            optimizer.param_groups[0]["lr"] = ro_lr_now
            optimizer.param_groups[1]["lr"] = lora_lr_now

            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            ep_trials, ep_ids = build_rotating_epoch_trial_schedule(
                train_fit_unique_ids,
                fit_img_to_trials,
                epoch=ep,
                base_seed=int(args.train_seed),
            )
            seen_trial_indices.update(ep_trials)
            assert len(ep_trials) == len(train_fit_unique_ids) == len(set(ep_ids))

            model_pca.train()
            rae.model.eval()
            if is_joint:
                ubm_model.backbone.train()
            else:
                ubm_model.backbone.eval()
            ubm_model.readout.eval()

            trainable_params_now = readout_params_list + (lora_params_list if is_joint else [])

            lat_sums = {"loss": 0.0, "lg": 0.0, "ls": 0.0, "lc_global": 0.0, "lc_spatial": 0.0}
            dec_sums = {"loss": 0.0, "lg": 0.0, "ls": 0.0, "li": 0.0}
            lat_gn_ro: list[float] = []
            lat_gn_lora: list[float] = []
            dec_gn_ro: list[float] = []
            dec_gn_lora: list[float] = []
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
                    raise RuntimeError("Duplicate image ID in Stage 6.6 latent batch!")

                # (A) Interleaved Latent Update (bs=32 unique IDs, projected native targets)
                idx_t = torch.tensor(chunk_trials, dtype=torch.long)
                xb_eeg = eeg_train_fit[idx_t].to(device=device, dtype=torch.float32)
                yb = y_bank.gather_fp32(train_fit_y_idx[idx_t], device=device)
                yb_proj = project_native_targets_onto_basis(yb, model_pca.y_mean, model_pca.out_proj.pca_basis)

                optimizer.zero_grad(set_to_none=True)
                pred_delta = _forward_eeg_to_delta(
                    ubm_model, model_pca, xb_eeg, pos_dev, n_channels=n_ch, n_times=n_tm, token_order=t_ord
                )
                lg = centered_global_cosine_loss(pred_delta, yb_proj, model_pca.y_mean)
                ls = spatial_patch_cosine_loss(pred_delta, yb_proj, model_pca.y_mean)
                lcg = symmetric_global_infonce_loss(
                    pred_delta, yb_proj, model_pca.y_mean, temperature=float(args.infonce_temp)
                )
                lcs = symmetric_spatial_4x4_infonce_loss(
                    pred_delta, yb_proj, model_pca.y_mean, temperature=float(args.infonce_temp)
                )
                loss_lat = lg + ls + lcg + lcs
                if not torch.isfinite(loss_lat):
                    raise RuntimeError(f"Nonfinite latent loss at ep={ep} chunk={chunk_idx}: {loss_lat}")
                loss_lat.backward()
                gn_ro = assert_finite_gradients(model_pca)
                gn_lo = assert_finite_gradients(ubm_model.backbone) if is_joint else 0.0
                torch.nn.utils.clip_grad_norm_(trainable_params_now, float(args.grad_clip))
                optimizer.step()

                lat_sums["loss"] += float(loss_lat.item())
                lat_sums["lg"] += float(lg.item())
                lat_sums["ls"] += float(ls.item())
                lat_sums["lc_global"] += float(lcg.item())
                lat_sums["lc_spatial"] += float(lcs.item())
                lat_gn_ro.append(gn_ro)
                lat_gn_lora.append(gn_lo)
                ep_lat_steps += 1
                total_latent_steps += 1
                del xb_eeg, yb, yb_proj, pred_delta, lg, ls, lcg, lcs, loss_lat

                # (B) Interleaved Decoder-Supervised Updates (eff_bs=8, projected Lg/Ls + 0.5*Li on original RGB)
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
                        xb_d_eeg = eeg_train_fit[mb_t_idx].to(device=device, dtype=torch.float32)
                        yb_d = y_bank.gather_fp32(train_fit_y_idx[mb_t_idx], device=device)
                        yb_d_proj = project_native_targets_onto_basis(
                            yb_d, model_pca.y_mean, model_pca.out_proj.pca_basis
                        )
                        tb_d = train_fit_rgb_u8[mb_u_idx].to(device=device, dtype=torch.float32) / 255.0

                        pred_d = _forward_eeg_to_delta(
                            ubm_model, model_pca, xb_d_eeg, pos_dev, n_channels=n_ch, n_times=n_tm, token_order=t_ord
                        )
                        z_norm = normalize_native_delta(
                            pred_d, model_pca.y_mean, model_pca.ref_g, model_pca.ref_s, scale=float(args.norm_scale)
                        )
                        pred_rgb_raw = rae.decode_raw(z_norm)
                        lg_d = centered_global_cosine_loss(pred_d, yb_d_proj, model_pca.y_mean)
                        ls_d = spatial_patch_cosine_loss(pred_d, yb_d_proj, model_pca.y_mean)
                        li_d = multiscale_rgb_l1_loss(pred_rgb_raw, tb_d)
                        loss_d = lg_d + ls_d + float(args.decoder_li_weight) * li_d
                        if not torch.isfinite(loss_d):
                            raise RuntimeError(f"Nonfinite decoder loss at ep={ep} chunk={chunk_idx}: {loss_d}")

                        (loss_d * (float(mb_n) / float(sub_n))).backward()

                        dec_sums["loss"] += float(loss_d.item()) * mb_n
                        dec_sums["lg"] += float(lg_d.item()) * mb_n
                        dec_sums["ls"] += float(ls_d.item()) * mb_n
                        dec_sums["li"] += float(li_d.item()) * mb_n
                        ep_dec_imgs += mb_n
                        del xb_d_eeg, yb_d, yb_d_proj, tb_d, pred_d, z_norm, pred_rgb_raw, lg_d, ls_d, li_d, loss_d

                    d_gn_ro = assert_finite_gradients(model_pca)
                    d_gn_lo = assert_finite_gradients(ubm_model.backbone) if is_joint else 0.0
                    torch.nn.utils.clip_grad_norm_(trainable_params_now, float(args.grad_clip))
                    optimizer.step()
                    dec_gn_ro.append(d_gn_ro)
                    dec_gn_lora.append(d_gn_lo)
                    ep_dec_steps += 1
                    total_decoder_steps += 1

                if chunk_idx % 30 == 15:
                    tel = s65._sample_gpu_telemetry()
                    if tel is not None:
                        gpu_samples.append(tel)

            assert ep_dec_imgs == len(train_fit_unique_ids)

            # Verify frozen invariants after every epoch
            post_ep_contract = verify_ubm_lora_freeze_contract(
                ubm_model,
                expect_lora_trainable=is_joint,
                expected_non_lora_sha256=non_lora_sha_init,
                expected_semantic_readout_sha256=semantic_ro_sha_init,
            )
            if not is_joint and post_ep_contract["lora_sha256"] != lora_sha_init:
                raise RuntimeError(f"Frozen UBM LoRA mutated during Phase 1 epoch {ep}!")
            if is_joint and post_ep_contract["lora_sha256"] == lora_sha_init:
                raise RuntimeError(f"Joint LoRA parameters did NOT update during Phase 2 epoch {ep}!")
            if tensor_sha256(model_pca.out_proj.pca_basis) != q_sha_init:
                raise RuntimeError(f"Fixed PCA basis Q mutated at epoch {ep}!")
            if model_state_dict_sha256(rae.model) != rae_state_sha_init:
                raise RuntimeError(f"Frozen RecoveryRAE mutated at epoch {ep}!")

            if device.type == "cuda":
                ep_peak_alloc_mb = float(torch.cuda.max_memory_allocated(device) / 1e6)
                ep_peak_res_mb = float(torch.cuda.max_memory_reserved(device) / 1e6)
            else:
                ep_peak_alloc_mb = 0.0
                ep_peak_res_mb = 0.0

            # Extract live dev_select tokens (reused directly in Phase 1; recomputed from live LoRA in Phase 2)
            if is_joint:
                dev_tokens_now = extract_ubm_tokens_live(
                    ubm_model,
                    eeg_dev_select,
                    pos_single,
                    n_channels=n_ch,
                    n_times=n_tm,
                    token_order=t_ord,
                    batch_size=64,
                    device=device,
                    out_dtype=torch.float32,
                )
            else:
                dev_tokens_now = dev_select_tokens_a0

            dev_lat_diag = s64._evaluate_latent_diagnostics(
                model=model_pca,
                x_tokens=dev_tokens_now,
                y_bank=y_bank,
                trial_image_ids=dev_select_trial_ids,
                norm_scale=float(args.norm_scale),
                infonce_temp=float(args.infonce_temp),
                batch_size=int(args.latent_batch_size),
                device=device,
            )
            sel_block = _eval_sel256(model_pca, dev_tokens_now)
            sc = float(sel_block["selection_score"])

            is_best_phase = False
            if not is_joint:
                if sc > best_frozen_score:
                    best_frozen_score = sc
                    best_frozen_epoch = ep
                    is_best_phase = True
                    best_frozen_ro_sha = save_pca_readout_checkpoint(
                        best_frozen_ro_path,
                        model_pca,
                        model_kwargs=model_kwargs,
                        metadata={
                            "stage": "6.6",
                            "phase": "frozen_ubm",
                            "epoch": str(ep),
                            "selection_score": f"{sc:.8f}",
                            "run_id": run_id,
                            "pca_provenance": pca_provenance,
                        },
                    )
            else:
                if sc > best_joint_score:
                    best_joint_score = sc
                    best_joint_epoch = ep
                    is_best_phase = True
                    best_joint_ro_sha = save_pca_readout_checkpoint(
                        best_joint_ro_path,
                        model_pca,
                        model_kwargs=model_kwargs,
                        metadata={
                            "stage": "6.6",
                            "phase": "joint_lora",
                            "epoch": str(ep),
                            "selection_score": f"{sc:.8f}",
                            "run_id": run_id,
                            "pca_provenance": pca_provenance,
                        },
                    )
                    best_joint_lora_receipt = save_reconstruction_lora_adapter(best_joint_lora_dir, ubm_model)

            is_best_eligible = False
            if sc > best_eligible_score:
                best_eligible_score = sc
                best_eligible_source = f"s66_{phase_name}_ep{ep:02d}"
                is_best_eligible = True
                if is_joint:
                    no_improve_joint = 0
            elif is_joint:
                no_improve_joint += 1

            ep_dt = time.perf_counter() - ep_t0
            gpu_util_mean = (
                float(np.mean([g["gpu_util_pct"] for g in gpu_samples])) if gpu_samples else None
            )
            ep_rec = {
                "epoch": ep,
                "phase": phase_name,
                "joint_epoch": joint_ep,
                "readout_lr": ro_lr_now,
                "lora_lr": lora_lr_now,
                "lora_sha256": post_ep_contract["lora_sha256"],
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
                    "readout_grad_norm_mean": float(np.mean(lat_gn_ro)),
                    "lora_grad_norm_mean": float(np.mean(lat_gn_lora)),
                },
                "train_decoder": {
                    **{k: v / max(ep_dec_imgs, 1) for k, v in dec_sums.items()},
                    "n_images": ep_dec_imgs,
                    "n_steps": ep_dec_steps,
                    "microbatch": int(best_microbatch),
                    "readout_grad_norm_mean": float(np.mean(dec_gn_ro)),
                    "lora_grad_norm_mean": float(np.mean(dec_gn_lora)),
                },
                "gpu_telemetry": {
                    "peak_allocated_mb": round(ep_peak_alloc_mb, 1),
                    "peak_reserved_mb": round(ep_peak_res_mb, 1),
                    "gpu_util_pct_mean": round(gpu_util_mean, 1) if gpu_util_mean is not None else None,
                    "n_util_samples": len(gpu_samples),
                },
                "dev_select_latent_diag": dev_lat_diag,
                "dev_select_256": sel_block,
                "is_best_phase": is_best_phase,
                "is_best_eligible": is_best_eligible,
                "no_improve_joint": no_improve_joint if is_joint else 0,
            }
            history.append(ep_rec)

            m1 = sel_block["first_trial"]["metrics"]
            ma = sel_block["averaged"]["metrics"]
            print(
                f"[S6.6:Ep {ep:02d}/{n_total} {phase_name:10s}] ro_lr={ro_lr_now:.2e} lo_lr={lora_lr_now:.2e} "
                f"| lat={ep_rec['train_latent']['loss']:.4f}(lcs={ep_rec['train_latent']['lc_spatial']:.3f}) "
                f"| dec={ep_rec['train_decoder']['loss']:.4f}(Li={ep_rec['train_decoder']['li']:.4f}) "
                f"| sel256={sc:.4f} [1tr:c2w={m1['convnext_pairwise_2way']:.4f},rr={m1['pixel_residual_pearson_r']:+.4f},e4={m1['edge_4x4_residual_cos']:+.4f}; "
                f"avg:c2w={ma['convnext_pairwise_2way']:.4f},rr={ma['pixel_residual_pearson_r']:+.4f},e4={ma['edge_4x4_residual_cos']:+.4f}] "
                f"| vram={ep_peak_alloc_mb:.0f}MB gpu={gpu_util_mean or 0:.0f}% "
                f"{f'no_imp_j={no_improve_joint}/{args.joint_early_stop_patience} ' if is_joint else ''}"
                f"{'*BEST_ELIG* ' if is_best_eligible else ('*BEST_PHASE* ' if is_best_phase else '')}({ep_dt:.1f}s)",
                flush=True,
            )

            write_json(run_dir / "curve.json", history)
            if is_joint:
                del dev_tokens_now

            if (
                is_joint
                and joint_ep >= int(args.min_joint_epochs)
                and no_improve_joint >= int(args.joint_early_stop_patience)
            ):
                early_stopped = True
                early_stop_epoch = ep
                print(
                    f"[S6.6:EarlyStop] Stopped after epoch {ep} (joint_ep={joint_ep}, "
                    f"{no_improve_joint} consecutive joint epochs without beating "
                    f"best_eligible={best_eligible_source} @ {best_eligible_score:.4f})",
                    flush=True,
                )
                break

        rae_state_sha_post_train = model_state_dict_sha256(rae.model)
        if rae_state_sha_post_train != rae_state_sha_init:
            raise RuntimeError("Frozen RecoveryRAE mutated during Stage 6.6 training!")

        del model_pca, optimizer, train_fit_rgb_u8
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 5. Strictly Reload Checkpoints & Extract Live Evaluation Tokens
    # ------------------------------------------------------------------
    # Free training UBM instance first, then cleanly reload both A0 (for frozen-UBM models) & joint-LoRA UBM
    del ubm_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    model_frozen_best, _ = load_pca_readout_checkpoint(best_frozen_ro_path, device=device)
    model_frozen_best.requires_grad_(False).eval()
    assert_all_frozen(model_frozen_best, label="Stage6_6_Best_Frozen_UBM")

    model_joint_best, _ = load_pca_readout_checkpoint(best_joint_ro_path, device=device)
    model_joint_best.requires_grad_(False).eval()
    assert_all_frozen(model_joint_best, label="Stage6_6_Best_Joint_LoRA_Readout")

    for lbl, mdl in (
        ("pca_init", model_pca_init_reload),
        ("best_frozen_ubm", model_frozen_best),
        ("best_joint_lora", model_joint_best),
    ):
        if tensor_sha256(mdl.out_proj.pca_basis) != pca_provenance["pca_basis_sha256"]:
            raise RuntimeError(f"Reloaded {lbl} PCA basis buffer SHA mismatch!")
        if not (
            math.isclose(float(mdl.ref_g.item()), ref_g, abs_tol=1e-7)
            and math.isclose(float(mdl.ref_s.item()), ref_s, abs_tol=1e-7)
        ):
            raise RuntimeError(f"Reloaded {lbl} ref_g/ref_s mismatch!")

    # Reload A0 UBM and extract live FP16 tokens for val_holdout, val_multirep, train_fit
    ubm_a0_eval, _ = load_a0_ubm_for_reconstruction_lora(
        args.a0_artifact_dir,
        expected_a0_sha256=args.expected_a0_sha256,
        device=device,
    )
    tokens_a0_eval = {
        "train_fit": extract_ubm_tokens_live(
            ubm_a0_eval, eeg_train_fit, pos_single,
            n_channels=n_ch, n_times=n_tm, token_order=t_ord, batch_size=64, device=device, out_dtype=torch.float16,
        ),
        "val_holdout": extract_ubm_tokens_live(
            ubm_a0_eval, eeg_val_holdout, pos_single,
            n_channels=n_ch, n_times=n_tm, token_order=t_ord, batch_size=64, device=device, out_dtype=torch.float16,
        ),
        "val_multirep": extract_ubm_tokens_live(
            ubm_a0_eval, eeg_val_multirep, pos_single,
            n_channels=n_ch, n_times=n_tm, token_order=t_ord, batch_size=64, device=device, out_dtype=torch.float16,
        ),
    }
    del ubm_a0_eval
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Reload trained reconstruction-LoRA UBM and extract its exact live tokens
    ubm_lora_eval, ubm_lora_reload_info = load_a0_ubm_for_reconstruction_lora(
        args.a0_artifact_dir,
        expected_a0_sha256=args.expected_a0_sha256,
        lora_adapter_dir=best_joint_lora_dir,
        device=device,
    )
    verify_ubm_lora_freeze_contract(
        ubm_lora_eval,
        expect_lora_trainable=False,
        expected_non_lora_sha256=non_lora_sha_init,
        expected_semantic_readout_sha256=semantic_ro_sha_init,
    )
    tokens_lora_eval = {
        "train_fit": extract_ubm_tokens_live(
            ubm_lora_eval, eeg_train_fit, pos_single,
            n_channels=n_ch, n_times=n_tm, token_order=t_ord, batch_size=64, device=device, out_dtype=torch.float16,
        ),
        "val_holdout": extract_ubm_tokens_live(
            ubm_lora_eval, eeg_val_holdout, pos_single,
            n_channels=n_ch, n_times=n_tm, token_order=t_ord, batch_size=64, device=device, out_dtype=torch.float16,
        ),
        "val_multirep": extract_ubm_tokens_live(
            ubm_lora_eval, eeg_val_multirep, pos_single,
            n_channels=n_ch, n_times=n_tm, token_order=t_ord, batch_size=64, device=device, out_dtype=torch.float16,
        ),
    }
    # Determinism check on reloaded joint-LoRA pipeline
    with torch.no_grad():
        p_j1 = model_joint_best.predict_delta(tokens_lora_eval["val_holdout"][:8].to(device, dtype=torch.float32)).cpu()
        p_j2 = model_joint_best.predict_delta(tokens_lora_eval["val_holdout"][:8].to(device, dtype=torch.float32)).cpu()
        if not torch.equal(p_j1, p_j2):
            raise RuntimeError("Reloaded joint-LoRA readout is nondeterministic!")
        probe_joint_sha = f3._tensor_hash(p_j1)

    del ubm_lora_eval, eeg_train_fit, eeg_dev_select, eeg_val_holdout, eeg_val_multirep
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    complete_receipt = {
        "stage": "6.6",
        "run_name": "s66_pca_basis_and_recon_lora",
        "run_id": run_id,
        "run_binding": run_binding,
        "epochs_completed": len(history),
        "early_stopped": early_stopped,
        "early_stop_epoch": early_stop_epoch,
        "pca_init_checkpoint_sha256": pca_init_sha,
        "best_frozen_epoch": best_frozen_epoch,
        "best_frozen_score": best_frozen_score,
        "best_frozen_checkpoint_sha256": best_frozen_ro_sha,
        "best_joint_epoch": best_joint_epoch,
        "best_joint_score": best_joint_score,
        "best_joint_checkpoint_sha256": best_joint_ro_sha,
        "best_joint_lora_receipt": best_joint_lora_receipt,
        "best_joint_lora_reload_sha256": ubm_lora_reload_info["lora_sha256"],
        "best_eligible_source": best_eligible_source,
        "best_eligible_score": best_eligible_score,
        "probe_joint_output_sha256": probe_joint_sha,
        "reload_verified": True,
        "total_latent_steps": total_latent_steps,
        "total_decoder_steps": total_decoder_steps,
    }
    write_json(run_dir / "complete.json", complete_receipt)

    # ------------------------------------------------------------------
    # 6. Section 5: Full-Gallery Native DINO Latent Evaluation
    # ------------------------------------------------------------------
    full_gallery_latent: dict[str, dict[str, Any]] = {}
    latent_specs = (
        ("r1_raw", model_r1, tokens_a0_eval, False),
        ("r1_norm", model_r1, tokens_a0_eval, True),
        ("r2_norm", model_r2, tokens_a0_eval, True),
        ("r3_norm", model_r3, tokens_a0_eval, True),
        ("r3_pca_init", model_pca_init_reload, tokens_a0_eval, True),
        ("s66_frozen_ubm", model_frozen_best, tokens_a0_eval, True),
        ("s66_joint_lora", model_joint_best, tokens_lora_eval, True),
    )
    for m_key, m_obj, tok_dict, do_norm in latent_specs:
        full_gallery_latent[m_key] = {
            "val_holdout": s65._evaluate_full_gallery_latent_with_spatial_rank(
                regime_name="val_holdout",
                model=m_obj,
                x_tokens=tok_dict["val_holdout"],
                trial_image_ids=val_h_ids,
                y_bank=y_bank,
                average_by_image=False,
                apply_normalization=do_norm,
                norm_scale=float(args.norm_scale),
                batch_size=int(args.latent_batch_size),
                device=device,
            ),
            "val_multirep": s65._evaluate_full_gallery_latent_with_spatial_rank(
                regime_name="val_multirep",
                model=m_obj,
                x_tokens=tok_dict["val_multirep"],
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
            f"[S6.6:Latent:{m_key:14s}] 1tr: 2way={h_s['exact_image_retrieval']['pairwise_2way']:.4f} "
            f"g_er={h_s['global_effective_rank']:.1f} s_er4={h_s['spatial_effective_rank_4x4']:.1f} "
            f"loc2w={h_s['residual_localization_2way']:.4f} pcos={h_s['residual_patch_cos']:.4f} "
            f"| avg: 2way={m_s['exact_image_retrieval']['pairwise_2way']:.4f} "
            f"g_er={m_s['global_effective_rank']:.1f} s_er4={m_s['spatial_effective_rank_4x4']:.1f} "
            f"loc2w={m_s['residual_localization_2way']:.4f} pcos={m_s['residual_patch_cos']:.4f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 7. Section 5: Fixed 512-Image Decoded Evaluation + All Controls
    # ------------------------------------------------------------------
    deltas_512: dict[str, dict[str, torch.Tensor]] = {"first_trial": {}, "averaged": {}}
    subset_stats_512: dict[str, dict[str, Any]] = {}
    for m_key, m_obj, tok_dict in (
        ("r1", model_r1, tokens_a0_eval),
        ("r2", model_r2, tokens_a0_eval),
        ("r3", model_r3, tokens_a0_eval),
        ("r3_pca_init", model_pca_init_reload, tokens_a0_eval),
        ("s66_frozen_ubm", model_frozen_best, tokens_a0_eval),
        ("s66_joint_lora", model_joint_best, tokens_lora_eval),
    ):
        d_1tr, st_1tr = s63._predict_subset_deltas(
            model=m_obj,
            x_tokens=tok_dict["val_holdout"],
            trial_image_ids=val_h_ids,
            target_image_ids=verify_512_ids,
            mode="first_trial",
            batch_size=int(args.latent_batch_size),
            device=device,
        )
        d_avg, st_avg = s63._predict_subset_deltas(
            model=m_obj,
            x_tokens=tok_dict["val_multirep"],
            trial_image_ids=val_m_ids,
            target_image_ids=verify_512_ids,
            mode="averaged",
            batch_size=int(args.latent_batch_size),
            device=device,
        )
        deltas_512["first_trial"][m_key] = d_1tr
        deltas_512["averaged"][m_key] = d_avg
        if m_key == "s66_joint_lora":
            subset_stats_512 = {"first_trial": st_1tr, "averaged": st_avg}

    # Matched train-moment random UBM tokens for frozen-UBM (A0 moments) AND joint-LoRA (LoRA moments)
    rand_a0_1tr, rand_mom_a0_1tr = sample_train_matched_random_tokens(
        tokens_a0_eval["train_fit"],
        len(val_h_ids),
        seed=deterministic_seed("stage6_6_rand_a0_1tr", base_seed=int(args.split_seed)),
    )
    rand_a0_avg, rand_mom_a0_avg = sample_train_matched_random_tokens(
        tokens_a0_eval["train_fit"],
        len(val_m_ids),
        seed=deterministic_seed("stage6_6_rand_a0_avg", base_seed=int(args.split_seed)),
    )
    deltas_512["first_trial"]["frozen_rand"], _ = s63._predict_subset_deltas(
        model=model_frozen_best,
        x_tokens=rand_a0_1tr,
        trial_image_ids=val_h_ids,
        target_image_ids=verify_512_ids,
        mode="first_trial",
        batch_size=int(args.latent_batch_size),
        device=device,
    )
    deltas_512["averaged"]["frozen_rand"], _ = s63._predict_subset_deltas(
        model=model_frozen_best,
        x_tokens=rand_a0_avg,
        trial_image_ids=val_m_ids,
        target_image_ids=verify_512_ids,
        mode="averaged",
        batch_size=int(args.latent_batch_size),
        device=device,
    )
    del rand_a0_1tr, rand_a0_avg

    rand_lora_1tr, rand_mom_lora_1tr = sample_train_matched_random_tokens(
        tokens_lora_eval["train_fit"],
        len(val_h_ids),
        seed=deterministic_seed("stage6_6_rand_lora_1tr", base_seed=int(args.split_seed)),
    )
    rand_lora_avg, rand_mom_lora_avg = sample_train_matched_random_tokens(
        tokens_lora_eval["train_fit"],
        len(val_m_ids),
        seed=deterministic_seed("stage6_6_rand_lora_avg", base_seed=int(args.split_seed)),
    )
    deltas_512["first_trial"]["lora_rand"], _ = s63._predict_subset_deltas(
        model=model_joint_best,
        x_tokens=rand_lora_1tr,
        trial_image_ids=val_h_ids,
        target_image_ids=verify_512_ids,
        mode="first_trial",
        batch_size=int(args.latent_batch_size),
        device=device,
    )
    deltas_512["averaged"]["lora_rand"], _ = s63._predict_subset_deltas(
        model=model_joint_best,
        x_tokens=rand_lora_avg,
        trial_image_ids=val_m_ids,
        target_image_ids=verify_512_ids,
        mode="averaged",
        batch_size=int(args.latent_batch_size),
        device=device,
    )
    del rand_lora_1tr, rand_lora_avg, tokens_a0_eval, tokens_lora_eval
    del model_r1, model_r2, model_r3, model_pca_init_reload, model_frozen_best, model_joint_best
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("[S6.6:Verify512] Loading 512 target images & ConvNeXt embeddings...", flush=True)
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

    # Identify primary Stage 6.6 candidate for grid control columns (higher dev_select_256 phase)
    primary_s66_key = "s66_joint_lora" if best_joint_score >= best_frozen_score else "s66_frozen_ubm"
    primary_ctrl_prefix = "lora" if primary_s66_key == "s66_joint_lora" else "frozen"

    verification_reports: dict[str, dict[str, Any]] = {}
    promotion_gates_frozen: dict[str, dict[str, Any]] = {}
    promotion_gates_lora: dict[str, dict[str, Any]] = {}

    for reg_key in ("first_trial", "averaged"):
        gg_s63, gs_s63 = s63_gains[reg_key]
        d_r1 = deltas_512[reg_key]["r1"]
        d_r2 = deltas_512[reg_key]["r2"]
        d_r3 = deltas_512[reg_key]["r3"]
        d_pca0 = deltas_512[reg_key]["r3_pca_init"]
        d_frz = deltas_512[reg_key]["s66_frozen_ubm"]
        d_lora = deltas_512[reg_key]["s66_joint_lora"]

        shuf_perm = derange_by_image_id(
            verify_512_ids,
            seed=deterministic_seed("stage6_6_ver_shuf", reg_key, base_seed=int(args.split_seed)),
        )
        shuf_idx = torch.from_numpy(shuf_perm)
        pos_perm = f3._position_order(
            256,
            seed=deterministic_seed("stage6_6_ver_pos", reg_key, base_seed=int(args.split_seed)) % (2**31 - 1),
        )

        def _wrong_pos(d_in: torch.Tensor) -> torch.Tensor:
            g_d, s_d = decompose(d_in)
            return g_d + s_d.flatten(2).index_select(2, pos_perm).reshape_as(s_d)

        ns = float(args.norm_scale)
        z_map: dict[str, torch.Tensor] = {
            "r1_raw": y_mean_cpu + d_r1,
            "r1_amp": y_mean_cpu + apply_scalar_amplitude_gains(d_r1, gg_s63, gs_s63),
            "r1_norm": normalize_native_delta(d_r1, y_mean_cpu, ref_g, ref_s, scale=ns),
            "r2_norm": normalize_native_delta(d_r2, y_mean_cpu, ref_g, ref_s, scale=ns),
            "r3_norm": normalize_native_delta(d_r3, y_mean_cpu, ref_g, ref_s, scale=ns),
            "r3_pca_init": normalize_native_delta(d_pca0, y_mean_cpu, ref_g, ref_s, scale=ns),
            "s66_frozen_ubm": normalize_native_delta(d_frz, y_mean_cpu, ref_g, ref_s, scale=ns),
            "s66_joint_lora": normalize_native_delta(d_lora, y_mean_cpu, ref_g, ref_s, scale=ns),
            # Matched controls for best frozen-UBM checkpoint
            "frozen_shuffled_norm": normalize_native_delta(d_frz[shuf_idx], y_mean_cpu, ref_g, ref_s, scale=ns),
            "frozen_random_norm": normalize_native_delta(
                deltas_512[reg_key]["frozen_rand"], y_mean_cpu, ref_g, ref_s, scale=ns
            ),
            "frozen_wrong_position_norm": normalize_native_delta(_wrong_pos(d_frz), y_mean_cpu, ref_g, ref_s, scale=ns),
            "frozen_global_only_norm": normalize_global_only_delta(d_frz, y_mean_cpu, ref_g, scale=ns),
            # Matched controls for best joint-LoRA checkpoint
            "lora_shuffled_norm": normalize_native_delta(d_lora[shuf_idx], y_mean_cpu, ref_g, ref_s, scale=ns),
            "lora_random_norm": normalize_native_delta(
                deltas_512[reg_key]["lora_rand"], y_mean_cpu, ref_g, ref_s, scale=ns
            ),
            "lora_wrong_position_norm": normalize_native_delta(_wrong_pos(d_lora), y_mean_cpu, ref_g, ref_s, scale=ns),
            "lora_global_only_norm": normalize_global_only_delta(d_lora, y_mean_cpu, ref_g, scale=ns),
        }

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

        print(f"[S6.6:Verify512:{reg_key}] Decoding n=512 across {len(z_map)} modes...", flush=True)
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
                label=f"s66_ver512_{reg_key}_{m_name}",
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
            if m_name in ("r3_norm", "r3_pca_init", "s66_frozen_ubm", "s66_joint_lora"):
                extra64_decoded[m_name] = rgb_m[12:76].clone()
            del rgb_m
            print(
                f"[S6.6:Verify512:{reg_key}] {m_name:28s} | pix_r={sum_m['pixel_pearson_r']:.4f} "
                f"res_r={sum_m['pixel_residual_pearson_r']:+.4f} ssim={sum_m['ssim']:.4f} "
                f"edge4={sum_m['edge_4x4_residual_cos']:+.4f} conv_cos={sum_m['convnext_cos']:.4f} "
                f"conv_2way={sum_m['convnext_pairwise_2way']:.4f} clip={raw_m['clipping_fraction']:.5f}",
                flush=True,
            )

        # Render historical 12-image comparison grid (12 columns)
        grid_cols = (
            ("original", "Original"),
            ("oracle", "Oracle"),
            ("r1_norm", "R1-Norm"),
            ("r2_norm", "R2"),
            ("r3_norm", "R3"),
            ("r3_pca_init", "R3-PCA0"),
            ("s66_frozen_ubm", "S6.6-Frz"),
            ("s66_joint_lora", "S6.6-LoRA"),
            (f"{primary_ctrl_prefix}_global_only_norm", "GlobalOnly"),
            (f"{primary_ctrl_prefix}_shuffled_norm", "Shuffled"),
            (f"{primary_ctrl_prefix}_random_norm", "Random"),
            (f"{primary_ctrl_prefix}_wrong_position_norm", "WrongPos"),
        )
        s63._render_custom_grid(
            columns=grid_cols,
            decoded_rgb=hist12_decoded,
            row_indices=idx_hist12,
            row_labels=cohort_12_ids,
            out_png=grids_dir / f"cohort12_{reg_key}.png",
            out_jpg=grids_dir / f"cohort12_{reg_key}_preview.jpg",
            tile=128,
        )
        extra64_files = _render_extra64_s66_grids(
            decoded_rgb=extra64_decoded,
            image_ids=extra_64_ids,
            out_dir=grids_dir,
            reg_key=reg_key,
        )

        s63._write_512_per_image_csv(
            args.output_dir / f"per_image_512_{reg_key}.csv",
            verify_512_ids,
            cohort_12_set,
            extra_64_set,
            verify_modes,
            per_img_512,
        )

        # Paired 2,000-draw bootstrap 95% CIs for BOTH Phase 1 (frozen-UBM) and Phase 2 (joint-LoRA)
        comp_specs: list[tuple[str, str, str]] = [
            ("frozen_minus_r1_raw", "s66_frozen_ubm", "r1_raw"),
            ("frozen_minus_r1_norm", "s66_frozen_ubm", "r1_norm"),
            ("frozen_minus_r2_norm", "s66_frozen_ubm", "r2_norm"),
            ("frozen_minus_r3_norm", "s66_frozen_ubm", "r3_norm"),
            ("frozen_minus_pca_init", "s66_frozen_ubm", "r3_pca_init"),
            ("frozen_minus_train_mean", "s66_frozen_ubm", "train_mean"),
            ("frozen_minus_shuffled", "s66_frozen_ubm", "frozen_shuffled_norm"),
            ("frozen_minus_random", "s66_frozen_ubm", "frozen_random_norm"),
            ("frozen_minus_wrong_pos", "s66_frozen_ubm", "frozen_wrong_position_norm"),
            ("frozen_minus_global_only", "s66_frozen_ubm", "frozen_global_only_norm"),
            ("lora_minus_r1_raw", "s66_joint_lora", "r1_raw"),
            ("lora_minus_r1_norm", "s66_joint_lora", "r1_norm"),
            ("lora_minus_r2_norm", "s66_joint_lora", "r2_norm"),
            ("lora_minus_r3_norm", "s66_joint_lora", "r3_norm"),
            ("lora_minus_pca_init", "s66_joint_lora", "r3_pca_init"),
            ("lora_minus_frozen", "s66_joint_lora", "s66_frozen_ubm"),
            ("lora_minus_train_mean", "s66_joint_lora", "train_mean"),
            ("lora_minus_shuffled", "s66_joint_lora", "lora_shuffled_norm"),
            ("lora_minus_random", "s66_joint_lora", "lora_random_norm"),
            ("lora_minus_wrong_pos", "s66_joint_lora", "lora_wrong_position_norm"),
            ("lora_minus_global_only", "s66_joint_lora", "lora_global_only_norm"),
        ]
        paired_cis: dict[str, dict[str, dict[str, float]]] = {}
        for comp_name, a_key, b_key in comp_specs:
            paired_cis[comp_name] = {
                mk: paired_image_bootstrap_ci(
                    per_img_512[a_key][mk],
                    per_img_512[b_key][mk],
                    n_draws=int(args.bootstrap_draws),
                    seed=deterministic_seed("stage6_6_ci", reg_key, comp_name, mk, base_seed=int(args.split_seed)),
                )
                for mk in ci_metrics
            }

        chance_arr = np.full(len(verify_512_ids), 0.5, dtype=np.float64)
        conv2way_vs_chance = {
            m_key: paired_image_bootstrap_ci(
                per_img_512[m_key]["convnext_2way"],
                chance_arr,
                n_draws=int(args.bootstrap_draws),
                seed=deterministic_seed("stage6_6_chance", reg_key, m_key, base_seed=int(args.split_seed)),
            )
            for m_key in verify_modes
            if m_key != "train_mean"
        }

        gate_frz = evaluate_stage6_4_promotion_gate(
            ci_vs_r1_raw=paired_cis["frozen_minus_r1_raw"],
            ci_vs_mean=paired_cis["frozen_minus_train_mean"],
            ci_vs_shuffled=paired_cis["frozen_minus_shuffled"],
            ci_vs_random=paired_cis["frozen_minus_random"],
            ci_vs_wrong_pos=paired_cis["frozen_minus_wrong_pos"],
            convnext_2way_ci_vs_chance=conv2way_vs_chance["s66_frozen_ubm"],
            candidate_name=f"s66_frozen_ubm_{reg_key}",
        )
        gate_lora = evaluate_stage6_4_promotion_gate(
            ci_vs_r1_raw=paired_cis["lora_minus_r1_raw"],
            ci_vs_mean=paired_cis["lora_minus_train_mean"],
            ci_vs_shuffled=paired_cis["lora_minus_shuffled"],
            ci_vs_random=paired_cis["lora_minus_random"],
            ci_vs_wrong_pos=paired_cis["lora_minus_wrong_pos"],
            convnext_2way_ci_vs_chance=conv2way_vs_chance["s66_joint_lora"],
            candidate_name=f"s66_joint_lora_{reg_key}",
        )
        promotion_gates_frozen[reg_key] = gate_frz
        promotion_gates_lora[reg_key] = gate_lora
        print(
            f"[S6.6:Gate:{reg_key}] frozen passed={gate_frz['passed']} ({sum(gate_frz['checks'].values())}/12) "
            f"failed={gate_frz['failed_checks']} | lora passed={gate_lora['passed']} "
            f"({sum(gate_lora['checks'].values())}/12) failed={gate_lora['failed_checks']}",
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

    rae_state_sha_end = model_state_dict_sha256(rae.model)
    if rae_state_sha_end != rae_state_sha_init:
        raise RuntimeError("Frozen RecoveryRAE mutated during Stage 6.6 evaluation!")

    promote_frozen = bool(
        promotion_gates_frozen["first_trial"]["passed"] and promotion_gates_frozen["averaged"]["passed"]
    )
    promote_lora = bool(
        promotion_gates_lora["first_trial"]["passed"] and promotion_gates_lora["averaged"]["passed"]
    )
    promote_any = promote_frozen or promote_lora
    verdict = (
        f"PROMOTE ({'s66_joint_lora' if promote_lora else 's66_frozen_ubm'}) — ALL 12 GATES PASSED IN BOTH REGIMES"
        if promote_any
        else f"DO NOT PROMOTE (best_eligible={best_eligible_source}; primary_s66={primary_s66_key}) — REPORT IMPROVEMENTS & STOP"
    )

    report = {
        "stage": "6.6",
        "title": "Stage 6.6 — Native DINO Basis Correction & Reconstruction LoRA",
        "elapsed_s": round(time.perf_counter() - t_start, 2),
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
        "pca_basis": {
            "provenance": pca_provenance,
            "equivalence_verification": pca_equiv_report,
            "pca_init_checkpoint_sha256": pca_init_sha,
        },
        "ubm_lora": {
            "init_info": ubm_init_info,
            "token_geometry": token_geom,
            "live_vs_cached_a0_cosine": live_vs_cache_cos,
            "best_joint_lora_receipt": best_joint_lora_receipt,
            "best_joint_lora_reload_info": ubm_lora_reload_info,
        },
        "integrity": {
            "neuro_cache_sha256": neuro_sha,
            "official_test_exclusion": official_test_report,
            "overlap_report": overlap_report,
            "r1_checkpoint_sha256": r1_ckpt_sha,
            "r2_checkpoint_sha256": r2_ckpt_sha,
            "r3_checkpoint_sha256": r3_ckpt_sha,
            "r1_backbone_a0_sha256": args.expected_a0_sha256,
            "rgb_cache_binding_digest": rgb_cache_binding,
            "rae_model_id": RELEASES["large"][0],
            "rae_revision": RELEASES["large"][1],
            "rae_weights_sha256": RELEASES["large"][3],
            "rae_state_sha256_init": rae_state_sha_init,
            "rae_state_sha256_post_train": rae_state_sha_post_train,
            "rae_state_sha256_end": rae_state_sha_end,
            "rae_frozen_verified": (rae_state_sha_init == rae_state_sha_post_train == rae_state_sha_end),
            "rae_target_bank_binding_digest": y_bank.binding_digest(),
            "rae_target_bank_unique_images": len(y_bank.image_ids),
            "pre_train_gradient_check": grad_check,
            "random_ubm_moments": {
                "a0_first_trial": rand_mom_a0_1tr,
                "a0_averaged": rand_mom_a0_avg,
                "lora_first_trial": rand_mom_lora_1tr,
                "lora_averaged": rand_mom_lora_avg,
            },
        },
        "cohorts": {
            "dev_select_256_ids": dev_select_256_ids,
            "historical_12_ids": cohort_12_ids,
            "stage6_2_extra_64_ids": extra_64_ids,
            "stage6_3_extra_436_ids": extra_436_ids,
            "verify_512_count": len(verify_512_ids),
        },
        "incumbents_dev_select_256": incumbents_sel256,
        "selection_summary": {
            "epochs_completed": len(history),
            "early_stopped": early_stopped,
            "early_stop_epoch": early_stop_epoch,
            "best_frozen_epoch": best_frozen_epoch,
            "best_frozen_score": best_frozen_score,
            "best_frozen_checkpoint_sha256": best_frozen_ro_sha,
            "best_joint_epoch": best_joint_epoch,
            "best_joint_score": best_joint_score,
            "best_joint_checkpoint_sha256": best_joint_ro_sha,
            "best_eligible_source": best_eligible_source,
            "best_eligible_score": best_eligible_score,
            "primary_s66_key": primary_s66_key,
        },
        "training_curve": history,
        "full_gallery_latent": full_gallery_latent,
        "verification_512": verification_reports,
        "promotion_gates_frozen": promotion_gates_frozen,
        "promotion_gates_lora": promotion_gates_lora,
        "promote_frozen": promote_frozen,
        "promote_lora": promote_lora,
        "promote": promote_any,
        "verdict": verdict,
    }
    write_json(args.output_dir / "stage6_6_report.json", report)
    print(f"[S6.6] COMPLETE ({report['elapsed_s']}s): {verdict}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
