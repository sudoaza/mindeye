#!/usr/bin/env python3
"""Stage 6.7 — Multi-Subject Native DINO Reconstruction.

Canonical architecture preserved unchanged:
    EEG (63ch, 500ms, actual subject 3D electrode coords)
      -> UBM (Stage 6.6 rank-8 Q/K/V/O LoRA)
      -> SubjectAffineTokenNorm (tokens * gamma[subject] + beta[subject]; identity for unseen sub-10)
      -> PCA-256 constrained spatial readout (fixed orthonormal Q[1024, 256])
      -> native DINOv2-Large patches [B, 1024, 16, 16] (0.75 RMS norm)
      -> frozen RecoveryRAE("large") -> RGB [B, 3, 256, 256].

Training:
  - THINGS-EEG2 subjects sub-01..sub-09 for training; sub-10 reserved for zero-shot transfer.
  - Global Stage 6.6 image partitions preserved across every subject (train_fit=9,150;
    global_reserved = dev_select 1,144 | dev_calib 1,144 | dev_eval 2,977 = 5,265;
    official 200-image test split sealed).
  - One run, max 6 epochs, cosine LR decay to 5%, seed 33, AdamW (wd=0.05), grad clip 1.0.
  - LRs: readout 3e-5, UBM LoRA 1e-5, subject affine 1e-4; all three trainable from epoch 1.
  - Round-robin subject-homogeneous batches (latent bs=32, decoder eff_bs=8), 1 EEG rep per
    available (subject, image) pair per epoch with deterministic repetition rotation, zero
    duplicate image IDs in contrastive batches, live EEG streamed from disk, verified per-batch
    electrode coordinates via SubjectGeometryRegistry.
  - Selection on fixed dev_select_256 across sub-01..sub-09 using subject-macro-averaged
    Stage 6.6 score (ConvNeXt_2way + pixel_residual_pearson_r); early stop after 3 epochs
    without improvement.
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
import run_stage6_5_capacity_and_scaleup as s65
import run_stage6_6_basis_and_lora as s66
import train_stage3f_recovery as f3
from mindseye.cache import digest, sha256_file, write_json
from mindseye.generation.recovery_rae import RELEASES
from mindseye.models.reconstruction_first import (
    PCABasisReconstructionReadout,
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
    DiskStreamingSubjectEEGStore,
    SubjectAffineTokenNorm,
    assert_all_frozen,
    assert_finite_gradients,
    build_multisubject_round_robin_batches,
    decode_raw_with_stats,
    derange_by_image_id,
    deterministic_seed,
    evaluate_projected_and_full_latent_diagnostics,
    evaluate_stage6_4_promotion_gate,
    extract_ubm_tokens_live,
    load_a0_ubm_for_reconstruction_lora,
    load_pca_readout_checkpoint,
    load_subject_affine_checkpoint,
    model_state_dict_sha256,
    paired_image_bootstrap_ci,
    reshape_ubm_tokens,
    sample_train_matched_random_tokens,
    save_pca_readout_checkpoint,
    save_reconstruction_lora_adapter,
    save_subject_affine_checkpoint,
    set_ubm_lora_trainable,
    stage6_6_selection_score,
    stimulus_clustered_paired_bootstrap_ci,
    tensor_sha256,
    verify_and_reshape_ubm_tokens,
    verify_multisubject_data_audit,
    verify_official_test_exclusion,
    verify_ubm_lora_freeze_contract,
)
from mindseye.stage6_protocol import SubjectGeometryRegistry, verify_tensor_cache_sha256

TRAIN_SUBJECTS_DEFAULT = tuple(f"sub-{i:02d}" for i in range(1, 10))
TRANSFER_SUBJECTS_DEFAULT = ("sub-10",)
CI_METRICS = (
    "pixel_pearson_r",
    "ssim",
    "pixel_residual_pearson_r",
    "edge_4x4_residual_cos",
    "luma_4x4_residual_cos",
    "rgb_4x4_residual_cos",
    "convnext_cos",
    "convnext_2way",
)


def _forward_eeg_subject_to_delta(
    ubm_model: Any,
    subject_affine: SubjectAffineTokenNorm,
    readout: PCABasisReconstructionReadout,
    x_eeg: torch.Tensor,
    pos_batch: torch.Tensor,
    subject_idx: int | None,
    *,
    n_channels: int,
    n_times: int,
    token_order: str,
) -> torch.Tensor:
    tok3d = ubm_model.forward_tokens(x_eeg, pos_batch).float()
    tok4d = reshape_ubm_tokens(tok3d, n_channels, n_times, token_order)
    tok4d = subject_affine(tok4d, subject_idx)
    return readout.predict_delta(tok4d)


def _verified_batch_positions(
    geo: SubjectGeometryRegistry,
    subject_geo_idx: int,
    batch_size: int,
    expected_pos_cpu: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    sb = torch.full((int(batch_size),), int(subject_geo_idx), dtype=torch.long, device=device)
    pos_b = geo.positions_for_indices(sb, device=device)
    if pos_b.shape != (int(batch_size), expected_pos_cpu.shape[0], 3):
        raise RuntimeError(f"Batch electrode position shape mismatch: {tuple(pos_b.shape)}")
    if not torch.allclose(pos_b[0].detach().cpu(), expected_pos_cpu, atol=1e-6):
        raise RuntimeError(f"Per-batch electrode coordinates mismatch for geo_idx={subject_geo_idx}!")
    return pos_b


def _verify_stage6_7_gradient_flow(
    *,
    ubm_model: Any,
    subject_affine: SubjectAffineTokenNorm,
    readout: PCABasisReconstructionReadout,
    rae: Any,
    x_eeg_probe: torch.Tensor,
    pos_batch_probe: torch.Tensor,
    active_subject_idx: int,
    y_probe: torch.Tensor,
    rgb_probe: torch.Tensor,
    token_geom: Mapping[str, Any],
    norm_scale: float,
    infonce_temp: float,
    expected_non_lora_sha: str,
    expected_semantic_ro_sha: str,
    device: torch.device,
) -> dict[str, Any]:
    """Verify decoder-only Li and latent gradients reach readout, LoRA, and active subject affine only."""
    rae_sha_before = model_state_dict_sha256(rae.model)
    q_sha_before = tensor_sha256(readout.out_proj.pca_basis)
    assert_all_frozen(rae.model, label="RecoveryRAE_large_s67_grad_check")

    init_ro_sd = {k: v.detach().cpu().clone() for k, v in readout.state_dict().items()}
    init_aff_sd = {k: v.detach().cpu().clone() for k, v in subject_affine.state_dict().items()}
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
    readout.requires_grad_(True).train()
    subject_affine.requires_grad_(True).train()
    rae.model.eval()

    n_ch = int(token_geom["n_channels"])
    n_tm = int(token_geom["n_times"])
    t_ord = str(token_geom["token_order"])

    # (1) Pure decoder-only Li gradient check
    ubm_model.zero_grad(set_to_none=True)
    readout.zero_grad(set_to_none=True)
    subject_affine.zero_grad(set_to_none=True)

    xb1 = x_eeg_probe[:1].to(device=device, dtype=torch.float32)
    pb1 = pos_batch_probe[:1].to(device=device, dtype=torch.float32)
    tb1 = rgb_probe[:1].to(device=device, dtype=torch.float32)
    pred_d1 = _forward_eeg_subject_to_delta(
        ubm_model, subject_affine, readout, xb1, pb1, active_subject_idx,
        n_channels=n_ch, n_times=n_tm, token_order=t_ord,
    )
    z_norm1 = normalize_native_delta(pred_d1, readout.y_mean, readout.ref_g, readout.ref_s, scale=norm_scale)
    pred_rgb1 = rae.decode_raw(z_norm1)
    li_only = multiscale_rgb_l1_loss(pred_rgb1, tb1)
    if not torch.isfinite(li_only):
        raise RuntimeError(f"Nonfinite Li-only grad check loss: {li_only}")
    li_only.backward()

    gn_ro_li = assert_finite_gradients(readout)
    gn_lo_li = assert_finite_gradients(ubm_model.backbone)
    gn_af_li = assert_finite_gradients(subject_affine)
    if gn_ro_li <= 0.0 or gn_lo_li <= 0.0 or gn_af_li <= 0.0:
        raise RuntimeError(f"Zero Li-only grad norm: ro={gn_ro_li}, lora={gn_lo_li}, affine={gn_af_li}")

    # Verify ONLY active_subject_idx received affine gradient
    assert subject_affine.delta_gamma[active_subject_idx].grad is not None
    assert subject_affine.beta_params[active_subject_idx].grad is not None
    for s_i in range(subject_affine.n_subjects):
        g_t = subject_affine.delta_gamma[s_i].grad
        b_t = subject_affine.beta_params[s_i].grad
        g_norm = float(g_t.norm(2).item()) if g_t is not None else 0.0
        b_norm = float(b_t.norm(2).item()) if b_t is not None else 0.0
        if s_i == active_subject_idx:
            if g_norm <= 0.0 or b_norm <= 0.0:
                raise RuntimeError(f"Active subject {s_i} affine received zero Li gradient!")
        elif g_norm != 0.0 or b_norm != 0.0:
            raise RuntimeError(f"Inactive subject {s_i} affine unexpectedly received gradient!")

    # (2) Latent objective Lg + Ls + Lc_global + Lc_spatial on B=2 unique images
    ubm_model.zero_grad(set_to_none=True)
    readout.zero_grad(set_to_none=True)
    subject_affine.zero_grad(set_to_none=True)
    xb2 = x_eeg_probe[:2].to(device=device, dtype=torch.float32)
    pb2 = pos_batch_probe[:2].to(device=device, dtype=torch.float32)
    yb2 = y_probe[:2].to(device=device, dtype=torch.float32)
    yb2_proj = project_native_targets_onto_basis(yb2, readout.y_mean, readout.out_proj.pca_basis)
    pred_d2 = _forward_eeg_subject_to_delta(
        ubm_model, subject_affine, readout, xb2, pb2, active_subject_idx,
        n_channels=n_ch, n_times=n_tm, token_order=t_ord,
    )
    loss_lat = (
        centered_global_cosine_loss(pred_d2, yb2_proj, readout.y_mean)
        + spatial_patch_cosine_loss(pred_d2, yb2_proj, readout.y_mean)
        + symmetric_global_infonce_loss(pred_d2, yb2_proj, readout.y_mean, temperature=infonce_temp)
        + symmetric_spatial_4x4_infonce_loss(pred_d2, yb2_proj, readout.y_mean, temperature=infonce_temp)
    )
    if not torch.isfinite(loss_lat):
        raise RuntimeError(f"Nonfinite latent grad check loss: {loss_lat}")
    loss_lat.backward()
    gn_ro_lat = assert_finite_gradients(readout)
    gn_lo_lat = assert_finite_gradients(ubm_model.backbone)
    gn_af_lat = assert_finite_gradients(subject_affine)
    if gn_ro_lat <= 0.0 or gn_lo_lat <= 0.0 or gn_af_lat <= 0.0:
        raise RuntimeError(f"Zero latent grad norm: ro={gn_ro_lat}, lora={gn_lo_lat}, affine={gn_af_lat}")

    # Restore exact initial weights
    ubm_model.zero_grad(set_to_none=True)
    readout.zero_grad(set_to_none=True)
    subject_affine.zero_grad(set_to_none=True)
    readout.load_state_dict(init_ro_sd, strict=True)
    subject_affine.load_state_dict(init_aff_sd, strict=True)
    with torch.no_grad():
        for name, p in ubm_model.backbone.named_parameters():
            if "lora_" in name:
                p.copy_(init_lora_sd[name].to(device=p.device))
    set_ubm_lora_trainable(ubm_model, False)

    if model_state_dict_sha256(rae.model) != rae_sha_before:
        raise RuntimeError("Frozen RecoveryRAE mutated during Stage 6.7 grad check!")
    if tensor_sha256(readout.out_proj.pca_basis) != q_sha_before:
        raise RuntimeError("Fixed PCA basis Q mutated during Stage 6.7 grad check!")
    verify_ubm_lora_freeze_contract(
        ubm_model,
        expect_lora_trainable=False,
        expected_non_lora_sha256=expected_non_lora_sha,
        expected_semantic_readout_sha256=expected_semantic_ro_sha,
    )
    return {
        "li_only_loss": float(li_only.item()),
        "li_only_readout_grad_norm": gn_ro_li,
        "li_only_lora_grad_norm": gn_lo_li,
        "li_only_affine_grad_norm": gn_af_li,
        "latent_loss_probe": float(loss_lat.item()),
        "latent_readout_grad_norm": gn_ro_lat,
        "latent_lora_grad_norm": gn_lo_lat,
        "latent_affine_grad_norm": gn_af_lat,
        "subject_isolation_verified": True,
        "frozen_contracts_verified": True,
        "passed": True,
    }


@torch.no_grad()
def _extract_subject_affine_tokens_from_disk(
    *,
    ubm_model: Any,
    subject_affine: SubjectAffineTokenNorm,
    eeg_store: DiskStreamingSubjectEEGStore,
    subject: str,
    split_key: str,
    row_indices: Sequence[int],
    pos_single: torch.Tensor,
    token_geom: Mapping[str, Any],
    batch_size: int,
    device: torch.device,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Stream EEG rows for `subject` from disk, run live UBM, and apply `subject_affine`."""
    was_train_bb = ubm_model.backbone.training
    was_train_af = subject_affine.training
    ubm_model.backbone.eval()
    subject_affine.eval()

    n_ch = int(token_geom["n_channels"])
    n_tm = int(token_geom["n_times"])
    t_ord = str(token_geom["token_order"])
    s_idx = subject_affine.index_for_subject(subject)
    pos_dev = pos_single.to(device=device, dtype=torch.float32).unsqueeze(0)

    parts: list[torch.Tensor] = []
    n = len(row_indices)
    for start in range(0, n, int(batch_size)):
        stop = min(start + int(batch_size), n)
        xb = eeg_store.fetch_rows(subject, split_key, row_indices[start:stop], dtype=torch.float32).to(device)
        pb = pos_dev.expand(len(xb), -1, -1)
        tok3d = ubm_model.forward_tokens(xb, pb).float()
        tok4d = reshape_ubm_tokens(tok3d, n_ch, n_tm, t_ord)
        tok4d = subject_affine(tok4d, s_idx)
        parts.append(tok4d.cpu().to(out_dtype))

    ubm_model.backbone.train(was_train_bb)
    subject_affine.train(was_train_af)
    return torch.cat(parts, dim=0).contiguous()


@torch.no_grad()
def _evaluate_epoch_dev_select_multisubject(
    *,
    ubm_model: Any,
    subject_affine: SubjectAffineTokenNorm,
    readout: PCABasisReconstructionReadout,
    rae: Any,
    eeg_store: DiskStreamingSubjectEEGStore,
    train_subjects: Sequence[str],
    subj_dev_select_rows: Mapping[str, tuple[list[int], list[str]]],
    subj_positions: Mapping[str, torch.Tensor],
    dev_select_256_ids: Sequence[str],
    sel256_target_rgb: torch.Tensor,
    mean_rgb: torch.Tensor,
    sel256_conv_t: np.ndarray,
    sel256_conv_t_unit: np.ndarray,
    y_bank: BoundNativeRAETargetBank,
    token_geom: Mapping[str, Any],
    norm_scale: float,
    infonce_temp: float,
    latent_batch_size: int,
    decode_batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate Epoch k on the fixed dev_select_256 cohort across all training subjects.

    Returns per-subject & subject-macro-averaged Stage 6.6 selection scores AND corrected
    projected-target vs full-native-target validation diagnostics.
    """
    per_subject: dict[str, Any] = {}
    scores: list[float] = []
    c2w_1tr: list[float] = []
    c2w_avg: list[float] = []
    rr_1tr: list[float] = []
    rr_avg: list[float] = []

    proj_acc: dict[str, list[float]] = {}
    full_acc: dict[str, list[float]] = {}

    for subj in train_subjects:
        row_idx, trial_ids = subj_dev_select_rows[subj]
        tok_s = _extract_subject_affine_tokens_from_disk(
            ubm_model=ubm_model,
            subject_affine=subject_affine,
            eeg_store=eeg_store,
            subject=subj,
            split_key="val_multirep_x",
            row_indices=row_idx,
            pos_single=subj_positions[subj],
            token_geom=token_geom,
            batch_size=64,
            device=device,
            out_dtype=torch.float32,
        )
        diag = evaluate_projected_and_full_latent_diagnostics(
            model=readout,
            x_tokens=tok_s,
            y_bank=y_bank,
            trial_image_ids=trial_ids,
            norm_scale=norm_scale,
            infonce_temp=infonce_temp,
            batch_size=latent_batch_size,
            device=device,
        )
        sel = s66._evaluate_dev_select_256_s66(
            model=readout,
            rae=rae,
            x_dev_select_tokens=tok_s,
            dev_select_trial_ids=trial_ids,
            dev_select_256_ids=dev_select_256_ids,
            sel_target_rgb=sel256_target_rgb,
            mean_rgb=mean_rgb,
            sel_conv_t=sel256_conv_t,
            sel_conv_t_unit=sel256_conv_t_unit,
            norm_scale=norm_scale,
            batch_size=latent_batch_size,
            decode_batch_size=decode_batch_size,
            device=device,
        )
        del tok_s
        per_subject[subj] = {
            "selection_score": float(sel["selection_score"]),
            "score_first_trial": float(sel["score_first_trial"]),
            "score_averaged": float(sel["score_averaged"]),
            "first_trial_metrics": sel["first_trial"]["metrics"],
            "averaged_metrics": sel["averaged"]["metrics"],
            "latent_diagnostics": diag,
        }
        scores.append(float(sel["selection_score"]))
        c2w_1tr.append(float(sel["first_trial"]["metrics"]["convnext_pairwise_2way"]))
        c2w_avg.append(float(sel["averaged"]["metrics"]["convnext_pairwise_2way"]))
        rr_1tr.append(float(sel["first_trial"]["metrics"]["pixel_residual_pearson_r"]))
        rr_avg.append(float(sel["averaged"]["metrics"]["pixel_residual_pearson_r"]))
        for k, v in diag["projected_target_objective"].items():
            proj_acc.setdefault(k, []).append(float(v))
        for k, v in diag["full_native_target_metrics"].items():
            full_acc.setdefault(k, []).append(float(v))

    return {
        "macro_selection_score": float(np.mean(scores)),
        "macro_convnext_2way_first_trial": float(np.mean(c2w_1tr)),
        "macro_convnext_2way_averaged": float(np.mean(c2w_avg)),
        "macro_pixel_residual_r_first_trial": float(np.mean(rr_1tr)),
        "macro_pixel_residual_r_averaged": float(np.mean(rr_avg)),
        "macro_projected_target_objective": {k: float(np.mean(v)) for k, v in proj_acc.items()},
        "macro_full_native_target_metrics": {k: float(np.mean(v)) for k, v in full_acc.items()},
        "per_subject": per_subject,
    }


def _save_s67_checkpoint(
    out_dir: Path,
    *,
    readout: PCABasisReconstructionReadout,
    ubm_model: Any,
    subject_affine: SubjectAffineTokenNorm,
    geo: SubjectGeometryRegistry,
    model_kwargs: Mapping[str, Any],
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    from safetensors.numpy import save_file as save_safetensors_np

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ro_sha = save_pca_readout_checkpoint(
        out / "readout.safetensors",
        readout,
        model_kwargs=model_kwargs,
        metadata=metadata,
    )
    lora_receipt = save_reconstruction_lora_adapter(out / "lora_adapter", ubm_model)
    aff_sha = save_subject_affine_checkpoint(
        out / "subject_affine.safetensors",
        subject_affine,
        metadata=metadata,
    )
    geo_tensors = {
        f"pos_{s.subject}": np.ascontiguousarray(s.positions_mni_m.cpu().numpy(), dtype=np.float32)
        for s in geo._subjects
    }
    geo_path = out / "geometry.safetensors"
    save_safetensors_np(geo_tensors, str(geo_path))
    geo_sha = sha256_file(geo_path)
    receipt = {
        "checkpoint_dir": str(out),
        "readout_sha256": ro_sha,
        "subject_affine_sha256": aff_sha,
        "geometry_sha256": geo_sha,
        "lora_receipt": lora_receipt,
        "metadata": dict(metadata),
    }
    write_json(out / "checkpoint_receipt.json", receipt)
    return receipt


@torch.no_grad()
def _evaluate_subject_full_and_512(
    *,
    subject: str,
    model_s66: PCABasisReconstructionReadout,
    ubm_s66: Any,
    affine_identity: SubjectAffineTokenNorm,
    model_s67: PCABasisReconstructionReadout,
    ubm_s67: Any,
    affine_s67: SubjectAffineTokenNorm,
    rae: Any,
    eeg_store: DiskStreamingSubjectEEGStore,
    subj_meta: Mapping[str, Any],
    pos_single: torch.Tensor,
    dev_eval_set: set[str],
    train_fit_set: set[str],
    verify_512_ids: Sequence[str],
    ver_target_rgb: torch.Tensor,
    mean_rgb: torch.Tensor,
    ver_conv_t: np.ndarray,
    ver_conv_t_unit: np.ndarray,
    y_bank: BoundNativeRAETargetBank,
    token_geom: Mapping[str, Any],
    norm_scale: float,
    latent_batch_size: int,
    decode_batch_size: int,
    bootstrap_draws: int,
    split_seed: int,
    device: torch.device,
    override_s66_sub01_store: DiskStreamingSubjectEEGStore | None = None,
    override_s66_sub01_meta: Mapping[str, Any] | None = None,
    r1_raw_per_img_512: Mapping[str, Mapping[str, np.ndarray]] | None = None,
    mean_per_img_512: Mapping[str, np.ndarray],
) -> tuple[dict[str, Any], dict[str, dict[str, dict[str, np.ndarray]]], dict[str, dict[str, torch.Tensor]]]:
    """Evaluate matched Epoch 0 (s66_joint_lora) and Stage 6.7 on one subject's galleries & 512 cohort.

    Returns `(subject_report, per_img_512_by_regime, hist12_rgb_by_regime)`.
    """
    use_store = override_s66_sub01_store if override_s66_sub01_store is not None else eeg_store
    use_meta = override_s66_sub01_meta if override_s66_sub01_meta is not None else subj_meta

    vh_rows = use_meta["val_holdout_rows"]
    vm_rows = use_meta["val_multirep_rows"]
    tr_rows = subj_meta["train_rows"]

    vh_idx = [i for i, r in enumerate(vh_rows) if str(r["image_id"]) in dev_eval_set]
    vh_ids = [str(vh_rows[i]["image_id"]) for i in vh_idx]
    vm_idx = [i for i, r in enumerate(vm_rows) if str(r["image_id"]) in dev_eval_set]
    vm_ids = [str(vm_rows[i]["image_id"]) for i in vm_idx]

    # Sample up to 2,000 train_fit trials (or val_multirep for unseen sub-10) for matched random-token moments
    tr_fit_idx = [i for i, r in enumerate(tr_rows) if str(r["image_id"]) in train_fit_set]
    moment_split = "train_x" if len(tr_fit_idx) >= 64 else "val_multirep_x"
    moment_idx = tr_fit_idx[:2048] if moment_split == "train_x" else vm_idx[:2048]

    y_mean_cpu = model_s67.y_mean.detach().float().cpu()
    ref_g = float(model_s67.ref_g.item())
    ref_s = float(model_s67.ref_s.item())

    # Extract live tokens for both Epoch 0 (s66) and Stage 6.7 (s67)
    tok_s66_vh = _extract_subject_affine_tokens_from_disk(
        ubm_model=ubm_s66, subject_affine=affine_identity, eeg_store=use_store,
        subject=subject, split_key="val_holdout_x", row_indices=vh_idx,
        pos_single=pos_single, token_geom=token_geom, batch_size=64, device=device, out_dtype=torch.float16,
    )
    tok_s66_vm = _extract_subject_affine_tokens_from_disk(
        ubm_model=ubm_s66, subject_affine=affine_identity, eeg_store=use_store,
        subject=subject, split_key="val_multirep_x", row_indices=vm_idx,
        pos_single=pos_single, token_geom=token_geom, batch_size=64, device=device, out_dtype=torch.float16,
    )

    tok_s67_vh = _extract_subject_affine_tokens_from_disk(
        ubm_model=ubm_s67, subject_affine=affine_s67, eeg_store=use_store,
        subject=subject, split_key="val_holdout_x", row_indices=vh_idx,
        pos_single=pos_single, token_geom=token_geom, batch_size=64, device=device, out_dtype=torch.float16,
    )
    tok_s67_vm = _extract_subject_affine_tokens_from_disk(
        ubm_model=ubm_s67, subject_affine=affine_s67, eeg_store=use_store,
        subject=subject, split_key="val_multirep_x", row_indices=vm_idx,
        pos_single=pos_single, token_geom=token_geom, batch_size=64, device=device, out_dtype=torch.float16,
    )
    tok_s67_mom = _extract_subject_affine_tokens_from_disk(
        ubm_model=ubm_s67, subject_affine=affine_s67, eeg_store=eeg_store,
        subject=subject, split_key=moment_split, row_indices=moment_idx,
        pos_single=pos_single, token_geom=token_geom, batch_size=64, device=device, out_dtype=torch.float16,
    )

    # Pre-select first trial per unique image for dev_eval_first_trial so peak RAM stays
    # O(U=2,977) instead of O(N=12,000) while producing bit-identical first-trial metrics.
    seen_vm: set[str] = set()
    vm_first_pos: list[int] = []
    vm_first_ids: list[str] = []
    for pos, iid in enumerate(vm_ids):
        if iid not in seen_vm:
            seen_vm.add(iid)
            vm_first_pos.append(pos)
            vm_first_ids.append(iid)
    vm_first_pos_t = torch.tensor(vm_first_pos, dtype=torch.long)

    # Full-gallery native DINO latent evaluation: recording-disjoint val_holdout + matched dev_eval (2,977)
    latent_eval: dict[str, Any] = {}
    for m_key, m_obj, t_vh, t_vm in (
        ("s66_epoch0", model_s66, tok_s66_vh, tok_s66_vm),
        ("s67_selected", model_s67, tok_s67_vh, tok_s67_vm),
    ):
        t_vm_first = t_vm.index_select(0, vm_first_pos_t)
        latent_eval[m_key] = {
            "val_holdout_rec_disjoint": s65._evaluate_full_gallery_latent_with_spatial_rank(
                regime_name=f"{subject}_val_holdout",
                model=m_obj,
                x_tokens=t_vh,
                trial_image_ids=vh_ids,
                y_bank=y_bank,
                average_by_image=False,
                apply_normalization=True,
                norm_scale=norm_scale,
                batch_size=latent_batch_size,
                device=device,
            ),
            "dev_eval_first_trial": s65._evaluate_full_gallery_latent_with_spatial_rank(
                regime_name=f"{subject}_dev_eval_1tr",
                model=m_obj,
                x_tokens=t_vm_first,
                trial_image_ids=vm_first_ids,
                y_bank=y_bank,
                average_by_image=False,
                apply_normalization=True,
                norm_scale=norm_scale,
                batch_size=latent_batch_size,
                device=device,
            ),
            "dev_eval_averaged": s65._evaluate_full_gallery_latent_with_spatial_rank(
                regime_name=f"{subject}_dev_eval_avg",
                model=m_obj,
                x_tokens=t_vm,
                trial_image_ids=vm_ids,
                y_bank=y_bank,
                average_by_image=True,
                apply_normalization=True,
                norm_scale=norm_scale,
                batch_size=latent_batch_size,
                device=device,
            ),
        }
        del t_vm_first
        gc.collect()

    # Fixed 512-image decoded evaluation
    # For sub-01, first_trial uses val_holdout (exact Stage 6.6 match); for sub-02..10, dev_eval_vm has all 512/512!
    use_vh_for_1tr = set(verify_512_ids).issubset(set(vh_ids))
    t66_1tr_src, ids_1tr_src = (tok_s66_vh, vh_ids) if use_vh_for_1tr else (tok_s66_vm, vm_ids)
    t67_1tr_src = tok_s67_vh if use_vh_for_1tr else tok_s67_vm

    rand_1tr, rand_mom_1tr = sample_train_matched_random_tokens(
        tok_s67_mom, len(ids_1tr_src), seed=deterministic_seed("s67_rand_1tr", subject, base_seed=split_seed)
    )
    rand_avg, rand_mom_avg = sample_train_matched_random_tokens(
        tok_s67_mom, len(vm_ids), seed=deterministic_seed("s67_rand_avg", subject, base_seed=split_seed)
    )

    deltas_512: dict[str, dict[str, torch.Tensor]] = {"first_trial": {}, "averaged": {}}
    deltas_512["first_trial"]["s66_epoch0"], _ = s63._predict_subset_deltas(
        model=model_s66, x_tokens=t66_1tr_src, trial_image_ids=ids_1tr_src,
        target_image_ids=verify_512_ids, mode="first_trial", batch_size=latent_batch_size, device=device,
    )
    deltas_512["averaged"]["s66_epoch0"], _ = s63._predict_subset_deltas(
        model=model_s66, x_tokens=tok_s66_vm, trial_image_ids=vm_ids,
        target_image_ids=verify_512_ids, mode="averaged", batch_size=latent_batch_size, device=device,
    )
    deltas_512["first_trial"]["s67_selected"], _ = s63._predict_subset_deltas(
        model=model_s67, x_tokens=t67_1tr_src, trial_image_ids=ids_1tr_src,
        target_image_ids=verify_512_ids, mode="first_trial", batch_size=latent_batch_size, device=device,
    )
    deltas_512["averaged"]["s67_selected"], _ = s63._predict_subset_deltas(
        model=model_s67, x_tokens=tok_s67_vm, trial_image_ids=vm_ids,
        target_image_ids=verify_512_ids, mode="averaged", batch_size=latent_batch_size, device=device,
    )
    deltas_512["first_trial"]["s67_random"], _ = s63._predict_subset_deltas(
        model=model_s67, x_tokens=rand_1tr, trial_image_ids=ids_1tr_src,
        target_image_ids=verify_512_ids, mode="first_trial", batch_size=latent_batch_size, device=device,
    )
    deltas_512["averaged"]["s67_random"], _ = s63._predict_subset_deltas(
        model=model_s67, x_tokens=rand_avg, trial_image_ids=vm_ids,
        target_image_ids=verify_512_ids, mode="averaged", batch_size=latent_batch_size, device=device,
    )
    del tok_s66_vh, tok_s66_vm, tok_s67_vh, tok_s67_vm, tok_s67_mom, rand_1tr, rand_avg

    per_img_out: dict[str, dict[str, dict[str, np.ndarray]]] = {"first_trial": {}, "averaged": {}}
    hist12_out: dict[str, dict[str, torch.Tensor]] = {"first_trial": {}, "averaged": {}}
    ver_rep: dict[str, Any] = {}
    gates: dict[str, Any] = {}

    for reg_key in ("first_trial", "averaged"):
        d66 = deltas_512[reg_key]["s66_epoch0"]
        d67 = deltas_512[reg_key]["s67_selected"]
        shuf_perm = derange_by_image_id(
            verify_512_ids, seed=deterministic_seed("s67_shuf", subject, reg_key, base_seed=split_seed)
        )
        shuf_idx = torch.from_numpy(shuf_perm)
        pos_perm = f3._position_order(
            256, seed=deterministic_seed("s67_pos", subject, reg_key, base_seed=split_seed) % (2**31 - 1)
        )

        def _wrong_pos(d_in: torch.Tensor) -> torch.Tensor:
            g_d, s_d = decompose(d_in)
            return g_d + s_d.flatten(2).index_select(2, pos_perm).reshape_as(s_d)

        z_map = {
            "s66_epoch0": normalize_native_delta(d66, y_mean_cpu, ref_g, ref_s, scale=norm_scale),
            "s67_selected": normalize_native_delta(d67, y_mean_cpu, ref_g, ref_s, scale=norm_scale),
            "s67_shuffled": normalize_native_delta(d67[shuf_idx], y_mean_cpu, ref_g, ref_s, scale=norm_scale),
            "s67_random": normalize_native_delta(deltas_512[reg_key]["s67_random"], y_mean_cpu, ref_g, ref_s, scale=norm_scale),
            "s67_wrong_position": normalize_native_delta(_wrong_pos(d67), y_mean_cpu, ref_g, ref_s, scale=norm_scale),
            "s67_global_only": normalize_global_only_delta(d67, y_mean_cpu, ref_g, scale=norm_scale),
        }
        summary_512: dict[str, dict[str, float]] = {}
        raw_stats_512: dict[str, Any] = {}
        for m_name, z_m in z_map.items():
            rgb_m, raw_m = decode_raw_with_stats(
                rae, z_m, batch_size=decode_batch_size, device=device,
                reject_nonfinite=True, label=f"s67_{subject}_{reg_key}_{m_name}",
            )
            assert rgb_m is not None
            sum_m, pi_m = s63._score_decoded_rgb(
                rgb=rgb_m, target_rgb=ver_target_rgb, mean_rgb=mean_rgb,
                conv_target=ver_conv_t, conv_target_unit=ver_conv_t_unit, device=device,
            )
            sum_m["convnext_2way"] = float(sum_m["convnext_pairwise_2way"])
            summary_512[m_name] = sum_m
            per_img_out[reg_key][m_name] = pi_m
            raw_stats_512[m_name] = raw_m
            hist12_out[reg_key][m_name] = rgb_m[:12].clone()
            if subject == "sub-01" and m_name in ("s66_epoch0", "s67_selected"):
                hist12_out[reg_key][f"{m_name}_extra64"] = rgb_m[12:76].clone()
            del rgb_m

        # Paired CIs for this subject
        pi = per_img_out[reg_key]
        chance_arr = np.full(len(verify_512_ids), 0.5, dtype=np.float64)
        ci_vs_chance_67 = paired_image_bootstrap_ci(
            pi["s67_selected"]["convnext_2way"], chance_arr,
            n_draws=bootstrap_draws, seed=deterministic_seed("s67_ch", subject, reg_key, base_seed=split_seed),
        )
        ci_vs_chance_66 = paired_image_bootstrap_ci(
            pi["s66_epoch0"]["convnext_2way"], chance_arr,
            n_draws=bootstrap_draws, seed=deterministic_seed("s66_ch", subject, reg_key, base_seed=split_seed),
        )
        paired_cis: dict[str, dict[str, dict[str, float]]] = {}
        comp_list = [
            ("s67_minus_s66", "s67_selected", "s66_epoch0"),
            ("s67_minus_shuffled", "s67_selected", "s67_shuffled"),
            ("s67_minus_random", "s67_selected", "s67_random"),
            ("s67_minus_wrong_pos", "s67_selected", "s67_wrong_position"),
            ("s67_minus_global_only", "s67_selected", "s67_global_only"),
        ]
        for cname, ak, bk in comp_list:
            paired_cis[cname] = {
                mk: paired_image_bootstrap_ci(
                    pi[ak][mk], pi[bk][mk], n_draws=bootstrap_draws,
                    seed=deterministic_seed("s67_ci", subject, reg_key, cname, mk, base_seed=split_seed),
                )
                for mk in CI_METRICS
            }
        paired_cis["s67_minus_train_mean"] = {
            mk: paired_image_bootstrap_ci(
                pi["s67_selected"][mk], mean_per_img_512[mk], n_draws=bootstrap_draws,
                seed=deterministic_seed("s67_ci_mean", subject, reg_key, mk, base_seed=split_seed),
            )
            for mk in CI_METRICS
        }
        # For sub-01 use exact Stage 6.2 R1-Raw reference; for sub-02..10 use matched Stage 6.6 Epoch 0 (labeled explicitly)
        use_r1_raw = r1_raw_per_img_512 is not None and subject == "sub-01"
        r1_ref_kind = "stage6_2_r1_raw" if use_r1_raw else "stage6_6_epoch0_s66_joint_lora"
        ref_r1 = r1_raw_per_img_512[reg_key] if use_r1_raw else pi["s66_epoch0"]
        paired_cis["s67_minus_r1_ref"] = {
            mk: paired_image_bootstrap_ci(
                pi["s67_selected"][mk], ref_r1[mk], n_draws=bootstrap_draws,
                seed=deterministic_seed("s67_ci_r1", subject, reg_key, mk, base_seed=split_seed),
            )
            for mk in CI_METRICS
        }

        gates[reg_key] = evaluate_stage6_4_promotion_gate(
            ci_vs_r1_raw=paired_cis["s67_minus_r1_ref"],
            ci_vs_mean=paired_cis["s67_minus_train_mean"],
            ci_vs_shuffled=paired_cis["s67_minus_shuffled"],
            ci_vs_random=paired_cis["s67_minus_random"],
            ci_vs_wrong_pos=paired_cis["s67_minus_wrong_pos"],
            convnext_2way_ci_vs_chance=ci_vs_chance_67,
            candidate_name=f"s67_{subject}_{reg_key}",
        )
        gates[reg_key]["r1_reference_kind"] = r1_ref_kind
        ver_rep[reg_key] = {
            "first_trial_source": "val_holdout" if use_vh_for_1tr else "dev_eval_all",
            "r1_reference_kind": r1_ref_kind,
            "summary_512": summary_512,
            "decoder_raw_stats": raw_stats_512,
            "paired_bootstrap_ci": paired_cis,
            "convnext_2way_minus_chance_ci": {"s66_epoch0": ci_vs_chance_66, "s67_selected": ci_vs_chance_67},
        }

    s_rep = {
        "subject": subject,
        "n_val_holdout_dev_eval_trials": len(vh_idx),
        "n_val_holdout_dev_eval_unique": len(set(vh_ids)),
        "n_dev_eval_all_trials": len(vm_idx),
        "n_dev_eval_all_unique": len(set(vm_ids)),
        "random_ubm_moments": {"first_trial": rand_mom_1tr, "averaged": rand_mom_avg},
        "full_gallery_latent": latent_eval,
        "verification_512": ver_rep,
        "promotion_gates": gates,
        "promote": bool(gates["first_trial"]["passed"] and gates["averaged"]["passed"]),
    }
    return s_rep, per_img_out, hist12_out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 6.7 — Multi-Subject Native DINO Reconstruction")
    ap.add_argument("--neuro-cache-dir", type=Path, default=Path("/workspace/things-eeg2/stage6_7_neuro_cache"))
    ap.add_argument("--cache-tag", type=str, default="_ses-04_task-train_run-05_s0_d0.5_s67")
    ap.add_argument(
        "--sub01-s66-neuro-cache-json",
        type=Path,
        default=Path("/workspace/things-eeg2/stage5-neuro-cache/sub-01_ses-04_task-train_run-05_s0_d0.5.json"),
    )
    ap.add_argument("--sub01-manifest", type=Path, default=Path("/workspace/things-eeg2/dev.jsonl"))
    ap.add_argument("--sub02-manifest", type=Path, default=Path("/workspace/things-eeg2/sub-02-dev.jsonl"))
    ap.add_argument("--manifests-dir", type=Path, default=Path("/workspace/things-eeg2/stage6_7_manifests"))
    ap.add_argument("--things-root", type=Path, default=Path("/workspace/things-eeg2/nm000232"))
    ap.add_argument(
        "--a0-artifact-dir",
        type=Path,
        default=Path("/workspace/things-eeg2/stage6_1_recovery/run_a0_incumbent_loss"),
    )
    ap.add_argument(
        "--s66-joint-dir",
        type=Path,
        default=Path("/workspace/things-eeg2/stage6_6_basis_lora/s66_run/best_joint_lora"),
    )
    ap.add_argument("--stage6-2-dir", type=Path, default=Path("/workspace/things-eeg2/stage6_2_native_rae"))
    ap.add_argument("--rae-cache-dir", type=Path, default=Path("/tmp/stage6_4_cache/rae_targets"))
    ap.add_argument("--rgb-cache-path", type=Path, default=Path("/tmp/stage6_5_cache/train_fit_rgb_u8.safetensors"))
    ap.add_argument("--output-dir", type=Path, default=Path("/workspace/things-eeg2/stage6_7_multisubject"))
    ap.add_argument("--cohort-json", type=Path, default=ROOT / "docs/assets/audit/reconstruction_audit.json")
    ap.add_argument("--expected-a0-sha256", type=str, default=s66.DEFAULT_EXPECTED_A0_SHA256)
    ap.add_argument("--train-subjects", type=str, default=",".join(TRAIN_SUBJECTS_DEFAULT))
    ap.add_argument("--transfer-subjects", type=str, default=",".join(TRANSFER_SUBJECTS_DEFAULT))
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--split-seed", type=int, default=20260501)
    ap.add_argument("--train-seed", type=int, default=33)
    ap.add_argument("--max-epochs", type=int, default=6)
    ap.add_argument("--early-stop-patience", type=int, default=3)
    ap.add_argument("--readout-lr", type=float, default=3e-5)
    ap.add_argument("--lora-lr", type=float, default=1e-5)
    ap.add_argument("--affine-lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--infonce-temp", type=float, default=0.07)
    ap.add_argument("--decoder-li-weight", type=float, default=0.5)
    ap.add_argument("--norm-scale", type=float, default=0.75)
    ap.add_argument("--latent-batch-size", type=int, default=32)
    ap.add_argument("--decoder-eff-batch-size", type=int, default=8)
    ap.add_argument("--decode-batch-size", type=int, default=16)
    ap.add_argument("--select-sample-count", type=int, default=256)
    ap.add_argument("--bootstrap-draws", type=int, default=2000)
    ap.add_argument("--eval-saved", action="store_true")
    args = ap.parse_args(argv)

    t_start = time.perf_counter()
    s62._enforce_fp32_no_tf32()
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = args.output_dir / "s67_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    grids_dir = args.output_dir / "grids"
    grids_dir.mkdir(parents=True, exist_ok=True)

    train_subjects = [s.strip() for s in args.train_subjects.split(",") if s.strip()]
    transfer_subjects = [s.strip() for s in args.transfer_subjects.split(",") if s.strip()]
    all_subjects = train_subjects + transfer_subjects

    print(
        f"[S6.7] Starting Stage 6.7 Multi-Subject Native DINO Reconstruction on {device} | "
        f"train={train_subjects} transfer={transfer_subjects}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 1. Global Stage 6.6 Partitions, Pre-Training Audits & Geometry Registry
    # ------------------------------------------------------------------
    s1_s66_meta = json.loads(args.sub01_s66_neuro_cache_json.read_text())
    s1_s66_st = args.sub01_s66_neuro_cache_json.with_suffix(".safetensors")
    verify_tensor_cache_sha256(s1_s66_st, s1_s66_meta.get("tensor_sha256"), label="sub-01 s66 neuro cache")

    s1_train_ids = [str(r["image_id"]) for r in s1_s66_meta["train_rows"]]
    dev_eval_ids = sorted(
        {str(r["image_id"]) for r in s1_s66_meta["val_holdout_rows"]}
        | {str(r["image_id"]) for r in s1_s66_meta["val_multirep_rows"]}
    )
    splits = partition_development_images_disjoint(
        s1_train_ids, select_fraction=0.10, calib_fraction=0.10,
        seed=int(args.split_seed), forbidden_eval_ids=dev_eval_ids,
    )
    train_fit_ids = sorted(splits["train_fit_image_ids"])
    dev_select_ids = sorted(splits["dev_select_image_ids"])
    dev_calib_ids = sorted(splits["dev_calib_image_ids"])
    train_fit_set = set(train_fit_ids)
    dev_select_set = set(dev_select_ids)
    dev_eval_set = set(dev_eval_ids)
    dev_all_ids = sorted(train_fit_set | dev_select_set | set(dev_calib_ids) | dev_eval_set)

    # Fixed dev_select_256 and verify_512 cohorts (exact Stage 6.6 match)
    rng_sel256 = np.random.default_rng(deterministic_seed("stage6_5_dev_select_256", base_seed=int(args.split_seed)))
    dev_select_256_ids = [
        dev_select_ids[i]
        for i in sorted(rng_sel256.choice(len(dev_select_ids), size=int(args.select_sample_count), replace=False).tolist())
    ]

    audit_12 = json.loads(args.cohort_json.read_text())
    cohort_12_ids = [str(i) for i in audit_12["cohort_image_ids"]]
    val_h_s1_ids = [str(r["image_id"]) for r in s1_s66_meta["val_holdout_rows"]]
    val_m_s1_ids = [str(r["image_id"]) for r in s1_s66_meta["val_multirep_rows"]]
    shared_val_s1 = sorted(set(val_h_s1_ids) & set(val_m_s1_ids))
    pool_after_12 = [i for i in shared_val_s1 if i not in set(cohort_12_ids)]
    rng_64 = np.random.default_rng(int(args.split_seed))
    extra_64_ids = [pool_after_12[i] for i in sorted(rng_64.choice(len(pool_after_12), size=64, replace=False).tolist())]
    existing_76_ids = list(cohort_12_ids) + list(extra_64_ids)
    pool_after_76 = [i for i in shared_val_s1 if i not in set(existing_76_ids)]
    rng_436 = np.random.default_rng(deterministic_seed("stage6_3_extra_436", base_seed=int(args.split_seed)))
    extra_436_ids = [pool_after_76[i] for i in sorted(rng_436.choice(len(pool_after_76), size=436, replace=False).tolist())]
    verify_512_ids = list(existing_76_ids) + list(extra_436_ids)
    assert len(verify_512_ids) == 512 and len(set(verify_512_ids)) == 512

    # Load & verify all 10 subject caches
    subject_metas: dict[str, dict[str, Any]] = {}
    subject_st_paths: dict[str, Path] = {}
    image_map: dict[str, str] = {}
    for subj in all_subjects:
        mp = args.neuro_cache_dir / f"{subj}{args.cache_tag}.json"
        sp = args.neuro_cache_dir / f"{subj}{args.cache_tag}.safetensors"
        meta = json.loads(mp.read_text())
        verify_tensor_cache_sha256(sp, meta.get("tensor_sha256"), label=f"neuro cache ({subj})")
        subject_metas[subj] = meta
        subject_st_paths[subj] = sp
        for k in ("train_rows", "val_holdout_rows", "val_multirep_rows"):
            for r in meta[k]:
                image_map.setdefault(str(r["image_id"]), str(r["stimulus_path"]))

    print(f"[S6.7:Audit] Hashing {len(dev_all_ids)} unique stimulus JPEGs...", flush=True)
    source_hashes = {iid: sha256_file(image_map[iid]) for iid in dev_all_ids}

    # Official test exclusion audits
    official_test_audits: dict[str, Any] = {}
    official_test_audits["sub-01"] = verify_official_test_exclusion(
        manifest_path=args.sub01_manifest, dev_image_ids=dev_all_ids,
        neuro_meta=subject_metas["sub-01"], things_root=args.things_root,
    )
    if "sub-02" in subject_metas:
        official_test_audits["sub-02"] = verify_official_test_exclusion(
            manifest_path=args.sub02_manifest, dev_image_ids=dev_all_ids,
            neuro_meta=subject_metas["sub-02"], things_root=args.things_root,
        )
    for subj in all_subjects:
        if subj in official_test_audits:
            continue
        aud_p = args.manifests_dir / f"{subj}-official-test-audit.json"
        if not aud_p.is_file():
            raise FileNotFoundError(f"Missing official-test audit receipt for {subj}: {aud_p}")
        rep = json.loads(aud_p.read_text())
        if int(rep.get("official_test_id_overlap_count", -1)) != 0:
            raise RuntimeError(f"Official test overlap detected in {subj}: {rep}")
        official_test_audits[subj] = rep

    multisubj_audit = verify_multisubject_data_audit(
        subject_metas=subject_metas,
        train_subjects=train_subjects,
        transfer_subjects=transfer_subjects,
        train_fit_ids=train_fit_ids,
        dev_select_ids=dev_select_ids,
        dev_calib_ids=dev_calib_ids,
        dev_eval_ids=dev_eval_ids,
        source_hashes=source_hashes,
    )
    print(
        f"[S6.7:Audit] CLEAN across {len(train_subjects)} train + {len(transfer_subjects)} transfer subjects | "
        f"reserved={multisubj_audit['global_reserved_count']} (digest={multisubj_audit['global_reserved_digest'][:12]})",
        flush=True,
    )

    eeg_store = DiskStreamingSubjectEEGStore(subject_st_paths)
    s1_s66_store = DiskStreamingSubjectEEGStore({"sub-01": s1_s66_st})

    # Register actual subject-specific 3D electrode coordinates in SubjectGeometryRegistry
    geo = SubjectGeometryRegistry()
    subj_geo_idx: dict[str, int] = {}
    subj_positions: dict[str, torch.Tensor] = {}
    for subj in all_subjects:
        pos = eeg_store.read_positions(subj)
        subj_positions[subj] = pos
        subj_geo_idx[subj] = geo.register(subj, subject_metas[subj]["channels"], pos, require_same_channel_order=True)
    max_coord_diff = max(
        float((subj_positions[a] - subj_positions[b]).abs().max().item())
        for i, a in enumerate(all_subjects)
        for b in all_subjects[i + 1 :]
    ) if len(all_subjects) > 1 else 0.0
    print(
        f"[S6.7:Geometry] SubjectGeometryRegistry verified ({len(all_subjects)} subjects, "
        f"{len(subject_metas[all_subjects[0]]['channels'])}ch canonical, max_coord_diff={max_coord_diff:.4e} m)",
        flush=True,
    )

    # Build per-subject train_fit (image_id -> [row_indices]) and dev_select row lists
    subject_img_to_trials: dict[str, dict[str, list[int]]] = {}
    subj_dev_select_rows: dict[str, tuple[list[int], list[str]]] = {}
    train_fit_union_covered: set[str] = set()
    total_train_fit_trials_all = 0
    total_pairs_per_epoch = 0
    for subj in train_subjects:
        m: dict[str, list[int]] = {}
        for idx, r in enumerate(subject_metas[subj]["train_rows"]):
            iid = str(r["image_id"])
            if iid in train_fit_set:
                m.setdefault(iid, []).append(idx)
                total_train_fit_trials_all += 1
        subject_img_to_trials[subj] = m
        train_fit_union_covered.update(m.keys())
        total_pairs_per_epoch += len(m)

        ds_idx = [i for i, r in enumerate(subject_metas[subj]["val_multirep_rows"]) if str(r["image_id"]) in dev_select_set]
        ds_ids = [str(subject_metas[subj]["val_multirep_rows"][i]["image_id"]) for i in ds_idx]
        if not set(dev_select_256_ids).issubset(set(ds_ids)):
            raise RuntimeError(f"Subject {subj} missing fixed dev_select_256 images!")
        subj_dev_select_rows[subj] = (ds_idx, ds_ids)

    print(
        f"[S6.7:Coverage] Total train_fit trials={total_train_fit_trials_all:,} | "
        f"subject-image pairs/epoch={total_pairs_per_epoch:,} | "
        f"unique train_fit union={len(train_fit_union_covered)}/{len(train_fit_ids)}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 2. Load Frozen RAE, Shared RAE/RGB Banks & Stage 6.6 Best Joint-LoRA Checkpoint
    # ------------------------------------------------------------------
    rae = f3._decoder(str(device))
    rae.load()
    rae.model.requires_grad_(False).eval()
    assert_all_frozen(rae.model, label="RecoveryRAE_large_s67_init")
    rae_state_sha_init = model_state_dict_sha256(rae.model)

    y_bank = s62._load_or_extract_rae_bank(
        rae=rae, image_map=image_map, all_image_ids=dev_all_ids,
        source_hashes=source_hashes, cache_dir=args.rae_cache_dir, batch_size=32,
    )
    train_fit_rgb_u8, rgb_cache_binding = s65._load_or_cache_rgb_u8(
        unique_ids=train_fit_ids, image_map=image_map,
        source_hashes=source_hashes, cache_path=args.rgb_cache_path,
    )
    fit_id_to_u_pos = {iid: idx for idx, iid in enumerate(train_fit_ids)}

    s66_ro_path = args.s66_joint_dir / "readout.safetensors"
    s66_lora_dir = args.s66_joint_dir / "lora_adapter"
    s66_ro_sha = sha256_file(s66_ro_path)
    model_pca, s66_ro_meta = load_pca_readout_checkpoint(s66_ro_path, device=device)
    model_kwargs = json.loads(s66_ro_meta["model_kwargs"])
    y_mean_cpu = model_pca.y_mean.detach().float().cpu()
    ref_g = float(model_pca.ref_g.item())
    ref_s = float(model_pca.ref_s.item())
    q_sha_init = tensor_sha256(model_pca.out_proj.pca_basis)

    ubm_model, ubm_init_info = load_a0_ubm_for_reconstruction_lora(
        args.a0_artifact_dir,
        expected_a0_sha256=args.expected_a0_sha256,
        lora_adapter_dir=s66_lora_dir,
        device=device,
    )
    non_lora_sha_init = str(ubm_init_info["non_lora_backbone_sha256"])
    semantic_ro_sha_init = str(ubm_init_info["semantic_readout_sha256"])
    lora_sha_init = str(ubm_init_info["lora_sha256"])

    subject_affine = SubjectAffineTokenNorm(train_subjects, emb_dim=768).to(device)
    assert torch.all(subject_affine.gamma == 1.0) and torch.all(subject_affine.beta == 0.0)

    # Verify live token ordering on sub-01
    s0 = train_subjects[0]
    probe_ids = sorted(subject_img_to_trials[s0].keys())[:8]
    probe_rows = [subject_img_to_trials[s0][iid][0] for iid in probe_ids]
    probe_eeg = eeg_store.fetch_rows(s0, "train_x", probe_rows, dtype=torch.float32)
    probe_pos_b = _verified_batch_positions(geo, subj_geo_idx[s0], len(probe_eeg), subj_positions[s0], device)
    token_geom = verify_and_reshape_ubm_tokens(
        ubm_model.forward_tokens, probe_eeg[:2].to(device), probe_pos_b[:2], patch_size=100, expected_dim=768,
    )
    n_ch, n_tm, t_ord = int(token_geom["n_channels"]), int(token_geom["n_times"]), str(token_geom["token_order"])

    # Pre-training gradient-flow check & microbatch benchmark
    probe_y = y_bank.gather_fp32(y_bank.indices_for(probe_ids), device="cpu")
    probe_rgb_u8 = train_fit_rgb_u8[torch.tensor([fit_id_to_u_pos[i] for i in probe_ids], dtype=torch.long)]
    grad_check = _verify_stage6_7_gradient_flow(
        ubm_model=ubm_model, subject_affine=subject_affine, readout=model_pca, rae=rae,
        x_eeg_probe=probe_eeg[:2], pos_batch_probe=probe_pos_b[:2], active_subject_idx=0,
        y_probe=probe_y[:2], rgb_probe=probe_rgb_u8[:2].float() / 255.0,
        token_geom=token_geom, norm_scale=float(args.norm_scale), infonce_temp=float(args.infonce_temp),
        expected_non_lora_sha=non_lora_sha_init, expected_semantic_ro_sha=semantic_ro_sha_init, device=device,
    )
    print(
        f"[S6.7:GradCheck] PASSED: Li ro={grad_check['li_only_readout_grad_norm']:.4f} "
        f"lora={grad_check['li_only_lora_grad_norm']:.4f} aff={grad_check['li_only_affine_grad_norm']:.4f}",
        flush=True,
    )

    best_microbatch, mb_bench = s66._benchmark_joint_decoder_microbatches(
        ubm_model=ubm_model, readout=model_pca, rae=rae, x_eeg_probe=probe_eeg,
        pos_single=subj_positions[s0], y_probe=probe_y, rgb_probe_u8=probe_rgb_u8,
        token_geom=token_geom, norm_scale=float(args.norm_scale), device=device, candidates=(1, 2, 4, 8),
    )
    del probe_eeg, probe_pos_b, probe_y, probe_rgb_u8

    mean_rgb, mean_raw_stats = decode_raw_with_stats(
        rae, y_mean_cpu, batch_size=1, device=device, reject_nonfinite=True, label="train_mean"
    )
    assert mean_rgb is not None
    sel256_target_rgb, sel256_conv_t, sel256_conv_t_unit = s63._load_target_rgb_and_convnext(
        dev_select_256_ids, image_map, device
    )

    best_ckpt_dir = run_dir / "best_s67"
    run_binding = {
        "stage": "6.7",
        "run_name": "s67_multisubject_native_dino",
        "init_s66_readout_sha256": s66_ro_sha,
        "init_s66_lora_sha256": lora_sha_init,
        "backbone_a0_sha256": args.expected_a0_sha256,
        "rae_state_sha256": rae_state_sha_init,
        "rae_bank_binding_digest": y_bank.binding_digest(),
        "rgb_cache_binding_digest": rgb_cache_binding,
        "pca_basis_sha256": q_sha_init,
        "train_subjects": train_subjects,
        "transfer_subjects": transfer_subjects,
        "ref_g": ref_g,
        "ref_s": ref_s,
        "norm_scale": float(args.norm_scale),
        "train_cfg": {
            "seed": int(args.train_seed),
            "max_epochs": int(args.max_epochs),
            "early_stop_patience": int(args.early_stop_patience),
            "readout_lr": float(args.readout_lr),
            "lora_lr": float(args.lora_lr),
            "affine_lr": float(args.affine_lr),
            "weight_decay": float(args.weight_decay),
            "grad_clip": float(args.grad_clip),
            "infonce_temp": float(args.infonce_temp),
            "decoder_li_weight": float(args.decoder_li_weight),
            "latent_batch_size": int(args.latent_batch_size),
            "decoder_eff_batch_size": int(args.decoder_eff_batch_size),
            "decoder_microbatch": int(best_microbatch),
            "cosine_min_ratio": 0.05,
        },
    }
    run_id = digest(run_binding)

    # ------------------------------------------------------------------
    # 3. Epoch 0 Evaluation + Multi-Subject Training (Max 6 Epochs)
    # ------------------------------------------------------------------
    if args.eval_saved and (run_dir / "complete.json").is_file() and (run_dir / "curve.json").is_file():
        saved_comp = json.loads((run_dir / "complete.json").read_text())
        history = json.loads((run_dir / "curve.json").read_text())
        best_epoch = int(saved_comp["best_epoch"])
        best_score = float(saved_comp["best_macro_selection_score"])
        best_receipt = dict(saved_comp["best_checkpoint_receipt"])
        early_stopped = bool(saved_comp["early_stopped"])
        early_stop_epoch = saved_comp.get("early_stop_epoch")
        total_latent_steps = int(saved_comp["total_latent_steps"])
        total_decoder_steps = int(saved_comp["total_decoder_steps"])
        rae_state_sha_post_train = model_state_dict_sha256(rae.model)
        del model_pca, subject_affine, train_fit_rgb_u8
    else:
        ep0_t0 = time.perf_counter()
        ep0_eval = _evaluate_epoch_dev_select_multisubject(
            ubm_model=ubm_model, subject_affine=subject_affine, readout=model_pca, rae=rae,
            eeg_store=eeg_store, train_subjects=train_subjects, subj_dev_select_rows=subj_dev_select_rows,
            subj_positions=subj_positions, dev_select_256_ids=dev_select_256_ids,
            sel256_target_rgb=sel256_target_rgb, mean_rgb=mean_rgb,
            sel256_conv_t=sel256_conv_t, sel256_conv_t_unit=sel256_conv_t_unit,
            y_bank=y_bank, token_geom=token_geom, norm_scale=float(args.norm_scale),
            infonce_temp=float(args.infonce_temp), latent_batch_size=int(args.latent_batch_size),
            decode_batch_size=int(args.decode_batch_size), device=device,
        )
        best_score = float(ep0_eval["macro_selection_score"])
        best_epoch = 0
        best_receipt = _save_s67_checkpoint(
            best_ckpt_dir, readout=model_pca, ubm_model=ubm_model, subject_affine=subject_affine,
            geo=geo, model_kwargs=model_kwargs,
            metadata={"stage": "6.7", "epoch": "0", "macro_selection_score": f"{best_score:.8f}", "run_id": run_id},
        )
        history: list[dict[str, Any]] = [
            {
                "epoch": 0,
                "elapsed_s": round(time.perf_counter() - ep0_t0, 2),
                "dev_select_multisubject": ep0_eval,
                "is_best": True,
                "no_improve": 0,
            }
        ]
        write_json(run_dir / "curve.json", history)
        print(
            f"[S6.7:Ep 00/{args.max_epochs}] macro_sel256={best_score:.4f} "
            f"[1tr:c2w={ep0_eval['macro_convnext_2way_first_trial']:.4f},rr={ep0_eval['macro_pixel_residual_r_first_trial']:+.4f}; "
            f"avg:c2w={ep0_eval['macro_convnext_2way_averaged']:.4f},rr={ep0_eval['macro_pixel_residual_r_averaged']:+.4f}] "
            f"| proj_L={ep0_eval['macro_projected_target_objective']['l_latent']:.4f} "
            f"(lcs={ep0_eval['macro_projected_target_objective']['lc_spatial']:.3f}) "
            f"full_L={ep0_eval['macro_full_native_target_metrics']['l_latent']:.4f} ({history[0]['elapsed_s']:.1f}s)",
            flush=True,
        )

        torch.manual_seed(int(args.train_seed))
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(args.train_seed))

        set_ubm_lora_trainable(ubm_model, True)
        verify_ubm_lora_freeze_contract(
            ubm_model, expect_lora_trainable=True,
            expected_non_lora_sha256=non_lora_sha_init, expected_semantic_readout_sha256=semantic_ro_sha_init,
        )
        readout_params = list(model_pca.parameters())
        lora_params = [p for n, p in ubm_model.backbone.named_parameters() if "lora_" in n]
        affine_params = list(subject_affine.parameters())
        all_trainable = readout_params + lora_params + affine_params
        optimizer = torch.optim.AdamW(
            [
                {"params": readout_params, "lr": float(args.readout_lr), "weight_decay": float(args.weight_decay)},
                {"params": lora_params, "lr": float(args.lora_lr), "weight_decay": float(args.weight_decay)},
                {"params": affine_params, "lr": float(args.affine_lr), "weight_decay": float(args.weight_decay)},
            ]
        )

        # Precompute total planned optimizer steps across max_epochs for exact smooth cosine decay to 5%
        ep1_batches = build_multisubject_round_robin_batches(
            train_subjects, subject_img_to_trials, epoch=1,
            batch_size=int(args.latent_batch_size), base_seed=int(args.train_seed),
        )
        dec_eff_bs = int(args.decoder_eff_batch_size)
        steps_per_ep = sum(1 + math.ceil(len(t_idx) / dec_eff_bs) for _, t_idx, _ in ep1_batches)
        total_planned_steps = max(1, int(args.max_epochs) * steps_per_ep)

        global_step = 0
        total_latent_steps = 0
        total_decoder_steps = 0
        no_improve = 0
        early_stopped = False
        early_stop_epoch: int | None = None
        seen_trials_by_subj: dict[str, set[int]] = {s: set() for s in train_subjects}

        for ep in range(1, int(args.max_epochs) + 1):
            ep_t0 = time.perf_counter()
            ep_batches = ep1_batches if ep == 1 else build_multisubject_round_robin_batches(
                train_subjects, subject_img_to_trials, epoch=ep,
                batch_size=int(args.latent_batch_size), base_seed=int(args.train_seed),
            )
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            model_pca.train()
            subject_affine.train()
            ubm_model.backbone.train()
            ubm_model.readout.eval()
            rae.model.eval()

            lat_sums = {"loss": 0.0, "lg": 0.0, "ls": 0.0, "lc_global": 0.0, "lc_spatial": 0.0}
            dec_sums = {"loss": 0.0, "lg": 0.0, "ls": 0.0, "li": 0.0}
            ep_lat_steps = 0
            ep_dec_steps = 0
            ep_dec_imgs = 0
            per_subj_imgs: dict[str, int] = {s: 0 for s in train_subjects}
            lr_start = (
                s66._cosine_lr(float(args.readout_lr), global_step, total_planned_steps, 0.05),
                s66._cosine_lr(float(args.lora_lr), global_step, total_planned_steps, 0.05),
                s66._cosine_lr(float(args.affine_lr), global_step, total_planned_steps, 0.05),
            )

            for b_i, (subj, chunk_trials, chunk_ids) in enumerate(ep_batches):
                seen_trials_by_subj[subj].update(chunk_trials)
                s_aff_idx = subject_affine.index_for_subject(subj)
                assert s_aff_idx is not None
                g_idx = subj_geo_idx[subj]
                exp_pos = subj_positions[subj]

                # Stream subject EEG batch directly from disk
                xb_cpu = eeg_store.fetch_rows(subj, "train_x", chunk_trials, dtype=torch.float32)
                xb_eeg = xb_cpu.to(device=device, dtype=torch.float32)
                pos_b = _verified_batch_positions(geo, g_idx, len(chunk_trials), exp_pos, device)
                yb = y_bank.gather_fp32(y_bank.indices_for(chunk_ids), device=device)
                yb_proj = project_native_targets_onto_basis(yb, model_pca.y_mean, model_pca.out_proj.pca_basis)

                # Update cosine LRs for latent step
                optimizer.param_groups[0]["lr"] = s66._cosine_lr(float(args.readout_lr), global_step, total_planned_steps, 0.05)
                optimizer.param_groups[1]["lr"] = s66._cosine_lr(float(args.lora_lr), global_step, total_planned_steps, 0.05)
                optimizer.param_groups[2]["lr"] = s66._cosine_lr(float(args.affine_lr), global_step, total_planned_steps, 0.05)

                # (A) Latent update (bs=32, subject-homogeneous, unique image IDs)
                optimizer.zero_grad(set_to_none=True)
                pred_delta = _forward_eeg_subject_to_delta(
                    ubm_model, subject_affine, model_pca, xb_eeg, pos_b, s_aff_idx,
                    n_channels=n_ch, n_times=n_tm, token_order=t_ord,
                )
                lg = centered_global_cosine_loss(pred_delta, yb_proj, model_pca.y_mean)
                ls = spatial_patch_cosine_loss(pred_delta, yb_proj, model_pca.y_mean)
                lcg = symmetric_global_infonce_loss(pred_delta, yb_proj, model_pca.y_mean, temperature=float(args.infonce_temp))
                lcs = symmetric_spatial_4x4_infonce_loss(pred_delta, yb_proj, model_pca.y_mean, temperature=float(args.infonce_temp))
                loss_lat = lg + ls + lcg + lcs
                if not torch.isfinite(loss_lat):
                    raise RuntimeError(f"Nonfinite latent loss at ep={ep} batch={b_i} ({subj}): {loss_lat}")
                loss_lat.backward()
                assert_finite_gradients(model_pca)
                assert_finite_gradients(ubm_model.backbone)
                assert_finite_gradients(subject_affine)
                torch.nn.utils.clip_grad_norm_(all_trainable, float(args.grad_clip))
                optimizer.step()
                global_step += 1

                lat_sums["loss"] += float(loss_lat.item())
                lat_sums["lg"] += float(lg.item())
                lat_sums["ls"] += float(ls.item())
                lat_sums["lc_global"] += float(lcg.item())
                lat_sums["lc_spatial"] += float(lcs.item())
                ep_lat_steps += 1
                total_latent_steps += 1
                del xb_eeg, pos_b, yb, yb_proj, pred_delta, lg, ls, lcg, lcs, loss_lat

                # (B) Interleaved Decoder-Supervised Updates (eff_bs=8)
                for sub_start in range(0, len(chunk_trials), dec_eff_bs):
                    sub_stop = min(sub_start + dec_eff_bs, len(chunk_trials))
                    sub_n = sub_stop - sub_start
                    optimizer.param_groups[0]["lr"] = s66._cosine_lr(float(args.readout_lr), global_step, total_planned_steps, 0.05)
                    optimizer.param_groups[1]["lr"] = s66._cosine_lr(float(args.lora_lr), global_step, total_planned_steps, 0.05)
                    optimizer.param_groups[2]["lr"] = s66._cosine_lr(float(args.affine_lr), global_step, total_planned_steps, 0.05)

                    optimizer.zero_grad(set_to_none=True)
                    for mb_start in range(sub_start, sub_stop, best_microbatch):
                        mb_stop = min(mb_start + best_microbatch, sub_stop)
                        mb_n = mb_stop - mb_start
                        mb_ids = chunk_ids[mb_start:mb_stop]

                        xb_d = xb_cpu[mb_start:mb_stop].to(device=device, dtype=torch.float32)
                        pos_d = _verified_batch_positions(geo, g_idx, mb_n, exp_pos, device)
                        yb_d = y_bank.gather_fp32(y_bank.indices_for(mb_ids), device=device)
                        yb_d_proj = project_native_targets_onto_basis(yb_d, model_pca.y_mean, model_pca.out_proj.pca_basis)
                        mb_u_idx = torch.tensor([fit_id_to_u_pos[iid] for iid in mb_ids], dtype=torch.long)
                        tb_d = train_fit_rgb_u8[mb_u_idx].to(device=device, dtype=torch.float32) / 255.0

                        pred_d = _forward_eeg_subject_to_delta(
                            ubm_model, subject_affine, model_pca, xb_d, pos_d, s_aff_idx,
                            n_channels=n_ch, n_times=n_tm, token_order=t_ord,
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
                            raise RuntimeError(f"Nonfinite decoder loss at ep={ep} batch={b_i} ({subj}): {loss_d}")
                        (loss_d * (float(mb_n) / float(sub_n))).backward()

                        dec_sums["loss"] += float(loss_d.item()) * mb_n
                        dec_sums["lg"] += float(lg_d.item()) * mb_n
                        dec_sums["ls"] += float(ls_d.item()) * mb_n
                        dec_sums["li"] += float(li_d.item()) * mb_n
                        ep_dec_imgs += mb_n
                        per_subj_imgs[subj] += mb_n
                        del xb_d, pos_d, yb_d, yb_d_proj, tb_d, pred_d, z_norm, pred_rgb_raw, lg_d, ls_d, li_d, loss_d

                    assert_finite_gradients(model_pca)
                    assert_finite_gradients(ubm_model.backbone)
                    assert_finite_gradients(subject_affine)
                    torch.nn.utils.clip_grad_norm_(all_trainable, float(args.grad_clip))
                    optimizer.step()
                    global_step += 1
                    ep_dec_steps += 1
                    total_decoder_steps += 1
                del xb_cpu

            # Verify frozen invariants after every epoch
            post_contract = verify_ubm_lora_freeze_contract(
                ubm_model, expect_lora_trainable=True,
                expected_non_lora_sha256=non_lora_sha_init, expected_semantic_readout_sha256=semantic_ro_sha_init,
            )
            if tensor_sha256(model_pca.out_proj.pca_basis) != q_sha_init:
                raise RuntimeError(f"Fixed PCA basis Q mutated at epoch {ep}!")
            if model_state_dict_sha256(rae.model) != rae_state_sha_init:
                raise RuntimeError(f"Frozen RecoveryRAE mutated at epoch {ep}!")

            ep_eval = _evaluate_epoch_dev_select_multisubject(
                ubm_model=ubm_model, subject_affine=subject_affine, readout=model_pca, rae=rae,
                eeg_store=eeg_store, train_subjects=train_subjects, subj_dev_select_rows=subj_dev_select_rows,
                subj_positions=subj_positions, dev_select_256_ids=dev_select_256_ids,
                sel256_target_rgb=sel256_target_rgb, mean_rgb=mean_rgb,
                sel256_conv_t=sel256_conv_t, sel256_conv_t_unit=sel256_conv_t_unit,
                y_bank=y_bank, token_geom=token_geom, norm_scale=float(args.norm_scale),
                infonce_temp=float(args.infonce_temp), latent_batch_size=int(args.latent_batch_size),
                decode_batch_size=int(args.decode_batch_size), device=device,
            )
            sc = float(ep_eval["macro_selection_score"])
            is_best = sc > best_score
            if is_best:
                best_score = sc
                best_epoch = ep
                no_improve = 0
                best_receipt = _save_s67_checkpoint(
                    best_ckpt_dir, readout=model_pca, ubm_model=ubm_model, subject_affine=subject_affine,
                    geo=geo, model_kwargs=model_kwargs,
                    metadata={"stage": "6.7", "epoch": str(ep), "macro_selection_score": f"{sc:.8f}", "run_id": run_id},
                )
            else:
                no_improve += 1

            ep_dt = time.perf_counter() - ep_t0
            ep_rec = {
                "epoch": ep,
                "elapsed_s": round(ep_dt, 2),
                "lr_start": {"readout": lr_start[0], "lora": lr_start[1], "affine": lr_start[2]},
                "lr_end": {
                    "readout": optimizer.param_groups[0]["lr"],
                    "lora": optimizer.param_groups[1]["lr"],
                    "affine": optimizer.param_groups[2]["lr"],
                },
                "lora_sha256": post_contract["lora_sha256"],
                "affine_gamma_mean": float(subject_affine.gamma.detach().mean().item()),
                "affine_gamma_std": float(subject_affine.gamma.detach().std().item()),
                "affine_beta_rms": float(subject_affine.beta.detach().square().mean().sqrt().item()),
                "coverage": {
                    "subject_image_pairs_epoch": ep_dec_imgs,
                    "per_subject_images_epoch": per_subj_imgs,
                    "cumulative_unique_trials_seen": sum(len(v) for v in seen_trials_by_subj.values()),
                    "total_train_fit_trials": total_train_fit_trials_all,
                },
                "train_latent": {**{k: v / max(ep_lat_steps, 1) for k, v in lat_sums.items()}, "n_steps": ep_lat_steps},
                "train_decoder": {**{k: v / max(ep_dec_imgs, 1) for k, v in dec_sums.items()}, "n_images": ep_dec_imgs, "n_steps": ep_dec_steps},
                "dev_select_multisubject": ep_eval,
                "is_best": is_best,
                "no_improve": no_improve,
            }
            history.append(ep_rec)
            write_json(run_dir / "curve.json", history)

            print(
                f"[S6.7:Ep {ep:02d}/{args.max_epochs}] lat={ep_rec['train_latent']['loss']:.4f} "
                f"dec={ep_rec['train_decoder']['loss']:.4f}(Li={ep_rec['train_decoder']['li']:.4f}) "
                f"| macro_sel256={sc:.4f} [1tr:c2w={ep_eval['macro_convnext_2way_first_trial']:.4f},"
                f"rr={ep_eval['macro_pixel_residual_r_first_trial']:+.4f}; "
                f"avg:c2w={ep_eval['macro_convnext_2way_averaged']:.4f},"
                f"rr={ep_eval['macro_pixel_residual_r_averaged']:+.4f}] "
                f"| proj_L={ep_eval['macro_projected_target_objective']['l_latent']:.4f} "
                f"full_L={ep_eval['macro_full_native_target_metrics']['l_latent']:.4f} "
                f"no_imp={no_improve}/{args.early_stop_patience} {'*BEST* ' if is_best else ''}({ep_dt:.1f}s)",
                flush=True,
            )
            if no_improve >= int(args.early_stop_patience):
                early_stopped = True
                early_stop_epoch = ep
                print(f"[S6.7:EarlyStop] Stopped after epoch {ep} (best_epoch={best_epoch}, best={best_score:.4f})", flush=True)
                break

        rae_state_sha_post_train = model_state_dict_sha256(rae.model)
        if rae_state_sha_post_train != rae_state_sha_init:
            raise RuntimeError("Frozen RecoveryRAE mutated during Stage 6.7 training!")
        del model_pca, subject_affine, optimizer, train_fit_rgb_u8
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    del ubm_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 4. Strictly Reload Epoch 0 (S6.6) & Selected Stage 6.7 Checkpoints
    # ------------------------------------------------------------------
    model_s66, _ = load_pca_readout_checkpoint(s66_ro_path, device=device)
    model_s66.requires_grad_(False).eval()
    ubm_s66, _ = load_a0_ubm_for_reconstruction_lora(
        args.a0_artifact_dir, expected_a0_sha256=args.expected_a0_sha256,
        lora_adapter_dir=s66_lora_dir, device=device,
    )
    affine_identity = SubjectAffineTokenNorm(train_subjects, emb_dim=768).to(device).eval()

    model_s67, _ = load_pca_readout_checkpoint(best_ckpt_dir / "readout.safetensors", device=device)
    model_s67.requires_grad_(False).eval()
    assert_all_frozen(model_s67, label="Stage6_7_Selected_Readout")
    if tensor_sha256(model_s67.out_proj.pca_basis) != q_sha_init:
        raise RuntimeError("Reloaded Stage 6.7 PCA basis SHA mismatch!")

    ubm_s67, ubm_s67_reload_info = load_a0_ubm_for_reconstruction_lora(
        args.a0_artifact_dir, expected_a0_sha256=args.expected_a0_sha256,
        lora_adapter_dir=best_ckpt_dir / "lora_adapter", device=device,
    )
    verify_ubm_lora_freeze_contract(
        ubm_s67, expect_lora_trainable=False,
        expected_non_lora_sha256=non_lora_sha_init, expected_semantic_readout_sha256=semantic_ro_sha_init,
    )
    affine_s67, _ = load_subject_affine_checkpoint(best_ckpt_dir / "subject_affine.safetensors", device=device)
    affine_s67.requires_grad_(False).eval()

    complete_receipt = {
        "stage": "6.7",
        "run_id": run_id,
        "run_binding": run_binding,
        "epochs_completed": len(history) - 1,
        "early_stopped": early_stopped,
        "early_stop_epoch": early_stop_epoch,
        "best_epoch": best_epoch,
        "best_macro_selection_score": best_score,
        "best_checkpoint_receipt": best_receipt,
        "best_lora_reload_sha256": ubm_s67_reload_info["lora_sha256"],
        "reload_verified": True,
        "total_latent_steps": total_latent_steps,
        "total_decoder_steps": total_decoder_steps,
    }
    write_json(run_dir / "complete.json", complete_receipt)

    # ------------------------------------------------------------------
    # 5. Evaluate All 10 Subjects (sub-01..09 + Zero-Shot sub-10)
    # ------------------------------------------------------------------
    ver_target_rgb, ver_conv_t, ver_conv_t_unit = s63._load_target_rgb_and_convnext(verify_512_ids, image_map, device)
    z_ver_true = y_bank.gather_fp32(y_bank.indices_for(verify_512_ids), device="cpu")
    oracle_512_rgb, _ = decode_raw_with_stats(
        rae, z_ver_true, batch_size=int(args.decode_batch_size), device=device, reject_nonfinite=True, label="oracle_512"
    )
    assert oracle_512_rgb is not None
    oracle_sum, oracle_per_img = s63._score_decoded_rgb(
        rgb=oracle_512_rgb, target_rgb=ver_target_rgb, mean_rgb=mean_rgb,
        conv_target=ver_conv_t, conv_target_unit=ver_conv_t_unit, device=device,
    )
    oracle_sum["convnext_2way"] = float(oracle_sum["convnext_pairwise_2way"])

    # Constrained oracle ceilings on exact 512 verification images (no EEG training):
    # (1) PCA-256 projected DINO oracle, (2) PCA-256 projected + 0.75 RMS normalized DINO oracle
    q_256_cpu = model_s67.out_proj.pca_basis.detach().float().cpu()
    z_ver_pca = project_native_targets_onto_basis(z_ver_true, y_mean_cpu, q_256_cpu)
    oracle_pca_512_rgb, _ = decode_raw_with_stats(
        rae, z_ver_pca, batch_size=int(args.decode_batch_size), device=device, reject_nonfinite=True, label="oracle_pca256_512"
    )
    assert oracle_pca_512_rgb is not None
    oracle_pca_sum, _ = s63._score_decoded_rgb(
        rgb=oracle_pca_512_rgb, target_rgb=ver_target_rgb, mean_rgb=mean_rgb,
        conv_target=ver_conv_t, conv_target_unit=ver_conv_t_unit, device=device,
    )
    oracle_pca_sum["convnext_2way"] = float(oracle_pca_sum["convnext_pairwise_2way"])

    z_ver_pca_norm = normalize_native_delta(
        z_ver_pca - y_mean_cpu, y_mean_cpu, ref_g, ref_s, scale=float(args.norm_scale)
    )
    oracle_pca_norm_512_rgb, _ = decode_raw_with_stats(
        rae, z_ver_pca_norm, batch_size=int(args.decode_batch_size), device=device, reject_nonfinite=True, label="oracle_pca256_norm075_512"
    )
    assert oracle_pca_norm_512_rgb is not None
    oracle_pca_norm_sum, _ = s63._score_decoded_rgb(
        rgb=oracle_pca_norm_512_rgb, target_rgb=ver_target_rgb, mean_rgb=mean_rgb,
        conv_target=ver_conv_t, conv_target_unit=ver_conv_t_unit, device=device,
    )
    oracle_pca_norm_sum["convnext_2way"] = float(oracle_pca_norm_sum["convnext_pairwise_2way"])
    print(
        f"[S6.7:Oracle512] Full: pix_r={oracle_sum['pixel_pearson_r']:.4f} res_r={oracle_sum['pixel_residual_pearson_r']:+.4f} "
        f"c2w={oracle_sum['convnext_pairwise_2way']:.4f} | "
        f"PCA-256: pix_r={oracle_pca_sum['pixel_pearson_r']:.4f} res_r={oracle_pca_sum['pixel_residual_pearson_r']:+.4f} "
        f"c2w={oracle_pca_sum['convnext_pairwise_2way']:.4f} | "
        f"PCA-256+Norm0.75: pix_r={oracle_pca_norm_sum['pixel_pearson_r']:.4f} res_r={oracle_pca_norm_sum['pixel_residual_pearson_r']:+.4f} "
        f"c2w={oracle_pca_norm_sum['convnext_pairwise_2way']:.4f}",
        flush=True,
    )

    oracle_pca_12_rgb = oracle_pca_512_rgb[:12].clone()
    oracle_pca_norm_12_rgb = oracle_pca_norm_512_rgb[:12].clone()
    oracle_12_rgb = oracle_512_rgb[:12].clone()
    oracle_extra64_rgb = oracle_512_rgb[12:76].clone()
    del z_ver_true, z_ver_pca, z_ver_pca_norm, oracle_512_rgb, oracle_pca_512_rgb, oracle_pca_norm_512_rgb
    gc.collect()

    mean_512_rgb = mean_rgb.expand(len(verify_512_ids), -1, -1, -1).contiguous()
    mean_sum, mean_per_img = s63._score_decoded_rgb(
        rgb=mean_512_rgb, target_rgb=ver_target_rgb, mean_rgb=mean_rgb,
        conv_target=ver_conv_t, conv_target_unit=ver_conv_t_unit, device=device, is_constant_mean=True,
    )
    mean_sum["convnext_2way"] = float(mean_sum["convnext_pairwise_2way"])

    # Optional exact R1-Raw per-image reference for sub-01 promotion gate
    r1_raw_per_img: dict[str, dict[str, np.ndarray]] | None = None
    r1_ckpt_path = args.stage6_2_dir / "r1_a0_lplora" / "best.safetensors"
    if r1_ckpt_path.is_file():
        ubm_a0_r1, _ = load_a0_ubm_for_reconstruction_lora(
            args.a0_artifact_dir, expected_a0_sha256=args.expected_a0_sha256, device=device,
        )
        model_r1 = f3.load_readout(r1_ckpt_path, device=device).eval()
        r1_raw_per_img = {}
        for rk, sk, rows_k, mode_k in (
            ("first_trial", "val_holdout_x", s1_s66_meta["val_holdout_rows"], "first_trial"),
            ("averaged", "val_multirep_x", s1_s66_meta["val_multirep_rows"], "averaged"),
        ):
            r_idx = list(range(len(rows_k)))
            r_ids = [str(r["image_id"]) for r in rows_k]
            tok_r1 = _extract_subject_affine_tokens_from_disk(
                ubm_model=ubm_a0_r1, subject_affine=affine_identity, eeg_store=s1_s66_store,
                subject="sub-01", split_key=sk, row_indices=r_idx,
                pos_single=subj_positions["sub-01"], token_geom=token_geom,
                batch_size=64, device=device, out_dtype=torch.float16,
            )
            d_r1, _ = s63._predict_subset_deltas(
                model=model_r1, x_tokens=tok_r1, trial_image_ids=r_ids,
                target_image_ids=verify_512_ids, mode=mode_k,
                batch_size=int(args.latent_batch_size), device=device,
            )
            rgb_r1, _ = decode_raw_with_stats(
                rae, y_mean_cpu + d_r1, batch_size=int(args.decode_batch_size),
                device=device, reject_nonfinite=True, label=f"r1_raw_{rk}",
            )
            assert rgb_r1 is not None
            _, pi_r1 = s63._score_decoded_rgb(
                rgb=rgb_r1, target_rgb=ver_target_rgb, mean_rgb=mean_rgb,
                conv_target=ver_conv_t, conv_target_unit=ver_conv_t_unit, device=device,
            )
            r1_raw_per_img[rk] = pi_r1
            del tok_r1, d_r1, rgb_r1
        del ubm_a0_r1, model_r1

    per_subject_reports: dict[str, Any] = {}
    per_subject_per_img: dict[str, dict[str, dict[str, dict[str, np.ndarray]]]] = {}
    per_subject_hist12: dict[str, dict[str, dict[str, torch.Tensor]]] = {}

    for subj in all_subjects:
        print(f"[S6.7:Eval] Evaluating {subj}...", flush=True)
        s_rep, s_pi, s_h12 = _evaluate_subject_full_and_512(
            subject=subj,
            model_s66=model_s66, ubm_s66=ubm_s66, affine_identity=affine_identity,
            model_s67=model_s67, ubm_s67=ubm_s67, affine_s67=affine_s67,
            rae=rae, eeg_store=eeg_store, subj_meta=subject_metas[subj],
            pos_single=subj_positions[subj], dev_eval_set=dev_eval_set, train_fit_set=train_fit_set,
            verify_512_ids=verify_512_ids, ver_target_rgb=ver_target_rgb, mean_rgb=mean_rgb,
            ver_conv_t=ver_conv_t, ver_conv_t_unit=ver_conv_t_unit, y_bank=y_bank,
            token_geom=token_geom, norm_scale=float(args.norm_scale),
            latent_batch_size=int(args.latent_batch_size), decode_batch_size=int(args.decode_batch_size),
            bootstrap_draws=int(args.bootstrap_draws), split_seed=int(args.split_seed), device=device,
            override_s66_sub01_store=s1_s66_store if subj == "sub-01" else None,
            override_s66_sub01_meta=s1_s66_meta if subj == "sub-01" else None,
            r1_raw_per_img_512=r1_raw_per_img if subj == "sub-01" else None,
            mean_per_img_512=mean_per_img,
        )
        per_subject_reports[subj] = s_rep
        per_subject_per_img[subj] = s_pi
        per_subject_hist12[subj] = s_h12

        s1m = s_rep["verification_512"]["averaged"]["summary_512"]["s67_selected"]
        s0m = s_rep["verification_512"]["averaged"]["summary_512"]["s66_epoch0"]
        g_avg = s_rep["promotion_gates"]["averaged"]
        print(
            f"[S6.7:Eval:{subj}] avg 512: S6.6 c2w={s0m['convnext_pairwise_2way']:.4f} rr={s0m['pixel_residual_pearson_r']:+.4f} "
            f"-> S6.7 c2w={s1m['convnext_pairwise_2way']:.4f} rr={s1m['pixel_residual_pearson_r']:+.4f} "
            f"| gates_avg={sum(g_avg['checks'].values())}/12",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 6. Subject-Macro Averages & Stimulus-Clustered Bootstrap 95% CIs
    # ------------------------------------------------------------------
    def _build_macro_block(sub_list: Sequence[str], block_name: str) -> dict[str, Any]:
        out_blk: dict[str, Any] = {"subjects": list(sub_list), "n_subjects": len(sub_list), "regimes": {}}
        chance_mat = np.full((len(sub_list), len(verify_512_ids)), 0.5, dtype=np.float64)
        for rk in ("first_trial", "averaged"):
            macro_sum: dict[str, dict[str, float]] = {}
            for m_key in ("s66_epoch0", "s67_selected", "s67_shuffled", "s67_random", "s67_wrong_position", "s67_global_only"):
                macro_sum[m_key] = {
                    mk: float(
                        np.mean(
                            [
                                per_subject_reports[s]["verification_512"][rk]["summary_512"][m_key].get(
                                    mk,
                                    per_subject_reports[s]["verification_512"][rk]["summary_512"][m_key].get(
                                        "convnext_pairwise_2way" if mk == "convnext_2way" else mk
                                    ),
                                )
                                for s in sub_list
                            ]
                        )
                    )
                    for mk in CI_METRICS
                }
            # Stimulus-clustered paired bootstrap CIs accounting for shared 512 stimulus IDs across subjects
            clustered_cis: dict[str, dict[str, dict[str, float]]] = {}
            for cname, ak, bk in (
                ("s67_minus_s66", "s67_selected", "s66_epoch0"),
                ("s67_minus_shuffled", "s67_selected", "s67_shuffled"),
                ("s67_minus_random", "s67_selected", "s67_random"),
                ("s67_minus_wrong_pos", "s67_selected", "s67_wrong_position"),
                ("s67_minus_global_only", "s67_selected", "s67_global_only"),
            ):
                clustered_cis[cname] = {
                    mk: stimulus_clustered_paired_bootstrap_ci(
                        np.stack([per_subject_per_img[s][rk][ak][mk] for s in sub_list], axis=0),
                        np.stack([per_subject_per_img[s][rk][bk][mk] for s in sub_list], axis=0),
                        n_draws=int(args.bootstrap_draws),
                        seed=deterministic_seed("s67_clust", block_name, rk, cname, mk, base_seed=int(args.split_seed)),
                    )
                    for mk in CI_METRICS
                }
            clustered_cis["s67_minus_train_mean"] = {
                mk: stimulus_clustered_paired_bootstrap_ci(
                    np.stack([per_subject_per_img[s][rk]["s67_selected"][mk] for s in sub_list], axis=0),
                    np.broadcast_to(mean_per_img[mk][None, :], (len(sub_list), len(verify_512_ids))),
                    n_draws=int(args.bootstrap_draws),
                    seed=deterministic_seed("s67_clust_mean", block_name, rk, mk, base_seed=int(args.split_seed)),
                )
                for mk in CI_METRICS
            }
            conv2w_chance_67 = stimulus_clustered_paired_bootstrap_ci(
                np.stack([per_subject_per_img[s][rk]["s67_selected"]["convnext_2way"] for s in sub_list], axis=0),
                chance_mat,
                n_draws=int(args.bootstrap_draws),
                seed=deterministic_seed("s67_clust_ch", block_name, rk, base_seed=int(args.split_seed)),
            )
            out_blk["regimes"][rk] = {
                "macro_summary_512": macro_sum,
                "stimulus_clustered_bootstrap_ci": clustered_cis,
                "convnext_2way_minus_chance_clustered_ci": conv2w_chance_67,
            }
        return out_blk

    macro_summaries = {
        "train_subjects_01_09": _build_macro_block(train_subjects, "train_01_09"),
        "new_train_subjects_02_09": _build_macro_block([s for s in train_subjects if s != "sub-01"], "train_02_09"),
        "all_subjects_01_10": _build_macro_block(all_subjects, "all_01_10"),
    }

    # ------------------------------------------------------------------
    # 7. Render Visual Grids & Write Report
    # ------------------------------------------------------------------
    idx12 = list(range(12))
    # Constrained oracle ceiling grid (12 historical images)
    s63._render_custom_grid(
        columns=(
            ("original", "Original"),
            ("oracle_full", "Full DINO"),
            ("oracle_pca256", "PCA-256"),
            ("oracle_pca256_norm", "PCA-256+0.75N"),
        ),
        decoded_rgb={
            "original": ver_target_rgb[:12],
            "oracle_full": oracle_12_rgb,
            "oracle_pca256": oracle_pca_12_rgb,
            "oracle_pca256_norm": oracle_pca_norm_12_rgb,
        },
        row_indices=idx12, row_labels=cohort_12_ids,
        out_png=grids_dir / "oracle_ceilings_cohort12.png",
        out_jpg=grids_dir / "oracle_ceilings_cohort12_preview.jpg", tile=128,
    )
    for rk in ("first_trial", "averaged"):
        # sub-01 comparison grid
        s1_h = {"original": ver_target_rgb[:12], "oracle": oracle_12_rgb, **per_subject_hist12["sub-01"][rk]}
        s63._render_custom_grid(
            columns=(
                ("original", "Original"),
                ("oracle", "Oracle"),
                ("s66_epoch0", "S6.6-LoRA"),
                ("s67_selected", "S6.7-Multi"),
                ("s67_global_only", "GlobalOnly"),
                ("s67_shuffled", "Shuffled"),
                ("s67_random", "Random"),
                ("s67_wrong_position", "WrongPos"),
            ),
            decoded_rgb=s1_h, row_indices=idx12, row_labels=cohort_12_ids,
            out_png=grids_dir / f"sub01_cohort12_{rk}.png",
            out_jpg=grids_dir / f"sub01_cohort12_{rk}_preview.jpg", tile=128,
        )
        # sub-01 extra64 grids (p1 & p2)
        if "s67_selected_extra64" in per_subject_hist12["sub-01"][rk]:
            e64_rgb = {
                "original": ver_target_rgb[12:76],
                "oracle": oracle_extra64_rgb,
                "s66_epoch0": per_subject_hist12["sub-01"][rk]["s66_epoch0_extra64"],
                "s67_selected": per_subject_hist12["sub-01"][rk]["s67_selected_extra64"],
            }
            for p_idx, (st, sp) in enumerate(((0, 32), (32, 64)), start=1):
                s63._render_custom_grid(
                    columns=(("original", "Original"), ("oracle", "Oracle"), ("s66_epoch0", "S6.6-LoRA"), ("s67_selected", "S6.7-Multi")),
                    decoded_rgb=e64_rgb, row_indices=list(range(st, sp)), row_labels=list(extra_64_ids[st:sp]),
                    out_png=grids_dir / f"sub01_extra64_{rk}_p{p_idx}.png",
                    out_jpg=grids_dir / f"sub01_extra64_{rk}_p{p_idx}_preview.jpg", tile=120,
                )
        # sub-10 zero-shot grid
        if "sub-10" in per_subject_hist12:
            s10_h = {"original": ver_target_rgb[:12], "oracle": oracle_12_rgb, **per_subject_hist12["sub-10"][rk]}
            s63._render_custom_grid(
                columns=(
                    ("original", "Original"),
                    ("oracle", "Oracle"),
                    ("s66_epoch0", "S6.6 (0-shot)"),
                    ("s67_selected", "S6.7 (0-shot)"),
                    ("s67_global_only", "GlobalOnly"),
                    ("s67_shuffled", "Shuffled"),
                    ("s67_random", "Random"),
                    ("s67_wrong_position", "WrongPos"),
                ),
                decoded_rgb=s10_h, row_indices=idx12, row_labels=cohort_12_ids,
                out_png=grids_dir / f"sub10_zeroshot_cohort12_{rk}.png",
                out_jpg=grids_dir / f"sub10_zeroshot_cohort12_{rk}_preview.jpg", tile=128,
            )
        # Multi-subject cohort12 grid
        rep_subjs = [s for s in ("sub-01", "sub-02", "sub-05", "sub-09") if s in per_subject_hist12]
        ms_h: dict[str, torch.Tensor] = {"original": ver_target_rgb[:12], "oracle": oracle_12_rgb}
        ms_cols: list[tuple[str, str]] = [("original", "Original"), ("oracle", "Oracle")]
        for rs in rep_subjs:
            ms_h[f"{rs}_s67"] = per_subject_hist12[rs][rk]["s67_selected"]
            ms_cols.append((f"{rs}_s67", f"{rs} S6.7"))
        if "sub-10" in per_subject_hist12:
            ms_h["s10_s66"] = per_subject_hist12["sub-10"][rk]["s66_epoch0"]
            ms_h["s10_s67"] = per_subject_hist12["sub-10"][rk]["s67_selected"]
            ms_cols.extend([("s10_s66", "sub-10 S6.6"), ("s10_s67", "sub-10 S6.7")])
        s63._render_custom_grid(
            columns=tuple(ms_cols), decoded_rgb=ms_h, row_indices=idx12, row_labels=cohort_12_ids,
            out_png=grids_dir / f"multisubject_cohort12_{rk}.png",
            out_jpg=grids_dir / f"multisubject_cohort12_{rk}_preview.jpg", tile=128,
        )

    rae_state_sha_end = model_state_dict_sha256(rae.model)
    if rae_state_sha_end != rae_state_sha_init:
        raise RuntimeError("Frozen RecoveryRAE mutated during Stage 6.7 evaluation!")

    eeg_store.close()
    s1_s66_store.close()

    report = {
        "stage": "6.7",
        "title": "Stage 6.7 — Multi-Subject Native DINO Reconstruction",
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "config": run_binding["train_cfg"],
        "microbatch_benchmark": mb_bench,
        "geometry_registry": geo.to_metadata(),
        "max_cross_subject_coord_diff_m": max_coord_diff,
        "integrity": {
            "official_test_audits": official_test_audits,
            "multisubject_data_audit": multisubj_audit,
            "init_s66_readout_sha256": s66_ro_sha,
            "init_s66_lora_sha256": lora_sha_init,
            "pca_basis_sha256": q_sha_init,
            "rae_model_id": RELEASES["large"][0],
            "rae_revision": RELEASES["large"][1],
            "rae_state_sha256_init": rae_state_sha_init,
            "rae_state_sha256_post_train": rae_state_sha_post_train,
            "rae_state_sha256_end": rae_state_sha_end,
            "rae_frozen_verified": (rae_state_sha_init == rae_state_sha_post_train == rae_state_sha_end),
            "rae_target_bank_binding_digest": y_bank.binding_digest(),
            "rgb_cache_binding_digest": rgb_cache_binding,
            "pre_train_gradient_check": grad_check,
        },
        "training_coverage": {
            "train_subjects": train_subjects,
            "transfer_subjects": transfer_subjects,
            "total_train_fit_trials": total_train_fit_trials_all,
            "subject_image_pairs_per_epoch": total_pairs_per_epoch,
            "unique_train_fit_union": len(train_fit_union_covered),
            "unique_train_fit_total": len(train_fit_ids),
        },
        "selection_summary": {
            "epochs_completed": len(history) - 1,
            "early_stopped": early_stopped,
            "early_stop_epoch": early_stop_epoch,
            "best_epoch": best_epoch,
            "best_macro_selection_score": best_score,
            "best_checkpoint_receipt": best_receipt,
        },
        "training_curve": history,
        "learned_subject_affine": {
            subj: {
                "gamma_mean": float(affine_s67.gamma[i].detach().mean().item()),
                "gamma_std": float(affine_s67.gamma[i].detach().std().item()),
                "gamma_min": float(affine_s67.gamma[i].detach().min().item()),
                "gamma_max": float(affine_s67.gamma[i].detach().max().item()),
                "beta_rms": float(affine_s67.beta[i].detach().square().mean().sqrt().item()),
            }
            for i, subj in enumerate(affine_s67.subject_names)
        },
        "oracle_ceilings_512": {
            "full_native_dino": oracle_sum,
            "pca256_projected": oracle_pca_sum,
            "pca256_projected_norm075": oracle_pca_norm_sum,
        },
        "oracle_512": oracle_sum,
        "train_mean_512": mean_sum,
        "per_subject": per_subject_reports,
        "macro_summaries": macro_summaries,
    }
    write_json(args.output_dir / "stage6_7_report.json", report)
    print(f"[S6.7] COMPLETE ({report['elapsed_s']}s) | best_epoch={best_epoch} macro_sel256={best_score:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
