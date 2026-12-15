#!/usr/bin/env python3
"""Stage 6.4 — Directional Native DINO Reconstruction (One Training Run: R2).

Base commit: 91b8b4d (Stage 6.3).
Reuses frozen Stage 6.1 Run A0 LP-LoRA UBM backbone, Stage 6.2 R1 initialization,
existing ReconstructionFirstReadout architecture, native RAE target bank,
RecoveryRAE("large").decode_raw(), and Stage 6.3 fixed 512-image cohort & evaluators.

Key changes over Stage 6.2:
  1. Differentiable per-image component RMS normalization (`normalize_native_delta`)
     anchored at 0.75 * median(train_fit unique target component RMS), saved as
     checkpoint buffers (`ref_g`, `ref_s`). For averaged trials, raw deltas are
     averaged BEFORE normalization.
  2. NMSE removed from training objective (retained strictly as diagnostic):
     - Epochs 1-4: L_latent = Lg + Ls + Lc (with UniqueStimulusBatchSampler).
     - Epochs 5-8: full train_fit latent training followed by decoder-supervised
       training (L = Lg + Ls + 2 * Li) on 512 unique train images/epoch through
       frozen RecoveryRAE("large").decode_raw() (microbatch 1, grad accum 4).
  3. Checkpoint selection from epochs 5-8 on 128 deterministic dev_select images
     by mean(ConvNeXt_2way + 0.25 * edge_4x4_residual_cos) across first-trial
     and averaged regimes (earliest epoch wins ties).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
from safetensors.numpy import load_file as load_safetensors_np
from safetensors.torch import save_file as save_safetensors_pt
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_stage6_2_native_rae as s62
import run_stage6_3_amplitude_recovery as s63
import train_stage3f_recovery as f3
from mindseye.cache import atomic_path, digest, sha256_file, write_json
from mindseye.datasets.recordings import RecordingManifest
from mindseye.generation.recovery_rae import RELEASES
from mindseye.inference.retrieval import metrics as retrieval_metrics_from_ranks
from mindseye.inference.retrieval import pairwise_two_way, ranks as retrieval_ranks, unit_rows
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
from mindseye.stage5_ubm import UniqueStimulusBatchSampler
from mindseye.stage6_1_dino import partition_development_images_disjoint
from mindseye.stage6_2_rae import (
    STAGE6_2_EXPECTED_A0_CKPT_SHA256,
    BoundNativeRAETargetBank,
    aggregate_per_unique_image,
    apply_scalar_amplitude_gains,
    assert_all_frozen,
    decode_raw_with_stats,
    derange_by_image_id,
    deterministic_seed,
    effective_rank_from_vectors,
    evaluate_stage6_4_promotion_gate,
    load_bound_ubm_tokens,
    model_state_dict_sha256,
    paired_image_bootstrap_ci,
    sample_train_matched_random_tokens,
    stage6_4_selection_score,
    verify_disjoint_content_hashes,
    verify_official_test_exclusion,
)
from mindseye.stage6_protocol import verify_tensor_cache_sha256


EXPECTED_STAGE6_2_R1_CKPT_SHA256 = (
    "37d11dd1d8ec4a5920887a53b701ed8df6b9e8de40c25bd1c3b5925b3212c10e"
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 6.4 — Directional Native DINO Reconstruction (R2)")
    p.add_argument(
        "--neuro-cache-json",
        type=Path,
        default=Path("/workspace/things-eeg2/stage5-neuro-cache/sub-01_ses-04_task-train_run-05_s0_d0.5.json"),
    )
    p.add_argument("--manifest", type=Path, default=Path("/workspace/things-eeg2/dev.jsonl"))
    p.add_argument("--things-root", type=Path, default=None)
    p.add_argument(
        "--a0-artifact-dir",
        type=Path,
        default=Path("/workspace/things-eeg2/stage6_1_recovery/run_a0_incumbent_loss"),
    )
    p.add_argument(
        "--stage6-2-dir",
        type=Path,
        default=Path("/workspace/things-eeg2/stage6_2_native_rae"),
    )
    p.add_argument(
        "--stage6-3-report",
        type=Path,
        default=ROOT / "docs/assets/stage6_3/stage6_3_report.json",
    )
    p.add_argument(
        "--token-cache-dir",
        type=Path,
        default=Path("/tmp/stage6_3_cache/ubm_tokens"),
    )
    p.add_argument(
        "--rae-cache-dir",
        type=Path,
        default=Path("/tmp/stage6_4_cache/rae_targets"),
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/workspace/things-eeg2/stage6_4_directional_dino"),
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
    p.add_argument("--train-seed", type=int, default=33)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--decoder-start-epoch", type=int, default=5)
    p.add_argument("--decoder-images-per-epoch", type=int, default=512)
    p.add_argument("--decoder-grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--infonce-temp", type=float, default=0.07)
    p.add_argument("--norm-scale", type=float, default=0.75)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--decode-batch-size", type=int, default=32)
    p.add_argument("--select-sample-count", type=int, default=128)
    p.add_argument("--extra-stage6-2-count", type=int, default=64)
    p.add_argument("--extra-stage6-3-count", type=int, default=436)
    p.add_argument("--bootstrap-draws", type=int, default=2000)
    return p.parse_args(argv)


def _save_r2_checkpoint(
    path: Path,
    model: ReconstructionFirstReadout,
    *,
    model_kwargs: Mapping[str, Any],
    epoch: int,
    selection_score: float,
    run_id: str,
) -> str:
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    meta = {
        "model": "ReconstructionFirstReadout",
        "release": RELEASES["large"][1],
        "model_kwargs": json.dumps(dict(model_kwargs), sort_keys=True),
        "has_ref_rms": "true",
        "stage": "6.4",
        "run_name": "r2_directional_dino",
        "run_id": str(run_id),
        "epoch": str(int(epoch)),
        "selection_score": f"{float(selection_score):.8f}",
        "ref_g": f"{float(model.ref_g.item()):.8f}",
        "ref_s": f"{float(model.ref_s.item()):.8f}",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(path) as tmp:
        save_safetensors_pt(state, str(tmp), metadata=meta)
    return sha256_file(path)


def _verify_gradient_flow_through_norm_and_frozen_decoder(
    *,
    model: ReconstructionFirstReadout,
    rae: Any,
    x_sample: torch.Tensor,
    y_sample: torch.Tensor,
    rgb_sample: torch.Tensor,
    norm_scale: float,
    device: torch.device,
) -> dict[str, Any]:
    """Verify nonzero finite gradients reach readout through normalize_native_delta & frozen RAE."""
    rae_sha_before = model_state_dict_sha256(rae.model)
    assert_all_frozen(rae.model, label="RecoveryRAE_large_pre_grad_check")

    was_training = model.training
    model.train()
    model.zero_grad(set_to_none=True)

    xb = x_sample[:1].to(device, dtype=torch.float32)
    yb = y_sample[:1].to(device, dtype=torch.float32)
    tb = rgb_sample[:1].to(device, dtype=torch.float32)

    pred_delta = model.predict_delta(xb)
    z_norm = normalize_native_delta(pred_delta, model.y_mean, model.ref_g, model.ref_s, scale=norm_scale)
    pred_rgb_raw = rae.decode_raw(z_norm)
    lg = centered_global_cosine_loss(pred_delta, yb, model.y_mean)
    ls = spatial_patch_cosine_loss(pred_delta, yb, model.y_mean)
    li = multiscale_rgb_l1_loss(pred_rgb_raw, tb)
    loss = lg + ls + 2.0 * li
    if not torch.isfinite(loss):
        raise RuntimeError(f"Nonfinite pre-training gradient check loss: {loss}")
    loss.backward()

    grad_norms: dict[str, float] = {}
    nonzero_params = 0
    total_params = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        total_params += 1
        if p.grad is None:
            raise RuntimeError(f"Missing gradient on readout parameter {name}")
        if not torch.isfinite(p.grad).all():
            raise RuntimeError(f"Nonfinite gradient on readout parameter {name}")
        gn = float(p.grad.norm().item())
        grad_norms[name] = gn
        if gn > 0.0:
            nonzero_params += 1

    # Also verify direct Li-only gradient flows purely through normalize_native_delta -> decode_raw
    model.zero_grad(set_to_none=True)
    pred_delta_2 = model.predict_delta(xb)
    z_norm_2 = normalize_native_delta(pred_delta_2, model.y_mean, model.ref_g, model.ref_s, scale=norm_scale)
    li_only = multiscale_rgb_l1_loss(rae.decode_raw(z_norm_2), tb)
    li_only.backward()
    li_total_grad_sq = 0.0
    for name, p in model.named_parameters():
        if p.requires_grad:
            if p.grad is None or not torch.isfinite(p.grad).all():
                raise RuntimeError(f"Missing/nonfinite Li-only gradient on {name}")
            li_total_grad_sq += float(p.grad.square().sum().item())
    li_grad_norm = math.sqrt(li_total_grad_sq)
    if li_grad_norm <= 0.0:
        raise RuntimeError("Zero gradient from decoded image loss Li through normalization & frozen RAE!")

    model.zero_grad(set_to_none=True)
    model.train(was_training)

    # Confirm zero grads & unchanged weights on frozen RAE
    for name, p in rae.model.named_parameters():
        if p.requires_grad or p.grad is not None:
            raise RuntimeError(f"Frozen RAE parameter {name} acquired grad/requires_grad!")
    rae_sha_after = model_state_dict_sha256(rae.model)
    if rae_sha_after != rae_sha_before:
        raise RuntimeError("Frozen RAE parameter SHA-256 changed during gradient verification!")

    return {
        "verified": True,
        "total_trainable_tensors": total_params,
        "nonzero_grad_tensors": nonzero_params,
        "combined_loss": float(loss.item()),
        "li_only_loss": float(li_only.item()),
        "li_only_total_grad_norm": float(li_grad_norm),
        "max_param_grad_norm": float(max(grad_norms.values())),
        "rae_state_sha256_unchanged": True,
    }


@torch.no_grad()
def _evaluate_latent_diagnostics(
    *,
    model: ReconstructionFirstReadout,
    x_tokens: torch.Tensor,
    y_bank: BoundNativeRAETargetBank,
    trial_image_ids: Sequence[str],
    norm_scale: float,
    infonce_temp: float,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    """Compute diagnostic Lg, Ls, Lc, and NMSE on raw & normalized predictions (eval mode)."""
    model.eval()
    y_idx = y_bank.indices_for(trial_image_ids)
    n = len(trial_image_ids)
    sums = {
        "lg": 0.0,
        "ls": 0.0,
        "lc": 0.0,
        "raw_global_nmse": 0.0,
        "raw_spatial_nmse": 0.0,
        "norm_global_nmse": 0.0,
        "norm_spatial_nmse": 0.0,
    }
    lc_weight = 0
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        xb = x_tokens[start:stop].to(device, dtype=torch.float32)
        yb = y_bank.gather_fp32(y_idx[start:stop], device=device)
        d = model.predict_delta(xb)
        z_norm = normalize_native_delta(d, model.y_mean, model.ref_g, model.ref_s, scale=norm_scale)
        d_norm = z_norm - model.y_mean

        lg = float(centered_global_cosine_loss(d, yb, model.y_mean).item())
        ls = float(spatial_patch_cosine_loss(d, yb, model.y_mean).item())
        _, raw_gn, raw_sn = model.regression(d, yb)
        _, nrm_gn, nrm_sn = model.regression(d_norm, yb)

        m = stop - start
        sums["lg"] += lg * m
        sums["ls"] += ls * m
        sums["raw_global_nmse"] += float(raw_gn.item()) * m
        sums["raw_spatial_nmse"] += float(raw_sn.item()) * m
        sums["norm_global_nmse"] += float(nrm_gn.item()) * m
        sums["norm_spatial_nmse"] += float(nrm_sn.item()) * m
        if m >= 2:
            lc = float(symmetric_global_infonce_loss(d, yb, model.y_mean, temperature=infonce_temp).item())
            sums["lc"] += lc * m
            lc_weight += m

    out = {k: v / max(n, 1) for k, v in sums.items()}
    out["lc"] = sums["lc"] / max(lc_weight, 1)
    out["l_latent"] = out["lg"] + out["ls"] + out["lc"]
    return out


@torch.no_grad()
def _evaluate_full_gallery_latent(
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
    """Consistent first_trial vs all_trial (or averaged) full-gallery native DINO latent evaluation."""
    model.eval()
    n = len(trial_image_ids)
    y_mean = model.y_mean.detach().float().cpu()
    var_g = model.var_global.detach().float().cpu()
    var_s = model.var_spatial.detach().float().cpu()

    pred_deltas = torch.empty((n, *y_mean.shape[1:]), dtype=torch.float32, device="cpu")
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        xb = x_tokens[start:stop].to(device, dtype=torch.float32)
        d = model.predict_delta(xb).float().cpu()
        if not torch.isfinite(d).all():
            raise ValueError(f"Nonfinite predicted delta in {regime_name}")
        pred_deltas[start:stop] = d

    if average_by_image:
        # Average raw deltas BEFORE normalization (preserving first-seen unique image order)
        by_img: dict[str, list[int]] = {}
        for pos, iid in enumerate(trial_image_ids):
            by_img.setdefault(str(iid), []).append(pos)
        eval_ids = list(by_img.keys())
        eval_deltas = torch.empty((len(eval_ids), *y_mean.shape[1:]), dtype=torch.float32, device="cpu")
        for out_i, iid in enumerate(eval_ids):
            eval_deltas[out_i] = pred_deltas[by_img[iid]].mean(dim=0)
    else:
        eval_deltas, eval_ids = pred_deltas, list(trial_image_ids)

    if apply_normalization:
        eval_z = normalize_native_delta(
            eval_deltas,
            y_mean,
            float(model.ref_g.item()),
            float(model.ref_s.item()),
            scale=norm_scale,
        )
        eval_deltas = eval_z - y_mean

    ordered_unique_ids: list[str] = []
    seen_u: dict[str, int] = {}
    first_trial_positions: list[int] = []
    for pos, iid in enumerate(eval_ids):
        if iid not in seen_u:
            seen_u[iid] = len(ordered_unique_ids)
            ordered_unique_ids.append(iid)
            first_trial_positions.append(pos)
    all_u_idx = np.asarray([seen_u[iid] for iid in eval_ids], dtype=np.int64)
    first_pos_arr = np.asarray(first_trial_positions, dtype=np.int64)

    targ_unique = np.zeros((len(ordered_unique_ids), int(y_mean.shape[1])), dtype=np.float32)
    y_u_idx = y_bank.indices_for(ordered_unique_ids)
    for start in range(0, len(ordered_unique_ids), 64):
        stop = min(start + 64, len(ordered_unique_ids))
        yu = y_bank.gather_fp32(y_u_idx[start:stop], device="cpu")
        gt, _ = decompose(yu - y_mean)
        targ_unique[start:stop] = gt.flatten(1).numpy()
    targ_unit = unit_rows(targ_unique)

    per_trial = {
        k: np.empty(len(eval_ids), dtype=np.float64)
        for k in (
            "global_nmse",
            "spatial_nmse",
            "global_centered_cos",
            "residual_patch_cos",
            "residual_patch_cos_4x4",
            "residual_localization_2way",
            "pred_residual_rms",
            "target_spatial_rms",
            "residual_rms_ratio",
        )
    }
    pred_mat = np.zeros((len(eval_ids), int(y_mean.shape[1])), dtype=np.float32)
    eval_y_idx = y_bank.indices_for(eval_ids)

    for start in range(0, len(eval_ids), 64):
        stop = min(start + 64, len(eval_ids))
        d = eval_deltas[start:stop]
        yu = y_bank.gather_fp32(eval_y_idx[start:stop], device="cpu")
        gp, sp = decompose(d)
        gt, st = decompose(yu - y_mean)

        gn = ((gp - gt).square() / var_g).mean(dim=(1, 2, 3)).numpy()
        sn = ((sp - st).square() / var_s).mean(dim=(1, 2, 3)).numpy()
        g_cos = torch.nn.functional.cosine_similarity(gp.flatten(1), gt.flatten(1), dim=1, eps=1e-8).numpy()
        p_cos = torch.nn.functional.cosine_similarity(sp, st, dim=1, eps=1e-8).mean(dim=(1, 2)).numpy()
        sp4 = torch.nn.functional.avg_pool2d(sp, 4, 4)
        st4 = torch.nn.functional.avg_pool2d(st, 4, 4)
        p_cos4 = torch.nn.functional.cosine_similarity(sp4, st4, dim=1, eps=1e-8).mean(dim=(1, 2)).numpy()

        sp_u = torch.nn.functional.normalize(sp.flatten(2), dim=1, eps=1e-8)
        st_u = torch.nn.functional.normalize(st.flatten(2), dim=1, eps=1e-8)
        sim = torch.bmm(sp_u.transpose(1, 2), st_u)
        diag = sim.diagonal(dim1=1, dim2=2)
        n_pos = sim.shape[1]
        eye = torch.eye(n_pos, dtype=torch.bool).unsqueeze(0)
        wins = (diag.unsqueeze(2) > sim).float() + 0.5 * (diag.unsqueeze(2) == sim).float()
        loc_2way = wins.masked_fill(eye, 0.0).sum(dim=(1, 2)).div(n_pos * (n_pos - 1)).numpy()

        pr = rms(sp).reshape(-1).numpy()
        tr = rms(st).reshape(-1).numpy()
        ratio = pr / np.maximum(tr, 1e-8)

        per_trial["global_nmse"][start:stop] = gn
        per_trial["spatial_nmse"][start:stop] = sn
        per_trial["global_centered_cos"][start:stop] = g_cos
        per_trial["residual_patch_cos"][start:stop] = p_cos
        per_trial["residual_patch_cos_4x4"][start:stop] = p_cos4
        per_trial["residual_localization_2way"][start:stop] = loc_2way
        per_trial["pred_residual_rms"][start:stop] = pr
        per_trial["target_spatial_rms"][start:stop] = tr
        per_trial["residual_rms_ratio"][start:stop] = ratio
        pred_mat[start:stop] = gp.flatten(1).numpy()

    def _summarize(indices: np.ndarray, p_vecs: np.ndarray, query_u_idx: np.ndarray, compute_2way: bool):
        summary = {k: float(per_trial[k][indices].mean()) for k in per_trial}
        er = effective_rank_from_vectors(p_vecs)
        summary["global_effective_rank"] = er["entropy_effective_rank"]
        summary["global_participation_ratio"] = er["participation_ratio"]
        r, _ = retrieval_ranks(p_vecs, targ_unit, query_u_idx)
        ret = retrieval_metrics_from_ranks(r)
        ret_block = {
            "n_gallery": len(ordered_unique_ids),
            "n_queries": len(indices),
            "top1": float(ret["top1"]),
            "top5": float(ret["top5"]),
            "top10": float(ret["top10"]),
            "mrr": float(ret["mrr"]),
            "median_rank": float(np.median(r)),
        }
        if compute_2way:
            ret_block["pairwise_2way"] = float(pairwise_two_way(p_vecs, targ_unique))
        summary["exact_image_retrieval"] = ret_block
        return summary

    if average_by_image:
        avg_summary = _summarize(
            np.arange(len(eval_ids), dtype=np.int64),
            pred_mat,
            np.arange(len(ordered_unique_ids), dtype=np.int64),
            compute_2way=True,
        )
        return {
            "regime": regime_name,
            "average_by_image": True,
            "apply_normalization": bool(apply_normalization),
            "n_trials": int(n),
            "n_unique_images": int(len(ordered_unique_ids)),
            "averaged": avg_summary,
        }

    first_summary = _summarize(
        first_pos_arr,
        pred_mat[first_pos_arr],
        np.arange(len(ordered_unique_ids), dtype=np.int64),
        compute_2way=True,
    )
    all_summary = _summarize(
        np.arange(len(eval_ids), dtype=np.int64),
        pred_mat,
        all_u_idx,
        compute_2way=False,
    )
    return {
        "regime": regime_name,
        "average_by_image": False,
        "apply_normalization": bool(apply_normalization),
        "n_trials": int(n),
        "n_unique_images": int(len(ordered_unique_ids)),
        "first_trial": first_summary,
        "all_trial": all_summary,
    }


def _evaluate_dev_select_128(
    *,
    model: ReconstructionFirstReadout,
    rae: Any,
    x_dev_select: torch.Tensor,
    dev_select_trial_ids: Sequence[str],
    dev_select_128_ids: Sequence[str],
    sel_target_rgb: torch.Tensor,
    mean_rgb: torch.Tensor,
    sel_conv_t: np.ndarray,
    sel_conv_t_unit: np.ndarray,
    norm_scale: float,
    batch_size: int,
    decode_batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    """Decode & score 128 dev_select images in both first_trial and averaged regimes."""
    y_mean_cpu = model.y_mean.detach().float().cpu()
    ref_g = float(model.ref_g.item())
    ref_s = float(model.ref_s.item())

    out: dict[str, Any] = {}
    for reg_key in ("first_trial", "averaged"):
        # _predict_subset_deltas averages raw deltas BEFORE normalization in averaged mode!
        d_raw, stats = s63._predict_subset_deltas(
            model=model,
            x_tokens=x_dev_select,
            trial_image_ids=dev_select_trial_ids,
            target_image_ids=dev_select_128_ids,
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
            label=f"dev_select_128_{reg_key}",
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

    sel = stage6_4_selection_score(
        convnext_2way_first=out["first_trial"]["metrics"]["convnext_pairwise_2way"],
        edge_4x4_res_first=out["first_trial"]["metrics"]["edge_4x4_residual_cos"],
        convnext_2way_avg=out["averaged"]["metrics"]["convnext_pairwise_2way"],
        edge_4x4_res_avg=out["averaged"]["metrics"]["edge_4x4_residual_cos"],
    )
    out.update(sel)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.perf_counter()
    s62._enforce_fp32_no_tf32()
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.rae_cache_dir.mkdir(parents=True, exist_ok=True)
    r2_dir = args.output_dir / "r2_directional_dino"
    r2_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[S6.4] Starting Stage 6.4 Directional Native DINO Reconstruction (R2) on device={device} | "
        f"TF32_matmul={torch.backends.cuda.matmul.allow_tf32} "
        f"TF32_cudnn={torch.backends.cudnn.allow_tf32}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 1. Integrity: Neuro Cache, Authoritative Official-Test Exclusion & Splits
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
        f"[S6.4:Integrity] Official test exclusion verified: "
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

    # Hash all 14,415 unique stimulus JPEGs and verify zero ID/content overlap across splits
    print(f"[S6.4:Integrity] Hashing {len(dev_all_ids)} unique stimulus source images...", flush=True)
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
        f"[S6.4:Integrity] Zero ID & JPEG content overlap verified: {overlap_report['unique_image_counts']}",
        flush=True,
    )

    # Deterministic cohorts:
    #   - 128 dev_select images for epoch 5-8 selection
    #   - Fixed Stage 6.3 512-image validation cohort (12 historical + 64 S6.2 + 436 S6.3)
    dev_select_unique_sorted = sorted(splits["dev_select_image_ids"])
    rng_sel = np.random.default_rng(deterministic_seed("stage6_4_dev_select_128", base_seed=int(args.split_seed)))
    sel_pick = sorted(
        rng_sel.choice(len(dev_select_unique_sorted), size=int(args.select_sample_count), replace=False).tolist()
    )
    dev_select_128_ids = [dev_select_unique_sorted[i] for i in sel_pick]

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

    # Load frozen Stage 6.3 selected gains for exact R1-Amp comparison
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
    print(f"[S6.4:Cohorts] dev_select_128=128, verify_512=512 | Stage 6.3 R1-Amp gains={s63_gains}", flush=True)

    # ------------------------------------------------------------------
    # 2. Load Frozen Stage 6.2 R1 Checkpoint & Bound FP16 A0 UBM Tokens
    # ------------------------------------------------------------------
    r1_dir = args.stage6_2_dir / "r1_a0_lplora"
    r1_ckpt_path = r1_dir / "best.safetensors"
    r1_receipt = json.loads((r1_dir / "complete.json").read_text())
    r1_ckpt_sha = sha256_file(r1_ckpt_path)
    if r1_ckpt_sha != r1_receipt.get("checkpoint_sha256"):
        raise ValueError(f"R1 checkpoint SHA mismatch vs complete.json: {r1_ckpt_sha}")
    if args.expected_r1_ckpt_sha256 and r1_ckpt_sha != args.expected_r1_ckpt_sha256:
        raise ValueError(f"R1 checkpoint SHA mismatch: {r1_ckpt_sha}")
    if r1_receipt["run_binding"]["backbone_checkpoint_sha256"] != args.expected_a0_sha256:
        raise ValueError("R1 backbone checkpoint SHA does not match Stage 6.1 Run A0")
    model_kwargs = dict(r1_receipt["run_binding"]["model_kwargs"])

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
                "train_fit": len(fit_idx),
                "dev_select": len(sel_idx),
                "dev_calib": len(cal_idx),
                "val_holdout": len(val_h_ids),
                "val_multirep": len(val_m_ids),
            },
        )
        tokens_source = "cached_disk"
    else:
        print(f"[S6.4:Tokens] Extracting bound FP16 A0 UBM tokens to {args.token_cache_dir}...", flush=True)
        args.token_cache_dir.mkdir(parents=True, exist_ok=True)
        neuro_st = load_safetensors_np(str(neuro_st_path))
        train_x = torch.from_numpy(neuro_st["train_x"])
        x_by_split = {
            "train_fit": train_x[fit_idx],
            "dev_select": train_x[sel_idx],
            "dev_calib": train_x[cal_idx],
            "val_holdout": torch.from_numpy(neuro_st["val_holdout_x"]),
            "val_multirep": torch.from_numpy(neuro_st["val_multirep_x"]),
        }
        pos_single = torch.from_numpy(neuro_st["channel_positions_mni_m"]).float()

        def _row_sample_id(r: Mapping[str, Any]) -> str:
            if r.get("sample_id"):
                return str(r["sample_id"])
            rec = r.get("recording_id", [])
            rec_s = "/".join(str(x) for x in rec) if isinstance(rec, (list, tuple)) else str(rec)
            return f"{rec_s}@{r.get('start_sample', '')}:{r.get('onset_sample', '')}"

        split_trial_identities = {
            "train_fit": [(_row_sample_id(train_rows[i]), str(train_rows[i]["image_id"])) for i in fit_idx],
            "dev_select": [(_row_sample_id(train_rows[i]), str(train_rows[i]["image_id"])) for i in sel_idx],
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
        tokens_r1, tok_meta = s62._extract_or_load_ubm_tokens(
            backbone_name="r1",
            a0_artifact_dir=args.a0_artifact_dir,
            expected_a0_sha256=args.expected_a0_sha256,
            x_by_split=x_by_split,
            pos_single=pos_single,
            split_trial_identities=split_trial_identities,
            neuro_cache_sha256=neuro_sha,
            preprocessing_digest=digest(prep_meta),
            channel_names=[str(c) for c in neuro["channels"]],
            token_cache_dir=args.token_cache_dir,
            device=device,
            batch_size=64,
        )
        r1_tokens_sha = str(tok_meta["tokens_sha256"])
        del neuro_st, train_x, x_by_split
        tokens_source = "extracted_from_verified_a0_lplora"
    print(f"[S6.4:Tokens] Loaded bound R1 UBM tokens ({tokens_source}) sha={r1_tokens_sha[:16]}", flush=True)

    # ------------------------------------------------------------------
    # 3. Load Frozen RecoveryRAE("large") & Native RAE Target Bank (14,415 images)
    # ------------------------------------------------------------------
    rae = f3._decoder(str(device))
    rae.load()
    rae.model.requires_grad_(False).eval()
    assert_all_frozen(rae.model, label="RecoveryRAE_large")
    rae_state_sha_init = model_state_dict_sha256(rae.model)
    print(
        f"[S6.4:RAE] Loaded pinned RecoveryRAE('large') rev={rae.revision} "
        f"weights_sha={rae.weights_sha256[:16]} state_sha={rae_state_sha_init[:16]}",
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
    rae_state_sha_post_extract = model_state_dict_sha256(rae.model)
    if rae_state_sha_post_extract != rae_state_sha_init:
        raise RuntimeError("Frozen RecoveryRAE weights changed during target extraction!")

    # ------------------------------------------------------------------
    # 4. Initialize R2 from Stage 6.2 R1 & Fit Median Reference RMS (ref_g, ref_s)
    # ------------------------------------------------------------------
    model_r1 = f3.load_readout(r1_ckpt_path, device=device)
    model_r1.requires_grad_(False).eval()
    r1_state_sha = model_state_dict_sha256(model_r1)

    model_r2 = f3.load_readout(r1_ckpt_path, device=device)
    model_r2.requires_grad_(True)

    # Compute ref_g, ref_s as median per-image component RMS over unique train_fit targets
    train_fit_unique_ids = sorted(splits["train_fit_image_ids"])
    train_fit_unique_y_idx = y_bank.indices_for(train_fit_unique_ids)
    train_fit_unique_y = y_bank.grids.index_select(0, train_fit_unique_y_idx)
    ref_g, ref_s = compute_reference_rms(train_fit_unique_y, model_r2.y_mean, batch_size=64)
    del train_fit_unique_y
    model_r2.set_reference_rms(ref_g, ref_s)
    r2_init_state_sha = model_state_dict_sha256(model_r2)
    print(
        f"[S6.4:Norm] Computed train_fit unique median RMS (U={len(train_fit_unique_ids)}): "
        f"ref_g={ref_g:.6f}, ref_s={ref_s:.6f} | target_norm_scale={args.norm_scale:.2f} "
        f"(0.75*ref_g={args.norm_scale * ref_g:.6f}, 0.75*ref_s={args.norm_scale * ref_s:.6f})",
        flush=True,
    )

    # Pre-decode train_mean once & preload dev_select_128 targets + ConvNeXt embeddings
    y_mean_cpu = model_r2.y_mean.detach().float().cpu().clone()
    mean_rgb, mean_raw_stats = decode_raw_with_stats(
        rae, y_mean_cpu, batch_size=1, device=device, reject_nonfinite=True, label="train_mean"
    )
    assert mean_rgb is not None
    sel_target_rgb, sel_conv_t, sel_conv_t_unit = s63._load_target_rgb_and_convnext(
        dev_select_128_ids, image_map, device
    )

    # Pre-training gradient-flow & frozen-RAE verification
    first_fit_y = y_bank.gather_fp32(y_bank.indices_for([train_fit_trial_ids[0]]), device="cpu")
    _, first_fit_rgb = s62._load_image_rgb_256(image_map[train_fit_trial_ids[0]])
    grad_check = _verify_gradient_flow_through_norm_and_frozen_decoder(
        model=model_r2,
        rae=rae,
        x_sample=tokens_r1["train_fit"][:1],
        y_sample=first_fit_y,
        rgb_sample=first_fit_rgb.unsqueeze(0),
        norm_scale=float(args.norm_scale),
        device=device,
    )
    print(
        f"[S6.4:GradCheck] PASSED nonzero finite grads through normalize_native_delta & frozen RAE: "
        f"nonzero={grad_check['nonzero_grad_tensors']}/{grad_check['total_trainable_tensors']} "
        f"li_only_grad_norm={grad_check['li_only_total_grad_norm']:.6f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 5. Train R2 (8 Epochs: Epochs 1-4 Latent, Epochs 5-8 Latent + Decoder-Supervised)
    # ------------------------------------------------------------------
    run_binding = {
        "stage": "6.4",
        "run_name": "r2_directional_dino",
        "init_r1_ckpt_sha256": r1_ckpt_sha,
        "backbone_a0_sha256": args.expected_a0_sha256,
        "rae_state_sha256": rae_state_sha_init,
        "rae_bank_binding_digest": y_bank.binding_digest(),
        "tokens_sha256": r1_tokens_sha,
        "model_kwargs": model_kwargs,
        "ref_g": ref_g,
        "ref_s": ref_s,
        "norm_scale": float(args.norm_scale),
        "train_cfg": {
            "seed": int(args.train_seed),
            "epochs": int(args.epochs),
            "decoder_start_epoch": int(args.decoder_start_epoch),
            "decoder_images_per_epoch": int(args.decoder_images_per_epoch),
            "decoder_grad_accum": int(args.decoder_grad_accum),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "grad_clip": float(args.grad_clip),
            "infonce_temp": float(args.infonce_temp),
            "batch_size": int(args.batch_size),
            "cosine_min_ratio": 0.05,
        },
    }
    run_id = digest(run_binding)

    torch.manual_seed(int(args.train_seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(args.train_seed))

    optimizer = torch.optim.AdamW(
        model_r2.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(args.epochs),
        eta_min=0.05 * float(args.lr),
    )

    sampler = UniqueStimulusBatchSampler(
        train_fit_trial_ids,
        batch_size=int(args.batch_size),
        drop_last=True,
        seed=int(args.train_seed),
    )
    train_fit_y_idx = y_bank.indices_for(train_fit_trial_ids)

    # Map each unique train_fit image -> its trial indices for deterministic 512-image decoder sampling
    fit_img_to_trials: dict[str, list[int]] = {}
    for pos, iid in enumerate(train_fit_trial_ids):
        fit_img_to_trials.setdefault(iid, []).append(pos)

    history: list[dict[str, Any]] = []
    best_epoch = -1
    best_selection_score = -float("inf")
    best_ckpt_path = r2_dir / "best.safetensors"
    best_ckpt_sha = ""
    total_latent_steps = 0
    total_decoder_steps = 0
    peak_vram_mb = 0.0

    # Evaluate R1 baseline on dev_select_128 for curve reference (epoch 0)
    r1_sel_ref = _evaluate_dev_select_128(
        model=model_r2,
        rae=rae,
        x_dev_select=tokens_r1["dev_select"],
        dev_select_trial_ids=dev_select_trial_ids,
        dev_select_128_ids=dev_select_128_ids,
        sel_target_rgb=sel_target_rgb,
        mean_rgb=mean_rgb,
        sel_conv_t=sel_conv_t,
        sel_conv_t_unit=sel_conv_t_unit,
        norm_scale=float(args.norm_scale),
        batch_size=int(args.batch_size),
        decode_batch_size=int(args.decode_batch_size),
        device=device,
    )
    print(
        f"[S6.4:Ep 00 init(R1+norm)] sel_score={r1_sel_ref['selection_score']:.4f} "
        f"| 1tr: conv2w={r1_sel_ref['first_trial']['metrics']['convnext_pairwise_2way']:.4f} "
        f"edge4={r1_sel_ref['first_trial']['metrics']['edge_4x4_residual_cos']:+.4f} "
        f"| avg: conv2w={r1_sel_ref['averaged']['metrics']['convnext_pairwise_2way']:.4f} "
        f"edge4={r1_sel_ref['averaged']['metrics']['edge_4x4_residual_cos']:+.4f}",
        flush=True,
    )

    for ep in range(1, int(args.epochs) + 1):
        ep_t0 = time.perf_counter()
        lr_now = float(optimizer.param_groups[0]["lr"])
        model_r2.train()
        rae.model.eval()

        # Phase A: Full train_fit latent training (L_latent = Lg + Ls + Lc)
        sampler.set_epoch(ep - 1)
        lat_sums = {"loss": 0.0, "lg": 0.0, "ls": 0.0, "lc": 0.0}
        lat_batches = 0
        dup_batches = 0
        for batch_idx in sampler:
            b_ids = [train_fit_trial_ids[j] for j in batch_idx]
            if len(set(b_ids)) != len(b_ids):
                dup_batches += 1
                raise RuntimeError("UniqueStimulusBatchSampler emitted duplicate stimulus in batch!")
            idx_t = torch.tensor(batch_idx, dtype=torch.long)
            xb = tokens_r1["train_fit"][idx_t].to(device, dtype=torch.float32)
            yb = y_bank.gather_fp32(train_fit_y_idx[idx_t], device=device)

            optimizer.zero_grad(set_to_none=True)
            pred_delta = model_r2.predict_delta(xb)
            lg = centered_global_cosine_loss(pred_delta, yb, model_r2.y_mean)
            ls = spatial_patch_cosine_loss(pred_delta, yb, model_r2.y_mean)
            lc = symmetric_global_infonce_loss(
                pred_delta, yb, model_r2.y_mean, temperature=float(args.infonce_temp)
            )
            loss = lg + ls + lc
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite latent loss at epoch {ep}, batch {lat_batches}: {loss}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_r2.parameters(), float(args.grad_clip))
            optimizer.step()

            lat_sums["loss"] += float(loss.item())
            lat_sums["lg"] += float(lg.item())
            lat_sums["ls"] += float(ls.item())
            lat_sums["lc"] += float(lc.item())
            lat_batches += 1
            total_latent_steps += 1

        lat_metrics = {k: v / max(lat_batches, 1) for k, v in lat_sums.items()}
        lat_metrics["n_batches"] = lat_batches
        lat_metrics["duplicate_batches"] = dup_batches

        # Phase B (Epochs 5-8): Decoder-supervised training on 512 unique train images
        dec_metrics: dict[str, Any] | None = None
        if ep >= int(args.decoder_start_epoch):
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            rng_ep = np.random.default_rng(
                deterministic_seed("stage6_4_dec_sup_epoch", ep, base_seed=int(args.train_seed))
            )
            n_dec = int(args.decoder_images_per_epoch)
            pick_u = rng_ep.choice(len(train_fit_unique_ids), size=n_dec, replace=False).tolist()
            dec_trial_positions: list[int] = []
            dec_image_ids: list[str] = []
            for u_i in pick_u:
                iid = train_fit_unique_ids[u_i]
                cand_trials = fit_img_to_trials[iid]
                chosen_t = cand_trials[int(rng_ep.integers(0, len(cand_trials)))]
                dec_trial_positions.append(chosen_t)
                dec_image_ids.append(iid)

            # Preload 512 RGB target tensors on CPU (~400 MB) for fast GPU microbatching
            dec_rgb_list = [s62._load_image_rgb_256(image_map[iid])[1] for iid in dec_image_ids]
            dec_rgb_all = torch.stack(dec_rgb_list, dim=0)
            del dec_rgb_list

            accum = int(args.decoder_grad_accum)
            dec_sums = {"loss": 0.0, "lg": 0.0, "ls": 0.0, "li": 0.0}
            dec_steps = 0
            optimizer.zero_grad(set_to_none=True)
            model_r2.train()
            rae.model.eval()

            for step_i in range(n_dec):
                t_pos = dec_trial_positions[step_i]
                xb = tokens_r1["train_fit"][t_pos : t_pos + 1].to(device, dtype=torch.float32)
                yb = y_bank.gather_fp32(train_fit_y_idx[t_pos : t_pos + 1], device=device)
                tb = dec_rgb_all[step_i : step_i + 1].to(device, dtype=torch.float32)

                pred_delta = model_r2.predict_delta(xb)
                z_norm = normalize_native_delta(
                    pred_delta, model_r2.y_mean, model_r2.ref_g, model_r2.ref_s, scale=float(args.norm_scale)
                )
                pred_rgb_raw = rae.decode_raw(z_norm)

                lg = centered_global_cosine_loss(pred_delta, yb, model_r2.y_mean)
                ls = spatial_patch_cosine_loss(pred_delta, yb, model_r2.y_mean)
                li = multiscale_rgb_l1_loss(pred_rgb_raw, tb)
                loss = lg + ls + 2.0 * li
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite decoder-supervised loss at epoch {ep}, img {step_i}: {loss}")

                (loss / float(accum)).backward()

                dec_sums["loss"] += float(loss.item())
                dec_sums["lg"] += float(lg.item())
                dec_sums["ls"] += float(ls.item())
                dec_sums["li"] += float(li.item())

                if (step_i + 1) % accum == 0 or (step_i + 1) == n_dec:
                    torch.nn.utils.clip_grad_norm_(model_r2.parameters(), float(args.grad_clip))
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    dec_steps += 1
                    total_decoder_steps += 1

            del dec_rgb_all
            if device.type == "cuda":
                ep_peak_mb = float(torch.cuda.max_memory_allocated(device) / 1e6)
                peak_vram_mb = max(peak_vram_mb, ep_peak_mb)
            else:
                ep_peak_mb = 0.0
            dec_metrics = {k: v / max(n_dec, 1) for k, v in dec_sums.items()}
            dec_metrics["n_images"] = n_dec
            dec_metrics["n_optimizer_steps"] = dec_steps
            dec_metrics["peak_vram_mb"] = round(ep_peak_mb, 1)

        scheduler.step()

        # Diagnostic latent eval on dev_select every epoch
        dev_lat_diag = _evaluate_latent_diagnostics(
            model=model_r2,
            x_tokens=tokens_r1["dev_select"],
            y_bank=y_bank,
            trial_image_ids=dev_select_trial_ids,
            norm_scale=float(args.norm_scale),
            infonce_temp=float(args.infonce_temp),
            batch_size=int(args.batch_size),
            device=device,
        )

        # Selection evaluation on 128 dev_select images for epochs 5-8
        sel_block: dict[str, Any] | None = None
        is_best = False
        if ep >= int(args.decoder_start_epoch):
            sel_block = _evaluate_dev_select_128(
                model=model_r2,
                rae=rae,
                x_dev_select=tokens_r1["dev_select"],
                dev_select_trial_ids=dev_select_trial_ids,
                dev_select_128_ids=dev_select_128_ids,
                sel_target_rgb=sel_target_rgb,
                mean_rgb=mean_rgb,
                sel_conv_t=sel_conv_t,
                sel_conv_t_unit=sel_conv_t_unit,
                norm_scale=float(args.norm_scale),
                batch_size=int(args.batch_size),
                decode_batch_size=int(args.decode_batch_size),
                device=device,
            )
            sc = float(sel_block["selection_score"])
            if sc > best_selection_score:  # strictly greater -> earliest epoch wins ties
                best_selection_score = sc
                best_epoch = ep
                is_best = True
                best_ckpt_sha = _save_r2_checkpoint(
                    best_ckpt_path,
                    model_r2,
                    model_kwargs=model_kwargs,
                    epoch=ep,
                    selection_score=sc,
                    run_id=run_id,
                )

        ep_dt = time.perf_counter() - ep_t0
        ep_rec = {
            "epoch": ep,
            "lr": lr_now,
            "elapsed_s": round(ep_dt, 2),
            "train_latent": lat_metrics,
            "train_decoder": dec_metrics,
            "dev_select_latent_diag": dev_lat_diag,
            "dev_select_128": sel_block,
            "selected_as_best": is_best,
        }
        history.append(ep_rec)

        dec_str = ""
        if dec_metrics is not None and sel_block is not None:
            m1 = sel_block["first_trial"]["metrics"]
            ma = sel_block["averaged"]["metrics"]
            dec_str = (
                f" | dec_loss={dec_metrics['loss']:.4f}(Li={dec_metrics['li']:.4f},vram={dec_metrics['peak_vram_mb']:.0f}MB)"
                f" | sel128={sel_block['selection_score']:.4f} "
                f"[1tr:c2w={m1['convnext_pairwise_2way']:.4f},e4={m1['edge_4x4_residual_cos']:+.4f},rr={m1['pixel_residual_pearson_r']:+.4f}; "
                f"avg:c2w={ma['convnext_pairwise_2way']:.4f},e4={ma['edge_4x4_residual_cos']:+.4f},rr={ma['pixel_residual_pearson_r']:+.4f}]"
                f"{' *BEST*' if is_best else ''}"
            )
        print(
            f"[S6.4:Ep {ep:02d}/{args.epochs}] lr={lr_now:.6f} "
            f"| tr_lat={lat_metrics['loss']:.4f}(g={lat_metrics['lg']:.4f},s={lat_metrics['ls']:.4f},c={lat_metrics['lc']:.4f}) "
            f"| sel_lat={dev_lat_diag['l_latent']:.4f}(g={dev_lat_diag['lg']:.4f},s={dev_lat_diag['ls']:.4f},c={dev_lat_diag['lc']:.4f})"
            f"{dec_str} ({ep_dt:.1f}s)",
            flush=True,
        )

    assert best_epoch >= int(args.decoder_start_epoch) and best_ckpt_path.is_file()
    curve_path = r2_dir / "curve.json"
    write_json(curve_path, history)
    curve_sha = sha256_file(curve_path)

    # Verify frozen RAE remained untouched across all 8 epochs!
    rae_state_sha_post_train = model_state_dict_sha256(rae.model)
    if rae_state_sha_post_train != rae_state_sha_init:
        raise RuntimeError("Frozen RecoveryRAE weights mutated during Stage 6.4 training!")

    # ------------------------------------------------------------------
    # 6. Reload & Strictly Verify Selected R2 Checkpoint
    # ------------------------------------------------------------------
    del model_r2, optimizer, scheduler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    model_r2_best = f3.load_readout(best_ckpt_path, device=device)
    model_r2_best.requires_grad_(False).eval()
    assert_all_frozen(model_r2_best, label="Stage6_4_R2_Best")
    r2_best_state_sha_init = model_state_dict_sha256(model_r2_best)

    # Confirm ref_g, ref_s buffers survived serialization verbatim
    if not math.isclose(float(model_r2_best.ref_g.item()), ref_g, rel_tol=0.0, abs_tol=1e-7):
        raise RuntimeError(f"Reloaded ref_g mismatch: {model_r2_best.ref_g.item()} vs {ref_g}")
    if not math.isclose(float(model_r2_best.ref_s.item()), ref_s, rel_tol=0.0, abs_tol=1e-7):
        raise RuntimeError(f"Reloaded ref_s mismatch: {model_r2_best.ref_s.item()} vs {ref_s}")

    probe_x = tokens_r1["dev_select"][: min(8, len(tokens_r1["dev_select"]))]
    with torch.no_grad():
        p1 = model_r2_best.predict_delta(probe_x.to(device, dtype=torch.float32)).float().cpu()
        p2 = model_r2_best.predict_delta(probe_x.to(device, dtype=torch.float32)).float().cpu()
    if not torch.equal(p1, p2):
        raise RuntimeError("Reloaded R2 forward pass is nondeterministic!")
    probe_sha = f3._tensor_hash(p1)

    complete_receipt = {
        "stage": "6.4",
        "run_name": "r2_directional_dino",
        "run_id": run_id,
        "run_binding": run_binding,
        "best_epoch": best_epoch,
        "best_selection_score": best_selection_score,
        "checkpoint_file": str(best_ckpt_path),
        "checkpoint_sha256": best_ckpt_sha,
        "curve_sha256": curve_sha,
        "init_parameters_sha256": r2_init_state_sha,
        "best_state_sha256": r2_best_state_sha_init,
        "probe_output_sha256": probe_sha,
        "ref_g": float(model_r2_best.ref_g.item()),
        "ref_s": float(model_r2_best.ref_s.item()),
        "reload_verified": True,
        "total_latent_steps": total_latent_steps,
        "total_decoder_steps": total_decoder_steps,
        "peak_decoder_vram_mb": round(peak_vram_mb, 1),
    }
    write_json(r2_dir / "complete.json", complete_receipt)
    print(
        f"[S6.4:Reload] Verified R2 best epoch={best_epoch} score={best_selection_score:.4f} "
        f"ckpt={best_ckpt_sha[:16]} ref_g={ref_g:.5f} ref_s={ref_s:.5f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 7. Full-Gallery Native DINO Latent Evaluation (R2 Normalized + Raw, & R1 Reference)
    # ------------------------------------------------------------------
    full_gallery_latent = {
        "r2_norm": {
            "val_holdout": _evaluate_full_gallery_latent(
                regime_name="val_holdout",
                model=model_r2_best,
                x_tokens=tokens_r1["val_holdout"],
                trial_image_ids=val_h_ids,
                y_bank=y_bank,
                average_by_image=False,
                apply_normalization=True,
                norm_scale=float(args.norm_scale),
                batch_size=int(args.batch_size),
                device=device,
            ),
            "val_multirep": _evaluate_full_gallery_latent(
                regime_name="val_multirep",
                model=model_r2_best,
                x_tokens=tokens_r1["val_multirep"],
                trial_image_ids=val_m_ids,
                y_bank=y_bank,
                average_by_image=True,
                apply_normalization=True,
                norm_scale=float(args.norm_scale),
                batch_size=int(args.batch_size),
                device=device,
            ),
        },
        "r2_raw": {
            "val_holdout": _evaluate_full_gallery_latent(
                regime_name="val_holdout",
                model=model_r2_best,
                x_tokens=tokens_r1["val_holdout"],
                trial_image_ids=val_h_ids,
                y_bank=y_bank,
                average_by_image=False,
                apply_normalization=False,
                norm_scale=float(args.norm_scale),
                batch_size=int(args.batch_size),
                device=device,
            ),
            "val_multirep": _evaluate_full_gallery_latent(
                regime_name="val_multirep",
                model=model_r2_best,
                x_tokens=tokens_r1["val_multirep"],
                trial_image_ids=val_m_ids,
                y_bank=y_bank,
                average_by_image=True,
                apply_normalization=False,
                norm_scale=float(args.norm_scale),
                batch_size=int(args.batch_size),
                device=device,
            ),
        },
        "r1_raw": {
            "val_holdout": _evaluate_full_gallery_latent(
                regime_name="val_holdout",
                model=model_r1,
                x_tokens=tokens_r1["val_holdout"],
                trial_image_ids=val_h_ids,
                y_bank=y_bank,
                average_by_image=False,
                apply_normalization=False,
                norm_scale=float(args.norm_scale),
                batch_size=int(args.batch_size),
                device=device,
            ),
            "val_multirep": _evaluate_full_gallery_latent(
                regime_name="val_multirep",
                model=model_r1,
                x_tokens=tokens_r1["val_multirep"],
                trial_image_ids=val_m_ids,
                y_bank=y_bank,
                average_by_image=True,
                apply_normalization=False,
                norm_scale=float(args.norm_scale),
                batch_size=int(args.batch_size),
                device=device,
            ),
        },
    }
    print(
        f"[S6.4:Latent] R2 val_holdout(1tr) 2way={full_gallery_latent['r2_norm']['val_holdout']['first_trial']['exact_image_retrieval']['pairwise_2way']:.4f} "
        f"loc2w={full_gallery_latent['r2_norm']['val_holdout']['first_trial']['residual_localization_2way']:.4f} "
        f"| R2 val_multirep(avg) 2way={full_gallery_latent['r2_norm']['val_multirep']['averaged']['exact_image_retrieval']['pairwise_2way']:.4f} "
        f"loc2w={full_gallery_latent['r2_norm']['val_multirep']['averaged']['residual_localization_2way']:.4f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 8. Fixed 512-Image Decoded Evaluation (First-Trial & Averaged)
    # ------------------------------------------------------------------
    # Predict raw deltas on 512 cohort for R1 and R2, plus train-matched random UBM tokens for R2
    d_r1_1tr, r1_1tr_stats = s63._predict_subset_deltas(
        model=model_r1,
        x_tokens=tokens_r1["val_holdout"],
        trial_image_ids=val_h_ids,
        target_image_ids=verify_512_ids,
        mode="first_trial",
        batch_size=int(args.batch_size),
        device=device,
    )
    d_r1_avg, r1_avg_stats = s63._predict_subset_deltas(
        model=model_r1,
        x_tokens=tokens_r1["val_multirep"],
        trial_image_ids=val_m_ids,
        target_image_ids=verify_512_ids,
        mode="averaged",
        batch_size=int(args.batch_size),
        device=device,
    )
    d_r2_1tr, r2_1tr_stats = s63._predict_subset_deltas(
        model=model_r2_best,
        x_tokens=tokens_r1["val_holdout"],
        trial_image_ids=val_h_ids,
        target_image_ids=verify_512_ids,
        mode="first_trial",
        batch_size=int(args.batch_size),
        device=device,
    )
    d_r2_avg, r2_avg_stats = s63._predict_subset_deltas(
        model=model_r2_best,
        x_tokens=tokens_r1["val_multirep"],
        trial_image_ids=val_m_ids,
        target_image_ids=verify_512_ids,
        mode="averaged",
        batch_size=int(args.batch_size),
        device=device,
    )

    # Random UBM tokens matched to train_fit moments (for R2 random control, averaging BEFORE normalization)
    rand_x_1tr, rand_mom_1tr = sample_train_matched_random_tokens(
        tokens_r1["train_fit"],
        len(val_h_ids),
        seed=deterministic_seed("stage6_4_rand_1tr", base_seed=int(args.split_seed)),
    )
    d_r2_rand_1tr, _ = s63._predict_subset_deltas(
        model=model_r2_best,
        x_tokens=rand_x_1tr,
        trial_image_ids=val_h_ids,
        target_image_ids=verify_512_ids,
        mode="first_trial",
        batch_size=int(args.batch_size),
        device=device,
    )
    del rand_x_1tr

    rand_x_avg, rand_mom_avg = sample_train_matched_random_tokens(
        tokens_r1["train_fit"],
        len(val_m_ids),
        seed=deterministic_seed("stage6_4_rand_avg", base_seed=int(args.split_seed)),
    )
    d_r2_rand_avg, _ = s63._predict_subset_deltas(
        model=model_r2_best,
        x_tokens=rand_x_avg,
        trial_image_ids=val_m_ids,
        target_image_ids=verify_512_ids,
        mode="averaged",
        batch_size=int(args.batch_size),
        device=device,
    )
    del rand_x_avg

    r2_best_state_sha_after = model_state_dict_sha256(model_r2_best)
    if r2_best_state_sha_after != r2_best_state_sha_init:
        raise RuntimeError("Frozen R2 weights mutated during inference!")

    # Free UBM tokens & readouts before 512-image decoding
    del tokens_r1, model_r1, model_r2_best
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("[S6.4:Verify512] Loading 512 target images & ConvNeXt embeddings...", flush=True)
    ver_target_rgb, ver_conv_t, ver_conv_t_unit = s63._load_target_rgb_and_convnext(
        verify_512_ids, image_map, device
    )
    z_ver_true = y_bank.gather_fp32(y_bank.indices_for(verify_512_ids), device="cpu")
    g_ver_true, s_ver_true = decompose(z_ver_true - y_mean_cpu)
    targ_g_rms_512 = float(rms(g_ver_true).mean().item())
    targ_s_rms_512 = float(rms(s_ver_true).mean().item())
    del g_ver_true, s_ver_true

    # Decode oracle & train_mean once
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

    verify_modes = (
        "oracle",
        "train_mean",
        "r1_raw",
        "r1_amp",
        "r2_norm",
        "r2_shuffled_norm",
        "r2_random_norm",
        "r2_wrong_position_norm",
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
    idx_existing76 = list(range(len(existing_76_ids)))
    idx_extra436 = list(range(len(existing_76_ids), len(verify_512_ids)))
    cohort_12_set = set(cohort_12_ids)
    extra_64_set = set(extra_64_ids)
    grids_dir = args.output_dir / "grids"
    grids_dir.mkdir(parents=True, exist_ok=True)

    verification_reports: dict[str, dict[str, Any]] = {}
    promotion_gates: dict[str, dict[str, Any]] = {}

    for reg_key, d_r1_v, d_r2_v, d_r2_rand_v, r2_stats in (
        ("first_trial", d_r1_1tr, d_r2_1tr, d_r2_rand_1tr, r2_1tr_stats),
        ("averaged", d_r1_avg, d_r2_avg, d_r2_rand_avg, r2_avg_stats),
    ):
        gg_s63, gs_s63 = s63_gains[reg_key]
        print(
            f"[S6.4:Verify512:{reg_key}] Decoding n=512 images (R2 norm scale={args.norm_scale}, R1-Amp=({gg_s63:g},{gs_s63:g}))...",
            flush=True,
        )

        # Identically normalized controls for R2
        shuf_perm = derange_by_image_id(
            verify_512_ids,
            seed=deterministic_seed("stage6_4_ver_shuf", reg_key, base_seed=int(args.split_seed)),
        )
        d_r2_shuf = d_r2_v[torch.from_numpy(shuf_perm)]

        pos_perm = f3._position_order(
            256,
            seed=deterministic_seed("stage6_4_ver_pos", reg_key, base_seed=int(args.split_seed)) % (2**31 - 1),
        )
        g_r2, s_r2 = decompose(d_r2_v)
        d_r2_wpos = g_r2 + s_r2.flatten(2).index_select(2, pos_perm).reshape_as(s_r2)
        del g_r2, s_r2

        z_map = {
            "r1_raw": y_mean_cpu + d_r1_v,
            "r1_amp": y_mean_cpu + apply_scalar_amplitude_gains(d_r1_v, gg_s63, gs_s63),
            "r2_norm": normalize_native_delta(d_r2_v, y_mean_cpu, ref_g, ref_s, scale=float(args.norm_scale)),
            "r2_shuffled_norm": normalize_native_delta(d_r2_shuf, y_mean_cpu, ref_g, ref_s, scale=float(args.norm_scale)),
            "r2_random_norm": normalize_native_delta(d_r2_rand_v, y_mean_cpu, ref_g, ref_s, scale=float(args.norm_scale)),
            "r2_wrong_position_norm": normalize_native_delta(d_r2_wpos, y_mean_cpu, ref_g, ref_s, scale=float(args.norm_scale)),
        }

        summary_512: dict[str, dict[str, float]] = {"oracle": oracle_sum, "train_mean": mean_sum}
        per_img_512: dict[str, dict[str, np.ndarray]] = {"oracle": oracle_per_img, "train_mean": mean_per_img}
        decoder_raw_stats: dict[str, dict[str, Any]] = {"oracle": oracle_512_raw, "train_mean": mean_raw_stats}
        latent_rms_stats: dict[str, dict[str, float]] = {}
        hist12_decoded: dict[str, torch.Tensor] = {
            "original": ver_target_rgb[:12],
            "oracle": oracle_512_rgb[:12],
        }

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
            del rgb_m
            print(
                f"[S6.4:Verify512:{reg_key}] {m_name:23s} | pix_r={sum_m['pixel_pearson_r']:.4f} "
                f"res_r={sum_m['pixel_residual_pearson_r']:+.4f} ssim={sum_m['ssim']:.4f} "
                f"edge4={sum_m['edge_4x4_residual_cos']:+.4f} conv_cos={sum_m['convnext_cos']:.4f} "
                f"conv_2way={sum_m['convnext_pairwise_2way']:.4f} clip={raw_m['clipping_fraction']:.4f}",
                flush=True,
            )

        # Render historical 12-image 8-column comparison grid
        grid_cols = (
            ("original", "Original"),
            ("oracle", "Oracle (1.0)"),
            ("r1_raw", "R1 (S6.2)"),
            ("r1_amp", f"R1-Amp ({gg_s63:g},{gs_s63:g})"),
            ("r2_norm", "R2 (S6.4)"),
            ("r2_shuffled_norm", "R2-Shuf"),
            ("r2_random_norm", "R2-Rand"),
            ("r2_wrong_position_norm", "R2-WrongPos"),
        )
        s63._render_custom_grid(
            columns=grid_cols,
            decoded_rgb=hist12_decoded,
            row_indices=idx_hist12,
            row_labels=cohort_12_ids,
            out_png=grids_dir / f"cohort12_{reg_key}.png",
            out_jpg=grids_dir / f"cohort12_{reg_key}_preview.jpg",
            tile=160,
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

        # Paired 2,000-draw bootstrap 95% CIs (R2 vs every baseline/control)
        paired_cis: dict[str, dict[str, dict[str, float]]] = {}
        for comp_name, a_key, b_key in (
            ("r2_norm_minus_r1_raw", "r2_norm", "r1_raw"),
            ("r2_norm_minus_r1_amp", "r2_norm", "r1_amp"),
            ("r2_norm_minus_train_mean", "r2_norm", "train_mean"),
            ("r2_norm_minus_r2_shuffled_norm", "r2_norm", "r2_shuffled_norm"),
            ("r2_norm_minus_r2_random_norm", "r2_norm", "r2_random_norm"),
            ("r2_norm_minus_r2_wrong_position_norm", "r2_norm", "r2_wrong_position_norm"),
        ):
            paired_cis[comp_name] = {
                mk: paired_image_bootstrap_ci(
                    per_img_512[a_key][mk],
                    per_img_512[b_key][mk],
                    n_draws=int(args.bootstrap_draws),
                    seed=deterministic_seed("stage6_4_ci", reg_key, comp_name, mk, base_seed=int(args.split_seed)),
                )
                for mk in ci_metrics
            }

        chance_arr = np.full(len(verify_512_ids), 0.5, dtype=np.float64)
        conv2way_vs_chance = {
            m_key: paired_image_bootstrap_ci(
                per_img_512[m_key]["convnext_2way"],
                chance_arr,
                n_draws=int(args.bootstrap_draws),
                seed=deterministic_seed("stage6_4_chance", reg_key, m_key, base_seed=int(args.split_seed)),
            )
            for m_key in ("oracle", "r1_raw", "r1_amp", "r2_norm", "r2_shuffled_norm", "r2_random_norm", "r2_wrong_position_norm")
        }

        gate = evaluate_stage6_4_promotion_gate(
            ci_vs_r1_raw=paired_cis["r2_norm_minus_r1_raw"],
            ci_vs_mean=paired_cis["r2_norm_minus_train_mean"],
            ci_vs_shuffled=paired_cis["r2_norm_minus_r2_shuffled_norm"],
            ci_vs_random=paired_cis["r2_norm_minus_r2_random_norm"],
            ci_vs_wrong_pos=paired_cis["r2_norm_minus_r2_wrong_position_norm"],
            convnext_2way_ci_vs_chance=conv2way_vs_chance["r2_norm"],
            candidate_name=f"r2_norm_{reg_key}",
        )
        promotion_gates[reg_key] = gate
        print(
            f"[S6.4:Gate:{reg_key}] passed={gate['passed']} | failed={gate['failed_checks']}",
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
            "subset_stats": r2_stats,
            "latent_rms_stats": latent_rms_stats,
            "decoder_raw_stats": decoder_raw_stats,
            "summary_all_512": summary_512,
            "summary_existing_76": _subset_summary(idx_existing76),
            "summary_new_436": _subset_summary(idx_extra436),
            "summary_historical_12": _subset_summary(idx_hist12),
            "paired_bootstrap_ci": paired_cis,
            "convnext_2way_minus_chance_ci": conv2way_vs_chance,
        }

    # Final frozen RAE parameter hash verification
    rae_state_sha_end = model_state_dict_sha256(rae.model)
    if rae_state_sha_end != rae_state_sha_init:
        raise RuntimeError("Frozen RecoveryRAE weights mutated during Stage 6.4 evaluation!")

    # Promotion requires BOTH single-trial AND averaged regimes to pass!
    promote = bool(promotion_gates["first_trial"]["passed"] and promotion_gates["averaged"]["passed"])
    verdict = (
        "PROMOTE R2 (BOTH SINGLE-TRIAL AND AVERAGED PASSED ALL GATES) — STOP"
        if promote
        else "DO NOT PROMOTE R2 — STOP AND DO NOT AUTO-START ANOTHER EXPERIMENT"
    )

    report = {
        "stage": "6.4",
        "title": "Stage 6.4 — Directional Native DINO Reconstruction (R2)",
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "config": run_binding["train_cfg"],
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
            "init_r1_checkpoint_sha256": r1_ckpt_sha,
            "init_r1_state_sha256": r1_state_sha,
            "r1_backbone_a0_sha256": args.expected_a0_sha256,
            "r1_tokens_sha256": r1_tokens_sha,
            "r1_tokens_source": tokens_source,
            "r2_best_epoch": best_epoch,
            "r2_best_selection_score": best_selection_score,
            "r2_checkpoint_sha256": best_ckpt_sha,
            "r2_state_sha256_init": r2_best_state_sha_init,
            "r2_state_sha256_after": r2_best_state_sha_after,
            "r2_frozen_verified": (r2_best_state_sha_init == r2_best_state_sha_after),
            "rae_model_id": RELEASES["large"][0],
            "rae_revision": RELEASES["large"][1],
            "rae_weights_sha256": RELEASES["large"][3],
            "rae_state_sha256_init": rae_state_sha_init,
            "rae_state_sha256_post_extract": rae_state_sha_post_extract,
            "rae_state_sha256_post_train": rae_state_sha_post_train,
            "rae_state_sha256_end": rae_state_sha_end,
            "rae_frozen_verified": (
                rae_state_sha_init == rae_state_sha_post_extract == rae_state_sha_post_train == rae_state_sha_end
            ),
            "rae_target_bank_binding_digest": y_bank.binding_digest(),
            "rae_target_bank_unique_images": len(y_bank.image_ids),
            "pre_train_gradient_check": grad_check,
            "random_ubm_moments": {"first_trial": rand_mom_1tr, "averaged": rand_mom_avg},
        },
        "cohorts": {
            "dev_select_128_ids": dev_select_128_ids,
            "historical_12_ids": cohort_12_ids,
            "stage6_2_extra_64_ids": extra_64_ids,
            "stage6_3_extra_436_ids": extra_436_ids,
            "verify_512_count": len(verify_512_ids),
        },
        "epoch0_r1_norm_dev_select_128": r1_sel_ref,
        "training_curve": history,
        "full_gallery_latent": full_gallery_latent,
        "verification_512": verification_reports,
        "promotion_gates": promotion_gates,
        "promote": promote,
        "verdict": verdict,
    }
    write_json(args.output_dir / "stage6_4_report.json", report)
    print(f"[S6.4] COMPLETE in {report['elapsed_s']:.1f}s | VERDICT: {verdict}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
