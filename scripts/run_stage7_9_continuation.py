#!/usr/bin/env python3
"""Stage 7.9B + 7.9C — Controlled Continuation Training & Paired Development Evaluation.

Strictly preserves the Stage 7.6b-repair inference architecture and ZERO sealed access.
Parent checkpoint: Stage 7.6b-repair C2 epoch 4 (`selected_76b.pt`).

Runs (all sharing identical training data, seed, batch size, update count, calibration protocol,
and frozen DiT-DH-XL + Base RAE decoder):
  - `R0`     : Identical continuation control (exact Stage 7.6b-repair objective)
  - `R1`     : R0 + Spatial directional cosine loss (native zero-mean 4x4 spatial residual)
  - `R2`     : R1 + Differentiable assembled 16x16 latent angular loss (no decoder, no pixel loss)
  - `R2_dct` : Optional R1 + Capped inverse-variance 15-mode DCT frequency-balanced spatial loss
  - `R3_rep` : 7.9C Repetition-aware continuation from best of 7.9B using leak-free View-1/View-2
               paired sampler (`L_rep = 1 - cos(h_{i,r1}, h_{i,r2})`, preferring cross-session pairs)
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
from safetensors.torch import load_file as load_safetensors_pt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import run_stage7_05_feasibility as s705
import run_stage7_1_unified_base as s71
import run_stage7_3 as s73
import run_stage7_6 as s76
from run_stage7_7_conditioning_audit import (
    _across_seed_consistency,
    _collect_sealed_id_sets,
    _encode_rgb_to_dino_l12_global,
    _gallery_retrieval_and_hubness,
    _json_safe,
    _render_contact_grid,
)
from run_stage7_9a_diagnostics import _encode_clip_vith_images, _encode_clip_vith_texts, _strip_per_stim
from mindseye.generation.recovery_rae import RecoveryRAE
from mindseye.stage5_ubm import ClipLoss, TargetStandardScaler
from mindseye.stage6_1_dino import CanonicalDINOLoss
from mindseye.stage6_2_rae import (
    DiskStreamingSubjectEEGStore,
    set_ubm_lora_trainable,
    verify_ubm_lora_freeze_contract,
)
from mindseye.stage6_protocol import verify_tensor_cache_sha256
from mindseye.stage7_05_dit import load_rae_base_dit_and_stats, verify_base_rae_dit_compatibility
from mindseye.stage7_1_unified_base import (
    STAGE7_1_SEEDS,
    STAGE7_1_TRAIN_SUBJECTS,
    STAGE7_1_TRANSFER_SUBJECTS,
    ConvNeXtEvaluator,
    compute_or_load_train_mean_rgb,
    digest,
    freeze_module,
    load_stage71_base_bank,
    partition_mapper_holdout_ids,
    reconstruct_canonical_stage71_splits,
    reconstruct_native_base_latent,
    score_decoded_images_stage71,
    write_json,
)
from mindseye.stage7_2_dual_teacher import build_or_load_stage72_clip_bank
from mindseye.stage7_3_bottleneck import collect_mapper_holdout_observations
from mindseye.stage7_4_direct_l12 import (
    attach_direct_l12_heads,
    calibrate_direct_l12_global_scale,
    extract_l06_spatial_4x4,
    make_direct_l12_target_bank_view,
)
from mindseye.stage7_6_pretrain_multidepth import select_stage76b_repair_checkpoint
from mindseye.stage7_targets import enforce_zero_spatial_mean
from mindseye.stage7_7_diagnostics import (
    STAGE7_7_PHASE_B_SUBJECTS,
    aggregate_subject_reps,
    build_subject_stimulus_index,
    holm_bonferroni_adjust,
    select_stratified_dev_select_subset,
)
from mindseye.stage7_8_information import (
    assert_zero_sealed_access,
    paired_stimulus_bootstrap_ci,
)
from mindseye.stage7_9_geometry import (
    CLIP_TEXT_TEMPLATES,
    THINGS_SUPERCATEGORY_PROMPTS,
    assign_supercategories_text_only,
    audit_spatial_token_head,
    build_paired_repetition_batches,
    clean_things_concept_name,
    compute_train_dct15_mode_variances,
    make_stage79_extra_loss,
    score_clip_text_semantic_tasks,
)


def _log(msg: str) -> None:
    print(f"[Stage7.9] {msg}", flush=True)


def _things_concept_from_path(path_str: str | Path) -> str:
    return re.sub(r"^\d+_", "", Path(path_str).parent.name)


def _extract_train_session_map(meta: Mapping[str, Any]) -> dict[int, str]:
    """Recover `{train_row_idx: session_id}` from neuro-cache metadata for cross-session pairing."""
    out: dict[int, str] = {}
    t_rows = meta.get("train_rows") or []
    for i, r in enumerate(t_rows):
        rec = str(r.get("recording_id", ""))
        m = re.search(r"(ses-\d+)", rec)
        if m:
            out[i] = m.group(1)
        elif rec:
            out[i] = rec
    return out


def _continuation_param_groups(stack: Any, reg_loss: torch.nn.Module, args: argparse.Namespace) -> list[dict[str, Any]]:
    """Build Stage 7.9 continuation parameter groups with exact proposed lower LRs."""
    spatial_p: list[torch.nn.Parameter] = []
    pool_p: list[torch.nn.Parameter] = []
    global_head_p: list[torch.nn.Parameter] = []
    for name, p in stack.head.named_parameters():
        if name.startswith(("l12_spatial.", "l06_spatial.")):
            spatial_p.append(p)
        elif name.startswith("pool."):
            pool_p.append(p)
        else:
            global_head_p.append(p)
    return [
        {"params": spatial_p, "lr": float(args.lr_spatial), "weight_decay": 0.01},
        {"params": global_head_p + list(reg_loss.parameters()), "lr": float(args.lr_global), "weight_decay": 0.01},
        {"params": pool_p, "lr": float(args.lr_pool), "weight_decay": 0.01},
        {"params": s71.lora_params(stack.ubm), "lr": float(args.lr_lora), "weight_decay": 0.01},
        {"params": list(stack.affine.parameters()), "lr": float(args.lr_affine), "weight_decay": 0.0},
    ]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 7.9B/7.9C — Controlled Continuation & Paired Evaluation")
    p.add_argument("--runs", type=str, nargs="+", default=["R0", "R1", "R2", "R3_rep"],
                   choices=["R0", "R1", "R2", "R2_dct", "R3_rep"])
    p.add_argument("--rep-parent", type=str, default="auto",
                   help="Parent for R3_rep: 'auto' (best 7.9B ConvNeXt 2-way on dev_select) or explicit run name")
    p.add_argument("--s78-dir", type=Path, default=Path("/workspace/things-eeg2/stage7_8"))
    p.add_argument("--s77-dir", type=Path, default=Path("/workspace/things-eeg2/stage7_7"))
    p.add_argument("--repr-dir", type=Path, default=Path("/workspace/things-eeg2/stage7_6b_repair/dev_representations"))
    p.add_argument("--repair-run-dir", type=Path, default=Path("/workspace/things-eeg2/stage7_6b_repair/run"))
    p.add_argument("--s72-dir", type=Path, default=Path("/workspace/things-eeg2/stage7_2_dual_teacher"))
    p.add_argument("--s74d-dir", type=Path, default=Path("/workspace/things-eeg2/stage7_4d"))
    p.add_argument("--s70-dir", type=Path, default=s71.DEFAULT_S70_DIR)
    p.add_argument("--s67-dir", type=Path, default=s71.DEFAULT_S67_DIR)
    p.add_argument("--a0-artifact-dir", type=Path, default=s71.DEFAULT_A0_DIR)
    p.add_argument("--neuro-cache-dir", type=Path, default=s71.DEFAULT_NEURO_DIR)
    p.add_argument("--cache-tag", type=str, default=s71.DEFAULT_CACHE_TAG)
    p.add_argument("--sub01-s5-neuro-cache-json", type=Path, default=s71.DEFAULT_SUB01_S5_JSON)
    p.add_argument("--things-root", type=Path, default=s71.DEFAULT_THINGS_ROOT)
    p.add_argument("--dit-cache-dir", type=Path, default=s71.DEFAULT_DIT_CACHE_DIR)
    p.add_argument("--dit-subpath", type=str, default=s71.DEFAULT_DIT_SUBPATH)
    p.add_argument("--atm-train-pt", type=Path, default=Path("/workspace/things-eeg2/atm-train.pt"))
    p.add_argument("--out-dir", type=Path, default=Path("/workspace/things-eeg2/stage7_9"))
    p.add_argument("--clip-text-model-id", type=str, default="laion/CLIP-ViT-H-14-laion2B-s32B-b79K")
    p.add_argument("--split-seed", type=int, default=20260501)
    p.add_argument("--train-seed", type=int, default=33)
    p.add_argument("--k-per-electrode", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--lr-spatial", type=float, default=1e-4)
    p.add_argument("--lr-global", type=float, default=3e-5)
    p.add_argument("--lr-pool", type=float, default=1e-5)
    p.add_argument("--lr-lora", type=float, default=1e-5)
    p.add_argument("--lr-affine", type=float, default=1e-5)
    p.add_argument("--w-s12", type=float, default=0.50)
    p.add_argument("--w-aux", type=float, default=0.15)
    p.add_argument("--lambda-clip", type=float, default=0.25)
    p.add_argument("--lambda-clip-cosine", type=float, default=0.25)
    p.add_argument("--lambda-s-cos", type=float, default=0.50)
    p.add_argument("--lambda-assembled-ang", type=float, default=0.25)
    p.add_argument("--lambda-dct-bal", type=float, default=0.25)
    p.add_argument("--dct-weight-cap", type=float, default=5.0)
    p.add_argument("--lambda-rep", type=float, default=0.10)
    p.add_argument("--g-frac", type=float, default=0.50)
    p.add_argument("--s-frac", type=float, default=1.00,
                   help="Spatial RMS fraction (set to 1.00 for locked protocol, or calibrated value from 7.9A)")
    p.add_argument("--strength", type=float, default=0.20)
    p.add_argument("--n-stimuli", type=int, default=128)
    p.add_argument("--seeds", type=int, nargs="+", default=list(STAGE7_1_SEEDS))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--smoke-steps", type=int, default=3)
    return p.parse_args()


def _evaluate_checkpoint_full(
    *,
    tag: str,
    ckpt_path: Path,
    stack: Any,
    train_subjects: Sequence[str],
    eval_subjects: Sequence[str],
    mapper_holdout_ids: Sequence[str],
    sel_ids: Sequence[str],
    eval_ids: Sequence[str],
    eval_gal_idx: Sequence[int],
    grid_local_pos: Sequence[int],
    bank: Mapping[str, Any],
    scaler12: TargetStandardScaler,
    scaler_s12: TargetStandardScaler,
    scaler_clip: TargetStandardScaler,
    pos_mean: torch.Tensor,
    gt_l12_gal: torch.Tensor,
    gt_s12_gal_np: np.ndarray,
    mu_l12_tr: torch.Tensor,
    gt_rgb_eval: torch.Tensor,
    mu_rgb: torch.Tensor,
    gt_cn_eval: torch.Tensor,
    decoder: s71.BaseDecoder,
    rae_base: RecoveryRAE,
    cn_eval: ConvNeXtEvaluator,
    clip_vision: Any,
    clip_proc: Any,
    concept_text_embs: np.ndarray,
    clean_concepts: Sequence[str],
    supercats: Sequence[str],
    supercat_text_embs: Mapping[str, np.ndarray],
    animacy_text_embs: Mapping[str, np.ndarray],
    channel_names: Sequence[str],
    seeds: Sequence[int],
    g_frac: float,
    s_frac: float,
    strength: float,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]], list[torch.Tensor]]:
    """Calibrate independently on mapper_holdout + full 9-subj latent/spatial + 3-subj 128-stim recon + CLIP text."""
    s71.load_stage_checkpoint(ckpt_path, stack)
    stack.head.eval()
    stack.ubm.backbone.eval()
    stack.affine.eval()

    # 1. Independent mapper_holdout calibration (both pre-zero-mean & post-zero-mean spatial RMS!)
    subj_img_to_trials = {s: stack.rows[s].train_img_to_trials for s in train_subjects if s in stack.rows}
    obs_g = collect_mapper_holdout_observations(
        train_subjects=train_subjects, mapper_holdout_ids=mapper_holdout_ids,
        subj_train_img_to_trials=subj_img_to_trials,
        predict_rows_fn=lambda s, idxs: stack.predict_rows(s, "train_x", idxs, batch_size=256)["reg"],
        inverse_transform_fn=scaler12.inverse_transform, mode="first_trial",
    )
    obs_s = collect_mapper_holdout_observations(
        train_subjects=train_subjects, mapper_holdout_ids=mapper_holdout_ids,
        subj_train_img_to_trials=subj_img_to_trials,
        predict_rows_fn=lambda s, idxs: stack.predict_rows(s, "train_x", idxs, batch_size=256)["spatial"].reshape(len(idxs), -1),
        inverse_transform_fn=scaler_s12.inverse_transform, mode="first_trial",
    )
    idx_cal = [bank["id_to_idx"][i] for i in obs_g["image_ids"]]
    cal_g = calibrate_direct_l12_global_scale(
        pred_l12_global=obs_g["pred_sem"], gt_l12_global=bank["l12_global"][idx_cal],
        sample_weights=obs_g["sample_weights"],
    )
    s_pred_zm = enforce_zero_spatial_mean(obs_s["pred_sem"].view(-1, 16, 768)).flatten(1)
    gt_s_zm = enforce_zero_spatial_mean(bank["l12_spatial_4x4"][idx_cal].float()).flatten(1)
    cal_s_pre = calibrate_direct_l12_global_scale(
        pred_l12_global=obs_s["pred_sem"], gt_l12_global=gt_s_zm, sample_weights=obs_s["sample_weights"],
    )
    cal_s_post = calibrate_direct_l12_global_scale(
        pred_l12_global=s_pred_zm, gt_l12_global=gt_s_zm, sample_weights=obs_s["sample_weights"],
    )
    g_scale = float(g_frac) * float(cal_g["global_scale_uncapped"])
    # Preserve exact locked calibration convention (pre-zm uncapped * s_frac) while reporting post-zm transparently
    s_scale = float(s_frac) * float(cal_s_pre["global_scale_uncapped"])

    # 2. Full 9-subject dev_select latent & spatial 15-DCT audit (first-trial)
    lat_g_cos, lat_g_2w, lat_s_cos, lat_clip_2w = [], [], [], []
    dct_low_r, dct_mid_r, dct_high_r = [], [], []
    zm_removed_list, attn_ent_list, map_cos_list = [], [], []
    per_subj_lat: dict[str, Any] = {}

    for subj in train_subjects:
        by_id = stack.rows[subj].val_img_to_trials
        present = [i for i in sel_ids if i in by_id]
        out_s = stack.predict_by_id(subj, "val_multirep_x", by_id, present, mode="first")
        g_nat = scaler12.inverse_transform(out_s["reg"]).float()
        s_nat_raw = scaler_s12.inverse_transform(out_s["spatial"].reshape(len(present), -1)).float().view(-1, 16, 768)
        p_idx = [sel_ids.index(i) for i in present]
        g_ret = _gallery_retrieval_and_hubness(g_nat, gt_l12_gal, p_idx, center_mean=mu_l12_tr)

        s_zm = enforce_zero_spatial_mean(s_nat_raw)
        gt_s_sub = torch.from_numpy(gt_s12_gal_np[p_idx]).float()
        sf = s_zm.flatten(1)
        gf = gt_s_sub.flatten(1)
        s_cos = float(torch.nn.functional.cosine_similarity(sf - sf.mean(0, keepdim=True), gf - gf.mean(0, keepdim=True), dim=1).mean().item())

        lat_g_cos.append(float(g_ret["target_cos_mean"]))
        lat_g_2w.append(float(g_ret["gallery_2way_mean"]))
        lat_s_cos.append(s_cos)

        # Detailed spatial attention + 15-DCT audit on eval_subjects (fast & thorough)
        if subj in eval_subjects:
            # Extract tokens for first-trial present stimuli to inspect attention diversity
            first_rows = [by_id[i][0] for i in present]
            toks_list = []
            for st_i in range(0, len(first_rows), 256):
                chunk_r = first_rows[st_i : st_i + 256]
                xb = stack.store.fetch_rows(subj, "val_multirep_x", chunk_r, dtype=torch.float32).to(device)
                posb = stack.rows[subj].positions.to(device=device, dtype=torch.float32).unsqueeze(0).expand(len(chunk_r), -1, -1)
                sidxb = int(stack.affine_idx[subj])
                with torch.no_grad(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    tb = stack.encode(xb, posb, sidxb).float().cpu()
                toks_list.append(tb)
            toks_all = torch.cat(toks_list, dim=0)
            sa = audit_spatial_token_head(
                spatial_head=stack.head.l12_spatial,
                tokens_samples=toks_all,
                pred_spatial_native=s_nat_raw.numpy(),
                gt_spatial_native=gt_s12_gal_np[p_idx],
                channel_names=channel_names,
            )
            dct_low_r.append(sa["dct_freq_groups"]["low_uv1"]["mean_pearson_r"])
            dct_mid_r.append(sa["dct_freq_groups"]["mid_uv2"]["mean_pearson_r"])
            dct_high_r.append(sa["dct_freq_groups"]["high_uv3plus"]["mean_pearson_r"])
            zm_removed_list.append(sa["amplitude_and_rank"]["frac_pred_energy_removed_by_zero_mean"])
            attn_ent_list.append(sa["attention_diversity"]["avg_head_entropy_norm_01"])
            map_cos_list.append(sa["attention_diversity"]["attn_map_pairwise_cos_mean"])
            per_subj_lat[subj] = {
                "g_cos": float(g_ret["target_cos_mean"]), "g_2way": float(g_ret["gallery_2way_mean"]),
                "s_cos": s_cos, "spatial_audit": sa,
            }
        else:
            per_subj_lat[subj] = {"g_cos": float(g_ret["target_cos_mean"]), "g_2way": float(g_ret["gallery_2way_mean"]), "s_cos": s_cos}

    # 3. Paired 128-stimulus Frozen Generative Reconstruction + 3-Point CLIP Text Probe (3 subjects x 3 seeds)
    per_stim_metrics: dict[str, dict[str, np.ndarray]] = {
        "convnext_2way": {}, "dino_2way": {}, "pixel_r": {}, "ssim": {}, "clip_text_2way": {},
    }
    recon_by_subj: dict[str, Any] = {}
    grid_rgb_sub01: list[torch.Tensor] = []

    for subj in eval_subjects:
        by_id = stack.rows[subj].val_img_to_trials
        out_e = stack.predict_by_id(subj, "val_multirep_x", by_id, eval_ids, mode="first")
        g_e = scaler12.inverse_transform(out_e["reg"]).float()
        s_e = enforce_zero_spatial_mean(scaler_s12.inverse_transform(out_e["spatial"].reshape(len(eval_ids), -1)).float().view(-1, 16, 768))
        z_e = reconstruct_native_base_latent(g_e, s_e, pos_mean, global_scale=g_scale, spatial_scale=s_scale)

        # Point 2a: EEG CLIP head text ID on eval_ids
        p_clip_e = scaler_clip.inverse_transform(out_e["clip_vith"]).float().numpy()
        p2a_res = _strip_per_stim(
            score_clip_text_semantic_tasks(p_clip_e, concept_text_embs, clean_concepts, supercats, supercat_text_embs, animacy_text_embeds=animacy_text_embs)
        )

        cn_arrs, d2w_arrs, pix_arrs, ssim_arrs, txt_arrs = [], [], [], [], []
        cn_embs, d_t1s, d_t10s, d_meds, div_vals = [], [], [], [], []
        txt_within, txt_super, txt_anim = [], [], []

        for si_seed, sv in enumerate(seeds):
            rgb = decoder.decode(z_e, strength=float(strength), seed=int(sv))
            if subj == eval_subjects[0] and si_seed == 0:
                grid_rgb_sub01 = [rgb[p].clone() for p in grid_local_pos]
            summ, per_img, pred_cn = score_decoded_images_stage71(rgb, gt_rgb_eval, mu_rgb, gt_cn_eval, eval_ids, cn_eval)
            pred_d = _encode_rgb_to_dino_l12_global(rae_base, rgb, pos_mean, device=device)
            d_ret = _gallery_retrieval_and_hubness(pred_d, gt_l12_gal, list(eval_gal_idx), center_mean=mu_l12_tr)
            rec_clip = _encode_clip_vith_images(clip_vision, clip_proc, rgb, device)
            t_res = score_clip_text_semantic_tasks(
                rec_clip, concept_text_embs, clean_concepts, supercats, supercat_text_embs, animacy_text_embeds=animacy_text_embs
            )

            cn_arrs.append(per_img["convnext_2way"])
            d2w_arrs.append(d_ret["gallery_2way_arr"])
            pix_arrs.append(per_img["pixel_residual_pearson_r"])
            ssim_arrs.append(per_img["ssim"])
            txt_arrs.append(t_res["concept_all_pairs"]["per_stim_2way"])
            cn_embs.append(pred_cn)
            d_t1s.append(float(d_ret["top1"]))
            d_t10s.append(float(d_ret["top10"]))
            d_meds.append(float(d_ret["median_rank"]))
            div_vals.append(float(summ["convnext_pairwise_cos_diversity"]))
            txt_within.append(float(t_res["concept_within_category"]["pairwise_2way"]))
            txt_super.append(float(t_res["supercategory_pairwise"]["pairwise_2way"]))
            txt_anim.append(float(t_res["animacy_living_vs_inanimate"]["pairwise_auc"]))

        per_stim_metrics["convnext_2way"][subj] = np.mean(np.stack(cn_arrs, axis=0), axis=0)
        per_stim_metrics["dino_2way"][subj] = np.mean(np.stack(d2w_arrs, axis=0), axis=0)
        per_stim_metrics["pixel_r"][subj] = np.mean(np.stack(pix_arrs, axis=0), axis=0)
        per_stim_metrics["ssim"][subj] = np.mean(np.stack(ssim_arrs, axis=0), axis=0)
        per_stim_metrics["clip_text_2way"][subj] = np.mean(np.stack(txt_arrs, axis=0), axis=0)

        recon_by_subj[subj] = {
            "convnext_2way": float(per_stim_metrics["convnext_2way"][subj].mean()),
            "dino_2way": float(per_stim_metrics["dino_2way"][subj].mean()),
            "dino_top1": float(np.mean(d_t1s)),
            "dino_top10": float(np.mean(d_t10s)),
            "dino_median_rank": float(np.mean(d_meds)),
            "pixel_r": float(per_stim_metrics["pixel_r"][subj].mean()),
            "ssim": float(per_stim_metrics["ssim"][subj].mean()),
            "diversity": float(np.mean(div_vals)),
            "seed_consistency": float(_across_seed_consistency(cn_embs)) if len(cn_embs) >= 2 else 1.0,
            "recon_clip_text_concept_2way": float(per_stim_metrics["clip_text_2way"][subj].mean()),
            "recon_clip_text_within_cat_2way": float(np.mean(txt_within)),
            "recon_clip_text_supercat_2way": float(np.mean(txt_super)),
            "recon_clip_text_animacy_auc": float(np.mean(txt_anim)),
            "eeg_clip_head_text_concept_2way": float(p2a_res["concept_all_pairs"]["pairwise_2way"]),
        }

    recon_macro = {
        k: float(np.mean([recon_by_subj[s][k] for s in eval_subjects]))
        for k in next(iter(recon_by_subj.values()))
    }
    summary = {
        "tag": tag,
        "checkpoint": str(ckpt_path),
        "calibration_holdout": {
            "g_scale": g_scale,
            "g_scale_uncapped": float(cal_g["global_scale_uncapped"]),
            "g_centered_cosine": float(cal_g["centered_cosine"]),
            "s_scale": s_scale,
            "s_scale_uncapped_pre_zm": float(cal_s_pre["global_scale_uncapped"]),
            "s_scale_uncapped_post_zm": float(cal_s_post["global_scale_uncapped"]),
            "s_centered_cosine": float(cal_s_post["centered_cosine"]),
        },
        "dev_select_9subj_latent_macro": {
            "g_cos": float(np.mean(lat_g_cos)),
            "g_2way": float(np.mean(lat_g_2w)),
            "s_cos": float(np.mean(lat_s_cos)),
            "dct_low_r": float(np.mean(dct_low_r)) if dct_low_r else 0.0,
            "dct_mid_r": float(np.mean(dct_mid_r)) if dct_mid_r else 0.0,
            "dct_high_r": float(np.mean(dct_high_r)) if dct_high_r else 0.0,
            "frac_pred_energy_removed_by_zm": float(np.mean(zm_removed_list)) if zm_removed_list else 0.0,
            "attn_entropy_norm_01": float(np.mean(attn_ent_list)) if attn_ent_list else 0.0,
            "attn_map_pairwise_cos": float(np.mean(map_cos_list)) if map_cos_list else 0.0,
        },
        "recon_128_macro": recon_macro,
        "recon_128_per_subject": recon_by_subj,
        "dev_select_per_subject": per_subj_lat,
    }
    _log(
        f"[{tag}] cal g={g_scale:.3f}/s={s_scale:.2f} (post-zm {cal_s_post['global_scale_uncapped']:.2f}) | "
        f"9-subj g2w={summary['dev_select_9subj_latent_macro']['g_2way']*100:.2f}% s_cos={summary['dev_select_9subj_latent_macro']['s_cos']:.4f} "
        f"dct(L/M/H)={summary['dev_select_9subj_latent_macro']['dct_low_r']:.3f}/{summary['dev_select_9subj_latent_macro']['dct_mid_r']:.3f}/{summary['dev_select_9subj_latent_macro']['dct_high_r']:.3f} | "
        f"Recon c2w={recon_macro['convnext_2way']*100:.2f}% d2w={recon_macro['dino_2way']*100:.2f}% "
        f"pix={recon_macro['pixel_r']:.4f} ssim={recon_macro['ssim']:.4f} txt={recon_macro['recon_clip_text_concept_2way']*100:.2f}%"
    )
    return summary, per_stim_metrics, grid_rgb_sub01


def main() -> None:
    from transformers import CLIPImageProcessor, CLIPTextModelWithProjection, CLIPTokenizer, CLIPVisionModelWithProjection

    args = parse_args()
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    train_subjects = ["sub-01", "sub-02"] if args.smoke else list(STAGE7_1_TRAIN_SUBJECTS)
    eval_subjects = ["sub-01"] if args.smoke else list(STAGE7_7_PHASE_B_SUBJECTS)
    seeds = list(args.seeds[:1]) if args.smoke else list(args.seeds)

    _log(f"Starting Stage 7.9B/7.9C continuation runs={args.runs} on device={device} (smoke={args.smoke})")

    # 1. Splits + ZERO sealed access guard
    s705_args = argparse.Namespace(
        s70_dir=args.s70_dir, neuro_cache_dir=args.neuro_cache_dir, cache_tag=args.cache_tag,
        sub01_s5_neuro_cache_json=args.sub01_s5_neuro_cache_json, things_root=args.things_root,
        split_seed=args.split_seed, k_per_electrode=args.k_per_electrode,
    )
    all_subjs = list(STAGE7_1_TRAIN_SUBJECTS) + list(STAGE7_1_TRANSFER_SUBJECTS)
    _, image_paths, _, _ = s705._load_subject_splits_and_ubm_designs(s705_args, train_subjects, device)
    canon = reconstruct_canonical_stage71_splits(args.sub01_s5_neuro_cache_json, split_seed=int(args.split_seed))
    tr_ids = list(canon["train_fit_ids"])
    sel_ids_canon = list(canon["dev_select_ids"])
    cal_ids = list(canon["dev_calib_ids"])
    ev_ids = list(canon["dev_eval_ids"])
    vh_ids = list(canon["val_holdout_ids"])
    holdout_pack = partition_mapper_holdout_ids(tr_ids, holdout_fraction=0.20, seed=int(args.train_seed))
    readout_train_ids = list(holdout_pack["readout_train_ids"])
    mapper_holdout_ids = list(holdout_pack["mapper_holdout_ids"])

    workspace_root = Path(args.s78_dir).parent
    sealed_sets = _collect_sealed_id_sets(workspace_root)
    assert_zero_sealed_access(sel_ids_canon + cal_ids + tr_ids, sealed_sets)

    # 2. Load neuro caches + session maps (for cross-session 7.9C pairing)
    cache_paths: dict[str, Path] = {}
    metas: dict[str, dict[str, Any]] = {}
    subj_train_sessions: dict[str, dict[int, str]] = {}
    for subj in train_subjects:
        mp = args.neuro_cache_dir / f"{subj}{args.cache_tag}.json"
        sp_path = args.neuro_cache_dir / f"{subj}{args.cache_tag}.safetensors"
        meta = json.loads(mp.read_text(encoding="utf-8"))
        if sp_path.is_file():
            verify_tensor_cache_sha256(sp_path, meta.get("tensor_sha256"), label=f"neuro cache ({subj})")
        cache_paths[subj] = sp_path
        metas[subj] = meta
        subj_train_sessions[subj] = _extract_train_session_map(meta)

    store = DiskStreamingSubjectEEGStore(cache_paths)
    rows: dict[str, s71.SubjectRows] = {}
    tr_set, sel_set, cal_set, ev_set, vh_set = set(tr_ids), set(sel_ids_canon), set(cal_ids), set(ev_ids), set(vh_ids)
    for subj in train_subjects:
        r = s71.build_subject_rows(
            metas[subj], subj, tr_set=tr_set, sel_set=sel_set, cal_set=cal_set, eval_set=ev_set, vh_set=vh_set, is_train=True
        )
        r.positions = store.read_positions(subj)
        rows[subj] = r

    # 3. Load Base bank, L06 spatial bank, CLIP bank, scalers, and DCT mode variances (readout_train only!)
    bank = load_stage71_base_bank(
        Path(args.s72_dir) / "base_bank" / "base_bank_manifest.json",
        load_l02=False, load_l06=True, load_l12=True, load_native_cohort=False,
    )
    rae_base = RecoveryRAE("base", device=str(device)).load()
    l06_cache = Path(args.s74d_dir) / "bank" / "l06_spatial_4x4.safetensors"
    if not l06_cache.is_file():
        l06_cache = Path(args.repair_run_dir) / "bank" / "l06_spatial_4x4.safetensors"
    l06_s_pack = extract_l06_spatial_4x4(
        rae_base=rae_base, image_paths=image_paths, image_ids=bank["image_ids"],
        train_fit_ids=tr_ids, cache_path=l06_cache, device=device,
    )
    bank_l12 = make_direct_l12_target_bank_view(bank)
    bank_l12["l06_spatial_4x4"] = l06_s_pack

    rt_idx = [bank["id_to_idx"][i] for i in readout_train_ids if i in bank["id_to_idx"]]
    scaler12 = TargetStandardScaler.fit(bank["l12_global"][rt_idx])
    scaler6 = TargetStandardScaler.fit(bank["l06_global"][rt_idx])
    scaler_s12 = TargetStandardScaler.fit(bank["l12_spatial_4x4"][rt_idx].reshape(len(rt_idx), -1))
    scaler_s06 = TargetStandardScaler.fit(bank_l12["l06_spatial_4x4"][rt_idx].reshape(len(rt_idx), -1))
    dct_mode_var_train = compute_train_dct15_mode_variances(bank["l12_spatial_4x4"][rt_idx])

    clip_bank = build_or_load_stage72_clip_bank(
        required_image_ids=list(bank["image_ids"]), atm_train_pt=args.atm_train_pt,
        cache_dir=Path(args.s72_dir) / "stage7_2_clip_bank", image_paths=image_paths, device=device,
    )
    scaler_clip = TargetStandardScaler.fit(
        torch.as_tensor(clip_bank.select_ordered(readout_train_ids), dtype=torch.float32)
    )

    # 4. Exact Stage 7.7/7.8 stratified 128-stimulus dev_select cohort
    ta_manifest = json.loads((Path(args.s78_dir) / "token_audit_and_extract_manifest.json").read_text())
    channel_names = list(ta_manifest["consistent_token_identity_across_subjects"]["channel_names"])
    manifest = json.loads((Path(args.repr_dir) / "manifest.json").read_text(encoding="utf-8"))
    sel_ids = [str(i) for i in manifest["sel_image_ids"]]
    subj_index = build_subject_stimulus_index(manifest["all_rep_row_alignment"], list(STAGE7_1_TRAIN_SUBJECTS), sel_ids)
    st_76 = load_safetensors_pt(str(Path(args.repr_dir) / "stage76b_repair_dev_predictions.safetensors"), device="cpu")
    st_tgt = load_safetensors_pt(str(Path(args.repr_dir) / "dev_targets_and_stats.safetensors"), device="cpu")
    gt_l12_gal = st_tgt["gt_dino_l12_global"].float()
    gt_s12_gal_np = enforce_zero_spatial_mean(st_tgt["gt_dino_l12_spatial_4x4"].float()).numpy().astype(np.float64)
    mu_l12_tr = st_tgt["train_fit_mean_dino_l12"].float()
    pos_mean = bank["l12_train_position_mean"].float()

    n_stim = 16 if args.smoke else int(args.n_stimuli)
    n_grid = min(12, n_stim)
    pred_g_by_s = {
        s: aggregate_subject_reps(st_76["pred_dino_l12"][subj_index[s]["row_indices"]].float().numpy(), subj_index[s], mode="first")
        for s in STAGE7_7_PHASE_B_SUBJECTS
    }
    strat = select_stratified_dev_select_subset(
        pred_g_by_s, gt_l12_gal.numpy(), mu_l12_tr.numpy(), sel_ids, n_total=n_stim, n_grid=n_grid, seed=20260707
    )
    eval_ids = strat["selected_ids"]
    eval_gal_idx = strat["selected_gallery_indices"]
    grid_local_pos = strat["grid_local_positions"]
    assert_zero_sealed_access(eval_ids, sealed_sets)
    del st_76, st_tgt

    # 5. Load frozen DiT-DH-XL + Base RAE + ConvNeXt + CLIP ViT-H text/vision evaluators
    dit, stat, _ = load_rae_base_dit_and_stats(args.dit_cache_dir, device=device, dit_subpath=args.dit_subpath)
    freeze_module(dit)
    if getattr(rae_base, "model", None) is not None:
        freeze_module(rae_base.model)
    dit.eval()
    compat = verify_base_rae_dit_compatibility(rae_base, stat, s71.load_gt_rgb_256(image_paths, eval_ids[:8]), device=device)
    decoder = s71.BaseDecoder(rae_base, dit, stat, bool(compat["rae_already_dit_normalized"]), device)
    cn_eval = ConvNeXtEvaluator(device=device)

    mu_rgb, _ = compute_or_load_train_mean_rgb(
        tr_ids, image_paths, Path(args.s72_dir) / "calibration",
        split_digest=digest({"train": tr_ids, "select": sel_ids_canon, "calib": cal_ids}),
    )
    gt_rgb_eval = s71.load_gt_rgb_256(image_paths, eval_ids)
    cn_gal_cache = Path(args.s77_dir) / "dev_select_gt_convnext_1144.pt"
    if cn_gal_cache.is_file():
        gt_cn_gal = torch.load(cn_gal_cache, map_location="cpu", weights_only=False)
    else:
        gt_cn_gal = cn_eval.encode_rgb_tensors(s71.load_gt_rgb_256(image_paths, sel_ids))
    gt_cn_eval = gt_cn_gal[list(eval_gal_idx)]

    clip_cache_dir = Path("/tmp/hf_clip")
    clip_cache_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = CLIPTokenizer.from_pretrained(args.clip_text_model_id, cache_dir=str(clip_cache_dir))
    text_model = CLIPTextModelWithProjection.from_pretrained(args.clip_text_model_id, cache_dir=str(clip_cache_dir)).to(device).eval()
    clip_vision = CLIPVisionModelWithProjection.from_pretrained(
        "h94/IP-Adapter", subfolder="models/image_encoder", cache_dir=str(clip_cache_dir)
    ).to(device).eval()
    clip_proc = CLIPImageProcessor(
        size={"shortest_edge": 224},
        crop_size={"height": 224, "width": 224},
        do_resize=True,
        do_center_crop=True,
        do_rescale=True,
        do_normalize=True,
        image_mean=[0.48145466, 0.4578275, 0.40821073],
        image_std=[0.26862954, 0.26130258, 0.27577711],
    )

    clean_concepts = [clean_things_concept_name(_things_concept_from_path(image_paths[iid])) for iid in eval_ids]
    concept_text_embs = np.zeros((len(eval_ids), 1024), dtype=np.float64)
    for tmpl in CLIP_TEXT_TEMPLATES:
        te = _encode_clip_vith_texts(text_model, tokenizer, [tmpl.format(c) for c in clean_concepts], device)
        concept_text_embs += te / np.maximum(np.linalg.norm(te, axis=1, keepdims=True), 1e-12)
    concept_text_embs /= float(len(CLIP_TEXT_TEMPLATES))

    supercat_text_embs: dict[str, np.ndarray] = {}
    for cat, p_list in THINGS_SUPERCATEGORY_PROMPTS.items():
        em = _encode_clip_vith_texts(text_model, tokenizer, list(p_list), device)
        supercat_text_embs[cat] = (em / np.maximum(np.linalg.norm(em, axis=1, keepdims=True), 1e-12)).mean(axis=0)
    animacy_text_embs: dict[str, np.ndarray] = {}
    for ak, p_list in {
        "living": ["a living organism, animal, or plant", "a photo of a living thing in nature"],
        "inanimate": ["an inanimate man-made object or non-living item", "a photo of an inanimate object"],
        "animal": ["a photo of an animal or living creature", "wildlife or a pet animal"],
        "nonanimal": ["a photo of a non-animal object, food, plant, or vehicle", "an object that is not an animal"],
    }.items():
        em = _encode_clip_vith_texts(text_model, tokenizer, p_list, device)
        animacy_text_embs[ak] = (em / np.maximum(np.linalg.norm(em, axis=1, keepdims=True), 1e-12)).mean(axis=0)
    supercats = assign_supercategories_text_only(concept_text_embs, supercat_text_embs, clean_concepts)["categories"]
    del text_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Shared helper to build a fresh stack initialized from any checkpoint
    parent_ckpt = Path(args.repair_run_dir) / "selected_76b.pt"
    stack = s73._build_fresh_stack_from_s67(args=args, store=store, rows=rows, train_subjects=train_subjects, device=device)
    attach_direct_l12_heads(stack.head)
    stack.head.to(device)

    eval_common = dict(
        stack=stack, train_subjects=train_subjects, eval_subjects=eval_subjects,
        mapper_holdout_ids=mapper_holdout_ids, sel_ids=sel_ids, eval_ids=eval_ids,
        eval_gal_idx=eval_gal_idx, grid_local_pos=grid_local_pos, bank=bank,
        scaler12=scaler12, scaler_s12=scaler_s12, scaler_clip=scaler_clip, pos_mean=pos_mean,
        gt_l12_gal=gt_l12_gal, gt_s12_gal_np=gt_s12_gal_np, mu_l12_tr=mu_l12_tr,
        gt_rgb_eval=gt_rgb_eval, mu_rgb=mu_rgb, gt_cn_eval=gt_cn_eval,
        decoder=decoder, rae_base=rae_base, cn_eval=cn_eval,
        clip_vision=clip_vision, clip_proc=clip_proc,
        concept_text_embs=concept_text_embs, clean_concepts=clean_concepts,
        supercats=supercats, supercat_text_embs=supercat_text_embs,
        animacy_text_embs=animacy_text_embs, channel_names=channel_names,
        seeds=seeds, g_frac=float(args.g_frac), s_frac=float(args.s_frac),
        strength=float(args.strength), device=device,
    )

    # 6. Evaluate unmodified Parent (Stage 7.6b-repair C2 ep04) on exact identical protocol
    results: dict[str, Any] = {}
    per_stim_store: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    grid_cols: dict[str, list[torch.Tensor]] = {"GT": [gt_rgb_eval[p].clone() for p in grid_local_pos]}

    parent_sum, parent_ps, parent_grid = _evaluate_checkpoint_full(tag="Parent_76b", ckpt_path=parent_ckpt, **eval_common)
    results["Parent_76b"] = parent_sum
    per_stim_store["Parent_76b"] = parent_ps
    grid_cols["Parent_76b"] = parent_grid

    # 7. Run controlled continuation experiments sequentially (7.9B: R0, R1, R2, R2_dct -> 7.9C: R3_rep)
    run_configs: dict[str, dict[str, Any]] = {
        "R0": {"lambda_s_cos": 0.0, "lambda_assembled_ang": 0.0, "lambda_dct_bal": 0.0, "lambda_rep": 0.0},
        "R1": {"lambda_s_cos": float(args.lambda_s_cos), "lambda_assembled_ang": 0.0, "lambda_dct_bal": 0.0, "lambda_rep": 0.0},
        "R2": {"lambda_s_cos": float(args.lambda_s_cos), "lambda_assembled_ang": float(args.lambda_assembled_ang), "lambda_dct_bal": 0.0, "lambda_rep": 0.0},
        "R2_dct": {"lambda_s_cos": float(args.lambda_s_cos), "lambda_assembled_ang": 0.0, "lambda_dct_bal": float(args.lambda_dct_bal), "lambda_rep": 0.0},
    }

    max_ep = 2 if args.smoke else int(args.epochs)
    sel_eval_ids = sel_ids[:64] if args.smoke else sel_ids

    for run_name in args.runs:
        r_dir = out_dir / run_name
        sel_ckpt_path = r_dir / "selected.pt"
        hist_path = r_dir / "history_enriched.json"

        # Choose parent checkpoint & loss config
        if run_name == "R3_rep":
            if args.rep_parent == "auto":
                cands_79b = [rn for rn in ("R0", "R1", "R2", "R2_dct") if rn in results]
                if cands_79b:
                    best_parent_name = max(cands_79b, key=lambda rn: results[rn]["recon_128_macro"]["convnext_2way"])
                    init_ckpt = out_dir / best_parent_name / "selected.pt"
                    rcfg = dict(run_configs[best_parent_name])
                else:
                    best_parent_name = "Parent_76b"
                    init_ckpt = parent_ckpt
                    rcfg = dict(run_configs["R0"])
            else:
                best_parent_name = args.rep_parent
                init_ckpt = parent_ckpt if best_parent_name == "Parent_76b" else (out_dir / best_parent_name / "selected.pt")
                rcfg = dict(run_configs.get(best_parent_name, run_configs["R0"]))
            rcfg["lambda_rep"] = float(args.lambda_rep)
            rcfg["parent_name"] = best_parent_name
            _log(f"[R3_rep] Starting 7.9C from parent={best_parent_name} ({init_ckpt}) with lambda_rep={args.lambda_rep}")
        else:
            init_ckpt = parent_ckpt
            rcfg = dict(run_configs[run_name])
            rcfg["parent_name"] = "Parent_76b"

        if not sel_ckpt_path.is_file():
            # Reset stack cleanly from init_ckpt & train with exact continuation LRs
            s71.load_stage_checkpoint(init_ckpt, stack)
            set_ubm_lora_trainable(stack.ubm, True)
            verify_ubm_lora_freeze_contract(stack.ubm, expect_lora_trainable=True)
            for p in stack.affine.parameters():
                p.requires_grad_(True)
            for p in stack.head.parameters():
                p.requires_grad_(True)

            clip_loss = ClipLoss(norm_kind="y", temperature=False, symmetric=False).to(device)
            reg_loss = CanonicalDINOLoss().to(device)
            clip_vith_loss = ClipLoss(norm_kind="y", temperature=False, symmetric=False).to(device)

            extra_fn = make_stage79_extra_loss(
                bank_l12,
                scaler_g12=scaler12,
                scaler_s12=scaler_s12,
                scaler_aux_g=scaler6,
                scaler_s06=scaler_s06,
                device=device,
                w_s12=float(args.w_s12),
                w_aux=float(args.w_aux),
                lambda_s_cos=float(rcfg["lambda_s_cos"]),
                lambda_assembled_ang=float(rcfg["lambda_assembled_ang"]),
                lambda_dct_bal=float(rcfg["lambda_dct_bal"]),
                dct_mode_var_train=dct_mode_var_train,
                dct_weight_cap=float(args.dct_weight_cap),
                lambda_rep=float(rcfg["lambda_rep"]),
            )
            batch_builder = (
                (lambda ts, it, epoch, batch_size, base_seed: build_paired_repetition_batches(
                    ts, it, epoch=epoch, batch_size=batch_size, base_seed=base_seed,
                    subject_trial_sessions=subj_train_sessions,
                ))
                if float(rcfg["lambda_rep"]) > 0.0
                else None
            )

            tr_res = s71.train_stage(
                stage=f"79_{run_name}",
                stack=stack,
                train_subjects=train_subjects,
                readout_train_ids=readout_train_ids,
                sel_ids=sel_eval_ids,
                bank=bank_l12,
                scaler6=scaler12,
                scaler2=None,
                clip_loss=clip_loss,
                reg_loss=reg_loss,
                param_groups=_continuation_param_groups(stack, reg_loss, args),
                lora_trainable=True,
                max_epochs=max_ep,
                patience=max_ep + 10,  # Exact matched update count across all continuation runs!
                warmup_frac=0.05,
                out_dir=Path("/tmp/stage7_9_epochs") / run_name,
                args=args,
                device=device,
                clip_bank=clip_bank,
                scaler_clip=scaler_clip,
                clip_vith_loss_mod=clip_vith_loss,
                lambda_clip=float(args.lambda_clip),
                lambda_clip_cosine=float(args.lambda_clip_cosine),
                extra_loss_fn=extra_fn,
                batch_builder_fn=batch_builder,
            )
            enriched: list[dict[str, Any]] = []
            for row in tr_res["history"]:
                rc = dict(row)
                s71.load_stage_checkpoint(Path(rc["checkpoint_path"]), stack)
                s_cos = s76._eval_dev_select_spatial_cosine(stack, train_subjects, sel_eval_ids, bank, scaler_s12)
                rc["lora_trainable"] = True
                rc["dev_select_single_spatial_centered_cosine"] = float(s_cos)
                rc["dev_select_combined_l12_cosine"] = float(rc["dev_select_single_native_centered_cosine"]) + float(s_cos)
                enriched.append(rc)
                _log(
                    f"  [{run_name} ep{rc['epoch']:02d}] 2w={rc['dev_select_single_std_pairwise_2way']:.4f} "
                    f"g_cos={rc['dev_select_single_native_centered_cosine']:.4f} s_cos={s_cos:.4f} "
                    f"comb={rc['dev_select_combined_l12_cosine']:.4f}"
                )
            write_json(hist_path, _json_safe(enriched))
            sel_pack = select_stage76b_repair_checkpoint(enriched)
            sel_row = sel_pack["selected_row"]
            s71.load_stage_checkpoint(Path(sel_row["checkpoint_path"]), stack)
            s71.save_stage_checkpoint(sel_ckpt_path, stack, {"run": run_name, "epoch": int(sel_row["epoch"]), "config": rcfg})
        else:
            _log(f"[{run_name}] Reusing existing selected checkpoint {sel_ckpt_path}")

        r_sum, r_ps, r_grid = _evaluate_checkpoint_full(tag=run_name, ckpt_path=sel_ckpt_path, **eval_common)
        r_sum["config"] = rcfg
        if hist_path.is_file():
            r_sum["training_history"] = json.loads(hist_path.read_text())
        results[run_name] = r_sum
        per_stim_store[run_name] = r_ps
        grid_cols[run_name] = r_grid

    # 8. Paired stimulus-clustered bootstrap CIs & Holm-Bonferroni p-values vs Parent_76b and R0
    paired_vs_parent: dict[str, Any] = {}
    paired_vs_r0: dict[str, Any] = {}
    p_vs_parent_c2w: dict[str, float] = {}
    p_vs_r0_c2w: dict[str, float] = {}

    for rn in args.runs:
        paired_vs_parent[rn] = {}
        for mkey in ("convnext_2way", "dino_2way", "pixel_r", "ssim", "clip_text_2way"):
            paired_vs_parent[rn][mkey] = paired_stimulus_bootstrap_ci(
                per_stim_store[rn][mkey], per_stim_store["Parent_76b"][mkey]
            )
        p_vs_parent_c2w[rn] = float(paired_vs_parent[rn]["convnext_2way"]["p_two_sided_boot"])

        if "R0" in per_stim_store and rn != "R0":
            paired_vs_r0[rn] = {}
            for mkey in ("convnext_2way", "dino_2way", "pixel_r", "ssim", "clip_text_2way"):
                paired_vs_r0[rn][mkey] = paired_stimulus_bootstrap_ci(
                    per_stim_store[rn][mkey], per_stim_store["R0"][mkey]
                )
            p_vs_r0_c2w[rn] = float(paired_vs_r0[rn]["convnext_2way"]["p_two_sided_boot"])

    holm_parent = holm_bonferroni_adjust(p_vs_parent_c2w)
    holm_r0 = holm_bonferroni_adjust(p_vs_r0_c2w)
    for rn in p_vs_parent_c2w:
        paired_vs_parent[rn]["convnext_2way"]["p_holm"] = float(holm_parent[rn])
    for rn in p_vs_r0_c2w:
        paired_vs_r0[rn]["convnext_2way"]["p_holm"] = float(holm_r0[rn])

    # 9. Render visual comparison grid (sub-01, 12 stratified stimuli) & summary bar chart
    col_names = ["GT", "Parent_76b"] + list(args.runs)
    grid_rows = [[grid_cols[c][r] for c in col_names] for r in range(len(grid_local_pos))]
    row_labels = [f"{r+1:02d} {clean_concepts[grid_local_pos[r]][:14]}" for r in range(len(grid_local_pos))]
    _render_contact_grid(grid_rows, row_labels, col_names, fig_dir / "grid_79_continuation_sub01.jpg", tile=128, quality=92)

    # Summary plot
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), dpi=160)
    plot_runs = ["Parent_76b"] + list(args.runs)
    xr = np.arange(len(plot_runs))
    w = 0.25
    axes[0].bar(xr - w, [results[r]["recon_128_macro"]["convnext_2way"] * 100 for r in plot_runs], width=w, label="ConvNeXt 2-way (%)", color="#1f77b4")
    axes[0].bar(xr, [results[r]["recon_128_macro"]["dino_2way"] * 100 for r in plot_runs], width=w, label="DINO 2-way (%)", color="#ff7f0e")
    axes[0].bar(xr + w, [results[r]["recon_128_macro"]["recon_clip_text_concept_2way"] * 100 for r in plot_runs], width=w, label="Recon CLIP-Text (%)", color="#2ca02c")
    axes[0].axhline(results["Parent_76b"]["recon_128_macro"]["convnext_2way"] * 100, color="#1f77b4", linestyle="--", linewidth=0.8)
    axes[0].set_xticks(xr); axes[0].set_xticklabels(plot_runs)
    axes[0].set_ylabel("2-Way Accuracy (%)"); axes[0].set_ylim(50, 72)
    axes[0].set_title("Stage 7.9B/C Reconstruction Accuracy (128 dev_select, 3 subj × 3 seeds)")
    axes[0].legend(fontsize=8)

    axes[1].bar(xr - w, [results[r]["dev_select_9subj_latent_macro"]["s_cos"] for r in plot_runs], width=w, label="Spatial Cosine", color="#9467bd")
    axes[1].bar(xr, [results[r]["dev_select_9subj_latent_macro"]["dct_mid_r"] for r in plot_runs], width=w, label="DCT Mid-Freq r", color="#d62728")
    axes[1].bar(xr + w, [results[r]["dev_select_9subj_latent_macro"]["dct_high_r"] for r in plot_runs], width=w, label="DCT High-Freq r", color="#8c564b")
    axes[1].set_xticks(xr); axes[1].set_xticklabels(plot_runs)
    axes[1].set_ylabel("Held-Out Correlation / Cosine")
    axes[1].set_title("Spatial Geometry & 15-Mode DCT Improvement")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_79_continuation_summary.png", bbox_inches="tight")
    plt.close(fig)

    report = {
        "schema": "stage7_9_continuation_v1",
        "smoke": bool(args.smoke),
        "zero_sealed_access": True,
        "parent_checkpoint": str(parent_ckpt),
        "eval_cohort_128_digest": strat["selected_ids_digest"],
        "hyperparams": {
            "epochs": max_ep, "batch_size": int(args.batch_size), "train_seed": int(args.train_seed),
            "lr_spatial": float(args.lr_spatial), "lr_global": float(args.lr_global),
            "lr_pool": float(args.lr_pool), "lr_lora": float(args.lr_lora), "lr_affine": float(args.lr_affine),
            "lambda_s_cos": float(args.lambda_s_cos), "lambda_assembled_ang": float(args.lambda_assembled_ang),
            "lambda_dct_bal": float(args.lambda_dct_bal), "lambda_rep": float(args.lambda_rep),
            "g_frac": float(args.g_frac), "s_frac": float(args.s_frac),
        },
        "runs": results,
        "paired_vs_parent_76b": paired_vs_parent,
        "paired_vs_r0_control": paired_vs_r0,
        "wall_seconds": float(time.time() - t0),
    }
    write_json(out_dir / "stage7_9_continuation_report.json", _json_safe(report))
    _log(f"Stage 7.9B/C COMPLETE in {report['wall_seconds']:.1f}s -> {out_dir / 'stage7_9_continuation_report.json'}")


if __name__ == "__main__":
    main()
