#!/usr/bin/env python3
"""Stage 7.3 — Bottleneck diagnosis (7.3a), all-rep mapper on sealed_512 (7.3b),
and dev_select-only hyperparameter checks (7.3c).

Governance rules enforced in code:
1. Matrix frozen: g_frac=0.50, s_frac=1.00, strength=0.20 (from locked Stage 7.2).
2. New sealed 512-image cohort (`sealed_512`) disjoint from train_fit, dev_select,
   dev_calib, and verify_512; evaluated ONCE in 7.3b, NEVER touched by 7.3a or 7.3c.

Thread configuration (REQUIRED; enforced at startup, before torch is imported):
    OPENBLAS_NUM_THREADS=1  OMP_NUM_THREADS=8  MKL_NUM_THREADS=8
Launch:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
      .venv-ubm/bin/python scripts/run_stage7_3.py --all --output-dir /workspace/things-eeg2/stage7_3

Why: the container has a 13.6-core CPU quota on a 128-core host. Unset OMP_NUM_THREADS
defaults to the host core count, and OpenBLAS then oversubscribes the quota (thread
thrashing: 1600%+ CPU with GPU idle, no progress). Pinning OMP_NUM_THREADS=1 instead
serialized the CPU-side `score_decoded_images_stage71` (SSIM, pooling, residual math
run on CPU tensors), giving ~90 s/unit. OMP=8 restored parallel CPU scoring and
halved unit time to ~45 s with the GPU at 92-100%. Neither was a GPU or I/O problem.
"""

from __future__ import annotations

import os as _os

_REQUIRED_THREAD_ENV = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8"}
_thread_env_problems = [
    f"{k}={_os.environ.get(k)!r} (required {v!r})"
    for k, v in _REQUIRED_THREAD_ENV.items()
    if _os.environ.get(k) != v
]
if _thread_env_problems:
    raise SystemExit("Refusing to start; thread env mismatch: " + "; ".join(_thread_env_problems))

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from safetensors.torch import load_file as load_safetensors_pt
from safetensors.torch import save_file as save_safetensors_pt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_stage7_05_feasibility as s705  # noqa: E402
import run_stage7_1_unified_base as s71  # noqa: E402
from mindseye.cache import atomic_path, digest, write_json  # noqa: E402
from mindseye.generation.recovery_rae import RecoveryRAE  # noqa: E402
from mindseye.stage5_ubm import ClipLoss, TargetStandardScaler  # noqa: E402
from mindseye.stage6_1_dino import CanonicalDINOLoss  # noqa: E402
from mindseye.stage6_2_rae import (  # noqa: E402
    DiskStreamingSubjectEEGStore,
    derange_by_image_id,
    load_a0_ubm_for_reconstruction_lora,
    load_subject_affine_checkpoint,
    set_ubm_lora_trainable,
    verify_and_reshape_ubm_tokens,
    verify_ubm_lora_freeze_contract,
)
from mindseye.stage6_protocol import verify_tensor_cache_sha256  # noqa: E402
from mindseye.stage7_05_dit import (  # noqa: E402
    load_rae_base_dit_and_stats,
    verify_base_rae_dit_compatibility,
)
from mindseye.stage7_1_unified_base import (  # noqa: E402
    STAGE7_1_SEEDS,
    STAGE7_1_TRAIN_SUBJECTS,
    STAGE7_1_TRANSFER_SUBJECTS,
    ConvNeXtEvaluator,
    GlobalToSpatialBaseMapper,
    UnifiedBaseDualHead,
    aggregate_multiseed_per_stimulus,
    assert_recomposition_parity,
    build_stage68_verify_512_ids,
    compute_multisubject_paired_cis,
    config_digest,
    freeze_module,
    load_digest_checkpoint,
    load_stage71_base_bank,
    partition_mapper_holdout_ids,
    reconstruct_canonical_stage71_splits,
    reconstruct_native_base_latent,
    save_digest_checkpoint,
    score_decoded_images_stage71,
    select_posthoc_guarded_checkpoint,
)
from mindseye.stage7_2_dual_teacher import (  # noqa: E402
    STAGE7_2_CLIP_DIM,
    STAGE7_2_DEFAULT_LAMBDA,
    build_or_load_stage72_clip_bank,
)
from mindseye.stage7_3_bottleneck import (  # noqa: E402
    audit_ridge_alpha_curve,
    build_stage73_sealed_512_ids,
    collect_mapper_holdout_observations,
    compute_error_amplification,
    compute_latent_error_metrics,
    decide_mapper_all_reps_adoption,
    decide_stage74_vs_75_priority,
    fit_oracle_gt_l06_to_l12_mapper,
)
from mindseye.stage7_predictability import RIDGE_ALPHAS  # noqa: E402
from mindseye.stage7_targets import _load_rgb_batch  # noqa: E402

DEFAULT_S72_DIR = Path("/workspace/things-eeg2/stage7_2_dual_teacher")
DEFAULT_OUTPUT_DIR = Path("/workspace/things-eeg2/stage7_3")
LOCKED_G_FRAC = 0.50
LOCKED_S_FRAC = 1.00
LOCKED_STRENGTH = 0.20


def _log(msg: str) -> None:
    print(f"[Stage7.3] {msg}", flush=True)


def _ensure_native_16x16_cache(
    *,
    rae_base: RecoveryRAE,
    image_paths: Mapping[str, str],
    image_ids: Sequence[str],
    cache_path: Path,
    device: torch.device,
    batch_size: int = 32,
) -> torch.Tensor:
    """Compute or load digest-verified native 16x16 Base RAE latents for `image_ids`."""
    ids = [str(i) for i in image_ids]
    meta_path = cache_path.with_suffix(".json")
    expected = config_digest(
        {
            "schema": "stage7_3_native_16x16_v1",
            "ids_digest": digest(ids),
            "n": len(ids),
            "rae_model_id": str(getattr(rae_base, "model_id", "nyu-visionx/RAE-dinov2-wReg-base-ViTXL-n08")),
        }
    )
    if cache_path.is_file() and meta_path.is_file():
        meta = load_digest_checkpoint(meta_path, expected)
        if meta is not None:
            return load_safetensors_pt(str(cache_path), device="cpu")["native_16x16"].float()

    buf = torch.empty((len(ids), 768, 16, 16), dtype=torch.float16)
    with torch.no_grad():
        for start in range(0, len(ids), int(batch_size)):
            end = min(start + int(batch_size), len(ids))
            paths = [Path(image_paths[iid]) for iid in ids[start:end]]
            rgb = _load_rgb_batch(paths).to(device=device, dtype=torch.float32)
            z = rae_base._encode_rgb(rgb).float().to(dtype=torch.float16).cpu()
            buf[start:end] = z
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(cache_path) as tmp:
        save_safetensors_pt({"native_16x16": buf.contiguous()}, str(tmp))
    save_digest_checkpoint(meta_path, expected, {"n": len(ids), "ids_digest": digest(ids)})
    return buf.float()


def _select_eval_observations_dev_select(
    *,
    stack: s71.NeuralStack,
    train_subjects: Sequence[str],
    sel_ids: Sequence[str],
    bank: Mapping[str, Any],
    scaler6: TargetStandardScaler,
) -> dict[str, Any]:
    """Deterministic `dev_select` mapper validation set (matches Stage 7.1/7.2 Phase D exactly)."""
    sel_sorted = sorted(set(str(i) for i in sel_ids))
    pred_rows: list[torch.Tensor] = []
    sel_image_ids: list[str] = []
    sel_subjects: list[str] = []
    for iid in sel_sorted:
        chosen: str | None = None
        for subj in train_subjects:
            if iid in stack.rows[subj].sel_by_id:
                chosen = subj
                break
        if chosen is None:
            continue
        out = stack.predict_by_id(
            chosen, "val_multirep_x", stack.rows[chosen].sel_by_id, [iid], mode="first"
        )
        pred_rows.append(scaler6.inverse_transform(out["reg"])[0])
        sel_image_ids.append(iid)
        sel_subjects.append(chosen)
    if not pred_rows:
        raise RuntimeError("No dev_select observations available for mapper validation")
    bi = [bank["id_to_idx"][i] for i in sel_image_ids]
    return {
        "pred_sem_sel": torch.stack(pred_rows, dim=0),
        "gt_l06_sel": bank["l06_global"][bi],
        "y_g_sel": bank["l12_global"][bi],
        "y_s_sel": bank["l12_spatial_4x4"][bi],
        "sel_image_ids": sel_image_ids,
        "sel_subjects": sel_subjects,
    }


# ---------------------------------------------------------------------------
# Stage 7.3a — Bottleneck diagnosis (dev_calib only; no new encoder training)
# ---------------------------------------------------------------------------


def run_stage73a_bottleneck(
    *,
    args: argparse.Namespace,
    stack: s71.NeuralStack,
    decoder: s71.BaseDecoder,
    rae_base: RecoveryRAE,
    mapper_72: GlobalToSpatialBaseMapper,
    scaler6: TargetStandardScaler,
    bank: Mapping[str, Any],
    image_paths: Mapping[str, str],
    mu_rgb: torch.Tensor,
    cn_eval: ConvNeXtEvaluator,
    train_subjects: Sequence[str],
    mapper_holdout_ids: Sequence[str],
    sel_ids: Sequence[str],
    cal_ids: Sequence[str],
    readout_train_ids: Sequence[str],
    out_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """7.3a: Full latent + decoded error attribution isolating encoder vs mapper vs decoder."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    cal_sorted = sorted(set(str(i) for i in cal_ids))
    if args.smoke:
        cal_sorted = cal_sorted[:16]
    bi_cal = [bank["id_to_idx"][i] for i in cal_sorted]
    gt_l06_cal = bank["l06_global"][bi_cal].float()
    gt_l12_g_cal = bank["l12_global"][bi_cal].float()
    gt_l12_s_cal = bank["l12_spatial_4x4"][bi_cal].float()
    pos_mean = bank["l12_train_position_mean"].float()

    bi_tr = [bank["id_to_idx"][i] for i in sorted(set(readout_train_ids)) if i in bank["id_to_idx"]]
    l06_tr_mean = bank["l06_global"][bi_tr].float().mean(dim=0, keepdim=True)
    l12_g_tr_mean = bank["l12_global"][bi_tr].float().mean(dim=0, keepdim=True)

    # Fit clean-input oracle ridge (GT L06 -> GT L12) on mapper_holdout unique images
    holdout_u = sorted(set(str(i) for i in mapper_holdout_ids) & set(bank["id_to_idx"].keys()))
    sel_u = sorted(set(str(i) for i in sel_ids) & set(bank["id_to_idx"].keys()))
    if args.smoke:
        holdout_u = holdout_u[:64]
        sel_u = sel_u[:32]
    bi_h = [bank["id_to_idx"][i] for i in holdout_u]
    bi_s = [bank["id_to_idx"][i] for i in sel_u]
    oracle_gt_mapper, oracle_gt_meta = fit_oracle_gt_l06_to_l12_mapper(
        gt_l06_train=bank["l06_global"][bi_h],
        train_image_ids=holdout_u,
        y_l12_global_train=bank["l12_global"][bi_h],
        y_l12_spatial4_train=bank["l12_spatial_4x4"][bi_h],
        gt_l06_select=bank["l06_global"][bi_s],
        y_l12_global_select=bank["l12_global"][bi_s],
        y_l12_spatial4_select=bank["l12_spatial_4x4"][bi_s],
        train_position_mean=pos_mean,
        alphas=RIDGE_ALPHAS,
        n_oof_folds=5 if not args.smoke else 2,
        seed=int(args.train_seed),
        device=device,
    )
    _log(
        f"7.3a oracle GT L06->L12 ridge: alpha_g={oracle_gt_meta['best_global_alpha']} "
        f"alpha_s={oracle_gt_meta['best_spatial_alpha']} "
        f"dev_g_cos={oracle_gt_meta['dev_select_global_cos']:.4f} "
        f"dev_s_cos={oracle_gt_meta['dev_select_spatial_4x4_cos']:.4f}"
    )

    # Unscaled latent-space attribution across ALL train subjects on dev_calib (n=1,144)
    g_clean_neural, s_clean_neural = mapper_72.predict_components(gt_l06_cal)
    g_clean_oracle, s_clean_oracle = oracle_gt_mapper.predict_components(gt_l06_cal)

    oracle_l12_g_metrics = compute_latent_error_metrics(g_clean_oracle, gt_l12_g_cal, train_mean=l12_g_tr_mean)
    oracle_l12_s_metrics = compute_latent_error_metrics(s_clean_oracle, gt_l12_s_cal)
    neural_clean_l12_g_metrics = compute_latent_error_metrics(g_clean_neural, gt_l12_g_cal, train_mean=l12_g_tr_mean)
    neural_clean_l12_s_metrics = compute_latent_error_metrics(s_clean_neural, gt_l12_s_cal)

    latent_by_mode: dict[str, Any] = {}
    for mode in ("first", "avg"):
        per_subj_g: dict[str, Any] = {}
        per_subj_s: dict[str, Any] = {}
        for subj in train_subjects:
            if subj not in stack.rows:
                continue
            rows = stack.rows[subj]
            present = [i for i in cal_sorted if i in rows.cal_by_id]
            if len(present) != len(cal_sorted):
                continue
            reg_std = stack.predict_by_id(subj, "val_multirep_x", rows.cal_by_id, present, mode=mode)["reg"]
            pred_l06 = scaler6.inverse_transform(reg_std).float().cpu()
            g_pred, s_pred = mapper_72.predict_components(pred_l06)
            per_subj_g[subj] = compute_error_amplification(
                pred_l06=pred_l06,
                gt_l06=gt_l06_cal,
                pred_l12_from_pred=g_pred,
                pred_l12_from_gt=g_clean_neural,
                gt_l12=gt_l12_g_cal,
                l06_train_mean=l06_tr_mean,
                l12_train_mean=l12_g_tr_mean,
            )
            per_subj_s[subj] = compute_error_amplification(
                pred_l06=pred_l06,
                gt_l06=gt_l06_cal,
                pred_l12_from_pred=s_pred,
                pred_l12_from_gt=s_clean_neural,
                gt_l12=gt_l12_s_cal,
                l06_train_mean=l06_tr_mean,
                l12_train_mean=None,
            )

        def _macro_dict(d_by_s: Mapping[str, Mapping[str, Any]], subkey: str) -> dict[str, float]:
            subs = list(d_by_s.keys())
            if not subs:
                return {}
            out: dict[str, float] = {}
            sample = d_by_s[subs[0]][subkey]
            for k, v in sample.items():
                if isinstance(v, (int, float)):
                    out[k] = float(np.mean([d_by_s[s][subkey][k] for s in subs]))
            return out

        latent_by_mode[mode] = {
            "n_subjects": len(per_subj_g),
            "n_images": len(cal_sorted),
            "l06_pred_vs_gt_macro": _macro_dict(per_subj_g, "l06_pred_vs_gt"),
            "l12_global_e2e_vs_gt_macro": _macro_dict(per_subj_g, "l12_e2e_vs_gt"),
            "l12_global_decomposition_macro": _macro_dict(per_subj_g, "decomposition"),
            "l12_spatial_e2e_vs_gt_macro": _macro_dict(per_subj_s, "l12_e2e_vs_gt"),
            "l12_spatial_decomposition_macro": _macro_dict(per_subj_s, "decomposition"),
            "per_subject_l12_global": {
                s: {
                    "l06_cos": per_subj_g[s]["l06_pred_vs_gt"]["centered_cosine"],
                    "l06_r2": per_subj_g[s]["l06_pred_vs_gt"]["r2_total"],
                    "l12_g_cos": per_subj_g[s]["l12_e2e_vs_gt"]["centered_cosine"],
                    "l12_g_r2": per_subj_g[s]["l12_e2e_vs_gt"]["r2_total"],
                    "l12_s_cos": per_subj_s[s]["l12_e2e_vs_gt"]["centered_cosine"],
                    "operator_gain_g": per_subj_g[s]["decomposition"]["operator_gain_frobenius"],
                    "share_mapper_clean_g": per_subj_g[s]["decomposition"]["share_mapper_clean"],
                    "share_propagated_enc_g": per_subj_g[s]["decomposition"]["share_propagated_encoder"],
                }
                for s in per_subj_g
            },
        }

    # Decoded image-space attribution on deterministic 128-image dev_calib cohort (matches Phase D diag)
    n_diag = min(128, len(cal_sorted))
    rng = np.random.default_rng(int(args.split_seed))
    pick = sorted(rng.choice(len(cal_sorted), size=n_diag, replace=False).tolist())
    diag_ids = [cal_sorted[i] for i in pick]
    if args.smoke:
        diag_ids = diag_ids[: min(8, len(diag_ids))]
    bi_d = [bank["id_to_idx"][i] for i in diag_ids]
    gt_rgb = s71.load_gt_rgb_256(image_paths, diag_ids)
    gt_cn = cn_eval.encode_rgb_tensors(gt_rgb)
    z_exact = _ensure_native_16x16_cache(
        rae_base=rae_base,
        image_paths=image_paths,
        image_ids=diag_ids,
        cache_path=out_dir / "dev_calib_diag128_native.safetensors",
        device=device,
    )
    z_gt_recomp = reconstruct_native_base_latent(
        bank["l12_global"][bi_d], bank["l12_spatial_4x4"][bi_d], pos_mean, global_scale=1.0, spatial_scale=1.0
    )

    amp72 = mapper_72.metadata["amplitude_calibration"]
    g_lock_72 = float(amp72["global_scale_uncapped"]) * LOCKED_G_FRAC
    s_lock_72 = float(amp72["spatial_scale_uncapped"]) * LOCKED_S_FRAC

    # Clean-input GT L06 through oracle GT ridge (unscaled 1.0/1.0 AND calibrated)
    z_gt_l06_oracle_unscaled, _, _ = oracle_gt_mapper.predict_native_latent(
        bank["l06_global"][bi_d], global_scale=1.0, spatial_scale=1.0
    )
    # Clean-input GT L06 through Stage 7.2 neural ridge (both unscaled 1.0/1.0 and locked scale)
    z_gt_l06_neural_unscaled, _, _ = mapper_72.predict_native_latent(
        bank["l06_global"][bi_d], global_scale=1.0, spatial_scale=1.0
    )
    z_gt_l06_neural_locked, _, _ = mapper_72.predict_native_latent(
        bank["l06_global"][bi_d], global_scale=g_lock_72, spatial_scale=s_lock_72
    )

    pilot = "sub-01" if "sub-01" in stack.rows else train_subjects[0]
    z_pred_first_locked = s71.neural_latents(
        stack, mapper_72, scaler6, pilot, stack.rows[pilot].cal_by_id, diag_ids,
        mode="first", global_scale=g_lock_72, spatial_scale=s_lock_72,
    )
    z_pred_avg_locked = s71.neural_latents(
        stack, mapper_72, scaler6, pilot, stack.rows[pilot].cal_by_id, diag_ids,
        mode="avg", global_scale=g_lock_72, spatial_scale=s_lock_72,
    )

    conditions = {
        "1_gt_l12_exact_rae_oracle": z_exact,
        "2_gt_l12_decomp_recomp": z_gt_recomp,
        "3_gt_l06_through_oracle_gt_ridge_unscaled": z_gt_l06_oracle_unscaled,
        "4_gt_l06_through_72_ridge_unscaled": z_gt_l06_neural_unscaled,
        "5_gt_l06_through_72_ridge_locked_scale": z_gt_l06_neural_locked,
        "6_pred_l06_first_through_72_ridge_locked": z_pred_first_locked,
        "7_pred_l06_avg_through_72_ridge_locked": z_pred_avg_locked,
    }
    seed0 = int(args.seeds[0])
    decoded_table: dict[str, Any] = {}
    for cname, z in conditions.items():
        decoded_table[cname] = {}
        for st in (0.0, LOCKED_STRENGTH):
            sk = f"s_{st:.2f}"
            dec = decoder.decode(z, strength=float(st), seed=seed0)
            summ, _, _ = score_decoded_images_stage71(dec, gt_rgb, mu_rgb, gt_cn, diag_ids, cn_eval)
            lcos = s71._latent_component_cosines(z, z_exact, pos_mean)
            decoded_table[cname][sk] = {
                **{k: float(v) for k, v in summ.items()},
                **lcos,
            }
            _log(
                f"7.3a decoded {cname} ({sk}): c2w={summ['convnext_2way']:.4f} "
                f"pix_r={summ['pixel_residual_pearson_r']:.4f} ssim={summ['ssim']:.4f} "
                f"g_cos={lcos['global_cosine']:.4f}"
            )

    decision = decide_stage74_vs_75_priority(
        oracle_c2w=decoded_table["1_gt_l12_exact_rae_oracle"]["s_0.00"]["convnext_2way"],
        gt_l06_neural_mapper_c2w=decoded_table["5_gt_l06_through_72_ridge_locked_scale"][f"s_{LOCKED_STRENGTH:.2f}"]["convnext_2way"],
        gt_l06_oracle_mapper_c2w=decoded_table["3_gt_l06_through_oracle_gt_ridge_unscaled"][f"s_{LOCKED_STRENGTH:.2f}"]["convnext_2way"],
        pred_l06_neural_mapper_c2w=decoded_table["6_pred_l06_first_through_72_ridge_locked"][f"s_{LOCKED_STRENGTH:.2f}"]["convnext_2way"],
        l06_centered_cos=latent_by_mode["first"]["l06_pred_vs_gt_macro"]["centered_cosine"],
        l12_clean_centered_cos=neural_clean_l12_g_metrics["centered_cosine"],
        l12_e2e_centered_cos=latent_by_mode["first"]["l12_global_e2e_vs_gt_macro"]["centered_cosine"],
    )

    payload = {
        "stage": "7.3a_bottleneck",
        "split_used": "dev_calib (zero overlap with verify_512 or sealed_512)",
        "wall_seconds": round(time.time() - t0, 1),
        "pilot_subject_decoded": pilot,
        "diag_n_images": len(diag_ids),
        "diag_ids_digest": digest(diag_ids),
        "locked_72_scales": {"g": g_lock_72, "s": s_lock_72, "strength": LOCKED_STRENGTH},
        "oracle_gt_ridge_meta": {
            "best_global_alpha": oracle_gt_meta["best_global_alpha"],
            "best_spatial_alpha": oracle_gt_meta["best_spatial_alpha"],
            "dev_select_global_cos": oracle_gt_meta["dev_select_global_cos"],
            "dev_select_spatial_4x4_cos": oracle_gt_meta["dev_select_spatial_4x4_cos"],
            "l12_global_dev_calib": oracle_l12_g_metrics,
            "l12_spatial_dev_calib": oracle_l12_s_metrics,
        },
        "neural_mapper_72_clean_input_dev_calib": {
            "l12_global": neural_clean_l12_g_metrics,
            "l12_spatial": neural_clean_l12_s_metrics,
        },
        "latent_attribution_9subj_dev_calib": latent_by_mode,
        "decoded_attribution_dev_calib_128": decoded_table,
        "priority_decision": decision,
    }
    write_json(out_dir / "73a_bottleneck.json", payload)
    _log(f"7.3a complete in {payload['wall_seconds']}s -> verdict={decision['verdict']} next={decision['recommended_next_stage']}")
    return payload


# ---------------------------------------------------------------------------
# Stage 7.3b — All-repetition mapper training + ONCE sealed_512 evaluation
# ---------------------------------------------------------------------------


def _eval_mapper_on_sealed_cohort(
    *,
    tag: str,
    args: argparse.Namespace,
    stack: s71.NeuralStack,
    decoder: s71.BaseDecoder,
    mapper: GlobalToSpatialBaseMapper,
    scaler6: TargetStandardScaler,
    bank: Mapping[str, Any],
    gt: torch.Tensor,
    gt_cn: torch.Tensor,
    oracle_z: torch.Tensor,
    mu_rgb: torch.Tensor,
    cn_eval: ConvNeXtEvaluator,
    cohort: Sequence[str],
    g_scale: float,
    s_scale: float,
    strength: float,
    units_dir: Path,
    grid_subject: str,
    latent_fn: Any | None = None,
) -> dict[str, Any]:
    """Decode & score one mapper on `cohort` across all train + transfer subjects (digest-resumable).

    `latent_fn(subject, by_id, ids, mode, g_scale, s_scale) -> z_native` overrides the default
    mapper path (Stage 7.4D passes its spatial-head readout; 7.3 callers leave it None).
    """
    if latent_fn is None:
        def latent_fn(subject, by_id, ids, mode, g, s):  # noqa: E306
            return s71.neural_latents(
                stack, mapper, scaler6, subject, by_id, ids, mode=mode, global_scale=g, spatial_scale=s
            )
    seeds = [int(s) for s in args.seeds]
    if args.smoke:
        seeds = seeds[:1]
    units_dir.mkdir(parents=True, exist_ok=True)
    cohort_dig = digest(list(cohort))
    mapper_dig = config_digest(
        {
            "tag": tag,
            "n_obs": int(mapper.metadata.get("n_observations", 0)),
            "alpha_g": float(mapper.metadata.get("best_global_alpha", 0.0)),
            "alpha_s": float(mapper.metadata.get("best_spatial_alpha", 0.0)),
            "g": float(g_scale),
            "s": float(s_scale),
            "strength": float(strength),
        }
    )

    train_subjects = [s for s in stack.rows if stack.rows[s].is_train]
    transfer_subjects = [s for s in stack.rows if not stack.rows[s].is_train]
    regimes: dict[str, dict[str, Any]] = {}
    grid_rgb: dict[str, torch.Tensor] = {}

    def _score(dec: torch.Tensor) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        s_, p_, _ = score_decoded_images_stage71(dec, gt, mu_rgb, gt_cn, list(cohort), cn_eval)
        return s_, p_

    def _load_or_run(subject: str, regime: str, seed: int, strength_u: float, run_fn):
        dig = config_digest(
            {
                "schema": "stage7_3b_unit_v1",
                "mapper": mapper_dig,
                "subject": subject,
                "regime": regime,
                "seed": int(seed),
                "cohort": cohort_dig,
                "strength": float(strength_u),
            }
        )
        up = units_dir / f"{tag}_{subject}_{regime}_{seed}.json"
        cached = load_digest_checkpoint(up, dig)
        if cached is not None and "summary" in cached and "per_image" in cached:
            per = {k: np.asarray(v, dtype=np.float64) for k, v in cached["per_image"].items()}
            return dict(cached["summary"]), per
        summ, per = run_fn()
        save_digest_checkpoint(
            up,
            dig,
            {
                "summary": {k: float(v) for k, v in summ.items()},
                "per_image": {k: np.asarray(v, dtype=np.float64).tolist() for k, v in per.items()},
            },
        )
        return summ, per

    def _record(regime: str, subj: str, per_seed: list[tuple[dict[str, float], dict[str, np.ndarray]]]) -> dict[str, float]:
        summaries = [p[0] for p in per_seed]
        mean_summary = {k: float(np.mean([s[k] for s in summaries])) for k in summaries[0]}
        agg = aggregate_multiseed_per_stimulus([p[1] for p in per_seed])
        regimes.setdefault(regime, {})[subj] = {
            "summary": mean_summary,
            "per_image": agg,
            "n_seeds": len(per_seed),
        }
        return mean_summary

    for subj in list(stack.rows.keys()):
        rows = stack.rows[subj]
        missing = [i for i in cohort if i not in rows.ev_by_id]
        if missing:
            if subj in transfer_subjects:
                _log(f"7.3b [{tag}] skip {subj}: {len(missing)} sealed ids missing")
                continue
            raise RuntimeError(f"{subj}: {len(missing)} sealed_512 ids missing from ev_by_id")

        for mode in ("first", "avg"):
            mtag = f"neural_{mode}"
            z = latent_fn(subj, rows.ev_by_id, cohort, mode, g_scale, s_scale)
            pre_cos = s71._latent_component_cosines(z, oracle_z, bank["l12_train_position_mean"])

            def _run_s0(_z=z, _subj=subj, _mtag=mtag):
                dec0 = decoder.decode(_z, strength=0.0, seed=seeds[0])
                if _subj == grid_subject:
                    grid_rgb[f"{_mtag}_s0"] = dec0
                return _score(dec0)

            s0, p0 = _load_or_run(subj, f"{mtag}_s0", seeds[0], 0.0, _run_s0)
            _record(f"{mtag}_s0", subj, [(s0, p0)])

            lock_runs, shuf_runs = [], []
            for sd_ in seeds:
                def _run_lock(_z=z, _sd=sd_, _subj=subj, _mtag=mtag):
                    dec = decoder.decode(_z, strength=strength, seed=_sd)
                    if _subj == grid_subject and _sd == seeds[0]:
                        grid_rgb[f"{_mtag}_locked"] = dec
                    return _score(dec)

                def _run_shuf(_z=z, _sd=sd_, _subj=subj, _mtag=mtag):
                    perm = derange_by_image_id(list(cohort), seed=_sd)
                    dec_sh = decoder.decode(_z[perm], strength=strength, seed=_sd)
                    if _subj == grid_subject and _sd == seeds[0]:
                        grid_rgb[f"{_mtag}_shuffled"] = dec_sh
                    return _score(dec_sh)

                lock_runs.append(_load_or_run(subj, f"{mtag}_locked", sd_, strength, _run_lock))
                shuf_runs.append(_load_or_run(subj, f"{mtag}_shuffled", sd_, strength, _run_shuf))

            lock_m = _record(f"{mtag}_locked", subj, lock_runs)
            shuf_m = _record(f"{mtag}_shuffled", subj, shuf_runs)
            regimes[f"{mtag}_locked"][subj]["pre_diffusion_cosines"] = pre_cos
            _log(
                f"7.3b [{tag}] {subj} {mtag}: s0={s0['convnext_2way']:.4f} "
                f"locked={lock_m['convnext_2way']:.4f} (pix={lock_m['pixel_residual_pearson_r']:.3f}) "
                f"shuf={shuf_m['convnext_2way']:.4f}"
            )
            del z

    # Ensure grid_subject RGBs exist even if loaded from cache
    if f"neural_first_locked" not in grid_rgb and grid_subject in stack.rows:
        z_g = latent_fn(grid_subject, stack.rows[grid_subject].ev_by_id, cohort, "first", g_scale, s_scale)
        grid_rgb["neural_first_locked"] = decoder.decode(z_g, strength=strength, seed=seeds[0])
        perm0 = derange_by_image_id(list(cohort), seed=seeds[0])
        grid_rgb["neural_first_shuffled"] = decoder.decode(z_g[perm0], strength=strength, seed=seeds[0])

    def _macro(regime: str, subs: Sequence[str]) -> dict[str, float]:
        use = [s for s in subs if s in regimes.get(regime, {})]
        if not use:
            return {}
        return {
            k: float(np.mean([regimes[regime][s]["summary"][k] for s in use]))
            for k in regimes[regime][use[0]]["summary"]
        }

    summary = {
        r: {
            "train_macro": _macro(r, train_subjects),
            "transfer": {s: regimes[r][s]["summary"] for s in transfer_subjects if s in regimes[r]},
            "per_subject": {s: regimes[r][s]["summary"] for s in regimes[r]},
        }
        for r in regimes
    }
    return {"regimes": regimes, "summary": summary, "grid_rgb": grid_rgb}


def run_stage73b_all_reps_sealed(
    *,
    args: argparse.Namespace,
    stack: s71.NeuralStack,
    decoder: s71.BaseDecoder,
    rae_base: RecoveryRAE,
    mapper_72: GlobalToSpatialBaseMapper,
    scaler6: TargetStandardScaler,
    bank: Mapping[str, Any],
    clip_bank: Any,
    scaler_clip: TargetStandardScaler,
    subj_data: Mapping[str, Any],
    image_paths: Mapping[str, str],
    mu_rgb: torch.Tensor,
    cn_eval: ConvNeXtEvaluator,
    train_subjects: Sequence[str],
    readout_train_ids: Sequence[str],
    mapper_holdout_ids: Sequence[str],
    sel_ids: Sequence[str],
    ev_ids: Sequence[str],
    sealed_pack: Mapping[str, Any],
    out_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """7.3b: Fit mapper_all_reps on mapper_holdout (all trials), audit ridge alpha,
    and run ONCE sealed_512 evaluation comparing mapper_all_reps vs mapper_first_trial."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    holdout = sorted(set(str(i) for i in mapper_holdout_ids))
    sel_sorted = sorted(set(str(i) for i in sel_ids))
    cohort = list(sealed_pack["sealed_512_ids"])
    grid_12_ids = list(sealed_pack["sealed_cohort_12_ids"])
    if args.smoke:
        holdout = holdout[:32]
        sel_sorted = sel_sorted[:16]
        cohort = cohort[:16]
        grid_12_ids = cohort[: min(12, len(cohort))]

    subj_img_to_trials = {s: stack.rows[s].train_img_to_trials for s in train_subjects if s in stack.rows}

    def _predict_fn(subj: str, row_indices: Sequence[int]) -> torch.Tensor:
        return stack.predict_rows(subj, "train_x", row_indices, batch_size=256)["reg"]

    obs_first = collect_mapper_holdout_observations(
        train_subjects=train_subjects,
        mapper_holdout_ids=holdout,
        subj_train_img_to_trials=subj_img_to_trials,
        predict_rows_fn=_predict_fn,
        inverse_transform_fn=scaler6.inverse_transform,
        mode="first_trial",
    )
    obs_all = collect_mapper_holdout_observations(
        train_subjects=train_subjects,
        mapper_holdout_ids=holdout,
        subj_train_img_to_trials=subj_img_to_trials,
        predict_rows_fn=_predict_fn,
        inverse_transform_fn=scaler6.inverse_transform,
        mode="all_reps",
    )
    _log(
        f"7.3b mapper_holdout coverage: first_trial obs={obs_first['n_observations']} "
        f"(eff_n={obs_first['effective_sample_size']:.1f}) | "
        f"all_reps obs={obs_all['n_observations']} (eff_n={obs_all['effective_sample_size']:.1f}, "
        f"mean_reps={obs_all['mean_reps_per_subj_image']:.2f}x, hist={obs_all['rep_multiplicity_histogram']})"
    )

    sel_pack = _select_eval_observations_dev_select(
        stack=stack, train_subjects=train_subjects, sel_ids=sel_sorted, bank=bank, scaler6=scaler6
    )

    bi_all = [bank["id_to_idx"][i] for i in obs_all["image_ids"]]
    y_g_all = bank["l12_global"][bi_all]
    y_s_all = bank["l12_spatial_4x4"][bi_all]

    mapper_all_reps, meta_all = GlobalToSpatialBaseMapper.fit_prediction_aware(
        pred_sem_train_oof=obs_all["pred_sem"],
        train_image_ids=obs_all["image_ids"],
        y_l12_global_train=y_g_all,
        y_l12_spatial4_train=y_s_all,
        pred_sem_select=sel_pack["pred_sem_sel"],
        y_l12_global_select=sel_pack["y_g_sel"],
        y_l12_spatial4_select=sel_pack["y_s_sel"],
        train_position_mean=bank["l12_train_position_mean"],
        alphas=RIDGE_ALPHAS,
        n_oof_folds=5 if not args.smoke else 2,
        seed=int(args.train_seed),
        device=device,
        provenance_note="nested_oof_on_mapper_holdout_neural_reg_all_repetitions",
        sample_weights=obs_all["sample_weights"],
    )
    n_chk = min(8, int(obs_all["pred_sem"].shape[0]))
    z_chk, g_chk, s_chk = mapper_all_reps.predict_native_latent(
        obs_all["pred_sem"][:n_chk], global_scale=1.0, spatial_scale=1.0
    )
    assert_recomposition_parity(g_chk, s_chk, mapper_all_reps.train_position_mean, z_chk)
    meta_all["recomposition_parity_ok"] = True
    meta_all["per_subject_coverage"] = obs_all["per_subject_coverage"]
    meta_all["rep_multiplicity_histogram"] = obs_all["rep_multiplicity_histogram"]
    meta_all["mean_reps_per_subj_image"] = obs_all["mean_reps_per_subj_image"]
    meta_all["n_subject_image_pairs"] = obs_all["n_subject_image_pairs"]
    meta_all["saved"] = mapper_all_reps.save(out_dir / "mapper_all_reps")
    write_json(out_dir / "mapper_all_reps_summary.json", meta_all)

    # 7.3c ridge alpha curve audit on dev_select (for both first_trial and all_reps!)
    bi_first = [bank["id_to_idx"][i] for i in obs_first["image_ids"]]
    alpha_audit = {
        "first_trial": audit_ridge_alpha_curve(
            pred_sem_train=obs_first["pred_sem"],
            train_image_ids=obs_first["image_ids"],
            y_l12_global_train=bank["l12_global"][bi_first],
            y_l12_spatial4_train=bank["l12_spatial_4x4"][bi_first],
            pred_sem_select=sel_pack["pred_sem_sel"],
            y_l12_global_select=sel_pack["y_g_sel"],
            y_l12_spatial4_select=sel_pack["y_s_sel"],
            sample_weights=obs_first["sample_weights"],
            n_oof_folds=5 if not args.smoke else 2,
            seed=int(args.train_seed),
            device=device,
        ),
        "all_reps": audit_ridge_alpha_curve(
            pred_sem_train=obs_all["pred_sem"],
            train_image_ids=obs_all["image_ids"],
            y_l12_global_train=y_g_all,
            y_l12_spatial4_train=y_s_all,
            pred_sem_select=sel_pack["pred_sem_sel"],
            y_l12_global_select=sel_pack["y_g_sel"],
            y_l12_spatial4_select=sel_pack["y_s_sel"],
            sample_weights=obs_all["sample_weights"],
            n_oof_folds=5 if not args.smoke else 2,
            seed=int(args.train_seed),
            device=device,
        ),
    }
    write_json(out_dir / "73c_ridge_alpha_audit.json", alpha_audit)
    _log(
        f"7.3b all_reps mapper: alpha_g={meta_all['best_global_alpha']} alpha_s={meta_all['best_spatial_alpha']} "
        f"dev_g_cos={meta_all['dev_select_global_cos']:.4f} dev_s_cos={meta_all['dev_select_spatial_4x4_cos']:.4f} "
        f"unc_g={meta_all['amplitude_calibration']['global_scale_uncapped']:.4f} "
        f"unc_s={meta_all['amplitude_calibration']['spatial_scale_uncapped']:.4f}"
    )

    # ---- Sealed 512 evaluation (ONCE!) ----
    gt = s71.load_gt_rgb_256(image_paths, cohort)
    gt_cn = cn_eval.encode_rgb_tensors(gt)
    oracle_z = _ensure_native_16x16_cache(
        rae_base=rae_base,
        image_paths=image_paths,
        image_ids=cohort,
        cache_path=out_dir / "sealed_512_native.safetensors",
        device=device,
    )
    seeds = [int(s) for s in args.seeds]
    if args.smoke:
        seeds = seeds[:1]
    oracle_dec = decoder.decode(oracle_z, strength=0.0, seed=seeds[0])
    oracle_summ, _, _ = score_decoded_images_stage71(oracle_dec, gt, mu_rgb, gt_cn, cohort, cn_eval)
    _log(f"7.3b sealed_512 Oracle (GT L12 -> RAE, s=0): c2w={oracle_summ['convnext_2way']:.4f} pix={oracle_summ['pixel_residual_pearson_r']:.3f} ssim={oracle_summ['ssim']:.3f}")

    # Ridge comparator on sealed_512
    ridge_regimes: dict[str, Any] = {}
    grid_subject = train_subjects[0]
    ridge_grid_rgb: torch.Tensor | None = None
    feat_cache = out_dir / "ubm_l12_sealed_features"
    units_dir = out_dir / "sealed_eval_units"
    units_dir.mkdir(parents=True, exist_ok=True)
    cohort_dig = digest(cohort)
    for subj in train_subjects:
        if subj not in stack.rows or subj not in subj_data:
            continue
        sp = subj_data[subj]["split"]
        feats = s71.ensure_dev_eval_ubm_l12_features(
            subject=subj,
            ubm=stack.ubm,
            store=stack.store,
            rows=stack.rows[subj],
            train_fit_ids_ordered=list(sp["train_fit_ids"]),
            train_fit_rows_ordered=list(sp["train_fit_rows"]),
            eval_ids=cohort,
            s70_dir=Path(args.s70_dir),
            cache_dir=feat_cache,
            k_per_electrode=int(args.k_per_electrode),
            device=device,
        )
        sd = {"split": sp, "x_tr": feats["x_tr"], "x_sel": feats["x_sel"], "x_cal": feats["x_cal"]}
        rres = s71.ridge_regime7b_for_subject(
            sd=sd, bank=bank, readout_train_ids=readout_train_ids, eval_ids=cohort, x_eval=feats["x_eval"], device=device
        )
        z_r = s71.ridge_baseline_latents(rres, bank)
        runs = []
        for sd_ in seeds:
            dig_r = config_digest({"schema": "s73b_ridge_v1", "subj": subj, "seed": sd_, "cohort": cohort_dig, "st": LOCKED_STRENGTH})
            up_r = units_dir / f"ridge_{subj}_{sd_}.json"
            c_r = load_digest_checkpoint(up_r, dig_r)
            if c_r is not None and "summary" in c_r:
                runs.append((dict(c_r["summary"]), {k: np.asarray(v, dtype=np.float64) for k, v in c_r["per_image"].items()}))
            else:
                dec = decoder.decode(z_r, strength=LOCKED_STRENGTH, seed=sd_)
                if subj == grid_subject and sd_ == seeds[0]:
                    ridge_grid_rgb = dec
                s_, p_, _ = score_decoded_images_stage71(dec, gt, mu_rgb, gt_cn, cohort, cn_eval)
                save_digest_checkpoint(up_r, dig_r, {"summary": {k: float(v) for k, v in s_.items()}, "per_image": {k: np.asarray(v, dtype=np.float64).tolist() for k, v in p_.items()}})
                runs.append((s_, p_))
        if subj == grid_subject and ridge_grid_rgb is None:
            ridge_grid_rgb = decoder.decode(z_r, strength=LOCKED_STRENGTH, seed=seeds[0])
        mean_s = {k: float(np.mean([p[0][k] for p in runs])) for k in runs[0][0]}
        ridge_regimes[subj] = {
            "summary": mean_s,
            "per_image": aggregate_multiseed_per_stimulus([p[1] for p in runs]),
            "n_seeds": len(runs),
        }
        _log(f"7.3b [ridge] {subj}: c2w={mean_s['convnext_2way']:.4f} pix={mean_s['pixel_residual_pearson_r']:.3f}")

    ridge_macro = {
        k: float(np.mean([ridge_regimes[s]["summary"][k] for s in ridge_regimes]))
        for k in ridge_regimes[next(iter(ridge_regimes))]["summary"]
    }

    # Frozen Stage 7.2 fractions applied to each mapper's own nested-OOF uncapped scale
    amp_first = mapper_72.metadata["amplitude_calibration"]
    g_first = float(amp_first["global_scale_uncapped"]) * LOCKED_G_FRAC
    s_first = float(amp_first["spatial_scale_uncapped"]) * LOCKED_S_FRAC

    amp_all = meta_all["amplitude_calibration"]
    g_all = float(amp_all["global_scale_uncapped"]) * LOCKED_G_FRAC
    s_all = float(amp_all["spatial_scale_uncapped"]) * LOCKED_S_FRAC

    eval_first = _eval_mapper_on_sealed_cohort(
        tag="mapper_first_trial",
        args=args, stack=stack, decoder=decoder, mapper=mapper_72, scaler6=scaler6, bank=bank,
        gt=gt, gt_cn=gt_cn, oracle_z=oracle_z, mu_rgb=mu_rgb, cn_eval=cn_eval, cohort=cohort,
        g_scale=g_first, s_scale=s_first, strength=LOCKED_STRENGTH, units_dir=units_dir, grid_subject=grid_subject,
    )
    eval_all = _eval_mapper_on_sealed_cohort(
        tag="mapper_all_reps",
        args=args, stack=stack, decoder=decoder, mapper=mapper_all_reps, scaler6=scaler6, bank=bank,
        gt=gt, gt_cn=gt_cn, oracle_z=oracle_z, mu_rgb=mu_rgb, cn_eval=cn_eval, cohort=cohort,
        g_scale=g_all, s_scale=s_all, strength=LOCKED_STRENGTH, units_dir=units_dir, grid_subject=grid_subject,
    )

    # Semantic + CLIP ViT-H retrieval on sealed_512 (encoder is identical for both mappers)
    gal = [i for i in (sorted(set(ev_ids[:64]) | set(cohort)) if args.smoke else list(ev_ids)) if i in bank["id_to_idx"]]
    sem_sealed: dict[str, Any] = {}
    for subj in list(stack.rows.keys()):
        rows = stack.rows[subj]
        present = [i for i in cohort if i in rows.ev_by_id and i in bank["id_to_idx"]]
        if not present:
            continue
        gal_q = sorted(set(gal) | set(present))
        sem_sealed[subj] = {}
        for mode, key in (("first", "single"), ("avg", "averaged")):
            sem_sealed[subj][f"sealed512_{key}"] = s71.semantic_metrics(
                stack, subj, "val_multirep_x", rows.ev_by_id, present,
                mode=mode, bank=bank, scaler6=scaler6, gallery_ids=gal_q,
                clip_bank=clip_bank, scaler_clip=scaler_clip,
            )
    train_sem_subs = [s for s in train_subjects if s in sem_sealed]
    sem_macro = {}
    for key in ("sealed512_single", "sealed512_averaged"):
        sem_macro[key] = {}
        for mk in ("std_pairwise_2way", "native_centered_cosine", "clip_std_pairwise_2way", "clip_vith_std_pairwise_2way"):
            vals = [sem_sealed[s][key].get(mk) for s in train_sem_subs if mk in sem_sealed[s][key]]
            if vals:
                sem_macro[key][mk] = float(np.mean(vals))
        clip_vith_vals = [
            sem_sealed[s][key]["clip_vith"]["std_pairwise_2way"]
            for s in train_sem_subs
            if isinstance(sem_sealed[s][key].get("clip_vith"), Mapping)
            and "std_pairwise_2way" in sem_sealed[s][key]["clip_vith"]
        ]
        if clip_vith_vals:
            sem_macro[key]["clip_vith_std_pairwise_2way"] = float(np.mean(clip_vith_vals))

    # Paired bootstrap CIs (stimulus-clustered across 9 train subjects)
    ci_draws = 2000 if not args.smoke else 50
    ci_metrics = ("convnext_2way", "pixel_residual_pearson_r", "ssim")

    def _paired_ci(label: str, a_map: Mapping[str, Any], b_map: Mapping[str, Any]) -> dict[str, Any]:
        subs = [s for s in train_subjects if s in a_map and s in b_map]
        ci = compute_multisubject_paired_cis(
            subs,
            {s: a_map[s]["per_image"] for s in subs},
            {s: b_map[s]["per_image"] for s in subs},
            ci_metrics,
            n_draws=ci_draws,
            seed=int(args.split_seed),
        )
        return {"contrast": label, "n_subjects": len(subs), "ci": ci}

    paired_cis = [
        _paired_ci("all_reps_first_locked - first_trial_first_locked", eval_all["regimes"]["neural_first_locked"], eval_first["regimes"]["neural_first_locked"]),
        _paired_ci("all_reps_avg_locked - first_trial_avg_locked", eval_all["regimes"]["neural_avg_locked"], eval_first["regimes"]["neural_avg_locked"]),
        _paired_ci("all_reps_first_s0 - first_trial_first_s0", eval_all["regimes"]["neural_first_s0"], eval_first["regimes"]["neural_first_s0"]),
        _paired_ci("all_reps_avg_s0 - first_trial_avg_s0", eval_all["regimes"]["neural_avg_s0"], eval_first["regimes"]["neural_avg_s0"]),
        _paired_ci("all_reps_first_locked - all_reps_first_shuffled", eval_all["regimes"]["neural_first_locked"], eval_all["regimes"]["neural_first_shuffled"]),
        _paired_ci("all_reps_first_locked - ridge_single_locked", eval_all["regimes"]["neural_first_locked"], ridge_regimes),
        _paired_ci("first_trial_first_locked - first_trial_first_shuffled", eval_first["regimes"]["neural_first_locked"], eval_first["regimes"]["neural_first_shuffled"]),
        _paired_ci("first_trial_first_locked - ridge_single_locked", eval_first["regimes"]["neural_first_locked"], ridge_regimes),
    ]

    decision = decide_mapper_all_reps_adoption(
        first_trial_first_c2w=eval_first["summary"]["neural_first_locked"]["train_macro"]["convnext_2way"],
        all_reps_first_c2w=eval_all["summary"]["neural_first_locked"]["train_macro"]["convnext_2way"],
        first_trial_avg_c2w=eval_first["summary"]["neural_avg_locked"]["train_macro"]["convnext_2way"],
        all_reps_avg_c2w=eval_all["summary"]["neural_avg_locked"]["train_macro"]["convnext_2way"],
        first_trial_first_pix=eval_first["summary"]["neural_first_locked"]["train_macro"]["pixel_residual_pearson_r"],
        all_reps_first_pix=eval_all["summary"]["neural_first_locked"]["train_macro"]["pixel_residual_pearson_r"],
        first_trial_first_ssim=eval_first["summary"]["neural_first_locked"]["train_macro"]["ssim"],
        all_reps_first_ssim=eval_all["summary"]["neural_first_locked"]["train_macro"]["ssim"],
        delta_first_c2w_ci=paired_cis[0]["ci"].get("convnext_2way"),
    )

    # Render sealed_cohort_12 visual comparison grid
    grid_dir = out_dir / "grids"
    grid_dir.mkdir(parents=True, exist_ok=True)
    pos_map = {iid: i for i, iid in enumerate(cohort)}
    g_idx = [pos_map[i] for i in grid_12_ids if i in pos_map]
    grid_path_preview = None
    if len(g_idx) >= 2:
        cols = [
            ("oracle", oracle_dec[g_idx]),
            ("ridge_locked", (ridge_grid_rgb if ridge_grid_rgb is not None else oracle_dec)[g_idx]),
            ("7.2_first_trial", eval_first["grid_rgb"]["neural_first_locked"][g_idx]),
            ("7.3b_all_reps", eval_all["grid_rgb"]["neural_first_locked"][g_idx]),
            ("shuffled", eval_all["grid_rgb"]["neural_first_shuffled"][g_idx]),
        ]
        s705._render_diffusion_grid(
            gt[g_idx],
            [cohort[i] for i in g_idx],
            cols,
            grid_dir / "stage7_3b_grid_sealed_cohort_12.png",
            grid_dir / "stage7_3b_grid_sealed_cohort_12_preview.jpg",
            n_rows=min(12, len(g_idx)),
        )
        grid_path_preview = str(grid_dir / "stage7_3b_grid_sealed_cohort_12_preview.jpg")

    payload = {
        "stage": "7.3b_mapper_all_reps_sealed",
        "wall_seconds": round(time.time() - t0, 1),
        "sealed_cohort": {
            "n": len(cohort),
            "digest": digest(cohort),
            "disjointness_verified": True,
            "sealed_cohort_12_digest": digest(grid_12_ids),
        },
        "frozen_decode_matrix": {
            "g_frac": LOCKED_G_FRAC,
            "s_frac": LOCKED_S_FRAC,
            "strength": LOCKED_STRENGTH,
            "mapper_first_trial_scales": {"g": g_first, "s": s_first},
            "mapper_all_reps_scales": {"g": g_all, "s": s_all},
        },
        "mapper_first_trial_coverage": {
            "n_unique_images": obs_first["n_unique_images"],
            "n_subject_image_pairs": obs_first["n_subject_image_pairs"],
            "n_observations": obs_first["n_observations"],
            "effective_sample_size": obs_first["effective_sample_size"],
            "per_subject_coverage": obs_first["per_subject_coverage"],
            "best_global_alpha": mapper_72.metadata.get("best_global_alpha"),
            "best_spatial_alpha": mapper_72.metadata.get("best_spatial_alpha"),
            "dev_select_global_cos": mapper_72.metadata.get("dev_select_global_cos"),
            "dev_select_spatial_4x4_cos": mapper_72.metadata.get("dev_select_spatial_4x4_cos"),
        },
        "mapper_all_reps_coverage": {
            "n_unique_images": obs_all["n_unique_images"],
            "n_subject_image_pairs": obs_all["n_subject_image_pairs"],
            "n_observations": obs_all["n_observations"],
            "effective_sample_size": obs_all["effective_sample_size"],
            "mean_reps_per_subj_image": obs_all["mean_reps_per_subj_image"],
            "rep_multiplicity_histogram": obs_all["rep_multiplicity_histogram"],
            "per_subject_coverage": obs_all["per_subject_coverage"],
            "best_global_alpha": meta_all["best_global_alpha"],
            "best_spatial_alpha": meta_all["best_spatial_alpha"],
            "dev_select_global_cos": meta_all["dev_select_global_cos"],
            "dev_select_spatial_4x4_cos": meta_all["dev_select_spatial_4x4_cos"],
        },
        "oracle_no_dit": {k: float(v) for k, v in oracle_summ.items()},
        "ridge_single_locked": {
            "train_macro": ridge_macro,
            "per_subject": {s: ridge_regimes[s]["summary"] for s in ridge_regimes},
        },
        "mapper_first_trial_sealed": eval_first["summary"],
        "mapper_all_reps_sealed": eval_all["summary"],
        "semantic_and_clip_vith_sealed": {
            "train_macro": sem_macro,
            "transfer_sub10": sem_sealed.get("sub-10"),
        },
        "paired_cis": paired_cis,
        "decision": decision,
        "grid_preview": grid_path_preview,
    }
    write_json(out_dir / "73b_sealed_eval.json", payload)
    _log(
        f"7.3b complete in {payload['wall_seconds']}s -> "
        f"first_trial c2w={eval_first['summary']['neural_first_locked']['train_macro']['convnext_2way']:.4f} "
        f"vs all_reps c2w={eval_all['summary']['neural_first_locked']['train_macro']['convnext_2way']:.4f} "
        f"adopt={decision['adopt_mapper_all_reps']}"
    )
    return payload


# ---------------------------------------------------------------------------
# Stage 7.3c — Hyperparameter sanity checks on dev_select ONLY
# ---------------------------------------------------------------------------


def _build_fresh_stack_from_s67(
    *,
    args: argparse.Namespace,
    store: DiskStreamingSubjectEEGStore,
    rows: Mapping[str, s71.SubjectRows],
    train_subjects: Sequence[str],
    device: torch.device,
) -> s71.NeuralStack:
    """Re-initialize exact Stage 7.2 starting stack (6.7 LoRA init + affine + fresh triple head)."""
    torch.manual_seed(int(args.train_seed))
    np.random.seed(int(args.train_seed))
    lora_dir = args.s67_dir / "s67_run" / "best_s67" / "lora_adapter"
    affine_path = args.s67_dir / "s67_run" / "best_s67" / "subject_affine.safetensors"
    ubm, _ = load_a0_ubm_for_reconstruction_lora(
        args.a0_artifact_dir, lora_adapter_dir=lora_dir, device=device
    )
    set_ubm_lora_trainable(ubm, False)
    affine, _ = load_subject_affine_checkpoint(affine_path, device=device)
    affine = affine.to(device)
    first_subj = train_subjects[0]
    p_rows = [rows[first_subj].train_img_to_trials[i][0] for i in sorted(rows[first_subj].train_img_to_trials)[:4]]
    probe_x = store.fetch_rows(first_subj, "train_x", p_rows, dtype=torch.float32).to(device)
    probe_pos = rows[first_subj].positions.to(device).unsqueeze(0).expand(len(p_rows), -1, -1)
    token_geom = verify_and_reshape_ubm_tokens(
        ubm.forward_tokens, probe_x, probe_pos, patch_size=s71.N_EEG_SAMPLES, expected_dim=s71.D_MODEL
    )
    head = UnifiedBaseDualHead(
        emb_dim=s71.D_MODEL,
        out_dim=s71.D_MODEL,
        num_heads=8,
        enable_appearance_head=False,
        enable_clip_vith_head=True,
        clip_vith_dim=STAGE7_2_CLIP_DIM,
    ).to(device)
    return s71.NeuralStack(
        ubm=ubm, affine=affine, head=head, store=store, rows=rows,
        token_geom=token_geom, train_subjects=list(STAGE7_1_TRAIN_SUBJECTS), device=device,
    )


def _summarize_dev_select_run(history: Sequence[Mapping[str, Any]], label: str) -> dict[str, Any]:
    sel = select_posthoc_guarded_checkpoint(list(history))
    row = sel["selected_row"]
    ev = row.get("dev_select", {})
    best_vith = max(
        (float(r.get("dev_select_single_clip_vith_std_pairwise_2way", -1.0)) for r in history),
        default=-1.0,
    )
    return {
        "label": label,
        "selected_stage": row.get("stage"),
        "selected_epoch": int(row.get("epoch", -1)),
        "reg_single_2way": float(row.get("dev_select_single_std_pairwise_2way", 0.0)),
        "reg_single_native_cos": float(row.get("dev_select_single_native_centered_cosine", 0.0)),
        "reg_avg_2way": float(ev.get("averaged", {}).get("std_pairwise_2way", 0.0)),
        "reg_avg_native_cos": float(ev.get("averaged", {}).get("native_centered_cosine", 0.0)),
        "dino_clip_single_2way": float(row.get("dev_select_single_clip_std_pairwise_2way", 0.0)),
        "clip_vith_single_2way": float(row.get("dev_select_single_clip_vith_std_pairwise_2way", 0.0)),
        "clip_vith_best_2way": float(best_vith),
        "n_epochs": len(history),
    }


def run_stage73c_hparam_dev_select(
    *,
    args: argparse.Namespace,
    store: DiskStreamingSubjectEEGStore,
    rows: Mapping[str, s71.SubjectRows],
    train_subjects: Sequence[str],
    readout_train_ids: Sequence[str],
    sel_ids: Sequence[str],
    bank: Mapping[str, Any],
    scaler6: TargetStandardScaler,
    clip_bank: Any,
    scaler_clip: TargetStandardScaler,
    s72_run_dir: Path,
    out_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """7.3c: Contrastive temperature (learnable vs fixed) + LoRA LR {0.5x, 1x, 2x} on dev_select ONLY."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    c1_summary_72 = json.loads((s72_run_dir / "phase_c1" / "phase_c1_summary.json").read_text(encoding="utf-8"))
    c2_summary_72 = json.loads((s72_run_dir / "phase_c2" / "phase_c2_summary.json").read_text(encoding="utf-8"))
    c1_sel_72 = select_posthoc_guarded_checkpoint(list(c1_summary_72["history"]))
    c1_ckpt_72 = Path(c1_sel_72["selected_row"]["checkpoint_path"])
    baseline_72 = _summarize_dev_select_run(
        list(c1_summary_72["history"]) + list(c2_summary_72["history"]),
        label="stage7_2_locked_baseline (temp=fixed, lora_lr=1e-4)",
    )
    _log(f"7.3c baseline (7.2): {json.dumps(baseline_72)}")

    # 1. LoRA LR sweep in C2: {0.5e-4, 1.0e-4, 2.0e-4} warm-started from exact Stage 7.2 C1 selected ckpt
    lora_results: dict[str, Any] = {}
    for mult, lr_val in (("0.5x", 5e-5), ("1.0x", 1e-4), ("2.0x", 2e-4)):
        if mult == "1.0x" and not args.rerun_baseline_1x:
            lora_results[mult] = {
                **baseline_72,
                "label": f"lora_lr_{mult} ({lr_val:.0e}, Stage 7.2 exact)",
                "lora_lr": lr_val,
                "reused_from_stage7_2": True,
            }
            continue
        sub_dir = out_dir / f"lora_lr_{mult}"
        res_path = sub_dir / "summary.json"
        cfg = config_digest({"check": "lora_lr", "mult": mult, "lr": lr_val, "c1_ckpt": str(c1_ckpt_72), "smoke": bool(args.smoke)})
        cached = load_digest_checkpoint(res_path, cfg)
        if cached is not None and not args.smoke:
            lora_results[mult] = cached
            _log(f"7.3c lora_lr {mult} resumed from cache")
            continue

        stack = _build_fresh_stack_from_s67(args=args, store=store, rows=rows, train_subjects=train_subjects, device=device)
        s71.load_stage_checkpoint(c1_ckpt_72, stack)
        set_ubm_lora_trainable(stack.ubm, True)
        verify_ubm_lora_freeze_contract(stack.ubm, expect_lora_trainable=True)
        for p in stack.affine.parameters():
            p.requires_grad_(True)

        clip_loss = ClipLoss(norm_kind="y", temperature=False, symmetric=False).to(device)
        clip_vith_loss = ClipLoss(norm_kind="y", temperature=False, symmetric=False).to(device)
        reg_loss = CanonicalDINOLoss(
            lambda_contrastive=1.0, lambda_angular=1.0, lambda_regression=1.0,
            init_temperature=0.07, learnable_temperature=True, symmetric=True,
        ).to(device)
        groups = [
            {"params": list(stack.head.parameters()) + list(reg_loss.parameters()), "lr": 1e-4, "weight_decay": 0.01},
            {"params": s71.lora_params(stack.ubm), "lr": float(lr_val), "weight_decay": 0.01},
            {"params": list(stack.affine.parameters()), "lr": 5e-5, "weight_decay": 0.0},
        ]
        c2_res = s71.train_stage(
            stage=f"C2_lr_{mult}",
            stack=stack,
            train_subjects=train_subjects,
            readout_train_ids=readout_train_ids,
            sel_ids=sel_ids,
            bank=bank,
            scaler6=scaler6,
            scaler2=None,
            clip_loss=clip_loss,
            reg_loss=reg_loss,
            param_groups=groups,
            lora_trainable=True,
            max_epochs=int(args.c2_max_epochs) if not args.smoke else 1,
            patience=int(args.c2_patience),
            warmup_frac=0.05,
            out_dir=sub_dir,
            args=args,
            device=device,
            clip_bank=clip_bank,
            scaler_clip=scaler_clip,
            clip_vith_loss_mod=clip_vith_loss,
            lambda_clip=STAGE7_2_DEFAULT_LAMBDA,
            lambda_clip_cosine=0.25,
        )
        summ = {
            **_summarize_dev_select_run(c2_res["history"], label=f"lora_lr_{mult} ({lr_val:.0e})"),
            "lora_lr": lr_val,
            "reused_from_stage7_2": False,
        }
        save_digest_checkpoint(res_path, cfg, summ)
        lora_results[mult] = summ
        del stack
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 2. Contrastive temperature: learnable (init 1/0.07) vs fixed (7.2 baseline) — full C1 + C2 on dev_select
    temp_dir = out_dir / "temp_learnable"
    temp_res_path = temp_dir / "summary.json"
    temp_cfg = config_digest({"check": "clip_temp_learnable", "init": 0.07, "seed": int(args.train_seed), "smoke": bool(args.smoke)})
    cached_temp = load_digest_checkpoint(temp_res_path, temp_cfg)
    if cached_temp is not None and not args.smoke:
        temp_learnable = cached_temp
        _log("7.3c temp_learnable resumed from cache")
    else:
        stack = _build_fresh_stack_from_s67(args=args, store=store, rows=rows, train_subjects=train_subjects, device=device)
        clip_loss = ClipLoss(norm_kind="y", temperature=True, symmetric=False).to(device)
        clip_vith_loss = ClipLoss(norm_kind="y", temperature=True, symmetric=False).to(device)
        reg_loss = CanonicalDINOLoss(
            lambda_contrastive=1.0, lambda_angular=1.0, lambda_regression=1.0,
            init_temperature=0.07, learnable_temperature=True, symmetric=True,
        ).to(device)
        # C1
        set_ubm_lora_trainable(stack.ubm, False)
        freeze_module(stack.ubm.backbone)
        for p in stack.affine.parameters():
            p.requires_grad_(False)
        stack.affine.eval()
        c1_groups = [
            {"params": list(stack.head.parameters()) + list(reg_loss.parameters()), "lr": 3e-4, "weight_decay": 0.01},
            {"params": list(clip_loss.parameters()) + list(clip_vith_loss.parameters()), "lr": 3e-4, "weight_decay": 0.0},
        ]
        c1_t = s71.train_stage(
            stage="C1_temp_learn",
            stack=stack,
            train_subjects=train_subjects,
            readout_train_ids=readout_train_ids,
            sel_ids=sel_ids,
            bank=bank,
            scaler6=scaler6,
            scaler2=None,
            clip_loss=clip_loss,
            reg_loss=reg_loss,
            param_groups=c1_groups,
            lora_trainable=False,
            max_epochs=int(args.c1_max_epochs) if not args.smoke else 1,
            patience=int(args.c1_patience),
            warmup_frac=0.0,
            out_dir=temp_dir / "phase_c1",
            args=args,
            device=device,
            clip_bank=clip_bank,
            scaler_clip=scaler_clip,
            clip_vith_loss_mod=clip_vith_loss,
            lambda_clip=STAGE7_2_DEFAULT_LAMBDA,
            lambda_clip_cosine=0.25,
        )
        # C2 from post-hoc selected C1
        c1_sel = select_posthoc_guarded_checkpoint(list(c1_t["history"]))
        s71.load_stage_checkpoint(Path(c1_sel["selected_row"]["checkpoint_path"]), stack)
        set_ubm_lora_trainable(stack.ubm, True)
        verify_ubm_lora_freeze_contract(stack.ubm, expect_lora_trainable=True)
        for p in stack.affine.parameters():
            p.requires_grad_(True)
        c2_groups = [
            {"params": list(stack.head.parameters()) + list(reg_loss.parameters()), "lr": 1e-4, "weight_decay": 0.01},
            {"params": list(clip_loss.parameters()) + list(clip_vith_loss.parameters()), "lr": 1e-4, "weight_decay": 0.0},
            {"params": s71.lora_params(stack.ubm), "lr": 1e-4, "weight_decay": 0.01},
            {"params": list(stack.affine.parameters()), "lr": 5e-5, "weight_decay": 0.0},
        ]
        c2_t = s71.train_stage(
            stage="C2_temp_learn",
            stack=stack,
            train_subjects=train_subjects,
            readout_train_ids=readout_train_ids,
            sel_ids=sel_ids,
            bank=bank,
            scaler6=scaler6,
            scaler2=None,
            clip_loss=clip_loss,
            reg_loss=reg_loss,
            param_groups=c2_groups,
            lora_trainable=True,
            max_epochs=int(args.c2_max_epochs) if not args.smoke else 1,
            patience=int(args.c2_patience),
            warmup_frac=0.05,
            out_dir=temp_dir / "phase_c2",
            args=args,
            device=device,
            clip_bank=clip_bank,
            scaler_clip=scaler_clip,
            clip_vith_loss_mod=clip_vith_loss,
            lambda_clip=STAGE7_2_DEFAULT_LAMBDA,
            lambda_clip_cosine=0.25,
        )
        temp_learnable = {
            **_summarize_dev_select_run(
                list(c1_t["history"]) + list(c2_t["history"]),
                label="temp_learnable (init=0.07)",
            ),
            "final_dino_clip_inv_temp": float(clip_loss.temperature.exp().item()),
            "final_clip_vith_inv_temp": float(clip_vith_loss.temperature.exp().item()),
        }
        save_digest_checkpoint(temp_res_path, temp_cfg, temp_learnable)
        del stack
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Load ridge alpha audit if written by 7.3b
    alpha_audit_path = out_dir.parent / "73b" / "73c_ridge_alpha_audit.json"
    alpha_audit = json.loads(alpha_audit_path.read_text(encoding="utf-8")) if alpha_audit_path.is_file() else None

    # Decision summaries (dev_select only!)
    d_temp_ret = temp_learnable["reg_single_2way"] - baseline_72["reg_single_2way"]
    d_temp_cos = temp_learnable["reg_single_native_cos"] - baseline_72["reg_single_native_cos"]
    d_temp_vith = temp_learnable["clip_vith_single_2way"] - baseline_72["clip_vith_single_2way"]
    adopt_learnable_temp = bool((d_temp_ret > 0.005) and (d_temp_cos >= -0.002) and (d_temp_vith >= -0.01))

    best_lr_mult = max(lora_results.keys(), key=lambda m: lora_results[m]["reg_single_native_cos"])
    d_lr_cos = lora_results[best_lr_mult]["reg_single_native_cos"] - lora_results["1.0x"]["reg_single_native_cos"]
    d_lr_ret = lora_results[best_lr_mult]["reg_single_2way"] - lora_results["1.0x"]["reg_single_2way"]
    adopt_new_lr = bool(best_lr_mult != "1.0x" and (d_lr_cos > 0.003 or d_lr_ret > 0.005))

    payload = {
        "stage": "7.3c_hparam_dev_select_only",
        "governance_note": "Evaluated STRICTLY on dev_select; verify_512 and sealed_512 were NOT touched.",
        "wall_seconds": round(time.time() - t0, 1),
        "baseline_72_fixed": baseline_72,
        "contrastive_temperature": {
            "fixed_current": baseline_72,
            "learnable_init_007": temp_learnable,
            "delta_reg_single_2way": float(d_temp_ret),
            "delta_reg_single_native_cos": float(d_temp_cos),
            "delta_clip_vith_single_2way": float(d_temp_vith),
            "adopt_learnable_temperature": adopt_learnable_temp,
        },
        "lora_lr_sweep": {
            "results": lora_results,
            "best_mult_by_native_cos": best_lr_mult,
            "delta_native_cos_vs_1x": float(d_lr_cos),
            "delta_reg_2way_vs_1x": float(d_lr_ret),
            "adopt_new_lora_lr": adopt_new_lr,
            "recommended_lora_lr": lora_results[best_lr_mult]["lora_lr"] if adopt_new_lr else 1e-4,
        },
        "ridge_alpha_audit": alpha_audit,
    }
    write_json(out_dir / "73c_hparam_dev_select.json", payload)
    _log(
        f"7.3c complete in {payload['wall_seconds']}s -> "
        f"adopt_learnable_temp={adopt_learnable_temp} (d_ret={d_temp_ret:+.4f}, d_cos={d_temp_cos:+.4f}, d_vith={d_temp_vith:+.4f}), "
        f"adopt_new_lr={adopt_new_lr} (best={best_lr_mult}, d_cos={d_lr_cos:+.4f})"
    )
    return payload


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 7.3 — Bottleneck diagnosis, all-rep mapper on sealed_512, dev_select hparam checks.")
    p.add_argument("--s72-dir", type=Path, default=DEFAULT_S72_DIR)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--s67-dir", type=Path, default=s71.DEFAULT_S67_DIR)
    p.add_argument("--dit-cache-dir", type=Path, default=s71.DEFAULT_DIT_CACHE_DIR)
    p.add_argument("--dit-subpath", type=str, default=s71.DEFAULT_DIT_SUBPATH)
    p.add_argument("--a0-artifact-dir", type=Path, default=s71.DEFAULT_A0_DIR)
    p.add_argument("--neuro-cache-dir", type=Path, default=s71.DEFAULT_NEURO_DIR)
    p.add_argument("--s70-dir", type=Path, default=s71.DEFAULT_S70_DIR)
    p.add_argument("--sub01-s5-neuro-cache-json", type=Path, default=s71.DEFAULT_SUB01_S5_JSON)
    p.add_argument("--things-root", type=Path, default=s71.DEFAULT_THINGS_ROOT)
    p.add_argument("--cohort-json", type=Path, default=s71.DEFAULT_COHORT_JSON)
    p.add_argument("--atm-train-pt", type=Path, default=Path("/workspace/things-eeg2/atm-train.pt"))
    p.add_argument("--cache-tag", type=str, default=s71.DEFAULT_CACHE_TAG)
    p.add_argument("--split-seed", type=int, default=20260501)
    p.add_argument("--train-seed", type=int, default=33)
    p.add_argument("--k-per-electrode", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--c1-max-epochs", type=int, default=12)
    p.add_argument("--c1-patience", type=int, default=3)
    p.add_argument("--c2-max-epochs", type=int, default=12)
    p.add_argument("--c2-patience", type=int, default=3)
    p.add_argument("--seeds", type=int, nargs="+", default=list(STAGE7_1_SEEDS))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--smoke-steps", type=int, default=3)
    p.add_argument("--run-73a", action="store_true")
    p.add_argument("--run-73b", action="store_true")
    p.add_argument("--run-73c", action="store_true")
    p.add_argument("--all", action="store_true", help="Run 7.3a, 7.3b, and 7.3c sequentially.")
    p.add_argument("--rerun-baseline-1x", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not (args.run_73a or args.run_73b or args.run_73c or args.all):
        args.all = True
    do_a = args.all or args.run_73a
    do_b = args.all or args.run_73b
    do_c = args.all or args.run_73c

    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    s72_run_dir = Path(args.s72_dir) / "run"

    # 1. Canonical splits + sealed_512 cohort (strictly disjoint from verify_512 & prior splits)
    canon = reconstruct_canonical_stage71_splits(args.sub01_s5_neuro_cache_json, split_seed=int(args.split_seed))
    verify_pack = build_stage68_verify_512_ids(
        cohort_json=args.cohort_json,
        sub01_s5_neuro_cache_json=args.sub01_s5_neuro_cache_json,
        split_seed=int(args.split_seed),
    )
    sealed_pack = build_stage73_sealed_512_ids(
        cohort_json=args.cohort_json,
        sub01_s5_neuro_cache_json=args.sub01_s5_neuro_cache_json,
        split_seed=int(args.split_seed),
    )
    write_json(out_dir / "sealed_512_manifest.json", sealed_pack)
    _log(
        f"Sealed cohort ready: n={sealed_pack['counts']['sealed_512']} "
        f"pool={sealed_pack['counts']['candidate_pool']} digest={sealed_pack['digests']['sealed_512'][:12]} "
        f"(disjoint from verify_512={verify_pack['digests']['verify_512'][:12]})"
    )

    tr_ids = list(canon["train_fit_ids"])
    sel_ids = list(canon["dev_select_ids"])
    cal_ids = list(canon["dev_calib_ids"])
    ev_ids = list(canon["dev_eval_ids"])
    vh_ids = list(canon["val_holdout_ids"])
    holdout_pack = partition_mapper_holdout_ids(tr_ids, holdout_fraction=0.20, seed=int(args.train_seed))
    readout_train_ids = list(holdout_pack["readout_train_ids"])
    mapper_holdout_ids = list(holdout_pack["mapper_holdout_ids"])

    all_train = list(STAGE7_1_TRAIN_SUBJECTS)
    train_subjects = ["sub-01", "sub-02"] if args.smoke else all_train
    transfer_subjects = [] if args.smoke else list(STAGE7_1_TRANSFER_SUBJECTS)

    # 2. Load image paths + Stage 7.0 designs + EEG caches
    s705_args = argparse.Namespace(
        s70_dir=args.s70_dir,
        neuro_cache_dir=args.neuro_cache_dir,
        cache_tag=args.cache_tag,
        sub01_s5_neuro_cache_json=args.sub01_s5_neuro_cache_json,
        things_root=args.things_root,
        split_seed=args.split_seed,
        k_per_electrode=args.k_per_electrode,
    )
    subj_data, image_paths, _, _ = s705._load_subject_splits_and_ubm_designs(
        s705_args, all_train if not args.smoke else train_subjects, device
    )

    cache_paths: dict[str, Path] = {}
    metas: dict[str, dict[str, Any]] = {}
    for subj in train_subjects + transfer_subjects:
        mp = args.neuro_cache_dir / f"{subj}{args.cache_tag}.json"
        sp_path = args.neuro_cache_dir / f"{subj}{args.cache_tag}.safetensors"
        meta = json.loads(mp.read_text(encoding="utf-8"))
        if sp_path.is_file():
            verify_tensor_cache_sha256(sp_path, meta.get("tensor_sha256"), label=f"neuro cache ({subj})")
        cache_paths[subj] = sp_path
        metas[subj] = meta

    store = DiskStreamingSubjectEEGStore(cache_paths)
    rows: dict[str, s71.SubjectRows] = {}
    tr_set, sel_set, cal_set, ev_set, vh_set = set(tr_ids), set(sel_ids), set(cal_ids), set(ev_ids), set(vh_ids)
    for subj in list(cache_paths.keys()):
        r = s71.build_subject_rows(
            metas[subj], subj,
            tr_set=tr_set, sel_set=sel_set, cal_set=cal_set, eval_set=ev_set, vh_set=vh_set,
            is_train=(subj in train_subjects),
        )
        r.positions = store.read_positions(subj)
        rows[subj] = r

    # Verify 100% sealed_512 coverage across all subjects
    for subj in train_subjects + transfer_subjects:
        missing = [i for i in sealed_pack["sealed_512_ids"] if i not in rows[subj].ev_by_id]
        if missing:
            raise RuntimeError(f"{subj}: {len(missing)} sealed_512 images missing from ev_by_id")

    # 3. Reuse Stage 7.2 Base bank, CLIP bank, and calibration mean RGB (zero rebuild!)
    bank_manifest = Path(args.s72_dir) / "base_bank" / "base_bank_manifest.json"
    bank = load_stage71_base_bank(bank_manifest, load_l02=False, load_l06=True, load_l12=True, load_native_cohort=False)
    scaler6 = TargetStandardScaler.fit(
        bank["l06_global"][[bank["id_to_idx"][i] for i in readout_train_ids if i in bank["id_to_idx"]]]
    )

    clip_bank = build_or_load_stage72_clip_bank(
        required_image_ids=bank["image_ids"],
        atm_train_pt=args.atm_train_pt,
        cache_dir=Path(args.s72_dir) / "stage7_2_clip_bank",
        image_paths=image_paths,
        device=device,
    )
    scaler_clip = TargetStandardScaler.fit(
        torch.as_tensor(clip_bank.select_ordered(readout_train_ids), dtype=torch.float32)
    )
    mu_rgb, _ = s71.compute_or_load_train_mean_rgb(
        canon["train_fit_ids"],
        image_paths,
        Path(args.s72_dir) / "calibration",
        split_digest=digest({"train": canon["train_fit_ids"], "select": canon["dev_select_ids"], "calib": canon["dev_calib_ids"]}),
    )

    # 4. Load frozen Stage 7.2 encoder + mapper_first_trial + frozen Base RAE + DiT
    results: dict[str, Any] = {"stage": "7.3", "smoke": bool(args.smoke)}
    if do_a or do_b:
        stack = _build_fresh_stack_from_s67(args=args, store=store, rows=rows, train_subjects=train_subjects, device=device)
        s71.load_stage_checkpoint(s72_run_dir / "selected_reconstruction.pt", stack)
        freeze_module(stack.ubm.backbone)
        freeze_module(stack.affine)
        freeze_module(stack.head)
        mapper_72 = GlobalToSpatialBaseMapper.load(s72_run_dir / "phase_d" / "mapper")

        rae_base = RecoveryRAE("base", device=str(device)).load()
        dit, stat, _ = load_rae_base_dit_and_stats(args.dit_cache_dir, device=device, dit_subpath=args.dit_subpath)
        freeze_module(dit)
        if getattr(rae_base, "model", None) is not None:
            freeze_module(rae_base.model)
        dit.eval()
        compat = verify_base_rae_dit_compatibility(
            rae_base, stat, s71.load_gt_rgb_256(image_paths, sealed_pack["sealed_512_ids"][:8]), device=device
        )
        decoder = s71.BaseDecoder(rae_base, dit, stat, bool(compat["rae_already_dit_normalized"]), device)
        cn_eval = ConvNeXtEvaluator(device=device)

        if do_a:
            results["7.3a"] = run_stage73a_bottleneck(
                args=args, stack=stack, decoder=decoder, rae_base=rae_base, mapper_72=mapper_72,
                scaler6=scaler6, bank=bank, image_paths=image_paths, mu_rgb=mu_rgb, cn_eval=cn_eval,
                train_subjects=train_subjects, mapper_holdout_ids=mapper_holdout_ids,
                sel_ids=sel_ids, cal_ids=cal_ids, readout_train_ids=readout_train_ids,
                out_dir=out_dir / "73a", device=device,
            )

        if do_b:
            results["7.3b"] = run_stage73b_all_reps_sealed(
                args=args, stack=stack, decoder=decoder, rae_base=rae_base, mapper_72=mapper_72,
                scaler6=scaler6, bank=bank, clip_bank=clip_bank, scaler_clip=scaler_clip,
                subj_data=subj_data, image_paths=image_paths, mu_rgb=mu_rgb, cn_eval=cn_eval,
                train_subjects=train_subjects, readout_train_ids=readout_train_ids,
                mapper_holdout_ids=mapper_holdout_ids, sel_ids=sel_ids, ev_ids=ev_ids,
                sealed_pack=sealed_pack, out_dir=out_dir / "73b", device=device,
            )

        del decoder, dit, rae_base, cn_eval, stack
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if do_c:
        # 7.3c reads alpha audit from 73b if present, never touches sealed_512 or verify_512
        results["7.3c"] = run_stage73c_hparam_dev_select(
            args=args, store=store, rows=rows, train_subjects=train_subjects,
            readout_train_ids=readout_train_ids,
            sel_ids=sel_ids[:32] if args.smoke else sel_ids,
            bank=bank,
            scaler6=scaler6, clip_bank=clip_bank, scaler_clip=scaler_clip,
            s72_run_dir=s72_run_dir, out_dir=out_dir / "73c", device=device,
        )

    results["total_wall_seconds"] = round(time.time() - t_start, 1)
    write_json(out_dir / "stage7_3_report.json", results)
    _log(f"Stage 7.3 ALL DONE in {results['total_wall_seconds']}s -> {out_dir / 'stage7_3_report.json'}")


if __name__ == "__main__":
    main()
