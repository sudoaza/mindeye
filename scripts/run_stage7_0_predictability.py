#!/usr/bin/env python3
"""Stage 7.0 — Representation predictability audit and frozen DINO continuation feasibility.

Executes BEFORE Stage 7.1 neural training:
  2.1 Extract intermediate DINO features (blocks 4, 8, 12, 16, 20, 24) from pinned
      RecoveryRAE("large") + historical meta_dinov2 L16 reference.
  2.2 Extract intermediate UBM hidden states at relative depths [0.25, 0.50, 0.75, 1.0]
      for BOTH original pretrained UBM Base v0.1 and Stage 6.7 trained UBM-LoRA.
  2.3 Run multi-alpha SVD ridge probes on sub-01, sub-05, sub-08 across all UBM x DINO
      combinations (global, 2x2/4x4/8x8/16x16 spatial, localization, matched-shuffled,
      incremental beyond-global, and raw EEG time-resolved baseline), then validate the
      winning configuration across all 9 training subjects (sub-01..sub-09).
  2.4 Compare visual dimensionality reduction: PCA-256, PCA-512, RRR-128, RRR-256, PLS-128.
  2.5 Mandatory frozen DINO continuation feasibility test across all 5 input regimes +
      oracle and actual EEG-predicted reconstruction grids.

Strict data hygiene:
  - Official THINGS-EEG2 test set untouched.
  - sub-10 strictly zero-shot (untouched in Stage 7.0).
  - Layer/alpha/backbone selection strictly on `dev_select` (`dev_calib` for calibration);
    NEVER select on `dev_eval`.
"""

from __future__ import annotations

import argparse
import functools
import gc
import hashlib
import json
import resource
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_stage6_2_native_rae as s62
import run_stage6_3_amplitude_recovery as s63
import run_stage6_6_basis_and_lora as s66
import train_stage3f_recovery as f3
from mindseye.cache import sha256_file, write_json
from mindseye.models.dino_continuation import (
    DINO_CANDIDATE_LAYERS,
    PINNED_RAE_REPO,
    PINNED_RAE_REVISION,
    FrozenDINOContinuation,
    assemble_dino_hidden_state,
    extract_dino_intermediate_hidden_states,
    inspect_dino_encoder_geometry,
    split_dino_hidden_state,
    verify_frozen_continuation_equivalence,
)
from mindseye.stage5_targets import extract_meta_dinov2_targets
from mindseye.stage6_1_dino import partition_development_images_disjoint
from mindseye.stage6_2_rae import (
    DiskStreamingSubjectEEGStore,
    assert_all_frozen,
    decode_raw_with_stats,
    derange_by_image_id,
    deterministic_seed,
    load_a0_ubm_for_reconstruction_lora,
    read_cgroup_memory_status,
    set_ubm_lora_trainable,
    verify_multisubject_data_audit,
    verify_official_test_exclusion,
)
from mindseye.stage6_protocol import SubjectGeometryRegistry, verify_tensor_cache_sha256
from mindseye.stage7_predictability import (
    RIDGE_ALPHAS,
    SUBSPACE_CONFIGS,
    ElectrodePreservingPCA,
    EmpiricalResidualNoiseModel,
    SVDRidgeDesign,
    build_coarse_hidden_state,
    compare_visual_subspaces,
    corrupt_hidden_states_empirically,
    cross_fit_oof_ridge,
    cross_fit_supervised_subspace_predictions,
    evaluate_continuation_regime,
    evaluate_global_predictions,
    evaluate_incremental_spatial_predictability,
    evaluate_spatial_predictions,
    fit_predict_svd_ridge_multi_alpha,
    fit_visual_subspace,
    run_raw_eeg_time_resolved_baseline,
)
from mindseye.stage7_targets import (
    UBM_RELATIVE_DEPTHS,
    DiskIntermediateDINOStore,
    _load_rgb_batch,
    decompose_dino_patches,
    enforce_zero_spatial_mean,
    extract_and_cache_dino_layer_bank,
    extract_ubm_intermediate_tokens,
    pool_spatial_residuals,
    recompose_dino_patches,
    resolve_ubm_depth_indices,
    upsample_spatial_grid_tokens,
)

PILOT_SUBJECTS_DEFAULT = ("sub-01", "sub-05", "sub-08")
ALL_TRAIN_SUBJECTS = tuple(f"sub-{i:02d}" for i in range(1, 10))
TRANSFER_SUBJECTS = ("sub-10",)


def _peak_rss_gb() -> float:
    # Linux ru_maxrss is in KiB
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)


def _peak_vram_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.max_memory_allocated()) / (1024.0**3)


def _check_memory_headroom(tag: str, min_free_frac: float = 0.20) -> dict[str, Any]:
    status = read_cgroup_memory_status()
    limit_b = status.get("limit_bytes")
    cur_b = status.get("current_bytes")
    free_frac = None
    if limit_b and cur_b and limit_b > 0:
        free_frac = max(0.0, float(limit_b - cur_b) / float(limit_b))
        if free_frac < min_free_frac:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            status = read_cgroup_memory_status()
            cur_b = status.get("current_bytes")
            free_frac = max(0.0, float(limit_b - cur_b) / float(limit_b)) if cur_b else free_frac
    info = {
        "tag": tag,
        "cgroup": status,
        "free_frac": free_frac,
        "peak_rss_gb": round(_peak_rss_gb(), 3),
        "peak_vram_gb": round(_peak_vram_gb(), 3),
    }
    print(
        f"[S7.0:Mem:{tag}] rss_peak={info['peak_rss_gb']:.2f}GiB "
        f"vram_peak={info['peak_vram_gb']:.2f}GiB free_frac={free_frac}",
        flush=True,
    )
    return info


def _split_subject_trials(
    meta: Mapping[str, Any],
    *,
    train_fit_set: set[str],
    dev_select_set: set[str],
    dev_calib_set: set[str],
    dev_eval_set: set[str] | None = None,
    first_trial_only: bool = True,
    subject: str = "",
    require_full_val_coverage: bool = True,
) -> dict[str, Any]:
    """Build exact trial row indices and image IDs for train_fit, dev_select, dev_calib.

    Exact Stage 6.7 / 6.8 multisubject cache schema:
    - `train_fit` lives strictly in `meta["train_rows"]` (`train_x`).
    - `dev_select` and `dev_calib` live strictly in `meta["val_multirep_rows"]` (`val_multirep_x`),
      disjoint from `dev_eval` (which also resides in `val_multirep_rows` / `val_holdout_rows` and
      is NEVER selected here).
    - Keeps first-trial preselection when `first_trial_only=True` (matching Stage 6.7/6.8).
    """
    train_rows = meta["train_rows"]
    val_rows = meta["val_multirep_rows"]
    eval_forbidden = set(dev_eval_set) if dev_eval_set is not None else set()

    tr_indices: list[int] = []
    tr_ids: list[str] = []
    for idx, r in enumerate(train_rows):
        iid = str(r["image_id"])
        if iid in dev_select_set or iid in dev_calib_set or iid in eval_forbidden:
            raise ValueError(
                f"Split leakage in {subject or 'subject'}: reserved image '{iid}' found in train_rows!"
            )
        if iid in train_fit_set:
            tr_indices.append(int(idx))
            tr_ids.append(iid)

    sel_indices: list[int] = []
    sel_ids: list[str] = []
    cal_indices: list[int] = []
    cal_ids: list[str] = []
    seen_sel: set[str] = set()
    seen_cal: set[str] = set()
    grouped: dict[str, dict[str, list[int]]] = {"dev_select": {}, "dev_calib": {}}

    for idx, r in enumerate(val_rows):
        iid = str(r["image_id"])
        if iid in dev_select_set:
            grouped["dev_select"].setdefault(iid, []).append(int(idx))
            if (not first_trial_only) or (iid not in seen_sel):
                seen_sel.add(iid)
                sel_indices.append(int(idx))
                sel_ids.append(iid)
        elif iid in dev_calib_set:
            grouped["dev_calib"].setdefault(iid, []).append(int(idx))
            if (not first_trial_only) or (iid not in seen_cal):
                seen_cal.add(iid)
                cal_indices.append(int(idx))
                cal_ids.append(iid)

    # Mandatory non-emptiness, disjointness, and coverage assertions
    if not tr_indices:
        raise ValueError(f"{subject or 'subject'}: train_fit split is empty!")
    if not sel_indices:
        raise ValueError(f"{subject or 'subject'}: dev_select split is empty (checked val_multirep_rows)!")
    if not cal_indices:
        raise ValueError(f"{subject or 'subject'}: dev_calib split is empty (checked val_multirep_rows)!")

    tr_id_set, sel_id_set, cal_id_set = set(tr_ids), set(sel_ids), set(cal_ids)
    if not tr_id_set.isdisjoint(sel_id_set) or not tr_id_set.isdisjoint(cal_id_set) or not sel_id_set.isdisjoint(cal_id_set):
        raise ValueError(f"{subject or 'subject'}: overlap detected across train_fit / dev_select / dev_calib!")
    if eval_forbidden and (not sel_id_set.isdisjoint(eval_forbidden) or not cal_id_set.isdisjoint(eval_forbidden)):
        raise ValueError(f"{subject or 'subject'}: dev_eval IDs leaked into dev_select or dev_calib!")
    if require_full_val_coverage:
        if sel_id_set != dev_select_set:
            raise ValueError(
                f"{subject or 'subject'}: dev_select coverage mismatch "
                f"({len(sel_id_set)}/{len(dev_select_set)} expected images in val_multirep_rows)"
            )
        if cal_id_set != dev_calib_set:
            raise ValueError(
                f"{subject or 'subject'}: dev_calib coverage mismatch "
                f"({len(cal_id_set)}/{len(dev_calib_set)} expected images in val_multirep_rows)"
            )

    return {
        "train_fit_source": "train_x",
        "dev_select_source": "val_multirep_x",
        "dev_calib_source": "val_multirep_x",
        "train_fit_rows": tr_indices,
        "train_fit_ids": tr_ids,
        "dev_select_rows": sel_indices,
        "dev_select_ids": sel_ids,
        "dev_calib_rows": cal_indices,
        "dev_calib_ids": cal_ids,
        "dev_select_all_rows_by_id": grouped["dev_select"],
        "dev_calib_all_rows_by_id": grouped["dev_calib"],
    }


def _extract_subject_compressed_ubm_features(
    *,
    ubm_model: Any,
    backbone_name: str,
    subject: str,
    eeg_store: DiskStreamingSubjectEEGStore,
    channel_positions: torch.Tensor,
    split_info: Mapping[str, Any],
    cache_dir: Path,
    k_per_electrode: int = 32,
    ubm_batch_size: int = 256,
    device: torch.device,
) -> tuple[dict[int, dict[str, torch.Tensor]], dict[str, Any]]:
    """Extract UBM intermediate tokens for one (backbone, subject), compress with train-only
    ElectrodePreservingPCA, cache compact float32 features, and free raw FP16 tokens."""
    tr_rows = split_info["train_fit_rows"]
    sel_rows = split_info["dev_select_rows"]
    cal_rows = split_info["dev_calib_rows"]
    n_tr = len(tr_rows)
    n_sel = len(sel_rows)
    n_cal = len(cal_rows)
    assert n_tr > 0 and n_sel > 0 and n_cal > 0, (
        f"Empty EEG splits for {subject}: train={n_tr}, select={n_sel}, calib={n_cal}"
    )

    feat_path = cache_dir / f"ubm_v2_{backbone_name}_{subject}_k{k_per_electrode}.pt"
    if feat_path.exists():
        loaded = torch.load(feat_path, map_location="cpu", weights_only=False)
        sig = loaded.get("split_signature", {})
        if (
            sig.get("schema") == "v2_val_multirep"
            and sig.get("n_train") == n_tr
            and sig.get("n_select") == n_sel
            and sig.get("n_calib") == n_cal
        ):
            return loaded["features"], loaded["meta"]

    # Fetch training EEG from train_x and selection/calibration EEG from val_multirep_x separately
    x_tr = eeg_store.fetch_rows(subject, "train_x", tr_rows, dtype=torch.float32)
    x_val = eeg_store.fetch_rows(subject, "val_multirep_x", sel_rows + cal_rows, dtype=torch.float32)
    x_all = torch.cat([x_tr, x_val], dim=0)
    del x_tr, x_val

    tokens_by_layer, ubm_meta = extract_ubm_intermediate_tokens(
        ubm_model,
        x_all,
        channel_positions,
        relative_depths=UBM_RELATIVE_DEPTHS,
        batch_size=ubm_batch_size,
        device=device,
        output_dtype=torch.float16,
        verify_final_layer=True,
    )
    del x_all

    features_by_layer: dict[int, dict[str, torch.Tensor]] = {}
    for lid, tok in tokens_by_layer.items():
        tok_tr = tok[:n_tr]
        tok_sel = tok[n_tr : n_tr + n_sel]
        tok_cal = tok[n_tr + n_sel :]
        epca = ElectrodePreservingPCA.fit(tok_tr, k_per_electrode=k_per_electrode, device=device)
        features_by_layer[int(lid)] = {
            "x_train": epca.transform(tok_tr).to(dtype=torch.float32),
            "x_select": epca.transform(tok_sel).to(dtype=torch.float32),
            "x_calib": epca.transform(tok_cal).to(dtype=torch.float32),
        }
    print(
        f"[S7.0:UBM] Extracted & compressed {backbone_name} {subject}: "
        f"layers={sorted(features_by_layer.keys())} tr={n_tr} sel={n_sel} cal={n_cal} "
        f"final_eq_diff={ubm_meta.get('final_layer_max_abs_diff')}",
        flush=True,
    )
    del tokens_by_layer
    gc.collect()

    cache_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "split_signature": {
                "schema": "v2_val_multirep",
                "n_train": n_tr,
                "n_select": n_sel,
                "n_calib": n_cal,
            },
            "features": features_by_layer,
            "meta": ubm_meta,
        },
        feat_path,
    )
    return features_by_layer, ubm_meta


def _probe_single_target_cell(
    *,
    design: SVDRidgeDesign,
    x_sel_v: torch.Tensor,
    x_cal_v: torch.Tensor,
    y_train: torch.Tensor,
    y_select: torch.Tensor,
    y_calib: torch.Tensor,
    target_kind: str,
    calib_image_ids: Sequence[str] | None = None,
    select_gallery_targets: torch.Tensor | None = None,
    calib_gallery_targets: torch.Tensor | None = None,
    select_gallery_indices: Sequence[int] | None = None,
    calib_gallery_indices: Sequence[int] | None = None,
    alphas: Sequence[float] = RIDGE_ALPHAS,
) -> dict[str, Any]:
    """Fit multi-alpha ridge from pre-factored SVD design; select alpha strictly on dev_select.

    Performance: during alpha sweep, computes ONLY the scalar selection criterion
    (centered global cosine or flattened zero-mean spatial cosine) directly on GPU,
    avoiding full CPU metrics/transfers for rejected alphas. Full metrics (retrieval,
    R^2, patch localization, shuffled controls) run ONCE for the winning alpha.
    """
    sel_preds, y_tr_mean = fit_predict_svd_ridge_multi_alpha(
        design, y_train, x_sel_v, alphas=alphas
    )
    dev = y_tr_mean.device
    y_sel_dev = y_select.to(device=dev, dtype=torch.float32)
    if target_kind == "global":
        y_sel_c = y_sel_dev - y_tr_mean
    else:
        y_sel_zm_flat = (y_sel_dev - y_sel_dev.mean(dim=1, keepdim=True)).flatten(1)

    best_alpha = float(alphas[0])
    best_score = -1e9
    for a in alphas:
        af = float(a)
        p_dev = sel_preds[af]
        if target_kind == "global":
            score = float(F.cosine_similarity(p_dev - y_tr_mean, y_sel_c, dim=-1, eps=1e-8).mean().item())
        else:
            p_zm_flat = (p_dev - p_dev.mean(dim=1, keepdim=True)).flatten(1)
            score = float(F.cosine_similarity(p_zm_flat, y_sel_zm_flat, dim=-1, eps=1e-8).mean().item())
        if score > best_score:
            best_score = score
            best_alpha = af

    best_sel_pred_dev = sel_preds[best_alpha]
    if target_kind == "global":
        best_sel_metrics = evaluate_global_predictions(
            best_sel_pred_dev,
            y_select,
            train_mean=y_tr_mean,
            gallery_targets=select_gallery_targets,
            gallery_true_indices=select_gallery_indices,
        )
    else:
        best_sel_metrics = evaluate_spatial_predictions(best_sel_pred_dev, y_select)
    best_sel_pred = best_sel_pred_dev.detach().cpu()

    cal_preds, _ = fit_predict_svd_ridge_multi_alpha(
        design, y_train, x_cal_v, alphas=(best_alpha,)
    )
    cal_pred_dev = cal_preds[best_alpha]
    if target_kind == "global":
        cal_metrics = evaluate_global_predictions(
            cal_pred_dev,
            y_calib,
            train_mean=y_tr_mean,
            gallery_targets=calib_gallery_targets,
            gallery_true_indices=calib_gallery_indices,
        )
    else:
        cal_metrics = evaluate_spatial_predictions(
            cal_pred_dev, y_calib, image_ids=calib_image_ids
        )
    cal_pred = cal_pred_dev.detach().cpu()
    return {
        "best_alpha": best_alpha,
        "dev_select": best_sel_metrics,
        "dev_calib": cal_metrics,
        "select_pred": best_sel_pred,
        "calib_pred": cal_pred,
    }


@torch.no_grad()
def _stream_highres_spatial_probes(
    *,
    rae_model: Any,
    dino_store: DiskIntermediateDINOStore,
    image_path_by_id: Mapping[str, str],
    train_fit_unique_ids: Sequence[str],
    designs_by_subject: Mapping[str, dict[str, Any]],
    layers: Sequence[int] = DINO_CANDIDATE_LAYERS,
    batch_size: int = 64,
    device: torch.device,
    ckpt_path: Path | None = None,
    config_digest: str | None = None,
) -> dict[int, dict[str, dict[str, Any]]]:
    """Stream train_fit images per DINO layer to probe 8x8 and 16x16 spatial residuals
    without storing 4.8 GB/layer train_fit 16x16 shards on disk. Supports atomic per-layer
    checkpointing and resume via `ckpt_path`, bound to `config_digest`."""
    geom = inspect_dino_encoder_geometry(rae_model)
    num_patches = geom["num_patches"]
    hidden_dim = geom["hidden_dim"]
    subj_list = list(designs_by_subject.keys())

    # Resume completed layers from atomic checkpoint ONLY when schema, subjects, AND config_digest match
    results: dict[int, dict[str, dict[str, Any]]] = {}
    if ckpt_path is not None and ckpt_path.exists():
        loaded = json.loads(ckpt_path.read_text(encoding="utf-8"))
        digest_ok = (config_digest is None) or (loaded.get("config_digest") == config_digest)
        if loaded.get("schema") == "v2_val_multirep" and loaded.get("subjects") == subj_list and digest_ok:
            for k, v in loaded.get("results", {}).items():
                lid_k = int(k)
                if all(s in v for s in subj_list):
                    results[lid_k] = v
            if results:
                print(
                    f"[S7.0:HighRes] Resumed {ckpt_path.name} (digest={config_digest}) with completed DINO layers={sorted(results.keys())}",
                    flush=True,
                )
        else:
            print(
                f"[S7.0:HighRes] Ignoring stale {ckpt_path.name} (saved_digest={loaded.get('config_digest')}, expected={config_digest})",
                flush=True,
            )

    pending_layers = [int(l) for l in layers if int(l) not in results]
    if not pending_layers:
        print("[S7.0:HighRes] All requested DINO layers already checkpointed; skipping streaming.", flush=True)
        return {int(l): results[int(l)] for l in layers}

    # Map unique train_fit image_id -> position in train_fit_unique_ids
    uniq_ids = list(train_fit_unique_ids)
    id_to_u = {iid: idx for idx, iid in enumerate(uniq_ids)}
    n_uniq = len(uniq_ids)

    # Precompute summed U^T per unique train image for each subject!
    # Since U^T Y = sum_trial u_trial * y_{img(trial)} = (U_grouped)^T Y_unique,
    # grouping rows of U by unique image reduces the accumulation to [r, n_uniq] once!
    subj_u_grouped: dict[str, torch.Tensor] = {}
    subj_counts: dict[str, torch.Tensor] = {}
    for subj, info in designs_by_subject.items():
        design: SVDRidgeDesign = info["design"]
        r_dim = int(design.u.shape[1])
        u_cpu = design.u.detach().cpu().float()  # [N_tr, r]
        u_g = torch.zeros((n_uniq, r_dim), dtype=torch.float32)
        cnt = torch.zeros((n_uniq,), dtype=torch.float32)
        for row_i, iid in enumerate(info["train_ids"]):
            u_idx = id_to_u[iid]
            u_g[u_idx] += u_cpu[row_i]
            cnt[u_idx] += 1.0
        subj_u_grouped[subj] = u_g.to(device=device)  # [U_tr, r]
        subj_counts[subj] = cnt.to(device=device)  # [U_tr]

    # Load train_position_mean per pending layer
    pos_means: dict[int, torch.Tensor] = {}
    for lid in pending_layers:
        sh = dino_store.load_layer(lid, keys=("train_position_mean",), dtype=torch.float32)
        pos_means[int(lid)] = sh["train_position_mean"].to(device=device)

    for lid in pending_layers:
        t_layer = time.time()
        print(f"[S7.0:HighRes] Streaming 8x8 & 16x16 train_fit ridge for DINO layer {lid} (GPU-accumulated)...", flush=True)
        ut_y8_gpu: dict[str, torch.Tensor] = {}
        ut_y16_gpu: dict[str, torch.Tensor] = {}
        sum_y8_gpu: dict[str, torch.Tensor] = {}
        sum_y16_gpu: dict[str, torch.Tensor] = {}
        n_tr_by_subj: dict[str, int] = {}
        for subj in subj_list:
            info = designs_by_subject[subj]
            r_dim = int(info["design"].u.shape[1])
            n_tr_by_subj[subj] = int(info["design"].n_samples)
            ut_y8_gpu[subj] = torch.zeros((r_dim, 64 * hidden_dim), dtype=torch.float32, device=device)
            ut_y16_gpu[subj] = torch.zeros((r_dim, num_patches * hidden_dim), dtype=torch.float32, device=device)
            sum_y8_gpu[subj] = torch.zeros((64 * hidden_dim,), dtype=torch.float32, device=device)
            sum_y16_gpu[subj] = torch.zeros((num_patches * hidden_dim,), dtype=torch.float32, device=device)

        pos_mu = pos_means[lid]
        for start in range(0, n_uniq, int(batch_size)):
            end = min(n_uniq, start + int(batch_size))
            batch_paths = [image_path_by_id[iid] for iid in uniq_ids[start:end]]
            rgb = _load_rgb_batch(batch_paths).to(device=device, dtype=torch.float32)
            h = extract_dino_intermediate_hidden_states(rae_model, rgb, layers=(lid,))[lid]
            parts = split_dino_hidden_state(h, num_patches=num_patches)
            _g, s16 = decompose_dino_patches(parts["patches"], pos_mu)
            s8 = pool_spatial_residuals(s16, resolutions=(8,))[8]
            y8_b = s8.reshape(end - start, -1)  # [B, 64*D] on GPU
            y16_b = s16.reshape(end - start, -1)  # [B, 256*D] on GPU

            for subj in subj_list:
                ug_b = subj_u_grouped[subj][start:end]  # [B, r]
                cnt_b = subj_counts[subj][start:end]  # [B]
                ut_y8_gpu[subj].addmm_(ug_b.T, y8_b)
                sum_y8_gpu[subj].addmv_(y8_b.T, cnt_b)
                ut_y16_gpu[subj].addmm_(ug_b.T, y16_b)
                sum_y16_gpu[subj].addmv_(y16_b.T, cnt_b)

        t_stream = time.time() - t_layer
        # Single final transfer to CPU (143x less PCIe traffic than per-batch transfer)
        ut_y8 = {s: t.detach().cpu() for s, t in ut_y8_gpu.items()}
        ut_y16 = {s: t.detach().cpu() for s, t in ut_y16_gpu.items()}
        sum_y8 = {s: t.detach().cpu() for s, t in sum_y8_gpu.items()}
        sum_y16 = {s: t.detach().cpu() for s, t in sum_y16_gpu.items()}
        del ut_y8_gpu, ut_y16_gpu, sum_y8_gpu, sum_y16_gpu
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Load eval 8x8 & 16x16 for this single layer
        sh = dino_store.load_layer(
            lid, keys=("eval_spatial_8x8", "eval_spatial_16x16"), dtype=torch.float32
        )
        ev_s8_all = sh["eval_spatial_8x8"]
        ev_s16_all = sh["eval_spatial_16x16"]

        layer_res: dict[str, dict[str, Any]] = {}
        for subj, info in designs_by_subject.items():
            design: SVDRidgeDesign = info["design"]
            sel_v = info["x_sel_v"]
            cal_v = info["x_cal_v"]
            sel_pos = [dino_store.eval_id_to_pos[i] for i in info["select_ids"]]
            cal_pos = [dino_store.eval_id_to_pos[i] for i in info["calib_ids"]]
            y8_sel = ev_s8_all[sel_pos]
            y8_cal = ev_s8_all[cal_pos]
            y16_sel = ev_s16_all[sel_pos]
            y16_cal = ev_s16_all[cal_pos]

            # Note: design.u has zero column sums (since X_tr was centered), so U^T (Y - y_mean) == U^T Y!
            y8_mean = sum_y8[subj] / float(n_tr_by_subj[subj])
            y16_mean = sum_y16[subj] / float(n_tr_by_subj[subj])

            def _eval_highres(ut_y_cpu, y_mu_cpu, y_sel_t, y_cal_t, n_tok):
                # Single-pass chunk-outer GPU alpha selection: loads each column chunk ONCE
                # across all alphas (18x less PCIe traffic), then runs full spatial metrics
                # ONCE on GPU for the winning alpha!
                s = design.s
                s2 = s * s
                r_dim_i = int(ut_y_cpu.shape[0])
                d_flat = n_tok * hidden_dim
                col_step = 32 * hidden_dim
                n_sel_i = int(sel_v.shape[0])
                n_cal_i = int(cal_v.shape[0])
                alphas_f = [float(a) for a in RIDGE_ALPHAS]
                sel_w_all = [sel_v * (s / (s2 + af)).unsqueeze(0) for af in alphas_f]

                # Exact per-alpha spatial mean [N_sel, D] via linearity (zero extra chunk pass)
                ut_y_tok_mean = ut_y_cpu.view(r_dim_i, n_tok, hidden_dim).mean(dim=1).to(device=device)
                y_mu_tok_mean = y_mu_cpu.view(n_tok, hidden_dim).mean(dim=0).to(device=device)
                p_mean_all = [sw @ ut_y_tok_mean + y_mu_tok_mean for sw in sel_w_all]

                y_sel_zm = (y_sel_t - y_sel_t.mean(dim=1, keepdim=True)).to(dtype=torch.float32)
                y_sel_norm = torch.linalg.norm(y_sel_zm.flatten(1), dim=-1).clamp_min(1e-8).to(device=device)
                dots = [torch.zeros((n_sel_i,), dtype=torch.float32, device=device) for _ in alphas_f]
                p_sqs = [torch.zeros((n_sel_i,), dtype=torch.float32, device=device) for _ in alphas_f]

                for c0 in range(0, d_flat, col_step):
                    c1 = min(d_flat, c0 + col_step)
                    t0, t1 = c0 // hidden_dim, c1 // hidden_dim
                    ut_chunk = ut_y_cpu[:, c0:c1].to(device=device)
                    mu_chunk = y_mu_cpu[c0:c1].to(device=device)
                    y_zm_chunk = y_sel_zm[:, t0:t1, :].to(device=device)
                    for ai, sw in enumerate(sel_w_all):
                        tok_chunk = (sw @ ut_chunk + mu_chunk).view(n_sel_i, t1 - t0, hidden_dim)
                        p_zm = tok_chunk - p_mean_all[ai].unsqueeze(1)
                        dots[ai] += (p_zm * y_zm_chunk).sum(dim=(1, 2))
                        p_sqs[ai] += (p_zm * p_zm).sum(dim=(1, 2))
                    del ut_chunk, mu_chunk, y_zm_chunk

                best_idx = 0
                best_sc = -1e9
                for ai in range(len(alphas_f)):
                    sc = float((dots[ai] / (torch.sqrt(p_sqs[ai]).clamp_min(1e-8) * y_sel_norm)).mean().item())
                    if sc > best_sc:
                        best_sc = sc
                        best_idx = ai
                best_a = alphas_f[best_idx]
                del ut_y_tok_mean, y_mu_tok_mean, p_mean_all, y_sel_zm, y_sel_norm, dots, p_sqs

                # Full dev_select & dev_calib evaluation ONCE on GPU for selected best_a
                filt = (s / (s2 + best_a)).unsqueeze(0)
                sel_w = sel_v * filt
                pred_sel_gpu = torch.empty((n_sel_i, d_flat), dtype=torch.float32, device=device)
                for c0 in range(0, d_flat, col_step):
                    c1 = min(d_flat, c0 + col_step)
                    pred_sel_gpu[:, c0:c1] = sel_w @ ut_y_cpu[:, c0:c1].to(device=device) + y_mu_cpu[c0:c1].to(device=device)
                best_sel_m = evaluate_spatial_predictions(
                    pred_sel_gpu.view(-1, n_tok, hidden_dim), y_sel_t.to(device=device)
                )
                del pred_sel_gpu

                cal_w = cal_v * filt
                pred_cal_gpu = torch.empty((n_cal_i, d_flat), dtype=torch.float32, device=device)
                for c0 in range(0, d_flat, col_step):
                    c1 = min(d_flat, c0 + col_step)
                    pred_cal_gpu[:, c0:c1] = cal_w @ ut_y_cpu[:, c0:c1].to(device=device) + y_mu_cpu[c0:c1].to(device=device)
                cal_m = evaluate_spatial_predictions(
                    pred_cal_gpu.view(-1, n_tok, hidden_dim),
                    y_cal_t.to(device=device),
                    image_ids=info["calib_ids"],
                )
                del pred_cal_gpu
                return {
                    "best_alpha": best_a,
                    "dev_select": best_sel_m,
                    "dev_calib": cal_m,
                }

            res_8 = _eval_highres(ut_y8[subj], y8_mean, y8_sel, y8_cal, 64)
            res_16 = _eval_highres(ut_y16[subj], y16_mean, y16_sel, y16_cal, num_patches)
            layer_res[subj] = {"spatial_8x8": res_8, "spatial_16x16": res_16}

        results[lid] = layer_res
        del ut_y8, ut_y16, sum_y8, sum_y16, ev_s8_all, ev_s16_all, sh
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Atomic per-layer checkpoint immediately after each completed DINO layer
        if ckpt_path is not None:
            write_json(
                ckpt_path,
                {
                    "schema": "v2_val_multirep",
                    "subjects": subj_list,
                    "config_digest": config_digest,
                    "results": {str(k): v for k, v in results.items()},
                },
            )
        s8_m = float(np.mean([layer_res[s]["spatial_8x8"]["dev_calib"]["spatial_cos"] for s in subj_list]))
        s16_m = float(np.mean([layer_res[s]["spatial_16x16"]["dev_calib"]["spatial_cos"] for s in subj_list]))
        print(
            f"[S7.0:HighRes] Completed & checkpointed DINO layer L{lid:02d} in {time.time() - t_layer:.1f}s "
            f"(stream={t_stream:.1f}s) | 8x8_cal={s8_m:.4f} 16x16_cal={s16_m:.4f}",
            flush=True,
        )

    return {int(l): results[int(l)] for l in layers}


def _plot_ubm_x_dino_heatmaps(
    matrix_summary: Mapping[str, Any],
    *,
    ubm_layers: Sequence[int],
    dino_layers: Sequence[int],
    out_path: Path,
) -> None:
    """Render 2x2 heatmap grid: (Pretrained UBM vs Stage 6.7 LoRA) x (Global Cos vs 4x4 Spatial Cos)."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=160)
    backbones = ("pretrained_ubm_v01", "stage6_7_ubm_lora")
    bb_titles = {
        "pretrained_ubm_v01": "Pretrained UBM Base v0.1",
        "stage6_7_ubm_lora": "Stage 6.7 Trained UBM-LoRA",
    }
    metrics = (
        ("global_centered_cos", "Global Centered Cosine (dev_select)", "viridis"),
        ("spatial_4x4_cos", "4x4 Spatial Residual Cosine (dev_select)", "magma"),
    )
    for row_i, bb in enumerate(backbones):
        for col_i, (mkey, mtitle, cmap) in enumerate(metrics):
            ax = axes[row_i, col_i]
            mat = np.zeros((len(ubm_layers), len(dino_layers)), dtype=np.float64)
            for ui, ul in enumerate(ubm_layers):
                for di, dl in enumerate(dino_layers):
                    mat[ui, di] = float(matrix_summary[bb][str(ul)][str(dl)][mkey])
            im = ax.imshow(mat, cmap=cmap, aspect="auto")
            ax.set_xticks(range(len(dino_layers)))
            ax.set_xticklabels([f"L{l}" for l in dino_layers])
            ax.set_yticks(range(len(ubm_layers)))
            ax.set_yticklabels([f"UBM L{l}" for l in ubm_layers])
            ax.set_xlabel("DINOv2-Large Block (1-based)")
            ax.set_ylabel("UBM Block (1-based)")
            ax.set_title(f"{bb_titles[bb]}\n{mtitle}", fontsize=10, fontweight="bold")
            for ui in range(len(ubm_layers)):
                for di in range(len(dino_layers)):
                    val = mat[ui, di]
                    ax.text(
                        di,
                        ui,
                        f"{val:.4f}",
                        ha="center",
                        va="center",
                        color="white" if val < (mat.min() + 0.65 * (mat.max() - mat.min() + 1e-8)) else "black",
                        fontsize=8.5,
                        fontweight="bold",
                    )
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(
        "Stage 7.0 — UBM Depth x DINO Layer Predictability Audit (sub-01, sub-05, sub-08 macro avg)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_layer_and_continuation_curves(
    *,
    dino_layers: Sequence[int],
    best_ubm_curves: Mapping[str, Any],
    continuation_summary: Mapping[str, Any],
    raw_eeg_bins: Sequence[Mapping[str, Any]],
    out_path: Path,
) -> None:
    """Render 2x2 diagnostic summary: DINO depth curves, continuation amplification,
    decoded ConvNeXt 2-way across layers, and raw EEG time-resolved baseline."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), dpi=160)
    xs = list(dino_layers)

    # Panel 1: DINO layer predictability (Global & multi-scale spatial on dev_calib)
    ax = axes[0, 0]
    ax.plot(xs, [best_ubm_curves[str(l)]["global_centered_cos_calib"] for l in xs], "o-", lw=2, label="Global centered cos")
    ax.plot(xs, [best_ubm_curves[str(l)]["spatial_2x2_cos_calib"] for l in xs], "s-", lw=2, label="Spatial 2x2 cos")
    ax.plot(xs, [best_ubm_curves[str(l)]["spatial_4x4_cos_calib"] for l in xs], "^-", lw=2, label="Spatial 4x4 cos")
    if "spatial_8x8_cos_calib" in best_ubm_curves[str(xs[0])]:
        ax.plot(xs, [best_ubm_curves[str(l)]["spatial_8x8_cos_calib"] for l in xs], "v--", lw=1.6, label="Spatial 8x8 cos")
        ax.plot(xs, [best_ubm_curves[str(l)]["spatial_16x16_cos_calib"] for l in xs], "d--", lw=1.6, label="Spatial 16x16 cos")
    ax.set_xticks(xs)
    ax.set_xlabel("DINOv2-Large Block")
    ax.set_ylabel("Cosine Similarity (dev_calib)")
    ax.set_title("Predictability vs DINO Depth (Winning UBM)", fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 2: Frozen DINO continuation error amplification ratio
    ax = axes[0, 1]
    for regime, style, label in (
        ("pca_512", "o-", "PCA-512 projected"),
        ("gt_global_coarse_4x4_mean_spec", "s-", "GT global + 4x4 coarse (mean spec)"),
        ("empirically_corrupted", "^-", "OOF empirically corrupted"),
        ("ridge_pred_special", "d-", "Actual EEG ridge (pred spec)"),
    ):
        vals = [continuation_summary[str(l)][regime]["error_amplification_ratio"] for l in xs]
        ax.plot(xs, vals, style, lw=2, label=label)
    ax.axhline(1.0, color="gray", ls="--", lw=1, label="1.0x (no amplification)")
    ax.set_xticks(xs)
    ax.set_xlabel("Continuation Start Layer L")
    ax.set_ylabel("Error Amplification Ratio (out_rel / in_rel)")
    ax.set_title("Frozen DINO Continuation Error Amplification", fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 3: Decoded ConvNeXt 2-way across continuation start layers
    ax = axes[1, 0]
    for regime, style, label in (
        ("exact_gt", "k--", "Exact GT continuation oracle"),
        ("gt_global_coarse_4x4_mean_spec", "s-", "GT global + 4x4 (mean spec)"),
        ("empirically_corrupted", "^-", "OOF empirically corrupted"),
        ("ridge_pred_special", "o-", "Actual EEG ridge (pred spec)"),
        ("ridge_mean_special", "v--", "Actual EEG ridge (mean spec)"),
    ):
        vals = [continuation_summary[str(l)][regime]["decoded"]["convnext_2way"] for l in xs]
        ax.plot(xs, vals, style, lw=2, label=label)
    ax.axhline(0.50, color="gray", ls=":", lw=1, label="Chance (0.50)")
    ax.set_xticks(xs)
    ax.set_xlabel("Continuation Start Layer L")
    ax.set_ylabel("Decoded ConvNeXt 2-way (dev_calib 128)")
    ax.set_title("Frozen RAE Decoded Identification via Continuation", fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 4: Time-resolved raw EEG diagnostic baseline
    ax = axes[1, 1]
    t_mid = [0.5 * (float(b["start_ms"]) + float(b["end_ms"])) for b in raw_eeg_bins]
    g_cos = [float(b["global_calib"]["global_centered_cos"]) for b in raw_eeg_bins]
    s_cos = [float(b["spatial_4x4_calib"]["spatial_cos"]) for b in raw_eeg_bins]
    ax.plot(t_mid, g_cos, "o-", lw=2, label="Raw EEG Global cos")
    ax.plot(t_mid, s_cos, "s-", lw=2, label="Raw EEG 4x4 Spatial cos")
    ax.set_xlabel("Post-stimulus Window Midpoint (ms)")
    ax.set_ylabel("Cosine Similarity (dev_calib)")
    ax.set_title("Diagnostic Time-Resolved Raw EEG Ridge (50 ms bins)", fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle("Stage 7.0 — DINO Depth, Continuation Feasibility & Raw EEG Diagnostics", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


@functools.lru_cache(maxsize=None)
def _resolve_stimulus_path_cached(raw_path: str, things_root_str: str) -> str:
    """Memoized stimulus path resolution preferring `things_root/stimuli/...` (e.g. NVMe)."""
    marker = "/stimuli/"
    if marker in raw_path:
        rel = raw_path.split(marker, 1)[1]
        cand = Path(things_root_str) / "stimuli" / rel
        if cand.exists():
            return str(cand)
    return str(Path(raw_path))


def _resolve_stimulus_path(raw_path: str, things_root: Path) -> str:
    """Prefer `things_root/stimuli/...` (e.g. fast local NVMe) whenever present, else `raw_path`."""
    return _resolve_stimulus_path_cached(str(raw_path), str(things_root))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage 7.0 — Representation Predictability Audit")
    ap.add_argument("--s67-dir", type=Path, default=Path("/workspace/things-eeg2/stage6_7_multisubject"))
    ap.add_argument("--neuro-cache-dir", type=Path, default=Path("/workspace/things-eeg2/stage6_7_neuro_cache"))
    ap.add_argument("--cache-tag", type=str, default="_ses-04_task-train_run-05_s0_d0.5_s67")
    ap.add_argument(
        "--sub01-s66-neuro-cache-json",
        type=Path,
        default=Path("/workspace/things-eeg2/stage5-neuro-cache/sub-01_ses-04_task-train_run-05_s0_d0.5.json"),
    )
    ap.add_argument("--sub01-manifest", type=Path, default=Path("/workspace/things-eeg2/dev.jsonl"))
    ap.add_argument("--things-root", type=Path, default=Path("/workspace/things-eeg2/nm000232"))
    ap.add_argument(
        "--a0-artifact-dir",
        type=Path,
        default=Path("/workspace/things-eeg2/stage6_1_recovery/run_a0_incumbent_loss"),
    )
    ap.add_argument("--expected-a0-sha256", type=str, default=s66.DEFAULT_EXPECTED_A0_SHA256)
    ap.add_argument("--cohort-json", type=Path, default=ROOT / "docs/assets/audit/reconstruction_audit.json")
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/workspace/things-eeg2/stage7_0_predictability"),
    )
    ap.add_argument("--split-seed", type=int, default=20260501)
    ap.add_argument("--seed", type=int, default=33)
    ap.add_argument("--pilot-subjects", nargs="+", default=list(PILOT_SUBJECTS_DEFAULT))
    ap.add_argument("--k-per-electrode", type=int, default=32)
    ap.add_argument("--dino-batch-size", type=int, default=64)
    ap.add_argument("--ubm-batch-size", type=int, default=256)
    ap.add_argument("--decode-batch-size", type=int, default=16)
    ap.add_argument("--calib-decode-count", type=int, default=128)
    ap.add_argument("--skip-highres", action="store_true", help="Skip 8x8/16x16 streaming probe (debug only)")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    t0 = time.time()
    args = parse_args(argv)
    s62._enforce_fp32_no_tf32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.output_dir)
    dino_cache_dir = out_dir / "dino_cache"
    ubm_feat_dir = out_dir / "ubm_features"
    fig_dir = out_dir / "figures"
    for d in (out_dir, dino_cache_dir, ubm_feat_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)

    mem_log: list[dict[str, Any]] = []
    mem_log.append(_check_memory_headroom("startup"))
    disk_stat = shutil.disk_usage(str(out_dir))
    print(
        f"[S7.0] Starting Stage 7.0 on {device} | output={out_dir} "
        f"| free_disk={disk_stat.free / (1024**3):.1f} GiB",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Exact Stage 6.7 / 6.8 splits and data hygiene audit
    # ------------------------------------------------------------------
    s1_s66_meta = json.loads(args.sub01_s66_neuro_cache_json.read_text(encoding="utf-8"))
    s1_s66_st = args.sub01_s66_neuro_cache_json.with_suffix(".safetensors")
    verify_tensor_cache_sha256(s1_s66_st, s1_s66_meta.get("tensor_sha256"), label="sub-01 s66 neuro cache")

    s1_train_ids = [str(r["image_id"]) for r in s1_s66_meta["train_rows"]]
    dev_eval_ids = sorted(
        {str(r["image_id"]) for r in s1_s66_meta["val_holdout_rows"]}
        | {str(r["image_id"]) for r in s1_s66_meta["val_multirep_rows"]}
    )
    splits = partition_development_images_disjoint(
        s1_train_ids,
        select_fraction=0.10,
        calib_fraction=0.10,
        seed=int(args.split_seed),
        forbidden_eval_ids=dev_eval_ids,
    )
    train_fit_ids = sorted(splits["train_fit_image_ids"])
    dev_select_ids = sorted(splits["dev_select_image_ids"])
    dev_calib_ids = sorted(splits["dev_calib_image_ids"])
    train_fit_set = set(train_fit_ids)
    dev_select_set = set(dev_select_ids)
    dev_calib_set = set(dev_calib_ids)
    dev_eval_set = set(dev_eval_ids)
    dev_all_ids = sorted(train_fit_set | dev_select_set | dev_calib_set | dev_eval_set)

    audit_12 = json.loads(args.cohort_json.read_text(encoding="utf-8"))
    cohort_12_ids = [str(i) for i in audit_12["cohort_image_ids"]]

    # Load all 10 neuro caches for strict audit, keeping sub-10 untouched during probes!
    all_subjects = list(ALL_TRAIN_SUBJECTS) + list(TRANSFER_SUBJECTS)
    subject_metas: dict[str, dict[str, Any]] = {}
    subject_st_paths: dict[str, Path] = {}
    image_map: dict[str, str] = {}
    audit_receipt_path = out_dir / "audit_receipt.json"
    stim_manifest_path = out_dir / "stimulus_paths_manifest.json"
    cached_stim_paths: dict[str, str] = {}
    if stim_manifest_path.exists():
        sm_data = json.loads(stim_manifest_path.read_text(encoding="utf-8"))
        if sm_data.get("things_root") == str(args.things_root) and isinstance(sm_data.get("image_map"), dict):
            cached_stim_paths = {str(k): str(v) for k, v in sm_data["image_map"].items()}
            print(
                f"[S7.0:Stim] Loaded {len(cached_stim_paths)} verified stimulus paths from {stim_manifest_path.name} "
                f"(things_root={args.things_root})",
                flush=True,
            )

    def _populate_subject_meta(subj: str, *, verify_sha: bool) -> None:
        print(f"[S7.0:Audit] Loading subject metadata: {subj}...", flush=True)
        t_json = time.time()
        mp = args.neuro_cache_dir / f"{subj}{args.cache_tag}.json"
        sp = args.neuro_cache_dir / f"{subj}{args.cache_tag}.safetensors"
        meta = json.loads(mp.read_text(encoding="utf-8"))
        if verify_sha:
            verify_tensor_cache_sha256(sp, meta.get("tensor_sha256"), label=f"neuro cache ({subj})")
        dt_json = time.time() - t_json
        t_res = time.time()
        subject_metas[subj] = meta
        subject_st_paths[subj] = sp
        for k in ("train_rows", "val_holdout_rows", "val_multirep_rows"):
            for r in meta[k]:
                iid = str(r["image_id"])
                resolved_p = cached_stim_paths.get(iid) or image_map.get(iid)
                if resolved_p is None:
                    resolved_p = _resolve_stimulus_path(str(r["stimulus_path"]), args.things_root)
                r["stimulus_path"] = resolved_p
                image_map.setdefault(iid, resolved_p)
        dt_res = time.time() - t_res
        print(
            f"[S7.0:Audit] Loaded {subj} | json={dt_json:.2f}s path_resolve={dt_res:.2f}s unique_imgs={len(image_map)}",
            flush=True,
        )

    if audit_receipt_path.exists():
        multisubj_audit = json.loads(audit_receipt_path.read_text(encoding="utf-8"))
        for subj in all_subjects:
            _populate_subject_meta(subj, verify_sha=False)
        print(f"[S7.0:Audit] Loaded verified audit receipt from {audit_receipt_path}", flush=True)
    else:
        for subj in all_subjects:
            _populate_subject_meta(subj, verify_sha=True)

        source_hashes = {iid: sha256_file(image_map[iid]) for iid in dev_all_ids}
        verify_official_test_exclusion(
            manifest_path=args.sub01_manifest,
            dev_image_ids=dev_all_ids,
            neuro_meta=subject_metas["sub-01"],
            things_root=args.things_root,
        )
        multisubj_audit = verify_multisubject_data_audit(
            subject_metas=subject_metas,
            train_subjects=list(ALL_TRAIN_SUBJECTS),
            transfer_subjects=list(TRANSFER_SUBJECTS),
            train_fit_ids=train_fit_ids,
            dev_select_ids=dev_select_ids,
            dev_calib_ids=dev_calib_ids,
            dev_eval_ids=dev_eval_ids,
            source_hashes=source_hashes,
        )
        write_json(audit_receipt_path, multisubj_audit)

    if len(image_map) > len(cached_stim_paths):
        write_json(
            stim_manifest_path,
            {"things_root": str(args.things_root), "count": len(image_map), "image_map": image_map},
        )
    print(
        f"[S7.0:Audit] CLEAN | train_fit={len(train_fit_ids)} dev_select={len(dev_select_ids)} "
        f"dev_calib={len(dev_calib_ids)} dev_eval={len(dev_eval_ids)} (NEVER used for selection)",
        flush=True,
    )

    eeg_store = DiskStreamingSubjectEEGStore(subject_st_paths)
    geo = SubjectGeometryRegistry()
    subj_positions: dict[str, torch.Tensor] = {}
    for subj in all_subjects:
        pos = eeg_store.read_positions(subj)
        subj_positions[subj] = pos
        geo.register(subj, subject_metas[subj]["channels"], pos, require_same_channel_order=True)

    # ------------------------------------------------------------------
    # 2.1 Load pinned RecoveryRAE("large"), verify FP32 continuation equivalence,
    #     and extract FP16 intermediate DINO layer shards + meta_dinov2 L16 ref
    # ------------------------------------------------------------------
    rae = f3._decoder(str(device))
    rae.load()
    rae_inner = rae.model
    assert rae_inner is not None, "RecoveryRAE.load() did not initialize rae.model"
    rae_inner.to(dtype=torch.float32)
    rae_inner.eval()
    assert_all_frozen(rae_inner, "frozen_recovery_rae_large")
    dino_geom = inspect_dino_encoder_geometry(rae_inner)
    print(f"[S7.0:DINO] Inspected encoder geometry: {dino_geom}", flush=True)

    # Mandatory FP32 exact continuation equivalence test BEFORE everything else!
    equiv_rgb = _load_rgb_batch([image_map[i] for i in cohort_12_ids[:4]]).to(device=device, dtype=torch.float32)
    equiv_report = verify_frozen_continuation_equivalence(
        rae_inner, equiv_rgb, layers=DINO_CANDIDATE_LAYERS, atol=1e-4
    )
    all_equiv_ok = all(r["passed"] for r in equiv_report.values())
    print(
        f"[S7.0:Equiv] FP32 exact continuation check across {DINO_CANDIDATE_LAYERS}: "
        f"ALL_PASSED={all_equiv_ok} | max_diffs="
        + ", ".join(f"L{k}:{v['max_abs_diff']:.2e}" for k, v in equiv_report.items()),
        flush=True,
    )
    if not all_equiv_ok:
        raise RuntimeError(f"FP32 FrozenDINOContinuation equivalence FAILED: {equiv_report}")

    # Extract & cache all 6 intermediate DINO layer shards (eval includes dev_select + dev_calib)
    eval_cache_ids = sorted(set(dev_select_ids) | set(dev_calib_ids) | set(cohort_12_ids))
    t_dino = time.time()
    dino_manifest = extract_and_cache_dino_layer_bank(
        rae_inner,
        ordered_image_ids=dev_all_ids,
        image_path_by_id=image_map,
        train_fit_image_ids=train_fit_ids,
        eval_image_ids=eval_cache_ids,
        cache_dir=dino_cache_dir,
        layers=DINO_CANDIDATE_LAYERS,
        batch_size=int(args.dino_batch_size),
        device=device,
    )
    print(f"[S7.0:DINO] Layer bank ready in {time.time() - t_dino:.1f}s", flush=True)
    dino_store = DiskIntermediateDINOStore(dino_cache_dir)
    mem_log.append(_check_memory_headroom("after_dino_cache"))

    # Separate historical meta_dinov2 L16 reference (from Stage 5)
    meta_dino_cache = out_dir / "meta_dinov2_l16_cache"
    meta_dino_cache.mkdir(parents=True, exist_ok=True)
    meta_dino_feats, meta_dino_meta = extract_meta_dinov2_targets(
        image_map=image_map,
        image_ids=dev_all_ids,
        cache_dir=meta_dino_cache,
        device=str(device),
        batch_size=int(args.dino_batch_size),
        include_spatial=True,
    )
    meta_dino_id_to_idx = {iid: idx for idx, iid in enumerate(dev_all_ids)}
    meta_dino_global = torch.from_numpy(
        np.stack([meta_dino_feats[i] for i in dev_all_ids], axis=0)
    ).to(dtype=torch.float32)
    meta_dino_s4 = None
    if "_spatial_4x4" in meta_dino_meta:
        meta_s4_raw = torch.from_numpy(
            np.stack([meta_dino_meta["_spatial_4x4"][i] for i in dev_all_ids], axis=0)
        ).to(dtype=torch.float32)
        tr_meta_idx = [meta_dino_id_to_idx[i] for i in train_fit_ids]
        meta_s4_pos_mu = meta_s4_raw[tr_meta_idx].mean(dim=0, keepdim=True)
        meta_dino_s4 = enforce_zero_spatial_mean(meta_s4_raw - meta_s4_pos_mu)
    print(
        f"[S7.0:MetaDINO] Historical meta_dinov2 L16 reference loaded: shape={tuple(meta_dino_global.shape)}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 2.2 Extract intermediate UBM features for Pretrained Base v0.1 & Stage 6.7 LoRA
    #     on pilot subjects (sub-01, sub-05, sub-08)
    # ------------------------------------------------------------------
    pilot_subjects = [str(s) for s in args.pilot_subjects]
    split_by_subj: dict[str, dict[str, Any]] = {
        subj: _split_subject_trials(
            subject_metas[subj],
            train_fit_set=train_fit_set,
            dev_select_set=dev_select_set,
            dev_calib_set=dev_calib_set,
            dev_eval_set=dev_eval_set,
            first_trial_only=True,
            subject=subj,
            require_full_val_coverage=True,
        )
        for subj in ALL_TRAIN_SUBJECTS
    }
    print(
        "[S7.0:Splits] Verified non-empty disjoint EEG splits across all 9 train subjects "
        + ", ".join(
            f"{s}:tr={len(split_by_subj[s]['train_fit_rows'])}/sel={len(split_by_subj[s]['dev_select_rows'])}/cal={len(split_by_subj[s]['dev_calib_rows'])}"
            for s in pilot_subjects
        ),
        flush=True,
    )

    best_s67_dir = args.s67_dir / "s67_run" / "best_s67"
    ubm_features: dict[str, dict[str, dict[int, dict[str, torch.Tensor]]]] = {
        "pretrained_ubm_v01": {},
        "stage6_7_ubm_lora": {},
    }
    ubm_meta_by_backbone: dict[str, Any] = {}

    def _all_pilot_ubm_cached(backbone_name: str, subjects: Sequence[str]) -> bool:
        for subj in subjects:
            p = ubm_feat_dir / f"ubm_v2_{backbone_name}_{subj}_k{int(args.k_per_electrode)}.pt"
            if not p.exists():
                return False
        return True

    # Backbone A: Original Pretrained UBM Base v0.1 (skip model load if all pilot v2 caches exist)
    if _all_pilot_ubm_cached("pretrained_ubm_v01", pilot_subjects):
        print("[S7.0:UBM] Reusing cached v2 features for Backbone A (pretrained_ubm_v01) across pilot subjects", flush=True)
        ubm_pretrained = None
    else:
        print("[S7.0:UBM] Loading Backbone A: Original Pretrained UBM Base v0.1...", flush=True)
        from universal_brain import load_encoder as load_ubm_pretrained

        ubm_pretrained = load_ubm_pretrained("base", device="eeg", revision="v0.1", progress=False).to(device).eval()
    for subj in pilot_subjects:
        feats, umeta = _extract_subject_compressed_ubm_features(
            ubm_model=ubm_pretrained,
            backbone_name="pretrained_ubm_v01",
            subject=subj,
            eeg_store=eeg_store,
            channel_positions=subj_positions[subj],
            split_info=split_by_subj[subj],
            cache_dir=ubm_feat_dir,
            k_per_electrode=int(args.k_per_electrode),
            ubm_batch_size=int(args.ubm_batch_size),
            device=device,
        )
        ubm_features["pretrained_ubm_v01"][subj] = feats
        ubm_meta_by_backbone["pretrained_ubm_v01"] = umeta
    if ubm_pretrained is not None:
        del ubm_pretrained
        torch.cuda.empty_cache()
        gc.collect()

    # Backbone B: Stage 6.7 trained UBM-LoRA (lazy load only if pilot caches missing or later needed for all-9)
    if _all_pilot_ubm_cached("stage6_7_ubm_lora", pilot_subjects):
        print("[S7.0:UBM] Reusing cached v2 features for Backbone B (stage6_7_ubm_lora) across pilot subjects", flush=True)
        ubm_s67 = None
    else:
        print("[S7.0:UBM] Loading Backbone B: Stage 6.7 trained UBM-LoRA...", flush=True)
        ubm_s67, _ = load_a0_ubm_for_reconstruction_lora(
            args.a0_artifact_dir,
            expected_a0_sha256=args.expected_a0_sha256,
            lora_adapter_dir=best_s67_dir / "lora_adapter",
            device=device,
        )
        set_ubm_lora_trainable(ubm_s67, False)
        ubm_s67.eval()
        assert_all_frozen(ubm_s67, "frozen_s67_ubm_lora")
    for subj in pilot_subjects:
        feats, umeta = _extract_subject_compressed_ubm_features(
            ubm_model=ubm_s67,
            backbone_name="stage6_7_ubm_lora",
            subject=subj,
            eeg_store=eeg_store,
            channel_positions=subj_positions[subj],
            split_info=split_by_subj[subj],
            cache_dir=ubm_feat_dir,
            k_per_electrode=int(args.k_per_electrode),
            ubm_batch_size=int(args.ubm_batch_size),
            device=device,
        )
        ubm_features["stage6_7_ubm_lora"][subj] = feats
        ubm_meta_by_backbone["stage6_7_ubm_lora"] = umeta
    ubm_layer_ids = sorted(ubm_meta_by_backbone["stage6_7_ubm_lora"]["layer_ids"])
    print(f"[S7.0:UBM] Resolved UBM layer indices: {ubm_layer_ids}", flush=True)
    mem_log.append(_check_memory_headroom("after_ubm_pilot"))

    # ------------------------------------------------------------------
    # 2.3 Sweep ALL (Backbone x UBM_depth x DINO_layer) on pilot subjects
    #     Process ONE DINO layer at a time to keep RAM tiny!
    # ------------------------------------------------------------------
    # Pre-factor SVD designs ONCE per (backbone, ubm_layer, subject) with flushed timing logs
    t_svd_all = time.time()
    svd_cache: dict[tuple[str, int, str], dict[str, Any]] = {}
    for bb in ("pretrained_ubm_v01", "stage6_7_ubm_lora"):
        for ul in ubm_layer_ids:
            for subj in pilot_subjects:
                t_one = time.time()
                f = ubm_features[bb][subj][ul]
                design = SVDRidgeDesign.fit(f["x_train"], device=device)
                svd_cache[(bb, ul, subj)] = {
                    "design": design,
                    "x_sel_v": design.project_eval(f["x_select"]),
                    "x_cal_v": design.project_eval(f["x_calib"]),
                    "train_ids": split_by_subj[subj]["train_fit_ids"],
                    "select_ids": split_by_subj[subj]["dev_select_ids"],
                    "calib_ids": split_by_subj[subj]["dev_calib_ids"],
                }
                print(
                    f"[S7.0:SVD] Factored {bb} UBM_L{ul:02d} {subj} "
                    f"shape={tuple(f['x_train'].shape)} in {time.time() - t_one:.2f}s",
                    flush=True,
                )
    print(f"[S7.0:SVD] All {len(svd_cache)} SVD designs ready in {time.time() - t_svd_all:.2f}s", flush=True)

    # Atomic incremental checkpoint for the 2x4x6 probe matrix (resumes completed DINO layers!)
    probe_ckpt_path = out_dir / "probe_matrix_ckpt.json"
    probe_matrix: dict[str, dict[str, dict[str, dict[str, Any]]]] = {
        bb: {str(ul): {} for ul in ubm_layer_ids}
        for bb in ("pretrained_ubm_v01", "stage6_7_ubm_lora")
    }
    macro_matrix: dict[str, dict[str, dict[str, Any]]] = {
        bb: {str(ul): {} for ul in ubm_layer_ids}
        for bb in ("pretrained_ubm_v01", "stage6_7_ubm_lora")
    }
    if probe_ckpt_path.exists():
        loaded_ckpt = json.loads(probe_ckpt_path.read_text(encoding="utf-8"))
        if loaded_ckpt.get("schema") == "v2_val_multirep" and loaded_ckpt.get("pilot_subjects") == pilot_subjects:
            probe_matrix = loaded_ckpt["probe_matrix"]
            macro_matrix = loaded_ckpt["macro_matrix"]
            done_layers = [
                dl for dl in DINO_CANDIDATE_LAYERS
                if all(
                    str(dl) in probe_matrix.get(bb, {}).get(str(ul), {})
                    for bb in ("pretrained_ubm_v01", "stage6_7_ubm_lora")
                    for ul in ubm_layer_ids
                )
            ]
            print(f"[S7.0:Sweep] Resumed probe_matrix_ckpt.json with completed DINO layers={done_layers}", flush=True)

    # Precompute gallery index maps (dev_select gallery and dev_calib gallery)
    sel_gal_ids = dev_select_ids
    cal_gal_ids = dev_calib_ids
    sel_gal_dino_idx = [dino_store.image_id_to_idx[i] for i in sel_gal_ids]
    cal_gal_dino_idx = [dino_store.image_id_to_idx[i] for i in cal_gal_ids]
    sel_gal_pos = {iid: p for p, iid in enumerate(sel_gal_ids)}
    cal_gal_pos = {iid: p for p, iid in enumerate(cal_gal_ids)}

    for dl in DINO_CANDIDATE_LAYERS:
        if all(
            str(dl) in probe_matrix.get(bb, {}).get(str(ul), {})
            for bb in ("pretrained_ubm_v01", "stage6_7_ubm_lora")
            for ul in ubm_layer_ids
        ):
            print(f"[S7.0:Sweep] Skipping already-checkpointed DINO layer L{dl:02d}", flush=True)
            continue
        t_l = time.time()
        sh = dino_store.load_layer(
            dl,
            keys=("global_target", "spatial_2x2", "spatial_4x4"),
            dtype=torch.float32,
        )
        g_all = sh["global_target"]
        s2_all = sh["spatial_2x2"]
        s4_all = sh["spatial_4x4"]
        g_sel_gal = g_all[sel_gal_dino_idx]
        g_cal_gal = g_all[cal_gal_dino_idx]

        for bb in ("pretrained_ubm_v01", "stage6_7_ubm_lora"):
            for ul in ubm_layer_ids:
                t_cell = time.time()
                per_subj: dict[str, Any] = {}
                for subj in pilot_subjects:
                    info = svd_cache[(bb, ul, subj)]
                    tr_idx = [dino_store.image_id_to_idx[i] for i in info["train_ids"]]
                    sel_idx = [dino_store.image_id_to_idx[i] for i in info["select_ids"]]
                    cal_idx = [dino_store.image_id_to_idx[i] for i in info["calib_ids"]]
                    sel_g_true = [sel_gal_pos[i] for i in info["select_ids"]]
                    cal_g_true = [cal_gal_pos[i] for i in info["calib_ids"]]

                    g_res = _probe_single_target_cell(
                        design=info["design"],
                        x_sel_v=info["x_sel_v"],
                        x_cal_v=info["x_cal_v"],
                        y_train=g_all[tr_idx],
                        y_select=g_all[sel_idx],
                        y_calib=g_all[cal_idx],
                        target_kind="global",
                        select_gallery_targets=g_sel_gal,
                        calib_gallery_targets=g_cal_gal,
                        select_gallery_indices=sel_g_true,
                        calib_gallery_indices=cal_g_true,
                    )
                    # Note: for dev_select retrieval, pass g_sel_gal cleanly
                    s2_res = _probe_single_target_cell(
                        design=info["design"],
                        x_sel_v=info["x_sel_v"],
                        x_cal_v=info["x_cal_v"],
                        y_train=s2_all[tr_idx],
                        y_select=s2_all[sel_idx],
                        y_calib=s2_all[cal_idx],
                        target_kind="spatial",
                        calib_image_ids=info["calib_ids"],
                    )
                    s4_res = _probe_single_target_cell(
                        design=info["design"],
                        x_sel_v=info["x_sel_v"],
                        x_cal_v=info["x_cal_v"],
                        y_train=s4_all[tr_idx],
                        y_select=s4_all[sel_idx],
                        y_calib=s4_all[cal_idx],
                        target_kind="spatial",
                        calib_image_ids=info["calib_ids"],
                    )
                    per_subj[subj] = {
                        "global": {
                            "best_alpha": g_res["best_alpha"],
                            "dev_select": g_res["dev_select"],
                            "dev_calib": g_res["dev_calib"],
                        },
                        "spatial_2x2": {
                            "best_alpha": s2_res["best_alpha"],
                            "dev_select": s2_res["dev_select"],
                            "dev_calib": s2_res["dev_calib"],
                        },
                        "spatial_4x4": {
                            "best_alpha": s4_res["best_alpha"],
                            "dev_select": s4_res["dev_select"],
                            "dev_calib": s4_res["dev_calib"],
                        },
                    }
                probe_matrix[bb][str(ul)][str(dl)] = per_subj
                macro_matrix[bb][str(ul)][str(dl)] = {
                    "global_centered_cos": float(np.mean([per_subj[s]["global"]["dev_select"]["global_centered_cos"] for s in pilot_subjects])),
                    "global_r2_weighted": float(np.mean([per_subj[s]["global"]["dev_select"]["global_r2_weighted"] for s in pilot_subjects])),
                    "global_retrieval_2way_calib": float(np.mean([per_subj[s]["global"]["dev_calib"]["retrieval_2way"] for s in pilot_subjects])),
                    "global_centered_cos_calib": float(np.mean([per_subj[s]["global"]["dev_calib"]["global_centered_cos"] for s in pilot_subjects])),
                    "spatial_2x2_cos": float(np.mean([per_subj[s]["spatial_2x2"]["dev_select"]["spatial_cos"] for s in pilot_subjects])),
                    "spatial_2x2_cos_calib": float(np.mean([per_subj[s]["spatial_2x2"]["dev_calib"]["spatial_cos"] for s in pilot_subjects])),
                    "spatial_4x4_cos": float(np.mean([per_subj[s]["spatial_4x4"]["dev_select"]["spatial_cos"] for s in pilot_subjects])),
                    "spatial_4x4_cos_calib": float(np.mean([per_subj[s]["spatial_4x4"]["dev_calib"]["spatial_cos"] for s in pilot_subjects])),
                    "spatial_4x4_loc_calib": float(np.mean([per_subj[s]["spatial_4x4"]["dev_calib"]["patch_localization_2way"] for s in pilot_subjects])),
                    "spatial_4x4_m_minus_s_calib": float(np.mean([per_subj[s]["spatial_4x4"]["dev_calib"]["matched_minus_shuffled_cos"] for s in pilot_subjects])),
                }
                print(
                    f"[S7.0:Sweep] L{dl:02d} {bb} UBM_L{ul:02d} | "
                    f"g_cos_sel={macro_matrix[bb][str(ul)][str(dl)]['global_centered_cos']:.4f} "
                    f"s4_cos_sel={macro_matrix[bb][str(ul)][str(dl)]['spatial_4x4_cos']:.4f} "
                    f"({time.time() - t_cell:.1f}s)",
                    flush=True,
                )

        del sh, g_all, s2_all, s4_all
        gc.collect()
        write_json(
            probe_ckpt_path,
            {
                "schema": "v2_val_multirep",
                "pilot_subjects": pilot_subjects,
                "probe_matrix": probe_matrix,
                "macro_matrix": macro_matrix,
            },
        )
        print(f"[S7.0:Sweep] Completed & checkpointed DINO layer L{dl:02d} in {time.time() - t_l:.1f}s", flush=True)

    # Probe historical meta_dinov2 L16 reference across all (bb, ul)
    meta_ref_results: dict[str, dict[str, Any]] = {}
    meta_sel_gal_idx = [meta_dino_id_to_idx[i] for i in sel_gal_ids]
    meta_cal_gal_idx = [meta_dino_id_to_idx[i] for i in cal_gal_ids]
    meta_sel_gal = meta_dino_global[meta_sel_gal_idx]
    meta_cal_gal = meta_dino_global[meta_cal_gal_idx]
    for bb in ("pretrained_ubm_v01", "stage6_7_ubm_lora"):
        meta_ref_results[bb] = {}
        for ul in ubm_layer_ids:
            per_s = {}
            for subj in pilot_subjects:
                info = svd_cache[(bb, ul, subj)]
                tr_i = [meta_dino_id_to_idx[i] for i in info["train_ids"]]
                sel_i = [meta_dino_id_to_idx[i] for i in info["select_ids"]]
                cal_i = [meta_dino_id_to_idx[i] for i in info["calib_ids"]]
                sel_gt = [sel_gal_pos[i] for i in info["select_ids"]]
                cal_gt = [cal_gal_pos[i] for i in info["calib_ids"]]
                res = _probe_single_target_cell(
                    design=info["design"],
                    x_sel_v=info["x_sel_v"],
                    x_cal_v=info["x_cal_v"],
                    y_train=meta_dino_global[tr_i],
                    y_select=meta_dino_global[sel_i],
                    y_calib=meta_dino_global[cal_i],
                    target_kind="global",
                    select_gallery_targets=meta_sel_gal,
                    calib_gallery_targets=meta_cal_gal,
                    select_gallery_indices=sel_gt,
                    calib_gallery_indices=cal_gt,
                )
                entry_s: dict[str, Any] = {
                    "best_alpha": res["best_alpha"],
                    "dev_select": res["dev_select"],
                    "dev_calib": res["dev_calib"],
                }
                if meta_dino_s4 is not None:
                    res_s4 = _probe_single_target_cell(
                        design=info["design"],
                        x_sel_v=info["x_sel_v"],
                        x_cal_v=info["x_cal_v"],
                        y_train=meta_dino_s4[tr_i],
                        y_select=meta_dino_s4[sel_i],
                        y_calib=meta_dino_s4[cal_i],
                        target_kind="spatial",
                        calib_image_ids=info["calib_ids"],
                    )
                    entry_s["spatial_4x4_calib"] = res_s4["dev_calib"]
                per_s[subj] = entry_s
            meta_ref_results[bb][str(ul)] = {
                "per_subject": per_s,
                "macro_global_cos_calib": float(np.mean([per_s[s]["dev_calib"]["global_centered_cos"] for s in pilot_subjects])),
                "macro_retrieval_2way_calib": float(np.mean([per_s[s]["dev_calib"]["retrieval_2way"] for s in pilot_subjects])),
                "macro_spatial_4x4_cos_calib": (
                    float(np.mean([per_s[s]["spatial_4x4_calib"]["spatial_cos"] for s in pilot_subjects]))
                    if meta_dino_s4 is not None else None
                ),
            }

    # Select winning (backbone, ubm_layer, dino_layer) STRICTLY on dev_select!
    # Primary objective = stimulus-specific spatial predictability (4x4 spatial cos) with global preservation!
    best_spatial_tuple = max(
        (
            (macro_matrix[bb][str(ul)][str(dl)]["spatial_4x4_cos"], bb, ul, dl)
            for bb in ("pretrained_ubm_v01", "stage6_7_ubm_lora")
            for ul in ubm_layer_ids
            for dl in DINO_CANDIDATE_LAYERS
        ),
        key=lambda x: x[0],
    )
    best_global_tuple = max(
        (
            (macro_matrix[bb][str(ul)][str(dl)]["global_centered_cos"], bb, ul, dl)
            for bb in ("pretrained_ubm_v01", "stage6_7_ubm_lora")
            for ul in ubm_layer_ids
            for dl in DINO_CANDIDATE_LAYERS
        ),
        key=lambda x: x[0],
    )
    win_bb, win_ul, win_dl = best_spatial_tuple[1], int(best_spatial_tuple[2]), int(best_spatial_tuple[3])
    print(
        f"[S7.0:Select] Winning spatial cell on dev_select: bb={win_bb}, UBM_L={win_ul}, DINO_L={win_dl} "
        f"(4x4_cos={best_spatial_tuple[0]:.4f}) | Best global cell: bb={best_global_tuple[1]}, "
        f"UBM_L={best_global_tuple[2]}, DINO_L={best_global_tuple[3]} (g_cos={best_global_tuple[0]:.4f})",
        flush=True,
    )

    # High-res 8x8 & 16x16 streaming spatial probe across ALL 6 DINO layers for winning (bb, ul)
    win_designs_pilot = {subj: svd_cache[(win_bb, win_ul, subj)] for subj in pilot_subjects}
    highres_results: dict[int, dict[str, dict[str, Any]]] = {}
    if not args.skip_highres:
        highres_cfg_payload = json.dumps(
            {
                "win_bb": win_bb,
                "win_ul": int(win_ul),
                "k_per_electrode": int(args.k_per_electrode),
                "split_seed": int(args.split_seed),
                "pilot_subjects": list(pilot_subjects),
                "train_fit_n": len(train_fit_ids),
                "dev_select_n": len(dev_select_ids),
                "dev_calib_n": len(dev_calib_ids),
                "ubm_feature_shapes": {
                    s: list(ubm_features[win_bb][s][win_ul]["x_train"].shape) for s in pilot_subjects
                },
            },
            sort_keys=True,
        )
        highres_config_digest = hashlib.sha256(highres_cfg_payload.encode("utf-8")).hexdigest()[:16]
        highres_results = _stream_highres_spatial_probes(
            rae_model=rae_inner,
            dino_store=dino_store,
            image_path_by_id=image_map,
            train_fit_unique_ids=train_fit_ids,
            designs_by_subject=win_designs_pilot,
            layers=DINO_CANDIDATE_LAYERS,
            batch_size=int(args.dino_batch_size),
            device=device,
            ckpt_path=out_dir / "highres_ckpt.json",
            config_digest=highres_config_digest,
        )
        for dl in DINO_CANDIDATE_LAYERS:
            s8_c = float(np.mean([highres_results[dl][s]["spatial_8x8"]["dev_calib"]["spatial_cos"] for s in pilot_subjects]))
            s16_c = float(np.mean([highres_results[dl][s]["spatial_16x16"]["dev_calib"]["spatial_cos"] for s in pilot_subjects]))
            macro_matrix[win_bb][str(win_ul)][str(dl)]["spatial_8x8_cos_calib"] = s8_c
            macro_matrix[win_bb][str(win_ul)][str(dl)]["spatial_16x16_cos_calib"] = s16_c

    # Incremental spatial predictability beyond OOF global-to-spatial regression on winning DINO_L & L24
    incremental_report: dict[str, Any] = {}
    for dl in sorted({win_dl, 24}):
        sh = dino_store.load_layer(dl, keys=("global_target", "spatial_4x4"), dtype=torch.float32)
        g_all, s4_all = sh["global_target"], sh["spatial_4x4"]
        per_s_inc: dict[str, Any] = {}
        for subj in pilot_subjects:
            info = svd_cache[(win_bb, win_ul, subj)]
            tr_idx = [dino_store.image_id_to_idx[i] for i in info["train_ids"]]
            sel_idx = [dino_store.image_id_to_idx[i] for i in info["select_ids"]]
            cal_idx = [dino_store.image_id_to_idx[i] for i in info["calib_ids"]]
            g_alpha = float(probe_matrix[win_bb][str(win_ul)][str(dl)][subj]["global"]["best_alpha"])
            s_alpha = float(probe_matrix[win_bb][str(win_ul)][str(dl)][subj]["spatial_4x4"]["best_alpha"])

            oof_g = cross_fit_oof_ridge(
                ubm_features[win_bb][subj][win_ul]["x_train"],
                g_all[tr_idx],
                info["train_ids"],
                alpha=g_alpha,
                n_folds=5,
                seed=int(args.seed),
                device=device,
            )
            g_sel_p = fit_predict_svd_ridge_multi_alpha(info["design"], g_all[tr_idx], info["x_sel_v"], alphas=(g_alpha,))[0][g_alpha]
            g_cal_p = fit_predict_svd_ridge_multi_alpha(info["design"], g_all[tr_idx], info["x_cal_v"], alphas=(g_alpha,))[0][g_alpha]
            s_sel_p = fit_predict_svd_ridge_multi_alpha(info["design"], s4_all[tr_idx], info["x_sel_v"], alphas=(s_alpha,))[0][s_alpha]
            s_cal_p = fit_predict_svd_ridge_multi_alpha(info["design"], s4_all[tr_idx], info["x_cal_v"], alphas=(s_alpha,))[0][s_alpha]

            per_s_inc[subj] = evaluate_incremental_spatial_predictability(
                oof_global_pred_train=oof_g,
                spatial_train=s4_all[tr_idx],
                global_pred_select=g_sel_p,
                direct_spatial_pred_select=s_sel_p,
                spatial_select=s4_all[sel_idx],
                global_pred_eval=g_cal_p,
                direct_spatial_pred_eval=s_cal_p,
                spatial_eval=s4_all[cal_idx],
                eval_image_ids=info["calib_ids"],
                device=device,
            )
        incremental_report[f"L{dl:02d}"] = {
            "per_subject": per_s_inc,
            "macro_delta_direct_minus_global_cos": float(np.mean([per_s_inc[s]["delta_direct_minus_global_cos"] for s in pilot_subjects])),
            "macro_delta_combined_minus_global_cos": float(np.mean([per_s_inc[s]["delta_combined_minus_global_cos"] for s in pilot_subjects])),
            "macro_delta_direct_minus_global_loc": float(np.mean([per_s_inc[s]["delta_direct_minus_global_loc"] for s in pilot_subjects])),
        }
        del sh, g_all, s4_all
    print(f"[S7.0:Incremental] { {k: v['macro_delta_direct_minus_global_cos'] for k, v in incremental_report.items()} }", flush=True)

    # Diagnostic time-resolved raw EEG baseline on pilot subjects (winning DINO layer)
    sh_win = dino_store.load_layer(win_dl, keys=("global_target", "spatial_4x4"), dtype=torch.float32)
    raw_eeg_report: dict[str, Any] = {}
    for subj in pilot_subjects:
        si = split_by_subj[subj]
        x_tr_raw = eeg_store.fetch_rows(subj, "train_x", si["train_fit_rows"], dtype=torch.float32)
        x_sel_raw = eeg_store.fetch_rows(subj, "val_multirep_x", si["dev_select_rows"], dtype=torch.float32)
        x_cal_raw = eeg_store.fetch_rows(subj, "val_multirep_x", si["dev_calib_rows"], dtype=torch.float32)
        tr_i = [dino_store.image_id_to_idx[i] for i in si["train_fit_ids"]]
        sel_i = [dino_store.image_id_to_idx[i] for i in si["dev_select_ids"]]
        cal_i = [dino_store.image_id_to_idx[i] for i in si["dev_calib_ids"]]
        raw_eeg_report[subj] = run_raw_eeg_time_resolved_baseline(
            eeg_train=x_tr_raw,
            eeg_select=x_sel_raw,
            eeg_calib=x_cal_raw,
            global_train=sh_win["global_target"][tr_i],
            global_select=sh_win["global_target"][sel_i],
            global_calib=sh_win["global_target"][cal_i],
            spatial_4x4_train=sh_win["spatial_4x4"][tr_i],
            spatial_4x4_select=sh_win["spatial_4x4"][sel_i],
            spatial_4x4_calib=sh_win["spatial_4x4"][cal_i],
            calib_image_ids=si["dev_calib_ids"],
            device=device,
        )
        del x_tr_raw, x_sel_raw, x_cal_raw
    del sh_win
    gc.collect()

    # Validate winning (win_bb, win_ul, win_dl) vs L24 across ALL 9 training subjects!
    print(f"[S7.0:All9] Validating winning config ({win_bb}, UBM L{win_ul}, DINO L{win_dl} vs L24) across all 9 training subjects...", flush=True)
    need_all9_model = not _all_pilot_ubm_cached(win_bb, ALL_TRAIN_SUBJECTS)
    if not need_all9_model:
        ubm_win_model = None
    elif win_bb == "pretrained_ubm_v01":
        from universal_brain import load_encoder as load_ubm_pretrained

        ubm_win_model = load_ubm_pretrained("base", device="eeg", revision="v0.1", progress=False).to(device).eval()
    else:
        if ubm_s67 is None:
            ubm_s67, _ = load_a0_ubm_for_reconstruction_lora(
                args.a0_artifact_dir,
                expected_a0_sha256=args.expected_a0_sha256,
                lora_adapter_dir=best_s67_dir / "lora_adapter",
                device=device,
            )
            set_ubm_lora_trainable(ubm_s67, False)
            ubm_s67.eval()
            assert_all_frozen(ubm_s67, "frozen_s67_ubm_lora")
        ubm_win_model = ubm_s67

    all9_validation: dict[str, dict[str, Any]] = {f"L{dl:02d}": {} for dl in sorted({win_dl, 24})}
    for subj in ALL_TRAIN_SUBJECTS:
        if subj not in ubm_features[win_bb]:
            feats, _ = _extract_subject_compressed_ubm_features(
                ubm_model=ubm_win_model,
                backbone_name=win_bb,
                subject=subj,
                eeg_store=eeg_store,
                channel_positions=subj_positions[subj],
                split_info=split_by_subj[subj],
                cache_dir=ubm_feat_dir,
                k_per_electrode=int(args.k_per_electrode),
                ubm_batch_size=int(args.ubm_batch_size),
                device=device,
            )
            ubm_features[win_bb][subj] = feats
        f_sub = ubm_features[win_bb][subj][win_ul]
        des = SVDRidgeDesign.fit(f_sub["x_train"], device=device)
        xv_s = des.project_eval(f_sub["x_select"])
        xv_c = des.project_eval(f_sub["x_calib"])
        si = split_by_subj[subj]
        tr_i = [dino_store.image_id_to_idx[i] for i in si["train_fit_ids"]]
        sel_i = [dino_store.image_id_to_idx[i] for i in si["dev_select_ids"]]
        cal_i = [dino_store.image_id_to_idx[i] for i in si["dev_calib_ids"]]
        sel_gt = [sel_gal_pos[i] for i in si["dev_select_ids"]]
        cal_gt = [cal_gal_pos[i] for i in si["dev_calib_ids"]]

        for dl in sorted({win_dl, 24}):
            sh = dino_store.load_layer(dl, keys=("global_target", "spatial_2x2", "spatial_4x4"), dtype=torch.float32)
            g_sel_gal = sh["global_target"][sel_gal_dino_idx]
            g_cal_gal = sh["global_target"][cal_gal_dino_idx]
            g_r = _probe_single_target_cell(
                design=des, x_sel_v=xv_s, x_cal_v=xv_c,
                y_train=sh["global_target"][tr_i], y_select=sh["global_target"][sel_i], y_calib=sh["global_target"][cal_i],
                target_kind="global",
                select_gallery_targets=g_sel_gal,
                calib_gallery_targets=g_cal_gal,
                select_gallery_indices=sel_gt,
                calib_gallery_indices=cal_gt,
            )
            s4_r = _probe_single_target_cell(
                design=des, x_sel_v=xv_s, x_cal_v=xv_c,
                y_train=sh["spatial_4x4"][tr_i], y_select=sh["spatial_4x4"][sel_i], y_calib=sh["spatial_4x4"][cal_i],
                target_kind="spatial", calib_image_ids=si["dev_calib_ids"],
            )
            all9_validation[f"L{dl:02d}"][subj] = {
                "global_calib": g_r["dev_calib"],
                "spatial_4x4_calib": s4_r["dev_calib"],
                "global_select": g_r["dev_select"],
                "spatial_4x4_select": s4_r["dev_select"],
            }
            del sh
        del des, xv_s, xv_c
    del ubm_s67
    if ubm_win_model is not None:
        del ubm_win_model
    torch.cuda.empty_cache()
    gc.collect()
    # Save atomic checkpoint of high-res, incremental, raw EEG, and all-9 results
    # (visual_subspace_comparison is saved separately right after Section 2.4 completes)
    write_json(
        out_dir / "stage7_0_mid_ckpt.json",
        {
            "schema": "v2_val_multirep",
            "win_bb": win_bb,
            "win_ul": win_ul,
            "win_dl": win_dl,
            "highres_8x8_16x16_pilot": {str(k): v for k, v in highres_results.items()},
            "meta_dinov2_l16_reference": meta_ref_results,
            "incremental_beyond_global": incremental_report,
            "raw_eeg_time_resolved_baseline": raw_eeg_report,
            "all9_validation": all9_validation,
        },
    )
    mem_log.append(_check_memory_headroom("after_all9_validation"))

    # ------------------------------------------------------------------
    # Prepare BOTH dev_select 128-image (for continuation layer selection) AND
    # dev_calib 128-image (for locked, unbiased evaluation) decoded benchmarks
    # ------------------------------------------------------------------
    rng_sel128 = np.random.default_rng(deterministic_seed("stage7_0_select_128", base_seed=int(args.split_seed)))
    sel_eval_n = min(int(args.calib_decode_count), len(dev_select_ids))
    select_128_ids = [
        dev_select_ids[i]
        for i in sorted(rng_sel128.choice(len(dev_select_ids), size=sel_eval_n, replace=False).tolist())
    ]
    sel128_target_rgb, sel128_conv_t, sel128_conv_t_unit = s63._load_target_rgb_and_convnext(
        select_128_ids, image_map, device
    )

    rng_cal = np.random.default_rng(deterministic_seed("stage7_0_calib_128", base_seed=int(args.split_seed)))
    cal_eval_n = min(int(args.calib_decode_count), len(dev_calib_ids))
    calib_128_ids = [
        dev_calib_ids[i]
        for i in sorted(rng_cal.choice(len(dev_calib_ids), size=cal_eval_n, replace=False).tolist())
    ]
    cal128_target_rgb, cal128_conv_t, cal128_conv_t_unit = s63._load_target_rgb_and_convnext(
        calib_128_ids, image_map, device
    )
    # Train_fit mean RGB (for pixel residual Pearson r, matching Stage 6.8)
    rng_mean = np.random.default_rng(int(args.seed))
    mean_sample_ids = [
        train_fit_ids[i]
        for i in rng_mean.choice(len(train_fit_ids), size=min(1024, len(train_fit_ids)), replace=False).tolist()
    ]
    mean_rgb = torch.stack([s62._load_image_rgb_256(image_map[i])[1] for i in mean_sample_ids], dim=0).mean(dim=0, keepdim=True)

    # Exact native RAE latents & intermediate hidden states on select_128_ids and calib_128_ids
    continuation = FrozenDINOContinuation(rae_inner)

    @torch.no_grad()
    def _extract_gt_hidden_and_native(target_rgb_cpu: torch.Tensor):
        rgb_dev = target_rgb_cpu.to(device=device, dtype=torch.float32)
        nat_chunks: list[torch.Tensor] = []
        hid_by_l: dict[int, list[torch.Tensor]] = {l: [] for l in DINO_CANDIDATE_LAYERS}
        for s0 in range(0, int(rgb_dev.shape[0]), 32):
            rb = rgb_dev[s0 : s0 + 32]
            nat_chunks.append(rae_inner.encode(rb).latent.detach().cpu().float())
            h_dict = extract_dino_intermediate_hidden_states(rae_inner, rb, layers=DINO_CANDIDATE_LAYERS)
            for l, h in h_dict.items():
                hid_by_l[l].append(h.detach().cpu().float())
        return torch.cat(nat_chunks, dim=0), {l: torch.cat(v, dim=0) for l, v in hid_by_l.items()}

    gt_native_sel128, gt_hidden_sel128 = _extract_gt_hidden_and_native(sel128_target_rgb)
    gt_native_cal128, gt_hidden_cal128 = _extract_gt_hidden_and_native(cal128_target_rgb)

    # Native train_position_mean (from Layer 24 latent normalized space on train_fit sample)
    with torch.no_grad():
        nat_sum = torch.zeros(
            (int(dino_geom["hidden_dim"]), int(dino_geom["grid_size"]), int(dino_geom["grid_size"])),
            dtype=torch.float64,
        )
        for s0 in range(0, len(mean_sample_ids), 64):
            rb = _load_rgb_batch([image_map[i] for i in mean_sample_ids[s0 : s0 + 64]]).to(device=device)
            nat_sum += rae_inner.encode(rb).latent.detach().cpu().to(torch.float64).sum(dim=0)
        train_native_pos_mean = (nat_sum / float(len(mean_sample_ids))).to(dtype=torch.float32)

    def _score_latents_decoded(
        z_native: torch.Tensor,
        tag: str,
        *,
        target_rgb: torch.Tensor = cal128_target_rgb,
        conv_target: np.ndarray = cal128_conv_t,
        conv_target_unit: np.ndarray = cal128_conv_t_unit,
    ) -> dict[str, Any]:
        rgb, raw_stats = decode_raw_with_stats(
            rae, z_native, batch_size=int(args.decode_batch_size), device=device, reject_nonfinite=True, label=tag
        )
        assert rgb is not None
        sm, _pm = s63._score_decoded_rgb(
            rgb=rgb,
            target_rgb=target_rgb,
            mean_rgb=mean_rgb,
            conv_target=conv_target,
            conv_target_unit=conv_target_unit,
            device=device,
        )
        sm["convnext_2way"] = float(sm["convnext_pairwise_2way"])
        return sm

    # ------------------------------------------------------------------
    # 2.4 Visual Dimensionality Reduction Comparison (PCA-256/512, RRR-128/256, PLS-128)
    #     on winning DINO layer (and L24 reference) using pooled pilot subjects
    # ------------------------------------------------------------------
    print(f"[S7.0:Subspace] Comparing {SUBSPACE_CONFIGS} on DINO L{win_dl} (and L24 ref)...", flush=True)
    subspace_report: dict[str, Any] = {}
    for dl in sorted({win_dl, 24}):
        sh = dino_store.load_layer(
            dl, keys=("train_position_mean", "spatial_4x4"), dtype=torch.float32
        )
        pos_mu_l = sh["train_position_mean"]
        s4_all = sh["spatial_4x4"]
        # Use sub-08 (highest SNR) + balanced multi-subject pilot check
        s_ref = "sub-08" if "sub-08" in pilot_subjects else pilot_subjects[0]
        si = split_by_subj[s_ref]
        f_sub = ubm_features[win_bb][s_ref][win_ul]
        tr_i = [dino_store.image_id_to_idx[i] for i in si["train_fit_ids"]]
        sel_i = [dino_store.image_id_to_idx[i] for i in si["dev_select_ids"]]
        cal_i = [dino_store.image_id_to_idx[i] for i in si["dev_calib_ids"]]

        def _oracle_decode_for_subspace(subspace_obj):
            h_gt = gt_hidden_cal128[dl]
            parts = split_dino_hidden_state(h_gt)
            g_gt, sp16_gt = decompose_dino_patches(parts["patches"], pos_mu_l)
            sp16_proj = enforce_zero_spatial_mean(subspace_obj.inverse_transform(subspace_obj.project(sp16_gt)))
            p_rec = recompose_dino_patches(g_gt, sp16_proj, pos_mu_l)
            h_rec = assemble_dino_hidden_state(parts["cls"], parts["registers"], p_rec)
            ev = evaluate_continuation_regime(
                continuation,
                input_hidden_states=h_rec,
                gt_hidden_states=h_gt,
                gt_native_latents=gt_native_cal128,
                train_native_pos_mean=train_native_pos_mean,
                start_layer=dl,
                image_ids=calib_128_ids,
                device=device,
            )
            dec = _score_latents_decoded(ev["predicted_latents"], f"subspace_oracle_L{dl}_{subspace_obj.method}{subspace_obj.n_components}")
            return {
                "native_spatial_16x16_cos": ev["native_spatial_16x16"]["spatial_cos"],
                "convnext_2way": dec["convnext_2way"],
                "pixel_residual_pearson_r": dec["pixel_residual_pearson_r"],
                "ssim": dec["ssim"],
            }

        comp = compare_visual_subspaces(
            x_train=f_sub["x_train"],
            y_train_spatial=s4_all[tr_i],
            x_select=f_sub["x_select"],
            y_select_spatial=s4_all[sel_i],
            x_calib=f_sub["x_calib"],
            y_calib_spatial=s4_all[cal_i],
            train_image_ids=si["train_fit_ids"],
            calib_image_ids=si["dev_calib_ids"],
            configs=SUBSPACE_CONFIGS,
            device=device,
            oracle_decode_fn=_oracle_decode_for_subspace,
        )
        # Verify cross-fitted supervised RRR-128 OOF predictability (no in-sample bias)
        oof_rrr128 = cross_fit_supervised_subspace_predictions(
            method="rrr",
            n_components=128,
            x_train=f_sub["x_train"],
            y_train=s4_all[tr_i],
            image_ids=si["train_fit_ids"],
            ridge_alpha=comp["base_rrr_alpha"],
            n_folds=5,
            seed=int(args.seed),
            device=device,
        )
        oof_rrr_m = evaluate_spatial_predictions(oof_rrr128, s4_all[tr_i])
        subspace_report[f"L{dl:02d}"] = {
            "subject": s_ref,
            "base_rrr_alpha": comp["base_rrr_alpha"],
            "comparisons": comp["comparisons"],
            "cross_fit_rrr128_oof_train": oof_rrr_m,
        }
        del sh, s4_all
    write_json(
        out_dir / "stage7_0_subspace_ckpt.json",
        {
            "schema": "v2_val_multirep",
            "visual_subspace_comparison": subspace_report,
        },
    )

    # ------------------------------------------------------------------
    # 2.5 Mandatory Frozen DINO Continuation Feasibility across ALL 6 layers
    #     Evaluated across ALL pilot subjects (sub-01, sub-05, sub-08):
    #       - Continuation candidate layer is selected STRICTLY on `dev_select`
    #       - Locked candidate & all 6 layers are evaluated unbiased on `dev_calib`
    #       - Synthetic corruption starts at coarse 4x4 (preserving empirical spatial
    #         correlations, NEVER retaining fine 16x16 ground truth!)
    #       - Actual EEG ridge predictions (pilot macro avg) are the primary gate
    # ------------------------------------------------------------------
    print(
        f"[S7.0:Continuation] Running 5-regime frozen continuation feasibility across all 6 DINO layers "
        f"for pilot subjects {pilot_subjects} (select on dev_select, report on dev_calib)...",
        flush=True,
    )
    pilot_designs_cont: dict[str, dict[str, Any]] = {}
    for subj in pilot_subjects:
        si_s = split_by_subj[subj]
        f_s = ubm_features[win_bb][subj][win_ul]
        des_s = SVDRidgeDesign.fit(f_s["x_train"], device=device)
        sel_map = {iid: idx for idx, iid in enumerate(si_s["dev_select_ids"])}
        cal_map = {iid: idx for idx, iid in enumerate(si_s["dev_calib_ids"])}
        sel_rows_128 = [sel_map[i] for i in select_128_ids]
        cal_rows_128 = [cal_map[i] for i in calib_128_ids]
        pilot_designs_cont[subj] = {
            "split": si_s,
            "features": f_s,
            "design": des_s,
            "sel128_xv": des_s.project_eval(f_s["x_select"][sel_rows_128]),
            "cal128_xv": des_s.project_eval(f_s["x_calib"][cal_rows_128]),
        }

    def _macro_mean_continuation_regime(per_subj_entries: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
        subjs = list(per_subj_entries.keys())
        return {
            "error_amplification_ratio": float(np.mean([per_subj_entries[s]["error_amplification_ratio"] for s in subjs])),
            "input_rel_error": float(np.mean([per_subj_entries[s]["input_rel_error"] for s in subjs])),
            "output_rel_error": float(np.mean([per_subj_entries[s]["output_rel_error"] for s in subjs])),
            "native_latent_cos": float(np.mean([per_subj_entries[s]["native_latent_cos"] for s in subjs])),
            "native_spatial_16x16_cos": float(np.mean([per_subj_entries[s]["native_spatial_16x16"]["spatial_cos"] for s in subjs])),
            "native_spatial_4x4_cos": float(np.mean([per_subj_entries[s]["native_spatial_4x4"]["spatial_cos"] for s in subjs])),
            "decoded": {
                "convnext_2way": float(np.mean([per_subj_entries[s]["decoded"]["convnext_2way"] for s in subjs])),
                "convnext_cos": float(np.mean([per_subj_entries[s]["decoded"]["convnext_cos"] for s in subjs])),
                "pixel_pearson_r": float(np.mean([per_subj_entries[s]["decoded"]["pixel_pearson_r"] for s in subjs])),
                "pixel_residual_pearson_r": float(np.mean([per_subj_entries[s]["decoded"]["pixel_residual_pearson_r"] for s in subjs])),
                "ssim": float(np.mean([per_subj_entries[s]["decoded"]["ssim"] for s in subjs])),
            },
            "per_subject": dict(per_subj_entries),
        }

    cont_ckpt_path = out_dir / "continuation_ckpt.json"
    continuation_dev_select: dict[str, Any] = {}
    continuation_summary: dict[str, Any] = {}
    if cont_ckpt_path.exists():
        loaded_cont = json.loads(cont_ckpt_path.read_text(encoding="utf-8"))
        if loaded_cont.get("schema") == "v2_val_multirep":
            continuation_dev_select = dict(loaded_cont.get("continuation_dev_select", {}))
            continuation_summary = dict(loaded_cont.get("continuation_summary", {}))
            done_c = [dl for dl in DINO_CANDIDATE_LAYERS if str(dl) in continuation_summary and str(dl) in continuation_dev_select]
            if done_c:
                print(f"[S7.0:Continuation] Resumed continuation_ckpt.json with completed layers={done_c}", flush=True)

    for dl in DINO_CANDIDATE_LAYERS:
        if str(dl) in continuation_summary and str(dl) in continuation_dev_select:
            print(f"[S7.0:Continuation] Skipping already-checkpointed DINO layer L{dl:02d}", flush=True)
            continue
        sh = dino_store.load_layer(
            dl,
            keys=("train_position_mean", "train_special_mean", "special_tokens", "global_target", "spatial_4x4"),
            dtype=torch.float32,
        )
        pos_mu = sh["train_position_mean"]
        spec_mu = sh["train_special_mean"]  # [5, 1024]

        # ---- Image-only continuation regimes on dev_calib (independent of subject) ----
        h_gt_cal = gt_hidden_cal128[dl]
        z_gt_cal = gt_native_cal128
        parts_cal = split_dino_hidden_state(h_gt_cal)
        g_gt_cal, sp16_gt_cal = decompose_dino_patches(parts_cal["patches"], pos_mu)
        sp4_gt_cal = pool_spatial_residuals(sp16_gt_cal, resolutions=(4,))[4]
        mean_spec_cal = spec_mu.unsqueeze(0).expand(int(h_gt_cal.shape[0]), -1, -1).contiguous()

        tr_uniq_idx = [dino_store.image_id_to_idx[i] for i in train_fit_ids]
        pca256 = fit_visual_subspace("pca", sh["spatial_4x4"][tr_uniq_idx], n_components=256)
        pca512 = fit_visual_subspace("pca", sh["spatial_4x4"][tr_uniq_idx], n_components=512)
        h_pca256 = assemble_dino_hidden_state(
            parts_cal["cls"], parts_cal["registers"],
            recompose_dino_patches(g_gt_cal, enforce_zero_spatial_mean(pca256.inverse_transform(pca256.project(sp16_gt_cal))), pos_mu),
        )
        h_pca512 = assemble_dino_hidden_state(
            parts_cal["cls"], parts_cal["registers"],
            recompose_dino_patches(g_gt_cal, enforce_zero_spatial_mean(pca512.inverse_transform(pca512.project(sp16_gt_cal))), pos_mu),
        )
        h_coarse_gt_spec = build_coarse_hidden_state(
            global_vec=g_gt_cal, spatial_4x4=sp4_gt_cal, special_tokens=parts_cal["special"], train_position_mean=pos_mu
        )
        h_coarse_mean_spec = build_coarse_hidden_state(
            global_vec=g_gt_cal, spatial_4x4=sp4_gt_cal, special_tokens=mean_spec_cal, train_position_mean=pos_mu
        )

        layer_cont_cal: dict[str, Any] = {}
        for rname, h_in in (
            ("exact_gt", h_gt_cal),
            ("pca_256", h_pca256),
            ("pca_512", h_pca512),
            ("gt_global_coarse_4x4_gt_spec", h_coarse_gt_spec),
            ("gt_global_coarse_4x4_mean_spec", h_coarse_mean_spec),
        ):
            ev = evaluate_continuation_regime(
                continuation,
                input_hidden_states=h_in,
                gt_hidden_states=h_gt_cal,
                gt_native_latents=z_gt_cal,
                train_native_pos_mean=train_native_pos_mean,
                start_layer=dl,
                image_ids=calib_128_ids,
                device=device,
            )
            dec = _score_latents_decoded(ev["predicted_latents"], f"cont_cal_L{dl}_{rname}")
            ev_clean = {k: v for k, v in ev.items() if k != "predicted_latents"}
            ev_clean["decoded"] = dec
            layer_cont_cal[rname] = ev_clean

        # ---- EEG-dependent regimes across ALL pilot subjects (dev_select for selection, dev_calib for reporting) ----
        h_gt_sel = gt_hidden_sel128[dl]
        z_gt_sel = gt_native_sel128
        mean_spec_sel = spec_mu.unsqueeze(0).expand(int(h_gt_sel.shape[0]), -1, -1).contiguous()

        sel_per_subj: dict[str, dict[str, Any]] = {
            "ridge_pred_special": {},
            "ridge_mean_special": {},
        }
        cal_per_subj: dict[str, dict[str, Any]] = {
            "empirically_corrupted": {},
            "ridge_pred_special": {},
            "ridge_mean_special": {},
            "ridge_shuffled_eeg": {},
        }

        for subj in pilot_subjects:
            pinfo = pilot_designs_cont[subj]
            si_s = pinfo["split"]
            f_s = pinfo["features"]
            des_s = pinfo["design"]
            tr_idx = [dino_store.image_id_to_idx[i] for i in si_s["train_fit_ids"]]
            g_alpha = float(probe_matrix[win_bb][str(win_ul)][str(dl)][subj]["global"]["best_alpha"])
            s4_alpha = float(probe_matrix[win_bb][str(win_ul)][str(dl)][subj]["spatial_4x4"]["best_alpha"])

            # dev_select actual EEG ridge continuation (used ONLY for selecting best_cont_inter_l!)
            g_sel_p = fit_predict_svd_ridge_multi_alpha(des_s, sh["global_target"][tr_idx], pinfo["sel128_xv"], alphas=(g_alpha,))[0][g_alpha].cpu()
            s4_sel_p = enforce_zero_spatial_mean(
                fit_predict_svd_ridge_multi_alpha(des_s, sh["spatial_4x4"][tr_idx], pinfo["sel128_xv"], alphas=(s4_alpha,))[0][s4_alpha].cpu()
            )
            spec_sel_p = fit_predict_svd_ridge_multi_alpha(des_s, sh["special_tokens"][tr_idx], pinfo["sel128_xv"], alphas=(g_alpha,))[0][g_alpha].cpu()
            for rname, h_in in (
                ("ridge_pred_special", build_coarse_hidden_state(global_vec=g_sel_p, spatial_4x4=s4_sel_p, special_tokens=spec_sel_p, train_position_mean=pos_mu)),
                ("ridge_mean_special", build_coarse_hidden_state(global_vec=g_sel_p, spatial_4x4=s4_sel_p, special_tokens=mean_spec_sel, train_position_mean=pos_mu)),
            ):
                ev = evaluate_continuation_regime(
                    continuation,
                    input_hidden_states=h_in,
                    gt_hidden_states=h_gt_sel,
                    gt_native_latents=z_gt_sel,
                    train_native_pos_mean=train_native_pos_mean,
                    start_layer=dl,
                    image_ids=select_128_ids,
                    device=device,
                )
                dec = _score_latents_decoded(
                    ev["predicted_latents"],
                    f"cont_sel_L{dl}_{subj}_{rname}",
                    target_rgb=sel128_target_rgb,
                    conv_target=sel128_conv_t,
                    conv_target_unit=sel128_conv_t_unit,
                )
                ev_clean = {k: v for k, v in ev.items() if k != "predicted_latents"}
                ev_clean["decoded"] = dec
                sel_per_subj[rname][subj] = ev_clean

            # dev_calib OOF empirical coarse-4x4 corruption (preserving empirical 4x4 spatial correlations, NO fine 16x16 GT!)
            oof_g = cross_fit_oof_ridge(f_s["x_train"], sh["global_target"][tr_idx], si_s["train_fit_ids"], alpha=g_alpha, n_folds=5, seed=int(args.seed), device=device)
            oof_s4 = cross_fit_oof_ridge(f_s["x_train"], sh["spatial_4x4"][tr_idx], si_s["train_fit_ids"], alpha=s4_alpha, n_folds=5, seed=int(args.seed), device=device)
            oof_spec = cross_fit_oof_ridge(f_s["x_train"], sh["special_tokens"][tr_idx], si_s["train_fit_ids"], alpha=g_alpha, n_folds=5, seed=int(args.seed), device=device)

            g_noise = EmpiricalResidualNoiseModel.fit(oof_g - sh["global_target"][tr_idx], joint_event_dims=True)
            s4_noise = EmpiricalResidualNoiseModel.fit(oof_s4 - sh["spatial_4x4"][tr_idx], joint_event_dims=True)
            spec_noise = EmpiricalResidualNoiseModel.fit(oof_spec - sh["special_tokens"][tr_idx], joint_event_dims=True)
            h_corrupt = corrupt_hidden_states_empirically(
                h_gt_cal,
                train_position_mean=pos_mu,
                global_noise_model=g_noise,
                spatial_4x4_noise_model=s4_noise,
                special_noise_model=spec_noise,
                seed=int(args.seed) + dl + pilot_subjects.index(subj) * 1000,
            )

            # dev_calib actual EEG ridge continuation (NEVER ground-truth special tokens!)
            g_cal_p = fit_predict_svd_ridge_multi_alpha(des_s, sh["global_target"][tr_idx], pinfo["cal128_xv"], alphas=(g_alpha,))[0][g_alpha].cpu()
            s4_cal_p = enforce_zero_spatial_mean(
                fit_predict_svd_ridge_multi_alpha(des_s, sh["spatial_4x4"][tr_idx], pinfo["cal128_xv"], alphas=(s4_alpha,))[0][s4_alpha].cpu()
            )
            spec_cal_p = fit_predict_svd_ridge_multi_alpha(des_s, sh["special_tokens"][tr_idx], pinfo["cal128_xv"], alphas=(g_alpha,))[0][g_alpha].cpu()

            h_r_pred = build_coarse_hidden_state(global_vec=g_cal_p, spatial_4x4=s4_cal_p, special_tokens=spec_cal_p, train_position_mean=pos_mu)
            h_r_mean = build_coarse_hidden_state(global_vec=g_cal_p, spatial_4x4=s4_cal_p, special_tokens=mean_spec_cal, train_position_mean=pos_mu)
            shuf_perm = derange_by_image_id(calib_128_ids, seed=int(args.seed))
            h_r_shuf = h_r_pred[torch.from_numpy(shuf_perm)]

            for rname, h_in in (
                ("empirically_corrupted", h_corrupt),
                ("ridge_pred_special", h_r_pred),
                ("ridge_mean_special", h_r_mean),
                ("ridge_shuffled_eeg", h_r_shuf),
            ):
                ev = evaluate_continuation_regime(
                    continuation,
                    input_hidden_states=h_in,
                    gt_hidden_states=h_gt_cal,
                    gt_native_latents=z_gt_cal,
                    train_native_pos_mean=train_native_pos_mean,
                    start_layer=dl,
                    image_ids=calib_128_ids,
                    device=device,
                )
                dec = _score_latents_decoded(ev["predicted_latents"], f"cont_cal_L{dl}_{subj}_{rname}")
                ev_clean = {k: v for k, v in ev.items() if k != "predicted_latents"}
                ev_clean["decoded"] = dec
                cal_per_subj[rname][subj] = ev_clean

        continuation_dev_select[str(dl)] = {
            rname: _macro_mean_continuation_regime(entries) for rname, entries in sel_per_subj.items()
        }
        for rname, entries in cal_per_subj.items():
            layer_cont_cal[rname] = _macro_mean_continuation_regime(entries)
        continuation_summary[str(dl)] = layer_cont_cal
        write_json(
            out_dir / "continuation_ckpt.json",
            {
                "schema": "v2_val_multirep",
                "continuation_dev_select": continuation_dev_select,
                "continuation_summary": continuation_summary,
            },
        )

        print(
            f"[S7.0:Cont L{dl:02d}] exact_c2w={layer_cont_cal['exact_gt']['decoded']['convnext_2way']:.4f} "
            f"coarse_c2w={layer_cont_cal['gt_global_coarse_4x4_mean_spec']['decoded']['convnext_2way']:.4f} "
            f"corrupt4x4_amp={layer_cont_cal['empirically_corrupted']['error_amplification_ratio']:.2f}x "
            f"corrupt4x4_c2w={layer_cont_cal['empirically_corrupted']['decoded']['convnext_2way']:.4f} "
            f"sel_ridge_c2w={continuation_dev_select[str(dl)]['ridge_pred_special']['decoded']['convnext_2way']:.4f} "
            f"cal_ridge_pred_c2w={layer_cont_cal['ridge_pred_special']['decoded']['convnext_2way']:.4f} "
            f"cal_ridge_mean_c2w={layer_cont_cal['ridge_mean_special']['decoded']['convnext_2way']:.4f} "
            f"cal_shuf_c2w={layer_cont_cal['ridge_shuffled_eeg']['decoded']['convnext_2way']:.4f}",
            flush=True,
        )
        del sh
        gc.collect()

    # ------------------------------------------------------------------
    # Select continuation intermediate layer STRICTLY on `dev_select` (pilot macro avg)!
    # ------------------------------------------------------------------
    best_cont_inter_l = max(
        (l for l in DINO_CANDIDATE_LAYERS if l < 24),
        key=lambda l: continuation_dev_select[str(l)]["ridge_pred_special"]["decoded"]["convnext_2way"],
    )
    print(
        f"[S7.0:ContSelect] Selected intermediate continuation layer on dev_select (3-subject macro): L{best_cont_inter_l}",
        flush=True,
    )

    # Render Oracle & Actual EEG-Predicted Cohort-12 Visual Grids (for reference subject sub-08)
    s_grid = "sub-08" if "sub-08" in pilot_subjects else pilot_subjects[0]
    pinfo_grid = pilot_designs_cont[s_grid]
    si_cont = pinfo_grid["split"]
    f_cont = pinfo_grid["features"]
    des_cont = pinfo_grid["design"]
    cal128_xv_grid = pinfo_grid["cal128_xv"]

    c12_orig_rgb = torch.stack([s62._load_image_rgb_256(image_map[i])[1] for i in cohort_12_ids], dim=0)
    with torch.no_grad():
        c12_dev = c12_orig_rgb.to(device=device, dtype=torch.float32)
        c12_z_nat = rae_inner.encode(c12_dev).latent.detach().cpu().float()
        c12_h = extract_dino_intermediate_hidden_states(rae_inner, c12_dev, layers=(best_cont_inter_l, 24))
        c12_h_inter = c12_h[best_cont_inter_l].detach().cpu().float()

    sh_inter = dino_store.load_layer(
        best_cont_inter_l,
        keys=("train_position_mean", "train_special_mean", "special_tokens", "global_target", "spatial_4x4"),
        dtype=torch.float32,
    )
    sh_24 = dino_store.load_layer(
        24,
        keys=("train_position_mean", "train_special_mean", "special_tokens", "global_target", "spatial_4x4"),
        dtype=torch.float32,
    )
    pos_mu_i = sh_inter["train_position_mean"]
    spec_mu_i = sh_inter["train_special_mean"].unsqueeze(0).expand(len(cohort_12_ids), -1, -1)
    p_c12 = split_dino_hidden_state(c12_h_inter)
    g_c12, sp16_c12 = decompose_dino_patches(p_c12["patches"], pos_mu_i)
    sp4_c12 = pool_spatial_residuals(sp16_c12, resolutions=(4,))[4]
    tr_idx_c = [dino_store.image_id_to_idx[i] for i in si_cont["train_fit_ids"]]
    pca512_i = fit_visual_subspace("pca", sh_inter["spatial_4x4"][tr_idx_c], n_components=512)
    h_c12_pca512 = assemble_dino_hidden_state(
        p_c12["cls"], p_c12["registers"],
        recompose_dino_patches(g_c12, enforce_zero_spatial_mean(pca512_i.inverse_transform(pca512_i.project(sp16_c12))), pos_mu_i),
    )
    h_c12_coarse = build_coarse_hidden_state(
        global_vec=g_c12, spatial_4x4=sp4_c12, special_tokens=spec_mu_i, train_position_mean=pos_mu_i
    )
    g_a_i = float(probe_matrix[win_bb][str(win_ul)][str(best_cont_inter_l)][s_grid]["global"]["best_alpha"])
    s4_a_i = float(probe_matrix[win_bb][str(win_ul)][str(best_cont_inter_l)][s_grid]["spatial_4x4"]["best_alpha"])
    oof_g_i = cross_fit_oof_ridge(f_cont["x_train"], sh_inter["global_target"][tr_idx_c], si_cont["train_fit_ids"], alpha=g_a_i, n_folds=5, seed=int(args.seed), device=device)
    oof_s4_i = cross_fit_oof_ridge(f_cont["x_train"], sh_inter["spatial_4x4"][tr_idx_c], si_cont["train_fit_ids"], alpha=s4_a_i, n_folds=5, seed=int(args.seed), device=device)
    h_c12_corrupt = corrupt_hidden_states_empirically(
        c12_h_inter,
        train_position_mean=pos_mu_i,
        global_noise_model=EmpiricalResidualNoiseModel.fit(oof_g_i - sh_inter["global_target"][tr_idx_c], joint_event_dims=True),
        spatial_4x4_noise_model=EmpiricalResidualNoiseModel.fit(oof_s4_i - sh_inter["spatial_4x4"][tr_idx_c], joint_event_dims=True),
        seed=int(args.seed) + 77,
    )

    with torch.no_grad():
        rgb_nat_oracle, _ = decode_raw_with_stats(rae, c12_z_nat, batch_size=12, device=device, label="c12_nat")
        rgb_inter_exact, _ = decode_raw_with_stats(rae, continuation(c12_h_inter.to(device), best_cont_inter_l).cpu(), batch_size=12, device=device, label="c12_exact")
        rgb_inter_pca, _ = decode_raw_with_stats(rae, continuation(h_c12_pca512.to(device), best_cont_inter_l).cpu(), batch_size=12, device=device, label="c12_pca")
        rgb_inter_coarse, _ = decode_raw_with_stats(rae, continuation(h_c12_coarse.to(device), best_cont_inter_l).cpu(), batch_size=12, device=device, label="c12_coarse")
        rgb_inter_corrupt, _ = decode_raw_with_stats(rae, continuation(h_c12_corrupt.to(device), best_cont_inter_l).cpu(), batch_size=12, device=device, label="c12_corrupt")

    s63._render_custom_grid(
        columns=(
            ("orig", "Original"),
            ("nat_oracle", "Native L24 Oracle"),
            ("inter_exact", f"L{best_cont_inter_l} Exact Cont."),
            ("inter_pca", f"L{best_cont_inter_l} PCA-512 Oracle"),
            ("inter_coarse", f"L{best_cont_inter_l} GT Global+4x4"),
            ("inter_corrupt", f"L{best_cont_inter_l} OOF 4x4 Corrupt"),
        ),
        decoded_rgb={
            "orig": c12_orig_rgb,
            "nat_oracle": rgb_nat_oracle,
            "inter_exact": rgb_inter_exact,
            "inter_pca": rgb_inter_pca,
            "inter_coarse": rgb_inter_coarse,
            "inter_corrupt": rgb_inter_corrupt,
        },
        row_indices=list(range(len(cohort_12_ids))),
        row_labels=list(cohort_12_ids),
        out_png=fig_dir / "oracle_reconstruction_grid.png",
        out_jpg=fig_dir / "oracle_reconstruction_grid_preview.jpg",
        tile=128,
    )

    # Actual EEG-Predicted Grid (first 12 images of dev_calib — 100% held out!)
    cal_grid_ids = calib_128_ids[:12]
    cal_grid_orig = cal128_target_rgb[:12]
    cal_grid_xv = cal128_xv_grid[:12]
    with torch.no_grad():
        cal_grid_nat_o, _ = decode_raw_with_stats(rae, gt_native_cal128[:12], batch_size=12, device=device, label="cg_nat")
        g_a_24 = float(probe_matrix[win_bb][str(win_ul)]["24"][s_grid]["global"]["best_alpha"])
        s4_a_24 = float(probe_matrix[win_bb][str(win_ul)]["24"][s_grid]["spatial_4x4"]["best_alpha"])
        g24_p = fit_predict_svd_ridge_multi_alpha(des_cont, sh_24["global_target"][tr_idx_c], cal_grid_xv, alphas=(g_a_24,))[0][g_a_24].cpu()
        s24_p = enforce_zero_spatial_mean(fit_predict_svd_ridge_multi_alpha(des_cont, sh_24["spatial_4x4"][tr_idx_c], cal_grid_xv, alphas=(s4_a_24,))[0][s4_a_24].cpu())
        spec24_p = fit_predict_svd_ridge_multi_alpha(des_cont, sh_24["special_tokens"][tr_idx_c], cal_grid_xv, alphas=(g_a_24,))[0][g_a_24].cpu()
        h24_eeg = build_coarse_hidden_state(global_vec=g24_p, spatial_4x4=s24_p, special_tokens=spec24_p, train_position_mean=sh_24["train_position_mean"])
        rgb_eeg_l24, _ = decode_raw_with_stats(rae, continuation(h24_eeg.to(device), 24).cpu(), batch_size=12, device=device, label="cg_l24")

        gi_p = fit_predict_svd_ridge_multi_alpha(des_cont, sh_inter["global_target"][tr_idx_c], cal_grid_xv, alphas=(g_a_i,))[0][g_a_i].cpu()
        si_p = enforce_zero_spatial_mean(fit_predict_svd_ridge_multi_alpha(des_cont, sh_inter["spatial_4x4"][tr_idx_c], cal_grid_xv, alphas=(s4_a_i,))[0][s4_a_i].cpu())
        speci_p = fit_predict_svd_ridge_multi_alpha(des_cont, sh_inter["special_tokens"][tr_idx_c], cal_grid_xv, alphas=(g_a_i,))[0][g_a_i].cpu()
        hi_pred_s = build_coarse_hidden_state(global_vec=gi_p, spatial_4x4=si_p, special_tokens=speci_p, train_position_mean=pos_mu_i)
        hi_mean_s = build_coarse_hidden_state(global_vec=gi_p, spatial_4x4=si_p, special_tokens=sh_inter["train_special_mean"].unsqueeze(0).expand(len(cal_grid_ids), -1, -1), train_position_mean=pos_mu_i)
        hi_shuf = hi_pred_s[torch.from_numpy(derange_by_image_id(cal_grid_ids, seed=int(args.seed)))]
        rgb_eeg_inter_ps, _ = decode_raw_with_stats(rae, continuation(hi_pred_s.to(device), best_cont_inter_l).cpu(), batch_size=12, device=device, label="cg_ips")
        rgb_eeg_inter_ms, _ = decode_raw_with_stats(rae, continuation(hi_mean_s.to(device), best_cont_inter_l).cpu(), batch_size=12, device=device, label="cg_ims")
        rgb_eeg_shuf, _ = decode_raw_with_stats(rae, continuation(hi_shuf.to(device), best_cont_inter_l).cpu(), batch_size=12, device=device, label="cg_shuf")

    s63._render_custom_grid(
        columns=(
            ("orig", "Original"),
            ("nat_oracle", "Native L24 Oracle"),
            ("eeg_l24", "L24 Ridge EEG"),
            ("eeg_inter_ps", f"L{best_cont_inter_l} Ridge+Cont (PredSpec)"),
            ("eeg_inter_ms", f"L{best_cont_inter_l} Ridge+Cont (MeanSpec)"),
            ("eeg_shuf", "Shuffled EEG"),
        ),
        decoded_rgb={
            "orig": cal_grid_orig,
            "nat_oracle": cal_grid_nat_o,
            "eeg_l24": rgb_eeg_l24,
            "eeg_inter_ps": rgb_eeg_inter_ps,
            "eeg_inter_ms": rgb_eeg_inter_ms,
            "eeg_shuf": rgb_eeg_shuf,
        },
        row_indices=list(range(len(cal_grid_ids))),
        row_labels=list(cal_grid_ids),
        out_png=fig_dir / "ridge_eeg_reconstruction_grid.png",
        out_jpg=fig_dir / "ridge_eeg_reconstruction_grid_preview.jpg",
        tile=128,
    )

    # Render Heatmaps & Diagnostic Curves
    _plot_ubm_x_dino_heatmaps(
        macro_matrix,
        ubm_layers=ubm_layer_ids,
        dino_layers=DINO_CANDIDATE_LAYERS,
        out_path=fig_dir / "ubm_x_dino_heatmaps.png",
    )
    _plot_layer_and_continuation_curves(
        dino_layers=DINO_CANDIDATE_LAYERS,
        best_ubm_curves=macro_matrix[win_bb][str(win_ul)],
        continuation_summary=continuation_summary,
        raw_eeg_bins=raw_eeg_report[pilot_subjects[0]]["time_bins"],
        out_path=fig_dir / "dino_layer_and_continuation_curves.png",
    )

    # ------------------------------------------------------------------
    # Same-layer consistent, multi-subject Stage 7.1 recommendation (review before launch!)
    # ------------------------------------------------------------------
    win_dl_global = int(best_global_tuple[3])
    win_dl_spatial = int(win_dl)
    l24_s4 = macro_matrix[win_bb][str(win_ul)]["24"]["spatial_4x4_cos_calib"]
    l24_g = macro_matrix[win_bb][str(win_ul)]["24"]["global_centered_cos_calib"]
    l24_ridge_c2w = continuation_summary["24"]["ridge_pred_special"]["decoded"]["convnext_2way"]

    # Evaluate spatial improvement AND continuation viability on the EXACT SAME layer `cand_l`!
    cand_l = int(best_cont_inter_l)
    cand_s4 = macro_matrix[win_bb][str(win_ul)][str(cand_l)]["spatial_4x4_cos_calib"]
    cand_g = macro_matrix[win_bb][str(win_ul)][str(cand_l)]["global_centered_cos_calib"]
    cand_ridge_c2w = continuation_summary[str(cand_l)]["ridge_pred_special"]["decoded"]["convnext_2way"]
    cand_shuf_c2w = continuation_summary[str(cand_l)]["ridge_shuffled_eeg"]["decoded"]["convnext_2way"]
    cand_amp = continuation_summary[str(cand_l)]["empirically_corrupted"]["error_amplification_ratio"]
    cand_corrupt_c2w = continuation_summary[str(cand_l)]["empirically_corrupted"]["decoded"]["convnext_2way"]

    # Also check spatial winner's own predictability delta vs L24
    sp_win_s4 = macro_matrix[win_bb][str(win_ul)][str(win_dl_spatial)]["spatial_4x4_cos_calib"]
    sp_win_g = macro_matrix[win_bb][str(win_ul)][str(win_dl_spatial)]["global_centered_cos_calib"]

    same_layer_spatial_gain = bool(cand_s4 >= l24_s4 + 0.005)
    # Primary continuation viability gate uses ACTUAL EEG ridge predictions (3-subject pilot macro avg)!
    same_layer_cont_viable = bool(
        (cand_ridge_c2w >= l24_ridge_c2w + 0.005)
        and (cand_ridge_c2w > cand_shuf_c2w + 0.01)
        and (cand_amp < 2.5)
    )
    if same_layer_spatial_gain and same_layer_cont_viable:
        recommended_mode = "direct_frozen_dino_continuation"
        rationale = (
            f"Same layer L{cand_l} (selected on dev_select, 3-subject pilot macro avg) improves both "
            f"4x4 spatial predictability (L24={l24_s4:.4f} -> L{cand_l}={cand_s4:.4f}) AND actual EEG ridge "
            f"continuation decoding (L24 c2w={l24_ridge_c2w:.4f} -> L{cand_l} c2w={cand_ridge_c2w:.4f}, "
            f"shuffled={cand_shuf_c2w:.4f}, 4x4-corrupt amp={cand_amp:.2f}x, c2w={cand_corrupt_c2w:.4f})."
        )
    elif win_dl_spatial < 24 and (sp_win_s4 >= l24_s4 + 0.005 or sp_win_g >= l24_g + 0.005):
        recommended_mode = "intermediate_aux_supervision_with_native_decoder"
        rationale = (
            f"Spatial winner L{win_dl_spatial} improves intermediate predictability vs L24 "
            f"(4x4 cos L24={l24_s4:.4f} -> L{win_dl_spatial}={sp_win_s4:.4f}, global L24={l24_g:.4f} -> {sp_win_g:.4f}), "
            f"but same-layer continuation at L{cand_l} does not satisfy both spatial gain and actual-EEG continuation "
            f"viability (L{cand_l} 4x4={cand_s4:.4f}, ridge c2w={cand_ridge_c2w:.4f} vs L24={l24_ridge_c2w:.4f}, "
            f"4x4-corrupt amp={cand_amp:.2f}x). Use L{win_dl_spatial} as auxiliary supervision with native L24 decoding."
        )
    else:
        recommended_mode = "native_l24_with_stage7_1_decoupled_heads"
        rationale = (
            f"No intermediate DINO layer substantially improves both spatial predictability and continuation "
            f"over native L24 across the 3 pilot subjects (spatial winner L{win_dl_spatial}: 4x4={sp_win_s4:.4f} vs "
            f"L24={l24_s4:.4f}; continuation candidate L{cand_l}: ridge c2w={cand_ridge_c2w:.4f} vs L24={l24_ridge_c2w:.4f})."
        )

    mem_log.append(_check_memory_headroom("end"))
    eeg_store.close()

    report = {
        "stage": "7.0",
        "elapsed_sec": round(time.time() - t0, 1),
        "pinned_rae": {"repo": PINNED_RAE_REPO, "revision": PINNED_RAE_REVISION},
        "dino_geometry": dino_geom,
        "fp32_continuation_equivalence": equiv_report,
        "ubm_metadata": ubm_meta_by_backbone,
        "pilot_subjects": pilot_subjects,
        "all_train_subjects": list(ALL_TRAIN_SUBJECTS),
        "multisubject_audit": {
            "global_reserved_count": multisubj_audit["global_reserved_count"],
            "train_fit_count": len(train_fit_ids),
            "dev_select_count": len(dev_select_ids),
            "dev_calib_count": len(dev_calib_ids),
            "dev_eval_count": len(dev_eval_ids),
        },
        "ubm_x_dino_macro_matrix": macro_matrix,
        "ubm_x_dino_per_subject": probe_matrix,
        "highres_8x8_16x16_pilot": {str(k): v for k, v in highres_results.items()},
        "meta_dinov2_l16_reference": meta_ref_results,
        "incremental_beyond_global": incremental_report,
        "raw_eeg_time_resolved_baseline": raw_eeg_report,
        "all9_validation": all9_validation,
        "visual_subspace_comparison": subspace_report,
        "frozen_continuation_dev_select": continuation_dev_select,
        "frozen_continuation_feasibility": continuation_summary,
        "selection_summary": {
            "selected_backbone": win_bb,
            "selected_ubm_layer": win_ul,
            "selected_dino_layer_spatial": win_dl_spatial,
            "selected_dino_layer_global": win_dl_global,
            "selected_continuation_layer_dev_select": cand_l,
            "same_layer_spatial_gain": same_layer_spatial_gain,
            "same_layer_continuation_viable": same_layer_cont_viable,
            "recommended_stage7_1_mode": recommended_mode,
            "rationale": rationale,
            "auto_launch_stage7_1": False,
        },
        "memory_telemetry": mem_log,
        "figures": [
            "figures/ubm_x_dino_heatmaps.png",
            "figures/dino_layer_and_continuation_curves.png",
            "figures/oracle_reconstruction_grid.png",
            "figures/ridge_eeg_reconstruction_grid.png",
        ],
    }
    write_json(out_dir / "stage7_0_report.json", report)
    print(f"[S7.0] DONE in {report['elapsed_sec']:.1f}s | DECISION: {recommended_mode}", flush=True)
    print(f"[S7.0] Rationale: {rationale}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
