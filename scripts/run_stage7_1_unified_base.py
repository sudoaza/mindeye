#!/usr/bin/env python3
"""Stage 7.1 — Unified DINOv2-Base reconstruction pipeline (orchestration only).

Combines the Stage 6.7 UBM-LoRA backbone, the 7.05 shared attentive dual head (optional L02
appearance head), DINOv2-Base L06 semantic targets, a prediction-aware global-to-spatial mapper
into native Base L12 `[B, 768, 16, 16]`, and the frozen pretrained DiT-DH-XL + frozen Base RAE
decoder at 256x256.

Phases (digest-gated resume):
  setup -> Base target bank -> B (L02 probe, opt-in) -> C1 frozen probe -> C2 joint LoRA
  -> post-hoc guarded checkpoint selection -> D (mapper on mapper_holdout neural reg)
  -> E (independent g/s fractions + strength on pilot dev_select)
  -> F (verify_512 decode cohort; semantic; grids; CIs).

Reusable logic lives in `mindseye.stage7_1_unified_base` and the Stage 6/7 libraries.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file as save_safetensors_pt

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_stage7_0_predictability as s70  # noqa: E402
import run_stage7_05_feasibility as s705  # noqa: E402
from mindseye.cache import digest, write_json  # noqa: E402
from mindseye.generation.recovery_rae import RecoveryRAE  # noqa: E402
from mindseye.stage5_ubm import ClipLoss, TargetStandardScaler  # noqa: E402
from mindseye.stage6_1_dino import CanonicalDINOLoss  # noqa: E402
from mindseye.stage6_2_rae import (  # noqa: E402
    DiskStreamingSubjectEEGStore,
    derange_by_image_id,
    deterministic_seed,
    load_a0_ubm_for_reconstruction_lora,
    load_subject_affine_checkpoint,
    reshape_ubm_tokens,
    set_ubm_lora_trainable,
    verify_and_reshape_ubm_tokens,
    verify_multisubject_data_audit,
    verify_official_test_exclusion,
    verify_ubm_lora_freeze_contract,
)
from mindseye.stage6_protocol import verify_tensor_cache_sha256  # noqa: E402
from mindseye.stage7_05_dit import (  # noqa: E402
    from_dit_normalized_latent,
    load_rae_base_dit_and_stats,
    refine_latent_with_rae_dit,
    to_dit_normalized_latent,
    verify_base_rae_dit_compatibility,
)
from mindseye.stage7_1_unified_base import (  # noqa: E402
    STAGE7_1_PILOT_SUBJECTS,
    STAGE7_1_SCALE_MULTIPLIERS,
    STAGE7_1_SEEDS,
    STAGE7_1_STRENGTHS,
    STAGE7_1_TRAIN_SUBJECTS,
    STAGE7_1_TRANSFER_SUBJECTS,
    ConvNeXtEvaluator,
    GlobalToSpatialBaseMapper,
    UnifiedBaseDualHead,
    aggregate_multiseed_per_stimulus,
    appearance_regression_loss,
    assert_recomposition_parity,
    build_multisubject_unique_stimulus_batches,
    build_stage68_verify_512_ids,
    compute_multisubject_paired_cis,
    compute_or_load_train_mean_rgb,
    compute_shared_head_gradient_diagnostics,
    config_digest,
    count_trainable,
    evaluate_semantic_metrics_full,
    extract_and_cache_stage71_base_bank,
    fit_regime7b_eeg_to_native_base,
    freeze_module,
    inverse_subject_image_weights,
    load_digest_checkpoint,
    load_stage71_base_bank,
    partition_mapper_holdout_ids,
    reconstruct_canonical_stage71_splits,
    reconstruct_native_base_latent,
    save_digest_checkpoint,
    score_decoded_images_stage71,
    select_posthoc_guarded_checkpoint,
)
from mindseye.stage7_predictability import (  # noqa: E402
    RIDGE_ALPHAS,
    ElectrodePreservingPCA,
    SVDRidgeDesign,
    cross_fit_oof_ridge,
    fit_predict_svd_ridge_multi_alpha,
)
from mindseye.stage7_targets import (  # noqa: E402
    UBM_RELATIVE_DEPTHS,
    _load_rgb_batch,
    extract_ubm_intermediate_tokens,
)

DEFAULT_S67_DIR = Path("/workspace/things-eeg2/stage6_7_multisubject")
DEFAULT_OUTPUT_DIR = Path("/workspace/things-eeg2/stage7_1_unified_base_v2")
DEFAULT_DIT_CACHE_DIR = Path("/workspace/things-eeg2/stage7_05_feasibility/rae_collections_pinned")
DEFAULT_A0_DIR = Path("/workspace/things-eeg2/stage6_1_recovery/run_a0_incumbent_loss")
DEFAULT_NEURO_DIR = Path("/workspace/things-eeg2/stage6_7_neuro_cache")
DEFAULT_S70_DIR = Path("/workspace/things-eeg2/stage7_0_predictability")
DEFAULT_SUB01_S5_JSON = Path(
    "/workspace/things-eeg2/stage5-neuro-cache/sub-01_ses-04_task-train_run-05_s0_d0.5.json"
)
DEFAULT_THINGS_ROOT = Path("/workspace/things-eeg2/nm000232")
DEFAULT_DIT_SUBPATH = "DiTs/Dinov2/wReg_base/ImageNet256/DiTDH-XL/stage2_model.pt"
DEFAULT_CACHE_TAG = "_ses-04_task-train_run-05_s0_d0.5_s67"
DEFAULT_COHORT_JSON = ROOT / "docs" / "assets" / "audit" / "reconstruction_audit.json"
DEFAULT_SUB01_MANIFEST = Path("/workspace/things-eeg2/dev.jsonl")
DIT_BATCH = 16
ENCODE_BATCH = 128
N_CHANNELS = 63
N_EEG_SAMPLES = 100
D_MODEL = 768
SELECTION_STRENGTH = 0.10
DIAGNOSTIC_STRENGTH = 0.10
CI_METRICS = (
    "convnext_2way",
    "pixel_residual_pearson_r",
    "luma_4x4_residual_cos",
    "edge_4x4_residual_cos",
    "ssim",
)
GRID_ROWS = 12


def _log(msg: str) -> None:
    print(f"[S7.1] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Per-subject row structure
# ---------------------------------------------------------------------------


@dataclass
class SubjectRows:
    """Row indices into one subject's neural cache for every Stage 7.1 split."""

    subject: str
    is_train: bool
    train_img_to_trials: dict[str, list[int]]
    sel_by_id: dict[str, list[int]]
    cal_by_id: dict[str, list[int]]
    ev_by_id: dict[str, list[int]]
    vh_by_id: dict[str, list[int]]
    positions: torch.Tensor = field(default_factory=lambda: torch.empty(0))


def _group_rows(rows: Sequence[int], ids: Sequence[str]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for r, iid in zip(rows, ids):
        out.setdefault(str(iid), []).append(int(r))
    return out


def build_subject_rows(
    meta: Mapping[str, Any],
    subject: str,
    *,
    tr_set: set[str],
    sel_set: set[str],
    cal_set: set[str],
    eval_set: set[str],
    vh_set: set[str],
    is_train: bool,
) -> SubjectRows:
    """Leakage-checked split assignment (Stage 7.0 helper) with all-trial / all-rep grouping."""
    sp = s70._split_subject_trials(
        meta,
        train_fit_set=tr_set,
        dev_select_set=sel_set,
        dev_calib_set=cal_set,
        dev_eval_set=eval_set | vh_set,
        first_trial_only=False,
        subject=subject,
        require_full_val_coverage=is_train,
    )
    mr = meta["val_multirep_rows"]
    ev_rows = [i for i, r in enumerate(mr) if str(r["image_id"]) in eval_set]
    vh = meta["val_holdout_rows"]
    vh_rows = [i for i, r in enumerate(vh) if str(r["image_id"]) in vh_set]
    return SubjectRows(
        subject=subject,
        is_train=is_train,
        train_img_to_trials=_group_rows(sp["train_fit_rows"], sp["train_fit_ids"]),
        sel_by_id={k: list(v) for k, v in sp["dev_select_all_rows_by_id"].items()},
        cal_by_id={k: list(v) for k, v in sp["dev_calib_all_rows_by_id"].items()},
        ev_by_id=_group_rows(ev_rows, [str(mr[i]["image_id"]) for i in ev_rows]),
        vh_by_id=_group_rows(vh_rows, [str(vh[i]["image_id"]) for i in vh_rows]),
    )


def filter_img_map(img_map: Mapping[str, list[int]], keep_ids: Sequence[str] | set[str]) -> dict[str, list[int]]:
    keep = set(str(i) for i in keep_ids)
    return {k: list(v) for k, v in img_map.items() if k in keep}


# ---------------------------------------------------------------------------
# Neural stack
# ---------------------------------------------------------------------------


class NeuralStack:
    """UBM backbone (6.7 LoRA init) + subject affine + unified dual head + EEG store."""

    def __init__(
        self,
        *,
        ubm: nn.Module,
        affine: nn.Module,
        head: UnifiedBaseDualHead,
        store: DiskStreamingSubjectEEGStore,
        rows: Mapping[str, SubjectRows],
        token_geom: Mapping[str, Any],
        train_subjects: Sequence[str],
        device: torch.device,
    ) -> None:
        self.ubm = ubm
        self.affine = affine
        self.head = head
        self.store = store
        self.rows = rows
        self.n_ch = int(token_geom["n_channels"])
        self.n_tm = int(token_geom["n_times"])
        self.token_order = str(token_geom["token_order"])
        self.train_subjects = list(train_subjects)
        self.affine_idx = {s: affine.index_for_subject(s) for s in rows}
        self.device = device

    def encode(self, x: torch.Tensor, pos: torch.Tensor, sidx: int | torch.Tensor | None) -> torch.Tensor:
        """`[B, C, T]` EEG + `[B, C, 3]` positions -> flat UBM tokens `[B, N, 768]` (after subject affine)."""
        tok3 = self.ubm.forward_tokens(x, pos)
        tok4 = reshape_ubm_tokens(tok3, self.n_ch, self.n_tm, self.token_order)
        tok4 = self.affine(tok4, sidx)
        return tok4.reshape(tok4.shape[0], -1, tok4.shape[-1])

    def pooled(self, x: torch.Tensor, pos: torch.Tensor, sidx: int | torch.Tensor | None) -> torch.Tensor:
        """`[B, C, T]` EEG + `[B, C, 3]` positions -> pooled `[B, 768]` (shared AttentivePool)."""
        return self.head.pool(self.encode(x, pos, sidx)).float()

    def project(
        self, pooled: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        p_clip = self.head.clip_proj(pooled).float()
        p_reg = self.head.reg_proj(pooled).float()
        p_app = self.head.app_proj(pooled).float() if self.head.app_proj is not None else None
        p_vith = (
            self.head.clip_vith_proj(pooled).float()
            if getattr(self.head, "clip_vith_proj", None) is not None
            else None
        )
        return p_clip, p_reg, p_app, p_vith

    def fetch_train_batch(self, batch: Mapping[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mixed-subject batch -> EEG `[B, C, T]`, positions `[B, C, 3]`, affine indices `[B]`."""
        s_idx = np.asarray(batch["subject_indices"], dtype=np.int64)
        t_rows = np.asarray(batch["trial_rows"], dtype=np.int64)
        b = len(s_idx)
        x = torch.empty((b, N_CHANNELS, N_EEG_SAMPLES), dtype=torch.float32, device=self.device)
        pos = torch.empty((b, N_CHANNELS, 3), dtype=torch.float32, device=self.device)
        sidx = torch.empty((b,), dtype=torch.long, device=self.device)
        for si in np.unique(s_idx):
            subj = self.train_subjects[int(si)]
            where = np.nonzero(s_idx == si)[0]
            xs = self.store.fetch_rows(subj, "train_x", [int(t_rows[w]) for w in where], dtype=torch.float32)
            w_t = torch.as_tensor(where, device=self.device, dtype=torch.long)
            x[w_t] = xs.to(self.device)
            pos[w_t] = self.rows[subj].positions.to(self.device).unsqueeze(0).expand(len(where), -1, -1)
            sidx[w_t] = int(self.affine_idx[subj])
        return x, pos, sidx

    @torch.no_grad()
    def predict_rows(
        self,
        subject: str,
        split_key: str,
        rows: Sequence[int],
        *,
        want_pooled: bool = False,
        batch_size: int = 256,
    ) -> dict[str, torch.Tensor]:
        """Standardized-space clip/reg head outputs (and pooled features) for `rows`, in order."""
        was_training = self.head.training
        self.head.eval()
        self.ubm.backbone.eval()
        clip_out: list[torch.Tensor] = []
        reg_out: list[torch.Tensor] = []
        vith_out: list[torch.Tensor] = []
        pool_out: list[torch.Tensor] = []
        spatial_out: list[torch.Tensor] = []
        pos_all = self.rows[subject].positions.to(self.device)
        has_vith = getattr(self.head, "clip_vith_proj", None) is not None
        has_spatial = getattr(self.head, "l12_spatial", None) is not None
        for start in range(0, len(rows), batch_size):
            chunk = list(rows[start : start + batch_size])
            x = self.store.fetch_rows(subject, split_key, chunk, dtype=torch.float32).to(self.device)
            pos = pos_all.unsqueeze(0).expand(len(chunk), -1, -1)
            with torch.amp.autocast(self.device.type, dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                tokens = self.encode(x, pos, self.affine_idx[subject])
                pooled = self.head.pool(tokens).float()
                p_clip, p_reg, _, p_vith = self.project(pooled)
                if has_spatial:
                    spatial_out.append(self.head.l12_spatial(tokens).float().flatten(1).cpu())
            clip_out.append(p_clip.cpu())
            reg_out.append(p_reg.cpu())
            if has_vith and p_vith is not None:
                vith_out.append(p_vith.cpu())
            pool_out.append(pooled.cpu())
        self.head.train(was_training)
        res = {"clip": torch.cat(clip_out), "reg": torch.cat(reg_out)}
        if has_vith and vith_out:
            res["clip_vith"] = torch.cat(vith_out)
        if has_spatial:
            res["spatial"] = torch.cat(spatial_out)
        if want_pooled:
            res["pooled"] = torch.cat(pool_out)
        return res

    def predict_by_id(
        self,
        subject: str,
        split_key: str,
        by_id: Mapping[str, list[int]],
        ids: Sequence[str],
        *,
        mode: str,
        want_pooled: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Per-image predictions: `mode='first'` uses the first trial, `mode='avg'` averages all reps."""
        if mode not in ("first", "avg"):
            raise ValueError(f"mode must be 'first' or 'avg', got {mode!r}")
        rows: list[int] = []
        seg: list[int] = []
        for k, iid in enumerate(ids):
            picked = by_id[iid] if mode == "avg" else by_id[iid][:1]
            rows.extend(picked)
            seg.extend([k] * len(picked))
        out = self.predict_rows(subject, split_key, rows, want_pooled=want_pooled)
        seg_t = torch.as_tensor(seg, dtype=torch.long)
        counts = torch.bincount(seg_t, minlength=len(ids)).clamp(min=1).float().unsqueeze(1)
        res: dict[str, torch.Tensor] = {}
        for key, val in out.items():
            acc = torch.zeros((len(ids), val.shape[1]), dtype=torch.float32)
            acc.index_add_(0, seg_t, val.float())
            res[key] = acc / counts
        return res


def lora_params(ubm: nn.Module) -> list[nn.Parameter]:
    return [p for n, p in ubm.backbone.named_parameters() if "lora_" in n]


def save_stage_checkpoint(path: Path, stack: NeuralStack, extra: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.pt")
    torch.save(
        {
            "head": {k: v.detach().cpu() for k, v in stack.head.state_dict().items()},
            "affine": {k: v.detach().cpu() for k, v in stack.affine.state_dict().items()},
            "lora": {n: p.detach().cpu().clone() for n, p in stack.ubm.backbone.named_parameters() if "lora_" in n},
            **dict(extra),
        },
        tmp,
    )
    tmp.replace(path)


def load_stage_checkpoint(path: Path, stack: NeuralStack) -> dict[str, Any]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    stack.head.load_state_dict(ck["head"])
    stack.affine.load_state_dict(ck["affine"])
    named = dict(stack.ubm.backbone.named_parameters())
    with torch.no_grad():
        for n, t in ck["lora"].items():
            named[n].copy_(t.to(device=named[n].device, dtype=named[n].dtype))
    return {k: v for k, v in ck.items() if k not in ("head", "affine", "lora")}


# ---------------------------------------------------------------------------
# Semantic metrics
# ---------------------------------------------------------------------------


def semantic_metrics(
    stack: NeuralStack,
    subject: str,
    split_key: str,
    by_id: Mapping[str, list[int]],
    ids: Sequence[str],
    *,
    mode: str,
    bank: Mapping[str, Any],
    scaler6: TargetStandardScaler,
    gallery_ids: Sequence[str] | None = None,
    clip_bank: Any | None = None,
    scaler_clip: TargetStandardScaler | None = None,
) -> dict[str, Any]:
    """Semantic metrics for clip and reg branches (gallery defaults to the same `ids`).

    When `clip_bank` + `scaler_clip` are provided and the stack emits `clip_vith`, also
    reports true CLIP ViT-H gallery metrics under `clip_vith`.
    """
    ids = [str(i) for i in ids]
    gal_ids = [str(i) for i in (gallery_ids if gallery_ids is not None else ids)]
    pred = stack.predict_by_id(subject, split_key, by_id, ids, mode=mode)
    gt_row = bank["l06_global"][[bank["id_to_idx"][i] for i in ids]]
    gt_gal = bank["l06_global"][[bank["id_to_idx"][i] for i in gal_ids]]
    id_to_gal = {iid: j for j, iid in enumerate(gal_ids)}
    true_idx = np.asarray([id_to_gal[i] for i in ids], dtype=np.int64)
    mu = scaler6.mean.view(-1)
    sd = scaler6.scale.view(-1)
    out: dict[str, Any] = {}
    for branch in ("reg", "clip"):
        metrics = evaluate_semantic_metrics_full(
            scaler6.inverse_transform(pred[branch]),
            gt_row,
            gt_gal,
            true_idx,
            mu,
            sd,
        )
        out[branch] = metrics
    if (
        clip_bank is not None
        and scaler_clip is not None
        and "clip_vith" in pred
    ):
        gt_v_row = torch.as_tensor(clip_bank.select_ordered(ids), dtype=torch.float32)
        gt_v_gal = torch.as_tensor(clip_bank.select_ordered(gal_ids), dtype=torch.float32)
        mu_c = scaler_clip.mean.view(-1)
        sd_c = scaler_clip.scale.view(-1)
        out["clip_vith"] = evaluate_semantic_metrics_full(
            scaler_clip.inverse_transform(pred["clip_vith"]),
            gt_v_row,
            gt_v_gal,
            true_idx,
            mu_c,
            sd_c,
        )
    # Primary keys remain reg-branch for selection compatibility
    out.update({k: v for k, v in out["reg"].items()})
    return out


def macro_over_subjects(per_subject: Mapping[str, Mapping[str, Any]], key_path: Sequence[str] | None = None) -> dict[str, float]:
    sample = next(iter(per_subject.values()))
    if key_path:
        probe = _nested_get(sample, key_path)
        keys = [k for k, v in probe.items() if isinstance(v, (int, float))]
        return {
            k: float(np.mean([_nested_get(per_subject[subj], key_path)[k] for subj in per_subject]))
            for k in keys
        }
    keys = [k for k, v in sample.items() if isinstance(v, (int, float))]
    return {k: float(np.mean([per_subject[subj][k] for subj in per_subject])) for k in keys}


def _nested_get(d: Mapping[str, Any], path: Sequence[str]) -> Any:
    cur: Any = d
    for k in path:
        cur = cur[k]
    return cur


def evaluate_dev_select(
    stack: NeuralStack,
    subjects: Sequence[str],
    sel_ids: Sequence[str],
    bank: Mapping[str, Any],
    scaler6: TargetStandardScaler,
    *,
    clip_bank: Any | None = None,
    scaler_clip: TargetStandardScaler | None = None,
) -> dict[str, Any]:
    """Primary selection metrics are FIRST-TRIAL (mode=first) for retrieval and reconstruction.

    DINO retrieval logs remain under `single_clip` / `averaged_clip` (historical keys —
    Meta ClipLoss on L06, not OpenAI CLIP). True CLIP ViT-H metrics use `single_clip_vith`.
    """
    kw = dict(bank=bank, scaler6=scaler6, clip_bank=clip_bank, scaler_clip=scaler_clip)
    single: dict[str, Any] = {}
    for s in subjects:
        _log(f"dev_select eval {s} mode=first n={len(sel_ids)}")
        single[s] = semantic_metrics(
            stack, s, "val_multirep_x", stack.rows[s].sel_by_id, sel_ids, mode="first", **kw
        )
    averaged: dict[str, Any] = {}
    for s in subjects:
        _log(f"dev_select eval {s} mode=avg n={len(sel_ids)}")
        averaged[s] = semantic_metrics(
            stack, s, "val_multirep_x", stack.rows[s].sel_by_id, sel_ids, mode="avg", **kw
        )
    out: dict[str, Any] = {
        "single": macro_over_subjects(single),
        "averaged": macro_over_subjects(averaged),
        "single_clip": macro_over_subjects(single, ("clip",)),
        "averaged_clip": macro_over_subjects(averaged, ("clip",)),
        # Alias for Stage 7.2 reporting clarity (same tensors as single_clip).
        "single_dino_ret": macro_over_subjects(single, ("clip",)),
        "averaged_dino_ret": macro_over_subjects(averaged, ("clip",)),
        "per_subject_single": single,
        "per_subject_averaged": averaged,
    }
    sample = next(iter(single.values()))
    if "clip_vith" in sample:
        out["single_clip_vith"] = macro_over_subjects(single, ("clip_vith",))
        out["averaged_clip_vith"] = macro_over_subjects(averaged, ("clip_vith",))
    return out


# ---------------------------------------------------------------------------
# Training loop (C1 frozen probe, C2 joint LoRA)
# ---------------------------------------------------------------------------


def train_stage(
    *,
    stage: str,
    stack: NeuralStack,
    train_subjects: Sequence[str],
    readout_train_ids: Sequence[str],
    sel_ids: Sequence[str],
    bank: Mapping[str, Any],
    scaler6: TargetStandardScaler,
    scaler2: TargetStandardScaler | None,
    clip_loss: nn.Module,
    reg_loss: nn.Module,
    param_groups: list[dict[str, Any]],
    lora_trainable: bool,
    max_epochs: int,
    patience: int,
    warmup_frac: float,
    out_dir: Path,
    args: argparse.Namespace,
    device: torch.device,
    clip_bank: Any | None = None,
    scaler_clip: TargetStandardScaler | None = None,
    clip_vith_loss_mod: nn.Module | None = None,
    lambda_clip: float = 0.0,
    lambda_clip_cosine: float = 0.25,
    extra_loss_fn: Any | None = None,
    batch_builder_fn: Any | None = None,
) -> dict[str, Any]:
    """ClipLoss(norm_kind=y) retrieval + 0.5 * CanonicalDINOLoss regression (+ 0.20 * L02 appearance).

    `extra_loss_fn(stack, batch, b_rows, pooled, tokens) -> (loss, parts)` (optional) adds
    stage-specific terms (Stage 7.4D: L12 spatial head + L06 auxiliary heads).

    Optional Stage 7.2 CLIP ViT-H aux: `lambda_clip * (ClipLoss + lambda_clip_cosine * cosine)`
    against a dedicated CLIP bank / scaler. Mapper / Phase D still consume DINO `reg` only.
    """
    from mindseye.stage7_2_dual_teacher import clip_vith_aux_loss

    optimizer = torch.optim.AdamW(param_groups)
    trainable = [p for g in param_groups for p in g["params"] if p.requires_grad]
    img_to_trials = {
        s: filter_img_map(stack.rows[s].train_img_to_trials, readout_train_ids) for s in train_subjects
    }
    _make_batches = batch_builder_fn or build_multisubject_unique_stimulus_batches
    steps_per_epoch = len(
        _make_batches(
            train_subjects, img_to_trials, epoch=1, batch_size=args.batch_size, base_seed=args.train_seed
        )
    )
    if args.smoke:
        steps_per_epoch = min(steps_per_epoch, int(args.smoke_steps))
    total_steps = max(1, steps_per_epoch * int(max_epochs))
    warm = int(round(warmup_frac * total_steps))
    use_clip_vith = (
        float(lambda_clip) > 0.0
        and clip_bank is not None
        and scaler_clip is not None
        and clip_vith_loss_mod is not None
        and getattr(stack.head, "clip_vith_proj", None) is not None
    )
    # Even with λ=0, evaluate CLIP ViT-H head when present (control runs).
    eval_clip_vith = getattr(stack.head, "clip_vith_proj", None) is not None and clip_bank is not None and scaler_clip is not None

    def _lr_factor(step: int) -> float:
        if warmup_frac <= 0.0:
            return 1.0
        if step < warm:
            return float(step + 1) / float(max(1, warm))
        prog = (step - warm) / float(max(1, total_steps - warm))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_factor)
    shared_params = list(stack.head.pool.parameters())
    history: list[dict[str, Any]] = []
    best_ret = -1e9
    best_ret_ep, no_imp = -1, 0
    best_clip_vith = -1e9
    out_dir.mkdir(parents=True, exist_ok=True)

    for ep in range(1, int(max_epochs) + 1):
        t_ep = time.time()
        stack.head.train()
        set_ubm_lora_trainable(stack.ubm, bool(lora_trainable))
        stack.ubm.backbone.train(bool(lora_trainable))
        batches = _make_batches(
            train_subjects, img_to_trials, epoch=ep, batch_size=args.batch_size, base_seed=args.train_seed
        )
        if args.smoke:
            batches = batches[: int(args.smoke_steps)]
        sums = {"clip": 0.0, "reg": 0.0, "app": 0.0, "clip_vith": 0.0, "total": 0.0}
        grad_diag: dict[str, float] | None = None
        for bi, batch in enumerate(batches):
            x, pos, sidx = stack.fetch_train_batch(batch)
            b_rows = [bank["id_to_idx"][i] for i in batch["image_ids"]]
            y6 = scaler6.transform(bank["l06_global"][b_rows]).to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                tokens = stack.encode(x, pos, sidx)
                pooled = stack.head.pool(tokens).float()
            p_clip, p_reg, p_app, p_vith = stack.project(pooled)
            l_clip = clip_loss(p_clip, y6)
            l_reg = reg_loss(p_reg, y6)
            loss = l_clip + 0.5 * l_reg
            l_app = None
            if p_app is not None:
                assert scaler2 is not None, "appearance head requires the L02 scaler"
                y2 = scaler2.transform(bank["l02_global"][b_rows]).to(device)
                l_app = appearance_regression_loss(p_app, y2)
                loss = loss + 0.20 * l_app
            l_vith = None
            if use_clip_vith:
                assert p_vith is not None and clip_vith_loss_mod is not None and scaler_clip is not None
                y_c = scaler_clip.transform(
                    torch.as_tensor(clip_bank.select_ordered(batch["image_ids"]), dtype=torch.float32)
                ).to(device)
                l_vith, _parts = clip_vith_aux_loss(
                    p_vith, y_c, clip_vith_loss_mod, lambda_cosine=float(lambda_clip_cosine)
                )
                loss = loss + float(lambda_clip) * l_vith
            elif p_vith is not None and clip_vith_loss_mod is not None and scaler_clip is not None and clip_bank is not None:
                # λ=0 control: still compute aux for logging / head warmup without adding to loss.
                y_c = scaler_clip.transform(
                    torch.as_tensor(clip_bank.select_ordered(batch["image_ids"]), dtype=torch.float32)
                ).to(device)
                l_vith, _parts = clip_vith_aux_loss(
                    p_vith, y_c, clip_vith_loss_mod, lambda_cosine=float(lambda_clip_cosine)
                )
            l_extra = None
            if extra_loss_fn is not None:
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    l_extra, _extra_parts = extra_loss_fn(stack, batch, b_rows, pooled, tokens)
                loss = loss + l_extra
            if bi == 0:
                grad_diag = compute_shared_head_gradient_diagnostics(
                    shared_params,
                    l_clip,
                    l_reg,
                    l_app,
                    w_runc=0.5,
                    w_app=0.20,
                    loss_clip_vith=l_vith if use_clip_vith else None,
                    w_clip_vith=float(lambda_clip) if use_clip_vith else 0.0,
                )
                _log(f"{stage} ep{ep} grad diag: {json.dumps({k: round(v, 6) for k, v in grad_diag.items()})}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            sums["clip"] += float(l_clip.item())
            sums["reg"] += float(l_reg.item())
            sums["app"] += float(l_app.item()) if l_app is not None else 0.0
            sums["clip_vith"] += float(l_vith.item()) if l_vith is not None else 0.0
            sums["total"] += float(loss.item())
            if bi % 50 == 0:
                extra = f" clip_vith={l_vith.item():.4f}" if l_vith is not None else ""
                _log(
                    f"{stage} ep{ep} batch {bi}/{len(batches)} loss={loss.item():.4f} "
                    f"clip={l_clip.item():.4f} reg={l_reg.item():.4f}{extra} "
                    f"lr={scheduler.get_last_lr()[0]:.2e}"
                )
        n_b = max(1, len(batches))
        t_train = time.time() - t_ep

        # Eval leaves backbone in eval(); restore LoRA train mode before next epoch
        was_backbone_training = bool(stack.ubm.backbone.training)
        ev = evaluate_dev_select(
            stack,
            train_subjects,
            sel_ids,
            bank,
            scaler6,
            clip_bank=clip_bank if eval_clip_vith else None,
            scaler_clip=scaler_clip if eval_clip_vith else None,
        )
        if lora_trainable:
            set_ubm_lora_trainable(stack.ubm, True)
            stack.ubm.backbone.train()
        elif was_backbone_training:
            stack.ubm.backbone.train()

        # FIRST-TRIAL primary keys for both retrieval and reconstruction cosine (REG branch)
        ret = float(ev["single"]["std_pairwise_2way"])
        rec = float(ev["single"]["native_centered_cosine"])
        clip_ret = float(ev["single_clip"]["std_pairwise_2way"])
        clip_vith_ret = float(ev.get("single_clip_vith", {}).get("std_pairwise_2way", -1.0))
        ck_path = out_dir / f"epoch_{ep:02d}.pt"
        save_stage_checkpoint(
            ck_path,
            stack,
            {"epoch": ep, "stage": stage, "dev_select": ev, "ret": ret, "rec": rec},
        )
        if ret > best_ret:
            best_ret, best_ret_ep, no_imp = ret, ep, 0
            save_stage_checkpoint(
                out_dir / "best_semantic_retrieval.pt",
                stack,
                {"epoch": ep, "stage": stage, "dev_select": ev},
            )
        else:
            no_imp += 1
        if eval_clip_vith and clip_vith_ret > best_clip_vith:
            best_clip_vith = clip_vith_ret
            save_stage_checkpoint(
                out_dir / "best_clip_vith_retrieval.pt",
                stack,
                {
                    "epoch": ep,
                    "stage": stage,
                    "dev_select": ev,
                    "selection": "best_clip_vith_retrieval",
                    "dev_select_single_clip_vith_std_pairwise_2way": clip_vith_ret,
                },
            )

        history.append(
            {
                "stage": stage,
                "epoch": ep,
                "checkpoint_path": str(ck_path),
                "batches": len(batches),
                "train_seconds": round(t_train, 1),
                "total_seconds": round(time.time() - t_ep, 1),
                "loss_means": {k: v / n_b for k, v in sums.items()},
                "grad_diag_first_batch": grad_diag,
                "dev_select_single_std_pairwise_2way": ret,
                "dev_select_single_native_centered_cosine": rec,
                "dev_select_single_clip_std_pairwise_2way": clip_ret,
                "dev_select_single_clip_native_centered_cosine": float(ev["single_clip"]["native_centered_cosine"]),
                "dev_select_single_clip_vith_std_pairwise_2way": clip_vith_ret,
                "dev_select": ev,
                "patience_counter": no_imp,
                "trainable_params": count_trainable(stack.head)
                + (count_trainable(stack.ubm) if lora_trainable else 0)
                + sum(p.numel() for p in stack.affine.parameters() if p.requires_grad),
            }
        )
        write_json(out_dir / "history.json", history)
        _log(
            f"{stage} ep{ep}/{max_epochs} train={t_train:.0f}s single_2w={ret:.4f} "
            f"single_native_cos={rec:.4f} clip_vith_2w={clip_vith_ret:.4f} "
            f"best_ret_ep={best_ret_ep} no_imp={no_imp}"
        )
        if no_imp > int(patience):
            _log(f"{stage} early stop after epoch {ep} (patience {patience})")
            break
        if args.smoke:
            break
    return {
        "history": history,
        "best_semantic_retrieval_epoch": best_ret_ep,
        "best_semantic_retrieval_score": best_ret,
        "best_clip_vith_retrieval_score": best_clip_vith if eval_clip_vith else None,
        "n_trainable": len(trainable),
        "lambda_clip": float(lambda_clip),
    }



# ---------------------------------------------------------------------------
# Ridge helper (Phase B) + Stage 7.0 UBM L12 features for verify_512
# ---------------------------------------------------------------------------


def ridge_select_predict(
    x_tr: torch.Tensor, y_tr: torch.Tensor, x_sel: torch.Tensor, y_sel: torch.Tensor, device: torch.device
) -> dict[str, Any]:
    """Ridge with alpha selected on dev_select centered cosine (flattened 2D targets)."""
    design = SVDRidgeDesign.fit(x_tr, device=device)
    preds, _ = fit_predict_svd_ridge_multi_alpha(design, y_tr, design.project_eval(x_sel), alphas=RIDGE_ALPHAS)
    y_mu = y_tr.float().mean(dim=0, keepdim=True).to(device)
    y_sel_c = y_sel.to(device=device, dtype=torch.float32) - y_mu
    best_a, best_s = float(RIDGE_ALPHAS[0]), -1e9
    for a in RIDGE_ALPHAS:
        af = float(a)
        sc = float(F.cosine_similarity(preds[af] - y_mu, y_sel_c, dim=1, eps=1e-8).mean().item())
        if sc > best_s:
            best_s, best_a = sc, af
    return {"alpha": best_a, "score": best_s, "sel_pred": preds[best_a].detach().cpu()}


def ensure_dev_eval_ubm_l12_features(
    *,
    subject: str,
    ubm: nn.Module,
    store: DiskStreamingSubjectEEGStore,
    rows: SubjectRows,
    train_fit_ids_ordered: Sequence[str],
    train_fit_rows_ordered: Sequence[int],
    eval_ids: Sequence[str],
    s70_dir: Path,
    cache_dir: Path,
    k_per_electrode: int,
    device: torch.device,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Load Stage 7.0 compressed L12 features; generate verify_512 EPCA features if missing.

    Ridge fitting uses cached `x_tr`/`x_sel`/`x_cal`. Eval rows for `verify_512_ids` are produced by
    extracting frozen UBM L12 tokens and transforming with ElectrodePreservingPCA fit on this
    subject's train_fit tokens.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    eval_ids = [str(i) for i in eval_ids]
    out_path = cache_dir / f"{subject}_verify512_ubm_l12_k{k_per_electrode}.pt"
    fp = {
        "schema": "stage7_1_verify512_ubm_l12_v1",
        "subject": subject,
        "k_per_electrode": int(k_per_electrode),
        "eval_digest": digest(eval_ids),
        "n_train": len(train_fit_rows_ordered),
        "n_eval": len(eval_ids),
    }

    s70_pack = s705._load_stage70_ubm_features(s70_dir, subject, k_per_electrode=k_per_electrode)
    layer_map = s70_pack["features"]
    feat_l12 = layer_map[12] if 12 in layer_map else layer_map["12"]
    x_tr = feat_l12["x_train"].float()
    x_sel = feat_l12["x_select"].float()
    x_cal = feat_l12["x_calib"].float()

    if out_path.is_file():
        loaded = torch.load(out_path, map_location="cpu", weights_only=False)
        if loaded.get("fingerprint") == fp and "x_eval" in loaded:
            return {
                "x_tr": x_tr,
                "x_sel": x_sel,
                "x_cal": x_cal,
                "x_eval": loaded["x_eval"].float(),
                "eval_ids": list(loaded["eval_ids"]),
                "meta": loaded.get("meta", {}),
                "from_cache": True,
            }

    # Live extraction: train_fit tokens for EPCA + eval first-trial tokens
    eval_rows = [rows.ev_by_id[i][0] for i in eval_ids]
    pos = rows.positions
    was_train = bool(getattr(ubm, "training", False))
    ubm.eval()
    try:
        x_tr_eeg = store.fetch_rows(subject, "train_x", list(train_fit_rows_ordered), dtype=torch.float32)
        x_ev_eeg = store.fetch_rows(subject, "val_multirep_x", eval_rows, dtype=torch.float32)
        x_all = torch.cat([x_tr_eeg, x_ev_eeg], dim=0)
        del x_tr_eeg, x_ev_eeg
        tokens_by_layer, ubm_meta = extract_ubm_intermediate_tokens(
            ubm,
            x_all,
            pos,
            relative_depths=UBM_RELATIVE_DEPTHS,
            batch_size=int(batch_size),
            device=device,
            output_dtype=torch.float16,
            verify_final_layer=True,
        )
        del x_all
        # Prefer exact layer key 12 (0.75 relative depth on 16-block UBM)
        if 12 in tokens_by_layer:
            layer_id = 12
            tok = tokens_by_layer[12]
        else:
            lids = sorted(int(L) for L in tokens_by_layer.keys())
            target = int(round(0.75 * max(lids)))
            layer_id = min(lids, key=lambda L: abs(L - target))
            tok = tokens_by_layer[layer_id]
        n_tr = len(train_fit_rows_ordered)
        tok_tr = tok[:n_tr]
        tok_ev = tok[n_tr:]
        epca = ElectrodePreservingPCA.fit(tok_tr, k_per_electrode=int(k_per_electrode), device=device)
        x_eval = epca.transform(tok_ev).to(dtype=torch.float32).cpu()
        meta = {
            **ubm_meta,
            "epca_layer_id": int(layer_id),
            "epca_token_shape": list(tok_tr.shape),
        }
        del tokens_by_layer, tok, tok_tr, tok_ev
        gc.collect()
    finally:
        if was_train and hasattr(ubm, "train"):
            ubm.train()

    torch.save(
        {"fingerprint": fp, "x_eval": x_eval, "eval_ids": list(eval_ids), "meta": meta},
        out_path,
    )
    return {
        "x_tr": x_tr,
        "x_sel": x_sel,
        "x_cal": x_cal,
        "x_eval": x_eval,
        "eval_ids": list(eval_ids),
        "meta": meta,
        "from_cache": False,
    }


def _filter_feature_rows_by_ids(
    x: torch.Tensor, ids: Sequence[str], keep_ids: Sequence[str]
) -> tuple[torch.Tensor, list[str]]:
    keep = set(str(i) for i in keep_ids)
    mask = [i for i, iid in enumerate(ids) if str(iid) in keep]
    return x[mask], [str(ids[i]) for i in mask]


# ---------------------------------------------------------------------------
# Phase B: L02 appearance decision (opt-in)
# ---------------------------------------------------------------------------


def run_phase_b(
    subj_data: Mapping[str, Mapping[str, Any]], bank: Mapping[str, Any], pilots: Sequence[str], device: torch.device, seed: int
) -> dict[str, Any]:
    """B0 (OOF EEG->L06 -> L12) vs B1 (OOF EEG->[L06, L02] -> L12) on pilot dev_select."""
    rows: dict[str, list[dict[str, float]]] = {"B0": [], "B1": []}
    for subj in pilots:
        sd = subj_data[subj]
        sp = sd["split"]
        tr_ids = list(sp["train_fit_ids"])
        sel_ids = list(sp["dev_select_ids"])
        bi_tr = [bank["id_to_idx"][i] for i in tr_ids]
        bi_sel = [bank["id_to_idx"][i] for i in sel_ids]
        x_tr, x_sel = sd["x_tr"], sd["x_sel"]
        s6 = ridge_select_predict(x_tr, bank["l06_global"][bi_tr], x_sel, bank["l06_global"][bi_sel], device)
        s2 = ridge_select_predict(x_tr, bank["l02_global"][bi_tr], x_sel, bank["l02_global"][bi_sel], device)
        oof6 = cross_fit_oof_ridge(x_tr, bank["l06_global"][bi_tr], tr_ids, alpha=s6["alpha"], n_folds=5, seed=seed, device=device)
        oof2 = cross_fit_oof_ridge(x_tr, bank["l02_global"][bi_tr], tr_ids, alpha=s2["alpha"], n_folds=5, seed=seed, device=device)
        inputs = {
            "B0": (oof6, s6["sel_pred"]),
            "B1": (torch.cat([oof6, oof2], dim=1), torch.cat([s6["sel_pred"], s2["sel_pred"]], dim=1)),
        }
        g_tr, g_sel = bank["l12_global"][bi_tr], bank["l12_global"][bi_sel]
        s_tr = bank["l12_spatial_4x4"][bi_tr].flatten(1)
        s_sel = bank["l12_spatial_4x4"][bi_sel]
        for tag, (in_tr, in_sel) in inputs.items():
            g_fit = ridge_select_predict(in_tr, g_tr, in_sel, g_sel, device)
            s_fit = ridge_select_predict(in_tr, s_tr, in_sel, s_sel.flatten(1), device)
            g_cos = float(F.cosine_similarity(g_fit["sel_pred"] - g_tr.mean(0), g_sel - g_tr.mean(0), dim=1).mean().item())
            s_pred = s_fit["sel_pred"].view(-1, 16, D_MODEL)
            s_pred = s_pred - s_pred.mean(dim=1, keepdim=True)
            s_true = s_sel - s_sel.mean(dim=1, keepdim=True)
            s_cos = float(F.cosine_similarity(s_pred.flatten(1), s_true.flatten(1), dim=1).mean().item())
            rows[tag].append(
                {
                    "subject": subj,
                    "global_native_cos": g_cos,
                    "spatial_4x4_cos": s_cos,
                    "global_alpha": g_fit["alpha"],
                    "spatial_alpha": s_fit["alpha"],
                }
            )
            _log(f"Phase B {tag} {subj}: global_native_cos={g_cos:.4f} spatial_4x4_cos={s_cos:.4f}")

    def _mean(tag: str, k: str) -> float:
        return float(np.mean([r[k] for r in rows[tag]]))

    d_sp = _mean("B1", "spatial_4x4_cos") - _mean("B0", "spatial_4x4_cos")
    d_gl = _mean("B1", "global_native_cos") - _mean("B0", "global_native_cos")
    # Require consistent gains across all pilots
    per_pilot_ok = all(
        (rows["B1"][i]["spatial_4x4_cos"] - rows["B0"][i]["spatial_4x4_cos"]) >= 0.0025
        and (rows["B1"][i]["global_native_cos"] - rows["B0"][i]["global_native_cos"]) >= -0.0025
        for i in range(len(pilots))
    )
    adopt = bool(d_sp >= 0.0025 and d_gl >= -0.0025 and per_pilot_ok)
    _log(f"Phase B decision: adopt_L02_appearance={adopt} (d_spatial={d_sp:+.4f}, d_global={d_gl:+.4f})")
    return {
        "rule": "adopt L02 iff all pilots gain spatial>=+0.0025 and global change>=-0.0025 (dev_select)",
        "B0": {"rows": rows["B0"], "global_native_cos": _mean("B0", "global_native_cos"), "spatial_4x4_cos": _mean("B0", "spatial_4x4_cos")},
        "B1": {"rows": rows["B1"], "global_native_cos": _mean("B1", "global_native_cos"), "spatial_4x4_cos": _mean("B1", "spatial_4x4_cos")},
        "delta_spatial_4x4_cos": d_sp,
        "delta_global_native_cos": d_gl,
        "adopt_L02_appearance": adopt,
        "per_pilot_consistent": per_pilot_ok,
    }


# ---------------------------------------------------------------------------
# Phase D: prediction-aware mapper on mapper_holdout neural reg
# ---------------------------------------------------------------------------


def assign_subjects_round_robin(
    ids: Sequence[str], subjects: Sequence[str], has_rows: Mapping[str, Mapping[str, Any]]
) -> dict[str, str]:
    """Deterministic image -> subject assignment (round-robin; first subject that holds the image)."""
    out: dict[str, str] = {}
    n = len(subjects)
    for k, iid in enumerate(ids):
        for off in range(n):
            s = subjects[(k + off) % n]
            if iid in has_rows[s]:
                out[iid] = s
                break
        else:
            raise RuntimeError(f"Image {iid} has no rows in any training subject")
    return out


def run_phase_d(
    args: argparse.Namespace,
    stack: NeuralStack,
    train_subjects: Sequence[str],
    mapper_holdout_ids: Sequence[str],
    sel_ids: Sequence[str],
    bank: Mapping[str, Any],
    scaler6: TargetStandardScaler,
    device: torch.device,
    out_dir: Path,
) -> tuple[GlobalToSpatialBaseMapper, dict[str, Any]]:
    """Mapper fit on ALL subject×image first-trial neural reg preds (inverse-subject weights)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    holdout = sorted(set(str(i) for i in mapper_holdout_ids))
    sel_sorted = sorted(set(str(i) for i in sel_ids))
    if args.smoke:
        holdout = holdout[: max(8, min(32, len(holdout)))]
        sel_sorted = sel_sorted[: max(8, min(16, len(sel_sorted)))]

    # Train: every (subject, image) pair that has the holdout image
    pred_rows: list[torch.Tensor] = []
    image_ids_tr: list[str] = []
    subject_ids_tr: list[str] = []
    per_subj_coverage: dict[str, int] = {s: 0 for s in train_subjects}
    for iid in holdout:
        for subj in train_subjects:
            trials = stack.rows[subj].train_img_to_trials.get(iid)
            if not trials:
                continue
            reg = stack.predict_rows(subj, "train_x", [int(trials[0])])["reg"]
            pred_rows.append(scaler6.inverse_transform(reg)[0])
            image_ids_tr.append(iid)
            subject_ids_tr.append(subj)
            per_subj_coverage[subj] += 1
    if not pred_rows:
        raise RuntimeError("Phase D: no subject-image observations on mapper_holdout")
    pred_sem_holdout = torch.stack(pred_rows, dim=0)
    bi_tr = [bank["id_to_idx"][i] for i in image_ids_tr]
    y_g_tr = bank["l12_global"][bi_tr]
    y_s_tr = bank["l12_spatial_4x4"][bi_tr]
    sample_weights, weight_report = inverse_subject_image_weights(image_ids_tr)

    # Select: one observation per image (first available train subject, deterministic order)
    pred_sel_rows: list[torch.Tensor] = []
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
        pred_sel_rows.append(scaler6.inverse_transform(out["reg"])[0])
        sel_image_ids.append(iid)
        sel_subjects.append(chosen)
    if not pred_sel_rows:
        raise RuntimeError("Phase D: no select observations available")
    pred_sem_sel = torch.stack(pred_sel_rows, dim=0)
    bi_sel = [bank["id_to_idx"][i] for i in sel_image_ids]

    mapper, meta = GlobalToSpatialBaseMapper.fit_prediction_aware(
        pred_sem_train_oof=pred_sem_holdout,
        train_image_ids=image_ids_tr,
        y_l12_global_train=y_g_tr,
        y_l12_spatial4_train=y_s_tr,
        pred_sem_select=pred_sem_sel,
        y_l12_global_select=bank["l12_global"][bi_sel],
        y_l12_spatial4_select=bank["l12_spatial_4x4"][bi_sel],
        train_position_mean=bank["l12_train_position_mean"],
        alphas=RIDGE_ALPHAS,
        n_oof_folds=5 if not args.smoke else 2,
        seed=int(args.train_seed),
        device=device,
        provenance_note="nested_oof_on_mapper_holdout_neural_reg_all_subject_image",
        sample_weights=sample_weights,
    )
    n_chk = min(8, int(pred_sem_holdout.shape[0]))
    z_chk, g_chk, s_chk = mapper.predict_native_latent(
        pred_sem_holdout[:n_chk], global_scale=1.0, spatial_scale=1.0
    )
    assert_recomposition_parity(g_chk, s_chk, mapper.train_position_mean, z_chk)
    meta["recomposition_parity_ok"] = True
    meta["n_mapper_holdout_images"] = len(holdout)
    meta["n_subject_image_observations"] = len(image_ids_tr)
    meta["n_unique_images"] = int(weight_report["n_unique_images"])
    meta["effective_n"] = float(weight_report["effective_n"])
    meta["per_subject_coverage"] = per_subj_coverage
    meta["select_n_images"] = len(sel_image_ids)
    meta["select_subject_counts"] = {
        s: sum(1 for x in sel_subjects if x == s) for s in train_subjects
    }
    meta["weight_report"] = weight_report
    meta["saved"] = mapper.save(out_dir / "mapper")
    write_json(out_dir / "phase_d_summary.json", meta)
    amp = meta["amplitude_calibration"]
    _log(
        f"Phase D mapper: unique_images={meta['n_unique_images']} "
        f"subj_img_obs={meta['n_subject_image_observations']} "
        f"effective_n={meta['effective_n']:.1f} "
        f"per_subj={per_subj_coverage} "
        f"alpha_g={meta['best_global_alpha']} alpha_s={meta['best_spatial_alpha']} "
        f"dev_global_cos={meta['dev_select_global_cos']:.4f} "
        f"dev_spatial_cos={meta['dev_select_spatial_4x4_cos']:.4f} "
        f"uncapped_g={amp['global_scale_uncapped']:.4f} uncapped_s={amp['spatial_scale_uncapped']:.4f}"
    )
    return mapper, meta


# ---------------------------------------------------------------------------
# Decoding (frozen DiT-DH-XL + frozen Base RAE decoder)
# ---------------------------------------------------------------------------


class BaseDecoder:
    def __init__(
        self,
        rae: RecoveryRAE,
        dit: nn.Module,
        stat: Mapping[str, torch.Tensor],
        rae_already_normalized: bool,
        device: torch.device,
    ) -> None:
        self.rae = rae
        self.dit = dit
        self.stat = stat
        self.rae_norm = bool(rae_already_normalized)
        self.device = device
        self.seconds_by_strength: dict[str, float] = {}
        self.images_by_strength: dict[str, int] = {}

    @torch.inference_mode()
    def decode(
        self,
        z_native: torch.Tensor,
        *,
        strength: float,
        seed: int,
        return_refined: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Native latents `[N, 768, 16, 16]` -> RGB `[N, 3, 256, 256]` in [0, 1] (CPU).

        `refine_latent` seed is `seed + start` so noise is stable per absolute image index
        when cohorts are decoded in a fixed order (paired across ridge/neural).
        Strength 0 bypasses DiT.
        """
        t0 = time.time()
        outs: list[torch.Tensor] = []
        refined: list[torch.Tensor] = []
        for start in range(0, len(z_native), DIT_BATCH):
            z = z_native[start : start + DIT_BATCH].to(self.device, dtype=torch.float32)
            zn = to_dit_normalized_latent(z, self.stat, rae_already_normalized=self.rae_norm)
            if float(strength) > 0.0:
                zn, _ = refine_latent_with_rae_dit(
                    self.dit, zn, strength=float(strength), seed=int(seed) + start, batch_size=DIT_BATCH
                )
            z_back = from_dit_normalized_latent(zn, self.stat, rae_already_normalized=self.rae_norm)
            if return_refined:
                refined.append(z_back.float().cpu())
            outs.append(self.rae.decode_raw(z_back).float().clamp(0.0, 1.0).cpu())
        _cuda_sync(self.device)
        key = f"{float(strength):.2f}"
        self.seconds_by_strength[key] = self.seconds_by_strength.get(key, 0.0) + (time.time() - t0)
        self.images_by_strength[key] = self.images_by_strength.get(key, 0) + int(len(z_native))
        rgb = torch.cat(outs, dim=0)
        if return_refined:
            return rgb, torch.cat(refined, dim=0)
        return rgb


def _cuda_sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def load_gt_rgb_256(image_paths: Mapping[str, str], ids: Sequence[str]) -> torch.Tensor:
    out: list[torch.Tensor] = []
    for start in range(0, len(ids), 32):
        rgb = _load_rgb_batch([Path(image_paths[i]) for i in ids[start : start + 32]]).float()
        out.append(F.interpolate(rgb, size=(256, 256), mode="bicubic", align_corners=False).clamp(0.0, 1.0))
    return torch.cat(out, dim=0)


def neural_components(
    stack: NeuralStack,
    mapper: GlobalToSpatialBaseMapper,
    scaler6: TargetStandardScaler,
    subject: str,
    by_id: Mapping[str, list[int]],
    ids: Sequence[str],
    *,
    mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    reg = stack.predict_by_id(subject, "val_multirep_x", by_id, ids, mode=mode)["reg"]
    return mapper.predict_components(scaler6.inverse_transform(reg))


def neural_latents(
    stack: NeuralStack,
    mapper: GlobalToSpatialBaseMapper,
    scaler6: TargetStandardScaler,
    subject: str,
    by_id: Mapping[str, list[int]],
    ids: Sequence[str],
    *,
    mode: str,
    global_scale: float,
    spatial_scale: float,
) -> torch.Tensor:
    reg = stack.predict_by_id(subject, "val_multirep_x", by_id, ids, mode=mode)["reg"]
    z, _, _ = mapper.predict_native_latent(
        scaler6.inverse_transform(reg), global_scale=global_scale, spatial_scale=spatial_scale
    )
    return z


def _latent_component_cosines(
    z_pred: torch.Tensor,
    z_gt: torch.Tensor,
    train_position_mean: torch.Tensor,
) -> dict[str, float]:
    """Global / spatial-4x4 cosines of predicted vs GT native latents."""
    pos = train_position_mean.to(dtype=torch.float32)
    def _decomp(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tok = z.float().flatten(2).transpose(1, 2)  # [B, 256, D]
        g = tok.mean(dim=1) - pos.mean(dim=0)
        # residual spatial relative to position mean + global
        resid = tok - pos.unsqueeze(0) - g[:, None, :]
        resid = resid - resid.mean(dim=1, keepdim=True)
        # pool to 4x4
        b, _, d = resid.shape
        grid = resid.transpose(1, 2).reshape(b, d, 16, 16)
        s4 = F.adaptive_avg_pool2d(grid, 4).flatten(2).transpose(1, 2)  # [B, 16, D]
        s4 = s4 - s4.mean(dim=1, keepdim=True)
        return g, s4

    g_p, s_p = _decomp(z_pred)
    g_t, s_t = _decomp(z_gt)
    return {
        "global_cosine": float(F.cosine_similarity(g_p, g_t, dim=1, eps=1e-8).mean().item()),
        "spatial_4x4_cosine": float(F.cosine_similarity(s_p.flatten(1), s_t.flatten(1), dim=1, eps=1e-8).mean().item()),
    }


def _phase_e_rank_key(
    macro_c2w: float,
    macro_px: float,
    g_frac: float,
    s_frac: float,
    strength: float | None = None,
) -> tuple[float, ...]:
    """Higher is better: ConvNeXt 2-way, pixel residual r, then lower |g|+|s| (and lower strength)."""
    base = (float(macro_c2w), float(macro_px), -(abs(float(g_frac)) + abs(float(s_frac))))
    if strength is None:
        return base
    return base + (-float(strength),)


def run_phase_e(
    args: argparse.Namespace,
    stack: NeuralStack,
    decoder: BaseDecoder,
    mapper: GlobalToSpatialBaseMapper,
    scaler6: TargetStandardScaler,
    image_paths: Mapping[str, str],
    mu_rgb: torch.Tensor,
    cn_eval: ConvNeXtEvaluator,
    sel_cohort: Sequence[str],
    g_uncapped: float,
    s_uncapped: float,
    pilots: Sequence[str],
    out_dir: Path,
) -> dict[str, Any]:
    """Refined Phase E: top-3 gains @0.10 → strength grid → top-2 configs → multi-seed confirm."""
    gt = load_gt_rgb_256(image_paths, sel_cohort)
    gt_cn = cn_eval.encode_rgb_tensors(gt)
    seeds = [int(s) for s in args.seeds]
    if args.smoke:
        seeds = seeds[:1]

    # Cache neural (g, s4) once per pilot
    cached_gs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for s in pilots:
        cached_gs[s] = neural_components(
            stack, mapper, scaler6, s, stack.rows[s].sel_by_id, sel_cohort, mode="first"
        )

    # Cache s=0 decode per (pilot, g_scale, s_scale) — deterministic across seeds
    s0_cache: dict[tuple[str, float, float], tuple[dict[str, float], dict[str, np.ndarray]]] = {}

    def _decode_score_subject(
        subj: str,
        global_scale: float,
        spatial_scale: float,
        strength: float,
        seed: int,
    ) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        g, s4 = cached_gs[subj]
        z = reconstruct_native_base_latent(
            g, s4, mapper.train_position_mean, global_scale=global_scale, spatial_scale=spatial_scale
        )
        if float(strength) == 0.0:
            key = (subj, float(global_scale), float(spatial_scale))
            if key not in s0_cache:
                dec = decoder.decode(z, strength=0.0, seed=seed)
                summ, per, _ = score_decoded_images_stage71(dec, gt, mu_rgb, gt_cn, list(sel_cohort), cn_eval)
                s0_cache[key] = ({k: float(v) for k, v in summ.items()}, per)
                del dec
            return s0_cache[key]
        dec = decoder.decode(z, strength=strength, seed=seed)
        summ, per, _ = score_decoded_images_stage71(dec, gt, mu_rgb, gt_cn, list(sel_cohort), cn_eval)
        out = ({k: float(v) for k, v in summ.items()}, per)
        del dec
        return out

    def _pilot_macro(
        global_scale: float,
        spatial_scale: float,
        strength: float,
        *,
        seed: int | None = None,
        multi_seed: bool = False,
    ) -> dict[str, Any]:
        use_seeds = seeds if multi_seed else [int(seed if seed is not None else seeds[0])]
        per_subject: dict[str, dict[str, float]] = {}
        for s in pilots:
            per_seed_summ: list[dict[str, float]] = []
            per_seed_arr: list[dict[str, np.ndarray]] = []
            for sd in use_seeds:
                summ, per = _decode_score_subject(s, global_scale, spatial_scale, strength, sd)
                per_seed_summ.append(summ)
                per_seed_arr.append(per)
            if multi_seed and len(per_seed_arr) > 1:
                agg = aggregate_multiseed_per_stimulus(per_seed_arr)
                per_subject[s] = {k: float(np.mean(v)) for k, v in agg.items()}
            else:
                per_subject[s] = per_seed_summ[0]
        macro_c2w = float(np.mean([v["convnext_2way"] for v in per_subject.values()]))
        macro_px = float(np.mean([v["pixel_residual_pearson_r"] for v in per_subject.values()]))
        return {
            "per_subject": per_subject,
            "macro_convnext_2way": macro_c2w,
            "macro_pixel_residual_pearson_r": macro_px,
        }

    # 1) Sweep all 9 independent gain combos at s=0.10; (6,6) diagnostic only
    frac_grid: dict[str, Any] = {}
    for gf in STAGE7_1_SCALE_MULTIPLIERS:
        for sf in STAGE7_1_SCALE_MULTIPLIERS:
            key = f"g{gf:.2f}_s{sf:.2f}"
            frac_grid[key] = {
                **_pilot_macro(g_uncapped * gf, s_uncapped * sf, SELECTION_STRENGTH),
                "g_frac": float(gf),
                "s_frac": float(sf),
            }
            _log(f"Phase E {key} @ s={SELECTION_STRENGTH}: c2w={frac_grid[key]['macro_convnext_2way']:.4f}")
    frac_grid["g6.00_s6.00_diagnostic"] = {
        **_pilot_macro(6.0, 6.0, SELECTION_STRENGTH),
        "g_frac": 6.0,
        "s_frac": 6.0,
        "diagnostic_only": True,
    }

    eligible_frac = [k for k in frac_grid if "diagnostic" not in k]
    top3_frac = sorted(
        eligible_frac,
        key=lambda k: _phase_e_rank_key(
            frac_grid[k]["macro_convnext_2way"],
            frac_grid[k]["macro_pixel_residual_pearson_r"],
            frac_grid[k]["g_frac"],
            frac_grid[k]["s_frac"],
        ),
        reverse=True,
    )[:3]
    _log(f"Phase E top-3 gain combos: {top3_frac}")

    # 2) Evaluate top-3 at strengths {0, 0.05, 0.10, 0.20}
    config_grid: dict[str, Any] = {}
    for fk in top3_frac:
        gf = float(frac_grid[fk]["g_frac"])
        sf = float(frac_grid[fk]["s_frac"])
        for st in STAGE7_1_STRENGTHS:
            ck = f"{fk}_str{st:.2f}"
            config_grid[ck] = {
                **_pilot_macro(g_uncapped * gf, s_uncapped * sf, float(st)),
                "g_frac": gf,
                "s_frac": sf,
                "strength": float(st),
                "frac_key": fk,
            }
            _log(
                f"Phase E {ck}: c2w={config_grid[ck]['macro_convnext_2way']:.4f} "
                f"px={config_grid[ck]['macro_pixel_residual_pearson_r']:.4f}"
            )

    top2_cfg = sorted(
        config_grid.keys(),
        key=lambda k: _phase_e_rank_key(
            config_grid[k]["macro_convnext_2way"],
            config_grid[k]["macro_pixel_residual_pearson_r"],
            config_grid[k]["g_frac"],
            config_grid[k]["s_frac"],
            config_grid[k]["strength"],
        ),
        reverse=True,
    )[:2]
    _log(f"Phase E top-2 configs for multi-seed confirm: {top2_cfg}")

    # 3) Confirm best 2 with paired seeds; average seeds per stimulus then macro
    confirm: dict[str, Any] = {}
    for ck in top2_cfg:
        cfg = config_grid[ck]
        confirm[ck] = {
            **_pilot_macro(
                g_uncapped * cfg["g_frac"],
                s_uncapped * cfg["s_frac"],
                float(cfg["strength"]),
                multi_seed=True,
            ),
            "g_frac": cfg["g_frac"],
            "s_frac": cfg["s_frac"],
            "strength": cfg["strength"],
            "frac_key": cfg["frac_key"],
        }
        _log(
            f"Phase E confirm {ck}: c2w={confirm[ck]['macro_convnext_2way']:.4f} "
            f"(n_seeds={len(seeds)})"
        )

    winner_key = max(
        confirm.keys(),
        key=lambda k: _phase_e_rank_key(
            confirm[k]["macro_convnext_2way"],
            confirm[k]["macro_pixel_residual_pearson_r"],
            confirm[k]["g_frac"],
            confirm[k]["s_frac"],
            confirm[k]["strength"],
        ),
    )
    win = confirm[winner_key]
    chosen_gf = float(win["g_frac"])
    chosen_sf = float(win["s_frac"])
    chosen_s = float(win["strength"])
    g_lock = g_uncapped * chosen_gf
    s_lock = s_uncapped * chosen_sf
    diagnostic_strength = float(DIAGNOSTIC_STRENGTH) if float(chosen_s) == 0.0 else None

    result = {
        "pilot_subjects": list(pilots),
        "selection_images": len(sel_cohort),
        "selection_split": "dev_select",
        "selection_rule": (
            "top-3 of 9 g_frac×s_frac at strength=0.10 by macro ConvNeXt 2-way "
            "(tie pixel residual r, then lower |g|+|s|); those 3 × strengths; "
            "top-2 configs confirmed on multi-seed (avg per stimulus then macro); "
            "winner tiebreak lower strength; (6,6) diagnostic only"
        ),
        "diagnostic_only": True,
        "frac_grid": frac_grid,
        "top3_frac_keys": top3_frac,
        "config_grid": config_grid,
        "top2_config_keys": top2_cfg,
        "multi_seed_confirm": confirm,
        "winner_config_key": winner_key,
        "chosen_g_frac": float(chosen_gf),
        "chosen_s_frac": float(chosen_sf),
        "chosen_global_scale": float(g_lock),
        "chosen_spatial_scale": float(s_lock),
        "chosen_strength": float(chosen_s),
        "diagnostic_strength": diagnostic_strength,
        "uncapped_global_scale": float(g_uncapped),
        "uncapped_spatial_scale": float(s_uncapped),
        "n_confirm_seeds": len(seeds),
        "locked": True,
    }
    write_json(out_dir / "phase_e_selection.json", result)
    return result


def run_mapper_diagnostics(
    *,
    args: argparse.Namespace,
    stack: NeuralStack,
    decoder: BaseDecoder,
    mapper: GlobalToSpatialBaseMapper,
    scaler6: TargetStandardScaler,
    bank: Mapping[str, Any],
    image_paths: Mapping[str, str],
    mu_rgb: torch.Tensor,
    cn_eval: ConvNeXtEvaluator,
    cal_ids: Sequence[str],
    g_scale: float,
    s_scale: float,
    locked_strength: float,
    out_dir: Path,
) -> dict[str, Any]:
    """Diagnostic-only mapper conditions on 128 cal images (do not select from these)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cal_sorted = sorted(set(str(i) for i in cal_ids))
    n_diag = min(128, len(cal_sorted))
    if n_diag < 1:
        raise ValueError("cal_ids empty for mapper diagnostics")
    rng = np.random.default_rng(int(args.split_seed))
    pick = sorted(rng.choice(len(cal_sorted), size=n_diag, replace=False).tolist())
    diag_ids = [cal_sorted[i] for i in pick]
    if args.smoke:
        diag_ids = diag_ids[: min(8, len(diag_ids))]

    pilot = "sub-01" if "sub-01" in stack.rows and all(
        i in stack.rows["sub-01"].cal_by_id for i in diag_ids
    ) else None
    if pilot is None:
        for s in STAGE7_1_PILOT_SUBJECTS:
            if s in stack.rows and all(i in stack.rows[s].cal_by_id for i in diag_ids):
                pilot = s
                break
    if pilot is None:
        for s in stack.rows:
            if all(i in stack.rows[s].cal_by_id for i in diag_ids):
                pilot = s
                break
    if pilot is None:
        raise RuntimeError("No subject covers all diagnostic cal images")

    bi = [bank["id_to_idx"][i] for i in diag_ids]
    gt = load_gt_rgb_256(image_paths, diag_ids)
    gt_cn = cn_eval.encode_rgb_tensors(gt)
    pos = bank["l12_train_position_mean"]

    # Prefer native bank cohort when available; else recompose from L12 decomp
    native_idx = bank.get("native_cohort_id_to_idx", {})
    if all(i in native_idx for i in diag_ids) and "native_16x16" in bank:
        z_exact = bank["native_16x16"][[native_idx[i] for i in diag_ids]].float()
    else:
        z_exact = reconstruct_native_base_latent(
            bank["l12_global"][bi],
            bank["l12_spatial_4x4"][bi],
            pos,
            global_scale=1.0,
            spatial_scale=1.0,
        )

    z_gt_recomp = reconstruct_native_base_latent(
        bank["l12_global"][bi],
        bank["l12_spatial_4x4"][bi],
        pos,
        global_scale=1.0,
        spatial_scale=1.0,
    )
    # GT L06 through fitted mapper
    z_gt_l06, _, _ = mapper.predict_native_latent(
        bank["l06_global"][bi], global_scale=float(g_scale), spatial_scale=float(s_scale)
    )
    # Neural L06 through same mapper
    z_neural = neural_latents(
        stack, mapper, scaler6, pilot, stack.rows[pilot].cal_by_id, diag_ids,
        mode="first", global_scale=float(g_scale), spatial_scale=float(s_scale),
    )

    conditions = {
        "a_exact_native_bank": z_exact,
        "b_gt_global_gt_residual_recomp": z_gt_recomp,
        "c_gt_l06_through_mapper": z_gt_l06,
        "d_neural_l06_through_mapper": z_neural,
    }
    strengths = sorted({0.0, float(locked_strength)})
    seed0 = int(args.seeds[0])
    results: dict[str, Any] = {
        "diagnostic_only": True,
        "n_images": len(diag_ids),
        "image_ids_digest": digest(diag_ids),
        "pilot_subject": pilot,
        "g_scale": float(g_scale),
        "s_scale": float(s_scale),
        "locked_strength": float(locked_strength),
        "note": "Do not select hyperparameters from these diagnostics",
        "conditions": {},
    }
    grid_cols: list[tuple[str, torch.Tensor]] = []
    for cname, z in conditions.items():
        cond_out: dict[str, Any] = {}
        for st in strengths:
            sk = f"strength_{st:.2f}"
            dec = decoder.decode(z, strength=float(st), seed=seed0)
            summ, _, _ = score_decoded_images_stage71(dec, gt, mu_rgb, gt_cn, diag_ids, cn_eval)
            lat_cos = _latent_component_cosines(z, z_exact, pos)
            cond_out[sk] = {
                **{k: float(v) for k, v in summ.items()},
                **lat_cos,
            }
            if float(st) == 0.0 or abs(float(st) - float(locked_strength)) < 1e-9:
                grid_cols.append((f"{cname}_{sk}", dec))
            _log(
                f"Mapper diag {cname} @{st:.2f}: c2w={summ['convnext_2way']:.4f} "
                f"px_res={summ['pixel_residual_pearson_r']:.4f} "
                f"g_cos={lat_cos['global_cosine']:.4f}"
            )
        results["conditions"][cname] = cond_out

    # Visual grid (gt + key conditions at s=0)
    grid_dir = out_dir
    try:
        cols = [("oracle_exact", grid_cols[0][1])] if grid_cols else []
        for name, rgb in grid_cols[1:5]:
            cols.append((name[:40], rgb))
        if cols:
            s705._render_diffusion_grid(
                gt,
                diag_ids,
                cols,
                grid_dir / "phase_d_mapper_diagnostics_grid.png",
                grid_dir / "phase_d_mapper_diagnostics_grid_preview.jpg",
                n_rows=min(GRID_ROWS, len(diag_ids)),
            )
            results["grid_png"] = str(grid_dir / "phase_d_mapper_diagnostics_grid.png")
    except Exception as exc:  # noqa: BLE001
        results["grid_error"] = str(exc)
        _log(f"Mapper diagnostics grid skipped: {exc}")

    write_json(out_dir / "phase_d_mapper_diagnostics.json", results)
    return results


def benchmark_decode_throughput(
    decoder: BaseDecoder,
    *,
    out_path: Path,
    n_dummy: int = 8,
    strength: float = 0.10,
    batch_sizes: Sequence[int] = (1, 4, 8, 16),
    seed: int = 0,
    n_subjects_est: int = 9,
    n_regimes_est: int = 6,
    n_seeds_est: int = 3,
    n_images_est: int = 512,
) -> dict[str, Any]:
    """Benchmark DiT+RAE decode throughput; estimate Phase F wall time."""
    dummy = torch.randn(int(n_dummy), D_MODEL, 16, 16, dtype=torch.float32)
    rows: list[dict[str, Any]] = []
    best_ips = 0.0
    for bs in batch_sizes:
        # Temporarily decode in chunks of bs by slicing
        t0 = time.time()
        n_done = 0
        for start in range(0, int(n_dummy), int(bs)):
            chunk = dummy[start : start + int(bs)]
            _ = decoder.decode(chunk, strength=float(strength), seed=int(seed) + start)
            n_done += int(chunk.shape[0])
        _cuda_sync(decoder.device)
        elapsed = max(1e-6, time.time() - t0)
        ips = float(n_done) / elapsed
        best_ips = max(best_ips, ips)
        rows.append(
            {
                "batch_size": int(bs),
                "n_images": int(n_done),
                "seconds": round(elapsed, 4),
                "imgs_per_sec": round(ips, 4),
            }
        )
        _log(f"throughput bench bs={bs}: {ips:.2f} img/s")
    total_decodes = int(n_subjects_est) * int(n_regimes_est) * int(n_seeds_est) * int(n_images_est)
    est_sec = float(total_decodes) / max(best_ips, 1e-6)
    payload = {
        "strength": float(strength),
        "n_dummy": int(n_dummy),
        "batch_sizes": list(rows),
        "best_imgs_per_sec": round(best_ips, 4),
        "phase_f_estimate": {
            "subjects": int(n_subjects_est),
            "regimes": int(n_regimes_est),
            "seeds": int(n_seeds_est),
            "images": int(n_images_est),
            "total_decodes": total_decodes,
            "estimated_seconds": round(est_sec, 1),
            "estimated_hours": round(est_sec / 3600.0, 2),
            "note": "subjects*regimes*seeds*512 / best_imgs_per_sec (upper bound; s=0 reuse reduces cost)",
        },
    }
    write_json(out_path, payload)
    return payload


# ---------------------------------------------------------------------------
# Ridge baseline (Stage 7.05 regime 7b)
# ---------------------------------------------------------------------------


def ridge_regime7b_for_subject(
    *,
    sd: Mapping[str, Any],
    bank: Mapping[str, Any],
    readout_train_ids: Sequence[str],
    eval_ids: Sequence[str],
    x_eval: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    """Fit regime 7b on readout_train_ids; predict unscaled components on eval_ids order."""
    sp = sd["split"]
    tr_ids_all = list(sp["train_fit_ids"])
    sel_ids_all = list(sp["dev_select_ids"])
    x_tr_all, x_sel_all = sd["x_tr"], sd["x_sel"]
    bi = bank["id_to_idx"]
    # Intersect with bank coverage (smoke banks are a reduced subset of canonical IDs).
    x_tr, tr_ids = _filter_feature_rows_by_ids(
        x_tr_all, tr_ids_all, [i for i in readout_train_ids if i in bi]
    )
    x_sel, sel_ids = _filter_feature_rows_by_ids(
        x_sel_all, sel_ids_all, [i for i in sel_ids_all if i in bi]
    )
    if not tr_ids:
        raise RuntimeError("ridge_regime7b: no readout_train_ids present in Base bank")
    if not sel_ids:
        raise RuntimeError("ridge_regime7b: no dev_select_ids present in Base bank")
    g_tr = bank["l12_global"][[bi[i] for i in tr_ids]]
    s_tr = bank["l12_spatial_4x4"][[bi[i] for i in tr_ids]]
    g_sel = bank["l12_global"][[bi[i] for i in sel_ids]]
    s_sel = bank["l12_spatial_4x4"][[bi[i] for i in sel_ids]]
    res = fit_regime7b_eeg_to_native_base(
        y_global_train=g_tr,
        y_spatial4_train=s_tr,
        y_global_select=g_sel,
        y_spatial4_select=s_sel,
        train_image_ids=tr_ids,
        x_tr=x_tr,
        x_sel=x_sel,
        x_eval=x_eval,
        alphas=RIDGE_ALPHAS,
        n_oof_folds=5,
        seed=33,
        device=device,
        scale_cap=6.0,
    )
    return res


def ridge_baseline_latents(
    ridge_res: Mapping[str, Any],
    bank: Mapping[str, Any],
    *,
    global_scale: float | None = None,
    spatial_scale: float | None = None,
) -> torch.Tensor:
    g_scale = float(ridge_res["global_scale"] if global_scale is None else global_scale)
    s_scale = float(ridge_res["spatial_scale"] if spatial_scale is None else spatial_scale)
    return reconstruct_native_base_latent(
        ridge_res["global_eval"],
        ridge_res["spatial4_eval"],
        bank["l12_train_position_mean"],
        global_scale=g_scale,
        spatial_scale=s_scale,
    )


# ---------------------------------------------------------------------------
# Phase F: final evaluation on verify_512
# ---------------------------------------------------------------------------


def _phase_f_unit_digest(
    *,
    subject: str,
    regime: str,
    seed: int,
    cohort_digest: str,
    g_scale: float,
    s_scale: float,
    strength: float,
) -> str:
    return config_digest(
        {
            "schema": "stage7_1_phase_f_unit_v1",
            "subject": subject,
            "regime": regime,
            "seed": int(seed),
            "cohort": cohort_digest,
            "g": float(g_scale),
            "s": float(s_scale),
            "strength": float(strength),
        }
    )


def run_phase_f(
    args: argparse.Namespace,
    stack: NeuralStack,
    decoder: BaseDecoder,
    mapper: GlobalToSpatialBaseMapper,
    scaler6: TargetStandardScaler,
    bank: Mapping[str, Any],
    ridge_by_subj: Mapping[str, Mapping[str, Any]],
    image_paths: Mapping[str, str],
    mu_rgb: torch.Tensor,
    cn_eval: ConvNeXtEvaluator,
    verify_512_ids: Sequence[str],
    cohort_12_ids: Sequence[str],
    random_cohort_12_ids: Sequence[str],
    ev_ids: Sequence[str],
    vh_ids: Sequence[str],
    g_scale: float,
    s_scale: float,
    strength: float,
    diagnostic_strength: float | None,
    out_dir: Path,
) -> dict[str, Any]:
    """Decode cohort = ordered verify_512_ids; corrected CI signs; grids; per-image export."""
    seeds = [int(s) for s in args.seeds]
    cohort = list(verify_512_ids)
    if args.smoke:
        cohort = cohort[:16]
        seeds = seeds[:1]

    units_dir = out_dir / "phase_f_units"
    units_dir.mkdir(parents=True, exist_ok=True)
    cohort_dig = digest(list(cohort))

    gt = load_gt_rgb_256(image_paths, cohort)
    gt_cn = cn_eval.encode_rgb_tensors(gt)
    bi_native = bank["native_cohort_id_to_idx"]
    missing_nat = [i for i in cohort if i not in bi_native]
    if missing_nat:
        raise RuntimeError(f"{len(missing_nat)} verify_512 ids missing from native bank cohort")
    oracle_z = bank["native_16x16"][[bi_native[i] for i in cohort]].float()
    oracle_dec = decoder.decode(oracle_z, strength=0.0, seed=seeds[0])
    oracle_summ, oracle_per, _ = score_decoded_images_stage71(oracle_dec, gt, mu_rgb, gt_cn, list(cohort), cn_eval)
    _log(f"Oracle exact Base RAE (no DiT): ConvNeXt 2-way={oracle_summ['convnext_2way']:.4f}")

    train_subjects = [s for s in stack.rows if stack.rows[s].is_train]
    transfer_subjects = [s for s in stack.rows if not stack.rows[s].is_train]
    grid_subject = train_subjects[0]
    regimes: dict[str, dict[str, Any]] = {}
    per_image_export: dict[str, Any] = {"image_ids": list(cohort), "subjects": {}}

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

    def _score_chunked(dec: torch.Tensor) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        s_, p_, _ = score_decoded_images_stage71(dec, gt, mu_rgb, gt_cn, list(cohort), cn_eval)
        return s_, p_

    def _load_or_run_unit(
        subject: str,
        regime: str,
        seed: int,
        *,
        strength_u: float,
        run_fn,
    ) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        dig = _phase_f_unit_digest(
            subject=subject,
            regime=regime,
            seed=seed,
            cohort_digest=cohort_dig,
            g_scale=g_scale,
            s_scale=s_scale,
            strength=strength_u,
        )
        unit_path = units_dir / f"{subject}_{regime}_{seed}.json"
        cached = load_digest_checkpoint(unit_path, dig)
        if cached is not None and "summary" in cached and "per_image" in cached:
            per = {k: np.asarray(v, dtype=np.float64) for k, v in cached["per_image"].items()}
            return dict(cached["summary"]), per
        summ, per = run_fn()
        payload = {
            "summary": {k: float(v) for k, v in summ.items()},
            "per_image": {k: np.asarray(v, dtype=np.float64).tolist() for k, v in per.items()},
        }
        save_digest_checkpoint(unit_path, dig, payload)
        return summ, per

    grid_rgb: dict[str, torch.Tensor] = {"gt": gt, "oracle": oracle_dec}

    for subj in list(stack.rows.keys()):
        rows = stack.rows[subj]
        # Coverage: verify_512 must exist in ev_by_id
        missing = [i for i in cohort if i not in rows.ev_by_id]
        if missing:
            if subj in transfer_subjects:
                _log(f"F skip decode for {subj}: {len(missing)} verify_512 missing")
                continue
            raise RuntimeError(f"{subj}: {len(missing)} verify_512 images missing from ev_by_id")

        for mode in ("first", "avg"):
            tag = f"neural_{mode}"
            z = neural_latents(
                stack, mapper, scaler6, subj, rows.ev_by_id, cohort, mode=mode,
                global_scale=g_scale, spatial_scale=s_scale,
            )
            # Pre-diffusion latent cosines vs GT native
            pre_cos = _latent_component_cosines(z, oracle_z, bank["l12_train_position_mean"])

            # s=0 is deterministic — decode once and reuse across seeds
            def _run_s0(_z=z, _subj=subj, _tag=tag):
                dec0 = decoder.decode(_z, strength=0.0, seed=seeds[0])
                s0, p0 = _score_chunked(dec0)
                if _subj == grid_subject:
                    grid_rgb[f"{_tag}_s0"] = dec0
                return s0, p0

            s0, p0 = _load_or_run_unit(subj, f"{tag}_s0", seeds[0], strength_u=0.0, run_fn=_run_s0)
            _record(f"{tag}_s0", subj, [(s0, p0)])

            lock_runs, shuf_runs = [], []
            post_cos_locked: list[dict[str, float]] = []
            for sd_ in seeds:
                def _run_lock(_z=z, _sd=sd_, _subj=subj, _tag=tag):
                    dec, z_ref = decoder.decode(_z, strength=strength, seed=_sd, return_refined=True)
                    scored = _score_chunked(dec)
                    post = _latent_component_cosines(z_ref, oracle_z, bank["l12_train_position_mean"])
                    if _subj == grid_subject and _sd == seeds[0]:
                        grid_rgb[f"{_tag}_locked"] = dec
                    return scored[0], scored[1], post

                dig_lock = _phase_f_unit_digest(
                    subject=subj, regime=f"{tag}_locked", seed=sd_,
                    cohort_digest=cohort_dig, g_scale=g_scale, s_scale=s_scale, strength=strength,
                )
                unit_lock = units_dir / f"{subj}_{tag}_locked_{sd_}.json"
                cached_lock = load_digest_checkpoint(unit_lock, dig_lock)
                if cached_lock is not None and "summary" in cached_lock:
                    lock_runs.append(
                        (
                            dict(cached_lock["summary"]),
                            {k: np.asarray(v, dtype=np.float64) for k, v in cached_lock["per_image"].items()},
                        )
                    )
                    post_cos_locked.append(dict(cached_lock.get("post_diffusion_cosines", {})))
                else:
                    summ_l, per_l, post = _run_lock()
                    lock_runs.append((summ_l, per_l))
                    post_cos_locked.append(post)
                    save_digest_checkpoint(
                        unit_lock,
                        dig_lock,
                        {
                            "summary": {k: float(v) for k, v in summ_l.items()},
                            "per_image": {
                                k: np.asarray(v, dtype=np.float64).tolist() for k, v in per_l.items()
                            },
                            "post_diffusion_cosines": post,
                        },
                    )

                def _run_shuf(_z=z, _sd=sd_, _subj=subj, _tag=tag):
                    perm = derange_by_image_id(list(cohort), seed=_sd)
                    dec_sh = decoder.decode(_z[perm], strength=strength, seed=_sd)
                    scored = _score_chunked(dec_sh)
                    if _subj == grid_subject and _sd == seeds[0]:
                        grid_rgb[f"{_tag}_shuffled"] = dec_sh
                    return scored

                shuf_runs.append(
                    _load_or_run_unit(
                        subj, f"{tag}_shuffled", sd_, strength_u=strength, run_fn=_run_shuf
                    )
                )

            lock_mean = _record(f"{tag}_locked", subj, lock_runs)
            shuf_mean = _record(f"{tag}_shuffled", subj, shuf_runs)
            regimes[f"{tag}_locked"][subj]["pre_diffusion_cosines"] = pre_cos
            if post_cos_locked and post_cos_locked[0]:
                regimes[f"{tag}_locked"][subj]["post_diffusion_cosines"] = {
                    k: float(np.mean([d[k] for d in post_cos_locked if k in d]))
                    for k in post_cos_locked[0]
                }
            _log(
                f"F {subj} {tag}: s0 c2w={s0['convnext_2way']:.4f} locked c2w={lock_mean['convnext_2way']:.4f} "
                f"shuffled c2w={shuf_mean['convnext_2way']:.4f}"
            )

            if diagnostic_strength is not None and mode == "first":
                diag_runs = []
                for sd_ in seeds:
                    def _run_diag(_z=z, _sd=sd_):
                        dec = decoder.decode(_z, strength=float(diagnostic_strength), seed=_sd)
                        return _score_chunked(dec)

                    diag_runs.append(
                        _load_or_run_unit(
                            subj,
                            f"{tag}_diagnostic_{float(diagnostic_strength):.2f}",
                            sd_,
                            strength_u=float(diagnostic_strength),
                            run_fn=_run_diag,
                        )
                    )
                _record(f"{tag}_diagnostic_{diagnostic_strength:.2f}", subj, diag_runs)

            del z

        if subj in ridge_by_subj:
            z_r = ridge_baseline_latents(ridge_by_subj[subj], bank)
            if args.smoke:
                z_r = z_r[: len(cohort)]
            ridge_runs = []
            for sd_ in seeds:
                def _run_ridge(_zr=z_r, _sd=sd_, _subj=subj):
                    dec = decoder.decode(_zr, strength=strength, seed=_sd)
                    scored = _score_chunked(dec)
                    if _subj == grid_subject and _sd == seeds[0]:
                        grid_rgb["ridge_locked"] = dec
                    return scored

                ridge_runs.append(
                    _load_or_run_unit(subj, "ridge_single_locked", sd_, strength_u=strength, run_fn=_run_ridge)
                )
            _record("ridge_single_locked", subj, ridge_runs)

        # Semantic: first + avg on verify subset; full 2977 gallery; val_holdout; sub-10 separate
        gal = list(ev_ids)
        if args.smoke:
            # Keep verify cohort inside the gallery; smoke truncates the rest of ev_ids.
            gal = sorted(set(gal[:64]) | set(cohort))
        # Queries must be members of the gallery for true-index lookup.
        gal = [i for i in gal if i in bank["id_to_idx"]]
        sem_payload: dict[str, Any] = {}
        for mode, key in (("first", "single"), ("avg", "averaged")):
            # Score on verify_512 ids with full gallery
            present = [i for i in cohort if i in rows.ev_by_id and i in bank["id_to_idx"]]
            if present:
                gal_q = sorted(set(gal) | set(present))
                sem_payload[f"verify512_{key}"] = semantic_metrics(
                    stack, subj, "val_multirep_x", rows.ev_by_id, present,
                    mode=mode, bank=bank, scaler6=scaler6, gallery_ids=gal_q,
                )
            present_ev = [i for i in gal if i in rows.ev_by_id]
            if present_ev and not args.smoke:
                # Stream full gallery semantic in chunks of ids is handled inside predict_by_id
                sem_payload[f"dev_eval_{key}"] = semantic_metrics(
                    stack, subj, "val_multirep_x", rows.ev_by_id, present_ev,
                    mode=mode, bank=bank, scaler6=scaler6, gallery_ids=gal,
                )
        vh_present = [i for i in vh_ids if i in rows.vh_by_id and i in bank["id_to_idx"]]
        if args.smoke:
            vh_present = vh_present[:32]
        if vh_present:
            sem_payload["val_holdout_single"] = semantic_metrics(
                stack, subj, "val_holdout_x", rows.vh_by_id, vh_present,
                mode="first", bank=bank, scaler6=scaler6, gallery_ids=vh_present,
            )
        regimes.setdefault("semantic", {})[subj] = sem_payload
        if "verify512_single" in sem_payload:
            _log(
                f"F {subj} semantic verify512 single 2w="
                f"{sem_payload['verify512_single']['std_pairwise_2way']:.4f}"
            )

        # Per-image export (regimes with per_image arrays)
        subj_export: dict[str, Any] = {}
        for reg_name, subj_map in regimes.items():
            if reg_name == "semantic" or subj not in subj_map:
                continue
            pi = subj_map[subj].get("per_image")
            if pi is None:
                continue
            subj_export[reg_name] = {k: np.asarray(v, dtype=np.float32) for k, v in pi.items()}
        per_image_export["subjects"][subj] = subj_export

    def _macro(regime: str, subs: Sequence[str]) -> dict[str, float]:
        use = [s for s in subs if s in regimes.get(regime, {})]
        if not use:
            return {}
        return {
            k: float(np.mean([regimes[regime][s]["summary"][k] for s in use]))
            for k in regimes[regime][use[0]]["summary"]
        }

    summary: dict[str, Any] = {}
    for regime in [r for r in regimes if r != "semantic"]:
        summary[regime] = {
            "train_macro": _macro(regime, train_subjects),
            "transfer": {s: regimes[regime][s]["summary"] for s in transfer_subjects if s in regimes[regime]},
            "per_subject": {s: regimes[regime][s]["summary"] for s in regimes[regime]},
        }

    def _paired(a: str, b: str) -> dict[str, Any]:
        subs = [s for s in train_subjects if s in regimes.get(a, {}) and s in regimes.get(b, {})]
        if not subs:
            return {"a": a, "b": b, "n_subjects": 0, "ci": {}}
        ci = compute_multisubject_paired_cis(
            subs,
            {s: regimes[a][s]["per_image"] for s in subs},
            {s: regimes[b][s]["per_image"] for s in subs},
            CI_METRICS,
            n_draws=2000 if not args.smoke else 50,
            seed=int(args.split_seed),
        )
        return {"a": a, "b": b, "delta": f"{a} - {b}", "n_subjects": len(subs), "ci": ci}

    # CORRECTED signs: neural_locked - ridge, neural_locked - s0, neural_locked - shuffled
    comparisons = [
        _paired("neural_first_locked", "ridge_single_locked"),
        _paired("neural_first_locked", "neural_first_s0"),
        _paired("neural_first_locked", "neural_first_shuffled"),
        _paired("neural_avg_locked", "neural_avg_s0"),
        _paired("neural_avg_locked", "neural_avg_shuffled"),
    ]

    # Grids: fixed cohort_12 + random_cohort_12
    grid_dir = out_dir / "grids"
    grid_dir.mkdir(parents=True, exist_ok=True)

    def _index_subset(ids_sub: Sequence[str]) -> list[int]:
        pos = {iid: i for i, iid in enumerate(cohort)}
        return [pos[i] for i in ids_sub if i in pos]

    def _write_grid(tag: str, ids_sub: Sequence[str]) -> None:
        idx = _index_subset(ids_sub)
        if len(idx) < 2:
            return
        ids_use = [cohort[i] for i in idx]
        gt_g = grid_rgb["gt"][idx]
        cols = [
            ("oracle", grid_rgb["oracle"][idx]),
            ("ridge_locked", grid_rgb.get("ridge_locked", grid_rgb["oracle"])[idx] if "ridge_locked" in grid_rgb else grid_rgb["oracle"][idx]),
            ("neural_s0", grid_rgb.get("neural_first_s0", grid_rgb["oracle"])[idx]),
            ("neural_locked", grid_rgb.get("neural_first_locked", grid_rgb["oracle"])[idx]),
            ("shuffled", grid_rgb.get("neural_first_shuffled", grid_rgb["oracle"])[idx]),
        ]
        s705._render_diffusion_grid(
            gt_g, ids_use, cols,
            grid_dir / f"stage7_1_grid_{tag}.png",
            grid_dir / f"stage7_1_grid_{tag}_preview.jpg",
            n_rows=min(GRID_ROWS, len(ids_use)),
        )

    _write_grid("cohort_12", cohort_12_ids)
    _write_grid("random_cohort_12", random_cohort_12_ids)
    _log(f"Grids written to {grid_dir} (subject {grid_subject})")

    # Export per-image rows
    export_dir = out_dir / "per_image"
    export_dir.mkdir(parents=True, exist_ok=True)
    export_tensors: dict[str, torch.Tensor] = {}
    for subj, regmap in per_image_export["subjects"].items():
        for reg_name, metrics in regmap.items():
            for mk, arr in metrics.items():
                export_tensors[f"{subj}/{reg_name}/{mk}"] = torch.from_numpy(np.asarray(arr, dtype=np.float32))
    if export_tensors:
        save_safetensors_pt(export_tensors, str(export_dir / "per_image_metrics.safetensors"))
    write_json(
        export_dir / "per_image_meta.json",
        {
            "image_ids": list(cohort),
            "subjects": list(per_image_export["subjects"].keys()),
            "n_metrics_tensors": len(export_tensors),
        },
    )

    # Drop bulky RGB grids from memory references
    del grid_rgb, gt, oracle_dec
    gc.collect()

    latency = {
        key: {
            "images": decoder.images_by_strength[key],
            "seconds_total": decoder.seconds_by_strength[key],
            "ms_per_image_batched": 1000.0 * decoder.seconds_by_strength[key] / max(1, decoder.images_by_strength[key]),
        }
        for key in decoder.seconds_by_strength
    }
    return {
        "cohort_n": len(cohort),
        "cohort_digest": digest(list(cohort)),
        "seeds": seeds,
        "locked_strength": float(strength),
        "diagnostic_strength": diagnostic_strength,
        "oracle_no_dit": oracle_summ,
        "summary": summary,
        "semantic": regimes.get("semantic", {}),
        "paired_ci": comparisons,
        "latency_batched_ms_per_image": latency,
        "transfer_subjects": transfer_subjects,
        "grid_subject": grid_subject,
    }


# ---------------------------------------------------------------------------
# Setup & main
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage 7.1 unified DINOv2-Base reconstruction pipeline")
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    ap.add_argument("--s67-dir", type=Path, default=DEFAULT_S67_DIR)
    ap.add_argument("--a0-artifact-dir", type=Path, default=DEFAULT_A0_DIR)
    ap.add_argument("--neuro-cache-dir", type=Path, default=DEFAULT_NEURO_DIR)
    ap.add_argument("--cache-tag", type=str, default=DEFAULT_CACHE_TAG)
    ap.add_argument("--s70-dir", type=Path, default=DEFAULT_S70_DIR)
    ap.add_argument("--sub01-s5-neuro-cache-json", type=Path, default=DEFAULT_SUB01_S5_JSON)
    ap.add_argument("--things-root", type=Path, default=DEFAULT_THINGS_ROOT)
    ap.add_argument("--dit-cache-dir", type=Path, default=DEFAULT_DIT_CACHE_DIR)
    ap.add_argument("--dit-subpath", type=str, default=DEFAULT_DIT_SUBPATH)
    ap.add_argument("--cohort-json", type=Path, default=DEFAULT_COHORT_JSON)
    ap.add_argument("--sub01-manifest", type=Path, default=DEFAULT_SUB01_MANIFEST)
    ap.add_argument("--enable-l02-probe", action="store_true", help="Run Phase B L02 probe (default: skip)")
    ap.add_argument("--k-per-electrode", type=int, default=32)
    ap.add_argument("--split-seed", type=int, default=20260501)
    ap.add_argument("--train-seed", type=int, default=33)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--c1-max-epochs", type=int, default=5)
    ap.add_argument("--c1-patience", type=int, default=2)
    ap.add_argument("--c2-max-epochs", type=int, default=20)
    ap.add_argument("--c2-patience", type=int, default=4)
    ap.add_argument("--selection-cohort", type=int, default=128)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(STAGE7_1_SEEDS))
    ap.add_argument("--smoke", action="store_true", help="Bound every phase under output_dir/smoke")
    ap.add_argument("--smoke-steps", type=int, default=2)
    ap.add_argument("--device", type=str, default="cuda")
    # Stage 7.2 dual-teacher CLIP ViT-H auxiliary (optional; default off for 7.1)
    ap.add_argument("--clip-aux", action="store_true", help="Enable Stage 7.2 CLIP ViT-H aux head")
    ap.add_argument("--lambda-clip", type=float, default=0.25, help="Weight on CLIP ViT-H aux loss")
    ap.add_argument("--lambda-clip-cosine", type=float, default=0.25, help="Cosine term inside CLIP aux")
    ap.add_argument(
        "--atm-train-pt",
        type=Path,
        default=Path("/workspace/things-eeg2/atm-train.pt"),
        help="ATM CLIP ViT-H feature bank",
    )
    ap.add_argument(
        "--clip-bank-dir",
        type=Path,
        default=None,
        help="Digest-gated Stage 7.2 CLIP bank dir (default: <output>/stage7_2_clip_bank)",
    )
    return ap.parse_args(argv)


def _try_official_audits(
    *,
    manifest_path: Path,
    things_root: Path,
    subject_metas: Mapping[str, Mapping[str, Any]],
    train_subjects: Sequence[str],
    transfer_subjects: Sequence[str],
    train_fit_ids: Sequence[str],
    dev_select_ids: Sequence[str],
    dev_calib_ids: Sequence[str],
    dev_eval_ids: Sequence[str],
    image_map: Mapping[str, str],
) -> dict[str, Any]:
    """Call official-test + multisubject audits when paths exist; graceful skip otherwise."""
    out: dict[str, Any] = {"official_test": None, "multisubject": None, "skipped": []}
    dev_all = sorted(set(train_fit_ids) | set(dev_select_ids) | set(dev_calib_ids) | set(dev_eval_ids))
    if not Path(manifest_path).is_file():
        out["skipped"].append(f"manifest missing: {manifest_path}")
    else:
        try:
            out["official_test"] = verify_official_test_exclusion(
                manifest_path=Path(manifest_path),
                dev_image_ids=dev_all,
                neuro_meta=subject_metas.get("sub-01"),
                things_root=Path(things_root) if Path(things_root).exists() else None,
                require_bep044_stimuli_table=Path(things_root).exists(),
            )
        except Exception as exc:  # noqa: BLE001 — graceful local-path failure
            out["skipped"].append(f"verify_official_test_exclusion: {exc}")
            _log(f"Official test exclusion skipped: {exc}")
    try:
        from mindseye.cache import sha256_file

        source_hashes = {}
        n_all = len(dev_all)
        for i, iid in enumerate(dev_all):
            p = image_map.get(iid)
            if p and Path(p).is_file():
                source_hashes[iid] = sha256_file(Path(p))
            if (i + 1) % 500 == 0 or (i + 1) == n_all:
                _log(f"audit image hash {i + 1}/{n_all} (hashed={len(source_hashes)})")
        if source_hashes and all(s in subject_metas for s in list(train_subjects) + list(transfer_subjects)):
            out["multisubject"] = verify_multisubject_data_audit(
                subject_metas=dict(subject_metas),
                train_subjects=list(train_subjects),
                transfer_subjects=list(transfer_subjects),
                train_fit_ids=list(train_fit_ids),
                dev_select_ids=list(dev_select_ids),
                dev_calib_ids=list(dev_calib_ids),
                dev_eval_ids=list(dev_eval_ids),
                source_hashes=source_hashes,
            )
        else:
            out["skipped"].append("multisubject audit: incomplete metas or image hashes")
    except Exception as exc:  # noqa: BLE001
        out["skipped"].append(f"verify_multisubject_data_audit: {exc}")
        _log(f"Multisubject audit skipped: {exc}")
    return out


def _disk_free_report(path: Path) -> dict[str, Any]:
    """Log and return free-disk stats for `path` (via `df -BG`)."""
    import shutil
    import subprocess

    out: dict[str, Any] = {"path": str(path)}
    try:
        usage = shutil.disk_usage(path)
        out.update(
            {
                "total_gb": round(usage.total / (1024**3), 2),
                "used_gb": round(usage.used / (1024**3), 2),
                "free_gb": round(usage.free / (1024**3), 2),
            }
        )
    except Exception as exc:  # noqa: BLE001
        out["shutil_error"] = str(exc)
    try:
        proc = subprocess.run(
            ["df", "-BG", str(path)],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        out["df_output"] = (proc.stdout or "").strip()
        _log(f"disk budget (df):\n{out['df_output']}")
    except Exception as exc:  # noqa: BLE001
        out["df_error"] = str(exc)
        _log(f"disk df failed: {exc}")
    if "free_gb" in out:
        _log(f"free disk ≈ {out['free_gb']} GiB at {path}")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.time()
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    # Smoke isolates under output_dir/smoke; full run under output_dir/run
    out_dir = Path(args.output_dir) / ("smoke" if args.smoke else "run")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(int(args.train_seed))
    np.random.seed(int(args.train_seed))
    disk_info = _disk_free_report(out_dir)
    _log(f"device={device} output={out_dir} smoke={args.smoke}")

    all_train = list(STAGE7_1_TRAIN_SUBJECTS)
    transfer = list(STAGE7_1_TRANSFER_SUBJECTS)
    pilots = list(STAGE7_1_PILOT_SUBJECTS)
    train_subjects = pilots[:2] if args.smoke else all_train
    transfer = [] if args.smoke else transfer

    # ---- Canonical splits (NOT sub-01 retained rows) ----
    canon = reconstruct_canonical_stage71_splits(
        Path(args.sub01_s5_neuro_cache_json), split_seed=int(args.split_seed)
    )
    tr_ids = list(canon["train_fit_ids"])
    sel_ids = list(canon["dev_select_ids"])
    cal_ids = list(canon["dev_calib_ids"])
    ev_ids = list(canon["dev_eval_ids"])
    vh_ids = list(canon["val_holdout_ids"])

    verify_pack = build_stage68_verify_512_ids(
        cohort_json=Path(args.cohort_json),
        sub01_s5_neuro_cache_json=Path(args.sub01_s5_neuro_cache_json),
        split_seed=int(args.split_seed),
    )
    verify_512_ids = list(verify_pack["verify_512_ids"])
    cohort_12_ids = list(verify_pack["cohort_12_ids"])
    random_cohort_12_ids = list(verify_pack["random_cohort_12_ids"])
    sel_256_ids = list(verify_pack["sel_256_ids"])

    holdout_pack = partition_mapper_holdout_ids(tr_ids, holdout_fraction=0.20, seed=int(args.train_seed))
    readout_train_ids = list(holdout_pack["readout_train_ids"])
    mapper_holdout_ids = list(holdout_pack["mapper_holdout_ids"])

    # Phase E selection cohort: deterministic subset of sel_256
    n_sel = min(int(args.selection_cohort), len(sel_256_ids))
    rng_sel = np.random.default_rng(deterministic_seed("stage7_1_phase_e_sel", base_seed=int(args.split_seed)))
    sel_cohort = [
        sel_256_ids[i]
        for i in sorted(rng_sel.choice(len(sel_256_ids), size=n_sel, replace=False).tolist())
    ]
    if args.smoke:
        verify_512_ids = verify_512_ids[:16]
        sel_cohort = sel_cohort[:8]
        readout_train_ids = readout_train_ids[:64]
        mapper_holdout_ids = mapper_holdout_ids[:32]
        tr_ids_smoke = sorted(set(readout_train_ids) | set(mapper_holdout_ids))
        # keep sel/cal/ev reduced for smoke bank
        sel_ids = sel_ids[:32]
        cal_ids = cal_ids[:32]
        ev_ids = sorted(set(verify_512_ids) | set(ev_ids[:64]))
        vh_ids = vh_ids[:64]
        tr_ids = tr_ids_smoke

    _log(
        f"splits: train_fit={len(canon['train_fit_ids'])} readout_train={len(readout_train_ids)} "
        f"mapper_holdout={len(mapper_holdout_ids)} dev_select={len(sel_ids)} "
        f"verify_512={len(verify_512_ids)} sel_cohort={len(sel_cohort)}"
    )

    # ---- Image paths + Stage 7.0 designs (for Phase B / ridge x_tr) ----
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

    # ---- Neural caches ----
    t0 = time.time()
    cache_paths: dict[str, Path] = {}
    metas: dict[str, dict[str, Any]] = {}
    for subj in all_train + transfer:
        mp = args.neuro_cache_dir / f"{subj}{args.cache_tag}.json"
        sp_path = args.neuro_cache_dir / f"{subj}{args.cache_tag}.safetensors"
        if not mp.is_file():
            if args.smoke:
                continue
            raise FileNotFoundError(mp)
        meta = json.loads(mp.read_text(encoding="utf-8"))
        if sp_path.is_file():
            verify_tensor_cache_sha256(sp_path, meta.get("tensor_sha256"), label=f"neuro cache ({subj})")
        cache_paths[subj] = sp_path
        metas[subj] = meta

    store = DiskStreamingSubjectEEGStore(cache_paths)
    rows: dict[str, SubjectRows] = {}
    coverage: dict[str, Any] = {}
    for subj in list(cache_paths.keys()):
        r = build_subject_rows(
            metas[subj],
            subj,
            tr_set=set(canon["train_fit_ids"]),
            sel_set=set(canon["dev_select_ids"]),
            cal_set=set(canon["dev_calib_ids"]),
            eval_set=set(canon["dev_eval_ids"]),
            vh_set=set(canon["val_holdout_ids"]),
            is_train=subj in all_train,
        )
        r.positions = store.read_positions(subj)
        rows[subj] = r
        coverage[subj] = {
            "train_images": len(r.train_img_to_trials),
            "train_trials": sum(len(v) for v in r.train_img_to_trials.values()),
            "sel": len(r.sel_by_id),
            "cal": len(r.cal_by_id),
            "eval": len(r.ev_by_id),
            "vh": len(r.vh_by_id),
            "verify_512_present": sum(1 for i in verify_pack["verify_512_ids"] if i in r.ev_by_id),
            "readout_train_images": sum(1 for i in holdout_pack["readout_train_ids"] if i in r.train_img_to_trials),
            "mapper_holdout_images": sum(1 for i in holdout_pack["mapper_holdout_ids"] if i in r.train_img_to_trials),
        }
        _log(
            f"{subj}: train_trials={coverage[subj]['train_trials']} sel={coverage[subj]['sel']} "
            f"verify512={coverage[subj]['verify_512_present']}"
        )

    split_audit = {
        "canonical": {k: canon[k] for k in ("digests", "counts", "split_seed")},
        "verify_512": {k: verify_pack[k] for k in ("digests", "counts", "split_seed")},
        "mapper_holdout": {k: holdout_pack[k] for k in ("digests", "counts", "holdout_fraction", "seed")},
        "readout_train_ids_digest": digest(readout_train_ids),
        "mapper_holdout_ids_digest": digest(mapper_holdout_ids),
        "verify_512_ids_digest": digest(verify_512_ids),
        "per_subject_coverage": coverage,
        "sel_cohort_n": len(sel_cohort),
        "sel_cohort_digest": digest(sel_cohort),
    }
    # Smoke skips the NFS-heavy per-image sha256 audit (full run still runs it).
    if args.smoke:
        audits = {"official_test": None, "multisubject": None, "skipped": ["smoke: skip image-hash audits"]}
        _log("smoke: skipping official/multisubject image-hash audits")
    else:
        _log("running official/multisubject audits (image hashing can take several minutes on NFS)…")
        audits = _try_official_audits(
            manifest_path=Path(args.sub01_manifest),
            things_root=Path(args.things_root),
            subject_metas=metas,
            train_subjects=all_train,
            transfer_subjects=list(STAGE7_1_TRANSFER_SUBJECTS),
            train_fit_ids=canon["train_fit_ids"],
            dev_select_ids=canon["dev_select_ids"],
            dev_calib_ids=canon["dev_calib_ids"],
            dev_eval_ids=canon["dev_eval_ids"],
            image_map=image_paths,
        )
    split_audit["audits"] = audits
    write_json(out_dir / "split_audit.json", split_audit)
    _log(f"neural caches verified and indexed ({time.time()-t0:.1f}s); split_audit written")

    for subj in train_subjects + transfer:
        if subj not in rows:
            continue
        missing = [i for i in verify_512_ids if i not in rows[subj].ev_by_id]
        if missing and subj in train_subjects:
            raise RuntimeError(f"{subj}: {len(missing)} verify_512 images missing from ev rows")

    # ---- UBM + affine ----
    t1 = time.time()
    lora_dir = args.s67_dir / "s67_run" / "best_s67" / "lora_adapter"
    affine_path = args.s67_dir / "s67_run" / "best_s67" / "subject_affine.safetensors"
    ubm, ubm_info = load_a0_ubm_for_reconstruction_lora(
        args.a0_artifact_dir, lora_adapter_dir=lora_dir, device=device
    )
    set_ubm_lora_trainable(ubm, False)
    affine, _ = load_subject_affine_checkpoint(affine_path, device=device)
    affine = affine.to(device)
    p_subj = train_subjects[0]
    p_rows = [rows[p_subj].train_img_to_trials[i][0] for i in sorted(rows[p_subj].train_img_to_trials)[:4]]
    p_x = store.fetch_rows(p_subj, "train_x", p_rows, dtype=torch.float32).to(device)
    p_pos = rows[p_subj].positions.to(device).unsqueeze(0).expand(len(p_rows), -1, -1)
    token_geom = verify_and_reshape_ubm_tokens(
        ubm.forward_tokens, p_x, p_pos, patch_size=N_EEG_SAMPLES, expected_dim=D_MODEL
    )
    _log(f"UBM + affine loaded; token_geom={token_geom} ({time.time()-t1:.1f}s)")

    # ---- Base target bank ----
    t2 = time.time()
    rae_base = RecoveryRAE("base", device=str(device)).load()
    all_ids = sorted(set(tr_ids) | set(sel_ids) | set(cal_ids) | set(ev_ids) | set(vh_ids) | set(verify_512_ids))
    native_ids = sorted(set(sel_cohort) | set(verify_512_ids) | set(cohort_12_ids) | set(random_cohort_12_ids))
    bank_cfg = config_digest(
        {
            "all_ids": digest(all_ids),
            "train_fit": digest(tr_ids),
            "native": digest(native_ids),
            "schema": "stage7_1_base_bank_v2",
        }
    )
    bank_ckpt = out_dir / "base_bank_ckpt.json"
    cached_bank = load_digest_checkpoint(bank_ckpt, bank_cfg)
    bank_cache_dir = Path(args.output_dir) / "base_bank"
    if cached_bank is not None and Path(cached_bank["manifest"]).is_file():
        manifest = Path(cached_bank["manifest"])
        _log("Base bank resumed via digest")
    else:
        manifest = extract_and_cache_stage71_base_bank(
            rae_base=rae_base,
            all_image_ids=all_ids,
            image_paths=image_paths,
            train_fit_image_ids=list(canon["train_fit_ids"]),
            native_cohort_image_ids=native_ids,
            cache_dir=bank_cache_dir,
            device=device,
            batch_size=ENCODE_BATCH,
        )
        save_digest_checkpoint(bank_ckpt, bank_cfg, {"manifest": str(manifest)})
    bank = load_stage71_base_bank(manifest, load_native_cohort=True)
    _log(f"Base bank ready: {len(bank['image_ids'])} images ({time.time()-t2:.1f}s)")
    scaler6 = TargetStandardScaler.fit(bank["l06_global"][[bank["id_to_idx"][i] for i in canon["train_fit_ids"] if i in bank["id_to_idx"]]])
    scaler2 = TargetStandardScaler.fit(bank["l02_global"][[bank["id_to_idx"][i] for i in canon["train_fit_ids"] if i in bank["id_to_idx"]]])

    clip_bank = None
    scaler_clip = None
    clip_vith_loss_mod = None
    lambda_clip = float(getattr(args, "lambda_clip", 0.0) or 0.0)
    if bool(getattr(args, "clip_aux", False)):
        from mindseye.stage7_2_dual_teacher import (
            audit_clip_bank_coverage,
            build_or_load_stage72_clip_bank,
            load_atm_clip_index,
        )
        clip_bank_dir = Path(args.clip_bank_dir) if args.clip_bank_dir else (Path(args.output_dir) / "stage7_2_clip_bank")
        atm_path = Path(args.atm_train_pt)
        # Prefer ATM-only path (no encode) for all stim-train IDs; gap-fill only if needed.
        encode_fn = None
        try:
            clip_bank = build_or_load_stage72_clip_bank(
                required_image_ids=all_ids,
                atm_train_pt=atm_path,
                cache_dir=clip_bank_dir,
                image_paths=image_paths,
                encode_fn=None,
                device=device,
            )
        except ValueError as exc:
            _log(f"CLIP bank ATM gaps: {exc}; filling via encode_clip_vith")
            from mindseye.stage4_gen import IPAdapterSDXLGenerator
            gen = IPAdapterSDXLGenerator(device=str(device))
            gen.load_clip()
            encode_fn = lambda ims, _g=gen: _g.encode_clip_vith(ims, batch_size=64)
            clip_bank = build_or_load_stage72_clip_bank(
                required_image_ids=all_ids,
                atm_train_pt=atm_path,
                cache_dir=clip_bank_dir,
                image_paths=image_paths,
                encode_fn=encode_fn,
                device=device,
            )
        cov = audit_clip_bank_coverage(all_ids, clip_bank.image_ids)
        write_json(clip_bank_dir / "coverage_vs_stage71_splits.json", {
            **cov,
            "train_fit": audit_clip_bank_coverage(canon["train_fit_ids"], clip_bank.image_ids),
            "dev_select": audit_clip_bank_coverage(canon["dev_select_ids"], clip_bank.image_ids),
            "verify_512": audit_clip_bank_coverage(verify_512_ids, clip_bank.image_ids),
        })
        tr_clip = clip_bank.select_ordered([i for i in canon["train_fit_ids"] if i in clip_bank._id_to_idx])
        scaler_clip = TargetStandardScaler.fit(torch.as_tensor(tr_clip, dtype=torch.float32))
        clip_vith_loss_mod = ClipLoss(norm_kind="y", temperature=False, symmetric=False).to(device)
        _log(
            f"CLIP ViT-H bank ready: n={len(clip_bank.image_ids)} dim={clip_bank.features.shape[1]} "
            f"λ_clip={lambda_clip} coverage={cov['coverage_frac']:.4f}"
        )

    calib_dir = Path(args.output_dir) / "calibration"
    # Reuse Stage 7.1 calibration when present (same train_fit digest) to avoid NFS recompute.
    s71_calib = Path("/workspace/things-eeg2/stage7_1_unified_base_v2/calibration")
    if (not (calib_dir / "train_fit_mean_rgb_256.safetensors").is_file()) and (s71_calib / "train_fit_mean_rgb_256.safetensors").is_file():
        calib_dir.mkdir(parents=True, exist_ok=True)
        import shutil
        for name in ("train_fit_mean_rgb_256.safetensors", "train_fit_mean_rgb_256.json"):
            src = s71_calib / name
            dst = calib_dir / name
            if src.is_file() and not dst.is_file():
                shutil.copy2(src, dst)
        _log(f"seeded calibration from {s71_calib}")
    mu_rgb, mu_meta = compute_or_load_train_mean_rgb(
        canon["train_fit_ids"],
        image_paths,
        calib_dir,
        split_digest=digest({"train": canon["train_fit_ids"], "select": canon["dev_select_ids"], "calib": canon["dev_calib_ids"]}),
    )
    _log(f"train mean RGB ready ({tuple(mu_rgb.shape)})")

    # ---- Phase B (opt-in; default OFF) ----
    b_cfg = config_digest({"phase": "B", "enable": bool(args.enable_l02_probe), "pilots": pilots, "seed": int(args.train_seed)})
    b_path = out_dir / "phase_b_decision.json"
    if not args.enable_l02_probe:
        b_dec = {
            "adopt_L02_appearance": False,
            "skipped": True,
            "reason": "Phase B disabled by default; pass --enable-l02-probe to run",
        }
        save_digest_checkpoint(b_path, b_cfg, b_dec)
        _log("Phase B skipped (L02 probe off)")
    else:
        cached_b = load_digest_checkpoint(b_path, b_cfg)
        if cached_b is not None and not args.smoke:
            b_dec = cached_b
            _log("Phase B resumed from digest checkpoint")
        else:
            b_dec = run_phase_b(subj_data, bank, pilots, device, int(args.train_seed))
            save_digest_checkpoint(b_path, b_cfg, b_dec)
    use_app = bool(b_dec.get("adopt_L02_appearance", False))

    # ---- Head + stack + losses ----
    head = UnifiedBaseDualHead(
        emb_dim=D_MODEL,
        out_dim=D_MODEL,
        num_heads=8,
        enable_appearance_head=use_app,
        enable_clip_vith_head=bool(getattr(args, "clip_aux", False)),
        clip_vith_dim=1024,
    ).to(device)
    stack = NeuralStack(
        ubm=ubm, affine=affine, head=head, store=store, rows=rows, token_geom=token_geom,
        train_subjects=train_subjects, device=device,
    )
    clip_loss = ClipLoss(norm_kind="y", temperature=False, symmetric=False).to(device)
    reg_loss = CanonicalDINOLoss(
        lambda_contrastive=1.0, lambda_angular=1.0, lambda_regression=1.0,
        init_temperature=0.07, learnable_temperature=True, symmetric=True,
    ).to(device)

    train_cfg = config_digest(
        {
            "phase": "C",
            "readout_train": digest(readout_train_ids),
            "sel": digest(sel_ids),
            "use_app": use_app,
            "c1_epochs": int(args.c1_max_epochs),
            "c2_epochs": int(args.c2_max_epochs),
            "batch_size": int(args.batch_size),
            "train_seed": int(args.train_seed),
            "subjects": list(train_subjects),
            "smoke": bool(args.smoke),
            "clip_aux": bool(getattr(args, "clip_aux", False)),
            "lambda_clip": float(lambda_clip) if bool(getattr(args, "clip_aux", False)) else 0.0,
            "lambda_clip_cosine": float(getattr(args, "lambda_clip_cosine", 0.25)),
        }
    )
    clip_train_kw = {
        "clip_bank": clip_bank,
        "scaler_clip": scaler_clip,
        "clip_vith_loss_mod": clip_vith_loss_mod,
        "lambda_clip": float(lambda_clip) if bool(getattr(args, "clip_aux", False)) else 0.0,
        "lambda_clip_cosine": float(getattr(args, "lambda_clip_cosine", 0.25)),
    }

    # ---- Phase C1: freeze LoRA AND affine; train head + reg_loss only ----
    c1_dir, c2_dir = out_dir / "phase_c1", out_dir / "phase_c2"
    c1_summary_path, c2_summary_path = c1_dir / "phase_c1_summary.json", c2_dir / "phase_c2_summary.json"
    cached_c1 = load_digest_checkpoint(c1_summary_path, train_cfg)
    if cached_c1 is not None and not args.smoke:
        # Prefer last epoch checkpoint for continuity; posthoc selects later
        last_ck = Path(cached_c1["history"][-1]["checkpoint_path"])
        load_stage_checkpoint(last_ck if last_ck.is_file() else c1_dir / "best_semantic_retrieval.pt", stack)
        c1_res = cached_c1
        _log("C1 resumed from digest checkpoint")
    else:
        set_ubm_lora_trainable(ubm, False)
        freeze_module(ubm.backbone)
        for p in affine.parameters():
            p.requires_grad_(False)
        affine.eval()
        groups = [
            {"params": list(head.parameters()) + list(reg_loss.parameters()), "lr": 3e-4, "weight_decay": 0.01},
        ]
        _log(f"C1 trainable params: head+reg_loss; affine_grad={any(p.requires_grad for p in affine.parameters())}")
        c1_res = train_stage(
            stage="C1",
            stack=stack,
            train_subjects=train_subjects,
            readout_train_ids=readout_train_ids,
            sel_ids=sel_ids,
            bank=bank,
            scaler6=scaler6,
            scaler2=scaler2 if use_app else None,
            clip_loss=clip_loss,
            reg_loss=reg_loss,
            param_groups=groups,
            lora_trainable=False,
            max_epochs=int(args.c1_max_epochs) if not args.smoke else 1,
            patience=int(args.c1_patience),
            warmup_frac=0.0,
            out_dir=c1_dir,
            args=args,
            device=device,
            **clip_train_kw,
        )
        save_digest_checkpoint(c1_summary_path, train_cfg, c1_res)

    # ---- Phase C2: from selected C1 best retrieval as warm-start; LoRA+head 1e-4; affine 5e-5 wd0 ----
    cached_c2 = load_digest_checkpoint(c2_summary_path, train_cfg)
    if cached_c2 is not None and not args.smoke:
        last_ck = Path(cached_c2["history"][-1]["checkpoint_path"])
        load_stage_checkpoint(last_ck if last_ck.is_file() else c2_dir / "best_semantic_retrieval.pt", stack)
        c2_res = cached_c2
        _log("C2 resumed from digest checkpoint")
    else:
        # Warm-start C2 from post-hoc guarded C1 selection (not merely best retrieval)
        c1_sel = select_posthoc_guarded_checkpoint(list(c1_res["history"]))
        load_stage_checkpoint(Path(c1_sel["selected_row"]["checkpoint_path"]), stack)
        set_ubm_lora_trainable(ubm, True)
        verify_ubm_lora_freeze_contract(ubm, expect_lora_trainable=True)
        for p in affine.parameters():
            p.requires_grad_(True)
        groups = [
            {"params": list(head.parameters()) + list(reg_loss.parameters()), "lr": 1e-4, "weight_decay": 0.01},
            {"params": lora_params(ubm), "lr": 1e-4, "weight_decay": 0.01},
            {"params": list(affine.parameters()), "lr": 5e-5, "weight_decay": 0.0},
        ]
        c2_res = train_stage(
            stage="C2",
            stack=stack,
            train_subjects=train_subjects,
            readout_train_ids=readout_train_ids,
            sel_ids=sel_ids,
            bank=bank,
            scaler6=scaler6,
            scaler2=scaler2 if use_app else None,
            clip_loss=clip_loss,
            reg_loss=reg_loss,
            param_groups=groups,
            lora_trainable=True,
            max_epochs=int(args.c2_max_epochs) if not args.smoke else 1,
            patience=int(args.c2_patience),
            warmup_frac=0.05,
            out_dir=c2_dir,
            args=args,
            device=device,
            **clip_train_kw,
        )
        save_digest_checkpoint(c2_summary_path, train_cfg, c2_res)

    # ---- Post-hoc guarded selection across ALL C1+C2 epochs ----
    combined_history = list(c1_res["history"]) + list(c2_res["history"])
    best_clip_vith_row = None
    sel = select_posthoc_guarded_checkpoint(combined_history)
    selected_row = sel["selected_row"]
    best_ret_row = sel["best_retrieval_row"]
    write_json(
        out_dir / "posthoc_selection.json",
        {
            "selected": {k: selected_row[k] for k in selected_row if k != "dev_select"},
            "best_retrieval": {k: best_ret_row[k] for k in best_ret_row if k != "dev_select"},
            "guard": sel["guard"],
            "n_eligible": sel["n_eligible"],
        },
    )
    # Keep best REG retrieval checkpoint separately (post-hoc guard uses REG keys)
    load_stage_checkpoint(Path(best_ret_row["checkpoint_path"]), stack)
    save_stage_checkpoint(
        out_dir / "best_semantic_retrieval.pt",
        stack,
        {"stage": best_ret_row["stage"], "epoch": best_ret_row["epoch"], "selection": "best_retrieval_reg"},
    )
    # Independently save best CLIP retrieval checkpoint across C1+C2
    best_clip_row = max(
        combined_history,
        key=lambda r: float(r.get("dev_select_single_clip_std_pairwise_2way", -1e9)),
    )
    load_stage_checkpoint(Path(best_clip_row["checkpoint_path"]), stack)
    save_stage_checkpoint(
        out_dir / "best_clip_retrieval.pt",
        stack,
        {
            "stage": best_clip_row["stage"],
            "epoch": best_clip_row["epoch"],
            "selection": "best_clip_retrieval",
            "dev_select_single_clip_std_pairwise_2way": float(
                best_clip_row["dev_select_single_clip_std_pairwise_2way"]
            ),
        },
    )
    write_json(
        out_dir / "best_clip_retrieval.json",
        {
            "stage": best_clip_row["stage"],
            "epoch": best_clip_row["epoch"],
            "checkpoint_path": best_clip_row["checkpoint_path"],
            "dev_select_single_clip_std_pairwise_2way": float(
                best_clip_row["dev_select_single_clip_std_pairwise_2way"]
            ),
            "note": "DINO L06 ClipLoss retrieval (historical key name); not OpenAI CLIP",
        },
    )
    best_clip_vith_row = None
    if bool(getattr(args, "clip_aux", False)):
        best_clip_vith_row = max(
            combined_history,
            key=lambda r: float(r.get("dev_select_single_clip_vith_std_pairwise_2way", -1e9)),
        )
        load_stage_checkpoint(Path(best_clip_vith_row["checkpoint_path"]), stack)
        save_stage_checkpoint(
            out_dir / "best_clip_vith_retrieval.pt",
            stack,
            {
                "stage": best_clip_vith_row["stage"],
                "epoch": best_clip_vith_row["epoch"],
                "selection": "best_clip_vith_retrieval",
                "dev_select_single_clip_vith_std_pairwise_2way": float(
                    best_clip_vith_row.get("dev_select_single_clip_vith_std_pairwise_2way", -1.0)
                ),
            },
        )
        write_json(
            out_dir / "best_clip_vith_retrieval.json",
            {
                "stage": best_clip_vith_row["stage"],
                "epoch": best_clip_vith_row["epoch"],
                "checkpoint_path": best_clip_vith_row["checkpoint_path"],
                "dev_select_single_clip_vith_std_pairwise_2way": float(
                    best_clip_vith_row.get("dev_select_single_clip_vith_std_pairwise_2way", -1.0)
                ),
            },
        )
    # Load reconstruction winner (may be C1)
    load_stage_checkpoint(Path(selected_row["checkpoint_path"]), stack)
    save_stage_checkpoint(
        out_dir / "selected_reconstruction.pt",
        stack,
        {"stage": selected_row["stage"], "epoch": selected_row["epoch"], "selection": "posthoc_guarded"},
    )
    set_ubm_lora_trainable(ubm, False)
    stack.head.eval()
    for p in affine.parameters():
        p.requires_grad_(False)
    _log(
        f"Post-hoc selected {selected_row['stage']} ep{selected_row['epoch']} "
        f"(ret={selected_row['dev_select_single_std_pairwise_2way']:.4f}, "
        f"rec={selected_row['dev_select_single_native_centered_cosine']:.4f}); "
        f"best_retrieval={best_ret_row['stage']} ep{best_ret_row['epoch']}"
    )

    # ---- Phase D ----
    d_cfg = config_digest(
        {
            "phase": "D",
            "holdout": digest(mapper_holdout_ids),
            "selected_ckpt": selected_row["checkpoint_path"],
            "train_seed": int(args.train_seed),
        }
    )
    d_path = out_dir / "phase_d" / "phase_d_summary.json"
    cached_d = load_digest_checkpoint(d_path, d_cfg)
    if cached_d is not None and not args.smoke and (out_dir / "phase_d" / "mapper.safetensors").is_file():
        mapper = GlobalToSpatialBaseMapper.load(out_dir / "phase_d" / "mapper")
        d_meta = cached_d
        _log("Phase D resumed from digest checkpoint")
    else:
        mapper, d_meta = run_phase_d(
            args, stack, train_subjects, mapper_holdout_ids, sel_ids, bank, scaler6, device, out_dir / "phase_d"
        )
        save_digest_checkpoint(d_path, d_cfg, d_meta)
    amp = d_meta["amplitude_calibration"]
    g_unc = float(amp["global_scale_uncapped"])
    s_unc = float(amp["spatial_scale_uncapped"])

    # ---- Frozen DiT + Base RAE ----
    dit, stat, dit_meta = load_rae_base_dit_and_stats(args.dit_cache_dir, device=device, dit_subpath=args.dit_subpath)
    freeze_module(dit)
    if getattr(rae_base, "model", None) is not None:
        freeze_module(rae_base.model)
    dit.eval()
    compat = verify_base_rae_dit_compatibility(
        rae_base, stat, load_gt_rgb_256(image_paths, verify_512_ids[:8]), device=device
    )
    decoder = BaseDecoder(rae_base, dit, stat, bool(compat["rae_already_dit_normalized"]), device)
    cn_eval = ConvNeXtEvaluator(device=device)
    _log(f"DiT-DH-XL + Base RAE ready; rae_already_dit_normalized={compat['rae_already_dit_normalized']}")

    # Throughput bench (smoke always; full run once before Phase E)
    throughput_path = out_dir / "throughput_bench.json"
    if args.smoke or not throughput_path.is_file():
        throughput = benchmark_decode_throughput(
            decoder,
            out_path=throughput_path,
            n_dummy=8,
            strength=SELECTION_STRENGTH,
            batch_sizes=(1, 4, 8, 16),
            seed=int(args.train_seed),
            n_subjects_est=len(train_subjects) + len(transfer),
            n_regimes_est=6,
            n_seeds_est=len(args.seeds),
            n_images_est=len(verify_512_ids),
        )
    else:
        throughput = json.loads(throughput_path.read_text(encoding="utf-8"))
        _log(f"Reusing throughput_bench.json (best={throughput.get('best_imgs_per_sec')} img/s)")

    # ---- Phase E ----
    e_cfg = config_digest(
        {
            "phase": "E",
            "sel_cohort": digest(sel_cohort),
            "g_unc": g_unc,
            "s_unc": s_unc,
            "selected_ckpt": selected_row["checkpoint_path"],
            "seeds": list(args.seeds),
        }
    )
    e_path = out_dir / "phase_e_selection.json"
    cached_e = load_digest_checkpoint(e_path, e_cfg)
    if cached_e is not None and not args.smoke:
        e_sel = cached_e
        _log("Phase E resumed from digest checkpoint")
    else:
        e_sel = run_phase_e(
            args, stack, decoder, mapper, scaler6, image_paths, mu_rgb, cn_eval,
            sel_cohort, g_unc, s_unc, [s for s in pilots if s in train_subjects], out_dir,
        )
        save_digest_checkpoint(e_path, e_cfg, e_sel)
    g_lock = float(e_sel["chosen_global_scale"])
    s_lock = float(e_sel["chosen_spatial_scale"])
    strength_lock = float(e_sel["chosen_strength"])
    diagnostic_strength = e_sel.get("diagnostic_strength")
    _log(f"Phase E locked: g={g_lock:.4f} s={s_lock:.4f} strength={strength_lock} diag={diagnostic_strength}")

    # ---- Mapper diagnostics (diagnostic-only; after lock) ----
    diag_cfg = config_digest(
        {
            "phase": "D_mapper_diag",
            "cal": digest(cal_ids),
            "g": g_lock,
            "s": s_lock,
            "strength": strength_lock,
            "selected_ckpt": selected_row["checkpoint_path"],
        }
    )
    diag_path = out_dir / "phase_d" / "phase_d_mapper_diagnostics.json"
    cached_diag = load_digest_checkpoint(diag_path, diag_cfg)
    if cached_diag is not None and not args.smoke:
        mapper_diag = cached_diag
        _log("Mapper diagnostics resumed from digest checkpoint")
    else:
        mapper_diag = run_mapper_diagnostics(
            args=args,
            stack=stack,
            decoder=decoder,
            mapper=mapper,
            scaler6=scaler6,
            bank=bank,
            image_paths=image_paths,
            mu_rgb=mu_rgb,
            cn_eval=cn_eval,
            cal_ids=cal_ids,
            g_scale=g_lock,
            s_scale=s_lock,
            locked_strength=strength_lock,
            out_dir=out_dir / "phase_d",
        )
        save_digest_checkpoint(diag_path, diag_cfg, mapper_diag)

    # ---- Ridge regime 7b + verify_512 features ----
    ridge_by_subj: dict[str, dict[str, Any]] = {}
    feat_cache = out_dir / "ubm_l12_eval_features"
    for subj in train_subjects:
        if subj not in rows or subj not in subj_data:
            continue
        # Ordered train_fit rows matching Stage 7.0 first-trial feature alignment
        sp = subj_data[subj]["split"]
        feats = ensure_dev_eval_ubm_l12_features(
            subject=subj,
            ubm=ubm,
            store=store,
            rows=rows[subj],
            train_fit_ids_ordered=list(sp["train_fit_ids"]),
            train_fit_rows_ordered=list(sp["train_fit_rows"]),
            eval_ids=verify_512_ids,
            s70_dir=Path(args.s70_dir),
            cache_dir=feat_cache,
            k_per_electrode=int(args.k_per_electrode),
            device=device,
        )
        # Align x_tr in subj_data for filtering
        sd = {
            "split": sp,
            "x_tr": feats["x_tr"],
            "x_sel": feats["x_sel"],
            "x_cal": feats["x_cal"],
        }
        ridge_by_subj[subj] = ridge_regime7b_for_subject(
            sd=sd,
            bank=bank,
            readout_train_ids=readout_train_ids,
            eval_ids=verify_512_ids,
            x_eval=feats["x_eval"],
            device=device,
        )
        _log(
            f"Ridge 7b {subj}: g_alpha={ridge_by_subj[subj]['best_global_alpha']} "
            f"s_alpha={ridge_by_subj[subj]['best_spatial_alpha']} "
            f"g_scale={ridge_by_subj[subj]['global_scale']:.3f} s_scale={ridge_by_subj[subj]['spatial_scale']:.3f}"
        )

    # ---- Phase F ----
    f_cfg = config_digest(
        {
            "phase": "F",
            "verify_512": digest(verify_512_ids),
            "g": g_lock,
            "s": s_lock,
            "strength": strength_lock,
            "diagnostic": diagnostic_strength,
            "selected_ckpt": selected_row["checkpoint_path"],
        }
    )
    f_path = out_dir / "phase_f_report.json"
    cached_f = load_digest_checkpoint(f_path, f_cfg)
    if cached_f is not None and not args.smoke:
        f_rep = cached_f
        _log("Phase F resumed from digest checkpoint")
    else:
        f_rep = run_phase_f(
            args, stack, decoder, mapper, scaler6, bank, ridge_by_subj, image_paths, mu_rgb, cn_eval,
            verify_512_ids=verify_512_ids,
            cohort_12_ids=cohort_12_ids,
            random_cohort_12_ids=random_cohort_12_ids,
            # Use the (possibly smoke-reduced) working split lists so gallery/holdout
            # IDs stay inside the Base bank that was actually built.
            ev_ids=list(ev_ids),
            vh_ids=list(vh_ids),
            g_scale=g_lock,
            s_scale=s_lock,
            strength=strength_lock,
            diagnostic_strength=float(diagnostic_strength) if diagnostic_strength is not None else None,
            out_dir=out_dir,
        )
        save_digest_checkpoint(f_path, f_cfg, s705._strip_tensors(f_rep))

    report = {
        "stage": "7.2" if bool(getattr(args, "clip_aux", False)) else "7.1",
        "smoke": bool(args.smoke),
        "clip_aux": {
            "enabled": bool(getattr(args, "clip_aux", False)),
            "lambda_clip": float(lambda_clip) if bool(getattr(args, "clip_aux", False)) else 0.0,
            "lambda_clip_cosine": float(getattr(args, "lambda_clip_cosine", 0.25)),
            "best_clip_vith": (
                {
                    "stage": best_clip_vith_row["stage"],
                    "epoch": best_clip_vith_row["epoch"],
                    "dev_select_single_clip_vith_std_pairwise_2way": float(
                        best_clip_vith_row.get("dev_select_single_clip_vith_std_pairwise_2way", -1.0)
                    ),
                }
                if best_clip_vith_row is not None
                else None
            ),
        },
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "subjects": {"train": train_subjects, "transfer": transfer, "pilot": pilots},
        "splits": split_audit,
        "phase_b": b_dec,
        "phase_c": {
            "use_appearance": use_app,
            "c1": {k: c1_res[k] for k in c1_res if k != "history"},
            "c2": {k: c2_res[k] for k in c2_res if k != "history"},
            "posthoc": {
                "selected_stage": selected_row["stage"],
                "selected_epoch": selected_row["epoch"],
                "best_retrieval_stage": best_ret_row["stage"],
                "best_retrieval_epoch": best_ret_row["epoch"],
            },
        },
        "phase_d": {k: d_meta[k] for k in d_meta if k != "amplitude_calibration"} | {
            "amplitude_calibration": d_meta["amplitude_calibration"]
        },
        "phase_d_mapper_diagnostics": {
            k: mapper_diag[k]
            for k in mapper_diag
            if k not in ("conditions",)
        } | {"n_conditions": len(mapper_diag.get("conditions", {}))},
        "phase_e": e_sel,
        "phase_f": f_rep,
        "locked": {
            "global_scale": g_lock,
            "spatial_scale": s_lock,
            "strength": strength_lock,
            "diagnostic_strength": diagnostic_strength,
            "g_frac": e_sel.get("chosen_g_frac"),
            "s_frac": e_sel.get("chosen_s_frac"),
            "uncapped_global_scale": g_unc,
            "uncapped_spatial_scale": s_unc,
        },
        "best_clip_retrieval": {
            "stage": best_clip_row["stage"],
            "epoch": best_clip_row["epoch"],
            "dev_select_single_clip_std_pairwise_2way": float(
                best_clip_row["dev_select_single_clip_std_pairwise_2way"]
            ),
        },
        "dit_checkpoint_meta": dit_meta,
        "rae_dit_compatibility": compat,
        "ubm_init_info": {k: v for k, v in ubm_info.items() if isinstance(v, (str, int, float, bool))},
        "train_fit_mean_rgb": mu_meta,
        "throughput_bench": throughput,
        "resources": {
            "elapsed_seconds": round(time.time() - t_start, 1),
            "peak_vram_gb": s70._peak_vram_gb(),
            "peak_rss_gb": s70._peak_rss_gb(),
            "disk": disk_info,
            "note": "Budget Phase F decode cost from throughput_bench.phase_f_estimate; monitor free_gb",
        },
    }
    report_name = "stage7_2_report.json" if bool(getattr(args, "clip_aux", False)) else "stage7_1_report.json"
    write_json(out_dir / report_name, s705._strip_tensors(report))
    # Always also write stage7_1_report.json alias when not clip-aux for back-compat.
    if not bool(getattr(args, "clip_aux", False)):
        pass
    else:
        write_json(out_dir / "stage7_1_report.json", s705._strip_tensors(report))  # mirror for tooling
    _log(f"Report written: {out_dir / report_name} (elapsed {report['resources']['elapsed_seconds']}s)")
    gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
