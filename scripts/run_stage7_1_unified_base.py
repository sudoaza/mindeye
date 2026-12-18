#!/usr/bin/env python3
"""Stage 7.1 — Unified DINOv2-Base reconstruction pipeline (orchestration only).

Combines the Stage 6.7 UBM-LoRA backbone, the 7.05 shared attentive dual head (optional L02
appearance head), DINOv2-Base L06 semantic targets, a prediction-aware global-to-spatial mapper
into native Base L12 `[B, 768, 16, 16]`, and the frozen pretrained DiT-DH-XL + frozen Base RAE
decoder at 256x256.

Phases (checkpointed; resume is digest-free but gated on smoke=False):
  setup -> Base target bank -> B (L02 decision) -> C1 frozen probe -> C2 joint LoRA
  -> D (mapper + uncapped amplitude calibration) -> E (scale/strength on pilot dev_select)
  -> F (final evaluation on the dev_calib decode cohort; semantic metrics; grids; CIs).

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
    load_a0_ubm_for_reconstruction_lora,
    load_subject_affine_checkpoint,
    reshape_ubm_tokens,
    set_ubm_lora_trainable,
    verify_and_reshape_ubm_tokens,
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
    build_multisubject_unique_stimulus_batches,
    compute_multisubject_paired_cis,
    compute_or_load_train_mean_rgb,
    compute_shared_head_gradient_diagnostics,
    evaluate_semantic_metrics_full,
    extract_and_cache_stage71_base_bank,
    load_stage71_base_bank,
    reconstruct_native_base_latent,
    score_decoded_images_stage71,
)
from mindseye.stage7_predictability import (  # noqa: E402
    RIDGE_ALPHAS,
    SVDRidgeDesign,
    cross_fit_oof_ridge,
    fit_predict_svd_ridge_multi_alpha,
)
from mindseye.stage7_targets import _load_rgb_batch  # noqa: E402

DEFAULT_S67_DIR = Path("/workspace/things-eeg2/stage6_7_multisubject")
DEFAULT_OUTPUT_DIR = Path("/workspace/things-eeg2/stage7_1_unified_base")
DEFAULT_DIT_CACHE_DIR = Path("/workspace/things-eeg2/stage7_05_feasibility/rae_collections_pinned")
DEFAULT_A0_DIR = Path("/workspace/things-eeg2/stage6_1_recovery/run_a0_incumbent_loss")
DEFAULT_NEURO_DIR = Path("/workspace/things-eeg2/stage6_7_neuro_cache")
DEFAULT_S70_DIR = Path("/workspace/things-eeg2/stage7_0_predictability")
DEFAULT_SUB01_S5_JSON = Path("/workspace/things-eeg2/stage5-neuro-cache/sub-01_ses-04_task-train_run-05_s0_d0.5.json")
DEFAULT_THINGS_ROOT = Path("/workspace/things-eeg2/nm000232")
DEFAULT_DIT_SUBPATH = "DiTs/Dinov2/wReg_base/ImageNet256/DiTDH-XL/stage2_model.pt"
DEFAULT_CACHE_TAG = "_ses-04_task-train_run-05_s0_d0.5_s67"
DIT_BATCH = 16
ENCODE_BATCH = 128
N_CHANNELS = 63
N_EEG_SAMPLES = 100
D_MODEL = 768
SELECTION_STRENGTH = 0.10  # provisional strength while sweeping scale multipliers (dev_select only)
CI_METRICS = ("convnext_2way", "pixel_residual_pearson_r", "luma_4x4_residual_cos", "edge_4x4_residual_cos", "ssim")
GRID_ROWS = 10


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
    train_img_to_trials: dict[str, list[int]]  # train_fit, all trials (train_x)
    sel_by_id: dict[str, list[int]]  # dev_select, all reps (val_multirep_x)
    cal_by_id: dict[str, list[int]]  # dev_calib, all reps (val_multirep_x)
    ev_by_id: dict[str, list[int]]  # dev_eval, all reps (val_multirep_x)
    vh_by_id: dict[str, list[int]]  # val_holdout (val_holdout_x)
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

    def pooled(self, x: torch.Tensor, pos: torch.Tensor, sidx: int | torch.Tensor | None) -> torch.Tensor:
        """`[B, C, T]` EEG + `[B, C, 3]` positions -> pooled `[B, 768]` (shared AttentivePool)."""
        tok3 = self.ubm.forward_tokens(x, pos)
        tok4 = reshape_ubm_tokens(tok3, self.n_ch, self.n_tm, self.token_order)
        tok4 = self.affine(tok4, sidx)
        return self.head.pool(tok4.reshape(tok4.shape[0], -1, tok4.shape[-1])).float()

    def project(self, pooled: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        p_clip = self.head.clip_proj(pooled).float()
        p_reg = self.head.reg_proj(pooled).float()
        p_app = self.head.app_proj(pooled).float() if self.head.app_proj is not None else None
        return p_clip, p_reg, p_app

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
        self, subject: str, split_key: str, rows: Sequence[int], *, want_pooled: bool = False, batch_size: int = 256
    ) -> dict[str, torch.Tensor]:
        """Standardized-space regression head outputs (and pooled features) for `rows`, in order."""
        was_training = self.head.training
        self.head.eval()
        self.ubm.backbone.eval()
        reg_out: list[torch.Tensor] = []
        pool_out: list[torch.Tensor] = []
        pos_all = self.rows[subject].positions.to(self.device)
        for start in range(0, len(rows), batch_size):
            chunk = list(rows[start : start + batch_size])
            x = self.store.fetch_rows(subject, split_key, chunk, dtype=torch.float32).to(self.device)
            pos = pos_all.unsqueeze(0).expand(len(chunk), -1, -1)
            with torch.amp.autocast(self.device.type, dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                pooled = self.pooled(x, pos, self.affine_idx[subject])
                _, p_reg, _ = self.project(pooled)
            reg_out.append(p_reg.cpu())
            pool_out.append(pooled.cpu())
        self.head.train(was_training)
        res = {"reg": torch.cat(reg_out)}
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
) -> dict[str, float]:
    """Semantic metrics: every image is one retrieval target (gallery = the same `ids`)."""
    ids = sorted(set(str(i) for i in ids))
    pred = stack.predict_by_id(subject, split_key, by_id, ids, mode=mode)["reg"]
    gt = bank["l06_global"][[bank["id_to_idx"][i] for i in ids]]
    return evaluate_semantic_metrics_full(
        scaler6.inverse_transform(pred),
        gt,
        gt,
        np.arange(len(ids), dtype=np.int64),
        scaler6.mean.view(-1),
        scaler6.scale.view(-1),
    )


def macro_over_subjects(per_subject: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    keys = list(next(iter(per_subject.values())).keys())
    return {k: float(np.mean([per_subject[s][k] for s in per_subject])) for k in keys}


def evaluate_dev_select(
    stack: NeuralStack,
    subjects: Sequence[str],
    sel_ids: Sequence[str],
    bank: Mapping[str, Any],
    scaler6: TargetStandardScaler,
) -> dict[str, Any]:
    single = {s: semantic_metrics(stack, s, "val_multirep_x", stack.rows[s].sel_by_id, sel_ids, mode="first", bank=bank, scaler6=scaler6) for s in subjects}
    averaged = {s: semantic_metrics(stack, s, "val_multirep_x", stack.rows[s].sel_by_id, sel_ids, mode="avg", bank=bank, scaler6=scaler6) for s in subjects}
    return {"single": macro_over_subjects(single), "averaged": macro_over_subjects(averaged), "per_subject_single": single}


# ---------------------------------------------------------------------------
# Training loop (C1 frozen probe, C2 joint LoRA)
# ---------------------------------------------------------------------------


def train_stage(
    *,
    stage: str,
    stack: NeuralStack,
    train_subjects: Sequence[str],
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
) -> dict[str, Any]:
    """ClipLoss(norm_kind=y) retrieval + 0.5 * CanonicalDINOLoss regression (+ 0.20 * L02 appearance)."""
    optimizer = torch.optim.AdamW(param_groups)
    trainable = [p for g in param_groups for p in g["params"] if p.requires_grad]
    img_to_trials = {s: stack.rows[s].train_img_to_trials for s in train_subjects}
    steps_per_epoch = len(build_multisubject_unique_stimulus_batches(
        train_subjects, img_to_trials, epoch=1, batch_size=args.batch_size, base_seed=args.train_seed))
    if args.smoke:
        steps_per_epoch = min(steps_per_epoch, int(args.smoke_steps))
    total_steps = max(1, steps_per_epoch * int(max_epochs))
    warm = int(round(warmup_frac * total_steps))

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
    best_ret, best_rec = -1e9, -1e9
    best_ret_ep, best_rec_ep, no_imp = -1, -1, 0
    out_dir.mkdir(parents=True, exist_ok=True)

    for ep in range(1, int(max_epochs) + 1):
        t_ep = time.time()
        stack.head.train()
        set_ubm_lora_trainable(stack.ubm, bool(lora_trainable))
        stack.ubm.backbone.train(bool(lora_trainable))
        batches = build_multisubject_unique_stimulus_batches(
            train_subjects, img_to_trials, epoch=ep, batch_size=args.batch_size, base_seed=args.train_seed)
        if args.smoke:
            batches = batches[: int(args.smoke_steps)]
        sums = {"clip": 0.0, "reg": 0.0, "app": 0.0, "total": 0.0}
        grad_diag: dict[str, float] | None = None
        for bi, batch in enumerate(batches):
            x, pos, sidx = stack.fetch_train_batch(batch)
            b_rows = [bank["id_to_idx"][i] for i in batch["image_ids"]]
            y6 = scaler6.transform(bank["l06_global"][b_rows]).to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pooled = stack.pooled(x, pos, sidx)
            p_clip, p_reg, p_app = stack.project(pooled)
            l_clip = clip_loss(p_clip, y6)
            l_reg = reg_loss(p_reg, y6)
            loss = l_clip + 0.5 * l_reg
            l_app = None
            if p_app is not None:
                assert scaler2 is not None, "appearance head requires the L02 scaler"
                y2 = scaler2.transform(bank["l02_global"][b_rows]).to(device)
                l_app = appearance_regression_loss(p_app, y2)
                loss = loss + 0.20 * l_app
            if bi == 0:
                grad_diag = compute_shared_head_gradient_diagnostics(shared_params, l_clip, l_reg, l_app, w_runc=0.5, w_app=0.20)
                _log(f"{stage} ep{ep} grad diag: {json.dumps({k: round(v, 6) for k, v in grad_diag.items()})}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            sums["clip"] += float(l_clip.item())
            sums["reg"] += float(l_reg.item())
            sums["app"] += float(l_app.item()) if l_app is not None else 0.0
            sums["total"] += float(loss.item())
            if bi % 50 == 0:
                _log(f"{stage} ep{ep} batch {bi}/{len(batches)} loss={loss.item():.4f} clip={l_clip.item():.4f} reg={l_reg.item():.4f} lr={scheduler.get_last_lr()[0]:.2e}")
        n_b = max(1, len(batches))
        t_train = time.time() - t_ep

        ev = evaluate_dev_select(stack, train_subjects, sel_ids, bank, scaler6)
        ret = float(ev["single"]["std_pairwise_2way"])
        rec = float(ev["averaged"]["native_centered_cosine"])
        save_stage_checkpoint(out_dir / f"epoch_{ep:02d}.pt", stack, {"epoch": ep, "dev_select": ev})
        if ret > best_ret:
            best_ret, best_ret_ep, no_imp = ret, ep, 0
            save_stage_checkpoint(out_dir / "best_semantic_retrieval.pt", stack, {"epoch": ep, "dev_select": ev})
        else:
            no_imp += 1
        # Reconstruction selection is guarded: retrieval may not fall more than 2 points below its best
        if ret >= best_ret - 0.02 and rec > best_rec:
            best_rec, best_rec_ep = rec, ep
            save_stage_checkpoint(out_dir / "best_semantic_reconstruction.pt", stack, {"epoch": ep, "dev_select": ev})

        history.append({
            "epoch": ep,
            "batches": len(batches),
            "train_seconds": round(t_train, 1),
            "total_seconds": round(time.time() - t_ep, 1),
            "loss_means": {k: v / n_b for k, v in sums.items()},
            "grad_diag_first_batch": grad_diag,
            "dev_select_single_std_pairwise_2way": ret,
            "dev_select_averaged_native_centered_cosine": rec,
            "dev_select": ev,
            "patience_counter": no_imp,
        })
        write_json(out_dir / "history.json", history)
        _log(f"{stage} ep{ep}/{max_epochs} train={t_train:.0f}s single_2w={ret:.4f} avg_native_cos={rec:.4f} best_ret_ep={best_ret_ep} best_rec_ep={best_rec_ep} no_imp={no_imp}")
        if no_imp > int(patience):
            _log(f"{stage} early stop after epoch {ep} (patience {patience})")
            break
        if args.smoke:
            break
    return {
        "history": history,
        "best_semantic_retrieval_epoch": best_ret_ep,
        "best_semantic_reconstruction_epoch": best_rec_ep,
        "best_semantic_retrieval_score": best_ret,
        "best_semantic_reconstruction_score": best_rec,
    }


# ---------------------------------------------------------------------------
# Ridge helper (7.0 subspace features, reused by Phase B and by the Stage 7.05 baseline)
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


# ---------------------------------------------------------------------------
# Phase B: L02 appearance decision (pilot subjects, Stage 7.0 UBM L12 features)
# ---------------------------------------------------------------------------


def run_phase_b(
    subj_data: Mapping[str, Mapping[str, Any]], bank: Mapping[str, Any], pilots: Sequence[str], device: torch.device, seed: int
) -> dict[str, Any]:
    """B0 (OOF EEG->L06 -> L12) vs B1 (OOF EEG->[L06, L02] -> L12) on pilot dev_select, global and 4x4."""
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
            rows[tag].append({"subject": subj, "global_native_cos": g_cos, "spatial_4x4_cos": s_cos,
                              "global_alpha": g_fit["alpha"], "spatial_alpha": s_fit["alpha"]})
            _log(f"Phase B {tag} {subj}: global_native_cos={g_cos:.4f} spatial_4x4_cos={s_cos:.4f}")

    def _mean(tag: str, k: str) -> float:
        return float(np.mean([r[k] for r in rows[tag]]))

    d_sp = _mean("B1", "spatial_4x4_cos") - _mean("B0", "spatial_4x4_cos")
    d_gl = _mean("B1", "global_native_cos") - _mean("B0", "global_native_cos")
    adopt = bool(d_sp >= 0.0025 and d_gl >= -0.0025)
    _log(f"Phase B decision: adopt_L02_appearance={adopt} (d_spatial={d_sp:+.4f}, d_global={d_gl:+.4f})")
    return {
        "rule": "adopt L02 iff pilot-macro spatial_4x4_cos gain >= +0.0025 and global_native_cos change >= -0.0025 (dev_select)",
        "B0": {"rows": rows["B0"], "global_native_cos": _mean("B0", "global_native_cos"), "spatial_4x4_cos": _mean("B0", "spatial_4x4_cos")},
        "B1": {"rows": rows["B1"], "global_native_cos": _mean("B1", "global_native_cos"), "spatial_4x4_cos": _mean("B1", "spatial_4x4_cos")},
        "delta_spatial_4x4_cos": d_sp,
        "delta_global_native_cos": d_gl,
        "adopt_L02_appearance": adopt,
    }


# ---------------------------------------------------------------------------
# Phase D: prediction-aware mapper
# ---------------------------------------------------------------------------


def assign_subjects_round_robin(ids: Sequence[str], subjects: Sequence[str], has_rows: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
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
    train_ids: Sequence[str],
    sel_ids: Sequence[str],
    bank: Mapping[str, Any],
    scaler6: TargetStandardScaler,
    device: torch.device,
    out_dir: Path,
) -> tuple[GlobalToSpatialBaseMapper, dict[str, Any]]:
    """Mapper trained on one trial per image (round-robin subject). Stage-1 semantic inputs for
    training images are image-grouped cross-fitted ridge predictions from the trained readout's pooled
    features (approximate OOF: the readout was fit on those images). dev_select inputs are the real
    held-out head outputs (averaged over reps per image)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    train_ids = sorted(set(train_ids))
    sel_sorted = sorted(set(sel_ids))
    tr_assign = assign_subjects_round_robin(train_ids, train_subjects, {s: stack.rows[s].train_img_to_trials for s in train_subjects})
    sel_assign = assign_subjects_round_robin(sel_sorted, train_subjects, {s: stack.rows[s].sel_by_id for s in train_subjects})

    pooled_tr = torch.empty((len(train_ids), D_MODEL), dtype=torch.float32)
    for s in train_subjects:
        idx = [j for j, iid in enumerate(train_ids) if tr_assign[iid] == s]
        if idx:
            rows_s = [stack.rows[s].train_img_to_trials[train_ids[j]][0] for j in idx]
            pooled_tr[idx] = stack.predict_rows(s, "train_x", rows_s, want_pooled=True)["pooled"]

    pooled_sel = torch.empty((len(sel_sorted), D_MODEL), dtype=torch.float32)
    reg_sel = torch.empty((len(sel_sorted), D_MODEL), dtype=torch.float32)
    for s in train_subjects:
        idx = [j for j, iid in enumerate(sel_sorted) if sel_assign[iid] == s]
        if idx:
            out = stack.predict_by_id(s, "val_multirep_x", stack.rows[s].sel_by_id, [sel_sorted[j] for j in idx], mode="avg", want_pooled=True)
            pooled_sel[idx] = out["pooled"]
            reg_sel[idx] = out["reg"]

    y6_tr = bank["l06_global"][[bank["id_to_idx"][i] for i in train_ids]]
    y6_sel = bank["l06_global"][[bank["id_to_idx"][i] for i in sel_sorted]]
    alpha_sem = ridge_select_predict(pooled_tr, y6_tr, pooled_sel, y6_sel, device)["alpha"]
    pred_sem_oof = cross_fit_oof_ridge(pooled_tr, y6_tr, train_ids, alpha=alpha_sem, n_folds=5, seed=int(args.train_seed), device=device)
    _log(f"Phase D approx-OOF semantic ridge alpha={alpha_sem} rows_train={len(train_ids)} rows_select={len(sel_sorted)}")

    bi_tr = [bank["id_to_idx"][i] for i in train_ids]
    bi_sel = [bank["id_to_idx"][i] for i in sel_sorted]
    mapper, meta = GlobalToSpatialBaseMapper.fit_prediction_aware(
        pred_sem_train_oof=pred_sem_oof,
        train_image_ids=train_ids,
        y_l12_global_train=bank["l12_global"][bi_tr],
        y_l12_spatial4_train=bank["l12_spatial_4x4"][bi_tr],
        pred_sem_select=scaler6.inverse_transform(reg_sel),
        y_l12_global_select=bank["l12_global"][bi_sel],
        y_l12_spatial4_select=bank["l12_spatial_4x4"][bi_sel],
        train_position_mean=bank["l12_train_position_mean"],
        alphas=RIDGE_ALPHAS,
        n_oof_folds=5,
        seed=int(args.train_seed),
        device=device,
        provenance_note="approx_oof_ridge_on_trained_readout_pooled_features",
    )
    meta["semantic_oof_alpha"] = float(alpha_sem)
    meta["train_assignment_counts"] = {s: sum(1 for v in tr_assign.values() if v == s) for s in train_subjects}
    meta["saved"] = mapper.save(out_dir / "mapper")
    write_json(out_dir / "phase_d_summary.json", meta)
    amp = meta["amplitude_calibration"]
    _log(
        f"Phase D mapper: alpha_g={meta['best_global_alpha']} alpha_s={meta['best_spatial_alpha']} "
        f"dev_global_cos={meta['dev_select_global_cos']:.4f} dev_spatial_cos={meta['dev_select_spatial_4x4_cos']:.4f} "
        f"uncapped_g={amp['global_scale_uncapped']:.4f} uncapped_s={amp['spatial_scale_uncapped']:.4f}"
    )
    return mapper, meta


# ---------------------------------------------------------------------------
# Decoding (frozen DiT-DH-XL + frozen Base RAE decoder)
# ---------------------------------------------------------------------------


class BaseDecoder:
    def __init__(self, rae: RecoveryRAE, dit: nn.Module, stat: Mapping[str, torch.Tensor], rae_already_normalized: bool, device: torch.device) -> None:
        self.rae = rae
        self.dit = dit
        self.stat = stat
        self.rae_norm = bool(rae_already_normalized)
        self.device = device
        self.seconds_by_strength: dict[str, float] = {}
        self.images_by_strength: dict[str, int] = {}

    @torch.inference_mode()
    def decode(self, z_native: torch.Tensor, *, strength: float, seed: int) -> torch.Tensor:
        """Native latents `[N, 768, 16, 16]` -> decoded RGB `[N, 3, 256, 256]` in [0, 1] (CPU)."""
        t0 = time.time()
        outs: list[torch.Tensor] = []
        for start in range(0, len(z_native), DIT_BATCH):
            z = z_native[start : start + DIT_BATCH].to(self.device, dtype=torch.float32)
            zn = to_dit_normalized_latent(z, self.stat, rae_already_normalized=self.rae_norm)
            if float(strength) > 0.0:
                zn, _ = refine_latent_with_rae_dit(self.dit, zn, strength=float(strength), seed=int(seed) + start, batch_size=DIT_BATCH)
            z_back = from_dit_normalized_latent(zn, self.stat, rae_already_normalized=self.rae_norm)
            outs.append(self.rae.decode_raw(z_back).float().clamp(0.0, 1.0).cpu())
        _cuda_sync(self.device)
        key = f"{float(strength):.2f}"
        self.seconds_by_strength[key] = self.seconds_by_strength.get(key, 0.0) + (time.time() - t0)
        self.images_by_strength[key] = self.images_by_strength.get(key, 0) + int(len(z_native))
        return torch.cat(outs, dim=0)


def _cuda_sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def load_gt_rgb_256(image_paths: Mapping[str, str], ids: Sequence[str]) -> torch.Tensor:
    out: list[torch.Tensor] = []
    for start in range(0, len(ids), 32):
        rgb = _load_rgb_batch([Path(image_paths[i]) for i in ids[start : start + 32]]).float()
        out.append(F.interpolate(rgb, size=(256, 256), mode="bicubic", align_corners=False).clamp(0.0, 1.0))
    return torch.cat(out, dim=0)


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
    z, _, _ = mapper.predict_native_latent(scaler6.inverse_transform(reg), global_scale=global_scale, spatial_scale=spatial_scale)
    return z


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
) -> dict[str, Any]:
    """Scale-multiplier then strength selection, strictly on pilot dev_select images (never dev_calib/eval)."""
    gt = load_gt_rgb_256(image_paths, sel_cohort)
    gt_cn = cn_eval.encode_rgb_tensors(gt)
    seed0 = int(args.seeds[0])

    def _pilot_macro(global_scale: float, spatial_scale: float, strength: float) -> dict[str, Any]:
        per_subject: dict[str, dict[str, float]] = {}
        for s in pilots:
            z = neural_latents(stack, mapper, scaler6, s, stack.rows[s].sel_by_id, sel_cohort, mode="first",
                               global_scale=global_scale, spatial_scale=spatial_scale)
            dec = decoder.decode(z, strength=strength, seed=seed0)
            summ, _, _ = score_decoded_images_stage71(dec, gt, mu_rgb, gt_cn, list(sel_cohort), cn_eval)
            per_subject[s] = {k: float(v) for k, v in summ.items()}
        return {"per_subject": per_subject, "macro_convnext_2way": float(np.mean([v["convnext_2way"] for v in per_subject.values()]))}

    mult_grid = {f"{m:.2f}": _pilot_macro(g_uncapped * m, s_uncapped * m, SELECTION_STRENGTH) for m in STAGE7_1_SCALE_MULTIPLIERS}
    for k, v in mult_grid.items():
        _log(f"Phase E multiplier={k} pilot macro ConvNeXt 2-way={v['macro_convnext_2way']:.4f}")
    chosen_m = max(STAGE7_1_SCALE_MULTIPLIERS, key=lambda m: mult_grid[f"{m:.2f}"]["macro_convnext_2way"])

    str_grid = {f"{st:.2f}": _pilot_macro(g_uncapped * chosen_m, s_uncapped * chosen_m, st) for st in STAGE7_1_STRENGTHS}
    for k, v in str_grid.items():
        _log(f"Phase E strength={k} pilot macro ConvNeXt 2-way={v['macro_convnext_2way']:.4f}")
    # 0.0 is the no-DiT control, not a candidate for the locked generative strength
    candidates = [s for s in STAGE7_1_STRENGTHS if s > 0.0]
    chosen_s = max(candidates, key=lambda s: str_grid[f"{s:.2f}"]["macro_convnext_2way"])
    return {
        "pilot_subjects": list(pilots),
        "selection_images": len(sel_cohort),
        "selection_split": "dev_select",
        "selection_rule": "max pilot-macro ConvNeXt 2-way (matched); strength chosen among {0.05, 0.10, 0.20}",
        "scale_multiplier_grid": mult_grid,
        "strength_grid": str_grid,
        "chosen_multiplier": float(chosen_m),
        "chosen_strength": float(chosen_s),
    }


# ---------------------------------------------------------------------------
# Ridge baseline (Stage 7.05 configuration, historical capped RMS scales)
# ---------------------------------------------------------------------------


def ridge_baseline_latents(sd: Mapping[str, Any], bank: Mapping[str, Any], cohort_ids: Sequence[str]) -> torch.Tensor:
    """Stage 7.0 ridge EEG -> native global (alpha on dev_select) and direct spatial 4x4, first-trial
    features, with the historical RMS scales capped at 6 (Stage 7.05 reference configuration)."""
    sp = sd["split"]
    tr_ids, sel_ids, cal_ids = list(sp["train_fit_ids"]), list(sp["dev_select_ids"]), list(sp["dev_calib_ids"])
    bi = bank["id_to_idx"]
    g_tr = bank["l12_global"][[bi[i] for i in tr_ids]]
    s_tr = bank["l12_spatial_4x4"][[bi[i] for i in tr_ids]]
    g_sel = bank["l12_global"][[bi[i] for i in sel_ids]]
    s_sel = bank["l12_spatial_4x4"][[bi[i] for i in sel_ids]]
    g_cal = bank["l12_global"][[bi[i] for i in cal_ids]]
    s_cal = bank["l12_spatial_4x4"][[bi[i] for i in cal_ids]]
    g_res = s705._select_ridge_alpha_global_std_and_native(sd["design"], g_tr, sd["x_sel"], g_sel, sd["x_cal"], g_cal)
    s_res = s705._select_ridge_alpha_spatial(sd["design"], s_tr, sd["x_sel"], s_sel, sd["x_cal"], s_cal, cal_ids)
    g_scale = min(6.0, float(g_tr.pow(2).mean().sqrt()) / max(1e-6, float(g_res["select_pred"].pow(2).mean().sqrt())))
    s_scale = min(6.0, float(s_tr.pow(2).mean().sqrt()) / max(1e-6, float(s_res["select_pred"].pow(2).mean().sqrt())))
    pick = [cal_ids.index(i) for i in cohort_ids]
    return reconstruct_native_base_latent(
        g_res["calib_pred"][pick],
        s_res["calib_pred"][pick],
        bank["l12_train_position_mean"],
        global_scale=g_scale,
        spatial_scale=s_scale,
    )


# ---------------------------------------------------------------------------
# Phase F: final evaluation
# ---------------------------------------------------------------------------


def run_phase_f(
    args: argparse.Namespace,
    stack: NeuralStack,
    decoder: BaseDecoder,
    mapper: GlobalToSpatialBaseMapper,
    scaler6: TargetStandardScaler,
    bank: Mapping[str, Any],
    subj_data: Mapping[str, Mapping[str, Any]],
    image_paths: Mapping[str, str],
    mu_rgb: torch.Tensor,
    cn_eval: ConvNeXtEvaluator,
    cohort: Sequence[str],
    cal_ids: Sequence[str],
    ev_ids: Sequence[str],
    vh_ids: Sequence[str],
    g_scale: float,
    s_scale: float,
    strength: float,
    out_dir: Path,
) -> dict[str, Any]:
    """Regimes on the dev_calib decode cohort: neural (first/avg x s0/locked/shuffled), ridge locked,
    and the exact Base-RAE oracle. Semantic metrics on dev_calib / dev_eval / val_holdout."""
    seeds = [int(s) for s in args.seeds]
    gt = load_gt_rgb_256(image_paths, cohort)
    gt_cn = cn_eval.encode_rgb_tensors(gt)
    bi_native = bank["native_cohort_id_to_idx"]
    oracle_z = bank["native_16x16"][[bi_native[i] for i in cohort]].float()
    oracle_dec = decoder.decode(oracle_z, strength=0.0, seed=seeds[0])
    oracle_summ, oracle_per, _ = score_decoded_images_stage71(oracle_dec, gt, mu_rgb, gt_cn, list(cohort), cn_eval)
    _log(f"Oracle exact Base RAE (no DiT): ConvNeXt 2-way={oracle_summ['convnext_2way']:.4f}")

    train_subjects = [s for s in stack.rows if stack.rows[s].is_train]
    transfer_subjects = [s for s in stack.rows if not stack.rows[s].is_train]
    grid_subject = train_subjects[0]
    grid: dict[str, torch.Tensor] = {}
    regimes: dict[str, dict[str, Any]] = {}

    def _record(regime: str, subj: str, per_seed: list[tuple[dict[str, float], dict[str, np.ndarray]]]) -> dict[str, float]:
        summaries = [p[0] for p in per_seed]
        mean_summary = {k: float(np.mean([s[k] for s in summaries])) for k in summaries[0]}
        regimes.setdefault(regime, {})[subj] = {
            "summary": mean_summary,
            "per_image": aggregate_multiseed_per_stimulus([p[1] for p in per_seed]),
            "n_seeds": len(per_seed),
        }
        return mean_summary

    def _score(dec: torch.Tensor) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        s_, p_, _ = score_decoded_images_stage71(dec, gt, mu_rgb, gt_cn, list(cohort), cn_eval)
        return s_, p_

    for subj in stack.rows:
        rows = stack.rows[subj]
        for mode in ("first", "avg"):
            tag = f"neural_{mode}"
            z = neural_latents(stack, mapper, scaler6, subj, rows.cal_by_id, cohort, mode=mode,
                               global_scale=g_scale, spatial_scale=s_scale)
            dec0 = decoder.decode(z, strength=0.0, seed=seeds[0])  # deterministic: one decode
            s0, p0 = _score(dec0)
            _record(f"{tag}_s0", subj, [(s0, p0)])
            if subj == grid_subject:
                grid[f"{tag}_s0"] = dec0[:GRID_ROWS].clone()
            lock_runs, shuf_runs = [], []
            for sd_ in seeds:
                dec = decoder.decode(z, strength=strength, seed=sd_)
                lock_runs.append(_score(dec))
                if subj == grid_subject and sd_ == seeds[0]:
                    grid[f"{tag}_locked"] = dec[:GRID_ROWS].clone()
                perm = derange_by_image_id(list(cohort), seed=sd_)
                dec_sh = decoder.decode(z[perm], strength=strength, seed=sd_)
                shuf_runs.append(_score(dec_sh))
                if subj == grid_subject and sd_ == seeds[0]:
                    grid[f"{tag}_shuffled_locked"] = dec_sh[:GRID_ROWS].clone()
            lock_mean = _record(f"{tag}_locked", subj, lock_runs)
            shuf_mean = _record(f"{tag}_shuffled_locked", subj, shuf_runs)
            _log(f"F {subj} {tag}: s0 c2w={s0['convnext_2way']:.4f} locked c2w={lock_mean['convnext_2way']:.4f} shuffled c2w={shuf_mean['convnext_2way']:.4f}")

        if subj in subj_data:
            z_r = ridge_baseline_latents(subj_data[subj], bank, cohort)
            ridge_runs = []
            for sd_ in seeds:
                dec = decoder.decode(z_r, strength=strength, seed=sd_)
                ridge_runs.append(_score(dec))
                if subj == grid_subject and sd_ == seeds[0]:
                    grid["ridge_locked"] = dec[:GRID_ROWS].clone()
            _record("ridge_single_locked", subj, ridge_runs)

        regimes.setdefault("semantic", {})[subj] = {
            "dev_calib_single": semantic_metrics(stack, subj, "val_multirep_x", rows.cal_by_id, cal_ids, mode="first", bank=bank, scaler6=scaler6),
            "dev_calib_averaged": semantic_metrics(stack, subj, "val_multirep_x", rows.cal_by_id, cal_ids, mode="avg", bank=bank, scaler6=scaler6),
            "dev_eval_single": semantic_metrics(stack, subj, "val_multirep_x", rows.ev_by_id, ev_ids, mode="first", bank=bank, scaler6=scaler6),
            "dev_eval_averaged": semantic_metrics(stack, subj, "val_multirep_x", rows.ev_by_id, ev_ids, mode="avg", bank=bank, scaler6=scaler6),
            "val_holdout_single": semantic_metrics(stack, subj, "val_holdout_x", rows.vh_by_id, vh_ids, mode="first", bank=bank, scaler6=scaler6),
        }
        sem = regimes["semantic"][subj]
        _log(f"F {subj} semantic: dev_calib single 2w={sem['dev_calib_single']['std_pairwise_2way']:.4f} "
             f"avg 2w={sem['dev_calib_averaged']['std_pairwise_2way']:.4f} vh single 2w={sem['val_holdout_single']['std_pairwise_2way']:.4f}")

    def _macro(regime: str, subs: Sequence[str]) -> dict[str, float]:
        return {k: float(np.mean([regimes[regime][s]["summary"][k] for s in subs])) for k in regimes[regime][subs[0]]["summary"]}

    summary: dict[str, Any] = {}
    for regime in [r for r in regimes if r != "semantic"]:
        summary[regime] = {"train_macro": _macro(regime, [s for s in train_subjects if s in regimes[regime]]),
                           "per_subject": {s: regimes[regime][s]["summary"] for s in regimes[regime]}}

    def _paired(a: str, b: str) -> dict[str, Any]:
        subs = [s for s in train_subjects if s in regimes.get(a, {}) and s in regimes.get(b, {})]
        ci = compute_multisubject_paired_cis(
            subs,
            {s: regimes[a][s]["per_image"] for s in subs},
            {s: regimes[b][s]["per_image"] for s in subs},
            CI_METRICS,
            n_draws=2000,
            seed=int(args.split_seed),
        )
        return {"a": a, "b": b, "n_subjects": len(subs), "ci": ci}

    comparisons = [
        _paired("neural_first_locked", "neural_first_shuffled_locked"),
        _paired("neural_avg_locked", "neural_avg_shuffled_locked"),
        _paired("neural_first_locked", "neural_first_s0"),
        _paired("ridge_single_locked", "neural_first_locked"),
    ]

    grid_dir = out_dir / "grids"
    grid_dir.mkdir(parents=True, exist_ok=True)
    gt10, oracle10, ids10 = gt[:GRID_ROWS], oracle_dec[:GRID_ROWS], list(cohort[:GRID_ROWS])
    columns_single = [
        ("neural_s0", grid["neural_first_s0"]), ("neural_locked", grid["neural_first_locked"]),
        ("shuffled_locked", grid["neural_first_shuffled_locked"]), ("ridge_locked", grid["ridge_locked"]),
        ("oracle_no_dit", oracle10),
    ]
    columns_avg = [
        ("neural_s0", grid["neural_avg_s0"]), ("neural_locked", grid["neural_avg_locked"]),
        ("shuffled_locked", grid["neural_avg_shuffled_locked"]), ("oracle_no_dit", oracle10),
    ]
    for tag, cols in (("single_trial", columns_single), ("averaged", columns_avg)):
        s705._render_diffusion_grid(gt10, ids10, cols, grid_dir / f"stage7_1_grid_{tag}.png",
                                    grid_dir / f"stage7_1_grid_{tag}_preview.jpg", n_rows=GRID_ROWS)
    _log(f"Grids written to {grid_dir} (subject {grid_subject})")

    latency = {
        key: {"images": decoder.images_by_strength[key], "seconds_total": decoder.seconds_by_strength[key],
              "ms_per_image_batched": 1000.0 * decoder.seconds_by_strength[key] / max(1, decoder.images_by_strength[key])}
        for key in decoder.seconds_by_strength
    }
    return {
        "cohort_n": len(cohort),
        "seeds": seeds,
        "locked_strength": float(strength),
        "oracle_no_dit": oracle_summ,
        "summary": summary,
        "semantic": regimes["semantic"],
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
    ap.add_argument("--k-per-electrode", type=int, default=32)
    ap.add_argument("--split-seed", type=int, default=20260501)
    ap.add_argument("--train-seed", type=int, default=33)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--c1-max-epochs", type=int, default=5)
    ap.add_argument("--c1-patience", type=int, default=2)
    ap.add_argument("--c2-max-epochs", type=int, default=20)
    ap.add_argument("--c2-patience", type=int, default=4)
    ap.add_argument("--decode-cohort", type=int, default=512)
    ap.add_argument("--selection-cohort", type=int, default=128)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(STAGE7_1_SEEDS))
    ap.add_argument("--smoke", action="store_true", help="Run every phase on a tiny subset (same code paths)")
    ap.add_argument("--smoke-steps", type=int, default=2)
    ap.add_argument("--device", type=str, default="cuda")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.time()
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    out_dir = Path(args.output_dir) / ("smoke" if args.smoke else "run")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(int(args.train_seed))
    np.random.seed(int(args.train_seed))
    _log(f"device={device} output={out_dir} smoke={args.smoke}")

    all_train = list(STAGE7_1_TRAIN_SUBJECTS)
    transfer = list(STAGE7_1_TRANSFER_SUBJECTS)
    pilots = list(STAGE7_1_PILOT_SUBJECTS)
    train_subjects = pilots[:2] if args.smoke else all_train
    transfer = [] if args.smoke else transfer

    # ---- Splits and 7.0/7.05 ridge designs (reused) ----
    s705_args = argparse.Namespace(
        s70_dir=args.s70_dir, neuro_cache_dir=args.neuro_cache_dir, cache_tag=args.cache_tag,
        sub01_s5_neuro_cache_json=args.sub01_s5_neuro_cache_json, things_root=args.things_root,
        split_seed=args.split_seed, k_per_electrode=args.k_per_electrode,
    )
    subj_data, image_paths, _, _ = s705._load_subject_splits_and_ubm_designs(s705_args, all_train, device)
    sp1 = subj_data[all_train[0]]["split"]
    tr_ids = sorted(set(sp1["train_fit_ids"]))
    sel_ids = sorted(set(sp1["dev_select_ids"]))
    cal_ids = sorted(set(sp1["dev_calib_ids"]))
    s1_meta = json.loads(args.sub01_s5_neuro_cache_json.read_text(encoding="utf-8"))
    ev_ids = sorted({str(r["image_id"]) for r in s1_meta["val_multirep_rows"]})
    vh_ids = sorted({str(r["image_id"]) for r in s1_meta["val_holdout_rows"]})
    _log(f"splits: train_fit={len(tr_ids)} dev_select={len(sel_ids)} dev_calib={len(cal_ids)} dev_eval={len(ev_ids)} val_holdout={len(vh_ids)}")

    rng = np.random.default_rng(int(args.split_seed))
    cohort = [cal_ids[i] for i in sorted(rng.choice(len(cal_ids), size=int(args.decode_cohort), replace=False).tolist())]
    sel_cohort = [sel_ids[i] for i in sorted(rng.choice(len(sel_ids), size=int(args.selection_cohort), replace=False).tolist())]
    if args.smoke:
        cohort, sel_cohort = cohort[:16], sel_cohort[:16]
    _log(f"cohorts: decode={len(cohort)} (dev_calib) selection={len(sel_cohort)} (dev_select)")

    # ---- Neural caches (SHA-verified) and per-subject rows ----
    t0 = time.time()
    cache_paths: dict[str, Path] = {}
    metas: dict[str, dict[str, Any]] = {}
    for subj in all_train + transfer:
        mp = args.neuro_cache_dir / f"{subj}{args.cache_tag}.json"
        sp_path = args.neuro_cache_dir / f"{subj}{args.cache_tag}.safetensors"
        meta = json.loads(mp.read_text(encoding="utf-8"))
        verify_tensor_cache_sha256(sp_path, meta.get("tensor_sha256"), label=f"neuro cache ({subj})")
        cache_paths[subj] = sp_path
        metas[subj] = meta
    store = DiskStreamingSubjectEEGStore(cache_paths)
    rows: dict[str, SubjectRows] = {}
    for subj in all_train + transfer:
        r = build_subject_rows(metas[subj], subj, tr_set=set(tr_ids), sel_set=set(sel_ids), cal_set=set(cal_ids),
                               eval_set=set(ev_ids), vh_set=set(vh_ids), is_train=subj in all_train)
        r.positions = store.read_positions(subj)
        rows[subj] = r
        _log(f"{subj}: train_trials={sum(len(v) for v in r.train_img_to_trials.values())} sel={len(r.sel_by_id)} "
             f"cal={len(r.cal_by_id)} eval={len(r.ev_by_id)} vh={len(r.vh_by_id)}")

    # Fail early on coverage: every cohort image must exist for every evaluated subject
    for subj in train_subjects + transfer:
        missing_cal = [i for i in cohort if i not in rows[subj].cal_by_id]
        if missing_cal:
            raise RuntimeError(f"{subj}: {len(missing_cal)} decode-cohort images missing from dev_calib rows")
    for subj in pilots:
        if subj in train_subjects:
            missing_sel = [i for i in sel_cohort if i not in rows[subj].sel_by_id]
            if missing_sel:
                raise RuntimeError(f"{subj}: {len(missing_sel)} selection-cohort images missing from dev_select rows")
    _log(f"neural caches verified and indexed ({time.time()-t0:.1f}s)")

    # ---- UBM (6.7 LoRA init), subject affine, token geometry ----
    t1 = time.time()
    lora_dir = args.s67_dir / "s67_run" / "best_s67" / "lora_adapter"
    affine_path = args.s67_dir / "s67_run" / "best_s67" / "subject_affine.safetensors"
    ubm, ubm_info = load_a0_ubm_for_reconstruction_lora(args.a0_artifact_dir, lora_adapter_dir=lora_dir, device=device)
    set_ubm_lora_trainable(ubm, False)
    affine, _ = load_subject_affine_checkpoint(affine_path, device=device)
    affine = affine.to(device)
    p_subj = train_subjects[0]
    p_rows = [rows[p_subj].train_img_to_trials[i][0] for i in sorted(rows[p_subj].train_img_to_trials)[:4]]
    p_x = store.fetch_rows(p_subj, "train_x", p_rows, dtype=torch.float32).to(device)
    p_pos = rows[p_subj].positions.to(device).unsqueeze(0).expand(len(p_rows), -1, -1)
    token_geom = verify_and_reshape_ubm_tokens(ubm.forward_tokens, p_x, p_pos, patch_size=N_EEG_SAMPLES, expected_dim=D_MODEL)
    _log(f"UBM + affine loaded; token_geom={token_geom} ({time.time()-t1:.1f}s)")

    # ---- Base target bank (DINOv2-Base only) ----
    t2 = time.time()
    rae_base = RecoveryRAE("base", device=str(device)).load()
    all_ids = sorted(set(tr_ids) | set(sel_ids) | set(cal_ids) | set(ev_ids) | set(vh_ids))
    native_ids = sorted(set(sel_cohort) | set(cohort))
    manifest = extract_and_cache_stage71_base_bank(
        rae_base=rae_base, all_image_ids=all_ids, image_paths=image_paths,
        train_fit_image_ids=tr_ids, native_cohort_image_ids=native_ids,
        cache_dir=Path(args.output_dir) / "base_bank", device=device, batch_size=ENCODE_BATCH,
    )
    bank = load_stage71_base_bank(manifest, load_native_cohort=True)
    _log(f"Base bank ready: {len(bank['image_ids'])} images ({time.time()-t2:.1f}s)")
    scaler6 = TargetStandardScaler.fit(bank["l06_global"][[bank["id_to_idx"][i] for i in tr_ids]])
    scaler2 = TargetStandardScaler.fit(bank["l02_global"][[bank["id_to_idx"][i] for i in tr_ids]])
    mu_rgb, mu_meta = compute_or_load_train_mean_rgb(
        tr_ids, image_paths, Path(args.output_dir) / "calibration",
        split_digest=digest({"train": tr_ids, "select": sel_ids, "calib": cal_ids}),
    )

    # ---- Phase B ----
    b_path = out_dir / "phase_b_decision.json"
    if b_path.is_file() and not args.smoke:
        b_dec = json.loads(b_path.read_text(encoding="utf-8"))
        _log("Phase B resumed from verified decision")
    else:
        b_dec = run_phase_b(subj_data, bank, pilots, device, int(args.train_seed))
        write_json(b_path, b_dec)
    use_app = bool(b_dec["adopt_L02_appearance"])

    # ---- Head + stack + losses ----
    head = UnifiedBaseDualHead(emb_dim=D_MODEL, out_dim=D_MODEL, num_heads=8, enable_appearance_head=use_app).to(device)
    stack = NeuralStack(ubm=ubm, affine=affine, head=head, store=store, rows=rows, token_geom=token_geom,
                        train_subjects=train_subjects, device=device)
    clip_loss = ClipLoss(norm_kind="y", temperature=False, symmetric=False).to(device)
    reg_loss = CanonicalDINOLoss(lambda_contrastive=1.0, lambda_angular=1.0, lambda_regression=1.0,
                                 init_temperature=0.07, learnable_temperature=True, symmetric=True).to(device)

    # ---- Phase C1 (frozen probe) ----
    c1_dir, c2_dir = out_dir / "phase_c1", out_dir / "phase_c2"
    c1_summary_path, c2_summary_path = c1_dir / "phase_c1_summary.json", c2_dir / "phase_c2_summary.json"
    if c1_summary_path.is_file() and not args.smoke:
        load_stage_checkpoint(c1_dir / "best_semantic_reconstruction.pt", stack)
        c1_res = json.loads(c1_summary_path.read_text(encoding="utf-8"))
        _log("C1 resumed from verified checkpoint")
    else:
        groups = [
            {"params": list(head.parameters()) + list(reg_loss.parameters()), "lr": 3e-4, "weight_decay": 0.01},
            {"params": list(affine.parameters()), "lr": 5e-5, "weight_decay": 0.0},
        ]
        c1_res = train_stage(stage="C1", stack=stack, train_subjects=train_subjects, sel_ids=sel_ids, bank=bank,
                             scaler6=scaler6, scaler2=scaler2 if use_app else None, clip_loss=clip_loss, reg_loss=reg_loss,
                             param_groups=groups, lora_trainable=False, max_epochs=int(args.c1_max_epochs),
                             patience=int(args.c1_patience), warmup_frac=0.0, out_dir=c1_dir, args=args, device=device)
        write_json(c1_summary_path, c1_res)

    # ---- Phase C2 (joint LoRA) restarts from the C1 best reconstruction checkpoint ----
    if c2_summary_path.is_file() and not args.smoke:
        load_stage_checkpoint(c2_dir / "best_semantic_reconstruction.pt", stack)
        c2_res = json.loads(c2_summary_path.read_text(encoding="utf-8"))
        _log("C2 resumed from verified checkpoint")
    else:
        load_stage_checkpoint(c1_dir / "best_semantic_reconstruction.pt", stack)
        set_ubm_lora_trainable(ubm, True)
        verify_ubm_lora_freeze_contract(ubm, expect_lora_trainable=True)
        groups = [
            {"params": list(head.parameters()) + list(reg_loss.parameters()), "lr": 1e-4, "weight_decay": 0.01},
            {"params": lora_params(ubm), "lr": 1e-4, "weight_decay": 0.01},
            {"params": list(affine.parameters()), "lr": 5e-5, "weight_decay": 0.0},
        ]
        c2_res = train_stage(stage="C2", stack=stack, train_subjects=train_subjects, sel_ids=sel_ids, bank=bank,
                             scaler6=scaler6, scaler2=scaler2 if use_app else None, clip_loss=clip_loss, reg_loss=reg_loss,
                             param_groups=groups, lora_trainable=True, max_epochs=int(args.c2_max_epochs),
                             patience=int(args.c2_patience), warmup_frac=0.05, out_dir=c2_dir, args=args, device=device)
        write_json(c2_summary_path, c2_res)
    load_stage_checkpoint(c2_dir / "best_semantic_reconstruction.pt", stack)
    set_ubm_lora_trainable(ubm, False)
    stack.head.eval()

    # ---- Phase D ----
    mapper, d_meta = run_phase_d(args, stack, train_subjects, tr_ids, sel_ids, bank, scaler6, device, out_dir / "phase_d")
    amp = d_meta["amplitude_calibration"]
    g_unc = float(amp["global_scale_uncapped"])
    s_unc = float(amp["spatial_scale_uncapped"])

    # ---- Frozen DiT-DH-XL + Base RAE decoder ----
    dit, stat, dit_meta = load_rae_base_dit_and_stats(args.dit_cache_dir, device=device, dit_subpath=args.dit_subpath)
    dit.eval()
    compat = verify_base_rae_dit_compatibility(rae_base, stat, load_gt_rgb_256(image_paths, cohort[:8]), device=device)
    decoder = BaseDecoder(rae_base, dit, stat, bool(compat["rae_already_dit_normalized"]), device)
    cn_eval = ConvNeXtEvaluator(device=device)
    _log(f"DiT-DH-XL + Base RAE ready; rae_already_dit_normalized={compat['rae_already_dit_normalized']}")

    # ---- Phase E ----
    e_path = out_dir / "phase_e_selection.json"
    if e_path.is_file() and not args.smoke:
        e_sel = json.loads(e_path.read_text(encoding="utf-8"))
    else:
        e_sel = run_phase_e(args, stack, decoder, mapper, scaler6, image_paths, mu_rgb, cn_eval,
                            sel_cohort, g_unc, s_unc, [s for s in pilots if s in train_subjects])
        write_json(e_path, e_sel)
    m_lock = float(e_sel["chosen_multiplier"])
    strength_lock = float(e_sel["chosen_strength"])
    _log(f"Phase E locked: multiplier={m_lock} strength={strength_lock}")

    # ---- Phase F ----
    f_rep = run_phase_f(
        args, stack, decoder, mapper, scaler6, bank, subj_data, image_paths, mu_rgb, cn_eval,
        cohort=cohort, cal_ids=cal_ids, ev_ids=ev_ids, vh_ids=vh_ids,
        g_scale=g_unc * m_lock, s_scale=s_unc * m_lock, strength=strength_lock, out_dir=out_dir,
    )

    report = {
        "stage": "7.1",
        "smoke": bool(args.smoke),
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "subjects": {"train": train_subjects, "transfer": transfer, "pilot": pilots},
        "splits": {"train_fit": len(tr_ids), "dev_select": len(sel_ids), "dev_calib": len(cal_ids),
                   "dev_eval": len(ev_ids), "val_holdout": len(vh_ids)},
        "phase_b": b_dec,
        "phase_c": {"use_appearance": use_app, "c1": c1_res, "c2": c2_res},
        "phase_d": d_meta,
        "phase_e": e_sel,
        "phase_f": f_rep,
        "locked": {"global_scale": g_unc * m_lock, "spatial_scale": s_unc * m_lock, "strength": strength_lock,
                   "multiplier": m_lock, "uncapped_global_scale": g_unc, "uncapped_spatial_scale": s_unc},
        "dit_checkpoint_meta": dit_meta,
        "rae_dit_compatibility": compat,
        "ubm_init_info": {k: v for k, v in ubm_info.items() if isinstance(v, (str, int, float, bool))},
        "train_fit_mean_rgb": mu_meta,
        "resources": {
            "elapsed_seconds": round(time.time() - t_start, 1),
            "peak_vram_gb": s70._peak_vram_gb(),
            "peak_rss_gb": s70._peak_rss_gb(),
        },
    }
    write_json(out_dir / "stage7_1_report.json", s705._strip_tensors(report))
    _log(f"Report written: {out_dir / 'stage7_1_report.json'} (elapsed {report['resources']['elapsed_seconds']}s)")
    gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
