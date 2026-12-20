#!/usr/bin/env python3
"""Stage 7.6 — 7.6a Masked EEG pretraining + 7.6b Multi-layer dual-depth heads on `sealed_512c`.

7.6a: MindAlign-style masked EEG reconstruction (mask_ratio=0.40, time-sample masking,
      strictly on `train_fit` trials, 95/5 image-grouped early stopping). Decoder discarded;
      encoder + AttentivePool transferred to Stage 7.2 head set and checked on `dev_select`.
7.6b: Option A multi-depth head set (`l12_global` + `l12_spatial` primary -> decoder;
      `l06_global` + `l06_spatial` aux at locked w=0.15; `clip_vith` at lambda=0.25;
      `dino_ret`), initialized from 7.6a pretrained encoder if 7.6a improved `dev_select`
      else from Stage 7.2 locked encoder. Evaluated once on `sealed_512c`.
"""
from __future__ import annotations

import os

# Thread guard MUST run before numpy/torch import (13.6-core container quota).
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import run_stage7_05_feasibility as s705
import run_stage7_1_unified_base as s71
import run_stage7_3 as s73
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
    GlobalToSpatialBaseMapper,
    build_stage68_verify_512_ids,
    compute_multisubject_paired_cis,
    digest,
    freeze_module,
    load_stage71_base_bank,
    partition_mapper_holdout_ids,
    reconstruct_canonical_stage71_splits,
    reconstruct_native_base_latent,
    score_decoded_images_stage71,
    select_posthoc_guarded_checkpoint,
    write_json,
)
from mindseye.stage7_2_dual_teacher import build_or_load_stage72_clip_bank
from mindseye.stage7_3_bottleneck import collect_mapper_holdout_observations
from mindseye.stage7_4_direct_l12 import (
    DirectL12Readout,
    attach_direct_l12_heads,
    calibrate_direct_l12_global_scale,
    extract_l06_spatial_4x4,
    make_direct_l12_extra_loss,
    make_direct_l12_target_bank_view,
)
from mindseye.stage7_6_pretrain_multidepth import (
    MaskedEEGReconstructor,
    build_stage76_sealed_512c_ids,
    build_stage76b_repair_sealed_512d_ids,
    decide_76a_use_pretrained,
    decide_stage76_adoption,
    evaluate_stage76b_ceiling_gate,
    masked_eeg_mse_loss,
    sample_time_mask,
    select_stage76b_repair_checkpoint,
    split_train_fit_for_pretrain,
)


def _log(msg: str) -> None:
    print(f"[Stage7.6] {msg}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 7.6 — 7.6a pretraining + 7.6b multi-layer dual-depth on sealed_512c")
    p.add_argument("--s72-dir", type=Path, default=s73.DEFAULT_S72_DIR)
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
    p.add_argument("--cohort-json", type=Path, default=s71.DEFAULT_COHORT_JSON)
    p.add_argument("--atm-train-pt", type=Path, default=Path("/workspace/things-eeg2/atm-train.pt"))
    p.add_argument("--output-dir", type=Path, default=Path("/workspace/things-eeg2/stage7_6"))
    p.add_argument("--split-seed", type=int, default=20260501)
    p.add_argument("--train-seed", type=int, default=33)
    p.add_argument("--k-per-electrode", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--mask-ratio", type=float, default=0.40)
    p.add_argument("--pretrain-max-epochs", type=int, default=10)
    p.add_argument("--pretrain-patience", type=int, default=3)
    p.add_argument("--pretrain-lr", type=float, default=1e-4)
    p.add_argument("--c1-max-epochs", type=int, default=12)
    p.add_argument("--c1-patience", type=int, default=3)
    p.add_argument("--c2-max-epochs", type=int, default=12)
    p.add_argument("--c2-patience", type=int, default=3)
    p.add_argument("--w-s12", type=float, default=0.50)
    p.add_argument("--w-aux", type=float, default=0.15)
    p.add_argument("--lambda-clip", type=float, default=0.25)
    p.add_argument("--lambda-clip-cosine", type=float, default=0.25)
    p.add_argument("--g-frac", type=float, default=0.50)
    p.add_argument("--s-frac", type=float, default=1.00)
    p.add_argument("--strength", type=float, default=0.20)
    p.add_argument("--seeds", type=int, nargs="+", default=list(STAGE7_1_SEEDS))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--smoke-steps", type=int, default=3)
    p.add_argument(
        "--repair-76b",
        action="store_true",
        help=(
            "Run Stage 7.6b-repair on sealed_512d: 3-epoch head warmup (excluded from selection) "
            "+ trainable-encoder C2 (up to 15 epochs, patience 7) + C2-only global+spatial selection. "
            "In --smoke mode, evaluates on verify_512[:16] so sealed_512d has zero smoke touch."
        ),
    )
    p.add_argument("--repair-warmup-epochs", type=int, default=3)
    p.add_argument("--repair-c2-max-epochs", type=int, default=15)
    p.add_argument("--repair-c2-patience", type=int, default=7)
    return p.parse_args()


def _collect_all_rep_trials(
    stack: s71.NeuralStack,
    subjects: Sequence[str],
    image_ids: Sequence[str],
) -> list[tuple[int, int]]:
    """Return `(subject_idx, train_row_idx)` pairs for all repetitions of `image_ids`."""
    id_set = set(str(i) for i in image_ids)
    pairs: list[tuple[int, int]] = []
    for si, subj in enumerate(subjects):
        by_id = stack.rows[subj].train_img_to_trials
        for iid, idxs in by_id.items():
            if iid in id_set:
                for r in idxs:
                    pairs.append((si, int(r)))
    return pairs


def _run_76a_pretraining(
    *,
    stack: s71.NeuralStack,
    train_subjects: Sequence[str],
    train_fit_ids: Sequence[str],
    args: argparse.Namespace,
    out_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """MindAlign-style masked EEG pretraining strictly on `train_fit` (95/5 image-grouped)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "pretrained_encoder.pt"
    tr_ids, va_ids = split_train_fit_for_pretrain(train_fit_ids, val_fraction=0.05, seed=int(args.train_seed))
    tr_pairs = _collect_all_rep_trials(stack, train_subjects, tr_ids)
    va_pairs = _collect_all_rep_trials(stack, train_subjects, va_ids)
    _log(f"7.6a pretrain trials (train_fit only): train={len(tr_pairs)} val={len(va_pairs)} mask_ratio={args.mask_ratio}")

    set_ubm_lora_trainable(stack.ubm, True)
    verify_ubm_lora_freeze_contract(stack.ubm, expect_lora_trainable=True)
    for p in stack.affine.parameters():
        p.requires_grad_(True)
    for p in stack.head.pool.parameters():
        p.requires_grad_(True)

    dec = MaskedEEGReconstructor(
        n_channels=stack.n_ch,
        n_times_tokens=stack.n_tm,
        n_eeg_samples=s71.N_EEG_SAMPLES,
        d_model=768,
        d_dec=128,
    ).to(device)

    params = (
        list(s71.lora_params(stack.ubm))
        + list(stack.affine.parameters())
        + list(stack.head.pool.parameters())
        + list(dec.parameters())
    )
    opt = torch.optim.AdamW(params, lr=float(args.pretrain_lr), weight_decay=0.01)
    max_ep = 1 if args.smoke else int(args.pretrain_max_epochs)
    bs = int(args.batch_size)
    rng = np.random.default_rng(int(args.train_seed))
    mask_gen = torch.Generator(device="cpu").manual_seed(int(args.train_seed) + 77)

    best_val = float("inf")
    best_ep = 0
    no_imp = 0
    history: list[dict[str, float]] = []

    def _run_pairs(pairs: list[tuple[int, int]], *, train: bool) -> float:
        if train:
            stack.ubm.train()
            stack.affine.train()
            stack.head.pool.train()
            dec.train()
            order = rng.permutation(len(pairs))
        else:
            stack.ubm.eval()
            stack.affine.eval()
            stack.head.pool.eval()
            dec.eval()
            order = np.arange(len(pairs))
        tot_loss = 0.0
        n_steps = 0
        limit_steps = int(args.smoke_steps) if args.smoke else None
        for start in range(0, len(order), bs):
            if limit_steps is not None and n_steps >= limit_steps:
                break
            chunk = [pairs[int(i)] for i in order[start : start + bs]]
            batch = {
                "subject_indices": [p[0] for p in chunk],
                "trial_rows": [p[1] for p in chunk],
            }
            x, pos, sidx = stack.fetch_train_batch(batch)
            mask = sample_time_mask(x.shape[0], x.shape[2], mask_ratio=float(args.mask_ratio), generator=mask_gen, device=device)
            x_masked = x.masked_fill(mask, 0.0)
            if train:
                opt.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(train):
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    tok = stack.encode(x_masked, pos, sidx)
                    pooled = stack.head.pool(tok)
                    x_hat = dec(tok, pooled)
                    loss = masked_eeg_mse_loss(x_hat.float(), x.float(), mask)
                if train:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
            tot_loss += float(loss.item())
            n_steps += 1
        return tot_loss / max(1, n_steps)

    for ep in range(1, max_ep + 1):
        tr_loss = _run_pairs(tr_pairs, train=True)
        va_loss = _run_pairs(va_pairs, train=False)
        history.append({"epoch": ep, "train_masked_mse": tr_loss, "val_masked_mse": va_loss})
        _log(f"7.6a pretrain ep{ep}/{max_ep}: train_mse={tr_loss:.5f} val_mse={va_loss:.5f}")
        if va_loss < best_val - 1e-5:
            best_val = va_loss
            best_ep = ep
            no_imp = 0
            s71.save_stage_checkpoint(ckpt_path, stack, {"stage": "7.6a_pretrain", "epoch": ep, "val_masked_mse": va_loss})
        else:
            no_imp += 1
            if no_imp >= int(args.pretrain_patience):
                _log(f"7.6a pretrain early stop at ep{ep} (best_ep={best_ep}, best_val={best_val:.5f})")
                break

    # Discard reconstruction decoder; reload best pretrained encoder + pool
    del dec
    s71.load_stage_checkpoint(ckpt_path, stack)
    return {
        "n_train_trials": len(tr_pairs),
        "n_val_trials": len(va_pairs),
        "mask_ratio": float(args.mask_ratio),
        "best_epoch": best_ep,
        "best_val_masked_mse": best_val,
        "history": history,
        "checkpoint_path": str(ckpt_path),
    }


def _aggregate_sem_macro(
    sem_sealed: Mapping[str, Mapping[str, Any]],
    train_subjects: Sequence[str],
) -> dict[str, dict[str, float]]:
    """Aggregate train-macro semantic metrics INCLUDING nested `clip_vith.std_pairwise_2way`."""
    train_sem_subs = [s for s in train_subjects if s in sem_sealed]
    sem_macro: dict[str, dict[str, float]] = {}
    for key in ("sealed512_single", "sealed512_averaged"):
        sem_macro[key] = {}
        for mk in ("std_pairwise_2way", "native_centered_cosine"):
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
    return sem_macro


def _eval_dev_select_spatial_cosine(
    stack: s71.NeuralStack,
    train_subjects: Sequence[str],
    sel_ids: Sequence[str],
    bank: Mapping[str, Any],
    scaler_s12: TargetStandardScaler,
) -> float:
    """First-trial centered native cosine of `l12_spatial` on `dev_select` (train-macro)."""
    per_subj: list[float] = []
    for subj in train_subjects:
        by_id = stack.rows[subj].sel_by_id
        present = [i for i in sel_ids if i in by_id and i in bank["id_to_idx"]]
        if not present:
            continue
        row_idxs = [by_id[i][0] for i in present]
        pred_std = stack.predict_rows(subj, "val_multirep_x", row_idxs, batch_size=256)["spatial"].reshape(len(row_idxs), -1)
        pred_nat = scaler_s12.inverse_transform(pred_std).float().cpu()
        gt_nat = bank["l12_spatial_4x4"][[bank["id_to_idx"][i] for i in present]].float().flatten(1).cpu()
        gt_mu = gt_nat.mean(dim=0, keepdim=True)
        cos_s = float(F.cosine_similarity(pred_nat - gt_mu, gt_nat - gt_mu, dim=1, eps=1e-8).mean().item())
        per_subj.append(cos_s)
    if not per_subj:
        raise RuntimeError("No dev_select spatial predictions evaluated across train_subjects")
    return float(np.mean(per_subj))


def _split_option_a_head_params(head: torch.nn.Module) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    """Partition `UnifiedBaseDualHead` + Option A head parameters with zero overlap/omission."""
    new_aux: list[torch.nn.Parameter] = []
    retarget_global: list[torch.nn.Parameter] = []
    shared_clip: list[torch.nn.Parameter] = []
    for name, p in head.named_parameters():
        if name.startswith(("l12_spatial.", "l06_global_proj.", "l06_spatial.")):
            new_aux.append(p)
        elif name.startswith(("clip_proj.", "reg_proj.")):
            retarget_global.append(p)
        else:
            shared_clip.append(p)
    total = len(new_aux) + len(retarget_global) + len(shared_clip)
    expected = len(list(head.parameters()))
    if total != expected or not new_aux or not retarget_global or not shared_clip:
        raise RuntimeError(
            f"Option A head param partition mismatch: new_aux={len(new_aux)} "
            f"retarget_global={len(retarget_global)} shared_clip={len(shared_clip)} expected={expected}"
        )
    return new_aux, retarget_global, shared_clip


def main() -> None:
    t0 = time.time()
    args = parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    thread_env = {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
    _log(f"device={device} gpu={gpu_name} threads(torch)={torch.get_num_threads()} env={thread_env}")

    out_root = args.output_dir
    if args.repair_76b and out_root == Path("/workspace/things-eeg2/stage7_6"):
        out_root = Path("/workspace/things-eeg2/stage7_6b_repair")
    run_dir = (out_root / "smoke" / "run") if args.smoke else (out_root / "run")
    run_dir.mkdir(parents=True, exist_ok=True)
    s72_run_dir = Path(args.s72_dir) / "run"

    # 1. Canonical splits & sealed cohort manifest
    canon = reconstruct_canonical_stage71_splits(args.sub01_s5_neuro_cache_json, split_seed=int(args.split_seed))
    if args.repair_76b:
        sealed_name = "sealed_512d"
        sealed_pack = build_stage76b_repair_sealed_512d_ids(
            cohort_json=args.cohort_json,
            sub01_s5_neuro_cache_json=args.sub01_s5_neuro_cache_json,
            split_seed=int(args.split_seed),
        )
        write_json(run_dir / "sealed_512d_manifest.json", sealed_pack)
        sealed_ids_full = list(sealed_pack["sealed_512d_ids"])
        grid_12_full = list(sealed_pack["sealed_cohort_12d_ids"])
        remaining_after = int(sealed_pack["remaining_after_512d"])
        sealed_digest_short = sealed_pack["digests"]["sealed_512d"][:12]
    else:
        sealed_name = "sealed_512c"
        sealed_pack = build_stage76_sealed_512c_ids(
            cohort_json=args.cohort_json,
            sub01_s5_neuro_cache_json=args.sub01_s5_neuro_cache_json,
            split_seed=int(args.split_seed),
        )
        write_json(run_dir / "sealed_512c_manifest.json", sealed_pack)
        sealed_ids_full = list(sealed_pack["sealed_512c_ids"])
        grid_12_full = list(sealed_pack["sealed_cohort_12c_ids"])
        remaining_after = int(sealed_pack["remaining_after_512c"])
        sealed_digest_short = sealed_pack["digests"]["sealed_512c"][:12]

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

    if args.repair_76b and args.smoke:
        # ZERO sealed_512d touch in smoke mode: use already-public verify_512[:16]
        vpack_smoke = build_stage68_verify_512_ids(
            cohort_json=args.cohort_json,
            sub01_s5_neuro_cache_json=args.sub01_s5_neuro_cache_json,
            split_seed=int(args.split_seed),
        )
        cohort = list(vpack_smoke["verify_512_ids"][:16])
        grid_12_ids = list(cohort[:4])
    else:
        cohort = list(sealed_ids_full[:16] if args.smoke else sealed_ids_full)
        grid_12_ids = list(grid_12_full[:4] if args.smoke else grid_12_full)
    sel_eval_ids = sel_ids[:64] if args.smoke else sel_ids
    _log(
        f"Stage {'7.6b-repair' if args.repair_76b else '7.6'} | {sealed_name}={sealed_digest_short} "
        f"pool={sealed_pack['candidate_pool_n']} remaining={remaining_after} smoke={args.smoke} "
        f"eval_cohort_n={len(cohort)}"
    )

    # 2. Load image paths + EEG caches
    s705_args = argparse.Namespace(
        s70_dir=args.s70_dir,
        neuro_cache_dir=args.neuro_cache_dir,
        cache_tag=args.cache_tag,
        sub01_s5_neuro_cache_json=args.sub01_s5_neuro_cache_json,
        things_root=args.things_root,
        split_seed=args.split_seed,
        k_per_electrode=args.k_per_electrode,
    )
    _, image_paths, _, _ = s705._load_subject_splits_and_ubm_designs(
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

    # 3. Load Stage 7.2 bank, CLIP bank, mu_rgb, and L06 spatial cache
    bank = load_stage71_base_bank(
        Path(args.s72_dir) / "base_bank" / "base_bank_manifest.json",
        load_l02=False, load_l06=True, load_l12=True, load_native_cohort=False,
    )
    clip_bank = build_or_load_stage72_clip_bank(
        required_image_ids=bank["image_ids"],
        atm_train_pt=args.atm_train_pt,
        cache_dir=Path(args.s72_dir) / "stage7_2_clip_bank",
        image_paths=image_paths,
        device=device,
    )
    scaler6 = TargetStandardScaler.fit(
        bank["l06_global"][[bank["id_to_idx"][i] for i in readout_train_ids if i in bank["id_to_idx"]]]
    )
    scaler12 = TargetStandardScaler.fit(
        bank["l12_global"][[bank["id_to_idx"][i] for i in readout_train_ids if i in bank["id_to_idx"]]]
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

    # =========================================================================
    # SUB-STAGE 7.6a: Masked EEG pretraining (train_fit only) -> dev_select diagnostic
    # =========================================================================
    dir_76a = run_dir / "76a_pretrain"
    diag_76a_path = dir_76a / "stage7_6a_diagnostic.json"
    if args.repair_76b:
        prior_76a = Path("/workspace/things-eeg2/stage7_6/run/76a_pretrain/stage7_6a_diagnostic.json")
        if prior_76a.is_file():
            diag_76a = json.loads(prior_76a.read_text(encoding="utf-8"))
        else:
            diag_76a = {
                "note": "Skipped in --repair-76b (7.6a already negative on dev_select: DINO L06 2-way 0.7807 vs 0.8042, cos 0.1978 vs 0.2278, CLIP ViT-H 0.7585 vs 0.7853)",
                "decision": {"use_pretrained_encoder": False},
            }
        _log("7.6b-repair: skipping 7.6a (already negative on dev_select); initializing from stage7_2_locked")
    elif diag_76a_path.is_file() and not args.smoke:
        diag_76a = json.loads(diag_76a_path.read_text(encoding="utf-8"))
        _log(f"7.6a resumed: use_pretrained={diag_76a['decision']['use_pretrained_encoder']}")
    else:
        stack_pre = s73._build_fresh_stack_from_s67(args=args, store=store, rows=rows, train_subjects=train_subjects, device=device)
        pre_meta = _run_76a_pretraining(
            stack=stack_pre, train_subjects=train_subjects, train_fit_ids=tr_ids,
            args=args, out_dir=dir_76a, device=device,
        )
        # Transfer into Stage 7.2 head set (L06 targets, lambda_clip=0.25) and evaluate on dev_select
        clip_loss_a = ClipLoss(norm_kind="y", temperature=False, symmetric=False).to(device)
        reg_loss_a = CanonicalDINOLoss().to(device)
        clip_vith_loss_a = ClipLoss(norm_kind="y", temperature=False, symmetric=False).to(device)
        clip_kw_a = {
            "clip_bank": clip_bank, "scaler_clip": scaler_clip, "clip_vith_loss_mod": clip_vith_loss_a,
            "lambda_clip": float(args.lambda_clip), "lambda_clip_cosine": float(args.lambda_clip_cosine),
        }
        # C1 (heads only, LoRA frozen)
        set_ubm_lora_trainable(stack_pre.ubm, False)
        freeze_module(stack_pre.ubm.backbone)
        for p in stack_pre.affine.parameters():
            p.requires_grad_(False)
        stack_pre.affine.eval()
        c1_a = s71.train_stage(
            stage="76a_C1", stack=stack_pre, train_subjects=train_subjects,
            readout_train_ids=readout_train_ids, sel_ids=sel_eval_ids, bank=bank,
            scaler6=scaler6, scaler2=None, clip_loss=clip_loss_a, reg_loss=reg_loss_a,
            param_groups=[{"params": list(stack_pre.head.parameters()) + list(reg_loss_a.parameters()), "lr": 3e-4, "weight_decay": 0.01}],
            lora_trainable=False, max_epochs=1 if args.smoke else int(args.c1_max_epochs),
            patience=int(args.c1_patience), warmup_frac=0.0, out_dir=dir_76a / "c1", args=args, device=device, **clip_kw_a,
        )
        c1_a_sel = select_posthoc_guarded_checkpoint(list(c1_a["history"]))
        s71.load_stage_checkpoint(Path(c1_a_sel["selected_row"]["checkpoint_path"]), stack_pre)
        # C2 (heads + LoRA + affine)
        set_ubm_lora_trainable(stack_pre.ubm, True)
        verify_ubm_lora_freeze_contract(stack_pre.ubm, expect_lora_trainable=True)
        for p in stack_pre.affine.parameters():
            p.requires_grad_(True)
        c2_a = s71.train_stage(
            stage="76a_C2", stack=stack_pre, train_subjects=train_subjects,
            readout_train_ids=readout_train_ids, sel_ids=sel_eval_ids, bank=bank,
            scaler6=scaler6, scaler2=None, clip_loss=clip_loss_a, reg_loss=reg_loss_a,
            param_groups=[
                {"params": list(stack_pre.head.parameters()) + list(reg_loss_a.parameters()), "lr": 1e-4, "weight_decay": 0.01},
                {"params": s71.lora_params(stack_pre.ubm), "lr": 1e-4, "weight_decay": 0.01},
                {"params": list(stack_pre.affine.parameters()), "lr": 5e-5, "weight_decay": 0.0},
            ],
            lora_trainable=True, max_epochs=1 if args.smoke else int(args.c2_max_epochs),
            patience=int(args.c2_patience), warmup_frac=0.05, out_dir=dir_76a / "c2", args=args, device=device, **clip_kw_a,
        )
        sel_a = select_posthoc_guarded_checkpoint(list(c1_a["history"]) + list(c2_a["history"]))["selected_row"]
        # Compare against Stage 7.2 locked on dev_select (0.804157 2-way, 0.227780 native cos from 7.3c)
        dec_76a = decide_76a_use_pretrained(
            pretrain_dev_2way=float(sel_a["dev_select_single_std_pairwise_2way"]),
            baseline_dev_2way=0.8041566312563687,
            pretrain_dev_cos=float(sel_a["dev_select_single_native_centered_cosine"]),
            baseline_dev_cos=0.22777976095676422,
        )
        diag_76a = {
            "pretrain": pre_meta,
            "dev_select_selected": {
                "stage": sel_a["stage"],
                "epoch": int(sel_a["epoch"]),
                "dev_select_single_2way": float(sel_a["dev_select_single_std_pairwise_2way"]),
                "dev_select_single_native_cos": float(sel_a["dev_select_single_native_centered_cosine"]),
                "dev_select_single_clip_vith_2way": float(sel_a.get("dev_select_single_clip_vith_std_pairwise_2way", -1.0)),
            },
            "baseline_72_dev_select": {"single_2way": 0.8041566312563687, "single_native_cos": 0.22777976095676422},
            "decision": dec_76a,
        }
        write_json(diag_76a_path, diag_76a)
        _log(
            f"7.6a dev_select: 2w={sel_a['dev_select_single_std_pairwise_2way']:.4f} "
            f"cos={sel_a['dev_select_single_native_centered_cosine']:.4f} -> "
            f"use_pretrained={dec_76a['use_pretrained_encoder']}"
        )
        del stack_pre
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    use_pretrained = bool(diag_76a["decision"]["use_pretrained_encoder"])

    # =========================================================================
    # SUB-STAGE 7.6b: Option A multi-depth heads (w_aux=0.15) -> sealed_512c
    # =========================================================================
    rae_base = RecoveryRAE("base", device=str(device)).load()
    l06_cache = args.s74d_dir / "bank" / "l06_spatial_4x4.safetensors"
    if not l06_cache.is_file():
        l06_cache = run_dir / "bank" / "l06_spatial_4x4.safetensors"
    l06_s_pack = extract_l06_spatial_4x4(
        rae_base=rae_base,
        image_paths=image_paths,
        image_ids=bank["image_ids"],
        train_fit_ids=tr_ids,
        cache_path=l06_cache,
        device=device,
    )
    bank_l12 = make_direct_l12_target_bank_view(bank)
    bank_l12["l06_spatial_4x4"] = l06_s_pack

    rt_idx = [bank["id_to_idx"][i] for i in readout_train_ids if i in bank["id_to_idx"]]
    scaler_s12 = TargetStandardScaler.fit(bank["l12_spatial_4x4"][rt_idx].reshape(len(rt_idx), -1))
    scaler_s06 = TargetStandardScaler.fit(bank_l12["l06_spatial_4x4"][rt_idx].reshape(len(rt_idx), -1))

    # Build 7.6b stack initialized from 7.6a pretrained encoder OR Stage 7.2 locked encoder
    stack_b = s73._build_fresh_stack_from_s67(args=args, store=store, rows=rows, train_subjects=train_subjects, device=device)
    init_ckpt = Path(diag_76a["pretrain"]["checkpoint_path"]) if use_pretrained else (s72_run_dir / "selected_reconstruction.pt")
    s71.load_stage_checkpoint(init_ckpt, stack_b)
    attach_direct_l12_heads(stack_b.head)
    stack_b.head.to(device)
    _log(f"7.6b initialized from {'7.6a_pretrained' if use_pretrained else 'stage7_2_locked'} ({init_ckpt.name}); w_aux={args.w_aux}")

    extra_fn = make_direct_l12_extra_loss(
        bank_l12, scaler_s12=scaler_s12, scaler_aux_g=scaler6, scaler_s06=scaler_s06,
        device=device, w_s12=float(args.w_s12), w_aux=float(args.w_aux),
    )
    clip_loss_b = ClipLoss(norm_kind="y", temperature=False, symmetric=False).to(device)
    reg_loss_b = CanonicalDINOLoss().to(device)
    clip_vith_loss_b = ClipLoss(norm_kind="y", temperature=False, symmetric=False).to(device)
    clip_kw_b = {
        "clip_bank": clip_bank, "scaler_clip": scaler_clip, "clip_vith_loss_mod": clip_vith_loss_b,
        "lambda_clip": float(args.lambda_clip), "lambda_clip_cosine": float(args.lambda_clip_cosine),
        "extra_loss_fn": extra_fn,
    }

    dir_76b = run_dir / "76b_multidepth"
    training_history_summary: dict[str, Any] = {}
    if args.repair_76b:
        # Phase 1: 3-epoch head warmup (encoder frozen, STRICTLY EXCLUDED from final selection)
        # Warms up randomly initialized l12_spatial / l06_spatial / l06_global_proj before unfreezing LoRA.
        new_aux_p, retarget_g_p, shared_clip_p = _split_option_a_head_params(stack_b.head)
        set_ubm_lora_trainable(stack_b.ubm, False)
        freeze_module(stack_b.ubm.backbone)
        for p in stack_b.affine.parameters():
            p.requires_grad_(False)
        stack_b.affine.eval()
        warmup_ep = 1 if args.smoke else int(args.repair_warmup_epochs)
        c1_b = s71.train_stage(
            stage="76b_repair_warmup", stack=stack_b, train_subjects=train_subjects,
            readout_train_ids=readout_train_ids, sel_ids=sel_eval_ids, bank=bank_l12,
            scaler6=scaler12, scaler2=None, clip_loss=clip_loss_b, reg_loss=reg_loss_b,
            param_groups=[
                {"params": new_aux_p, "lr": 3e-4, "weight_decay": 0.01},
                {"params": retarget_g_p + list(reg_loss_b.parameters()), "lr": 1e-4, "weight_decay": 0.01},
                {"params": shared_clip_p, "lr": 3e-5, "weight_decay": 0.01},
            ],
            lora_trainable=False, max_epochs=warmup_ep,
            patience=warmup_ep + 10, warmup_frac=0.0, out_dir=dir_76b / "warmup", args=args, device=device, **clip_kw_b,
        )
        # Hand final warmup epoch directly into trainable-encoder C2 (do NOT select from warmup!)
        last_warm = c1_b["history"][-1]
        s71.load_stage_checkpoint(Path(last_warm["checkpoint_path"]), stack_b)
        _log(
            f"7.6b-repair warmup complete ({len(c1_b['history'])} ep, encoder frozen, excluded from selection); "
            f"starting trainable-encoder C2 from warmup ep{last_warm['epoch']}"
        )

        # Phase 2: Main trainable-encoder multi-depth training (UBM LoRA + subject affine + all heads)
        set_ubm_lora_trainable(stack_b.ubm, True)
        verify_ubm_lora_freeze_contract(stack_b.ubm, expect_lora_trainable=True)
        for p in stack_b.affine.parameters():
            p.requires_grad_(True)
        c2_max = 2 if args.smoke else int(args.repair_c2_max_epochs)
        c2_pat = int(args.repair_c2_patience)
        c2_b = s71.train_stage(
            stage="76b_repair_C2", stack=stack_b, train_subjects=train_subjects,
            readout_train_ids=readout_train_ids, sel_ids=sel_eval_ids, bank=bank_l12,
            scaler6=scaler12, scaler2=None, clip_loss=clip_loss_b, reg_loss=reg_loss_b,
            param_groups=[
                {"params": new_aux_p, "lr": 2e-4, "weight_decay": 0.01},
                {"params": retarget_g_p + shared_clip_p + list(reg_loss_b.parameters()), "lr": 1e-4, "weight_decay": 0.01},
                {"params": s71.lora_params(stack_b.ubm), "lr": 1e-4, "weight_decay": 0.01},
                {"params": list(stack_b.affine.parameters()), "lr": 5e-5, "weight_decay": 0.0},
            ],
            lora_trainable=True, max_epochs=c2_max,
            patience=c2_pat, warmup_frac=0.05, out_dir=dir_76b / "c2", args=args, device=device, **clip_kw_b,
        )
        # Evaluate dev_select spatial cosine on EVERY trainable-encoder C2 epoch (zero sealed touch)
        c2_enriched: list[dict[str, Any]] = []
        for row in c2_b["history"]:
            r_copy = dict(row)
            s71.load_stage_checkpoint(Path(r_copy["checkpoint_path"]), stack_b)
            s_cos = _eval_dev_select_spatial_cosine(stack_b, train_subjects, sel_eval_ids, bank, scaler_s12)
            r_copy["lora_trainable"] = True
            r_copy["dev_select_single_spatial_centered_cosine"] = float(s_cos)
            r_copy["dev_select_combined_l12_cosine"] = float(r_copy["dev_select_single_native_centered_cosine"]) + float(s_cos)
            _log(
                f"76b_repair_C2 ep{r_copy['epoch']:02d} dev_select: "
                f"2w={r_copy['dev_select_single_std_pairwise_2way']:.4f} "
                f"g_cos={r_copy['dev_select_single_native_centered_cosine']:.4f} "
                f"s_cos={s_cos:.4f} comb={r_copy['dev_select_combined_l12_cosine']:.4f} "
                f"clip_vith={r_copy.get('dev_select_single_clip_vith_std_pairwise_2way', -1.0):.4f} "
                f"trainable={r_copy.get('trainable_params')}"
            )
            c2_enriched.append(r_copy)
        write_json(dir_76b / "c2" / "history_enriched.json", c2_enriched)

        sel_pack = select_stage76b_repair_checkpoint(c2_enriched)
        sel_b = sel_pack["selected_row"]
        s71.load_stage_checkpoint(Path(sel_b["checkpoint_path"]), stack_b)
        s71.save_stage_checkpoint(
            run_dir / "selected_76b.pt",
            stack_b,
            {
                "stage": sel_b["stage"],
                "epoch": int(sel_b["epoch"]),
                "lora_trainable": True,
                "trainable_params": int(sel_b.get("trainable_params", 0)),
                "dev_select_single_std_pairwise_2way": float(sel_b["dev_select_single_std_pairwise_2way"]),
                "dev_select_single_native_centered_cosine": float(sel_b["dev_select_single_native_centered_cosine"]),
                "dev_select_single_spatial_centered_cosine": float(sel_b["dev_select_single_spatial_centered_cosine"]),
                "dev_select_combined_l12_cosine": float(sel_b["dev_select_combined_l12_cosine"]),
                "dev_select_single_clip_vith_std_pairwise_2way": float(sel_b["dev_select_single_clip_vith_std_pairwise_2way"]),
            },
        )
        _log(
            f"7.6b-repair selected (C2-only, lora_trainable=True): {sel_b['stage']} ep{sel_b['epoch']} "
            f"l12_2w={sel_b['dev_select_single_std_pairwise_2way']:.4f} "
            f"g_cos={sel_b['dev_select_single_native_centered_cosine']:.4f} "
            f"s_cos={sel_b['dev_select_single_spatial_centered_cosine']:.4f} "
            f"clip_vith_2w={sel_b['dev_select_single_clip_vith_std_pairwise_2way']:.4f}"
        )
        training_history_summary = {
            "warmup_epochs": [
                {
                    "stage": r["stage"],
                    "epoch": int(r["epoch"]),
                    "lora_trainable": False,
                    "trainable_params": int(r.get("trainable_params", 0)),
                    "dev_select_single_2way": float(r["dev_select_single_std_pairwise_2way"]),
                    "dev_select_single_native_cos": float(r["dev_select_single_native_centered_cosine"]),
                    "dev_select_single_clip_vith_2way": float(r.get("dev_select_single_clip_vith_std_pairwise_2way", -1.0)),
                }
                for r in c1_b["history"]
            ],
            "c2_trainable_encoder_epochs": [
                {
                    "stage": r["stage"],
                    "epoch": int(r["epoch"]),
                    "lora_trainable": True,
                    "trainable_params": int(r.get("trainable_params", 0)),
                    "dev_select_single_2way": float(r["dev_select_single_std_pairwise_2way"]),
                    "dev_select_single_native_cos": float(r["dev_select_single_native_centered_cosine"]),
                    "dev_select_single_spatial_cos": float(r["dev_select_single_spatial_centered_cosine"]),
                    "dev_select_combined_l12_cos": float(r["dev_select_combined_l12_cosine"]),
                    "dev_select_single_clip_vith_2way": float(r["dev_select_single_clip_vith_std_pairwise_2way"]),
                }
                for r in c2_enriched
            ],
            "selection": {
                "rule": "c2_only_trainable_encoder_guarded_global_plus_spatial_cosine",
                "selected_stage": sel_b["stage"],
                "selected_epoch": int(sel_b["epoch"]),
                "lora_trainable": True,
                "trainable_params": int(sel_b.get("trainable_params", 0)),
                "clip_guard_applied": bool(sel_pack["clip_guard_applied"]),
                "guards": sel_pack["guards"],
            },
        }
    else:
        # Original Stage 7.6b path (kept for reproducibility)
        set_ubm_lora_trainable(stack_b.ubm, False)
        freeze_module(stack_b.ubm.backbone)
        for p in stack_b.affine.parameters():
            p.requires_grad_(False)
        stack_b.affine.eval()
        c1_b = s71.train_stage(
            stage="76b_C1", stack=stack_b, train_subjects=train_subjects,
            readout_train_ids=readout_train_ids, sel_ids=sel_eval_ids, bank=bank_l12,
            scaler6=scaler12, scaler2=None, clip_loss=clip_loss_b, reg_loss=reg_loss_b,
            param_groups=[{"params": list(stack_b.head.parameters()) + list(reg_loss_b.parameters()), "lr": 3e-4, "weight_decay": 0.01}],
            lora_trainable=False, max_epochs=1 if args.smoke else int(args.c1_max_epochs),
            patience=int(args.c1_patience), warmup_frac=0.0, out_dir=dir_76b / "c1", args=args, device=device, **clip_kw_b,
        )
        c1_b_sel = select_posthoc_guarded_checkpoint(list(c1_b["history"]))
        s71.load_stage_checkpoint(Path(c1_b_sel["selected_row"]["checkpoint_path"]), stack_b)

        set_ubm_lora_trainable(stack_b.ubm, True)
        verify_ubm_lora_freeze_contract(stack_b.ubm, expect_lora_trainable=True)
        for p in stack_b.affine.parameters():
            p.requires_grad_(True)
        c2_b = s71.train_stage(
            stage="76b_C2", stack=stack_b, train_subjects=train_subjects,
            readout_train_ids=readout_train_ids, sel_ids=sel_eval_ids, bank=bank_l12,
            scaler6=scaler12, scaler2=None, clip_loss=clip_loss_b, reg_loss=reg_loss_b,
            param_groups=[
                {"params": list(stack_b.head.parameters()) + list(reg_loss_b.parameters()), "lr": 1e-4, "weight_decay": 0.01},
                {"params": s71.lora_params(stack_b.ubm), "lr": 1e-4, "weight_decay": 0.01},
                {"params": list(stack_b.affine.parameters()), "lr": 5e-5, "weight_decay": 0.0},
            ],
            lora_trainable=True, max_epochs=1 if args.smoke else int(args.c2_max_epochs),
            patience=int(args.c2_patience), warmup_frac=0.05, out_dir=dir_76b / "c2", args=args, device=device, **clip_kw_b,
        )
        sel_b = select_posthoc_guarded_checkpoint(list(c1_b["history"]) + list(c2_b["history"]))["selected_row"]
        s71.load_stage_checkpoint(Path(sel_b["checkpoint_path"]), stack_b)
        s71.save_stage_checkpoint(run_dir / "selected_76b.pt", stack_b, {"stage": sel_b["stage"], "epoch": int(sel_b["epoch"])})
        _log(
            f"7.6b selected: {sel_b['stage']} ep{sel_b['epoch']} "
            f"l12_2w={sel_b['dev_select_single_std_pairwise_2way']:.4f} "
            f"clip_vith_2w={sel_b.get('dev_select_single_clip_vith_std_pairwise_2way', -1.0):.4f}"
        )

    # Calibrate 7.6b global & spatial amplitude on mapper_holdout first-trial
    subj_img_to_trials = {s: stack_b.rows[s].train_img_to_trials for s in train_subjects if s in stack_b.rows}
    obs_g = collect_mapper_holdout_observations(
        train_subjects=train_subjects, mapper_holdout_ids=mapper_holdout_ids,
        subj_train_img_to_trials=subj_img_to_trials,
        predict_rows_fn=lambda s, idxs: stack_b.predict_rows(s, "train_x", idxs, batch_size=256)["reg"],
        inverse_transform_fn=scaler12.inverse_transform, mode="first_trial",
    )
    obs_s = collect_mapper_holdout_observations(
        train_subjects=train_subjects, mapper_holdout_ids=mapper_holdout_ids,
        subj_train_img_to_trials=subj_img_to_trials,
        predict_rows_fn=lambda s, idxs: stack_b.predict_rows(s, "train_x", idxs, batch_size=256)["spatial"].reshape(len(idxs), -1),
        inverse_transform_fn=scaler_s12.inverse_transform, mode="first_trial",
    )
    if obs_g["image_ids"] != obs_s["image_ids"]:
        raise RuntimeError("holdout observation order differs between global and spatial calibration")
    idx_cal_m = [bank["id_to_idx"][i] for i in obs_g["image_ids"]]
    cal_g = calibrate_direct_l12_global_scale(
        pred_l12_global=obs_g["pred_sem"], gt_l12_global=bank["l12_global"][idx_cal_m],
        sample_weights=obs_g["sample_weights"],
    )
    cal_s = calibrate_direct_l12_global_scale(
        pred_l12_global=obs_s["pred_sem"], gt_l12_global=bank["l12_spatial_4x4"][idx_cal_m].float().flatten(1),
        sample_weights=obs_s["sample_weights"],
    )
    b_g_scale = float(args.g_frac) * float(cal_g["global_scale_uncapped"])
    b_s_scale = float(args.s_frac) * float(cal_s["global_scale_uncapped"])
    _log(f"7.6b calibration: g_scale={b_g_scale:.4f} (cos={cal_g['centered_cosine']:.4f}) s_scale={b_s_scale:.4f} (cos={cal_s['centered_cosine']:.4f})")

    # Load frozen decoder + ConvNeXt + Stage 7.2 locked baseline
    dit, stat, _ = load_rae_base_dit_and_stats(args.dit_cache_dir, device=device, dit_subpath=args.dit_subpath)
    freeze_module(dit)
    if getattr(rae_base, "model", None) is not None:
        freeze_module(rae_base.model)
    dit.eval()
    compat = verify_base_rae_dit_compatibility(rae_base, stat, s71.load_gt_rgb_256(image_paths, cohort[:8]), device=device)
    decoder = s71.BaseDecoder(rae_base, dit, stat, bool(compat["rae_already_dit_normalized"]), device)
    cn_eval = ConvNeXtEvaluator(device=device)

    mapper_72 = GlobalToSpatialBaseMapper.load(s72_run_dir / "phase_d" / "mapper")
    pos_mean = mapper_72.train_position_mean

    # Mandatory dev_calib-128 ceiling gate: global-only, L12 spatial-only, L06 spatial-only, combined
    dev_calib_ids = list(cal_ids[: (16 if args.smoke else 128)])
    idx_dc = [bank["id_to_idx"][i] for i in dev_calib_ids]
    gt_dc_rgb = s71.load_gt_rgb_256(image_paths, dev_calib_ids)
    gt_dc_cn = cn_eval.encode_rgb_tensors(gt_dc_rgb)
    gt_dc_g = bank["l12_global"][idx_dc].float()
    gt_dc_s12 = bank["l12_spatial_4x4"][idx_dc].float()
    gt_dc_s06 = bank_l12["l06_spatial_4x4"][idx_dc].float()
    zeros_g = torch.zeros_like(gt_dc_g)
    zeros_s = torch.zeros_like(gt_dc_s12)

    def _ceil_score(g_t: torch.Tensor, s_t: torch.Tensor, gs: float, ss: float) -> float:
        z = reconstruct_native_base_latent(g_t, s_t, pos_mean, global_scale=gs, spatial_scale=ss)
        rgb = decoder.decode(z, strength=float(args.strength), seed=int(args.seeds[0]))
        m, _, _ = score_decoded_images_stage71(rgb, gt_dc_rgb, mu_rgb, gt_dc_cn, dev_calib_ids, cn_eval)
        return float(m["convnext_2way"])

    c_glob = _ceil_score(gt_dc_g, zeros_s, 1.0, 0.0)
    c_s12 = _ceil_score(zeros_g, gt_dc_s12, 0.0, 1.0)
    c_s06 = _ceil_score(zeros_g, gt_dc_s06, 0.0, 1.0)
    c_comb = _ceil_score(gt_dc_g, gt_dc_s12, 1.0, 1.0)
    gate = evaluate_stage76b_ceiling_gate(
        global_only_c2w=c_glob, l12_spatial_only_c2w=c_s12, l06_spatial_only_c2w=c_s06, combined_c2w=c_comb
    )
    write_json(run_dir / "dev_calib_128_ceiling.json", {"n_images": len(dev_calib_ids), "ids_digest": digest(dev_calib_ids), "gate": gate})
    _log(
        f"dev_calib-128 CEILINGS @s={args.strength}: global={c_glob:.4f} l12_spatial={c_s12:.4f} "
        f"l06_spatial={c_s06:.4f} combined={c_comb:.4f} -> gate={gate['tier']}"
    )
    if gate["stop_before_sealed"]:
        _log("HARD STOP: global-only ceiling < 0.75. Aborting before sealed_512c.")
        return

    # Load frozen Stage 7.2 locked stack for sealed_512c comparator
    stack_72 = s73._build_fresh_stack_from_s67(args=args, store=store, rows=rows, train_subjects=train_subjects, device=device)
    s71.load_stage_checkpoint(s72_run_dir / "selected_reconstruction.pt", stack_72)
    freeze_module(stack_72.ubm.backbone)
    freeze_module(stack_72.affine)
    freeze_module(stack_72.head)

    gt_rgb = s71.load_gt_rgb_256(image_paths, cohort)
    gt_cn = cn_eval.encode_rgb_tensors(gt_rgb)
    oracle_z = s73._ensure_native_16x16_cache(
        rae_base=rae_base, image_paths=image_paths, image_ids=cohort,
        cache_path=run_dir / f"{sealed_name}_native.safetensors", device=device,
    )
    units_dir = run_dir / "sealed_eval_units"
    units_dir.mkdir(parents=True, exist_ok=True)

    r_amp = mapper_72.metadata["amplitude_calibration"]
    r_g_scale = float(args.g_frac) * float(r_amp["global_scale_uncapped"])
    r_s_scale = float(args.s_frac) * float(r_amp["spatial_scale_uncapped"])

    # 1) Stage 7.2 locked on sealed_512c
    eval_72 = s73._eval_mapper_on_sealed_cohort(
        tag="ridge_72_locked", args=args, stack=stack_72, decoder=decoder, mapper=mapper_72,
        scaler6=scaler6, bank=bank, gt=gt_rgb, gt_cn=gt_cn, oracle_z=oracle_z, mu_rgb=mu_rgb,
        cn_eval=cn_eval, cohort=cohort, g_scale=r_g_scale, s_scale=r_s_scale,
        strength=float(args.strength), units_dir=units_dir, grid_subject=train_subjects[0],
    )

    # 2) Stage 7.6b combined on sealed_512c
    readout_b = DirectL12Readout(
        scaler_g=scaler12, scaler_s=scaler_s12, train_position_mean=pos_mean,
        metadata={"n_observations": int(obs_g["n_observations"]), "best_global_alpha": 0.0, "best_spatial_alpha": 0.0},
    )
    eval_76b = s73._eval_mapper_on_sealed_cohort(
        tag="stage76b_combined", args=args, stack=stack_b, decoder=decoder, mapper=readout_b,
        scaler6=scaler12, bank=bank_l12, gt=gt_rgb, gt_cn=gt_cn, oracle_z=oracle_z, mu_rgb=mu_rgb,
        cn_eval=cn_eval, cohort=cohort, g_scale=b_g_scale, s_scale=b_s_scale,
        strength=float(args.strength), units_dir=units_dir, grid_subject=train_subjects[0],
        latent_fn=lambda subj, by_id, ids, mode, g, s: readout_b.latent(stack_b, subj, by_id, ids, mode=mode, global_scale=g, spatial_scale=s),
    )

    # 3) Separate global-only & spatial-only ConvNeXt diagnostics on sealed_512c (first-trial locked, 1st seed)
    seed0 = int(args.seeds[0])
    glob_only_c2w: dict[str, float] = {}
    spat_only_c2w: dict[str, float] = {}
    for subj in train_subjects:
        by_id = stack_b.rows[subj].ev_by_id
        z_g = readout_b.latent(stack_b, subj, by_id, cohort, mode="first", global_scale=b_g_scale, spatial_scale=0.0)
        z_s = readout_b.latent(stack_b, subj, by_id, cohort, mode="first", global_scale=0.0, spatial_scale=b_s_scale)
        mg, _, _ = score_decoded_images_stage71(decoder.decode(z_g, strength=float(args.strength), seed=seed0), gt_rgb, mu_rgb, gt_cn, cohort, cn_eval)
        ms, _, _ = score_decoded_images_stage71(decoder.decode(z_s, strength=float(args.strength), seed=seed0), gt_rgb, mu_rgb, gt_cn, cohort, cn_eval)
        glob_only_c2w[subj] = float(mg["convnext_2way"])
        spat_only_c2w[subj] = float(ms["convnext_2way"])
    component_diag = {
        "l12_global_only_first_locked_macro_c2w": float(np.mean(list(glob_only_c2w.values()))),
        "l12_spatial_only_first_locked_macro_c2w": float(np.mean(list(spat_only_c2w.values()))),
        "combined_first_locked_macro_c2w": float(eval_76b["summary"]["neural_first_locked"]["train_macro"]["convnext_2way"]),
        "per_subject_global_only": glob_only_c2w,
        "per_subject_spatial_only": spat_only_c2w,
    }
    _log(
        f"7.6b {sealed_name} components: global_only={component_diag['l12_global_only_first_locked_macro_c2w']:.4f} "
        f"spatial_only={component_diag['l12_spatial_only_first_locked_macro_c2w']:.4f} "
        f"combined={component_diag['combined_first_locked_macro_c2w']:.4f}"
    )

    # 4) Semantic + CLIP ViT-H on sealed_512c (BOTH 7.2 locked AND 7.6b, strict nested extraction)
    gal_q = sorted(set(ev_ids))
    sem_72: dict[str, Any] = {}
    sem_76b: dict[str, Any] = {}
    for subj in train_subjects + transfer_subjects:
        sem_72[subj] = {}
        sem_76b[subj] = {}
        for mode, key in (("first", "sealed512_single"), ("avg", "sealed512_averaged")):
            sem_72[subj][key] = s71.semantic_metrics(
                stack_72, subj, "val_multirep_x", stack_72.rows[subj].ev_by_id, cohort,
                mode=mode, bank=bank, scaler6=scaler6, gallery_ids=gal_q,
                clip_bank=clip_bank, scaler_clip=scaler_clip,
            )
            sem_76b[subj][key] = s71.semantic_metrics(
                stack_b, subj, "val_multirep_x", stack_b.rows[subj].ev_by_id, cohort,
                mode=mode, bank=bank_l12, scaler6=scaler12, gallery_ids=gal_q,
                clip_bank=clip_bank, scaler_clip=scaler_clip,
            )
    sem_72_macro = _aggregate_sem_macro(sem_72, train_subjects)
    sem_76b_macro = _aggregate_sem_macro(sem_76b, train_subjects)

    # 5) Paired CIs & strict adoption decision
    ci_draws = 50 if args.smoke else 2000
    ci_metrics = ("convnext_2way", "pixel_residual_pearson_r", "ssim")

    def _paired(label: str, a_map: Mapping[str, Any], b_map: Mapping[str, Any]) -> dict[str, Any]:
        subs = [s for s in train_subjects if s in a_map and s in b_map]
        ci = compute_multisubject_paired_cis(
            subs, {s: a_map[s]["per_image"] for s in subs}, {s: b_map[s]["per_image"] for s in subs},
            ci_metrics, n_draws=ci_draws, seed=int(args.split_seed),
        )
        return {"contrast": label, "n_subjects": len(subs), "ci": ci}

    ci_first = _paired("stage76b_first_locked - ridge_72_first_locked", eval_76b["regimes"]["neural_first_locked"], eval_72["regimes"]["neural_first_locked"])
    ci_avg = _paired("stage76b_avg_locked - ridge_72_avg_locked", eval_76b["regimes"]["neural_avg_locked"], eval_72["regimes"]["neural_avg_locked"])
    ci_shuf = _paired("stage76b_first_locked - stage76b_first_shuffled", eval_76b["regimes"]["neural_first_locked"], eval_76b["regimes"]["neural_first_shuffled"])
    ci_s0 = _paired("stage76b_first_locked - stage76b_first_s0", eval_76b["regimes"]["neural_first_locked"], eval_76b["regimes"]["neural_first_s0"])

    b_m = eval_72["summary"]["neural_first_locked"]["train_macro"]
    s_m = eval_76b["summary"]["neural_first_locked"]["train_macro"]
    decision = decide_stage76_adoption(
        baseline_first_c2w=b_m["convnext_2way"],
        stage76_first_c2w=s_m["convnext_2way"],
        baseline_first_pix=b_m["pixel_residual_pearson_r"],
        stage76_first_pix=s_m["pixel_residual_pearson_r"],
        baseline_first_ssim=b_m["ssim"],
        stage76_first_ssim=s_m["ssim"],
        baseline_clip_vith_2way=sem_72_macro["sealed512_single"].get("clip_vith_std_pairwise_2way"),
        stage76_clip_vith_2way=sem_76b_macro["sealed512_single"].get("clip_vith_std_pairwise_2way"),
        delta_first_c2w_ci=ci_first["ci"]["convnext_2way"],
    )

    report = {
        "stage": "7.6b_repair_multidepth" if args.repair_76b else "7.6_pretrain_multidepth",
        "smoke": bool(args.smoke),
        "hardware": {
            "gpu": gpu_name,
            "host_cpu": "AMD EPYC 7713 @ ~1.5 GHz",
            "container_cpu_quota_cores": 13.6,
            "thread_env": thread_env,
        },
        "design": {
            "repair_76b": bool(args.repair_76b),
            "use_pretrained_encoder": use_pretrained,
            "mask_ratio": float(args.mask_ratio),
            "w_s12": float(args.w_s12),
            "w_aux": float(args.w_aux),
            "lambda_clip": float(args.lambda_clip),
            "g_frac": float(args.g_frac),
            "s_frac": float(args.s_frac),
            "strength": float(args.strength),
            "dit_batch": int(s71.DIT_BATCH),
            "repair_warmup_epochs": int(args.repair_warmup_epochs) if args.repair_76b else None,
            "repair_c2_max_epochs": int(args.repair_c2_max_epochs) if args.repair_76b else None,
            "repair_c2_patience": int(args.repair_c2_patience) if args.repair_76b else None,
        },
        "calibration_holdout": {
            "g_scale": float(b_g_scale),
            "g_scale_uncapped": float(cal_g["global_scale_uncapped"]),
            "g_centered_cosine": float(cal_g["centered_cosine"]),
            "s_scale": float(b_s_scale),
            "s_scale_uncapped": float(cal_s["global_scale_uncapped"]),
            "s_centered_cosine": float(cal_s["centered_cosine"]),
            "n_observations": int(obs_g["n_observations"]),
        },
        "sealed_cohort": {
            "name": "verify_512_smoke" if (args.repair_76b and args.smoke) else sealed_name,
            "n": len(cohort),
            "digest": digest(cohort),
            "remaining_untouched": remaining_after,
            "sealed_512d_zero_smoke_touch": bool(args.repair_76b and args.smoke),
        },
        "stage_76a_diagnostic": diag_76a,
        "stage_76b_repair_training_history": training_history_summary if args.repair_76b else None,
        "dev_calib_128_ceiling": gate,
        "stage_76b_component_diag": component_diag,
        "ridge_72_locked_sealed": eval_72["summary"],
        "stage76b_sealed": eval_76b["summary"],
        "semantic_and_clip_vith_sealed": {
            "ridge_72_locked_train_macro": sem_72_macro,
            "stage76b_train_macro": sem_76b_macro,
        },
        "paired_cis": [ci_first, ci_avg, ci_shuf, ci_s0],
        "decision": decision,
        "wall_seconds": round(time.time() - t0, 1),
    }
    report_name = "stage7_6b_repair_report.json" if args.repair_76b else "stage7_6_report.json"
    write_json(run_dir / report_name, report)
    _log(
        f"Stage {'7.6b-repair' if args.repair_76b else '7.6'} DONE in {report['wall_seconds']}s -> "
        f"ridge_72={b_m['convnext_2way']:.4f} stage76b={s_m['convnext_2way']:.4f} "
        f"clip_72={sem_72_macro['sealed512_single']['clip_vith_std_pairwise_2way']:.4f} "
        f"clip_76b={sem_76b_macro['sealed512_single']['clip_vith_std_pairwise_2way']:.4f} "
        f"verdict={decision['verdict']}"
    )


if __name__ == "__main__":
    main()
