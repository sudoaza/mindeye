#!/usr/bin/env python3
"""Stage 7.4D — Direct DINOv2-Base L12 prediction, amended design (Option A).

Pre-registered protocol (see docs/STAGE7_4D.md, section "Pre-registration"):
1. Same canonical splits and `sealed_512` cohort as Stage 7.3.
2. Same UBM+LoRA encoder, shared AttentivePool, triple head, with targets retargeted:
   - `dino_ret_proj`  -> L12 global (ClipLoss, unchanged role)
   - `dino_reg_proj`  -> L12 global (CanonicalDINOLoss)
   - NEW `l12_spatial`  -> L12 4x4 spatial (16 tokens x 768), MSE, weight 0.5 (primary -> decoder)
   - NEW `l06_global_proj`, `l06_spatial` -> L06 global / 4x4 spatial, MSE, weight 0.2 (aux only)
   - `clip_vith_proj` -> CLIP ViT-H (unchanged, lambda_clip = 0.25)
3. NO mapper anywhere. Decoder input: `reconstruct_native_base_latent(global, spatial,
   pos_mean, g_scale, s_scale)`, with `g_scale = 0.50 * g_unc` and `s_scale = 1.00 * s_unc`
   (RMS calibrated on mapper_holdout only; frozen matrix from Stage 7.2/7.3).
4. Gate: combined dev_calib-128 ceiling (GT global + GT spatial) >= 75% before sealed_512.
5. Evaluated ONCE on `sealed_512` vs cached Stage 7.3b baselines (mapper_first_trial/ridge).

Thread configuration (REQUIRED; enforced at startup, before torch is imported):
    OPENBLAS_NUM_THREADS=1  OMP_NUM_THREADS=8  MKL_NUM_THREADS=8
Launch:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
      .venv-ubm/bin/python scripts/run_stage7_4d_direct_l12.py

Why: the container has a 13.6-core CPU quota on a 128-core host. Unset OMP_NUM_THREADS defaults
to the host core count, and OpenBLAS then oversubscribes the quota (thread thrashing). OMP=1
serialized the CPU-side image scoring (~90 s/unit); OMP=8 restored it (~45 s/unit).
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

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Mapping, Sequence  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_stage7_05_feasibility as s705  # noqa: E402
import run_stage7_1_unified_base as s71  # noqa: E402
import run_stage7_3 as s73  # noqa: E402
from mindseye.cache import digest, write_json  # noqa: E402
from mindseye.generation.recovery_rae import RecoveryRAE  # noqa: E402
from mindseye.stage5_ubm import ClipLoss, TargetStandardScaler  # noqa: E402
from mindseye.stage6_1_dino import CanonicalDINOLoss  # noqa: E402
from mindseye.stage6_2_rae import (  # noqa: E402
    DiskStreamingSubjectEEGStore,
    set_ubm_lora_trainable,
    verify_ubm_lora_freeze_contract,
)
from mindseye.stage6_protocol import verify_tensor_cache_sha256  # noqa: E402
from mindseye.stage7_05_dit import load_rae_base_dit_and_stats, verify_base_rae_dit_compatibility  # noqa: E402
from mindseye.stage7_1_unified_base import (  # noqa: E402
    STAGE7_1_SEEDS,
    STAGE7_1_TRAIN_SUBJECTS,
    STAGE7_1_TRANSFER_SUBJECTS,
    ConvNeXtEvaluator,
    aggregate_multiseed_per_stimulus,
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
from mindseye.stage7_2_dual_teacher import STAGE7_2_DEFAULT_LAMBDA, build_or_load_stage72_clip_bank  # noqa: E402
from mindseye.stage7_3_bottleneck import (  # noqa: E402
    build_stage73_sealed_512_ids,
    collect_mapper_holdout_observations,
    compute_latent_error_metrics,
)
from mindseye.stage7_4_direct_l12 import (  # noqa: E402
    DirectL12Readout,
    attach_direct_l12_heads,
    calibrate_direct_l12_global_scale,
    decide_direct_l12_adoption,
    evaluate_dev_calib_ceiling_gate,
    extract_l06_spatial_4x4,
    make_direct_l12_extra_loss,
    make_direct_l12_target_bank_view,
)
DEFAULT_S72_DIR = Path("/workspace/things-eeg2/stage7_2_dual_teacher")
DEFAULT_S73_DIR = Path("/workspace/things-eeg2/stage7_3")
DEFAULT_OUTPUT_DIR = Path("/workspace/things-eeg2/stage7_4d")
LOCKED_G_FRAC = 0.50
LOCKED_S_FRAC = 1.00
LOCKED_STRENGTH = 0.20
W_S12 = 0.5
W_AUX = 0.2
N_TOK, D_TOK = 16, 768


def _log(msg: str) -> None:
    print(f"[Stage7.4D] {msg}", flush=True)


def _load_cached_s73b_regime(
    *, units_dir: Path, prefix: str, subjects: Sequence[str], regime: str, seeds: Sequence[int]
) -> dict[str, Any]:
    """Load Stage 7.3b per-image units (multi-seed means) for paired CIs against 7.4D."""
    out: dict[str, Any] = {}
    for subj in subjects:
        per_seed = []
        ok = True
        for sd in seeds:
            up = units_dir / (f"ridge_{subj}_{sd}.json" if prefix == "ridge" else f"{prefix}_{subj}_{regime}_{sd}.json")
            if not up.is_file():
                ok = False
                break
            d = json.loads(up.read_text(encoding="utf-8"))
            per_seed.append(
                (dict(d["summary"]), {k: np.asarray(v, dtype=np.float64) for k, v in d["per_image"].items()})
            )
        if not ok or not per_seed:
            continue
        summaries = [p[0] for p in per_seed]
        out[subj] = {
            "summary": {k: float(np.mean([s[k] for s in summaries])) for k in summaries[0]},
            "per_image": aggregate_multiseed_per_stimulus([p[1] for p in per_seed]),
            "n_seeds": len(per_seed),
        }
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 7.4D — Direct L12 (Option A: spatial head + L06 aux).")
    p.add_argument("--s72-dir", type=Path, default=DEFAULT_S72_DIR)
    p.add_argument("--s73-dir", type=Path, default=DEFAULT_S73_DIR)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--s67-dir", type=Path, default=s71.DEFAULT_S67_DIR)
    p.add_argument("--a0-artifact-dir", type=Path, default=s71.DEFAULT_A0_DIR)
    p.add_argument("--dit-cache-dir", type=Path, default=s71.DEFAULT_DIT_CACHE_DIR)
    p.add_argument("--dit-subpath", type=str, default=s71.DEFAULT_DIT_SUBPATH)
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
    p.add_argument("--batch-size", type=int, default=128, help="C1/C2 training batch (locked at 128 = Stage 7.2)")
    p.add_argument("--c1-max-epochs", type=int, default=12)
    p.add_argument("--c1-patience", type=int, default=3)
    p.add_argument("--c2-max-epochs", type=int, default=12)
    p.add_argument("--c2-patience", type=int, default=3)
    p.add_argument("--lambda-clip", type=float, default=STAGE7_2_DEFAULT_LAMBDA)
    p.add_argument("--lambda-clip-cosine", type=float, default=0.25)
    p.add_argument("--g-frac", type=float, default=LOCKED_G_FRAC)
    p.add_argument("--s-frac", type=float, default=LOCKED_S_FRAC)
    p.add_argument("--strength", type=float, default=LOCKED_STRENGTH)
    p.add_argument("--seeds", type=int, nargs="+", default=list(STAGE7_1_SEEDS))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--smoke-steps", type=int, default=3)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Smoke output is isolated: unit digests do not include model weights, so smoke units must
    # never be reusable by the sealed run.
    out_dir = Path(args.output_dir) / ("smoke" if args.smoke else "")
    run_dir = out_dir / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    _log(
        f"device={device} gpu={torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'} "
        f"threads(torch)={torch.get_num_threads()} env={ {k: _os.environ[k] for k in _REQUIRED_THREAD_ENV} }"
    )

    # 1. Canonical splits + sealed_512 cohort (identical to Stage 7.3)
    canon = reconstruct_canonical_stage71_splits(args.sub01_s5_neuro_cache_json, split_seed=int(args.split_seed))
    sealed_pack = build_stage73_sealed_512_ids(
        cohort_json=args.cohort_json,
        sub01_s5_neuro_cache_json=args.sub01_s5_neuro_cache_json,
        split_seed=int(args.split_seed),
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
    sel_eval_ids = sel_ids[:32] if args.smoke else sel_ids
    _log(
        f"Stage 7.4D Option A | train_subjects={len(train_subjects)} readout_train={len(readout_train_ids)} "
        f"mapper_holdout={len(mapper_holdout_ids)} sealed_512={sealed_pack['digests']['sealed_512'][:12]} smoke={args.smoke}"
    )

    # 2. Image paths + EEG caches + rows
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

    # 3. Targets: Base bank (L06 global, L12 global, L12 spatial) + L06 spatial aux (new, digest-cached)
    bank_raw = load_stage71_base_bank(
        Path(args.s72_dir) / "base_bank" / "base_bank_manifest.json",
        load_l02=False, load_l06=True, load_l12=True, load_native_cohort=False,
    )
    rae_base = RecoveryRAE("base", device=str(device))
    rae_base.load()
    l06_s4 = extract_l06_spatial_4x4(
        rae_base=rae_base,
        image_paths=image_paths,
        image_ids=bank_raw["image_ids"],
        train_fit_ids=canon["train_fit_ids"],
        cache_path=out_dir / "bank" / "l06_spatial_4x4.safetensors",
        device=device,
    )
    bank_l12 = make_direct_l12_target_bank_view(bank_raw)
    bank_l12["l06_spatial_4x4"] = l06_s4
    tr_idx = [bank_raw["id_to_idx"][i] for i in readout_train_ids if i in bank_raw["id_to_idx"]]
    scaler12 = TargetStandardScaler.fit(bank_l12["l12_global"][tr_idx])
    scaler_aux_g = TargetStandardScaler.fit(bank_raw["l06_global"][tr_idx])
    scaler_s12 = TargetStandardScaler.fit(bank_raw["l12_spatial_4x4"][tr_idx].float().flatten(1))
    scaler_s06 = TargetStandardScaler.fit(l06_s4[tr_idx].flatten(1))

    clip_bank = build_or_load_stage72_clip_bank(
        required_image_ids=bank_raw["image_ids"],
        atm_train_pt=args.atm_train_pt,
        cache_dir=Path(args.s72_dir) / "stage7_2_clip_bank",
        image_paths=image_paths,
        device=device,
    )
    scaler_clip = TargetStandardScaler.fit(torch.as_tensor(clip_bank.select_ordered(readout_train_ids), dtype=torch.float32))
    mu_rgb, _ = s71.compute_or_load_train_mean_rgb(
        canon["train_fit_ids"],
        image_paths,
        Path(args.s72_dir) / "calibration",
        split_digest=digest({"train": canon["train_fit_ids"], "select": canon["dev_select_ids"], "calib": canon["dev_calib_ids"]}),
    )

    # 4. Stack (7.2 starting point) + Option A heads
    stack = s73._build_fresh_stack_from_s67(args=args, store=store, rows=rows, train_subjects=train_subjects, device=device)
    attach_direct_l12_heads(stack.head)
    stack.head.to(device)
    n_new = sum(p.numel() for n, p in stack.head.named_parameters() if n.startswith(("l12_spatial", "l06_")))
    _log(f"Option A heads attached: l12_spatial + l06_global_proj + l06_spatial ({n_new} new params); mapper: none")

    extra_fn = make_direct_l12_extra_loss(
        bank_l12, scaler_s12=scaler_s12, scaler_aux_g=scaler_aux_g, scaler_s06=scaler_s06,
        device=device, w_s12=W_S12, w_aux=W_AUX,
    )
    clip_loss = ClipLoss(norm_kind="y", temperature=False, symmetric=False).to(device)
    clip_vith_loss = ClipLoss(norm_kind="y", temperature=False, symmetric=False).to(device)
    reg_loss = CanonicalDINOLoss(
        lambda_contrastive=1.0, lambda_angular=1.0, lambda_regression=1.0,
        init_temperature=0.07, learnable_temperature=True, symmetric=True,
    ).to(device)

    train_cfg = config_digest(
        {
            "stage": "7.4D_option_A",
            "target_layers": {"global": "l12_global", "spatial": "l12_spatial_4x4", "aux": ["l06_global", "l06_spatial_4x4"]},
            "w_s12": W_S12, "w_aux": W_AUX,
            "readout_train": digest(readout_train_ids),
            "sel": digest(sel_eval_ids),
            "c1_epochs": int(args.c1_max_epochs), "c2_epochs": int(args.c2_max_epochs),
            "batch_size": int(args.batch_size), "train_seed": int(args.train_seed),
            "subjects": list(train_subjects), "lambda_clip": float(args.lambda_clip),
            "lambda_clip_cosine": float(args.lambda_clip_cosine), "smoke": bool(args.smoke),
        }
    )
    clip_kw = {
        "clip_bank": clip_bank, "scaler_clip": scaler_clip, "clip_vith_loss_mod": clip_vith_loss,
        "lambda_clip": float(args.lambda_clip), "lambda_clip_cosine": float(args.lambda_clip_cosine),
        "extra_loss_fn": extra_fn,
    }

    # 5. C1 (heads) + C2 (heads + LoRA)
    c1_dir, c2_dir = run_dir / "phase_c1", run_dir / "phase_c2"
    c1_sum_p, c2_sum_p = c1_dir / "phase_c1_summary.json", c2_dir / "phase_c2_summary.json"
    cached_c1 = load_digest_checkpoint(c1_sum_p, train_cfg)
    if cached_c1 is not None and not args.smoke:
        c1_res = cached_c1
        _log("C1 resumed from digest checkpoint")
    else:
        set_ubm_lora_trainable(stack.ubm, False)
        freeze_module(stack.ubm.backbone)
        for p in stack.affine.parameters():
            p.requires_grad_(False)
        stack.affine.eval()
        c1_groups = [{"params": list(stack.head.parameters()) + list(reg_loss.parameters()), "lr": 3e-4, "weight_decay": 0.01}]
        c1_res = s71.train_stage(
            stage="C1_option_a", stack=stack, train_subjects=train_subjects,
            readout_train_ids=readout_train_ids, sel_ids=sel_eval_ids, bank=bank_l12,
            scaler6=scaler12, scaler2=None, clip_loss=clip_loss, reg_loss=reg_loss,
            param_groups=c1_groups, lora_trainable=False,
            max_epochs=int(args.c1_max_epochs) if not args.smoke else 1, patience=int(args.c1_patience),
            warmup_frac=0.0, out_dir=c1_dir, args=args, device=device, **clip_kw,
        )
        save_digest_checkpoint(c1_sum_p, train_cfg, c1_res)

    cached_c2 = load_digest_checkpoint(c2_sum_p, train_cfg)
    if cached_c2 is not None and not args.smoke:
        c2_res = cached_c2
        _log("C2 resumed from digest checkpoint")
    else:
        c1_sel = select_posthoc_guarded_checkpoint(list(c1_res["history"]))
        s71.load_stage_checkpoint(Path(c1_sel["selected_row"]["checkpoint_path"]), stack)
        set_ubm_lora_trainable(stack.ubm, True)
        verify_ubm_lora_freeze_contract(stack.ubm, expect_lora_trainable=True)
        for p in stack.affine.parameters():
            p.requires_grad_(True)
        c2_groups = [
            {"params": list(stack.head.parameters()) + list(reg_loss.parameters()), "lr": 1e-4, "weight_decay": 0.01},
            {"params": s71.lora_params(stack.ubm), "lr": 1e-4, "weight_decay": 0.01},
            {"params": list(stack.affine.parameters()), "lr": 5e-5, "weight_decay": 0.0},
        ]
        c2_res = s71.train_stage(
            stage="C2_option_a", stack=stack, train_subjects=train_subjects,
            readout_train_ids=readout_train_ids, sel_ids=sel_eval_ids, bank=bank_l12,
            scaler6=scaler12, scaler2=None, clip_loss=clip_loss, reg_loss=reg_loss,
            param_groups=c2_groups, lora_trainable=True,
            max_epochs=int(args.c2_max_epochs) if not args.smoke else 1, patience=int(args.c2_patience),
            warmup_frac=0.05, out_dir=c2_dir, args=args, device=device, **clip_kw,
        )
        save_digest_checkpoint(c2_sum_p, train_cfg, c2_res)

    combined = list(c1_res["history"]) + list(c2_res["history"])
    sel = select_posthoc_guarded_checkpoint(combined)
    selected_row = sel["selected_row"]
    best_vith_row = max(combined, key=lambda r: float(r.get("dev_select_single_clip_vith_std_pairwise_2way", -1.0)))
    s71.load_stage_checkpoint(Path(selected_row["checkpoint_path"]), stack)
    s71.save_stage_checkpoint(
        run_dir / "selected_reconstruction.pt", stack,
        {
            "selection": "posthoc_guarded_option_a",
            "selected_stage": selected_row["stage"],
            "selected_epoch": int(selected_row["epoch"]),
            "dev_select_single_2way": float(selected_row["dev_select_single_std_pairwise_2way"]),
            "dev_select_single_native_cos": float(selected_row["dev_select_single_native_centered_cosine"]),
            "dev_select_single_clip_vith_2way": float(selected_row.get("dev_select_single_clip_vith_std_pairwise_2way", -1.0)),
        },
    )
    freeze_module(stack.ubm.backbone)
    freeze_module(stack.affine)
    freeze_module(stack.head)
    _log(
        f"Selected ckpt: {selected_row['stage']} ep{selected_row['epoch']} "
        f"l12_ret_2w={selected_row['dev_select_single_std_pairwise_2way']:.4f} "
        f"l12_native_cos={selected_row['dev_select_single_native_centered_cosine']:.4f} "
        f"clip_vith_2w={selected_row.get('dev_select_single_clip_vith_std_pairwise_2way', -1.0):.4f}"
    )

    # 6. Amplitude calibration on mapper_holdout ONLY (global and spatial), no sealed data touched
    holdout_use = mapper_holdout_ids[:32] if args.smoke else mapper_holdout_ids
    subj_img_to_trials = {s: stack.rows[s].train_img_to_trials for s in train_subjects}
    obs_g = collect_mapper_holdout_observations(
        train_subjects=train_subjects, mapper_holdout_ids=holdout_use, subj_train_img_to_trials=subj_img_to_trials,
        predict_rows_fn=lambda subj, idxs: stack.predict_rows(subj, "train_x", idxs, batch_size=256)["reg"],
        inverse_transform_fn=scaler12.inverse_transform, mode="first_trial",
    )
    obs_s = collect_mapper_holdout_observations(
        train_subjects=train_subjects, mapper_holdout_ids=holdout_use, subj_train_img_to_trials=subj_img_to_trials,
        predict_rows_fn=lambda subj, idxs: stack.predict_rows(subj, "train_x", idxs, batch_size=256)["spatial"],
        inverse_transform_fn=scaler_s12.inverse_transform, mode="first_trial",
    )
    if obs_g["image_ids"] != obs_s["image_ids"]:
        raise RuntimeError("holdout observation order differs between global and spatial calibration")
    bi_h = [bank_raw["id_to_idx"][i] for i in obs_g["image_ids"]]
    cal_g = calibrate_direct_l12_global_scale(
        pred_l12_global=obs_g["pred_sem"], gt_l12_global=bank_raw["l12_global"][bi_h],
        sample_weights=obs_g["sample_weights"],
    )
    cal_s = calibrate_direct_l12_global_scale(
        pred_l12_global=obs_s["pred_sem"], gt_l12_global=bank_raw["l12_spatial_4x4"][bi_h].float().flatten(1),
        sample_weights=obs_s["sample_weights"],
    )
    g_scale = float(cal_g["global_scale_uncapped"]) * float(args.g_frac)
    s_scale = float(cal_s["global_scale_uncapped"]) * float(args.s_frac)
    _log(
        f"mapper_holdout calibration (n={obs_g['n_observations']} obs, first-trial): "
        f"global cos={cal_g['centered_cosine']:.4f} g_unc={cal_g['global_scale_uncapped']:.4f} -> g_scale={g_scale:.4f} | "
        f"spatial cos={cal_s['centered_cosine']:.4f} s_unc={cal_s['global_scale_uncapped']:.4f} -> s_scale={s_scale:.4f}"
    )

    readout = DirectL12Readout(
        scaler_g=scaler12, scaler_s=scaler_s12, train_position_mean=bank_raw["l12_train_position_mean"],
        metadata={
            "n_observations": int(obs_g["n_observations"]),
            "best_global_alpha": 0.0, "best_spatial_alpha": 0.0,
            "global_calibration": cal_g, "spatial_calibration": cal_s,
            "g_scale_locked": g_scale, "s_scale_locked": s_scale,
        },
    )

    # 7. dev_calib latent diagnostics (9-subject macro): global R2/cos and spatial cos
    cal_all = sorted(set(cal_ids))
    cal_use = cal_all[:16] if args.smoke else cal_all
    bi_c = [bank_raw["id_to_idx"][i] for i in cal_use]
    gt_g_c = bank_raw["l12_global"][bi_c].float()
    gt_s_c = bank_raw["l12_spatial_4x4"][bi_c].float()
    bi_tr = [bank_raw["id_to_idx"][i] for i in sorted(set(readout_train_ids)) if i in bank_raw["id_to_idx"]]
    l12_tr_mu = bank_raw["l12_global"][bi_tr].float().mean(dim=0, keepdim=True)
    dev_calib_latent: dict[str, Any] = {}
    for mode in ("first", "avg"):
        per_s: dict[str, dict[str, Any]] = {}
        for subj in train_subjects:
            out = stack.predict_by_id(subj, "val_multirep_x", stack.rows[subj].cal_by_id, cal_use, mode=mode)
            g_nat = scaler12.inverse_transform(out["reg"]).float()
            s_nat = scaler_s12.inverse_transform(out["spatial"]).float().view(-1, N_TOK, D_TOK)
            gm = compute_latent_error_metrics(g_nat, gt_g_c, train_mean=l12_tr_mu)
            s_cos = float(
                F.cosine_similarity(
                    (s_nat - s_nat.mean(dim=1, keepdim=True)).flatten(1), gt_s_c.flatten(1), dim=1, eps=1e-8
                ).mean().item()
            )
            per_s[subj] = {"global": gm, "spatial_cos": s_cos}
        dev_calib_latent[mode] = {
            "global_centered_cosine": float(np.mean([per_s[s]["global"]["centered_cosine"] for s in per_s])),
            "global_r2_total": float(np.mean([per_s[s]["global"]["r2_total"] for s in per_s])),
            "spatial_4x4_cosine": float(np.mean([per_s[s]["spatial_cos"] for s in per_s])),
            "n_subjects": len(per_s), "n_images": len(cal_use), "per_subject": per_s,
        }
    _log(
        f"dev_calib 9-subj latent (first): global cos={dev_calib_latent['first']['global_centered_cosine']:.4f} "
        f"R2={dev_calib_latent['first']['global_r2_total']:.4f} spatial cos={dev_calib_latent['first']['spatial_4x4_cosine']:.4f} "
        f"| (avg): global cos={dev_calib_latent['avg']['global_centered_cosine']:.4f} "
        f"spatial cos={dev_calib_latent['avg']['spatial_4x4_cosine']:.4f}"
    )

    # 8. Base RAE + DiT decoder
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
    if args.smoke:
        # Batch-size benchmark (8 vs 16 images per decode call). Outputs are discarded; the sealed
        # run keeps the decoder's DIT_BATCH=16 so cached Stage 7.3b units stay comparable.
        s71.benchmark_decode_throughput(
            decoder, out_path=run_dir / "throughput_bench_smoke.json", n_dummy=16,
            strength=float(args.strength), batch_sizes=(8, 16), seed=int(args.seeds[0]),
        )

    # 9. HARD GATE: combined (GT global + GT spatial) dev_calib-128 ceiling, before any sealed_512 decode
    cal_pool = cal_all
    n_diag = min(128, len(cal_pool))
    rng_d = np.random.default_rng(int(args.split_seed))
    diag_ids = [cal_pool[i] for i in sorted(rng_d.choice(len(cal_pool), size=n_diag, replace=False).tolist())]
    gt_d = s71.load_gt_rgb_256(image_paths, diag_ids)
    gt_d_cn = cn_eval.encode_rgb_tensors(gt_d)
    bi_d = [bank_raw["id_to_idx"][i] for i in diag_ids]
    gd_g = bank_raw["l12_global"][bi_d].float()
    gd_s = bank_raw["l12_spatial_4x4"][bi_d].float()
    pos_mean = bank_raw["l12_train_position_mean"]
    z_comb = reconstruct_native_base_latent(gd_g, gd_s, pos_mean, global_scale=1.0, spatial_scale=1.0)
    z_glob = reconstruct_native_base_latent(gd_g, torch.zeros_like(gd_s), pos_mean, global_scale=1.0, spatial_scale=0.0)
    ceil: dict[str, Any] = {}
    for label, z in (("combined", z_comb), ("global_only", z_glob)):
        for s_tag, s_val in (("s0", 0.0), ("locked", float(args.strength))):
            dec = decoder.decode(z, strength=s_val, seed=int(args.seeds[0]))
            summ, _, _ = score_decoded_images_stage71(dec, gt_d, mu_rgb, gt_d_cn, diag_ids, cn_eval)
            ceil[f"{label}_{s_tag}"] = {k: float(v) for k, v in summ.items()}
    gate = evaluate_dev_calib_ceiling_gate(ceil["combined_locked"]["convnext_2way"])
    ceiling_payload = {
        "n_images": len(diag_ids), "ids_digest": digest(diag_ids), "strength_locked": float(args.strength),
        "results": ceil, "gate": gate,
    }
    write_json(run_dir / "dev_calib_128_ceiling.json", ceiling_payload)
    _log(
        f"dev_calib-128 CEILING combined(GT g+s) @s={args.strength}: c2w={ceil['combined_locked']['convnext_2way']:.4f} "
        f"pix_r={ceil['combined_locked']['pixel_residual_pearson_r']:.4f} | global-only @s={args.strength}: "
        f"c2w={ceil['global_only_locked']['convnext_2way']:.4f} -> gate={gate['tier']}"
    )
    if gate["stop_before_sealed"] and not args.smoke:
        write_json(run_dir / "stage7_4d_report.json", {
            "stage": "7.4D_option_a", "sealed_512_blocked_by_ceiling_gate": True,
            "wall_seconds": round(time.time() - t_start, 1),
            "dev_calib_latent_9subj": dev_calib_latent, "dev_calib_128_ceiling": ceiling_payload,
        })
        _log(f"HARD STOP before sealed_512: combined ceiling {ceil['combined_locked']['convnext_2way']:.4f} < 0.75")
        return

    # 10. ONCE sealed_512 evaluation (Option A readout) — reuses cached Stage 7.3b baselines
    cohort = list(sealed_pack["sealed_512_ids"])
    grid_12_ids = list(sealed_pack["sealed_cohort_12_ids"])
    if args.smoke:
        cohort = cohort[:16]
        grid_12_ids = cohort[: min(12, len(cohort))]
    gt = s71.load_gt_rgb_256(image_paths, cohort)
    gt_cn = cn_eval.encode_rgb_tensors(gt)
    s73_native = Path(args.s73_dir) / "73b" / "sealed_512_native.safetensors"
    oracle_cache = s73_native if (s73_native.is_file() and not args.smoke) else (run_dir / "sealed_512_native.safetensors")
    oracle_z = s73._ensure_native_16x16_cache(
        rae_base=rae_base, image_paths=image_paths, image_ids=cohort, cache_path=oracle_cache, device=device
    )

    def _latent(subj, by_id, ids, mode, g, s):
        return readout.latent(stack, subj, by_id, ids, mode=mode, global_scale=g, spatial_scale=s)

    eval_direct = s73._eval_mapper_on_sealed_cohort(
        tag="direct_l12_option_a", args=args, stack=stack, decoder=decoder, mapper=readout, scaler6=scaler12,
        bank=bank_raw, gt=gt, gt_cn=gt_cn, oracle_z=oracle_z, mu_rgb=mu_rgb, cn_eval=cn_eval, cohort=cohort,
        g_scale=g_scale, s_scale=s_scale, strength=float(args.strength),
        units_dir=run_dir / "sealed_eval_units", grid_subject=train_subjects[0], latent_fn=_latent,
    )

    gal = [i for i in (sorted(set(ev_ids[:64]) | set(cohort)) if args.smoke else list(ev_ids)) if i in bank_l12["id_to_idx"]]
    sem_sealed: dict[str, Any] = {}
    for subj in list(stack.rows.keys()):
        rows_s = stack.rows[subj]
        present = [i for i in cohort if i in rows_s.ev_by_id and i in bank_l12["id_to_idx"]]
        if not present:
            continue
        gal_q = sorted(set(gal) | set(present))
        sem_sealed[subj] = {}
        for mode, key in (("first", "single"), ("avg", "averaged")):
            sem_sealed[subj][f"sealed512_{key}"] = s71.semantic_metrics(
                stack, subj, "val_multirep_x", rows_s.ev_by_id, present, mode=mode, bank=bank_l12,
                scaler6=scaler12, gallery_ids=gal_q, clip_bank=clip_bank, scaler_clip=scaler_clip,
            )
    train_sem_subs = [s for s in train_subjects if s in sem_sealed]
    sem_macro: dict[str, dict[str, float]] = {}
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

    # 11. Paired CIs: vs cached 7.3b mapper_first_trial (Stage 7.2 locked) and ridge; shuffled and s0 controls
    seeds_use = [int(s) for s in (args.seeds[:1] if args.smoke else args.seeds)]
    ci_draws = 50 if args.smoke else 2000
    ci_metrics = ("convnext_2way", "pixel_residual_pearson_r", "ssim")

    def _paired(label: str, a_map: Mapping[str, Any], b_map: Mapping[str, Any]) -> dict[str, Any]:
        subs = [s for s in train_subjects if s in a_map and s in b_map]
        if not subs:
            return {"contrast": label, "n_subjects": 0, "ci": {}}
        ci = compute_multisubject_paired_cis(
            subs, {s: a_map[s]["per_image"] for s in subs}, {s: b_map[s]["per_image"] for s in subs},
            ci_metrics, n_draws=ci_draws, seed=int(args.split_seed),
        )
        return {"contrast": label, "n_subjects": len(subs), "ci": ci}

    paired_cis = [
        _paired("optA_first_locked - optA_first_shuffled", eval_direct["regimes"]["neural_first_locked"], eval_direct["regimes"]["neural_first_shuffled"]),
        _paired("optA_avg_locked - optA_avg_shuffled", eval_direct["regimes"]["neural_avg_locked"], eval_direct["regimes"]["neural_avg_shuffled"]),
        _paired("optA_first_locked - optA_first_s0", eval_direct["regimes"]["neural_first_locked"], eval_direct["regimes"]["neural_first_s0"]),
    ]
    s73_units_dir = Path(args.s73_dir) / "73b" / "sealed_eval_units"
    s73_report_path = Path(args.s73_dir) / "73b" / "73b_sealed_eval.json"
    decision = None
    if not args.smoke and s73_units_dir.is_dir():
        base_first = _load_cached_s73b_regime(units_dir=s73_units_dir, prefix="mapper_first_trial", subjects=train_subjects, regime="neural_first_locked", seeds=seeds_use)
        base_avg = _load_cached_s73b_regime(units_dir=s73_units_dir, prefix="mapper_first_trial", subjects=train_subjects, regime="neural_avg_locked", seeds=seeds_use)
        base_ridge = _load_cached_s73b_regime(units_dir=s73_units_dir, prefix="ridge", subjects=train_subjects, regime="", seeds=seeds_use)
        ci_vs_72_first = _paired("optA_first_locked - stage7_2_locked_first (7.3b cache)", eval_direct["regimes"]["neural_first_locked"], base_first)
        ci_vs_72_avg = _paired("optA_avg_locked - stage7_2_locked_avg (7.3b cache)", eval_direct["regimes"]["neural_avg_locked"], base_avg)
        ci_vs_ridge = _paired("optA_first_locked - ridge_single_locked (7.3b cache)", eval_direct["regimes"]["neural_first_locked"], base_ridge)
        paired_cis = [ci_vs_72_first, ci_vs_72_avg, ci_vs_ridge] + paired_cis
        if s73_report_path.is_file() and base_first:
            r73 = json.loads(s73_report_path.read_text(encoding="utf-8"))
            b_macro = r73["mapper_first_trial_sealed"]["neural_first_locked"]["train_macro"]
            b_clip_dict = r73["semantic_and_clip_vith_sealed"]["train_macro"]["sealed512_single"]
            if "clip_vith_std_pairwise_2way" not in b_clip_dict:
                raise KeyError("Missing required baseline key 'clip_vith_std_pairwise_2way' in 7.3b sealed semantic_and_clip_vith_sealed")
            b_clip = float(b_clip_dict["clip_vith_std_pairwise_2way"])
            d_macro = eval_direct["summary"]["neural_first_locked"]["train_macro"]
            d_clip_dict = sem_macro["sealed512_single"]
            if "clip_vith_std_pairwise_2way" not in d_clip_dict:
                raise KeyError("Missing required direct key 'clip_vith_std_pairwise_2way' in 7.4D sealed semantic_and_clip_vith_sealed")
            d_clip = float(d_clip_dict["clip_vith_std_pairwise_2way"])
            decision = decide_direct_l12_adoption(
                baseline_first_c2w=b_macro["convnext_2way"], direct_first_c2w=d_macro["convnext_2way"],
                baseline_first_pix=b_macro["pixel_residual_pearson_r"], direct_first_pix=d_macro["pixel_residual_pearson_r"],
                baseline_clip_vith_2way=b_clip, direct_clip_vith_2way=d_clip,
                delta_first_c2w_ci=ci_vs_72_first["ci"].get("convnext_2way"),
            )

    # 12. Preview grid on sealed_cohort_12
    grid_dir = run_dir / "grids"
    grid_dir.mkdir(parents=True, exist_ok=True)
    pos_map = {iid: i for i, iid in enumerate(cohort)}
    g_idx = [pos_map[i] for i in grid_12_ids if i in pos_map]
    grid_preview = None
    if len(g_idx) >= 2:
        oracle_dec = decoder.decode(oracle_z, strength=0.0, seed=seeds_use[0])
        cols = [
            ("oracle", oracle_dec[g_idx]),
            ("optA_s0", eval_direct["grid_rgb"]["neural_first_s0"][g_idx]),
            ("optA_locked", eval_direct["grid_rgb"]["neural_first_locked"][g_idx]),
            ("shuffled", eval_direct["grid_rgb"]["neural_first_shuffled"][g_idx]),
        ]
        s705._render_diffusion_grid(
            gt[g_idx], [cohort[i] for i in g_idx], cols,
            grid_dir / "stage7_4d_grid_sealed_cohort_12.png",
            grid_dir / "stage7_4d_grid_sealed_cohort_12_preview.jpg",
            n_rows=min(12, len(g_idx)),
        )
        grid_preview = str(grid_dir / "stage7_4d_grid_sealed_cohort_12_preview.jpg")

    report = {
        "stage": "7.4D_option_a",
        "design": {
            "spatial_head": "16-query attention -> L12 4x4 spatial (primary, decoder)",
            "aux_heads": "L06 global + L06 4x4 spatial, weight 0.2",
            "mapper": "none",
            "w_s12": W_S12, "w_aux": W_AUX, "g_frac": float(args.g_frac), "s_frac": float(args.s_frac),
            "strength": float(args.strength), "batch_size_training": int(args.batch_size),
        },
        "hardware": {
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "host_cpu": "AMD EPYC 7713 @ ~1.5 GHz", "container_cpu_quota_cores": 13.6,
            "thread_env": {k: _os.environ.get(k) for k in _REQUIRED_THREAD_ENV},
        },
        "smoke": bool(args.smoke),
        "wall_seconds": round(time.time() - t_start, 1),
        "sealed_cohort": {"n": len(cohort), "digest": digest(cohort), "sealed_cohort_12_digest": digest(grid_12_ids)},
        "training_selection": {
            "selected_stage": selected_row["stage"], "selected_epoch": int(selected_row["epoch"]),
            "dev_select_single_2way": float(selected_row["dev_select_single_std_pairwise_2way"]),
            "dev_select_single_native_cos": float(selected_row["dev_select_single_native_centered_cosine"]),
            "dev_select_single_clip_vith_2way": float(selected_row.get("dev_select_single_clip_vith_std_pairwise_2way", -1.0)),
            "best_clip_vith_2way": float(best_vith_row.get("dev_select_single_clip_vith_std_pairwise_2way", -1.0)),
            "c1_epochs": len(c1_res["history"]), "c2_epochs": len(c2_res["history"]),
        },
        "amplitude_calibration": {
            "global": cal_g, "spatial": cal_s, "g_frac": float(args.g_frac), "s_frac": float(args.s_frac),
            "g_scale_locked": g_scale, "s_scale_locked": s_scale, "strength_locked": float(args.strength),
        },
        "dev_calib_latent_9subj": dev_calib_latent,
        "dev_calib_128_ceiling": ceiling_payload,
        "direct_l12_option_a_sealed": eval_direct["summary"],
        "semantic_and_clip_vith_sealed": {"train_macro": sem_macro, "transfer_sub10": sem_sealed.get("sub-10")},
        "paired_cis": paired_cis,
        "decision": decision,
        "grid_preview": grid_preview,
    }
    write_json(run_dir / "stage7_4d_report.json", report)
    _log(
        f"Stage 7.4D DONE in {report['wall_seconds']}s -> first_locked c2w="
        f"{eval_direct['summary']['neural_first_locked']['train_macro']['convnext_2way']:.4f} "
        f"avg_locked c2w={eval_direct['summary']['neural_avg_locked']['train_macro']['convnext_2way']:.4f} "
        f"decision={None if decision is None else decision['verdict']}"
    )


if __name__ == "__main__":
    main()
