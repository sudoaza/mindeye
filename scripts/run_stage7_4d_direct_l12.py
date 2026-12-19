#!/usr/bin/env python3
"""Stage 7.4D — Direct DINOv2-Base L12 prediction (no L06->L12 ridge mapper).

Pre-registered protocol:
1. Same canonical splits (`readout_train`, `mapper_holdout`, `dev_select`, `dev_calib`)
   and same `sealed_512` cohort as Stage 7.3.
2. Same UBM+LoRA encoder + shared AttentivePool + three heads:
   - `dino_ret_proj` -> native Base `l12_global` (ClipLoss)
   - `dino_reg_proj` -> native Base `l12_global` (CanonicalDINOLoss)
   - `clip_vith_proj` -> CLIP ViT-H bank (unchanged, lambda_clip=0.25)
3. NO mapper stage — `dino_reg_proj` feeds frozen `DiT-DH-XL` + Base RAE directly via
   `DirectL12IdentityMapper` (`spatial_scale = 0.0`, scalar RMS calibration from
   `mapper_holdout`, frozen `g_frac=0.50`, `strength=0.20`).
4. Evaluated ONCE on `sealed_512` vs locked Stage 7.2 (`mapper_first_trial`) cached from 7.3b.
"""

from __future__ import annotations

import os as _os

# Thread configuration is REQUIRED and enforced before torch is imported. Same rationale as
# run_stage7_3.py: a 13.6-core container quota on a 128-core host. Unset OMP defaults to the
# host core count (OpenBLAS thrashing); OMP=1 serializes CPU-side scoring (~2x slower units).
# Launch:
#   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
#     .venv-ubm/bin/python scripts/run_stage7_4d_direct_l12.py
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
    derange_by_image_id,
    set_ubm_lora_trainable,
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
    aggregate_multiseed_per_stimulus,
    compute_multisubject_paired_cis,
    config_digest,
    freeze_module,
    load_digest_checkpoint,
    load_stage71_base_bank,
    partition_mapper_holdout_ids,
    reconstruct_canonical_stage71_splits,
    save_digest_checkpoint,
    score_decoded_images_stage71,
    select_posthoc_guarded_checkpoint,
)
from mindseye.stage7_2_dual_teacher import (  # noqa: E402
    STAGE7_2_DEFAULT_LAMBDA,
    build_or_load_stage72_clip_bank,
)
from mindseye.stage7_3_bottleneck import (  # noqa: E402
    build_stage73_sealed_512_ids,
    collect_mapper_holdout_observations,
    compute_latent_error_metrics,
)
from mindseye.stage7_4_direct_l12 import (  # noqa: E402
    DirectL12IdentityMapper,
    calibrate_direct_l12_global_scale,
    decide_direct_l12_adoption,
    evaluate_dev_calib_ceiling_gate,
    make_direct_l12_target_bank_view,
)

DEFAULT_S72_DIR = Path("/workspace/things-eeg2/stage7_2_dual_teacher")
DEFAULT_S73_DIR = Path("/workspace/things-eeg2/stage7_3")
DEFAULT_OUTPUT_DIR = Path("/workspace/things-eeg2/stage7_4d")
LOCKED_G_FRAC = 0.50
LOCKED_STRENGTH = 0.20


def _log(msg: str) -> None:
    print(f"[Stage7.4D] {msg}", flush=True)


def _load_cached_s73b_regime(
    *,
    units_dir: Path,
    prefix: str,
    subjects: Sequence[str],
    regime: str,
    seeds: Sequence[int],
) -> dict[str, Any]:
    """Load per-image arrays & summaries from Stage 7.3b `sealed_eval_units` for paired CIs."""
    out: dict[str, Any] = {}
    for subj in subjects:
        per_seed = []
        ok = True
        for sd in seeds:
            if prefix == "ridge":
                up = units_dir / f"ridge_{subj}_{sd}.json"
            else:
                up = units_dir / f"{prefix}_{subj}_{regime}_{sd}.json"
            if not up.is_file():
                ok = False
                break
            d = json.loads(up.read_text(encoding="utf-8"))
            per_seed.append(
                (
                    dict(d["summary"]),
                    {k: np.asarray(v, dtype=np.float64) for k, v in d["per_image"].items()},
                )
            )
        if not ok or not per_seed:
            continue
        summaries = [p[0] for p in per_seed]
        mean_summary = {k: float(np.mean([s[k] for s in summaries])) for k in summaries[0]}
        out[subj] = {
            "summary": mean_summary,
            "per_image": aggregate_multiseed_per_stimulus([p[1] for p in per_seed]),
            "n_seeds": len(per_seed),
        }
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 7.4D — Direct L12 prediction (mapper eliminated).")
    p.add_argument("--s72-dir", type=Path, default=DEFAULT_S72_DIR)
    p.add_argument("--s73-dir", type=Path, default=DEFAULT_S73_DIR)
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
    p.add_argument("--lambda-clip", type=float, default=STAGE7_2_DEFAULT_LAMBDA)
    p.add_argument("--lambda-clip-cosine", type=float, default=0.25)
    p.add_argument("--g-frac", type=float, default=LOCKED_G_FRAC)
    p.add_argument("--strength", type=float, default=LOCKED_STRENGTH)
    p.add_argument("--seeds", type=int, nargs="+", default=list(STAGE7_1_SEEDS))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--smoke-steps", type=int, default=3)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    run_dir = out_dir / "run"
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. Exact canonical splits + Stage 7.3 sealed_512 cohort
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
        f"Stage 7.4D Direct L12 | train_subjects={len(train_subjects)} "
        f"readout_train={len(readout_train_ids)} mapper_holdout={len(mapper_holdout_ids)} "
        f"sealed_512={sealed_pack['digests']['sealed_512'][:12]} smoke={args.smoke}"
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

    # 3. Reuse cached Base bank & CLIP bank; target view swaps l06_global -> l12_global!
    bank_raw = load_stage71_base_bank(
        Path(args.s72_dir) / "base_bank" / "base_bank_manifest.json",
        load_l02=False, load_l06=True, load_l12=True, load_native_cohort=False,
    )
    bank_l12 = make_direct_l12_target_bank_view(bank_raw)
    scaler12 = TargetStandardScaler.fit(
        bank_l12["l12_global"][[bank_l12["id_to_idx"][i] for i in readout_train_ids if i in bank_l12["id_to_idx"]]]
    )

    clip_bank = build_or_load_stage72_clip_bank(
        required_image_ids=bank_raw["image_ids"],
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

    # 4. Phase C1 + C2 targeting native Base l12_global directly (+ unchanged CLIP ViT-H aux)
    stack = s73._build_fresh_stack_from_s67(
        args=args, store=store, rows=rows, train_subjects=train_subjects, device=device
    )
    clip_loss = ClipLoss(norm_kind="y", temperature=False, symmetric=False).to(device)
    clip_vith_loss = ClipLoss(norm_kind="y", temperature=False, symmetric=False).to(device)
    reg_loss = CanonicalDINOLoss(
        lambda_contrastive=1.0, lambda_angular=1.0, lambda_regression=1.0,
        init_temperature=0.07, learnable_temperature=True, symmetric=True,
    ).to(device)

    train_cfg = config_digest(
        {
            "stage": "7.4D_direct_l12",
            "target_layer": "l12_global",
            "readout_train": digest(readout_train_ids),
            "sel": digest(sel_eval_ids),
            "c1_epochs": int(args.c1_max_epochs),
            "c2_epochs": int(args.c2_max_epochs),
            "batch_size": int(args.batch_size),
            "train_seed": int(args.train_seed),
            "subjects": list(train_subjects),
            "lambda_clip": float(args.lambda_clip),
            "lambda_clip_cosine": float(args.lambda_clip_cosine),
            "smoke": bool(args.smoke),
        }
    )
    clip_kw = {
        "clip_bank": clip_bank,
        "scaler_clip": scaler_clip,
        "clip_vith_loss_mod": clip_vith_loss,
        "lambda_clip": float(args.lambda_clip),
        "lambda_clip_cosine": float(args.lambda_clip_cosine),
    }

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
        c1_groups = [
            {"params": list(stack.head.parameters()) + list(reg_loss.parameters()), "lr": 3e-4, "weight_decay": 0.01},
        ]
        c1_res = s71.train_stage(
            stage="C1_direct_l12",
            stack=stack,
            train_subjects=train_subjects,
            readout_train_ids=readout_train_ids,
            sel_ids=sel_eval_ids,
            bank=bank_l12,
            scaler6=scaler12,
            scaler2=None,
            clip_loss=clip_loss,
            reg_loss=reg_loss,
            param_groups=c1_groups,
            lora_trainable=False,
            max_epochs=int(args.c1_max_epochs) if not args.smoke else 1,
            patience=int(args.c1_patience),
            warmup_frac=0.0,
            out_dir=c1_dir,
            args=args,
            device=device,
            **clip_kw,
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
            stage="C2_direct_l12",
            stack=stack,
            train_subjects=train_subjects,
            readout_train_ids=readout_train_ids,
            sel_ids=sel_eval_ids,
            bank=bank_l12,
            scaler6=scaler12,
            scaler2=None,
            clip_loss=clip_loss,
            reg_loss=reg_loss,
            param_groups=c2_groups,
            lora_trainable=True,
            max_epochs=int(args.c2_max_epochs) if not args.smoke else 1,
            patience=int(args.c2_patience),
            warmup_frac=0.05,
            out_dir=c2_dir,
            args=args,
            device=device,
            **clip_kw,
        )
        save_digest_checkpoint(c2_sum_p, train_cfg, c2_res)

    combined = list(c1_res["history"]) + list(c2_res["history"])
    sel = select_posthoc_guarded_checkpoint(combined)
    selected_row = sel["selected_row"]
    best_vith_row = max(
        combined, key=lambda r: float(r.get("dev_select_single_clip_vith_std_pairwise_2way", -1.0))
    )
    s71.load_stage_checkpoint(Path(selected_row["checkpoint_path"]), stack)
    s71.save_stage_checkpoint(
        run_dir / "selected_reconstruction.pt",
        stack,
        {
            "selection": "posthoc_guarded_direct_l12",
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
        f"Selected Direct-L12 ckpt: {selected_row['stage']} ep{selected_row['epoch']} "
        f"l12_ret_2w={selected_row['dev_select_single_std_pairwise_2way']:.4f} "
        f"l12_native_cos={selected_row['dev_select_single_native_centered_cosine']:.4f} "
        f"clip_vith_2w={selected_row.get('dev_select_single_clip_vith_std_pairwise_2way', -1.0):.4f}"
    )

    # 5. Scalar amplitude calibration on mapper_holdout (NO learned mapper matrix!)
    holdout_use = mapper_holdout_ids[:32] if args.smoke else mapper_holdout_ids
    subj_img_to_trials = {s: stack.rows[s].train_img_to_trials for s in train_subjects}
    obs_h = collect_mapper_holdout_observations(
        train_subjects=train_subjects,
        mapper_holdout_ids=holdout_use,
        subj_train_img_to_trials=subj_img_to_trials,
        predict_rows_fn=lambda subj, idxs: stack.predict_rows(subj, "train_x", idxs, batch_size=256)["reg"],
        inverse_transform_fn=scaler12.inverse_transform,
        mode="first_trial",
    )
    bi_h = [bank_raw["id_to_idx"][i] for i in obs_h["image_ids"]]
    cal_stats = calibrate_direct_l12_global_scale(
        pred_l12_global=obs_h["pred_sem"],
        gt_l12_global=bank_raw["l12_global"][bi_h],
        sample_weights=obs_h["sample_weights"],
    )
    g_unc = float(cal_stats["global_scale_uncapped"])
    g_lock = g_unc * float(args.g_frac)
    _log(
        f"Direct-L12 scalar calibration (mapper_holdout n={obs_h['n_observations']}): "
        f"l12_cos={cal_stats['centered_cosine']:.4f} norm_ratio={cal_stats['norm_ratio']:.4f} "
        f"g_unc={g_unc:.4f} -> g_lock={g_lock:.4f} (g_frac={args.g_frac}, s_scale=0.0)"
    )

    direct_mapper = DirectL12IdentityMapper(
        bank_raw["l12_train_position_mean"],
        metadata={
            "n_observations": int(obs_h["n_observations"]),
            "best_global_alpha": 0.0,
            "best_spatial_alpha": 0.0,
            "amplitude_calibration": cal_stats,
        },
    )

    # 6. Direct-L12 latent accuracy on dev_calib (compare directly to 7.3a's 0.0836!)
    cal_use = sorted(set(cal_ids))[:16] if args.smoke else sorted(set(cal_ids))
    bi_c = [bank_raw["id_to_idx"][i] for i in cal_use]
    gt_l12_c = bank_raw["l12_global"][bi_c].float()
    bi_tr = [bank_raw["id_to_idx"][i] for i in sorted(set(readout_train_ids)) if i in bank_raw["id_to_idx"]]
    l12_tr_mu = bank_raw["l12_global"][bi_tr].float().mean(dim=0, keepdim=True)
    dev_calib_latent: dict[str, Any] = {}
    for mode in ("first", "avg"):
        per_s = {}
        for subj in train_subjects:
            reg_std = stack.predict_by_id(subj, "val_multirep_x", stack.rows[subj].cal_by_id, cal_use, mode=mode)["reg"]
            pred_l12 = scaler12.inverse_transform(reg_std).float().cpu()
            per_s[subj] = compute_latent_error_metrics(pred_l12, gt_l12_c, train_mean=l12_tr_mu)
        dev_calib_latent[mode] = {
            "centered_cosine": float(np.mean([per_s[s]["centered_cosine"] for s in per_s])),
            "r2_total": float(np.mean([per_s[s]["r2_total"] for s in per_s])),
            "centered_norm_ratio": float(np.mean([per_s[s]["centered_norm_ratio"] for s in per_s])),
            "per_subject_cosine": {s: per_s[s]["centered_cosine"] for s in per_s},
        }
    _log(
        f"Direct-L12 dev_calib (9-subj macro): first l12_g_cos={dev_calib_latent['first']['centered_cosine']:.4f} "
        f"(R2={dev_calib_latent['first']['r2_total']:.4f}) | "
        f"avg l12_g_cos={dev_calib_latent['avg']['centered_cosine']:.4f} "
        f"(R2={dev_calib_latent['avg']['r2_total']:.4f})  [vs 7.2 ridge: first=0.0836, avg=0.1019]"
    )

    # 7. Load frozen Base RAE + DiT-DH-XL; quick dev_calib global-only oracle & g_frac diagnostic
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

    # Diagnostic on exact dev_calib-128 slice (matches 7.3a verbatim; ALWAYS 128 images, even in --smoke!)
    cal_all = sorted(set(cal_ids))
    n_diag = min(128, len(cal_all))
    rng_d = np.random.default_rng(int(args.split_seed))
    diag_ids = [cal_all[i] for i in sorted(rng_d.choice(len(cal_all), size=n_diag, replace=False).tolist())]
    gt_d = s71.load_gt_rgb_256(image_paths, diag_ids)
    gt_d_cn = cn_eval.encode_rgb_tensors(gt_d)
    bi_d = [bank_raw["id_to_idx"][i] for i in diag_ids]
    z_gt_g_only, _, _ = direct_mapper.predict_native_latent(bank_raw["l12_global"][bi_d], global_scale=1.0, spatial_scale=0.0)
    dec_gt_g_only_s0 = decoder.decode(z_gt_g_only, strength=0.0, seed=int(args.seeds[0]))
    gt_g_only_s0, _, _ = score_decoded_images_stage71(dec_gt_g_only_s0, gt_d, mu_rgb, gt_d_cn, diag_ids, cn_eval)
    dec_gt_g_only = decoder.decode(z_gt_g_only, strength=float(args.strength), seed=int(args.seeds[0]))
    gt_g_only_summ, _, _ = score_decoded_images_stage71(dec_gt_g_only, gt_d, mu_rgb, gt_d_cn, diag_ids, cn_eval)
    ceiling_gate = evaluate_dev_calib_ceiling_gate(gt_g_only_summ["convnext_2way"])
    ceiling_payload = {
        "n_images": len(diag_ids),
        "ids_digest": digest(diag_ids),
        "s0_00": {k: float(v) for k, v in gt_g_only_s0.items()},
        "s_locked": {k: float(v) for k, v in gt_g_only_summ.items()},
        "strength_locked": float(args.strength),
        "gate": ceiling_gate,
    }
    write_json(run_dir / "dev_calib_128_ceiling.json", ceiling_payload)
    _log(
        f"dev_calib-128 GT l12_global-only (zero spatial) ceiling: "
        f"@s=0.00 c2w={gt_g_only_s0['convnext_2way']:.4f} pix_r={gt_g_only_s0['pixel_residual_pearson_r']:.4f} ssim={gt_g_only_s0['ssim']:.4f} | "
        f"@s={args.strength} c2w={gt_g_only_summ['convnext_2way']:.4f} pix_r={gt_g_only_summ['pixel_residual_pearson_r']:.4f} ssim={gt_g_only_summ['ssim']:.4f} "
        f"-> gate={ceiling_gate['tier']}"
    )
    if ceiling_gate["stop_before_sealed"] and not args.smoke:
        blocked_report = {
            "stage": "7.4D_direct_l12",
            "smoke": False,
            "sealed_512_blocked_by_ceiling_gate": True,
            "wall_seconds": round(time.time() - t_start, 1),
            "dev_calib_direct_l12_latent_9subj": dev_calib_latent,
            "dev_calib_128_gt_l12_global_only_ceiling": ceiling_payload,
        }
        write_json(run_dir / "stage7_4d_report.json", blocked_report)
        _log(
            f"HARD STOP before sealed_512: dev_calib-128 ceiling c2w={gt_g_only_summ['convnext_2way']:.4f} < 0.75. "
            "Report written; sealed_512 untouched."
        )
        return

    # 8. ONCE sealed_512 evaluation of Direct-L12 (reusing cached Stage 7.3b baseline units!)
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

    eval_direct = s73._eval_mapper_on_sealed_cohort(
        tag="direct_l12",
        args=args, stack=stack, decoder=decoder, mapper=direct_mapper, scaler6=scaler12, bank=bank_raw,
        gt=gt, gt_cn=gt_cn, oracle_z=oracle_z, mu_rgb=mu_rgb, cn_eval=cn_eval, cohort=cohort,
        g_scale=g_lock, s_scale=0.0, strength=float(args.strength),
        units_dir=run_dir / "sealed_eval_units", grid_subject=train_subjects[0],
    )

    # Semantic + CLIP ViT-H on sealed_512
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
                stack, subj, "val_multirep_x", rows_s.ev_by_id, present,
                mode=mode, bank=bank_l12, scaler6=scaler12, gallery_ids=gal_q,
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

    # 9. Paired CIs vs cached Stage 7.3b baseline (`mapper_first_trial` = Stage 7.2 locked, plus ridge & shuffled)
    seeds_use = [int(s) for s in (args.seeds[:1] if args.smoke else args.seeds)]
    ci_draws = 50 if args.smoke else 2000
    ci_metrics = ("convnext_2way", "pixel_residual_pearson_r", "ssim")

    def _paired(label: str, a_map: Mapping[str, Any], b_map: Mapping[str, Any]) -> dict[str, Any]:
        subs = [s for s in train_subjects if s in a_map and s in b_map]
        if not subs:
            return {"contrast": label, "n_subjects": 0, "ci": {}}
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
        _paired("direct_l12_first_locked - direct_l12_first_shuffled", eval_direct["regimes"]["neural_first_locked"], eval_direct["regimes"]["neural_first_shuffled"]),
        _paired("direct_l12_avg_locked - direct_l12_avg_shuffled", eval_direct["regimes"]["neural_avg_locked"], eval_direct["regimes"]["neural_avg_shuffled"]),
        _paired("direct_l12_first_locked - direct_l12_first_s0", eval_direct["regimes"]["neural_first_locked"], eval_direct["regimes"]["neural_first_s0"]),
    ]

    s73_units_dir = Path(args.s73_dir) / "73b" / "sealed_eval_units"
    s73_report_path = Path(args.s73_dir) / "73b" / "73b_sealed_eval.json"
    decision = None
    if not args.smoke and s73_units_dir.is_dir():
        base_first = _load_cached_s73b_regime(
            units_dir=s73_units_dir, prefix="mapper_first_trial", subjects=train_subjects,
            regime="neural_first_locked", seeds=seeds_use,
        )
        base_avg = _load_cached_s73b_regime(
            units_dir=s73_units_dir, prefix="mapper_first_trial", subjects=train_subjects,
            regime="neural_avg_locked", seeds=seeds_use,
        )
        base_ridge = _load_cached_s73b_regime(
            units_dir=s73_units_dir, prefix="ridge", subjects=train_subjects,
            regime="", seeds=seeds_use,
        )
        ci_vs_72_first = _paired("direct_l12_first_locked - stage7_2_locked_first", eval_direct["regimes"]["neural_first_locked"], base_first)
        ci_vs_72_avg = _paired("direct_l12_avg_locked - stage7_2_locked_avg", eval_direct["regimes"]["neural_avg_locked"], base_avg)
        ci_vs_ridge = _paired("direct_l12_first_locked - ridge_single_locked", eval_direct["regimes"]["neural_first_locked"], base_ridge)
        paired_cis = [ci_vs_72_first, ci_vs_72_avg, ci_vs_ridge] + paired_cis

        if s73_report_path.is_file() and base_first:
            r73 = json.loads(s73_report_path.read_text(encoding="utf-8"))
            b_macro = r73["mapper_first_trial_sealed"]["neural_first_locked"]["train_macro"]
            b_clip = r73["semantic_and_clip_vith_sealed"]["train_macro"]["sealed512_single"].get("clip_vith_std_pairwise_2way", 0.0)
            d_macro = eval_direct["summary"]["neural_first_locked"]["train_macro"]
            d_clip = sem_macro["sealed512_single"].get("clip_vith_std_pairwise_2way", 0.0)
            decision = decide_direct_l12_adoption(
                baseline_first_c2w=b_macro["convnext_2way"],
                direct_first_c2w=d_macro["convnext_2way"],
                baseline_first_pix=b_macro["pixel_residual_pearson_r"],
                direct_first_pix=d_macro["pixel_residual_pearson_r"],
                baseline_clip_vith_2way=b_clip,
                direct_clip_vith_2way=d_clip,
                delta_first_c2w_ci=ci_vs_72_first["ci"].get("convnext_2way"),
            )

    # Preview grid on sealed_cohort_12
    grid_dir = run_dir / "grids"
    grid_dir.mkdir(parents=True, exist_ok=True)
    pos_map = {iid: i for i, iid in enumerate(cohort)}
    g_idx = [pos_map[i] for i in grid_12_ids if i in pos_map]
    grid_preview = None
    if len(g_idx) >= 2:
        oracle_dec = decoder.decode(oracle_z, strength=0.0, seed=seeds_use[0])
        cols = [
            ("oracle", oracle_dec[g_idx]),
            ("7.4D_s0", eval_direct["grid_rgb"].get("neural_first_s0", oracle_dec)[g_idx]),
            ("7.4D_direct_l12", eval_direct["grid_rgb"]["neural_first_locked"][g_idx]),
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
        "stage": "7.4D_direct_l12",
        "smoke": bool(args.smoke),
        "wall_seconds": round(time.time() - t_start, 1),
        "sealed_cohort": {
            "n": len(cohort),
            "digest": digest(cohort),
            "sealed_cohort_12_digest": digest(grid_12_ids),
        },
        "training_selection": {
            "target_layer": "l12_global",
            "lambda_clip": float(args.lambda_clip),
            "selected_stage": selected_row["stage"],
            "selected_epoch": int(selected_row["epoch"]),
            "dev_select_single_2way": float(selected_row["dev_select_single_std_pairwise_2way"]),
            "dev_select_single_native_cos": float(selected_row["dev_select_single_native_centered_cosine"]),
            "dev_select_single_clip_vith_2way": float(selected_row.get("dev_select_single_clip_vith_std_pairwise_2way", -1.0)),
            "best_clip_vith_2way": float(best_vith_row.get("dev_select_single_clip_vith_std_pairwise_2way", -1.0)),
            "c1_epochs": len(c1_res["history"]),
            "c2_epochs": len(c2_res["history"]),
        },
        "scalar_amplitude_calibration": {
            **cal_stats,
            "g_frac": float(args.g_frac),
            "g_scale_locked": float(g_lock),
            "s_scale_locked": 0.0,
            "strength_locked": float(args.strength),
        },
        "dev_calib_direct_l12_latent_9subj": dev_calib_latent,
        "dev_calib_128_gt_l12_global_only_ceiling": ceiling_payload,
        "direct_l12_sealed": eval_direct["summary"],
        "semantic_and_clip_vith_sealed": {
            "train_macro": sem_macro,
            "transfer_sub10": sem_sealed.get("sub-10"),
        },
        "paired_cis": paired_cis,
        "decision": decision,
        "grid_preview": grid_preview,
    }
    write_json(run_dir / "stage7_4d_report.json", report)
    _log(
        f"Stage 7.4D DONE in {report['wall_seconds']}s -> "
        f"first_locked c2w={eval_direct['summary']['neural_first_locked']['train_macro']['convnext_2way']:.4f} "
        f"avg_locked c2w={eval_direct['summary']['neural_avg_locked']['train_macro']['convnext_2way']:.4f} "
        f"decision={None if decision is None else decision['verdict']}"
    )


if __name__ == "__main__":
    main()
