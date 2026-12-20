#!/usr/bin/env python3
"""Stage 7.5 — MLP mapper (768 -> 1024 -> 12288) on `sealed_512b`.

One-change experiment on top of the frozen Stage 7.2 locked pipeline:
replaces the weighted OOF ridge L06 -> L12 mapper with `MLPBaseMapper`
(768 -> 1024 -> 12288, GELU, dropout 0.1, ~13.4M params). Everything else
(7.2 locked heads, lambda_clip=0.25, frozen DiT-DH-XL + Base RAE,
g_frac=0.50, strength=0.20, DIT_BATCH=16) is unchanged.
"""
from __future__ import annotations

import os

# Thread guard MUST run before numpy/torch import (13.6-core container quota).
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import run_stage7_1_unified_base as s71
import run_stage7_3 as s73
from mindseye.stage7_1_unified_base import (
    DIT_BATCH,
    GlobalToSpatialBaseMapper,
    Standardizer,
    compute_multisubject_paired_cis,
    digest,
    reconstruct_canonical_stage71_splits,
    reconstruct_native_base_latent,
    write_json,
)
from mindseye.stage7_3_bottleneck import (
    collect_mapper_holdout_observations,
    compute_latent_error_metrics,
)
from mindseye.stage7_5_mlp_mapper import (
    MLPBaseMapper,
    build_stage75_sealed_512b_ids,
    decide_mlp_mapper_adoption,
    evaluate_global_only_ceiling_gate,
)


def _log(msg: str) -> None:
    print(f"[Stage7.5] {msg}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 7.5 — MLP mapper on sealed_512b")
    p.add_argument("--s72-dir", type=Path, default=Path("/workspace/things-eeg2/stage7_2/run"))
    p.add_argument("--s71-dir", type=Path, default=Path("/workspace/things-eeg2/stage7_1/run"))
    p.add_argument("--s67-dir", type=Path, default=Path("/workspace/things-eeg2/stage6_7"))
    p.add_argument("--a0-artifact-dir", type=Path, default=Path("/workspace/things-eeg2/stage6_7/a0_artifacts"))
    p.add_argument("--dit-cache-dir", type=Path, default=Path("/workspace/hf"))
    p.add_argument("--cohort-json", type=Path, default=ROOT / "docs/assets/audit/reconstruction_audit.json")
    p.add_argument("--output-dir", type=Path, default=Path("/workspace/things-eeg2/stage7_5"))
    p.add_argument("--split-seed", type=int, default=20260501)
    p.add_argument("--seed", type=int, default=33)
    p.add_argument("--seeds", type=int, nargs="+", default=[20260705, 20260706, 20260707])
    p.add_argument("--g-frac", type=float, default=0.50)
    p.add_argument("--s-frac", type=float, default=1.00)
    p.add_argument("--strength", type=float, default=0.20)
    p.add_argument("--hidden-dim", type=int, default=1024)
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--max-epochs", type=int, default=80)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--n-oof-folds", type=int, default=5)
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def main() -> None:
    t0 = time.time()
    args = parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    thread_env = {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
    _log(f"device={device} gpu={gpu_name} threads(torch)={torch.get_num_threads()} env={thread_env}")

    run_dir = (args.output_dir / "smoke" / "run") if args.smoke else (args.output_dir / "run")
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. Canonical splits & `sealed_512b` manifest (disjoint from all 5 prior cohorts)
    sub01_cache = args.s67_dir / "neuro_caches" / "sub-01_s5_neuro_cache.json"
    splits = reconstruct_canonical_stage71_splits(sub01_cache, split_seed=int(args.split_seed))
    s512b = build_stage75_sealed_512b_ids(
        cohort_json=args.cohort_json,
        sub01_s5_neuro_cache_json=sub01_cache,
        split_seed=int(args.split_seed),
    )
    write_json(run_dir / "sealed_512b_manifest.json", s512b)

    cohort = list(s512b["sealed_512b_ids"][:16] if args.smoke else s512b["sealed_512b_ids"])
    grid_12_ids = list(s512b["sealed_cohort_12b_ids"][:4] if args.smoke else s512b["sealed_cohort_12b_ids"])
    _log(
        f"Stage 7.5 MLP mapper | sealed_512b={s512b['digests']['sealed_512b'][:12]} "
        f"pool={s512b['candidate_pool_n']} n_eval={len(cohort)} smoke={args.smoke}"
    )

    # 2. Load frozen Stage 7.2 locked stack, bank, scaler6, and locked ridge mapper
    train_subjects = [f"sub-{i:02d}" for i in range(1, 10)]
    all_subjects = train_subjects + ["sub-10"]
    bank_manifest = args.s72_dir / "base_bank" / "base_bank_manifest.json"
    bank = s71.load_stage71_base_bank(bank_manifest)
    scaler6 = Standardizer.load(args.s72_dir / "scaler6_l06")
    ridge_mapper = GlobalToSpatialBaseMapper.load(args.s72_dir / "mapper_reg_only")
    stack = s73._load_frozen_s72_stack(args=args, device=device)

    # 3. Collect mapper_holdout first-trial observations (identical to Stage 7.2 ridge fit)
    holdout_ids = list(splits["mapper_holdout_ids"])
    obs = collect_mapper_holdout_observations(
        stack=stack,
        subjects=train_subjects,
        holdout_ids=holdout_ids,
        s67_dir=args.s67_dir,
        scaler6=scaler6,
        bank=bank,
        mode="first",
        device=device,
    )
    _log(
        f"mapper_holdout first-trial obs: n={obs['pred_sem'].shape[0]} "
        f"unique_images={len(set(obs['image_ids']))}"
    )

    # 4. Fit MLPBaseMapper (grouped OOF, inverse-subject-frequency weights, weighted centering)
    mlp_prefix = run_dir / "mlp_mapper"
    if mlp_prefix.with_suffix(".json").is_file() and not args.smoke:
        mlp_mapper = MLPBaseMapper.load(mlp_prefix)
        mlp_meta = dict(mlp_mapper.metadata)
        _log(f"Resumed MLPBaseMapper from {mlp_prefix} (n_params={mlp_mapper.n_params})")
    else:
        mlp_mapper, mlp_meta = MLPBaseMapper.fit_oof(
            pred_sem_train=obs["pred_sem"],
            train_image_ids=obs["image_ids"],
            y_l12_global_train=obs["y_l12_global"],
            y_l12_spatial4_train=obs["y_l12_spatial4"],
            train_position_mean=bank["train_position_mean"],
            hidden_dim=int(args.hidden_dim),
            dropout=float(args.dropout),
            lr=float(args.lr),
            weight_decay=float(args.weight_decay),
            batch_size=int(args.batch_size),
            max_epochs=2 if args.smoke else int(args.max_epochs),
            patience=2 if args.smoke else int(args.patience),
            n_oof_folds=2 if args.smoke else int(args.n_oof_folds),
            seed=int(args.seed),
            device=device,
        )
        mlp_mapper.save(mlp_prefix)
        _log(
            f"MLPBaseMapper fitted: n_params={mlp_mapper.n_params} refit_ep={mlp_meta['refit_epochs']} "
            f"oof_g_cos={mlp_meta['oof_global_centered_cosine']:.4f} "
            f"oof_s_cos={mlp_meta['oof_spatial_4x4_cosine']:.4f}"
        )

    # 5. Mandatory dev_calib-128 global-only ceiling gate (abort if < 0.75)
    decoder, convnext = s71.load_decoder_and_convnext(dit_cache_dir=args.dit_cache_dir, device=device)
    dev_calib_ids = list(splits["dev_calib_ids"][: (16 if args.smoke else 128)])
    gt_g = torch.stack([bank["l12_global"][i] for i in dev_calib_ids], dim=0).float()
    gt_s = torch.zeros(len(dev_calib_ids), 16, 768, dtype=torch.float32)
    z_g_only = reconstruct_native_base_latent(
        gt_g, gt_s, bank["train_position_mean"], global_scale=1.0, spatial_scale=0.0
    )
    rgb_gt = s71.load_gt_rgb_for_ids(dev_calib_ids, s67_dir=args.s67_dir)
    rgb_g_only = decoder.decode(z_g_only, strength=float(args.strength), seed=int(args.seeds[0]))
    g_only_metrics = s71.score_decoded_rgb(rgb_g_only, rgb_gt, convnext=convnext, device=device)
    gate = evaluate_global_only_ceiling_gate(float(g_only_metrics["convnext_2way"]))
    ceil_payload = {
        "n_images": len(dev_calib_ids),
        "ids_digest": digest(dev_calib_ids),
        "global_only_metrics": g_only_metrics,
        "gate": gate,
    }
    write_json(run_dir / "dev_calib_128_ceiling.json", ceil_payload)
    _log(
        f"dev_calib-128 global-only CEILING @s={args.strength}: "
        f"c2w={g_only_metrics['convnext_2way']:.4f} -> gate={gate['tier']}"
    )
    if gate["stop_before_sealed"]:
        _log("HARD STOP: global-only ceiling < 0.75. Aborting before sealed_512b.")
        return

    # 6. Sealed_512b evaluation: BOTH Stage 7.2 locked ridge AND Stage 7.5 MLP mapper
    seeds_use = [int(s) for s in (args.seeds[:1] if args.smoke else args.seeds)]
    units_dir = run_dir / "sealed_eval_units"
    units_dir.mkdir(parents=True, exist_ok=True)

    eval_ridge = s73._eval_mapper_on_sealed_cohort(
        tag="ridge_72_locked",
        mapper=ridge_mapper,
        stack=stack,
        scaler6=scaler6,
        bank=bank,
        cohort=cohort,
        subjects=all_subjects,
        train_subjects=train_subjects,
        s67_dir=args.s67_dir,
        decoder=decoder,
        convnext=convnext,
        seeds=seeds_use,
        g_frac=float(args.g_frac),
        s_frac=float(args.s_frac),
        strength=float(args.strength),
        units_dir=units_dir,
        device=device,
        grade_subject=train_subjects[0],
    )
    eval_mlp = s73._eval_mapper_on_sealed_cohort(
        tag="mlp_75",
        mapper=mlp_mapper,
        stack=stack,
        scaler6=scaler6,
        bank=bank,
        cohort=cohort,
        subjects=all_subjects,
        train_subjects=train_subjects,
        s67_dir=args.s67_dir,
        decoder=decoder,
        convnext=convnext,
        seeds=seeds_use,
        g_frac=float(args.g_frac),
        s_frac=float(args.s_frac),
        strength=float(args.strength),
        units_dir=units_dir,
        device=device,
        grade_subject=train_subjects[0],
    )

    # 7. Paired stimulus-clustered 95% CIs & pre-registered adoption decision
    ci_draws = 50 if args.smoke else 2000
    ci_metrics = ("convnext_2way", "pixel_residual_pearson_r", "ssim")

    def _paired(label: str, a_map: Mapping[str, Any], b_map: Mapping[str, Any]) -> dict[str, Any]:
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

    ci_first = _paired("mlp_75_first_locked - ridge_72_first_locked", eval_mlp["regimes"]["neural_first_locked"], eval_ridge["regimes"]["neural_first_locked"])
    ci_avg = _paired("mlp_75_avg_locked - ridge_72_avg_locked", eval_mlp["regimes"]["neural_avg_locked"], eval_ridge["regimes"]["neural_avg_locked"])
    ci_shuf = _paired("mlp_75_first_locked - mlp_75_first_shuffled", eval_mlp["regimes"]["neural_first_locked"], eval_mlp["regimes"]["neural_first_shuffled"])
    ci_s0 = _paired("mlp_75_first_locked - mlp_75_first_s0", eval_mlp["regimes"]["neural_first_locked"], eval_mlp["regimes"]["neural_first_s0"])

    b_m = eval_ridge["summary"]["neural_first_locked"]["train_macro"]
    m_m = eval_mlp["summary"]["neural_first_locked"]["train_macro"]
    decision = decide_mlp_mapper_adoption(
        baseline_first_c2w=b_m["convnext_2way"],
        mlp_first_c2w=m_m["convnext_2way"],
        baseline_first_pix=b_m["pixel_residual_pearson_r"],
        mlp_first_pix=m_m["pixel_residual_pearson_r"],
        baseline_first_ssim=b_m["ssim"],
        mlp_first_ssim=m_m["ssim"],
        delta_first_c2w_ci=ci_first["ci"]["convnext_2way"],
    )

    report = {
        "stage": "7.5_mlp_mapper",
        "smoke": bool(args.smoke),
        "hardware": {
            "gpu": gpu_name,
            "host_cpu": "AMD EPYC 7713 @ ~1.5 GHz",
            "container_cpu_quota_cores": 13.6,
            "thread_env": thread_env,
        },
        "design": {
            "mapper": f"MLP {obs['pred_sem'].shape[1]}->{args.hidden_dim}->12288, GELU, dropout={args.dropout}",
            "n_params": mlp_mapper.n_params,
            "g_frac": float(args.g_frac),
            "s_frac": float(args.s_frac),
            "strength": float(args.strength),
            "dit_batch": int(DIT_BATCH),
        },
        "sealed_cohort": {
            "name": "sealed_512b",
            "n": len(cohort),
            "digest": digest(cohort),
            "sealed_cohort_12b_digest": digest(grid_12_ids),
        },
        "dev_calib_128_ceiling": ceil_payload,
        "mlp_mapper_meta": mlp_meta,
        "ridge_72_locked_sealed": eval_ridge["summary"],
        "mlp_75_sealed": eval_mlp["summary"],
        "paired_cis": [ci_first, ci_avg, ci_shuf, ci_s0],
        "decision": decision,
        "wall_seconds": round(time.time() - t0, 1),
    }
    write_json(run_dir / "stage7_5_report.json", report)
    _log(
        f"Stage 7.5 DONE in {report['wall_seconds']}s -> "
        f"ridge_72={b_m['convnext_2way']:.4f} mlp_75={m_m['convnext_2way']:.4f} "
        f"verdict={decision['verdict']}"
    )


if __name__ == "__main__":
    main()
