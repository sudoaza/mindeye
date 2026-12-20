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

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import run_stage7_05_feasibility as s705
import run_stage7_1_unified_base as s71
import run_stage7_3 as s73
from mindseye.generation.recovery_rae import RecoveryRAE
from mindseye.stage5_ubm import TargetStandardScaler
from mindseye.stage6_2_rae import DiskStreamingSubjectEEGStore
from mindseye.stage6_protocol import verify_tensor_cache_sha256
from mindseye.stage7_05_dit import (
    load_rae_base_dit_and_stats,
    verify_base_rae_dit_compatibility,
)
from mindseye.stage7_1_unified_base import (
    STAGE7_1_TRAIN_SUBJECTS,
    STAGE7_1_TRANSFER_SUBJECTS,
    ConvNeXtEvaluator,
    GlobalToSpatialBaseMapper,
    compute_multisubject_paired_cis,
    digest,
    freeze_module,
    load_stage71_base_bank,
    partition_mapper_holdout_ids,
    reconstruct_canonical_stage71_splits,
    reconstruct_native_base_latent,
    score_decoded_images_stage71,
    write_json,
)
from mindseye.stage7_3_bottleneck import collect_mapper_holdout_observations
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
    p.add_argument("--s72-dir", type=Path, default=s73.DEFAULT_S72_DIR)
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
    p.add_argument("--output-dir", type=Path, default=Path("/workspace/things-eeg2/stage7_5"))
    p.add_argument("--split-seed", type=int, default=20260501)
    p.add_argument("--train-seed", type=int, default=33)
    p.add_argument("--k-per-electrode", type=int, default=32)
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
    s72_run_dir = Path(args.s72_dir) / "run"

    # 1. Canonical splits & `sealed_512b` manifest (disjoint from all 5 prior cohorts)
    canon = reconstruct_canonical_stage71_splits(args.sub01_s5_neuro_cache_json, split_seed=int(args.split_seed))
    s512b = build_stage75_sealed_512b_ids(
        cohort_json=args.cohort_json,
        sub01_s5_neuro_cache_json=args.sub01_s5_neuro_cache_json,
        split_seed=int(args.split_seed),
    )
    write_json(run_dir / "sealed_512b_manifest.json", s512b)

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

    cohort = list(s512b["sealed_512b_ids"][:16] if args.smoke else s512b["sealed_512b_ids"])
    grid_12_ids = list(s512b["sealed_cohort_12b_ids"][:4] if args.smoke else s512b["sealed_cohort_12b_ids"])
    _log(
        f"Stage 7.5 MLP mapper | sealed_512b={s512b['digests']['sealed_512b'][:12]} "
        f"pool={s512b['candidate_pool_n']} n_eval={len(cohort)} smoke={args.smoke}"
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

    # 3. Reuse Stage 7.2 bank, scaler6, mu_rgb, frozen stack, and locked ridge mapper
    bank = load_stage71_base_bank(
        Path(args.s72_dir) / "base_bank" / "base_bank_manifest.json",
        load_l02=False, load_l06=True, load_l12=True, load_native_cohort=False,
    )
    scaler6 = TargetStandardScaler.fit(
        bank["l06_global"][[bank["id_to_idx"][i] for i in readout_train_ids if i in bank["id_to_idx"]]]
    )
    mu_rgb, _ = s71.compute_or_load_train_mean_rgb(
        canon["train_fit_ids"],
        image_paths,
        Path(args.s72_dir) / "calibration",
        split_digest=digest({"train": canon["train_fit_ids"], "select": canon["dev_select_ids"], "calib": canon["dev_calib_ids"]}),
    )

    stack = s73._build_fresh_stack_from_s67(args=args, store=store, rows=rows, train_subjects=train_subjects, device=device)
    s71.load_stage_checkpoint(s72_run_dir / "selected_reconstruction.pt", stack)
    freeze_module(stack.ubm.backbone)
    freeze_module(stack.affine)
    freeze_module(stack.head)
    ridge_mapper = GlobalToSpatialBaseMapper.load(s72_run_dir / "phase_d" / "mapper")

    # 4. Collect mapper_holdout first-trial observations (identical to Stage 7.2 ridge fit)
    obs = collect_mapper_holdout_observations(
        train_subjects=train_subjects,
        mapper_holdout_ids=mapper_holdout_ids,
        subj_train_img_to_trials={s: stack.rows[s].train_img_to_trials for s in train_subjects if s in stack.rows},
        predict_rows_fn=lambda s, idxs: stack.predict_rows(s, "train_x", idxs, batch_size=256)["reg"],
        inverse_transform_fn=scaler6.inverse_transform,
        mode="first_trial",
    )
    obs_idx = [bank["id_to_idx"][i] for i in obs["image_ids"]]
    y_l12_global_tr = bank["l12_global"][obs_idx]
    y_l12_spatial4_tr = bank["l12_spatial_4x4"][obs_idx]
    _log(
        f"mapper_holdout first-trial obs: n={obs['pred_sem'].shape[0]} "
        f"unique_images={len(set(obs['image_ids']))}"
    )

    # 5. Fit MLPBaseMapper (grouped OOF, inverse-subject-frequency weights, weighted centering)
    mlp_prefix = run_dir / "mlp_mapper"
    if mlp_prefix.with_suffix(".json").is_file() and not args.smoke:
        mlp_mapper = MLPBaseMapper.load(mlp_prefix)
        mlp_meta = dict(mlp_mapper.metadata)
        _log(f"Resumed MLPBaseMapper from {mlp_prefix} (n_params={mlp_mapper.n_params})")
    else:
        mlp_mapper, mlp_meta = MLPBaseMapper.fit_oof(
            pred_sem_train=obs["pred_sem"],
            train_image_ids=obs["image_ids"],
            y_l12_global_train=y_l12_global_tr,
            y_l12_spatial4_train=y_l12_spatial4_tr,
            train_position_mean=ridge_mapper.train_position_mean,
            hidden_dim=int(args.hidden_dim),
            dropout=float(args.dropout),
            lr=float(args.lr),
            weight_decay=float(args.weight_decay),
            batch_size=int(args.batch_size),
            max_epochs=2 if args.smoke else int(args.max_epochs),
            patience=2 if args.smoke else int(args.patience),
            n_oof_folds=2 if args.smoke else int(args.n_oof_folds),
            seed=int(args.train_seed),
            device=device,
        )
        mlp_mapper.save(mlp_prefix)
        _log(
            f"MLPBaseMapper fitted: n_params={mlp_mapper.n_params} refit_ep={mlp_meta['refit_epochs']} "
            f"oof_g_cos={mlp_meta['oof_global_centered_cosine']:.4f} "
            f"oof_s_cos={mlp_meta['oof_spatial_4x4_cosine']:.4f}"
        )

    # 6. Mandatory dev_calib-128 global-only ceiling gate (abort if < 0.75)
    rae_base = RecoveryRAE("base", device=str(device)).load()
    dit, stat, _ = load_rae_base_dit_and_stats(args.dit_cache_dir, device=device, dit_subpath=args.dit_subpath)
    freeze_module(dit)
    if getattr(rae_base, "model", None) is not None:
        freeze_module(rae_base.model)
    dit.eval()
    compat = verify_base_rae_dit_compatibility(
        rae_base, stat, s71.load_gt_rgb_256(image_paths, cohort[:8]), device=device
    )
    decoder = s71.BaseDecoder(rae_base, dit, stat, bool(compat["rae_already_dit_normalized"]), device)
    cn_eval = ConvNeXtEvaluator(device=device)

    dev_calib_ids = list(cal_ids[: (16 if args.smoke else 128)])
    idx_cal = [bank["id_to_idx"][i] for i in dev_calib_ids]
    gt_g = bank["l12_global"][idx_cal].float()
    gt_s = torch.zeros(len(dev_calib_ids), 16, 768, dtype=torch.float32)
    z_g_only = reconstruct_native_base_latent(
        gt_g, gt_s, ridge_mapper.train_position_mean, global_scale=1.0, spatial_scale=0.0
    )
    rgb_cal_gt = s71.load_gt_rgb_256(image_paths, dev_calib_ids)
    gt_cal_cn = cn_eval.encode_rgb_tensors(rgb_cal_gt)
    rgb_g_only = decoder.decode(z_g_only, strength=float(args.strength), seed=int(args.seeds[0]))
    g_only_metrics, _, _ = score_decoded_images_stage71(rgb_g_only, rgb_cal_gt, mu_rgb, gt_cal_cn, dev_calib_ids, cn_eval)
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

    # 7. Sealed_512b evaluation: BOTH Stage 7.2 locked ridge AND Stage 7.5 MLP mapper
    gt_rgb = s71.load_gt_rgb_256(image_paths, cohort)
    gt_cn = cn_eval.encode_rgb_tensors(gt_rgb)
    oracle_z = s73._ensure_native_16x16_cache(
        rae_base=rae_base,
        image_paths=image_paths,
        image_ids=cohort,
        cache_path=run_dir / "sealed_512b_native.safetensors",
        device=device,
    )
    units_dir = run_dir / "sealed_eval_units"
    units_dir.mkdir(parents=True, exist_ok=True)

    r_amp = ridge_mapper.metadata["amplitude_calibration"]
    r_g_scale = float(args.g_frac) * float(r_amp["global_scale_uncapped"])
    r_s_scale = float(args.s_frac) * float(r_amp["spatial_scale_uncapped"])

    m_amp = mlp_mapper.metadata["amplitude_calibration"]
    m_g_scale = float(args.g_frac) * float(m_amp["global_scale_uncapped"])
    m_s_scale = float(args.s_frac) * float(m_amp["spatial_scale_uncapped"])

    eval_ridge = s73._eval_mapper_on_sealed_cohort(
        tag="ridge_72_locked",
        args=args,
        stack=stack,
        decoder=decoder,
        mapper=ridge_mapper,
        scaler6=scaler6,
        bank=bank,
        gt=gt_rgb,
        gt_cn=gt_cn,
        oracle_z=oracle_z,
        mu_rgb=mu_rgb,
        cn_eval=cn_eval,
        cohort=cohort,
        g_scale=r_g_scale,
        s_scale=r_s_scale,
        strength=float(args.strength),
        units_dir=units_dir,
        grid_subject=train_subjects[0],
    )
    eval_mlp = s73._eval_mapper_on_sealed_cohort(
        tag="mlp_75",
        args=args,
        stack=stack,
        decoder=decoder,
        mapper=mlp_mapper,
        scaler6=scaler6,
        bank=bank,
        gt=gt_rgb,
        gt_cn=gt_cn,
        oracle_z=oracle_z,
        mu_rgb=mu_rgb,
        cn_eval=cn_eval,
        cohort=cohort,
        g_scale=m_g_scale,
        s_scale=m_s_scale,
        strength=float(args.strength),
        units_dir=units_dir,
        grid_subject=train_subjects[0],
    )

    # 8. Paired stimulus-clustered 95% CIs & pre-registered adoption decision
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
            "dit_batch": int(s71.DIT_BATCH),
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
