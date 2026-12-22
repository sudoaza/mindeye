#!/usr/bin/env python3
"""Stage 7.8 Phase A & D — UBM Information Preservation, Linear Probes & Low-Level Audit.

Strictly read-only diagnostic runner (zero neural network training, zero architectural changes,
zero sealed cohort access).

Supports decoupled GPU/CPU execution so expensive GPUs are never held during CPU-heavy math:
  --mode extract  (fast GPU step, ~1-2 min): Mandatory UBM token audit, sharded extraction
                  of A0 (pre-UBM EEG), A1 (frozen pretrained UBM_L12 tokens), A2 (adapted
                  Stage 7.6b-repair C2 ep04 UBM_L12 tokens), exact verification against saved
                  first-trial tokens & A4 pooled embeddings, plus mapper_holdout & dev_calib
                  predictions for Phase B/C.
  --mode analyze  (pure CPU step, 9 fork workers): §4 reliability on A0..A6 (dual-Gram exact,
                  20 CV splits, 100 null perms), §5-6 5x3 stimulus-disjoint linear probes
                  (P0..P6 primary & stimulus-weighted secondary, K=256 matched capacity,
                  63 individual tokens + incremental over mean pool with FDR/Holm), and §11
                  Phase D low-level RGB descriptor predictability & 21-way matched-distractor
                  retrieval (exact-stimulus & same-concept exclusion + shuffled controls).
  --mode all      Run extract then analyze sequentially.
"""

from __future__ import annotations

import os as _os

for _k, _v in (("OPENBLAS_NUM_THREADS", "1"), ("OMP_NUM_THREADS", "1"), ("MKL_NUM_THREADS", "1")):
    _os.environ.setdefault(_k, _v)

import argparse
import gc
import json
import math
import multiprocessing as mp
import re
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
from safetensors.torch import load_file as load_safetensors_pt, save_file as save_safetensors_pt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_stage7_05_feasibility as s705  # noqa: E402
import run_stage7_1_unified_base as s71  # noqa: E402

DEFAULT_S72_DIR = Path("/workspace/things-eeg2/stage7_2_dual_teacher")
from mindseye.cache import atomic_path, digest, sha256_file, write_json  # noqa: E402
from mindseye.stage5_ubm import TargetStandardScaler  # noqa: E402
from mindseye.stage6_2_rae import (  # noqa: E402
    DiskStreamingSubjectEEGStore,
    verify_and_reshape_ubm_tokens,
)
from mindseye.stage6_protocol import verify_tensor_cache_sha256  # noqa: E402
from mindseye.stage7_1_unified_base import (  # noqa: E402
    STAGE7_1_TRAIN_SUBJECTS,
    freeze_module,
    load_stage71_base_bank,
    partition_mapper_holdout_ids,
    reconstruct_canonical_stage71_splits,
)
from mindseye.stage7_4_direct_l12 import attach_direct_l12_heads  # noqa: E402
from mindseye.stage7_7_diagnostics import (  # noqa: E402
    aggregate_subject_reps,
    assert_zero_sealed_access,
    build_subject_stimulus_index,
    dct2_spatial_4x4,
    decompose_repetition_variance,
    fit_gt_dino_pca,
    holm_bonferroni_adjust,
    verify_dev_representations_manifest,
)
from mindseye.stage7_8_information import (  # noqa: E402
    DESCRIPTOR_NAMES,
    NON_DC_MODES_15,
    STAGE7_8_COV_KS,
    STAGE7_8_MATCHED_CAPACITY_K,
    STAGE7_8_RIDGE_ALPHAS,
    benjamini_hochberg_fdr,
    build_matched_distractor_sets,
    compute_cross_session_reliability,
    cross_fit_descriptor_predictability_from_gram,
    cross_fit_visual_probe_from_grams,
    cross_fit_weighted_repetition_probe_from_gram,
    cross_repetition_covariance_audit_dual,
    evaluate_matched_distractor_retrieval,
    evaluate_visual_predictions,
    extract_low_level_rgb_descriptors,
    make_stimulus_disjoint_folds,
    paired_stimulus_bootstrap_ci,
    set_eigh_device,
)


def _log(msg: str) -> None:
    print(f"[Stage7.8-A/D] {msg}", flush=True)


def _things_concept_from_path(path_str: str | Path) -> str:
    return re.sub(r"^\d+_", "", Path(path_str).parent.name)


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return [_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def _collect_sealed_id_sets(workspace_root: Path) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for name, path, key in [
        ("sealed_512c", workspace_root / "stage7_6" / "run" / "sealed_512c_manifest.json", "sealed_512c_ids"),
        ("sealed_512d", workspace_root / "stage7_6b_repair" / "run" / "sealed_512d_manifest.json", "sealed_512d_ids"),
        ("sealed_512b", workspace_root / "stage7_5_mlp_mapper" / "run" / "sealed_512b_manifest.json", "sealed_512b_ids"),
    ]:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if key in data:
                found[name] = [str(i) for i in data[key]]
    return found


def _inspect_session_metadata(metas: Mapping[str, Mapping[str, Any]], things_root: Path) -> dict[str, Any]:
    """Recover recording session / run metadata from neuro-cache JSONs (`recording_id`)."""
    sample_subj = sorted(metas.keys())[0]
    m0 = metas[sample_subj]
    top_keys = sorted(m0.keys())
    val_rows = m0.get("val_multirep_rows", [])
    row_keys = sorted(val_rows[0].keys()) if val_rows else []
    sess_keys = [
        k for k in row_keys if any(tok in k.lower() for tok in ("session", "run", "block", "day", "file", "recording_id"))
    ]

    # Inspect recording_id structure: e.g. ['things-eeg2', 'sub-01', 'ses-01', 'task-train_run-01']
    has_recording_session = False
    unique_sessions: set[str] = set()
    unique_runs: set[str] = set()
    if val_rows and "recording_id" in val_rows[0]:
        rec0 = val_rows[0]["recording_id"]
        if isinstance(rec0, (list, tuple)) and len(rec0) >= 3 and str(rec0[2]).startswith("ses-"):
            has_recording_session = True
            for r in val_rows:
                rec = r["recording_id"]
                unique_sessions.add(str(rec[2]))
                if len(rec) >= 4:
                    unique_runs.add(f"{rec[2]}/{rec[3]}")

    raw_candidates = []
    if things_root.is_dir():
        for p in sorted(things_root.iterdir()):
            if any(tok in p.name.lower() for tok in ("meta", "session", "eeg", "preprocessed")):
                raw_candidates.append(p.name)

    return {
        "session_metadata_available": bool(has_recording_session),
        "neuro_cache_top_keys": top_keys,
        "val_multirep_row_keys": row_keys,
        "session_like_row_keys": sess_keys,
        "example_sessions_sub01": sorted(unique_sessions),
        "n_unique_runs_sub01": len(unique_runs),
        "things_root_inspected_entries": raw_candidates[:25],
        "note": (
            "Recovered per-trial session (ses-01..ses-04) and run (task-train_run-XX) directly from "
            "neuro-cache `recording_id`; cross-session and within-session reliability reported separately for A0..A6."
            if has_recording_session
            else "No per-trial session/run index found in neuro-cache row metadata."
        ),
    }


# ---------------------------------------------------------------------------
# MODE 1: EXTRACT (Fast GPU step — Mandatory Token Audit + A0/A1/A2 + Holdout)
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_extract_mode(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_root = Path(args.out_dir)
    repr_out = out_root / "representations"
    repr_out.mkdir(parents=True, exist_ok=True)
    _log(f"Starting EXTRACT mode | device={device} out_root={out_root}")

    # 1. Verify persisted Stage 7.6b-repair dev_representations & zero sealed overlap
    sealed_sets = _collect_sealed_id_sets(Path(args.workspace_root))
    repr_dir = Path(args.repr_dir)
    manifest_ver = verify_dev_representations_manifest(repr_dir, sealed_id_sets=sealed_sets, verify_hashes=True)
    manifest = json.loads((repr_dir / "manifest.json").read_text(encoding="utf-8"))
    sel_ids = [str(i) for i in manifest["sel_image_ids"]]
    all_subjects = [str(s) for s in manifest["subjects"]]
    subjects = all_subjects[:2] if args.smoke else all_subjects
    _log(f"Verified Stage 7.6b dev_representations ({len(sel_ids)} stimuli, {len(all_subjects)} subjects, sealed=0)")

    # 2. Canonical splits & neuro-cache stores
    canon = reconstruct_canonical_stage71_splits(
        sub01_s5_neuro_cache_json=args.sub01_s5_neuro_cache_json, split_seed=int(args.split_seed)
    )
    tr_ids = list(canon["train_fit_ids"])
    cal_ids = list(canon["dev_calib_ids"])
    ev_ids = list(canon["dev_eval_ids"])
    vh_ids = list(canon["val_holdout_ids"])
    holdout_pack = partition_mapper_holdout_ids(tr_ids, holdout_fraction=0.20, seed=int(args.train_seed))
    readout_train_ids = list(holdout_pack["readout_train_ids"])
    mapper_holdout_ids = list(holdout_pack["mapper_holdout_ids"])
    assert_zero_sealed_access(sel_ids + cal_ids + mapper_holdout_ids, sealed_sets)
    assert set(mapper_holdout_ids).isdisjoint(set(sel_ids))
    assert set(mapper_holdout_ids).isdisjoint(set(cal_ids))

    cache_paths: dict[str, Path] = {}
    metas: dict[str, dict[str, Any]] = {}
    for subj in all_subjects:
        mp_json = args.neuro_cache_dir / f"{subj}{args.cache_tag}.json"
        sp_path = args.neuro_cache_dir / f"{subj}{args.cache_tag}.safetensors"
        meta = json.loads(mp_json.read_text(encoding="utf-8"))
        verify_tensor_cache_sha256(sp_path, meta.get("tensor_sha256"), label=f"neuro cache ({subj})")
        cache_paths[subj] = sp_path
        metas[subj] = meta

    session_meta = _inspect_session_metadata(metas, Path(args.things_root))
    store = DiskStreamingSubjectEEGStore(cache_paths)
    rows: dict[str, s71.SubjectRows] = {}
    for subj in all_subjects:
        r = s71.build_subject_rows(
            metas[subj], subj, tr_set=set(tr_ids), sel_set=set(sel_ids), cal_set=set(cal_ids),
            eval_set=set(ev_ids), vh_set=set(vh_ids), is_train=True,
        )
        r.positions = store.read_positions(subj)
        rows[subj] = r

    # 3. Load BOTH encoders:
    #    (a) Frozen pretrained UBM_L12 (NO LoRA, NO subject affine, pure universal_brain release v0.1)
    #    (b) Stage 7.6b-repair C2 ep04 adapted stack (exact selected_76b.pt, LoRA + subject affine)
    from universal_brain import load_encoder

    _log("Loading FROZEN pretrained UBM_L12 (facebook/universal-brain-base v0.1, zero LoRA, zero affine)...")
    frozen_ubm = load_encoder("base", device="eeg", revision="v0.1", progress=False).to(device).eval()
    freeze_module(frozen_ubm)
    assert not any("lora_" in n for n, _ in frozen_ubm.named_parameters()), "Frozen UBM must have zero LoRA params!"

    _log("Loading ADAPTED Stage 7.6b-repair C2 ep04 stack...")
    import run_stage7_3 as s73
    stack_76 = s73._build_fresh_stack_from_s67(
        args=args, store=store, rows=rows, train_subjects=all_subjects, device=device
    )
    attach_direct_l12_heads(stack_76.head)
    stack_76.head.to(device)
    s71.load_stage_checkpoint(Path(args.repair_run_dir) / "selected_76b.pt", stack_76)
    freeze_module(stack_76.ubm.backbone)
    freeze_module(stack_76.affine)
    freeze_module(stack_76.head)
    stack_76.ubm.eval(); stack_76.ubm.backbone.eval(); stack_76.affine.eval(); stack_76.head.eval()

    # 4. MANDATORY TOKEN AUDIT (§3) BEFORE full dataset extraction
    _log("Running Mandatory UBM Token Audit (§3)...")
    probe_subj = all_subjects[0]
    p_rows = [rows[probe_subj].sel_by_id[iid][0] for iid in sel_ids[:4]]
    probe_x = store.fetch_rows(probe_subj, "val_multirep_x", p_rows, dtype=torch.float32).to(device)
    probe_pos = rows[probe_subj].positions.to(device).unsqueeze(0).expand(len(p_rows), -1, -1)

    def _frozen_fwd(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        return frozen_ubm(x=x, channel_positions=pos)

    geom_frozen = verify_and_reshape_ubm_tokens(
        _frozen_fwd, probe_x, probe_pos, patch_size=s71.N_EEG_SAMPLES, expected_dim=s71.D_MODEL
    )
    geom_adapted = verify_and_reshape_ubm_tokens(
        stack_76.ubm.forward_tokens, probe_x, probe_pos, patch_size=s71.N_EEG_SAMPLES, expected_dim=s71.D_MODEL
    )

    # Check frozen vs adapted isolation on probe batch
    with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        t_f_probe = _frozen_fwd(probe_x, probe_pos).float()
        t_a_probe = stack_76.encode(probe_x, probe_pos, stack_76.affine_idx[probe_subj]).float()
    iso_cos = float(F.cosine_similarity(t_f_probe.flatten(1), t_a_probe.flatten(1), dim=1).mean().item())
    iso_max_diff = float((t_f_probe - t_a_probe).abs().max().item())
    assert iso_max_diff > 1e-3, f"Frozen and adapted UBM tokens appear identical (max_diff={iso_max_diff})!"

    # Inspect channel names & MNI305 positions across all 9 subjects
    ch_names_ref = metas[all_subjects[0]].get(
        "channels", metas[all_subjects[0]].get("channel_names", metas[all_subjects[0]].get("ch_names", []))
    )
    pos_ref = rows[all_subjects[0]].positions.cpu().numpy().astype(np.float64)
    ch_names_identical = True
    max_pos_diff_across_subj = 0.0
    for s in all_subjects[1:]:
        cn = metas[s].get("channels", metas[s].get("channel_names", metas[s].get("ch_names", [])))
        if cn != ch_names_ref:
            ch_names_identical = False
        pos_s = rows[s].positions.cpu().numpy().astype(np.float64)
        max_pos_diff_across_subj = max(max_pos_diff_across_subj, float(np.max(np.abs(pos_s - pos_ref))))

    # Inspect frozen_ubm architecture metadata
    n_transformer_blocks = None
    for attr in ("blocks", "layers", "transformer", "encoder"):
        sub = getattr(frozen_ubm, attr, None)
        if isinstance(sub, torch.nn.ModuleList):
            n_transformer_blocks = len(sub)
            break
        if sub is not None and hasattr(sub, "layers") and isinstance(sub.layers, torch.nn.ModuleList):
            n_transformer_blocks = len(sub.layers)
            break

    # 5. Extract sharded A0, A1, A2 for aligned dev_select observations (all repetitions!)
    saved_first_tok = load_safetensors_pt(
        str(repr_dir / "stage76b_repair_ubm_tokens_first_trial.safetensors"), device="cpu"
    )["ubm_tokens_pre_pool"]  # [10296, 63, 768]
    saved_s76_preds = load_safetensors_pt(
        str(repr_dir / "stage76b_repair_dev_predictions.safetensors"), device="cpu"
    )
    saved_a4_all = saved_s76_preds["shared_pooled"]  # [41506, 768]

    subj_index = build_subject_stimulus_index(manifest["all_rep_row_alignment"], all_subjects, sel_ids)
    all_rows_meta = manifest["all_rep_row_alignment"]

    shards_manifest: dict[str, Any] = {}
    repro_checks: dict[str, Any] = {}
    validity_stats = {
        "a1_zero_token_frac": [],
        "a2_zero_token_frac": [],
        "a1_nonfinite_count": 0,
        "a2_nonfinite_count": 0,
        "a0_nonfinite_count": 0,
    }

    batch_size = 256
    for s_idx_global, subj in enumerate(subjects):
        entry = subj_index[subj]
        global_rows = entry["row_indices"].tolist()
        val_mr_rows = [int(all_rows_meta[gr]["val_multirep_row_idx"]) for gr in global_rows]
        first_local_pos = [entry["by_stim"][si][0] for si in range(len(sel_ids))]

        p_a0 = repr_out / f"a0_eeg_{subj}.safetensors"
        p_a1 = repr_out / f"a1_frozen_ubm_{subj}.safetensors"
        p_a2 = repr_out / f"a2_adapted_ubm_{subj}.safetensors"

        # Verify if valid sharded files already exist
        if p_a0.is_file() and p_a1.is_file() and p_a2.is_file() and not args.force_extract:
            _log(f"  [{subj}] Loading existing sharded A0/A1/A2 for verification...")
            a0_t = load_safetensors_pt(str(p_a0), device="cpu")["eeg_pre_ubm"]
            a1_t = load_safetensors_pt(str(p_a1), device="cpu")["tokens"]
            a2_t = load_safetensors_pt(str(p_a2), device="cpu")["tokens"]
            a4_check_t = None
        else:
            pos_s = rows[subj].positions.to(device)
            sidx = stack_76.affine_idx[subj]
            buf_a0, buf_a1, buf_a2, buf_a4 = [], [], [], []
            for start in range(0, len(val_mr_rows), batch_size):
                b_rows = val_mr_rows[start : start + batch_size]
                x = store.fetch_rows(subj, "val_multirep_x", b_rows, dtype=torch.float32).to(device)
                pos_b = pos_s.unsqueeze(0).expand(len(b_rows), -1, -1)
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    t_f = _frozen_fwd(x, pos_b)
                    t_a = stack_76.encode(x, pos_b, sidx)
                    p_a = stack_76.head.pool(t_a).float()
                buf_a0.append(x.to(dtype=torch.float16).cpu())
                buf_a1.append(t_f.to(dtype=torch.float16).cpu())
                buf_a2.append(t_a.to(dtype=torch.float16).cpu())
                buf_a4.append(p_a.cpu())
            a0_t = torch.cat(buf_a0, dim=0).contiguous()
            a1_t = torch.cat(buf_a1, dim=0).contiguous()
            a2_t = torch.cat(buf_a2, dim=0).contiguous()
            a4_check_t = torch.cat(buf_a4, dim=0).contiguous()

            for path_out, key_name, tens in (
                (p_a0, "eeg_pre_ubm", a0_t),
                (p_a1, "tokens", a1_t),
                (p_a2, "tokens", a2_t),
            ):
                with atomic_path(path_out) as tmp:
                    save_safetensors_pt({key_name: tens}, str(tmp))

        # Validity & zero-padding audit
        validity_stats["a0_nonfinite_count"] += int((~torch.isfinite(a0_t)).sum().item())
        validity_stats["a1_nonfinite_count"] += int((~torch.isfinite(a1_t)).sum().item())
        validity_stats["a2_nonfinite_count"] += int((~torch.isfinite(a2_t)).sum().item())
        validity_stats["a1_zero_token_frac"].append(float((a1_t.abs().amax(dim=-1) == 0).float().mean().item()))
        validity_stats["a2_zero_token_frac"].append(float((a2_t.abs().amax(dim=-1) == 0).float().mean().item()))

        # Extraction verification against saved first-trial adapted tokens (§3)
        old_slice = saved_first_tok[s_idx_global * len(sel_ids) : (s_idx_global + 1) * len(sel_ids)].float()
        new_slice = a2_t[first_local_pos].float()
        tok_cos = float(F.cosine_similarity(old_slice.flatten(1), new_slice.flatten(1), dim=1, eps=1e-8).mean().item())
        tok_cos_min = float(F.cosine_similarity(old_slice.flatten(1), new_slice.flatten(1), dim=1, eps=1e-8).min().item())
        tok_abs_diff = (old_slice - new_slice).abs()
        tok_max_diff = float(tok_abs_diff.max().item())
        tok_mean_diff = float(tok_abs_diff.mean().item())
        tok_median_diff = float(tok_abs_diff.median().item())
        tok_mean_pool_corr = float(
            torch.corrcoef(torch.stack([old_slice.mean(1).flatten(), new_slice.mean(1).flatten()]))[0, 1].item()
        )

        # Frozen vs adapted divergence per subject
        f_slice = a1_t[first_local_pos].float()
        fa_cos = float(F.cosine_similarity(f_slice.flatten(1), new_slice.flatten(1), dim=1, eps=1e-8).mean().item())

        a4_cos = None
        a4_max_diff = None
        if a4_check_t is not None:
            old_a4 = saved_a4_all[global_rows].float()
            a4_cos = float(F.cosine_similarity(old_a4, a4_check_t, dim=1, eps=1e-8).mean().item())
            a4_max_diff = float((old_a4 - a4_check_t).abs().max().item())

        repro_checks[subj] = {
            "n_rows": int(a2_t.shape[0]),
            "a0_shape": list(a0_t.shape),
            "a1_shape": list(a1_t.shape),
            "a2_shape": list(a2_t.shape),
            "old_vs_new_first_trial_a2_cos_mean": tok_cos,
            "old_vs_new_first_trial_a2_cos_min": tok_cos_min,
            "old_vs_new_first_trial_a2_max_abs_diff": tok_max_diff,
            "old_vs_new_first_trial_a2_mean_abs_diff": tok_mean_diff,
            "old_vs_new_first_trial_a2_median_abs_diff": tok_median_diff,
            "old_vs_new_first_trial_a2_mean_pool_corr": tok_mean_pool_corr,
            "frozen_a1_vs_adapted_a2_cos_mean": fa_cos,
            "a4_repro_cos_mean": a4_cos,
            "a4_repro_max_abs_diff": a4_max_diff,
        }
        shards_manifest[subj] = {
            "a0": {"path": str(p_a0), "sha256": sha256_file(p_a0), "shape": list(a0_t.shape)},
            "a1": {"path": str(p_a1), "sha256": sha256_file(p_a1), "shape": list(a1_t.shape)},
            "a2": {"path": str(p_a2), "sha256": sha256_file(p_a2), "shape": list(a2_t.shape)},
        }
        _log(
            f"  [{subj}] extracted {a2_t.shape[0]} rows | A2 repro cos={tok_cos:.6f} "
            f"(min={tok_cos_min:.6f}, med_diff={tok_median_diff:.5f}, max_diff={tok_max_diff:.2e}, "
            f"pool_r={tok_mean_pool_corr:.6f}) | A1 vs A2 cos={fa_cos:.4f}"
        )
        # Cross-GPU BF16 (RTX 5090 SM_120 vs L4 SM_89) introduces ~1 BF16 ULP (0.0078125) rounding -> cos ~0.99989.
        assert tok_cos > 0.9995, f"A2 extraction mismatch for {subj}: cos={tok_cos}"
        del a0_t, a1_t, a2_t, a4_check_t
        gc.collect()

    # 6. Extract mapper_holdout & dev_calib Stage 7.6b-repair predictions for Phase B/C (§7.2 & §10)
    ho_cache_path = repr_out / "mapper_holdout_and_dev_calib_predictions.safetensors"
    ho_meta_path = repr_out / "mapper_holdout_and_dev_calib_meta.json"
    if not (ho_cache_path.is_file() and ho_meta_path.is_file()) or args.force_extract:
        _log("Extracting Stage 7.6b-repair predictions on mapper_holdout (first & avg) and dev_calib (first)...")
        bank = load_stage71_base_bank(
            Path(args.s72_dir) / "base_bank" / "base_bank_manifest.json",
            load_l02=False, load_l06=False, load_l12=True, load_native_cohort=False,
        )
        rt_idx = [bank["id_to_idx"][i] for i in readout_train_ids if i in bank["id_to_idx"]]
        scaler12 = TargetStandardScaler.fit(bank["l12_global"][rt_idx])
        scaler_s12 = TargetStandardScaler.fit(bank["l12_spatial_4x4"][rt_idx].reshape(len(rt_idx), -1))

        out_tensors: dict[str, torch.Tensor] = {}
        ho_ids_by_subj: dict[str, list[str]] = {}
        cal_ids_by_subj: dict[str, list[str]] = {}

        for subj in all_subjects:
            pos_s = rows[subj].positions.to(device)
            sidx = stack_76.affine_idx[subj]

            # (a) mapper_holdout: ALL reps (for both first-trial & avg spectral shrinkage calibration)
            by_id_tr = rows[subj].train_img_to_trials
            ho_present = [i for i in mapper_holdout_ids if i in by_id_tr and i in bank["id_to_idx"]]
            ho_ids_by_subj[subj] = ho_present
            ho_all_rows: list[int] = []
            ho_first_pos: list[int] = []
            ho_slices: list[tuple[int, int]] = []
            for iid in ho_present:
                rr = by_id_tr[iid]
                a = len(ho_all_rows)
                ho_first_pos.append(a)
                ho_all_rows.extend(int(r) for r in rr)
                ho_slices.append((a, len(ho_all_rows)))

            g_buf = []
            for start in range(0, len(ho_all_rows), batch_size):
                br = ho_all_rows[start : start + batch_size]
                x = store.fetch_rows(subj, "train_x", br, dtype=torch.float32).to(device)
                pos_b = pos_s.unsqueeze(0).expand(len(br), -1, -1)
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    tok = stack_76.encode(x, pos_b, sidx)
                    pl = stack_76.head.pool(tok).float()
                    rg = stack_76.head.reg_proj(pl).float()
                g_buf.append(rg.cpu())
            g_all = scaler12.inverse_transform(torch.cat(g_buf, dim=0)).float()
            g_first = g_all[ho_first_pos].contiguous()
            g_avg = torch.stack([g_all[a:b].mean(dim=0) for a, b in ho_slices], dim=0).contiguous()
            gt_ho = bank["l12_global"][[bank["id_to_idx"][i] for i in ho_present]].float().contiguous()

            out_tensors[f"ho_pred_g_first_{subj}"] = g_first
            out_tensors[f"ho_pred_g_avg_{subj}"] = g_avg
            out_tensors[f"ho_gt_g_{subj}"] = gt_ho

            # (b) dev_calib (first-trial global & spatial, strictly for conditional §10 confirmation)
            by_id_cal = rows[subj].cal_by_id
            cal_present = [i for i in sorted(cal_ids) if i in by_id_cal and i in bank["id_to_idx"]]
            cal_ids_by_subj[subj] = cal_present
            cal_r0 = [int(by_id_cal[i][0]) for i in cal_present]
            cg_buf, cs_buf = [], []
            for start in range(0, len(cal_r0), batch_size):
                br = cal_r0[start : start + batch_size]
                x = store.fetch_rows(subj, "val_multirep_x", br, dtype=torch.float32).to(device)
                pos_b = pos_s.unsqueeze(0).expand(len(br), -1, -1)
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    tok = stack_76.encode(x, pos_b, sidx)
                    pl = stack_76.head.pool(tok).float()
                    rg = stack_76.head.reg_proj(pl).float()
                    sp = stack_76.head.l12_spatial(tok).float()
                cg_buf.append(rg.cpu())
                cs_buf.append(sp.cpu())
            cg = scaler12.inverse_transform(torch.cat(cg_buf, dim=0)).float().contiguous()
            cs = scaler_s12.inverse_transform(torch.cat(cs_buf, dim=0).reshape(len(cal_r0), -1)).float().reshape(len(cal_r0), 16, 768).contiguous()
            out_tensors[f"cal_pred_g_first_{subj}"] = cg
            out_tensors[f"cal_pred_s_first_{subj}"] = cs.to(dtype=torch.float16)

        with atomic_path(ho_cache_path) as tmp:
            save_safetensors_pt(out_tensors, str(tmp))
        write_json(
            ho_meta_path,
            {
                "schema": "stage7_8_holdout_and_calib_preds_v1",
                "sha256": sha256_file(ho_cache_path),
                "ho_ids_by_subj": ho_ids_by_subj,
                "cal_ids_by_subj": cal_ids_by_subj,
                "mapper_holdout_n": len(mapper_holdout_ids),
                "dev_calib_n": len(cal_ids),
                "zero_overlap_with_dev_select": True,
                "zero_overlap_with_dev_calib": True,
            },
        )
        _log(f"Saved mapper_holdout & dev_calib predictions -> {ho_cache_path}")

    token_audit = {
        "schema": "stage7_8_token_audit_v1",
        "smoke": bool(args.smoke),
        "ubm_model": "facebook/universal-brain-base",
        "ubm_revision": "v0.1",
        "n_transformer_blocks": n_transformer_blocks,
        "original_ubm_output_shape_per_obs": [int(geom_frozen["n_tokens"]), int(geom_frozen["token_dim"])],
        "preprocessed_eeg_shape_per_obs": [int(geom_frozen["n_channels"]), int(geom_frozen["n_samples"])],
        "time_patch_samples": int(geom_frozen["patch_size"]),
        "n_channels": int(geom_frozen["n_channels"]),
        "n_time_patches": int(geom_frozen["n_times"]),
        "token_axis_meaning": (
            f"Axis 1 has {geom_frozen['n_tokens']} tokens = {geom_frozen['n_channels']} EEG electrodes "
            f"x {geom_frozen['n_times']} temporal patch ({geom_frozen['n_samples']} samples, patch_size={geom_frozen['patch_size']}). "
            "Each token index c in [0..62] corresponds 1-to-1 to EEG electrode c across the entire stimulus trial window."
        ),
        "temporal_position": (
            f"Single temporal patch (T=1) covering all {geom_frozen['n_samples']} preprocessed EEG samples "
            f"(sfreq={metas[all_subjects[0]].get('frequency_hz', 200.0)} Hz, "
            f"onset_offset_s={metas[all_subjects[0]].get('onset_offset_s', 0.0)}, "
            f"duration_s={metas[all_subjects[0]].get('duration_s', 0.5)}s -> window 0.0–0.5s)."
        ),
        "special_tokens_present": False,
        "special_tokens_verification": (
            f"n_tokens ({geom_frozen['n_tokens']}) == n_channels ({geom_frozen['n_channels']}) * n_times ({geom_frozen['n_times']}); "
            "no CLS or register tokens."
        ),
        "padding_and_masking_rules": (
            "AttentivePool masks tokens where x.abs().amax(dim=-1) == 0; "
            f"observed zero-token fraction across all extracted observations: A1={float(np.mean(validity_stats['a1_zero_token_frac'])):.6f}, "
            f"A2={float(np.mean(validity_stats['a2_zero_token_frac'])):.6f}."
        ),
        "flattening_order": str(geom_frozen["token_order"]),
        "flattening_order_verified_frozen": geom_frozen,
        "flattening_order_verified_adapted": geom_adapted,
        "consistent_token_identity_across_subjects": {
            "channel_names_identical_all_9": ch_names_identical,
            "n_channel_names": len(ch_names_ref),
            "channel_names": list(ch_names_ref),
            "channel_positions_mni_m": pos_ref.tolist(),
            "max_mni_pos_diff_across_9_subjects_m": max_pos_diff_across_subj,
        },
        "systematically_invalid_tokens": (
            validity_stats["a0_nonfinite_count"] > 0
            or validity_stats["a1_nonfinite_count"] > 0
            or validity_stats["a2_nonfinite_count"] > 0
            or float(np.mean(validity_stats["a1_zero_token_frac"])) > 0.0
            or float(np.mean(validity_stats["a2_zero_token_frac"])) > 0.0
        ),
        "validity_stats": validity_stats,
        "frozen_vs_adapted_probe_isolation": {
            "probe_cosine_mean": iso_cos,
            "probe_max_abs_diff": iso_max_diff,
            "frozen_has_zero_lora_params": True,
            "frozen_has_zero_subject_affine": True,
            "all_models_eval_dropout_disabled": True,
        },
        "session_metadata_audit": session_meta,
        "extraction_reproduction_checks": repro_checks,
        "shards_manifest": shards_manifest,
        "dev_representations_verified": manifest_ver,
        "wall_seconds": round(time.time() - t0, 2),
    }

    audit_path = out_root / "token_audit_and_extract_manifest.json"
    write_json(audit_path, _json_safe(token_audit))
    _log(f"EXTRACT COMPLETE in {time.time() - t0:.1f}s -> {audit_path}")
    store.close()
    return token_audit


# ---------------------------------------------------------------------------
# MODE 2: ANALYZE (Pure CPU step — 9 fork workers, zero GPU required!)
# ---------------------------------------------------------------------------

_G_SHARED: dict[str, Any] = {}


def _init_spawn_worker(shared_path: str) -> None:
    """Load shared read-only Phase A/D context into a spawned worker (no OpenMP fork deadlock)."""
    global _G_SHARED
    torch.set_num_threads(1)
    _G_SHARED = torch.load(shared_path, map_location="cpu", weights_only=False)
    set_eigh_device(str(_G_SHARED.get("eigh_device", "cpu")))


def _analyze_one_subject_worker(subj: str) -> tuple[str, dict[str, Any]]:
    """Run complete §4, §5, §6, §11 CPU diagnostics for one subject (cached by config hash)."""
    torch.set_num_threads(1)
    t0 = time.time()
    sh = _G_SHARED
    out_root = Path(sh["out_dir"])
    unit_dir = out_root / "phase_ad_units"
    unit_dir.mkdir(parents=True, exist_ok=True)

    cfg_hash = digest({
        "schema": "stage7_8_subj_ad_v2_cross_session",
        "subj": subj,
        "smoke": sh["smoke"],
        "n_splits": sh["n_splits"],
        "n_perm": sh["n_perm"],
        "n_tokens_eval": sh["n_tokens_eval"],
        "sel_digest": sh["sel_digest"],
        "extract_sha": sh["shards_manifest"][subj]["a2"]["sha256"],
    })
    cache_path = unit_dir / f"{subj}_{cfg_hash[:12]}.pt"
    if cache_path.is_file() and not sh["force_analyze"]:
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        if payload.get("cfg_hash") == cfg_hash:
            _log(f"  [{subj}] Loaded cached Phase A/D unit ({cache_path.name})")
            return subj, payload["result"]

    entry = sh["subj_index"][subj]
    global_rows = entry["row_indices"]
    by_stim = entry["by_stim"]
    row_stims = entry["stim_indices"]
    first_local = np.asarray([r[0] for r in by_stim], dtype=np.int64)
    n_stim = len(by_stim)

    # Load sharded A0, A1, A2 for THIS subject ONLY (strictly bounded RAM!)
    repr_out = out_root / "representations"
    a0 = load_safetensors_pt(str(repr_out / f"a0_eeg_{subj}.safetensors"), device="cpu")["eeg_pre_ubm"].float().numpy()
    a1 = load_safetensors_pt(str(repr_out / f"a1_frozen_ubm_{subj}.safetensors"), device="cpu")["tokens"].float().numpy()
    a2 = load_safetensors_pt(str(repr_out / f"a2_adapted_ubm_{subj}.safetensors"), device="cpu")["tokens"].float().numpy()

    a1_mean = a1.mean(axis=1)  # [N_rows, 768]
    a3 = a2.mean(axis=1)       # [N_rows, 768] Mean-pooled adapted UBM tokens

    # Load A4, A5, A6 and Stage 7.2 ridge DINO_L12 for this subject's rows
    repr_dir = Path(sh["repr_dir"])
    s76_all = load_safetensors_pt(str(repr_dir / "stage76b_repair_dev_predictions.safetensors"), device="cpu")
    a4 = s76_all["shared_pooled"][global_rows].float().numpy()
    a5 = s76_all["pred_dino_l12"][global_rows].float().numpy()
    a6_raw = s76_all["pred_dino_l12_spatial_4x4"][global_rows].float().numpy()
    a6 = a6_raw - a6_raw.mean(axis=1, keepdims=True)  # spatial residual zero-mean convention
    del s76_all, a6_raw

    s72_all = load_safetensors_pt(str(repr_dir / "stage72_dev_predictions.safetensors"), device="cpu")
    s72_ridge = s72_all["pred_dino_l12_ridge"][global_rows].float().numpy()
    del s72_all

    a0_flat = a0.reshape(len(a0), -1)  # [N_rows, 6300]
    a1_flat = a1.reshape(len(a1), -1)  # [N_rows, 48384]
    a2_flat = a2.reshape(len(a2), -1)  # [N_rows, 48384]
    a6_flat = a6.reshape(len(a6), -1)  # [N_rows, 12288]

    def _agg_first_and_avg(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xf = X[first_local].astype(np.float64, copy=False)
        xa = np.stack([X[r].mean(axis=0) for r in by_stim], axis=0).astype(np.float64, copy=False)
        return xf, xa

    # Load GPU-precomputed sample-space Gram matrices if available (local /tmp SSD or /workspace), else compute on CPU
    p_gram_tmp = Path("/tmp/stage7_8_grams") / f"grams_{subj}.safetensors"
    p_gram = p_gram_tmp if p_gram_tmp.is_file() else (repr_out / f"grams_{subj}.safetensors")
    if p_gram.is_file():
        gs = load_safetensors_pt(str(p_gram), device="cpu")
        G_a0_all = gs["G_a0"].double().numpy()
        G_a1_all = gs["G_a1"].double().numpy()
        G_a2_all = gs["G_a2"].double().numpy()
        G_a6_all = gs["G_a6"].double().numpy()
        del gs
    else:
        G_a0_all = (a0_flat @ a0_flat.T).astype(np.float64)
        G_a1_all = (a1_flat @ a1_flat.T).astype(np.float64)
        G_a2_all = (a2_flat @ a2_flat.T).astype(np.float64)
        G_a6_all = (a6_flat @ a6_flat.T).astype(np.float64)

    def _grams_from_all(G_all: np.ndarray) -> dict[str, np.ndarray]:
        n_r = G_all.shape[0]
        G_all_avg = np.empty((n_r, n_stim), dtype=np.float64)
        for si, rlist in enumerate(by_stim):
            G_all_avg[:, si] = G_all[:, rlist].mean(axis=1)
        G_avg_avg = np.empty((n_stim, n_stim), dtype=np.float64)
        for si, rlist in enumerate(by_stim):
            G_avg_avg[si, :] = G_all_avg[rlist, :].mean(axis=0)
        G_first_avg = G_all_avg[first_local] # [n_stim, n_stim]
        return {
            "G_all_all": G_all,
            "G_avg_all": G_all_avg.T,
            "G_all_avg": G_all_avg,
            "G_avg_avg": G_avg_avg,
            "G_first_avg": G_first_avg,
        }

    def _grams_from_lowd(X: np.ndarray) -> dict[str, np.ndarray]:
        X64 = X.astype(np.float64, copy=False)
        G_all = X64 @ X64.T
        return _grams_from_all(G_all)

    # ------------------------------------------------------------------
    # §4. Reproducible information before & after pooling (A0..A6)
    # ------------------------------------------------------------------
    reps_for_rel = [
        ("A0_eeg_pre_ubm", a0_flat, G_a0_all),
        ("A1_frozen_ubm_tokens", a1_flat, G_a1_all),
        ("A2_adapted_ubm_tokens", a2_flat, G_a2_all),
        ("A3_adapted_mean_pool", a3, None),
        ("A4_attentive_pool", a4, None),
        ("A5_direct_dino_l12_global", a5, None),
        ("A6_direct_dino_l12_spatial", a6_flat, G_a6_all),
    ]
    row_sessions = sh["subj_row_sessions"].get(subj)
    reliability: dict[str, Any] = {}
    for rep_id, arr, g_pre in reps_for_rel:
        vd = decompose_repetition_variance(arr, row_stims)
        # Drop huge per-dim arrays before storing
        vd_clean = {k: v for k, v in vd.items() if k not in ("per_dim_signal_var", "per_dim_noise_var")}
        cov = cross_repetition_covariance_audit_dual(
            arr, by_stim,
            n_splits=sh["n_splits"],
            n_perm=sh["n_perm"],
            cov_ks=STAGE7_8_COV_KS,
            seed=20260782 + hash(rep_id) % 997,
            precomputed_gram=g_pre,
        )
        cs_rel = (
            compute_cross_session_reliability(
                arr, by_stim, row_sessions,
                n_cv_folds=5, seed=20260785 + hash(rep_id) % 997, precomputed_gram=g_pre,
            )
            if row_sessions is not None
            else None
        )
        reliability[rep_id] = {
            "variance_decomposition": vd_clean,
            "cross_repetition_covariance": cov,
            "cross_session_reliability": cs_rel,
        }
    _log(f"  [{subj}] §4 reliability complete ({time.time() - t0:.1f}s)")

    # ------------------------------------------------------------------
    # §5 & §6. Matched visual information probes (P0..P6 + K=256 + Secondary weighted reps)
    # ------------------------------------------------------------------
    Y_g = sh["gt_l12_global"]        # [1144, 768]
    Y_s15 = sh["gt_s12_dct15_flat"]  # [1144, 15*768]
    mu_tr = sh["mu_l12_tr"]
    U_gt = sh["U_gt_pca"]
    folds = sh["folds_pack"]

    probe_grams = {
        "P0_eeg": _grams_from_all(G_a0_all),
        "P1_frozen_mean": _grams_from_lowd(a1_mean),
        "P2_frozen_full": _grams_from_all(G_a1_all),
        "P3_adapted_mean": _grams_from_lowd(a3),
        "P4_adapted_full": _grams_from_all(G_a2_all),
        "P5_attentive_pool": _grams_from_lowd(a4),
        "P6_direct_dino_linear": _grams_from_lowd(a5),
    }

    probe_primal_all = {
        "P1_frozen_mean": a1_mean,
        "P3_adapted_mean": a3,
        "P5_attentive_pool": a4,
        "P6_direct_dino_linear": a5,
    }
    probe_primal_avg = {
        pid: _agg_first_and_avg(arr)[1] for pid, arr in probe_primal_all.items()
    }

    probes_primary: dict[str, Any] = {}
    probes_secondary: dict[str, Any] = {}
    probes_k256: dict[str, Any] = {}
    per_stim_store: dict[str, dict[str, np.ndarray]] = {}
    oof_preds_for_distractor: dict[str, dict[str, np.ndarray]] = {}

    for pid, gm in probe_grams.items():
        pr = cross_fit_visual_probe_from_grams(
            G_avg_avg=gm["G_avg_avg"],
            G_first_avg=gm["G_first_avg"],
            Y_global=Y_g,
            Y_spatial_dct15=Y_s15,
            folds_pack=folds,
            G_all_avg=gm["G_all_avg"],
            row_stim_indices=row_stims,
            alphas=STAGE7_8_RIDGE_ALPHAS,
        )
        ev_first = evaluate_visual_predictions(
            pr["oof_first_global"], Y_g, mu_tr, U_gt,
            pred_spatial_dct15=pr["oof_first_spatial_dct15"], gt_spatial_dct15=Y_s15,
            oof_all_reps_global=pr["oof_all_reps_global"], by_stim_rows=by_stim,
            pred_centering_mean=pr["fold_intercepts_global"],
            pred_spatial_dct15_fold_centered=pr["oof_first_spatial_dct15_fold_centered"],
            folds_pack=folds,
        )
        ev_avg = evaluate_visual_predictions(
            pr["oof_avg_global"], Y_g, mu_tr, U_gt,
            pred_spatial_dct15=pr["oof_avg_spatial_dct15"], gt_spatial_dct15=Y_s15,
            pred_centering_mean=pr["fold_intercepts_global"],
            pred_spatial_dct15_fold_centered=pr["oof_avg_spatial_dct15_fold_centered"],
            folds_pack=folds,
        )
        per_stim_store[f"{pid}_first"] = {
            "cosine": ev_first.pop("per_stim_cosine"),
            "two_way": ev_first.pop("per_stim_2way"),
        }
        ev_first.pop("per_stim_infold_2way", None)
        per_stim_store[f"{pid}_avg"] = {
            "cosine": ev_avg.pop("per_stim_cosine"),
            "two_way": ev_avg.pop("per_stim_2way"),
        }
        ev_avg.pop("per_stim_infold_2way", None)
        probes_primary[pid] = {
            "first": ev_first,
            "avg": ev_avg,
            "chosen_alphas_global": pr["chosen_alphas_global"],
            "chosen_alphas_spatial": pr["chosen_alphas_spatial"],
        }
        if pid in ("P4_adapted_full", "P5_attentive_pool"):
            oof_preds_for_distractor[pid] = {
                "first": pr["oof_first_global_fold_centered"] + mu_tr.reshape(1, -1),
                "avg": pr["oof_avg_global_fold_centered"] + mu_tr.reshape(1, -1),
            }

        # Secondary comparison: fit on individual repetitions with equal total weight per stimulus
        sec = cross_fit_weighted_repetition_probe_from_gram(
            G_all_all=gm["G_all_all"],
            G_avg_all=gm["G_avg_all"],
            first_row_indices=first_local,
            row_stim_indices=row_stims,
            Y_global=Y_g,
            folds_pack=folds,
            alphas=STAGE7_8_RIDGE_ALPHAS,
            X_all_primal=probe_primal_all.get(pid),
            X_avg_primal=probe_primal_avg.get(pid),
        )
        sec_f = evaluate_visual_predictions(
            sec["oof_first_global"], Y_g, mu_tr, U_gt,
            pred_centering_mean=sec["fold_intercepts_global"], folds_pack=folds,
        )
        sec_a = evaluate_visual_predictions(
            sec["oof_avg_global"], Y_g, mu_tr, U_gt,
            pred_centering_mean=sec["fold_intercepts_global"], folds_pack=folds,
        )
        sec_f.pop("per_stim_cosine"); sec_f.pop("per_stim_2way"); sec_f.pop("per_stim_infold_2way", None)
        sec_a.pop("per_stim_cosine"); sec_a.pop("per_stim_2way"); sec_a.pop("per_stim_infold_2way", None)
        probes_secondary[pid] = {
            "first": sec_f,
            "avg": sec_a,
            "chosen_alphas_global": sec["chosen_alphas_global"],
        }

    # P6 unmodified direct prediction (A5 global & A6 spatial DCT)
    a5_first, a5_avg = _agg_first_and_avg(a5)
    a6_first, a6_avg = _agg_first_and_avg(a6)
    a6_f_dct = dct2_spatial_4x4(a6_first)
    a6_a_dct = dct2_spatial_4x4(a6_avg)
    a6_f_15 = np.stack([a6_f_dct[:, u, v, :] for (u, v) in NON_DC_MODES_15], axis=1).reshape(n_stim, -1)
    a6_a_15 = np.stack([a6_a_dct[:, u, v, :] for (u, v) in NON_DC_MODES_15], axis=1).reshape(n_stim, -1)

    p6_raw_f = evaluate_visual_predictions(
        a5_first, Y_g, mu_tr, U_gt,
        pred_spatial_dct15=a6_f_15, gt_spatial_dct15=Y_s15,
        oof_all_reps_global=a5.astype(np.float64), by_stim_rows=by_stim,
        folds_pack=folds,
    )
    p6_raw_a = evaluate_visual_predictions(
        a5_avg, Y_g, mu_tr, U_gt,
        pred_spatial_dct15=a6_a_15, gt_spatial_dct15=Y_s15,
        folds_pack=folds,
    )
    per_stim_store["P6_direct_dino_raw_first"] = {
        "cosine": p6_raw_f.pop("per_stim_cosine"),
        "two_way": p6_raw_f.pop("per_stim_2way"),
    }
    p6_raw_f.pop("per_stim_infold_2way", None)
    per_stim_store["P6_direct_dino_raw_avg"] = {
        "cosine": p6_raw_a.pop("per_stim_cosine"),
        "two_way": p6_raw_a.pop("per_stim_2way"),
    }
    p6_raw_a.pop("per_stim_infold_2way", None)
    probes_primary["P6_direct_dino_raw"] = {"first": p6_raw_f, "avg": p6_raw_a}

    # Capacity control: matched input dimensionality K=256 (training-fold-only unsupervised PCA)
    for pid in ("P2_frozen_full", "P4_adapted_full", "P5_attentive_pool"):
        gm = probe_grams[pid]
        pr_k = cross_fit_visual_probe_from_grams(
            G_avg_avg=gm["G_avg_avg"],
            G_first_avg=gm["G_first_avg"],
            Y_global=Y_g,
            Y_spatial_dct15=Y_s15,
            folds_pack=folds,
            alphas=STAGE7_8_RIDGE_ALPHAS,
            matched_capacity_k=STAGE7_8_MATCHED_CAPACITY_K,
        )
        ef = evaluate_visual_predictions(
            pr_k["oof_first_global"], Y_g, mu_tr, U_gt,
            pred_spatial_dct15=pr_k["oof_first_spatial_dct15"], gt_spatial_dct15=Y_s15,
            pred_centering_mean=pr_k["fold_intercepts_global"],
            pred_spatial_dct15_fold_centered=pr_k["oof_first_spatial_dct15_fold_centered"],
            folds_pack=folds,
        )
        ea = evaluate_visual_predictions(
            pr_k["oof_avg_global"], Y_g, mu_tr, U_gt,
            pred_spatial_dct15=pr_k["oof_avg_spatial_dct15"], gt_spatial_dct15=Y_s15,
            pred_centering_mean=pr_k["fold_intercepts_global"],
            pred_spatial_dct15_fold_centered=pr_k["oof_avg_spatial_dct15_fold_centered"],
            folds_pack=folds,
        )
        per_stim_store[f"{pid}_k256_first"] = {"cosine": ef.pop("per_stim_cosine"), "two_way": ef.pop("per_stim_2way")}
        per_stim_store[f"{pid}_k256_avg"] = {"cosine": ea.pop("per_stim_cosine"), "two_way": ea.pop("per_stim_2way")}
        ef.pop("per_stim_infold_2way", None); ea.pop("per_stim_infold_2way", None)
        probes_k256[pid] = {"first": ef, "avg": ea, "chosen_alphas_global": pr_k["chosen_alphas_global"]}
    _log(f"  [{subj}] §5-6 probes + K=256 + weighted reps complete ({time.time() - t0:.1f}s)")

    # ------------------------------------------------------------------
    # §5.3 Individual UBM token analysis (all 63 adapted tokens + incremental vs mean pooling P3)
    # ------------------------------------------------------------------
    n_tok_eval = int(sh["n_tokens_eval"])
    token_results: list[dict[str, Any]] = []
    token_per_stim_cos_inc: dict[str, np.ndarray] = {}
    token_per_stim_2w_inc: dict[str, np.ndarray] = {}
    gm_p3 = probe_grams["P3_adapted_mean"]
    p3_first_cos = per_stim_store["P3_adapted_mean_first"]["cosine"]
    p3_first_2w = per_stim_store["P3_adapted_mean_first"]["two_way"]
    p3_avg_cos = per_stim_store["P3_adapted_mean_avg"]["cosine"]
    p3_avg_2w = per_stim_store["P3_adapted_mean_avg"]["two_way"]

    for t_idx in range(n_tok_eval):
        xt = a2[:, t_idx, :]  # [N_rows, 768]
        xt_f, xt_a = _agg_first_and_avg(xt)
        gm_t_avg_avg = xt_a @ xt_a.T
        gm_t_first_avg = xt_f @ xt_a.T
        # Standalone token probe
        pt = cross_fit_visual_probe_from_grams(
            G_avg_avg=gm_t_avg_avg,
            G_first_avg=gm_t_first_avg,
            Y_global=Y_g,
            Y_spatial_dct15=Y_s15,
            folds_pack=folds,
            alphas=STAGE7_8_RIDGE_ALPHAS,
        )
        et_f = evaluate_visual_predictions(
            pt["oof_first_global"], Y_g, mu_tr, U_gt,
            pred_spatial_dct15=pt["oof_first_spatial_dct15"], gt_spatial_dct15=Y_s15,
            pred_centering_mean=pt["fold_intercepts_global"],
            pred_spatial_dct15_fold_centered=pt["oof_first_spatial_dct15_fold_centered"],
            folds_pack=folds,
        )
        et_a = evaluate_visual_predictions(
            pt["oof_avg_global"], Y_g, mu_tr, U_gt,
            pred_spatial_dct15=pt["oof_avg_spatial_dct15"], gt_spatial_dct15=Y_s15,
            pred_centering_mean=pt["fold_intercepts_global"],
            pred_spatial_dct15_fold_centered=pt["oof_avg_spatial_dct15_fold_centered"],
            folds_pack=folds,
        )
        et_f.pop("per_stim_cosine"); et_f.pop("per_stim_2way"); et_f.pop("per_stim_infold_2way", None)
        et_a.pop("per_stim_cosine"); et_a.pop("per_stim_2way"); et_a.pop("per_stim_infold_2way", None)

        # Incremental probe: [mean_pool, token_t] -> exact sum of raw Gram matrices!
        pt_inc = cross_fit_visual_probe_from_grams(
            G_avg_avg=gm_p3["G_avg_avg"] + gm_t_avg_avg,
            G_first_avg=gm_p3["G_first_avg"] + gm_t_first_avg,
            Y_global=Y_g,
            Y_spatial_dct15=None,
            folds_pack=folds,
            alphas=STAGE7_8_RIDGE_ALPHAS,
        )
        inc_f = evaluate_visual_predictions(
            pt_inc["oof_first_global"], Y_g, mu_tr, U_gt,
            pred_centering_mean=pt_inc["fold_intercepts_global"], folds_pack=folds,
        )
        inc_a = evaluate_visual_predictions(
            pt_inc["oof_avg_global"], Y_g, mu_tr, U_gt,
            pred_centering_mean=pt_inc["fold_intercepts_global"], folds_pack=folds,
        )
        inc_f_cos_arr = inc_f.pop("per_stim_cosine")
        inc_f_2w_arr = inc_f.pop("per_stim_2way")
        inc_f.pop("per_stim_infold_2way", None)
        inc_a_cos_arr = inc_a.pop("per_stim_cosine")
        inc_a_2w_arr = inc_a.pop("per_stim_2way")
        inc_a.pop("per_stim_infold_2way", None)

        token_per_stim_cos_inc[f"tok_{t_idx:02d}_first"] = inc_f_cos_arr - p3_first_cos
        token_per_stim_2w_inc[f"tok_{t_idx:02d}_first"] = inc_f_2w_arr - p3_first_2w
        token_per_stim_cos_inc[f"tok_{t_idx:02d}_avg"] = inc_a_cos_arr - p3_avg_cos
        token_per_stim_2w_inc[f"tok_{t_idx:02d}_avg"] = inc_a_2w_arr - p3_avg_2w

        token_results.append({
            "token_idx": int(t_idx),
            "first": {
                "centered_cosine": float(et_f["centered_cosine"]),
                "pairwise_2way": float(et_f["pairwise_2way"]),
                "oos_r2": float(et_f["oos_r2"]),
                "spatial_dct_mean_corr_15": float(et_f["spatial_dct_mean_corr_15"]),
                "spatial_dct_mean_corr_s2_5modes": float(et_f["spatial_dct_mean_corr_s2_5modes"]),
                "incremental_delta_cosine_vs_mean_pool": float(np.mean(inc_f_cos_arr - p3_first_cos)),
                "incremental_delta_2way_vs_mean_pool": float(np.mean(inc_f_2w_arr - p3_first_2w)),
            },
            "avg": {
                "centered_cosine": float(et_a["centered_cosine"]),
                "pairwise_2way": float(et_a["pairwise_2way"]),
                "oos_r2": float(et_a["oos_r2"]),
                "spatial_dct_mean_corr_15": float(et_a["spatial_dct_mean_corr_15"]),
                "spatial_dct_mean_corr_s2_5modes": float(et_a["spatial_dct_mean_corr_s2_5modes"]),
                "incremental_delta_cosine_vs_mean_pool": float(np.mean(inc_a_cos_arr - p3_avg_cos)),
                "incremental_delta_2way_vs_mean_pool": float(np.mean(inc_a_2w_arr - p3_avg_2w)),
            },
        })
    _log(f"  [{subj}] §5.3 {n_tok_eval} individual tokens complete ({time.time() - t0:.1f}s)")

    # ------------------------------------------------------------------
    # §11 Phase D — Low-level visual property predictability & matched-distractor retrieval
    # ------------------------------------------------------------------
    descs = sh["rgb_descriptors"]
    desc_inputs = {
        "A0_eeg": probe_grams["P0_eeg"],
        "A2_adapted_full_tokens": probe_grams["P4_adapted_full"],
        "A4_attentive_pool": probe_grams["P5_attentive_pool"],
        "A5_pred_dino_l12_global": probe_grams["P6_direct_dino_linear"],
        "A6_pred_dino_l12_spatial": _grams_from_all(G_a6_all),
    }
    descriptor_pred: dict[str, Any] = {}
    for did, gm in desc_inputs.items():
        descriptor_pred[did] = cross_fit_descriptor_predictability_from_gram(
            G_avg_avg=gm["G_avg_avg"],
            G_first_avg=gm["G_first_avg"],
            descriptors=descs,
            descriptor_names=DESCRIPTOR_NAMES,
            folds_pack=folds,
            alphas=STAGE7_8_RIDGE_ALPHAS,
        )

    s72_first, s72_avg = _agg_first_and_avg(s72_ridge)
    retrieval_variants = {
        "stage76b_direct_dino_l12": {"first": a5_first, "avg": a5_avg},
        "stage72_ridge_dino_l12": {"first": s72_first, "avg": s72_avg},
        "P4_adapted_full_probe": oof_preds_for_distractor["P4_adapted_full"],
        "P5_attentive_pool_probe": oof_preds_for_distractor["P5_attentive_pool"],
    }
    matched_distractor: dict[str, Any] = {}
    for excl_tag, d_sets in (
        ("exclude_same_stimulus", sh["distractor_sets_stim"]),
        ("exclude_same_concept", sh["distractor_sets_concept"]),
    ):
        matched_distractor[excl_tag] = {}
        for vname, modes_d in retrieval_variants.items():
            matched_distractor[excl_tag][vname] = {
                m: evaluate_matched_distractor_retrieval(
                    modes_d[m], Y_g, mu_tr, d_sets, n_shuffle=50, seed=20260785
                )
                for m in ("first", "avg")
            }

    res = {
        "subject": subj,
        "wall_seconds": round(time.time() - t0, 2),
        "reliability": reliability,
        "probes_primary": probes_primary,
        "probes_secondary_weighted_reps": probes_secondary,
        "probes_matched_capacity_k256": probes_k256,
        "individual_tokens": token_results,
        "descriptor_predictability": descriptor_pred,
        "matched_distractor_retrieval": matched_distractor,
        "per_stim_store": per_stim_store,
        "token_per_stim_cos_inc": token_per_stim_cos_inc,
        "token_per_stim_2w_inc": token_per_stim_2w_inc,
    }
    with atomic_path(cache_path) as tmp:
        torch.save({"cfg_hash": cfg_hash, "result": res}, tmp)
    _log(f"  [{subj}] ALL Phase A/D complete in {time.time() - t0:.1f}s")
    return subj, res


# ---------------------------------------------------------------------------
# Phase A & D Plotting Helpers (§12)
# ---------------------------------------------------------------------------


def _plot_reliability(rel_macro: Mapping[str, Any], out_path: Path) -> None:
    keys = [
        ("A0_eeg_pre_ubm", "A0\nEEG"),
        ("A1_frozen_ubm_tokens", "A1\nFrozen\nUBM"),
        ("A2_adapted_ubm_tokens", "A2\nAdapted\nUBM"),
        ("A3_adapted_mean_pool", "A3\nMean\nPool"),
        ("A4_attentive_pool", "A4\nAttn\nPool"),
        ("A5_direct_dino_l12_global", "A5\nDirect\nL12 G"),
        ("A6_direct_dino_l12_spatial", "A6\nDirect\nL12 S"),
    ]
    labels = [lbl for _, lbl in keys]
    xs = np.arange(len(keys))
    icc = [rel_macro[k]["single_trial_reliability"] for k, _ in keys]
    avg_r = [rel_macro[k]["averaged_trial_reliability"] for k, _ in keys]
    cv_er = [rel_macro[k]["cv_eff_rank_mean"] for k, _ in keys]
    cv_er_sd = [rel_macro[k]["cv_eff_rank_subj_std"] for k, _ in keys]
    sh_2w = [rel_macro[k]["split_half_2way_mean"] * 100.0 for k, _ in keys]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6), dpi=160)
    w = 0.36
    axes[0].bar(xs - w / 2, icc, w, label="Single-trial ICC", color="#386cb0", alpha=0.88)
    axes[0].bar(xs + w / 2, avg_r, w, label="Averaged-trial Rel", color="#1b9e77", alpha=0.88)
    axes[0].set_xticks(xs); axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylabel("Reliability (Variance Ratio)"); axes[0].set_title("Random-Effects Reliability", fontweight="bold")
    axes[0].legend(fontsize=8); axes[0].grid(axis="y", alpha=0.3); axes[0].set_ylim(0, 1.0)

    axes[1].bar(xs, cv_er, yerr=cv_er_sd, capsize=3, color="#7570b3", alpha=0.88)
    axes[1].set_xticks(xs); axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_ylabel("5-Fold CV Effective Rank"); axes[1].set_title("Reproducible Dimensionality (CV Eff Rank)", fontweight="bold")
    for xi, yi in zip(xs, cv_er):
        axes[1].text(xi, yi + 0.15, f"{yi:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)

    axes[2].bar(xs, sh_2w, color="#d95f02", alpha=0.88)
    axes[2].axhline(50.0, color="gray", linestyle="--", linewidth=1.0, label="Chance (50%)")
    axes[2].set_xticks(xs); axes[2].set_xticklabels(labels, fontsize=8)
    axes[2].set_ylabel("Split-Half 2-Way ID (%)"); axes[2].set_title("Cross-Repetition Identification", fontweight="bold")
    for xi, yi in zip(xs, sh_2w):
        axes[2].text(xi, yi + 0.7, f"{yi:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    axes[2].set_ylim(45, 100); axes[2].legend(fontsize=8); axes[2].grid(axis="y", alpha=0.3)

    fig.suptitle("Stage 7.8 §4 — Representation Reliability Before & After Pooling (9-Subject Macro)", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_visual_probes(
    probes_macro: Mapping[str, Any],
    k256_macro: Mapping[str, Any],
    out_path: Path,
) -> None:
    order = [
        ("P0_eeg", "P0\nEEG"),
        ("P1_frozen_mean", "P1\nFroz\nMean"),
        ("P2_frozen_full", "P2\nFroz\nFull"),
        ("P3_adapted_mean", "P3\nAdap\nMean"),
        ("P4_adapted_full", "P4\nAdap\nFull"),
        ("P5_attentive_pool", "P5\nAttn\nPool"),
        ("P6_direct_dino_raw", "P6\nDirect\nRaw"),
        ("P6_direct_dino_linear", "P6\nDirect\nLin"),
    ]
    xs = np.arange(len(order))
    lbls = [lbl for _, lbl in order]

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 4.8), dpi=160)
    w = 0.36

    # Panel 1: Centered Cosine (first & avg)
    c_f = [probes_macro[k]["first"]["centered_cosine"] for k, _ in order]
    c_a = [probes_macro[k]["avg"]["centered_cosine"] for k, _ in order]
    axes[0].bar(xs - w / 2, c_f, w, label="First-trial EEG", color="#386cb0", alpha=0.88)
    axes[0].bar(xs + w / 2, c_a, w, label="Averaged EEG", color="#1b9e77", alpha=0.88)
    axes[0].set_xticks(xs); axes[0].set_xticklabels(lbls, fontsize=8)
    axes[0].set_ylabel("DINO_L12 Centered Cosine"); axes[0].set_title("Global DINO_L12 Cosine", fontweight="bold")
    axes[0].legend(fontsize=8); axes[0].grid(axis="y", alpha=0.3)

    # Panel 2: Pairwise 2-Way (first & avg + K=256 overlay markers)
    tw_f = [probes_macro[k]["first"]["pairwise_2way"] * 100.0 for k, _ in order]
    tw_a = [probes_macro[k]["avg"]["pairwise_2way"] * 100.0 for k, _ in order]
    axes[1].bar(xs - w / 2, tw_f, w, label="First-trial (native)", color="#386cb0", alpha=0.85)
    axes[1].bar(xs + w / 2, tw_a, w, label="Averaged (native)", color="#1b9e77", alpha=0.85)
    for idx_k, (k, _) in enumerate(order):
        if k in k256_macro:
            axes[1].scatter([idx_k - w / 2], [k256_macro[k]["first"]["pairwise_2way"] * 100.0],
                            color="#e7298a", marker="D", s=45, zorder=6, label="K=256 PCA (first)" if k == "P2_frozen_full" else None)
            axes[1].scatter([idx_k + w / 2], [k256_macro[k]["avg"]["pairwise_2way"] * 100.0],
                            color="#d95f02", marker="^", s=45, zorder=6, label="K=256 PCA (avg)" if k == "P2_frozen_full" else None)
    axes[1].axhline(50.0, color="gray", linestyle="--", linewidth=0.9)
    axes[1].set_xticks(xs); axes[1].set_xticklabels(lbls, fontsize=8)
    axes[1].set_ylabel("Full-Gallery 2-Way ID (%)"); axes[1].set_title("DINO_L12 2-Way (n=1,144) & K=256 Control", fontweight="bold")
    axes[1].set_ylim(48, 95); axes[1].legend(fontsize=7.2, loc="lower right"); axes[1].grid(axis="y", alpha=0.3)

    # Panel 3: Spatial DCT 5-mode correlation (first & avg)
    s_f = [probes_macro[k]["first"].get("spatial_dct_mean_corr_s2_5modes", 0.0) for k, _ in order]
    s_a = [probes_macro[k]["avg"].get("spatial_dct_mean_corr_s2_5modes", 0.0) for k, _ in order]
    axes[2].bar(xs - w / 2, s_f, w, label="First-trial", color="#7570b3", alpha=0.88)
    axes[2].bar(xs + w / 2, s_a, w, label="Averaged", color="#e6ab02", alpha=0.88)
    axes[2].set_xticks(xs); axes[2].set_xticklabels(lbls, fontsize=8)
    axes[2].set_ylabel("Mean Pearson r (5 Spatial DCT Modes)"); axes[2].set_title("Spatial DCT Predictability", fontweight="bold")
    axes[2].legend(fontsize=8); axes[2].grid(axis="y", alpha=0.3)

    fig.suptitle("Stage 7.8 §5-6 — Matched Linear Visual Probes Before & After Pooling (9-Subject Macro)", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_token_heatmap(
    token_macro: Sequence[Mapping[str, Any]],
    ch_names: Sequence[str],
    ch_pos_mni: np.ndarray,
    out_path: Path,
) -> None:
    """Plot 2D MNI scalp topography + posterior-to-anterior sorted heatmap across all 63 UBM tokens."""
    n_tok = len(token_macro)
    names = [ch_names[i] if i < len(ch_names) else f"T{i:02d}" for i in range(n_tok)]
    pos = np.asarray(ch_pos_mni[:n_tok], dtype=np.float64)

    tw_avg = np.array([t["avg"]["pairwise_2way"] * 100.0 for t in token_macro])
    cos_avg = np.array([t["avg"]["centered_cosine"] for t in token_macro])
    dct_avg = np.array([t["avg"]["spatial_dct_mean_corr_s2_5modes"] for t in token_macro])
    inc_2w = np.array([t["avg"]["incremental_delta_2way_vs_mean_pool"] * 100.0 for t in token_macro])

    # Sort tokens from posterior (smallest MNI Y = occipital) to anterior (largest MNI Y = frontal)
    order = np.argsort(pos[:, 1]) if pos.shape == (n_tok, 3) else np.arange(n_tok)

    fig = plt.figure(figsize=(16.5, 6.2), dpi=160)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.1, 1.5])

    # Panel 1: 2D scalp scatter (MNI X left-right vs MNI Y posterior-anterior) colored by 2-way ID
    ax0 = fig.add_subplot(gs[0, 0])
    if pos.shape == (n_tok, 3):
        sc0 = ax0.scatter(pos[:, 0] * 1000, pos[:, 1] * 1000, c=tw_avg, cmap="viridis", s=160, edgecolors="k", linewidths=0.5)
        for i in range(n_tok):
            ax0.text(pos[i, 0] * 1000, pos[i, 1] * 1000, names[i], fontsize=5.5, ha="center", va="center", color="white" if tw_avg[i] < np.percentile(tw_avg, 70) else "black", fontweight="bold")
        plt.colorbar(sc0, ax=ax0, shrink=0.82, label="Avg DINO 2-Way (%)")
        ax0.set_xlabel("MNI X (mm, L → R)"); ax0.set_ylabel("MNI Y (mm, Occipital → Frontal)")
        ax0.set_aspect("equal", adjustable="datalim")
    ax0.set_title("Scalp Topography: DINO 2-Way (Avg)", fontweight="bold")

    # Panel 2: 2D scalp scatter colored by Spatial DCT 5-mode r
    ax1 = fig.add_subplot(gs[0, 1])
    if pos.shape == (n_tok, 3):
        sc1 = ax1.scatter(pos[:, 0] * 1000, pos[:, 1] * 1000, c=dct_avg, cmap="magma", s=160, edgecolors="k", linewidths=0.5)
        for i in range(n_tok):
            ax1.text(pos[i, 0] * 1000, pos[i, 1] * 1000, names[i], fontsize=5.5, ha="center", va="center", color="white" if dct_avg[i] < np.percentile(dct_avg, 70) else "black", fontweight="bold")
        plt.colorbar(sc1, ax=ax1, shrink=0.82, label="Avg Spatial DCT r (5-mode)")
        ax1.set_xlabel("MNI X (mm, L → R)"); ax1.set_ylabel("MNI Y (mm, Occipital → Frontal)")
        ax1.set_aspect("equal", adjustable="datalim")
    ax1.set_title("Scalp Topography: Spatial DCT r (Avg)", fontweight="bold")

    # Panel 3: Posterior-to-anterior normalized heatmap across 4 metrics
    ax2 = fig.add_subplot(gs[0, 2])
    mat = np.stack([cos_avg[order], tw_avg[order], dct_avg[order], inc_2w[order]], axis=1)
    mat_z = (mat - mat.mean(axis=0, keepdims=True)) / np.maximum(mat.std(axis=0, keepdims=True), 1e-8)
    im = ax2.imshow(mat_z, aspect="auto", cmap="RdBu_r", vmin=-2.2, vmax=2.2)
    ax2.set_xticks([0, 1, 2, 3])
    ax2.set_xticklabels(["Global\nCos", "DINO\n2-Way", "Spatial\nDCT r", "Δ 2-Way\nvs Mean"], fontsize=8)
    step = max(1, n_tok // 21)
    ax2.set_yticks(np.arange(0, n_tok, step))
    ax2.set_yticklabels([names[order[i]] for i in range(0, n_tok, step)], fontsize=7)
    ax2.set_ylabel("Channels Sorted Occipital (Top) → Frontal (Bottom)")
    ax2.set_title("Per-Token Z-Scored Information Profile", fontweight="bold")
    plt.colorbar(im, ax=ax2, shrink=0.82, label="Z-score across 63 tokens")

    fig.suptitle("Stage 7.8 §5.3 — Individual Adapted UBM_L12 Token Information Map (63 Electrodes, 9-Subj Macro)", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_matched_distractor(md_macro: Mapping[str, Any], out_path: Path) -> None:
    regimes = ["random", "luma_contrast", "texture_edge", "full_descriptor"]
    r_lbls = ["Random\n(20)", "Luma &\nContrast", "Texture &\nEdge", "Full 20\nDescriptors"]
    variants = [
        ("stage76b_direct_dino_l12", "Stage 7.6b Direct", "#1b9e77"),
        ("stage72_ridge_dino_l12", "Stage 7.2 Ridge", "#d95f02"),
        ("P4_adapted_full_probe", "P4 Adapted Full", "#386cb0"),
        ("P5_attentive_pool_probe", "P5 Attn Pool", "#7570b3"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 4.8), dpi=160)
    xs = np.arange(len(regimes))
    w = 0.19

    for ax, (excl_key, title) in zip(
        axes,
        [
            ("exclude_same_stimulus", "Exclude Same Stimulus Only (First-Trial & Avg)"),
            ("exclude_same_concept", "Exclude Same THINGS Concept (Avg)"),
        ],
    ):
        mode = "avg"
        for i, (vk, vl, col) in enumerate(variants):
            vals = [md_macro[excl_key][vk][mode][r]["pairwise_2way"] * 100.0 for r in regimes]
            ax.bar(xs + (i - 1.5) * w, vals, w, label=vl, color=col, alpha=0.88)
        # Shuffled null reference from stage76b_direct
        null_vals = [md_macro[excl_key]["stage76b_direct_dino_l12"][mode][r]["shuffled_control_2way"] * 100.0 for r in regimes]
        ax.plot(xs, null_vals, "k--o", linewidth=1.2, markersize=4, label="Shuffled Null")
        ax.set_xticks(xs); ax.set_xticklabels(r_lbls, fontsize=9)
        ax.set_ylabel("21-Way Pairwise Identification (%)")
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(45, 92)
        ax.legend(fontsize=8, loc="lower left")
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Stage 7.8 §11.2 — Matched-Distractor DINO_L12 Identification (9-Subject Macro, Averaged EEG)", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_analyze_mode(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    out_root = Path(args.out_dir)
    audit_path = out_root / "token_audit_and_extract_manifest.json"
    if not audit_path.is_file():
        raise FileNotFoundError(f"Missing extraction manifest {audit_path}; run `--mode extract` first.")
    token_audit = json.loads(audit_path.read_text(encoding="utf-8"))

    repr_dir = Path(args.repr_dir)
    manifest = json.loads((repr_dir / "manifest.json").read_text(encoding="utf-8"))
    sel_ids = [str(i) for i in manifest["sel_image_ids"]]
    all_subjects = [str(s) for s in manifest["subjects"]]
    subjects = all_subjects[:2] if args.smoke else all_subjects

    sealed_sets = _collect_sealed_id_sets(Path(args.workspace_root))
    assert_zero_sealed_access(sel_ids, sealed_sets)

    # Canonical splits + train_fit-only GT DINO PCA basis
    canon = reconstruct_canonical_stage71_splits(
        sub01_s5_neuro_cache_json=args.sub01_s5_neuro_cache_json, split_seed=int(args.split_seed)
    )
    tr_ids = list(canon["train_fit_ids"])
    bank = load_stage71_base_bank(
        Path(args.s72_dir) / "base_bank" / "base_bank_manifest.json",
        load_l02=False, load_l06=False, load_l12=True, load_native_cohort=False,
    )
    tr_idx = [bank["id_to_idx"][i] for i in tr_ids if i in bank["id_to_idx"]]
    gt_pca_pack = fit_gt_dino_pca(bank["l12_global"][tr_idx].float().numpy())
    U_gt_pca = np.asarray(gt_pca_pack["components"], dtype=np.float64)

    tstats = load_safetensors_pt(str(repr_dir / "dev_targets_and_stats.safetensors"), device="cpu")
    gt_l12_global = tstats["gt_dino_l12_global"].float().numpy().astype(np.float64)
    gt_s12 = tstats["gt_dino_l12_spatial_4x4"].float().numpy().astype(np.float64)
    gt_s12 = gt_s12 - gt_s12.mean(axis=1, keepdims=True)
    gt_s12_dct = dct2_spatial_4x4(gt_s12)
    gt_s12_dct15_flat = np.stack([gt_s12_dct[:, u, v, :] for (u, v) in NON_DC_MODES_15], axis=1).reshape(len(sel_ids), -1)
    mu_l12_tr = tstats["train_fit_mean_dino_l12"].float().numpy().astype(np.float64)

    # Load all 1,144 dev_select RGB images & compute deterministic 20 descriptors (cached)
    desc_cache = out_root / "dev_select_rgb_descriptors.npz"
    s705_args = argparse.Namespace(
        s70_dir=args.s70_dir, neuro_cache_dir=args.neuro_cache_dir, cache_tag=args.cache_tag,
        sub01_s5_neuro_cache_json=args.sub01_s5_neuro_cache_json, things_root=args.things_root,
        split_seed=args.split_seed, k_per_electrode=32,
    )
    _, image_paths, _, _ = s705._load_subject_splits_and_ubm_designs(s705_args, all_subjects, torch.device("cpu"))
    sel_concepts = [_things_concept_from_path(image_paths[iid]) for iid in sel_ids]

    if desc_cache.is_file():
        d_npz = np.load(desc_cache)
        rgb_descriptors = d_npz["descriptors"].astype(np.float64)
    else:
        _log(f"Computing 20 deterministic low-level RGB descriptors across {len(sel_ids)} dev_select images...")
        gt_rgb = s71.load_gt_rgb_256(image_paths, sel_ids)
        rgb_descriptors, _ = extract_low_level_rgb_descriptors(gt_rgb)
        np.savez(desc_cache, descriptors=rgb_descriptors)
        del gt_rgb
        gc.collect()

    distractor_sets_stim = build_matched_distractor_sets(
        rgb_descriptors, DESCRIPTOR_NAMES, sel_ids,
        stimulus_concepts=sel_concepts, exclude_same_concept=False, k_distractors=20, seed=20260784,
    )
    distractor_sets_concept = build_matched_distractor_sets(
        rgb_descriptors, DESCRIPTOR_NAMES, sel_ids,
        stimulus_concepts=sel_concepts, exclude_same_concept=True, k_distractors=20, seed=20260784,
    )

    folds_pack = make_stimulus_disjoint_folds(sel_ids, n_outer=5, n_inner=3, seed=20260780)
    subj_index = build_subject_stimulus_index(manifest["all_rep_row_alignment"], all_subjects, sel_ids)
    all_rows_meta = manifest["all_rep_row_alignment"]

    # Recover exact 10-20 channel names + per-row recording session (`ses-01..ses-04`) from neuro-cache JSONs
    subj_row_sessions: dict[str, list[str]] = {}
    recovered_channels: list[str] = []
    nc_metas_for_session: dict[str, Any] = {}
    for s in subjects:
        mp_json = args.neuro_cache_dir / f"{s}{args.cache_tag}.json"
        if mp_json.is_file():
            m_s = json.loads(mp_json.read_text(encoding="utf-8"))
            if not recovered_channels and m_s.get("channels"):
                recovered_channels = [str(c) for c in m_s["channels"]]
            if s == subjects[0]:
                nc_metas_for_session[s] = m_s
            vr_s = m_s.get("val_multirep_rows", [])
            g_rows = subj_index[s]["row_indices"].tolist()
            sess_list: list[str] = []
            for gr in g_rows:
                vr_i = int(all_rows_meta[gr]["val_multirep_row_idx"])
                rec = vr_s[vr_i].get("recording_id", ["", "", "unknown", ""])
                sess_list.append(str(rec[2]) if isinstance(rec, (list, tuple)) and len(rec) >= 3 else str(rec))
            subj_row_sessions[s] = sess_list
    if recovered_channels:
        token_audit["consistent_token_identity_across_subjects"]["channel_names"] = recovered_channels
        token_audit["consistent_token_identity_across_subjects"]["n_channel_names"] = len(recovered_channels)
    if nc_metas_for_session:
        token_audit["session_metadata_audit"] = _inspect_session_metadata(nc_metas_for_session, Path(args.things_root))
        m0_nc = next(iter(nc_metas_for_session.values()))
        token_audit["temporal_position"] = (
            f"Single temporal patch (T=1) covering all {token_audit.get('time_patch_samples', 100)} preprocessed EEG samples "
            f"(sfreq={m0_nc.get('frequency_hz', 200.0)} Hz, onset_offset_s={m0_nc.get('onset_offset_s', 0.0)}, "
            f"duration_s={m0_nc.get('duration_s', 0.5)}s -> window 0.0–0.5s)."
        )
        write_json(audit_path, _json_safe(token_audit))

    n_splits = 4 if args.smoke else int(args.n_splits)
    n_perm = 10 if args.smoke else int(args.n_perm)
    n_tokens_eval = 8 if args.smoke else 63
    n_workers = min(int(args.workers), len(subjects))

    _G_SHARED.clear()
    set_eigh_device(str(args.eigh_device))
    _G_SHARED.update({
        "out_dir": str(out_root),
        "repr_dir": str(repr_dir),
        "eigh_device": str(args.eigh_device),
        "smoke": bool(args.smoke),
        "force_analyze": bool(args.force_analyze),
        "n_splits": n_splits,
        "n_perm": n_perm,
        "n_tokens_eval": n_tokens_eval,
        "sel_digest": digest(sel_ids),
        "shards_manifest": token_audit["shards_manifest"],
        "subj_index": subj_index,
        "subj_row_sessions": subj_row_sessions,
        "gt_l12_global": gt_l12_global,
        "gt_s12_dct15_flat": gt_s12_dct15_flat,
        "mu_l12_tr": mu_l12_tr,
        "U_gt_pca": U_gt_pca,
        "folds_pack": folds_pack,
        "rgb_descriptors": rgb_descriptors,
        "distractor_sets_stim": distractor_sets_stim,
        "distractor_sets_concept": distractor_sets_concept,
    })

    _log(
        f"Starting CPU Phase A/D analysis | subjects={len(subjects)} workers={n_workers} "
        f"n_splits={n_splits} n_perm={n_perm} n_tokens={n_tokens_eval}"
    )
    per_subj_out: dict[str, dict[str, Any]] = {}
    if n_workers > 1 and len(subjects) > 1:
        shared_path = out_root / "phase_ad_units" / "_shared_ctx.pt"
        shared_path.parent.mkdir(parents=True, exist_ok=True)
        with atomic_path(shared_path) as tmp:
            torch.save(_G_SHARED, tmp)
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_workers, initializer=_init_spawn_worker, initargs=(str(shared_path),)) as pool:
            for subj, res in pool.imap_unordered(_analyze_one_subject_worker, subjects):
                per_subj_out[subj] = res
    else:
        for subj in subjects:
            s_out, res = _analyze_one_subject_worker(subj)
            per_subj_out[s_out] = res

    # ------------------------------------------------------------------
    # Aggregate Macro Averages, Subject Uncertainty, Paired CIs & FDR/Holm
    # ------------------------------------------------------------------
    # 1. §4 Reliability macro
    rep_ids = list(per_subj_out[subjects[0]]["reliability"].keys())
    rel_macro: dict[str, Any] = {}
    for rid in rep_ids:
        vds = [per_subj_out[s]["reliability"][rid]["variance_decomposition"] for s in subjects]
        covs = [per_subj_out[s]["reliability"][rid]["cross_repetition_covariance"] for s in subjects]
        css = [
            per_subj_out[s]["reliability"][rid]["cross_session_reliability"]
            for s in subjects
            if per_subj_out[s]["reliability"][rid].get("cross_session_reliability") is not None
        ]
        rel_macro[rid] = {
            "single_trial_reliability": float(np.mean([v["single_trial_reliability"] for v in vds])),
            "single_trial_reliability_subj_std": float(np.std([v["single_trial_reliability"] for v in vds])),
            "averaged_trial_reliability": float(np.mean([v["averaged_trial_reliability"] for v in vds])),
            "averaged_trial_reliability_subj_std": float(np.std([v["averaged_trial_reliability"] for v in vds])),
            "total_variance_model": float(np.mean([v["total_variance_model"] for v in vds])),
            "within_stimulus_noise_variance": float(np.mean([v["within_stimulus_noise_variance"] for v in vds])),
            "reproducible_signal_variance": float(np.mean([v["reproducible_signal_variance"] for v in vds])),
            "split_half_cosine_mean": float(np.mean([c["split_half_cosine_mean"] for c in covs])),
            "split_half_cosine_partition_std": float(np.mean([c["split_half_cosine_std"] for c in covs])),
            "split_half_cosine_subj_std": float(np.std([c["split_half_cosine_mean"] for c in covs])),
            "split_half_2way_mean": float(np.mean([c["split_half_2way_mean"] for c in covs])),
            "split_half_2way_partition_std": float(np.mean([c["split_half_2way_std"] for c in covs])),
            "split_half_2way_subj_std": float(np.std([c["split_half_2way_mean"] for c in covs])),
            "raw_eff_rank_mean": float(np.mean([c["raw_eff_rank_mean"] for c in covs])),
            "cv_eff_rank_mean": float(np.mean([c["cv_eff_rank_mean"] for c in covs])),
            "cv_eff_rank_partition_std": float(np.mean([c["cv_eff_rank_std"] for c in covs])),
            "cv_eff_rank_subj_std": float(np.std([c["cv_eff_rank_mean"] for c in covs])),
            "cv_pr_mean": float(np.mean([c["cv_pr_mean"] for c in covs])),
            "n_eigs_above_null_p95": float(np.mean([c["n_eigs_above_null_p95"] for c in covs])),
            "n_eigs_above_null_max_p95": float(np.mean([c["n_eigs_above_null_max_p95"] for c in covs])),
            "cv_var_explained": {
                str(k): float(np.mean([c["cv_var_explained"][str(k)] for c in covs])) for k in STAGE7_8_COV_KS
            },
            "null_split_half_2way_mean": float(np.mean([c["null_summary"]["split_half_2way_mean"] for c in covs])),
            "null_raw_eff_rank_mean": float(np.mean([c["null_summary"]["raw_eff_rank_mean"] for c in covs])),
            "cross_session_n_stimuli": float(np.mean([c["cross_session"]["n_stimuli"] for c in css])) if css else 0.0,
            "cross_session_split_half_cosine": float(np.mean([c["cross_session"]["split_half_cosine"] for c in css])) if css else None,
            "cross_session_split_half_cosine_subj_std": float(np.std([c["cross_session"]["split_half_cosine"] for c in css])) if css else None,
            "cross_session_split_half_2way": float(np.mean([c["cross_session"]["split_half_2way"] for c in css])) if css else None,
            "cross_session_split_half_2way_subj_std": float(np.std([c["cross_session"]["split_half_2way"] for c in css])) if css else None,
            "cross_session_cv_eff_rank": float(np.mean([c["cross_session"]["cv_eff_rank"] for c in css])) if css else None,
            "within_session_n_stimuli": float(np.mean([c["within_session"]["n_stimuli"] for c in css])) if css else 0.0,
            "within_session_split_half_cosine": float(np.mean([c["within_session"]["split_half_cosine"] for c in css])) if css else None,
            "within_session_split_half_2way": float(np.mean([c["within_session"]["split_half_2way"] for c in css])) if css else None,
        }

    # 2. §5-6 Probes macro helper
    def _agg_probe_dict(section_key: str) -> dict[str, Any]:
        pids = list(per_subj_out[subjects[0]][section_key].keys())
        out_m: dict[str, Any] = {}
        scalar_keys = [
            "centered_cosine", "mse", "oos_r2", "top1", "top5", "top10", "median_rank",
            "mean_rank", "pairwise_2way", "spatial_cosine", "spatial_oos_r2",
            "spatial_dct_mean_corr_15", "spatial_dct_mean_corr_s2_5modes",
            "oof_single_trial_reliability", "oof_avg_trial_reliability",
        ]
        for pid in pids:
            out_m[pid] = {}
            for mode in ("first", "avg"):
                dicts = [per_subj_out[s][section_key][pid][mode] for s in subjects]
                m_out: dict[str, Any] = {}
                for k in scalar_keys:
                    vals = [d[k] for d in dicts if k in d]
                    if vals:
                        m_out[k] = float(np.mean(vals))
                        m_out[f"{k}_subj_std"] = float(np.std(vals))
                if "pca_band_corr" in dicts[0]:
                    m_out["pca_band_corr"] = {
                        bk: float(np.mean([d["pca_band_corr"][bk] for d in dicts]))
                        for bk in dicts[0]["pca_band_corr"]
                    }
                    m_out["pca_band_r2"] = {
                        bk: float(np.mean([d["pca_band_r2"][bk] for d in dicts]))
                        for bk in dicts[0]["pca_band_r2"]
                    }
                if "spatial_dct_mode_corr" in dicts[0]:
                    m_out["spatial_dct_mode_corr"] = {
                        mk: float(np.mean([d["spatial_dct_mode_corr"][mk] for d in dicts]))
                        for mk in dicts[0]["spatial_dct_mode_corr"]
                    }
                out_m[pid][mode] = m_out
        return out_m

    probes_primary_macro = _agg_probe_dict("probes_primary")
    probes_secondary_macro = _agg_probe_dict("probes_secondary_weighted_reps")
    probes_k256_macro = _agg_probe_dict("probes_matched_capacity_k256")

    # 3. Primary §6 paired comparisons with stimulus-clustered bootstrap CIs
    pair_specs = [
        ("P2_vs_P0", "P2_frozen_full", "P0_eeg"),
        ("P4_vs_P2", "P4_adapted_full", "P2_frozen_full"),
        ("P4_vs_P5", "P4_adapted_full", "P5_attentive_pool"),
        ("P5_vs_P3", "P5_attentive_pool", "P3_adapted_mean"),
        ("P5_vs_P6_raw", "P5_attentive_pool", "P6_direct_dino_raw"),
        ("P5_vs_P6_linear", "P5_attentive_pool", "P6_direct_dino_linear"),
        ("P4_vs_P5_k256", "P4_adapted_full_k256", "P5_attentive_pool_k256"),
        ("P4_vs_P2_k256", "P4_adapted_full_k256", "P2_frozen_full_k256"),
    ]
    primary_comparisons: dict[str, Any] = {}
    for cname, ca, cb in pair_specs:
        primary_comparisons[cname] = {}
        for mode in ("first", "avg"):
            ka, kb = f"{ca}_{mode}", f"{cb}_{mode}"
            primary_comparisons[cname][mode] = {
                "centered_cosine": paired_stimulus_bootstrap_ci(
                    {s: per_subj_out[s]["per_stim_store"][ka]["cosine"] for s in subjects},
                    {s: per_subj_out[s]["per_stim_store"][kb]["cosine"] for s in subjects},
                    n_boot=4096, seed=20260783,
                ),
                "pairwise_2way": paired_stimulus_bootstrap_ci(
                    {s: per_subj_out[s]["per_stim_store"][ka]["two_way"] for s in subjects},
                    {s: per_subj_out[s]["per_stim_store"][kb]["two_way"] for s in subjects},
                    n_boot=4096, seed=20260784,
                ),
            }

    # 4. §5.3 Individual tokens macro + BH-FDR & Holm correction across all 63 tokens
    ch_names = token_audit["consistent_token_identity_across_subjects"]["channel_names"]
    ch_pos = np.asarray(token_audit["consistent_token_identity_across_subjects"]["channel_positions_mni_m"], dtype=np.float64)
    tokens_macro: list[dict[str, Any]] = []
    inc_pvals_2w_avg: dict[str, float] = {}
    inc_pvals_cos_avg: dict[str, float] = {}

    for ti in range(n_tokens_eval):
        tk = f"tok_{ti:02d}"
        # Stimulus-clustered paired test for incremental gain over mean pooling (avg EEG)
        ci_cos = paired_stimulus_bootstrap_ci(
            {s: per_subj_out[s]["token_per_stim_cos_inc"][f"{tk}_avg"] for s in subjects},
            {s: np.zeros(len(sel_ids), dtype=np.float64) for s in subjects},
            n_boot=2048, seed=20260800 + ti,
        )
        ci_2w = paired_stimulus_bootstrap_ci(
            {s: per_subj_out[s]["token_per_stim_2w_inc"][f"{tk}_avg"] for s in subjects},
            {s: np.zeros(len(sel_ids), dtype=np.float64) for s in subjects},
            n_boot=2048, seed=20260900 + ti,
        )
        inc_pvals_cos_avg[tk] = ci_cos["p_two_sided_boot"]
        inc_pvals_2w_avg[tk] = ci_2w["p_two_sided_boot"]

        row_t: dict[str, Any] = {
            "token_idx": int(ti),
            "channel_name": ch_names[ti] if ti < len(ch_names) else f"T{ti:02d}",
            "mni_pos_m": ch_pos[ti].tolist() if ti < len(ch_pos) else None,
        }
        for mode in ("first", "avg"):
            t_dicts = [per_subj_out[s]["individual_tokens"][ti][mode] for s in subjects]
            row_t[mode] = {k: float(np.mean([d[k] for d in t_dicts])) for k in t_dicts[0]}
        row_t["avg_incremental_cos_ci"] = ci_cos
        row_t["avg_incremental_2way_ci"] = ci_2w
        tokens_macro.append(row_t)

    fdr_cos = benjamini_hochberg_fdr(inc_pvals_cos_avg)
    fdr_2w = benjamini_hochberg_fdr(inc_pvals_2w_avg)
    holm_2w = holm_bonferroni_adjust(inc_pvals_2w_avg)
    for ti, row_t in enumerate(tokens_macro):
        tk = f"tok_{ti:02d}"
        row_t["avg_incremental_cos_fdr_q"] = fdr_cos[tk]
        row_t["avg_incremental_2way_fdr_q"] = fdr_2w[tk]
        row_t["avg_incremental_2way_holm_p"] = holm_2w[tk]

    # 5. §11 Phase D macro (descriptor predictability & matched-distractor retrieval)
    desc_macro: dict[str, Any] = {}
    for did in per_subj_out[subjects[0]]["descriptor_predictability"]:
        desc_macro[did] = {}
        for mode in ("first", "avg"):
            ds = [per_subj_out[s]["descriptor_predictability"][did][mode] for s in subjects]
            desc_macro[did][mode] = {
                "mean_pearson_r": float(np.mean([d["mean_pearson_r"] for d in ds])),
                "mean_oos_r2": float(np.mean([d["mean_oos_r2"] for d in ds])),
                "per_descriptor": {
                    nm: {
                        "pearson_r": float(np.mean([d["per_descriptor"][nm]["pearson_r"] for d in ds])),
                        "oos_r2": float(np.mean([d["per_descriptor"][nm]["oos_r2"] for d in ds])),
                    }
                    for nm in DESCRIPTOR_NAMES
                },
            }

    md_macro: dict[str, Any] = {}
    for excl_tag in ("exclude_same_stimulus", "exclude_same_concept"):
        md_macro[excl_tag] = {}
        for vname in per_subj_out[subjects[0]]["matched_distractor_retrieval"][excl_tag]:
            md_macro[excl_tag][vname] = {}
            for mode in ("first", "avg"):
                md_macro[excl_tag][vname][mode] = {}
                for reg in ("random", "luma_contrast", "texture_edge", "full_descriptor"):
                    rs = [per_subj_out[s]["matched_distractor_retrieval"][excl_tag][vname][mode][reg] for s in subjects]
                    md_macro[excl_tag][vname][mode][reg] = {
                        "pairwise_2way": float(np.mean([r["pairwise_2way"] for r in rs])),
                        "pairwise_2way_subj_std": float(np.std([r["pairwise_2way"] for r in rs])),
                        "top1_of_21": float(np.mean([r["top1_of_21"] for r in rs])),
                        "mean_rank": float(np.mean([r["mean_rank"] for r in rs])),
                        "shuffled_control_2way": float(np.mean([r["shuffled_control"]["pairwise_2way_mean"] for r in rs])),
                        "shuffled_control_top1": float(np.mean([r["shuffled_control"]["top1_of_21_mean"] for r in rs])),
                        "shuffled_control_mean_rank": float(np.mean([r["shuffled_control"]["mean_rank_mean"] for r in rs])),
                    }

    # Strip large numpy arrays from per-subject JSON output
    per_subj_json = {
        s: {
            k: v for k, v in per_subj_out[s].items()
            if k not in ("per_stim_store", "token_per_stim_cos_inc", "token_per_stim_2w_inc")
        }
        for s in subjects
    }

    # Render Phase A & D plots (§12)
    fig_rel = out_root / "fig_reliability_before_after_pooling.png"
    fig_pr = out_root / "fig_visual_probe_before_after_pooling.png"
    fig_tok = out_root / "fig_ubm_token_heatmap.png"
    fig_md = out_root / "fig_matched_distractor_id.png"
    _plot_reliability(rel_macro, fig_rel)
    _plot_visual_probes(probes_primary_macro, probes_k256_macro, fig_pr)
    _plot_token_heatmap(tokens_macro, ch_names, ch_pos, fig_tok)
    _plot_matched_distractor(md_macro, fig_md)

    report = {
        "schema": "stage7_8_phase_ad_information_audit_v1",
        "smoke": bool(args.smoke),
        "zero_neural_training": True,
        "zero_sealed_access": True,
        "wall_seconds": round(time.time() - t0, 2),
        "subjects": subjects,
        "n_stimuli": len(sel_ids),
        "n_splits": n_splits,
        "n_perm": n_perm,
        "n_tokens_eval": n_tokens_eval,
        "token_audit_summary": {
            k: v for k, v in token_audit.items()
            if k not in ("shards_manifest", "dev_representations_verified")
        },
        "reliability_macro": rel_macro,
        "probes_primary_macro": probes_primary_macro,
        "probes_secondary_weighted_reps_macro": probes_secondary_macro,
        "probes_matched_capacity_k256_macro": probes_k256_macro,
        "primary_comparisons_bootstrap": primary_comparisons,
        "individual_tokens_macro": tokens_macro,
        "descriptor_predictability_macro": desc_macro,
        "matched_distractor_retrieval_macro": md_macro,
        "per_subject": per_subj_json,
        "figures": {
            "reliability": str(fig_rel),
            "visual_probes": str(fig_pr),
            "token_heatmap": str(fig_tok),
            "matched_distractor": str(fig_md),
        },
    }
    report_path = out_root / "phase_a_d_information_audit.json"
    write_json(report_path, _json_safe(report))
    _log(f"ANALYZE COMPLETE in {time.time() - t0:.1f}s -> {report_path}")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 7.8 Phase A & D Information Preservation & Low-Level Audit")
    p.add_argument("--mode", choices=("extract", "analyze", "all"), default="all")
    p.add_argument("--workspace-root", type=Path, default=Path("/workspace/things-eeg2"))
    p.add_argument("--repr-dir", type=Path, default=Path("/workspace/things-eeg2/stage7_6b_repair/dev_representations"))
    p.add_argument("--repair-run-dir", type=Path, default=Path("/workspace/things-eeg2/stage7_6b_repair/run"))
    p.add_argument("--s72-dir", type=Path, default=DEFAULT_S72_DIR)
    p.add_argument("--s70-dir", type=Path, default=s71.DEFAULT_S70_DIR)
    p.add_argument("--s67-dir", type=Path, default=s71.DEFAULT_S67_DIR)
    p.add_argument("--a0-artifact-dir", type=Path, default=s71.DEFAULT_A0_DIR)
    p.add_argument("--neuro-cache-dir", type=Path, default=s71.DEFAULT_NEURO_DIR)
    p.add_argument("--cache-tag", type=str, default=s71.DEFAULT_CACHE_TAG)
    p.add_argument("--sub01-s5-neuro-cache-json", type=Path, default=s71.DEFAULT_SUB01_S5_JSON)
    p.add_argument("--things-root", type=Path, default=s71.DEFAULT_THINGS_ROOT)
    p.add_argument("--out-dir", type=Path, default=Path("/workspace/things-eeg2/stage7_8"))
    p.add_argument("--split-seed", type=int, default=20260501)
    p.add_argument("--train-seed", type=int, default=33)
    p.add_argument("--n-splits", type=int, default=20)
    p.add_argument("--n-perm", type=int, default=100)
    p.add_argument("--workers", type=int, default=9)
    p.add_argument("--eigh-device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--force-extract", action="store_true")
    p.add_argument("--force-analyze", action="store_true")
    args = p.parse_args()

    if args.mode in ("extract", "all"):
        run_extract_mode(args)
    if args.mode in ("analyze", "all"):
        run_analyze_mode(args)


if __name__ == "__main__":
    main()
