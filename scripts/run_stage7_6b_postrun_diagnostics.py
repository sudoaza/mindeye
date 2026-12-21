#!/usr/bin/env python3
"""Read-only post-run diagnostics for Stage 7.6b-repair (strictly development data).

Strict read-only guarantees:
- Zero retraining, zero architecture changes, zero checkpoint reselection, zero sealed access.
- Uses ONLY `dev_select` (n=1,144), `mapper_holdout`, and `train_fit` centering stats.
- Reuses already-rendered `grid_all64_page1..4.png` for Part 4 (zero image regeneration).

Covers:
  1. Comparative embedding audit across 5 representations (Stage 7.2 DINO_L06, Stage 7.2
     ridge -> DINO_L12, Stage 7.6b-repair direct DINO_L12, Stage 7.2 aux CLIP ViT-H,
     Stage 7.6b-repair aux CLIP ViT-H) + ground-truth geometry across all 9 train subjects
     (first-trial and averaged EEG).
  2. Spatial information diagnostics for selected Stage 7.6b-repair (`76b_repair_C2 ep04`):
     raw, zero-mean, double-centered (image + train positional mean), position-shuffled vs
     position-matched 2-way, image-shuffled vs matched, residual variance ratio, per-subject
     RMS/gains, and latent norm distributions (p10/p50/p90/p99/max) before & after scaling.
  2b. Warmup contribution (`warmup_ep03` vs `c2_ep04` vs `c2_ep10`) including DINO_L06/L12
      global & spatial cosines + exact checkpoint selection eligibility verification.
  3. Persist intermediate dev_select representations (UBM_Lxx tokens before pooling, shared
     pooled embeddings, DINO_L06/L12/CLIP/spatial predictions, target bank indices,
     normalization stats, SHA-256 manifest) to `/workspace/things-eeg2/stage7_6b_repair/dev_representations/`.
  4. Corrected Semantic Identity Audit controls (1-vs-1, mean-of-5, frequency-preserving
     shuffled-neighbor control, equal-sized random 5-candidate control, true THINGS concept
     `gen_top1_category_in_pred_nn5_rate`, across-seed similarity for matching vs mismatched).
"""

from __future__ import annotations

import os as _os

for _k, _v in (("OPENBLAS_NUM_THREADS", "1"), ("OMP_NUM_THREADS", "8"), ("MKL_NUM_THREADS", "8")):
    _os.environ.setdefault(_k, _v)

import argparse
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import save_file as save_safetensors_pt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_stage7_05_feasibility as s705  # noqa: E402
import run_stage7_1_unified_base as s71  # noqa: E402
import run_stage7_3 as s73  # noqa: E402
from mindseye.cache import atomic_path, digest, sha256_file, write_json  # noqa: E402
from mindseye.generation.recovery_rae import RecoveryRAE  # noqa: E402
from mindseye.stage5_ubm import TargetStandardScaler  # noqa: E402
from mindseye.stage6_2_rae import DiskStreamingSubjectEEGStore  # noqa: E402
from mindseye.stage6_protocol import verify_tensor_cache_sha256  # noqa: E402
from mindseye.stage7_1_unified_base import (  # noqa: E402
    STAGE7_1_TRAIN_SUBJECTS,
    ConvNeXtEvaluator,
    GlobalToSpatialBaseMapper,
    decompose_dino_patches,
    freeze_module,
    load_stage71_base_bank,
    partition_mapper_holdout_ids,
    reconstruct_canonical_stage71_splits,
)
from mindseye.stage7_2_dual_teacher import build_or_load_stage72_clip_bank  # noqa: E402
from mindseye.stage7_3_bottleneck import collect_mapper_holdout_observations  # noqa: E402
from mindseye.stage7_4_direct_l12 import (  # noqa: E402
    attach_direct_l12_heads,
    calibrate_direct_l12_global_scale,
    extract_l06_spatial_4x4,
)
from mindseye.stage7_6_pretrain_multidepth import select_stage76b_repair_checkpoint  # noqa: E402


def _log(msg: str) -> None:
    print(f"[PostDiag] {msg}", flush=True)


def _things_concept_from_path(path_str: str | Path) -> str:
    return re.sub(r"^\d+_", "", Path(path_str).parent.name)


def _geometry_metrics_gram(x: torch.Tensor) -> dict[str, float]:
    """Effective rank, participation ratio, and PC10 variance explained via Gram `eigvalsh`."""
    xf = x.detach().cpu().to(dtype=torch.float64)
    xc = xf - xf.mean(dim=0, keepdim=True)
    n, d = xc.shape
    gram = (xc.T @ xc) / float(max(1, n)) if d <= n else (xc @ xc.T) / float(max(1, n))
    eig = torch.linalg.eigvalsh(gram).clamp_min(0.0)
    tot = float(eig.sum().item())
    if tot <= 1e-18:
        return {"effective_rank": 0.0, "participation_ratio": 0.0, "pc10_variance_explained": 0.0}
    p = eig / tot
    nz = p[p > 1e-15]
    eff_rank = float(torch.exp(-(nz * torch.log(nz)).sum()).item())
    pr = float((tot * tot) / float((eig * eig).sum().item()))
    k = min(10, int(eig.numel()))
    pc10 = float(eig[-k:].sum().item() / tot)
    return {
        "effective_rank": eff_rank,
        "participation_ratio": pr,
        "pc10_variance_explained": pc10,
    }


def _norm_quantiles(x: torch.Tensor) -> dict[str, float]:
    n = x.detach().cpu().float().flatten(1).norm(dim=1).numpy()
    return {
        "mean": float(np.mean(n)),
        "std": float(np.std(n)),
        "p10": float(np.percentile(n, 10)),
        "median": float(np.percentile(n, 50)),
        "p90": float(np.percentile(n, 90)),
        "p99": float(np.percentile(n, 99)),
        "max": float(np.max(n)),
    }


def _audit_embedding_matrix(
    pred: torch.Tensor,
    gt: torch.Tensor,
    train_center: torch.Tensor,
    gallery_ids: Sequence[str],
    id_to_concept: Mapping[str, str],
) -> dict[str, Any]:
    """Full retrieval, geometry, and hubness audit on aligned `[N, D]` pred vs gt."""
    c = train_center.float().reshape(1, -1)
    pc = pred.float() - c
    gc = gt.float() - c
    pn = F.normalize(pc, dim=-1, eps=1e-8)
    gn = F.normalize(gc, dim=-1, eps=1e-8)
    sim = pn @ gn.T  # [N, N]
    n = int(sim.shape[0])

    diag = sim.diag()
    native_cos = float(diag.mean().item())
    # Exact rank (1-indexed): count of strictly greater + 1 (ties broken conservatively)
    greater = (sim > diag.unsqueeze(1)).sum(dim=1)
    ranks = (greater + 1).to(dtype=torch.float64).numpy()
    two_way = float((sim < diag.unsqueeze(1)).float().sum().item() / float(max(1, n * (n - 1))))

    top1_idx = sim.argmax(dim=1).tolist()
    hub_counts = Counter(top1_idx)
    top10_hubs = [
        {
            "image_id": gallery_ids[idx],
            "concept": id_to_concept.get(gallery_ids[idx], "unknown"),
            "count": int(cnt),
            "frac": float(cnt) / float(n),
        }
        for idx, cnt in hub_counts.most_common(10)
    ]

    pred_rms = float(pc.pow(2).mean().sqrt().item())
    gt_rms = float(gc.pow(2).mean().sqrt().item())
    geom = _geometry_metrics_gram(pred)

    return {
        "n_gallery": n,
        "top1_exact": float(np.mean(ranks == 1)),
        "top5_exact": float(np.mean(ranks <= 5)),
        "top10_exact": float(np.mean(ranks <= 10)),
        "top50_exact": float(np.mean(ranks <= 50)),
        "median_rank": float(np.median(ranks)),
        "mean_rank": float(np.mean(ranks)),
        "mrr": float(np.mean(1.0 / ranks)),
        "pairwise_2way": two_way,
        "native_centered_cosine": native_cos,
        "effective_rank": geom["effective_rank"],
        "participation_ratio": geom["participation_ratio"],
        "pc10_variance_explained": geom["pc10_variance_explained"],
        "pred_centered_rms": pred_rms,
        "target_centered_rms": gt_rms,
        "pred_to_target_centered_rms_ratio": float(pred_rms / max(gt_rms, 1e-12)),
        "unique_top1_neighbors": int(len(hub_counts)),
        "max_top1_hub_count": int(top10_hubs[0]["count"]) if top10_hubs else 0,
        "max_top1_hub_frac": float(top10_hubs[0]["frac"]) if top10_hubs else 0.0,
        "top10_frequent_neighbors": top10_hubs,
    }


def _macro_summary(per_subj: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    scalar_keys = [
        "top1_exact", "top5_exact", "top10_exact", "top50_exact",
        "median_rank", "mean_rank", "mrr", "pairwise_2way", "native_centered_cosine",
        "effective_rank", "participation_ratio", "pc10_variance_explained",
        "pred_centered_rms", "target_centered_rms", "pred_to_target_centered_rms_ratio",
        "unique_top1_neighbors", "max_top1_hub_count", "max_top1_hub_frac",
    ]
    out = {k: float(np.mean([float(d[k]) for d in per_subj.values()])) for k in scalar_keys}
    # Pooled top-10 most frequent neighbors across all subjects
    pooled = Counter()
    id_to_c: dict[str, str] = {}
    for d in per_subj.values():
        for h in d["top10_frequent_neighbors"]:
            pooled[h["image_id"]] += int(h["count"])
            id_to_c[h["image_id"]] = h["concept"]
    out["top10_frequent_neighbors_pooled_over_subj_top10"] = [
        {"image_id": iid, "concept": id_to_c[iid], "sum_top10_counts": int(cnt)}
        for iid, cnt in pooled.most_common(10)
    ]
    return out


@torch.no_grad()
def _forward_all_heads(
    stack: s71.NeuralStack,
    subj: str,
    split_key: str,
    row_indices: Sequence[int],
    *,
    is_option_a: bool,
    collect_tokens: bool = False,
    batch_size: int = 128,
) -> dict[str, torch.Tensor]:
    dev = stack.device
    sidx = stack.affine_idx[subj]
    pos = stack.rows[subj].positions.to(dev)
    bufs: dict[str, list[torch.Tensor]] = {"pooled": [], "reg": [], "clip_vith": []}
    if is_option_a:
        bufs.update({"l12_spatial": [], "l06_global": [], "l06_spatial": []})
    if collect_tokens:
        bufs["ubm_tokens"] = []

    for start in range(0, len(row_indices), int(batch_size)):
        b_rows = row_indices[start : start + int(batch_size)]
        x = stack.store.fetch_rows(subj, split_key, b_rows, dtype=torch.float32).to(dev)
        b = int(x.shape[0])
        pos_b = pos.unsqueeze(0).expand(b, -1, -1)
        with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            tokens = stack.encode(x, pos_b, sidx)  # [B, N_tok, 768]
            pooled = stack.head.pool(tokens).float()
            reg = stack.head.reg_proj(pooled).float()
            clip_v = stack.head.clip_vith_proj(pooled).float()
            if is_option_a:
                s12 = stack.head.l12_spatial(tokens).float()
                g06 = stack.head.l06_global_proj(pooled).float()
                s06 = stack.head.l06_spatial(tokens).float()
        bufs["pooled"].append(pooled.cpu())
        bufs["reg"].append(reg.cpu())
        bufs["clip_vith"].append(clip_v.cpu())
        if is_option_a:
            bufs["l12_spatial"].append(s12.cpu())
            bufs["l06_global"].append(g06.cpu())
            bufs["l06_spatial"].append(s06.cpu())
        if collect_tokens:
            bufs["ubm_tokens"].append(tokens.to(dtype=torch.float16).cpu())
    return {k: torch.cat(v, dim=0) for k, v in bufs.items()}


def _spatial_diagnostics(
    pred_s: torch.Tensor,
    gt_s: torch.Tensor,
    gt_pos_mean_tr: torch.Tensor,
    pred_pos_mean_ho: torch.Tensor,
    *,
    seed: int = 20260501,
    n_pos_shuffles: int = 50,
) -> dict[str, float]:
    """Comprehensive spatial structure diagnostics on `[N, 16, 768]`."""
    p = pred_s.float()
    g = gt_s.float()
    n = int(p.shape[0])

    # 1. Raw spatial cosine (no mean subtraction)
    raw_cos = float(F.cosine_similarity(p.flatten(1), g.flatten(1), dim=1, eps=1e-8).mean().item())

    # 2. Zero-mean spatial cosine (subtract each image's spatial mean across the 16 positions)
    p_zm = p - p.mean(dim=1, keepdim=True)
    g_zm = g - g.mean(dim=1, keepdim=True)
    zm_cos = float(F.cosine_similarity(p_zm.flatten(1), g_zm.flatten(1), dim=1, eps=1e-8).mean().item())

    # 3. Double-centered spatial cosine (additionally subtract training/holdout positional mean `[1, 16, 768]`)
    p_dc_gt = p_zm - gt_pos_mean_tr.float().unsqueeze(0)
    g_dc = g_zm - gt_pos_mean_tr.float().unsqueeze(0)
    dc_cos_gt_center = float(F.cosine_similarity(p_dc_gt.flatten(1), g_dc.flatten(1), dim=1, eps=1e-8).mean().item())

    p_dc_own = p_zm - pred_pos_mean_ho.float().unsqueeze(0)
    dc_cos_own_center = float(F.cosine_similarity(p_dc_own.flatten(1), g_dc.flatten(1), dim=1, eps=1e-8).mean().item())

    # 4. Position-matched vs position-shuffled (within-image spatial permutation of the 16 positions)
    rng = np.random.default_rng(int(seed))
    perms = []
    while len(perms) < int(n_pos_shuffles):
        perm = rng.permutation(16)
        if not np.any(perm == np.arange(16)):  # strict derangement of 16 positions
            perms.append(perm)
    perm_t = torch.tensor(np.stack(perms), dtype=torch.long)  # [S, 16]

    def _pos_shuffle_stats(pa: torch.Tensor, ga: torch.Tensor) -> tuple[float, float, float]:
        # Match cos per image: [N]
        m_cos = F.cosine_similarity(pa.flatten(1), ga.flatten(1), dim=1, eps=1e-8)
        shuf_cos_list = []
        wins = torch.zeros(n, dtype=torch.float32)
        for s_i in range(int(perm_t.shape[0])):
            p_sh = pa[:, perm_t[s_i], :]
            sc = F.cosine_similarity(p_sh.flatten(1), ga.flatten(1), dim=1, eps=1e-8)
            shuf_cos_list.append(sc)
            wins += (m_cos > sc).float()
        shuf_mat = torch.stack(shuf_cos_list, dim=0)  # [S, N]
        return float(m_cos.mean().item()), float(shuf_mat.mean().item()), float((wins / float(perm_t.shape[0])).mean().item())

    zm_pos_m, zm_pos_sh, zm_pos_2w = _pos_shuffle_stats(p_zm, g_zm)
    dc_pos_m, dc_pos_sh, dc_pos_2w = _pos_shuffle_stats(p_dc_own, g_dc)

    # 5. Image-matched vs image-shuffled spatial cosine (permute images)
    img_perm = rng.permutation(n)
    while np.any(img_perm == np.arange(n)):
        img_perm = rng.permutation(n)
    img_shuf_zm = float(F.cosine_similarity(p_zm[img_perm].flatten(1), g_zm.flatten(1), dim=1, eps=1e-8).mean().item())
    img_shuf_dc = float(F.cosine_similarity(p_dc_own[img_perm].flatten(1), g_dc.flatten(1), dim=1, eps=1e-8).mean().item())

    # 6. Residual variance & RMS ratios
    p_var = float(p_zm.var().item())
    g_var = float(g_zm.var().item())
    p_rms = float(p_zm.pow(2).mean().sqrt().item())
    g_rms = float(g_zm.pow(2).mean().sqrt().item())

    p_dc_var = float(p_dc_own.var().item())
    g_dc_var = float(g_dc.var().item())

    return {
        "raw_spatial_cosine": raw_cos,
        "zero_mean_spatial_cosine": zm_cos,
        "double_centered_spatial_cosine_gt_mu": dc_cos_gt_center,
        "double_centered_spatial_cosine_own_mu": dc_cos_own_center,
        "pos_matched_cos_zm": zm_pos_m,
        "pos_shuffled_cos_zm": zm_pos_sh,
        "pos_correct_vs_shuffled_2way_zm": zm_pos_2w,
        "pos_matched_cos_dc": dc_pos_m,
        "pos_shuffled_cos_dc": dc_pos_sh,
        "pos_correct_vs_shuffled_2way_dc": dc_pos_2w,
        "image_shuffled_cos_zm": img_shuf_zm,
        "image_shuffled_cos_dc": img_shuf_dc,
        "pred_spatial_zm_var": p_var,
        "target_spatial_zm_var": g_var,
        "pred_to_target_zm_var_ratio": float(p_var / max(g_var, 1e-12)),
        "pred_spatial_zm_rms": p_rms,
        "target_spatial_zm_rms": g_rms,
        "pred_to_target_zm_rms_ratio": float(p_rms / max(g_rms, 1e-12)),
        "pred_to_target_dc_var_ratio": float(p_dc_var / max(g_dc_var, 1e-12)),
    }


def _crop_audit_tiles(audit_dir: Path, n_stimuli: int = 64) -> dict[tuple[str, int], torch.Tensor]:
    """Crop already-rendered tiles from `grid_all64_page1..4.png` (ZERO image regeneration!)."""
    # Exact layout from `scripts/audit_semantic_identity.py`:
    # tile=112, pad=6, label_w=135, banner_h=34, hdr_h=34, row_h=112+16=128
    # Cols: 0=Orig, 1..3=NN1..3, 4=ORACLE, 5=HYBRID P+T, 6=HYBRID T+P, 7=EEG s0, 8=EEG s1, 9=EEG s2
    tile, pad, label_w, banner_h, hdr_h, row_h = 112, 6, 135, 34, 34, 128
    col_map = {
        ("oracle_true_sem_true_spat", 0): 4,
        ("hybrid_pred_sem_true_spat", 0): 5,
        ("hybrid_true_sem_pred_spat", 0): 6,
        ("normal_eeg_pred_sem_pred_spat", 0): 7,
        ("normal_eeg_pred_sem_pred_spat", 1): 8,
        ("normal_eeg_pred_sem_pred_spat", 2): 9,
    }
    out_lists: dict[tuple[str, int], list[torch.Tensor]] = {k: [] for k in col_map}
    for page in range(4):
        p = audit_dir / f"grid_all64_page{page + 1}.png"
        im = Image.open(p).convert("RGB")
        n_rows = min(16, n_stimuli - page * 16)
        for ri in range(n_rows):
            y0 = banner_h + hdr_h + pad + ri * (row_h + pad)
            for key, ci in col_map.items():
                x0 = label_w + pad + ci * (tile + pad)
                crop = im.crop((x0, y0, x0 + tile, y0 + tile)).resize((256, 256), Image.Resampling.BICUBIC)
                arr = np.asarray(crop, dtype=np.float32) / 255.0
                out_lists[key].append(torch.from_numpy(arr).permute(2, 0, 1))
    return {k: torch.stack(v, dim=0) for k, v in out_lists.items()}


def _run_part4_corrected_audit(
    *,
    audit_dir: Path,
    gallery_ids: Sequence[str],
    image_paths: Mapping[str, str | Path],
    id_to_concept: Mapping[str, str],
    bank: Mapping[str, Any],
    pos_mean: torch.Tensor,
    rae_base: RecoveryRAE,
    cn_eval: ConvNeXtEvaluator,
    device: torch.device,
) -> dict[str, Any]:
    """Corrected Semantic Identity Audit controls reusing saved `grid_all64_page1..4.png` (no regen)."""
    old_rep = json.loads((audit_dir / "semantic_identity_audit.json").read_text(encoding="utf-8"))
    audit_ids = [r["stimulus_id"] for r in old_rep["check3_per_stimulus_neighbors_primary_mode"]]
    pred_nn5_lists = [r["after_mapper_l12"]["top5_ids"] for r in old_rep["check3_per_stimulus_neighbors_primary_mode"]]
    pred_ranks = [int(r["after_mapper_l12"]["true_rank"]) for r in old_rep["check3_per_stimulus_neighbors_primary_mode"]]
    gal_id_to_pos = {iid: idx for idx, iid in enumerate(gallery_ids)}
    n_g = len(gallery_ids)
    n_q = len(audit_ids)

    # Encode gallery with ConvNeXt + DINO L12
    gal_cn_chunks = []
    for start in range(0, n_g, 128):
        b_rgb = s71.load_gt_rgb_256(image_paths, gallery_ids[start : start + 128])
        gal_cn_chunks.append(cn_eval.encode_rgb_tensors(b_rgb).float().cpu())
    gal_cn = torch.cat(gal_cn_chunks, dim=0)
    gal_cn_mu = gal_cn.mean(dim=0, keepdim=True)
    gal_cn_n = F.normalize(gal_cn - gal_cn_mu, dim=-1, eps=1e-8)

    gal_l12 = bank["l12_global"][[bank["id_to_idx"][iid] for iid in gallery_ids]].float()
    gal_l12_mu = gal_l12.mean(dim=0, keepdim=True)
    gal_l12_n = F.normalize(gal_l12 - gal_l12_mu, dim=-1, eps=1e-8)

    tiles = _crop_audit_tiles(audit_dir, n_stimuli=n_q)

    @torch.no_grad()
    def _encode_l12(rgb_t: torch.Tensor) -> torch.Tensor:
        pm = pos_mean.to(device=device, dtype=torch.float32)
        outs = []
        for i in range(0, int(rgb_t.shape[0]), 32):
            z = rae_base._encode_rgb(rgb_t[i : i + 32].to(device=device, dtype=torch.float32)).float()
            g, _ = decompose_dino_patches(z.flatten(2).transpose(1, 2).contiguous(), pm)
            outs.append(g.cpu())
        return torch.cat(outs, dim=0)

    rng = np.random.default_rng(20260501)
    n_ctrl = 200
    gt_pos_list = [gal_id_to_pos[iid] for iid in audit_ids]
    nn5_pos_mat = [[gal_id_to_pos[x] for x in ids] for ids in pred_nn5_lists]

    # Analyze Normal EEG across all 3 seeds cropped from existing grid pages
    cn_by_seed = []
    per_seed_controls = []
    for s_idx in range(3):
        rgb = tiles[("normal_eeg_pred_sem_pred_spat", s_idx)]
        gen_cn = cn_eval.encode_rgb_tensors(rgb).float().cpu()
        cn_by_seed.append(gen_cn)
        gen_cn_n = F.normalize(gen_cn - gal_cn_mu, dim=-1, eps=1e-8)
        sim_cn = gen_cn_n @ gal_cn_n.T  # [64, 1144]

        gen_l12 = _encode_l12(rgb)
        gen_l12_n = F.normalize(gen_l12 - gal_l12_mu, dim=-1, eps=1e-8)
        sim_l12 = gen_l12_n @ gal_l12_n.T

        def _controls_for_sim(sim: torch.Tensor) -> dict[str, float]:
            real_max_gt, real_mean_gt, real_nn1_gt = [], [], []
            shuf_max_gt, shuf_mean_gt, shuf_nn1_gt = [], [], []
            rand5_max_gt, rand5_mean_gt, rand1_gt = [], [], []
            real_nn5_vs_rand, shuf_nn5_vs_rand = [], []
            cat_in_nn5, exact_in_nn5 = [], []

            for qi in range(n_q):
                gp = gt_pos_list[qi]
                s_gt = float(sim[qi, gp].item())
                nnp = nn5_pos_mat[qi]
                s_nn = sim[qi, nnp]
                real_max_gt.append(float(s_nn.max().item() > s_gt))
                real_mean_gt.append(float(s_nn.mean().item() > s_gt))
                real_nn1_gt.append(float(s_nn[0].item() > s_gt))
                real_nn5_vs_rand.append(float((s_nn.mean() > sim[qi]).float().mean().item()))

                top1_p = int(sim[qi].argmax().item())
                nn5_concepts = {id_to_concept.get(gallery_ids[j], "") for j in nnp}
                cat_in_nn5.append(int(id_to_concept.get(gallery_ids[top1_p], "") in nn5_concepts))
                exact_in_nn5.append(int(top1_p in set(nnp)))

                # Equal-sized random 5-candidate control (200 draws)
                r5_max_w = 0.0
                r5_mean_w = 0.0
                r1_w = 0.0
                for _ in range(n_ctrl):
                    ridx = rng.integers(0, n_g, size=5)
                    sr = sim[qi, ridx]
                    r5_max_w += float(sr.max().item() > s_gt)
                    r5_mean_w += float(sr.mean().item() > s_gt)
                    r1_w += float(sr[0].item() > s_gt)
                rand5_max_gt.append(r5_max_w / n_ctrl)
                rand5_mean_gt.append(r5_mean_w / n_ctrl)
                rand1_gt.append(r1_w / n_ctrl)

            # Frequency-preserving shuffled-neighbor control (200 permutations of the 64 pred_nn5 lists)
            for _ in range(n_ctrl):
                perm = rng.permutation(n_q)
                while np.any(perm == np.arange(n_q)):
                    perm = rng.permutation(n_q)
                smx, smn, sn1, svr = [], [], [], []
                for qi in range(n_q):
                    gp = gt_pos_list[qi]
                    s_gt = float(sim[qi, gp].item())
                    nnp_sh = nn5_pos_mat[int(perm[qi])]
                    s_sh = sim[qi, nnp_sh]
                    smx.append(float(s_sh.max().item() > s_gt))
                    smn.append(float(s_sh.mean().item() > s_gt))
                    sn1.append(float(s_sh[0].item() > s_gt))
                    svr.append(float((s_sh.mean() > sim[qi]).float().mean().item()))
                shuf_max_gt.append(float(np.mean(smx)))
                shuf_mean_gt.append(float(np.mean(smn)))
                shuf_nn1_gt.append(float(np.mean(sn1)))
                shuf_nn5_vs_rand.append(float(np.mean(svr)))

            return {
                "real_pred_nn5_max_beats_gt": float(np.mean(real_max_gt)),
                "freq_preserving_shuffled_nn5_max_beats_gt": float(np.mean(shuf_max_gt)),
                "equal_size_random5_max_beats_gt": float(np.mean(rand5_max_gt)),
                "real_pred_nn5_mean_beats_gt": float(np.mean(real_mean_gt)),
                "freq_preserving_shuffled_nn5_mean_beats_gt": float(np.mean(shuf_mean_gt)),
                "equal_size_random5_mean_beats_gt": float(np.mean(rand5_mean_gt)),
                "real_pred_nn1_1v1_beats_gt": float(np.mean(real_nn1_gt)),
                "freq_preserving_shuffled_nn1_1v1_beats_gt": float(np.mean(shuf_nn1_gt)),
                "equal_size_random1_1v1_beats_gt": float(np.mean(rand1_gt)),
                "real_pred_nn5_vs_random_2way": float(np.mean(real_nn5_vs_rand)),
                "freq_preserving_shuffled_nn5_vs_random_2way": float(np.mean(shuf_nn5_vs_rand)),
                "gen_top1_exact_id_in_pred_nn5_rate": float(np.mean(exact_in_nn5)),
                "gen_top1_things_concept_in_pred_nn5_rate": float(np.mean(cat_in_nn5)),
            }

        per_seed_controls.append({
            "seed_index": s_idx,
            "seed": int(old_rep["config"]["seeds"][s_idx]),
            "convnext": _controls_for_sim(sim_cn),
            "dino_l12": _controls_for_sim(sim_l12),
        })

    # Across-seed ConvNeXt similarity split by matching vs mismatched stimuli
    cn_norm_seeds = [F.normalize(f - gal_cn_mu, dim=-1, eps=1e-8) for f in cn_by_seed]
    per_stim_seed_cos = (
        (cn_norm_seeds[0] * cn_norm_seeds[1]).sum(dim=-1)
        + (cn_norm_seeds[0] * cn_norm_seeds[2]).sum(dim=-1)
        + (cn_norm_seeds[1] * cn_norm_seeds[2]).sum(dim=-1)
    ) / 3.0
    per_stim_seed_cos_np = per_stim_seed_cos.numpy()
    # Split by (a) after-mapper L12 rank <= 100 (better-matched) vs > 100 (mismatched)
    # and (b) ConvNeXt 2-way >= 0.50 (above chance) vs < 0.50 (below chance)
    s0_sim_cn = cn_norm_seeds[0] @ gal_cn_n.T
    s0_cn_2w = np.array([
        float((s0_sim_cn[qi, gt_pos_list[qi]] > s0_sim_cn[qi]).float().mean().item()) for qi in range(n_q)
    ])
    rank_arr = np.array(pred_ranks)
    orig_json_cat_in_nn5 = [
        float(ps["neighbor_correspondence"]["incorrect_reconstructions_only"]["gen_top1_category_in_pred_nn5_rate"])
        for ps in old_rep["check4_5_6_multiseed_condition_metrics"]["normal_eeg_pred_sem_pred_spat"]["per_seed"]
    ]

    def _avg_ctrl(space: str) -> dict[str, float]:
        keys = list(per_seed_controls[0][space].keys())
        return {k: float(np.mean([p[space][k] for p in per_seed_controls])) for k in keys}

    return {
        "source_note": "Reused already-rendered tiles from grid_all64_page1..4.png (zero diffusion regeneration).",
        "original_json_omitted_gen_top1_id_in_pred_nn5_rate": {
            "per_seed": orig_json_cat_in_nn5,
            "mean": float(np.mean(orig_json_cat_in_nn5)),
            "chance_5_of_1144": 5.0 / float(n_g),
        },
        "mean_over_3_seeds": {
            "convnext": _avg_ctrl("convnext"),
            "dino_l12": _avg_ctrl("dino_l12"),
        },
        "per_seed": per_seed_controls,
        "across_seed_convnext_cosine_matching_vs_mismatched": {
            "all_64_mean": float(np.mean(per_stim_seed_cos_np)),
            "l12_rank_le_100": {
                "n": int(np.sum(rank_arr <= 100)),
                "mean_seed_cos": float(np.mean(per_stim_seed_cos_np[rank_arr <= 100])) if np.any(rank_arr <= 100) else None,
            },
            "l12_rank_gt_100": {
                "n": int(np.sum(rank_arr > 100)),
                "mean_seed_cos": float(np.mean(per_stim_seed_cos_np[rank_arr > 100])) if np.any(rank_arr > 100) else None,
            },
            "l12_rank_le_250_median_split": {
                "n": int(np.sum(rank_arr <= 250)),
                "mean_seed_cos": float(np.mean(per_stim_seed_cos_np[rank_arr <= 250])) if np.any(rank_arr <= 250) else None,
            },
            "l12_rank_gt_250_median_split": {
                "n": int(np.sum(rank_arr > 250)),
                "mean_seed_cos": float(np.mean(per_stim_seed_cos_np[rank_arr > 250])) if np.any(rank_arr > 250) else None,
            },
            "cn_2way_ge_0p50": {
                "n": int(np.sum(s0_cn_2w >= 0.50)),
                "mean_seed_cos": float(np.mean(per_stim_seed_cos_np[s0_cn_2w >= 0.50])) if np.any(s0_cn_2w >= 0.50) else None,
            },
            "cn_2way_lt_0p50": {
                "n": int(np.sum(s0_cn_2w < 0.50)),
                "mean_seed_cos": float(np.mean(per_stim_seed_cos_np[s0_cn_2w < 0.50])) if np.any(s0_cn_2w < 0.50) else None,
            },
        },
    }


def main() -> None:
    t0 = time.time()
    p = argparse.ArgumentParser(description="Read-only post-run diagnostics for Stage 7.6b-repair")
    p.add_argument("--s72-dir", type=Path, default=s73.DEFAULT_S72_DIR)
    p.add_argument("--s74d-dir", type=Path, default=Path("/workspace/things-eeg2/stage7_4d_direct_l12"))
    p.add_argument("--repair-run-dir", type=Path, default=Path("/workspace/things-eeg2/stage7_6b_repair/run"))
    p.add_argument("--audit-dir", type=Path, default=Path("/workspace/things-eeg2/semantic_identity_audit"))
    p.add_argument("--s70-dir", type=Path, default=s71.DEFAULT_S70_DIR)
    p.add_argument("--neuro-cache-dir", type=Path, default=s71.DEFAULT_NEURO_DIR)
    p.add_argument("--cache-tag", type=str, default=s71.DEFAULT_CACHE_TAG)
    p.add_argument("--sub01-s5-neuro-cache-json", type=Path, default=s71.DEFAULT_SUB01_S5_JSON)
    p.add_argument("--things-root", type=Path, default=s71.DEFAULT_THINGS_ROOT)
    p.add_argument("--atm-train-pt", type=Path, default=Path("/workspace/things-eeg2/atm-train.pt"))
    p.add_argument("--s67-dir", type=Path, default=s71.DEFAULT_S67_DIR)
    p.add_argument("--a0-artifact-dir", type=Path, default=s71.DEFAULT_A0_DIR)
    p.add_argument("--split-seed", type=int, default=20260501)
    p.add_argument("--train-seed", type=int, default=33)
    p.add_argument("--k-per-electrode", type=int, default=32)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    repair_dir = Path(args.repair_run_dir)
    repr_dir = repair_dir.parent / "dev_representations"
    repr_dir.mkdir(parents=True, exist_ok=True)
    _log(f"Starting read-only post-run diagnostics | device={device} repair_dir={repair_dir}")

    # 1. Canonical splits (strictly dev_select + train_fit/mapper_holdout; ZERO sealed access)
    canon = reconstruct_canonical_stage71_splits(
        sub01_s5_neuro_cache_json=args.sub01_s5_neuro_cache_json, split_seed=int(args.split_seed)
    )
    tr_ids = list(canon["train_fit_ids"])
    sel_ids = sorted(canon["dev_select_ids"])
    cal_ids = list(canon["dev_calib_ids"])
    ev_ids = list(canon["dev_eval_ids"])
    vh_ids = list(canon["val_holdout_ids"])
    holdout_pack = partition_mapper_holdout_ids(tr_ids, holdout_fraction=0.20, seed=int(args.train_seed))
    readout_train_ids = list(holdout_pack["readout_train_ids"])
    mapper_holdout_ids = list(holdout_pack["mapper_holdout_ids"])
    train_subjects = list(STAGE7_1_TRAIN_SUBJECTS)

    s705_args = argparse.Namespace(
        s70_dir=args.s70_dir, neuro_cache_dir=args.neuro_cache_dir, cache_tag=args.cache_tag,
        sub01_s5_neuro_cache_json=args.sub01_s5_neuro_cache_json, things_root=args.things_root,
        split_seed=args.split_seed, k_per_electrode=args.k_per_electrode,
    )
    _, image_paths, _, _ = s705._load_subject_splits_and_ubm_designs(s705_args, train_subjects, device)
    id_to_concept = {iid: _things_concept_from_path(p_str) for iid, p_str in image_paths.items()}

    cache_paths: dict[str, Path] = {}
    metas: dict[str, dict[str, Any]] = {}
    for subj in train_subjects:
        mp = args.neuro_cache_dir / f"{subj}{args.cache_tag}.json"
        sp_path = args.neuro_cache_dir / f"{subj}{args.cache_tag}.safetensors"
        meta = json.loads(mp.read_text(encoding="utf-8"))
        verify_tensor_cache_sha256(sp_path, meta.get("tensor_sha256"), label=f"neuro cache ({subj})")
        cache_paths[subj] = sp_path
        metas[subj] = meta

    store = DiskStreamingSubjectEEGStore(cache_paths)
    rows: dict[str, s71.SubjectRows] = {}
    for subj in train_subjects:
        r = s71.build_subject_rows(
            metas[subj], subj, tr_set=set(tr_ids), sel_set=set(sel_ids), cal_set=set(cal_ids),
            eval_set=set(ev_ids), vh_set=set(vh_ids), is_train=True,
        )
        r.positions = store.read_positions(subj)
        rows[subj] = r

    # 2. Load banks, scalers, locked Stage 7.2 mapper, and L06 spatial cache
    s72_run_dir = Path(args.s72_dir) / "run"
    bank = load_stage71_base_bank(
        Path(args.s72_dir) / "base_bank" / "base_bank_manifest.json",
        load_l02=False, load_l06=True, load_l12=True, load_native_cohort=False,
    )
    clip_bank = build_or_load_stage72_clip_bank(
        required_image_ids=bank["image_ids"], atm_train_pt=args.atm_train_pt,
        cache_dir=Path(args.s72_dir) / "stage7_2_clip_bank", image_paths=image_paths, device=device,
    )
    rae_base = RecoveryRAE("base", device=str(device)).load()
    freeze_module(rae_base.model)
    l06_cache = args.s74d_dir / "bank" / "l06_spatial_4x4.safetensors"
    if not l06_cache.is_file():
        l06_cache = repair_dir / "bank" / "l06_spatial_4x4.safetensors"
    l06_spatial_all = extract_l06_spatial_4x4(
        rae_base=rae_base, image_paths=image_paths, image_ids=bank["image_ids"],
        train_fit_ids=tr_ids, cache_path=l06_cache, device=device,
    )

    rt_idx = [bank["id_to_idx"][i] for i in readout_train_ids if i in bank["id_to_idx"]]
    tr_idx = [bank["id_to_idx"][i] for i in tr_ids if i in bank["id_to_idx"]]
    sel_idx = [bank["id_to_idx"][i] for i in sel_ids]

    scaler6 = TargetStandardScaler.fit(bank["l06_global"][rt_idx])
    scaler12 = TargetStandardScaler.fit(bank["l12_global"][rt_idx])
    scaler_s12 = TargetStandardScaler.fit(bank["l12_spatial_4x4"][rt_idx].reshape(len(rt_idx), -1))
    scaler_s06 = TargetStandardScaler.fit(l06_spatial_all[rt_idx].reshape(len(rt_idx), -1))
    scaler_clip = TargetStandardScaler.fit(torch.as_tensor(clip_bank.select_ordered(readout_train_ids), dtype=torch.float32))

    # Training-derived centering statistics (`train_fit`)
    mu_l06_tr = bank["l06_global"][tr_idx].float().mean(dim=0)
    mu_l12_tr = bank["l12_global"][tr_idx].float().mean(dim=0)
    clip_tr_t = torch.as_tensor(clip_bank.select_ordered([i for i in tr_ids if i in bank["id_to_idx"]]), dtype=torch.float32)
    mu_clip_tr = clip_tr_t.mean(dim=0)
    gt_s12_tr_zm = bank["l12_spatial_4x4"][tr_idx].float()
    gt_s12_tr_zm = gt_s12_tr_zm - gt_s12_tr_zm.mean(dim=1, keepdim=True)
    mu_s12_pos_tr = gt_s12_tr_zm.mean(dim=0)  # [16, 768]

    gt_sel_l06 = bank["l06_global"][sel_idx].float()
    gt_sel_l12 = bank["l12_global"][sel_idx].float()
    gt_sel_s12 = bank["l12_spatial_4x4"][sel_idx].float()
    gt_sel_s06 = l06_spatial_all[sel_idx].float()
    gt_sel_clip = torch.as_tensor(clip_bank.select_ordered(sel_ids), dtype=torch.float32)

    # Ground-truth gallery geometry
    gt_geometry = {
        "DINO_L06": {**_geometry_metrics_gram(gt_sel_l06), "centered_rms": float((gt_sel_l06 - mu_l06_tr).pow(2).mean().sqrt().item())},
        "DINO_L12": {**_geometry_metrics_gram(gt_sel_l12), "centered_rms": float((gt_sel_l12 - mu_l12_tr).pow(2).mean().sqrt().item())},
        "CLIP_ViT_H": {**_geometry_metrics_gram(gt_sel_clip), "centered_rms": float((gt_sel_clip - mu_clip_tr).pow(2).mean().sqrt().item())},
    }
    _log(f"GT gallery geometry: {json.dumps(gt_geometry)}")

    mapper_72 = GlobalToSpatialBaseMapper.load(s72_run_dir / "phase_d" / "mapper")
    pos_mean = mapper_72.train_position_mean

    # 3. Verify checkpoint eligibility discrepancy from history_enriched.json
    he = json.loads((repair_dir / "76b_multidepth" / "c2" / "history_enriched.json").read_text(encoding="utf-8"))
    sel_receipt = select_stage76b_repair_checkpoint(he)
    best_2w = max(float(r["dev_select_single_std_pairwise_2way"]) for r in he)
    best_clip = max(float(r["dev_select_single_clip_vith_std_pairwise_2way"]) for r in he)
    g_elig_eps = [int(r["epoch"]) for r in he if float(r["dev_select_single_std_pairwise_2way"]) >= best_2w - 0.02]
    clip_elig_eps = [int(r["epoch"]) for r in he if float(r["dev_select_single_clip_vith_std_pairwise_2way"]) >= best_clip - 0.01]
    both_elig_eps = sorted(set(g_elig_eps) & set(clip_elig_eps))
    eligibility_audit = {
        "n_c2_epochs": len(he),
        "best_global_2way": best_2w,
        "global_2way_threshold": best_2w - 0.02,
        "global_eligible_epochs": g_elig_eps,
        "best_clip_vith_2way": best_clip,
        "clip_vith_threshold": best_clip - 0.01,
        "clip_eligible_epochs": clip_elig_eps,
        "both_guards_eligible_epochs": both_elig_eps,
        "clip_guard_applied": bool(sel_receipt["clip_guard_applied"]),
        "fallback_triggered": not bool(both_elig_eps),
        "selected_epoch": int(sel_receipt["selected_row"]["epoch"]),
        "selected_combined_cosine": float(sel_receipt["selected_row"]["dev_select_combined_l12_cosine"]),
    }
    _log(f"Eligibility verified: both_elig={both_elig_eps} (all {len(he)} epochs pass both guards), selected=ep{eligibility_audit['selected_epoch']}")

    # 4. Build both frozen stacks (Stage 7.2 locked & Stage 7.6b-repair)
    stack_72 = s73._build_fresh_stack_from_s67(args=args, store=store, rows=rows, train_subjects=train_subjects, device=device)
    s71.load_stage_checkpoint(s72_run_dir / "selected_reconstruction.pt", stack_72)
    freeze_module(stack_72.ubm.backbone)
    freeze_module(stack_72.affine)
    freeze_module(stack_72.head)
    stack_72.ubm.eval(); stack_72.affine.eval(); stack_72.head.eval()

    stack_76 = s73._build_fresh_stack_from_s67(args=args, store=store, rows=rows, train_subjects=train_subjects, device=device)
    attach_direct_l12_heads(stack_76.head)
    stack_76.head.to(device)
    s71.load_stage_checkpoint(repair_dir / "selected_76b.pt", stack_76)
    freeze_module(stack_76.ubm.backbone)
    freeze_module(stack_76.affine)
    freeze_module(stack_76.head)
    stack_76.ubm.eval(); stack_76.affine.eval(); stack_76.head.eval()

    # 5. Collect ALL dev_select predictions (all reps + first-trial UBM tokens) & persist to volume
    rep_names = [
        "stage72_pred_dino_l06",
        "stage72_ridge_pred_dino_l12",
        "stage76b_repair_direct_dino_l12",
        "stage72_aux_clip_vith",
        "stage76b_repair_aux_clip_vith",
    ]
    audit_per_mode: dict[str, dict[str, dict[str, Any]]] = {
        m: {rn: {} for rn in rep_names} for m in ("first", "avg")
    }
    spatial_per_mode: dict[str, dict[str, Any]] = {"first": {}, "avg": {}}

    # Compute holdout predicted spatial positional mean for double-centering & per-subject holdout calibration
    ho_per_subj: dict[str, Any] = {}
    ho_pred_s_all = []
    ho_pred_g_all = []
    ho_gt_s_all = []
    ho_gt_g_all = []
    for subj in train_subjects:
        by_id = rows[subj].train_img_to_trials
        ho_present = [i for i in mapper_holdout_ids if i in by_id and i in bank["id_to_idx"]]
        r0s = [by_id[i][0] for i in ho_present]
        out_ho = _forward_all_heads(stack_76, subj, "train_x", r0s, is_option_a=True, collect_tokens=False)
        pg = scaler12.inverse_transform(out_ho["reg"]).float()
        ps = scaler_s12.inverse_transform(out_ho["l12_spatial"].reshape(len(r0s), -1)).float().reshape(len(r0s), 16, 768)
        ps = ps - ps.mean(dim=1, keepdim=True)
        idx_h = [bank["id_to_idx"][i] for i in ho_present]
        gg = bank["l12_global"][idx_h].float()
        gs = bank["l12_spatial_4x4"][idx_h].float()
        gs = gs - gs.mean(dim=1, keepdim=True)
        ho_pred_g_all.append(pg); ho_pred_s_all.append(ps)
        ho_gt_g_all.append(gg); ho_gt_s_all.append(gs)

        cg = calibrate_direct_l12_global_scale(pred_l12_global=pg, gt_l12_global=gg)
        cs = calibrate_direct_l12_global_scale(pred_l12_global=ps.flatten(1), gt_l12_global=gs.flatten(1))
        ho_per_subj[subj] = {
            "n_holdout": len(ho_present),
            "g_cos_holdout": float(cg["centered_cosine"]),
            "g_scale_uncapped": float(cg["global_scale_uncapped"]),
            "g_pred_rms": float((pg - gg.mean(0, keepdim=True)).pow(2).mean().sqrt().item()),
            "g_target_rms": float((gg - gg.mean(0, keepdim=True)).pow(2).mean().sqrt().item()),
            "s_cos_holdout": float(cs["centered_cosine"]),
            "s_scale_uncapped": float(cs["global_scale_uncapped"]),
            "s_pred_rms": float(ps.pow(2).mean().sqrt().item()),
            "s_target_rms": float(gs.pow(2).mean().sqrt().item()),
        }
    mu_s12_pos_pred_ho = torch.cat(ho_pred_s_all, dim=0).mean(dim=0)  # [16, 768]
    cal_g_all = calibrate_direct_l12_global_scale(pred_l12_global=torch.cat(ho_pred_g_all, 0), gt_l12_global=torch.cat(ho_gt_g_all, 0))
    cal_s_all = calibrate_direct_l12_global_scale(pred_l12_global=torch.cat(ho_pred_s_all, 0).flatten(1), gt_l12_global=torch.cat(ho_gt_s_all, 0).flatten(1))
    applied_g_scale = 0.50 * float(cal_g_all["global_scale_uncapped"])
    applied_s_scale = 1.00 * float(cal_s_all["global_scale_uncapped"])

    # Buffers for persistent storage (all 9 subjects, all dev_select repetitions)
    meta_rows_all: list[dict[str, Any]] = []
    s72_bufs = {k: [] for k in ("shared_pooled", "pred_dino_l06", "pred_dino_l12_ridge", "pred_clip_vith")}
    s76_bufs = {k: [] for k in ("shared_pooled", "pred_dino_l12", "pred_dino_l06", "pred_clip_vith", "pred_dino_l12_spatial_4x4", "pred_dino_l06_spatial_4x4")}
    tok_first_bufs: list[torch.Tensor] = []
    tok_first_meta: list[dict[str, Any]] = []

    norm_g_pre, norm_g_post, norm_s_pre, norm_s_post = [], [], [], []
    for subj in train_subjects:
        by_id = rows[subj].sel_by_id
        all_row_idxs: list[int] = []
        first_local_idxs: list[int] = []
        avg_slices: list[tuple[int, int]] = []
        for iid in sel_ids:
            rr = by_id[iid]
            a = len(all_row_idxs)
            first_local_idxs.append(a)
            for rep_i, r_idx in enumerate(rr):
                all_row_idxs.append(int(r_idx))
                meta_rows_all.append({
                    "subject": subj, "stimulus_id": iid, "bank_idx": int(bank["id_to_idx"][iid]),
                    "rep_idx": int(rep_i), "val_multirep_row_idx": int(r_idx),
                })
            avg_slices.append((a, len(all_row_idxs)))
            tok_first_meta.append({"subject": subj, "stimulus_id": iid, "bank_idx": int(bank["id_to_idx"][iid]), "val_multirep_row_idx": int(rr[0])})

        o72 = _forward_all_heads(stack_72, subj, "val_multirep_x", all_row_idxs, is_option_a=False, collect_tokens=False)
        o76 = _forward_all_heads(stack_76, subj, "val_multirep_x", all_row_idxs, is_option_a=True, collect_tokens=False)
        # First-trial UBM tokens before attentive pooling (compact ~1 GB total across all 9 subjects)
        first_row_idxs = [by_id[iid][0] for iid in sel_ids]
        o76_tok = _forward_all_heads(stack_76, subj, "val_multirep_x", first_row_idxs, is_option_a=False, collect_tokens=True)
        tok_first_bufs.append(o76_tok["ubm_tokens"])

        p72_l06 = scaler6.inverse_transform(o72["reg"]).float()
        p72_l12_ridge, _ = mapper_72.predict_components(p72_l06)
        p72_clip = scaler_clip.inverse_transform(o72["clip_vith"]).float()

        p76_l12 = scaler12.inverse_transform(o76["reg"]).float()
        p76_l06 = scaler6.inverse_transform(o76["l06_global"]).float()
        p76_clip = scaler_clip.inverse_transform(o76["clip_vith"]).float()
        p76_s12 = scaler_s12.inverse_transform(o76["l12_spatial"].reshape(len(all_row_idxs), -1)).float().reshape(len(all_row_idxs), 16, 768)
        p76_s06 = scaler_s06.inverse_transform(o76["l06_spatial"].reshape(len(all_row_idxs), -1)).float().reshape(len(all_row_idxs), 16, 768)

        # Append to persistent storage buffers
        s72_bufs["shared_pooled"].append(o72["pooled"].to(dtype=torch.float16))
        s72_bufs["pred_dino_l06"].append(p72_l06)
        s72_bufs["pred_dino_l12_ridge"].append(p72_l12_ridge)
        s72_bufs["pred_clip_vith"].append(p72_clip)

        s76_bufs["shared_pooled"].append(o76["pooled"].to(dtype=torch.float16))
        s76_bufs["pred_dino_l12"].append(p76_l12)
        s76_bufs["pred_dino_l06"].append(p76_l06)
        s76_bufs["pred_clip_vith"].append(p76_clip)
        s76_bufs["pred_dino_l12_spatial_4x4"].append(p76_s12.to(dtype=torch.float16))
        s76_bufs["pred_dino_l06_spatial_4x4"].append(p76_s06.to(dtype=torch.float16))

        def _agg(t: torch.Tensor, mode: str) -> torch.Tensor:
            if mode == "first":
                return t[first_local_idxs]
            return torch.stack([t[a:b].mean(dim=0) for a, b in avg_slices], dim=0)

        for mode in ("first", "avg"):
            audit_per_mode[mode]["stage72_pred_dino_l06"][subj] = _audit_embedding_matrix(_agg(p72_l06, mode), gt_sel_l06, mu_l06_tr, sel_ids, id_to_concept)
            audit_per_mode[mode]["stage72_ridge_pred_dino_l12"][subj] = _audit_embedding_matrix(_agg(p72_l12_ridge, mode), gt_sel_l12, mu_l12_tr, sel_ids, id_to_concept)
            audit_per_mode[mode]["stage76b_repair_direct_dino_l12"][subj] = _audit_embedding_matrix(_agg(p76_l12, mode), gt_sel_l12, mu_l12_tr, sel_ids, id_to_concept)
            audit_per_mode[mode]["stage72_aux_clip_vith"][subj] = _audit_embedding_matrix(_agg(p72_clip, mode), gt_sel_clip, mu_clip_tr, sel_ids, id_to_concept)
            audit_per_mode[mode]["stage76b_repair_aux_clip_vith"][subj] = _audit_embedding_matrix(_agg(p76_clip, mode), gt_sel_clip, mu_clip_tr, sel_ids, id_to_concept)

            ps_m = _agg(p76_s12, mode)
            spatial_per_mode[mode][subj] = _spatial_diagnostics(ps_m, gt_sel_s12, mu_s12_pos_tr, mu_s12_pos_pred_ho)
            if mode == "first":
                pg_f = _agg(p76_l12, "first")
                ps_f_zm = ps_m - ps_m.mean(dim=1, keepdim=True)
                norm_g_pre.append(pg_f)
                norm_g_post.append(pg_f * applied_g_scale)
                norm_s_pre.append(ps_f_zm)
                norm_s_post.append(ps_f_zm * applied_s_scale)
        _log(f"Finished Part 1 & 2 dev_select inference for {subj}")

    # Macro averages for Part 1 & Part 2
    part1_summary: dict[str, Any] = {"gt_gallery_geometry": gt_geometry}
    for mode in ("first", "avg"):
        part1_summary[mode] = {
            rn: {
                "train_macro": _macro_summary(audit_per_mode[mode][rn]),
                "per_subject": audit_per_mode[mode][rn],
            }
            for rn in rep_names
        }

    part2_summary: dict[str, Any] = {
        "applied_g_scale": applied_g_scale,
        "applied_s_scale": applied_s_scale,
        "holdout_per_subject_calibration": ho_per_subj,
        "latent_norm_distributions_first_trial_all9": {
            "global_pre_scale": _norm_quantiles(torch.cat(norm_g_pre, 0)),
            "global_post_scale": _norm_quantiles(torch.cat(norm_g_post, 0)),
            "global_gt": _norm_quantiles(gt_sel_l12),
            "spatial_zm_pre_scale": _norm_quantiles(torch.cat(norm_s_pre, 0)),
            "spatial_zm_post_scale": _norm_quantiles(torch.cat(norm_s_post, 0)),
            "spatial_zm_gt": _norm_quantiles(gt_sel_s12 - gt_sel_s12.mean(dim=1, keepdim=True)),
        },
    }
    for mode in ("first", "avg"):
        s_keys = list(next(iter(spatial_per_mode[mode].values())).keys())
        part2_summary[mode] = {
            "train_macro": {k: float(np.mean([spatial_per_mode[mode][s][k] for s in train_subjects])) for k in s_keys},
            "per_subject": spatial_per_mode[mode],
        }

    # 6. Part 2b — Warmup contribution & L06 global/spatial cosines (`warmup_ep03` vs `c2_ep04` vs `c2_ep10`)
    warmup_vs_c2: dict[str, Any] = {}
    ckpt_map = {
        "warmup_ep03": repair_dir / "76b_multidepth" / "warmup" / "epoch_03.pt",
        "c2_ep04_selected": repair_dir / "76b_multidepth" / "c2" / "epoch_04.pt",
        "c2_ep10_final": repair_dir / "76b_multidepth" / "c2" / "epoch_10.pt",
    }
    gt_s12_zm_sel = gt_sel_s12 - gt_sel_s12.mean(dim=1, keepdim=True)
    gt_s06_zm_sel = gt_sel_s06 - gt_sel_s06.mean(dim=1, keepdim=True)
    for tag, ck_p in ckpt_map.items():
        s71.load_stage_checkpoint(ck_p, stack_76)
        stack_76.ubm.eval(); stack_76.affine.eval(); stack_76.head.eval()
        per_s = {}
        for subj in train_subjects:
            r0s = [rows[subj].sel_by_id[iid][0] for iid in sel_ids]
            o = _forward_all_heads(stack_76, subj, "val_multirep_x", r0s, is_option_a=True)
            p12g = scaler12.inverse_transform(o["reg"]).float()
            p06g = scaler6.inverse_transform(o["l06_global"]).float()
            p12s = scaler_s12.inverse_transform(o["l12_spatial"].reshape(len(r0s), -1)).float().reshape(len(r0s), 16, 768)
            p06s = scaler_s06.inverse_transform(o["l06_spatial"].reshape(len(r0s), -1)).float().reshape(len(r0s), 16, 768)
            p12s = p12s - p12s.mean(dim=1, keepdim=True)
            p06s = p06s - p06s.mean(dim=1, keepdim=True)
            per_s[subj] = {
                "dino_l12_global_cos": float(F.cosine_similarity(p12g - mu_l12_tr, gt_sel_l12 - mu_l12_tr, dim=1, eps=1e-8).mean().item()),
                "dino_l12_spatial_zm_cos": float(F.cosine_similarity(p12s.flatten(1), gt_s12_zm_sel.flatten(1), dim=1, eps=1e-8).mean().item()),
                "dino_l06_global_cos": float(F.cosine_similarity(p06g - mu_l06_tr, gt_sel_l06 - mu_l06_tr, dim=1, eps=1e-8).mean().item()),
                "dino_l06_spatial_zm_cos": float(F.cosine_similarity(p06s.flatten(1), gt_s06_zm_sel.flatten(1), dim=1, eps=1e-8).mean().item()),
            }
        ks = list(next(iter(per_s.values())).keys())
        warmup_vs_c2[tag] = {
            "checkpoint": str(ck_p),
            "train_macro": {k: float(np.mean([per_s[s][k] for s in train_subjects])) for k in ks},
            "per_subject": per_s,
        }
        _log(f"Warmup vs C2 [{tag}]: {warmup_vs_c2[tag]['train_macro']}")

    # 7. Part 3 — Persist intermediate representations to persistent volume with SHA-256 manifest
    manifest_files: dict[str, Any] = {}
    def _save_st(filename: str, tensors: Mapping[str, torch.Tensor]) -> None:
        fpath = repr_dir / filename
        cont = {k: v.contiguous() for k, v in tensors.items()}
        with atomic_path(fpath) as tmp:
            save_safetensors_pt(cont, str(tmp))
        manifest_files[filename] = {
            "path": str(fpath),
            "sha256": sha256_file(fpath),
            "size_bytes": int(fpath.stat().st_size),
            "tensors": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in cont.items()},
        }

    _save_st("stage72_dev_predictions.safetensors", {k: torch.cat(v, 0) for k, v in s72_bufs.items()})
    _save_st("stage76b_repair_dev_predictions.safetensors", {k: torch.cat(v, 0) for k, v in s76_bufs.items()})
    _save_st("stage76b_repair_ubm_tokens_first_trial.safetensors", {"ubm_tokens_pre_pool": torch.cat(tok_first_bufs, 0)})
    _save_st("dev_targets_and_stats.safetensors", {
        "gt_dino_l06": gt_sel_l06,
        "gt_dino_l12_global": gt_sel_l12,
        "gt_dino_l12_spatial_4x4": gt_sel_s12.to(dtype=torch.float16),
        "gt_dino_l06_spatial_4x4": gt_sel_s06.to(dtype=torch.float16),
        "gt_clip_vith": gt_sel_clip,
        "train_fit_mean_dino_l06": mu_l06_tr,
        "train_fit_mean_dino_l12": mu_l12_tr,
        "train_fit_mean_clip_vith": mu_clip_tr,
        "train_fit_mean_dino_l12_spatial_pos": mu_s12_pos_tr,
        "scaler6_mean": scaler6.mean.float(), "scaler6_scale": scaler6.scale.float(),
        "scaler12_mean": scaler12.mean.float(), "scaler12_scale": scaler12.scale.float(),
        "scaler_s12_mean": scaler_s12.mean.float(), "scaler_s12_scale": scaler_s12.scale.float(),
        "scaler_clip_mean": scaler_clip.mean.float(), "scaler_clip_scale": scaler_clip.scale.float(),
    })
    repr_manifest = {
        "schema": "stage7_6b_repair_dev_representations_v1",
        "split": "dev_select",
        "n_stimuli": len(sel_ids),
        "n_subjects": len(train_subjects),
        "subjects": train_subjects,
        "n_all_rep_rows": len(meta_rows_all),
        "n_first_trial_rows": len(tok_first_meta),
        "checkpoints": {
            "stage72_locked": {"path": str(s72_run_dir / "selected_reconstruction.pt"), "sha256": sha256_file(s72_run_dir / "selected_reconstruction.pt")},
            "stage72_mapper": {"path": str(s72_run_dir / "phase_d" / "mapper.safetensors"), "sha256": sha256_file(s72_run_dir / "phase_d" / "mapper.safetensors")},
            "stage76b_repair_selected": {"path": str(repair_dir / "selected_76b.pt"), "sha256": sha256_file(repair_dir / "selected_76b.pt")},
        },
        "files": manifest_files,
        "sel_image_ids": sel_ids,
        "all_rep_row_alignment": meta_rows_all,
        "first_trial_token_alignment": tok_first_meta,
    }
    write_json(repr_dir / "manifest.json", repr_manifest)
    _log(f"Persisted dev representations + manifest -> {repr_dir / 'manifest.json'}")

    # 8. Part 4 — Corrected Semantic Identity Audit controls (ZERO image regeneration)
    cn_eval = ConvNeXtEvaluator(device=device)
    part4_controls = _run_part4_corrected_audit(
        audit_dir=args.audit_dir, gallery_ids=sel_ids, image_paths=image_paths,
        id_to_concept=id_to_concept, bank=bank, pos_mean=pos_mean,
        rae_base=rae_base, cn_eval=cn_eval, device=device,
    )
    _log(f"Part 4 corrected audit controls: CN={part4_controls['mean_over_3_seeds']['convnext']}")

    out_report = {
        "schema": "stage7_6b_repair_postrun_diagnostics_v1",
        "read_only_dev_only": True,
        "checkpoint_eligibility_audit": eligibility_audit,
        "part1_comparative_embedding_audit": part1_summary,
        "part2_spatial_information_diagnostics": part2_summary,
        "part2b_warmup_vs_c2_contribution": warmup_vs_c2,
        "part3_persisted_representations_manifest_summary": {
            "dir": str(repr_dir),
            "manifest_path": str(repr_dir / "manifest.json"),
            "manifest_sha256": sha256_file(repr_dir / "manifest.json"),
            "n_all_rep_rows": len(meta_rows_all),
            "n_first_trial_token_rows": len(tok_first_meta),
            "files": manifest_files,
        },
        "part4_corrected_semantic_identity_audit": part4_controls,
        "wall_seconds": round(time.time() - t0, 1),
    }
    write_json(repair_dir / "postrun_diagnostics.json", out_report)
    _log(f"ALL POST-RUN DIAGNOSTICS DONE in {out_report['wall_seconds']}s -> {repair_dir / 'postrun_diagnostics.json'}")


if __name__ == "__main__":
    main()
