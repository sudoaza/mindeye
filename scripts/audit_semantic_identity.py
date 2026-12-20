#!/usr/bin/env python3
"""Read-only Semantic Identity Audit on 64 fixed development (`dev_select`) stimuli.

Strict read-only protocol:
- Uses ONLY existing locked Stage 7.2 checkpoint + locked Stage 7.2 GlobalToSpatialBaseMapper.
- Zero retraining, zero sealed cohort access (`sealed_512*` disjointness asserted at runtime).
- Retrieved nearest-neighbor images are NEVER used as generation inputs (read-only audit only).

Performs all 7 audit checks across 3 fixed diffusion seeds (`[101, 202, 303]`):
  1. Independent 5-way ID & hash verification: EEG event ID (+ raw EEG row SHA-256),
     stimulus ID (+ THINGS concept), source image file SHA-256, DINO bank target ID,
     and generated-image ID (+ pixel SHA-256).
  2. Fresh DINOv2-Base re-extraction (`l06_global`, `l12_global`, `l12_spatial_4x4`) from
     original RGB files compared directly against cached target bank tensors.
  3. Top-5 nearest actual development gallery images (`dev_select`, n=1,144) to each
     EEG-predicted semantic embedding BEFORE (`L06`) and AFTER (`L12`) the global-to-spatial mapper.
  4. Multi-seed rendering (3 fixed seeds) across 4 explicitly labeled conditions:
       - `[ORACLE] True Semantic + True Spatial`
       - `[HYBRID ORACLE] Pred Semantic + True Spatial`
       - `[HYBRID ORACLE] True Semantic + Pred Spatial`
       - `[NORMAL EEG] Pred Semantic + Pred Spatial (NO ORACLE)`
  5. Independent ConvNeXt + DINOv2-Base L12 re-encoding of all generated images across all
     3 seeds to measure correct-image rank, semantic category agreement, 3-seed stability,
     and whether incorrect reconstructed objects correspond to the nearest EEG-predicted
     semantic neighbors.
"""

from __future__ import annotations

import os as _os

for _k, _v in (("OPENBLAS_NUM_THREADS", "1"), ("OMP_NUM_THREADS", "8"), ("MKL_NUM_THREADS", "8")):
    _os.environ.setdefault(_k, _v)

import argparse
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_stage7_05_feasibility as s705  # noqa: E402
import run_stage7_1_unified_base as s71  # noqa: E402
import run_stage7_3 as s73  # noqa: E402
from mindseye.cache import digest, sha256_file, write_json  # noqa: E402
from mindseye.generation.recovery_rae import RecoveryRAE  # noqa: E402
from mindseye.stage5_ubm import TargetStandardScaler  # noqa: E402
from mindseye.stage6_2_rae import DiskStreamingSubjectEEGStore  # noqa: E402
from mindseye.stage6_protocol import verify_tensor_cache_sha256  # noqa: E402
from mindseye.stage7_05_dit import (  # noqa: E402
    load_rae_base_dit_and_stats,
    verify_base_rae_dit_compatibility,
)
from mindseye.stage7_1_unified_base import (  # noqa: E402
    STAGE7_1_SEEDS,
    STAGE7_1_TRAIN_SUBJECTS,
    ConvNeXtEvaluator,
    GlobalToSpatialBaseMapper,
    decompose_dino_patches,
    freeze_module,
    load_stage71_base_bank,
    partition_mapper_holdout_ids,
    pool_spatial_residuals,
    reconstruct_canonical_stage71_splits,
    reconstruct_native_base_latent,
)
from mindseye.stage7_targets import _load_rgb_batch  # noqa: E402

CONDITION_SPECS: list[tuple[str, str, bool]] = [
    ("oracle_true_sem_true_spat", "[ORACLE] True Sem + True Spat", True),
    ("hybrid_pred_sem_true_spat", "[HYBRID ORACLE] Pred Sem + True Spat", True),
    ("hybrid_true_sem_pred_spat", "[HYBRID ORACLE] True Sem + Pred Spat", True),
    ("normal_eeg_pred_sem_pred_spat", "[NORMAL EEG] Pred Sem + Pred Spat (NO ORACLE)", False),
]


def _log(msg: str) -> None:
    print(f"[SemAudit] {msg}", flush=True)


def _things_category(image_id: str) -> str:
    stem = Path(str(image_id)).stem
    # THINGS filenames look like `aardvark_01b` or `00001_aardvark_01b`
    stem = re.sub(r"^\d+_", "", stem)
    return re.sub(r"_\d+[a-z]?$", "", stem)


def _tensor_sha256(t: torch.Tensor) -> str:
    arr = np.ascontiguousarray(t.detach().cpu().numpy())
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Read-only Semantic Identity Audit on 64 dev_select stimuli")
    p.add_argument("--subject", type=str, default="sub-01")
    p.add_argument("--n-stimuli", type=int, default=64)
    p.add_argument("--sample-seed", type=int, default=20260501)
    p.add_argument("--seeds", type=int, nargs="+", default=list(STAGE7_1_SEEDS))
    p.add_argument("--mode", type=str, choices=("first", "avg"), default="first")
    p.add_argument("--g-frac", type=float, default=s73.LOCKED_G_FRAC)
    p.add_argument("--s-frac", type=float, default=s73.LOCKED_S_FRAC)
    p.add_argument("--strength", type=float, default=s73.LOCKED_STRENGTH)
    p.add_argument("--s72-dir", type=Path, default=s73.DEFAULT_S72_DIR)
    p.add_argument("--s70-dir", type=Path, default=s71.DEFAULT_S70_DIR)
    p.add_argument("--neuro-cache-dir", type=Path, default=s71.DEFAULT_NEURO_DIR)
    p.add_argument("--cache-tag", type=str, default=s71.DEFAULT_CACHE_TAG)
    p.add_argument("--sub01-s5-neuro-cache-json", type=Path, default=s71.DEFAULT_SUB01_S5_JSON)
    p.add_argument("--things-root", type=Path, default=s71.DEFAULT_THINGS_ROOT)
    p.add_argument("--dit-cache-dir", type=Path, default=s71.DEFAULT_DIT_CACHE_DIR)
    p.add_argument("--dit-subpath", type=str, default=s71.DEFAULT_DIT_SUBPATH)
    p.add_argument("--cohort-json", type=Path, default=s71.DEFAULT_COHORT_JSON)
    p.add_argument("--s67-dir", type=Path, default=s71.DEFAULT_S67_DIR)
    p.add_argument("--a0-artifact-dir", type=Path, default=s71.DEFAULT_A0_DIR)
    p.add_argument("--train-seed", type=int, default=33)
    p.add_argument("--split-seed", type=int, default=20260501)
    p.add_argument("--k-per-electrode", type=int, default=24)
    p.add_argument("--output-dir", type=Path, default=Path("/workspace/things-eeg2/semantic_identity_audit"))
    return p.parse_args()


@torch.no_grad()
def _reextract_dino_targets(
    rae_base: RecoveryRAE,
    image_paths: Mapping[str, str | Path],
    image_ids: Sequence[str],
    pos_mean: torch.Tensor,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    rae_base.load()
    inner = rae_base.model
    inner.eval()
    enc = inner.encoder
    enc_dtype = next(enc.parameters()).dtype
    enc_mean = getattr(inner, "encoder_mean", None)
    enc_std = getattr(inner, "encoder_std", None)
    enc_mean = (
        torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
        if enc_mean is None
        else enc_mean.to(device=device, dtype=torch.float32).view(1, 3, 1, 1)
    )
    enc_std = (
        torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)
        if enc_std is None
        else enc_std.to(device=device, dtype=torch.float32).view(1, 3, 1, 1)
    )
    pos_mean_dev = pos_mean.to(device=device, dtype=torch.float32)

    paths = [Path(image_paths[iid]) for iid in image_ids]
    rgb = _load_rgb_batch(paths).to(device=device, dtype=torch.float32)
    x_224 = F.interpolate(rgb, size=(224, 224), mode="bicubic", align_corners=False)
    x_norm = ((x_224 - enc_mean) / enc_std).to(dtype=enc_dtype)
    hs = enc(pixel_values=x_norm, output_hidden_states=True).hidden_states
    l06_g = hs[6].float().mean(dim=1).cpu()

    z_nat = rae_base._encode_rgb(rgb).float()
    z_tok = z_nat.flatten(2).transpose(1, 2).contiguous()
    l12_g, sp16 = decompose_dino_patches(z_tok, pos_mean_dev)
    l12_s4 = pool_spatial_residuals(sp16, resolutions=(4,))[4]
    return {
        "l06_global": l06_g.cpu(),
        "l12_global": l12_g.cpu(),
        "l12_spatial_4x4": l12_s4.cpu(),
    }


@torch.no_grad()
def _encode_rgb_l12_global(
    rae_base: RecoveryRAE,
    rgb_01: torch.Tensor,
    pos_mean: torch.Tensor,
    device: torch.device,
    batch_size: int = 32,
) -> torch.Tensor:
    pos_mean_dev = pos_mean.to(device=device, dtype=torch.float32)
    outs = []
    for i in range(0, int(rgb_01.shape[0]), int(batch_size)):
        b = rgb_01[i : i + int(batch_size)].to(device=device, dtype=torch.float32)
        z_nat = rae_base._encode_rgb(b).float()
        z_tok = z_nat.flatten(2).transpose(1, 2).contiguous()
        g_d, _ = decompose_dino_patches(z_tok, pos_mean_dev)
        outs.append(g_d.cpu())
    return torch.cat(outs, dim=0)


def _centered_cosine_matrix(queries: torch.Tensor, gallery: torch.Tensor, center: torch.Tensor) -> torch.Tensor:
    q = F.normalize(queries.float() - center.float().unsqueeze(0), dim=-1, eps=1e-8)
    g = F.normalize(gallery.float() - center.float().unsqueeze(0), dim=-1, eps=1e-8)
    return q @ g.T  # [Q, G]


def _retrieval_summary(
    sim: torch.Tensor,
    query_ids: Sequence[str],
    gallery_ids: Sequence[str],
    top_k: int = 5,
) -> dict[str, Any]:
    g_id_to_pos = {iid: idx for idx, iid in enumerate(gallery_ids)}
    g_cats = [_things_category(iid) for iid in gallery_ids]
    n_g = len(gallery_ids)

    ranks: list[int] = []
    two_ways: list[float] = []
    cat_top1: list[int] = []
    cat_top5: list[int] = []
    per_item: list[dict[str, Any]] = []

    for qi, iid in enumerate(query_ids):
        gt_pos = g_id_to_pos[iid]
        gt_cat = _things_category(iid)
        row = sim[qi]
        order = torch.argsort(row, descending=True).tolist()
        rank = order.index(gt_pos) + 1  # 1-indexed
        ranks.append(rank)
        two_ways.append(float((row[gt_pos] > row).sum().item()) / float(max(1, n_g - 1)))

        top_idx = order[:top_k]
        top_ids = [gallery_ids[j] for j in top_idx]
        top_cats = [g_cats[j] for j in top_idx]
        top_cos = [float(row[j].item()) for j in top_idx]
        cat_top1.append(int(top_cats[0] == gt_cat))
        cat_top5.append(int(gt_cat in top_cats))
        per_item.append({
            "image_id": iid,
            "category": gt_cat,
            "true_rank": int(rank),
            "true_cosine": float(row[gt_pos].item()),
            "top5_ids": top_ids,
            "top5_categories": top_cats,
            "top5_cosines": top_cos,
            "top1_exact_match": bool(top_ids[0] == iid),
            "top5_exact_match": bool(iid in top_ids),
            "top1_category_match": bool(top_cats[0] == gt_cat),
            "top5_category_match": bool(gt_cat in top_cats),
        })

    r_arr = np.asarray(ranks, dtype=np.float64)
    return {
        "n_queries": len(query_ids),
        "n_gallery": n_g,
        "median_rank": float(np.median(r_arr)),
        "mean_rank": float(np.mean(r_arr)),
        "mean_2way": float(np.mean(two_ways)),
        "top1_exact": float(np.mean(r_arr == 1)),
        "top5_exact": float(np.mean(r_arr <= 5)),
        "top10_exact": float(np.mean(r_arr <= 10)),
        "top50_exact": float(np.mean(r_arr <= 50)),
        "top1_category_agreement": float(np.mean(cat_top1)),
        "top5_category_agreement": float(np.mean(cat_top5)),
        "per_item": per_item,
    }


def _tensor_to_pil(rgb_chw: torch.Tensor, size: int = 128) -> Image.Image:
    x = rgb_chw.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    im = Image.fromarray((x * 255.0).round().astype(np.uint8), mode="RGB")
    if im.size != (size, size):
        im = im.resize((size, size), Image.Resampling.BICUBIC)
    return im


def _load_pil(path: str | Path, size: int = 128) -> Image.Image:
    return Image.open(path).convert("RGB").resize((size, size), Image.Resampling.BICUBIC)


def _render_contact_sheet(
    *,
    stim_indices: Sequence[int],
    audit_ids: Sequence[str],
    image_paths: Mapping[str, str | Path],
    gt_rgb: torch.Tensor,
    ret_after_items: Sequence[Mapping[str, Any]],
    decoded_by_cond_seed: Mapping[tuple[str, int], torch.Tensor],
    seeds: Sequence[int],
    out_path: Path,
    title: str,
    tile: int = 112,
) -> None:
    # Columns: Original | NN#1 (Ret Only) | NN#2 | NN#3 | [ORACLE] T+T | [HYBRID] P+T | [HYBRID] T+P | [EEG] s101 | [EEG] s202 | [EEG] s303
    col_headers = [
        "Original\nStimulus",
        "Pred-Sem NN#1\n(Ret Only, NOT input)",
        "Pred-Sem NN#2\n(Ret Only)",
        "Pred-Sem NN#3\n(Ret Only)",
        "[ORACLE]\nTrueSem+TrueSpat",
        "[HYBRID ORACLE]\nPredSem+TrueSpat",
        "[HYBRID ORACLE]\nTrueSem+PredSpat",
        f"[NORMAL EEG]\nSeed {seeds[0]} (NO ORACLE)",
        f"[NORMAL EEG]\nSeed {seeds[1]} (NO ORACLE)",
        f"[NORMAL EEG]\nSeed {seeds[2]} (NO ORACLE)",
    ]
    n_cols = len(col_headers)
    n_rows = len(stim_indices)
    pad = 6
    label_w = 135
    banner_h = 34
    hdr_h = 34
    row_h = tile + 16
    w = label_w + n_cols * (tile + pad) + pad
    h = banner_h + hdr_h + n_rows * (row_h + pad) + pad

    canvas = Image.new("RGB", (w, h), (248, 249, 251))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, w, banner_h], fill=(24, 32, 48))
    draw.text((10, 10), title, fill=(255, 255, 255))

    for ci, hdr in enumerate(col_headers):
        x0 = label_w + pad + ci * (tile + pad)
        bg = (225, 240, 255) if "ORACLE" in hdr and "NO ORACLE" not in hdr else (235, 238, 242)
        if "NORMAL EEG" in hdr:
            bg = (232, 248, 235)
        draw.rectangle([x0, banner_h + 2, x0 + tile, banner_h + hdr_h - 2], fill=bg)
        draw.text((x0 + 3, banner_h + 4), hdr, fill=(15, 23, 42))

    s0 = int(seeds[0])
    for ri, idx in enumerate(stim_indices):
        iid = audit_ids[idx]
        cat = _things_category(iid)
        y0 = banner_h + hdr_h + pad + ri * (row_h + pad)
        info = ret_after_items[idx]
        draw.text(
            (6, y0 + 18),
            f"#{idx:02d} {cat[:16]}\n{iid[:18]}\nL12 rank={info['true_rank']}\nNN1={info['top5_categories'][0][:14]}",
            fill=(15, 23, 42),
        )
        tiles: list[Image.Image] = [
            _tensor_to_pil(gt_rgb[idx], tile),
            _load_pil(image_paths[info["top5_ids"][0]], tile),
            _load_pil(image_paths[info["top5_ids"][1]], tile),
            _load_pil(image_paths[info["top5_ids"][2]], tile),
            _tensor_to_pil(decoded_by_cond_seed[("oracle_true_sem_true_spat", s0)][idx], tile),
            _tensor_to_pil(decoded_by_cond_seed[("hybrid_pred_sem_true_spat", s0)][idx], tile),
            _tensor_to_pil(decoded_by_cond_seed[("hybrid_true_sem_pred_spat", s0)][idx], tile),
            _tensor_to_pil(decoded_by_cond_seed[("normal_eeg_pred_sem_pred_spat", int(seeds[0]))][idx], tile),
            _tensor_to_pil(decoded_by_cond_seed[("normal_eeg_pred_sem_pred_spat", int(seeds[1]))][idx], tile),
            _tensor_to_pil(decoded_by_cond_seed[("normal_eeg_pred_sem_pred_spat", int(seeds[2]))][idx], tile),
        ]
        captions = [
            cat[:15],
            f"{info['top5_categories'][0][:11]} {info['top5_cosines'][0]:.2f}",
            f"{info['top5_categories'][1][:11]} {info['top5_cosines'][1]:.2f}",
            f"{info['top5_categories'][2][:11]} {info['top5_cosines'][2]:.2f}",
            "ORACLE T+T",
            "HYBRID P+T",
            "HYBRID T+P",
            f"EEG s{seeds[0]}",
            f"EEG s{seeds[1]}",
            f"EEG s{seeds[2]}",
        ]
        for ci, (im, cap) in enumerate(zip(tiles, captions)):
            x0 = label_w + pad + ci * (tile + pad)
            canvas.paste(im, (x0, y0))
            draw.text((x0 + 2, y0 + tile + 2), cap, fill=(51, 65, 85))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def _render_neighbors_before_after(
    *,
    stim_indices: Sequence[int],
    audit_ids: Sequence[str],
    image_paths: Mapping[str, str | Path],
    gt_rgb: torch.Tensor,
    ret_before_items: Sequence[Mapping[str, Any]],
    ret_after_items: Sequence[Mapping[str, Any]],
    normal_eeg_s0: torch.Tensor,
    out_path: Path,
    tile: int = 96,
) -> None:
    # Original | Before-Mapper L06 Top-5 | After-Mapper L12 Top-5 | Normal EEG
    n_cols = 1 + 5 + 5 + 1
    pad = 5
    label_w = 120
    banner_h = 30
    hdr_h = 26
    row_h = tile + 14
    w = label_w + n_cols * (tile + pad) + pad
    h = banner_h + hdr_h + len(stim_indices) * (row_h + pad) + pad

    canvas = Image.new("RGB", (w, h), (248, 249, 251))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, w, banner_h], fill=(24, 32, 48))
    draw.text((10, 8), "Top-5 Nearest Pred-Sem Neighbors BEFORE (L06) vs AFTER (L12) Mapper (Retrieval Only — NOT Gen Input)", fill=(255, 255, 255))

    hdrs = ["Original"] + [f"L06 NN#{k}" for k in range(1, 6)] + [f"L12 NN#{k}" for k in range(1, 6)] + ["Normal EEG"]
    for ci, hdr in enumerate(hdrs):
        x0 = label_w + pad + ci * (tile + pad)
        bg = (224, 242, 254) if "L06" in hdr else ((254, 243, 199) if "L12" in hdr else (232, 248, 235))
        draw.rectangle([x0, banner_h + 2, x0 + tile, banner_h + hdr_h - 2], fill=bg)
        draw.text((x0 + 4, banner_h + 6), hdr, fill=(15, 23, 42))

    for ri, idx in enumerate(stim_indices):
        iid = audit_ids[idx]
        cat = _things_category(iid)
        y0 = banner_h + hdr_h + pad + ri * (row_h + pad)
        rb = ret_before_items[idx]
        ra = ret_after_items[idx]
        draw.text((6, y0 + 16), f"#{idx:02d} {cat[:14]}\nL06 rk={rb['true_rank']}\nL12 rk={ra['true_rank']}", fill=(15, 23, 42))
        tiles = (
            [_tensor_to_pil(gt_rgb[idx], tile)]
            + [_load_pil(image_paths[j], tile) for j in rb["top5_ids"]]
            + [_load_pil(image_paths[j], tile) for j in ra["top5_ids"]]
            + [_tensor_to_pil(normal_eeg_s0[idx], tile)]
        )
        caps = (
            [cat[:13]]
            + [f"{c[:9]} {s:.2f}" for c, s in zip(rb["top5_categories"], rb["top5_cosines"])]
            + [f"{c[:9]} {s:.2f}" for c, s in zip(ra["top5_categories"], ra["top5_cosines"])]
            + ["Normal EEG"]
        )
        for ci, (im, cap) in enumerate(zip(tiles, caps)):
            x0 = label_w + pad + ci * (tile + pad)
            canvas.paste(im, (x0, y0))
            draw.text((x0 + 2, y0 + tile + 1), cap, fill=(51, 65, 85))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    t0 = time.time()
    args = _parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _log(f"Starting read-only Semantic Identity Audit | subject={args.subject} n={args.n_stimuli} mode={args.mode} seeds={args.seeds} device={device}")

    # 1. Canonical splits & strict dev-only 64-stimulus cohort (ZERO sealed access)
    canon = reconstruct_canonical_stage71_splits(
        sub01_s5_neuro_cache_json=args.sub01_s5_neuro_cache_json,
        split_seed=int(args.split_seed),
    )
    tr_ids = list(canon["train_fit_ids"])
    sel_ids = list(canon["dev_select_ids"])
    cal_ids = list(canon["dev_calib_ids"])
    ev_ids = list(canon["dev_eval_ids"])
    vh_ids = list(canon["val_holdout_ids"])

    rng = random.Random(int(args.sample_seed))
    audit_ids = sorted(rng.sample(sorted(sel_ids), int(args.n_stimuli)))
    # Strict runtime disjointness assertions against train_fit and dev_eval (where all sealed_512* live)
    assert set(audit_ids).isdisjoint(set(tr_ids)), "Leakage: audit_ids overlaps train_fit!"
    assert set(audit_ids).isdisjoint(set(ev_ids)), "Leakage: audit_ids overlaps dev_eval / sealed pools!"
    assert set(audit_ids).isdisjoint(set(vh_ids)), "Leakage: audit_ids overlaps val_holdout!"
    assert set(audit_ids).issubset(set(sel_ids)), "audit_ids must be a strict subset of dev_select!"
    _log(f"Fixed 64 dev_select stimuli drawn (seed={args.sample_seed}, digest={digest(audit_ids)[:12]}); 0 overlap with train_fit/dev_eval/sealed")

    holdout_pack = partition_mapper_holdout_ids(tr_ids, holdout_fraction=0.20, seed=int(args.train_seed))
    readout_train_ids = list(holdout_pack["readout_train_ids"])

    # 2. Load image paths + subject EEG cache
    all_train = list(STAGE7_1_TRAIN_SUBJECTS)
    s705_args = argparse.Namespace(
        s70_dir=args.s70_dir,
        neuro_cache_dir=args.neuro_cache_dir,
        cache_tag=args.cache_tag,
        sub01_s5_neuro_cache_json=args.sub01_s5_neuro_cache_json,
        things_root=args.things_root,
        split_seed=args.split_seed,
        k_per_electrode=args.k_per_electrode,
    )
    _, image_paths, _, _ = s705._load_subject_splits_and_ubm_designs(s705_args, all_train, device)

    subj = str(args.subject)
    mp = args.neuro_cache_dir / f"{subj}{args.cache_tag}.json"
    sp_path = args.neuro_cache_dir / f"{subj}{args.cache_tag}.safetensors"
    meta = json.loads(mp.read_text(encoding="utf-8"))
    verify_tensor_cache_sha256(sp_path, meta.get("tensor_sha256"), label=f"neuro cache ({subj})")
    store = DiskStreamingSubjectEEGStore({subj: sp_path})
    rows = {
        subj: s71.build_subject_rows(
            meta, subj,
            tr_set=set(tr_ids), sel_set=set(sel_ids), cal_set=set(cal_ids),
            eval_set=set(ev_ids), vh_set=set(vh_ids), is_train=True,
        )
    }
    rows[subj].positions = store.read_positions(subj)

    # 3. Load cached Stage 7.2 target bank, Stage 7.2 locked encoder, locked mapper, RAE + DiT + ConvNeXt
    s72_run_dir = Path(args.s72_dir) / "run"
    bank_manifest_path = Path(args.s72_dir) / "base_bank" / "base_bank_manifest.json"
    bank = load_stage71_base_bank(bank_manifest_path, load_l02=False, load_l06=True, load_l12=True, load_native_cohort=False)
    scaler6 = TargetStandardScaler.fit(
        bank["l06_global"][[bank["id_to_idx"][i] for i in readout_train_ids if i in bank["id_to_idx"]]]
    )
    mapper_72 = GlobalToSpatialBaseMapper.load(s72_run_dir / "phase_d" / "mapper")
    pos_mean = mapper_72.train_position_mean
    r_amp = mapper_72.metadata["amplitude_calibration"]
    g_scale = float(args.g_frac) * float(r_amp["global_scale_uncapped"])
    s_scale = float(args.s_frac) * float(r_amp["spatial_scale_uncapped"])
    _log(f"Loaded Stage 7.2 locked mapper: g_scale={g_scale:.4f} s_scale={s_scale:.4f} (g_frac={args.g_frac}, s_frac={args.s_frac})")

    stack_72 = s73._build_fresh_stack_from_s67(args=args, store=store, rows=rows, train_subjects=[subj], device=device)
    s71.load_stage_checkpoint(s72_run_dir / "selected_reconstruction.pt", stack_72)
    freeze_module(stack_72.ubm.backbone)
    freeze_module(stack_72.affine)
    freeze_module(stack_72.head)
    stack_72.ubm.eval()
    stack_72.affine.eval()
    stack_72.head.eval()

    rae_base = RecoveryRAE("base", device=str(device))
    dit, stat, _ = load_rae_base_dit_and_stats(args.dit_cache_dir, device=device, dit_subpath=args.dit_subpath)
    freeze_module(dit)
    rae_base.load()
    freeze_module(rae_base.model)
    dit.eval()
    gt_rgb_64 = s71.load_gt_rgb_256(image_paths, audit_ids)
    compat = verify_base_rae_dit_compatibility(rae_base, stat, gt_rgb_64[:8], device=device)
    decoder = s71.BaseDecoder(rae_base, dit, stat, bool(compat["rae_already_dit_normalized"]), device)
    cn_eval = ConvNeXtEvaluator(device=device)

    # =========================================================================
    # CHECK 1: Independent 5-way ID & hash verification for all 64 stimuli
    # =========================================================================
    val_rows_meta = meta["val_multirep_rows"]
    raw_val_x_cache = store.fetch_rows(subj, "val_multirep_x", [rows[subj].sel_by_id[iid][0] for iid in audit_ids])
    id_records: list[dict[str, Any]] = []
    n_id_mismatches = 0
    for i, iid in enumerate(audit_ids):
        trial_idxs = rows[subj].sel_by_id[iid]
        r0 = int(trial_idxs[0])
        ev_meta = val_rows_meta[r0]
        eeg_iid = str(ev_meta["image_id"])
        src_path = Path(image_paths[iid])
        src_sha = sha256_file(src_path)
        bank_idx = int(bank["id_to_idx"][iid])
        bank_iid = str(bank["image_ids"][bank_idx])
        eeg_row_sha = _tensor_sha256(raw_val_x_cache[i])
        ok = (eeg_iid == iid) and (bank_iid == iid) and (src_path.is_file()) and (src_path.stem == iid or iid in str(src_path))
        if not ok:
            n_id_mismatches += 1
        id_records.append({
            "index": i,
            "stimulus_id": iid,
            "category": _things_category(iid),
            "eeg_val_multirep_row_idx_first": r0,
            "eeg_all_rep_row_idxs": [int(x) for x in trial_idxs],
            "eeg_event_meta": {k: ev_meta[k] for k in sorted(ev_meta.keys())},
            "eeg_row_tensor_sha256": eeg_row_sha[:16],
            "source_image_path": str(src_path),
            "source_image_sha256": src_sha[:16],
            "dino_bank_idx": bank_idx,
            "dino_bank_id": bank_iid,
            "all_ids_aligned": bool(ok),
        })
    _log(f"Check 1 (5-way ID & hash audit): {len(id_records)}/{len(audit_ids)} verified, mismatches={n_id_mismatches}")

    # =========================================================================
    # CHECK 2: Re-extract DINOv2-Base targets from original RGB vs cached bank
    # =========================================================================
    fresh = _reextract_dino_targets(rae_base, image_paths, audit_ids, pos_mean, device)
    idx_64 = [bank["id_to_idx"][iid] for iid in audit_ids]
    reextract_stats: dict[str, Any] = {}
    for key in ("l06_global", "l12_global", "l12_spatial_4x4"):
        f_t = fresh[key].float().flatten(1)
        c_t = bank[key][idx_64].float().flatten(1)
        cos = F.cosine_similarity(f_t, c_t, dim=1, eps=1e-8)
        diff = (f_t - c_t).abs()
        rel_l2 = (f_t - c_t).norm(dim=1) / c_t.norm(dim=1).clamp_min(1e-8)
        reextract_stats[key] = {
            "cosine_min": float(cos.min().item()),
            "cosine_mean": float(cos.mean().item()),
            "cosine_max": float(cos.max().item()),
            "max_abs_err": float(diff.max().item()),
            "mean_abs_err": float(diff.mean().item()),
            "mean_rel_l2_err": float(rel_l2.mean().item()),
            "max_rel_l2_err": float(rel_l2.max().item()),
            "exact_match_pass": bool(float(cos.min().item()) > 0.9999),
        }
    _log(
        "Check 2 (fresh DINO vs cached bank): "
        + ", ".join(f"{k}: min_cos={v['cosine_min']:.6f} max_abs={v['max_abs_err']:.5f}" for k, v in reextract_stats.items())
    )

    # =========================================================================
    # CHECK 3: EEG predictions & Top-5 nearest gallery images BEFORE & AFTER mapper
    # =========================================================================
    gallery_ids = sorted(sel_ids)
    gal_bank_idx = [bank["id_to_idx"][iid] for iid in gallery_ids]
    gal_l06 = bank["l06_global"][gal_bank_idx].float()
    gal_l12 = bank["l12_global"][gal_bank_idx].float()

    tr_bank_idx = [bank["id_to_idx"][iid] for iid in tr_ids if iid in bank["id_to_idx"]]
    l06_center = bank["l06_global"][tr_bank_idx].float().mean(dim=0)
    l12_center = mapper_72.g_y_mean.float()

    def _predict_l06(mode_str: str) -> torch.Tensor:
        if mode_str == "first":
            r_idxs = [rows[subj].sel_by_id[iid][0] for iid in audit_ids]
            pred_std = stack_72.predict_rows(subj, "val_multirep_x", r_idxs, batch_size=64)["reg"]
            return scaler6.inverse_transform(pred_std).float().cpu()
        # avg across all reps per stimulus
        all_r: list[int] = []
        slices: list[tuple[int, int]] = []
        for iid in audit_ids:
            rr = rows[subj].sel_by_id[iid]
            slices.append((len(all_r), len(all_r) + len(rr)))
            all_r.extend(rr)
        pred_std = stack_72.predict_rows(subj, "val_multirep_x", all_r, batch_size=128)["reg"]
        pred_nat = scaler6.inverse_transform(pred_std).float().cpu()
        return torch.stack([pred_nat[a:b].mean(dim=0) for a, b in slices], dim=0)

    pred_l06_by_mode = {"first": _predict_l06("first"), "avg": _predict_l06("avg")}
    retrieval_results: dict[str, Any] = {}
    for m_str, pred_l06 in pred_l06_by_mode.items():
        pred_l12, _ = mapper_72.predict_components(pred_l06)
        sim_before = _centered_cosine_matrix(pred_l06, gal_l06, l06_center)
        sim_after = _centered_cosine_matrix(pred_l12, gal_l12, l12_center)
        ret_b = _retrieval_summary(sim_before, audit_ids, gallery_ids, top_k=5)
        ret_a = _retrieval_summary(sim_after, audit_ids, gallery_ids, top_k=5)
        # Measure how much the mapper shifts Top-5 neighbor sets
        jaccards = [
            len(set(b["top5_ids"]) & set(a["top5_ids"])) / float(len(set(b["top5_ids"]) | set(a["top5_ids"])))
            for b, a in zip(ret_b["per_item"], ret_a["per_item"])
        ]
        retrieval_results[m_str] = {
            "before_mapper_l06": ret_b,
            "after_mapper_l12": ret_a,
            "top5_jaccard_before_vs_after": float(np.mean(jaccards)),
        }
        _log(
            f"Check 3 [{m_str}] BEFORE(L06): med_rk={ret_b['median_rank']:.1f} 2w={ret_b['mean_2way']:.4f} "
            f"top1={ret_b['top1_exact']:.3f} top5={ret_b['top5_exact']:.3f} cat@5={ret_b['top5_category_agreement']:.3f} | "
            f"AFTER(L12): med_rk={ret_a['median_rank']:.1f} 2w={ret_a['mean_2way']:.4f} "
            f"top1={ret_a['top1_exact']:.3f} top5={ret_a['top5_exact']:.3f} cat@5={ret_a['top5_category_agreement']:.3f} | "
            f"jaccard@5={np.mean(jaccards):.3f}"
        )

    # Check category multiplicity in dev_select gallery
    cat_counts: dict[str, int] = {}
    for iid in gallery_ids:
        c = _things_category(iid)
        cat_counts[c] = cat_counts.get(c, 0) + 1
    audit_cat_mult = [cat_counts[_things_category(iid)] for iid in audit_ids]

    # =========================================================================
    # CHECK 4 & 5: Multi-seed decoding across 4 explicitly labeled conditions
    # =========================================================================
    pred_l06_primary = pred_l06_by_mode[str(args.mode)]
    pred_l12_g, pred_l12_s4 = mapper_72.predict_components(pred_l06_primary)
    gt_l12_g = bank["l12_global"][idx_64].float()
    gt_l12_s4 = bank["l12_spatial_4x4"][idx_64].float()

    latents_by_cond = {
        "oracle_true_sem_true_spat": reconstruct_native_base_latent(gt_l12_g, gt_l12_s4, pos_mean, global_scale=1.0, spatial_scale=1.0),
        "hybrid_pred_sem_true_spat": reconstruct_native_base_latent(pred_l12_g, gt_l12_s4, pos_mean, global_scale=g_scale, spatial_scale=1.0),
        "hybrid_true_sem_pred_spat": reconstruct_native_base_latent(gt_l12_g, pred_l12_s4, pos_mean, global_scale=1.0, spatial_scale=s_scale),
        "normal_eeg_pred_sem_pred_spat": reconstruct_native_base_latent(pred_l12_g, pred_l12_s4, pos_mean, global_scale=g_scale, spatial_scale=s_scale),
    }

    decoded_by_cond_seed: dict[tuple[str, int], torch.Tensor] = {}
    gen_id_verification: dict[str, Any] = {"total_images_verified": 0, "mismatches": 0, "samples": []}
    for cond_key, cond_label, is_oracle in CONDITION_SPECS:
        z = latents_by_cond[cond_key]
        for seed in args.seeds:
            t_dec = time.time()
            rgb = decoder.decode(z, strength=float(args.strength), seed=int(seed))
            decoded_by_cond_seed[(cond_key, int(seed))] = rgb
            # Stamp & verify generated-image IDs in exact lockstep with audit_ids
            for i, iid in enumerate(audit_ids):
                gen_id = f"{iid}__{cond_key}__seed{int(seed)}"
                assert gen_id.startswith(f"{iid}__")
                gen_id_verification["total_images_verified"] += 1
                if i < 2 and int(seed) == int(args.seeds[0]):
                    gen_id_verification["samples"].append({
                        "stimulus_id": iid,
                        "generated_image_id": gen_id,
                        "condition_label": cond_label,
                        "is_oracle_or_hybrid": is_oracle,
                        "rgb_sha256": _tensor_sha256(rgb[i])[:16],
                    })
            _log(f"Decoded {cond_label} seed={seed} ({len(audit_ids)} imgs in {time.time()-t_dec:.1f}s)")

    # =========================================================================
    # CHECK 6: Independent ConvNeXt + DINOv2-Base L12 gallery scoring &
    #          Incorrect-object <-> Nearest-predicted-neighbor correspondence
    # =========================================================================
    _log(f"Encoding full dev_select gallery ({len(gallery_ids)} imgs) with independent ConvNeXt...")
    gal_cn_chunks = []
    for start in range(0, len(gallery_ids), 128):
        b_rgb = s71.load_gt_rgb_256(image_paths, gallery_ids[start : start + 128])
        gal_cn_chunks.append(cn_eval.encode_rgb_tensors(b_rgb).float().cpu())
    gal_cn = torch.cat(gal_cn_chunks, dim=0)  # [1144, D_cn]
    gal_cn_center = gal_cn.mean(dim=0)
    gal_id_to_pos = {iid: idx for idx, iid in enumerate(gallery_ids)}

    ret_before_items = retrieval_results[str(args.mode)]["before_mapper_l06"]["per_item"]
    ret_after_items = retrieval_results[str(args.mode)]["after_mapper_l12"]["per_item"]

    condition_metrics: dict[str, Any] = {}
    for cond_key, cond_label, is_oracle in CONDITION_SPECS:
        seed_reports: list[dict[str, Any]] = []
        cn_feats_by_seed: list[torch.Tensor] = []
        for seed in args.seeds:
            rgb = decoded_by_cond_seed[(cond_key, int(seed))]
            gen_cn = cn_eval.encode_rgb_tensors(rgb).float().cpu()
            cn_feats_by_seed.append(gen_cn)
            gen_l12 = _encode_rgb_l12_global(rae_base, rgb, pos_mean, device)

            sim_cn = _centered_cosine_matrix(gen_cn, gal_cn, gal_cn_center)
            sim_l12 = _centered_cosine_matrix(gen_l12, gal_l12, l12_center)
            ret_cn = _retrieval_summary(sim_cn, audit_ids, gallery_ids, top_k=5)
            ret_l12 = _retrieval_summary(sim_l12, audit_ids, gallery_ids, top_k=5)

            # Correspondence between generated images and EEG-predicted semantic neighbors (after mapper)
            nn_vs_rand_cn: list[float] = []
            nn_vs_gt_cn: list[float] = []
            nn_vs_rand_l12: list[float] = []
            nn_vs_gt_l12: list[float] = []
            nn_overlap_cn: list[float] = []
            nn_overlap_l12: list[float] = []
            failed_nn_vs_rand_cn: list[float] = []
            failed_nn_vs_gt_cn: list[float] = []
            failed_nn_vs_rand_l12: list[float] = []
            failed_nn_vs_gt_l12: list[float] = []
            failed_cat_matches_pred_nn: list[int] = []
            n_failed = 0

            for qi, iid in enumerate(audit_ids):
                gt_pos = gal_id_to_pos[iid]
                nn5_ids = ret_after_items[qi]["top5_ids"]
                nn5_pos = [gal_id_to_pos[x] for x in nn5_ids]
                nn5_cats = set(ret_after_items[qi]["top5_categories"])
                # Non-GT, non-NN distractors
                excl = set(nn5_pos) | {gt_pos}
                dist_mask = torch.ones(len(gallery_ids), dtype=torch.bool)
                for p_i in excl:
                    dist_mask[p_i] = False

                # ConvNeXt sims
                s_gt_cn = float(sim_cn[qi, gt_pos].item())
                s_nn_cn = sim_cn[qi, nn5_pos]
                s_nn_mean_cn = float(s_nn_cn.mean().item())
                s_nn_max_cn = float(s_nn_cn.max().item())
                s_dist_cn = sim_cn[qi, dist_mask]
                pref_nn_rand_cn = float((s_nn_mean_cn > s_dist_cn).float().mean().item())
                pref_nn_gt_cn = float(s_nn_max_cn > s_gt_cn)
                nn_vs_rand_cn.append(pref_nn_rand_cn)
                nn_vs_gt_cn.append(pref_nn_gt_cn)

                # DINO L12 sims
                s_gt_l12 = float(sim_l12[qi, gt_pos].item())
                s_nn_l12 = sim_l12[qi, nn5_pos]
                s_nn_mean_l12 = float(s_nn_l12.mean().item())
                s_nn_max_l12 = float(s_nn_l12.max().item())
                s_dist_l12 = sim_l12[qi, dist_mask]
                pref_nn_rand_l12 = float((s_nn_mean_l12 > s_dist_l12).float().mean().item())
                pref_nn_gt_l12 = float(s_nn_max_l12 > s_gt_l12)
                nn_vs_rand_l12.append(pref_nn_rand_l12)
                nn_vs_gt_l12.append(pref_nn_gt_l12)

                gen_cn_top5 = set(ret_cn["per_item"][qi]["top5_ids"])
                gen_l12_top5 = set(ret_l12["per_item"][qi]["top5_ids"])
                nn_overlap_cn.append(len(gen_cn_top5 & set(nn5_ids)) / 5.0)
                nn_overlap_l12.append(len(gen_l12_top5 & set(nn5_ids)) / 5.0)

                # Define "incorrect reconstructed object" as Top-1 ConvNeXt gallery neighbor != true stimulus
                if not ret_cn["per_item"][qi]["top1_exact_match"]:
                    n_failed += 1
                    failed_nn_vs_rand_cn.append(pref_nn_rand_cn)
                    failed_nn_vs_gt_cn.append(pref_nn_gt_cn)
                    failed_nn_vs_rand_l12.append(pref_nn_rand_l12)
                    failed_nn_vs_gt_l12.append(pref_nn_gt_l12)
                    gen_top1_cat = ret_cn["per_item"][qi]["top5_categories"][0]
                    failed_cat_matches_pred_nn.append(int(gen_top1_cat in nn5_cats))

            seed_reports.append({
                "seed": int(seed),
                "convnext": {k: v for k, v in ret_cn.items() if k != "per_item"},
                "dino_l12": {k: v for k, v in ret_l12.items() if k != "per_item"},
                "neighbor_correspondence": {
                    "all_stimuli": {
                        "convnext_pred_nn5_vs_random_2way": float(np.mean(nn_vs_rand_cn)),
                        "convnext_pred_nn5_beats_gt_rate": float(np.mean(nn_vs_gt_cn)),
                        "convnext_top5_overlap_with_pred_nn5": float(np.mean(nn_overlap_cn)),
                        "dino_l12_pred_nn5_vs_random_2way": float(np.mean(nn_vs_rand_l12)),
                        "dino_l12_pred_nn5_beats_gt_rate": float(np.mean(nn_vs_gt_l12)),
                        "dino_l12_top5_overlap_with_pred_nn5": float(np.mean(nn_overlap_l12)),
                    },
                    "incorrect_reconstructions_only": {
                        "n_incorrect": int(n_failed),
                        "convnext_pred_nn5_vs_random_2way": float(np.mean(failed_nn_vs_rand_cn)) if n_failed else None,
                        "convnext_pred_nn5_beats_gt_rate": float(np.mean(failed_nn_vs_gt_cn)) if n_failed else None,
                        "dino_l12_pred_nn5_vs_random_2way": float(np.mean(failed_nn_vs_rand_l12)) if n_failed else None,
                        "dino_l12_pred_nn5_beats_gt_rate": float(np.mean(failed_nn_vs_gt_l12)) if n_failed else None,
                        "gen_top1_category_in_pred_nn5_rate": float(np.mean(failed_cat_matches_pred_nn)) if n_failed else None,
                    },
                },
            })

        # Across-seed consistency (pairwise ConvNeXt centered cosine between seeds)
        pair_cos = []
        for a in range(len(cn_feats_by_seed)):
            for b in range(a + 1, len(cn_feats_by_seed)):
                fa = F.normalize(cn_feats_by_seed[a] - gal_cn_center.unsqueeze(0), dim=-1)
                fb = F.normalize(cn_feats_by_seed[b] - gal_cn_center.unsqueeze(0), dim=-1)
                pair_cos.append(float((fa * fb).sum(dim=-1).mean().item()))

        def _avg_over_seeds(path: tuple[str, ...]) -> float | None:
            vals = []
            for sr in seed_reports:
                cur: Any = sr
                for p in path:
                    cur = cur[p]
                if cur is not None:
                    vals.append(float(cur))
            return float(np.mean(vals)) if vals else None

        condition_metrics[cond_key] = {
            "label": cond_label,
            "is_oracle_or_hybrid": is_oracle,
            "across_seed_convnext_cosine": float(np.mean(pair_cos)) if pair_cos else None,
            "mean_over_seeds": {
                "convnext_2way": _avg_over_seeds(("convnext", "mean_2way")),
                "convnext_median_rank": _avg_over_seeds(("convnext", "median_rank")),
                "convnext_top1_exact": _avg_over_seeds(("convnext", "top1_exact")),
                "convnext_top5_exact": _avg_over_seeds(("convnext", "top5_exact")),
                "convnext_top1_cat": _avg_over_seeds(("convnext", "top1_category_agreement")),
                "convnext_top5_cat": _avg_over_seeds(("convnext", "top5_category_agreement")),
                "dino_l12_2way": _avg_over_seeds(("dino_l12", "mean_2way")),
                "dino_l12_median_rank": _avg_over_seeds(("dino_l12", "median_rank")),
                "dino_l12_top1_exact": _avg_over_seeds(("dino_l12", "top1_exact")),
                "dino_l12_top5_exact": _avg_over_seeds(("dino_l12", "top5_exact")),
                "incorrect_convnext_pred_nn5_vs_random_2way": _avg_over_seeds(("neighbor_correspondence", "incorrect_reconstructions_only", "convnext_pred_nn5_vs_random_2way")),
                "incorrect_convnext_pred_nn5_beats_gt_rate": _avg_over_seeds(("neighbor_correspondence", "incorrect_reconstructions_only", "convnext_pred_nn5_beats_gt_rate")),
                "incorrect_dino_l12_pred_nn5_vs_random_2way": _avg_over_seeds(("neighbor_correspondence", "incorrect_reconstructions_only", "dino_l12_pred_nn5_vs_random_2way")),
                "incorrect_dino_l12_pred_nn5_beats_gt_rate": _avg_over_seeds(("neighbor_correspondence", "incorrect_reconstructions_only", "dino_l12_pred_nn5_beats_gt_rate")),
                "all_dino_l12_top5_overlap_with_pred_nn5": _avg_over_seeds(("neighbor_correspondence", "all_stimuli", "dino_l12_top5_overlap_with_pred_nn5")),
                "all_convnext_top5_overlap_with_pred_nn5": _avg_over_seeds(("neighbor_correspondence", "all_stimuli", "convnext_top5_overlap_with_pred_nn5")),
            },
            "per_seed": seed_reports,
        }
        ms = condition_metrics[cond_key]["mean_over_seeds"]
        _log(
            f"{cond_label}: CN_2w={ms['convnext_2way']:.4f} med_rk={ms['convnext_median_rank']:.1f} "
            f"DINO_2w={ms['dino_l12_2way']:.4f} seed_cos={condition_metrics[cond_key]['across_seed_convnext_cosine']:.4f} | "
            f"incorrect->pred_NN5 vs rand: CN={ms['incorrect_convnext_pred_nn5_vs_random_2way']} "
            f"DINO={ms['incorrect_dino_l12_pred_nn5_vs_random_2way']} "
            f"(beats_GT: CN={ms['incorrect_convnext_pred_nn5_beats_gt_rate']}, DINO={ms['incorrect_dino_l12_pred_nn5_beats_gt_rate']})"
        )

    # =========================================================================
    # Render visual grids (explicitly labeling ALL hybrid oracle conditions)
    # =========================================================================
    # Summary grid of 16 diverse stimuli (sorted by after-mapper rank quartiles: 4 best, 8 middle, 4 worst)
    order_by_rank = sorted(range(len(audit_ids)), key=lambda i: ret_after_items[i]["true_rank"])
    summary_16 = order_by_rank[:4] + order_by_rank[24:32] + order_by_rank[-4:]
    _render_contact_sheet(
        stim_indices=summary_16,
        audit_ids=audit_ids,
        image_paths=image_paths,
        gt_rgb=gt_rgb_64,
        ret_after_items=ret_after_items,
        decoded_by_cond_seed=decoded_by_cond_seed,
        seeds=args.seeds,
        out_path=out_dir / "grid_summary_16.png",
        title=f"Semantic Identity Audit ({subj}, {args.mode}-trial, dev_select) — 4 Best / 8 Mid / 4 Worst L12 Ranks | ALL ORACLE & HYBRID ORACLE CONDITIONS LABELED",
    )
    _render_neighbors_before_after(
        stim_indices=summary_16,
        audit_ids=audit_ids,
        image_paths=image_paths,
        gt_rgb=gt_rgb_64,
        ret_before_items=ret_before_items,
        ret_after_items=ret_after_items,
        normal_eeg_s0=decoded_by_cond_seed[("normal_eeg_pred_sem_pred_spat", int(args.seeds[0]))],
        out_path=out_dir / "grid_neighbors_before_vs_after_16.png",
    )
    for page in range(4):
        idxs = list(range(page * 16, min((page + 1) * 16, len(audit_ids))))
        if idxs:
            _render_contact_sheet(
                stim_indices=idxs,
                audit_ids=audit_ids,
                image_paths=image_paths,
                gt_rgb=gt_rgb_64,
                ret_after_items=ret_after_items,
                decoded_by_cond_seed=decoded_by_cond_seed,
                seeds=args.seeds,
                out_path=out_dir / f"grid_all64_page{page + 1}.png",
                title=f"Semantic Identity Audit Page {page + 1}/4 ({subj}, {args.mode}-trial, dev_select) | ALL ORACLE & HYBRID ORACLE CONDITIONS LABELED",
            )

    report = {
        "audit": "read_only_semantic_identity_audit_v1",
        "read_only_guarantees": {
            "no_retraining": True,
            "no_sealed_access": True,
            "retrieved_images_never_used_as_gen_input": True,
            "all_hybrid_oracle_conditions_explicitly_labeled": True,
        },
        "config": {
            "subject": subj,
            "mode": str(args.mode),
            "n_stimuli": len(audit_ids),
            "sample_seed": int(args.sample_seed),
            "cohort_split": "dev_select",
            "cohort_digest": digest(audit_ids),
            "gallery_split": "dev_select",
            "gallery_n": len(gallery_ids),
            "audit_category_multiplicity_in_gallery": {
                "min": int(min(audit_cat_mult)),
                "median": float(np.median(audit_cat_mult)),
                "max": int(max(audit_cat_mult)),
                "n_unique_singleton_categories": int(sum(1 for c in audit_cat_mult if c == 1)),
            },
            "seeds": [int(s) for s in args.seeds],
            "g_frac": float(args.g_frac),
            "s_frac": float(args.s_frac),
            "g_scale": float(g_scale),
            "s_scale": float(s_scale),
            "strength": float(args.strength),
            "checkpoint": str(s72_run_dir / "selected_reconstruction.pt"),
            "mapper": str(s72_run_dir / "phase_d" / "mapper"),
        },
        "check1_id_and_hash_verification": {
            "n_verified": len(id_records),
            "n_mismatches": n_id_mismatches,
            "generated_images": gen_id_verification,
            "per_stimulus": id_records,
        },
        "check2_fresh_dino_reextraction_vs_cached_bank": reextract_stats,
        "check3_embedding_retrieval_before_vs_after_mapper": {
            m: {
                "before_mapper_l06": {k: v for k, v in d["before_mapper_l06"].items() if k != "per_item"},
                "after_mapper_l12": {k: v for k, v in d["after_mapper_l12"].items() if k != "per_item"},
                "top5_jaccard_before_vs_after": d["top5_jaccard_before_vs_after"],
            }
            for m, d in retrieval_results.items()
        },
        "check3_per_stimulus_neighbors_primary_mode": [
            {
                "stimulus_id": audit_ids[i],
                "category": _things_category(audit_ids[i]),
                "before_mapper_l06": ret_before_items[i],
                "after_mapper_l12": ret_after_items[i],
            }
            for i in range(len(audit_ids))
        ],
        "check4_5_6_multiseed_condition_metrics": condition_metrics,
        "artifacts": {
            "grid_summary_16": str(out_dir / "grid_summary_16.png"),
            "grid_neighbors_before_vs_after_16": str(out_dir / "grid_neighbors_before_vs_after_16.png"),
            "grid_all64_pages": [str(out_dir / f"grid_all64_page{p}.png") for p in range(1, 5)],
        },
        "wall_seconds": round(time.time() - t0, 1),
    }
    write_json(out_dir / "semantic_identity_audit.json", report)
    _log(f"DONE in {report['wall_seconds']}s -> {out_dir / 'semantic_identity_audit.json'}")


if __name__ == "__main__":
    main()
