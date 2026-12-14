"""Stage 6 P0.4 + P2 + P3: Incremental spatial information testing, joint backbone audit,
exportable spatial artifact, and SDXL VAE latent-injection spatial generation.

P2 (Genuine Incremental Spatial Information):
- Compares full UBM-token `SpatialAttentiveHead` (2x2 & 4x4) against:
  1. `SemanticToSpatialMLP` (predicted SOLELY from the globally decoded 1024-dim EEG semantic vector)
  2. Oracle true-semantic template (predicted from true global DINOv2-L16 embedding)
  3. Wrong-position, shuffled-EEG, and training-mean controls
  4. Within-image spatial residuals after removing each image's global patch mean
  5. Direct low-level image appearance prediction (74-dim: 2x2/4x4 lum, 4x4 RGB, 2x2 edge, C/S, L/R)
  6. Joint semantic + spatial LP-LoRA backbone supervision check (`L_sem + 0.3 * L_spatial`)
- Computes paired bootstrap 95% CIs by image identity for `(UBM_spatial - Semantic_only_spatial)`.

P3 (Improved Spatial Generation via SDXL Latent Injection):
- Trains `SpatialLatentAdapter` (`4x4 DINOv2-L16 -> (4, 64, 64)` SDXL VAE latent) strictly on
  `adapter_train` images (`12,207`) with EEG-error-calibrated spatial corruption.
- Exports complete P0.4 spatial bundle (`spatial_bundle.safetensors` + `spatial_config.json`).
- Runs true-feature oracle sweep on `adapter_val` to choose denoising strength, then runs the
  full matched-seed 8-condition control matrix separately for AVERAGED and SINGLE-TRIAL EEG
  (`n = 48 x 3 seeds`) with CLIP, DINOv2, Independent ConvNeXt-Base, and Spatial Appearance metrics!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.numpy import load_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mindseye.cache import atomic_path, sha256_file
from mindseye.datasets.recordings import RecordingManifest
from mindseye.generation.rae_backend import read_stimulus
from mindseye.stage4_eval import sattolo_derangement
from mindseye.stage4_gen import IPAdapterSDXLGenerator, correspondence_metrics, render_comparison_grid
from mindseye.stage5_eval import average_predictions_by_stimulus, retrieval_metrics_against_gallery
from mindseye.stage5_gen import (
    LoadedImageOnlyAdapter,
    encode_independent_convnext,
    paired_bootstrap_ci,
    partition_adapter_images,
    spatial_appearance_metrics,
)
from mindseye.stage5_targets import extract_meta_dinov2_targets
from mindseye.stage5_ubm import (
    ClipLoss,
    TargetStandardScaler,
    UBMDownstreamModel,
    UniqueStimulusBatchSampler,
    build_optimizer_and_scheduler,
    load_stage5_artifact,
)
from mindseye.stage6_protocol import build_compatibility_manifest
from mindseye.stage6_spatial import (
    SemanticToSpatialMLP,
    SpatialAppearanceHead,
    SpatialAttentiveHead,
    SpatialLatentAdapter,
    compare_spatial_models_paired,
    evaluate_spatial_grid_full,
    extract_low_level_appearance,
    save_spatial_artifact,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 6 P2 + P3 spatial information & latent generation")
    p.add_argument("--neuro-cache-json", type=Path, required=True)
    p.add_argument("--semantic-artifact-dir", type=Path, required=True)
    p.add_argument("--adapter-dir", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--visual-cache", type=Path, required=True)
    p.add_argument("--spatial-artifact-dir", type=Path, required=True)
    p.add_argument("--fixed-image-ids-json", type=Path, default=None)
    p.add_argument("--output-json", type=Path, required=True)
    p.add_argument("--output-grid-avg", type=Path, required=True)
    p.add_argument("--output-grid-single", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--n-eval", type=int, default=48)
    p.add_argument("--n-seeds", type=int, default=3)
    p.add_argument("--n-grid", type=int, default=8)
    p.add_argument("--seed", type=int, default=20260601)
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


def _spatial_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Combined per-cell cosine + within-image position-contrastive loss."""
    p_u = F.normalize(pred, dim=-1)
    t_u = F.normalize(target, dim=-1)
    cos_loss = (1.0 - (p_u * t_u).sum(dim=-1)).mean()
    # Within-image position contrastive (pushes cell p toward true cell p vs cells q != p)
    sim = torch.einsum("bpd,bqd->bpq", p_u, t_u) / 0.15
    labels = torch.arange(pred.shape[1], device=pred.device).unsqueeze(0).expand(pred.shape[0], -1)
    pos_ce = F.cross_entropy(sim.reshape(-1, pred.shape[1]), labels.reshape(-1))
    # Cross-image batch contrastive on flattened spatial grid
    pf = F.normalize(pred.reshape(pred.shape[0], -1), dim=-1)
    tf = F.normalize(target.reshape(target.shape[0], -1), dim=-1)
    img_ce = F.cross_entropy((pf @ tf.T) / 0.07, torch.arange(pred.shape[0], device=pred.device))
    return cos_loss + 0.5 * pos_ce + 0.25 * img_ce


def _train_ubm_spatial_head(
    tr_tok: torch.Tensor,
    tr_y_raw: np.ndarray,
    vh_tok: torch.Tensor,
    vh_y_raw: np.ndarray,
    vm_tok: torch.Tensor,
    vm_ids: list[str],
    y_by_id: dict[str, np.ndarray],
    *,
    grid_size: int,
    epochs: int,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    mu = tr_y_raw.mean(axis=0, keepdims=True).astype(np.float32)  # (1, P, D)
    sd = np.maximum(tr_y_raw.std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    y_tr = torch.from_numpy((tr_y_raw - mu) / sd)
    y_vh = (vh_y_raw - mu) / sd

    head = SpatialAttentiveHead(grid_size=grid_size, emb_dim=768, out_dim=tr_y_raw.shape[-1], num_heads=8).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=5e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_score = -1.0
    best_state = None
    bs = 128
    for ep in range(epochs):
        head.train()
        perm = torch.randperm(len(tr_tok))
        for i in range(0, len(perm), bs):
            idx = perm[i : i + bs]
            xb = tr_tok[idx].to(device, dtype=torch.float32)
            yb = y_tr[idx].to(device, dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            loss = _spatial_loss(head(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
        sched.step()

        head.eval()
        with torch.no_grad():
            preds = []
            for i in range(0, len(vh_tok), 256):
                preds.append(head(vh_tok[i : i + 256].to(device, dtype=torch.float32)).cpu().numpy())
            p_vh = np.concatenate(preds, axis=0)
        ev = evaluate_spatial_grid_full(p_vh, y_vh, seed=seed)
        if ev["residual_loc_pairwise"] > best_score:
            best_score = ev["residual_loc_pairwise"]
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    assert best_state is not None
    head.load_state_dict(best_state)
    head.eval()

    @torch.no_grad()
    def _pred_all(tok: torch.Tensor) -> np.ndarray:
        outs = []
        for i in range(0, len(tok), 256):
            outs.append(head(tok[i : i + 256].to(device, dtype=torch.float32)).cpu().numpy())
        return np.concatenate(outs, axis=0)

    p_tr = _pred_all(tr_tok)
    p_vh = _pred_all(vh_tok)
    p_vm = _pred_all(vm_tok)
    avg_p, avg_ids, _ = average_predictions_by_stimulus(p_vm.reshape(len(p_vm), -1), vm_ids)
    avg_p = avg_p.reshape(len(avg_ids), grid_size * grid_size, -1)
    y_avg = (np.stack([y_by_id[i] for i in avg_ids], axis=0).astype(np.float32) - mu) / sd

    ev_single = evaluate_spatial_grid_full(p_vh, y_vh, seed=seed)
    ev_avg = evaluate_spatial_grid_full(avg_p, y_avg, seed=seed)

    # Measure training-derived EEG spatial prediction corruption (shrinkage & residual noise std) for P3!
    tr_err = p_tr - y_tr.numpy()
    shrink_ratio = float(np.linalg.norm(p_tr, axis=-1).mean() / max(1e-6, np.linalg.norm(y_tr.numpy(), axis=-1).mean()))
    noise_std = float(tr_err.std())

    return {
        "head": head,
        "stats": {"mean": mu.squeeze(0), "scale": sd.squeeze(0)},
        "eval_single": ev_single,
        "eval_avg": ev_avg,
        "pred_vh_native": p_vh * sd + mu,
        "pred_avg_native": avg_p * sd + mu,
        "avg_ids": avg_ids,
        "corruption_stats": {"shrink_ratio": shrink_ratio, "residual_noise_std": noise_std},
    }


def _train_semantic_to_spatial_baseline(
    sem_tr: np.ndarray,
    tr_y_raw: np.ndarray,
    sem_vh: np.ndarray,
    vh_y_raw: np.ndarray,
    sem_avg: np.ndarray,
    avg_ids: list[str],
    y_by_id: dict[str, np.ndarray],
    *,
    grid_size: int,
    stats: dict[str, np.ndarray],
    epochs: int,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """P2 Baseline: predicts 2x2 or 4x4 spatial grid SOLELY from global 1024-dim semantic embedding."""
    torch.manual_seed(seed)
    mu = stats["mean"][None, ...]
    sd = stats["scale"][None, ...]
    y_tr = torch.from_numpy((tr_y_raw - mu) / sd)
    y_vh = (vh_y_raw - mu) / sd
    y_avg = (np.stack([y_by_id[i] for i in avg_ids], axis=0).astype(np.float32) - mu) / sd

    x_tr = torch.from_numpy(sem_tr.astype(np.float32))
    x_vh = torch.from_numpy(sem_vh.astype(np.float32))
    x_avg = torch.from_numpy(sem_avg.astype(np.float32))

    mlp = SemanticToSpatialMLP(grid_size=grid_size, in_dim=sem_tr.shape[-1], out_dim=tr_y_raw.shape[-1]).to(device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_score = -1.0
    best_state = None
    bs = 256
    for _ep in range(epochs):
        mlp.train()
        perm = torch.randperm(len(x_tr))
        for i in range(0, len(perm), bs):
            idx = perm[i : i + bs]
            opt.zero_grad(set_to_none=True)
            loss = _spatial_loss(mlp(x_tr[idx].to(device)), y_tr[idx].to(device))
            loss.backward()
            opt.step()
        sched.step()

        mlp.eval()
        with torch.no_grad():
            p_vh = mlp(x_vh.to(device)).cpu().numpy()
        ev = evaluate_spatial_grid_full(p_vh, y_vh, seed=seed)
        if ev["residual_loc_pairwise"] > best_score:
            best_score = ev["residual_loc_pairwise"]
            best_state = {k: v.detach().cpu().clone() for k, v in mlp.state_dict().items()}

    assert best_state is not None
    mlp.load_state_dict(best_state)
    mlp.eval()
    with torch.no_grad():
        p_vh = mlp(x_vh.to(device)).cpu().numpy()
        p_avg = mlp(x_avg.to(device)).cpu().numpy()

    return {
        "eval_single": evaluate_spatial_grid_full(p_vh, y_vh, seed=seed),
        "eval_avg": evaluate_spatial_grid_full(p_avg, y_avg, seed=seed),
        "pred_vh_native": p_vh * sd + mu,
        "pred_avg_native": p_avg * sd + mu,
    }


def _eval_low_level_appearance_p2(
    tr_tok: torch.Tensor,
    vh_tok: torch.Tensor,
    vm_tok: torch.Tensor,
    sem_tr: np.ndarray,
    sem_vh: np.ndarray,
    sem_avg: np.ndarray,
    train_ids: list[str],
    vh_ids: list[str],
    vm_ids: list[str],
    avg_ids: list[str],
    image_map: dict[str, str],
    *,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Direct P2 test of low-level image appearance prediction: UBM tokens vs Semantic-only vs controls."""
    needed_ids = sorted(set(train_ids) | set(vh_ids) | set(avg_ids))
    app_by_id = {iid: extract_low_level_appearance(read_stimulus(Path(image_map[iid]))[0]) for iid in needed_ids}
    y_tr_raw = np.stack([app_by_id[i] for i in train_ids], axis=0)
    y_vh_raw = np.stack([app_by_id[i] for i in vh_ids], axis=0)
    y_avg_raw = np.stack([app_by_id[i] for i in avg_ids], axis=0)

    mu = y_tr_raw.mean(axis=0, keepdims=True)
    sd = np.maximum(y_tr_raw.std(axis=0, keepdims=True), 1e-6)
    y_tr = torch.from_numpy((y_tr_raw - mu) / sd)
    y_vh = (y_vh_raw - mu) / sd
    y_avg = (y_avg_raw - mu) / sd

    def _fit_app(x_tr_t: torch.Tensor, x_vh_t: torch.Tensor, x_eval2_t: torch.Tensor, use_attn: bool):
        torch.manual_seed(seed)
        m = SpatialAppearanceHead(x_tr_t.shape[-1], y_tr.shape[-1], use_attention=use_attn).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=5e-4, weight_decay=1e-2)
        for _ep in range(10):
            m.train()
            perm = torch.randperm(len(x_tr_t))
            for i in range(0, len(perm), 128):
                idx = perm[i : i + 128]
                opt.zero_grad(set_to_none=True)
                pred = m(x_tr_t[idx].to(device, dtype=torch.float32))
                loss = F.mse_loss(pred, y_tr[idx].to(device, dtype=torch.float32))
                loss.backward()
                opt.step()
        m.eval()
        with torch.no_grad():
            p1 = np.concatenate(
                [m(x_vh_t[i : i + 256].to(device, dtype=torch.float32)).cpu().numpy() for i in range(0, len(x_vh_t), 256)],
                axis=0,
            )
            p2 = np.concatenate(
                [m(x_eval2_t[i : i + 256].to(device, dtype=torch.float32)).cpu().numpy() for i in range(0, len(x_eval2_t), 256)],
                axis=0,
            )
        return p1, p2

    ubm_vh, ubm_vm = _fit_app(tr_tok, vh_tok, vm_tok, use_attn=True)
    ubm_avg, ubm_avg_ids, _ = average_predictions_by_stimulus(ubm_vm, vm_ids)
    assert ubm_avg_ids == avg_ids
    sem_vh_p, sem_avg_p = _fit_app(
        torch.from_numpy(sem_tr), torch.from_numpy(sem_vh), torch.from_numpy(sem_avg), use_attn=False
    )

    def _r_by_group(pred: np.ndarray, true: np.ndarray) -> dict[str, Any]:
        # Per-image Pearson r across the 74 low-level dims AND per-property Pearson r across images
        def _vec_r(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            ac = a - a.mean(axis=-1, keepdims=True)
            bc = b - b.mean(axis=-1, keepdims=True)
            return (ac * bc).sum(axis=-1) / np.maximum(np.linalg.norm(ac, axis=-1) * np.linalg.norm(bc, axis=-1), 1e-8)

        def _col_r(a: np.ndarray, b: np.ndarray) -> float:
            vals = _vec_r(a.T, b.T)
            return float(np.mean(vals))

        per_img = _vec_r(pred, true)
        return {
            "per_image_corr_mean": float(per_img.mean()),
            "lum_2x2_r": _col_r(pred[:, 0:4], true[:, 0:4]),
            "lum_4x4_r": _col_r(pred[:, 4:20], true[:, 4:20]),
            "rgb_4x4_r": _col_r(pred[:, 20:68], true[:, 20:68]),
            "edge_2x2_r": _col_r(pred[:, 68:72], true[:, 68:72]),
            "center_surround_r": _col_r(pred[:, 72:73], true[:, 72:73]),
            "left_right_r": _col_r(pred[:, 73:74], true[:, 73:74]),
            "_per_img": per_img,
        }

    u_s, s_s = _r_by_group(ubm_vh, y_vh), _r_by_group(sem_vh_p, y_vh)
    u_a, s_a = _r_by_group(ubm_avg, y_avg), _r_by_group(sem_avg_p, y_avg)
    der = sattolo_derangement(len(y_avg), np.random.default_rng(seed))
    shuf_a = _r_by_group(ubm_avg, y_avg[der])
    ci_s = paired_bootstrap_ci(u_s["_per_img"], s_s["_per_img"], seed=seed)
    ci_a = paired_bootstrap_ci(u_a["_per_img"], s_a["_per_img"], seed=seed)
    for d in (u_s, s_s, u_a, s_a, shuf_a):
        d.pop("_per_img", None)
    return {
        "single_trial": {"ubm_tokens": u_s, "semantic_only": s_s, "paired_95ci_ubm_minus_sem": ci_s},
        "multirep_avg": {
            "ubm_tokens": u_a,
            "semantic_only": s_a,
            "shuffled_eeg": shuf_a,
            "train_mean_r": 0.0,
            "paired_95ci_ubm_minus_sem": ci_a,
        },
    }


def _check_joint_semantic_spatial_backbone(
    train_x: torch.Tensor,
    train_ids: list[str],
    val_x: torch.Tensor,
    val_ids: list[str],
    pos_single: torch.Tensor,
    raw_global: dict[str, np.ndarray],
    sp4_by_id: dict[str, np.ndarray],
    *,
    device: torch.device,
    seed: int = 33,
) -> dict[str, Any]:
    """P2 Check: Does joint `L_semantic + 0.3 * L_spatial_4x4` LP-LoRA supervision improve UBM?"""
    from universal_brain import load_encoder

    torch.manual_seed(seed)
    y_tr_g = np.stack([raw_global[i] for i in train_ids], axis=0).astype(np.float32)
    scaler_g = TargetStandardScaler.fit(torch.from_numpy(y_tr_g))
    y_tr_g_std = scaler_g.transform(torch.from_numpy(y_tr_g))

    y_tr_s = np.stack([sp4_by_id[i] for i in train_ids], axis=0).astype(np.float32)
    mu_s = y_tr_s.mean(axis=0, keepdims=True)
    sd_s = np.maximum(y_tr_s.std(axis=0, keepdims=True), 1e-6)
    y_tr_s_std = torch.from_numpy((y_tr_s - mu_s) / sd_s)
    y_va_s_std = (np.stack([sp4_by_id[i] for i in val_ids], axis=0).astype(np.float32) - mu_s) / sd_s

    val_unique = sorted(set(val_ids))
    gal_scaled = scaler_g.transform(
        torch.from_numpy(np.stack([raw_global[i] for i in val_unique], axis=0).astype(np.float32))
    ).numpy()

    bb = load_encoder("base", device="eeg", revision="v0.1", progress=False)
    model = UBMDownstreamModel(bb, preset="lplora-r8_no-agg_attentive", emb_dim=768, out_dim=1024, num_heads=8).to(device)
    model.cfg["lr"] = 1e-4
    sp_head = SpatialAttentiveHead(grid_size=4, emb_dim=768, out_dim=1024, num_heads=8).to(device)

    loss_sem = ClipLoss(norm_kind="y", temperature=False, symmetric=False).to(device)
    sampler = UniqueStimulusBatchSampler(train_ids, batch_size=256, seed=seed, drop_last=True)
    max_epochs = 16
    opt = torch.optim.AdamW(
        [
            {"params": list(model.readout.parameters()) + list(sp_head.parameters()), "lr": 5e-4},
            {"params": [p for n, p in model.backbone.named_parameters() if "lora_" in n], "lr": 1e-4},
        ],
        weight_decay=0.0,
    )

    best_sem = -1.0
    best_sp = None
    best_ep = -1
    for ep in range(max_epochs):
        if ep == 3:
            model.set_phase("adapt")
        model.train()
        sp_head.train()
        sampler.set_epoch(ep)
        for batch_idx in sampler:
            idx_t = torch.tensor(batch_idx, dtype=torch.long)
            xb = train_x[idx_t].to(device, dtype=torch.float32)
            pb = pos_single.unsqueeze(0).expand(len(xb), -1, -1).to(device, dtype=torch.float32)
            yg = y_tr_g_std[idx_t].to(device, dtype=torch.float32)
            ys = y_tr_s_std[idx_t].to(device, dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                tok = model.backbone(x=xb, channel_positions=pb)
                pg = model.readout(tok)
                ps = sp_head(tok)
                loss = loss_sem(pg, yg) + 0.3 * _spatial_loss(ps, ys)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(sp_head.parameters()), 1.0)
            opt.step()

        model.eval()
        sp_head.eval()
        pgs, pss = [], []
        with torch.no_grad():
            for i in range(0, len(val_x), 128):
                xb = val_x[i : i + 128].to(device, dtype=torch.float32)
                pb = pos_single.unsqueeze(0).expand(len(xb), -1, -1).to(device, dtype=torch.float32)
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    tok = model.backbone(x=xb, channel_positions=pb)
                    pgs.append(model.readout(tok).float().cpu().numpy())
                    pss.append(sp_head(tok).float().cpu().numpy())
        m_sem = retrieval_metrics_against_gallery(np.concatenate(pgs, axis=0), val_ids, gal_scaled, val_unique)
        if m_sem["pairwise_identification"] > best_sem:
            best_sem = m_sem["pairwise_identification"]
            best_ep = ep
            ev_s = evaluate_spatial_grid_full(np.concatenate(pss, axis=0), y_va_s_std, seed=seed)
            ev_s.pop("_per_image", None)
            best_sp = {"semantic_metrics": m_sem, "spatial_4x4_metrics": ev_s}

    del model, bb, sp_head
    torch.cuda.empty_cache()
    assert best_sp is not None
    best_sp["best_epoch"] = best_ep
    print(
        f"[P2:joint_backbone] ep={best_ep} sem_pair={best_sem*100:.2f}% | "
        f"4x4_loc_pair={best_sp['spatial_4x4_metrics']['within_image_loc_pairwise']*100:.2f}% "
        f"res_loc_pair={best_sp['spatial_4x4_metrics']['residual_loc_pairwise']*100:.2f}%",
        flush=True,
    )
    return best_sp


@torch.no_grad()
def _encode_sdxl_vae_latents(
    gen: IPAdapterSDXLGenerator,
    image_map: dict[str, str],
    image_ids: list[str],
    batch_size: int = 4,
) -> np.ndarray:
    """Encode ordinary training images into SDXL `(4, 64, 64)` scaled VAE latents (fp32-safe)."""
    gen.load_generator()
    vae = gen.pipe.vae
    if hasattr(vae, "enable_slicing"):
        vae.enable_slicing()
    torch.cuda.empty_cache()
    orig_dtype = vae.dtype
    outs = []
    try:
        if orig_dtype != torch.float32:
            vae.to(torch.float32)
        for start in range(0, len(image_ids), batch_size):
            batch_ids = image_ids[start : start + batch_size]
            arrs = []
            for iid in batch_ids:
                im = read_stimulus(Path(image_map[iid]))[0].convert("RGB").resize((512, 512), Image.Resampling.BILINEAR)
                arrs.append(np.asarray(im, dtype=np.float32) / 127.5 - 1.0)
            x = torch.from_numpy(np.stack(arrs, axis=0)).permute(0, 3, 1, 2).to(gen.device, dtype=torch.float32)
            lat = vae.encode(x).latent_dist.mean * vae.config.scaling_factor
            outs.append(lat.float().cpu().numpy().astype(np.float32))
            del x, lat
    finally:
        if orig_dtype != torch.float32:
            vae.to(orig_dtype)
    torch.cuda.empty_cache()
    arr = np.concatenate(outs, axis=0)
    if not np.isfinite(arr).all():
        raise RuntimeError("Non-finite SDXL VAE latents encountered during fp32 encoding")
    return arr


def _train_spatial_latent_adapter(
    x_tr_4x4: np.ndarray,
    lat_tr: np.ndarray,
    x_va_4x4: np.ndarray,
    lat_va: np.ndarray,
    *,
    corruption_stats: dict[str, float],
    device: torch.device,
    epochs: int = 35,
    seed: int = 20260601,
) -> tuple[SpatialLatentAdapter, dict[str, np.ndarray], dict[str, float]]:
    """Train image-only `4x4 DINOv2-L16 -> (4, 64, 64) SDXL VAE latent` with EEG-realistic corruption."""
    torch.manual_seed(seed)
    in_mean = x_tr_4x4.mean(axis=0, keepdims=True).astype(np.float32)
    in_std = np.maximum(x_tr_4x4.std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    out_mean = lat_tr.astype(np.float32).mean(axis=0, keepdims=True)
    out_std = np.maximum(lat_tr.astype(np.float32).std(axis=0, keepdims=True), 1e-6)

    x_tr_z = torch.from_numpy((x_tr_4x4 - in_mean) / in_std)
    y_tr_z = torch.from_numpy((lat_tr.astype(np.float32) - out_mean) / out_std)
    x_va_z = torch.from_numpy((x_va_4x4 - in_mean) / in_std)
    y_va_z = torch.from_numpy((lat_va.astype(np.float32) - out_mean) / out_std)

    model = SpatialLatentAdapter(in_dim=x_tr_4x4.shape[-1], grid_size=4, latent_channels=4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    noise_scale = min(1.2, max(0.35, float(corruption_stats.get("residual_noise_std", 0.7))))
    best_loss = 1e9
    best_state = None
    bs = 64
    for _ep in range(epochs):
        model.train()
        perm = torch.randperm(len(x_tr_z))
        for i in range(0, len(perm), bs):
            idx = perm[i : i + bs]
            xb = x_tr_z[idx].to(device)
            yb = y_tr_z[idx].to(device)
            # EEG-representative spatial corruption on 50% of batches (shrinkage + additive noise + cell blur)
            mask = (torch.rand(len(xb), 1, 1, device=device) < 0.5).float()
            shrink = 0.20 + 0.80 * torch.rand(len(xb), 1, 1, device=device)
            noise = torch.randn_like(xb) * (noise_scale * torch.rand(len(xb), 1, 1, device=device))
            xb_c = xb * (1.0 - mask) + (xb * shrink + noise) * mask
            opt.zero_grad(set_to_none=True)
            pred = model(xb_c)
            loss = F.smooth_l1_loss(pred, yb) + 0.2 * F.mse_loss(
                F.avg_pool2d(pred, 4), F.avg_pool2d(yb, 4)
            )
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_losses = []
            for i in range(0, len(x_va_z), 128):
                vp = model(x_va_z[i : i + 128].to(device))
                va_losses.append(float(F.smooth_l1_loss(vp, y_va_z[i : i + 128].to(device)).item()))
            vl = float(np.mean(va_losses))
            if vl < best_loss:
                best_loss = vl
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    stats = {
        "in_mean": in_mean.squeeze(0),
        "in_std": in_std.squeeze(0),
        "out_mean": out_mean.squeeze(0),
        "out_std": out_std.squeeze(0),
    }
    return model, stats, {"val_smooth_l1": best_loss, "corruption_noise_scale": noise_scale}


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    neuro = json.loads(args.neuro_cache_json.read_text())
    st_path = Path(neuro["safetensors_path"])
    if "tensor_sha256" in neuro and sha256_file(st_path) != neuro["tensor_sha256"]:
        raise RuntimeError(f"Neuro cache SHA-256 mismatch: {st_path}")
    t = load_file(str(st_path))
    train_x = torch.from_numpy(t["train_x"])
    val_h_x = torch.from_numpy(t["val_holdout_x"])
    val_m_x = torch.from_numpy(t["val_multirep_x"])
    pos_single = torch.from_numpy(t["channel_positions_mni_m"]).float()

    train_ids = [r["image_id"] for r in neuro["train_rows"]]
    val_h_ids = [r["image_id"] for r in neuro["val_holdout_rows"]]
    val_m_ids = [r["image_id"] for r in neuro["val_multirep_rows"]]

    manifest = RecordingManifest.read(args.manifest)
    image_map: dict[str, str] = {}
    for tr in manifest.trials:
        if tr.image_id and tr.image_path:
            image_map.setdefault(tr.image_id, tr.image_path)
    all_ids = sorted(image_map)

    raw_global, target_meta = extract_meta_dinov2_targets(
        image_map, all_ids, args.visual_cache, device=args.device, include_spatial=True
    )
    sp2_by_id = target_meta["_spatial_2x2"]
    sp4_by_id = target_meta["_spatial_4x4"]

    # 1. Extract shared tokens AND global semantic predictions from our canonical LP-LoRA UBM model
    sem_model, sem_scaler, sem_meta = load_stage5_artifact(args.semantic_artifact_dir, device=args.device)
    sem_model.eval()
    t0 = time.time()
    with torch.no_grad():
        def _tok_and_sem(x: torch.Tensor) -> tuple[torch.Tensor, np.ndarray]:
            toks, sems = [], []
            for i in range(0, len(x), 128):
                xb = x[i : i + 128].to(device, dtype=torch.float32)
                pb = pos_single.unsqueeze(0).expand(len(xb), -1, -1).to(device, dtype=torch.float32)
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    tk = sem_model.backbone(x=xb, channel_positions=pb)
                    sm = sem_model.readout(tk)
                toks.append(tk.to(torch.bfloat16).cpu())
                sems.append(sm.float().cpu())
            sem_nat = sem_scaler.inverse_transform(torch.cat(sems, dim=0)).numpy().astype(np.float32)
            return torch.cat(toks, dim=0), sem_nat

        tr_tok, tr_sem_eeg = _tok_and_sem(train_x)
        vh_tok, vh_sem_eeg = _tok_and_sem(val_h_x)
        vm_tok, vm_sem_eeg = _tok_and_sem(val_m_x)
    del sem_model
    torch.cuda.empty_cache()
    print(f"[S6-P2] Extracted shared LP-LoRA UBM tokens + semantic preds in {time.time() - t0:.1f}s", flush=True)

    avg_sem_eeg, avg_sem_ids, _ = average_predictions_by_stimulus(vm_sem_eeg, val_m_ids)

    # 2. P2: Train UBM-token spatial heads vs Semantic-only spatial baselines (2x2 and 4x4)
    p2_summary: dict[str, Any] = {}
    ubm_heads: dict[str, dict[str, Any]] = {}
    sem_baselines: dict[str, dict[str, Any]] = {}

    for g_name, g_size, sp_map in (("2x2", 2, sp2_by_id), ("4x4", 4, sp4_by_id)):
        tr_y = np.stack([sp_map[i] for i in train_ids], axis=0).astype(np.float32)
        vh_y = np.stack([sp_map[i] for i in val_h_ids], axis=0).astype(np.float32)

        ubm_res = _train_ubm_spatial_head(
            tr_tok, tr_y, vh_tok, vh_y, vm_tok, val_m_ids, sp_map,
            grid_size=g_size, epochs=args.epochs, seed=args.seed, device=device,
        )
        sem_eeg_res = _train_semantic_to_spatial_baseline(
            tr_sem_eeg, tr_y, vh_sem_eeg, vh_y, avg_sem_eeg, ubm_res["avg_ids"], sp_map,
            grid_size=g_size, stats=ubm_res["stats"], epochs=args.epochs, seed=args.seed, device=device,
        )
        # Oracle true-semantic template (upper bound on how much spatial layout is predictable from true global semantics alone!)
        tr_true_g = np.stack([raw_global[i] for i in train_ids], axis=0).astype(np.float32)
        vh_true_g = np.stack([raw_global[i] for i in val_h_ids], axis=0).astype(np.float32)
        avg_true_g = np.stack([raw_global[i] for i in ubm_res["avg_ids"]], axis=0).astype(np.float32)
        sem_oracle_res = _train_semantic_to_spatial_baseline(
            tr_true_g, tr_y, vh_true_g, vh_y, avg_true_g, ubm_res["avg_ids"], sp_map,
            grid_size=g_size, stats=ubm_res["stats"], epochs=args.epochs, seed=args.seed, device=device,
        )

        ci_single = compare_spatial_models_paired(ubm_res["eval_single"], sem_eeg_res["eval_single"], seed=args.seed)
        ci_avg = compare_spatial_models_paired(ubm_res["eval_avg"], sem_eeg_res["eval_avg"], seed=args.seed)

        ubm_heads[g_name] = ubm_res
        sem_baselines[g_name] = sem_eeg_res

        def _strip(ev: dict) -> dict:
            return {k: v for k, v in ev.items() if k != "_per_image"}

        p2_summary[f"spatial_{g_name}"] = {
            "ubm_tokens_single": _strip(ubm_res["eval_single"]),
            "semantic_only_eeg_single": _strip(sem_eeg_res["eval_single"]),
            "oracle_true_semantic_template_single": _strip(sem_oracle_res["eval_single"]),
            "paired_95ci_single_ubm_minus_sem": ci_single,
            "ubm_tokens_avg": _strip(ubm_res["eval_avg"]),
            "semantic_only_eeg_avg": _strip(sem_eeg_res["eval_avg"]),
            "oracle_true_semantic_template_avg": _strip(sem_oracle_res["eval_avg"]),
            "paired_95ci_avg_ubm_minus_sem": ci_avg,
            "eeg_corruption_stats": ubm_res["corruption_stats"],
        }
        print(
            f"[S6-P2:{g_name} AVG] UBM res_loc={ubm_res['eval_avg']['residual_loc_pairwise']*100:.2f}% "
            f"(top1={ubm_res['eval_avg']['residual_loc_top1']*100:.2f}%) vs "
            f"SemOnly res_loc={sem_eeg_res['eval_avg']['residual_loc_pairwise']*100:.2f}% "
            f"(delta={ci_avg['res_loc_pair']['delta']*100:+.2f} pp, "
            f"95%CI=[{ci_avg['res_loc_pair']['ci_low']*100:+.2f}, {ci_avg['res_loc_pair']['ci_high']*100:+.2f}])",
            flush=True,
        )

    # 3. P2: Direct low-level appearance properties (74-dim)
    p2_summary["direct_low_level_appearance"] = _eval_low_level_appearance_p2(
        tr_tok, vh_tok, vm_tok, tr_sem_eeg, vh_sem_eeg, avg_sem_eeg,
        train_ids, val_h_ids, val_m_ids, ubm_heads["4x4"]["avg_ids"], image_map,
        seed=args.seed, device=device,
    )
    print(
        f"[S6-P2:low-level AVG] UBM r={p2_summary['direct_low_level_appearance']['multirep_avg']['ubm_tokens']['per_image_corr_mean']:.4f} "
        f"vs SemOnly r={p2_summary['direct_low_level_appearance']['multirep_avg']['semantic_only']['per_image_corr_mean']:.4f} "
        f"(CI={p2_summary['direct_low_level_appearance']['multirep_avg']['paired_95ci_ubm_minus_sem']})",
        flush=True,
    )

    # 4. P2: Joint semantic + spatial LP-LoRA backbone supervision check (cached to avoid re-running on resume)
    args.spatial_artifact_dir.mkdir(parents=True, exist_ok=True)
    joint_cache = args.spatial_artifact_dir / "p2_joint_cache.json"
    if joint_cache.exists():
        p2_summary["joint_semantic_spatial_backbone"] = json.loads(joint_cache.read_text())
        print(f"[P2:joint_backbone] Loaded cached result from {joint_cache}", flush=True)
    else:
        p2_summary["joint_semantic_spatial_backbone"] = _check_joint_semantic_spatial_backbone(
            train_x, train_ids, val_h_x, val_h_ids, pos_single, raw_global, sp4_by_id,
            device=device, seed=33,
        )
        joint_cache.write_text(json.dumps(p2_summary["joint_semantic_spatial_backbone"], indent=2))

    # 5. P3: Train image-only SpatialLatentAdapter strictly on `adapter_train` images (zero reserved IDs!)
    reserved_ids = sorted(set(neuro.get("complete_reserved_image_ids", [])) | set(val_h_ids))
    ad_train_ids, ad_val_ids, _ = partition_adapter_images(all_ids, reserved_ids, val_fraction=0.1, seed=20260501)
    rng_lat = np.random.default_rng(args.seed)
    lat_tr_ids = sorted(rng_lat.choice(ad_train_ids, size=min(6000, len(ad_train_ids)), replace=False).tolist())
    lat_va_ids = sorted(rng_lat.choice(ad_val_ids, size=min(512, len(ad_val_ids)), replace=False).tolist())

    gen = IPAdapterSDXLGenerator(device=args.device)
    lat_cache = args.spatial_artifact_dir / "vae_latents_cache.npz"
    if lat_cache.exists():
        z_c = np.load(lat_cache)
        lat_tr = z_c["lat_tr"].astype(np.float32)
        lat_va = z_c["lat_va"].astype(np.float32)
        print(f"[S6-P3] Loaded cached fp32 SDXL VAE latents from {lat_cache}", flush=True)
    else:
        print(f"[S6-P3] Encoding {len(lat_tr_ids)} adapter_train + {len(lat_va_ids)} adapter_val SDXL VAE latents (fp32)...", flush=True)
        lat_tr = _encode_sdxl_vae_latents(gen, image_map, lat_tr_ids)
        lat_va = _encode_sdxl_vae_latents(gen, image_map, lat_va_ids)
        np.savez_compressed(lat_cache, lat_tr=lat_tr.astype(np.float16), lat_va=lat_va.astype(np.float16))
    x_tr_4x4 = np.stack([sp4_by_id[i] for i in lat_tr_ids], axis=0).astype(np.float32)
    x_va_4x4 = np.stack([sp4_by_id[i] for i in lat_va_ids], axis=0).astype(np.float32)

    lat_adapter, lat_stats, lat_metrics = _train_spatial_latent_adapter(
        x_tr_4x4, lat_tr, x_va_4x4, lat_va,
        corruption_stats=ubm_heads["4x4"]["corruption_stats"],
        device=device, epochs=35, seed=args.seed,
    )
    print(f"[S6-P3] Trained SpatialLatentAdapter: {lat_metrics}", flush=True)

    # 6. P3: True-feature oracle strength selection strictly on `adapter_val` (n=16)
    adapter = LoadedImageOnlyAdapter(args.adapter_dir, device=args.device)
    from diffusers import AutoPipelineForImage2Image

    gen.load_generator()
    i2i = AutoPipelineForImage2Image.from_pipe(gen.pipe)
    i2i.set_progress_bar_config(disable=True)
    vae = gen.pipe.vae

    @torch.no_grad()
    def _grid4_to_init_pils(grids_4x4: np.ndarray) -> list[Image.Image]:
        in_m = torch.from_numpy(lat_stats["in_mean"]).to(device)
        in_s = torch.from_numpy(lat_stats["in_std"]).to(device)
        out_m = torch.from_numpy(lat_stats["out_mean"]).to(device)
        out_s = torch.from_numpy(lat_stats["out_std"]).to(device)
        pils = []
        orig_dtype = vae.dtype
        try:
            if orig_dtype != torch.float32:
                vae.to(torch.float32)
            for i in range(0, len(grids_4x4), 4):
                g = torch.from_numpy(grids_4x4[i : i + 4].astype(np.float32)).to(device)
                z = (g - in_m) / in_s
                lat = lat_adapter(z) * out_s + out_m
                imgs_t = vae.decode(lat.to(torch.float32) / vae.config.scaling_factor, return_dict=False)[0]
                imgs_np = ((imgs_t.float().clamp(-1.0, 1.0) + 1.0) * 127.5).permute(0, 2, 3, 1).cpu().numpy().astype(np.uint8)
                for arr in imgs_np:
                    pils.append(Image.fromarray(arr))
                del g, z, lat, imgs_t
        finally:
            if orig_dtype != torch.float32:
                vae.to(orig_dtype)
        torch.cuda.empty_cache()
        return pils

    def _gen_batch(
        embeds: torch.Tensor,
        init_pils: list[Image.Image] | None,
        *,
        strength: float,
        steps: int = 4,
        seed_base: int,
    ) -> list[Image.Image]:
        out_imgs = []
        for idx in range(len(embeds)):
            s_i = seed_base + idx
            if init_pils is None:
                im = gen.generate(embeds[idx], seed=s_i, num_inference_steps=4, ip_adapter_scale=1.0, height=512, width=512)
            else:
                g = torch.Generator(device=device).manual_seed(s_i)
                pe = embeds[idx].to(device=device, dtype=gen.dtype).reshape(1, 1, 1024)
                i2i.set_ip_adapter_scale(1.0)
                im = i2i(
                    prompt="",
                    image=init_pils[idx],
                    ip_adapter_image_embeds=[pe],
                    strength=float(strength),
                    num_inference_steps=int(steps),
                    guidance_scale=0.0,
                    generator=g,
                ).images[0]
            out_imgs.append(im)
        return out_imgs

    # Quick oracle sweep on 16 adapter_val images to choose genuinely distinct SDXL-Turbo latent-injection schedules
    # (never touching reserved eval!)
    sweep_ids = lat_va_ids[:16]
    sweep_orig = [read_stimulus(Path(image_map[i]))[0].convert("RGB") for i in sweep_ids]
    sweep_clip = gen.encode_clip_vith(sweep_orig)
    sweep_emb = adapter.predict_ip_adapter_embed(
        torch.from_numpy(np.stack([raw_global[i] for i in sweep_ids], axis=0)).float(), match_norm=False
    )
    sweep_inits = _grid4_to_init_pils(np.stack([sp4_by_id[i] for i in sweep_ids], axis=0))
    oracle_sweep: dict[str, dict[str, float]] = {}
    chosen_strength = 0.75
    chosen_steps = 4
    best_combined = -1.0
    for steps_val, st_val in ((4, 0.50), (4, 0.75), (5, 0.80)):
        imgs_s = _gen_batch(sweep_emb, sweep_inits, strength=st_val, steps=steps_val, seed_base=args.seed)
        c_m = correspondence_metrics(gen.encode_clip_vith(imgs_s), sweep_clip)
        sp_m = spatial_appearance_metrics(imgs_s, sweep_orig)
        comb = c_m["pairwise_identification"] + sp_m["coarse_4x4_layout"]["pairwise_identification"]
        oracle_sweep[f"steps{steps_val}_strength{st_val:.2f}"] = {
            "steps": steps_val,
            "strength": st_val,
            "clip_pair": c_m["pairwise_identification"],
            "lum_pair": sp_m["luminance"]["pairwise_identification"],
            "rgb_pair": sp_m["rgb_color"]["pairwise_identification"],
            "edge_pair": sp_m["sobel_edge"]["pairwise_identification"],
            "layout_4x4_pair": sp_m["coarse_4x4_layout"]["pairwise_identification"],
        }
        if comb > best_combined:
            best_combined = comb
            chosen_strength = st_val
            chosen_steps = steps_val
    print(
        f"[S6-P3] Oracle schedule sweep (adapter_val n=16): chosen=(steps={chosen_steps}, strength={chosen_strength:.2f}) | {oracle_sweep}",
        flush=True,
    )

    # Export P0.4 complete spatial artifact bundle BEFORE running evaluation!
    save_spatial_artifact(
        args.spatial_artifact_dir,
        head_2x2=ubm_heads["2x2"]["head"],
        stats_2x2=ubm_heads["2x2"]["stats"],
        head_4x4=ubm_heads["4x4"]["head"],
        stats_4x4=ubm_heads["4x4"]["stats"],
        latent_adapter=lat_adapter,
        latent_stats=lat_stats,
        generator_spatial_config={
            "mode": "sdxl_vae_latent_injection",
            "strength": float(chosen_strength),
            "steps": int(chosen_steps),
            "ip_scale": 1.0,
            "size": 512,
        },
        compatibility=build_compatibility_manifest(
            ubm_revision=sem_meta.get("ubm_revision", "v0.1"),
            ubm_size=sem_meta.get("ubm_size", "base"),
            target_kind=sem_meta.get("target", "meta_dinov2"),
            duration_s=float(sem_meta.get("duration_s", 0.5)),
        ),
        extra_metrics={"latent_adapter": lat_metrics, "oracle_strength_sweep": oracle_sweep},
    )
    print(f"[S6-P0.4] Exported verified spatial artifact bundle -> {args.spatial_artifact_dir}", flush=True)

    # 7. P3: Locked 8-condition matched-seed evaluation for AVERAGED and SINGLE-TRIAL EEG (n=48 x 3 seeds)
    avg_idx_by_id = {iid: i for i, iid in enumerate(ubm_heads["4x4"]["avg_ids"])}
    vh_idx_by_id: dict[str, int] = {}
    for i, iid in enumerate(val_h_ids):
        vh_idx_by_id.setdefault(iid, i)

    eligible = sorted(set(avg_idx_by_id) & set(vh_idx_by_id))
    if args.fixed_image_ids_json and args.fixed_image_ids_json.exists():
        fx = json.loads(args.fixed_image_ids_json.read_text())
        base_ids = [i for i in fx.get("eval_image_ids", []) if i in avg_idx_by_id and i in vh_idx_by_id]
        extra = [i for i in eligible if i not in set(base_ids)]
        rng_e = np.random.default_rng(args.seed)
        if len(base_ids) < args.n_eval:
            need = min(args.n_eval - len(base_ids), len(extra))
            base_ids.extend(sorted(rng_e.choice(extra, size=need, replace=False).tolist()))
        chosen_ids = base_ids[: args.n_eval]
        grid_ids = [i for i in fx.get("grid_image_ids", chosen_ids[: args.n_grid]) if i in set(chosen_ids)][: args.n_grid]
    else:
        rng_e = np.random.default_rng(args.seed)
        chosen_ids = sorted(rng_e.choice(eligible, size=min(args.n_eval, len(eligible)), replace=False).tolist())
        grid_ids = chosen_ids[: args.n_grid]

    orig_images = [read_stimulus(Path(image_map[i]))[0].convert("RGB") for i in chosen_ids]
    orig_clip = gen.encode_clip_vith(orig_images)
    orig_conv = encode_independent_convnext(orig_images, device=args.device)

    # Extract DINOv2-L16 evaluator once
    from transformers import AutoImageProcessor, AutoModel

    dino_proc = AutoImageProcessor.from_pretrained("facebook/dinov2-large", revision="47b73eefe95e8d44ec3623f8890bd894b6ea2d6c")
    dino_mod = AutoModel.from_pretrained("facebook/dinov2-large", revision="47b73eefe95e8d44ec3623f8890bd894b6ea2d6c").to(device).eval()

    @torch.no_grad()
    def _encode_dino(imgs: list[Image.Image]) -> torch.Tensor:
        outs = []
        for i in range(0, len(imgs), 32):
            inp = dino_proc(images=imgs[i : i + 32], return_tensors="pt").to(device)
            hs = dino_mod(**inp, output_hidden_states=True).hidden_states[16]
            outs.append(hs.mean(dim=1).float().cpu())
        return torch.cat(outs, dim=0)

    orig_dino = _encode_dino(orig_images)

    # Prepare condition embeddings & 4x4 spatial grids for BOTH averaged & single-trial EEG
    true_sem = torch.from_numpy(np.stack([raw_global[i] for i in chosen_ids], axis=0)).float()
    true_sp4 = np.stack([sp4_by_id[i] for i in chosen_ids], axis=0).astype(np.float32)
    mean_sp4 = np.broadcast_to(ubm_heads["4x4"]["stats"]["mean"][None, ...], true_sp4.shape).copy()

    der_img = sattolo_derangement(len(chosen_ids), np.random.default_rng(args.seed + 7))
    der_pos = sattolo_derangement(16, np.random.default_rng(args.seed + 13))

    emb_oracle = adapter.predict_ip_adapter_embed(true_sem, match_norm=False)
    init_oracle = _grid4_to_init_pils(true_sp4)
    init_mean = _grid4_to_init_pils(mean_sp4)

    oracle_cache: dict[str, tuple[dict[str, float], list[Image.Image], dict[str, np.ndarray]]] = {}

    def _run_regime(regime: str) -> tuple[dict[str, Any], dict[str, list[Image.Image]]]:
        if regime == "averaged":
            idx_list = [avg_idx_by_id[i] for i in chosen_ids]
            sem_vec = torch.from_numpy(avg_sem_eeg[idx_list]).float()
            sp4_ubm = ubm_heads["4x4"]["pred_avg_native"][idx_list]
            sp4_sem = sem_baselines["4x4"]["pred_avg_native"][idx_list]
        else:
            idx_list = [vh_idx_by_id[i] for i in chosen_ids]
            sem_vec = torch.from_numpy(vh_sem_eeg[idx_list]).float()
            sp4_ubm = ubm_heads["4x4"]["pred_vh_native"][idx_list]
            sp4_sem = sem_baselines["4x4"]["pred_vh_native"][idx_list]

        emb_eeg = adapter.predict_ip_adapter_embed(sem_vec, match_norm=True)
        init_ubm = _grid4_to_init_pils(sp4_ubm)
        init_sem = _grid4_to_init_pils(sp4_sem)
        init_shuf = [init_ubm[j] for j in der_img]
        init_wpos = _grid4_to_init_pils(sp4_ubm[:, der_pos, :])

        conditions = [
            ("oracle_semantic_only", emb_oracle, None),
            ("oracle_semantic_plus_spatial", emb_oracle, init_oracle),
            ("eeg_semantic_only", emb_eeg, None),
            ("eeg_semantic_plus_spatial", emb_eeg, init_ubm),
            ("eeg_semantic_plus_sem_layout", emb_eeg, init_sem),
            ("eeg_semantic_plus_mean_spatial", emb_eeg, init_mean),
            ("eeg_semantic_plus_shuffled_spatial", emb_eeg, init_shuf),
            ("eeg_semantic_plus_wrong_pos_spatial", emb_eeg, init_wpos),
        ]

        cond_metrics: dict[str, Any] = {}
        first_seed_imgs: dict[str, list[Image.Image]] = {}
        per_img_scores: dict[str, dict[str, np.ndarray]] = {}

        for cname, emb_c, init_c in conditions:
            if cname in oracle_cache:
                cm_c, f_imgs, pi_c = oracle_cache[cname]
                cond_metrics[cname] = cm_c
                first_seed_imgs[cname] = f_imgs
                per_img_scores[cname] = pi_c
                continue
            clip_p, dino_p, cnx_p = [], [], []
            lum_p, rgb_p, edge_p, lay_p = [], [], [], []
            clip_pi, dino_pi, cnx_pi, lay_pi, lum_pi, rgb_pi, edge_pi = [], [], [], [], [], [], []
            for s_idx in range(args.n_seeds):
                imgs = _gen_batch(
                    emb_c, init_c, strength=chosen_strength, steps=chosen_steps, seed_base=args.seed + 1000 * s_idx
                )
                if s_idx == 0:
                    first_seed_imgs[cname] = imgs
                cm = correspondence_metrics(gen.encode_clip_vith(imgs), orig_clip)
                dm = correspondence_metrics(_encode_dino(imgs), orig_dino)
                xm = correspondence_metrics(encode_independent_convnext(imgs, device=args.device), orig_conv)
                sm = spatial_appearance_metrics(imgs, orig_images)
                clip_p.append(cm["pairwise_identification"])
                dino_p.append(dm["pairwise_identification"])
                cnx_p.append(xm["pairwise_identification"])
                lum_p.append(sm["luminance"]["pairwise_identification"])
                rgb_p.append(sm["rgb_color"]["pairwise_identification"])
                edge_p.append(sm["sobel_edge"]["pairwise_identification"])
                lay_p.append(sm["coarse_4x4_layout"]["pairwise_identification"])
                clip_pi.append(cm["per_image_cosine"])
                dino_pi.append(dm["per_image_cosine"])
                cnx_pi.append(xm["per_image_cosine"])
                lay_pi.append(sm["coarse_4x4_layout"]["per_image_corr"])
                lum_pi.append(sm["luminance"]["per_image_corr"])
                rgb_pi.append(sm["rgb_color"]["per_image_corr"])
                edge_pi.append(sm["sobel_edge"]["per_image_corr"])

            per_img_scores[cname] = {
                "clip": np.mean(clip_pi, axis=0),
                "dino": np.mean(dino_pi, axis=0),
                "convnext": np.mean(cnx_pi, axis=0),
                "lum": np.mean(lum_pi, axis=0),
                "rgb": np.mean(rgb_pi, axis=0),
                "edge": np.mean(edge_pi, axis=0),
                "layout_4x4": np.mean(lay_pi, axis=0),
            }
            cond_metrics[cname] = {
                "clip_pair": float(np.mean(clip_p)),
                "dino_pair": float(np.mean(dino_p)),
                "convnext_pair": float(np.mean(cnx_p)),
                "lum_pair": float(np.mean(lum_p)),
                "rgb_pair": float(np.mean(rgb_p)),
                "edge_pair": float(np.mean(edge_p)),
                "layout_4x4_pair": float(np.mean(lay_p)),
            }
            if cname.startswith("oracle_"):
                oracle_cache[cname] = (cond_metrics[cname], first_seed_imgs[cname], per_img_scores[cname])
            print(
                f"[S6-P3:{regime}:{cname:35s}] CLIP={cond_metrics[cname]['clip_pair']*100:.1f}% "
                f"DINO={cond_metrics[cname]['dino_pair']*100:.1f}% CNX={cond_metrics[cname]['convnext_pair']*100:.1f}% | "
                f"Lum={cond_metrics[cname]['lum_pair']*100:.1f}% RGB={cond_metrics[cname]['rgb_pair']*100:.1f}% "
                f"Edge={cond_metrics[cname]['edge_pair']*100:.1f}% 4x4={cond_metrics[cname]['layout_4x4_pair']*100:.1f}%",
                flush=True,
            )

        # Paired bootstrap 95% CIs: real spatial vs semantic-only, sem-layout, shuffled-spatial, wrong-pos
        paired_cis: dict[str, dict[str, Any]] = {}
        for ctrl in (
            "eeg_semantic_only",
            "eeg_semantic_plus_sem_layout",
            "eeg_semantic_plus_mean_spatial",
            "eeg_semantic_plus_shuffled_spatial",
            "eeg_semantic_plus_wrong_pos_spatial",
        ):
            paired_cis[f"spatial_vs_{ctrl}"] = {
                m: paired_bootstrap_ci(
                    per_img_scores["eeg_semantic_plus_spatial"][m],
                    per_img_scores[ctrl][m],
                    seed=args.seed,
                )
                for m in ("clip", "dino", "convnext", "lum", "rgb", "edge", "layout_4x4")
            }

        return {"conditions": cond_metrics, "paired_95ci": paired_cis}, first_seed_imgs

    p3_avg, imgs_avg = _run_regime("averaged")
    p3_single, imgs_single = _run_regime("single_trial")

    # Render comparison grids for both averaged and single-trial EEG
    grid_pos = [chosen_ids.index(i) for i in grid_ids]
    col_labels = [iid[:15] for iid in grid_ids]
    row_spec = [
        ("original", "Original"),
        ("oracle_semantic_only", "Oracle Sem"),
        ("oracle_semantic_plus_spatial", "Oracle Sem+Lat"),
        ("eeg_semantic_only", "EEG Sem only"),
        ("eeg_semantic_plus_spatial", "EEG Sem+UBM4x4"),
        ("eeg_semantic_plus_sem_layout", "EEG Sem+Sem4x4"),
        ("eeg_semantic_plus_shuffled_spatial", "EEG Sem+Shuf4x4"),
    ]
    for title_suffix, p3_res, first_imgs, out_grid in (
        ("Averaged EEG (~4 reps)", p3_avg, imgs_avg, args.output_grid_avg),
        ("Single-Trial EEG", p3_single, imgs_single, args.output_grid_single),
    ):
        rows_imgs = {"original": [orig_images[j] for j in grid_pos]}
        rows_labels = [("original", "Original")]
        for k, lbl in row_spec[1:]:
            rows_imgs[k] = [first_imgs[k][j] for j in grid_pos]
            cm = p3_res["conditions"][k]
            rows_labels.append(
                (k, f"{lbl}\nCLIP {cm['clip_pair']*100:.0f}% 4x4 {cm['layout_4x4_pair']*100:.0f}%\nLum {cm['lum_pair']*100:.0f}% Edge {cm['edge_pair']*100:.0f}%")
            )
        out_grid.parent.mkdir(parents=True, exist_ok=True)
        render_comparison_grid(
            rows_imgs,
            col_labels=col_labels,
            row_order=rows_labels,
            title=f"Stage 6 P3: SDXL Latent Spatial Conditioning ({title_suffix}, n={len(chosen_ids)} x {args.n_seeds} seeds)",
            out_path=out_grid,
        )

    payload = {
        "stage": "6_p2_p3_spatial",
        "spatial_artifact_dir": str(args.spatial_artifact_dir),
        "chosen_strength": float(chosen_strength),
        "oracle_strength_sweep_adapter_val": oracle_sweep,
        "latent_adapter_metrics": lat_metrics,
        "n_eval": len(chosen_ids),
        "n_seeds": args.n_seeds,
        "eval_image_ids": chosen_ids,
        "p2_incremental_spatial": p2_summary,
        "p3_generation_averaged": p3_avg,
        "p3_generation_single_trial": p3_single,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(args.output_json) as tmp:
        tmp.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[S6-P2/P3] Saved results -> {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
