"""Stage 5 P4: Coarse spatial conditioning (2x2 & 4x4) from DINOv2-Large layer-16 patches.

- Derives 2x2 (4x1024) and 4x4 (16x1024) spatial targets from `facebook/dinov2-large`
  layer-16 patch tokens (`hidden_states[16][:, 1:, :]`, explicitly excluding CLS).
- Uses a shared UBM Base v0.1 backbone with a multi-query spatial `AttentivePool` head
  (one learned query per spatial grid cell), trained independently from the global
  semantic contrastive objective.
- Evaluates location-specific information against:
  1. Within-image spatial localization accuracy (patch p vs patches q != p of same image)
  2. Wrong-position control (deranged spatial positions within each image)
  3. Shuffled-EEG control (deranged images)
  4. Training-mean control (per-position training mean)
- Establishes an image-only combined Semantic + Spatial generator-conditioning oracle
  (4x4 spatial -> coarse RGB layout img2img init + semantic IP-Adapter on SDXL-Turbo)
  and evaluates it alongside EEG-predicted spatial + semantic conditioning.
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
from mindseye.stage5_eval import average_predictions_by_stimulus
from mindseye.stage5_gen import (
    LoadedImageOnlyAdapter,
    encode_independent_convnext,
    partition_adapter_images,
    spatial_appearance_metrics,
)
from mindseye.stage5_targets import extract_meta_dinov2_targets
from mindseye.stage5_ubm import load_stage5_artifact


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 5 P4 spatial conditioning (2x2 & 4x4) + combined oracle")
    p.add_argument("--neuro-cache-json", type=Path, required=True)
    p.add_argument("--semantic-artifact-dir", type=Path, required=True)
    p.add_argument("--adapter-dir", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--visual-cache", type=Path, required=True)
    p.add_argument("--output-json", type=Path, required=True)
    p.add_argument("--output-grid", type=Path, required=True)
    p.add_argument("--fixed-image-ids-json", type=Path, default=None)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--n-eval", type=int, default=32)
    p.add_argument("--n-grid", type=int, default=8)
    p.add_argument("--seed", type=int, default=20260501)
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


class SpatialAttentiveHead(nn.Module):
    """Multi-query attentive readout predicting `(B, K, D_out)` spatial grid features."""

    def __init__(self, n_cells: int, emb_dim: int = 768, out_dim: int = 1024, num_heads: int = 8) -> None:
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, n_cells, emb_dim) * 0.02)
        self.attn = nn.MultiheadAttention(emb_dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(emb_dim)
        self.proj = nn.Linear(emb_dim, out_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        q = self.queries.expand(tokens.size(0), -1, -1)
        out, _ = self.attn(q, tokens, tokens, need_weights=False)
        return self.proj(self.norm(out))


class SpatialToLayoutDecoder(nn.Module):
    """Lightweight image-only decoder: 4x4 DINOv2 spatial grid `(B, 16, 1024)` -> `64x64` RGB layout."""

    def __init__(self, in_dim: int = 1024) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, 256), nn.GELU())
        self.up = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),  # 4 -> 8
            nn.GELU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),   # 8 -> 16
            nn.GELU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),    # 16 -> 32
            nn.GELU(),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),     # 32 -> 64
            nn.Sigmoid(),
        )

    def forward(self, grid_4x4: torch.Tensor) -> torch.Tensor:
        # grid_4x4: (B, 16, 1024)
        h = self.proj(grid_4x4).transpose(1, 2).reshape(-1, 256, 4, 4)
        return self.up(h)


def evaluate_spatial_predictions(
    preds: np.ndarray,
    targets: np.ndarray,
    train_mean: np.ndarray,
    *,
    seed: int = 33,
) -> dict[str, Any]:
    """Measure location-specific spatial decoding vs wrong-position, shuffled-EEG, and train-mean controls.

    Args:
        preds: `(N, K, D)` predicted spatial grid (standardized space)
        targets: `(N, K, D)` ground-truth spatial grid (standardized space)
        train_mean: `(K, D)` training-mean spatial grid (standardized space; ~0)
    """
    n, k, _d = preds.shape
    p_norm = preds / np.clip(np.linalg.norm(preds, axis=-1, keepdims=True), 1e-8, None)
    t_norm = targets / np.clip(np.linalg.norm(targets, axis=-1, keepdims=True), 1e-8, None)

    # 1. Exact position cosine
    true_pos_cos = float((p_norm * t_norm).sum(axis=-1).mean())

    # 2. Within-image spatial localization accuracy: for each image i and cell p,
    #    does pred[i, p] rank target[i, p] higher than target[i, q != p]?
    #    (Removes global image identity entirely — pure spatial localization test!)
    sim_within = np.einsum("nkd,nmd->nkm", p_norm, t_norm)  # (N, K, K)
    diag = np.diagonal(sim_within, axis1=1, axis2=2)  # (N, K)
    top1_loc = float((sim_within.argmax(axis=-1) == np.arange(k)[None, :]).mean())
    better = (sim_within > diag[:, :, None]).sum(axis=-1)
    tied = (sim_within == diag[:, :, None]).sum(axis=-1)
    pair_loc = float((1.0 - (better + (tied - 1) / 2.0) / max(1, k - 1)).mean())

    # 3. Wrong-position control (derange spatial cells within each image)
    pos_perm = sattolo_derangement(k, seed=seed).numpy()
    wrong_pos_cos = float((p_norm[:, pos_perm, :] * t_norm).sum(axis=-1).mean())

    # 4. Shuffled-EEG control (derange images)
    img_perm = sattolo_derangement(n, seed=seed + 1).numpy()
    shuf_eeg_cos = float((p_norm[img_perm] * t_norm).sum(axis=-1).mean())

    # 5. Training-mean control
    tm = np.broadcast_to(train_mean[None, :, :], targets.shape)
    tm_norm = tm / np.clip(np.linalg.norm(tm, axis=-1, keepdims=True), 1e-8, None)
    mean_cos = float((tm_norm * t_norm).sum(axis=-1).mean())

    # 6. Cross-image spatial retrieval (flattened K*D)
    p_flat = preds.reshape(n, -1)
    t_flat = targets.reshape(n, -1)
    p_flat = p_flat / np.clip(np.linalg.norm(p_flat, axis=-1, keepdims=True), 1e-8, None)
    t_flat = t_flat / np.clip(np.linalg.norm(t_flat, axis=-1, keepdims=True), 1e-8, None)
    sim_img = p_flat @ t_flat.T
    d_img = np.diag(sim_img)
    b_img = (sim_img > d_img[:, None]).sum(axis=1)
    t_img = (sim_img == d_img[:, None]).sum(axis=1)
    img_pair = float((1.0 - (b_img + (t_img - 1) / 2.0) / max(1, n - 1)).mean())

    return {
        "n_samples": int(n),
        "n_cells": int(k),
        "true_position_cosine": true_pos_cos,
        "wrong_position_cosine": wrong_pos_cos,
        "position_specificity_delta": float(true_pos_cos - wrong_pos_cos),
        "within_image_loc_pairwise": pair_loc,
        "within_image_loc_top1": top1_loc,
        "within_image_loc_chance_top1": float(1.0 / k),
        "shuffled_eeg_cosine": shuf_eeg_cos,
        "train_mean_cosine": mean_cos,
        "cross_image_pairwise": img_pair,
    }


def _train_spatial_head(
    train_tok: torch.Tensor,
    train_y_raw: np.ndarray,
    val_h_tok: torch.Tensor,
    val_h_y_raw: np.ndarray,
    val_m_tok: torch.Tensor,
    val_m_ids: list[str],
    val_m_y_by_id: dict[str, np.ndarray],
    *,
    grid_size: int,
    epochs: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Train localized spatial head on shared UBM tokens with position-aware loss."""
    torch.manual_seed(seed)
    n_cells = grid_size * grid_size
    # Training-only per-cell standardization
    mu = train_y_raw.mean(axis=0, keepdims=True).astype(np.float32)  # (1, K, D)
    sd = np.clip(train_y_raw.std(axis=0, keepdims=True), 1e-6, None).astype(np.float32)

    tr_z = torch.from_numpy((train_y_raw - mu) / sd).float()
    vh_z = (val_h_y_raw - mu) / sd

    head = SpatialAttentiveHead(n_cells=n_cells, emb_dim=train_tok.shape[-1], out_dim=train_y_raw.shape[-1]).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=5e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_score = -1.0
    best_state = None
    for ep in range(epochs):
        head.train()
        perm = torch.randperm(len(train_tok))
        total_loss = 0.0
        n_steps = 0
        for i in range(0, len(perm), batch_size):
            idx = perm[i : i + batch_size]
            if len(idx) < 8:
                continue
            tb = train_tok[idx].to(device, dtype=torch.float32)
            yb = tr_z[idx].to(device, dtype=torch.float32)
            pred = head(tb)  # (B, K, D)
            # Localized regression + position-aware within-image & cross-image cosine loss
            mse = F.mse_loss(pred, yb)
            p_n = F.normalize(pred, dim=-1)
            y_n = F.normalize(yb, dim=-1)
            pos_cos = (1.0 - (p_n * y_n).sum(dim=-1)).mean()
            # Within-image spatial contrast: patch p should match target patch p over q != p
            loc_logits = torch.einsum("bkd,bmd->bkm", p_n, y_n) / 0.1
            loc_labels = torch.arange(n_cells, device=device).unsqueeze(0).expand(len(idx), -1)
            loc_ce = F.cross_entropy(loc_logits.reshape(-1, n_cells), loc_labels.reshape(-1))
            loss = mse + 0.5 * pos_cos + 0.2 * loc_ce
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            total_loss += float(loss.item())
            n_steps += 1
        sched.step()

        head.eval()
        with torch.no_grad():
            vh_preds = []
            for i in range(0, len(val_h_tok), 128):
                vh_preds.append(head(val_h_tok[i : i + 128].to(device, dtype=torch.float32)).cpu().numpy())
            vh_pred_z = np.concatenate(vh_preds, axis=0)
            m = evaluate_spatial_predictions(vh_pred_z, vh_z, train_mean=np.zeros((n_cells, train_y_raw.shape[-1]), dtype=np.float32), seed=seed)
            score = m["within_image_loc_pairwise"]
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        if ep in (0, 4, 9, 14, epochs - 1):
            print(
                f"[spatial {grid_size}x{grid_size} ep {ep:02d}] loss={total_loss/max(1,n_steps):.4f} "
                f"pos_cos={m['true_position_cosine']:.4f} wrong_pos={m['wrong_position_cosine']:.4f} "
                f"within_loc_pair={m['within_image_loc_pairwise']*100:.2f}% "
                f"within_loc_top1={m['within_image_loc_top1']*100:.2f}% (chance {100/n_cells:.1f}%) "
                f"img_pair={m['cross_image_pairwise']*100:.2f}%",
                flush=True,
            )

    assert best_state is not None
    head.load_state_dict(best_state)
    head.eval()

    with torch.no_grad():
        vh_pred_z = np.concatenate(
            [head(val_h_tok[i : i + 128].to(device, dtype=torch.float32)).cpu().numpy() for i in range(0, len(val_h_tok), 128)],
            axis=0,
        )
        vm_pred_z = np.concatenate(
            [head(val_m_tok[i : i + 128].to(device, dtype=torch.float32)).cpu().numpy() for i in range(0, len(val_m_tok), 128)],
            axis=0,
        )
    vh_metrics = evaluate_spatial_predictions(
        vh_pred_z, vh_z, train_mean=np.zeros((n_cells, train_y_raw.shape[-1]), dtype=np.float32), seed=seed
    )

    # Averaged-presentation spatial evaluation on val_multirep
    vm_flat_avg, avg_ids, _ = average_predictions_by_stimulus(vm_pred_z.reshape(len(vm_pred_z), -1), val_m_ids)
    vm_avg_z = vm_flat_avg.reshape(len(avg_ids), n_cells, -1)
    vm_true_z = (np.stack([val_m_y_by_id[i] for i in avg_ids], axis=0).astype(np.float32) - mu) / sd
    vm_metrics = evaluate_spatial_predictions(
        vm_avg_z, vm_true_z, train_mean=np.zeros((n_cells, train_y_raw.shape[-1]), dtype=np.float32), seed=seed
    )

    vm_avg_native = vm_avg_z * sd + mu
    return {
        "grid": f"{grid_size}x{grid_size}",
        "holdout_single": vh_metrics,
        "multirep_averaged": vm_metrics,
        "multirep_avg_native_by_id": {iid: vm_avg_native[i] for i, iid in enumerate(avg_ids)},
    }


def _fit_layout_decoder(
    sp4_by_id: dict[str, np.ndarray],
    image_map: dict[str, str],
    train_ids: list[str],
    val_ids: list[str],
    *,
    device: torch.device,
    epochs: int = 25,
    seed: int = 20260501,
) -> SpatialToLayoutDecoder:
    """Train image-only 4x4 spatial DINOv2 -> 64x64 RGB layout decoder strictly on adapter_train images."""
    torch.manual_seed(seed)
    x_tr = torch.from_numpy(np.stack([sp4_by_id[i] for i in train_ids], axis=0).astype(np.float32))
    # Load 64x64 target RGB layouts once
    y_tr_list = []
    for iid in train_ids:
        im = read_stimulus(Path(image_map[iid]))[0].convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
        y_tr_list.append(np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0)
    y_tr = torch.from_numpy(np.stack(y_tr_list, axis=0))

    dec = SpatialToLayoutDecoder(in_dim=x_tr.shape[-1]).to(device)
    opt = torch.optim.AdamW(dec.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for ep in range(epochs):
        dec.train()
        perm = torch.randperm(len(x_tr))
        for i in range(0, len(perm), 128):
            idx = perm[i : i + 128]
            xb = x_tr[idx].to(device)
            yb = y_tr[idx].to(device)
            # Small corruption augmentation for robustness to predicted spatial grids
            if torch.rand(1).item() < 0.5:
                xb = xb + 0.1 * torch.randn_like(xb)
            pred = dec(xb)
            loss = F.l1_loss(pred, yb) + 0.5 * F.mse_loss(pred, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    dec.eval()
    return dec


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    neuro = json.loads(args.neuro_cache_json.read_text())
    st_file = Path(neuro["safetensors_path"])
    if "tensor_sha256" in neuro and sha256_file(st_file) != neuro["tensor_sha256"]:
        raise RuntimeError(f"Neural cache SHA-256 mismatch for {st_file}")
    t = load_file(str(st_file))
    train_x = torch.from_numpy(t["train_x"])
    val_h_x = torch.from_numpy(t["val_holdout_x"])
    val_m_x = torch.from_numpy(t["val_multirep_x"])
    pos_single = torch.from_numpy(t["channel_positions_mni_m"]).float()

    train_rows = neuro["train_rows"]
    val_h_rows = neuro["val_holdout_rows"]
    val_m_rows = neuro["val_multirep_rows"]
    train_ids = [r["image_id"] for r in train_rows]
    val_h_ids = [r["image_id"] for r in val_h_rows]
    val_m_ids = [r["image_id"] for r in val_m_rows]

    manifest = RecordingManifest.read(args.manifest)
    image_map: dict[str, str] = {}
    for tr in manifest.trials:
        if tr.image_id is not None and tr.image_path is not None:
            image_map.setdefault(tr.image_id, tr.image_path)
    all_ids = sorted(image_map)

    raw_global, target_meta = extract_meta_dinov2_targets(
        image_map, all_ids, args.visual_cache, device=args.device, include_spatial=True
    )
    sp2_by_id = target_meta["_spatial_2x2"]
    sp4_by_id = target_meta["_spatial_4x4"]

    # Extract shared UBM tokens from the adapted semantic UBM backbone
    sem_model, _, _ = load_stage5_artifact(args.semantic_artifact_dir, device=args.device)
    backbone = sem_model.backbone.eval()
    t0 = time.time()
    with torch.no_grad():
        def _tok(x: torch.Tensor) -> torch.Tensor:
            outs = []
            for i in range(0, len(x), 128):
                xb = x[i : i + 128].to(device, dtype=torch.float32)
                pb = pos_single.unsqueeze(0).expand(len(xb), -1, -1).to(device, dtype=torch.float32)
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    outs.append(backbone(x=xb, channel_positions=pb).to(torch.bfloat16).cpu())
            return torch.cat(outs, dim=0)

        tr_tok = _tok(train_x)
        vh_tok = _tok(val_h_x)
        vm_tok = _tok(val_m_x)
    del backbone, sem_model
    torch.cuda.empty_cache()
    print(f"[P4] extracted shared UBM tokens in {time.time() - t0:.1f}s", flush=True)

    # Train 2x2 and 4x4 spatial heads independently
    res_2x2 = _train_spatial_head(
        tr_tok,
        np.stack([sp2_by_id[i] for i in train_ids], axis=0).astype(np.float32),
        vh_tok,
        np.stack([sp2_by_id[i] for i in val_h_ids], axis=0).astype(np.float32),
        vm_tok,
        val_m_ids,
        sp2_by_id,
        grid_size=2,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        device=device,
    )
    res_4x4 = _train_spatial_head(
        tr_tok,
        np.stack([sp4_by_id[i] for i in train_ids], axis=0).astype(np.float32),
        vh_tok,
        np.stack([sp4_by_id[i] for i in val_h_ids], axis=0).astype(np.float32),
        vm_tok,
        val_m_ids,
        sp4_by_id,
        grid_size=4,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        device=device,
    )

    # Image-only combined Semantic + Spatial generator-conditioning oracle & EEG comparison
    sem_meta = json.loads((args.semantic_artifact_dir / "metadata.json").read_text())
    sem_preds = load_file(str(args.semantic_artifact_dir / "predictions.safetensors"))
    avg_sem_native, avg_sem_ids, rep_counts = average_predictions_by_stimulus(
        sem_preds["val_multirep_native"], sem_meta["val_multirep_image_ids"]
    )
    sem_by_id = {iid: avg_sem_native[i] for i, iid in enumerate(avg_sem_ids)}
    sp4_pred_by_id = res_4x4["multirep_avg_native_by_id"]

    # Partition strictly matching adapter (complete reserved set excluded!)
    complete_reserved = sorted(
        {tr.image_id for tr in manifest.trials if tr.split == "val" and tr.image_id is not None}
        | set(val_h_ids)
    )
    ad_tr, ad_va, _ = partition_adapter_images(all_ids, complete_reserved, val_fraction=0.1, seed=args.seed)
    # Train layout decoder on a 4,000-image subset of adapter_train (fast ~15s, strictly image-only)
    layout_dec = _fit_layout_decoder(sp4_by_id, image_map, ad_tr[:4000], ad_va[:256], device=device, epochs=25, seed=args.seed)

    # Choose evaluation cohort
    eligible = sorted(set(sem_by_id) & set(sp4_pred_by_id))
    if args.fixed_image_ids_json is not None and args.fixed_image_ids_json.is_file():
        ref = json.loads(args.fixed_image_ids_json.read_text())
        ref_eval = ref.get("eval_image_ids") or ref.get("chosen_image_ids") or []
        chosen_ids = [iid for iid in ref_eval if iid in sem_by_id and iid in sp4_pred_by_id][: args.n_eval]
        ref_grid = ref.get("grid_image_ids") or chosen_ids[: args.n_grid]
        grid_ids = [iid for iid in ref_grid if iid in chosen_ids][: args.n_grid]
    else:
        rng = np.random.default_rng(args.seed)
        chosen_ids = sorted(rng.choice(eligible, size=min(args.n_eval, len(eligible)), replace=False).tolist())
        grid_ids = chosen_ids[: args.n_grid]

    adapter = LoadedImageOnlyAdapter(args.adapter_dir, device=args.device)
    gen = IPAdapterSDXLGenerator(device=args.device)
    # Build img2img pipeline sharing SDXL-Turbo + IP-Adapter components
    from diffusers import AutoPipelineForImage2Image

    gen.load_generator()
    i2i = AutoPipelineForImage2Image.from_pipe(gen.pipe)

    orig_images = [read_stimulus(Path(image_map[iid]))[0].convert("RGB") for iid in chosen_ids]
    orig_clip = gen.encode_clip_vith(orig_images)
    orig_conv = encode_independent_convnext(orig_images, device=args.device)

    @torch.no_grad()
    def _decode_layouts(grids: np.ndarray) -> list[Image.Image]:
        arr = layout_dec(torch.from_numpy(grids.astype(np.float32)).to(device)).cpu().numpy()
        imgs = []
        for a in arr:
            rgb = (np.clip(a.transpose(1, 2, 0), 0.0, 1.0) * 255.0).astype(np.uint8)
            imgs.append(Image.fromarray(rgb).resize((512, 512), Image.Resampling.BICUBIC))
        return imgs

    true_sem = torch.from_numpy(np.stack([raw_global[i] for i in chosen_ids], axis=0)).float()
    eeg_sem = torch.from_numpy(np.stack([sem_by_id[i] for i in chosen_ids], axis=0)).float()
    true_layouts = _decode_layouts(np.stack([sp4_by_id[i] for i in chosen_ids], axis=0))
    eeg_layouts = _decode_layouts(np.stack([sp4_pred_by_id[i] for i in chosen_ids], axis=0))

    emb_oracle = adapter.predict_ip_adapter_embed(true_sem, match_norm=False)
    emb_eeg = adapter.predict_ip_adapter_embed(eeg_sem, match_norm=True)

    def _gen_i2i(embeds: torch.Tensor, init_imgs: list[Image.Image] | None, strength: float = 0.75) -> list[Image.Image]:
        out_imgs = []
        for idx in range(len(embeds)):
            seed_i = args.seed + idx
            if init_imgs is None:
                im = gen.generate(embeds[idx], seed=seed_i, num_inference_steps=4, ip_adapter_scale=1.0, height=512, width=512)
            else:
                g = torch.Generator(device=device).manual_seed(seed_i)
                pe = embeds[idx].detach().to(device=device, dtype=torch.float16).unsqueeze(0).unsqueeze(0)
                i2i.set_ip_adapter_scale(1.0)
                im = i2i(
                    prompt="",
                    negative_prompt="",
                    image=init_imgs[idx],
                    strength=strength,
                    ip_adapter_image_embeds=[pe],
                    num_inference_steps=4,
                    guidance_scale=0.0,
                    generator=g,
                ).images[0]
            out_imgs.append(im)
        return out_imgs

    cond_imgs = {
        "oracle_semantic_only": _gen_i2i(emb_oracle, None),
        "oracle_semantic_plus_spatial": _gen_i2i(emb_oracle, true_layouts, strength=0.75),
        "eeg_semantic_only": _gen_i2i(emb_eeg, None),
        "eeg_semantic_plus_spatial": _gen_i2i(emb_eeg, eeg_layouts, strength=0.75),
    }

    gen_eval: dict[str, Any] = {}
    images_by_row: dict[str, list[Image.Image]] = {"original": [orig_images[chosen_ids.index(i)] for i in grid_ids]}
    row_order = [("original", "Original")]
    row_sub = {"original": ""}
    label_map = {
        "oracle_semantic_only": "Oracle (Sem only)",
        "oracle_semantic_plus_spatial": "Oracle (Sem+4x4)",
        "eeg_semantic_only": "EEG (Sem only)",
        "eeg_semantic_plus_spatial": "EEG (Sem+4x4)",
    }
    for ck, imgs in cond_imgs.items():
        cm = correspondence_metrics(gen.encode_clip_vith(imgs), orig_clip)
        cnm = correspondence_metrics(encode_independent_convnext(imgs, device=args.device), orig_conv)
        spm = spatial_appearance_metrics(imgs, orig_images)
        gen_eval[ck] = {"clip_vith14": cm, "independent_convnext_base": cnm, "spatial_appearance": spm}
        print(
            f"[P4-gen:{ck:28s}] CLIP={cm['pairwise_identification']*100:.1f}% "
            f"CNX={cnm['pairwise_identification']*100:.1f}% | "
            f"Lum={spm['luminance']['pairwise_identification']*100:.1f}% "
            f"RGB={spm['rgb']['pairwise_identification']*100:.1f}% "
            f"Edge={spm['sobel_edge']['pairwise_identification']*100:.1f}% "
            f"4x4={spm['coarse_4x4_layout']['pairwise_identification']*100:.1f}%",
            flush=True,
        )
        row_order.append((ck, label_map[ck]))
        row_sub[ck] = f"CLIP {cm['pairwise_identification']*100:.0f}% 4x4 {spm['coarse_4x4_layout']['pairwise_identification']*100:.0f}%"
        images_by_row[ck] = [imgs[chosen_ids.index(i)] for i in grid_ids]

    col_titles = [f"{Path(image_map[i]).stem[:18]}\n(n={rep_counts.get(i, 1)})" for i in grid_ids]
    args.output_grid.parent.mkdir(parents=True, exist_ok=True)
    render_comparison_grid(
        row_order,
        images_by_row,
        col_titles,
        out_path=args.output_grid,
        title="Stage 5 P4: Semantic-Only vs Combined Semantic + 4x4 Spatial Conditioning (DINOv2-L16)",
        row_subtitles=row_sub,
    )

    out = {
        "stage": "5_p4_spatial",
        "spatial_2x2": {k: v for k, v in res_2x2.items() if k != "multirep_avg_native_by_id"},
        "spatial_4x4": {k: v for k, v in res_4x4.items() if k != "multirep_avg_native_by_id"},
        "generator_oracle_and_eeg": gen_eval,
        "grid_path": str(args.output_grid),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(args.output_json) as tmp:
        tmp.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved Stage 5 P4 spatial results: {args.output_json} & {args.output_grid}", flush=True)


if __name__ == "__main__":
    main()
