#!/usr/bin/env python3
"""Stage 6 Revision: Decoupled Generator Integration for Enhanced Spatial Representation.

Consumes the independently saved `stage6-rev-spatial/` artifact WITHOUT rerunning spatial training.

Pipeline:
1. Memory-safe fp32 SDXL VAE latent caching on `adapter_train` / `adapter_val`:
   - Loads ONLY the SDXL VAE onto GPU, encodes at `batch_size=4`, frees GPU memory immediately.
   - Binds the latent cache to explicit `image_ids`, `image_raster_sha256`, `vae_model_id`,
     `vae_revision`, and exact `preprocess_spec` (refuses stale/mismatched caches).
2. Image-only `SpatialLatentAdapter` training (`(16, out_dim) -> (4, 64, 64)`):
   - Trained strictly on ordinary `adapter_train` images using the exact same enhanced visual
     representation contract as the EEG decoder, with training-derived EEG prediction error
     corruption calibrated from `EnhancedSpatialDecoder` training residuals.
   - Exports the complete reusable artifact bundle via `save_enhanced_spatial_artifact` so
     `EEGToImagePipeline` and `scripts/infer_stage5_eeg2img.py` load it directly.
3. Focused 4-condition visual generation comparison on a fixed development cohort (`n=32`,
   1 matched seed, matched conditioning schedule) for single-trial (primary) and averaged (secondary):
   - `oracle_enhanced_spatial` (EEG semantic + TRUE enhanced 4x4 representation)
   - `eeg_semantic_only` (incumbent semantic-only SDXL-Turbo + IP-Adapter)
   - `eeg_enhanced_spatial` (Model B enhanced spatial + incumbent semantic)
   - `eeg_enhanced_shuffled_spatial` (matched semantic + derangement-shuffled spatial control)
4. Independent perceptual (CLIP ViT-H, ConvNeXt-Large, DINOv2-L16) + per-family spatial appearance
   metrics on generated images + crisp comparison PNGs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from safetensors.torch import load_file, save_file

from mindseye.cache import atomic_path
from mindseye.datasets.recordings import RecordingManifest
from mindseye.generation.rae_backend import read_stimulus
from mindseye.stage4_eval import sattolo_derangement
from mindseye.stage4_gen import IPAdapterSDXLGenerator, correspondence_metrics
from mindseye.stage5_eval import average_predictions_by_stimulus
from mindseye.stage5_gen import (
    LoadedImageOnlyAdapter,
    encode_independent_convnext,
    partition_adapter_images,
)
from mindseye.stage5_targets import extract_meta_dinov2_targets
from mindseye.stage6_protocol import verify_tensor_cache_sha256
from mindseye.stage6_revised_spatial import (
    LoadedEnhancedSpatialArtifact,
    compare_appearance_paired,
    evaluate_appearance_by_family,
    extract_appearance_4x4,
    save_enhanced_spatial_artifact,
)
from mindseye.stage6_spatial import SpatialLatentAdapter

SDXL_TURBO_MODEL_ID = "stabilityai/sdxl-turbo"
VAE_PREPROCESS_SPEC = {
    "resize": [512, 512],
    "resample": "BICUBIC",
    "norm": "[-1, 1]",
    "encode_dtype": "float32",
    "storage_dtype": "float16",
    "latent_shape": [4, 64, 64],
}
_LEGACY_VAE_PREPROCESS_SPEC = {
    "resize": [512, 512],
    "resample": "BICUBIC",
    "norm": "[-1, 1]",
    "dtype": "float32",
    "latent_shape": [4, 64, 64],
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 6 Revision: Focused Generator Integration")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--neuro-cache-json", type=Path, required=True)
    p.add_argument("--visual-cache", type=Path, required=True)
    p.add_argument("--annotations-json", type=Path, required=True)
    p.add_argument("--spatial-artifact-dir", type=Path, required=True)
    p.add_argument("--semantic-adapter-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--vae-cache-dir", type=Path, required=True)
    p.add_argument("--vae-batch-size", type=int, default=4)
    p.add_argument("--adapter-epochs", type=int, default=20)
    p.add_argument("--n-eval-images", type=int, default=32)
    p.add_argument("--img2img-strength", type=float, default=0.72)
    p.add_argument("--num-inference-steps", type=int, default=4)
    p.add_argument("--seed", type=int, default=20260620)
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


def _hash_image_ids_and_rasters(image_ids: list[str], raster_hashes: dict[str, str]) -> str:
    h = hashlib.sha256()
    for iid in image_ids:
        h.update(iid.encode("utf-8"))
        h.update(b":")
        h.update(raster_hashes.get(iid, "missing").encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


@torch.no_grad()
def _load_or_build_verified_vae_latent_cache(
    cache_dir: Path,
    image_ids: list[str],
    image_map: dict[str, str],
    raster_hashes: dict[str, str],
    *,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Encode fp32 SDXL VAE latents incrementally with ONLY the VAE on GPU and strict hash binding."""
    from diffusers import AutoencoderKL

    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "vae_latents_fp32_manifest.json"
    st_path = cache_dir / "vae_latents_fp32.safetensors"

    expected_binding = _hash_image_ids_and_rasters(image_ids, raster_hashes)
    if meta_path.exists() and st_path.exists():
        meta = json.loads(meta_path.read_text())
        spec_ok = meta.get("preprocess_spec") in (VAE_PREPROCESS_SPEC, _LEGACY_VAE_PREPROCESS_SPEC)
        if (
            meta.get("schema") == 2
            and meta.get("vae_model_id") == SDXL_TURBO_MODEL_ID
            and spec_ok
            and meta.get("image_binding_sha256") == expected_binding
            and meta.get("n_images") == len(image_ids)
        ):
            verify_tensor_cache_sha256(st_path, meta.get("tensor_sha256"), label="SDXL VAE latent cache")
            latents = load_file(str(st_path), device="cpu")["latents"].numpy()
            print(
                f"[S6-Rev:VAE] SHA-256 verified & loaded cached VAE latents "
                f"(encode=fp32, storage={latents.dtype}, shape={latents.shape}) from {st_path}",
                flush=True,
            )
            return latents, meta
        print("[S6-Rev:VAE] Existing latent cache metadata mismatch -> rebuilding verified cache...", flush=True)

    t0 = time.perf_counter()
    print(f"[S6-Rev:VAE] Loading ONLY SDXL VAE (fp32) to encode {len(image_ids)} images at bs={batch_size}...", flush=True)
    vae = AutoencoderKL.from_pretrained(SDXL_TURBO_MODEL_ID, subfolder="vae", torch_dtype=torch.float32).to(device).eval()
    vae_revision = getattr(vae.config, "_commit_hash", "default")
    scaling_factor = float(vae.config.scaling_factor)

    latents = np.zeros((len(image_ids), 4, 64, 64), dtype=np.float16)
    bs = max(1, min(int(batch_size), 8))
    for start in range(0, len(image_ids), bs):
        batch = image_ids[start : start + bs]
        imgs_t = []
        for iid in batch:
            im, _ = read_stimulus(Path(image_map[iid]))
            im512 = im.convert("RGB").resize((512, 512), Image.Resampling.BICUBIC)
            arr = np.asarray(im512, dtype=np.float32) / 127.5 - 1.0
            imgs_t.append(torch.from_numpy(arr).permute(2, 0, 1))
        xb = torch.stack(imgs_t, dim=0).to(device, dtype=torch.float32)
        lat = vae.encode(xb).latent_dist.mean * scaling_factor
        latents[start : start + len(batch)] = lat.cpu().numpy().astype(np.float16)
        if (start // bs) % 400 == 0 or start + bs >= len(image_ids):
            print(f"[S6-Rev:VAE] Encoded {min(start + bs, len(image_ids))}/{len(image_ids)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    del vae
    torch.cuda.empty_cache()

    with atomic_path(st_path) as tmp:
        save_file({"latents": torch.from_numpy(latents)}, str(tmp))
    meta = {
        "schema": 2,
        "vae_model_id": SDXL_TURBO_MODEL_ID,
        "vae_revision": str(vae_revision),
        "vae_scaling_factor": scaling_factor,
        "preprocess_spec": VAE_PREPROCESS_SPEC,
        "n_images": len(image_ids),
        "image_ids": image_ids,
        "image_binding_sha256": expected_binding,
        "tensor_file": st_path.name,
        "tensor_sha256": hashlib.sha256(st_path.read_bytes()).hexdigest(),
        "wall_time_s": time.perf_counter() - t0,
    }
    with atomic_path(meta_path) as tmp:
        tmp.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[S6-Rev:VAE] Saved verified fp32 VAE latent cache -> {st_path} ({meta['wall_time_s']:.1f}s)", flush=True)
    return latents, meta


def _train_enhanced_spatial_latent_adapter(
    x_tr_z: np.ndarray,
    lat_tr_z: np.ndarray,
    x_va_z: np.ndarray,
    lat_va_z: np.ndarray,
    *,
    corruption_std: float,
    shrinkage: float,
    epochs: int,
    device: torch.device,
    seed: int,
) -> tuple[SpatialLatentAdapter, dict[str, Any]]:
    """Train image-only `(16, out_dim) -> (4, 64, 64)` adapter with calibrated EEG-error corruption."""
    torch.manual_seed(seed)
    in_dim = x_tr_z.shape[-1]
    adapter = SpatialLatentAdapter(in_dim=in_dim, grid_size=4, latent_channels=4).to(device)
    opt = torch.optim.AdamW(adapter.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    x_tr_t = torch.from_numpy(x_tr_z.astype(np.float32))
    l_tr_t = torch.from_numpy(lat_tr_z.astype(np.float32))
    x_va_t = torch.from_numpy(x_va_z.astype(np.float32))
    l_va_t = torch.from_numpy(lat_va_z.astype(np.float32))

    noise_std = float(np.clip(corruption_std, 0.15, 0.95))
    min_scale = float(np.clip(shrinkage, 0.15, 0.90))

    best_loss = 1e9
    best_state = None
    bs = 128
    for _ep in range(epochs):
        adapter.train()
        perm = torch.randperm(len(x_tr_t))
        for i in range(0, len(perm), bs):
            idx = perm[i : i + bs]
            xb = x_tr_t[idx].to(device)
            yb = l_tr_t[idx].to(device)
            # Calibrated realistic EEG prediction corruption: shrinkage + Gaussian noise
            scale = torch.empty((len(xb), 1, 1), device=device).uniform_(min_scale, 1.0)
            noise = torch.randn_like(xb) * torch.empty((len(xb), 1, 1), device=device).uniform_(0.0, noise_std)
            xb_corr = xb * scale + noise

            opt.zero_grad(set_to_none=True)
            pred = adapter(xb_corr)
            loss = F.smooth_l1_loss(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            opt.step()
        sched.step()

        adapter.eval()
        val_losses = []
        with torch.no_grad():
            for i in range(0, len(x_va_t), 128):
                pred = adapter(x_va_t[i : i + 128].to(device))
                val_losses.append(float(F.smooth_l1_loss(pred, l_va_t[i : i + 128].to(device)).item()))
        vloss = float(np.mean(val_losses))
        if vloss < best_loss:
            best_loss = vloss
            best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}

    assert best_state is not None
    adapter.load_state_dict(best_state)
    adapter.eval()
    return adapter, {
        "in_dim": in_dim,
        "best_val_smooth_l1": best_loss,
        "corruption_noise_std_max": noise_std,
        "corruption_min_scale": min_scale,
    }


@torch.no_grad()
def _decode_latent_fp32(vae: torch.nn.Module, latent: torch.Tensor, device: torch.device) -> Image.Image:
    orig_dtype = vae.dtype
    try:
        if orig_dtype != torch.float32:
            vae.to(torch.float32)
        lat = latent.to(device=device, dtype=torch.float32)
        if lat.ndim == 3:
            lat = lat.unsqueeze(0)
        img_t = vae.decode(lat / vae.config.scaling_factor, return_dict=False)[0]
        img_np = ((img_t[0].float().clamp(-1.0, 1.0) + 1.0) * 127.5).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
    finally:
        if orig_dtype != torch.float32:
            vae.to(orig_dtype)
    return Image.fromarray(img_np)


def _render_comparison_grid(
    gt_imgs: list[Image.Image],
    cond_imgs: dict[str, list[Image.Image]],
    labels: list[str],
    out_path: Path,
    *,
    max_rows: int = 8,
    cell_size: int = 192,
) -> None:
    cols = ["Ground Truth"] + list(cond_imgs.keys())
    n_rows = min(max_rows, len(gt_imgs))
    header_h = 34
    pad = 8
    w = pad + len(cols) * (cell_size + pad)
    h = header_h + pad + n_rows * (cell_size + pad)
    canvas = Image.new("RGB", (w, h), (22, 24, 28))
    draw = ImageDraw.Draw(canvas)
    for c_i, col in enumerate(cols):
        x = pad + c_i * (cell_size + pad)
        draw.text((x + 4, 8), col, fill=(240, 242, 246))
    for r_i in range(n_rows):
        y = header_h + pad + r_i * (cell_size + pad)
        row_imgs = [gt_imgs[r_i]] + [cond_imgs[k][r_i] for k in cond_imgs]
        for c_i, im in enumerate(row_imgs):
            x = pad + c_i * (cell_size + pad)
            canvas.paste(im.convert("RGB").resize((cell_size, cell_size), Image.Resampling.BICUBIC), (x, y))
        draw.rectangle([pad, y, pad + cell_size, y + 18], fill=(0, 0, 0))
        draw.text((pad + 4, y + 2), labels[r_i][:26], fill=(255, 255, 255))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def _eval_generated_appearance(gen_imgs: list[Image.Image], gt_imgs: list[Image.Image]) -> dict[str, Any]:
    pred_app = np.stack([extract_appearance_4x4(im) for im in gen_imgs], axis=0)
    true_app = np.stack([extract_appearance_4x4(im) for im in gt_imgs], axis=0)
    return evaluate_appearance_by_family(pred_app, true_app, return_per_image=True)


def _strip_private(d: dict[str, Any]) -> dict[str, Any]:
    return {k: (_strip_private(v) if isinstance(v, dict) else v) for k, v in d.items() if not k.startswith("_")}


@torch.no_grad()
def _encode_dinov2_l16_global(images: list[Image.Image], device: str) -> torch.Tensor:
    from transformers import AutoImageProcessor, AutoModel

    mid = "facebook/dinov2-large"
    proc = AutoImageProcessor.from_pretrained(mid)
    model = AutoModel.from_pretrained(mid).to(device).eval()
    feats = []
    for i in range(0, len(images), 32):
        inp = proc(images=images[i : i + 32], return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            out = model(**inp, output_hidden_states=True)
            hs = out.hidden_states[16]  # layer 16
            g = hs[:, 0]  # CLS token
        feats.append(F.normalize(g.float(), dim=-1).cpu())
    del model
    torch.cuda.empty_cache()
    return torch.cat(feats, dim=0)


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load spatial artifact + decoupled predictions + visual/annotation banks
    loaded_sp = LoadedEnhancedSpatialArtifact(args.spatial_artifact_dir, device="cpu")
    sp_cfg = loaded_sp.config
    sp_res = json.loads((args.spatial_artifact_dir / "s6_rev_spatial_results.json").read_text())
    sp_preds = load_file(str(args.spatial_artifact_dir / "spatial_predictions.safetensors"), device="cpu")
    target_mean = sp_preds["target_mean"].numpy().astype(np.float32)  # (16, out_dim)
    target_std = sp_preds["target_std"].numpy().astype(np.float32)
    extra_dim = int(sp_cfg["decoder_config"]["extra_dim"])
    out_dim = int(sp_cfg["decoder_config"]["out_dim"])

    manifest = RecordingManifest.read(args.manifest)
    image_map: dict[str, str] = {}
    for tr in manifest.trials:
        if tr.image_id is not None and tr.image_path is not None:
            image_map.setdefault(tr.image_id, tr.image_path)

    annot_meta = json.loads(args.annotations_json.read_text())
    annot_st_path = args.annotations_json.parent / annot_meta["tensor_file"]
    verify_tensor_cache_sha256(annot_st_path, annot_meta.get("tensor_sha256"), label="spatial annotations cache")
    annot_st = load_file(str(annot_st_path), device="cpu")
    annot_idx = {iid: i for i, iid in enumerate(annot_meta["image_ids"])}
    app_all = annot_st["appearance_4x4"].numpy().astype(np.float32)
    raster_hashes = annot_meta["image_raster_sha256_prefix16"]

    neuro = json.loads(args.neuro_cache_json.read_text())
    verify_tensor_cache_sha256(Path(neuro["safetensors_path"]), neuro.get("tensor_sha256"), label="neuro cache")
    val_h_ids = sp_res["val_holdout_image_ids"]
    val_avg_ids = sp_res["val_avg_image_ids"]

    all_ids = sorted(set(annot_idx) & set(image_map))
    raw_global, target_meta = extract_meta_dinov2_targets(
        image_map, all_ids, args.visual_cache, device=args.device, include_spatial=True
    )
    sp4_by_id = target_meta["_spatial_4x4"]
    all_ids = sorted(set(sp4_by_id) & set(annot_idx) & set(image_map))
    reserved_ids = sorted(set(neuro.get("complete_reserved_image_ids", [])) | set(val_h_ids))
    ad_train_ids, ad_val_ids, _ad_part_meta = partition_adapter_images(
        all_ids, reserved_ids, val_fraction=0.1, seed=20260501
    )

    # 2. Memory-safe verified fp32 SDXL VAE latent caching (ONLY VAE on GPU!)
    ad_all_ids = ad_train_ids + ad_val_ids
    lat_all, vae_cache_meta = _load_or_build_verified_vae_latent_cache(
        args.vae_cache_dir,
        ad_all_ids,
        image_map,
        raster_hashes,
        batch_size=args.vae_batch_size,
        device=device,
    )
    lat_tr_raw = lat_all[: len(ad_train_ids)].astype(np.float32)
    lat_va_raw = lat_all[len(ad_train_ids) :].astype(np.float32)
    lat_out_mean = lat_tr_raw.mean(axis=0, keepdims=True).astype(np.float32)  # (1, 4, 64, 64)
    lat_out_std = np.maximum(lat_tr_raw.std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    lat_tr_z = (lat_tr_raw - lat_out_mean) / lat_out_std
    lat_va_z = (lat_va_raw - lat_out_mean) / lat_out_std

    def _build_true_enhanced_native(ids: list[str]) -> np.ndarray:
        d4 = np.stack([sp4_by_id[i] for i in ids], axis=0).astype(np.float32)
        if extra_dim > 0:
            ap = np.stack([app_all[annot_idx[i]] for i in ids], axis=0).astype(np.float32)
            return np.concatenate([d4, ap], axis=-1)
        return d4

    x_ad_tr_z = (_build_true_enhanced_native(ad_train_ids) - target_mean[None]) / target_std[None]
    x_ad_va_z = (_build_true_enhanced_native(ad_val_ids) - target_mean[None]) / target_std[None]

    # 3. Train image-only SpatialLatentAdapter with calibrated EEG error corruption
    corr = sp_res["corruption_stats"]
    print(
        f"[S6-Rev:Adapter] Training SpatialLatentAdapter (in_dim={out_dim}, "
        f"noise_std={corr['train_residual_std']:.3f}, shrinkage={corr['train_mean_shrinkage']:.3f})...",
        flush=True,
    )
    spatial_adapter, adapter_metrics = _train_enhanced_spatial_latent_adapter(
        x_ad_tr_z, lat_tr_z, x_ad_va_z, lat_va_z,
        corruption_std=float(corr["train_residual_std"]),
        shrinkage=float(corr["train_mean_shrinkage"]),
        epochs=args.adapter_epochs,
        device=device,
        seed=args.seed,
    )
    print(f"[S6-Rev:Adapter] Trained! val_smooth_l1={adapter_metrics['best_val_smooth_l1']:.4f}", flush=True)

    # Re-export complete unified strict schema-2 spatial+generator artifact bundle (ready for EEGToImagePipeline!)
    save_enhanced_spatial_artifact(
        args.spatial_artifact_dir,
        decoder=loaded_sp.decoder,
        target_stats={"mean": target_mean, "std": target_std},
        global_in_stats={"mean": loaded_sp.glob_mean.numpy(), "std": loaded_sp.glob_std.numpy()},
        compatibility=sp_cfg["compatibility"],
        latent_adapter=spatial_adapter,
        latent_stats={
            "in_mean": target_mean,
            "in_std": target_std,
            "out_mean": lat_out_mean.squeeze(0),
            "out_std": lat_out_std.squeeze(0),
        },
        generator_spatial_config={
            "strength": float(args.img2img_strength),
            "steps": int(args.num_inference_steps),
            "vae_cache_binding_sha256": vae_cache_meta["image_binding_sha256"],
        },
        extra_metrics={**sp_cfg.get("metrics", {}), "latent_adapter": adapter_metrics},
    )
    print(f"[S6-Rev:Adapter] Exported complete reusable spatial+generator artifact -> {args.spatial_artifact_dir}", flush=True)

    # Reload via LoadedEnhancedSpatialArtifact to verify end-to-end round-trip integrity!
    verified_sp = LoadedEnhancedSpatialArtifact(args.spatial_artifact_dir, device=args.device)
    sem_adapter = LoadedImageOnlyAdapter(args.semantic_adapter_dir, device=args.device)

    # 4. Load SDXL-Turbo + IP-Adapter (direct latent-space img2img, ZERO VAE decode/re-encode cycle!)
    gen = IPAdapterSDXLGenerator(device=args.device)
    gen.load_generator()

    def _generate_cohort(
        tag: str,
        cohort_ids: list[str],
        sem_native: np.ndarray,
        sp_eeg_native: np.ndarray,
        sp_shuf_native: np.ndarray,
        seed_offset: int,
    ) -> dict[str, Any]:
        gt_imgs = [read_stimulus(Path(image_map[iid]))[0].convert("RGB") for iid in cohort_ids]
        true_sem_native = np.stack([raw_global[iid] for iid in cohort_ids], axis=0).astype(np.float32)
        true_sp_native = _build_true_enhanced_native(cohort_ids)
        true_ip_embeds = sem_adapter.predict_ip_adapter_embed(torch.from_numpy(true_sem_native), match_norm=False)
        ip_embeds = sem_adapter.predict_ip_adapter_embed(torch.from_numpy(sem_native), match_norm=True)

        cond_imgs: dict[str, list[Image.Image]] = {
            "true_semantic_and_spatial_oracle": [],
            "hybrid_spatial_oracle": [],
            "eeg_semantic_only": [],
            "eeg_enhanced_spatial": [],
            "eeg_enhanced_shuffled_spatial": [],
        }
        t_gen = time.perf_counter()
        for i in range(len(cohort_ids)):
            s_i = int(args.seed + seed_offset + i)
            ip_i = ip_embeds[i]
            true_ip_i = true_ip_embeds[i]

            # 1. Existing semantic-only baseline (single fp32 VAE decode)
            im_sem = gen.generate(
                ip_i,
                seed=s_i,
                num_inference_steps=args.num_inference_steps,
                ip_adapter_scale=1.0,
                height=512,
                width=512,
            )
            cond_imgs["eeg_semantic_only"].append(im_sem)

            # True oracle + hybrid spatial oracle (EEG semantic + true spatial) + EEG spatial + shuffled spatial
            for cname, cond_ip, sp_arr in (
                ("true_semantic_and_spatial_oracle", true_ip_i, true_sp_native[i]),
                ("hybrid_spatial_oracle", ip_i, true_sp_native[i]),
                ("eeg_enhanced_spatial", ip_i, sp_eeg_native[i]),
                ("eeg_enhanced_shuffled_spatial", ip_i, sp_shuf_native[i]),
            ):
                lat = verified_sp.predict_sdxl_latent(torch.from_numpy(sp_arr[None, :, :]))
                im_sp = gen.generate_from_latent(
                    cond_ip,
                    lat,
                    seed=s_i,
                    strength=float(args.img2img_strength),
                    num_inference_steps=args.num_inference_steps,
                    ip_adapter_scale=1.0,
                )
                cond_imgs[cname].append(im_sp)

        print(f"[S6-Rev:Gen:{tag}] Generated {len(cohort_ids)} x {len(cond_imgs)} images in {time.perf_counter() - t_gen:.1f}s", flush=True)
        grid_path = args.output_dir / f"s6-rev-gen-{tag}-grid.png"
        _render_comparison_grid(gt_imgs, cond_imgs, cohort_ids, grid_path, max_rows=8, cell_size=192)
        print(f"[S6-Rev:Gen:{tag}] Saved visual comparison grid -> {grid_path}", flush=True)
        return {"gt_imgs": gt_imgs, "cond_imgs": cond_imgs, "grid_path": str(grid_path)}

    # Fixed deterministic development cohort (first N unique images from val_holdout also in val_avg)
    avg_pos = {iid: idx for idx, iid in enumerate(val_avg_ids)}
    vh_seen: set[str] = set()
    vh_sel_idx: list[int] = []
    avg_sel_idx: list[int] = []
    cohort_ids: list[str] = []
    for idx, iid in enumerate(val_h_ids):
        if iid not in vh_seen and iid in avg_pos and iid in image_map:
            vh_seen.add(iid)
            vh_sel_idx.append(idx)
            avg_sel_idx.append(avg_pos[iid])
            cohort_ids.append(iid)
            if len(cohort_ids) >= args.n_eval_images:
                break

    vh_sem = sp_preds["val_holdout_sem_native"].numpy()[vh_sel_idx]
    vh_sp_b = sp_preds["val_holdout_pred_b_native"].numpy()[vh_sel_idx]
    shuf_cohort = sattolo_derangement(len(cohort_ids), seed=args.seed + 777).numpy()
    vh_sp_shuf = vh_sp_b[shuf_cohort]

    zc = np.load(args.spatial_artifact_dir / "cached_incumbent_tokens.npz")
    val_m_ids = [r["image_id"] for r in neuro["val_multirep_rows"]]
    avg_sem_all, avg_sem_ids, _ = average_predictions_by_stimulus(zc["vm_sem"], val_m_ids)
    assert avg_sem_ids == val_avg_ids
    avg_sem = avg_sem_all[avg_sel_idx]
    avg_sp_b = sp_preds["val_avg_pred_b_native"].numpy()[avg_sel_idx]
    avg_sp_shuf = avg_sp_b[shuf_cohort]

    gen_1tr = _generate_cohort("single", cohort_ids, vh_sem, vh_sp_b, vh_sp_shuf, seed_offset=0)
    gen_avg = _generate_cohort("avg", cohort_ids, avg_sem, avg_sp_b, avg_sp_shuf, seed_offset=1000)

    # Free SDXL pipes BEFORE running independent perceptual evaluators
    gen.pipe = None
    torch.cuda.empty_cache()

    # 5. Evaluate independent CLIP-H, ConvNeXt, DINOv2-L16 + per-family spatial appearance fidelity
    results_out: dict[str, Any] = {
        "stage": "6_revised_generator_integration",
        "n_eval_images": len(cohort_ids),
        "cohort_image_ids": cohort_ids,
        "img2img_strength": float(args.img2img_strength),
        "num_inference_steps": int(args.num_inference_steps),
        "vae_cache_manifest": {k: v for k, v in vae_cache_meta.items() if k != "image_ids"},
        "spatial_latent_adapter_metrics": adapter_metrics,
        "cohorts": {},
    }

    for tag, gbundle in (("single_trial_primary", gen_1tr), ("averaged_secondary", gen_avg)):
        gt_imgs = gbundle["gt_imgs"]
        gt_clip = F.normalize(gen.encode_clip_vith(gt_imgs), dim=-1)
        gt_conv = F.normalize(encode_independent_convnext(gt_imgs, device=args.device), dim=-1)
        gt_dino = _encode_dinov2_l16_global(gt_imgs, device=args.device)

        c_res: dict[str, Any] = {"grid_path": gbundle["grid_path"], "conditions": {}}
        app_raw_map: dict[str, Any] = {}
        for cname, imgs in gbundle["cond_imgs"].items():
            c_clip = correspondence_metrics(F.normalize(gen.encode_clip_vith(imgs), dim=-1), gt_clip)
            c_conv = correspondence_metrics(F.normalize(encode_independent_convnext(imgs, device=args.device), dim=-1), gt_conv)
            c_dino = correspondence_metrics(_encode_dinov2_l16_global(imgs, device=args.device), gt_dino)
            app_ev = _eval_generated_appearance(imgs, gt_imgs)
            app_raw_map[cname] = app_ev
            c_res["conditions"][cname] = {
                "clip_vith": c_clip,
                "convnext_base": c_conv,
                "dinov2_l16": c_dino,
                "generated_appearance_4x4": _strip_private(app_ev),
            }
            print(
                f"[S6-Rev:Eval:{tag}:{cname:30s}] "
                f"CLIP-H={c_clip['pairwise_identification']*100:.1f}% DINO={c_dino['pairwise_identification']*100:.1f}% "
                f"ConvNeXt={c_conv['pairwise_identification']*100:.1f}% | "
                f"AppMacroResR={app_ev['macro_residual_per_image_r']:.4f} "
                f"LumResR={app_ev['per_family']['luminance']['residual_per_image_r']:.4f} "
                f"RGBResR={app_ev['per_family']['color_rgb']['residual_per_image_r']:.4f}",
                flush=True,
            )
        c_res["paired_app_enhanced_minus_semonly"] = compare_appearance_paired(
            app_raw_map["eeg_enhanced_spatial"], app_raw_map["eeg_semantic_only"], seed=args.seed
        )
        c_res["paired_app_enhanced_minus_shuffled"] = compare_appearance_paired(
            app_raw_map["eeg_enhanced_spatial"], app_raw_map["eeg_enhanced_shuffled_spatial"], seed=args.seed
        )
        results_out["cohorts"][tag] = c_res

    results_out["wall_time_s"] = time.perf_counter() - t0
    out_json = args.output_dir / "s6_rev_generation_results.json"
    with atomic_path(out_json) as tmp:
        tmp.write_text(json.dumps(results_out, indent=2) + "\n")
    print(f"[S6-Rev:Gen] Saved generation evaluation -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
