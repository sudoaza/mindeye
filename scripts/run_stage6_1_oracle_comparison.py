#!/usr/bin/env python3
"""Stage 6.1 Section 3: Matched Historical Native RAE Oracle vs Current Stage 6 Pipeline.

Reproduces the historical native RAE-Large oracle (`nyu-visionx/RAE-dinov2-wReg-large-ViTXL-n08`,
revision `de59cdf32cc515014081afcfc3ec24d82605b7fb`, ordered 1024x16x16 patch latents -> native
frozen RAE decoder) on the EXACT 12-image audit cohort alongside:
  1. Original stimulus
  2. Historical native RAE oracle (256x256 deterministic decode)
  3. Current true DINOv2-L16 -> frozen image-only adapter -> SDXL-Turbo oracle (3 seeds)
  4. Current true semantic + true spatial oracle (direct latent img2img, 3 seeds)
  5. Current canonical EEG reconstruction (incumbent avg & 1-trial via CanonicalDINODecoder, 3 seeds)
  (Optional diagnostic in JSON: True Native CLIP -> SDXL-Turbo, never treated as canonical ceiling)

Records exact architectural & preprocessing differences and reports semantic fidelity and
spatial/appearance fidelity separately with 3-seed mean +/- std.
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
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mindseye.cache import atomic_path, sha256_file
from mindseye.datasets.recordings import RecordingManifest
from mindseye.generation.rae_backend import NATIVE_TRANSFORM, read_stimulus
from mindseye.generation.recovery_rae import LARGE_ID, LARGE_REVISION, RecoveryRAE
from mindseye.stage4_gen import IPAdapterSDXLGenerator, correspondence_metrics, render_comparison_grid
from mindseye.stage5_eval import average_predictions_by_stimulus
from mindseye.stage5_gen import (
    LoadedImageOnlyAdapter,
    encode_independent_convnext,
    spatial_appearance_metrics,
)
from mindseye.stage5_targets import extract_meta_dinov2_targets
from mindseye.stage5_ubm import load_stage5_artifact, predict_stage5
from mindseye.stage6_1_dino import CanonicalDINODecoder, save_preview_jpeg
from mindseye.stage6_protocol import (
    compute_backbone_checkpoint_identity,
    verify_tensor_cache_sha256,
)
from mindseye.stage6_revised_spatial import (
    LoadedEnhancedSpatialArtifact,
    evaluate_appearance_by_family,
    extract_appearance_4x4,
)
from safetensors.torch import load_file


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 6.1 matched historical RAE vs current oracle comparison")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--neuro-cache-json", type=Path, required=True)
    p.add_argument("--semantic-artifact-dir", type=Path, required=True)
    p.add_argument("--semantic-adapter-dir", type=Path, required=True)
    p.add_argument("--spatial-artifact-dir", type=Path, required=True)
    p.add_argument("--visual-cache", type=Path, required=True)
    p.add_argument("--annotations-json", type=Path, required=True)
    p.add_argument("--audit-json", type=Path, default=None, help="Existing reconstruction_audit.json to lock exact 12 cohort IDs")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--n-cohort", type=int, default=12)
    p.add_argument("--seeds", type=int, nargs="+", default=[20260501, 20260502, 20260503])
    p.add_argument("--img2img-strength", type=float, default=0.72)
    p.add_argument("--num-inference-steps", type=int, default=4)
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


@torch.no_grad()
def _encode_dinov2_l16_global(images: list[Image.Image], device: str) -> torch.Tensor:
    from torchvision import transforms
    from transformers import AutoImageProcessor, Dinov2Model

    mid = "facebook/dinov2-large"
    proc = AutoImageProcessor.from_pretrained(mid, do_rescale=False)
    model = Dinov2Model.from_pretrained(mid).to(device).eval()
    to_t = transforms.ToTensor()
    feats = []
    for i in range(0, len(images), 32):
        batch = [to_t(im.convert("RGB")).float() for im in images[i : i + 32]]
        inp = proc(images=batch, return_tensors="pt").to(device)
        hs = model(**inp, output_hidden_states=True).hidden_states[16].float()
        feats.append(hs.mean(dim=1).cpu())
    del model
    torch.cuda.empty_cache()
    return torch.cat(feats, dim=0)


def _pixel_fidelity_metrics(gen_images: list[Image.Image], gt_images: list[Image.Image], size: int = 256) -> dict[str, Any]:
    """Compute pixel-level RGB MAE, pixel Pearson r, and global SSIM on matched `size x size` RGB."""
    gen_arr = np.stack(
        [np.asarray(im.convert("RGB").resize((size, size), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0 for im in gen_images],
        axis=0,
    )
    gt_arr = np.stack(
        [np.asarray(im.convert("RGB").resize((size, size), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0 for im in gt_images],
        axis=0,
    )
    maes = np.abs(gen_arr - gt_arr).mean(axis=(1, 2, 3))
    const_maes = np.abs(np.median(gt_arr, axis=(1, 2), keepdims=True) - gt_arr).mean(axis=(1, 2, 3))

    # Per-image pixel Pearson r
    pearsons = []
    ssims = []
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    for i in range(len(gt_arr)):
        g = gen_arr[i].reshape(-1)
        t = gt_arr[i].reshape(-1)
        gc = g - g.mean()
        tc = t - t.mean()
        denom = float(np.linalg.norm(gc) * np.linalg.norm(tc))
        pearsons.append(float(np.dot(gc, tc) / denom) if denom > 1e-12 else 0.0)
        # Windowed 8x8 mean SSIM over luminance
        gl = 0.299 * gen_arr[i, :, :, 0] + 0.587 * gen_arr[i, :, :, 1] + 0.114 * gen_arr[i, :, :, 2]
        tl = 0.299 * gt_arr[i, :, :, 0] + 0.587 * gt_arr[i, :, :, 1] + 0.114 * gt_arr[i, :, :, 2]
        # Reshape into non-overlapping 8x8 patches for fast, deterministic SSIM
        b = 8
        gh = gl.reshape(size // b, b, size // b, b).transpose(0, 2, 1, 3).reshape(-1, b * b)
        th = tl.reshape(size // b, b, size // b, b).transpose(0, 2, 1, 3).reshape(-1, b * b)
        mu_g = gh.mean(axis=1)
        mu_t = th.mean(axis=1)
        var_g = gh.var(axis=1)
        var_t = th.var(axis=1)
        cov = ((gh - mu_g[:, None]) * (th - mu_t[:, None])).mean(axis=1)
        ssim_patch = ((2 * mu_g * mu_t + c1) * (2 * cov + c2)) / (
            (mu_g ** 2 + mu_t ** 2 + c1) * (var_g + var_t + c2)
        )
        ssims.append(float(ssim_patch.mean()))

    return {
        "eval_resolution": size,
        "rgb_mae_mean": float(maes.mean()),
        "rgb_mae_per_image": [float(x) for x in maes],
        "constant_median_mae_mean": float(const_maes.mean()),
        "pixel_pearson_mean": float(np.mean(pearsons)),
        "pixel_pearson_per_image": pearsons,
        "ssim_8x8_mean": float(np.mean(ssims)),
        "ssim_8x8_per_image": ssims,
    }


def _strip_private(d: dict[str, Any]) -> dict[str, Any]:
    return {k: (_strip_private(v) if isinstance(v, dict) else v) for k, v in d.items() if not k.startswith("_")}


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds]
    if 20260501 not in seeds or len(seeds) < 3:
        raise ValueError(f"Must preserve seed 20260501 and include >=3 seeds, got {seeds}")

    # 1. Load & SHA-256 verify caches
    neuro = json.loads(args.neuro_cache_json.read_text())
    neuro_st_path = Path(neuro["safetensors_path"])
    neuro_sha = verify_tensor_cache_sha256(neuro_st_path, neuro.get("tensor_sha256"), label="neuro cache")
    neuro_st = load_file(str(neuro_st_path), device="cpu")
    pos_single = neuro_st["channel_positions_mni_m"].float()
    val_h_x = neuro_st["val_holdout_x"]
    val_m_x = neuro_st["val_multirep_x"]
    val_h_ids = [r["image_id"] for r in neuro["val_holdout_rows"]]
    val_m_ids = [r["image_id"] for r in neuro["val_multirep_rows"]]

    annot_meta = json.loads(args.annotations_json.read_text())
    annot_st_path = args.annotations_json.parent / annot_meta["tensor_file"]
    annot_sha = verify_tensor_cache_sha256(annot_st_path, annot_meta.get("tensor_sha256"), label="annotations cache")
    annot_st = load_file(str(annot_st_path), device="cpu")
    annot_idx = {iid: i for i, iid in enumerate(annot_meta["image_ids"])}
    app_all = annot_st["appearance_4x4"].numpy().astype(np.float32)

    manifest = RecordingManifest.read(args.manifest)
    image_map: dict[str, str] = {}
    for tr in manifest.trials:
        if tr.image_id is not None and tr.image_path is not None:
            image_map.setdefault(tr.image_id, tr.image_path)

    all_ids = sorted(set(image_map) & set(annot_idx))
    raw_global, target_meta = extract_meta_dinov2_targets(
        image_map, all_ids, args.visual_cache, device=args.device, include_spatial=True
    )
    sp4_by_id = target_meta["_spatial_4x4"]

    # Lock EXACT 12-image audit cohort
    if args.audit_json is not None and args.audit_json.is_file():
        cohort_ids = list(json.loads(args.audit_json.read_text())["cohort_image_ids"])[: args.n_cohort]
    else:
        seen: set[str] = set()
        cohort_ids = []
        vm_set = set(val_m_ids)
        for iid in val_h_ids:
            if iid not in seen and iid in vm_set and iid in image_map and iid in sp4_by_id:
                seen.add(iid)
                cohort_ids.append(iid)
                if len(cohort_ids) >= args.n_cohort:
                    break
    print(f"[Oracle] Locked {len(cohort_ids)} cohort IDs: {cohort_ids}", flush=True)

    gt_imgs: list[Image.Image] = []
    gt_hashes: dict[str, str] = {}
    gt_sizes: dict[str, list[int]] = {}
    for iid in cohort_ids:
        im, h = read_stimulus(Path(image_map[iid]))
        gt_imgs.append(im.convert("RGB"))
        gt_hashes[iid] = h
        gt_sizes[iid] = list(im.size)

    # 2. Historical Native RAE-Large Oracle (deterministic pixel decoder from 1024x16x16 patches!)
    print(f"[Oracle] Loading historical native RAE-Large: {LARGE_ID} @ {LARGE_REVISION}", flush=True)
    rae = RecoveryRAE("large", device=args.device)
    rae.load()
    rae_out = rae.extract_rae_latent(gt_imgs)
    rae_tokens = rae_out["tokens"]  # (N, 1024, 16, 16)
    rae_raw = rae.decode_raw(rae_tokens).float().cpu()  # (N, 3, 256, 256)
    rae_clipped_frac = float(((rae_raw < 0.0) | (rae_raw > 1.0)).float().mean().item())
    rae_raw_range = [float(rae_raw.min().item()), float(rae_raw.max().item())]
    rae_imgs = [
        Image.fromarray((rae_raw[i].clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8))
        for i in range(len(gt_imgs))
    ]
    rae_latent_shape = list(rae_tokens.shape)
    del rae, rae_tokens, rae_raw
    torch.cuda.empty_cache()
    print(
        f"[Oracle:RAE] Decoded {len(rae_imgs)} images (shape={rae_latent_shape}, "
        f"raw_range={rae_raw_range[0]:.3f}..{rae_raw_range[1]:.3f}, clipped={rae_clipped_frac*100:.2f}%)",
        flush=True,
    )

    # 3. Canonical EEG predictions from incumbent Stage 5 UBM checkpoint (NO token bypass!)
    ubm_model, sem_scaler, _sem_meta = load_stage5_artifact(args.semantic_artifact_dir, device=args.device)
    backbone_sha = compute_backbone_checkpoint_identity(args.semantic_artifact_dir)
    vh_idx_map = {}
    for idx, iid in enumerate(val_h_ids):
        vh_idx_map.setdefault(iid, idx)
    vh_sel = [vh_idx_map[iid] for iid in cohort_ids]

    _, vh_sem_nat_sub = predict_stage5(
        ubm_model, sem_scaler, val_h_x[vh_sel], pos_single.unsqueeze(0).expand(len(vh_sel), -1, -1), batch_size=64, device=device
    )
    # Multi-rep averaged predictions strictly for cohort images
    vm_cohort_mask = [i for i, iid in enumerate(val_m_ids) if iid in set(cohort_ids)]
    _, vm_sem_nat_sub = predict_stage5(
        ubm_model,
        sem_scaler,
        val_m_x[vm_cohort_mask],
        pos_single.unsqueeze(0).expand(len(vm_cohort_mask), -1, -1),
        batch_size=64,
        device=device,
    )
    vm_sub_ids = [val_m_ids[i] for i in vm_cohort_mask]
    avg_sem_all, avg_ids, _ = average_predictions_by_stimulus(vm_sem_nat_sub, vm_sub_ids)
    avg_pos = {iid: i for i, iid in enumerate(avg_ids)}
    avg_sem_cohort = np.stack([avg_sem_all[avg_pos[iid]] for iid in cohort_ids], axis=0)
    del ubm_model
    torch.cuda.empty_cache()

    # 4. Canonical Frozen Decoder + Spatial Latent Adapter for True Sem+Spatial Oracle
    sem_adapter = LoadedImageOnlyAdapter(args.semantic_adapter_dir, device=args.device)
    sp_artifact = LoadedEnhancedSpatialArtifact(args.spatial_artifact_dir, device=args.device)
    extra_dim = int(sp_artifact.decoder.extra_dim)

    true_cohort_dino = np.stack([raw_global[iid] for iid in cohort_ids], axis=0).astype(np.float32)
    d4 = np.stack([sp4_by_id[iid] for iid in cohort_ids], axis=0).astype(np.float32)
    if extra_dim > 0:
        ap = np.stack([app_all[annot_idx[iid]] for iid in cohort_ids], axis=0).astype(np.float32)
        true_cohort_sp = np.concatenate([d4, ap], axis=-1)
    else:
        true_cohort_sp = d4
    pred_lat_true_sp = sp_artifact.predict_sdxl_latent(torch.from_numpy(true_cohort_sp)).cpu()

    gen = IPAdapterSDXLGenerator(device=args.device)
    gen.load_clip()
    true_clip_raw = gen.encode_clip_vith(gt_imgs)
    true_clip_u = F.normalize(true_clip_raw, dim=-1)
    gen.load_generator()

    canonical_decoder = CanonicalDINODecoder(sem_adapter, gen)
    decoder_param_sha = canonical_decoder.parameter_sha256()

    # Generate all stochastic SDXL conditions across ALL 3 predetermined seeds!
    steps = int(args.num_inference_steps)
    strength = float(args.img2img_strength)
    ip_true_dino = canonical_decoder.dino_to_ip_embed(true_cohort_dino, match_norm=False, apply_calibrator=False)

    stochastic_keys = (
        "true_dino_adapter_oracle",
        "true_sem_plus_true_sp_oracle",
        "canonical_eeg_avg",
        "canonical_eeg_1tr",
        "diagnostic_true_native_clip",
    )
    imgs_by_seed: dict[int, dict[str, list[Image.Image]]] = {s: {} for s in seeds}
    t_gen = time.perf_counter()
    for s in seeds:
        imgs_by_seed[s]["true_dino_adapter_oracle"] = canonical_decoder.decode_ground_truth_oracle(
            true_cohort_dino, source_tag="ground_truth_dino", seed=s, num_inference_steps=steps, ip_adapter_scale=1.0
        )
        imgs_by_seed[s]["true_sem_plus_true_sp_oracle"] = [
            gen.generate_from_latent(
                ip_true_dino[i], pred_lat_true_sp[i], seed=s, strength=strength, num_inference_steps=steps
            )
            for i in range(len(cohort_ids))
        ]
        imgs_by_seed[s]["canonical_eeg_avg"] = canonical_decoder.decode_from_dino(
            avg_sem_cohort, seed=s, match_norm=True, apply_calibrator=False, num_inference_steps=steps, ip_adapter_scale=1.0
        )
        imgs_by_seed[s]["canonical_eeg_1tr"] = canonical_decoder.decode_from_dino(
            vh_sem_nat_sub, seed=s, match_norm=True, apply_calibrator=False, num_inference_steps=steps, ip_adapter_scale=1.0
        )
        # Optional diagnostic only (NOT canonical ceiling)
        imgs_by_seed[s]["diagnostic_true_native_clip"] = [
            gen.generate(true_clip_raw[i], seed=s, num_inference_steps=steps, ip_adapter_scale=1.0)
            for i in range(len(cohort_ids))
        ]
    print(f"[Oracle:Gen] Generated {len(seeds)} seeds x {len(stochastic_keys)} conditions x {len(cohort_ids)} imgs in {time.perf_counter()-t_gen:.1f}s", flush=True)

    # Free SDXL UNet/VAE before scoring with ConvNeXt + DINOv2
    gen.pipe = None
    torch.cuda.empty_cache()

    # 5. Evaluate semantic fidelity AND spatial/appearance fidelity SEPARATELY!
    gt_conv = F.normalize(encode_independent_convnext(gt_imgs, device=args.device), dim=-1)
    gt_dino_ev = F.normalize(_encode_dinov2_l16_global(gt_imgs, device=args.device), dim=-1)
    gt_app4 = np.stack([extract_appearance_4x4(im) for im in gt_imgs], axis=0)

    def _score_images(imgs: list[Image.Image]) -> dict[str, Any]:
        c_dino = correspondence_metrics(F.normalize(_encode_dinov2_l16_global(imgs, device=args.device), dim=-1), gt_dino_ev)
        c_conv = correspondence_metrics(F.normalize(encode_independent_convnext(imgs, device=args.device), dim=-1), gt_conv)
        c_clip = correspondence_metrics(F.normalize(gen.encode_clip_vith(imgs), dim=-1), true_clip_u)
        gen_app4 = np.stack([extract_appearance_4x4(im) for im in imgs], axis=0)
        app4 = _strip_private(evaluate_appearance_by_family(gen_app4, gt_app4, return_per_image=False))
        sp_pix = spatial_appearance_metrics(imgs, gt_imgs)
        pix = _pixel_fidelity_metrics(imgs, gt_imgs, size=256)
        return {
            "semantic_fidelity": {
                "dinov2_l16": c_dino,
                "convnext_base": c_conv,
                "clip_vith_secondary": c_clip,
            },
            "spatial_and_appearance_fidelity": {
                "appearance_4x4_macro_residual_r": app4["macro_residual_per_image_r"],
                "appearance_4x4_macro_raw_r": app4["macro_raw_per_image_r"],
                "appearance_4x4_macro_cell_r2": app4["macro_cell_r2"],
                "appearance_4x4_per_family": app4["per_family"],
                "pixel_rgb_mae": pix["rgb_mae_mean"],
                "pixel_pearson_r": pix["pixel_pearson_mean"],
                "ssim_8x8": pix["ssim_8x8_mean"],
                "luminance_corr": sp_pix["luminance"]["mean_corr"],
                "rgb_corr": sp_pix["rgb"]["mean_corr"],
                "sobel_edge_corr": sp_pix["sobel_edge"]["mean_corr"],
                "coarse_4x4_layout_corr": sp_pix["coarse_4x4_layout"]["mean_corr"],
            },
        }

    metrics: dict[str, Any] = {}
    # Deterministic RAE oracle (seed-invariant)
    rae_score = _score_images(rae_imgs)
    metrics["historical_rae_oracle"] = {
        "deterministic": True,
        "rae_raw_range": rae_raw_range,
        "rae_clipped_fraction": rae_clipped_frac,
        "rae_latent_shape": rae_latent_shape,
        "per_seed": {"deterministic": rae_score},
        "summary": _summarize_single(rae_score),
    }

    for key in stochastic_keys:
        per_seed = {str(s): _score_images(imgs_by_seed[s][key]) for s in seeds}
        metrics[key] = {
            "deterministic": False,
            "seeds": seeds,
            "per_seed": per_seed,
            "summary_3seed": _summarize_multi_seed(list(per_seed.values())),
        }

    # Print concise table
    print("\n=== Matched Oracle Comparison (N=12 Cohort; Semantic vs Spatial/Appearance Fidelity) ===", flush=True)
    for key in ("historical_rae_oracle", *stochastic_keys):
        sm = metrics[key].get("summary_3seed") or metrics[key]["summary"]
        print(
            f"  {key:32s} | SEM: DINO={sm['dino_pair']*100:5.1f}% (cos {sm['dino_cos']:.3f}) "
            f"CNX={sm['cnx_pair']*100:5.1f}% (cos {sm['cnx_cos']:.3f}) CLIP={sm['clip_pair']*100:5.1f}% | "
            f"SPATIAL: PixR={sm['pixel_pearson_r']:.3f} SSIM={sm['ssim_8x8']:.3f} MAE={sm['pixel_rgb_mae']:.3f} "
            f"AppResR={sm['app_macro_res_r']:.3f} 4x4RGB={sm['coarse_4x4_layout_corr']:.3f}",
            flush=True,
        )

    # 6. Render Matched Oracle Grid (seed 20260501) + Compact JPEG Preview
    primary_seed = 20260501
    row_order: list[tuple[str, str]] = [
        ("gt", "1. Original Stimulus"),
        ("historical_rae_oracle", "2. Historical Native RAE Oracle (1024x16x16)"),
        ("true_dino_adapter_oracle", "3. True DINOv2-L16 -> Adapter -> SDXL"),
        ("true_sem_plus_true_sp_oracle", "4. True Sem + True Spatial (Direct Latent)"),
        ("canonical_eeg_avg", "5a. Canonical EEG Avg -> DINO -> SDXL"),
        ("canonical_eeg_1tr", "5b. Canonical EEG 1-Trial -> DINO -> SDXL"),
    ]
    grid_imgs: dict[str, list[Image.Image]] = {
        "gt": gt_imgs,
        "historical_rae_oracle": rae_imgs,
        "true_dino_adapter_oracle": imgs_by_seed[primary_seed]["true_dino_adapter_oracle"],
        "true_sem_plus_true_sp_oracle": imgs_by_seed[primary_seed]["true_sem_plus_true_sp_oracle"],
        "canonical_eeg_avg": imgs_by_seed[primary_seed]["canonical_eeg_avg"],
        "canonical_eeg_1tr": imgs_by_seed[primary_seed]["canonical_eeg_1tr"],
    }
    row_subtitles = {"gt": f"N={len(cohort_ids)}, primary seed={primary_seed} (3-seed metrics)"}
    for key, _lbl in row_order[1:]:
        sm = metrics[key].get("summary_3seed") or metrics[key]["summary"]
        row_subtitles[key] = (
            f"DINO {sm['dino_pair']*100:.0f}% | CNX {sm['cnx_pair']*100:.0f}% | "
            f"SSIM {sm['ssim_8x8']:.2f} | AppR {sm['app_macro_res_r']:.2f}"
        )

    col_labels = [iid.split("_")[0][:15] for iid in cohort_ids]
    grid_png = args.output_dir / "stage6_1-matched-oracle-grid.png"
    grid_jpg = args.output_dir / "stage6_1-matched-oracle-grid-preview.jpg"
    render_comparison_grid(
        row_order,
        grid_imgs,
        col_labels,
        out_path=grid_png,
        title=f"Stage 6.1 Matched Oracle Comparison (N={len(cohort_ids)}, seed={primary_seed}; Historical RAE vs Current DINOv2-L16)",
        row_subtitles=row_subtitles,
        cell_size=160,
    )
    save_preview_jpeg(grid_png, grid_jpg, max_width=1800, quality=85)

    # Explicit architectural & preprocessing difference ledger
    architecture_comparison = {
        "historical_rae_oracle": {
            "model_id": LARGE_ID,
            "revision": LARGE_REVISION,
            "encoder": "DINOv2-Large WITH 4 register tokens",
            "encoder_layer": "final hidden state (layer 24)",
            "token_aggregation": "ordered 16x16 spatial patch tokens (CLS + 4 registers dropped) -> 1024x16x16 = 262,144 values",
            "input_crop_and_resize": NATIVE_TRANSFORM,
            "normalization": "checkpoint encoder_mean/std + checkpoint _latents_mean/_latents_std",
            "decoder": "deterministic native frozen RAE ViT-XL pixel decoder (256x256)",
            "output_resolution": [256, 256],
            "behavior": "faithfully reconstructs image identity, layout, colors & structure",
        },
        "current_true_dino_adapter_sdxl": {
            "model_id": "facebook/dinov2-large",
            "revision": "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c",
            "encoder": "DINOv2-Large WITHOUT register tokens",
            "encoder_layer": "layer 16 (fraction 2/3 of 24 blocks)",
            "token_aggregation": "global mean over all 257 tokens (CLS + 256 patches) -> 1,024 values (256x smaller than RAE)",
            "input_crop_and_resize": "Resize(shortest_edge=256, bicubic) -> CenterCrop(224x224)",
            "normalization": "ImageNet mean/std input; adapter train-only z-score (x - mu) / sd",
            "decoder": "frozen ImageOnlyAdapter (DINO->CLIP ViT-H-14) -> stochastic SDXL-Turbo + IP-Adapter (steps=4, guidance=0.0)",
            "output_resolution": [512, 512],
            "behavior": "generates semantically consistent interpretation; discards fine spatial layout",
        },
        "current_true_sem_plus_true_spatial": {
            "semantic_input": "1,024-d global DINOv2-L16 mean -> frozen ImageOnlyAdapter",
            "spatial_input": "4x4 average-pooled DINOv2-L16 patch grid (16x1024 = 16,384 values, 16x smaller than RAE) -> SpatialLatentAdapter -> 4x64x64 SDXL VAE latent",
            "decoder": "direct latent img2img (strength=0.72, steps=4, fp32 single VAE decode, NO VAE round-trip)",
            "output_resolution": [512, 512],
        },
    }

    report = {
        "stage": "6.1_oracle_comparison",
        "n_cohort": len(cohort_ids),
        "cohort_image_ids": cohort_ids,
        "cohort_source_sha256": gt_hashes,
        "cohort_source_sizes": gt_sizes,
        "seeds": seeds,
        "primary_grid_seed": primary_seed,
        "img2img_strength": strength,
        "num_inference_steps": steps,
        "verified_hashes": {
            "neuro_cache_sha256": neuro_sha,
            "annotations_sha256": annot_sha,
            "backbone_checkpoint_sha256": backbone_sha,
            "frozen_canonical_decoder_sha256": decoder_param_sha,
        },
        "architecture_and_preprocessing_differences": architecture_comparison,
        "metrics": metrics,
        "grid_png": str(grid_png),
        "grid_preview_jpg": str(grid_jpg),
        "wall_time_s": time.perf_counter() - t0,
    }
    out_json = args.output_dir / "stage6_1_oracle_comparison.json"
    with atomic_path(out_json) as tmp:
        tmp.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[Oracle] Done -> {out_json} & {grid_jpg}", flush=True)


def _summarize_single(s: dict[str, Any]) -> dict[str, float]:
    sem = s["semantic_fidelity"]
    sp = s["spatial_and_appearance_fidelity"]
    return {
        "dino_pair": float(sem["dinov2_l16"]["pairwise_identification"]),
        "dino_cos": float(sem["dinov2_l16"]["mean_cosine"]),
        "cnx_pair": float(sem["convnext_base"]["pairwise_identification"]),
        "cnx_cos": float(sem["convnext_base"]["mean_cosine"]),
        "clip_pair": float(sem["clip_vith_secondary"]["pairwise_identification"]),
        "clip_cos": float(sem["clip_vith_secondary"]["mean_cosine"]),
        "app_macro_res_r": float(sp["appearance_4x4_macro_residual_r"]),
        "pixel_rgb_mae": float(sp["pixel_rgb_mae"]),
        "pixel_pearson_r": float(sp["pixel_pearson_r"]),
        "ssim_8x8": float(sp["ssim_8x8"]),
        "luminance_corr": float(sp["luminance_corr"]),
        "rgb_corr": float(sp["rgb_corr"]),
        "sobel_edge_corr": float(sp["sobel_edge_corr"]),
        "coarse_4x4_layout_corr": float(sp["coarse_4x4_layout_corr"]),
    }


def _summarize_multi_seed(seed_scores: list[dict[str, Any]]) -> dict[str, float]:
    flat = [_summarize_single(s) for s in seed_scores]
    out: dict[str, float] = {}
    for k in flat[0]:
        vals = np.asarray([d[k] for d in flat], dtype=np.float64)
        out[k] = float(vals.mean())
        out[f"{k}_std"] = float(vals.std(ddof=0))
    return out


if __name__ == "__main__":
    main()
