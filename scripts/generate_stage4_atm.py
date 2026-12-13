#!/usr/bin/env python3
"""P4: Complete the ATM development positive-control generation experiment.

Uses the existing audited ATM checkpoint (`/workspace/things-eeg2/atm-dev-40/best.pt`) and
SDXL-Turbo + ViT-H-14 IP-Adapter (`h94/IP-Adapter`) with matched seeds and sampling
parameters. Does NOT retrain ATM and keeps the official test partition closed.

Compares on a fixed development validation cohort:
- original: ground-truth stimulus
- oracle_true_vith: true ViT-H-14 embedding from IP-Adapter's vision encoder (ceiling check)
- oracle_atm_feature: true audited `atm-train.pt` feature rescaled to IP-Adapter ViT-H norm
- eeg_single: single-presentation ATM EEG prediction (from held-out ses-04/run-05)
- eeg_averaged: repeat-averaged ATM EEG prediction (all validation repeats of that image)
- shuffled_eeg: Sattolo-deranged averaged ATM EEG prediction
- random_embed: Gaussian control matched to averaged EEG mean/std
- unconditional: SDXL-Turbo with ip_adapter_scale=0.0
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_occipital_resolution import sattolo_derangement
from train_atm_dev import Epochs, atm_model
from mindseye.cache import sha256_file, write_json
from mindseye.datasets.things_eeg2 import stimulus_index
from mindseye.generation.rae_backend import read_stimulus
from mindseye.generation.recovery_rae import RecoveryRAE
from mindseye.stage4_gen import (
    IPAdapterSDXLGenerator,
    render_comparison_grid,
    score_generation_conditions,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--things-root", type=Path, required=True)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--atm-root", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--out-grid", type=Path, required=True)
    p.add_argument("--n-eval", type=int, default=32, help="fixed development images for quantitative scoring")
    p.add_argument("--n-grid", type=int, default=8, help="first N images displayed in the inspection grid")
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--seed", type=int, default=20261212)
    args = p.parse_args()

    device = torch.device("cuda")
    protocol = json.loads((args.data / "protocol.json").read_text())
    if protocol["official_test_opened"] or protocol["source_sha256"] != sha256_file(args.manifest):
        raise ValueError("ATM epoch protocol does not match development manifest")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if ckpt["protocol"] != protocol or ckpt["features_sha256"] != sha256_file(args.features):
        raise ValueError("ATM checkpoint does not match audited training inputs")

    atm_features = torch.load(args.features, map_location="cpu", weights_only=True)["img_features"].float()
    val_ds = Epochs(args.data, "val")
    val_meta = [json.loads(line) for line in (args.data / "val.jsonl").open()]
    if len(val_meta) != len(val_ds):
        raise ValueError("val.jsonl and val.npy length mismatch")

    model = atm_model(args.atm_root).to(device).eval()
    model.load_state_dict(ckpt["model"], strict=True)

    # Predict on all validation epochs once.
    loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)
    all_preds = []
    with torch.inference_mode():
        for eeg, _ in loader:
            pred = model(eeg.to(device), torch.ones(len(eeg), dtype=torch.long, device=device))
            all_preds.append(pred.float().cpu())
    all_preds = torch.cat(all_preds, dim=0)
    del model
    torch.cuda.empty_cache()

    # Group validation presentations by image_id; prefer images with a ses-04/task-train_run-05
    # presentation (so single-presentation matches the recording-disjoint holdout!) and >= 4 repeats.
    by_image = defaultdict(list)
    for idx, meta in enumerate(val_meta):
        by_image[meta["image_id"]].append((idx, meta))
    stimuli = stimulus_index(args.things_root, include_official_test=False)

    eligible_ids = []
    for image_id, entries in sorted(by_image.items()):
        has_holdout = any("ses-04" in str(m.get("recording_id", "")) and "run-05" in str(m.get("recording_id", ""))
                          for _, m in entries)
        if has_holdout and len(entries) >= 4 and image_id in stimuli:
            eligible_ids.append(image_id)
    if len(eligible_ids) < args.n_eval:
        eligible_ids = [i for i in sorted(by_image) if i in stimuli]

    # Deterministic, non-cherry-picked selection across sorted eligible validation IDs via fixed stride.
    stride = max(1, len(eligible_ids) // args.n_eval)
    chosen_ids = [eligible_ids[(i * stride) % len(eligible_ids)] for i in range(args.n_eval)]
    # Ensure uniqueness
    chosen_ids = list(dict.fromkeys(chosen_ids))[:args.n_eval]

    originals = []
    col_labels = []
    single_preds, avg_preds, true_atm_feats = [], [], []
    repeat_counts = []
    for image_id in chosen_ids:
        stim = stimuli[image_id]
        im, _ = read_stimulus(args.things_root / stim.image_file)
        originals.append(im)
        concept = Path(stim.image_file).parent.name.split("_", 1)[-1][:14]
        col_labels.append(f"{concept}\n({image_id[-5:]})")
        entries = by_image[image_id]
        # Single presentation: specifically from ses-04/run-05 if present, else first sorted.
        single_idx = next(
            (idx for idx, m in entries if "ses-04" in str(m.get("recording_id", "")) and "run-05" in str(m.get("recording_id", ""))),
            entries[0][0],
        )
        all_idx = [idx for idx, _ in entries]
        feat_idx = int(entries[0][1]["feature_index"])
        single_preds.append(all_preds[single_idx])
        avg_preds.append(all_preds[all_idx].mean(0))
        true_atm_feats.append(atm_features[feat_idx])
        repeat_counts.append(len(all_idx))

    single_preds = torch.stack(single_preds)
    avg_preds = torch.stack(avg_preds)
    true_atm_feats = torch.stack(true_atm_feats)

    # Calibrate embedding scale to match IP-Adapter's native ViT-H-14 vision encoder norm
    # using training-split images ONLY (never validation images!).
    train_meta = [json.loads(line) for line in (args.data / "train.jsonl").open()]
    seen_train_imgs = list(dict.fromkeys(m["image_id"] for m in train_meta if m["image_id"] in stimuli))[:64]
    train_pil = [read_stimulus(args.things_root / stimuli[i].image_file)[0] for i in seen_train_imgs]

    gen = IPAdapterSDXLGenerator(device="cuda", dtype=torch.float16)
    train_vith = gen.encode_clip_vith(train_pil)
    target_norm = float(train_vith.norm(dim=-1).mean().item())
    # Verify alignment between atm-train.pt features and h94/IP-Adapter ViT-H-14 on training images.
    train_feat_idx = [int(next(m["feature_index"] for m in train_meta if m["image_id"] == i)) for i in seen_train_imgs]
    atm_train_sub = atm_features[train_feat_idx]
    atm_vs_ip_cos = float((F.normalize(train_vith, dim=-1) * F.normalize(atm_train_sub, dim=-1)).sum(-1).mean().item())
    print(f"[P4 ATM] IP-Adapter ViT-H train mean norm={target_norm:.3f}, cos(IP-Adapter ViT-H, atm-train.pt)={atm_vs_ip_cos:.4f}", flush=True)

    # Oracle embeddings for chosen validation images
    true_vith = gen.encode_clip_vith(originals)

    def scale_unit(x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x, dim=-1) * target_norm

    perm = sattolo_derangement(len(chosen_ids), seed=args.seed)
    rng = torch.Generator().manual_seed(args.seed)
    rand_raw = torch.randn(avg_preds.shape, generator=rng) * avg_preds.std() + avg_preds.mean()

    cond_embeds = {
        "oracle_true_vith": true_vith,
        "oracle_atm_feature": scale_unit(true_atm_feats),
        "eeg_single": scale_unit(single_preds),
        "eeg_averaged": scale_unit(avg_preds),
        "shuffled_eeg": scale_unit(avg_preds[perm]),
        "random_embed": scale_unit(rand_raw),
        "unconditional": None,
    }

    generated = {name: [] for name in cond_embeds}
    for idx in range(len(chosen_ids)):
        img_seed = args.seed + idx
        for name, emb_bank in cond_embeds.items():
            emb = None if emb_bank is None else emb_bank[idx]
            scale = 0.0 if emb is None else 1.0
            generated[name].append(gen.generate(emb, seed=img_seed, num_inference_steps=args.steps, ip_adapter_scale=scale))
        if (idx + 1) % 8 == 0 or idx + 1 == len(chosen_ids):
            print(f"[P4 ATM] generated {idx + 1}/{len(chosen_ids)} images x {len(cond_embeds)} conditions", flush=True)

    rae = RecoveryRAE("large", device="cuda")
    scores = score_generation_conditions(originals, generated, generator=gen, rae=rae)
    del rae
    torch.cuda.empty_cache()

    row_order = [
        ("original", "Original"),
        ("oracle_true_vith", "Oracle\n(True ViT-H)"),
        ("oracle_atm_feature", "Oracle\n(ATM CLIP)"),
        ("eeg_averaged", "ATM EEG\n(Averaged)"),
        ("eeg_single", "ATM EEG\n(Single)"),
        ("shuffled_eeg", "Shuffled\nEEG"),
        ("random_embed", "Random\nEmbed"),
        ("unconditional", "Uncond\nSDXL-Turbo"),
    ]
    row_subtitles = {}
    for key, _ in row_order:
        if key in scores:
            c_cos = scores[key]["clip_vith"]["mean_cosine"]
            r_cos = scores[key]["large_rae"]["mean_cosine"]
            p_clip = scores[key]["clip_vith"]["pairwise_identification"] * 100
            row_subtitles[key] = f"CLIP={c_cos:.3f} ({p_clip:.0f}%)\nRAE={r_cos:.3f}"

    grid_images = {"original": originals[:args.n_grid], **{k: v[:args.n_grid] for k, v in generated.items()}}
    render_comparison_grid(
        row_order, grid_images, col_labels[:args.n_grid],
        out_path=args.out_grid,
        title=f"P4 ATM Positive Control (sub-01, epoch {ckpt['epoch']}, SDXL-Turbo + IP-Adapter ViT-H, {args.steps} steps, n={len(chosen_ids)} scored)",
        row_subtitles=row_subtitles,
    )

    write_json(args.out_json, {
        "schema": 1, "official_test_opened": False,
        "experiment": "P4 ATM development positive control image generation",
        "checkpoint": str(args.checkpoint), "checkpoint_epoch": int(ckpt["epoch"]),
        "generator": "stabilityai/sdxl-turbo + h94/IP-Adapter (ip-adapter_sdxl_vit-h.safetensors)",
        "steps": args.steps, "seed": args.seed, "n_eval": len(chosen_ids), "n_grid": args.n_grid,
        "chosen_image_ids": chosen_ids, "repeat_counts": repeat_counts,
        "train_vith_target_norm": target_norm,
        "train_cos_ip_adapter_vith_vs_atm_pt": atm_vs_ip_cos,
        "grid_path": str(args.out_grid),
        "metrics": scores,
    })
    print("[P4 ATM] DONE:", args.out_json, args.out_grid, flush=True)


if __name__ == "__main__":
    main()
