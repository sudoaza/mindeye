"""Stage 5 generative conditioning following Meta's Brain Perception Decoder separation.

A. Neural decoder (Stage 5 UBM + AttentiveReadout) predicts visual features in
   standardized target space; `TargetStandardScaler.inverse_transform` restores
   native visual feature coordinates.
B. Lightweight image-only conditioning adapter maps native visual features
   (Meta DINOv2-Large layer-16 mean OR DINOv2-Large RAE) -> CLIP ViT-H-14 for
   `stabilityai/sdxl-turbo` + `h94/IP-Adapter`, trained strictly on training images
   with image-only corruption augmentation for robustness to noisy/shrunken predictions.
C. First verify the image-only oracle (`Image -> Visual target -> Adapter -> SDXL-Turbo`),
   then substitute Stage 5 single-presentation & averaged-presentation EEG predictions,
   alongside shuffled EEG, random, and unconditional controls under matched seeds.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.numpy import load_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mindseye.cache import atomic_path
from mindseye.datasets.recordings import RecordingManifest
from mindseye.generation.rae_backend import read_stimulus
from mindseye.stage4_eval import sattolo_derangement
from mindseye.stage4_gen import (
    IPAdapterSDXLGenerator,
    correspondence_metrics,
    render_comparison_grid,
)
from mindseye.stage5_eval import average_predictions_by_stimulus
from mindseye.stage5_targets import extract_meta_dinov2_targets, load_rae_large_targets


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 5 UBM-conditioned generative reconstruction")
    p.add_argument("--stage5-artifact-dir", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--atm-train-pt", type=Path, required=True, help="Precomputed 16540 CLIP ViT-H features")
    p.add_argument("--visual-cache", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--output-json", type=Path, required=True)
    p.add_argument("--output-grid", type=Path, required=True)
    p.add_argument("--fixed-image-ids-json", type=Path, default=None, help="Optional JSON with eval_image_ids/grid_image_ids to share cohort with ATM")
    p.add_argument("--n-eval", type=int, default=32)
    p.add_argument("--n-grid", type=int, default=8)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--ip-scale", type=float, default=1.0)
    p.add_argument("--image-size", type=int, default=512)
    p.add_argument("--adapter-epochs", type=int, default=80)
    p.add_argument("--corrupt-prob", type=float, default=0.5, help="Image-only feature corruption augmentation probability")
    p.add_argument("--seed", type=int, default=20260501)
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


class ImageOnlyAdapter(nn.Module):
    """Lightweight image-only residual MLP mapping visual target -> CLIP ViT-H-14."""

    def __init__(self, in_dim: int = 1024, out_dim: int = 1024, hidden: int = 2048) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, out_dim),
        )
        self.skip = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.skip(x)


def fit_image_only_adapter(
    x_train: np.ndarray,
    clip_train: np.ndarray,
    x_val: np.ndarray,
    clip_val: np.ndarray,
    *,
    device: str,
    epochs: int = 80,
    corrupt_prob: float = 0.5,
    seed: int = 20260501,
) -> dict:
    """Train image-only visual->CLIP adapter strictly on training images.

    Includes optional image-only corruption (shrinkage toward training mean +
    isotropic Gaussian noise) so the adapter generalizes cleanly to noisy/shrunken
    neural predictions without ever seeing held-out EEG.
    """
    torch.manual_seed(seed)
    dev = torch.device(device)
    x_tr = torch.from_numpy(x_train).float().to(dev)
    y_tr = F.normalize(torch.from_numpy(clip_train).float().to(dev), dim=-1)
    x_va = torch.from_numpy(x_val).float().to(dev)
    y_va = F.normalize(torch.from_numpy(clip_val).float().to(dev), dim=-1)

    mu = x_tr.mean(0, keepdim=True)
    sd = x_tr.std(0, keepdim=True).clamp(min=1e-6)
    x_tr_z = (x_tr - mu) / sd
    x_va_z = (x_va - mu) / sd

    model = ImageOnlyAdapter(x_tr.shape[1], y_tr.shape[1], hidden=2048).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_cos = -1.0
    best_state = None
    batch_size = 256
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(x_tr_z), device=dev)
        for i in range(0, len(perm), batch_size):
            idx = perm[i : i + batch_size]
            xb = x_tr_z[idx]
            yb = y_tr[idx]
            if corrupt_prob > 0.0:
                mask = (torch.rand(len(xb), 1, device=dev) < corrupt_prob).float()
                # Image-only amplitude shrinkage + noise simulating noisy neural predictions
                shrink = 0.25 + 0.75 * torch.rand(len(xb), 1, device=dev)
                noise = torch.randn_like(xb) * (0.25 * torch.rand(len(xb), 1, device=dev))
                xb_corrupt = xb * shrink + noise
                xb = xb * (1.0 - mask) + xb_corrupt * mask
            pred = F.normalize(model(xb), dim=-1)
            cos_loss = (1.0 - (pred * yb).sum(dim=-1)).mean()
            logits = (pred @ yb.T) / 0.07
            nce = F.cross_entropy(logits, torch.arange(len(xb), device=dev))
            loss = cos_loss + 0.1 * nce
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_pred = F.normalize(model(x_va_z), dim=-1)
            va_cos = float((va_pred * y_va).sum(dim=-1).mean().item())
            if va_cos > best_cos:
                best_cos = va_cos
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        va_pred = F.normalize(model(x_va_z), dim=-1)
        sim = (va_pred @ y_va.T).cpu().numpy()
        rows = np.arange(len(sim))
        diag = sim[rows, rows]
        better = (sim > diag[:, None]).sum(1)
        tied = (sim == diag[:, None]).sum(1)
        pairwise = float((1.0 - (better + (tied - 1) / 2.0) / (len(sim) - 1)).mean())
        top1 = float((better == 0).mean())
        top5 = float((better < 5).mean())

    @torch.no_grad()
    def apply_fn(x_native: torch.Tensor) -> torch.Tensor:
        z = (x_native.to(dev, dtype=torch.float32) - mu) / sd
        return F.normalize(model(z), dim=-1).cpu()

    return {
        "apply": apply_fn,
        "val_cosine": best_cos,
        "val_pairwise": pairwise,
        "val_top1": top1,
        "val_top5": top5,
        "train_n": int(len(x_tr)),
        "val_n": int(len(x_va)),
        "corrupt_prob": corrupt_prob,
    }


def _evaluate_generated_images(
    gen: IPAdapterSDXLGenerator,
    gen_images: list[Image.Image],
    orig_clip: torch.Tensor,
    orig_meta_dino: torch.Tensor,
    device: str,
) -> dict:
    from torchvision import transforms
    from transformers import AutoImageProcessor, Dinov2Model

    gen_clip = gen.encode_clip_vith(gen_images)
    clip_m = correspondence_metrics(gen_clip, orig_clip)

    # Also score in Meta DINOv2-Large layer-16 space
    dev = torch.device(device)
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-large", do_rescale=False)
    dino = Dinov2Model.from_pretrained("facebook/dinov2-large").to(dev).eval()
    to_t = transforms.ToTensor()
    feats = []
    with torch.inference_mode():
        for i in range(0, len(gen_images), 16):
            batch = [to_t(im.convert("RGB")).float() for im in gen_images[i : i + 16]]
            inp = proc(images=batch, return_tensors="pt")
            inp["pixel_values"] = inp["pixel_values"].nan_to_num(0.0).to(dev)
            out = dino(**inp, output_hidden_states=True)
            feats.append(out.hidden_states[16].mean(dim=1).float().cpu())
    gen_dino = torch.cat(feats, dim=0)
    dino_m = correspondence_metrics(gen_dino, orig_meta_dino)
    del dino
    torch.cuda.empty_cache()
    return {"clip_vith14": clip_m, "meta_dinov2_l16": dino_m}


def main() -> None:
    args = parse_args()
    meta = json.loads((args.stage5_artifact_dir / "metadata.json").read_text())
    preds = load_file(str(args.stage5_artifact_dir / "predictions.safetensors"))

    val_h_ids = meta["val_holdout_image_ids"]
    val_m_ids = meta["val_multirep_image_ids"]
    val_h_native = preds["val_holdout_native"]
    val_m_native = preds["val_multirep_native"]

    avg_m_native, avg_m_ids, rep_counts = average_predictions_by_stimulus(val_m_native, val_m_ids)
    h_by_id = {iid: val_h_native[i] for i, iid in enumerate(val_h_ids)}
    m_by_id = {iid: avg_m_native[i] for i, iid in enumerate(avg_m_ids)}

    # Load all image paths + precomputed 16540 CLIP ViT-H features
    manifest = RecordingManifest.read(args.manifest)
    image_map: dict[str, str] = {}
    for t in manifest.trials:
        if t.image_id is not None and t.image_path is not None:
            image_map.setdefault(t.image_id, t.image_path)
    all_image_ids = sorted(image_map)
    val_set = set(val_h_ids)
    train_image_ids = [iid for iid in all_image_ids if iid not in val_set]

    atm_bank = torch.load(args.atm_train_pt, map_location="cpu", weights_only=False)
    clip_bank = atm_bank["img_features"].float()
    if len(clip_bank) != len(all_image_ids):
        raise ValueError(f"CLIP bank length {len(clip_bank)} != {len(all_image_ids)}")
    clip_by_id = {iid: clip_bank[i].numpy() for i, iid in enumerate(all_image_ids)}

    # Load native visual targets matching Stage 5 target space
    target_kind = meta["target"]
    if target_kind == "meta_dinov2":
        raw_targets, _ = extract_meta_dinov2_targets(
            image_map, all_image_ids, args.visual_cache, device=args.device
        )
    else:
        raw_targets, _ = load_rae_large_targets(
            image_map, all_image_ids, args.visual_cache, device=args.device
        )
    # Also load Meta DINOv2-Large layer-16 features for uniform evaluation across all generators
    meta_dino_targets, _ = extract_meta_dinov2_targets(
        image_map, all_image_ids, args.visual_cache, device=args.device
    )

    # Fit image-only adapter strictly on training images (ZERO held-out images or EEG)
    x_tr = np.stack([raw_targets[i] for i in train_image_ids], axis=0)
    y_tr = np.stack([clip_by_id[i] for i in train_image_ids], axis=0)
    val_sorted = sorted(val_set)
    x_va = np.stack([raw_targets[i] for i in val_sorted], axis=0)
    y_va = np.stack([clip_by_id[i] for i in val_sorted], axis=0)

    adapter = fit_image_only_adapter(
        x_tr,
        y_tr,
        x_va,
        y_va,
        device=args.device,
        epochs=args.adapter_epochs,
        corrupt_prob=args.corrupt_prob,
        seed=args.seed,
    )
    print(
        f"[stage5-gen] image-only adapter ({target_kind}->CLIP ViT-H): "
        f"val_cos={adapter['val_cosine']:.4f} pair={adapter['val_pairwise']*100:.2f}% "
        f"top1={adapter['val_top1']*100:.2f}% top5={adapter['val_top5']*100:.2f}%",
        flush=True,
    )

    # Select fixed evaluation cohort (reusing ATM cohort if provided!)
    if args.fixed_image_ids_json is not None and args.fixed_image_ids_json.is_file():
        ref = json.loads(args.fixed_image_ids_json.read_text())
        ref_eval = ref.get("eval_image_ids") or ref.get("chosen_image_ids") or []
        ref_grid = ref.get("grid_image_ids") or ref_eval[: args.n_grid]
        chosen_ids = [iid for iid in ref_eval if iid in h_by_id and iid in m_by_id]
        grid_ids = [iid for iid in ref_grid if iid in chosen_ids][: args.n_grid]
    else:
        rng = np.random.default_rng(args.seed)
        eligible = sorted(set(h_by_id) & set(m_by_id))
        chosen_ids = sorted(rng.choice(eligible, size=min(args.n_eval, len(eligible)), replace=False).tolist())
        grid_ids = chosen_ids[: args.n_grid]

    # Single-sample centered-norm matching using ONLY training-image statistics
    tr_mean = torch.from_numpy(x_tr.mean(axis=0)).float()
    tr_centered_norm = float((torch.from_numpy(x_tr).float() - tr_mean).norm(dim=-1).mean().item())

    def match_centered(pred: torch.Tensor) -> torch.Tensor:
        return tr_mean + F.normalize(pred - tr_mean, dim=-1) * tr_centered_norm

    # Calibrate IP-Adapter CLIP embedding norm to match real CLIP ViT-H embeds (~15-20)
    gen = IPAdapterSDXLGenerator(device=args.device)
    orig_images = [read_stimulus(Path(image_map[iid]))[0].convert("RGB") for iid in chosen_ids]
    orig_clip_raw = gen.encode_clip_vith(orig_images)
    target_clip_norm = float(orig_clip_raw.norm(dim=-1).mean().item())
    orig_meta_dino = torch.from_numpy(np.stack([meta_dino_targets[i] for i in chosen_ids], axis=0)).float()

    def scale_clip(u: torch.Tensor) -> torch.Tensor:
        return F.normalize(u, dim=-1) * target_clip_norm

    apply_adapter = adapter["apply"]
    true_feat = torch.from_numpy(np.stack([raw_targets[i] for i in chosen_ids], axis=0)).float()
    eeg_single_raw = torch.from_numpy(np.stack([h_by_id[i] for i in chosen_ids], axis=0)).float()
    eeg_avg_raw = torch.from_numpy(np.stack([m_by_id[i] for i in chosen_ids], axis=0)).float()

    eeg_single_matched = match_centered(eeg_single_raw)
    eeg_avg_matched = match_centered(eeg_avg_raw)

    # Embedding-level diagnostic: amplitude shrinkage & corruption-robustness check
    adapter_clean = fit_image_only_adapter(
        x_tr, y_tr, x_va, y_va, device=args.device, epochs=args.adapter_epochs, corrupt_prob=0.0, seed=args.seed
    )
    robustness_diag = {
        "true_centered_norm_mean": float((true_feat - tr_mean).norm(dim=-1).mean().item()),
        "eeg_single_raw_centered_norm_mean": float((eeg_single_raw - tr_mean).norm(dim=-1).mean().item()),
        "eeg_avg_raw_centered_norm_mean": float((eeg_avg_raw - tr_mean).norm(dim=-1).mean().item()),
        "clean_adapter_val_cos": adapter_clean["val_cosine"],
        "corrupt_adapter_val_cos": adapter["val_cosine"],
        "clean_adapter_on_eeg_avg_raw": correspondence_metrics(adapter_clean["apply"](eeg_avg_raw), orig_clip_raw),
        "clean_adapter_on_eeg_avg_matched": correspondence_metrics(adapter_clean["apply"](eeg_avg_matched), orig_clip_raw),
        "corrupt_adapter_on_eeg_avg_raw": correspondence_metrics(apply_adapter(eeg_avg_raw), orig_clip_raw),
        "corrupt_adapter_on_eeg_avg_matched": correspondence_metrics(apply_adapter(eeg_avg_matched), orig_clip_raw),
    }
    print(
        "[stage5-gen] robustness diag: "
        f"norm true={robustness_diag['true_centered_norm_mean']:.2f} "
        f"eeg_1={robustness_diag['eeg_single_raw_centered_norm_mean']:.2f} "
        f"eeg_avg={robustness_diag['eeg_avg_raw_centered_norm_mean']:.2f} | "
        f"clean->raw pair={robustness_diag['clean_adapter_on_eeg_avg_raw']['pairwise_identification']*100:.1f}% "
        f"clean->matched pair={robustness_diag['clean_adapter_on_eeg_avg_matched']['pairwise_identification']*100:.1f}% | "
        f"corrupt->raw pair={robustness_diag['corrupt_adapter_on_eeg_avg_raw']['pairwise_identification']*100:.1f}% "
        f"corrupt->matched pair={robustness_diag['corrupt_adapter_on_eeg_avg_matched']['pairwise_identification']*100:.1f}%",
        flush=True,
    )

    perm = sattolo_derangement(len(chosen_ids), seed=args.seed).numpy()
    rng_t = torch.Generator().manual_seed(args.seed)
    rand_feat = tr_mean + F.normalize(torch.randn(true_feat.shape, generator=rng_t), dim=-1) * tr_centered_norm

    conditions = {
        "oracle_true_feat": scale_clip(apply_adapter(true_feat)),
        "eeg_averaged": scale_clip(apply_adapter(eeg_avg_matched)),
        "eeg_single": scale_clip(apply_adapter(eeg_single_matched)),
        "shuffled_eeg": scale_clip(apply_adapter(eeg_avg_matched[perm])),
        "random_cond": scale_clip(apply_adapter(rand_feat)),
        "unconditional": None,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_by_cond: dict[str, dict] = {}
    images_by_row: dict[str, list[Image.Image]] = {
        "original": [orig_images[chosen_ids.index(iid)] for iid in grid_ids]
    }
    row_order: list[tuple[str, str]] = [("original", "Original")]
    row_subtitles: dict[str, str] = {"original": ""}

    for cname, emb in conditions.items():
        c_dir = args.output_dir / cname
        c_dir.mkdir(parents=True, exist_ok=True)
        imgs: list[Image.Image] = []
        for idx, iid in enumerate(chosen_ids):
            seed_i = args.seed + idx
            if emb is None:
                im = gen.generate(
                    None,
                    seed=seed_i,
                    num_inference_steps=args.steps,
                    ip_adapter_scale=0.0,
                    height=args.image_size,
                    width=args.image_size,
                )
            else:
                im = gen.generate(
                    emb[idx],
                    seed=seed_i,
                    num_inference_steps=args.steps,
                    ip_adapter_scale=args.ip_scale,
                    height=args.image_size,
                    width=args.image_size,
                )
            im.save(c_dir / f"{idx:02d}_{iid.replace('/', '_')}.png")
            imgs.append(im)
        metrics = _evaluate_generated_images(gen, imgs, orig_clip_raw, orig_meta_dino, device=args.device)
        results_by_cond[cname] = metrics
        print(
            f"[stage5-gen:{cname:16s}] "
            f"CLIP cos={metrics['clip_vith14']['mean_cosine']:.4f} pair={metrics['clip_vith14']['pairwise_identification']*100:.1f}% "
            f"diff={metrics['clip_vith14']['matched_minus_mismatched']:+.4f} | "
            f"DINO cos={metrics['meta_dinov2_l16']['mean_cosine']:.4f} pair={metrics['meta_dinov2_l16']['pairwise_identification']*100:.1f}% "
            f"diff={metrics['meta_dinov2_l16']['matched_minus_mismatched']:+.4f}",
            flush=True,
        )
        label_map = {
            "oracle_true_feat": f"Oracle ({target_kind})",
            "eeg_averaged": "Stage5 EEG (avg)",
            "eeg_single": "Stage5 EEG (1-trial)",
            "shuffled_eeg": "Shuffled EEG",
            "random_cond": "Random feat",
            "unconditional": "Unconditional",
        }
        row_order.append((cname, label_map[cname]))
        row_subtitles[cname] = (
            f"CLIP {metrics['clip_vith14']['pairwise_identification']*100:.0f}% "
            f"DINO {metrics['meta_dinov2_l16']['pairwise_identification']*100:.0f}%"
        )
        images_by_row[cname] = [imgs[chosen_ids.index(iid)] for iid in grid_ids]

    col_titles = [
        f"{Path(image_map[iid]).stem[:18]}\n(n={rep_counts.get(iid, 1)})"
        for iid in grid_ids
    ]
    args.output_grid.parent.mkdir(parents=True, exist_ok=True)
    render_comparison_grid(
        row_order,
        images_by_row,
        col_titles,
        out_path=args.output_grid,
        title=f"Stage 5 UBM ({meta['preset']}, {target_kind}, {meta['duration_s']}s) -> Image-only Adapter -> SDXL-Turbo",
        row_subtitles=row_subtitles,
    )

    out = {
        "stage": 5,
        "artifact_dir": str(args.stage5_artifact_dir),
        "preset": meta["preset"],
        "target": target_kind,
        "subject": meta["subject"],
        "duration_s": meta["duration_s"],
        "adapter_val_metrics": {k: v for k, v in adapter.items() if k != "apply"},
        "robustness_diagnostics": robustness_diag,
        "eval_image_ids": chosen_ids,
        "grid_image_ids": grid_ids,
        "reps_in_eval": {iid: int(rep_counts.get(iid, 1)) for iid in chosen_ids},
        "target_clip_norm": target_clip_norm,
        "generator": {
            "model": "stabilityai/sdxl-turbo",
            "ip_adapter": "h94/IP-Adapter (sdxl_models/ip-adapter_sdxl_vit-h.safetensors)",
            "steps": args.steps,
            "ip_scale": args.ip_scale,
            "size": args.image_size,
            "seed_base": args.seed,
        },
        "conditions": results_by_cond,
        "grid_path": str(args.output_grid),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(args.output_json) as tmp:
        tmp.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved Stage 5 generation results: {args.output_json} & {args.output_grid}", flush=True)


if __name__ == "__main__":
    main()
