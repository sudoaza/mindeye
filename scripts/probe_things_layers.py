#!/usr/bin/env python3
"""Development-only matched 1/4-repeat intermediate-layer UBM readouts."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from mindseye.cache import digest, sha256_file, write_json
from mindseye.datasets.recordings import RecordingManifest
from mindseye.generation.rae_backend import read_stimulus
from mindseye.generation.recovery_rae import RecoveryRAE
from mindseye.models.ubm import UBMEncoder
from mindseye.models.ubm_context import capture_ubm_layers, encode_windows, native_recording
from probe_things_context import QUALITY_REJECTIONS, image_retrieval, matched_cohort, ridge_fit_predict

def nested_quality_cohort(selected, rejected, repeats=4):
    groups = defaultdict(list)
    for key, (window, _) in selected.items():
        groups[(window.trial.split, window.trial.image_id)].append(key)
    retained = {}
    for group, keys in sorted(groups.items()):
        keys = sorted(keys)
        if len(keys) != repeats:
            raise ValueError("selected image lacks fixed repetition budget")
        if not any(k in rejected for k in keys):
            retained[group] = tuple(keys)
    if any(not any(k[0] == split for k in retained) for split in ("train", "val")):
        raise ValueError("empty matched partition after signal-quality exclusions")
    return retained


def extract_layers(encoder, selected, keys, fif, depths, features, rejected, *, spatial=False,
                   preserve_occipital=False, occipital_channels=None):
    """Accept a presentation only when both windows pass the native quality gate."""
    if preserve_occipital and not spatial:
        raise ValueError("preserving occipital tokens requires spatial metadata")
    try:
        onset, onset_patches = encode_windows(encoder, (selected[k][0] for k in keys), native_fif=fif)
        with capture_ubm_layers(encoder, depths) as captures:
            tokens, patches = encode_windows(
                encoder, (selected[k][1] for k in keys), native_fif=fif)
        if patches != (1,) or any(len(captures[d]) == 0 for d in depths):
            raise ValueError("unexpected target-patch or layer capture geometry")
        final = torch.cat(captures[max(depths)])
        torch.testing.assert_close(final, tokens.flatten(1, 2).float().cpu(),
                                   atol=3e-3, rtol=1e-3)
        batch = {}
        if spatial:
            if onset_patches != (0,):
                raise ValueError("unexpected onset patch geometry")
            channels = selected[keys[0]][0].trial.channels
            requested = (tuple(channel.upper() for channel in occipital_channels)
                         if occipital_channels else ("O1", "OZ", "O2", "PO3", "PO4", "PO7", "PO8", "POZ"))
            index = {channel.upper(): i for i, channel in enumerate(channels)}
            occipital = tuple(index[channel] for channel in requested if channel in index)
            if len(occipital) < 3:
                raise ValueError("insufficient verified occipital channels")
            batch["onset_target"] = onset[:, :, 0].float().mean(1).cpu()
        for depth in depths:
            layer = torch.cat(captures[depth])
            if layer.shape != final.shape or not torch.isfinite(layer).all():
                raise ValueError("invalid intermediate UBM geometry or values")
            shaped = layer.reshape_as(tokens)
            batch[f"layer_{depth}_target"] = shaped[:, :, 1].mean(1)
            batch[f"layer_{depth}_all"] = shaped.mean((1, 2))
            if spatial:
                batch[f"layer_{depth}_occipital"] = shaped[:, occipital, 1].mean(1)
            if preserve_occipital:
                batch[f"layer_{depth}_occipital_tokens"] = shaped[:, occipital].flatten(1)
    except ValueError as exc:
        if not any(str(exc).startswith(reason) for reason in QUALITY_REJECTIONS):
            raise
        if len(keys) == 1:
            rejected[keys[0]] = str(exc)
            return
        middle = len(keys) // 2
        extract_layers(encoder, selected, keys[:middle], fif, depths, features, rejected,
                       spatial=spatial, preserve_occipital=preserve_occipital,
                       occipital_channels=occipital_channels)
        extract_layers(encoder, selected, keys[middle:], fif, depths, features, rejected,
                       spatial=spatial, preserve_occipital=preserve_occipital,
                       occipital_channels=occipital_channels)
        return
    for name, values in batch.items():
        features[name].update(zip(keys, values, strict=True))


def layer_budgets(groups, features, depths):
    result = {}
    for depth in depths:
        for mode in ("target", "all"):
            source = features[f"layer_{depth}_{mode}"]
            for budget in (1, 4):
                result[f"layer_{depth}_{mode}_post_{budget}"] = {
                    group: torch.stack([source[k] for k in keys[:budget]]).mean(0)
                    for group, keys in groups.items()
                }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "cache-dir", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--train-images", type=int, default=128)
    p.add_argument("--val-images", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--alpha", type=float, default=100.)
    p.add_argument("--depths", type=int, nargs="+", default=(3, 6, 9, 12))
    args = p.parse_args()
    if min(args.train_images, args.val_images, args.batch_size) < 2 or args.alpha <= 0:
        p.error("counts and batch size must be >= 2, alpha positive")
    manifest = RecordingManifest.read(args.manifest)
    selected, counts = matched_cohort(manifest, args.train_images, args.val_images, repeats=4)
    encoder = UBMEncoder(size="base", revision="v0.1", compute_device="cuda")
    encoder.encoder.progress = False
    encoder.encoder.max_batch_size = args.batch_size
    depths = tuple(args.depths)
    if sorted(set(depths)) != list(depths):
        p.error("depths must be distinct and ascending")
    features = {f"layer_{d}_{mode}": {} for d in depths for mode in ("target", "all")}
    rejected = {}
    runs = defaultdict(list)
    for key, (onset, _) in selected.items():
        runs[onset.trial.recording_id].append(key)
    for rid, keys in sorted(runs.items()):
        keys.sort(key=lambda k: selected[k][0].start_sample)
        fif = native_recording(selected[keys[0]][0].trial, args.cache_dir)
        for start in range(0, len(keys), args.batch_size):
            extract_layers(encoder, selected, keys[start:start + args.batch_size],
                           fif, depths, features, rejected)
        print("encoded", rid, len(keys) - sum(k in rejected for k in keys),
              "rejected", sum(k in rejected for k in keys), flush=True)
    groups = nested_quality_cohort(selected, rejected)
    for name, rows in features.items():
        if set(rows) != set(selected) - set(rejected):
            raise ValueError(f"{name} identity mismatch after quality exclusion")
    banks = layer_budgets(groups, features, depths)
    print("retained", {s: sum(g[0] == s for g in groups) for s in ("train", "val")}, flush=True)

    rae = RecoveryRAE("large", device="cuda")
    from huggingface_hub import hf_hub_download
    checkpoint = hf_hub_download(rae.model_id, "diffusion_pytorch_model.safetensors",
                                 revision=rae.revision)
    checkpoint_sha = sha256_file(checkpoint)
    if checkpoint_sha != rae.weights_sha256:
        raise ValueError("pinned Large RAE checkpoint hash mismatch")
    paths = {image_id: selected[keys[0]][0].trial.image_path
             for (_, image_id), keys in groups.items()}
    targets, digests = {}, {}
    ids = sorted(paths)
    for start in range(0, len(ids), args.batch_size):
        batch = ids[start:start + args.batch_size]
        stimuli = [read_stimulus(Path(paths[k])) for k in batch]
        latents = rae.extract_rae_latent([image for image, _ in stimuli])["global"].float().cpu()
        if latents.shape != (len(batch), 1024) or not torch.isfinite(latents).all():
            raise ValueError("invalid native Large RAE targets")
        for key, latent, (_, image_sha) in zip(batch, latents, stimuli, strict=True):
            targets[key], digests[key] = latent, image_sha
        print("visual", min(start + args.batch_size, len(ids)), len(ids), flush=True)
    train = sorted(k for k in groups if k[0] == "train")
    val = sorted(k for k in groups if k[0] == "val")
    gallery_ids = [k[1] for k in val]
    gallery = torch.stack([targets[k] for k in gallery_ids])
    ytrain = torch.stack([targets[k[1]] for k in train])
    metrics = {}
    for name, bank in banks.items():
        pred = ridge_fit_predict(torch.stack([bank[k] for k in train]), ytrain,
                                 torch.stack([bank[k] for k in val]), args.alpha)
        hits, total = image_retrieval(pred, gallery_ids, gallery, gallery_ids)
        deranged, _ = image_retrieval(pred.roll(1, 0), gallery_ids, gallery, gallery_ids)
        metrics[name] = {"hits": hits, "deranged_hits": deranged, "total": total,
                         "top1": hits / total, "readout_width": bank[train[0]].numel()}
    hits, total = image_retrieval(ytrain.mean(0).expand(len(val), -1),
                                  gallery_ids, gallery, gallery_ids)
    metrics["train_mean_no_eeg"] = {"hits": hits, "total": total, "top1": hits / total}
    write_json(args.out, {
        "schema": 1, "official_test_opened": False, "manifest_sha256": sha256_file(args.manifest),
        "selected_sample_ids_sha256": digest(sorted(selected)),
        "selection": "same four-repeat eligible cohort and whole-image quality gate as repetition study",
        "selected_presentations": counts, "retained_images": {
            s: sum(k[0] == s for k in groups) for s in ("train", "val")},
        "quality_rejections": rejected, "depths": depths, "budgets": [1, 4],
        "normalization": "released frozen final RMSNorm applied to packed output of each block",
        "readouts": ["extended-context target patch", "extended-context all-token mean"],
        "alpha": args.alpha, "ubm": encoder.contract,
        "rae": {"model": rae.model_id, "revision": rae.revision,
                "weights_sha256": checkpoint_sha},
        "stimulus_sha256": digests, "metrics": metrics, "chance_top1": 1 / len(val),
        "interpretation": "exposure-flagged train-derived development probe; no model selection or official test",
    })


if __name__ == "__main__":
    main()
