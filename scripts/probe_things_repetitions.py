#!/usr/bin/env python3
"""Matched 1/4-repeat readouts with post-token and native pre-encoder averaging."""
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
from mindseye.models.ubm_context import encode_processed_average, native_recording
from probe_things_context import (
    extract_matched_batch, image_retrieval, matched_cohort, ridge_fit_predict, token_features,
)


def nested_quality_cohort(selected, rejected, repeats=4):
    groups = defaultdict(list)
    for key, (window, _) in selected.items():
        groups[(window.trial.split, window.trial.image_id)].append(key)
    retained = {}
    for group, keys in sorted(groups.items()):
        keys = sorted(keys)
        if len(keys) != repeats:
            raise ValueError("selected image lacks fixed nested repetition budget")
        if not any(k in rejected for k in keys):
            retained[group] = tuple(keys)
    if any(not any(k[0] == split for k in retained) for split in ("train", "val")):
        raise ValueError("empty matched partition after image-level signal-quality exclusions")
    return retained


def budget_features(groups, representations, native_inputs, encoder):
    """Return nested post-encoder 1/4 and pre-encoder 4 feature banks."""
    banks = {f"{kind}_{budget}_{mode}": {} for kind, budget, modes in (
        ("post", 1, ("onset_target", "context_target", "context_all")),
        ("post", 4, ("onset_target", "context_target", "context_all")),
        ("pre", 4, ("onset_target", "context_target", "context_all")),
    ) for mode in modes}
    for group_index, (group, keys) in enumerate(groups.items()):
        for mode in ("onset_target", "context_target", "context_all"):
            features = representations[mode]
            banks[f"post_1_{mode}"][group] = features[keys[0]]
            banks[f"post_4_{mode}"][group] = torch.stack([features[k] for k in keys]).mean(0)
        for name, index in (("onset", 0), ("context", 1)):
            if group_index == 0:
                single = encode_processed_average(encoder, [native_inputs[name][keys[0]]])
                check = token_features(single[None], (index,))
                for mode in ("target", "all"):
                    field = f"{name}_{mode}"
                    if field in representations:
                        # Native encoder sub-batching can change GPU kernel rounding.
                        torch.testing.assert_close(check[mode][0], representations[field][keys[0]],
                                                   atol=3e-3, rtol=1e-3)
            tokens = encode_processed_average(encoder, [native_inputs[name][k] for k in keys])
            expected = 2 if index == 0 else 3
            channels = len(native_inputs[name][keys[0]][1])
            if tokens.shape != (channels, expected, encoder.width):
                raise ValueError("unexpected native pre-encoder averaged token geometry")
            pooled = token_features(tokens[None], (index,))
            for mode in ("target", "all"):
                field = f"{name}_{mode}"
                if field in representations:
                    banks[f"pre_4_{field}"][group] = pooled[mode][0]
    return banks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train-images", type=int, default=128)
    p.add_argument("--val-images", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--alpha", type=float, default=100.)
    args = p.parse_args()
    if min(args.train_images, args.val_images, args.batch_size) < 2 or args.alpha <= 0:
        p.error("counts and batch size must be >=2, ridge alpha must be positive")
    manifest = RecordingManifest.read(args.manifest)
    selected, counts = matched_cohort(manifest, args.train_images, args.val_images, repeats=4)
    encoder = UBMEncoder(size="base", revision="v0.1", compute_device="cuda")
    encoder.encoder.progress = False
    encoder.encoder.max_batch_size = args.batch_size
    representations = {f"{name}_{mode}": {} for name, modes in
                       (("onset", ("target",)), ("context", ("target", "all")))
                       for mode in modes}
    native_inputs = {"onset": {}, "context": {}}
    rejected = {}
    runs = defaultdict(list)
    for key, (onset, _) in selected.items():
        runs[onset.trial.recording_id].append(key)
    for rid, keys in sorted(runs.items()):
        fif = native_recording(selected[keys[0]][0].trial, args.cache_dir)
        keys.sort(key=lambda k: selected[k][0].start_sample)
        for start in range(0, len(keys), args.batch_size):
            extract_matched_batch(encoder, selected, keys[start:start + args.batch_size],
                                  fif, representations, rejected, native_inputs)
        print("encoded", rid, len(keys) - sum(k in rejected for k in keys),
              "rejected", sum(k in rejected for k in keys), flush=True)

    groups = nested_quality_cohort(selected, rejected)
    for name, inputs in native_inputs.items():
        if set(inputs) != set(selected) - set(rejected):
            raise ValueError(f"{name} native processor identity mismatch")
    for mode, features in representations.items():
        if set(features) != set(selected) - set(rejected):
            raise ValueError(f"{mode} token identity mismatch")
    print("retained images", {s: sum(k[0] == s for k in groups) for s in ("train", "val")}, flush=True)
    banks = budget_features(groups, representations, native_inputs, encoder)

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
            raise ValueError("invalid native Large RAE pooled targets")
        for key, latent, (_, image_sha) in zip(batch, latents, stimuli, strict=True):
            targets[key], digests[key] = latent, image_sha
        print("visual", min(start + args.batch_size, len(ids)), len(ids), flush=True)

    train = sorted(key for key in groups if key[0] == "train")
    val = sorted(key for key in groups if key[0] == "val")
    gallery_ids = [k[1] for k in val]
    gallery = torch.stack([targets[k] for k in gallery_ids])
    ytrain = torch.stack([targets[k[1]] for k in train])
    metrics, predictions = {}, {}
    for mode, features in banks.items():
        pred = ridge_fit_predict(torch.stack([features[k] for k in train]), ytrain,
                                 torch.stack([features[k] for k in val]), args.alpha)
        hits, total = image_retrieval(pred, gallery_ids, gallery, gallery_ids)
        metrics[mode] = {"hits": hits, "total": total, "top1": hits / total,
                         "readout_width": next(iter(features.values())).numel()}
        predictions[mode] = pred
    # A cyclic derangement of whole validation images preserves the same gallery.
    for mode in ("post_1_onset_target", "post_4_onset_target", "pre_4_onset_target"):
        shuffled = predictions[mode].roll(1, 0)
        hits, total = image_retrieval(shuffled, gallery_ids, gallery, gallery_ids)
        metrics[f"{mode}_deranged"] = {"hits": hits, "total": total, "top1": hits / total}
    hits, total = image_retrieval(ytrain.mean(0).expand(len(val), -1),
                                  gallery_ids, gallery, gallery_ids)
    metrics["train_mean_no_eeg"] = {"hits": hits, "total": total, "top1": hits / total}

    write_json(args.out, {
        "schema": 1, "official_test_opened": False, "manifest_sha256": sha256_file(args.manifest),
        "selected_sample_ids_sha256": digest(sorted(selected)),
        "selection": "first sorted 4 matched eligible sample IDs per image; 1 is nested within 4",
        "native_average": "average natively filtered/scaled onset-aligned input before frozen UBM transformer; same verified head-frame geometry",
        "selected_presentations": counts,
        "retained_images": {s: sum(k[0] == s for k in groups) for s in ("train", "val")},
        "quality_rejections": rejected,
        "dropped_images": {s: (args.train_images if s == "train" else args.val_images) -
                           sum(k[0] == s for k in groups) for s in ("train", "val")},
        "repeats_per_image": [1, 4], "alpha": args.alpha,
        "ubm": encoder.contract, "rae": {"model": rae.model_id, "revision": rae.revision,
                                          "weights_sha256": checkpoint_sha},
        "stimulus_sha256": digests, "metrics": metrics, "chance_top1": 1 / len(val),
        "interpretation": "small exposure-flagged training-derived development comparison; not official test or generation",
    })


if __name__ == "__main__":
    main()
