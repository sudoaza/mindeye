#!/usr/bin/env python3
"""Matched, development-only frozen UBM temporal-context probe against Large RAE."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from mindseye.cache import digest, sha256_file, write_json
from mindseye.datasets.recordings import RecordingManifest, WindowSpec
from mindseye.generation.rae_backend import read_stimulus
from mindseye.generation.recovery_rae import RecoveryRAE
from mindseye.models.ubm import UBMEncoder
from mindseye.models.ubm_context import encode_windows, native_recording

SPECS = (WindowSpec(0., 1.), WindowSpec(-.5, 1.))


def matched_cohort(manifest, train_images, val_images, repeats):
    if any(t.official_split != "train" for t in manifest.trials):
        raise ValueError("official test/unassigned rows forbidden")
    eligible = [
        {w.trial.sample_id: w for w in manifest.windows(spec, protect_validation=True)
         if w.rejection is None and w.trial.split in {"train", "val"}}
        for spec in SPECS
    ]
    common = eligible[0].keys() & eligible[1].keys()
    grouped = defaultdict(list)
    for sample_id in common:
        t = eligible[0][sample_id].trial
        grouped[(t.split, t.image_id)].append(sample_id)
    selected = {}
    for split, limit in (("train", train_images), ("val", val_images)):
        ids = sorted(image_id for part, image_id in grouped
                     if part == split and len(grouped[(part, image_id)]) >= repeats)[:limit]
        if len(ids) != limit:
            raise ValueError(f"not enough matched {split} images with {repeats} repeats")
        for image_id in ids:
            selected.update({sample_id: (eligible[0][sample_id], eligible[1][sample_id])
                             for sample_id in sorted(grouped[(split, image_id)])[:repeats]})
    if not selected or ({p[0].trial.image_id for p in selected.values()
                         if p[0].trial.split == "train"} &
                        {p[0].trial.image_id for p in selected.values()
                         if p[0].trial.split == "val"}):
        raise ValueError("train/validation image identity leakage")
    return selected, {s: len([p for p in selected.values() if p[0].trial.split == s])
                      for s in ("train", "val")}


def token_features(tokens, target_patches):
    """Target, pooled context, and channel/time ordered native token readouts."""
    return {
        "target": tokens[:, :, target_patches, :].float().mean((1, 2)).cpu(),
        "all": tokens.float().mean((1, 2)).cpu(),
        "ordered": tokens.float().flatten(1).cpu(),
    }


def ridge_fit_predict(xtrain, ytrain, xval, alpha):
    """Train-only standardization and multi-target ridge with an unpenalized intercept."""
    if alpha <= 0:
        raise ValueError("ridge alpha must be positive")
    xtrain, ytrain, xval = [torch.as_tensor(x, dtype=torch.float64) for x in (xtrain, ytrain, xval)]
    xmu, xstd = xtrain.mean(0), xtrain.std(0).clamp_min(1e-6)
    ymu = ytrain.mean(0)
    x = (xtrain - xmu) / xstd
    v = (xval - xmu) / xstd
    # Scale regularization by dimension so a high-dimensional ordered readout
    # does not receive effectively zero shrinkage relative to the 768-wide probes.
    penalty = alpha * x.shape[1] / 768
    if x.shape[1] > len(x):
        dual = torch.linalg.solve(x @ x.T + penalty * torch.eye(len(x)), ytrain - ymu)
        return (v @ x.T @ dual + ymu).float()
    weight = torch.linalg.solve(x.T @ x + penalty * torch.eye(x.shape[1]), x.T @ (ytrain - ymu))
    return (v @ weight + ymu).float()


def image_retrieval(predictions, image_ids, gallery, gallery_ids):
    """Average repeats of each held-out identity, then retrieve in its fixed gallery."""
    rows = {image_id: [] for image_id in gallery_ids}
    for pred, image_id in zip(predictions, image_ids, strict=True):
        rows[image_id].append(pred)
    if any(not value for value in rows.values()):
        raise ValueError("validation gallery contains unmeasured identities")
    averaged = torch.stack([torch.stack(rows[k]).mean(0) for k in gallery_ids])
    ranking = F.normalize(averaged, dim=-1) @ F.normalize(gallery, dim=-1).T
    return int(ranking.argmax(1).eq(torch.arange(len(gallery_ids))).sum()), len(gallery_ids)


QUALITY_REJECTIONS = (
    "Saturated EEG channel", "Non-finite or flat EEG channel",
    "Padded or constant neural representation",
)


def extract_matched_batch(encoder, selected, keys, fif, representations, rejected,
                          native_inputs=None):
    """Commit both windows together; bisect only a known bad-signal batch."""
    try:
        paired = {}
        processed = {}
        for index, name in enumerate(("onset", "context")):
            result = encode_windows(encoder, (selected[key][index] for key in keys),
                                    native_fif=fif, return_processed=True) if native_inputs is not None \
                else encode_windows(encoder, (selected[key][index] for key in keys),
                                    native_fif=fif)
            tokens, patches = result[:2]
            if patches != ((0,) if index == 0 else (1,)):
                raise ValueError("target patch does not align with onset")
            paired[name] = token_features(tokens, patches)
            if native_inputs is not None:
                processed[name] = result[2]
    except ValueError as exc:
        if not any(str(exc).startswith(reason) for reason in QUALITY_REJECTIONS):
            raise
        if len(keys) == 1:
            rejected[keys[0]] = str(exc)
            return
        middle = len(keys) // 2
        extract_matched_batch(encoder, selected, keys[:middle], fif, representations, rejected,
                              native_inputs)
        extract_matched_batch(encoder, selected, keys[middle:], fif, representations, rejected,
                              native_inputs)
        return
    for name, features in paired.items():
        for mode in ("target", "all", "ordered"):
            field = f"{name}_{mode}"
            if field in representations:
                representations[field].update(zip(keys, features[mode], strict=True))
        if native_inputs is not None:
            x, pos = processed[name]
            native_inputs[name].update({key: (xx, pp) for key, xx, pp in zip(keys, x, pos, strict=True)})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train-images", type=int, default=256)
    p.add_argument("--val-images", type=int, default=128)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--alpha", type=float, default=100.)
    args = p.parse_args()
    if min(args.train_images, args.val_images, args.repeats, args.batch_size) < 1:
        p.error("counts and batch size must be positive")
    manifest = RecordingManifest.read(args.manifest)
    selected, counts = matched_cohort(manifest, args.train_images, args.val_images, args.repeats)
    ordered = sorted(selected, key=lambda key: (selected[key][0].trial.recording_id,
                                                  selected[key][0].start_sample))
    encoder = UBMEncoder(size="base", revision="v0.1", compute_device="cuda")
    encoder.encoder.progress = False
    encoder.encoder.max_batch_size = args.batch_size
    representations = {f"{name}_{mode}": {} for name, modes in
                       (("onset", ("target",)), ("context", ("target", "all", "ordered")))
                       for mode in modes}
    rejected = {}
    runs = defaultdict(list)
    for key in ordered:
        runs[selected[key][0].trial.recording_id].append(key)
    for rid, sample_ids in sorted(runs.items()):
        fif = native_recording(selected[sample_ids[0]][0].trial, args.cache_dir)
        for start in range(0, len(sample_ids), args.batch_size):
            extract_matched_batch(encoder, selected, sample_ids[start:start + args.batch_size],
                                  fif, representations, rejected)
        print("encoded", rid, len(sample_ids) - sum(k in rejected for k in sample_ids),
              "rejected", sum(k in rejected for k in sample_ids), flush=True)

    retained = [key for key in ordered if key not in rejected]
    if any(set(features) != set(retained) for features in representations.values()):
        raise ValueError("window readout identities differ after signal-quality exclusions")
    retained_counts = {split: sum(selected[key][0].trial.split == split for key in retained)
                       for split in ("train", "val")}
    if min(retained_counts.values()) < 2:
        raise ValueError(f"too few quality-controlled matched presentations: {retained_counts}")

    # Visual targets are native normalized Large RAE pooled latents, never CLIP proxies.
    rae = RecoveryRAE("large", device="cuda")
    from huggingface_hub import hf_hub_download
    checkpoint = hf_hub_download(rae.model_id, "diffusion_pytorch_model.safetensors",
                                 revision=rae.revision)
    checkpoint_sha = sha256_file(checkpoint)
    if checkpoint_sha != rae.weights_sha256:
        raise ValueError("pinned Large RAE checkpoint hash mismatch")
    ids = sorted({selected[key][0].trial.image_id for key in retained})
    paths = {selected[key][0].trial.image_id: selected[key][0].trial.image_path for key in retained}
    targets, digests = {}, {}
    for start in range(0, len(ids), args.batch_size):
        batch = ids[start:start + args.batch_size]
        stimuli = [read_stimulus(Path(paths[k])) for k in batch]
        latents = rae.extract_rae_latent([image for image, _ in stimuli])["global"].float().cpu()
        if latents.shape != (len(batch), 1024) or not torch.isfinite(latents).all():
            raise ValueError("invalid native Large RAE pooled targets")
        for key, latent, (_, image_sha) in zip(batch, latents, stimuli, strict=True):
            targets[key], digests[key] = latent, image_sha
        print("visual", min(start + args.batch_size, len(ids)), len(ids), flush=True)

    train = [key for key in retained if selected[key][0].trial.split == "train"]
    val = [key for key in retained if selected[key][0].trial.split == "val"]
    val_ids = sorted({selected[key][0].trial.image_id for key in val})
    if len(val_ids) < 2:
        raise ValueError("too few quality-controlled validation images for retrieval")
    gallery = torch.stack([targets[k] for k in val_ids])
    ytrain = torch.stack([targets[selected[key][0].trial.image_id] for key in train])
    metrics = {}
    for name, features in representations.items():
        predictions = ridge_fit_predict(torch.stack([features[k] for k in train]),
                                         ytrain, torch.stack([features[k] for k in val]), args.alpha)
        hits, total = image_retrieval(predictions, [selected[k][0].trial.image_id for k in val],
                                      gallery, val_ids)
        metrics[name] = {"hits": hits, "total": total, "top1": hits / total,
                         "readout_width": next(iter(features.values())).numel()}
    # Controls use the same gallery. Derange whole image groups, never individual repeats.
    val_image_ids = [selected[k][0].trial.image_id for k in val]
    anchor = ridge_fit_predict(torch.stack([representations["onset_target"][k] for k in train]),
                               ytrain, torch.stack([representations["onset_target"][k] for k in val]),
                               args.alpha)
    group_prediction = {key: anchor[[i for i, image_id in enumerate(val_image_ids)
                                     if image_id == key]].mean(0) for key in val_ids}
    shuffled = torch.stack([group_prediction[val_ids[(val_ids.index(key) + 1) % len(val_ids)]]
                            for key in val_image_ids])
    mean = ytrain.mean(0).expand_as(anchor)
    for name, control in (("deranged_image_group", shuffled), ("train_mean_no_eeg", mean)):
        hits, total = image_retrieval(control, val_image_ids, gallery, val_ids)
        metrics[name] = {"hits": hits, "total": total, "top1": hits / total}
    write_json(args.out, {
        "schema": 1, "official_test_opened": False, "manifest_sha256": sha256_file(args.manifest),
        "selected_sample_ids_sha256": digest(ordered),
        "selection": "sorted image IDs with >= repeats common eligible presentations; first sample IDs",
        "windows_s": [[s.start_s, s.stop_s] for s in SPECS],
        "selected_presentations": counts, "selected_images": {"train": args.train_images,
                                                                "val": args.val_images},
        "retained_presentations": retained_counts,
        "retained_images": {split: len({selected[k][0].trial.image_id for k in rows})
                            for split, rows in (("train", train), ("val", val))},
        "signal_quality_rejections": rejected,
        "repeats_per_image": args.repeats, "alpha": args.alpha,
        "ubm": encoder.contract, "rae": {"model": rae.model_id, "revision": rae.revision,
                                          "weights_sha256": checkpoint_sha,
                                          "target": "native checkpoint-normalized spatial latent mean, 1024-wide"},
        "stimulus_sha256": digests,
        "metrics": metrics, "chance_top1": 1 / len(val_ids),
        "interpretation": "small development probe; no official-test or generation claim",
    })


if __name__ == "__main__":
    main()
