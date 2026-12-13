#!/usr/bin/env python3
"""Pre-specified full-cohort THINGS sub-01 frozen UBM development benchmark."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
import inspect
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_things_layers as layers
from probe_things_context import SPECS, ridge_fit_predict
from mindseye.cache import digest, sha256_file, write_json
from mindseye.datasets.recordings import RecordingManifest
from mindseye.generation.rae_backend import read_stimulus
from mindseye.generation.recovery_rae import RecoveryRAE
from mindseye.models.ubm import UBMEncoder
from mindseye.models.ubm_context import native_recording
from mindseye.stage4_eval import feature_bank, holm_adjust, retrieval_summary

DEPTHS = (3, 6, 9, 12)
MODES = ("onset_target", *(f"layer_{d}_{m}" for d in DEPTHS
                            for m in ("target", "all", "occipital")))
REFERENCE = ("things-eeg2", "sub-01", "ses-04", "task-train_run-05")
PERMUTATIONS = 4096
ALPHA = 100.
CLIP_SHA256 = "b8156300f59d058600fc9a2c9e1586c5fbd4a113f236031acc64c6511d56b432"


def is_validation(trial, *, disjoint, holdout):
    """Recording-disjoint: the holdout recording is validation; other recordings are training."""
    return trial.recording_id == holdout if disjoint else trial.split != "train"


def repartition_for_holdout(manifest, holdout):
    """Construct the requested holdout partition before calculating eligible windows.

    Every non-excluded presentation whose image identity appears in `holdout` is
    marked `val` across all recordings so `manifest.windows(..., protect_validation=True)`
    purges any training window containing or overlapping a held-out stimulus identity.
    """
    if any(t.official_split != "train" or (t.dataset, t.subject_id) != holdout[:2]
           for t in manifest.trials):
        raise ValueError(f"only {holdout[1]} official-training manifest rows are allowed")
    held_images = frozenset(
        t.image_id for t in manifest.trials
        if t.recording_id == holdout and t.split != "excluded" and t.image_id is not None
    )
    if not held_images:
        raise ValueError(f"holdout recording has no non-excluded image trials: {holdout}")
    repartitioned = RecordingManifest(tuple(
        t if t.split == "excluded" else replace(t, split=("val" if t.image_id in held_images else "train"))
        for t in manifest.trials
    ))
    return repartitioned, held_images


def audit_adjacent_holdout_leakage(selected, train_keys, held_images):
    """Count training windows whose contextual span contains any held-out stimulus identity."""
    held = set(held_images)
    violations = {}
    for key in train_keys:
        leaked = sorted({
            s.image_id for w in selected[key] for s in w.adjacent
            if s.image_id is not None and s.image_id in held
        })
        if leaked:
            violations[key] = leaked
    return violations


def select_windows(manifest, *, disjoint, holdout=REFERENCE, specs=SPECS):
    """Construct the requested holdout partition, compute eligible windows, and enforce context integrity."""
    repartitioned, held_images = repartition_for_holdout(manifest, holdout)
    eligible = []
    for spec in specs:
        eligible.append({w.trial.sample_id: w for w in repartitioned.windows(spec, protect_validation=True)
                         if w.rejection is None and w.trial.split in {"train", "val"}})
    common = set.intersection(*(set(rows) for rows in eligible))
    selected = {}
    for key in sorted(common):
        w = eligible[0][key]
        if disjoint and w.trial.recording_id != holdout and w.trial.split != "train":
            continue
        selected[key] = tuple(rows[key] for rows in eligible)
    train_keys = [k for k, windows in selected.items()
                  if not is_validation(windows[0].trial, disjoint=disjoint, holdout=holdout)]
    if disjoint:
        leaked = audit_adjacent_holdout_leakage(selected, train_keys, held_images)
        if leaked:
            raise ValueError(f"training windows contain adjacent held-out stimuli: {len(leaked)}")
    roles = {s: {v[0].trial.recording_id for v in selected.values()
                 if is_validation(v[0].trial, disjoint=disjoint, holdout=holdout) == (s == "val")}
             for s in ("train", "val")}
    if not all(roles.values()) or (disjoint and roles["train"] & roles["val"]):
        raise ValueError("invalid benchmark recording partition")
    return selected, roles


def evaluation_rows(selected, rejected, *, disjoint, holdout=REFERENCE):
    """`selected` maps presentation keys to one or more windows; all share the trial identity."""
    train, val = [], defaultdict(list)
    for key, windows in sorted(selected.items()):
        if key in rejected:
            continue
        t = windows[0].trial
        if is_validation(t, disjoint=disjoint, holdout=holdout):
            val[t.image_id].append(key)
        else:
            train.append(key)
    repeats = 1 if disjoint else 4
    val = {image: keys[:repeats] for image, keys in sorted(val.items()) if len(keys) >= repeats}
    if len(train) < 2 or len(val) < 2:
        raise ValueError("insufficient retained training presentations or validation images")
    return train, val, repeats


def visual_targets(paths, *, features_cache, batch_size, clip_features=None,
                   contract_override=None):
    from huggingface_hub import hf_hub_download

    ids = sorted(paths)
    digests = [sha256_file(paths[k]) for k in ids]
    if contract_override is not None:
        contract = dict(contract_override)
        def _must_hit():
            raise RuntimeError("visual_targets contract_override expected a verified cache hit")
        data, _ = feature_bank(features_cache, {**contract, "stimulus_sha256": digests},
                               ids, {"large": 1024}, _must_hit)
    else:
        rae = RecoveryRAE("large", device="cuda")
        checkpoint = hf_hub_download(rae.model_id, "diffusion_pytorch_model.safetensors",
                                     revision=rae.revision)
        if sha256_file(checkpoint) != rae.weights_sha256:
            raise ValueError("pinned Large RAE checkpoint hash mismatch")
        # Hash only the visual extraction library modules, not the benchmark driver script,
        # so shared Large RAE banks stay reusable across subjects and readout protocols.
        contract = {"model": rae.model_id, "revision": rae.revision, "weights": rae.weights_sha256,
                    "code": [sha256_file(inspect.getfile(obj)) for obj in (RecoveryRAE, read_stimulus)],
                    "runtime": runtime_contract(), "batch_size": batch_size}

        def extract():
            result = []
            for start in range(0, len(ids), batch_size):
                batch = [read_stimulus(Path(paths[k])) for k in ids[start:start + batch_size]]
                if [h for _, h in batch] != digests[start:start + len(batch)]:
                    raise ValueError("stimulus changed during latent extraction")
                result.append(rae.extract_rae_latent([image for image, _ in batch])["global"].float().cpu())
            return {"large": torch.cat(result).numpy()}, {}

        data, _ = feature_bank(features_cache, {**contract, "stimulus_sha256": digests},
                               ids, {"large": 1024}, extract)
    targets = {"large": torch.from_numpy(data["large"])}
    if clip_features:
        if sha256_file(clip_features) != CLIP_SHA256:
            raise ValueError("CLIP features do not match the audited training payload")
        clip = torch.load(clip_features, map_location="cpu", weights_only=True)["img_features"].float()
        indices = [int(i.removeprefix("stim-train")) - 1 for i in ids]
        if (clip.shape != (16540, 1024) or not torch.isfinite(clip).all()
                or any(not i.startswith("stim-train") for i in ids)
                or any(not 0 <= i < len(clip) for i in indices)):
            raise ValueError("invalid audited CLIP feature join")
        targets["clip"] = clip[indices]
    return ids, targets, contract, digest(digests)


def runtime_contract():
    from importlib.metadata import version

    return {"gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda,
            "matmul_precision": torch.get_float32_matmul_precision(),
            **{p: version(p) for p in ("torch", "mne", "numpy", "scikit-learn",
                                       "transformers", "diffusers", "pillow",
                                       "torchtitan", "neuralset", "neuraltrain")}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "native-cache", "features-cache", "out"):
        p.add_argument(f"--{name}", required=True, type=Path)
    p.add_argument("--protocol", choices=("recording-disjoint", "native-shared"),
                   default="recording-disjoint")
    p.add_argument("--clip-features", type=Path)
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()
    if args.batch_size < 1:
        p.error("--batch-size must be positive")
    disjoint = args.protocol == "recording-disjoint"
    manifest_sha = sha256_file(args.manifest)
    selected, partitions = select_windows(RecordingManifest.read(args.manifest), disjoint=disjoint)
    if sha256_file(args.manifest) != manifest_sha:
        raise ValueError("manifest changed during read")
    image_paths = {}
    for window, _ in selected.values():
        t = window.trial
        if image_paths.setdefault(t.image_id, t.image_path) != t.image_path:
            raise ValueError("image identity has inconsistent target paths")
    encoder = UBMEncoder(size="base", revision="v0.1", compute_device="cuda")
    encoder.encoder.max_batch_size = args.batch_size
    from huggingface_hub import hf_hub_download
    from neuralset.extractors import neuro
    from neuraltrain.pretrain import encoder as native_encoder

    weights = hf_hub_download(encoder.contract["repo"], "model.safetensors", revision=encoder.revision)
    provenance = {"ubm": encoder.contract, "weights_sha256": sha256_file(weights),
                  "runtime": runtime_contract(),
                  "code": [sha256_file(inspect.getfile(obj)) for obj in
                           (main, layers, UBMEncoder, layers.capture_ubm_layers,
                            neuro, type(encoder.encoder.model.encoder),
                            type(encoder.encoder.model), native_encoder)],
                  "depths": DEPTHS, "batch_size": args.batch_size}
    runs, rejected, banks = defaultdict(list), {}, defaultdict(list)
    for key, (w, _) in selected.items():
        runs[w.trial.recording_id].append(key)
    ids = []
    for rid, keys in sorted(runs.items()):
        keys.sort(key=lambda k: selected[k][0].start_sample)
        fif = native_recording(selected[keys[0]][0].trial, args.native_cache)
        windows = [[(w.start_sample, w.stop_sample) for w in selected[k]] for k in keys]

        def extract():
            features, failures = {mode: {} for mode in MODES}, {}
            for start in range(0, len(keys), args.batch_size):
                layers.extract_layers(encoder, selected, keys[start:start + args.batch_size],
                                      fif, DEPTHS, features, failures, spatial=True)
            good = [k for k in keys if k not in failures]
            if any(set(rows) != set(good) for rows in features.values()):
                raise ValueError("misaligned feature IDs")
            return {m: (torch.stack([rows[k] for k in good]).numpy() if good else
                        np.empty((0, encoder.width), np.float32)) for m, rows in features.items()}, failures

        data, failures = feature_bank(
            args.features_cache, {**provenance, "fif_sha256": sha256_file(fif), "windows": windows},
            keys, dict.fromkeys(MODES, encoder.width), extract)
        ids.extend(k for k in keys if k not in failures)
        rejected.update(failures)
        for mode, values in data.items():
            banks[mode].append(values)
        print(rid, "retained", len(keys) - len(failures), "rejected", len(failures), flush=True)
    del encoder
    torch.cuda.empty_cache()
    train, val, repeats = evaluation_rows(selected, rejected, disjoint=disjoint)
    row = {key: i for i, key in enumerate(ids)}
    wanted = {i: image_paths[i] for i in ({selected[k][0].trial.image_id for k in train} | val.keys())}
    visual_ids, targets, rae, stimulus_digest = visual_targets(
        wanted, features_cache=args.features_cache, batch_size=args.batch_size,
        clip_features=args.clip_features)
    target_row = {key: i for i, key in enumerate(visual_ids)}
    train_rows = [row[k] for k in train]
    train_labels = [target_row[selected[k][0].trial.image_id] for k in train]
    val_rows = [[row[k] for k in keys] for keys in val.values()]
    metrics = {}
    for mode, chunks in banks.items():
        features = torch.from_numpy(np.concatenate(chunks))
        xtrain = features[train_rows]
        xval = features[val_rows]
        for target, y in targets.items():
            gallery = F.normalize(y[[target_row[k] for k in val]], dim=-1)
            ytrain = y[train_labels]
            mean = F.normalize(y[sorted(set(train_labels))].mean(0), dim=0) @ gallery.T
            baseline = mean.expand(len(val), -1).numpy()
            pred = ridge_fit_predict(xtrain, ytrain, xval.flatten(0, 1), ALPHA)
            pred = pred.reshape(len(val), repeats, -1)
            for budget in sorted({1, repeats}):
                scores = F.normalize(pred[:, :budget].mean(1), dim=-1) @ gallery.T
                metrics[f"{target}/{mode}/{budget}"] = retrieval_summary(
                    scores.numpy(), baseline, permutations=PERMUTATIONS)
    adjusted = holm_adjust({k: v["permutation_p_top1"] for k, v in metrics.items()})
    for k, value in adjusted.items():
        metrics[k]["holm_p_top1"] = value
    write_json(args.out, {"schema": 1, "protocol": args.protocol, "official_test_opened": False,
                         "manifest_sha256": manifest_sha, "features": provenance, "rae": rae,
                         "stimulus_sha256_digest": stimulus_digest, "clip_sha256": (
                             CLIP_SHA256 if args.clip_features else None), "alpha": ALPHA,
                         "permutations": PERMUTATIONS, "seed": 20261211,
                         "recordings": {s: sorted(r) for s, r in partitions.items()},
                         "shared_recordings": sorted(partitions["train"] & partitions["val"]),
                         "train_presentations": len(train), "train_images": len(set(train_labels)),
                         "validation_images": len(val), "train_ids_sha256": digest(train),
                         "validation_ids_sha256": digest(val), "quality_rejections": rejected,
                         "chance_top1": 1 / len(val), "metrics": metrics})


if __name__ == "__main__":
    main()
