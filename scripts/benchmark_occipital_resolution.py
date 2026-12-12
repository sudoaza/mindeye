#!/usr/bin/env python3
"""Locked test of pooled versus electrode-specific layer-12 occipital UBM readouts."""
from __future__ import annotations

import argparse
from collections import defaultdict
import inspect
import json
from pathlib import Path
import sys

import numpy as np
from safetensors.numpy import save_file
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_things_ubm import (ALPHA, REFERENCE, evaluation_rows, runtime_contract,
                                  select_windows, visual_targets)
import probe_things_layers as layers
from probe_things_context import ridge_fit_predict
from mindseye.cache import atomic_path, canonical, digest, sha256_file, write_json
from mindseye.datasets.recordings import RecordingManifest
from mindseye.models.ubm import UBMEncoder
from mindseye.models.ubm_context import native_recording
from mindseye.stage4_eval import (feature_bank, holm_adjust, paired_retrieval_difference,
                                  retrieval_summary)

UBM_REVISION = "c1037dab736c085c169bac5eccf19ce5b40ca60e"
DEPTH = 12
CHANNELS = ("O1", "OZ", "O2", "PO3", "PO4", "PO7", "PO8", "POZ")
MODES = ("onset_target", "layer_12_target", "layer_12_all", "layer_12_occipital",
         "layer_12_occipital_tokens")
WIDTHS = {**dict.fromkeys(MODES[:4], 768), MODES[4]: len(CHANNELS) * 3 * 768}
PERMUTATIONS = 4096


def predict_readouts(features, train_rows, val_rows, ytrain, alpha=ALPHA):
    """Fit the three pre-specified readouts; no outer-validation model selection."""
    predictions = {}
    for name, mode in (("global_mean", "layer_12_target"),
                       ("occipital_mean", "layer_12_occipital")):
        predictions[name] = ridge_fit_predict(
            features[mode][train_rows], ytrain, features[mode][val_rows], alpha)
    tokens = features["layer_12_occipital_tokens"].reshape(-1, len(CHANNELS), 3, 768)
    # Electrode-specific linear maps retain electrode identity until visual prediction.
    # Their fixed arithmetic mean has no validation-fitted combiner.
    predictions["electrode_specific"] = torch.stack([
        ridge_fit_predict(tokens[train_rows, electrode, 1], ytrain,
                          tokens[val_rows, electrode, 1], alpha)
        for electrode in range(len(CHANNELS))
    ]).mean(0)
    return predictions


ELECTRODE_SEED = 20261212


def sattolo_derangement(n, seed=ELECTRODE_SEED):
    """Single n-cycle: no validation image keeps its own EEG readout."""
    perm = np.arange(n)
    rng = np.random.default_rng(seed)
    for i in range(n - 1, 0, -1):
        j = rng.integers(0, i)
        perm[i], perm[j] = perm[j], perm[i]
    return torch.from_numpy(perm)


def pca_fit_transform(x_train, x_val, k=768):
    """Project onto the top-k training principal components (unwhitened, training mean only)."""
    mean = x_train.mean(0)
    _, _, v = torch.linalg.svd(x_train - mean, full_matrices=False)
    basis = v[:k].T
    return (x_train - mean) @ basis, (x_val - mean) @ basis


def electrode_readout_bank(tokens, train_rows, val_rows, ytrain, gallery, baseline):
    """Eight separate per-electrode readouts, one channel-preserving concatenation, and its
    dimension-matched PCA-768 control. Every readout is fit on training presentations only
    and scored on its own; nothing is averaged across electrodes or selected on validation.
    """
    flat = tokens.flatten(1)
    readouts = {f"electrode_{name}": (tokens[train_rows, e], tokens[val_rows, e])
                for e, name in enumerate(CHANNELS)}
    readouts["channel_concat"] = (flat[train_rows], flat[val_rows])
    readouts["channel_concat_pca768"] = pca_fit_transform(flat[train_rows], flat[val_rows])
    perm = sattolo_derangement(len(val_rows))
    scores, metrics = {}, {}
    for name, (x_train, x_val) in readouts.items():
        pred = F.normalize(ridge_fit_predict(x_train, ytrain, x_val, ALPHA), dim=-1)
        scores[name] = (pred @ gallery.T).numpy()
        metrics[name] = {
            "matched": retrieval_summary(scores[name], baseline, PERMUTATIONS),
            "derangement": retrieval_summary((pred[perm] @ gallery.T).numpy(), baseline, PERMUTATIONS),
        }
    adjusted = holm_adjust({name: m["matched"]["permutation_p_top1"] for name, m in metrics.items()})
    for name, value in adjusted.items():
        metrics[name]["matched"]["holm_p_top1"] = value
    return metrics, scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "native-cache", "features-cache", "predictions-out", "out"):
        p.add_argument(f"--{name}", required=True, type=Path)
    p.add_argument("--reference-artifact", type=Path,
                   help="historical cohort to match exactly (default holdout only)")
    p.add_argument("--holdout", default="ses-04/task-train_run-05",
                   help="held-out recording as session/run within sub-01")
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()
    holdout = ("things-eeg2", "sub-01", *args.holdout.split("/"))
    if args.reference_artifact is not None and holdout != REFERENCE:
        p.error("--reference-artifact only applies to the historical holdout")
    manifest_sha = sha256_file(args.manifest)
    manifest = RecordingManifest.read(args.manifest)
    selected, partitions = select_windows(manifest, disjoint=True, holdout=holdout)
    if partitions["train"] & partitions["val"]:
        raise ValueError("recording-disjoint invariant failed")
    encoder = UBMEncoder(size="base", revision=UBM_REVISION, compute_device="cuda")
    encoder.encoder.max_batch_size = args.batch_size
    from huggingface_hub import hf_hub_download
    weights = hf_hub_download(encoder.contract["repo"], "model.safetensors",
                              revision=encoder.revision)
    provenance = {
        "experiment": "fixed layer-12 pooled versus electrode-specific occipital readout",
        "ubm": encoder.contract, "weights_sha256": sha256_file(weights),
        "runtime": runtime_contract(), "depth": DEPTH, "channels": CHANNELS,
        "patches": 3, "target_patch": 1, "batch_size": args.batch_size,
        "code": [sha256_file(inspect.getfile(obj)) for obj in
                 (main, layers, UBMEncoder, layers.capture_ubm_layers)],
    }
    runs = defaultdict(list)
    for key, (window, _) in selected.items():
        runs[window.trial.recording_id].append(key)
    ids, rejected, chunks = [], {}, defaultdict(list)
    positions = {}
    for rid, keys in sorted(runs.items()):
        keys.sort(key=lambda k: selected[k][0].start_sample)
        trial = selected[keys[0]][0].trial
        channel_index = {name.upper(): i for i, name in enumerate(trial.channels)}
        if any(name not in channel_index for name in CHANNELS):
            raise ValueError(f"{rid}: missing a locked occipital channel")
        own_positions = {name: trial.positions_m[channel_index[name]] for name in CHANNELS}
        if positions and own_positions != positions:
            raise ValueError("locked occipital geometry differs between recordings")
        positions = own_positions
        fif = native_recording(trial, args.native_cache)
        windows = [[(w.start_sample, w.stop_sample) for w in selected[key]] for key in keys]

        def extract():
            banks, failures = {mode: {} for mode in MODES}, {}
            for start in range(0, len(keys), args.batch_size):
                layers.extract_layers(
                    encoder, selected, keys[start:start + args.batch_size], fif, (DEPTH,),
                    banks, failures, spatial=True, preserve_occipital=True,
                    occipital_channels=CHANNELS)
            good = [key for key in keys if key not in failures]
            return {mode: torch.stack([banks[mode][key] for key in good]).numpy()
                    for mode in MODES}, failures

        data, failures = feature_bank(
            args.features_cache, {**provenance, "fif_sha256": sha256_file(fif),
                                  "windows": windows}, keys, WIDTHS, extract)
        ids.extend(key for key in keys if key not in failures)
        rejected.update(failures)
        for mode, values in data.items():
            chunks[mode].append(values)
        print(rid, "retained", len(keys) - len(failures), "rejected", len(failures), flush=True)
    features = {mode: torch.from_numpy(np.concatenate(parts)) for mode, parts in chunks.items()}
    token_view = features["layer_12_occipital_tokens"].reshape(-1, len(CHANNELS), 3, 768)
    torch.testing.assert_close(token_view[:, :, 1].mean(1),
                               features["layer_12_occipital"], atol=1e-6, rtol=1e-5)
    del encoder
    torch.cuda.empty_cache()

    train, val, repeats = evaluation_rows(selected, rejected, disjoint=True, holdout=holdout)
    if repeats != 1:
        raise ValueError("primary experiment requires one validation presentation")
    row = {key: i for i, key in enumerate(ids)}
    train_rows = torch.tensor([row[key] for key in train])
    val_keys = [keys[0] for keys in val.values()]
    val_rows = torch.tensor([row[key] for key in val_keys])
    if args.reference_artifact is not None:
        reference = json.loads(args.reference_artifact.read_text())
        if (reference["train_ids_sha256"] != digest(train)
                or reference["validation_ids_sha256"] != digest(val)
                or reference["quality_rejections"] != rejected):
            raise ValueError("granular extraction cohort differs from the historical full benchmark")
    image_paths = {}
    for window, _ in selected.values():
        image_paths.setdefault(window.trial.image_id, window.trial.image_path)
    wanted = {image: image_paths[image] for image in
              ({selected[key][0].trial.image_id for key in train} | val.keys())}
    _, targets, rae, stimulus_digest = visual_targets(
        wanted, features_cache=args.features_cache, batch_size=args.batch_size)
    visual_ids = sorted(wanted)
    target_row = {image: i for i, image in enumerate(visual_ids)}
    target = targets["large"]
    train_target_rows = [target_row[selected[key][0].trial.image_id] for key in train]
    ytrain = target[train_target_rows]
    gallery = F.normalize(target[[target_row[image] for image in val]], dim=-1)
    predictions = predict_readouts(features, train_rows, val_rows, ytrain)
    scores = {name: (F.normalize(pred, dim=-1) @ gallery.T).numpy()
              for name, pred in predictions.items()}
    baseline = (F.normalize(target[sorted(set(train_target_rows))].mean(0), dim=0) @ gallery.T).expand(
        len(val), -1).numpy()
    metrics = {name: retrieval_summary(score, baseline, PERMUTATIONS)
               for name, score in scores.items()}
    clusters = [selected[key][0].trial.sequence_id for key in val_keys]
    paired = {
        "electrode_specific_vs_occipital_mean": paired_retrieval_difference(
            scores["electrode_specific"], scores["occipital_mean"], clusters, PERMUTATIONS),
        "occipital_mean_vs_global_mean": paired_retrieval_difference(
            scores["occipital_mean"], scores["global_mean"], clusters, PERMUTATIONS),
    }
    tokens = features["layer_12_occipital_tokens"].reshape(-1, len(CHANNELS), 3, 768)[:, :, 1]
    bank_metrics, bank_scores = electrode_readout_bank(
        tokens, train_rows, val_rows, ytrain, gallery, baseline)
    bank_paired = paired_retrieval_difference(
        bank_scores["channel_concat"], scores["occipital_mean"], clusters, PERMUTATIONS)
    control_paired = paired_retrieval_difference(
        bank_scores["channel_concat_pca768"], scores["occipital_mean"], clusters, PERMUTATIONS)
    prediction_arrays = {f"prediction_{name}": value.numpy()
                         for name, value in predictions.items()}
    with atomic_path(args.predictions_out) as tmp:
        save_file(prediction_arrays, tmp, metadata={"contract": canonical({
            "gallery_ids": list(val), "validation_sample_ids": val_keys,
            "channels": CHANNELS, "positions_head_m": positions,
            "source_manifest_sha256": manifest_sha,
        })})
    write_json(args.out, {
        "schema": 1, "official_test_opened": False, "protocol": "recording-disjoint",
        "hypothesis": "electrode-specific layer-12 target-patch maps improve over occipital averaging",
        "practical_delta_pairwise": .01, "decision_metric": "pairwise_identification",
        "manifest_sha256": manifest_sha, "holdout": "/".join(holdout),
        "reference_artifact_sha256": (sha256_file(args.reference_artifact)
                                      if args.reference_artifact is not None else None),
        "train_ids_sha256": digest(train), "validation_ids_sha256": digest(val),
        "prediction_artifact": str(args.predictions_out),
        "prediction_artifact_sha256": sha256_file(args.predictions_out),
        "features": provenance, "rae": rae, "stimulus_sha256_digest": stimulus_digest,
        "train_presentations": len(train), "train_images": len(set(
            selected[key][0].trial.image_id for key in train)),
        "validation_images": len(val), "quality_rejections": rejected,
        "channels": CHANNELS, "positions_head_m": positions, "temporal_patches": 3,
        "target_patch": 1, "permutations_and_bootstraps": PERMUTATIONS,
        "metrics": metrics, "paired": paired,
        "electrode_bank": {
            "alpha": ALPHA, "seed": ELECTRODE_SEED, "readouts": list(bank_metrics),
            "primary_contrast": "channel_concat_vs_occipital_mean",
            "primary_paired": bank_paired,
            "dimension_control": "channel_concat_pca768_vs_occipital_mean",
            "dimension_control_paired": control_paired, "metrics": bank_metrics,
        },
    })


if __name__ == "__main__":
    main()
