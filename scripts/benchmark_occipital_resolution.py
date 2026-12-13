#!/usr/bin/env python3
"""Locked test of pooled versus channel-preserving layer-12 occipital UBM readouts.

Temporal contract: `layer_12_occipital_tokens` comes from the [-0.5, 1.0) s contextual
UBM forward pass (3 x 100-sample patches at 200 Hz, layout `(N, 8, 3, 768)` stored
flattened C-contiguous as `(N, 18432)`). Patch index 1 corresponds to [0.0, 0.5) s
within that contextualized 3-patch forward pass (NOT an isolated [0.0, 0.5) pass).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import inspect
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_things_ubm import (ALPHA, REFERENCE, evaluation_rows, runtime_contract,
                                  select_windows, visual_targets)
import probe_things_layers as layers
from probe_things_context import ridge_fit_predict
from mindseye.cache import digest, sha256_file, write_json
from mindseye.datasets.recordings import RecordingManifest
from mindseye.models.ubm import UBMEncoder
from mindseye.models.ubm_context import native_recording
from mindseye.stage4_eval import (feature_bank, holm_adjust, paired_retrieval_difference,
                                  retrieval_summary, sattolo_derangement)
from mindseye.stage4_readout import (fit_joint_readout_suite, save_readout_artifact,
                                     verify_readout_artifact)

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


def pca_fit_transform(x_train, x_val, k=768):
    """Project onto the top-k training principal components (unwhitened, training mean only)."""
    mean = x_train.mean(0)
    _, _, v = torch.linalg.svd(x_train - mean, full_matrices=False)
    basis = v[:k].T
    return (x_train - mean) @ basis, (x_val - mean) @ basis


def electrode_readout_bank(tokens, train_rows, val_rows, ytrain, gallery, baseline,
                           *, patch_indices=(1,), alpha=ALPHA):
    """Eight separate per-electrode readouts, channel-preserving concatenation, and PCA-768.

    `tokens` has shape `(N, C, P, D)` from the [-0.5, 1.0) s contextual forward pass.
    PCA-768 projection is followed by per-component training standardization inside ridge
    (effectively whitening PCA coordinates), and ridge penalty scales as `alpha * width / 768`.
    Returns `(metrics, scores, suite_models, raw_predictions)`.
    """
    selected = tokens[:, :, list(patch_indices), :]
    suite_models, suite_preds = fit_joint_readout_suite(
        tokens, train_rows, val_rows, ytrain, alpha=alpha, pca_k=768, patch_indices=patch_indices)
    raw_predictions = dict(suite_preds)
    readout_preds = {
        f"electrode_{name}": ridge_fit_predict(
            selected[train_rows, e].flatten(1), ytrain, selected[val_rows, e].flatten(1), alpha)
        for e, name in enumerate(CHANNELS)
    }
    readout_preds["channel_concat"] = suite_preds["channel_concat"]
    readout_preds["channel_concat_pca768"] = suite_preds["channel_concat_pca768"]

    perm = sattolo_derangement(len(val_rows))
    scores, metrics = {}, {}
    for name, raw_pred in readout_preds.items():
        pred = F.normalize(raw_pred, dim=-1)
        scores[name] = (pred @ gallery.T).numpy()
        metrics[name] = {
            "matched": retrieval_summary(scores[name], baseline, PERMUTATIONS),
            "derangement": retrieval_summary((pred[perm] @ gallery.T).numpy(), baseline, PERMUTATIONS),
        }
    adjusted = holm_adjust({name: m["matched"]["permutation_p_top1"] for name, m in metrics.items()})
    for name, value in adjusted.items():
        metrics[name]["matched"]["holm_p_top1"] = value
    return metrics, scores, suite_models, raw_predictions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "native-cache", "features-cache", "predictions-out", "out"):
        p.add_argument(f"--{name}", required=True, type=Path)
    p.add_argument("--visual-cache", type=Path,
                   help="optional separate feature-bank cache for shared Large RAE visual targets")
    p.add_argument("--reference-artifact", type=Path,
                   help="historical cohort to match exactly (default sub-01 ses-04 holdout only)")
    p.add_argument("--reuse-provenance-from", type=Path,
                   help="existing benchmark JSON whose verified feature/RAE bank provenance to reuse")
    p.add_argument("--subject", default="sub-01", help="THINGS-EEG2 subject ID (e.g. sub-01, sub-02)")
    p.add_argument("--holdout", default="ses-04/task-train_run-05",
                   help="held-out recording as session/run within --subject")
    p.add_argument("--patch-indices", type=int, nargs="+", default=(1,),
                   help="contextual patch indices from [-0.5, 1.0) (default: 1 = [0, 0.5) middle patch)")
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()
    patch_indices = tuple(args.patch_indices)
    if not patch_indices or any(i not in (0, 1, 2) for i in patch_indices) or len(set(patch_indices)) != len(patch_indices):
        p.error("--patch-indices must be distinct values in {0, 1, 2}")
    holdout = ("things-eeg2", args.subject, *args.holdout.split("/"))
    if len(holdout) != 4:
        p.error("--holdout must have the form session/run")
    if args.reference_artifact is not None and holdout != REFERENCE:
        p.error("--reference-artifact only applies to the historical sub-01 ses-04 holdout")
    manifest_sha = sha256_file(args.manifest)
    manifest = RecordingManifest.read(args.manifest)
    selected, partitions = select_windows(manifest, disjoint=True, holdout=holdout)
    if partitions["train"] & partitions["val"]:
        raise ValueError("recording-disjoint invariant failed")

    reuse_meta = json.loads(args.reuse_provenance_from.read_text()) if args.reuse_provenance_from else None
    encoder = None
    if reuse_meta is not None:
        provenance = dict(reuse_meta["features"])
    else:
        encoder = UBMEncoder(size="base", revision=UBM_REVISION, compute_device="cuda")
        encoder.encoder.max_batch_size = args.batch_size
        from huggingface_hub import hf_hub_download
        weights = hf_hub_download(encoder.contract["repo"], "model.safetensors",
                                  revision=encoder.revision)
        provenance = {
            "experiment": "fixed layer-12 pooled versus channel-preserving occipital readout",
            "ubm": encoder.contract, "weights_sha256": sha256_file(weights),
            "runtime": runtime_contract(), "depth": DEPTH, "channels": CHANNELS,
            "encoder_input_window_s": [-0.5, 1.0], "patches": 3, "target_patch": 1,
            "contextualized_forward_pass": True, "batch_size": args.batch_size,
            "code": [sha256_file(inspect.getfile(obj)) for obj in
                     (layers, UBMEncoder, layers.capture_ubm_layers)],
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
            if encoder is None:
                raise RuntimeError(f"--reuse-provenance-from missed cache for {rid}")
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
    if encoder is not None:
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
    visual_cache = args.visual_cache or args.features_cache
    rae_override = reuse_meta["rae"] if reuse_meta is not None else None
    try:
        _, targets, rae, stimulus_digest = visual_targets(
            wanted, features_cache=visual_cache, batch_size=args.batch_size,
            contract_override=rae_override)
    except RuntimeError:
        _, targets, rae, stimulus_digest = visual_targets(
            wanted, features_cache=visual_cache, batch_size=args.batch_size)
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
    bank_metrics, bank_scores, suite_models, raw_suite_preds = electrode_readout_bank(
        token_view, train_rows, val_rows, ytrain, gallery, baseline, patch_indices=patch_indices)
    bank_paired = paired_retrieval_difference(
        bank_scores["channel_concat"], scores["occipital_mean"], clusters, PERMUTATIONS)
    control_paired = paired_retrieval_difference(
        bank_scores["channel_concat_pca768"], scores["occipital_mean"], clusters, PERMUTATIONS)

    all_raw_predictions = {**predictions, **raw_suite_preds}
    artifact_contract = {
        "subject_id": args.subject,
        "holdout": "/".join(holdout),
        "gallery_ids": list(val),
        "validation_sample_ids": val_keys,
        "channels": list(CHANNELS),
        "positions_head_m": positions,
        "encoder_input_window_s": [-0.5, 1.0],
        "temporal_patches": 3,
        "target_patch_index": 1,
        "selected_patch_indices": list(patch_indices),
        "target_patch_span_s": [0.0, 0.5],
        "contextualized_forward_pass": True,
        "tensor_layout": "(N, channel, patch, dim) stored C-contiguous flattened (N, 18432)",
        "token_dim": 768,
        "ubm_contract": provenance["ubm"],
        "ubm_weights_sha256": provenance["weights_sha256"],
        "rae_contract": rae,
        "source_manifest_sha256": manifest_sha,
        "train_ids_sha256": digest(train),
        "validation_ids_sha256": digest(val),
    }
    save_readout_artifact(
        args.predictions_out, models=suite_models,
        predictions=all_raw_predictions, contract=artifact_contract)
    standalone_max_abs_err = verify_readout_artifact(
        args.predictions_out, token_view[val_rows], raw_suite_preds, atol=1e-5)

    write_json(args.out, {
        "schema": 2, "official_test_opened": False, "protocol": "recording-disjoint",
        "subject_id": args.subject,
        "hypothesis": "channel-preserving layer-12 contextual occipital readout improves over occipital averaging",
        "practical_delta_pairwise": .01, "decision_metric": "pairwise_identification",
        "manifest_sha256": manifest_sha, "holdout": "/".join(holdout),
        "reference_artifact_sha256": (sha256_file(args.reference_artifact)
                                      if args.reference_artifact is not None else None),
        "train_ids_sha256": digest(train), "validation_ids_sha256": digest(val),
        "prediction_artifact": str(args.predictions_out),
        "prediction_artifact_sha256": sha256_file(args.predictions_out),
        "standalone_inference_max_abs_err": standalone_max_abs_err,
        "features": provenance, "rae": rae, "stimulus_sha256_digest": stimulus_digest,
        "train_presentations": len(train), "train_images": len(set(
            selected[key][0].trial.image_id for key in train)),
        "validation_images": len(val), "quality_rejections": rejected,
        "channels": list(CHANNELS), "positions_head_m": positions,
        "temporal_contract": {
            "encoder_input_window_s": [-0.5, 1.0],
            "temporal_patches": 3,
            "target_patch_index": 1,
            "selected_patch_indices": list(patch_indices),
            "target_patch_span_s": [0.0, 0.5],
            "contextualized_forward_pass": True,
            "tensor_layout": "(N, 8, 3, 768) flattened C-contiguous (N, 18432)",
        },
        "pca_interpretation": {
            "pca_post_standardization_whitening": True,
            "dimension_dependent_ridge_penalty": "alpha * feature_width / 768",
            "note": (
                "PCA-768 is followed by per-component training standardization inside ridge "
                "(effectively whitening coordinates) and uses penalty=100 vs penalty=800 for "
                "6,144-dim concatenation; it does not isolate electrode structure from every "
                "regularization and normalization effect."
            ),
        },
        "temporal_patches": 3, "target_patch": 1, "permutations_and_bootstraps": PERMUTATIONS,
        "metrics": metrics, "paired": paired,
        "electrode_bank": {
            "alpha": ALPHA, "seed": ELECTRODE_SEED, "readouts": list(bank_metrics),
            "selected_patch_indices": list(patch_indices),
            "primary_contrast": "channel_concat_vs_occipital_mean",
            "primary_paired": bank_paired,
            "dimension_control": "channel_concat_pca768_vs_occipital_mean",
            "dimension_control_paired": control_paired, "metrics": bank_metrics,
        },
    })


if __name__ == "__main__":
    main()
