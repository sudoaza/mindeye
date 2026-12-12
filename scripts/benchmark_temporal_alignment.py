#!/usr/bin/env python3
"""Locked temporal-alignment test of native 500 ms occipital UBM patches."""
from __future__ import annotations

import argparse
from collections import defaultdict
import inspect
from pathlib import Path
import sys

import numpy as np
from safetensors.numpy import save_file
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_things_ubm import (ALPHA, REFERENCE, evaluation_rows, runtime_contract,
                                  visual_targets)
import probe_things_layers as layers
from probe_things_context import QUALITY_REJECTIONS, ridge_fit_predict
from mindseye.cache import atomic_path, canonical, sha256_file, write_json
from mindseye.datasets.recordings import RecordingManifest, WindowSpec
from mindseye.models.ubm import UBMEncoder
from mindseye.models.ubm_context import capture_ubm_layers, encode_windows, native_recording
from mindseye.stage4_eval import feature_bank, paired_retrieval_difference, retrieval_summary

UBM_REVISION = "c1037dab736c085c169bac5eccf19ce5b40ca60e"
DEPTH = 12
CHANNELS = ("O1", "OZ", "O2", "PO3", "PO4", "PO7", "PO8", "POZ")
# Native 500 ms patches at three onset offsets, plus the previous contextual reference.
CONDITIONS = (
    ("early", WindowSpec(-.2, .3), (-.2, .3), 0),
    ("onset", WindowSpec(0., .5), (0., .5), 0),
    ("late", WindowSpec(.2, .7), (.2, .7), 0),
    ("context", WindowSpec(-.5, 1.), (0., .5), 1),
)
MODES = tuple(name for name, *_ in CONDITIONS)
PERMUTATIONS = 4096
PRACTICAL_DELTA = .01


def select_temporal_windows(manifest):
    """Recording-disjoint presentations eligible in every locked temporal window."""
    if any(t.official_split != "train" or (t.dataset, t.subject_id) != REFERENCE[:2]
           for t in manifest.trials):
        raise ValueError("only sub-01 official-training manifest rows are allowed")
    eligible = []
    for _, spec, *_ in CONDITIONS:
        eligible.append({w.trial.sample_id: w for w in manifest.windows(spec, protect_validation=True)
                         if w.rejection is None and w.trial.split in {"train", "val"}})
    common = set.intersection(*(set(rows) for rows in eligible))
    selected = {}
    for key in sorted(common):
        w = eligible[0][key]
        is_reference = w.trial.recording_id == REFERENCE
        if is_reference != (w.trial.split == "val"):
            continue
        selected[key] = tuple(rows[key] for rows in eligible)
    partitions = {s: {v[0].trial.recording_id for v in selected.values() if v[0].trial.split == s}
                  for s in ("train", "val")}
    if not all(partitions.values()) or partitions["train"] & partitions["val"]:
        raise ValueError("invalid recording-disjoint temporal partition")
    return selected, partitions


def extract_temporal(encoder, selected, keys, fif, features, rejected):
    """Accept a presentation only when every temporal condition passes the quality gate."""
    try:
        batch = {}
        for index, (name, _spec, response, patch) in enumerate(CONDITIONS):
            with capture_ubm_layers(encoder, (DEPTH,)) as captures:
                tokens, patches = encode_windows(
                    encoder, (selected[key][index] for key in keys), native_fif=fif,
                    target_response=response)
            if patches != (patch,) or tokens.shape[2] != (3 if name == "context" else 1):
                raise ValueError("unexpected temporal patch geometry")
            layer = torch.cat(captures[DEPTH])
            torch.testing.assert_close(layer, tokens.flatten(1, 2).float().cpu(),
                                       atol=3e-3, rtol=1e-3)
            channels = selected[keys[0]][index].trial.channels
            index_map = {channel.upper(): i for i, channel in enumerate(channels)}
            occipital = tuple(index_map[channel] for channel in CHANNELS)
            if len(occipital) != len(CHANNELS):
                raise ValueError("missing a locked occipital channel")
            batch[name] = tokens[:, occipital, patch].float().mean(1).cpu()
    except ValueError as exc:
        if not any(str(exc).startswith(reason) for reason in QUALITY_REJECTIONS):
            raise
        if len(keys) == 1:
            rejected[keys[0]] = str(exc)
            return
        middle = len(keys) // 2
        extract_temporal(encoder, selected, keys[:middle], fif, features, rejected)
        extract_temporal(encoder, selected, keys[middle:], fif, features, rejected)
        return
    for name, values in batch.items():
        features[name].update(zip(keys, values, strict=True))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "native-cache", "features-cache", "predictions-out", "out"):
        p.add_argument(f"--{name}", required=True, type=Path)
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()
    if args.batch_size < 1:
        p.error("--batch-size must be positive")
    manifest_sha = sha256_file(args.manifest)
    selected, partitions = select_temporal_windows(RecordingManifest.read(args.manifest))
    if partitions["train"] & partitions["val"]:
        raise ValueError("recording-disjoint invariant failed")
    encoder = UBMEncoder(size="base", revision=UBM_REVISION, compute_device="cuda")
    encoder.encoder.max_batch_size = args.batch_size
    from huggingface_hub import hf_hub_download
    weights = hf_hub_download(encoder.contract["repo"], "model.safetensors",
                              revision=encoder.revision)
    provenance = {
        "experiment": "native 500 ms occipital temporal alignment at locked onset offsets",
        "ubm": encoder.contract, "weights_sha256": sha256_file(weights),
        "runtime": runtime_contract(), "depth": DEPTH, "channels": CHANNELS,
        "conditions": [[n, s.start_s, s.stop_s, list(r), patch]
                       for n, s, r, patch in CONDITIONS],
        "batch_size": args.batch_size,
        "code": [sha256_file(inspect.getfile(obj)) for obj in
                 (main, layers, UBMEncoder, capture_ubm_layers)],
    }
    runs = defaultdict(list)
    for key, windows in selected.items():
        runs[windows[0].trial.recording_id].append(key)
    ids, rejected, chunks = [], {}, defaultdict(list)
    for rid, keys in sorted(runs.items()):
        keys.sort(key=lambda k: selected[k][0].start_sample)
        trial = selected[keys[0]][0].trial
        fif = native_recording(trial, args.native_cache)
        windows = [[(w.start_sample, w.stop_sample) for w in selected[key]] for key in keys]

        def extract():
            banks, failures = {mode: {} for mode in MODES}, {}
            for start in range(0, len(keys), args.batch_size):
                extract_temporal(encoder, selected, keys[start:start + args.batch_size],
                                 fif, banks, failures)
            good = [key for key in keys if key not in failures]
            return {mode: torch.stack([banks[mode][key] for key in good]).numpy()
                    for mode in MODES}, failures

        data, failures = feature_bank(
            args.features_cache, {**provenance, "fif_sha256": sha256_file(fif),
                                  "windows": windows}, keys, dict.fromkeys(MODES, 768), extract)
        ids.extend(key for key in keys if key not in failures)
        rejected.update(failures)
        for mode, values in data.items():
            chunks[mode].append(values)
        print(rid, "retained", len(keys) - len(failures), "rejected", len(failures), flush=True)
    features = {mode: torch.from_numpy(np.concatenate(parts)) for mode, parts in chunks.items()}
    del encoder
    torch.cuda.empty_cache()

    # evaluation_rows expects (window, ...) tuples; use the first condition as the identity source.
    train, val, repeats = evaluation_rows(selected, rejected, disjoint=True)
    if repeats != 1:
        raise ValueError("primary temporal experiment requires one validation presentation")
    row = {key: i for i, key in enumerate(ids)}
    train_rows = torch.tensor([row[key] for key in train])
    val_keys = [keys[0] for keys in val.values()]
    val_rows = torch.tensor([row[key] for key in val_keys])
    image_paths = {}
    for windows in selected.values():
        image_paths.setdefault(windows[0].trial.image_id, windows[0].trial.image_path)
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
    predictions = {
        mode: ridge_fit_predict(features[mode][train_rows], ytrain, features[mode][val_rows], ALPHA)
        for mode in MODES
    }
    scores = {name: (F.normalize(pred, dim=-1) @ gallery.T).numpy()
              for name, pred in predictions.items()}
    baseline = (F.normalize(target[sorted(set(train_target_rows))].mean(0), dim=0) @ gallery.T).expand(
        len(val), -1).numpy()
    metrics = {name: retrieval_summary(score, baseline, PERMUTATIONS)
               for name, score in scores.items()}
    clusters = [selected[key][0].trial.sequence_id for key in val_keys]
    paired = {
        f"{name}_vs_onset": paired_retrieval_difference(
            scores[name], scores["onset"], clusters, PERMUTATIONS)
        for name in MODES if name != "onset"
    }
    with atomic_path(args.predictions_out) as tmp:
        save_file({f"prediction_{name}": value.numpy() for name, value in predictions.items()},
                  tmp, metadata={"contract": canonical({
                      "gallery_ids": list(val), "validation_sample_ids": val_keys,
                      "channels": CHANNELS, "conditions": MODES,
                      "source_manifest_sha256": manifest_sha,
                  })})
    best = max((name for name in MODES if name != "onset"),
               key=lambda name: paired[f"{name}_vs_onset"]["pairwise"]["delta"])
    best_pair = paired[f"{best}_vs_onset"]["pairwise"]
    decision = (
        "accept temporal offset" if (
            best_pair["delta"] >= PRACTICAL_DELTA
            and best_pair["cluster_bootstrap_95_ci"][0] > 0)
        else "keep onset [0, 0.5) native patch as temporal baseline"
    )
    write_json(args.out, {
        "schema": 1, "official_test_opened": False, "protocol": "recording-disjoint",
        "hypothesis": "a locked native 500 ms occipital offset improves over onset [0, 0.5)",
        "practical_delta_pairwise": PRACTICAL_DELTA, "decision_metric": "pairwise_identification",
        "decision": decision, "best_vs_onset": best,
        "manifest_sha256": manifest_sha,
        "prediction_artifact": str(args.predictions_out),
        "prediction_artifact_sha256": sha256_file(args.predictions_out),
        "features": provenance, "rae": rae, "stimulus_sha256_digest": stimulus_digest,
        "recordings": {s: sorted(r) for s, r in partitions.items()},
        "shared_recordings": [],
        "train_presentations": len(train),
        "train_images": len(set(selected[key][0].trial.image_id for key in train)),
        "validation_images": len(val), "quality_rejections": rejected,
        "channels": CHANNELS, "permutations_and_bootstraps": PERMUTATIONS,
        "metrics": metrics, "paired": paired,
    })


if __name__ == "__main__":
    main()
