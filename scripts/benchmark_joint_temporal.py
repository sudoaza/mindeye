#!/usr/bin/env python3
"""P3: Compare isolated [0, 0.5) vs contextual [-0.5, 1.0) joint occipital UBM readouts.

Evaluates on identical recording-disjoint presentations:
- isolated_0_0p5: single native 500 ms patch [0.0, 0.5) s (1 patch, no pre/post context)
- context_target_patch: middle patch (index 1, [0.0, 0.5) s) of [-0.5, 1.0) s contextual pass
- context_all_3_patches: all 3 patches of [-0.5, 1.0) s contextual pass
- optional long_context_target_patch / long_context_all_patches: [-0.5, 2.0) s (5 patches)
  with explicit RSVP neighbor auditing.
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
from benchmark_occipital_resolution import CHANNELS, DEPTH, ELECTRODE_SEED, PERMUTATIONS, UBM_REVISION, sattolo_derangement
from benchmark_things_ubm import ALPHA, evaluation_rows, runtime_contract, select_windows, visual_targets
from probe_things_context import QUALITY_REJECTIONS
from mindseye.cache import digest, sha256_file, write_json
from mindseye.datasets.recordings import RecordingManifest, WindowSpec
from mindseye.models.ubm import UBMEncoder
from mindseye.models.ubm_context import capture_ubm_layers, encode_windows, native_recording
from mindseye.stage4_eval import feature_bank, paired_retrieval_difference, retrieval_summary
from mindseye.stage4_readout import fit_joint_readout_suite, save_readout_artifact, verify_readout_artifact

BASE_SPECS = (
    WindowSpec(0.0, 0.5),   # isolated 500 ms onset patch (1 patch)
    WindowSpec(-0.5, 1.0),  # contextual 1.5 s window (3 patches; patch 1 = [0, 0.5))
)
LONG_SPEC = WindowSpec(-0.5, 2.0)  # extended 2.5 s window (5 patches; patch 1 = [0, 0.5))


def extract_joint_temporal_batch(encoder, selected, keys, fif, banks, rejected, *, include_long=False):
    """Extract 8-electrode layer-12 tokens for isolated [0, 0.5), contextual [-0.5, 1.0), and optional [-0.5, 2.0)."""
    specs_cfg = [
        ("isolated_0_0p5", 0, (0.0, 0.5), 1, (0,)),
        ("context_m0p5_1p0", 1, (0.0, 0.5), 3, (1,)),
    ]
    if include_long:
        specs_cfg.append(("long_m0p5_2p0", 2, (0.0, 0.5), 5, (1,)))
    try:
        batch = {}
        channels = selected[keys[0]][0].trial.channels
        index_map = {ch.upper(): i for i, ch in enumerate(channels)}
        occipital = tuple(index_map[ch] for ch in CHANNELS)
        if len(occipital) != len(CHANNELS):
            raise ValueError("missing a locked occipital channel")
        for name, idx, response, n_patches, expected_patch in specs_cfg:
            with capture_ubm_layers(encoder, (DEPTH,)) as captures:
                tokens, patches = encode_windows(
                    encoder, (selected[k][idx] for k in keys), native_fif=fif,
                    target_response=response)
            if patches != expected_patch or tokens.shape[2] != n_patches:
                raise ValueError(f"{name}: unexpected patch geometry {tokens.shape} / {patches}")
            layer = torch.cat(captures[DEPTH])
            torch.testing.assert_close(layer, tokens.flatten(1, 2).float().cpu(), atol=3e-3, rtol=1e-3)
            shaped = layer.reshape_as(tokens)
            batch[name] = shaped[:, occipital].flatten(1).float().cpu()
    except ValueError as exc:
        if not any(str(exc).startswith(reason) for reason in QUALITY_REJECTIONS):
            raise
        if len(keys) == 1:
            rejected[keys[0]] = str(exc)
            return
        mid = len(keys) // 2
        extract_joint_temporal_batch(encoder, selected, keys[:mid], fif, banks, rejected, include_long=include_long)
        extract_joint_temporal_batch(encoder, selected, keys[mid:], fif, banks, rejected, include_long=include_long)
        return
    for name, values in batch.items():
        banks[name].update(zip(keys, values, strict=True))


def audit_rsvp_neighbors(selected, keys, spec_index):
    """Summarize adjacent RSVP stimulus counts inside a window across `keys`."""
    counts = [len(selected[k][spec_index].adjacent) for k in keys]
    return {
        "n_windows": len(counts),
        "min_adjacent_stimuli": int(min(counts)) if counts else 0,
        "median_adjacent_stimuli": float(np.median(counts)) if counts else 0.0,
        "mean_adjacent_stimuli": float(np.mean(counts)) if counts else 0.0,
        "max_adjacent_stimuli": int(max(counts)) if counts else 0,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "native-cache", "features-cache", "out"):
        p.add_argument(f"--{name}", required=True, type=Path)
    p.add_argument("--visual-cache", type=Path)
    p.add_argument("--artifact-out", type=Path, help="optional safetensors path for winning condition readout")
    p.add_argument("--subject", default="sub-01")
    p.add_argument("--holdout", default="ses-04/task-train_run-05")
    p.add_argument("--include-long-context", action="store_true",
                   help="also include [-0.5, 2.0) s window on the matched intersection")
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()

    holdout = ("things-eeg2", args.subject, *args.holdout.split("/"))
    specs = BASE_SPECS + ((LONG_SPEC,) if args.include_long_context else ())
    manifest_sha = sha256_file(args.manifest)
    manifest = RecordingManifest.read(args.manifest)
    selected, partitions = select_windows(manifest, disjoint=True, holdout=holdout, specs=specs)
    if partitions["train"] & partitions["val"]:
        raise ValueError("recording-disjoint invariant failed")

    widths = {
        "isolated_0_0p5": len(CHANNELS) * 1 * 768,
        "context_m0p5_1p0": len(CHANNELS) * 3 * 768,
    }
    if args.include_long_context:
        widths["long_m0p5_2p0"] = len(CHANNELS) * 5 * 768

    encoder = UBMEncoder(size="base", revision=UBM_REVISION, compute_device="cuda")
    encoder.encoder.max_batch_size = args.batch_size
    from huggingface_hub import hf_hub_download
    weights = hf_hub_download(encoder.contract["repo"], "model.safetensors", revision=encoder.revision)
    provenance = {
        "experiment": "joint 8-electrode isolated [0,0.5) vs contextual [-0.5,1.0) temporal comparison",
        "ubm": encoder.contract, "weights_sha256": sha256_file(weights),
        "runtime": runtime_contract(), "depth": DEPTH, "channels": list(CHANNELS),
        "specs": [[s.start_s, s.stop_s] for s in specs], "batch_size": args.batch_size,
        "code": [sha256_file(inspect.getfile(obj)) for obj in (UBMEncoder, capture_ubm_layers, encode_windows)],
    }

    runs = defaultdict(list)
    for key, windows in selected.items():
        runs[windows[0].trial.recording_id].append(key)
    ids, rejected, chunks = [], {}, defaultdict(list)
    positions = {}
    for rid, keys in sorted(runs.items()):
        keys.sort(key=lambda k: selected[k][0].start_sample)
        trial = selected[keys[0]][0].trial
        channel_index = {name.upper(): i for i, name in enumerate(trial.channels)}
        own_positions = {name: trial.positions_m[channel_index[name]] for name in CHANNELS}
        if positions and own_positions != positions:
            raise ValueError("occipital geometry differs between recordings")
        positions = own_positions
        fif = native_recording(trial, args.native_cache)
        win_bounds = [[(w.start_sample, w.stop_sample) for w in selected[key]] for key in keys]

        def extract():
            banks, failures = {m: {} for m in widths}, {}
            for start in range(0, len(keys), args.batch_size):
                extract_joint_temporal_batch(
                    encoder, selected, keys[start:start + args.batch_size], fif,
                    banks, failures, include_long=args.include_long_context)
            good = [k for k in keys if k not in failures]
            return {m: torch.stack([banks[m][k] for k in good]).numpy() for m in widths}, failures

        data, failures = feature_bank(
            args.features_cache, {**provenance, "fif_sha256": sha256_file(fif), "windows": win_bounds},
            keys, widths, extract)
        ids.extend(k for k in keys if k not in failures)
        rejected.update(failures)
        for m, values in data.items():
            chunks[m].append(values)
        print(rid, "retained", len(keys) - len(failures), "rejected", len(failures), flush=True)

    del encoder
    torch.cuda.empty_cache()

    train, val, repeats = evaluation_rows(selected, rejected, disjoint=True, holdout=holdout)
    assert repeats == 1
    row = {key: i for i, key in enumerate(ids)}
    train_rows = torch.tensor([row[k] for k in train])
    val_keys = [keys[0] for keys in val.values()]
    val_rows = torch.tensor([row[k] for k in val_keys])

    rsvp_audit = {
        f"window_{s.start_s}_{s.stop_s}": {
            "train": audit_rsvp_neighbors(selected, train, idx),
            "val": audit_rsvp_neighbors(selected, val_keys, idx),
        }
        for idx, s in enumerate(specs)
    }

    image_paths = {selected[k][0].trial.image_id: selected[k][0].trial.image_path for k in selected}
    wanted = {img: image_paths[img] for img in ({selected[k][0].trial.image_id for k in train} | val.keys())}
    _, targets, rae, stimulus_digest = visual_targets(
        wanted, features_cache=args.visual_cache or args.features_cache, batch_size=args.batch_size)
    target_row = {img: i for i, img in enumerate(sorted(wanted))}
    target = targets["large"]
    train_target_rows = [target_row[selected[k][0].trial.image_id] for k in train]
    ytrain = target[train_target_rows]
    gallery = F.normalize(target[[target_row[img] for img in val]], dim=-1)
    baseline = (F.normalize(target[sorted(set(train_target_rows))].mean(0), dim=0) @ gallery.T).expand(
        len(val), -1).numpy()
    clusters = [selected[k][0].trial.sequence_id for k in val_keys]
    perm = sattolo_derangement(len(val_rows), seed=ELECTRODE_SEED)

    conditions = [
        ("isolated_0_0p5_patch0", "isolated_0_0p5", 1, (0,), [0.0, 0.5], False),
        ("context_m0p5_1p0_patch1", "context_m0p5_1p0", 3, (1,), [-0.5, 1.0], True),
        ("context_m0p5_1p0_all3", "context_m0p5_1p0", 3, (0, 1, 2), [-0.5, 1.0], True),
    ]
    if args.include_long_context:
        conditions.extend([
            ("long_m0p5_2p0_patch1", "long_m0p5_2p0", 5, (1,), [-0.5, 2.0], True),
            ("long_m0p5_2p0_patches12", "long_m0p5_2p0", 5, (1, 2), [-0.5, 2.0], True),
            ("long_m0p5_2p0_all5", "long_m0p5_2p0", 5, (0, 1, 2, 3, 4), [-0.5, 2.0], True),
        ])

    results = {}
    pca_scores = {}
    concat_scores = {}
    saved_models = {}
    for cname, bank_key, n_patches, patch_idx, win_s, is_ctx in conditions:
        tok = torch.from_numpy(np.concatenate(chunks[bank_key])).reshape(-1, len(CHANNELS), n_patches, 768)
        models, raw_preds = fit_joint_readout_suite(
            tok, train_rows, val_rows, ytrain, alpha=ALPHA, pca_k=768, patch_indices=patch_idx)
        cond_metrics = {}
        for rname, raw_pred in raw_preds.items():
            pred = F.normalize(raw_pred, dim=-1)
            sc = (pred @ gallery.T).numpy()
            cond_metrics[rname] = {
                "matched": retrieval_summary(sc, baseline, PERMUTATIONS),
                "derangement": retrieval_summary((pred[perm] @ gallery.T).numpy(), baseline, PERMUTATIONS),
            }
            if rname == "channel_concat_pca768":
                pca_scores[cname] = sc
            elif rname == "channel_concat":
                concat_scores[cname] = sc
        results[cname] = {
            "encoder_input_window_s": win_s,
            "temporal_patches": n_patches,
            "selected_patch_indices": list(patch_idx),
            "contextualized_forward_pass": is_ctx,
            "readouts": cond_metrics,
        }
        saved_models[cname] = (tok, models, raw_preds, win_s, n_patches, patch_idx, is_ctx)

    paired = {}
    for cname in pca_scores:
        if cname != "isolated_0_0p5_patch0":
            paired[f"{cname}_vs_isolated_pca768"] = paired_retrieval_difference(
                pca_scores[cname], pca_scores["isolated_0_0p5_patch0"], clusters, PERMUTATIONS)
            paired[f"{cname}_vs_isolated_concat"] = paired_retrieval_difference(
                concat_scores[cname], concat_scores["isolated_0_0p5_patch0"], clusters, PERMUTATIONS)
        if cname != "context_m0p5_1p0_patch1":
            paired[f"{cname}_vs_context_patch1_pca768"] = paired_retrieval_difference(
                pca_scores[cname], pca_scores["context_m0p5_1p0_patch1"], clusters, PERMUTATIONS)

    best_cond = max(results, key=lambda c: results[c]["readouts"]["channel_concat_pca768"]["matched"]["pairwise_identification"])
    artifact_err = None
    if args.artifact_out is not None:
        tok, models, raw_preds, win_s, n_patches, patch_idx, is_ctx = saved_models[best_cond]
        save_readout_artifact(args.artifact_out, models=models, predictions=raw_preds, contract={
            "subject_id": args.subject, "holdout": "/".join(holdout), "condition": best_cond,
            "gallery_ids": list(val), "validation_sample_ids": val_keys,
            "channels": list(CHANNELS), "positions_head_m": positions,
            "encoder_input_window_s": win_s, "temporal_patches": n_patches,
            "selected_patch_indices": list(patch_idx), "contextualized_forward_pass": is_ctx,
            "token_dim": 768, "ubm_contract": provenance["ubm"],
            "ubm_weights_sha256": provenance["weights_sha256"], "rae_contract": rae,
            "source_manifest_sha256": manifest_sha,
        })
        artifact_err = verify_readout_artifact(args.artifact_out, tok[val_rows], raw_preds, atol=1e-5)

    write_json(args.out, {
        "schema": 1, "official_test_opened": False, "protocol": "recording-disjoint",
        "subject_id": args.subject, "holdout": "/".join(holdout),
        "manifest_sha256": manifest_sha, "train_presentations": len(train),
        "train_images": len(set(selected[k][0].trial.image_id for k in train)),
        "validation_images": len(val), "quality_rejections": len(rejected),
        "train_ids_sha256": digest(train), "validation_ids_sha256": digest(val),
        "rsvp_neighbor_audit": rsvp_audit,
        "best_condition_pca768": best_cond,
        "best_artifact": str(args.artifact_out) if args.artifact_out else None,
        "best_artifact_verification_err": artifact_err,
        "conditions": results, "paired": paired,
    })


if __name__ == "__main__":
    main()
