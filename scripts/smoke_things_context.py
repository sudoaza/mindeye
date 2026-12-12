#!/usr/bin/env python3
"""Smoke-test native frozen UBM on matched real THINGS onset and pre-onset windows."""
import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mindseye.cache import sha256_file, write_json
from mindseye.datasets.recordings import RecordingManifest, WindowSpec
from mindseye.models.ubm import UBMEncoder
from mindseye.models.ubm_context import encode_windows, native_recording


def matched_windows(manifest):
    specs = (WindowSpec(0., 1.), WindowSpec(-.5, 1.))
    eligible = [{w.trial.sample_id: w for w in manifest.windows(
        spec, protect_validation=True) if w.rejection is None and w.trial.split == "val"}
        for spec in specs]
    common = sorted(eligible[0].keys() & eligible[1].keys())
    if not common:
        raise ValueError("no matched eligible development-validation presentations")
    key = common[0]
    return specs, (eligible[0][key], eligible[1][key])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = RecordingManifest.read(args.manifest)
    if any(t.official_split != "train" for t in manifest.trials):
        parser.error("development manifest must not contain official-test rows")
    specs, windows = matched_windows(manifest)
    encoder = UBMEncoder(size="base", revision="v0.1", compute_device="cuda")
    encoder.encoder.max_batch_size = 1
    encoder.encoder.progress = False
    fif = native_recording(windows[0].trial, args.cache_dir)
    results = []
    for spec, window in zip(specs, windows, strict=True):
        with torch.inference_mode():
            tokens, target_patches = encode_windows(encoder, (window,), native_fif=fif)
        results.append({
            "window_s": [spec.start_s, spec.stop_s], "token_shape": list(tokens.shape),
            "target_patches": list(target_patches), "onset_offset_s": window.onset_offset_s,
            "adjacent_count": len(window.adjacent),
            "target_token_norm": float(tokens[:, :, target_patches].float().norm().item()),
        })
    if results[0]["token_shape"][2] != 2 or results[1]["token_shape"][2] != 3:
        raise ValueError("unexpected temporal patch counts")
    write_json(args.out, {
        "schema": 1, "official_test_opened": False,
        "manifest_sha256": sha256_file(args.manifest),
        "sample_id": windows[0].trial.sample_id, "image_id": windows[0].trial.image_id,
        "recording_id": windows[0].trial.recording_id,
        "native_fif_sha256": sha256_file(fif), "ubm": encoder.contract,
        "results": results,
        "interpretation": "encoder compatibility and timing only; not a decoding benchmark",
    })


if __name__ == "__main__":
    main()
