#!/usr/bin/env python3
"""Verify ATM's training CLIP feature ordering against the versioned THINGS table."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mindseye.cache import sha256_file, write_json
from mindseye.datasets.things_eeg2 import stimulus_index


def audit(root, features):
    import torch

    images = stimulus_index(root)
    ordered = sorted(images.values(), key=lambda item: item.archive_member)
    expected = [f"stim-train{i:05d}" for i in range(1, 16541)]
    if [item.image_id for item in ordered] != expected:
        raise ValueError("ATM sorted folder/filename feature order differs from BIDS tot_img_number")
    data = torch.load(features, map_location="cpu", weights_only=True)
    if (not isinstance(data, dict) or set(data) != {"img_features", "text_features"}
            or not all(isinstance(x, torch.Tensor) and torch.isfinite(x).all()
                       for x in data.values())
            or tuple(data["img_features"].shape) != (16540, 1024)
            or tuple(data["text_features"].shape) != (1654, 1024)):
        raise ValueError("unexpected ATM training feature tensors")
    return {
        "schema": 1, "features_sha256": sha256_file(features),
        "stimuli_sha256": sha256_file(Path(root) / "stimuli" / "stimuli.tsv"),
        "image_features_shape": list(data["img_features"].shape),
        "text_features_shape": list(data["text_features"].shape),
        "image_feature_index": "zero-based tot_img_number - 1; sorted original training folder and filename",
        "official_test_opened": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.out, audit(args.root, args.features))


if __name__ == "__main__":
    main()
