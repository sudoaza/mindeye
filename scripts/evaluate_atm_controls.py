#!/usr/bin/env python3
"""Evaluate a locked ATM development checkpoint against matched retrieval controls."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mindseye.cache import sha256_file, write_json
from train_atm_dev import Epochs, atm_model, evaluate


def score(predictions, gallery):
    return (F.normalize(predictions, dim=-1) @ F.normalize(gallery, dim=-1).T).argmax(
        dim=-1).eq(torch.arange(len(gallery), device=gallery.device)).float().mean().item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--atm-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        parser.error("ATM evaluation requires a GPU")
    torch.set_num_threads(1)
    protocol = json.loads((args.data / "protocol.json").read_text())
    if protocol["official_test_opened"] or protocol["source_sha256"] != sha256_file(args.manifest):
        parser.error("development manifest/protocol mismatch")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if (checkpoint["protocol"] != protocol
            or checkpoint["features_sha256"] != sha256_file(args.features)):
        parser.error("checkpoint does not match training-only inputs")
    features = torch.load(args.features, map_location="cpu", weights_only=True)["img_features"].to(device)
    ds = Epochs(args.data, "val")
    train = Epochs(args.data, "train")
    gallery_indices = torch.as_tensor(np.unique(ds.labels), device=device, dtype=torch.long)
    train_indices = torch.as_tensor(np.unique(train.labels), device=device, dtype=torch.long)
    if torch.isin(gallery_indices, train_indices).any():
        raise ValueError("validation image overlaps training control pool")
    gallery = features[gallery_indices]
    loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=0)
    model = atm_model(args.atm_root).to(device).eval()
    model.load_state_dict(checkpoint["model"], strict=True)
    metrics = evaluate(model, loader, features, device, gallery_indices)
    sums = torch.zeros((len(gallery), 1024), device=device)
    counts = torch.zeros(len(gallery), device=device)
    targets = {int(v): i for i, v in enumerate(gallery_indices.tolist())}
    with torch.inference_mode():
        for eeg, index in loader:
            predicted = model(eeg.to(device), torch.ones(len(eeg), dtype=torch.long, device=device))
            position = torch.as_tensor([targets[int(i)] for i in index], device=device)
            sums.index_add_(0, position, predicted)
            counts.index_add_(0, position, torch.ones(len(eeg), device=device))
    averaged = sums / counts[:, None]
    if abs(score(averaged, gallery) - metrics["averaged_top1"]) > 1e-6:
        raise ValueError("saved checkpoint and retrieval evaluator disagree")
    gen = torch.Generator(device=device).manual_seed(20200220)
    order = torch.randperm(len(gallery), generator=gen, device=device)
    shifted = order.roll(1)
    derangement = torch.empty_like(order)
    derangement[order] = shifted
    random_latent = torch.randn(averaged.shape, generator=gen, device=device)
    random_latent = random_latent * averaged.std() + averaged.mean()
    no_eeg = features[train_indices].mean(dim=0).expand_as(averaged)
    write_json(args.out, {
        "schema": 1, "official_test_opened": False, "checkpoint_epoch": checkpoint["epoch"],
        "manifest_sha256": protocol["source_sha256"], "features_sha256": checkpoint["features_sha256"],
        "gallery_size": len(gallery), "presentations": len(ds), "eeg": metrics,
        "shuffled_eeg_averaged_top1": score(averaged[derangement], gallery),
        "random_latent_averaged_top1": score(random_latent, gallery),
        "no_eeg_mean_training_feature_averaged_top1": score(no_eeg, gallery),
        "chance_top1": 1 / len(gallery),
    })


if __name__ == "__main__":
    main()
