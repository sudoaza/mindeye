#!/usr/bin/env python3
"""Train ATM's full-attention model on THINGS train-derived validation, never official test."""
import argparse
import json
import os
from pathlib import Path
import random
import sys
import types

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mindseye.cache import sha256_file


class Epochs(Dataset):
    def __init__(self, root, split):
        self.eeg = np.load(root / f"{split}.npy", mmap_mode="r")
        with (root / f"{split}.jsonl").open() as stream:
            self.labels = np.asarray([json.loads(line)["feature_index"] for line in stream], dtype=np.int64)
        if self.eeg.shape != (len(self.labels), 63, 250) or len(self.labels) == 0:
            raise ValueError(f"invalid {split} development epochs")
        if self.labels.min() < 0 or self.labels.max() >= 16540:
            raise ValueError("training-only CLIP index out of bounds")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return torch.from_numpy(np.array(self.eeg[index], copy=True)), int(self.labels[index])


def atm_model(atm_root):
    # Upstream's unused dataset module downloads ViT-H-14 at import time. The
    # selected full-attention ATMS path does not instantiate Reformer either.
    class UnusedReformer:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("ATM development protocol does not use Reformer")

    dataset = types.ModuleType("eegdatasets_leaveone")
    dataset.EEGDataset = object
    reformer = types.ModuleType("reformer_pytorch")
    reformer.LSHSelfAttention = UnusedReformer
    sys.modules["eegdatasets_leaveone"] = dataset
    sys.modules["reformer_pytorch"] = reformer
    if "clip" not in sys.modules:
        try:
            __import__("clip")
        except ImportError:
            sys.modules["clip"] = types.ModuleType("clip")
    import braindecode.models as _bdm
    for _unused_cls in ("EEGNetv4", "ATCNet", "EEGConformer", "EEGITNet", "ShallowFBCSPNet"):
        if not hasattr(_bdm, _unused_cls):
            setattr(_bdm, _unused_cls, object)
    sys.path[:0] = [str(atm_root / "Generation"), str(atm_root)]
    from ATMS_reconstruction import ATMS

    return ATMS()


@torch.no_grad()
def evaluate(model, loader, features, device, gallery_indices):
    model.eval()
    gallery = F.normalize(features[gallery_indices], dim=-1)
    targets = {int(v): i for i, v in enumerate(gallery_indices.tolist())}
    correct = total = 0
    cosine = 0.
    sums = torch.zeros((len(gallery_indices), features.shape[-1]), device=device)
    counts = torch.zeros(len(gallery_indices), device=device)
    for eeg, index in loader:
        predicted = model(eeg.to(device), torch.ones(len(eeg), device=device, dtype=torch.long))
        normalized = F.normalize(predicted, dim=-1)
        truth = torch.tensor([targets[int(i)] for i in index], device=device)
        correct += (normalized @ gallery.T).argmax(dim=-1).eq(truth).sum().item()
        cosine += (normalized * F.normalize(features[index.to(device)], dim=-1)).sum(dim=-1).sum().item()
        sums.index_add_(0, truth, predicted)
        counts.index_add_(0, truth, torch.ones(len(truth), device=device))
        total += len(index)
    if not counts.all():
        raise ValueError("missing validation image from retrieval gallery")
    averaged = F.normalize(sums / counts[:, None], dim=-1)
    averaged_top1 = (averaged @ gallery.T).argmax(dim=-1).eq(
        torch.arange(len(gallery_indices), device=device)).float().mean().item()
    return {"top1": correct / total, "cosine": cosine / total, "examples": total,
            "gallery_size": len(gallery_indices), "averaged_top1": averaged_top1}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--atm-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20200220)
    args = parser.parse_args()
    protocol = json.loads((args.data / "protocol.json").read_text())
    if (protocol["official_test_opened"] or protocol["source_sha256"] != sha256_file(args.manifest)
            or protocol["sampling_hz"] != 250 or protocol["validation_policy"].split(";")[0] != "protect_validation"):
        parser.error("epoch protocol does not match protected development manifest")
    if args.epochs < 1 or args.batch_size < 2:
        parser.error("epochs and batch size must be positive")
    args.out.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        parser.error("ATM development baseline requires a GPU")
    torch.set_num_threads(1)
    data = torch.load(args.features, map_location="cpu", weights_only=True)
    features_sha256 = sha256_file(args.features)
    features = data["img_features"].to(device, dtype=torch.float32)
    if features.shape != (16540, 1024) or not torch.isfinite(features).all():
        raise ValueError("invalid CLIP training features")
    train, val = Epochs(args.data, "train"), Epochs(args.data, "val")
    if np.intersect1d(np.unique(train.labels), np.unique(val.labels)).size:
        raise ValueError("validation image identities overlap training")
    if len(train) != protocol["counts"]["train"] or len(val) != protocol["counts"]["val"]:
        raise ValueError("epoch count differs from development protocol")
    gallery = torch.as_tensor(np.unique(val.labels), dtype=torch.long, device=device)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(val, batch_size=256, shuffle=False, num_workers=0)
    model = atm_model(args.atm_root).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    best = -1.
    for n in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.
        for eeg, index in train_loader:
            eeg = eeg.to(device)
            target = features[index.to(device)]
            predicted = model(eeg, torch.ones(len(eeg), device=device, dtype=torch.long))
            loss = 9 * F.mse_loss(predicted, target) + model.loss_func(
                predicted, target, model.logit_scale)
            if not torch.isfinite(loss):
                raise ValueError(f"nonfinite ATM loss at epoch {n}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
        metrics = evaluate(model, val_loader, features, device, gallery)
        metrics.update(epoch=n, train_loss=loss_sum / len(train_loader))
        with (args.out / "history.jsonl").open("a") as out:
            out.write(json.dumps(metrics, sort_keys=True) + "\n")
        print(metrics, flush=True)
        if metrics["averaged_top1"] > best:
            best = metrics["averaged_top1"]
            temp = args.out / "best.tmp"
            torch.save({"model": model.state_dict(), "epoch": n, "metrics": metrics,
                        "protocol": protocol, "features_sha256": features_sha256}, temp)
            os.replace(temp, args.out / "best.pt")


if __name__ == "__main__":
    main()
