"""Fixed-gallery retrieval and provenance-checked development feature banks."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file, save_file
from safetensors import safe_open

from mindseye.cache import atomic_path, canonical, digest


def sattolo_derangement(n: int, seed: int = 20261212) -> torch.Tensor:
    """Single n-cycle: no validation item keeps its own EEG readout."""
    perm = np.arange(n)
    rng = np.random.default_rng(seed)
    for i in range(n - 1, 0, -1):
        j = rng.integers(0, i)
        perm[i], perm[j] = perm[j], perm[i]
    return torch.from_numpy(perm)


def feature_bank(root, provenance, ids, widths, extract):
    """Resume verified numeric rows, or publish a bank and its exclusions atomically."""
    ids = tuple(ids)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("feature bank requires unique requested IDs")
    fingerprint = digest({"schema": 1, "input": provenance, "ids": ids, "widths": widths})
    path = Path(root) / f"{fingerprint}.safetensors"

    def checks(banks, rejected):
        if not set(rejected) <= set(ids) or set(banks) != set(widths):
            raise ValueError("feature bank has unexpected keys")
        n = len(ids) - len(rejected)
        hashes = {}
        for name, data in banks.items():
            if data.shape != (n, widths[name]) or data.dtype != np.float32 or not np.isfinite(data).all():
                raise ValueError(f"invalid feature bank array: {name}")
            hashes[name] = hashlib.sha256(data.tobytes()).hexdigest()
        return hashes

    def read(source):
        with safe_open(source, framework="numpy") as f:
            meta = json.loads(f.metadata()["contract"])
        banks = load_file(source)
        rejected = meta["rejected"]
        if (meta["fingerprint"] != fingerprint
                or meta["checksum"] != digest({"arrays": checks(banks, rejected), "rejected": rejected})):
            raise ValueError("feature bank integrity check failed")
        return banks, rejected

    if path.exists():
        return read(path)
    banks, rejected = extract()
    checksum = digest({"arrays": checks(banks, rejected), "rejected": rejected})
    with atomic_path(path) as tmp:
        save_file(banks, tmp, metadata={"contract": canonical({
            "fingerprint": fingerprint, "checksum": checksum, "rejected": rejected,
        })})
        read(tmp)
    return banks, rejected


def retrieval_summary(scores, baseline_scores, permutations=1000, seed=20261211):
    """Evaluate aligned square galleries; inference unit is one validation image."""
    scores, baseline_scores = np.asarray(scores), np.asarray(baseline_scores)
    n = len(scores)
    if (n < 2 or scores.shape != (n, n) or baseline_scores.shape != scores.shape
            or not np.isfinite(scores).all() or not np.isfinite(baseline_scores).all()
            or permutations < 1):
        raise ValueError("need finite aligned square galleries and positive permutation count")
    rows = np.arange(n)
    true = scores[rows, rows, None]
    better = (scores > true).sum(1)
    tied = (scores == true).sum(1)
    # Fractional credit for ties avoids favoring image IDs when scores are identical.
    top = lambda k: np.clip((k - better) / tied, 0, 1)
    winners = scores == scores.max(1, keepdims=True)
    credit = winners / winners.sum(1, keepdims=True)
    null_winners = baseline_scores == baseline_scores.max(1, keepdims=True)
    delta = top(1) - null_winners[rows, rows] / null_winners.sum(1)
    observed = top(1).mean()
    rng = np.random.default_rng(seed)
    random_null, deranged, boot = [], [], []
    for _ in range(permutations):
        random_null.append(credit[rows, rng.permutation(n)].mean())
        shuffled = rng.permutation(n)
        while (shuffled == rows).any():
            shuffled = rng.permutation(n)
        deranged.append(credit[rows, shuffled].mean())
        boot.append(delta[rng.integers(n, size=n)].mean())
    ranks = better + (tied + 1) / 2
    matched_minus_mismatched = scores[rows, rows] - (
        (scores.sum(1) - scores[rows, rows]) / (n - 1))
    return {
        "images": n, "top1": float(observed), "top5": float(top(5).mean()),
        "top10": float(top(10).mean()), "median_rank": float(np.median(ranks)),
        "mrr": float(np.mean(1.0 / ranks)),
        "matched_minus_mismatched": float(matched_minus_mismatched.mean()),
        "pairwise_identification": float((1 - (better + (tied - 1) / 2) / (n - 1)).mean()),
        "deranged_top1_mean": float(np.mean(deranged)),
        "deranged_top1_95_interval": np.quantile(deranged, [.025, .975]).tolist(),
        "permutation_p_top1": (1 + sum(x >= observed for x in random_null)) / (1 + permutations),
        "delta_top1_vs_no_eeg": float(delta.mean()),
        "paired_image_bootstrap_delta_95_ci": np.quantile(boot, [.025, .975]).tolist(),
    }


def holm_adjust(p_values):
    ordered = sorted(p_values, key=p_values.get)
    result, previous = {}, 0.
    for i, name in enumerate(ordered):
        previous = min(1., max(previous, (len(ordered) - i) * p_values[name]))
        result[name] = previous
    return result


def paired_retrieval_difference(scores_a, scores_b, clusters, bootstraps=4096, seed=20261211):
    """Cluster-bootstrap A-B differences without treating adjacent images as independent."""
    a, b = np.asarray(scores_a), np.asarray(scores_b)
    clusters = np.asarray(clusters)
    if (a.shape != b.shape or a.ndim != 2 or a.shape[0] != a.shape[1]
            or clusters.shape != (len(a),) or bootstraps < 1):
        raise ValueError("paired retrieval requires aligned square scores and one cluster per image")
    rows = np.arange(len(a))

    def values(scores):
        true = scores[rows, rows, None]
        better = (scores > true).sum(1)
        tied = (scores == true).sum(1)
        return {
            "top1": np.clip((1 - better) / tied, 0, 1),
            "top10": np.clip((10 - better) / tied, 0, 1),
            "pairwise": 1 - (better + (tied - 1) / 2) / (len(scores) - 1),
            "matched_minus_mismatched": scores[rows, rows] - (
                (scores.sum(1) - scores[rows, rows]) / (len(scores) - 1)),
        }

    va, vb = values(a), values(b)
    unique = np.unique(clusters)
    members = {key: np.flatnonzero(clusters == key) for key in unique}
    rng = np.random.default_rng(seed)
    output = {}
    for metric in va:
        delta = va[metric] - vb[metric]
        draws = []
        for _ in range(bootstraps):
            sampled = rng.choice(unique, size=len(unique), replace=True)
            index = np.concatenate([members[key] for key in sampled])
            draws.append(delta[index].mean())
        output[metric] = {
            "a": float(va[metric].mean()), "b": float(vb[metric].mean()),
            "delta": float(delta.mean()),
            "cluster_bootstrap_95_ci": np.quantile(draws, [.025, .975]).tolist(),
        }
    return output
