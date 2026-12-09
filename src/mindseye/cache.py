"""Verified, pickle-free, per-recording pooled UBM feature shards."""
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file


def sha256_file(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


@contextmanager
def atomic_path(path):
    """Only publish after the writer has closed and verified its sibling temp file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=path.suffix)
    os.close(fd)
    tmp = Path(tmp)
    try:
        yield tmp
        with tmp.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path, value):
    with atomic_path(path) as tmp:
        tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _ids(values):
    values = list(values)
    if (not values or any(not isinstance(v, str) or not v for v in values)
            or len(set(values)) != len(values)):
        raise ValueError("sample IDs must be nonempty unique strings")
    return values


def feature_variance(features):
    if features.dtype != np.float32 or features.ndim != 2 or features.shape[1] != 768:
        raise ValueError("expected FP32 [n,768] pooled features")
    if len(features) < 2 or not np.isfinite(features).all():
        raise ValueError("need two or more finite trial features for the variance gate")
    variance = float(features.var(axis=0, dtype=np.float64).mean())
    if variance <= 0:
        raise ValueError("zero between-trial feature variance")
    return variance


def read_shard(path, provenance, ids):
    ids = _ids(ids)
    with safe_open(path, framework="numpy") as archive:
        features = archive.get_tensor("pooled")
        header = archive.metadata()
        stored_ids = json.loads(header["sample_ids"])
        meta = json.loads(header["metadata"])
    if stored_ids != ids or meta["ids_sha256"] != digest(ids):
        raise ValueError(f"sample ID mismatch: {path}")
    if meta["schema"] != 1 or meta["provenance"] != provenance:
        raise ValueError(f"shard fingerprint mismatch: {path}")
    if features.shape != (len(ids), 768) or meta["features_sha256"] != hashlib.sha256(
            features.tobytes()).hexdigest():
        raise ValueError(f"feature payload mismatch: {path}")
    if meta["mean_feature_variance"] != feature_variance(features):
        raise ValueError(f"variance mismatch: {path}")
    return features, meta


def cache_run(path, provenance, ids, extract):
    """Resume a verified shard or atomically create one; never overwrite corruption."""
    ids = _ids(ids)
    path = Path(path)
    if path.exists():
        _, meta = read_shard(path, provenance, ids)
        return meta, True
    features, checks = extract()
    meta = {
        "schema": 1, "provenance": provenance, "ids_sha256": digest(ids),
        "features_sha256": hashlib.sha256(features.tobytes()).hexdigest(),
        "mean_feature_variance": feature_variance(features), "checks": checks,
    }
    if len(features) != len(ids):
        raise ValueError("wrong number of feature rows")
    with atomic_path(path) as tmp:
        save_file({"pooled": np.ascontiguousarray(features)}, tmp,
                  metadata={"sample_ids": canonical(ids), "metadata": canonical(meta)})
        reread, _ = read_shard(tmp, provenance, ids)
        if not np.array_equal(reread, features):
            raise ValueError("shard round-trip changed values")
    return meta, False


def _numpy(x):
    return x.detach().float().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def extract_pooled(encoder, fif_path, starts, duration, expected_patches, batch_size):
    """Probe a true singleton and batch, then encode only the requested windows."""
    if len(starts) < 2 or batch_size < 1 or expected_patches < 1:
        raise ValueError("invalid run length, batch size or patch count")

    def encode(batch):
        tokens, pooled = map(_numpy, encoder.encode(fif_path, list(batch), duration))
        if tokens.shape != (len(batch), expected_patches, 768):
            raise ValueError(f"unexpected token shape {tokens.shape}; expected {(len(batch), expected_patches, 768)}")
        if pooled.shape != (len(batch), 768) or not np.isfinite(tokens).all() or not np.isfinite(pooled).all():
            raise ValueError("invalid token/pooled values or pooled shape")
        pooled = np.asarray(pooled, dtype=np.float32)
        if not np.allclose(tokens.mean(axis=1, dtype=np.float32), pooled, rtol=1e-4, atol=1e-5):
            raise ValueError("pooled values do not equal the mean of patch tokens")
        return tokens, pooled

    one, one_pooled = encode(starts[:1])
    n = min(len(starts), max(2, batch_size))
    batch, pooled = encode(starts[:n])
    if (not np.allclose(one[0], batch[0], rtol=1e-4, atol=1e-5)
            or not np.allclose(one_pooled[0], pooled[0], rtol=1e-4, atol=1e-5)):
        raise ValueError("singleton/batch disagreement")
    checks = {"expected_patches": expected_patches, "singleton_batch_max_abs": float(
        np.max(np.abs(one[0] - batch[0]))), "rtol": 1e-4, "atol": 1e-5}
    del batch, one
    result = np.empty((len(starts), 768), dtype=np.float32)
    result[:n] = pooled
    for i in range(n, len(starts), batch_size):
        result[i:i+batch_size] = encode(starts[i:i+batch_size])[1]
    return result, checks
