"""Freeze the ds005811 candidate universe and decoder-native pooled targets."""
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import pickle
import random
import re
import sys
import tempfile
import time

import torch
from safetensors.torch import save_file

from mindseye.cache import canonical, sha256_file
from .rae_backend import MODEL_ID, MODEL_REVISION, NATIVE_TRANSFORM, NOD_PRESENTATION, read_stimulus


# SHA-256 of sorted unique class_info.tsv image_id values, UTF-8, one LF per ID.
NOD_INVENTORY_SHA256 = "64855176d8288c3cb86c15aca1013a77f3896e950bebbcc19df60f709b8f30c0"
ID = re.compile(r"n[0-9]{8}_[0-9]+")
FIELDS = ("global", "unit")


def inventory_bytes(ids):
    if not ids or ids != sorted(set(ids)) or not all(ID.fullmatch(i) for i in ids):
        raise ValueError("inventory must contain ordered unique NOD ImageNet IDs")
    return "".join(i + "\n" for i in ids).encode("ascii")


def declared_ids(class_info):
    ids = set()
    with Path(class_info).open(newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            ident = row["image_id"]
            if not ID.fullmatch(ident) or row["image_path"] != f"../ImageNet/{ident}.JPEG":
                raise ValueError(f"invalid NOD candidate declaration: {row}")
            ids.add(ident)
    return sorted(ids)


def check_release(data):
    if hashlib.sha256(data).hexdigest() != NOD_INVENTORY_SHA256:
        raise ValueError("not the frozen full ds005811 ImageNet inventory")


def publish_new(path, write):
    """A concurrent preparation must never replace a previously frozen artifact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        write(tmp.name)
        os.fsync(tmp.fileno())
        os.link(tmp.name, path)


def _check_vectors(batch, count):
    for name in FIELDS:
        v = batch[name]
        if (v.dtype != torch.float32 or v.shape != (count, 768)
                or not torch.isfinite(v).all()):
            raise ValueError(f"invalid pooled {name}: expected finite FP32 [{count},768]")
    norms = batch["global"].norm(dim=1, keepdim=True)
    if ((norms < 1e-12).any() or not torch.isfinite(norms).all()
            or not torch.allclose(batch["unit"], batch["global"] / norms, rtol=1e-5, atol=1e-6)):
        raise ValueError("unit does not normalize global")


def _legacy_targets(path, ids, paths, backend, sample_ids, vectors):
    # Only consume a trusted, user-specified bank. Do not materialize the spatial grids.
    try:
        bank = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    except (RuntimeError, EOFError, pickle.UnpicklingError) as exc:
        raise ValueError(f"unreadable legacy bank: {exc}") from exc
    if not isinstance(bank, dict) or not isinstance(bank.get("provenance"), dict):
        raise ValueError("legacy bank lacks provenance")
    meta = bank["provenance"]
    if (bank["model"] != MODEL_ID or bank["revision"] != MODEL_REVISION
            or meta["native_transform"] != NATIVE_TRANSFORM
            or meta["nod_presentation"] != NOD_PRESENTATION):
        raise ValueError("legacy bank revision or preprocessing mismatch")
    mappings = {k: bank["image_id_to_rae_" + k] for k in FIELDS}
    expected = set(ids)
    for name, mapping in {"sources": meta["sources"], **mappings}.items():
        if not isinstance(mapping, dict):
            raise ValueError(f"invalid legacy {name} mapping")
        if mapping.keys() != expected:
            raise ValueError(f"legacy {name} coverage mismatch: {len(expected - mapping.keys())} "
                             f"missing, {len(mapping.keys() - expected)} extra")
    hashes = []
    for i, (ident, image_path) in enumerate(zip(ids, paths, strict=True)):
        for k in FIELDS:
            row = mappings[k][ident]
            if not isinstance(row, torch.Tensor) or row.dtype != torch.float32 or row.shape != (768,):
                raise ValueError(f"invalid legacy {k} tensor: {ident}")
            vectors[k][i] = row
        if ident in sample_ids:
            image, digest = read_stimulus(image_path)
            fresh = backend.extract_rae_latent([image])
            for k in FIELDS:
                torch.testing.assert_close(mappings[k][ident], fresh[k][0].cpu(),
                                           rtol=1e-3, atol=1e-4)
        else:
            digest = sha256_file(image_path)
        source = meta["sources"][ident]
        if not isinstance(source, dict) or source.get("sha256") != digest:
            raise ValueError(f"legacy bank source digest mismatch: {ident}")
        hashes.append(digest)
    for pos in range(0, len(ids), 256):
        chunk = {k: v[pos:pos+256] for k, v in vectors.items()}
        _check_vectors(chunk, len(chunk["global"]))
    return hashes, meta.get("versions")


def prepare_bank(ids, image_dir, output, backend, *, batch_size=16, legacy_bank=None, read_workers=16):
    """Fresh encode, or reuse legacy pooled rows only after verification."""
    fingerprint = hashlib.sha256(inventory_bytes(ids)).hexdigest()
    if batch_size < 1 or backend.model_id != MODEL_ID or backend.revision != MODEL_REVISION:
        raise ValueError("requires positive batch size and pinned corrected RAE backend")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    image_dir = Path(image_dir)
    paths = [image_dir / f"{ident}.JPEG" for ident in ids]
    present = {entry.name for entry in os.scandir(image_dir) if entry.is_file()} if image_dir.is_dir() else set()
    missing = [p.name for p in paths if p.name not in present]
    if missing:
        raise FileNotFoundError(f"missing {len(missing)}/{len(ids)} declared stimuli; first: {missing[0]}")
    vectors = {k: torch.empty((len(ids), 768), dtype=torch.float32) for k in FIELDS}
    provenance = dict(schema=1, model=MODEL_ID, revision=MODEL_REVISION,
                      native_transform=NATIVE_TRANSFORM, nod_presentation=NOD_PRESENTATION,
                      inventory_sha256=fingerprint, candidate_count=len(ids),
                      pooling="mean over native latent H,W", mode="fresh")
    hashes = None
    if legacy_bank is not None:
        samples = sorted(random.Random(13).sample(ids, min(len(ids), 8)))
        try:
            hashes, versions = _legacy_targets(legacy_bank, ids, paths, backend, set(samples), vectors)
        except (KeyError, ValueError, AssertionError, FileNotFoundError) as exc:
            provenance["legacy_rejection"] = f"{type(exc).__name__}: {exc}"
        else:
            provenance.update(mode="verified_legacy", legacy_versions=versions,
                              legacy_sha256=sha256_file(legacy_bank),
                              fresh_sample_ids=samples, sample_rtol=1e-3, sample_atol=1e-4)
    if hashes is None:
        hashes = []
        t0 = time.monotonic()
        workers = max(1, int(read_workers))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for pos in range(0, len(ids), batch_size):
                chunk_paths = paths[pos:pos+batch_size]
                batch = list(pool.map(read_stimulus, chunk_paths)) if workers > 1 else [read_stimulus(p) for p in chunk_paths]
                fresh = backend.extract_rae_latent([image for image, _ in batch])
                _check_vectors(fresh, len(batch))
                for k in FIELDS:
                    vectors[k][pos:pos+len(batch)] = fresh[k].detach().cpu()
                hashes.extend(digest for _, digest in batch)
                done = pos + len(batch)
                if done == len(ids) or done % 5000 < batch_size:
                    print(f"[prepare-bank] {done}/{len(ids)} ({time.monotonic() - t0:.1f}s)", file=sys.stderr, flush=True)

    # Bind every row to its exact decoded source (hashes use image_ids order).
    provenance.update(source_hashes_sha256=hashlib.sha256(canonical(hashes).encode()).hexdigest(),
                      fresh_encode_device=str(backend.device), backend_sha256=sha256_file(
                          Path(__file__).with_name("rae_backend.py")),
                      runtime_versions={p: importlib.metadata.version(p)
                      for p in ("torch", "numpy", "transformers", "diffusers", "pillow", "safetensors")})
    header = {"image_ids": canonical(ids), "inventory_sha256": fingerprint,
              "provenance": canonical(provenance), "source_sha256": canonical(hashes)}
    publish_new(output, lambda tmp: save_file(vectors, tmp, metadata=header))
    return {**provenance, "bank_sha256": sha256_file(output)}
