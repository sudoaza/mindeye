#!/usr/bin/env python3
"""Verify the immutable Large checkpoint, run a train-image oracle, then cache development grids."""
from __future__ import annotations

import argparse
import fcntl
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mindseye.cache import atomic_path, digest, sha256_file, write_json
from mindseye.generation.rae_backend import NATIVE_TRANSFORM, NOD_PRESENTATION, read_stimulus
from mindseye.generation.recovery_rae import RecoveryRAE
from smoke_ubm import verify_rae_parameters, verify_weights

MANIFEST_SHA = "f51ee38a15f014de07ba256909526b2ac03602d020b7339c2443b09080b1383e"


@torch.inference_mode()
def oracle(be, ids, image_dir, out):
    refs = [read_stimulus(image_dir / f"{i}.JPEG") for i in ids]
    images = [im for im, _ in refs]
    weights_name = "diffusion_pytorch_model.safetensors"
    weights = verify_weights(be.model_id, be.revision, weights_name, be.weights_sha256)
    be.load()
    model = be.model
    verified = verify_rae_parameters(model, hf_hub_download(be.model_id, weights_name, revision=be.revision))
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("RAE not frozen")
    grids = be.extract_rae_latent(images)["tokens"]
    im = images[0]
    x = torch.stack([torch.from_numpy(np.array(im)).permute(2, 0, 1)]).float().div_(255).to(be.device)
    # Independent reference for input normalization, row-major spatial ordering and native amplitudes.
    rgb = torch.nn.functional.interpolate(x, (224, 224), mode="bicubic", align_corners=False, antialias=False)
    normalized = (rgb - model.encoder_mean) / model.encoder_std
    hidden = model.encoder(pixel_values=normalized).last_hidden_state
    n_reg = model.encoder.config.num_register_tokens
    patches = hidden[:, 1 + n_reg:]
    if n_reg != 4 or patches.shape[1:] != (256, be.latent_shape[0]):
        raise ValueError(f"unexpected DINO patch/register contract: {patches.shape}, {n_reg=}")
    expected = patches.transpose(1, 2).reshape(1, *be.latent_shape)
    expected = (expected - model._latents_mean) / (model._latents_std + 1e-5) * model.config.scaling_factor
    singleton = be.extract_rae_latent(images[0])["tokens"]
    torch.testing.assert_close(singleton, expected, atol=1e-4, rtol=1e-4)
    # Different GEMM batch shapes on CUDA need not be bit-identical.
    # Check relative RMS as well as a pointwise bound tighter than typical FP16 cache error.
    rms_ratio = (grids[:1] - singleton).norm() / singleton.norm()
    if rms_ratio > 1e-4 or (grids[:1] - singleton).abs().max() > 0.001:
        raise ValueError(f"batched oracle drift, relative RMS={rms_ratio.item()}")
    raw = be.decode_raw(grids)
    target = torch.stack([torch.from_numpy(np.array(im.resize((256, 256), Image.Resampling.BICUBIC)))
                          .permute(2, 0, 1).float() / 255 for im in images]).to(be.device)
    mae = (raw.clamp(0, 1) - target).abs().mean((1, 2, 3))
    median = target.flatten(2).median(-1).values[:, :, None, None]
    baseline = (target - median).abs().mean((1, 2, 3))
    if not torch.all(mae < baseline):
        raise ValueError("true-latent oracle did not beat constant-color MAE")
    montage = Image.new("RGB", (len(images) * 256, 512))
    for k, (src, dec) in enumerate(zip(images, be.generate_from_embeds(grids), strict=True)):
        montage.paste(src.resize((256, 256), Image.Resampling.BICUBIC), (k*256, 0))
        montage.paste(dec, (k*256, 256))
    with atomic_path(out / "oracle_grid.png") as tmp:
        montage.save(tmp)
    return {"model": be.model_id, "revision": be.revision, "weights": weights | verified,
            "image_ids": ids, "source_sha256": [h for _, h in refs], "latent_shape": list(grids.shape),
            "rgb_shape": list(raw.shape), "register_tokens": n_reg, "alignment_max_abs": float((expected-singleton).abs().max()),
            "batch_singleton_relative_rms": rms_ratio.item(), "batch_singleton_max_abs": (grids[:1]-singleton).abs().max().item(),
            "raw_range": [raw.min().item(), raw.max().item()], "clipped_fraction": ((raw<0)|(raw>1)).float().mean().item(),
            "mae": mae.tolist(), "constant_color_mae": baseline.tolist(), "presentation": NOD_PRESENTATION}


def cache_part(be, pairs, ids, path, batch_size, context):
    """Content-validated restart: both source bytes and grid payload must match."""
    data = {"image_ids": json.dumps(ids), "source_sha256": json.dumps([h for _, h in pairs]),
            "model": be.model_id, "revision": be.revision, "native_transform": NATIVE_TRANSFORM,
            "context": context}
    marker = path.with_suffix(".json")
    if path.exists() and marker.exists():
        with safe_open(path, framework="pt") as f:
            if (f.metadata() != data or f.keys() != ["grids"] or
                tuple(f.get_slice("grids").get_shape()) != (len(ids), *be.latent_shape)
                or f.get_slice("grids").get_dtype() != "F16"):
                raise ValueError(f"incompatible shard: {path}")
        proof = json.loads(marker.read_text())
        if proof != {"file": path.name, "sha256": sha256_file(path), "rows": len(ids)}:
            raise ValueError(f"shard content checksum mismatch: {path}")
        return proof
    chunks = []
    for i in range(0, len(ids), batch_size):
        z = be.extract_rae_latent([im for im, _ in pairs[i:i+batch_size]])["tokens"].cpu().half()
        if not torch.isfinite(z).all():
            raise ValueError("FP16 storage overflow")
        chunks.append(z)
    with atomic_path(path) as tmp:
        save_file({"grids": torch.cat(chunks)}, tmp, metadata=data)
    proof = {"file": path.name, "sha256": sha256_file(path), "rows": len(ids)}
    write_json(marker, proof)
    return proof


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--image-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=8)
    a = p.parse_args()
    if a.batch_size < 1 or not torch.cuda.is_available():
        p.error("requires a positive batch size and a RunPod CUDA GPU")
    if sha256_file(a.manifest) != MANIFEST_SHA:
        raise ValueError("Gate A uses the verified sub-01 trials.parquet only")
    frame = pd.read_parquet(a.manifest).query("valid and split in ['train','val']")
    train = sorted(frame.loc[frame.split == "train", "image_id"].unique())
    ids = sorted(frame.image_id.unique())
    if len(train) != 3000 or len(ids) != 3500:
        raise ValueError("unexpected development image coverage")
    be = RecoveryRAE("large")
    out = a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    source = {p.name: sha256_file(p) for p in (Path(__file__), ROOT/"scripts/smoke_ubm.py",
              ROOT/"src/mindseye/generation/recovery_rae.py", ROOT/"src/mindseye/generation/rae_backend.py")}
    receipt = {"release": be.revision, "manifest": MANIFEST_SHA, "ids_sha256": digest(ids), "source": source,
               "versions": {n: version(n) for n in ("diffusers","transformers","torch","safetensors","pillow")}}
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (out / "complete.json").unlink(missing_ok=True)
        sample = np.random.default_rng(13).choice(train, 3, replace=False).tolist()
        report = oracle(be, sample, a.image_dir, out)
        write_json(out/"oracle.json", {**receipt, **report})
        print("verified oracle", report["weights"], flush=True)
        parts = []
        with ThreadPoolExecutor(8) as pool:
            for i in range(0, len(ids), 128):
                group = ids[i:i+128]
                pairs = list(pool.map(read_stimulus, [a.image_dir / f"{s}.JPEG" for s in group]))
                parts.append(cache_part(be, pairs, group, out / f"part-{i:06}.safetensors", a.batch_size, digest(receipt)))
                print("verified images", min(i+128, len(ids)), "/", len(ids), flush=True)
        write_json(out / "complete.json", {**receipt, "parts": parts, "rows": len(ids),
                   "peak_cuda_bytes": torch.cuda.max_memory_allocated()})


if __name__ == "__main__":
    main()
