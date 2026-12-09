#!/usr/bin/env python3
import argparse
import importlib.metadata
import os
import re
import sys
import tempfile
import torch
import torch.nn.functional as F
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mindseye.generation.rae_backend import (
    MODEL_REVISION, NATIVE_TRANSFORM, NOD_PRESENTATION, RaeDecoderBackend, read_stimulus, stimulus_paths,
)

DINO_ID = "facebook/dinov2-base"
DINO_REVISION = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--image-dir", default="data/raw/nod/stimuli/ImageNet", help="Path to ImageNet stimulus images")
    p.add_argument("--output", default="data/processed/rae_embeddings/rae_dinov2_base_bank.pt", help="Output path")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--revision", default=MODEL_REVISION, help="Immutable RAE Hub commit")
    p.add_argument("--dino-revision", help="Immutable DINO CLS model and processor commit")
    p.add_argument("--dino-model-id", default=DINO_ID,
                   help="DINOv2 model id for the CLS-token target space (image-identity vector).")
    return p.parse_args()

def main():
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    image_dir = Path(args.image_dir)
    image_paths = stimulus_paths(image_dir)
    dino_revision = args.dino_revision
    if dino_revision is None:
        if args.dino_model_id == DINO_ID:
            dino_revision = DINO_REVISION
        else:  # Preserve --dino-model-id without requiring a new argument.
            from huggingface_hub import model_info
            dino_revision = model_info(args.dino_model_id).sha
    for revision in (args.revision, dino_revision):
        if not re.fullmatch(r"[0-9a-f]{40}", revision or ""):
            raise ValueError("Bank revisions must be immutable 40-digit Hub commits")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Initialize backend
    backend = RaeDecoderBackend(device=device, apply_patch=True, revision=args.revision)
    backend.load()

    # DINOv2 CLS encoder: the RAE `unit` target is mean-pooled (spatial detail is
    # averaged away), which produces a diffuse retrieval signal. The DINOv2 CLS token
    # is the image-identity vector, kept as an additional target space (dino_cls).
    from transformers import AutoModel, AutoImageProcessor
    print(f"Loading DINOv2 CLS encoder {args.dino_model_id}...")
    dino_processor = AutoImageProcessor.from_pretrained(args.dino_model_id, revision=dino_revision)
    dino_model = AutoModel.from_pretrained(args.dino_model_id, revision=dino_revision).to(device).eval()
    for p_ in dino_model.parameters():
        p_.requires_grad = False
    
    print(f"Found {len(image_paths)} images in {image_dir}")
    
    image_id_to_rae_tokens = {}
    image_id_to_rae_global = {}
    image_id_to_rae_unit = {}
    image_id_to_rae_global_norm = {}
    image_id_to_dino_cls = {}
    sources = {}
    
    # Process in batches
    for i in tqdm(range(0, len(image_paths), args.batch_size), desc="Extracting RAE Embeddings"):
        batch_paths = image_paths[i:i+args.batch_size]
        
        images = []
        for p in batch_paths:
            img, digest = read_stimulus(p)
            images.append(img)
            sources[p.stem] = {"path": p.relative_to(image_dir).as_posix(), "sha256": digest,
                               "source_size_px": list(img.size)}
            
        # Extract RAE latents
        latents = backend.extract_rae_latent(images)
        
        tokens_batch = latents["tokens"].half()  # [B, 768, 16, 16]
        if not torch.isfinite(tokens_batch).all():
            raise ValueError(f"FP16 grid overflow in batch beginning {batch_paths[0]}")
        global_batch = latents["global"]  # [B, 768]
        unit_batch = latents["unit"]      # [B, 768]
        norm_batch = latents["norm"]      # [B]

        # Extract DINOv2 CLS token (L2-normalized): last_hidden_state[:, 0]
        with torch.inference_mode():
            dino_inputs = dino_processor(images=images, return_tensors="pt").to(device)
            dino_out = dino_model(**dino_inputs)
            dino_cls_batch = dino_out.last_hidden_state[:, 0]  # [B, 768]
            dino_cls_batch = F.normalize(dino_cls_batch.float(), dim=-1)
            if (dino_cls_batch.shape != (len(images), 768)
                    or not torch.isfinite(dino_cls_batch).all()
                    or not torch.allclose(dino_cls_batch.norm(dim=1), torch.ones(len(images), device=device))):
                raise ValueError(f"Invalid DINO CLS output for batch beginning {batch_paths[0]}")
        
        for path, tokens, glb, unt, nrm, dcls in zip(
            batch_paths, tokens_batch, global_batch, unit_batch, norm_batch, dino_cls_batch, strict=True
        ):
            img_id = path.stem
            # Save tokens in float16 to save storage/memory, keeping others in float32
            image_id_to_rae_tokens[img_id] = tokens.half().cpu()
            image_id_to_rae_global[img_id] = glb.float().cpu()
            image_id_to_rae_unit[img_id] = unt.float().cpu()
            image_id_to_rae_global_norm[img_id] = nrm.float().cpu()
            image_id_to_dino_cls[img_id] = dcls.float().cpu()

    out_dict = {
        "model": backend.model_id,
        "revision": backend.revision,
        "dino_cls_model": args.dino_model_id,
        "dino_cls_revision": dino_revision,
        "provenance": {
            "format_version": 2, "native_transform": NATIVE_TRANSFORM, "nod_presentation": NOD_PRESENTATION,
            "input_root": str(image_dir.resolve()), "sources": sources, "images_encoded": len(sources),
            "dino_processor": dino_processor.to_json_string(),
            "versions": {pkg: importlib.metadata.version(pkg) for pkg in
                         ("torch", "diffusers", "transformers", "pillow", "numpy")},
        },
        "space": "rae_unit",
        "image_id_to_rae_tokens": image_id_to_rae_tokens,
        "image_id_to_rae_global": image_id_to_rae_global,
        "image_id_to_rae_unit": image_id_to_rae_unit,
        "image_id_to_rae_global_norm": image_id_to_rae_global_norm,
        "image_id_to_dino_cls": image_id_to_dino_cls,
    }
    
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Do not leave a partially written or truncated bank after a disk error.
    with tempfile.NamedTemporaryFile(dir=out_path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        torch.save(out_dict, tmp_path)
        os.replace(tmp_path, out_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    
    print(f"Saved RAE latent bank with {len(image_id_to_rae_tokens)} images "
          f"({len(image_id_to_dino_cls)} DINOv2 CLS vectors) to {out_path}")

if __name__ == "__main__":
    main()
