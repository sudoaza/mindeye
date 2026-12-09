#!/usr/bin/env python3
import argparse
import importlib.metadata
import re
import sys
import json
import torch
import torch.nn.functional as F
from pathlib import Path
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mindseye.generation.rae_backend import (
    MODEL_REVISION, NATIVE_TRANSFORM, NOD_PRESENTATION, RaeDecoderBackend, read_stimulus, stimulus_paths,
)

def main():
    p = argparse.ArgumentParser(description="Encode real images without external resizing; audit the frozen RAE oracle.")
    p.add_argument("--image", action="append", type=Path, help="Explicit oracle image; repeat for a batch")
    p.add_argument("--image-dir", type=Path, default=Path("data/raw/nod/stimuli/ImageNet"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs/rae_smoke"))
    p.add_argument("--revision", default=MODEL_REVISION)
    p.add_argument("--bank", type=Path, help="Check sampled IDs against a trusted local v2 bank; never load untrusted data")
    args = p.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        p.error("--revision must be an immutable 40-digit Hub commit")
    paths = args.image or stimulus_paths(args.image_dir)[:4]
    if len({p.stem for p in paths}) != len(paths):
        raise ValueError("Duplicate image IDs in oracle input")
    images, digests = zip(*(read_stimulus(path) for path in paths))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    backend = RaeDecoderBackend(device=device, revision=args.revision).load()
    fresh = backend.extract_rae_latent(images[0])  # singleton smoke before the batch
    latents = backend.extract_rae_latent(images)
    tokens = latents["tokens"]
    with torch.inference_mode():
        raw = backend.decode_raw(tokens)
        oracles = backend.generate_from_embeds(tokens)
        for i, image in enumerate(images):
            single = fresh if i == 0 else backend.extract_rae_latent(image)
            torch.testing.assert_close(single["tokens"][0], tokens[i], rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(backend.decode_raw(single["tokens"])[0], raw[i], rtol=1e-4, atol=1e-4)

    if args.bank:
        bank = torch.load(args.bank, map_location="cpu", weights_only=True, mmap=True)
        provenance = bank.get("provenance", {})
        if (bank.get("model") != backend.model_id or bank.get("revision") != backend.revision
                or provenance.get("native_transform") != NATIVE_TRANSFORM
                or provenance.get("nod_presentation") != NOD_PRESENTATION):
            raise ValueError("Bank revision/transform unverified or incompatible; not reusable")
        for i, path in enumerate(paths):
            ident = path.stem
            if provenance["sources"][ident]["sha256"] != digests[i]:
                raise ValueError(f"Bank source digest mismatch: {ident}")
            for key, field in (("tokens", "tokens"), ("global", "global"), ("unit", "unit"), ("norm", "global_norm")):
                stored = bank[f"image_id_to_rae_{field}"][ident]
                torch.testing.assert_close(stored.float(), latents[key][i].float().cpu(), rtol=1e-3, atol=1e-4)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    # Display-only thumbnail, never fed into the encoder or called the EEG screen.
    grid = Image.new("RGB", (2 * 256, len(paths) * 256))
    for i, (source, oracle) in enumerate(zip(images, oracles)):
        grid.paste(source.resize((256, 256), Image.Resampling.BICUBIC), (0, 256 * i))
        grid.paste(oracle, (256, 256 * i))
    grid.save(output_dir / "oracle_grid.png")
    images[0].save(output_dir / "target.png")
    oracles[0].save(output_dir / "oracle_recon.png")
    noise = torch.randn(tokens[:1].shape, device=device, generator=torch.Generator(device=device).manual_seed(13))
    backend.generate_from_embeds(noise)[0].save(output_dir / "random_decode.png")
    cosine = F.cosine_similarity(latents["unit"], backend.extract_rae_latent(oracles)["unit"])
    metrics = {
        "model": backend.model_id, "revision": backend.revision, "device": device,
        "versions": {pkg: importlib.metadata.version(pkg) for pkg in ("torch", "diffusers", "transformers", "pillow")},
        "native_transform": NATIVE_TRANSFORM, "nod_presentation": NOD_PRESENTATION,
        "rae_latent_shape": list(tokens.shape), "global_embedding_shape": list(latents["global"].shape),
        "norm_value": latents["norm"][0].item(), "rae_native_oracle_cosine": cosine.mean().item(),
        "decoded_unclipped_range": [raw.min().item(), raw.max().item()],
        "fraction_pixels_clipped": ((raw < 0) | (raw > 1)).float().mean().item(),
        "bank_sample_checked": str(args.bank) if args.bank else None,
        "sources": [{"path": str(p), "sha256": d, "size": list(img.size), "oracle_cosine": c}
                    for p, d, img, c in zip(paths, digests, images, cosine.tolist())],
    }
    report = json.dumps(metrics, indent=2, allow_nan=False)
    (output_dir / "smoke_metrics.json").write_text(report + "\n")
    print(report)

if __name__ == "__main__":
    main()
