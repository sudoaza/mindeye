"""Frozen spatial RAE. No PIL resize, crop or extra latent standardization."""
from collections import defaultdict
from pathlib import Path
import hashlib
import io
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

MODEL_ID = "nyu-visionx/RAE-dinov2-wReg-base-ViTXL-n08"
MODEL_REVISION = "eb1744fb3fc4269bb37a804a1afeed1194bc105c"
LATENT_SHAPE = (768, 16, 16)
NATIVE_TRANSFORM = (
    "RGB8 / 255; AutoencoderRAE.encode native bicubic warp to 224x224 "
    "(align_corners=False, antialias=False), checkpoint channel mean/std; "
    "encode.latent including checkpoint latent normalization/scaling; no extra crop or normalization"
)
# EEG methods specify the aperture but not the exact screen raster. The cited
# design repository contains ImageNetMEG.m (imresize + fixation), not an EEG script.
NOD_PRESENTATION = {
    "source": "https://doi.org/10.1038/s41597-025-05174-7",
    "design_source": "https://github.com/BNUCNL/NaturalVisionProject/tree/caea6fcb03df89c8e3839bb62f33f0f5e87f3dfa/ImageNet",
    "stimulus_size_px": [600, 600], "screen_size_px": [1440, 960],
    "exact_presentation_verified": False,
    "scope": "source image content only; EEG crop, fixation overlay, margins and raster filter not verified",
}


def read_stimulus(path: Path):
    """Hash exactly the bytes decoded, even if the stimulus store changes."""
    try:
        data = path.read_bytes()
        with Image.open(io.BytesIO(data)) as image:
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("expected one still stimulus, found multiple frames")
            rgb = image.convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Cannot decode stimulus {path}: {exc}") from exc
    return rgb, hashlib.sha256(data).hexdigest()


def verify_bank_sample(path, backend, paths, digests, latents):
    """Check a trusted, memory-mapped bank against a fresh real-image encode."""
    bank = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    provenance = bank.get("provenance", {})
    if (bank.get("model") != backend.model_id or bank.get("revision") != backend.revision
            or provenance.get("native_transform") != NATIVE_TRANSFORM
            or provenance.get("nod_presentation") != NOD_PRESENTATION):
        raise ValueError("Bank revision/transform unverified or incompatible; not reusable")
    for i, (image_path, digest) in enumerate(zip(paths, digests, strict=True)):
        ident = image_path.stem
        if provenance["sources"][ident]["sha256"] != digest:
            raise ValueError(f"Bank source digest mismatch: {ident}")
        for key, field in (("tokens", "tokens"), ("global", "global"), ("unit", "unit"),
                           ("norm", "global_norm")):
            stored = bank[f"image_id_to_rae_{field}"][ident]
            torch.testing.assert_close(stored.float(), latents[key][i].float().cpu(),
                                       rtol=1e-3, atol=1e-4)
    return {"path": str(path), "verified_ids": [p.stem for p in paths],
            "total_ids": len(bank["image_id_to_rae_tokens"])}


def stimulus_paths(root: Path):
    if not root.is_dir():
        raise ValueError(f"No image directory: {root}")
    paths = []
    seen = {}
    # Never silently omit an unknown extension or overwrite a colliding stem.
    # os.walk (unlike rglob) lets us fail on unreadable directories.
    def fail(exc):
        raise exc
    for directory, dirs, files in os.walk(root, onerror=fail):
        if any((Path(directory) / name).is_symlink() for name in dirs):
            raise ValueError(f"Untraversed symlinked image directory in {directory}")
        for name in files:
            path = Path(directory) / name
            if path.suffix.lower() not in {".jpeg", ".jpg", ".png", ".bmp", ".tiff", ".tif", ".webp"}:
                raise ValueError(f"Unexpected file in image directory: {path}")
            if path.stem in seen:
                raise ValueError(f"Duplicate image ID: {path} and {seen[path.stem]}")
            paths.append(path)
            seen[path.stem] = path
    if not paths:
        raise ValueError(f"No images in {root}")
    return sorted(paths)


def _checked(t, shape, name):
    if not isinstance(t, torch.Tensor) or not t.is_floating_point() or t.ndim != len(shape):
        raise ValueError(f"{name}: expected floating tensor of shape {shape}")
    if any(a == 0 or (b is not None and a != b) for a, b in zip(t.shape, shape)):
        raise ValueError(f"{name}: expected {shape}, got {tuple(t.shape)}")
    if not torch.isfinite(t).all():
        raise ValueError(f"{name}: non-finite tensor")
    return t

def monkeypatch_dinov2_meta_init():
    """Patches Dinov2WithRegistersModel._init_weights to support meta-device initialization."""
    try:
        import transformers.models.dinov2_with_registers.modeling_dinov2_with_registers as dinov2_mod
    except ImportError:
        print("[RAEBackend] Dinov2WithRegistersModel not found in transformers library. Skipping patch.")
        return

    # Check if already patched to avoid recursive patching
    if getattr(dinov2_mod.Dinov2WithRegistersModel, "_is_patched_meta_init", False):
        return

    def patched_init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            if module.weight is not None:
                w = module.weight.data
                if w.device.type == "meta":
                    cpu_tensor = torch.empty(w.shape, dtype=torch.float32)
                    nn.init.trunc_normal_(cpu_tensor, mean=0.0, std=self.config.initializer_range)
                    module.weight.data = cpu_tensor.to(device=w.device, dtype=w.dtype)
                else:
                    nn.init.trunc_normal_(w, mean=0.0, std=self.config.initializer_range)
                if module.bias is not None:
                    module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            if module.bias is not None:
                module.bias.data.zero_()
            if module.weight is not None:
                module.weight.data.fill_(1.0)
        elif isinstance(module, dinov2_mod.Dinov2WithRegistersEmbeddings):
            pe = module.position_embeddings.data
            if pe.device.type == "meta":
                cpu_tensor = torch.empty(pe.shape, dtype=torch.float32)
                nn.init.trunc_normal_(cpu_tensor, mean=0.0, std=self.config.initializer_range)
                module.position_embeddings.data = cpu_tensor.to(device=pe.device, dtype=pe.dtype)
            else:
                nn.init.trunc_normal_(pe, mean=0.0, std=self.config.initializer_range)

    dinov2_mod.Dinov2WithRegistersModel._init_weights = patched_init_weights
    dinov2_mod.Dinov2WithRegistersModel._is_patched_meta_init = True
    print("[RAEBackend] Successfully applied Dinov2WithRegistersModel._init_weights patch for meta-device initialization compatibility.")

class RaeDecoderBackend:
    def __init__(self, model_id: str = MODEL_ID, device: str = "cuda", apply_patch: bool = True, *, revision: str | None = None):
        self.device = device
        self.model_id = model_id
        self.revision = MODEL_REVISION if revision is None and model_id == MODEL_ID else revision
        self.apply_patch = apply_patch
        self.model = None

    def load(self):
        if self.model is not None:
            return self
            
        from diffusers import AutoencoderRAE
        if self.apply_patch:
            monkeypatch_dinov2_meta_init()
            
        print(f"Loading AutoencoderRAE from {self.model_id}...")
        # Diffusers may materialize on meta with low_cpu_mem_usage=True; .to(cuda)
        # then raises "Cannot copy out of meta tensor". Force a real load.
        class ReleasedRAE(AutoencoderRAE):
            def _fix_state_dict_keys_on_load(self, state_dict):
                super()._fix_state_dict_keys_on_load(state_dict)
                # Transformers' Dinov2WithRegistersModel import renames (v5);
                # Diffusers loads the nested encoder without that conversion.
                expected = set(self.state_dict())
                pos = "decoder.decoder_pos_embed"
                if pos in state_dict and pos not in expected:
                    # Diffusers now regenerates (and ignores on load) this
                    # nonpersistent buffer. Use the released grid bit-for-bit.
                    buf = self.get_buffer(pos)
                    saved = state_dict.pop(pos)
                    if buf.shape != saved.shape:
                        raise ValueError(f"Incompatible decoder position grid: {saved.shape}")
                    buf.copy_(saved)
                aliases = {
                    ".attention.attention.query.": ".attention.q_proj.",
                    ".attention.attention.key.": ".attention.k_proj.",
                    ".attention.attention.value.": ".attention.v_proj.",
                    ".attention.output.dense.": ".attention.o_proj.",
                }
                for key in list(state_dict.keys() - expected):
                    if not key.startswith("encoder.encoder.layer."):
                        continue
                    new = key
                    for old, replacement in aliases.items():
                        new = new.replace(old, replacement)
                    if new in expected and new not in state_dict:
                        state_dict[new] = state_dict.pop(key)

        model, info = ReleasedRAE.from_pretrained(
            self.model_id,
            revision=self.revision,
            low_cpu_mem_usage=False,
            output_loading_info=True,
        )
        failures = {k: v for k, v in info.items() if v}
        if failures:
            raise RuntimeError(f"Incomplete RAE checkpoint load: {failures}")
        self.model = model.to(self.device)
        self.model.eval()
        
        # Disable gradients on RAE parameters since it is used as a frozen target/decoder
        for p in self.model.parameters():
            p.requires_grad = False
            
        print("AutoencoderRAE loaded successfully.")
        return self

    @property
    def dtype(self):
        self.load()
        return next(self.model.parameters()).dtype

    @torch.inference_mode()
    def extract_rae_latent(self, images: list[Image.Image] | Image.Image | torch.Tensor):
        """
        Extract RAE spatial latents and global embeddings.
        
        Args:
            images: PIL Image, list of PIL Images, or torch.Tensor in range [0, 1]
            
        Returns:
            dict containing:
                "tokens": Spatial latents of shape [B, 768, 16, 16]
                "global": Mean-pooled embedding of shape [B, 768]
                "unit": L2-normalized mean-pooled embedding of shape [B, 768]
                "norm": Vector norm of mean-pooled embedding of shape [B]
        """
        self.load()
        if isinstance(images, Image.Image):
            images = [images]
            
        if isinstance(images, (list, tuple)):
            if not images or not all(isinstance(image, Image.Image) for image in images):
                raise ValueError("Expected a nonempty sequence of PIL images")
            # Batch only equal source sizes: *all* interpolation/normalization
            # remains inside the native model, identical to encoding singly.
            groups = defaultdict(list)
            for i, image in enumerate(images):
                groups[image.size].append(i)
            rows = [None] * len(images)
            for indices in groups.values():
                x = torch.stack([
                    torch.from_numpy(np.array(images[i].convert("RGB"))).permute(2, 0, 1)
                    for i in indices
                ]).float().div_(255)
                z = self.model.encode(x.to(self.device, self.dtype)).latent
                _checked(z, (len(indices), *LATENT_SHAPE), "encode.latent")
                for i, row in zip(indices, z):
                    rows[i] = row
            tokens = torch.stack(rows)
        else:
            x = _checked(images, (None, 3, None, None), "RGB input")
            if x.min() < 0 or x.max() > 1:
                raise ValueError("RGB input outside [0,1]")
            tokens = self.model.encode(x.to(self.device, self.dtype)).latent
            _checked(tokens, (len(x), *LATENT_SHAPE), "encode.latent")
        
        # Mean pool over spatial dimensions
        global_embed = tokens.float().mean(dim=[-2, -1])  # [B, C]
        
        # L2-normalize to get unit embedding
        unit_embed = F.normalize(global_embed, dim=-1)
        
        # Vector norm of the raw global embedding
        norm = torch.linalg.vector_norm(global_embed, dim=-1)
        _checked(norm, (len(tokens),), "pooled norm")
        if (norm < 1e-12).any():
            raise ValueError("Cannot unit-normalize zero/near-zero pooled RAE embedding")
        
        return {
            "tokens": tokens,
            "global": global_embed,
            "unit": unit_embed,
            "norm": norm
        }

    def decode_differentiable(self, latents: torch.Tensor) -> torch.Tensor:
        """
        Decode RAE spatial latents to an image tensor while preserving gradients.

        Unlike ``generate_from_embeds`` (which is wrapped in ``inference_mode`` and
        returns PIL images), this keeps the autograd graph intact so a loss on the
        decoded image can backprop into the ``latents`` (and therefore the QFormer).
        The RAE itself stays frozen (its parameters have ``requires_grad=False``);
        gradients only flow through it to the input tokens.

        Args:
            latents: RAE spatial latents of shape [B, 768, 16, 16], requires_grad.

        Returns:
            image tensor of shape [B, 3, H, W] in [0, 1] (float, differentiable).
        """
        sample = self.decode_raw(latents)
        return sample.clamp(0.0, 1.0)

    def decode_raw(self, latents: torch.Tensor) -> torch.Tensor:
        """Native pixels before display clipping; diagnostics must inspect these."""
        self.load()
        _checked(latents, (None, *LATENT_SHAPE), "decode latent")
        z = latents.to(self.device, dtype=self.dtype).contiguous()
        if not torch.isfinite(z).all():
            raise ValueError("Decode latent overflows model dtype")
        return _checked(self.model.decode(z).sample, (len(z), 3, 256, 256), "decode.sample")

    @torch.inference_mode()
    def generate_from_embeds(self, latents: torch.Tensor) -> list[Image.Image]:
        """
        Generate images from RAE spatial latents.
        
        Args:
            latents: RAE spatial latents of shape [B, 768, 16, 16]
            
        Returns:
            images: list of PIL Images (each 256x256)
        """
        x_rec = self.decode_differentiable(latents).float().cpu().numpy().transpose(0, 2, 3, 1)
        
        images = []
        for img_arr in x_rec:
            img_uint = (img_arr * 255.0).round().astype("uint8")
            images.append(Image.fromarray(img_uint))
            
        return images
