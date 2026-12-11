"""Pinned recovery experiment releases. The historical Base backend stays fingerprint-stable."""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from .rae_backend import LATENT_SHAPE, MODEL_ID, MODEL_REVISION, RaeDecoderBackend, _checked

LARGE_ID = "nyu-visionx/RAE-dinov2-wReg-large-ViTXL-n08"
LARGE_REVISION = "de59cdf32cc515014081afcfc3ec24d82605b7fb"
RELEASES = {
    "base": (MODEL_ID, MODEL_REVISION, LATENT_SHAPE,
             "db72140f02a4661359a48ae7b497c84132ef6bb2be301e7cf57cf31721970b8c"),
    "large": (LARGE_ID, LARGE_REVISION, (1024, 16, 16),
              "0f4e8338d995026119dcaaf6d341ec59e67a4419171da25654c66ccf002fc158"),
}


class RecoveryRAE(RaeDecoderBackend):
    """Same strict weight loader, native transform and differentiable decoder for either release."""

    def __init__(self, size: str, device: str = "cuda"):
        model_id, revision, self.latent_shape, self.weights_sha256 = RELEASES[size]
        super().__init__(model_id, device=device, revision=revision)

    @torch.inference_mode()
    def extract_rae_latent(self, images):
        if isinstance(images, Image.Image):
            images = [images]
        if isinstance(images, (list, tuple)):
            if not images or any(not isinstance(im, Image.Image) for im in images):
                raise ValueError("expected nonempty PIL image batch")
            groups = {}
            for idx, im in enumerate(images):
                groups.setdefault(im.size, []).append(idx)
            tokens = [None] * len(images)
            for group in groups.values():
                rgb = torch.stack([torch.from_numpy(np.array(images[i].convert("RGB"))).permute(2, 0, 1)
                                   for i in group]).float().div_(255)
                for idx, row in zip(group, self._encode_rgb(rgb), strict=True):
                    tokens[idx] = row
            grids = torch.stack(tokens)
        else:
            grids = self._encode_rgb(images)
        pooled = grids.float().mean((-2, -1))
        norms = pooled.norm(dim=1)
        if not torch.isfinite(norms).all() or (norms < 1e-12).any():
            raise ValueError("invalid native pooled norm")
        return {"tokens": grids, "global": pooled, "norm": norms, "unit": pooled / norms[:, None]}

    def _encode_rgb(self, rgb):
        _checked(rgb, (None, 3, None, None), "RGB input")
        if rgb.min() < 0 or rgb.max() > 1:
            raise ValueError("RGB input outside [0,1]")
        self.load()
        return _checked(self.model.encode(rgb.to(self.device, self.dtype)).latent,
                        (len(rgb), *self.latent_shape), "encode.latent")

    def decode_raw(self, latents):
        _checked(latents, (None, *self.latent_shape), "decode latent")
        self.load()
        z = latents.to(self.device, self.dtype).contiguous()
        _checked(z, (len(z), *self.latent_shape), "decoder input")
        return _checked(self.model.decode(z).sample, (len(z), 3, 256, 256), "decode.sample")
