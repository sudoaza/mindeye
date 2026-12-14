"""Shared Stage 4 guided-diffusion generation, visual correspondence scoring, and grid rendering.

Uses `stabilityai/sdxl-turbo` with `h94/IP-Adapter` (`sdxl_models/ip-adapter_sdxl_vit-h.safetensors`),
the exact pretrained ViT-H-14 conditioning path documented by ATM (pinned commit 49cb3a2), and
evaluates generated images with both DINOv2-Large RAE and ViT-H-14 CLIP visual correspondence.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

SDXL_TURBO_ID = "stabilityai/sdxl-turbo"
IP_ADAPTER_ID = "h94/IP-Adapter"
IP_ADAPTER_SUBFOLDER = "sdxl_models"
IP_ADAPTER_WEIGHT = "ip-adapter_sdxl_vit-h.safetensors"
CLIP_ENCODER_SUBFOLDER = "models/image_encoder"


class IPAdapterSDXLGenerator:
    """Thin wrapper around SDXL-Turbo + ViT-H-14 IP-Adapter with matched-seed generation."""

    def __init__(self, *, device: str = "cuda", dtype=torch.float16):
        self.device = torch.device(device)
        self.dtype = dtype
        self.pipe = None
        self.clip_encoder = None
        self.clip_processor = None
        self._empty_prompt_cache: tuple[torch.Tensor, torch.Tensor] | None = None

    def load_clip(self):
        if self.clip_encoder is not None:
            return
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

        self.clip_processor = CLIPImageProcessor(
            do_resize=True,
            size={"shortest_edge": 224},
            do_center_crop=True,
            crop_size={"height": 224, "width": 224},
            do_rescale=True,
            do_normalize=True,
            image_mean=[0.48145466, 0.4578275, 0.40821073],
            image_std=[0.26862954, 0.26130258, 0.27577711],
        )
        self.clip_encoder = CLIPVisionModelWithProjection.from_pretrained(
            IP_ADAPTER_ID, subfolder=CLIP_ENCODER_SUBFOLDER, torch_dtype=self.dtype
        ).to(self.device).eval()

    def load_generator(self):
        if self.pipe is not None:
            return
        from diffusers import AutoPipelineForText2Image

        pipe = AutoPipelineForText2Image.from_pretrained(
            SDXL_TURBO_ID, torch_dtype=self.dtype, variant="fp16"
        ).to(self.device)
        pipe.set_progress_bar_config(disable=True)
        pipe.load_ip_adapter(
            IP_ADAPTER_ID, subfolder=IP_ADAPTER_SUBFOLDER, weight_name=IP_ADAPTER_WEIGHT)
        pipe.set_ip_adapter_scale(1.0)
        self.pipe = pipe

    @torch.inference_mode()
    def encode_clip_vith(self, images: Sequence[Image.Image], batch_size: int = 32) -> torch.Tensor:
        """Encode PIL images into raw (unnormalized) 1024-dim IP-Adapter ViT-H-14 embeddings."""
        self.load_clip()
        outs = []
        for start in range(0, len(images), batch_size):
            batch = [im.convert("RGB") for im in images[start:start + batch_size]]
            inputs = self.clip_processor(images=batch, return_tensors="pt").to(self.device, dtype=self.dtype)
            embeds = self.clip_encoder(**inputs).image_embeds.float().cpu()
            outs.append(embeds)
        return torch.cat(outs, dim=0)

    @torch.inference_mode()
    def decode_latent_fp32(self, latent_4xhxw: torch.Tensor) -> Image.Image:
        """Decode one scaled SDXL VAE latent `(1, 4, H, W)` or `(4, H, W)` to PIL RGB in fp32."""
        self.load_generator()
        vae = self.pipe.vae
        orig_dtype = vae.dtype
        try:
            if orig_dtype != torch.float32:
                vae.to(torch.float32)
            lat = torch.as_tensor(latent_4xhxw, device=self.device, dtype=torch.float32)
            if lat.ndim == 3:
                lat = lat.unsqueeze(0)
            img_t = vae.decode(lat / vae.config.scaling_factor, return_dict=False)[0]
            img_np = (
                ((img_t[0].float().clamp(-1.0, 1.0) + 1.0) * 127.5)
                .permute(1, 2, 0)
                .cpu()
                .numpy()
                .astype(np.uint8)
            )
        finally:
            if orig_dtype != torch.float32:
                vae.to(orig_dtype)
        return Image.fromarray(img_np)

    def _get_empty_prompt_embeds(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._empty_prompt_cache is None:
            self.load_generator()
            prompt_embeds, _, pooled_prompt_embeds, _ = self.pipe.encode_prompt(
                prompt="",
                device=self.device,
                num_images_per_prompt=1,
                do_classifier_free_guidance=False,
            )
            self._empty_prompt_cache = (prompt_embeds, pooled_prompt_embeds)
        return self._empty_prompt_cache

    @torch.inference_mode()
    def generate(
        self,
        embed_1024: torch.Tensor | None,
        *,
        seed: int,
        num_inference_steps: int = 4,
        ip_adapter_scale: float = 1.0,
        height: int = 512,
        width: int = 512,
    ) -> Image.Image:
        """Generate one image from a 1024-dim ViT-H-14 embedding (or unconditional if None).

        Denoises in fp16 UNet and decodes the final latent ONCE in fp32 to avoid SDXL fp16 VAE drift.
        """
        self.load_generator()
        if embed_1024 is None or ip_adapter_scale <= 0.0:
            self.pipe.set_ip_adapter_scale(0.0)
            cond = torch.zeros((1, 1, 1024), device=self.device, dtype=self.dtype)
        else:
            self.pipe.set_ip_adapter_scale(float(ip_adapter_scale))
            cond = torch.as_tensor(embed_1024, device=self.device, dtype=self.dtype).reshape(1, 1, 1024)
        gen = torch.Generator(device=self.device).manual_seed(int(seed))
        result = self.pipe(
            prompt="",
            ip_adapter_image_embeds=[cond],
            num_inference_steps=int(num_inference_steps),
            guidance_scale=0.0,
            height=int(height),
            width=int(width),
            generator=gen,
            output_type="latent",
        )
        return self.decode_latent_fp32(result.images)

    @torch.inference_mode()
    def generate_from_latent(
        self,
        embed_1024: torch.Tensor | None,
        init_latent: torch.Tensor,
        *,
        seed: int,
        strength: float = 0.75,
        num_inference_steps: int = 4,
        ip_adapter_scale: float = 1.0,
    ) -> Image.Image:
        """Direct latent-space img2img denoising with ZERO VAE decode/re-encode round-trip.

        `init_latent` must already be scaled by `vae.config.scaling_factor` with shape `(4, H, W)`
        or `(1, 4, H, W)`. Adds noise directly at the strength-selected timestep, denoises with the
        SDXL-Turbo UNet (`guidance_scale=0.0`), and performs a SINGLE fp32 VAE decode at the end.
        """
        self.load_generator()
        if not 0.0 < float(strength) <= 1.0:
            raise ValueError(f"strength must be in (0, 1], got {strength}")
        if embed_1024 is None or ip_adapter_scale <= 0.0:
            self.pipe.set_ip_adapter_scale(0.0)
            cond = torch.zeros((1, 1, 1024), device=self.device, dtype=self.dtype)
        else:
            self.pipe.set_ip_adapter_scale(float(ip_adapter_scale))
            cond = torch.as_tensor(embed_1024, device=self.device, dtype=self.dtype).reshape(1, 1, 1024)

        lat = torch.as_tensor(init_latent, device=self.device, dtype=self.dtype)
        if lat.ndim == 3:
            lat = lat.unsqueeze(0)
        if lat.ndim != 4 or lat.shape[1] != 4:
            raise ValueError(f"Expected SDXL latent (1, 4, H, W), got {tuple(lat.shape)}")

        height = int(lat.shape[2] * self.pipe.vae_scale_factor)
        width = int(lat.shape[3] * self.pipe.vae_scale_factor)

        prompt_embeds, pooled_prompt_embeds = self._get_empty_prompt_embeds()
        add_time_ids = self.pipe._get_add_time_ids(
            (height, width),
            (0, 0),
            (height, width),
            dtype=prompt_embeds.dtype,
            text_encoder_projection_dim=self.pipe.text_encoder_2.config.projection_dim,
        ).to(self.device)
        ip_embeds_prepared = self.pipe.prepare_ip_adapter_image_embeds(
            None, [cond], self.device, 1, False
        )
        added_cond_kwargs = {
            "text_embeds": pooled_prompt_embeds,
            "time_ids": add_time_ids,
            "image_embeds": ip_embeds_prepared,
        }

        scheduler = self.pipe.scheduler
        scheduler.set_timesteps(int(num_inference_steps), device=self.device)
        n_active = min(int(int(num_inference_steps) * float(strength)), int(num_inference_steps))
        n_active = max(n_active, 1)
        t_start = max(len(scheduler.timesteps) - n_active, 0)
        timesteps = scheduler.timesteps[t_start:]

        gen = torch.Generator(device=self.device).manual_seed(int(seed))
        noise = torch.randn(lat.shape, generator=gen, device=self.device, dtype=lat.dtype)
        if float(strength) >= 1.0:
            latents = noise * scheduler.init_noise_sigma
        else:
            latents = scheduler.add_noise(lat, noise, timesteps[:1])

        for t in timesteps:
            latent_model_input = scheduler.scale_model_input(latents, t)
            noise_pred = self.pipe.unet(
                latent_model_input,
                t,
                encoder_hidden_states=prompt_embeds,
                added_cond_kwargs=added_cond_kwargs,
                return_dict=False,
            )[0]
            latents = scheduler.step(noise_pred, t, latents, generator=gen, return_dict=False)[0]

        return self.decode_latent_fp32(latents)


def correspondence_metrics(gen_feats: torch.Tensor, orig_feats: torch.Tensor) -> dict:
    """Compute diagonal cosine, matched-minus-mismatched cosine, and pairwise identification."""
    g = F.normalize(torch.as_tensor(gen_feats, dtype=torch.float32), dim=-1)
    o = F.normalize(torch.as_tensor(orig_feats, dtype=torch.float32), dim=-1)
    sim = (g @ o.T).numpy()
    n = len(sim)
    rows = np.arange(n)
    diag = sim[rows, rows]
    off_mean = (sim.sum(1) - diag) / max(n - 1, 1)
    better = (sim > diag[:, None]).sum(1)
    tied = (sim == diag[:, None]).sum(1)
    pairwise = 1.0 - (better + (tied - 1) / 2.0) / max(n - 1, 1)
    return {
        "n": int(n),
        "mean_cosine": float(diag.mean()),
        "mean_mismatched_cosine": float(off_mean.mean()),
        "matched_minus_mismatched": float((diag - off_mean).mean()),
        "pairwise_identification": float(pairwise.mean()),
        "per_image_cosine": [float(x) for x in diag],
    }


def score_generation_conditions(
    originals: Sequence[Image.Image],
    generated_by_condition: Mapping[str, Sequence[Image.Image]],
    *,
    generator: IPAdapterSDXLGenerator,
    rae,
) -> dict:
    """Score every generation condition against original stimuli in both CLIP ViT-H-14 and Large RAE."""
    orig_clip = generator.encode_clip_vith(originals)
    orig_rae = rae.extract_rae_latent([im.resize((256, 256), Image.BICUBIC) for im in originals])["global"].float().cpu()

    metrics = {}
    for name, images in generated_by_condition.items():
        gen_clip = generator.encode_clip_vith(images)
        gen_rae = rae.extract_rae_latent([im.resize((256, 256), Image.BICUBIC) for im in images])["global"].float().cpu()
        metrics[name] = {
            "clip_vith": correspondence_metrics(gen_clip, orig_clip),
            "large_rae": correspondence_metrics(gen_rae, orig_rae),
        }
    return metrics


def render_comparison_grid(
    row_order: Sequence[tuple[str, str]],
    images_by_row: Mapping[str, Sequence[Image.Image]],
    col_labels: Sequence[str],
    *,
    out_path: Path | str,
    title: str,
    row_subtitles: Mapping[str, str] | None = None,
    cell_size: int = 192,
):
    """Render a clean labeled comparison grid PNG (rows = conditions, cols = fixed stimuli)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_rows = len(row_order)
    n_cols = len(col_labels)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(n_cols * 2.1 + 2.2, n_rows * 2.1 + 0.9),
        dpi=150, squeeze=False,
    )
    fig.suptitle(title, fontsize=12, fontweight="bold", y=0.995)
    for r, (key, label) in enumerate(row_order):
        imgs = images_by_row[key]
        sub = row_subtitles.get(key, "") if row_subtitles else ""
        ylabel = f"{label}\n{sub}" if sub else label
        for c in range(n_cols):
            ax = axes[r][c]
            ax.imshow(imgs[c].convert("RGB").resize((cell_size, cell_size), Image.BICUBIC))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.5)
                spine.set_color("#cccccc")
            if r == 0:
                ax.set_title(col_labels[c], fontsize=8, pad=3)
            if c == 0:
                ax.set_ylabel(ylabel, fontsize=8, rotation=0, labelpad=6, ha="right", va="center")
    plt.tight_layout(rect=[0.11, 0.0, 1.0, 0.97])
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path
