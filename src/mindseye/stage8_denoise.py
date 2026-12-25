"""Stage 8.3 — the two learned diffusion levels as denoisers that are trained and tested on their own.

DINO level: clean image tokens, corrupted in the ways in which EEG predictions are wrong. Needs images only.
UBM level: tokens of a corrupted EEG window, recovered towards the clean tokens and towards other presentations of the image.
All tokens are standardized as in `Inmortal`: zero mean and unit variance over training targets.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import torch
import torch.nn as nn

from mindseye.stage7_10_spatial import dct15_to_spatial, spatial_to_dct15
from mindseye.stage8_inmortal import DIM, N_DINO, N_ELECTRODES, FlowDenoiser, L06Residual, RawPatches, integrate

SHARES = {"gaussian": 0.25, "attenuated": 0.25, "masked": 0.15, "eeg_residual": 0.25, "clean": 0.10}
L06_DROPOUT = 0.20
SHIFT_SAMPLES = 2  # 10 ms at 200 Hz


# ---------------------------------------------------------------------------
# Corruption of image tokens
# ---------------------------------------------------------------------------


def prediction_gain(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Amplitude of the target in a prediction `[N, T, D]`, one value for the first token and one for the others.

    It says nothing about information: a prediction of 0.02 times the target has gain 0.02 and identifies every image.
    """
    fit = lambda a, b: (a * b).sum() / b.pow(2).sum()  # noqa: E731
    return torch.stack([fit(pred[:, :1], target[:, :1]), *[fit(pred[:, 1:], target[:, 1:])] * (pred.shape[1] - 1)])[:, None]


def mask_cells(y: torch.Tensor, scale: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """Remove cells of the 4x4 grid from the 15 spatial tokens. `keep [B, 16]`; the coefficients themselves are not image regions."""
    grid = dct15_to_spatial(y[:, 1:] * scale[1:]) * keep[..., None]
    return torch.cat([y[:, :1], spatial_to_dct15(grid - grid.mean(1, keepdim=True)) / scale[1:]], 1)


def corrupt_tokens(
    y12: torch.Tensor, y06: torch.Tensor, kind: torch.Tensor, residual: Mapping[str, torch.Tensor], gain: Mapping[str, torch.Tensor],
    scale: torch.Tensor, generator: torch.Generator, strength: float | None = None, mix: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Corrupted `(layer 12 [B, 16, D], layer 6 [B, 17, D])`; `kind` indexes `SHARES`.

    `residual` holds what real EEG predictions contain besides the attenuated target. Both layers take it from the same
    presentation, because their real errors are correlated; all other corruptions are independent. With `mix` every sample gets a new
    random combination with the same covariance: a few thousand fixed residuals are memorized within minutes. `strength` in [0, 1]
    fixes the severity for tests, otherwise it is drawn for every sample and layer.
    """
    b, dev, names = len(y12), y12.device, list(SHARES)
    u = lambda *s: torch.rand(s, device=dev, generator=generator)  # noqa: E731
    level = lambda: u(b, 1, 1) if strength is None else torch.full((b, 1, 1), strength, device=dev)  # noqa: E731
    m, spread = len(residual["l12"]), 0.5 + level()
    if mix:
        weight = torch.randn((b, m), device=dev, generator=generator) / m**0.5
        error = {k: (weight @ v.flatten(1)).view(b, *v.shape[1:]) for k, v in residual.items()}
    else:
        row = torch.randint(m, (b,), device=dev, generator=generator)
        error = {k: v[row] for k, v in residual.items()}
    out = []
    for layer, y in (("l12", y12), ("l06", y06)):
        eps, a = torch.randn(y.shape, device=dev, generator=generator), level()
        keep = u(b, 16) >= 0.25 + 0.75 * a[:, :, 0]
        made = {
            "gaussian": y + (0.1 + 1.9 * a) * eps,
            "attenuated": (0.7 - 0.65 * a) * y + 0.5 * level() * eps,
            "masked": mask_cells(y, scale, keep) if layer == "l12" else torch.cat([y[:, :1], y[:, 1:] * keep[..., None]], 1),
            "eeg_residual": gain[layer] * y + spread * error[layer],
            "clean": y + 0.05 * a * eps,
        }
        out.append(torch.stack([made[n] for n in names])[kind, torch.arange(b, device=dev)])
    return out[0], out[1]


# ---------------------------------------------------------------------------
# Corruption of EEG
# ---------------------------------------------------------------------------


def colored_noise(shape: Sequence[int], generator: torch.Generator, device: torch.device) -> torch.Tensor:
    """Noise with a 1/f power spectrum and unit variance over time."""
    f = torch.fft.rfft(torch.randn(tuple(shape), device=device, generator=generator))
    weight = torch.arange(f.shape[-1], device=device).clamp(min=1).float().rsqrt()
    weight[0] = 0
    x = torch.fft.irfft(f * weight, n=shape[-1])
    return x / x.std(-1, keepdim=True)


def corrupt_eeg(wide: torch.Tensor, generator: torch.Generator, *, untouched: float = 0.2, only: str | None = None) -> torch.Tensor:
    """Corrupted windows from `wide [B, C, N + 2 * SHIFT_SAMPLES]`, whose margins are real neighbouring samples.

    `only` applies a single corruption at its largest strength, for tests.
    """
    (b, c, n), dev = wide.shape, wide.device
    n -= 2 * SHIFT_SAMPLES
    u = lambda *s: torch.rand(s, device=dev, generator=generator)  # noqa: E731
    amount = lambda name: (u(b, 1, 1) if only is None else torch.full((b, 1, 1), float(only == name), device=dev))  # noqa: E731
    pos = torch.arange(n, device=dev)
    at = torch.randint(0, 2 * SHIFT_SAMPLES + 1, (b,), device=dev, generator=generator)
    if only == "shift":  # both directions equally often
        at = torch.arange(b, device=dev) % 2 * 2 * SHIFT_SAMPLES
    elif only is not None:
        at = torch.full_like(at, SHIFT_SAMPLES)
    clean = wide[..., SHIFT_SAMPLES : SHIFT_SAMPLES + n]
    x, sd = wide.gather(2, (at[:, None] + pos)[:, None].expand(b, c, n)), clean.std(-1, keepdim=True)
    x = x * (1 + 0.2 * amount("gain") * (2 * u(b, c, 1) - 1))
    x = x + 0.3 * amount("noise") * sd * torch.randn(x.shape, device=dev, generator=generator)
    x = x + 0.2 * amount("colored") * sd * colored_noise(x.shape, generator, dev)
    x = x + 0.2 * amount("drift") * sd * (2 * u(b, c, 1) - 1) * torch.linspace(-1, 1, n, device=dev) * 3**0.5
    length = (2 + 18 * amount("mask")[:, 0]).round() * (1 if only in (None, "mask") else 0)
    start = u(b, 1) * (n - length)
    x = x.masked_fill(((pos >= start) & (pos < start + length))[:, None], 0.0)
    x = x * (u(b, c, 1) >= 0.2 * amount("dropout"))
    return torch.where(u(b, 1, 1) < untouched, clean, x) if only is None else x


CORRUPTIONS = ("noise", "colored", "gain", "drift", "mask", "dropout", "shift")


# ---------------------------------------------------------------------------
# The two levels on their own
# ---------------------------------------------------------------------------


class DinoDenoiser(nn.Module):
    """The denoiser of the DINO level with its layer 6 term. There is no history and no EEG state: these operands are zero."""

    noise = 0.3  # of the source at s = 1, as in `InmortalConfig.source_noise`
    steps = 4

    def __init__(self) -> None:
        super().__init__()
        self.denoiser = FlowDenoiser(N_DINO, 384, 4, 8, 3, (N_ELECTRODES,))
        self.l06_condition = L06Residual(384, 0.1)

    def load_level(self, saved: Mapping[str, torch.Tensor]) -> None:
        """Weights of a trained `Inmortal`, without those of the removed image feedback. The layer 6 term stays new."""
        own = self.denoiser.state_dict()
        self.denoiser.load_state_dict({k: saved[f"dino_denoiser.{k}"] for k in own})

    def bind(self, start: torch.Tensor, l06: torch.Tensor, present: torch.Tensor):
        """`present [B]` tells which samples have a layer 6 prediction."""
        zero, u = torch.zeros_like(start), start.new_zeros((len(start), N_ELECTRODES, DIM))
        context = self.l06_condition(l06)
        term = lambda h: self.l06_condition.residual(h, context) * present[:, None, None]  # noqa: E731
        return lambda x, s: self.denoiser(x, s, start, (zero,), (u,), residual=term)


class UbmDenoiser(nn.Module):
    """The denoiser of the UBM level with its raw EEG branch, without history and without DINO feedback."""

    noise = 0.1
    steps = 2

    def __init__(self) -> None:
        super().__init__()
        self.raw = RawPatches(256)
        self.denoiser = FlowDenoiser(N_ELECTRODES, 256, 2, 8, 3, (N_DINO,))

    def load_level(self, saved: Mapping[str, torch.Tensor]) -> None:
        for part, name in ((self.raw, "raw"), (self.denoiser, "ubm_denoiser")):
            part.load_state_dict({k: saved[f"{name}.{k}"] for k in part.state_dict()})

    def bind(self, start: torch.Tensor, eeg: torch.Tensor):
        zero, d, raw = torch.zeros_like(start), start.new_zeros((len(start), N_DINO, DIM)), self.raw(eeg)
        return lambda x, s: self.denoiser(x, s, start, (zero,), (d,), raw)


def restore(level: DinoDenoiser | UbmDenoiser, start: torch.Tensor, *condition: torch.Tensor, generator: torch.Generator, steps: int | None = None) -> torch.Tensor:
    """Inference: nothing but the corrupted tokens and noise. One step gives the direct estimate, more steps the flow."""
    noise = level.noise * torch.randn(start.shape, device=start.device, generator=generator)
    return integrate(level.bind(start, *condition), start, noise, steps or level.steps)


def exposure_gap(denoise, start: torch.Tensor, target: torch.Tensor, noise: torch.Tensor, steps: int) -> dict[str, dict[str, torch.Tensor]]:
    """Error of the clean estimate at every level, from the training input (which contains the target) and from the model's own trajectory."""
    out, x = {}, start + noise
    grid = torch.linspace(1, 0, steps + 1, device=start.device)
    error = lambda v: (v.float() - target).pow(2).mean((1, 2))  # noqa: E731
    for s, following in zip(grid[:-1], grid[1:]):
        level = s.expand(len(x))
        own = denoise(x, level)
        out[f"{float(s):.2f}"] = {"training_input": error(denoise((1 - s) * target + s * (start + noise), level)), "own_trajectory": error(own)}
        x = x + (following - s) * (x - own) / s
    return out


def leave_one_out_mean(values: torch.Tensor, group: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean of the other members of every group, and whether there are any."""
    n = torch.bincount(group)
    total = values.new_zeros((len(n), *values.shape[1:])).float().index_add_(0, group, values.float())
    others = n[group] - 1
    shape = (-1, *[1] * (values.ndim - 1))
    return (total[group] - values.float()) / others.clamp(min=1).view(shape), others > 0
