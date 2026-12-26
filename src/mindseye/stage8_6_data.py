"""Stage 8.6 — labels of training images: concept membership from the verified THINGS tables, and appearance measured from pixels.

Concept membership says what an image was chosen for, not everything that is visible in it. An unknown value is NaN, never "no".
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

FLAGS = ("animate", "animal", "human_body", "natural", "manufactured", "food", "vehicle", "tool", "plant")
GROUPS = ("clothing", "furniture", "electronic device", "container", "sports equipment", "musical instrument")
LEAST = {"fit": 100, "validation": 20}  # images with and without a property


def concept_labels(concepts: Sequence[str], table: Mapping[str, Mapping[str, Any]]) -> tuple[list[str], torch.Tensor]:
    """`[N, K]` with 1, 0 and NaN. A concept without a supercategory is unknown for all of them."""
    flag = lambda v: float("nan") if v in ("", None) else float(v)  # noqa: E731
    rows = []
    for c in concepts:
        r = table[c]
        group = r["supercategory"]
        rows.append([flag(r[k]) for k in FLAGS] + [float("nan") if not group else float(group == k) for k in GROUPS])
    return [*FLAGS, *GROUPS], torch.tensor(rows)


def eligible(fit: torch.Tensor, validation: torch.Tensor) -> torch.Tensor:
    """Tasks with enough positive and negative images on both sides."""
    enough = lambda y, n: ((y == 1).sum(0) >= n) & ((y == 0).sum(0) >= n)  # noqa: E731
    return enough(fit, LEAST["fit"]) & enough(validation, LEAST["validation"])


def positive_weight(fit: torch.Tensor) -> torch.Tensor:
    return ((fit == 0).sum(0) / (fit == 1).sum(0).clamp(min=1)).sqrt().clamp(0.5, 5.0)


def lab(rgb: torch.Tensor) -> torch.Tensor:
    """sRGB `[B, 3, H, W]` in 0..1 to CIE Lab (D65)."""
    linear = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    m = rgb.new_tensor([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
    xyz = torch.einsum("ij,bjhw->bihw", m, linear) / rgb.new_tensor([0.95047, 1.0, 1.08883])[:, None, None]
    f = torch.where(xyz > (6 / 29) ** 3, xyz.clamp(min=1e-12) ** (1 / 3), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return torch.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)


def appearance(rgb: torch.Tensor) -> dict[str, torch.Tensor]:
    """One value per image and measure, from the 256 x 256 picture that the encoder sees."""
    x = lab(rgb.float())
    light = x[:, 0] / 100
    dx, dy = light[:, :, 1:] - light[:, :, :-1], light[:, 1:] - light[:, :-1]
    size = (dx[:, :-1].square() + dy[:, :, :-1].square()).sqrt()
    n = light.shape[-1]
    power = torch.fft.fftshift(torch.fft.fft2(light - light.mean((1, 2), keepdim=True)).abs().square(), dim=(1, 2))
    axis = torch.arange(n, device=rgb.device) - n // 2
    radius = (axis[:, None] ** 2 + axis[None] ** 2).sqrt()
    band = lambda lo, hi: torch.log10((power * ((radius >= lo) & (radius < hi))).sum((1, 2)) / n**4 + 1e-8)  # noqa: E731
    centred = light - light.mean((1, 2), keepdim=True)
    q = n // 4
    middle = size[:, q:-q, q:-q].mean((1, 2))
    local = F.avg_pool2d(light[:, None] ** 2, 8) - F.avg_pool2d(light[:, None], 8) ** 2
    return {"lightness": x[:, 0].mean((1, 2)), "red-green": x[:, 1].mean((1, 2)), "blue-yellow": x[:, 2].mean((1, 2)), "contrast": x[:, 0].flatten(1).std(1),
            "saturation": x[:, 1:].square().sum(1).sqrt().mean((1, 2)), "edge density": (size > 0.05).float().mean((1, 2)),
            "horizontal change": torch.log10(dx.square().mean((1, 2)) + 1e-8), "vertical change": torch.log10(dy.square().mean((1, 2)) + 1e-8),
            "low frequencies": band(1, 8), "middle frequencies": band(8, 32), "high frequencies": band(32, n), "symmetry": F.cosine_similarity(centred.flatten(1), centred.flip(2).flatten(1)),
            "detail in the center": torch.log10((middle + 1e-4) / (size.mean((1, 2)) + 1e-4)), "texture": torch.log10(local.clamp(min=0).mean((1, 2, 3)) + 1e-8)}


def auroc(score: torch.Tensor, label: torch.Tensor) -> float:
    """Chance that a positive image scores above a negative one, ties half. NaN labels are left out."""
    on = torch.isfinite(label)
    s, y = score[on].double(), label[on] == 1
    n, m = int(y.sum()), int((~y).sum())
    if not n or not m:
        return float("nan")
    _, inverse, count = s.unique(return_inverse=True, return_counts=True)
    last = count.cumsum(0).double()
    rank = (last - (count - 1) / 2)[inverse]
    return float((rank[y].sum() - n * (n + 1) / 2) / (n * m))


def explained(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """R2 per column against the mean of the scored images."""
    return 1 - (target - pred).square().sum(0) / (target - target.mean(0)).square().sum(0).clamp(min=1e-12)
