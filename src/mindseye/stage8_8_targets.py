"""Stage 8.8, phase A: the same visual target from images of 256, 128, 64, 32 and 16 pixels.

The images are reduced and enlarged again before the frozen encoder, so all resolutions share its positions, its scale and its
16x16 grid. Shards hold the absolute mean patch and the absolute 4x4 residual. Both parts are linear in the patches, so that the
position mean, which is known only after all fit images, can be removed when the bank is loaded.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from mindseye.cache import digest
from mindseye.stage8_spatial import pooled

RESOLUTIONS = (256, 128, 64, 32, 16)
GRIDS = (2, 4, 8, 16)
VERSION = "bicubic-antialias-down-up-clamp-v1"

Images = Callable[[Sequence[str]], torch.Tensor]
Encoder = Callable[[torch.Tensor], torch.Tensor]  # RGB `[B, 3, 256, 256]` to native patches `[B, 256, 768]`


def reduced(rgb: torch.Tensor, r: int) -> torch.Tensor:
    """What is left of an image at `r` pixels, again at 256. At 256 the input itself, bit for bit."""
    if rgb.shape[-2:] != (256, 256):
        raise ValueError(f"the encoder's own input is 256x256, got {tuple(rgb.shape)}")
    if r not in RESOLUTIONS:
        raise ValueError(f"unknown resolution {r}")
    if r == 256:
        return rgb
    resize = lambda x, n: F.interpolate(x, size=(n, n), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)  # noqa: E731
    return resize(resize(rgb.float(), r), 256)


def absolute(patches: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean patch and residual field, before any position mean is removed."""
    g = patches.mean(1)
    return g, patches - g[:, None]


def centered(glob: torch.Tensor, grid: torch.Tensor, mean: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`G` and the 4x4 `S` of `Y = M + G + S` from the absolute parts and the position mean `[256, 768]`."""
    g, s = absolute(mean[None].to(glob))
    return glob - g, grid - pooled(s, 4)


@torch.no_grad()
def write_bank(root: Path, names: Sequence[str], fit: np.ndarray, images: Images, encoder: Encoder, dev: torch.device, key: Mapping[str, Any],
               shard: int = 1024, batch: int = 32, log: Callable[[str], None] = print) -> Path:
    """One pass over the images for all resolutions. Finished shards stay after a restart; another list, split or encoder is another directory."""
    if len(names) != len(set(names)) or len(names) != len(fit):
        raise ValueError("every image exactly once, with its role")
    key = {**key, "preprocessing": VERSION, "resolutions": RESOLUTIONS, "images": digest(list(names)), "fit": digest(np.flatnonzero(fit).tolist())}
    root = root / f"targets_{digest(key)[:12]}"
    root.mkdir(parents=True, exist_ok=True)
    for k, start in enumerate(range(0, len(names), shard)):
        path = root / f"{k:03d}.safetensors"
        if path.is_file():
            continue
        part, use = list(names[start : start + shard]), torch.as_tensor(fit[start : start + shard])
        acc: dict[str, list[torch.Tensor]] = {}
        total: dict[str, torch.Tensor] = {}
        slices = [slice(i, i + batch) for i in range(0, len(part), batch)]
        with ThreadPoolExecutor(8) as pool:
            for s, rgb in zip(slices, pool.map(lambda s: images(part[s]), slices)):  # noqa: B023
                rgb, on = rgb.to(dev), use[s].to(dev)
                for r in RESOLUTIONS:
                    x = encoder(reduced(rgb, r)).float()
                    if not torch.isfinite(x).all():
                        raise FloatingPointError(f"target at {r} pixels is not finite")
                    g, f = absolute(x)
                    if (worst := float((g[:, None] + f - x).abs().max())) >= 1e-5:
                        raise ValueError(f"the parts do not add up to the patches: {worst}")
                    acc.setdefault(f"{r}/global", []).append(g.cpu())
                    acc.setdefault(f"{r}/grid", []).append(pooled(f, 4).half().cpu())
                    square = torch.stack([pooled(f, q).square().mean(1) for q in GRIDS], 1)  # features apart, positions together
                    for n, v in (("sum", x[on]), ("square", square[on]), ("global square", g[on].square())):
                        total[f"{r}/{n}"] = total.get(f"{r}/{n}", 0) + v.double().sum(0)
        out = {n: torch.cat(v) for n, v in acc.items()} | {n: v.cpu().contiguous() for n, v in total.items()} | {"fit": use.sum()[None]}
        partial = path.with_suffix(".partial")
        save_file(out, partial, metadata={"names": digest(part), "key": digest(key)})
        partial.replace(path)
        log(f"targets: {min(start + shard, len(names))} of {len(names)} images")
    return root


class Targets:
    """The bank of one resolution, centered with the fit images only."""

    def __init__(self, root: Path, count: int, r: int, dev: torch.device) -> None:
        files = sorted(root.glob("*.safetensors"))
        read: dict[str, list[torch.Tensor]] = {n: [] for n in ("global", "grid", "sum", "square", "global square")}
        fit = 0
        for f in files:
            with safe_open(str(f), "pt") as d:
                fit += int(d.get_tensor("fit"))
                for n, v in read.items():
                    v.append(d.get_tensor(f"{r}/{n}"))
        glob = torch.cat(read["global"]).to(dev)
        if len(glob) != count:
            raise ValueError(f"the bank has {len(glob)} of {count} images")
        if not fit:
            raise ValueError("no fit image: the position mean is undefined")
        self.r, self.mean = r, (sum(read["sum"]) / fit).to(dev)
        self.glob, self.grid = centered(glob, torch.cat(read["grid"]).to(dev).float(), self.mean.float())
        g, s = absolute(self.mean[None])
        middle = torch.stack([pooled(s, q)[0].square().mean(0) for q in GRIDS])
        spread = (sum(read["square"]) / fit).to(dev) - middle  # per grid and feature, around the mean field
        self.variance = {"global": float(((sum(read["global square"]) / fit).to(dev) - g[0].square()).sum())} | {f"{q}x{q}": float(v.sum()) for q, v in zip(GRIDS, spread)}

    def parts(self, kind: str) -> torch.Tensor:
        return self.glob if kind == "global" else self.grid if kind == "4x4" else halved(self.grid)


def halved(grid: torch.Tensor) -> torch.Tensor:
    """The 2x2 field from the 4x4 one: means of means over equal blocks are the means."""
    return grid.unflatten(1, (2, 2, 2, 2)).mean((2, 4)).flatten(1, 2)
