"""Reconstruction objective for the existing token readout; all outputs stay in native RAE units."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .spatial_readout import SpatialTokenReadout


def decompose(delta):
    """Return one per-image global vector and a zero-spatial-mean residual grid."""
    g = delta.mean(dim=(-2, -1), keepdim=True)
    return g, delta - g


def rms(x: torch.Tensor) -> torch.Tensor:
    """Differentiable per-image RMS over (C, H, W) with 1e-12 floor."""
    return x.square().mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-12).sqrt()


def normalize_native_delta(
    delta: torch.Tensor,
    y_mean: torch.Tensor,
    ref_g: torch.Tensor | float,
    ref_s: torch.Tensor | float,
    *,
    scale: float = 0.75,
) -> torch.Tensor:
    """Differentiably normalize global and spatial delta components into native RAE coordinates."""
    if delta.ndim != 4 or delta.shape[1:] != y_mean.shape[1:]:
        raise ValueError(
            f"delta {tuple(delta.shape)} and y_mean {tuple(y_mean.shape)} must match [B, C, H, W] geometry"
        )
    g, s = decompose(delta.float())
    rg = torch.as_tensor(ref_g, device=delta.device, dtype=torch.float32)
    rs = torch.as_tensor(ref_s, device=delta.device, dtype=torch.float32)
    if not (torch.isfinite(rg).all() and torch.isfinite(rs).all()):
        raise ValueError("ref_g and ref_s must be finite")
    if (rg <= 0).any() or (rs <= 0).any():
        raise ValueError("ref_g and ref_s must be strictly positive")
    g = float(scale) * rg * g / rms(g)
    s = float(scale) * rs * s / rms(s)
    return y_mean.to(device=delta.device, dtype=torch.float32) + g + s


@torch.no_grad()
def compute_reference_rms(
    unique_targets: torch.Tensor,
    y_mean: torch.Tensor,
    *,
    batch_size: int = 64,
) -> tuple[float, float]:
    """Compute median per-image component RMS (ref_g, ref_s) over unique centered train_fit targets."""
    n = len(unique_targets)
    if n < 1 or batch_size < 1:
        raise ValueError("need nonempty unique_targets and positive batch_size")
    ym = y_mean.detach().float().cpu()
    if unique_targets.shape[1:] != ym.shape[1:]:
        raise ValueError("unique_targets and y_mean geometry mismatch")
    g_rms_parts: list[torch.Tensor] = []
    s_rms_parts: list[torch.Tensor] = []
    for i in range(0, n, batch_size):
        chunk = unique_targets[i : i + batch_size].float().cpu() - ym
        g, s = decompose(chunk)
        g_rms_parts.append(rms(g).reshape(-1))
        s_rms_parts.append(rms(s).reshape(-1))
    g_all = torch.cat(g_rms_parts, dim=0)
    s_all = torch.cat(s_rms_parts, dim=0)
    ref_g = float(g_all.median().item())
    ref_s = float(s_all.median().item())
    if not (ref_g > 0.0 and ref_s > 0.0 and torch.isfinite(torch.tensor([ref_g, ref_s])).all()):
        raise ValueError(f"invalid reference RMS values: ref_g={ref_g}, ref_s={ref_s}")
    return ref_g, ref_s


def centered_global_cosine_loss(
    pred_delta: torch.Tensor,
    target: torch.Tensor,
    y_mean: torch.Tensor,
) -> torch.Tensor:
    """Lg: mean centered global cosine distance 1 - cos(g_pred, g_target)."""
    gp, _ = decompose(pred_delta.float())
    gt, _ = decompose(target.float() - y_mean.to(device=target.device, dtype=torch.float32))
    cos = F.cosine_similarity(gp.flatten(1), gt.flatten(1), dim=1, eps=1e-8)
    return (1.0 - cos).mean()


def spatial_patch_cosine_loss(
    pred_delta: torch.Tensor,
    target: torch.Tensor,
    y_mean: torch.Tensor,
) -> torch.Tensor:
    """Ls: mean per-patch residual cosine loss averaged equally over 16x16 and avg-pooled 4x4 grids."""
    _, sp = decompose(pred_delta.float())
    _, st = decompose(target.float() - y_mean.to(device=target.device, dtype=torch.float32))
    ls_16 = (1.0 - F.cosine_similarity(sp, st, dim=1, eps=1e-8)).mean()
    sp_4 = F.avg_pool2d(sp, kernel_size=4, stride=4)
    st_4 = F.avg_pool2d(st, kernel_size=4, stride=4)
    ls_4 = (1.0 - F.cosine_similarity(sp_4, st_4, dim=1, eps=1e-8)).mean()
    return 0.5 * (ls_16 + ls_4)


def symmetric_global_infonce_loss(
    pred_delta: torch.Tensor,
    target: torch.Tensor,
    y_mean: torch.Tensor,
    *,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Lc: symmetric global InfoNCE with L2-normalized centered global vectors."""
    if pred_delta.shape[0] < 2:
        raise ValueError("symmetric_global_infonce_loss requires batch_size >= 2")
    gp, _ = decompose(pred_delta.float())
    gt, _ = decompose(target.float() - y_mean.to(device=target.device, dtype=torch.float32))
    p_u = F.normalize(gp.flatten(1), dim=1, eps=1e-8)
    t_u = F.normalize(gt.flatten(1), dim=1, eps=1e-8)
    logits = (p_u @ t_u.T) / float(temperature)
    labels = torch.arange(len(logits), device=logits.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def multiscale_rgb_l1_loss(
    pred_rgb_raw: torch.Tensor,
    target_rgb: torch.Tensor,
) -> torch.Tensor:
    """Li: mean RGB L1 loss across 256x256, 64x64, 16x16, and 4x4 average-pooled resolutions."""
    p = pred_rgb_raw.float()
    t = target_rgb.to(device=p.device, dtype=torch.float32)
    if p.shape != t.shape or p.ndim != 4 or p.shape[1:] != (3, 256, 256):
        raise ValueError(f"expected matching [B, 3, 256, 256] RGB tensors, got {tuple(p.shape)} vs {tuple(t.shape)}")
    l_256 = F.l1_loss(p, t)
    l_64 = F.l1_loss(F.avg_pool2d(p, kernel_size=4, stride=4), F.avg_pool2d(t, kernel_size=4, stride=4))
    l_16 = F.l1_loss(F.avg_pool2d(p, kernel_size=16, stride=16), F.avg_pool2d(t, kernel_size=16, stride=16))
    l_4 = F.l1_loss(F.avg_pool2d(p, kernel_size=64, stride=64), F.avg_pool2d(t, kernel_size=64, stride=64))
    return 0.25 * (l_256 + l_64 + l_16 + l_4)


class ReconstructionFirstReadout(SpatialTokenReadout):
    """Same bridge/parameters as SpatialTokenReadout; additional train-only scale buffers."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        shape = (1, self.out_dim, 1, 1)
        self.register_buffer("var_global", torch.ones(shape))
        self.register_buffer("var_spatial", torch.ones(shape))
        self.register_buffer("ref_g", torch.ones(()))
        self.register_buffer("ref_s", torch.ones(()))

    @torch.no_grad()
    def set_reference_rms(self, ref_g: float, ref_s: float) -> None:
        if not (ref_g > 0.0 and ref_s > 0.0) or not torch.isfinite(torch.tensor([ref_g, ref_s])).all():
            raise ValueError(f"invalid reference RMS values: ref_g={ref_g}, ref_s={ref_s}")
        self.ref_g.fill_(float(ref_g))
        self.ref_s.fill_(float(ref_s))

    def normalize_delta(self, delta: torch.Tensor, *, scale: float = 0.75) -> torch.Tensor:
        return normalize_native_delta(delta, self.y_mean, self.ref_g, self.ref_s, scale=scale)

    @torch.no_grad()
    def fit_reference(self, x_train, y_train, batch_size=32):
        """Two streaming passes; CPU/FP16 banks need never be resident on the GPU."""
        n = len(x_train)
        if n < 2 or n != len(y_train) or batch_size < 1:
            raise ValueError("need matching nontrivial training arrays and positive batch size")
        if x_train.shape[1:] != self.x_mean.shape[1:] or y_train.shape[1:] != self.y_mean.shape[1:]:
            raise ValueError("training references do not match model geometry")
        dev = self.y_mean.device
        xsum = torch.zeros_like(self.x_mean, dtype=torch.float64)
        ysum = torch.zeros_like(self.y_mean, dtype=torch.float64)
        for i in range(0, n, batch_size):
            xsum += x_train[i:i+batch_size].to(dev).sum(0, dtype=torch.float64)
            ysum += y_train[i:i+batch_size].to(dev).sum(0, dtype=torch.float64)
        self.x_mean.copy_(xsum/n)
        self.y_mean.copy_(ysum/n)
        xsum.zero_()
        vg = torch.zeros_like(self.var_global, dtype=torch.float64)
        vs = torch.zeros_like(vg)
        for i in range(0, n, batch_size):
            x = x_train[i:i+batch_size].to(dev, torch.float32) - self.x_mean
            xsum += x.square().sum(0, dtype=torch.float64)
            g, s = decompose(y_train[i:i+batch_size].to(dev, torch.float32) - self.y_mean)
            vg += g.square().sum(0, dtype=torch.float64)
            vs += s.square().mean((-2,-1), keepdim=True).sum(0, dtype=torch.float64)
        scale = (xsum/n).sqrt()
        self.x_scale.copy_(torch.where(scale > 1e-8, scale, 1.))
        for buf, sums in ((self.var_global, vg), (self.var_spatial, vs)):
            var = sums/n
            buf.copy_(var.clamp_min((var.median()*1e-4).clamp_min(1e-8)))
        if not all(torch.isfinite(t).all() for t in (self.x_mean, self.x_scale, self.y_mean,
                                                      self.var_global, self.var_spatial)):
            raise ValueError("nonfinite training statistics")

    def regression(self, pred_delta, target):
        """Separate variance-normalized regression; no pooled contrastive term or gain."""
        if pred_delta.shape != target.shape or target.shape[1:] != self.y_mean.shape[1:]:
            raise ValueError("predicted delta and true grid must match native geometry")
        g, s = decompose(pred_delta.float())
        gt, st = decompose(target.float() - self.y_mean)
        lg = ((g-gt).square()/self.var_global).mean()
        ls = ((s-st).square()/self.var_spatial).mean()
        return .25*lg + ls, lg, ls
