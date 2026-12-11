"""Reconstruction objective for the existing token readout; all outputs stay in native RAE units."""
from __future__ import annotations

import torch

from .spatial_readout import SpatialTokenReadout


def decompose(delta):
    """Return one per-image global vector and a zero-spatial-mean residual grid."""
    g = delta.mean(dim=(-2, -1), keepdim=True)
    return g, delta - g


class ReconstructionFirstReadout(SpatialTokenReadout):
    """Same bridge/parameters as SpatialTokenReadout; additional train-only scale buffers."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        shape = (1, self.out_dim, 1, 1)
        self.register_buffer("var_global", torch.ones(shape))
        self.register_buffer("var_spatial", torch.ones(shape))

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
