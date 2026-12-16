"""Reconstruction objective for the existing token readout; all outputs stay in native RAE units."""
from __future__ import annotations

import torch
import torch.nn as nn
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
    """Lc_global: symmetric global InfoNCE with L2-normalized centered global vectors."""
    if pred_delta.shape[0] < 2:
        raise ValueError("symmetric_global_infonce_loss requires batch_size >= 2")
    gp, _ = decompose(pred_delta.float())
    gt, _ = decompose(target.float() - y_mean.to(device=target.device, dtype=torch.float32))
    p_u = F.normalize(gp.flatten(1), dim=1, eps=1e-8)
    t_u = F.normalize(gt.flatten(1), dim=1, eps=1e-8)
    logits = (p_u @ t_u.T) / float(temperature)
    labels = torch.arange(len(logits), device=logits.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def symmetric_spatial_4x4_infonce_loss(
    pred_delta: torch.Tensor,
    target: torch.Tensor,
    y_mean: torch.Tensor,
    *,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Lc_spatial: symmetric InfoNCE on L2-normalized flattened 4x4 pooled spatial residual grids."""
    if pred_delta.shape[0] < 2:
        raise ValueError("symmetric_spatial_4x4_infonce_loss requires batch_size >= 2")
    _, sp = decompose(pred_delta.float())
    _, st = decompose(target.float() - y_mean.to(device=target.device, dtype=torch.float32))
    sp_4 = F.avg_pool2d(sp, kernel_size=4, stride=4).flatten(1)
    st_4 = F.avg_pool2d(st, kernel_size=4, stride=4).flatten(1)
    p_u = F.normalize(sp_4, dim=1, eps=1e-8)
    t_u = F.normalize(st_4, dim=1, eps=1e-8)
    logits = (p_u @ t_u.T) / float(temperature)
    labels = torch.arange(len(logits), device=logits.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def project_native_targets_onto_basis(
    targets: torch.Tensor,
    y_mean: torch.Tensor,
    pca_basis: torch.Tensor,
) -> torch.Tensor:
    """Project centered native targets `[B, C, H, W]` onto orthonormal channel basis `Q[C, k]`."""
    ym = y_mean.to(device=targets.device, dtype=torch.float32)
    q = pca_basis.to(device=targets.device, dtype=torch.float32)
    if targets.ndim != 4 or targets.shape[1:] != ym.shape[1:]:
        raise ValueError(
            f"targets {tuple(targets.shape)} and y_mean {tuple(ym.shape)} must match [B, C, H, W]"
        )
    if q.ndim != 2 or q.shape[0] != targets.shape[1]:
        raise ValueError(f"pca_basis {tuple(q.shape)} incompatible with channels {targets.shape[1]}")
    delta = targets.float() - ym
    coeffs = torch.einsum("bchw,ck->bkhw", delta, q)
    delta_proj = torch.einsum("bkhw,ck->bchw", coeffs, q)
    return ym + delta_proj


def normalize_global_only_delta(
    delta: torch.Tensor,
    y_mean: torch.Tensor,
    ref_g: torch.Tensor | float,
    *,
    scale: float = 0.75,
) -> torch.Tensor:
    """Normalize only the global component (zero spatial residual) for the global-only control."""
    if delta.ndim != 4 or delta.shape[1:] != y_mean.shape[1:]:
        raise ValueError(
            f"delta {tuple(delta.shape)} and y_mean {tuple(y_mean.shape)} must match [B, C, H, W] geometry"
        )
    g, _ = decompose(delta.float())
    rg = torch.as_tensor(ref_g, device=delta.device, dtype=torch.float32)
    if not torch.isfinite(rg).all() or (rg <= 0).any():
        raise ValueError("ref_g must be finite and strictly positive")
    g_norm = float(scale) * rg * g / rms(g)
    return y_mean.to(device=delta.device, dtype=torch.float32) + g_norm


def normalize_spatial_only_delta(
    delta: torch.Tensor,
    y_mean: torch.Tensor,
    ref_s: torch.Tensor | float,
    *,
    scale: float = 0.75,
) -> torch.Tensor:
    """Normalize only the spatial residual (zero global component) for the spatial-only control."""
    if delta.ndim != 4 or delta.shape[1:] != y_mean.shape[1:]:
        raise ValueError(
            f"delta {tuple(delta.shape)} and y_mean {tuple(y_mean.shape)} must match [B, C, H, W] geometry"
        )
    _, s = decompose(delta.float())
    rs = torch.as_tensor(ref_s, device=delta.device, dtype=torch.float32)
    if not torch.isfinite(rs).all() or (rs <= 0).any():
        raise ValueError("ref_s must be finite and strictly positive")
    s_norm = float(scale) * rs * s / rms(s)
    return y_mean.to(device=delta.device, dtype=torch.float32) + s_norm


def component_amplitude_loss(
    pred_component: torch.Tensor,
    target_component: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Smooth-L1 loss on per-image log-RMS amplitude for global or spatial components."""
    p_rms = pred_component.float().square().mean(dim=(-3, -2, -1)).clamp_min(1e-12).sqrt()
    t_rms = target_component.float().square().mean(dim=(-3, -2, -1)).clamp_min(1e-12).sqrt()
    return F.smooth_l1_loss(torch.log(p_rms + float(eps)), torch.log(t_rms + float(eps)))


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


class PCABasisOutProj(nn.Module):
    """Trainable `Linear(d_model, basis_dim)` followed by fixed orthonormal PCA basis `Q[out_dim, basis_dim]`."""

    def __init__(self, in_features: int, out_features: int, basis_dim: int = 256) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.basis_dim = int(basis_dim)
        self.coeff_proj = nn.Linear(self.in_features, self.basis_dim)
        # Fixed non-trainable orthonormal PCA matrix Q[out_dim, basis_dim] stored as checkpoint buffer
        self.register_buffer("pca_basis", torch.zeros(self.out_features, self.basis_dim))

    @torch.no_grad()
    def set_basis(self, q_basis: torch.Tensor, *, max_gram_tol: float = 1e-4) -> float:
        q = q_basis.detach().to(device=self.pca_basis.device, dtype=torch.float32).contiguous()
        if tuple(q.shape) != (self.out_features, self.basis_dim):
            raise ValueError(
                f"Expected PCA basis [{self.out_features}, {self.basis_dim}], got {tuple(q.shape)}"
            )
        if not torch.isfinite(q).all():
            raise ValueError("Nonfinite entries in PCA basis matrix Q")
        gram = q.double().T @ q.double()
        eye = torch.eye(self.basis_dim, dtype=torch.float64, device=q.device)
        max_err = float((gram - eye).abs().max().item())
        if max_err > float(max_gram_tol):
            raise ValueError(f"PCA basis Q is not orthonormal: max|Q^T Q - I| = {max_err:.3e} > {max_gram_tol:.3e}")
        self.pca_basis.copy_(q)
        return max_err

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        coeffs = self.coeff_proj(x)
        return torch.matmul(coeffs, self.pca_basis.T)


class PCABasisReconstructionReadout(ReconstructionFirstReadout):
    """Stage 6.6 PCA-basis-constrained readout: Linear(256, 256) + fixed orthonormal Q[1024, 256].

    Restores native [B, 1024, 16, 16] delta via `Q @ coefficients`, then applies existing
    `normalize_native_delta` and train-only `y_mean`.
    """

    def __init__(self, *, pca_basis_dim: int = 256, **kwargs) -> None:
        super().__init__(**kwargs)
        self.pca_basis_dim = int(pca_basis_dim)
        self.out_proj = PCABasisOutProj(self.d_model, self.out_dim, self.pca_basis_dim)

    @classmethod
    @torch.no_grad()
    def from_readout_and_pca_basis(
        cls,
        src_model: ReconstructionFirstReadout,
        pca_basis: torch.Tensor,
        *,
        model_kwargs: dict | None = None,
        max_gram_tol: float = 1e-4,
    ) -> "PCABasisReconstructionReadout":
        """Initialize from an existing `ReconstructionFirstReadout` via exact projection:
            W_new = Q.T @ W_old,  b_new = Q.T @ b_old
        """
        if not isinstance(src_model.out_proj, nn.Linear):
            raise ValueError("Source readout must have an nn.Linear out_proj")
        q = pca_basis.detach().cpu().contiguous()
        if q.ndim != 2 or q.shape[0] != src_model.out_dim:
            raise ValueError(
                f"Expected pca_basis [{src_model.out_dim}, k], got {tuple(q.shape)}"
            )
        basis_dim = int(q.shape[1])
        kwargs = dict(model_kwargs) if model_kwargs is not None else {
            "n_channels": src_model.n_channels,
            "n_times": src_model.n_times,
            "in_dim": src_model.in_dim,
            "out_dim": src_model.out_dim,
            "grid_size": src_model.grid_size,
            "d_model": src_model.d_model,
            "n_heads": src_model.blocks[0].cross_attn.num_heads,
            "n_layers": len(src_model.blocks),
            "dropout": float(src_model.in_drop.p),
            "input_noise_std": float(src_model.input_noise_std),
        }
        dev = src_model.y_mean.device
        dst = cls(pca_basis_dim=basis_dim, **kwargs).to(dev)
        dst.out_proj.set_basis(q, max_gram_tol=max_gram_tol)

        # Copy all shared parameters & buffers except out_proj.{weight,bias}
        src_sd = src_model.state_dict()
        dst_sd = dst.state_dict()
        for key, val in src_sd.items():
            if key in ("out_proj.weight", "out_proj.bias"):
                continue
            if key not in dst_sd:
                raise KeyError(f"Unexpected source state key {key!r} during PCA basis conversion")
            dst_sd[key].copy_(val.to(device=dev))

        # Exact FP64 projection initialization: W_new = Q^T W_old, b_new = Q^T b_old
        q64 = q.to(device=dev, dtype=torch.float64)
        w_old64 = src_model.out_proj.weight.detach().to(device=dev, dtype=torch.float64)
        b_old64 = src_model.out_proj.bias.detach().to(device=dev, dtype=torch.float64)
        w_new = (q64.T @ w_old64).to(dtype=torch.float32)
        b_new = (q64.T @ b_old64).to(dtype=torch.float32)
        dst.out_proj.coeff_proj.weight.copy_(w_new)
        dst.out_proj.coeff_proj.bias.copy_(b_new)
        return dst

    def predict_pca_coeffs(self, tokens: torch.Tensor) -> torch.Tensor:
        """Predict compact PCA coefficients `[B, K, H, W]` without materializing native `[B, 1024, H, W]`."""
        b = len(tokens)
        feats = self.predict_patch_features(tokens)
        coeffs = self.out_proj.coeff_proj(feats)
        return coeffs.transpose(1, 2).reshape(b, self.pca_basis_dim, self.grid_size, self.grid_size)

    def expand_pca_coeffs_to_delta(self, coeffs: torch.Tensor) -> torch.Tensor:
        """Expand `[B, K, H, W]` PCA coefficients to native `[B, out_dim, H, W]` centered delta."""
        if coeffs.ndim != 4 or int(coeffs.shape[1]) != self.pca_basis_dim:
            raise ValueError(
                f"Expected coeffs [B, {self.pca_basis_dim}, H, W], got {tuple(coeffs.shape)}"
            )
        q = self.out_proj.pca_basis.to(device=coeffs.device, dtype=coeffs.dtype)
        return torch.einsum("bkhw,ck->bchw", coeffs, q)

    @torch.no_grad()
    def expand_pca_basis(
        self,
        new_pca_basis: torch.Tensor,
        *,
        max_gram_tol: float = 1e-4,
        prefix_tol: float = 1e-6,
    ) -> float:
        """Zero-initialized compatible expansion from `K_old` (e.g. 256) to `K_new` (e.g. 512).

        Preserves the exact first `K_old` columns of `pca_basis` and copies existing
        `coeff_proj` weights/bias into `[:K_old]`, leaving `[K_old:]` strictly zero so
        pre-step predictions are bit-equivalent to the source checkpoint.
        """
        old_q = self.out_proj.pca_basis.detach().cpu()
        old_k = int(self.pca_basis_dim)
        q = new_pca_basis.detach().cpu().float().contiguous()
        if q.ndim != 2 or int(q.shape[0]) != int(self.out_dim) or int(q.shape[1]) < old_k:
            raise ValueError(
                f"Expected new_pca_basis [{self.out_dim}, K>={old_k}], got {tuple(q.shape)}"
            )
        prefix_err = float((q[:, :old_k] - old_q).abs().max().item())
        if prefix_err > float(prefix_tol):
            raise ValueError(
                f"New PCA basis prefix [:{old_k}] does not match existing basis (max_err={prefix_err:.3e})"
            )
        new_k = int(q.shape[1])
        dev = self.out_proj.pca_basis.device
        old_linear = self.out_proj.coeff_proj
        new_out = PCABasisOutProj(self.d_model, self.out_dim, new_k).to(dev)
        max_gram = new_out.set_basis(q, max_gram_tol=max_gram_tol)
        new_out.coeff_proj.weight.zero_()
        new_out.coeff_proj.bias.zero_()
        new_out.coeff_proj.weight[:old_k].copy_(old_linear.weight.detach())
        new_out.coeff_proj.bias[:old_k].copy_(old_linear.bias.detach())
        self.pca_basis_dim = new_k
        self.out_proj = new_out
        return max_gram
