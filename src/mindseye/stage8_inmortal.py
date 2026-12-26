"""Stage 8.0 INMORTAL — persistent three-level conditional diffusion over UBM tokens, DINO tokens and the image latent.

    U_t = D_U(f_UBM(E_t), U_{t-1}, P(D_{t-1}))        [63, 768]
    D_t = D_D(f_DINO(U_t), D_{t-1})                   [16, 768]: global token + 15 spatial DCT coefficients
    I_t = D_I(compose(D_t), I_{t-1})                  [768, 16, 16], frozen DiT, no gradient

The image is rendered from the DINO state and never influences decoding: it holds no new sensory evidence. Up to Stage 8.1b
`P(I_{t-1})` was a third operand of D_D: `image_input` keeps its weights so that those checkpoints load, `image_feedback` uses them.

The two learned levels are flows from the gated estimate plus a little noise (s = 1) to the clean target (s = 0).
Training and inference start from the same distribution, and a zero output layer returns the gated estimate itself,
so an untrained level is the identity. States are standardized: zero mean and unit variance over training targets.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from mindseye.stage7_05_dit import RAE_BASE_NULL_CLASS, build_partial_refinement_t_grid, icplan_forward_noise
from mindseye.stage7_10_spatial import dct15_to_spatial, spatial_to_dct15
from mindseye.stage7_1_unified_base import reconstruct_native_base_latent

DIM = 768
N_ELECTRODES = 63
N_DINO = 16
N_L06 = 17  # DINO layer 6: global token + 4x4 grid
N_PATCHES = 10


@dataclass(frozen=True)
class InmortalConfig:
    sequence_length: int = 8
    ubm_steps: int = 2
    dino_steps: int = 4
    image_steps: int = 4
    image_strength: float = 0.20
    source_noise: tuple[float, float] = (0.1, 0.3)  # UBM, DINO; relative to the target standard deviation
    ubm_gate: tuple[float, float, float] = (0.85, 0.10, 0.05)
    dino_gate: tuple[float, float, float] = (0.75, 0.15, 0.10)
    image_persistence: float = 0.20
    history_reset: float = 0.15
    higher_dropout: float = 0.20
    self_dropout: float = 0.10
    batch_sequences: int = 8
    accumulation: int = 4
    clip: float = 1.0
    warmup_epochs: int = 2  # LoRA frozen
    online_epochs: int = 1  # LoRA trainable; with `image_feedback` also the image level inside the loop
    warmup_fraction: float = 0.05  # of each phase
    lr_floor: float = 0.10  # of the peak, at the end of each phase
    image_input: bool = False  # legacy: the DINO level has weights for the previous image (all checkpoints up to Stage 8.1c)
    image_feedback: bool = False  # legacy: the generated image conditions the next DINO state, so training has to run the DiT
    dino_loss: str = "velocity"  # or "denoising": the same error without the weight 1 / s^2
    l06_conditioning: str | None = None  # predicted layer 6 tokens in the DINO denoiser: "residual" adds its own weighted term
    # and leaves the denoiser alone; "context" (legacy, Stage 8.1c) adds context tokens and scales the whole residual by alpha
    l06_gain: float = 0.1  # initial strength of that term, or alpha
    l06_gradient: tuple[float, ...] = (0.0,)  # share of the layer 12 gradient that reaches layer 6, per epoch; the last value stays
    loss_weights: Mapping[str, float] = field(default_factory=lambda: {
        "dino_velocity": 1.0, "dino_cosine": 0.5, "dino_retrieval": 0.25,
        "ubm_velocity": 0.25, "ubm_repeat": 0.025, "clip": 0.15, "l06_mse": 0.10,
    })
    learning_rates: Mapping[str, float] = field(default_factory=lambda: {
        "lora": 1e-5, "pool": 1e-5, "dino_global": 3e-5, "dino_spatial": 5e-5, "clip": 3e-5, "l06_global": 3e-5, "l06_spatial": 3e-5,
        "ubm_diffusion": 1e-4, "dino_diffusion": 2e-4, "feedback": 1e-4, "l06_conditioning": 1e-4,
    })

    def __post_init__(self) -> None:
        if self.image_feedback and not self.image_input:
            raise ValueError("image feedback needs the weights of `image_input`")
        if self.l06_conditioning not in (None, "residual", "context"):
            raise ValueError(f"unknown layer 6 conditioning {self.l06_conditioning!r}")


@dataclass(frozen=True)
class Mode:
    """Which history an update may use; all modes share all weights. Image feedback is a property of the configuration."""

    ubm_self: bool = True
    dino_self: bool = True
    dino_to_ubm: bool = True

    def masks(self, n: int, device: torch.device) -> dict[str, torch.Tensor]:
        return {f.name: torch.full((n,), getattr(self, f.name), device=device) for f in fields(self)}


MODES = {"stateless": Mode(False, False, False), "recurrent": Mode(True, True, False), "inmortal": Mode()}


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.q, self.kv, self.out = nn.Linear(dim, dim), nn.Linear(dim, 2 * dim), nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        split = lambda t: t.unflatten(-1, (self.heads, -1)).transpose(1, 2)  # noqa: E731
        k, v = self.kv(context).chunk(2, -1)
        return self.out(F.scaled_dot_product_attention(split(self.q(x)), split(k), split(v)).transpose(1, 2).flatten(2))


class Block(nn.Module):
    """Self-attention, cross-attention to the conditioning tokens, MLP; each modulated by the noise level."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.norms = nn.ModuleList(nn.LayerNorm(dim, elementwise_affine=False) for _ in range(3))
        self.context_norm = nn.LayerNorm(dim)
        self.self_attn, self.cross_attn = Attention(dim, heads), Attention(dim, heads)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.modulation = nn.Linear(dim, 6 * dim)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, x: torch.Tensor, context: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
        shift = self.modulation(level)[:, None].chunk(6, -1)
        h = self.norms[0](x) * (1 + shift[0]) + shift[1]
        x = x + self.self_attn(h, h)
        x = x + self.cross_attn(self.norms[1](x) * (1 + shift[2]) + shift[3], self.context_norm(context))
        return x + self.mlp(self.norms[2](x) * (1 + shift[4]) + shift[5])


class FlowDenoiser(nn.Module):
    """Predicts the clean tokens as `start + residual(x_s, s, conditions)`; the residual starts at zero."""

    def __init__(self, tokens: int, dim: int, depth: int, heads: int, n_inputs: int, contexts: Sequence[int]) -> None:
        super().__init__()
        self.dim = dim
        self.inputs = nn.ModuleList(nn.Linear(DIM, dim) for _ in range(n_inputs))
        self.contexts = nn.ModuleList(nn.Linear(DIM, dim) for _ in contexts)
        self.position = nn.Parameter(torch.randn(tokens, dim) * 0.02)
        self.context_position = nn.ParameterList(nn.Parameter(torch.randn(n, dim) * 0.02) for n in contexts)
        self.level = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim), nn.SiLU())
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(depth))
        self.norm, self.out = nn.LayerNorm(dim), nn.Linear(dim, DIM)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(
        self, x: torch.Tensor, s: torch.Tensor, start: torch.Tensor, inputs: Sequence[torch.Tensor],
        contexts: Sequence[torch.Tensor], extra: torch.Tensor | float = 0.0, *, condition: Sequence[torch.Tensor] = (),
        gain: torch.Tensor | float = 1.0, residual: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """`residual` maps the last hidden state to another additive term. Legacy: `condition` holds more context tokens, already
        of width `dim`, and `gain` scales the residual."""
        h = self.position + extra + sum(f(v) for f, v in zip(self.inputs, (x, start, *inputs), strict=True))
        c = torch.cat([f(v) + p for f, v, p in zip(self.contexts, contexts, self.context_position, strict=True)] + list(condition), 1)
        w = torch.exp(-math.log(1e4) * torch.arange(self.dim // 2, device=x.device) / (self.dim // 2)) * 1000 * s[:, None]
        level = self.level(torch.cat([w.cos(), w.sin()], -1))
        for block in self.blocks:
            h = block(h, c, level)
        clean = start + gain * self.out(self.norm(h)).float()
        return clean if residual is None else clean + residual(h)


class L06Condition(nn.Module):
    """Legacy (Stage 8.1c): predicted layer 6 tokens as context of the DINO denoiser, and the bounded weight alpha of its residual."""

    def __init__(self, dim: int, gain: float) -> None:
        super().__init__()
        self.project, self.position = nn.Linear(DIM, dim), nn.Parameter(torch.randn(N_L06, dim) * 0.02)
        self.logit = nn.Parameter(torch.tensor(gain).logit())

    @property
    def gain(self) -> torch.Tensor:
        return self.logit.sigmoid()

    def forward(self, l06: torch.Tensor) -> torch.Tensor:
        return self.project(l06) + self.position


class L06Residual(L06Condition):
    """What the predicted layer 6 tokens add to the clean DINO tokens, with its own bounded strength. Zero at the start."""

    def __init__(self, dim: int, gain: float, heads: int = 8) -> None:
        super().__init__(dim, gain)
        self.query_norm, self.context_norm, self.attention = nn.LayerNorm(dim), nn.LayerNorm(dim), Attention(dim, heads)
        self.out = nn.Linear(dim, DIM)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def residual(self, hidden: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        return self.gain * self.out(self.attention(self.query_norm(hidden), self.context_norm(context))).float()


L06_CONDITIONING = {"residual": L06Residual, "context": L06Condition}


class RawPatches(nn.Module):
    """Ten 50 ms patches per electrode, kept in temporal order, added to the electrode's denoiser token."""

    def __init__(self, dim: int, width: int = 32) -> None:
        super().__init__()
        self.patch = nn.Linear(100 // N_PATCHES, width)
        self.time = nn.Parameter(torch.randn(N_PATCHES, width) * 0.02)
        self.mix = nn.Sequential(nn.GELU(), nn.Flatten(2), nn.Linear(N_PATCHES * width, dim))

    def forward(self, eeg: torch.Tensor) -> torch.Tensor:
        return self.mix(self.patch(eeg.unflatten(-1, (N_PATCHES, -1))) + self.time)


class Feedback(nn.Module):
    """Small residual map between levels: mixes tokens, then features."""

    def __init__(self, tokens_in: int, tokens_out: int, std: float = 1e-2) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(DIM, elementwise_affine=False)
        self.tokens, self.features = nn.Linear(tokens_in, tokens_out, bias=False), nn.Linear(DIM, DIM)
        nn.init.normal_(self.features.weight, std=std / math.sqrt(DIM))
        nn.init.zeros_(self.features.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(self.tokens(self.norm(x).transpose(1, 2)).transpose(1, 2))


class Residual(nn.Module):
    """`x + W x` with `W = 0` at the start: the common space in which a gate mixes its operands."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(DIM, DIM)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.linear(x)


def _rms(x: torch.Tensor) -> torch.Tensor:
    return x.pow(2).mean(-1).add(1e-8).sqrt()


class Gate(nn.Module):
    """Softmax weights of evidence, own history and higher-level feedback for every token.

    Missing operands get weight zero. Features: disagreement with both histories, norms, change of the evidence.
    """

    N_FEATURES = 6

    def __init__(self, initial: Sequence[float]) -> None:
        super().__init__()
        self.evidence, self.own = Residual(), Residual()
        self.linear = nn.Linear(self.N_FEATURES, 3)
        nn.init.zeros_(self.linear.weight)
        with torch.no_grad():
            self.linear.bias.copy_(torch.tensor(initial).log())

    def forward(
        self, e: torch.Tensor, own: torch.Tensor, higher: torch.Tensor, previous_e: torch.Tensor,
        has_own: torch.Tensor, has_higher: torch.Tensor, has_previous: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        o, h, p = (m[:, None].float() for m in (has_own, has_higher, has_previous))
        q = torch.stack([
            o * (1 - F.cosine_similarity(e, own, -1)), h * (1 - F.cosine_similarity(e, higher, -1)), _rms(e), o * _rms(own),
            p * (1 - F.cosine_similarity(e, previous_e, -1)), p * _rms(e - previous_e),
        ], -1)
        allowed = torch.stack([torch.ones_like(has_own), has_own, has_higher], -1)[:, None]
        g = self.linear(q).float().masked_fill(~allowed, -torch.inf).softmax(-1)
        return g[..., :1] * self.evidence(e) + g[..., 1:2] * self.own(own) + g[..., 2:] * higher, g


# ---------------------------------------------------------------------------
# Image level
# ---------------------------------------------------------------------------


class ImageLevel:
    """Frozen DiT-DH-XL and Base RAE. The recurrent state is the refined latent before decoding."""

    def __init__(self, dit: nn.Module, rae: Any, position_mean: torch.Tensor, cfg: InmortalConfig, batch: int = 64) -> None:
        device = next(dit.parameters()).device
        self.dit, self.rae, self.batch = dit, rae, batch
        self.position_mean = position_mean.to(device)
        self.grid = build_partial_refinement_t_grid(
            cfg.image_strength, num_full_steps=round(cfg.image_steps / cfg.image_strength), device=device)
        if len(self.grid) != cfg.image_steps + 1:
            raise ValueError(f"{cfg.image_steps} steps expected, the schedule has {len(self.grid) - 1}")

    def compose(self, global_native: torch.Tensor, dct_native: torch.Tensor) -> torch.Tensor:
        return reconstruct_native_base_latent(global_native, dct15_to_spatial(dct_native), self.position_mean)

    @torch.no_grad()
    def refine(self, z: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        """Same Euler integration as `refine_latent_with_rae_dit`, on the GPU and with caller-owned noise."""
        out = []
        for i in range(0, len(z), self.batch):
            x = icplan_forward_noise(z[i : i + self.batch].float(), float(self.grid[0]), eps[i : i + self.batch])
            label = torch.full((len(x),), RAE_BASE_NULL_CLASS, device=x.device)
            for t, following in zip(self.grid[:-1], self.grid[1:]):
                with torch.autocast(x.device.type, dtype=torch.bfloat16):
                    v = self.dit(x, t.expand(len(x)), label)
                x = x + (following - t) * v.float()
            out.append(x)
        return torch.cat(out)

    @torch.no_grad()
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return self.rae.decode_raw(latent).float().clamp(0, 1)


def image_tokens(latent: torch.Tensor, position_mean: torch.Tensor) -> torch.Tensor:
    """Image latent -> the 16 DINO tokens: position-corrected mean and 15 DCT coefficients of the 4x4 grid."""
    x = latent - position_mean.T.reshape(1, DIM, 16, 16)
    grid = F.avg_pool2d(x, 4).flatten(2).transpose(1, 2)
    return torch.cat([x.mean((2, 3))[:, None], spatial_to_dct15(grid - grid.mean(1, keepdim=True))], 1)


# ---------------------------------------------------------------------------
# State and model
# ---------------------------------------------------------------------------


@dataclass
class State:
    """Everything carried between updates. `valid` is false until a sequence has produced its first update."""

    valid: torch.Tensor  # [B]
    ubm: torch.Tensor
    dino: torch.Tensor
    image: torch.Tensor  # refined latent [B, 768, 16, 16], or [B, 0] when the image level is not run
    image_tokens: torch.Tensor
    ubm_evidence: torch.Tensor
    dino_evidence: torch.Tensor

    @classmethod
    def empty(cls, n: int, device: torch.device, image: bool = True) -> "State":
        z = lambda *s: torch.zeros((n, *s), device=device)  # noqa: E731
        return cls(torch.zeros(n, dtype=torch.bool, device=device), z(N_ELECTRODES, DIM), z(N_DINO, DIM),
                   z(DIM, 16, 16) if image else z(0), z(N_DINO, DIM), z(N_ELECTRODES, DIM), z(N_DINO, DIM))

    def reset(self, mask: torch.Tensor) -> "State":
        """Forget selected sequences completely: values and validity. A NaN is forgotten too, which a product with zero would keep."""
        clear = lambda v: v.masked_fill(mask.view(-1, *[1] * (v.ndim - 1)), 0.0)  # noqa: E731
        return State(self.valid & ~mask, *(clear(getattr(self, f.name)) for f in fields(self)[1:]))

    def select(self, index: torch.Tensor) -> "State":
        return State(*(getattr(self, f.name)[index] for f in fields(self)))


@dataclass
class Update:
    """One update of the hierarchy. `*_flow` are the inputs needed to evaluate the velocity losses."""

    state: State
    pooled: torch.Tensor
    l06: torch.Tensor  # predicted layer 6 tokens [B, 17, 768], standardized
    ubm_flow: tuple[Any, ...]
    dino_flow: tuple[Any, ...]
    ubm_gate: torch.Tensor
    dino_gate: torch.Tensor
    persistence: torch.Tensor


def integrate(denoise: Any, start: torch.Tensor, noise: torch.Tensor, steps: int) -> torch.Tensor:
    """Euler steps of `dx/ds = (x - clean(x, s)) / s` from `start + noise` at s = 1 to s = 0."""
    x = start + noise
    grid = torch.linspace(1, 0, steps + 1, device=start.device)
    for s, following in zip(grid[:-1], grid[1:]):
        x = x + (following - s) * (x - denoise(x, s.expand(len(x)))) / s
    return x


def velocity_loss(denoise: Any, start: torch.Tensor, target: torch.Tensor, noise: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Per-token squared velocity error `[B, N]`; the source is the gated start plus noise, as at inference."""
    s_ = s[:, None, None]
    source = start.detach() + noise
    x = (1 - s_) * target + s_ * source
    return (((x - denoise(x, s)) / s_ - (source - target)) ** 2).mean(-1)


def denoising_loss(denoise: Any, start: torch.Tensor, target: torch.Tensor, noise: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Per-token squared error of the clean prediction: every noise level counts the same (`velocity_loss` times s^2)."""
    s_ = s[:, None, None]
    source = start.detach() + noise
    x = (1 - s_) * target + s_ * source
    prediction = denoise(x, s)
    return (prediction.float() - target.float()).square().mean(dim=-1)


DINO_LOSSES = {"velocity": velocity_loss, "denoising": denoising_loss}


class Inmortal(nn.Module):
    """The recurrent part. `head` is the pretrained readout (attentive pool, DINO global, CLIP and L06 heads)."""

    def __init__(self, cfg: InmortalConfig, head: nn.Module, spatial: nn.Linear, stats: Mapping[str, torch.Tensor]) -> None:
        super().__init__()
        self.cfg, self.head, self.spatial = cfg, head, spatial
        self.raw = RawPatches(256)
        self.ubm_denoiser = FlowDenoiser(N_ELECTRODES, 256, 2, 8, 3, (N_DINO,))
        self.dino_denoiser = FlowDenoiser(N_DINO, 384, 4, 8, 3, (N_ELECTRODES, N_DINO) if cfg.image_input else (N_ELECTRODES,))
        self.dino_to_ubm, self.image_to_dino = Feedback(N_DINO, N_ELECTRODES), Feedback(N_DINO, N_DINO) if cfg.image_input else None
        self.ubm_gate, self.dino_gate = Gate(cfg.ubm_gate), Gate(cfg.dino_gate)
        for k in ("ubm_mean", "ubm_scale", "dino_mean", "dino_scale"):
            self.register_buffer(k, stats[k].float().clone())
        self.register_buffer("evidence_mean", torch.zeros(N_DINO, DIM))  # typical DINO evidence, for persistence
        self.register_buffer("amplitude", torch.ones(2))  # global and spatial gain before the image level
        self.l06_condition = L06_CONDITIONING[cfg.l06_conditioning](self.dino_denoiser.dim, cfg.l06_gain) if cfg.l06_conditioning else None  # last: all other weights start alike
        self.start_epoch(0)

    def start_epoch(self, epoch: int) -> None:
        self.l06_gradient = self.cfg.l06_gradient[min(epoch, len(self.cfg.l06_gradient) - 1)]

    def parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        h = self.head
        groups = {
            "pool": list(h.pool.parameters()), "dino_global": list(h.reg_proj.parameters()),
            "dino_spatial": list(self.spatial.parameters()),
            "clip": list(h.clip_vith_proj.parameters()), "l06_global": list(h.l06_global_proj.parameters()), "l06_spatial": list(h.l06_spatial.parameters()),
            "ubm_diffusion": [*self.raw.parameters(), *self.ubm_denoiser.parameters()],
            "dino_diffusion": list(self.dino_denoiser.parameters()),
            "feedback": [p for m in (self.dino_to_ubm, self.image_to_dino, self.ubm_gate, self.dino_gate) if m is not None for p in m.parameters()],
        }
        return groups | ({"l06_conditioning": list(self.l06_condition.parameters())} if self.l06_condition else {})

    def dino_native(self, dino: torch.Tensor) -> torch.Tensor:
        return dino * self.dino_scale + self.dino_mean

    def readout(self, pooled: torch.Tensor, head: nn.Module | None = None, spatial: nn.Module | None = None) -> torch.Tensor:
        """Standardized DINO tokens of the feed-forward heads (by default the trained ones): the evidence of the DINO level."""
        head, spatial = head or self.head, spatial or self.spatial
        spatial = (spatial(pooled).float().unflatten(-1, (N_DINO - 1, DIM)) - self.dino_mean[1:]) / self.dino_scale[1:]
        return torch.cat([head.reg_proj(pooled).float()[:, None], spatial], 1)

    def layer6(self, pooled: torch.Tensor, tokens: torch.Tensor, head: nn.Module | None = None) -> torch.Tensor:
        """Standardized layer 6 tokens predicted from the EEG state (`tokens` in native units)."""
        head = head or self.head
        return torch.cat([head.l06_global_proj(pooled).float()[:, None], head.l06_spatial(tokens).float()], 1)

    def step(
        self, ubm_tokens: torch.Tensor, eeg: torch.Tensor, state: State, *, use: Mapping[str, torch.Tensor], image: ImageLevel | None,
        noise: Mapping[str, torch.Tensor],
    ) -> Update:
        """`use` holds the switches of `Mode` per sequence; `noise` holds unit Gaussians `ubm`, `dino` and `image`.

        Without `image` nothing is rendered. Image feedback needs `image` and `cfg.image_feedback`; otherwise it is absent,
        not a zero operand of the gate, and rendering cannot change the UBM and DINO states.
        """
        cfg = self.cfg
        own_ubm, own_dino, has_dino = (state.valid & use[k] for k in ("ubm_self", "dino_self", "dino_to_ubm"))
        has_image = has_dino if image is not None and cfg.image_feedback else torch.zeros_like(has_dino)
        up = has_dino[:, None, None]
        zero = torch.zeros((), device=eeg.device)

        e_u = (ubm_tokens.float() - self.ubm_mean) / self.ubm_scale
        own_u, dino_prev = torch.where(own_ubm[:, None, None], state.ubm, zero), torch.where(up, state.dino, zero)
        start_u, g_u = self.ubm_gate(e_u, own_u, self.dino_to_ubm(dino_prev) * up, state.ubm_evidence, own_ubm, has_dino, own_ubm)
        raw = self.raw(eeg)
        flow_u = lambda x, s: self.ubm_denoiser(x, s, start_u, (own_u,), (dino_prev,), raw)  # noqa: E731
        u = integrate(flow_u, start_u, cfg.source_noise[0] * noise["ubm"], cfg.ubm_steps)

        tokens = u * self.ubm_scale + self.ubm_mean
        pooled = self.head.pool(tokens).float()
        e_d, l06 = self.readout(pooled), self.layer6(pooled, tokens)
        own_d = torch.where(own_dino[:, None, None], state.dino, zero)
        contexts, image_prev = (u,), torch.zeros_like(e_d)
        if cfg.image_input:
            seen = has_image[:, None, None]
            contexts = (u, torch.where(seen, state.image_tokens, zero))
            image_prev = self.image_to_dino(contexts[1]) * seen
        start_d, g_d = self.dino_gate(e_d, own_d, image_prev, state.dino_evidence, own_dino, has_image, own_dino)
        extra: dict[str, Any] = {}
        if self.l06_condition:  # only the prediction conditions the denoiser, never the target
            fixed = l06.detach()
            context = self.l06_condition(fixed + self.l06_gradient * (l06 - fixed) if self.l06_gradient else fixed)
            if cfg.l06_conditioning == "residual":
                extra = {"residual": lambda h: self.l06_condition.residual(h, context)}
            else:
                extra = {"condition": (context,), "gain": self.l06_condition.gain}
        flow_d = lambda x, s: self.dino_denoiser(x, s, start_d, (own_d,), contexts, **extra)  # noqa: E731
        d = integrate(flow_d, start_d, cfg.source_noise[1] * noise["dino"], cfg.dino_steps)

        with torch.no_grad():
            # Similar evidence keeps the previous image, a large change releases it. No gradient reaches this level,
            # so the rule is fixed: 0.2 for unrelated evidence, up to 0.4 for identical, down to 0 for opposite.
            similar = F.cosine_similarity((e_d - self.evidence_mean).flatten(1), (state.dino_evidence - self.evidence_mean).flatten(1))
            persistence = (cfg.image_persistence * (1 + similar)).clamp(0, 1) * own_dino
            latent, img_tokens = state.image, state.image_tokens
            if image is not None:
                native = self.dino_native(d.detach())
                z = image.compose(self.amplitude[0] * native[:, 0], self.amplitude[1] * native[:, 1:])
                p = persistence[:, None, None, None]
                latent = image.refine((1 - p) * z + p * state.image, noise["image"])
                if cfg.image_feedback:
                    img_tokens = (image_tokens(latent, image.position_mean) - self.dino_mean) / self.dino_scale
        new = State(torch.ones_like(state.valid), u, d, latent, img_tokens, e_u.detach(), e_d.detach())
        return Update(new, pooled, l06, (flow_u, start_u), (flow_d, start_d), g_u, g_d, persistence)


def draw_noise(n: int, device: torch.device, generator: torch.Generator, *, image: bool) -> dict[str, torch.Tensor]:
    shapes = {"ubm": (N_ELECTRODES, DIM), "dino": (N_DINO, DIM)} | ({"image": (DIM, 16, 16)} if image else {})
    return {k: torch.randn((n, *s), device=device, generator=generator) for k, s in shapes.items()}


def keyed_noise(keys: Sequence[int], device: torch.device, *, image: bool) -> dict[str, torch.Tensor]:
    """Noise that depends only on each window's own key, so results do not change with batching or mode."""
    rows = [draw_noise(1, device, torch.Generator(device).manual_seed(int(k)), image=image) for k in keys]
    return {k: torch.cat([r[k] for r in rows]) for k in rows[0]}


def rollout(
    model: Inmortal, tokens: torch.Tensor, eeg: torch.Tensor, alive: torch.Tensor, *, image: ImageLevel | None,
    generator: torch.Generator | None = None, keys: torch.Tensor | None = None, mode: Mode = MODES["inmortal"], training: bool = False,
    state: State | None = None,
) -> list[tuple[torch.Tensor, Update]]:
    """Run `[B, T]` updates in order. Returns `(sequence indices, update)` per time step, only for live sequences.

    With `training`, histories are reset and feedback is dropped at random; all feedback is the model's own output.
    Noise comes from `generator` in training and from one key per window (`keys [B, T]`, on the CPU) in evaluation.
    """
    cfg, dev, b = model.cfg, tokens.device, len(tokens)
    if state is None:
        state = State.empty(b, dev, image is not None)
    index, out = torch.arange(b, device=dev), []
    chance = lambda p, n: torch.rand(n, device=dev, generator=generator) < p  # noqa: E731
    for t in range(tokens.shape[1]):
        live = alive[index, t]
        index, state = index[live], state.select(live)
        n = len(index)
        if n == 0:
            break
        use = mode.masks(n, dev)
        if training:
            state = state.reset(chance(cfg.history_reset, n))
            drop = chance(cfg.self_dropout, n), chance(cfg.higher_dropout, n)
            use = {k: v & ~drop[k == "dino_to_ubm"] for k, v in use.items()}
        up = model.step(
            tokens[index, t], eeg[index, t], state, use=use, image=image,
            noise=draw_noise(n, dev, generator, image=image is not None) if keys is None
            else keyed_noise(keys[index.cpu(), t].tolist(), dev, image=image is not None),
        )
        out.append((index, up))
        state = up.state
        for f in fields(State):  # at every update: a sequence that ends early leaves the state
            if f.name != "valid":
                finite(f"recurrent {f.name} state", getattr(state, f.name))
    return out


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------


class RepeatMemory:
    """Latest pooled UBM state of every image and the presentation it came from."""

    def __init__(self, n_images: int, device: torch.device) -> None:
        self.value = torch.zeros(n_images, DIM, device=device)
        self.source = torch.full((n_images,), -1, device=device)

    def loss(self, ubm: torch.Tensor, image: torch.Tensor, presentation: torch.Tensor) -> torch.Tensor:
        """Weak agreement with an independent presentation of the same image; neighbours are never averaged."""
        v = ubm.mean(1)
        known = (self.source[image] >= 0) & (self.source[image] != presentation)
        loss = (1 - F.cosine_similarity(v, self.value[image], -1))[known].sum() / known.sum().clamp(min=1)
        last = torch.full_like(self.source, -1).scatter_reduce(0, image, torch.arange(len(image), device=image.device), "amax")[image.unique()]
        self.value[image[last]], self.source[image[last]] = v[last].detach().float(), presentation[last]  # one write per image
        return loss


def finite(name: str, x: torch.Tensor) -> torch.Tensor:
    if not torch.isfinite(x).all():
        raise FloatingPointError(f"{name}: {int((~torch.isfinite(x)).sum())} of {x.numel()} values are not finite")
    return x


def checked_targets(bank: torch.Tensor, ids: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
    """Rows of a target bank. Reserved rows hold NaN on purpose; asking for one is an error, never a value to replace."""
    if ids.dtype != torch.long:
        raise TypeError("image ids have to be int64")
    if ((ids < 0) | (ids >= len(bank))).any():
        raise IndexError("image id outside the target bank")
    if not allowed[ids].all():
        raise ValueError("a target of an image that is not allowed here was requested")
    return finite("supervised target", bank.index_select(0, ids))


def first_of_each(values: torch.Tensor) -> torch.Tensor:
    """Positions of the first occurrence of every value: contrastive batches must not repeat an image."""
    _, inverse = values.unique(return_inverse=True)
    first = torch.full((int(inverse.max()) + 1,), len(values), device=values.device)
    return first.scatter_reduce(0, inverse, torch.arange(len(values), device=values.device), "amin")


def sequence_losses(
    model: Inmortal, updates: Sequence[tuple[torch.Tensor, Update]], batch: Mapping[str, torch.Tensor],
    clean_tokens: torch.Tensor, targets: Mapping[str, torch.Tensor], contrastive: Any, memory: RepeatMemory,
    generator: torch.Generator, allowed: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Unweighted losses with a weight. DINO terms use supervised updates only; UBM denoising uses every live update.

    `allowed` marks the images whose targets may be used for training. Losses with weight zero are not computed.
    """
    cfg, terms, kept = model.cfg, {k: [] for k in ("ubm", "dino")}, []
    weighted = {k for k, w in cfg.loss_weights.items() if w}
    if not any(batch["supervised"][idx, t].any() for t, (idx, _) in enumerate(updates)):
        raise ValueError("a training batch needs at least one supervised update")
    for t, (idx, up) in enumerate(updates):
        dev, n = idx.device, len(idx)
        noise = draw_noise(n, dev, generator, image=False)
        level = lambda steps: 1 - (1 - 1 / steps) * torch.rand(n, device=dev, generator=generator)  # noqa: B023, E731
        if "ubm_velocity" in weighted:
            clean = (clean_tokens[idx, t].float() - model.ubm_mean) / model.ubm_scale
            terms["ubm"].append(velocity_loss(*up.ubm_flow, clean, cfg.source_noise[0] * noise["ubm"], level(cfg.ubm_steps)).mean(1))
        on = batch["supervised"][idx, t]
        if on.any():
            image = batch["image"][idx, t]
            if "dino_velocity" in weighted:
                known = checked_targets(targets["dino"], image[on], allowed)
                y = known.new_zeros((n, *known.shape[1:])).index_put((on,), known)  # updates without a target stay out of the loss
                v = DINO_LOSSES[cfg.dino_loss](*up.dino_flow, y, cfg.source_noise[1] * noise["dino"], level(cfg.dino_steps))
                terms["dino"].append(((v[:, 0] + v[:, 1:].mean(1)) / 2)[on])
            kept.append((image[on], batch["presentation"][idx, t][on], up.state.dino[on], up.state.ubm[on], up.pooled[on], up.l06[on]))
    image, presentation, dino, ubm, pooled, l06 = (torch.cat(v) for v in zip(*kept))
    one, losses = first_of_each(image), {f"{k}_velocity": torch.cat(v).mean() for k, v in terms.items() if v}
    if "ubm_repeat" in weighted:
        losses["ubm_repeat"] = memory.loss(ubm, image, presentation)
    if weighted & {"dino_cosine", "dino_retrieval"}:
        y = checked_targets(targets["dino"], image, allowed)
        native = lambda v, sl: (v * model.dino_scale)[:, sl].flatten(1)  # centered native units  # noqa: E731
        cos_g, cos_s = (F.cosine_similarity(native(dino, sl), native(y, sl), -1) for sl in (slice(0, 1), slice(1, None)))
        losses |= {"dino_cosine": 1 - (cos_g.mean() + cos_s.mean()) / 2, "dino_retrieval": contrastive(dino[one, 0], y[one, 0])}
    if "clip" in weighted:
        clip, y_clip = model.head.clip_vith_proj(pooled).float(), checked_targets(targets["clip"], image, allowed)
        losses["clip"] = contrastive(clip[one], y_clip[one]) + 0.25 * (1 - F.cosine_similarity(clip, y_clip, -1)).mean()
    if any(k.startswith("l06") for k in weighted):
        y_l06 = checked_targets(targets["l06"], image, allowed)
        losses |= {
            "l06_mse": F.mse_loss(l06[:, 0], y_l06[:, 0]) + F.mse_loss(l06[:, 1:], y_l06[:, 1:]),
            "l06_cosine": 1 - F.cosine_similarity(l06[:, 0], y_l06[:, 0], -1).mean(), "l06_retrieval": contrastive(l06[one, 0], y_l06[one, 0]),
            "l06_spatial_cosine": 1 - F.cosine_similarity(l06[:, 1:].flatten(1), y_l06[:, 1:].flatten(1), -1).mean(),
        }
    return {k: losses[k] for k in cfg.loss_weights if k in weighted}


def corrupt(eeg: torch.Tensor, generator: torch.Generator, *, channels: float = 0.1, noise: float = 0.2, mask: int = 10) -> torch.Tensor:
    """Channel dropout, additive noise and one masked 50 ms stretch; the frozen clean tokens are the recovery target."""
    b, c, n = eeg.shape
    r = lambda *s: torch.rand(s, device=eeg.device, generator=generator)  # noqa: E731
    x = eeg + noise * r(b, 1, 1) * torch.randn(eeg.shape, device=eeg.device, generator=generator) * eeg.std(-1, keepdim=True)
    at = (r(b, 1) * (n - mask)).long()
    pos = torch.arange(n, device=eeg.device)
    x = x.masked_fill(((pos >= at) & (pos < at + mask))[:, None], 0.0)
    return x * (r(b, c, 1) >= channels)


__all__ = [
    "MODES", "ImageLevel", "Inmortal", "InmortalConfig", "Mode", "RepeatMemory", "State", "Update", "checked_targets", "corrupt", "denoising_loss",
    "draw_noise", "finite", "first_of_each", "image_tokens", "integrate", "keyed_noise", "rollout", "sequence_losses", "velocity_loss",
]
