"""Stage 8.7 — how much of the previous state an update keeps, and corrections of UBM and DINO that read that state.

One update every 100 ms. Everything here works in standardized units; `Space` holds the units and converts exactly once in each direction.
A history that is not valid is removed after its projection and its positions, never multiplied by zero, so a NaN in it cannot spread.
Untrained, every corrector returns its input exactly. The model never gets an image, an onset, the age of a stimulus or a target.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from mindseye.stage7_10_spatial import dct15_to_spatial, spatial_to_dct15
from mindseye.stage8_inmortal import finite

DIM, CHANNELS, SAMPLES, D_TOKENS = 768, 63, 100, 16
FRESH = 20  # samples that the window before did not hold
CLIPPED = 20.0  # the bound of the causal scaler
MEASURED = 7  # features with a scale; the eighth is the flag of a valid history
EDGES = ("u_self", "d_to_u", "d_self", "i_to_d")

Read = Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]  # tokens after the affine -> centered native global and 4x4 field


def _init(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


def _embedding(*shape: int) -> nn.Parameter:
    return nn.Parameter(0.02 * torch.randn(*shape))


def where(mask: torch.Tensor, a: torch.Tensor, b: torch.Tensor | float) -> torch.Tensor:
    """Rows of `a` where the mask holds."""
    return torch.where(mask.view(-1, *[1] * (a.ndim - 1)), a, b)


class Space(nn.Module):
    """Units of both levels, all from fit EEG and fit images: `u_*` for tokens after the affine, `d_scale` for centered native DINO tokens."""

    NAMES = ("u_mean", "u_scale", "d_scale", "u_residual", "d_residual", "u_cap", "g_cap", "s_cap", "u_energy", "g_energy", "s_energy", "feature_mean", "feature_scale")

    def __init__(self, values: Mapping[str, torch.Tensor]) -> None:
        super().__init__()
        for k in self.NAMES:
            self.register_buffer(k, finite(k, values[k].detach().float().clone()))

    def pack(self, g: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        return torch.cat([g[:, None], spatial_to_dct15(grid)], 1).float() / self.d_scale

    def unpack(self, d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        d = d.float() * self.d_scale
        return d[:, 0], dct15_to_spatial(d[:, 1:])


# ---------------------------------------------------------------------------
# Reliability and change
# ---------------------------------------------------------------------------


class RawPatches(nn.Module):
    """Ten blocks of 50 ms in their order: the time inside the window that a single UBM patch no longer shows."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.inp, self.norm, self.place = nn.Linear(CHANNELS * 10, width), nn.LayerNorm(width), _embedding(10, width)
        self.conv = nn.Conv1d(width, width, 3, groups=width)
        _init(self)
        nn.init.xavier_uniform_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm(self.inp(x.unflatten(2, (10, 10)).transpose(1, 2).flatten(2)))) + self.place
        return h + self.conv(F.pad(h.transpose(1, 2), (2, 0))).transpose(1, 2)


def evidence(x: torch.Tensor, lost: torch.Tensor, d: torch.Tensor, before: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """`[B, 8]`, not standardized: agreement of successive direct predictions, their size, the fresh EEG, missing and clipped samples, valid history.

    `d` and `before` are direct predictions, `lost [B, C, T]` marks missing samples."""
    old = where(valid, before, 0.0)
    size = lambda v: v.float().square().mean(tuple(range(1, v.ndim))).clamp(min=1e-12).log() / 2  # noqa: E731
    return torch.stack([F.cosine_similarity(d[:, 0], old[:, 0]), F.cosine_similarity(d[:, 1:].flatten(1), old[:, 1:].flatten(1)), size(d[:, 0]), size(d[:, 1:]), size(x[..., -FRESH:]),
                        lost.float().mean((1, 2)), (x.abs() >= CLIPPED).float().mean((1, 2)), valid.float()], 1)


class Reliability(nn.Module):
    """`[B, 2]`: is the image the same as 100 ms ago, and how well does the direct prediction identify its image."""

    def __init__(self, width: int, layers: Sequence[int]) -> None:
        super().__init__()
        if layers[0] != 2 * width + MEASURED + 1 or layers[-1] != 2:
            raise ValueError(f"the head needs {2 * width + MEASURED + 1} inputs and two outputs, not {layers}")
        self.raw = RawPatches(width)
        self.mlp = nn.Sequential(*[m for a, b in zip(layers[:-2], layers[1:-1]) for m in (nn.Linear(a, b), nn.GELU(), nn.Dropout(0.10))], nn.Linear(layers[-2], layers[-1]))
        _init(self.mlp)
        nn.init.zeros_(self.mlp[-1].weight)

    def forward(self, x: torch.Tensor, features: torch.Tensor, space: Space, blind: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """`(raw blocks [B, 10, W], logits [B, 2])`. `blind` removes everything that depends on the update before."""
        valid = features[:, MEASURED] > 0
        f = (features[:, :MEASURED] - space.feature_mean) / space.feature_scale
        known = valid & (not blind)
        f = torch.cat([where(known, f[:, :2], 0.0), f[:, 2:], known[:, None].float()], 1)
        raw = self.raw(x)
        return raw, self.mlp(torch.cat([raw[:, -2:].mean(1), raw[:, :-2].mean(1), f.to(raw)], 1)).float()


class Fusion(nn.Module):
    """E1: a share of the last output, for the global prediction and the field separately. It estimates persistence, not the number of independent observations."""

    def __init__(self, most: float) -> None:
        super().__init__()
        self.b, self.c, self.most = nn.Parameter(torch.full((2,), -1.0)), nn.Parameter(torch.zeros(2)), most

    def forward(self, valid: torch.Tensor, same: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """`[B, 2]` shares of the history."""
        return (valid * self.most * same)[:, None] * torch.sigmoid(self.b + F.softplus(self.c) * (0.5 - q[:, None]))


# ---------------------------------------------------------------------------
# Correctors
# ---------------------------------------------------------------------------


class Attention(nn.Module):
    """The values have no bias and `mask` removes keys: a source that is weighed with zero, or masked, adds nothing."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.q, self.k, self.v, self.out = nn.Linear(dim, dim), nn.Linear(dim, dim), nn.Linear(dim, dim, bias=False), nn.Linear(dim, dim)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def project(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self._split(self.k(context)), self._split(self.v(context))

    def attend(self, x: torch.Tensor, kv: tuple[torch.Tensor, torch.Tensor], mask: torch.Tensor | None) -> torch.Tensor:
        h = F.scaled_dot_product_attention(self._split(self.q(x)), *kv, attn_mask=None if mask is None else mask[:, None, None])
        return self.out(h.transpose(1, 2).flatten(2))

    def forward(self, x: torch.Tensor, context: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.attend(x, self.project(context), mask)


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.norms = nn.ModuleList(nn.LayerNorm(dim) for _ in range(3))
        self.own, self.cross = Attention(dim, heads), Attention(dim, heads)
        self.mlp, self.drop = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim)), nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, context: tuple[torch.Tensor, torch.Tensor], kv: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        h = self.norms[0](x)
        x = x + self.drop(self.own(h, h))
        kv = self.cross.project(context[0]) if kv is None else kv
        x = x + self.drop(self.cross.attend(self.norms[1](x), kv, context[1]))
        return x + self.drop(self.mlp(self.norms[2](x)))


class Corrector(nn.Module):
    """Endpoint of a residual in units of its scale. `sources` are `name: (tokens, width)`; history sources have a gate of their own."""

    def __init__(self, tokens: int, dim: int, blocks: int, heads: int, dropout: float, sources: Mapping[str, tuple[int, int]], logits: Mapping[str, float]) -> None:
        super().__init__()
        self.noisy, self.anchor, self.place = nn.Linear(DIM, dim), nn.Linear(DIM, dim), _embedding(tokens, dim)
        self.maps = nn.ModuleDict({k: nn.Linear(w, dim) for k, (_, w) in sources.items()})
        self.types = nn.ParameterDict({k: _embedding(n, dim) for k, (n, _) in sources.items()})  # type and position of every token of a source
        self.norms = nn.ModuleDict({k: nn.LayerNorm(dim) for k in sources})
        self.time, self.state = nn.Sequential(nn.Linear(64, dim), nn.SiLU(), nn.Linear(dim, dim)), nn.Linear(2, dim)
        self.blocks = nn.ModuleList(Block(dim, heads, dropout) for _ in range(blocks))
        self.norm, self.out = nn.LayerNorm(dim), nn.Linear(dim, DIM)
        _init(self)
        nn.init.zeros_(self.out.weight)
        self.logit = nn.ParameterDict({k: nn.Parameter(torch.tensor(float(v))) for k, v in logits.items()})

    def context(self, sources: Mapping[str, tuple[torch.Tensor, torch.Tensor]], same: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Weighed tokens and valid keys of all sources. `sources[k]` is `(values, mask [B, N])`; a history source also closes with `p_same`."""
        parts, masks = [], []
        for k, (x, mask) in sources.items():
            gate = same * torch.sigmoid(self.logit[k]) if k in self.logit else torch.ones_like(same)
            h = self.norms[k](self.maps[k](torch.where(mask[..., None], x, 0.0)) + self.types[k])
            parts.append(h * gate[:, None, None].to(h)), masks.append(mask)
        return torch.cat(parts, 1), torch.cat(masks, 1)

    def forward(self, r: torch.Tensor, s: float | torch.Tensor, anchor: torch.Tensor, context: tuple[torch.Tensor, torch.Tensor], state: torch.Tensor) -> torch.Tensor:
        """A single endpoint call at the noise level `s`, one number or one per row: the training of a diffusion, and the unshared reference for the solver."""
        return self._step(r, s, self.anchor(anchor), context, self.state(state), None)

    def _step(self, r: torch.Tensor, s: float | torch.Tensor, a: torch.Tensor, context: tuple[torch.Tensor, torch.Tensor], note: torch.Tensor,
              kv: Sequence[tuple[torch.Tensor, torch.Tensor]] | None) -> torch.Tensor:
        w = torch.exp(-math.log(1e4) * torch.arange(32, device=r.device) / 32) * 1000 * (s[:, None] if isinstance(s, torch.Tensor) else s)
        h = self.noisy(r) + a + self.place + (self.time(torch.cat([w.cos(), w.sin()], -1)) + note)[:, None]
        for i, block in enumerate(self.blocks):
            h = block(h, context, None if kv is None else kv[i])
        return self.out(self.norm(h)).float()

    def correction(self, anchor: torch.Tensor, context: tuple[torch.Tensor, torch.Tensor], state: torch.Tensor, steps: int, start: torch.Tensor | None = None, path: list[torch.Tensor] | None = None) -> torch.Tensor:
        """The rolled residual. Without `start` it begins at zero: the deterministic comparator with the same number of calls. `path` receives the endpoint that every step predicts."""
        r = torch.zeros_like(anchor) if start is None else start
        if steps < 1:
            return r
        # The context changes with each EEG tick, but stays fixed across its solver
        # steps. Keep the projections in the graph so every step contributes gradients.
        a, note = self.anchor(anchor), self.state(state)
        kv = tuple(block.cross.project(context[0]) for block in self.blocks)
        for k in range(steps):
            end = self._step(r, k / steps, a, context, note, kv)
            if path is not None:
                path.append(end)
            r = end if k == steps - 1 else r + (end - r) / (steps - k)  # the last step returns the endpoint itself
        return r


def limited(x: torch.Tensor, cap: torch.Tensor, there: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """The whole group scaled down to an RMS of `cap`, and its RMS before. `there [B, N]` are the tokens that exist: the others become zero and do not count."""
    if there is None:
        rms = x.float().square().mean((1, 2)).clamp(min=1e-24).sqrt()
    else:
        x = torch.where(there[..., None], x, 0.0)
        rms = (x.float().square().mean(2).sum(1) / there.sum(1).clamp(min=1)).clamp(min=1e-24).sqrt()
    return x * (cap / rms).clamp(max=1.0)[:, None, None], rms


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------


@dataclass
class State:
    """What one update leaves to the next. `valid` is false before the first update and after a reset."""

    valid: torch.Tensor  # [B]
    u: torch.Tensor  # corrected UBM tokens, standardized
    d: torch.Tensor  # last output: corrected DINO tokens, or the mixed ones of E1
    direct: torch.Tensor  # last direct prediction, only for the reliability head

    @classmethod
    def empty(cls, n: int, device: torch.device) -> "State":
        return cls(torch.zeros(n, dtype=torch.bool, device=device), torch.zeros(n, CHANNELS, DIM, device=device), *(torch.zeros(n, D_TOKENS, DIM, device=device) for _ in range(2)))

    def reset(self, mask: torch.Tensor) -> "State":
        return State(self.valid & ~mask, *(where(~mask, getattr(self, f.name), 0.0) for f in fields(self)[1:]))

    def detach(self) -> "State":
        """With memory of its own: the outputs of a CUDA graph are overwritten by its next run."""
        return State(*(getattr(self, f.name).detach().clone() for f in fields(self)))

    def take(self, index: torch.Tensor) -> "State":
        return State(*(getattr(self, f.name)[index] for f in fields(self)))

    def swapped(self, other: "State", mask: torch.Tensor) -> "State":
        """The state of `other` where the mask holds, but the own direct prediction: a wrong memory, not wrong evidence."""
        return State(self.valid, where(mask, other.u, self.u), where(mask, other.d, self.d), self.direct)

    def dictionary(self) -> dict[str, torch.Tensor]:
        return {f.name: getattr(self, f.name).detach().cpu().clone() for f in fields(self)}

    @classmethod
    def load(cls, saved: Mapping[str, torch.Tensor], device: torch.device) -> "State":
        return cls(*(saved[f.name].to(device) for f in fields(cls)))


@dataclass(frozen=True)
class Edges:
    """Which history an update may read. `blind` also hides the direct prediction before from the reliability head."""

    u_self: bool = True
    d_to_u: bool = True
    d_self: bool = True
    i_to_d: bool = False
    blind: bool = False

    @property
    def any(self) -> bool:
        return self.u_self or self.d_to_u or self.d_self or self.i_to_d


NONE = Edges(False, False, False, False, True)  # strictly the current window
GATES = replace(NONE, blind=False)  # the head may compare two predictions, the correctors see no history
MODES = ("fusion", "deterministic")


class Loop(nn.Module):
    """E1 (`fusion`) or E2 (`deterministic`) behind a frozen direct model. All arms have all weights."""

    def __init__(self, space: Space, cfg: Mapping[str, Any]) -> None:
        super().__init__()
        self.space, self.cfg, w = space, cfg, cfg["raw"]["width"]
        self.reliability, self.fusion = Reliability(w, cfg["gate_mlp"]), Fusion(cfg["history_max"])
        a, b, own, down = cfg["U"], cfg["D"], cfg["self_logit"], cfg["descending_logit"]
        self.u = Corrector(CHANNELS, a["width"], a["blocks"], a["heads"], cfg["dropout"], {"raw": (cfg["raw"]["blocks"], w), "u_self": (CHANNELS, DIM), "d_to_u": (D_TOKENS, DIM)}, {"u_self": own, "d_to_u": down})
        self.d = Corrector(D_TOKENS, b["width"], b["blocks"], b["heads"], cfg["dropout"], {"u": (CHANNELS, DIM), "d_self": (D_TOKENS, DIM), "i_to_d": (D_TOKENS, DIM)}, {"d_self": own, "i_to_d": down})

    def groups(self, mode: str) -> dict[str, list[nn.Parameter]]:
        """Every trainable parameter of a mode once. `plain` groups hold biases, norms and embeddings: no weight decay."""
        edge = lambda n: any(f".{e}." in f".{n}." for e in EDGES) or n.startswith("fusion.")  # noqa: E731
        out: dict[str, list[nn.Parameter]] = {}
        for n, p in self.named_parameters():
            top = n.split(".")[0]
            if top == ("u" if mode == "fusion" else "fusion") or (mode == "fusion" and top == "d"):
                continue
            name = "edges" if edge(n) else "raw_confidence" if top == "reliability" else top
            plain = p.ndim < 2 or n.endswith(".place") or ".types." in n
            out.setdefault(f"{name} plain" if plain else name, []).append(p)
        return out

    def fuse(self, direct: torch.Tensor, state: State, same: torch.Tensor, q: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        w = self.fusion(state.valid, same, q)
        old = where(state.valid, state.d, 0.0)
        out = torch.cat([(1 - w[:, :1, None]) * direct[:, :1] + w[:, :1, None] * old[:, :1], (1 - w[:, 1:, None]) * direct[:, 1:] + w[:, 1:, None] * old[:, 1:]], 1)
        change = (out - direct) * self.space.d_scale
        keep = (change[:, 0].square().mean(1) / self.space.g_energy + change[:, 1:].square().mean((1, 2)) / self.space.s_energy) / 2
        return out, {"w": w, "keep": keep}

    def tokens(self, u: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        """What the frozen readout reads."""
        return torch.where(present[..., None], u * self.space.u_scale + self.space.u_mean, 0.0)

    def level_u(self, u0: torch.Tensor, sources: Mapping[str, tuple[torch.Tensor, torch.Tensor]], present: torch.Tensor, note: torch.Tensor, start: torch.Tensor | None = None, path: list[torch.Tensor] | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """`(u, native change, its RMS before the cap, context)`. `start` is the Gaussian start of a diffusion; without it the residual begins at zero."""
        with torch.autocast(u0.device.type, dtype=torch.bfloat16):
            ctx = self.u.context(sources, note[:, 1])
            r = self.u.correction(u0, ctx, note, self.cfg["U"]["steps"], start, path)
        return *self.moved_u(u0, r, present), ctx

    def moved_u(self, u0: torch.Tensor, r: torch.Tensor, present: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        change, rms = limited(r.float() * self.space.u_residual, self.space.u_cap, present)
        return u0 + change / self.space.u_scale, change, rms

    def level_d(self, anchor: torch.Tensor, sources: Mapping[str, tuple[torch.Tensor, torch.Tensor]], note: torch.Tensor, start: torch.Tensor | None = None, path: list[torch.Tensor] | None = None) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
        """`(d, native changes, their RMS before the caps, context)`, global and spatial apart."""
        with torch.autocast(anchor.device.type, dtype=torch.bfloat16):
            ctx = self.d.context(sources, note[:, 1])
            r = self.d.correction(anchor, ctx, note, self.cfg["D"]["steps"], start, path)
        return *self.moved_d(anchor, r), ctx

    def moved_d(self, anchor: torch.Tensor, r: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
        s, r = self.space, r.float() * self.space.d_residual
        g, rg = limited(r[:, :1], s.g_cap)
        f, rs = limited(r[:, 1:], s.s_cap)
        return anchor + torch.cat([g, f], 1) / s.d_scale, (g, f), (rg, rs)

    def correct(self, u0: torch.Tensor, raw: torch.Tensor, present: torch.Tensor, state: State, same: torch.Tensor, q: torch.Tensor, edges: Edges, read: Read, drop: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """`(u, anchor of D, d, report)`. `present [B, C]` are electrodes with a token; `drop [B, 4]` closes history edges during training."""
        s, n = self.space, len(u0)
        use = {k: state.valid & getattr(edges, k) for k in EDGES}
        if drop is not None:
            use = {k: v & ~drop[:, i] for i, (k, v) in enumerate(use.items())}
        if edges.i_to_d:
            raise NotImplementedError("the generated image is not part of E")
        same = same if edges.any else torch.full_like(same, 0.5)  # without history the score has nothing to say and stays constant
        note, full = torch.stack([q, same], 1), lambda m, k: m[:, None].expand(n, k)  # noqa: E731
        u, change, ru, _ = self.level_u(u0, {"raw": (raw, full(torch.ones_like(state.valid), raw.shape[1])), "u_self": (state.u, full(use["u_self"], CHANNELS) & present), "d_to_u": (state.d, full(use["d_to_u"], D_TOKENS))}, present, note)
        anchor = s.pack(*read(self.tokens(u, present)))
        d, (g, f), (rg, rs), _ = self.level_d(anchor, {"u": (u, present), "d_self": (state.d, full(use["d_self"], D_TOKENS)), "i_to_d": (torch.zeros_like(state.d), full(use["i_to_d"], D_TOKENS))}, note)
        keep = (change.square().mean((1, 2)) / s.u_energy + g.square().mean((1, 2)) / s.g_energy + f.square().mean((1, 2)) / s.s_energy) / 3
        return u, anchor, d, {"keep": keep, "u uncapped": ru / s.u_cap, "global uncapped": rg / s.g_cap, "spatial uncapped": rs / s.s_cap}


__all__ = ["Corrector", "EDGES", "Edges", "FRESH", "Fusion", "GATES", "Loop", "MODES", "NONE", "Read", "Reliability", "SAMPLES", "Space", "State", "evidence", "limited", "where"]
