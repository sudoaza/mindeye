"""Stage 8.6 — one attentive pool with several queries. Untrained it returns exactly the parent: C for the global offset, S0 for the field."""

from __future__ import annotations

import copy
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from mindseye.stage7_10_spatial import dct15_to_spatial
from mindseye.stage7_targets import enforce_zero_spatial_mean
from mindseye.stage8_readout import GlobalReadout, readout_losses
from mindseye.stage8_spatial import CoarseHead, expanded, field_losses

DIM = 768
AUXILIARY = ("l06", "semantics", "appearance")
WEIGHTS = {"global": 1.0, "spatial": 0.35, "l06": 0.15, "semantics": 0.15, "appearance": 0.10, "teacher": 0.20}


def _auxiliary_head(out: int) -> nn.Sequential:
    return nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, out))


class Student(nn.Module):
    """`queries` reads of the same tokens. Query 1 is that of C, query 2 that of A, further ones are noisy copies of both.

    Both outputs are the parent plus a residual through 128 units that starts at zero. `rms` holds the fixed training RMS of the
    standardized global prediction and of the native coefficients: the unit of the residuals. Auxiliary heads only shape the training.
    """

    def __init__(self, c: GlobalReadout, s0: CoarseHead, queries: int, rms: tuple[float, float], semantics: int, appearance: int, tied: bool = False) -> None:
        super().__init__()
        if queries not in (1, 4, 8):
            raise ValueError(f"1, 4 or 8 queries, not {queries}")
        if min(rms) <= 0:
            raise ValueError(f"the RMS of the parent has to be positive, got {rms}")
        self.attention, self.projection = copy.deepcopy(c.pool.attn), copy.deepcopy(c.projection)
        sources = [c.pool.query.detach()[0, 0], s0.pool.query.detach()[0, 0]]
        extra = [sources[k % 2] + 0.01 * sources[k % 2].pow(2).mean().sqrt() * torch.randn_like(sources[0]) for k in range(max(0, queries - 2))]
        self.first = nn.Parameter(sources[0].clone())
        self.others = nn.Parameter(torch.stack([sources[1], *extra])) if queries > 1 else None
        self.a_pool, self.ridge = copy.deepcopy(s0.pool).requires_grad_(False), copy.deepcopy(s0.ridge)
        self.norms = nn.ModuleList(nn.LayerNorm(DIM) for _ in range(queries))
        self.down, self.drop = nn.Linear(queries * DIM, 128), nn.Dropout(0.10)
        self.up_global, self.up_spatial = nn.Linear(128, DIM), nn.Linear(128, 15 * DIM)
        for m in (self.up_global, self.up_spatial):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        self.l06_global, self.l06_down, self.l06_up = nn.Linear(DIM, DIM), nn.Linear(DIM, 128), nn.Linear(128, 16 * DIM)
        self.semantics, self.appearance = _auxiliary_head(semantics), _auxiliary_head(appearance)
        self.register_buffer("rms", torch.tensor(rms))
        self.queries, self.tied = queries, tied  # tied: every slot holds the read of query 1, so only the width of the residual grows

    def pooled(self, tokens: torch.Tensor) -> torch.Tensor:
        """`[B, Q, 768]`. Missing electrodes are zero tokens and are masked, as in the parent."""
        query = self.first[None] if self.others is None else torch.cat([self.first[None], self.others])
        padding = ~(tokens.abs().amax(2) > 0)
        padding = padding & ~padding.all(1, keepdim=True)
        if self.tied:
            query = query[:1]
        h = self.attention(query.expand(len(tokens), -1, -1), tokens, tokens, key_padding_mask=padding, need_weights=False)[0].float()
        return h.expand(-1, self.queries, -1) if self.tied else h

    def _read(self, h: torch.Tensor, k: int) -> torch.Tensor:
        """Query `k` of the first four; with eight, its mean with the partner in the second four; with one, always that one."""
        return h[:, 0] if self.queries == 1 else h[:, k] if self.queries == 4 else (h[:, k] + h[:, k + 4]) / 2

    def forward(self, tokens: torch.Tensor, auxiliary: bool = False, without: int | None = None, constant: tuple[int, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
        """`global` in standardized units, `grid` as native 4x4 field. `without` removes one query from the residual only; `constant` replaces the vector
        of one query by a fixed one everywhere, also in the direct projection."""
        tokens = tokens.float()
        h = self.pooled(tokens)
        if constant is not None:
            h = torch.where(torch.arange(self.queries, device=h.device)[:, None] == constant[0], constant[1], h)
        parts = [n(h[:, k]) * (k != without) for k, n in enumerate(self.norms)]
        r = self.drop(F.gelu(self.down(torch.cat(parts, 1)))).float()
        coefficients = self.ridge(self.a_pool(tokens).float()).float() + self.rms[1] * self.up_spatial(r).float()
        out = {"global": self.projection(h[:, 0]).float() + self.rms[0] * self.up_global(r).float(),
               "grid": enforce_zero_spatial_mean(dct15_to_spatial(coefficients.unflatten(1, (15, -1))))}
        if auxiliary:
            appearance, semantics = self._read(h, 2), self._read(h, 3)
            out |= {"l06 global": self.l06_global(appearance), "l06 grid": self.l06_up(F.gelu(self.l06_down(appearance))).unflatten(1, (16, DIM)),
                    "semantics": self.semantics(semantics), "appearance": self.appearance(appearance)}
        return out

    def field(self, tokens: torch.Tensor) -> torch.Tensor:
        return expanded(self(tokens)["grid"])

    def groups(self) -> dict[str, list[nn.Parameter]]:
        """Every trainable parameter exactly once. `plain` groups hold biases, norms and queries: no weight decay."""
        members: dict[str, Sequence[nn.Parameter | None]] = {
            "queries": [self.others], "attention": [self.first, *self.attention.parameters()], "projection": list(self.projection.parameters()),
            "ridge": list(self.ridge.parameters()), "adapter": [p for m in (self.norms, self.down, self.up_global, self.up_spatial) for p in m.parameters()],
            "l06": [p for m in (self.l06_global, self.l06_down, self.l06_up) for p in m.parameters()],
            "semantics": list(self.semantics.parameters()), "appearance": list(self.appearance.parameters())}
        out: dict[str, list[nn.Parameter]] = {}
        for name, ps in members.items():
            for p in ps:
                if p is not None:
                    plain = p.ndim < 2 or name == "queries"
                    out.setdefault(f"{name} plain" if plain else name, []).append(p)
        return out


def masked_bce(logits: torch.Tensor, labels: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """NaN is an unknown label and has no influence. Mean over the known ones; 0 if there are none."""
    known = torch.isfinite(labels)
    loss = F.binary_cross_entropy_with_logits(logits.float(), torch.where(known, labels, 0.0).float(), pos_weight=weight, reduction="none")
    return (loss * known).sum() / known.sum().clamp(min=1)


def masked_smooth_l1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    known = torch.isfinite(target)
    return (F.smooth_l1_loss(pred.float(), torch.where(known, target, 0.0).float(), reduction="none", beta=1.0) * known).sum() / known.sum().clamp(min=1)


def l06_loss(pred_global: torch.Tensor, pred_grid: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """`target [B, 17, 768]` is standardized on training images, so both cosines are centered."""
    far = lambda a, b: (1 - F.cosine_similarity(a.float().flatten(1), b.float().flatten(1), eps=1e-6)).mean()  # noqa: E731
    return 0.5 * far(pred_global, target[:, 0]) + 0.5 * far(pred_grid, target[:, 1:])


def student_losses(out: Mapping[str, torch.Tensor], y: Mapping[str, torch.Tensor], space: Mapping[str, Any], weights: Mapping[str, float]) -> dict[str, torch.Tensor]:
    """Weighted terms. A term without weight is not computed. `y['teacher']` is NaN in rows that the teacher does not cover."""
    terms = {"global": sum(readout_losses(out["global"], y["global"], space["mean"], space["scale"], y.get("image"), y.get("negatives")).values())}
    if weights.get("spatial"):
        terms["spatial"] = field_losses({4: out["grid"]}, y["field"], space["center"], space["energy"], {4: 1.0})["4x4"]
    if weights.get("teacher"):
        on = torch.isfinite(y["teacher"]).all(1)
        far = 1 - F.cosine_similarity((out["global"][on] - space["mean"]) * space["scale"], (y["teacher"][on] - space["mean"]) * space["scale"], dim=1)
        terms["teacher"] = far.sum() / on.sum().clamp(min=1)
    if weights.get("l06"):
        terms["l06"] = l06_loss(out["l06 global"], out["l06 grid"], y["l06"])
    if weights.get("semantics"):
        terms["semantics"] = masked_bce(out["semantics"], y["semantics"], space["positive_weight"])
    if weights.get("appearance"):
        terms["appearance"] = masked_smooth_l1(out["appearance"], y["appearance"])
    return {k: weights[k] * v for k, v in terms.items()}
