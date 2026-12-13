"""Meta-native Stage 5 UBM downstream decoding architecture.

Faithful port of Meta's `facebookresearch/neuroai` commit
`830d162108cb1220c4efaedae7d8bab268b3dff9` (MIT License):
- `AttentivePool` + `nn.Linear(768, 1024)` readout (`neuralbench/modules.py`)
- `ClipLoss(norm_kind="y", temperature=False, symmetric=False)` (`neuraltrain/losses/losses.py`)
- `TargetStandardScaler` (`neuraltrain/utils.py`, fitted on training split only)
- `TwoPhaseCosine` scheduler (`neuraltrain/optimizers/base.py`)
- Adaptation presets: `frozen_no-agg_attentive`, `lplora-r8_no-agg_attentive`,
  `lpft_no-agg_attentive` (`neuralbench/defaults/downstream_wrappers.yaml`)
- Plus `UniqueStimulusBatchSampler` to eliminate duplicate-stimulus false negatives
  within contrastive batches (documented adaptation over upstream `shuffle=True`).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.numpy import load_file as load_safetensors_np, save_file as save_safetensors_np
from safetensors.torch import load_file as load_safetensors_pt, save_file as save_safetensors_pt
from torch import nn
from torch.utils.data import Sampler

from mindseye.cache import atomic_path

UPSTREAM_REPO = "https://github.com/facebookresearch/neuroai"
UPSTREAM_COMMIT = "830d162108cb1220c4efaedae7d8bab268b3dff9"
LORA_TARGET_MODULES = ("wq", "wk", "wv", "wo")
LORA_DEFAULTS = {"r": 8, "lora_alpha": 16, "lora_dropout": 0.1, "bias": "none"}

PRESETS: dict[str, dict[str, Any]] = {
    "frozen_no-agg_attentive": {
        "lr": 5e-4,
        "probe_lr": 5e-4,
        "weight_decay": 0.0,
        "scheduler": "OneCycleLR",
        "unfreeze_at_epoch": None,
        "use_lora": False,
        "full_finetune": False,
    },
    "lplora-r8_no-agg_attentive": {
        "lr": 5e-4,
        "probe_lr": 5e-4,
        "weight_decay": 0.0,
        "scheduler": "TwoPhaseCosine",
        "unfreeze_at_epoch": 3,
        "use_lora": True,
        "full_finetune": False,
    },
    "lpft_no-agg_attentive": {
        "lr": 1e-4,
        "probe_lr": 5e-4,
        "weight_decay": 0.05,
        "scheduler": "TwoPhaseCosine",
        "unfreeze_at_epoch": 3,
        "use_lora": False,
        "full_finetune": True,
    },
}


def _real_tokens(x: torch.Tensor) -> torch.Tensor:
    """`(B, *token_dims)` mask of non-zero tokens (exact match to neuroai/modules.py)."""
    return x.abs().amax(dim=-1) > 0


def _flatten_tokens(x: torch.Tensor) -> torch.Tensor:
    """Collapse axes between batch and embedding into one token axis."""
    if x.ndim <= 2:
        return x.unsqueeze(1)
    return x.reshape(x.shape[0], -1, x.shape[-1])


class AttentivePool(nn.Module):
    """Single-query multi-head cross-attention pooling over valid UBM tokens.

    Exact port of `neuralbench.modules.AttentivePool` at commit
    `830d162108cb1220c4efaedae7d8bab268b3dff9`.
    """

    def __init__(self, emb_dim: int = 768, num_heads: int = 8) -> None:
        super().__init__()
        while emb_dim % num_heads != 0:
            num_heads //= 2
        self.emb_dim = emb_dim
        self.num_heads = num_heads
        self.query = nn.Parameter(torch.randn(1, 1, emb_dim) * emb_dim**-0.5)
        self.attn = nn.MultiheadAttention(emb_dim, num_heads=num_heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _flatten_tokens(x)
        query = self.query.expand(x.shape[0], -1, -1)
        padding = ~_real_tokens(x)
        padding = padding & ~padding.all(dim=1, keepdim=True)
        pooled, _ = self.attn(query, x, x, key_padding_mask=padding, need_weights=False)
        return pooled.squeeze(1)


class AttentiveReadout(nn.Module):
    """`AttentivePool(emb_dim, num_heads=8)` followed by `nn.Linear(emb_dim, out_dim)`."""

    def __init__(self, emb_dim: int = 768, out_dim: int = 1024, num_heads: int = 8) -> None:
        super().__init__()
        self.pool = AttentivePool(emb_dim=emb_dim, num_heads=num_heads)
        self.proj = nn.Linear(emb_dim, out_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.proj(self.pool(tokens))


class ClipLoss(nn.Module):
    """Exact port of `neuraltrain.losses.losses.ClipLoss`.

    Upstream EEG image task config uses `norm_kind="y"`, `temperature=False`,
    `symmetric=False`: normalizes candidate visual targets, leaves prediction
    magnitudes unconstrained, and optimizes EEG-to-image cross-entropy.
    """

    def __init__(
        self,
        norm_kind: str | None = "y",
        temperature: bool = False,
        symmetric: bool = False,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.norm_kind = norm_kind
        self.temperature = (
            nn.Parameter(torch.tensor(1.0 / 0.07).log())
            if temperature
            else nn.Parameter(torch.tensor(0.0), requires_grad=False)
        )
        self.symmetric = symmetric
        self.reduction = reduction

    @staticmethod
    def _compute_similarity(
        x: torch.Tensor, y: torch.Tensor, norm: str | None = None, eps: float = 1e-15
    ) -> torch.Tensor:
        dtype = torch.promote_types(torch.promote_types(x.dtype, y.dtype), torch.float32)
        x, y = x.to(dtype), y.to(dtype)
        if norm is None:
            eq, inv_norms = "b", torch.ones(x.shape[0], dtype=dtype, device=x.device)
        elif norm == "x":
            eq, inv_norms = "b", 1.0 / (eps + x.norm(dim=1, p=2))
        elif norm == "y":
            eq, inv_norms = "o", 1.0 / (eps + y.norm(dim=1, p=2))
        elif norm == "xy":
            eq = "bo"
            inv_norms = 1.0 / (eps + torch.outer(x.norm(dim=1, p=2), y.norm(dim=1, p=2)))
        else:
            raise ValueError(f"norm must be None, x, y or xy, got {norm!r}")
        with torch.autocast(x.device.type, enabled=False):
            return torch.einsum(f"bc,oc,{eq}->bo", x, y, inv_norms)

    def get_scores(self, estimate: torch.Tensor, candidate: torch.Tensor) -> torch.Tensor:
        return self.temperature.exp() * self._compute_similarity(
            estimate, candidate, norm=self.norm_kind
        )

    def forward(self, estimate: torch.Tensor, candidate: torch.Tensor) -> torch.Tensor:
        if estimate.size(0) > candidate.size(0):
            raise ValueError(
                f"need candidates >= estimates, got {candidate.size(0)} vs {estimate.size(0)}"
            )
        scores = self.get_scores(estimate, candidate)
        target = torch.arange(len(scores), device=estimate.device)
        loss_e = F.cross_entropy(scores, target, reduction=self.reduction)
        if not self.symmetric:
            return loss_e
        if scores.shape[0] != scores.shape[1]:
            raise ValueError(f"need square scores, got {scores.shape}")
        loss_c = F.cross_entropy(scores.transpose(1, 0), target, reduction=self.reduction)
        return 0.5 * (loss_e + loss_c)


class TargetStandardScaler:
    """Training-only per-dimension standardizer with exact inverse transform."""

    def __init__(self, mean: torch.Tensor, scale: torch.Tensor) -> None:
        self.mean = mean.detach().float().cpu()
        self.scale = scale.detach().float().cpu()

    @classmethod
    def fit(cls, targets: torch.Tensor, eps: float = 1e-8) -> "TargetStandardScaler":
        y = targets.detach().float().cpu()
        if y.ndim != 2 or y.shape[0] < 2:
            raise ValueError(f"Expected 2D targets with >=2 rows, got {tuple(y.shape)}")
        mean = y.mean(dim=0)
        std = y.std(dim=0, unbiased=True)
        scale = torch.where(std <= eps, torch.ones_like(std), std)
        return cls(mean=mean, scale=scale)

    def transform(self, targets: torch.Tensor) -> torch.Tensor:
        mean = self.mean.to(device=targets.device, dtype=targets.dtype)
        scale = self.scale.to(device=targets.device, dtype=targets.dtype)
        return (targets - mean) / scale

    def inverse_transform(self, scaled: torch.Tensor) -> torch.Tensor:
        mean = self.mean.to(device=scaled.device, dtype=scaled.dtype)
        scale = self.scale.to(device=scaled.device, dtype=scaled.dtype)
        return scaled * scale + mean


class UniqueStimulusBatchSampler(Sampler[list[int]]):
    """Yields shuffled batches with strictly unique `stimulus_id` per batch.

    Upstream `neuralbench/data.py` uses plain `shuffle=True`, which allows repeated
    presentations of the same image in one batch to act as false negatives in
    `ClipLoss`. This sampler eliminates in-batch duplicate targets while preserving
    full-epoch coverage across repeated presentations.
    """

    def __init__(
        self,
        stimulus_ids: Sequence[Any],
        batch_size: int = 64,
        *,
        drop_last: bool = True,
        seed: int = 0,
    ) -> None:
        if batch_size < 2:
            raise ValueError("Contrastive batch_size must be >= 2")
        self.stimulus_ids = list(stimulus_ids)
        self.batch_size = int(batch_size)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self._epoch = 0
        self._n_unique = len(set(self.stimulus_ids))
        if self._n_unique < self.batch_size:
            raise ValueError(
                f"Need at least {self.batch_size} unique stimuli, got {self._n_unique}"
            )

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def _build_batches(self) -> list[list[int]]:
        rng = np.random.default_rng(self.seed + 1000003 * self._epoch)
        order = rng.permutation(len(self.stimulus_ids)).tolist()
        batches: list[list[int]] = []
        seen_per_batch: list[set[Any]] = []
        for idx in order:
            sid = self.stimulus_ids[idx]
            placed = False
            for b_idx in range(len(batches)):
                if len(batches[b_idx]) < self.batch_size and sid not in seen_per_batch[b_idx]:
                    batches[b_idx].append(idx)
                    seen_per_batch[b_idx].add(sid)
                    placed = True
                    break
            if not placed:
                batches.append([idx])
                seen_per_batch.append({sid})
        if self.drop_last:
            batches = [b for b in batches if len(b) == self.batch_size]
        else:
            batches = [b for b in batches if len(b) >= 2]
        perm = rng.permutation(len(batches)).tolist()
        return [batches[i] for i in perm]

    def __iter__(self) -> Iterator[list[int]]:
        batches = self._build_batches()
        self._epoch += 1
        return iter(batches)

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.stimulus_ids) // self.batch_size
        return math.ceil(len(self.stimulus_ids) / self.batch_size)


def two_phase_cosine_lambda(
    total_steps: int,
    unfreeze_step: int,
    *,
    probe_lr: float,
    base_lr: float,
    pct_start: float = 0.1,
):
    """Exact port of `neuraltrain.optimizers.base.TwoPhaseCosine` scaling rule."""
    if not 0 < unfreeze_step < total_steps:
        raise ValueError(
            f"unfreeze_step={unfreeze_step} must lie strictly inside (0, {total_steps})"
        )
    probe_scale = probe_lr / base_lr

    def _shape(step: int, start: int, end: int) -> float:
        n_steps = end - start
        n_warmup = max(1, round(pct_start * n_steps))
        t = min(step - start, n_steps)
        if t < n_warmup:
            return (t + 1) / n_warmup
        return 0.5 * (1.0 + math.cos(math.pi * (t - n_warmup) / max(1, n_steps - n_warmup)))

    def scale(step: int) -> float:
        if step < unfreeze_step:
            return probe_scale * _shape(step, 0, unfreeze_step)
        return _shape(step, unfreeze_step, total_steps)

    return scale


def build_optimizer_and_scheduler(
    model: nn.Module,
    preset_name: str,
    *,
    steps_per_epoch: int,
    max_epochs: int,
    adapt_lr_override: float | None = None,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    """Build AdamW and upstream scheduler (`OneCycleLR` or `TwoPhaseCosine`)."""
    if preset_name not in PRESETS:
        raise ValueError(f"Unknown preset {preset_name!r}; expected one of {list(PRESETS)}")
    cfg = dict(PRESETS[preset_name])
    if adapt_lr_override is not None:
        cfg["lr"] = float(adapt_lr_override)
    total_steps = max(1, int(steps_per_epoch) * int(max_epochs))
    # Include all parameters that will ever train (head + LoRA/backbone) so optimizer
    # state exists immediately when phase 2 unfreezes (matches upstream UnfreezeAtEpoch).
    optimizer = torch.optim.AdamW(
        list(model.parameters()),
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
    )
    if cfg["scheduler"] == "OneCycleLR":
        scheduler: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=cfg["lr"],
            total_steps=total_steps,
            pct_start=0.1,
            anneal_strategy="cos",
        )
    elif cfg["scheduler"] == "TwoPhaseCosine":
        unfreeze_epoch = int(cfg["unfreeze_at_epoch"])
        unfreeze_step = max(1, total_steps * unfreeze_epoch // max_epochs)
        fn = two_phase_cosine_lambda(
            total_steps=total_steps,
            unfreeze_step=unfreeze_step,
            probe_lr=cfg["probe_lr"],
            base_lr=cfg["lr"],
            pct_start=0.1,
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, fn)
    else:
        raise ValueError(f"Unsupported scheduler {cfg['scheduler']!r}")
    return optimizer, scheduler


class UBMDownstreamModel(nn.Module):
    """Verified trainable UBM backbone + Meta-native `AttentiveReadout`.

    Keeps the frozen inference `UBMEncoder` untouched and loads a clean trainable
    copy via `universal_brain.load_encoder`. Supports exact phase transitions:
    - `frozen_no-agg_attentive`: backbone permanently frozen, eval mode.
    - `lplora-r8_no-agg_attentive`: PEFT LoRA on `[wq, wk, wv, wo]` (r=8, alpha=16,
      dropout=0.1); probe phase trains head only, adapt phase unfreezes LoRA only.
    - `lpft_no-agg_attentive`: probe phase trains head only, adapt phase unfreezes
      entire UBM backbone.
    """

    def __init__(
        self,
        backbone: nn.Module,
        *,
        preset: str,
        emb_dim: int = 768,
        out_dim: int = 1024,
        num_heads: int = 8,
    ) -> None:
        super().__init__()
        if preset not in PRESETS:
            raise ValueError(f"Unknown preset {preset!r}")
        self.preset = preset
        self.cfg = dict(PRESETS[preset])
        self.readout = AttentiveReadout(emb_dim=emb_dim, out_dim=out_dim, num_heads=num_heads)
        self.backbone = backbone
        self._adapt_params: list[nn.Parameter] = []

        if self.cfg["use_lora"]:
            from peft import LoraConfig, get_peft_model

            peft_cfg = LoraConfig(
                r=LORA_DEFAULTS["r"],
                lora_alpha=LORA_DEFAULTS["lora_alpha"],
                lora_dropout=LORA_DEFAULTS["lora_dropout"],
                bias=LORA_DEFAULTS["bias"],
                target_modules=list(LORA_TARGET_MODULES),
                inference_mode=False,
            )
            self.backbone = get_peft_model(self.backbone, peft_cfg)
            # PEFT marks only LoRA weights trainable; record them and freeze during probe phase
            self._adapt_params = [p for p in self.backbone.parameters() if p.requires_grad]
        elif self.cfg["full_finetune"]:
            self._adapt_params = list(self.backbone.parameters())
        else:
            self._adapt_params = []

        self.set_phase("probe")

    @classmethod
    def from_pretrained_ubm(
        cls,
        *,
        preset: str,
        size: str = "base",
        revision: str = "v0.1",
        out_dim: int = 1024,
        num_heads: int = 8,
    ) -> "UBMDownstreamModel":
        from universal_brain import load_encoder

        backbone = load_encoder(size, device="eeg", revision=revision, progress=False)
        return cls(
            backbone,
            preset=preset,
            emb_dim=768,
            out_dim=out_dim,
            num_heads=num_heads,
        )

    def set_phase(self, phase: str) -> None:
        if phase not in {"probe", "adapt"}:
            raise ValueError(f"phase must be 'probe' or 'adapt', got {phase!r}")
        self.phase = phase
        for p in self.readout.parameters():
            p.requires_grad = True
        for p in self.backbone.parameters():
            p.requires_grad = False
        if phase == "adapt":
            for p in self._adapt_params:
                p.requires_grad = True
        # Keep backbone in eval mode when completely frozen (probe phase or frozen preset)
        if phase == "probe" or not self._adapt_params:
            self.backbone.eval()
        else:
            self.backbone.train()

    def train(self, mode: bool = True) -> "UBMDownstreamModel":
        super().train(mode)
        if self.phase == "probe" or not self._adapt_params:
            self.backbone.eval()
        return self

    def trainable_summary(self) -> dict[str, int]:
        readout_total = sum(p.numel() for p in self.readout.parameters())
        readout_train = sum(p.numel() for p in self.readout.parameters() if p.requires_grad)
        backbone_total = sum(p.numel() for p in self.backbone.parameters())
        backbone_train = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
        lora_train = sum(
            p.numel()
            for n, p in self.backbone.named_parameters()
            if p.requires_grad and "lora_" in n
        )
        return {
            "readout_total": readout_total,
            "readout_trainable": readout_train,
            "backbone_total": backbone_total,
            "backbone_trainable": backbone_train,
            "lora_trainable": lora_train,
            "total_trainable": readout_train + backbone_train,
        }

    def forward_tokens(self, x: torch.Tensor, channel_positions: torch.Tensor) -> torch.Tensor:
        if not any(p.requires_grad for p in self.backbone.parameters()):
            with torch.no_grad():
                return self.backbone(x=x, channel_positions=channel_positions)
        return self.backbone(x=x, channel_positions=channel_positions)

    def forward(self, x: torch.Tensor, channel_positions: torch.Tensor) -> torch.Tensor:
        tokens = self.forward_tokens(x, channel_positions)
        return self.readout(tokens)


def save_stage5_artifact(
    artifact_dir: Path,
    model: UBMDownstreamModel,
    scaler: TargetStandardScaler,
    metadata: dict[str, Any],
    predictions: dict[str, np.ndarray] | None = None,
) -> dict[str, str]:
    """Save Stage 5 readout, separate adapter/backbone weights, scaler, and contracts.

    Never modifies or overwrites the frozen UBM release checkpoint.
    """
    out = Path(artifact_dir)
    out.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}

    readout_path = out / "readout.safetensors"
    readout_sd = {k: v.detach().cpu().contiguous() for k, v in model.readout.state_dict().items()}
    with atomic_path(readout_path) as tmp:
        save_safetensors_pt(readout_sd, str(tmp))
    files["readout"] = str(readout_path)

    scaler_path = out / "target_scaler.safetensors"
    with atomic_path(scaler_path) as tmp:
        save_safetensors_np(
            {
                "mean": np.ascontiguousarray(scaler.mean.numpy(), dtype=np.float32),
                "scale": np.ascontiguousarray(scaler.scale.numpy(), dtype=np.float32),
            },
            str(tmp),
        )
    files["target_scaler"] = str(scaler_path)

    if model.cfg["use_lora"]:
        lora_dir = out / "lora_adapter"
        lora_dir.mkdir(parents=True, exist_ok=True)
        model.backbone.save_pretrained(str(lora_dir))
        files["lora_adapter"] = str(lora_dir)
    elif model.cfg["full_finetune"]:
        bb_path = out / "backbone_finetuned.safetensors"
        bb_sd = {k: v.detach().cpu().contiguous() for k, v in model.backbone.state_dict().items()}
        with atomic_path(bb_path) as tmp:
            save_safetensors_pt(bb_sd, str(tmp))
        files["backbone_finetuned"] = str(bb_path)

    if predictions:
        pred_path = out / "predictions.safetensors"
        with atomic_path(pred_path) as tmp:
            save_safetensors_np(
                {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in predictions.items()},
                str(tmp),
            )
        files["predictions"] = str(pred_path)

    meta_path = out / "metadata.json"
    full_meta = {**metadata, "artifact_files": files}
    with atomic_path(meta_path) as tmp:
        tmp.write_text(json.dumps(full_meta, indent=2, sort_keys=True) + "\n")
    files["metadata"] = str(meta_path)
    return files


def load_stage5_artifact(
    artifact_dir: Path,
    *,
    device: str | torch.device = "cpu",
    ubm_revision: str | None = None,
) -> tuple[UBMDownstreamModel, TargetStandardScaler, dict[str, Any]]:
    """Reconstruct a trained Stage 5 model + scaler from disk for standalone inference."""
    root = Path(artifact_dir)
    meta = json.loads((root / "metadata.json").read_text())
    preset = meta["preset"]
    rev = ubm_revision or meta.get("ubm_revision", "v0.1")
    size = meta.get("ubm_size", "base")
    out_dim = int(meta.get("out_dim", 1024))

    from universal_brain import load_encoder

    backbone = load_encoder(size, device="eeg", revision=rev, progress=False)
    if PRESETS[preset]["use_lora"]:
        from peft import PeftModel

        backbone = PeftModel.from_pretrained(backbone, str(root / "lora_adapter"), is_trainable=False)
        model = UBMDownstreamModel.__new__(UBMDownstreamModel)
        nn.Module.__init__(model)
        model.preset = preset
        model.cfg = dict(PRESETS[preset])
        model.readout = AttentiveReadout(emb_dim=768, out_dim=out_dim, num_heads=8)
        model.backbone = backbone
        model._adapt_params = []
        model.phase = "probe"
    else:
        model = UBMDownstreamModel(backbone, preset=preset, emb_dim=768, out_dim=out_dim, num_heads=8)
        if PRESETS[preset]["full_finetune"]:
            bb_sd = load_safetensors_pt(str(root / "backbone_finetuned.safetensors"))
            model.backbone.load_state_dict(bb_sd, strict=True)

    readout_sd = load_safetensors_pt(str(root / "readout.safetensors"))
    model.readout.load_state_dict(readout_sd, strict=True)
    model.to(device).eval()

    sc = load_safetensors_np(str(root / "target_scaler.safetensors"))
    scaler = TargetStandardScaler(
        mean=torch.from_numpy(sc["mean"]),
        scale=torch.from_numpy(sc["scale"]),
    )
    return model, scaler, meta


@torch.no_grad()
def predict_stage5(
    model: UBMDownstreamModel,
    scaler: TargetStandardScaler,
    x: torch.Tensor,
    channel_positions: torch.Tensor,
    *,
    batch_size: int = 64,
    use_bf16: bool = True,
    device: str | torch.device = "cuda",
) -> tuple[np.ndarray, np.ndarray]:
    """Run standalone inference, returning `(pred_standardized, pred_native_space)`."""
    dev = torch.device(device)
    model = model.to(dev).eval()
    preds_scaled = []
    for i in range(0, len(x), batch_size):
        xb = x[i : i + batch_size].to(dev, dtype=torch.float32)
        pb = channel_positions[i : i + batch_size].to(dev, dtype=torch.float32)
        with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16 and dev.type == "cuda"):
            out = model(xb, pb)
        preds_scaled.append(out.float().cpu())
    scaled = torch.cat(preds_scaled, dim=0)
    native = scaler.inverse_transform(scaled)
    return scaled.numpy().astype(np.float32), native.numpy().astype(np.float32)
