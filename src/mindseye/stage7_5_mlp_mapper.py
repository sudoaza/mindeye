"""Stage 7.5 — MLP mapper (768 -> 1024 -> 12288) and `sealed_512b` cohort.

One-change experiment on top of the frozen Stage 7.2 locked pipeline:
replace the weighted OOF ridge L06 -> L12 mapper with a small regularized MLP,
keeping everything else identical (7.2 locked heads, lambda_clip=0.25, frozen
DiT-DH-XL + Base RAE, g_frac=0.50, strength=0.20, DIT_BATCH=16).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors_pt
from safetensors.torch import save_file as save_safetensors_pt

from mindseye.stage7_1_unified_base import (
    atomic_path,
    build_stage68_verify_512_ids,
    deterministic_seed,
    digest,
    enforce_zero_spatial_mean,
    fit_amplitude_scales_from_oof,
    inverse_subject_image_weights,
    build_image_grouped_folds,
    reconstruct_native_base_latent,
    reconstruct_canonical_stage71_splits,
    rms_distribution_stats,
    sha256_file,
    write_json,
)
from mindseye.stage7_3_bottleneck import (
    assert_sealed_cohort_disjoint,
    build_stage73_sealed_512_ids,
)


# ---------------------------------------------------------------------------
# 1. `sealed_512b` cohort (disjoint from train_fit, dev_select, dev_calib, verify_512, sealed_512)
# ---------------------------------------------------------------------------


def assert_sealed_512b_disjoint(
    sealed_512b_ids: Sequence[str],
    *,
    train_fit_ids: Sequence[str],
    dev_select_ids: Sequence[str],
    dev_calib_ids: Sequence[str],
    verify_512_ids: Sequence[str],
    sealed_512_ids: Sequence[str],
) -> None:
    """Hard runtime disjointness assertion for `sealed_512b` against all five prior sets."""
    assert_sealed_cohort_disjoint(
        sealed_512b_ids,
        train_fit_ids=train_fit_ids,
        dev_select_ids=dev_select_ids,
        dev_calib_ids=dev_calib_ids,
        verify_512_ids=verify_512_ids,
    )
    overlap_512 = set(sealed_512b_ids) & set(sealed_512_ids)
    if overlap_512:
        raise ValueError(
            f"sealed_512b overlaps sealed_512 by {len(overlap_512)} IDs (sample: {sorted(overlap_512)[:5]})"
        )


def build_stage75_sealed_512b_ids(
    *,
    cohort_json: Path,
    sub01_s5_neuro_cache_json: Path,
    split_seed: int = 20260501,
    n_sealed: int = 512,
    n_grid: int = 12,
) -> dict[str, Any]:
    """Deterministic `sealed_512b` cohort drawn from the remaining ~1,901 untouched
    candidates (`shared_val_s1 ∩ dev_eval` minus `verify_512` and `sealed_512`).
    """
    splits = reconstruct_canonical_stage71_splits(
        Path(sub01_s5_neuro_cache_json), split_seed=int(split_seed)
    )
    vpack = build_stage68_verify_512_ids(
        cohort_json=Path(cohort_json),
        sub01_s5_neuro_cache_json=Path(sub01_s5_neuro_cache_json),
        split_seed=int(split_seed),
    )
    s512_pack = build_stage73_sealed_512_ids(
        cohort_json=Path(cohort_json),
        sub01_s5_neuro_cache_json=Path(sub01_s5_neuro_cache_json),
        split_seed=int(split_seed),
    )

    dev_eval_set = set(splits["dev_eval_ids"])
    forbidden = (
        set(splits["train_fit_ids"])
        | set(splits["dev_select_ids"])
        | set(splits["dev_calib_ids"])
        | set(vpack["verify_512_ids"])
        | set(s512_pack["sealed_512_ids"])
    )
    candidate_pool = sorted(
        i for i in vpack["shared_val_s1"] if i in dev_eval_set and i not in forbidden
    )
    if len(candidate_pool) < int(n_sealed):
        raise ValueError(
            f"Candidate pool too small for sealed_512b (n_sealed={n_sealed}): only {len(candidate_pool)} images"
        )

    rng = np.random.default_rng(
        deterministic_seed("stage7_5_sealed_512b", base_seed=int(split_seed))
    )
    pick = sorted(rng.choice(len(candidate_pool), size=int(n_sealed), replace=False).tolist())
    sealed_512b_ids = [candidate_pool[i] for i in pick]

    assert_sealed_512b_disjoint(
        sealed_512b_ids,
        train_fit_ids=splits["train_fit_ids"],
        dev_select_ids=splits["dev_select_ids"],
        dev_calib_ids=splits["dev_calib_ids"],
        verify_512_ids=vpack["verify_512_ids"],
        sealed_512_ids=s512_pack["sealed_512_ids"],
    )

    n_g = min(int(n_grid), len(sealed_512b_ids))
    rng_g = np.random.default_rng(
        deterministic_seed("stage7_5_sealed_cohort_12b", base_seed=int(split_seed))
    )
    g_pick = sorted(rng_g.choice(len(sealed_512b_ids), size=n_g, replace=False).tolist())
    sealed_cohort_12b_ids = [sealed_512b_ids[i] for i in g_pick]

    return {
        "schema": "stage7_5_sealed_512b_v1",
        "split_seed": int(split_seed),
        "candidate_pool_n": len(candidate_pool),
        "candidate_pool_digest": digest(candidate_pool),
        "sealed_512b_ids": sealed_512b_ids,
        "sealed_cohort_12b_ids": sealed_cohort_12b_ids,
        "counts": {
            "candidate_pool": len(candidate_pool),
            "sealed_512b": len(sealed_512b_ids),
            "sealed_cohort_12b": len(sealed_cohort_12b_ids),
        },
        "digests": {
            "sealed_512b": digest(sealed_512b_ids),
            "sealed_cohort_12b": digest(sealed_cohort_12b_ids),
            "verify_512_excluded": vpack["digests"]["verify_512"],
            "sealed_512_excluded": s512_pack["digests"]["sealed_512"],
        },
        "disjointness_verified": True,
    }


# ---------------------------------------------------------------------------
# 2. MLP mapper (768 -> 1024 -> 12288, GELU, dropout 0.1)
# ---------------------------------------------------------------------------


class _MLPNet(nn.Module):
    def __init__(self, in_dim: int = 768, hidden_dim: int = 1024, out_dim: int = 12288, dropout: float = 0.1) -> None:
        super().__init__()
        self.fc1 = nn.Linear(int(in_dim), int(hidden_dim))
        self.act = nn.GELU()
        self.drop = nn.Dropout(float(dropout))
        self.fc2 = nn.Linear(int(hidden_dim), int(out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.drop(self.act(self.fc1(x))))


def _weighted_mean(t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    w_sum = torch.clamp(w.sum(), min=1e-12)
    return (t * w[:, None]).sum(dim=0, keepdim=True) / w_sum


def _weighted_mse(pred: torch.Tensor, target: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    per_row = (pred - target).pow(2).mean(dim=1)
    return (per_row * w).sum() / torch.clamp(w.sum(), min=1e-12)


def _split_global_and_spatial4(y_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Decompose `[B, 12288]` (= `[B, 16, 768]`) into `(global [B, 768], spatial4 [B, 16, 768])`."""
    y16 = y_flat.view(-1, 16, 768)
    g = y16.mean(dim=1)
    s4 = enforce_zero_spatial_mean(y16 - g[:, None, :])
    return g, s4


def _train_single_mlp(
    *,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    w_tr: torch.Tensor,
    x_val: torch.Tensor | None,
    y_val: torch.Tensor | None,
    w_val: torch.Tensor | None,
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
    dropout: float,
    lr: float,
    weight_decay: float,
    batch_size: int,
    max_epochs: int,
    patience: int,
    seed: int,
    device: torch.device,
) -> tuple[_MLPNet, torch.Tensor, torch.Tensor, int, float]:
    """Train one weighted-centered MLP with optional OOF early stopping."""
    torch.manual_seed(int(seed))
    x_tr_f = x_tr.float()
    y_tr_f = y_tr.float()
    w_tr_f = w_tr.float()

    x_mu = _weighted_mean(x_tr_f, w_tr_f)
    y_mu = _weighted_mean(y_tr_f, w_tr_f)

    x_tr_c = (x_tr_f - x_mu).to(device)
    y_tr_c = (y_tr_f - y_mu).to(device)
    w_tr_d = w_tr_f.to(device)

    has_val = x_val is not None and y_val is not None and w_val is not None and int(x_val.shape[0]) > 0
    if has_val:
        x_va_c = (x_val.float() - x_mu).to(device)
        y_va_c = (y_val.float() - y_mu).to(device)
        w_va_d = w_val.float().to(device)

    net = _MLPNet(in_dim=in_dim, hidden_dim=hidden_dim, out_dim=out_dim, dropout=dropout).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(max_epochs)), eta_min=float(lr) * 0.05)

    n_tr = int(x_tr_c.shape[0])
    bs = max(1, min(int(batch_size), n_tr))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    best_loss = float("inf")
    best_epoch = 1
    best_state: dict[str, torch.Tensor] | None = None
    no_imp = 0

    for ep in range(1, int(max_epochs) + 1):
        net.train()
        perm = torch.randperm(n_tr, generator=gen)
        for start in range(0, n_tr, bs):
            idx = perm[start : start + bs].to(device)
            opt.zero_grad(set_to_none=True)
            pred = net(x_tr_c[idx])
            loss = _weighted_mse(pred, y_tr_c[idx], w_tr_d[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()

        if has_val:
            net.eval()
            with torch.no_grad():
                va_pred = net(x_va_c)
                va_loss = float(_weighted_mse(va_pred, y_va_c, w_va_d).item())
            if va_loss < best_loss - 1e-6:
                best_loss = va_loss
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= int(patience):
                    break
        else:
            best_epoch = ep

    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    return net.cpu(), x_mu.cpu(), y_mu.cpu(), int(best_epoch), float(best_loss)


class MLPBaseMapper:
    """Drop-in replacement for `GlobalToSpatialBaseMapper`:
        predicted_semantic [B, 768] -> MLP (768 -> 1024 -> 12288)
                                    -> Native Base L12 global [B, 768] + spatial 4x4 [B, 16, 768]
                                    -> Native Base L12 [B, 768, 16, 16]
    """

    def __init__(
        self,
        *,
        net: _MLPNet,
        x_mean: torch.Tensor,
        y_mean: torch.Tensor,
        train_position_mean: torch.Tensor,
        metadata: Mapping[str, Any],
    ) -> None:
        self.net = net.float().cpu().eval()
        self.x_mean = x_mean.float().cpu()
        self.y_mean = y_mean.float().cpu()
        self.train_position_mean = train_position_mean.float().cpu()
        self.metadata = dict(metadata)

    @property
    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.net.parameters()))

    @classmethod
    def fit_oof(
        cls,
        *,
        pred_sem_train: torch.Tensor,
        train_image_ids: Sequence[str],
        y_l12_global_train: torch.Tensor,
        y_l12_spatial4_train: torch.Tensor,
        train_position_mean: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
        hidden_dim: int = 1024,
        dropout: float = 0.1,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        batch_size: int = 256,
        max_epochs: int = 80,
        patience: int = 10,
        n_oof_folds: int = 5,
        seed: int = 33,
        device: torch.device | str = "cuda",
    ) -> tuple["MLPBaseMapper", dict[str, Any]]:
        """Image-grouped OOF training with inverse-subject-frequency weighting,
        weighted centering, OOF early stopping, and OOF amplitude calibration.
        """
        dev = torch.device(device)
        n_rows = int(pred_sem_train.shape[0])
        in_dim = int(pred_sem_train.shape[1])
        out_dim = 16 * 768

        if sample_weights is None:
            w_all, weight_report = inverse_subject_image_weights(train_image_ids)
            w_all = w_all.float().cpu()
        else:
            w_all = sample_weights.detach().float().cpu().reshape(-1)
            if int(w_all.shape[0]) != n_rows:
                raise ValueError(f"sample_weights len {w_all.shape[0]} != n_rows {n_rows}")
            w_sum = float(w_all.sum().item())
            w_sq = float((w_all * w_all).sum().item())
            weight_report = {
                "weighted_fit": True,
                "n_unique_images": int(len(set(str(i) for i in train_image_ids))),
                "n_observations": int(n_rows),
                "effective_sample_size": float((w_sum * w_sum) / max(w_sq, 1e-12)),
            }

        # Combined target [N, 12288] = global[:, None, :] + spatial4
        y_g = y_l12_global_train.detach().float().cpu()
        y_s = enforce_zero_spatial_mean(y_l12_spatial4_train.detach().float().cpu())
        y_full = (y_g[:, None, :] + y_s).reshape(n_rows, out_dim)
        x_all = pred_sem_train.detach().float().cpu()

        folds = build_image_grouped_folds(train_image_ids, n_folds=int(n_oof_folds), seed=int(seed))
        g_oof = torch.zeros_like(y_g)
        s_oof = torch.zeros_like(y_s)
        fold_best_epochs: list[int] = []
        fold_val_losses: list[float] = []

        for k in range(len(folds)):
            va_idx = folds[k]
            tr_idx = np.concatenate([folds[j] for j in range(len(folds)) if j != k])
            tr_t = torch.from_numpy(tr_idx)
            va_t = torch.from_numpy(va_idx)
            net_k, x_mu_k, y_mu_k, best_ep_k, va_loss_k = _train_single_mlp(
                x_tr=x_all[tr_t], y_tr=y_full[tr_t], w_tr=w_all[tr_t],
                x_val=x_all[va_t], y_val=y_full[va_t], w_val=w_all[va_t],
                in_dim=in_dim, hidden_dim=int(hidden_dim), out_dim=out_dim, dropout=float(dropout),
                lr=float(lr), weight_decay=float(weight_decay), batch_size=int(batch_size),
                max_epochs=int(max_epochs), patience=int(patience),
                seed=int(seed) + 101 * (k + 1), device=dev,
            )
            with torch.no_grad():
                pred_va = net_k(x_all[va_t] - x_mu_k) + y_mu_k
            gk, sk = _split_global_and_spatial4(pred_va)
            g_oof[va_t] = gk
            s_oof[va_t] = sk
            fold_best_epochs.append(int(best_ep_k))
            fold_val_losses.append(float(va_loss_k))

        amp_stats = fit_amplitude_scales_from_oof(y_g, g_oof, y_s, s_oof)
        amp_stats["amplitude_oof_provenance"] = "image_grouped_oof_mlp"
        amp_stats["oof_global_pred_rms"] = rms_distribution_stats(g_oof)

        # Deployment refit on full mapper_holdout for median OOF best epoch
        refit_epochs = max(1, int(round(float(np.median(fold_best_epochs)))))
        net_full, x_mu_full, y_mu_full, _, _ = _train_single_mlp(
            x_tr=x_all, y_tr=y_full, w_tr=w_all,
            x_val=None, y_val=None, w_val=None,
            in_dim=in_dim, hidden_dim=int(hidden_dim), out_dim=out_dim, dropout=float(dropout),
            lr=float(lr), weight_decay=float(weight_decay), batch_size=int(batch_size),
            max_epochs=refit_epochs, patience=refit_epochs + 1,
            seed=int(seed) + 999, device=dev,
        )

        # OOF centered cosine diagnostics
        g_mu = _weighted_mean(y_g, w_all)
        oof_g_cos = float(F.cosine_similarity(g_oof - g_mu, y_g - g_mu, dim=1, eps=1e-8).mean().item())
        oof_s_cos = float(F.cosine_similarity(s_oof.flatten(1), y_s.flatten(1), dim=1, eps=1e-8).mean().item())

        meta = {
            "schema": "stage7_5_mlp_mapper_v1",
            "in_dim": int(in_dim),
            "hidden_dim": int(hidden_dim),
            "out_dim": int(out_dim),
            "dropout": float(dropout),
            "n_params": int(sum(p.numel() for p in net_full.parameters())),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "batch_size": int(batch_size),
            "max_epochs": int(max_epochs),
            "patience": int(patience),
            "n_oof_folds": int(n_oof_folds),
            "fold_best_epochs": fold_best_epochs,
            "fold_val_losses": fold_val_losses,
            "refit_epochs": int(refit_epochs),
            "oof_global_centered_cosine": oof_g_cos,
            "oof_spatial_4x4_cosine": oof_s_cos,
            "n_train_rows": int(n_rows),
            "n_unique_images": int(weight_report.get("n_unique_images", len(set(str(i) for i in train_image_ids)))),
            "weight_report": weight_report,
            "amplitude_calibration": amp_stats,
        }
        mapper = cls(
            net=net_full,
            x_mean=x_mu_full,
            y_mean=y_mu_full,
            train_position_mean=train_position_mean,
            metadata=meta,
        )
        return mapper, meta

    @torch.no_grad()
    def predict_components(self, pred_sem: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = pred_sem.detach().float().cpu()
        y_hat = self.net(x - self.x_mean) + self.y_mean
        return _split_global_and_spatial4(y_hat)

    @torch.no_grad()
    def predict_native_latent(
        self,
        pred_sem: torch.Tensor,
        *,
        global_scale: float = 1.0,
        spatial_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g_nat, s4 = self.predict_components(pred_sem)
        z = reconstruct_native_base_latent(
            g_nat, s4, self.train_position_mean,
            global_scale=float(global_scale), spatial_scale=float(spatial_scale),
        )
        return z, g_nat, s4

    def save(self, path_prefix: Path) -> dict[str, str]:
        prefix = Path(path_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        st_path = prefix.with_suffix(".safetensors")
        meta_path = prefix.with_suffix(".json")
        tensors = {
            f"net.{k}": v.detach().float().cpu().contiguous()
            for k, v in self.net.state_dict().items()
        }
        tensors["x_mean"] = self.x_mean.contiguous()
        tensors["y_mean"] = self.y_mean.contiguous()
        tensors["train_position_mean"] = self.train_position_mean.contiguous()
        with atomic_path(st_path) as tmp:
            save_safetensors_pt(tensors, str(tmp))
        st_sha = sha256_file(st_path)
        payload = {**self.metadata, "safetensors_path": str(st_path), "safetensors_sha256": st_sha}
        write_json(meta_path, payload)
        return {"safetensors_path": str(st_path), "meta_path": str(meta_path), "safetensors_sha256": st_sha}

    @classmethod
    def load(cls, path_prefix: Path) -> "MLPBaseMapper":
        prefix = Path(path_prefix)
        st_path = prefix.with_suffix(".safetensors")
        meta_path = prefix.with_suffix(".json")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("safetensors_sha256") and meta["safetensors_sha256"] != sha256_file(st_path):
            raise ValueError(f"MLP mapper checkpoint SHA mismatch for {st_path}")
        d = load_safetensors_pt(str(st_path), device="cpu")
        net = _MLPNet(
            in_dim=int(meta["in_dim"]),
            hidden_dim=int(meta["hidden_dim"]),
            out_dim=int(meta["out_dim"]),
            dropout=float(meta["dropout"]),
        )
        net.load_state_dict({k[4:]: v for k, v in d.items() if k.startswith("net.")})
        return cls(
            net=net,
            x_mean=d["x_mean"],
            y_mean=d["y_mean"],
            train_position_mean=d["train_position_mean"],
            metadata=meta,
        )


# ---------------------------------------------------------------------------
# 3. Ceiling gate & adoption rule
# ---------------------------------------------------------------------------


def evaluate_global_only_ceiling_gate(
    global_only_convnext_2way: float,
    *,
    hard_stop_threshold: float = 0.75,
    sufficient_threshold: float = 0.90,
) -> dict[str, Any]:
    """Pre-registered Stage 7.5 ceiling gate on `dev_calib-128`.
    Abort if global-only ceiling < 0.75.
    """
    c2w = float(global_only_convnext_2way)
    if c2w >= float(sufficient_threshold):
        tier = "proceed_as_designed"
        proceed = True
    elif c2w >= float(hard_stop_threshold):
        tier = "proceed_with_ceiling_caveat"
        proceed = True
    else:
        tier = "stop_ceiling_too_low"
        proceed = False
    return {
        "global_only_ceiling_convnext_2way": c2w,
        "tier": tier,
        "proceed_to_sealed_512b": proceed,
        "stop_before_sealed": not proceed,
        "thresholds": {
            "hard_stop": float(hard_stop_threshold),
            "sufficient": float(sufficient_threshold),
        },
    }


def decide_mlp_mapper_adoption(
    *,
    baseline_first_c2w: float,
    mlp_first_c2w: float,
    baseline_first_pix: float,
    mlp_first_pix: float,
    baseline_first_ssim: float,
    mlp_first_ssim: float,
    delta_first_c2w_ci: Mapping[str, Any],
    min_c2w_gain: float = 0.01,
    max_pix_drop: float = 0.015,
    max_ssim_drop: float = 0.015,
) -> dict[str, Any]:
    """Pre-registered Stage 7.5 adoption rule:

    Adopt if `sealed_512b` ConvNeXt first-trial locked improves > 1 pt over Stage 7.2 locked
    (paired 95% CI excluding 0) and pixel residual / SSIM do not drop materially.
    If ConvNeXt improves > 1 pt (CI excl 0) but pixel metrics drop, adopt WITH an explicit
    caveat (do not revert on SSIM alone).
    """
    if "ci_low" not in delta_first_c2w_ci or "ci_high" not in delta_first_c2w_ci:
        raise KeyError("delta_first_c2w_ci must contain 'ci_low' and 'ci_high'")

    d_c2w = float(mlp_first_c2w - baseline_first_c2w)
    d_pix = float(mlp_first_pix - baseline_first_pix)
    d_ssim = float(mlp_first_ssim - baseline_first_ssim)
    ci_lo = float(delta_first_c2w_ci["ci_low"])
    ci_hi = float(delta_first_c2w_ci["ci_high"])

    ci_excl_zero = bool(ci_lo > 0.0)
    c2w_passes = bool(d_c2w > float(min_c2w_gain) and ci_excl_zero)
    pix_ok = bool(d_pix >= -float(max_pix_drop) and d_ssim >= -float(max_ssim_drop))

    if c2w_passes and pix_ok:
        adopt = True
        verdict = "adopt_mlp_mapper"
    elif c2w_passes and not pix_ok:
        adopt = True
        verdict = "adopt_mlp_mapper_with_pixel_caveat"
    elif d_c2w > 0.0:
        adopt = False
        verdict = "positive_but_threshold_or_ci_unmet"
    else:
        adopt = False
        verdict = "reject_mlp_mapper_fallback_to_encoder_pretraining"

    return {
        "adopt_mlp_mapper": adopt,
        "verdict": verdict,
        "delta_first_locked_convnext_2way": d_c2w,
        "delta_first_c2w_ci_low": ci_lo,
        "delta_first_c2w_ci_high": ci_hi,
        "delta_first_locked_pixel_residual_r": d_pix,
        "delta_first_locked_ssim": d_ssim,
        "checks": {
            "c2w_gt_1pt_and_ci_excl_zero": c2w_passes,
            "pixel_and_ssim_guard_ok": pix_ok,
        },
        "thresholds": {
            "min_c2w_gain": float(min_c2w_gain),
            "max_pix_drop": float(max_pix_drop),
            "max_ssim_drop": float(max_ssim_drop),
        },
    }
