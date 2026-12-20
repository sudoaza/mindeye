"""Stage 7.6 — 7.6a Masked EEG pretraining + 7.6b Multi-layer dual-depth heads on `sealed_512c`.

7.6a: MindAlign-style masked EEG reconstruction (time-sample masking, ratio=0.40,
      strictly on `train_fit` trials, 95/5 image-grouped early-stopping split).
      Decoder is discarded after pretraining; UBM + LoRA + AttentivePool weights
      are transferred into the Stage 7.2 head set and evaluated on `dev_select`
      (diagnostic only; never touches `sealed_512c`).

7.6b: Option A multi-depth head set (`l12_global` + `l12_spatial` primary -> decoder;
      `l06_global` + `l06_spatial` auxiliary at locked weight 0.15; `clip_vith` at
      lambda=0.25; `dino_ret`), initialized from 7.6a pretrained encoder if 7.6a
      improved `dev_select` else from Stage 7.2 locked encoder. Evaluated once on
      `sealed_512c` (disjoint from `train_fit`, `dev_select`, `dev_calib`,
      `verify_512`, `sealed_512`, and `sealed_512b`).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

from mindseye.stage7_1_unified_base import (
    build_stage68_verify_512_ids,
    deterministic_seed,
    digest,
    reconstruct_canonical_stage71_splits,
)
from mindseye.stage7_3_bottleneck import build_stage73_sealed_512_ids
from mindseye.stage7_5_mlp_mapper import (
    assert_sealed_512b_disjoint,
    build_stage75_sealed_512b_ids,
)


# ---------------------------------------------------------------------------
# 1. `sealed_512c` cohort (6-way disjointness)
# ---------------------------------------------------------------------------


def assert_sealed_512c_disjoint(
    sealed_512c_ids: Sequence[str],
    *,
    train_fit_ids: Sequence[str],
    dev_select_ids: Sequence[str],
    dev_calib_ids: Sequence[str],
    verify_512_ids: Sequence[str],
    sealed_512_ids: Sequence[str],
    sealed_512b_ids: Sequence[str],
) -> None:
    """Hard runtime disjointness assertion for `sealed_512c` against all six prior sets."""
    assert_sealed_512b_disjoint(
        sealed_512c_ids,
        train_fit_ids=train_fit_ids,
        dev_select_ids=dev_select_ids,
        dev_calib_ids=dev_calib_ids,
        verify_512_ids=verify_512_ids,
        sealed_512_ids=sealed_512_ids,
    )
    overlap_512b = set(sealed_512c_ids) & set(sealed_512b_ids)
    if overlap_512b:
        raise ValueError(
            f"sealed_512c overlaps sealed_512b by {len(overlap_512b)} IDs (sample: {sorted(overlap_512b)[:5]})"
        )


def build_stage76_sealed_512c_ids(
    *,
    cohort_json: Path,
    sub01_s5_neuro_cache_json: Path,
    split_seed: int = 20260501,
    n_sealed: int = 512,
    n_grid: int = 12,
) -> dict[str, Any]:
    """Deterministic `sealed_512c` cohort drawn from the remaining ~1,389 untouched
    candidates (`shared_val_s1 ∩ dev_eval` minus `verify_512`, `sealed_512`, `sealed_512b`).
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
    s512b_pack = build_stage75_sealed_512b_ids(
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
        | set(s512b_pack["sealed_512b_ids"])
    )
    candidate_pool = sorted(
        i for i in vpack["shared_val_s1"] if i in dev_eval_set and i not in forbidden
    )
    if len(candidate_pool) < int(n_sealed):
        raise ValueError(
            f"Candidate pool too small for sealed_512c (n_sealed={n_sealed}): only {len(candidate_pool)} images"
        )

    rng = np.random.default_rng(
        deterministic_seed("stage7_6_sealed_512c", base_seed=int(split_seed))
    )
    pick = sorted(rng.choice(len(candidate_pool), size=int(n_sealed), replace=False).tolist())
    sealed_512c_ids = [candidate_pool[i] for i in pick]

    assert_sealed_512c_disjoint(
        sealed_512c_ids,
        train_fit_ids=splits["train_fit_ids"],
        dev_select_ids=splits["dev_select_ids"],
        dev_calib_ids=splits["dev_calib_ids"],
        verify_512_ids=vpack["verify_512_ids"],
        sealed_512_ids=s512_pack["sealed_512_ids"],
        sealed_512b_ids=s512b_pack["sealed_512b_ids"],
    )

    n_g = min(int(n_grid), len(sealed_512c_ids))
    rng_g = np.random.default_rng(
        deterministic_seed("stage7_6_sealed_cohort_12c", base_seed=int(split_seed))
    )
    g_pick = sorted(rng_g.choice(len(sealed_512c_ids), size=n_g, replace=False).tolist())
    sealed_cohort_12c_ids = [sealed_512c_ids[i] for i in g_pick]

    return {
        "schema": "stage7_6_sealed_512c_v1",
        "split_seed": int(split_seed),
        "candidate_pool_n": len(candidate_pool),
        "remaining_after_512c": len(candidate_pool) - len(sealed_512c_ids),
        "candidate_pool_digest": digest(candidate_pool),
        "sealed_512c_ids": sealed_512c_ids,
        "sealed_cohort_12c_ids": sealed_cohort_12c_ids,
        "counts": {
            "candidate_pool": len(candidate_pool),
            "sealed_512c": len(sealed_512c_ids),
            "sealed_cohort_12c": len(sealed_cohort_12c_ids),
            "remaining_untouched": len(candidate_pool) - len(sealed_512c_ids),
        },
        "digests": {
            "sealed_512c": digest(sealed_512c_ids),
            "sealed_cohort_12c": digest(sealed_cohort_12c_ids),
            "verify_512_excluded": vpack["digests"]["verify_512"],
            "sealed_512_excluded": s512_pack["digests"]["sealed_512"],
            "sealed_512b_excluded": s512b_pack["digests"]["sealed_512b"],
        },
        "disjointness_verified": True,
    }


def assert_sealed_512d_disjoint(
    sealed_512d_ids: Sequence[str],
    *,
    train_fit_ids: Sequence[str],
    dev_select_ids: Sequence[str],
    dev_calib_ids: Sequence[str],
    verify_512_ids: Sequence[str],
    sealed_512_ids: Sequence[str],
    sealed_512b_ids: Sequence[str],
    sealed_512c_ids: Sequence[str],
) -> None:
    """Strict 7-way disjointness assertion for `sealed_512d`."""
    assert_sealed_512c_disjoint(
        sealed_512d_ids,
        train_fit_ids=train_fit_ids,
        dev_select_ids=dev_select_ids,
        dev_calib_ids=dev_calib_ids,
        verify_512_ids=verify_512_ids,
        sealed_512_ids=sealed_512_ids,
        sealed_512b_ids=sealed_512b_ids,
    )
    overlap_512c = set(str(i) for i in sealed_512d_ids) & set(str(i) for i in sealed_512c_ids)
    if overlap_512c:
        raise ValueError(
            f"sealed_512d overlaps sealed_512c by {len(overlap_512c)} IDs (sample: {sorted(overlap_512c)[:5]})"
        )


def build_stage76b_repair_sealed_512d_ids(
    *,
    cohort_json: Path,
    sub01_s5_neuro_cache_json: Path,
    split_seed: int = 20260501,
    n_sealed: int = 512,
    n_grid: int = 12,
) -> dict[str, Any]:
    """Deterministic `sealed_512d` cohort drawn from the remaining 877 untouched
    candidates (`shared_val_s1 ∩ dev_eval` minus `verify_512`, `sealed_512`,
    `sealed_512b`, `sealed_512c`). Leaves 365 untouched candidates.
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
    s512b_pack = build_stage75_sealed_512b_ids(
        cohort_json=Path(cohort_json),
        sub01_s5_neuro_cache_json=Path(sub01_s5_neuro_cache_json),
        split_seed=int(split_seed),
    )
    s512c_pack = build_stage76_sealed_512c_ids(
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
        | set(s512b_pack["sealed_512b_ids"])
        | set(s512c_pack["sealed_512c_ids"])
    )
    candidate_pool = sorted(
        i for i in vpack["shared_val_s1"] if i in dev_eval_set and i not in forbidden
    )
    if len(candidate_pool) < int(n_sealed):
        raise ValueError(
            f"Candidate pool too small for sealed_512d (n_sealed={n_sealed}): only {len(candidate_pool)} images"
        )

    rng = np.random.default_rng(
        deterministic_seed("stage7_6b_repair_sealed_512d", base_seed=int(split_seed))
    )
    pick = sorted(rng.choice(len(candidate_pool), size=int(n_sealed), replace=False).tolist())
    sealed_512d_ids = [candidate_pool[i] for i in pick]

    assert_sealed_512d_disjoint(
        sealed_512d_ids,
        train_fit_ids=splits["train_fit_ids"],
        dev_select_ids=splits["dev_select_ids"],
        dev_calib_ids=splits["dev_calib_ids"],
        verify_512_ids=vpack["verify_512_ids"],
        sealed_512_ids=s512_pack["sealed_512_ids"],
        sealed_512b_ids=s512b_pack["sealed_512b_ids"],
        sealed_512c_ids=s512c_pack["sealed_512c_ids"],
    )

    n_g = min(int(n_grid), len(sealed_512d_ids))
    rng_g = np.random.default_rng(
        deterministic_seed("stage7_6b_repair_sealed_cohort_12d", base_seed=int(split_seed))
    )
    g_pick = sorted(rng_g.choice(len(sealed_512d_ids), size=n_g, replace=False).tolist())
    sealed_cohort_12d_ids = [sealed_512d_ids[i] for i in g_pick]

    return {
        "schema": "stage7_6b_repair_sealed_512d_v1",
        "split_seed": int(split_seed),
        "candidate_pool_n": len(candidate_pool),
        "remaining_after_512d": len(candidate_pool) - len(sealed_512d_ids),
        "candidate_pool_digest": digest(candidate_pool),
        "sealed_512d_ids": sealed_512d_ids,
        "sealed_cohort_12d_ids": sealed_cohort_12d_ids,
        "counts": {
            "candidate_pool": len(candidate_pool),
            "sealed_512d": len(sealed_512d_ids),
            "sealed_cohort_12d": len(sealed_cohort_12d_ids),
            "remaining_untouched": len(candidate_pool) - len(sealed_512d_ids),
        },
        "digests": {
            "sealed_512d": digest(sealed_512d_ids),
            "sealed_cohort_12d": digest(sealed_cohort_12d_ids),
            "verify_512_excluded": vpack["digests"]["verify_512"],
            "sealed_512_excluded": s512_pack["digests"]["sealed_512"],
            "sealed_512b_excluded": s512b_pack["digests"]["sealed_512b"],
            "sealed_512c_excluded": s512c_pack["digests"]["sealed_512c"],
        },
        "disjointness_verified": True,
    }


def select_stage76b_repair_checkpoint(
    c2_history: Sequence[Mapping[str, Any]],
    *,
    global_2way_guard: float = 0.02,
    clip_vith_guard: float = 0.01,
) -> dict[str, Any]:
    """Pre-registered `dev_select` checkpoint selector for Stage 7.6b-repair.

    Strictly restricted to TRAINABLE-ENCODER (`lora_trainable=True`) C2 epochs:
    - Raises `ValueError` if any candidate row does not have `lora_trainable is True`
      (prevents accidentally selecting a frozen-encoder warmup/C1 checkpoint).
    - Requires `dev_select_single_std_pairwise_2way`,
      `dev_select_single_native_centered_cosine`,
      `dev_select_single_spatial_centered_cosine`, and
      `dev_select_single_clip_vith_std_pairwise_2way` on every row.
    - Keeps epochs within `global_2way_guard` of best C2 global 2-way AND (if non-empty)
      within `clip_vith_guard` of best C2 CLIP ViT-H 2-way.
    - Maximizes combined L12 latent cosine (`g_cos + s_cos`, 1:1 mirror of w_g=0.5, w_s12=0.5).
    """
    if not c2_history:
        raise ValueError("c2_history must be non-empty")
    required = (
        "dev_select_single_std_pairwise_2way",
        "dev_select_single_native_centered_cosine",
        "dev_select_single_spatial_centered_cosine",
        "dev_select_single_clip_vith_std_pairwise_2way",
    )
    rows: list[dict[str, Any]] = []
    for r in c2_history:
        if r.get("lora_trainable") is not True:
            raise ValueError(
                f"Stage 7.6b-repair selection refuses non-trainable-encoder row: "
                f"stage={r.get('stage')} epoch={r.get('epoch')} lora_trainable={r.get('lora_trainable')}"
            )
        for k in required:
            if k not in r or r[k] is None:
                raise KeyError(f"c2_history row missing required key {k!r}: stage={r.get('stage')} ep={r.get('epoch')}")
        row = dict(r)
        row["dev_select_combined_l12_cosine"] = (
            float(row["dev_select_single_native_centered_cosine"])
            + float(row["dev_select_single_spatial_centered_cosine"])
        )
        rows.append(row)

    best_g2w = max(float(r["dev_select_single_std_pairwise_2way"]) for r in rows)
    best_clip = max(float(r["dev_select_single_clip_vith_std_pairwise_2way"]) for r in rows)

    g_elig = [r for r in rows if float(r["dev_select_single_std_pairwise_2way"]) >= best_g2w - float(global_2way_guard)]
    both_elig = [
        r for r in g_elig
        if float(r["dev_select_single_clip_vith_std_pairwise_2way"]) >= best_clip - float(clip_vith_guard)
    ]
    pool = both_elig if both_elig else g_elig
    selected = max(pool, key=lambda r: float(r["dev_select_combined_l12_cosine"]))
    return {
        "selected_row": selected,
        "best_global_2way": best_g2w,
        "best_clip_vith_2way": best_clip,
        "clip_guard_applied": bool(both_elig),
        "n_candidates": len(rows),
        "n_eligible": len(pool),
        "guards": {"global_2way_guard": float(global_2way_guard), "clip_vith_guard": float(clip_vith_guard)},
    }


# ---------------------------------------------------------------------------
# 2. Stage 7.6a — MindAlign-style masked EEG pretraining (EEG-only, train_fit)
# ---------------------------------------------------------------------------


def split_train_fit_for_pretrain(
    train_fit_ids: Sequence[str],
    *,
    val_fraction: float = 0.05,
    seed: int = 33,
) -> tuple[list[str], list[str]]:
    """Image-grouped 95/5 split strictly inside `train_fit` for masked-EEG early stopping."""
    unique_ids = sorted({str(i) for i in train_fit_ids})
    if len(unique_ids) < 2:
        raise ValueError("Need at least 2 unique train_fit_ids for pretrain split")
    rng = np.random.default_rng(deterministic_seed("stage7_6a_pretrain_val", base_seed=int(seed)))
    n_val = max(1, int(round(len(unique_ids) * float(val_fraction))))
    val_idx = set(rng.choice(len(unique_ids), size=n_val, replace=False).tolist())
    val_ids = [unique_ids[i] for i in range(len(unique_ids)) if i in val_idx]
    tr_ids = [unique_ids[i] for i in range(len(unique_ids)) if i not in val_idx]
    return tr_ids, val_ids


def sample_time_mask(
    batch_size: int,
    n_times: int,
    *,
    mask_ratio: float = 0.40,
    generator: torch.Generator | None = None,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Return boolean mask `[B, 1, T]` masking exactly `round(mask_ratio * T)` time
    samples per trial (broadcast across channels so electrode identity is preserved).
    """
    if not (0.0 < float(mask_ratio) < 1.0):
        raise ValueError(f"mask_ratio must be in (0, 1), got {mask_ratio}")
    n_mask = max(1, min(int(n_times) - 1, int(round(float(mask_ratio) * int(n_times)))))
    scores = torch.rand((int(batch_size), int(n_times)), generator=generator)
    topk_idx = torch.topk(scores, k=n_mask, dim=1, largest=False).indices
    mask = torch.zeros((int(batch_size), int(n_times)), dtype=torch.bool)
    mask.scatter_(1, topk_idx, True)
    return mask.unsqueeze(1).to(device)


class MaskedEEGReconstructor(nn.Module):
    """Lightweight reconstruction head for Stage 7.6a (DISCARDED after pretraining).

    Reads both per-token encoder outputs `[B, n_ch * n_tm, d_model]` and the
    `AttentivePool` output `[B, d_model]` so gradients train UBM + LoRA + AttentivePool.
    """

    def __init__(
        self,
        *,
        n_channels: int,
        n_times_tokens: int,
        n_eeg_samples: int,
        d_model: int = 768,
        d_dec: int = 128,
    ) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.n_times_tokens = int(n_times_tokens)
        self.n_eeg_samples = int(n_eeg_samples)
        self.tok_proj = nn.Linear(int(d_model), int(d_dec))
        self.pool_proj = nn.Linear(int(d_model), int(d_dec))
        self.norm = nn.LayerNorm(int(d_dec))
        self.act = nn.GELU()
        self.out_proj = nn.Linear(int(n_times_tokens) * int(d_dec), int(n_eeg_samples))

    def forward(self, tokens: torch.Tensor, pooled: torch.Tensor) -> torch.Tensor:
        b = int(tokens.shape[0])
        tok4 = tokens.reshape(b, self.n_channels, self.n_times_tokens, -1)
        h = self.tok_proj(tok4) + self.pool_proj(pooled)[:, None, None, :]
        h = self.act(self.norm(h))
        h_flat = h.reshape(b, self.n_channels, -1)
        return self.out_proj(h_flat)  # [B, C, T]


def masked_eeg_mse_loss(
    x_hat: torch.Tensor,
    x_true: torch.Tensor,
    time_mask: torch.Tensor,
) -> torch.Tensor:
    """MSE computed strictly on masked time positions (`time_mask` `[B, 1, T]`)."""
    m = time_mask.expand_as(x_true).to(dtype=x_hat.dtype)
    denom = torch.clamp(m.sum(), min=1.0)
    return ((x_hat - x_true).pow(2) * m).sum() / denom


def decide_76a_use_pretrained(
    *,
    pretrain_dev_2way: float,
    baseline_dev_2way: float,
    pretrain_dev_cos: float,
    baseline_dev_cos: float,
    min_2way_gain: float = 0.002,
    min_cos_gain: float = 0.003,
) -> dict[str, Any]:
    """Diagnostic gate on `dev_select`: use 7.6a pretrained encoder in 7.6b only if it
    improves over Stage 7.2 locked on `dev_select`; otherwise run 7.6b from Stage 7.2 encoder.
    """
    d_2w = float(pretrain_dev_2way - baseline_dev_2way)
    d_cos = float(pretrain_dev_cos - baseline_dev_cos)
    use_pre = bool(d_2w >= float(min_2way_gain) or d_cos >= float(min_cos_gain))
    return {
        "use_pretrained_encoder": use_pre,
        "delta_dev_select_2way": d_2w,
        "delta_dev_select_native_cos": d_cos,
        "thresholds": {"min_2way_gain": float(min_2way_gain), "min_cos_gain": float(min_cos_gain)},
        "reason": (
            "7.6a improved dev_select -> run 7.6b WITH pretrained encoder"
            if use_pre
            else "7.6a flat/worse on dev_select -> run 7.6b WITHOUT pretrained encoder (from 7.2)"
        ),
    }


# ---------------------------------------------------------------------------
# 3. Stage 7.6b — Ceiling gate & adoption rule
# ---------------------------------------------------------------------------


def evaluate_stage76b_ceiling_gate(
    *,
    global_only_c2w: float,
    l12_spatial_only_c2w: float,
    l06_spatial_only_c2w: float,
    combined_c2w: float,
    hard_stop_threshold: float = 0.75,
    sufficient_threshold: float = 0.90,
) -> dict[str, Any]:
    """Pre-registered Stage 7.6b ceiling gate on `dev_calib-128`.
    Aborts before `sealed_512c` if `global_only_c2w < 0.75`.
    Reports global-only, L12 spatial-only, L06 spatial-only, and combined ceilings.
    """
    g = float(global_only_c2w)
    if g >= float(sufficient_threshold):
        tier = "proceed_as_designed"
        proceed = True
    elif g >= float(hard_stop_threshold):
        tier = "proceed_with_ceiling_caveat"
        proceed = True
    else:
        tier = "stop_ceiling_too_low"
        proceed = False
    return {
        "global_only_ceiling_convnext_2way": g,
        "l12_spatial_only_ceiling_convnext_2way": float(l12_spatial_only_c2w),
        "l06_spatial_only_ceiling_convnext_2way": float(l06_spatial_only_c2w),
        "combined_ceiling_convnext_2way": float(combined_c2w),
        "tier": tier,
        "proceed_to_sealed_512c": proceed,
        "stop_before_sealed": not proceed,
        "thresholds": {
            "hard_stop": float(hard_stop_threshold),
            "sufficient": float(sufficient_threshold),
        },
    }


def decide_stage76_adoption(
    *,
    baseline_first_c2w: float,
    stage76_first_c2w: float,
    baseline_first_pix: float,
    stage76_first_pix: float,
    baseline_first_ssim: float,
    stage76_first_ssim: float,
    baseline_clip_vith_2way: float | None,
    stage76_clip_vith_2way: float | None,
    delta_first_c2w_ci: Mapping[str, Any],
    min_c2w_gain: float = 0.01,
    max_clip_drop: float = 0.01,
    max_pix_drop: float = 0.015,
    max_ssim_drop: float = 0.015,
) -> dict[str, Any]:
    """Pre-registered Stage 7.6 adoption rule (strict on missing CLIP keys):

    Adopt if `sealed_512c` ConvNeXt first-trial locked improves > 1 pt over 7.2 locked
    (paired 95% CI excluding 0) AND CLIP ViT-H pair does not drop > 1 pt.
    If ConvNeXt + CLIP pass but pixel/SSIM drop > 0.015, adopt WITH explicit caveat.
    """
    if baseline_clip_vith_2way is None or stage76_clip_vith_2way is None:
        raise KeyError("Both baseline_clip_vith_2way and stage76_clip_vith_2way must be provided (non-None)")
    if "ci_low" not in delta_first_c2w_ci or "ci_high" not in delta_first_c2w_ci:
        raise KeyError("delta_first_c2w_ci must contain 'ci_low' and 'ci_high'")

    d_c2w = float(stage76_first_c2w - baseline_first_c2w)
    d_pix = float(stage76_first_pix - baseline_first_pix)
    d_ssim = float(stage76_first_ssim - baseline_first_ssim)
    d_clip = float(stage76_clip_vith_2way - baseline_clip_vith_2way)
    ci_lo = float(delta_first_c2w_ci["ci_low"])
    ci_hi = float(delta_first_c2w_ci["ci_high"])

    ci_excl_zero = bool(ci_lo > 0.0)
    c2w_passes = bool(d_c2w > float(min_c2w_gain) and ci_excl_zero)
    clip_passes = bool(d_clip >= -float(max_clip_drop))
    pix_ok = bool(d_pix >= -float(max_pix_drop) and d_ssim >= -float(max_ssim_drop))

    if c2w_passes and clip_passes and pix_ok:
        adopt = True
        verdict = "adopt_stage76"
    elif c2w_passes and clip_passes and not pix_ok:
        adopt = True
        verdict = "adopt_stage76_with_pixel_caveat"
    elif d_c2w > 0.0:
        adopt = False
        verdict = "positive_but_guard_or_threshold_unmet"
    else:
        adopt = False
        verdict = "reject_stage76_next_clip_decoding"

    return {
        "adopt_stage76": adopt,
        "verdict": verdict,
        "delta_first_locked_convnext_2way": d_c2w,
        "delta_first_c2w_ci_low": ci_lo,
        "delta_first_c2w_ci_high": ci_hi,
        "delta_clip_vith_single_2way": d_clip,
        "delta_first_locked_pixel_residual_r": d_pix,
        "delta_first_locked_ssim": d_ssim,
        "checks": {
            "c2w_gt_1pt_and_ci_excl_zero": c2w_passes,
            "clip_vith_guard_ok": clip_passes,
            "pixel_and_ssim_guard_ok": pix_ok,
        },
        "thresholds": {
            "min_c2w_gain": float(min_c2w_gain),
            "max_clip_drop": float(max_clip_drop),
            "max_pix_drop": float(max_pix_drop),
            "max_ssim_drop": float(max_ssim_drop),
        },
    }
