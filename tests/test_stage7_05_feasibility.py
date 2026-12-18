"""Offline CPU unit tests for Stage 7.05 (DiTwDDTHead, ICPlan partial ODE, dual-head, metrics, checkpoints)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_stage7_05_feasibility as s705
from mindseye.stage5_ubm import ClipLoss
from mindseye.stage6_1_dino import CanonicalDINOLoss
from mindseye.stage7_05_dit import (
    RAE_BASE_TIME_DIST_SHIFT,
    DiTwDDTHead,
    SharedAttentiveDualHead,
    _extract_dit_state_dict,
    apply_time_dist_shift,
    build_partial_refinement_t_grid,
    compute_effective_rank,
    evaluate_global_standardized_and_native,
    from_dit_normalized_latent,
    icplan_forward_noise,
    refine_latent_with_rae_dit,
    to_dit_normalized_latent,
)
from mindseye.stage7_predictability import SVDRidgeDesign


def _tiny_dit(in_ch: int = 16, grid: int = 4, num_classes: int = 10) -> DiTwDDTHead:
    return DiTwDDTHead(
        input_size=grid,
        patch_size=1,
        in_channels=in_ch,
        hidden_size=(32, 48),
        depth=(2, 1),
        num_heads=(4, 4),
        mlp_ratio=2.0,
        class_dropout_prob=0.1,
        num_classes=num_classes,
        use_qknorm=False,
        use_swiglu=True,
        use_rope=True,
        use_rmsnorm=True,
        wo_shift=False,
        use_pos_embed=True,
    )


def test_dit_ddt_forward_and_null_class_shape() -> None:
    model = _tiny_dit(in_ch=16, grid=4, num_classes=10).eval()
    x = torch.randn(3, 16, 4, 4)
    t = torch.tensor([0.1, 0.5, 0.9])
    y_null = torch.full((3,), 10, dtype=torch.long)  # null class index == num_classes
    with torch.no_grad():
        out = model(x, t, y_null)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()


def test_extract_dit_state_dict_priority_and_ddp_strip() -> None:
    t1 = torch.ones(2)
    t2 = torch.zeros(2)
    sd, src = _extract_dit_state_dict({"model": {"a": t2}, "ema": {"module.a": t1}})
    assert src == "ema"
    assert "a" in sd and torch.equal(sd["a"], t1)

    sd2, src2 = _extract_dit_state_dict({"module.w": t2})
    assert src2 == "flat"
    assert "w" in sd2


def test_icplan_forward_noise_and_shifted_schedule() -> None:
    z = torch.randn(4, 8, 4, 4)
    eps = torch.randn_like(z)
    assert torch.allclose(icplan_forward_noise(z, 0.0, eps), z)
    assert torch.allclose(icplan_forward_noise(z, 1.0, eps), eps)
    mid = icplan_forward_noise(z, 0.25, eps)
    assert torch.allclose(mid, 0.75 * z + 0.25 * eps)

    # Dimension shift monotonically maps [0, 1] -> [0, 1] with shift > 1 inflating small t
    t_raw = torch.tensor([0.0, 0.05, 0.10, 0.20, 0.35, 1.0])
    t_sh = apply_time_dist_shift(t_raw, shift=RAE_BASE_TIME_DIST_SHIFT)
    assert float(t_sh[0]) == pytest.approx(0.0, abs=1e-7)
    assert float(t_sh[-1]) == pytest.approx(1.0, abs=1e-6)
    assert torch.all(t_sh[1:] > t_sh[:-1])
    assert float(t_sh[1]) > 0.25  # sqrt(48)*0.05 / (1 + (sqrt(48)-1)*0.05) ~= 0.267

    grid = build_partial_refinement_t_grid(0.20, num_full_steps=50)
    assert grid.shape == (11,)  # round(50*0.20) + 1
    assert float(grid[-1]) == pytest.approx(0.0, abs=1e-7)
    assert torch.all(grid[:-1] > grid[1:])


def test_refine_latent_strength_zero_identity_and_paired_seed_determinism() -> None:
    model = _tiny_dit(in_ch=16, grid=4, num_classes=10).eval()
    z = torch.randn(4, 16, 4, 4)

    out0, info0 = refine_latent_with_rae_dit(
        model, z, strength=0.0, seed=42, null_class_id=10, use_bf16=False
    )
    assert torch.equal(out0, z)
    assert info0["n_ode_steps"] == 0

    out_a, info_a = refine_latent_with_rae_dit(
        model, z, strength=0.10, seed=123, null_class_id=10, batch_size=2, use_bf16=False
    )
    out_b, _ = refine_latent_with_rae_dit(
        model, z, strength=0.10, seed=123, null_class_id=10, batch_size=4, use_bf16=False
    )
    assert out_a.shape == z.shape
    assert info_a["n_ode_steps"] == 5
    # Paired CPU generator ensures batch-size invariance for identical seed!
    assert torch.allclose(out_a, out_b, atol=1e-5)


def test_dit_latent_normalization_roundtrip() -> None:
    z = torch.randn(3, 8, 4, 4)
    stat = {"mean": torch.randn(1, 8, 4, 4), "var": torch.rand(1, 8, 4, 4) + 0.1}
    for already in (True, False):
        zn = to_dit_normalized_latent(z, stat, rae_already_normalized=already)
        zr = from_dit_normalized_latent(zn, stat, rae_already_normalized=already)
        assert torch.allclose(zr, z, atol=1e-5)


def test_shared_attentive_dual_head_gradients() -> None:
    torch.manual_seed(0)
    head = SharedAttentiveDualHead(emb_dim=32, out_dim=64, num_heads=4)
    tokens = torch.randn(8, 12, 32)
    y = torch.randn(8, 64)
    clip_loss = ClipLoss(norm_kind="y", temperature=False, symmetric=False)
    runc_loss = CanonicalDINOLoss(lambda_contrastive=1.0, lambda_angular=1.0, lambda_regression=1.0)

    p_clip, p_reg = head(tokens)
    assert p_clip.shape == (8, 64) and p_reg.shape == (8, 64)
    loss = clip_loss(p_clip, y) + 0.5 * runc_loss(p_reg, y)
    loss.backward()
    assert head.pool.query.grad is not None and torch.isfinite(head.pool.query.grad).all()
    assert head.clip_proj.weight.grad is not None
    assert head.reg_proj.weight.grad is not None


def test_standardized_and_native_metrics_and_effective_rank() -> None:
    torch.manual_seed(7)
    # Anisotropic target with wildly varying per-dim scales
    scales = torch.logspace(-1, 1, 32)
    gt = torch.randn(64, 32) * scales + 3.0
    mu = gt.mean(dim=0, keepdim=True)
    sd = gt.std(dim=0, unbiased=True, keepdim=True)

    m_oracle = evaluate_global_standardized_and_native(gt, gt, mu, sd)
    assert m_oracle["std_pairwise_2way"] == pytest.approx(1.0, abs=1e-6)
    assert m_oracle["std_top1"] == pytest.approx(1.0, abs=1e-6)
    assert m_oracle["std_median_rank"] == pytest.approx(1.0, abs=1e-6)
    assert m_oracle["native_centered_pairwise_2way"] == pytest.approx(1.0, abs=1e-6)
    assert m_oracle["native_centered_top1"] == pytest.approx(1.0, abs=1e-6)
    assert m_oracle["native_centered_median_rank"] == pytest.approx(1.0, abs=1e-6)
    assert m_oracle["native_r2_weighted"] == pytest.approx(1.0, abs=1e-6)
    assert m_oracle["std_r2"] == pytest.approx(1.0, abs=1e-6)

    # Low-rank collapse has much lower effective rank than full-rank isotropic
    low_rank = torch.randn(64, 2) @ torch.randn(2, 32)
    full_rank = torch.randn(64, 32)
    assert compute_effective_rank(low_rank) < 2.5
    assert compute_effective_rank(full_rank) > 15.0


def test_ridge_helpers_and_config_bound_checkpoints(tmp_path: Path) -> None:
    torch.manual_seed(11)
    x_tr = torch.randn(40, 12)
    w_g = torch.randn(12, 16)
    y_tr = x_tr @ w_g + 0.1 * torch.randn(40, 16)
    x_se = torch.randn(12, 12)
    y_se = x_se @ w_g + 0.1 * torch.randn(12, 16)
    x_ca = torch.randn(12, 12)
    y_ca = x_ca @ w_g + 0.1 * torch.randn(12, 16)

    des = SVDRidgeDesign.fit(x_tr)
    res_g = s705._select_ridge_alpha_global_std_and_native(des, y_tr, x_se, y_se, x_ca, y_ca)
    assert res_g["dev_calib"]["native_r2_weighted"] > 0.85
    assert res_g["dev_calib"]["std_pairwise_2way"] > 0.90

    # Spatial helper check
    y_sp_tr = torch.randn(40, 16, 8)
    y_sp_se = torch.randn(12, 16, 8)
    y_sp_ca = torch.randn(12, 16, 8)
    cal_ids = [f"img_{i:02d}" for i in range(12)]
    res_s = s705._select_ridge_alpha_spatial(des, y_sp_tr, x_se, y_sp_se, x_ca, y_sp_ca, cal_ids)
    assert "spatial_cos" in res_s["dev_calib"]

    # Config-bound checkpoint save / load / invalidation
    ck = tmp_path / "part_x.json"
    d1 = s705._config_digest({"a": 1})
    d2 = s705._config_digest({"a": 2})
    s705._save_ckpt(ck, d1, {"val": 42})
    assert s705._load_ckpt(ck, d1)["val"] == 42
    assert s705._load_ckpt(ck, d2) is None

    # Grid render + diversity smoke test
    imgs = torch.rand(4, 3, 64, 64)
    cn = torch.randn(4, 32)
    div = s705._compute_visual_diversity(cn, imgs)
    assert 0.0 <= div["convnext_pairwise_cos_diversity"] <= 2.0
    s705._render_diffusion_grid(
        imgs,
        ["a", "b", "c", "d"],
        [("Col1", imgs)],
        tmp_path / "grid.png",
        tmp_path / "grid_preview.jpg",
        n_rows=4,
        tile=32,
    )
    assert (tmp_path / "grid.png").is_file()
    assert (tmp_path / "grid_preview.jpg").is_file()
