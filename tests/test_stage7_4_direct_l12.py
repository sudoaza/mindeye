"""CPU unit tests for Stage 7.4D (Option A): direct DINOv2-Base L12 prediction, no mapper."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from mindseye.stage5_ubm import TargetStandardScaler
from mindseye.stage7_1_unified_base import reconstruct_native_base_latent
from mindseye.stage7_4_direct_l12 import (
    N_SPATIAL_TOKENS,
    DirectL12Readout,
    SpatialTokenHead,
    attach_direct_l12_heads,
    calibrate_direct_l12_global_scale,
    decide_direct_l12_adoption,
    evaluate_dev_calib_ceiling_gate,
    make_direct_l12_extra_loss,
    make_direct_l12_target_bank_view,
)


def test_target_bank_view_does_not_mutate_original() -> None:
    l06 = torch.randn(10, 768)
    l12 = torch.randn(10, 768)
    orig = {"l06_global": l06, "l12_global": l12}
    view = make_direct_l12_target_bank_view(orig)
    assert torch.equal(view["l06_global"], l12)
    assert torch.equal(view["l06_aux_global"], l06)
    assert torch.equal(orig["l06_global"], l06)
    assert view["direct_target_layer"] == "l12_global"


def test_spatial_token_head_shape_and_padding_mask() -> None:
    torch.manual_seed(0)
    head = SpatialTokenHead()
    tokens = torch.randn(3, 256, 768)
    tokens[:, 200:] = 0.0  # zero tokens are padding and must be masked out
    out = head(tokens)
    assert out.shape == (3, N_SPATIAL_TOKENS, 768)
    assert torch.isfinite(out).all()
    # bf16 trunk tokens (autocast) must work against fp32 head parameters
    out_bf16 = head(tokens.to(torch.bfloat16))
    assert out_bf16.shape == out.shape and out_bf16.dtype == torch.float32


def test_extra_loss_forward_backward_reaches_all_new_heads() -> None:
    torch.manual_seed(1)
    n = 8
    bank = {
        "l12_spatial_4x4": torch.randn(n, N_SPATIAL_TOKENS, 768),
        "l06_aux_global": torch.randn(n, 768),
        "l06_spatial_4x4": torch.randn(n, N_SPATIAL_TOKENS, 768),
    }
    scaler_s12 = TargetStandardScaler.fit(bank["l12_spatial_4x4"].flatten(1))
    scaler_aux_g = TargetStandardScaler.fit(bank["l06_aux_global"])
    scaler_s06 = TargetStandardScaler.fit(bank["l06_spatial_4x4"].flatten(1))

    head = nn.Module()
    attach_direct_l12_heads(head)
    stack = type("FakeStack", (), {"head": head})()
    fn = make_direct_l12_extra_loss(
        bank, scaler_s12=scaler_s12, scaler_aux_g=scaler_aux_g, scaler_s06=scaler_s06,
        device=torch.device("cpu"), w_s12=0.5, w_aux=0.2,
    )
    tokens = torch.randn(4, 256, 768, requires_grad=False)
    pooled = torch.randn(4, 768, requires_grad=True)
    loss, parts = fn(stack, {}, [0, 1, 2, 3], pooled, tokens)
    assert loss.dim() == 0 and loss.requires_grad
    assert set(parts) == {"l12_spatial", "l06_global", "l06_spatial"}
    loss.backward()
    assert head.l12_spatial.queries.grad is not None
    assert head.l06_spatial.queries.grad is not None
    assert head.l06_global_proj.weight.grad is not None


def test_direct_l12_calibration_scale_recovers_ratio() -> None:
    torch.manual_seed(42)
    gt = torch.randn(64, 768)
    pred = 0.25 * gt + 0.05 * torch.randn(64, 768)
    w = torch.linspace(0.5, 1.5, 64)

    cal = calibrate_direct_l12_global_scale(pred_l12_global=pred, gt_l12_global=gt, sample_weights=w)
    assert 3.0 < cal["global_scale_uncapped"] < 5.0
    assert cal["centered_cosine"] > 0.90
    assert cal["weighted"] is True


def test_readout_wires_scalers_and_spatial_reconstruction() -> None:
    torch.manual_seed(7)
    g_tr = torch.randn(50, 768) * 3.0 + 1.0
    s_tr = torch.randn(50, N_SPATIAL_TOKENS * 768) * 0.5
    scaler_g = TargetStandardScaler.fit(g_tr)
    scaler_s = TargetStandardScaler.fit(s_tr)
    pos = torch.randn(256, 768)
    readout = DirectL12Readout(scaler_g=scaler_g, scaler_s=scaler_s, train_position_mean=pos)

    reg_std = torch.randn(4, 768)
    spa_std = torch.randn(4, N_SPATIAL_TOKENS * 768)

    class _FakeStack:
        def predict_by_id(self, subject, split_key, by_id, ids, *, mode):
            return {"reg": reg_std, "spatial": spa_std}

    z = readout.latent(
        _FakeStack(), "sub-01", {}, ["a", "b", "c", "d"], mode="first", global_scale=2.0, spatial_scale=0.5
    )
    g_nat = scaler_g.inverse_transform(reg_std)
    s_nat = scaler_s.inverse_transform(spa_std).view(-1, N_SPATIAL_TOKENS, 768)
    expected = reconstruct_native_base_latent(g_nat, s_nat, pos, global_scale=2.0, spatial_scale=0.5)
    assert z.shape == (4, 768, 16, 16)
    assert torch.allclose(z, expected, atol=1e-5)


def test_decide_direct_l12_adoption_rules() -> None:
    yes = decide_direct_l12_adoption(
        baseline_first_c2w=0.568,
        direct_first_c2w=0.612,
        baseline_first_pix=0.123,
        direct_first_pix=0.145,
        baseline_clip_vith_2way=0.785,
        direct_clip_vith_2way=0.782,
        delta_first_c2w_ci={"ci_low": 0.025, "ci_high": 0.062},
    )
    assert yes["adopt_direct_l12"] is True
    assert yes["verdict"] == "adopt_direct_l12"

    # Reject if CLIP drops >1 pt even when ConvNeXt improves
    clip_fail = decide_direct_l12_adoption(
        baseline_first_c2w=0.568,
        direct_first_c2w=0.600,
        baseline_first_pix=0.123,
        direct_first_pix=0.130,
        baseline_clip_vith_2way=0.785,
        direct_clip_vith_2way=0.760,
        delta_first_c2w_ci={"ci_low": 0.015, "ci_high": 0.048},
    )
    assert clip_fail["adopt_direct_l12"] is False
    assert clip_fail["checks"]["clip_vith_guard_ok"] is False

    # Reject if gain <= 1 pt or CI crosses 0
    small = decide_direct_l12_adoption(
        baseline_first_c2w=0.568,
        direct_first_c2w=0.574,
        baseline_first_pix=0.123,
        direct_first_pix=0.125,
        baseline_clip_vith_2way=0.785,
        direct_clip_vith_2way=0.785,
        delta_first_c2w_ci={"ci_low": -0.002, "ci_high": 0.014},
    )
    assert small["adopt_direct_l12"] is False
    assert np.isclose(small["delta_first_locked_convnext_2way"], 0.006)

    # Pixel residual drops while ConvNeXt + CLIP pass -> adopt with explicit caveat
    pix_cav = decide_direct_l12_adoption(
        baseline_first_c2w=0.568,
        direct_first_c2w=0.610,
        baseline_first_pix=0.123,
        direct_first_pix=0.095,
        baseline_clip_vith_2way=0.785,
        direct_clip_vith_2way=0.785,
        delta_first_c2w_ci={"ci_low": 0.020, "ci_high": 0.060},
    )
    assert pix_cav["adopt_direct_l12"] is True
    assert pix_cav["verdict"] == "adopt_direct_l12_with_pixel_caveat"
    assert pix_cav["checks"]["pixel_residual_guard_ok"] is False


def test_dev_calib_ceiling_gate_tiers() -> None:
    g_hi = evaluate_dev_calib_ceiling_gate(0.94)
    assert g_hi["tier"] == "proceed_as_designed" and g_hi["proceed_to_sealed_512"] and not g_hi["stop_before_sealed"]

    g_mid = evaluate_dev_calib_ceiling_gate(0.82)
    assert g_mid["tier"] == "proceed_with_ceiling_caveat" and g_mid["proceed_to_sealed_512"] and not g_mid["stop_before_sealed"]

    g_lo = evaluate_dev_calib_ceiling_gate(0.71)
    assert g_lo["tier"] == "stop_ceiling_too_low" and not g_lo["proceed_to_sealed_512"] and g_lo["stop_before_sealed"]
