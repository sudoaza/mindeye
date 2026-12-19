"""CPU unit tests for Stage 7.4D — Direct L12 prediction (mapper eliminated)."""

from __future__ import annotations

import numpy as np
import torch

from mindseye.stage7_4_direct_l12 import (
    DirectL12IdentityMapper,
    calibrate_direct_l12_global_scale,
    decide_direct_l12_adoption,
    evaluate_dev_calib_ceiling_gate,
    make_direct_l12_target_bank_view,
)


def test_target_bank_view_does_not_mutate_original() -> None:
    l06 = torch.randn(10, 768)
    l12 = torch.randn(10, 768)
    orig = {"l06_global": l06, "l12_global": l12}
    view = make_direct_l12_target_bank_view(orig)
    assert torch.equal(view["l06_global"], l12)
    assert torch.equal(orig["l06_global"], l06)
    assert view["direct_target_layer"] == "l12_global"


def test_direct_l12_calibration_and_identity_mapper() -> None:
    torch.manual_seed(42)
    gt = torch.randn(64, 768)
    pred = 0.25 * gt + 0.05 * torch.randn(64, 768)
    w = torch.linspace(0.5, 1.5, 64)

    cal = calibrate_direct_l12_global_scale(pred_l12_global=pred, gt_l12_global=gt, sample_weights=w)
    assert 3.0 < cal["global_scale_uncapped"] < 5.0
    assert cal["centered_cosine"] > 0.90
    assert cal["weighted"] is True

    pos = torch.randn(256, 768)
    mapper = DirectL12IdentityMapper(pos)
    z, g_nat, s4 = mapper.predict_native_latent(pred[:4], global_scale=2.0, spatial_scale=999.0)
    assert z.shape == (4, 768, 16, 16)
    assert torch.equal(g_nat, pred[:4])
    assert torch.all(s4 == 0.0)
    # Exact check: spatial_scale is ignored (always 0.0), so z == pos + 2.0 * pred
    expected = (pos.unsqueeze(0) + 2.0 * pred[:4, None, :]).transpose(1, 2).reshape(4, 768, 16, 16)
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
    assert g_mid["tier"] == "proceed_with_spatial_caveat" and g_mid["proceed_to_sealed_512"] and not g_mid["stop_before_sealed"]

    g_lo = evaluate_dev_calib_ceiling_gate(0.71)
    assert g_lo["tier"] == "stop_ceiling_too_low" and not g_lo["proceed_to_sealed_512"] and g_lo["stop_before_sealed"]
