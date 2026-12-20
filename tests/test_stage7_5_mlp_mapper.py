"""CPU unit tests for Stage 7.5 (MLP mapper + sealed_512b disjointness + adoption rule)."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from mindseye.stage7_5_mlp_mapper import (
    MLPBaseMapper,
    assert_sealed_512b_disjoint,
    decide_mlp_mapper_adoption,
    evaluate_global_only_ceiling_gate,
)


def test_sealed_512b_disjointness_catches_overlap() -> None:
    assert_sealed_512b_disjoint(
        ["b1", "b2"],
        train_fit_ids=["t1"],
        dev_select_ids=["ds1"],
        dev_calib_ids=["dc1"],
        verify_512_ids=["v1"],
        sealed_512_ids=["s1"],
    )
    with pytest.raises(ValueError, match="sealed_512"):
        assert_sealed_512b_disjoint(
            ["b1", "s1"],
            train_fit_ids=["t1"],
            dev_select_ids=["ds1"],
            dev_calib_ids=["dc1"],
            verify_512_ids=["v1"],
            sealed_512_ids=["s1"],
        )


def test_mlp_mapper_fit_predict_and_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(0)
    n = 24
    x = torch.randn(n, 768)
    y_g = torch.randn(n, 768)
    y_s = torch.randn(n, 16, 768)
    y_s = y_s - y_s.mean(dim=1, keepdim=True)
    pos_mean = torch.zeros(256, 768)
    img_ids = [f"img_{i // 2:02d}" for i in range(n)]  # 12 unique images, 2 reps each

    mapper, meta = MLPBaseMapper.fit_oof(
        pred_sem_train=x,
        train_image_ids=img_ids,
        y_l12_global_train=y_g,
        y_l12_spatial4_train=y_s,
        train_position_mean=pos_mean,
        hidden_dim=1024,
        dropout=0.1,
        batch_size=8,
        max_epochs=3,
        patience=2,
        n_oof_folds=3,
        seed=7,
        device="cpu",
    )
    assert mapper.n_params == 768 * 1024 + 1024 + 1024 * 12288 + 12288
    assert meta["n_unique_images"] == 12
    assert "amplitude_calibration" in meta

    z, g, s4 = mapper.predict_native_latent(x[:4], global_scale=0.5, spatial_scale=1.0)
    assert z.shape == (4, 768, 16, 16)
    assert g.shape == (4, 768)
    assert s4.shape == (4, 16, 768)
    assert torch.allclose(s4.mean(dim=1), torch.zeros(4, 768), atol=1e-5)

    prefix = tmp_path / "mlp_mapper"
    mapper.save(prefix)
    loaded = MLPBaseMapper.load(prefix)
    z2, _, _ = loaded.predict_native_latent(x[:4], global_scale=0.5, spatial_scale=1.0)
    assert torch.allclose(z, z2, atol=1e-6)


def test_ceiling_gate_tiers() -> None:
    assert evaluate_global_only_ceiling_gate(0.91)["tier"] == "proceed_as_designed"
    assert evaluate_global_only_ceiling_gate(0.80)["tier"] == "proceed_with_ceiling_caveat"
    stop = evaluate_global_only_ceiling_gate(0.74)
    assert stop["tier"] == "stop_ceiling_too_low"
    assert stop["stop_before_sealed"] is True


def test_adoption_rule_verdicts() -> None:
    # Adopt cleanly
    r1 = decide_mlp_mapper_adoption(
        baseline_first_c2w=0.5667, mlp_first_c2w=0.5800,
        baseline_first_pix=0.134, mlp_first_pix=0.135,
        baseline_first_ssim=0.214, mlp_first_ssim=0.215,
        delta_first_c2w_ci={"ci_low": 0.005, "ci_high": 0.021},
    )
    assert r1["adopt_mlp_mapper"] is True
    assert r1["verdict"] == "adopt_mlp_mapper"

    # Adopt with pixel caveat (do not revert on SSIM/pixel drop alone)
    r2 = decide_mlp_mapper_adoption(
        baseline_first_c2w=0.5667, mlp_first_c2w=0.5800,
        baseline_first_pix=0.134, mlp_first_pix=0.110,
        baseline_first_ssim=0.214, mlp_first_ssim=0.190,
        delta_first_c2w_ci={"ci_low": 0.005, "ci_high": 0.021},
    )
    assert r2["adopt_mlp_mapper"] is True
    assert r2["verdict"] == "adopt_mlp_mapper_with_pixel_caveat"

    # Positive but CI crosses zero -> not adopted
    r3 = decide_mlp_mapper_adoption(
        baseline_first_c2w=0.5667, mlp_first_c2w=0.5780,
        baseline_first_pix=0.134, mlp_first_pix=0.134,
        baseline_first_ssim=0.214, mlp_first_ssim=0.214,
        delta_first_c2w_ci={"ci_low": -0.001, "ci_high": 0.023},
    )
    assert r3["adopt_mlp_mapper"] is False
    assert r3["verdict"] == "positive_but_threshold_or_ci_unmet"

    # Flat/worse -> reject, fallback to encoder pretraining
    r4 = decide_mlp_mapper_adoption(
        baseline_first_c2w=0.5667, mlp_first_c2w=0.5600,
        baseline_first_pix=0.134, mlp_first_pix=0.134,
        baseline_first_ssim=0.214, mlp_first_ssim=0.214,
        delta_first_c2w_ci={"ci_low": -0.012, "ci_high": -0.001},
    )
    assert r4["adopt_mlp_mapper"] is False
    assert r4["verdict"] == "reject_mlp_mapper_fallback_to_encoder_pretraining"
