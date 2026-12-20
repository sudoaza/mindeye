"""CPU unit tests for Stage 7.6 (7.6a masked EEG pretraining + 7.6b sealed_512c & guards)."""
from __future__ import annotations

import pytest
import torch

from mindseye.stage7_6_pretrain_multidepth import (
    MaskedEEGReconstructor,
    assert_sealed_512c_disjoint,
    decide_76a_use_pretrained,
    decide_stage76_adoption,
    evaluate_stage76b_ceiling_gate,
    masked_eeg_mse_loss,
    sample_time_mask,
    split_train_fit_for_pretrain,
)


def test_sealed_512c_disjointness_catches_512b_overlap() -> None:
    assert_sealed_512c_disjoint(
        ["c1", "c2"],
        train_fit_ids=["t1"],
        dev_select_ids=["ds1"],
        dev_calib_ids=["dc1"],
        verify_512_ids=["v1"],
        sealed_512_ids=["s1"],
        sealed_512b_ids=["b1"],
    )
    with pytest.raises(ValueError, match="sealed_512b"):
        assert_sealed_512c_disjoint(
            ["c1", "b1"],
            train_fit_ids=["t1"],
            dev_select_ids=["ds1"],
            dev_calib_ids=["dc1"],
            verify_512_ids=["v1"],
            sealed_512_ids=["s1"],
            sealed_512b_ids=["b1"],
        )


def test_sample_time_mask_exact_ratio_and_broadcast() -> None:
    g = torch.Generator().manual_seed(42)
    mask = sample_time_mask(batch_size=8, n_times=100, mask_ratio=0.40, generator=g)
    assert mask.shape == (8, 1, 100)
    assert mask.dtype == torch.bool
    assert torch.all(mask.sum(dim=-1) == 40)


def test_masked_eeg_reconstructor_trains_both_tokens_and_pool() -> None:
    torch.manual_seed(0)
    b, c, n_tm, t, d = 4, 17, 4, 100, 768
    tokens = torch.randn(b, c * n_tm, d, requires_grad=True)
    pooled = torch.randn(b, d, requires_grad=True)
    x_true = torch.randn(b, c, t)
    mask = sample_time_mask(b, t, mask_ratio=0.40)

    dec = MaskedEEGReconstructor(n_channels=c, n_times_tokens=n_tm, n_eeg_samples=t, d_model=d)
    x_hat = dec(tokens, pooled)
    assert x_hat.shape == (b, c, t)

    loss = masked_eeg_mse_loss(x_hat, x_true, mask)
    loss.backward()
    assert tokens.grad is not None and float(tokens.grad.abs().sum()) > 0.0
    assert pooled.grad is not None and float(pooled.grad.abs().sum()) > 0.0


def test_split_train_fit_for_pretrain_disjoint_and_deterministic() -> None:
    ids = [f"img_{i:04d}" for i in range(200)]
    tr1, va1 = split_train_fit_for_pretrain(ids, val_fraction=0.05, seed=33)
    tr2, va2 = split_train_fit_for_pretrain(ids, val_fraction=0.05, seed=33)
    assert tr1 == tr2 and va1 == va2
    assert len(va1) == 10 and len(tr1) == 190
    assert set(tr1).isdisjoint(set(va1))


def test_76a_diagnostic_gate() -> None:
    g_yes = decide_76a_use_pretrained(
        pretrain_dev_2way=0.808, baseline_dev_2way=0.804,
        pretrain_dev_cos=0.228, baseline_dev_cos=0.228,
    )
    assert g_yes["use_pretrained_encoder"] is True
    g_no = decide_76a_use_pretrained(
        pretrain_dev_2way=0.804, baseline_dev_2way=0.804,
        pretrain_dev_cos=0.227, baseline_dev_cos=0.228,
    )
    assert g_no["use_pretrained_encoder"] is False


def test_76b_ceiling_gate_and_adoption_strict_clip() -> None:
    stop = evaluate_stage76b_ceiling_gate(
        global_only_c2w=0.72, l12_spatial_only_c2w=0.88, l06_spatial_only_c2w=0.81, combined_c2w=0.98
    )
    assert stop["stop_before_sealed"] is True

    # Missing CLIP key must raise KeyError (never silently pass)
    with pytest.raises(KeyError):
        decide_stage76_adoption(
            baseline_first_c2w=0.566, stage76_first_c2w=0.590,
            baseline_first_pix=0.13, stage76_first_pix=0.13,
            baseline_first_ssim=0.21, stage76_first_ssim=0.21,
            baseline_clip_vith_2way=None, stage76_clip_vith_2way=0.78,
            delta_first_c2w_ci={"ci_low": 0.015, "ci_high": 0.033},
        )

    # CLIP drop > 1 pt blocks adoption
    blocked = decide_stage76_adoption(
        baseline_first_c2w=0.566, stage76_first_c2w=0.590,
        baseline_first_pix=0.13, stage76_first_pix=0.13,
        baseline_first_ssim=0.21, stage76_first_ssim=0.21,
        baseline_clip_vith_2way=0.780, stage76_clip_vith_2way=0.765,
        delta_first_c2w_ci={"ci_low": 0.015, "ci_high": 0.033},
    )
    assert blocked["adopt_stage76"] is False
    assert blocked["checks"]["clip_vith_guard_ok"] is False

    # Clean adoption
    ok = decide_stage76_adoption(
        baseline_first_c2w=0.566, stage76_first_c2w=0.590,
        baseline_first_pix=0.13, stage76_first_pix=0.135,
        baseline_first_ssim=0.21, stage76_first_ssim=0.215,
        baseline_clip_vith_2way=0.780, stage76_clip_vith_2way=0.778,
        delta_first_c2w_ci={"ci_low": 0.015, "ci_high": 0.033},
    )
    assert ok["adopt_stage76"] is True
    assert ok["verdict"] == "adopt_stage76"
