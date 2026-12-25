import pytest
import torch
import torch.nn as nn
from test_stage8_0 import gen

import mindseye.stage8_denoise as dn
import mindseye.stage8_inmortal as m
from mindseye.stage7_10_spatial import dct15_to_spatial

CPU = torch.device("cpu")


def _bank(n=64):
    g = gen()
    y12, y06 = torch.randn(n, 16, 768, generator=g), torch.randn(n, 17, 768, generator=g)
    residual = {"l12": torch.randn(20, 16, 768, generator=g), "l06": torch.randn(20, 17, 768, generator=g)}
    gain = {"l12": torch.full((16, 1), 0.05), "l06": torch.full((17, 1), 0.05)}
    return y12, y06, residual, gain


def test_token_corruptions_have_the_intended_strength_and_leave_nothing_of_the_target_where_they_should_not():
    y12, y06, residual, gain = _bank()
    scale = torch.rand(16, 768) + 0.5
    for i, name in enumerate(dn.SHARES):
        a, b = dn.corrupt_tokens(y12, y06, torch.full((64,), i), residual, gain, scale, gen(), strength=1.0, mix=False)
        cos = float(nn.functional.cosine_similarity(a.flatten(1), y12.flatten(1)).mean())
        low, high = {"gaussian": (0.4, 0.5), "attenuated": (0.05, 0.2), "masked": (0.2, 0.35), "eeg_residual": (0.0, 0.1), "clean": (0.99, 1.0)}[name]
        assert low <= cos <= high, (name, cos)
        if name == "eeg_residual":  # both layers carry the error of the same presentation
            row = ((a - 0.05 * y12) / 1.5).flatten(1) @ residual["l12"].flatten(1).T
            other = ((b - 0.05 * y06) / 1.5).flatten(1) @ residual["l06"].flatten(1).T
            assert torch.equal(row.argmax(1), other.argmax(1))


def test_mixed_errors_keep_the_covariance_between_layers_and_never_repeat():
    y12, y06, _, gain = _bank(4000)
    zero = {k: 0 * v for k, v in gain.items()}
    shared = torch.randn(30, 1, 1, generator=gen())
    residual = {"l12": shared * torch.ones(30, 16, 768), "l06": -2 * shared * torch.ones(30, 17, 768)}
    a, b = dn.corrupt_tokens(y12, y06, torch.full((4000,), 3), residual, zero, torch.ones(16, 768), gen(), strength=0.5)
    torch.testing.assert_close(b[:, 0], -2 * a[:, 0], atol=1e-3, rtol=1e-3)
    assert float(a[:, 0, 0].var()) == pytest.approx(float(shared.pow(2).mean()), rel=0.1) and len(a[:, 0, 0].unique()) > 3900


def test_masked_cells_are_image_regions():
    y, scale, keep = torch.randn(3, 16, 768), torch.rand(16, 768) + 0.5, torch.ones(3, 16)
    torch.testing.assert_close(dn.mask_cells(y, scale, keep), y, atol=1e-4, rtol=1e-4)
    keep[:, 5] = 0
    grid = dct15_to_spatial(dn.mask_cells(y, scale, keep)[:, 1:] * scale[1:])
    before = dct15_to_spatial(y[:, 1:] * scale[1:])
    before[:, 5] = 0
    torch.testing.assert_close(grid, before - before.mean(1, keepdim=True), atol=1e-4, rtol=1e-4)


def test_eeg_corruptions_use_real_neighbours_and_change_one_thing_each():
    wide = torch.randn(200, 63, 104, generator=gen())
    clean = wide[..., 2:102]
    assert torch.equal(dn.corrupt_eeg(wide, gen(), only="none"), clean)
    x = dn.corrupt_eeg(wide, gen(), only="shift")
    early, late = (x == wide[..., :100]).all((1, 2)), (x == wide[..., 4:]).all((1, 2))
    assert (early | late).all() and int(early.sum()) == int(late.sum()) == 100
    x = dn.corrupt_eeg(wide, gen(), only="mask")
    assert ((x == 0).all(1).sum(1) == 20).float().mean() > 0.9 and torch.equal(x[x != 0], clean[x != 0])
    x = dn.corrupt_eeg(wide, gen(), only="dropout")
    assert float((x == 0).all(2).float().mean()) == pytest.approx(0.2, abs=0.02)
    for name, size in (("noise", 0.3), ("colored", 0.2)):
        d = dn.corrupt_eeg(wide, gen(), only=name) - clean
        assert float((d.std(-1) / clean.std(-1)).mean()) == pytest.approx(size, rel=0.05)
    x = dn.corrupt_eeg(wide, gen())
    same = (x == clean).all((1, 2)).float().mean()
    assert torch.isfinite(x).all() and 0.12 < float(same) < 0.28


def test_colored_noise_has_more_power_at_low_frequencies():
    p = torch.fft.rfft(dn.colored_noise((500, 100), gen(), CPU)).abs().square().mean(0)
    assert p[2] / p[20] == pytest.approx(10, rel=0.25)


def test_leave_one_out_mean():
    v = torch.randn(5, 3)
    mean, some = dn.leave_one_out_mean(v, torch.tensor([0, 1, 0, 2, 0]))
    torch.testing.assert_close(mean[0], (v[2] + v[4]) / 2)
    assert some.tolist() == [True, False, True, False, True] and (mean[1] == 0).all()


def test_levels_load_the_weights_of_the_full_model_and_layer6_can_be_absent():
    stats = {"ubm_mean": torch.zeros(63, 768), "ubm_scale": torch.tensor(1.0), "dino_mean": torch.zeros(16, 768), "dino_scale": torch.ones(16, 768)}
    full = m.Inmortal(m.InmortalConfig(image_input=True), nn.Identity(), nn.Linear(768, 15 * 768), stats)
    d, u = dn.DinoDenoiser(), dn.UbmDenoiser()
    d.load_level(full.state_dict())
    u.load_level(full.state_dict())
    assert torch.equal(d.denoiser.blocks[0].mlp[0].weight, full.dino_denoiser.blocks[0].mlp[0].weight) and torch.equal(u.raw.time, full.raw.time)
    start, l06 = torch.randn(2, 16, 768), torch.randn(2, 17, 768)
    with torch.no_grad():
        out = dn.restore(d, start, l06, torch.ones(2), generator=gen())  # a new level returns its input
        torch.testing.assert_close(out, start, atol=1e-4, rtol=1e-4)
        nn.init.normal_(d.l06_condition.out.weight, std=0.1)
        on, off = (dn.restore(d, start, l06, p, generator=gen(), steps=1) for p in (torch.tensor([1.0, 0.0]), torch.zeros(2)))
    assert not torch.allclose(on[0], off[0]) and torch.equal(on[1], off[1])


def test_exposure_gap_separates_the_training_input_from_the_own_trajectory():
    start, y, noise = torch.randn(4, 16, 768), torch.randn(4, 16, 768), torch.zeros(4, 16, 768)
    copy = lambda x, s: x  # an estimator that only repeats its input profits from the target inside the training input  # noqa: E731
    gap = dn.exposure_gap(copy, start, y, noise, 4)
    assert list(gap) == ["1.00", "0.75", "0.50", "0.25"]
    torch.testing.assert_close(gap["1.00"]["training_input"], gap["1.00"]["own_trajectory"])
    assert (gap["0.25"]["training_input"] < 0.1 * gap["0.25"]["own_trajectory"]).all()
