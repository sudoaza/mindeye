"""Stage 8.8, phase A: targets of reduced images."""

import numpy as np
import pytest
import torch

from mindseye.stage7_targets import decompose_dino_patches
from mindseye.stage8_8_targets import RESOLUTIONS, Targets, absolute, centered, halved, reduced, write_bank
from mindseye.stage8_spatial import pooled

CPU = torch.device("cpu")


def pictures(names):
    return torch.stack([torch.rand(3, 256, 256, generator=torch.Generator().manual_seed(int(n))) for n in names])


def encoder(rgb):
    """A stand-in with the shapes of the real one: patches from blocks of 16 pixels, not linear in them."""
    blocks = torch.nn.functional.unfold(rgb, 16, stride=16).transpose(1, 2)
    return torch.tanh(blocks - 0.5) * 3 + torch.linspace(-1, 1, 256)[None, :, None]


def test_256_is_the_input_itself():
    x = pictures("1")
    assert reduced(x, 256) is x


def test_lower_resolutions_lose_high_frequencies_and_keep_the_size():
    x, last = pictures("12"), float("inf")
    for r in RESOLUTIONS:
        y = reduced(x, r)
        assert y.shape == x.shape and 0 <= y.min() and y.max() <= 1
        power = torch.fft.rfft2(y - y.mean((2, 3), keepdim=True)).abs().square()[:, :, 32:224, 32:].mean()
        assert power < last
        last = power
    with pytest.raises(ValueError):
        reduced(x[..., :128], 64)
    with pytest.raises(ValueError):
        reduced(x, 48)


def test_reduction_does_not_shift_or_crop():
    """The mirror image of the result is the result of the mirror image, along both axes."""
    x = pictures("3")
    for r in RESOLUTIONS[1:]:
        for axis in (2, 3):
            torch.testing.assert_close(reduced(x.flip(axis), r), reduced(x, r).flip(axis), atol=1e-5, rtol=0)


def test_parts_from_the_absolute_ones_are_the_decomposition_of_stage_7():
    x, mean = torch.randn(5, 256, 768), torch.randn(256, 768)
    g, f = absolute(x)
    got = centered(g, pooled(f, 4), mean)
    want = decompose_dino_patches(x, mean)
    torch.testing.assert_close(got[0], want[0], atol=1e-5, rtol=0)
    torch.testing.assert_close(got[1], pooled(want[1], 4), atol=1e-5, rtol=0)
    assert (mean + want[0][:, None] + want[1] - x).abs().max() < 1e-5
    assert want[1].mean(1).abs().max() < 1e-5
    torch.testing.assert_close(halved(got[1]), pooled(want[1], 2), atol=1e-5, rtol=0)


def test_the_bank_is_centered_with_fit_images_only_and_survives_a_restart(tmp_path):
    names, fit = [str(k) for k in range(10)], np.array([True] * 7 + [False] * 3)
    calls = []

    def counted(rgb):
        calls.append(len(rgb))
        return encoder(rgb)

    root = write_bank(tmp_path, names, fit, pictures, counted, CPU, {"encoder": "test"}, shard=4, batch=2, log=lambda _: None)
    assert sum(calls) == 10 * len(RESOLUTIONS)
    first = Targets(root, 10, 64, CPU)
    (root / "001.safetensors").unlink()
    calls.clear()
    assert write_bank(tmp_path, names, fit, pictures, counted, CPU, {"encoder": "test"}, shard=4, batch=2, log=lambda _: None) == root
    assert sum(calls) == 4 * len(RESOLUTIONS)
    again = Targets(root, 10, 64, CPU)
    torch.testing.assert_close(first.glob, again.glob, atol=0, rtol=0)

    x = encoder(reduced(pictures(names), 64))
    mean = x[:7].mean(0)
    g, f = decompose_dino_patches(x, mean)
    torch.testing.assert_close(first.mean.float(), mean, atol=1e-5, rtol=0)
    torch.testing.assert_close(first.glob, g, atol=1e-5, rtol=0)
    torch.testing.assert_close(first.grid, pooled(f, 4), atol=2e-3, rtol=0)  # half precision
    assert first.glob[:7].mean(0).abs().max() < 1e-5 < first.glob[7:].mean(0).abs().max()
    for q in (2, 4, 8, 16):
        assert first.variance[f"{q}x{q}"] == pytest.approx(float(pooled(f[:7], q).square().mean((0, 1)).sum()), rel=1e-4)
    assert first.variance["global"] == pytest.approx(float(g[:7].square().mean(0).sum()), rel=1e-4)
    assert write_bank(tmp_path, names, ~fit, pictures, encoder, CPU, {"encoder": "test"}, shard=4, batch=2, log=lambda _: None) != root
    with pytest.raises(ValueError):
        Targets(root, 11, 64, CPU)
