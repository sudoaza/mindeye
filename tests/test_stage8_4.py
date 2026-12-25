import numpy as np
import pytest
import torch
from types import SimpleNamespace

import mindseye.stage8_readout as ro
from mindseye.stage5_ubm import AttentivePool


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def head():
    torch.manual_seed(0)
    return SimpleNamespace(pool=AttentivePool(), reg_proj=torch.nn.Linear(768, 768))


def test_the_copy_starts_equal_and_leaves_the_original_alone():
    h, x = head(), torch.randn(4, 63, 768, generator=gen())
    r = ro.GlobalReadout(h)
    before = h.reg_proj(h.pool(x)).detach()
    torch.testing.assert_close(r(x), before)
    opt = torch.optim.AdamW(r.parameters(), 1e-2)
    sum(ro.readout_losses(r(x), torch.randn(4, 768), torch.zeros(768), torch.ones(768)).values()).backward()
    opt.step()
    assert not torch.allclose(r(x), before) and torch.equal(h.reg_proj(h.pool(x)), before)


def test_losses_use_the_centred_native_space():
    mean, scale = torch.randn(768, generator=gen()) * 3, torch.rand(768, generator=gen()) + 0.1
    y = mean + torch.randn(16, 768, generator=gen(1))
    p = mean + 0.02 * (y - mean)  # perfect direction, tiny amplitude
    out = ro.readout_losses(p, y, mean, scale)
    assert float(out["cosine"]) == pytest.approx(0, abs=1e-5) and float(out["retrieval"]) < 1e-3
    assert float(ro.readout_losses(p + 1, y, mean, scale)["cosine"]) > 0.5


def test_schedule_never_repeats_an_image_and_alternates_subjects():
    rng = np.random.default_rng(0)
    image, subject = np.r_[np.arange(300), rng.integers(0, 300, 1200)], rng.integers(0, 2, 1500)
    rows = ro.presentation_schedule(image, subject, 6, 60, 33)
    assert rows.shape[1] == 60 and all(len(np.unique(image[r])) == 60 for r in rows)
    assert abs(subject[rows].mean() - 0.5) < 0.05
    assert np.array_equal(rows, ro.presentation_schedule(image, subject, 6, 60, 33))
    seen = [rows.ravel()[image[rows.ravel()] == i] for i in range(20)]
    assert all(len(np.unique(s)) == min(len(s), (image == i).sum()) for i, s in enumerate(seen))


def test_timing_shares():
    t = ro.timing_schedule((400, 128), ro.VARIED, 33)
    np.testing.assert_allclose(np.bincount(t.ravel()) / t.size, list(ro.VARIED.values()), atol=0.01)
    assert not set(ro.UNSEEN) & set(ro.VARIED) and (ro.timing_schedule((5, 5), {510: 1.0}, 33) == 0).all()


def test_amplitude_is_not_information():
    y = torch.randn(200, 64, generator=gen())
    q = ro.prediction_quality(0.0215 * y, y)
    assert q["amplitude"] == pytest.approx(0.0215) and q["cosine"] == pytest.approx(1) and q["variance_explained"] == pytest.approx(1)
    noise = ro.prediction_quality(torch.randn(200, 64, generator=gen(1)), y)
    assert noise["variance_explained"] < 0.01 and noise["variance_explained_as_is"] < -0.5


def test_gradient_agreement():
    w = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    g = ro.gradient_agreement({"a": w.sum(), "b": -3 * w.sum()}, {"w": [w]})["w"]
    assert g["cosine_between"] == pytest.approx(-1) and g["b"] == pytest.approx(3 * g["a"])
