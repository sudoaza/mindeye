import pytest
import torch

from mindseye.models.reconstruction_first import ReconstructionFirstReadout, decompose


def small():
    return ReconstructionFirstReadout(n_channels=3, n_times=2, in_dim=8, out_dim=4,
                                      d_model=16, n_heads=4, grid_size=2, n_layers=1)


def test_streamed_train_only_stats_and_objective():
    gen = torch.Generator().manual_seed(12)
    x = torch.randn(13, 3, 2, 8, generator=gen)
    y = torch.randn(13, 4, 2, 2, generator=gen) + 2
    model = small()
    model.fit_reference(x, y, batch_size=3)
    torch.testing.assert_close(model.x_mean, x.mean(0, keepdim=True))
    torch.testing.assert_close(model.y_mean, y.mean(0, keepdim=True))
    g, s = decompose(y - model.y_mean)
    torch.testing.assert_close(model.var_global, g.square().mean(0, keepdim=True))
    torch.testing.assert_close(model.var_spatial, s.square().mean((0,2,3), keepdim=True))
    delta = (y-model.y_mean).clone().requires_grad_()
    assert model.regression(delta, y)[0].item() == 0
    total, lg, ls = model.regression(g.expand_as(y), y)
    assert lg.item() < 1e-10
    torch.testing.assert_close(ls, torch.tensor(1.))
    torch.testing.assert_close(total, ls)
    shifted = (s.roll(1, -1) + g).detach().requires_grad_()
    total, lg, ls = model.regression(shifted, y)
    total.backward()
    assert lg < 1e-10 and ls > 1 and shifted.grad.abs().sum() > 0


def test_constant_reference_is_stable():
    x = torch.ones(3,3,2,8)
    y = torch.ones(3,4,2,2)
    model = small()
    model.fit_reference(x, y)
    assert model.var_global.min() > 0 and model.var_spatial.min() > 0
    assert model.x_scale.min() == 1
    assert torch.isfinite(model.regression(model.predict_delta(x), y)[0])
    with pytest.raises(ValueError):
        model.fit_reference(x[:1], y)
