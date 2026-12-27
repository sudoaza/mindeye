"""Stage 8.8, phases B to D: geometry of the targets and ridge readouts."""

import numpy as np
import pytest
import torch

from mindseye.stage7_10_spatial import build_ridge_system, solve_ridge, stimulus_weights
from mindseye.stage8_8_geometry import Basis, between, by_predictability, linear_map, mapped, predictability, similarities, spectrum
from mindseye.stage8_8_probes import appearance, binary_scores, coded, decoded, disjoint, folds, ridge, value_scores
from mindseye.stage8_8_targets import halved
from mindseye.stage8_spatial import pooled


def draw(*shape, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def test_all_components_give_the_target_back_and_the_basis_knows_only_its_images():
    x = draw(300, 24) * torch.linspace(3, 0.1, 24)
    b = Basis.fit(x[:200])
    torch.testing.assert_close(b.decode(b.encode(x, 24)), x, atol=1e-5, rtol=0)
    changed = x.clone()
    changed[200:] = 100
    torch.testing.assert_close(b.directions, Basis.fit(changed[:200]).directions, atol=0, rtol=0)
    error = [float((b.decode(b.encode(x, k)) - x).square().mean()) for k in (4, 8, 16, 24)]
    assert error == sorted(error, reverse=True)
    assert (b.variance.diff() <= 0).all()


def test_spectrum_of_equal_directions_has_their_number_as_rank():
    s = spectrum(torch.tensor([1.0] * 8 + [0.0] * 8), (4, 8, 768))
    assert s["effective rank"] == pytest.approx(8) and s["participation ratio"] == pytest.approx(8)
    assert s["explained"] == {"4": 0.5, "8": 1.0}


def test_unknown_categories_are_not_a_category():
    x = torch.eye(4)[[0, 0, 1, 2, 2]]
    s = similarities(x, torch.tensor([0, 0, 1, -1, -1]))
    assert s["same category"] == pytest.approx(1) and s["different category"] == pytest.approx(0)


def test_a_linear_map_between_spaces_restores_the_identity():
    x = draw(400, 16)
    y = x @ draw(16, 16, seed=1) + 2
    m = linear_map(x[:300], y[:300], 1e-8)
    middle = y[:300].mean(0)
    assert between(mapped(x[300:], m) - middle, y[300:] - middle)["top1"] == 1
    assert between(x[300:], y[300:] - middle)["top1"] < 0.5


def test_components_are_ordered_by_what_is_predicted_not_by_their_size():
    b = Basis.fit(draw(500, 3) * torch.tensor([3.0, 2.0, 1.0]))
    y = b.encode(draw(500, 3) * torch.tensor([3.0, 2.0, 1.0]), 3)
    p = y * torch.tensor([0.0, 0.0, 1.0]) + 0.01 * draw(500, 3, seed=2)
    r2 = predictability(p, y)["R2"]
    assert r2[2] > 0.9 and r2[0] < 0.1
    torch.testing.assert_close(by_predictability(b, r2).directions[:, 0], b.directions[:, 2])


def test_folds_never_divide_an_image_and_do_not_depend_on_the_others():
    image = np.repeat(np.arange(100), 3)
    f = folds(image, 5)
    assert all(len(set(f[image == i])) == 1 for i in range(100)) and set(f) == set(range(5))
    np.testing.assert_array_equal(folds(image[150:], 5), f[150:])


def test_ridge_finds_the_signal_and_its_left_out_predictions_are_honest():
    image = np.repeat(np.arange(200), 3)
    y = draw(200, 6)
    x = y[torch.as_tensor(image)] @ draw(6, 32, seed=1) + 0.5 * draw(600, 32, seed=2)
    targets = {"signal": y, "nothing": draw(200, 6, seed=3)}
    probes, held, info = ridge(x, targets, image, keep=("signal", "nothing"))
    want = y[torch.as_tensor(image)]
    assert predictability(held["signal"], want)["R2"].min() > 0.8
    assert predictability(held["nothing"], targets["nothing"][torch.as_tensor(image)])["R2"].max() < 0.1
    assert info["nothing"]["relative alpha"] > info["signal"]["relative alpha"]
    assert info["nothing"]["gain to the size of the target"] > info["signal"]["gain to the size of the target"] >= 1 - 1e-3
    # the final probe is the ridge of Stage 7.10 on all rows, and a linear layer can take it over
    s = build_ridge_system(lambda k: x[k], {"signal": lambda k: want[k]}, stimulus_weights(image), device=x.device, per_feature_scale=False)
    torch.testing.assert_close(probes["signal"](x), solve_ridge(s, "signal", info["signal"]["relative alpha"])(x), atol=1e-5, rtol=0)
    head = torch.nn.Linear(32, 6)
    with torch.no_grad():
        for p, v in zip((head.weight, head.bias), probes["signal"].folded_linear()):
            p.copy_(v)
    torch.testing.assert_close(head(x), probes["signal"](x), atol=1e-5, rtol=0)
    with pytest.raises(ValueError):
        ridge(x, {"signal": want}, image)


def test_spatial_targets_survive_their_code():
    field = draw(4, 256, 8)
    s = pooled(field, 4)
    torch.testing.assert_close(decoded("4x4", coded("4x4", s)), s, atol=1e-5, rtol=0)
    torch.testing.assert_close(decoded("2x2", coded("4x4", s)), halved(s), atol=1e-5, rtol=0)


def test_windows_that_share_samples_are_refused():
    disjoint(np.array([0, 500, 0]), np.array([1, 1, 2]), 500)
    with pytest.raises(ValueError):
        disjoint(np.array([0, 499]), np.array([1, 1]), 500)


def test_the_basis_of_wide_features_is_that_of_the_covariance():
    x = draw(60, 200) * torch.linspace(3, 0.1, 200)
    wide, full = Basis.wide(x, 10), Basis.fit(x)
    torch.testing.assert_close(wide.variance, full.variance[:10])
    torch.testing.assert_close(wide.encode(x, 10).abs(), full.encode(x, 10).abs(), atol=1e-4, rtol=0)
    assert Basis.wide(x, 100).directions.shape[1] == 59


def test_scores_of_attributes():
    label = torch.tensor([1, 1, -1, -1])
    s = binary_scores(torch.tensor([0.9, 0.4, 0.6, 0.1]), label, 0.5)
    assert s["ROC-AUC"] == 0.75 and s["balanced accuracy"] == 0.5 and s["average precision"] == pytest.approx((1 + 2 / 3) / 2)
    assert binary_scores(torch.zeros(4), label, 0.5)["ROC-AUC"] == 0.5
    assert "ROC-AUC" not in binary_scores(torch.zeros(2), torch.ones(2), 0)
    y = torch.linspace(0, 1, 20)
    v = value_scores(y**3, y)
    assert v["Spearman"] == pytest.approx(1) and v["Pearson"] < 1


def test_appearance_points_the_right_way():
    x = torch.full((2, 3, 64, 64), 0.5)
    x[0, :, 20:30, 50:60] = 1.0  # an object at the upper right
    x[1, 0] = 0.9
    a = appearance(x)
    assert a["edges, horizontal position"][0] > 0.4 and a["edges, vertical position"][0] < -0.1
    assert a["red against green"][1] > 0.3 and a["left-right symmetry"][0] < 0.5
