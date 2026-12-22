"""CPU tests for the Stage 7.11 global audit, temporal probes and recognition sheet."""

import numpy as np
import pytest
import torch

from mindseye.stage7_10_spatial import build_ridge_system, select_ridge
from mindseye.stage7_11_global import (
    ATTRIBUTES,
    SPATIAL_GROUPS,
    component_predictability,
    design_recognition_sheet,
    fuse_least_squares,
    image_attributes,
    lagged_images,
    latency_centroids,
    open_set_ranks,
    score_recognition_sheet,
    select_ridge_groups,
    trial_loss_reasons,
    vector_metrics,
)

CPU = torch.device("cpu")


def test_spatial_groups_partition_the_modes():
    assert sorted(i for g in SPATIAL_GROUPS.values() for i in g) == list(range(15))
    assert [len(SPATIAL_GROUPS[k]) for k in ("left_right", "up_down", "symmetric")] == [8, 4, 3]


def test_grouped_ridge_matches_separate_selection():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(400, 12, generator=g)
    w = torch.randn(12, 6, generator=g)
    y = x @ w + torch.randn(400, 6, generator=g) * torch.tensor([0.1, 0.1, 0.1, 30.0, 30.0, 30.0])
    ones = np.ones(300)
    system = build_ridge_system(lambda s: x[:300][s], {"y": lambda s: y[:300][s]}, ones, device=CPU)
    probes, info = select_ridge_groups(
        system, lambda s: x[300:][s], lambda s: y[300:][s], np.ones(100), {"a": [0, 1, 2], "b": [3, 4, 5]}
    )
    for k, c in {"a": slice(0, 3), "b": slice(3, 6)}.items():
        sub = build_ridge_system(lambda s: x[:300][s], {"y": lambda s, c=c: y[:300][s][:, c]}, ones, device=CPU)
        ref, _ = select_ridge(sub, "y", lambda s: x[300:][s], lambda s, c=c: y[300:][s][:, c], np.ones(100))
        assert probes[k].relative_alpha == ref.relative_alpha
        assert torch.allclose(probes[k](x), ref(x), atol=1e-4)
    assert info["a"]["relative_alpha"] < info["b"]["relative_alpha"]


def test_common_scale_keeps_the_variance_profile():
    x = torch.randn(500, 3) * torch.tensor([10.0, 1.0, 0.1])
    s = build_ridge_system(lambda sl: x[sl], {"y": lambda sl: x[sl]}, np.ones(500), device=CPU, per_feature_scale=False)
    assert torch.allclose(s.sd_x, s.sd_x[:1].expand(3))
    assert s.gram[0, 0] > 50 * s.gram[1, 1]


def test_fusion_recovers_weights():
    a, b = torch.randn(300, 5), torch.randn(300, 5)
    mu = torch.full((5,), 2.0)
    y = mu + 0.3 * a + 0.7 * b
    assert np.allclose(fuse_least_squares([mu + a, mu + b], y, mu, np.ones(300)), [0.3, 0.7], atol=1e-3)


def test_vector_metrics_perfect_constant_and_random():
    gt = torch.randn(200, 16)
    mu = torch.zeros(16)
    m, per = vector_metrics(gt, gt, mu)
    assert m["two_way"] == 1.0 and m["top1"] == 1.0 and m["r2"] == pytest.approx(1.0) and per["cosine"].shape == (200,)
    m, _ = vector_metrics(torch.zeros(200, 16), gt, mu)
    assert m["two_way"] == pytest.approx(0.5) and m["top1"] == 0.0 and abs(m["r2"]) < 1e-6
    assert vector_metrics(torch.randn(200, 16), gt, mu)[0]["two_way"] == pytest.approx(0.5, abs=0.06)


def test_component_predictability_counts_only_signal():
    g = torch.Generator().manual_seed(1)
    gt = torch.randn(400, 20, generator=g)
    preds = {s: torch.cat([gt[:, :4], torch.zeros(400, 16)], 1) + torch.randn(400, 20, generator=g) for s in ("a", "b")}
    out = component_predictability(preds, gt, torch.zeros(20), torch.eye(20))
    assert 4 <= out["n_significant_bh05"] <= 6
    assert min(out["pearson"][:4]) > 0.5 > max(out["pearson"][4:])


def test_open_set_ranks():
    text = np.eye(6)
    kw = {"image_center": np.zeros(6), "text_center": np.zeros(6)}
    assert open_set_ranks(text[None, [2, 5]], text, [2, 5], **kw).tolist() == [[1, 1]]
    assert open_set_ranks(np.zeros((1, 6)), text, [3], **kw).tolist() == [6]  # ties never count as a hit


def test_latency_centroid_orders_targets():
    rng = np.random.default_rng(0)
    noise = lambda: rng.normal(0, 0.1, (5, 300))  # noqa: E731
    early = np.array([0.1, 0.3, 0.1, 0, 0])[:, None] + noise()
    late = np.array([0, 0, 0.1, 0.3, 0.1])[:, None] + noise()
    out = latency_centroids({"lr": early, "clip": late}, [50, 150, 250, 350, 450], reference="lr")
    assert out["clip"]["minus_reference_ci95"][0] > 0
    assert out["lr"]["minus_reference_ms"] == 0


def test_image_attributes_signs():
    rgb = torch.zeros(1, 3, 64, 64)
    rgb[:, 0, :, 32:] = 1.0  # red right half
    a = dict(zip(ATTRIBUTES, image_attributes(rgb)[0].tolist()))
    assert a["luminance_left_right"] > 0 and a["red_green"] > 0 and a["blue_yellow"] < 0
    assert abs(a["luminance_up_down"]) < 1e-6 and abs(a["luminance_center_surround"]) < 1e-6
    assert abs(a["edges_left_right"]) < 0.02


EVENTS = [("r", 1.0 + 0.2 * k, name) for k, name in enumerate("abcRde")] + [("r", 9.0, "f"), ("q", 1.0, "a")]


def test_lagged_images_respect_gaps_and_recordings():
    out = lagged_images(EVENTS, [("r", 1.2), ("r", 9.0), ("q", 1.0)])
    assert out[0] == ["b", "f", "a"] and out[1] == ["c", None, None]
    assert out[-1] == ["a", None, None] and out[2] == ["R", None, None] and out[-2] == [None] * 3
    with pytest.raises(ValueError):
        lagged_images(EVENTS, [("r", 1.1)])


def test_trial_loss_reasons():
    out = trial_loss_reasons(EVENTS, set("abcdef"), {"R"}, {("r", 1.0), ("r", 9.0), ("q", 1.0)})
    assert out == {
        "scheduled": 7, "used_no_reserved_image_nearby": 3,
        "lost_reserved_image_inside_window": 2, "lost_inside_reserved_image_window_only": 2,
    }


def test_recognition_sheet_roundtrip():
    names = [f"c{i}" for i in range(50)] + ["c0", "c1"]
    key = design_recognition_sheet(names, ["x", "y"], per_condition=20)
    assert len({k["stimulus"] for k in key}) == 40 and all(len(set(k["options"])) == 5 for k in key)
    assert all(k["options"]["ABCDE".index(k["answer"])] == names[k["stimulus"]] for k in key)
    res = score_recognition_sheet({k["item"]: k["answer"].lower() for k in key if k["condition"] == "x"}, key)
    assert res["x"]["accuracy"] == 1.0 and res["y"]["accuracy"] == 0.0 and res["x"]["n"] == 20
