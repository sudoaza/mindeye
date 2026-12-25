import argparse
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import mindseye.stage8_spatial as sp
from mindseye.stage5_ubm import AttentivePool
from mindseye.stage7_10_spatial import dct15_to_spatial, spatial_to_dct15
from mindseye.stage7_1_unified_base import reconstruct_native_base_latent
from mindseye.stage7_targets import decompose_dino_patches
from mindseye.stage8_stream import Span
from mindseye.stage8_training import PhasedOptimizer, window_keys
from mindseye.stage8_validity import interval

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_stage8_5 as s85  # noqa: E402


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def field(n=2, seed=0, d=768):
    x = torch.randn(n, 256, d, generator=gen(seed))
    return x - x.mean(1, keepdim=True)


def heads(limit=16, **k):
    torch.manual_seed(0)
    return sp.CoarseHead(AttentivePool(), torch.nn.Linear(768, 15 * 768)), sp.NativeHead(0.05, limit=limit, **k)


# -- fields -----------------------------------------------------------------


def test_decomposition_is_exact_and_zero_mean():
    x, m = torch.randn(2, 256, 768, generator=gen()), torch.randn(256, 768, generator=gen(1))
    g, s = decompose_dino_patches(x, m)
    assert s.mean(1).abs().max() < 1e-5
    torch.testing.assert_close(m + g[:, None] + s, x, atol=1e-5, rtol=1e-5)
    z = sp.composed(m, g, s, 1.0, 1.0)
    torch.testing.assert_close(z.flatten(2).transpose(1, 2), x, atol=1e-5, rtol=1e-5)


def test_an_impulse_stays_in_its_row_and_column():
    s = torch.zeros(1, 256, 768)
    s[0, 2 * 16 + 13] = 1.0  # row 2, column 13
    s -= s.mean(1, keepdim=True)
    assert int(sp.pooled(s, 4)[0, :, 0].argmax()) == 0 * 4 + 3
    assert int(sp.pooled(s, 8)[0, :, 0].argmax()) == 1 * 8 + 6
    up = sp.expanded(sp.pooled(s, 4))[0, :, 0].view(16, 16)
    row, col = divmod(int(up.argmax()), 16)
    assert row < 4 and col >= 12
    z = sp.composed(torch.zeros(256, 768), torch.zeros(1, 768), s, 1.0, 1.0)
    assert divmod(int(z[0, 0].argmax()), 16) == (2, 13)


def test_bands_sum_up_and_are_orthogonal():
    s = field()
    b = sp.bands(s)
    low = sp.repeated(b["4x4"])
    torch.testing.assert_close(low + b["mid"] + b["fine"], s, atol=1e-5, rtol=1e-5)
    for u, v in ((low, b["mid"]), (low, b["fine"]), (b["mid"], b["fine"])):
        assert abs(float((u * v).sum() / (u.norm() * v.norm()))) < 1e-5
    assert sp.pooled(b["within cells"], 4).abs().max() < 1e-5


def test_dct_round_trip_and_smoothing_of_the_old_compositor():
    c = torch.randn(3, 15, 768, generator=gen())
    torch.testing.assert_close(spatial_to_dct15(dct15_to_spatial(c)), c, atol=1e-4, rtol=1e-4)
    d, modes = torch.tensor([1, 0.926777, 0.75, 0.573223]), [(u, v) for u in range(4) for v in range(4)][1:]
    got = []
    for k in range(15):
        one = torch.zeros(1, 15, 768)
        one[0, k] = 1
        got.append(float(spatial_to_dct15(sp.pooled(sp.expanded(dct15_to_spatial(one)), 4))[0, k, 0]))
    want = sorted(float(d[u] * d[v]) for u, v in modes)
    np.testing.assert_allclose(sorted(got), want, atol=1e-4)
    assert min(got) == pytest.approx(0.3286, abs=1e-3)


def test_native_composition_equals_the_old_path():
    m, g, grid = torch.randn(256, 768, generator=gen()), torch.randn(2, 768, generator=gen(1)), torch.randn(2, 16, 768, generator=gen(2))
    grid -= grid.mean(1, keepdim=True)
    old = reconstruct_native_base_latent(g, grid, m, global_scale=1.194, spatial_scale=17.19)
    torch.testing.assert_close(sp.composed(m, g, sp.expanded(grid), 1.194, 17.19), old, atol=1e-5, rtol=1e-5)


def test_exchange_within_cells_keeps_the_means_only():
    s = field()
    t = sp.shuffled_within_cells(s, gen(3))
    torch.testing.assert_close(sp.pooled(t, 4), sp.pooled(s, 4), atol=1e-5, rtol=1e-4)
    assert not torch.allclose(t, s)
    torch.testing.assert_close(t.sort(1).values, s.sort(1).values)


# -- scores -----------------------------------------------------------------


def test_scores_of_perfect_empty_and_mirrored_predictions():
    y, c = field(4), torch.zeros(256, 768)
    s = sp.spatial_scores(0.1 * y, y, c)
    for k in sp.BANDS:
        torch.testing.assert_close(s[k], torch.ones(4).double(), atol=1e-5, rtol=0)
    assert (s["position accuracy 16x16"] == 1).all() and (s["right layout, not mirrored"] == 1).all()
    assert sp.best_gain(s["products/16x16"]) == pytest.approx(10, rel=1e-4)
    assert sp.relative_error(s["products/16x16"], 10) == pytest.approx(0, abs=1e-5)
    zero = sp.spatial_scores(torch.zeros_like(y), y, c)
    assert zero["16x16"].isnan().all() and sp.relative_error(zero["products/16x16"]) == pytest.approx(1)
    mirrored = y.unflatten(1, (16, 16)).flip(2).flatten(1, 2)
    assert (sp.spatial_scores(mirrored, y, c)["right layout, not mirrored"] == 0).all()


def test_nonfinite_predictions_and_targets_are_refused():
    y, c = field(2), torch.zeros(256, 768)
    bad = y.clone()
    bad[0, 0, 0] = float("nan")
    for pair in ((bad, y), (y, bad)):
        with pytest.raises(FloatingPointError):
            sp.spatial_scores(*pair, c)


def test_images_are_the_unit():
    v = torch.tensor([1.0, 0.0, 0.0, float("nan"), 1.0])
    stim, shown = torch.tensor([0, 0, 0, 1, 2]), torch.tensor([7, 7, 8, 9, 10])
    out = sp.by_image(v, stim, 4, shown)
    assert out[0] == 0.25 and out[1].isnan() and out[2] == 1 and out[3].isnan()
    assert sp.by_image(v, stim, 4)[0] == pytest.approx(1 / 3)
    paired = torch.cat([0.3 + 0.01 * torch.randn(50, generator=gen()), torch.tensor([float("nan")])])
    d = sp.bootstrap(paired)
    assert {k: v for k, v in d.items() if k != "p"} == pytest.approx(interval(paired, draws=5000))
    assert d["low"] > 0.29 and d["p"] < 0.001 and d["images"] == 50


# -- heads ------------------------------------------------------------------


@pytest.mark.parametrize("limit", [4, 8, 16])
def test_untrained_head_returns_the_coarse_field(limit):
    coarse, native = heads(limit)
    x, state = torch.randn(2, 63, 768, generator=gen()), torch.randn(2, 768, generator=gen(1))
    s0 = coarse(x)
    torch.testing.assert_close(native.eval()(x, state, s0), s0, atol=1e-6, rtol=1e-5)
    assert s0.mean(1).abs().max() < 1e-5


def test_limits_and_native_detail():
    _, native = heads()
    torch.nn.init.normal_(native.output.weight, std=0.1)
    x, state, zero = torch.randn(2, 63, 768, generator=gen()), torch.randn(2, 768, generator=gen(1)), torch.zeros(2, 256, 768)
    native.eval()
    full, four = native(x, state, zero), native(x, state, zero, limit=4)
    delta = native.correction(x, state)
    torch.testing.assert_close(four, sp.expanded(sp.pooled(delta, 4)), atol=1e-5, rtol=1e-4)
    assert sp.bands(full)["within cells"].norm() > 0.1 * full.norm()
    pattern = sp.bands(field(2, 5))["within cells"]  # anything the layer can emit is a combination of 256 query states
    assert sp.pooled(pattern, 4).abs().max() < 1e-5 and native.output.weight.shape == (768, 256)


def test_gradient_reaches_native_detail_first_and_the_rest_after_one_step():
    coarse, native = heads()
    x, state, y = torch.randn(4, 63, 768, generator=gen()), torch.randn(4, 768, generator=gen(1)), field(4, 2)
    g = native.groups()
    assert sum(len(v) for v in g.values()) == len(list(native.parameters())) and len(g["output"]) == 1
    opt = PhasedOptimizer(g, {"new": 1e-3, "undecayed": 1e-3, "output": 3e-3}, clip=1.0, warmup_fraction=0.05, floor=0.1, undecayed=("undecayed",))
    opt.start_phase(10)
    assert {q["name"]: q["weight_decay"] for q in opt.adam.param_groups} == {"new": 0.01, "undecayed": 0.0, "output": 0.01}
    s0, energy = coarse(x).detach(), {r: 1.0 for r in sp.RESOLUTIONS}

    def loss(weights):
        out = native(x, state, s0)
        return sum(sp.field_losses({r: sp.pooled(out, r) for r in weights}, y, torch.zeros(256, 768), energy, weights).values())

    fine = loss({16: 1.0})
    fine.backward()
    assert native.output.weight.grad.norm() > 0 and all(p.grad is None or p.grad.abs().max() == 0 for p in g["new"])
    opt.step()
    loss(sp.WEIGHTS).backward()
    assert all(torch.isfinite(p.grad).all() for p in native.parameters()) and all(p.grad.norm() > 0 for p in g["new"])
    assert all(p.grad is None for p in coarse.parameters())


def test_variants_of_a_seed_start_from_the_same_weights():
    full, coarse, blind = heads(16)[1], heads(4)[1], heads(16, eeg_tokens=False)[1]
    for other in (coarse, blind):
        assert all(torch.equal(v, full.state_dict()[k]) for k, v in other.state_dict().items())
    x, state, zero = torch.randn(2, 63, 768, generator=gen()), torch.randn(2, 768, generator=gen(1)), torch.zeros(2, 256, 768)
    torch.nn.init.normal_(blind.output.weight)
    blind.eval()
    assert torch.equal(blind(x, state, zero), blind(-x, state, zero)) and "token_in.1.weight" not in blind.state_dict()


def test_loss_is_zero_for_the_target_and_uses_the_training_mean():
    y, c = field(3), field(1, 9)[0]
    energy = {r: float((sp.pooled(y, r) - sp.pooled(c[None], r)).pow(2).mean()) for r in sp.RESOLUTIONS}
    same = sp.field_losses({r: sp.pooled(y, r) for r in sp.RESOLUTIONS}, y, c, energy, sp.WEIGHTS)
    assert sum(same.values()) == pytest.approx(0, abs=1e-5)
    mean = sp.field_losses({4: sp.pooled(c[None].expand(3, -1, -1), 4)}, y, c, energy, {4: 1.0})
    assert float(mean["4x4"]) == pytest.approx(1 + sp.ENERGY_WEIGHT, abs=1e-3)


def test_checksums():
    a, b = heads()[0], heads()[0]
    assert sp.state_digest(a) == sp.state_digest(b)
    with torch.no_grad():
        b.ridge.bias[0] += 1e-6
    assert sp.state_digest(a) != sp.state_digest(b)


def test_interrupted_training_ends_with_the_same_weights(tmp_path):
    x, y = torch.randn(32, 6, generator=gen()), torch.randn(32, 2, generator=gen(1))
    epochs = [[torch.randperm(32, generator=gen(e))[i : i + 12] for i in range(0, 32, 12)] for e in range(4)]  # last batch is short

    def run(path, stop=None):
        torch.manual_seed(3)
        m = torch.nn.Sequential(torch.nn.Linear(6, 16), torch.nn.Dropout(0.3), torch.nn.Linear(16, 2))
        opt = PhasedOptimizer({"all": list(m.parameters())}, {"all": 1e-2}, clip=1.0, warmup_fraction=0.05, floor=0.1)
        return sp.train_head(m, opt, epochs, lambda i: {"mse": (m(x[i]) - y[i]).pow(2).mean()},
                             lambda: {"score": -float((m(x) - y).pow(2).mean())}, lambda s: True, path, "d", measure_every=2, stop_after=stop)

    whole, report = run(tmp_path / "a.pt")
    run(tmp_path / "b.pt", stop=2)
    parts, resumed = run(tmp_path / "b.pt")
    assert all(torch.equal(whole[k], parts[k]) for k in whole) and report["checks"] == resumed["checks"]
    assert report["steps"] == 12 and [c["epoch"] for c in report["checks"]] == list(range(5))
    with pytest.raises(ValueError):
        torch.manual_seed(3)
        m = torch.nn.Linear(6, 2)
        sp.train_head(m, PhasedOptimizer({"all": list(m.parameters())}, {"all": 1e-2}, clip=1.0, warmup_fraction=0.05, floor=0.1), epochs,
                      lambda i: {}, dict, bool, tmp_path / "a.pt", "another run")


def test_nonfinite_losses_stop_training(tmp_path):
    m = torch.nn.Linear(2, 1)
    opt = PhasedOptimizer({"all": list(m.parameters())}, {"all": 1e-2}, clip=1.0, warmup_fraction=0.05, floor=0.1)
    with pytest.raises(FloatingPointError):
        sp.train_head(m, opt, [[0]], lambda i: {"x": m(torch.ones(1, 2)).sum() * float("nan")}, lambda: {"score": 0.0}, lambda s: True, tmp_path / "c.pt", "d")


# -- windows and the recording clock ----------------------------------------


def test_overlap_is_half_open_and_per_recording():
    a, b = (np.array([0, 100, 0]), np.array([100, 200, 100])), (np.array([100]), np.array([150]))
    assert sp.overlapping(a, np.array([1, 1, 2]), b, np.array([1])).tolist() == [False, True, False]
    lo, hi = sp.window_union(np.array([1000, 1002]), (560, 460))
    assert lo.tolist() == [192, 192] and hi.tolist() == [312, 312]


def test_ticks_follow_the_recording_clock_across_spans():
    spans = [Span(0, 10_015, 11_800), Span(0, 12_305, 13_500)]
    for phase in (0, 20, 40, 60, 80):
        t = sp.recording_ticks(spans, phase)
        assert ((t + 500) % 100 == phase).all() and (np.diff(t) % 100 == 0).all()
        assert all(any(s.start <= v and v + 500 <= s.stop for s in spans) for v in t)
    assert len(sp.recording_ticks([Span(0, 0, 500)], 0)) == 1 and not len(sp.recording_ticks([Span(0, 0, 500)], 20))


def test_ties_go_to_the_earlier_side_and_each_event_gets_one_update():
    ends = np.arange(1000, 3000, 100)
    onset = np.array([540, 640, 700, 5000])  # best ends 1050, 1150, 1210
    assert sp.nearest_tick(onset, ends, 510, 50).tolist() == [0, 1, 2, -1]
    assert sp.nearest_event(np.array([490, 690]), np.array([1100, 1000, 1600]), 510, 100).tolist() == [0, 0, -1]
    assert sp.nearest_event(np.zeros(0, int), ends, 510, 100).tolist() == [-1] * len(ends)


def test_order_of_identities_is_fixed():
    ids = range(970)
    order = sp.hashed_order(ids)
    assert sorted(order) == list(ids) and order == sp.hashed_order(reversed(ids)) and order != list(ids)


def test_one_row_per_image_is_balanced_over_subjects():
    rows = {"subject": np.array([0, 0, 0, 0, 1, 1, 1]), "image": np.array([5, 5, 6, 7, 5, 8, 9])}
    out = s85.one_per_image(rows, 4)
    assert len(set(out["image"].tolist())) == 4 and np.bincount(out["subject"]).tolist() == [2, 2]
    assert len(s85.one_per_image(rows, 99)["image"]) == 5


def test_targets_outside_a_bank_are_refused():
    b = s85.Bank({"ids": torch.tensor([3, 7]), "global": torch.zeros(2, 4), "field": torch.tensor([[1.0], [float("nan")]])}, torch.device("cpu"))
    assert b.at(np.array([7, 3])).tolist() == [1, 0]
    for image in (4, 9):
        with pytest.raises(KeyError):
            b.at(np.array([3, image]))
    with pytest.raises(FloatingPointError):
        b.y(torch.tensor([1]))


def test_held_rows_need_a_decision(tmp_path):
    lab = s85.Lab(argparse.Namespace(out_dir=tmp_path))
    for name in ("held", "held_bank", "manifest"):
        with pytest.raises(FileNotFoundError):
            getattr(lab, name)


def test_noise_keys_do_not_depend_on_the_batch():
    one = window_keys(["a", "b"], [1, 2], np.array([[10], [20]]), 5)[:, 0]
    assert one.tolist() == window_keys(["b", "a"], [2, 1], np.array([[20], [10]]), 5)[:, 0].flip(0).tolist() and one[0] != one[1]
    assert one[0] != window_keys(["a"], [1], np.array([[10]]), 6)[0, 0]
