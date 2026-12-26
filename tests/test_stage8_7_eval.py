"""Stage 8.7: which presentations are averaged together."""

import numpy as np
import pytest

from mindseye.stage8_7_eval import KINDS, combine

RNG = np.random.default_rng(0)
IMAGE, PERSON, RUN = RNG.integers(0, 12, 400), RNG.integers(0, 5, 400), RNG.integers(0, 3, 400)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("k", [2, 3])
def test_combinations_hold_what_their_kind_promises(kind, k):
    rows, group = combine(IMAGE, PERSON, RUN, k, kind, limit=20)
    assert len(rows) and len(rows) == len(group) and np.bincount(group).max() <= 20 and np.bincount(group).min() >= 1
    assert (IMAGE[rows] == IMAGE[rows[:, :1]]).all() and len(np.unique(np.sort(rows, 1), axis=0)) == len(rows)
    different = lambda v: all(len(set(r)) == k for r in v[rows].tolist())  # noqa: E731
    same = lambda v: (v[rows] == v[rows[:, :1]]).all()  # noqa: E731
    assert different(np.arange(400))
    assert {"same run": lambda: same(PERSON) and same(RUN), "across runs": lambda: same(PERSON) and different(RUN), "different participants": lambda: different(PERSON)}[kind]()
    for g in np.unique(group):
        assert len(np.unique(IMAGE[rows[group == g]])) == 1


def test_small_groups_are_complete_and_missing_cells_are_empty():
    image, person, run = np.zeros(5, int), np.zeros(5, int), np.array([0, 0, 1, 1, 2])
    assert len(combine(image, person, run, 2, "same run")[0]) == 2 and len(combine(image, person, run, 2, "across runs")[0]) == 8
    assert combine(image, person, run, 2, "different participants")[0].shape == (0, 2)
    assert combine(image, person, run, 4, "across runs")[0].shape == (0, 4)


def test_simple_history_never_crosses_a_reset_and_never_reads_ahead():
    import torch

    from mindseye.stage8_7_eval import ema, history, mix, switch_errors

    prior = np.array([0, 1, 2, 0, 1, 0])
    past = history(prior, 3)
    assert past.tolist() == [[0, -1, -1], [1, 0, -1], [2, 1, 0], [3, -1, -1], [4, 3, -1], [5, -1, -1]]
    x = torch.tensor([[1.0], [2.0], [4.0], [10.0], [20.0], [7.0]])
    taps, valid = x[torch.as_tensor(np.maximum(past, 0))], torch.as_tensor(past >= 0)
    assert mix(taps, valid, torch.full((3,), 1 / 3))[:, 0].tolist() == pytest.approx([1, 1.5, 7 / 3, 10, 15, 7])
    assert mix(taps, valid, torch.tensor([0.0, 1.0, 0.0]))[:, 0].tolist() == [1, 1, 2, 10, 10, 7]  # the last one, or the current one at a cold start
    out = ema(x, prior, 0.5)
    assert out[:, 0].tolist() == [1, 1.5, 2.75, 10, 15, 7]
    later = x.clone()
    later[2:] += 100
    assert torch.equal(ema(later, prior, 0.5)[:2], out[:2])
    a, b = torch.tensor([[1.0, 0.0]]), torch.tensor([[0.0, 1.0]])
    assert [float(switch_errors(p, a, b)) for p in (a, b, a + b)] == [0.0, 1.0, 0.5]


def test_nan_is_never_a_correct_answer_and_an_invalid_tap_is_never_read():
    import torch

    from mindseye.stage8_7_eval import mix, switch_errors

    a, b = torch.tensor([[1.0, 0.0]]), torch.tensor([[0.0, 1.0]])
    with pytest.raises(FloatingPointError):
        switch_errors(torch.full((1, 2), torch.nan), a, b)
    x, valid, w = torch.tensor([[[1.0], [torch.nan]]]), torch.tensor([[True, False]]), torch.tensor([0.5, 0.5])
    assert mix(x, valid, w).item() == 1
    with pytest.raises(FloatingPointError):
        mix(x, torch.tensor([[True, True]]), w)


def test_the_shuffle_stays_on_its_clock_and_away_from_the_image():
    from mindseye.stage8_7_eval import elsewhere

    end = np.concatenate([np.arange(300) * 100, np.arange(200) * 100 + 20, np.arange(30) * 100])
    place, image = np.repeat([0, 1, 2], [300, 200, 30]), np.concatenate([np.arange(300) // 15, np.arange(200) // 15, np.zeros(30, int)])
    d = elsewhere(place, end, image)
    assert d.shape == (3, 530) and (d[:, place == 2] == -1).all() and (d[:, place < 2] >= 0).mean() > 0.95
    s, k = np.nonzero(d >= 0)
    o = d[s, k]
    assert (place[o] == place[k]).all() and (np.abs(end[o] - end[k]) >= 5000).all() and (image[o] != image[k]).all()


def test_paired_test_and_holm():
    import torch

    from mindseye.stage8_7_eval import holm, paired

    v = torch.tensor(RNG.normal(0.5, 1, 200))
    r, none = paired(torch.cat([v, torch.tensor([torch.nan])])), paired(torch.tensor(RNG.normal(0, 1, 200)))
    assert r["images"] == 200 and r["low"] < r["mean"] < r["high"] and r["p"] < 0.001 < none["p"] and r == paired(v)
    with pytest.raises(FloatingPointError):
        paired(torch.tensor([1.0, torch.inf]))
    assert holm({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})
    with pytest.raises(ValueError):
        holm({"a": float("nan")})
