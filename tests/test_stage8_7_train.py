"""Stage 8.7: the order of training and the choice of the direct model."""

import numpy as np
import torch

from mindseye.stage8_7_train import exposure, family, gallery, identity_schedule, lanes, needs_tied, presentation_weights, task_loss
from mindseye.stage8_readout import readout_losses

RNG = np.random.default_rng(0)
IMAGE, PERSON = RNG.integers(0, 50, 600) * 3, RNG.integers(0, 4, 600)


def test_a_pass_shows_every_image_once_and_keeps_the_remainder():
    order = identity_schedule(IMAGE, PERSON, 10, 16, 1)
    ids = np.unique(IMAGE)
    for e in range(2):
        rows = order[4 * e : 4 * e + 4]
        assert (rows[:3] >= 0).all() and (rows[3] >= 0).sum() == len(ids) - 48
        np.testing.assert_array_equal(np.sort(IMAGE[rows[rows >= 0]]), ids)
    assert exposure(order, IMAGE, PERSON)["updates"] == 10
    np.testing.assert_array_equal(order, identity_schedule(IMAGE, PERSON, 10, 16, 1))


def test_an_image_goes_through_all_its_participants_before_one_repeats():
    order = identity_schedule(IMAGE, PERSON, 16, 16, 2)
    for i in np.unique(IMAGE):
        rows = [r for e in range(4) for r in order[4 * e : 4 * e + 4].ravel() if r >= 0 and IMAGE[r] == i]
        people = len(np.unique(PERSON[IMAGE == i]))
        assert len({int(PERSON[r]) for r in rows[:people]}) == min(people, len(rows))


def test_further_images_enlarge_the_choice_and_never_the_positive():
    g = torch.Generator().manual_seed(0)
    p, y, more = torch.randn(4, 8, generator=g), torch.randn(4, 8, generator=g), torch.randn(9, 8, generator=g)
    a, b = readout_losses(p, y, torch.zeros(8), torch.ones(8)), readout_losses(p, y, torch.zeros(8), torch.ones(8), negatives=more)
    assert b["retrieval"] > a["retrieval"] and b["cosine"] == a["cosine"]


def test_choice_prefers_the_simple_arm_and_needs_a_margin_over_the_parent():
    order = ("one", "eight")
    assert family({"one": 2.97, "eight": 3.0}, order, "parent", 2.7) == "one"
    assert family({"one": 2.9, "eight": 3.0}, order, "parent", 2.7) == "eight"
    assert family({"one": 2.72, "eight": 2.73}, order, "parent", 2.7) == "parent"
    assert needs_tied({"global": 0.006, "spatial": 0.0}, 1.05) and not needs_tied({"global": 0.006, "spatial": 0.0}, 1.3) and not needs_tied({"global": 0.004, "spatial": 0.001}, 1.0)


def test_lanes_keep_every_recording_whole_and_in_order():
    recordings, first = [], 0
    for n in (40, 7, 33, 16, 5):
        recordings.append(np.arange(first, first + n))
        first += n
    out = lanes(recordings, 3, 16, np.random.default_rng(1))
    assert out.shape[1:] == (16, 3)
    rows = out.reshape(-1, 3)
    np.testing.assert_array_equal(np.sort(rows[rows >= 0]), np.arange(first))
    for r in recordings:
        lane = [rows[:, j][rows[:, j] >= 0] for j in range(3)]
        assert any("".join(f",{v}" for v in r) + "," in "".join(f",{v}" for v in one) + "," for one in lane)


def test_a_presentation_counts_once():
    p = np.array([3, 3, 3, -1, 5, -1, 8, 8])
    w = presentation_weights(p)
    assert w[p == 3].sum() == w[p == 5].sum() == w[p == 8].sum() == 1 and not w[p < 0].any()


def test_the_task_loss_is_the_formula_of_the_plan_and_equals_the_old_loss():
    torch.manual_seed(0)
    y = {"glob": torch.randn(300, 768), "grid": torch.randn(300, 16, 768)}
    at, pool = torch.tensor([4, 9, 4, 120]), torch.arange(300)
    columns = gallery(at, pool, 128, (33, 1))
    assert len(columns.unique()) == 128 and torch.isin(at, columns).all() and torch.equal(columns, gallery(at, pool, 128, (33, 1)))
    g, s, one = torch.randn(4, 768), torch.randn(4, 16, 768), torch.ones(4)
    now = task_loss(g, s, at, columns, y, 2.0, one)
    other = columns[~torch.isin(columns, at)]
    old = readout_losses(g, y["glob"][at], torch.zeros(768), torch.ones(768), at, y["glob"][other])
    torch.testing.assert_close(now["global"], sum(old.values()))
    want = 1 - torch.nn.functional.cosine_similarity(s.flatten(1), y["grid"][at].flatten(1)) + 0.1 * (s - y["grid"][at]).square().mean((1, 2)) / 2
    torch.testing.assert_close(now["spatial"], 0.35 * want.mean())
    half = task_loss(g, s, at, columns, y, 2.0, torch.tensor([1.0, 0.0, 0.0, 0.0]))
    torch.testing.assert_close(half["global"], task_loss(g[:1], s[:1], at[:1], columns, y, 2.0, one[:1])["global"])
    with np.testing.assert_raises(ValueError):
        task_loss(g, s, at, other, y, 2.0, one)
    y["glob"][9] = torch.nan
    with np.testing.assert_raises(FloatingPointError):
        task_loss(g, s, at, columns, y, 2.0, one)


def test_a_presentation_counts_the_same_in_sparse_and_full_steps():
    torch.manual_seed(1)
    y, one = {"glob": torch.randn(40, 768), "grid": torch.randn(40, 16, 768)}, torch.ones(6)
    g, s, at, columns = torch.randn(6, 768), torch.randn(6, 16, 768), torch.arange(6), torch.arange(40)
    whole = task_loss(g, s, at, columns, y, 1.0, one, 3.0)
    parts = [task_loss(g[k], s[k], at[k], columns, y, 1.0, one[k], 3.0) for k in (slice(0, 1), slice(1, 6))]
    for n in whole:
        torch.testing.assert_close(parts[0][n] + parts[1][n], whole[n])
        torch.testing.assert_close(whole[n], 2 * task_loss(g, s, at, columns, y, 1.0, one)[n])
