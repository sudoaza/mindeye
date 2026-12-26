"""Stage 8.7: the order of training and the choice of the direct model."""

import numpy as np
import torch

from mindseye.stage8_7_train import exposure, family, identity_schedule, needs_tied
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
