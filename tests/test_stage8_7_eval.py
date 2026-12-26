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
