"""Stage 8.7: intervals, roles and the clock of a recording."""

import numpy as np
import pytest

from mindseye.stage8_7_stream import common, divide, label, lengths, merged, minus, partition, quality, row_digest, ticks, union
from mindseye.stage8_stream import window_quality


def test_intervals_agree_with_a_mask_of_samples():
    rng = np.random.default_rng(0)
    mask = lambda v: np.bincount(np.concatenate([np.arange(a, b) for a, b in v] or [np.zeros(0, int)]), minlength=3000) > 0  # noqa: E731
    for _ in range(50):
        a, b = (union([(s, s + n) for s, n in zip(rng.integers(0, 2500, 6), rng.integers(1, 400, 6))]) for _ in range(2))
        np.testing.assert_array_equal(mask(minus(a, b)), mask(a) & ~mask(b))
        assert common(a, b) == (mask(a) & mask(b)).sum()


def test_roles_never_share_a_sample_and_reserved_samples_belong_to_nobody():
    parts = divide(20_000, 1_000, [(5_003, 5_503)], {"selection": [(4_000, 6_000), (9_000, 9_900)], "calibration": [(5_900, 6_400)]})
    assert parts["selection"] == [(4_000, 5_000), (5_505, 6_000), (9_000, 9_900)] and parts["calibration"] == [(6_000, 6_400)]
    assert parts["fit"] == [(1_000, 4_000), (6_400, 9_000), (9_900, 20_000)]


@pytest.mark.parametrize("phase", [0, 35, 95])
def test_quality_of_blocks_equals_the_check_of_single_windows(phase):
    x = np.random.default_rng(1).normal(size=(63, 2_000)).astype(np.float16)
    x[3, 400:520], x[7, 900:960], x[9, 1500] = 0.5, 20.0, np.nan
    starts = np.arange(phase, 10_000 - 500 + 1, 100)
    np.testing.assert_array_equal(quality(x, phase)[: len(starts)], window_quality(x, starts))
    assert 0 < quality(x, phase).sum() < len(starts)


def test_clock_follows_the_recording_and_restarts_only_at_gaps_and_bad_windows():
    x = np.random.default_rng(2).normal(size=(63, 2_000)).astype(np.float32)
    x[0, 1_000] = np.nan  # at 5000 ms
    t = ticks([(1_010, 3_000), (4_000, 7_000)], quality(x, 20), 20)
    assert (t.end % 100 == 20).all() and t.end[0] == 1_520
    assert t.rejected == 5 and not ((t.end > 5_000) & (t.end - 500 <= 5_000)).any()
    np.testing.assert_array_equal(t.end[t.prior == 0], [1_520, 4_520, 5_520])
    np.testing.assert_array_equal(t.fresh, np.where(t.prior == 0, 500, 100))
    assert lengths(t).sum() == len(t) and len(lengths(t)) == 3


def test_label_takes_the_earlier_event_in_a_tie_and_only_wanted_events():
    t = ticks([(0, 3_000)], quality(np.random.default_rng(3).normal(size=(63, 600)), 0), 0)
    onset = np.array([140, 240, 1_000])
    k = label(t, onset, np.array([True, True, False]), 510, 50)
    assert dict(zip(t.end.tolist(), k.tolist()))[700] == 0  # 140 + 510 and 240 + 510 are both 50 ms away
    assert (k == 2).sum() == 0 and set(k.tolist()) == {-1, 0, 1}


def test_presentations_cannot_be_added_twice_and_the_digest_ignores_order():
    a, b = ({k: np.array(v) for k, v in (("subject", [s, s]), ("rec", [0, 0]), ("onset", [10, 20]), ("image", [1, 2]))} for s in (0, 1))
    assert row_digest(merged(a, b)) == row_digest(merged(b, a))
    with pytest.raises(ValueError, match="added twice"):
        merged(merged(a, b), b)


def test_an_image_gets_its_highest_role_in_all_participants():
    shown = {("sub-01", 1): ["a", "b"], ("sub-01", 7): ["c"], ("sub-02", 6): ["a"], ("sub-02", 7): ["b"]}
    got = partition(shown, {1: "fit", 6: "inner", 7: "outer"}, ("outer", "inner", "calibration", "fit"))
    assert got == {"a": "inner", "b": "outer", "c": "outer"}


def test_an_inner_state_holds_no_sample_of_a_training_window():
    trained = [(1000, 1600), (2503, 2797)]
    plain, cut = (divide(6000, 0, [(4000, 4500)], {"selection": [(1400, 3000)]}, t) for t in ((), trained))
    assert common(plain["selection"], union(trained)) > 0 == common(cut["selection"], union(trained))
    assert cut["fit"] == plain["fit"] and cut["selection"] == [(1600, 2500), (2800, 3000)]
