"""Gradient diagnostics must sample both datasets in an alternating plan."""
from mindseye.stage8_7_loop import Gradients


def test_audits_cover_both_sides_of_an_alternating_plan():
    sampler = Gradients({})
    assert [i for i in range(600) if sampler.due(i)] == [0, 101, 200, 301, 400, 501]
    assert all(Gradients({}, every=1).due(i) for i in range(6))
    assert [i for i in range(10) if Gradients({}, every=3).due(i)] == [0, 3, 6, 9]
