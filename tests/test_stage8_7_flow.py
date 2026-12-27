"""Stage 8.7, phase F: residual diffusion of one level."""

import numpy as np
import pytest
import torch

from mindseye.stage8_7_flow import apart, bridge, levels_of_noise, noise, target_of
from mindseye.stage8_7_model import Loop
from test_stage8_7_loop import CFG, space


@pytest.fixture(scope="module")
def loop():
    torch.manual_seed(1)
    return Loop(space(), CFG["model"]).eval()


def sources(level, n=3):
    there = torch.ones(n, 63, dtype=torch.bool)
    none = lambda k: (torch.zeros(n, k, 768), torch.zeros(n, k, dtype=torch.bool))  # noqa: E731
    if level == "u":
        return {"raw": (torch.randn(n, 10, 128), torch.ones(n, 10, dtype=torch.bool)), "u_self": none(63), "d_to_u": none(16)}
    return {"u": (torch.randn(n, 63, 768), there), "d_self": none(16), "i_to_d": none(16)}


def test_the_exact_target_recovers_the_teacher_in_both_levels(loop):
    """Coordinates: a corrector that emits the target residual returns the teacher, if no cap is reached."""
    s = loop.space
    for level, n in (("u", 63), ("d", 16)):
        anchor = torch.randn(3, n, 768)
        teacher = anchor + 1e-3 * torch.randn(3, n, 768)
        r = target_of(s, level, teacher, anchor)
        assert not r.requires_grad
        if level == "u":
            from mindseye.stage8_7_model import limited

            change, rms = limited(r * s.u_residual, s.u_cap, torch.ones(3, 63, dtype=torch.bool))
            out = anchor + change / s.u_scale
            assert (rms < s.u_cap).all()
        else:
            out, _, rms = loop.moved_d(anchor, r)
            assert (rms[0] < s.g_cap).all() and (rms[1] < s.s_cap).all()
        torch.testing.assert_close(out, teacher, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("level", ["u", "d"])
def test_an_untrained_diffusion_returns_its_anchor_for_every_noise(loop, level):
    anchor, note = torch.randn(3, 63 if level == "u" else 16, 768), torch.full((3, 2), 0.5)
    for k in range(2):
        start = torch.randn_like(anchor) * 5
        out = loop.level_u(anchor, sources("u"), torch.ones(3, 63, dtype=torch.bool), note, start)[0] if level == "u" else loop.level_d(anchor, sources("d"), note, start)[0]
        assert torch.equal(out, anchor)


def test_the_target_reaches_the_loss_and_never_the_rollout(loop):
    anchor, note, src = torch.randn(3, 16, 768, requires_grad=True), torch.full((3, 2), 0.5), sources("d")
    torch.nn.init.normal_(loop.d.out.weight, std=0.01)
    eps, s, path = torch.randn(3, 16, 768), torch.tensor([0.0, 0.3, 0.8]), []
    before, _, _, ctx = loop.level_d(anchor, src, note, eps, path)
    assert len(path) == CFG["model"]["D"]["steps"]
    a, b = (bridge(loop.d, target_of(loop.space, "d", torch.randn(3, 16, 768), anchor), eps, s, anchor, ctx, note) for _ in range(2))
    assert a.shape == (3,) and not torch.equal(a, b)
    a.sum().backward()
    assert anchor.grad is None and loop.d.out.weight.grad.any() and loop.d.maps["u"].weight.grad is None  # the condition is detached
    assert torch.equal(before, loop.level_d(anchor, src, note, eps)[0])
    loop.zero_grad(set_to_none=True)
    one = loop.d(eps, torch.full((3,), 0.25), anchor, ctx, note)  # one noise level per row is the same as one for all
    torch.testing.assert_close(one, loop.d(eps, 0.25, anchor, ctx, note), atol=1e-5, rtol=1e-4)
    torch.nn.init.zeros_(loop.d.out.weight)


def test_noise_depends_on_its_key_only():
    r, e = np.array([3, 3, 7]), np.array([1000, 1500, 1000])
    a = noise("d", 0, "NOD", r, e, 33, 0)
    assert a.shape == (3, 16, 768) and torch.equal(a[1:], noise("d", 0, "NOD", r[1:], e[1:], 33, 0)) and abs(float(a.std()) - 1) < 0.02
    others = [noise("d", 1, "NOD", r, e, 33, 0), noise("d", 0, "THINGS", r, e, 33, 0), noise("d", 0, "NOD", r, e, 34, 0), noise("d", 0, "NOD", r, e, 33, 1)]
    assert all(abs(float((a * b).mean())) < 0.03 for b in [*others, a.roll(1, 0)])
    s = levels_of_noise(4000, (1, 2)).numpy()
    assert 0.22 < (s == 0).mean() < 0.28 and s.max() <= 0.8


def test_windows_do_not_overlap_and_all_updates_come_in_turn():
    parts = []
    for rec in range(3):
        for phase in (0, 5):
            n = 40
            parts.append({"recording": np.full(n, rec), "phase": np.full(n, phase), "end": 500 + phase + 100 * np.arange(n), "scored": np.arange(n) % 7 > 0})
    t = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    use, seen = np.arange(len(t["end"])), []
    for turn in range(10):
        rows = apart(t, use, turn, 33, (0, 5))
        for rec in range(3):
            assert (np.diff(np.sort(t["end"][rows[t["recording"][rows] == rec]])) >= 500).all()
        assert t["scored"][rows].all()
        seen += rows.tolist()
    assert sorted(seen) == np.flatnonzero(t["scored"]).tolist()
