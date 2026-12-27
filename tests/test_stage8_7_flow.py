"""Stage 8.7, phase F: residual diffusion of one level."""

import numpy as np
import pytest
import torch

from mindseye.stage8_7_flow import apart, balanced, bridge, coverage, levels_of_noise, noise, target_of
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


def table(recordings=3, n=40, phases=(0, 5)):
    parts = [{"recording": np.full(n, rec), "phase": np.full(n, p), "end": 500 + p + 100 * np.arange(n), "scored": np.arange(n) % 7 > 0, "person": np.full(n, rec % 2),
              "presentation": 100 * rec + np.arange(n) // 6, "image": (100 * rec + np.arange(n) // 6) % 150} for rec in range(recordings) for p in phases]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def gradients(terms, most=2.0):
    p = [torch.nn.Parameter(torch.zeros(2)), torch.nn.Parameter(torch.zeros(1))]
    told = balanced({k: (torch.cat(p) * torch.tensor(v)).sum() for k, v in terms.items()}, p, ("recovery", "bridge"), most)
    return torch.cat([q.grad for q in p]).tolist(), told


def test_the_task_gradient_is_limited_by_what_restores_the_tokens():
    g, told = gradients({"task": [30.0, 0.0, 40.0], "recovery": [0.0, 1.0, 0.0], "bridge": [0.0, 2.0, 0.0], "keep": [0.5, 0.0, 0.0]})
    assert told["scale of the task"] == pytest.approx(2 * 3 / 50) and told["norm, restoration"] == pytest.approx(3) and told["norm, task"] == pytest.approx(50)
    assert g == pytest.approx([30 * 0.12 + 0.5, 3.0, 40 * 0.12])  # only the task is scaled
    g, told = gradients({"task": [1.0, 0.0, 0.0], "recovery": [0.0, 3.0, 0.0]})  # below the limit nothing changes; the control has no bridge
    assert told["scale of the task"] == 1 and g == [1.0, 3.0, 0.0]


@pytest.mark.parametrize("terms", [{"task": [3.0, 0.0, 4.0], "keep": [0.0, 1.0, 0.0]}, {"task": [3.0, 0.0, 4.0], "recovery": [0.0, 0.0, 0.0], "keep": [0.0, 1.0, 0.0]}])
def test_without_a_restoring_gradient_the_task_stays(terms):
    g, told = gradients(terms)
    assert g == [3.0, 1.0, 4.0] and told["scale of the task"] == 1


def test_zero_and_conflicting_gradients():
    g, told = gradients({"task": [0.0, 0.0, 0.0], "recovery": [0.0, 2.0, 0.0]})
    assert g == [0.0, 2.0, 0.0] and told["scale of the task"] == 1
    g, told = gradients({"task": [-10.0, 0.0, 0.0], "recovery": [1.0, 0.0, 0.0]})  # opposite: reported, not projected
    assert g == pytest.approx([-1.0, 0.0, 0.0]) and told["cosine, task and restoration"] == pytest.approx(-1) and told["scale of the task"] == pytest.approx(0.2)
    with pytest.raises(FloatingPointError):
        gradients({"task": [float("nan"), 0.0, 0.0]})


def test_coverage_counts_unique_eeg_and_refuses_overlap_in_a_pass():
    t = table()
    use = np.arange(len(t["end"]))
    passes = [apart(t, use, k, 33, (0, 5)) for k in range(2)]
    c = coverage(t, use, passes)
    assert c["smallest distance within a pass, ms"] >= 500 and c["windows read"] == c["different windows"] == sum(map(len, passes))
    assert c["different seconds of EEG, mean per pass"] == pytest.approx(np.mean([len(p) for p in passes]) / 2)  # disjoint: half a second each
    assert c["different seconds of EEG, all passes"] < c["seconds of EEG read, with repetitions"]
    with pytest.raises(ValueError):
        coverage(t, use, [np.concatenate(passes)])


def test_the_plan_of_f_is_disjoint_complete_and_balanced():
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import stage8_7_diffusion as f

    streams = {n: SimpleNamespace(name=n, table=(t := table(6, 1200)), fit=np.arange(len(t["end"]))) for n in ("THINGS", "NOD")}
    blocks, told = f.planned(streams, {"stream": {"train_phases_ms": [0, 5]}}, 33)
    assert len(blocks) == f.SCHEDULE["blocks"] and all(told[n]["smallest distance within a pass, ms"] >= 500 for n in streams)
    first = np.concatenate([r for n, r, _ in blocks[0] if n == "NOD"])
    assert np.isin(apart(streams["NOD"].table, streams["NOD"].fit, 0, 33, (0, 5)), first).all()  # no window of a pass is dropped
    for n in streams:
        w = [x for name, _, x in blocks[0] if name == n]
        assert np.mean([x.sum() for x in w]) == pytest.approx(1, rel=1e-5) and max(map(len, w)) <= f.SCHEDULE["batch"]
    assert [len(b) for b in f.planned(streams, {"stream": {"train_phases_ms": [0, 5]}}, 33, 2)[0]] == [4, 4]
