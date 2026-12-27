"""Stage 8.7, phase E: what an update may read, that both arms of a comparison get the same training, and that a restart repeats nothing."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import mindseye.stage8_7_loop as training
from mindseye.stage8_6_training import GroupSchedule
from mindseye.stage8_7_loop import Disturbed, Exposure, Follower, Gradients, alternate, class_weights, epoch, load_snapshot, rank_among, same_image, save_snapshot, schedule_digest
from mindseye.stage8_7_model import EDGES, GATES, NONE, Edges, Loop, Space, State, evidence

CFG = json.loads((Path(__file__).parents[1] / "configs/stage8_7_resolved.json").read_text())
B = 3


def space():
    r = torch.Generator().manual_seed(0)
    v = {k: torch.tensor(1.0) for k in Space.NAMES}
    return Space(v | {"u_mean": torch.randn(63, 768, generator=r), "u_scale": torch.ones(63, 768), "d_scale": 0.5 + torch.rand(16, 768, generator=r), "u_residual": torch.ones(768), "d_residual": torch.ones(16, 768),
                      "feature_mean": torch.zeros(7), "feature_scale": torch.ones(7)})


READ = torch.nn.Linear(63, 17, bias=False).requires_grad_(False)


def read(tokens):
    h = READ(tokens.transpose(1, 2)).transpose(1, 2)
    return h[:, 0], h[:, 1:] - h[:, 1:].mean(1, keepdim=True)


@pytest.fixture(scope="module")
def loop():
    torch.manual_seed(1)
    return Loop(space(), CFG["model"]).eval()


def inputs(seed=2):
    r = torch.Generator().manual_seed(seed)
    n = lambda *s: torch.randn(B, *s, generator=r)  # noqa: E731
    return n(63, 768), n(10, 128), torch.ones(B, 63, dtype=torch.bool), State(torch.ones(B, dtype=torch.bool), n(63, 768), n(16, 768), n(16, 768)), torch.full((B,), 0.7), torch.full((B,), 0.4)


def opened(loop):
    """The same network with an output layer that is not zero."""
    torch.manual_seed(3)
    new = Loop(space(), CFG["model"]).eval()
    new.load_state_dict(loop.state_dict())
    for m in (new.u, new.d):
        torch.nn.init.normal_(m.out.weight, std=0.01)
    return new


def test_an_untrained_corrector_returns_its_input_exactly(loop):
    u0, raw, present, state, same, q = inputs()
    u, anchor, d, info = loop.correct(u0, raw, present, state, same, q, Edges(), read)
    assert torch.equal(u, u0) and torch.equal(d, anchor) and not info["keep"].any()
    g, f = loop.space.unpack(anchor)
    torch.testing.assert_close(torch.cat([g[:, None], f], 1), torch.cat([read(u0 + loop.space.u_mean)[0][:, None], read(u0 + loop.space.u_mean)[1]], 1), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("bits", range(8))
def test_a_closed_edge_leaves_no_trace(loop, bits):
    net, (u0, raw, present, state, same, q) = opened(loop), inputs()
    on = {k: bool(bits >> i & 1) for i, k in enumerate(EDGES[:3])}
    run = lambda s, p=same: net.correct(u0, raw, present, s, p, q, Edges(**on), read)[2]  # noqa: E731
    base = run(state)
    wrong = lambda **k: State(state.valid, k.get("u", state.u), k.get("d", state.d), state.direct)  # noqa: E731
    assert torch.equal(run(wrong(u=state.u + 5)), base) != on["u_self"]
    assert torch.equal(run(wrong(d=state.d + 5)), base) != (on["d_to_u"] or on["d_self"])
    if not any(on.values()):
        assert torch.equal(run(wrong(u=state.u * torch.nan, d=state.d * torch.nan)), base) and torch.equal(run(state, same / 3), base)


def test_an_invalid_state_is_as_good_as_none_even_with_nan(loop):
    net, (u0, raw, present, state, same, q) = opened(loop), inputs()
    broken = State(torch.tensor([True, False, True]), state.u.clone(), state.d.clone(), state.direct)
    broken.u[1], broken.d[1] = torch.nan, torch.nan
    d, empty = net.correct(u0, raw, present, broken, same, q, Edges(), read)[2], net.correct(u0, raw, present, State.empty(B, torch.device("cpu")), same, q, Edges(), read)[2]
    assert torch.isfinite(d).all() and torch.equal(d[1], empty[1]) and not torch.equal(d[0], empty[0])
    assert torch.isfinite(broken.reset(torch.tensor([False, True, False])).u).all()
    out, info = net.fuse(state.direct, broken, same, q)
    assert torch.equal(out[1], state.direct[1]) and not info["w"][1].any() and (info["w"][0] > 0).all()


def test_missing_electrodes_stay_missing(loop):
    net, (u0, raw, present, state, same, q) = opened(loop), inputs()
    present[:, 5] = False
    u = net.correct(torch.where(present[..., None], u0, 0.0), raw, present, state, same, q, Edges(), read)[0]
    assert not u[:, 5].any() and u[:, 4].any()


def test_the_head_without_the_past_reads_only_the_current_window(loop):
    net = opened(loop)
    torch.nn.init.normal_(net.reliability.mlp[-1].weight)
    x, d, old = torch.randn(B, 63, 100), torch.randn(B, 16, 768), torch.randn(B, 16, 768)
    lost, yes = torch.zeros(B, 63, 100, dtype=torch.bool), torch.ones(B, dtype=torch.bool)
    ask = lambda o, v, blind: net.reliability(x, evidence(x, lost, d, o, v), net.space, blind)[1]  # noqa: E731
    assert torch.equal(ask(old, yes, True), ask(-old, yes, True)) and torch.equal(ask(old, yes, True), ask(old, ~yes, True))
    assert not torch.equal(ask(old, yes, False), ask(-old, yes, False)) and torch.isfinite(ask(old * torch.nan, ~yes, False)).all()


def test_every_parameter_is_in_one_group_and_gets_a_gradient(loop):
    net, (u0, raw, present, state, same, q) = opened(loop), inputs()
    raw.requires_grad_(True)
    net.correct(u0, raw, present, state, same, q, Edges(), read)[2].square().mean().backward()
    ps = [p for v in net.groups("deterministic").values() for p in v]
    assert len(ps) == len({id(p) for p in ps}) == sum(1 for n, _ in net.named_parameters() if not n.startswith("fusion"))
    silent = {n for n, p in net.named_parameters() if n.startswith(("u.", "d.")) and p.grad is None}
    assert silent <= {"d.logit.i_to_d", "d.maps.i_to_d.weight", "d.maps.i_to_d.bias", "d.types.i_to_d", "d.norms.i_to_d.weight", "d.norms.i_to_d.bias"}
    assert {k.split()[0] for k in net.groups("fusion")} == {"raw_confidence", "edges"} and raw.grad.any()


# ---------------------------------------------------------------------------


def table():
    """Two people, three recordings each, two clocks; a reset in the middle and many updates without a target."""
    parts = []
    for r in range(6):
        for phase in (0, 5):
            n = 50 + r
            prior = np.where(np.arange(n) < 20, np.arange(n), np.arange(n) - 20)
            shown = np.where(np.arange(n) % 10 < 4, r * 100 + np.arange(n) // 10, -1)
            parts.append({"person": np.full(n, r % 2), "recording": np.full(n, r), "phase": np.full(n, phase), "end": 1000 + phase + 100 * np.arange(n), "prior": prior, "scored": shown >= 0, "presentation": shown, "image": np.where(shown >= 0, shown % 40, -1)})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def test_a_pass_holds_every_update_in_order_also_without_a_target():
    t = table()
    use = np.arange(len(t["end"]))
    chunks = epoch(t, use, "X", 0, 33, (4, 16), (0, 5), per_image=True)
    rows = np.concatenate([c.rows for c in chunks])
    got = rows[rows >= 0]
    assert len(got) == len(set(got)) == sum(50 + r for r in range(6)) and (t["scored"][got]).sum() < len(got) / 2
    for j in range(rows.shape[1]):
        lane = rows[:, j][rows[:, j] >= 0]
        assert ((np.diff(lane) == 1) | (t["prior"][lane[1:]] == 0)).all()
    weight = np.concatenate([c.weight for c in chunks])[rows >= 0]
    assert not weight[~t["scored"][got]].any() and np.isclose(*(weight[t["person"][got] == i].sum() for i in (0, 1)))
    assert schedule_digest([chunks]) == schedule_digest([epoch(t, use, "X", 0, 33, (4, 16), (0, 5), per_image=True)]) != schedule_digest([epoch(t, use, "X", 1, 33, (4, 16), (0, 5), per_image=True)])
    other = epoch(t, use, "X", 1, 33, (4, 16), (0, 5), per_image=True)
    assert not set(got.tolist()) & {r for c in other for r in c.rows.ravel().tolist()}
    both = alternate(chunks, lambda k: other)
    assert both[::2] == chunks and len(both) == 2 * len(chunks)


def test_the_count_of_a_training_has_to_agree_with_its_schedule():
    t = table()
    chunks = epoch(t, np.arange(len(t["end"])), "X", 0, 33, (4, 16), (0, 5), per_image=False)
    seen = Exposure()
    for c in chunks[:-1]:
        seen.add(c)
    with pytest.raises(ValueError):
        seen.check(chunks)
    seen.add(chunks[-1])
    seen.check(chunks)
    m = seen.manifest({"X": t}, {"T": "a"})
    assert m["data"]["X"]["different windows"] == m["data"]["X"]["updates"] and m["parents"] == {"T": "a"}


def test_disturbed_windows_share_their_samples_and_the_first_pass_is_mild():
    clean = {k: np.random.default_rng(k).normal(0, 1, (63, 4000)).astype(np.float32) for k in range(12)}
    spans = {k: np.array([(0, 1000), (1200, 4000)]) for k in clean}
    make = Disturbed(clean.__getitem__, spans, np.arange(56), 33)
    x, lost, off = zip(*(make(k, 1) for k in clean))
    x, lost, off = np.stack(x), np.stack(lost), np.stack(off)
    raw = np.stack([clean[k] for k in clean])
    # The draw is per span. A short burst marks just its affected samples.
    affected = [off[k, a:b].any() for k in clean for a, b in spans[k]]
    assert 0.2 < np.mean(affected) < 0.8
    assert not off[:, 1000:1200].any() and np.array_equal(x.transpose(0, 2, 1)[~off], raw.transpose(0, 2, 1)[~off])
    assert lost.any() and not lost[:, 56:].any() and not x[lost].any()
    again = Disturbed(clean.__getitem__, spans, np.arange(56), 33)
    assert all(np.array_equal(again(k, 1)[0], make(k, 1)[0]) for k in clean) and any(not np.array_equal(again(k, 1)[0], again(k, 2)[0]) for k in clean)
    most = lambda turn: max(int(make(k, turn)[1].any(1).sum() and make(k, turn)[1].sum(0).max()) for k in clean)  # noqa: E731
    assert most(0) in (0, 2)


def test_only_fit_eeg_sets_disturbance_scale_and_only_changed_samples_are_flagged():
    x = np.random.default_rng(42).normal(0, .25, (63, 5000)).astype(np.float32)
    y = x.copy()
    y[:, 4000:] *= 2.0
    spans = {1: np.array([(0, 4000)])}
    cases = set()
    for seed in range(16):
        (a, lost, off), (b, lost_b, off_b) = (
            Disturbed(lambda k: signal, spans, np.arange(63), seed)(1, 1)
            for signal in (x, y)
        )
        np.testing.assert_array_equal(a[:, :4000], b[:, :4000])
        np.testing.assert_array_equal(lost, lost_b)
        np.testing.assert_array_equal(off, off_b)
        np.testing.assert_array_equal(off, ((a != x) | lost).any(0))
        assert not off[4000:].any()
        cases.add("clean" if not off.any() else "mask" if lost.any() else "noise" if off[:4000].all() else "artifact")
    assert cases == {"clean", "mask", "noise", "artifact"}


def test_labels_of_a_change():
    now, before, valid = np.array([4, 4, -1, -1, -2, 4]), np.array([4, 3, 4, -1, 4, 4]), np.array([1, 1, 1, 1, 1, 0], bool)
    y = same_image(now, before, valid)
    np.testing.assert_array_equal(y, [1, 0, 0, np.nan, np.nan, np.nan])
    assert class_weights(np.array([1.0, 1, np.nan])) is None and class_weights(np.array([1.0] * 99 + [0])) == {0: 4.0, 1: pytest.approx(100 / 198)}
    e = torch.eye(4)
    r = rank_among(e[:1], e[:1], torch.tensor([0]), e[:3], torch.tensor([0, 1, 2]))
    assert r.item() == 1 and rank_among(e[3:], e[:1], torch.tensor([0]), e[:3], torch.tensor([0, 1, 2])).item() == 0.5


def _fit(steps, schedule, net, start=0):
    for k in range(start, steps):
        torch.manual_seed(k)
        net(torch.randn(4, 6)).square().mean().backward()
        schedule.step()


def test_a_restart_from_the_best_and_from_the_last_state_repeats_the_next_update(tmp_path):
    new = lambda: torch.nn.Sequential(torch.nn.Linear(6, 8), torch.nn.Dropout(0.5), torch.nn.Linear(8, 2))  # noqa: E731
    make = lambda n: GroupSchedule({"u": [n[0].weight, n[2].weight], "u plain": [n[0].bias, n[2].bias]}, {"u": 1e-2})  # noqa: E731
    torch.manual_seed(0)
    net = new()
    sch = make(net)
    sch.unlock(["u"], 100)
    kept = {}
    for stop in (3, 7, 8):  # 3 is the best epoch, 7 the last one
        _fit(stop, sch, net, {3: 0, 7: 3, 8: 7}[stop])
        kept[stop] = {"model": {k: v.clone() for k, v in net.state_dict().items()}, "schedule": sch.state_dict()}
        save_snapshot(tmp_path / f"{stop}.pt", "run", kept[stop])
    for stop in (3, 7):
        s = load_snapshot(tmp_path / f"{stop}.pt", "run")
        other = new()
        again = make(other)
        other.load_state_dict(s["model"])
        again.load_state_dict(s["schedule"])
        _fit(8, again, other, stop)
        for k, v in other.state_dict().items():
            assert torch.equal(v, kept[8]["model"][k])
    with pytest.raises(ValueError):
        load_snapshot(tmp_path / "3.pt", "another run")
    (tmp_path / "7.pt").write_bytes((tmp_path / "7.pt").read_bytes()[:-9] + b"123456789")
    with pytest.raises(ValueError):
        load_snapshot(tmp_path / "7.pt", "run")
    assert load_snapshot(tmp_path / "none.pt", "run") is None


def test_the_random_state_is_part_of_a_snapshot(tmp_path):
    import random

    draw = lambda: (random.random(), np.random.rand(), torch.rand(1).item())  # noqa: E731
    save_snapshot(tmp_path / "a.pt", "k", {})
    first = draw()
    draw()
    load_snapshot(tmp_path / "a.pt", "k")
    assert draw() == first


def test_the_control_follows_the_rates_of_the_recurrent_arm():
    p, q = torch.nn.Parameter(torch.ones(2, 2)), torch.nn.Parameter(torch.ones(2, 2))
    lead, events = GroupSchedule({"u": [p]}, {"u": 1e-3}), []
    lead.unlock(["u"], 10)
    for v in [0.5] * 9 + [0.6]:
        events.append(lead.observe({"global": v}))
    other = Follower({"u": [q]}, {"u": 1e-3}, events)
    other.unlock(["u"], 10)
    for v in np.linspace(0, 1, 10):
        other.observe({"global": v})
    assert other.rate("u") == lead.rate("u") and lead.state["u"]["halvings"] == other.state["u"]["halvings"] > 0


def test_gradients_are_measured_without_changing_the_update():
    p = torch.nn.Parameter(torch.tensor([[1.0, 2.0]]))
    watch = Gradients({"u": [p]}, every=1)
    terms = {"a": p.sum(), "b": -2 * p.sum()}
    watch.measure(0, terms)
    sum(terms.values()).backward()
    assert p.grad.tolist() == [[-1, -1]] and watch.log[0]["cosine"]["u"]["a and b"] == pytest.approx(-1) and watch.log[0]["norm"]["u"]["b"] == pytest.approx(8**0.5)
    watch.stepped({"u": 3.0})
    with torch.no_grad():
        p += 1
    assert watch.report()["share of clipped updates"] == {"u": 1.0} and watch.moved()["u"] == pytest.approx((2 / 5) ** 0.5)
    assert training.schedules.PLATEAU["edges"][0] == "global"


def test_controls_have_the_edges_that_they_claim():
    assert not NONE.any and NONE.blind and not GATES.any and not GATES.blind and Edges().any


@pytest.mark.parametrize("steps", [2, 4])
def test_tick_local_projections_match_unshared_solver_with_dropout(steps):
    from mindseye.stage8_7_model import Corrector

    torch.manual_seed(910)
    m = Corrector(4, 32, 2, 4, 0.1, {"raw": (6, 8)}, {}).train()
    torch.nn.init.normal_(m.out.weight, std=0.01)
    anchor = torch.randn(3, 4, 768, requires_grad=True)
    state = torch.randn(3, 2, requires_grad=True)
    source = torch.randn(3, 6, 8, requires_grad=True)
    mask = torch.rand(3, 6) > 0.3
    mask[:, 0] = True
    start = torch.randn_like(anchor)
    params = [anchor, state, source, *m.parameters()]
    outputs = []
    calls = []
    hook = m.blocks[0].cross.k.register_forward_hook(lambda *args: calls.append(1))
    try:
        for shared in (False, True):
            calls.clear()
            torch.manual_seed(911)
            context = m.context({"raw": (source, mask)}, torch.ones(3))
            if shared:
                r = m.correction(anchor, context, state, steps, start)
            else:
                r = start
                for k in range(steps):
                    end = m(r, k / steps, anchor, context, state)
                    r = end if k == steps - 1 else r + (end - r) / (steps - k)
            assert len(calls) == (1 if shared else steps)
            outputs.append([r.detach(), *torch.autograd.grad(r.square().mean(), params)])
    finally:
        hook.remove()
    for a, b in zip(*outputs):
        torch.testing.assert_close(a, b, atol=2e-7, rtol=2e-5)


def test_electrodes_that_are_missing_do_not_shrink_the_others():
    from mindseye.stage8_7_model import limited

    x, there = torch.randn(2, 63, 768), torch.ones(2, 63, dtype=torch.bool)
    there[1, 10:20] = False
    x[1, 10:20] *= 1000
    cap = torch.tensor(0.5)
    out, rms = limited(x, cap, there)
    assert not out[1, 10:20].any() and torch.allclose(out[1, there[1]].square().mean().sqrt(), cap) and torch.allclose(rms[1], x[1, there[1]].square().mean().sqrt())
    torch.testing.assert_close(out[0], limited(x, cap)[0][0])
    small, _ = limited(x / 1e6, cap, there)
    torch.testing.assert_close(small[1, there[1]], x[1, there[1]] / 1e6)
    assert not limited(x, cap, torch.zeros_like(there))[0].any()
