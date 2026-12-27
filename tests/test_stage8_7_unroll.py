"""Stage 8.7, phase E: the one function that trains and scores a stream."""

import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import stage8_7_recurrent as r  # noqa: E402
from test_stage8_7_loop import CFG, opened, read, space  # noqa: E402

from mindseye.stage8_7_loop import alternate  # noqa: E402
from mindseye.stage8_7_model import GATES, NONE, Edges, Loop, State  # noqa: E402

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(1)
    loop = opened(Loop(space(), CFG["model"]).eval())
    torch.nn.init.normal_(loop.reliability.mlp[-1].weight, std=0.1)
    return loop


class Fake(r.Stream):
    """One recording of 40 updates that restarts at 25; the tokens are a fixed function of the window."""

    def __init__(self, signal):
        n = 40
        self.name, self.dev, self.signal = "X", CPU, signal
        self.table = {"prior": np.where(np.arange(n) < 25, np.arange(n), np.arange(n) - 25), "end": 500 + 100 * np.arange(n), "person": np.zeros(n, int)}
        self.map = torch.randn(100, 768, generator=torch.Generator().manual_seed(5)) / 10
        self.models = [SimpleNamespace(tokens=lambda x, who: x @ self.map, read=read), SimpleNamespace(tokens=lambda x, who: -x @ self.map, read=lambda t: tuple(2 * v for v in read(t)))]
        self.fold = np.zeros(n, int)
        self.d = SimpleNamespace(windows=lambda rows: torch.stack([self.signal[:, (e - 500) // 5 : e // 5] for e in self.table["end"][rows]]), person=lambda m, rows: torch.zeros(len(rows), dtype=torch.long))


def signal():
    return torch.randn(63, 900, generator=torch.Generator().manual_seed(6))


def run(net, s, rows, size, mode, edges):
    state, out = State.empty(1, CPU), []
    with torch.no_grad():
        for k in range(0, len(rows), size):
            o, state = r.unroll(net, s, rows[k : k + size, None], state, mode, edges)
            out.append(o["d"])
    return torch.cat(out)


@pytest.mark.parametrize("mode,edges", [("fusion", GATES), ("deterministic", Edges()), ("deterministic", NONE)])
def test_chunks_do_not_change_a_stream_and_nothing_reads_the_future(net, mode, edges, monkeypatch):
    monkeypatch.setattr(torch, "autocast", lambda *a, **k: nullcontext())  # full precision: bf16 turns a difference in the last bit into 0.01
    x, rows = signal(), np.arange(40)
    whole = run(net, Fake(x), rows, 40, mode, edges)
    torch.testing.assert_close(run(net, Fake(x), rows, 7, mode, edges), whole, atol=1e-4, rtol=1e-4)
    later = x.clone()
    later[:, (500 + 100 * 12) // 5 :] += 3  # after update 12
    moved = run(net, Fake(later), rows, 40, mode, edges)
    torch.testing.assert_close(moved[:13], whole[:13], atol=1e-4, rtol=1e-4)
    assert (moved[13] - whole[13]).abs().max() > 0.01
    old = x.clone()
    old[:, : 100 // 5] += 3  # only in the window of update 0
    far = (run(net, Fake(old), rows, 40, mode, edges) - whole).abs().amax((1, 2))
    assert far[0] > 0.01 and far[25:].max() < 1e-4 and (far[1] > 1e-4) == (edges != NONE)  # a restart forgets, and without history nothing is carried


def test_a_missing_or_skipped_update_is_an_error(net):
    s = Fake(signal())
    with pytest.raises(ValueError):
        r.unroll(net, s, np.array([[3], [4]]), State.empty(1, CPU), "fusion", GATES)
    with pytest.raises(ValueError):
        r.unroll(net, s, np.array([[0], [2]]), State.empty(1, CPU), "fusion", GATES)


def test_a_lane_that_ends_keeps_its_state(net):
    s = Fake(signal())
    o, state = r.unroll(net, s, np.array([[0, 25], [1, 26], [2, -1]]), State.empty(2, CPU), "fusion", GATES)
    assert o["flat"].tolist() == [0, 25, 1, 26, 2] and torch.equal(state.d[0], o["d"][4]) and torch.equal(state.d[1], o["d"][3])


def test_a_play_returns_the_order_of_its_rows(net):
    s = Fake(signal())
    o = r.play(net, s, np.arange(40), "fusion", GATES, width=2)
    torch.testing.assert_close(o["d"].float(), run(net, s, np.arange(40), 40, "fusion", GATES), atol=5e-3, rtol=1e-2)


def test_every_row_is_answered_by_its_own_model():
    s = Fake(signal())
    s.fold[::3] = 1
    rows = np.array([4, 3, 9, 5, 0])
    x = s.d.windows(rows)
    for what, given in (("tokens", (x, torch.zeros(5))), ("read", (x @ s.map,))):
        got = s.ask(rows, what, *given)
        for i, r in enumerate(rows):
            one = getattr(s.models[s.fold[r]], what)(*(v[i : i + 1] for v in given))
            for a, b in zip(got, one if isinstance(one, tuple) else (one,)):
                torch.testing.assert_close(a[i : i + 1], b, atol=1e-4, rtol=1e-4)


def test_gates_only_keeps_the_scores_and_reads_no_state(net):
    x = signal()
    old = x.clone()
    old[:, :20] += 3  # only in the window of update 0
    a, b = (r.unroll(net, Fake(v), np.arange(3)[:, None], State.empty(1, CPU), "deterministic", r.SILENT)[0] for v in (x, old))
    far = (b["d"] - a["d"]).abs().amax((1, 2))
    assert far[0] > 0.01 and far[2] < 1e-3  # update 1 still sees the direct prediction before it, through the head
    plain = r.unroll(net, Fake(x), np.arange(3)[:, None], State.empty(1, CPU), "deterministic", GATES)[0]
    torch.testing.assert_close(a["same"], plain["same"])
    assert (a["d"] - plain["d"]).abs().max() > 1e-4  # `p_same` of the head and not 0.5


def test_the_update_before_belongs_to_the_same_clock():
    t = {"prior": np.array([0, 1, 2, 0, 1]), "clock": np.zeros(5, int), "end": np.array([500, 600, 700, 1500, 1600])}
    assert r._previous_ticks(t, np.arange(5), np.array([0, 2, 3, 4])).tolist() == [2, 4]
    with pytest.raises(ValueError):
        r._previous_ticks(t | {"end": np.array([500, 600, 750, 1500, 1600])}, np.arange(5), np.array([2]))


def test_an_age_table_is_applied_to_other_updates():
    at, mean = r.age_table(np.array([0, 10, 50, 60]), np.array([0.0, 1.0, 2.0, 4.0]))
    assert at.tolist() == [12.5, 62.5] and mean.tolist() == [0.5, 3.0]
    assert np.interp([5, 37.5, 900], at, mean).tolist() == [0.5, 1.75, 3.0]  # an age that calibration never had


def test_a_new_image_is_seen_before_it_has_a_target():
    """The age of the table belongs to the image before until 375 ms; the time since the onset does not."""
    s = Fake(signal())
    end, onset = np.arange(500, 3000, 100), np.array([400, 1650])
    e = np.searchsorted(onset, end - 375, "right") - 1
    n = len(end)
    s.table = {"end": end, "prior": np.arange(n), "recording": np.full(n, 107), "age": np.where(e >= 0, end - onset[e], 10**6), "scored": (e >= 0) & (end - onset[e] <= 1000), "presentation": e, "moment": np.where(e >= 0, e, r.training.UNKNOWN)}
    s.d.s = SimpleNamespace(people=["a", "b"], cfg={"active_ms": [375, 1000]})
    s.inv = SimpleNamespace(nod_runs={("b", 7): {"onset": onset}})
    shown = r.shown_age(s, np.arange(n))
    assert shown[end == 1700] == 50 and s.table["age"][end == 1700] == 1300 and s.table["age"].min() >= 375
    got = r.moments(s, np.arange(n), {"q": end.astype(float)})
    assert got["new image shown, response not due"]["updates"] == int(((end >= 500) & (end < 775)).sum() + ((end >= 1650) & (end < 2025)).sum())
    assert got["first update with a target"]["updates"] == 2


def on_gpu(dropout):
    """A network and one recording with two direct models that take turns."""
    dev = torch.device("cuda")
    torch.manual_seed(1)
    loop = opened(Loop(space(), CFG["model"])).to(dev)
    if not dropout:
        for m in loop.modules():
            if isinstance(m, torch.nn.Dropout):
                m.p = 0.0
    s = Fake(signal().to(dev))
    s.dev, s.map, s.fit, s.fold = dev, s.map.to(dev), np.arange(40), np.arange(40) % 2
    s.d.person = lambda m, rows: torch.zeros(len(rows), dtype=torch.long, device=dev)
    weight = torch.randn(17, 63, device=dev) / 8
    for k, model in enumerate(s.models):
        model.tokens = lambda x, who, k=k: (1 - 2 * k) * x @ s.map
        model.read = lambda t, k=k: ((1 + k) * (weight[0] @ t), (1 + k) * (weight[1:] @ t - (weight[1:] @ t).mean(1, keepdim=True)))
    return loop, s, dev


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
@pytest.mark.parametrize("edges", [Edges(), NONE])
def test_graphs_compute_what_the_eager_ticks_compute(edges):
    """Values and gradients, with two direct models in one chunk, a lane that ends, closed edges, and weights that changed after the capture."""
    loop, s, dev = on_gpu(dropout=False)
    rows = np.array([[0, 25, 0], [1, 26, 1], [2, 27, 2], [3, -1, 3]])
    drop = torch.zeros(3, 4, dtype=torch.bool, device=dev)
    drop[2] = True

    def once(graphs):
        o, state = r.unroll(loop, s, rows, State.empty(3, dev), "deterministic", edges, drop=drop, graphs=graphs)
        (o["d"].square().mean() + o["anchor"].square().mean() + o["keep"].mean()).backward()
        g = torch.cat([p.grad.flatten() for p in loop.parameters() if p.grad is not None])
        loop.zero_grad(set_to_none=True)
        return o["d"].detach().clone(), g.clone(), state.detach()

    loop.train()
    graphs = r.Graphs(loop, s, edges, 3, 4)
    for _ in range(2):
        a, b, c = once(None), once(graphs), once(None)
        for x, y, z in zip(a[:2], b[:2], c[:2]):
            assert x.shape == y.shape and (x - y).norm() <= 3 * (x - z).norm() + 0.005 * x.norm()
        torch.testing.assert_close(a[2].u, b[2].u, atol=0.05, rtol=0.05)
        with torch.no_grad():
            for p in loop.parameters():
                p.mul_(1.05)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
def test_a_restart_repeats_a_whole_chunk_with_dropout(tmp_path):
    """16 ticks, 8 lanes, a restart of the state inside the chunk. The next update after loading is the one of the run that was not interrupted; eager ticks with the same seed draw the same dropout."""
    from mindseye.stage8_6_training import GroupSchedule
    from mindseye.stage8_7_loop import load_snapshot, restore, save_snapshot

    groups = lambda loop: loop.groups("deterministic")  # noqa: E731
    rates = {k: 1e-4 for k in r.RATES}
    first, second = np.repeat(np.arange(16)[:, None], 8, 1), np.repeat(np.arange(16, 32)[:, None], 8, 1)

    def fresh():
        loop, s, dev = on_gpu(dropout=True)
        schedule = GroupSchedule(groups(loop), rates)
        schedule.unlock(list(schedule.state), 100)
        loop.train()
        return loop, s, dev, schedule

    def step(loop, s, dev, schedule, graphs, rows, state, seed):
        torch.manual_seed(seed)
        o, after = r.unroll(loop, s, rows, state, "deterministic", Edges(), drop=torch.zeros(8, 4, dtype=torch.bool, device=dev), graphs=graphs)
        (o["d"].square().mean() + o["anchor"].square().mean() + o["keep"].mean()).backward()
        g = torch.cat([p.grad.flatten().clone() for p in loop.parameters() if p.grad is not None])
        schedule.step()
        return g, after.detach()

    flat = lambda loop: torch.cat([p.detach().flatten() for p in loop.parameters()]).clone()  # noqa: E731
    loop, s, dev, schedule = fresh()
    graphs = r.Graphs(loop, s, Edges(), 8, 16)
    _, state = step(loop, s, dev, schedule, graphs, first, State.empty(8, dev), 1)
    save_snapshot(tmp_path / "x.pt", "key", {"model": {k: v.cpu() for k, v in loop.state_dict().items()}, "schedule": schedule.state_dict(), "state": state.dictionary()})
    before = flat(loop)
    whole, _ = step(loop, s, dev, schedule, graphs, second, state, 2)
    moved = flat(loop) - before

    def resumed(fast, seed=2):
        loop, s, dev, schedule = fresh()
        saved = load_snapshot(tmp_path / "x.pt", "key")
        restore(loop, saved["model"])
        schedule.load_state_dict(saved["schedule"])
        assert torch.equal(flat(loop), before)
        g, _ = step(loop, s, dev, schedule, r.Graphs(loop, s, Edges(), 8, 16) if fast else None, second, State.load(saved["state"], dev), seed)
        return (g - whole).norm() / whole.norm(), (flat(loop) - before - moved).norm() / moved.norm()

    graph, eager, other = resumed(True), resumed(False), resumed(True, 3)
    print("relative difference of gradient and step: restart", graph, "eager", eager, "other dropout", other)
    assert moved.norm() > 0 and graph[0] < 0.01 and graph[1] < 0.05 and eager[0] < 0.01
    assert other[0] > 3 * graph[0]  # the seed matters, so dropout is on


def test_recovery_target_is_only_built_when_used(net):
    s, calls = Fake(signal()), []
    rows = np.array([[0, 25], [1, 26]])
    x = s.d.windows(rows.ravel())
    s.eeg = lambda *a: (x + 1, torch.zeros_like(x, dtype=torch.bool), torch.tensor([True, False, False, True]))
    orig = s.models[0].tokens

    def counted(v, who):
        calls.append(len(v))
        return orig(v, who)

    s.models[0].tokens = counted
    with torch.no_grad():
        r.unroll(net, s, rows, State.empty(2, CPU), "fusion", GATES, turn=1)
        assert calls == [4]
        calls.clear()
        train, _ = r.unroll(net, s, rows, State.empty(2, CPU), "deterministic", Edges(), turn=1)
        assert calls == [4, 2]
        clean = s.look(net.space, rows.ravel(), turn=1)["clean"]
        torch.testing.assert_close(train["clean"], clean)
        calls.clear()
        report, _ = r.unroll(net, s, rows, State.empty(2, CPU), "deterministic", Edges(), turn=1, recovery=False)
        assert calls == [4]
        for k in ("u", "anchor", "d", "off", "same", "q"):
            torch.testing.assert_close(train[k], report[k], atol=0, rtol=0)


@pytest.mark.parametrize("mode,edges", [("fusion", GATES), ("deterministic", Edges()), ("deterministic", NONE)])
def test_dense_and_padded_paths_agree_with_restarts_and_multiple_folds(net, mode, edges):
    s = Fake(signal())
    s.fold[::3] = 1
    rows = np.array([[0, 25], [1, 26], [25, 27]])
    results = []
    for grid in (rows, np.vstack((rows, [-1, -1]))):
        o, state = r.unroll(net, s, grid, State.empty(2, CPU), mode, edges)
        grad = torch.autograd.grad(o["d"].square().mean(), net.reliability.mlp[-1].weight)[0]
        results.append([o[k].detach() for k in ("d", "same", "q", "anchor", "u")] + [state.d.detach(), grad])
    for a, b in zip(*results):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)


def small_table(people=2, each=12, seed=0):
    """Recordings of different length on two clocks."""
    rng, parts = np.random.default_rng(seed), []
    for r in range(people * each):
        for phase in (0, 5):
            n = int(rng.integers(20, 90))
            shown = np.arange(n) // 5 + 100 * r
            parts.append({"person": np.full(n, r // each), "recording": np.full(n, r), "phase": np.full(n, phase), "end": 1000 + phase + 100 * np.arange(n), "prior": np.arange(n), "scored": np.ones(n, bool), "presentation": shown, "image": shown})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def test_six_short_epochs_are_one_pass_of_whole_recordings():
    t, u = small_table(), small_table(1, 5, 1)
    s = {"THINGS": SimpleNamespace(table=t, fit=np.arange(len(t["end"]))), "NOD": SimpleNamespace(table=u, fit=np.arange(len(u["end"])))}
    parts = r.portions(t, s["THINGS"].fit, r.PARTS, 33)
    assert all((np.unique(np.unique(t["recording"][p]) // 12, return_counts=True)[1] == 2).all() for p in parts)
    assert len(np.unique(np.concatenate([np.unique(t["recording"][p]) for p in parts]))) == 24 == sum(len(np.unique(t["recording"][p])) for p in parts)
    cfg = {"train": {"lanes": 4, "ticks": 16}, "stream": {"train_phases_ms": [0, 5]}}
    plan = r.plan(s, cfg, 6, 0, 33)
    rows = np.concatenate([c.rows[c.rows >= 0] for e in plan for c in e if c.data == "THINGS"])
    whole = np.concatenate([c.rows[c.rows >= 0] for c in r.epoch(t, s["THINGS"].fit, "THINGS", 0, 33, (4, 16), (0, 5), per_image=True)])
    assert len(rows) == len(set(rows.tolist())) and set(rows.tolist()) == set(whole.tolist())
    for e in plan:
        kinds = [c.data == "NOD" for c in e]
        assert sum(c.first for c in e if c.data == "NOD") == 2 and sum(c.first for c in e if c.data == "THINGS") == 1
        n = np.cumsum(kinds) / np.arange(1, len(kinds) + 1)
        assert np.abs(n[8:] - n[-1]).max() < 0.1
        seen = np.concatenate([c.rows[c.rows >= 0] for c in e if c.data == "NOD"])
        assert len(seen) == len(set(seen.tolist())) == len(u["end"])  # two passes on the two clocks are everything
    one = r.plan(s, cfg, 3, 1, 33)
    assert {c.data for c in one[0]} == {"NOD"} and {c.data for c in one[1]} == {"THINGS", "NOD"}
    with pytest.raises(ValueError):
        r.portions(t, np.flatnonzero(t["recording"] > 0), r.PARTS, 33)


def test_every_guard_is_reported_also_after_another_one_failed(monkeypatch):
    names = ("NOD, pairwise, late", "NOD, pairwise, early", "NOD, switch, late", "THINGS, pairwise, aligned", "THINGS, 4x4, aligned", "THINGS, switch, nearest")
    values = {f"{k}, minus direct": v for k, v in zip(names, (0.03, -0.02, 0.0, -0.005, -0.0028, 0.03))} | {"NOD, pairwise, late": 0.58}
    monkeypatch.setattr(r, "play", lambda *a, **k: {"d": None, "direct": None})
    monkeypatch.setattr(r, "judged", lambda *a, **k: None)
    monkeypatch.setattr(r, "guarded", lambda s, *a: {k: v for k, v in values.items() if k.startswith(s.name)})
    s = {n: SimpleNamespace(name=n, inner=np.arange(3), table={"scored": np.ones(3, bool)}, d=SimpleNamespace(groups=lambda rows: {})) for n in ("NOD", "THINGS")}
    got = r.validate(None, s, "deterministic", Edges())
    assert [g["passes"] for g in got["guards"].values()] == [False, True, True, False, False] and not got["acceptable"]
    assert np.allclose([g["margin"] for g in got["guards"].values()], [-0.01, 0.01, 0.005, -0.0008, -0.02])


CONFLICT = r.conflict


def fake_training(monkeypatch, late, accept=True):
    """`train` on the CPU with given validations; two data sets with one recording each."""
    a, b = Fake(signal()), Fake(signal() * 0.7)
    rng = torch.Generator().manual_seed(3)
    for name, s in (("THINGS", a), ("NOD", b)):
        n = len(s.table["end"])
        s.name = name
        s.table |= {k: np.zeros(n, int) for k in ("recording", "phase")} | {"scored": np.ones(n, bool), "presentation": np.arange(n) // 4, "image": np.arange(n) // 4}
        s.fit = np.arange(n)
        x = s.signal.numpy()
        off = np.arange(x.shape[1]) % 400 < 50
        s.disturbed = lambda k, turn, x=x, off=off: (x + 0.1 * off, np.zeros(x.shape, bool), off)
        s.moment, s.classes = np.where(np.arange(n) % 25 == 0, np.nan, (np.arange(n) % 4 != 0).astype(float)), {0: 1.0, 1: 1.0}
        s.d.targets = {"glob": torch.randn(200, 768, generator=rng), "grid": torch.randn(200, 16, 768, generator=rng)}
        s.d.pool, s.d.energy, s.distractors = torch.arange(200), 1.0, torch.arange(20, 147)
    streams = {"THINGS": a, "NOD": b}
    chunks = [alternate(r.epoch(a.table, a.fit, "THINGS", 0, e, (1, 16), (0,), per_image=True), lambda k: r.epoch(b.table, b.fit, "NOD", 0, k, (1, 16), (0,), per_image=False))[:6] for e in range(len(late) - 1)]
    left = iter(late)
    monkeypatch.setattr(r, "validate", lambda *q: {"global": (v := next(left)), "THINGS, pairwise, nearest": 0.7, "guards": {"x": {"margin": 0.0, "passes": accept}}, "acceptable": accept})
    monkeypatch.setattr(r, "fixed_chunks", lambda *q: {"THINGS": chunks[0][::2][:2], "NOD": chunks[0][1::2][:2]})
    calls = iter(range(99))
    monkeypatch.setattr(r, "conflict", lambda *q: CONFLICT(*q, every=1) if next(calls) == 1 and accept is False else {})  # minutes on a CPU, once is enough
    cfg = CFG | {"train": CFG["train"] | {"lanes": 1}}
    return streams, chunks, cfg


def test_a_training_stops_early_and_its_control_takes_as_many_epochs(tmp_path, monkeypatch):
    torch.manual_seed(4)
    loop = Loop(space(), CFG["model"])
    begin = {k: v.clone() for k, v in loop.state_dict().items()}
    streams, chunks, cfg = fake_training(monkeypatch, [0.50, 0.58, 0.57, 0.56, 0.55, 0.54, 0.60], accept=False)
    got = r.train(tmp_path / "E2", loop, streams, chunks, cfg, 33, "deterministic", Edges(), {}, {})
    assert [c["epoch"] for c in got["checks"]] == [0, 1, 2, 3, 4, 5] and got["used"]["epoch"] == 0  # three free epochs, then two without progress
    assert list(got["gradients of both data sets"]) == ["0", "1", "2", "4"]
    row = got["gradients of both data sets"]["1"]["groups"]["d"]["task"]
    assert -1 <= row["THINGS and NOD"] <= 1 and row["THINGS, norm"] > 0 and row["NOD, norm"] > 0
    e = r.opened(tmp_path / "E2.epoch2.pt")
    assert e["schedule"]["adam"]["state"] and e["manifest"]["data"]["NOD"]["steps"] == e["exposure"]["count"]["NOD"]["steps"] and e["run"]["epoch"] == 2
    r.restore(loop, begin)
    streams, _, _ = fake_training(monkeypatch, [0.50, 0.51, 0.50, 0.50, 0.50, 0.50, 0.50], accept=False)
    other = r.train(tmp_path / "control", loop, streams, chunks, cfg, 33, "deterministic", NONE, {}, {}, [c["events"] for c in got["checks"][1:]])
    assert len(other["checks"]) == 6 and other["schedule digest"] == got["schedule digest"] and other["exposure"]["data"]["NOD"]["digest"] == got["exposure"]["data"]["NOD"]["digest"]


def test_late_progress_restarts_the_patience(tmp_path, monkeypatch):
    torch.manual_seed(4)
    loop = Loop(space(), CFG["model"])
    streams, chunks, cfg = fake_training(monkeypatch, [0.50, 0.58, 0.57, 0.56, 0.55, 0.59, 0.58])
    got = r.train(tmp_path / "E2", loop, streams, chunks, cfg, 33, "deterministic", Edges(), {}, {})
    assert len(got["checks"]) == 7 and got["used"]["epoch"] == 5


@pytest.mark.parametrize("level", ["d", "u"])
def test_a_diffusion_and_its_control_differ_in_noise_and_bridge_only(level, monkeypatch):
    """One level on single windows: gradients only in that level, the bridge only with noise, and no update that depends on another window."""
    import stage8_7_diffusion as f

    torch.manual_seed(5)
    loop = Loop(space(), CFG["model"])
    streams, _, _ = fake_training(monkeypatch, [0.5])
    s, rows = streams["NOD"], np.arange(12, 20)  # the disturbance starts at sample 400
    for p in loop.parameters():
        p.requires_grad_(False)
    for v in f.groups_of(loop, level).values():
        for p in v:
            p.requires_grad_(True)
    torch.nn.init.normal_(getattr(loop, level).out.weight, std=0.01)
    o = f.seen(loop, s, rows, 1, clean=True)
    assert o["off"].any() and not (o["clean"] == o["u"]).all()
    for noisy in (True, False):
        terms, more = f.losses(loop, s, rows, o, level, noisy, 33, 0, (1, 2, 3))
        assert ("bridge" in terms) == noisy == bool(more) and ("recovery" in terms) == (level == "u")
        sum(terms.values()).backward()
        got = {n.split(".")[0] for n, p in loop.named_parameters() if p.grad is not None and p.grad.any()}
        assert got == {level}
        loop.zero_grad(set_to_none=True)
    loop.eval()
    with torch.no_grad():
        both = f.solve(loop, s, rows, o, level, f.drawn(s, rows, level, 0, 33, 0))["d"]
        one = f.solve(loop, s, rows[2:3], {k: v[2:3] for k, v in o.items()}, level, f.drawn(s, rows[2:3], level, 0, 33, 0))["d"]
    torch.testing.assert_close(both[2:3], one, atol=2e-2, rtol=2e-2)
