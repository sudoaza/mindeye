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


def test_the_mean_of_an_age():
    assert r.by_age(np.array([0, 10, 30, 40]), np.array([0.0, 1.0, 2.0, 4.0])).tolist() == [0.5, 0.5, 3.0, 3.0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
@pytest.mark.parametrize("edges", [Edges(), NONE])
def test_graphs_compute_what_the_eager_ticks_compute(edges):
    """Values and gradients, with two direct models in one chunk, a lane that ends, closed edges, and weights that changed after the capture."""
    dev = torch.device("cuda")
    torch.manual_seed(1)
    loop = opened(Loop(space(), CFG["model"])).to(dev)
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
