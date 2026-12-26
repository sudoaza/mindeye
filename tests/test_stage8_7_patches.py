"""Regression tests for the repairs of older code that Stage 8.7 asks for before any training."""

import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_stage8_6 as old  # noqa: E402  its small joint training

from mindseye.stage8_6_model import student_losses  # noqa: E402
from mindseye.stage8_6_training import GroupSchedule  # noqa: E402
from mindseye.stage8_inmortal import State  # noqa: E402
from mindseye.stage8_readout import readout_losses  # noqa: E402
from mindseye.stage8_stream import CausalPreprocessor  # noqa: E402

s86 = old.s86


class Peaked(old.SmallJoint):
    """The second epoch is the best one, whatever the weights are."""

    def scores(self, state):
        s, values = super().scores(state)
        return s | {"global": {1: 0.0, 2: 0.01, 3: 0.05, 4: 0.02}.get(self.calls, 0.05)}, values


def _update(joint, state, seed=5):
    torch.manual_seed(seed)
    m = joint.mode(state, True)["student"]
    x, y = joint.batch(state, torch.arange(32), torch.full((32,), 2))
    sum(student_losses(m(x), y, joint.space, s86._loss_weights(())).values()).backward()
    state["schedule"].step()
    return {k: v.detach().clone() for k, v in m.state_dict().items()}


def test_best_weights_come_with_the_optimizer_of_the_same_epoch(tmp_path, monkeypatch):
    monkeypatch.setitem(s86.EPOCHS, 1, 3)
    joint, kept = Peaked(tmp_path), {}
    observe = GroupSchedule.observe

    def spy(self, metrics):  # a full copy of the state right after every validation
        events = observe(self, metrics)
        kept[len(kept) + 1] = copy.deepcopy(self.state_dict()), {k: v.detach().clone() for k, v in state["student"].state_dict().items()}
        return events

    monkeypatch.setattr(GroupSchedule, "observe", spy)
    state = joint.start(4, 33)
    r = joint.block("b", state, 1, 33, s86._loss_weights(()))
    assert r["used"]["epoch"] == 2 and len(kept) == 3

    def reference(epoch):
        s = joint.start(4, 33)
        s["student"].load_state_dict(kept[epoch][1])
        s["schedule"].load_state_dict(kept[epoch][0])
        return _update(joint, s)

    best, last = reference(2), reference(3)
    loaded = joint.load(4, 33, "b")
    for k, v in _update(joint, loaded).items():
        torch.testing.assert_close(v, best[k], rtol=0, atol=0, msg=k)
    for k, v in _update(joint, state).items():  # the state that goes on to the next block in memory
        torch.testing.assert_close(v, best[k], rtol=0, atol=0, msg=k)
    saved = torch.load(tmp_path / "b.pt", weights_only=True)
    latest = joint.start(4, 33)
    joint.restore(latest, saved["now"])
    latest["schedule"].load_state_dict(saved["schedule"])
    for k, v in _update(joint, latest).items():
        torch.testing.assert_close(v, last[k], rtol=0, atol=0, msg=k)


def test_an_old_checkpoint_cannot_lend_its_optimizer(tmp_path, monkeypatch):
    monkeypatch.setitem(s86.EPOCHS, 1, 1)
    joint = old.SmallJoint(tmp_path)
    joint.block("b", joint.start(1, 33), 1, 33, s86._loss_weights(()))
    saved = torch.load(tmp_path / "b.pt", weights_only=True)
    del saved["best_training"]
    torch.save(saved, tmp_path / "b.pt")
    assert joint.load(1, 33, "b", rates=False)
    with pytest.raises(ValueError, match="start with a new one"):
        joint.load(1, 33, "b")


def test_participants_join_once():
    from types import SimpleNamespace

    with pytest.raises(ValueError, match="already in the runtime"):
        s86.join(SimpleNamespace(run=SimpleNamespace(names=["sub-01", "sub-02", "sub-04"]), args=None), ("sub-04",))


def test_every_group_is_clipped_alone():
    a, b, c = (torch.nn.Parameter(torch.zeros(4, 4)) for _ in range(3))
    s = GroupSchedule({"projection": [a], "ridge": [b], "lora": [c]})
    s.unlock(["projection", "ridge", "lora"], 1)
    a.grad, b.grad, c.grad = torch.full((4, 4), 100.0), torch.full((4, 4), 0.01), torch.full((4, 4), 1.0)
    seen = {}
    s.adam.step = lambda: seen.update({k: float(p.grad.norm()) for k, p in (("a", a), ("b", b), ("c", c))})
    norms = s.step()
    assert norms == pytest.approx({"projection": 400.0, "ridge": 0.04, "lora": 4.0})
    assert seen == pytest.approx({"a": 1.0, "b": 0.04, "c": 0.25}, rel=1e-4)
    a.grad = torch.full((4, 4), torch.nan)
    with pytest.raises(RuntimeError):
        s.step()


def test_reset_forgets_nan_and_only_the_chosen_rows():
    s = State.empty(3, torch.device("cpu"))
    s.valid[:] = True
    s.ubm[0], s.ubm[1] = torch.nan, 2.0
    out = s.reset(torch.tensor([True, False, False]))
    assert out.valid.tolist() == [False, True, True] and (out.ubm[0] == 0).all() and (out.ubm[1] == 2).all()


def test_rows_of_one_image_share_a_positive_and_nan_targets_are_errors():
    rng = torch.Generator().manual_seed(0)
    y, p = torch.randn(3, 8, generator=rng), torch.randn(4, 8, generator=rng, requires_grad=True)
    image, one, zero = torch.tensor([7, 5, 9, 5]), torch.ones(8), torch.zeros(8)
    rows = y[[0, 1, 2, 1]]
    got = readout_losses(p, rows, zero, one, image)
    unit = torch.nn.functional.normalize
    sim = unit(p, dim=1) @ unit(y, dim=1).T / 0.07
    torch.testing.assert_close(got["retrieval"], 0.25 * torch.nn.functional.cross_entropy(sim, torch.tensor([0, 1, 2, 1])))
    distinct = [readout_losses(p[:3], y, zero, one, i) for i in (None, torch.arange(3))]
    torch.testing.assert_close(distinct[0]["retrieval"], distinct[1]["retrieval"])
    with pytest.raises(FloatingPointError):
        readout_losses(p, rows.index_fill(0, torch.tensor([2]), torch.nan), zero, one, image)
    with pytest.raises(ValueError):
        readout_losses(p[:0], y[:0], zero, one)


def test_single_samples_give_the_same_signal_as_a_whole_recording():
    x = np.random.default_rng(0).normal(size=(2, 12_000)) * 1e-5
    make = lambda: CausalPreprocessor(2, band_hz=(0.5, 95.0), notch_hz=(50.0,), clamp=20.0)  # noqa: E731
    whole, stream = make()(x), make()
    np.testing.assert_array_equal(np.concatenate([stream(x[:, k : k + 1]) for k in range(x.shape[1])], 1), whole)
