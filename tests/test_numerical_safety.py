"""Deliberate NaN and Inf at every interface: masked positions stay harmless, supervised ones fail at once."""

import pytest
import torch
import torch.nn as nn
from test_stage8_0 import gen, setup  # noqa: F401

import mindseye.stage8_inmortal as m
import mindseye.stage8_training as tr

ALLOWED = torch.arange(9) > 0


@pytest.fixture
def step(setup):  # noqa: F811
    model, image, tokens, eeg, alive = setup
    ids = torch.tensor([[1, 2, 3, 4], [5, 6, -1, -1], [7, 1, 0, -1]])
    batch = {"image": ids, "supervised": ids > 0, "presentation": torch.arange(12).view(3, 4)}
    targets = {"dino": torch.randn(9, 16, 768), "clip": torch.randn(9, 1024), "l06": torch.randn(9, 17, 768)}
    for v in targets.values():
        v[0] = torch.nan  # reserved; shown at one unsupervised update
    contrast = lambda x, y: nn.functional.cross_entropy(x @ nn.functional.normalize(y, dim=1).T, torch.arange(len(x)))  # noqa: E731

    def losses(weights=None, batch=batch):
        object.__setattr__(model.cfg, "loss_weights", dict(m.InmortalConfig().loss_weights) | (weights or {}))
        ups = m.rollout(model, tokens, eeg, alive, generator=gen(), image=image, training=True)
        return m.sequence_losses(model, ups, batch, tokens, targets, contrast, m.RepeatMemory(9, torch.device("cpu")), gen(), ALLOWED)

    before = model.cfg.loss_weights
    yield losses, batch, targets, (model, tokens, eeg, alive, image)
    object.__setattr__(model.cfg, "loss_weights", before)


def test_masked_nan_is_harmless_and_supervised_nan_fails(step):
    losses, batch, targets, _ = step
    out = losses()
    assert all(torch.isfinite(v) for v in out.values())
    model = step[3][0]
    sum(out.values()).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    model.zero_grad()
    with pytest.raises(ValueError, match="not allowed"):  # the reserved image becomes supervised
        losses(batch=batch | {"supervised": batch["image"] >= 0})
    for k in ("dino", "l06", "clip"):
        kept = targets[k].clone()
        targets[k][5].view(-1)[0] = torch.nan
        with pytest.raises(FloatingPointError):
            losses()
        targets[k].copy_(kept)


def test_a_disabled_loss_is_not_computed(step):
    losses, _, targets, _ = step
    targets["clip"].fill_(torch.nan)
    out = losses({"clip": 0.0})
    assert "clip" not in out and all(torch.isfinite(v) for v in out.values())


def test_an_invalid_recurrent_state_fails(step):
    model, tokens, eeg, alive, _ = step[3]
    bad = eeg.clone()
    bad[0, 0, 0, 0] = torch.inf
    with pytest.raises(FloatingPointError, match="recurrent"), torch.no_grad():
        m.rollout(model, tokens, bad, alive, generator=gen(), image=None)


def test_an_invalid_state_of_a_sequence_that_ends_early_fails(step):
    model, tokens, eeg, alive, _ = step[3]
    short = int((~alive[:, -1]).nonzero()[0])
    bad = eeg.clone()
    bad[short, 0, 0, 0] = torch.inf
    with pytest.raises(FloatingPointError, match="recurrent"), torch.no_grad():
        m.rollout(model, tokens, bad, alive, generator=gen(), image=None, mode=m.MODES["stateless"])


def test_no_supervised_update_is_a_clear_error_and_disabled_memory_stays_empty(step, monkeypatch):
    losses, batch, _, _ = step
    with pytest.raises(ValueError, match="supervised update"):
        losses(batch=batch | {"supervised": torch.zeros_like(batch["supervised"])})
    monkeypatch.setattr(m.RepeatMemory, "loss", lambda *_: pytest.fail("disabled loss was computed"))
    assert set(losses({"ubm_repeat": 0.0, "dino_velocity": 0.0, "ubm_velocity": 0.0})) == {"dino_cosine", "dino_retrieval", "clip", "l06_mse"}


def test_repeat_memory_keeps_the_last_presentation_of_an_image():
    memory, u = m.RepeatMemory(4, torch.device("cpu")), torch.randn(3, 63, 768)
    memory.loss(u, torch.tensor([2, 1, 2]), torch.tensor([10, 11, 12]))
    assert memory.source.tolist() == [-1, 11, 12, -1] and torch.allclose(memory.value[2], u[2].mean(0))


def test_checked_targets():
    bank = torch.randn(9, 4)
    assert torch.equal(m.checked_targets(bank, torch.tensor([3, 3, 8]), ALLOWED), bank[[3, 3, 8]])
    for ids, error in ((torch.tensor([1.0]), TypeError), (torch.tensor([9]), IndexError), (torch.tensor([-1]), IndexError), (torch.tensor([0]), ValueError)):
        with pytest.raises(error):
            m.checked_targets(bank, ids, ALLOWED)


def test_an_invalid_gradient_never_reaches_the_weights():
    p = nn.Parameter(torch.ones(3))
    opt = tr.PhasedOptimizer({"a": [p]}, {"a": 0.1}, clip=1.0, warmup_fraction=0.1, floor=0.1)
    opt.start_phase(10)
    p.grad = torch.tensor([1.0, torch.nan, 0.0])
    with pytest.raises(RuntimeError):
        opt.step()
    assert torch.equal(p.detach(), torch.ones(3)) and not opt.adam.state
    p.grad = torch.ones(3)
    row = opt.step(measure=True)
    assert row["group_gradient_norm"]["a"] == pytest.approx(3**0.5) and row["gradient_norm"] == pytest.approx(3**0.5)


def test_checkpoints_and_scores_refuse_invalid_values(tmp_path):
    with pytest.raises(FloatingPointError, match="model.w"):
        tr.save_checkpoint(tmp_path / "x.pt", "d", gen(), {"model": {"w": torch.tensor([torch.inf])}})
    assert not list(tmp_path.iterdir())
    stim = torch.tensor([0, 0, 2])
    with pytest.raises(FloatingPointError):
        tr.per_image(torch.tensor([1.0, torch.nan, 1.0]), stim, 3)
    s = tr.summarize({"a": tr.per_image(torch.tensor([1.0, 0.0, 1.0]), stim, 3)})["a"]
    assert (s["images"], s["images_without_updates"], s["mean"]) == (2, 1, 0.75)
    with pytest.raises(FloatingPointError):
        tr.summarize({"a": torch.tensor([1.0, torch.inf])})
