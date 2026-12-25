from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from mindseye import stage8_geometry as g
from mindseye import stage8_inmortal as m
from test_stage8_0 import Head, gen, setup  # noqa: F401

NEW = {"l06_cosine": 1.0, "l06_retrieval": 0.5, "l06_spatial_cosine": 0.25, "l06_mse": 0.1, "dino_velocity": 1.0, "dino_cosine": 0.5}


def build(**changes):
    torch.manual_seed(0)
    stats = {"ubm_mean": torch.zeros(63, 768), "ubm_scale": torch.ones(768), "dino_mean": torch.zeros(16, 768), "dino_scale": torch.ones(16, 768)}
    return m.Inmortal(replace(m.InmortalConfig(), **changes), Head(), nn.Linear(768, 15 * 768), stats)


def test_denoising_loss_is_the_velocity_loss_without_its_level_weight():
    y, start, noise, s = torch.randn(4, 16, 768), torch.randn(4, 16, 768), torch.randn(4, 16, 768), torch.tensor([0.25, 0.5, 0.75, 1.0])
    guess = lambda x, s: 0.5 * x  # noqa: E731
    a, b = m.denoising_loss(guess, start, y, noise, s), m.velocity_loss(guess, start, y, noise, s)
    torch.testing.assert_close(a, b * s[:, None] ** 2, atol=1e-4, rtol=1e-4)


def test_conditioning_keeps_every_other_initial_weight():
    old, new = build().state_dict(), build(l06_conditioning="context").state_dict()
    assert set(new) - set(old) == {f"l06_condition.{k}" for k in ("project.weight", "project.bias", "position", "logit")}
    assert all(torch.equal(v, new[k]) for k, v in old.items())


def test_alpha_starts_at_a_tenth_scales_the_residual_and_learns():
    model = build(l06_conditioning="context")
    assert float(model.l06_condition.gain) == pytest.approx(0.1)
    d = model.dino_denoiser
    nn.init.normal_(d.out.weight, std=1e-2)
    start, zero = torch.randn(2, 16, 768), torch.zeros(2, 16, 768)
    args = (zero, torch.ones(2), start, (zero,), (torch.zeros(2, 63, 768),))
    extra = model.l06_condition(torch.randn(2, 17, 768))
    full, small = d(*args, condition=(extra,)) - start, d(*args, condition=(extra,), gain=model.l06_condition.gain) - start
    torch.testing.assert_close(small, 0.1 * full, atol=1e-5, rtol=1e-3)
    assert not torch.allclose(full, d(*args) - start)  # the condition is read


def test_layer6_learns_from_its_own_targets_only_and_true_layer6_never_reaches_the_prediction(setup):  # noqa: F811
    _, image, tokens, eeg, alive = setup
    model = build(l06_conditioning="context", loss_weights=NEW)
    nn.init.normal_(model.dino_denoiser.out.weight, std=1e-3)
    ids = torch.tensor([[1, 2, 3, 4], [5, 6, -1, -1], [7, 1, 2, -1]])
    batch = {"image": ids, "supervised": ids >= 0, "presentation": torch.arange(12).view(3, 4)}
    targets = {"dino": torch.randn(9, 16, 768), "clip": torch.randn(9, 1024), "l06": torch.randn(9, 17, 768)}
    contrast = lambda x, y: nn.functional.cross_entropy(x @ nn.functional.normalize(y, dim=1).T, torch.arange(len(x)))  # noqa: E731

    def losses(targets):
        ups = m.rollout(model, tokens, eeg, alive, generator=gen(), image=image, training=True)
        return m.sequence_losses(model, ups, batch, tokens, targets, contrast, m.RepeatMemory(9, torch.device("cpu")), gen(), torch.arange(9) > 0)

    a, b = losses(targets), losses(targets | {"l06": -targets["l06"]})
    assert set(a) == set(NEW) and all(torch.equal(a[k], b[k]) == k.startswith("dino") for k in NEW)
    head = model.parameter_groups()
    grad = lambda loss, group: torch.autograd.grad(loss, head[group], retain_graph=True, allow_unused=True)  # noqa: E731
    final = a["dino_velocity"] + a["dino_cosine"]
    assert all(v is None for k in ("l06_global", "l06_spatial") for v in grad(final, k))
    assert all(v is not None and v.abs().sum() > 0 for v in grad(final, "l06_conditioning"))
    assert all(v is not None and v.abs().sum() > 0 for v in grad(a["l06_cosine"], "l06_global"))


def test_the_layer6_term_is_separate_and_leaves_the_denoiser_alone(setup):  # noqa: F811
    _, _, tokens, eeg, alive = setup
    base, new = build(), build(l06_conditioning="residual", l06_gradient=(0.0, 0.0, 0.25, 0.25, 1.0))
    assert all(torch.equal(v, new.state_dict()[k]) for k, v in base.state_dict().items())
    for model in (base, new):
        nn.init.constant_(model.dino_denoiser.out.weight, 1e-4)
    run = lambda model: m.rollout(model, tokens, eeg, alive, generator=gen(), image=None)[-1][1]  # noqa: E731
    assert torch.equal(run(base).state.dino, run(new).state.dino)  # the same model until its own term has learned something
    nn.init.normal_(new.l06_condition.out.weight, std=1e-2)
    with torch.no_grad():
        both = run(new).state.dino - run(base).state.dino
        new.l06_condition.logit.fill_(-30.0)
        assert both.abs().max() > 1e-4 and torch.allclose(run(new).state.dino, run(base).state.dino, atol=1e-6)
        new.l06_condition.logit.fill_(0.0)
    grads = []
    for epoch in (0, 1, 2, 4, 9):
        new.start_epoch(epoch)
        up = m.rollout(new, tokens[:, :1], eeg[:, :1], alive[:, :1], generator=gen(), image=None)[0][1]
        g_ = torch.autograd.grad(up.state.dino.square().sum(), new.head.l06_global_proj.parameters(), allow_unused=True)
        grads.append(torch.zeros(1) if g_[0] is None else g_[0])
    assert not grads[0].any() and not grads[1].any() and grads[3].any()
    torch.testing.assert_close(grads[2], 0.25 * grads[3])
    torch.testing.assert_close(grads[4], grads[3])


def test_geometry_separates_a_good_a_shrunken_and_a_collapsed_prediction():
    torch.manual_seed(0)
    y = torch.randn(300, 40) * torch.linspace(3, 0.1, 40)
    axes = g.principal_axes(y, 5)
    torch.testing.assert_close(axes.T @ axes, torch.eye(5), atol=1e-4, rtol=1e-4)
    wide = g.principal_axes(y.T @ torch.randn(300, 30), 5)  # more rows than columns and the reverse
    assert wide.shape == (30, 5)
    zero = torch.zeros(40)
    same, half = g.geometry(y, y, zero, axes), g.geometry(y / 2, y, zero, axes)
    flat = g.geometry(y[:1] + 1e-3 * torch.randn(300, 1) @ torch.randn(1, 40), y, zero, axes)
    assert same["covariance_alignment"] == pytest.approx(1, abs=1e-4) and half["covariance_alignment"] == pytest.approx(1, abs=1e-4)
    assert half["rms_relative_to_target"] == pytest.approx(0.5, abs=1e-4) and half["components"]["explained"][0] == pytest.approx(0.75, abs=1e-3)
    assert flat["effective_rank"] < 3 < same["effective_rank"] and flat["rms_relative_to_target"] < 0.01
    stim = torch.tensor([0, 1, 0])
    torch.testing.assert_close(g.image_means(torch.tensor([[1.0], [5.0], [3.0]]), stim), torch.tensor([[2.0], [5.0]]))


def test_rendering_cannot_change_the_neural_states(setup):  # noqa: F811
    _, image, tokens, eeg, alive = setup
    keys = torch.arange(12).view(3, 4)
    other = SimpleNamespace(**vars(image) | {"refine": lambda z, eps: image.refine(z, eps.flip(0)) + 5})  # another renderer seed

    def run(model, renderer):
        for net in (model.ubm_denoiser, model.dino_denoiser):
            torch.nn.init.constant_(net.out.weight, 1e-4)
        with torch.no_grad():
            return [u for _, u in m.rollout(model, tokens, eeg, alive, keys=keys, image=renderer)]

    model = build(l06_conditioning="context")
    off, on, seed = (run(model, r) for r in (None, image, other))
    for a, b, c in zip(off, on, seed):
        assert all(torch.equal(getattr(a.state, k), getattr(v.state, k)) for k in ("ubm", "dino") for v in (b, c))
    assert (off[1].ubm_gate[..., 2] > 0).all() and (on[1].dino_gate[..., 2] == 0).all()  # DINO still reaches UBM
    assert not torch.equal(on[1].state.image, seed[1].state.image)
    legacy = build(image_input=True, image_feedback=True)
    assert not torch.equal(run(legacy, image)[1].state.dino, run(legacy, other)[1].state.dino)


def test_without_image_input_the_dino_level_has_no_image_weights_and_every_level_can_be_cut_alone(setup):  # noqa: F811
    _, _, tokens, eeg, alive = setup
    model = build(l06_conditioning="context")
    assert not [k for k in model.state_dict() if "image_to_dino" in k] and len(model.dino_denoiser.contexts) == 1
    with pytest.raises(ValueError):
        build(image_feedback=True)
    gates = {}
    for cut in (None, "ubm_self", "dino_self", "dino_to_ubm"):
        with torch.no_grad():
            up = m.rollout(model, tokens, eeg, alive, generator=gen(), image=None, mode=m.Mode(**({cut: False} if cut else {})))[1][1]
        gates[cut] = [bool((g > 0).all()) for g in (up.ubm_gate[..., 1], up.dino_gate[..., 1], up.ubm_gate[..., 2])]
    assert gates == {None: [True] * 3, "ubm_self": [False, True, True], "dino_self": [True, False, True], "dino_to_ubm": [True, True, False]}
