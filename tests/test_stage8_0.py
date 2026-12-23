from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from mindseye import stage8_inmortal as m
from mindseye import stage8_stream as st
from mindseye.stage7_12_retention import EVAL_ROLES, ROLE, Events


def make_events(roles, soa=200, n=None, image=None):
    on = 1000 + soa * np.arange(len(roles))
    k = len(roles)
    return Events(rec=np.zeros(k, int), onset=on, role=np.array([ROLE[r] for r in roles]),
                  image=np.arange(k) if image is None else image, n_samples=np.full(k, n or on[-1] + 3000), sfreq=1000.0, duration=100)


def test_training_windows_never_touch_a_reserved_response():
    rng = np.random.default_rng(0)
    roles = rng.choice(["train_fit", "unused", "dev_select", "sealed"], 400, p=[0.7, 0.15, 0.1, 0.05])
    ev = make_events(roles)
    spans = st.clean_spans(ev, EVAL_ROLES, [0])
    assert spans and st.exposure(ev, spans) == 0
    held = [(o, o + 500) for o, r in zip(ev.onset, roles) if r in EVAL_ROLES]
    data = st.Recordings(0, ev, {0: rng.normal(size=(63, ev.n_samples[0] // 5)).astype(np.float16)})
    seqs = st.make_sequences(data, spans, st.TRAINABLE, length=8, rng=rng)
    assert seqs and max(map(len, seqs)) <= 8
    for q in seqs:  # the complete history of every sequence is clean, not only its supervised windows
        a, b = q.start, q.start + 250 * (len(q) - 1) + 500
        assert all(b <= h0 or a >= h1 for h0, h1 in held)
        assert ((q.age[q.supervised] >= 230) & (q.age[q.supervised] <= 500)).all()
        assert set(ev.role[q.row[q.supervised]]) <= {ROLE["train_fit"], ROLE["unused"]}


def test_targets_follow_real_onsets_and_pauses_reset_the_state():
    ev = make_events(["train_fit"] * 4)
    row, ok = st.targets(ev, np.arange(4), np.array([1229, 1230, 1430, 2100, 2200]), ("train_fit",))
    assert ok.tolist() == [False, True, True, True, False] and row[1:4].tolist() == [0, 1, 3]
    on = np.concatenate([1000 + 200 * np.arange(5), 6000 + 200 * np.arange(5)])
    ev = Events(rec=np.zeros(10, int), onset=on, role=np.zeros(10, int), image=np.arange(10), n_samples=np.full(10, 9000), sfreq=1000.0, duration=100)
    spans = st.clean_spans(ev, EVAL_ROLES, [0])
    assert [(s.start, s.stop) for s in spans] == [(730, 2300), (5730, 7300)]


def test_older_target_age_shifts_targets_and_spans():
    ev = make_events(["train_fit"] * 10)
    ends = np.array([1500, 1700, 1900])
    row230, ok230 = st.targets(ev, np.arange(10), ends, ("train_fit",))
    row500, ok500 = st.targets(ev, np.arange(10), ends, ("train_fit",), min_age=500)
    assert row230.tolist() == [1, 2, 3] and ok230.all()  # every target is 300 ms old
    assert row500.tolist() == [0, 1, 2] and ok500.all()  # every target is exactly 500 ms old
    spans230 = st.clean_spans(ev, EVAL_ROLES, [0])
    spans500 = st.clean_spans(ev, EVAL_ROLES, [0], min_age=500)
    assert spans500[0].start - spans230[0].start == 270
    assert st.exposure(ev, spans500) == 0
    rng = np.random.default_rng(2)
    data = st.Recordings(0, ev, {0: rng.normal(size=(63, ev.n_samples[0] // 5)).astype(np.float16)})
    seqs = st.make_sequences(data, spans500, st.TRAINABLE, length=8, rng=rng, min_age=500)
    assert seqs and all((q.age[q.supervised] >= 500).all() for q in seqs)


def test_causal_preprocessing_ignores_the_future_and_the_chunking():
    rng = np.random.default_rng(1)
    x = (rng.normal(size=(3, 25_000)).cumsum(1) * 1e-7 + 1e-3).astype(np.float64)
    make = lambda: st.CausalPreprocessor(3, band_hz=(0.1, 75.0), notch_hz=(50.0, 60.0), clamp=20.0)  # noqa: E731
    whole = make()(x)
    p, i, parts = make(), 0, []
    for n in rng.integers(1, 700, 200):
        parts.append(p(x[:, i : i + n]))
        i += n
        if i >= x.shape[1]:
            break
    np.testing.assert_allclose(np.concatenate(parts, 1), whole[:, : sum(q.shape[1] for q in parts)], rtol=1e-4, atol=1e-4)
    changed = x.copy()
    changed[:, 20_000:] += 1.0
    np.testing.assert_array_equal(make()(changed)[:, :4000], whole[:, :4000])
    assert whole.shape == (3, 5000) and 0.3 < np.median(np.abs(whole[:, 2000:])) < 2


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = PoolMean()
        self.reg_proj, self.clip_vith_proj, self.l06_global_proj = nn.Linear(768, 768), nn.Linear(768, 1024), nn.Linear(768, 768)
        self.l06_spatial = SpatialMean()


class PoolMean(nn.Linear):
    def __init__(self):
        super().__init__(768, 768)

    def forward(self, x):
        return super().forward(x.mean(1))


class SpatialMean(nn.Linear):
    def __init__(self):
        super().__init__(768, 768)

    def forward(self, x):
        return super().forward(x[:, :16])


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(0)
    stats = {"ubm_mean": torch.zeros(63, 768), "ubm_scale": torch.ones(768), "dino_mean": torch.zeros(16, 768), "dino_scale": torch.ones(16, 768)}
    model = m.Inmortal(m.InmortalConfig(), Head(), nn.Linear(768, 15 * 768), stats)
    image = SimpleNamespace(
        position_mean=torch.zeros(256, 768), refine=lambda z, eps: 0.9 * z + 0.01 * eps,
        compose=lambda g, s: m.reconstruct_native_base_latent(g, m.dct15_to_spatial(s), torch.zeros(256, 768)))
    b, t = 3, 4
    alive = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0], [1, 1, 1, 0]]).bool()
    return model, image, torch.randn(b, t, 63, 768), torch.randn(b, t, 63, 100), alive


def gen():
    return torch.Generator().manual_seed(0)


def test_untrained_levels_return_the_gated_estimate(setup):
    model, _, tokens, eeg, alive = setup
    with torch.no_grad():
        (_, up), *_ = m.rollout(model, tokens, eeg, alive, generator=gen(), image=None)
    torch.testing.assert_close(up.state.ubm, tokens[:, 0], atol=1e-4, rtol=1e-4)  # no history yet: evidence only
    assert torch.allclose(up.ubm_gate[..., 0], torch.ones(3, 63))
    start = torch.randn(2, 16, 768)
    out = m.integrate(lambda x, s: start, start, torch.randn_like(start), 4)
    torch.testing.assert_close(out, start, atol=1e-5, rtol=1e-5)


def test_modes_reset_and_batching_do_not_leak_history(setup):
    model, image, tokens, eeg, alive = setup
    with torch.no_grad():
        full = m.rollout(model, tokens, eeg, alive, generator=gen(), image=image)
        less = m.rollout(model, tokens, eeg, alive, generator=gen(), image=image, mode=m.MODES["stateless"])
        assert [len(i) for i, _ in full] == [3, 3, 2, 1]
        g = full[1][1].ubm_gate
        torch.testing.assert_close(g[0, 0], torch.tensor([0.85, 0.10, 0.05]), atol=1e-5, rtol=1e-5)
        assert torch.allclose(less[1][1].ubm_gate[..., 0], torch.ones(3, 63)) and (less[1][1].persistence == 0).all()
        assert not torch.allclose(full[1][1].state.dino, less[1][1].state.dino)
        # A contaminated past must be unreachable after a reset.
        dirty, a, b = full[1][1].state, [], []
        for state in (dirty.reset(torch.ones(3, dtype=bool)), m.State.empty(3, torch.device("cpu"))):
            up = model.step(tokens[:, 2], eeg[:, 2], state, own=torch.ones(3, dtype=bool), higher=torch.ones(3, dtype=bool), image=image,
                            noise=m.draw_noise(3, torch.device("cpu"), gen(), image=True))
            (a if not a else b).append(up.state)
    for f in ("ubm", "dino", "image"):
        assert torch.equal(getattr(a[0], f), getattr(b[0], f))


def test_losses_reach_every_trainable_group_through_time(setup):
    model, image, tokens, eeg, alive = setup
    ids = torch.tensor([[1, 2, 3, 4], [5, 6, -1, -1], [7, 1, -1, -1]])
    batch = {"image": ids, "supervised": ids >= 0, "presentation": torch.arange(12).view(3, 4)}
    targets = {"dino": torch.randn(9, 16, 768), "clip": torch.randn(9, 1024), "l06": torch.randn(9, 17, 768)}
    for v in targets.values():
        v[0] = torch.nan  # a reserved image, which unsupervised updates must not pull into the graph
    contrast = lambda x, y: nn.functional.cross_entropy(x @ nn.functional.normalize(y, dim=1).T, torch.arange(len(x)))  # noqa: E731
    for f in (model.ubm_denoiser, model.dino_denoiser):
        nn.init.normal_(f.out.weight, std=1e-3)
    ups = m.rollout(model, tokens, eeg, alive, generator=gen(), image=image, training=True)
    memory = m.RepeatMemory(9, torch.device("cpu"))
    losses = m.sequence_losses(model, ups, batch, tokens, targets, contrast, memory, gen())
    assert set(losses) == set(model.cfg.loss_weights) and all(torch.isfinite(v) for v in losses.values())
    sum(model.cfg.loss_weights[k] * v for k, v in losses.items()).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    for name, params in model.parameter_groups().items():
        assert sum(float(p.grad.abs().sum()) for p in params if p.grad is not None) > 0, name
    assert memory.loss(ups[0][1].state.ubm, ids[:, 0], batch["presentation"][:, 0]) >= 0
    model.zero_grad()
    for f in (model.ubm_denoiser, model.dino_denoiser):
        nn.init.zeros_(f.out.weight)


def test_velocity_loss_is_zero_for_a_perfect_denoiser_and_repeats_are_removed():
    y, start = torch.randn(4, 16, 768), torch.randn(4, 16, 768)
    s = torch.tensor([0.25, 0.5, 0.75, 1.0])
    assert m.velocity_loss(lambda x, s: y, start, y, torch.randn_like(y), s).max() < 1e-8
    assert m.first_of_each(torch.tensor([5, 3, 5, 9, 3])).tolist() == [1, 0, 3]


def test_image_tokens_invert_the_composition():
    g, dct, pos = torch.randn(2, 768), torch.randn(2, 15, 768), torch.randn(256, 768)
    latent = m.reconstruct_native_base_latent(g, m.dct15_to_spatial(dct), pos)
    back = m.image_tokens(latent, pos)
    torch.testing.assert_close(back[:, 0], g, atol=1e-4, rtol=1e-4)
    cos = nn.functional.cosine_similarity(back[:, 1:].flatten(1), dct.flatten(1))
    assert cos.min() > 0.9  # bilinear upsampling smooths the grid
