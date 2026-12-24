import numpy as np
import torch

from mindseye import stage8_curriculum as c
from mindseye import stage8_inmortal as m
from mindseye import stage8_nod as nod
from mindseye import stage8_stream as st
from mindseye.stage7_12_retention import EVAL_ROLES, ROLE, Events
from test_stage8_0 import make_events, setup  # noqa: F401

CFG = c.StreamConfig()


def things(seed=0, n=400):
    rng = np.random.default_rng(seed)
    ev = make_events(rng.choice(["train_fit", "dev_select", "sealed"], n, p=[0.93, 0.05, 0.02]))
    data = st.Recordings(0, ev, {0: rng.normal(size=(63, ev.n_samples[0] // 5)).astype(np.float16)})
    return ev, data, st.clean_spans(ev, EVAL_ROLES, [0])


def test_125_ms_grid_is_the_union_of_two_250_ms_grids():
    _, data, spans = things()
    starts = lambda stride, off: {q.start + stride * i for s in spans for q in st.make_sequences(  # noqa: E731
        data, [s], st.TRAINABLE, length=None, offset=off, stride=stride) for i in range(len(q))}
    every = {s.start + 125 * i for s in spans for i in range(s.updates(0, 125))}
    slow = {s.start + off + 250 * i for s in spans for off in (0, 125) for i in range(s.updates(off, 250))}
    assert every == slow and starts(125, 0) <= every and starts(250, 0) <= starts(125, 0)


def test_every_update_is_scheduled_once_in_order_and_stays_clean():
    ev, data, spans = things()
    segs = c.segments(data, "x", spans, st.TRAINABLE, st.NEAREST_500, CFG, epoch=1)
    assert {q.stride for q in segs} == {125, 250}
    plan = c.lanes(segs, CFG, np.random.default_rng(0))
    seen, where = {}, {}
    held = [(o, o + 500) for o, r in zip(ev.onset, ev.role) if r in (ROLE["dev_select"], ROLE["sealed"])]
    for k, chunk in enumerate(plan):
        assert len(chunk) == CFG.lanes and all(sum((p.stop - p.first) * segs[p.segment].stride for p in lane) <= 2000 for lane in chunk)
        for lane, pieces in enumerate(chunk):
            for p in pieces:
                assert seen.get(p.segment, 0) == p.first and where.setdefault(p.segment, lane) == lane
                seen[p.segment] = p.stop
        b = c.chunk_batch(chunk, segs, {0: data})
        for end, more in zip(b["end"][b["alive"]], b["future_valid"][b["alive"]]):  # the forecast target is as clean as the window
            assert all(end + 125 * more <= lo or end - 500 >= hi for lo, hi in held)
        i, j = np.argwhere(b["future_valid"])[0]
        np.testing.assert_array_equal(b["future"][i, j], data.signals[0][:, b["end"][i, j] // 5 :][:, :25].astype(np.float32))
    assert [seen[i] for i in range(len(segs))] == [len(q) for q in segs]


def test_phases_rotate_and_do_not_depend_on_other_segments():
    _, data, spans = things()
    one = [c.segments(data, "x", spans[:1], st.TRAINABLE, st.NEAREST_500, CFG, epoch=e)[0].start - spans[0].start for e in range(5)]
    slack = (spans[0].stop - spans[0].start - 500) // 5 * 5
    assert sorted(one) == sorted(min(p, slack) for p in c.PHASES)


def test_nod_fixation_does_not_reset_the_state():
    ev = nod.build_events({1: (500 + 1500 * np.arange(20), np.arange(20), 40_000)})
    data = st.Recordings(0, ev, {1: np.random.default_rng(0).normal(size=(63, 8000)).astype(np.float16)})
    segs = c.segments(data, "x", st.clean_spans(ev, (), [1], 0, nod.ACTIVE), ("train_fit",), nod.ACTIVE, CFG, None)
    resets = sum(int(c.chunk_batch(k, segs, {0: data})["reset"].sum()) for k in c.lanes(segs, CFG))
    assert len(segs) == 1 and resets == 1 and len(segs[0]) > 200 and 0.3 < segs[0].supervised.mean() < 0.6


def test_chunked_and_uninterrupted_rollouts_agree(setup):  # noqa: F811
    model, image, *_ = setup
    _, data, spans = things(3, 120)
    segs = sorted(c.segments(data, "x", spans, st.TRAINABLE, st.NEAREST_500, CFG, None), key=len)[-5:]
    proj = torch.randn(100, 768, generator=torch.Generator().manual_seed(1)) / 10
    small = c.StreamConfig(lanes=2, chunk_ms=500)
    key = lambda end: torch.where(end >= 0, end, 0)  # noqa: E731

    def play(cfg):
        out, state = {}, None
        for chunk in c.lanes(segs, cfg):
            b = {k: torch.from_numpy(v) for k, v in c.chunk_batch(chunk, segs, {0: data}).items()}
            with torch.no_grad():
                ups, state = c.stream_rollout(model, b["eeg"] @ proj, b, state, image=image, keys=key(b["end"]))
            t = [i for i in range(b["alive"].shape[1]) if b["alive"][:, i].any()]
            for i, (at, up) in zip(t, ups):
                out |= {int(b["end"][a, i]): up.state.dino[j] for j, a in enumerate(at)}
        return out

    cut, whole = play(small), play(c.StreamConfig(lanes=1, chunk_ms=1_000_000))
    assert cut.keys() == whole.keys() and len(cut) == sum(map(len, segs))
    for k in cut:
        torch.testing.assert_close(cut[k], whole[k], atol=1e-5, rtol=1e-4)
    first = m.rollout(model, torch.from_numpy(st.collate([segs[-1]], {0: data})["eeg"]) @ proj, torch.from_numpy(st.collate([segs[-1]], {0: data})["eeg"]),
                      torch.ones(1, len(segs[-1]), dtype=torch.bool), image=image, keys=torch.from_numpy(st.collate([segs[-1]], {0: data})["end"]))
    torch.testing.assert_close(first[-1][1].state.dino[0], whole[segs[-1].start + 500 + 125 * (len(segs[-1]) - 1)], atol=1e-5, rtol=1e-4)


def test_whole_run_split_alternates_and_relaxation_never_touches_sealed_images():
    ev = Events(rec=np.repeat(np.arange(20), 2), onset=np.tile([1000, 1200], 20), role=np.tile([ROLE["dev_calib"], ROLE["sealed"]], 20),
                image=np.arange(40), n_samples=np.full(40, 5000), sfreq=1000.0, duration=100)
    s = c.outer_split(ev)
    assert s["confirmation"] == [4, 5, 14, 15] and s["development"] == [3, 6, 13, 16] and len(s["train"]) == 12
    r = c.relaxed_roles(ev, np.array([0, 1]))
    assert (r.role[1::2] == ROLE["sealed"]).all() and r.role[0] == ROLE["dev_select"] and (r.role[2::2] == ROLE["train_fit"]).all()
