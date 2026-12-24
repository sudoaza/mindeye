import numpy as np
import pytest

from mindseye import stage8_nod as nod
from mindseye import stage8_stream as st


def test_fixation_has_no_target_but_keeps_the_stream_alive():
    on = 500 + 1500 * np.arange(20)
    ev = nod.build_events({1: (on, np.arange(20), 40_000)})
    spans = st.clean_spans(ev, (), [1], 0, nod.ACTIVE)
    assert len(spans) == 1
    signal = np.random.default_rng(0).normal(size=(63, 8000)).astype(np.float16)
    data = st.Recordings(0, ev, {1: signal})
    (seq,) = st.make_sequences(data, spans, ("train_fit",), length=None, rule=nod.ACTIVE)
    age = seq.start + 500 + 250 * np.arange(len(seq)) - on[seq.row]
    assert ((age >= 375) & (age <= 900))[seq.supervised].all() and (age[~seq.supervised] > 900).all()
    assert 0.4 < seq.supervised.mean() < 0.55 and (seq.image[~seq.supervised] == -1).all()
    (watched,) = st.make_sequences(data, spans, ("train_fit",), length=None, rule=nod.OBSERVE)
    assert watched.supervised.all() and np.array_equal(watched.row, seq.row)


def test_test_runs_are_refused_and_order_is_confirmed_by_reaction_times():
    for run in (8, 9, 24, 25, *range(27, 33)):
        with pytest.raises(ValueError):
            nod.build_events({run: (np.array([500]), np.array([0]), 2000)})
    rng = np.random.default_rng(1)
    onset, rt = 0.5 + 1.5 * np.arange(100), rng.uniform(0.3, 1.1, 100)
    assert nod.presentations(onset, onset + rt - 0.1, rt)[1] == 2000
    with pytest.raises(ValueError):
        nod.presentations(onset, onset + rt - 0.1, np.roll(rt, 1))


def test_montage_map_copies_shared_electrodes_and_removes_the_reference():
    import mne

    pos = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
    have = ["Fz", "Cz", "Pz", "Oz", "C3", "C4", "F3", "F4", "P3", "P4", "O1", "O2", "T7", "T8", "F7", "F8", "P7", "P8", "M1", "M2"]
    want = ["Cz", "TP9", "O1"]
    m = nod.montage_matrix(have, pos, want, np.stack([pos[w] for w in want]))
    x = np.random.default_rng(0).normal(size=(20, 5))
    np.testing.assert_allclose((m @ x)[0], x[1] - x[0], atol=1e-9)
    np.testing.assert_allclose(m @ (x + 7.0), m @ x, atol=0.3)
    assert abs(m[1, have.index("M1")]) > 0.2
