from __future__ import annotations

import numpy as np
import pytest
import torch

from mindseye.stage7_12_retention import (
    EVAL_ROLES,
    POLICIES,
    ROLE,
    ROLES,
    TRAINABLE,
    Events,
    combine_reports,
    filter_leakage,
    neighbourhood_images,
    near_role,
    observation_metrics,
    policy_report,
    retained,
    shared_samples,
)


def _events(seed: int = 0, n: int = 400) -> Events:
    rng = np.random.default_rng(seed)
    rec = np.repeat([0, 1], n)
    onset = np.concatenate([150 + np.cumsum(rng.integers(190, 215, n)) for _ in range(2)])
    role = rng.choice(len(ROLES), 2 * n, p=[0.5, 0.1, 0.08, 0.08, 0.12, 0.08, 0.04])
    image = np.where(role == ROLE["catch"], -1, rng.integers(0, 60, 2 * n))
    return Events(rec, onset, role, image, np.repeat(onset[[n - 1, -1]] + 450, n), 1000.0, 100)


def _brute_shared(ev: Events, i: int, w: tuple[int, int], roles, w2: tuple[int, int]) -> int:
    mine = set(range(ev.onset[i] + w[0], ev.onset[i] + w[1]))
    held = set()
    for j in np.flatnonzero((ev.rec == ev.rec[i]) & np.isin(ev.role, [ROLE[r] for r in roles])):
        held |= set(range(ev.onset[j] + w2[0], ev.onset[j] + w2[1]))
    return len(mine & held)


@pytest.mark.parametrize("name", list(POLICIES))
def test_policies_match_brute_force_sample_sets(name):
    ev, p = _events(n=120), POLICIES[name]
    w = ev.samples(p.window_ms)
    keep = retained(ev, p)
    for i in range(len(ev)):
        ok = ev.role[i] in [ROLE[r] for r in (*TRAINABLE, *p.released)] and ev.onset[i] + w[1] <= ev.n_samples[i]
        ok = ok and _brute_shared(ev, i, w, p.protected, w) == 0
        if p.onset_only:
            inside = (ev.rec == ev.rec[i]) & (ev.onset > ev.onset[i]) & (ev.onset < ev.onset[i] + w[1])
            ok = ok and not np.isin(ev.role[inside], [ROLE[r] for r in p.onset_only]).any()
        assert keep[i] == ok, (name, i)


def test_shared_samples_matches_brute_force_across_window_shapes():
    ev = _events(3, 80)
    rows = np.isin(ev.role, [ROLE[r] for r in TRAINABLE])
    held = ev.role == ROLE["dev_select"]
    got = shared_samples(ev, rows, (100, 300), held, (0, 500))
    for i in np.flatnonzero(rows):
        assert got[i] == _brute_shared(ev, i, (100, 300), ["dev_select"], (0, 500))
    assert not got[~rows].any()


def test_exact_policies_share_nothing_and_diagnostic_never_touches_sealed():
    ev = _events(1)
    for name, p in POLICIES.items():
        r = policy_report(ev, retained(ev, p), p, 60)
        assert all(r["shared_samples"][k] == 0 for k in p.protected), name
        assert r["trials"] == sum(r["trials_by_role"].values()) == sum(int(k) * v for k, v in r["stimuli_with_repetitions"].items())
    p5 = policy_report(ev, retained(ev, POLICIES["P5"]), POLICIES["P5"], 60)
    assert p5["shared_samples"]["dev_select"] > 0 and p5["shared_samples"]["sealed"] == 0


def test_recordings_do_not_interact():
    ev = Events(np.array([0, 1]), np.array([1000, 1000]), np.array([ROLE["train_fit"], ROLE["sealed"]]), np.array([0, 1]),
                np.array([5000, 5000]), 1000.0, 100)
    assert retained(ev, POLICIES["P1"]).tolist() == [True, False]
    assert not near_role(ev, EVAL_ROLES, 9999, 9999)[0]


def test_combined_report_and_fixed_subset():
    ev = _events(2)
    keep = retained(ev, POLICIES["P3"])
    r = policy_report(ev, keep, POLICIES["P3"], 60)
    c = combine_reports({"a": r, "b": r}, np.bincount(ev.image[keep], minlength=60), 100)
    assert c["trials"] == 2 * keep.sum() and np.isclose(sum(c["percent_of_subject_stimuli_with_repetitions"].values()), 100)
    ids = [f"i{k}" for k in range(100)]
    assert neighbourhood_images(ids) == neighbourhood_images(ids[::-1]) and len(neighbourhood_images(ids)) == 25


def test_unsorted_events_are_rejected():
    with pytest.raises(ValueError):
        Events(np.array([0, 0]), np.array([10, 5]), np.zeros(2, int), np.zeros(2, int), np.array([99, 99]), 1000.0, 100)


def test_filter_leakage_is_local_and_falls_with_distance():
    r = filter_leakage(1000.0, (0.1, 75.0), (50.0, 60.0), 200, [0, 200, 400, 1000])
    w = [r["window_energy_from_window_at_lag"][k] for k in ("0", "200", "400", "1000")]
    assert w[0] > 0.9 and w[0] > w[1] > w[2] > w[3] >= 0 and w[1] < 0.05
    assert r["energy_beyond_ms"]["1000"] < 0.001


def test_observation_metrics_match_stimulus_metrics():
    from mindseye.stage7_11_global import vector_metrics

    gen = torch.Generator().manual_seed(0)
    gt = torch.randn(40, 16, generator=gen)
    pred, mu = gt + 2 * torch.randn(40, 16, generator=gen), torch.zeros(16)
    got = observation_metrics(pred, np.arange(40), gt, mu, pred.mean(0))
    want = vector_metrics(pred, gt, mu)[1]
    for k in ("cosine", "two_way"):
        np.testing.assert_allclose(got[k], want[k], atol=1e-5)
