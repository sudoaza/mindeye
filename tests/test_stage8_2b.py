"""CPU tests of the Stage 8.2B statistics: planted signals must be found, absent ones must not."""

import numpy as np
import pytest
import torch

from mindseye import stage8_validity as va
from mindseye.stage7_11_global import vector_metrics
from mindseye.stage8_training import pairwise_identification, per_image, score_dino


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def data(n=600, k=60, d=48, gain=0.6):
    g = gen()
    gallery = torch.randn(k, d, generator=g)
    image = torch.randint(k, (n,), generator=g)
    return gallery, image, gain * gallery[image] + 2 * torch.randn(n, d, generator=g)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_invalid_predictions_are_refused(bad):
    gallery, image, pred = data()
    for where in ("pred", "gallery"):
        p, y = pred.clone(), gallery.clone()
        (p if where == "pred" else y)[3, 5] = bad
        with pytest.raises(ValueError):
            pairwise_identification(p, y, image)
        with pytest.raises(ValueError):
            va.similarity(p, y)
    p = gallery.clone()
    p[2, 1] = bad
    with pytest.raises(ValueError):
        vector_metrics(p, gallery, torch.zeros(48))


def test_ranking_edge_cases():
    gallery, image, pred = data()
    assert torch.allclose(pairwise_identification(torch.zeros_like(pred), gallery, image), torch.tensor(0.5))  # ties are chance
    with pytest.raises(ValueError):
        pairwise_identification(pred, torch.cat([gallery[:-1], torch.zeros(1, 48)]), image)
    for wrong in (image - 1000, image + 1000):
        with pytest.raises(ValueError):
            pairwise_identification(pred, gallery, wrong)
    twice = torch.cat([gallery[:1], gallery[:1], gallery[2:]])  # an exact tie with one other image
    assert pairwise_identification(gallery[:1], twice, torch.tensor([0]))[0] == pytest.approx(1 - 0.5 / 59)
    v = pairwise_identification(pred, gallery, image)
    assert 0 <= v.min() and v.max() <= 1


def test_deployable_scores_need_a_mean_from_training_streams():
    y, stim, subject = torch.randn(20, 16, 8, generator=gen()), torch.arange(20), torch.zeros(20, dtype=torch.long)
    kw = {"target_mean": torch.zeros(16, 8)}
    assert not any("deployable" in k for k in score_dino(y, y, stim, subject, {}, prediction_mean=None, **kw))
    assert "global_pairwise_deployable" in score_dino(y, y, stim, subject, {}, prediction_mean=torch.zeros(1, 16, 8), **kw)


def test_win_matrix_agrees_with_pairwise_identification():
    gallery, image, pred = data()
    wins = va.win_matrix(va.similarity(pred, gallery))
    assert torch.allclose(wins.gather(1, image[:, None])[:, 0].float(), pairwise_identification(pred, gallery, image).float(), atol=1e-6)
    assert float(wins.mean()) == pytest.approx(0.5)


def test_neighbour_scores_inside_and_outside_the_gallery():
    gallery, image, pred = data()
    sim = va.similarity(pred, gallery)
    want = pairwise_identification(pred, gallery, image).double()
    assert torch.allclose(va.neighbour_scores(sim, pred, gallery[image], image), want, atol=1e-6)
    out = va.neighbour_scores(sim, pred, torch.randn(len(pred), 48, generator=gen(5)), torch.full_like(image, -1))
    assert float(out.mean()) == pytest.approx(0.5, abs=0.05)


def test_permutations_stay_in_their_stratum_and_detect_structure():
    gallery, image, pred = data()
    strata = torch.arange(600) // 50
    p = va.permuted(strata, gen(1))
    assert torch.equal(p.sort().values, torch.arange(600)) and torch.equal(strata[p], strata) and not torch.equal(p, torch.arange(600))
    wins = va.win_matrix(va.similarity(pred, gallery))
    real = va.permutation_null(wins, image, strata, n=200)
    assert real["p"] < 0.01 and real["null_mean"] == pytest.approx(0.5, abs=0.02)
    # A decoder that only knows the stratum: all of its score survives inside the strata.
    block = torch.arange(600) // 10 % 60
    known = va.permutation_null(va.win_matrix(va.similarity(gallery[block], gallery)), block, block, n=50)
    assert known["null_mean"] == pytest.approx(known["score"])


def test_a_permutation_mean_above_chance_is_not_information_of_the_stratum():
    """Groups of five without any relation to the image: the permutation mean exceeds 50% because one label in five stays."""
    g = gen(4)
    gallery, image = torch.randn(300, 64, generator=g), torch.randint(300, (2000,), generator=g)
    pred, strata = 0.12 * gallery[image] * 8**0.5 + torch.randn(2000, 64, generator=g), torch.arange(2000) % 400
    sim = va.similarity(pred, gallery)
    null = va.permutation_null(va.win_matrix(sim), image, strata, n=100)
    assert null["unchanged_labels"] == pytest.approx(0.2, abs=0.02) and null["null_mean"] > 0.53
    assert null["null_mean"] == pytest.approx(0.5 + null["unchanged_labels"] * (null["score"] - 0.5), abs=0.01)
    assert float(va.within_strata(sim, image, strata).nanmean()) == pytest.approx(null["score"], abs=0.02)
    known = va.similarity(torch.randn(400, 64, generator=g)[strata], gallery)  # knows the stratum, not the image
    assert float(va.within_strata(known, image, strata).nanmean()) == pytest.approx(0.5, abs=0.02)


def test_donors_never_show_the_same_image_and_stay_in_their_group():
    image, group = torch.arange(300) % 7, torch.arange(300) % 3
    d = va.donors(image, group, gen())
    assert (image[d] != image).all() and torch.equal(group[d], group)


def test_windows_with_two_images_are_found():
    onset, image = np.array([0, 200, 400, 1000, 1202]), np.array([5, 6, 7, 8, 9])  # ms; 600 ms after one onset is 400 ms after the next
    start = np.concatenate([np.round((onset + a) / 5).astype(int) for a in (400, 600)])
    assert va.conflicting(start, np.tile(image, 2)).tolist() == [False, True, True, False, True, True, True, False, True, False]
    assert not va.conflicting(start, np.zeros(10, int)).any()


def test_lag_response_separates_a_negative_lobe_from_correlated_neighbours():
    g = gen(2)
    y = torch.nn.functional.normalize(torch.randn(3000, 64, generator=g), dim=1)
    after = torch.nn.functional.normalize(torch.randn(3000, 64, generator=g) - 0.5 * 8 * y, dim=1)  # the next image is unlike the shown one
    noise = 0.05 * torch.randn(3000, 64, generator=g)
    cluster = torch.arange(3000) // 3
    only_next = va.lag_response(after + noise, {0: y, 1: after}, cluster)
    assert abs(only_next["0"]["weight"]) < 0.02 and only_next["1"]["weight"] > 0.5
    both = va.lag_response(after - 0.3 * y + noise, {0: y, 1: after}, cluster)
    assert both["0"]["high"] < -0.1


def test_hard_distractors_expose_a_decoder_of_coarse_attributes():
    g = gen(3)
    group = torch.arange(200) // 10
    centers = torch.randn(20, 64, generator=g)
    gallery = centers[group] + 0.7 * torch.randn(200, 64, generator=g)
    image = torch.arange(200).repeat(10)
    coarse = centers[group][image] + 6 * torch.randn(2000, 64, generator=g)
    rivals = (group[:, None] == group) & ~torch.eye(200, dtype=torch.bool)
    sim = va.similarity(coarse, gallery)
    total = float(per_image(va.win_matrix(sim).gather(1, image[:, None])[:, 0], image, 200).mean())
    twin, _ = va.simulated_decoder(coarse, gallery, image, va.donors(image, torch.zeros(2000, dtype=torch.long), g), total)
    ideal = va.similarity(twin, gallery)
    assert float(per_image(va.win_matrix(ideal).gather(1, image[:, None])[:, 0], image, 200).mean()) == pytest.approx(total, abs=0.005)
    assert float(va.against(sim, image, rivals[image]).mean()) == pytest.approx(0.5, abs=0.03)
    assert float(va.against(ideal, image, rivals[image]).mean()) > 0.55
    near = va.nearest(gallery, 5)
    assert (near.sum(1) == 5).all() and not near.diagonal().any()


def test_phase_randomization_keeps_spectra_and_channel_correlations():
    x = torch.randn(4, 5, 100, generator=gen())
    y = va.phase_randomized(x, gen(1))
    assert torch.allclose(torch.fft.rfft(x).abs()[..., 1:-1], torch.fft.rfft(y).abs()[..., 1:-1], atol=1e-3)
    inner = lambda v: (f := torch.fft.rfft(v)[..., 1:-1]) @ f.mH  # noqa: E731
    assert torch.allclose(inner(x), inner(y), atol=1e-2) and not torch.allclose(x, y, atol=0.1)


def test_decoder_features():
    x = torch.randn(300, 4, 20, generator=gen())
    pca = va.ElectrodePCA([x[:200], x[200:]], 20)
    assert torch.allclose(pca(x).view(300, 4, 20).norm(dim=2), (x - x.mean(0)).norm(dim=2), atol=1e-3)
    who = torch.arange(300) % 2
    z = pca(x) + who[:, None] * 5
    s = va.standardizer(z, who)(z, who)
    assert torch.allclose(s[who == 1].mean(0), torch.zeros(80), atol=1e-4) and torch.allclose(s.std(0), torch.ones(80), atol=0.02)
    assert va.linear_cka(x, x) == pytest.approx(1) and va.centered_cosine(x, x) == pytest.approx(1)
    assert np.isfinite(va.interval(torch.tensor([0.1, float("nan"), 0.3]))["low"])
