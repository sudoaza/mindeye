import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import mindseye.stage8_7_repeats as rp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import stage8_7_preplan as s87  # noqa: E402
from mindseye.stage8_6_training import GroupSchedule  # noqa: E402


def test_subsets_never_mix_images_or_the_two_kinds():
    rng = np.random.default_rng(0)
    image, subject = rng.integers(0, 12, 200), rng.integers(0, 5, 200)
    for kind in rp.KINDS:
        for k in (2, 3):
            v = rp.subsets(image, subject, k, kind, limit=6)
            assert len(v) and len({tuple(sorted(r)) for r in v.tolist()}) == len(v)
            assert all(len(set(r)) == k and len(set(image[r])) == 1 and len(set(subject[r])) == (1 if kind == "within" else k) for r in v)
            groups = np.unique(np.stack([image[v[:, 0]], subject[v[:, 0]]]) if kind == "within" else image[v[:, 0]][None], axis=1, return_counts=True)[1]
            assert groups.max() <= 6
    with pytest.raises(ValueError):
        rp.subsets(image, subject, 2, "mixed")


def test_noise_correlation_ignores_what_the_image_causes():
    n, d, rho, covered = 400, 200, 0.7, 0
    for seed in range(8):
        rng = np.random.default_rng(seed)
        signal, e = rng.normal(size=(n, 1, d)), rng.normal(size=(2, n, 2, d))
        a, b = signal + e[0], signal + rho * e[0] + np.sqrt(1 - rho**2) * e[1]  # two windows of two presentations
        pairs = {"ab": (a, b), "aa": (a, a), "bb": (b, b)}
        same, repeat = ({k: (x[:, 0] * y[:, j]).sum(1) for k, (x, y) in pairs.items()} for j in (0, 1))
        r = rp.noise_correlation(same, repeat)
        assert abs(r["mean"] - rho) < 0.03
        covered += r["low"] < rho < r["high"]
    assert covered >= 5  # a 95% interval may miss now and then


def test_independent_windows_between_one_and_all():
    assert rp.independent_windows(np.eye(3)) == pytest.approx(3) and rp.independent_windows(np.ones((3, 3))) == pytest.approx(1)


def test_rules():
    d = lambda low: {"low": low}  # noqa: E731
    assert rp.query_choice({"pairwise @ off-center": d(-0.001), "4x4 @ off-center": d(-0.001)}) == 1
    assert rp.query_choice({"pairwise @ off-center": d(-0.001), "4x4 @ off-center": d(0.001)}) == 8
    assert rp.longer_choice(0.2, {"pairwise @ aligned": d(-0.005)}) and not rp.longer_choice(0.05, {"pairwise @ aligned": d(0.0)}) and not rp.longer_choice(0.2, {"pairwise @ aligned": d(-0.02)})

    assert rp.accumulation_allowed({"mean": 0.56}, d(0.501)) and not rp.accumulation_allowed({"mean": 0.56}, d(0.499)) and not rp.accumulation_allowed({"mean": 0.54}, d(0.51))


def test_forms_are_complementary_and_balanced():
    ids = [(i % 2, i) for i in range(64)]
    a, b = rp.forms(ids, [i[0] for i in ids], ("R0", "neural"), 3)
    assert [t["identity"] for t in a] == [t["identity"] for t in b] and {t["identity"] for t in a} == set(ids)
    assert all({x["model"], y["model"]} == {"R0", "neural"} and x["answer"] == y["answer"] for x, y in zip(a, b))
    for s in (0, 1):
        assert sum(t["model"] == "R0" for t in a if t["identity"][0] == s) == 16
    assert sum(t["answer"] == "a" for t in a) == 32


def test_answers_are_paired_by_image_and_nobody_fills_in_both_forms():
    ids = [(0, i) for i in range(20)]
    key = {str(f): {f"{j:02d}": t for j, t in enumerate(v)} for f, v in enumerate(rp.forms(ids, [0] * 20, ("R0", "neural"), 0), 1)}
    flip = {"a": "b", "b": "a"}
    row = lambda who, f, k, t: {"evaluator": who, "form": f, "trial": k, "choice": t["answer"] if t["model"] == "neural" else flip[t["answer"]], "confidence": "3"}  # noqa: E731
    answers = [row(f"p{f}", f, k, t) for f, v in key.items() for k, t in v.items()]
    r = rp.score_forms(key, answers, ("R0", "neural"))
    assert r["models"]["neural"]["accuracy"] == 1 and r["models"]["R0"]["accuracy"] == 0 and r["neural - R0"]["mean"] == 1 and r["neural - R0"]["images"] == 20
    with pytest.raises(ValueError):
        rp.score_forms(key, [a | {"evaluator": "one"} for a in answers], ("R0", "neural"))


def test_reopened_groups_warm_up_again_and_untrained_ones_stay_closed():
    p = {k: [torch.nn.Parameter(torch.ones(2, 2))] for k in ("ridge", "lora", "semantics")}
    s = GroupSchedule(p)
    s.unlock(["ridge", "lora"], 100)
    s.state["ridge"] |= {"frozen": True, "halvings": 2, "steps": 50}
    s87._reopen({"schedule": s})
    assert not s.state["semantics"]["unlocked"] and not s.on("ridge")
    s.unlock(["ridge", "lora"], 100)
    assert s.on("ridge") and s.state["ridge"]["halvings"] == 0 and 0 < s.rate("ridge") < 1e-5


def test_a_constant_query_acts_on_the_direct_projection_too():
    from test_stage8_6 import parts, tokens

    from mindseye.stage8_6_model import Student

    m, t = Student(*parts(), 4, (1.0, 0.1), 5, 4).eval(), tokens()
    h = m.pooled(t)
    full, same = m(t)["global"], m(t, constant=(1, h[:, 1].mean(0)))["global"]
    torch.testing.assert_close(full, same)  # the untrained residual is zero
    assert not torch.allclose(full, m(t, constant=(0, h[:, 0].mean(0)))["global"])
    torch.testing.assert_close(full, m(t, without=0)["global"])  # the old ablation leaves the main path as it is


def test_a_spatial_term_without_weight_is_not_computed():
    from mindseye.stage8_6_model import student_losses

    x = torch.randn(4, 768)
    space = {"mean": torch.zeros(768), "scale": torch.ones(768)}
    assert set(student_losses({"global": x}, {"global": x}, space, {"global": 1.0})) == {"global"}
