import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import mindseye.stage8_6_scoring as sc
from mindseye.stage7_05_dit import build_partial_refinement_t_grid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_stage8_6 as s86  # noqa: E402

G, S = 1.19413, 17.1917


# -- renderer ---------------------------------------------------------------


def test_the_grid_holds_140_settings_and_all_references():
    grid = sc.settings(G, S)
    assert len(grid) == len(set(grid)) == 140 and set(sc.references(G, S).values()) <= set(grid)


def test_every_strength_takes_four_steps_and_the_legacy_one_is_exact():
    torch.testing.assert_close(sc.time_grid(0.2), build_partial_refinement_t_grid(0.2, num_full_steps=20, device="cpu"), atol=1e-7, rtol=1e-6)
    for t in sc.STRENGTHS[1:]:
        g = sc.time_grid(t)
        assert len(g) == 5 and g[-1] == 0 and (g.diff() < 0).all()
    with pytest.raises(ValueError):
        sc.time_grid(0.0)


def table(**rows):
    names = ("off-center ConvNeXt", "aligned ConvNeXt", "off-center layout")
    made = {"r0": sc.Setting(G, S, 0.2), "a": sc.Setting(1.0, 4.0, 0.2), "b": sc.Setting(1.0, 1.0, 0.2), "c": sc.Setting(1.0, 12.0, 0.0)}
    return {made[k]: dict(zip(names, v)) for k, v in rows.items()}, made


def test_ranking_uses_guards_and_breaks_near_ties_by_cost():
    scores, m = table(r0=(0.53, 0.56, 0.0), a=(0.560, 0.56, 0.0), b=(0.559, 0.56, 0.0), c=(0.60, 0.54, 0.0))
    assert sc.ranked(scores, m["r0"]) == [m["b"], m["a"], m["r0"]]  # c loses two points at 510 ms
    scores, m = table(r0=(0.53, 0.56, 0.0), a=(0.560, 0.56, 0.0), c=(0.559, 0.56, 0.0))
    assert sc.ranked(scores, m["r0"])[0] == m["c"]  # no DiT


def test_the_parent_stays_without_a_full_point():
    scores, m = table(r0=(0.53, 0.56, 0.0), a=(0.539, 0.56, 0.0))
    assert sc.selected(scores, m["r0"]) == m["r0"]
    scores, m = table(r0=(0.53, 0.56, 0.0), a=(0.545, 0.56, 0.0))
    assert sc.selected(scores, m["r0"]) == m["a"]
    scores, m = table(r0=(0.53, 0.56, 0.0), a=(0.545, 0.56, -0.02))
    assert sc.selected(scores, m["r0"]) == m["r0"]


# -- data sets --------------------------------------------------------------


def rows():
    rng = np.random.default_rng(0)
    image, subject = rng.integers(0, 60, 400), rng.integers(0, 2, 400)
    return {"image": image, "subject": subject}


def test_nested_sets_contain_each_other_with_one_row_per_image():
    r = rows()
    d = s86.data_sets(r)
    ids = {k: set(r["image"][v].tolist()) for k, v in d.items()}
    assert ids["D25"] < ids["D50"] < ids["D100"] == ids["D100-all"] and set(d["D25"]) < set(d["D50"]) < set(d["D100"])
    for k in ("D25", "D50", "D100", "Drep-1", "Dsub-0", "Dsub-1", "Dsub-pooled"):
        assert len(d[k]) == len(ids[k])
    assert 0.2 < len(ids["D25"]) / len(ids["D100"]) < 0.3


def test_repetitions_are_of_one_subject_and_the_same_images():
    r = rows()
    d = s86.data_sets(r)
    assert set(r["image"][d["Drep-1"]]) == set(r["image"][d["Drep-all"]])
    for i in np.unique(r["image"][d["Drep-all"]]):
        at = d["Drep-all"][r["image"][d["Drep-all"]] == i]
        assert len(at) > 1 and len(np.unique(r["subject"][at])) == 1


def test_subject_sets_match_in_images_and_rows():
    r = rows()
    d = s86.data_sets(r)
    a, b, both = (d[f"Dsub-{k}"] for k in ("0", "1", "pooled"))
    assert set(r["image"][a]) == set(r["image"][b]) == set(r["image"][both]) and len(a) == len(b) == len(both)
    assert abs(int((r["subject"][both] == 0).sum()) - len(both) / 2) <= 1
