import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import mindseye.stage8_6_scoring as sc
from mindseye.stage7_05_dit import build_partial_refinement_t_grid
from mindseye.stage8_6_data import FLAGS, appearance, auroc, concept_labels
from mindseye.stage8_6_model import Student, masked_bce
from mindseye.stage8_6_training import PEAKS, Audit, GroupSchedule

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


# -- multi-query model ------------------------------------------------------


def parts():
    from mindseye.stage5_ubm import AttentivePool
    from mindseye.stage8_readout import GlobalReadout
    from mindseye.stage8_spatial import CoarseHead

    class Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.pool, self.reg_proj = AttentivePool(768, 8), torch.nn.Linear(768, 768)

    torch.manual_seed(0)
    return GlobalReadout(Head()), CoarseHead(AttentivePool(768, 8), torch.nn.Linear(768, 15 * 768))


def tokens(n=6):
    x = torch.randn(n, 63, 768)
    x[0, 5:9] = 0  # missing electrodes
    return x


@pytest.mark.parametrize("q", (1, 4, 8))
def test_untrained_student_is_the_parent(q):
    c, s0 = parts()
    m, x = Student(c, s0, q, (1.0, 0.1), 5, 4).eval(), tokens()
    out = m(x, auxiliary=True)
    torch.testing.assert_close(out["global"], c(x), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out["grid"], s0.grid(x), atol=1e-5, rtol=1e-5)
    assert out["l06 grid"].shape == (6, 16, 768) and out["semantics"].shape == (6, 5) and out["appearance"].shape == (6, 4)


def test_groups_hold_every_trainable_parameter_once_and_never_the_a_pool():
    m = Student(*parts(), 4, (1.0, 0.1), 5, 4)
    mine = [id(p) for v in m.groups().values() for p in v]
    assert len(mine) == len(set(mine)) and set(mine) == {id(p) for n, p in m.named_parameters() if not n.startswith("a_pool")}
    assert not any(p.requires_grad for p in m.a_pool.parameters())


def test_gradients_reach_the_zero_layers_first_and_the_rest_after_one_step():
    m, x = Student(*parts(), 4, (1.0, 0.1), 5, 4).eval(), tokens()
    s = GroupSchedule(m.groups())
    s.unlock(["queries", "adapter"], 20)
    for step in range(2):
        out = m(x)
        (out["global"].square().mean() + out["grid"].square().mean()).backward()
        assert m.up_global.weight.grad.abs().sum() > 0 and m.attention.in_proj_weight.grad is None
        assert (m.down.weight.grad.abs().sum() > 0) == (m.others.grad.abs().sum() > 0) == (step == 1)
        s.step()


def test_unknown_labels_do_not_matter():
    logits = torch.randn(4, 3, requires_grad=True)
    y = torch.full((4, 3), float("nan"))
    masked_bce(logits, y, torch.ones(3)).backward()
    assert logits.grad.abs().sum() == 0
    y[0, 0] = 1.0
    assert masked_bce(logits, y, torch.ones(3)).item() == pytest.approx(float(torch.nn.functional.softplus(-logits[0, 0])))


# -- schedule ---------------------------------------------------------------


def schedule():
    s = GroupSchedule({"ridge": [torch.nn.Parameter(torch.ones(2, 2))], "ridge plain": [torch.nn.Parameter(torch.ones(2))], "lora": [torch.nn.Parameter(torch.ones(2, 2))]})
    s.unlock(["ridge"], 100)
    return s


def test_plateaus_halve_twice_then_freeze():
    s = schedule()
    events = [s.observe({"spatial": 0.1}).get("ridge") for _ in range(13)]
    assert [k for k, e in enumerate(events) if e == "halved"] == [4, 8] and events[12] == "frozen" and s.rate("ridge") == 0
    assert not s.groups["ridge plain"][0].requires_grad


def test_warmup_locked_groups_and_restart():
    s = schedule()
    assert s.rate("lora") == 0 and s.rate("ridge") == pytest.approx(PEAKS["ridge"] / 5)
    for _ in range(5):
        sum(p.sum() for v in s.groups.values() for p in v if p.requires_grad).backward()
        s.step()
    assert s.rate("ridge") == pytest.approx(PEAKS["ridge"]) and torch.equal(s.groups["lora"][0], torch.ones(2, 2))
    again = schedule()
    again.load_state_dict(s.state_dict())
    assert again.rate("ridge") == s.rate("ridge") and len(again.adam.state) == 2


def test_audit_halves_a_conflicting_loss_and_then_drops_it():
    p, audit, w = torch.nn.Parameter(torch.ones(3)), Audit(), {"semantics": 0.15}
    for k in range(9):
        audit(k, {"global": p.sum(), "semantics": -p.sum()}, [p], w)
    assert audit.cuts["semantics"] == 3 and w["semantics"] == 0


# -- labels -----------------------------------------------------------------


def test_unknown_concepts_stay_unknown():
    row = {k: 0 for k in FLAGS} | {"animal": 1, "food": "", "supercategory": ""}
    names, y = concept_labels(["x"], {"x": row})
    assert y[0, names.index("animal")] == 1 and y[0, names.index("food")].isnan() and y[0, names.index("clothing")].isnan() and y[0, names.index("tool")] == 0


def test_auroc_counts_ties_as_half():
    assert auroc(torch.tensor([1.0, 1.0, 1.0, 1.0]), torch.tensor([1.0, 0.0, 1.0, 0.0])) == 0.5
    assert auroc(torch.tensor([3.0, 2.0, 0.0, 9.0]), torch.tensor([1.0, 1.0, 0.0, float("nan")])) == 1.0


def test_appearance_of_simple_pictures():
    white, stripes = torch.ones(3, 64, 64), torch.zeros(3, 64, 64)
    stripes[:, :, ::2] = 1
    a = appearance(torch.stack([white, stripes]))
    assert a["lightness"][0] == pytest.approx(100, abs=0.1) and a["saturation"][0] < 0.1 and a["edge density"].tolist() == [0, 1]
    assert a["horizontal change"][1] > a["vertical change"][1] and all(torch.isfinite(v).all() for v in a.values())


# -- probes -----------------------------------------------------------------


@pytest.mark.parametrize("d", (20, 300))
def test_probe_equals_ridge_on_standardized_features(d):
    torch.manual_seed(0)
    x, y = torch.randn(100, d) * 3 + 1, torch.randn(100, 2)
    p = sc.Probe(x)
    z = (x - x.mean(0)) / x.std(0, correction=0)
    w, mean = p.fit(p.scores(x), y)[1.0]
    values = torch.linalg.eigvalsh(z @ z.T if d > 100 else z.T @ z)
    penalty = values[values > values[-1] * 1e-6].mean()
    k = z @ z.T
    expected = k @ torch.linalg.solve(k + penalty * torch.eye(100), y - y.mean(0)) + y.mean(0)
    torch.testing.assert_close(p.scores(x) @ w + mean, expected, atol=2e-3, rtol=2e-3)


def test_reserved_participants_are_refused():
    with pytest.raises(PermissionError):
        s86.join(None, ("sub-04", "sub-03"))
    assert not {"sub-01", "sub-02", "sub-03", "sub-10"} & set(s86.FURTHER)


# -- gates ------------------------------------------------------------------


def difference(mean, half, p=0.001):
    return {"mean": mean, "low": mean - half, "high": mean + half, "p": p}


def test_image_gate_needs_every_condition():
    d = {"off-center ConvNeXt": difference(0.015, 0.01), "aligned ConvNeXt": difference(0.0, 0.005), "off-center DINO top10": difference(0.0, 0.005), "off-center layout": difference(0.0, 0.005)}
    assert sc.image_gate(d, (0.01, 0.02), 1.0)["passed"]
    assert not sc.image_gate(d, (0.01, -0.001), 1.0)["passed"] and not sc.image_gate(d, (0.01, 0.02), 0.5)["passed"]
    assert not sc.image_gate(d | {"off-center ConvNeXt": difference(0.015, 0.02)}, (0.01, 0.02), 1.0)["passed"]


def test_neural_gate_corrects_for_two_tests():
    d = {"pairwise @ off-center": difference(0.03, 0.01, 0.03), "4x4 @ off-center": difference(0.0, 0.01, 0.5), "pairwise @ aligned": difference(0.0, 0.005), "4x4 @ aligned": difference(0.0, 0.01)}
    r = sc.neural_gate(d)
    assert r["p after Holm"] == {"global": 0.06, "spatial": 0.5} and not r["passed"]
    assert sc.neural_gate(d | {"pairwise @ off-center": difference(0.03, 0.01, 0.01)})["passed"]
    assert not sc.neural_gate(d | {"pairwise @ off-center": difference(0.03, 0.01, 0.01), "4x4 @ aligned": difference(-0.003, 0.0)})["passed"]
    assert sc.decision(False, True).startswith("R0") and sc.decision(True, False) == "R0"


# -- one block of the joint training ----------------------------------------


class Interrupted(Exception):
    pass


class SmallJoint(s86.Joint):
    """The real training loop on random tokens; validation is a plain function of the weights."""

    def __init__(self, path, stop_at=None):
        from types import SimpleNamespace

        rng = torch.Generator().manual_seed(1)
        n = 256
        self.dir, self.stop_at, self.calls, self.last_heads = path, stop_at, 0, {}
        self.fit = {"image": np.arange(n), "subject": np.arange(n) % 2}
        self.lab = SimpleNamespace(run=SimpleNamespace(dev=torch.device("cpu")), split_report={"digest": "x"})
        self.reference = dict.fromkeys(("global", "global aligned", "spatial", "spatial aligned"), 0.0)
        self.parts, self.x = parts(), torch.randn(n, 63, 768, generator=rng)
        self.goal = torch.randn(n, 768, generator=rng)
        self.space = {"mean": torch.zeros(768), "scale": torch.ones(768), "center": torch.zeros(256, 768), "energy": {k: 1.0 for k in (4, 8, 16)}, "positive_weight": torch.ones(5)}

    def start(self, queries, seed):
        torch.manual_seed(seed)
        m = Student(*self.parts, queries, (1.0, 0.1), 5, 4)
        return {"student": m, "ubm": None, "affine": None, "schedule": GroupSchedule(m.groups())}

    def batch(self, state, rows, age):
        y = self.goal[rows]
        return self.x[rows], {"global": y, "field": y[:, None].expand(-1, 256, -1) * torch.linspace(-1, 1, 256)[None, :, None], "teacher": torch.where((age == 2)[:, None], y, torch.nan)}

    def scores(self, state):
        assert not state["student"].training
        self.calls += 1
        if self.calls == self.stop_at:
            raise Interrupted
        v = float(state["student"].up_global.weight.detach().abs().sum())
        return {"global": 1e-3 * v, "global aligned": 0.0, "spatial": 0.0, "spatial aligned": 0.0, "semantics": 0.5, "appearance": 0.0, "l06": 0.0}, {}


def test_an_interrupted_block_ends_like_an_uninterrupted_one(tmp_path, monkeypatch):
    monkeypatch.setitem(s86.EPOCHS, 1, 3)
    weights, results = s86._loss_weights(()), []
    for name, stop in (("whole", None), ("cut", 3)):
        (tmp_path / name).mkdir()
        joint = SmallJoint(tmp_path / name, stop)
        state = joint.start(4, 33)
        torch.manual_seed(7 if stop else 8)  # what the caller did before has no influence
        if stop:
            with pytest.raises(Interrupted):
                joint.block("b", state, 1, 33, weights)
            joint = SmallJoint(tmp_path / name)
            state = joint.start(4, 33)
        joint.block("b", state, 1, 33, weights)
        results.append(state["student"].state_dict())
    for k, v in results[0].items():
        torch.testing.assert_close(v, results[1][k], atol=1e-6, rtol=1e-5, msg=k)


def test_held_out_rows_need_the_frozen_decision(tmp_path):
    with pytest.raises(FileNotFoundError):
        s86.held._manifest(None, tmp_path)


def test_blind_sheet_holds_no_answers(tmp_path):
    import json
    from types import SimpleNamespace

    n = 50
    bank = SimpleNamespace(glob=torch.randn(n, 768), rgb=torch.randint(0, 255, (n, 3, 256, 256), dtype=torch.uint8), at=lambda i: torch.as_tensor(i))
    order = [(0, 1, k) for k in range(12)]
    pictures = {a: {k: bank.rgb[k[2]] for k in order} for a in ("R0", "neural")}
    s86.held._sheets(SimpleNamespace(global_mean=torch.zeros(768)), tmp_path, order, 8, {k: 485 for k in order}, pictures, bank, {k: k[2] for k in order})
    key = json.loads((tmp_path / "blind_key.json").read_text())
    assert len(key) == 16 and {v["answer"] for v in key.values()} == {"a", "b"} and {tuple(v["presentation"]) for v in key.values()} == set(order[:8])
    assert (tmp_path / "blind_sheet.jpg").is_file() and (tmp_path / "review_grid.jpg").is_file()


def test_scoring_switches_every_dropout_off():
    state = {"student": torch.nn.Sequential(torch.nn.Dropout()), "ubm": torch.nn.Sequential(torch.nn.Dropout()), "affine": None}
    for on in (True, False):
        s86.Joint.mode(state, on)
        assert all(m.training == on for k in ("student", "ubm") for m in state[k].modules())


def test_a_block_that_stopped_early_is_not_trained_again(tmp_path, monkeypatch):
    monkeypatch.setitem(s86.EPOCHS, 1, 3)
    monkeypatch.setattr(GroupSchedule, "observe", lambda self, s: [self.freeze(k) for k in self.state] and {})
    histories = []
    for _ in range(2):
        joint = SmallJoint(tmp_path)
        histories.append([c["epoch"] for c in joint.block("b", joint.start(1, 33), 1, 33, s86._loss_weights(()))["checks"]])
    assert histories == [[0, 1], [0, 1]]
