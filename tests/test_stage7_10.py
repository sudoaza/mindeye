"""CPU tests for the Stage 7.10 annotations, spatial ridge probes and semantic scorer."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from mindseye.cache import digest
from mindseye.stage7_10_annotations import FLAGS, annotate_concept, read_annotation_csv
from mindseye.stage7_10_semantic import score_semantics
from mindseye.stage7_10_spatial import (
    average_by_group,
    build_ridge_system,
    cholesky_solve_inplace,
    dct15_to_spatial,
    pca_basis,
    select_ridge,
    solve_ridge,
    spatial_metrics,
    spatial_to_dct15,
    stimulus_weights,
)
from mindseye.stage7_9_geometry import extract_non_dc_15_dct_torch

ASSETS = Path(__file__).resolve().parents[1] / "docs/assets/stage7_10"
CPU = torch.device("cpu")


def test_dct_roundtrip_is_exact_and_matches_stage79_order():
    x = torch.randn(5, 16, 12)
    x = x - x.mean(1, keepdim=True)
    c = spatial_to_dct15(x)
    assert c.shape == (5, 15, 12)
    assert torch.allclose(dct15_to_spatial(c), x, atol=1e-5)
    assert torch.allclose(c, extract_non_dc_15_dct_torch(x), atol=1e-5)


def _toy(n=400, d=24, k=30, noise=0.5, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=g) * torch.linspace(0.5, 3, d) + 2
    y = x @ torch.randn(d, k, generator=g) + noise * torch.randn(n, k, generator=g) + 1
    return x, y


def test_ridge_matches_direct_weighted_solution_and_linear_folding():
    x, y = _toy()
    stim = np.repeat(np.arange(100), 4)
    stim[:3] = 99  # unequal repetition counts
    w = stimulus_weights(stim)
    assert np.allclose(np.bincount(stim, w)[np.bincount(stim) > 0], 1.0)
    s = build_ridge_system(lambda sl: x[sl], {"y": lambda sl: y[sl]}, w, device=CPU, chunk=64)
    probe = solve_ridge(s, "y", 0.1)
    wt = torch.as_tensor(w / w.sum())[:, None]
    xd, yd = x.double(), y.double()
    mu = (wt * xd).sum(0)
    sd = (wt * (xd - mu) ** 2).sum(0).sqrt()
    z = (xd - mu) / sd
    gram = z.T @ (wt * z)
    ref = torch.linalg.solve(gram + 0.1 * gram.diagonal().mean() * torch.eye(24), z.T @ (wt * (yd - (wt * yd).sum(0))))
    assert torch.allclose(probe.weight.double(), ref, atol=1e-4)
    lin_w, lin_b = probe.folded_linear()
    torch.testing.assert_close(x @ lin_w.T + lin_b, probe(x), rtol=1e-4, atol=1e-4)


def test_blocked_cholesky_matches_reference_and_rejects_indefinite():
    x = torch.randn(80, 50, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    a, b = x.T @ x + 0.1 * torch.eye(50), x[:50, :7].clone()
    for block in (7, 25, 64):
        assert torch.allclose(cholesky_solve_inplace(a.clone(), b.clone(), block), torch.linalg.solve(a, b), atol=1e-9)
    with pytest.raises(FloatingPointError):
        cholesky_solve_inplace(-a, b.clone(), 16)


def test_fp32_path_and_pca_selection_and_offset():
    x, y = _toy(n=600)
    w = np.ones(400)
    fns = (lambda sl: x[:400][sl], {"y": lambda sl: y[:400][sl]}, w)
    s64 = build_ridge_system(*fns, device=CPU)
    s32 = build_ridge_system(*fns, device=CPU, fp64_max_dim=1)
    assert torch.allclose(s64.gram.float(), s32.gram, atol=1e-4)
    val = (lambda sl: x[400:][sl], lambda sl: y[400:][sl], np.ones(200))
    full, info = select_ridge(s64, "y", *val)
    err = (full(x[400:]) - y[400:]).pow(2).mean()
    assert err < 0.35 and info["relative_alpha"] <= 0.1
    basis = pca_basis(s64, 24, oversample=0)
    assert torch.allclose(basis.T @ basis, torch.eye(24, dtype=basis.dtype), atol=1e-6)
    pca, _ = select_ridge(s64, "y", *val, basis=basis)
    assert torch.allclose(pca(x[400:]), full(x[400:]), atol=0.05)
    # With a perfect offset the residual stage should shrink to (almost) nothing.
    noise = torch.randn(600, 30, generator=torch.Generator().manual_seed(9))
    sr = build_ridge_system(lambda sl: x[:400][sl], {"r": lambda sl: noise[:400][sl]}, w, device=CPU)
    resid, ri = select_ridge(
        sr, "r", val[0], lambda sl: y[400:][sl] + noise[400:][sl], val[2], offset_fn=lambda sl: y[400:][sl]
    )
    assert ri["relative_alpha"] >= 10 and resid.weight.abs().max() < 0.05


def test_spatial_metrics_controls():
    g = torch.randn(60, 15, 32)
    mu = torch.zeros(15 * 32)
    s, ps = spatial_metrics(g, g, mu, device=CPU)
    assert s["cosine"] == pytest.approx(1, abs=1e-5) and s["r2"] == pytest.approx(1, abs=1e-5)
    assert s["two_way"] == 1 and s["top1"] == 1 and s["position_acc"] == 1 and s["rms_ratio"] == pytest.approx(1)
    assert ps["cosine"].shape == (60,)
    z, _ = spatial_metrics(torch.zeros_like(g), g, mu, device=CPU)
    assert z["r2"] == pytest.approx(0, abs=1e-5) and z["effective_rank"] == 0 and z["two_way"] == 0.5
    sh, _ = spatial_metrics(g[torch.arange(60).roll(1)], g, mu, device=CPU)
    assert abs(sh["cosine"]) < 0.05 and 0.4 < sh["two_way"] < 0.6
    # Effective rank agrees with the token-space definition used for the parent's 3.10.
    from mindseye.stage7_9_geometry import effective_rank_and_pr_from_matrix

    ref = np.mean([effective_rank_and_pr_from_matrix(t.numpy())[0] for t in dct15_to_spatial(g)])
    assert s["effective_rank"] == pytest.approx(ref, rel=1e-4)


def test_average_by_group():
    x = torch.tensor([[1.0], [3.0], [5.0]])
    assert average_by_group(x, np.array([0, 0, 1]), 2).tolist() == [[2.0], [5.0]]
    with pytest.raises(ValueError):
        average_by_group(x, np.array([0, 0, 2]), 3)


def _ann(cid, cat, animal):
    return {"concept_id": cid, "supercategory": cat, "animal": animal}


def test_semantic_scorer_signal_null_and_missing_labels():
    rng = np.random.default_rng(0)
    d, cats = 64, ["animal", "food", "tool"]
    protos = {c: rng.normal(size=d) for c in cats}
    ann = [_ann(f"{c}{i}", c, int(c == "animal")) for c in cats for i in range(10)]
    ann += [_ann("odd", "", None), _ann("lone", "vehicle", 0)]
    text = np.stack([protos.get(a["supercategory"], np.zeros(d)) + rng.normal(size=d) for a in ann])
    contrast = {"animal": (protos["animal"], protos["food"] + protos["tool"])}
    kw = dict(n_boot=100, n_perm=100)
    good = score_semantics((text + 0.2 * rng.normal(size=text.shape))[None], ann, text, protos, contrast, **kw)
    assert good["exact_concept"]["pairwise"] > 0.95 and good["within_category_concept"]["pairwise"] > 0.95
    sc = good["supercategory"]
    assert sc["pairwise_raw"]["value"] > 0.9 and sc["excluded_small_classes"] == ["vehicle"]
    assert abs(sc["pairwise_raw"]["shuffled_label_mean"] - 0.5) < 0.05
    auc = good["animal_auc"]
    assert auc["auc"] > 0.95 and auc["n_missing"] == 1 and auc["n_neg"] == 21
    bad = score_semantics(rng.normal(size=(6, len(ann), d)), ann, text, protos, contrast, **kw)
    assert abs(bad["exact_concept"]["pairwise"] - 0.5) < 0.12 and abs(bad["animal_auc"]["auc"] - 0.5) < 0.2


def test_frozen_annotations_match_freeze_record_and_fix_stage79_errors():
    freeze = json.loads((ASSETS / "annotation_freeze.json").read_text())
    rows = read_annotation_csv(
        ASSETS / "corrected_semantic_annotations.csv", freeze["corrected_semantic_annotations.csv"]
    )
    assert len(rows) == 128 and digest([r["stimulus_id"] for r in rows]) == freeze["cohort_ids_digest"]
    by = {r["concept_id"]: r for r in rows}
    for c in ("camel", "goat", "donkey", "pig", "meerkat", "monkey", "hippopotamus", "crayfish"):
        assert by[c]["animal"] == 1 and by[c]["supercategory"] == "animal"
    assert by["bagel"]["supercategory"] == "food" and by["jackhammer"]["animate"] is None
    assert all(r[f] in (0, 1, None) for r in rows for f in FLAGS)
    with pytest.raises(ValueError):
        read_annotation_csv(ASSETS / "corrected_semantic_annotations.csv", "0" * 64)


def test_uncategorised_concept_is_missing_not_negative():
    meta = {"Word": "thing", "Top-down Category (manual selection)": ""}
    rating = {"property_natural_mean": "4", "property_manmade_mean": "6", "property_lives_mean": "5"}
    row = annotate_concept("thing", meta, {"uniqueID": "thing", "animal": "0", "food": "0"}, rating)
    assert row["animal"] == row["food"] == row["animate"] == row["natural"] == "" and row["manufactured"] == 1
