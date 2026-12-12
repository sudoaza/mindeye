from dataclasses import replace

import numpy as np
import pytest

from mindseye.datasets.recordings import RecordingManifest
from mindseye.stage4_eval import (
    feature_bank, holm_adjust, paired_retrieval_difference, retrieval_summary,
)
from scripts.benchmark_things_ubm import evaluation_rows, select_windows
from test_recordings import trial


def test_recording_disjoint_protocol_keeps_training_singletons_and_fails_closed():
    def row(onset, image, run, *, split="train", rep="1"):
        return replace(trial(onset, image=image, run=run, split=split, rep=rep),
                       dataset="things-eeg2", subject_id="sub-01", session_id="ses-04")

    rows = [row(100, "train-a", "train"), row(400, "train-b", "train"),
            row(700, "val-a", "train", split="val", rep="2"),
            row(100, "val-a", "task-train_run-05", split="val"),
            row(400, "val-b", "task-train_run-05", split="val")]
    manifest = RecordingManifest(rows)
    selected, partitions = select_windows(manifest, disjoint=True)
    assert not partitions["train"] & partitions["val"]
    train, val, repeats = evaluation_rows(selected, {}, disjoint=True)
    assert len(train) == 2 and list(val) == ["val-a", "val-b"] and repeats == 1
    mixed, partitions = select_windows(manifest, disjoint=False)
    assert len(mixed) == len(selected) + 1
    assert partitions["train"] & partitions["val"]
    with pytest.raises(ValueError, match="official-training"):
        select_windows(RecordingManifest([replace(rows[0], official_split="test", split="excluded"),
                                          *rows[1:]]), disjoint=True)


def test_alternate_holdout_is_validation_and_its_identities_leave_training():
    def row(onset, image, session, run, *, split="train", rep="1"):
        return replace(trial(onset, image=image, run=run, split=split, rep=rep),
                       dataset="things-eeg2", subject_id="sub-01", session_id=session,
                       recording_path=f"source-{session}-{run}.fif")

    holdout = ("things-eeg2", "sub-01", "ses-03", "task-train_run-05")
    rows = [row(100, "held-a", "ses-03", "task-train_run-05"),
            row(400, "held-b", "ses-03", "task-train_run-05"),
            row(100, "held-a", "ses-01", "task-train_run-01", rep="2"),  # identity must leave training
            row(400, "kept", "ses-01", "task-train_run-01"),
            row(700, "kept-2", "ses-01", "task-train_run-01"),
            row(100, "val-x", "ses-04", "task-train_run-05", split="val")]  # labelled val elsewhere
    selected, roles = select_windows(RecordingManifest(rows), disjoint=True, holdout=holdout)
    assert roles == {"train": {("things-eeg2", "sub-01", "ses-01", "task-train_run-01")},
                     "val": {holdout}}
    train, val, repeats = evaluation_rows(selected, {}, disjoint=True, holdout=holdout)
    assert sorted(val) == ["held-a", "held-b"] and repeats == 1
    assert sorted(selected[key][0].trial.image_id for key in train) == ["kept", "kept-2"]


def test_shared_protocol_trains_on_singletons_and_keeps_same_gallery_for_budgets():
    from types import SimpleNamespace

    rows = {}
    for split, images, count in (("train", ("a", "b"), 1), ("val", ("c", "d", "e"), 4)):
        for image in images:
            for i in range(count):
                rows[f"{image}{i}"] = (SimpleNamespace(
                    trial=SimpleNamespace(split=split, image_id=image)), None)
    train, val, repeats = evaluation_rows(rows, {"e2": "bad"}, disjoint=False)
    assert train == ["a0", "b0"] and repeats == 4
    assert val == {"c": ["c0", "c1", "c2", "c3"], "d": ["d0", "d1", "d2", "d3"]}


def test_sattolo_derangement_is_a_single_cycle_without_fixed_points():
    from benchmark_occipital_resolution import sattolo_derangement

    for n in (2, 7, 61):
        perm = sattolo_derangement(n).numpy()
        assert sorted(perm) == list(range(n))
        assert (perm != np.arange(n)).all()
        seen, i = 0, 0
        while True:
            i, seen = perm[i], seen + 1
            if i == 0:
                break
        assert seen == n


def test_pca_control_projects_onto_training_components_and_keeps_width():
    import torch

    from benchmark_occipital_resolution import pca_fit_transform

    g = torch.Generator().manual_seed(0)
    x_train = torch.randn(64, 50, generator=g)
    x_val = torch.randn(9, 50, generator=g)
    tr, va = pca_fit_transform(x_train, x_val, k=10)
    assert tr.shape == (64, 10) and va.shape == (9, 10)
    # Projected training variance is the top-10 share of the centred training variance.
    centred = x_train - x_train.mean(0)
    total = (centred ** 2).sum()
    assert float((tr ** 2).sum()) <= float(total) + 1e-3


def test_cache_reuses_exact_contract_and_rejects_corruption(tmp_path):
    ids = ["a", "b"]
    widths = {"feature": 2}
    values = {"feature": np.ones((1, 2), dtype=np.float32)}
    rejected = {"b": "quality"}
    banks, failures = feature_bank(tmp_path, {"source": "x"}, ids, widths, lambda: (values, rejected))
    np.testing.assert_array_equal(banks["feature"], values["feature"])
    assert failures == rejected
    path, = tmp_path.glob("*.safetensors")

    def must_not_run():
        pytest.fail("cache hit must not recompute")

    feature_bank(tmp_path, {"source": "x"}, ids, widths, must_not_run)
    feature_bank(tmp_path, {"source": "y"}, ids, widths, lambda: (values, rejected))
    assert len(list(tmp_path.glob("*.safetensors"))) == 2
    with path.open("r+b") as f:
        f.seek(-1, 2)
        f.write(b"\x00")
    with pytest.raises(ValueError, match="integrity"):
        feature_bank(tmp_path, {"source": "x"}, ids, widths, must_not_run)


def test_retrieval_ties_permutation_bootstrap_and_holm():
    scores, baseline = np.eye(8), np.zeros((8, 8))
    result = retrieval_summary(scores, baseline, permutations=1000)
    assert result["top1"] == result["pairwise_identification"] == 1
    assert result["deranged_top1_mean"] == 0
    assert result["paired_image_bootstrap_delta_95_ci"] == [.875, .875]
    assert result["permutation_p_top1"] <= .01
    tied = retrieval_summary(baseline, baseline, permutations=10)
    assert tied["top1"] == 1 / 8 and tied["median_rank"] == 4.5
    assert tied["pairwise_identification"] == .5 and tied["permutation_p_top1"] == 1
    assert holm_adjust({"a": .01, "b": .011, "c": .5}) == {"a": .03, "b": .03, "c": .5}


def test_paired_retrieval_difference_cluster_bootstrap():
    better = np.eye(6)
    tied = np.zeros((6, 6))
    result = paired_retrieval_difference(
        better, tied, ["a", "a", "b", "b", "c", "c"], bootstraps=100)
    assert result["top1"]["delta"] == 5 / 6
    assert result["top1"]["cluster_bootstrap_95_ci"] == [5 / 6, 5 / 6]
    assert result["pairwise"]["delta"] == .5
    assert result["matched_minus_mismatched"]["delta"] == 1.
    assert result["top10"]["a"] == 1. and result["top10"]["delta"] == 0.
