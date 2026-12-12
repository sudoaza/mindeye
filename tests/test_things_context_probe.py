from dataclasses import replace

import pytest
import torch

from mindseye.datasets.recordings import RecordingManifest
from mindseye.datasets.recordings import WindowSpec
import scripts.probe_things_context as probe
from scripts.probe_things_context import (
    extract_matched_batch, image_retrieval, matched_cohort, ridge_fit_predict, token_features,
)
from test_recordings import trial


def test_matched_cohort_uses_identical_samples_and_disjoint_images():
    rows = [
        trial(200 + i * 200, image=image, rep=str(i + 1), split=split,
              run=str(2 * group + i + 1))
        for group, (image, split) in enumerate((("train-a", "train"), ("val-b", "val")))
        for i in range(2)
    ]
    selected, counts = matched_cohort(RecordingManifest(rows), 1, 1, 2)
    assert counts == {"train": 2, "val": 2}
    assert len(selected) == 4
    assert all(a.trial.sample_id == b.trial.sample_id for a, b in selected.values())
    assert all(a.onset_offset_s == 0 and b.onset_offset_s == .5
               for a, b in selected.values())
    with pytest.raises(ValueError, match="not enough"):
        matched_cohort(RecordingManifest(rows), 2, 1, 2)
    with pytest.raises(ValueError, match="official"):
        matched_cohort(RecordingManifest([replace(rows[0], official_split="unassigned"),
                                          *rows[1:]]), 1, 1, 1)


def test_target_patch_and_context_pool_preserve_readout_width():
    x = torch.arange(2 * 3 * 3 * 4).reshape(2, 3, 3, 4)
    result = token_features(x, (1,))
    torch.testing.assert_close(result["target"], x[:, :, 1].float().mean(1))
    torch.testing.assert_close(result["all"], x.float().mean((1, 2)))
    assert result["target"].shape == (2, 4)
    torch.testing.assert_close(result["ordered"], x.float().flatten(1))


def test_ridge_fit_uses_only_training_statistics_and_retrieval_averages_repeats():
    train_x = torch.tensor([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
    train_y = torch.cat((train_x, torch.zeros(4, 1)), dim=1)
    val_x = torch.tensor([[1., 0.], [1., 0.], [0., 1.], [0., 1.]])
    pred = ridge_fit_predict(train_x, train_y, val_x, .01)
    shifted = ridge_fit_predict(train_x, train_y, val_x + 100, .01)
    assert pred.shape == (4, 3) and not torch.allclose(pred, shifted)
    assert image_retrieval(pred, ["a", "a", "b", "b"],
                           torch.tensor([[1., 0., 0.], [0., 1., 0.]]), ["a", "b"]) == (2, 2)
    with pytest.raises(ValueError, match="unmeasured"):
        image_retrieval(pred[:2], ["a", "a"],
                        torch.ones(2, 3), ["a", "b"])
    wide = torch.cat((train_x, train_x * 2, train_x * 3), dim=1)
    assert ridge_fit_predict(wide, train_y, wide, .01).shape == (4, 3)


def test_signal_quality_bisection_excludes_both_windows_atomically(monkeypatch):
    manifest = RecordingManifest((trial(200, image="good"), trial(400, image="bad")))
    windows = [{w.trial.sample_id: w for w in manifest.windows(spec)}
               for spec in (WindowSpec(0, 1), WindowSpec(-.5, 1))]
    selected = {key: (windows[0][key], windows[1][key]) for key in windows[0]}
    calls = []

    def encode(_encoder, batch, *, native_fif):
        rows = list(batch)
        calls.append((tuple(w.trial.image_id for w in rows), rows[0].onset_offset_s))
        if any(w.trial.image_id == "bad" for w in rows):
            raise ValueError("Saturated EEG channel (at least half the samples at clip limit)")
        index = 0 if rows[0].onset_offset_s == 0 else 1
        return torch.ones(len(rows), 2, index + 2, 4), (index,)

    monkeypatch.setattr(probe, "encode_windows", encode)
    representations = {f"{name}_{mode}": {} for name, modes in
                       (("onset", ("target",)), ("context", ("target", "all", "ordered")))
                       for mode in modes}
    rejected = {}
    extract_matched_batch(object(), selected, list(selected), "source.fif", representations, rejected)
    assert len(rejected) == 1
    assert len({key for field in representations.values() for key in field}) == 1
    assert all(set(field) == set(selected) - set(rejected) for field in representations.values())
    assert len(calls) >= 3
