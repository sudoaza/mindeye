from dataclasses import replace

import pytest
import torch

from mindseye.datasets.recordings import RecordingManifest
from mindseye.models.ubm_context import encode_processed_average
from scripts.probe_things_context import matched_cohort, token_features
from scripts.probe_things_repetitions import budget_features, nested_quality_cohort
from test_recordings import trial


def test_nested_one_four_cohort_drops_complete_images_on_one_bad_window():
    rows = [trial(200 + 100 * i, image=image, rep=str(i), split=split, run=str(i + 1))
            for image, split in (("train-a", "train"), ("train-c", "train"), ("val-b", "val"))
            for i in range(4)]
    # Each image must have a distinct recording identity to model across-run repeats.
    rows = [replace(t, run_id=f"{t.image_id}-{t.run_id}",
                    recording_path=f"{t.image_id}-{t.run_id}.fif") for t in rows]
    selected, counts = matched_cohort(RecordingManifest(rows), 2, 1, 4)
    assert counts == {"train": 8, "val": 4}
    keys = sorted(k for k, (window, _) in selected.items() if window.trial.image_id == "train-a")
    groups = nested_quality_cohort(selected, {keys[0]: "Saturated EEG channel"})
    assert len(groups) == 2 and ("train", "train-a") not in groups
    assert all(len(value) == 4 for value in groups.values())
    with pytest.raises(ValueError, match="empty matched partition"):
        nested_quality_cohort(selected, {keys[0]: "Saturated EEG channel",
                                         next(k for k in selected if selected[k][0].trial.split == "val"):
                                         "Saturated EEG channel"})


def test_native_processed_pre_encoder_average_keeps_geometry_and_time_order():
    class Toy:
        width, patch_size = 2, 100

        def encoder(self, *, x, channel_positions):
            assert x.shape == (1, 2, 200) and channel_positions.shape == (1, 2, 3)
            return x.reshape(1, 2, 2, 100).mean(-1).unsqueeze(-1).expand(-1, -1, -1, 2).reshape(1, 4, 2)

    pos = torch.tensor([[.01, .02, .03], [.04, .05, .06]])
    ramp = torch.linspace(-1, 1, 200)[None].expand(2, -1)
    first = torch.ones(2, 200) + ramp
    second = torch.full((2, 200), 3.) + ramp
    result = encode_processed_average(Toy(), ((first, pos), (second, pos.clone())))
    assert result.shape == (2, 2, 2)
    expected = (first + second).div(2).reshape(2, 2, 100).mean(-1)
    torch.testing.assert_close(result, expected[..., None].expand_as(result))
    with pytest.raises(ValueError, match="geometry"):
        encode_processed_average(Toy(), ((first, pos), (second, pos + .01)))


def test_budget_features_use_the_same_nested_repetitions_for_post_and_pre():
    class Toy:
        width, patch_size = 2, 100

        def encoder(self, *, x, channel_positions):
            return torch.ones((1, x.shape[1] * (x.shape[-1] // 100), 2)) * x.mean()

    keys = tuple(f"s{i}" for i in range(4))
    group = ("train", "image-a")
    pos = torch.ones(2, 3)
    native = {name: {key: (torch.ones(2, length) * i +
                           torch.linspace(-1, 1, length)[None], pos) for i, key in enumerate(keys)}
              for name, length in (("onset", 200), ("context", 300))}
    reps = {f"{name}_{mode}": {} for name, modes in
            (("onset", ("target",)), ("context", ("target", "all")))
            for mode in modes}
    for name, index in (("onset", 0), ("context", 1)):
        for key in keys:
            tokens = encode_processed_average(Toy(), [native[name][key]])
            features = token_features(tokens[None], (index,))
            for mode in ("target", "all", "ordered"):
                if f"{name}_{mode}" in reps:
                    reps[f"{name}_{mode}"][key] = features[mode][0]
    banks = budget_features({group: keys}, reps, native, Toy())
    torch.testing.assert_close(banks["post_1_onset_target"][group], reps["onset_target"][keys[0]])
    torch.testing.assert_close(banks["post_4_onset_target"][group], torch.tensor([1.5, 1.5]))
    torch.testing.assert_close(banks["pre_4_onset_target"][group], torch.tensor([1.5, 1.5]))
    assert banks["pre_4_context_all"][group].shape == (2,)
    assert not any("ordered" in mode for mode in banks)
