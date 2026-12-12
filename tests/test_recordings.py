from dataclasses import replace
from pathlib import Path

import pytest
import torch

from mindseye.datasets.recordings import Presentation, RecordingManifest, WindowSpec, repetition_subsets
from mindseye.models.ubm_context import average_repetitions, encode_windows, native_recording
from scripts.prepare_atm_dev import epoch as atm_epoch, row_identity
from scripts.smoke_things_context import matched_windows


def trial(onset, *, image=None, rep="1", split="train", run="1", duration=.1):
    return Presentation(
        dataset="openbci-fixture", subject_id="01", session_id="s1", run_id=run,
        sequence_id="a", recording_path=f"source-{run}.fif", sfreq=100,
        channels=("O1", "O2"), positions_m=((-.03, -.07, .02), (.03, -.07, .02)),
        position_frame="head", n_samples=1000, onset_sample=onset, duration_s=duration,
        image_id=image or str(onset), image_path=f"{image or onset}.jpg", repetition_id=rep,
        official_split="train", split=split, provenance={"preprocessing": "synthetic"})


def test_manifest_roundtrip_and_fail_closed(tmp_path):
    a, b = trial(100), trial(200, split="val")
    man = RecordingManifest((b, a))
    path = tmp_path / "manifest.jsonl"
    man.write(path)
    assert RecordingManifest.read(path).trials == man.trials
    for changed, msg in (
        (replace(b, image_id=a.image_id, repetition_id="2"), "image group"),
        (replace(b, recording_path=a.recording_path, run_id="2"), "multiple recording"),
        (replace(b, onset_sample=a.onset_sample), "duplicate stimulus"),
        (replace(b, sfreq=99), "inconsistent recording"),
    ):
        with pytest.raises(ValueError, match=msg):
            RecordingManifest((a, changed))
    with pytest.raises(ValueError, match="official"):
        replace(b, official_split="test")
    with pytest.raises(ValueError, match="montage"):
        replace(a, positions_m=((0., 0., 0.), (.03, -.07, .02)))


def test_manifest_resolves_each_recording_once(monkeypatch):
    original = Path.resolve
    calls = []

    def resolve(path, *args, **kwargs):
        calls.append(str(path))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve)
    RecordingManifest(tuple(trial(100 + 20 * i) for i in range(20)))
    assert calls.count("source-1.fif") == 1


def test_atm_epoch_uses_prestimulus_baseline_and_onset_aligned_samples():
    import mne
    import numpy as np

    data = np.full((63, 2000), 3e-6)
    data[:, 700:1500] += 2e-6
    raw = mne.io.RawArray(data, mne.create_info([f"EEG{i}" for i in range(63)], 1000, "eeg"))
    w = next(RecordingManifest((replace(
        trial(700), channels=tuple(raw.ch_names),
        positions_m=tuple((.02 + i * .0001, .03, .04) for i in range(63)),
        sfreq=1000, n_samples=2000, duration_s=.1,
        onset_sample=700),)).windows(WindowSpec(-.2, 1.)))
    result = atm_epoch(raw, w)
    assert result.shape == (63, 250)
    assert np.isfinite(result).all()
    assert np.all(result[:, 10:100].mean(axis=1) > 0)


def test_atm_export_identifies_each_stimulus_not_first_stimulus_in_run():
    rows = (trial(100, image="stim-train00001"),
            trial(400, image="stim-train00002", split="val"))
    windows = RecordingManifest(rows).windows(WindowSpec(0., .1))
    assert [(split, row["feature_index"]) for split, row in map(row_identity, windows)] == [
        ("train", 0), ("val", 1)]


def test_window_spec_allows_post_onset_native_patches():
    late = WindowSpec(.2, .7)
    assert (late.start_s, late.stop_s) == (.2, .7)
    with pytest.raises(ValueError, match="start < stop"):
        WindowSpec(.7, .2)
    with pytest.raises(ValueError, match="start < stop"):
        WindowSpec(0., 0.)


def test_context_smoke_matches_the_same_validation_stimulus():
    specs, windows = matched_windows(RecordingManifest((trial(200, split="val"),)))
    assert [(s.start_s, s.stop_s) for s in specs] == [(0., 1.), (-.5, 1.)]
    assert windows[0].trial.sample_id == windows[1].trial.sample_id
    assert windows[0].onset_offset_s == 0. and windows[1].onset_offset_s == .5


def test_rsvp_actual_intervals_and_boundary_audit():
    rows = (trial(5), trial(30), trial(55, duration=.2), trial(80), trial(112, split="val"), trial(180, split="val"))
    man = RecordingManifest(rows)
    windows = list(man.windows(WindowSpec(-.1, .25)))
    assert [w.rejection for w in windows] == [
        "recording_boundary", None, None, "overlapping_opposing_windows",
        "overlapping_opposing_windows", None]
    assert [t.onset_sample for t in windows[3].adjacent] == [55]
    assert [t.onset_sample for t in windows[2].adjacent] == []  # onset at right edge excluded
    assert windows[2].onset_offset_s == .1
    extended = list(man.windows(WindowSpec(-.1, .5)))
    assert extended[3].rejection == "opposing_stimulus"


def test_repetitions_are_nested_and_use_matched_images():
    rows = [trial(100 * i + 80, image="x", rep=str(i)) for i in range(4)]
    rows.append(trial(700, image="y"))
    windows = tuple(RecordingManifest(rows).windows(WindowSpec(0., .5)))
    selected, available = repetition_subsets(windows, (1, 4), 13)
    again, _ = repetition_subsets(reversed(windows), (4, 1), 13)
    assert selected == again and sorted(available.values()) == [1, 4]
    key, = selected[1]
    assert selected[1][key] == selected[4][key][:1]
    assert list(selected[1]) == list(selected[4])


def test_validation_priority_purges_intersecting_train_intervals():
    rows = [trial(i, split="val" if i == 100 else "train") for i in range(20, 241, 20)]
    windows = list(RecordingManifest(rows).windows(WindowSpec(-.2, .5), protect_validation=True))
    val, = [w for w in windows if w.trial.split == "val" and not w.rejection]
    assert val.adjacent and all(a.split == "train" for a in val.adjacent)
    train = [w for w in windows if w.trial.split == "train" and not w.rejection]
    assert train and all(w.stop_sample <= val.start_sample or w.start_sample >= val.stop_sample for w in train)
    assert all(all(s.split != "val" for s in w.adjacent) for w in train)


def test_frozen_context_keeps_time_order_and_maps_target_offset():
    class Toy:
        frequency, patch_size, width = 200, 100, 3
        last_input = {"channels": ["O1", "O2"]}

        def encode(self, path, starts, duration):
            assert path == "source-1.fif" and starts == [.5, 3.5] and duration == 2.5
            return torch.arange(60).reshape(2, 10, 3), None

    rows = [trial(100), trial(400)]
    windows = tuple(RecordingManifest(rows).windows(WindowSpec(-.5, 2.)))
    tokens, target = encode_windows(Toy(), windows)
    assert tokens.shape == (2, 2, 5, 3) and target == (1,)
    torch.testing.assert_close(tokens[0, 1, 1], torch.tensor([18, 19, 20]))
    torch.testing.assert_close(average_repetitions(tokens), tokens.float().mean(0))
    with pytest.raises(ValueError, match="target response"):
        encode_windows(Toy(), windows, target_response=(4., 5.))


def test_bdf_native_staging_preserves_data_and_head_geometry(tmp_path, monkeypatch):
    import mne
    import numpy as np

    path = tmp_path / "source.bdf"
    path.write_bytes(b"fixture source bytes")
    t = replace(trial(100), recording_path=str(path))
    signal = np.random.default_rng(3).normal(size=(2, t.n_samples)) * 2e-6
    reads = []

    def read(path, **kwargs):
        reads.append(path)
        return mne.io.RawArray(signal, mne.create_info(list(t.channels), t.sfreq, "eeg"), verbose=False)

    monkeypatch.setattr(mne.io, "read_raw_bdf", read)
    fif = native_recording(t, tmp_path / "cache")
    assert native_recording(t, tmp_path / "cache") == fif
    assert reads == [path]
    with mne.io.read_raw_fif(fif, verbose=False) as raw:
        assert raw.ch_names == list(t.channels)
        np.testing.assert_array_equal(raw.get_data(), signal)
        np.testing.assert_allclose([ch["loc"][:3] for ch in raw.info["chs"]], t.positions_m)
