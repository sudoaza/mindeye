from dataclasses import replace

import pytest

from mindseye.datasets.recordings import RecordingManifest, WindowSpec
from scripts.benchmark_temporal_alignment import CONDITIONS, select_temporal_windows
from test_recordings import trial


def _row(onset, image, run, *, split="train", rep="1", session="ses-04"):
    base = trial(min(onset, 200), image=image, run=run, split=split, rep=rep, duration=.1)
    return replace(
        base,
        dataset="things-eeg2", subject_id="sub-01", session_id=session,
        channels=("Fp1", "O1", "Oz", "O2", "PO7", "PO3", "POz", "PO4", "PO8", "Cz"),
        positions_m=tuple((i * .01, -.08, .05) for i in range(10)),
        n_samples=5000, sfreq=1000., onset_sample=onset,
    )


def test_temporal_conditions_are_native_half_second_offsets():
    assert [name for name, *_ in CONDITIONS] == ["early", "onset", "late", "context"]
    assert [(s.start_s, s.stop_s) for _, s, *_ in CONDITIONS] == [
        (-.2, .3), (0., .5), (.2, .7), (-.5, 1.),
    ]
    assert [round(s.stop_s - s.start_s, 5) for _, s, *_ in CONDITIONS] == [.5, .5, .5, 1.5]


def test_single_patch_windows_select_the_native_patch():
    for name, spec, response, patch in CONDITIONS:
        window = next(RecordingManifest((_row(1000, "a", "train"),)).windows(spec))
        assert window.rejection is None
        assert window.duration_s == pytest.approx(spec.stop_s - spec.start_s)
        assert window.target_patches(200., 100, response) == (patch,)


def test_select_temporal_windows_intersects_all_offsets_and_is_recording_disjoint():
    # Sparse onsets so every locked window is eligible; hold out run-05 identities.
    rows = [
        _row(1000, "train-a", "task-train_run-01", session="ses-01"),
        _row(3000, "train-b", "task-train_run-01", session="ses-01"),
        _row(1000, "val-a", "task-train_run-05", split="val"),
        _row(3000, "val-b", "task-train_run-05", split="val"),
        # Same val identity outside the held-out recording must be excluded from train.
        _row(1000, "val-a", "task-train_run-04", split="val", rep="2"),
    ]
    selected, partitions = select_temporal_windows(RecordingManifest(rows))
    assert set(selected) == {
        rows[0].sample_id, rows[1].sample_id, rows[2].sample_id, rows[3].sample_id,
    }
    assert rows[4].sample_id not in selected
    assert not partitions["train"] & partitions["val"]
    assert all(len(windows) == 4 for windows in selected.values())
    with pytest.raises(ValueError, match="official-training"):
        select_temporal_windows(RecordingManifest([
            replace(rows[0], official_split="test", split="excluded"), *rows[1:]]))
