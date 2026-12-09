import json

import mne
import numpy as np
import pandas as pd
import pytest

from mindseye.datasets.trials import build_manifest


pytestmark = pytest.mark.filterwarnings("ignore:This filename.*:RuntimeWarning")


def recording(root, run=1, images=("a", "b", "c"), *, montage=True, first=100):
    session, local = f"ImageNet{(run-1)//8+1:02d}", (run-1) % 8 + 1
    base = f"sub-01_ses-{session}_task-ImageNet_run-{local:02d}"
    path = root / "derivatives/preprocessed/raw" / (base + "_eeg_clean.fif")
    path.parent.mkdir(parents=True, exist_ok=True)
    info = mne.create_info(["Fz", "Cz", "HEO"], 100., ["eeg", "eeg", "eog"])
    raw = mne.io.RawArray(np.zeros((3, 200)), info, first_samp=first, verbose=False)
    if montage:
        raw.set_montage("standard_1020")
    times = np.array([.25, .75, 1.5])
    raw.set_annotations(mne.Annotations(times, [0.] * 3, ["stim_on"] * 3))
    raw.save(path, overwrite=True, verbose=False)
    csv = root / "derivatives/detailed_events/sub-01_events.csv"
    csv.parent.mkdir(parents=True, exist_ok=True)
    meta = pd.DataFrame(dict(session=session, subject=1, run=local, event_name="stim_on",
                             task="ImageNet", image_id=images, onset=times + first/100))
    cumulative = pd.concat([pd.read_csv(csv), meta]) if csv.exists() else meta
    cumulative.to_csv(csv, index=False)
    for image in images:
        stim = root / "stimuli/ImageNet" / (image + ".JPEG")
        stim.parent.mkdir(parents=True, exist_ok=True)
        stim.touch()
    return raw, csv, meta


def test_clock_geometry_overlap_boundary(tmp_path):
    recording(tmp_path)
    d, a = build_manifest(tmp_path, ["sub-01"], [1], 1., 0.)
    assert d.onset_sample.tolist() == [25, 75, 150]
    assert d.acquisition_sample.tolist() == [125, 175, 250]
    assert d.onset_s.tolist() == [.25, .75, 1.5]
    assert d.other_stimuli_count.tolist() == [1, 1, 0]
    assert d.valid.tolist() == [True, True, False]
    assert d.iloc[-1].usable_duration_s == .5
    assert d.iloc[-1].rejection_reason == "window_outside_recording"
    assert a["excluded_counts"] == {"window_outside_recording": 1}
    assert a["runs"][0]["excluded_non_eeg"] == ["HEO"]
    geometry = a["montages"][d.iloc[0].montage_id]
    assert geometry["channel_names"] == ["Fz", "Cz"]
    assert np.asarray(geometry["positions_m"]).shape == (2, 3)
    json.dumps(a, allow_nan=False)
    half, _ = build_manifest(tmp_path, ["sub-01"], [1], .5, 0.)
    assert half.other_stimuli_count.tolist() == [0, 0, 0]  # end sample is excluded
    pre, _ = build_manifest(tmp_path, ["sub-01"], [1], .5, -.5)
    assert pre.valid.tolist() == [False, True, True]
    assert pre.other_stimuli_count.tolist() == [0, 1, 0]  # target not in window


@pytest.mark.parametrize("damage,error", [
    ("count", "count mismatch"), ("shift", "absolute timestamp"),
    ("duplicate", "duplicate"), ("no_clock", "no timestamped image identity"),
    ("missing_image", "absent.JPEG"),
])
def test_bad_alignment_fails(tmp_path, damage, error):
    _, csv, rows = recording(tmp_path)
    if damage == "count":
        rows = rows.iloc[:-1]
    elif damage == "shift":
        rows["onset"] += .05  # relative intervals alone would pass
    elif damage == "duplicate":
        rows.loc[1, "onset"] = rows.loc[0, "onset"]
    elif damage == "no_clock":
        # Even an independent unlabeled BIDS timing series cannot label a row.
        bids = tmp_path / "sub-01/ses-ImageNet01/eeg/sub-01_ses-ImageNet01_task-ImageNet_run-01_events.tsv"
        bids.parent.mkdir(parents=True)
        pd.DataFrame({"trial_type": "stim_on", "onset": rows.onset}).to_csv(
            bids, sep="\t", index=False)
        rows = rows.drop(columns="onset")
    else:
        rows.loc[0, "image_id"] = "absent"
    rows.to_csv(csv, index=False)
    with pytest.raises((ValueError, FileNotFoundError), match=error):
        build_manifest(tmp_path, ["sub-01"], [1], 1., 0.)


def test_reject_missing_montage(tmp_path):
    recording(tmp_path, montage=False)
    with pytest.raises(ValueError, match="positions|montage"):
        build_manifest(tmp_path, ["sub-01"], [1], 1., 0.)


def test_crosscheck_bids_even_when_csv_has_onset(tmp_path):
    _, _, rows = recording(tmp_path)
    bids = tmp_path / "sub-01/ses-ImageNet01/eeg/sub-01_ses-ImageNet01_task-ImageNet_run-01_events.tsv"
    bids.parent.mkdir(parents=True)
    tsv = pd.DataFrame({"trial_type": "stim_on", "onset": rows.onset, "image_id": rows.image_id})
    tsv["onset"] += .01
    tsv.to_csv(bids, sep="\t", index=False)
    with pytest.raises(ValueError, match="BIDS: no unique absolute"):
        build_manifest(tmp_path, ["sub-01"], [1], 1., 0.)
    tsv["onset"] = rows.onset
    tsv["image_id"] = rows.image_id.iloc[::-1].to_numpy()
    tsv.to_csv(bids, sep="\t", index=False)
    with pytest.raises(ValueError, match="conflicting timestamped image identities"):
        build_manifest(tmp_path, ["sub-01"], [1], 1., 0.)


def test_image_disjoint_run_split(tmp_path):
    recording(tmp_path, 1)
    _, csv, _ = recording(tmp_path, 25, ("x", "y", "z"))
    recording(tmp_path, 29, ("p", "q", "r"))
    d, _ = build_manifest(tmp_path, ["sub-01"], [1, 25, 29], 1., 0.)
    assert d.groupby("global_run_id").split.unique().explode().tolist() == ["train", "val", "test"]
    assert d.groupby("image_id").split.nunique().eq(1).all()
    assert d[d.global_run_id == 25].run_id.eq(1).all()
    assert d[d.global_run_id == 25].session_id.eq("ses-ImageNet04").all()
    assert d.sample_id.is_unique
    rows = pd.read_csv(csv)
    rows.loc[rows.image_id == "x", "image_id"] = "c"
    rows.to_csv(csv, index=False)
    with pytest.raises(ValueError, match="shared across"):
        build_manifest(tmp_path, ["sub-01"], [1, 25, 29], 1., 0.)


def test_concatenated_epoch_labels_do_not_depend_on_csv_order(tmp_path):
    epochs = []
    for run in (1, 2):
        raw, csv, meta = recording(tmp_path, run, tuple(f"{run}{c}" for c in "abc"))
        events, ids = mne.events_from_annotations(raw, verbose=False)
        epochs.append(mne.Epochs(raw, events, ids, tmin=0, tmax=.05, baseline=None,
                                 preload=True, metadata=meta.drop(columns="onset"), verbose=False))
    path = tmp_path / "derivatives/preprocessed/epochs/sub-01_eeg_epo.fif"
    path.parent.mkdir()
    e = mne.concatenate_epochs(epochs, verbose=False)
    e.save(path, verbose=False)
    pd.read_csv(csv).drop(columns="onset").iloc[::-1].to_csv(csv, index=False)
    d, audit = build_manifest(tmp_path, ["sub-01"], [2], 1., 0.)
    assert d.image_id.tolist() == ["2a", "2b", "2c"]
    assert audit["runs"][0]["identity_sources"] == ["epochs"]
    assert audit["runs"][0]["epoch_concatenation_offset_samples"] > 0
    e.events[-3:, 0] += 2   # a fitted run-wise offset would mask this
    e.save(path, overwrite=True, verbose=False)
    with pytest.raises(ValueError, match="epochs: no unique absolute"):
        build_manifest(tmp_path, ["sub-01"], [2], 1., 0.)
