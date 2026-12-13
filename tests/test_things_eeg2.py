import csv
import io
import json
from pathlib import Path
import runpy
import subprocess
import sys
from zipfile import ZipFile

import pytest

from mindseye.datasets import things_eeg2 as adapter
from mindseye.datasets.recordings import Presentation, RecordingManifest, WindowSpec


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_things_eeg2.py"


def _tsv(root, relative, columns, rows, *, encoding="utf-8"):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding=encoding, newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(columns.split())
        writer.writerows(rows)
    return path


def _json(path, data):
    path.write_text(json.dumps(data))


def _bdf(path, rows):
    """Tiny BDF+ with an annotation time origin like the published recording."""
    def fields(size, *values):
        return b"".join(str(value).encode("ascii").ljust(size, b" ") for value in values)

    offset = .451713
    annotations = f"+{offset:.6f}\x14\x14\x00".encode()
    for sample, _, kind, _ in rows:
        annotations += f"+{offset + sample / 1000:.6f}\x150.1\x14{kind}\x14\x00".encode()
    header = (
        b"\xffBIOSEMI" + fields(80, "X X X X", "Startdate 05-MAR-2021 X X X")
        + fields(8, "05.03.21", "12.00.11", 768) + fields(44, "BDF+C")
        + fields(8, 1, 1) + fields(4, 2)
    )
    signals = (
        fields(16, "Fp1", "BDF Annotations") + fields(80, "", "") + fields(8, "uV", "")
        + fields(8, -100, -1) + fields(8, 100, 1) + fields(8, -8388608, -8388608)
        + fields(8, 8388607, 8388607) + fields(80, "", "") + fields(8, 1000, 64)
        + fields(32, "", "")
    )
    path.write_bytes(header + signals + bytes(3000) + annotations.ljust(64 * 3, b"\0"))


def _write_run(root, run, rows):
    events_path = _tsv(
        root, f"{run.stem}_events.tsv",
        "onset duration sample value trial_type tot_img_number block sequence img_in_sequence",
        [(sample / 1000, .1, sample, trigger, kind, number, 1, 1, index)
         for index, (sample, trigger, kind, number) in enumerate(rows, 1)],
    )
    _tsv(root, f"{run.stem}_channels.tsv", "name type units sampling_frequency",
         [("Fp1", "EEG", "V", 1000)], encoding="utf-8-sig")
    _tsv(root, f"{run.geometry_stem}_electrodes.tsv", "name x y z", [("Fp1", .03, .11, .02)])
    _json(root / f"{run.geometry_stem}_coordsystem.json",
          {"EEGCoordinateSystem": "CapTrak", "EEGCoordinateUnits": "m"})
    _json(root / f"{run.stem}_eeg.json",
          {"EEGChannelCount": 1, "TaskName": run.official_split, "RecordingType": "continuous",
           "SamplingFrequency": 1000})
    _bdf(root / f"{run.stem}_eeg.bdf", rows)
    return events_path


@pytest.fixture
def release(tmp_path, monkeypatch):
    train = adapter.Run("ses-01", "task-train_run-01", "train")
    val_anchor = adapter.Run("ses-04", "task-train_run-05", "train")
    test = adapter.Run("ses-01", "task-test", "test")
    monkeypatch.setattr(adapter, "runs_for_subject",
                        lambda subject_id, include_official_test: (train, val_anchor, test)
                        if include_official_test else (train, val_anchor))
    _json(tmp_path / "dataset_description.json",
          {"Version": "1.1.1", "DatasetDOI": "10.82901/nemar.nm000232"})
    stimuli = [
        (f"stim-{task}{number:0{width}d}", task, number, folder)
        for task, number, width, folder in (
            ("train", 7, 5, "training_images"), ("train", 8, 5, "training_images"),
            ("test", 7, 3, "test_images"),
        )
    ]
    _tsv(tmp_path, adapter.STIMULI, "stimulus_id filename type present description", [
        (key, f"{folder}/concept/{key}_image.jpg", "image", "true",
         f'THINGS-EEG2 {task} stimulus tot_img_number={number}; concept "concept"; original filename "{number}.jpg".')
        for key, task, number, folder in stimuli
    ])
    for key, _, _, folder in stimuli:
        path = tmp_path / f"stimuli/{folder}/concept/{key}_image.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"local image")
    events = _write_run(tmp_path, train, [(100, 11, "image", 7), (300, 255, "target", "n/a"),
                                         (500, 11, "image", 8)])
    _write_run(tmp_path, val_anchor, [(100, 6, "image", 7)])
    _write_run(tmp_path, test, [(100, 7, "image", 7)])
    return tmp_path, events


def test_dry_plan_excludes_official_test_and_rest(tmp_path):
    root = tmp_path / "no-download"
    result = subprocess.run([sys.executable, str(SCRIPT), "--root", str(root)], check=True, capture_output=True)
    plan = json.loads(result.stdout)
    assert plan["commit"] == "690b82d13667f87e1dd3858de7b6c6c362ac1405"
    assert len(plan["metadata"]) == 92
    assert len(plan["payload"]) == 21
    assert plan["payload"][-1] == "stimuli/training_images.zip"
    assert not any("task-test" in p or "task-rest" in p for p in plan["metadata"] + plan["payload"])
    assert not root.exists()
    opt_in = adapter.acquisition_plan(include_official_test=True)
    assert len(opt_in["payload"]) == 26
    assert "stimuli/test_images.zip" in opt_in["payload"]
    assert sum("task-test" in p for p in opt_in["payload"]) == 4
    sub2 = adapter.acquisition_plan("sub-02")
    assert sub2["subject_id"] == "sub-02"
    assert all("sub-01" not in p for p in sub2["metadata"] + sub2["payload"])
    assert any("sub-02/ses-01/eeg/sub-02_ses-01_space-CapTrak_electrodes.tsv" == p for p in sub2["metadata"])
    assert any("sub-02/ses-04/eeg/sub-02_ses-04_task-train_run-05_eeg.bdf" == p for p in sub2["payload"])
    with pytest.raises(ValueError, match="Invalid THINGS-EEG2 subject ID"):
        adapter.acquisition_plan("bad-subject")


def test_real_bdf_clock_and_image_join_keep_repetitions_in_one_split(release):
    root, _ = release
    rows = list(adapter.iter_recording_rows(root))
    assert [(r["image_id"], r["repetition_id"], r["split"]) for r in rows] == [
        ("stim-train00007", "1", "val"), ("stim-train00008", "1", "train"), ("stim-train00007", "2", "val"),
    ]
    assert [r["onset_sample"] for r in rows] == [100, 500, 100]
    assert [r["provenance"]["sequence_position"] for r in rows] == [1, 3, 1]
    assert all(r["official_split"] == "train" and r["sequence_id"] == "block-1_sequence-1" for r in rows)
    assert all(r["channels"] == ("Fp1",) and r["position_frame"] == "head" and r["n_samples"] == 1000 for r in rows)
    assert rows[0]["positions_m"] == ((.03, .11, .02),)
    manifest = RecordingManifest(tuple(Presentation(**r) for r in rows))
    assert next(manifest.windows(WindowSpec(0, .6))).rejection == "opposing_stimulus"
    complete = RecordingManifest(tuple(Presentation(**r) for r in adapter.iter_recording_rows(root, include_catch=True)))
    first, catch, *_ = complete.windows(WindowSpec(0., .3))
    assert catch.rejection == "excluded_target" and catch.trial.image_id is None
    assert first.adjacent == (catch.trial,) and first.rejection is None
    test = list(adapter.iter_recording_rows(root, include_official_test=True))[-1]
    assert (test["image_id"], test["official_split"], test["split"]) == ("stim-test007", "test", "test")


@pytest.mark.parametrize(("old", "new", "error"), [
    ("\t11\timage\t", "\t250\timage\t", "unknown train image trigger"),
    ("\t255\ttarget\t", "\t255\tmystery\t", "unknown marker mapping"),
    ("0.1\t0.1\t100", "0.101\t0.1\t101", "BDF/BIDS annotation sample or label mismatch"),
])
def test_fail_closed_on_unknown_markers_or_disagreement(release, old, new, error):
    root, events = release
    events.write_text(events.read_text().replace(old, new, 1))
    with pytest.raises(ValueError, match=error):
        list(adapter.iter_recording_rows(root))


def test_extract_only_published_zip_member_and_verify_existing_copy(tmp_path):
    extract = runpy.run_path(str(SCRIPT))["_extract_images"]
    archive = tmp_path / "train.zip"
    stim = adapter.Stimulus("stim-train00007", "stimuli/training_images/concept/stim-train00007_image.jpg",
                            "training_images/concept/7.jpg")
    with ZipFile(archive, "w") as out:
        out.writestr(stim.archive_member, b"image")
        out.writestr("../unrelated.jpg", b"must not be materialized")
    extract(tmp_path, archive, [stim])
    extract(tmp_path, archive, [stim])
    assert (tmp_path / stim.image_file).read_bytes() == b"image"
    assert {p.name for p in tmp_path.rglob("*.jpg")} == {"stim-train00007_image.jpg"}
    (tmp_path / stim.image_file).write_bytes(b"other")
    with pytest.raises(ValueError, match="does not match the published archive"):
        extract(tmp_path, archive, [stim])


def test_partial_download_is_not_published_and_retry_is_idempotent(tmp_path, monkeypatch):
    download = runpy.run_path(str(SCRIPT))["_download"]

    class Response(io.BytesIO):
        status = 200
        headers = {"Content-Length": "5"}

    payloads = iter([b"bad", b"valid"])
    monkeypatch.setitem(download.__globals__, "urlopen", lambda *a, **kw: Response(next(payloads)))
    with pytest.raises(ValueError, match="Incomplete NEMAR download"):
        download("https://example.org", tmp_path, "recording.bdf", 5)
    assert not list(tmp_path.iterdir())
    download("https://example.org", tmp_path, "recording.bdf", 5)
    download("https://example.org", tmp_path, "recording.bdf", 5)  # no third request
    assert (tmp_path / "recording.bdf").read_bytes() == b"valid"
