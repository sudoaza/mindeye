"""THINGS-EEG2 continuous BIDS adapter for the pinned NEMAR nm000232 release."""
from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re


DATASET = "things-eeg2"
SUBJECT = "sub-01"
DEFAULT_HOLDOUT = ("ses-04", "task-train_run-05")
VERSION = "v1.1.1"
COMMIT = "690b82d13667f87e1dd3858de7b6c6c362ac1405"
SOURCE = f"https://data.nemar.org/nm000232/{VERSION}"
STIMULI = "stimuli/stimuli.tsv"
SPLIT_POLICY = "Validation identities from ses-04 task-train run-05; all their repetitions held out."


def _validate_subject(subject_id: str) -> str:
    if not re.fullmatch(r"sub-[0-9]{2}", str(subject_id)):
        raise ValueError(f"Invalid THINGS-EEG2 subject ID: {subject_id!r}")
    return str(subject_id)


def split_policy(holdout=DEFAULT_HOLDOUT):
    session_id, run_id = holdout
    if (session_id, run_id) == DEFAULT_HOLDOUT:
        return SPLIT_POLICY
    return f"Validation identities from {session_id} {run_id}; all their repetitions held out."


@dataclass(frozen=True)
class Run:
    session_id: str
    run_id: str
    official_split: str
    subject_id: str = SUBJECT

    @property
    def stem(self):
        return f"{self.subject_id}/{self.session_id}/eeg/{self.subject_id}_{self.session_id}_{self.run_id}"

    @property
    def geometry_stem(self):
        return f"{self.subject_id}/{self.session_id}/eeg/{self.subject_id}_{self.session_id}_space-CapTrak"


def runs_for_subject(subject_id=SUBJECT, *, include_official_test=False,
                     sessions=range(1, 5), train_runs=range(1, 6)):
    subject_id = _validate_subject(subject_id)
    runs = [
        Run(f"ses-{session:02d}", f"task-train_run-{run:02d}", "train", subject_id=subject_id)
        for session in sessions
        for run in train_runs
    ]
    if include_official_test:
        runs.extend(
            Run(f"ses-{session:02d}", "task-test", "test", subject_id=subject_id)
            for session in sessions
        )
    return tuple(runs)


def acquisition_plan(subject_id=SUBJECT, *, include_official_test=False,
                     sessions=range(1, 5), train_runs=range(1, 6),
                     holdout=DEFAULT_HOLDOUT):
    """Relative paths from the versioned NEMAR endpoint; no network or filesystem I/O."""
    subject_id = _validate_subject(subject_id)
    runs = runs_for_subject(subject_id, include_official_test=include_official_test,
                            sessions=sessions, train_runs=train_runs)
    metadata = ["dataset_description.json", STIMULI, "stimuli/stimuli.json", "stimuli/LICENSE.txt"]
    for run in runs:
        metadata.extend(f"{run.stem}_{suffix}" for suffix in (
            "channels.tsv", "eeg.json", "events.json", "events.tsv",
        ))
        metadata.extend(f"{run.geometry_stem}_{suffix}" for suffix in (
            "coordsystem.json", "electrodes.tsv",
        ))
    payload = [f"{run.stem}_eeg.bdf" for run in runs] + ["stimuli/training_images.zip"]
    if include_official_test:
        payload.append("stimuli/test_images.zip")
    return {
        "dataset": DATASET, "subject_id": subject_id, "release": VERSION, "commit": COMMIT,
        "source": SOURCE, "holdout": f"{holdout[0]}/{holdout[1]}",
        "split_policy": split_policy(holdout),
        "metadata": list(dict.fromkeys(metadata)), "payload": payload,
    }


def _tsv(path, required):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        columns = reader.fieldnames or []
        if not set(required) <= set(columns) or len(set(columns)) != len(columns):
            raise ValueError(f"{path}: invalid or missing columns; require {required}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path}:{reader.line_num}: invalid row width")
            yield row


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_release(root):
    description = _json(Path(root) / "dataset_description.json")
    if (description.get("Version") != VERSION.removeprefix("v")
            or description.get("DatasetDOI") != "10.82901/nemar.nm000232"):
        raise ValueError(f"Expected NEMAR nm000232 {VERSION}")


def _stimulus_id(task, number):
    limit, width = (16540, 5) if task == "train" else (200, 3)
    if not 1 <= number <= limit:
        raise ValueError(f"out-of-range {task} tot_img_number: {number}")
    return f"stim-{task}{number:0{width}d}"


@dataclass(frozen=True)
class Stimulus:
    image_id: str
    image_file: str
    archive_member: str


def stimulus_index(root, *, include_official_test=False):
    """Read the release's BEP044 table, without unpickling image_metadata.npy."""
    path = Path(root) / STIMULI
    result = {}
    for row in _tsv(path, ("stimulus_id", "filename", "type", "present", "description")):
        image_id = row["stimulus_id"]
        if not include_official_test and image_id.startswith("stim-test"):
            continue
        match = re.fullmatch(r"stim-(train|test)([0-9]+)", image_id)
        if not match:
            raise ValueError(f"{path}: unknown stimulus ID: {image_id!r}")
        task, number = match.group(1), int(match.group(2))
        folder = "training_images" if task == "train" else "test_images"
        desc = re.fullmatch(
            rf'THINGS-EEG2 {task} stimulus tot_img_number={number}; '
            r'concept "([^"/\\]+)"; original filename "([^"/\\]+)"\.',
            row["description"],
        )
        filename = PurePosixPath(row["filename"])
        if (image_id != _stimulus_id(task, number) or image_id in result or not desc
                or row["type"] != "image" or row["present"] != "true"
                or filename.parts != (folder, desc[1], f"{image_id}_image.jpg")
                or desc[1] in {".", ".."} or PurePosixPath(desc[2]).suffix.lower() != ".jpg"):
            raise ValueError(f"{path}: ambiguous, missing or invalid stimulus mapping for {image_id!r}")
        result[image_id] = Stimulus(
            image_id, f"stimuli/{filename}", f"{folder}/{desc[1]}/{desc[2]}",
        )
    if not result or len({s.image_file for s in result.values()}) != len(result):
        raise ValueError(f"{path}: empty or ambiguous stimulus table")
    return result


@dataclass(frozen=True)
class Event:
    sample: int
    duration: float
    kind: str
    image_id: str | None
    block: int
    sequence: int
    position: int
    trigger: int


def _events(path, task, sfreq):
    fields = ("onset", "duration", "sample", "value", "trial_type", "tot_img_number",
              "block", "sequence", "img_in_sequence")
    previous = -1
    previous_slot = (0, 0, 0)
    for index, row in enumerate(_tsv(path, fields), start=2):
        try:
            sample, trigger = int(row["sample"]), int(row["value"])
            onset, duration = float(row["onset"]), float(row["duration"])
            kind = row["trial_type"]
            slot = tuple(int(row[k]) for k in ("block", "sequence", "img_in_sequence"))
            image_id = None
            if kind == "image":
                number = int(row["tot_img_number"])
                image_id = _stimulus_id(task, number)
                if not (1 <= trigger <= 99 if task == "train" else trigger == number):
                    raise ValueError(f"unknown {task} image trigger {trigger}")
            elif kind != "target" or trigger != 255 or row["tot_img_number"] != "n/a":
                raise ValueError(f"unknown marker mapping: {kind!r}, trigger {trigger}")
            if (not math.isfinite(onset) or not math.isfinite(duration) or duration <= 0
                    or abs(onset * sfreq - sample) > 1e-6 or sample <= previous):
                raise ValueError("invalid, inconsistent or non-monotonic source sample clock")
            if min(slot) < 1 or slot[2] > 20 or slot <= previous_slot:
                raise ValueError(f"invalid block/sequence/position: {slot}")
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"{path}:{index}: {exc}") from exc
        yield Event(sample, duration, kind, image_id, *slot, trigger)
        previous, previous_slot = sample, slot


def _geometry(root, run, sfreq):
    channels = root / f"{run.stem}_channels.tsv"
    electrodes = root / f"{run.geometry_stem}_electrodes.tsv"
    coordsystem = _json(root / f"{run.geometry_stem}_coordsystem.json")
    if (coordsystem.get("EEGCoordinateSystem"), coordsystem.get("EEGCoordinateUnits")) != ("CapTrak", "m"):
        raise ValueError(f"{run.stem}: expected CapTrak head coordinates in meters")
    names = []
    for row in _tsv(channels, ("name", "type", "units", "sampling_frequency")):
        if (not row["name"] or row["type"] != "EEG" or row["units"] != "V"
                or float(row["sampling_frequency"]) != sfreq):
            raise ValueError(f"{channels}: incompatible source channels")
        names.append(row["name"])
    coords = {}
    for row in _tsv(electrodes, ("name", "x", "y", "z")):
        if row["name"] in coords:
            raise ValueError(f"{electrodes}: duplicate electrode")
        coords[row["name"]] = tuple(float(row[axis]) for axis in "xyz")
    if not names or len(set(names)) != len(names) or set(coords) != set(names):
        raise ValueError(f"{run.stem}: incomplete or duplicate EEG montage")
    positions = tuple(coords[name] for name in names)
    if len(set(positions)) != len(positions) or not all(.01 <= math.hypot(*p) <= .25 for p in positions):
        raise ValueError(f"{run.stem}: invalid EEG coordinates in meters")
    return tuple(names), positions


def _read_bdf_header(path, channels, sfreq, events):
    import mne

    with mne.io.read_raw_bdf(path, preload=False, verbose="ERROR") as raw:
        if (tuple(raw.ch_names) != channels or raw.info["sfreq"] != sfreq
                or set(raw.get_channel_types()) != {"eeg"}):
            raise ValueError(f"{path}: BDF channels/rate do not match release sidecars")
        marker_ids = {"image": 1, "target": 2}
        if not set(raw.annotations.description) <= (marker_ids.keys() | {"BAD_ACQ_SKIP"}):
            raise ValueError(f"{path}: unknown BDF annotations")
        # NEMAR pads BDF records to a whole second. Do not treat this padding
        # as continuous EEG or move later events to close an interior gap.
        usable = int(raw.n_times)
        for annotation in raw.annotations:
            if annotation["description"] == "BAD_ACQ_SKIP":
                start = round((annotation["onset"] - raw.first_time) * sfreq)
                stop = start + round(annotation["duration"] * sfreq)
                if not 0 < start < stop or stop != raw.n_times:
                    raise ValueError(f"{path}: non-terminal BDF acquisition gap")
                usable = min(usable, start)
        markers, _ = mne.events_from_annotations(raw, event_id=marker_ids, verbose="ERROR")
        expected = [(event.sample, marker_ids[event.kind]) for event in events]
        actual = [(int(sample) - raw.first_samp, int(marker)) for sample, _, marker in markers]
        if actual != expected:
            raise ValueError(f"{path}: BDF/BIDS annotation sample or label mismatch")
        return usable


def iter_recording_rows(root, subject_id=SUBJECT, *, include_official_test=False,
                        include_catch=False, holdout=DEFAULT_HOLDOUT,
                        sessions=None, train_runs=None):
    """Yield pandas-ready canonical presentation dicts; requires local continuous BDF and images.

    Image identity is never inferred from repeated raw trigger values or trial order.
    Catch stimuli are checked against the BDF clock; include them as excluded
    rows without an image ID when caller needs full RSVP context.
    """
    root = Path(root).resolve()
    subject_id = _validate_subject(subject_id)
    run_kwargs = {}
    if sessions is not None:
        run_kwargs["sessions"] = sessions
    if train_runs is not None:
        run_kwargs["train_runs"] = train_runs
    runs = runs_for_subject(subject_id, include_official_test=include_official_test, **run_kwargs)
    check_release(root)
    stimuli = stimulus_index(root, include_official_test=include_official_test)
    stimuli_sha = _sha256(root / STIMULI)
    holdout_session, holdout_run = holdout
    val_run = next((run for run in runs if run.session_id == holdout_session and run.run_id == holdout_run), None)
    if val_run is None:
        raise ValueError(f"Holdout run {holdout!r} not in subject {subject_id} inventory")
    validation_images = {
        event.image_id for event in _events(root / f"{val_run.stem}_events.tsv", "train", 1000.)
        if event.image_id is not None
    }
    if not validation_images:
        raise ValueError("No validation identities in the held-out reference run")
    policy = split_policy(holdout)
    verified_images = set()
    repetitions = Counter()
    for run in runs:
        metadata = _json(root / f"{run.stem}_eeg.json")
        sfreq = float(metadata["SamplingFrequency"])
        if (sfreq, metadata["TaskName"], metadata["RecordingType"]) != (1000., run.official_split, "continuous"):
            raise ValueError(f"{run.stem}: incompatible EEG sidecar")
        names, positions = _geometry(root, run, sfreq)
        if len(names) != metadata["EEGChannelCount"]:
            raise ValueError(f"{run.stem}: EEG channel count mismatch")
        event_path = root / f"{run.stem}_events.tsv"
        events = tuple(_events(event_path, run.official_split, sfreq))
        if not any(event.image_id is not None for event in events):
            raise ValueError(f"{event_path}: no identified image presentations")
        recording = root / f"{run.stem}_eeg.bdf"
        n_samples = _read_bdf_header(recording, names, sfreq, events)
        source = {
            "dataset_accession": "nm000232", "release": VERSION, "source_commit": COMMIT,
            "source_url": SOURCE, "source_osf": "https://osf.io/3jk45/",
            "recording_file": f"{run.stem}_eeg.bdf", "events_file": f"{run.stem}_events.tsv",
            "events_sha256": _sha256(event_path), "stimuli_file": STIMULI,
            "stimuli_sha256": stimuli_sha, "image_join": "(task, tot_img_number) → stimulus_id",
            "coordinate_system": "CapTrak", "split_policy": policy,
        }
        for ordinal, event in enumerate(events):
            if event.sample + event.duration * sfreq > n_samples + 1e-6:
                raise ValueError(f"{event_path}: event extends past recording at sample {event.sample}")
            image_id = event.image_id
            if image_id is None:
                if not include_catch:
                    continue
                image_path, split = None, "excluded"
            else:
                if image_id not in stimuli:
                    raise ValueError(f"{event_path}: no published stimulus for {image_id}")
                path = root / stimuli[image_id].image_file
                if image_id not in verified_images:
                    if not path.is_file() or not path.stat().st_size:
                        raise FileNotFoundError(f"Missing stimulus payload: {path}")
                    verified_images.add(image_id)
                image_path = str(path)
                split = "val" if run.official_split == "train" and image_id in validation_images else run.official_split
            repetitions[image_id] += 1
            yield dict(
                dataset=DATASET, subject_id=subject_id, session_id=run.session_id,
                run_id=run.run_id, sequence_id=f"block-{event.block}_sequence-{event.sequence}",
                recording_path=str(recording), sfreq=sfreq, channels=names, positions_m=positions,
                position_frame="head", n_samples=n_samples, onset_sample=event.sample,
                duration_s=event.duration, image_id=image_id, image_path=image_path,
                repetition_id=str(repetitions[image_id]), official_split=run.official_split, split=split,
                provenance=dict(source, source_event_index=ordinal, sequence_position=event.position,
                                trigger_value=event.trigger),
            )
