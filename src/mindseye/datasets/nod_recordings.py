"""Adapt the verified NOD alignment workflow to the shared continuous EEG contract."""
from collections import Counter

from .recordings import Presentation, RecordingManifest
from .trials import build_manifest


def load_nod_recordings(root, subjects, runs):
    # Validate source events using the historical policy; keep boundary rows so a
    # new window specification can make its own independent eligibility decision.
    frame, audit = build_manifest(root, subjects, runs)
    headers = {(r["subject_id"], r["session_id"], r["run_id"]): r for r in audit["runs"]}
    repetitions = Counter()
    rows = []
    for r in frame.itertuples(index=False):
        header = headers[r.subject_id, r.session_id, r.run_id]
        geometry = audit["montages"][r.montage_id]
        key = (r.subject_id, r.image_id)
        repetitions[key] += 1
        rows.append(Presentation(
            dataset="nod-eeg", subject_id=r.subject_id, session_id=r.session_id,
            run_id=str(r.run_id), sequence_id=str(r.global_run_id), recording_path=r.fif_path,
            sfreq=header["source_sfreq"], channels=geometry["channel_names"],
            positions_m=geometry["positions_m"], position_frame=geometry["coord_frame"],
            n_samples=header["n_times"], onset_sample=r.onset_sample, duration_s=.8,
            image_id=r.image_id, image_path=r.stimulus_path, repetition_id=str(repetitions[key]),
            official_split="unassigned", split=r.split,
            provenance={"source": "OpenNeuro ds005811", "preprocessing": "published cleaned FIF",
                        "duration_source": "NOD ImageNet stimulus protocol (800 ms)",
                        "recording_sha256": audit["source_sha256"][r.fif_path],
                        "montage_id": r.montage_id, "legacy_sample_id": r.sample_id,
                        "signal_unit": geometry["signal_unit"]},
        ))
    return RecordingManifest(tuple(rows)), audit
