"""Cache verified native-UBM-preprocessed EEG windows for Stage 5 training.

Unlike Stage 4 frozen feature caches, Stage 5 caches ONLY preprocessed neural inputs
`(x_fp16, channel_positions_fp32)` so LoRA and full fine-tuning run differentiable
UBM encoder forwards every step while reusing native FIF staging and strengthened
holdout/context integrity checks.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mindseye.cache import atomic_path, digest
from mindseye.datasets.recordings import RecordingManifest, WindowSpec
from mindseye.models.ubm import UBMEncoder
from mindseye.models.ubm_context import native_recording
from scripts.benchmark_things_ubm import (
    audit_adjacent_holdout_leakage,
    is_validation,
    repartition_for_holdout,
    select_windows,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cache verified native-UBM preprocessed EEG windows")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--subject", type=str, required=True)
    p.add_argument("--holdout", type=str, default="ses-04/task-train_run-05")
    p.add_argument("--onset-offset-s", type=float, default=0.0)
    p.add_argument("--duration-s", type=float, required=True, help="e.g. 0.5 or 1.0")
    p.add_argument(
        "--match-duration-s",
        type=float,
        default=None,
        help="Optional longer duration to intersect eligibility with so 0.5s and 1.0s share exact partitions",
    )
    p.add_argument("--native-cache", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--ubm-revision", type=str, default="v0.1")
    return p.parse_args()


def _extract_windows_native(
    ubm: UBMEncoder,
    windows: list,
    native_cache: Path,
    duration_s: float,
    label: str,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    by_rec = defaultdict(list)
    for w in windows:
        by_rec[w.trial.recording_id].append(w)

    xs: list[np.ndarray] = []
    pos_ref: np.ndarray | None = None
    channels_ref: tuple[str, ...] | None = None
    rows: list[dict] = []
    rejected_quality = 0

    for rec_id in sorted(by_rec):
        rec_windows = sorted(by_rec[rec_id], key=lambda w: w.start_sample)
        fif = native_recording(rec_windows[0].trial, native_cache)
        starts = [w.start_sample / w.trial.sfreq for w in rec_windows]
        inputs = ubm.processor(str(fif), starts=starts, duration=duration_s)
        x = inputs["x"].float()  # (N, C, T)
        pos = inputs["channel_positions"].float()  # (N, C, 3)

        expected_samples = round(duration_s * ubm.frequency)
        if x.ndim != 3 or x.shape[2] != expected_samples:
            raise ValueError(f"Unexpected preprocessed shape {tuple(x.shape)} for {rec_id}")
        if channels_ref is None:
            channels_ref = tuple(rec_windows[0].trial.channels)
            pos_ref = pos[0].cpu().numpy().astype(np.float32)
        elif tuple(rec_windows[0].trial.channels) != channels_ref:
            raise ValueError(f"Channel order mismatch in {rec_id}")

        clamp = ubm.contract["clamp"]
        keep_idx = []
        for i, w in enumerate(rec_windows):
            xi = x[i]
            if not torch.isfinite(xi).all() or (xi.amax(-1) == xi.amin(-1)).any():
                rejected_quality += 1
                continue
            if clamp is not None and ((xi.abs() >= clamp).float().mean(-1) >= 0.5).any():
                rejected_quality += 1
                continue
            keep_idx.append(i)
            rows.append(
                {
                    "recording_id": list(w.trial.recording_id),
                    "image_id": w.trial.image_id,
                    "stimulus_path": w.trial.image_path,
                    "start_sample": int(w.start_sample),
                    "onset_sample": int(w.trial.onset_sample),
                }
            )
        if keep_idx:
            xs.append(x[keep_idx].cpu().numpy().astype(np.float16))
        print(
            f"[{label}] {rec_id} kept={len(keep_idx)} rejected={len(rec_windows) - len(keep_idx)}",
            flush=True,
        )

    assert pos_ref is not None and channels_ref is not None
    x_all = np.ascontiguousarray(np.concatenate(xs, axis=0), dtype=np.float16)
    print(f"[{label}] total kept={len(rows)} rejected={rejected_quality} shape={x_all.shape}", flush=True)
    return x_all, np.ascontiguousarray(pos_ref, dtype=np.float32), rows


def main() -> None:
    args = parse_args()
    manifest = RecordingManifest.read(args.manifest)
    holdout_rec = ("things-eeg2", args.subject, *args.holdout.split("/"))
    repart, held_images = repartition_for_holdout(manifest, holdout_rec)

    spec = WindowSpec(
        start_s=args.onset_offset_s,
        stop_s=args.onset_offset_s + args.duration_s,
    )
    specs = [spec]
    if args.match_duration_s is not None and args.match_duration_s != args.duration_s:
        specs.append(
            WindowSpec(
                start_s=args.onset_offset_s,
                stop_s=args.onset_offset_s + args.match_duration_s,
            )
        )
    selected, roles = select_windows(
        manifest,
        disjoint=True,
        holdout=holdout_rec,
        specs=tuple(specs),
    )
    train_keys = [
        k for k, ws in sorted(selected.items())
        if not is_validation(ws[0].trial, disjoint=True, holdout=holdout_rec)
    ]
    val_h_keys = [
        k for k, ws in sorted(selected.items())
        if is_validation(ws[0].trial, disjoint=True, holdout=holdout_rec)
    ]
    train_windows = [selected[k][0] for k in train_keys]
    val_holdout_windows = [selected[k][0] for k in val_h_keys]

    # Double-check zero adjacent held-out stimulus identities in training windows
    val_image_ids = {w.trial.image_id for w in val_holdout_windows}
    leaked = audit_adjacent_holdout_leakage(selected, train_keys, held_images)
    audit = {
        "n_train_windows_checked": len(train_keys),
        "n_held_images": len(held_images),
        "adjacent_in_window_count": len(leaked),
    }
    if leaked:
        raise RuntimeError(f"Holdout leakage detected in Stage 5 training windows: {audit}")

    # Also gather all stimulus-disjoint repeats of the held-out val images across all sessions
    # (`protect_validation=True` retains val trials even when adjacent to train stimuli in earlier
    # RSVP sessions, while keeping every training window strictly leak-free).
    all_val_candidates = repart.windows(spec, protect_validation=True)
    val_multirep_windows = [
        w
        for w in all_val_candidates
        if w.rejection is None and w.trial.split == "val" and w.trial.image_id in val_image_ids
    ]
    assert not ({w.trial.image_id for w in val_multirep_windows} & {w.trial.image_id for w in train_windows})
    split_meta = {
        "train_recordings": [list(r) for r in sorted(roles["train"])],
        "val_recordings": [list(r) for r in sorted(roles["val"])],
    }

    ubm = UBMEncoder(size="base", revision=args.ubm_revision, compute_device="cpu")
    args.native_cache.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_x, pos_mni, train_rows = _extract_windows_native(
        ubm, train_windows, args.native_cache, args.duration_s, "train"
    )
    val_h_x, pos_mni_v, val_h_rows = _extract_windows_native(
        ubm, val_holdout_windows, args.native_cache, args.duration_s, "val_holdout"
    )
    val_m_x, pos_mni_m, val_m_rows = _extract_windows_native(
        ubm, val_multirep_windows, args.native_cache, args.duration_s, "val_multirep"
    )
    if not (np.allclose(pos_mni, pos_mni_v, atol=1e-6) and np.allclose(pos_mni, pos_mni_m, atol=1e-6)):
        raise RuntimeError("Channel positions differ across splits")

    tag = f"{args.subject}_{args.holdout.replace('/', '_')}_s{args.onset_offset_s:g}_d{args.duration_s:g}"
    st_path = args.output_dir / f"{tag}.safetensors"
    meta_path = args.output_dir / f"{tag}.json"

    with atomic_path(st_path) as tmp:
        save_file(
            {
                "train_x": train_x,
                "val_holdout_x": val_h_x,
                "val_multirep_x": val_m_x,
                "channel_positions_mni_m": pos_mni,
            },
            str(tmp),
        )

    meta = {
        "subject": args.subject,
        "manifest": str(args.manifest),
        "holdout": args.holdout,
        "onset_offset_s": args.onset_offset_s,
        "duration_s": args.duration_s,
        "frequency_hz": ubm.frequency,
        "n_channels": int(train_x.shape[1]),
        "n_samples": int(train_x.shape[2]),
        "channels": list(train_windows[0].trial.channels),
        "ubm_contract": ubm.contract,
        "split_meta": split_meta,
        "leakage_audit": audit,
        "n_train": len(train_rows),
        "n_val_holdout": len(val_h_rows),
        "n_val_multirep": len(val_m_rows),
        "train_rows": train_rows,
        "val_holdout_rows": val_h_rows,
        "val_multirep_rows": val_m_rows,
        "safetensors_path": str(st_path),
        "cache_digest": digest(
            {
                "subject": args.subject,
                "holdout": args.holdout,
                "onset_offset_s": args.onset_offset_s,
                "duration_s": args.duration_s,
                "n_train": len(train_rows),
                "n_val_holdout": len(val_h_rows),
                "n_val_multirep": len(val_m_rows),
            }
        ),
    }
    with atomic_path(meta_path) as tmp:
        tmp.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Saved Stage 5 neuro cache: {st_path} & {meta_path}", flush=True)


if __name__ == "__main__":
    main()
