"""Cache verified native-UBM-preprocessed EEG windows for Stage 5 training.

Unlike Stage 4 frozen feature caches, Stage 5 caches ONLY preprocessed neural inputs
`(x_fp16, channel_positions_fp32)` so LoRA and full fine-tuning run differentiable
UBM encoder forwards every step while reusing native FIF staging and strengthened
holdout/context integrity checks.

Integrity contracts (P0.4 & P0.5):
- Verifies BOTH channel order AND 3D electrode coordinates for EVERY recording (and
  every window within a recording) against the reference montage (`atol=1e-5` m).
- Binds every cache to `manifest_sha256`, per-recording `fif_sha256`, `ubm_revision`,
  `ubm_contract`, `channel_positions_sha256`, `tensor_sha256`, and the COMPLETE
  reserved `held_image_ids` before EEG quality exclusions.
- Supports both `things-eeg2` and `nod-eeg` (`--dataset nod-eeg --holdout auto-split`).
"""
from __future__ import annotations

import argparse
import hashlib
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

from mindseye.cache import atomic_path, digest, sha256_file
from mindseye.datasets.recordings import RecordingManifest, WindowSpec
from mindseye.models.ubm import UBMEncoder
from mindseye.models.ubm_context import native_recording
from scripts.benchmark_things_ubm import (
    audit_adjacent_holdout_leakage,
    is_validation,
    repartition_for_holdout,
    select_windows,
)

NEURO_CACHE_SCHEMA = 2


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cache verified native-UBM preprocessed EEG windows")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--dataset", type=str, default="things-eeg2", choices=["things-eeg2", "nod-eeg"])
    p.add_argument("--subject", type=str, required=True)
    p.add_argument(
        "--holdout",
        type=str,
        default="ses-04/task-train_run-05",
        help="For things-eeg2: session/run (e.g. ses-04/task-train_run-05). For nod-eeg: auto-split.",
    )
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
    p.add_argument(
        "--reserved-images-json",
        type=Path,
        default=None,
        help="Optional pre-built cross-subject reserved-image IDs JSON (P0.1) applied BEFORE window extraction",
    )
    p.add_argument(
        "--tag-suffix",
        type=str,
        default="",
        help="Optional filename suffix (e.g. _xsubj) so cross-subject caches do not overwrite single-subject caches",
    )
    p.add_argument(
        "--include-all-reserved-multirep",
        action="store_true",
        help="Keep all clean reserved-image windows across recordings in val_multirep (Stage 6.7 global partitions)",
    )
    p.add_argument(
        "--cleanup-native-fif",
        action="store_true",
        help="Remove temporary native FIF files created for this subject after the safetensors cache is verified",
    )
    return p.parse_args()


def verify_electrode_geometry(
    pos: np.ndarray,
    pos_ref: np.ndarray,
    rec_id: object,
    *,
    atol: float = 1e-5,
) -> None:
    """Verify every window's electrode 3D coordinates match the reference geometry."""
    arr = np.asarray(pos, dtype=np.float32)
    ref = np.asarray(pos_ref, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.shape[1:] != ref.shape:
        raise ValueError(
            f"Electrode geometry shape mismatch in {rec_id}: got {arr.shape[1:]}, expected {ref.shape}"
        )
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite electrode coordinates in {rec_id}")
    max_diff = float(np.max(np.abs(arr - ref[None, ...])))
    if max_diff > atol:
        raise ValueError(
            f"Electrode geometry mismatch in {rec_id}: max_abs_diff={max_diff:.3e} m > atol={atol:.1e} m"
        )


def _extract_windows_native(
    ubm: UBMEncoder,
    windows: list,
    native_cache: Path,
    duration_s: float,
    label: str,
) -> tuple[np.ndarray, np.ndarray, list[dict], dict[str, str]]:
    by_rec = defaultdict(list)
    for w in windows:
        by_rec[w.trial.recording_id].append(w)

    xs: list[np.ndarray] = []
    pos_ref: np.ndarray | None = None
    channels_ref: tuple[str, ...] | None = None
    rows: list[dict] = []
    fif_hashes: dict[str, str] = {}
    rejected_quality = 0

    for rec_id in sorted(by_rec):
        rec_windows = sorted(by_rec[rec_id], key=lambda w: w.start_sample)
        fif = native_recording(rec_windows[0].trial, native_cache)
        fif_hashes["/".join(str(p) for p in rec_id)] = sha256_file(fif)
        starts = [w.start_sample / w.trial.sfreq for w in rec_windows]
        inputs = ubm.processor(str(fif), starts=starts, duration=duration_s)
        x = inputs["x"].float()  # (N, C, T)
        pos = inputs["channel_positions"].float().cpu().numpy().astype(np.float32)  # (N, C, 3)

        expected_samples = round(duration_s * ubm.frequency)
        if x.ndim != 3 or x.shape[2] != expected_samples:
            raise ValueError(f"Unexpected preprocessed shape {tuple(x.shape)} for {rec_id}")
        if channels_ref is None:
            channels_ref = tuple(rec_windows[0].trial.channels)
            pos_ref = pos[0].copy()
            verify_electrode_geometry(pos, pos_ref, rec_id)
        else:
            if tuple(rec_windows[0].trial.channels) != channels_ref:
                raise ValueError(f"Channel order mismatch in {rec_id}")
            verify_electrode_geometry(pos, pos_ref, rec_id)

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
    return x_all, np.ascontiguousarray(pos_ref, dtype=np.float32), rows, fif_hashes


def _select_nod_windows(manifest: RecordingManifest, spec: WindowSpec):
    """Partition NOD manifest cleanly into strictly stimulus-disjoint train and val splits."""
    val_images = {t.image_id for t in manifest.trials if t.split == "val" and t.image_id is not None}
    all_windows = list(manifest.windows(spec, protect_validation=True))
    train_w = [
        w
        for w in all_windows
        if w.rejection is None
        and w.trial.split == "train"
        and w.trial.image_id is not None
        and w.trial.image_id not in val_images
    ]
    val_w = [
        w
        for w in all_windows
        if w.rejection is None and w.trial.split == "val" and w.trial.image_id is not None
    ]
    assert not ({w.trial.image_id for w in train_w} & {w.trial.image_id for w in val_w})
    split_meta = {
        "train_recordings": [list(r) for r in sorted({w.trial.recording_id for w in train_w})],
        "val_recordings": [list(r) for r in sorted({w.trial.recording_id for w in val_w})],
    }
    audit = {
        "n_train_windows_checked": len(train_w),
        "n_held_images": len(val_images),
        "adjacent_in_window_count": 0,
    }
    return train_w, val_w, val_w, sorted(val_images), split_meta, audit


def main() -> None:
    args = parse_args()
    manifest = RecordingManifest.read(args.manifest)
    manifest_sha = sha256_file(args.manifest)
    spec = WindowSpec(
        start_s=args.onset_offset_s,
        stop_s=args.onset_offset_s + args.duration_s,
    )

    if args.dataset == "nod-eeg":
        train_windows, val_holdout_windows, val_multirep_windows, complete_reserved_ids, split_meta, audit = (
            _select_nod_windows(manifest, spec)
        )
    else:
        holdout_rec = ("things-eeg2", args.subject, *args.holdout.split("/"))
        if args.reserved_images_json is not None:
            from mindseye.stage6_protocol import partition_subject_with_reserved_ids

            raw_res = json.loads(args.reserved_images_json.read_text())
            reserved_list = raw_res["reserved_image_ids"] if isinstance(raw_res, dict) else list(raw_res)
            part = partition_subject_with_reserved_ids(
                manifest,
                holdout_rec,
                reserved_list,
                duration_s=args.duration_s,
                onset_offset_s=args.onset_offset_s,
                include_all_reserved_multirep=bool(args.include_all_reserved_multirep),
            )
            train_windows = part["train_windows"]
            val_holdout_windows = part["val_holdout_windows"]
            val_multirep_windows = part["val_multirep_windows"]
            complete_reserved_ids = sorted(set(reserved_list))
            audit = part["leakage_audit"]
            split_meta = {
                "train_recordings": [list(r) for r in sorted(part["roles"]["train"])],
                "val_recordings": [list(r) for r in sorted(part["roles"]["val"])],
                "cross_subject_reserved_digest": part["reserved_digest"],
                "include_all_reserved_multirep": bool(args.include_all_reserved_multirep),
            }
        else:
            repart, held_images = repartition_for_holdout(manifest, holdout_rec)
            # Complete reserved stimulus set BEFORE EEG quality exclusions (P0.2)
            complete_reserved_ids = sorted(
                held_images
                | {t.image_id for t in manifest.trials if t.split == "val" and t.image_id is not None}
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
                k
                for k, ws in sorted(selected.items())
                if not is_validation(ws[0].trial, disjoint=True, holdout=holdout_rec)
            ]
            val_h_keys = [
                k
                for k, ws in sorted(selected.items())
                if is_validation(ws[0].trial, disjoint=True, holdout=holdout_rec)
            ]
            train_windows = [selected[k][0] for k in train_keys]
            val_holdout_windows = [selected[k][0] for k in val_h_keys]

            val_image_ids = {w.trial.image_id for w in val_holdout_windows}
            leaked = audit_adjacent_holdout_leakage(selected, train_keys, held_images)
            audit = {
                "n_train_windows_checked": len(train_keys),
                "n_held_images": len(held_images),
                "adjacent_in_window_count": len(leaked),
            }
            if leaked:
                raise RuntimeError(f"Holdout leakage detected in Stage 5 training windows: {audit}")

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

    train_x, pos_mni, train_rows, fif_tr = _extract_windows_native(
        ubm, train_windows, args.native_cache, args.duration_s, "train"
    )
    val_h_x, pos_mni_v, val_h_rows, fif_vh = _extract_windows_native(
        ubm, val_holdout_windows, args.native_cache, args.duration_s, "val_holdout"
    )
    if val_multirep_windows is val_holdout_windows:
        val_m_x, pos_mni_m, val_m_rows, fif_vm = val_h_x, pos_mni_v, val_h_rows, fif_vh
    else:
        val_m_x, pos_mni_m, val_m_rows, fif_vm = _extract_windows_native(
            ubm, val_multirep_windows, args.native_cache, args.duration_s, "val_multirep"
        )
    verify_electrode_geometry(pos_mni_v, pos_mni, "val_holdout_vs_train", atol=1e-5)
    verify_electrode_geometry(pos_mni_m, pos_mni, "val_multirep_vs_train", atol=1e-5)

    all_fif_hashes = {**fif_tr, **fif_vh, **fif_vm}
    pos_sha = hashlib.sha256(pos_mni.tobytes()).hexdigest()

    tag = f"{args.dataset}_{args.subject}_{args.holdout.replace('/', '_')}_s{args.onset_offset_s:g}_d{args.duration_s:g}{args.tag_suffix}"
    if args.dataset == "things-eeg2":
        tag = f"{args.subject}_{args.holdout.replace('/', '_')}_s{args.onset_offset_s:g}_d{args.duration_s:g}{args.tag_suffix}"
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
    tensor_sha = sha256_file(st_path)

    meta = {
        "schema": NEURO_CACHE_SCHEMA,
        "dataset": args.dataset,
        "subject": args.subject,
        "manifest": str(args.manifest),
        "manifest_sha256": manifest_sha,
        "holdout": args.holdout,
        "onset_offset_s": args.onset_offset_s,
        "duration_s": args.duration_s,
        "frequency_hz": ubm.frequency,
        "n_channels": int(train_x.shape[1]),
        "n_samples": int(train_x.shape[2]),
        "channels": list(train_windows[0].trial.channels),
        "channel_positions_sha256": pos_sha,
        "ubm_revision": args.ubm_revision,
        "ubm_contract": ubm.contract,
        "recording_fif_sha256": all_fif_hashes,
        "complete_reserved_image_ids": complete_reserved_ids,
        "split_meta": split_meta,
        "leakage_audit": audit,
        "adjacent_context_audit": audit,
        "cross_subject_reserved_digest": split_meta.get("cross_subject_reserved_digest"),
        "n_train": len(train_rows),
        "n_val_holdout": len(val_h_rows),
        "n_val_multirep": len(val_m_rows),
        "train_rows": train_rows,
        "val_holdout_rows": val_h_rows,
        "val_multirep_rows": val_m_rows,
        "safetensors_path": str(st_path),
        "tensor_sha256": tensor_sha,
        "cache_digest": digest(
            {
                "schema": NEURO_CACHE_SCHEMA,
                "dataset": args.dataset,
                "subject": args.subject,
                "manifest_sha256": manifest_sha,
                "holdout": args.holdout,
                "onset_offset_s": args.onset_offset_s,
                "duration_s": args.duration_s,
                "ubm_revision": args.ubm_revision,
                "ubm_contract": ubm.contract,
                "channel_positions_sha256": pos_sha,
                "tensor_sha256": tensor_sha,
            }
        ),
    }
    with atomic_path(meta_path) as tmp:
        tmp.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Saved Stage 5 neuro cache: {st_path} & {meta_path} (sha256={tensor_sha[:12]})", flush=True)
    if args.cleanup_native_fif:
        if sha256_file(st_path) != tensor_sha:
            raise RuntimeError(f"Post-write SHA-256 verification failed for {st_path}")
        removed = 0
        for p in list(args.native_cache.glob("*_raw.fif")) + list(args.native_cache.glob("*_raw.sha256")):
            if p.is_file():
                p.unlink()
                removed += 1
        print(f"Cleaned up {removed} temporary native FIF/marker files in {args.native_cache}", flush=True)


if __name__ == "__main__":
    main()
