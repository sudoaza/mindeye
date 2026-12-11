#!/usr/bin/env python3
"""Prepare the three-subject Stage 3e recovery cohort (train/val only, no test scoring, no sub-30)."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import gc
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import sys
import threading
import time
from typing import Callable, Sequence

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from mindseye.cache import atomic_path, digest, sha256_file, write_json
from mindseye.datasets.recovery_cohort import (
    COHORT_COLUMNS,
    EXPECTED_NOD_CHANNELS_62,
    LAYOUT_FULL62,
    LAYOUT_PO19,
    PO19_CHANNELS,
    SUB01_BASE_GRIDS_SHA256,
    SUB01_LARGE_DEV_IDS_SHA256,
    SUB01_MANIFEST_SHA256,
    SUB01_TOKENS_SHA256,
    UBM_REPO,
    UBM_REVISION,
    UBM_SUBBATCH,
    UBM_TIME_PATCHES,
    UBM_WEIGHTS_SHA256,
    UBM_WIDTH,
    CohortStore,
    GridEntry,
    cache_po19_run_shard,
    check_channel_names_62,
    extend_from_visual_receipt,
    load_reservation,
    open_validated_grid_bank,
    select_cohort_rows,
    stimulus_content_digests,
    validate_sub01_manifest,
    validate_sub01_tokens,
)
from mindseye.datasets.trials import build_manifest
from mindseye.generation.rae_backend import read_stimulus
from mindseye.generation.recovery_rae import RecoveryRAE
import pod_check
from prepare_rae_stage3c import cache_part
from smoke_ubm import verify_rae_parameters, verify_weights

DEFAULT_SUBJECTS = ("sub-01", "sub-02", "sub-03")
ALL_RUNS = list(range(1, 33))


def parse_subjects(value: str) -> list[str]:
    subs = [s.strip() for s in value.split(",") if s.strip()]
    if not subs or len(set(subs)) != len(subs):
        raise ValueError(f"expected unique subject IDs, got {value!r}")
    if "sub-30" in subs:
        raise ValueError("sub-30 is reserved confirmation holdout and forbidden here")
    if "sub-01" not in subs:
        raise ValueError("cohort must include sub-01 to preserve fixed sub-01 validation curves")
    return subs


def expected_subject_eeg_keys(subject: str, runs: Sequence[int] = ALL_RUNS) -> list[str]:
    """Return all required OpenNeuro S3 keys for a new subject (raw FIFs, BIDS TSVs, epochs, CSV, metadata)."""
    if subject == "sub-30":
        raise ValueError("refusing to enumerate keys for reserved subject sub-30")
    keys = pod_check.expected_nod_eeg_keys(subject, list(runs))
    ordered: list[str] = []
    ordered.extend(keys["detailed_events"])
    ordered.append(f"derivatives/preprocessed/epochs/{subject}_eeg_epo.fif")
    ordered.extend(rel for _, rel in keys["fifs"])
    ordered.extend(rel for _, rel in keys["events_tsv"])
    ordered.extend(keys["metadata"])
    return ordered


def _download_missing_keys(
    nod_root: Path,
    rel_keys: Sequence[str],
    *,
    workers: int = 8,
    downloader=pod_check.download_s3_file,
) -> dict:
    """Download ONLY missing or zero-byte OpenNeuro keys via pod_check SSL helpers."""
    seen: set[str] = set()
    missing: list[str] = []
    for rel in rel_keys:
        if rel in seen:
            continue
        seen.add(rel)
        if not pod_check._nonempty_file(nod_root / rel):
            missing.append(rel)

    if not missing:
        return {"requested": len(seen), "missing_before": 0, "downloaded": 0}

    thread_local = threading.local()

    def _fetch(rel_key: str) -> tuple[str, str | None]:
        if not hasattr(thread_local, "client"):
            thread_local.client = pod_check._make_s3_client()
        try:
            downloader(rel_key, nod_root / rel_key, client=thread_local.client)
            return rel_key, None
        except Exception as exc:
            return rel_key, str(exc)

    failed: list[dict[str, str]] = []
    downloaded = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(_fetch, key) for key in missing]
        for fut in as_completed(futures):
            rel_key, err = fut.result()
            if err is None:
                downloaded += 1
            else:
                failed.append({"key": rel_key, "error": err})
    if failed:
        sample = "; ".join(f"{f['key']}: {f['error']}" for f in failed[:5])
        raise RuntimeError(f"Failed downloading {len(failed)}/{len(missing)} OpenNeuro files: {sample}")
    return {"requested": len(seen), "missing_before": len(missing), "downloaded": downloaded}


def fetch_missing_subject_eeg(
    nod_root: Path,
    new_subjects: Sequence[str],
    *,
    workers: int = 8,
    downloader=pod_check.download_s3_file,
) -> dict:
    """Fetch only missing FIFs, BIDS TSVs, epochs, detailed CSVs, and NOD metadata for new subjects."""
    keys: list[str] = []
    for sub in new_subjects:
        keys.extend(expected_subject_eeg_keys(sub, ALL_RUNS))
    return _download_missing_keys(nod_root, keys, workers=workers, downloader=downloader)


def verify_published_event_csvs(nod_root: Path, subjects: Sequence[str], reservation: dict) -> dict[str, str]:
    """Verify detailed_events/{sub}_events.csv hashes against docs/evidence/recovery-reservation.json."""
    verified: dict[str, str] = {}
    for sub in subjects:
        if sub == "sub-30":
            raise ValueError("sub-30 is forbidden")
        expected = reservation["subjects"][sub]["csv_sha256"]
        csv_path = nod_root / "derivatives" / "detailed_events" / f"{sub}_events.csv"
        if sub == "sub-01" and not csv_path.is_file():
            # sub-01 reuses the digest-verified Stage 2 manifest; check CSV if present under nod_root.
            continue
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing detailed events CSV for {sub}: {csv_path}")
        actual = sha256_file(csv_path)
        if actual != expected:
            raise ValueError(f"{sub} detailed events CSV SHA-256 mismatch: got {actual}, expected {expected}")
        verified[sub] = actual
    return verified


def fetch_missing_subject_stimuli(
    nod_root: Path,
    new_subjects: Sequence[str],
    *,
    workers: int = 8,
    downloader=pod_check.download_s3_file,
) -> dict:
    """Ensure stimulus JPEGs referenced by new-subject detailed CSVs exist before build_manifest."""
    stim_keys: list[str] = []
    for sub in new_subjects:
        csv_path = nod_root / "derivatives" / "detailed_events" / f"{sub}_events.csv"
        df = pd.read_csv(csv_path)
        rows = df.loc[(df.event_name == "stim_on") & (df.task == "ImageNet")]
        for img_id in rows.image_id.dropna().astype(str).unique():
            if Path(img_id).name != img_id:
                raise ValueError(f"invalid image_id in {csv_path}: {img_id!r}")
            stim_keys.append(f"stimuli/ImageNet/{img_id}.JPEG")
    return _download_missing_keys(nod_root, stim_keys, workers=workers, downloader=downloader)


def build_verified_subject_manifest(nod_root: Path, subject: str, reservation: dict) -> tuple[pd.DataFrame, dict]:
    """Run build_manifest(root, [subject], range(1, 33)) and verify timestamps, montage, and counts."""
    if subject == "sub-30":
        raise ValueError("sub-30 is reserved and forbidden")
    frame, audit = build_manifest(nod_root, [subject], range(1, 33), duration_s=1.0, offset_s=0.0)
    if len(audit["runs"]) != 32:
        raise ValueError(f"{subject}: expected 32 runs in alignment audit, got {len(audit['runs'])}")
    for run_info in audit["runs"]:
        sources = set(run_info.get("max_abs_clock_error_s", {}))
        if not {"epochs", "bids"} <= sources:
            raise ValueError(
                f"{subject} run {run_info['global_run_id']}: missing required timestamp checks "
                f"(verified={sorted(sources)}, required=['bids', 'epochs'])"
            )
        montage = audit["montages"][run_info["montage_id"]]
        check_channel_names_62(montage["channel_names"])

    expected = reservation["subjects"][subject]
    if len(frame) != int(expected["presentations"]):
        raise ValueError(f"{subject}: presentation count {len(frame)} != reservation {expected['presentations']}")
    if int(frame.image_id.nunique()) != int(expected["image_ids"]):
        raise ValueError(f"{subject}: unique image_ids {frame.image_id.nunique()} != reservation {expected['image_ids']}")
    return frame, audit


def _default_ubm_factory(device: str):
    from universal_brain import load_processor
    from mindseye.models.ubm import UBMEncoder

    requested = torch.device(device)
    if requested.type == "cuda" and requested.index is None:
        requested = torch.device("cuda", torch.cuda.current_device())
    weights = verify_weights(UBM_REPO, UBM_REVISION, "model.safetensors", UBM_WEIGHTS_SHA256)
    encoder = UBMEncoder(size="base", revision=UBM_REVISION, compute_device=requested)
    if encoder.revision != UBM_REVISION or encoder.width != UBM_WIDTH:
        raise ValueError(f"UBM contract mismatch: rev={encoder.revision}, width={encoder.width}")
    encoder.encoder.max_batch_size = UBM_SUBBATCH
    encoder.encoder.progress = False
    if {p.device for p in encoder.encoder.parameters()} != {requested}:
        raise ValueError(f"UBM encoder parameters not on requested device {requested}")
    if any(p.requires_grad for p in encoder.encoder.parameters()) or encoder.encoder.training:
        raise ValueError("UBM encoder must be frozen and in eval mode")

    def reset_processor() -> None:
        encoder.processor = load_processor("base", device="eeg", revision=encoder.revision)

    meta = {
        "repo": UBM_REPO,
        "revision": encoder.revision,
        "weights_sha256": weights["sha256"],
        "subbatch": UBM_SUBBATCH,
        "width": encoder.width,
        "contract": encoder.contract,
    }
    return encoder, reset_processor, meta


def _default_rae_factory(representation: str, device: str):
    from huggingface_hub import hf_hub_download

    be = RecoveryRAE(representation, device=device)
    weights_name = "diffusion_pytorch_model.safetensors"
    weights = verify_weights(be.model_id, be.revision, weights_name, be.weights_sha256)
    be.load()
    ckpt = hf_hub_download(be.model_id, weights_name, revision=be.revision)
    verified = verify_rae_parameters(be.model, ckpt)
    if be.model.training or any(p.requires_grad for p in be.model.parameters()):
        raise ValueError(f"RAE ({representation}) must be frozen and in eval mode")
    return be, {**weights, **verified}


def _collect_image_digests(
    nod_root: Path,
    image_ids: Sequence[str],
    existing_grids_locations: dict[str, GridEntry],
    *,
    workers: int = 8,
) -> dict[str, tuple[str, str | None]]:
    stim_dir = nod_root / "stimuli" / "ImageNet"
    unique_ids = sorted(set(image_ids))

    def _one(img_id: str) -> tuple[str, tuple[str, str | None]]:
        path = stim_dir / f"{img_id}.JPEG"
        if path.is_file():
            src_sha, rgb_sha = stimulus_content_digests(path)
            if img_id in existing_grids_locations and existing_grids_locations[img_id].source_sha256 != src_sha:
                raise ValueError(
                    f"Stimulus JPEG bytes changed vs validated sub-01 grid cache for {img_id}: "
                    f"{src_sha} != {existing_grids_locations[img_id].source_sha256}"
                )
            return img_id, (src_sha, rgb_sha)
        if img_id in existing_grids_locations:
            # Allow reuse if stimulus already hashed in validated sub-01 cache (e.g. minimal sub-01 dir).
            return img_id, (existing_grids_locations[img_id].source_sha256, None)
        raise FileNotFoundError(f"Missing stimulus JPEG: {path}")

    digests: dict[str, tuple[str, str | None]] = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for img_id, pair in pool.map(_one, unique_ids):
            digests[img_id] = pair
    return digests


def _hash_on_disk_reserved(nod_root: Path, reserved_ids: Sequence[str], *, workers: int = 8) -> set[str]:
    stim_dir = nod_root / "stimuli" / "ImageNet"
    paths = [stim_dir / f"{img_id}.JPEG" for img_id in reserved_ids if (stim_dir / f"{img_id}.JPEG").is_file()]
    if not paths:
        return set()
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        return set(pool.map(sha256_file, paths))


def prepare_cohort(
    *,
    nod_root: Path,
    sub01_manifest: Path,
    sub01_tokens: Path,
    representation: str,
    reservation_path: Path,
    out_dir: Path,
    base_grids: Path | None = None,
    large_dir: Path | None = None,
    reuse_visual_cohort: Path | None = None,
    subjects: Sequence[str] = DEFAULT_SUBJECTS,
    batch_size: int = 8,
    workers: int = 8,
    visual_shard_size: int = 128,
    device: str = "cuda",
    downloader=pod_check.download_s3_file,
    ubm_factory: Callable[[str], tuple] | None = None,
    rae_factory: Callable[[str, str], tuple] | None = None,
    expected_sub01_digests: dict[str, str | None] | None = None,
) -> dict:
    """Build and verify the train/val recovery cohort with incremental atomic/checksummed shards."""
    t0 = time.monotonic()
    if batch_size < 1 or visual_shard_size < 1:
        raise ValueError("batch_size and visual_shard_size must be positive")
    subjects = list(subjects)
    if "sub-30" in subjects:
        raise ValueError("sub-30 is reserved confirmation holdout and forbidden")
    if "sub-01" not in subjects:
        raise ValueError("sub-01 must be included in the cohort")
    new_subjects = [s for s in subjects if s != "sub-01"]

    dig = {
        "manifest": SUB01_MANIFEST_SHA256,
        "tokens": SUB01_TOKENS_SHA256,
        "base_grids": SUB01_BASE_GRIDS_SHA256,
        "large_manifest": SUB01_MANIFEST_SHA256,
        "large_ids": SUB01_LARGE_DEV_IDS_SHA256,
        **(expected_sub01_digests or {}),
    }

    nod_root = Path(nod_root).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if str(device).startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    reservation = load_reservation(reservation_path)
    sub01_df, sub01_manifest_sha = validate_sub01_manifest(sub01_manifest, expected_sha256=dig["manifest"])
    sub01_tok = validate_sub01_tokens(sub01_tokens, sub01_df, expected_sha256=dig["tokens"])
    existing_grids = open_validated_grid_bank(
        representation,
        base_grids=base_grids,
        large_dir=large_dir,
        expected_base_sha256=dig["base_grids"],
        expected_large_manifest_sha256=dig["large_manifest"],
        expected_large_ids_sha256=dig["large_ids"],
    )

    sub01_grid_ids = set(existing_grids.locations)
    shared = extend_from_visual_receipt(existing_grids, reuse_visual_cohort) if reuse_visual_cohort else None
    with (out_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (out_dir / "complete.json").unlink(missing_ok=True)

        # 1. Fetch ONLY missing EEG + stimuli for new subjects (never sub-30, never re-fetch sub-01).
        eeg_download = fetch_missing_subject_eeg(nod_root, new_subjects, workers=workers, downloader=downloader)
        csv_hashes = verify_published_event_csvs(nod_root, subjects, reservation)
        stim_download = fetch_missing_subject_stimuli(nod_root, new_subjects, workers=workers, downloader=downloader)

        # 2. Build & timestamp-verify full 32-run manifests for new subjects.
        subject_frames: list[pd.DataFrame] = [sub01_df]
        alignment_audits: dict[str, dict] = {}
        montage_channels: dict[str, list[str]] = {}
        for sub in new_subjects:
            sub_df, sub_audit = build_verified_subject_manifest(nod_root, sub, reservation)
            subject_frames.append(sub_df)
            for mid, geom in sub_audit["montages"].items():
                montage_channels[mid] = list(geom["channel_names"])
            alignment_audits[sub] = {
                "rows": sub_audit["rows"],
                "excluded_counts": sub_audit["excluded_counts"],
                "other_stimuli_count_distribution": sub_audit["other_stimuli_count_distribution"],
                "runs_verified": len(sub_audit["runs"]),
                "max_epochs_clock_error_s": max(r["max_abs_clock_error_s"]["epochs"] for r in sub_audit["runs"]),
                "max_bids_clock_error_s": max(r["max_abs_clock_error_s"]["bids"] for r in sub_audit["runs"]),
            }

        # 3. Hash stimulus content + reserved JPEGs on disk; select leakage-free train/val cohort.
        all_image_ids = sorted({img for df in subject_frames for img in df.image_id.unique()})
        image_digests = _collect_image_digests(nod_root, all_image_ids, existing_grids.locations, workers=workers)
        reserved_hashes = _hash_on_disk_reserved(nod_root, reservation["reserved_image_ids"], workers=workers)

        selected, excluded, sel_stats = select_cohort_rows(
            subject_frames,
            reservation=reservation,
            image_digests=image_digests,
            reserved_source_hashes=reserved_hashes,
            keep_fixed_sub01_val=True,
        )

        # 4. Extract frozen UBM Base, matching the sub-01 contextual-token batch contract.
        source_code_hashes = {
            p.name: sha256_file(p)
            for p in (
                Path(__file__),
                ROOT / "src/mindseye/datasets/recovery_cohort.py",
                ROOT / "src/mindseye/datasets/trials.py",
                ROOT / "src/mindseye/models/ubm.py",
                ROOT / "src/mindseye/generation/recovery_rae.py",
                ROOT / "scripts/prepare_rae_stage3c.py",
            )
            if p.is_file()
        }
        ubm_context = digest({
            "repo": UBM_REPO,
            "revision": UBM_REVISION,
            "weights_sha256": UBM_WEIGHTS_SHA256,
            "subbatch": UBM_SUBBATCH,
            "channels": list(PO19_CHANNELS),
            "code": source_code_hashes,
        })
        ubm_meta_header = {
            "repo": UBM_REPO,
            "revision": UBM_REVISION,
            "weights_sha256": UBM_WEIGHTS_SHA256,
            "subbatch": UBM_SUBBATCH,
        }

        eeg_shard_proofs: list[dict] = []
        x_lookup: dict[str, tuple[str, str, int, str]] = {}

        # Reuse sub-01 full62 tokens without recomputing.
        sub01_tok_path_str = sub01_tok["path"].as_posix()
        for sid in selected.loc[selected.subject_id.eq("sub-01"), "sample_id"]:
            x_lookup[sid] = (sub01_tok_path_str, "tokens", sub01_tok["row_map"][sid], LAYOUT_FULL62)

        ubm_encoder = None
        ubm_reset_proc = None
        ubm_loaded_meta = None
        new_sel = selected.loc[selected.subject_id.ne("sub-01")]
        try:
            for (sub, run_id), grp in new_sel.groupby(["subject_id", "global_run_id"], sort=True):
                run_int = int(run_id)
                if run_int > 28:
                    raise AssertionError(f"refusing to extract test run {sub} run {run_int}")
                grp = grp.sort_values("sample_id")
                run_sids = grp.sample_id.tolist()
                run_starts = grp.window_start_s.astype(float).tolist()
                fif_path = Path(grp.fif_path.iloc[0]).resolve()
                fif_sha = sha256_file(fif_path)
                win_sha = digest(list(zip(run_sids, run_starts)))
                rel_shard = f"eeg/{sub}/run-{run_int:02d}.safetensors"
                shard_path = out_dir / rel_shard

                src_chs = montage_channels[str(grp.montage_id.iloc[0])]
                check_channel_names_62(src_chs)

                def _extract_run(
                    _fif=fif_path,
                    _starts=run_starts,
                    _n=len(run_sids),
                    _src_chs=src_chs,
                ) -> torch.Tensor:
                    nonlocal ubm_encoder, ubm_reset_proc, ubm_loaded_meta
                    if ubm_encoder is None:
                        factory = ubm_factory or _default_ubm_factory
                        ubm_encoder, ubm_reset_proc, ubm_loaded_meta = factory(device)
                    if ubm_reset_proc is not None:
                        ubm_reset_proc()
                    toks, _ = ubm_encoder.encode(_fif, starts=_starts, duration=1.0)
                    chs = list(ubm_encoder.last_input["channels"])
                    if chs != _src_chs:
                        raise ValueError(f"UBM channel order drifted from FIF montage in {_fif.name}")
                    po19_idx = check_channel_names_62(chs)
                    expected_patches = len(EXPECTED_NOD_CHANNELS_62) * UBM_TIME_PATCHES
                    if tuple(toks.shape) != (_n, expected_patches, UBM_WIDTH):
                        raise ValueError(
                            f"unexpected UBM token shape {tuple(toks.shape)}; "
                            f"expected {(_n, expected_patches, UBM_WIDTH)}"
                        )
                    toks_4d = toks.detach().float().cpu().reshape(
                        _n, len(EXPECTED_NOD_CHANNELS_62), UBM_TIME_PATCHES, UBM_WIDTH
                    )
                    return toks_4d[:, po19_idx, :, :]

                proof = cache_po19_run_shard(
                    shard_path,
                    sample_ids=run_sids,
                    source_channels=src_chs,
                    subject_id=str(sub),
                    global_run_id=run_int,
                    fif_sha256=fif_sha,
                    window_sha256=win_sha,
                    ubm_meta=ubm_meta_header,
                    context=ubm_context,
                    extract_fn=_extract_run,
                )
                eeg_shard_proofs.append({"path": rel_shard, **proof})
                for row_idx, sid in enumerate(run_sids):
                    x_lookup[sid] = (rel_shard, "po19", row_idx, LAYOUT_PO19)
        finally:
            if ubm_encoder is not None:
                del ubm_encoder, ubm_reset_proc
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # 5. Extract native visual target grids for NEW development images only (selected model only).
        y_lookup: dict[str, tuple[str, int]] = {}
        needed_dev_images = sorted(selected.image_id.unique())
        reused_images = 0
        new_images: list[str] = []
        for img_id in needed_dev_images:
            if img_id in existing_grids.locations:
                entry = existing_grids.locations[img_id]
                y_lookup[img_id] = (entry.path.as_posix(), entry.row)
                reused_images += 1
            else:
                new_images.append(img_id)

        visual_shard_proofs: list[dict] = []
        rae_weights_meta: dict | None = None
        if new_images:
            be_stub = RecoveryRAE(representation, device=device)
            visual_context = digest({
                "representation": representation,
                "model": be_stub.model_id,
                "revision": be_stub.revision,
                "weights_sha256": be_stub.weights_sha256,
                "code": source_code_hashes,
            })
            visual_dir = out_dir / "visual" / representation
            visual_dir.mkdir(parents=True, exist_ok=True)
            rae_loaded = None
            try:
                with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                    for i in range(0, len(new_images), visual_shard_size):
                        group = new_images[i : i + visual_shard_size]
                        rel_part = f"visual/{representation}/part-{i:06d}.safetensors"
                        part_path = out_dir / rel_part
                        pairs = list(pool.map(read_stimulus, [nod_root / "stimuli/ImageNet" / f"{s}.JPEG" for s in group]))
                        for s, (_, h) in zip(group, pairs, strict=True):
                            if h != image_digests[s][0]:
                                raise ValueError(f"Stimulus bytes changed during preparation: {s}")
                        needs_extract = not (part_path.exists() and part_path.with_suffix(".json").exists())
                        if needs_extract and rae_loaded is None:
                            factory = rae_factory or _default_rae_factory
                            rae_loaded, rae_weights_meta = factory(representation, device)
                        backend_arg = rae_loaded if rae_loaded is not None else be_stub
                        proof = cache_part(backend_arg, pairs, group, part_path, batch_size, visual_context)
                        visual_shard_proofs.append({"path": rel_part, **proof, "reused": not needs_extract})
                        for row_idx, img_id in enumerate(group):
                            y_lookup[img_id] = (rel_part, row_idx)
            finally:
                if rae_loaded is not None:
                    del rae_loaded
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

        # 6. Assemble and atomically publish cohort.parquet + exclusions.parquet + complete.json.
        x_cols = [x_lookup[sid] for sid in selected.sample_id]
        y_cols = [y_lookup[img] for img in selected.image_id]
        cohort_df = pd.DataFrame({
            "sample_id": selected.sample_id.to_numpy(),
            "image_id": selected.image_id.to_numpy(),
            "subject_id": selected.subject_id.to_numpy(),
            "global_run_id": selected.global_run_id.astype("int64").to_numpy(),
            "split": selected.split.to_numpy(),
            "x_path": [c[0] for c in x_cols],
            "x_key": [c[1] for c in x_cols],
            "x_row": pd.Series([c[2] for c in x_cols], dtype="int64"),
            "x_channel_layout": [c[3] for c in x_cols],
            "y_path": [c[0] for c in y_cols],
            "y_row": pd.Series([c[1] for c in y_cols], dtype="int64"),
            "source_sha256": selected.source_sha256.to_numpy(),
            "content_group_id": selected.content_group_id.to_numpy(),
            "is_fixed_sub01_val": selected.is_fixed_sub01_val.astype(bool).to_numpy(),
        })[list(COHORT_COLUMNS)]

        cohort_path = out_dir / "cohort.parquet"
        with atomic_path(cohort_path) as tmp:
            cohort_df.to_parquet(tmp, index=False)

        excl_path = out_dir / "exclusions.parquet"
        excl_cols = ["sample_id", "image_id", "subject_id", "global_run_id", "split", "source_sha256", "content_group_id", "exclusion_reason"]
        excl_out = excluded[excl_cols] if not excluded.empty else pd.DataFrame(columns=excl_cols)
        with atomic_path(excl_path) as tmp:
            excl_out.to_parquet(tmp, index=False)

        # Final readback verification via shared CohortStore.
        store = CohortStore.open(cohort_path, verify_headers=True)
        if len(store) != len(cohort_df):
            raise RuntimeError("CohortStore readback row count mismatch")

        versions = {}
        for pkg in ("torch", "numpy", "pandas", "pyarrow", "safetensors", "mne", "pillow", "diffusers", "transformers"):
            try:
                versions[pkg] = version(pkg)
            except PackageNotFoundError:
                pass

        receipt = {
            "schema": 1,
            "stage": "3e-cohort",
            "representation": representation,
            "subjects": subjects,
            "reserved_subject": reservation["reserved_subject"],
            "reserved_image_count": len(reservation["reserved_image_ids"]),
            "reserved_jpegs_hashed": len(reserved_hashes),
            "sub01_reused": {
                "manifest": {"path": str(Path(sub01_manifest).resolve()), "sha256": sub01_manifest_sha},
                "tokens": {"path": str(sub01_tok["path"]), "sha256": sub01_tok["sha256"], "layout": LAYOUT_FULL62},
                "grids": {"meta": existing_grids.meta, "files_sha256": existing_grids.file_hashes,
                          "reused_images": len(sub01_grid_ids.intersection(needed_dev_images))},
            },
            "downloads": {"eeg": eeg_download, "stimuli": stim_download},
            "published_csv_sha256": csv_hashes,
            "alignment_audits": alignment_audits,
            "selection": sel_stats,
            "ubm": {
                "repo": UBM_REPO,
                "revision": UBM_REVISION,
                "weights_sha256": UBM_WEIGHTS_SHA256,
                "subbatch": UBM_SUBBATCH,
                "full_channels": len(EXPECTED_NOD_CHANNELS_62),
                "stored_channels": list(PO19_CHANNELS),
                "shards": eeg_shard_proofs,
            },
            "visual": {
                "representation": representation,
                "meta": store.y_meta,
                "reused_images": reused_images,
                "shared_cohort": shared,
                "new_images": len(new_images),
                "weights_verified": rae_weights_meta,
                "shards": visual_shard_proofs,
            },
            "outputs": {
                "cohort_parquet": {"path": "cohort.parquet", "sha256": sha256_file(cohort_path), "rows": len(cohort_df)},
                "exclusions_parquet": {"path": "exclusions.parquet", "sha256": sha256_file(excl_path), "rows": len(excl_out)},
            },
            "source_code_sha256": source_code_hashes,
            "versions": versions,
            "elapsed_s": round(time.monotonic() - t0, 3),
            "peak_cuda_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0,
        }
        write_json(out_dir / "complete.json", receipt)
        return receipt


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nod-root", type=Path, required=True)
    p.add_argument("--sub01-manifest", type=Path, required=True)
    p.add_argument("--sub01-tokens", type=Path, required=True)
    p.add_argument("--base-grids", type=Path, default=None)
    p.add_argument("--large-dir", type=Path, default=None)
    p.add_argument("--reuse-visual-cohort", type=Path, help="Reuse checksummed image-only shards from a completed cohort")
    p.add_argument("--representation", choices=("base", "large"), required=True)
    p.add_argument("--reservation", type=Path, default=ROOT / "docs/evidence/recovery-reservation.json")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--subjects", default="sub-01,sub-02,sub-03", help="Comma-separated cohort subjects (sub-30 forbidden)")
    p.add_argument("--batch-size", type=int, default=8, help="RAE visual extraction batch size")
    p.add_argument("--workers", type=int, default=8, help="Parallel threads for S3 fetch and stimulus reads")
    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.workers < 1:
        parser.error("--batch-size and --workers must be positive")
    if not torch.cuda.is_available():
        parser.error("requires a CUDA GPU (run on RunPod pod, not local CPU)")
    if args.representation == "base" and args.base_grids is None:
        parser.error("--base-grids is required when --representation base")
    if args.representation == "large" and args.large_dir is None:
        parser.error("--large-dir is required when --representation large")
    subjects = parse_subjects(args.subjects)
    receipt = prepare_cohort(
        nod_root=args.nod_root,
        sub01_manifest=args.sub01_manifest,
        sub01_tokens=args.sub01_tokens,
        base_grids=args.base_grids,
        large_dir=args.large_dir,
        reuse_visual_cohort=args.reuse_visual_cohort,
        representation=args.representation,
        reservation_path=args.reservation,
        out_dir=args.out_dir,
        subjects=subjects,
        batch_size=args.batch_size,
        workers=args.workers,
        device="cuda",
    )
    print(
        f"cohort ready: {args.out_dir / 'cohort.parquet'} "
        f"(train={receipt['selection']['selected_train_trials']}, "
        f"val={receipt['selection']['selected_val_trials']}, "
        f"fixed_sub01_val={receipt['selection']['fixed_sub01_val_trials']})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
