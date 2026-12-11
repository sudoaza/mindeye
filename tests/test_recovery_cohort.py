from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import mne
import numpy as np
import pandas as pd
from PIL import Image
import pytest
from safetensors.torch import save_file as save_torch_file
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from mindseye.cache import digest, sha256_file, write_json
from mindseye.datasets.recovery_cohort import (
    COHORT_COLUMNS,
    EXPECTED_NOD_CHANNELS_62,
    LAYOUT_FULL62,
    LAYOUT_PO19,
    PO19_CHANNELS,
    UBM_REPO,
    UBM_REVISION,
    UBM_WEIGHTS_SHA256,
    CohortStore,
    cache_po19_run_shard,
    load_reservation,
    open_validated_grid_bank,
    select_cohort_rows,
    stimulus_content_digests,
    validate_sub01_manifest,
    validate_sub01_tokens,
)
from mindseye.generation.rae_backend import NATIVE_TRANSFORM
from mindseye.generation.recovery_rae import RELEASES, RecoveryRAE
import prepare_stage3e_cohort as cli


class _FakeRAEModule(torch.nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        self.bias = torch.nn.Parameter(torch.tensor(0.25), requires_grad=False)

    def encode(self, x: torch.Tensor):
        z = torch.nn.functional.adaptive_avg_pool2d(x[:, :1], 16) + self.bias
        return SimpleNamespace(latent=z.expand(-1, self.channels, -1, -1))


def _make_jpeg(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (24, 24)) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="JPEG", quality=95)
    return sha256_file(path)


def _make_montage_info(sfreq: float = 250.0) -> mne.Info:
    info = mne.create_info(list(EXPECTED_NOD_CHANNELS_62), sfreq=sfreq, ch_types="eeg")
    # Distinct meter-scale head coordinates on sphere radius 0.09 m.
    n = len(EXPECTED_NOD_CHANNELS_62)
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    z = np.linspace(-0.04, 0.07, n)
    r_xy = np.sqrt(np.maximum(0.09**2 - z**2, 1e-4))
    pos = {
        ch: np.array([r_xy[i] * np.cos(angles[i]), r_xy[i] * np.sin(angles[i]), z[i]], dtype=float)
        for i, ch in enumerate(EXPECTED_NOD_CHANNELS_62)
    }
    montage = mne.channels.make_dig_montage(ch_pos=pos, coord_frame="head")
    info.set_montage(montage)
    return info


def _build_synthetic_subject_nod(
    nod_root: Path,
    subject: str,
    run_image_ids: dict[int, list[str]],
    *,
    sfreq: float = 250.0,
) -> tuple[str, int, int]:
    """Create 32 clean FIFs, 32 BIDS TSVs, 1 concatenated epoch FIF, and 1 detailed CSV."""
    info = _make_montage_info(sfreq=sfreq)
    rng = np.random.default_rng(int(subject[-2:]) + 100)
    csv_rows = []
    epoch_list = []

    raw_dir = nod_root / "derivatives" / "preprocessed" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    for g in range(1, 33):
        ses = f"ImageNet{(g - 1) // 8 + 1:02d}"
        local = (g - 1) % 8 + 1
        prefix = f"{subject}_ses-{ses}_task-ImageNet_run-{local:02d}"
        imgs = run_image_ids[g]
        n_trials = len(imgs)
        # Spaced at 1.5s, 3.0s, ... with 1.5s trailing margin so every 1s window is valid & uncontaminated.
        onsets_s = np.array([1.5 * (i + 1) for i in range(n_trials)], dtype=float)
        n_times = int((onsets_s[-1] + 2.5) * sfreq)
        data = rng.normal(0.0, 1e-5, size=(len(EXPECTED_NOD_CHANNELS_62), n_times))
        raw = mne.io.RawArray(data, info.copy(), first_samp=0, verbose=False)
        raw.set_annotations(mne.Annotations(onset=onsets_s, duration=[0.5] * n_trials, description=["stim_on"] * n_trials))
        fif_path = raw_dir / f"{prefix}_eeg_clean.fif"
        raw.save(fif_path, overwrite=True, verbose=False)

        bids_path = nod_root / subject / f"ses-{ses}" / "eeg" / f"{prefix}_events.tsv"
        bids_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({
            "onset": onsets_s,
            "duration": [0.5] * n_trials,
            "trial_type": ["stim_on"] * n_trials,
            "image_id": imgs,
        }).to_csv(bids_path, sep="\t", index=False)

        events_arr = np.column_stack([np.round(onsets_s * sfreq).astype(int), np.zeros(n_trials, int), np.ones(n_trials, int)])
        meta_df = pd.DataFrame({
            "subject": [int(subject[4:])] * n_trials,
            "session": [ses] * n_trials,
            "run": [local] * n_trials,
            "task": ["ImageNet"] * n_trials,
            "event_name": ["stim_on"] * n_trials,
            "image_id": imgs,
        })
        ep = mne.Epochs(
            raw,
            events_arr,
            event_id={"stim_on": 1},
            tmin=-0.1,
            tmax=0.5,
            baseline=None,
            metadata=meta_df,
            preload=True,
            verbose=False,
        )
        epoch_list.append(ep)

        for img in imgs:
            csv_rows.append({
                "subject": int(subject[4:]),
                "session": ses,
                "run": local,
                "task": "ImageNet",
                "event_name": "stim_on",
                "image_id": img,
            })

    ep_all = mne.concatenate_epochs(epoch_list, add_offset=True, verbose=False)
    ep_path = nod_root / "derivatives" / "preprocessed" / "epochs" / f"{subject}_eeg_epo.fif"
    ep_path.parent.mkdir(parents=True, exist_ok=True)
    ep_all.save(ep_path, overwrite=True, verbose=False)

    csv_path = nod_root / "derivatives" / "detailed_events" / f"{subject}_events.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df_csv = pd.DataFrame(csv_rows)
    df_csv.to_csv(csv_path, index=False)

    for rel in ("dataset_description.json", "participants.tsv", "participants.json", "stimuli/metadata/class_info.tsv"):
        p = nod_root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            p.write_text("{}\n" if rel.endswith(".json") else "col\n1\n")

    return sha256_file(csv_path), len(df_csv), int(df_csv.image_id.nunique())


def _build_synthetic_sub01_caches(tmp_path: Path, nod_root: Path, representation: str):
    """Build synthetic sub-01 32-run manifest, full62 tokens, and Base or Large grid cache."""
    rows = []
    img_hashes: dict[str, str] = {}
    for g in range(1, 33):
        ses = f"ImageNet{(g - 1) // 8 + 1:02d}"
        local = (g - 1) % 8 + 1
        split = "train" if g <= 24 else ("val" if g <= 28 else "test")
        for t in range(2):
            img_id = f"n01000001_{g:02d}{t:02d}"
            color = ((g * 7 + t * 11) % 256, (g * 13 + t * 3) % 256, (g * 5 + t * 19) % 256)
            img_hashes[img_id] = _make_jpeg(nod_root / "stimuli" / "ImageNet" / f"{img_id}.JPEG", color)
            rows.append({
                "sample_id": f"sub-01_ses-{ses}_run{local:02d}_t{t:03d}",
                "subject_id": "sub-01",
                "session_id": f"ses-{ses}",
                "run_id": local,
                "global_run_id": g,
                "trial_index": t,
                "image_id": img_id,
                "split": split,
                "valid": True,
                "other_stimuli_count": 0,
            })

    manifest_df = pd.DataFrame(rows)
    manifest_path = tmp_path / "sub01_trials.parquet"
    manifest_df.to_parquet(manifest_path, index=False)
    manifest_sha = sha256_file(manifest_path)

    # Full 62-channel tokens [N, 62, 2, 768] in FP16 with deterministic signature per row & channel.
    sids = manifest_df.sample_id.tolist()
    n = len(sids)
    tok = torch.zeros((n, 62, 2, 768), dtype=torch.float16)
    for i in range(n):
        for c in range(62):
            tok[i, c, 0, :] = float(i + 1) * 0.01 + float(c) * 0.001
            tok[i, c, 1, :] = -float(i + 1) * 0.01 - float(c) * 0.001
    tokens_path = tmp_path / "sub01_tokens.safetensors"
    save_torch_file(
        {"tokens": tok},
        str(tokens_path),
        metadata={"sample_ids": json.dumps(sids), "channels": json.dumps(list(EXPECTED_NOD_CHANNELS_62))},
    )
    tokens_sha = sha256_file(tokens_path)

    model_id, revision, latent_shape, weights_sha = RELEASES[representation]
    dev_ids = sorted(manifest_df.loc[manifest_df.split.isin(("train", "val")), "image_id"].unique())
    all_ids = sorted(manifest_df.image_id.unique())

    base_grids = None
    large_dir = None
    base_sha = None
    large_ids_sha = None

    if representation == "base":
        grids = torch.stack([
            torch.full(latent_shape, float(i + 1) * 0.02, dtype=torch.float16) for i in range(len(all_ids))
        ])
        hashes = [img_hashes[i] for i in all_ids]
        base_grids = tmp_path / "sub01_base_grids.safetensors"
        save_torch_file(
            {"grids": grids},
            str(base_grids),
            metadata={
                "schema": "1",
                "model": model_id,
                "revision": revision,
                "native_transform": NATIVE_TRANSFORM,
                "image_ids": json.dumps(all_ids),
                "source_sha256": json.dumps(hashes),
                "source_hashes_sha256": digest(hashes),
            },
        )
        base_sha = sha256_file(base_grids)
    else:
        large_dir = tmp_path / "sub01_large_dev"
        large_dir.mkdir(parents=True)
        parts = []
        for start in range(0, len(dev_ids), 28):
            chunk_ids = dev_ids[start : start + 28]
            chunk_hashes = [img_hashes[i] for i in chunk_ids]
            grids = torch.stack([
                torch.full(latent_shape, float(start + k + 1) * 0.02, dtype=torch.float16)
                for k in range(len(chunk_ids))
            ])
            p = large_dir / f"part-{start:06d}.safetensors"
            save_torch_file(
                {"grids": grids},
                str(p),
                metadata={
                    "image_ids": json.dumps(chunk_ids),
                    "source_sha256": json.dumps(chunk_hashes),
                    "model": model_id,
                    "revision": revision,
                    "native_transform": NATIVE_TRANSFORM,
                    "context": "synthetic",
                },
            )
            proof = {"file": p.name, "sha256": sha256_file(p), "rows": len(chunk_ids)}
            write_json(p.with_suffix(".json"), proof)
            parts.append(proof)
        large_ids_sha = digest(dev_ids)
        write_json(large_dir / "oracle.json", {
            "release": revision,
            "model": model_id,
            "manifest": manifest_sha,
            "ids_sha256": large_ids_sha,
            "weights": {"sha256": weights_sha},
        })
        write_json(large_dir / "complete.json", {
            "release": revision,
            "manifest": manifest_sha,
            "ids_sha256": large_ids_sha,
            "parts": parts,
            "rows": len(dev_ids),
        })

    expected_digests = {
        "manifest": manifest_sha,
        "tokens": tokens_sha,
        "base_grids": base_sha,
        "large_manifest": manifest_sha,
        "large_ids": large_ids_sha,
    }
    return manifest_df, manifest_path, tokens_path, base_grids, large_dir, expected_digests, tok


def test_real_reservation_file_loads():
    res = load_reservation(ROOT / "docs/evidence/recovery-reservation.json")
    assert res["reserved_subject"] == "sub-30"
    assert len(res["reserved_image_ids"]) == 2000
    assert {"sub-01", "sub-02", "sub-03", "sub-30"} <= set(res["subjects"])


def test_cache_validation_rejects_bad_digests(tmp_path):
    nod_root = tmp_path / "nod"
    df, mp, tp, base_p, _, digs, _ = _build_synthetic_sub01_caches(tmp_path, nod_root, "base")
    validate_sub01_manifest(mp, expected_sha256=digs["manifest"])
    validate_sub01_tokens(tp, df, expected_sha256=digs["tokens"])
    open_validated_grid_bank("base", base_grids=base_p, expected_base_sha256=digs["base_grids"])

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_sub01_manifest(mp, expected_sha256="0" * 64)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_sub01_tokens(tp, df, expected_sha256="0" * 64)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        open_validated_grid_bank("base", base_grids=base_p, expected_base_sha256="0" * 64)


def test_large_cache_validation_rejects_tampering(tmp_path):
    nod_root = tmp_path / "nod"
    _, _, _, _, large_dir, digs, _ = _build_synthetic_sub01_caches(tmp_path, nod_root, "large")
    bank = open_validated_grid_bank(
        "large",
        large_dir=large_dir,
        expected_large_manifest_sha256=digs["large_manifest"],
        expected_large_ids_sha256=digs["large_ids"],
    )
    assert bank.meta["latent_shape"] == [1024, 16, 16]
    # Corrupt one byte of first shard and ensure rejection.
    part = sorted(large_dir.glob("part-*.safetensors"))[0]
    with part.open("r+b") as f:
        f.seek(-1, 2)
        f.write(b"\xff")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        open_validated_grid_bank(
            "large",
            large_dir=large_dir,
            expected_large_manifest_sha256=digs["large_manifest"],
            expected_large_ids_sha256=digs["large_ids"],
        )


def test_select_cohort_rows_prevents_all_leakage_and_preserves_sub01_val():
    reservation = {
        "reserved_subject": "sub-30",
        "reserved_image_ids": ["img_res_exact"],
        "subjects": {s: {"csv_sha256": "a" * 64} for s in ("sub-01", "sub-02", "sub-03", "sub-30")},
    }
    sub01 = pd.DataFrame([
        {"sample_id": "s1_tr1", "subject_id": "sub-01", "global_run_id": 1, "image_id": "img_s1_tr", "split": "train", "valid": True, "other_stimuli_count": 0},
        {"sample_id": "s1_va1", "subject_id": "sub-01", "global_run_id": 25, "image_id": "img_s1_va", "split": "val", "valid": True, "other_stimuli_count": 0},
        {"sample_id": "s1_te1", "subject_id": "sub-01", "global_run_id": 29, "image_id": "img_s1_te", "split": "test", "valid": True, "other_stimuli_count": 0},
    ])
    sub02 = pd.DataFrame([
        {"sample_id": "s2_clean", "subject_id": "sub-02", "global_run_id": 1, "image_id": "img_s2_clean", "split": "train", "valid": True, "other_stimuli_count": 0},
        {"sample_id": "s2_invalid", "subject_id": "sub-02", "global_run_id": 2, "image_id": "img_s2_inv", "split": "train", "valid": False, "other_stimuli_count": 0},
        {"sample_id": "s2_contam", "subject_id": "sub-02", "global_run_id": 3, "image_id": "img_s2_contam", "split": "train", "valid": True, "other_stimuli_count": 1},
        {"sample_id": "s2_res_id", "subject_id": "sub-02", "global_run_id": 4, "image_id": "img_res_exact", "split": "train", "valid": True, "other_stimuli_count": 0},
        {"sample_id": "s2_res_dup", "subject_id": "sub-02", "global_run_id": 5, "image_id": "img_res_byte_dup", "split": "train", "valid": True, "other_stimuli_count": 0},
        {"sample_id": "s2_test_dup", "subject_id": "sub-02", "global_run_id": 6, "image_id": "img_test_rgb_dup", "split": "train", "valid": True, "other_stimuli_count": 0},
        {"sample_id": "s2_val_leak", "subject_id": "sub-02", "global_run_id": 7, "image_id": "img_val_byte_dup", "split": "train", "valid": True, "other_stimuli_count": 0},
        {"sample_id": "s2_tr_dup", "subject_id": "sub-02", "global_run_id": 8, "image_id": "img_tr_dup_of_s1", "split": "train", "valid": True, "other_stimuli_count": 0},
        {"sample_id": "s2_val_dup", "subject_id": "sub-02", "global_run_id": 25, "image_id": "img_val_dup_of_s1", "split": "val", "valid": True, "other_stimuli_count": 0},
        {"sample_id": "s2_val_ok", "subject_id": "sub-02", "global_run_id": 26, "image_id": "img_s2_va_ok", "split": "val", "valid": True, "other_stimuli_count": 0},
        {"sample_id": "s2_te1", "subject_id": "sub-02", "global_run_id": 30, "image_id": "img_s2_te", "split": "test", "valid": True, "other_stimuli_count": 0},
    ])
    digests = {
        "img_s1_tr": ("1" * 64, "a" * 64),
        "img_s1_va": ("2" * 64, "b" * 64),
        "img_s1_te": ("3" * 64, "c" * 64),
        "img_s2_clean": ("4" * 64, "d" * 64),
        "img_s2_inv": ("5" * 64, "e" * 64),
        "img_s2_contam": ("6" * 64, "f" * 64),
        "img_res_exact": ("7" * 64, "0" * 64),
        "img_res_byte_dup": ("8" * 64, "9" * 64),
        "img_test_rgb_dup": ("9" * 64, "c" * 64),     # exact RGB duplicate of s1_te1!
        "img_val_byte_dup": ("2" * 64, "b" * 64),     # exact byte duplicate of s1_va1!
        "img_tr_dup_of_s1": ("1" * 64, "a" * 64),     # exact byte duplicate of s1_tr1!
        "img_val_dup_of_s1": ("2" * 64, "b" * 64),    # exact byte duplicate of s1_va1 in val!
        "img_s2_va_ok": ("a" * 64, "1" * 64),
        "img_s2_te": ("b" * 64, "2" * 64),
    }

    selected, excluded, stats = select_cohort_rows(
        [sub01, sub02],
        reservation=reservation,
        image_digests=digests,
        reserved_source_hashes={"8" * 64},
        keep_fixed_sub01_val=True,
    )
    assert set(selected.sample_id) == {"s1_tr1", "s1_va1", "s2_clean", "s2_val_ok"}
    assert stats["fixed_sub01_val_trials"] == 1
    assert stats["unextracted_test_rows"] == 2
    reasons = dict(zip(excluded.sample_id, excluded.exclusion_reason, strict=True))
    assert reasons == {
        "s2_invalid": "invalid_window",
        "s2_contam": "window_contamination",
        "s2_res_id": "reserved_image_or_duplicate",
        "s2_res_dup": "reserved_image_or_duplicate",
        "s2_test_dup": "test_run_exposure_or_duplicate",
        "s2_val_leak": "val_group_leakage",
        "s2_tr_dup": "duplicate_content_in_train",
        "s2_val_dup": "duplicate_content_in_val",
    }

    # sub-30 is strictly forbidden.
    bad = sub01.copy()
    bad["subject_id"] = "sub-30"
    with pytest.raises(ValueError, match="sub-30"):
        select_cohort_rows([bad], reservation=reservation, image_digests=digests)


def test_po19_run_shard_atomic_restart_and_corruption_detection(tmp_path):
    path = tmp_path / "eeg" / "sub-02" / "run-01.safetensors"
    calls = 0

    def _extract():
        nonlocal calls
        calls += 1
        return torch.arange(3 * 19 * 2 * 768, dtype=torch.float32).reshape(3, 19, 2, 768) * 1e-4

    ubm_meta = {"repo": UBM_REPO, "revision": UBM_REVISION, "weights_sha256": UBM_WEIGHTS_SHA256, "subbatch": 1}
    p1 = cache_po19_run_shard(
        path,
        sample_ids=["a", "b", "c"],
        source_channels=EXPECTED_NOD_CHANNELS_62,
        subject_id="sub-02",
        global_run_id=1,
        fif_sha256="a" * 64,
        window_sha256="b" * 64,
        ubm_meta=ubm_meta,
        context="ctx1",
        extract_fn=_extract,
    )
    assert calls == 1 and p1["reused"] is False

    # Verified restart does not re-extract.
    p2 = cache_po19_run_shard(
        path,
        sample_ids=["a", "b", "c"],
        source_channels=EXPECTED_NOD_CHANNELS_62,
        subject_id="sub-02",
        global_run_id=1,
        fif_sha256="a" * 64,
        window_sha256="b" * 64,
        ubm_meta=ubm_meta,
        context="ctx1",
        extract_fn=lambda: pytest.fail("should reuse verified shard"),
    )
    assert p2["reused"] is True and p2["sha256"] == p1["sha256"]

    # Changed FIF hash fails loudly.
    with pytest.raises(ValueError, match="incompatible"):
        cache_po19_run_shard(
            path,
            sample_ids=["a", "b", "c"],
            source_channels=EXPECTED_NOD_CHANNELS_62,
            subject_id="sub-02",
            global_run_id=1,
            fif_sha256="c" * 64,
            window_sha256="b" * 64,
            ubm_meta=ubm_meta,
            context="ctx1",
            extract_fn=_extract,
        )

    # Corrupted payload bytes fail checksum.
    with path.open("r+b") as f:
        f.seek(-1, 2)
        f.write(b"\xff")
    with pytest.raises(ValueError, match="checksum"):
        cache_po19_run_shard(
            path,
            sample_ids=["a", "b", "c"],
            source_channels=EXPECTED_NOD_CHANNELS_62,
            subject_id="sub-02",
            global_run_id=1,
            fif_sha256="a" * 64,
            window_sha256="b" * 64,
            ubm_meta=ubm_meta,
            context="ctx1",
            extract_fn=_extract,
        )


def test_missing_only_downloader_and_csv_hash_verification(tmp_path):
    keys = cli.expected_subject_eeg_keys("sub-02")
    assert len(keys) == 70
    assert "derivatives/preprocessed/epochs/sub-02_eeg_epo.fif" in keys
    assert "derivatives/detailed_events/sub-02_events.csv" in keys
    with pytest.raises(ValueError, match="sub-30"):
        cli.expected_subject_eeg_keys("sub-30")

    nod_root = tmp_path / "nod"
    # Pre-populate 68 files; leave 2 missing (1 FIF + 1 epoch).
    missing_set = {
        "derivatives/preprocessed/epochs/sub-02_eeg_epo.fif",
        "derivatives/preprocessed/raw/sub-02_ses-ImageNet01_task-ImageNet_run-01_eeg_clean.fif",
    }
    for rel in keys:
        if rel not in missing_set:
            p = nod_root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"ok")

    downloaded: list[str] = []

    def _fake_dl(rel_key: str, dest: Path, client=None):
        downloaded.append(rel_key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"fetched")

    res = cli.fetch_missing_subject_eeg(nod_root, ["sub-02"], workers=2, downloader=_fake_dl)
    assert set(downloaded) == missing_set
    assert res == {"requested": 70, "missing_before": 2, "downloaded": 2}

    reservation = {
        "reserved_subject": "sub-30",
        "reserved_image_ids": ["x"],
        "subjects": {
            "sub-01": {"csv_sha256": "0" * 64},
            "sub-02": {"csv_sha256": hashlib.sha256(b"wrong").hexdigest()},
            "sub-03": {"csv_sha256": "0" * 64},
            "sub-30": {"csv_sha256": "0" * 64},
        },
    }
    with pytest.raises(ValueError, match="CSV SHA-256 mismatch"):
        cli.verify_published_event_csvs(nod_root, ["sub-02"], reservation)


@pytest.mark.parametrize("representation", ["base", "large"])
def test_end_to_end_cohort_pipeline_reuse_restart_and_slice_loading(tmp_path, representation):
    nod_root = tmp_path / "nod"
    sub01_df, sub01_mp, sub01_tp, base_grids, large_dir, expected_digs, sub01_tok_tensor = (
        _build_synthetic_sub01_caches(tmp_path, nod_root, representation)
    )

    # Create synthetic sub-02 (32 runs x 2 trials = 64 trials) with unique stimuli + 1 byte-duplicate of sub-01 val!
    sub01_val_img = sub01_df.loc[sub01_df.split.eq("val"), "image_id"].iloc[0]
    sub01_val_jpeg_bytes = (nod_root / "stimuli" / "ImageNet" / f"{sub01_val_img}.JPEG").read_bytes()

    sub02_runs: dict[int, list[str]] = {}
    for g in range(1, 33):
        imgs = []
        for t in range(2):
            img_id = f"n02000002_{g:02d}{t:02d}"
            p = nod_root / "stimuli" / "ImageNet" / f"{img_id}.JPEG"
            if g == 1 and t == 0:
                # Intentional byte-duplicate of sub-01 val image inside sub-02 train run 1 -> must be excluded!
                p.write_bytes(sub01_val_jpeg_bytes)
            else:
                color = ((g * 11 + t * 29 + 50) % 256, (g * 3 + t * 17 + 90) % 256, (g * 19 + t * 7 + 20) % 256)
                _make_jpeg(p, color)
            imgs.append(img_id)
        sub02_runs[g] = imgs

    sub02_csv_sha, sub02_n, sub02_u = _build_synthetic_subject_nod(nod_root, "sub-02", sub02_runs)

    # Create a reserved sub-30 stimulus JPEG on disk as well.
    _make_jpeg(nod_root / "stimuli" / "ImageNet" / "n30000030_0001.JPEG", (12, 34, 56))
    reservation_path = tmp_path / "reservation.json"
    write_json(reservation_path, {
        "reserved_subject": "sub-30",
        "reserved_image_ids": ["n30000030_0001"],
        "subjects": {
            "sub-01": {"csv_sha256": "1" * 64, "runs": 32, "presentations": len(sub01_df), "image_ids": len(sub01_df)},
            "sub-02": {"csv_sha256": sub02_csv_sha, "runs": 32, "presentations": sub02_n, "image_ids": sub02_u},
            "sub-03": {"csv_sha256": "3" * 64, "runs": 32, "presentations": 0, "image_ids": 0},
            "sub-30": {"csv_sha256": "4" * 64, "runs": 16, "presentations": 1, "image_ids": 1},
        },
    })

    # Track calls to UBM & RAE factories to verify reuse + zero test-run extraction.
    ubm_calls: list[tuple[str, int]] = []
    reset_calls = 0

    class _FakeUBM:
        def __init__(self):
            self.revision = UBM_REVISION
            self.width = 768
            self.last_input = {}

        def encode(self, fif_path: Path, starts: list[float], duration: float):
            assert duration == 1.0
            ubm_calls.append((fif_path.name, len(starts)))
            # Produce full 62 channels x 2 time patches x 768 width with channel-indexed signature.
            n = len(starts)
            toks = torch.zeros((n, 62, 2, 768), dtype=torch.float32)
            for i, s in enumerate(starts):
                for c in range(62):
                    toks[i, c, 0, :] = s * 0.1 + c * 0.01
                    toks[i, c, 1, :] = -(s * 0.1 + c * 0.01)
            self.last_input = {"channels": list(EXPECTED_NOD_CHANNELS_62)}
            flat = toks.reshape(n, 62 * 2, 768)
            return flat, flat.mean(1)

    def _ubm_factory(_dev):
        def _reset():
            nonlocal reset_calls
            reset_calls += 1
        return _FakeUBM(), _reset, {"repo": UBM_REPO, "revision": UBM_REVISION, "weights_sha256": UBM_WEIGHTS_SHA256, "subbatch": 1}

    rae_calls: list[str] = []

    def _rae_factory(rep: str, dev: str):
        assert rep == representation
        rae_calls.append(rep)
        be = RecoveryRAE(rep, device="cpu")
        be.model = _FakeRAEModule(be.latent_shape[0])
        return be, {"sha256": be.weights_sha256, "verified_checkpoint_tensors": 1}

    out_dir = tmp_path / f"cohort_{representation}"
    receipt = cli.prepare_cohort(
        nod_root=nod_root,
        sub01_manifest=sub01_mp,
        sub01_tokens=sub01_tp,
        base_grids=base_grids,
        large_dir=large_dir,
        representation=representation,
        reservation_path=reservation_path,
        out_dir=out_dir,
        subjects=["sub-01", "sub-02"],
        batch_size=4,
        workers=2,
        visual_shard_size=16,
        device="cpu",
        downloader=lambda *a, **kw: pytest.fail("no downloads expected when all files exist"),
        ubm_factory=_ubm_factory,
        rae_factory=_rae_factory,
        expected_sub01_digests=expected_digs,
    )

    # Verify sub-01 was NOT re-extracted; only sub-02 train/val runs (28 runs, never 29..32) extracted.
    assert len(ubm_calls) == 28
    assert reset_calls == 28
    assert all(name.startswith("sub-02_") for name, _ in ubm_calls)
    assert all("ImageNet04_task-ImageNet_run-05" not in name for name, _ in ubm_calls)
    assert rae_calls == [representation]
    assert receipt["visual"]["reused_images"] == 56  # all 28*2 sub-01 dev images reused!
    assert receipt["visual"]["new_images"] == 55     # 56 sub-02 dev images minus 1 leaked val duplicate!
    assert receipt["selection"]["excluded_dev_counts"] == {"val_group_leakage": 1}
    assert receipt["selection"]["fixed_sub01_val_trials"] == 8  # 4 val runs x 2 trials
    # A corrected EEG recipe must be able to reuse every existing image tensor
    # without inheriting the older subject features or selecting rows from its split.
    from mindseye.datasets.recovery_cohort import GridIndex, extend_from_visual_receipt
    visual_contract = dict(receipt["visual"]["meta"])
    shared = GridIndex(representation, {}, visual_contract, {})
    assert extend_from_visual_receipt(shared, out_dir)["verified_rows"] == 55
    assert len(shared.locations) == 55
    assert all(e.path.is_relative_to(out_dir / "visual") for e in shared.locations.values())

    # Check cohort parquet schema & invariants.
    df_out = pd.read_parquet(out_dir / "cohort.parquet")
    assert list(df_out.columns) == list(COHORT_COLUMNS)
    assert set(df_out.split) == {"train", "val"}
    assert df_out.global_run_id.max() == 28
    assert set(df_out.loc[df_out.subject_id == "sub-01", "x_channel_layout"]) == {LAYOUT_FULL62}
    assert set(df_out.loc[df_out.subject_id == "sub-02", "x_channel_layout"]) == {LAYOUT_PO19}
    assert not (df_out.image_id == "n02000002_0100").any()  # leaked val byte-duplicate excluded!

    # Verify CohortStore slice loading across mixed full62 + po19 layouts & visual shards!
    store = CohortStore.open(out_dir / "cohort.parquet", verify_headers=True)
    assert store.latent_shape == RELEASES[representation][2]
    fixed_val_idx = store.subset(fixed_sub01_val=True)
    assert len(fixed_val_idx) == 8

    # Mixed slice containing both sub-01 (full62) and sub-02 (po19) in non-sorted order with duplicates.
    s1_idx = store.subset(subjects=["sub-01"], split="train")[:3]
    s2_idx = store.subset(subjects=["sub-02"], split="train")[:3]
    mixed = np.array([s2_idx[2], s1_idx[0], s2_idx[0], s1_idx[0], s1_idx[2]], dtype=np.int64)
    x_mixed = store.load_x(mixed, flat=False, dtype=torch.float32, chunk_size=2)
    y_mixed = store.load_y(mixed, dtype=torch.float32, chunk_size=2)
    assert x_mixed.shape == (5, 19, 2, 768)
    assert y_mixed.shape == (5, *RELEASES[representation][2])
    torch.testing.assert_close(x_mixed[1], x_mixed[3])
    torch.testing.assert_close(y_mixed[1], y_mixed[3])

    # Verify exact numeric alignment of PO19 slice from sub-01 full62 tokens!
    po19_idx = [EXPECTED_NOD_CHANNELS_62.index(ch) for ch in PO19_CHANNELS]
    row0 = int(store.frame.iloc[s1_idx[0]].x_row)
    torch.testing.assert_close(x_mixed[1], sub01_tok_tensor[row0, po19_idx].float(), atol=1e-4, rtol=1e-4)

    # Verify flat streaming batches cover all requested indices without dropping or mutating.
    seen_batches = []
    for b_idx, xb, yb in store.iter_batches(mixed, batch_size=2, shuffle=True, seed=13, flat_x=True):
        assert xb.shape == (len(b_idx), 19 * 2 * 768)
        assert yb.shape == (len(b_idx), *RELEASES[representation][2])
        seen_batches.extend(b_idx.tolist())
    assert sorted(seen_batches) == sorted(mixed.tolist())

    # Verified restart: ZERO UBM or RAE factory calls needed when all shards exist!
    receipt2 = cli.prepare_cohort(
        nod_root=nod_root,
        sub01_manifest=sub01_mp,
        sub01_tokens=sub01_tp,
        base_grids=base_grids,
        large_dir=large_dir,
        representation=representation,
        reservation_path=reservation_path,
        out_dir=out_dir,
        subjects=["sub-01", "sub-02"],
        batch_size=4,
        workers=2,
        visual_shard_size=16,
        device="cpu",
        downloader=lambda *a, **kw: pytest.fail("no downloads expected on restart"),
        ubm_factory=lambda *a, **kw: pytest.fail("UBM must not reload when all shards are cached"),
        rae_factory=lambda *a, **kw: pytest.fail("RAE must not reload when all visual shards are cached"),
        expected_sub01_digests=expected_digs,
    )
    assert receipt2["outputs"]["cohort_parquet"]["sha256"] == receipt["outputs"]["cohort_parquet"]["sha256"]
    assert all(s["reused"] for s in receipt2["ubm"]["shards"])
    assert all(s["reused"] for s in receipt2["visual"]["shards"])


def test_cli_flags_and_cuda_guard(monkeypatch):
    parser = cli.build_parser()
    args = parser.parse_args([
        "--nod-root", "/data/nod",
        "--sub01-manifest", "/out/trials.parquet",
        "--sub01-tokens", "/out/sub01_tokens.safetensors",
        "--base-grids", "/out/base.safetensors",
        "--large-dir", "/out/large_dev",
        "--representation", "large",
        "--reservation", "docs/evidence/recovery-reservation.json",
        "--out-dir", "/out/stage3e",
    ])
    assert args.representation == "large"
    assert cli.parse_subjects(args.subjects) == ["sub-01", "sub-02", "sub-03"]
    with pytest.raises(ValueError, match="sub-30"):
        cli.parse_subjects("sub-01,sub-02,sub-30")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit) as exc:
        cli.main([
            "--nod-root", "/data/nod",
            "--sub01-manifest", "/out/trials.parquet",
            "--sub01-tokens", "/out/sub01_tokens.safetensors",
            "--large-dir", "/out/large_dev",
            "--representation", "large",
            "--out-dir", "/out/stage3e",
        ])
    assert exc.value.code == 2
