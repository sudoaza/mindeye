"""Synthetic offline end-to-end integration test across all three Stage 2 workstreams.

Exercises real module/CLI contracts without real weights, downloads, or GPU:
1. Portable EEG baseline (runs 1-8 CPU) + extension bundles (runs 9-32 CUDA) -> merge CLI.
2. Visual target pooled bank build (80 unique NOD-format candidates: 64 trial + 16 distractors).
3. Locked ridge retrieval CLI: validate -> lock verification -> one-shot test -> second-test rejection.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ubm_stage2_eeg as eeg_cli
from mindseye import portable_eeg as pe
from mindseye.cache import cache_run, digest, sha256_file, write_json
from mindseye.generation import pooled_bank as pb

_SPEC = importlib.util.spec_from_file_location("score_ubm_retrieval", ROOT / "scripts/score_ubm_retrieval.py")
retrieval_cli = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(retrieval_cli)


def _color_for(index: int) -> tuple[int, int, int]:
    return ((index // 25) * 60 + 15, ((index // 5) % 5) * 50 + 20, (index % 5) * 50 + 20)


def _index_from_image(image: Image.Image) -> int:
    r, g, b = image.getpixel((0, 0))
    return round((r - 15) / 60) * 25 + round((g - 20) / 50) * 5 + round((b - 20) / 50)


class _SyntheticRaeEncoder:
    model_id = pb.MODEL_ID
    revision = pb.MODEL_REVISION
    device = "cpu"

    def __init__(self, targets: np.ndarray):
        self._targets = targets

    def extract_rae_latent(self, images):
        idxs = [_index_from_image(im) for im in images]
        g = torch.from_numpy(self._targets[idxs].copy())
        return {"global": g, "unit": g / g.norm(dim=1, keepdim=True)}


def _build_stage1_runs(dest: Path, zero: Path, nod: Path, runs: list[int], device: str,
                       model: dict, image_ids: list[str], eeg_vectors: np.ndarray):
    dest.mkdir(parents=True, exist_ok=True)
    rows_data, shards, index_rows, audit_runs = [], [], [], []
    sources = {str(nod / "sub-01_events.csv"): "e" * 64}
    for run in runs:
        trial_idxs = [2 * (run - 1), 2 * (run - 1) + 1]
        ids = [f"sub-01_run{run:02d}_t{k:03d}" for k in range(2)]
        imgs = [image_ids[i] for i in trial_idxs]
        fif = str(nod / f"run-{run:02d}.fif")
        fif_sha = hashlib.sha256(f"fif-{run}".encode()).hexdigest()
        sources[fif] = fif_sha
        starts = [1.0, 2.0]
        split = "train" if run <= 24 else ("val" if run <= 28 else "test")
        for k, (sid, img, start) in enumerate(zip(ids, imgs, starts, strict=True)):
            rows_data.append({
                "sample_id": sid, "subject_id": "sub-01", "global_run_id": run,
                "trial_index": k, "image_id": img,
                "stimulus_path": str(nod / f"stimuli/ImageNet/{img}.JPEG"),
                "fif_path": fif, "window_start_s": start, "window_duration_s": 1.0,
                "split": split, "valid": True,
            })
        prov = {
            "schema": 1, "model": model, "device": device, "fif_sha256": fif_sha,
            "geometry_sha256": "g" * 64, "window_sha256": digest(list(zip(ids, starts))),
            "duration_s": 1.0, "pooling": "mean",
        }
        shard_path = dest / "features" / f"sub-01_run-{run:02d}.safetensors"
        values = np.ascontiguousarray(eeg_vectors[trial_idxs], dtype=np.float32)
        meta, _ = cache_run(shard_path, prov, ids, lambda v=values: (v, {}))
        fp = digest(prov)
        shards.append({**meta, "path": str(shard_path), "sha256": sha256_file(shard_path),
                       "fingerprint": fp, "shape": [2, 768], "dtype": "float32", "reused": False})
        index_rows.extend({"sample_id": sid, "shard": str(shard_path), "row": k, "fingerprint": fp}
                          for k, sid in enumerate(ids))
        audit_runs.append({"subject_id": "sub-01", "global_run_id": run, "n_trials": 2,
                           "identity_sources": ["epochs"]})
    frame = pd.DataFrame(rows_data)
    frame.to_parquet(dest / "trials.parquet", index=False)
    manifest_sha = sha256_file(dest / "trials.parquet")
    write_json(dest / "index.json", {"schema": 1, "manifest_path": str(dest / "trials.parquet"),
               "manifest_sha256": manifest_sha, "shards": shards, "rows": index_rows})
    write_json(dest / "gate.json", {
        "passed": True, "stage": 1, "samples": len(frame), "runs": len(runs),
        "requested_runs": runs, "device": device,
        "preflight_sha256": sha256_file(zero / "preflight.json"),
        "index_sha256": sha256_file(dest / "index.json"), "manifest_sha256": manifest_sha,
    })
    write_json(dest / "alignment_audit.json", {"source_sha256": sources, "runs": audit_runs})
    write_json(dest / "data_manifest_hash.json", {"sha256": manifest_sha, "rows": len(frame),
                                                 "valid_rows": len(frame)})
    for name in ("model_revisions.json", "config.resolved.yaml"):
        shutil.copyfile(zero / name, dest / name)


def test_stage2_full_pipeline_merge_bank_validate_lock_and_oneshot_test(tmp_path, monkeypatch):
    rng = np.random.default_rng(7)
    n_candidates, n_trials, rank = 80, 64, 8
    image_ids = [f"n12345678_{i:03d}" for i in range(n_candidates)]

    # Low-rank linearly decodable synthetic EEG -> RAE target mapping.
    z = rng.standard_normal((n_candidates, rank))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    proj_eeg, _ = np.linalg.qr(rng.standard_normal((768, rank)))
    proj_rae, _ = np.linalg.qr(rng.standard_normal((768, rank)))
    targets = (z @ proj_rae.T).astype(np.float32)
    eeg = (z[:n_trials] @ proj_eeg.T + 0.01 * rng.standard_normal((n_trials, 768))).astype(np.float32)

    # 1. Workstream 1: synthetic closed baseline (runs 1-8 CPU) + CUDA extensions (runs 9-32) -> merge CLI.
    zero = tmp_path / "stage0"
    zero.mkdir()
    local_nod = tmp_path / "local-nod"
    local_nod.mkdir()
    pod_nod = tmp_path / "pod-nod"
    pod_nod.mkdir()

    cpu_model = {
        "size": "base", "revision": retrieval_cli.UBM_REVISION,
        "weights_sha256": retrieval_cli.UBM_WEIGHTS,
        "packages": {"torch": "2.10.0+cpu"},
    }
    cuda_model = {**cpu_model, "packages": {"torch": "2.10.0+cu128"}}
    write_json(zero / "preflight.json", {
        "passed": True, "inventory": {"nod_root": str(local_nod)},
        "ubm": {"revision": retrieval_cli.UBM_REVISION, "weights": {"sha256": retrieval_cli.UBM_WEIGHTS}},
        "rae": {"revision": pb.MODEL_REVISION},
    })
    write_json(zero / "gate.json", {"passed": True, "stage": 0})
    write_json(zero / "model_revisions.json", {"ubm": retrieval_cli.UBM_REVISION, "rae": pb.MODEL_REVISION})
    write_json(zero / "config.resolved.yaml", {"ubm": {"size": "base", "duration_s": 1.0}, "paths": {}})

    stage1_src = tmp_path / "stage1-cpu"
    _build_stage1_runs(stage1_src, zero, local_nod, list(range(1, 9)), "cpu", cpu_model, image_ids, eeg)
    records = {f"{d}/{n}": sha256_file(p / n)
               for d, p, names in (("stage0", zero, pe.STAGE0), ("stage1", stage1_src, pe.STAGE1))
               for n in names}
    monkeypatch.setattr(pe, "BASE_RECORDS_SHA", digest(records))
    monkeypatch.setattr(pe, "GATE_SHA", (sha256_file(zero / "gate.json"), sha256_file(stage1_src / "gate.json")))

    baseline_dir = tmp_path / "portable-baseline"
    pe.package(baseline_dir, zero, stage1_src, stage1_src / "features")
    base = pe.verify(baseline_dir)

    first_shard = base.index["shards"][0]
    first_ids = [r["sample_id"] for r in sorted(
        (r for r in base.index["rows"] if r["shard"] == first_shard["path"]), key=lambda r: r["row"])[:4]]
    fixture_report = {
        "passed": True, "baseline": base.identity, "device": "cuda:0", "cpu_device": "cpu",
        "geometry_sha256": first_shard["provenance"]["geometry_sha256"],
        "fif_sha256": first_shard["provenance"]["fif_sha256"],
        "sample_ids": first_ids, "shard_sha256": first_shard["sha256"],
        "rtol": pe.RTOL, "atol": pe.ATOL, "max_abs": 1e-6, "model": cuda_model,
    }

    run_dir = tmp_path / "cuda-runs"
    packs = [base]
    for run in range(9, 33):
        work = tmp_path / f"work-run-{run:02d}"
        _build_stage1_runs(work, zero, pod_nod, [run], "cuda:0", cuda_model, image_ids, eeg)
        dest = run_dir / f"run-{run:02d}"
        pe.package(dest, zero, work, work / "features", prior=packs, fixture=fixture_report, nod_root=pod_nod)
        packs.append(pe.verify(dest, base))

    merged_dir = tmp_path / "merged-eeg"
    merge_summary = eeg_cli.main([
        "merge", "--baseline", str(baseline_dir), "--run-dir", str(run_dir), "--output", str(merged_dir),
    ])
    assert merge_summary == {"baseline": base.identity, "valid_rows": n_trials, "runs": list(range(1, 33))}
    assert (merged_dir / "trials.parquet").is_file()
    assert (merged_dir / "features.safetensors").is_file()
    assert (merged_dir / "index.json").is_file()

    # 2. Workstream 2: synthetic pooled target bank covering all 80 unique candidates.
    img_dir = tmp_path / "stimuli"
    img_dir.mkdir()
    for i, ident in enumerate(image_ids):
        Image.new("RGB", (4, 4), _color_for(i)).save(img_dir / f"{ident}.JPEG", quality=100)
    class_info = tmp_path / "class_info.tsv"
    class_info.write_text("image_id\timage_path\n" + "".join(
        f"{ident}\t../ImageNet/{ident}.JPEG\n" for ident in reversed(image_ids)))
    declared = pb.declared_ids(class_info)
    assert declared == image_ids
    inv_sha = hashlib.sha256(pb.inventory_bytes(declared)).hexdigest()
    monkeypatch.setattr(pb, "NOD_INVENTORY_SHA256", inv_sha)

    bank_path = tmp_path / "pooled_bank.safetensors"
    bank_report = pb.prepare_bank(declared, img_dir, bank_path, _SyntheticRaeEncoder(targets), batch_size=16)
    assert bank_report["mode"] == "fresh" and bank_report["candidate_count"] == n_candidates
    assert bank_report["inventory_sha256"] == inv_sha

    # 3. Workstream 3: ridge retrieval validate -> lock check -> one-shot test -> reject second test.
    config_path = ROOT / "configs/ubm_nod.yaml"
    common_args = [
        "--manifest", str(merged_dir / "trials.parquet"),
        "--features", str(merged_dir / "features.safetensors"),
        "--bank", str(bank_path),
        "--config", str(config_path),
    ]
    assert retrieval_cli.main(["validate", *common_args]) == 0

    stage2_root = merged_dir / "stage2-retrieval"
    val_dir = stage2_root / "validation"
    val_gate = json.loads((val_dir / "gate.json").read_text())
    assert val_gate["split"] == "val" and val_gate["stage2_passed"] is None
    assert val_gate["candidates"] == n_candidates and val_gate["queries"] == 8 and val_gate["heldout_runs"] == 4
    assert not (stage2_root / "test").exists()

    # Second validate is rejected without overwriting frozen validation lock.
    with pytest.raises(FileExistsError):
        retrieval_cli.main(["validate", *common_args])

    # Tampered validation lock rejects test before claiming test/.
    lock_path = val_dir / "lock.json"
    saved_lock = lock_path.read_bytes()
    tampered = json.loads(saved_lock)
    tampered["inputs"]["bank"] = "0" * 64
    lock_path.write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="lock mismatch"):
        retrieval_cli.main(["test", *common_args])
    assert not (stage2_root / "test").exists()
    lock_path.write_bytes(saved_lock)

    # First test attempt consumes the lock and passes the Stage 2 gate.
    assert retrieval_cli.main(["test", *common_args]) == 0
    test_dir = stage2_root / "test"
    claim_bytes = (test_dir / "claim.json").read_bytes()
    gate_bytes = (test_dir / "gate.json").read_bytes()
    test_gate = json.loads(gate_bytes)
    assert test_gate["split"] == "test" and test_gate["stage2_passed"] is True
    assert test_gate["candidates"] == n_candidates and test_gate["queries"] == 8 and test_gate["heldout_runs"] == 4
    assert all(test_gate["checks"].values())
    assert test_gate["real_minus_shuffled"]["delta_mrr"] > 0.005
    assert test_gate["real_minus_shuffled"]["lower"] > 0

    # Second test attempt is rejected immediately and preserves existing test evidence byte-for-byte.
    with pytest.raises(FileExistsError):
        retrieval_cli.main(["test", *common_args])
    assert (test_dir / "claim.json").read_bytes() == claim_bytes
    assert (test_dir / "gate.json").read_bytes() == gate_bytes
