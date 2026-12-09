"""Fast offline tests for pod_check.py inventory and resumable S3 catch-up."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from safetensors.numpy import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import pod_check as pc  # noqa: E402
from mindseye.generation.pooled_bank import NOD_INVENTORY_SHA256  # noqa: E402
from mindseye.generation.rae_backend import MODEL_REVISION  # noqa: E402


def _write_nonempty(path: Path, data: bytes = b"ok") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def test_parse_runs_and_session_mapping():
    assert pc.parse_runs("1-3,9,16") == [1, 2, 3, 9, 16]
    assert pc.global_run_to_session_run(1) == ("ImageNet01", 1)
    assert pc.global_run_to_session_run(8) == ("ImageNet01", 8)
    assert pc.global_run_to_session_run(9) == ("ImageNet02", 1)
    assert pc.global_run_to_session_run(32) == ("ImageNet04", 8)


def test_check_reports_missing_and_zero_byte_stimuli(tmp_path):
    nod = tmp_path / "nod"
    cand = tmp_path / "candidates.txt"
    cand.write_text("n00000001_1\nn00000001_2\nn00000001_3\n")

    # Populate run 1 FIF & events.tsv, events.csv, and 1 valid + 1 zero-byte JPEG
    keys = pc.expected_nod_eeg_keys("sub-01", [1, 2])
    _write_nonempty(nod / keys["fifs"][0][1])
    _write_nonempty(nod / keys["events_tsv"][0][1])
    _write_nonempty(nod / keys["detailed_events"][0], b"h\nr1\nr2\n")
    _write_nonempty(nod / "stimuli/ImageNet/n00000001_1.JPEG", b"jpg")
    _write_nonempty(nod / "stimuli/ImageNet/n00000001_2.JPEG", b"")  # zero byte
    _write_nonempty(nod / "stimuli/ImageNet/extra.JPEG", b"extra")

    res = pc.check_nod_raw(nod, "sub-01", [1, 2], cand)
    assert res["fifs_present"] == 1
    assert res["missing_fif_runs"] == [2]
    assert res["events_tsv_present"] == 1
    assert res["missing_events_tsv_runs"] == [2]
    assert res["detailed_events_present"] is True
    assert res["detailed_events_rows"] == 2
    assert res["stimuli_expected"] == 3
    assert res["stimuli_present"] == 1
    assert res["stimuli_missing"] == 2
    assert res["stimuli_zero_byte"] == 1
    assert res["stimuli_extra"] == 1
    assert res["stimuli_complete"] is False


def test_check_cli_strict_exit_code_and_json(tmp_path, capsys):
    cand = tmp_path / "cands.txt"
    cand.write_text("n00000001_1\n")
    rc = pc.main([
        "check",
        "--nod-root", str(tmp_path / "nod"),
        "--baseline", str(tmp_path / "base"),
        "--run-dir", str(tmp_path / "runs"),
        "--merged-eeg", str(tmp_path / "merged"),
        "--bank", str(tmp_path / "bank.safetensors"),
        "--candidates", str(cand),
        "--runs", "1-2",
        "--json",
        "--strict",
    ])
    assert rc == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["ready_to_score"] is False
    assert "transfer_baseline" in payload["steps_needed"]
    assert "sync_nod_eeg" in payload["steps_needed"]
    assert "sync_nod_stimuli" in payload["steps_needed"]


def test_check_stage2_artifacts_complete_headers(tmp_path):
    # Build minimal valid baseline + run-02 + merged + retrieval lock/gate
    base = tmp_path / "base"
    base.mkdir()
    (base / "bundle.json").write_text(json.dumps({"ok": True}))
    (base / "index.json").write_text(json.dumps({
        "shards": [{"path": "s1"}],
        "rows": [{"sample_id": "s1", "global_run_id": 1}],
    }))
    run_dir = tmp_path / "runs"
    r2 = run_dir / "run-02"
    r2.mkdir(parents=True)
    (r2 / "bundle.json").write_text(json.dumps({"ok": True}))
    (r2 / "index.json").write_text(json.dumps({
        "shards": [{"path": "s2"}],
        "rows": [{"sample_id": "s2", "global_run_id": 2}],
    }))

    merged = tmp_path / "merged"
    merged.mkdir()
    pd.DataFrame({"sample_id": ["s1", "s2"], "global_run_id": [1, 2]}).to_parquet(merged / "trials.parquet")
    save_file(
        {"pooled": np.zeros((2, 768), dtype=np.float32)},
        str(merged / "features.safetensors"),
        metadata={"sample_ids": json.dumps(["s1", "s2"])},
    )
    (merged / "index.json").write_text(json.dumps({"shards": [{"path": "s1"}, {"path": "s2"}]}))
    (merged / "stage2-retrieval/validation").mkdir(parents=True)
    (merged / "stage2-retrieval/validation/lock.json").write_text("{}")
    (merged / "stage2-retrieval/test").mkdir(parents=True)
    (merged / "stage2-retrieval/test/claim.json").write_text("{}")
    (merged / "stage2-retrieval/test/gate.json").write_text(
        json.dumps({"passed": True, "metrics": {"delta_mrr_real_minus_shuffled": 0.02}})
    )

    bank = tmp_path / "bank.safetensors"
    save_file(
        {
            "global": np.zeros((2, 768), dtype=np.float32),
            "unit": np.zeros((2, 768), dtype=np.float32),
        },
        str(bank),
        metadata={
            "inventory_sha256": NOD_INVENTORY_SHA256,
            "provenance": json.dumps({"revision": MODEL_REVISION, "mode": "fresh"}),
        },
    )

    s2 = pc.check_stage2_artifacts(
        baseline=base,
        run_dir=run_dir,
        merged_eeg=merged,
        bank=bank,
        legacy_bank=None,
        requested_runs=[1, 2],
    )
    assert s2["baseline"]["present"] is True
    assert s2["run_packs"]["all_runs_covered"] is True
    assert s2["merged_eeg"]["complete"] is True
    assert s2["merged_eeg"]["rows"] == 2
    assert s2["bank"]["present"] is True
    # Only 2 rows instead of 67,000, so full-bank header check must reject it
    assert s2["bank"]["valid_header"] is False
    assert s2["retrieval"]["validation_locked"] is True
    assert s2["retrieval"]["test_completed"] is True
    assert s2["retrieval"]["gate_passed"] is True
    assert s2["retrieval"]["delta_mrr"] == pytest.approx(0.02)


def test_sync_nod_skips_existing_and_downloads_missing(tmp_path):
    nod = tmp_path / "nod"
    cand = tmp_path / "cands.txt"
    cand.write_text("n00000001_1\nn00000001_2\n")
    _write_nonempty(nod / "stimuli/ImageNet/n00000001_1.JPEG", b"already")
    _write_nonempty(nod / "stimuli/ImageNet/n00000001_2.JPEG", b"")  # zero byte -> must re-download

    missing = pc.collect_missing_s3_keys(nod, "sub-01", [1], cand, "stimuli")
    assert missing == ["stimuli/ImageNet/n00000001_2.JPEG"]

    downloaded_keys = []

    def fake_downloader(rel_key, dest, client=None):
        downloaded_keys.append(rel_key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"fresh_bytes")

    args = pc.build_parser().parse_args([
        "sync-nod",
        "--nod-root", str(nod),
        "--candidates", str(cand),
        "--runs", "1",
        "--scope", "stimuli",
        "--workers", "2",
    ])
    res = pc.run_sync_nod(args, downloader=fake_downloader)
    assert res["missing_before"] == 1
    assert res["downloaded"] == 1
    assert res["failed"] == []
    assert downloaded_keys == ["stimuli/ImageNet/n00000001_2.JPEG"]
    assert (nod / "stimuli/ImageNet/n00000001_2.JPEG").read_bytes() == b"fresh_bytes"
