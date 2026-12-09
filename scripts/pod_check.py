"""Fast pod environment, NOD data, and Stage 2 artifact inventory + resumable S3 catch-up.

Designed to run in ~1-2 seconds on a freshly started RunPod pod (no model loading,
no full-file hashing of 67k images) so you immediately see what is already on the
persistent volume and what needs to be downloaded or generated.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

S3_BUCKET = "openneuro.org"
S3_PREFIX = "ds005811"
S3_HTTPS_BASE = f"https://s3.amazonaws.com/{S3_BUCKET}/{S3_PREFIX}"
RUNS_PER_SESSION = 8
REQUIRED_PACKAGES = ("torch", "universal_brain", "diffusers", "safetensors", "mne", "pyarrow", "mindseye")


def parse_runs(value: str) -> list[int]:
    runs: set[int] = set()
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            start, end = int(start_s), int(end_s)
            if start > end or start < 1:
                raise argparse.ArgumentTypeError(f"Invalid run range: {part}")
            runs.update(range(start, end + 1))
        else:
            run = int(part)
            if run < 1:
                raise argparse.ArgumentTypeError(f"Run must be >= 1: {part}")
            runs.add(run)
    if not runs:
        raise argparse.ArgumentTypeError("At least one run is required")
    return sorted(runs)


def global_run_to_session_run(run: int, base_session: str = "ImageNet") -> tuple[str, int]:
    session_idx = ((run - 1) // RUNS_PER_SESSION) + 1
    local_run = ((run - 1) % RUNS_PER_SESSION) + 1
    return f"{base_session}{session_idx:02d}", local_run


def expected_nod_eeg_keys(subject: str, runs: list[int]) -> dict[str, list[tuple[int, str]] | list[str]]:
    fifs: list[tuple[int, str]] = []
    events_tsv: list[tuple[int, str]] = []
    for run in runs:
        ses, local_run = global_run_to_session_run(run)
        fifs.append((
            run,
            f"derivatives/preprocessed/raw/{subject}_ses-{ses}_task-ImageNet_run-{local_run:02d}_eeg_clean.fif",
        ))
        events_tsv.append((
            run,
            f"{subject}/ses-{ses}/eeg/{subject}_ses-{ses}_task-ImageNet_run-{local_run:02d}_events.tsv",
        ))
    detailed_events = [f"derivatives/detailed_events/{subject}_events.csv"]
    metadata = [
        "dataset_description.json",
        "participants.tsv",
        "participants.json",
        "stimuli/metadata/class_info.tsv",
    ]
    return {
        "fifs": fifs,
        "events_tsv": events_tsv,
        "detailed_events": detailed_events,
        "metadata": metadata,
    }


def load_candidate_ids(candidates_path: Path) -> list[str]:
    if not candidates_path.is_file():
        return []
    return [line.strip() for line in candidates_path.read_text().splitlines() if line.strip()]


def _nonempty_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _git_info(repo_root: Path) -> dict:
    info: dict[str, str | bool | None] = {"branch": None, "commit": None, "dirty": None}
    try:
        info["branch"] = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        info["commit"] = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        info["dirty"] = bool(status.strip())
    except Exception:
        pass
    return info


def _probe_nvidia_smi() -> tuple[bool, str | None, float | None]:
    if shutil.which("nvidia-smi") is None:
        return False, None, None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        if not out:
            return False, None, None
        first = out.splitlines()[0].split(",")
        name = first[0].strip()
        vram_gb = round(float(first[1].strip()) / 1024.0, 2) if len(first) > 1 else None
        return True, name, vram_gb
    except Exception:
        return False, None, None


def check_environment(nod_root: Path) -> dict:
    disk_target = nod_root if nod_root.exists() else nod_root.parent
    while not disk_target.exists() and disk_target != disk_target.parent:
        disk_target = disk_target.parent
    usage = shutil.disk_usage(disk_target)

    packages = {pkg: (importlib.util.find_spec(pkg) is not None) for pkg in REQUIRED_PACKAGES}
    cuda_available, gpu_name, vram_gb = _probe_nvidia_smi()

    return {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "runpod_pod_id": os.environ.get("RUNPOD_POD_ID") or None,
        "hf_home": os.environ.get("HF_HOME") or None,
        "disk_path": str(disk_target),
        "disk_free_gb": round(usage.free / (1024 ** 3), 2),
        "disk_total_gb": round(usage.total / (1024 ** 3), 2),
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "gpu_vram_gb": vram_gb,
        "packages": packages,
        "packages_ok": all(packages.values()),
        "git": _git_info(ROOT),
    }


def check_nod_raw(nod_root: Path, subject: str, runs: list[int], candidates_path: Path) -> dict:
    keys = expected_nod_eeg_keys(subject, runs)
    missing_fif_runs: list[int] = []
    missing_fif_keys: list[str] = []
    for run, rel in keys["fifs"]:
        if not _nonempty_file(nod_root / rel):
            missing_fif_runs.append(run)
            missing_fif_keys.append(rel)

    missing_tsv_runs: list[int] = []
    missing_tsv_keys: list[str] = []
    for run, rel in keys["events_tsv"]:
        if not _nonempty_file(nod_root / rel):
            missing_tsv_runs.append(run)
            missing_tsv_keys.append(rel)

    events_rel = keys["detailed_events"][0]
    events_path = nod_root / events_rel
    events_exists = _nonempty_file(events_path)
    events_rows = None
    if events_exists:
        with events_path.open("rb") as f:
            events_rows = max(sum(1 for _ in f) - 1, 0)

    missing_meta_keys = [rel for rel in keys["metadata"] if not _nonempty_file(nod_root / rel)]

    # Fast single-pass scan of stimuli/ImageNet against declared candidates.
    candidate_ids = load_candidate_ids(candidates_path)
    expected_files = {f"{cid}.JPEG" for cid in candidate_ids}
    stim_dir = nod_root / "stimuli" / "ImageNet"
    present_expected = 0
    zero_byte_expected = 0
    extra_jpegs = 0
    present_names: set[str] = set()
    if stim_dir.is_dir():
        with os.scandir(stim_dir) as it:
            for entry in it:
                name = entry.name
                if name in expected_files:
                    try:
                        size = entry.stat().st_size
                    except OSError:
                        size = 0
                    if size > 0:
                        present_expected += 1
                        present_names.add(name)
                    else:
                        zero_byte_expected += 1
                elif name.endswith(".JPEG"):
                    extra_jpegs += 1

    missing_stimuli_count = len(expected_files) - present_expected
    eeg_missing_keys = (
        missing_fif_keys
        + missing_tsv_keys
        + ([] if events_exists else [events_rel])
        + missing_meta_keys
    )
    return {
        "nod_root": str(nod_root),
        "subject": subject,
        "requested_runs": len(runs),
        "fifs_present": len(runs) - len(missing_fif_runs),
        "fifs_expected": len(runs),
        "missing_fif_runs": missing_fif_runs,
        "events_tsv_present": len(runs) - len(missing_tsv_runs),
        "events_tsv_expected": len(runs),
        "missing_events_tsv_runs": missing_tsv_runs,
        "detailed_events_present": events_exists,
        "detailed_events_rows": events_rows,
        "metadata_missing": missing_meta_keys,
        "eeg_complete": len(eeg_missing_keys) == 0,
        "eeg_missing_count": len(eeg_missing_keys),
        "stimuli_expected": len(expected_files),
        "stimuli_present": present_expected,
        "stimuli_missing": missing_stimuli_count,
        "stimuli_zero_byte": zero_byte_expected,
        "stimuli_extra": extra_jpegs,
        "stimuli_complete": len(expected_files) > 0 and missing_stimuli_count == 0,
    }


def _read_json_safe(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def _bundle_quick_info(bundle_dir: Path) -> dict:
    if not bundle_dir.is_dir():
        return {"present": False, "rows": 0, "runs": []}
    bundle = _read_json_safe(bundle_dir / "bundle.json")
    index = _read_json_safe(bundle_dir / "index.json")
    if not isinstance(bundle, dict) or not isinstance(index, dict):
        return {"present": False, "rows": 0, "runs": [], "error": "missing bundle.json or index.json"}
    rows = index.get("rows", [])
    runs = sorted({
        int(r["global_run_id"])
        for r in rows
        if isinstance(r, dict) and "global_run_id" in r
    })
    if not runs:
        # Fallback: inspect trials.parquet schema/run column via pyarrow if present.
        tp = bundle_dir / "trials.parquet"
        if tp.is_file():
            try:
                import pyarrow.parquet as pq
                col = pq.read_table(tp, columns=["global_run_id"]).column("global_run_id").to_pylist()
                runs = sorted({int(x) for x in col})
            except Exception:
                pass
    return {
        "present": True,
        "rows": len(rows),
        "shards": len(index.get("shards", [])),
        "runs": runs,
    }


def check_stage2_artifacts(
    *,
    baseline: Path,
    run_dir: Path,
    merged_eeg: Path,
    bank: Path,
    legacy_bank: Path | None,
    requested_runs: list[int],
) -> dict:
    # 1. Portable baseline (runs 1-8)
    base_info = _bundle_quick_info(baseline)

    # 2. Extracted run packs (runs 9-32)
    run_packs: list[int] = []
    run_pack_rows = 0
    invalid_run_dirs: list[str] = []
    if run_dir.is_dir():
        for child in sorted(run_dir.glob("run-*")):
            if not child.is_dir():
                continue
            info = _bundle_quick_info(child)
            if info["present"] and info["runs"]:
                run_packs.extend(info["runs"])
                run_pack_rows += info["rows"]
            else:
                invalid_run_dirs.append(child.name)
    covered_runs = sorted(set(base_info["runs"]) | set(run_packs))
    missing_extract_runs = sorted(set(requested_runs) - set(covered_runs))

    # 3. Merged EEG (header-only parquet + safetensors metadata check)
    merged_info: dict = {"present": False, "rows": 0, "features_shape": None, "features_dtype": None}
    tp = merged_eeg / "trials.parquet"
    fp = merged_eeg / "features.safetensors"
    idx = merged_eeg / "index.json"
    if tp.is_file() and fp.is_file() and idx.is_file():
        merged_info["present"] = True
        try:
            import pyarrow.parquet as pq
            merged_info["rows"] = int(pq.read_metadata(tp).num_rows)
        except Exception:
            pass
        try:
            from safetensors import safe_open
            with safe_open(fp, framework="numpy") as sf:
                sl = sf.get_slice("pooled")
                merged_info["features_shape"] = list(sl.get_shape())
                merged_info["features_dtype"] = str(sl.get_dtype())
                meta = sf.metadata() or {}
                if "sample_ids" in meta:
                    merged_info["sample_ids_count"] = len(json.loads(meta["sample_ids"]))
        except Exception as exc:
            merged_info["error"] = str(exc)
        idx_data = _read_json_safe(idx)
        if isinstance(idx_data, dict):
            merged_info["shards"] = len(idx_data.get("shards", []))
    merged_complete = (
        merged_info["present"]
        and merged_info["rows"] > 0
        and merged_info["features_shape"] == [merged_info["rows"], 768]
        and merged_info.get("sample_ids_count") == merged_info["rows"]
    )
    merged_info["complete"] = merged_complete

    # 4. Pooled RAE bank (header-only check — zero tensor read!)
    bank_info: dict = {"present": bank.is_file(), "path": str(bank), "valid_header": False}
    if bank.is_file():
        bank_info["size_mb"] = round(bank.stat().st_size / (1024 ** 2), 2)
        try:
            from safetensors import safe_open
            from mindseye.generation.pooled_bank import NOD_INVENTORY_SHA256
            from mindseye.generation.rae_backend import MODEL_REVISION

            with safe_open(bank, framework="numpy") as sf:
                keys = set(sf.keys())
                meta = sf.metadata() or {}
                g_shape = list(sf.get_slice("global").get_shape()) if "global" in keys else None
                u_shape = list(sf.get_slice("unit").get_shape()) if "unit" in keys else None
                g_dtype = str(sf.get_slice("global").get_dtype()) if "global" in keys else None
                inv_sha = meta.get("inventory_sha256")
                prov = json.loads(meta["provenance"]) if "provenance" in meta else {}
                bank_info.update({
                    "global_shape": g_shape,
                    "unit_shape": u_shape,
                    "dtype": g_dtype,
                    "inventory_sha_match": inv_sha == NOD_INVENTORY_SHA256,
                    "revision_match": prov.get("revision") == MODEL_REVISION,
                    "mode": prov.get("mode"),
                })
                bank_info["valid_header"] = (
                    g_shape == [67000, 768]
                    and u_shape == [67000, 768]
                    and g_dtype == "F32"
                    and bank_info["inventory_sha_match"]
                    and bank_info["revision_match"]
                )
        except Exception as exc:
            bank_info["error"] = str(exc)

    legacy_info: dict = {"present": False, "path": str(legacy_bank) if legacy_bank else None}
    if legacy_bank and legacy_bank.is_file():
        legacy_info["present"] = True
        legacy_info["size_gb"] = round(legacy_bank.stat().st_size / (1024 ** 3), 2)

    # 5. Stage 2 retrieval validation/test state
    ret_root = merged_eeg / "stage2-retrieval"
    val_lock = ret_root / "validation" / "lock.json"
    test_claim = ret_root / "test" / "claim.json"
    test_gate = ret_root / "test" / "gate.json"
    gate_data = _read_json_safe(test_gate) if test_gate.is_file() else None
    retrieval_info = {
        "validation_locked": val_lock.is_file(),
        "test_claimed": test_claim.is_file(),
        "test_completed": test_gate.is_file(),
        "gate_passed": gate_data.get("passed") if isinstance(gate_data, dict) else None,
        "delta_mrr": (
            gate_data.get("metrics", {}).get("delta_mrr_real_minus_shuffled")
            if isinstance(gate_data, dict) and isinstance(gate_data.get("metrics"), dict)
            else None
        ),
    }

    return {
        "baseline": base_info,
        "run_packs": {
            "dir": str(run_dir),
            "covered_runs": covered_runs,
            "missing_runs": missing_extract_runs,
            "run_pack_rows": run_pack_rows,
            "invalid_dirs": invalid_run_dirs,
            "all_runs_covered": len(missing_extract_runs) == 0,
        },
        "merged_eeg": merged_info,
        "bank": bank_info,
        "legacy_bank": legacy_info,
        "retrieval": retrieval_info,
    }


def compute_steps_needed(env: dict, nod: dict, stage2: dict) -> list[str]:
    steps: list[str] = []
    if not env["packages_ok"]:
        steps.append("setup_venv")
    if not stage2["baseline"]["present"]:
        steps.append("transfer_baseline")
    if not nod["eeg_complete"]:
        steps.append("sync_nod_eeg")
    if not stage2["bank"]["valid_header"] and not nod["stimuli_complete"]:
        steps.append("sync_nod_stimuli")
    if not stage2["run_packs"]["all_runs_covered"]:
        steps.append("extract_missing_eeg")
    if not stage2["merged_eeg"]["complete"]:
        steps.append("merge_eeg")
    if not stage2["bank"]["valid_header"]:
        steps.append("prepare_bank")
    if not stage2["retrieval"]["validation_locked"]:
        steps.append("validate_stage2")
    if not stage2["retrieval"]["test_claimed"]:
        steps.append("test_stage2")
    return steps


def run_check(args: argparse.Namespace) -> dict:
    t0 = time.monotonic()
    runs = parse_runs(args.runs)
    env = check_environment(args.nod_root)
    nod = check_nod_raw(args.nod_root, args.subject, runs, args.candidates)
    stage2 = check_stage2_artifacts(
        baseline=args.baseline,
        run_dir=args.run_dir,
        merged_eeg=args.merged_eeg,
        bank=args.bank,
        legacy_bank=args.legacy_bank,
        requested_runs=runs,
    )
    steps_needed = compute_steps_needed(env, nod, stage2)
    ready_to_score = all(
        s not in steps_needed
        for s in ("setup_venv", "transfer_baseline", "sync_nod_eeg", "sync_nod_stimuli",
                  "extract_missing_eeg", "merge_eeg", "prepare_bank")
    )
    return {
        "elapsed_s": round(time.monotonic() - t0, 3),
        "ready_to_score": ready_to_score,
        "steps_needed": steps_needed,
        "env": env,
        "nod": nod,
        "stage2": stage2,
    }


def format_report(report: dict) -> str:
    env = report["env"]
    nod = report["nod"]
    s2 = report["stage2"]
    gpu = f"{env['gpu_name']} ({env['gpu_vram_gb']} GB)" if env["cuda_available"] else "none"
    git = env["git"]
    lines = [
        f"=== MindEye Pod Preflight ({report['elapsed_s']:.2f}s) ===",
        f"Env:      python {env['python']} | git {git['branch']}@{git['commit']} (dirty={git['dirty']}) | pod={env['runpod_pod_id'] or 'local'}",
        f"Compute:  CUDA={env['cuda_available']} ({gpu}) | disk={env['disk_free_gb']}/{env['disk_total_gb']} GB free | packages_ok={env['packages_ok']}",
        f"NOD EEG:  FIFs {nod['fifs_present']}/{nod['fifs_expected']} (missing={nod['missing_fif_runs']}) | "
        f"events.tsv {nod['events_tsv_present']}/{nod['events_tsv_expected']} | "
        f"events.csv={nod['detailed_events_present']} (rows={nod['detailed_events_rows']}) | meta_missing={len(nod['metadata_missing'])}",
        f"Stimuli:  {nod['stimuli_present']}/{nod['stimuli_expected']} JPEGs present "
        f"(missing={nod['stimuli_missing']}, zero_byte={nod['stimuli_zero_byte']}, extra={nod['stimuli_extra']})",
        f"Baseline: present={s2['baseline']['present']} (rows={s2['baseline']['rows']}, runs={s2['baseline']['runs']})",
        f"EEG runs: covered {len(s2['run_packs']['covered_runs'])}/{nod['requested_runs']} "
        f"(missing={s2['run_packs']['missing_runs']})",
        f"Merged:   complete={s2['merged_eeg']['complete']} (rows={s2['merged_eeg']['rows']}, shape={s2['merged_eeg']['features_shape']})",
        f"RAE bank: valid={s2['bank']['valid_header']} (present={s2['bank']['present']}, "
        f"shape={s2['bank'].get('global_shape')}, legacy_present={s2['legacy_bank']['present']})",
        f"Stage 2:  val_locked={s2['retrieval']['validation_locked']} | test_claimed={s2['retrieval']['test_claimed']} | "
        f"test_done={s2['retrieval']['test_completed']} | gate_passed={s2['retrieval']['gate_passed']}",
        f"Next:     {', '.join(report['steps_needed']) if report['steps_needed'] else 'ALL COMPLETE'}",
    ]
    return "\n".join(lines)


def collect_missing_s3_keys(
    nod_root: Path,
    subject: str,
    runs: list[int],
    candidates_path: Path,
    scope: str,
) -> list[str]:
    missing: list[str] = []
    if scope in ("all", "eeg"):
        keys = expected_nod_eeg_keys(subject, runs)
        for _, rel in keys["fifs"]:
            if not _nonempty_file(nod_root / rel):
                missing.append(rel)
        for _, rel in keys["events_tsv"]:
            if not _nonempty_file(nod_root / rel):
                missing.append(rel)
        for rel in keys["detailed_events"] + keys["metadata"]:
            if not _nonempty_file(nod_root / rel):
                missing.append(rel)
    if scope in ("all", "stimuli"):
        candidate_ids = load_candidate_ids(candidates_path)
        stim_dir = nod_root / "stimuli" / "ImageNet"
        present_ok: set[str] = set()
        if stim_dir.is_dir():
            with os.scandir(stim_dir) as it:
                for entry in it:
                    try:
                        if entry.stat().st_size > 0:
                            present_ok.add(entry.name)
                    except OSError:
                        pass
        for cid in candidate_ids:
            fname = f"{cid}.JPEG"
            if fname not in present_ok:
                missing.append(f"stimuli/ImageNet/{fname}")
    return missing


def download_s3_file(rel_key: str, dest: Path, *, retries: int = 3, timeout_s: int = 60, client=None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for attempt in range(retries):
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=dest.parent, prefix=".dl-", suffix=".part", delete=False) as tf:
                tmp_path = Path(tf.name)
            if client is not None:
                client.download_file(S3_BUCKET, f"{S3_PREFIX}/{rel_key}", str(tmp_path))
            else:
                url = f"{S3_HTTPS_BASE}/{rel_key}"
                with urllib.request.urlopen(url, timeout=timeout_s) as resp, tmp_path.open("wb") as out:
                    shutil.copyfileobj(resp, out, length=1024 * 1024)
            if tmp_path.stat().st_size <= 0:
                raise IOError(f"downloaded empty file for {rel_key}")
            os.replace(tmp_path, dest)
            return
        except Exception as exc:
            last_err = exc
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            if attempt + 1 < retries:
                time.sleep(min(2 ** attempt, 8))
    raise RuntimeError(f"Failed downloading {rel_key} after {retries} attempts: {last_err}") from last_err


def _make_s3_client():
    try:
        import boto3
        from botocore import UNSIGNED
        from botocore.config import Config
        return boto3.client("s3", config=Config(signature_version=UNSIGNED, max_pool_connections=64))
    except Exception:
        return None


def run_sync_nod(args: argparse.Namespace, *, downloader=download_s3_file) -> dict:
    t0 = time.monotonic()
    runs = parse_runs(args.runs)
    missing = collect_missing_s3_keys(args.nod_root, args.subject, runs, args.candidates, args.scope)
    if args.limit is not None:
        missing = missing[: args.limit]
    result = {
        "nod_root": str(args.nod_root),
        "scope": args.scope,
        "missing_before": len(missing),
        "downloaded": 0,
        "failed": [],
        "dry_run": bool(args.dry_run),
    }
    if args.dry_run or not missing:
        result["elapsed_s"] = round(time.monotonic() - t0, 3)
        if args.dry_run:
            result["sample_keys"] = missing[:20]
        return result

    thread_local = threading.local()

    def _worker(rel_key: str) -> tuple[str, str | None]:
        if not hasattr(thread_local, "client"):
            thread_local.client = _make_s3_client()
        try:
            downloader(rel_key, args.nod_root / rel_key, client=thread_local.client)
            return rel_key, None
        except Exception as exc:
            return rel_key, str(exc)

    total = len(missing)
    downloaded = 0
    failed: list[dict[str, str]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(_worker, key) for key in missing]
        for fut in as_completed(futures):
            rel_key, err = fut.result()
            if err is None:
                downloaded += 1
                if downloaded % 500 == 0 or downloaded == total:
                    print(f"[sync-nod] downloaded {downloaded}/{total} files ({time.monotonic() - t0:.1f}s)", flush=True)
            else:
                failed.append({"key": rel_key, "error": err})
                if len(failed) <= 20:
                    print(f"[sync-nod] FAILED {rel_key}: {err}", file=sys.stderr, flush=True)

    result["downloaded"] = downloaded
    result["failed"] = failed
    result["elapsed_s"] = round(time.monotonic() - t0, 3)
    return result


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    chk = sub.add_parser("check", help="fast environment, raw NOD, and Stage 2 artifact check")
    chk.add_argument("--nod-root", type=Path, default=ROOT / "data/raw/nod")
    chk.add_argument("--baseline", type=Path, default=ROOT / "outputs/ubm/stage2_portable_baseline")
    chk.add_argument("--run-dir", type=Path, default=ROOT / "outputs/ubm/stage2_runs")
    chk.add_argument("--merged-eeg", type=Path, default=ROOT / "outputs/ubm/stage2_eeg")
    chk.add_argument("--bank", type=Path, default=ROOT / "data/processed/rae_embeddings/nod_rae_pooled.safetensors")
    chk.add_argument("--legacy-bank", type=Path, default=ROOT / "data/processed/rae_embeddings/rae_dinov2_base_all.pt")
    chk.add_argument("--candidates", type=Path, default=ROOT / "configs/nod_imagenet_candidates.txt")
    chk.add_argument("--subject", default="sub-01")
    chk.add_argument("--runs", default="1-32")
    chk.add_argument("--json", action="store_true")
    chk.add_argument("--strict", action="store_true", help="exit 2 if not ready to score")

    syn = sub.add_parser("sync-nod", help="download only missing NOD files from public OpenNeuro S3")
    syn.add_argument("--nod-root", type=Path, default=ROOT / "data/raw/nod")
    syn.add_argument("--candidates", type=Path, default=ROOT / "configs/nod_imagenet_candidates.txt")
    syn.add_argument("--subject", default="sub-01")
    syn.add_argument("--runs", default="1-32")
    syn.add_argument("--scope", choices=("all", "eeg", "stimuli"), default="all")
    syn.add_argument("--workers", type=int, default=16)
    syn.add_argument("--limit", type=int, default=None)
    syn.add_argument("--dry-run", action="store_true")
    syn.add_argument("--json", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "check":
        report = run_check(args)
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(format_report(report))
        if args.strict and not report["ready_to_score"]:
            return 2
        return 0
    if args.command == "sync-nod":
        result = run_sync_nod(args)
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(
                f"sync-nod ({result['scope']}): missing_before={result['missing_before']} "
                f"downloaded={result['downloaded']} failed={len(result['failed'])} "
                f"dry_run={result['dry_run']} ({result['elapsed_s']:.2f}s)"
            )
        return 1 if result["failed"] else 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
