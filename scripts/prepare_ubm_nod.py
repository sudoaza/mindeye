"""Stage 1: align NOD trials, validate frozen UBM inference, cache pooled features."""
import argparse
import copy
import importlib.metadata
import inspect
import json
import math
import platform
import re
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mindseye.cache import atomic_path, cache_run, digest, extract_pooled, sha256_file, write_json


def run_numbers(spec):
    numbers = []
    for part in spec.split(","):
        match = re.fullmatch(r"([1-9]\d*)(?:-([1-9]\d*))?", part)
        if not match:
            raise argparse.ArgumentTypeError(f"invalid run selection: {part!r}")
        lo, hi = int(match[1]), int(match[2] or match[1])
        if hi < lo:
            raise argparse.ArgumentTypeError(f"reversed range: {part!r}")
        numbers.extend(range(lo, hi + 1))
    if len(set(numbers)) != len(numbers):
        raise argparse.ArgumentTypeError("duplicate run IDs")
    return sorted(numbers)


def require_preflight(root, config, device):
    # Never pick an unrelated passing oracle or fall back past a newer matching failure.
    for path in sorted(root.glob("*/preflight.json"), reverse=True):
        resolved = path.parent / "config.resolved.yaml"
        if not resolved.is_file():
            continue
        audit = json.loads(path.read_text())
        if audit.get("device") != device or audit.get("inventory", {}).get("nod_root") != str(
                Path(config["paths"]["nod_root"]).resolve()):
            continue
        recorded = yaml.safe_load(resolved.read_text())
        wanted = copy.deepcopy(config)
        for key in ("ubm", "rae"):
            ref = wanted[key]["revision"]
            # Stage 0 replaces v0.1 (or an unpinned RAE reference) with the reviewed SHA.
            if ((key == "ubm" and ref == "v0.1") or (key == "rae" and ref is None)):
                wanted[key]["revision"] = audit.get(key, {}).get("revision", ref)
        if wanted != recorded and config != recorded:
            continue
        gate = json.loads((path.parent / "gate.json").read_text())
        if gate.get("stage") != 0 or gate.get("passed") is not True or audit.get("passed") is not True:
            raise ValueError(f"matching Stage 0 gate did not pass: {path.parent}")
        return path
    raise ValueError("no matching passing Stage 0 preflight; run scripts/smoke_ubm.py first")


def save_manifest(df, path):
    import pandas as pd
    with atomic_path(path) as tmp:
        if path.suffix == ".csv":
            df.to_csv(tmp, index=False)
            ids = pd.read_csv(tmp, usecols=["sample_id"], dtype=str)["sample_id"]
        elif path.suffix == ".parquet":
            df.to_parquet(tmp, index=False)
            ids = pd.read_parquet(tmp, columns=["sample_id"])["sample_id"]
        else:
            raise ValueError("manifest must be CSV or Parquet")
        if ids.tolist() != df["sample_id"].tolist():
            raise ValueError("manifest sample IDs changed on readback")


def geometry(fif):
    # Same native EEG picks, order and MNI305 transform validated against processor output.
    from mindseye.models.ubm import _geometry
    stat = fif.stat()
    names, positions, _ = _geometry(fif, stat.st_mtime_ns, stat.st_size)
    return {"channel_order": list(names), "positions_mni_m": positions.tolist()}


def plot_window(output, encoder, fif, start, duration, names):
    """Audit a deterministic sample before/after native processing; no stimulus input."""
    import mne
    from matplotlib.figure import Figure
    with mne.io.read_raw_fif(fif, preload=False, verbose="ERROR") as raw:
        sf = raw.info["sfreq"]
        i = round(start * sf)
        raw_eeg = raw.get_data(picks=[names[0]], start=i, stop=i + round(duration * sf))[0]
    native = encoder.processor(fif, starts=[start], duration=duration)["x"][0, 0].numpy()
    fig = Figure(figsize=(7, 4), layout="constrained")
    for ax, x, frequency, label in zip(fig.subplots(2), (raw_eeg * 1e6, native),
                                       (sf, encoder.frequency), ("NOD cleaned (µV)", "UBM scaled units")):
        ax.plot([i / frequency for i in range(len(x))], x, linewidth=.8)
        ax.set(xlabel="seconds from window start", ylabel=label)
    fig.suptitle(f"{fif.name}: {names[0]}, start {start:g} s")
    fig.savefig(output / "processor_window.png")


def stage1(config, subjects, runs, device, output):
    preflight = require_preflight(Path(config["paths"]["output_root"]), config, device)
    return extract_runs(config, subjects, runs, device, output, preflight)


def extract_runs(config, subjects, runs, device, output, preflight, *, checked_encoder=None):
    """Shared extraction core. Stage 2 supplies its fixture-checked encoder and isolated paths."""
    paths, ubm = config["paths"], config["ubm"]
    verified = json.loads(preflight.read_text())
    shutil.copyfile(preflight.parent / "config.resolved.yaml", output / "config.resolved.yaml")
    if not (ubm["size"] == "base" and ubm["modality"] == "eeg" and ubm["frozen"] is True
            and ubm["processor"] == "native" and ubm["pooling"] == "mean"):
        raise ValueError("Stage 1 requires frozen UBM Base with native EEG processing and mean pooling")
    from mindseye.datasets.trials import build_manifest
    from mindseye.models.ubm import UBMEncoder
    import torch

    duration = float(ubm["duration_s"])
    offset = float(ubm["start_relative_to_onset_s"])
    df, audit = build_manifest(Path(paths["nod_root"]), subjects, runs, duration, offset)
    write_json(output / "alignment_audit.json", audit)
    if df.empty or df.sample_id.isna().any() or df.sample_id.duplicated().any():
        raise ValueError("empty manifest, missing or duplicate sample IDs")
    valid = df.loc[df.valid.eq(True)].copy()
    expected = {(s, r) for s in subjects for r in runs}
    groups = valid.groupby(["subject_id", "global_run_id"], sort=True)
    if set(groups.groups) != expected:
        raise ValueError(f"valid run coverage differs from request: expected {sorted(expected)}, got {sorted(groups.groups)}")
    manifest = Path(paths["manifest"])
    manifest_snapshot = output / ("trials" + manifest.suffix)
    save_manifest(df, manifest_snapshot)
    manifest_hash = sha256_file(manifest_snapshot)
    write_json(output / "data_manifest_hash.json", {"sha256": manifest_hash, "rows": len(df),
                                                     "valid_rows": len(valid)})

    revisions_file = preflight.parent / "model_revisions.json"
    revisions = json.loads(revisions_file.read_text())
    if any(revisions[key] != verified[key]["revision"] for key in ("ubm", "rae")):
        raise ValueError("Stage 0 model revisions disagree with preflight")
    write_json(output / "model_revisions.json", revisions)
    encoder = (checked_encoder if checked_encoder is not None else
               UBMEncoder(size=ubm["size"], revision=revisions["ubm"], compute_device=device))
    if encoder.revision != revisions["ubm"] or any(
            verified["ubm"].get(k) != v for k, v in encoder.contract.items()):
        raise ValueError("loaded UBM contract differs from passing Stage 0")
    model = model_identity(encoder, verified["ubm"]["weights"]["sha256"], ubm)
    samples = round(duration * encoder.frequency)
    patches_per_channel = math.ceil(samples / encoder.patch_size)
    index_rows, shards = [], []
    for group_number, ((subject, run), group) in enumerate(groups):
        if group.fif_path.nunique() != 1 or not group.window_duration_s.eq(duration).all():
            raise ValueError("ambiguous run FIF or inconsistent window duration")
        fif = Path(group.fif_path.iloc[0]).resolve()
        ids = group.sample_id.tolist()
        starts = group.window_start_s.astype(float).tolist()
        geo = geometry(fif)
        fif_sha = sha256_file(fif)
        if fif_sha != audit["source_sha256"][str(fif)]:
            raise ValueError(f"FIF content changed since alignment: {fif}")
        if group_number == 0 and checked_encoder is None:
            plot_window(output, encoder, fif, starts[0], duration, geo["channel_order"])
        provenance = {
            "schema": 1, "model": model, "device": str(device),
            "fif_sha256": fif_sha, "geometry_sha256": digest(geo),
            "channel_order": geo["channel_order"], "window_sha256": digest(list(zip(ids, starts))),
            "duration_s": duration, "pooling": "mean", "processed_samples": samples,
            "patch_samples": encoder.patch_size, "processor_frequency": encoder.frequency,
            "cache_code_sha256": sha256_file(inspect.getfile(extract_pooled)),
        }
        fp = digest(provenance)
        shard = (Path(paths["feature_cache"]) / f"{subject}_run-{int(run):02}_{fp}.safetensors").resolve()
        def extract():
            if group_number:
                # Native processors keep *all* visited recordings in RAM. Recreate only the
                # processor, not the frozen encoder, to bound memory by one recording.
                from universal_brain import load_processor
                encoder.processor = load_processor(ubm["size"], device="eeg", revision=encoder.revision)
            pooled, checks = extract_pooled(
                encoder, str(fif), starts, duration, len(geo["channel_order"]) * patches_per_channel,
                int(ubm["batch_size"]))
            checks["last_native_window_batch"] = encoder.last_input
            return pooled, checks

        meta, reused = cache_run(shard, provenance, ids, extract)
        shards.append({"path": str(shard), "sha256": sha256_file(shard), "fingerprint": fp,
                       "shape": [len(ids), 768], "dtype": "float32", "reused": reused, **meta})
        index_rows.extend({"sample_id": sid, "row": row, "shard": str(shard), "fingerprint": fp}
                          for row, sid in enumerate(ids))
        print(f"{subject} run {run}: {len(ids)} pooled rows ({'verified' if reused else 'written'})", flush=True)
    if set(valid.sample_id) != {row["sample_id"] for row in index_rows} or len(index_rows) != len(valid):
        raise ValueError("cache index does not cover the valid manifest exactly once")
    index = {"schema": 1, "manifest_path": str(manifest_snapshot.resolve()),
             "manifest_sha256": manifest_hash, "shards": shards, "rows": index_rows}
    index_path = output / "index.json"
    write_json(index_path, index)
    if json.loads(index_path.read_text()) != index:
        raise ValueError("cache index round-trip mismatch")
    with atomic_path(manifest) as tmp:
        shutil.copyfile(manifest_snapshot, tmp)
    with atomic_path(Path(paths["feature_cache"]) / "index.json") as tmp:
        shutil.copyfile(index_path, tmp)
    return {"stage": 1, "passed": True, "samples": len(valid), "runs": len(shards),
            "preflight": str(preflight), "preflight_sha256": sha256_file(preflight),
            "manifest_sha256": manifest_hash, "index_sha256": sha256_file(index_path),
            "peak_vram_bytes": torch.cuda.max_memory_allocated(device) if device.startswith("cuda") else 0,
            "reason": "all requested runs verified", "next_action": "Stage 2 controlled retrieval"}


def model_identity(encoder, expected_sha, ubm, *, reference_model=None):
    """Check the exact local snapshot the loader used against the Stage 0 weight hash."""
    from huggingface_hub import hf_hub_download
    import universal_brain
    weights = sha256_file(hf_hub_download(encoder.contract["repo"], "model.safetensors",
                                          revision=encoder.revision, local_files_only=True))
    if weights != expected_sha:
        raise ValueError("UBM weights SHA256 differs from Stage 0")
    root = Path(universal_brain.__file__).parent
    sources = {str(p.relative_to(root)): sha256_file(p) for p in sorted(root.rglob("*"))
               if p.is_file() and p.suffix in {".py", ".yaml", ".yml", ".json"}}
    packages = {d: importlib.metadata.version(d) for d in
                ("universal-brain", "torch", "neuralset", "neuraltrain", "mne", "numpy")}
    def identity(versions):
        return {"size": ubm["size"], "revision": encoder.revision, "weights_sha256": weights,
                "processor_sha256": digest({"sources": sources, "packages": versions, "contract": encoder.contract}),
                "packages": versions, "wrapper_sha256": sha256_file(inspect.getfile(type(encoder)))}

    if reference_model is not None:
        # Torch wheel build tags necessarily differ between CPU/CUDA. Recompute the
        # historical digest with that one field substituted, without relabeling new rows.
        reference_torch = reference_model["packages"]["torch"]
        if (reference_torch.split("+")[0] != packages["torch"].split("+")[0]
                or identity({**packages, "torch": reference_torch}) != reference_model):
            raise ValueError("UBM weights, wrapper, processor sources or dependency versions differ")
    return identity(packages)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--subjects", nargs="+", default=["sub-01"])
    p.add_argument("--runs", type=run_numbers, default=run_numbers("1-8"))
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)
    config = yaml.safe_load(args.config.read_text())
    subjects = [s for field in args.subjects for s in field.split(",")]
    if len(set(subjects)) != len(subjects) or not all(re.fullmatch(r"sub-\d+", s) for s in subjects):
        p.error("--subjects requires distinct sub-NN IDs")
    git = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    commit = git.stdout.strip() or "unknown"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = Path(config["paths"]["output_root"]) / f"{stamp}_{commit[:8]}_stage1"
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.resolved.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (output / "git_commit.txt").write_text(commit + "\n")
    (output / "environment.txt").write_text(f"{platform.platform()}\n{sys.version}\ndevice={args.device}\n")
    start = time.monotonic()
    try:
        result = stage1(config, subjects, args.runs, args.device, output)
        log = result["reason"]
    except Exception as exc:
        result = {"stage": 1, "passed": False, "reason": f"{type(exc).__name__}: {exc}",
                  "next_action": "resolve the recorded failure and rerun Stage 1"}
        log = traceback.format_exc()
    (output / "run.log").write_text(log + "\n")
    result.update(subjects=subjects, requested_runs=args.runs, device=args.device,
                  wall_time_s=time.monotonic() - start)
    write_json(output / "gate.json", result)
    print(f"{output}: {result['reason']}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
