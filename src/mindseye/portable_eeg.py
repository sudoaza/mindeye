"""Content-checked, relocatable Stage 1 evidence and Stage 2 EEG inputs (no models)."""
from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd
from safetensors import safe_open
from safetensors.numpy import save_file

from .cache import canonical, digest, read_shard, sha256_file, write_json


GATE_SHA = ("da084b5aa190916aff86f0be6d4536b7ef5ea11e6c76ea02764cfa1854e9ca78",
            "4a37d28f3a2af79eb8146287f4dd7f09c05e496ac2c5c9608df694212c535e93")
BASE_RECORDS_SHA = "044c0c4fb90b410189b6addc176d062a7c5d122218cf7726b3e4d61295e779c6"
# Empirical 12-layer UBM FP32 CPU vs A100 CUDA (TF32 off) drift: max_abs ~1.2e-3, cos ~0.9999998.
RTOL, ATOL, MIN_COS = 1e-2, 2e-3, 0.9999
STAGE0 = ("gate.json", "preflight.json", "model_revisions.json", "config.resolved.yaml")
STAGE1 = ("gate.json", "index.json", "trials.parquet", "alignment_audit.json",
          "data_manifest_hash.json", "config.resolved.yaml", "model_revisions.json")


def load(path):
    return json.loads(Path(path).read_text())


def check_file(path, expected):
    if sha256_file(path) != expected:
        raise ValueError(f"SHA256 mismatch: {path}")


@contextmanager
def new_directory(dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".staging-") as tmp:
        stage = Path(tmp) / "payload"
        stage.mkdir()
        yield stage
        if dest.exists():
            raise FileExistsError(dest)
        stage.rename(dest)


def relative(path, root):
    path = Path(path)
    result = path.relative_to(root) if path.is_absolute() else path
    if ".." in result.parts or not result.parts:
        raise ValueError(f"unsafe relative path: {path}")
    return result.as_posix()


def check_trials(frame):
    if (frame.empty or frame[["sample_id", "subject_id", "global_run_id", "image_id", "valid"]]
            .isna().any().any() or frame.sample_id.duplicated().any()
            or not frame.subject_id.eq("sub-01").all()
            or not frame.global_run_id.isin(range(1, 33)).all()
            or not pd.api.types.is_bool_dtype(frame.valid)):
        raise ValueError("invalid trial identity, validity, subject, or global run")
    split = np.select([frame.global_run_id <= 24, frame.global_run_id <= 28],
                      ["train", "val"], default="test")
    if not frame.split.eq(split).all() or frame.groupby("image_id").split.nunique().gt(1).any():
        raise ValueError("wrong run split or image identity shared across splits")


def file_hashes(root):
    return {p.relative_to(root).as_posix(): sha256_file(p) for p in sorted(root.rglob("*"))
            if p.is_file() and p != root / "bundle.json"}


def portable_index(original, root):
    index = {**original, "manifest_path": "trials.parquet",
             "manifest_sha256": sha256_file(root / "trials.parquet"), "shards": [], "rows": []}
    names = {}
    for shard in original["shards"]:
        name = f"shards/{shard['sha256']}.safetensors"
        if shard["path"] in names or name in names.values():
            raise ValueError("duplicate shard")
        names[shard["path"]] = name
        index["shards"].append({**shard, "path": name})
    index["rows"] = [{**row, "shard": names[row["shard"]]} for row in original["rows"]]
    return index


def package(dest, stage0, stage1, shard_dir, *, prior=(), fixture=None, nod_root=None):
    """Archive exact evidence. Historical absolute path strings are never followed on import."""
    original = load(stage1 / "index.json")
    with new_directory(dest) as root:
        for source, folder, required in [(stage1, "stage1", STAGE1), (stage0, "stage0", STAGE0)]:
            target = root / folder
            target.mkdir()
            for name in required:
                shutil.copyfile(source / name, target / name)
        audit = load(stage0 / "preflight.json")
        source_root = str(nod_root or audit["inventory"]["nod_root"])
        frame = pd.read_parquet(root / "stage1/trials.parquet")
        for col in ("fif_path", "stimulus_path"):
            frame[col] = [relative(p, source_root) for p in frame[col]]
        frame.to_parquet(root / "trials.parquet", index=False)
        index = portable_index(original, root)
        (root / "shards").mkdir()
        for old, new in zip(original["shards"], index["shards"], strict=True):
            src = shard_dir / Path(old["path"]).name
            check_file(src, old["sha256"])
            shutil.copyfile(src, root / new["path"])
        write_json(root / "index.json", index)
        if fixture is not None:
            write_json(root / "fixture.json", fixture)
        baseline = prior[0].identity if prior else None
        write_json(root / "bundle.json", {"schema": 1, "kind": "extension" if baseline else "baseline",
                   "baseline": baseline, "source_nod_root": source_root, "files": file_hashes(root)})
        combined([*prior, verify(root, prior[0] if prior else None)])


@dataclass
class Pack:
    root: Path
    frame: pd.DataFrame
    index: dict
    features: dict
    sources: dict
    identity: str


def verify(root, baseline=None):
    root = Path(root)
    receipt = load(root / "bundle.json")
    kind = "extension" if baseline else "baseline"
    if (receipt["schema"] != 1 or receipt["kind"] != kind
            or receipt["baseline"] != (baseline.identity if baseline else None)
            or receipt["files"] != file_hashes(root)):
        raise ValueError(f"bundle hashes, kind or baseline mismatch: {root}")
    zero, one = root / "stage0", root / "stage1"
    audit, gate, orig = load(zero / "preflight.json"), load(one / "gate.json"), load(one / "index.json")
    check_file(zero / "gate.json", GATE_SHA[0])
    if not baseline:
        check_file(one / "gate.json", GATE_SHA[1])
        records = {f"{d}/{n}": receipt["files"][f"{d}/{n}"] for d, names in
                   (("stage0", STAGE0), ("stage1", STAGE1)) for n in names}
        if digest(records) != BASE_RECORDS_SHA:
            raise ValueError("historical evidence differs from the closed baseline")
    else:
        for name in STAGE0:
            check_file(zero / name, sha256_file(baseline.root / "stage0" / name))
    if gate["passed"] is not True or gate["stage"] != 1 or audit["passed"] is not True:
        raise ValueError("source gate did not pass")
    check_file(zero / "preflight.json", gate["preflight_sha256"])
    check_file(one / "index.json", gate["index_sha256"])
    for expected in (orig["manifest_sha256"], gate["manifest_sha256"]):
        check_file(one / "trials.parquet", expected)
    revisions = {k: audit[k]["revision"] for k in ("ubm", "rae")}
    if any(load(p / "model_revisions.json") != revisions for p in (zero, one)):
        raise ValueError("revision mismatch")
    original_frame = pd.read_parquet(one / "trials.parquet")
    for col in ("fif_path", "stimulus_path"):
        original_frame[col] = [relative(p, receipt["source_nod_root"]) for p in original_frame[col]]
    frame = pd.read_parquet(root / "trials.parquet")
    check_trials(frame)
    if not frame.equals(original_frame):
        raise ValueError("portable manifest differs from source")
    index = load(root / "index.json")
    if index != portable_index(orig, root):
        raise ValueError("portable index differs from source")
    valid = frame.loc[frame.valid].set_index("sample_id")
    rows = pd.DataFrame(index["rows"]).set_index("sample_id")
    if (not rows.index.is_unique or set(rows.index) != set(valid.index)
            or gate["samples"] != len(valid) or gate["runs"] != len(index["shards"])
            or set(frame.global_run_id) != set(gate["requested_runs"])):
        raise ValueError("cache index/gate coverage differs from manifest")
    alignment = load(one / "alignment_audit.json")
    sources = {relative(p, receipt["source_nod_root"]): v for p, v in alignment["source_sha256"].items()}
    counts = {r["global_run_id"]: r["n_trials"] for r in alignment["runs"]
              if r["subject_id"] == "sub-01" and r["identity_sources"]}
    if counts != frame.global_run_id.value_counts().to_dict():
        raise ValueError("alignment audit differs from manifest")
    fixture = load(root / "fixture.json") if baseline else {}
    if baseline:
        first = baseline.index["shards"][0]
        ids = [r["sample_id"] for r in sorted(
            (r for r in baseline.index["rows"] if r["shard"] == first["path"]), key=lambda r: r["row"])[:4]]
        if (fixture.get("baseline") != baseline.identity or fixture.get("passed") is not True
                or not fixture["device"].startswith("cuda:") or fixture["device"] != gate["device"]
                or fixture["cpu_device"] != "cpu" or fixture["sample_ids"] != ids
                or fixture["shard_sha256"] != first["sha256"] or fixture["rtol"] != RTOL
                or fixture["atol"] != ATOL or not np.isfinite(fixture["max_abs"])
                or any(fixture[k] != first["provenance"][k] for k in ("geometry_sha256", "fif_sha256"))):
            raise ValueError("missing matched CUDA fixture or mismatched reference")
    features, seen_runs = {}, set()
    for shard in index["shards"]:
        path = root / shard["path"]
        prov = shard["provenance"]
        group = rows.loc[rows.shard.eq(shard["path"])].sort_values("row")
        ids = group.index.tolist()
        trials = valid.loc[ids]
        runs = trials.global_run_id.unique()
        if (len(runs) != 1 or runs[0] in seen_runs or group.row.tolist() != list(range(len(ids)))
                or not group.fingerprint.eq(digest(prov)).all() or shard["fingerprint"] != digest(prov)
                or prov["window_sha256"] != digest(list(zip(ids, trials.window_start_s)))
                or trials.fif_path.nunique() != 1 or prov["fif_sha256"] != sources[trials.fif_path.iloc[0]]
                or prov["device"] != gate["device"] or prov["model"]["revision"] != revisions["ubm"]
                or prov["model"]["weights_sha256"] != audit["ubm"]["weights"]["sha256"]
                or (baseline and fixture["model"] != prov["model"])):
            raise ValueError("shard provenance, run or row alignment mismatch")
        seen_runs.add(runs[0])
        check_file(path, shard["sha256"])
        values, meta = read_shard(path, prov, ids)
        if any(shard.get(k) != v for k, v in meta.items()):
            raise ValueError("index and embedded shard metadata differ")
        features.update(zip(ids, values, strict=True))
    if set(features) != set(valid.index):
        raise ValueError("incomplete shard coverage")
    return Pack(root, frame, index, features, sources, sha256_file(root / "bundle.json"))


def combined(packs):
    runs, sources = set(), {}
    for pack in packs:
        new = set(pack.frame.global_run_id)
        if new & runs:
            raise ValueError("overlapping run bundles")
        runs.update(new)
        for path, sha in pack.sources.items():
            if sources.setdefault(path, sha) != sha:
                raise ValueError(f"shared alignment source changed: {path}")
    frame = pd.concat([p.frame for p in packs], ignore_index=True)
    check_trials(frame)
    return frame.sort_values(["global_run_id", "trial_index"]).reset_index(drop=True)


def merge(dest, packs, *, required_runs=range(1, 33)):
    frame = combined(packs)
    if set(frame.global_run_id) != set(required_runs):
        raise ValueError("merge lacks required run coverage")
    valid = frame.loc[frame.valid].reset_index(drop=True)
    ids = valid.sample_id.tolist()
    features = {sid: x for p in packs for sid, x in p.features.items()}
    values = np.stack([features[sid] for sid in ids])
    with new_directory(dest) as root:
        valid.to_parquet(root / "trials.parquet", index=False)
        if len(valid) < len(frame):
            frame.loc[~frame.valid].to_parquet(root / "excluded.parquet", index=False)
        save_file({"pooled": values}, root / "features.safetensors", metadata={"sample_ids": canonical(ids)})
        with safe_open(root / "features.safetensors", framework="numpy") as archive:
            if (json.loads(archive.metadata()["sample_ids"]) != pd.read_parquet(root / "trials.parquet").sample_id.tolist()
                    or values.dtype != np.float32 or not np.array_equal(archive.get_tensor("pooled"), values)):
                raise ValueError("merged features failed readback")
        rows = {r["sample_id"]: r for p in packs for r in p.index["rows"]}
        shards = []
        (root / "shards").mkdir()
        for p in packs:
            for s in p.index["shards"]:
                shutil.copyfile(p.root / s["path"], root / s["path"])
                check_file(root / s["path"], s["sha256"])
                shards.append(s)
        write_json(root / "index.json", {"schema": 1, "manifest_path": "trials.parquet",
                   "manifest_sha256": sha256_file(root / "trials.parquet"),
                   "features_sha256": sha256_file(root / "features.safetensors"),
                   "bundles": [p.identity for p in packs], "shards": shards, "rows": [rows[sid] for sid in ids]})
