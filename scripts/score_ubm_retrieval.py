#!/usr/bin/env python3
"""Fit/check on validation, or consume the single locked Stage 2 test attempt."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from safetensors import safe_open
from safetensors.numpy import load_file, save_file
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mindseye.cache import digest, read_shard, sha256_file, write_json
from mindseye.inference import retrieval as r
from mindseye.portable_eeg import new_directory

# Resolved immutable v0.1 fingerprints in the verified Stage 0 preflight.
UBM_REVISION = "c1037dab736c085c169bac5eccf19ce5b40ca60e"
UBM_WEIGHTS = "43ff00ec3aa96ea2756def8be94512de01d24df99c53ed02903253e7ef3aad83"


def ids(archive, key):
    result = json.loads((archive.metadata() or {}).get(key, "null"))
    if (not isinstance(result, list) or not result or
            any(not isinstance(s, str) or not s for s in result) or len(set(result)) != len(result)):
        raise ValueError(f"invalid or duplicate {key}")
    return result


def align(frame, sample_ids, image_ids):
    if (frame.empty or frame[["sample_id", "subject_id", "split", "image_id", "global_run_id",
                              "valid"]].isna().any().any()
            or frame.sample_id.duplicated().any() or not frame.subject_id.eq("sub-01").all()
            or frame.valid.dtype.kind != "b" or frame.global_run_id.dtype.kind not in "iu"
            or not frame.global_run_id.between(1, 32).all()):
        raise ValueError("invalid trial identities, run numbers, subject or validity mask")
    split = np.select([frame.global_run_id <= 24, frame.global_run_id <= 28], ["train", "val"], "test")
    if not np.array_equal(split, frame.split) or frame.groupby("image_id").split.nunique().gt(1).any():
        raise ValueError("incorrect split or cross-split image leakage")
    selected = frame.loc[frame.valid].set_index("sample_id", drop=False)
    if set(selected.index) != set(sample_ids) or set(selected.global_run_id) != set(range(1, 33)):
        raise ValueError("features must cover exactly all valid samples and all 32 runs")
    selected = selected.loc[sample_ids].reset_index(drop=True)
    if not set(frame.image_id).issubset(image_ids):
        raise ValueError("full candidate inventory lacks manifest image IDs")
    image_index = {s: i for i, s in enumerate(image_ids)}
    return selected, selected.image_id.map(image_index).to_numpy(dtype=int)


def verify_bank(header, image_ids, config):
    from mindseye.generation.pooled_bank import check_release, inventory_bytes
    from mindseye.generation import rae_backend
    from mindseye.generation.rae_backend import MODEL_ID, MODEL_REVISION, NATIVE_TRANSFORM, NOD_PRESENTATION

    inventory = inventory_bytes(image_ids)
    check_release(inventory)
    fingerprint = hashlib.sha256(inventory).hexdigest()
    if not header or "provenance" not in header or "source_sha256" not in header:
        raise ValueError("bank lacks provenance or source_sha256 metadata")
    provenance = json.loads(header["provenance"])
    sources = json.loads(header["source_sha256"])
    expected = dict(model=MODEL_ID, revision=MODEL_REVISION, schema=1, inventory_sha256=fingerprint,
                    native_transform=NATIVE_TRANSFORM, nod_presentation=NOD_PRESENTATION,
                    backend_sha256=sha256_file(rae_backend.__file__),
                    pooling="mean over native latent H,W", candidate_count=len(image_ids))
    if (header.get("inventory_sha256") != fingerprint or
            any(provenance.get(k) != v for k, v in expected.items()) or
            provenance.get("mode") not in ("fresh", "verified_legacy") or
            config["rae"]["model_id"] != MODEL_ID or config["rae"]["revision"] != MODEL_REVISION or
            not isinstance(sources, list) or len(sources) != len(image_ids) or
            any(not re.fullmatch(r"[0-9a-f]{64}", h) for h in sources) or
            digest(sources) != provenance.get("source_hashes_sha256")):
        raise ValueError("bank provenance differs from frozen NOD inventory or corrected RAE contract")
    if provenance["mode"] == "verified_legacy":
        samples = provenance.get("fresh_sample_ids", [])
        if (not isinstance(samples, list) or len(samples) != 8 or len(set(samples)) != 8
                or not set(samples).issubset(image_ids) or
                not re.fullmatch(r"[0-9a-f]{64}", provenance.get("legacy_sha256", "")) or
                (provenance.get("sample_rtol"), provenance.get("sample_atol")) != (.001, .0001)):
            raise ValueError("legacy bank lacks sampled-encode verification")


def verify_eeg(index_path, hashes, frame, x, config):
    """Cross-check merged arrays against source shards, row map and verified UBM release."""
    index = json.loads(index_path.read_text())
    bundles = index["bundles"]
    if (index["schema"] != 1 or index["manifest_path"] != "trials.parquet" or
            index["manifest_sha256"] != hashes["manifest"] or index["features_sha256"] != hashes["features"] or
            not bundles or len(set(bundles)) != len(bundles) or
            any(not re.fullmatch(r"[0-9a-f]{64}", sha) for sha in bundles)):
        raise ValueError("invalid merged EEG index or input hashes")
    rows = pd.DataFrame(index["rows"]).set_index("sample_id")
    if not rows.index.is_unique or set(rows.index) != set(frame.sample_id):
        raise ValueError("invalid merged EEG row map")
    records = frame.set_index("sample_id", drop=False)
    offsets = pd.Series(np.arange(len(frame)), frame.sample_id)
    seen = set()
    for shard in index["shards"]:
        name, sha, prov = shard["path"], shard["sha256"], shard["provenance"]
        if (not re.fullmatch(r"[0-9a-f]{64}", sha) or name != f"shards/{sha}.safetensors" or
                sha256_file(index_path.parent / name) != sha):
            raise ValueError("unverified source EEG shard")
        subset = rows[rows.shard == name].sort_values("row")
        ids_ = subset.index.tolist()
        source = records.loc[ids_]
        if (subset.empty or source.global_run_id.nunique() != 1 or
                subset.row.tolist() != list(range(len(ids_))) or name in seen or
                not subset.fingerprint.eq(digest(prov)).all() or shard["fingerprint"] != digest(prov) or
                prov["window_sha256"] != digest(list(zip(ids_, source.window_start_s, strict=True))) or
                prov["duration_s"] != config["ubm"]["duration_s"] or prov["pooling"] != "mean" or
                prov["model"]["size"] != config["ubm"]["size"] or
                prov["model"]["revision"] != UBM_REVISION or prov["model"]["weights_sha256"] != UBM_WEIGHTS):
            raise ValueError("EEG shard model, timing or sample provenance mismatch")
        reference, _ = read_shard(index_path.parent / name, prov, ids_)
        if not np.array_equal(x[offsets.loc[ids_].to_numpy()], reference):
            raise ValueError("merged features differ from original source shard")
        seen.add(name)
    if seen != set(rows.shard):
        raise ValueError("missing source EEG shards")


def load_inputs(manifest, features, bank, config):
    frame = pd.read_parquet(manifest)
    with safe_open(features, framework="numpy") as f:
        sample_ids, x = ids(f, "sample_ids"), f.get_tensor("pooled")
    with safe_open(bank, framework="numpy") as f:
        image_ids = ids(f, "image_ids")
        verify_bank(f.metadata(), image_ids, config)
        raw, unit = f.get_tensor("global"), f.get_tensor("unit")
    if (x.shape != (len(sample_ids), 768) or x.dtype != np.float32 or not np.isfinite(x).all()
            or raw.shape != (len(image_ids), 768) or unit.shape != raw.shape
            or raw.dtype != np.float32 or unit.dtype != np.float32):
        raise ValueError("expected aligned finite FP32 [n,768] pooled features and targets")
    if not np.allclose(r.unit_rows(raw), unit, atol=1e-6, rtol=1e-5):
        raise ValueError("unit bank differs from normalized raw pooled targets")
    selected, targets = align(frame, sample_ids, image_ids)
    return selected, targets, x, raw, unit, image_ids


def settings(config):
    cfg = yaml.safe_load(config.read_text())
    required = dict(candidate_bank="full_unique", image_disjoint=True, block_by_run=True,
                    control_modes=list(r.MODES), bootstrap_iterations=10000,
                    confidence_level=.95, primary_retrieval_metric="mrr", min_delta_mrr=.005)
    if any(cfg["validation"].get(k) != v for k, v in required.items()):
        raise ValueError("config does not specify the prespecified Stage 2 evaluation")
    return {**required, "seed": cfg["seed"], "alpha": r.ALPHA, "target": "raw global",
            "ranks": "full-bank cosine; deterministic average rank on exact ties",
            "collapse": f"any zero predictions, mean unit variance <= {r.UNIT_VARIANCE_FLOOR}, or <2 distinct top1",
            "versions": {k: version(k) for k in ("numpy", "pandas", "safetensors", "pyarrow")},
            "implementation": [sha256_file(Path(__file__)), sha256_file(Path(r.__file__))]}


def fit_controls(x, target, raw, blocks, seed):
    mean, std = x.mean(0, dtype=np.float64), x.std(0, dtype=np.float64)
    shuf = r.shuffled_targets(target, blocks, seed)
    models = {"random_mean": mean, "random_std": std}
    for mode in r.MODES:
        xx = r.random_features(x.shape, mean, std, seed, "train") if mode == "random" else x
        yy = raw[shuf if mode == "shuffled" else target]
        models.update({f"{mode}.{k}": v for k, v in r.fit_ridge(xx, yy).items()})
    return models, {"seed": seed, "shuffled": "permute training targets within global run",
                    "unchanged_fraction": float(np.mean(shuf == target)),
                    "random": "independent Gaussian coordinates matched to training means and SDs",
                    "train_queries": len(x)}


def score(out, split, data, model, recipe, hashes):
    frame, targets, x, _, unit, images = data
    keep = frame.split.eq(split).to_numpy()
    rows = frame.loc[keep, ["sample_id", "subject_id", "global_run_id", "image_id"]].copy()
    blocks = rows.global_run_id.to_numpy()
    scores, diagnostics, by_run = {}, {}, {}
    for mode in r.MODES:
        xx = x[keep] if mode != "random" else r.random_features(
            (len(rows), x.shape[1]), model["random_mean"], model["random_std"], recipe["seed"], split)
        params = {k.split(".", 1)[1]: v for k, v in model.items() if k.startswith(mode + ".")}
        pred = r.predict(params, xx)
        rank, top = r.ranks(pred, unit, targets[keep])
        scores[mode], diagnostics[mode] = r.metrics(rank), r.collapse(pred, top)
        rows[f"{mode}_rank"] = rank
        rows[f"{mode}_top1"] = np.asarray(images)[top]
        by_run[mode] = {str(b): r.metrics(rank[blocks == b]) for b in np.unique(blocks)}
    intervals = {f"real_minus_{mode}": r.paired_interval(
        rows.real_rank.to_numpy(), rows[f"{mode}_rank"].to_numpy(), blocks,
        recipe["bootstrap_iterations"], recipe["confidence_level"], recipe["seed"])
        for mode in ("shuffled", "random")}
    theoretical = r.chance(len(images))
    result = r.gate(split, scores, intervals, theoretical, diagnostics["real"], recipe["min_delta_mrr"])
    rows.to_parquet(out / "predictions.parquet", index=False)
    write_json(out / "metrics.json", dict(split=split, candidates=len(images), chance=theoretical,
               by_mode=scores, by_run=by_run, diagnostics=diagnostics, bank_sha256=hashes["bank"]))
    write_json(out / "bootstrap.json", intervals)
    write_json(out / "gate.json", {**result, "candidates": len(images), "queries": len(rows),
               "heldout_runs": len(np.unique(blocks)), "inputs_sha256": hashes,
               "real_minus_shuffled": intervals["real_minus_shuffled"], "scores": scores,
               "theoretical_chance": theoretical})
    return result


def artifacts(root):
    return {k: sha256_file(root / k) for k in (
        "checkpoint.safetensors", "controls.json", "predictions.parquet", "metrics.json",
        "bootstrap.json", "gate.json")}


def verify_lock(root, hashes, recipe):
    lock = json.loads((root / "lock.json").read_text())
    if lock != {"inputs": hashes, "recipe": recipe, "artifacts": artifacts(root)}:
        raise ValueError("validation lock mismatch: inputs, recipe, runtime or frozen artifacts changed")
    return digest(lock)


def claim_test(root, lock_id):
    # Atomic across concurrent invocations. Keep the claim on failure: never rescore silently.
    out = root / "test"
    out.mkdir(exist_ok=False)
    write_json(out / "claim.json", {"validation_lock_sha256": lock_id})
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["validate", "test"])
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/ubm_nod.yaml")
    a = p.parse_args(argv)
    root = a.manifest.resolve().parent / "stage2-retrieval"
    val = root / "validation"
    if a.phase == "test" and (root / "test").exists():
        raise FileExistsError(root / "test")
    paths = dict(manifest=a.manifest, features=a.features, bank=a.bank, config=a.config,
                 index=a.manifest.resolve().with_name("index.json"))
    hashes = {k: sha256_file(v) for k, v in paths.items()}
    recipe = settings(a.config)
    if a.phase == "test":
        lock_id = verify_lock(val, hashes, recipe)
    config = yaml.safe_load(a.config.read_text())
    data = load_inputs(a.manifest, a.features, a.bank, config)
    verify_eeg(paths["index"], hashes, data[0], data[2], config)
    if hashes != {k: sha256_file(v) for k, v in paths.items()}:
        raise ValueError("inputs changed during verification")
    if a.phase == "validate":
        with new_directory(val) as stage:
            frame, targets, x, raw, _, _ = data
            t = frame.split.eq("train").to_numpy()
            model, controls = fit_controls(x[t], targets[t], raw, frame.global_run_id.to_numpy()[t], recipe["seed"])
            save_file(model, stage / "checkpoint.safetensors")
            write_json(stage / "controls.json", controls)
            score(stage, "val", data, model, recipe, hashes)
            write_json(stage / "lock.json", {"inputs": hashes, "recipe": recipe, "artifacts": artifacts(stage)})
        print(val / "lock.json")
        return 0
    model = load_file(val / "checkpoint.safetensors")
    if verify_lock(val, hashes, recipe) != lock_id:
        raise ValueError("validation lock changed during verification")
    out = claim_test(root, lock_id)
    result = score(out, "test", data, model, recipe, hashes)
    print(out / "gate.json")
    return 0 if result["stage2_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
