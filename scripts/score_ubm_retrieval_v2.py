#!/usr/bin/env python3
"""Stage 2 v2: locked centered-target token ridge retrieval gate (validate -> one-shot test)."""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from safetensors import safe_open
from safetensors.numpy import load_file, save_file
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mindseye.cache import digest, sha256_file, write_json
from mindseye.inference import retrieval as r
from mindseye.portable_eeg import new_directory

from score_ubm_retrieval import align, ids, verify_bank

REPRESENTATIONS = ("po19_flat", "all_tokens_flat", "mean_all")


def extract_representation(tokens: np.ndarray, channels: list[str], representation: str) -> np.ndarray:
    """Slice deterministic UBM token representation [N, D] from [N, C, T, 768]."""
    if tokens.ndim != 4 or tokens.shape[-1] != 768 or tokens.shape[1] != len(channels):
        raise ValueError(f"unexpected token tensor shape {tokens.shape} for {len(channels)} channels")
    n = len(tokens)
    if representation == "po19_flat":
        idx = [channels.index(ch) for ch in r.PARIETO_OCCIPITAL_19]
        return tokens[:, idx, :, :].reshape(n, -1).astype(np.float64)
    if representation == "all_tokens_flat":
        return tokens.reshape(n, -1).astype(np.float64)
    if representation == "mean_all":
        return tokens.mean(axis=(1, 2), dtype=np.float64)
    raise ValueError(f"unsupported representation: {representation}")


def load_inputs_v2(manifest: Path, tokens_path: Path, bank: Path, config: dict, representation: str):
    frame = pd.read_parquet(manifest)
    with safe_open(tokens_path, framework="numpy") as f:
        sample_ids = ids(f, "sample_ids")
        channels = ids(f, "channels")
        raw_tokens = f.get_tensor("tokens")
    x = extract_representation(raw_tokens, channels, representation)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite values in UBM token representation")
    with safe_open(bank, framework="numpy") as f:
        image_ids = ids(f, "image_ids")
        verify_bank(f.metadata(), image_ids, config)
        raw = f.get_tensor("global").astype(np.float64)
    if raw.shape != (len(image_ids), 768) or not np.isfinite(raw).all():
        raise ValueError("expected finite [N_bank, 768] global RAE targets")
    selected, targets = align(frame, sample_ids, image_ids)
    return selected, targets, x, raw, image_ids, channels


def recipe_v2(config_path: Path, representation: str, min_delta_two_way: float) -> dict:
    cfg = yaml.safe_load(config_path.read_text())
    return {
        "schema": 2,
        "seed": int(cfg["seed"]),
        "representation": representation,
        "target": "train-mean-centered pooled RAE global",
        "alpha_selection": "6-fold contiguous run-grouped CV strictly inside train (centered 2-way)",
        "alphas": [float(a) for a in r.ALPHAS_V2],
        "candidate_bank": "full_unique_centered",
        "image_disjoint": True,
        "block_by_run": True,
        "control_modes": list(r.MODES),
        "bootstrap_iterations": int(cfg["validation"]["bootstrap_iterations"]),
        "confidence_level": float(cfg["validation"]["confidence_level"]),
        "primary_metric": "bank_two_way",
        "min_delta_two_way": float(min_delta_two_way),
        "ranks": "full-bank centered cosine; deterministic average rank on exact ties",
        "collapse": f"any zero predictions, mean unit variance <= {r.UNIT_VARIANCE_FLOOR}, or <2 distinct top1",
        "versions": {k: version(k) for k in ("numpy", "pandas", "safetensors", "pyarrow")},
        "implementation": [sha256_file(Path(__file__)), sha256_file(Path(r.__file__))],
    }


def fit_controls_v2(x_tr: np.ndarray, y_tr_idx: np.ndarray, raw_bank: np.ndarray, blocks_tr: np.ndarray, seed: int):
    y_tr = raw_bank[y_tr_idx]
    best_alpha, cv_scores = r.select_alpha_cv(x_tr, y_tr, blocks_tr, alphas=r.ALPHAS_V2, n_folds=6)
    mean, std = x_tr.mean(0, dtype=np.float64), x_tr.std(0, dtype=np.float64)
    shuf = r.shuffled_targets(y_tr_idx, blocks_tr, seed)
    models = {"random_mean": mean, "random_std": std}
    for mode in r.MODES:
        xx = r.random_features(x_tr.shape, mean, std, seed, "train") if mode == "random" else x_tr
        yy = raw_bank[shuf if mode == "shuffled" else y_tr_idx]
        fitted = r.fit_dual_ridge(xx, yy, alpha=best_alpha)
        models.update({f"{mode}.{k}": v for k, v in fitted.items()})
    controls = {
        "seed": seed,
        "selected_alpha": best_alpha,
        "cv_two_way_by_alpha": {f"{k:g}": v for k, v in cv_scores.items()},
        "shuffled": "permute training targets within global run",
        "unchanged_fraction": float(np.mean(shuf == y_tr_idx)),
        "random": "independent Gaussian coordinates matched to training means and SDs",
        "train_queries": len(x_tr),
    }
    return models, controls


def score_v2(out: Path, split: str, data, model: dict, recipe: dict, hashes: dict):
    frame, targets, x, raw_bank, images, _ = data
    keep = frame.split.eq(split).to_numpy()
    rows = frame.loc[keep, ["sample_id", "subject_id", "global_run_id", "image_id"]].copy()
    blocks = rows.global_run_id.to_numpy()
    n_cand = len(images)

    scores, diagnostics, by_run, extra = {}, {}, {}, {}
    for mode in r.MODES:
        xx = (
            x[keep]
            if mode != "random"
            else r.random_features(
                (len(rows), x.shape[1]), model["random_mean"], model["random_std"], recipe["seed"], split
            )
        )
        params = {k.split(".", 1)[1]: v for k, v in model.items() if k.startswith(mode + ".")}
        pred_c = r.predict_centered(params, xx)
        mu_y = params["intercept"]
        bank_c_unit = r.unit_rows(raw_bank - mu_y)
        rank, top = r.ranks(pred_c, bank_c_unit, targets[keep])

        scores[mode] = r.metrics_v2(rank, n_cand)
        diagnostics[mode] = r.collapse(pred_c, top)
        rows[f"{mode}_rank"] = rank
        rows[f"{mode}_bank_2way"] = r.bank_two_way(rank, n_cand)
        rows[f"{mode}_top1"] = np.asarray(images)[top]
        by_run[mode] = {str(b): r.metrics_v2(rank[blocks == b], n_cand) for b in np.unique(blocks)}

        # Split-internal centered diagnostics (500-way 2-way, R^2, mean per-dim Pearson r)
        yt_c = raw_bank[targets[keep]] - mu_y
        r2 = float(1.0 - np.sum((pred_c - yt_c) ** 2) / np.sum(yt_c ** 2))
        ps, ys = pred_c.std(0), yt_c.std(0)
        ok = (ps > 1e-12) & (ys > 1e-12)
        dim_r = float(
            np.mean(
                np.mean((pred_c[:, ok] - pred_c[:, ok].mean(0)) * (yt_c[:, ok] - yt_c[:, ok].mean(0)), axis=0)
                / (ps[ok] * ys[ok])
            )
        )
        extra[mode] = {
            "split_pairwise_two_way": r.pairwise_two_way(pred_c, yt_c),
            "centered_r2": r2,
            "mean_dim_pearson_r": dim_r,
            "alpha": float(params["alpha"][0]),
        }

    intervals = {}
    for mode in ("shuffled", "random"):
        intervals[f"real_minus_{mode}_two_way"] = r.paired_interval_values(
            rows["real_bank_2way"].to_numpy(),
            rows[f"{mode}_bank_2way"].to_numpy(),
            blocks,
            recipe["bootstrap_iterations"],
            recipe["confidence_level"],
            recipe["seed"],
        )
        intervals[f"real_minus_{mode}_mrr"] = r.paired_interval(
            rows["real_rank"].to_numpy(),
            rows[f"{mode}_rank"].to_numpy(),
            blocks,
            recipe["bootstrap_iterations"],
            recipe["confidence_level"],
            recipe["seed"],
        )

    theoretical = {**r.chance(n_cand), "bank_two_way": 0.5}
    result = r.gate_v2(split, scores, intervals, diagnostics["real"], recipe["min_delta_two_way"])
    rows.to_parquet(out / "predictions.parquet", index=False)
    write_json(
        out / "metrics.json",
        dict(
            split=split,
            candidates=n_cand,
            chance=theoretical,
            by_mode=scores,
            by_run=by_run,
            extra=extra,
            diagnostics=diagnostics,
            bank_sha256=hashes["bank"],
        ),
    )
    write_json(out / "bootstrap.json", intervals)
    write_json(
        out / "gate.json",
        {
            **result,
            "candidates": n_cand,
            "queries": len(rows),
            "heldout_runs": len(np.unique(blocks)),
            "representation": recipe["representation"],
            "selected_alpha": float(model["real.alpha"][0]),
            "inputs_sha256": hashes,
            "real_minus_shuffled_two_way": intervals["real_minus_shuffled_two_way"],
            "real_minus_random_two_way": intervals["real_minus_random_two_way"],
            "scores": scores,
            "extra": extra,
            "theoretical_chance": theoretical,
        },
    )
    return result


def artifacts(root: Path) -> dict[str, str]:
    return {
        k: sha256_file(root / k)
        for k in (
            "checkpoint.safetensors",
            "controls.json",
            "predictions.parquet",
            "metrics.json",
            "bootstrap.json",
            "gate.json",
        )
    }


def verify_lock(root: Path, hashes: dict, recipe: dict) -> str:
    lock = json.loads((root / "lock.json").read_text())
    if lock != {"inputs": hashes, "recipe": recipe, "artifacts": artifacts(root)}:
        raise ValueError("validation lock mismatch: inputs, recipe, runtime or frozen artifacts changed")
    return digest(lock)


def claim_test(root: Path, lock_id: str) -> Path:
    out = root / "test"
    out.mkdir(exist_ok=False)
    write_json(out / "claim.json", {"validation_lock_sha256": lock_id})
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["validate", "test"])
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--tokens", type=Path, required=True)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--representation", choices=REPRESENTATIONS, default="po19_flat")
    p.add_argument("--min-delta-two-way", type=float, default=r.MIN_DELTA_TWO_WAY)
    p.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/ubm_nod.yaml")
    a = p.parse_args(argv)

    root = a.out_dir if a.out_dir is not None else a.manifest.resolve().parent / "stage2-retrieval-v2"
    val = root / "validation"
    if a.phase == "test" and (root / "test").exists():
        raise FileExistsError(root / "test")

    paths = dict(manifest=a.manifest, tokens=a.tokens, bank=a.bank, config=a.config)
    hashes = {k: sha256_file(v) for k, v in paths.items()}
    recipe = recipe_v2(a.config, a.representation, a.min_delta_two_way)
    if a.phase == "test":
        lock_id = verify_lock(val, hashes, recipe)
    config = yaml.safe_load(a.config.read_text())
    data = load_inputs_v2(a.manifest, a.tokens, a.bank, config, a.representation)
    if hashes != {k: sha256_file(v) for k, v in paths.items()}:
        raise ValueError("inputs changed during verification")

    if a.phase == "validate":
        with new_directory(val) as stage:
            frame, targets, x, raw_bank, _, _ = data
            t = frame.split.eq("train").to_numpy()
            model, controls = fit_controls_v2(
                x[t], targets[t], raw_bank, frame.global_run_id.to_numpy()[t], recipe["seed"]
            )
            save_file(model, stage / "checkpoint.safetensors")
            write_json(stage / "controls.json", controls)
            score_v2(stage, "val", data, model, recipe, hashes)
            write_json(stage / "lock.json", {"inputs": hashes, "recipe": recipe, "artifacts": artifacts(stage)})
        print(val / "lock.json")
        return 0

    model = load_file(val / "checkpoint.safetensors")
    if verify_lock(val, hashes, recipe) != lock_id:
        raise ValueError("validation lock changed during verification")
    out = claim_test(root, lock_id)
    result = score_v2(out, "test", data, model, recipe, hashes)
    print(out / "gate.json")
    return 0 if result["stage2_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
