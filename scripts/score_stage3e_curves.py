#!/usr/bin/env python3
"""Gate C: multi-subject learning curves, matched-N ablations, and transfer (validation only)."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
import inspect
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from PIL import Image
from safetensors import safe_open
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import compare_rae_stage3c as c3c
from mindseye.cache import digest, sha256_file, write_json
from mindseye.generation.rae_backend import NATIVE_TRANSFORM, read_stimulus
from mindseye.inference import retrieval as r, spatial as sp
from mindseye.portable_eeg import new_directory
import probe_stage3d_properties as p3d

SUBJECTS = ("sub-01", "sub-02", "sub-03")
ALPHA = 1e5
GAIN = 1.0
SEED = 13
SIZE = 256
DEFAULT_EVAL_PER_RUN = 10
DEFAULT_BOOTSTRAPS = 10_000
MODES = (*r.MODES, "train_mean")
REQUIRED_COLS = (
    "sample_id",
    "image_id",
    "subject_id",
    "global_run_id",
    "split",
    "x_path",
    "x_key",
    "x_row",
    "y_path",
    "y_row",
)
SCOPES = {
    "sub01_val": ("sub-01",),
    "sub02_val": ("sub-02",),
    "sub03_val": ("sub-03",),
    "sub02_sub03_transfer": ("sub-02", "sub-03"),
    "all_dev_val": SUBJECTS,
}

# Curated direct-property groups sliced from probe_stage3d_properties.SHAPES.
_PROP_OFFSETS: dict[str, tuple[int, int, tuple[int, ...]]] = {}
_cursor = 0
for _k, _shape in p3d.SHAPES.items():
    _size = int(np.prod(_shape))
    _PROP_OFFSETS[_k] = (_cursor, _cursor + _size, _shape)
    _cursor += _size
PROP_DIM = _cursor

DIRECT_SCALAR_GROUPS: dict[str, tuple[str, ...]] = {
    "global_mean_luma": ("mean_luma",),
    "global_mean_rgb": ("mean_red", "mean_green", "mean_blue"),
    "global_contrast_luma": ("contrast_luma",),
    "global_edge_density": ("edge_density",),
    "global_luma_gradient": ("luma_right_minus_left", "luma_bottom_minus_top"),
    "global_all": p3d.GLOBAL,
}
DIRECT_SPATIAL_KEYS: tuple[str, ...] = (
    "luma_2x2",
    "rgb_2x2",
    "luma_4x4",
    "rgb_4x4",
    "edge_energy_4x4",
    "luma_8x8",
    "rgb_8x8",
)

HEADLINE_DIRECT = (
    "global_mean_luma.pearson_r",
    "global_mean_luma.nmse",
    "global_mean_rgb.pearson_r",
    "global_all.pearson_r",
    "global_all.nmse",
    "luma_2x2.residual_cos",
    "luma_2x2.residual_nmse",
    "luma_4x4.residual_cos",
    "luma_4x4.residual_nmse",
    "rgb_4x4.residual_cos",
    "rgb_4x4.residual_nmse",
    "edge_energy_4x4.residual_cos",
    "luma_8x8.residual_cos",
)
HEADLINE_LATENT = (
    "patch_centered_cos",
    "spatial_specificity",
    "normalized_mse",
    "residual_patch_cos",
    "residual_normalized_mse",
    "residual_localization_margin",
    "residual_localization_2way",
    "pred_residual_rms",
    "pooled_2way",
)
HEADLINE_DECODED = (
    "ssim",
    "pixel_pearson_r",
    "pixel_mae",
    "pixel_residual_pearson_r",
    "pixel_residual_normalized_mse",
    "luma_global_mae",
    "luma_3x3_mae",
    "luma_3x3_corr",
    "luma_4x4_corr",
    "rgb_4x4_corr",
    "clipped_fraction",
)
HEADLINE_DECODED_LATENT = HEADLINE_LATENT + HEADLINE_DECODED


def _higher_is_better(metric: str) -> bool | None:
    lower_tokens = ("mae", "nmse", "normalized_mse", "clipped_fraction")
    if any(tok in metric for tok in lower_tokens):
        return False
    if metric == "pred_residual_rms":
        return None
    return True


def _backend(kind: str, device: str):
    from mindseye.generation.recovery_rae import RecoveryRAE

    return RecoveryRAE(kind, device=device)


def _num(x) -> float | None:
    v = float(x)
    return float(f"{v:.9g}") if np.isfinite(v) else None


def _resolve_path(raw: str, base_dir: Path) -> Path:
    if not isinstance(raw, str) or not raw:
        raise ValueError(f"invalid path entry in cohort: {raw!r}")
    p = Path(raw)
    return p if p.is_absolute() else (base_dir / p).resolve()


def _parse_int_list(raw: str, name: str) -> tuple[int, ...]:
    vals = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    if not vals or any(v < 2 for v in vals) or list(vals) != sorted(set(vals)):
        raise ValueError(f"{name} must be strictly increasing integers >= 2, got {raw!r}")
    return vals


def _load_cohort(cohort_path: Path) -> tuple[pd.DataFrame, dict]:
    """Read sub-01/sub-02/sub-03 train/val rows only; strictly exclude test and check leakage."""
    raw = pd.read_parquet(cohort_path)
    missing = [col for col in REQUIRED_COLS if col not in raw.columns]
    if missing:
        raise ValueError(f"cohort parquet missing required columns: {missing}")

    total_rows = len(raw)
    excluded_subjects = sorted(set(raw.subject_id.dropna().astype(str)) - set(SUBJECTS))
    frame = raw.loc[raw.subject_id.isin(SUBJECTS)].copy()
    if frame.empty:
        raise ValueError(f"cohort contains no rows for {SUBJECTS}")

    excluded_invalid = 0
    if "valid" in frame.columns:
        if not pd.api.types.is_bool_dtype(frame.valid):
            raise ValueError("cohort 'valid' column must be boolean when present")
        excluded_invalid = int((~frame.valid).sum())
        frame = frame.loc[frame.valid].copy()

    if frame[list(REQUIRED_COLS)].isna().any().any():
        raise ValueError("cohort contains NaN in required columns for selected subjects")

    allowed_splits = {"train", "val", "test"}
    bad_splits = set(frame.split.unique()) - allowed_splits
    if bad_splits:
        raise ValueError(f"unexpected split values in selected subjects: {sorted(bad_splits)}")

    # Check cross-split image leakage BEFORE excluding test (metadata only, never reading test files).
    if frame.groupby("image_id").split.nunique().gt(1).any():
        leaked = frame.groupby("image_id").split.nunique()
        examples = leaked[leaked > 1].index[:5].tolist()
        raise ValueError(f"image identity shared across splits in selected subjects: {examples}")

    excluded_test = int(frame.split.eq("test").sum())
    rows = frame.loc[frame.split.isin(("train", "val"))].copy()
    if rows.empty:
        raise ValueError("no train/val rows remaining after excluding test")

    if rows.sample_id.duplicated().any():
        raise ValueError("duplicate sample_id in selected train/val cohort")
    if (
        not pd.api.types.is_integer_dtype(rows.global_run_id)
        or not pd.api.types.is_integer_dtype(rows.x_row)
        or not pd.api.types.is_integer_dtype(rows.y_row)
    ):
        raise ValueError("global_run_id, x_row, and y_row must be integer columns")
    if (rows.x_row < 0).any() or (rows.y_row < 0).any():
        raise ValueError("x_row and y_row must be non-negative")
    if any(not isinstance(s, str) or not s or Path(s).name != s for s in rows.image_id):
        raise ValueError("image_id must be nonempty basename strings")

    for sub in SUBJECTS:
        sub_rows = rows.loc[rows.subject_id.eq(sub)]
        if sub_rows.loc[sub_rows.split.eq("train")].empty or sub_rows.loc[sub_rows.split.eq("val")].empty:
            raise ValueError(f"Gate C requires both train and val rows for {sub}")
        n_val_runs = sub_rows.loc[sub_rows.split.eq("val"), "global_run_id"].nunique()
        if n_val_runs < 2:
            raise ValueError(f"Gate C requires >= 2 validation runs for {sub}, got {n_val_runs}")

    base_dir = cohort_path.resolve().parent
    rows["x_path_resolved"] = [str(_resolve_path(p, base_dir)) for p in rows.x_path]
    rows["y_path_resolved"] = [str(_resolve_path(p, base_dir)) for p in rows.y_path]
    rows["block_id"] = [f"{s}:r{int(g):02d}" for s, g in zip(rows.subject_id, rows.global_run_id, strict=True)]
    rows = rows.sort_values(["subject_id", "global_run_id", "sample_id"]).reset_index(drop=True)

    meta = {
        "total_parquet_rows": int(total_rows),
        "excluded_subjects": excluded_subjects,
        "excluded_invalid_rows": excluded_invalid,
        "excluded_test_rows": excluded_test,
        "selected_subjects": list(SUBJECTS),
        "by_subject": {
            sub: {
                split: {
                    "trials": int(len(g)),
                    "unique_images": int(g.image_id.nunique()),
                    "runs": sorted(int(x) for x in g.global_run_id.unique()),
                }
                for split, g in rows.loc[rows.subject_id.eq(sub)].groupby("split", sort=True)
            }
            for sub in SUBJECTS
        },
    }
    return rows, meta


def _extract_channels(header: dict, x_key: str, path: Path) -> list[str]:
    raw = header.get(f"{x_key}_channels") or header.get("channels") or header.get("channel_names")
    if raw is None:
        raise ValueError(f"EEG safetensor lacks channel metadata for key '{x_key}': {path}")
    channels = json.loads(raw)
    if (
        not isinstance(channels, list)
        or not channels
        or any(not isinstance(ch, str) or not ch for ch in channels)
        or len(set(channels)) != len(channels)
    ):
        raise ValueError(f"invalid channel metadata in {path}")
    return channels


def _load_eeg_features(rows: pd.DataFrame, row_chunk: int = 64) -> tuple[np.ndarray, dict]:
    """Read PO19 features in canonical retrieval.PARIETO_OCCIPITAL_19 order from 62-ch or PO19 shards."""
    groups = rows.groupby(["x_path_resolved", "x_key"], sort=True)
    x_out: np.ndarray | None = None
    tail_shape: tuple[int, ...] | None = None
    file_info: dict[str, dict] = {}

    for (x_path_str, x_key), group in groups:
        x_path = Path(x_path_str)
        with safe_open(x_path, framework="pt", device="cpu") as f:
            header = f.metadata() or {}
            channels = _extract_channels(header, x_key, x_path)
            if x_key not in f.keys():
                raise ValueError(f"missing x_key '{x_key}' in {x_path}")
            src = f.get_slice(x_key)
            shape = src.get_shape()
            if len(shape) < 3 or shape[1] != len(channels):
                raise ValueError(f"expected [N, C, ...] for {x_key} in {x_path}, got {shape} for {len(channels)} channels")
            missing_ch = [ch for ch in r.PARIETO_OCCIPITAL_19 if ch not in channels]
            if missing_ch:
                raise ValueError(f"missing PO19 channels {missing_ch} in {x_path}")
            po_idx = [channels.index(ch) for ch in r.PARIETO_OCCIPITAL_19]

            n_file = shape[0]
            cur_tail = tuple(shape[2:])
            if tail_shape is None:
                tail_shape = cur_tail
                feat_dim = len(po_idx) * int(np.prod(tail_shape))
                x_out = np.empty((len(rows), feat_dim), dtype=np.float32)
            elif cur_tail != tail_shape:
                raise ValueError(f"inconsistent EEG token tail shape across files: {cur_tail} vs {tail_shape}")

            stored_sids = json.loads(header["sample_ids"]) if "sample_ids" in header else None
            if stored_sids is not None and len(stored_sids) != n_file:
                raise ValueError(f"sample_ids metadata length mismatch in {x_path}")

            # Sort by x_row for sequential disk access.
            order = group.sort_values("x_row")
            dest_idx = order.index.to_numpy()
            src_rows = order.x_row.to_numpy()
            if int(src_rows.max()) >= n_file:
                raise ValueError(f"x_row out of bounds for {x_path}: max={src_rows.max()}, n={n_file}")
            if stored_sids is not None:
                for sid, r_idx in zip(order.sample_id, src_rows, strict=True):
                    if stored_sids[int(r_idx)] != sid:
                        raise ValueError(f"sample_id mismatch at {x_path}[{r_idx}]: {stored_sids[int(r_idx)]} != {sid}")

            assert x_out is not None
            for i in range(0, len(order), row_chunk):
                sl = slice(i, i + row_chunk)
                batch = src[src_rows[sl].tolist()][:, po_idx].float().numpy()
                batch_flat = batch.reshape(len(batch), -1)
                if not np.isfinite(batch_flat).all():
                    raise ValueError(f"nonfinite EEG PO19 features in {x_path} (key={x_key})")
                x_out[dest_idx[sl]] = batch_flat

            file_info[f"{x_path}::{x_key}"] = {
                "path": str(x_path),
                "x_key": x_key,
                "sha256": sha256_file(x_path),
                "source_channels": len(channels),
                "selected_rows": int(len(order)),
                "reordered_to_po19": channels != list(r.PARIETO_OCCIPITAL_19),
            }

    assert x_out is not None
    return x_out, file_info


def _validate_grid_files(rows: pd.DataFrame, backend) -> tuple[tuple[int, int, int], dict[str, str], dict]:
    """Validate canonical 'grids' geometry, bounds, and optional provenance metadata across all y_paths."""
    expected_shape = tuple(int(v) for v in backend.latent_shape)
    expected_shas: dict[str, str] = {}
    y_info: dict[str, dict] = {}

    for y_path_str, group in rows.groupby("y_path_resolved", sort=True):
        y_path = Path(y_path_str)
        with safe_open(y_path, framework="pt", device="cpu") as f:
            header = f.metadata() or {}
            if "grids" not in f.keys():
                raise ValueError(f"target safetensor missing canonical 'grids' key: {y_path}")
            src = f.get_slice("grids")
            shape = src.get_shape()
            if len(shape) != 4 or tuple(shape[1:]) != expected_shape or src.get_dtype() not in ("F16", "BF16", "F32"):
                raise ValueError(f"grid shape/dtype mismatch in {y_path}: got {shape}/{src.get_dtype()}, expected [N, *{expected_shape}]")
            if "model" in header and header["model"] != backend.model_id:
                raise ValueError(f"grid model mismatch in {y_path}: {header['model']} != {backend.model_id}")
            if "revision" in header and header["revision"] != backend.revision:
                raise ValueError(f"grid revision mismatch in {y_path}: {header['revision']} != {backend.revision}")
            if "native_transform" in header and header["native_transform"] != NATIVE_TRANSFORM:
                raise ValueError(f"grid native_transform mismatch in {y_path}")

            n_file = shape[0]
            y_rows = group.y_row.to_numpy()
            if int(y_rows.max()) >= n_file:
                raise ValueError(f"y_row out of bounds in {y_path}: max={y_rows.max()}, n={n_file}")

            stored_ids = json.loads(header["image_ids"]) if "image_ids" in header else None
            if stored_ids is not None:
                if len(stored_ids) != n_file:
                    raise ValueError(f"image_ids length mismatch in {y_path}")
                for img_id, r_idx in zip(group.image_id, y_rows, strict=True):
                    if stored_ids[int(r_idx)] != img_id:
                        raise ValueError(f"image_id mismatch at {y_path}[{r_idx}]: {stored_ids[int(r_idx)]} != {img_id}")

            stored_shas = json.loads(header["source_sha256"]) if "source_sha256" in header else None
            if stored_shas is not None:
                if (
                    not isinstance(stored_shas, list)
                    or len(stored_shas) != n_file
                    or any(not isinstance(h, str) or not re.fullmatch(r"[0-9a-f]{64}", h) for h in stored_shas)
                ):
                    raise ValueError(f"invalid source_sha256 metadata in {y_path}")
                for img_id, r_idx in zip(group.image_id, y_rows, strict=True):
                    h = stored_shas[int(r_idx)]
                    prev = expected_shas.setdefault(img_id, h)
                    if prev != h:
                        raise ValueError(f"conflicting source_sha256 for {img_id} across grid files")

            y_info[str(y_path)] = {
                "path": str(y_path),
                "sha256": sha256_file(y_path),
                "dtype": src.get_dtype(),
                "latent_shape": list(expected_shape),
                "selected_rows": int(len(group)),
            }

    return expected_shape, expected_shas, y_info


def _gather_grids(rows: pd.DataFrame, grid_shape: tuple[int, int, int], row_chunk: int = 64) -> torch.Tensor:
    """Gather a small evaluation subset of ground-truth grids to CPU FP32."""
    out = torch.empty((len(rows), *grid_shape), dtype=torch.float32)
    indexed = rows.reset_index(drop=True)
    for y_path_str, group in indexed.groupby("y_path_resolved", sort=True):
        order = group.sort_values("y_row")
        dest_idx = order.index.to_numpy()
        src_rows = order.y_row.to_numpy()
        with safe_open(y_path_str, framework="pt", device="cpu") as f:
            src = f.get_slice("grids")
            for i in range(0, len(order), row_chunk):
                sl = slice(i, i + row_chunk)
                chunk = src[src_rows[sl].tolist()].to(torch.float32)
                if not torch.isfinite(chunk).all():
                    raise ValueError(f"nonfinite validation grids in {y_path_str}")
                out[dest_idx[sl]] = chunk
    return out


def _nested_subject_orders(train_df: pd.DataFrame, seed: int) -> dict[str, np.ndarray]:
    """Run-stratified seeded round-robin ordering per subject so every prefix is run-balanced and nested."""
    orders: dict[str, np.ndarray] = {}
    for sub_idx, sub in enumerate(SUBJECTS):
        sub_df = train_df.loc[train_df.subject_id.eq(sub)]
        run_lists = []
        for run_id, grp in sub_df.groupby("global_run_id", sort=True):
            rng = np.random.default_rng(np.random.SeedSequence([seed, sub_idx, int(run_id), 101]))
            run_lists.append(rng.permutation(grp.index.to_numpy()))
        run_order_rng = np.random.default_rng(np.random.SeedSequence([seed, sub_idx, 202]))
        run_perm = run_order_rng.permutation(len(run_lists))
        run_lists = [run_lists[i] for i in run_perm]
        max_len = max(len(a) for a in run_lists)
        interleaved = [int(arr[d]) for d in range(max_len) for arr in run_lists if d < len(arr)]
        orders[sub] = np.asarray(interleaved, dtype=int)
    return orders


@dataclass(frozen=True)
class ConditionSpec:
    name: str
    family: str
    requested_n: int
    train_indices: np.ndarray  # indices into train_df (sorted ascending)
    train_counts_by_subject: dict[str, int]
    train_subjects: tuple[str, ...]
    unseen_eval_subjects: tuple[str, ...]


def _make_condition(
    name: str,
    family: str,
    requested_n: int,
    per_sub_counts: dict[str, int],
    orders: dict[str, np.ndarray],
) -> ConditionSpec:
    chosen = []
    actual_counts = {}
    for sub in SUBJECTS:
        k = min(int(per_sub_counts.get(sub, 0)), len(orders[sub]))
        if k > 0:
            chosen.append(orders[sub][:k])
        actual_counts[sub] = k
    if not chosen:
        raise ValueError(f"condition {name} selected zero training rows")
    idx = np.sort(np.concatenate(chosen))
    if len(idx) < 2:
        raise ValueError(f"condition {name} needs >= 2 training rows, got {len(idx)}")
    train_subs = tuple(s for s in SUBJECTS if actual_counts[s] > 0)
    unseen = tuple(s for s in SUBJECTS if actual_counts[s] == 0)
    return ConditionSpec(
        name=name,
        family=family,
        requested_n=int(requested_n),
        train_indices=idx,
        train_counts_by_subject=actual_counts,
        train_subjects=train_subs,
        unseen_eval_subjects=unseen,
    )


def _build_conditions(
    orders: dict[str, np.ndarray],
    sub01_sizes: tuple[int, ...],
    mixed_sizes: tuple[int, ...],
    ablation_per_subject: int,
) -> list[ConditionSpec]:
    conds: list[ConditionSpec] = []

    # 1. Nested sub01-only learning curve.
    sub01_specs = []
    for n in sub01_sizes:
        spec = _make_condition(f"sub01_n{n}", "sub01_only", n, {"sub-01": n}, orders)
        sub01_specs.append(spec)
        conds.append(spec)
    for prev, cur in zip(sub01_specs, sub01_specs[1:], strict=False):
        if not set(prev.train_indices).issubset(cur.train_indices) or len(prev.train_indices) >= len(cur.train_indices):
            raise ValueError(
                f"sub01 curve is not strictly nested: {prev.name} ({len(prev.train_indices)}) vs "
                f"{cur.name} ({len(cur.train_indices)}). Available sub-01 train={len(orders['sub-01'])}."
            )

    # 2. Nested 3-subject mixed learning curve (balanced 1/3 per subject).
    mixed_specs = []
    for n in mixed_sizes:
        base, rem = divmod(n, len(SUBJECTS))
        counts = {s: base + (1 if i < rem else 0) for i, s in enumerate(SUBJECTS)}
        spec = _make_condition(f"mixed_n{n}", "mixed_3sub", n, counts, orders)
        mixed_specs.append(spec)
        conds.append(spec)
    for prev, cur in zip(mixed_specs, mixed_specs[1:], strict=False):
        if not set(prev.train_indices).issubset(cur.train_indices) or len(prev.train_indices) >= len(cur.train_indices):
            raise ValueError(
                f"mixed curve is not strictly nested: {prev.name} ({len(prev.train_indices)}) vs "
                f"{cur.name} ({len(cur.train_indices)})."
            )

    # 3. Matched sample-size ablation: new-subject vs more same-subject at N = 2 * ablation_per_subject.
    n_abl = 2 * ablation_per_subject
    existing_names = {c.name for c in conds}
    if f"sub01_n{n_abl}" not in existing_names:
        conds.append(_make_condition(f"sub01_n{n_abl}", "sub01_ablation_ref", n_abl, {"sub-01": n_abl}, orders))
    conds.append(
        _make_condition(
            f"ablation_sub01_sub02_n{n_abl}",
            "matched_n_ablation",
            n_abl,
            {"sub-01": ablation_per_subject, "sub-02": ablation_per_subject},
            orders,
        )
    )
    conds.append(
        _make_condition(
            f"ablation_sub01_sub03_n{n_abl}",
            "matched_n_ablation",
            n_abl,
            {"sub-01": ablation_per_subject, "sub-03": ablation_per_subject},
            orders,
        )
    )

    # 4. 2-source -> third-dev-subject zero-shot transfer.
    for target_sub in SUBJECTS:
        sources = {s: len(orders[s]) for s in SUBJECTS if s != target_sub}
        conds.append(
            _make_condition(
                f"transfer_2src_to_{target_sub.replace('-', '')}",
                "transfer_2src",
                sum(sources.values()),
                sources,
                orders,
            )
        )

    return conds


def _select_eval_subset(val_df: pd.DataFrame, eval_per_run: int, seed: int) -> np.ndarray:
    """Deterministic seeded selection of up to eval_per_run validation trials per (subject_id, global_run_id)."""
    if eval_per_run <= 0:
        return np.arange(len(val_df), dtype=int)
    selected = []
    for sub_idx, sub in enumerate(SUBJECTS):
        sub_df = val_df.loc[val_df.subject_id.eq(sub)]
        for run_id, grp in sub_df.groupby("global_run_id", sort=True):
            idx = grp.index.to_numpy()
            if len(idx) <= eval_per_run:
                selected.extend(idx.tolist())
            else:
                rng = np.random.default_rng(np.random.SeedSequence([seed, sub_idx, int(run_id), 303]))
                pick = rng.choice(idx, size=eval_per_run, replace=False)
                selected.extend(sorted(int(v) for v in pick))
    return np.asarray(sorted(selected), dtype=int)


def _within_block_derangement(image_ids: np.ndarray, blocks: np.ndarray, seed: int) -> np.ndarray:
    """Bijective within-(subject, run) row permutation minimizing unchanged image_ids."""
    rng = np.random.default_rng(seed)
    n = len(image_ids)
    perm = np.arange(n, dtype=int)
    for block in np.unique(blocks):
        rows = np.flatnonzero(blocks == block)
        labels, counts = np.unique(image_ids[rows], return_counts=True)
        order = np.concatenate(
            [rng.permutation(rows[image_ids[rows] == label]) for label in rng.permutation(labels)]
        )
        perm[order] = np.roll(order, int(counts.max()))
    return perm


def _random_x(shape: tuple[int, int], mean: np.ndarray, std: np.ndarray, seed: int, split: str) -> np.ndarray:
    """Chunked FP32 train-coordinate-matched Gaussian features using retrieval's split-specific streams."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, {"train": 0, "val": 1}[split]]))
    x = np.empty(shape, dtype=np.float32)
    for i in range(0, shape[0], 32):
        blk = x[i : i + 32]
        blk[:] = rng.standard_normal(blk.shape) * std + mean
    return x


@torch.inference_mode()
def _condition_weights(
    x_tr: np.ndarray,
    x_val: np.ndarray,
    train_sub_df: pd.DataFrame,
    device: str,
    seed: int,
) -> tuple[torch.Tensor, float]:
    """Compute [3 * N_val, N_tr] ridge weights for real, within-subject-run shuffled, and matched random."""
    if c3c.ALPHA != ALPHA:
        raise ValueError(f"expected fixed ridge alpha={ALPHA}, got {c3c.ALPHA}")
    w_real = c3c._ridge_weights(x_tr, x_val, device)
    images = train_sub_df.image_id.to_numpy()
    blocks = train_sub_df.block_id.to_numpy()
    perm = _within_block_derangement(images, blocks, seed)
    unchanged = float(np.mean(images[perm] == images))
    w_shuf = torch.zeros_like(w_real).index_add_(1, torch.from_numpy(perm), w_real)

    mean_x = x_tr.mean(0, dtype=np.float64)
    std_x = x_tr.std(0, dtype=np.float64)
    w_rand = c3c._ridge_weights(
        _random_x(x_tr.shape, mean_x, std_x, seed, "train"),
        _random_x(x_val.shape, mean_x, std_x, seed, "val"),
        device,
    )
    return torch.cat([w_real, w_shuf, w_rand], dim=0), unchanged


def _compute_all_train_means(
    train_df: pd.DataFrame,
    conditions: list[ConditionSpec],
    grid_shape: tuple[int, int, int],
    row_chunk: int = 64,
) -> dict[str, torch.Tensor]:
    """Single streaming CPU pass over y_paths to compute exact FP64-accumulated train means for all conditions."""
    sums = {c.name: torch.zeros(grid_shape, dtype=torch.float64) for c in conditions}
    n_train = len(train_df)
    membership = np.zeros((len(conditions), n_train), dtype=bool)
    for ci, c in enumerate(conditions):
        membership[ci, c.train_indices] = True

    for y_path_str, group in train_df.groupby("y_path_resolved", sort=True):
        order = group.sort_values("y_row")
        train_pos = order.index.to_numpy()
        y_rows = order.y_row.to_numpy()
        with safe_open(y_path_str, framework="pt", device="cpu") as f:
            src = f.get_slice("grids")
            for i in range(0, len(order), row_chunk):
                sl = slice(i, i + row_chunk)
                chunk_pos = train_pos[sl]
                active = [ci for ci in range(len(conditions)) if membership[ci, chunk_pos].any()]
                if not active:
                    continue
                chunk = src[y_rows[sl].tolist()].to(torch.float32)
                if not torch.isfinite(chunk).all():
                    raise ValueError(f"nonfinite training grids in {y_path_str}")
                for ci in active:
                    local_mask = membership[ci, chunk_pos]
                    sums[conditions[ci].name] += chunk[torch.from_numpy(local_mask)].sum(dim=0, dtype=torch.float64)

    return {c.name: (sums[c.name] / len(c.train_indices)).to(torch.float32) for c in conditions}


@torch.inference_mode()
def _predict_grids_streamed(
    train_df: pd.DataFrame,
    cond: ConditionSpec,
    weights_eval: torch.Tensor,  # [3 * N_eval, N_tr]
    train_mean: torch.Tensor,  # [C, H, W]
    device: str,
    row_chunk: int = 64,
    channels_per_chunk: int = 16,
) -> dict[str, torch.Tensor]:
    """Stream training grids in row & channel chunks; never hold the subject grid bank on GPU."""
    c_dim, h_dim, w_dim = train_mean.shape
    n_out = len(weights_eval)
    n_eval = n_out // len(r.MODES)
    pred = torch.zeros((n_out, c_dim, h_dim, w_dim), dtype=torch.float32)

    sub = train_df.iloc[cond.train_indices].copy()
    sub["col_idx"] = np.arange(len(cond.train_indices), dtype=int)

    for y_path_str, group in sub.groupby("y_path_resolved", sort=True):
        order = group.sort_values("y_row")
        y_rows = order.y_row.to_numpy()
        col_idx = order.col_idx.to_numpy()
        with safe_open(y_path_str, framework="pt", device="cpu") as f:
            src = f.get_slice("grids")
            for i in range(0, len(order), row_chunk):
                sl = slice(i, i + row_chunk)
                chunk_cpu = src[y_rows[sl].tolist()]
                if not torch.isfinite(chunk_cpu).all():
                    raise ValueError(f"nonfinite training grids in {y_path_str}")
                w_sub = weights_eval[:, col_idx[sl].tolist()].to(device, dtype=torch.float32)
                for ch in range(0, c_dim, channels_per_chunk):
                    csl = slice(ch, ch + channels_per_chunk)
                    y_sl = chunk_cpu[:, csl].to(device, dtype=torch.float32).reshape(len(chunk_cpu), -1)
                    mu_sl = train_mean[csl].to(device, dtype=torch.float32).reshape(1, -1)
                    delta = (w_sub @ (y_sl - mu_sl)).reshape(n_out, -1, h_dim, w_dim)
                    pred[:, csl] += (GAIN * delta).cpu()

    pred += train_mean.unsqueeze(0)
    by_mode = dict(zip(r.MODES, pred.chunk(len(r.MODES)), strict=True))
    by_mode["train_mean"] = train_mean.expand(n_eval, -1, -1, -1)
    return by_mode


def _build_property_bank(
    image_dir: Path,
    image_ids: list[str],
    expected_shas: dict[str, str],
    eval_image_set: set[str],
    size: int,
) -> tuple[np.ndarray, dict[str, torch.Tensor], str]:
    """Read each unique train/val JPEG once; compute direct pixel properties and cache resized eval RGB."""
    def one(ident: str):
        path = image_dir / f"{ident}.JPEG"
        im, sha = read_stimulus(path)
        exp = expected_shas.get(ident)
        if exp is not None and sha != exp:
            raise ValueError(f"JPEG SHA256 differs from cached grid metadata for {ident}")
        resized = np.asarray(im.resize((size, size), Image.Resampling.BICUBIC), dtype=np.uint8)
        props = p3d.image_properties(resized)
        vec = np.concatenate([np.ravel(props[key]) for key in p3d.SHAPES]).astype(np.float64)
        rgb_u8 = torch.from_numpy(resized.copy()).permute(2, 0, 1) if ident in eval_image_set else None
        return ident, vec, sha, rgb_u8

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(one, image_ids))

    vectors = np.stack([item[1] for item in results], axis=0)
    shas = [(item[0], item[2]) for item in results]
    eval_rgb = {item[0]: item[3] for item in results if item[3] is not None}
    return vectors, eval_rgb, digest(sorted(shas))


def _slice_group(arr: np.ndarray, keys: tuple[str, ...]) -> np.ndarray:
    if len(keys) == 1:
        lo, hi, shape = _PROP_OFFSETS[keys[0]]
        return arr[:, lo:hi].reshape(len(arr), *shape)
    parts = [arr[:, _PROP_OFFSETS[k][0] : _PROP_OFFSETS[k][1]] for k in keys]
    return np.concatenate(parts, axis=1)


def _block_stats_for_array(
    pred: np.ndarray,
    truth: np.ndarray,
    train_mean: np.ndarray,
    block_groups: list[np.ndarray],
    is_spatial_residual: bool,
) -> dict[str, np.ndarray]:
    """Compute additive sufficient statistics per validation run block for exact pooled & bootstrap scoring."""
    p = pred.reshape(len(pred), -1)
    t = truth.reshape(len(truth), -1)
    mu = train_mean.reshape(1, -1)
    # Fixed origin stabilizes second moments across blocks.
    a, b = p - p[:1], t - t[:1]
    err = ((p - t) ** 2).sum(axis=1)
    base = ((t - mu) ** 2).sum(axis=1)
    mae = np.abs(p - t).mean(axis=1)

    cos_num = None
    cos_den = None
    if is_spatial_residual:
        pn = np.linalg.norm(p, axis=1)
        tn = np.linalg.norm(t, axis=1)
        tol = np.sqrt(p.shape[1]) * p3d.EPS
        cos = np.divide((p * t).sum(axis=1), pn * tn, out=np.zeros(len(t)), where=(pn > tol) & (tn > tol))
        cos_num = np.clip(cos, -1.0, 1.0) * (tn > tol)
        cos_den = (tn > tol).astype(np.float64)

    k = len(block_groups)
    d = p.shape[1]
    out = {
        "n": np.empty(k, dtype=np.float64),
        "sp": np.empty((k, d), dtype=np.float64),
        "st": np.empty((k, d), dtype=np.float64),
        "pp": np.empty((k, d), dtype=np.float64),
        "tt": np.empty((k, d), dtype=np.float64),
        "pt": np.empty((k, d), dtype=np.float64),
        "err": np.empty(k, dtype=np.float64),
        "base": np.empty(k, dtype=np.float64),
        "mae": np.empty(k, dtype=np.float64),
        "d": np.array(d, dtype=np.int64),
    }
    if is_spatial_residual:
        out["cos_num"] = np.empty(k, dtype=np.float64)
        out["cos_den"] = np.empty(k, dtype=np.float64)

    for bi, g in enumerate(block_groups):
        out["n"][bi] = float(len(g))
        out["sp"][bi] = a[g].sum(axis=0)
        out["st"][bi] = b[g].sum(axis=0)
        out["pp"][bi] = (a[g] * a[g]).sum(axis=0)
        out["tt"][bi] = (b[g] * b[g]).sum(axis=0)
        out["pt"][bi] = (a[g] * b[g]).sum(axis=0)
        out["err"][bi] = float(err[g].sum())
        out["base"][bi] = float(base[g].sum())
        out["mae"][bi] = float(mae[g].sum())
        if is_spatial_residual:
            assert cos_num is not None and cos_den is not None
            out["cos_num"][bi] = float(cos_num[g].sum())
            out["cos_den"][bi] = float(cos_den[g].sum())
    return out


def _metrics_from_stats(stats: dict[str, np.ndarray], weights: np.ndarray) -> dict[str, np.ndarray]:
    """Evaluate metrics for weight matrix [M, K] over K blocks (vectorized for pooled, per-run, and bootstrap)."""
    n = weights @ stats["n"]  # [M]
    n_col = n[:, None]
    sp_v = weights @ stats["sp"]
    st_v = weights @ stats["st"]
    pp_v = weights @ stats["pp"]
    tt_v = weights @ stats["tt"]
    pt_v = weights @ stats["pt"]

    vp = pp_v - (sp_v * sp_v) / n_col
    vt = tt_v - (st_v * st_v) / n_col
    for v, sq in ((vp, pp_v), (vt, tt_v)):
        v[v <= n_col * (p3d.EPS ** 2) + 32.0 * np.finfo(float).eps * sq] = 0.0
    cov = pt_v - (sp_v * st_v) / n_col
    denom = np.sqrt(vp * vt)
    corr = np.divide(cov, denom, out=np.full_like(cov, np.nan), where=denom > 0.0)
    corr = np.clip(corr, -1.0, 1.0)
    valid = np.isfinite(corr).sum(axis=1)
    pearson_r = np.divide(np.nansum(corr, axis=1), valid, out=np.full(len(n), np.nan), where=valid > 0)

    err = weights @ stats["err"]
    base = weights @ stats["base"]
    d = int(stats["d"])
    r2 = 1.0 - np.divide(err, vt.sum(axis=1), out=np.full(len(n), np.nan), where=vt.sum(axis=1) > 0.0)
    nmse = np.divide(err, base, out=np.full(len(n), np.nan), where=base > n * d * (p3d.EPS ** 2))
    mae = np.divide(weights @ stats["mae"], n, out=np.full(len(n), np.nan), where=n > 0.0)

    res = {"pearson_r": pearson_r, "r2": r2, "nmse": nmse, "mae": mae}
    if "cos_num" in stats:
        c_num = weights @ stats["cos_num"]
        c_den = weights @ stats["cos_den"]
        res["residual_cos"] = np.divide(c_num, c_den, out=np.full(len(n), np.nan), where=c_den > 0.0)
    return res


def _score_direct_properties_condition(
    weights_all: torch.Tensor,
    prop_bank: np.ndarray,
    train_img_idx: np.ndarray,
    val_img_idx: np.ndarray,
    block_groups: list[np.ndarray],
) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """Predict direct pixel properties on ALL validation trials and compute block sufficient stats."""
    y_tr = prop_bank[train_img_idx]
    mu_y = y_tr.mean(axis=0)
    yc = y_tr - mu_y
    w_np = weights_all.numpy().astype(np.float64)
    n_val = len(val_img_idx)
    pred_stack = (w_np @ yc) + mu_y
    preds = dict(zip(r.MODES, np.split(pred_stack, len(r.MODES)), strict=True))
    preds["train_mean"] = np.broadcast_to(mu_y, (n_val, prop_bank.shape[1]))
    truth = prop_bank[val_img_idx]

    stats_by_mode: dict[str, dict[str, dict[str, np.ndarray]]] = {m: {} for m in MODES}

    for group_name, keys in DIRECT_SCALAR_GROUPS.items():
        t_g = _slice_group(truth, keys)
        mu_g = _slice_group(mu_y[None], keys)
        for m in MODES:
            p_g = _slice_group(preds[m], keys)
            stats_by_mode[m][group_name] = _block_stats_for_array(p_g, t_g, mu_g, block_groups, False)

    for key in DIRECT_SPATIAL_KEYS:
        t_raw = _slice_group(truth, (key,))
        mu_raw = _slice_group(mu_y[None], (key,))
        t_res = p3d.without_spatial_mean(t_raw - mu_raw, within_parent=False)
        mu_res = np.zeros_like(mu_raw)
        for m in MODES:
            p_raw = _slice_group(preds[m], (key,))
            p_res = p3d.without_spatial_mean(p_raw - mu_raw, within_parent=False)
            stats_by_mode[m][f"{key}_raw"] = _block_stats_for_array(p_raw, t_raw, mu_raw, block_groups, False)
            stats_by_mode[m][key] = _block_stats_for_array(p_res, t_res, mu_res, block_groups, True)

    return stats_by_mode


def _flatten_direct_metrics(
    stats_by_group: dict[str, dict[str, np.ndarray]],
    weights: np.ndarray,
) -> dict[str, np.ndarray]:
    """Flatten direct property group metrics to dotted names (e.g. 'global_mean_luma.pearson_r')."""
    flat: dict[str, np.ndarray] = {}
    for group_name, st in stats_by_group.items():
        vals = _metrics_from_stats(st, weights)
        if group_name in DIRECT_SPATIAL_KEYS:
            flat[f"{group_name}.residual_cos"] = vals["residual_cos"]
            flat[f"{group_name}.residual_nmse"] = vals["nmse"]
            flat[f"{group_name}.residual_pearson_r"] = vals["pearson_r"]
        elif group_name.endswith("_raw"):
            base_name = group_name[:-4]
            flat[f"{base_name}.raw_mae"] = vals["mae"]
            flat[f"{base_name}.raw_nmse"] = vals["nmse"]
        else:
            flat[f"{group_name}.pearson_r"] = vals["pearson_r"]
            flat[f"{group_name}.r2"] = vals["r2"]
            flat[f"{group_name}.nmse"] = vals["nmse"]
            flat[f"{group_name}.mae"] = vals["mae"]
    return flat


@torch.inference_mode()
def _evaluate_decoded_condition(
    cond_name: str,
    preds_by_mode: dict[str, torch.Tensor],
    train_mean: torch.Tensor,
    truth_eval: torch.Tensor,
    eval_df: pd.DataFrame,
    eval_targets_u8: torch.Tensor,
    backend,
    batch_size: int,
    device: str,
) -> pd.DataFrame:
    """Score native spatial latent residuals and decoded pixel fidelity on the selected eval subset."""
    mean_dev = train_mean.to(device, dtype=torch.float32)
    mean_raw = backend.decode_raw(mean_dev[None]).to(device, dtype=torch.float32)
    if mean_raw.shape != (1, 3, SIZE, SIZE) or not torch.isfinite(mean_raw).all():
        raise ValueError(f"{cond_name}/train_mean: invalid decoder output shape or nonfinite values")
    mean_rgb = mean_raw.clamp(0.0, 1.0)

    n_eval = len(eval_df)
    parts = []
    true_pooled_all: np.ndarray | None = None

    for mode in MODES:
        metrics: dict[str, list[np.ndarray]] = defaultdict(list)
        pooled_chunks = []
        true_pooled_chunks = []

        for i in range(0, n_eval, batch_size):
            sl = slice(i, i + batch_size)
            p = preds_by_mode[mode][sl].to(device, dtype=torch.float32)
            t = truth_eval[sl].to(device, dtype=torch.float32)
            raw = (
                mean_raw.expand(len(p), -1, -1, -1)
                if mode == "train_mean"
                else backend.decode_raw(p).to(device, dtype=torch.float32)
            )
            if raw.shape != (len(p), 3, SIZE, SIZE) or not torch.isfinite(raw).all():
                raise ValueError(f"{cond_name}/{mode}: invalid decoder RGB output")
            rgb = raw.clamp(0.0, 1.0)
            actual = eval_targets_u8[sl].to(device, dtype=torch.float32).div_(255.0)
            vals = {
                **sp.latent_metrics_batch(p, t, mean_dev),
                **c3c._pixel_metrics(rgb, actual, mean_rgb),
                **{k: v.cpu().numpy() for k, v in c3c._residual_metrics(p, t, mean_dev).items()},
                "clipped_fraction": ((raw < 0.0) | (raw > 1.0)).float().mean((1, 2, 3)).cpu().numpy(),
            }
            for k, arr in vals.items():
                metrics[k].append(arr)
            pooled_chunks.append((p - mean_dev).mean((-2, -1)).cpu().numpy())
            if mode == "real":
                true_pooled_chunks.append((t - mean_dev).mean((-2, -1)).cpu().numpy())

        scores = {k: np.concatenate(v) for k, v in metrics.items()}
        pooled_pred = np.concatenate(pooled_chunks, axis=0)
        if mode == "real":
            true_pooled_all = np.concatenate(true_pooled_chunks, axis=0)
        assert true_pooled_all is not None

        # Per-subject centered pooled 2-way against each subject's fixed evaluated unique validation images.
        pooled_2way = np.empty(n_eval, dtype=np.float64)
        for sub in SUBJECTS:
            sub_idx = np.flatnonzero(eval_df.subject_id.eq(sub).to_numpy())
            sub_imgs = eval_df.image_id.iloc[sub_idx].to_numpy()
            unique, first, positive = np.unique(sub_imgs, return_index=True, return_inverse=True)
            if len(unique) < 2:
                pooled_2way[sub_idx] = 0.5
            else:
                candidates = r.unit_rows(true_pooled_all[sub_idx][first])
                rk, _ = r.ranks(pooled_pred[sub_idx], candidates, positive)
                pooled_2way[sub_idx] = r.bank_two_way(rk, len(unique))
        scores["pooled_2way"] = pooled_2way

        frame = pd.DataFrame(scores, dtype=np.float64)
        if not np.isfinite(frame.to_numpy()).all():
            raise ValueError(f"nonfinite decoded/latent scores for {cond_name}/{mode}")
        id_part = eval_df[["sample_id", "subject_id", "global_run_id", "block_id", "image_id"]].reset_index(drop=True)
        parts.append(pd.concat([id_part.assign(condition=cond_name, mode=mode), frame], axis=1))

    return pd.concat(parts, ignore_index=True)


def _boot_weights(k: int, bootstraps: int, seed: int) -> np.ndarray:
    """Return [1 + bootstraps, k] matrix: row 0 = all-ones pooled, rows 1.. = multinomial run draws."""
    draws = np.random.default_rng(seed).integers(k, size=(bootstraps, k))
    counts = np.zeros((bootstraps, k), dtype=np.float64)
    np.add.at(counts, (np.arange(bootstraps)[:, None], draws), 1.0)
    return np.vstack([np.ones((1, k), dtype=np.float64), counts])


def _interval_from_boot(delta_vec: np.ndarray, block_names: list[str]) -> dict:
    point = _num(delta_vec[0])
    boot = delta_vec[1:]
    if np.isfinite(boot).all():
        lo, hi = np.quantile(boot, [0.025, 0.975])
        return {"delta": point, "lower": _num(lo), "upper": _num(hi), "n_blocks": len(block_names), "blocks": block_names}
    return {"delta": point, "lower": None, "upper": None, "n_blocks": len(block_names), "blocks": block_names}


def _direct_contrast(
    stats_a: dict[str, dict[str, np.ndarray]],
    stats_b: dict[str, dict[str, np.ndarray]],
    scope_idx: np.ndarray,
    block_names: list[str],
    w_boot: np.ndarray,
    skip_pearson: bool = False,
) -> dict[str, dict]:
    """Paired whole-run clustered bootstrap contrast (A - B) on direct property sufficient statistics."""
    k_all = len(stats_a["global_all"]["n"])
    full_w = np.zeros((len(w_boot), k_all), dtype=np.float64)
    full_w[:, scope_idx] = w_boot
    ma = _flatten_direct_metrics(stats_a, full_w)
    mb = _flatten_direct_metrics(stats_b, full_w)
    out = {}
    for metric in ma:
        if skip_pearson and metric.endswith("pearson_r"):
            continue
        out[metric] = _interval_from_boot(ma[metric] - mb[metric], block_names)
    return out


def _direct_gap_contrast(
    stats_a_real: dict[str, dict[str, np.ndarray]],
    stats_a_ctrl: dict[str, dict[str, np.ndarray]],
    stats_b_real: dict[str, dict[str, np.ndarray]],
    stats_b_ctrl: dict[str, dict[str, np.ndarray]],
    scope_idx: np.ndarray,
    block_names: list[str],
    w_boot: np.ndarray,
) -> dict[str, dict]:
    """Difference-in-differences: (A_real - A_ctrl) - (B_real - B_ctrl) on direct property stats."""
    k_all = len(stats_a_real["global_all"]["n"])
    full_w = np.zeros((len(w_boot), k_all), dtype=np.float64)
    full_w[:, scope_idx] = w_boot
    mar = _flatten_direct_metrics(stats_a_real, full_w)
    mac = _flatten_direct_metrics(stats_a_ctrl, full_w)
    mbr = _flatten_direct_metrics(stats_b_real, full_w)
    mbc = _flatten_direct_metrics(stats_b_ctrl, full_w)
    return {m: _interval_from_boot((mar[m] - mac[m]) - (mbr[m] - mbc[m]), block_names) for m in mar}


def _decoded_contrast_from_delta(
    delta: np.ndarray,
    blocks: np.ndarray,
    block_names: list[str],
    metric_cols: list[str],
    w_boot: np.ndarray,
) -> dict[str, dict]:
    """Vectorized paired whole-run trial-weighted bootstrap over all decoded/latent columns simultaneously."""
    k = len(block_names)
    counts = np.empty(k, dtype=np.float64)
    totals = np.empty((k, len(metric_cols)), dtype=np.float64)
    for bi, bname in enumerate(block_names):
        mask = blocks == bname
        counts[bi] = float(mask.sum())
        totals[bi] = delta[mask].sum(axis=0)
    boot_means = (w_boot @ totals) / (w_boot @ counts)[:, None]
    lo, hi = np.quantile(boot_means[1:], [0.025, 0.975], axis=0)
    return {
        col: {
            "delta": _num(boot_means[0, j]),
            "lower": _num(lo[j]),
            "upper": _num(hi[j]),
            "n_blocks": k,
            "blocks": block_names,
        }
        for j, col in enumerate(metric_cols)
    }


def _decoded_contrast(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    block_names: list[str],
    metric_cols: list[str],
    w_boot: np.ndarray,
) -> dict[str, dict]:
    """Paired whole-run clustered bootstrap contrast (A - B) on trial-level decoded/latent metrics."""
    if not df_a[["sample_id", "block_id"]].reset_index(drop=True).equals(
        df_b[["sample_id", "block_id"]].reset_index(drop=True)
    ):
        raise ValueError("unaligned paired decoded/latent trials")
    delta = df_a[metric_cols].to_numpy(dtype=np.float64) - df_b[metric_cols].to_numpy(dtype=np.float64)
    return _decoded_contrast_from_delta(delta, df_a.block_id.to_numpy(), block_names, metric_cols, w_boot)


def _decoded_gap_contrast(
    df_a_real: pd.DataFrame,
    df_a_ctrl: pd.DataFrame,
    df_b_real: pd.DataFrame,
    df_b_ctrl: pd.DataFrame,
    block_names: list[str],
    metric_cols: list[str],
    w_boot: np.ndarray,
) -> dict[str, dict]:
    """Difference-in-differences: (A_real - A_ctrl) - (B_real - B_ctrl), paired by run cluster."""
    ga = df_a_real[metric_cols].to_numpy(dtype=np.float64) - df_a_ctrl[metric_cols].to_numpy(dtype=np.float64)
    gb = df_b_real[metric_cols].to_numpy(dtype=np.float64) - df_b_ctrl[metric_cols].to_numpy(dtype=np.float64)
    return _decoded_contrast_from_delta(ga - gb, df_a_real.block_id.to_numpy(), block_names, metric_cols, w_boot)


def _build_contrast_plan(
    conditions: list[ConditionSpec],
    sub01_sizes: tuple[int, ...],
    mixed_sizes: tuple[int, ...],
    ablation_per_subject: int,
) -> dict[str, list[tuple[str, str, str, str]]]:
    """Named (label, cond_a, cond_b, scope) pairs covering every Gate C hypothesis."""
    names = {c.name for c in conditions}
    s_names = [f"sub01_n{n}" for n in sub01_sizes]
    m_names = [f"mixed_n{n}" for n in mixed_sizes]
    n_abl = 2 * ablation_per_subject
    abl_ref = f"sub01_n{n_abl}"
    abl_02 = f"ablation_sub01_sub02_n{n_abl}"
    abl_03 = f"ablation_sub01_sub03_n{n_abl}"

    plan: dict[str, list[tuple[str, str, str, str]]] = {
        "scaling_curves": [],
        "sub01_vs_mixed": [],
        "matched_n_ablation": [],
        "transfer_2src_to_3rd": [],
    }

    # Scaling curves: consecutive and max-vs-min steps.
    for i in range(len(s_names) - 1):
        for sc in ("sub01_val", "sub02_sub03_transfer"):
            plan["scaling_curves"].append((f"{s_names[i+1]}_minus_{s_names[i]}@{sc}", s_names[i + 1], s_names[i], sc))
    if len(s_names) >= 3:
        for sc in ("sub01_val", "sub02_sub03_transfer"):
            plan["scaling_curves"].append((f"{s_names[-1]}_minus_{s_names[0]}@{sc}", s_names[-1], s_names[0], sc))

    for i in range(len(m_names) - 1):
        for sc in ("sub01_val", "sub02_sub03_transfer", "all_dev_val"):
            plan["scaling_curves"].append((f"{m_names[i+1]}_minus_{m_names[i]}@{sc}", m_names[i + 1], m_names[i], sc))
    if len(m_names) >= 3:
        for sc in ("sub01_val", "sub02_sub03_transfer", "all_dev_val"):
            plan["scaling_curves"].append((f"{m_names[-1]}_minus_{m_names[0]}@{sc}", m_names[-1], m_names[0], sc))

    # Sub-01-only vs mixed: matched sub-01 budget (1/3 mixed), matched total N, and max-vs-max.
    for s_c, m_c in zip(s_names, m_names, strict=False):
        plan["sub01_vs_mixed"].append((f"{m_c}_minus_{s_c}@sub01_val", m_c, s_c, "sub01_val"))
    # Matched total N (e.g. mixed_n3000 vs sub01_n3000) and max mixed vs max sub01 on sub01 + transfer.
    for sc in ("sub01_val", "sub02_sub03_transfer", "sub02_val", "sub03_val", "all_dev_val"):
        plan["sub01_vs_mixed"].append((f"{m_names[0]}_minus_{s_names[-1]}@{sc}", m_names[0], s_names[-1], sc))
        plan["sub01_vs_mixed"].append((f"{m_names[-1]}_minus_{s_names[-1]}@{sc}", m_names[-1], s_names[-1], sc))

    # Matched sample-size ablation: new-subject vs more same-subject.
    for abl_c, seen_new, unseen_other in ((abl_02, "sub02_val", "sub03_val"), (abl_03, "sub03_val", "sub02_val")):
        for sc in ("sub01_val", seen_new, unseen_other, "all_dev_val"):
            plan["matched_n_ablation"].append((f"{abl_c}_minus_{abl_ref}@{sc}", abl_c, abl_ref, sc))
        # Marginal value of adding new-subject trials onto the base sub01 subset.
        if f"sub01_n{ablation_per_subject}" in names:
            base_c = f"sub01_n{ablation_per_subject}"
            for sc in ("sub01_val", seen_new, unseen_other):
                plan["matched_n_ablation"].append((f"{abl_c}_minus_{base_c}@{sc}", abl_c, base_c, sc))

    # 2-source -> 3rd-dev-subject transfer.
    for target_sub, sc in (("sub-01", "sub01_val"), ("sub-02", "sub02_val"), ("sub-03", "sub03_val")):
        t_c = f"transfer_2src_to_{target_sub.replace('-', '')}"
        plan["transfer_2src_to_3rd"].append((f"{t_c}_minus_{s_names[-1]}@{sc}", t_c, s_names[-1], sc))
        plan["transfer_2src_to_3rd"].append((f"{m_names[-1]}_minus_{t_c}@{sc}", m_names[-1], t_c, sc))

    # Deduplicate labels while preserving order.
    deduped: dict[str, list[tuple[str, str, str, str]]] = {}
    for section, items in plan.items():
        seen = set()
        deduped[section] = []
        for item in items:
            if item[0] not in seen and item[1] in names and item[2] in names:
                seen.add(item[0])
                deduped[section].append(item)
    return deduped


def _filter_headline(d: dict[str, dict], keys: tuple[str, ...]) -> dict[str, dict]:
    return {k: d[k] for k in keys if k in d}


def run(args: argparse.Namespace) -> Path:
    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    if args.eval_per_run < 0:
        raise ValueError("--eval-per-run must be >= 0 (0 = all validation trials)")
    if args.bootstraps < 10:
        raise ValueError("--bootstraps must be >= 10")
    if args.chunk_channels < 1 or args.row_chunk < 1:
        raise ValueError("--chunk-channels and --row-chunk must be >= 1")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("--device cuda requested, but CUDA is unavailable")

    sub01_sizes = _parse_int_list(args.sub01_sizes, "--sub01-sizes")
    mixed_sizes = _parse_int_list(args.mixed_sizes, "--mixed-sizes")
    if args.ablation_per_subject < 2:
        raise ValueError("--ablation-per-subject must be >= 2")

    with new_directory(args.out_dir) as out:
        rows, cohort_meta = _load_cohort(args.cohort)

        # Record file stamps before reading tensors to detect mid-run mutation.
        tracked_paths = sorted(
            {args.cohort.resolve()}
            | {Path(p) for p in rows.x_path_resolved.unique()}
            | {Path(p) for p in rows.y_path_resolved.unique()}
        )
        stamps = {p: p.stat() for p in tracked_paths}

        backend = _backend(args.representation, args.device)
        grid_shape, expected_shas, y_file_info = _validate_grid_files(rows, backend)
        x_all, x_file_info = _load_eeg_features(rows, row_chunk=args.row_chunk)

        train_mask = rows.split.eq("train").to_numpy()
        val_mask = rows.split.eq("val").to_numpy()
        train_df = rows.loc[train_mask].reset_index(drop=True)
        val_df = rows.loc[val_mask].reset_index(drop=True)
        x_train_all = x_all[train_mask]
        x_val_all = x_all[val_mask]
        del x_all

        orders = _nested_subject_orders(train_df, args.seed)
        conditions = _build_conditions(orders, sub01_sizes, mixed_sizes, args.ablation_per_subject)
        eval_val_idx = _select_eval_subset(val_df, args.eval_per_run, args.seed)
        eval_df = val_df.iloc[eval_val_idx].reset_index(drop=True)

        # Save selected cohort provenance table with nested rank and decoded-eval membership.
        cohort_used = rows[
            ["sample_id", "image_id", "subject_id", "global_run_id", "block_id", "split", "x_key", "x_row", "y_row"]
        ].copy()
        eval_sids = set(eval_df.sample_id.tolist())
        cohort_used["in_decoded_eval"] = cohort_used.sample_id.isin(eval_sids)
        nested_rank = {}
        for sub, ord_arr in orders.items():
            for rank_pos, tr_i in enumerate(ord_arr):
                nested_rank[train_df.sample_id.iloc[tr_i]] = rank_pos
        cohort_used["train_nested_rank"] = cohort_used.sample_id.map(nested_rank)
        cohort_used.to_parquet(out / "cohort_used.parquet", index=False)

        # Build direct pixel property bank once for all unique train/val images (and cache eval RGB targets).
        unique_images = sorted(rows.image_id.unique().tolist())
        img_to_idx = {s: i for i, s in enumerate(unique_images)}
        train_img_idx = np.asarray([img_to_idx[s] for s in train_df.image_id], dtype=int)
        val_img_idx = np.asarray([img_to_idx[s] for s in val_df.image_id], dtype=int)
        eval_image_set = set(eval_df.image_id.tolist())
        prop_bank, eval_rgb_map, jpeg_digest = _build_property_bank(
            args.image_dir, unique_images, expected_shas, eval_image_set, SIZE
        )
        eval_targets_u8 = torch.stack([eval_rgb_map[s] for s in eval_df.image_id], dim=0)
        del eval_rgb_map

        # Gather ground-truth validation grids ONLY for the seeded eval subset.
        truth_eval_grids = _gather_grids(eval_df, grid_shape, row_chunk=args.row_chunk)

        if args.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        # Compute exact train means for all conditions in ONE streaming pass over y_paths.
        train_means = _compute_all_train_means(train_df, conditions, grid_shape, row_chunk=args.row_chunk)

        # Prepare validation block index for direct property sufficient statistics.
        val_blocks = sorted(val_df.block_id.unique().tolist())
        block_to_subject = {b: b.split(":", 1)[0] for b in val_blocks}
        val_block_groups = [np.flatnonzero(val_df.block_id.eq(b).to_numpy()) for b in val_blocks]
        scope_block_indices = {
            sc: np.asarray([i for i, b in enumerate(val_blocks) if block_to_subject[b] in subs], dtype=int)
            for sc, subs in SCOPES.items()
        }
        scope_block_names = {sc: [val_blocks[i] for i in idxs] for sc, idxs in scope_block_indices.items()}

        # Build shared weights once per condition, score ALL val direct properties and seeded-eval decoded/latent.
        direct_stats: dict[str, dict[str, dict[str, dict[str, np.ndarray]]]] = {}
        decoded_frames: list[pd.DataFrame] = []
        cond_meta: dict[str, dict] = {}
        eval_idx_tensor = torch.from_numpy(eval_val_idx)

        print(
            f"Gate C ({args.representation}): {len(conditions)} conditions, "
            f"direct val={len(val_df)}, decoded/latent eval={len(eval_df)} (limit={args.eval_per_run}/run)",
            flush=True,
        )

        for cond in conditions:
            w_all, unchanged = _condition_weights(
                x_train_all[cond.train_indices],
                x_val_all,
                train_df.iloc[cond.train_indices],
                args.device,
                args.seed,
            )
            cond_meta[cond.name] = {
                "family": cond.family,
                "requested_n": cond.requested_n,
                "actual_n": int(len(cond.train_indices)),
                "train_counts_by_subject": cond.train_counts_by_subject,
                "train_subjects": list(cond.train_subjects),
                "unseen_eval_subjects": list(cond.unseen_eval_subjects),
                "shuffled_unchanged_fraction": unchanged,
            }

            # Direct pixel appearance properties on ALL validation trials (shared weights).
            direct_stats[cond.name] = _score_direct_properties_condition(
                w_all, prop_bank, train_img_idx[cond.train_indices], val_img_idx, val_block_groups
            )

            # Slice weights for the seeded decoded/latent eval subset (exact same ridge fits).
            w_modes = w_all.chunk(len(r.MODES))
            w_eval = torch.cat([wm[eval_idx_tensor] for wm in w_modes], dim=0)
            del w_all, w_modes

            preds_by_mode = _predict_grids_streamed(
                train_df,
                cond,
                w_eval,
                train_means[cond.name],
                args.device,
                row_chunk=args.row_chunk,
                channels_per_chunk=args.chunk_channels,
            )
            del w_eval

            frame = _evaluate_decoded_condition(
                cond.name,
                preds_by_mode,
                train_means[cond.name],
                truth_eval_grids,
                eval_df,
                eval_targets_u8,
                backend,
                args.batch_size,
                args.device,
            )
            decoded_frames.append(frame)
            del preds_by_mode
            print(f"  scored {cond.name} (train={len(cond.train_indices)})", flush=True)

        decoded_trials = pd.concat(decoded_frames, ignore_index=True)
        decoded_trials.to_parquet(out / "decoded_trial_metrics.parquet", index=False)
        decoded_metric_cols = list(
            decoded_trials.columns.drop(["sample_id", "subject_id", "global_run_id", "block_id", "image_id", "condition", "mode"])
        )

        decoded_run_df = (
            decoded_trials.groupby(["condition", "mode", "subject_id", "global_run_id", "block_id"], sort=True)[decoded_metric_cols]
            .mean()
            .reset_index()
        )
        decoded_run_df.to_parquet(out / "decoded_run_metrics.parquet", index=False)

        # Build per-run direct property table + per-subject/run JSON + pooled scope summaries.
        eye_blocks = np.eye(len(val_blocks), dtype=np.float64)
        scope_pool_w = np.zeros((len(SCOPES), len(val_blocks)), dtype=np.float64)
        scope_names_list = list(SCOPES.keys())
        for si, sc in enumerate(scope_names_list):
            scope_pool_w[si, scope_block_indices[sc]] = 1.0

        direct_run_rows = []
        headline_curves: dict[str, dict] = {}
        per_subject_run: dict[str, dict] = {}

        # Index decoded_trials by (condition, mode) for fast exact slicing.
        dec_groups = {
            key: grp.sort_values(["subject_id", "global_run_id", "sample_id"]).reset_index(drop=True)
            for key, grp in decoded_trials.groupby(["condition", "mode"], sort=False)
        }

        for cond in conditions:
            cname = cond.name
            headline_curves[cname] = {sc: {} for sc in SCOPES}
            per_subject_run[cname] = {"by_subject": {s: {} for s in SUBJECTS}, "by_subject_run": {b: {} for b in val_blocks}}

            for mode in MODES:
                direct_by_scope = _flatten_direct_metrics(direct_stats[cname][mode], scope_pool_w)
                direct_by_run = _flatten_direct_metrics(direct_stats[cname][mode], eye_blocks)
                dec_df = dec_groups[cname, mode]

                for bi, bname in enumerate(val_blocks):
                    sub = block_to_subject[bname]
                    run_id = int(bname.split(":r", 1)[1])
                    d_vals = {k: _num(v[bi]) for k, v in direct_by_run.items()}
                    direct_run_rows.append({"condition": cname, "mode": mode, "subject_id": sub, "global_run_id": run_id, "block_id": bname, **d_vals})
                    dec_sub = dec_df.loc[dec_df.block_id.eq(bname), decoded_metric_cols].mean()
                    per_subject_run[cname]["by_subject_run"][bname][mode] = {
                        "direct_properties": {k: d_vals[k] for k in HEADLINE_DIRECT if k in d_vals},
                        "decoded_latent": {k: _num(dec_sub[k]) for k in HEADLINE_DECODED_LATENT if k in dec_sub},
                    }

                for si, sc in enumerate(scope_names_list):
                    subs = SCOPES[sc]
                    d_sc = {k: _num(v[si]) for k, v in direct_by_scope.items()}
                    dec_sc = dec_df.loc[dec_df.subject_id.isin(subs), decoded_metric_cols].mean()
                    entry = {
                        "direct_properties": {k: d_sc[k] for k in HEADLINE_DIRECT if k in d_sc},
                        "latent_spatial": {k: _num(dec_sc[k]) for k in HEADLINE_LATENT if k in dec_sc},
                        "decoded_pixels": {k: _num(dec_sc[k]) for k in HEADLINE_DECODED if k in dec_sc},
                    }
                    headline_curves[cname][sc][mode] = entry
                    if sc in ("sub01_val", "sub02_val", "sub03_val"):
                        per_subject_run[cname]["by_subject"][subs[0]][mode] = {
                            "direct_properties": d_sc,
                            "decoded_latent": {k: _num(dec_sc[k]) for k in decoded_metric_cols},
                        }

        pd.DataFrame(direct_run_rows).to_parquet(out / "direct_run_metrics.parquet", index=False)

        # Precompute shared bootstrap draw weight matrices per scope (same seed across metrics/contrasts).
        scope_boot_w = {
            sc: _boot_weights(len(scope_block_indices[sc]), args.bootstraps, args.seed)
            for sc in SCOPES
        }

        # Build clustered contrasts (full -> contrasts.json, headline -> summary.json).
        full_contrasts: dict[str, dict] = {"vs_controls": {}}
        summary_contrasts: dict[str, dict] = {"vs_controls": {}}

        for cond in conditions:
            cname = cond.name
            full_contrasts["vs_controls"][cname] = {}
            summary_contrasts["vs_controls"][cname] = {}
            # Evaluate control contrasts on all 5 scopes for complete coverage.
            for sc, subs in SCOPES.items():
                full_contrasts["vs_controls"][cname][sc] = {}
                summary_contrasts["vs_controls"][cname][sc] = {}
                df_real = dec_groups[cname, "real"].loc[lambda d: d.subject_id.isin(subs)]
                for ctrl in MODES[1:]:
                    label = f"real_minus_{ctrl}"
                    dc = _direct_contrast(
                        direct_stats[cname]["real"],
                        direct_stats[cname][ctrl],
                        scope_block_indices[sc],
                        scope_block_names[sc],
                        scope_boot_w[sc],
                        skip_pearson=(ctrl == "train_mean"),
                    )
                    df_ctrl = dec_groups[cname, ctrl].loc[lambda d: d.subject_id.isin(subs)]
                    lc = _decoded_contrast(df_real, df_ctrl, scope_block_names[sc], decoded_metric_cols, scope_boot_w[sc])
                    full_contrasts["vs_controls"][cname][sc][label] = {"direct_properties": dc, "decoded_latent": lc}
                    summary_contrasts["vs_controls"][cname][sc][label] = {
                        "direct_properties": _filter_headline(dc, HEADLINE_DIRECT),
                        "decoded_latent": _filter_headline(lc, HEADLINE_DECODED_LATENT),
                    }

        contrast_plan = _build_contrast_plan(conditions, sub01_sizes, mixed_sizes, args.ablation_per_subject)
        for section, items in contrast_plan.items():
            full_contrasts[section] = {}
            summary_contrasts[section] = {}
            for label, cond_a, cond_b, sc in items:
                subs = SCOPES[sc]
                dc_real = _direct_contrast(
                    direct_stats[cond_a]["real"],
                    direct_stats[cond_b]["real"],
                    scope_block_indices[sc],
                    scope_block_names[sc],
                    scope_boot_w[sc],
                )
                dc_gap = _direct_gap_contrast(
                    direct_stats[cond_a]["real"],
                    direct_stats[cond_a]["shuffled"],
                    direct_stats[cond_b]["real"],
                    direct_stats[cond_b]["shuffled"],
                    scope_block_indices[sc],
                    scope_block_names[sc],
                    scope_boot_w[sc],
                )
                df_ar = dec_groups[cond_a, "real"].loc[lambda d: d.subject_id.isin(subs)]
                df_br = dec_groups[cond_b, "real"].loc[lambda d: d.subject_id.isin(subs)]
                df_as = dec_groups[cond_a, "shuffled"].loc[lambda d: d.subject_id.isin(subs)]
                df_bs = dec_groups[cond_b, "shuffled"].loc[lambda d: d.subject_id.isin(subs)]
                lc_real = _decoded_contrast(df_ar, df_br, scope_block_names[sc], decoded_metric_cols, scope_boot_w[sc])
                lc_gap = _decoded_gap_contrast(
                    df_ar, df_as, df_br, df_bs, scope_block_names[sc], decoded_metric_cols, scope_boot_w[sc]
                )

                full_contrasts[section][label] = {
                    "cond_a": cond_a,
                    "cond_b": cond_b,
                    "scope": sc,
                    "real": {"direct_properties": dc_real, "decoded_latent": lc_real},
                    "real_minus_shuffled_gap": {"direct_properties": dc_gap, "decoded_latent": lc_gap},
                }
                summary_contrasts[section][label] = {
                    "cond_a": cond_a,
                    "cond_b": cond_b,
                    "scope": sc,
                    "real": {
                        "direct_properties": _filter_headline(dc_real, HEADLINE_DIRECT),
                        "decoded_latent": _filter_headline(lc_real, HEADLINE_DECODED_LATENT),
                    },
                    "real_minus_shuffled_gap": {
                        "direct_properties": _filter_headline(dc_gap, HEADLINE_DIRECT),
                        "decoded_latent": _filter_headline(lc_gap, HEADLINE_DECODED_LATENT),
                    },
                }

        eval_selection = {
            "eval_per_run_limit": int(args.eval_per_run) if args.eval_per_run > 0 else None,
            "direct_properties_trials": {
                "total": int(len(val_df)),
                "by_subject": {s: int(val_df.subject_id.eq(s).sum()) for s in SUBJECTS},
                "by_subject_run": {b: int(val_df.block_id.eq(b).sum()) for b in val_blocks},
            },
            "decoded_latent_trials": {
                "total": int(len(eval_df)),
                "by_subject": {s: int(eval_df.subject_id.eq(s).sum()) for s in SUBJECTS},
                "by_subject_run": {b: int(eval_df.block_id.eq(b).sum()) for b in val_blocks},
                "selected_sample_ids_sha256": digest(eval_df.sample_id.tolist()),
            },
        }

        summary = {
            "schema": 1,
            "stage": "3e Gate C",
            "representation": args.representation,
            "model_id": backend.model_id,
            "revision": backend.revision,
            "latent_shape": list(grid_shape),
            "ridge": {
                "features": "PO19_flat (reordered to retrieval.PARIETO_OCCIPITAL_19)",
                "channels": list(r.PARIETO_OCCIPITAL_19),
                "alpha": ALPHA,
                "gain": GAIN,
                "seed": args.seed,
                "bootstraps": args.bootstraps,
            },
            "sign_convention": "All contrasts A_minus_B report metric(A) - metric(B).",
            "higher_is_better": {
                m: _higher_is_better(m) for m in (*HEADLINE_DIRECT, *HEADLINE_DECODED_LATENT)
            },
            "uncertainty_note": (
                "Paired whole-run percentile bootstrap clustered by (subject_id, global_run_id). "
                "Captures within-subject/run variance across the 1-3 development subjects; "
                "not a population generalization CI or final-test claim."
            ),
            "cohort": cohort_meta,
            "eval_selection": eval_selection,
            "conditions": cond_meta,
            "curves": headline_curves,
            "contrasts": summary_contrasts,
            "artifacts": {
                "summary": "summary.json",
                "per_subject_run": "per_subject_run.json",
                "contrasts": "contrasts.json",
                "direct_run_metrics": "direct_run_metrics.parquet",
                "decoded_trial_metrics": "decoded_trial_metrics.parquet",
                "decoded_run_metrics": "decoded_run_metrics.parquet",
                "cohort_used": "cohort_used.parquet",
                "provenance": "provenance.json",
            },
        }

        write_json(out / "summary.json", summary)
        write_json(out / "per_subject_run.json", {"schema": 1, "by_condition": per_subject_run})
        write_json(out / "contrasts.json", {"schema": 1, "contrasts": full_contrasts})

        # Verify no input file changed while streaming tensors.
        for path, before in stamps.items():
            after = path.stat()
            if (before.st_ino, before.st_size, before.st_ctime_ns) != (after.st_ino, after.st_size, after.st_ctime_ns):
                raise ValueError(f"input changed during evaluation: {path}")

        versions = {}
        for pkg in ("torch", "numpy", "safetensors", "pandas", "pyarrow", "pillow", "diffusers", "transformers"):
            try:
                versions[pkg] = version(pkg)
            except PackageNotFoundError:
                pass

        write_json(
            out / "provenance.json",
            {
                "schema": 1,
                "stage": "3e Gate C",
                "split": "validation only (sub-01/sub-02/sub-03); all test excluded",
                "cohort_path": str(args.cohort.resolve()),
                "cohort_sha256": sha256_file(args.cohort),
                "cohort_used_sha256": sha256_file(out / "cohort_used.parquet"),
                "image_dir": str(args.image_dir.resolve()),
                "development_jpegs_sha256": jpeg_digest,
                "representation": args.representation,
                "model_id": backend.model_id,
                "revision": backend.revision,
                "device": args.device,
                "batch_size": args.batch_size,
                "chunk_channels": args.chunk_channels,
                "row_chunk": args.row_chunk,
                "x_files": x_file_info,
                "y_files": y_file_info,
                "versions": versions,
                "implementation_sha256": {
                    p.name: sha256_file(p)
                    for p in {
                        Path(__file__),
                        Path(inspect.getfile(c3c)),
                        Path(inspect.getfile(p3d)),
                        Path(inspect.getfile(r)),
                        Path(inspect.getfile(sp)),
                        Path(inspect.getfile(type(backend))),
                    }
                },
            },
        )

    return args.out_dir / "summary.json"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort", type=Path, required=True, help="Parquet cohort table from parallel data prep")
    p.add_argument("--image-dir", type=Path, required=True, help="Directory of stimulus JPEGs ({image_id}.JPEG)")
    p.add_argument("--out-dir", type=Path, required=True, help="New output directory for Gate C reports")
    p.add_argument("--representation", choices=("base", "large"), required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--batch-size", type=int, default=8, help="Validation decode/metric batch size")
    p.add_argument(
        "--eval-per-run",
        type=int,
        default=DEFAULT_EVAL_PER_RUN,
        help="Seeded validation trials per subject-run for decoded/latent metrics (0 = all validation)",
    )
    p.add_argument("--bootstraps", type=int, default=DEFAULT_BOOTSTRAPS)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--sub01-sizes", default="1000,2000,3000", help="Comma-separated nested sub-01 training sizes")
    p.add_argument("--mixed-sizes", default="3000,6000,9000", help="Comma-separated nested 3-subject mixed sizes")
    p.add_argument(
        "--ablation-per-subject",
        type=int,
        default=1000,
        help="Per-subject trial count for matched-N new-subject vs same-subject ablation (total N = 2*this)",
    )
    p.add_argument("--chunk-channels", type=int, default=16, help="Target channel chunk size for streamed grid prediction")
    p.add_argument("--row-chunk", type=int, default=64, help="Safetensors row batch size for streamed reads")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    summary_path = run(args)
    print(summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
