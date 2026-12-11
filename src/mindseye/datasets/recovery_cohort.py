"""Three-subject recovery cohort validation, leakage-free selection, sharding, and slice loading."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import re
from typing import Callable, Iterator, Sequence

import numpy as np
import pandas as pd
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file as save_torch_file
import torch

from mindseye.cache import atomic_path, canonical, digest, sha256_file, write_json
from mindseye.generation.rae_backend import NATIVE_TRANSFORM
from mindseye.generation.recovery_rae import RELEASES
from mindseye.inference.retrieval import PARIETO_OCCIPITAL_19

# Verified historical sub-01 digests from docs/evidence/oracle.json and archived Stage 3 gate.json.
SUB01_MANIFEST_SHA256 = "f51ee38a15f014de07ba256909526b2ac03602d020b7339c2443b09080b1383e"
SUB01_TOKENS_SHA256 = "12f78c3d8d8895ea9f0708607651000103e279cc6223e3f40dfc5b44be72964d"
SUB01_BASE_GRIDS_SHA256 = "398a38c91e55341bca74a69fcee1a678aa8c284b7c5e79be45fa4b8e8b7c06cc"
SUB01_LARGE_DEV_IDS_SHA256 = "17f48f015786e691ad3675bf3540aa0953057c9532f640dc5f2fc6289d218829"

# Pinned frozen UBM Base v0.1 release and expected full 62-channel NOD montage.
UBM_REPO = "facebook/universal-brain-base"
UBM_REVISION = "c1037dab736c085c169bac5eccf19ce5b40ca60e"
UBM_WEIGHTS_SHA256 = "43ff00ec3aa96ea2756def8be94512de01d24df99c53ed02903253e7ef3aad83"
UBM_WIDTH = 768
UBM_TIME_PATCHES = 2
# Historical contextual-token extraction (distinct from the pooled Stage 2 fixture).
# Bit-identical for all 125 sub-01/run-01 trials; subbatch 1 was not identical.
UBM_SUBBATCH = 32

EXPECTED_NOD_CHANNELS_62 = (
    "Fp1", "Fpz", "Fp2", "AF3", "AF4",
    "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",
    "FT7", "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "FT8",
    "T7", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "T8", "M1",
    "TP7", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6", "TP8", "M2",
    "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
    "PO7", "PO5", "PO3", "POz", "PO4", "PO6", "PO8", "O1", "Oz", "O2",
)
PO19_CHANNELS = tuple(PARIETO_OCCIPITAL_19)

COHORT_COLUMNS = (
    "sample_id",
    "image_id",
    "subject_id",
    "global_run_id",
    "split",
    "x_path",
    "x_key",
    "x_row",
    "x_channel_layout",
    "y_path",
    "y_row",
    "source_sha256",
    "content_group_id",
    "is_fixed_sub01_val",
)

LAYOUT_FULL62 = "full62"
LAYOUT_PO19 = "po19"
VALID_LAYOUTS = (LAYOUT_FULL62, LAYOUT_PO19)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_DTYPE_MAP = {"F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32}


def _parse_id_list(header: dict[str, str] | None, key: str) -> list[str]:
    values = json.loads((header or {}).get(key, "null"))
    if (
        not isinstance(values, list)
        or not values
        or any(not isinstance(v, str) or not v for v in values)
        or len(set(values)) != len(values)
    ):
        raise ValueError(f"invalid or duplicate metadata list: {key}")
    return values


def _check_sha256_list(values: object, expected_len: int, label: str) -> list[str]:
    if (
        not isinstance(values, list)
        or len(values) != expected_len
        or any(not isinstance(h, str) or not _SHA256_RE.match(h) for h in values)
    ):
        raise ValueError(f"invalid SHA-256 list for {label}")
    return values


def check_channel_names_62(channels: Sequence[str]) -> list[int]:
    """Verify full 62-channel NOD EEG montage and return PO19 channel indices."""
    ch = list(channels)
    if len(ch) != len(EXPECTED_NOD_CHANNELS_62) or len(set(ch)) != len(ch):
        raise ValueError(f"expected 62 unique EEG channels, got {len(ch)}")
    if set(ch) != set(EXPECTED_NOD_CHANNELS_62):
        missing = sorted(set(EXPECTED_NOD_CHANNELS_62) - set(ch))
        extra = sorted(set(ch) - set(EXPECTED_NOD_CHANNELS_62))
        raise ValueError(f"unexpected 62-channel EEG names (missing={missing[:5]}, extra={extra[:5]})")
    return [ch.index(name) for name in PO19_CHANNELS]


def load_reservation(path: Path) -> dict:
    """Load and validate docs/evidence/recovery-reservation.json."""
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict) or data.get("reserved_subject") != "sub-30":
        raise ValueError("reservation must reserve sub-30")
    reserved = data.get("reserved_image_ids")
    if (
        not isinstance(reserved, list)
        or not reserved
        or any(not isinstance(s, str) or not s or Path(s).name != s for s in reserved)
        or len(set(reserved)) != len(reserved)
    ):
        raise ValueError("reservation contains invalid or duplicate reserved_image_ids")
    subjects = data.get("subjects")
    if not isinstance(subjects, dict) or not {"sub-01", "sub-02", "sub-03", "sub-30"} <= set(subjects):
        raise ValueError("reservation lacks subject event metadata for sub-01/02/03/30")
    for sid, info in subjects.items():
        if not isinstance(info, dict) or not _SHA256_RE.match(str(info.get("csv_sha256", ""))):
            raise ValueError(f"reservation lacks valid csv_sha256 for {sid}")
    return data


def validate_sub01_manifest(
    path: Path,
    *,
    expected_sha256: str | None = SUB01_MANIFEST_SHA256,
) -> tuple[pd.DataFrame, str]:
    """Validate verified sub-01 manifest digest and full 32-run metadata coverage."""
    path = Path(path).resolve()
    actual_sha = sha256_file(path)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(f"sub-01 manifest SHA-256 mismatch: got {actual_sha}, expected {expected_sha256}")
    frame = pd.read_parquet(path)
    req = ["sample_id", "subject_id", "global_run_id", "image_id", "split", "valid"]
    if any(c not in frame.columns for c in req):
        raise ValueError(f"sub-01 manifest missing required columns: {set(req) - set(frame.columns)}")
    if (
        frame.empty
        or frame[req].isna().any().any()
        or frame.sample_id.duplicated().any()
        or not frame.subject_id.eq("sub-01").all()
        or frame.valid.dtype.kind != "b"
        or frame.global_run_id.dtype.kind not in "iu"
        or set(frame.global_run_id.astype(int)) != set(range(1, 33))
    ):
        raise ValueError("sub-01 manifest lacks valid full 32-run metadata coverage")
    expected_split = np.select(
        [frame.global_run_id <= 24, frame.global_run_id <= 28],
        ["train", "val"],
        default="test",
    )
    if not np.array_equal(frame.split.to_numpy(), expected_split):
        raise ValueError("sub-01 manifest split labels disagree with global runs 1-24/25-28/29-32")
    if frame.groupby("image_id").split.nunique().gt(1).any():
        raise ValueError("sub-01 manifest shares image_id across splits")
    if any(not isinstance(s, str) or not s or Path(s).name != s for s in frame.image_id):
        raise ValueError("sub-01 manifest has invalid image_id")
    return frame.reset_index(drop=True), actual_sha


def validate_sub01_tokens(
    path: Path,
    manifest_df: pd.DataFrame,
    *,
    expected_sha256: str | None = SUB01_TOKENS_SHA256,
) -> dict:
    """Validate sub-01 full 62-channel UBM tokens header without loading tensor into RAM."""
    path = Path(path).resolve()
    actual_sha = sha256_file(path)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(f"sub-01 tokens SHA-256 mismatch: got {actual_sha}, expected {expected_sha256}")
    with safe_open(path, framework="pt", device="cpu") as f:
        header = f.metadata()
        sample_ids = _parse_id_list(header, "sample_ids")
        channels = _parse_id_list(header, "channels")
        po19_idx = check_channel_names_62(channels)
        sl = f.get_slice("tokens")
        shape = tuple(sl.get_shape())
        dtype = sl.get_dtype()
    expected_shape = (len(sample_ids), len(EXPECTED_NOD_CHANNELS_62), UBM_TIME_PATCHES, UBM_WIDTH)
    if shape != expected_shape or dtype not in ("F16", "BF16", "F32"):
        raise ValueError(f"unexpected sub-01 tokens geometry/dtype: shape={shape}, dtype={dtype}")
    dev_valid = manifest_df.loc[manifest_df.valid & manifest_df.split.isin(("train", "val")), "sample_id"]
    row_map = {sid: i for i, sid in enumerate(sample_ids)}
    missing = [sid for sid in dev_valid if sid not in row_map]
    if missing:
        raise ValueError(f"sub-01 tokens missing {len(missing)} valid train/val sample_ids (e.g. {missing[0]})")
    return {
        "path": path,
        "sha256": actual_sha,
        "shape": list(shape),
        "dtype": dtype,
        "channels": channels,
        "po19_indices": po19_idx,
        "row_map": row_map,
    }


@dataclass(frozen=True)
class GridEntry:
    path: Path
    row: int
    source_sha256: str


@dataclass
class GridIndex:
    representation: str
    locations: dict[str, GridEntry]
    meta: dict
    file_hashes: dict[str, str]


def _inspect_grid_shard(path: Path, expected_meta: dict) -> tuple[list[str], list[str], str]:
    with safe_open(path, framework="pt", device="cpu") as f:
        header = f.metadata() or {}
        images = _parse_id_list(header, "image_ids")
        src_hashes = _check_sha256_list(json.loads(header.get("source_sha256", "null")), len(images), str(path))
        if "source_hashes_sha256" in header and header["source_hashes_sha256"] != digest(src_hashes):
            raise ValueError(f"source_hashes_sha256 mismatch in {path}")
        if "grids" not in f.keys():
            raise ValueError(f"missing 'grids' tensor in {path}")
        sl = f.get_slice("grids")
        shape = tuple(sl.get_shape())
        dtype = sl.get_dtype()
        actual = {
            "model": header.get("model"),
            "revision": header.get("revision"),
            "native_transform": header.get("native_transform"),
            "latent_shape": list(shape[1:]),
        }
        if actual != expected_meta or shape[0] != len(images) or dtype != "F16":
            raise ValueError(f"grid shard contract mismatch in {path}: got {actual} dtype={dtype}, expected {expected_meta} F16")
    return images, src_hashes, dtype


def open_validated_grid_bank(
    representation: str,
    *,
    base_grids: Path | None = None,
    large_dir: Path | None = None,
    expected_base_sha256: str | None = SUB01_BASE_GRIDS_SHA256,
    expected_large_manifest_sha256: str | None = SUB01_MANIFEST_SHA256,
    expected_large_ids_sha256: str | None = SUB01_LARGE_DEV_IDS_SHA256,
) -> GridIndex:
    """Validate and index ONLY the selected representation's existing sub-01 visual grid cache."""
    if representation not in RELEASES:
        raise ValueError(f"unsupported representation: {representation!r}")
    model_id, revision, latent_shape, weights_sha = RELEASES[representation]
    expected_meta = {
        "model": model_id,
        "revision": revision,
        "native_transform": NATIVE_TRANSFORM,
        "latent_shape": list(latent_shape),
    }

    locations: dict[str, GridEntry] = {}
    file_hashes: dict[str, str] = {}

    if representation == "base":
        if base_grids is None:
            raise ValueError("--base-grids is required when --representation base")
        path = Path(base_grids).resolve()
        actual_sha = sha256_file(path)
        if expected_base_sha256 is not None and actual_sha != expected_base_sha256:
            raise ValueError(f"sub-01 base grids SHA-256 mismatch: got {actual_sha}, expected {expected_base_sha256}")
        images, src_hashes, _ = _inspect_grid_shard(path, expected_meta)
        for row, (img_id, src_sha) in enumerate(zip(images, src_hashes, strict=True)):
            locations[img_id] = GridEntry(path=path, row=row, source_sha256=src_sha)
        file_hashes[path.name] = actual_sha
        return GridIndex("base", locations, {**expected_meta, "dtype": "F16"}, file_hashes)

    # representation == "large"
    if large_dir is None:
        raise ValueError("--large-dir is required when --representation large")
    root = Path(large_dir).resolve()
    complete_path = root / "complete.json"
    if not complete_path.is_file():
        raise ValueError(f"Large grid cache lacks complete.json: {complete_path}")
    complete = json.loads(complete_path.read_text())
    if complete.get("release") != revision:
        raise ValueError(f"Large complete.json release mismatch: {complete.get('release')} != {revision}")
    if expected_large_manifest_sha256 is not None and complete.get("manifest") != expected_large_manifest_sha256:
        raise ValueError("Large complete.json manifest digest mismatch")
    if expected_large_ids_sha256 is not None and complete.get("ids_sha256") != expected_large_ids_sha256:
        raise ValueError("Large complete.json ids_sha256 mismatch")

    oracle_path = root / "oracle.json"
    if oracle_path.is_file():
        oracle = json.loads(oracle_path.read_text())
        if (
            oracle.get("release") != revision
            or oracle.get("model") != model_id
            or (expected_large_manifest_sha256 is not None and oracle.get("manifest") != expected_large_manifest_sha256)
            or (expected_large_ids_sha256 is not None and oracle.get("ids_sha256") != expected_large_ids_sha256)
            or oracle.get("weights", {}).get("sha256") != weights_sha
        ):
            raise ValueError(f"Large oracle.json contract mismatch: {oracle_path}")

    parts = complete.get("parts")
    if not isinstance(parts, list) or not parts:
        raise ValueError("Large complete.json has no parts")
    disk_parts = sorted(p.name for p in root.glob("part-*.safetensors"))
    listed_parts = [p["file"] for p in parts]
    if sorted(listed_parts) != disk_parts or len(set(listed_parts)) != len(listed_parts):
        raise ValueError("Large part-*.safetensors files do not match complete.json parts")

    total_rows = 0
    for part in parts:
        p = root / part["file"]
        actual_sha = sha256_file(p)
        if actual_sha != part.get("sha256"):
            raise ValueError(f"Large grid shard SHA-256 mismatch: {p}")
        marker = p.with_suffix(".json")
        if marker.is_file() and json.loads(marker.read_text()) != part:
            raise ValueError(f"Large grid shard marker mismatch: {marker}")
        images, src_hashes, _ = _inspect_grid_shard(p, expected_meta)
        if len(images) != part.get("rows"):
            raise ValueError(f"Large grid shard row count mismatch: {p}")
        for row, (img_id, src_sha) in enumerate(zip(images, src_hashes, strict=True)):
            if img_id in locations:
                raise ValueError(f"Duplicate image_id across Large grid shards: {img_id}")
            locations[img_id] = GridEntry(path=p, row=row, source_sha256=src_sha)
        file_hashes[p.name] = actual_sha
        total_rows += len(images)

    if complete.get("rows") != total_rows or digest(sorted(locations)) != complete.get("ids_sha256"):
        raise ValueError("Large grid shards total rows or sorted ids_sha256 mismatch")
    file_hashes["complete.json"] = sha256_file(complete_path)
    return GridIndex("large", locations, {**expected_meta, "dtype": "F16"}, file_hashes)


def extend_from_visual_receipt(bank: GridIndex, directory: Path) -> dict:
    """Reuse image-only shards from a prior cohort, never its EEG, fits or split assignments."""
    root = Path(directory).resolve()
    receipt = json.loads((root / "complete.json").read_text())
    visual = receipt["visual"]
    if receipt["stage"] != "3e-cohort" or receipt["representation"] != bank.representation:
        raise ValueError(f"incompatible shared visual cohort: {root}")
    expected = {k:v for k,v in bank.meta.items() if k != "dtype"}
    rows = 0
    for part in visual["shards"]:
        path = (root / part["path"]).resolve()
        if not path.is_relative_to(root) or part["sha256"] != sha256_file(path):
            raise ValueError(f"shared visual shard digest mismatch: {path}")
        ids, sources, _ = _inspect_grid_shard(path, expected)
        if len(ids) != part["rows"]:
            raise ValueError(f"shared visual shard row count mismatch: {path}")
        for i, (img, sha) in enumerate(zip(ids, sources, strict=True)):
            if img in bank.locations and bank.locations[img].source_sha256 != sha:
                raise ValueError(f"conflicting stimulus bytes for {img}")
            bank.locations.setdefault(img, GridEntry(path=path, row=i, source_sha256=sha))
        rows += len(ids)
    if rows != visual["new_images"]:
        raise ValueError("incomplete shared visual release")
    return {"source":str(root), "complete_sha256":sha256_file(root / "complete.json"), "verified_rows":rows}


def stimulus_content_digests(path: Path) -> tuple[str, str]:
    """Return (raw_bytes_sha256, decoded_rgb8_sha256) for exact byte and pixel deduplication."""
    raw = Path(path).read_bytes()
    src_sha = hashlib.sha256(raw).hexdigest()
    try:
        with Image.open(io.BytesIO(raw)) as im:
            if getattr(im, "n_frames", 1) != 1:
                raise ValueError(f"multi-frame stimulus unsupported: {path}")
            rgb = im.convert("RGB")
            w, h = rgb.size
            h_rgb = hashlib.sha256()
            h_rgb.update(f"{w}x{h}:RGB8:".encode())
            h_rgb.update(rgb.tobytes())
            rgb_sha = h_rgb.hexdigest()
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Cannot decode stimulus {path}: {exc}") from exc
    return src_sha, rgb_sha


def compute_content_groups(
    image_digests: dict[str, tuple[str, str | None]],
) -> dict[str, str]:
    """Group image_ids sharing exact file bytes (source_sha256) or exact decoded RGB8 content."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for img_id, (src_sha, rgb_sha) in sorted(image_digests.items()):
        id_node = f"id:{img_id}"
        find(id_node)
        if src_sha:
            union(id_node, f"src:{src_sha}")
        if rgb_sha:
            union(id_node, f"rgb:{rgb_sha}")

    components: dict[str, list[str]] = defaultdict(list)
    for img_id in sorted(image_digests):
        components[find(f"id:{img_id}")].append(img_id)

    group_of: dict[str, str] = {}
    for members in components.values():
        # Deterministic content group ID from sorted source hashes (and rgb hashes if present).
        keys = sorted({
            (image_digests[m][0], image_digests[m][1] or "")
            for m in members
        })
        gid = hashlib.sha256(canonical(keys).encode()).hexdigest()[:32]
        for m in members:
            group_of[m] = gid
    return group_of


def select_cohort_rows(
    subject_frames: Sequence[pd.DataFrame],
    *,
    reservation: dict,
    image_digests: dict[str, tuple[str, str | None]],
    reserved_source_hashes: set[str] | None = None,
    keep_fixed_sub01_val: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Select train/val cohort rows preventing test/reserved/val/duplicate content leakage.

    Precedence:
      1. Never include sub-30 or test runs (global_run_id 29..32).
      2. Exclude invalid windows (~valid) and window-contaminated trials (other_stimuli_count > 0).
      3. Exclude any trial whose image_id, source_sha256, or content_group_id matches:
         - reservation["reserved_image_ids"] or reserved_source_hashes, OR
         - any cohort subject's test runs (runs 29..32, including sub-01 exploratory test runs).
      4. Keep fixed sub-01 val rows (runs 25..28) intact; fail if any fixed sub-01 val row is blocked.
      5. Exclude any train row whose content_group_id or image_id overlaps any val row.
      6. Deduplicate identical content_group_id within val and within train (preferring sub-01 first).
    """
    if not subject_frames:
        raise ValueError("at least one subject manifest is required")
    combined = pd.concat(list(subject_frames), ignore_index=True)
    if combined.empty:
        raise ValueError("combined subject manifests are empty")
    if (combined.subject_id == "sub-30").any():
        raise ValueError("sub-30 EEG is reserved and must never enter the development cohort")
    if combined.sample_id.duplicated().any():
        raise ValueError("duplicate sample_id across subject manifests")

    expected_split = np.select(
        [combined.global_run_id <= 24, combined.global_run_id <= 28],
        ["train", "val"],
        default="test",
    )
    if not np.array_equal(combined.split.to_numpy(), expected_split):
        raise ValueError("manifest split labels disagree with global runs 1-24/25-28/29-32")

    # Verify all image_ids have known source_sha256 in image_digests.
    missing_digests = sorted(set(combined.image_id) - set(image_digests))
    if missing_digests:
        raise ValueError(f"missing stimulus content digests for {len(missing_digests)} images (e.g. {missing_digests[0]})")

    group_of = compute_content_groups(image_digests)
    combined = combined.copy()
    combined["source_sha256"] = combined.image_id.map(lambda s: image_digests[s][0])
    combined["content_group_id"] = combined.image_id.map(group_of)

    reserved_ids = set(reservation["reserved_image_ids"])
    reserved_shas = set(reserved_source_hashes or ())
    reserved_groups = {
        group_of[img]
        for img, (src_sha, _) in image_digests.items()
        if img in reserved_ids or src_sha in reserved_shas
    }

    test_rows = combined.loc[combined.split.eq("test")]
    test_ids = set(test_rows.image_id)
    test_groups = set(test_rows.content_group_id)

    dev = combined.loc[combined.split.isin(("train", "val"))].copy()
    # Deterministic subject priority: sub-01 first, then sorted subject_id, global_run_id, sample_id.
    dev["_prio"] = (dev.subject_id != "sub-01").astype(int)
    dev = dev.sort_values(["_prio", "subject_id", "global_run_id", "sample_id"]).drop(columns="_prio").reset_index(drop=True)

    has_other = "other_stimuli_count" in dev.columns
    reasons = pd.Series("", index=dev.index, dtype=object)

    def _mark(mask: pd.Series, reason: str) -> None:
        reasons.loc[(reasons == "") & mask] = reason

    _mark(~dev.valid, "invalid_window")
    if has_other:
        _mark(dev.other_stimuli_count.fillna(0).astype(int) > 0, "window_contamination")
    _mark(
        dev.image_id.isin(reserved_ids)
        | dev.source_sha256.isin(reserved_shas)
        | dev.content_group_id.isin(reserved_groups),
        "reserved_image_or_duplicate",
    )
    _mark(
        dev.image_id.isin(test_ids) | dev.content_group_id.isin(test_groups),
        "test_run_exposure_or_duplicate",
    )

    if keep_fixed_sub01_val:
        sub01_val = dev.loc[dev.subject_id.eq("sub-01") & dev.split.eq("val")]
        if sub01_val.empty:
            raise ValueError("fixed sub-01 validation rows are missing")
        blocked_sub01_val = reasons.loc[sub01_val.index]
        if (blocked_sub01_val != "").any():
            bad = blocked_sub01_val[blocked_sub01_val != ""].value_counts().to_dict()
            raise ValueError(f"fixed sub-01 validation rows would be excluded: {bad}")

    # Val deduplication (sub-01 val rows come first due to sort order, so they are always preserved).
    val_mask = dev.split.eq("val") & (reasons == "")
    val_dup_mask = pd.Series(False, index=dev.index)
    seen_val_groups: set[str] = set()
    for idx in dev.index[val_mask]:
        gid = dev.at[idx, "content_group_id"]
        if gid in seen_val_groups:
            if keep_fixed_sub01_val and dev.at[idx, "subject_id"] == "sub-01":
                raise ValueError(f"duplicate content group inside fixed sub-01 val: {dev.at[idx, 'image_id']}")
            val_dup_mask.at[idx] = True
        else:
            seen_val_groups.add(gid)
    _mark(val_dup_mask, "duplicate_content_in_val")

    val_kept = dev.loc[dev.split.eq("val") & (reasons == "")]
    val_ids = set(val_kept.image_id)
    val_groups = set(val_kept.content_group_id)

    # Prevent train/val leakage across both image_id and content_group_id.
    train_active = dev.split.eq("train") & (reasons == "")
    _mark(
        train_active & (dev.image_id.isin(val_ids) | dev.content_group_id.isin(val_groups)),
        "val_group_leakage",
    )

    # Deduplicate identical content_group_id within train (deterministic priority keeps sub-01 first).
    train_active = dev.split.eq("train") & (reasons == "")
    train_dup_mask = pd.Series(False, index=dev.index)
    seen_train_groups: set[str] = set()
    for idx in dev.index[train_active]:
        gid = dev.at[idx, "content_group_id"]
        if gid in seen_train_groups:
            train_dup_mask.at[idx] = True
        else:
            seen_train_groups.add(gid)
    _mark(train_dup_mask, "duplicate_content_in_train")

    selected = dev.loc[reasons == ""].copy()
    excluded = dev.loc[reasons != ""].copy()
    excluded["exclusion_reason"] = reasons.loc[reasons != ""].to_numpy()

    # Final canonical ordering: subject_id, global_run_id, sample_id.
    selected = selected.sort_values(["subject_id", "global_run_id", "sample_id"]).reset_index(drop=True)
    selected["is_fixed_sub01_val"] = selected.subject_id.eq("sub-01") & selected.split.eq("val")

    # Hard post-condition assertions (zero leakage).
    tr = selected.loc[selected.split.eq("train")]
    va = selected.loc[selected.split.eq("val")]
    if set(tr.image_id) & set(va.image_id):
        raise AssertionError("train/val image_id leakage")
    if set(tr.content_group_id) & set(va.content_group_id):
        raise AssertionError("train/val content_group_id leakage")
    if set(selected.image_id) & (reserved_ids | test_ids):
        raise AssertionError("reserved/test image_id leakage")
    if set(selected.content_group_id) & (reserved_groups | test_groups):
        raise AssertionError("reserved/test content_group_id leakage")

    by_subject_split = {}
    for (sub, spl), grp in selected.groupby(["subject_id", "split"], sort=True):
        by_subject_split[f"{sub}:{spl}"] = {
            "valid_trials": int(len(grp)),
            "distinct_image_ids": int(grp.image_id.nunique()),
            "distinct_groups": int(grp.content_group_id.nunique()),
            "runs": sorted(int(r) for r in grp.global_run_id.unique()),
        }
    stats = {
        "total_input_rows": int(len(combined)),
        "unextracted_test_rows": int(len(test_rows)),
        "selected_train_trials": int(len(tr)),
        "selected_train_groups": int(tr.content_group_id.nunique()),
        "selected_val_trials": int(len(va)),
        "selected_val_groups": int(va.content_group_id.nunique()),
        "fixed_sub01_val_trials": int(selected.is_fixed_sub01_val.sum()),
        "excluded_dev_counts": excluded.exclusion_reason.value_counts().to_dict(),
        "by_subject_split": by_subject_split,
    }
    return selected, excluded.reset_index(drop=True), stats


def cache_po19_run_shard(
    path: Path,
    *,
    sample_ids: Sequence[str],
    source_channels: Sequence[str],
    subject_id: str,
    global_run_id: int,
    fif_sha256: str,
    window_sha256: str,
    ubm_meta: dict,
    context: str,
    extract_fn: Callable[[], torch.Tensor],
) -> dict:
    """Atomically create or checksum-verify a per-subject/per-run FP16 PO19 UBM shard."""
    path = Path(path)
    sids = list(sample_ids)
    if not sids or len(set(sids)) != len(sids):
        raise ValueError("sample_ids must be nonempty unique strings")
    check_channel_names_62(source_channels)

    expected_meta = {
        "schema": "1",
        "subject_id": subject_id,
        "global_run_id": str(int(global_run_id)),
        "sample_ids": json.dumps(sids),
        "channels": json.dumps(list(PO19_CHANNELS)),
        "source_channels": json.dumps(list(source_channels)),
        "channel_layout": LAYOUT_PO19,
        "fif_sha256": fif_sha256,
        "window_sha256": window_sha256,
        "ubm_repo": str(ubm_meta["repo"]),
        "ubm_revision": str(ubm_meta["revision"]),
        "ubm_weights_sha256": str(ubm_meta["weights_sha256"]),
        "subbatch": str(int(ubm_meta.get("subbatch", UBM_SUBBATCH))),
        "context": context,
    }
    expected_shape = (len(sids), len(PO19_CHANNELS), UBM_TIME_PATCHES, UBM_WIDTH)
    marker = path.with_suffix(".json")

    if path.exists() and marker.exists():
        with safe_open(path, framework="pt", device="cpu") as f:
            if (
                f.metadata() != expected_meta
                or f.keys() != ["po19"]
                or tuple(f.get_slice("po19").get_shape()) != expected_shape
                or f.get_slice("po19").get_dtype() != "F16"
            ):
                raise ValueError(f"incompatible PO19 EEG shard: {path}")
        proof = json.loads(marker.read_text())
        expected_proof = {"file": path.name, "sha256": sha256_file(path), "rows": len(sids)}
        if proof != expected_proof:
            raise ValueError(f"PO19 EEG shard checksum mismatch: {path}")
        return {**proof, "reused": True}
    if path.exists() != marker.exists():
        raise ValueError(f"partial/corrupted PO19 EEG shard state (missing marker or data): {path}")

    tensor = extract_fn()
    if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != expected_shape:
        raise ValueError(f"expected PO19 tensor {expected_shape}, got {type(tensor)} {getattr(tensor, 'shape', None)}")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"non-finite PO19 features before FP16 cast: {path}")
    fp16 = tensor.detach().cpu().to(torch.float16).contiguous()
    if not torch.isfinite(fp16).all():
        raise ValueError(f"FP16 overflow in PO19 features: {path}")

    with atomic_path(path) as tmp:
        save_torch_file({"po19": fp16}, tmp, metadata=expected_meta)
    proof = {"file": path.name, "sha256": sha256_file(path), "rows": len(sids)}
    write_json(marker, proof)
    return {**proof, "reused": False}


def resolve_shard_path(path_str: str, base_dir: Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (base_dir / p).resolve()


@dataclass
class _XFileInfo:
    path: Path
    key: str
    layout: str
    rows: int
    dtype: torch.dtype
    po19_indices: list[int] | None


@dataclass
class _YFileInfo:
    path: Path
    rows: int
    latent_shape: tuple[int, int, int]
    dtype: torch.dtype


class CohortStore:
    """Scalable, CPU-mapped, zero-copy-header slice reader for multi-subject recovery cohorts.

    Supports mixed EEG layouts (`full62` reused sub-01 tokens vs `po19` new subject/run shards)
    and sharded visual targets (`base` [768,16,16] or `large` [1024,16,16]) without loading
    full multi-subject tensors into GPU memory.
    """

    def __init__(
        self,
        cohort_path: Path,
        frame: pd.DataFrame,
        x_files: dict[tuple[str, str, str], _XFileInfo],
        y_files: dict[str, _YFileInfo],
        y_meta: dict,
    ) -> None:
        self.cohort_path = cohort_path
        self.base_dir = cohort_path.parent
        self.frame = frame
        self._x_files = x_files
        self._y_files = y_files
        self.y_meta = y_meta
        self.latent_shape: tuple[int, int, int] = tuple(y_meta["latent_shape"])

    @classmethod
    def open(cls, cohort_path: Path, *, verify_headers: bool = True) -> "CohortStore":
        cohort_path = Path(cohort_path).resolve()
        base_dir = cohort_path.parent
        frame = pd.read_parquet(cohort_path)
        missing_cols = [c for c in COHORT_COLUMNS if c not in frame.columns]
        if missing_cols:
            raise ValueError(f"cohort parquet missing required columns: {missing_cols}")
        if frame.empty:
            raise ValueError("cohort parquet is empty")
        if frame[list(COHORT_COLUMNS)].isna().any().any():
            raise ValueError("cohort parquet contains null values in required columns")
        if frame.sample_id.duplicated().any():
            raise ValueError("cohort parquet contains duplicate sample_id")
        if (frame.subject_id == "sub-30").any():
            raise ValueError("cohort parquet contains reserved subject sub-30")
        if not set(frame.split).issubset({"train", "val"}):
            raise ValueError(f"cohort parquet must contain train/val only, got {sorted(set(frame.split))}")
        if not frame.global_run_id.between(1, 28).all():
            raise ValueError("cohort parquet must not contain test runs (>28)")
        if not set(frame.x_channel_layout).issubset(VALID_LAYOUTS):
            raise ValueError(f"unsupported x_channel_layout values: {sorted(set(frame.x_channel_layout))}")

        tr = frame.loc[frame.split.eq("train")]
        va = frame.loc[frame.split.eq("val")]
        if set(tr.image_id) & set(va.image_id):
            raise ValueError("train/val image_id leakage in cohort parquet")
        if set(tr.content_group_id) & set(va.content_group_id):
            raise ValueError("train/val content_group_id leakage in cohort parquet")

        x_files: dict[tuple[str, str, str], _XFileInfo] = {}
        for (xp, xk, layout), grp in frame.groupby(["x_path", "x_key", "x_channel_layout"], sort=False):
            resolved = resolve_shard_path(str(xp), base_dir)
            if not resolved.is_file():
                raise FileNotFoundError(f"missing EEG shard: {resolved}")
            if verify_headers:
                with safe_open(resolved, framework="pt", device="cpu") as f:
                    header = f.metadata() or {}
                    channels = _parse_id_list(header, "channels")
                    sl = f.get_slice(str(xk))
                    shape = tuple(sl.get_shape())
                    dt = sl.get_dtype()
                if dt not in _DTYPE_MAP:
                    raise ValueError(f"unsupported EEG dtype {dt} in {resolved}")
                if layout == LAYOUT_FULL62:
                    po19_idx = check_channel_names_62(channels)
                    if shape[1:] != (len(EXPECTED_NOD_CHANNELS_62), UBM_TIME_PATCHES, UBM_WIDTH):
                        raise ValueError(f"unexpected full62 shape {shape} in {resolved}")
                else:
                    if tuple(channels) != PO19_CHANNELS:
                        raise ValueError(f"unexpected PO19 channel order in {resolved}")
                    po19_idx = None
                    if shape[1:] != (len(PO19_CHANNELS), UBM_TIME_PATCHES, UBM_WIDTH):
                        raise ValueError(f"unexpected po19 shape {shape} in {resolved}")
                max_row = int(grp.x_row.max())
                min_row = int(grp.x_row.min())
                if min_row < 0 or max_row >= shape[0]:
                    raise ValueError(f"x_row out of bounds for {resolved}: [{min_row}, {max_row}] vs {shape[0]}")
                x_files[(str(xp), str(xk), str(layout))] = _XFileInfo(
                    path=resolved, key=str(xk), layout=str(layout),
                    rows=shape[0], dtype=_DTYPE_MAP[dt], po19_indices=po19_idx,
                )
            else:
                x_files[(str(xp), str(xk), str(layout))] = _XFileInfo(
                    path=resolved, key=str(xk), layout=str(layout),
                    rows=int(grp.x_row.max()) + 1, dtype=torch.float16, po19_indices=None,
                )

        y_files: dict[str, _YFileInfo] = {}
        y_meta: dict | None = None
        for yp, grp in frame.groupby("y_path", sort=False):
            resolved = resolve_shard_path(str(yp), base_dir)
            if not resolved.is_file():
                raise FileNotFoundError(f"missing visual shard: {resolved}")
            with safe_open(resolved, framework="pt", device="cpu") as f:
                header = f.metadata() or {}
                sl = f.get_slice("grids")
                shape = tuple(sl.get_shape())
                dt = sl.get_dtype()
                m = {
                    "model": header.get("model"),
                    "revision": header.get("revision"),
                    "native_transform": header.get("native_transform"),
                    "latent_shape": list(shape[1:]),
                    "dtype": dt,
                }
            if dt not in _DTYPE_MAP or len(shape) != 4:
                raise ValueError(f"invalid visual grid tensor {shape}/{dt} in {resolved}")
            if y_meta is not None and m != y_meta:
                raise ValueError(f"inconsistent visual shard metadata in {resolved}: {m} != {y_meta}")
            y_meta = m
            max_row = int(grp.y_row.max())
            min_row = int(grp.y_row.min())
            if min_row < 0 or max_row >= shape[0]:
                raise ValueError(f"y_row out of bounds for {resolved}: [{min_row}, {max_row}] vs {shape[0]}")
            y_files[str(yp)] = _YFileInfo(
                path=resolved, rows=shape[0], latent_shape=tuple(shape[1:]), dtype=_DTYPE_MAP[dt],
            )
        assert y_meta is not None
        return cls(cohort_path, frame.reset_index(drop=True), x_files, y_files, y_meta)

    def __len__(self) -> int:
        return len(self.frame)

    def subset(
        self,
        *,
        subjects: Sequence[str] | None = None,
        split: str | Sequence[str] | None = None,
        runs: Sequence[int] | None = None,
        fixed_sub01_val: bool = False,
    ) -> np.ndarray:
        """Return integer cohort row indices matching subject/split/run filters."""
        mask = np.ones(len(self.frame), dtype=bool)
        if fixed_sub01_val:
            mask &= self.frame.is_fixed_sub01_val.to_numpy(dtype=bool)
        if subjects is not None:
            mask &= self.frame.subject_id.isin(list(subjects)).to_numpy()
        if split is not None:
            splits = [split] if isinstance(split, str) else list(split)
            mask &= self.frame.split.isin(splits).to_numpy()
        if runs is not None:
            mask &= self.frame.global_run_id.isin(list(runs)).to_numpy()
        return np.flatnonzero(mask)

    def load_x(
        self,
        indices: Sequence[int] | np.ndarray,
        *,
        flat: bool = False,
        dtype: torch.dtype = torch.float32,
        chunk_size: int = 64,
    ) -> torch.Tensor:
        """Gather PO19 EEG tokens [N, 19, 2, 768] (or [N, 29184] if flat) on CPU."""
        idx = np.asarray(indices, dtype=np.int64)
        if idx.ndim != 1:
            raise ValueError("indices must be 1-D")
        out = torch.empty((len(idx), len(PO19_CHANNELS), UBM_TIME_PATCHES, UBM_WIDTH), dtype=dtype)
        if len(idx) == 0:
            return out.reshape(0, -1) if flat else out

        sub = self.frame.iloc[idx]
        groups: dict[tuple[str, str, str], list[tuple[int, int]]] = defaultdict(list)
        for dest, (xp, xk, layout, xr) in enumerate(
            zip(sub.x_path, sub.x_key, sub.x_channel_layout, sub.x_row, strict=True)
        ):
            groups[(str(xp), str(xk), str(layout))].append((dest, int(xr)))

        for key, pairs in groups.items():
            info = self._x_files[key]
            with safe_open(info.path, framework="pt", device="cpu") as f:
                sl = f.get_slice(info.key)
                po19_idx = info.po19_indices
                if info.layout == LAYOUT_FULL62 and po19_idx is None:
                    po19_idx = check_channel_names_62(_parse_id_list(f.metadata(), "channels"))
                    info.po19_indices = po19_idx
                for i in range(0, len(pairs), chunk_size):
                    dests, src_rows = zip(*pairs[i : i + chunk_size], strict=True)
                    chunk = sl[list(src_rows)]
                    if info.layout == LAYOUT_FULL62:
                        chunk = chunk[:, po19_idx, :, :]
                    chunk = chunk.to(dtype=dtype)
                    if not torch.isfinite(chunk).all():
                        raise ValueError(f"non-finite EEG slice in {info.path}")
                    out[list(dests)] = chunk
        return out.reshape(len(idx), -1) if flat else out

    def load_y(
        self,
        indices: Sequence[int] | np.ndarray,
        *,
        dtype: torch.dtype = torch.float16,
        chunk_size: int = 64,
    ) -> torch.Tensor:
        """Gather visual target grids [N, C, 16, 16] on CPU without reading entire shards."""
        idx = np.asarray(indices, dtype=np.int64)
        if idx.ndim != 1:
            raise ValueError("indices must be 1-D")
        out = torch.empty((len(idx), *self.latent_shape), dtype=dtype)
        if len(idx) == 0:
            return out

        sub = self.frame.iloc[idx]
        groups: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for dest, (yp, yr) in enumerate(zip(sub.y_path, sub.y_row, strict=True)):
            groups[str(yp)].append((dest, int(yr)))

        for yp, pairs in groups.items():
            info = self._y_files[yp]
            with safe_open(info.path, framework="pt", device="cpu") as f:
                sl = f.get_slice("grids")
                for i in range(0, len(pairs), chunk_size):
                    dests, src_rows = zip(*pairs[i : i + chunk_size], strict=True)
                    chunk = sl[list(src_rows)].to(dtype=dtype)
                    if not torch.isfinite(chunk).all():
                        raise ValueError(f"non-finite visual grid slice in {info.path}")
                    out[list(dests)] = chunk
        return out

    def iter_batches(
        self,
        indices: Sequence[int] | np.ndarray,
        batch_size: int,
        *,
        shuffle: bool = False,
        seed: int = 13,
        flat_x: bool = False,
        x_dtype: torch.dtype = torch.float32,
        y_dtype: torch.dtype = torch.float32,
        device: str | torch.device | None = None,
    ) -> Iterator[tuple[np.ndarray, torch.Tensor, torch.Tensor]]:
        """Stream bounded minibatches; only one batch ever moves to `device`."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        order = np.asarray(indices, dtype=np.int64).copy()
        if shuffle:
            np.random.default_rng(seed).shuffle(order)
        for i in range(0, len(order), batch_size):
            batch_idx = order[i : i + batch_size]
            xb = self.load_x(batch_idx, flat=flat_x, dtype=x_dtype, chunk_size=batch_size)
            yb = self.load_y(batch_idx, dtype=y_dtype, chunk_size=batch_size)
            if device is not None:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
            yield batch_idx, xb, yb
