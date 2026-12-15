"""Stage 6 P0: Cross-subject data protocol, subject-specific geometry, and artifact compatibility.

Enforces three strict P0 contracts:
1. Cross-subject reserved-image partitions constructed BEFORE EEG window extraction,
   with adjacent held-out stimulus leakage audited across ALL participating subjects.
2. Actual subject-specific 3D electrode geometry + verified channel-name order preserved
   for every trial (never overwriting one subject's coordinates with another's).
3. Strict artifact compatibility validation binding UBM revision, visual target model/layer,
   preprocessing contract, and generator checkpoint identity across semantic, adapter, and
   spatial artifacts.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from mindseye.cache import atomic_path, digest, sha256_file
from mindseye.datasets.recordings import RecordingManifest, WindowSpec
from scripts.benchmark_things_ubm import (
    audit_adjacent_holdout_leakage,
    is_validation,
)

CANONICAL_COMPAT_KEYS = (
    "ubm_revision",
    "ubm_size",
    "target_kind",
    "visual_model_id",
    "visual_model_revision",
    "visual_layer",
    "duration_s",
    "frequency_hz",
)


def build_cross_subject_reserved_ids(
    manifests_and_holdouts: Sequence[tuple[RecordingManifest, tuple[str, ...]]],
) -> list[str]:
    """Construct the unified reserved-image ID set BEFORE any EEG window extraction (P0.1).

    Any non-excluded stimulus image appearing in the holdout recording of ANY participating
    subject is reserved across ALL subjects so no subject's training windows or adjacent RSVP
    context can contain a held-out evaluation image.
    """
    reserved: set[str] = set()
    for manifest, holdout_rec in manifests_and_holdouts:
        for tr in manifest.trials:
            if (
                tr.recording_id == holdout_rec
                and tr.split != "excluded"
                and tr.image_id is not None
            ):
                reserved.add(tr.image_id)
    return sorted(reserved)


def partition_subject_with_reserved_ids(
    manifest: RecordingManifest,
    holdout_rec: tuple[str, ...],
    reserved_image_ids: Sequence[str],
    *,
    duration_s: float,
    onset_offset_s: float = 0.0,
    include_all_reserved_multirep: bool = False,
) -> dict[str, Any]:
    """Partition one subject's recordings against a pre-built cross-subject reserved set (P0.1).

    Marks EVERY trial whose `image_id` is in `reserved_image_ids` as `split="val"` BEFORE
    calling `RecordingManifest.windows(spec, protect_validation=True)`, guaranteeing zero
    reserved-image trials AND zero adjacent-window overlaps across all recordings.

    When `include_all_reserved_multirep=True`, `val_multirep_windows` retains ALL clean
    `split="val"` windows across all recordings (covering every reserved image across
    `dev_select`, `dev_calib`, and `dev_eval`), rather than restricting to only the subset
    of reserved images that happened to appear in `holdout_rec`.
    """
    reserved_set = frozenset(reserved_image_ids)
    spec = WindowSpec(start_s=onset_offset_s, stop_s=onset_offset_s + duration_s)

    repartitioned = RecordingManifest(
        tuple(
            t
            if t.split == "excluded"
            else replace(t, split=("val" if t.image_id in reserved_set else "train"))
            for t in manifest.trials
        )
    )
    all_windows = list(repartitioned.windows(spec, protect_validation=True))
    eligible = {
        w.trial.sample_id: w
        for w in all_windows
        if w.rejection is None and w.trial.split in {"train", "val"}
    }
    selected = {}
    for key in sorted(eligible):
        w = eligible[key]
        if w.trial.recording_id != holdout_rec and w.trial.split != "train":
            continue
        selected[key] = (w,)

    train_keys = [
        k for k, ws in selected.items() if not is_validation(ws[0].trial, disjoint=True, holdout=holdout_rec)
    ]
    val_h_keys = [
        k for k, ws in selected.items() if is_validation(ws[0].trial, disjoint=True, holdout=holdout_rec)
    ]
    train_windows = [selected[k][0] for k in train_keys]
    val_holdout_windows = [selected[k][0] for k in val_h_keys]
    val_image_ids = reserved_set if include_all_reserved_multirep else {w.trial.image_id for w in val_holdout_windows}
    val_multirep_windows = [
        w
        for w in all_windows
        if w.rejection is None and w.trial.split == "val" and w.trial.image_id in val_image_ids
    ]

    leaked_adj = audit_adjacent_holdout_leakage(selected, train_keys, reserved_set)
    leaked_direct = sorted({w.trial.image_id for w in train_windows if w.trial.image_id in reserved_set})
    if leaked_adj or leaked_direct:
        raise RuntimeError(
            f"Cross-subject contextual leakage detected: direct={len(leaked_direct)}, "
            f"adjacent={len(leaked_adj)}"
        )

    roles = {
        s: {
            v[0].trial.recording_id
            for v in selected.values()
            if is_validation(v[0].trial, disjoint=True, holdout=holdout_rec) == (s == "val")
        }
        for s in ("train", "val")
    }
    return {
        "train_windows": train_windows,
        "val_holdout_windows": val_holdout_windows,
        "val_multirep_windows": val_multirep_windows,
        "n_reserved_image_ids": len(reserved_set),
        "reserved_digest": digest(sorted(reserved_set)),
        "roles": roles,
        "leakage_audit": {
            "n_train_windows_checked": len(train_keys),
            "n_held_images": len(reserved_set),
            "adjacent_in_window_count": len(leaked_adj),
            "direct_reserved_in_train_count": len(leaked_direct),
        },
    }


def audit_cross_subject_caches(
    cache_metas: Sequence[Mapping[str, Any]],
    reserved_image_ids: Sequence[str],
) -> dict[str, Any]:
    """Audit multiple subject neuro caches against a unified cross-subject reserved set."""
    reserved_set = set(reserved_image_ids)
    per_subject: dict[str, dict[str, Any]] = {}
    total_train_leaks = 0
    for meta in cache_metas:
        subj = str(meta.get("subject", "unknown"))
        train_ids = {r["image_id"] for r in meta.get("train_rows", [])}
        val_ids = {r["image_id"] for r in meta.get("val_holdout_rows", [])}
        leaked = sorted(train_ids & reserved_set)
        total_train_leaks += len(leaked)
        per_subject[subj] = {
            "n_train_rows": len(meta.get("train_rows", [])),
            "n_train_unique_images": len(train_ids),
            "n_val_unique_images": len(val_ids),
            "n_reserved_leaked_in_train": len(leaked),
            "adjacent_context_audit": meta.get("adjacent_context_audit"),
            "cross_subject_reserved_digest": meta.get("cross_subject_reserved_digest"),
        }
    return {
        "n_subjects": len(cache_metas),
        "n_reserved_image_ids": len(reserved_set),
        "reserved_digest": digest(sorted(reserved_set)),
        "total_train_leaks": total_train_leaks,
        "clean": total_train_leaks == 0,
        "per_subject": per_subject,
    }


@dataclass
class SubjectGeometry:
    """Verified subject-specific electrode montage and 3D MNI coordinates."""

    subject: str
    channel_names: tuple[str, ...]
    positions_mni_m: torch.Tensor  # (C, 3) float32


class SubjectGeometryRegistry:
    """Preserves actual subject-specific electrode geometry and verifies channel order.

    Never overwrites subject B's electrode coordinates with subject A's coordinates.
    """

    def __init__(self) -> None:
        self._subjects: list[SubjectGeometry] = []
        self._name_to_idx: dict[str, int] = {}
        self._canonical_channels: tuple[str, ...] | None = None

    def register(
        self,
        subject: str,
        channel_names: Sequence[str],
        positions_mni_m: np.ndarray | torch.Tensor,
        *,
        require_same_channel_order: bool = True,
    ) -> int:
        ch = tuple(str(c) for c in channel_names)
        pos = torch.as_tensor(positions_mni_m, dtype=torch.float32).clone()
        if pos.ndim != 2 or pos.shape != (len(ch), 3):
            raise ValueError(
                f"Invalid positions shape {tuple(pos.shape)} for {subject} with {len(ch)} channels"
            )
        if not torch.isfinite(pos).all():
            raise ValueError(f"Non-finite electrode coordinates for subject {subject}")
        if self._canonical_channels is None:
            self._canonical_channels = ch
        elif require_same_channel_order and ch != self._canonical_channels:
            raise ValueError(
                f"Channel order mismatch for subject {subject}: got {ch[:5]}..., "
                f"expected {self._canonical_channels[:5]}..."
            )
        if subject in self._name_to_idx:
            idx = self._name_to_idx[subject]
            existing = self._subjects[idx]
            if not torch.allclose(existing.positions_mni_m, pos, atol=1e-5):
                raise ValueError(
                    f"Subject {subject} re-registered with inconsistent electrode geometry"
                )
            return idx
        idx = len(self._subjects)
        self._subjects.append(SubjectGeometry(subject=subject, channel_names=ch, positions_mni_m=pos))
        self._name_to_idx[subject] = idx
        return idx

    @property
    def n_subjects(self) -> int:
        return len(self._subjects)

    @property
    def subject_names(self) -> list[str]:
        return [s.subject for s in self._subjects]

    def positions_for_indices(
        self,
        subject_indices: torch.Tensor,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Gather `(B, C, 3)` actual subject-specific 3D electrode coordinates for a batch."""
        stacked = torch.stack([s.positions_mni_m for s in self._subjects], dim=0)  # (S, C, 3)
        if device is not None:
            stacked = stacked.to(device)
            subject_indices = subject_indices.to(device)
        return stacked[subject_indices]

    def to_metadata(self) -> dict[str, Any]:
        return {
            "subject_names": self.subject_names,
            "channel_names": list(self._canonical_channels or ()),
            "per_subject_positions_sha256": {
                s.subject: digest(np.round(s.positions_mni_m.numpy(), 6).tolist())
                for s in self._subjects
            },
        }


MANDATORY_COMPAT_KEYS = (
    "ubm_revision",
    "ubm_size",
    "target_kind",
    "visual_model_id",
    "visual_model_revision",
    "visual_layer",
    "duration_s",
    "frequency_hz",
)


def compute_backbone_checkpoint_identity(artifact_dir: Path) -> str:
    """Compute a deterministic SHA-256 identity over the UBM readout + LoRA + scaler weights."""
    h = hashlib.sha256()
    candidates = [
        artifact_dir / "readout.safetensors",
        artifact_dir / "target_scaler.safetensors",
        artifact_dir / "lora_adapter" / "adapter_model.safetensors",
        artifact_dir / "lora_adapter" / "adapter_config.json",
    ]
    found = 0
    for p in candidates:
        if p.exists():
            found += 1
            h.update(p.relative_to(artifact_dir).as_posix().encode("utf-8"))
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
    if found == 0:
        raise FileNotFoundError(f"No UBM checkpoint weight files found under {artifact_dir}")
    return h.hexdigest()


def build_compatibility_manifest(
    *,
    ubm_revision: str = "v0.1",
    ubm_size: str = "base",
    target_kind: str = "meta_dinov2",
    visual_model_id: str = "facebook/dinov2-large",
    visual_model_revision: str = "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c",
    visual_layer: int = 16,
    duration_s: float = 0.5,
    frequency_hz: float = 200.0,
    generator_model: str = "stabilityai/sdxl-turbo",
    ip_adapter_id: str = "h94/IP-Adapter (sdxl_models/ip-adapter_sdxl_vit-h.safetensors)",
    backbone_checkpoint_sha256: str | None = None,
    preprocessing_contract: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Canonical artifact compatibility contract (schema 2) enforced across UBM, adapter, and spatial exports."""
    out: dict[str, Any] = {
        "schema": 2,
        "ubm_revision": str(ubm_revision),
        "ubm_size": str(ubm_size),
        "target_kind": str(target_kind),
        "visual_model_id": str(visual_model_id),
        "visual_model_revision": str(visual_model_revision),
        "visual_layer": int(visual_layer),
        "duration_s": float(duration_s),
        "frequency_hz": float(frequency_hz),
        "generator_model": str(generator_model),
        "ip_adapter_id": str(ip_adapter_id),
    }
    if backbone_checkpoint_sha256 is not None:
        out["backbone_checkpoint_sha256"] = str(backbone_checkpoint_sha256)
    if preprocessing_contract is not None:
        out["preprocessing_contract"] = dict(preprocessing_contract)
    return out


def migrate_legacy_artifact_metadata(
    meta: Mapping[str, Any],
    *,
    artifact_dir: Path | None = None,
    role: str = "ubm",
) -> dict[str, Any]:
    """Explicitly migrate legacy Stage 5 metadata (schema < 2) into a full schema-2 compatibility block.

    Legacy artifacts are migrated explicitly rather than silently bypassing missing-field checks.
    """
    migrated = dict(meta)
    compat = dict(migrated.get("compatibility", {})) if isinstance(migrated.get("compatibility"), Mapping) else {}
    tmeta = migrated.get("target_meta", {}) if isinstance(migrated.get("target_meta"), Mapping) else {}
    gcfg = migrated.get("generator_config", {}) if isinstance(migrated.get("generator_config"), Mapping) else {}

    defaults = {
        "schema": 2,
        "migrated_from_legacy": True,
        "ubm_revision": migrated.get("ubm_revision", "v0.1"),
        "ubm_size": migrated.get("ubm_size", "base"),
        "target_kind": migrated.get("target_kind", migrated.get("target", "meta_dinov2")),
        "visual_model_id": tmeta.get("model_name", "facebook/dinov2-large"),
        "visual_model_revision": tmeta.get("model_revision", "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c"),
        "visual_layer": int(tmeta.get("resolved_layer_index", 16)),
        "duration_s": float(migrated.get("duration_s", 0.5)),
        "frequency_hz": float(migrated.get("frequency_hz", 200.0)),
        "generator_model": gcfg.get("model", "stabilityai/sdxl-turbo"),
        "ip_adapter_id": gcfg.get("ip_adapter", "h94/IP-Adapter (sdxl_models/ip-adapter_sdxl_vit-h.safetensors)"),
    }
    for k, v in defaults.items():
        compat.setdefault(k, v)
    if role == "ubm" and artifact_dir is not None and "backbone_checkpoint_sha256" not in compat:
        try:
            compat["backbone_checkpoint_sha256"] = compute_backbone_checkpoint_identity(artifact_dir)
        except FileNotFoundError:
            pass
    migrated["compatibility"] = compat
    return migrated


def _extract_compat_field(meta: Mapping[str, Any], key: str) -> Any:
    if "compatibility" in meta and isinstance(meta["compatibility"], Mapping) and key in meta["compatibility"]:
        return meta["compatibility"][key]
    if key in meta:
        return meta[key]
    if key == "target_kind" and "target" in meta:
        return meta["target"]
    if key == "generator_model" and isinstance(meta.get("generator_config"), Mapping):
        return meta["generator_config"].get("model")
    if key == "ip_adapter_id" and isinstance(meta.get("generator_config"), Mapping):
        return meta["generator_config"].get("ip_adapter")
    return None


def _is_schema2(meta: Mapping[str, Any]) -> bool:
    c = meta.get("compatibility")
    return isinstance(c, Mapping) and int(c.get("schema", 1)) >= 2


def validate_artifact_compatibility(
    ubm_meta: Mapping[str, Any],
    adapter_cfg: Mapping[str, Any],
    spatial_cfg: Mapping[str, Any] | None = None,
    *,
    strict: bool = True,
    require_mandatory_for_new: bool = True,
) -> dict[str, Any]:
    """Validate compatibility across UBM decoder, semantic adapter, and optional spatial artifact.

    Raises `ValueError` on any incompatible UBM revision, visual target kind/model/revision/layer,
    preprocessing duration/frequency, backbone checkpoint identity, or generator checkpoint identity.
    For schema >= 2 artifacts (or when `require_mandatory_for_new=True` and a compatibility block is
    declared), missing mandatory metadata ALSO fails validation instead of silently passing.
    """
    checks: list[tuple[str, Any, Any]] = []
    mismatches: list[str] = []

    if require_mandatory_for_new:
        for role, m, req_keys in (
            ("ubm", ubm_meta, MANDATORY_COMPAT_KEYS),
            ("adapter", adapter_cfg, ("target_kind", "generator_model", "ip_adapter_id")),
            ("spatial", spatial_cfg, (*MANDATORY_COMPAT_KEYS, "generator_model", "ip_adapter_id", "backbone_checkpoint_sha256")),
        ):
            if m is None or not _is_schema2(m):
                continue
            for key in req_keys:
                val = _extract_compat_field(m, key)
                if val is None or val == "":
                    mismatches.append(f"{role}.missing_mandatory:{key}")

    # 1. Semantic target compatibility between UBM decoder and image-only adapter
    for key in ("target_kind", "visual_model_id", "visual_model_revision", "visual_layer"):
        a = _extract_compat_field(ubm_meta, key)
        b = _extract_compat_field(adapter_cfg, key)
        checks.append((f"ubm_vs_adapter.{key}", a, b))
        if a is not None and b is not None and a != b:
            mismatches.append(f"{key}: UBM={a!r} != Adapter={b!r}")

    # 2. Spatial artifact compatibility against BOTH UBM decoder and semantic adapter
    if spatial_cfg is not None:
        for key in MANDATORY_COMPAT_KEYS:
            a = _extract_compat_field(ubm_meta, key)
            c = _extract_compat_field(spatial_cfg, key)
            checks.append((f"ubm_vs_spatial.{key}", a, c))
            if a is not None and c is not None and a != c:
                mismatches.append(f"spatial.{key}: UBM={a!r} != Spatial={c!r}")

        # Exact backbone/LoRA checkpoint identity binding
        ubm_ckpt = _extract_compat_field(ubm_meta, "backbone_checkpoint_sha256")
        sp_ckpt = _extract_compat_field(spatial_cfg, "backbone_checkpoint_sha256")
        checks.append(("ubm_vs_spatial.backbone_checkpoint_sha256", ubm_ckpt, sp_ckpt))
        if sp_ckpt is not None:
            if ubm_ckpt is None:
                mismatches.append("spatial.backbone_checkpoint_sha256 present but UBM checkpoint hash is missing")
            elif ubm_ckpt != sp_ckpt:
                mismatches.append(f"spatial.backbone_checkpoint_sha256: UBM={ubm_ckpt!r} != Spatial={sp_ckpt!r}")

        for key in ("generator_model", "ip_adapter_id"):
            b = _extract_compat_field(adapter_cfg, key)
            c = _extract_compat_field(spatial_cfg, key)
            checks.append((f"adapter_vs_spatial.{key}", b, c))
            if b is not None and c is not None and b != c:
                mismatches.append(f"generator.{key}: Adapter={b!r} != Spatial={c!r}")

    if mismatches and strict:
        raise ValueError("Artifact compatibility violation: " + "; ".join(mismatches))
    return {"compatible": not mismatches, "mismatches": mismatches, "n_checks": len(checks)}


# ---------------------------------------------------------------------------
# Strict Cache Hash Verification & Manifest-Bound Incumbent Token Cache
# ---------------------------------------------------------------------------

def verify_tensor_cache_sha256(
    path: Path,
    expected_sha256: str | None,
    *,
    label: str = "tensor cache",
) -> str:
    """Verify exact on-disk SHA-256 of a cached tensor file (neural, annotation, VAE, tokens).

    Raises `FileNotFoundError` if missing and `RuntimeError` if `expected_sha256` is absent or
    does not match the file on disk.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing {label} file: {p}")
    if not expected_sha256:
        raise RuntimeError(f"Missing expected tensor_sha256 for {label}: {p}")
    actual = sha256_file(p)
    if actual != str(expected_sha256):
        raise RuntimeError(
            f"{label} SHA-256 mismatch for {p}: expected {expected_sha256}, got {actual}"
        )
    return actual


def compute_trial_identity_digest(rows: Sequence[Mapping[str, Any]]) -> str:
    """Deterministic digest over exact ordered `(sample_id, image_id)` trial identities."""
    items = [
        [str(r.get("sample_id", "")), str(r.get("image_id", ""))]
        for r in rows
    ]
    return digest(items)


def build_incumbent_token_cache_binding(
    *,
    neuro_meta: Mapping[str, Any],
    channel_positions_mni_m: np.ndarray | torch.Tensor,
    incumbent_artifact_dir: Path,
    token_source: str = "incumbent_lplora",
) -> dict[str, Any]:
    """Build strict binding descriptor for cached UBM tokens & semantic predictions.

    Binds cached tokens to exact EEG trial identities, preprocessing, electrode geometry,
    semantic readout, target scaler, and backbone checkpoint identity.
    """
    art = Path(incumbent_artifact_dir)
    pos_np = np.asarray(
        channel_positions_mni_m.detach().cpu().numpy()
        if isinstance(channel_positions_mni_m, torch.Tensor)
        else channel_positions_mni_m,
        dtype=np.float32,
    )
    readout_path = art / "readout.safetensors"
    scaler_path = art / "target_scaler.safetensors"
    if not readout_path.is_file() or not scaler_path.is_file():
        raise FileNotFoundError(
            f"Incumbent artifact missing readout/scaler safetensors under {art}"
        )
    prep = neuro_meta.get("preprocessing") or {
        "duration_s": neuro_meta.get("duration_s"),
        "onset_offset_s": neuro_meta.get("onset_offset_s"),
        "frequency_hz": neuro_meta.get("frequency_hz"),
        "holdout": neuro_meta.get("holdout"),
        "subject": neuro_meta.get("subject"),
    }
    return {
        "schema": 1,
        "token_source": str(token_source),
        "neuro_cache_tensor_sha256": str(neuro_meta.get("tensor_sha256", "")),
        "preprocessing_digest": digest(prep),
        "channel_names": list(neuro_meta.get("channels", [])),
        "channel_positions_sha256": digest(np.round(pos_np, 6).tolist()),
        "train_trial_ids_sha256": compute_trial_identity_digest(neuro_meta.get("train_rows", [])),
        "val_holdout_trial_ids_sha256": compute_trial_identity_digest(
            neuro_meta.get("val_holdout_rows", [])
        ),
        "val_multirep_trial_ids_sha256": compute_trial_identity_digest(
            neuro_meta.get("val_multirep_rows", [])
        ),
        "backbone_checkpoint_sha256": compute_backbone_checkpoint_identity(art),
        "readout_sha256": sha256_file(readout_path),
        "scaler_sha256": sha256_file(scaler_path),
    }


def verify_incumbent_token_cache_binding(
    manifest_path: Path,
    token_file_path: Path,
    expected_binding: Mapping[str, Any],
) -> tuple[bool, list[str]]:
    """Verify that a cached incumbent token file matches EVERY binding field and its own SHA-256."""
    reasons: list[str] = []
    if not manifest_path.is_file():
        return False, ["missing_manifest"]
    if not token_file_path.is_file():
        return False, ["missing_token_file"]
    try:
        saved = json.loads(manifest_path.read_text())
    except Exception as exc:
        return False, [f"unreadable_manifest:{exc}"]
    saved_binding = saved.get("binding")
    if not isinstance(saved_binding, Mapping):
        return False, ["missing_binding_block"]
    for key, exp_val in expected_binding.items():
        got_val = saved_binding.get(key)
        if got_val != exp_val:
            reasons.append(f"binding_mismatch:{key}")
    saved_sha = saved.get("tokens_sha256")
    if not saved_sha:
        reasons.append("missing_tokens_sha256")
    elif sha256_file(token_file_path) != saved_sha:
        reasons.append("tokens_sha256_mismatch")
    return (len(reasons) == 0), reasons


def save_subject_aware_artifact(
    artifact_dir: Path,
    model: Any,
    scaler: Any,
    geometry_registry: SubjectGeometryRegistry,
    metadata: Mapping[str, Any],
) -> dict[str, str]:
    """Persist a complete multi-subject `SubjectAwareUBMDecoder` inference artifact.

    Saves: LoRA adapter weights, all subject `AttentiveReadout` weights, optional per-subject
    FiLM `subj_gamma` / `subj_beta`, `TargetStandardScaler`, exact subject 3D electrode
    positions (`geometry.safetensors`), and schema-2 compatibility `metadata.json`.
    """
    from safetensors.numpy import save_file as save_safetensors_np
    from safetensors.torch import save_file as save_safetensors_pt

    out = Path(artifact_dir)
    out.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}

    lora_dir = out / "lora_adapter"
    lora_dir.mkdir(parents=True, exist_ok=True)
    model.wrapper.backbone.save_pretrained(str(lora_dir))
    files["lora_adapter"] = str(lora_dir)

    readouts_sd: dict[str, torch.Tensor] = {}
    for idx, ro in enumerate(model.readouts):
        for k, v in ro.state_dict().items():
            readouts_sd[f"readout_{idx}.{k}"] = v.detach().cpu().contiguous()
    if getattr(model, "subj_gamma", None) is not None:
        readouts_sd["subj_gamma"] = model.subj_gamma.detach().cpu().contiguous()
    if getattr(model, "subj_beta", None) is not None:
        readouts_sd["subj_beta"] = model.subj_beta.detach().cpu().contiguous()
    readouts_path = out / "subject_heads.safetensors"
    with atomic_path(readouts_path) as tmp:
        save_safetensors_pt(readouts_sd, str(tmp))
    files["subject_heads"] = str(readouts_path)

    # Also write readout.safetensors for index 0 so compute_backbone_checkpoint_identity works uniformly
    readout0_path = out / "readout.safetensors"
    ro0_sd = {k: v.detach().cpu().contiguous() for k, v in model.readouts[0].state_dict().items()}
    with atomic_path(readout0_path) as tmp:
        save_safetensors_pt(ro0_sd, str(tmp))
    files["readout"] = str(readout0_path)

    scaler_path = out / "target_scaler.safetensors"
    with atomic_path(scaler_path) as tmp:
        save_safetensors_np(
            {
                "mean": np.ascontiguousarray(scaler.mean.numpy(), dtype=np.float32),
                "scale": np.ascontiguousarray(scaler.scale.numpy(), dtype=np.float32),
            },
            str(tmp),
        )
    files["target_scaler"] = str(scaler_path)

    geo_tensors = {
        f"pos_{s.subject}": np.ascontiguousarray(s.positions_mni_m.cpu().numpy(), dtype=np.float32)
        for s in geometry_registry._subjects
    }
    geo_path = out / "geometry.safetensors"
    with atomic_path(geo_path) as tmp:
        save_safetensors_np(geo_tensors, str(tmp))
    files["geometry"] = str(geo_path)

    ckpt_sha = compute_backbone_checkpoint_identity(out)
    full_meta = {
        **dict(metadata),
        "artifact_kind": "stage6_subject_aware_ubm",
        "mode": str(model.mode),
        "n_subjects": int(model.n_subjects),
        "geometry_registry": geometry_registry.to_metadata(),
        "tensor_sha256": {
            "subject_heads": sha256_file(readouts_path),
            "readout": sha256_file(readout0_path),
            "target_scaler": sha256_file(scaler_path),
            "geometry": sha256_file(geo_path),
        },
        "compatibility": build_compatibility_manifest(
            backbone_checkpoint_sha256=ckpt_sha,
        ),
        "artifact_files": files,
    }
    meta_path = out / "metadata.json"
    with atomic_path(meta_path) as tmp:
        tmp.write_text(json.dumps(full_meta, indent=2, sort_keys=True) + "\n")
    files["metadata"] = str(meta_path)
    return files


def load_subject_aware_artifact(
    artifact_dir: Path,
    *,
    backbone_loader: Any | None = None,
    device: str | torch.device = "cpu",
) -> tuple[dict[str, torch.Tensor], Any, SubjectGeometryRegistry, dict[str, Any]]:
    """Load & verify hashes of a saved subject-aware multi-subject artifact.

    Returns `(subject_heads_state_dict, TargetStandardScaler, SubjectGeometryRegistry, metadata)`.
    If `backbone_loader` is provided (callable returning a fresh UBM backbone), attaches the saved
    PEFT LoRA adapter and returns it inside `metadata["_peft_backbone"]`.
    """
    from safetensors.numpy import load_file as load_safetensors_np
    from safetensors.torch import load_file as load_safetensors_pt
    from mindseye.stage5_ubm import TargetStandardScaler

    root = Path(artifact_dir)
    meta = json.loads((root / "metadata.json").read_text())
    hashes = meta.get("tensor_sha256", {})
    verify_tensor_cache_sha256(root / "subject_heads.safetensors", hashes.get("subject_heads"), label="subject_heads")
    verify_tensor_cache_sha256(root / "target_scaler.safetensors", hashes.get("target_scaler"), label="target_scaler")
    verify_tensor_cache_sha256(root / "geometry.safetensors", hashes.get("geometry"), label="geometry")

    heads_sd = load_safetensors_pt(str(root / "subject_heads.safetensors"))
    sc_raw = load_safetensors_np(str(root / "target_scaler.safetensors"))
    scaler = TargetStandardScaler(
        mean=torch.from_numpy(sc_raw["mean"]),
        scale=torch.from_numpy(sc_raw["scale"]),
    )
    geo_raw = load_safetensors_np(str(root / "geometry.safetensors"))
    geo_meta = meta["geometry_registry"]
    geo = SubjectGeometryRegistry()
    for subj in geo_meta["subject_names"]:
        geo.register(subj, geo_meta["channel_names"], geo_raw[f"pos_{subj}"])

    if backbone_loader is not None:
        from peft import PeftModel

        bb = backbone_loader()
        peft_bb = PeftModel.from_pretrained(bb, str(root / "lora_adapter"), is_trainable=False).to(device).eval()
        meta = dict(meta)
        meta["_peft_backbone"] = peft_bb

    return heads_sd, scaler, geo, meta
