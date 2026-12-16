"""Stage 6.2 — Canonical Native-RAE Reconstruction Primitives & Integrity Contracts.

Enforces the canonical pixel-reconstruction architecture:
    EEG -> frozen UBM (Base v0.1 or Stage 6.1 Run A0 LP-LoRA)
        -> native DINOv2-Large spatial patches [B, 1024, 16, 16]
        -> frozen RecoveryRAE("large") decode_raw() -> RGB image [B, 3, 256, 256]

No CLIP conditioning, SDXL, global-to-spatial expansion, or auxiliary inference inputs.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file as load_safetensors_pt
from safetensors.torch import save_file as save_safetensors_pt
import torch
import torch.nn as nn

from mindseye.cache import atomic_path, digest, sha256_file
from mindseye.datasets.recordings import RecordingManifest
from mindseye.datasets import things_eeg2
from mindseye.generation.rae_backend import NATIVE_TRANSFORM
from mindseye.generation.recovery_rae import RELEASES
from mindseye.inference.retrieval import (
    metrics as retrieval_metrics_from_ranks,
    pairwise_two_way,
    ranks as retrieval_ranks,
    unit_rows,
)
from mindseye.models.reconstruction_first import (
    PCABasisOutProj,
    PCABasisReconstructionReadout,
    ReconstructionFirstReadout,
    centered_global_cosine_loss,
    component_amplitude_loss,
    decompose,
    multiscale_rgb_l1_loss,
    normalize_global_only_delta,
    normalize_native_delta,
    normalize_spatial_only_delta,
    project_native_targets_onto_basis,
    rms,
    spatial_patch_cosine_loss,
    symmetric_global_infonce_loss,
    symmetric_spatial_4x4_infonce_loss,
)


STAGE6_2_EXPECTED_A0_CKPT_SHA256 = (
    "8ec827fa2a5f97d3371ffbfc3248e84d0f757b5c6ff6cecd98b142246f0bf640"
)
STAGE6_2_ORACLE_MIN_PIXEL_R = 0.85
STAGE6_2_ORACLE_MIN_SSIM = 0.43
STAGE6_3_ATTENUATED_ORACLE_ALPHAS: tuple[float, ...] = (0.0, 0.025, 0.1, 0.25, 0.5, 1.0)
STAGE6_3_AMPLITUDE_GAIN_GRID: tuple[float, ...] = (1.0, 4.0, 16.0, 32.0)


def deterministic_seed(*parts: Any, base_seed: int = 0) -> int:
    """Derive a cross-process deterministic 63-bit integer seed via SHA-256 (never `hash()`)."""
    payload = json.dumps([int(base_seed), *[str(p) for p in parts]], separators=(",", ":"))
    raw = hashlib.sha256(payload.encode("utf-8")).digest()[:8]
    return int.from_bytes(raw, "big") & ((1 << 63) - 1)


# ---------------------------------------------------------------------------
# 1. Deterministic State-Dict Hashing (Frozen Weight Invariance)
# ---------------------------------------------------------------------------


def tensor_sha256(t: torch.Tensor) -> str:
    """Deterministic SHA-256 over raw bytes of a contiguous CPU tensor."""
    arr = t.detach().cpu().contiguous()
    if arr.numel() == 0:
        return hashlib.sha256(b"").hexdigest()
    return hashlib.sha256(memoryview(arr.reshape(-1).view(torch.uint8).numpy())).hexdigest()


def model_state_dict_sha256(module: nn.Module) -> str:
    """Deterministic SHA-256 over all parameter and buffer tensors of `module`."""
    h = hashlib.sha256()
    sd = module.state_dict()
    for name in sorted(sd.keys()):
        t = sd[name].detach().cpu().contiguous()
        h.update(name.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        if t.numel() > 0:
            h.update(memoryview(t.reshape(-1).view(torch.uint8).numpy()))
    return h.hexdigest()


def assert_all_frozen(module: nn.Module, label: str = "module") -> None:
    """Verify every parameter in `module` has `requires_grad == False`."""
    trainable = [n for n, p in module.named_parameters() if p.requires_grad]
    if trainable:
        raise RuntimeError(
            f"Frozen contract violated for {label}: {len(trainable)} trainable params "
            f"(first 5: {trainable[:5]})"
        )


# ---------------------------------------------------------------------------
# 2. Native UBM Channel/Time Token Ordering Verification & Reshaping
# ---------------------------------------------------------------------------


@torch.no_grad()
def verify_and_reshape_ubm_tokens(
    forward_tokens_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    probe_x: torch.Tensor,
    probe_pos: torch.Tensor,
    *,
    patch_size: int = 100,
    expected_dim: int = 768,
) -> dict[str, Any]:
    """Verify UBM `[B, N_tok, D]` channel/time ordering before reshaping to `[B, C, T, D]`.

    Derives `(C, T, D)` strictly from actual inputs (never assumes PO19). Uses targeted
    input perturbations to empirically confirm whether flat token index maps to
    `c * T + t` (`channel_then_time`) or `t * C + c` (`time_then_channel`).
    """
    if probe_x.ndim != 3:
        raise ValueError(f"Expected probe_x [B, C, S], got {tuple(probe_x.shape)}")
    if probe_pos.ndim != 3 or probe_pos.shape[:2] != probe_x.shape[:2] or probe_pos.shape[2] != 3:
        raise ValueError(
            f"Expected probe_pos [B, C, 3] matching probe_x, got {tuple(probe_pos.shape)}"
        )
    if not torch.isfinite(probe_x).all() or not torch.isfinite(probe_pos).all():
        raise ValueError("Nonfinite probe EEG input or channel positions")

    x0 = probe_x[:1].clone()
    pos0 = probe_pos[:1].clone()
    n_channels = int(x0.shape[1])
    n_samples = int(x0.shape[2])
    expected_t = int(math.ceil(n_samples / int(patch_size)))

    base = forward_tokens_fn(x0, pos0).float()
    if base.ndim != 3:
        raise ValueError(f"Expected 3D UBM tokens [B, N_tok, D], got {tuple(base.shape)}")
    if not torch.isfinite(base).all():
        raise ValueError("Nonfinite UBM tokens during ordering verification")
    n_tok = int(base.shape[1])
    tok_dim = int(base.shape[2])
    if tok_dim != int(expected_dim):
        raise ValueError(f"Expected token dim {expected_dim}, got {tok_dim}")
    if n_tok != n_channels * expected_t:
        raise ValueError(
            f"UBM token count mismatch: got {n_tok}, expected C*T = {n_channels}*{expected_t} "
            f"(n_samples={n_samples}, patch_size={patch_size})"
        )

    # Probe scale: strong localized perturbation so direct token clearly stands out
    scale = float(x0.float().std().clamp_min(1.0).item()) * 8.0

    def _peak_idx(x_mod: torch.Tensor) -> tuple[int, list[float]]:
        out = forward_tokens_fn(x_mod, pos0).float()
        if not torch.isfinite(out).all():
            raise ValueError("Nonfinite UBM tokens during perturbation check")
        deltas = (out[0] - base[0]).norm(dim=-1)
        return int(deltas.argmax().item()), [float(v) for v in deltas.tolist()]

    # Perturb channel 0 (first time patch) and channel C-1 (first time patch)
    t0_end = min(int(patch_size), n_samples)
    x_c0_t0 = x0.clone()
    x_c0_t0[:, 0, :t0_end] += scale
    peak_c0_t0, d_c0_t0 = _peak_idx(x_c0_t0)

    c_last = n_channels - 1
    x_clast_t0 = x0.clone()
    x_clast_t0[:, c_last, :t0_end] += scale
    peak_clast_t0, d_clast_t0 = _peak_idx(x_clast_t0)

    if expected_t == 1:
        if peak_c0_t0 != 0 or peak_clast_t0 != c_last:
            raise ValueError(
                f"UBM channel token ordering check failed for T=1 (C={n_channels}): "
                f"perturbing ch 0 peaked at token {peak_c0_t0} (expected 0), "
                f"perturbing ch {c_last} peaked at token {peak_clast_t0} (expected {c_last})"
            )
        token_order = "channel_then_time"
        diag = {
            "peak_c0_t0": peak_c0_t0,
            "peak_clast_t0": peak_clast_t0,
            "c0_peak_over_median": float(d_c0_t0[peak_c0_t0] / max(float(np.median(d_c0_t0)), 1e-12)),
            "clast_peak_over_median": float(
                d_clast_t0[peak_clast_t0] / max(float(np.median(d_clast_t0)), 1e-12)
            ),
        }
    else:
        t1_start = int(patch_size)
        t1_end = min(2 * int(patch_size), n_samples)
        x_c0_t1 = x0.clone()
        x_c0_t1[:, 0, t1_start:t1_end] += scale
        peak_c0_t1, d_c0_t1 = _peak_idx(x_c0_t1)

        is_ct = (
            peak_c0_t0 == 0
            and peak_c0_t1 == 1
            and peak_clast_t0 == c_last * expected_t
        )
        is_tc = (
            peak_c0_t0 == 0
            and peak_c0_t1 == n_channels
            and peak_clast_t0 == c_last
        )
        if is_ct and not is_tc:
            token_order = "channel_then_time"
        elif is_tc and not is_ct:
            token_order = "time_then_channel"
        else:
            raise ValueError(
                f"Ambiguous or invalid UBM token ordering (C={n_channels}, T={expected_t}): "
                f"peak(c=0,t=0)={peak_c0_t0}, peak(c=0,t=1)={peak_c0_t1}, "
                f"peak(c={c_last},t=0)={peak_clast_t0}"
            )
        diag = {
            "peak_c0_t0": peak_c0_t0,
            "peak_c0_t1": peak_c0_t1,
            "peak_clast_t0": peak_clast_t0,
            "c0_t1_peak_over_median": float(
                d_c0_t1[peak_c0_t1] / max(float(np.median(d_c0_t1)), 1e-12)
            ),
        }

    return {
        "n_channels": n_channels,
        "n_times": expected_t,
        "token_dim": tok_dim,
        "n_tokens": n_tok,
        "n_samples": n_samples,
        "patch_size": int(patch_size),
        "token_order": token_order,
        "perturbation_diagnostics": diag,
    }


def reshape_ubm_tokens(
    tokens: torch.Tensor,
    n_channels: int,
    n_times: int,
    token_order: str,
) -> torch.Tensor:
    """Reshape verified 3D UBM tokens `[B, C*T, D]` into `[B, C, T, D]`."""
    if tokens.ndim != 3:
        raise ValueError(f"Expected 3D UBM tokens [B, N_tok, D], got {tuple(tokens.shape)}")
    b, n_tok, d = tokens.shape
    if n_tok != n_channels * n_times:
        raise ValueError(f"Token count {n_tok} != C*T ({n_channels}*{n_times})")
    if not torch.isfinite(tokens).all():
        raise ValueError("Nonfinite UBM tokens encountered during reshape")
    if token_order == "channel_then_time":
        return tokens.reshape(b, n_channels, n_times, d)
    if token_order == "time_then_channel":
        return tokens.reshape(b, n_times, n_channels, d).transpose(1, 2).contiguous()
    raise ValueError(f"Unsupported token_order={token_order!r}")


# ---------------------------------------------------------------------------
# 3. Content & Split Overlap Verification
# ---------------------------------------------------------------------------


def verify_disjoint_content_hashes(
    split_to_image_ids: Mapping[str, Sequence[str]],
    image_to_source_sha256: Mapping[str, str],
) -> dict[str, Any]:
    """Enforce zero image-ID and zero JPEG content-SHA256 overlap across partitions."""
    names = sorted(split_to_image_ids.keys())
    id_sets: dict[str, set[str]] = {}
    sha_sets: dict[str, set[str]] = {}
    for name in names:
        ids = set(split_to_image_ids[name])
        missing = [i for i in ids if i not in image_to_source_sha256]
        if missing:
            raise ValueError(f"Partition {name!r} missing source_sha256 for {len(missing)} images")
        id_sets[name] = ids
        sha_sets[name] = {image_to_source_sha256[i] for i in ids}

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            id_ov = id_sets[a] & id_sets[b]
            if id_ov:
                raise ValueError(
                    f"Image-ID overlap between {a!r} and {b!r}: {len(id_ov)} shared IDs "
                    f"(sample: {sorted(id_ov)[:5]})"
                )
            sha_ov = sha_sets[a] & sha_sets[b]
            if sha_ov:
                raise ValueError(
                    f"JPEG content-SHA256 overlap between {a!r} and {b!r}: "
                    f"{len(sha_ov)} identical files shared across partitions"
                )

    return {
        "partitions": names,
        "unique_image_counts": {k: len(id_sets[k]) for k in names},
        "unique_content_sha256_counts": {k: len(sha_sets[k]) for k in names},
        "zero_image_id_overlap": True,
        "zero_content_sha256_overlap": True,
    }


# ---------------------------------------------------------------------------
# 4. Strictly Bound Unique-Image RAE Target Bank (FP16, Sharded)
# ---------------------------------------------------------------------------


class BoundNativeRAETargetBank:
    """Unique-image FP16 `[U, 1024, 16, 16]` native RAE target bank with strict binding.

    Targets are stored once per unique `image_id` in FP16 and gathered by index on CPU,
    avoiding trial-level duplication.
    """

    def __init__(
        self,
        *,
        image_ids: Sequence[str],
        grids: torch.Tensor,
        source_hashes: Mapping[str, str],
        model_id: str,
        revision: str,
        weights_sha256: str,
        native_transform: str = NATIVE_TRANSFORM,
        manifest_sha256: str = "",
        shards_sha256: Mapping[str, str] | None = None,
    ) -> None:
        ids = [str(i) for i in image_ids]
        if len(ids) != len(set(ids)):
            raise ValueError("BoundNativeRAETargetBank requires strictly unique image_ids")
        if grids.ndim != 4 or len(grids) != len(ids):
            raise ValueError(
                f"Expected grids [U, C, H, W] with U={len(ids)}, got {tuple(grids.shape)}"
            )
        if not torch.isfinite(grids).all():
            raise ValueError("Nonfinite values in BoundNativeRAETargetBank grids")
        missing = [i for i in ids if i not in source_hashes]
        if missing:
            raise ValueError(f"Missing source_sha256 for {len(missing)} images")

        self.image_ids = ids
        self.id_to_index = {iid: idx for idx, iid in enumerate(ids)}
        self.grids = grids.detach().cpu().contiguous()
        self.source_hashes = {iid: str(source_hashes[iid]) for iid in ids}
        self.model_id = str(model_id)
        self.revision = str(revision)
        self.weights_sha256 = str(weights_sha256)
        self.native_transform = str(native_transform)
        self.manifest_sha256 = str(manifest_sha256)
        self.shards_sha256 = dict(shards_sha256 or {})

    @property
    def latent_shape(self) -> tuple[int, int, int]:
        return tuple(int(v) for v in self.grids.shape[1:])  # type: ignore[return-value]

    def indices_for(self, trial_image_ids: Sequence[str]) -> torch.Tensor:
        out = np.empty(len(trial_image_ids), dtype=np.int64)
        for idx, iid in enumerate(trial_image_ids):
            pos = self.id_to_index.get(str(iid))
            if pos is None:
                raise KeyError(f"image_id {iid!r} missing from BoundNativeRAETargetBank")
            out[idx] = pos
        return torch.from_numpy(out)

    def gather_fp32(self, indices: torch.Tensor, device: torch.device | str) -> torch.Tensor:
        return self.grids.index_select(0, indices).to(device=device, dtype=torch.float32)

    def binding_digest(self) -> str:
        return digest(
            {
                "model_id": self.model_id,
                "revision": self.revision,
                "weights_sha256": self.weights_sha256,
                "native_transform": self.native_transform,
                "latent_shape": list(self.latent_shape),
                "dtype": str(self.grids.dtype),
                "image_ids_sha256": digest(self.image_ids),
                "source_hashes_sha256": digest([self.source_hashes[i] for i in self.image_ids]),
                "shards_sha256": self.shards_sha256,
            }
        )

    def save(self, out_dir: Path, *, shard_size: int = 4096) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        shards: list[dict[str, Any]] = []
        shards_sha: dict[str, str] = {}
        n = len(self.image_ids)
        for s_idx, start in enumerate(range(0, n, int(shard_size))):
            stop = min(start + int(shard_size), n)
            shard_name = f"rae_large_part-{s_idx:03d}.safetensors"
            shard_path = out / shard_name
            sub_ids = self.image_ids[start:stop]
            sub_hashes = [self.source_hashes[i] for i in sub_ids]
            sub_grids = self.grids[start:stop].to(torch.float16).contiguous()
            meta = {
                "model_id": self.model_id,
                "revision": self.revision,
                "weights_sha256": self.weights_sha256,
                "native_transform": self.native_transform,
                "latent_shape": json.dumps(list(self.latent_shape)),
                "image_ids": json.dumps(sub_ids),
                "source_sha256": json.dumps(sub_hashes),
            }
            with atomic_path(shard_path) as tmp:
                save_safetensors_pt({"grids": sub_grids}, str(tmp), metadata=meta)
            sha = sha256_file(shard_path)
            shards_sha[shard_name] = sha
            shards.append(
                {
                    "file": shard_name,
                    "start": start,
                    "stop": stop,
                    "rows": stop - start,
                    "sha256": sha,
                }
            )
        self.shards_sha256 = shards_sha
        manifest = {
            "schema": 1,
            "artifact_kind": "stage6_2_native_rae_large_target_bank",
            "model_id": self.model_id,
            "revision": self.revision,
            "weights_sha256": self.weights_sha256,
            "native_transform": self.native_transform,
            "latent_shape": list(self.latent_shape),
            "dtype": "float16",
            "n_images": n,
            "image_ids": self.image_ids,
            "source_sha256": [self.source_hashes[i] for i in self.image_ids],
            "image_ids_sha256": digest(self.image_ids),
            "source_hashes_sha256": digest([self.source_hashes[i] for i in self.image_ids]),
            "shards": shards,
            "binding_digest": self.binding_digest(),
        }
        manifest_path = out / "manifest.json"
        with atomic_path(manifest_path) as tmp:
            tmp.write_text(json.dumps(manifest, indent=2) + "\n")
        self.manifest_sha256 = sha256_file(manifest_path)
        return manifest_path

    @classmethod
    def load(
        cls,
        manifest_path: Path,
        *,
        expected_image_ids: Sequence[str],
        expected_source_hashes: Mapping[str, str],
        expected_model_id: str | None = None,
        expected_revision: str | None = None,
        expected_weights_sha256: str | None = None,
        expected_latent_shape: Sequence[int] | None = None,
    ) -> "BoundNativeRAETargetBank":
        mp = Path(manifest_path)
        if not mp.is_file():
            raise FileNotFoundError(f"Missing RAE target bank manifest: {mp}")
        m = json.loads(mp.read_text())
        exp_model, exp_rev, exp_shape, exp_wsha = RELEASES["large"]
        exp_model = expected_model_id or exp_model
        exp_rev = expected_revision or exp_rev
        exp_wsha = expected_weights_sha256 or exp_wsha
        exp_shape_list = list(expected_latent_shape or exp_shape)

        if (
            m.get("model_id") != exp_model
            or m.get("revision") != exp_rev
            or m.get("weights_sha256") != exp_wsha
            or m.get("native_transform") != NATIVE_TRANSFORM
            or m.get("latent_shape") != exp_shape_list
        ):
            raise ValueError(
                f"Incompatible RAE target bank metadata in {mp}: "
                f"model={m.get('model_id')} rev={m.get('revision')} "
                f"transform={m.get('native_transform')} shape={m.get('latent_shape')}"
            )

        exp_ids = [str(i) for i in expected_image_ids]
        saved_ids = [str(i) for i in m.get("image_ids", [])]
        if saved_ids != exp_ids:
            raise ValueError(
                f"RAE target bank image_ids mismatch or permuted ordering in {mp}"
            )
        saved_hashes = [str(h) for h in m.get("source_sha256", [])]
        exp_hashes = [str(expected_source_hashes[i]) for i in exp_ids]
        if saved_hashes != exp_hashes:
            raise ValueError(f"RAE target bank source_sha256 mismatch in {mp}")

        parts: list[torch.Tensor] = []
        shards_sha: dict[str, str] = {}
        seen_ids: list[str] = []
        seen_hashes: list[str] = []
        for s_info in m.get("shards", []):
            sp = mp.parent / s_info["file"]
            if not sp.is_file():
                raise FileNotFoundError(f"Missing RAE shard {sp}")
            actual_sha = sha256_file(sp)
            if actual_sha != s_info["sha256"]:
                raise ValueError(f"RAE shard SHA-256 mismatch for {sp}")
            shards_sha[s_info["file"]] = actual_sha
            with safe_open(str(sp), framework="pt", device="cpu") as f:
                smeta = f.metadata()
                if (
                    smeta.get("model_id") != exp_model
                    or smeta.get("revision") != exp_rev
                    or smeta.get("weights_sha256") != exp_wsha
                    or smeta.get("native_transform") != NATIVE_TRANSFORM
                ):
                    raise ValueError(f"RAE shard header mismatch in {sp}")
                s_ids = json.loads(smeta["image_ids"])
                s_hs = json.loads(smeta["source_sha256"])
                seen_ids.extend(s_ids)
                seen_hashes.extend(s_hs)
                g = f.get_tensor("grids")
                if g.ndim != 4 or list(g.shape[1:]) != exp_shape_list or len(g) != len(s_ids):
                    raise ValueError(f"Invalid shard tensor shape in {sp}: {tuple(g.shape)}")
                if not torch.isfinite(g).all():
                    raise ValueError(f"Nonfinite RAE targets in shard {sp}")
                parts.append(g)

        if seen_ids != exp_ids or seen_hashes != exp_hashes:
            raise ValueError(f"Sharded RAE IDs/hashes disagree with manifest {mp}")
        grids = torch.cat(parts, dim=0).contiguous()
        bank = cls(
            image_ids=exp_ids,
            grids=grids,
            source_hashes=dict(zip(exp_ids, exp_hashes, strict=True)),
            model_id=exp_model,
            revision=exp_rev,
            weights_sha256=exp_wsha,
            native_transform=NATIVE_TRANSFORM,
            manifest_sha256=sha256_file(mp),
            shards_sha256=shards_sha,
        )
        if m.get("binding_digest") != bank.binding_digest():
            raise ValueError(f"RAE target bank binding_digest mismatch in {mp}")
        return bank


# ---------------------------------------------------------------------------
# 5. Strictly Bound FP16 Frozen UBM Token Cache
# ---------------------------------------------------------------------------


def build_ubm_token_binding(
    *,
    backbone_name: str,
    backbone_checkpoint_sha256: str,
    backbone_state_sha256: str,
    neuro_cache_sha256: str,
    preprocessing_digest: str,
    channel_names: Sequence[str],
    channel_positions_mni_m: torch.Tensor | np.ndarray,
    split_trial_identities: Mapping[str, Sequence[tuple[str, str]]],
    token_geometry: Mapping[str, Any],
) -> dict[str, Any]:
    """Build strict binding descriptor for FP16 cached UBM `[N, C, T, 768]` tokens."""
    pos_np = np.asarray(
        channel_positions_mni_m.detach().cpu().numpy()
        if isinstance(channel_positions_mni_m, torch.Tensor)
        else channel_positions_mni_m,
        dtype=np.float32,
    )
    return {
        "schema": 1,
        "artifact_kind": "stage6_2_frozen_ubm_tokens_fp16",
        "backbone_name": str(backbone_name),
        "backbone_checkpoint_sha256": str(backbone_checkpoint_sha256),
        "backbone_state_sha256": str(backbone_state_sha256),
        "neuro_cache_sha256": str(neuro_cache_sha256),
        "preprocessing_digest": str(preprocessing_digest),
        "channel_names": [str(c) for c in channel_names],
        "channel_positions_sha256": digest(np.round(pos_np, 6).tolist()),
        "split_identities_sha256": {
            str(k): digest([[str(s), str(i)] for s, i in v])
            for k, v in sorted(split_trial_identities.items())
        },
        "n_channels": int(token_geometry["n_channels"]),
        "n_times": int(token_geometry["n_times"]),
        "token_dim": int(token_geometry["token_dim"]),
        "token_order": str(token_geometry["token_order"]),
        "dtype": "float16",
    }


def save_bound_ubm_tokens(
    out_dir: Path,
    stem: str,
    tokens_by_split: Mapping[str, torch.Tensor],
    binding: Mapping[str, Any],
) -> tuple[Path, Path, str]:
    """Save FP16 `[N, C, T, 768]` tokens with strict manifest & SHA-256."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    st_path = out / f"{stem}.safetensors"
    manifest_path = out / f"{stem}.manifest.json"
    tensors: dict[str, torch.Tensor] = {}
    shapes: dict[str, list[int]] = {}
    exp_tail = (int(binding["n_channels"]), int(binding["n_times"]), int(binding["token_dim"]))
    for k, v in sorted(tokens_by_split.items()):
        t = v.detach().cpu().to(torch.float16).contiguous()
        if t.ndim != 4 or tuple(t.shape[1:]) != exp_tail:
            raise ValueError(f"Token split {k!r} shape {tuple(t.shape)} != (*, {exp_tail})")
        if not torch.isfinite(t).all():
            raise ValueError(f"Nonfinite tokens in split {k!r}")
        tensors[k] = t
        shapes[k] = list(t.shape)
    with atomic_path(st_path) as tmp:
        save_safetensors_pt(tensors, str(tmp), metadata={"binding_digest": digest(dict(binding))})
    st_sha = sha256_file(st_path)
    payload = {
        "binding": dict(binding),
        "binding_digest": digest(dict(binding)),
        "shapes": shapes,
        "tokens_file": st_path.name,
        "tokens_sha256": st_sha,
    }
    with atomic_path(manifest_path) as tmp:
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return manifest_path, st_path, st_sha


def load_bound_ubm_tokens(
    manifest_path: Path,
    expected_binding: Mapping[str, Any],
    *,
    expected_counts: Mapping[str, int] | None = None,
) -> tuple[dict[str, torch.Tensor], str]:
    """Load & strictly verify FP16 UBM token cache against every binding field."""
    mp = Path(manifest_path)
    if not mp.is_file():
        raise FileNotFoundError(f"Missing UBM token manifest: {mp}")
    saved = json.loads(mp.read_text())
    if saved.get("binding") != dict(expected_binding) or saved.get("binding_digest") != digest(
        dict(expected_binding)
    ):
        raise ValueError(f"UBM token cache binding mismatch in {mp}")
    st_path = mp.parent / saved["tokens_file"]
    if not st_path.is_file():
        raise FileNotFoundError(f"Missing UBM token tensor file: {st_path}")
    actual_sha = sha256_file(st_path)
    if actual_sha != saved.get("tokens_sha256"):
        raise ValueError(f"UBM token tensor SHA-256 mismatch for {st_path}")
    tensors = load_safetensors_pt(str(st_path), device="cpu")
    exp_tail = (
        int(expected_binding["n_channels"]),
        int(expected_binding["n_times"]),
        int(expected_binding["token_dim"]),
    )
    for k, t in tensors.items():
        if t.ndim != 4 or tuple(t.shape[1:]) != exp_tail:
            raise ValueError(f"Token split {k!r} shape {tuple(t.shape)} != (*, {exp_tail})")
        if not torch.isfinite(t).all():
            raise ValueError(f"Nonfinite UBM tokens in cached split {k!r}")
        if expected_counts is not None and k in expected_counts and len(t) != int(expected_counts[k]):
            raise ValueError(
                f"Token split {k!r} count {len(t)} != expected {expected_counts[k]}"
            )
    if expected_counts is not None and set(expected_counts.keys()) != set(tensors.keys()):
        raise ValueError(
            f"Token split keys {sorted(tensors.keys())} != expected {sorted(expected_counts.keys())}"
        )
    return tensors, actual_sha


# ---------------------------------------------------------------------------
# 6. Streaming Indexed Reference Fitting (No Trial-Level Target Duplication)
# ---------------------------------------------------------------------------


@torch.no_grad()
def fit_reference_indexed(
    model: ReconstructionFirstReadout,
    x_train: torch.Tensor,
    y_unique: torch.Tensor,
    y_indices: torch.Tensor,
    *,
    batch_size: int = 32,
) -> None:
    """Two-pass streaming FP64/FP32 `fit_reference` gathering unique FP16 RAE targets by index.

    Produces identical statistics to `ReconstructionFirstReadout.fit_reference` without
    duplicating `[U, 1024, 16, 16]` RAE targets across repeated trials.
    """
    n = len(x_train)
    if n < 2 or len(y_indices) != n or batch_size < 1:
        raise ValueError("need matching nontrivial training arrays and positive batch size")
    if x_train.shape[1:] != model.x_mean.shape[1:] or y_unique.shape[1:] != model.y_mean.shape[1:]:
        raise ValueError("training references do not match model geometry")
    dev = model.y_mean.device
    xsum = torch.zeros_like(model.x_mean, dtype=torch.float64)
    ysum = torch.zeros_like(model.y_mean, dtype=torch.float64)
    for i in range(0, n, batch_size):
        xb = x_train[i : i + batch_size].to(dev)
        yb = y_unique.index_select(0, y_indices[i : i + batch_size]).to(dev)
        if not torch.isfinite(xb).all() or not torch.isfinite(yb).all():
            raise ValueError("nonfinite training input or RAE target during reference fit")
        xsum += xb.sum(0, dtype=torch.float64)
        ysum += yb.sum(0, dtype=torch.float64)
    model.x_mean.copy_(xsum / n)
    model.y_mean.copy_(ysum / n)

    xsum.zero_()
    vg = torch.zeros_like(model.var_global, dtype=torch.float64)
    vs = torch.zeros_like(vg)
    for i in range(0, n, batch_size):
        x = x_train[i : i + batch_size].to(dev, torch.float32) - model.x_mean
        xsum += x.square().sum(0, dtype=torch.float64)
        yb = y_unique.index_select(0, y_indices[i : i + batch_size]).to(dev, torch.float32)
        g, s = decompose(yb - model.y_mean)
        vg += g.square().sum(0, dtype=torch.float64)
        vs += s.square().mean((-2, -1), keepdim=True).sum(0, dtype=torch.float64)
    scale = (xsum / n).sqrt()
    model.x_scale.copy_(torch.where(scale > 1e-8, scale, torch.ones_like(scale)))
    for buf, sums in ((model.var_global, vg), (model.var_spatial, vs)):
        var = sums / n
        buf.copy_(var.clamp_min((var.median() * 1e-4).clamp_min(1e-8)))
    if not all(
        torch.isfinite(t).all()
        for t in (model.x_mean, model.x_scale, model.y_mean, model.var_global, model.var_spatial)
    ):
        raise ValueError("nonfinite training statistics")


# ---------------------------------------------------------------------------
# 7. Exact Two-Scalar Nonnegative Amplitude Gain Calibration (Section 4)
# ---------------------------------------------------------------------------


@torch.no_grad()
def fit_scalar_amplitude_gains_streaming(
    model: ReconstructionFirstReadout,
    x_calib: torch.Tensor,
    y_unique: torch.Tensor,
    y_indices: torch.Tensor,
    *,
    batch_size: int = 32,
) -> dict[str, float]:
    """Fit exactly two nonnegative scalar gains on `dev_calib`: global and spatial residual.

    For each component independently, using centered native DINO components from `decompose()`
    and the existing train-only variance buffers (`var_global`, `var_spatial`):
        gain = max(0, sum(pred * target / variance) / sum(pred^2 / variance))
    Returns 0.0 for a zero denominator.
    """
    n = len(x_calib)
    if n < 1 or len(y_indices) != n:
        raise ValueError("calib tokens and y_indices must be nonempty and aligned")
    dev = model.y_mean.device
    model.eval()
    inv_vg = (1.0 / model.var_global.double()).to(dev)
    inv_vs = (1.0 / model.var_spatial.double()).to(dev)
    y_mu = model.y_mean.float().to(dev)

    num_g = torch.zeros((), dtype=torch.float64, device=dev)
    den_g = torch.zeros((), dtype=torch.float64, device=dev)
    num_s = torch.zeros((), dtype=torch.float64, device=dev)
    den_s = torch.zeros((), dtype=torch.float64, device=dev)

    for i in range(0, n, batch_size):
        xb = x_calib[i : i + batch_size].to(dev)
        yb = y_unique.index_select(0, y_indices[i : i + batch_size]).to(dev, torch.float32)
        pred_delta = model.predict_delta(xb).float()
        if not torch.isfinite(pred_delta).all() or not torch.isfinite(yb).all():
            raise ValueError("nonfinite tensors during dev_calib gain fitting")
        pg, ps = decompose(pred_delta)
        tg, ts = decompose(yb - y_mu)
        pg64, tg64 = pg.double(), tg.double()
        ps64, ts64 = ps.double(), ts.double()
        num_g += (pg64 * tg64 * inv_vg).sum()
        den_g += (pg64.square() * inv_vg).sum()
        num_s += (ps64 * ts64 * inv_vs).sum()
        den_s += (ps64.square() * inv_vs).sum()

    dg = float(den_g.item())
    ds = float(den_s.item())
    ng = float(num_g.item())
    ns = float(num_s.item())
    gain_global = 0.0 if dg <= 0.0 else max(0.0, ng / dg)
    gain_spatial = 0.0 if ds <= 0.0 else max(0.0, ns / ds)
    return {
        "gain_global": float(gain_global),
        "gain_spatial": float(gain_spatial),
        "num_global": ng,
        "den_global": dg,
        "num_spatial": ns,
        "den_spatial": ds,
        "n_calib": int(n),
    }


def apply_scalar_amplitude_gains(
    pred_delta: torch.Tensor,
    gain_global: float,
    gain_spatial: float,
) -> torch.Tensor:
    """Return calibrated centered delta `gain_global * global + gain_spatial * spatial`."""
    if gain_global < 0.0 or gain_spatial < 0.0:
        raise ValueError(f"Gains must be nonnegative, got ({gain_global}, {gain_spatial})")
    g, s = decompose(pred_delta.float())
    return float(gain_global) * g + float(gain_spatial) * s


def reconstruct_calibrated_grid(
    y_mean: torch.Tensor,
    pred_delta: torch.Tensor,
    gain_global: float,
    gain_spatial: float,
) -> torch.Tensor:
    """Reconstruct `z = y_mean + gain_global * global + gain_spatial * spatial`."""
    return y_mean.float() + apply_scalar_amplitude_gains(pred_delta, gain_global, gain_spatial)


# ---------------------------------------------------------------------------
# 8. Deterministic Controls, Effective Rank, Bootstrap & Promotion Gate
# ---------------------------------------------------------------------------


def derange_by_image_id(image_ids: Sequence[str], seed: int) -> np.ndarray:
    """Return a permutation `perm` of `0..N-1` with `image_ids[perm[i]] != image_ids[i]` for all `i`."""
    ids = [str(i) for i in image_ids]
    n = len(ids)
    if n < 2 or len(set(ids)) < 2:
        raise ValueError("Need at least 2 distinct image_ids to construct an image-ID derangement")
    counts: dict[str, int] = {}
    for iid in ids:
        counts[iid] = counts.get(iid, 0) + 1
    if max(counts.values()) * 2 > n:
        raise ValueError(
            f"Impossible to derange image_ids: majority class count {max(counts.values())} > N/2 ({n/2})"
        )
    rng = np.random.default_rng(int(seed))
    # Sort indices by descending class frequency (randomized within ties), then cyclic-shift by max_count
    grouped: dict[str, list[int]] = {}
    for idx, iid in enumerate(ids):
        grouped.setdefault(iid, []).append(idx)
    for g in grouped.values():
        rng.shuffle(g)
    groups_sorted = sorted(grouped.values(), key=lambda g: (-len(g), int(rng.integers(0, 1 << 30))))
    ordered = np.array([idx for g in groups_sorted for idx in g], dtype=np.int64)
    shift = len(groups_sorted[0])
    shifted = np.roll(ordered, -shift)
    perm = np.empty(n, dtype=np.int64)
    perm[ordered] = shifted
    if any(ids[int(perm[i])] == ids[i] for i in range(n)):
        raise RuntimeError("Internal error: derangement left an unchanged image_id")
    if len(set(perm.tolist())) != n:
        raise RuntimeError("Internal error: derangement is not a bijection")
    return perm


def sample_train_matched_random_tokens(
    train_tokens: torch.Tensor,
    target_n: int,
    *,
    seed: int,
    batch_size: int = 256,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Draw independent Gaussian tokens matching `train_tokens` exact unfloored coordinate moments."""
    n_tr = len(train_tokens)
    if n_tr < 2 or target_n < 1:
        raise ValueError("Need >=2 training tokens and target_n >= 1")
    ref = train_tokens[0].double()
    s = torch.zeros_like(ref)
    ss = torch.zeros_like(ref)
    for i in range(0, n_tr, batch_size):
        chunk = train_tokens[i : i + batch_size].double()
        d = chunk - ref
        s += d.sum(0)
        ss += d.square().sum(0)
    shift = s / n_tr
    mu = (ref + shift).float()
    sd = (ss / n_tr - shift.square()).clamp_min(0.0).sqrt().float()

    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 1]))
    out = torch.empty((int(target_n), *train_tokens.shape[1:]), dtype=torch.float32, device="cpu")
    for i in range(0, int(target_n), batch_size):
        chunk = out[i : i + batch_size]
        z = torch.from_numpy(rng.standard_normal(tuple(chunk.shape), dtype=np.float32))
        chunk.copy_(z).mul_(sd).add_(mu)
    stats = {
        "raw_rms": float((mu.square() + sd.square()).mean().sqrt().item()),
        "mean_coordinate_variance": float(sd.square().mean().item()),
    }
    return out, stats


def effective_rank_from_vectors(vectors: np.ndarray) -> dict[str, float]:
    """Entropy effective rank and participation ratio of `[N, D]` vectors (mean-centered)."""
    x = np.asarray(vectors, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError(f"Expected 2D [N>=2, D], got {x.shape}")
    xc = x - x.mean(axis=0, keepdims=True)
    n, d = xc.shape
    if n > 2 * d:
        gram = (xc.T @ xc) / float(n - 1)
        gram = 0.5 * (gram + gram.T)
        eig = np.clip(np.linalg.eigvalsh(gram), 0.0, None)
    else:
        s = np.linalg.svd(xc, compute_uv=False)
        eig = (s ** 2) / float(n - 1)
    total = float(eig.sum())
    if total <= 1e-18:
        return {"entropy_effective_rank": 0.0, "participation_ratio": 0.0, "total_variance": 0.0}
    p = eig / total
    p_nz = p[p > 1e-15]
    ent = float(-(p_nz * np.log(p_nz)).sum())
    return {
        "entropy_effective_rank": float(np.exp(ent)),
        "participation_ratio": float((total ** 2) / max(float((eig ** 2).sum()), 1e-18)),
        "total_variance": total,
    }


def paired_image_bootstrap_ci(
    vals_a: Sequence[float] | np.ndarray,
    vals_b: Sequence[float] | np.ndarray,
    *,
    n_draws: int = 2000,
    seed: int = 20260501,
) -> dict[str, float | int]:
    """Paired image-level bootstrap 95% CI for `mean(vals_a - vals_b)` over `n_draws` draws."""
    a = np.asarray(vals_a, dtype=np.float64).reshape(-1)
    b = np.asarray(vals_b, dtype=np.float64).reshape(-1)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError(f"Expected equal nonempty 1D arrays, got {a.shape} vs {b.shape}")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite values in paired_image_bootstrap_ci")
    diff = a - b
    n = len(diff)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_draws), n))
    boot = diff[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "delta": float(diff.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_units": int(n),
        "n_draws": int(n_draws),
    }


def aggregate_per_unique_image(
    values: np.ndarray,
    image_ids: Sequence[str],
    ordered_unique_ids: Sequence[str],
) -> np.ndarray:
    """Average per-trial metric values within each unique image in `ordered_unique_ids` order."""
    vals = np.asarray(values, dtype=np.float64).reshape(-1)
    if len(vals) != len(image_ids):
        raise ValueError("values and image_ids length mismatch")
    buckets: dict[str, list[float]] = {}
    for iid, v in zip(image_ids, vals, strict=True):
        buckets.setdefault(str(iid), []).append(float(v))
    out = np.empty(len(ordered_unique_ids), dtype=np.float64)
    for idx, iid in enumerate(ordered_unique_ids):
        arr = buckets.get(str(iid))
        if not arr:
            raise KeyError(f"Missing image_id {iid!r} in aggregate_per_unique_image")
        out[idx] = float(np.mean(arr))
    return out


def evaluate_stage6_2_promotion_gate(
    *,
    ci_vs_r0: Mapping[str, Mapping[str, Any]],
    ci_vs_mean: Mapping[str, Mapping[str, Any]],
    ci_vs_shuffled: Mapping[str, Mapping[str, Any]],
    candidate_name: str = "r1",
    decoded_residual_metric: str = "pixel_residual_pearson_r",
) -> dict[str, Any]:
    """Strict Stage 6.2 promotion gate (Section 5).

    Promote R1 ONLY IF it:
      1. Improves over R0 (spatial_nmse CI upper < 0 AND decoded residual spatial corr CI lower > 0),
      2. Beats train_mean in spatial_nmse (CI upper < 0),
      3. Beats shuffled (image-ID-deranged EEG) in spatial_nmse (CI upper < 0),
      4. Improves decoded residual spatial correlation over train_mean (CI lower > 0),
      5. Improves decoded residual spatial correlation over shuffled (CI lower > 0).
    All paired 95% CIs must strictly exclude zero.
    """
    checks = {
        "beats_r0_spatial_nmse": bool(float(ci_vs_r0["spatial_nmse"]["ci_high"]) < 0.0),
        "beats_r0_decoded_residual_spatial_corr": bool(
            float(ci_vs_r0[decoded_residual_metric]["ci_low"]) > 0.0
        ),
        "beats_train_mean_spatial_nmse": bool(float(ci_vs_mean["spatial_nmse"]["ci_high"]) < 0.0),
        "beats_shuffled_spatial_nmse": bool(float(ci_vs_shuffled["spatial_nmse"]["ci_high"]) < 0.0),
        "beats_train_mean_decoded_residual_spatial_corr": bool(
            float(ci_vs_mean[decoded_residual_metric]["ci_low"]) > 0.0
        ),
        "beats_shuffled_decoded_residual_spatial_corr": bool(
            float(ci_vs_shuffled[decoded_residual_metric]["ci_low"]) > 0.0
        ),
    }
    promoted = all(checks.values())
    failed = [k for k, v in checks.items() if not v]
    return {
        "candidate": str(candidate_name),
        "decoded_residual_metric": str(decoded_residual_metric),
        "checks": checks,
        "promote": bool(promoted),
        "failed_checks": failed,
        "verdict": (
            f"PROMOTE {candidate_name}"
            if promoted
            else f"DO NOT PROMOTE {candidate_name} — retain Run A as semantic incumbent"
        ),
    }


# ---------------------------------------------------------------------------
# 9. Stage 6.3 Integrity Fixes & Native DINO Amplitude Recovery Primitives
# ---------------------------------------------------------------------------


def _infer_things_root_from_manifest(manifest: RecordingManifest) -> Path | None:
    """Infer THINGS-EEG2 BEP044 dataset root (containing `stimuli/stimuli.tsv`) from image paths."""
    for tr in manifest.trials:
        if tr.image_path:
            p = Path(tr.image_path)
            for parent in p.parents:
                if (parent / things_eeg2.STIMULI).is_file():
                    return parent
    return None


def verify_official_test_exclusion(
    *,
    manifest_path: Path,
    dev_image_ids: Sequence[str],
    neuro_meta: Mapping[str, Any] | None = None,
    things_root: Path | None = None,
    require_bep044_stimuli_table: bool = True,
) -> dict[str, Any]:
    """Verify official THINGS-EEG2 test split exclusion against authoritative manifest & BEP044 table.

    Unlike checking an empty `complete_reserved_image_ids` field, this verifies:
      1. `manifest_path` SHA-256 matches `neuro_meta["manifest_sha256"]` when present.
      2. Zero trials in `dev_image_ids` belong to `official_split == "test"` or `split == "test"`
         or carry a `stim-test*` ID.
      3. Every `image_id` in `dev_image_ids` exists in `manifest_path` with `official_split == "train"`.
      4. Authoritative BEP044 `stimuli/stimuli.tsv` (`things_eeg2.stimulus_index(..., include_official_test=True)`)
         contains the expected 200 official test IDs (`stim-test001..stim-test200`), with ZERO ID overlap
         (and zero JPEG content-SHA256 overlap if test images are extracted on disk).
    """
    mp = Path(manifest_path)
    if not mp.is_file():
        raise FileNotFoundError(f"Authoritative manifest not found: {mp}")
    manifest_sha = sha256_file(mp)
    if neuro_meta and neuro_meta.get("manifest_sha256"):
        if str(neuro_meta["manifest_sha256"]) != manifest_sha:
            raise ValueError(
                f"Manifest SHA-256 mismatch: neuro cache expects {neuro_meta['manifest_sha256']}, "
                f"got {manifest_sha} for {mp}"
            )

    manifest = RecordingManifest.read(mp)
    dev_set = {str(i) for i in dev_image_ids}

    manifest_train_ids: set[str] = set()
    manifest_test_ids: set[str] = set()
    manifest_test_trial_count = 0
    for tr in manifest.trials:
        if tr.image_id is None:
            continue
        iid = str(tr.image_id)
        is_test = (
            tr.official_split == "test"
            or tr.split == "test"
            or iid.startswith("stim-test")
            or (tr.image_path is not None and "/test_images/" in str(tr.image_path))
        )
        if is_test:
            manifest_test_ids.add(iid)
            manifest_test_trial_count += 1
        elif tr.official_split == "train":
            manifest_train_ids.add(iid)

    bad_prefix = sorted(i for i in dev_set if i.startswith("stim-test"))
    if bad_prefix:
        raise RuntimeError(f"Official test image IDs found in development set: {bad_prefix[:5]}")
    overlap_manifest_test = sorted(dev_set & manifest_test_ids)
    if overlap_manifest_test:
        raise RuntimeError(
            f"Development set overlaps {len(overlap_manifest_test)} official test IDs from manifest "
            f"(sample: {overlap_manifest_test[:5]})"
        )
    unknown_in_manifest = sorted(dev_set - manifest_train_ids)
    if unknown_in_manifest:
        raise RuntimeError(
            f"{len(unknown_in_manifest)} development image IDs are not verified as official_split='train' "
            f"in {mp} (sample: {unknown_in_manifest[:5]})"
        )

    resolved_root = Path(things_root) if things_root is not None else _infer_things_root_from_manifest(manifest)
    bep_test_ids: set[str] = set()
    stimuli_tsv_sha: str | None = None
    test_jpegs_on_disk = 0
    if resolved_root is not None and (resolved_root / things_eeg2.STIMULI).is_file():
        stim_path = resolved_root / things_eeg2.STIMULI
        stimuli_tsv_sha = sha256_file(stim_path)
        all_stim = things_eeg2.stimulus_index(resolved_root, include_official_test=True)
        bep_test_ids = {k for k in all_stim if k.startswith("stim-test")}
        if len(bep_test_ids) != 200:
            raise ValueError(
                f"Expected 200 authoritative official test IDs in {stim_path}, got {len(bep_test_ids)}"
            )
        bep_overlap = sorted(dev_set & bep_test_ids)
        if bep_overlap:
            raise RuntimeError(
                f"Development set overlaps {len(bep_overlap)} authoritative BEP044 official test IDs: "
                f"{bep_overlap[:5]}"
            )
        for tid in sorted(bep_test_ids):
            tp = resolved_root / all_stim[tid].image_file
            if tp.is_file():
                test_jpegs_on_disk += 1
    elif require_bep044_stimuli_table:
        raise FileNotFoundError(
            f"Authoritative BEP044 stimuli table ({things_eeg2.STIMULI}) not found; "
            f"pass --things-root explicitly to verify official 200-image test exclusion."
        )

    authoritative_test_ids = bep_test_ids | manifest_test_ids
    return {
        "manifest_path": str(mp),
        "manifest_sha256": manifest_sha,
        "manifest_official_train_unique_images": len(manifest_train_ids),
        "manifest_official_test_trial_count": manifest_test_trial_count,
        "manifest_official_test_unique_images": len(manifest_test_ids),
        "things_root": str(resolved_root) if resolved_root is not None else None,
        "stimuli_tsv_sha256": stimuli_tsv_sha,
        "authoritative_official_test_image_count": len(authoritative_test_ids),
        "official_test_id_overlap_count": len(dev_set & authoritative_test_ids),
        "official_test_jpegs_present_on_disk": test_jpegs_on_disk,
        "dev_unique_images_verified_official_train": len(dev_set),
        "official_test_untouched": True,
    }


@torch.no_grad()
def decode_raw_with_stats(
    rae: Any,
    latents: torch.Tensor,
    *,
    batch_size: int = 16,
    device: torch.device | str = "cpu",
    reject_nonfinite: bool = True,
    label: str = "decode",
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    """Decode native latents via `rae.decode_raw()` and record pre-clipping range & clipping stats."""
    n = int(len(latents))
    if n < 1:
        raise ValueError(f"Empty latents passed to decode_raw_with_stats ({label})")
    raw_parts: list[torch.Tensor] = []
    for start in range(0, n, int(batch_size)):
        stop = min(start + int(batch_size), n)
        xb = latents[start:stop].to(device=device, dtype=torch.float32)
        if not torch.isfinite(xb).all():
            if reject_nonfinite:
                raise ValueError(f"Nonfinite input latents for {label}")
            return None, {"finite": False, "reason": "nonfinite_input_latents", "n_images": n}
        raw = rae.decode_raw(xb).float().cpu()
        if not torch.isfinite(raw).all():
            if reject_nonfinite:
                raise ValueError(f"Nonfinite decoded pixels for {label}")
            return None, {"finite": False, "reason": "nonfinite_decoded_pixels", "n_images": n}
        raw_parts.append(raw)

    raw_all = torch.cat(raw_parts, dim=0)
    flat = raw_all.reshape(-1)
    # Deterministic quantiles (subsample uniformly if huge to avoid torch.quantile 16M-elem limit)
    if flat.numel() > 2_000_000:
        stride = max(1, flat.numel() // 2_000_000)
        q_src = flat[::stride]
    else:
        q_src = flat
    q01, q99 = torch.quantile(q_src, torch.tensor([0.01, 0.99], dtype=torch.float32)).tolist()
    below = float((raw_all < 0.0).float().mean().item())
    above = float((raw_all > 1.0).float().mean().item())
    stats = {
        "finite": True,
        "n_images": n,
        "raw_min": float(raw_all.min().item()),
        "raw_max": float(raw_all.max().item()),
        "raw_mean": float(raw_all.mean().item()),
        "raw_std": float(raw_all.std(unbiased=False).item()),
        "raw_p01": float(q01),
        "raw_p99": float(q99),
        "frac_below_0": below,
        "frac_above_1": above,
        "clipping_fraction": float(below + above),
    }
    return raw_all.clamp(0.0, 1.0), stats


def per_image_pairwise_two_way(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Per-image 2-way identification accuracy whose mean matches `pairwise_two_way(pred, target)`."""
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    if p.ndim != 2 or p.shape != t.shape or p.shape[0] < 2:
        raise ValueError(f"Expected matching [N>=2, D] arrays, got {p.shape} vs {t.shape}")
    n = p.shape[0]
    p_norm = np.linalg.norm(p, axis=1, keepdims=True)
    t_norm = np.linalg.norm(t, axis=1, keepdims=True)
    p_u = np.where(p_norm > 1e-12, p / np.maximum(p_norm, 1e-12), 0.0)
    t_u = np.where(t_norm > 1e-12, t / np.maximum(t_norm, 1e-12), 0.0)
    sim = p_u @ t_u.T
    diag = np.diag(sim)[:, None]
    eye = np.eye(n, dtype=bool)
    wins = ((diag > sim) & (~eye)).sum(axis=1).astype(np.float64)
    ties = ((diag == sim) & (~eye)).sum(axis=1).astype(np.float64)
    acc = (wins + 0.5 * ties) / float(n - 1)
    # Zero-norm predictions (e.g. constant mean after centering) score exactly chance 0.5
    zero_mask = p_norm.reshape(-1) <= 1e-12
    acc[zero_mask] = 0.5
    return acc


def select_stage6_3_amplitude_gains(
    grid_results: Sequence[Mapping[str, Any]],
    *,
    baseline_key: tuple[float, float] = (1.0, 1.0),
) -> dict[str, Any]:
    """Select `(gain_g, gain_s)` on `dev_calib` per Stage 6.3 Section 3.

    Rule:
      - Reject nonfinite outputs (either real R1 or identically amplified shuffled).
      - Require strict improvement of R1 over identically amplified shuffled predictions in BOTH:
          1. ConvNeXt correspondence (`convnext_cos > shuf_convnext_cos`)
          2. 4x4 edge residual cosine (`edge_4x4_residual_cos > shuf_edge_4x4_residual_cos`)
      - Maximize decoded `pixel_residual_pearson_r` among eligible points (tie-break: smaller
        `gain_g + gain_s`, then smaller `gain_g`).
      - Always record `(1.0, 1.0)` baseline; fall back to `(1.0, 1.0)` if no grid point qualifies.
    """
    baseline_row = None
    eligible: list[dict[str, Any]] = []
    annotated: list[dict[str, Any]] = []

    for row in grid_results:
        gg = float(row["gain_g"])
        gs = float(row["gain_s"])
        r1_m = row.get("r1") or {}
        sh_m = row.get("shuffled") or {}
        finite = bool(row.get("finite", False)) and bool(r1_m.get("finite", True)) and bool(
            sh_m.get("finite", True)
        )
        if finite:
            res_r = float(r1_m["pixel_residual_pearson_r"])
            beats_conv = bool(float(r1_m["convnext_cos"]) > float(sh_m["convnext_cos"]))
            beats_conv_2way = bool(
                float(r1_m.get("convnext_pairwise_2way", 0.5))
                > float(sh_m.get("convnext_pairwise_2way", 0.5))
            )
            beats_edge = bool(
                float(r1_m["edge_4x4_residual_cos"]) > float(sh_m["edge_4x4_residual_cos"])
            )
            all_vals_finite = all(
                math.isfinite(float(v))
                for v in (
                    res_r,
                    r1_m["convnext_cos"],
                    sh_m["convnext_cos"],
                    r1_m["edge_4x4_residual_cos"],
                    sh_m["edge_4x4_residual_cos"],
                )
            )
            finite = all_vals_finite
            is_eligible = finite and beats_conv and beats_edge
        else:
            res_r = float("-inf")
            beats_conv = False
            beats_conv_2way = False
            beats_edge = False
            is_eligible = False

        rec = {
            **dict(row),
            "gain_g": gg,
            "gain_s": gs,
            "finite": finite,
            "beats_shuffled_convnext_cos": beats_conv,
            "beats_shuffled_convnext_2way": beats_conv_2way,
            "beats_shuffled_edge_4x4_res": beats_edge,
            "eligible": is_eligible,
        }
        annotated.append(rec)
        if (gg, gs) == (float(baseline_key[0]), float(baseline_key[1])):
            baseline_row = rec
        if is_eligible:
            eligible.append(rec)

    if baseline_row is None:
        raise ValueError(f"Baseline gain {baseline_key} must be included in grid_results")

    if eligible:
        eligible.sort(
            key=lambda r: (
                -float(r["r1"]["pixel_residual_pearson_r"]),
                float(r["gain_g"]) + float(r["gain_s"]),
                float(r["gain_g"]),
            )
        )
        chosen = eligible[0]
        fallback = False
    else:
        if not baseline_row["finite"]:
            raise RuntimeError("Baseline (1, 1) produced nonfinite decoded outputs!")
        chosen = baseline_row
        fallback = True

    return {
        "selected_gain_g": float(chosen["gain_g"]),
        "selected_gain_s": float(chosen["gain_s"]),
        "selected_pixel_residual_pearson_r": float(chosen["r1"]["pixel_residual_pearson_r"]),
        "baseline_pixel_residual_pearson_r": float(baseline_row["r1"]["pixel_residual_pearson_r"]),
        "delta_over_baseline_residual_r": float(
            chosen["r1"]["pixel_residual_pearson_r"] - baseline_row["r1"]["pixel_residual_pearson_r"]
        ),
        "n_grid_points": len(annotated),
        "n_finite": sum(1 for r in annotated if r["finite"]),
        "n_eligible": len(eligible),
        "fallback_to_baseline": fallback,
        "selected_row": chosen,
        "baseline_row": baseline_row,
        "grid_annotated": annotated,
    }


def evaluate_stage6_3_verification_gate(
    *,
    ci_vs_r1_raw: Mapping[str, Mapping[str, Any]],
    ci_vs_mean: Mapping[str, Mapping[str, Any]],
    ci_vs_shuffled_amp: Mapping[str, Mapping[str, Any]],
    ci_vs_random_amp: Mapping[str, Mapping[str, Any]],
    ci_vs_wrong_pos_amp: Mapping[str, Mapping[str, Any]],
    convnext_2way_ci_vs_chance: Mapping[str, Any],
    candidate_name: str = "r1_amp",
    decoded_residual_metric: str = "pixel_residual_pearson_r",
) -> dict[str, Any]:
    """Strict Stage 6.3 verification gate (Section 4).

    Requires paired 95% CIs strictly excluding zero for:
      1. `r1_amp` improves over unmodified `r1_raw` in decoded spatial residual correlation.
      2. `r1_amp` improves over all matched controls (`train_mean`, `shuffled_amp`, `random_amp`,
         `wrong_position_amp`) in decoded spatial residual correlation.
      3. Independent ConvNeXt semantic correspondence is above chance (`convnext_2way > 0.50`
         AND `convnext_cos > shuffled_amp`).
    """
    checks = {
        "beats_r1_raw_decoded_residual_corr": bool(
            float(ci_vs_r1_raw[decoded_residual_metric]["ci_low"]) > 0.0
        ),
        "beats_train_mean_decoded_residual_corr": bool(
            float(ci_vs_mean[decoded_residual_metric]["ci_low"]) > 0.0
        ),
        "beats_shuffled_amp_decoded_residual_corr": bool(
            float(ci_vs_shuffled_amp[decoded_residual_metric]["ci_low"]) > 0.0
        ),
        "beats_random_amp_decoded_residual_corr": bool(
            float(ci_vs_random_amp[decoded_residual_metric]["ci_low"]) > 0.0
        ),
        "beats_wrong_pos_amp_decoded_residual_corr": bool(
            float(ci_vs_wrong_pos_amp[decoded_residual_metric]["ci_low"]) > 0.0
        ),
        "convnext_2way_above_chance": bool(float(convnext_2way_ci_vs_chance["ci_low"]) > 0.0),
        "convnext_cos_beats_shuffled_amp": bool(
            float(ci_vs_shuffled_amp["convnext_cos"]["ci_low"]) > 0.0
        ),
    }
    passed = all(checks.values())
    failed = [k for k, v in checks.items() if not v]
    return {
        "candidate": str(candidate_name),
        "decoded_residual_metric": str(decoded_residual_metric),
        "checks": checks,
        "passed": bool(passed),
        "failed_checks": failed,
        "verdict": (
            f"AMPLITUDE RECOVERY VERIFIED ({candidate_name})"
            if passed
            else f"AMPLITUDE RECOVERY FAILED ({candidate_name}) — do not start training automatically"
        ),
    }


def stage6_4_selection_score(
    *,
    convnext_2way_first: float,
    edge_4x4_res_first: float,
    convnext_2way_avg: float,
    edge_4x4_res_avg: float,
) -> dict[str, float]:
    """Stage 6.4 epoch selection score averaged across first-trial and averaged regimes."""
    s_first = float(convnext_2way_first) + 0.25 * float(edge_4x4_res_first)
    s_avg = float(convnext_2way_avg) + 0.25 * float(edge_4x4_res_avg)
    return {
        "score_first_trial": s_first,
        "score_averaged": s_avg,
        "selection_score": 0.5 * (s_first + s_avg),
    }


def evaluate_stage6_4_promotion_gate(
    *,
    ci_vs_r1_raw: Mapping[str, Mapping[str, Any]],
    ci_vs_mean: Mapping[str, Mapping[str, Any]],
    ci_vs_shuffled: Mapping[str, Mapping[str, Any]],
    ci_vs_random: Mapping[str, Mapping[str, Any]],
    ci_vs_wrong_pos: Mapping[str, Mapping[str, Any]],
    convnext_2way_ci_vs_chance: Mapping[str, Any],
    candidate_name: str = "r2_norm",
    decoded_residual_metric: str = "pixel_residual_pearson_r",
) -> dict[str, Any]:
    """Strict Stage 6.4 promotion gate (per regime; overall promotion requires BOTH regimes).

    Requires paired 95% CIs strictly excluding zero for:
      1. Decoded ConvNeXt 2-way significantly exceeds chance (0.50).
      2. Decoded ConvNeXt 2-way and ConvNeXt cosine significantly beat identically normalized
         shuffled, random, and wrong-position controls.
      3. Decoded spatial residual correlation significantly improves over Stage 6.2 R1,
         train_mean, and all identically normalized controls.
    """
    checks = {
        "convnext_2way_above_chance": bool(float(convnext_2way_ci_vs_chance["ci_low"]) > 0.0),
        "convnext_2way_beats_shuffled": bool(float(ci_vs_shuffled["convnext_2way"]["ci_low"]) > 0.0),
        "convnext_2way_beats_random": bool(float(ci_vs_random["convnext_2way"]["ci_low"]) > 0.0),
        "convnext_2way_beats_wrong_pos": bool(float(ci_vs_wrong_pos["convnext_2way"]["ci_low"]) > 0.0),
        "convnext_cos_beats_shuffled": bool(float(ci_vs_shuffled["convnext_cos"]["ci_low"]) > 0.0),
        "convnext_cos_beats_random": bool(float(ci_vs_random["convnext_cos"]["ci_low"]) > 0.0),
        "convnext_cos_beats_wrong_pos": bool(float(ci_vs_wrong_pos["convnext_cos"]["ci_low"]) > 0.0),
        "spatial_res_beats_r1_raw": bool(float(ci_vs_r1_raw[decoded_residual_metric]["ci_low"]) > 0.0),
        "spatial_res_beats_train_mean": bool(float(ci_vs_mean[decoded_residual_metric]["ci_low"]) > 0.0),
        "spatial_res_beats_shuffled": bool(float(ci_vs_shuffled[decoded_residual_metric]["ci_low"]) > 0.0),
        "spatial_res_beats_random": bool(float(ci_vs_random[decoded_residual_metric]["ci_low"]) > 0.0),
        "spatial_res_beats_wrong_pos": bool(float(ci_vs_wrong_pos[decoded_residual_metric]["ci_low"]) > 0.0),
    }
    passed = all(checks.values())
    failed = [k for k, v in checks.items() if not v]
    return {
        "candidate": str(candidate_name),
        "decoded_residual_metric": str(decoded_residual_metric),
        "checks": checks,
        "passed": bool(passed),
        "failed_checks": failed,
        "verdict": (
            f"PROMOTE ({candidate_name})"
            if passed
            else f"DO NOT PROMOTE ({candidate_name})"
        ),
    }


# ---------------------------------------------------------------------------
# 11. Stage 6.5 — Capacity Verification, Channel PCA, Rotating Schedule & Grad Guard
# ---------------------------------------------------------------------------


@torch.no_grad()
def inspect_readout_capacity(model: nn.Module) -> tuple[torch.Tensor, dict[str, Any]]:
    """Inspect readout parameter count, numerical rank, and SVD spectrum of `out_proj.weight`.

    Returns `(q_learned, report)` where `q_learned` has shape `[out_dim, numerical_rank]`
    (FP32 orthonormal columns spanning the column space of `out_proj.weight`).
    """
    if not hasattr(model, "out_proj") or not isinstance(model.out_proj, nn.Linear):
        raise ValueError("Expected readout module with nn.Linear `out_proj`")

    total_params = sum(int(p.numel()) for p in model.parameters())
    trainable_params = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    total_buffers = sum(int(b.numel()) for b in model.buffers())
    module_breakdown: dict[str, int] = {}
    for name, p in model.named_parameters():
        top = name.split(".", 1)[0]
        module_breakdown[top] = module_breakdown.get(top, 0) + int(p.numel())

    w_orig = model.out_proj.weight.detach().cpu()
    w_f64 = w_orig.to(torch.float64)  # [out_dim, d_model]
    b_f64 = (
        model.out_proj.bias.detach().cpu().to(torch.float64)
        if model.out_proj.bias is not None
        else torch.zeros(w_f64.shape[0], dtype=torch.float64)
    )
    u, s, _ = torch.linalg.svd(w_f64, full_matrices=False)
    # Use native weight dtype epsilon for numerical rank so FP32 rounding noise (~1e-7)
    # is not falsely counted as signal when computing SVD in FP64.
    native_eps = float(torch.finfo(w_orig.dtype).eps) if w_orig.is_floating_point() else float(torch.finfo(torch.float32).eps)
    rank_tol = float(max(w_f64.shape)) * float(s[0].item()) * native_eps if len(s) > 0 else 0.0
    num_rank = int((s > rank_tol).sum().item())
    q_learned = u[:, : max(num_rank, 1)].to(torch.float32).contiguous()

    s_np = s.numpy()
    energy = s_np ** 2
    tot_energy = float(energy.sum())
    if tot_energy > 0.0:
        p = energy / tot_energy
        nz = p[p > 1e-18]
        eff_rank_entropy = float(np.exp(-np.sum(nz * np.log(nz))))
        part_ratio = float((tot_energy ** 2) / max(float((energy ** 2).sum()), 1e-30))
        cum_energy = np.cumsum(energy) / tot_energy
    else:
        eff_rank_entropy = 0.0
        part_ratio = 0.0
        cum_energy = np.zeros_like(s_np)

    def _dims_for(frac: float) -> int:
        idx = int(np.searchsorted(cum_energy, frac))
        return min(idx + 1, len(s_np))

    s_min_nz = float(s_np[num_rank - 1]) if num_rank > 0 else 0.0
    cond_num = float(s_np[0] / s_min_nz) if s_min_nz > 1e-18 else float("inf")

    report = {
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "total_buffer_elements": total_buffers,
        "parameter_breakdown_by_module": module_breakdown,
        "out_proj_weight_shape": [int(v) for v in w_f64.shape],
        "out_proj_bias_l2_norm": float(torch.linalg.norm(b_f64).item()),
        "out_proj_max_possible_rank": int(min(w_f64.shape)),
        "out_proj_numerical_rank": num_rank,
        "out_proj_effective_rank_entropy": eff_rank_entropy,
        "out_proj_participation_ratio": part_ratio,
        "out_proj_condition_number": cond_num,
        "out_proj_s_max": float(s_np[0]) if len(s_np) else 0.0,
        "out_proj_s_median": float(np.median(s_np)) if len(s_np) else 0.0,
        "out_proj_s_min": float(s_np[-1]) if len(s_np) else 0.0,
        "out_proj_energy_dims": {
            "50pct": _dims_for(0.50),
            "80pct": _dims_for(0.80),
            "90pct": _dims_for(0.90),
            "95pct": _dims_for(0.95),
            "99pct": _dims_for(0.99),
        },
        "out_proj_singular_values": [float(v) for v in s_np.tolist()],
    }
    return q_learned, report


@torch.no_grad()
def fit_channel_pca_streaming(
    unique_targets: torch.Tensor,
    y_mean: torch.Tensor,
    *,
    batch_size: int = 64,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Fit exact FP64 channel-wise PCA exclusively on unique `train_fit` residual patches.

    For each unique target `y` of shape `[C, H, W]`, centers with `y_mean`, decomposes
    `g, s = decompose(y - y_mean)`, and accumulates exact channel covariance over all
    `U * H * W` residual patch vectors `s[:, h, w] ∈ R^C`.
    """
    n_img = int(len(unique_targets))
    if n_img < 2 or batch_size < 1:
        raise ValueError("need at least 2 unique_targets and positive batch_size")
    ym = y_mean.detach().to(device=device, dtype=torch.float32)
    if unique_targets.shape[1:] != ym.shape[1:]:
        raise ValueError(
            f"unique_targets {tuple(unique_targets.shape)} and y_mean {tuple(ym.shape)} mismatch"
        )
    c, h, w = int(ym.shape[1]), int(ym.shape[2]), int(ym.shape[3])
    dev = torch.device(device)

    sum_x = torch.zeros(c, dtype=torch.float64, device=dev)
    sum_xxt = torch.zeros((c, c), dtype=torch.float64, device=dev)
    n_patches = 0

    for start in range(0, n_img, int(batch_size)):
        stop = min(start + int(batch_size), n_img)
        chunk = unique_targets[start:stop].to(device=dev, dtype=torch.float32) - ym
        _, s = decompose(chunk)  # [B, C, H, W], zero spatial mean per image
        if not torch.isfinite(s).all():
            raise ValueError("Nonfinite residual patch during channel PCA fit")
        # Reshape to [B*H*W, C] in FP64 for exact Gram accumulation
        x = s.permute(0, 2, 3, 1).reshape(-1, c).to(torch.float64)
        sum_x += x.sum(dim=0)
        sum_xxt += x.T @ x
        n_patches += int(x.shape[0])

    mu = sum_x / float(n_patches)
    cov = (sum_xxt - float(n_patches) * torch.outer(mu, mu)) / float(max(n_patches - 1, 1))
    cov = 0.5 * (cov + cov.T)

    evals, evecs = torch.linalg.eigh(cov.cpu())
    # Reverse to descending eigenvalue order
    evals = torch.flip(evals, dims=[0]).clamp_min(0.0)
    evecs = torch.flip(evecs, dims=[1])

    tot_var = float(evals.sum().item())
    if not (tot_var > 0.0 and math.isfinite(tot_var)):
        raise ValueError(f"Degenerate channel PCA total variance: {tot_var}")
    cum_var = torch.cumsum(evals, dim=0) / tot_var

    return {
        "n_images": n_img,
        "n_patches": n_patches,
        "n_channels": c,
        "mean": mu.cpu().to(torch.float32),
        "mean_l2_norm": float(torch.linalg.norm(mu.cpu()).item()),
        "components": evecs.to(torch.float32).contiguous(),  # [C, C], orthonormal columns
        "eigenvalues": evals.to(torch.float64),
        "cumulative_variance_ratio": cum_var.to(torch.float64),
        "total_variance": tot_var,
    }


@torch.no_grad()
def project_native_latents_onto_basis(
    targets: torch.Tensor,
    y_mean: torch.Tensor,
    basis: torch.Tensor,
    *,
    mode: str,
    patch_mean: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Project centered native RAE latents onto an orthonormal channel basis `[C, k]`.

    Modes:
      - `"spatial_only"`: retains exact true global component `g` and projects only spatial
        residual patches `s`: `z = y_mean + g + P(s)`.
      - `"complete"`: projects full centered latent `delta = y - y_mean = g + s` onto
        the same channel basis: `z = y_mean + P(g + s)`.
    """
    if mode not in ("spatial_only", "complete"):
        raise ValueError(f"Unsupported projection mode: {mode!r}")
    if basis.ndim != 2 or basis.shape[0] != int(y_mean.shape[1]):
        raise ValueError(f"basis shape {tuple(basis.shape)} incompatible with y_mean {tuple(y_mean.shape)}")

    t = targets.detach().float().cpu()
    ym = y_mean.detach().float().cpu()
    q = basis.detach().float().cpu()
    # Verify orthonormality of basis columns
    gram_err = float((q.T @ q - torch.eye(q.shape[1], dtype=torch.float32)).abs().max().item())
    if gram_err > 1e-3:
        raise ValueError(f"Projection basis columns are not orthonormal (max gram err={gram_err:.3e})")

    delta = t - ym
    g_true, s_true = decompose(delta)
    pm = (
        patch_mean.detach().float().cpu().view(1, -1, 1, 1)
        if patch_mean is not None
        else None
    )

    def _proj(x: torch.Tensor) -> torch.Tensor:
        if pm is not None:
            xc = x - pm
            coeffs = torch.einsum("bchw,ck->bkhw", xc, q)
            return torch.einsum("bkhw,ck->bchw", coeffs, q) + pm
        coeffs = torch.einsum("bchw,ck->bkhw", x, q)
        return torch.einsum("bkhw,ck->bchw", coeffs, q)

    if mode == "spatial_only":
        s_proj = _proj(s_true)
        # Re-enforce exact zero spatial mean (numerical precision)
        _, s_proj = decompose(s_proj)
        g_proj = g_true
        delta_proj = g_proj + s_proj
    else:
        delta_proj = _proj(delta)
        g_proj, s_proj = decompose(delta_proj)

    z_proj = ym + delta_proj

    def _ret_var(x_orig: torch.Tensor, x_hat: torch.Tensor) -> float:
        denom = float(x_orig.square().sum().item())
        if denom <= 1e-18:
            return 1.0
        err = float((x_orig - x_hat).square().sum().item())
        return float(1.0 - err / denom)

    stats = {
        "basis_dim": int(q.shape[1]),
        "basis_max_gram_err": gram_err,
        "retained_global_variance": _ret_var(g_true, g_proj),
        "retained_spatial_variance": _ret_var(s_true, s_proj),
        "retained_complete_variance": _ret_var(delta, delta_proj),
    }
    return z_proj, stats


def evaluate_stage6_5_capacity_decision(
    *,
    oracle_pixel_r: float,
    learned_pixel_r: float,
    pca_pixel_r_by_dim: Mapping[int, float],
    threshold_ratio: float = 0.80,
) -> dict[str, Any]:
    """Evaluate the Stage 6.5 Section 1 architectural capacity decision rule."""
    if not (oracle_pixel_r > 0.0 and math.isfinite(oracle_pixel_r)):
        raise ValueError(f"Invalid oracle_pixel_r: {oracle_pixel_r}")
    if 256 not in pca_pixel_r_by_dim:
        raise ValueError("pca_pixel_r_by_dim must include dimension 256")

    learned_ratio = float(learned_pixel_r) / float(oracle_pixel_r)
    pca_ratios = {int(k): float(v) / float(oracle_pixel_r) for k, v in sorted(pca_pixel_r_by_dim.items())}
    pca256_ratio = pca_ratios[256]

    learned_passes = bool(learned_ratio >= float(threshold_ratio))
    pca256_passes = bool(pca256_ratio >= float(threshold_ratio))

    min_sufficient_pca_dim: int | None = None
    for k, ratio in sorted(pca_ratios.items()):
        if ratio >= float(threshold_ratio):
            min_sufficient_pca_dim = int(k)
            break

    if learned_passes and pca256_passes:
        proceed = True
        status = "PROCEED_UNCHANGED"
        learned_basis_deficiency = False
    elif pca256_passes and not learned_passes:
        proceed = True
        status = "PROCEED_UNCHANGED_WITH_LEARNED_BASIS_DEFICIENCY"
        learned_basis_deficiency = True
    elif learned_passes and not pca256_passes:
        proceed = True
        status = "PROCEED_UNCHANGED"
        learned_basis_deficiency = False
    else:
        proceed = False
        status = "STOP_INSUFFICIENT_CAPACITY"
        learned_basis_deficiency = True

    return {
        "threshold_ratio": float(threshold_ratio),
        "oracle_pixel_r": float(oracle_pixel_r),
        "learned_pixel_r": float(learned_pixel_r),
        "learned_ratio_vs_oracle": learned_ratio,
        "learned_passes": learned_passes,
        "pca_ratio_vs_oracle": {str(k): v for k, v in pca_ratios.items()},
        "pca256_ratio_vs_oracle": pca256_ratio,
        "pca256_passes": pca256_passes,
        "min_sufficient_pca_dim": min_sufficient_pca_dim,
        "learned_basis_deficiency": learned_basis_deficiency,
        "proceed_to_r3_training": proceed,
        "decision_status": status,
    }


def build_rotating_epoch_trial_schedule(
    unique_image_ids: Sequence[str],
    img_to_trials: Mapping[str, Sequence[int]],
    *,
    epoch: int,
    base_seed: int,
) -> tuple[list[int], list[str]]:
    """Build deterministic 1-EEG-rep-per-unique-image schedule rotating repetitions by epoch.

    For each unique image `iid`, selects `img_to_trials[iid][(epoch - 1) % len(trials)]`
    and deterministically shuffles image order using `(epoch, base_seed)`. Guarantees
    100% unique image IDs across the entire epoch.
    """
    if int(epoch) < 1:
        raise ValueError(f"epoch must be >= 1, got {epoch}")
    u_ids = [str(i) for i in unique_image_ids]
    if len(u_ids) == 0 or len(set(u_ids)) != len(u_ids):
        raise ValueError("unique_image_ids must be nonempty and strictly unique")

    picked_trials: list[int] = []
    for iid in u_ids:
        cand = img_to_trials.get(iid)
        if not cand:
            raise KeyError(f"No EEG trials found for image_id {iid!r}")
        picked_trials.append(int(cand[(int(epoch) - 1) % len(cand)]))

    rng = np.random.default_rng(deterministic_seed("stage6_5_epoch_order", int(epoch), base_seed=int(base_seed)))
    perm = rng.permutation(len(u_ids)).tolist()
    ordered_trials = [picked_trials[i] for i in perm]
    ordered_ids = [u_ids[i] for i in perm]
    if len(set(ordered_ids)) != len(ordered_ids):
        raise RuntimeError("Duplicate stimulus emitted in rotating epoch schedule")
    return ordered_trials, ordered_ids


def assert_finite_gradients(module: nn.Module) -> float:
    """Verify every non-None parameter gradient is finite and return pre-clip L2 grad norm."""
    sq_sum = 0.0
    for name, p in module.named_parameters():
        if p.grad is None:
            continue
        if not torch.isfinite(p.grad).all():
            raise RuntimeError(f"Nonfinite gradient detected in parameter {name!r}")
        gn = float(p.grad.detach().float().norm(2).item())
        sq_sum += gn * gn
    return math.sqrt(sq_sum)


# ---------------------------------------------------------------------------
# 12. Stage 6.6 — PCA-Constrained Output Basis, Selection & Reconstruction LoRA
# ---------------------------------------------------------------------------


def stage6_6_selection_score(
    *,
    convnext_2way_first: float,
    pixel_residual_r_first: float,
    convnext_2way_avg: float,
    pixel_residual_r_avg: float,
) -> dict[str, float]:
    """Stage 6.6 selection score: mean(ConvNeXt_2way + pixel_residual_pearson_r) across regimes.

    Removes `edge_4x4_residual_cos` from selection (retained purely as diagnostic).
    """
    s_first = float(convnext_2way_first) + float(pixel_residual_r_first)
    s_avg = float(convnext_2way_avg) + float(pixel_residual_r_avg)
    return {
        "score_first_trial": s_first,
        "score_averaged": s_avg,
        "selection_score": 0.5 * (s_first + s_avg),
    }


def named_parameters_sha256(
    module: nn.Module,
    predicate: Callable[[str, nn.Parameter], bool] | None = None,
) -> tuple[str, int, int]:
    """Deterministic SHA-256 over selected named parameters `(sha256, n_tensors, n_elements)`."""
    h = hashlib.sha256()
    n_tensors = 0
    n_elements = 0
    for name, p in sorted(module.named_parameters(), key=lambda kv: kv[0]):
        if predicate is not None and not predicate(name, p):
            continue
        t = p.detach().cpu().contiguous()
        h.update(name.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        if t.numel() > 0:
            h.update(memoryview(t.reshape(-1).view(torch.uint8).numpy()))
        n_tensors += 1
        n_elements += int(t.numel())
    return h.hexdigest(), n_tensors, n_elements


@torch.no_grad()
def verify_pca_basis_readout_equivalence(
    src_model: ReconstructionFirstReadout,
    pca_model: PCABasisReconstructionReadout,
    probe_tokens: torch.Tensor,
    *,
    max_gram_tol: float = 1e-4,
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Verify PCA basis orthogonality, non-trainability, and exact projection equivalence.

    Confirms `pca_model.predict_delta(x) == Q @ Q^T @ src_model.predict_delta(x)` on `probe_tokens`.
    """
    if not isinstance(pca_model.out_proj, PCABasisOutProj):
        raise ValueError("Expected pca_model.out_proj to be PCABasisOutProj")
    q = pca_model.out_proj.pca_basis
    if q.requires_grad:
        raise RuntimeError("PCA basis buffer must be non-trainable (requires_grad=False)")
    if not torch.isfinite(q).all():
        raise RuntimeError("Nonfinite entries in pca_basis buffer")
    k = int(q.shape[1])
    gram = q.detach().double().T @ q.detach().double()
    eye = torch.eye(k, dtype=torch.float64, device=gram.device)
    max_gram_err = float((gram - eye).abs().max().item())
    if max_gram_err > float(max_gram_tol):
        raise RuntimeError(f"PCA basis orthogonality failed: max|Q^T Q - I| = {max_gram_err:.3e}")

    src_was = src_model.training
    pca_was = pca_model.training
    src_model.eval()
    pca_model.eval()
    dev = pca_model.y_mean.device
    xb = probe_tokens.to(device=dev, dtype=torch.float32)

    d_src = src_model.predict_delta(xb).float()
    d_pca = pca_model.predict_delta(xb).float()
    q_dev = q.to(device=dev, dtype=torch.float32)
    d_ref = torch.einsum("bkhw,ck->bchw", torch.einsum("bchw,ck->bkhw", d_src, q_dev), q_dev)

    diff = (d_pca - d_ref).abs()
    max_abs_err = float(diff.max().item())
    mean_abs_err = float(diff.mean().item())
    rel_err = float(
        torch.linalg.norm(d_pca - d_ref).item() / max(float(torch.linalg.norm(d_ref).item()), 1e-12)
    )

    # Also verify orthogonal residual of pca_model output is zero: ||(I - Q Q^T) d_pca|| == 0
    d_pca_reproj = torch.einsum("bkhw,ck->bchw", torch.einsum("bchw,ck->bkhw", d_pca, q_dev), q_dev)
    subspace_leak = float((d_pca - d_pca_reproj).abs().max().item())

    src_model.train(src_was)
    pca_model.train(pca_was)

    if max_abs_err > float(atol):
        raise RuntimeError(
            f"PCA projection equivalence check FAILED: max_abs_err={max_abs_err:.3e} > atol={atol:.3e}"
        )
    if subspace_leak > float(atol):
        raise RuntimeError(
            f"PCA output leaked outside col(Q): max_subspace_leak={subspace_leak:.3e} > atol={atol:.3e}"
        )

    return {
        "basis_shape": [int(v) for v in q.shape],
        "pca_basis_sha256": tensor_sha256(q),
        "max_gram_err": max_gram_err,
        "probe_n": int(len(probe_tokens)),
        "projection_max_abs_err": max_abs_err,
        "projection_mean_abs_err": mean_abs_err,
        "projection_rel_l2_err": rel_err,
        "subspace_max_leak": subspace_leak,
        "trainable_params": sum(int(p.numel()) for p in pca_model.parameters()),
        "coeff_proj_params": sum(int(p.numel()) for p in pca_model.out_proj.coeff_proj.parameters()),
        "passed": True,
    }


def save_pca_readout_checkpoint(
    path: Path,
    model: PCABasisReconstructionReadout,
    *,
    model_kwargs: Mapping[str, Any],
    metadata: Mapping[str, Any] | None = None,
) -> str:
    """Save `PCABasisReconstructionReadout` including fixed `out_proj.pca_basis` buffer."""
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    if "out_proj.pca_basis" not in state:
        raise RuntimeError("Missing out_proj.pca_basis buffer when saving PCA readout checkpoint")
    meta: dict[str, str] = {
        "model": "PCABasisReconstructionReadout",
        "release": RELEASES["large"][1],
        "model_kwargs": json.dumps(dict(model_kwargs), sort_keys=True),
        "pca_basis_dim": str(int(model.pca_basis_dim)),
        "pca_basis_sha256": tensor_sha256(model.out_proj.pca_basis),
        "has_ref_rms": "true",
        "ref_g": f"{float(model.ref_g.item()):.8f}",
        "ref_s": f"{float(model.ref_s.item()):.8f}",
    }
    if metadata:
        for k, v in metadata.items():
            meta[str(k)] = v if isinstance(v, str) else json.dumps(v, sort_keys=True)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(p) as tmp:
        save_safetensors_pt(state, str(tmp), metadata=meta)
    return sha256_file(p)


def load_pca_readout_checkpoint(
    path: Path,
    *,
    device: torch.device | str = "cpu",
    max_gram_tol: float = 1e-4,
) -> tuple[PCABasisReconstructionReadout, dict[str, str]]:
    """Strictly reload `PCABasisReconstructionReadout` and verify `pca_basis` buffer & orthogonality."""
    p = Path(path)
    with safe_open(str(p), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        if meta.get("model") != "PCABasisReconstructionReadout":
            raise ValueError(f"Expected PCABasisReconstructionReadout checkpoint, got {meta.get('model')!r}")
        release = meta.get("release")
        if release is not None and release != RELEASES["large"][1]:
            raise ValueError(f"Unexpected visual release in PCA checkpoint: {release}")
        kwargs = json.loads(meta["model_kwargs"])
        basis_dim = int(meta["pca_basis_dim"])
    model = PCABasisReconstructionReadout(pca_basis_dim=basis_dim, **kwargs)
    state = load_safetensors_pt(str(p), device="cpu")
    model.load_state_dict(state, strict=True)
    actual_q_sha = tensor_sha256(model.out_proj.pca_basis)
    if meta.get("pca_basis_sha256") and actual_q_sha != meta["pca_basis_sha256"]:
        raise ValueError(
            f"PCA basis buffer SHA-256 mismatch in {p}: expected {meta['pca_basis_sha256']}, got {actual_q_sha}"
        )
    q = model.out_proj.pca_basis.double()
    max_gram_err = float((q.T @ q - torch.eye(basis_dim, dtype=torch.float64)).abs().max().item())
    if max_gram_err > float(max_gram_tol):
        raise ValueError(f"Reloaded PCA basis is not orthonormal: max_gram_err={max_gram_err:.3e}")
    return model.to(device).eval(), meta


def set_ubm_lora_trainable(ubm_model: nn.Module, trainable: bool) -> dict[str, int]:
    """Toggle ONLY UBM PEFT `lora_` parameters; keep semantic readout & non-LoRA backbone frozen."""
    if hasattr(ubm_model, "readout"):
        for p in ubm_model.readout.parameters():
            p.requires_grad = False
        ubm_model.readout.eval()

    lora_tensors = 0
    lora_params = 0
    non_lora_params = 0
    for name, p in ubm_model.backbone.named_parameters():
        if "lora_" in name:
            p.requires_grad = bool(trainable)
            lora_tensors += 1
            lora_params += int(p.numel())
        else:
            p.requires_grad = False
            non_lora_params += int(p.numel())

    if lora_tensors == 0:
        raise RuntimeError("No PEFT LoRA parameters ('lora_') found in UBM backbone!")

    ubm_model.phase = "adapt" if trainable else "probe"
    if trainable:
        ubm_model.backbone.train()
    else:
        ubm_model.backbone.eval()

    return {
        "lora_tensors": lora_tensors,
        "lora_params": lora_params,
        "non_lora_backbone_params": non_lora_params,
        "lora_trainable": lora_params if trainable else 0,
    }


def verify_ubm_lora_freeze_contract(
    ubm_model: nn.Module,
    *,
    expect_lora_trainable: bool,
    expected_non_lora_sha256: str | None = None,
    expected_semantic_readout_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify non-LoRA backbone and original semantic readout are strictly frozen and unchanged."""
    if hasattr(ubm_model, "readout"):
        bad_ro = [n for n, p in ubm_model.readout.named_parameters() if p.requires_grad]
        if bad_ro:
            raise RuntimeError(f"Original semantic readout must stay frozen, trainable={bad_ro[:5]}")
        ro_sha, ro_t, ro_n = named_parameters_sha256(ubm_model.readout)
        if expected_semantic_readout_sha256 is not None and ro_sha != expected_semantic_readout_sha256:
            raise RuntimeError("Original semantic readout weights mutated!")
    else:
        ro_sha, ro_t, ro_n = "", 0, 0

    bad_non_lora = [
        n for n, p in ubm_model.backbone.named_parameters() if ("lora_" not in n) and p.requires_grad
    ]
    if bad_non_lora:
        raise RuntimeError(f"Non-LoRA UBM backbone params trainable: {bad_non_lora[:5]}")

    lora_trainable_names = [
        n for n, p in ubm_model.backbone.named_parameters() if ("lora_" in n) and p.requires_grad
    ]
    lora_all_names = [n for n, _ in ubm_model.backbone.named_parameters() if "lora_" in n]
    if expect_lora_trainable and len(lora_trainable_names) != len(lora_all_names):
        raise RuntimeError(
            f"Expected all {len(lora_all_names)} LoRA tensors trainable, got {len(lora_trainable_names)}"
        )
    if (not expect_lora_trainable) and len(lora_trainable_names) != 0:
        raise RuntimeError(
            f"Expected all LoRA tensors frozen, got {len(lora_trainable_names)} trainable"
        )

    non_lora_sha, non_lora_t, non_lora_n = named_parameters_sha256(
        ubm_model.backbone, lambda n, _: "lora_" not in n
    )
    lora_sha, lora_t, lora_n = named_parameters_sha256(
        ubm_model.backbone, lambda n, _: "lora_" in n
    )
    if expected_non_lora_sha256 is not None and non_lora_sha != expected_non_lora_sha256:
        raise RuntimeError("Frozen non-LoRA UBM backbone weights mutated!")

    return {
        "lora_trainable": bool(expect_lora_trainable),
        "lora_tensors": lora_t,
        "lora_params": lora_n,
        "lora_sha256": lora_sha,
        "non_lora_backbone_tensors": non_lora_t,
        "non_lora_backbone_params": non_lora_n,
        "non_lora_backbone_sha256": non_lora_sha,
        "semantic_readout_tensors": ro_t,
        "semantic_readout_params": ro_n,
        "semantic_readout_sha256": ro_sha,
    }


def load_a0_ubm_for_reconstruction_lora(
    a0_artifact_dir: Path,
    *,
    expected_a0_sha256: str | None = STAGE6_2_EXPECTED_A0_CKPT_SHA256,
    lora_adapter_dir: Path | None = None,
    device: torch.device | str = "cpu",
) -> tuple[Any, dict[str, Any]]:
    """Load `UBMDownstreamModel` with A0 rank-8 Q/K/V/O LoRA adapter for reconstruction training.

    Freezes the original semantic readout and all non-LoRA backbone parameters.
    Starts in frozen-UBM mode (`set_ubm_lora_trainable(model, False)`).
    """
    from peft import PeftModel
    from universal_brain import load_encoder

    from mindseye.stage5_ubm import AttentiveReadout, PRESETS, UBMDownstreamModel
    from mindseye.stage6_protocol import compute_backbone_checkpoint_identity

    root = Path(a0_artifact_dir)
    ckpt_id = compute_backbone_checkpoint_identity(root)
    if expected_a0_sha256 and ckpt_id != expected_a0_sha256:
        raise RuntimeError(
            f"Stage 6.1 Run A0 checkpoint identity mismatch: expected {expected_a0_sha256}, "
            f"got {ckpt_id} at {root}"
        )

    meta = json.loads((root / "metadata.json").read_text())
    preset = str(meta["preset"])
    if not PRESETS[preset]["use_lora"]:
        raise ValueError(f"Expected LoRA preset in {root}, got {preset!r}")
    rev = str(meta.get("ubm_revision", "v0.1"))
    size = str(meta.get("ubm_size", "base"))
    out_dim = int(meta.get("out_dim", 1024))

    adapter_src = Path(lora_adapter_dir) if lora_adapter_dir is not None else (root / "lora_adapter")
    if not (adapter_src / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Missing PEFT LoRA adapter_config.json in {adapter_src}")
    adapter_cfg = json.loads((adapter_src / "adapter_config.json").read_text())

    backbone = load_encoder(size, device="eeg", revision=rev, progress=False)
    peft_bb = PeftModel.from_pretrained(backbone, str(adapter_src), is_trainable=True)

    model = UBMDownstreamModel.__new__(UBMDownstreamModel)
    nn.Module.__init__(model)
    model.preset = preset
    model.cfg = dict(PRESETS[preset])
    model.readout = AttentiveReadout(emb_dim=768, out_dim=out_dim, num_heads=8)
    model.backbone = peft_bb
    model._adapt_params = [p for n, p in peft_bb.named_parameters() if "lora_" in n]
    model.phase = "probe"

    readout_sd = load_safetensors_pt(str(root / "readout.safetensors"), device="cpu")
    model.readout.load_state_dict(readout_sd, strict=True)
    model.to(device)
    set_ubm_lora_trainable(model, False)

    contract = verify_ubm_lora_freeze_contract(model, expect_lora_trainable=False)
    info = {
        "a0_checkpoint_identity_sha256": ckpt_id,
        "adapter_source": str(adapter_src),
        "preset": preset,
        "ubm_size": size,
        "ubm_revision": rev,
        "lora_r": int(adapter_cfg.get("r", 8)),
        "lora_alpha": int(adapter_cfg.get("lora_alpha", 16)),
        "lora_dropout": float(adapter_cfg.get("lora_dropout", 0.1)),
        "target_modules": sorted(list(adapter_cfg.get("target_modules", []))),
        **contract,
    }
    return model, info


def save_reconstruction_lora_adapter(out_dir: Path, ubm_model: nn.Module) -> dict[str, str]:
    """Save PEFT reconstruction LoRA adapter weights and return SHA-256 receipts."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ubm_model.backbone.save_pretrained(str(out))
    cfg_path = out / "adapter_config.json"
    weights_path = out / "adapter_model.safetensors"
    if not cfg_path.is_file() or not weights_path.is_file():
        raise RuntimeError(f"Expected PEFT adapter_config.json and adapter_model.safetensors in {out}")
    return {
        "adapter_dir": str(out),
        "adapter_config_sha256": sha256_file(cfg_path),
        "adapter_model_sha256": sha256_file(weights_path),
    }


@torch.no_grad()
def extract_ubm_tokens_live(
    ubm_model: Any,
    x_eeg: torch.Tensor,
    pos_single: torch.Tensor,
    *,
    n_channels: int,
    n_times: int,
    token_order: str,
    batch_size: int = 64,
    device: torch.device | str = "cpu",
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Extract `[N, C, T, D]` UBM tokens from raw EEG via `ubm_model.forward_tokens()` in eval mode."""
    was_train = ubm_model.backbone.training
    ubm_model.backbone.eval()
    n = int(len(x_eeg))
    pos_dev = pos_single.to(device=device, dtype=torch.float32).unsqueeze(0)
    parts: list[torch.Tensor] = []
    for start in range(0, n, int(batch_size)):
        stop = min(start + int(batch_size), n)
        xb = x_eeg[start:stop].to(device=device, dtype=torch.float32)
        pb = pos_dev.expand(len(xb), -1, -1)
        tok3d = ubm_model.forward_tokens(xb, pb).float()
        tok4d = reshape_ubm_tokens(tok3d, n_channels, n_times, token_order)
        parts.append(tok4d.cpu().to(out_dtype))
    ubm_model.backbone.train(was_train)
    return torch.cat(parts, dim=0).contiguous()


# ---------------------------------------------------------------------------
# 11. Stage 6.7 — Multi-Subject Native DINO Reconstruction Primitives
# ---------------------------------------------------------------------------


class SubjectAffineTokenNorm(nn.Module):
    """Per-subject token affine normalization applied before the spatial readout.

    Stage 6.8 corrected parameterization:
        gamma[s] = 1.0 + delta_gamma[s]
        output   = tokens * gamma[s] + beta[s]

    Uses independent `nn.ParameterList` entries per subject (`delta_gamma` and `beta`,
    both initialized to exact zeros) so:
      1. Identity is represented at zero (`delta_gamma = 0, beta = 0`), preventing
         optimizer weight decay from pulling `gamma` toward 0.
      2. Inactive subject rows receive strictly `None` gradients and zero optimizer
         updates when using `optimizer.zero_grad(set_to_none=True)` and `weight_decay=0.0`.
      3. Unseen subjects (`subject_idx is None`) can be evaluated under either `"identity"`
         or `"population_mean"` (with optional leave-one-out exclusion for trained subjects).
    """

    def __init__(self, subject_names: Sequence[str], emb_dim: int = 768) -> None:
        super().__init__()
        names = [str(s) for s in subject_names]
        if not names or len(set(names)) != len(names):
            raise ValueError(f"subject_names must be non-empty and unique, got {names}")
        if int(emb_dim) < 1:
            raise ValueError(f"emb_dim must be positive, got {emb_dim}")
        self.subject_names: tuple[str, ...] = tuple(names)
        self.subject_to_idx: dict[str, int] = {s: i for i, s in enumerate(self.subject_names)}
        self.n_subjects = len(self.subject_names)
        self.emb_dim = int(emb_dim)
        self.delta_gamma = nn.ParameterList(
            [nn.Parameter(torch.zeros(1, self.emb_dim, dtype=torch.float32)) for _ in range(self.n_subjects)]
        )
        self.beta_params = nn.ParameterList(
            [nn.Parameter(torch.zeros(1, self.emb_dim, dtype=torch.float32)) for _ in range(self.n_subjects)]
        )

    def index_for_subject(self, subject: str | None) -> int | None:
        """Return training subject index, or `None` for unseen subjects."""
        if subject is None:
            return None
        return self.subject_to_idx.get(str(subject))

    def gamma_for(self, subject_idx: int) -> torch.Tensor:
        """Return effective `[1, D]` gamma = `1.0 + delta_gamma[subject_idx]`."""
        return 1.0 + self.delta_gamma[int(subject_idx)]

    def beta_for(self, subject_idx: int) -> torch.Tensor:
        """Return `[1, D]` beta parameter for `subject_idx`."""
        return self.beta_params[int(subject_idx)]

    def gamma_tensor(self) -> torch.Tensor:
        """Stacked `[S, 1, D]` effective gamma tensor (read-only view for summaries/serialization)."""
        return torch.stack([1.0 + dg for dg in self.delta_gamma], dim=0)

    def beta_tensor(self) -> torch.Tensor:
        """Stacked `[S, 1, D]` beta tensor (read-only view for summaries/serialization)."""
        return torch.stack(list(self.beta_params), dim=0)

    @property
    def gamma(self) -> torch.Tensor:
        """Read-only stacked `[S, 1, D]` gamma tensor (`1 + delta_gamma`)."""
        return self.gamma_tensor()

    @property
    def beta(self) -> torch.Tensor:
        """Read-only stacked `[S, 1, D]` beta tensor."""
        return self.beta_tensor()

    @torch.no_grad()
    def set_subject_affine(
        self,
        subject_idx: int,
        *,
        gamma: torch.Tensor | float | None = None,
        beta: torch.Tensor | float | None = None,
    ) -> None:
        """Explicitly set effective `gamma` and/or `beta` for one subject."""
        idx = int(subject_idx)
        if gamma is not None:
            if isinstance(gamma, torch.Tensor):
                self.delta_gamma[idx].copy_(gamma.to(device=self.delta_gamma[idx].device, dtype=torch.float32).reshape(1, self.emb_dim) - 1.0)
            else:
                self.delta_gamma[idx].fill_(float(gamma) - 1.0)
        if beta is not None:
            if isinstance(beta, torch.Tensor):
                self.beta_params[idx].copy_(beta.to(device=self.beta_params[idx].device, dtype=torch.float32).reshape(1, self.emb_dim))
            else:
                self.beta_params[idx].fill_(float(beta))

    def identity_regularization_loss(self, subject_idx: int) -> torch.Tensor:
        """Explicit identity penalty `mean(delta_gamma^2) + mean(beta^2)` for the active subject ONLY."""
        idx = int(subject_idx)
        if idx < 0 or idx >= self.n_subjects:
            raise IndexError(f"subject_idx {idx} out of range [0, {self.n_subjects})")
        return self.delta_gamma[idx].square().mean() + self.beta_params[idx].square().mean()

    @torch.no_grad()
    def population_mean_gamma_beta(
        self,
        *,
        exclude_subject_idx: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(mean_gamma [1, D], mean_beta [1, D])` over trained subjects (optionally LOO)."""
        idxs = [i for i in range(self.n_subjects) if exclude_subject_idx is None or i != int(exclude_subject_idx)]
        if not idxs:
            raise ValueError("Cannot compute population mean affine over empty subject set")
        g_mean = torch.stack([1.0 + self.delta_gamma[i].detach() for i in idxs], dim=0).mean(dim=0)
        b_mean = torch.stack([self.beta_params[i].detach() for i in idxs], dim=0).mean(dim=0)
        return g_mean, b_mean

    def _apply_gb(self, tokens: torch.Tensor, g: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if tokens.ndim == 3:
            g_v = g.unsqueeze(0)        # [1, 1, D]
            b_v = b.unsqueeze(0)
        else:
            g_v = g.view(1, 1, 1, self.emb_dim)
            b_v = b.view(1, 1, 1, self.emb_dim)
        return tokens * g_v.to(device=tokens.device, dtype=tokens.dtype) + b_v.to(device=tokens.device, dtype=tokens.dtype)

    def forward(
        self,
        tokens: torch.Tensor,
        subject_idx: int | torch.Tensor | None = None,
        *,
        unseen_policy: str = "identity",
        exclude_subject_idx: int | None = None,
    ) -> torch.Tensor:
        """Apply `tokens * (1 + delta_gamma[s]) + beta[s]` for `[B, N, D]` or `[B, C, T, D]` tokens."""
        if tokens.ndim not in (3, 4):
            raise ValueError(f"Expected 3D or 4D tokens, got shape {tuple(tokens.shape)}")
        if int(tokens.shape[-1]) != self.emb_dim:
            raise ValueError(f"Token dim {tokens.shape[-1]} != emb_dim {self.emb_dim}")
        if unseen_policy not in ("identity", "population_mean"):
            raise ValueError(f"Unsupported unseen_policy {unseen_policy!r}")

        if subject_idx is None:
            if unseen_policy == "identity":
                return tokens
            g_m, b_m = self.population_mean_gamma_beta(exclude_subject_idx=exclude_subject_idx)
            return self._apply_gb(tokens, g_m, b_m)

        if isinstance(subject_idx, int):
            if subject_idx < 0 or subject_idx >= self.n_subjects:
                raise IndexError(f"subject_idx {subject_idx} out of range [0, {self.n_subjects})")
            # Touches ONLY self.delta_gamma[subject_idx] and self.beta_params[subject_idx]
            return self._apply_gb(tokens, 1.0 + self.delta_gamma[subject_idx], self.beta_params[subject_idx])

        idx = torch.as_tensor(subject_idx, dtype=torch.long, device=tokens.device)
        if idx.ndim != 1 or len(idx) != len(tokens):
            raise ValueError(f"subject_idx tensor shape {tuple(idx.shape)} != batch size {len(tokens)}")
        valid = idx >= 0
        if not valid.any():
            if unseen_policy == "identity":
                return tokens
            g_m, b_m = self.population_mean_gamma_beta(exclude_subject_idx=exclude_subject_idx)
            return self._apply_gb(tokens, g_m, b_m)
        safe_idx = idx.clamp(min=0)
        if (safe_idx >= self.n_subjects).any():
            raise IndexError(f"subject_idx contains values >= n_subjects ({self.n_subjects})")
        g_stack = self.gamma_tensor().to(device=tokens.device)
        b_stack = self.beta_tensor().to(device=tokens.device)
        g_all = g_stack[safe_idx]  # [B, 1, D]
        b_all = b_stack[safe_idx]  # [B, 1, D]
        if not valid.all():
            mask = valid.view(-1, 1, 1)
            if unseen_policy == "identity":
                g_def = torch.ones_like(g_all)
                b_def = torch.zeros_like(b_all)
            else:
                g_m, b_m = self.population_mean_gamma_beta(exclude_subject_idx=exclude_subject_idx)
                g_def = g_m.to(device=tokens.device).unsqueeze(0).expand_as(g_all)
                b_def = b_m.to(device=tokens.device).unsqueeze(0).expand_as(b_all)
            g_all = torch.where(mask, g_all, g_def)
            b_all = torch.where(mask, b_all, b_def)
        if tokens.ndim == 4:
            g_all = g_all.unsqueeze(2)  # [B, 1, 1, D]
            b_all = b_all.unsqueeze(2)
        return tokens * g_all.to(dtype=tokens.dtype) + b_all.to(dtype=tokens.dtype)

    def forward_for_subject(
        self,
        tokens: torch.Tensor,
        subject: str | None,
        *,
        unseen_policy: str = "identity",
    ) -> torch.Tensor:
        """Apply affine norm for `subject`, or `unseen_policy` if `subject` is unseen."""
        return self.forward(tokens, self.index_for_subject(subject), unseen_policy=unseen_policy)


def save_subject_affine_checkpoint(
    path: Path,
    affine: SubjectAffineTokenNorm,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> str:
    """Save `SubjectAffineTokenNorm` weights & subject-name ordering atomically; return SHA-256."""
    state: dict[str, torch.Tensor] = {}
    for i in range(affine.n_subjects):
        state[f"delta_gamma.{i}"] = affine.delta_gamma[i].detach().cpu().contiguous()
        state[f"beta_params.{i}"] = affine.beta_params[i].detach().cpu().contiguous()
    meta: dict[str, str] = {
        "model": "SubjectAffineTokenNorm",
        "format_version": "v2_delta_gamma_paramlist",
        "subject_names": json.dumps(list(affine.subject_names)),
        "emb_dim": str(int(affine.emb_dim)),
    }
    if metadata:
        for k, v in metadata.items():
            meta[str(k)] = v if isinstance(v, str) else json.dumps(v, sort_keys=True)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(p) as tmp:
        save_safetensors_pt(state, str(tmp), metadata=meta)
    return sha256_file(p)


def load_subject_affine_checkpoint(
    path: Path,
    *,
    device: torch.device | str = "cpu",
) -> tuple[SubjectAffineTokenNorm, dict[str, str]]:
    """Reload `SubjectAffineTokenNorm` (supports both v2 ParameterList and legacy Stage 6.7 v1)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Missing SubjectAffineTokenNorm checkpoint: {p}")
    with safe_open(str(p), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        if meta.get("model") != "SubjectAffineTokenNorm":
            raise ValueError(f"Expected SubjectAffineTokenNorm checkpoint, got {meta.get('model')!r}")
        subject_names = json.loads(meta["subject_names"])
        emb_dim = int(meta["emb_dim"])
    mod = SubjectAffineTokenNorm(subject_names, emb_dim=emb_dim)
    state = load_safetensors_pt(str(p), device="cpu")
    if "gamma" in state and "beta" in state and "delta_gamma.0" not in state:
        # Backward-compatible exact migration from Stage 6.7 legacy v1 checkpoint
        old_g = state["gamma"].float()
        old_b = state["beta"].float()
        expected_shape = (mod.n_subjects, 1, mod.emb_dim)
        if tuple(old_g.shape) != expected_shape or tuple(old_b.shape) != expected_shape:
            raise ValueError(
                f"Legacy affine shape mismatch: gamma={tuple(old_g.shape)}, beta={tuple(old_b.shape)}, expected {expected_shape}"
            )
        with torch.no_grad():
            for i in range(mod.n_subjects):
                mod.delta_gamma[i].copy_(old_g[i] - 1.0)
                mod.beta_params[i].copy_(old_b[i])
        meta["migrated_from_v1"] = "true"
    else:
        mod.load_state_dict(state, strict=True)
        meta["migrated_from_v1"] = "false"
    return mod.to(device).eval(), meta


class DiskStreamingSubjectEEGStore:
    """Lazy disk-streaming EEG batch reader across multiple subject `.safetensors` caches.

    Uses `safetensors.safe_open(..., framework="pt").get_slice(key)` so batches are streamed
    from disk on demand without loading all subjects' EEG arrays simultaneously into RAM.
    """

    def __init__(self, subject_to_st_path: Mapping[str, Path]) -> None:
        self._paths: dict[str, Path] = {str(s): Path(p) for s, p in subject_to_st_path.items()}
        for subj, p in self._paths.items():
            if not p.is_file():
                raise FileNotFoundError(f"Missing neuro safetensors cache for {subj}: {p}")
        self._handles: dict[str, Any] = {}
        self._slices: dict[tuple[str, str], Any] = {}

    def _get_slice(self, subject: str, split_key: str) -> Any:
        key = (str(subject), str(split_key))
        sl = self._slices.get(key)
        if sl is not None:
            return sl
        h = self._handles.get(str(subject))
        if h is None:
            h = safe_open(str(self._paths[str(subject)]), framework="pt", device="cpu")
            self._handles[str(subject)] = h
        sl = h.get_slice(str(split_key))
        self._slices[key] = sl
        return sl

    def split_shape(self, subject: str, split_key: str) -> tuple[int, ...]:
        return tuple(int(v) for v in self._get_slice(subject, split_key).get_shape())

    def fetch_rows(
        self,
        subject: str,
        split_key: str,
        row_indices: Sequence[int],
        *,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Stream only `row_indices` for `(subject, split_key)` directly from disk."""
        if not row_indices:
            raise ValueError("row_indices must be non-empty")
        sl = self._get_slice(subject, split_key)
        idx_list = [int(i) for i in row_indices]
        # Contiguous fast-path when reading sequential ranges (e.g. validation batches)
        if len(idx_list) > 1 and idx_list[-1] - idx_list[0] == len(idx_list) - 1 and all(
            idx_list[k + 1] == idx_list[k] + 1 for k in range(len(idx_list) - 1)
        ):
            out = sl[idx_list[0] : idx_list[-1] + 1]
        else:
            out = torch.stack([sl[i] for i in idx_list], dim=0)
        return out.to(dtype=dtype).contiguous()

    def read_positions(self, subject: str) -> torch.Tensor:
        """Read subject's `[C, 3]` float32 MNI electrode coordinates from disk."""
        h = self._handles.get(str(subject))
        if h is None:
            h = safe_open(str(self._paths[str(subject)]), framework="pt", device="cpu")
            self._handles[str(subject)] = h
        return h.get_tensor("channel_positions_mni_m").float().contiguous()

    def close(self) -> None:
        self._slices.clear()
        for h in self._handles.values():
            try:
                if hasattr(h, "__exit__"):
                    h.__exit__(None, None, None)
            except Exception:
                pass
        self._handles.clear()

    def __enter__(self) -> "DiskStreamingSubjectEEGStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def build_multisubject_round_robin_batches(
    train_subjects: Sequence[str],
    subject_img_to_trials: Mapping[str, Mapping[str, Sequence[int]]],
    *,
    epoch: int,
    batch_size: int = 32,
    base_seed: int = 33,
) -> list[tuple[str, list[int], list[str]]]:
    """Build deterministic subject-homogeneous round-robin batches for one multi-subject epoch.

    Guarantees:
    - Exactly one EEG repetition per available `(subject, image_id)` pair per epoch,
      rotating repetitions deterministically across epochs.
    - Every batch is strictly subject-homogeneous.
    - Zero duplicate image IDs within any batch, and every batch has size `>= 2`
      (splitting any trailing `batch_size + 1` chunk into balanced halves so no image is dropped
      and InfoNCE always receives `>= 2` unique images).
    - Subjects are interleaved round-robin with deterministic per-epoch turn-order rotation.
    """
    bs = int(batch_size)
    if bs < 2:
        raise ValueError(f"batch_size must be >= 2 for contrastive batches, got {bs}")
    subjects = [str(s) for s in train_subjects]
    if not subjects:
        raise ValueError("train_subjects must be non-empty")

    per_subj_chunks: dict[str, list[tuple[list[int], list[str]]]] = {}
    for subj in subjects:
        img_map = subject_img_to_trials[subj]
        unique_ids = sorted(img_map.keys())
        if len(unique_ids) < 2:
            raise ValueError(f"Subject {subj} has fewer than 2 unique training images ({len(unique_ids)})")
        subj_seed = deterministic_seed("stage6_7_subj_rot", subj, base_seed=int(base_seed))
        ep_trials, ep_ids = build_rotating_epoch_trial_schedule(
            unique_ids,
            img_map,
            epoch=int(epoch),
            base_seed=subj_seed,
        )
        n = len(ep_trials)
        chunks: list[tuple[list[int], list[str]]] = []
        pos = 0
        while pos < n:
            rem = n - pos
            if rem == bs + 1:
                # Split trailing (bs + 1) cleanly so no 1-sample contrastive batch ever occurs
                first = (bs + 1) // 2
                chunks.append((ep_trials[pos : pos + first], ep_ids[pos : pos + first]))
                chunks.append((ep_trials[pos + first : n], ep_ids[pos + first : n]))
                pos = n
            else:
                take = min(bs, rem)
                chunks.append((ep_trials[pos : pos + take], ep_ids[pos : pos + take]))
                pos += take
        per_subj_chunks[subj] = chunks

    # Rotate subject turn order deterministically per epoch
    shift = (int(epoch) - 1) % len(subjects)
    ordered_subjects = subjects[shift:] + subjects[:shift]
    max_rounds = max(len(per_subj_chunks[s]) for s in ordered_subjects)

    batches: list[tuple[str, list[int], list[str]]] = []
    for r_idx in range(max_rounds):
        for subj in ordered_subjects:
            sc = per_subj_chunks[subj]
            if r_idx < len(sc):
                t_idx, i_ids = sc[r_idx]
                if len(i_ids) < 2 or len(set(i_ids)) != len(i_ids):
                    raise RuntimeError(
                        f"Invalid contrastive batch for {subj} at round {r_idx}: "
                        f"len={len(i_ids)}, unique={len(set(i_ids))}"
                    )
                batches.append((subj, t_idx, i_ids))
    return batches


@torch.no_grad()
def evaluate_projected_and_full_latent_diagnostics(
    *,
    model: PCABasisReconstructionReadout,
    x_tokens: torch.Tensor,
    y_bank: BoundNativeRAETargetBank,
    trial_image_ids: Sequence[str],
    norm_scale: float = 0.75,
    infonce_temp: float = 0.07,
    batch_size: int = 32,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Evaluate actual projected-target training objective (incl. `Lc_spatial`) SEPARATELY
    from full-native-target metrics on unique-image batches (zero duplicate IDs in InfoNCE).
    """
    model.eval()
    bs = int(batch_size)
    if bs < 2:
        raise ValueError(f"batch_size must be >= 2, got {bs}")

    # Select first trial per unique image in deterministic first-seen order so InfoNCE
    # batches have strictly unique image IDs (matching training contrastive batches).
    seen: set[str] = set()
    uniq_pos: list[int] = []
    uniq_ids: list[str] = []
    for pos, iid in enumerate(trial_image_ids):
        s_iid = str(iid)
        if s_iid not in seen:
            seen.add(s_iid)
            uniq_pos.append(pos)
            uniq_ids.append(s_iid)

    n = len(uniq_pos)
    if n < 2:
        raise ValueError(f"Need at least 2 unique images for latent diagnostics, got {n}")

    y_idx = y_bank.indices_for(uniq_ids)
    # Build balanced unique-image batches (no 1-item remainder for InfoNCE)
    batch_ranges: list[tuple[int, int]] = []
    p = 0
    while p < n:
        rem = n - p
        if rem == bs + 1:
            first = (bs + 1) // 2
            batch_ranges.append((p, p + first))
            batch_ranges.append((p + first, n))
            p = n
        else:
            take = min(bs, rem)
            batch_ranges.append((p, p + take))
            p += take

    keys = (
        "lg",
        "ls",
        "lc_global",
        "lc_spatial",
        "raw_global_nmse",
        "raw_spatial_nmse",
        "norm_global_nmse",
        "norm_spatial_nmse",
    )
    proj_sums = {k: 0.0 for k in keys}
    full_sums = {k: 0.0 for k in keys}
    pca_basis = model.out_proj.pca_basis

    for start, stop in batch_ranges:
        b_pos = torch.tensor(uniq_pos[start:stop], dtype=torch.long)
        xb = x_tokens[b_pos].to(device=device, dtype=torch.float32)
        yb_full = y_bank.gather_fp32(y_idx[start:stop], device=device)
        yb_proj = project_native_targets_onto_basis(yb_full, model.y_mean, pca_basis)

        d = model.predict_delta(xb)
        z_norm = normalize_native_delta(d, model.y_mean, model.ref_g, model.ref_s, scale=float(norm_scale))
        d_norm = z_norm - model.y_mean
        m = stop - start

        for sums, yb_t in ((proj_sums, yb_proj), (full_sums, yb_full)):
            lg = float(centered_global_cosine_loss(d, yb_t, model.y_mean).item())
            ls = float(spatial_patch_cosine_loss(d, yb_t, model.y_mean).item())
            lcg = float(
                symmetric_global_infonce_loss(d, yb_t, model.y_mean, temperature=float(infonce_temp)).item()
            )
            lcs = float(
                symmetric_spatial_4x4_infonce_loss(d, yb_t, model.y_mean, temperature=float(infonce_temp)).item()
            )
            _, raw_gn, raw_sn = model.regression(d, yb_t)
            _, nrm_gn, nrm_sn = model.regression(d_norm, yb_t)
            sums["lg"] += lg * m
            sums["ls"] += ls * m
            sums["lc_global"] += lcg * m
            sums["lc_spatial"] += lcs * m
            sums["raw_global_nmse"] += float(raw_gn.item()) * m
            sums["raw_spatial_nmse"] += float(raw_sn.item()) * m
            sums["norm_global_nmse"] += float(nrm_gn.item()) * m
            sums["norm_spatial_nmse"] += float(nrm_sn.item()) * m

    def _finalize(s: dict[str, float]) -> dict[str, float]:
        out = {k: v / float(n) for k, v in s.items()}
        out["l_latent"] = out["lg"] + out["ls"] + out["lc_global"] + out["lc_spatial"]
        return out

    return {
        "n_unique_images": n,
        "n_batches": len(batch_ranges),
        "batch_size": bs,
        "projected_target_objective": _finalize(proj_sums),
        "full_native_target_metrics": _finalize(full_sums),
    }


def stimulus_clustered_paired_bootstrap_ci(
    values_a: np.ndarray,
    values_b: np.ndarray,
    *,
    n_draws: int = 2000,
    seed: int = 20260501,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Paired bootstrap 95% CI for subject-macro differences accounting for shared stimuli.

    Inputs `values_a` and `values_b` have shape `(n_subjects, n_stimuli)` aligned by exact
    stimulus identity along axis 1. Each bootstrap draw resamples stimulus indices once and
    applies the SAME indices simultaneously across ALL subjects, preserving within-stimulus
    cross-subject covariance (preventing artificial `1/sqrt(S)` SE shrinkage from treating
    shared stimuli across subjects as independent).
    """
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape != b.shape:
        raise ValueError(f"Expected matching 2D (n_subjects, n_stimuli) arrays, got {a.shape} vs {b.shape}")
    n_subj, n_stim = a.shape
    if n_subj < 1 or n_stim < 2:
        raise ValueError(f"Need n_subjects >= 1 and n_stimuli >= 2, got {a.shape}")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Nonfinite values in stimulus_clustered_paired_bootstrap_ci")

    diff_mat = a - b                           # (S, N)
    subj_means = diff_mat.mean(axis=1)         # (S,)
    cluster_means = diff_mat.mean(axis=0)      # (N,) — exact macro average per shared stimulus
    point = float(cluster_means.mean())

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n_stim, size=(int(n_draws), n_stim))
    draws = cluster_means[idx].mean(axis=1)
    lo = float(np.quantile(draws, float(alpha) / 2.0))
    hi = float(np.quantile(draws, 1.0 - float(alpha) / 2.0))
    se = float(draws.std(ddof=1))
    return {
        "mean": point,
        "ci_low": lo,
        "ci_high": hi,
        "se": se,
        "n_subjects": int(n_subj),
        "n_stimuli": int(n_stim),
        "subject_min": float(subj_means.min()),
        "subject_max": float(subj_means.max()),
        "subject_std": float(subj_means.std(ddof=1)) if n_subj > 1 else 0.0,
        "n_subjects_positive": int((subj_means > 0.0).sum()),
    }


def verify_multisubject_data_audit(
    *,
    subject_metas: Mapping[str, Mapping[str, Any]],
    train_subjects: Sequence[str],
    transfer_subjects: Sequence[str],
    train_fit_ids: Sequence[str],
    dev_select_ids: Sequence[str],
    dev_calib_ids: Sequence[str],
    dev_eval_ids: Sequence[str],
    source_hashes: Mapping[str, str],
    expected_holdout_suffix: tuple[str, str] = ("ses-04", "task-train_run-05"),
    expected_duration_s: float = 0.5,
    expected_frequency_hz: float = 200.0,
) -> dict[str, Any]:
    """Run strict pre-training multi-subject integrity audit across all training & transfer subjects.

    Verifies:
    - Zero image-ID and zero JPEG content-SHA256 overlap across global partitions.
    - Zero reserved (`dev_select | dev_calib | dev_eval`) IDs in ANY subject's training split.
    - Zero adjacent-window leakage (`adjacent_in_window_count == 0`, `direct_reserved_in_train_count == 0`)
      and matching `cross_subject_reserved_digest` on every subject.
    - Strict recording-disjoint holdout (`ses-04/task-train_run-05` absent from training recordings
      and `train_rows` on every training subject).
    - Zero training participation for transfer subjects (`sub-10`).
    - Canonical 63-channel ordering and 500 ms window contract (`duration_s=0.5`, `frequency_hz=200.0`).
    """
    from mindseye.stage6_protocol import audit_cross_subject_caches

    train_fit_set = set(str(i) for i in train_fit_ids)
    global_reserved = sorted(set(dev_select_ids) | set(dev_calib_ids) | set(dev_eval_ids))
    global_reserved_set = set(global_reserved)
    expected_res_digest = digest(global_reserved)

    content_overlap = verify_disjoint_content_hashes(
        {
            "train_fit": list(train_fit_ids),
            "dev_select": list(dev_select_ids),
            "dev_calib": list(dev_calib_ids),
            "dev_eval_union": list(dev_eval_ids),
        },
        source_hashes,
    )

    all_subjects = list(train_subjects) + list(transfer_subjects)
    if len(set(all_subjects)) != len(all_subjects):
        raise ValueError(f"Duplicate subject across train/transfer lists: {all_subjects}")
    if set(train_subjects) & set(transfer_subjects):
        raise ValueError("Transfer subjects must be strictly disjoint from training subjects")

    xsubj_audit = audit_cross_subject_caches([subject_metas[s] for s in all_subjects], global_reserved)
    if not xsubj_audit["clean"]:
        raise RuntimeError(f"Cross-subject cache leakage detected: {xsubj_audit}")

    canonical_channels: tuple[str, ...] | None = None
    per_subject_report: dict[str, Any] = {}
    for subj in all_subjects:
        meta = subject_metas[subj]
        is_train = subj in train_subjects
        dur = float(meta.get("duration_s", -1.0))
        freq = float(meta.get("frequency_hz", -1.0))
        if not math.isclose(dur, float(expected_duration_s), abs_tol=1e-6):
            raise RuntimeError(f"Subject {subj} duration_s={dur} != expected {expected_duration_s}")
        if not math.isclose(freq, float(expected_frequency_hz), abs_tol=1e-6):
            raise RuntimeError(f"Subject {subj} frequency_hz={freq} != expected {expected_frequency_hz}")

        ch = tuple(str(c) for c in meta.get("channels", []))
        if not ch:
            raise RuntimeError(f"Subject {subj} missing channel list")
        if canonical_channels is None:
            canonical_channels = ch
        elif ch != canonical_channels:
            raise RuntimeError(f"Subject {subj} channel order mismatch vs canonical {canonical_channels[:5]}...")

        leak = meta.get("leakage_audit") or meta.get("adjacent_context_audit") or {}
        if int(leak.get("adjacent_in_window_count", -1)) != 0:
            raise RuntimeError(f"Subject {subj} failed adjacent-window audit: {leak}")
        if int(leak.get("direct_reserved_in_train_count", -1)) != 0:
            raise RuntimeError(f"Subject {subj} failed direct-reserved audit: {leak}")

        res_dig = meta.get("cross_subject_reserved_digest") or (
            meta.get("split_meta", {}).get("cross_subject_reserved_digest")
        )
        if res_dig != expected_res_digest:
            raise RuntimeError(
                f"Subject {subj} reserved digest {res_dig!r} != expected global {expected_res_digest!r}"
            )

        tr_rows = list(meta.get("train_rows", []))
        vh_rows = list(meta.get("val_holdout_rows", []))
        vm_rows = list(meta.get("val_multirep_rows", []))

        tr_recs = {tuple(str(x) for x in r["recording_id"]) for r in tr_rows}
        vh_recs = {tuple(str(x) for x in r["recording_id"]) for r in vh_rows}
        if tr_recs & vh_recs:
            raise RuntimeError(f"Subject {subj} recording overlap between train and val_holdout: {tr_recs & vh_recs}")
        for rec in tr_recs:
            if tuple(rec[-2:]) == tuple(expected_holdout_suffix):
                raise RuntimeError(f"Subject {subj} holdout recording {rec} leaked into train_rows!")

        tr_ids_all = {str(r["image_id"]) for r in tr_rows}
        if tr_ids_all & global_reserved_set:
            raise RuntimeError(f"Subject {subj} has reserved IDs in train_rows!")
        tr_fit_rows = [r for r in tr_rows if str(r["image_id"]) in train_fit_set]
        tr_fit_unique = {str(r["image_id"]) for r in tr_fit_rows}

        vm_ids = {str(r["image_id"]) for r in vm_rows}
        vh_dev_eval_rows = [r for r in vh_rows if str(r["image_id"]) in set(dev_eval_ids)]
        vm_dev_eval_rows = [r for r in vm_rows if str(r["image_id"]) in set(dev_eval_ids)]
        vm_dev_sel_rows = [r for r in vm_rows if str(r["image_id"]) in set(dev_select_ids)]

        per_subject_report[subj] = {
            "role": "train" if is_train else "transfer_unseen",
            "n_channels": len(ch),
            "n_train_recordings": len(tr_recs) if is_train else 0,
            "n_val_holdout_recordings": len(vh_recs),
            "recording_disjoint_verified": True,
            "n_train_fit_trials": len(tr_fit_rows) if is_train else 0,
            "n_train_fit_unique_images": len(tr_fit_unique) if is_train else 0,
            "n_val_holdout_dev_eval_trials": len(vh_dev_eval_rows),
            "n_val_holdout_dev_eval_unique": len({str(r["image_id"]) for r in vh_dev_eval_rows}),
            "n_dev_eval_all_trials": len(vm_dev_eval_rows),
            "n_dev_eval_all_unique": len({str(r["image_id"]) for r in vm_dev_eval_rows}),
            "n_dev_select_trials": len(vm_dev_sel_rows),
            "n_dev_select_unique": len({str(r["image_id"]) for r in vm_dev_sel_rows}),
            "adjacent_in_window_count": 0,
            "direct_reserved_in_train_count": 0,
            "cross_subject_reserved_digest": res_dig,
            "tensor_sha256": str(meta.get("tensor_sha256", "")),
        }

    return {
        "n_train_subjects": len(train_subjects),
        "n_transfer_subjects": len(transfer_subjects),
        "train_subjects": list(train_subjects),
        "transfer_subjects": list(transfer_subjects),
        "canonical_n_channels": len(canonical_channels or ()),
        "global_reserved_count": len(global_reserved),
        "global_reserved_digest": expected_res_digest,
        "content_overlap_report": content_overlap,
        "cross_subject_audit": xsubj_audit,
        "per_subject": per_subject_report,
        "clean": True,
    }


# ---------------------------------------------------------------------------
# Stage 6.8 — Reconstruction Recovery & Optimization Correction Primitives
# ---------------------------------------------------------------------------


def read_cgroup_memory_status() -> dict[str, float | int | None]:
    """Read actual container cgroup memory limit/usage and current process RSS (in GiB)."""
    limit_bytes: int | None = None
    usage_bytes: int | None = None

    # cgroup v2 first, then v1
    v2_max = Path("/sys/fs/cgroup/memory.max")
    v2_cur = Path("/sys/fs/cgroup/memory.current")
    v1_lim = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    v1_use = Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")
    try:
        if v2_max.exists():
            txt = v2_max.read_text().strip()
            if txt.isdigit():
                val = int(txt)
                if val < (1 << 60):
                    limit_bytes = val
            if v2_cur.exists():
                t2 = v2_cur.read_text().strip()
                if t2.isdigit():
                    usage_bytes = int(t2)
        elif v1_lim.exists():
            txt = v1_lim.read_text().strip()
            if txt.isdigit():
                val = int(txt)
                if val < (1 << 60):
                    limit_bytes = val
            if v1_use.exists():
                t2 = v1_use.read_text().strip()
                if t2.isdigit():
                    usage_bytes = int(t2)
    except OSError:
        pass

    rss_kib: int | None = None
    hwm_kib: int | None = None
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                rss_kib = int(line.split()[1])
            elif line.startswith("VmHWM:"):
                hwm_kib = int(line.split()[1])
    except OSError:
        pass

    gib = float(1024 ** 3)
    return {
        "cgroup_limit_gib": (float(limit_bytes) / gib) if limit_bytes is not None else None,
        "cgroup_usage_gib": (float(usage_bytes) / gib) if usage_bytes is not None else None,
        "process_rss_gib": (float(rss_kib) * 1024.0 / gib) if rss_kib is not None else None,
        "process_hwm_gib": (float(hwm_kib) * 1024.0 / gib) if hwm_kib is not None else None,
    }


@torch.no_grad()
def build_compatible_pca_basis(
    unique_targets: torch.Tensor,
    y_mean: torch.Tensor,
    base_q: torch.Tensor,
    *,
    target_dim: int = 512,
    batch_size: int = 64,
    device: torch.device | str = "cpu",
    max_gram_tol: float = 1e-4,
) -> dict[str, Any]:
    """Construct a compatible `[C, target_dim]` orthonormal PCA basis preserving `base_q` verbatim.

    Streams ONLY `unique_targets` (`train_fit`) in FP64 to compute the exact residual-patch
    covariance in the orthogonal complement `(I - base_q @ base_q.T) s`, selects the top
    `target_dim - base_q.shape[1]` orthogonal directions, re-orthonormalizes against `base_q`
    via two-pass FP64 modified Gram-Schmidt + QR, and verifies bit-exact prefix preservation.
    """
    n_img = int(len(unique_targets))
    ym = y_mean.detach().to(device=device, dtype=torch.float32)
    q0 = base_q.detach().cpu().to(dtype=torch.float64).contiguous()
    c = int(ym.shape[1])
    k0 = int(q0.shape[1])
    k_new = int(target_dim)
    if q0.ndim != 2 or int(q0.shape[0]) != c:
        raise ValueError(f"base_q shape {tuple(q0.shape)} incompatible with C={c}")
    if k_new < k0 or k_new > c:
        raise ValueError(f"target_dim {k_new} must lie in [{k0}, {c}]")
    if n_img < 2 or batch_size < 1:
        raise ValueError("need at least 2 unique_targets and positive batch_size")

    gram0 = float((q0.T @ q0 - torch.eye(k0, dtype=torch.float64)).abs().max().item())
    if gram0 > float(max_gram_tol):
        raise ValueError(f"base_q is not orthonormal (max_err={gram0:.3e})")

    dev = torch.device(device)
    q0_dev = q0.to(device=dev)
    sum_x = torch.zeros(c, dtype=torch.float64, device=dev)
    sum_xxt = torch.zeros((c, c), dtype=torch.float64, device=dev)
    n_patches = 0

    for start in range(0, n_img, int(batch_size)):
        stop = min(start + int(batch_size), n_img)
        chunk = unique_targets[start:stop].to(device=dev, dtype=torch.float32) - ym
        _, s = decompose(chunk)
        if not torch.isfinite(s).all():
            raise ValueError("Nonfinite residual patch during compatible PCA-512 fit")
        x = s.permute(0, 2, 3, 1).reshape(-1, c).to(torch.float64)
        sum_x += x.sum(dim=0)
        sum_xxt += x.T @ x
        n_patches += int(x.shape[0])

    mu = sum_x / float(n_patches)
    cov_full = (sum_xxt - float(n_patches) * torch.outer(mu, mu)) / float(max(n_patches - 1, 1))
    cov_full = 0.5 * (cov_full + cov_full.T)
    tot_var = float(torch.trace(cov_full).item())
    if not (tot_var > 0.0 and math.isfinite(tot_var)):
        raise ValueError(f"Degenerate covariance trace: {tot_var}")

    var_k0 = float(torch.trace(q0_dev.T @ cov_full @ q0_dev).item())
    if k_new == k0:
        q_out = base_q.detach().cpu().float().contiguous()
        return {
            "basis": q_out,
            "base_dim": k0,
            "target_dim": k_new,
            "n_images": n_img,
            "n_patches": n_patches,
            "total_variance": tot_var,
            "base_variance_ratio": var_k0 / tot_var,
            "total_variance_ratio": var_k0 / tot_var,
            "extra_variance_ratio": 0.0,
            "max_gram_err": gram0,
            "prefix_max_abs_diff": 0.0,
        }

    # Exact orthogonal complement covariance: P_perp @ cov_full @ P_perp
    eye_c = torch.eye(c, dtype=torch.float64, device=dev)
    p_perp = eye_c - q0_dev @ q0_dev.T
    cov_perp = p_perp @ cov_full @ p_perp
    cov_perp = 0.5 * (cov_perp + cov_perp.T)

    evals, evecs = torch.linalg.eigh(cov_perp.cpu())
    evals = torch.flip(evals, dims=[0]).clamp_min(0.0)
    evecs = torch.flip(evecs, dims=[1])

    k_extra = k_new - k0
    q_extra = evecs[:, :k_extra].clone()
    # Two-pass FP64 modified Gram-Schmidt against q0 + QR for machine-precision orthonormality
    for _ in range(2):
        q_extra = q_extra - q0 @ (q0.T @ q_extra)
        q_extra, _ = torch.linalg.qr(q_extra, mode="reduced")
    q_extra = q_extra - q0 @ (q0.T @ q_extra)
    q_extra, _ = torch.linalg.qr(q_extra, mode="reduced")

    q_combined_f32 = torch.cat([base_q.detach().cpu().float(), q_extra.float()], dim=1).contiguous()
    gram_err = float(
        (q_combined_f32.double().T @ q_combined_f32.double() - torch.eye(k_new, dtype=torch.float64))
        .abs()
        .max()
        .item()
    )
    if gram_err > float(max_gram_tol):
        raise ValueError(f"Combined PCA basis failed orthonormality check: {gram_err:.3e}")
    prefix_err = float((q_combined_f32[:, :k0] - base_q.detach().cpu().float()).abs().max().item())
    if prefix_err != 0.0:
        raise ValueError(f"Prefix base_q altered unexpectedly (max_err={prefix_err:.3e})")

    cov_cpu = cov_full.cpu()
    q_all64 = q_combined_f32.double()
    var_all = float(torch.trace(q_all64.T @ cov_cpu @ q_all64).item())
    return {
        "basis": q_combined_f32,
        "base_dim": k0,
        "target_dim": k_new,
        "n_images": n_img,
        "n_patches": n_patches,
        "total_variance": tot_var,
        "base_variance_ratio": var_k0 / tot_var,
        "total_variance_ratio": var_all / tot_var,
        "extra_variance_ratio": (var_all - var_k0) / tot_var,
        "extra_top_eigenvalues": [float(v) for v in evals[:10].tolist()],
        "max_gram_err": gram_err,
        "prefix_max_abs_diff": prefix_err,
    }


def fit_streaming_ridge_pca_probe(
    batch_iter: Any,
    *,
    feature_dim: int,
    target_dim: int,
    lambdas: Sequence[float] = (1e1, 1e2, 1e3, 1e4, 1e5),
) -> dict[str, Any]:
    """Stream exact FP64 sufficient statistics `(H^T H, H^T Y)` and solve ridge for each `lambda`.

    `batch_iter` yields `(h_batch [N_p, D], y_batch [N_p, K])` pairs (fit strictly on `train_fit`!).
    Appends an unregularized bias column `1` to `H`.
    """
    d = int(feature_dim)
    k = int(target_dim)
    hth = torch.zeros((d + 1, d + 1), dtype=torch.float64)
    hty = torch.zeros((d + 1, k), dtype=torch.float64)
    n_rows = 0
    for h_b, y_b in batch_iter:
        dev = h_b.device
        h = h_b.detach().to(device=dev, dtype=torch.float64).reshape(-1, d)
        y = y_b.detach().to(device=dev, dtype=torch.float64).reshape(-1, k)
        if len(h) != len(y):
            raise ValueError(f"Probe batch length mismatch: {len(h)} vs {len(y)}")
        ones = torch.ones((len(h), 1), device=dev, dtype=torch.float64)
        hb = torch.cat([h, ones], dim=1)
        hth += (hb.T @ hb).cpu()
        hty += (hb.T @ y).cpu()
        n_rows += int(len(h))
    if n_rows < 2:
        raise ValueError("Streaming ridge probe received fewer than 2 rows")

    reg_eye = torch.eye(d + 1, dtype=torch.float64)
    reg_eye[d, d] = 0.0  # never penalize bias
    solutions: dict[float, tuple[torch.Tensor, torch.Tensor]] = {}
    for lam in lambdas:
        lam_f = float(lam)
        w_full = torch.linalg.solve(hth + lam_f * reg_eye, hty)  # [D+1, K]
        solutions[lam_f] = (
            w_full[:d].T.to(torch.float32).contiguous(),   # [K, D]
            w_full[d].to(torch.float32).contiguous(),      # [K]
        )
    return {"n_rows": n_rows, "solutions": solutions}


class DiskBoundUBMTokenStore:
    """Bound FP16 pre-affine UBM token cache on disk (`[N, C, T, D]`) with strict integrity metadata.

    Caches frozen UBM(+LoRA) tokens BEFORE `SubjectAffineTokenNorm` so subject-affine parameters
    and the spatial readout remain freely trainable without recomputing frozen UBM forward passes.
    """

    def __init__(self, cache_dir: Path, subjects: Sequence[str], *, expected_binding_digest: str | None = None) -> None:
        self.cache_dir = Path(cache_dir)
        self.subjects = tuple(str(s) for s in subjects)
        self.meta: dict[str, dict[str, Any]] = {}
        self.paths: dict[str, Path] = {}
        self._handles: dict[str, Any] = {}
        for subj in self.subjects:
            p_st = self.cache_dir / f"{subj}_preaffine_ubm_tokens.safetensors"
            p_meta = self.cache_dir / f"{subj}_preaffine_ubm_tokens.json"
            if not p_st.exists() or not p_meta.exists():
                raise FileNotFoundError(f"Missing bound UBM token cache for {subj}: {p_st}")
            m = json.loads(p_meta.read_text())
            if expected_binding_digest is not None and m.get("binding_digest") != expected_binding_digest:
                raise ValueError(
                    f"Token cache binding mismatch for {subj}: {m.get('binding_digest')!r} != {expected_binding_digest!r}"
                )
            actual_sha = sha256_file(p_st)
            if m.get("safetensors_sha256") and m["safetensors_sha256"] != actual_sha:
                raise ValueError(f"Token cache SHA mismatch for {subj}: {actual_sha} != {m['safetensors_sha256']}")
            self.paths[subj] = p_st
            self.meta[subj] = m

    def _handle(self, subject: str):
        h = self._handles.get(subject)
        if h is None:
            h = safe_open(str(self.paths[subject]), framework="pt", device="cpu")
            self._handles[subject] = h
        return h

    def gather_batch(
        self,
        subject: str,
        split_key: str,
        row_indices: Sequence[int] | np.ndarray,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Read only the requested rows for `(subject, split_key)` directly from disk."""
        idx = [int(i) for i in row_indices]
        sl = self._handle(subject).get_slice(split_key)
        # Fast contiguous slice when sorted contiguous; otherwise row-wise stack from mmap slice
        if len(idx) == 0:
            raise ValueError("gather_batch requires non-empty row_indices")
        t = torch.stack([sl[i] for i in idx], dim=0)
        return t.to(device=device, dtype=dtype, non_blocking=(str(device) != "cpu"))

    def load_split(
        self,
        subject: str,
        split_key: str,
        *,
        dtype: torch.dtype = torch.float16,
    ) -> torch.Tensor:
        return self._handle(subject).get_tensor(split_key).to(dtype=dtype)

    def image_ids(self, subject: str, split_key: str) -> list[str]:
        return list(self.meta[subject]["splits"][split_key]["image_ids"])

    def close(self) -> None:
        self._handles.clear()

    @classmethod
    @torch.no_grad()
    def build_for_subject(
        cls,
        *,
        cache_dir: Path,
        subject: str,
        ubm_model: Any,
        eeg_store: DiskStreamingSubjectEEGStore,
        pos_cpu: torch.Tensor,
        split_specs: Mapping[str, tuple[str, Sequence[int], Sequence[str]]],
        binding_payload: Mapping[str, Any],
        n_channels: int,
        n_times: int,
        token_order: str,
        batch_size: int = 64,
        device: torch.device | str = "cuda",
    ) -> dict[str, Any]:
        """Extract and atomically save FP16 pre-affine UBM tokens for all requested splits of `subject`."""
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        p_st = cache_dir / f"{subject}_preaffine_ubm_tokens.safetensors"
        p_meta = cache_dir / f"{subject}_preaffine_ubm_tokens.json"
        b_dig = digest(dict(binding_payload))

        if p_st.exists() and p_meta.exists():
            m = json.loads(p_meta.read_text())
            if m.get("binding_digest") == b_dig and m.get("safetensors_sha256") == sha256_file(p_st):
                return m

        dev = torch.device(device)
        ubm_model.eval()
        pos_dev_1 = pos_cpu.to(device=dev, dtype=torch.float32).unsqueeze(0)  # [1, C, 3]
        tensors: dict[str, torch.Tensor] = {}
        splits_meta: dict[str, Any] = {}

        for split_key, (eeg_tensor_key, eeg_indices, img_ids) in split_specs.items():
            idx_list = [int(i) for i in eeg_indices]
            ids_list = [str(x) for x in img_ids]
            if len(idx_list) != len(ids_list):
                raise ValueError(f"{subject}/{split_key}: index count {len(idx_list)} != image_id count {len(ids_list)}")
            n = len(idx_list)
            out = torch.empty((n, int(n_channels), int(n_times), 768), dtype=torch.float16, device="cpu")
            for st in range(0, n, int(batch_size)):
                sp = min(st + int(batch_size), n)
                x_b = eeg_store.fetch_rows(subject, eeg_tensor_key, idx_list[st:sp], dtype=torch.float32).to(dev)
                pos_b = pos_dev_1.expand(sp - st, -1, -1)
                tok3d = ubm_model.forward_tokens(x_b, pos_b).float()
                tok4d = reshape_ubm_tokens(tok3d, int(n_channels), int(n_times), token_order)
                if not torch.isfinite(tok4d).all():
                    raise ValueError(f"Nonfinite UBM token while caching {subject}/{split_key}")
                out[st:sp] = tok4d.to(dtype=torch.float16).cpu()
            tensors[split_key] = out.contiguous()
            splits_meta[split_key] = {
                "n_rows": n,
                "shape": list(out.shape),
                "eeg_tensor_key": str(eeg_tensor_key),
                "eeg_source_indices": idx_list,
                "image_ids": ids_list,
                "image_ids_digest": digest(ids_list),
            }

        with atomic_path(p_st) as tmp:
            save_safetensors_pt(
                tensors,
                str(tmp),
                metadata={
                    "subject": str(subject),
                    "binding_digest": b_dig,
                    "token_order": str(token_order),
                },
            )
        st_sha = sha256_file(p_st)
        meta_obj = {
            "subject": str(subject),
            "binding_digest": b_dig,
            "binding_payload": dict(binding_payload),
            "token_order": str(token_order),
            "n_channels": int(n_channels),
            "n_times": int(n_times),
            "safetensors_sha256": st_sha,
            "splits": splits_meta,
        }
        with atomic_path(p_meta) as tmp:
            tmp.write_text(json.dumps(meta_obj, indent=2, sort_keys=True))
        return meta_obj


def compute_decoded_diversity_and_channel_stats(rgb: torch.Tensor) -> dict[str, Any]:
    """Per-image RGB channel mean/variance, inter-image output diversity, and mean-image similarity."""
    x = rgb.detach().float().cpu()
    if x.ndim != 4 or int(x.shape[1]) != 3:
        raise ValueError(f"Expected [N, 3, H, W] RGB tensor, got {tuple(x.shape)}")
    n = int(x.shape[0])
    ch_mean = x.mean(dim=(2, 3))                  # [N, 3]
    ch_var = x.var(dim=(2, 3), unbiased=False)    # [N, 3]
    mean_img = x.mean(dim=0, keepdim=True)        # [1, 3, H, W]
    inter_img_pixel_std = float(x.std(dim=0, unbiased=False).mean().item())

    flat = x.flatten(1)                           # [N, 3HW]
    mean_flat = mean_img.flatten(1)               # [1, 3HW]
    cos_to_mean = torch.nn.functional.cosine_similarity(flat, mean_flat.expand_as(flat), dim=1, eps=1e-8)
    # Centered Pearson correlation to cohort mean image
    fc = flat - flat.mean(dim=1, keepdim=True)
    mc = mean_flat - mean_flat.mean(dim=1, keepdim=True)
    r_to_mean = torch.nn.functional.cosine_similarity(fc, mc.expand_as(fc), dim=1, eps=1e-8)

    # Exact mean pairwise L2 over up to 256 deterministic samples (or all N if N<=256)
    sub = flat[: min(n, 256)]
    if len(sub) >= 2:
        dists = torch.cdist(sub, sub, p=2) / math.sqrt(float(sub.shape[1]))
        mask = ~torch.eye(len(sub), dtype=torch.bool)
        mean_pair_rms = float(dists[mask].mean().item())
    else:
        mean_pair_rms = 0.0

    return {
        "n_images": n,
        "channel_mean_avg": [float(v) for v in ch_mean.mean(dim=0).tolist()],
        "channel_mean_std_across_images": [float(v) for v in ch_mean.std(dim=0, unbiased=False).tolist()],
        "channel_var_avg": [float(v) for v in ch_var.mean(dim=0).tolist()],
        "inter_image_pixel_std": inter_img_pixel_std,
        "mean_pairwise_rms_diff": mean_pair_rms,
        "mean_cosine_to_mean_image": float(cos_to_mean.mean().item()),
        "mean_pearson_r_to_mean_image": float(r_to_mean.mean().item()),
    }


def stage6_8_stimulus_selection_score(
    *,
    pred_rgb: torch.Tensor,
    target_rgb: torch.Tensor,
    train_mean_rgb: torch.Tensor,
    pred_conv_feats: np.ndarray,
    target_conv_feats: np.ndarray,
    image_ids: Sequence[str],
    n_derangements: int = 5,
    base_seed: int = 20260608,
) -> dict[str, float]:
    """Compute Stage 6.8 stimulus-specific selection score averaged over `n_derangements` fixed derangements.

    Reuses decoded `pred_rgb` and `pred_conv_feats` by permuting correspondence to targets
    via deterministic image-ID derangements (mathematically identical to shuffling EEG inputs).
    """
    pr = pred_rgb.detach().float().cpu()
    tr = target_rgb.detach().float().cpu()
    tm = train_mean_rgb.detach().float().cpu()
    if tm.shape[0] == 1 and len(tr) > 1:
        tm = tm.expand_as(tr)
    p_res = (pr - tm).flatten(1)
    t_res = (tr - tm).flatten(1)
    p_res_c = p_res - p_res.mean(dim=1, keepdim=True)
    t_res_c = t_res - t_res.mean(dim=1, keepdim=True)

    def _mean_res_r(t_c: torch.Tensor) -> float:
        return float(torch.nn.functional.cosine_similarity(p_res_c, t_c, dim=1, eps=1e-8).mean().item())

    matched_res_r = _mean_res_r(t_res_c)
    matched_c2w = float(pairwise_two_way(pred_conv_feats, target_conv_feats))

    shuf_c2ws: list[float] = []
    shuf_rrs: list[float] = []
    for d_idx in range(int(n_derangements)):
        perm = derange_by_image_id(image_ids, seed=int(base_seed) + 1009 * d_idx)
        perm_t = torch.as_tensor(perm, dtype=torch.long)
        shuf_rrs.append(_mean_res_r(t_res_c.index_select(0, perm_t)))
        shuf_c2ws.append(float(pairwise_two_way(pred_conv_feats, target_conv_feats[perm])))

    shuf_c2w = float(np.mean(shuf_c2ws))
    shuf_rr = float(np.mean(shuf_rrs))
    stim_score = (matched_c2w - shuf_c2w) + (matched_res_r - shuf_rr)
    return {
        "matched_convnext_2way": matched_c2w,
        "matched_residual_r": matched_res_r,
        "shuffled_convnext_2way": shuf_c2w,
        "shuffled_residual_r": shuf_rr,
        "delta_convnext_2way": matched_c2w - shuf_c2w,
        "delta_residual_r": matched_res_r - shuf_rr,
        "stimulus_score": float(stim_score),
        "historical_score": float(matched_c2w + matched_res_r),
    }


@torch.no_grad()
def evaluate_full_gallery_latent_streamed(
    *,
    regime_name: str,
    model: PCABasisReconstructionReadout,
    x_tokens: torch.Tensor,
    trial_image_ids: Sequence[str],
    y_bank: BoundNativeRAETargetBank,
    average_by_image: bool,
    apply_normalization: bool = True,
    norm_scale: float = 0.75,
    batch_size: int = 64,
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Memory-safe streamed full-gallery native DINO latent evaluation (`< 600 MB` peak RAM).

    Accumulates compact PCA coefficients `[U, K, 16, 16]` per unique image (averaging raw
    coefficients BEFORE normalization — mathematically identical to averaging native deltas
    because `Q` is linear), then expands to native `[1024, 16, 16]` in chunks of `64` to
    compute all retrieval, cosine, localization, effective rank, and RMS metrics in one pass.
    """
    model.eval()
    dev = torch.device(device)
    n = len(trial_image_ids)
    if n < 2:
        raise ValueError(f"{regime_name}: need at least 2 trials, got {n}")
    y_mean = model.y_mean.detach().float().cpu()
    var_g = model.var_global.detach().float().cpu()
    var_s = model.var_spatial.detach().float().cpu()
    ref_g = float(model.ref_g.item())
    ref_s = float(model.ref_s.item())
    c_dim = int(y_mean.shape[1])
    k_dim = int(model.pca_basis_dim)
    gh, gw = int(y_mean.shape[2]), int(y_mean.shape[3])

    # Group trial positions by unique image ID preserving exact first-seen order
    ordered_u_ids: list[str] = []
    by_img: dict[str, list[int]] = {}
    for pos, iid in enumerate(trial_image_ids):
        s_id = str(iid)
        if s_id not in by_img:
            ordered_u_ids.append(s_id)
            by_img[s_id] = [pos]
        else:
            by_img[s_id].append(pos)
    u_count = len(ordered_u_ids)

    # Accumulate compact PCA coefficients [U, K, H, W] (average raw coeffs or take first trial)
    u_coeffs = torch.zeros((u_count, k_dim, gh, gw), dtype=torch.float32, device="cpu")
    if average_by_image:
        # Map each trial position to its unique image slot and stream forward pass
        pos_to_u = np.empty(n, dtype=np.int64)
        counts = np.zeros(u_count, dtype=np.int64)
        for u_i, iid in enumerate(ordered_u_ids):
            for p in by_img[iid]:
                pos_to_u[p] = u_i
            counts[u_i] = len(by_img[iid])
        for st in range(0, n, int(batch_size)):
            sp = min(st + int(batch_size), n)
            xb = x_tokens[st:sp].to(dev, dtype=torch.float32)
            cb = model.predict_pca_coeffs(xb).float().cpu()
            if not torch.isfinite(cb).all():
                raise ValueError(f"Nonfinite predicted PCA coeffs in {regime_name}")
            u_idx_b = torch.as_tensor(pos_to_u[st:sp], dtype=torch.long)
            u_coeffs.index_add_(0, u_idx_b, cb)
        u_coeffs /= torch.as_tensor(counts, dtype=torch.float32).view(u_count, 1, 1, 1)
    else:
        first_positions = [by_img[iid][0] for iid in ordered_u_ids]
        for st in range(0, u_count, int(batch_size)):
            sp = min(st + int(batch_size), u_count)
            pos_slice = torch.as_tensor(first_positions[st:sp], dtype=torch.long)
            xb = x_tokens.index_select(0, pos_slice).to(dev, dtype=torch.float32)
            cb = model.predict_pca_coeffs(xb).float().cpu()
            if not torch.isfinite(cb).all():
                raise ValueError(f"Nonfinite predicted PCA coeffs in {regime_name}")
            u_coeffs[st:sp] = cb

    # Stream chunked expansion to native [B, 1024, 16, 16] for all latent metrics + spatial ranks
    y_u_idx = y_bank.indices_for(ordered_u_ids)
    n_cells_4 = max(1, (gh // 4) * (gw // 4))
    targ_unique = np.zeros((u_count, c_dim), dtype=np.float32)
    pred_mat = np.zeros((u_count, c_dim), dtype=np.float32)
    s4_all = np.empty((u_count * n_cells_4, c_dim), dtype=np.float32)
    s16_samp = np.empty((u_count, c_dim), dtype=np.float32)

    per_img: dict[str, np.ndarray] = {
        k: np.empty(u_count, dtype=np.float64)
        for k in (
            "global_nmse",
            "spatial_nmse",
            "global_centered_cos",
            "residual_patch_cos",
            "residual_patch_cos_4x4",
            "residual_localization_2way",
            "pred_residual_rms",
            "target_spatial_rms",
            "residual_rms_ratio",
            "raw_global_rms",
            "raw_spatial_rms",
            "norm_global_rms",
            "norm_spatial_rms",
        )
    }

    q_cpu = model.out_proj.pca_basis.detach().float().cpu()
    n_pos = gh * gw
    eye_pos = torch.eye(n_pos, dtype=torch.bool).unsqueeze(0)

    for st in range(0, u_count, 64):
        sp = min(st + 64, u_count)
        d_raw = torch.einsum("bkhw,ck->bchw", u_coeffs[st:sp], q_cpu)
        gp_raw, sp_raw = decompose(d_raw)
        per_img["raw_global_rms"][st:sp] = rms(gp_raw).reshape(-1).numpy()
        per_img["raw_spatial_rms"][st:sp] = rms(sp_raw).reshape(-1).numpy()

        if apply_normalization:
            z_eval = normalize_native_delta(d_raw, y_mean, ref_g, ref_s, scale=norm_scale)
            d_eval = z_eval - y_mean
        else:
            d_eval = d_raw

        gp, sp_t = decompose(d_eval)
        per_img["norm_global_rms"][st:sp] = rms(gp).reshape(-1).numpy()
        per_img["norm_spatial_rms"][st:sp] = rms(sp_t).reshape(-1).numpy()

        yu = y_bank.gather_fp32(y_u_idx[st:sp], device="cpu")
        gt, st_t = decompose(yu - y_mean)
        targ_unique[st:sp] = gt.flatten(1).numpy()
        pred_mat[st:sp] = gp.flatten(1).numpy()

        per_img["global_nmse"][st:sp] = ((gp - gt).square() / var_g).mean(dim=(1, 2, 3)).numpy()
        per_img["spatial_nmse"][st:sp] = ((sp_t - st_t).square() / var_s).mean(dim=(1, 2, 3)).numpy()
        per_img["global_centered_cos"][st:sp] = (
            torch.nn.functional.cosine_similarity(gp.flatten(1), gt.flatten(1), dim=1, eps=1e-8).numpy()
        )
        per_img["residual_patch_cos"][st:sp] = (
            torch.nn.functional.cosine_similarity(sp_t, st_t, dim=1, eps=1e-8).mean(dim=(1, 2)).numpy()
        )
        sp4 = torch.nn.functional.avg_pool2d(sp_t, 4, 4)
        st4 = torch.nn.functional.avg_pool2d(st_t, 4, 4)
        per_img["residual_patch_cos_4x4"][st:sp] = (
            torch.nn.functional.cosine_similarity(sp4, st4, dim=1, eps=1e-8).mean(dim=(1, 2)).numpy()
        )

        sp_u = torch.nn.functional.normalize(sp_t.flatten(2), dim=1, eps=1e-8)
        st_u = torch.nn.functional.normalize(st_t.flatten(2), dim=1, eps=1e-8)
        sim = torch.bmm(sp_u.transpose(1, 2), st_u)
        diag = sim.diagonal(dim1=1, dim2=2)
        wins = (diag.unsqueeze(2) > sim).float() + 0.5 * (diag.unsqueeze(2) == sim).float()
        per_img["residual_localization_2way"][st:sp] = (
            wins.masked_fill(eye_pos, 0.0).sum(dim=(1, 2)).div(n_pos * (n_pos - 1)).numpy()
        )

        pr = rms(sp_t).reshape(-1).numpy()
        tr = rms(st_t).reshape(-1).numpy()
        per_img["pred_residual_rms"][st:sp] = pr
        per_img["target_spatial_rms"][st:sp] = tr
        per_img["residual_rms_ratio"][st:sp] = pr / np.maximum(tr, 1e-8)

        # Collect compact spatial vectors for exact effective rank / participation ratio
        s4_all[st * n_cells_4 : sp * n_cells_4] = sp4.permute(0, 2, 3, 1).reshape(-1, c_dim).numpy()
        s16_flat = sp_t.flatten(2)  # [B, C, 256]
        p_idx = torch.arange(st, sp, dtype=torch.long) % n_pos
        s16_samp[st:sp] = s16_flat[torch.arange(sp - st), :, p_idx].numpy()

    targ_unit = unit_rows(targ_unique)
    query_u_idx = np.arange(u_count, dtype=np.int64)
    ranks, _ = retrieval_ranks(pred_mat, targ_unit, query_u_idx)
    ret = retrieval_metrics_from_ranks(ranks)
    er_g = effective_rank_from_vectors(pred_mat)
    er_s4 = effective_rank_from_vectors(s4_all)
    er_s16 = effective_rank_from_vectors(s16_samp)

    summary = {k: float(v.mean()) for k, v in per_img.items()}
    summary["global_effective_rank"] = er_g["entropy_effective_rank"]
    summary["global_participation_ratio"] = er_g["participation_ratio"]
    summary["spatial_effective_rank_4x4"] = er_s4["entropy_effective_rank"]
    summary["spatial_participation_ratio_4x4"] = er_s4["participation_ratio"]
    summary["spatial_effective_rank_16x16_sample"] = er_s16["entropy_effective_rank"]
    summary["spatial_participation_ratio_16x16_sample"] = er_s16["participation_ratio"]
    summary["exact_image_retrieval"] = {
        "n_gallery": u_count,
        "n_queries": u_count,
        "top1": float(ret["top1"]),
        "top5": float(ret["top5"]),
        "top10": float(ret["top10"]),
        "mrr": float(ret["mrr"]),
        "median_rank": float(np.median(ranks)),
        "mean_rank": float(np.mean(ranks)),
        "pairwise_2way": float(pairwise_two_way(pred_mat, targ_unique)),
    }
    target_key = "averaged" if average_by_image else "first_trial"
    return {
        "regime": regime_name,
        "n_trials": n,
        "n_unique": u_count,
        target_key: summary,
    }


def single_step_latent_and_decoder_update(
    *,
    subject_affine: SubjectAffineTokenNorm,
    readout: PCABasisReconstructionReadout,
    frozen_rae: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: Any | None,
    trainable_params: Sequence[torch.nn.Parameter],
    tokens: torch.Tensor,
    active_subject_idx: int,
    target_native: torch.Tensor,
    target_rgb: torch.Tensor,
    decoder_microbatch: int = 8,
    rgb_weight: float = 0.5,
    affine_weight: float = 1e-3,
    amp_weight: float = 0.0,
    subject_weight: float = 1.0,
    infonce_temp: float = 0.07,
    norm_scale: float = 0.75,
    grad_clip: float = 1.0,
) -> dict[str, float]:
    """Execute ONE combined optimizer step per logical batch (latent + microbatch-accumulated RGB).

    Uses a single differentiable forward pass through `subject_affine` and `readout` (eliminating
    dropout/input-noise mismatch between latent and RGB objectives), accumulates exact RAE
    decoder gradients `dL_rgb / d(pred)` across `decoder_microbatch` chunks via chain rule without
    ever breaking the gradient path through `frozen_rae`, and steps the optimizer exactly once.
    """
    bs = int(len(tokens))
    if bs < 2:
        raise ValueError(f"Logical batch size must be >= 2 for contrastive loss, got {bs}")
    optimizer.zero_grad(set_to_none=True)

    tok_aff = subject_affine(tokens, int(active_subject_idx))
    pred = readout.predict_delta(tok_aff)

    # Project native target onto the readout's active PCA basis for latent & amplitude supervision
    y_mean = readout.y_mean
    q_basis = readout.out_proj.pca_basis
    y_proj = project_native_targets_onto_basis(target_native, y_mean, q_basis)
    delta_target = y_proj - y_mean

    l_gcos = centered_global_cosine_loss(pred, y_proj, y_mean)
    l_scos = spatial_patch_cosine_loss(pred, y_proj, y_mean)
    l_gnce = symmetric_global_infonce_loss(pred, y_proj, y_mean, temperature=infonce_temp)
    l_snce = symmetric_spatial_4x4_infonce_loss(pred, y_proj, y_mean, temperature=infonce_temp)
    l_latent = l_gcos + l_scos + l_gnce + l_snce

    l_amp_val = 0.0
    if float(amp_weight) > 0.0:
        gp, sp_t = decompose(pred)
        gt, st_t = decompose(delta_target)
        l_amp = component_amplitude_loss(gp, gt) + component_amplitude_loss(sp_t, st_t)
        l_latent = l_latent + float(amp_weight) * l_amp
        l_amp_val = float(l_amp.detach().item())

    l_aff = subject_affine.identity_regularization_loss(int(active_subject_idx))

    # Exact chain-rule gradient accumulation through frozen RAE decoder in microbatches
    pred_grad_accum = torch.zeros_like(pred)
    l_rgb_weighted_sum = 0.0
    ref_g = readout.ref_g
    ref_s = readout.ref_s
    for st in range(0, bs, int(decoder_microbatch)):
        sp = min(st + int(decoder_microbatch), bs)
        p_mb = pred[st:sp].detach().requires_grad_(True)
        z_mb = normalize_native_delta(p_mb, y_mean, ref_g, ref_s, scale=norm_scale)
        rgb_mb = frozen_rae.decode_raw(z_mb)
        l_rgb_mb = multiscale_rgb_l1_loss(rgb_mb, target_rgb[st:sp])
        frac = float(sp - st) / float(bs)
        (float(subject_weight) * float(rgb_weight) * frac * l_rgb_mb).backward()
        if p_mb.grad is None or not torch.isfinite(p_mb.grad).all():
            raise RuntimeError("Missing or nonfinite gradient from frozen RAE decoder into readout!")
        pred_grad_accum[st:sp] = p_mb.grad
        l_rgb_weighted_sum += float(l_rgb_mb.detach().item()) * frac

    total_scalar_loss = (
        float(subject_weight) * l_latent
        + float(affine_weight) * l_aff
        + (pred * pred_grad_accum).sum()
    )
    total_scalar_loss.backward()

    pre_clip_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, float(grad_clip)).item())
    if not math.isfinite(pre_clip_norm):
        raise RuntimeError(f"Nonfinite combined gradient norm: {pre_clip_norm}")
    post_clip_norm = float(
        math.sqrt(
            sum(
                float(p.grad.detach().float().square().sum().item())
                for p in trainable_params
                if p.grad is not None
            )
        )
    )
    optimizer.step()
    if scheduler is not None:
        scheduler.step()

    return {
        "loss_global_cos": float(l_gcos.detach().item()),
        "loss_spatial_cos": float(l_scos.detach().item()),
        "loss_global_infonce": float(l_gnce.detach().item()),
        "loss_spatial_infonce": float(l_snce.detach().item()),
        "loss_latent": float((l_gcos + l_scos + l_gnce + l_snce).detach().item()),
        "loss_rgb": float(l_rgb_weighted_sum),
        "loss_affine": float(l_aff.detach().item()),
        "loss_amp": float(l_amp_val),
        "pre_clip_grad_norm": pre_clip_norm,
        "post_clip_grad_norm": post_clip_norm,
        "clipped": 1.0 if pre_clip_norm > float(grad_clip) else 0.0,
    }


def measure_stage6_8_gradient_balance(
    *,
    subject_affine: SubjectAffineTokenNorm,
    readout: PCABasisReconstructionReadout,
    frozen_rae: Any,
    tokens: torch.Tensor,
    active_subject_idx: int,
    target_native: torch.Tensor,
    target_rgb: torch.Tensor,
    decoder_microbatch: int = 8,
    rgb_weight: float = 0.5,
    affine_weight: float = 1e-3,
    amp_weight: float = 0.0,
    infonce_temp: float = 0.07,
    norm_scale: float = 0.75,
    grad_clip: float = 1.0,
) -> dict[str, Any]:
    """Measure per-loss × per-module gradient norms & pairwise cosines via `torch.autograd.grad()`.

    Does not touch `.grad` buffers or optimizer state. Runs in eval mode (deterministic) so
    every objective shares the exact same forward graph.
    """
    was_ro_train = readout.training
    was_aff_train = subject_affine.training
    readout.eval()
    subject_affine.eval()

    try:
        module_groups: dict[str, list[torch.nn.Parameter]] = {
            "in_proj": [p for n, p in readout.named_parameters() if n.startswith(("in_norm.", "in_proj.", "ch_embed", "time_embed")) and p.requires_grad],
            "token_mixer": [p for n, p in readout.named_parameters() if n.startswith(("token_to_grid.", "global_enc.")) and p.requires_grad],
            "global_to_patches": [p for n, p in readout.named_parameters() if n.startswith(("global_to_patches.", "patch_up.", "spatial_queries")) and p.requires_grad],
            "cross_attn_blocks": [p for n, p in readout.named_parameters() if n.startswith(("blocks.", "out_norm.")) and p.requires_grad],
            "coeff_proj": [p for n, p in readout.named_parameters() if n.startswith("out_proj.") and p.requires_grad],
            "subject_affine": [subject_affine.delta_gamma[int(active_subject_idx)], subject_affine.beta_params[int(active_subject_idx)]],
        }
        all_params: list[torch.nn.Parameter] = []
        param_slices: dict[str, tuple[int, int]] = {}
        for gname, plist in module_groups.items():
            s_i = len(all_params)
            all_params.extend(plist)
            param_slices[gname] = (s_i, len(all_params))

        tok_aff = subject_affine(tokens, int(active_subject_idx))
        pred = readout.predict_delta(tok_aff)
        y_mean = readout.y_mean
        y_proj = project_native_targets_onto_basis(target_native, y_mean, readout.out_proj.pca_basis)
        delta_target = y_proj - y_mean

        losses: dict[str, torch.Tensor] = {
            "global_cos": centered_global_cosine_loss(pred, y_proj, y_mean),
            "spatial_cos": spatial_patch_cosine_loss(pred, y_proj, y_mean),
            "global_infonce": symmetric_global_infonce_loss(pred, y_proj, y_mean, temperature=infonce_temp),
            "spatial_infonce": symmetric_spatial_4x4_infonce_loss(pred, y_proj, y_mean, temperature=infonce_temp),
            "affine_reg": float(affine_weight) * subject_affine.identity_regularization_loss(int(active_subject_idx)),
        }
        if float(amp_weight) > 0.0:
            gp, sp_t = decompose(pred)
            gt, st_t = decompose(delta_target)
            losses["amplitude"] = float(amp_weight) * (
                component_amplitude_loss(gp, gt) + component_amplitude_loss(sp_t, st_t)
            )

        # Accumulate exact d(rgb_weight * L_rgb)/d(pred) across microbatches
        bs = int(len(tokens))
        pred_rgb_grad = torch.zeros_like(pred)
        for st in range(0, bs, int(decoder_microbatch)):
            sp = min(st + int(decoder_microbatch), bs)
            p_mb = pred[st:sp].detach().requires_grad_(True)
            z_mb = normalize_native_delta(p_mb, y_mean, readout.ref_g, readout.ref_s, scale=norm_scale)
            rgb_mb = frozen_rae.decode_raw(z_mb)
            l_rgb_mb = multiscale_rgb_l1_loss(rgb_mb, target_rgb[st:sp])
            frac = float(sp - st) / float(bs)
            g_mb = torch.autograd.grad(float(rgb_weight) * frac * l_rgb_mb, p_mb, retain_graph=False)[0]
            pred_rgb_grad[st:sp] = g_mb
        losses["rgb_reconstruction"] = (pred * pred_rgb_grad).sum()

        flat_grads: dict[str, torch.Tensor] = {}
        norms_by_loss_module: dict[str, dict[str, float]] = {}
        loss_names = list(losses.keys())
        for idx_l, lname in enumerate(loss_names):
            grads = torch.autograd.grad(
                losses[lname],
                all_params,
                retain_graph=(idx_l < len(loss_names) - 1),
                allow_unused=True,
            )
            flat_parts = [
                (g.detach().float().reshape(-1) if g is not None else torch.zeros(p.numel(), device=p.device, dtype=torch.float32))
                for g, p in zip(grads, all_params)
            ]
            flat_grads[lname] = torch.cat(flat_parts, dim=0)
            mod_norms: dict[str, float] = {}
            for gname, (s_i, e_i) in param_slices.items():
                gn = float(torch.cat(flat_parts[s_i:e_i], dim=0).norm(2).item()) if e_i > s_i else 0.0
                mod_norms[gname] = gn
            mod_norms["total"] = float(flat_grads[lname].norm(2).item())
            norms_by_loss_module[lname] = mod_norms

        combined_vec = sum(flat_grads.values())
        pre_clip_total = float(combined_vec.norm(2).item())
        post_clip_total = min(pre_clip_total, float(grad_clip))

        # Combined latent vector vs RGB reconstruction cosine similarity
        latent_sum = (
            flat_grads["global_cos"]
            + flat_grads["spatial_cos"]
            + flat_grads["global_infonce"]
            + flat_grads["spatial_infonce"]
        )
        rgb_vec = flat_grads["rgb_reconstruction"]

        def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
            na = float(a.norm(2).item())
            nb = float(b.norm(2).item())
            if na <= 1e-12 or nb <= 1e-12:
                return 0.0
            return float(torch.dot(a, b).item() / (na * nb))

        pairwise_cos_with_rgb = {
            "latent_total": _cos(rgb_vec, latent_sum),
            "global_cos": _cos(rgb_vec, flat_grads["global_cos"]),
            "spatial_cos": _cos(rgb_vec, flat_grads["spatial_cos"]),
            "global_infonce": _cos(rgb_vec, flat_grads["global_infonce"]),
            "spatial_infonce": _cos(rgb_vec, flat_grads["spatial_infonce"]),
        }
        return {
            "norms_by_loss_and_module": norms_by_loss_module,
            "combined_pre_clip_norm": pre_clip_total,
            "combined_post_clip_norm": post_clip_total,
            "would_clip": bool(pre_clip_total > float(grad_clip)),
            "pairwise_cosine_with_rgb": pairwise_cos_with_rgb,
        }
    finally:
        readout.train(was_ro_train)
        subject_affine.train(was_aff_train)


