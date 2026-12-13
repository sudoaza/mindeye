"""Stage 5 visual supervision targets with content-hash & checkpoint-revision integrity.

Exact Meta-native target from `facebookresearch/neuroai@830d162108cb1220c4efaedae7d8bab268b3dff9`:
- Model: `facebook/dinov2-large` (`Dinov2Model`)
- Processor: `AutoImageProcessor.from_pretrained("facebook/dinov2-large", do_rescale=False)`
  applied to `torchvision.transforms.ToTensor()` float `[0, 1]` RGB images
- Intermediate layer fraction `0.6667`: `round(0.6667 * (len(hidden_states) - 1))`
  = `round(0.6667 * 24) = 16` (`hidden_states[16]`, output of transformer block 16)
- Global semantic target: `mean` across all 257 tokens (CLS + 256 patches) -> 1024-d float32
- Optional coarse spatial targets (P4): `hidden_states[16][:, 1:, :]` (excluding CLS),
  reshaped `(16, 16, 1024)` and average-pooled to `2x2` `(4, 1024)` and `4x4` `(16, 1024)`.

Cache integrity contract (P0.4):
- Every cached bank records per-image `stimulus_sha256`, immutable HF `model_revision`,
  `processor_config`, `extraction_version`, and on-disk `tensor_sha256` (`sha256_file`).
- Both exact-key hits and superset-cache hits verify `tensor_sha256` and every requested
  image's current on-disk `stimulus_sha256` before returning cached tensors.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.numpy import load_file, save_file

from mindseye.cache import atomic_path, digest, sha256_file
from mindseye.generation.rae_backend import read_stimulus

META_DINOV2_MODEL = "facebook/dinov2-large"
META_DINOV2_LAYER_FRACTION = 0.6667
META_DINOV2_TOKEN_AGG = "mean"
META_DINOV2_EXTRACTION_VERSION = "stage5_meta_dinov2_v2"


def resolve_layer_index(n_hidden_states: int, layer_fraction: float = META_DINOV2_LAYER_FRACTION) -> int:
    """Exact port of `HuggingFaceMixin._aggregate_layers` index formula."""
    if n_hidden_states < 2:
        raise ValueError(f"Expected >=2 hidden states, got {n_hidden_states}")
    return int(round(layer_fraction * (n_hidden_states - 1)))


def _resolve_hf_revision(model_name: str, explicit_revision: str | None) -> str:
    """Return an immutable commit hash for a HuggingFace model repo."""
    if explicit_revision is not None and len(explicit_revision) >= 7:
        return explicit_revision
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(model_name, revision=explicit_revision)
        if info.sha:
            return str(info.sha)
    except Exception:
        pass
    # Fallback to local HF cache refs/main snapshot hash if offline
    try:
        from huggingface_hub import snapshot_download

        local_dir = Path(snapshot_download(model_name, local_files_only=True))
        if local_dir.parent.name == "snapshots" and len(local_dir.name) >= 7:
            return local_dir.name
    except Exception:
        pass
    return explicit_revision or "unresolved"


def _processor_fingerprint(processor: Any) -> dict[str, Any]:
    """Extract deterministic processor configuration fields."""
    cfg = processor.to_dict() if hasattr(processor, "to_dict") else {}
    keep = ("size", "crop_size", "do_resize", "do_center_crop", "do_rescale", "do_normalize", "image_mean", "image_std")
    return {k: cfg[k] for k in keep if k in cfg}


def _compute_stimulus_hashes(image_map: dict[str, str], ordered: Sequence[str]) -> dict[str, str]:
    return {iid: sha256_file(Path(image_map[iid])) for iid in ordered}


def _verify_cached_meta(
    meta: dict[str, Any],
    st_path: Path,
    *,
    ordered: Sequence[str],
    stim_hashes: dict[str, str],
    model_name: str,
    model_revision: str | None,
    layer_fraction: float,
    require_spatial: bool = False,
) -> bool:
    """Verify full content-hash, revision, extraction version, and tensor checksum."""
    if not st_path.is_file():
        return False
    if meta.get("extraction_version") != META_DINOV2_EXTRACTION_VERSION:
        return False
    if meta.get("model_name") != model_name:
        return False
    if model_revision is not None and meta.get("model_revision") != model_revision:
        return False
    if meta.get("layer_fraction") != layer_fraction:
        return False
    if meta.get("token_aggregation") != META_DINOV2_TOKEN_AGG:
        return False
    if require_spatial and not meta.get("has_spatial_grids", False):
        return False
    expected_sha = meta.get("tensor_sha256")
    if not expected_sha or sha256_file(st_path) != expected_sha:
        return False
    cached_hashes = meta.get("stimulus_sha256")
    if not isinstance(cached_hashes, dict):
        return False
    for iid in ordered:
        if cached_hashes.get(iid) != stim_hashes[iid]:
            return False
    return True


def pool_patch_grid(patch_tokens: torch.Tensor, grid_size: int) -> torch.Tensor:
    """Pool ViT patch tokens `(B, 256, D)` (CLS excluded) into `(B, grid_size*grid_size, D)`."""
    b, n_patches, d = patch_tokens.shape
    side = int(round(n_patches**0.5))
    if side * side != n_patches or side % grid_size != 0:
        raise ValueError(f"Cannot pool {n_patches} patches into {grid_size}x{grid_size}")
    spatial = patch_tokens.transpose(1, 2).reshape(b, d, side, side)
    pooled = F.adaptive_avg_pool2d(spatial, (grid_size, grid_size))
    return pooled.flatten(2).transpose(1, 2).contiguous()


def extract_meta_dinov2_targets(
    image_map: dict[str, str],
    image_ids: Sequence[str],
    cache_dir: Path,
    *,
    device: str = "cuda",
    batch_size: int = 64,
    model_name: str = META_DINOV2_MODEL,
    model_revision: str | None = None,
    layer_fraction: float = META_DINOV2_LAYER_FRACTION,
    include_spatial: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Extract (or load integrity-verified cached) Meta-native DINOv2-Large layer-0.6667 targets.

    When `include_spatial=True`, also caches and exposes `spatial_2x2` `(N, 4, 1024)` and
    `spatial_4x4` `(N, 16, 1024)` derived from `hidden_states[16][:, 1:, :]` (CLS excluded)
    in the same safetensors bank.
    """
    from torchvision import transforms
    from transformers import AutoImageProcessor, Dinov2Model

    ordered = sorted(set(image_ids))
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    stim_hashes = _compute_stimulus_hashes(image_map, ordered)
    resolved_rev = _resolve_hf_revision(model_name, model_revision)

    # Check exact or verified superset cache before loading the vision backbone
    for existing_meta_path in sorted(cache_dir.glob("meta_dinov2_*.json")):
        try:
            existing_meta = json.loads(existing_meta_path.read_text())
        except Exception:
            continue
        existing_st = Path(existing_meta.get("cache_file", ""))
        if not existing_st.is_file():
            existing_st = existing_meta_path.with_suffix(".safetensors")
        if _verify_cached_meta(
            existing_meta,
            existing_st,
            ordered=ordered,
            stim_hashes=stim_hashes,
            model_name=model_name,
            model_revision=resolved_rev if resolved_rev != "unresolved" else None,
            layer_fraction=layer_fraction,
            require_spatial=include_spatial,
        ):
            tensors = load_file(str(existing_st))
            arr = tensors["features"]
            pos = {iid: idx for idx, iid in enumerate(existing_meta["image_ids"])}
            out = {k: arr[pos[k]] for k in ordered}
            if include_spatial:
                existing_meta = dict(existing_meta)
                existing_meta["_spatial_2x2"] = {k: tensors["spatial_2x2"][pos[k]] for k in ordered}
                existing_meta["_spatial_4x4"] = {k: tensors["spatial_4x4"][pos[k]] for k in ordered}
            return out, existing_meta

    dev = torch.device(device)
    load_kw = {"revision": resolved_rev} if resolved_rev != "unresolved" else {}
    processor = AutoImageProcessor.from_pretrained(model_name, do_rescale=False, **load_kw)
    proc_fp = _processor_fingerprint(processor)
    model = Dinov2Model.from_pretrained(model_name, **load_kw).to(dev).eval()
    to_tensor = transforms.ToTensor()

    key = digest(
        {
            "kind": "meta_dinov2_target",
            "extraction_version": META_DINOV2_EXTRACTION_VERSION,
            "model_name": model_name,
            "model_revision": resolved_rev,
            "processor_config": proc_fp,
            "layer_fraction": layer_fraction,
            "token_aggregation": META_DINOV2_TOKEN_AGG,
            "has_spatial_grids": True,
            "n_images": len(ordered),
            "stimulus_sha256_digest": digest(stim_hashes),
        }
    )
    st_path = cache_dir / f"meta_dinov2_{key}.safetensors"
    meta_path = cache_dir / f"meta_dinov2_{key}.json"

    feats = []
    sp2_list = []
    sp4_list = []
    layer_idx: int | None = None
    n_hidden: int | None = None
    n_tokens: int | None = None
    with torch.inference_mode():
        for start in range(0, len(ordered), batch_size):
            batch_ids = ordered[start : start + batch_size]
            tensors_in = [to_tensor(read_stimulus(Path(image_map[iid]))[0].convert("RGB")) for iid in batch_ids]
            inputs = processor(images=[t.float() for t in tensors_in], return_tensors="pt")
            pv = inputs["pixel_values"]
            if pv.isnan().any():
                pv = pv.nan_to_num(0.0).float()
            inputs["pixel_values"] = pv.to(dev)
            out_m = model(**inputs, output_hidden_states=True)
            states = out_m.hidden_states
            if states is None:
                raise RuntimeError(f"{model_name} returned hidden_states=None")
            if layer_idx is None:
                n_hidden = len(states)
                layer_idx = resolve_layer_index(n_hidden, layer_fraction)
                n_tokens = int(states[layer_idx].shape[1])
            h = states[layer_idx].float()
            # Global semantic target: mean over all 257 tokens (CLS + 256 patches)
            feats.append(h.mean(dim=1).cpu().numpy())
            # Spatial patch grids (CLS excluded: h[:, 1:, :])
            patches = h[:, 1:, :]
            sp2_list.append(pool_patch_grid(patches, 2).cpu().numpy().astype(np.float16))
            sp4_list.append(pool_patch_grid(patches, 4).cpu().numpy().astype(np.float16))
            if (start // batch_size) % 25 == 0:
                print(f"[meta-dinov2] {min(start + batch_size, len(ordered))}/{len(ordered)}", flush=True)

    arr = np.ascontiguousarray(np.concatenate(feats, axis=0), dtype=np.float32)
    sp2 = np.ascontiguousarray(np.concatenate(sp2_list, axis=0), dtype=np.float16)
    sp4 = np.ascontiguousarray(np.concatenate(sp4_list, axis=0), dtype=np.float16)

    with atomic_path(st_path) as tmp:
        save_file({"features": arr, "spatial_2x2": sp2, "spatial_4x4": sp4}, str(tmp))
    tensor_sha = sha256_file(st_path)

    meta: dict[str, Any] = {
        "target_kind": "meta_dinov2_l06667_mean",
        "extraction_version": META_DINOV2_EXTRACTION_VERSION,
        "model_name": model_name,
        "model_revision": resolved_rev,
        "processor_config": proc_fp,
        "layer_fraction": layer_fraction,
        "resolved_layer_index": layer_idx,
        "n_hidden_states": n_hidden,
        "n_tokens_averaged": n_tokens,
        "token_aggregation": META_DINOV2_TOKEN_AGG,
        "has_spatial_grids": True,
        "spatial_grids": {"2x2": list(sp2.shape[1:]), "4x4": list(sp4.shape[1:])},
        "dim": int(arr.shape[1]),
        "n_images": len(ordered),
        "image_ids": ordered,
        "stimulus_sha256": stim_hashes,
        "tensor_sha256": tensor_sha,
        "cache_file": str(st_path),
    }
    with atomic_path(meta_path) as tmp:
        tmp.write_text(json.dumps(meta, indent=2) + "\n")

    out_map = {k: arr[i] for i, k in enumerate(ordered)}
    if include_spatial:
        meta = dict(meta)
        meta["_spatial_2x2"] = {k: sp2[i] for i, k in enumerate(ordered)}
        meta["_spatial_4x4"] = {k: sp4[i] for i, k in enumerate(ordered)}
    return out_map, meta


def load_rae_large_targets(
    image_map: dict[str, str],
    image_ids: Sequence[str],
    cache_dir: Path,
    *,
    device: str = "cuda",
    batch_size: int = 32,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Reuse existing DINOv2-Large RAE global pooled visual target bank."""
    from scripts.benchmark_things_ubm import visual_targets

    ordered = sorted(set(image_ids))
    paths = {iid: image_map[iid] for iid in ordered}
    ids, targets_dict, contract, stim_digest = visual_targets(
        paths, features_cache=cache_dir, batch_size=batch_size
    )
    arr = targets_dict["large"].numpy().astype(np.float32)
    return {iid: arr[i] for i, iid in enumerate(ids)}, {
        "target_kind": "rae_dinov2_large_pooled",
        "dim": int(arr.shape[1]),
        "n_images": len(ids),
        "rae_contract": contract,
        "stimulus_sha256_digest": stim_digest,
    }
