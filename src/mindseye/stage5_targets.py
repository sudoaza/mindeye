"""Stage 5 visual supervision targets: Meta-native DINOv2-Large vs DINOv2-Large RAE.

Exact Meta-native target from `facebookresearch/neuroai@830d162108cb1220c4efaedae7d8bab268b3dff9`:
- Model: `facebook/dinov2-large` (`Dinov2Model`)
- Processor: `AutoImageProcessor.from_pretrained("facebook/dinov2-large", do_rescale=False)`
  applied to `torchvision.transforms.ToTensor()` float `[0, 1]` RGB images
- Intermediate layer fraction `0.6667`: `round(0.6667 * (len(hidden_states) - 1))`
  = `round(0.6667 * 24) = 16` (`hidden_states[16]`, output of transformer block 16)
- Token aggregation: `mean` across all 257 tokens (CLS + 256 patches) -> 1024-d float32
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from safetensors.numpy import load_file, save_file

from mindseye.cache import atomic_path, digest
from mindseye.generation.rae_backend import read_stimulus

META_DINOV2_MODEL = "facebook/dinov2-large"
META_DINOV2_LAYER_FRACTION = 0.6667
META_DINOV2_TOKEN_AGG = "mean"


def resolve_layer_index(n_hidden_states: int, layer_fraction: float = META_DINOV2_LAYER_FRACTION) -> int:
    """Exact port of `HuggingFaceMixin._aggregate_layers` index formula."""
    if n_hidden_states < 2:
        raise ValueError(f"Expected >=2 hidden states, got {n_hidden_states}")
    return int(round(layer_fraction * (n_hidden_states - 1)))


def extract_meta_dinov2_targets(
    image_map: dict[str, str],
    image_ids: Sequence[str],
    cache_dir: Path,
    *,
    device: str = "cuda",
    batch_size: int = 64,
    model_name: str = META_DINOV2_MODEL,
    layer_fraction: float = META_DINOV2_LAYER_FRACTION,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Extract (or load cached) Meta-native DINOv2-Large layer-0.6667 mean-token targets."""
    from torchvision import transforms
    from transformers import AutoImageProcessor, Dinov2Model

    ordered = sorted(set(image_ids))
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = digest(
        {
            "kind": "meta_dinov2_target",
            "model_name": model_name,
            "layer_fraction": layer_fraction,
            "token_aggregation": META_DINOV2_TOKEN_AGG,
            "do_rescale": False,
            "n_images": len(ordered),
            "image_ids_digest": digest(ordered),
        }
    )
    st_path = cache_dir / f"meta_dinov2_{key}.safetensors"
    meta_path = cache_dir / f"meta_dinov2_{key}.json"
    if st_path.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text())
        if meta.get("image_ids") == ordered:
            arr = load_file(str(st_path))["features"]
            return {k: arr[i] for i, k in enumerate(ordered)}, meta

    # Reuse any verified superset cache (e.g. full 16,540 THINGS archive) with exact contract match
    ordered_set = set(ordered)
    for existing_meta_path in sorted(cache_dir.glob("meta_dinov2_*.json")):
        try:
            existing_meta = json.loads(existing_meta_path.read_text())
        except Exception:
            continue
        if (
            existing_meta.get("model_name") == model_name
            and existing_meta.get("layer_fraction") == layer_fraction
            and existing_meta.get("token_aggregation") == META_DINOV2_TOKEN_AGG
            and ordered_set.issubset(set(existing_meta.get("image_ids", ())))
        ):
            existing_st = Path(existing_meta["cache_file"])
            if existing_st.is_file():
                arr = load_file(str(existing_st))["features"]
                pos = {iid: idx for idx, iid in enumerate(existing_meta["image_ids"])}
                return {k: arr[pos[k]] for k in ordered}, existing_meta

    dev = torch.device(device)
    processor = AutoImageProcessor.from_pretrained(model_name, do_rescale=False)
    model = Dinov2Model.from_pretrained(model_name).to(dev).eval()
    to_tensor = transforms.ToTensor()

    feats = []
    layer_idx: int | None = None
    n_hidden: int | None = None
    n_tokens: int | None = None
    with torch.inference_mode():
        for start in range(0, len(ordered), batch_size):
            batch_ids = ordered[start : start + batch_size]
            tensors = [to_tensor(read_stimulus(Path(image_map[iid]))[0].convert("RGB")) for iid in batch_ids]
            inputs = processor(images=[t.float() for t in tensors], return_tensors="pt")
            pv = inputs["pixel_values"]
            if pv.isnan().any():
                pv = pv.nan_to_num(0.0).float()
            inputs["pixel_values"] = pv.to(dev)
            out = model(**inputs, output_hidden_states=True)
            states = out.hidden_states
            if states is None:
                raise RuntimeError(f"{model_name} returned hidden_states=None")
            if layer_idx is None:
                n_hidden = len(states)
                layer_idx = resolve_layer_index(n_hidden, layer_fraction)
                n_tokens = int(states[layer_idx].shape[1])
            # Mean over all tokens (CLS + patches), matching HuggingFaceMixin._aggregate_tokens
            pooled = states[layer_idx].mean(dim=1).float().cpu().numpy()
            feats.append(pooled)
            if (start // batch_size) % 25 == 0:
                print(f"[meta-dinov2] {min(start + batch_size, len(ordered))}/{len(ordered)}", flush=True)

    arr = np.ascontiguousarray(np.concatenate(feats, axis=0), dtype=np.float32)
    meta = {
        "target_kind": "meta_dinov2_l06667_mean",
        "model_name": model_name,
        "layer_fraction": layer_fraction,
        "resolved_layer_index": layer_idx,
        "n_hidden_states": n_hidden,
        "n_tokens_averaged": n_tokens,
        "token_aggregation": META_DINOV2_TOKEN_AGG,
        "dim": int(arr.shape[1]),
        "n_images": len(ordered),
        "image_ids": ordered,
        "cache_file": str(st_path),
    }
    with atomic_path(st_path) as tmp:
        save_file({"features": arr}, str(tmp))
    with atomic_path(meta_path) as tmp:
        tmp.write_text(json.dumps(meta, indent=2) + "\n")
    return {k: arr[i] for i, k in enumerate(ordered)}, meta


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
