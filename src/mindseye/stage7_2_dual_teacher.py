"""Stage 7.2 — Dual-teacher CLIP ViT-H auxiliary alignment on the shared EEG AttentivePool.

Keeps Stage 7.1's DINOv2-Base L06 → ridge mapper → frozen DiT/RAE path unchanged and
attaches a third linear head (`clip_vith_proj`: 768 → 1024) trained against CLIP ViT-H-14
image embeds (ATM `atm-train.pt`, with digest-gated gap fill via `encode_clip_vith`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mindseye.cache import digest, sha256_file, write_json
from mindseye.stage6_1_dino import BoundFeatureBank

STAGE7_2_CLIP_DIM = 1024
STAGE7_2_DEFAULT_LAMBDA = 0.25
STAGE7_2_LAMBDA_SWEEP: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5)

CLIP_VITH_FINGERPRINT: dict[str, Any] = {
    "model_id": "h94/IP-Adapter",
    "subfolder": "models/image_encoder",
    "architecture": "CLIPVisionModelWithProjection_ViT-H-14",
    "crop_size": 224,
    "output": "raw_image_embeds_1024",
    "version": "stage7_2_clip_vith_v1",
    "atm_source": "atm-train.pt img_features (zero-based tot_img_number - 1)",
}


def stim_train_index(image_id: str) -> int | None:
    """Map `stim-trainNNNNN` → zero-based ATM row index, else None."""
    s = str(image_id)
    if not s.startswith("stim-train"):
        return None
    try:
        n = int(s[len("stim-train") :])
    except ValueError:
        return None
    if n < 1 or n > 16540:
        return None
    return n - 1


def load_atm_clip_index(atm_train_pt: Path) -> dict[str, Any]:
    """Load ATM CLIP ViT-H bank keyed by Stage 7.1-style `stim-train#####` IDs."""
    path = Path(atm_train_pt)
    data = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(data, dict) or "img_features" not in data:
        raise ValueError(f"Unexpected ATM bank at {path}: missing img_features")
    feats = data["img_features"].float().numpy().astype(np.float32)
    if feats.ndim != 2 or feats.shape[1] != STAGE7_2_CLIP_DIM or feats.shape[0] != 16540:
        raise ValueError(f"Unexpected ATM img_features shape {feats.shape}, expected (16540, 1024)")
    image_ids = [f"stim-train{i:05d}" for i in range(1, 16541)]
    return {
        "image_ids": image_ids,
        "features": feats,
        "id_to_idx": {iid: i for i, iid in enumerate(image_ids)},
        "atm_sha256": sha256_file(path),
        "path": str(path),
    }


def audit_clip_bank_coverage(
    required_ids: Sequence[str],
    available_ids: Sequence[str] | set[str],
) -> dict[str, Any]:
    """Coverage audit of CLIP bank IDs vs Stage 7.1 split / cohort IDs."""
    req = [str(i) for i in required_ids]
    avail = set(str(i) for i in available_ids)
    missing = sorted(set(req) - avail)
    present = sorted(set(req) & avail)
    return {
        "n_required": len(req),
        "n_unique_required": len(set(req)),
        "n_present": len(present),
        "n_missing": len(missing),
        "missing_ids": missing[:64],
        "missing_ids_digest": digest(missing) if missing else None,
        "coverage_frac": float(len(present) / max(1, len(set(req)))),
    }


def build_or_load_stage72_clip_bank(
    *,
    required_image_ids: Sequence[str],
    atm_train_pt: Path,
    cache_dir: Path,
    image_paths: Mapping[str, str | Path] | None = None,
    source_hashes: Mapping[str, str] | None = None,
    encode_fn: Any | None = None,
    device: torch.device | str = "cpu",
    batch_size: int = 64,
) -> BoundFeatureBank:
    """Digest-gated CLIP ViT-H bank from ATM, filling gaps once via `encode_fn` / `encode_clip_vith`.

    `encode_fn`, when provided, maps `list[PIL.Image] -> Tensor[N, 1024]` (CPU float).
    Gaps without an encoder raise with the missing ID list.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    ordered_ids = sorted(set(str(i) for i in required_image_ids))
    atm = load_atm_clip_index(atm_train_pt)
    fp = {
        **CLIP_VITH_FINGERPRINT,
        "required_ids_digest": digest(ordered_ids),
        "n_required": len(ordered_ids),
        "atm_sha256": atm["atm_sha256"],
    }
    name = "stage7_2_clip_vith"
    manifest_path = cache_dir / f"{name}_manifest.json"

    hashes = dict(source_hashes or {})
    for iid in ordered_ids:
        if iid not in hashes:
            # Stable placeholder when image hashes are deferred (smoke / ATM-only path).
            hashes[iid] = digest({"image_id": iid, "atm": atm["atm_sha256"]})

    if manifest_path.is_file():
        try:
            bank = BoundFeatureBank.load(
                manifest_path,
                expected_image_ids=ordered_ids,
                expected_fingerprint={k: fp[k] for k in ("version", "architecture", "atm_sha256", "required_ids_digest")},
            )
            return bank
        except ValueError:
            pass  # rebuild on fingerprint / ID mismatch

    feats = np.zeros((len(ordered_ids), STAGE7_2_CLIP_DIM), dtype=np.float32)
    from_atm: list[str] = []
    missing: list[str] = []
    for i, iid in enumerate(ordered_ids):
        idx = atm["id_to_idx"].get(iid)
        if idx is not None:
            feats[i] = atm["features"][idx]
            from_atm.append(iid)
        else:
            missing.append(iid)

    if missing:
        if encode_fn is None:
            raise ValueError(
                f"CLIP bank missing {len(missing)} IDs not in ATM (e.g. {missing[:5]}); "
                "pass encode_fn / image_paths to fill gaps"
            )
        if image_paths is None:
            raise ValueError("image_paths required to fill CLIP bank gaps")
        from PIL import Image

        filled: list[np.ndarray] = []
        for start in range(0, len(missing), int(batch_size)):
            batch_ids = missing[start : start + int(batch_size)]
            ims = []
            for iid in batch_ids:
                p = Path(image_paths[iid])
                ims.append(Image.open(p).convert("RGB"))
            emb = encode_fn(ims)
            if isinstance(emb, torch.Tensor):
                emb = emb.detach().float().cpu().numpy()
            emb = np.asarray(emb, dtype=np.float32)
            if emb.shape != (len(batch_ids), STAGE7_2_CLIP_DIM):
                raise ValueError(f"encode_fn returned shape {emb.shape}, expected ({len(batch_ids)}, 1024)")
            filled.append(emb)
        filled_arr = np.concatenate(filled, axis=0) if filled else np.zeros((0, STAGE7_2_CLIP_DIM), dtype=np.float32)
        miss_pos = {iid: j for j, iid in enumerate(missing)}
        for i, iid in enumerate(ordered_ids):
            if iid in miss_pos:
                feats[i] = filled_arr[miss_pos[iid]]

    bank = BoundFeatureBank(
        image_ids=ordered_ids,
        features=feats,
        source_hashes=hashes,
        extraction_fingerprint=fp,
    )
    bank.save(cache_dir, name)
    coverage = audit_clip_bank_coverage(ordered_ids, ordered_ids)
    coverage.update(
        {
            "n_from_atm": len(from_atm),
            "n_filled_encode": len(missing),
            "atm_sha256": atm["atm_sha256"],
        }
    )
    write_json(cache_dir / "coverage_audit.json", coverage)
    return BoundFeatureBank.load(
        manifest_path,
        expected_image_ids=ordered_ids,
        expected_fingerprint={k: fp[k] for k in ("version", "architecture", "atm_sha256", "required_ids_digest")},
    )


def clip_vith_aux_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    clip_loss: nn.Module,
    *,
    lambda_cosine: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Meta `ClipLoss` + small cosine term against standardized (or unit-norm) CLIP targets."""
    p = pred.float()
    t = target.float()
    l_ctr = clip_loss(p, t)
    l_cos = (1.0 - F.cosine_similarity(p, t, dim=-1, eps=1e-8)).mean()
    loss = l_ctr + float(lambda_cosine) * l_cos
    return loss, {
        "clip_vith_contrastive": float(l_ctr.detach().item()),
        "clip_vith_cosine": float(l_cos.detach().item()),
    }


def decide_clip_aux_adoption(
    *,
    lambda0_clip_pairwise: float,
    lambda_lock_clip_pairwise: float,
    lambda0_recon_convnext: float,
    lambda_lock_recon_convnext: float,
    drop_tol_pts: float = 1.0,
) -> dict[str, Any]:
    """Adopt aux if CLIP retrieval improves and DINO recon ConvNeXt 2-way does not drop by >1 pt."""
    clip_delta = float(lambda_lock_clip_pairwise) - float(lambda0_clip_pairwise)
    recon_delta_pts = 100.0 * (float(lambda_lock_recon_convnext) - float(lambda0_recon_convnext))
    adopt = bool(clip_delta > 0.0 and recon_delta_pts >= -float(drop_tol_pts))
    return {
        "adopt_clip_aux": adopt,
        "clip_pairwise_delta": clip_delta,
        "recon_convnext_delta_pts": recon_delta_pts,
        "drop_tol_pts": float(drop_tol_pts),
        "rule": "adopt if CLIP pair↑ and ConvNeXt 2-way drop ≤ 1 pt (train macro, first-trial locked)",
    }
