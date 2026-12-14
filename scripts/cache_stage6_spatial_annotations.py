#!/usr/bin/env python3
"""Cache explicit 4x4 spatial visual-property annotations for THINGS-EEG2 stimulus images.

Training-only annotation tool (NEVER required during EEG inference):
1. Deterministic 4x4 appearance maps aligned 1:1 with DINOv2-Large (`Resize(256) -> CenterCrop(224)`):
   luminance (1), color_rgb (3), contrast (1), edge_density (1), edge_orientation (2) = 8 ch/cell.
2. Pretrained spatial category & foreground 4x4 occupancy maps + explicit reliable-negative vs
   uncertain validity masks:
   - `human`, `animal`, `foreground`: pixel-exact masks from `MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT`
   - `face`: zero-shot face boxes from `google/owlvit-base-patch32` ("a human face")
3. Audits category prevalence and normalized spatial entropy across the dataset and binds every
   cached tensor to image SHA-256 hashes, model revisions, and spatial transform metadata.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from safetensors.torch import save_file

from mindseye.cache import atomic_path
from mindseye.datasets.recordings import RecordingManifest
from mindseye.generation.rae_backend import read_stimulus
from mindseye.stage6_revised_spatial import (
    APPEARANCE_FAMILIES,
    CATEGORY_NAMES,
    DINOV2_SPATIAL_TRANSFORM_META,
    N_APPEARANCE_CHANNELS,
    N_CATEGORY_CHANNELS,
    audit_category_annotations,
    extract_appearance_4x4,
    preprocess_image_for_dinov2_grid,
)

# COCO 91-class IDs for MaskRCNN_ResNet50_FPN_V2
COCO_PERSON_ID = 1
COCO_ANIMAL_IDS = frozenset({16, 17, 18, 19, 20, 21, 22, 23, 24, 25})  # bird..giraffe


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cache explicit 4x4 spatial annotations for THINGS images")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--face-model", type=str, default="google/owlvit-base-patch32")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--max-images", type=int, default=0, help="0 = all images (for smoke test use >0)")
    return p.parse_args()


def _pool_mask_to_4x4(mask_hw: np.ndarray) -> np.ndarray:
    """Average-pool a `(224, 224)` float mask in `[0, 1]` into `(16,)` 4x4 cell occupancy."""
    t = torch.from_numpy(mask_hw.astype(np.float32))[None, None, :, :]
    pooled = F.avg_pool2d(t, kernel_size=56, stride=56)
    return pooled.reshape(16).numpy().astype(np.float32)


def _boxes_to_4x4_mask(boxes_xyxy: np.ndarray, size: int = 224) -> np.ndarray:
    """Rasterize normalized or pixel `[x0, y0, x1, y1]` boxes onto `(224, 224)` then pool to `(16,)`."""
    canvas = np.zeros((size, size), dtype=np.float32)
    for box in boxes_xyxy:
        x0, y0, x1, y1 = [int(round(float(v))) for v in box]
        x0 = max(0, min(size, x0))
        x1 = max(0, min(size, x1))
        y0 = max(0, min(size, y0))
        y1 = max(0, min(size, y1))
        if x1 > x0 and y1 > y0:
            canvas[y0:y1, x0:x1] = 1.0
    return _pool_mask_to_4x4(canvas)


@torch.no_grad()
def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest = RecordingManifest.read(args.manifest)
    image_map: dict[str, str] = {}
    for tr in manifest.trials:
        if tr.image_id is not None and tr.image_path is not None:
            image_map.setdefault(tr.image_id, tr.image_path)
    image_ids = sorted(image_map)
    if args.max_images > 0:
        image_ids = image_ids[: args.max_images]
    n_imgs = len(image_ids)
    print(f"[S6-Annot] Annotating {n_imgs} stimulus images on {device}...", flush=True)

    # 1. Load pretrained MaskRCNN (pixel masks for human, animal, foreground)
    weights = torchvision.models.detection.MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    maskrcnn = torchvision.models.detection.maskrcnn_resnet50_fpn_v2(weights=weights).to(device).eval()

    # 2. Load pretrained OwlViT zero-shot detector for faces
    from transformers import OwlViTForObjectDetection, OwlViTProcessor

    face_proc = OwlViTProcessor.from_pretrained(args.face_model)
    face_model = OwlViTForObjectDetection.from_pretrained(args.face_model).to(device).eval()
    face_revision = getattr(face_model.config, "_commit_hash", "default")
    face_queries = [["a human face", "a person's face"]]

    # Thresholds separating positive, uncertain (masked out), and reliable negative
    HIGH_MRCNN = 0.65
    LOW_MRCNN = 0.20
    HIGH_FG = 0.50
    LOW_FG = 0.15
    HIGH_FACE = 0.18
    LOW_FACE = 0.07

    appearance_all = np.zeros((n_imgs, 16, N_APPEARANCE_CHANNELS), dtype=np.float32)
    cat_targets = np.zeros((n_imgs, 16, N_CATEGORY_CHANNELS), dtype=np.float32)
    cat_valid = np.ones((n_imgs, 16, N_CATEGORY_CHANNELS), dtype=np.float32)
    image_sha256: dict[str, str] = {}

    bs = int(args.batch_size)
    for start in range(0, n_imgs, bs):
        batch_ids = image_ids[start : start + bs]
        pil_crops: list[Image.Image] = []
        mrcnn_tensors: list[torch.Tensor] = []

        for offset, iid in enumerate(batch_ids):
            idx = start + offset
            p = Path(image_map[iid])
            im_raw, _ = read_stimulus(p)
            crop = preprocess_image_for_dinov2_grid(im_raw)
            pil_crops.append(crop)

            # Deterministic hash of the exact 224x224 stimulus raster used for annotations
            arr_u8 = np.asarray(crop, dtype=np.uint8)
            image_sha256[iid] = hashlib.sha256(arr_u8.tobytes()).hexdigest()[:16]

            # Deterministic 4x4 appearance targets
            appearance_all[idx] = extract_appearance_4x4(im_raw)

            # MaskRCNN input tensor (3, 224, 224) float32 in [0, 1]
            t_im = torch.from_numpy(arr_u8.astype(np.float32) / 255.0).permute(2, 0, 1).to(device)
            mrcnn_tensors.append(t_im)

        # Run MaskRCNN batch
        mr_outs = maskrcnn(mrcnn_tensors)

        # Run OwlViT face detector batch
        owl_inputs = face_proc(
            text=face_queries * len(pil_crops),
            images=pil_crops,
            return_tensors="pt",
        ).to(device)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            owl_out = face_model(**owl_inputs)
        target_sizes = torch.tensor([[224, 224]] * len(pil_crops), device=device)
        post_fn = getattr(
            face_proc,
            "post_process_grounded_object_detection",
            getattr(face_proc, "post_process_object_detection", None),
        )
        face_results = post_fn(outputs=owl_out, threshold=LOW_FACE, target_sizes=target_sizes)

        for offset in range(len(batch_ids)):
            idx = start + offset
            mr = mr_outs[offset]
            labels = mr["labels"].detach().cpu().numpy()
            scores = mr["scores"].detach().cpu().numpy()
            masks = mr["masks"].detach().cpu().numpy()  # (K, 1, 224, 224)

            # --- Human (channel 1) ---
            hum_mask_idx = np.where(labels == COCO_PERSON_ID)[0]
            hum_scores = scores[hum_mask_idx] if len(hum_mask_idx) else np.array([], dtype=np.float32)
            max_hum = float(hum_scores.max()) if len(hum_scores) else 0.0
            if max_hum >= HIGH_MRCNN:
                pos_m = masks[hum_mask_idx[hum_scores >= HIGH_MRCNN], 0]
                union_m = (pos_m.max(axis=0) >= 0.5).astype(np.float32)
                cat_targets[idx, :, 1] = _pool_mask_to_4x4(union_m)
                cat_valid[idx, :, 1] = 1.0
            elif max_hum < LOW_MRCNN:
                cat_targets[idx, :, 1] = 0.0
                cat_valid[idx, :, 1] = 1.0
            else:
                cat_valid[idx, :, 1] = 0.0  # uncertain human detection -> excluded from BCE

            # --- Animal (channel 2) ---
            ani_mask_idx = np.array([k for k, lb in enumerate(labels) if int(lb) in COCO_ANIMAL_IDS], dtype=np.int64)
            ani_scores = scores[ani_mask_idx] if len(ani_mask_idx) else np.array([], dtype=np.float32)
            max_ani = float(ani_scores.max()) if len(ani_scores) else 0.0
            if max_ani >= HIGH_MRCNN:
                pos_m = masks[ani_mask_idx[ani_scores >= HIGH_MRCNN], 0]
                union_m = (pos_m.max(axis=0) >= 0.5).astype(np.float32)
                cat_targets[idx, :, 2] = _pool_mask_to_4x4(union_m)
                cat_valid[idx, :, 2] = 1.0
            elif max_ani < LOW_MRCNN:
                cat_targets[idx, :, 2] = 0.0
                cat_valid[idx, :, 2] = 1.0
            else:
                cat_valid[idx, :, 2] = 0.0

            # --- Foreground object (channel 3) ---
            max_fg = float(scores.max()) if len(scores) else 0.0
            if max_fg >= HIGH_FG:
                pos_m = masks[scores >= HIGH_FG, 0]
                union_m = (pos_m.max(axis=0) >= 0.5).astype(np.float32)
                cat_targets[idx, :, 3] = _pool_mask_to_4x4(union_m)
                cat_valid[idx, :, 3] = 1.0
            elif max_fg < LOW_FG:
                # Don't treat MaskRCNN failure on non-COCO THINGS objects as confirmed empty foreground!
                cat_valid[idx, :, 3] = 0.0
            else:
                cat_valid[idx, :, 3] = 0.0

            # --- Face (channel 0) ---
            fr = face_results[offset]
            f_scores = fr["scores"].detach().float().cpu().numpy() if len(fr["scores"]) else np.array([], dtype=np.float32)
            f_boxes = fr["boxes"].detach().float().cpu().numpy() if len(fr["boxes"]) else np.zeros((0, 4), dtype=np.float32)
            max_face = float(f_scores.max()) if len(f_scores) else 0.0
            if max_face >= HIGH_FACE:
                pos_boxes = f_boxes[f_scores >= HIGH_FACE]
                cat_targets[idx, :, 0] = _boxes_to_4x4_mask(pos_boxes, size=224)
                cat_valid[idx, :, 0] = 1.0
            elif max_face < LOW_FACE and max_hum < LOW_MRCNN:
                # Reliable negative: neither face detector nor person detector fired
                cat_targets[idx, :, 0] = 0.0
                cat_valid[idx, :, 0] = 1.0
            else:
                cat_valid[idx, :, 0] = 0.0

        if (start // bs) % 40 == 0 or start + bs >= n_imgs:
            el = time.perf_counter() - t0
            print(f"[S6-Annot] {min(start + bs, n_imgs)}/{n_imgs} ({el:.1f}s)", flush=True)

    cat_audit = audit_category_annotations(cat_targets, cat_valid)
    print(f"[S6-Annot] Category audit:\n{json.dumps(cat_audit, indent=2)}", flush=True)

    st_path = args.output_dir / "spatial_annotations_4x4.safetensors"
    with atomic_path(st_path) as tmp:
        save_file(
            {
                "appearance_4x4": torch.from_numpy(appearance_all),
                "category_occupancy_4x4": torch.from_numpy(cat_targets),
                "category_valid_mask_4x4": torch.from_numpy(cat_valid),
            },
            str(tmp),
        )
    tensor_sha = hashlib.sha256(st_path.read_bytes()).hexdigest()

    meta: dict[str, Any] = {
        "schema": 2,
        "artifact_kind": "stage6_spatial_annotations_4x4",
        "n_images": n_imgs,
        "image_ids": image_ids,
        "image_raster_sha256_prefix16": image_sha256,
        "spatial_transform": DINOV2_SPATIAL_TRANSFORM_META,
        "appearance_families": {k: list(v) for k, v in APPEARANCE_FAMILIES.items()},
        "category_names": list(CATEGORY_NAMES),
        "annotation_models": {
            "maskrcnn": {
                "torchvision_version": torchvision.__version__,
                "weights": "MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT",
                "high_thresh_class": HIGH_MRCNN,
                "low_thresh_class": LOW_MRCNN,
                "high_thresh_fg": HIGH_FG,
                "low_thresh_fg": LOW_FG,
            },
            "face_detector": {
                "model_id": args.face_model,
                "revision": str(face_revision),
                "queries": face_queries[0],
                "high_thresh": HIGH_FACE,
                "low_thresh": LOW_FACE,
            },
        },
        "category_audit": cat_audit,
        "tensor_file": st_path.name,
        "tensor_sha256": tensor_sha,
        "wall_time_s": time.perf_counter() - t0,
    }
    meta_path = args.output_dir / "spatial_annotations_4x4.json"
    with atomic_path(meta_path) as tmp:
        tmp.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[S6-Annot] Saved verified spatial annotations -> {st_path} (sha256={tensor_sha[:12]})", flush=True)


if __name__ == "__main__":
    main()
