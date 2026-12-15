#!/usr/bin/env python3
"""Stage 6.2 — Fix, Stabilize, Optimize: Canonical Native-RAE Reconstruction.

Architecture:
    EEG -> frozen UBM (R0: Base v0.1 | R1: Stage 6.1 Run A0 LP-LoRA)
        -> ReconstructionFirstReadout -> native DINOv2-Large patches [B, 1024, 16, 16]
        -> frozen RecoveryRAE("large").decode_raw() -> RGB image [B, 3, 256, 256]

Strictly no CLIP conditioning, SDXL, global-to-spatial expansion, or auxiliary inputs.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw
from safetensors.torch import save_file as save_safetensors_pt
from safetensors.numpy import load_file as load_safetensors_np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import train_stage3f_recovery as f3
from mindseye.cache import atomic_path, digest, sha256_file, write_json
from mindseye.datasets.recordings import RecordingManifest
from mindseye.generation.rae_backend import NATIVE_TRANSFORM
from mindseye.generation.recovery_rae import RELEASES, RecoveryRAE
from mindseye.inference.retrieval import metrics as retrieval_metrics_from_ranks
from mindseye.inference.retrieval import pairwise_two_way, ranks as retrieval_ranks, unit_rows
from mindseye.inference.spatial import pixel_metrics_batch
from mindseye.models.reconstruction_first import ReconstructionFirstReadout, decompose
from mindseye.stage5_gen import encode_independent_convnext
from mindseye.stage5_ubm import UBMDownstreamModel, load_stage5_artifact
from mindseye.stage6_1_dino import partition_development_images_disjoint
from mindseye.stage6_2_rae import (
    STAGE6_2_EXPECTED_A0_CKPT_SHA256,
    STAGE6_2_ORACLE_MIN_PIXEL_R,
    STAGE6_2_ORACLE_MIN_SSIM,
    BoundNativeRAETargetBank,
    aggregate_per_unique_image,
    apply_scalar_amplitude_gains,
    assert_all_frozen,
    build_ubm_token_binding,
    decode_raw_with_stats,
    derange_by_image_id,
    deterministic_seed,
    effective_rank_from_vectors,
    evaluate_stage6_2_promotion_gate,
    fit_reference_indexed,
    fit_scalar_amplitude_gains_streaming,
    load_bound_ubm_tokens,
    model_state_dict_sha256,
    paired_image_bootstrap_ci,
    reshape_ubm_tokens,
    sample_train_matched_random_tokens,
    save_bound_ubm_tokens,
    verify_and_reshape_ubm_tokens,
    verify_disjoint_content_hashes,
    verify_official_test_exclusion,
)
from mindseye.stage6_protocol import (
    compute_backbone_checkpoint_identity,
    verify_tensor_cache_sha256,
)

# Fixed Stage 6.2 configuration (no sweeps)
READOUT_CFG = {
    "out_dim": 1024,
    "grid_size": 16,
    "d_model": 256,
    "n_heads": 8,
    "n_layers": 2,
    "dropout": 0.25,
    "input_noise_std": 0.1,
}
TRAIN_CFG = {
    "lr": 3e-4,
    "weight_decay": 0.05,
    "batch_size": 32,
    "epochs": 12,
    "seed": 33,
    "cosine_min_ratio": 0.05,
    "grad_clip": 1.0,
    "loss_formula": "0.25 * global_nmse + spatial_nmse",
    "selection_metric": "dev_select_combined_loss_min_earliest_tie",
}
EVAL_MODES = (
    "r0",
    "r1",
    "r1_cal",
    "r0_cal",
    "shuffled",
    "train_mean",
    "random",
    "wrong_position",
)
RENDER_COLUMNS = (
    ("original", "Original"),
    ("oracle", "Oracle"),
    ("r0", "R0 (UBM)"),
    ("r1", "R1 (A0)"),
    ("r1_cal", "R1-Cal"),
    ("shuffled", "Shuffled"),
    ("train_mean", "TrainMean"),
    ("random", "RandomUBM"),
    ("wrong_position", "WrongPos"),
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 6.2 — Canonical Native-RAE Reconstruction")
    p.add_argument(
        "--neuro-cache-json",
        type=Path,
        default=Path("/workspace/things-eeg2/stage5-neuro-cache/sub-01_ses-04_task-train_run-05_s0_d0.5.json"),
    )
    p.add_argument("--manifest", type=Path, default=Path("/workspace/things-eeg2/dev.jsonl"))
    p.add_argument("--things-root", type=Path, default=None)
    p.add_argument(
        "--a0-artifact-dir",
        type=Path,
        default=Path("/workspace/things-eeg2/stage6_1_recovery/run_a0_incumbent_loss"),
    )
    p.add_argument("--expected-a0-sha256", type=str, default=STAGE6_2_EXPECTED_A0_CKPT_SHA256)
    p.add_argument(
        "--cohort-json",
        type=Path,
        default=ROOT / "docs/assets/audit/reconstruction_audit.json",
    )
    p.add_argument(
        "--rae-cache-dir",
        type=Path,
        default=Path("/workspace/things-eeg2/stage6_2_rae_targets"),
    )
    p.add_argument(
        "--token-cache-dir",
        type=Path,
        default=Path("/workspace/things-eeg2/stage6_2_ubm_tokens"),
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/workspace/things-eeg2/stage6_2_native_rae"),
    )
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--split-seed", type=int, default=20260501)
    p.add_argument("--train-seed", type=int, default=TRAIN_CFG["seed"])
    p.add_argument("--epochs", type=int, default=TRAIN_CFG["epochs"])
    p.add_argument("--batch-size", type=int, default=TRAIN_CFG["batch_size"])
    p.add_argument("--decode-batch-size", type=int, default=16)
    p.add_argument("--bootstrap-draws", type=int, default=2000)
    p.add_argument("--extra-render-count", type=int, default=64)
    return p.parse_args(argv)


def _enforce_fp32_no_tf32() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def _load_image_rgb_256(path: str | Path) -> tuple[Image.Image, torch.Tensor]:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        resized = rgb.resize((256, 256), Image.Resampling.BICUBIC)
    tensor = torch.from_numpy(np.array(resized, dtype=np.uint8)).permute(2, 0, 1).float() / 255.0
    return rgb, tensor


def _load_or_extract_rae_bank(
    *,
    rae: RecoveryRAE,
    image_map: Mapping[str, str],
    all_image_ids: Sequence[str],
    source_hashes: Mapping[str, str],
    cache_dir: Path,
    batch_size: int = 32,
) -> BoundNativeRAETargetBank:
    manifest_path = Path(cache_dir) / "manifest.json"
    exp_model, exp_rev, exp_shape, exp_wsha = RELEASES["large"]
    if manifest_path.is_file():
        print(f"[S6.2:RAE] Verifying cached unique-image RAE bank: {manifest_path}", flush=True)
        bank = BoundNativeRAETargetBank.load(
            manifest_path,
            expected_image_ids=all_image_ids,
            expected_source_hashes=source_hashes,
            expected_model_id=exp_model,
            expected_revision=exp_rev,
            expected_weights_sha256=exp_wsha,
            expected_latent_shape=exp_shape,
        )
        print(
            f"[S6.2:RAE] Verified cached bank: U={len(bank.image_ids)} grids {tuple(bank.grids.shape)} "
            f"dtype={bank.grids.dtype} binding={bank.binding_digest()[:16]}",
            flush=True,
        )
        return bank

    n = len(all_image_ids)
    c, h, w = exp_shape
    print(f"[S6.2:RAE] Extracting native [1024,16,16] FP16 targets for U={n} unique images...", flush=True)
    from concurrent.futures import ThreadPoolExecutor

    def _probe_size(i: int) -> tuple[int, tuple[int, int]]:
        with Image.open(image_map[all_image_ids[i]]) as im:
            return i, im.size

    with ThreadPoolExecutor(max_workers=16) as pool:
        idx_sizes = list(pool.map(_probe_size, range(n)))
    # Group identical (W, H) together so RecoveryRAE.extract_rae_latent runs full GPU batches
    # while storing every image back into its exact original all_image_ids slot.
    by_size: dict[tuple[int, int], list[int]] = {}
    for i, sz in idx_sizes:
        by_size.setdefault(sz, []).append(i)
    ordered_batches: list[list[int]] = []
    for idxs in by_size.values():
        for off in range(0, len(idxs), batch_size):
            ordered_batches.append(idxs[off : off + batch_size])

    def _open_rgb(i: int) -> Image.Image:
        with Image.open(image_map[all_image_ids[i]]) as im:
            return im.convert("RGB").copy()

    grids = torch.empty((n, c, h, w), dtype=torch.float16, device="cpu")
    t0 = time.perf_counter()
    done = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        for b_idx, batch_indices in enumerate(ordered_batches):
            imgs = list(pool.map(_open_rgb, batch_indices))
            lat = rae.extract_rae_latent(imgs)["tokens"]
            if lat.ndim != 4 or tuple(lat.shape[1:]) != (c, h, w):
                raise ValueError(f"Unexpected native RAE token shape: {tuple(lat.shape)}")
            if not torch.isfinite(lat).all():
                raise ValueError(f"Nonfinite RAE tokens in batch {b_idx}")
            lat_cpu = lat.detach().cpu().to(torch.float16)
            for k, orig_i in enumerate(batch_indices):
                grids[orig_i] = lat_cpu[k]
            done += len(batch_indices)
            if done == n or b_idx % 200 == 0:
                elapsed = time.perf_counter() - t0
                print(f"[S6.2:RAE]   {done}/{n} ({100.0*done/n:.1f}%) in {elapsed:.1f}s", flush=True)

    bank = BoundNativeRAETargetBank(
        image_ids=all_image_ids,
        grids=grids,
        source_hashes=source_hashes,
        model_id=exp_model,
        revision=exp_rev,
        weights_sha256=exp_wsha,
        native_transform=NATIVE_TRANSFORM,
    )
    bank.save(cache_dir, shard_size=4096)
    print(
        f"[S6.2:RAE] Saved & bound bank: U={n}, binding={bank.binding_digest()[:16]}",
        flush=True,
    )
    return bank


def _run_pretraining_12_image_oracle(
    *,
    rae: RecoveryRAE,
    cohort_json: Path,
    image_map: Mapping[str, str],
    out_dir: Path,
    decode_batch_size: int = 12,
) -> tuple[list[str], dict[str, Any]]:
    audit = json.loads(Path(cohort_json).read_text())
    cohort_ids = [str(i) for i in audit["cohort_image_ids"]]
    if len(cohort_ids) != 12 or len(set(cohort_ids)) != 12:
        raise ValueError(f"Expected 12 unique historical audit image IDs, got {len(cohort_ids)}")
    missing = [i for i in cohort_ids if i not in image_map]
    if missing:
        raise KeyError(f"Historical 12-image cohort IDs missing from image_map: {missing}")

    pil_imgs = []
    targets = []
    for iid in cohort_ids:
        rgb, t256 = _load_image_rgb_256(image_map[iid])
        pil_imgs.append(rgb)
        targets.append(t256)
    target_t = torch.stack(targets, dim=0)

    lat = rae.extract_rae_latent(pil_imgs)["tokens"]
    if tuple(lat.shape) != (12, 1024, 16, 16) or not torch.isfinite(lat).all():
        raise ValueError(f"Invalid 12-image oracle native RAE latent shape/finiteness: {tuple(lat.shape)}")

    oracle_rgb, oracle_raw_stats = decode_raw_with_stats(
        rae,
        lat,
        batch_size=decode_batch_size,
        device=next(rae.model.parameters()).device,
        reject_nonfinite=True,
        label="oracle_12",
    )
    assert oracle_rgb is not None
    pm = pixel_metrics_batch(oracle_rgb, target_t)
    pix_r = float(pm["pixel_pearson_r"].mean())
    ssim = float(pm["ssim"].mean())
    mae = float(pm["pixel_mae"].mean())
    passed = bool(pix_r >= STAGE6_2_ORACLE_MIN_PIXEL_R and ssim >= STAGE6_2_ORACLE_MIN_SSIM)
    report = {
        "cohort_image_ids": cohort_ids,
        "n_images": 12,
        "pixel_pearson_r": pix_r,
        "ssim": ssim,
        "pixel_mae": mae,
        "decoder_raw_stats": oracle_raw_stats,
        "required_min_pixel_pearson_r": STAGE6_2_ORACLE_MIN_PIXEL_R,
        "required_min_ssim": STAGE6_2_ORACLE_MIN_SSIM,
        "passed": passed,
        "per_image": [
            {
                "image_id": cohort_ids[i],
                "pixel_pearson_r": float(pm["pixel_pearson_r"][i]),
                "ssim": float(pm["ssim"][i]),
                "pixel_mae": float(pm["pixel_mae"][i]),
            }
            for i in range(12)
        ],
    }
    write_json(out_dir / "oracle_12_verification.json", report)
    print(
        f"[S6.2:Oracle12] pixel_pearson_r={pix_r:.4f} (req>={STAGE6_2_ORACLE_MIN_PIXEL_R:.2f}) | "
        f"ssim={ssim:.4f} (req>={STAGE6_2_ORACLE_MIN_SSIM:.2f}) | passed={passed}",
        flush=True,
    )
    if not passed:
        raise RuntimeError(
            f"Pre-training 12-image native RAE oracle check FAILED: "
            f"pixel_pearson_r={pix_r:.4f} (< {STAGE6_2_ORACLE_MIN_PIXEL_R}), "
            f"ssim={ssim:.4f} (< {STAGE6_2_ORACLE_MIN_SSIM}). Stopping before training."
        )
    return cohort_ids, report


def _build_frozen_ubm_backbone(
    backbone_name: str,
    *,
    a0_artifact_dir: Path,
    expected_a0_sha256: str,
    device: torch.device,
) -> tuple[UBMDownstreamModel, str, str]:
    """Instantiate frozen R0 (Base v0.1) or R1 (Stage 6.1 Run A0 LP-LoRA), discarding global head."""
    if backbone_name == "r0":
        from universal_brain import load_encoder

        ubm_enc = load_encoder("base", device="eeg", revision="v0.1", progress=False)
        model = UBMDownstreamModel(ubm_enc, preset="frozen_no-agg_attentive", emb_dim=768, out_dim=1024, num_heads=8)
        # Discard unused global prediction head per Section 3
        model.readout = nn.Identity()  # type: ignore[assignment]
        model.to(device).requires_grad_(False).eval()
        assert_all_frozen(model.backbone, label="R0_UBM_v0.1")
        state_sha = model_state_dict_sha256(model.backbone)
        ckpt_id = digest({"backbone": "facebook/universal-brain-base", "revision": "v0.1", "state_sha256": state_sha})
        return model, ckpt_id, state_sha

    if backbone_name == "r1":
        ckpt_id = compute_backbone_checkpoint_identity(a0_artifact_dir)
        if ckpt_id != expected_a0_sha256:
            raise RuntimeError(
                f"Stage 6.1 Run A0 checkpoint identity mismatch: expected {expected_a0_sha256}, "
                f"got {ckpt_id} at {a0_artifact_dir}"
            )
        model, _, _ = load_stage5_artifact(a0_artifact_dir, device=device)
        # Discard existing global prediction head per Section 3
        model.readout = nn.Identity()  # type: ignore[assignment]
        model.to(device).requires_grad_(False).eval()
        assert_all_frozen(model.backbone, label="R1_A0_LP_LoRA")
        state_sha = model_state_dict_sha256(model.backbone)
        return model, ckpt_id, state_sha

    raise ValueError(f"Unknown backbone_name: {backbone_name!r}")


@torch.no_grad()
def _extract_or_load_ubm_tokens(
    *,
    backbone_name: str,
    a0_artifact_dir: Path,
    expected_a0_sha256: str,
    x_by_split: Mapping[str, torch.Tensor],
    pos_single: torch.Tensor,
    split_trial_identities: Mapping[str, Sequence[tuple[str, str]]],
    neuro_cache_sha256: str,
    preprocessing_digest: str,
    channel_names: Sequence[str],
    token_cache_dir: Path,
    device: torch.device,
    batch_size: int = 64,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    model, ckpt_id, state_sha_before = _build_frozen_ubm_backbone(
        backbone_name,
        a0_artifact_dir=a0_artifact_dir,
        expected_a0_sha256=expected_a0_sha256,
        device=device,
    )
    probe_x = x_by_split["train_fit"][:2].to(device, dtype=torch.float32)
    probe_pos = pos_single.unsqueeze(0).expand(len(probe_x), -1, -1).to(device, dtype=torch.float32)
    geom = verify_and_reshape_ubm_tokens(
        model.forward_tokens,
        probe_x,
        probe_pos,
        patch_size=100,
        expected_dim=768,
    )
    print(
        f"[S6.2:Tokens:{backbone_name}] Verified UBM token geometry: C={geom['n_channels']}, "
        f"T={geom['n_times']}, D={geom['token_dim']}, order={geom['token_order']} | "
        f"diag={geom['perturbation_diagnostics']}",
        flush=True,
    )
    binding = build_ubm_token_binding(
        backbone_name=backbone_name,
        backbone_checkpoint_sha256=ckpt_id,
        backbone_state_sha256=state_sha_before,
        neuro_cache_sha256=neuro_cache_sha256,
        preprocessing_digest=preprocessing_digest,
        channel_names=channel_names,
        channel_positions_mni_m=pos_single,
        split_trial_identities=split_trial_identities,
        token_geometry=geom,
    )
    stem = f"{backbone_name}_tokens_fp16"
    manifest_path = token_cache_dir / f"{stem}.manifest.json"
    expected_counts = {k: len(v) for k, v in x_by_split.items()}

    if manifest_path.is_file():
        print(f"[S6.2:Tokens:{backbone_name}] Verifying cached FP16 tokens: {manifest_path}", flush=True)
        tokens_by_split, st_sha = load_bound_ubm_tokens(
            manifest_path, binding, expected_counts=expected_counts
        )
    else:
        print(f"[S6.2:Tokens:{backbone_name}] Extracting frozen FP32 -> FP16 tokens...", flush=True)
        tokens_by_split = {}
        c, t, d = int(geom["n_channels"]), int(geom["n_times"]), int(geom["token_dim"])
        order = str(geom["token_order"])
        pos_dev = pos_single.unsqueeze(0).to(device, dtype=torch.float32)
        for split_name, x_cpu in x_by_split.items():
            n = len(x_cpu)
            out = torch.empty((n, c, t, d), dtype=torch.float16, device="cpu")
            for start in range(0, n, batch_size):
                stop = min(start + batch_size, n)
                xb = x_cpu[start:stop].to(device, dtype=torch.float32)
                pb = pos_dev.expand(len(xb), -1, -1)
                tok3d = model.forward_tokens(xb, pb).float()
                tok4d = reshape_ubm_tokens(tok3d, c, t, order)
                out[start:stop] = tok4d.cpu().to(torch.float16)
            tokens_by_split[split_name] = out
            print(
                f"[S6.2:Tokens:{backbone_name}]   {split_name}: {tuple(out.shape)} fp16",
                flush=True,
            )
        _, _, st_sha = save_bound_ubm_tokens(token_cache_dir, stem, tokens_by_split, binding)

    state_sha_after = model_state_dict_sha256(model.backbone)
    if state_sha_after != state_sha_before:
        raise RuntimeError(
            f"Frozen UBM backbone {backbone_name} weights mutated during token extraction! "
            f"before={state_sha_before} after={state_sha_after}"
        )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    meta = {
        "backbone_name": backbone_name,
        "backbone_checkpoint_sha256": ckpt_id,
        "backbone_state_sha256_before": state_sha_before,
        "backbone_state_sha256_after": state_sha_after,
        "frozen_weights_verified_unchanged": True,
        "token_geometry": geom,
        "binding": binding,
        "binding_digest": digest(binding),
        "tokens_sha256": st_sha,
    }
    return tokens_by_split, meta


def _epoch_indexed(
    model: ReconstructionFirstReadout,
    x_tokens: torch.Tensor,
    y_unique: torch.Tensor,
    y_indices: torch.Tensor,
    order: torch.Tensor,
    batch_size: int,
    device: torch.device,
    opt: torch.optim.Optimizer | None = None,
) -> dict[str, float | int]:
    model.train(opt is not None)
    totals = torch.zeros(4, dtype=torch.float64, device=device)
    with torch.set_grad_enabled(opt is not None):
        for idx in order.split(batch_size):
            xb = x_tokens[idx].to(device, dtype=torch.float32)
            yb = y_unique.index_select(0, y_indices[idx]).to(device, dtype=torch.float32)
            if opt is not None:
                opt.zero_grad(set_to_none=True)
            delta = model.predict_delta(xb)
            loss, lg, ls = model.regression(delta, yb)
            if opt is not None:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), TRAIN_CFG["grad_clip"], error_if_nonfinite=True
                )
                opt.step()
            vals = torch.stack(
                (loss.detach(), lg.detach(), ls.detach(), delta.detach().square().mean())
            )
            totals += len(idx) * vals.double()
    if not torch.isfinite(totals).all():
        raise ValueError("Nonfinite epoch metrics encountered")
    total, lg, ls, ms = (totals / len(order)).tolist()
    return {
        "n": int(len(order)),
        "loss": float(total),
        "global_nmse": float(lg),
        "spatial_nmse": float(ls),
        "pred_delta_rms": float(ms ** 0.5),
    }


def _train_or_reuse_readout(
    *,
    run_name: str,
    out_dir: Path,
    x_train_fit: torch.Tensor,
    y_idx_train_fit: torch.Tensor,
    x_dev_select: torch.Tensor,
    y_idx_dev_select: torch.Tensor,
    y_unique_grids: torch.Tensor,
    model_kwargs: Mapping[str, Any],
    train_seed: int,
    epochs: int,
    batch_size: int,
    run_binding: Mapping[str, Any],
    device: torch.device,
) -> tuple[ReconstructionFirstReadout, dict[str, Any], list[dict[str, Any]]]:
    run_dir = out_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "best.safetensors"
    curve_path = run_dir / "curve.json"
    marker_path = run_dir / "complete.json"

    run_id = digest(dict(run_binding))
    probe_x = x_dev_select[: min(8, len(x_dev_select))]

    if marker_path.is_file():
        receipt = json.loads(marker_path.read_text())
        if (
            receipt.get("run_id") != run_id
            or receipt.get("run_name") != run_name
            or not ckpt_path.is_file()
            or not curve_path.is_file()
            or receipt.get("checkpoint_sha256") != sha256_file(ckpt_path)
            or receipt.get("curve_sha256") != sha256_file(curve_path)
        ):
            raise ValueError(
                f"Incompatible or corrupted cached checkpoint for {run_name} at {run_dir}: "
                f"run_id expected {run_id}, saved {receipt.get('run_id')}"
            )
        reloaded = f3.load_readout(ckpt_path, device=device)
        with torch.no_grad():
            probe_out = reloaded.predict_delta(probe_x.to(device, dtype=torch.float32)).float().cpu()
        if f3._tensor_hash(probe_out) != receipt.get("probe_output_sha256"):
            raise ValueError(f"Reload probe output hash mismatch for cached checkpoint {run_name}")
        history = json.loads(curve_path.read_text())
        print(
            f"[S6.2:Train:{run_name}] Reused verified checkpoint (best_epoch={receipt['best_epoch']}, "
            f"dev_select_loss={receipt['best_dev_select_loss']:.6f}, reload_verified=True)",
            flush=True,
        )
        return reloaded, receipt, history

    torch.manual_seed(int(train_seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(train_seed))
    model = ReconstructionFirstReadout(**model_kwargs).to(device)
    init_sha = digest([f3._tensor_hash(p.detach().cpu()) for p in model.parameters()])

    fit_reference_indexed(
        model, x_train_fit, y_unique_grids, y_idx_train_fit, batch_size=batch_size
    )
    opt = torch.optim.AdamW(
        model.parameters(), lr=TRAIN_CFG["lr"], weight_decay=TRAIN_CFG["weight_decay"]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=int(epochs), eta_min=TRAIN_CFG["cosine_min_ratio"] * TRAIN_CFG["lr"]
    )
    val_order = torch.arange(len(x_dev_select))
    gen = torch.Generator().manual_seed(int(train_seed))
    best_loss = float("inf")
    best_epoch = 0
    best_spatial = float("inf")
    best_global = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []

    print(
        f"[S6.2:Train:{run_name}] Starting {epochs} epochs (train_fit={len(x_train_fit)}, "
        f"dev_select={len(x_dev_select)}, init_sha={init_sha[:16]})",
        flush=True,
    )
    for ep in range(1, int(epochs) + 1):
        t_ep = time.perf_counter()
        order = torch.randperm(len(x_train_fit), generator=gen)
        tr = _epoch_indexed(
            model, x_train_fit, y_unique_grids, y_idx_train_fit, order, batch_size, device, opt
        )
        lr_now = float(opt.param_groups[0]["lr"])
        sched.step()
        va = _epoch_indexed(
            model, x_dev_select, y_unique_grids, y_idx_dev_select, val_order, batch_size, device, None
        )
        selected = False
        # Strict earliest-epoch tie break on dev_select combined loss
        if va["loss"] < best_loss:
            best_loss = float(va["loss"])
            best_spatial = float(va["spatial_nmse"])
            best_global = float(va["global_nmse"])
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            selected = True
        rec = {
            "epoch": ep,
            "lr": lr_now,
            "elapsed_s": round(time.perf_counter() - t_ep, 2),
            "order_sha256": f3._tensor_hash(order),
            "train": tr,
            "dev_select": va,
            "selected": selected,
        }
        history.append(rec)
        write_json(curve_path, history)
        print(
            f"[S6.2:Train:{run_name}] ep {ep:02d}/{epochs} lr={lr_now:.6f} | "
            f"tr_loss={tr['loss']:.5f} (g={tr['global_nmse']:.5f}, s={tr['spatial_nmse']:.5f}) | "
            f"sel_loss={va['loss']:.5f} (g={va['global_nmse']:.5f}, s={va['spatial_nmse']:.5f}) "
            f"{'*BEST*' if selected else ''} ({rec['elapsed_s']:.1f}s)",
            flush=True,
        )

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()}, strict=True)
    model.eval()
    with torch.no_grad():
        ref_probe_out = model.predict_delta(probe_x.to(device, dtype=torch.float32)).float().cpu()

    metadata = {
        "model": "ReconstructionFirstReadout",
        "release": RELEASES["large"][1],
        "model_kwargs": json.dumps(dict(model_kwargs), sort_keys=True),
        "run_name": run_name,
        "run_id": run_id,
        "best_epoch": str(best_epoch),
        "init_parameters_sha256": init_sha,
    }
    with atomic_path(ckpt_path) as tmp:
        save_safetensors_pt(best_state, str(tmp), metadata=metadata)

    # Strict reload verification persisted in receipt
    reloaded = f3.load_readout(ckpt_path, device=device)
    with torch.no_grad():
        reloaded_probe_out = reloaded.predict_delta(
            probe_x.to(device, dtype=torch.float32)
        ).float().cpu()
    reload_max_abs_diff = float((reloaded_probe_out - ref_probe_out).abs().max().item())
    if reload_max_abs_diff > 1e-6 or not torch.isfinite(reloaded_probe_out).all():
        raise RuntimeError(
            f"Checkpoint reload verification FAILED for {run_name}: max_abs_diff={reload_max_abs_diff}"
        )

    receipt = {
        "run_name": run_name,
        "run_id": run_id,
        "run_binding": dict(run_binding),
        "init_parameters_sha256": init_sha,
        "best_epoch": best_epoch,
        "best_dev_select_loss": best_loss,
        "best_dev_select_global_nmse": best_global,
        "best_dev_select_spatial_nmse": best_spatial,
        "epochs_trained": len(history),
        "train_presentations": len(history) * len(x_train_fit),
        "checkpoint_file": str(ckpt_path),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "curve_sha256": sha256_file(curve_path),
        "reload_max_abs_diff": reload_max_abs_diff,
        "reload_verified": True,
        "probe_output_sha256": f3._tensor_hash(reloaded_probe_out),
    }
    write_json(marker_path, receipt)
    print(
        f"[S6.2:Train:{run_name}] Saved best ep={best_epoch}, sel_loss={best_loss:.6f}, "
        f"reload_max_abs_diff={reload_max_abs_diff:.2e}",
        flush=True,
    )
    return reloaded, receipt, history


def _predict_deltas_for_gallery(
    *,
    model: ReconstructionFirstReadout,
    x_tokens: torch.Tensor,
    trial_image_ids: Sequence[str],
    average_by_image: bool,
    ordered_unique_ids: Sequence[str],
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, list[str]]:
    """Predict native delta grids [N, 1024, 16, 16] on CPU FP32, optionally averaging per unique image."""
    model.eval()
    n = len(x_tokens)
    c, h, w = tuple(int(v) for v in model.y_mean.shape[1:])
    if not average_by_image:
        out = torch.empty((n, c, h, w), dtype=torch.float32, device="cpu")
        with torch.no_grad():
            for start in range(0, n, batch_size):
                stop = min(start + batch_size, n)
                xb = x_tokens[start:stop].to(device, dtype=torch.float32)
                d = model.predict_delta(xb).float().cpu()
                if not torch.isfinite(d).all():
                    raise ValueError("Nonfinite predicted delta during gallery evaluation")
                out[start:stop] = d
        return out, [str(i) for i in trial_image_ids]

    # Average native latent predictions per unique image BEFORE decoding/scoring
    id_to_pos = {str(iid): idx for idx, iid in enumerate(ordered_unique_ids)}
    u = len(ordered_unique_ids)
    sums = torch.zeros((u, c, h, w), dtype=torch.float64, device="cpu")
    counts = np.zeros(u, dtype=np.int64)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            xb = x_tokens[start:stop].to(device, dtype=torch.float32)
            d = model.predict_delta(xb).double().cpu()
            if not torch.isfinite(d).all():
                raise ValueError("Nonfinite predicted delta during trial-averaged evaluation")
            for k, iid in enumerate(trial_image_ids[start:stop]):
                p = id_to_pos[str(iid)]
                sums[p] += d[k]
                counts[p] += 1
    if (counts <= 0).any():
        raise ValueError("Missing trials for some unique images in trial-averaged gallery")
    avg = (sums / torch.from_numpy(counts).double().view(u, 1, 1, 1)).float()
    return avg, list(ordered_unique_ids)


def _evaluate_latent_gallery(
    *,
    regime_name: str,
    model_r0: ReconstructionFirstReadout,
    model_r1: ReconstructionFirstReadout,
    gains_r0: Mapping[str, float],
    gains_r1: Mapping[str, float],
    x_r0: torch.Tensor,
    x_r1: torch.Tensor,
    x_r1_train_fit: torch.Tensor,
    trial_image_ids: Sequence[str],
    y_bank: BoundNativeRAETargetBank,
    average_by_image: bool,
    render_ids: Sequence[str],
    seed: int,
    bootstrap_draws: int,
    batch_size: int,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, torch.Tensor], dict[str, np.ndarray]]:
    """Evaluate all 8 predicted latent conditions + oracle across the full development gallery."""
    ordered_unique_ids = sorted(set(str(i) for i in trial_image_ids))
    # Verify both models share identical train_fit y_mean & variance buffers (same train_fit targets!)
    if not torch.allclose(model_r0.y_mean, model_r1.y_mean, atol=1e-6):
        raise RuntimeError("R0 and R1 y_mean mismatch — train_fit targets not identical!")
    if not torch.allclose(model_r0.var_global, model_r1.var_global, atol=1e-6) or not torch.allclose(
        model_r0.var_spatial, model_r1.var_spatial, atol=1e-6
    ):
        raise RuntimeError("R0 and R1 variance buffers mismatch!")

    ref = model_r1
    y_mean_dev = ref.y_mean.to(device, dtype=torch.float32)

    print(f"[S6.2:Eval:{regime_name}] Predicting R0, R1, random UBM tokens...", flush=True)
    d_r0, eval_ids = _predict_deltas_for_gallery(
        model=model_r0,
        x_tokens=x_r0,
        trial_image_ids=trial_image_ids,
        average_by_image=average_by_image,
        ordered_unique_ids=ordered_unique_ids,
        batch_size=batch_size,
        device=device,
    )
    d_r1, _ = _predict_deltas_for_gallery(
        model=model_r1,
        x_tokens=x_r1,
        trial_image_ids=trial_image_ids,
        average_by_image=average_by_image,
        ordered_unique_ids=ordered_unique_ids,
        batch_size=batch_size,
        device=device,
    )
    rand_tokens, rand_stats = sample_train_matched_random_tokens(
        x_r1_train_fit, len(x_r1), seed=seed + (101 if average_by_image else 11)
    )
    d_rand, _ = _predict_deltas_for_gallery(
        model=model_r1,
        x_tokens=rand_tokens,
        trial_image_ids=trial_image_ids,
        average_by_image=average_by_image,
        ordered_unique_ids=ordered_unique_ids,
        batch_size=batch_size,
        device=device,
    )
    del rand_tokens

    # Image-ID-deranged EEG control on R1 (permutes eval_ids so EVERY item maps to a different image_id!)
    shuf_perm = derange_by_image_id(eval_ids, seed=seed + (202 if average_by_image else 22))
    d_shuf = d_r1[torch.from_numpy(shuf_perm)]

    # Wrong-position control: keep y_mean and each image's global vector g; derange 256 spatial patch positions
    pos_perm = f3._position_order(256, seed=seed + (303 if average_by_image else 33))
    g_r1, s_r1 = decompose(d_r1)
    s_wrong = s_r1.flatten(2).index_select(2, pos_perm).reshape_as(s_r1)
    d_wrong = g_r1 + s_wrong
    del g_r1, s_r1, s_wrong

    d_r1_cal = apply_scalar_amplitude_gains(
        d_r1, float(gains_r1["gain_global"]), float(gains_r1["gain_spatial"])
    )
    d_r0_cal = apply_scalar_amplitude_gains(
        d_r0, float(gains_r0["gain_global"]), float(gains_r0["gain_spatial"])
    )
    d_mean = torch.zeros_like(d_r1)

    deltas_by_mode = {
        "r0": d_r0,
        "r1": d_r1,
        "r1_cal": d_r1_cal,
        "r0_cal": d_r0_cal,
        "shuffled": d_shuf,
        "train_mean": d_mean,
        "random": d_rand,
        "wrong_position": d_wrong,
    }

    eval_y_indices = y_bank.indices_for(eval_ids)
    n_eval = len(eval_ids)

    # Compute per-item latent metrics & pooled centered vectors in batches on device
    per_mode_trial: dict[str, dict[str, list[np.ndarray]]] = {
        m: {
            "loss": [],
            "global_nmse": [],
            "spatial_nmse": [],
            "global_centered_cos": [],
            "patch_centered_cos": [],
            "residual_patch_cos": [],
            "residual_localization_margin": [],
            "residual_localization_2way": [],
            "pred_residual_rms": [],
            "target_spatial_rms": [],
            "residual_rms_ratio": [],
        }
        for m in EVAL_MODES
    }
    pooled_pred: dict[str, list[np.ndarray]] = {m: [] for m in EVAL_MODES}
    pooled_targ: list[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, n_eval, batch_size):
            stop = min(start + batch_size, n_eval)
            t_raw = y_bank.gather_fp32(eval_y_indices[start:stop], device)
            t_delta = t_raw - y_mean_dev
            gt, _ = decompose(t_delta)
            pooled_targ.append(gt.squeeze(-1).squeeze(-1).cpu().numpy())

            # Flatten target per-patch centered vectors for patch_centered_cos
            t_patch = t_delta.flatten(2).transpose(1, 2)  # [B, 256, 1024]
            t_patch_unit = F.normalize(t_patch, dim=-1, eps=1e-12)

            for m in EVAL_MODES:
                dm = deltas_by_mode[m][start:stop].to(device, dtype=torch.float32)
                lat_m, _ = f3._latent(dm, t_raw, ref)
                gm, _ = decompose(dm)
                g_vec = gm.squeeze(-1).squeeze(-1)
                pooled_pred[m].append(g_vec.cpu().numpy())

                # Global centered cosine (0 when pred == 0)
                gnorm = g_vec.norm(dim=-1)
                tnorm = gt.squeeze(-1).squeeze(-1).norm(dim=-1).clamp_min(1e-12)
                gcos = torch.where(
                    gnorm > 1e-12,
                    (g_vec * gt.squeeze(-1).squeeze(-1)).sum(dim=-1) / (gnorm.clamp_min(1e-12) * tnorm),
                    torch.zeros_like(gnorm),
                )
                # Per-patch centered cosine (0 when pred == 0)
                p_patch = dm.flatten(2).transpose(1, 2)
                p_norm = p_patch.norm(dim=-1, keepdim=True)
                p_unit = torch.where(
                    p_norm > 1e-12, p_patch / p_norm.clamp_min(1e-12), torch.zeros_like(p_patch)
                )
                pcos = (p_unit * t_patch_unit).sum(dim=-1).mean(dim=-1)

                lg = lat_m["global_nmse"]
                ls = lat_m["spatial_nmse"]
                loss_v = 0.25 * lg + ls
                rms_ratio = lat_m["pred_residual_rms"] / lat_m["target_spatial_rms"].clamp_min(1e-12)

                buf = per_mode_trial[m]
                buf["loss"].append(loss_v.cpu().numpy())
                buf["global_nmse"].append(lg.cpu().numpy())
                buf["spatial_nmse"].append(ls.cpu().numpy())
                buf["global_centered_cos"].append(gcos.cpu().numpy())
                buf["patch_centered_cos"].append(pcos.cpu().numpy())
                buf["residual_patch_cos"].append(lat_m["residual_patch_cos"].cpu().numpy())
                buf["residual_localization_margin"].append(
                    lat_m["residual_localization_margin"].cpu().numpy()
                )
                buf["residual_localization_2way"].append(
                    lat_m["residual_localization_2way"].cpu().numpy()
                )
                buf["pred_residual_rms"].append(lat_m["pred_residual_rms"].cpu().numpy())
                buf["target_spatial_rms"].append(lat_m["target_spatial_rms"].cpu().numpy())
                buf["residual_rms_ratio"].append(rms_ratio.cpu().numpy())

    # Aggregate to unique-image level (1 unit per unique image for paired image-level bootstrap!)
    per_mode_img: dict[str, dict[str, np.ndarray]] = {}
    summary_by_mode: dict[str, dict[str, Any]] = {}
    targ_mat = np.concatenate(pooled_targ, axis=0)
    # Deduplicate target pooled matrix per unique image for exact-image retrieval
    first_idx_by_img: dict[str, list[int]] = {}
    for idx, iid in enumerate(eval_ids):
        first_idx_by_img.setdefault(iid, []).append(idx)
    first_trial_positions = np.array([first_idx_by_img[iid][0] for iid in ordered_unique_ids], dtype=np.int64)
    targ_unique = targ_mat[first_trial_positions]
    eval_img_to_u = {iid: idx for idx, iid in enumerate(ordered_unique_ids)}
    all_trial_target_u_idx = np.array([eval_img_to_u[iid] for iid in eval_ids], dtype=np.int64)
    targ_unique_unit = unit_rows(targ_unique)

    for m in EVAL_MODES:
        per_mode_img[m] = {}
        msum: dict[str, Any] = {}
        first_trial_sum: dict[str, Any] = {}
        all_trial_sum: dict[str, Any] = {}
        for k, chunks in per_mode_trial[m].items():
            raw_arr = np.concatenate(chunks, axis=0).astype(np.float64)
            img_arr = aggregate_per_unique_image(raw_arr, eval_ids, ordered_unique_ids)
            first_arr = raw_arr[first_trial_positions]
            per_mode_img[m][k] = img_arr
            msum[k] = float(img_arr.mean())
            first_trial_sum[k] = float(first_arr.mean())
            all_trial_sum[k] = float(raw_arr.mean())
            all_trial_sum[f"{k}_image_avg"] = float(img_arr.mean())

        pred_mat = np.concatenate(pooled_pred[m], axis=0)
        if average_by_image:
            pred_first = np.stack([pred_mat[first_idx_by_img[iid]].mean(axis=0) for iid in ordered_unique_ids])
        else:
            pred_first = pred_mat[first_trial_positions]
        er = effective_rank_from_vectors(pred_first)
        msum["global_effective_rank"] = er["entropy_effective_rank"]
        msum["global_participation_ratio"] = er["participation_ratio"]
        # Exact-image retrieval on centered pooled native RAE embeddings:
        #   - first_trial: 1st trial per unique image (or averaged latent when average_by_image=True)
        #   - all_trial: every trial scored against the full unique-image gallery
        if m == "train_mean":
            chance_ret = {
                "n_gallery": len(ordered_unique_ids),
                "pairwise_2way": 0.5,
                "top1": 1.0 / len(ordered_unique_ids),
                "top5": min(1.0, 5.0 / len(ordered_unique_ids)),
                "top10": min(1.0, 10.0 / len(ordered_unique_ids)),
                "median_rank": float(len(ordered_unique_ids) / 2.0),
            }
            first_trial_sum["exact_image_retrieval"] = dict(chance_ret)
            all_trial_sum["exact_image_retrieval"] = {**chance_ret, "n_queries": len(eval_ids)}
        else:
            r_first, _ = retrieval_ranks(pred_first, targ_unique_unit, np.arange(len(targ_unique)))
            ret_first = retrieval_metrics_from_ranks(r_first)
            pw_first = pairwise_two_way(pred_first, targ_unique)
            first_trial_sum["exact_image_retrieval"] = {
                "n_gallery": len(ordered_unique_ids),
                "n_queries": len(ordered_unique_ids),
                "pairwise_2way": float(pw_first),
                "top1": float(ret_first["top1"]),
                "top5": float(ret_first["top5"]),
                "top10": float(ret_first["top10"]),
                "mrr": float(ret_first["mrr"]),
                "median_rank": float(np.median(r_first)),
            }
            r_all, _ = retrieval_ranks(pred_mat, targ_unique_unit, all_trial_target_u_idx)
            ret_all = retrieval_metrics_from_ranks(r_all)
            all_trial_sum["exact_image_retrieval"] = {
                "n_gallery": len(ordered_unique_ids),
                "n_queries": len(eval_ids),
                "top1": float(ret_all["top1"]),
                "top5": float(ret_all["top5"]),
                "top10": float(ret_all["top10"]),
                "mrr": float(ret_all["mrr"]),
                "median_rank": float(np.median(r_all)),
            }
        msum["exact_image_retrieval"] = first_trial_sum["exact_image_retrieval"]
        msum["first_trial"] = first_trial_sum
        msum["all_trial"] = all_trial_sum
        summary_by_mode[m] = msum

    # Paired image-level bootstrap CIs (2,000 draws) on key latent metrics
    ci_keys = (
        "loss",
        "global_nmse",
        "spatial_nmse",
        "global_centered_cos",
        "patch_centered_cos",
        "residual_patch_cos",
        "residual_localization_margin",
        "residual_localization_2way",
        "residual_rms_ratio",
    )
    comparisons = {}
    for cand in ("r1", "r1_cal", "r0", "r0_cal"):
        for ref_m in ("r0", "r0_cal", "train_mean", "shuffled", "random", "wrong_position"):
            if cand == ref_m:
                continue
            cname = f"{cand}_minus_{ref_m}"
            comparisons[cname] = {
                k: paired_image_bootstrap_ci(
                    per_mode_img[cand][k],
                    per_mode_img[ref_m][k],
                    n_draws=bootstrap_draws,
                    seed=deterministic_seed("latent_ci", regime_name, cname, k, base_seed=seed),
                )
                for k in ci_keys
            }

    # Gather exact native latent grids [len(render_ids), 1024, 16, 16] for actual RAE decoding
    # For single-trial val_holdout, take the first trial matching each render_id (consistent & deterministic)
    render_first_idx = [first_idx_by_img[iid][0] for iid in render_ids]
    render_latents: dict[str, torch.Tensor] = {}
    y_mu_cpu = ref.y_mean.float().cpu()
    render_latents["oracle"] = y_bank.gather_fp32(y_bank.indices_for(render_ids), "cpu")
    for m in EVAL_MODES:
        render_latents[m] = y_mu_cpu + deltas_by_mode[m][render_first_idx].float()

    # Keep per-image spatial_nmse & residual_patch_cos for render_ids for per-image CSV/JSON
    render_id_to_u = {iid: idx for idx, iid in enumerate(ordered_unique_ids)}
    render_u_idx = [render_id_to_u[iid] for iid in render_ids]
    per_image_latent_for_render = {
        f"{m}__{k}": per_mode_img[m][k][render_u_idx]
        for m in EVAL_MODES
        for k in ("loss", "global_nmse", "spatial_nmse", "residual_patch_cos", "residual_localization_margin")
    }

    report = {
        "regime": regime_name,
        "average_by_image": bool(average_by_image),
        "n_trials": int(len(trial_image_ids)),
        "n_unique_images": int(len(ordered_unique_ids)),
        "random_ubm_moments": rand_stats,
        "summary_by_mode": summary_by_mode,
        "paired_bootstrap_ci": comparisons,
    }
    return report, render_latents, per_image_latent_for_render


@torch.no_grad()
def _decode_and_evaluate_pixels(
    *,
    regime_name: str,
    rae: RecoveryRAE,
    render_ids: Sequence[str],
    cohort_12_ids: Sequence[str],
    image_map: Mapping[str, str],
    render_latents: Mapping[str, torch.Tensor],
    y_mean_grid: torch.Tensor,
    decode_batch_size: int,
    bootstrap_draws: int,
    seed: int,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, torch.Tensor], dict[str, dict[str, np.ndarray]]]:
    """Decode all rendered images via frozen RAE decode_raw() and compute pixel & ConvNeXt metrics."""
    n = len(render_ids)
    targets_list = []
    target_pils = []
    for iid in render_ids:
        _, t256 = _load_image_rgb_256(image_map[iid])
        targets_list.append(t256)
        target_pils.append(
            Image.fromarray((t256.permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8))
        )
    target_rgb = torch.stack(targets_list, dim=0)  # [N, 3, 256, 256] CPU

    mean_rgb, mean_raw_stats = decode_raw_with_stats(
        rae,
        y_mean_grid,
        batch_size=1,
        device=device,
        reject_nonfinite=True,
        label=f"{regime_name}/train_mean",
    )
    assert mean_rgb is not None
    decoded_rgb: dict[str, torch.Tensor] = {"original": target_rgb}
    decoder_raw_stats: dict[str, dict[str, Any]] = {}

    decode_modes = ("oracle", *EVAL_MODES)
    for m in decode_modes:
        if m == "train_mean":
            decoded_rgb[m] = mean_rgb.expand(n, -1, -1, -1).contiguous()
            decoder_raw_stats[m] = mean_raw_stats
            continue
        lat = render_latents[m]
        rgb_m, raw_stats = decode_raw_with_stats(
            rae,
            lat,
            batch_size=decode_batch_size,
            device=device,
            reject_nonfinite=True,
            label=f"{regime_name}/{m}",
        )
        assert rgb_m is not None
        decoded_rgb[m] = rgb_m
        decoder_raw_stats[m] = raw_stats

    # Independent ConvNeXt-Base embeddings for target + every decoded condition
    print(f"[S6.2:Pixel:{regime_name}] Computing pixel metrics + ConvNeXt-Base on n={n} images...", flush=True)
    conv_target = encode_independent_convnext(target_pils, device=str(device), batch_size=32).numpy()
    conv_target_unit = conv_target / np.maximum(np.linalg.norm(conv_target, axis=1, keepdims=True), 1e-12)

    per_mode_pix: dict[str, dict[str, np.ndarray]] = {}
    summary_76: dict[str, dict[str, float]] = {}
    summary_12: dict[str, dict[str, float]] = {}
    idx_12 = [render_ids.index(i) for i in cohort_12_ids]

    for m in decode_modes:
        rgb_m = decoded_rgb[m]
        # Reuse train_stage3f_recovery._layout (wraps paired._pixel_metrics + multi-scale residual cos!)
        scores = f3._layout(rgb_m, target_rgb, mean_rgb)
        # ConvNeXt correspondence
        if m == "train_mean":
            p_pil = Image.fromarray(
                (mean_rgb[0].permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
            )
            cm = encode_independent_convnext([p_pil], device=str(device), batch_size=1).numpy()
            cm = np.repeat(cm, n, axis=0)
        else:
            pils = [
                Image.fromarray(
                    (rgb_m[i].permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
                )
                for i in range(n)
            ]
            cm = encode_independent_convnext(pils, device=str(device), batch_size=32).numpy()
        cm_unit = cm / np.maximum(np.linalg.norm(cm, axis=1, keepdims=True), 1e-12)
        conv_cos = (cm_unit * conv_target_unit).sum(axis=1).astype(np.float64)
        scores["convnext_cos"] = conv_cos
        per_mode_pix[m] = {k: np.asarray(v, dtype=np.float64) for k, v in scores.items()}

        keep_keys = (
            "pixel_pearson_r",
            "ssim",
            "pixel_mae",
            "pixel_residual_pearson_r",
            "pixel_residual_normalized_mse",
            "rgb_4x4_residual_cos",
            "luma_4x4_residual_cos",
            "edge_4x4_residual_cos",
            "rgb_2x2_residual_cos",
            "luma_2x2_residual_cos",
            "rgb_8x8_residual_cos",
            "luma_8x8_residual_cos",
            "luma_3x3_corr",
            "convnext_cos",
        )
        s76 = {k: float(per_mode_pix[m][k].mean()) for k in keep_keys}
        s76["convnext_pairwise_2way"] = 0.5 if m == "train_mean" else float(pairwise_two_way(cm, conv_target))
        summary_76[m] = s76

        s12 = {k: float(per_mode_pix[m][k][idx_12].mean()) for k in keep_keys}
        s12["convnext_pairwise_2way"] = (
            0.5 if m == "train_mean" else float(pairwise_two_way(cm[idx_12], conv_target[idx_12]))
        )
        summary_12[m] = s12

    pix_ci_keys = (
        "pixel_pearson_r",
        "ssim",
        "pixel_residual_pearson_r",
        "rgb_4x4_residual_cos",
        "luma_4x4_residual_cos",
        "edge_4x4_residual_cos",
        "convnext_cos",
    )
    comparisons = {}
    for cand in ("r1", "r1_cal", "r0", "r0_cal"):
        for ref_m in ("r0", "r0_cal", "train_mean", "shuffled", "random", "wrong_position"):
            if cand == ref_m:
                continue
            cname = f"{cand}_minus_{ref_m}"
            comparisons[cname] = {
                k: paired_image_bootstrap_ci(
                    per_mode_pix[cand][k],
                    per_mode_pix[ref_m][k],
                    n_draws=bootstrap_draws,
                    seed=deterministic_seed("pixel_ci", regime_name, cname, k, base_seed=seed),
                )
                for k in pix_ci_keys
            }

    pixel_report = {
        "regime": regime_name,
        "n_rendered": n,
        "n_historical": len(cohort_12_ids),
        "n_additional": n - len(cohort_12_ids),
        "decoder_raw_stats": decoder_raw_stats,
        "summary_all_rendered": summary_76,
        "summary_historical_12": summary_12,
        "paired_bootstrap_ci": comparisons,
    }
    return pixel_report, decoded_rgb, per_mode_pix


def _render_grid_image(
    *,
    decoded_rgb: Mapping[str, torch.Tensor],
    row_indices: Sequence[int],
    row_labels: Sequence[str],
    out_png: Path,
    out_jpg: Path | None = None,
    tile: int = 160,
    pad: int = 4,
    header_h: int = 28,
    label_w: int = 110,
) -> None:
    cols = len(RENDER_COLUMNS)
    rows = len(row_indices)
    width = label_w + cols * tile + (cols + 1) * pad
    height = header_h + rows * tile + (rows + 1) * pad
    canvas = Image.new("RGB", (width, height), (22, 22, 22))
    draw = ImageDraw.Draw(canvas)

    for c_idx, (_, col_title) in enumerate(RENDER_COLUMNS):
        x = label_w + pad + c_idx * (tile + pad) + 4
        draw.text((x, 7), col_title, fill=(240, 240, 240))

    for r_pos, (r_idx, lbl) in enumerate(zip(row_indices, row_labels, strict=True)):
        y = header_h + pad + r_pos * (tile + pad)
        draw.text((6, y + tile // 2 - 6), lbl[:15], fill=(220, 220, 220))
        for c_idx, (m_key, _) in enumerate(RENDER_COLUMNS):
            x = label_w + pad + c_idx * (tile + pad)
            arr = (
                decoded_rgb[m_key][r_idx]
                .permute(1, 2, 0)
                .numpy()
                .clip(0.0, 1.0)
                * 255.0
            ).round().astype(np.uint8)
            im = Image.fromarray(arr).resize((tile, tile), Image.Resampling.BICUBIC)
            canvas.paste(im, (x, y))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    if out_jpg is not None:
        canvas.save(out_jpg, quality=88, optimize=True)


def _write_per_image_csv(
    path: Path,
    render_ids: Sequence[str],
    cohort_12_set: set[str],
    lat_metrics: Mapping[str, np.ndarray],
    pix_metrics: Mapping[str, Mapping[str, np.ndarray]],
) -> None:
    cols = ["image_id", "cohort"]
    lat_keys = sorted(lat_metrics.keys())
    pix_pairs = [
        (m, k)
        for m in ("oracle", *EVAL_MODES)
        for k in ("pixel_pearson_r", "ssim", "pixel_residual_pearson_r", "luma_4x4_residual_cos", "convnext_cos")
    ]
    cols.extend([f"lat__{k}" for k in lat_keys])
    cols.extend([f"pix__{m}__{k}" for m, k in pix_pairs])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i, iid in enumerate(render_ids):
            row = [iid, "historical_12" if iid in cohort_12_set else "sampled_64"]
            row.extend([f"{float(lat_metrics[k][i]):.6f}" for k in lat_keys])
            row.extend([f"{float(pix_metrics[m][k][i]):.6f}" for m, k in pix_pairs])
            w.writerow(row)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.perf_counter()
    _enforce_fp32_no_tf32()
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.rae_cache_dir.mkdir(parents=True, exist_ok=True)
    args.token_cache_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[S6.2] Starting Stage 6.2 Native-RAE on device={device} | "
        f"TF32_matmul={torch.backends.cuda.matmul.allow_tf32} "
        f"TF32_cudnn={torch.backends.cudnn.allow_tf32}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 1. Load & SHA-256 verify Stage 6.1 EEG neuro cache + exact splits
    # ------------------------------------------------------------------
    neuro = json.loads(args.neuro_cache_json.read_text())
    neuro_st_path = Path(neuro["safetensors_path"])
    neuro_sha = verify_tensor_cache_sha256(neuro_st_path, neuro.get("tensor_sha256"), label="neuro cache")
    neuro_st = load_safetensors_np(str(neuro_st_path))
    train_x = torch.from_numpy(neuro_st["train_x"])
    val_h_x = torch.from_numpy(neuro_st["val_holdout_x"])
    val_m_x = torch.from_numpy(neuro_st["val_multirep_x"])
    pos_single = torch.from_numpy(neuro_st["channel_positions_mni_m"]).float()

    for name, arr in (("train_x", train_x), ("val_holdout_x", val_h_x), ("val_multirep_x", val_m_x), ("pos", pos_single)):
        if not torch.isfinite(arr).all():
            raise ValueError(f"Nonfinite values in neuro cache tensor {name}")

    train_rows = list(neuro["train_rows"])
    val_h_rows = list(neuro["val_holdout_rows"])
    val_m_rows = list(neuro["val_multirep_rows"])
    train_ids = [str(r["image_id"]) for r in train_rows]
    val_h_ids = [str(r["image_id"]) for r in val_h_rows]
    val_m_ids = [str(r["image_id"]) for r in val_m_rows]
    reserved_test_ids = [str(i) for i in neuro.get("complete_reserved_image_ids", [])]

    manifest = RecordingManifest.read(args.manifest)
    image_map: dict[str, str] = {}
    for tr in manifest.trials:
        if tr.image_id is not None and tr.image_path is not None:
            image_map.setdefault(str(tr.image_id), str(tr.image_path))
    for r in train_rows + val_h_rows + val_m_rows:
        image_map.setdefault(str(r["image_id"]), str(r["stimulus_path"]))

    # Exact Stage 6.1 disjoint image partitions (seed 20260501)
    forbidden_eval_ids = sorted(set(val_h_ids) | set(val_m_ids) | set(reserved_test_ids))
    splits = partition_development_images_disjoint(
        train_ids,
        select_fraction=0.10,
        calib_fraction=0.10,
        seed=int(args.split_seed),
        forbidden_eval_ids=forbidden_eval_ids,
    )
    fit_idx = splits["train_fit_trial_indices"]
    sel_idx = splits["dev_select_trial_indices"]
    cal_idx = splits["dev_calib_trial_indices"]

    # Authoritative official test partition exclusion check (manifest + BEP044 stimuli.tsv)
    dev_all_ids = set(train_ids) | set(val_h_ids) | set(val_m_ids)
    all_used_ids = sorted(dev_all_ids)
    official_test_report = verify_official_test_exclusion(
        manifest_path=args.manifest,
        dev_image_ids=all_used_ids,
        neuro_meta=neuro,
        things_root=args.things_root,
    )
    print(
        f"[S6.2:Integrity] Authoritative official test exclusion verified: "
        f"official_test_images={official_test_report['authoritative_official_test_image_count']}, "
        f"overlap={official_test_report['official_test_id_overlap_count']}",
        flush=True,
    )
    print(f"[S6.2:Integrity] Hashing {len(all_used_ids)} unique stimulus source images...", flush=True)
    source_hashes = {iid: sha256_file(image_map[iid]) for iid in all_used_ids}

    # Check zero image-ID AND zero JPEG content-SHA256 overlap across train_fit / dev_select / dev_calib / dev_eval
    overlap_report = verify_disjoint_content_hashes(
        {
            "train_fit": splits["train_fit_image_ids"],
            "dev_select": splits["dev_select_image_ids"],
            "dev_calib": splits["dev_calib_image_ids"],
            "dev_eval_union": sorted(set(val_h_ids) | set(val_m_ids)),
        },
        source_hashes,
    )
    print(f"[S6.2:Integrity] Zero ID & JPEG content-hash overlap verified: {overlap_report['unique_image_counts']}", flush=True)

    # ------------------------------------------------------------------
    # 2. Load & verify pinned RecoveryRAE("large") @ de59cdf32cc515014081afcfc3ec24d82605b7fb
    # ------------------------------------------------------------------
    rae = f3._decoder(str(device))
    rae.load()
    rae.model.requires_grad_(False).eval()
    assert_all_frozen(rae.model, label="RecoveryRAE_large")
    rae_state_sha_init = model_state_dict_sha256(rae.model)
    print(
        f"[S6.2:RAE] Loaded pinned RecoveryRAE('large') rev={rae.revision} "
        f"weights_sha={rae.weights_sha256[:16]} state_sha={rae_state_sha_init[:16]}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 3. Pre-training 12-image native RAE oracle gate (PixR>=0.85, SSIM>=0.43)
    # ------------------------------------------------------------------
    cohort_12_ids, oracle_12_report = _run_pretraining_12_image_oracle(
        rae=rae,
        cohort_json=args.cohort_json,
        image_map=image_map,
        out_dir=args.output_dir,
        decode_batch_size=min(12, int(args.decode_batch_size)),
    )

    # Sample 64 additional distinct shared validation IDs deterministically (seed 20260501)
    shared_val_ids = sorted(set(val_h_ids) & set(val_m_ids))
    missing_12 = [i for i in cohort_12_ids if i not in set(shared_val_ids)]
    if missing_12:
        raise ValueError(f"Historical 12-image cohort IDs not in shared validation IDs: {missing_12}")
    candidate_pool = [i for i in shared_val_ids if i not in set(cohort_12_ids)]
    rng_64 = np.random.default_rng(int(args.split_seed))
    extra_idx = sorted(rng_64.choice(len(candidate_pool), size=int(args.extra_render_count), replace=False).tolist())
    extra_64_ids = [candidate_pool[i] for i in extra_idx]
    render_76_ids = list(cohort_12_ids) + list(extra_64_ids)
    assert len(render_76_ids) == 12 + int(args.extra_render_count) and len(set(render_76_ids)) == len(render_76_ids)

    # ------------------------------------------------------------------
    # 4. Unique-image FP16 RAE target bank (no per-trial duplication)
    # ------------------------------------------------------------------
    y_bank = _load_or_extract_rae_bank(
        rae=rae,
        image_map=image_map,
        all_image_ids=all_used_ids,
        source_hashes=source_hashes,
        cache_dir=args.rae_cache_dir,
        batch_size=32,
    )
    rae_state_sha_post_extract = model_state_dict_sha256(rae.model)
    if rae_state_sha_post_extract != rae_state_sha_init:
        raise RuntimeError("Frozen RecoveryRAE weights changed during target extraction!")

    # Move RAE to CPU during UBM extraction & readout training to keep VRAM spotless (never execute decoder in training!)
    rae.model.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 5. Extract & verify frozen UBM tokens (R0 & R1) with ordering check
    # ------------------------------------------------------------------
    x_by_split = {
        "train_fit": train_x[fit_idx],
        "dev_select": train_x[sel_idx],
        "dev_calib": train_x[cal_idx],
        "val_holdout": val_h_x,
        "val_multirep": val_m_x,
    }
    def _row_sample_id(r: Mapping[str, Any]) -> str:
        if r.get("sample_id"):
            return str(r["sample_id"])
        rec = r.get("recording_id", [])
        rec_s = "/".join(str(x) for x in rec) if isinstance(rec, (list, tuple)) else str(rec)
        return f"{rec_s}@{r.get('start_sample', '')}:{r.get('onset_sample', '')}"

    split_trial_identities = {
        "train_fit": [(_row_sample_id(train_rows[i]), str(train_rows[i]["image_id"])) for i in fit_idx],
        "dev_select": [(_row_sample_id(train_rows[i]), str(train_rows[i]["image_id"])) for i in sel_idx],
        "dev_calib": [(_row_sample_id(train_rows[i]), str(train_rows[i]["image_id"])) for i in cal_idx],
        "val_holdout": [(_row_sample_id(r), str(r["image_id"])) for r in val_h_rows],
        "val_multirep": [(_row_sample_id(r), str(r["image_id"])) for r in val_m_rows],
    }
    prep_meta = neuro.get("preprocessing") or {
        "duration_s": neuro.get("duration_s"),
        "onset_offset_s": neuro.get("onset_offset_s"),
        "frequency_hz": neuro.get("frequency_hz"),
        "holdout": neuro.get("holdout"),
        "subject": neuro.get("subject"),
    }
    prep_digest = digest(prep_meta)
    channel_names = [str(c) for c in neuro["channels"]]

    tokens_r0, tok_meta_r0 = _extract_or_load_ubm_tokens(
        backbone_name="r0",
        a0_artifact_dir=args.a0_artifact_dir,
        expected_a0_sha256=args.expected_a0_sha256,
        x_by_split=x_by_split,
        pos_single=pos_single,
        split_trial_identities=split_trial_identities,
        neuro_cache_sha256=neuro_sha,
        preprocessing_digest=prep_digest,
        channel_names=channel_names,
        token_cache_dir=args.token_cache_dir,
        device=device,
    )
    tokens_r1, tok_meta_r1 = _extract_or_load_ubm_tokens(
        backbone_name="r1",
        a0_artifact_dir=args.a0_artifact_dir,
        expected_a0_sha256=args.expected_a0_sha256,
        x_by_split=x_by_split,
        pos_single=pos_single,
        split_trial_identities=split_trial_identities,
        neuro_cache_sha256=neuro_sha,
        preprocessing_digest=prep_digest,
        channel_names=channel_names,
        token_cache_dir=args.token_cache_dir,
        device=device,
    )
    if (
        tok_meta_r0["token_geometry"]["n_channels"] != tok_meta_r1["token_geometry"]["n_channels"]
        or tok_meta_r0["token_geometry"]["n_times"] != tok_meta_r1["token_geometry"]["n_times"]
        or tok_meta_r0["token_geometry"]["token_dim"] != tok_meta_r1["token_geometry"]["token_dim"]
        or tok_meta_r0["token_geometry"]["token_order"] != tok_meta_r1["token_geometry"]["token_order"]
    ):
        raise RuntimeError("R0 and R1 UBM token geometries disagree!")

    # Free raw EEG arrays now that bound FP16 UBM tokens are loaded
    del train_x, val_h_x, val_m_x, x_by_split
    gc.collect()

    # ------------------------------------------------------------------
    # 6. Train ONLY two matched readouts (R0 & R1) — identically initialized
    # ------------------------------------------------------------------
    geom = tok_meta_r0["token_geometry"]
    model_kwargs = {
        "n_channels": int(geom["n_channels"]),
        "n_times": int(geom["n_times"]),
        "in_dim": int(geom["token_dim"]),
        **READOUT_CFG,
    }
    train_fit_y_idx = y_bank.indices_for([train_ids[i] for i in fit_idx])
    dev_select_y_idx = y_bank.indices_for([train_ids[i] for i in sel_idx])
    dev_calib_y_idx = y_bank.indices_for([train_ids[i] for i in cal_idx])

    script_sha = sha256_file(Path(__file__).resolve())
    common_binding = {
        "stage": "6.2",
        "model_kwargs": model_kwargs,
        "train_cfg": {**TRAIN_CFG, "epochs": int(args.epochs), "batch_size": int(args.batch_size), "seed": int(args.train_seed)},
        "split_seed": int(args.split_seed),
        "split_digests": {
            k: digest(splits[f"{k}_image_ids"]) for k in ("train_fit", "dev_select", "dev_calib")
        },
        "rae_bank_binding_digest": y_bank.binding_digest(),
        "script_sha256": script_sha,
    }

    model_r0, receipt_r0, curve_r0 = _train_or_reuse_readout(
        run_name="r0_ubm_v0_1",
        out_dir=args.output_dir,
        x_train_fit=tokens_r0["train_fit"],
        y_idx_train_fit=train_fit_y_idx,
        x_dev_select=tokens_r0["dev_select"],
        y_idx_dev_select=dev_select_y_idx,
        y_unique_grids=y_bank.grids,
        model_kwargs=model_kwargs,
        train_seed=int(args.train_seed),
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        run_binding={
            **common_binding,
            "run_name": "r0_ubm_v0_1",
            "backbone_checkpoint_sha256": tok_meta_r0["backbone_checkpoint_sha256"],
            "tokens_sha256": tok_meta_r0["tokens_sha256"],
        },
        device=device,
    )
    model_r1, receipt_r1, curve_r1 = _train_or_reuse_readout(
        run_name="r1_a0_lplora",
        out_dir=args.output_dir,
        x_train_fit=tokens_r1["train_fit"],
        y_idx_train_fit=train_fit_y_idx,
        x_dev_select=tokens_r1["dev_select"],
        y_idx_dev_select=dev_select_y_idx,
        y_unique_grids=y_bank.grids,
        model_kwargs=model_kwargs,
        train_seed=int(args.train_seed),
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        run_binding={
            **common_binding,
            "run_name": "r1_a0_lplora",
            "backbone_checkpoint_sha256": tok_meta_r1["backbone_checkpoint_sha256"],
            "tokens_sha256": tok_meta_r1["tokens_sha256"],
        },
        device=device,
    )
    if receipt_r0["init_parameters_sha256"] != receipt_r1["init_parameters_sha256"]:
        raise RuntimeError(
            f"R0 and R1 initialization mismatch! R0={receipt_r0['init_parameters_sha256']} "
            f"vs R1={receipt_r1['init_parameters_sha256']}"
        )

    # ------------------------------------------------------------------
    # 7. Fit exactly two nonnegative scalar amplitude gains on dev_calib
    # ------------------------------------------------------------------
    gains_r0 = fit_scalar_amplitude_gains_streaming(
        model_r0, tokens_r0["dev_calib"], y_bank.grids, dev_calib_y_idx, batch_size=int(args.batch_size)
    )
    gains_r1 = fit_scalar_amplitude_gains_streaming(
        model_r1, tokens_r1["dev_calib"], y_bank.grids, dev_calib_y_idx, batch_size=int(args.batch_size)
    )
    write_json(args.output_dir / "r0_ubm_v0_1" / "gains.json", {**gains_r0, "checkpoint_sha256": receipt_r0["checkpoint_sha256"]})
    write_json(args.output_dir / "r1_a0_lplora" / "gains.json", {**gains_r1, "checkpoint_sha256": receipt_r1["checkpoint_sha256"]})
    print(
        f"[S6.2:Calib] R0 gains=(global={gains_r0['gain_global']:.4f}, spatial={gains_r0['gain_spatial']:.4f}) | "
        f"R1 gains=(global={gains_r1['gain_global']:.4f}, spatial={gains_r1['gain_spatial']:.4f})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 8. Evaluate ALL development galleries (1-trial & trial-averaged)
    # ------------------------------------------------------------------
    lat_1tr, lat_render_1tr, per_img_lat_1tr = _evaluate_latent_gallery(
        regime_name="val_holdout_1tr",
        model_r0=model_r0,
        model_r1=model_r1,
        gains_r0=gains_r0,
        gains_r1=gains_r1,
        x_r0=tokens_r0["val_holdout"],
        x_r1=tokens_r1["val_holdout"],
        x_r1_train_fit=tokens_r1["train_fit"],
        trial_image_ids=val_h_ids,
        y_bank=y_bank,
        average_by_image=False,
        render_ids=render_76_ids,
        seed=int(args.split_seed),
        bootstrap_draws=int(args.bootstrap_draws),
        batch_size=int(args.batch_size),
        device=device,
    )
    lat_avg, lat_render_avg, per_img_lat_avg = _evaluate_latent_gallery(
        regime_name="val_multirep_avg",
        model_r0=model_r0,
        model_r1=model_r1,
        gains_r0=gains_r0,
        gains_r1=gains_r1,
        x_r0=tokens_r0["val_multirep"],
        x_r1=tokens_r1["val_multirep"],
        x_r1_train_fit=tokens_r1["train_fit"],
        trial_image_ids=val_m_ids,
        y_bank=y_bank,
        average_by_image=True,
        render_ids=render_76_ids,
        seed=int(args.split_seed),
        bootstrap_draws=int(args.bootstrap_draws),
        batch_size=int(args.batch_size),
        device=device,
    )

    # Free readouts & tokens before bringing frozen RAE back to GPU for decoding
    y_mean_grid = model_r1.y_mean.detach().cpu().clone()
    del model_r0, model_r1, tokens_r0, tokens_r1
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 9. Decode actual images with frozen RAE decode_raw() & render grids
    # ------------------------------------------------------------------
    rae.model.to(device).eval()
    rae_state_sha_pre_decode = model_state_dict_sha256(rae.model)
    if rae_state_sha_pre_decode != rae_state_sha_init:
        raise RuntimeError("Frozen RecoveryRAE weights mutated before evaluation decoding!")

    pix_1tr, rgb_1tr, per_img_pix_1tr = _decode_and_evaluate_pixels(
        regime_name="val_holdout_1tr",
        rae=rae,
        render_ids=render_76_ids,
        cohort_12_ids=cohort_12_ids,
        image_map=image_map,
        render_latents=lat_render_1tr,
        y_mean_grid=y_mean_grid,
        decode_batch_size=int(args.decode_batch_size),
        bootstrap_draws=int(args.bootstrap_draws),
        seed=int(args.split_seed),
        device=device,
    )
    pix_avg, rgb_avg, per_img_pix_avg = _decode_and_evaluate_pixels(
        regime_name="val_multirep_avg",
        rae=rae,
        render_ids=render_76_ids,
        cohort_12_ids=cohort_12_ids,
        image_map=image_map,
        render_latents=lat_render_avg,
        y_mean_grid=y_mean_grid,
        decode_batch_size=int(args.decode_batch_size),
        bootstrap_draws=int(args.bootstrap_draws),
        seed=int(args.split_seed),
        device=device,
    )

    rae_state_sha_post_decode = model_state_dict_sha256(rae.model)
    if rae_state_sha_post_decode != rae_state_sha_init:
        raise RuntimeError("Frozen RecoveryRAE weights mutated during evaluation decoding!")

    # Render actual reconstruction grids (12-image historical + 64-image additional in 4x16 pages + full sheet)
    grids_dir = args.output_dir / "grids"
    cohort_12_set = set(cohort_12_ids)
    for reg_tag, decoded_map in (("1tr", rgb_1tr), ("avg", rgb_avg)):
        _render_grid_image(
            decoded_rgb=decoded_map,
            row_indices=list(range(12)),
            row_labels=cohort_12_ids,
            out_png=grids_dir / f"cohort12_{reg_tag}.png",
            out_jpg=grids_dir / f"cohort12_{reg_tag}_preview.jpg",
            tile=160,
        )
        # 64 additional images: 4 readable 16-row pages + full 64-row compact JPEG
        extra_indices = list(range(12, len(render_76_ids)))
        for page in range(4):
            sl = extra_indices[page * 16 : (page + 1) * 16]
            if not sl:
                continue
            _render_grid_image(
                decoded_rgb=decoded_map,
                row_indices=sl,
                row_labels=[render_76_ids[i] for i in sl],
                out_png=grids_dir / f"extra64_{reg_tag}_page{page + 1}.png",
                out_jpg=grids_dir / f"extra64_{reg_tag}_page{page + 1}_preview.jpg",
                tile=144,
            )
        _render_grid_image(
            decoded_rgb=decoded_map,
            row_indices=extra_indices,
            row_labels=[render_76_ids[i] for i in extra_indices],
            out_png=grids_dir / f"extra64_{reg_tag}_full.png",
            out_jpg=grids_dir / f"extra64_{reg_tag}_full_preview.jpg",
            tile=96,
        )

    # Save per-image CSVs
    _write_per_image_csv(
        args.output_dir / "per_image_metrics_1tr.csv",
        render_76_ids,
        cohort_12_set,
        per_img_lat_1tr,
        per_img_pix_1tr,
    )
    _write_per_image_csv(
        args.output_dir / "per_image_metrics_avg.csv",
        render_76_ids,
        cohort_12_set,
        per_img_lat_avg,
        per_img_pix_avg,
    )

    # ------------------------------------------------------------------
    # 10. Strict Promotion Gate Evaluation (Section 5)
    # ------------------------------------------------------------------
    promotion_gates = {}
    for reg_key, lat_rep, pix_rep in (
        ("val_holdout_1tr", lat_1tr, pix_1tr),
        ("val_multirep_avg", lat_avg, pix_avg),
    ):
        promotion_gates[reg_key] = {}
        for cand in ("r1", "r1_cal"):
            ci_r0 = {**lat_rep["paired_bootstrap_ci"][f"{cand}_minus_r0"], **pix_rep["paired_bootstrap_ci"][f"{cand}_minus_r0"]}
            ci_mean = {
                **lat_rep["paired_bootstrap_ci"][f"{cand}_minus_train_mean"],
                **pix_rep["paired_bootstrap_ci"][f"{cand}_minus_train_mean"],
            }
            ci_shuf = {
                **lat_rep["paired_bootstrap_ci"][f"{cand}_minus_shuffled"],
                **pix_rep["paired_bootstrap_ci"][f"{cand}_minus_shuffled"],
            }
            promotion_gates[reg_key][cand] = evaluate_stage6_2_promotion_gate(
                ci_vs_r0=ci_r0,
                ci_vs_mean=ci_mean,
                ci_vs_shuffled=ci_shuf,
                candidate_name=cand,
                decoded_residual_metric="pixel_residual_pearson_r",
            )

    overall_promote = bool(
        promotion_gates["val_multirep_avg"]["r1"]["promote"]
        or promotion_gates["val_multirep_avg"]["r1_cal"]["promote"]
    )
    overall_verdict = (
        "PROMOTE R1"
        if overall_promote
        else "DO NOT PROMOTE R1 — RETAIN RUN A AS SEMANTIC INCUMBENT"
    )

    final_report = {
        "stage": "6.2",
        "title": "Stage 6.2 — Fix, Stabilize, Optimize (Canonical Native-RAE Reconstruction)",
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "config": {
            "readout": model_kwargs,
            "training": {
                **TRAIN_CFG,
                "epochs": int(args.epochs),
                "batch_size": int(args.batch_size),
                "seed": int(args.train_seed),
            },
            "split_seed": int(args.split_seed),
            "bootstrap_draws": int(args.bootstrap_draws),
            "fp32_only": True,
            "tf32_disabled": True,
        },
        "integrity": {
            "neuro_cache_sha256": neuro_sha,
            "overlap_report": overlap_report,
            "official_test_exclusion": official_test_report,
            "official_test_untouched": official_test_report["official_test_untouched"],
            "rae_model_id": RELEASES["large"][0],
            "rae_revision": RELEASES["large"][1],
            "rae_weights_sha256": RELEASES["large"][3],
            "rae_state_sha256_init": rae_state_sha_init,
            "rae_state_sha256_post_extract": rae_state_sha_post_extract,
            "rae_state_sha256_post_decode": rae_state_sha_post_decode,
            "rae_frozen_verified": (
                rae_state_sha_init == rae_state_sha_post_extract == rae_state_sha_post_decode
            ),
            "rae_target_bank_binding_digest": y_bank.binding_digest(),
            "rae_target_bank_unique_images": len(y_bank.image_ids),
            "r0_tokens_meta": tok_meta_r0,
            "r1_tokens_meta": tok_meta_r1,
            "identical_readout_init_verified": (
                receipt_r0["init_parameters_sha256"] == receipt_r1["init_parameters_sha256"]
            ),
        },
        "oracle_12_pretraining": oracle_12_report,
        "rendered_cohorts": {
            "historical_12_ids": cohort_12_ids,
            "additional_64_ids": extra_64_ids,
            "total_rendered": len(render_76_ids),
        },
        "checkpoints": {
            "r0": receipt_r0,
            "r1": receipt_r1,
        },
        "learning_curves": {
            "r0": curve_r0,
            "r1": curve_r1,
        },
        "dev_calib_gains": {
            "r0": gains_r0,
            "r1": gains_r1,
        },
        "latent_evaluation": {
            "val_holdout_1tr": lat_1tr,
            "val_multirep_avg": lat_avg,
        },
        "pixel_evaluation": {
            "val_holdout_1tr": pix_1tr,
            "val_multirep_avg": pix_avg,
        },
        "promotion_gates": promotion_gates,
        "overall_promote": overall_promote,
        "overall_verdict": overall_verdict,
    }
    write_json(args.output_dir / "stage6_2_report.json", final_report)
    print(f"[S6.2] COMPLETE in {final_report['elapsed_s']:.1f}s | VERDICT: {overall_verdict}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
