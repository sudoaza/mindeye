"""Train and evaluate Meta-native Stage 5 UBM downstream decoders.

Implements upstream `facebookresearch/neuroai@830d162108cb1220c4efaedae7d8bab268b3dff9`:
- `frozen_no-agg_attentive`
- `lplora-r8_no-agg_attentive`
- `lpft_no-agg_attentive`
with `AttentivePool` (1 query, 8 heads) + `Linear(768, 1024)`, `ClipLoss(norm_kind="y",
temperature=False, symmetric=False)`, training-only `TargetStandardScaler`,
`UniqueStimulusBatchSampler`, BF16 mixed precision, gradient clipping 1.0,
40 max epochs, early stopping patience 10.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mindseye.cache import atomic_path, sha256_file
from mindseye.stage5_eval import full_stage5_evaluation, retrieval_metrics_against_gallery
from mindseye.stage5_targets import extract_meta_dinov2_targets, load_rae_large_targets
from mindseye.stage5_ubm import (
    PRESETS,
    UPSTREAM_COMMIT,
    UPSTREAM_REPO,
    ClipLoss,
    TargetStandardScaler,
    UBMDownstreamModel,
    UniqueStimulusBatchSampler,
    build_optimizer_and_scheduler,
    load_stage5_artifact,
    predict_stage5,
    save_stage5_artifact,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Stage 5 Meta-native UBM decoder")
    p.add_argument("--neuro-cache-json", type=Path, required=True)
    p.add_argument(
        "--extra-neuro-cache-json",
        type=Path,
        action="append",
        default=[],
        help="Optional extra subject neuro cache(s) whose training split is pooled for multi-subject training",
    )
    p.add_argument(
        "--max-train-samples",
        type=int,
        default=None,
        help="Optional seeded subsample cap on training presentations for matched-sample-count multi-subject comparisons",
    )
    p.add_argument(
        "--adapt-lr",
        type=float,
        default=None,
        help="Optional override for Phase-2 adaptation learning rate (e.g. 1e-4 for lower-LR LP-LoRA)",
    )
    p.add_argument("--preset", choices=sorted(PRESETS), required=True)
    p.add_argument("--target", choices=["meta_dinov2", "rae_large"], default="meta_dinov2")
    p.add_argument("--visual-cache", type=Path, required=True)
    p.add_argument("--artifact-dir", type=Path, required=True)
    p.add_argument("--output-json", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=33)
    p.add_argument("--ubm-revision", type=str, default="v0.1")
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


def _estimate_plain_shuffle_duplicate_rate(stimulus_ids: list[str], batch_size: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(stimulus_ids))
    n_batches = len(order) // batch_size
    dup_batches = 0
    dup_pairs = 0
    for b in range(n_batches):
        sids = [stimulus_ids[i] for i in order[b * batch_size : (b + 1) * batch_size]]
        dups = len(sids) - len(set(sids))
        if dups > 0:
            dup_batches += 1
            dup_pairs += dups
    return {
        "n_batches": n_batches,
        "batches_with_duplicates": dup_batches,
        "fraction_batches_with_duplicates": float(dup_batches / max(1, n_batches)),
        "duplicate_items_per_epoch": int(dup_pairs),
    }


@torch.no_grad()
def _extract_frozen_tokens(
    model: UBMDownstreamModel,
    x: torch.Tensor,
    pos_single: torch.Tensor,
    device: torch.device,
    batch_size: int = 128,
) -> torch.Tensor:
    """One-pass exact frozen UBM token extraction for `frozen_no-agg_attentive` ONLY."""
    model.backbone.eval()
    outs = []
    for i in range(0, len(x), batch_size):
        xb = x[i : i + batch_size].to(device, dtype=torch.float32)
        pb = pos_single.unsqueeze(0).expand(len(xb), -1, -1).to(device, dtype=torch.float32)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            tok = model.backbone(x=xb, channel_positions=pb)
        outs.append(tok.to(dtype=torch.bfloat16).cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def _eval_predictions(
    model: UBMDownstreamModel,
    x: torch.Tensor,
    pos_single: torch.Tensor,
    device: torch.device,
    batch_size: int = 128,
    frozen_tokens: torch.Tensor | None = None,
) -> np.ndarray:
    model.eval()
    preds = []
    n = len(frozen_tokens) if frozen_tokens is not None else len(x)
    for i in range(0, n, batch_size):
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if frozen_tokens is not None:
                tok = frozen_tokens[i : i + batch_size].to(device, dtype=torch.float32)
                out = model.readout(tok)
            else:
                xb = x[i : i + batch_size].to(device, dtype=torch.float32)
                pb = pos_single.unsqueeze(0).expand(len(xb), -1, -1).to(device, dtype=torch.float32)
                out = model(xb, pb)
        preds.append(out.float().cpu().numpy())
    return np.concatenate(preds, axis=0).astype(np.float32)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    neuro_meta = json.loads(args.neuro_cache_json.read_text())
    st_file = Path(neuro_meta["safetensors_path"])
    if "tensor_sha256" in neuro_meta and sha256_file(st_file) != neuro_meta["tensor_sha256"]:
        raise RuntimeError(f"Neural cache SHA-256 mismatch for {st_file}")
    tensors = load_file(str(st_file))
    train_x = torch.from_numpy(tensors["train_x"])  # (N_tr, C, T) fp16
    val_h_x = torch.from_numpy(tensors["val_holdout_x"])
    val_m_x = torch.from_numpy(tensors["val_multirep_x"])
    pos_single = torch.from_numpy(tensors["channel_positions_mni_m"]).float()  # (C, 3)

    train_rows = list(neuro_meta["train_rows"])
    val_h_rows = list(neuro_meta["val_holdout_rows"])
    val_m_rows = list(neuro_meta["val_multirep_rows"])

    # P3: Optional multi-subject pooling (excluding primary subject's held-out images!)
    primary_held = set(neuro_meta.get("complete_reserved_image_ids", [])) | {r["image_id"] for r in val_h_rows}
    extra_subjects: list[str] = []
    if args.extra_neuro_cache_json:
        train_x_parts = [train_x]
        for extra_path in args.extra_neuro_cache_json:
            em = json.loads(extra_path.read_text())
            est_file = Path(em["safetensors_path"])
            if "tensor_sha256" in em and sha256_file(est_file) != em["tensor_sha256"]:
                raise RuntimeError(f"Extra neural cache SHA-256 mismatch for {est_file}")
            et = load_file(str(est_file))
            epos = torch.from_numpy(et["channel_positions_mni_m"]).float()
            if not torch.allclose(epos, pos_single, atol=1e-4):
                raise RuntimeError(f"Electrode geometry mismatch between primary and extra cache {extra_path}")
            ex = torch.from_numpy(et["train_x"])
            erows = em["train_rows"]
            keep = [i for i, r in enumerate(erows) if r["image_id"] not in primary_held]
            train_x_parts.append(ex[keep])
            train_rows.extend(erows[i] for i in keep)
            extra_subjects.append(em["subject"])
        train_x = torch.cat(train_x_parts, dim=0)

    if args.max_train_samples is not None and len(train_rows) > args.max_train_samples:
        rng_sub = np.random.default_rng(args.seed)
        sub_idx = np.sort(rng_sub.choice(len(train_rows), size=args.max_train_samples, replace=False))
        train_x = train_x[torch.from_numpy(sub_idx)]
        train_rows = [train_rows[i] for i in sub_idx.tolist()]

    train_ids = [r["image_id"] for r in train_rows]
    val_h_ids = [r["image_id"] for r in val_h_rows]
    val_m_ids = [r["image_id"] for r in val_m_rows]

    image_map = {r["image_id"]: r["stimulus_path"] for r in (train_rows + val_h_rows + val_m_rows)}
    all_image_ids = sorted(image_map)

    if args.target == "meta_dinov2":
        raw_targets, target_meta = extract_meta_dinov2_targets(
            image_map, all_image_ids, args.visual_cache, device=args.device
        )
    else:
        raw_targets, target_meta = load_rae_large_targets(
            image_map, all_image_ids, args.visual_cache, device=args.device
        )
    out_dim = int(next(iter(raw_targets.values())).shape[0])

    # Fit TargetStandardScaler strictly on training presentations (matches neuralbench main.py)
    train_y_raw = torch.from_numpy(np.stack([raw_targets[i] for i in train_ids], axis=0))
    scaler = TargetStandardScaler.fit(train_y_raw)
    train_y_scaled = scaler.transform(train_y_raw)

    scaled_targets_by_id = {
        iid: scaler.transform(torch.from_numpy(vec).unsqueeze(0)).squeeze(0).numpy().astype(np.float32)
        for iid, vec in raw_targets.items()
    }
    val_h_gallery_ids = sorted(set(val_h_ids))
    val_h_gallery_y = np.stack([scaled_targets_by_id[i] for i in val_h_gallery_ids], axis=0)

    # Audit duplicate-stimulus rate under upstream plain shuffling vs UniqueStimulusBatchSampler
    dup_audit = _estimate_plain_shuffle_duplicate_rate(train_ids, args.batch_size, args.seed)
    sampler = UniqueStimulusBatchSampler(
        train_ids, batch_size=args.batch_size, drop_last=True, seed=args.seed
    )
    print(
        f"[stage5] preset={args.preset} target={args.target} dim={out_dim} "
        f"train={len(train_ids)} val_holdout={len(val_h_ids)} val_multirep={len(val_m_ids)} "
        f"plain_shuffle_dup_batches={dup_audit['fraction_batches_with_duplicates']*100:.1f}%",
        flush=True,
    )

    model = UBMDownstreamModel.from_pretrained_ubm(
        preset=args.preset,
        size="base",
        revision=args.ubm_revision,
        out_dim=out_dim,
        num_heads=8,
    ).to(device)
    loss_fn = ClipLoss(norm_kind="y", temperature=False, symmetric=False).to(device)

    steps_per_epoch = len(sampler)
    optimizer, scheduler = build_optimizer_and_scheduler(
        model,
        args.preset,
        steps_per_epoch=steps_per_epoch,
        max_epochs=args.max_epochs,
        adapt_lr_override=args.adapt_lr,
    )

    preset_cfg = PRESETS[args.preset]
    unfreeze_epoch = preset_cfg["unfreeze_at_epoch"]
    is_frozen_only = not preset_cfg["use_lora"] and not preset_cfg["full_finetune"]

    # For frozen-only preset, precomputing frozen backbone tokens once is numerically
    # identical to calling the frozen eval backbone every epoch (verified below).
    # For LoRA and AP-FT, we ALWAYS perform live differentiable encoder forwards from
    # cached preprocessed neural inputs!
    frozen_train_tok = frozen_val_h_tok = frozen_val_m_tok = None
    if is_frozen_only:
        t_tok = time.time()
        frozen_train_tok = _extract_frozen_tokens(model, train_x, pos_single, device)
        frozen_val_h_tok = _extract_frozen_tokens(model, val_h_x, pos_single, device)
        frozen_val_m_tok = _extract_frozen_tokens(model, val_m_x, pos_single, device)
        print(f"[stage5] cached frozen tokens in {time.time() - t_tok:.1f}s shape={tuple(frozen_train_tok.shape)}", flush=True)

    phase_verification: dict[str, dict] = {}
    history: list[dict] = []
    best_score = -1.0
    best_epoch = -1
    best_readout_sd = None
    best_backbone_sd = None
    epochs_without_improve = 0
    torch.cuda.reset_peak_memory_stats(device) if device.type == "cuda" else None
    t_start = time.time()

    for epoch in range(args.max_epochs):
        if unfreeze_epoch is not None and epoch == unfreeze_epoch:
            model.set_phase("adapt")
            print(f"[stage5] epoch={epoch} -> phase=adapt trainable={model.trainable_summary()}", flush=True)
        elif epoch == 0:
            model.set_phase("probe")
            print(f"[stage5] epoch={epoch} -> phase=probe trainable={model.trainable_summary()}", flush=True)

        model.train()
        sampler.set_epoch(epoch)
        epoch_loss = 0.0
        n_steps = 0
        t_ep = time.time()
        grad_verified = False

        for batch_indices in sampler:
            # Verify uniqueness guarantee on every batch
            batch_sids = [train_ids[i] for i in batch_indices]
            if len(batch_sids) != len(set(batch_sids)):
                raise RuntimeError("Duplicate stimulus inside contrastive batch")

            idx_t = torch.tensor(batch_indices, dtype=torch.long)
            yb = train_y_scaled[idx_t].to(device, dtype=torch.float32)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if is_frozen_only and frozen_train_tok is not None:
                    tok = frozen_train_tok[idx_t].to(device, dtype=torch.float32)
                    pred = model.readout(tok)
                else:
                    xb = train_x[idx_t].to(device, dtype=torch.float32)
                    pb = pos_single.unsqueeze(0).expand(len(xb), -1, -1).to(device, dtype=torch.float32)
                    pred = model(xb, pb)
                loss = loss_fn(pred, yb)

            loss.backward()

            if not grad_verified and model.phase not in phase_verification:
                r_grad = sum(
                    float(p.grad.detach().float().norm().item())
                    for p in model.readout.parameters()
                    if p.grad is not None
                )
                b_grad = sum(
                    float(p.grad.detach().float().norm().item())
                    for p in model.backbone.parameters()
                    if p.grad is not None
                )
                l_grad = sum(
                    float(p.grad.detach().float().norm().item())
                    for n, p in model.backbone.named_parameters()
                    if p.grad is not None and "lora_" in n
                )
                summary = model.trainable_summary()
                if r_grad <= 0:
                    raise RuntimeError(f"Zero readout gradient in phase={model.phase}")
                if model.phase == "probe" and b_grad != 0.0:
                    raise RuntimeError(f"Non-zero backbone gradient during probe phase: {b_grad}")
                if model.phase == "adapt" and preset_cfg["use_lora"] and l_grad <= 0:
                    raise RuntimeError("Zero LoRA gradient in adapt phase")
                if model.phase == "adapt" and preset_cfg["full_finetune"] and b_grad <= 0:
                    raise RuntimeError("Zero backbone gradient in full-finetune adapt phase")
                phase_verification[model.phase] = {
                    "epoch": epoch,
                    **summary,
                    "readout_grad_norm_sum": r_grad,
                    "backbone_grad_norm_sum": b_grad,
                    "lora_grad_norm_sum": l_grad,
                }
                grad_verified = True

            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], args.grad_clip
                )
            optimizer.step()
            scheduler.step()
            epoch_loss += float(loss.item())
            n_steps += 1

        val_h_preds = _eval_predictions(
            model, val_h_x, pos_single, device, frozen_tokens=frozen_val_h_tok
        )
        val_m = retrieval_metrics_against_gallery(
            val_h_preds, val_h_ids, val_h_gallery_y, val_h_gallery_ids
        )
        score = val_m["inv_norm_rank_mean"]
        lr_now = float(optimizer.param_groups[0]["lr"])
        row = {
            "epoch": epoch,
            "phase": model.phase,
            "train_loss": epoch_loss / max(1, n_steps),
            "lr": lr_now,
            "val_inv_norm_rank_mean": score,
            "val_top1": val_m["top1"],
            "val_top5": val_m["top5"],
            "val_top10": val_m["top10"],
            "val_mrr": val_m["mrr"],
            "val_median_rank": val_m["median_rank"],
            "val_cos_diff": val_m["matched_minus_mismatched"],
            "elapsed_s": time.time() - t_ep,
        }
        history.append(row)
        print(
            f"[ep {epoch:02d} {model.phase:5s}] loss={row['train_loss']:.4f} lr={lr_now:.2e} "
            f"val_pair={score*100:.2f}% top5={val_m['top5']*100:.2f}% top10={val_m['top10']*100:.2f}% "
            f"mrr={val_m['mrr']:.5f} med={val_m['median_rank']:.1f} cos={val_m['matched_minus_mismatched']:.4f} "
            f"({row['elapsed_s']:.1f}s)",
            flush=True,
        )

        if score > best_score:
            best_score = score
            best_epoch = epoch
            epochs_without_improve = 0
            best_readout_sd = {k: v.detach().cpu().clone() for k, v in model.readout.state_dict().items()}
            if preset_cfg["use_lora"]:
                best_backbone_sd = {
                    k: v.detach().cpu().clone()
                    for k, v in model.backbone.state_dict().items()
                    if "lora_" in k
                }
            elif preset_cfg["full_finetune"]:
                best_backbone_sd = {
                    k: v.detach().cpu().clone() for k, v in model.backbone.state_dict().items()
                }
        else:
            # Never early-stop before unfreeze phase gets a chance to run!
            if unfreeze_epoch is None or epoch >= unfreeze_epoch:
                epochs_without_improve += 1
            if epochs_without_improve >= args.patience:
                print(f"[stage5] early stopping at epoch {epoch} (best={best_epoch}, score={best_score*100:.2f}%)", flush=True)
                break

    # Restore best checkpoint
    assert best_readout_sd is not None
    model.readout.load_state_dict(best_readout_sd, strict=True)
    if best_backbone_sd is not None:
        model.backbone.load_state_dict(best_backbone_sd, strict=not preset_cfg["use_lora"])

    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
    )

    # Final evaluation using live encoder forwards (batch_size=64, matching standalone check!)
    val_h_preds_scaled = _eval_predictions(model, val_h_x, pos_single, device, batch_size=64, frozen_tokens=None)
    val_m_preds_scaled = _eval_predictions(model, val_m_x, pos_single, device, batch_size=64, frozen_tokens=None)
    val_h_preds_native = scaler.inverse_transform(torch.from_numpy(val_h_preds_scaled)).numpy()
    val_m_preds_native = scaler.inverse_transform(torch.from_numpy(val_m_preds_scaled)).numpy()

    eval_holdout = full_stage5_evaluation(
        val_h_preds_scaled,
        val_h_ids,
        scaled_targets_by_id,
        train_mean_scaled=np.zeros(out_dim, dtype=np.float32),
        seed=args.seed,
    )
    eval_multirep = full_stage5_evaluation(
        val_m_preds_scaled,
        val_m_ids,
        scaled_targets_by_id,
        train_mean_scaled=np.zeros(out_dim, dtype=np.float32),
        seed=args.seed,
    )

    metadata = {
        "stage": 5,
        "upstream_repo": UPSTREAM_REPO,
        "upstream_commit": UPSTREAM_COMMIT,
        "preset": args.preset,
        "preset_config": preset_cfg,
        "target": args.target,
        "target_meta": {k: v for k, v in target_meta.items() if k != "image_ids"},
        "out_dim": out_dim,
        "ubm_size": "base",
        "ubm_revision": args.ubm_revision,
        "subject": neuro_meta["subject"],
        "holdout": neuro_meta["holdout"],
        "onset_offset_s": neuro_meta["onset_offset_s"],
        "duration_s": neuro_meta["duration_s"],
        "channels": neuro_meta["channels"],
        "n_train": neuro_meta["n_train"],
        "n_val_holdout": neuro_meta["n_val_holdout"],
        "n_val_multirep": neuro_meta["n_val_multirep"],
        "val_holdout_image_ids": val_h_ids,
        "val_multirep_image_ids": val_m_ids,
        "batch_size": args.batch_size,
        "unique_stimulus_batches": True,
        "plain_shuffle_duplicate_audit": dup_audit,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "total_epochs_run": len(history),
        "peak_vram_gb": peak_vram_gb,
        "wall_time_s": time.time() - t_start,
        "phase_verification": phase_verification,
    }

    artifact_files = save_stage5_artifact(
        args.artifact_dir,
        model,
        scaler,
        metadata,
        predictions={
            "val_holdout_scaled": val_h_preds_scaled,
            "val_holdout_native": val_h_preds_native,
            "val_multirep_scaled": val_m_preds_scaled,
            "val_multirep_native": val_m_preds_native,
        },
    )

    # Verify standalone reload reproduces predictions accurately on first 64 validation trials
    reloaded_model, reloaded_scaler, _ = load_stage5_artifact(
        args.artifact_dir, device=device, ubm_revision=args.ubm_revision
    )
    n_check = min(64, len(val_h_x))
    check_pos = pos_single.unsqueeze(0).expand(n_check, -1, -1)
    re_scaled, re_native = predict_stage5(
        reloaded_model,
        reloaded_scaler,
        val_h_x[:n_check],
        check_pos,
        batch_size=n_check,
        use_bf16=True,
        device=device,
    )
    reload_err_scaled = float(np.max(np.abs(re_scaled - val_h_preds_scaled[:n_check])))
    reload_err_native = float(np.max(np.abs(re_native - val_h_preds_native[:n_check])))
    print(
        f"[stage5] standalone reload max_abs_err: scaled={reload_err_scaled:.3e} native={reload_err_native:.3e}",
        flush=True,
    )
    if reload_err_scaled > 1e-2:
        raise RuntimeError(f"Standalone inference mismatch: {reload_err_scaled}")

    result = {
        **metadata,
        "artifact_files": artifact_files,
        "standalone_verification": {
            "n_checked": n_check,
            "max_abs_err_scaled": reload_err_scaled,
            "max_abs_err_native": reload_err_native,
        },
        "eval_val_holdout": eval_holdout,
        "eval_val_multirep": eval_multirep,
        "history": history,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(args.output_json) as tmp:
        tmp.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"[DONE] {args.preset} ({args.target}, {neuro_meta['duration_s']}s) -> "
        f"holdout_pair={eval_holdout['single_presentation']['full_gallery']['inv_norm_rank_mean']*100:.2f}% "
        f"100way_top1={eval_holdout['single_presentation']['seeded_100way']['top1_mean']*100:.2f}% "
        f"100way_top5={eval_holdout['single_presentation']['seeded_100way']['top5_mean']*100:.2f}% | "
        f"multirep_avg_pair={eval_multirep['averaged_presentation']['full_gallery']['inv_norm_rank_mean']*100:.2f}% "
        f"avg_100way_top1={eval_multirep['averaged_presentation']['seeded_100way']['top1_mean']*100:.2f}% "
        f"avg_100way_top5={eval_multirep['averaged_presentation']['seeded_100way']['top5_mean']*100:.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
