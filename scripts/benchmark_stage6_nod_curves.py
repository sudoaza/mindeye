"""Stage 6 P1: Matched NOD vs THINGS learning curves & protocol decomposition.

Trains canonical Frozen and LP-LoRA (lr=1e-4) Stage 5 decoders on THINGS sub-01 across:
- N = 3,000 (1-rep, 3,000 unique images)  <-- EXACTLY matched to NOD sub-01!
- N = 3,000 (multi-rep, ~1,500 unique x 2 reps) <-- isolates repetitions vs unique stimuli
- N = 6,000 (1-rep, 6,000 unique) & N = 6,000 (natural multi-rep)
- N = 12,000 (1-rep, 12,000 unique) & N = 12,000 (natural multi-rep)
- N = 25,069 (full THINGS sub-01)

Evaluates EVERY model on BOTH full 2,925-image gallery AND exact 500-image matched
galleries (10 deterministic 500-image draws matched to NOD's 500-image validation set)
plus 100-way Top-1 / Top-5, alongside NOD sub-01 (leaving NOD sub-03 completely untouched).
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.numpy import load_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mindseye.cache import atomic_path, sha256_file
from mindseye.stage5_eval import (
    average_predictions_by_stimulus,
    retrieval_metrics_against_gallery,
)
from mindseye.stage5_targets import extract_meta_dinov2_targets
from mindseye.stage5_ubm import (
    PRESETS,
    ClipLoss,
    TargetStandardScaler,
    UBMDownstreamModel,
    UniqueStimulusBatchSampler,
    build_optimizer_and_scheduler,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 6 P1: Matched THINGS vs NOD learning curves")
    p.add_argument("--things-neuro-json", type=Path, required=True)
    p.add_argument("--things-visual-cache", type=Path, required=True)
    p.add_argument("--nod-neuro-json", type=Path, required=True)
    p.add_argument("--nod-visual-cache", type=Path, required=True)
    p.add_argument("--output-json", type=Path, required=True)
    p.add_argument("--max-epochs", type=int, default=25)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--seed", type=int, default=33)
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


def _select_subset_indices(
    image_ids: list[str],
    n_target: int,
    *,
    mode: str,
    seed: int,
) -> np.ndarray:
    """Select `n_target` training trial indices controlling unique-stimulus vs repetition count.

    Modes:
    - `single_rep`: 1 presentation per unique image (up to `n_target` unique images) — exact NOD match!
    - `multi_rep_2x`: prioritize images with >=2 presentations, taking 2 reps per image (~n_target/2 unique)
    - `natural`: uniform random subsample preserving natural repetition distribution
    """
    rng = np.random.default_rng(seed)
    by_img: dict[str, list[int]] = defaultdict(list)
    for i, iid in enumerate(image_ids):
        by_img[iid].append(i)

    if n_target >= len(image_ids):
        return np.arange(len(image_ids), dtype=np.int64)

    if mode == "single_rep":
        unique_imgs = sorted(by_img)
        n_pick = min(n_target, len(unique_imgs))
        chosen_imgs = rng.choice(unique_imgs, size=n_pick, replace=False)
        idx = [int(rng.choice(by_img[iid])) for iid in chosen_imgs]
        return np.sort(np.asarray(idx, dtype=np.int64))

    if mode == "multi_rep_2x":
        multi_imgs = sorted(iid for iid, idxs in by_img.items() if len(idxs) >= 2)
        rng.shuffle(multi_imgs)
        idx = []
        for iid in multi_imgs:
            chosen = rng.choice(by_img[iid], size=2, replace=False).tolist()
            idx.extend(chosen)
            if len(idx) >= n_target:
                break
        return np.sort(np.asarray(idx[:n_target], dtype=np.int64))

    if mode == "natural":
        return np.sort(rng.choice(len(image_ids), size=n_target, replace=False).astype(np.int64))

    raise ValueError(f"Unknown subset mode: {mode}")


def _matched_gallery_eval(
    preds: np.ndarray,
    pred_ids: list[str],
    gallery_by_id: dict[str, np.ndarray],
    *,
    gallery_size: int = 500,
    n_draws: int = 10,
    seed: int = 20260601,
) -> dict[str, float]:
    """Evaluate predictions on `n_draws` random galleries of exact size `gallery_size` (NOD=500)."""
    all_gal_ids = sorted(gallery_by_id)
    if len(all_gal_ids) <= gallery_size:
        g_mat = np.stack([gallery_by_id[i] for i in all_gal_ids], axis=0)
        m = retrieval_metrics_against_gallery(preds, pred_ids, g_mat, all_gal_ids)
        return {
            "gallery_size": len(all_gal_ids),
            "n_draws": 1,
            "pairwise_mean": m["pairwise_identification"],
            "pairwise_std": 0.0,
            "top1_mean": m["top1"],
            "top5_mean": m["top5"],
            "top10_mean": m["top10"],
            "median_rank_mean": m["median_rank"],
        }

    rng = np.random.default_rng(seed)
    by_id: dict[str, list[int]] = defaultdict(list)
    for idx, iid in enumerate(pred_ids):
        if iid in gallery_by_id:
            by_id[iid].append(idx)
    valid_ids = sorted(by_id)

    pairs, top1s, top5s, top10s, meds = [], [], [], [], []
    for _ in range(n_draws):
        sub_ids = sorted(rng.choice(valid_ids, size=gallery_size, replace=False).tolist())
        # One presentation per gallery image (exact 1:1 match to NOD's 500-trial 500-image val set)
        row_idx = [by_id[iid][0] for iid in sub_ids]
        g_mat = np.stack([gallery_by_id[iid] for iid in sub_ids], axis=0)
        m = retrieval_metrics_against_gallery(preds[row_idx], sub_ids, g_mat, sub_ids)
        pairs.append(m["pairwise_identification"])
        top1s.append(m["top1"])
        top5s.append(m["top5"])
        top10s.append(m["top10"])
        meds.append(m["median_rank"])

    return {
        "gallery_size": int(gallery_size),
        "n_draws": int(n_draws),
        "pairwise_mean": float(np.mean(pairs)),
        "pairwise_std": float(np.std(pairs)),
        "top1_mean": float(np.mean(top1s)),
        "top5_mean": float(np.mean(top5s)),
        "top10_mean": float(np.mean(top10s)),
        "median_rank_mean": float(np.mean(meds)),
    }


def _train_and_eval_run(
    *,
    label: str,
    train_x: torch.Tensor,
    train_ids: list[str],
    val_x: torch.Tensor,
    val_ids: list[str],
    pos_single: torch.Tensor,
    raw_targets: dict[str, np.ndarray],
    preset: str,
    batch_size: int,
    adapt_lr: float,
    max_epochs: int,
    patience: int,
    seed: int,
    device: torch.device,
    frozen_cache: dict[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)

    y_tr_raw = np.stack([raw_targets[i] for i in train_ids], axis=0).astype(np.float32)
    scaler = TargetStandardScaler.fit(torch.from_numpy(y_tr_raw))
    y_tr = scaler.transform(torch.from_numpy(y_tr_raw))

    val_unique = sorted(set(val_ids))
    gal_scaled = scaler.transform(
        torch.from_numpy(np.stack([raw_targets[i] for i in val_unique], axis=0).astype(np.float32))
    ).numpy()
    gal_by_id = {iid: gal_scaled[i] for i, iid in enumerate(val_unique)}

    from universal_brain import load_encoder

    backbone = load_encoder("base", device="eeg", revision="v0.1", progress=False)
    model = UBMDownstreamModel(backbone, preset=preset, emb_dim=768, out_dim=y_tr.shape[1], num_heads=8).to(device)
    if PRESETS[preset]["use_lora"]:
        model.cfg["lr"] = float(adapt_lr)

    use_frozen_tok = (preset == "frozen_no-agg_attentive") and (frozen_cache is not None)
    tr_tok = frozen_cache["tr_tok"] if use_frozen_tok else None
    va_tok = frozen_cache["va_tok"] if use_frozen_tok else None

    loss_fn = ClipLoss(norm_kind="y", temperature=False, symmetric=False).to(device)
    sampler = UniqueStimulusBatchSampler(train_ids, batch_size=batch_size, seed=seed, drop_last=True)
    steps_per_epoch = max(1, len(sampler))
    opt, sched = build_optimizer_and_scheduler(model, preset, max_epochs=max_epochs, steps_per_epoch=steps_per_epoch)

    best_score = -1.0
    best_ep = -1
    best_preds = None
    no_imp = 0

    for ep in range(max_epochs):
        if model.cfg["unfreeze_at_epoch"] is not None and ep == model.cfg["unfreeze_at_epoch"]:
            model.set_phase("adapt")
            if PRESETS[preset]["use_lora"]:
                for pg in opt.param_groups:
                    pg["lr"] = float(adapt_lr)
        model.train()
        sampler.set_epoch(ep)
        for batch_idx in sampler:
            idx_t = torch.tensor(batch_idx, dtype=torch.long)
            yb = y_tr[idx_t].to(device, dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if use_frozen_tok:
                    assert tr_tok is not None
                    pred = model.readout(tr_tok[idx_t].to(device, dtype=torch.float32))
                else:
                    xb = train_x[idx_t].to(device, dtype=torch.float32)
                    pb = pos_single.unsqueeze(0).expand(len(xb), -1, -1).to(device, dtype=torch.float32)
                    pred = model(xb, pb)
                loss = loss_fn(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

        model.eval()
        preds_list = []
        with torch.no_grad():
            n_val = len(va_tok) if use_frozen_tok else len(val_x)
            for i in range(0, n_val, 128):
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    if use_frozen_tok:
                        assert va_tok is not None
                        out = model.readout(va_tok[i : i + 128].to(device, dtype=torch.float32))
                    else:
                        xb = val_x[i : i + 128].to(device, dtype=torch.float32)
                        pb = pos_single.unsqueeze(0).expand(len(xb), -1, -1).to(device, dtype=torch.float32)
                        out = model(xb, pb)
                preds_list.append(out.float().cpu().numpy())
        preds_va = np.concatenate(preds_list, axis=0)
        m_full = retrieval_metrics_against_gallery(preds_va, val_ids, gal_scaled, val_unique)
        score = m_full["pairwise_identification"]
        if score > best_score:
            best_score = score
            best_ep = ep
            best_preds = preds_va.copy()
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    assert best_preds is not None
    m_full = retrieval_metrics_against_gallery(best_preds, val_ids, gal_scaled, val_unique)
    m_500 = _matched_gallery_eval(best_preds, val_ids, gal_by_id, gallery_size=500, n_draws=10, seed=seed)
    m_100 = _matched_gallery_eval(best_preds, val_ids, gal_by_id, gallery_size=100, n_draws=20, seed=seed + 1)

    del model, backbone
    torch.cuda.empty_cache()

    res = {
        "label": label,
        "preset": preset,
        "batch_size": int(batch_size),
        "n_train_trials": int(len(train_ids)),
        "n_train_unique_images": int(len(set(train_ids))),
        "mean_reps_per_image": float(len(train_ids) / max(1, len(set(train_ids)))),
        "n_val_trials": int(len(val_ids)),
        "n_val_unique_images": int(len(val_unique)),
        "best_epoch": int(best_ep),
        "full_gallery": m_full,
        "matched_500_gallery": m_500,
        "matched_100_gallery": m_100,
        "elapsed_s": float(time.time() - t0),
    }
    print(
        f"[P1:{label}] N={len(train_ids)} uniq={len(set(train_ids))} ({preset}, bs={batch_size}, ep={best_ep}) -> "
        f"full_pair={m_full['pairwise_identification']*100:.2f}% | "
        f"500gal_pair={m_500['pairwise_mean']*100:.2f}% (top1={m_500['top1_mean']*100:.2f}%, med={m_500['median_rank_mean']:.1f}) | "
        f"100gal_top1={m_100['top1_mean']*100:.2f}% top5={m_100['top5_mean']*100:.2f}% ({res['elapsed_s']:.1f}s)",
        flush=True,
    )
    return res


def _load_cache(meta_json: Path, visual_cache: Path, device_str: str):
    meta = json.loads(meta_json.read_text())
    st_path = Path(meta["safetensors_path"])
    if "tensor_sha256" in meta and sha256_file(st_path) != meta["tensor_sha256"]:
        raise RuntimeError(f"Neuro cache SHA-256 mismatch: {st_path}")
    t = load_file(str(st_path))
    image_map: dict[str, str] = {}
    for split_key in ("train_rows", "val_holdout_rows", "val_multirep_rows"):
        for r in meta.get(split_key, []):
            if r.get("image_id") and r.get("stimulus_path"):
                image_map.setdefault(r["image_id"], r["stimulus_path"])
    raw_targets, _ = extract_meta_dinov2_targets(image_map, sorted(image_map), visual_cache, device=device_str)
    return {
        "meta": meta,
        "train_x": torch.from_numpy(t["train_x"]),
        "val_x": torch.from_numpy(t["val_holdout_x"]),
        "pos": torch.from_numpy(t["channel_positions_mni_m"]).float(),
        "train_ids": [r["image_id"] for r in meta["train_rows"]],
        "val_ids": [r["image_id"] for r in meta["val_holdout_rows"]],
        "targets": raw_targets,
    }


@torch.no_grad()
def _extract_frozen_tokens_once(x: torch.Tensor, pos: torch.Tensor, device: torch.device) -> torch.Tensor:
    from universal_brain import load_encoder

    bb = load_encoder("base", device="eeg", revision="v0.1", progress=False).to(device).eval()
    outs = []
    for i in range(0, len(x), 128):
        xb = x[i : i + 128].to(device, dtype=torch.float32)
        pb = pos.unsqueeze(0).expand(len(xb), -1, -1).to(device, dtype=torch.float32)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            outs.append(bb(x=xb, channel_positions=pb).to(torch.bfloat16).cpu())
    del bb
    torch.cuda.empty_cache()
    return torch.cat(outs, dim=0)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    things = _load_cache(args.things_neuro_json, args.things_visual_cache, args.device)
    nod = _load_cache(args.nod_neuro_json, args.nod_visual_cache, args.device)

    # Pre-extract frozen UBM tokens ONCE per dataset for rapid exact frozen learning curve
    print("[P1] Extracting frozen UBM tokens for THINGS and NOD...", flush=True)
    th_tr_tok = _extract_frozen_tokens_once(things["train_x"], things["pos"], device)
    th_va_tok = _extract_frozen_tokens_once(things["val_x"], things["pos"], device)
    nod_tr_tok = _extract_frozen_tokens_once(nod["train_x"], nod["pos"], device)
    nod_va_tok = _extract_frozen_tokens_once(nod["val_x"], nod["pos"], device)

    results: list[dict[str, Any]] = []

    # 1. NOD sub-01 baselines (3,000 trials, 3,000 unique, 500-image val gallery; NOD sub-03 kept untouched!)
    for preset in ("frozen_no-agg_attentive", "lplora-r8_no-agg_attentive"):
        results.append(
            _train_and_eval_run(
                label=f"nod_sub01_n3000_1rep_{preset.split('_')[0]}",
                train_x=nod["train_x"],
                train_ids=nod["train_ids"],
                val_x=nod["val_x"],
                val_ids=nod["val_ids"],
                pos_single=nod["pos"],
                raw_targets=nod["targets"],
                preset=preset,
                batch_size=64,
                adapt_lr=1e-4,
                max_epochs=args.max_epochs,
                patience=args.patience,
                seed=args.seed,
                device=device,
                frozen_cache={"tr_tok": nod_tr_tok, "va_tok": nod_va_tok},
            )
        )

    # 2. THINGS sub-01 matched learning curve: controlling N, unique stimuli, repetitions, and batch size
    curve_specs = [
        # (label, n_target, mode, batch_size, run_lora)
        ("things_n3000_1rep_bs64", 3000, "single_rep", 64, True),       # EXACT 1:1 match to NOD!
        ("things_n3000_2rep_bs64", 3000, "multi_rep_2x", 64, True),     # Repetition control at N=3,000
        ("things_n6000_1rep_bs64", 6000, "single_rep", 64, False),
        ("things_n6000_nat_bs64", 6000, "natural", 64, True),
        ("things_n12000_1rep_bs64", 12000, "single_rep", 64, False),
        ("things_n12000_nat_bs256", 12000, "natural", 256, True),
        ("things_n25069_full_bs256", 25069, "natural", 256, True),
    ]

    for tag, n_target, mode, bs, run_lora in curve_specs:
        idx = _select_subset_indices(things["train_ids"], n_target, mode=mode, seed=args.seed)
        sub_x = things["train_x"][torch.from_numpy(idx)]
        sub_ids = [things["train_ids"][i] for i in idx.tolist()]
        sub_tok = th_tr_tok[torch.from_numpy(idx)]

        results.append(
            _train_and_eval_run(
                label=f"{tag}_frozen",
                train_x=sub_x,
                train_ids=sub_ids,
                val_x=things["val_x"],
                val_ids=things["val_ids"],
                pos_single=things["pos"],
                raw_targets=things["targets"],
                preset="frozen_no-agg_attentive",
                batch_size=bs,
                adapt_lr=1e-4,
                max_epochs=args.max_epochs,
                patience=args.patience,
                seed=args.seed,
                device=device,
                frozen_cache={"tr_tok": sub_tok, "va_tok": th_va_tok},
            )
        )
        if run_lora:
            results.append(
                _train_and_eval_run(
                    label=f"{tag}_lplora",
                    train_x=sub_x,
                    train_ids=sub_ids,
                    val_x=things["val_x"],
                    val_ids=things["val_ids"],
                    pos_single=things["pos"],
                    raw_targets=things["targets"],
                    preset="lplora-r8_no-agg_attentive",
                    batch_size=bs,
                    adapt_lr=1e-4,
                    max_epochs=args.max_epochs,
                    patience=args.patience,
                    seed=args.seed,
                    device=device,
                    frozen_cache=None,
                )
            )

    payload = {
        "stage": "6_p1_nod_learning_curves",
        "untouched_nod_confirmation_subject": "sub-03",
        "things_subject": things["meta"]["subject"],
        "nod_subject": nod["meta"]["subject"],
        "runs": results,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(args.output_json) as tmp:
        tmp.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[P1] Saved matched NOD/THINGS learning curves -> {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
