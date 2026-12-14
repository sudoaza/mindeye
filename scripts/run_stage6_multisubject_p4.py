"""Stage 6 P0.1 + P0.2 + P4: Cross-subject verified partitions, subject-specific electrode geometry,
and subject-aware multi-subject scaling (`sub-01` + `sub-02`).

Architecture comparison (all sharing UBM Base v0.1, `meta_dinov2`, `bs=256`, `adapt_lr=1e-4`,
and passing ACTUAL subject-specific 3D MNI electrode coordinates on every trial via
`SubjectGeometryRegistry`):
1. `single_sub01` & `single_sub02`: single-subject LP-LoRA baselines on the EXACT unified
   cross-subject reserved-image partition (0 cross-subject train leaks, 0 adjacent overlaps).
2. `shared_decoder`: shared UBM + shared LoRA + shared `AttentiveReadout`.
3. `subject_readout`: shared UBM + shared LoRA + subject-specific `AttentiveReadout` per subject.
4. `subject_norm_lora`: shared UBM + shared LoRA + lightweight per-subject token FiLM/LayerNorm
   (`gamma_s, beta_s`, 1,536 params/subject) + shared `AttentiveReadout`.
5. Held-out subject limited-calibration curve: transfer `sub-01`-trained UBM+LoRA to `sub-02`
   at `500 / 1,500 / 3,000 / 6,000` trials vs training `sub-02` from scratch at matched budgets!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from safetensors.numpy import load_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mindseye.cache import atomic_path, sha256_file
from mindseye.stage5_eval import average_predictions_by_stimulus, retrieval_metrics_against_gallery
from mindseye.stage5_targets import extract_meta_dinov2_targets
from mindseye.stage5_ubm import (
    AttentiveReadout,
    ClipLoss,
    TargetStandardScaler,
    UBMDownstreamModel,
    UniqueStimulusBatchSampler,
    build_optimizer_and_scheduler,
)
from mindseye.stage6_protocol import (
    SubjectGeometryRegistry,
    audit_cross_subject_caches,
    save_subject_aware_artifact,
    verify_tensor_cache_sha256,
)


class SubjectAwareUBMDecoder(nn.Module):
    """Shared UBM Base v0.1 (+ rank-8 LoRA) with configurable subject-specific adaptation (P4)."""

    def __init__(
        self,
        backbone: nn.Module,
        *,
        n_subjects: int,
        mode: str,
        emb_dim: int = 768,
        out_dim: int = 1024,
        num_heads: int = 8,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.n_subjects = int(n_subjects)
        self.wrapper = UBMDownstreamModel(
            backbone, preset="lplora-r8_no-agg_attentive", emb_dim=emb_dim, out_dim=out_dim, num_heads=num_heads
        )
        self.wrapper.cfg["lr"] = 1e-4

        if mode == "shared":
            self.readouts = nn.ModuleList([self.wrapper.readout])
            self.subj_gamma = None
            self.subj_beta = None
        elif mode == "subject_readout":
            self.readouts = nn.ModuleList(
                [AttentiveReadout(emb_dim=emb_dim, out_dim=out_dim, num_heads=num_heads) for _ in range(n_subjects)]
            )
            self.wrapper.readout = self.readouts[0]
            self.subj_gamma = None
            self.subj_beta = None
        elif mode == "subject_norm_lora":
            self.readouts = nn.ModuleList([self.wrapper.readout])
            self.subj_gamma = nn.Parameter(torch.ones(n_subjects, 1, emb_dim))
            self.subj_beta = nn.Parameter(torch.zeros(n_subjects, 1, emb_dim))
        else:
            raise ValueError(f"Unknown subject-aware mode: {mode}")

    def set_phase(self, phase: str) -> None:
        self.wrapper.set_phase(phase)
        for p in self.readouts.parameters():
            p.requires_grad = True
        if self.subj_gamma is not None:
            self.subj_gamma.requires_grad = True
            self.subj_beta.requires_grad = True

    def forward(self, x: torch.Tensor, pos: torch.Tensor, subj_idx: torch.Tensor) -> torch.Tensor:
        tok = self.wrapper.backbone(x=x, channel_positions=pos)
        if tok.ndim > 3:
            tok = tok.reshape(tok.shape[0], -1, tok.shape[-1])
        if self.mode == "shared":
            return self.readouts[0](tok)
        if self.mode == "subject_norm_lora":
            assert self.subj_gamma is not None and self.subj_beta is not None
            g = self.subj_gamma[subj_idx]
            b = self.subj_beta[subj_idx]
            return self.readouts[0](tok * g + b)
        # subject_readout: dispatch cleanly per subject in batch
        out = tok.new_empty((tok.shape[0], self.readouts[0].proj.out_features))
        for s in range(self.n_subjects):
            mask = subj_idx == s
            if mask.any():
                out[mask] = self.readouts[s](tok[mask])
        return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 6 P4: Subject-aware multi-subject scaling")
    p.add_argument("--sub01-cache-json", type=Path, required=True)
    p.add_argument("--sub02-cache-json", type=Path, required=True)
    p.add_argument("--reserved-images-json", type=Path, required=True)
    p.add_argument("--visual-cache", type=Path, required=True)
    p.add_argument("--output-json", type=Path, required=True)
    p.add_argument("--artifact-dir", type=Path, default=None, help="Optional root directory to persist selected multi-subject checkpoints")
    p.add_argument("--max-epochs", type=int, default=22)
    p.add_argument("--patience", type=int, default=7)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--modes", type=str, default="subject_norm_lora", help="Comma-separated joint modes")
    p.add_argument("--seed", type=int, default=33)
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


def _load_subject_cache(meta_json: Path) -> dict[str, Any]:
    meta = json.loads(meta_json.read_text())
    st_path = Path(meta["safetensors_path"])
    verify_tensor_cache_sha256(st_path, meta.get("tensor_sha256"), label=f"neuro cache ({meta.get('subject')})")
    t = load_file(str(st_path))
    return {
        "subject": meta["subject"],
        "meta": meta,
        "channels": tuple(meta["channels"]),
        "train_x": torch.from_numpy(t["train_x"]),
        "val_h_x": torch.from_numpy(t["val_holdout_x"]),
        "val_m_x": torch.from_numpy(t["val_multirep_x"]),
        "pos": torch.from_numpy(t["channel_positions_mni_m"]).float(),
        "train_ids": [r["image_id"] for r in meta["train_rows"]],
        "val_h_ids": [r["image_id"] for r in meta["val_holdout_rows"]],
        "val_m_ids": [r["image_id"] for r in meta["val_multirep_rows"]],
    }


def _eval_subject(
    model: SubjectAwareUBMDecoder,
    subj: dict[str, Any],
    subj_id_int: int,
    geo: SubjectGeometryRegistry,
    scaler: TargetStandardScaler,
    raw_targets: dict[str, np.ndarray],
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    vh_unique = sorted(set(subj["val_h_ids"]))
    vm_unique = sorted(set(subj["val_m_ids"]))
    gal_h = scaler.transform(
        torch.from_numpy(np.stack([raw_targets[i] for i in vh_unique], axis=0).astype(np.float32))
    ).numpy()
    gal_m = scaler.transform(
        torch.from_numpy(np.stack([raw_targets[i] for i in vm_unique], axis=0).astype(np.float32))
    ).numpy()

    @torch.no_grad()
    def _pred(x: torch.Tensor) -> np.ndarray:
        outs = []
        for i in range(0, len(x), 128):
            xb = x[i : i + 128].to(device, dtype=torch.float32)
            sb = torch.full((len(xb),), subj_id_int, dtype=torch.long, device=device)
            pb = geo.positions_for_indices(sb, device=device)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                outs.append(model(xb, pb, sb).float().cpu().numpy())
        return np.concatenate(outs, axis=0)

    ph = _pred(subj["val_h_x"])
    pm = _pred(subj["val_m_x"])
    m_single = retrieval_metrics_against_gallery(ph, subj["val_h_ids"], gal_h, vh_unique)
    avg_p, avg_ids, _ = average_predictions_by_stimulus(pm, subj["val_m_ids"])
    m_avg = retrieval_metrics_against_gallery(avg_p, avg_ids, gal_m, vm_unique)
    return {"single_trial": m_single, "multirep_avg": m_avg}


def _train_joint_model(
    *,
    label: str,
    mode: str,
    subjects: list[dict[str, Any]],
    active_train_indices: list[int],
    geo: SubjectGeometryRegistry,
    raw_targets: dict[str, np.ndarray],
    batch_size: int,
    max_epochs: int,
    patience: int,
    seed: int,
    device: torch.device,
    init_backbone_state: dict[str, torch.Tensor] | None = None,
    max_samples_per_subject: dict[int, int] | None = None,
    save_artifact_dir: Path | None = None,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)

    xs, sids, img_ids = [], [], []
    rng = np.random.default_rng(seed)
    for s_idx in active_train_indices:
        sd = subjects[s_idx]
        n_avail = len(sd["train_ids"])
        cap = (max_samples_per_subject or {}).get(s_idx)
        if cap is not None and cap < n_avail:
            pick = np.sort(rng.choice(n_avail, size=cap, replace=False))
            xs.append(sd["train_x"][torch.from_numpy(pick)])
            sids.append(torch.full((len(pick),), s_idx, dtype=torch.long))
            img_ids.extend(sd["train_ids"][i] for i in pick.tolist())
        else:
            xs.append(sd["train_x"])
            sids.append(torch.full((n_avail,), s_idx, dtype=torch.long))
            img_ids.extend(sd["train_ids"])

    train_x = torch.cat(xs, dim=0)
    train_subj = torch.cat(sids, dim=0)
    y_tr_raw = np.stack([raw_targets[i] for i in img_ids], axis=0).astype(np.float32)
    scaler = TargetStandardScaler.fit(torch.from_numpy(y_tr_raw))
    y_tr = scaler.transform(torch.from_numpy(y_tr_raw))

    from universal_brain import load_encoder

    bb = load_encoder("base", device="eeg", revision="v0.1", progress=False)
    model = SubjectAwareUBMDecoder(bb, n_subjects=len(subjects), mode=mode).to(device)
    if init_backbone_state is not None:
        model.wrapper.backbone.load_state_dict(init_backbone_state, strict=True)
    model.set_phase("probe")

    eff_bs = min(batch_size, max(32, len(set(img_ids)) // 4))
    sampler = UniqueStimulusBatchSampler(img_ids, batch_size=eff_bs, seed=seed, drop_last=True)
    loss_fn = ClipLoss(norm_kind="y", temperature=False, symmetric=False).to(device)

    readout_params = list(model.readouts.parameters())
    if model.subj_gamma is not None:
        readout_params += [model.subj_gamma, model.subj_beta]
    lora_params = [p for n, p in model.wrapper.backbone.named_parameters() if "lora_" in n]

    opt = torch.optim.AdamW(
        [
            {"params": readout_params, "lr": 5e-4},
            {"params": lora_params, "lr": 1e-4},
        ],
        weight_decay=0.0,
    )
    total_steps = max(1, max_epochs * max(1, len(sampler)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)

    best_score = -1.0
    best_ep = -1
    best_eval: dict[str, Any] = {}
    best_bb_state = None
    best_full_state = None
    no_imp = 0

    for ep in range(max_epochs):
        if ep == 3:
            model.set_phase("adapt")
        model.train()
        sampler.set_epoch(ep)
        for batch_idx in sampler:
            idx_t = torch.tensor(batch_idx, dtype=torch.long)
            xb = train_x[idx_t].to(device, dtype=torch.float32)
            sb = train_subj[idx_t].to(device)
            pb = geo.positions_for_indices(sb, device=device)
            yb = y_tr[idx_t].to(device, dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pred = model(xb, pb, sb)
                loss = loss_fn(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

        eval_map = {}
        scores = []
        for s_idx in active_train_indices:
            ev = _eval_subject(model, subjects[s_idx], s_idx, geo, scaler, raw_targets, device)
            eval_map[subjects[s_idx]["subject"]] = ev
            scores.append(ev["single_trial"]["pairwise_identification"])
        mean_score = float(np.mean(scores))
        if mean_score > best_score:
            best_score = mean_score
            best_ep = ep
            best_eval = eval_map
            best_bb_state = {k: v.detach().cpu().clone() for k, v in model.wrapper.backbone.state_dict().items()}
            best_full_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    assert best_bb_state is not None and best_full_state is not None
    artifact_files: dict[str, str] | None = None
    if save_artifact_dir is not None:
        model.load_state_dict(best_full_state, strict=True)
        artifact_files = save_subject_aware_artifact(
            save_artifact_dir,
            model,
            scaler,
            geo,
            metadata={
                "stage": "6_p4_multisubject",
                "label": label,
                "active_subjects": [subjects[i]["subject"] for i in active_train_indices],
                "best_epoch": best_ep,
                "n_train_trials": len(img_ids),
                "batch_size": eff_bs,
                "seed": seed,
                "per_subject": best_eval,
            },
        )
    del model, bb
    torch.cuda.empty_cache()

    msg = " | ".join(
        f"{s}: 1tr={v['single_trial']['pairwise_identification']*100:.2f}% avg={v['multirep_avg']['pairwise_identification']*100:.2f}%"
        for s, v in best_eval.items()
    )
    print(f"[S6-P4:{label}] mode={mode} N={len(img_ids)} ep={best_ep} -> {msg} ({time.time()-t0:.1f}s)", flush=True)
    return {
        "label": label,
        "mode": mode,
        "n_train_trials": len(img_ids),
        "batch_size": eff_bs,
        "best_epoch": best_ep,
        "per_subject": best_eval,
        "artifact_files": artifact_files,
        "elapsed_s": float(time.time() - t0),
    }, best_bb_state


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    s1 = _load_subject_cache(args.sub01_cache_json)
    s2 = _load_subject_cache(args.sub02_cache_json)
    subjects = [s1, s2]

    # P0.1: Audit unified cross-subject reserved-image set
    raw_res = json.loads(args.reserved_images_json.read_text())
    reserved_ids = raw_res["reserved_image_ids"] if isinstance(raw_res, dict) else list(raw_res)
    xsubj_audit = audit_cross_subject_caches([s1["meta"], s2["meta"]], reserved_ids)
    if not xsubj_audit["clean"]:
        raise RuntimeError(f"Cross-subject cache leakage detected: {xsubj_audit}")
    print(f"[S6-P0.1] Cross-subject audit CLEAN: {xsubj_audit['n_reserved_image_ids']} reserved IDs, 0 leaks", flush=True)

    # P0.2: Preserve actual subject-specific 3D electrode coordinates & verify channel order
    geo = SubjectGeometryRegistry()
    geo.register(s1["subject"], s1["channels"], s1["pos"])
    geo.register(s2["subject"], s2["channels"], s2["pos"])
    max_s1_s2_diff = float((s1["pos"] - s2["pos"]).abs().max().item())
    print(f"[S6-P0.2] SubjectGeometryRegistry verified ({geo.subject_names}), max_coord_diff={max_s1_s2_diff:.3e} m", flush=True)

    image_map: dict[str, str] = {}
    for sd in subjects:
        for split_k in ("train_rows", "val_holdout_rows", "val_multirep_rows"):
            for r in sd["meta"].get(split_k, []):
                if r.get("image_id") and r.get("stimulus_path"):
                    image_map.setdefault(r["image_id"], r["stimulus_path"])
    raw_targets, _ = extract_meta_dinov2_targets(image_map, sorted(image_map), args.visual_cache, device=args.device)

    runs: list[dict[str, Any]] = []

    # 1. Single-subject baselines on the exact unified cross-subject reserved partition
    r_s1, bb_s1 = _train_joint_model(
        label="single_sub01", mode="shared", subjects=subjects, active_train_indices=[0],
        geo=geo, raw_targets=raw_targets, batch_size=args.batch_size,
        max_epochs=args.max_epochs, patience=args.patience, seed=args.seed, device=device,
        save_artifact_dir=(args.artifact_dir / "single_sub01") if args.artifact_dir else None,
    )
    runs.append(r_s1)

    r_s2, _ = _train_joint_model(
        label="single_sub02", mode="shared", subjects=subjects, active_train_indices=[1],
        geo=geo, raw_targets=raw_targets, batch_size=args.batch_size,
        max_epochs=args.max_epochs, patience=args.patience, seed=args.seed, device=device,
        save_artifact_dir=(args.artifact_dir / "single_sub02") if args.artifact_dir else None,
    )
    runs.append(r_s2)

    # 2. Focused joint multi-subject scaling (default: shared model + lightweight subject_norm_lora)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for mode in modes:
        r_m, _ = _train_joint_model(
            label=f"joint_s1s2_{mode}", mode=mode, subjects=subjects, active_train_indices=[0, 1],
            geo=geo, raw_targets=raw_targets, batch_size=args.batch_size,
            max_epochs=args.max_epochs, patience=args.patience, seed=args.seed, device=device,
            save_artifact_dir=(args.artifact_dir / f"joint_s1s2_{mode}") if args.artifact_dir else None,
        )
        runs.append(r_m)

    # 3. Held-out subject limited-calibration curve (sub-01 backbone -> sub-02 at 500, 1500, 3000, 6000 trials)
    calib_runs: list[dict[str, Any]] = []
    for n_cal in (500, 1500, 3000, 6000):
        r_scratch, _ = _train_joint_model(
            label=f"sub02_scratch_n{n_cal}", mode="shared", subjects=subjects, active_train_indices=[1],
            geo=geo, raw_targets=raw_targets, batch_size=min(128, args.batch_size),
            max_epochs=18, patience=6, seed=args.seed, device=device,
            init_backbone_state=None, max_samples_per_subject={1: n_cal},
        )
        r_transfer, _ = _train_joint_model(
            label=f"sub02_transfer_from_sub01_n{n_cal}", mode="shared", subjects=subjects, active_train_indices=[1],
            geo=geo, raw_targets=raw_targets, batch_size=min(128, args.batch_size),
            max_epochs=18, patience=6, seed=args.seed, device=device,
            init_backbone_state=bb_s1, max_samples_per_subject={1: n_cal},
        )
        calib_runs.extend([r_scratch, r_transfer])

    payload = {
        "stage": "6_p4_multisubject",
        "cross_subject_audit": xsubj_audit,
        "geometry_registry": geo.to_metadata(),
        "max_s1_s2_coord_diff_m": max_s1_s2_diff,
        "architecture_comparison": runs,
        "heldout_subject_calibration": calib_runs,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(args.output_json) as tmp:
        tmp.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[S6-P4] Saved subject-aware scaling results -> {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
