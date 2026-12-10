#!/usr/bin/env python3
"""Extract full UBM token/register tensors for sub-01 and probe representations on val."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from safetensors import safe_open
from safetensors.torch import save_file as save_torch_safetensors
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mindseye.models.ubm import UBMEncoder

OCCIPITAL_10 = ("PO7", "PO5", "PO3", "POz", "PO4", "PO6", "PO8", "O1", "Oz", "O2")
PARIETO_OCCIPITAL_19 = (
    "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
    *OCCIPITAL_10,
)
FRONTAL_PREFIXES = ("Fp", "AF", "F", "FT", "FC")
CENTRAL_PREFIXES = ("T", "C", "M")
PARIETAL_PREFIXES = ("P",)
OCCIPITAL_PREFIXES = ("PO", "O")

ALPHAS = (1e1, 3e1, 1e2, 3e2, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6, 3e6, 1e7, 3e7, 1e8, 3e8)


def _norm_rows(a: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(a, axis=1, keepdims=True)
    return a / np.where(n == 0, 1.0, n)


def _pairwise_2way(pred_unit: np.ndarray, target_unit: np.ndarray) -> float:
    sim = pred_unit @ target_unit.T
    diag = np.diag(sim)[:, None]
    n = len(pred_unit)
    return float(((sim < diag).sum() + 0.5 * ((sim == diag).sum() - n)) / (n * (n - 1)))


def _ranks_500(pred_unit: np.ndarray, target_unit: np.ndarray) -> np.ndarray:
    sim = pred_unit @ target_unit.T
    diag = np.diag(sim)[:, None]
    return 0.5 + (sim > diag).sum(1) + 0.5 * (sim == diag).sum(1)


def _ranks_bank(pred_unit: np.ndarray, bank_unit: np.ndarray, positives: np.ndarray, chunk: int = 128) -> np.ndarray:
    rank = np.empty(len(pred_unit), dtype=np.float64)
    for i in range(0, len(pred_unit), chunk):
        sl = slice(i, i + chunk)
        sim = pred_unit[sl] @ bank_unit.T
        target = sim[np.arange(len(sim)), positives[sl], None]
        rank[sl] = 0.5 + (sim > target).sum(1) + 0.5 * (sim == target).sum(1)
    return rank


def cmd_extract(args: argparse.Namespace) -> int:
    t0 = time.monotonic()
    frame = pd.read_parquet(args.manifest)
    with safe_open(args.stage2_features, framework="numpy") as f:
        sample_ids = json.loads(f.metadata()["sample_ids"])
        ref_pooled = f.get_tensor("pooled").astype(np.float32)

    sel = frame.loc[frame.valid].set_index("sample_id", drop=False).loc[sample_ids].reset_index(drop=True)
    n_total = len(sel)
    row_index = {sid: i for i, sid in enumerate(sample_ids)}

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    ubm = UBMEncoder(size="base", revision="v0.1", compute_device=device)
    ubm.encoder.max_batch_size = args.batch_size
    ubm.encoder.progress = False

    # Capture register tokens from the exact same forward pass via hook on model.encoder
    n_reg = int(ubm.encoder.model.config.n_register_tokens)
    captured_regs: list[torch.Tensor] = []

    def _reg_hook(_module, _inp, out):
        if n_reg > 0:
            captured_regs.append(out[:, -n_reg:].detach().float().cpu())

    hook = ubm.encoder.model.encoder.register_forward_hook(_reg_hook)
    tokens_out: torch.Tensor | None = None
    regs_out: torch.Tensor | None = None
    channels_ref: list[str] | None = None
    max_abs = 0.0
    min_cos = 1.0

    try:
        grouped = list(sel.groupby("global_run_id", sort=True))
        for run_idx, (run_id, sub) in enumerate(grouped, 1):
            fif_rel = sub.fif_path.iloc[0]
            fif_path = Path(fif_rel)
            if not fif_path.exists():
                fif_path = (args.nod_root / "derivatives" / "preprocessed" / "raw" / Path(fif_rel).name).resolve()
            if not fif_path.exists():
                raise FileNotFoundError(f"FIF not found for run {run_id}: {fif_rel} or {fif_path}")
            starts = sub.window_start_s.astype(float).tolist()
            captured_regs.clear()
            toks, pooled = ubm.encode(fif_path, starts=starts, duration=1.0)
            toks_cpu = toks.detach().float().cpu()
            pooled_cpu = pooled.detach().float().cpu().numpy()
            chs = list(ubm.last_input["channels"])
            if channels_ref is None:
                channels_ref = chs
            elif chs != channels_ref:
                raise ValueError(f"Channel order mismatch in run {run_id}")
            n_ch = len(chs)
            if toks_cpu.shape[1] % n_ch != 0:
                raise ValueError(f"Unexpected token count {toks_cpu.shape[1]} for {n_ch} channels")
            n_t = toks_cpu.shape[1] // n_ch
            toks_4d = toks_cpu.reshape(len(sub), n_ch, n_t, toks_cpu.shape[-1])
            regs_batch = torch.cat(captured_regs, dim=0) if captured_regs else torch.empty((len(sub), 0, toks_cpu.shape[-1]))
            if len(regs_batch) != len(sub):
                raise RuntimeError(f"Register capture mismatch: got {len(regs_batch)}, expected {len(sub)}")

            if tokens_out is None:
                tokens_out = torch.empty((n_total, n_ch, n_t, toks_cpu.shape[-1]), dtype=torch.float16)
                regs_out = torch.empty((n_total, n_reg, toks_cpu.shape[-1]), dtype=torch.float32)

            idxs = np.array([row_index[sid] for sid in sub.sample_id], dtype=int)
            tokens_out[idxs] = toks_4d.to(torch.float16)
            regs_out[idxs] = regs_batch

            ref_batch = ref_pooled[idxs]
            diff = np.abs(pooled_cpu - ref_batch).max()
            cos = np.sum(pooled_cpu * ref_batch, axis=1) / (
                np.linalg.norm(pooled_cpu, axis=1) * np.linalg.norm(ref_batch, axis=1)
            )
            max_abs = max(max_abs, float(diff))
            min_cos = min(min_cos, float(cos.min()))
            if run_idx % 8 == 0 or run_idx == len(grouped):
                print(
                    f"[extract] run {run_idx:2d}/{len(grouped)} (global_run_id={run_id}) "
                    f"elapsed={time.monotonic()-t0:.1f}s max_abs={max_abs:.2e} min_cos={min_cos:.7f}",
                    flush=True,
                )
    finally:
        hook.remove()

    assert tokens_out is not None and regs_out is not None and channels_ref is not None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "sample_ids": json.dumps(sample_ids),
        "channels": json.dumps(channels_ref),
        "n_time_patches": str(tokens_out.shape[2]),
        "n_register_tokens": str(n_reg),
        "max_abs_vs_stage2_pooled": f"{max_abs:.6e}",
        "min_cos_vs_stage2_pooled": f"{min_cos:.8f}",
    }
    save_torch_safetensors({"tokens": tokens_out, "registers": regs_out}, str(args.output), metadata=meta)
    print(f"Saved {args.output} ({args.output.stat().st_size / 1e6:.1f} MB) in {time.monotonic()-t0:.1f}s")
    return 0


def _region_masks(channels: list[str]) -> dict[str, np.ndarray]:
    occ10 = np.array([c in OCCIPITAL_10 for c in channels], dtype=bool)
    po19 = np.array([c in PARIETO_OCCIPITAL_19 for c in channels], dtype=bool)
    frontal = np.array([c.startswith(FRONTAL_PREFIXES) for c in channels], dtype=bool)
    central = np.array([c.startswith(CENTRAL_PREFIXES) and not c.startswith(("CP",)) for c in channels], dtype=bool)
    # Include CP* in central-parietal bucket so all 62 channels are partitioned cleanly into 4 bands
    central = np.array([c.startswith(("T", "C", "M")) for c in channels], dtype=bool)
    parietal = np.array([c.startswith("P") and not c.startswith("PO") for c in channels], dtype=bool)
    occipital = np.array([c.startswith(("PO", "O")) for c in channels], dtype=bool)
    return dict(occ10=occ10, po19=po19, frontal=frontal, central=central, parietal=parietal, occipital=occipital)


def _run_zscore(X: np.ndarray, runs: np.ndarray) -> np.ndarray:
    out = np.empty_like(X, dtype=np.float32)
    for r in np.unique(runs):
        m = runs == r
        sub = X[m]
        mu = sub.mean(0, keepdims=True)
        sd = sub.std(0, keepdims=True)
        sd[sd == 0] = 1.0
        out[m] = (sub - mu) / sd
    return out


def _standardize(X_tr: np.ndarray, X_va: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = X_tr.mean(0, keepdims=True)
    sd = X_tr.std(0, keepdims=True)
    sd[sd == 0] = 1.0
    return (X_tr - mu) / sd, (X_va - mu) / sd


def _dual_ridge_cv_and_eval(
    Z_tr: np.ndarray,
    Z_va: np.ndarray,
    Y_tr_c: np.ndarray,
    Y_va_c: np.ndarray,
    Y_tr_raw: np.ndarray,
    runs_tr: np.ndarray,
    runs_va: np.ndarray,
    y_tr_idx: np.ndarray,
    y_va_idx: np.ndarray,
    Y_bank_raw: np.ndarray,
    Y_bank_c_unit: np.ndarray,
    device: str,
    n_shuffles: int = 20,
) -> dict:
    """Exact dual/kernel ridge with 6-fold run-grouped CV strictly inside train."""
    dev = torch.device(device)
    # Compute Gram matrices in FP64 on GPU/CPU (N_tr=3000, N_va=500)
    Zt = torch.from_numpy(Z_tr).to(dev, dtype=torch.float32)
    Zv = torch.from_numpy(Z_va).to(dev, dtype=torch.float32)
    K_tr = (Zt @ Zt.T).to(torch.float64)
    K_va = (Zv @ Zt.T).to(torch.float64)
    del Zt, Zv

    Yt = torch.from_numpy(Y_tr_c).to(dev, dtype=torch.float64)
    Yva_cu = _norm_rows(Y_va_c)

    # 6-fold run-grouped CV over train runs 1..24 (4 consecutive runs per fold)
    unique_runs = np.sort(np.unique(runs_tr))
    folds = [unique_runs[i : i + 4] for i in range(0, len(unique_runs), 4)]
    cv_scores = {a: [] for a in ALPHAS}
    for val_runs in folds:
        m_val = np.isin(runs_tr, val_runs)
        m_in = ~m_val
        idx_in = torch.from_numpy(np.flatnonzero(m_in)).to(dev)
        idx_out = torch.from_numpy(np.flatnonzero(m_val)).to(dev)
        K_in = K_tr.index_select(0, idx_in).index_select(1, idx_in)
        K_out = K_tr.index_select(0, idx_out).index_select(1, idx_in)
        Y_in = Yt.index_select(0, idx_in)
        Y_in_mu = Y_in.mean(0, keepdim=True)
        Y_in_c = Y_in - Y_in_mu
        Y_out_cu = _norm_rows((Yt.index_select(0, idx_out) - Y_in_mu).cpu().numpy())

        eigvals, Q = torch.linalg.eigh(K_in)
        eigvals = eigvals.clamp(min=0.0)
        QtY = Q.T @ Y_in_c
        KoutQ = K_out @ Q
        for a in ALPHAS:
            P = (KoutQ / (eigvals + a)) @ QtY
            cv_scores[a].append(_pairwise_2way(_norm_rows(P.cpu().numpy()), Y_out_cu))

    cv_mean = {a: float(np.mean(v)) for a, v in cv_scores.items()}
    best_alpha = max(ALPHAS, key=lambda a: cv_mean[a])

    # Fit full train at best_alpha and evaluate on val
    eigvals, Q = torch.linalg.eigh(K_tr)
    eigvals = eigvals.clamp(min=0.0)
    KvaQ = K_va @ Q
    inv = 1.0 / (eigvals + best_alpha)
    P_real = ((KvaQ * inv) @ (Q.T @ Yt)).cpu().numpy()
    P_real_u = _norm_rows(P_real)

    pw_real = _pairwise_2way(P_real_u, Yva_cu)
    per_run = {
        int(r): round(_pairwise_2way(P_real_u[runs_va == r], Yva_cu[runs_va == r]), 4)
        for r in np.unique(runs_va)
    }
    rk500 = _ranks_500(P_real_u, Yva_cu)
    r2 = float(1.0 - np.sum((P_real - Y_va_c) ** 2) / np.sum(Y_va_c ** 2))
    ps, ys = P_real.std(0), Y_va_c.std(0)
    ok = (ps > 1e-12) & (ys > 1e-12)
    dim_r = float(
        np.mean(
            np.mean((P_real[:, ok] - P_real[:, ok].mean(0)) * (Y_va_c[:, ok] - Y_va_c[:, ok].mean(0)), axis=0)
            / (ps[ok] * ys[ok])
        )
    )
    rk67 = _ranks_bank(P_real_u, Y_bank_c_unit, y_va_idx)

    # 20x within-run shuffled null at best_alpha
    shuf_2w = []
    shuf_mrr67 = []
    W_proj = (KvaQ * inv) @ Q.T  # [500, 3000]
    for seed in range(n_shuffles):
        rng = np.random.default_rng(seed)
        si = y_tr_idx.copy()
        for b in np.unique(runs_tr):
            rows = np.flatnonzero(runs_tr == b)
            si[rows] = rng.permutation(y_tr_idx[rows])
        Ys = Y_bank_raw[si]
        Ys_c = torch.from_numpy(Ys - Ys.mean(0, keepdims=True)).to(dev, dtype=torch.float64)
        Ps = (W_proj @ Ys_c).cpu().numpy()
        Ps_u = _norm_rows(Ps)
        shuf_2w.append(_pairwise_2way(Ps_u, Yva_cu))
        if seed < 5:
            shuf_mrr67.append(float(np.mean(1.0 / _ranks_bank(Ps_u, Y_bank_c_unit, y_va_idx))))

    shuf_arr = np.asarray(shuf_2w)
    z_score = float((pw_real - shuf_arr.mean()) / (shuf_arr.std() + 1e-12))
    return {
        "dim": int(Z_tr.shape[1]),
        "best_alpha": float(best_alpha),
        "cv_2way": round(cv_mean[best_alpha], 4),
        "val_2way": round(pw_real, 4),
        "val_2way_per_run": per_run,
        "shuf_2way_mean": round(float(shuf_arr.mean()), 4),
        "shuf_2way_std": round(float(shuf_arr.std()), 4),
        "shuf_2way_max": round(float(shuf_arr.max()), 4),
        "z_vs_shuf": round(z_score, 2),
        "val_500w_top1": round(float(np.mean(rk500 <= 1)), 4),
        "val_500w_top5": round(float(np.mean(rk500 <= 5)), 4),
        "val_500w_mrr": round(float(np.mean(1.0 / rk500)), 4),
        "val_67k_mrr_real": round(float(np.mean(1.0 / rk67)), 6),
        "val_67k_mrr_shuf5": round(float(np.mean(shuf_mrr67)), 6),
        "val_r2": round(r2, 5),
        "val_dim_r": round(dim_r, 4),
    }


def cmd_probe(args: argparse.Namespace) -> int:
    t0 = time.monotonic()
    frame = pd.read_parquet(args.manifest)
    with safe_open(args.tokens, framework="numpy") as f:
        sids = json.loads(f.metadata()["sample_ids"])
        channels = json.loads(f.metadata()["channels"])
        tokens = f.get_tensor("tokens").astype(np.float32)      # [4000, 62, 2, 768]
        registers = f.get_tensor("registers").astype(np.float32)  # [4000, 4, 768]
    with safe_open(args.bank, framework="numpy") as f:
        iids = json.loads(f.metadata()["image_ids"])
        Y_bank = f.get_tensor("global").astype(np.float64)

    sel = frame.loc[frame.valid].set_index("sample_id", drop=False).loc[sids].reset_index(drop=True)
    img2idx = {s: i for i, s in enumerate(iids)}
    tidx = sel.image_id.map(img2idx).to_numpy(dtype=int)
    tr = sel.split.eq("train").to_numpy()
    va = sel.split.eq("val").to_numpy()

    y_tr_idx, y_va_idx = tidx[tr], tidx[va]
    Y_tr_raw, Y_va_raw = Y_bank[y_tr_idx], Y_bank[y_va_idx]
    mu_y = Y_tr_raw.mean(0, keepdims=True)
    Y_tr_c = Y_tr_raw - mu_y
    Y_va_c = Y_va_raw - mu_y
    Y_bank_c_unit = _norm_rows(Y_bank - mu_y)
    runs_tr = sel.global_run_id.to_numpy()[tr]
    runs_va = sel.global_run_id.to_numpy()[va]

    masks = _region_masks(channels)
    device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    print(f"[probe] loaded in {time.monotonic()-t0:.1f}s | tokens={tokens.shape} regs={registers.shape} device={device}", flush=True)

    # Build candidate representations strictly on train & val (never test)
    tok_tr, tok_va = tokens[tr], tokens[va]
    reg_tr, reg_va = registers[tr], registers[va]

    def build_reps(T: np.ndarray, R: np.ndarray) -> dict[str, np.ndarray]:
        n = len(T)
        reps = {
            "mean_all": T.mean(axis=(1, 2)),
            "t0_all": T[:, :, 0, :].mean(axis=1),
            "t1_all": T[:, :, 1, :].mean(axis=1),
            "time_concat": T.mean(axis=1).reshape(n, -1),
            "occ10_t0": T[:, masks["occ10"], 0, :].mean(axis=1),
            "occ10_t0_t1": T[:, masks["occ10"], :, :].mean(axis=1).reshape(n, -1),
            "po19_t0_t1": T[:, masks["po19"], :, :].mean(axis=1).reshape(n, -1),
            "regions4_t0_t1": np.concatenate(
                [T[:, masks[k], :, :].mean(axis=1).reshape(n, -1) for k in ("frontal", "central", "parietal", "occipital")],
                axis=1,
            ),
            "registers_mean": R.mean(axis=1),
            "registers_concat": R.reshape(n, -1),
            "occ10_t0_flat": T[:, masks["occ10"], 0, :].reshape(n, -1),
            "occ10_flat": T[:, masks["occ10"], :, :].reshape(n, -1),
            "po19_flat": T[:, masks["po19"], :, :].reshape(n, -1),
            "all_t0_flat": T[:, :, 0, :].reshape(n, -1),
            "all_t1_flat": T[:, :, 1, :].reshape(n, -1),
            "all_tokens_flat": T.reshape(n, -1),
            "all_tokens_plus_reg": np.concatenate([T.reshape(n, -1), R.reshape(n, -1)], axis=1),
        }
        return reps

    reps_tr = build_reps(tok_tr, reg_tr)
    reps_va = build_reps(tok_va, reg_va)

    results = {}
    print(
        f"{'representation':24s} {'dim':>6s} {'alpha':>8s} {'cv2w':>6s} "
        f"{'val2w':>6s} {'shuf':>11s} {'z':>6s} {'500t1':>6s} {'500t5':>6s} {'500mrr':>6s} {'67kmrr':>9s} {'r':>7s}",
        flush=True,
    )
    for name in reps_tr:
        Z_tr, Z_va = _standardize(reps_tr[name], reps_va[name])
        res = _dual_ridge_cv_and_eval(
            Z_tr, Z_va, Y_tr_c, Y_va_c, Y_tr_raw, runs_tr, runs_va,
            y_tr_idx, y_va_idx, Y_bank, Y_bank_c_unit, device=device,
        )
        results[name] = res
        print(
            f"{name:24s} {res['dim']:6d} {res['best_alpha']:8.0f} {res['cv_2way']:6.4f} "
            f"{res['val_2way']:6.4f} {res['shuf_2way_mean']:.4f}±{res['shuf_2way_std']:.3f} {res['z_vs_shuf']:+6.1f} "
            f"{res['val_500w_top1']:6.3f} {res['val_500w_top5']:6.3f} {res['val_500w_mrr']:6.4f} "
            f"{res['val_67k_mrr_real']:9.6f} {res['val_dim_r']:+7.4f}",
            flush=True,
        )

    # Also test run-wise z-scoring on the top 4 distinct families
    print("\n--- Run-wise z-scored X (diagnostic for session drift) ---", flush=True)
    for name in ("mean_all", "time_concat", "po19_flat", "all_tokens_flat", "all_tokens_plus_reg"):
        Z_tr = _run_zscore(reps_tr[name], runs_tr)
        Z_va = _run_zscore(reps_va[name], runs_va)
        res = _dual_ridge_cv_and_eval(
            Z_tr, Z_va, Y_tr_c, Y_va_c, Y_tr_raw, runs_tr, runs_va,
            y_tr_idx, y_va_idx, Y_bank, Y_bank_c_unit, device=device,
        )
        key = f"{name}_runnorm"
        results[key] = res
        print(
            f"{key:24s} {res['dim']:6d} {res['best_alpha']:8.0f} {res['cv_2way']:6.4f} "
            f"{res['val_2way']:6.4f} {res['shuf_2way_mean']:.4f}±{res['shuf_2way_std']:.3f} {res['z_vs_shuf']:+6.1f} "
            f"{res['val_500w_top1']:6.3f} {res['val_500w_top5']:6.3f} {res['val_500w_mrr']:6.4f} "
            f"{res['val_67k_mrr_real']:9.6f} {res['val_dim_r']:+7.4f}",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    print(f"\nWrote {args.output} in {time.monotonic()-t0:.1f}s")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("extract")
    pe.add_argument("--manifest", type=Path, required=True)
    pe.add_argument("--stage2-features", type=Path, required=True)
    pe.add_argument("--nod-root", type=Path, required=True)
    pe.add_argument("--output", type=Path, required=True)
    pe.add_argument("--device", default="cuda")
    pe.add_argument("--batch-size", type=int, default=32)

    pp = sub.add_parser("probe")
    pp.add_argument("--manifest", type=Path, required=True)
    pp.add_argument("--tokens", type=Path, required=True)
    pp.add_argument("--bank", type=Path, required=True)
    pp.add_argument("--output", type=Path, required=True)
    pp.add_argument("--device", default="cuda")

    args = p.parse_args(argv)
    return cmd_extract(args) if args.cmd == "extract" else cmd_probe(args)


if __name__ == "__main__":
    raise SystemExit(main())
