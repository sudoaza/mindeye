#!/usr/bin/env python3
"""Stage 7.11 — global DINO information audit (A), temporal probes of the original EEG (B), global substitution (C).

Reads the frozen Stage 7.6b-repair model and the pretrained UBM. No neural training and no sealed images.

    python scripts/run_stage7_11.py --phases extract audit confirm temporal identity recon
"""

from __future__ import annotations

import csv
import gc
import gzip
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import run_stage7_10 as s710  # sets thread limits and sys.path before torch is used
import matplotlib.pyplot as plt
import numpy as np
import torch
from safetensors.torch import load_file, save_file

from mindseye.cache import digest, sha256_file, write_json
from mindseye.stage7_10_annotations import concept_id_from_folder, read_annotation_csv
from mindseye.stage7_10_semantic import exact_concept_wins
from mindseye.stage7_10_spatial import (
    build_ridge_system,
    dct15_to_spatial,
    predict_chunked,
    select_ridge,
    spatial_metrics,
    stimulus_weights,
)
from mindseye.stage7_11_global import (
    ATTRIBUTES,
    BINS_MS,
    FUSION_MEMBERS,
    LAGS,
    LEARNING_FRACTIONS,
    PREREGISTRATION,
    SFREQ,
    SPATIAL_GROUPS,
    WINDOWS_MS,
    column_pearson,
    component_predictability,
    design_recognition_sheet,
    fuse_least_squares,
    image_attributes,
    lagged_images,
    latency_centroids,
    mode_pearson_with_null,
    open_set_ranks,
    select_ridge_groups,
    trial_loss_reasons,
    vector_metrics,
)
from mindseye.stage7_1_unified_base import STAGE7_1_SEEDS, freeze_module, reconstruct_native_base_latent
from mindseye.stage7_7_diagnostics import (
    STAGE7_7_PHASE_B_SUBJECTS,
    cross_repetition_covariance_audit,
    holm_bonferroni_adjust,
)
from mindseye.stage7_8_information import NON_DC_MODES_15, paired_stimulus_bootstrap_ci
from mindseye.stage7_9_geometry import (
    CLIP_TEXT_TEMPLATES,
    apply_dino_to_clip_probe,
    clean_things_concept_name,
    fit_dino_to_clip_linear_probe,
)
from mindseye.stage7_targets import extract_ubm_intermediate_tokens

DIM = s710.DIM
W = s710.W
TOKEN_PCA_K = 64
PCA_FIT_TRIALS = 3000
EEG_SHAPE = (63, 100)
BUDGETS = {"first": 1, "avg2": 2, "avg": 10**6}
EVAL_SPLITS = ("alpha_select", "scale_calib", "dev_select", "dev_calib")
ADAPTED, FROZEN = ("a3", "a6", "a9", "a12"), ("f3", "f6", "f9", "f12")
TRAINED_HEAD = ("G0", "G0s", "G0c", "G0h")
# name: (features, per-subject fit, fit split, ridge-strength split, description)
CANDIDATES: dict[str, tuple[str, bool, str, str, str]] = {
    "G0c": ("S2", False, "readout_train", "alpha_select", "ridge on the trained head's output"),
    "G0h": ("S2", False, "alpha_select", "scale_calib", "same, fitted on encoder-unseen stimuli"),
    "G1": ("S1", False, "readout_train", "alpha_select", "AttentivePool"),
    "G1h": ("S1", False, "alpha_select", "scale_calib", "AttentivePool, fitted on encoder-unseen stimuli"),
    "G2": ("S4", False, "readout_train", "alpha_select", "full adapted tokens (48,384-d)"),
    "G2c": ("a12", False, "readout_train", "alpha_select", "adapted L12, 64 PCs per electrode"),
    "G2s": ("a12", True, "readout_train", "alpha_select", "adapted L12, one ridge per subject"),
    "G3": ("S3", False, "readout_train", "alpha_select", "posterior adapted tokens"),
    "G4a": ("a3", False, "readout_train", "alpha_select", "adapted L3"),
    "G4b": ("a6", False, "readout_train", "alpha_select", "adapted L6"),
    "G4c": ("a9", False, "readout_train", "alpha_select", "adapted L9"),
    "G5": ("adapted", False, "readout_train", "alpha_select", "adapted L3+L6+L9+L12"),
    "F3": ("f3", False, "readout_train", "alpha_select", "frozen L3"),
    "F6": ("f6", False, "readout_train", "alpha_select", "frozen L6"),
    "F9": ("f9", False, "readout_train", "alpha_select", "frozen L9"),
    "F12": ("f12", False, "readout_train", "alpha_select", "frozen L12"),
    "F12s": ("f12", True, "readout_train", "alpha_select", "frozen L12, one ridge per subject"),
    "F5": ("frozen", False, "readout_train", "alpha_select", "frozen L3+L6+L9+L12"),
    "G6": ("eeg", True, "readout_train", "alpha_select", "raw EEG 63x100, one ridge per subject"),
}
RELIABILITY_OF = ("G0", "G0c", "G1", "G5", "F5", "G6", "FUSE")


def _log(msg: str) -> None:
    print(f"[Stage7.11 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Extraction: compressed UBM layers, raw EEG and presentation times
# ---------------------------------------------------------------------------


def _token_basis(tokens: torch.Tensor, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Electrode means, top PCs over all electrodes, common scale and retained variance of `[n, 63, 768]`."""
    x = tokens.to(dev, torch.float32)
    mean = x.mean(0)
    flat = (x - mean).flatten(0, 1).double()
    lam, q = torch.linalg.eigh(flat.T @ flat / len(flat))
    top = lam[-TOKEN_PCA_K:]
    return mean, q[:, -TOKEN_PCA_K:].flip(1).float(), float(top.mean().sqrt()), float(top.sum() / lam.sum())


def extract(ctx: s710.Context) -> None:
    from universal_brain import load_encoder

    s710.extract(ctx)
    args, dev = ctx.args, ctx.device
    root = args.scratch / "layers"
    root.mkdir(parents=True, exist_ok=True)
    fingerprint = {
        "reps": json.loads((args.scratch / "reps/manifest.json").read_text())["fingerprint"],
        "k": TOKEN_PCA_K, "pca_trials": PCA_FIT_TRIALS, "schema": "stage7_11_layers_v1",
    }
    mpath = root / "manifest.json"
    if mpath.is_file():
        old = json.loads(mpath.read_text())
        if old["fingerprint"] == fingerprint and all(sha256_file(root / f) == h for f, h in old["files"].items()):
            return _log("Reusing verified layers")
    stack, rows, store, metas = s710.load_stack(ctx)
    frozen = load_encoder("base", device="eeg", revision="v0.1", progress=False).to(dev).eval()
    freeze_module(frozen)

    def layers_of(s: str, x: torch.Tensor, verify: bool) -> dict[str, torch.Tensor]:
        pos = rows[s].positions
        kw = {"batch_size": 512, "device": dev, "output_dtype": torch.float32}
        a, _ = extract_ubm_intermediate_tokens(stack.ubm, x, pos, relative_depths=(0.25, 0.5, 0.75), verify_final_layer=False, **kw)
        f, _ = extract_ubm_intermediate_tokens(frozen, x, pos, relative_depths=(0.25, 0.5, 0.75, 1.0), verify_final_layer=verify, **kw)
        if sorted(a) != [3, 6, 9] or sorted(f) != [3, 6, 9, 12]:
            raise ValueError(f"Unexpected layers {sorted(a)} / {sorted(f)}")
        return {f"a{k}": v.squeeze(2) for k, v in a.items()} | {f"f{k}": v.squeeze(2) for k, v in f.items()}

    basis: dict[str, tuple[torch.Tensor, torch.Tensor, float, float]] = {}
    files, recordings, subject_mean = {}, {s: [] for s in ctx.subjects}, {}
    for split in ctx.split_ids:  # readout_train comes first and defines every statistic
        t0 = time.time()
        key, observations = s710.split_observations(ctx, rows, split)
        reps = s710.load_reps(ctx, split)
        flat = [(s, r) for s in ctx.subjects for _, r, _ in observations[s]]
        if len(flat) != len(reps):
            raise ValueError(f"{split}: observation order differs from the token file")
        if not basis:
            pick = np.sort(np.random.default_rng(0).choice(len(flat), min(PCA_FIT_TRIALS, len(flat)), replace=False))
            acc: dict[str, list[torch.Tensor]] = {}
            for s in ctx.subjects:
                rs = [flat[i][1] for i in pick if flat[i][0] == s]
                for k, v in layers_of(s, store.fetch_rows(s, key, rs), True).items():
                    acc.setdefault(k, []).append(v)
            acc["a12"] = [reps.t["tokens"][torch.as_tensor(pick)].float()]
            basis = {k: _token_basis(torch.cat(v), dev) for k, v in acc.items()}
            _log("token PCA variance kept: " + json.dumps({k: round(b[3], 4) for k, b in basis.items()}))
            del acc
        buf: dict[str, list[torch.Tensor]] = {k: [] for k in (*ADAPTED, *FROZEN, "eeg")}
        rec_idx, onset, start = [], [], 0
        for s in ctx.subjects:
            meta_rows = metas[s]["train_rows" if key == "train_x" else "val_multirep_rows"]
            rs = [r for _, r, _ in observations[s]]
            for a in range(0, len(rs), 2048):
                chunk = rs[a : a + 2048]
                x = store.fetch_rows(s, key, chunk)
                toks = layers_of(s, x, False)
                toks["a12"] = reps.t["tokens"][start : start + len(chunk)].float()
                start += len(chunk)
                for k, v in toks.items():
                    mean, q, scale, _ = basis[k]
                    buf[k].append((((v.to(dev) - mean) @ q) / scale).flatten(1).cpu())
                buf["eeg"].append(x.to(torch.float16))
            for r in rs:
                rec = list(meta_rows[r]["recording_id"])
                if rec not in recordings[s]:
                    recordings[s].append(rec)
                rec_idx.append(recordings[s].index(rec))
                onset.append(int(meta_rows[r]["onset_sample"]))
        out = {k: torch.cat(v) for k, v in buf.items()}
        if tuple(out["eeg"].shape[1:]) != EEG_SHAPE or not torch.isfinite(out["eeg"]).all():
            raise ValueError(f"Bad EEG tensor {tuple(out['eeg'].shape)}")
        subj = torch.as_tensor(reps.subj)
        for k in (*ADAPTED, *FROZEN):
            if split == "readout_train":
                subject_mean[k] = torch.stack([out[k][subj == i].mean(0) for i in range(len(ctx.subjects))])
            out[k] = (out[k] - subject_mean[k][subj]).to(torch.float16)
            if not torch.isfinite(out[k]).all():
                raise ValueError(f"{k} overflows fp16")
        out |= {"rec": torch.tensor(rec_idx), "onset": torch.tensor(onset)}
        f = root / f"{split}.safetensors"
        save_file({k: v.contiguous() for k, v in out.items()}, str(f))
        files[f.name] = sha256_file(f)
        _log(f"layers {split}: {len(flat)} observations in {time.time() - t0:.0f}s")
        del out, buf
        gc.collect()
    write_json(mpath, {
        "fingerprint": fingerprint, "files": files, "recordings": recordings,
        "token_pca_variance_kept": {k: b[3] for k, b in basis.items()},
    })


Rows = slice | torch.Tensor


class Split:
    """Memory-mapped observations of one split; `x(name)(rows)` returns float features."""

    def __init__(self, ctx: s710.Context, name: str) -> None:
        self.reps = s710.load_reps(ctx, name)
        self.stim, self.subj, self.rep = self.reps.stim, self.reps.subj, self.reps.rep
        self.t = load_file(str(ctx.args.scratch / "layers" / f"{name}.safetensors"))
        self.ids = ctx.split_ids[name]

    def __len__(self) -> int:
        return len(self.stim)

    def x(self, name: str) -> Callable[[Rows], torch.Tensor]:
        if name.startswith("S"):
            return self.reps.x(name)
        keys = {"adapted": ADAPTED, "frozen": FROZEN}.get(name, (name,))
        return lambda r: torch.cat([self.t[k][r].flatten(1).float() for k in keys], 1)

    def eeg(self, window_ms: tuple[int, int]) -> Callable[[Rows], torch.Tensor]:
        a, b = (round(v * SFREQ / 1000) for v in window_ms)
        return lambda r: self.t["eeg"][r][:, :, a:b].flatten(1).float()


def take(fn: Callable[[Rows], torch.Tensor], rows: np.ndarray) -> Callable[[slice], torch.Tensor]:
    idx = torch.as_tensor(rows)
    return lambda sl: fn(idx[sl])


def targets(y: torch.Tensor, stim: np.ndarray, rows: np.ndarray) -> Callable[[slice], torch.Tensor]:
    idx = torch.as_tensor(stim[rows], device=y.device)
    return lambda sl: y[idx[sl]]


def row_weights(stim: np.ndarray) -> np.ndarray:
    return stimulus_weights(np.unique(stim, return_inverse=True)[1])


# ---------------------------------------------------------------------------
# 7.11A
# ---------------------------------------------------------------------------


def global_targets(ctx: s710.Context, split: str) -> torch.Tensor:
    return ctx.bank["l12_global"][ctx.bank_rows(ctx.split_ids[split])].float()


def fit_predict(
    ctx: s710.Context, splits: Mapping[str, Split], feat: str, per_subject: bool, fit: str, val: str,
    *, keep: np.ndarray | None = None, out_splits: Sequence[str] = EVAL_SPLITS,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Ridge from `feat` to the native DINO L12 global; predictions for every observation of `out_splits`."""
    dev = ctx.device
    y_fit, y_val = global_targets(ctx, fit).to(dev), global_targets(ctx, val).to(dev)
    f, v = splits[fit], splits[val]
    preds = {k: torch.empty((len(splits[k]), DIM)) for k in out_splits}
    alphas, edges, n_fit = [], [], 0
    for si in range(len(ctx.subjects)) if per_subject else (None,):
        sel = lambda d: np.arange(len(d)) if si is None else np.flatnonzero(d.subj == si)  # noqa: B023, E731
        rf, rv = sel(f), sel(v)
        if keep is not None:
            rf = rf[keep[rf]]
        system = build_ridge_system(
            take(f.x(feat), rf), {"y": targets(y_fit, f.stim, rf)}, row_weights(f.stim[rf]), device=dev,
            per_feature_scale=feat.startswith("S") or feat == "eeg",
        )
        probe, info = select_ridge(system, "y", take(v.x(feat), rv), targets(y_val, v.stim, rv), row_weights(v.stim[rv]))
        for k in out_splits:
            ro = sel(splits[k])
            if len(ro):
                x = take(splits[k].x(feat), ro)
                preds[k][torch.as_tensor(ro)] = predict_chunked(lambda sl: probe(x(sl)), len(ro))  # noqa: B023
        alphas.append(info["relative_alpha"])
        edges.append(info["at_grid_edge"])
        n_fit += len(rf)
        del system, probe
    torch.cuda.empty_cache()
    return preds, {"relative_alpha": alphas, "at_grid_edge": edges, "n_fit_trials": n_fit}


class GlobalScorer:
    """Scores observation-level global predictions on one development split."""

    def __init__(self, ctx: s710.Context, split: str, data: Split) -> None:
        self.ctx, self.data, self.ids = ctx, data, ctx.split_ids[split]
        self.gt, self.mu = global_targets(ctx, split), global_targets(ctx, "readout_train").mean(0)

    def by_subject(self, pred: torch.Tensor, budgets: Mapping[str, int] = BUDGETS) -> dict[str, dict[str, torch.Tensor]]:
        return s710.by_subject(self.ctx, self.data.reps, pred, len(self.ids), budgets)

    def __call__(self, pred: torch.Tensor) -> dict[str, Any]:
        out: dict[str, Any] = {}
        perm = np.random.default_rng(1).permutation(len(self.gt))
        shuffled = torch.as_tensor(perm[np.argsort(perm) - 1])
        for mode, preds in self.by_subject(pred).items():
            res = {s: vector_metrics(p, self.gt, self.mu, device=self.ctx.device) for s, p in preds.items()}
            ctrl = [vector_metrics(p[shuffled], self.gt, self.mu, device=self.ctx.device)[0] for p in preds.values()]
            group = vector_metrics(torch.stack(list(preds.values())).mean(0), self.gt, self.mu, device=self.ctx.device)[0]
            keys = next(iter(res.values()))[0]
            out[mode] = {
                "macro": {k: float(np.mean([r[0][k] for r in res.values()])) for k in keys},
                "per_subject": {s: r[0] for s, r in res.items()},
                "stimulus_shuffled": {k: float(np.mean([c[k] for c in ctrl])) for k in ("cosine", "r2", "two_way")},
                "subject_average_prediction": group,
                "per_stim": {k: {s: r[1][k] for s, r in res.items()} for k in next(iter(res.values()))[1]},
            }
        return out


def _line(name: str, r: Mapping[str, Any]) -> str:
    f, a = r["first"]["macro"], r["avg"]["macro"]
    return (f"{name}: cos={f['cosine']:.4f} r2={f['r2']:.5f} 2way={f['two_way']:.4f} top10={f['top10']:.4f} | "
            f"avg cos={a['cosine']:.4f} 2way={a['two_way']:.4f} | 9-subject 2way={r['avg']['subject_average_prediction']['two_way']:.4f}")


class ConceptScorer:
    """Text-based identification: frozen CLIP text of all THINGS concepts, fixed (training) centering."""

    def __init__(self, ctx: s710.Context, stimulus_ids: Sequence[str]) -> None:
        freeze = json.loads((s710.ASSETS / "stage7_10/annotation_freeze.json").read_text())
        table = read_annotation_csv(
            s710.ASSETS / "stage7_10/things_concept_annotations.csv", freeze["things_concept_annotations.csv"]
        )
        words = sorted({clean_things_concept_name(r["concept_id"]) for r in table})
        fit = ctx.split_ids["readout_train"]
        clip_fit = np.asarray(ctx.clip_bank.select_ordered(fit), dtype=np.float64)
        self.probe = fit_dino_to_clip_linear_probe(global_targets(ctx, "readout_train").numpy(), clip_fit)
        self.text = s710._text_prototypes(ctx, words, templates=CLIP_TEXT_TEMPLATES)
        self.concepts = [concept_id_from_folder(Path(ctx.image_paths[i]).parent.name) for i in stimulus_ids]
        self.true = [words.index(clean_things_concept_name(c)) for c in self.concepts]
        self.centers = {"image_center": clip_fit.mean(0), "text_center": self.text.mean(0)}
        self.n_concepts = len(words)

    def from_clip(self, embeds: np.ndarray, rows: Sequence[int] | None = None) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        """`embeds [R, N, 1024]`; results average over runs. `rows` names the stimulus of each of the N images."""
        rows = range(len(self.true)) if rows is None else rows
        true, concepts = [self.true[i] for i in rows], [self.concepts[i] for i in rows]
        ranks = open_set_ranks(embeds, self.text, true, **self.centers)
        per = {
            "concept_two_way": np.mean([exact_concept_wins(e, self.text[true], concepts) for e in embeds], 0),
            "open_set_top1": (ranks <= 1).mean(0), "open_set_top5": (ranks <= 5).mean(0),
        }
        return {k: float(v.mean()) for k, v in per.items()} | {
            "open_set_median_rank": float(np.median(ranks)), "chance_top5": 5 / self.n_concepts,
        }, per

    def from_dino(self, preds: Mapping[str, torch.Tensor]) -> dict[str, float]:
        return self.from_clip(np.stack([apply_dino_to_clip_probe(p.numpy(), self.probe) for p in preds.values()]))[0]


def _pred_path(ctx: s710.Context, name: str) -> Path:
    return ctx.args.scratch / "preds" / f"{name}.safetensors"


def load_pred(ctx: s710.Context, name: str) -> dict[str, torch.Tensor]:
    return load_file(str(_pred_path(ctx, name)))


def _reliability(ctx: s710.Context, data: Split, pred: torch.Tensor) -> dict[str, Any]:
    """Reproducible rank and cross-session identity of dev_select predictions, macro over subjects."""
    recs = json.loads((ctx.args.scratch / "layers/manifest.json").read_text())["recordings"]

    def one(si: int) -> dict[str, float]:
        rows = np.flatnonzero(data.subj == si)
        stim = data.stim[rows]
        sess = np.array([recs[ctx.subjects[si]][int(i)][2] for i in data.t["rec"][torch.as_tensor(rows)]])
        r = cross_repetition_covariance_audit(
            pred[torch.as_tensor(rows)].numpy(), [np.flatnonzero(stim == k) for k in np.unique(stim)],
            n_splits=20, n_spec_splits=3, n_null_shuffles=5, session_ids=sess,
        )
        cs = r["cross_session"]
        return {
            "effective_rank_cv": r["effective_rank_cv"], "participation_ratio_cv": r["participation_ratio_cv"],
            "split_half_cosine": r["split_half_cosine_mean"], "split_half_two_way": r["split_half_pairwise_2way_mean"],
            "cross_session_cosine": cs.get("cross_session_cosine", np.nan),
            "cross_session_two_way": cs.get("cross_session_pairwise_2way", np.nan),
        }

    with ThreadPoolExecutor(4) as pool:
        per = list(pool.map(one, range(len(ctx.subjects))))
    return {k: float(np.nanmean([p[k] for p in per])) for k in per[0]} | {"per_subject": dict(zip(ctx.subjects, per))}


def _learning_curve(ctx: s710.Context, splits: Mapping[str, Split], score: GlobalScorer) -> dict[str, Any]:
    f = splits["readout_train"]
    order = np.empty(len(f))
    rng = np.random.default_rng(20260815)
    for si in range(len(ctx.subjects)):
        r = np.flatnonzero(f.subj == si)
        order[r] = rng.permutation(len(r)) / len(r)
    subsets = {f"trials_{q:g}": order < q for q in LEARNING_FRACTIONS} | {"one_trial_per_stimulus": f.rep == 0}
    out: dict[str, Any] = {}
    for label, feat, per_subject in (("raw_eeg", "eeg", True), ("frozen_L12", "f12", False)):
        res = {}
        for k, keep in subsets.items():
            pred, info = fit_predict(ctx, splits, feat, per_subject, "readout_train", "alpha_select", keep=keep, out_splits=("dev_select",))
            res[k] = score(pred["dev_select"]) | {"fit": info}
            _log(_line(f"[{label}] {k} n={info['n_fit_trials']}", res[k]))
        steps = list(zip(LEARNING_FRACTIONS, LEARNING_FRACTIONS[1:]))
        out[label] = {
            "points": {k: s710._public({m: v[m] for m in BUDGETS}) | {"fit": v["fit"]} for k, v in res.items()},
            "per_doubling": {f"{a:g}->{b:g}": s710.compare(res[f"trials_{b:g}"], res[f"trials_{a:g}"]) for a, b in steps},
        }
    return out


def audit(ctx: s710.Context) -> None:
    args = ctx.args
    splits = {k: Split(ctx, k) for k in ctx.split_ids}
    (args.scratch / "preds").mkdir(parents=True, exist_ok=True)
    score = GlobalScorer(ctx, "dev_select", splits["dev_select"])
    concept = ConceptScorer(ctx, score.ids)
    centered = global_targets(ctx, "readout_train") - score.mu
    basis = torch.linalg.eigh((centered.double().T @ centered.double()))[1].flip(1)[:, :64]
    results: dict[str, Any] = {}
    fits: dict[str, Any] = {}

    def register(name: str, preds: Mapping[str, torch.Tensor], info: Mapping[str, Any]) -> None:
        save_file({k: v.contiguous() for k, v in preds.items()}, str(_pred_path(ctx, name)))
        r = score(preds["dev_select"])
        modes = score.by_subject(preds["dev_select"])
        for m in ("first", "avg"):
            r[m]["components"] = component_predictability(modes[m], score.gt, score.mu, basis)
            r[m]["concept"] = concept.from_dino(modes[m])
        group = {"all": torch.stack(list(modes["avg"].values())).mean(0)}
        r["avg"]["subject_average_components"] = component_predictability(group, score.gt, score.mu, basis)
        results[name], fits[name] = r, dict(info)
        c = r["first"]["components"]
        _log(_line(name, r) + f" | comps={c['n_significant_bh05']} top5={r['first']['concept']['open_set_top5']:.4f} "
             f"alpha={info.get('relative_alpha')}")

    g0 = {k: splits[k].reps.t["global"].float() for k in EVAL_SPLITS}
    register("G0", g0, {"description": "trained global head"})
    sc = splits["scale_calib"]
    y_sc = global_targets(ctx, "scale_calib")[torch.as_tensor(sc.stim)]

    def fuse(members: Mapping[str, Mapping[str, torch.Tensor]]) -> tuple[dict[str, torch.Tensor], list[float]]:
        b = fuse_least_squares([m["scale_calib"] for m in members.values()], y_sc, score.mu, row_weights(sc.stim))
        return {k: score.mu + sum(float(w) * (m[k] - score.mu) for w, m in zip(b, members.values())) for k in EVAL_SPLITS}, b.tolist()

    preds, b = fuse({"G0": g0})
    register("G0s", preds, {"description": "trained head with one scalar shrinkage", "weights": b})
    for name, (feat, per_subject, fit, val, text) in CANDIDATES.items():
        t0 = time.time()
        preds, info = fit_predict(ctx, splits, feat, per_subject, fit, val)
        register(name, preds, info | {"description": text, "seconds": time.time() - t0})
        gc.collect()
    preds, b = fuse({m: load_pred(ctx, m) for m in FUSION_MEMBERS})
    register("FUSE", preds, {"description": "least-squares fusion of " + "+".join(FUSION_MEMBERS), "weights": b})

    rank = sorted((n for n in results if n not in TRAINED_HEAD), key=lambda n: -results[n]["first"]["macro"]["cosine"])
    pairs = [(n, r) for n in results for r in ("G0", "G0c") if n != r]
    pairs += [("G5", "G2c"), ("G5", "G1"), ("F5", "F12"), ("G2c", "F12"), ("G2c", "G2"), ("G2s", "G2c"), ("F12s", "F12"),
              ("G5", "F5"), ("G2s", "G6"), ("F12s", "G6"), ("FUSE", "G1"), ("FUSE", "G5"), ("FUSE", "G6")]
    comp = {f"{a}__minus__{c}": s710.compare(results[a], results[c]) for a, c in dict.fromkeys(pairs)}
    holm = holm_bonferroni_adjust({n: comp[f"{n}__minus__G0c"]["first"]["cosine"]["p_two_sided_boot"] for n in rank})
    ref, head = results["G0c"]["first"]["macro"], results["G0"]["first"]["macro"]
    gate = {n: {
        "holm_p": holm[n],
        "relative_cosine_gain": results[n]["first"]["macro"]["cosine"] / ref["cosine"] - 1,
        "cosine_ci_low": comp[f"{n}__minus__G0c"]["first"]["cosine"]["ci95_low"],
        "two_way_change_vs_G0": results[n]["first"]["macro"]["two_way"] - head["two_way"],
    } for n in rank}
    for g in gate.values():
        g["passes_dev_select"] = bool(
            g["cosine_ci_low"] > 0 and g["holm_p"] < 0.05 and g["relative_cosine_gain"] >= 0.10 and g["two_way_change_vs_G0"] >= -0.005
        )
    write_json(args.out_dir / "global_audit.json", s710._json_safe({
        "schema": "stage7_11_global_audit_v1", "preregistration": PREREGISTRATION, "zero_sealed_access": True,
        "smoke": args.smoke, "split_digests": {k: digest(v) for k, v in ctx.split_ids.items()},
        "counts": {k: {"observations": len(v), "stimuli": len(v.ids)} for k, v in splits.items()},
        "token_pca_variance_kept": json.loads((args.scratch / "layers/manifest.json").read_text())["token_pca_variance_kept"],
        "fits": fits, "results": {n: s710._public(r) for n, r in results.items()}, "ranking": rank,
        "reconstruction_candidate": rank[0], "gate": gate, "paired": comp,
    }))
    np.savez_compressed(args.out_dir / "global_per_stimulus.npz", **{
        f"{n}|{m}|{k}": np.stack(list(v.values())).astype(np.float32)
        for n, r in results.items() for m in BUDGETS for k, v in r[m]["per_stim"].items()
    })
    plot_audit(results, args.out_dir)
    write_json(args.out_dir / "learning_curve.json", s710._json_safe({
        "schema": "stage7_11_learning_curve_v1", "smoke": args.smoke, **_learning_curve(ctx, splits, score)
    }))
    rel = {}
    for n in dict.fromkeys((*RELIABILITY_OF, rank[0])):
        t0 = time.time()
        rel[n] = _reliability(ctx, splits["dev_select"], load_pred(ctx, n)["dev_select"])
        _log(f"reliability {n}: rank={rel[n]['effective_rank_cv']:.2f} cross-session 2way="
             f"{rel[n]['cross_session_two_way']:.4f} {time.time() - t0:.0f}s")
    write_json(args.out_dir / "global_reliability.json", s710._json_safe({"schema": "stage7_11_reliability_v1", "results": rel}))


def plot_audit(results: Mapping[str, Any], out: Path) -> None:
    names = list(results)
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8), dpi=140)
    for ax, (key, title) in zip(axes, (("cosine", "Centered cosine"), ("r2", "Out-of-sample R²"), ("two_way", "Pairwise ID"))):
        for off, mode, col in ((-0.2, "first", "#4c78a8"), (0.2, "avg", "#f58518")):
            v = [results[n][mode]["macro"][key] for n in names]
            ax.bar(np.arange(len(names)) + off, v, 0.4, color=col, label={"first": "single trial", "avg": "trial average"}[mode])
        ax.axhline(results["G0"]["first"]["macro"][key], color="k", lw=0.8, ls="--")
        ax.set_xticks(range(len(names)), names, rotation=60, ha="right", fontsize=8)
        ax.set_title(title)
    axes[1].set_ylim(bottom=min(-0.02, 1.2 * min(results[n]["first"]["macro"]["r2"] for n in names if n != "G0")))
    axes[2].set_ylim(0.45)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "global_audit.png")
    plt.close(fig)


def confirm(ctx: s710.Context) -> None:
    """dev_calib check of the already-selected candidate against the trained and recalibrated heads."""
    best = json.loads((ctx.args.out_dir / "global_audit.json").read_text())["reconstruction_candidate"]
    score = GlobalScorer(ctx, "dev_calib", Split(ctx, "dev_calib"))
    res = {n: score(load_pred(ctx, n)["dev_calib"]) for n in ("G0", "G0c", best)}
    for n, r in res.items():
        _log("dev_calib " + _line(n, r))
    write_json(ctx.args.out_dir / "global_confirmation.json", s710._json_safe({
        "schema": "stage7_11_dev_calib_v1", "candidate": best, "results": {n: s710._public(r) for n, r in res.items()},
        "paired": {f"{best}__minus__{r}": s710.compare(res[best], res[r]) for r in ("G0", "G0c")},
    }))


# ---------------------------------------------------------------------------
# 7.11B
# ---------------------------------------------------------------------------


def load_attributes(ctx: s710.Context) -> dict[str, torch.Tensor]:
    ids = [i for k in ("readout_train", "alpha_select", "scale_calib", "dev_select") for i in ctx.split_ids[k]]
    path = ctx.args.out_dir / f"image_attributes_{digest(ids)[:12]}.npz"
    if path.is_file():
        values = torch.as_tensor(np.load(path)["values"])
    else:
        parts = [ids[i : i + 256] for i in range(0, len(ids), 256)]
        with ThreadPoolExecutor(8) as pool:
            values = torch.cat(list(pool.map(lambda p: image_attributes(s710.s71.load_gt_rgb_256(ctx.image_paths, p)), parts)))
        np.savez(path, values=values.numpy(), names=np.array(ATTRIBUTES))
    at = {i: k for k, i in enumerate(ids)}
    mu, sd = (f(values[: len(ctx.split_ids["readout_train"])], 0) for f in (torch.mean, torch.std))
    return {k: ((values - mu) / sd)[[at[i] for i in ctx.split_ids[k]]] for k in ("readout_train", "alpha_select", "scale_calib", "dev_select")}


def _temporal_targets(ctx: s710.Context) -> tuple[dict[str, torch.Tensor], dict[str, list[int]]]:
    """Concatenated target matrix per split and the column group of every named target."""
    attrs = load_attributes(ctx)
    y, groups = {}, {}
    for k in ("readout_train", "alpha_select", "dev_select"):
        ids = ctx.split_ids[k]
        blocks = {
            "dino_L12_global": global_targets(ctx, k), "dino_L06_global": ctx.bank["l06_global"][ctx.bank_rows(ids)].float(),
            "clip_image": torch.as_tensor(np.asarray(ctx.clip_bank.select_ordered(ids))).float(),
            "dino_L12_spatial": ctx.dct_targets(ids).flatten(1), "attributes": attrs[k],
        }
        start = 0
        for name, b in blocks.items():
            groups[name] = list(range(start, start + b.shape[1]))
            start += b.shape[1]
        y[k] = torch.cat(list(blocks.values()), 1)
    s0 = groups["dino_L12_spatial"][0]
    for g, modes in SPATIAL_GROUPS.items():
        groups[f"spatial_{g}"] = [s0 + m * DIM + d for m in modes for d in range(DIM)]
    a0 = groups.pop("attributes")[0]
    groups |= {f"attr_{n}": [a0 + i] for i, n in enumerate(ATTRIBUTES)}
    return y, groups


def temporal(ctx: s710.Context) -> None:
    args, dev = ctx.args, ctx.device
    splits = {k: Split(ctx, k) for k in ("readout_train", "alpha_select", "scale_calib", "dev_select")}
    y, groups = _temporal_targets(ctx)
    y_dev = {k: v.to(dev) for k, v in y.items()}
    mu = y["readout_train"].mean(0)
    fit, val, sel = splits["readout_train"], splits["alpha_select"], splits["dev_select"]
    n = len(sel.ids)
    report: dict[str, Any] = {}
    per_stim: dict[str, list[np.ndarray]] = {}
    for win in WINDOWS_MS:
        t0 = time.time()
        wname = f"{win[0]}-{win[1]}"
        acc: dict[str, dict[str, list[Any]]] = {m: {g: [] for g in groups} for m in ("first", "avg")}
        modes: dict[str, list[Any]] = {"first": [], "avg": []}
        stims: dict[tuple[str, str, str], list[np.ndarray]] = {}
        alphas: dict[str, list[float]] = {g: [] for g in groups}
        for si in range(len(ctx.subjects)):
            rf, rv, rs = (np.flatnonzero(d.subj == si) for d in (fit, val, sel))
            system = build_ridge_system(
                take(fit.eeg(win), rf), {"y": targets(y_dev["readout_train"], fit.stim, rf)}, row_weights(fit.stim[rf]), device=dev
            )
            probes, info = select_ridge_groups(
                system, take(val.eeg(win), rv), targets(y_dev["alpha_select"], val.stim, rv), row_weights(val.stim[rv]), groups
            )
            x = take(sel.eeg(win), rs)
            stim, rep = sel.stim[rs], sel.rep[rs]
            for g, probe in probes.items():
                p = predict_chunked(lambda sl: probe(x(sl)), len(rs))  # noqa: B023
                alphas[g].append(info[g]["relative_alpha"])
                gt = y["dev_select"][:, groups[g]]
                for m, keep in (("first", rep == 0), ("avg", rep >= 0)):
                    pm = s710.average_by_group(p[torch.as_tensor(np.flatnonzero(keep))], stim[keep], n)
                    if g.startswith("attr_"):
                        r, prod = column_pearson(pm, gt)
                        acc[m][g].append({"pearson": float(r[0])})
                        stims.setdefault((g, m, "pearson"), []).append(prod[:, 0])
                        continue
                    summary, per = vector_metrics(pm, gt, mu[groups[g]], device=dev)
                    acc[m][g].append(summary)
                    for k in ("cosine", "two_way"):
                        stims.setdefault((g, m, k), []).append(per[k])
                    if g == "dino_L12_spatial":
                        modes[m].append(spatial_metrics(
                            pm.view(n, 15, DIM), gt.view(n, 15, DIM), mu[groups[g]], device=dev
                        )[0]["mode_pearson"])
            del system, probes
        for (g, m, k), v in stims.items():
            per_stim[f"{wname}|{g}|{m}|{k}"] = np.stack(v).astype(np.float32)
        report[wname] = {m: {g: {k: float(np.mean([r[k] for r in v])) for k in v[0]} | {
            "per_subject": {s: r.get("two_way", r.get("pearson")) for s, r in zip(ctx.subjects, v)}
        } for g, v in acc[m].items()} | {"mode_pearson": np.mean(modes[m], 0).tolist()} for m in acc} | {"relative_alpha": alphas}
        f = report[wname]["first"]
        _log(f"{wname} ms: " + " ".join(f"{g}={f[g]['two_way']:.4f}" for g in groups if not g.startswith("attr_"))
             + f" lumLR r={f['attr_luminance_left_right']['pearson']:.3f} lum r={f['attr_luminance']['pearson']:.3f} {time.time() - t0:.0f}s")
        torch.cuda.empty_cache()
    np.savez_compressed(args.out_dir / "temporal_per_stimulus.npz", **per_stim)

    # Above-chance information per target and bin; attributes use their z-product, whose mean is r.
    names = [f"{a}-{b}" for a, b in WINDOWS_MS]
    above = lambda g, m, w: (  # noqa: E731
        per_stim[f"{w}|{g}|{m}|pearson"] if g.startswith("attr_") else per_stim[f"{w}|{g}|{m}|two_way"] - 0.5
    )
    centers = [(a + b) / 2 for a, b in BINS_MS]
    latency = {m: latency_centroids(
        {g: np.stack([above(g, m, w).mean(0) for w in names[:5]]) for g in groups}, centers, reference="spatial_left_right"
    ) for m in ("first", "avg")}
    as_subj = lambda v: dict(zip(ctx.subjects, v))  # noqa: E731
    windows = {g: {f"{a}__minus__{b}": paired_stimulus_bootstrap_ci(as_subj(above(g, "first", a)), as_subj(above(g, "first", b)))
                   for a, b in (("0-200", "0-500"), ("100-400", "0-500"), ("200-300", "100-200"), ("300-400", "100-200"))} for g in groups}
    chance = {g: {w: paired_stimulus_bootstrap_ci(as_subj(above(g, "first", w)), as_subj(np.zeros_like(above(g, "first", w)))) for w in names}
              for g in groups}
    del y_dev
    torch.cuda.empty_cache()
    lag, loss = sequence_probes(ctx, splits)
    write_json(args.out_dir / "temporal_probes.json", s710._json_safe({
        "schema": "stage7_11_temporal_v1", "preregistration": PREREGISTRATION, "smoke": args.smoke, "zero_sealed_access": True,
        "fit": "one ridge per subject on every cached training trial", "windows": report, "modes_uv": NON_DC_MODES_15,
        "spatial_groups": SPATIAL_GROUPS, "latency_centroids": latency, "window_contrasts_first": windows,
        "above_chance_first": chance, "neighbour_image_probes": lag,
    }))
    write_json(args.out_dir / "trial_loss.json", s710._json_safe({"schema": "stage7_11_trial_loss_v1", "per_subject": loss}))
    plot_temporal(report, lag, args.out_dir)


def manifest_rows(meta: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every presentation in the manifest the EEG cache was built from; later subjects are archived gzipped."""
    path = Path(meta["manifest"])
    if path.is_file():
        raw = path.read_bytes()
    else:
        raw = gzip.decompress((W / "stage6_7_manifests" / f"{path.name}.gz").read_bytes())
    if hashlib.sha256(raw).hexdigest() != meta["manifest_sha256"]:
        raise ValueError(f"Manifest {path.name} differs from the one the EEG cache was built from")
    return [json.loads(line) for line in raw.splitlines()]


def _read_events(meta: Mapping[str, Any]) -> tuple[list[tuple[tuple[str, ...], float, str | None]], dict[tuple[str, ...], float]]:
    events, rate = [], {}
    for r in manifest_rows(meta):
        rec = tuple(str(r[k]) for k in ("dataset", "subject_id", "session_id", "run_id"))
        rate[rec] = float(r["sfreq"])
        events.append((rec, r["onset_sample"] / rate[rec], r["image_id"]))
    return events, rate


def sequence_probes(ctx: s710.Context, splits: Mapping[str, Split]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Decode the image shown `lag` presentations away from the same EEG window; count why trials were dropped.

    The lagged image decides the split: fit `readout_train`, strength `alpha_select`, score `scale_calib`. Images
    outside those lists, including every reserved one, are never looked up in the target bank.
    """
    dev = ctx.device
    layers = json.loads((ctx.args.scratch / "layers/manifest.json").read_text())
    pool = [splits[k] for k in ("readout_train", "alpha_select", "scale_calib")]
    subj = np.concatenate([d.subj for d in pool])
    eeg = torch.cat([d.t["eeg"] for d in pool])
    rec_i, onset = (torch.cat([d.t[k] for d in pool]).numpy() for k in ("rec", "onset"))
    of = {i: (r, k) for r, name in enumerate(("readout_train", "alpha_select", "scale_calib")) for k, i in enumerate(ctx.split_ids[name])}
    y = [torch.cat([global_targets(ctx, k), ctx.bank["l06_global"][ctx.bank_rows(ctx.split_ids[k])].float()], 1).to(dev)
         for k in ("readout_train", "alpha_select", "scale_calib")]
    groups = {"dino_L12_global": range(DIM), "dino_L06_global": range(DIM, 2 * DIM)}
    mu = y[0].mean(0).cpu()
    train_ids = set(ctx.canon["train_fit_ids"])
    wins = (*BINS_MS, (0, 500))
    acc: dict[str, list[dict[str, Any]]] = {}
    loss: dict[str, Any] = {}
    for si, s in enumerate(ctx.subjects):
        t0 = time.time()
        meta = json.loads((ctx.args.neuro_cache_dir / f"{s}{ctx.args.cache_tag}.json").read_text())
        events, rate = _read_events(meta)
        reserved = set(meta["complete_reserved_image_ids"])
        recs = [tuple(str(v) for v in r) for r in layers["recordings"][s]]
        rows = np.flatnonzero(subj == si)
        queries = [(recs[rec_i[r]], onset[r] / rate[recs[rec_i[r]]]) for r in rows]
        cached = {(rec, round(r["onset_sample"] / rate[rec], 3)) for r in meta["train_rows"] for rec in [tuple(map(str, r["recording_id"]))]}
        loss[s] = trial_loss_reasons(events, train_ids, reserved, cached)
        images = lagged_images(events, queries)
        for lag in LAGS:
            hit = [of.get(i, (-1, -1)) for i in images[lag]]
            which, stim = np.array([h[0] for h in hit]), np.array([h[1] for h in hit])
            part = [rows[which == r] for r in range(3)]
            st = [stim[which == r] for r in range(3)]
            if min(map(len, part)) < 20:
                continue
            uniq, first = np.unique(st[2], return_index=True)
            gt = y[2][torch.as_tensor(uniq, device=dev)].cpu()
            for win in wins:
                a, b = (round(v * SFREQ / 1000) for v in win)
                x = lambda r: eeg[r][:, :, a:b].flatten(1).float()  # noqa: B023, E731
                system = build_ridge_system(
                    take(x, part[0]), {"y": targets(y[0], st[0], np.arange(len(st[0])))}, row_weights(st[0]), device=dev
                )
                probes, _ = select_ridge_groups(
                    system, take(x, part[1]), targets(y[1], st[1], np.arange(len(st[1]))), row_weights(st[1]), groups
                )
                xe = x(torch.as_tensor(part[2][first]))
                for g, p in probes.items():
                    c = list(groups[g])
                    m = vector_metrics(p(xe), gt[:, c], mu[c], device=dev)[0]
                    acc.setdefault(f"lag{lag:+d}|{win[0]}-{win[1]}|{g}", []).append(m | {"n": len(uniq), "subject": s})
        _log(f"sequence probes {s}: loss={loss[s]} {time.time() - t0:.0f}s")
    out = {k: {
        "two_way": float(np.mean([m["two_way"] for m in v])), "cosine": float(np.mean([m["cosine"] for m in v])),
        "two_way_sem_over_subjects": float(np.std([m["two_way"] for m in v], ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None,
        "n_stimuli_per_subject": [m["n"] for m in v],
    } for k, v in acc.items()}
    return out, loss


def plot_temporal(report: Mapping[str, Any], lag: Mapping[str, Any], out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8), dpi=140)
    x = [(a + b) / 2 for a, b in BINS_MS]
    names = [f"{a}-{b}" for a, b in BINS_MS]
    for g in ("dino_L12_global", "dino_L06_global", "clip_image", "dino_L12_spatial", "spatial_left_right", "spatial_up_down"):
        axes[0].plot(x, [report[w]["first"][g]["two_way"] for w in names], marker="o", label=g)
    for n in ("luminance", "contrast", "edge_energy", "luminance_left_right", "luminance_up_down", "luminance_center_surround"):
        axes[1].plot(x, [report[w]["first"][f"attr_{n}"]["pearson"] for w in names], marker="o", label=n)
    for k in LAGS:
        v = [lag.get(f"lag{k:+d}|{w}|dino_L12_global", {}).get("two_way", np.nan) for w in names]
        axes[2].plot(x, v, marker="o", label={0: "shown image", -1: "previous", 1: "next"}.get(k, f"lag {k:+d}"))
    for ax, t, base in zip(axes, ("Pairwise ID, single trial", "Attribute Pearson r, single trial", "Neighbouring images, L12 global pairwise ID"), (0.5, 0, 0.5)):
        ax.axhline(base, color="k", lw=0.8, ls="--")
        ax.set_xlabel("ms after onset of the shown image (100 ms bins)")
        ax.set_title(t)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "temporal_probes.png")
    plt.close(fig)


def identity(ctx: s710.Context) -> None:
    """Is DINO spatial structure, and what EEG recovers of it, explained by image identity (ground-truth global)?"""
    dev = ctx.device
    g = {k: global_targets(ctx, k) for k in ("readout_train", "alpha_select", "dev_select")}
    s = {k: ctx.dct_targets(ctx.split_ids[k]).flatten(1) for k in g}
    system = build_ridge_system(lambda r: g["readout_train"][r], {"y": lambda r: s["readout_train"][r]}, np.ones(len(g["readout_train"])), device=dev)
    probe, info = select_ridge(system, "y", lambda r: g["alpha_select"][r], lambda r: s["alpha_select"][r], np.ones(len(g["alpha_select"])))
    gt, mu = s["dev_select"].view(-1, 15, DIM), s["readout_train"].mean(0)
    n = len(gt)
    from_gt = probe(g["dev_select"]).cpu().view(-1, 15, DIM)
    residual = gt - from_gt
    reps = s710.load_reps(ctx, "dev_select", drop=("clip",))
    rec = torch.load(ctx.args.s710_dir / "probe_S1_ridge.pt", weights_only=True)
    eeg_probe = s710.predictor_from_record(rec, dev)
    sources = {
        "S0_trained_spatial_head": reps.t["s0_dct"].float(),
        "S1_ridge_from_pooled": predict_chunked(lambda r: eeg_probe(reps, r), len(reps)).view(-1, 15, DIM),
        "predicted_global_through_gt_map": predict_chunked(lambda r: probe(reps.t["global"][r]), len(reps)).view(-1, 15, DIM),
    }
    out: dict[str, Any] = {"gt_global_to_spatial": spatial_metrics(from_gt, gt, mu, device=dev)[0] | info}
    for name, v in sources.items():
        for m, preds in s710.by_subject(ctx, reps, v, n).items():
            out[f"{name}|{m}"] = {
                "with_ground_truth": mode_pearson_with_null(preds, gt, device=dev),
                "with_part_unexplained_by_gt_global": mode_pearson_with_null(preds, residual, device=dev),
            }
    group = lambda v: {k: float(np.mean([v[i] for i in c])) for k, c in SPATIAL_GROUPS.items()}  # noqa: E731
    summary = {"gt_global_to_spatial": {k: group(out["gt_global_to_spatial"][k]) for k in ("mode_pearson", "mode_r2")}} | {
        k: {t: group(r["pearson"]) for t, r in v.items()} for k, v in out.items() if "|" in k
    }
    _log("identity: " + json.dumps(summary))
    write_json(ctx.args.out_dir / "identity_audit.json", s710._json_safe({
        "schema": "stage7_11_identity_v1", "modes_uv": NON_DC_MODES_15, "groups": SPATIAL_GROUPS, "group_means": summary, "results": out,
    }))


# ---------------------------------------------------------------------------
# 7.11C
# ---------------------------------------------------------------------------


def recon(ctx: s710.Context) -> None:
    args = ctx.args
    best = json.loads((args.out_dir / "global_audit.json").read_text())["reconstruction_candidate"]
    subjects = ctx.subjects[:1] if args.smoke else list(STAGE7_7_PHASE_B_SUBJECTS)
    seeds = list(STAGE7_1_SEEDS)[: 1 if args.smoke else None]
    eval_ids = [r["stimulus_id"] for r in ctx.cohort]
    sel_ids = ctx.split_ids["dev_select"]
    gal = [sel_ids.index(i) for i in eval_ids]
    pos_mean = ctx.bank["l12_train_position_mean"].float()
    calib, hold, first = s710.locked_calibration(ctx)
    budgets = {"R1": 1, "R2": 2, "R4": 4}

    # Averaging changes the prediction RMS; mapper_holdout has about one trial per subject, so use dev_calib.
    cal = s710.load_reps(ctx, "dev_calib", drop=("tokens", "s0_dct"))
    cal_ids = ctx.split_ids["dev_calib"]
    cal_gt = ctx.bank["l12_global"][ctx.bank_rows(cal_ids)]
    ns = len(ctx.subjects)
    for c, per in s710.by_subject(ctx, cal, cal.t["global"], len(cal_ids), budgets).items():
        calib[f"{c}_dev_calib"] = s710._rms_scale(torch.cat(list(per.values())), cal_gt.repeat(ns, 1), np.array(cal_ids * ns))
    sc, rows = hold["scale_calib"], torch.as_tensor(first["scale_calib"])
    ids = np.array(ctx.split_ids["scale_calib"])[sc.stim[first["scale_calib"]]]
    gt = ctx.bank["l12_global"][ctx.bank_rows(ids.tolist())]
    for c, name in (("Rcal", "G0c"), ("Rbest", best)):
        calib[c] = s710._rms_scale(load_pred(ctx, name)["scale_calib"][rows], gt, ids)
    del hold, cal

    sel = s710.load_reps(ctx, "dev_select", drop=("clip", "tokens"))
    n = len(sel_ids)
    glob = s710.by_subject(ctx, sel, sel.t["global"], n, budgets)
    for c, name in (("Rcal", "G0c"), ("Rbest", best)):
        glob[c] = s710.by_subject(ctx, sel, load_pred(ctx, name)["dev_select"], n)["first"]
    spatial = {s: dct15_to_spatial(v[gal]) for s, v in s710.by_subject(ctx, sel, sel.t["s0_dct"], n)["first"].items()}
    scale = {c: args.g_frac * calib[k]["global_scale_uncapped"] for c, k in (
        ("R1", "global"), ("R2", "R2_dev_calib"), ("R4", "R4_dev_calib"), ("Rcal", "Rcal"), ("Rbest", "Rbest"))} | {"RGT": 1.0}
    s_scale = args.s_frac * calib["S0_locked_spatial_scale"]
    gt_g = ctx.bank["l12_global"][ctx.bank_rows(eval_ids)]
    reps_used = {c: float(np.mean([min(k, int(((sel.stim == g) & (sel.subj == ctx.subjects.index(s))).sum()))
                                   for s in subjects for g in gal])) for c, k in budgets.items()}
    describe = {
        "R1": "trained head, one trial", "Rcal": "recalibrated trained head, one trial", "R2": "trained head, two trials averaged",
        "R4": "trained head, up to four trials averaged", "Rbest": f"{best}, one trial", "RGT": "ground-truth global",
    }
    scorer = s710.ReconScorer(ctx, subjects, seeds)
    concept = ConceptScorer(ctx, eval_ids)
    for c in describe:
        latents = {s: reconstruct_native_base_latent(
            gt_g if c == "RGT" else glob[c][s][gal], spatial[s], pos_mean, global_scale=scale[c], spatial_scale=s_scale,
        ) for s in subjects}
        scorer.score(c, latents, {"global": describe[c], "global_scale": scale[c]})
        summ, per = concept.from_clip(scorer.clip[c])
        runs = len(seeds)
        ranks = open_set_ranks(scorer.clip[c], concept.text, concept.true, **concept.centers)
        for k, t in (("open_set_top1", 1), ("open_set_top5", 5)):
            hits = (ranks <= t).astype(float).reshape(len(subjects), runs, -1).mean(1)
            scorer.per_stim[c][k] = dict(zip(subjects, hits))
        scorer.macro[c] |= {k: summ[k] for k in ("open_set_top1", "open_set_top5", "open_set_median_rank", "chance_top5")}
        _log(f"{c}: open-set top5={summ['open_set_top5']:.4f} (chance {summ['chance_top5']:.4f}) median rank={summ['open_set_median_rank']:.0f}")
    paired = {f"{a}_vs_{b}": scorer.paired(a, b) for a, b in (
        ("Rcal", "R1"), ("Rbest", "R1"), ("Rbest", "Rcal"), ("R2", "R1"), ("R4", "R1"), ("R4", "R2"), ("RGT", "R1"), ("RGT", "R4"))}
    primary = ("convnext_2way", "dino_2way", "open_set_top5")
    write_json(args.out_dir / "global_substitution.json", s710._json_safe({
        "schema": "stage7_11_substitution_v1", "preregistration": PREREGISTRATION, "zero_sealed_access": True, "smoke": args.smoke,
        "subjects": subjects, "seeds": seeds, "candidate": best, "calibration": calib, "mean_trials_averaged": reps_used,
        "spatial": "trained head, one trial, in every condition", "decoder": {"g_frac": args.g_frac, "s_frac": args.s_frac, "strength": args.strength},
        "conditions": scorer.macro, "paired": paired,
        "holm_primary": holm_bonferroni_adjust({
            f"{c}|{k}": paired[f"{c}_vs_R1"][k]["p_two_sided_boot"] for c in ("Rcal", "Rbest") for k in primary}),
    }))
    scorer.save_per_stimulus(args.out_dir / "recon_per_stimulus.npz")
    scorer.render(args.out_dir / "substitution_grid.jpg", ("GT", *describe))
    write_recognition_sheet([clean_things_concept_name(c) for c in scorer.concepts], {k: scorer.first_run[k] for k in ("R1", "R4", "Rbest", "RGT")},
                            args.out_dir, {"subject": scorer.subjects[0], "seed": scorer.seeds[0]})


def write_recognition_sheet(names: Sequence[str], shown: Mapping[str, torch.Tensor], out: Path, info: Mapping[str, Any]) -> None:
    """Numbered images without condition labels, a form with five options each, and the key in a separate file."""
    conditions = list(shown)  # condition -> uint8 images `[N, 3, H, W]` of the stimuli called `names`
    per = min(24, len(set(names)) // len(conditions))
    key = design_recognition_sheet(names, conditions, per_condition=per)
    cols = 8
    images = [shown[k["condition"]][k["stimulus"]].float() / 255 for k in key]
    rows = [images[i : i + cols] for i in range(0, len(images), cols)]
    labels = [f"items {i + 1}-{i + len(r)}" for i, r in zip(range(0, len(images), cols), rows)]
    s710._render_contact_grid(rows, labels, [f"+{c}" for c in range(cols)], out / "recognition_sheet.jpg", tile=208)
    with (out / "recognition_form.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["item", "A", "B", "C", "D", "E", "your_answer"])
        w.writerows([k["item"], *k["options"], ""] for k in key)
    write_json(out / "recognition_key.json", dict(info) | {"items": key})


def main() -> None:
    args = s710.parse_args(PHASES, W / "stage7_11", Path("/tmp/stage7_11"), __doc__)
    args.s710_dir = W / "stage7_10"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.scratch.mkdir(parents=True, exist_ok=True)
    s710.run_phases(s710.load_context(args, load_l06=True), PHASES)


PHASES = {"extract": extract, "audit": audit, "confirm": confirm, "temporal": temporal, "identity": identity, "recon": recon}

if __name__ == "__main__":
    main()
