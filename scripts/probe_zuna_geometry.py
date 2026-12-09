#!/usr/bin/env python3
"""ZUNA representation-geometry probe (linear accessibility before more QFormer).

Diagnoses whether stimulus information is linearly accessible in ZUNA without
training a large EEG→vision adapter. Uses the FULL 5s / 62-channel montage
(tc[0:40], all sensors) — not the EPOC-14 subset and not the event-centered
tc[20:36] crop used by the QFormer grids.

Feature constructors intentionally preserve coarse token structure. Naive
global mean-pool is kept only as a negative control (prior work: mean-pool
collapses trial diversity, off-diag cosine ≈ 0.999).

Experiments (run-wise split train 1-24 / val 25-28):
  A/B  : logistic category + DoM across feature modes × layers
  C/D/E: ridge → DINO-PCA-128 / CLIP-512 with embedding-distance metrics
  G    : ZUNA↔DINO concept-direction alignment (animal−vehicle or densest pair)
  F    : reference only (cite existing QFormer metrics.json; not run here)

Controls: label-shuffled (category/DoM) and target-shuffled (ridge).

Usage:
  PYTHONPATH=src python scripts/probe_zuna_geometry.py \\
    --cache-dir data/processed/zuna_latents/sub01_04_runs01_32_fixed \\
    --rae-pt data/processed/rae_embeddings/rae_dinov2_base_all.pt \\
    --clip-pt data/processed/clip_embeddings/common_embeddings.pt \\
    --out-dir outputs/zuna_geometry_probe
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

_CAT_CACHE: dict[str, str] = {}
FEATURE_MODES = ("global_mean", "pre_post", "tbin4", "tbin8", "ch_stats")
CATEGORY_LAYERS = ("post_mmd", "layer_4", "layer_8", "layer_12")
ONSET_TC = 24  # full5s back-aligned: onset ≈ sample 768 → tc 24 of 40


def parse_runs_spec(spec: str) -> set[int]:
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


def synset_category(class_id: str) -> str:
    key = str(class_id)
    if key in _CAT_CACHE:
        return _CAT_CACHE[key]
    try:
        from nltk.corpus import wordnet as wn
        cat = wn.synset_from_pos_and_offset("n", int(key[1:])).lexname()
    except Exception:
        cat = "unknown"
    _CAT_CACHE[key] = cat
    return cat


# ---------------------------------------------------------------------------
# Feature constructors — full epoch [62, 40, D], no event crop
# ---------------------------------------------------------------------------

def reshape_latent(latent: torch.Tensor, n_channels: int = 62, tc: int = 40) -> torch.Tensor:
    """[N, D] or [n_channels*tc, D] → [n_channels, tc, D] over the full 5s."""
    lat = latent.float()
    d = lat.shape[-1]
    return lat.reshape(n_channels, tc, d)


def build_features(latent: torch.Tensor, mode: str, *,
                   n_channels: int = 62, tc: int = 40, onset_tc: int = ONSET_TC) -> torch.Tensor:
    """Structure-preserving (or negative-control) pooling over the FULL epoch.

    Returns a 1-D float tensor. Modes:
      global_mean — mean over ch×all-tc → [D]           (negative control)
      pre_post    — channel-mean; pre vs post onset     → [2D]
      tbin4       — channel-mean; 4 equal temporal bins → [4D]
      tbin8       — channel-mean; 8 equal temporal bins → [8D]
      ch_stats    — per-channel mean+std over all tc    → [62*2*D]
    """
    x = reshape_latent(latent, n_channels=n_channels, tc=tc)  # [C, T, D]
    d = x.shape[-1]
    if mode == "global_mean":
        return x.mean(dim=(0, 1))
    if mode == "pre_post":
        ch_mean = x.mean(dim=0)  # [T, D]
        pre = ch_mean[:onset_tc].mean(dim=0)
        post = ch_mean[onset_tc:].mean(dim=0)
        return torch.cat([pre, post], dim=0)
    if mode == "tbin4":
        return _temporal_bins(x.mean(dim=0), n_bins=4)
    if mode == "tbin8":
        return _temporal_bins(x.mean(dim=0), n_bins=8)
    if mode == "ch_stats":
        # [C, D] mean and std over time, concatenated
        mu = x.mean(dim=1)
        sd = x.std(dim=1).clamp_min(1e-8)
        return torch.cat([mu, sd], dim=0).reshape(-1)
    raise ValueError(f"unknown feature mode: {mode}")


def _temporal_bins(ch_mean: torch.Tensor, n_bins: int) -> torch.Tensor:
    """ch_mean: [T, D] → concatenate mean of n equal temporal bins → [n*D]."""
    t, d = ch_mean.shape
    # Uneven remainder goes into the last bin.
    edges = np.linspace(0, t, n_bins + 1, dtype=int)
    parts = [ch_mean[edges[i]:edges[i + 1]].mean(dim=0) for i in range(n_bins)]
    return torch.cat(parts, dim=0)


def maybe_pca(X_train: np.ndarray, X_val: np.ndarray, max_dim: int = 256, seed: int = 42):
    """Fit PCA on train only when feat dim exceeds max_dim. Returns (Xtr, Xva, n_comp)."""
    if X_train.shape[1] <= max_dim:
        return X_train, X_val, X_train.shape[1]
    from sklearn.decomposition import PCA
    n_comp = min(max_dim, X_train.shape[0] - 1, X_train.shape[1])
    pca = PCA(n_components=n_comp, random_state=seed)
    return pca.fit_transform(X_train), pca.transform(X_val), n_comp


# ---------------------------------------------------------------------------
# Metrics / probes
# ---------------------------------------------------------------------------

def majority_baseline(y: np.ndarray) -> float:
    counts = collections.Counter(y.tolist())
    return max(counts.values()) / max(len(y), 1)


def logistic_category_probe(X_train, y_train, X_val, y_val, *,
                            C: float = 1.0, max_iter: int = 400, seed: int = 42) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    sc = StandardScaler().fit(X_train)
    Xtr = sc.transform(X_train)
    Xva = sc.transform(X_val)
    clf = LogisticRegression(C=C, max_iter=max_iter, n_jobs=-1, random_state=seed)
    clf.fit(Xtr, y_train)
    pred = clf.predict(Xva)
    acc = float((pred == y_val).mean())
    return {
        "acc": acc,
        "majority": majority_baseline(y_val),
        "n_classes": int(len(set(y_train.tolist()) | set(y_val.tolist()))),
        "n_train": int(len(y_train)),
        "n_val": int(len(y_val)),
    }


def difference_of_means(X_train, y_train, X_val, y_val, pos: str, neg: str) -> dict:
    """Train-only DoM direction; score held-out projection x·v (higher → pos)."""
    pos_mask = y_train == pos
    neg_mask = y_train == neg
    n_pos, n_neg = int(pos_mask.sum()), int(neg_mask.sum())
    if n_pos < 5 or n_neg < 5:
        return {"ok": False, "reason": f"too few train trials ({pos}={n_pos}, {neg}={n_neg})"}
    v = X_train[pos_mask].mean(axis=0) - X_train[neg_mask].mean(axis=0)
    v_norm = np.linalg.norm(v) + 1e-8
    v = v / v_norm
    scores = X_val @ v
    # AUROC-style: fraction of (pos,neg) pairs where pos scores higher
    pos_s = scores[y_val == pos]
    neg_s = scores[y_val == neg]
    if len(pos_s) == 0 or len(neg_s) == 0:
        return {"ok": False, "reason": "missing pos/neg on val"}
    # Mann-Whitney / pairwise ranking
    wins = 0
    total = 0
    for a in pos_s:
        for b in neg_s:
            wins += float(a > b)
            total += 1
    auroc = wins / max(total, 1)
    # Also report mean score gap
    return {
        "ok": True,
        "pos": pos,
        "neg": neg,
        "n_train_pos": n_pos,
        "n_train_neg": n_neg,
        "n_val_pos": int(len(pos_s)),
        "n_val_neg": int(len(neg_s)),
        "auroc": float(auroc),
        "score_gap": float(pos_s.mean() - neg_s.mean()),
        "direction": v,
    }


def ridge_fit_predict(X_train, Y_train, X_test, alpha: float = 10.0):
    """Closed-form ridge with bias. Arrays are numpy."""
    Xtr = np.concatenate([X_train, np.ones((X_train.shape[0], 1))], axis=1)
    Xte = np.concatenate([X_test, np.ones((X_test.shape[0], 1))], axis=1)
    d = Xtr.shape[1]
    xtx = Xtr.T @ Xtr + alpha * np.eye(d)
    W = np.linalg.solve(xtx, Xtr.T @ Y_train)
    return Xte @ W


def embedding_distance_np(Y_pred: np.ndarray, Y_true: np.ndarray) -> dict:
    """cos_true, cos_rand, cos_margin, rank_percentile on the val set as bank."""
    def _norm(a):
        n = np.linalg.norm(a, axis=-1, keepdims=True) + 1e-8
        return a / n
    pred = _norm(Y_pred)
    true = _norm(Y_true)
    logits = pred @ true.T  # [N, N] — within-val bank (honest for linear probe N)
    n = logits.shape[0]
    pos = np.diag(logits)
    cos_true = float(pos.mean())
    cos_rand = float(logits.mean())  # ≈ random target; diagonal barely shifts mean
    ranks = (logits > pos[:, None]).sum(axis=1).astype(np.float64)
    return {
        "cos_true": cos_true,
        "cos_rand": cos_rand,
        "cos_margin": cos_true - cos_rand,
        "rank_percentile": float((ranks / max(n - 1, 1)).mean()),
        "n": int(n),
    }


def representation_stats(X: np.ndarray, image_ids: list[str]) -> dict:
    """Effective rank, variance, same- vs different-stimulus cosine."""
    # Center
    Xc = X - X.mean(axis=0, keepdims=True)
    # Singular values for participation ratio
    try:
        s = np.linalg.svd(Xc, compute_uv=False)
        s2 = s ** 2
        eff_rank = float((s2.sum() ** 2) / ((s2 ** 2).sum() + 1e-12))
    except Exception:
        eff_rank = float("nan")
    var_mean = float(X.var(axis=0).mean())

    # Same vs different stimulus cosine (if repeats exist)
    from collections import defaultdict
    by_img = defaultdict(list)
    for i, img in enumerate(image_ids):
        by_img[img].append(i)
    repeats = {k: v for k, v in by_img.items() if len(v) >= 2}
    same_cos, diff_cos = [], []
    rng = np.random.default_rng(0)
    Xn = X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-8)
    for idxs in repeats.values():
        for a, b in zip(idxs[:-1], idxs[1:]):
            same_cos.append(float(Xn[a] @ Xn[b]))
            # one random different-image partner
            other = rng.integers(0, len(X))
            while image_ids[other] == image_ids[a]:
                other = rng.integers(0, len(X))
            diff_cos.append(float(Xn[a] @ Xn[other]))
    return {
        "eff_rank": eff_rank,
        "var_mean": var_mean,
        "n_repeat_images": int(len(repeats)),
        "same_stim_cos": float(np.mean(same_cos)) if same_cos else float("nan"),
        "diff_stim_cos": float(np.mean(diff_cos)) if diff_cos else float("nan"),
        "stim_cos_gap": (float(np.mean(same_cos) - np.mean(diff_cos)) if same_cos else float("nan")),
    }


def pick_category_pair(y_train: np.ndarray, min_each: int = 200) -> tuple[str, str] | None:
    """Prefer animal vs vehicle; else the two densest categories with ≥min_each."""
    counts = collections.Counter(y_train.tolist())
    if counts.get("noun.animal", 0) >= min_each and counts.get("noun.artifact", 0) >= min_each:
        # vehicle images sit under noun.artifact in WordNet lexname; try a finer check
        pass
    # Prefer animal vs artifact (vehicles live under artifact in lexname)
    preferred = [("noun.animal", "noun.artifact"), ("noun.animal", "noun.food"),
                 ("noun.animal", "noun.plant")]
    for a, b in preferred:
        if counts.get(a, 0) >= min_each and counts.get(b, 0) >= min_each:
            return a, b
    # Fall back: two most frequent with ≥min_each (or relax)
    ranked = [c for c, n in counts.most_common() if n >= min_each]
    if len(ranked) >= 2:
        return ranked[0], ranked[1]
    ranked = [c for c, _ in counts.most_common(2)]
    if len(ranked) == 2:
        return ranked[0], ranked[1]
    return None


def align_concept_directions(X_train, y_train, X_val, y_val,
                             Y_train, Y_val, pos: str, neg: str) -> dict:
    """Compare ZUNA DoM vs DINO DoM; measure held-out separation after each."""
    z = difference_of_means(X_train, y_train, X_val, y_val, pos, neg)
    # DINO DoM uses the *visual* targets paired with the same trial labels
    d = difference_of_means(Y_train, y_train, Y_val, y_val, pos, neg)
    if not z.get("ok") or not d.get("ok"):
        return {"ok": False, "zuna": z, "dino": d}

    v_z = z["direction"]
    v_d = d["direction"]
    # Linear map: map ZUNA features into DINO space with ridge, then project onto v_d
    Y_pred = ridge_fit_predict(X_train, Y_train, X_val, alpha=10.0)
    scores_mapped = (Y_pred / (np.linalg.norm(Y_pred, axis=-1, keepdims=True) + 1e-8)) @ v_d
    pos_s = scores_mapped[y_val == pos]
    neg_s = scores_mapped[y_val == neg]
    wins = sum(float(a > b) for a in pos_s for b in neg_s)
    total = max(len(pos_s) * len(neg_s), 1)
    # Cosine between the two concept directions after mapping v_z through W
    # Approximate: project mean(pos)-mean(neg) in predicted DINO space
    v_z_in_dino = Y_pred[y_val == pos].mean(axis=0) - Y_pred[y_val == neg].mean(axis=0)
    v_z_in_dino = v_z_in_dino / (np.linalg.norm(v_z_in_dino) + 1e-8)
    dir_cos = float(v_z_in_dino @ v_d)

    out = {
        "ok": True,
        "pos": pos,
        "neg": neg,
        "zuna_auroc": z["auroc"],
        "zuna_score_gap": z["score_gap"],
        "dino_auroc": d["auroc"],
        "dino_score_gap": d["score_gap"],
        "mapped_auroc": float(wins / total),
        "mapped_score_gap": float(pos_s.mean() - neg_s.mean()) if len(pos_s) and len(neg_s) else float("nan"),
        "direction_cosine": dir_cos,
    }
    # Drop raw direction vectors from nested dicts before JSON
    z_pub = {k: v for k, v in z.items() if k != "direction"}
    d_pub = {k: v for k, v in d.items() if k != "direction"}
    out["zuna"] = z_pub
    out["dino"] = d_pub
    return out


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_target_dict(path: str, space_hints: list[str]) -> dict[str, torch.Tensor]:
    """Load an embedding table; accept several common key layouts."""
    data = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(data, dict):
        for hint in space_hints:
            if hint in data and isinstance(data[hint], dict):
                return {str(k): v.float() for k, v in data[hint].items()}
            keyed = f"image_id_to_{hint}"
            if keyed in data and isinstance(data[keyed], dict):
                return {str(k): v.float() for k, v in data[keyed].items()}
        # CLIP table layout: parallel lists image_id + embedding
        if "image_id" in data and "embedding" in data:
            ids = [str(i) for i in data["image_id"]]
            emb = data["embedding"]
            if torch.is_tensor(emb):
                return {i: emb[j].float() for j, i in enumerate(ids)}
        # Fallback: first dict-valued key that looks like image_id → tensor
        for k, v in data.items():
            if isinstance(v, dict) and v:
                sample = next(iter(v.values()))
                if torch.is_tensor(sample):
                    print(f"[warn] using fallback target key '{k}' from {path}")
                    return {str(kk): vv.float() for kk, vv in v.items()}
    raise ValueError(f"Could not resolve target embeddings in {path}; keys={list(data.keys()) if isinstance(data, dict) else type(data)}")


_LAYER_CACHE: dict[str, dict] = {}


def load_layer_dict(cache_dir: str, layer: str) -> dict:
    key = f"{cache_dir}::{layer}"
    if key not in _LAYER_CACHE:
        path = os.path.join(cache_dir, f"latents_{layer}.pt")
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        print(f"  loading {path} ...", flush=True)
        _LAYER_CACHE[key] = torch.load(path, map_location="cpu", weights_only=False)
        # Keep at most 2 layers resident to bound RAM on large 1024-d caches.
        if len(_LAYER_CACHE) > 2:
            oldest = next(iter(_LAYER_CACHE))
            if oldest != key:
                del _LAYER_CACHE[oldest]
    return _LAYER_CACHE[key]


def gather_layer_features(cache_dir: str, layer: str, records: list[dict], mode: str,
                          n_channels: int, tc: int, onset_tc: int = ONSET_TC
                          ) -> tuple[np.ndarray, list[dict]]:
    layer_dict = load_layer_dict(cache_dir, layer)
    feats, kept = [], []
    for r in records:
        sid = r["sample_id"]
        if sid not in layer_dict:
            continue
        feats.append(build_features(
            layer_dict[sid], mode, n_channels=n_channels, tc=tc, onset_tc=onset_tc,
        ).numpy())
        kept.append(r)
    if not feats:
        raise RuntimeError(f"No features built for layer={layer} mode={mode}")
    return np.stack(feats).astype(np.float32), kept


# ---------------------------------------------------------------------------
# Main experiment driver
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", required=True, help="ZUNA latent cache (metadata.pt + latents_*.pt)")
    ap.add_argument("--rae-pt", required=True, help="RAE/DINO embedding table")
    ap.add_argument("--clip-pt", default=None, help="CLIP embedding table (optional; skips E if absent)")
    ap.add_argument("--out-dir", default="outputs/zuna_geometry_probe")
    ap.add_argument("--train-runs", default="1-24")
    ap.add_argument("--val-runs", default="25-28")
    ap.add_argument("--n-channels", type=int, default=62)
    ap.add_argument("--tc", type=int, default=40, help="Full-epoch coarse time bins (default 40 = 5s)")
    ap.add_argument("--onset-tc", type=int, default=ONSET_TC)
    ap.add_argument("--layers", default="post_mmd,layer_4,layer_8,layer_12")
    ap.add_argument("--modes", default=",".join(FEATURE_MODES))
    ap.add_argument("--ridge-alpha", type=float, default=10.0)
    ap.add_argument("--pca-dim", type=int, default=256, help="Cap feature dim via train-only PCA")
    ap.add_argument("--dino-pca-dim", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-pair-count", type=int, default=200)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_runs = parse_runs_spec(args.train_runs)
    val_runs = parse_runs_spec(args.val_runs)
    layers = [s.strip() for s in args.layers.split(",") if s.strip()]
    modes = [s.strip() for s in args.modes.split(",") if s.strip()]

    print(f"Cache: {args.cache_dir}")
    print(f"Full-epoch probe: channels={args.n_channels} tc={args.tc} onset_tc={args.onset_tc} "
          f"(NO event crop)")
    print(f"Split: train runs {sorted(train_runs)} | val runs {sorted(val_runs)}")

    meta = torch.load(os.path.join(args.cache_dir, "metadata.pt"), map_location="cpu", weights_only=False)
    print(f"Loaded {len(meta)} metadata records")

    # Resolve DINO / CLIP targets
    dino_dict = load_target_dict(args.rae_pt, ["dino_cls", "rae_unit", "rae_global"])
    print(f"DINO/RAE targets: {len(dino_dict)} images from {args.rae_pt}")
    clip_dict = None
    if args.clip_pt and os.path.exists(args.clip_pt):
        try:
            clip_dict = load_target_dict(args.clip_pt, ["common", "clip", "embedding"])
            print(f"CLIP targets: {len(clip_dict)} images from {args.clip_pt}")
        except Exception as e:
            print(f"[warn] could not load CLIP targets ({e}); skipping experiment E")
    else:
        print("[warn] --clip-pt missing; skipping experiment E")

    # Keep records that have a DINO target
    records = [r for r in meta if str(r["image_id"]) in dino_dict]
    print(f"Records with DINO target: {len(records)} / {len(meta)}")

    train_rec = [r for r in records if int(r["run_id"]) in train_runs]
    val_rec = [r for r in records if int(r["run_id"]) in val_runs]
    print(f"Train {len(train_rec)} | Val {len(val_rec)}")
    if not train_rec or not val_rec:
        raise RuntimeError("Empty train or val split — check --train-runs/--val-runs vs metadata run_id")

    rows: list[dict] = []
    summary: dict = {"config": vars(args), "category": [], "ridge": [], "alignment": [], "stats": []}

    # ------------------------------------------------------------------
    # Representation stats + category/DoM (exps A/B + layer_4/12)
    # ------------------------------------------------------------------
    best_mode_by_layer: dict[str, str] = {}
    best_acc_by_layer: dict[str, float] = {}

    for layer in layers:
        layer_path = os.path.join(args.cache_dir, f"latents_{layer}.pt")
        if not os.path.exists(layer_path):
            print(f"[skip] missing {layer_path}")
            continue
        for mode in modes:
            print(f"\n=== Category/DoM | layer={layer} mode={mode} ===")
            try:
                X_all_tr, kept_tr = gather_layer_features(
                    args.cache_dir, layer, train_rec, mode, args.n_channels, args.tc,
                    onset_tc=args.onset_tc)
                X_all_va, kept_va = gather_layer_features(
                    args.cache_dir, layer, val_rec, mode, args.n_channels, args.tc,
                    onset_tc=args.onset_tc)
            except Exception as e:
                print(f"  [skip] feature build failed: {e}")
                continue

            y_tr = np.array([synset_category(r["class_id"]) for r in kept_tr])
            y_va = np.array([synset_category(r["class_id"]) for r in kept_va])
            img_tr = [str(r["image_id"]) for r in kept_tr]
            img_va = [str(r["image_id"]) for r in kept_va]

            Xtr, Xva, n_comp = maybe_pca(X_all_tr, X_all_va, max_dim=args.pca_dim, seed=args.seed)
            print(f"  feats: train {X_all_tr.shape} → PCA {Xtr.shape} (n_comp={n_comp}); val {Xva.shape}")

            # Stats on train features (pre-PCA raw for interpretability of pool mode)
            stats = representation_stats(X_all_tr, img_tr)
            stats.update({"layer": layer, "mode": mode, "feat_dim_raw": int(X_all_tr.shape[1]),
                          "feat_dim_pca": int(Xtr.shape[1])})
            summary["stats"].append(stats)
            print(f"  stats: eff_rank={stats['eff_rank']:.1f} var={stats['var_mean']:.4f} "
                  f"same_cos={stats['same_stim_cos']:.3f} diff_cos={stats['diff_stim_cos']:.3f} "
                  f"gap={stats['stim_cos_gap']:.3f}")

            # Real logistic
            real = logistic_category_probe(Xtr, y_tr, Xva, y_va, seed=args.seed)
            # Shuffled-label control (shuffle train labels only)
            rng = np.random.default_rng(args.seed)
            y_tr_shuf = y_tr.copy()
            rng.shuffle(y_tr_shuf)
            shuf = logistic_category_probe(Xtr, y_tr_shuf, Xva, y_va, seed=args.seed)

            delta = real["acc"] - shuf["acc"]
            row = {
                "exp": "category",
                "layer": layer,
                "mode": mode,
                "acc_real": real["acc"],
                "acc_shuf": shuf["acc"],
                "delta_acc": delta,
                "majority": real["majority"],
                "n_classes": real["n_classes"],
                "n_train": real["n_train"],
                "n_val": real["n_val"],
                "feat_dim": int(Xtr.shape[1]),
            }
            rows.append(row)
            summary["category"].append(row)
            print(f"  logistic: real={real['acc']:.4f} shuf={shuf['acc']:.4f} "
                  f"Δ={delta:+.4f} majority={real['majority']:.4f} ({real['n_classes']}-way)")

            # Track best mode per layer by real−shuf Δ (then real acc)
            key_score = (delta, real["acc"])
            prev = best_acc_by_layer.get(layer)
            if prev is None or key_score > prev:
                best_acc_by_layer[layer] = key_score
                best_mode_by_layer[layer] = mode

            # DoM on densest available pair
            pair = pick_category_pair(y_tr, min_each=args.min_pair_count)
            if pair is None:
                pair = pick_category_pair(y_tr, min_each=50)
            if pair is not None:
                pos, neg = pair
                dom_real = difference_of_means(Xtr, y_tr, Xva, y_va, pos, neg)
                # Shuffled: permute train labels then recompute direction
                dom_shuf = difference_of_means(Xtr, y_tr_shuf, Xva, y_va, pos, neg)
                if dom_real.get("ok"):
                    drow = {
                        "exp": "dom",
                        "layer": layer,
                        "mode": mode,
                        "pos": pos,
                        "neg": neg,
                        "auroc_real": dom_real["auroc"],
                        "auroc_shuf": dom_shuf.get("auroc", float("nan")) if dom_shuf.get("ok") else float("nan"),
                        "score_gap_real": dom_real["score_gap"],
                        "n_train_pos": dom_real["n_train_pos"],
                        "n_train_neg": dom_real["n_train_neg"],
                    }
                    drow["delta_auroc"] = drow["auroc_real"] - (
                        drow["auroc_shuf"] if drow["auroc_shuf"] == drow["auroc_shuf"] else 0.5)
                    rows.append(drow)
                    summary["category"].append(drow)
                    print(f"  DoM {pos}−{neg}: auroc_real={dom_real['auroc']:.3f} "
                          f"shuf={drow['auroc_shuf']:.3f} gap={dom_real['score_gap']:.4f}")

    print("\nBest feature mode per layer (by Δacc):")
    for layer, mode in best_mode_by_layer.items():
        print(f"  {layer}: {mode}  score={best_acc_by_layer[layer]}")

    # ------------------------------------------------------------------
    # Ridge → DINO-PCA-128 / CLIP (exps C/D/E) on best modes
    # ------------------------------------------------------------------
    def fit_dino_pca(image_ids_train: list[str]):
        Y = torch.stack([dino_dict[i] for i in image_ids_train]).numpy()
        from sklearn.decomposition import PCA
        n_comp = min(args.dino_pca_dim, Y.shape[0] - 1, Y.shape[1])
        pca = PCA(n_components=n_comp, random_state=args.seed)
        pca.fit(Y)
        return pca

    ridge_layers = []
    for cand in ("post_mmd", "layer_8"):
        if cand in best_mode_by_layer:
            ridge_layers.append(cand)
    # If layer_4/12 beat the defaults, also ridge the overall winner
    if best_acc_by_layer:
        winner = max(best_acc_by_layer.items(), key=lambda kv: kv[1])[0]
        if winner not in ridge_layers:
            ridge_layers.append(winner)

    for layer in ridge_layers:
        mode = best_mode_by_layer[layer]
        print(f"\n=== Ridge | layer={layer} mode={mode} → DINO-PCA-{args.dino_pca_dim} ===")
        X_all_tr, kept_tr = gather_layer_features(
            args.cache_dir, layer, train_rec, mode, args.n_channels, args.tc,
            onset_tc=args.onset_tc)
        X_all_va, kept_va = gather_layer_features(
            args.cache_dir, layer, val_rec, mode, args.n_channels, args.tc,
            onset_tc=args.onset_tc)
        Xtr, Xva, _ = maybe_pca(X_all_tr, X_all_va, max_dim=args.pca_dim, seed=args.seed)
        img_tr = [str(r["image_id"]) for r in kept_tr]
        img_va = [str(r["image_id"]) for r in kept_va]
        y_tr = np.array([synset_category(r["class_id"]) for r in kept_tr])
        y_va = np.array([synset_category(r["class_id"]) for r in kept_va])

        pca = fit_dino_pca(img_tr)
        Ytr = pca.transform(torch.stack([dino_dict[i] for i in img_tr]).numpy())
        Yva = pca.transform(torch.stack([dino_dict[i] for i in img_va]).numpy())

        Y_pred = ridge_fit_predict(Xtr, Ytr, Xva, alpha=args.ridge_alpha)
        emb_real = embedding_distance_np(Y_pred, Yva)
        # Target-shuffled control: permute train targets
        rng = np.random.default_rng(args.seed + 1)
        perm = rng.permutation(len(Ytr))
        Y_pred_shuf = ridge_fit_predict(Xtr, Ytr[perm], Xva, alpha=args.ridge_alpha)
        emb_shuf = embedding_distance_np(Y_pred_shuf, Yva)

        rrow = {
            "exp": "ridge_dino",
            "layer": layer,
            "mode": mode,
            "target": f"DINO-PCA-{args.dino_pca_dim}",
            **{f"{k}_real": v for k, v in emb_real.items()},
            **{f"{k}_shuf": v for k, v in emb_shuf.items()},
            "delta_cos_margin": emb_real["cos_margin"] - emb_shuf["cos_margin"],
        }
        rows.append(rrow)
        summary["ridge"].append(rrow)
        print(f"  DINO cos_margin real={emb_real['cos_margin']:.4f} shuf={emb_shuf['cos_margin']:.4f} "
              f"Δ={rrow['delta_cos_margin']:+.4f} | rank_pct real={emb_real['rank_percentile']:.3f}")

        # CLIP ridge (exp E) — only for post_mmd by plan, but run for each ridge layer if available
        if clip_dict is not None and layer == "post_mmd":
            print(f"=== Ridge | layer={layer} mode={mode} → CLIP-512 ===")
            # Keep only trials whose image is in CLIP table
            keep_tr = [i for i, img in enumerate(img_tr) if img in clip_dict]
            keep_va = [i for i, img in enumerate(img_va) if img in clip_dict]
            if len(keep_tr) < 50 or len(keep_va) < 20:
                print(f"  [skip] too few CLIP-overlapping trials (tr={len(keep_tr)} va={len(keep_va)})")
            else:
                Xtr_c, Xva_c = Xtr[keep_tr], Xva[keep_va]
                Ytr_c = torch.stack([clip_dict[img_tr[i]] for i in keep_tr]).numpy()
                Yva_c = torch.stack([clip_dict[img_va[i]] for i in keep_va]).numpy()
                Y_pred_c = ridge_fit_predict(Xtr_c, Ytr_c, Xva_c, alpha=args.ridge_alpha)
                emb_c = embedding_distance_np(Y_pred_c, Yva_c)
                perm_c = rng.permutation(len(Ytr_c))
                emb_c_shuf = embedding_distance_np(
                    ridge_fit_predict(Xtr_c, Ytr_c[perm_c], Xva_c, alpha=args.ridge_alpha), Yva_c)
                crow = {
                    "exp": "ridge_clip",
                    "layer": layer,
                    "mode": mode,
                    "target": "CLIP-512",
                    **{f"{k}_real": v for k, v in emb_c.items()},
                    **{f"{k}_shuf": v for k, v in emb_c_shuf.items()},
                    "delta_cos_margin": emb_c["cos_margin"] - emb_c_shuf["cos_margin"],
                }
                rows.append(crow)
                summary["ridge"].append(crow)
                print(f"  CLIP cos_margin real={emb_c['cos_margin']:.4f} shuf={emb_c_shuf['cos_margin']:.4f} "
                      f"Δ={crow['delta_cos_margin']:+.4f}")

        # ------------------------------------------------------------------
        # Exp G: concept-direction alignment (once per ridge layer)
        # ------------------------------------------------------------------
        pair = pick_category_pair(y_tr, min_each=args.min_pair_count) or pick_category_pair(y_tr, min_each=50)
        if pair is not None:
            pos, neg = pair
            print(f"=== Alignment G | layer={layer} mode={mode} | {pos} − {neg} ===")
            # Use full DINO (pre-PCA) for visual DoM so the direction lives in native space
            Ytr_full = torch.stack([dino_dict[i] for i in img_tr]).numpy()
            Yva_full = torch.stack([dino_dict[i] for i in img_va]).numpy()
            align = align_concept_directions(Xtr, y_tr, Xva, y_va, Ytr_full, Yva_full, pos, neg)
            # JSON-safe
            align_pub = {k: v for k, v in align.items()}
            summary["alignment"].append({"layer": layer, "mode": mode, **align_pub})
            if align.get("ok"):
                print(f"  zuna_auroc={align['zuna_auroc']:.3f} dino_auroc={align['dino_auroc']:.3f} "
                      f"mapped_auroc={align['mapped_auroc']:.3f} dir_cos={align['direction_cosine']:.3f}")
            else:
                print(f"  [skip] alignment failed: {align}")

    # ------------------------------------------------------------------
    # Persist
    # ------------------------------------------------------------------
    df = pd.DataFrame(rows)
    csv_path = out_dir / "probe_results.csv"
    df.to_csv(csv_path, index=False)

    # Drop non-JSON-able leftovers
    def _sanitize(o):
        if isinstance(o, dict):
            return {k: _sanitize(v) for k, v in o.items() if k != "direction"}
        if isinstance(o, (list, tuple)):
            return [_sanitize(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, float) and (o != o):  # NaN
            return None
        return o

    json_path = out_dir / "probe_summary.json"
    with open(json_path, "w") as f:
        json.dump(_sanitize(summary), f, indent=2)

    print(f"\n=== Wrote {csv_path} ({len(df)} rows) ===")
    print(f"=== Wrote {json_path} ===")

    # Quick decision helpers
    cat_df = df[df["exp"] == "category"] if "exp" in df.columns else df
    if len(cat_df):
        print("\nTop category probes by Δacc:")
        print(cat_df.sort_values("delta_acc", ascending=False)
              .head(8)[["layer", "mode", "acc_real", "acc_shuf", "delta_acc", "majority"]]
              .to_string(index=False))
    ridge_df = df[df["exp"].astype(str).str.startswith("ridge")] if "exp" in df.columns else pd.DataFrame()
    if len(ridge_df):
        print("\nRidge embedding-distance:")
        cols = [c for c in ("layer", "mode", "target", "cos_margin_real", "cos_margin_shuf",
                            "delta_cos_margin", "rank_percentile_real") if c in ridge_df.columns]
        print(ridge_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
