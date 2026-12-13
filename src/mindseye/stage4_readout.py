"""Reusable Stage 4 joint/PCA ridge readout fitting, persistence, and standalone inference.

Methodological notes recorded explicitly in every exported artifact contract:
- The incumbent occipital feature bank extracts layer-12 tokens from the [-0.5, 1.0) s
  contextual UBM forward pass (3 x 100-sample patches at 200 Hz). Patch index 1 covers
  [0.0, 0.5) s within that contextualized 3-patch forward pass; it is NOT an isolated
  [0.0, 0.5) s forward pass.
- PCA-768 projection is followed by per-component training standardization inside ridge
  fitting, which effectively whitens the 768 PCA coordinates.
- Ridge regularization scales with input width (`penalty = alpha * width / 768`), so
  comparing 6,144-dim concatenation against 768-dim PCA-768 does not isolate electrode
  structure from regularization and normalization differences.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file, save_file
import torch

from mindseye.cache import atomic_path, canonical


def _compute_device():
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def fit_ridge_parameters(x_train, y_train, *, alpha: float = 100.0):
    """Fit train-only standardized multi-target ridge with an unpenalized intercept.

    Matches `probe_things_context.ridge_fit_predict` exactly in float64.
    """
    if alpha <= 0:
        raise ValueError("ridge alpha must be positive")
    dev = _compute_device()
    xt = torch.as_tensor(x_train, dtype=torch.float64, device=dev)
    yt = torch.as_tensor(y_train, dtype=torch.float64, device=dev)
    if xt.ndim != 2 or yt.ndim != 2 or len(xt) != len(yt) or len(xt) < 2:
        raise ValueError("ridge requires aligned 2D training features and targets with >= 2 rows")
    x_mean = xt.mean(0)
    x_std = xt.std(0).clamp_min(1e-6)
    y_mean = yt.mean(0)
    x = (xt - x_mean) / x_std
    width = int(x.shape[1])
    penalty = float(alpha * width / 768.0)
    if width > len(x):
        gram = x @ x.T
        gram.diagonal().add_(penalty)
        dual = torch.linalg.solve(gram, yt - y_mean)
        weight = x.T @ dual
    else:
        gram = x.T @ x
        gram.diagonal().add_(penalty)
        weight = torch.linalg.solve(gram, x.T @ (yt - y_mean))
    return {
        "x_mean": x_mean.cpu().contiguous(),
        "x_std": x_std.cpu().contiguous(),
        "ridge_weight": weight.cpu().contiguous(),
        "y_mean": y_mean.cpu().contiguous(),
        "alpha": float(alpha),
        "effective_penalty": penalty,
        "feature_width": width,
    }


def predict_with_parameters(x, params):
    """Apply persisted PCA (optional), input standardization, and linear ridge readout.

    Returns raw predicted visual vectors BEFORE cosine normalization (float32).
    """
    xv = torch.as_tensor(x, dtype=torch.float64)
    if "pca_basis" in params:
        pca_mean = torch.as_tensor(params["pca_mean"], dtype=torch.float64)
        pca_basis = torch.as_tensor(params["pca_basis"], dtype=torch.float64)
        xv = (xv - pca_mean) @ pca_basis
    x_mean = torch.as_tensor(params["x_mean"], dtype=torch.float64)
    x_std = torch.as_tensor(params["x_std"], dtype=torch.float64)
    weight = torch.as_tensor(params["ridge_weight"], dtype=torch.float64)
    y_mean = torch.as_tensor(params["y_mean"], dtype=torch.float64)
    standardized = (xv - x_mean) / x_std
    return (standardized @ weight + y_mean).float()


def fit_pca_basis(x_train, k: int = 768):
    """Fit top-k unwhitened training PCA basis via exact SVD or covariance eigh."""
    xt = torch.as_tensor(x_train, dtype=torch.float32)
    if xt.ndim != 2 or len(xt) < 2:
        raise ValueError("PCA requires 2D training features with >= 2 rows")
    n, d = xt.shape
    max_k = min(n, d)
    if k < 1 or k > max_k:
        raise ValueError(f"PCA rank k={k} out of range [1, {max_k}]")
    mean = xt.mean(0)
    xc = xt - mean
    # For large matrices (e.g. 20k x 18k), exact eigendecomposition of the smaller Gram
    # matrix on GPU/CPU is mathematically identical to SVD and orders of magnitude faster.
    if max(n, d) > 8192:
        dev = _compute_device()
        xc_d = xc.to(device=dev, dtype=torch.float32)
        if d <= n:
            cov = xc_d.T @ xc_d
            _, eigvecs = torch.linalg.eigh(cov)
            basis = eigvecs[:, -k:].flip(1).cpu().contiguous()
        else:
            gram = xc_d @ xc_d.T
            eigvals, eigvecs = torch.linalg.eigh(gram)
            top_vals = eigvals[-k:].flip(0).clamp_min(1e-12)
            top_vecs = eigvecs[:, -k:].flip(1)
            basis = ((xc_d.T @ top_vecs) / top_vals.sqrt()).cpu().contiguous()
        # Deterministic sign canonicalization by largest-magnitude entry per component.
        idx = basis.abs().argmax(0)
        signs = torch.where(basis[idx, torch.arange(k)] < 0, -1.0, 1.0)
        basis = (basis * signs).contiguous()
        return mean.contiguous(), basis
    _, _, vh = torch.linalg.svd(xc, full_matrices=False)
    basis = vh[:k].T.contiguous()
    return mean.contiguous(), basis


def extract_readout_inputs(tokens, *, patch_indices: Sequence[int], mode: str):
    """Convert `(N, C, P, D)` electrode-patch tokens into a 2D feature matrix for `mode`."""
    t = torch.as_tensor(tokens, dtype=torch.float32)
    if t.ndim != 4:
        raise ValueError(f"expected 4D tokens (N, C, P, D), got shape {tuple(t.shape)}")
    idx = list(patch_indices)
    selected = t[:, :, idx, :]
    if mode == "occipital_mean":
        return selected.mean((1, 2))
    if mode in {"channel_concat", "channel_concat_pca768"}:
        return selected.flatten(1)
    raise ValueError(f"unknown readout mode: {mode}")


def fit_joint_readout_suite(
    tokens,
    train_rows,
    val_rows,
    y_train,
    *,
    alpha: float = 100.0,
    pca_k: int = 768,
    patch_indices: Sequence[int] = (1,),
):
    """Fit occipital_mean, channel_concat, and channel_concat_pca768 and return raw predictions + params."""
    t = torch.as_tensor(tokens, dtype=torch.float32)
    patch_indices = tuple(int(i) for i in patch_indices)
    models = {}
    predictions = {}

    for mode in ("occipital_mean", "channel_concat"):
        x_all = extract_readout_inputs(t, patch_indices=patch_indices, mode=mode)
        params = fit_ridge_parameters(x_all[train_rows], y_train, alpha=alpha)
        params["mode"] = mode
        params["patch_indices"] = list(patch_indices)
        params["pca_post_standardization_whitening"] = False
        models[mode] = params
        predictions[mode] = predict_with_parameters(x_all[val_rows], params)

    flat_all = extract_readout_inputs(t, patch_indices=patch_indices, mode="channel_concat")
    flat_train = flat_all[train_rows]
    flat_val = flat_all[val_rows]
    effective_k = min(pca_k, flat_train.shape[0], flat_train.shape[1])
    pca_mean, pca_basis = fit_pca_basis(flat_train, k=effective_k)
    z_train = (flat_train - pca_mean) @ pca_basis
    params = fit_ridge_parameters(z_train, y_train, alpha=alpha)
    params["mode"] = "channel_concat_pca768"
    params["patch_indices"] = list(patch_indices)
    params["pca_mean"] = pca_mean.to(torch.float64)
    params["pca_basis"] = pca_basis.to(torch.float64)
    params["pca_k"] = int(effective_k)
    # Ridge standardization divides each PC by its training std -> effective coordinate whitening.
    params["pca_post_standardization_whitening"] = True
    models["channel_concat_pca768"] = params
    predictions["channel_concat_pca768"] = predict_with_parameters(flat_val, params)

    return models, predictions


def save_readout_artifact(path: Path | str, *, models: Mapping[str, Mapping],
                          predictions: Mapping[str, torch.Tensor], contract: Mapping):
    """Persist raw predictions, fitted ridge/PCA/standardization parameters, and full contract."""
    path = Path(path)
    tensors = {}
    model_meta = {}
    for name, pred in predictions.items():
        arr = np.ascontiguousarray(torch.as_tensor(pred, dtype=torch.float32).detach().cpu().numpy())
        if arr.ndim != 2 or not np.isfinite(arr).all():
            raise ValueError(f"invalid raw prediction array for {name}")
        tensors[f"prediction_{name}"] = arr

    for name, params in models.items():
        for key in ("x_mean", "x_std", "ridge_weight", "y_mean", "pca_mean", "pca_basis"):
            if key in params:
                arr = np.ascontiguousarray(torch.as_tensor(params[key], dtype=torch.float64).detach().cpu().numpy())
                if not np.isfinite(arr).all():
                    raise ValueError(f"non-finite parameter {name}__{key}")
                tensors[f"{name}__{key}"] = arr
        model_meta[name] = {
            "mode": params["mode"],
            "patch_indices": list(params["patch_indices"]),
            "alpha": float(params["alpha"]),
            "effective_penalty": float(params["effective_penalty"]),
            "feature_width": int(params["feature_width"]),
            "has_pca": "pca_basis" in params,
            "pca_k": int(params["pca_k"]) if "pca_k" in params else None,
            "pca_post_standardization_whitening": bool(params.get("pca_post_standardization_whitening", False)),
            "dimension_dependent_penalty_formula": "alpha * feature_width / 768",
        }

    full_contract = {
        "schema": 2,
        **dict(contract),
        "models": model_meta,
        "predictions_normalized": False,
        "pca_interpretation": (
            "PCA-768 projection is followed by per-component training standardization inside "
            "ridge fitting (effectively whitening PCA coordinates), and ridge regularization "
            "scales linearly with feature width (alpha * width / 768). Control results do not "
            "isolate electrode structure from regularization and normalization differences."
        ),
    }
    with atomic_path(path) as tmp:
        save_file(tensors, tmp, metadata={"contract": canonical(full_contract)})
    return full_contract


def load_readout_artifact(path: Path | str):
    """Load persisted contract, raw predictions, and fitted parameters from safetensors."""
    path = Path(path)
    with safe_open(path, framework="numpy") as f:
        contract = json.loads(f.metadata()["contract"])
    arrays = load_file(path)
    predictions = {
        key.removeprefix("prediction_"): torch.from_numpy(value)
        for key, value in arrays.items() if key.startswith("prediction_")
    }
    models = {}
    for name, meta in contract.get("models", {}).items():
        params = dict(meta)
        for key in ("x_mean", "x_std", "ridge_weight", "y_mean", "pca_mean", "pca_basis"):
            tensor_key = f"{name}__{key}"
            if tensor_key in arrays:
                params[key] = torch.from_numpy(arrays[tensor_key])
        models[name] = params
    return contract, models, predictions


def predict_from_readout_artifact(path: Path | str, tokens, *, readout: str = "channel_concat_pca768"):
    """Standalone inference: map `(N, C, P, D)` or flattened `(N, C*P*D)` tokens to raw 1024-dim visual vectors."""
    contract, models, _ = load_readout_artifact(path)
    if readout not in models:
        raise KeyError(f"readout {readout!r} not in artifact; available: {sorted(models)}")
    params = models[readout]
    t = torch.as_tensor(tokens, dtype=torch.float32)
    n_channels = len(contract["channels"])
    n_patches = int(contract["temporal_patches"])
    token_dim = int(contract.get("token_dim", 768))
    if t.ndim == 2:
        expected_flat = n_channels * n_patches * token_dim
        if t.shape[1] != expected_flat:
            raise ValueError(f"expected flattened width {expected_flat}, got {t.shape[1]}")
        t = t.reshape(-1, n_channels, n_patches, token_dim)
    elif t.ndim == 4:
        if tuple(t.shape[1:]) != (n_channels, n_patches, token_dim):
            raise ValueError(f"expected token shape (*, {n_channels}, {n_patches}, {token_dim}), got {tuple(t.shape)}")
    else:
        raise ValueError(f"expected 2D or 4D tokens, got shape {tuple(t.shape)}")
    x = extract_readout_inputs(t, patch_indices=params["patch_indices"], mode=params["mode"])
    return predict_with_parameters(x, params)


def verify_readout_artifact(path: Path | str, val_tokens, expected_predictions: Mapping[str, torch.Tensor],
                            *, atol: float = 1e-5, rtol: float = 1e-5):
    """Confirm standalone inference reproduces benchmark raw predictions for every fitted readout."""
    contract, models, stored_predictions = load_readout_artifact(path)
    max_errors = {}
    for name in models:
        recomputed = predict_from_readout_artifact(path, val_tokens, readout=name)
        expected = torch.as_tensor(expected_predictions[name], dtype=torch.float32)
        torch.testing.assert_close(recomputed, expected, atol=atol, rtol=rtol)
        if name in stored_predictions:
            torch.testing.assert_close(recomputed, stored_predictions[name].float(), atol=atol, rtol=rtol)
        max_errors[name] = float((recomputed - expected).abs().max().item())
    return max_errors
