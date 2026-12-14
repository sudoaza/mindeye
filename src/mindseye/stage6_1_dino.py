"""Stage 6.1: Canonical DINOv2 representation recovery, calibration, binding & evaluation.

Enforces the mandatory canonical architecture:
    EEG -> UBM -> DINOv2 representation -> frozen image decoder -> image

Core guarantees:
1. `CanonicalDINOLoss`: combines normalized contrastive loss (`norm_kind="xy"` with
   properly parameterized temperature), angular alignment (`1 - cos`), and standardized
   representation regression (`MSE`) strictly in training-standardized DINO space.
2. `partition_development_images_disjoint`: carves strictly image-disjoint
   `(train_fit, dev_select, dev_calib)` splits from training images, never overlapping
   each other or `forbidden_eval_ids` (`val_holdout`, `val_multirep`, official test).
3. `DINOSpaceAffineCalibrator`: diagonal affine calibration strictly in DINO space,
   fitted on genuinely held-out development predictions with hard overlap rejection.
4. `BoundFeatureBank`: binds every visual feature bank (DINO, CLIP, etc.) to explicit
   ordered `image_ids`, per-image `source_hashes`, `extraction_fingerprint`, and
   `tensor_sha256`, rejecting permuted ordering or hash mismatches.
5. `CanonicalDINODecoder`: enforces that ALL EEG-derived inputs entering the frozen
   image decoder pass EXCLUSIVELY through predicted 1024-dim DINO representations,
   verifies frozen parameter SHA-256 hashes, and guards ground-truth oracle modes
   against accidental EEG-derived conditioning.
6. `compute_dino_distribution_diagnostics` & `evaluate_dino_retrieval_full`: full
   distribution (norms, cosines, per-dim stats, covariance spectrum & effective rank),
   exact-image retrieval, category-level retrieval, controls, and per-image arrays for
   paired image-level bootstrap CIs.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.numpy import load_file as load_safetensors_np, save_file as save_safetensors_np

from mindseye.cache import atomic_path, digest, sha256_file
from mindseye.stage4_eval import sattolo_derangement
from mindseye.stage5_eval import _ranks_from_scores, _score_matrix, average_predictions_by_stimulus
from mindseye.stage5_ubm import TargetStandardScaler


# ---------------------------------------------------------------------------
# 1. Canonical DINO Representation Training Objective
# ---------------------------------------------------------------------------

class CanonicalDINOLoss(nn.Module):
    """Controlled contrastive + angular + regression objective in standardized DINO space.

    L = lambda_c * L_contrastive(hat_z, z)
      + lambda_a * mean(1 - cos(hat_z, z))
      + lambda_r * mean((hat_z - z)^2)

    where `L_contrastive` normalizes BOTH predictions and targets (`norm_kind="xy"`) and
    uses a fixed or properly clamped learnable temperature, preventing the unconstrained
    magnitude inflation caused by `ClipLoss(norm_kind="y", temperature=False)`.
    """

    def __init__(
        self,
        *,
        lambda_contrastive: float = 1.0,
        lambda_angular: float = 1.0,
        lambda_regression: float = 1.0,
        init_temperature: float = 0.07,
        learnable_temperature: bool = True,
        max_logit_scale: float = 100.0,
        symmetric: bool = True,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        if init_temperature <= 0.0:
            raise ValueError(f"init_temperature must be > 0, got {init_temperature}")
        self.lambda_contrastive = float(lambda_contrastive)
        self.lambda_angular = float(lambda_angular)
        self.lambda_regression = float(lambda_regression)
        self.init_temperature = float(init_temperature)
        self.learnable_temperature = bool(learnable_temperature)
        self.max_log_scale = float(math.log(max_logit_scale))
        self.symmetric = bool(symmetric)
        self.eps = float(eps)

        init_log_scale = math.log(1.0 / self.init_temperature)
        self.log_logit_scale = nn.Parameter(
            torch.tensor(init_log_scale, dtype=torch.float32),
            requires_grad=self.learnable_temperature,
        )

    @property
    def logit_scale(self) -> torch.Tensor:
        return self.log_logit_scale.clamp(min=0.0, max=self.max_log_scale).exp()

    @property
    def effective_temperature(self) -> float:
        return float(1.0 / self.logit_scale.detach().item())

    def forward(
        self,
        estimate: torch.Tensor,
        target: torch.Tensor,
        *,
        return_components: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
        if estimate.shape != target.shape or estimate.ndim != 2:
            raise ValueError(
                f"Expected matching 2D (B, D) tensors, got {tuple(estimate.shape)} vs {tuple(target.shape)}"
            )
        with torch.autocast(estimate.device.type, enabled=False):
            est = estimate.float()
            tgt = target.float()

            est_u = F.normalize(est, dim=-1, eps=self.eps)
            tgt_u = F.normalize(tgt, dim=-1, eps=self.eps)

            # 1. Normalized contrastive loss (both sides unit-normalized; bounded temperature)
            scale = self.logit_scale.to(device=est.device, dtype=torch.float32)
            logits = scale * (est_u @ tgt_u.T)
            labels = torch.arange(len(est), device=est.device)
            loss_e2i = F.cross_entropy(logits, labels)
            if self.symmetric:
                loss_i2e = F.cross_entropy(logits.T, labels)
                l_contrastive = 0.5 * (loss_e2i + loss_i2e)
            else:
                l_contrastive = loss_e2i

            # 2. Angular alignment loss: 1 - cos(hat_z, z)
            cos_diag = (est_u * tgt_u).sum(dim=-1)
            l_angular = (1.0 - cos_diag).mean()

            # 3. Standardized representation MSE: (1/d) ||hat_z - z||_2^2
            l_regression = F.mse_loss(est, tgt)

            total = (
                self.lambda_contrastive * l_contrastive
                + self.lambda_angular * l_angular
                + self.lambda_regression * l_regression
            )

        if return_components:
            comps = {
                "total": float(total.detach().item()),
                "contrastive": float(l_contrastive.detach().item()),
                "angular": float(l_angular.detach().item()),
                "regression": float(l_regression.detach().item()),
                "mean_cos": float(cos_diag.detach().mean().item()),
                "temperature": self.effective_temperature,
            }
            return total, comps
        return total

    def to_config(self) -> dict[str, Any]:
        return {
            "loss_kind": "canonical_dino_loss",
            "lambda_contrastive": self.lambda_contrastive,
            "lambda_angular": self.lambda_angular,
            "lambda_regression": self.lambda_regression,
            "init_temperature": self.init_temperature,
            "learnable_temperature": self.learnable_temperature,
            "max_logit_scale": float(math.exp(self.max_log_scale)),
            "symmetric": self.symmetric,
        }


# ---------------------------------------------------------------------------
# 2. Leak-Free Image-Disjoint Internal Development Splitting
# ---------------------------------------------------------------------------

def partition_development_images_disjoint(
    train_image_ids: Sequence[str],
    *,
    select_fraction: float = 0.10,
    calib_fraction: float = 0.10,
    seed: int = 20260501,
    forbidden_eval_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Split training images into strictly image-disjoint `(train_fit, dev_select, dev_calib)`.

    All trial repetitions of any image land in the SAME partition. Asserts zero overlap
    among the three internal splits and against `forbidden_eval_ids`.
    """
    if not (0.0 < select_fraction < 0.5 and 0.0 < calib_fraction < 0.5):
        raise ValueError(
            f"select_fraction ({select_fraction}) and calib_fraction ({calib_fraction}) must lie in (0, 0.5)"
        )
    if select_fraction + calib_fraction >= 0.8:
        raise ValueError("select_fraction + calib_fraction must be < 0.8")

    forbidden = set(forbidden_eval_ids or ())
    unique_train = sorted(set(train_image_ids))
    overlap = sorted(set(unique_train) & forbidden)
    if overlap:
        raise ValueError(
            f"Training image pool overlaps forbidden_eval_ids by {len(overlap)} IDs (e.g. {overlap[:5]})"
        )
    if len(unique_train) < 10:
        raise ValueError(f"Need at least 10 unique training images, got {len(unique_train)}")

    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(len(unique_train))
    n_select = max(1, int(round(len(unique_train) * select_fraction)))
    n_calib = max(1, int(round(len(unique_train) * calib_fraction)))
    if n_select + n_calib >= len(unique_train):
        raise ValueError("Not enough unique training images for disjoint fit/select/calib splits")

    sel_set = {unique_train[i] for i in perm[:n_select].tolist()}
    cal_set = {unique_train[i] for i in perm[n_select : n_select + n_calib].tolist()}
    fit_set = {unique_train[i] for i in perm[n_select + n_calib :].tolist()}

    # Hard disjointness invariants
    assert not (fit_set & sel_set)
    assert not (fit_set & cal_set)
    assert not (sel_set & cal_set)
    assert not (fit_set & forbidden)
    assert not (sel_set & forbidden)
    assert not (cal_set & forbidden)

    fit_idx = [i for i, iid in enumerate(train_image_ids) if iid in fit_set]
    sel_idx = [i for i, iid in enumerate(train_image_ids) if iid in sel_set]
    cal_idx = [i for i, iid in enumerate(train_image_ids) if iid in cal_set]

    return {
        "train_fit_image_ids": sorted(fit_set),
        "dev_select_image_ids": sorted(sel_set),
        "dev_calib_image_ids": sorted(cal_set),
        "train_fit_trial_indices": fit_idx,
        "dev_select_trial_indices": sel_idx,
        "dev_calib_trial_indices": cal_idx,
        "seed": int(seed),
        "digests": {
            "train_fit": digest(sorted(fit_set)),
            "dev_select": digest(sorted(sel_set)),
            "dev_calib": digest(sorted(cal_set)),
        },
    }


# ---------------------------------------------------------------------------
# 3. Training-Only DINO-Space Diagonal Affine Calibration (Zero Eval Leakage)
# ---------------------------------------------------------------------------

class DINOSpaceAffineCalibrator:
    """Per-dimension diagonal affine calibrator strictly in native DINO space.

        y_cal = mu_true + ((y_pred - mu_pred) / max(sd_pred, sd_floor)) * sd_true

    Enforces strict evaluation-set isolation at fit time: passing ANY `calib_image_ids`
    overlapping `forbidden_eval_ids` raises `ValueError`.
    """

    def __init__(
        self,
        *,
        mu_pred: np.ndarray,
        sd_pred: np.ndarray,
        mu_true: np.ndarray,
        sd_true: np.ndarray,
        sd_floor: float,
        calibration_image_ids: Sequence[str],
        regime: str,
        provenance: str,
    ) -> None:
        self.mu_pred = np.asarray(mu_pred, dtype=np.float32)
        self.sd_pred = np.asarray(sd_pred, dtype=np.float32)
        self.mu_true = np.asarray(mu_true, dtype=np.float32)
        self.sd_true = np.asarray(sd_true, dtype=np.float32)
        self.sd_floor = float(sd_floor)
        self.calibration_image_ids = sorted(set(calibration_image_ids))
        self.regime = str(regime)
        self.provenance = str(provenance)
        dim = self.mu_pred.shape[0]
        if any(arr.shape != (dim,) for arr in (self.sd_pred, self.mu_true, self.sd_true)):
            raise ValueError("All calibrator stat vectors must have matching 1D shape (D,)")

    @classmethod
    def fit(
        cls,
        pred_native: np.ndarray,
        calib_image_ids: Sequence[str],
        true_train_native: np.ndarray,
        *,
        forbidden_eval_ids: Sequence[str],
        forbidden_calib_ids: Sequence[str] | None = None,
        regime: str = "single_trial",
        provenance: str = "held_out_dev_calib",
        floor_rel: float = 0.05,
        true_train_image_ids: Sequence[str] | None = None,
    ) -> "DINOSpaceAffineCalibrator":
        pred = np.asarray(pred_native, dtype=np.float32)
        true_tr = np.asarray(true_train_native, dtype=np.float32)
        if pred.ndim != 2 or true_tr.ndim != 2 or pred.shape[1] != true_tr.shape[1]:
            raise ValueError(f"Invalid shapes pred={pred.shape}, true_train={true_tr.shape}")
        if len(pred) != len(calib_image_ids):
            raise ValueError(f"len(pred)={len(pred)} != len(calib_image_ids)={len(calib_image_ids)}")
        if len(pred) < 2 or len(true_tr) < 2:
            raise ValueError("Need >= 2 samples to fit diagonal affine calibration")

        forbidden = set(forbidden_eval_ids)
        calib_overlap = sorted(set(calib_image_ids) & forbidden)
        if calib_overlap:
            raise ValueError(
                f"Calibration leakage violation: {len(calib_overlap)} calibration IDs overlap "
                f"forbidden evaluation IDs (e.g. {calib_overlap[:5]})"
            )
        if forbidden_calib_ids is not None:
            forb_cal_overlap = sorted(set(calib_image_ids) & set(forbidden_calib_ids))
            if forb_cal_overlap:
                raise ValueError(
                    f"Calibration split violation: {len(forb_cal_overlap)} calibration IDs overlap "
                    f"forbidden train/selection IDs (e.g. {forb_cal_overlap[:5]})"
                )
        if true_train_image_ids is not None:
            tr_overlap = sorted(set(true_train_image_ids) & forbidden)
            if tr_overlap:
                raise ValueError(
                    f"Calibration target-stat leakage: {len(tr_overlap)} true_train IDs overlap "
                    f"forbidden evaluation IDs (e.g. {tr_overlap[:5]})"
                )

        mu_pred = pred.mean(axis=0).astype(np.float32)
        sd_pred = pred.std(axis=0, ddof=1).astype(np.float32)
        mu_true = true_tr.mean(axis=0).astype(np.float32)
        sd_true = true_tr.std(axis=0, ddof=1).astype(np.float32)
        med_sd = float(np.median(sd_pred))
        sd_floor = max(float(floor_rel) * med_sd, 1e-6)

        return cls(
            mu_pred=mu_pred,
            sd_pred=sd_pred,
            mu_true=mu_true,
            sd_true=sd_true,
            sd_floor=sd_floor,
            calibration_image_ids=calib_image_ids,
            regime=regime,
            provenance=provenance,
        )

    def assert_disjoint_from(self, eval_image_ids: Sequence[str]) -> None:
        overlap = sorted(set(self.calibration_image_ids) & set(eval_image_ids))
        if overlap:
            raise ValueError(
                f"Calibrator cannot be evaluated on its own calibration IDs ({len(overlap)} overlap)"
            )

    def transform_numpy(self, pred_native: np.ndarray) -> np.ndarray:
        x = np.asarray(pred_native, dtype=np.float32)
        squeeze = x.ndim == 1
        if squeeze:
            x = x[None, :]
        if x.shape[-1] != self.mu_pred.shape[0]:
            raise ValueError(f"Expected dim {self.mu_pred.shape[0]}, got {x.shape[-1]}")
        denom = np.maximum(self.sd_pred, self.sd_floor)
        out = self.mu_true[None, :] + ((x - self.mu_pred[None, :]) / denom[None, :]) * self.sd_true[None, :]
        return (out[0] if squeeze else out).astype(np.float32)

    def transform_tensor(self, pred_native: torch.Tensor) -> torch.Tensor:
        squeeze = pred_native.ndim == 1
        x = pred_native.float().unsqueeze(0) if squeeze else pred_native.float()
        dev = x.device
        mu_p = torch.from_numpy(self.mu_pred).to(dev)
        sd_p = torch.from_numpy(np.maximum(self.sd_pred, self.sd_floor)).to(dev)
        mu_t = torch.from_numpy(self.mu_true).to(dev)
        sd_t = torch.from_numpy(self.sd_true).to(dev)
        out = mu_t + ((x - mu_p) / sd_p) * sd_t
        return out[0] if squeeze else out

    def save(self, out_dir: Path, name: str = "dino_affine_calibrator") -> Path:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        st_path = out_dir / f"{name}.safetensors"
        cfg_path = out_dir / f"{name}.json"
        with atomic_path(st_path) as tmp:
            save_safetensors_np(
                {
                    "mu_pred": np.ascontiguousarray(self.mu_pred, dtype=np.float32),
                    "sd_pred": np.ascontiguousarray(self.sd_pred, dtype=np.float32),
                    "mu_true": np.ascontiguousarray(self.mu_true, dtype=np.float32),
                    "sd_true": np.ascontiguousarray(self.sd_true, dtype=np.float32),
                },
                str(tmp),
            )
        tsha = sha256_file(st_path)
        meta = {
            "schema": 1,
            "regime": self.regime,
            "provenance": self.provenance,
            "dim": int(self.mu_pred.shape[0]),
            "sd_floor": float(self.sd_floor),
            "n_calibration_images": len(self.calibration_image_ids),
            "calibration_image_ids_digest": digest(self.calibration_image_ids),
            "calibration_image_ids": self.calibration_image_ids,
            "tensor_file": st_path.name,
            "tensor_sha256": tsha,
        }
        with atomic_path(cfg_path) as tmp:
            tmp.write_text(json.dumps(meta, indent=2) + "\n")
        return cfg_path

    @classmethod
    def load(cls, cfg_path: Path) -> "DINOSpaceAffineCalibrator":
        cfg_path = Path(cfg_path)
        meta = json.loads(cfg_path.read_text())
        st_path = cfg_path.parent / meta["tensor_file"]
        if sha256_file(st_path) != meta["tensor_sha256"]:
            raise ValueError(f"Calibrator SHA-256 mismatch for {st_path}")
        raw = load_safetensors_np(str(st_path))
        return cls(
            mu_pred=raw["mu_pred"],
            sd_pred=raw["sd_pred"],
            mu_true=raw["mu_true"],
            sd_true=raw["sd_true"],
            sd_floor=float(meta["sd_floor"]),
            calibration_image_ids=meta["calibration_image_ids"],
            regime=meta["regime"],
            provenance=meta["provenance"],
        )


# ---------------------------------------------------------------------------
# 4. Explicitly Image-ID-Bound Feature Bank Contract
# ---------------------------------------------------------------------------

class BoundFeatureBank:
    """Feature bank strictly bound to explicit ordered image IDs, source hashes, and fingerprint.

    Eliminates implicit array-index assumptions: rejects permuted ordering, missing IDs,
    source-image hash mismatches, extraction-fingerprint mismatches, or tensor tampering.
    """

    def __init__(
        self,
        *,
        image_ids: Sequence[str],
        features: np.ndarray,
        source_hashes: Mapping[str, str],
        extraction_fingerprint: Mapping[str, Any],
        tensor_sha256: str | None = None,
    ) -> None:
        ids = [str(x) for x in image_ids]
        feats = np.asarray(features, dtype=np.float32)
        if feats.ndim != 2 or len(feats) != len(ids):
            raise ValueError(f"Feature bank shape {feats.shape} does not match len(image_ids)={len(ids)}")
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate image_ids detected in BoundFeatureBank")
        missing_hashes = [iid for iid in ids if iid not in source_hashes or not source_hashes[iid]]
        if missing_hashes:
            raise ValueError(
                f"BoundFeatureBank missing source_hashes for {len(missing_hashes)} IDs (e.g. {missing_hashes[:5]})"
            )
        if not extraction_fingerprint:
            raise ValueError("BoundFeatureBank requires non-empty extraction_fingerprint")

        self.image_ids = ids
        self.features = np.ascontiguousarray(feats, dtype=np.float32)
        self.source_hashes = {iid: str(source_hashes[iid]) for iid in ids}
        self.extraction_fingerprint = dict(extraction_fingerprint)
        self.tensor_sha256 = tensor_sha256
        self._id_to_idx = {iid: i for i, iid in enumerate(ids)}

    def save(self, out_dir: Path, name: str) -> Path:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        st_path = out_dir / f"{name}.safetensors"
        mf_path = out_dir / f"{name}_manifest.json"
        with atomic_path(st_path) as tmp:
            save_safetensors_np({"features": self.features}, str(tmp))
        tsha = sha256_file(st_path)
        self.tensor_sha256 = tsha
        manifest = {
            "schema": 1,
            "kind": "bound_feature_bank",
            "n_images": len(self.image_ids),
            "dim": int(self.features.shape[1]),
            "image_ids": self.image_ids,
            "image_ids_order_sha256": digest(self.image_ids),
            "source_hashes": self.source_hashes,
            "source_hashes_sha256": digest(self.source_hashes),
            "extraction_fingerprint": self.extraction_fingerprint,
            "extraction_fingerprint_sha256": digest(self.extraction_fingerprint),
            "tensor_file": st_path.name,
            "tensor_sha256": tsha,
        }
        with atomic_path(mf_path) as tmp:
            tmp.write_text(json.dumps(manifest, indent=2) + "\n")
        return mf_path

    @classmethod
    def load(
        cls,
        manifest_path: Path,
        *,
        expected_image_ids: Sequence[str] | None = None,
        expected_source_hashes: Mapping[str, str] | None = None,
        expected_fingerprint: Mapping[str, Any] | None = None,
    ) -> "BoundFeatureBank":
        mf_path = Path(manifest_path)
        manifest = json.loads(mf_path.read_text())
        if manifest.get("kind") != "bound_feature_bank":
            raise ValueError(f"Not a bound_feature_bank manifest: {mf_path}")
        st_path = mf_path.parent / manifest["tensor_file"]
        expected_sha = manifest.get("tensor_sha256")
        if not expected_sha or sha256_file(st_path) != expected_sha:
            raise ValueError(f"BoundFeatureBank tensor SHA-256 mismatch for {st_path}")

        ids = [str(x) for x in manifest["image_ids"]]
        if manifest.get("image_ids_order_sha256") != digest(ids):
            raise ValueError("BoundFeatureBank image_ids order digest mismatch (possible permutation/tampering)")

        if expected_image_ids is not None:
            exp_ids = [str(x) for x in expected_image_ids]
            if ids != exp_ids:
                raise ValueError(
                    "BoundFeatureBank image_ids ordering mismatch: bank order does not match expected_image_ids"
                )

        src_hashes = dict(manifest["source_hashes"])
        if expected_source_hashes is not None:
            for iid, exp_h in expected_source_hashes.items():
                if iid in src_hashes and src_hashes[iid] != str(exp_h):
                    raise ValueError(f"BoundFeatureBank source hash mismatch for {iid}")

        fp = dict(manifest["extraction_fingerprint"])
        if expected_fingerprint is not None:
            for k, v in expected_fingerprint.items():
                if fp.get(k) != v:
                    raise ValueError(
                        f"BoundFeatureBank fingerprint mismatch for {k!r}: got {fp.get(k)!r}, expected {v!r}"
                    )

        raw = load_safetensors_np(str(st_path))
        return cls(
            image_ids=ids,
            features=raw["features"],
            source_hashes=src_hashes,
            extraction_fingerprint=fp,
            tensor_sha256=expected_sha,
        )

    def select_ordered(
        self,
        requested_ids: Sequence[str],
        *,
        expected_source_hashes: Mapping[str, str] | None = None,
    ) -> np.ndarray:
        idx = []
        for iid in requested_ids:
            if iid not in self._id_to_idx:
                raise ValueError(f"Requested image_id {iid!r} missing from BoundFeatureBank")
            if expected_source_hashes is not None and iid in expected_source_hashes:
                if self.source_hashes[iid] != str(expected_source_hashes[iid]):
                    raise ValueError(f"Source hash mismatch for requested image_id {iid!r}")
            idx.append(self._id_to_idx[iid])
        return self.features[np.asarray(idx, dtype=np.int64)].copy()


# ---------------------------------------------------------------------------
# 5. Canonical DINO-Only Frozen Image Decoder Contract
# ---------------------------------------------------------------------------

class CanonicalDINODecoder:
    """Enforces the canonical bottleneck: EEG -> UBM -> DINOv2 -> frozen decoder -> image.

    - Accepts ONLY 1024-dim DINOv2-L16 representations (`dino_native`).
    - Explicitly rejects UBM tokens, raw EEG tensors, or direct CLIP embeddings.
    - Freezes all adapter parameters (`requires_grad=False`, `.eval()`) and exposes
      `parameter_sha256()` to verify invariance during EEG training.
    - Guards ground-truth oracle calls against accidental EEG-derived conditioning.
    """

    DINO_DIM = 1024
    FORBIDDEN_KWARGS = frozenset({"ubm_tokens", "tokens", "eeg_x", "eeg", "clip_embed", "direct_clip"})
    VALID_ORACLE_SOURCE_TAGS = frozenset({"ground_truth_dino", "true_dino_l16"})

    def __init__(
        self,
        adapter: Any,
        generator: Any | None = None,
        *,
        calibrator: DINOSpaceAffineCalibrator | None = None,
    ) -> None:
        self.adapter = adapter
        self.generator = generator
        self.calibrator = calibrator
        self._freeze_all()

    def _freeze_all(self) -> None:
        if hasattr(self.adapter, "model") and isinstance(self.adapter.model, nn.Module):
            self.adapter.model.eval()
            for p in self.adapter.model.parameters():
                p.requires_grad_(False)
        if self.generator is not None and getattr(self.generator, "pipe", None) is not None:
            for attr in ("unet", "vae", "text_encoder", "text_encoder_2"):
                mod = getattr(self.generator.pipe, attr, None)
                if isinstance(mod, nn.Module):
                    mod.eval()
                    for p in mod.parameters():
                        p.requires_grad_(False)

    def assert_frozen(self) -> None:
        if hasattr(self.adapter, "model") and isinstance(self.adapter.model, nn.Module):
            trainable = [n for n, p in self.adapter.model.named_parameters() if p.requires_grad]
            if trainable:
                raise RuntimeError(f"CanonicalDINODecoder adapter has trainable parameters: {trainable[:5]}")

    def parameter_sha256(self) -> str:
        """Deterministic SHA-256 over all frozen adapter weights and training-only calibration stats."""
        self.assert_frozen()
        h = hashlib.sha256()
        if hasattr(self.adapter, "model") and isinstance(self.adapter.model, nn.Module):
            for name, tensor in sorted(self.adapter.model.state_dict().items()):
                h.update(name.encode("utf-8"))
                h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        for stat_name in ("mu", "sd", "tr_mean"):
            val = getattr(self.adapter, stat_name, None)
            if isinstance(val, torch.Tensor):
                h.update(stat_name.encode("utf-8"))
                h.update(val.detach().cpu().float().contiguous().numpy().tobytes())
        for scalar_name in ("tr_centered_norm", "target_clip_norm"):
            val = getattr(self.adapter, scalar_name, None)
            if val is not None:
                h.update(f"{scalar_name}={float(val):.12g}".encode("utf-8"))
        return h.hexdigest()

    def _validate_dino_input(self, dino_native: torch.Tensor | np.ndarray, extra_kwargs: dict[str, Any]) -> torch.Tensor:
        forbidden = set(extra_kwargs) & self.FORBIDDEN_KWARGS
        if forbidden:
            raise TypeError(
                f"CanonicalDINODecoder forbids direct non-DINO inputs: {sorted(forbidden)}. "
                "All EEG-derived information must pass strictly through predicted DINOv2 representations."
            )
        if extra_kwargs:
            raise TypeError(f"Unexpected keyword arguments for CanonicalDINODecoder: {sorted(extra_kwargs)}")
        x = torch.as_tensor(dino_native, dtype=torch.float32)
        if x.ndim not in (1, 2) or x.shape[-1] != self.DINO_DIM:
            raise ValueError(
                f"CanonicalDINODecoder requires DINOv2 tensor of shape (D,) or (B, {self.DINO_DIM}), "
                f"got {tuple(x.shape)} (UBM token grids (B, S, 768) are forbidden)."
            )
        return x

    @torch.no_grad()
    def dino_to_ip_embed(
        self,
        dino_native: torch.Tensor | np.ndarray,
        *,
        match_norm: bool = True,
        apply_calibrator: bool = True,
        **extra_kwargs: Any,
    ) -> torch.Tensor:
        """Map predicted/true 1024-dim native DINOv2 -> frozen IP-Adapter CLIP conditioning."""
        self.assert_frozen()
        x = self._validate_dino_input(dino_native, extra_kwargs)
        squeeze = x.ndim == 1
        if squeeze:
            x = x.unsqueeze(0)
        if apply_calibrator and self.calibrator is not None:
            x = self.calibrator.transform_tensor(x)
        ip_embed = self.adapter.predict_ip_adapter_embed(x, match_norm=match_norm)
        return ip_embed[0] if squeeze else ip_embed

    @torch.no_grad()
    def decode_from_dino(
        self,
        dino_native: torch.Tensor | np.ndarray,
        *,
        seed: int = 20260501,
        match_norm: bool = True,
        apply_calibrator: bool = True,
        num_inference_steps: int = 4,
        ip_adapter_scale: float = 1.0,
        height: int = 512,
        width: int = 512,
        **extra_kwargs: Any,
    ) -> list[Image.Image]:
        """Canonically decode images strictly from 1024-dim DINOv2 representations."""
        if self.generator is None:
            raise RuntimeError("Generator is required for decode_from_dino")
        ip_embeds = self.dino_to_ip_embed(
            dino_native,
            match_norm=match_norm,
            apply_calibrator=apply_calibrator,
            **extra_kwargs,
        )
        if ip_embeds.ndim == 1:
            ip_embeds = ip_embeds.unsqueeze(0)
        return [
            self.generator.generate(
                ip_embeds[i],
                seed=int(seed),
                num_inference_steps=int(num_inference_steps),
                ip_adapter_scale=float(ip_adapter_scale),
                height=int(height),
                width=int(width),
            )
            for i in range(len(ip_embeds))
        ]

    @torch.no_grad()
    def decode_ground_truth_oracle(
        self,
        true_dino_native: torch.Tensor | np.ndarray,
        *,
        source_tag: str,
        seed: int = 20260501,
        num_inference_steps: int = 4,
        ip_adapter_scale: float = 1.0,
        height: int = 512,
        width: int = 512,
        **extra_kwargs: Any,
    ) -> list[Image.Image]:
        """Ground-truth DINO oracle mode; strictly rejects EEG-derived conditioning."""
        if str(source_tag) not in self.VALID_ORACLE_SOURCE_TAGS:
            raise ValueError(
                f"Ground-truth oracle mode cannot receive source_tag={source_tag!r}; "
                f"expected one of {sorted(self.VALID_ORACLE_SOURCE_TAGS)} (never EEG/predicted/hybrid)."
            )
        return self.decode_from_dino(
            true_dino_native,
            seed=seed,
            match_norm=False,
            apply_calibrator=False,
            num_inference_steps=num_inference_steps,
            ip_adapter_scale=ip_adapter_scale,
            height=height,
            width=width,
            **extra_kwargs,
        )


# ---------------------------------------------------------------------------
# 6. DINO Distribution Diagnostics (Norms, Cosines, Per-Dim, Spectrum, Rank)
# ---------------------------------------------------------------------------

def _covariance_spectrum_stats(x: np.ndarray) -> dict[str, float]:
    """Compute covariance eigenvalue spectrum summary & effective rank for `(N, D)` matrix."""
    arr = np.asarray(x, dtype=np.float64)
    xc = arr - arr.mean(axis=0, keepdims=True)
    # Use SVD on centered matrix: eigenvalues of cov = s^2 / max(N-1, 1)
    s = np.linalg.svd(xc, full_matrices=False, compute_uv=False)
    eig = (s ** 2) / max(len(arr) - 1, 1)
    total_var = float(eig.sum())
    if total_var <= 1e-15:
        return {
            "total_variance": 0.0,
            "entropy_effective_rank": 0.0,
            "participation_ratio": 0.0,
            "top1_var_frac": 0.0,
            "top10_var_frac": 0.0,
            "top50_var_frac": 0.0,
            "top100_var_frac": 0.0,
            "lambda_max": 0.0,
        }
    p = eig / total_var
    p_pos = p[p > 1e-15]
    ent_rank = float(np.exp(-np.sum(p_pos * np.log(p_pos))))
    part_ratio = float((total_var ** 2) / max(float(np.sum(eig ** 2)), 1e-15))
    return {
        "total_variance": total_var,
        "entropy_effective_rank": ent_rank,
        "participation_ratio": part_ratio,
        "top1_var_frac": float(p[:1].sum()),
        "top10_var_frac": float(p[:10].sum()),
        "top50_var_frac": float(p[:50].sum()),
        "top100_var_frac": float(p[:100].sum()),
        "lambda_max": float(eig[0]),
    }


def _safe_row_cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    denom = np.maximum(na * nb, 1e-12)
    return ((a * b).sum(axis=1) / denom).astype(np.float64)


def compute_dino_distribution_diagnostics(
    pred_native: np.ndarray,
    true_native: np.ndarray,
    scaler: TargetStandardScaler,
) -> dict[str, Any]:
    """Comprehensive DINO representation distribution audit comparing predicted vs true DINO."""
    p_nat = np.asarray(pred_native, dtype=np.float32)
    t_nat = np.asarray(true_native, dtype=np.float32)
    if p_nat.shape != t_nat.shape or p_nat.ndim != 2:
        raise ValueError(f"Shape mismatch pred={p_nat.shape} vs true={t_nat.shape}")

    tr_mean = scaler.mean.detach().cpu().numpy().astype(np.float32)[None, :]
    tr_scale = scaler.scale.detach().cpu().numpy().astype(np.float32)[None, :]

    p_cen = p_nat - tr_mean
    t_cen = t_nat - tr_mean
    p_std = p_cen / tr_scale
    t_std = t_cen / tr_scale

    # Norms
    p_nat_n = np.linalg.norm(p_nat, axis=1)
    t_nat_n = np.linalg.norm(t_nat, axis=1)
    p_cen_n = np.linalg.norm(p_cen, axis=1)
    t_cen_n = np.linalg.norm(t_cen, axis=1)
    p_std_n = np.linalg.norm(p_std, axis=1)
    t_std_n = np.linalg.norm(t_std, axis=1)

    # Cosines
    cos_nat = _safe_row_cos(p_nat, t_nat)
    cos_cen = _safe_row_cos(p_cen, t_cen)
    cos_std = _safe_row_cos(p_std, t_std)

    # Per-dimension mean & variance/std diagnostics (native & standardized)
    p_dim_mean = p_nat.mean(axis=0)
    t_dim_mean = t_nat.mean(axis=0)
    p_dim_std = p_nat.std(axis=0)
    t_dim_std = np.maximum(t_nat.std(axis=0), 1e-8)
    std_ratio = p_dim_std / t_dim_std

    p_std_dim_mean = p_std.mean(axis=0)
    t_std_dim_mean = t_std.mean(axis=0)
    p_std_dim_var = p_std.var(axis=0)
    t_std_dim_var = np.maximum(t_std.var(axis=0), 1e-8)
    std_var_ratio = p_std_dim_var / t_std_dim_var

    # Per-dim Pearson correlation between predicted and true across samples
    p_zc = p_nat - p_dim_mean[None, :]
    t_zc = t_nat - t_dim_mean[None, :]
    dim_denom = np.maximum(np.sqrt((p_zc ** 2).sum(0) * (t_zc ** 2).sum(0)), 1e-12)
    per_dim_r = (p_zc * t_zc).sum(0) / dim_denom

    # Standardized MSE and R^2
    mse_std = float(np.mean((p_std - t_std) ** 2))
    var_t_std = float(np.mean((t_std - t_std.mean(axis=0, keepdims=True)) ** 2))
    r2_std = 1.0 - mse_std / max(var_t_std, 1e-8)

    return {
        "n_samples": int(len(p_nat)),
        "dim": int(p_nat.shape[1]),
        "norms": {
            "native_pred_mean": float(p_nat_n.mean()),
            "native_pred_std": float(p_nat_n.std()),
            "native_true_mean": float(t_nat_n.mean()),
            "native_ratio": float(p_nat_n.mean() / max(float(t_nat_n.mean()), 1e-8)),
            "centered_pred_mean": float(p_cen_n.mean()),
            "centered_pred_std": float(p_cen_n.std()),
            "centered_true_mean": float(t_cen_n.mean()),
            "centered_ratio": float(p_cen_n.mean() / max(float(t_cen_n.mean()), 1e-8)),
            "standardized_pred_mean": float(p_std_n.mean()),
            "standardized_pred_std": float(p_std_n.std()),
            "standardized_true_mean": float(t_std_n.mean()),
            "standardized_ratio": float(p_std_n.mean() / max(float(t_std_n.mean()), 1e-8)),
        },
        "cosines": {
            "native_mean": float(cos_nat.mean()),
            "native_std": float(cos_nat.std()),
            "native_median": float(np.median(cos_nat)),
            "centered_mean": float(cos_cen.mean()),
            "centered_std": float(cos_cen.std()),
            "centered_median": float(np.median(cos_cen)),
            "standardized_mean": float(cos_std.mean()),
            "standardized_std": float(cos_std.std()),
            "standardized_median": float(np.median(cos_std)),
        },
        "regression_standardized": {
            "mse": mse_std,
            "r2": float(r2_std),
            "per_dim_pearson_r_mean": float(per_dim_r.mean()),
            "per_dim_pearson_r_median": float(np.median(per_dim_r)),
            "per_dim_pearson_r_p90": float(np.quantile(per_dim_r, 0.90)),
        },
        "per_dimension": {
            "native_mean_rmse": float(np.sqrt(np.mean((p_dim_mean - t_dim_mean) ** 2))),
            "native_mean_max_abs": float(np.max(np.abs(p_dim_mean - t_dim_mean))),
            "native_mean_corr": float(np.corrcoef(p_dim_mean, t_dim_mean)[0, 1]) if np.std(p_dim_mean) > 1e-8 else 0.0,
            "native_std_ratio_mean": float(std_ratio.mean()),
            "native_std_ratio_median": float(np.median(std_ratio)),
            "native_std_ratio_p10": float(np.quantile(std_ratio, 0.10)),
            "native_std_ratio_p90": float(np.quantile(std_ratio, 0.90)),
            "frac_dims_std_below_0_5": float((std_ratio < 0.5).mean()),
            "frac_dims_std_above_1_5": float((std_ratio > 1.5).mean()),
            "standardized_mean_rmse": float(np.sqrt(np.mean((p_std_dim_mean - t_std_dim_mean) ** 2))),
            "standardized_var_mean": float(p_std_dim_var.mean()),
            "standardized_var_ratio_median": float(np.median(std_var_ratio)),
        },
        "covariance_spectrum": {
            "centered_native_pred": _covariance_spectrum_stats(p_cen),
            "centered_native_true": _covariance_spectrum_stats(t_cen),
            "standardized_pred": _covariance_spectrum_stats(p_std),
            "standardized_true": _covariance_spectrum_stats(t_std),
        },
    }


# ---------------------------------------------------------------------------
# 7. Exact-Image & Category-Level Full-Gallery Retrieval + Controls
# ---------------------------------------------------------------------------

def parse_things_category(stimulus_path: str | Path) -> str:
    """Extract canonical THINGS concept/category label from stimulus path.

    Handles paths like `.../training_images/00001_aardvark/stim-train00001_image.jpg`
    or `.../training_images/aardvark/stim-train00001_image.jpg`.
    """
    p = Path(stimulus_path)
    parent = p.parent.name.strip()
    if not parent or parent in {".", "training_images", "test_images", "stimuli"}:
        raise ValueError(f"Cannot parse THINGS category from path: {stimulus_path}")
    return parent


def _exact_and_category_metrics(
    preds: np.ndarray,
    pred_image_ids: Sequence[str],
    gallery_targets: np.ndarray,
    gallery_image_ids: Sequence[str],
    image_to_category: Mapping[str, str],
    *,
    norm_kind: str = "xy",
    return_per_query: bool = False,
) -> dict[str, Any]:
    """Compute exact-image AND category-level retrieval on a full candidate gallery."""
    pos = {sid: i for i, sid in enumerate(gallery_image_ids)}
    true_idx = np.asarray([pos[sid] for sid in pred_image_ids], dtype=np.int64)
    n_q = len(preds)
    n_cand = len(gallery_image_ids)
    if n_cand < 2:
        raise ValueError(f"Gallery requires >= 2 candidates, got {n_cand}")

    scores = _score_matrix(preds, gallery_targets, norm_kind=norm_kind)
    ranks = _ranks_from_scores(scores, true_idx)  # 0-based
    inv_norm_ranks = 1.0 - ranks / float(n_cand - 1)

    cos = _score_matrix(preds, gallery_targets, norm_kind="xy")
    rows = np.arange(n_q)
    matched_cos = cos[rows, true_idx]
    mismatched_cos = (cos.sum(axis=1) - matched_cos) / float(n_cand - 1)

    exact = {
        "norm_kind": norm_kind,
        "n_queries": int(n_q),
        "n_candidates": int(n_cand),
        "pairwise_identification": float(inv_norm_ranks.mean()),
        "inv_norm_rank_median": float(np.median(inv_norm_ranks)),
        "top1": float((ranks < 1).mean()),
        "top5": float((ranks < 5).mean()),
        "top10": float((ranks < 10).mean()),
        "mrr": float((1.0 / (ranks + 1.0)).mean()),
        "median_rank": float(np.median(ranks + 1.0)),
        "mean_matched_cosine": float(matched_cos.mean()),
        "mean_mismatched_cosine": float(mismatched_cos.mean()),
        "matched_minus_mismatched": float((matched_cos - mismatched_cos).mean()),
    }

    # Category-level retrieval
    gal_cats = np.asarray([image_to_category[sid] for sid in gallery_image_ids])
    q_cats = np.asarray([image_to_category[sid] for sid in pred_image_ids])

    # Top-k candidate indices per query (largest cosine/score first)
    k_max = min(10, n_cand)
    top_k_idx = np.argpartition(-scores, kth=k_max - 1, axis=1)[:, :k_max]
    # Sort the top-k per row deterministically
    top_k_scores = np.take_along_axis(scores, top_k_idx, axis=1)
    top_k_order = np.argsort(-top_k_scores, axis=1)
    top_k_sorted = np.take_along_axis(top_k_idx, top_k_order, axis=1)
    top_k_cats = gal_cats[top_k_sorted]  # (n_q, k_max)
    cat_hits = top_k_cats == q_cats[:, None]

    cat_top1 = float(cat_hits[:, 0].mean())
    cat_top5 = float(cat_hits[:, : min(5, k_max)].any(axis=1).mean())
    cat_top10 = float(cat_hits[:, : min(10, k_max)].any(axis=1).mean())

    # Sibling-only category retrieval (excluding the exact stimulus image itself!)
    same_cat_mask = q_cats[:, None] == gal_cats[None, :]  # (n_q, n_cand)
    exact_mask = np.zeros_like(same_cat_mask, dtype=bool)
    exact_mask[rows, true_idx] = True
    sibling_mask = same_cat_mask & (~exact_mask)
    diff_cat_mask = ~same_cat_mask

    has_sibling = sibling_mask.any(axis=1)
    if has_sibling.any():
        sib_cos_vals = []
        diff_cos_vals = []
        sib_top1_hits = []
        sib_top5_hits = []
        for qi in np.where(has_sibling)[0]:
            sib_cos_vals.append(float(cos[qi, sibling_mask[qi]].mean()))
            if diff_cat_mask[qi].any():
                diff_cos_vals.append(float(cos[qi, diff_cat_mask[qi]].mean()))
            # Mask out exact image from ranking
            s_row = scores[qi].copy()
            s_row[true_idx[qi]] = -np.inf
            top5_other = np.argpartition(-s_row, kth=min(5, n_cand - 1) - 1)[: min(5, n_cand - 1)]
            top5_other = top5_other[np.argsort(-s_row[top5_other])]
            sib_top1_hits.append(float(gal_cats[top5_other[0]] == q_cats[qi]))
            sib_top5_hits.append(float(any(gal_cats[j] == q_cats[qi] for j in top5_other)))
        sib_cos_mean = float(np.mean(sib_cos_vals))
        diff_cos_mean = float(np.mean(diff_cos_vals)) if diff_cos_vals else 0.0
        sib_top1 = float(np.mean(sib_top1_hits))
        sib_top5 = float(np.mean(sib_top5_hits))
    else:
        sib_cos_mean = float("nan")
        diff_cos_mean = float("nan")
        sib_top1 = float("nan")
        sib_top5 = float("nan")

    # Category-centroid retrieval across all unique categories in the gallery
    unique_cats = sorted(set(gal_cats.tolist()))
    cat_to_idx = {c: i for i, c in enumerate(unique_cats)}
    centroids = []
    for c in unique_cats:
        c_rows = np.where(gal_cats == c)[0]
        cent = gallery_targets[c_rows].mean(axis=0)
        centroids.append(cent)
    centroid_mat = np.stack(centroids, axis=0).astype(np.float32)  # (n_cats, D)
    true_cat_idx = np.asarray([cat_to_idx[c] for c in q_cats], dtype=np.int64)
    cat_scores = _score_matrix(preds, centroid_mat, norm_kind="xy")
    cat_ranks = _ranks_from_scores(cat_scores, true_cat_idx)
    n_cats = len(unique_cats)
    cat_inv_norm = 1.0 - cat_ranks / float(max(n_cats - 1, 1))
    cat_matched = cat_scores[rows, true_cat_idx]
    cat_mismatched = (cat_scores.sum(axis=1) - cat_matched) / float(max(n_cats - 1, 1))

    category_summary = {
        "n_unique_categories_in_gallery": int(n_cats),
        "n_queries_with_same_category_sibling": int(has_sibling.sum()),
        "image_gallery_cat_top1": cat_top1,
        "image_gallery_cat_top5": cat_top5,
        "image_gallery_cat_top10": cat_top10,
        "sibling_only_cat_top1": sib_top1 if np.isfinite(sib_top1) else None,
        "sibling_only_cat_top5": sib_top5 if np.isfinite(sib_top5) else None,
        "same_cat_sibling_cosine": sib_cos_mean if np.isfinite(sib_cos_mean) else None,
        "diff_cat_cosine": diff_cos_mean if np.isfinite(diff_cos_mean) else None,
        "same_cat_minus_diff_cat_cosine": (
            float(sib_cos_mean - diff_cos_mean)
            if np.isfinite(sib_cos_mean) and np.isfinite(diff_cos_mean)
            else None
        ),
        "centroid_pairwise_identification": float(cat_inv_norm.mean()),
        "centroid_top1": float((cat_ranks < 1).mean()),
        "centroid_top5": float((cat_ranks < 5).mean()),
        "centroid_top10": float((cat_ranks < 10).mean()),
        "centroid_median_rank": float(np.median(cat_ranks + 1.0)),
        "centroid_matched_minus_mismatched": float((cat_matched - cat_mismatched).mean()),
    }

    out: dict[str, Any] = {"exact_image": exact, "category_level": category_summary}
    if return_per_query:
        out["_per_query"] = {
            "image_ids": list(pred_image_ids),
            "pairwise_id": inv_norm_ranks.astype(np.float64),
            "matched_cos": matched_cos.astype(np.float64),
            "cos_margin": (matched_cos - mismatched_cos).astype(np.float64),
            "top5": (ranks < 5).astype(np.float64),
            "centroid_pairwise_id": cat_inv_norm.astype(np.float64),
        }
    return out


def evaluate_dino_retrieval_full(
    pred_native: np.ndarray,
    trial_image_ids: Sequence[str],
    true_native_by_id: Mapping[str, np.ndarray],
    image_to_category: Mapping[str, str],
    scaler: TargetStandardScaler,
    *,
    regime: str = "single_trial",
    seed: int = 20260501,
    return_per_image: bool = False,
) -> dict[str, Any]:
    """Complete Stage 6.1 DINO evaluation on a full development gallery with controls.

    Evaluates:
    - Full distribution diagnostics (native/centered/standardized norms, cosines, per-dim, spectrum/rank)
    - Standardized-space unit-cosine (`norm_kind="xy"`) exact & category-level retrieval
    - Standardized-space Meta dot-product (`norm_kind="y"`) exact retrieval (for historical comparability)
    - Centered native-space (`x - train_mean`) exact & category-level retrieval
    - Shuffled EEG and train-mean constant controls
    - Per-unique-image vectors (for paired image-level bootstrap 95% CIs)
    """
    preds_nat = np.asarray(pred_native, dtype=np.float32)
    ids = list(trial_image_ids)
    if regime == "averaged":
        preds_nat, ids, rep_counts = average_predictions_by_stimulus(preds_nat, ids)
    else:
        rep_counts = None

    gallery_ids = sorted(set(ids))
    true_nat_rows = np.stack([true_native_by_id[iid] for iid in ids], axis=0).astype(np.float32)
    gal_nat = np.stack([true_native_by_id[iid] for iid in gallery_ids], axis=0).astype(np.float32)

    tr_mean = scaler.mean.detach().cpu().numpy().astype(np.float32)[None, :]
    tr_scale = scaler.scale.detach().cpu().numpy().astype(np.float32)[None, :]

    preds_cen = preds_nat - tr_mean
    gal_cen = gal_nat - tr_mean
    preds_std = preds_cen / tr_scale
    gal_std = gal_cen / tr_scale

    dist = compute_dino_distribution_diagnostics(preds_nat, true_nat_rows, scaler)

    # Primary: standardized unit-cosine (`xy`) and centered-native unit-cosine (`xy`)
    std_xy = _exact_and_category_metrics(
        preds_std, ids, gal_std, gallery_ids, image_to_category, norm_kind="xy", return_per_query=return_per_image
    )
    std_y = _exact_and_category_metrics(
        preds_std, ids, gal_std, gallery_ids, image_to_category, norm_kind="y", return_per_query=False
    )
    cen_xy = _exact_and_category_metrics(
        preds_cen, ids, gal_cen, gallery_ids, image_to_category, norm_kind="xy", return_per_query=return_per_image
    )

    # Controls: shuffled EEG (Sattolo derangement) & train-mean constant baseline
    perm = sattolo_derangement(len(ids), seed=seed).numpy()
    shuf_std_xy = _exact_and_category_metrics(
        preds_std[perm], ids, gal_std, gallery_ids, image_to_category, norm_kind="xy", return_per_query=False
    )
    mean_pred_std = np.zeros_like(preds_std, dtype=np.float32)
    mean_std_xy = _exact_and_category_metrics(
        mean_pred_std, ids, gal_std, gallery_ids, image_to_category, norm_kind="xy", return_per_query=False
    )

    result: dict[str, Any] = {
        "regime": regime,
        "n_queries": int(len(ids)),
        "n_gallery": int(len(gallery_ids)),
        "distribution": dist,
        "standardized_cosine_xy": {k: v for k, v in std_xy.items() if k != "_per_query"},
        "standardized_meta_y": {k: v for k, v in std_y.items() if k != "_per_query"},
        "centered_native_xy": {k: v for k, v in cen_xy.items() if k != "_per_query"},
        "controls": {
            "shuffled_eeg_std_xy": shuf_std_xy,
            "train_mean_std_xy": mean_std_xy,
        },
    }
    if rep_counts is not None:
        c_arr = np.asarray(list(rep_counts.values()), dtype=np.int64)
        result["repetitions_per_stimulus"] = {
            "min": int(c_arr.min()),
            "median": float(np.median(c_arr)),
            "mean": float(c_arr.mean()),
            "max": int(c_arr.max()),
        }

    if return_per_image:
        # Aggregate per-query arrays to unique gallery_ids so bootstrap unit is strictly image identity!
        pq_std = std_xy["_per_query"]
        pq_cen = cen_xy["_per_query"]
        buckets: dict[str, list[int]] = {}
        for i, iid in enumerate(ids):
            buckets.setdefault(iid, []).append(i)
        nat_cos_rows = _safe_row_cos(preds_nat, true_nat_rows)
        per_img: dict[str, np.ndarray] = {
            "gallery_ids": np.asarray(gallery_ids),
            "std_pairwise_id": np.asarray([pq_std["pairwise_id"][buckets[g]].mean() for g in gallery_ids]),
            "std_matched_cos": np.asarray([pq_std["matched_cos"][buckets[g]].mean() for g in gallery_ids]),
            "std_cos_margin": np.asarray([pq_std["cos_margin"][buckets[g]].mean() for g in gallery_ids]),
            "std_top5": np.asarray([pq_std["top5"][buckets[g]].mean() for g in gallery_ids]),
            "cat_centroid_pairwise_id": np.asarray(
                [pq_std["centroid_pairwise_id"][buckets[g]].mean() for g in gallery_ids]
            ),
            "centered_native_cos": np.asarray([pq_cen["matched_cos"][buckets[g]].mean() for g in gallery_ids]),
            "native_cos": np.asarray([nat_cos_rows[buckets[g]].mean() for g in gallery_ids]),
        }
        result["_per_image"] = per_img
    return result


# ---------------------------------------------------------------------------
# 8. Compact Preview Grid Helper
# ---------------------------------------------------------------------------

def save_preview_jpeg(
    source_png: Path,
    preview_jpg: Path,
    *,
    max_width: int = 1800,
    quality: int = 85,
) -> Path:
    """Export a compact review-friendly JPEG preview alongside a full-resolution PNG grid."""
    src = Path(source_png)
    dst = Path(preview_jpg)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if w > max_width:
            new_h = max(1, int(round(h * (max_width / float(w)))))
            rgb = rgb.resize((max_width, new_h), Image.Resampling.LANCZOS)
        rgb.save(dst, format="JPEG", quality=int(quality), optimize=True)
    return dst
