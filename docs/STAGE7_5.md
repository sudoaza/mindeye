# Stage 7.5 — MLP mapper (768 → 1024 → 12288) on `sealed_512b`

**Status:** pre-registration. Written and committed before any `sealed_512b` decode.

**Hardware / host (planned):** NVIDIA A100-SXM4-80GB (RunPod `EUR-IS-1`, persistent volume `jbezk2z5k3`),
AMD EPYC 7713 @ ~1.5 GHz, container CPU quota 13.6 cores.
**Thread config (enforced at startup):** `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=8`, `MKL_NUM_THREADS=8`.

## 1. Question

Is the residual reconstruction gap of the frozen Stage 7.2 locked pipeline caused by **nonlinearity**
between predicted DINOv2-Base L06 and native L12 that a small regularized deterministic MLP can recover?

This is a **one-change experiment** on top of the frozen Stage 7.2 locked pipeline: the weighted OOF
ridge L06 → L12 mapper is replaced by `MLPBaseMapper`. Everything else is held fixed.

## 2. Locked design

- **Mapper:** `Linear(768, 1024) → GELU → Dropout(0.1) → Linear(1024, 12288)` (13,382,656 params).
  Output `[B, 12288]` is reshaped to `[B, 16, 768]`, decomposed into `global = mean(dim=1)` (`[B, 768]`)
  and `spatial_4x4 = out - global` (zero-mean `[B, 16, 768]`). Small by design to avoid overfitting
  encoder prediction noise.
- **Training:** image-grouped 5-fold OOF on `mapper_holdout` (first-trial observations, identical to
  Stage 7.2 ridge), inverse-subject-frequency sample weights, weighted input/output centering, weighted
  MSE loss, AdamW (`lr=1e-3`, `wd=1e-2`), cosine schedule, early stopping on OOF weighted MSE (`patience=10`,
  `max_epochs=80`). Deployment model refit on full `mapper_holdout` for `median(fold_best_epochs)` epochs.
  OOF amplitude calibration via `fit_amplitude_scales_from_oof`.
- **Unchanged from Stage 7.2 locked:** UBM + LoRA + `AttentivePool` + triple head (`λ_clip=0.25`),
  frozen DiT-DH-XL + Base RAE, `g_frac=0.50`, `s_frac=1.00`, `strength=0.20`, `DIT_BATCH=16`.

## 3. Hard gate before `sealed_512b`

Global-only ceiling on `dev_calib-128` (`strength=0.20`):
- ≥ 0.90: `proceed_as_designed`.
- 0.75 – 0.90: `proceed_with_ceiling_caveat`.
- < 0.75: **hard stop**, abort before `sealed_512b`.

## 4. New sealed cohort: `sealed_512b` (single use)

`sealed_512` was spent on Stage 7.4D. `sealed_512b` is drawn deterministically
(`deterministic_seed("stage7_5_sealed_512b", base_seed=20260501)`) from the remaining ~1,901 untouched
candidates in `shared_val_s1 ∩ dev_eval`, with runtime disjointness assertions against all five prior sets:
`train_fit`, `dev_select`, `dev_calib`, `verify_512`, and `sealed_512`. Both Stage 7.2 locked ridge and
Stage 7.5 MLP are evaluated once on `sealed_512b` for paired stimulus-clustered 95% CIs.

## 5. Adoption rule (verbatim)

Adopt if `sealed_512b` ConvNeXt first-trial locked improves **> 1 pt** over Stage 7.2 locked
(paired 95% CI excluding 0) **and** pixel residual / SSIM do not drop materially (`≤ 0.015`).
If ConvNeXt improves > 1 pt (CI excluding 0) but pixel metrics drop, adopt with an explicit caveat
(`adopt_mlp_mapper_with_pixel_caveat`; do not revert on SSIM alone).

## 6. Diagnostic tree (after 7.5)

- **MLP improves > 1 pt, guards pass:** residual gap was nonlinearity → next: multi-layer dual-depth on top of MLP.
- **MLP improves ConvNeXt but degrades pixel metrics:** adopt with caveat → same next step, caveat recorded.
- **MLP flat or worse:** residual gap is encoder prediction noise / capacity → next: encoder pretraining
  (MindAlign-style masked EEG reconstruction).

## 7. Deviations

None yet.
