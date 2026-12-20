# Stage 7.5 — MLP mapper (768 → 1024 → 12288) on `sealed_512b`

**Status:** pre-registration (committed `ba6a2e0`, before any `sealed_512b` decode), then results
(§8, single sealed run). **Outcome: not adopted** (`positive_but_threshold_or_ci_unmet`).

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

None. Smoke mode (`--smoke`, 16 images) was isolated under `/workspace/things-eeg2/stage7_5/smoke/` and
not used in any decision.

## 8. Results (`sealed_512b`, single run)

**Hardware / host / threads (this run):** NVIDIA A100-SXM4-80GB (RunPod `EUR-IS-1`, pod `vau726xdlboah4`,
terminated on completion); AMD EPYC 7713 @ ~1.5 GHz; container CPU quota 13.6 cores;
`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=8`, `MKL_NUM_THREADS=8`. Single process,
`scripts/run_stage7_5_mlp_mapper.py`, commit `ec9f32b`, wall 11,611.7 s (~3 h 14 min).

### 8.1 Pre-sealed gates and MLP OOF fit

- **MLP mapper fit (`mapper_holdout`, first-trial, n = 11,198 obs, 1,830 unique images):**
  13,382,656 params (`768 → 1024 → 12288`, GELU, dropout 0.1), 5-fold image-grouped OOF,
  inverse-subject-frequency weights, weighted centering, `refit_ep = 3`,
  OOF global centered cosine `0.0788`, OOF spatial 4×4 cosine `0.0396`.
- **Ceiling gate (`dev_calib-128`, n = 128 images, global-only @ s = 0.20):**
  ConvNeXt 2-way **0.9162** → tier `proceed_as_designed` (≥ 0.90).

### 8.2 `sealed_512b` results (cohort `sealed_512b`, digest `b6a9a86f3bb5`, n = 512 images, 9 training subjects, train-macro)

| Regime | ConvNeXt 2-way (%) | Pixel residual r | SSIM |
|---|---|---|---|
| **Stage 7.2 locked ridge, first locked** | **56.65** | 0.1299 | 0.2139 |
| Stage 7.2 locked ridge, first s0 | 51.82 | 0.1461 | 0.2817 |
| Stage 7.2 locked ridge, first shuffled | 49.94 | 0.0041 | 0.1720 |
| Stage 7.2 locked ridge, avg locked | 58.78 | 0.1591 | 0.2161 |
| **Stage 7.5 MLP, first locked** | **56.68** | 0.1223 | 0.2104 |
| Stage 7.5 MLP, first s0 | 51.71 | 0.1400 | 0.2825 |
| Stage 7.5 MLP, first shuffled | 50.01 | 0.0019 | 0.1692 |
| Stage 7.5 MLP, avg locked | 58.83 | 0.1488 | 0.2110 |

**Transfer subject `sub-10` (reported separately, not in macro):**
Stage 7.2 locked ridge: 55.92% first / 56.80% avg. Stage 7.5 MLP: 55.36% first / 56.69% avg.

### 8.3 Paired stimulus-clustered 95% CIs (9 subjects, 512 stimuli, 2,000 draws)

| Contrast (cohort `sealed_512b`) | ConvNeXt 2-way Δ (pt) [95% CI] | Subj + | Pixel r Δ (×100) [95% CI] | SSIM Δ (×100) [95% CI] |
|---|---|---|---|---|
| **mlp_75 first locked − ridge_72 first locked** (decision) | **+0.03 [−0.32, +0.37]** | 6/9 | −0.76 [−1.10, −0.44] | −0.35 [−0.43, −0.27] |
| mlp_75 avg locked − ridge_72 avg locked | +0.05 [−0.25, +0.34] | 5/9 | −1.02 [−1.33, −0.73] | −0.51 [−0.57, −0.44] |
| mlp_75 first locked − mlp_75 first shuffled | +6.67 [+5.80, +7.61] | 9/9 | +12.04 [+10.17, +14.10] | +4.12 [+3.10, +5.20] |
| mlp_75 first locked − mlp_75 first s0 | +4.97 [+3.80, +6.08] | 9/9 | −1.77 [−2.70, −0.81] | −7.21 [−7.55, −6.88] |

### 8.4 Adoption decision & diagnostic tree

- **Verdict:** `positive_but_threshold_or_ci_unmet` — **MLP mapper is NOT adopted.**
- ConvNeXt first-trial locked Δ = **+0.03 pt**, 95% CI **[−0.32, +0.37]** (completely flat; does not clear > +1 pt or exclude 0). Pixel residual r (−0.76) and SSIM (−0.35) are both slightly worse than ridge.
- **Diagnostic tree outcome (§6):** the residual gap is **not** mapper nonlinearity — it is **encoder prediction noise / capacity**. Next stage: **encoder pretraining (MindAlign-style masked EEG reconstruction, EEG-only, transfer into existing heads)**, deferred until user go.
- **CLIP ViT-H retrieval note:** Stage 7.5 uses the frozen Stage 7.2 locked encoder and `clip_vith_proj` head unchanged (only the L06 → L12 mapper changed, which does not touch CLIP retrieval). Reference CLIP ViT-H 2-way values from saved artifacts: `dev_select` 9-subject macro = **78.53%** (`73c_hparam_dev_select_a100.json`); `sealed_512` transfer `sub-10` = **77.40%** single / **82.18%** avg (`73b_sealed_eval_a100.json`).

### 8.5 Artifacts

- `docs/assets/stage7_5/stage7_5_report.json`
- `docs/assets/stage7_5/dev_calib_128_ceiling.json`
- `docs/assets/stage7_5/sealed_512b_manifest.json`
