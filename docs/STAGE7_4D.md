# Stage 7.4D — Direct DINOv2-Base L12 prediction (Option A)

**Status:** pre-registration (committed `e4672aa`, before any `sealed_512` decode for this design), then results
(§9, single sealed run). **Outcome: not adopted** (`reject_direct_l12_fallback_to_7_5_mlp`).

**Hardware / host (planned, and to be re-stated in the report header):** NVIDIA A100-SXM4-80GB
(RunPod `EUR-IS-1`, persistent volume `jbezk2z5k3`), AMD EPYC 7713 @ ~1.5 GHz, container CPU quota
13.6 cores on a 128-core host.
**Thread config (enforced at startup):** `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=8`, `MKL_NUM_THREADS=8`.

## 1. Question

Does predicting the frozen decoder's native DINOv2-Base L12 latent directly from EEG beat the
Stage 7.2 locked pipeline (L06 → L12 ridge-style mapper → decoder), on the one-shot `sealed_512`
cohort?

Stage 7.3a showed the frozen decoder is not the bottleneck (GT L12 → 100% ConvNeXt 2-way on
dev_calib-128) and that the linear L06 → L12 bridge destroys global cosine
(oracle 0.422 vs neural 0.193/0.084). 7.4D tests removing that bridge.

## 2. The design, and the two changes it makes

Option A removes the mapper and adds multi-depth auxiliary supervision. It is **two changes at once**,
stated explicitly so the result can be attributed correctly:

1. **Mapper removal:** the decoder is fed by heads that predict L12 directly. No L06 → L12 mapping.
2. **Multi-depth auxiliary supervision:** L06 global and L06 4×4 spatial heads are trained alongside
   the L12 heads, with fixed weight.

Any gain (or loss) cannot be attributed to one change alone. Option B (a linear bridge for the spatial
part only) is an ablation and is **not** part of this pre-registration.

### Heads (all on the shared UBM + LoRA + AttentivePool trunk)

| Head | Target | Loss | Weight | Role |
|---|---|---|---|---|
| `dino_ret_proj` | L12 global (768) | ClipLoss (`norm_kind=y`) | 1.0 (as 7.2) | retrieval / selection |
| `dino_reg_proj` | L12 global (768) | CanonicalDINOLoss (MSE-type regression, as 7.2) | 0.5 (as 7.2) | **primary → decoder (global)** |
| `l12_spatial` (16-query attention → 16×768) | L12 4×4 spatial (16×768) | standardized MSE | `w_s12 = 0.5` | **primary → decoder (spatial)** |
| `l06_global_proj` (768 → 768) | L06 global (768) | standardized MSE | `w_aux = 0.2` | auxiliary only |
| `l06_spatial` (16-query attention → 16×768) | L06 4×4 spatial (16×768) | standardized MSE | `w_aux = 0.2` | auxiliary only |
| `clip_vith_proj` | CLIP ViT-H bank | ClipLoss (cosine+retrieval) | `λ_clip = 0.25` (unchanged) | unchanged from 7.2 |

- `w_s12 = 0.5` mirrors the regression weight of the global head. `w_aux = 0.2` is in the
  pre-declared [0.10, 0.25] band. **Neither is swept on `sealed_512` or on any holdout.**
- No mapper of any kind exists in the 7.4D forward path.
- L06 spatial target: DINOv2-Base `hidden_states[6]`, last 256 patch tokens at 224 px, decomposed
  exactly as the L12 spatial target (train-fit position mean, then 4×4 pooling of the zero-mean residual).
  Digest-cached as `stage7_4d_l06_spatial4x4_v1`.

### Decoder input

`reconstruct_native_base_latent(global, spatial_4x4, train_position_mean, global_scale, spatial_scale)`
with `global = scaler12⁻¹(reg)`, `spatial = scaler_s12⁻¹(l12_spatial)` (standardizers fit on readout_train only).

- `g_scale = 0.50 × g_unc` (`g_frac = 0.50`, frozen from Stage 7.2/7.3 practice)
- `s_scale = 1.00 × s_unc` (`s_frac = 1.00`)
- `g_unc`, `s_unc` = `rms(gt)/rms(pred)` on **mapper_holdout, first-trial observations only**.
  No sealed or verify data touched.
- `strength = 0.20` (locked).
- `DIT_BATCH = 16` (locked; changing it changes per-batch seeds and invalidates cached comparators).

## 3. Training protocol (dev_select drives all selection)

- Cohorts: readout_train (train-fit minus mapper_holdout), dev_select for checkpoint selection.
  Same canonical splits as Stage 7.3.
- C1 (heads only, LoRA frozen): AdamW lr 3e-4, wd 0.01, up to 12 epochs, patience 3, batch 128, seed 33.
- C2 (heads + LoRA + affine): lr 1e-4 heads / 1e-4 LoRA / 5e-5 affine, up to 12 epochs, patience 3, warmup 5%.
- Selection: `select_posthoc_guarded_checkpoint` over C1 ∪ C2 history, criterion
  **dev_select single 2-way on L12 global** (unchanged). Spatial and aux losses are **not** selection criteria.
- No hyperparameter sweeps. Nothing is tuned against `sealed_512` or `verify_512`.

## 4. Hard gate before the sealed run

Combined ceiling on dev_calib-128 (GT global + GT 4×4 spatial, scales 1/1, strength 0.20), ConvNeXt 2-way:

- ≥ 0.90: proceed as designed.
- 0.75 – 0.90: proceed, ceiling reported explicitly as a caveat.
- < 0.75: **hard stop**, no sealed_512 decode. The global-only ceiling is logged as a diagnostic only.

Smoke runs (`--smoke`) write to `…/stage7_4d/smoke/` so their unit caches can never be reused by the
sealed run (unit digests do not include model weights).

## 5. Evaluation (once)

- `sealed_512` (2,413-candidate pool; 512 deterministic cohort, digest `37df3f0a2f50`, disjoint from
  verify_512 digest `ba3082a4c332`). Decoded **once** per regime.
- Regimes: `neural_first` and `neural_avg` (locked strength; s0 control; shuffled control; oracle GT L12 reference).
- Comparators (cached from the Stage 7.3b run on the same cohort):
  - **Stage 7.2 locked** = `mapper_first_trial` (the decision baseline),
  - ridge single-trial locked,
  - shuffled-EEG control (paired-seed, derangement by image id).
- Paired stimulus-clustered 95% bootstrap CIs (`compute_multisubject_paired_cis`).
- Pixel residual r and SSIM reported; CLIP ViT-H pair (2-way) reported.

## 6. Adoption rule (verbatim from the Stage 7 handover)

> Adopt direct L12 if ConvNeXt first-trial locked on sealed_512 improves **> 1 pt** over 7.2 locked
> (confirm sealed_512 baseline) **with paired 95% CI excluding 0**; the CLIP ViT-H pair must **not drop
> > 1 pt** vs 7.2 locked (78.53%); if ConvNeXt improves but pixel residual/SSIM drops, adopt with an
> explicit caveat (do not revert on SSIM alone).

Implemented in `decide_direct_l12_adoption` (`min_c2w_gain = 0.01`, `max_clip_drop = 0.01`,
`max_pix_drop = 0.015`). Verdicts: `adopt_direct_l12`, `adopt_direct_l12_with_pixel_caveat`,
`positive_but_guard_or_threshold_unmet`, `modest_gain_within_noise`, `reject_direct_l12_fallback_to_7_5_mlp`.

If not adopted, the next experiment is **7.5 (MLP mapper, diagnostic only)**. It is not started by 7.4D.

## 7. Reporting rules

- Every number: point estimate, paired stimulus-clustered 95% CI, per-subject count, unique image count,
  observation count, cohort label (`dev_calib` / `dev_select` / `sealed_512`). Cohorts are never mixed in a row.
- Every report header states GPU, host, and thread config.
- The mapper-removal and aux-supervision effects are not separated here (see §2). Any follow-up that
  separates them is a new pre-registration.

## 8. Deviations

No design, hyperparameter, or decision-rule change was made after the pre-registration commit. Two
issues were found and are disclosed here:

1. **Smoke-mode sealed plumbing check (not a decision look).** The `--smoke` run (outputs under `smoke/`)
   also executed a sealed-stage plumbing pass on a 16-image smoke cohort (digest `e56da145…`, not the locked
   `37df3f0a2f50`), with a one-step-trained model. Its numbers were not used in any decision. The full run's
   sealed evaluation is the only sealed_512 evaluation reported here.
2. **CLIP ViT-H guard was not evaluated in-run (bug, found after the run; fixed post-hoc).**
   `decide_direct_l12_adoption` received the CLIP ViT-H pair via flat keys (`clip_vith_std_pairwise_2way`).
   The semantic metrics store this metric in a nested `clip_vith` block that was not aggregated into
   `train_macro`. Both sides defaulted to `0.0`, so the saved report shows `delta_clip_vith_single_2way = 0.0`
   and `clip_vith_guard_ok = true`. This is **not** a measurement. The verdict does not depend on it: the
   ConvNeXt criterion fails independently (§9).
   - **Code fix (post-hoc):** `scripts/run_stage7_4d_direct_l12.py` now extracts the nested
     `clip_vith["std_pairwise_2way"]` into `train_macro` and raises `KeyError` if the key is missing rather
     than defaulting to `0.0`.
   - **78.53% provenance (confirmed):** the `78.53%` reference in §6 is confirmed to be the **`dev_select`
     single-trial CLIP ViT-H 2-way** of Stage 7.2 locked (`0.785314` in `docs/assets/stage7_3/73c_hparam_dev_select_a100.json`,
     `baseline_72_fixed.clip_vith_single_2way`), **not** a `sealed_512` number.
   - **Authorized post-hoc CLIP read from saved artifacts:** 9-subject `train_macro` CLIP ViT-H was not
     persisted in either `73b_sealed_eval_a100.json` or `stage7_4d_report.json` due to the flat-key bug above.
     The persisted CLIP ViT-H values are:
     - `sealed_512`, transfer `sub-10` (n = 512 images): Stage 7.2 locked **77.40%** (single) / **82.18%** (avg)
       vs Stage 7.4D **76.27%** (single, Δ = −1.13 pt) / **80.01%** (avg, Δ = −2.17 pt).
     - `dev_select`, 9-subject train-macro (n = 1,144 images): Stage 7.2 locked **78.53%** vs Stage 7.4D
       selected ckpt (`C1_option_a ep2`) **76.47%** (Δ = −2.06 pt; best CLIP ViT-H epoch in 7.4D was 78.26%).

Any change after this section that affects the sealed evidence must be logged here with a new commit and the reason.

## 9. Results (sealed_512, single run)

**Hardware / host / threads (this run):** NVIDIA A100-SXM4-80GB; AMD EPYC 7713 @ ~1.5 GHz; container CPU
quota 13.6 cores; `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=8`, `MKL_NUM_THREADS=8`. Single process,
`scripts/run_stage7_4d_direct_l12.py`, wall 6,848.5 s (~1 h 54 min). Pod checkout at commit `7b7ab27`.

### 9.1 Pre-sealed gates and training (dev_calib / dev_select only)

- **Batch benchmark (smoke, dev_calib-128 decoder, 16 dummy decodes):** batch 8 = 5.50 img/s, batch 16 = 6.28 img/s.
  `DIT_BATCH = 16` (locked) was used for the full run. Phase-F upper-bound estimate was 3.7 h. Actual whole-run wall time was 1.9 h (training plus sealed decode).
- **Ceiling gate (dev_calib-128, n = 128 images, digest `d4c9e899…`):** combined GT L12 global + 4×4 spatial,
  scales 1/1, s = 0.20: ConvNeXt 2-way **0.9861** → tier `proceed_as_designed` (≥ 0.90). Global-only diagnostic:
  0.9066. Decoder permutation control: 0.5104 (Δ = 0.4757).
- **Training:** C1 stopped after epoch 8 (patience 3); C2 stopped after epoch 7. Selected checkpoint
  `C1_option_a ep2` under the pre-registered guarded rule (dev_select single 2-way on L12 global, guard 0.02).
  dev_select (n = 1144, 9 subjects): single 2-way **0.7603**, native centered cosine **0.0645**, CLIP ViT-H
  2-way 0.7647. For reference, the Stage 7.2 locked baseline on the same dev_select cohort is 2-way 0.8042
  (Stage 7.3c table), so the direct head was already ~4.4 pt lower before the sealed decode.
- **Amplitude calibration (mapper_holdout, first-trial, n = 11,198 observations):** global `g_unc` = 3.029 →
  `g_scale` = 1.515 (`g_frac` 0.5). Spatial `s_unc` = 32.29 → `s_scale` = 32.29 (`s_frac` 1.0). The spatial
  head's holdout centred cosine is 0.020, so its spatial component is weak at s = 0.20.
- **dev_calib latent (9 subjects, n = 1144 images):** L12 global centred cosine 0.0621 (first), 0.0852 (avg).

### 9.2 Sealed_512 results (cohort label `sealed_512`, digest `37df3f0a2f50`, n = 512 images, 9 training subjects, train-macro)

| Regime | ConvNeXt 2-way (%) | ConvNeXt centred cos | Pixel residual r | SSIM |
|---|---|---|---|---|
| **optA first locked** | **55.22** | 0.3125 | 0.1272 | 0.2196 |
| optA first s0 | 51.43 | 0.3530 | 0.1353 | 0.2713 |
| optA first shuffled | 49.91 | 0.2959 | 0.0031 | 0.1783 |
| optA avg locked | 56.57 | 0.3192 | 0.1702 | 0.2262 |
| optA avg s0 | 51.63 | 0.3563 | 0.1870 | 0.2843 |
| optA avg shuffled | 49.83 | 0.2975 | −0.0006 | 0.1761 |
| *Stage 7.2 locked, first (cached 7.3b)* | *56.67* | *—* | *0.1344* | *0.2144* |
| *Stage 7.2 locked, avg (cached 7.3b)* | *58.27* | *—* | *0.1700* | *0.2166* |
| *Ridge single-trial locked (cached 7.3b)* | *50.54* | *—* | *0.0070* | *0.1458* |
| *Oracle GT L12 → RAE (s = 0, cached 7.3b)* | *100.00* | *—* | *0.8926* | *0.5922* |

Per-subject counts: 9 training subjects per regime (macro). Unique images: 512. Observations: 512 image-subject
pairs per regime for the first-trial rows; the avg rows use the same 512 images per subject, averaged over
repetitions (repetition counts per image are not stored in this report).

**Transfer subject sub-10 (reported separately, not in the macro):** first locked 54.58, avg locked 55.97
(ConvNeXt 2-way, %).

### 9.3 Paired stimulus-clustered 95% CIs (9 subjects, 512 stimuli, 2000 draws)

Point estimates are differences of train-macro means, in percentage points for ConvNeXt 2-way and in
hundredths for pixel r and SSIM (×100). "Subj +" counts subjects with a positive per-subject difference.

| Contrast (cohort `sealed_512`) | ConvNeXt 2-way Δ (pt) [95% CI] | Subj + | Pixel r Δ (×100) [95% CI] | SSIM Δ (×100) [95% CI] |
|---|---|---|---|---|
| optA first locked − **7.2 locked first** (decision) | **−1.45 [−2.06, −0.84]** | 1/9 | −0.72 [−1.83, +0.46] | +0.52 [+0.29, +0.75] |
| optA avg locked − 7.2 locked avg | −1.70 [−2.43, −0.95] | 0/9 | +0.02 [−1.16, +1.23] | +0.96 [+0.75, +1.18] |
| optA first locked − ridge single locked | +4.68 [+3.81, +5.60] | 9/9 | +12.02 [+10.02, +14.09] | +7.39 [+6.45, +8.40] |
| optA first locked − first shuffled | +5.30 [+4.50, +6.12] | 9/9 | +12.41 [+10.44, +14.58] | +4.13 [+3.21, +5.10] |
| optA avg locked − avg shuffled | +6.74 [+5.74, +7.74] | 9/9 | +17.08 [+14.69, +19.58] | +5.01 [+3.91, +6.20] |
| optA first locked − first s0 | +3.78 [+2.69, +4.91] | 9/9 | −0.82 [−1.64, −0.02] | −5.17 [−5.44, −4.92] |

### 9.4 Adoption decision (pre-registered rule, §6)

- ConvNeXt first-trial locked Δ vs 7.2 locked: **−1.45 pt**, CI **[−2.06, −0.84]** (excludes 0 on the negative side).
  The rule needs > +1 pt with CI excluding 0 → **fails**.
- CLIP ViT-H pair: **not evaluated** (guard bug, §8). Irrelevant to the verdict, since the ConvNeXt criterion fails.
- Pixel residual r: −0.72 pt (guard ≥ −1.5 pt) → passes. SSIM: +0.52 pt.
- **Verdict (`decide_direct_l12_adoption`): `reject_direct_l12_fallback_to_7_5_mlp`. Direct L12 is NOT adopted.**

### 9.5 Interpretation

- The direct L12 head with no mapper and multi-depth auxiliary supervision is **below the Stage 7.2 locked
  pipeline** on the decision metric (first and avg), and was already lower on dev_select.
- It is clearly above the shuffled and s0 controls and above the single-trial ridge (+4.7 pt), so the signal
  is real but weaker than the 7.2 mapper. This does not refute that the decoder is not the bottleneck.
- Two changes were made at once (§2). This result cannot attribute the drop to mapper removal or to aux supervision.
- The dev_calib latent cosine (0.062 first) is well below the 7.3a 7.2 clean-input mapper row (0.193 on dev_calib).
  These are different metric/cohort definitions and should not be read as a direct like-for-like comparison.

### 9.6 Next step

Per the pre-registration, the fallback is **Stage 7.5 (MLP mapper, diagnostic only)**. It is **not started**
here, and remains deferred until the user says go. Stage 7.4-original and 7.6 are also not started.

### 9.7 Artifacts

- `docs/assets/stage7_4d/stage7_4d_report.json` (full report; reformatted with indent 1, content unchanged)
- `docs/assets/stage7_4d/dev_calib_128_ceiling.json` (ceiling gate)
- `docs/assets/stage7_4d/stage7_4d_grid_sealed_cohort_12_preview.jpg` (preview grid; columns: original, oracle GT L12, optA s0, optA locked, shuffled; rows: 12 sealed_512 images)

![Stage 7.4D preview grid, sealed_512 cohort](assets/stage7_4d/stage7_4d_grid_sealed_cohort_12_preview.jpg)
