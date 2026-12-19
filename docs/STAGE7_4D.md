# Stage 7.4D — Direct DINOv2-Base L12 prediction (Option A)

**Status:** pre-registration. Written and committed before any `sealed_512` decode for this design.
Results are appended in a separate section after the single sealed run.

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

None yet. Any change after this commit that affects the sealed run must be logged here with a new commit
and the reason, before the sealed run.
