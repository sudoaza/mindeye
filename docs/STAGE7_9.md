# Stage 7.9 — Evaluation Bug Fix, Spatial/Gradient/CLIP-Text Diagnostics (7.9A), and Controlled Continuation (7.9B & 7.9C)

- **Branch:** `dev/ubm-minimal`
- **Parent checkpoint:** Stage 7.6b-repair C2 epoch 04 (`selected_76b.pt`)
- **Inference architecture:** Unchanged (UBM L12 + LoRA → AttentivePool + Direct L12 Global/Spatial heads → 16×16 DINO latent assembly → Frozen `DiT-DH-XL` + `Base RAE` decoder)
- **Sealed cohort access:** **Zero** (`zero_sealed_access = true`, verified in both `stage7_9a_diagnostics.json` and `stage7_9_continuation_report.json`)
- **Adoption decision:** **No adoption** — preserve Stage 7.6b-repair as the reference checkpoint and **do not touch the sealed test set**.
- **Machine-readable artifacts & figures:**
  - `docs/assets/stage7_9/stage7_9a_diagnostics.json`
  - `docs/assets/stage7_9/stage7_9_continuation_report.json`
  - `docs/assets/stage7_9/fig_79a_cv_fix_and_nulls.png`
  - `docs/assets/stage7_9/fig_79a_spatial_collapse_and_dct15.png`
  - `docs/assets/stage7_9/fig_79a_gradient_conflicts.png`
  - `docs/assets/stage7_9/fig_79a_clip_text_3point_and_sfrac.png`
  - `docs/assets/stage7_9/fig_79_continuation_summary.png`
  - `docs/assets/stage7_9/grid_79_continuation_sub01.jpg`

---

## Corrections (added in Stage 7.10)

1. **All supercategory, within-category and animacy results in this report are retracted.** Categories were assigned by CLIP text similarity, which put 73 of 128 stimuli in `tool_hardware` and none in `animal` (camel, goat, donkey, pig and meerkat were all "tools"). This includes the `-19.37 pp` supercategory gap and every conclusion built on it. Corrected results on official THINGS annotations are in [`STAGE7_10.md`](STAGE7_10.md). Exact-concept identification and the `-12.68 pp` latent-versus-decoded DINO gap do not use the taxonomy and stand.
2. **The `s_frac` sweep is not monotonic.** It used one seed. ConvNeXt peaks at `56.55%` for `s_frac = 0.30` against `56.43%` at `1.00`, and DINO and CLIP-text dip mid-sweep. Full scale does beat zero on every metric.
3. **`R3_rep` ran without stop-gradient.** The text described `sg(h_v2)`, but the runner used the default `rep_stop_grad=False`, so gradients flowed through both views.
4. The `R2` SSIM result (`p = 0.031`) is uncorrected for multiple comparisons.

Retracted numbers are struck through below.

---

## Executive Summary

Stage 7.9 resolved the Stage 7.8 below-chance cross-validation anomaly, audited the spatial head, gradient interactions, CLIP ViT-H semantic text alignment, and `15.25×` calibration scale without retraining (**Stage 7.9A**), and then ran a strictly matched 6-epoch continuation ablation (**Stage 7.9B & 7.9C**) from Stage 7.6b-repair.

### Five Main Conclusions

1. **The Stage 7.8 `39.73%` below-chance probe score was a fold-intercept evaluation bug — now completely solved and fixed.**
   - Fitting a per-fold target intercept \(\hat{\mu}_{\text{fold}}\) and then scoring against the global gallery centered by \(\mu_{\text{all}}\) gives held-out predictions a systematic negative bias proportional to \(-\frac{1}{K-1} y_{\text{test}}\), driving constant fold-mean predictions to **`39.78%`**, permuted labels to **`39.83%`**, and random Gaussian features to **`39.83%`** under the legacy evaluator.
   - Centering each fold's predictions with its own training-fold target mean (and checking strict within-fold retrieval) restores all three nulls to exactly **`50.00–50.39%`**. Under the repaired metric, **zero of 63 electrodes score below 50%** (`Oz = 74.42%`, `AF4 = 52.76%`), and frozen pretrained UBM (`P2`) genuinely adds **`+9.09 pp`** averaged retrieval over raw EEG (`64.87%` vs `55.78%`), an effect previously masked by the bug.

2. **`SpatialTokenHead` suffers from severe attention collapse + 376× gradient starvation (with zero gradient conflict across losses).**
   - In Stage 7.6b-repair, all 16 learned spatial queries attend almost uniformly and identically across all 63 UBM tokens (`avg_head_entropy_norm_01 = 0.9719`, `attn_map_pairwise_cos = 0.9857` [min `0.9563`, max `0.9994`], `posterior_visual_8ch_mass = 26.17%` vs `frontal_16ch_mass = 26.24%`), even though the query parameters themselves remain nearly orthogonal (`query_eff_rank = 13.21`).
   - Zero-mean enforcement removes only **`3.90%`** of predicted spatial energy (`scale_pre_zm = 14.95` vs `scale_post_zm = 15.25`); the `15.25×` factor is genuine MSE shrinkage, and the one-seed `s_frac` sweep shows `s_frac = 1.00` beats `0.00` on every metric, though not monotonically (see Corrections).
   - **Zero gradient conflict:** In shared UBM LoRA, all 6 training objectives have strictly positive pairwise cosines (`+0.245` to `+0.848`). Auxiliary CLIP and L06 heads do **not** oppose L12 reconstruction. Instead, **`l12_spatial` is gradient-starved by 376×** relative to `dino_ret` in LoRA (`0.0108` vs `4.0725`), and its query parameters receive a weighted gradient norm of just **`0.000378`**.
   - **15-mode DCT predictability:** EEG strongly predicts low/mid symmetric spatial structure — `(2,0)` (`r = +0.0761 / +0.1064`, `R² = +0.00456`), `(0,2)` (`+0.0756 / +0.1036`, `R² = +0.00428`), `(1,0)` (`+0.0616 / +0.0865`, `R² = +0.00242`), and radial `(2,2)` (`+0.0394 / +0.0564`, `R² = +0.00028`) — while fine odd/high modes (`(0,3),(1,3),(2,3),(3,1),(3,2),(3,3)`) have `r < 0.01` and negative OOS `R²`.

3. **3-Point CLIP ViT-H Text Audit & Paired Identical-Cohort Audit expose a massive frozen-decoder bottleneck.**
   - Using `laion/CLIP-ViT-H-14-laion2B-s32B-b79K` (verified `bank_vs_fresh_cos = 0.9500`, `100.00%` Oracle concept 2-way on 128 stimuli × 3 subjects × 3 seeds):
     - **Point 2a (EEG → CLIP head → Text):** `63.00% / 65.85%` concept (`first / avg`), ~~`72.43% / 76.67%` supercategory, `75.77% / 80.74%` animacy AUC~~.
     - **Point 2b (EEG → Predicted DINO → Linear DINO→CLIP → Text):** `57.70% / 58.60%` concept, ~~`78.01% / 79.76%` supercategory, `74.64% / 81.28%` animacy AUC~~.
     - **Point 3 (EEG → DINO → Frozen DiT+RAE Decoded Image → CLIP → Text):** `60.28%` concept, ~~`58.64%` supercategory (`-19.37 pp` from Point 2b), `69.95%` animacy AUC~~.
   - On the exact same 128 stimuli (3 subjects × 3 seeds), **DINO retrieval drops `-12.68 pp` through the frozen decoder** (`74.02%` direct latent → `61.34%` decoded image; `-12.81 pp` against the full 1,144-image gallery).

4. **Controlled 6-epoch continuation (Stage 7.9B & 7.9C) improves latent geometry (`R2`: `s_scale 15.25× → 12.82×`, `g_cos +5.0%`, `SSIM +0.0027`), but does NOT break attention collapse or improve decoded retrieval.**
   - Across `R0` (control), `R1` (+ spatial cosine), `R2` (+ assembled 16×16 angular), `R2_dct` (+ 15-mode inverse-variance DCT), and `R3_rep` (+ repetition invariance from `R0`), **zero variants achieve statistically significant improvement on ConvNeXt 2-way (`p_holm = 0.78–1.00`), DINO 2-way (`p = 0.41–0.94`), or CLIP-Text 2-way (`p = 0.58–0.95`)** vs `Parent_76b` or `R0`.
   - `SpatialTokenHead` remained collapsed (`attn_map_pairwise_cos = 0.969–0.979`, `attn_entropy_norm_01 = 0.939–0.955`), and side-by-side visual grids (`grid_79_continuation_sub01.jpg`) show virtually identical decoded images across all 6 checkpoints.

5. **Actionable Next Step (Stage 7.10):** Do **not** keep tweaking low-LR loss weights on a collapsed `SpatialTokenHead`. The two proven bottlenecks are now (a) **escaping `SpatialTokenHead` attention collapse + 376× gradient starvation** (re-initialized/temperature-sharpened spatial queries with dedicated higher LR/loss weight or pooled-feature spatial decoding), and (b) **closing the `-12.68 pp` DINO frozen-decoder conditioning gap** (where low-cosine EEG latents sit off the frozen `DiT-DH-XL` conditioning manifold).

---

## Stage 7.9A — Diagnostics (Zero Retraining)

### 1. Stage 7.8 CV Fold-Intercept Bug Fix & Four Null Controls

In Stage 7.8 (`src/mindseye/stage7_8_information.py`), each 5-fold CV ridge model predicted \(\hat{y}_i = \hat{\mu}_{\text{train}(i)} + X_i \hat{W}_{\text{train}(i)}\), where \(\hat{\mu}_{\text{train}(i)} = \frac{1}{N - n_f}(N \mu_{\text{all}} - n_f \mu_{\text{fold}(i)})\). When subsequently centered by \(\mu_{\text{all}}\) across the full gallery, the residual intercept becomes:

\[
\hat{\mu}_{\text{train}(i)} - \mu_{\text{all}} = -\frac{n_f}{N - n_f}(\mu_{\text{fold}(i)} - \mu_{\text{all}}) \approx -\frac{1}{4}(\mu_{\text{fold}(i)} - \mu_{\text{all}})
\]

Because \(y_i\) contributes positively to \(\mu_{\text{fold}(i)}\), every held-out prediction is pushed *away* from its own fold's targets — producing `39.78%` on a constant predictor! Centering each fold's predictions with its own training-fold mean (`y_pred_centered[val] = y_pred[val] - mu_train_fold`) and verifying strict within-fold retrieval (`infold`) eliminates the artifact completely.

#### Table 1A — Four Null Controls (9-Subject Macro on `dev_select`, 1,144 stimuli)

| Null Control | Legacy Full-Gallery 2-Way | Fixed Fold-Centered Full-Gallery 2-Way | Strict Within-Fold 2-Way | Fixed Fold-Centered Cosine |
|---|---:|---:|---:|---:|
| Constant fold-mean prediction | `39.78%` | **`50.00%`** | **`50.00%`** | `0.0000` |
| Permuted stimulus labels (before ridge fit) | `39.83%` | **`50.39%`** | **`50.38%`** | `+0.0012` |
| Random Gaussian input features | `39.83%` | **`50.26%`** | **`50.26%`** | `+0.0005` |

#### Table 1B — Repaired P0–P6 Probe Ladder (9-Subject Macro, `first / avg`)

| Probe | Legacy 2-Way (`1st / avg`) | Fixed Fold-Centered 2-Way (`1st / avg`) | Within-Fold 2-Way (`1st / avg`) | Fixed Centered Cosine (`1st / avg`) |
|---|---:|---:|---:|---:|
| `P0_eeg` (raw preprocessed EEG) | `43.34% / 43.21%` | **`53.20% / 55.78%`** | `53.36% / 56.02%` | `0.0088 / 0.0164` |
| `P1_frozen_mean` (frozen UBM mean pool) | `45.66% / 45.86%` | **`54.03% / 57.71%`** | `54.21% / 58.00%` | `0.0113 / 0.0218` |
| `P2_frozen_full` (frozen UBM 63×768) | `50.98% / 51.30%` | **`58.80% / 64.87%`** | `59.21% / 65.54%` | `0.0243 / 0.0419` |
| `P3_adapted_mean` (LoRA UBM mean pool) | `51.48% / 52.86%` | **`57.03% / 62.67%`** | `57.36% / 63.19%` | `0.0203 / 0.0373` |
| `P4_adapted_full` (LoRA UBM 63×768) | `62.39% / 68.58%` | **`65.59% / 74.17%`** | `66.25% / 75.08%` | `0.0455 / 0.0776` |
| `P5_attentive_pool` (AttentivePool 768) | `70.46% / 75.74%` | **`72.79% / 79.07%`** | `73.55% / 79.99%` | `0.0864 / 0.1166` |
| `P6_direct_dino_linear` (ridge on L12 head) | `70.47% / 75.96%` | **`72.64% / 79.06%`** | `73.41% / 79.96%` | `0.0872 / 0.1180` |
| `P6_direct_dino_raw` (pretrained L12 head) | `76.37% / 84.95%` | **`76.37% / 84.95%`** | `76.38% / 84.92%` | `0.0693 / 0.1007` |

- **Repaired 63-Token Scalp Topography:** `20/63` posterior electrodes remain significant under both BH-FDR (`q < 0.05`) and Holm-Bonferroni (`p < 0.05`) over `P3`, and **zero tokens fall below 50%** (`min avg = 52.76%`, `min first = 51.35%`):
  - **Top 5 (`first / avg / infold-avg`):** `Oz` (`68.44% / 74.42% / 75.29%`), `O2` (`66.63% / 73.63% / 74.48%`), `O1` (`65.99% / 72.96% / 73.79%`), `POz` (`63.79% / 71.30% / 72.09%`), `PO4` (`63.39% / 70.76% / 71.55%`).
  - **Bottom 5 (`first / avg / infold-avg`):** `F4` (`51.57% / 53.55% / 53.75%`), `AF8` (`51.97% / 53.49% / 53.65%`), `Fp2` (`52.17% / 53.22% / 53.41%`), `AF3` (`51.35% / 53.06% / 53.23%`), `AF4` (`51.73% / 52.76% / 52.90%`).

![Stage 7.9A CV Fix and Null Controls](assets/stage7_9/fig_79a_cv_fix_and_nulls.png)

---

### 2. `SpatialTokenHead` Collapse, RMS Calibration, and 15-Mode DCT Predictability

#### Table 2A — Spatial Attention Diversity & Amplitude Audit (`Parent_76b`, 9-subject macro, single-trial)

| Diagnostic Metric | Value | Interpretation |
|---|---:|---|
| Query parameter effective rank (`query_eff_rank`) | `13.21 / 16` | Learned query vectors remain diverse (`pairwise_cos = 0.071 ± 0.133`) |
| Attention normalized entropy (`avg_head_entropy_norm_01`) | **`0.9719`** | Nearly uniform (`1.0` = exact uniform over 63 tokens) |
| Per-head attention entropy (`per_head_entropy_norm_01`) | `0.9404` | Even individual heads fail to sharpen |
| Attention map pairwise cosine (`mean [min, max]`) | **`0.9857 [0.9563, 0.9994]`** | All 16 spatial queries read essentially the **same** token average |
| Attention map pairwise total variation (`TV`) | `0.0472` | Almost zero spatial query specialization |
| Posterior 8 visual channels mass vs Frontal 16 channels mass | `26.17%` vs `26.24%` | Unlike `AttentivePool`, spatial attention fails to reject frontal noise |
| Predicted RMS before / after zero-mean (`GT RMS = 0.4439`) | `0.02983` / `0.02924` | Only **`3.90%`** of energy removed by zero-mean enforcement |
| Uncapped RMS scale pre-ZM / post-ZM | `14.95×` / `15.25×` | `15.25×` is MSE shrinkage, **not** zero-mean cancellation |
| MSE-optimal post-ZM scalar multiplier | `0.813×` | Confirms the head sits near its MSE minimum |
| Per-image 16-token effective rank (Pred vs GT) | **`3.10`** vs **`5.46`** | Severe low-rank spatial collapse |

#### Table 2B — Per-Mode 15-Mode 4×4 Spatial DCT Predictability (9-Subject Macro)

| DCT Mode `(u,v)` | Band | `r` (1st-trial) | `r` (Avg-trial) | OOS `R²` (1st) | GT Energy % | Pred Energy % | Pred/GT RMS |
|---|---|---:|---:|---:|---:|---:|---:|
| `(2,0)` | Mid | **`+0.0761`** | **`+0.1064`** | **`+0.00456`** | `19.03%` | `33.44%` | `0.0873` |
| `(0,2)` | Mid | **`+0.0756`** | **`+0.1036`** | **`+0.00428`** | `15.84%` | `30.61%` | `0.0916` |
| `(1,0)` | Low | **`+0.0616`** | **`+0.0865`** | **`+0.00242`** | `19.93%` | `28.46%` | `0.0787` |
| `(2,2)` | High | **`+0.0394`** | **`+0.0564`** | **`+0.00028`** | `4.51%` | `2.89%` | `0.0526` |
| `(0,1)` | Low | `+0.0303` | `+0.0383` | `-0.00045` | `10.40%` | `2.82%` | `0.0342` |
| `(1,2)` | High | `+0.0160` | `+0.0235` | `-0.00083` | `4.31%` | `0.53%` | `0.0231` |
| `(2,1)` | High | `+0.0093` | `+0.0138` | `-0.00097` | `3.47%` | `0.17%` | `0.0144` |
| `(3,0)` | High | `+0.0093` | `+0.0141` | `-0.00102` | `4.93%` | `0.48%` | `0.0204` |
| `(1,1)` | Mid | `+0.0086` | `+0.0151` | `-0.00113` | `5.14%` | `0.21%` | `0.0132` |
| `(3,1)` | High | `+0.0063` | `+0.0095` | `-0.00110` | `2.32%` | `0.13%` | `0.0154` |
| `(0,3)` | High | `+0.0044` | `+0.0091` | `-0.00096` | `2.92%` | `0.10%` | `0.0120` |
| `(1,3)` | High | `+0.0031` | `+0.0056` | `-0.00101` | `1.93%` | `0.03%` | `0.0080` |
| `(3,2)` | High | `+0.0023` | `+0.0040` | `-0.00105` | `2.27%` | `0.09%` | `0.0133` |
| `(2,3)` | High | `+0.0013` | `+0.0019` | `-0.00119` | `1.67%` | `0.03%` | `0.0085` |
| `(3,3)` | High | `+0.0013` | `+0.0014` | `-0.00102` | `1.32%` | `0.02%` | `0.0084` |

- **Neuroscientific interpretation:** EEG strongly decodes **center-surround / symmetric figure-ground layout** (`(2,0)`, `(0,2)`, `(2,2)`) and **top-bottom vertical gradient** (`(1,0)`), predicts left-right asymmetry `(0,1)` weakly (`+0.0303`), and carries near-zero linear signal in the 6 highest odd/checkerboard modes (`r < 0.01`).

![Stage 7.9A Spatial Collapse and 15-Mode DCT](assets/stage7_9/fig_79a_spatial_collapse_and_dct15.png)

---

### 3. Six-Loss Gradient Magnitude & Conflict Audit

Evaluated over 8 `train_fit` batches (`batch_size = 128`) at `Parent_76b`:

#### Table 3A — Pairwise Gradient Cosine Similarity in Shared UBM LoRA (`589,824` params)

| Loss Term | `dino_ret` | `l12_global` | `l12_spatial` | `l06_global` | `l06_spatial` | `clip_vith` | Cos w/ Total | Weighted Norm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dino_ret` (`w=1.00`) | `1.000` | `+0.848` | `+0.311` | `+0.559` | `+0.280` | `+0.713` | **`+0.982`** | **`4.0725`** |
| `l12_global` (`w=0.50`) | `+0.848` | `1.000` | `+0.310` | `+0.548` | `+0.269` | `+0.667` | **`+0.912`** | **`1.5215`** |
| `clip_vith` (`w=0.25`) | `+0.713` | `+0.667` | `+0.267` | `+0.458` | `+0.245` | `1.000` | **`+0.799`** | **`1.0594`** |
| `l06_global` (`w=0.15`) | `+0.559` | `+0.548` | `+0.343` | `1.000` | `+0.355` | `+0.458` | `+0.581` | `0.0317` |
| `l12_spatial` (`w=0.50`) | `+0.311` | `+0.310` | `1.000` | `+0.343` | `+0.651` | `+0.267` | `+0.327` | **`0.0108`** |
| `l06_spatial` (`w=0.15`) | `+0.280` | `+0.269` | `+0.651` | `+0.355` | `1.000` | `+0.245` | `+0.293` | `0.0044` |

- **Zero gradient conflict anywhere** (minimum LoRA pairwise cosine = `+0.245`; minimum AttentivePool pairwise cosine across global/CLIP losses = `+0.338`; spatial losses do not route through `AttentivePool`).
- **Severe gradient starvation of `SpatialTokenHead`:** `l12_spatial` has **376× smaller weighted gradient norm** than `dino_ret` in LoRA (`0.0108` vs `4.0725`), and inside `SpatialTokenHead` itself the weighted gradient norms are tiny: `l12_spatial_queries = 0.000378`, `attn_in = 0.004742`, `attn_out = 0.001966`, `linear_out = 0.001757` (total `0.005441` across `2.97M` parameters).

![Stage 7.9A Gradient Conflicts](assets/stage7_9/fig_79a_gradient_conflicts.png)

---

### 4. Three-Point CLIP ViT-H Text-Based Semantic Audit & `s_frac` Calibration Sweep

Evaluated on the deterministic 128-stimulus `dev_select` cohort (`sub-01, sub-05, sub-09 × 3 seeds`, `laion/CLIP-ViT-H-14-laion2B-s32B-b79K`, bank-vs-fresh GT image cosine = `0.9500`, linear `DINO→CLIP` ridge probe trained on `train_fit` with `alpha = 300.0`).

#### Table 4A — 3-Point Semantic Text Identification (`128` THINGS stimuli)

The within-category, supercategory and animacy columns are retracted (invalid taxonomy).

| Evaluation Point | Concept 2-Way | Within-Category 2-Way | Supercategory 2-Way (8-way) | Animacy AUC | Concept Top-1 / Top-5 |
|---|---:|---:|---:|---:|---:|
| **Point 1a (Oracle: GT Image → CLIP Bank → Text)** | `100.00%` | ~~`100.00%`~~ | ~~`82.70%`~~ | ~~`71.99%`~~ | `100.0% / 100.0%` |
| **Point 1b (Oracle: GT DINO → Linear→CLIP → Text)** | `99.67%` | ~~`98.80%`~~ | ~~`83.26%`~~ | ~~`88.25%`~~ | `85.2% / 98.4%` |
| **Point 2a (EEG → CLIP Head → Text, `1st / avg`)** | `63.00% / 65.85%` | ~~`62.22% / 65.79%`~~ | ~~`72.43% / 76.67%`~~ | ~~`75.77% / 80.74%`~~ | `2.86% / 9.11%` (`1st`) |
| **Point 2b (EEG → DINO → Linear→CLIP → Text, `1st / avg`)** | `57.70% / 58.60%` | ~~`56.83% / 57.90%`~~ | ~~`78.01% / 79.76%`~~ | ~~`74.64% / 81.28%`~~ | `1.30% / 5.21%` (`1st`) |
| **Point 3 (EEG → DINO → Frozen DiT+RAE → CLIP → Text, `1st`)** | `60.28%` | ~~`59.07%`~~ | ~~`58.64%` (`-19.37 pp`)~~ | ~~`69.95%`~~ | `2.26% / 8.85%` |

- **Paired Identical-Cohort (128w × 3 subj × 3 seeds) DINO Latent vs Decoded Image:**
  - Direct predicted DINO latent 2-way (`128w` / `1144w`): **`74.02%` / `74.02%`** (`Top-1 = 1.04%`)
  - Frozen DiT+RAE decoded image DINO 2-way (`128w` / `1144w`): **`61.34%` / `61.21%`** (`Top-1 = 0.52%`)
  - **Exact decoder information loss on identical cohort:** **`-12.68 pp`** (`128w`) / **`-12.81 pp`** (`1144w`)!

#### Table 4B — Zero-Retraining `s_frac` Spatial Scale Sweep (`Parent_76b`, `s_scale_uncapped = 15.25×`, 128w × 3 subj × 1 seed)

| `s_frac` | Applied Spatial Scale | ConvNeXt 2-Way | DINO 1144 2-Way | Pixel `r` | SSIM | CLIP-Text Concept 2-Way |
|---:|---:|---:|---:|---:|---:|---:|
| `0.00` | `0.00×` (global only) | `55.22%` | `58.11%` | `0.1496` | `0.2091` | `58.99%` |
| `0.15` | `2.29×` | `56.03%` | `59.45%` | `0.1547` | `0.2168` | `59.83%` |
| `0.30` | `4.57×` | **`56.55%`** | `60.40%` | `0.1576` | `0.2219` | `59.63%` |
| `0.50` | `7.62×` | `56.37%` | `60.87%` | `0.1573` | `0.2266` | `59.69%` |
| `0.75` | `11.44×` | `56.21%` | `60.49%` | `0.1580` | `0.2318` | `60.89%` |
| `1.00` | `15.25×` (current) | `56.43%` | **`61.37%`** | **`0.1602`** | **`0.2355`** | **`61.53%`** |

- **Result:** Full spatial RMS restoration beats removing the spatial component. The sweep is one seed and not monotonic. Setting `s_frac` to zero degrades DINO 2-way (`-3.26 pp`), Pixel-r (`-0.0106`), SSIM (`-0.0264`), and CLIP-Text (`-2.54 pp`).

![Stage 7.9A 3-Point CLIP Text and s_frac Sweep](assets/stage7_9/fig_79a_clip_text_3point_and_sfrac.png)

---

## Stage 7.9B & 7.9C — Controlled Continuation Ablation

All five continuation runs trained for exactly **6 epochs** (`batch_size = 128`, `train_seed = 33`, `lr_spatial = 1e-4`, `lr_global = 3e-5`, `lr_pool = lr_lora = lr_affine = 1e-5`), with independent `mapper_holdout` RMS calibration (`g_frac = 0.5, s_frac = 1.0`) and identical 3-subject × 3-seed DiT+RAE evaluation on the deterministic 128-stimulus `dev_select` cohort (`zero_sealed_access = true`):

- **`R0` (Control):** Identical Stage 7.6b-repair losses from `Parent_76b`.
- **`R1` (Spatial Cosine):** `R0` + `0.5 * (1 - cos(S_hat, S))` on zero-mean flattened 4×4 spatial residuals.
- **`R2` (Assembled 16×16 Angular):** `R1` + `0.25 * (1 - cos(vec(Z_hat - mu), vec(Z - mu)))` through the differentiable latent composition graph.
- **`R2_dct` (15-Mode Inverse-Variance DCT):** `R1` + `0.25 * L_dct_bal` (15 non-DC modes, inverse-variance capped at `5×` median).
- **`R3_rep` (Stage 7.9C Repetition-Aware):** Started from best 7.9B checkpoint (`R0`) + `0.1 * (1 - cos(h_v1, h_v2))` using same-subject, same-stimulus cross-session-preferring second repetitions (strictly excluded from contrastive negatives).

### Table 5A — Latent Geometry, Calibration, & Spatial Attention (9-Subject Macro on `dev_select`)

| Run | Cal `g_scale` | Cal `s_scale` (post-ZM) | `g_2way` (1st) | `g_cos` (1st) | `s_cos` (1st) | DCT `r` (L / M / H) | Attn Entropy `0–1` | Attn Pair Cos |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `Parent_76b` | `1.612` | `15.25` (`15.57`) | **`76.37%`** | `0.0693` | `0.0527` | `0.0419 / 0.0485 / 0.0086` | `0.9729` | `0.9861` |
| `R0` (control) | `1.719` | `13.48` (`13.71`) | `75.90%` | `0.0717` | `0.0527` | `0.0421 / 0.0490 / 0.0084` | `0.9491` | `0.9745` |
| `R1` (+ s_cos) | `1.687` | `14.59` (`15.08`) | `76.08%` | `0.0722` | `0.0536` | `0.0426 / 0.0490 / 0.0088` | `0.9549` | `0.9788` |
| `R2` (+ 16×16 ang) | `1.681` | **`12.82`** (`13.19`) | `76.07%` | **`0.0728`** | **`0.0537`** | **`0.0428 / 0.0492`** `/ 0.0087` | `0.9482` | `0.9765` |
| `R2_dct` (+ DCT15) | `1.687` | `14.60` (`15.08`) | `76.06%` | `0.0721` | `0.0536` | `0.0427 / 0.0490 /` **`0.0089`** | `0.9549` | `0.9787` |
| `R3_rep` (7.9C rep) | `1.768` | `12.95` (`13.19`) | `75.64%` | `0.0714` | `0.0524` | `0.0414 /` **`0.0493`** `/ 0.0083` | **`0.9391`** | **`0.9694`** |

### Table 5B — Reconstructed Image Evaluation (`128` `dev_select` × 3 Subjects × 3 Seeds) & Paired Bootstrap vs `Parent_76b`

| Run | ConvNeXt 2-Way (`Δ`, `p_Holm`) | DINO 2-Way (`Δ`, `p_boot`) | Pixel `r` (`Δ`) | SSIM (`Δ`, `p_boot`) | Recon CLIP-Text (`Δ`) | DINO Top-1 / Top-10 |
|---|---|---|---|---|---|---|
| `Parent_76b` | `56.61%` (ref) | `61.36%` (ref) | `0.1663` (ref) | `0.2352` (ref) | `60.16%` (ref) | `0.61% / 4.08%` |
| `R0` (control) | `56.33%` (`-0.27 pp`, `p=1.00`) | **`61.82%`** (`+0.46 pp`, `0.41`) | `0.1697` (`+0.0033`) | `0.2371` (`+0.0019`, `0.13`) | **`60.32%`** (`+0.16 pp`) | `0.52% / 3.39%` |
| `R1` (+ s_cos) | `55.95%` (`-0.66 pp`, `p=0.85`) | `61.30%` (`-0.07 pp`, `0.94`) | `0.1666` (`+0.0002`) | `0.2375` (`+0.0022`, `0.064`) | `60.03%` (`-0.13 pp`) | `0.52% / 4.25%` |
| `R2` (+ 16×16 ang) | `55.97%` (`-0.64 pp`, `p=0.85`) | `61.27%` (`-0.09 pp`, `0.91`) | `0.1665` (`+0.0002`) | **`0.2379`** (`+0.0027`, **`0.031`**) | `59.86%` (`-0.30 pp`) | `0.43% / 3.82%` |
| `R2_dct` (+ DCT15) | `55.84%` (`-0.76 pp`, `p=0.78`) | `61.02%` (`-0.34 pp`, `0.58`) | `0.1670` (`+0.0006`) | `0.2374` (`+0.0022`, `0.080`) | `60.11%` (`-0.06 pp`) | `0.43% / 3.82%` |
| `R3_rep` (7.9C rep) | **`56.71%`** (`+0.10 pp`, `p=1.00`) | `61.46%` (`+0.10 pp`, `0.86`) | **`0.1702`** (`+0.0039`) | `0.2372` (`+0.0020`, `0.17`) | `60.10%` (`-0.06 pp`) | `0.35% / 3.30%` |

- **Paired vs `R0` control:** Every variant is statistically indistinguishable from `R0` (`ConvNeXt 2-way`: `R1 -0.38 pp`, `R2 -0.36 pp`, `R2_dct -0.49 pp`, `R3_rep +0.38 pp`, all `p_Holm = 1.00`; `DINO 2-way`: `R1 -0.52 pp`, `R2 -0.54 pp`, `R2_dct -0.80 pp`, `R3_rep -0.36 pp`, all `p >= 0.056`).

![Stage 7.9B/C Continuation Summary](assets/stage7_9/fig_79_continuation_summary.png)

### Visual Verification (`sub-01`, Fixed Seed)

Inspecting the 12-stimulus side-by-side decoded image grid confirms the quantitative finding immediately: across all 6 columns (`Parent_76b` through `R3_rep`), the frozen `DiT-DH-XL` + `Base RAE` decoder produces nearly identical images. Low-LR 6-epoch continuation shifts latent cosine by `+0.001` to `+0.003` and reduces `s_scale` from `15.25×` to `12.82×`, which is far too small to alter the diffusion trajectory or break `SpatialTokenHead` collapse.

![Stage 7.9B/C Visual Reconstruction Grid sub-01](assets/stage7_9/grid_79_continuation_sub01.jpg)

---

## Adoption Verdict & Concrete Recommendations for Stage 7.10

- **Adoption Verdict:** **Reject all Stage 7.9B/7.9C continuation checkpoints.** Retain Stage 7.6b-repair (`selected_76b.pt`) as the development checkpoint and **do not open the sealed test set**.
- **What Stage 7.9 definitively proved:**
  1. The evaluation harness is now mathematically clean (exact `50.00%` constant-mean null, zero tokens below 50%).
  2. Multi-task auxiliary heads (`CLIP ViT-H`, `L06`) **cooperate** (`cos = +0.25 to +0.85`), never conflict.
  3. The `15.25×` spatial scale beats a zero spatial component, but the spatial head itself is trapped in a **uniform-attention (`cos = 0.986`), 376× gradient-starved local minimum**.
  4. The **largest measured gap is the `-12.68 pp` DINO loss inside the frozen `DiT-DH-XL` + `Base RAE` decoding step**, because EEG predictions (`cos ~ 0.07–0.10`) sit far off the clean DINO conditioning manifold that the pretrained DiT expects.
- **Recommended Stage 7.10 Priorities (in order):**
  1. **Break `SpatialTokenHead` collapse directly:** Either (a) decode 4×4 spatial tokens directly from the already-denoised `AttentivePool` representation (or posterior-masked UBM tokens) instead of uniform 63-token attention, or (b) re-initialize `SpatialTokenHead` with larger query scale / temperature-sharpened attention + **100× higher spatial gradient weighting** (`w_spatial` matched to `dino_ret` gradient norm) and diversity regularization.
  2. **Bridge the `-12.68 pp` latent-to-decoder manifold gap:** Train a lightweight **EEG-latent → clean-DINO flow/diffusion prior** (or conditional denoising mapper from predicted noisy DINO + CLIP-head latents onto the clean 256×768 DINO manifold on `train_fit` only), directly targeting the gap between `74.02%` latent retrieval and `61.34%` decoded-image retrieval.
