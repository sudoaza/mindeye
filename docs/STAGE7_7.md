# Stage 7.7 — DINO Representation Fidelity & Generative Conditioning Audit

**Branch:** `dev/ubm-minimal` (diagnostic audit strictly anchored to locked Stage 7.6b-repair C2 epoch 04 and locked Stage 7.2 baseline at commit `61997bc`)  
**Policy compliance:** Zero neural network training, zero LoRA updates, zero decoder fine-tuning, zero CLIP-based generation, zero JEPA / 3×3 spatial changes, zero checkpoint reselection, **zero sealed cohort access** (`sealed_512c` and `sealed_512d` verified disjoint).

---

## Executive Summary & Ranked Bottleneck Diagnosis

Stage 7.7 audited why Stage 7.6b-repair C2 epoch 04 substantially improved `DINO_L12` representation diversity, retrieval accuracy (`0.764` first-trial / `0.850` avg 2-way; median rank `179.6` / `94.8`), and spatial sensitivity (`pos_2way = 0.770` / `0.854`), yet did not break past the locked Stage 7.2 reconstruction baseline (`56.91%` vs `57.04%` ConvNeXt 2-way on the stratified `dev_select`-128 cohort, $\Delta = -0.13\text{ pp}$, $p=0.898$).

Every single one of the four candidate bottlenecks was tested quantitatively across Phase A (pure CPU representation audit across all 9 training subjects and 41,506 `dev_select` repetitions) and Phase B (20,352 unique frozen `DiT-DH-XL` + Base RAE decodes across 128 stratified `dev_select` stimuli × 3 subjects × 3 seeds).

### Ranked Bottlenecks (Supported by Measured Evidence)

1. **Rank #1 (Dominant Bottleneck): Insufficient `DINO_L12` directional accuracy & signal-to-noise ratio — EEG predictions sit deep inside the flat low-cosine floor of the frozen decoder.**
   - **98.9% of single-trial predicted `DINO_L12` energy is orthogonal to the ground-truth vector** (`global_parallel_energy_fraction = 0.0107`, mean signed cosine `0.0693`, median angular error `86.07°`, negative-cosine frequency `14.6%`). Even after 4-repetition averaging, **98.3%** of energy remains orthogonal (`parallel_energy = 0.0172`, cosine `0.1007`, angle `84.32°`).
   - **Trial-to-trial EEG noise accounts for 74.0% of single-trial `DINO_L12` variance** (`single_trial_reliability = 0.2599`). The apparent raw first-trial effective rank (`42.4` → `20.7` avg) collapses to **`5.44` cross-validated reproducible effective dimensions** (`participation_ratio_cv = 2.90`; `4.0` eigenvalues above the 95th-percentile stimulus-shuffled null). While direct `DINO_L12` more than *doubled* reproducible dimensionality over Stage 7.2 ridge (`eff_cv = 2.21`, `2.0` above null), `95.6%` of reproducible variance still sits in the first 10 dimensions, and higher-order dimensions carry negative out-of-sample $R^2$ (`-0.0544` at $K=768$).
   - **Experiment B2 (controlled oracle degradation) delivers the smoking gun:** Supplying the frozen `DiT-DH-XL` + RAE decoder with *ground-truth* `DINO_L12` vectors degraded to EEG-equivalent cosine (`0.07` global / `0.05` spatial) yields only **`50.31%`** ConvNeXt 2-way (`B2-05`, GT norm), **`51.63%`** (`B2-09`, empirical EEG norm + isotropic noise), and **`50.61%`** (`B2-10`, empirical EEG norm + covariance-matched residual noise) — **worse than real EEG (`B1-00 = 56.91%`, $p=0.0002$)**!
   - The frozen decoder exhibits a sharp response cliff between cosine `0.15` and `0.50`:
     - `cos = 0.07/0.05` (`B2-05`) → **`50.31%`**
     - `cos = 0.10` (`B2-04`) → **`54.89%`**
     - `cos = 0.15` (`B2-03`) → **`58.58%`**
     - `cos = 0.25` (`B2-02`) → **`63.10%`**
     - `cos = 0.50` (`B2-01`) → **`89.72%`**
     - `cos = 1.00` (`B2-00`) → **`98.30%`**
     - Interpolated cosine thresholds to reach **60% / 65% / 70% / 75%** ConvNeXt 2-way under isotropic GT-norm conditioning: **`~0.18 / ~0.27 / ~0.31 / ~0.36`** (a **2.6×–5.2×** increase over current single-trial cosine `0.069`).

2. **Rank #2 (Major Co-Bottleneck): Both global semantics and spatial residuals severely under-deliver, with global semantics carrying slightly larger semantic leverage and the current 4×4 spatial head being 81–90% redundant with global predictions.**
   - **Experiment B3 (oracle component substitution):** Replacing *only* predicted global with GT global (`B3-01`) jumps ConvNeXt 2-way from `56.91%` → **`89.70%`** (`+32.79 pp`, `d12_rank: 402.1 → 1.4`); replacing *only* predicted spatial with GT spatial (`B3-02`) jumps to **`85.06%`** (`+28.15 pp`, `pixel_r: +0.167 → +0.416`, `d12_rank → 2.6`). Crucially, **pure single-component oracles beat hybrids** (`B3-04` GT global + zero spatial = **`91.02%`** vs `B3-01 = 89.70%`; `B3-05` zero global + GT spatial = **`89.17%`** vs `B3-02 = 85.06%`), proving that each noisy predicted component actively degrades the frozen decoder when paired with an accurate counterpart.
   - **Spatial conditional independence (§5.1) & 2D DCT (§5.2):** **81.5%** of single-trial (`90.4%` averaged) predicted spatial variance is linearly predictable from the global prediction `G` alone (`R²(G→S) = 0.8146` / `0.9037`). After cross-fitted global residualization, spatial cosine collapses from `0.0520 → 0.0084` (`-83.8%`), position 2-way drops from `0.7696 → 0.5498` (still weakly >0.50, with residual single-trial ICC `0.031`), and incremental held-out $R^2$ is just `+0.00010`. **92.5%** of predicted spatial energy sits in just **3 coarse center-vs-border / top-vs-bottom DCT modes** — `(2,0)=33.4%`, `(0,2)=30.6%`, `(1,0)=28.5%` — while 10 higher-frequency/asymmetric modes carry `<0.6%` energy and zero alignment.

3. **Rank #3 (Secondary / Mild): Uncalibrated high-frequency variance & spatial outlier tails — NOT fixed by scalar amplitude retuning alone.**
   - **Calibration audit (§6):** Locked recomposition (`recomp_max_abs_diff = 0.00e+00`) is bug-free, target positional means are added exactly once, and `stat.pt` does not alter relative amplitudes (`rae_already_dit_normalized = True`). However, `global_fraction=0.50` paired with `spatial_fraction=1.00` inflates the post-upsample spatial-to-global energy ratio to **`1.450`** vs GT **`0.338`** (`4.29×` spatial-heavy), and **`13.70%`** of locked spatial predictions exceed the `train_fit` GT P99 norm (`63.41`).
   - **Experiment B1 (amplitude & clipping sweep):** Despite this energy mismatch, **no scalar calibration tweak rescues reconstruction**. Reducing spatial amplitude (`B1-01/02/03`) *monotonically hurts* ConvNeXt 2-way (`56.91% → 55.92% → 55.67% → 55.32%`), SSIM (`0.235 → 0.209`), and DINO rank (`402 → 456`) because the spatial head's coarse foreground/background contrast actually helps DiT's layout; increasing global amplitude (`B1-04/05/07`) locks DiT harder into wrong semantic basins (`seed_cn: 0.646 → 0.756`, `c2w` drops to `55.1–55.8%`). Direction-preserving P95 spatial clipping (`B1-06`) yields `+0.08 pp` (`56.99%`, CI `[-0.10, +0.29]`, Holm $p=0.436$) — clean outlier hygiene, not a breakthrough.

4. **Rank #4 (Ruled Out as Primary Bottleneck): Linear coordinate/basis misalignment or structured residual error sabotage.**
   - **Representation geometry (§4.3):** 5-fold cross-fitted orthogonal Procrustes *degrades* `DINO_L12` retrieval (`2-way: 0.764 → 0.690` first, `0.850 → 0.771` avg), and cross-fitted diagonal calibration does not beat raw (`0.758` / `0.838`). Predictions are already in the right coordinate basis (only a global shrinkage factor $\alpha_{\text{LS}} = 0.229$ first / `0.488` avg repairs negative $R^2$ from `-0.0544 → +0.0041`).
   - **Structured error test (`B2-09` & `B2-10` vs `B1-00`):** Real EEG (`56.91%`) significantly *outperforms* both isotropic (`51.63%`, $-5.28\text{ pp}$) and covariance-matched (`50.61%`, $-6.30\text{ pp}$) synthetic noise at identical empirical cosines and norms. Structured prediction errors are **not** holding back otherwise decodable cosine-0.07 vectors; rather, EEG's concentration of signal in top semantic/layout modes gives it a `+5.3–6.6 pp` edge over isotropic cosine-0.07 noise.

---

## §2. Persisted Artifact Integrity & Zero-Sealed Verification

All Phase A and Phase B analyses loaded persisted representations exclusively from `/workspace/things-eeg2/stage7_6b_repair/dev_representations/` on RunPod volume `jbezk2z5k3` (zero UBM EEG inference re-executed).

- **Cohort:** `dev_select`, `1,144` stimuli × `9` training subjects (`sub-01..sub-09`), `41,506` total repetition rows (`10,296` first-trial rows; unequal repetition counts `3–6` per stimulus, harmonic mean $\bar n_{\text{harm}} = 3.99\text{–}4.04$).
- **Zero sealed access verified:** `sel_ids_digest = f1810e5650dd...`, strictly disjoint from `sealed_512c` (`512` IDs, 0 overlap) and `sealed_512d` (`512` IDs, 0 overlap).
- **Exact SHA-256 verification passed:**
  - `manifest.json`: `45df7db2a72e6017...`
  - `stage72_dev_predictions.safetensors` (`467 MB`): `277fcdf8b0e75639...`
  - `stage76b_repair_dev_predictions.safetensors` (`2.4 GB`): `1bcd1b41ed7f1b57...`
  - `stage76b_repair_ubm_tokens_first_trial.safetensors` (`951 MB`): `9754203f58261c05...`
  - `dev_targets_and_stats.safetensors` (`65 MB`): `f39e3c9a5fccb850...` (`max|mu_l12_tr diff| = 0.00e+00` against `train_fit` GT bank, `n = 9,150`).
- **Principal tensor shapes verified:** `shared_pooled [41506, 768]`, `pred_dino_l12 [41506, 768]`, `pred_dino_l12_spatial_4x4 [41506, 16, 768]`, `pred_dino_l06 [41506, 768]`, `pred_clip_vith [41506, 1024]`, `ubm_tokens_pre_pool [10296, 63, 768]`.
- **Session metadata check:** `session_metadata_available = False` (no per-repetition recording-session IDs were persisted in the THINGS-EEG2 neuro cache JSONs; cross-repetition reliability is computed across all unequal-count stimulus repetitions).

---

## §3. Phase A — Repetition Reliability & Reproducible Dimensionality

Unbalanced random-effects ANOVA ($x_{i,r} = \mu + s_i + \epsilon_{i,r}$, Searle 1971) and 100-split cross-repetition symmetric covariance ($C_{\text{signal}} = \frac{1}{2}[\operatorname{Cov}(X_A, X_B) + \operatorname{Cov}(X_B, X_A)]$) with 5-fold cross-validated eigenspectra and 20 stimulus-shuffled null permutations, macro-averaged across all 9 training subjects:

| Representation | Total Var | Noise Var | Reprod. Signal Var | Naive Avg Var | Single-Trial Rel (ICC) | Avg-Trial Rel | Split-Half Cos | Split-Half 2-Way | Pos / Neg Eig Mass | Eff Rank (Raw Pos) | **Eff Rank (5-Fold CV)** | PR (CV) | Eigs > Null P95 | CV Var Top 10 / 32 / 64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Stage 7.2 pooled (`UBM_L12`) | 206.17 | 155.10 | 51.11 | 89.70 | 0.2455 | 0.5632 | 0.3568 | 0.8595 | 54.84 / 3.71 | 8.92 | **6.06** | 3.29 | 4.1 | 94.9 / 99.0 / 99.7% |
| 2. Stage 7.2 `DINO_L06` | 0.42 | 0.26 | 0.16 | 0.22 | 0.3820 | 0.7102 | 0.4806 | 0.8318 | 0.16 / 0.00 | 3.85 | **3.47** | 2.13 | 3.0 | 98.7 / 99.8 / 99.9% |
| 3. Stage 7.2 ridge `DINO_L12` | 2.29 | 1.07 | 1.22 | 1.49 | **0.5261** | **0.8152** | **0.5904** | 0.8128 | 1.22 / 0.00 | 2.21 | **2.21** | 1.54 | 2.0 | 99.9 / 100 / 100% |
| 4. Stage 7.6b pooled (`UBM_L12`) | 216.89 | 166.04 | 50.88 | 92.20 | 0.2328 | 0.5463 | 0.3417 | 0.8593 | 55.16 / 4.26 | 9.50 | **6.19** | 3.21 | 4.1 | 94.4 / 98.9 / 99.6% |
| 5. **Stage 7.6b direct `DINO_L12`** | 28.12 | 20.76 | 7.37 | 12.53 | **0.2599** | **0.5819** | **0.3682** | **0.8530** | 7.82 / 0.45 | 7.63 | **5.44** | **2.90** | **4.0** | 95.6 / 99.2 / 99.7% |
| 6. Stage 7.6b `DINO_L06` | 0.30 | 0.15 | 0.15 | 0.18 | 0.4836 | 0.7881 | 0.5448 | 0.8077 | 0.15 / 0.00 | 2.33 | **2.24** | 1.50 | 1.9 | 99.6 / 100 / 100% |
| 7. Stage 7.6b `CLIP_ViT_H` | 0.99 | 0.56 | 0.44 | 0.57 | 0.4337 | 0.7524 | 0.5280 | 0.8352 | 0.44 / 0.00 | 3.42 | **3.28** | 2.08 | 3.0 | 99.0 / 99.9 / 100% |
| 8. Stage 7.6b `DINO_L12` spatial res (`12,288`-d) | 9.97 | 6.41 | 3.57 | 5.16 | 0.3551 | 0.6870 | 0.4534 | 0.8055 | 3.64 / 0.07 | 4.18 | **3.63** | 2.33 | 3.4 | 98.7 / 99.8 / 99.9% |

*(Shuffled null controls across all 8 representations sit tightly at `split_cos = 0.001–0.004` and `split_2way = 0.5005–0.5009`, confirming zero leakage; finite-sample null positive spectra reach `null_eff_rank = 45.5` for direct `DINO_L12`, demonstrating why cross-validated spectra and null thresholds are essential.)*

### Per-Subject Reliability for Stage 7.6b-repair Direct `DINO_L12`

| Subject | $N_{\text{obs}}$ | $\bar n_{\text{harm}}$ | Single-Trial ICC | Avg-Trial Rel | Split-Half Cos | Split-Half 2-Way | Eff Rank (Raw Pos) | Eff Rank (CV) | Eigs > Null P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sub-01` | 4,585 | 3.99 | 0.2375 | 0.5543 | 0.3381 | 0.8357 | 7.61 | 5.15 | 5 |
| `sub-02` | 4,600 | 4.00 | 0.2350 | 0.5517 | 0.3347 | 0.8294 | 7.03 | 4.75 | 3 |
| `sub-03` | 4,606 | 4.02 | 0.2533 | 0.5767 | 0.3628 | 0.8584 | 8.31 | 5.97 | 4 |
| `sub-04` | 4,592 | 4.00 | 0.2279 | 0.5412 | 0.3340 | 0.8422 | 8.95 | 6.24 | 4 |
| `sub-05` | 4,629 | 4.04 | 0.2191 | 0.5311 | 0.3240 | 0.8277 | 7.71 | 5.00 | 3 |
| `sub-06` | 4,623 | 4.03 | 0.3155 | 0.6502 | 0.4304 | 0.8809 | 6.69 | 5.19 | 4 |
| `sub-07` | 4,630 | 4.04 | 0.3044 | 0.6385 | 0.4169 | 0.8769 | 6.83 | 5.21 | 4 |
| `sub-08` | 4,631 | 4.04 | **0.3264** | **0.6618** | **0.4517** | **0.9027** | 7.86 | **6.35** | 5 |
| `sub-09` | 4,610 | 4.02 | 0.2201 | 0.5317 | 0.3217 | 0.8230 | 7.68 | 5.11 | 4 |
| **9-Subj Macro** | **4,612** | **4.02** | **0.2599** | **0.5819** | **0.3682** | **0.8530** | **7.63** | **5.44** | **4.0** |

**§3 Conclusion:** The drop in raw effective rank of direct `DINO_L12` from `42.4` (first-trial) to `20.7` (averaged) is **overwhelmingly trial-dependent EEG noise** (`74.0%` of single-trial variance is non-reproducible within-stimulus noise, and the naive average variance `12.53` still overestimates true reproducible signal variance `7.37` by `70%`). **However, direct `DINO_L12` genuinely recovered `2.5×` more reproducible stimulus-specific dimensionality than Stage 7.2 ridge** (`eff_cv = 5.44` vs `2.21`, `n > null = 4.0` vs `2.0`, split-half 2-way `0.8530` vs `0.8128`), transferring nearly the entire reproducible subspace of the shared `UBM_L12` pooled representation (`eff_cv = 6.19`) into `DINO_L12`.

---

## §4. Phase A — `DINO_L12` Target Alignment, Directional & Geometry Audit

### §4.1 Ground-Truth `train_fit` PCA Subspace Alignment (`K = 8..768`)

PCA was fit strictly on `train_fit` ground-truth `DINO_L12` (`n = 9,150`). Cumulative GT variance captured: `K=8: 10.8%`, `K=16: 16.8%`, `K=32: 25.7%`, `K=64: 38.4%`, `K=128: 55.7%`, `K=256: 76.2%`, `K=512: 94.5%`, `K=768: 100%`.

![Stage 7.7 §4.1 — DINO_L12 Ground-Truth PCA Subspace Alignment](assets/stage7_7/fig_pca_alignment_curves.png)

| Mode & Model | $K$ | Mean PC $r$ | GT-Var Weighted $r$ | Pred/GT Var Ratio | OOS $R^2$ | Subspace Cos | 2-Way Acc | Top-1 | Top-5 | Top-10 | Median Rank | Single-Trial Rel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **7.2 Ridge (first)** | 8 | 0.2025 | 0.2277 | 0.0441 | +0.0577 | 0.2214 | 0.6615 | 0.37% | 1.47% | 2.60% | 320.6 | 0.5727 |
| | 32 | 0.1222 | 0.1549 | 0.0250 | +0.0304 | 0.1680 | 0.7004 | 0.32% | 1.91% | 3.58% | 273.9 | 0.5514 |
| | 128 | 0.0637 | 0.0978 | 0.0135 | +0.0148 | 0.1196 | 0.7170 | 0.48% | 2.03% | 4.19% | 251.6 | 0.5374 |
| | 768 | 0.0198 | 0.0589 | 0.0078 | +0.0070 | **0.0855** | 0.7220 | 0.51% | 2.26% | 4.22% | 248.1 | 0.5261 |
| **7.6b Direct (first)** | 8 | **0.2153** | **0.2406** | 0.1430 | +0.0427 | **0.2332** | **0.6727** | 0.43% | 1.48% | 2.89% | 297.0 | 0.4170 |
| | 16 | 0.1792 | 0.2053 | 0.1493 | +0.0106 | 0.2024 | 0.7051 | 0.54% | 2.19% | 3.93% | 253.6 | 0.4133 |
| | 32 | 0.1327 | 0.1660 | 0.1305 | **-0.0082** | 0.1685 | 0.7240 | 0.56% | 2.43% | 4.62% | 234.1 | 0.3811 |
| | 64 | 0.0962 | 0.1321 | 0.1132 | -0.0208 | 0.1383 | 0.7377 | 0.62% | 2.78% | 5.30% | 214.1 | 0.3574 |
| | 128 | 0.0684 | 0.1044 | 0.1014 | -0.0315 | 0.1120 | 0.7502 | 0.79% | 3.77% | 6.30% | 200.7 | 0.3334 |
| | 256 | 0.0474 | 0.0830 | 0.0936 | -0.0400 | 0.0906 | 0.7580 | 1.03% | 4.00% | 6.83% | 189.9 | 0.3067 |
| | 512 | 0.0303 | 0.0684 | 0.0913 | -0.0485 | 0.0749 | 0.7627 | 1.04% | 4.02% | 6.97% | 180.5 | 0.2767 |
| | 768 | **0.0226** | **0.0643** | 0.0942 | **-0.0544** | 0.0693 | **0.7637** | **1.04%** | **4.00%** | **7.02%** | **179.6** | 0.2599 |
| **7.2 Ridge (avg)** | 8 | 0.2504 | 0.2795 | 0.0294 | +0.0695 | 0.2708 | 0.6971 | 0.32% | 1.60% | 2.87% | 275.6 | — |
| | 768 | 0.0261 | 0.0755 | 0.0050 | +0.0095 | **0.1053** | 0.7716 | 0.61% | 2.71% | 5.03% | 195.1 | — |
| **7.6b Direct (avg)** | 8 | **0.2866** | **0.3159** | 0.0799 | **+0.1012** | **0.3090** | **0.7254** | 0.43% | 1.97% | 3.59% | 225.2 | — |
| | 32 | 0.1845 | 0.2252 | 0.0694 | +0.0511 | 0.2292 | 0.7962 | 0.88% | 4.00% | 7.26% | 147.6 | — |
| | 128 | 0.0989 | 0.1453 | 0.0505 | +0.0189 | 0.1566 | 0.8317 | 1.50% | 5.86% | 10.23% | 113.7 | — |
| | 768 | **0.0343** | **0.0906** | 0.0418 | **-0.0022** | 0.1007 | **0.8495** | **1.92%** | **7.47%** | **12.40%** | **94.8** | — |

**Key §4.1 insight:** Stage 7.6b-repair genuinely beats Stage 7.2 ridge in *every* PCA band on Pearson $r$ and pairwise 2-way (`+4.17 pp` first, `+7.79 pp` avg at $K=768$), with retrieval continuing to climb all the way to $K=512$. **However, direct `DINO_L12` injects `12×` more variance into weakly correlated high-index PCs (`vr = 0.0942` vs `0.0078` at $K=768$)**, driving single-trial reliability down from `0.417` ($K=8$) to `0.260` ($K=768$), flipping OOS $R^2$ negative past $K=16$ (`-0.0544`), and dragging full-space cosine *below* Stage 7.2 ridge (`0.0693` vs `0.0855`)!

### §4.2 Directional Alignment ($p = p_\parallel + p_\perp$) & §4.3 Representation Geometry

| Model & Mode | Signed Cos (Mean / P10 / P50 / P90) | Neg Cos Freq | Parallel Energy $\|p_\parallel\|^2/\|p\|^2$ | Orthogonal Energy | Median Angle | Corr($\|p\|$, Cos) | Corr(Angle, Rank) | Linear CKA | RSM $r$ | PDist $r$ | Raw 2-Way | CV Procrustes 2-Way | CV Diag Shrunk 2-Way | CV Scalar $R^2$ ($\alpha$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 7.2 Ridge (first) | 0.0855 (-0.039 / 0.080 / 0.221) | 19.6% | 2.25% | 97.75% | 85.40° | +0.307 | +0.984 | 0.1001 | 0.0851 | 0.0721 | 0.7220 | 0.6837 | 0.7172 | +0.0070 (0.993) |
| 7.2 Ridge (avg) | 0.1053 (-0.013 / 0.097 / 0.236) | 12.9% | 2.72% | 97.28% | 84.41° | +0.350 | +0.978 | 0.1256 | 0.1169 | 0.0974 | 0.7716 | 0.7372 | 0.7699 | +0.0108 (1.496) |
| **7.6b Direct (first)** | **0.0693** (-0.014 / 0.069 / 0.156) | **14.6%** | **1.07%** | **98.93%** | **86.07°** | **+0.363** | **+0.984** | **0.1301** | 0.0881 | 0.0700 | **0.7637** | **0.6897** | **0.7582** | +0.0041 (0.228) |
| **7.6b Direct (avg)** | **0.1007** (+0.019 / 0.099 / 0.185) | **5.8%** | **1.72%** | **98.28%** | **84.32°** | **+0.436** | **+0.967** | **0.1520** | **0.1306** | **0.1087** | **0.8495** | **0.7713** | **0.8384** | +0.0096 (0.489) |

**Key §4.2–§4.3 insights:**
- **Not a coordinate-rotation problem:** Cross-fitted orthogonal Procrustes hurts substantially (`-7.4 pp` first, `-7.8 pp` avg), and cross-fitted diagonal calibration never beats raw (`0.7582` vs `0.7637`).
- **Prediction norm correlates positively with true target cosine** (`r = +0.363` first, `+0.436` avg) — larger-norm EEG predictions are systematically *more* accurate, confirming we must never unit-normalize every prediction to a fixed norm.
- **Angular error governs retrieval rank almost monotonically** (Spearman $\rho = +0.984$), yet at median angle `86.1°`, `98.93%` of prediction norm points orthogonally to the ground-truth latent.

---

## §5. Phase A — Spatial Information Independence & 2D DCT Frequency Audit

### §5.1 Global-Residualized Spatial Independence (5-Fold Stimulus-Disjoint Cross-Fitting)

| Mode | $R^2(G \to S)$ | $R^2(G \to Y)$ | Raw Spatial Cos | **Indep Spatial Cos** | Raw Pos 2-Way | **Indep Pos 2-Way** | Raw Img 2-Way | **Indep Img 2-Way** | Incremental $\Delta R^2$ ($G+S$ vs $G$) | Residual Single-Trial ICC | Residual Avg Rel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **First trial** | **0.8146** | -0.0006 | 0.0520 | **0.0084** (-83.8%) | 0.7696 | **0.5498** | 0.7063 | **0.5382** | **+0.00010** | 0.0310 | 0.1135 |
| **Averaged** | **0.9037** | +0.0019 | 0.0722 | **0.0122** (-83.1%) | 0.8542 | **0.5767** | 0.7735 | **0.5603** | **+0.00017** | — | — |

**Conclusion:** **81.5% (first-trial) to 90.4% (averaged) of the predicted 4×4 spatial head variance is linearly redundant with the predicted global `DINO_L12` vector.** Removing global-predictable spatial variance removes `83–84%` of spatial cosine alignment. A genuine, statistically above-chance independent spatial signal *does* survive (`indep_pos_2way = 0.5498` first / `0.5767` avg; `indep_img_2way = 0.5382` / `0.5603`; residual avg reliability `0.1135`), **but its magnitude is tiny** (`incremental R² = +0.00010` to `+0.00017`).

### §5.2 Orthonormal 4×4 2D DCT Spatial Frequency Decomposition

![Stage 7.7 §5.2 — DINO_L12 4x4 Spatial Residual 2D DCT Frequency Audit](assets/stage7_7/fig_spatial_dct_heatmaps.png)

| DCT Mode $(u, v)$ | Spatial Pattern | GT Energy Frac | Pred Energy (1st) | Cosine (1st) | Cosine (Avg) | Single-Trial ICC | Image 2-Way (1st) | Image 2-Way (Avg) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **(2, 0)** | Vert. center vs top/bottom | 19.03% | **33.44%** | **+0.0747** | **+0.1046** | 0.3673 | **0.6738** | **0.7379** |
| **(0, 2)** | Horiz. center vs left/right | 15.84% | **30.61%** | **+0.0700** | **+0.0952** | 0.3643 | **0.6699** | **0.7252** |
| **(1, 0)** | Top vs bottom gradient | 19.93% | **28.46%** | **+0.0641** | **+0.0887** | 0.3315 | **0.6465** | **0.7020** |
| **(2, 2)** | Center vs 4 corners radial | 4.51% | 2.89% | +0.0363 | +0.0513 | 0.3290 | 0.6078 | 0.6489 |
| **(0, 1)** | Left vs right asymmetry | 10.40% | 2.82% | +0.0337 | +0.0418 | **0.4358** | 0.5842 | 0.6029 |
| **(1, 2)** | Mixed coarse | 4.31% | 0.53% | +0.0119 | +0.0159 | 0.2742 | 0.5406 | 0.5559 |
| **(3, 0)** | Vert. high-freq | 4.93% | 0.48% | +0.0085 | +0.0112 | 0.2285 | 0.5322 | 0.5431 |
| All 8 remaining high/cross modes | `(0,3),(1,1),(1,3),(2,1),(2,3),(3,1),(3,2),(3,3)` | 21.05% | **0.77% total** | -0.0004..+0.0056 | -0.0001..+0.0078 | 0.135–0.252 | 0.502–0.524 | 0.503–0.533 |

**Conclusion:** **92.5% of predicted spatial energy lives in just 3 low-frequency modes** (`(2,0)`, `(0,2)`, `(1,0)` — foreground-vs-background center-surround and vertical horizon), and **98.2%** lives in the top 5 modes. True asymmetric left/right `(0,1)` receives only `2.8%` of predicted energy despite carrying `10.4%` of GT energy and the highest single-trial ICC (`0.4358`)! All fine-detail / high-frequency spatial modes are effectively zeroed out (`<0.8%` combined energy).

---

## §6. Phase A — Calibration Implementation & Estimator Audit

### §6.1 Implementation Verification (Exact Locked Scales from `stage7_6b_repair_report.json`)

| Audit Check | Measured Value | Status |
|---|---|---|
| Exact locked recomposition identity (`recomposition_max_abs_diff`) | **`0.00e+00`** | PASS (bit-exact) |
| Locked scales (`g_scale` / `g_uncapped`; `s_scale` / `s_uncapped`) | `1.611793` / `3.223586`; `15.247410` / `15.247410` | Exact match |
| Target positional mean $\mu_{\text{pos}}$ added exactly once | `True` (`train_fit_gt_global_mean_l2 = 5.66e-08`) | PASS |
| Global prediction mean offset on `dev_select` (`pred_g_first` / `gt_g_dev` L2) | `0.7911` / `0.5743` (`scaler12_mean L2 = 0.0893`) | Small inverse-std shift, shared with GT |
| Spatial centering order & zero-mean preservation | Centered *before* scaling/upsampling: `raw = 0.1609` → `post_center = 8.47e-09` → `post_upsample = 1.81e-08` | PASS |
| Decoder `stat.pt` normalization changes relative amplitudes? | `False` (`rae_already_dit_normalized = True`) | PASS |
| Latent entering DiT (`mean` / `std`): Locked vs GT Oracle | `0.0116 / 0.7320` vs `0.0121 / 0.9071` | Under-dispersed overall |
| **Post-upsample Spatial-to-Global energy ratio: Locked vs GT** | **`1.450` vs `0.338`** (`global_msq: 0.100 vs 0.391`; `spatial_msq: 0.144 vs 0.132`) | **4.29× spatial-heavy!** |
| **First-trial vs Averaged RMS ratio (`avg / first`)** | Global **`0.6777`**, Spatial **`0.7203`** | **First-trial scales under-scale averaged EEG by ~30%!** |

### §6.2 Estimator Comparison & `train_fit` GT Norm Thresholds

`train_fit` GT norm thresholds: **Global** `P90=20.83, P95=22.08, P99=24.38`; **Spatial** `P90=57.95, P95=59.99, P99=63.41`.

| Component (First Trial) | Variant / Estimator | Scale $\alpha$ | MSE | Cosine | Norm P50 / P95 / P99 | Frac > GT P99 | Gram Cov Rel Fro Mismatch |
|---|---|---:|---:|---:|---:|---:|---:|
| **Global** (`GT P50=16.69, P95=22.26`) | Least-squares ($\alpha_{\text{LS}}$) | 0.2290 | **0.3886** | 0.0693 | 1.20 / 1.58 / 1.77 | 0.00% | 0.9985 |
| | Unscaled | 1.0000 | 0.4114 | 0.0693 | 5.26 / 6.89 / 7.72 | 0.00% | 1.0252 |
| | **Locked (`0.50 × RMS`)** | **1.6118** | 0.4619 | 0.0693 | 8.47 / 11.11 / 12.44 | **0.00%** | 1.2671 |
| | Median norm ($\alpha_{\text{median}}$) | 3.1752 | 0.7215 | 0.0693 | 16.69 / 21.88 / 24.51 | 1.04% | 3.4564 |
| | RMS matching ($\alpha_{\text{RMS}}$) | 3.1915 | 0.7252 | 0.0693 | 16.78 / 22.00 / 24.63 | 1.17% | 3.4901 |
| **Spatial** (`GT P50=49.58, P95=59.70`) | Least-squares ($\alpha_{\text{LS}}$) | 0.8128 | **0.1964** | 0.0520 | 2.32 / 4.13 / 5.26 | 0.00% | 0.9988 |
| | **Locked (`1.00 × RMS`)** | **15.2474** | 0.3755 | 0.0520 | 43.45 / 77.54 / **98.65** | **13.70%** | **9.7346** |
| | **Locked + GT P95 clip (`59.99`)** | 15.2474 | 0.3473 | 0.0520 | 43.45 / 59.99 / 59.99 | **0.00%** | 7.9570 |
| | Locked + GT P90 clip (`57.95`) | 15.2474 | 0.3439 | 0.0520 | 43.45 / 57.95 / 57.95 | 0.00% | 7.7504 |
| | Median norm ($\alpha_{\text{median}}$) | 17.4016 | 0.4329 | 0.0520 | 49.58 / 88.50 / 112.59 | 23.18% | 12.6699 |

*(For averaged predictions, RMS-matching scales jump to `4.709` global and `21.025` spatial, confirming first-trial locked scales are not norm-matched for averaged EEG.)*

---

## §§7–10. Phase B — Frozen Decoder Conditioning Experiments

**Fixed evaluation protocol (§7):** `128` deterministic `dev_select` stimuli stratified evenly (`32/quartile`) across retrieval performance quartiles of locked direct `DINO_L12` (`selected_ids_digest = 1488ca553a31...`, 1,016 non-eval residual pool); `subjects = ["sub-01", "sub-05", "sub-09"]`; `mode = "first"`; `seeds = [20260705, 20260706, 20260707]`; `strength = 0.20`; exact paired noise & seeds across all variants; **20,352 unique images decoded** at `15.28 img/s` (`2,034.3 s` total, zero duplicate decodes).

![Stage 7.7 Phase B — Frozen DiT-DH-XL + Base RAE Conditioning Audit](assets/stage7_7/fig_phase_b_conditioning_curves.png)

### §8. Experiment B1 — Global & Spatial Amplitude Calibration (vs `B1-00` Locked & Stage 7.2 Locked)

| ID | G Frac | S Frac | Extra Op | ConvNeXt 2-Way | $\Delta$ vs `B1-00` [95% CI] | Holm $p$ | Sub-01 / Sub-05 / Sub-09 | ConvNeXt Cos | Pixel Res $r$ | SSIM | Gen `DINO_L12` Cos / Med Rank | Seed Consist (CN / D12) | Diversity (CN) | Hubness (D12 Max / Uniq) |
|---|---:|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| *S72 Locked* | *0.50* | *1.00* | *Ridge ref* | *57.04%* | *+0.13 pp [-1.62, +1.89]* | *0.898* | *57.33 / 57.20 / 56.59%* | *0.3297* | *+0.1596* | *0.2437* | *0.0365 / 358.7* | *0.657 / 0.650* | *0.6577* | *0.187 / 53.3* |
| **B1-00** | 0.50 | 1.00 | Locked baseline | **56.91%** | 0.00 pp (ref) | — | 57.78 / 56.45 / 56.50% | 0.3164 | +0.1670 | 0.2353 | 0.0312 / 402.1 | 0.646 / 0.645 | 0.6796 | 0.128 / 56.7 |
| B1-01 | 0.50 | 0.50 | None | 55.92% | -0.99 pp [-2.02, +0.04] | 0.334 | 56.38 / 55.57 / 55.81% | 0.3153 | +0.1638 | 0.2269 | 0.0305 / 425.1 | 0.640 / 0.642 | 0.6749 | 0.117 / 55.1 |
| B1-02 | 0.50 | 0.25 | None | 55.67% | -1.24 pp [-2.64, +0.17] | 0.334 | 55.98 / 55.60 / 55.43% | 0.3106 | +0.1609 | 0.2203 | 0.0275 / 431.7 | 0.636 / 0.645 | 0.6763 | 0.123 / 51.0 |
| B1-03 | 0.50 | 0.00 | Global only | 55.32% | -1.59 pp [-3.12, -0.00] | 0.334 | 55.72 / 54.93 / 55.32% | 0.3021 | +0.1550 | 0.2095 | 0.0229 / 456.0 | 0.628 / 0.641 | 0.6855 | 0.115 / 49.6 |
| B1-04 | 1.00 | 0.50 | None | 55.78% | -1.13 pp [-2.71, +0.46] | 0.346 | 57.13 / 56.61 / 53.59% | 0.3273 | +0.1633 | 0.2331 | 0.0313 / 415.4 | 0.756 / 0.683 | 0.6493 | 0.095 / 65.3 |
| B1-05 | 1.00 | 1.00 | None | 55.65% | -1.27 pp [-2.65, +0.09] | 0.334 | 56.86 / 55.97 / 54.11% | 0.3254 | +0.1647 | 0.2368 | 0.0316 / 417.6 | 0.753 / 0.679 | 0.6528 | 0.096 / 66.3 |
| **B1-06** | 0.50 | 1.00 | **Spatial P95 clip** | **56.99%** | **+0.08 pp [-0.10, +0.29]** | 0.436 | **57.90 / 56.59 / 56.49%** | 0.3164 | **+0.1677** | 0.2353 | **0.0313** / 407.1 | 0.646 / 0.644 | 0.6796 | 0.125 / 57.0 |
| B1-07 | 1.00 | 0.25 | None | 55.11% | -1.80 pp [-3.47, -0.11] | 0.256 | 56.45 / 55.78 / 53.10% | 0.3260 | +0.1622 | 0.2307 | 0.0304 / 427.3 | 0.758 / 0.678 | 0.6479 | 0.091 / 65.2 |
| B1-08 | 0.00 | 1.00 | Spatial only | 53.36% | **-3.55 pp [-5.38, -1.70]** | **0.002** | 54.55 / 52.38 / 53.15% | 0.2842 | +0.0881 | 0.1925 | 0.0163 / 499.1 | 0.503 / 0.622 | 0.6795 | 0.170 / 38.4 |

*(Note: Stage 7.6b-repair `B1-00` reduces output hubness substantially vs Stage 7.2 locked: `hub_d12 = 0.128 vs 0.187`, `diversity = 0.680 vs 0.658`, yet Stage 7.2 retains slightly higher `cn_cos` (`+0.0133`, $p=0.009$) and `SSIM` (`+0.0084`, $p=0.0015$) because ridge mapping suppresses high-frequency single-trial noise.)*

### §9. Experiment B2 — Controlled Oracle Degradation (Diagnostic Only; Not Eligible for Promotion)

Achieved cosine, norm, and zero-spatial-mean invariants verified to $<2\times 10^{-7}$ across `B2-00..08`, and exact empirical EEG cosine & post-calibration norm distributions matched to $<10^{-6}$ across all 3 subjects in `B2-09` and `B2-10` (using `n = 1,016` strictly held-out non-eval calibration residuals).

| ID | Target Cos (G / S) | Norm & Noise Regime | ConvNeXt 2-Way | $\Delta$ vs `B1-00` [95% CI] | ConvNeXt Cos | Pixel Res $r$ | SSIM | Gen `DINO_L12` Cos / Med Rank | Gen `DINO_L12` 2-Way | Seed Consist (CN) | Diversity (CN) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **B2-00** | 1.00 / 1.00 | GT Oracle (exact identity) | **98.30%** | +41.39 pp [+37.29, +45.37] | 0.6860 | +0.5959 | 0.3162 | 0.6636 / **1.0** | 99.99% | 0.8158 | 0.6528 |
| **B2-01** | 0.50 / 0.50 | GT norm, isotropic ortho | **89.72%** | +32.81 pp [+29.43, +36.15] | 0.4376 | +0.3678 | 0.2292 | 0.3055 / **1.5** | 97.18% | 0.6173 | 0.7474 |
| **B2-02** | 0.25 / 0.25 | GT norm, isotropic ortho | **63.10%** | +6.19 pp [+2.96, +9.44] | 0.2757 | +0.1300 | 0.1588 | 0.0788 / **182.8** | 75.81% | 0.5410 | 0.7588 |
| **B2-03** | 0.15 / 0.15 | GT norm, isotropic ortho | **58.58%** | +1.67 pp [-1.59, +5.08] | 0.2660 | +0.0841 | 0.1535 | 0.0418 / 348.3 | 63.78% | 0.5324 | 0.7578 |
| **B2-04** | 0.10 / 0.10 | GT norm, isotropic ortho | **54.89%** | -2.02 pp [-4.99, +0.96] | 0.2577 | +0.0784 | 0.1454 | 0.0288 / 442.5 | 59.61% | 0.5495 | 0.7464 |
| **B2-05** | **0.07 / 0.05** | GT norm, isotropic ortho | **50.31%** | **-6.60 pp [-9.83, -3.55]** | 0.2453 | +0.0123 | 0.1384 | 0.0202 / 449.7 | 57.01% | 0.5375 | 0.7490 |
| B2-06 | 0.00 / 0.00 | GT norm, pure ortho noise | 49.86% | -7.05 pp [-10.40, -3.69] | 0.2308 | +0.0087 | 0.1352 | 0.0014 / 571.7 | 49.58% | 0.5424 | 0.7595 |
| **B2-07** | **1.00 / 0.05** | GT Global + noisy Spatial | **91.86%** | +34.95 pp [+31.07, +38.83] | **0.5278** | +0.3379 | 0.2438 | **0.3858 / 1.0** | **98.98%** | 0.7295 | 0.6864 |
| **B2-08** | **0.07 / 1.00** | Noisy Global + GT Spatial | **84.53%** | +27.62 pp [+23.53, +31.79] | 0.4086 | **+0.3815** | 0.2452 | 0.2759 / 2.3 | 94.57% | 0.6252 | 0.7694 |
| **B2-09** | Emp. EEG | Emp. norm + isotropic ortho | **51.63%** | **-5.28 pp [-7.40, -3.15]** | 0.2678 | +0.0146 | 0.1133 | 0.0119 / 537.1 | 52.72% | 0.4866 | 0.6410 |
| **B2-10** | Emp. EEG | Emp. norm + cov-shaped res | **50.61%** | **-6.30 pp [-8.50, -4.13]** | 0.2636 | +0.0152 | 0.1585 | 0.0093 / 547.7 | 52.59% | 0.5359 | 0.7306 |
| *Real EEG* | *~0.064 / 0.054* | *`B1-00` Locked (reference)* | ***56.91%*** | *0.00 pp (ref)* | *0.3164* | *+0.1670* | *0.2353* | *0.0312 / 402.1* | *61.23%* | *0.6462* | *0.6796* |

**Required §9 threshold estimates (piecewise-linear interpolation on `B2-01..04`):**
- **60% ConvNeXt 2-way:** target cosine **`~0.18`** (between `B2-03 = 58.58% @ 0.15` and `B2-02 = 63.10% @ 0.25`)
- **65% ConvNeXt 2-way:** target cosine **`~0.27`** (between `B2-02 = 63.10% @ 0.25` and `B2-01 = 89.72% @ 0.50`)
- **70% ConvNeXt 2-way:** target cosine **`~0.31`**
- **75% ConvNeXt 2-way:** target cosine **`~0.36`**

*(Note: Because real EEG outperforms isotropic synthetic noise by `+5.3–6.6 pp` at cosine `0.06–0.07` via low-rank spectral concentration, achieving structured EEG cosine `~0.15–0.25` in the top reproducible subspace is likely already sufficient to break decisively into the 65–70%+ regime.)*

### §10. Experiment B3 — Predicted vs Oracle Component Substitution

| ID | Global | Spatial | ConvNeXt 2-Way | $\Delta$ vs `B1-00` [95% CI] | Sub-01 / Sub-05 / Sub-09 | ConvNeXt Cos | Pixel Res $r$ | SSIM | Gen `DINO_L12` Cos / Med Rank | Seed Consist (CN) |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| B3-00 (=B1-00) | Predicted | Predicted | 56.91% | 0.00 pp (reused) | 57.78 / 56.45 / 56.50% | 0.3164 | +0.1670 | 0.2353 | 0.0312 / 402.1 | 0.6462 |
| **B3-01** | **Ground Truth** | Predicted | **89.70%** | **+32.79 pp [+29.33, +36.28]** | 90.27 / 88.95 / 89.87% | **0.5008** | +0.3391 | 0.2616 | **0.3518 / 1.4** | 0.7228 |
| **B3-02** | Predicted | **Ground Truth** | **85.06%** | **+28.15 pp [+24.94, +31.43]** | 84.40 / 86.26 / 84.54% | 0.4562 | **+0.4158** | **0.2676** | 0.2852 / 2.6 | 0.6695 |
| B3-03 (=B2-00) | Ground Truth | Ground Truth | 98.30% | +41.39 pp [+37.29, +45.37] | shared oracle | 0.6860 | +0.5959 | 0.3162 | 0.6636 / 1.0 | 0.8158 |
| **B3-04** | **Ground Truth** | Zero | **91.02%** | **+34.11 pp [+30.01, +38.28]** | shared oracle | **0.5299** | +0.3348 | 0.2427 | **0.3954 / 1.0** | 0.7455 |
| **B3-05** | Zero | **Ground Truth** | **89.17%** | **+32.26 pp [+28.07, +36.60]** | shared oracle | 0.4920 | **+0.4100** | 0.2254 | 0.3424 / 1.3 | 0.5846 |

**Key §10 findings:**
1. **Oracle Global (`B3-01 = 89.70%`, `B3-04 = 91.02%`) leads Oracle Spatial (`B3-02 = 85.06%`, `B3-05 = 89.17%`) on semantic identification (`+4.64 pp` in hybrid, `+1.85 pp` in isolation) and DINO rank (`1.4` vs `2.6`)**, whereas **Oracle Spatial leads on pixel layout correlation (`+0.4158` vs `+0.3391`)**.
2. **Both pathways are individually sufficient to reach ~89–91%**, meaning *neither* pathway alone explains the `56.9%` ceiling — *both* predicted components are currently too noisy (`cos 0.069` global, `cos 0.052` spatial), and adding either noisy prediction to the other's oracle **degrades** reconstruction (`B3-04 → B3-01: -1.32 pp`, `B3-05 → B3-02: -4.11 pp`).

---

## §11. Mandatory Visual Inspection (24 Fixed Stratified Stimuli × 10 Columns & 3-Seed Stability)

All 24 stimuli were deterministically selected *before* decoding (`6` per retrieval quartile of locked direct `DINO_L12`, covering best Q1 `rk=4..139`, upper-mid Q2 `rk=142..263`, lower-mid Q3 `rk=288..408`, and hardest Q4 `rk=416..925`). Columns: `1. GT Image`, `2. GT Oracle (B2-00)`, `3. Stage 7.2 Locked`, `4. Stage 7.6b Locked (B1-00)`, `5. Reduced Spatial (B1-02)`, `6. Spatial P95 Clip (B1-06)`, `7. Best Dev Cal (B1-06)`, `8. Synthetic Matched (B2-10)`, `9. GT Global + Pred Spatial (B3-01)`, `10. Pred Global + GT Spatial (B3-02)`.

### Quartiles 1 & 2 (Best & Upper-Mid, Stimuli #01–#12, `sub-01`, seed `20260705`)
![24-Stimulus 10-Column Grid Part 1 (Q1-Q2)](assets/stage7_7/grid_24_part1_q1q2_sub01.jpg)

### Quartiles 3 & 4 (Lower-Mid & Hardest, Stimuli #13–#24, `sub-01`, seed `20260705`)
![24-Stimulus 10-Column Grid Part 2 (Q3-Q4)](assets/stage7_7/grid_24_part2_q3q4_sub01.jpg)

*(Full combined 24-row grid also archived at [`assets/stage7_7/grid_24_10col_sub01.jpg`](assets/stage7_7/grid_24_10col_sub01.jpg).)*

### 3-Seed Stability Grid (`seeds = 20260705, 20260706, 20260707`, `sub-01`, `B1-00`, `B1-06`, `B2-10`)
![3-Seed Stability Grid](assets/stage7_7/grid_3seed_stability_sub01.jpg)

### Direct Visual Inspection Findings

- **Decoder oracle sanity (Col 2):** `GT Oracle (B2-00)` reconstructs all 24 objects with faithful identity, palette, texture, orientation, and count (`cereal`, `lasagna`, `coral`, `sweater`, `shovel`, `speedometer`, `donkey`, `hippopotamus`, `stair`, `hourglass`, `wedding_cake`, `ladybug`, `crystal_ball`, `toast`). The frozen decoder is **not** broken.
- **Collapse toward generic washed-out blobs OR excessive chaotic hyper-texture (Cols 3–7):** Across real EEG reconstructions, images bifurcate into two coarse visual failure modes: (a) pale, translucent washed-out grey/white smudges (`gauze`, `sweater`, `trowel`, `water_heater`, `skin`, `gyroscope`, `ladybug`), or (b) dense, noisy tangled hyper-textures (`cereal`, `lasagna`, `coral`, `speedometer`, `mold`, `beaker`, `wedding_cake`, `jigsaw_puzzle`, `crystal_ball`). What *does* survive is coarse **luminance polarity, busyness/texture density, and broad centered framing** (e.g., `gauze`/`trowel`/`skin` stay pale/minimal; `cereal`/`coral`/`lasagna` stay granular; `speedometer` keeps a dark background with a bright central cluster).
- **Repeated object identities / backgrounds & semantic substitution:** Fine-grained semantic identity is absent in Cols 3–7 even in Q1 (`rk=4..139`). `speedometer` becomes neon red/green tangled strands; `wedding_cake` becomes a dark orange-and-black spiky anemone; `ladybug` becomes a ghostly pale outline; `toast` becomes dark industrial clutter.
- **Color preservation, orientation, foreground position, object count:** Color fidelity is heavily degraded in Col 4 (`lasagna` orange → grey, `sweater` brown → grey-blue, `skin` peach → cool grey, `ladybug` red/green → pale monochrome). Broad center-foreground framing often survives (`speedometer`, `trowel`, `wedding_cake`), but object count (`3 hourglasses`, `2 toast slices`, `multiple beakers`) and orientation (`donkey`, `stair`, `ladybug`) do not.
- **Calibration columns indistinguishable (Cols 4 vs 5 vs 6 vs 7):** `B1-00`, `B1-02`, and `B1-06` render nearly identical coarse textures/blobs on every row, visually confirming Experiment B1: scalar re-weighting cannot unlock missing semantic content.
- **Synthetic matched control `B2-10` (Col 8) vs real EEG (Col 4):** `B2-10` hallucinates completely unrelated, high-contrast random scenes (green foliage for `hippopotamus`, floral bouquet for `sweater`, dark forest for `trowel`, bird for `jigsaw_puzzle`) with worse brightness/texture correspondence than real EEG — directly visualizing why real EEG outperforms `B2-10` by `+6.30 pp`.
- **Oracle component substitution (Col 9 vs Col 10):** Col 9 (`GT Global + Pred Spatial`) immediately restores **object class, material, and color** (`cereal`, `lasagna`, `coral`, `sweater`, `donkey`, `skin`, `sugar_cubes`, `hippopotamus`, `stair`, `ladybug`, `toast`), whereas Col 10 (`Pred Global + GT Spatial`) immediately restores **exact silhouette, foreground placement, and object count** (`shovel`, `trowel`, `sweater`, `hippopotamus`, `3 hourglasses`, `tiered wedding_cake`, `crystal_ball`) while showing how noisy predicted global corrupts colors and textures (grey `sweater`, neon `speedometer`, dark Halloween `wedding_cake`).
- **3-seed stability (`grid_3seed_stability_sub01.jpg`):** Macro palette, luminance, and texture basin are stable across all 3 seeds (`seed_cn = 0.646` for `B1-00`/`B1-06`), while local shapes shift within that wrong coarse basin (`hippopotamus`, `mold`, `beaker`). Seed-dependent semantic instability is secondary to the wrong conditioning basin itself.

---

## §13. Final Decision Matrix Assessment

| Decision Matrix Finding | Stage 7.7 Verdict & Measured Evidence | Subsequent Development Direction |
|---|---|---|
| **Most additional rank disappears under repetition reliability analysis** | **CONFIRMED (with nuance).** Raw direct `DINO_L12` effective rank drops from `42.4` (1st) → `20.7` (avg) → **`5.44`** (5-fold CV reproducible rank, `4.0` eigs > null P95); `74.0%` of single-trial variance is within-stimulus EEG noise (`ICC = 0.2599`). Still, reproducible rank more than *doubled* over Stage 7.2 ridge (`2.21` → `5.44`). | **Improve reproducible representation learning** (suppress trial-dependent EEG noise and expand the reproducible subspace beyond ~5–6 dimensions). |
| **High reproducibility but weak target alignment** | **PARTIALLY CONFIRMED / MODERATE.** Split-half reliability (`2-way = 0.853`, `cos = 0.368`) substantially exceeds target alignment (`2-way = 0.764`, `cos = 0.069`; `98.9%` orthogonal energy), though single-trial ICC (`0.260`) is itself low. Cross-fitted Procrustes hurts (`-7.4 pp`), ruling out a simple linear rotation mismatch. | **Improve directional supervision and target alignment** (and simultaneously raise EEG signal-to-noise). |
| **Signal concentrated in a small number of ground-truth components** | **STRONGLY CONFIRMED.** `95.6%` of reproducible CV variance sits in top 10 dims; GT PCA $K=8..16$ carries `r = 0.241–0.205`, `cos = 0.233–0.202`, `OOS R² > 0` (`+0.043` / `+0.011`), while $K=32..768$ has `OOS R² < 0` (`-0.054` at $K=768$) because high-index PCs inject uncalibrated noise (`vr = 0.094`). | **Investigate reliability-weighted / variance-calibrated subspace supervision** (stop injecting uncalibrated noise into low-reliability high-index `DINO_L12` components). |
| **Spatial signal survives global residualization** | **WEAKLY CONFIRMED (tiny effect).** After removing `81.5%` (1st) / `90.4%` (avg) global-predictable spatial variance, residual `pos_2way` remains above chance (`0.5498` first / `0.5767` avg; `img_2way = 0.5382` / `0.5603`), but residual spatial cosine collapses `-84%` (`0.0520 → 0.0084`) and incremental $R^2$ is only `+0.00010` (`+0.00017` avg). | Retain only minimal/coarse spatial supervision unless an architecture can extract non-redundant layout; do **not** expect current 4×4 head to add independent fine detail. |
| **Spatial signal disappears after residualization** | **LARGELY CONFIRMED FOR FINE DETAIL.** `81–90%` of predicted spatial variance is global-redundant, and `92.5%` of predicted spatial energy is confined to just 3 coarse center-vs-border / top-vs-bottom DCT modes (`(2,0)`, `(0,2)`, `(1,0)`). All fine spatial frequencies have `<0.8%` energy and zero alignment. | **Reconsider independent 4×4 spatial head design** (current head mostly mirrors global semantic center-surround priors). |
| **Reduced spatial amplitude improves reconstruction** | **REFUTED.** Reducing spatial fraction (`1.00 → 0.50 → 0.25 → 0.00`) monotonically *degrades* ConvNeXt 2-way (`56.91% → 55.32%`), SSIM (`0.235 → 0.209`), and DINO rank (`402 → 456`). Direction-preserving P95 spatial clipping (`B1-06`) eliminates the `13.7%` >P99 outlier tail safely (`+0.08 pp`, n.s.). | **Do not chase scalar amplitude retuning as a primary lever** (optional P95 norm clipping is safe hygiene only). |
| **Matched synthetic corruption reproduces EEG performance** | **CONFIRMED (and exceeded by EEG).** Synthetic oracle vectors at EEG cosine `0.07/0.05` (`B2-05 = 50.31%`), empirical isotropic (`B2-09 = 51.63%`), and empirical cov-matched (`B2-10 = 50.61%`) all perform *below* real EEG (`56.91%`). | **Prioritize EEG-to-`DINO_L12` prediction accuracy** (raising centered cosine from `~0.07` toward `0.18–0.30+` is mandatory to climb the frozen decoder's steep cliff). |
| **Matched synthetic corruption substantially outperforms EEG** | **REFUTED.** Synthetic controls underperform real EEG by `-5.3` to `-6.6 pp` ($p = 0.0002$). | Structured residual errors are **not** the dominant bottleneck. |
| **Oracle global substitution dominates** | **MODERATELY CONFIRMED FOR SEMANTICS.** `B3-01` (GT global + pred spatial = **`89.70%`**, `d12_rank = 1.4`) and `B3-04` (GT global + zero = **`91.02%`**) beat `B3-02` (**`85.06%`**, `d12_rank = 2.6`) and `B3-05` (**`89.17%`**) on ConvNeXt 2-way (`+4.64 pp` hybrid, `+1.85 pp` isolated) and semantic identity in visual grids. | **Prioritize global `DINO_L12` semantic prediction first**, especially improving directional accuracy and suppressing orthogonal noise. |
| **Oracle spatial substitution dominates** | **CONFIRMED FOR PIXEL LAYOUT ONLY, CO-DOMINANT OVERALL.** `B3-02` / `B3-05` still reach **`85.1–89.2%`** ConvNeXt 2-way and beat Oracle Global on pixel residual correlation (`+0.416` vs `+0.339`) and silhouette/count fidelity. | Once global directional fidelity improves, genuine (non-redundant) spatial layout prediction offers major additional upside (`89.7% → 98.3%`). |

---

## §12 & §14. Tests, Execution Receipts, GPU Cost & Termination Confirmation

### Automated Tests (`tests/test_stage7_7_diagnostics.py`)
All 14 required automated verification checks pass both locally and on RunPod (`.venv-ubm/bin/python -m pytest -q tests/test_stage7_7_diagnostics.py`):
- **Result:** `7 passed in 33.96s` on RunPod (and `7 passed` locally), covering: repetition & stimulus alignment, unequal repetition counts (`Searle 1971` exact recovery), known synthetic signal/noise recovery, 5-fold stimulus-disjoint cross-fitting isolation, `train_fit`-only PCA isolation, exact spatial centering, orthonormal 2D DCT invertibility (`max_err < 1e-12`), exact angular corruption accuracy & spatial zero-mean preservation, direction-preserving spatial norm clipping, oracle identity at cosine `1.0`, global/spatial composition, matched decoder seed handling, zero sealed cohort access, and exact reproduction of locked latent construction.

### Execution Receipts
- **Code commits on `dev/ubm-minimal`:**
  - `6069427`: `src/mindseye/stage7_7_diagnostics.py`, `scripts/run_stage7_7_representation_audit.py`, `scripts/run_stage7_7_conditioning_audit.py`, `tests/test_stage7_7_diagnostics.py`
  - `7df1c31`: 9-worker fork parallelization for Phase A CPU audit
  - `7a5cc7a`, `2701432`, `b860aac`: smoke-test verified Phase B loader/JSON fixes
- **Phase A (`scripts/run_stage7_7_representation_audit.py --workers 9`):** Completed cleanly in `1,810.6 s` (`30.2 min`); saved `docs/assets/stage7_7/phase_a_representation_audit.json`, `fig_pca_alignment_curves.png`, `fig_spatial_dct_heatmaps.png`.
- **Phase B Smoke (`--smoke`, 16 stimuli, `sub-01`, 1 seed):** Completed with exit code `0`, confirming zero duplicate decoding, exact unit caching, and `11–15 img/s` A100 throughput.
- **Phase B Full (`scripts/run_stage7_7_conditioning_audit.py`):** Completed cleanly in `2,034.3 s` (`33.9 min`, `20,352` unique decodes at `15.28 img/s`); saved `docs/assets/stage7_7/phase_b_conditioning_audit.json`, `fig_phase_b_conditioning_curves.png`, `grid_24_10col_sub01.jpg`, `grid_24_part1_q1q2_sub01.jpg`, `grid_24_part2_q3q4_sub01.jpg`, `grid_3seed_stability_sub01.jpg`.

### GPU Cost & Termination Confirmation
- **Pod:** `fz5v181i4l2pw9` (`mindeye-stage7-7-audit-a100`, `1× NVIDIA A100-SXM4-80GB`, Secure Cloud `EUR-IS-1`, `$2.19/hr`, persistent volume `jbezk2z5k3` mounted at `/workspace`).
- **Uptime & Cost:** `6,577 s` (`1.827 hr`) → **`$4.00`** nominal (`$3.91` metered on RunPod balance: `$21.68 → $17.77`).
- **Termination verified:** Permanently terminated via RunPod `delete-pod` (HTTP `204`); `list-pods` verified **0 running pods** remaining.

---

**STOPPED AFTER STAGE 7.7.** No Stage 7.8 training, architectural modifications, or additional sealed evaluations have been started.
