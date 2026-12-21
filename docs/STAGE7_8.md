# Stage 7.8 — UBM Information Preservation and Spectral Reconstruction

- **Branch:** `dev/ubm-minimal`
- **Base commit:** `a66d8df`
- **Stage 7.8 implementation commits:** `d734824`..`387ba5f` (plus final report & assets commit)
- **Reference checkpoint:** Stage 7.6b-repair C2 epoch 04 (frozen throughout; **zero neural training**)
- **Official reconstruction baseline:** Stage 7.2 locked (unchanged)
- **Sealed cohort access:** **Zero** (`zero_sealed_access = true`, verified across all extraction, calibration, probing, and reconstruction manifests)
- **Machine-readable artifacts:**
  - `docs/assets/stage7_8/token_audit_and_extract_manifest.json`
  - `docs/assets/stage7_8/phase_a_d_information_audit.json`
  - `docs/assets/stage7_8/phase_bc_spectral_reconstruction.json`

---

## Executive Answers to the Eight Completion Questions (§16)

1. **How much reproducible visual information exists in the original UBM tokens?**
   - **Frozen pretrained UBM_L12 tokens (`A1 / P2`, 63×768 = 48,384 dims):** Single-trial ICC = `0.0131`, split-half 2-way = `60.20%` (`cross-session = 56.03%`), 5-fold CV reproducible effective rank = `40.09 ± 20.91`. Under matched linear DINO_L12 readout (`P2`), frozen tokens achieve `cos = 0.0219 / 0.0283` and `2-way = 50.55% / 50.80%` (`first / avg`), reliably outperforming raw preprocessed EEG (`P0`: `42.81% / 42.51%`, `Δ = +7.73 / +8.29 pp`, `9/9` subjects on averaged EEG).
   - **Stage 7.6b-repair adapted UBM_L12 tokens (`A2 / P4`, 63×768):** Single-trial ICC = `0.0189`, split-half 2-way = `65.50%` (`cross-session = 62.01%`), CV effective rank = `48.87 ± 22.87`. Matched full-token linear DINO_L12 readout (`P4`) achieves `cos = 0.0443 / 0.0714` and `2-way = 62.18% / 68.39%` (`first / avg`).
   - Crucially, this high-dimensional token bank is **sharply localized anatomically**: a single occipital electrode token (`#15 Oz`) alone reaches `cos = 0.0606 / 0.0771` and `2-way = 63.84% / 67.15%`, whereas the ~43 frontal/central tokens sit near `39.7–48%` noise.

2. **How much of that information survives attentive pooling?**
   - **Attentive pooling (`A4 / P5`) does not discard linearly accessible visual information — it dramatically *amplifies* SNR by rejecting ~43 non-visual frontal/central electrodes.**
   - Moving from `A2` (`[63, 768]`) -> `A4` (`[768]`) increases single-trial ICC **12.3×** (`0.0189 -> 0.2328`), averaged-trial reliability **7.6×** (`0.0717 -> 0.5463`), split-half 2-way **+20.4 pp** (`65.50% -> 85.92%`), and **cross-session** split-half 2-way **+23.1 pp** (`62.01% -> 85.13%`), while compressing CV effective rank from `48.87` to `7.37 ± 0.69`.
   - Under matched linear probes, `P5` (`attentive_pool`) beats `P4` (`adapted_full`) in **9/9 subjects** (`P4 - P5`: `Δcos = -0.0394 / -0.0375`, `Δ2-way = -7.93 / -7.00 pp`, `p = 0.0002`), and beats `P4` by an even larger margin under `K=256` matched-capacity PCA (`-10.26 / -11.30 pp`, `0/9` subjects improved for `P4`) and weighted-repetition fits (`-8.01 / -8.73 pp`).
   - Comparing `P5` vs `P6`: the existing direct DINO_L12 global head preserves ~100% of linearly accessible pooled information (`P5 - P6_linear`: `-0.14 / -0.28 pp`), while the unmodified nonlinear multi-subject head (`P6_raw`, trained on 9,150 `train_fit` images × 9 subjects) outperforms the single-subject `dev_select` linear probe `P5` by `+6.26 / +9.55 pp` (`76.37% / 84.95%` vs `70.11% / 75.40%`).

3. **Does LoRA increase or decrease accessible visual information?**
   - **LoRA + subject-affine adaptation MASSIVELY INCREASES accessible visual information (`P4 vs P2`).**
   - Native full-token readout (`P4 - P2`): `Δcos = +0.02236 [+0.02061, +0.02406]` (`first`) and `+0.04311 [+0.04088, +0.04534]` (`avg`); `Δ2-way = +11.63 pp [+10.96, +12.29]` (`first`) and **`+17.59 pp [+16.75, +18.43]` (`avg`)**, improving in **9/9 subjects** (`p = 0.0002`).
   - Matched-capacity `K=256` (`P4_k256 - P2_k256`): **`+8.13 pp` (`first`) and `+11.64 pp` (`avg`), `9/9` subjects** (`p = 0.0002`).

4. **Which UBM tokens contain the strongest predictive information?**
   - Every UBM token maps **1-to-1** to a fixed 10–20 EEG electrode across the single 0.0–0.5s temporal patch (`T = 1`, `channel_then_time` order verified by perturbation; zero special tokens; zero padding).
   - **Posterior visual cortex completely dominates (`20/63` occipital/parieto-occipital/parietal electrodes pass both BH-FDR `q < 0.05` and Holm `p < 0.05` for positive incremental gain over mean pooling `P3`):**
     - Top 8 electrodes (averaged EEG standalone 2-way / spatial DCT5 r / Δ vs `P3`): **`Oz`** (`67.15%`, `+0.0266`, `+14.44 pp`), **`O2`** (`65.82%`, `+0.0228`, `+13.04 pp`), **`O1`** (`64.35%`, `+0.0205`, `+11.57 pp`), **`POz`** (`61.87%`, `+0.0138`, `+9.09 pp`), **`PO4`** (`61.42%`, `+0.0144`, `+8.65 pp`), **`PO3`** (`61.12%`, `+0.0147`, `+8.39 pp`), **`PO8`** (`60.64%`, `+0.0115`, `+7.87 pp`), **`PO7`** (`59.51%`, `+0.0041`, `+6.81 pp`).
     - Bottom 5 electrodes (frontal): `AF4` (`39.73%`), `AF3` (`39.73%`), `FCz` (`39.86%`), `Fp2` (`39.86%`), `Fp1` (`39.86%`).

5. **Does component-dependent shrinkage improve reconstruction?**
   - **No — not as a post-hoc inference filter on frozen `DiT-DH-XL` + `Base RAE`.**
   - In native latent space (`first`-trial), independent `mapper_holdout` 6-band shrinkage (`w = [0.6350, 0.3309, 0.2046, 0.1389, 0.0822, 0.0255]`, zero clamping) raises full-space centered cosine by `+35.2%` (`0.0693 -> 0.0937`) and flips OOS R² positive (`-0.0544 -> +0.0083`), **but reduces latent gallery 2-way by `-3.19 pp` (`76.37% -> 73.18%`)** because bands `[64, 768)` still carry weak positive discriminative signal (`r = +0.020 to +0.065`).
   - Through the frozen generative decoder (Phase C, `R0` reference `ConvNeXt 2-way = 56.85%`):
     - **`R2` (`G2`, unrestored norm)** significantly **degrades** reconstruction (`ConvNeXt 2-way = 54.64%`, `Δ = -2.21 pp [-3.61, -0.80]`, `p_Holm = 0.0195`, `0/3` subjects; `DINO 2-way -2.43 pp`; `pixel r -0.0436`; `SSIM -0.0217`) due to norm collapse (`5.36 -> 1.58`).
     - **`R3` (`G3`, norm-restored)** recovers amplitude and stays **statistically flat on ConvNeXt 2-way (`56.77%`, `Δ = -0.08 pp [-1.25, +1.11]`, `p_Holm = 1.0000`)** with modest non-significant DINO gallery improvement (`61.97%`, `+0.75 pp [-0.44, +1.99]`) and slight pixel-correlation drop (`-0.0075`).
   - Because no variant reached the pre-registered `+1.0 pp` ConvNeXt threshold, conditional `dev_calib` confirmation was **not triggered** (§10).

6. **Can five DCT modes preserve sufficient spatial reconstruction fidelity?**
   - **No — five spatial DCT modes (`S2`) substantially damage the spatial reconstruction ceiling.**
   - On *current* EEG predictions, `S2` (`R5`) looks nearly neutral (`ConvNeXt 2-way = 56.46%`, `Δ = -0.39 pp`, `p_Holm = 0.5156`; `pixel r -0.0003`) solely because the existing spatial head already concentrates `98.22%` of its energy in those 5 modes (`R4` 3-mode `S1` already degrades predicted ConvNeXt significantly: `-1.10 pp`, `p_Holm = 0.0059`, `0/3` subjects).
   - **Mandatory §8.2 Oracle Controls reveal the hidden cost:** `S2` discards **`30.29%`** of true ground-truth DINO spatial energy (`69.71%` retained). While ground-truth global partially masks this in the combined oracle (`O_G_S0 -> O_G_S2`: `ConvNeXt 98.29% -> 97.77%` [`-0.52 pp`], `DINO Top-1 96.35% -> 91.41%` [`-4.94 pp`], `pixel r 0.5959 -> 0.5472` [`-0.0487`]), **zeroing the global residual exposes catastrophic spatial loss (`O_Z_S0 -> O_Z_S2`):**
     - ConvNeXt 2-way drops **`-8.98 pp`** (`89.12% -> 80.14%`),
     - DINO gallery 2-way drops **`-4.69 pp`** (`97.35% -> 92.66%`),
     - DINO Top-1 collapses **`-37.24 pp`** (`53.39% -> 16.15%`), Top-10 collapses **`-32.81 pp`** (`76.82% -> 44.01%`), median rank degrades **`1.33 -> 14.17`**,
     - Pixel residual r drops **`-0.0761`** (`0.4100 -> 0.3339`), SSIM drops **`-0.0398`** (`0.2254 -> 0.1856`).
   - Under §13, **preserve the full 4×4 (15-mode) spatial representation**; do **not** adopt 5-mode DCT spatial supervision.

7. **How much EEG discrimination survives low-level appearance matching?**
   - **Strong high-level discrimination survives strict 20-descriptor low-level matching (even when excluding the same THINGS concept).**
   - EEG predictions do decode low-level appearance strongly (averaged `A5`: `edge_density r = +0.743 / R² = +0.552`, `sobel_edge_energy r = +0.661 / R² = +0.436`, `grayscale_entropy r = +0.638 / R² = +0.407`, `mean_luminance r = +0.556 / R² = +0.310`, `foreground_occupancy r = +0.543 / R² = +0.295`; 20-descriptor mean `r = +0.487 / R² = +0.263`).
   - Yet when distractors are the 20 closest images in the standardized 20-descriptor space **with same-THINGS-concept exclusion**, Stage 7.6b-repair direct DINO_L12 retains:
     - **Averaged EEG:** **`76.10%`** 21-way pairwise ID (vs `84.77%` random, `49.6%` shuffled null — **`~75%` of above-chance discrimination preserved!**), `Top-1 of 21 = 19.1%` (5× chance), `mean rank = 5.78` (vs `11.08` null).
     - **First-trial EEG:** **`68.57%`** 21-way pairwise ID (vs `76.17%` random, `49.8%` shuffled null — **`~72%` of above-chance discrimination preserved!**), `Top-1 of 21 = 12.8%`, `mean rank = 7.29`.
   - Stage 7.6b-repair outperforms Stage 7.2 ridge by **`+9.58 pp`** on full-descriptor matched distractors (`76.10%` vs `66.52%` averaged; `68.57%` vs `63.12%` first-trial).

8. **Which single architectural intervention is best supported by the evidence?**
   - **Retain the existing attentive pooling and full 4×4 spatial interface, and prioritize *repetition-aware supervision* (paired-presentation invariance / denoised target alignment) combined with investigating *semantic preservation through the frozen generative decoder interface*.**
   - **Explicit evaluation of the reserved Stage 7.9 proposal (§14):** Stage 7.8 **does NOT justify** the two architectural reductions in the reserved 6-query + 5-DCT-mode proposal:
     - Replacing single-vector attentive pooling with multi-query readout failed all four §13 pooling criteria (`P4 < P5` in `9/9` subjects by `-7.00 to -11.30 pp`).
     - Restricting spatial prediction to 5 DCT modes (`S2`) severely damaged the zero-global spatial oracle (`-8.98 pp` ConvNeXt, `-37.24 pp` DINO Top-1).
   - **Conversely, Stage 7.8 provides overwhelming justification for the third component — repetition-aware training** — because `76.7%` of single-trial `A4` variance (`ICC = 0.2328`) and `74.0%` of single-trial `A5` variance (`ICC = 0.2599`) is within-stimulus trial noise, and averaging ~3.2 trials boosts DINO 2-way by `+8.58 pp` (`76.37% -> 84.95%`), cosine by `+45.3%`, and Top-10 by `+5.38 pp`, while genuine cross-session semantic signal (`85.13%` cross-session split-half 2-way; `76.10%` full-descriptor matched-distractor ID) is already present in the latent yet partially attenuated through generative decoding (`76.37%` first-trial latent 2-way -> `61.22%` decoded DINO 2-way / `56.85%` ConvNeXt 2-way).

---

## §3. Mandatory UBM Token Audit & Extraction Verification

| Audit Item | Verified Value |
|---|---|
| UBM model & revision | `facebook/universal-brain-model-300M` (`87811430...`, 24 transformer blocks, `UBM_L12` output) |
| Preprocessed EEG shape per obs (`A0`) | `[63, 100]` (`63` 10–20 electrodes × `100` samples @ `200 Hz`, `onset_offset_s = 0.0`, `duration_s = 0.5 s` -> `0.0–0.5 s`) |
| Original UBM_L12 output shape per obs (`A1`, `A2`) | `[63, 768]` (`63` channels × `1` temporal patch of `patch_size = 100` samples) |
| Token axis meaning | Axis 1 index `c ∈ [0..62]` corresponds **1-to-1** to EEG electrode `c` across the single `0.0–0.5 s` temporal patch |
| Special tokens / Padding / Masking | **None** (`63 == 63 × 1`; `0` non-finite values; `0.000000` zero-padded tokens across all 9 subjects) |
| Flattening order (perturbation-verified) | `channel_then_time` — Frozen: `c0 -> tok 0` (`31.34×` peak/median), `c62 -> tok 62` (`9.97×`); Adapted: `c0 -> tok 0` (`23.72×`), `c62 -> tok 62` (`8.77×`) |
| Cross-subject token identity | **Identical 63 10–20 channels & MNI coordinates across all 9 subjects** (`max_mni_pos_diff = 0.0 m`): `Fp1, F3, ..., O1, Oz, O2, ..., PO7, PO3, POz, PO4, PO8, ..., AF8` |
| Session & run metadata recovery | **Recovered** from neuro-cache `val_multirep_rows[i]["recording_id"]` (`ses-01..ses-04`, 20 unique runs/subject; enables strict cross-session reliability in §4) |
| Frozen (`A1`) vs Adapted (`A2`) isolation | `frozen_has_zero_lora_params = true`, `frozen_has_zero_subject_affine = true`, `eval()` dropout disabled; `A1 vs A2 cos = 0.7232–0.8132` |

### Extraction Verification Against Saved Stage 7.6b-Repair First-Trial Tokens

All 9 subjects extracted across **all repetitions** (`41,506` total observations across 9 subjects × 1,144 stimuli, stored in FP16 sharded safetensors; all statistics in FP64). Cross-GPU BF16 inference between the original Stage 7.6b-repair RTX 5090 (SM_120) and Stage 7.8 L4 (SM_89) produces ~1 BF16 ULP (`0.00586–0.00781`) rounding differences with `cos >= 0.999889` and `mean_pool_corr >= 0.999982` on every subject:

| Subject | Rows (All Reps) | `A2` Old vs New Cos (Mean / Min) | Median Abs Diff | Max Abs Diff | Mean-Pool Corr | `A1` vs `A2` Cos |
|---|---:|---:|---:|---:|---:|---:|
| `sub-01` | 4,585 | `0.999892 / 0.999834` | `0.00781` | `0.1719` | `0.999982` | `0.7232` |
| `sub-02` | 4,600 | `0.999889 / 0.999822` | `0.00781` | `0.2188` | `0.999986` | `0.7719` |
| `sub-03` | 4,606 | `0.999901 / 0.999850` | `0.00641` | `0.1875` | `0.999982` | `0.7664` |
| `sub-04` | 4,592 | `0.999901 / 0.999835` | `0.00684` | `0.1875` | `0.999985` | `0.7527` |
| `sub-05` | 4,629 | `0.999912 / 0.999866` | `0.00586` | `0.1562` | `0.999984` | `0.7932` |
| `sub-06` | 4,623 | `0.999917 / 0.999872` | `0.00586` | `0.2500` | `0.999990` | `0.8132` |
| `sub-07` | 4,630 | `0.999897 / 0.999848` | `0.00781` | `0.1875` | `0.999985` | `0.7570` |
| `sub-08` | 4,631 | `0.999903 / 0.999843` | `0.00684` | `0.1875` | `0.999986` | `0.7759` |
| `sub-09` | 4,610 | `0.999910 / 0.999850` | `0.00586` | `0.1875` | `0.999986` | `0.7853` |

---

## Phase A — Information Bottleneck Analysis (§4–§6)

### §4. Reproducible Information Before and After Pooling (`A0–A6`, 9-Subject Macro, 20 Partitions, 100 Matched Permutations)

Exact sample-space dual Gram matrices (`[N, N]`, zero `[48384, 48384]` covariance materialization) in FP64, with identical estimation procedures for real and stimulus-shuffled null, plus recovered `ses-01..ses-04` cross-session vs within-session split-half reliability:

| Rep | Dim | Single-Trial ICC (± Subj SD) | Avg-Trial Rel | Split-Half Cos | Split-Half 2-Way (Null) | CV Eff Rank (± Subj SD / Part SD) | CV PR | Top-10 CV Var Exp | Cross-Session 2-Way (CV Rank) | Within-Session 2-Way |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0` Pre-UBM EEG | 6,300 | `0.0057 ± 0.0039` | `0.0225` | `0.0127` | `51.82%` (`50.05%`) | `62.42 ± 12.18` (`17.85`) | `20.47` | `33.1%` | `51.85%` (`64.10`) | `50.64%` |
| `A1` Frozen UBM | 48,384 | `0.0131 ± 0.0037` | `0.0505` | `0.0280` | `60.20%` (`49.98%`) | `40.09 ± 20.91` (`2.29`) | `7.21` | `64.2%` | `56.03%` (`191.90`) | `66.83%` |
| `A2` Adapted UBM | 48,384 | `0.0189 ± 0.0038` | `0.0717` | `0.0385` | `65.50%` (`49.97%`) | `48.87 ± 22.87` (`2.41`) | `10.02` | `64.8%` | `62.01%` (`121.34`) | `70.72%` |
| `A3` Mean Pool | 768 | `0.0168 ± 0.0056` | `0.0642` | `0.0342` | `55.94%` (`49.96%`) | `34.34 ± 10.28` (`3.64`) | `13.81` | `57.0%` | `54.85%` (`38.64`) | `57.26%` |
| `A4` Attentive Pool | 768 | `0.2328 ± 0.0370` | `0.5463` | `0.3416` | **`85.92%`** (`50.00%`) | `7.37 ± 0.69` (`0.09`) | `3.38` | `92.0%` | **`85.13%`** (`6.90`) | `79.31%` |
| `A5` Direct DINO G | 768 | `0.2599 ± 0.0407` | `0.5819` | `0.3682` | `85.31%` (`49.99%`) | `6.28 ± 0.59` (`0.07`) | `3.03` | `93.6%` | `84.52%` (`5.93`) | `78.57%` |
| `A6` Direct DINO S | 12,288 | `0.3551 ± 0.0371` | `0.6870` | `0.4529` | `80.50%` (`50.00%`) | `3.82 ± 0.31` (`0.03`) | `2.36` | `98.2%` | `80.13%` (`3.73`) | `73.76%` |

- Note on cross-session vs within-session: for `A1/A2`, within-session split-half 2-way (`66.83% / 70.72%`) exceeds cross-session (`56.03% / 62.01%`), reflecting modest within-session electrode/impedance autocorrelation across all 63 channels; after attentive pooling (`A4–A6`), **cross-session 2-way (`85.13% / 84.52% / 80.13%`) actually exceeds single-pair within-session (`79.31% / 78.57% / 73.76%`)** because cross-session halves average more repetitions per side while attentive pooling suppresses session-drift channels.

![Representation Reliability Before & After Pooling](assets/stage7_8/fig_reliability_before_after_pooling.png)

### §5–§6. Matched Visual Information Probes (`P0–P6`, 5 Outer × 3 Inner Stimulus-Disjoint Folds, `n = 1,144` Gallery)

#### Primary Probe Comparison (Trained on Training-Fold Stimulus Averages, 9-Subject Macro)

| Probe | First: Cos | First: MSE | First: R² | First: 2-Way | First: Top-1 / Top-10 | First: Med Rank | Avg: Cos | Avg: MSE | Avg: R² | Avg: 2-Way | Avg: Top-1 / Top-10 | Avg: Med Rank | Avg: DCT5 r |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `P0` Preprocessed EEG | `0.0093` | `0.3913` | `-0.0028` | `42.81%` | `0.04% / 0.31%` | `695.2` | `0.0113` | `0.3909` | `-0.0018` | `42.51%` | `0.06% / 0.35%` | `699.0` | `-0.0497` |
| `P1` Frozen Mean Pool | `0.0116` | `0.3917` | `-0.0040` | `45.34%` | `0.04% / 0.46%` | `651.8` | `0.0163` | `0.3908` | `-0.0017` | `45.59%` | `0.06% / 0.42%` | `647.4` | `-0.0510` |
| `P2` Frozen Full Tokens | `0.0219` | `0.3909` | `-0.0019` | `50.55%` | `0.03% / 0.65%` | `566.4` | `0.0283` | `0.3904` | `-0.0006` | `50.80%` | `0.03% / 0.65%` | `560.1` | `-0.0225` |
| `P3` Adapted Mean Pool | `0.0203` | `0.3918` | `-0.0042` | `51.06%` | `0.06% / 0.68%` | `560.2` | `0.0302` | `0.3904` | `-0.0006` | `52.32%` | `0.08% / 0.73%` | `540.7` | `-0.0496` |
| `P4` Adapted Full Tokens | `0.0443` | `0.3977` | `-0.0192` | `62.18%` | `0.15% / 1.73%` | `382.4` | `0.0714` | `0.3889` | `+0.0032` | `68.39%` | `0.21% / 3.04%` | `301.8` | `-0.0034` |
| `P5` Attentive Pool | `0.0836` | `0.3912` | `-0.0027` | `70.11%` | `0.27% / 2.34%` | `275.6` | `0.1089` | `0.3861` | `+0.0105` | `75.40%` | `0.33% / 3.47%` | `212.8` | `+0.0493` |
| `P6` Direct DINO (Linear) | `0.0847` | `0.3913` | `-0.0028` | `70.25%` | `0.23% / 2.30%` | `274.4` | `0.1110` | `0.3858` | `+0.0111` | `75.68%` | `0.29% / 3.55%` | `208.9` | `+0.0508` |
| **`P6` Direct DINO (Raw)** | `0.0693` | `0.4114` | `-0.0544` | **`76.37%`** | **`1.04% / 7.02%`** | **`179.6`** | `0.1007` | `0.3910` | `-0.0022` | **`84.95%`** | **`1.92% / 12.40%`** | **`94.8`** | **`+0.0782`** |

#### PCA Band Alignment (`train_fit` Basis, Averaged EEG, 9-Subject Macro)

| Probe | `[0, 8)` | `[8, 32)` | `[32, 64)` | `[64, 128)` | `[128, 256)` | `[256, 768)` |
|---|---:|---:|---:|---:|---:|---:|
| `P0` EEG | `+0.0204` | `-0.0410` | `-0.0443` | `-0.0428` | `-0.0440` | `-0.0439` |
| `P2` Frozen Full | `+0.1443` | `+0.0065` | `-0.0156` | `-0.0183` | `-0.0229` | `-0.0256` |
| `P4` Adapted Full | `+0.2833` | `+0.0893` | `+0.0248` | `+0.0140` | `+0.0033` | `-0.0030` |
| `P5` Attentive Pool | `+0.3251` | `+0.1364` | `+0.0507` | `+0.0354` | `+0.0127` | `-0.0003` |
| `P6` Direct DINO (Linear) | `+0.3300` | `+0.1387` | `+0.0505` | `+0.0359` | `+0.0132` | `-0.0002` |
| **`P6` Direct DINO (Raw)** | `+0.3285` | **`+0.1640`** | **`+0.0907`** | **`+0.0649`** | **`+0.0407`** | **`+0.0204`** |

#### Capacity Control (`K = 256` Unsupervised Training-Fold PCA) & Secondary Equal-Stimulus-Weighted Repetition Fits

| Variant | `K=256` First (Cos / 2-Way) | `K=256` Avg (Cos / 2-Way) | Weighted-Rep First (Cos / 2-Way) | Weighted-Rep Avg (Cos / 2-Way) |
|---|---:|---:|---:|---:|
| `P0` EEG | — | — | `0.0079 / 40.48%` | `0.0082 / 40.33%` |
| `P1` Frozen Mean | — | — | `0.0098 / 41.99%` | `0.0107 / 41.65%` |
| `P2` Frozen Full | `0.0226 / 51.73%` | `0.0309 / 52.47%` | `0.0166 / 45.16%` | `0.0192 / 45.34%` |
| `P3` Adapted Mean | — | — | `0.0154 / 44.94%` | `0.0168 / 44.44%` |
| `P4` Adapted Full | `0.0415 / 59.86%` | `0.0616 / 64.11%` | `0.0486 / 60.95%` | `0.0657 / 64.52%` |
| `P5` Attentive Pool | **`0.0836 / 70.12%`** | **`0.1089 / 75.41%`** | **`0.0827 / 68.96%`** | **`0.1031 / 73.25%`** |
| `P6` Direct DINO (Linear) | — | — | `0.0819 / 68.16%` | `0.0996 / 71.98%` |

#### Primary Paired Comparisons (Stimulus-Clustered Paired Bootstrap 95% CIs, `n = 1,144`)

| Comparison | Regime | Δ Centered Cosine `[95% CI]` (Subj > 0) | Δ Gallery 2-Way `[95% CI]` (Subj > 0) | Bootstrap `p` |
|---|---|---:|---:|---:|
| `P2 - P0` (Frozen UBM vs EEG) | First | `+0.01257 [+0.01125, +0.01392]` (`9/9`) | `+7.73 pp [+7.11, +8.35]` (`8/9`) | `0.0002` |
| `P2 - P0` (Frozen UBM vs EEG) | Avg | `+0.01695 [+0.01595, +0.01796]` (`9/9`) | `+8.29 pp [+7.79, +8.79]` (`9/9`) | `0.0002` |
| `P4 - P2` (LoRA Adapted vs Frozen) | First | `+0.02236 [+0.02061, +0.02406]` (`9/9`) | `+11.63 pp [+10.96, +12.29]` (`9/9`) | `0.0002` |
| `P4 - P2` (LoRA Adapted vs Frozen) | Avg | `+0.04311 [+0.04088, +0.04534]` (`9/9`) | **`+17.59 pp [+16.75, +18.43]`** (`9/9`) | `0.0002` |
| `P4 - P2` (`K=256` Matched Cap) | Avg | `+0.03065 [+0.02920, +0.03212]` (`9/9`) | `+11.64 pp [+11.13, +12.15]` (`9/9`) | `0.0002` |
| **`P4 - P5` (Full Tokens vs Attn Pool)** | First | **`-0.03936 [-0.04164, -0.03711]` (`0/9`)** | **`-7.93 pp [-8.48, -7.37]` (`0/9`)** | `0.0002` |
| **`P4 - P5` (Full Tokens vs Attn Pool)** | Avg | **`-0.03752 [-0.03962, -0.03538]` (`0/9`)** | **`-7.00 pp [-7.53, -6.48]` (`0/9`)** | `0.0002` |
| **`P4 - P5` (`K=256` Matched Cap)** | Avg | **`-0.04738 [-0.04974, -0.04504]` (`0/9`)** | **`-11.30 pp [-11.96, -10.62]` (`0/9`)** | `0.0002` |
| `P5 - P3` (Attn Pool vs Mean Pool) | Avg | `+0.07870 [+0.07534, +0.08212]` (`9/9`) | `+23.08 pp [+22.11, +24.07]` (`9/9`) | `0.0002` |
| `P5 - P6_linear` (Pool vs Head Lin) | Avg | `-0.00211 [-0.00242, -0.00179]` (`0/9`) | `-0.28 pp [-0.36, -0.19]` (`2/9`) | `0.0002` |
| `P5 - P6_raw` (Pool Lin vs Raw Head) | Avg | `+0.00819 [+0.00488, +0.01153]` (`9/9`) | `-9.55 pp [-10.35, -8.75]` (`0/9`) | `0.0002` |

*Interpretation note (§6):* A linear ridge readout measures linearly accessible information under isotropic L2 regularization; it does not prove zero nonlinear information exists in `A2`, but it decisively falsifies the hypothesis that attentive pooling discards large amounts of linearly accessible visual signal.

![Matched Visual Information Probes Before & After Pooling](assets/stage7_8/fig_visual_probe_before_after_pooling.png)

### §5.3. Individual UBM Token Information Analysis (All 63 Electrodes, Exploratory with BH-FDR & Holm Correction)

Exactly **`20 / 63`** posterior electrodes show statistically significant positive incremental gain over mean pooling (`P3`) after **both** Benjamini–Hochberg FDR (`q < 0.05`) and Holm–Bonferroni (`p_Holm < 0.05`) correction:

| Rank | Token # | Channel | Avg Cos | Avg 2-Way | First 2-Way | Avg Spatial DCT5 r | Incremental Δ 2-Way vs `P3` | BH-FDR `q` | Holm `p` |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `#15` | **`Oz`** | `0.0771` | **`67.15%`** | `63.84%` | `+0.0266` | `+14.44 pp` | `0.0005` | `0.0307` |
| 2 | `#16` | **`O2`** | `0.0717` | **`65.82%`** | `62.05%` | `+0.0228` | `+13.04 pp` | `0.0005` | `0.0307` |
| 3 | `#14` | **`O1`** | `0.0673` | **`64.35%`** | `60.94%` | `+0.0205` | `+11.57 pp` | `0.0005` | `0.0307` |
| 4 | `#47` | **`POz`** | `0.0575` | `61.87%` | `58.50%` | `+0.0138` | `+9.09 pp` | `0.0005` | `0.0307` |
| 5 | `#48` | **`PO4`** | `0.0568` | `61.42%` | `58.15%` | `+0.0144` | `+8.65 pp` | `0.0005` | `0.0307` |
| 6 | `#46` | **`PO3`** | `0.0558` | `61.12%` | `57.92%` | `+0.0147` | `+8.39 pp` | `0.0005` | `0.0307` |
| 7 | `#49` | **`PO8`** | `0.0544` | `60.64%` | `57.17%` | `+0.0115` | `+7.87 pp` | `0.0005` | `0.0307` |
| 8 | `#45` | **`PO7`** | `0.0507` | `59.51%` | `56.44%` | `+0.0041` | `+6.81 pp` | `0.0005` | `0.0307` |
| 9 | `#50` | `P6` | `0.0457` | `58.05%` | `55.33%` | `-0.0024` | `+5.42 pp` | `0.0005` | `0.0307` |
| 10 | `#18` | `P8` | `0.0446` | `57.55%` | `55.26%` | `-0.0138` | `+5.03 pp` | `0.0005` | `0.0307` |
| 11 | `#17` | `P4` | `0.0407` | `56.14%` | `54.34%` | `-0.0139` | `+3.76 pp` | `0.0005` | `0.0307` |
| 12 | `#44` | `P5` | `0.0377` | `55.46%` | `53.91%` | `-0.0332` | `+3.12 pp` | `0.0005` | `0.0307` |
| 13 | `#13` | `P7` | `0.0370` | `55.18%` | `53.42%` | `-0.0257` | `+2.87 pp` | `0.0005` | `0.0307` |
| 14 | `#11` | `Pz` | `0.0358` | `54.58%` | `53.15%` | `-0.0149` | `+2.44 pp` | `0.0005` | `0.0307` |
| 15 | `#19` | `TP10` | `0.0341` | `54.13%` | `52.59%` | `-0.0243` | `+2.06 pp` | `0.0005` | `0.0307` |
| 62 | `#32` | `AF3` | `0.0069` | `39.73%` | — | `-0.0549` | `-7.01 pp` | — | — |
| 63 | `#61` | `AF4` | `0.0068` | `39.73%` | — | `-0.0549` | `-8.03 pp` | — | — |

![Individual UBM Token Information Heatmap & Scalp Topography](assets/stage7_8/fig_ubm_token_heatmap.png)

### Per-Subject Results (All 9 Subjects Independently, §2 & §16)

| Subject | CV Eff Rank (`A2` / `A4` / `A5`) | `A4` 1-Trial ICC | Avg 2-Way: `P0` / `P2` / `P3` | Avg 2-Way: `P4` / `P5` / `P6_raw` | Avg Cos: `P4` / `P5` | First 2-Way: `P4` / `P5` / `P6_raw` | Matched-Distractor Full (`nocnc`, Avg) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sub-01` | `59.8 / 7.09 / 6.06` | `0.211` | `40.26 / 48.89 / 51.31%` | `70.83 / 75.70 / 85.73%` | `0.0752 / 0.1106` | `64.27 / 69.72 / 75.64%` | `77.26%` |
| `sub-02` | `22.8 / 6.36 / 5.48` | `0.207` | `40.06 / 47.40 / 44.24%` | `53.14 / 72.50 / 83.74%` | `0.0346 / 0.1018` | `52.62 / 68.34 / 75.18%` | `74.86%` |
| `sub-03` | `44.2 / 8.07 / 6.85` | `0.228` | `41.95 / 50.15 / 53.74%` | `71.08 / 73.78 / 85.00%` | `0.0749 / 0.1042` | `63.46 / 68.60 / 76.17%` | `75.45%` |
| `sub-04` | `31.6 / 8.41 / 7.27` | `0.204` | `40.60 / 52.52 / 54.58%` | `73.24 / 74.19 / 84.69%` | `0.0812 / 0.1062` | `63.90 / 68.96 / 75.48%` | `77.65%` |
| `sub-05` | `35.1 / 6.99 / 5.89` | `0.198` | `40.05 / 51.03 / 54.10%` | `70.25 / 71.48 / 82.62%` | `0.0749 / 0.0961` | `62.94 / 67.66 / 73.33%` | `73.09%` |
| `sub-06` | `37.6 / 6.92 / 5.85` | `0.285` | `46.57 / 55.37 / 58.71%` | `73.98 / 79.50 / 85.28%` | `0.0849 / 0.1183` | `65.02 / 72.49 / 77.69%` | `75.33%` |
| `sub-07` | `36.5 / 6.97 / 5.96` | `0.271` | `51.03 / 51.73 / 56.96%` | `73.21 / 79.12 / 86.12%` | `0.0832 / 0.1216` | `66.21 / 73.12 / 78.52%` | `77.35%` |
| `sub-08` | `73.3 / 8.38 / 7.10` | `0.294` | `42.39 / 53.18 / 55.29%` | `75.17 / 79.85 / 87.53%` | `0.0964 / 0.1235` | `68.74 / 73.86 / 80.21%` | `79.38%` |
| `sub-09` | `99.0 / 7.15 / 6.09` | `0.198` | `39.69 / 46.95 / 41.98%` | `54.64 / 72.48 / 83.81%` | `0.0372 / 0.0978` | `52.45 / 68.24 / 75.07%` | `74.50%` |
| **Macro** | **`48.9 / 7.37 / 6.28`** | **`0.233`** | **`42.51 / 50.80 / 52.32%`** | **`68.39 / 75.40 / 84.95%`** | **`0.0714 / 0.1089`** | **`62.18 / 70.11 / 76.37%`** | **`76.10%`** |

---

## Phases B & C — Spectral Filtering, Spatial DCT Compression & Frozen Generative Reconstruction (§7–§10)

### §7.1–§7.4. Global PCA Basis, Independent Six-Band Shrinkage & Native Full-Space Latent Fidelity

- **`train_fit` PCA (`n = 9,150`):** `orthonormality_max_err = 2.89e-15`, `roundtrip_max_abs_err = 2.15e-06`, `|mu - mu_saved| = 6.16e-09`.
- **Independent `mapper_holdout` calibration (`1,830` unique stimuli, equal subject & stimulus weighting, `zero_eval_overlap_verified = true`, zero clamping needed):**
  - First-trial gains `w_unclipped == w_applied`: `[0.6350, 0.3309, 0.2046, 0.1389, 0.0822, 0.0255]`
  - Averaged gains `w_unclipped == w_applied`: `[0.7287, 0.3854, 0.2428, 0.1661, 0.0986, 0.0311]`

| Variant | Regime | Full-Space Cos | Full-Space MSE | OOS R² | Gallery 2-Way | Top-1 | Top-10 | Median Rank | Mean Norm |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `G0` Unmodified | First | `0.0693` | `0.4114` | `-0.0544` | **`76.37%`** | `1.04%` | `7.02%` | `179.6` | `5.36` |
| `G1` PCA 1–256 | First | `0.0774` | `0.4017` | `-0.0296` | `75.79%` | `0.97%` | `6.61%` | `190.7` | `4.55` |
| `G2` 6-Band Shrink | First | **`0.0937`** | **`0.3869`** | **`+0.0083`** | `73.18%` | `0.61%` | `5.03%` | `220.8` | `1.58` |
| `G3` Norm-Restored | First | **`0.0937`** | `0.4056` | `-0.0395` | `73.18%` | `0.61%` | `5.03%` | `220.8` | `5.36` |
| `G0` Unmodified | Avg | `0.1007` | `0.3910` | `-0.0022` | **`84.95%`** | `1.92%` | `12.40%` | `94.8` | `3.59` |
| `G1` PCA 1–256 | Avg | `0.1093` | `0.3879` | `+0.0058` | `84.08%` | `1.78%` | `11.44%` | `103.5` | `3.15` |
| `G2` 6-Band Shrink | Avg | **`0.1263`** | **`0.3850`** | **`+0.0132`** | `80.43%` | `0.93%` | `7.70%` | `143.6` | `1.34` |
| `G3` Norm-Restored | Avg | **`0.1263`** | `0.3871` | `+0.0080` | `80.43%` | `0.93%` | `7.70%` | `143.6` | `3.59` |

![PCA Band Alignment & Calibrated Shrinkage Gains](assets/stage7_8/fig_pca_band_alignment_and_gains.png)
![Spatial 4x4 2D DCT Target vs Predicted Energy](assets/stage7_8/fig_spatial_dct_energy.png)

### §9–§10. Frozen Generative Reconstruction Matrix (`sub-01, sub-05, sub-09` × `128` stimuli × `3` seeds = `11,520` images)

- **Mandatory §9 `R0` Reproduction Gate:** `ConvNeXt 2-way = 56.85%` (ref `56.91%`, `|diff| = 0.059 pp <= 0.10 pp`), `Pixel r = 0.1671` (ref `0.1670`), `SSIM = 0.2353` (ref `0.2353`), `DINO 2-way = 61.22%` (ref `61.23%`) — **PASS**.

#### Predicted Variants (`R0..R6` & Stage 7.2 Locked Reference, Macro Across 3 Subjects)

| ID | Global / Spatial | ConvNeXt 2-Way | Δ ConvNeXt vs `R0` `[95% CI]` (`p_Holm`) | ConvNeXt Cos | DINO 2-Way | Δ DINO vs `R0` `[95% CI]` | DINO Cos | Top-1 / Top-10 | Med Rank | Pixel r | SSIM | Diversity | Seed Cons | Max Hub |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`R0`** | `G0 / S0` (Locked) | `56.85%` | — | `0.3163` | `61.22%` | — | `0.0312` | `0.52% / 3.91%` | `404.1` | `0.1671` | `0.2353` | `0.6796` | `0.6461` | `12.76%` |
| `R1` | `G1 / S0` (PCA256) | `56.65%` | `-0.20 pp [-0.97, +0.61]` (`1.000`) | `0.3149` | `61.45%` | `+0.23 pp [-0.56, +1.04]` | `0.0318` | `0.69% / 3.99%` | `399.6` | `0.1594` | `0.2331` | `0.6784` | `0.6194` | `14.67%` |
| `R2` | `G2 / S0` (Shrink) | `54.64%` | **`-2.21 pp [-3.61, -0.80]` (`0.0195`)** | `0.3043` | `58.80%` | `-2.43 pp [-3.88, -0.99]` | `0.0248` | `0.52% / 2.69%` | `448.3` | `0.1235` | `0.2136` | `0.6740` | `0.5411` | `15.02%` |
| `R3` | `G3 / S0` (NormShr) | `56.77%` | `-0.08 pp [-1.25, +1.11]` (`1.000`) | `0.3270` | **`61.97%`** | `+0.75 pp [-0.44, +1.99]` | `0.0340` | `0.52% / 3.91%` | `393.6` | `0.1596` | `0.2359` | `0.6653` | `0.6281` | `14.93%` |
| `R4` | `G0 / S1` (3 DCT) | `55.75%` | **`-1.10 pp [-1.78, -0.46]` (`0.0059`)** | `0.3113` | `61.01%` | `-0.21 pp [-0.85, +0.44]` | `0.0309` | `0.43% / 3.91%` | `410.3` | `0.1686` | `0.2329` | `0.6836` | `0.6420` | `13.28%` |
| `R5` | `G0 / S2` (5 DCT) | `56.46%` | `-0.39 pp [-0.90, +0.11]` (`0.516`) | `0.3146` | `61.31%` | `+0.08 pp [-0.36, +0.53]` | `0.0315` | `0.00% / 4.17%` | `392.6` | `0.1668` | `0.2349` | `0.6819` | `0.6445` | `12.41%` |
| `R6` | `G3 / S2` (Comb) | `56.32%` | `-0.53 pp [-1.74, +0.70]` (`1.000`) | `0.3274` | `61.74%` | `+0.52 pp [-0.63, +1.69]` | `0.0336` | `0.61% / 3.99%` | `387.1` | `0.1596` | `0.2353` | `0.6643` | `0.6300` | `15.62%` |
| `S72` | Stage 7.2 Locked | `57.03%` | — | `0.3300` | `63.05%` | — | `0.0365` | `0.69% / 3.73%` | `358.9` | `0.1596` | `0.2437` | `0.6573` | `0.6575` | `18.66%` |

#### Per-Subject Phase C Breakdown (`ConvNeXt 2-Way / DINO 2-Way / Pixel r / SSIM`)

| ID | `sub-01` | `sub-05` | `sub-09` |
|---|---:|---:|---:|
| `R0` | `57.70% / 61.42% / 0.1171 / 0.2231` | `56.43% / 61.15% / 0.2146 / 0.2430` | `56.42% / 61.09% / 0.1695 / 0.2398` |
| `R1` | `57.82% / 61.35% / 0.1186 / 0.2223` | `55.77% / 62.04% / 0.1981 / 0.2407` | `56.35% / 60.97% / 0.1614 / 0.2362` |
| `R2` | `55.04% / 61.31% / 0.1088 / 0.2104` | `54.03% / 58.08% / 0.1366 / 0.2197` | `54.85% / 57.00% / 0.1251 / 0.2108` |
| `R3` | `56.97% / 61.59% / 0.1200 / 0.2277` | `55.81% / 62.18% / 0.2019 / 0.2423` | `57.54% / 62.15% / 0.1569 / 0.2378` |
| `R4` | `55.93% / 61.18% / 0.1169 / 0.2209` | `55.57% / 61.56% / 0.2147 / 0.2404` | `55.75% / 60.28% / 0.1741 / 0.2375` |
| `R5` | `56.58% / 61.50% / 0.1164 / 0.2229` | `56.13% / 61.67% / 0.2144 / 0.2424` | `56.68% / 60.75% / 0.1696 / 0.2393` |
| `R6` | `56.15% / 61.55% / 0.1192 / 0.2271` | `55.27% / 62.05% / 0.2023 / 0.2416` | `57.55% / 61.62% / 0.1571 / 0.2372` |
| `S72` | `57.22% / 64.42% / 0.1260 / 0.2392` | `57.21% / 62.53% / 0.1709 / 0.2439` | `56.66% / 62.21% / 0.1819 / 0.2480` |

#### §8.2 Mandatory Oracle Controls (Unit Scaling, `128` Stimuli × `3` Seeds)

| Oracle | GT Spatial Energy Retained | ConvNeXt 2-Way (Δ vs `S0`) | ConvNeXt Cos | DINO 2-Way (Δ vs `S0`) | DINO Top-1 / Top-10 | Med Rank | Pixel r (Δ vs `S0`) | SSIM (Δ vs `S0`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `O_G_S0` (GT G + 15 DCT) | `100.00%` | `98.29%` | `0.6860` | `99.99%` | `96.35% / 99.74%` | `1.0` | `0.5959` | `0.3162` |
| `O_G_S2` (GT G + 5 DCT) | `69.71%` | `97.77%` (`-0.52 pp`) | `0.6513` | `99.97%` (`-0.02 pp`) | `91.41% / 99.22%` | `1.0` | `0.5472` (`-0.0487`) | `0.2970` (`-0.0192`) |
| `O_G_S1` (GT G + 3 DCT) | `54.79%` | `97.03%` (`-1.26 pp`) | `0.6395` | `99.93%` (`-0.06 pp`) | `86.72% / 97.92%` | `1.0` | `0.5074` (`-0.0885`) | `0.2870` (`-0.0292`) |
| **`O_Z_S0` (Zero G + 15 DCT)** | `100.00%` | **`89.12%`** | `0.4920` | **`97.35%`** | **`53.39% / 76.82%`** | **`1.3`** | **`0.4100`** | **`0.2254`** |
| **`O_Z_S2` (Zero G + 5 DCT)** | `69.71%` | **`80.14%` (`-8.98 pp`)** | `0.3904` | **`92.66%` (`-4.69 pp`)** | **`16.15% / 44.01%`** | **`14.2`** | **`0.3339` (`-0.0761`)** | **`0.1856` (`-0.0398`)** |
| **`O_Z_S1` (Zero G + 3 DCT)** | `54.79%` | **`76.27%` (`-12.85 pp`)** | `0.3699` | **`86.10%` (`-11.25 pp`)** | **`10.94% / 26.82%`** | **`51.2`** | **`0.2827` (`-0.1273`)** | **`0.1651` (`-0.0603`)** |

![Reconstruction Metrics by Variant & Oracle Spatial Ceiling](assets/stage7_8/fig_reconstruction_variants.png)

---

## Phase D — What Is EEG Actually Predicting? (§11 Low-Level Visual Audit & Matched-Distractor Retrieval)

### §11.1. Predictability of 20 Deterministic RGB Descriptors (Cross-Fitted Linear Probes, Averaged EEG, 9-Subject Macro)

- **Overall mean across 20 descriptors (First-trial -> Averaged):**
  - `A0` EEG: `r = 0.149 (R² = -0.136)` -> `r = 0.258 (R² = +0.073)`
  - `A2` Adapted Full Tokens: `r = 0.297 (R² = -0.054)` -> `r = 0.431 (R² = +0.205)`
  - `A4` Attentive Pool: `r = 0.384 (R² = +0.112)` -> `r = 0.489 (R² = +0.265)`
  - `A5` Direct DINO Global: `r = 0.379 (R² = +0.099)` -> `r = 0.487 (R² = +0.263)`
  - `A6` Direct DINO Spatial: `r = 0.357 (R² = +0.055)` -> `r = 0.473 (R² = +0.249)`

| Descriptor | `A0` EEG (`r / R²`) | `A2` Full Tok (`r / R²`) | `A4` Attn Pool (`r / R²`) | `A5` DINO Global (`r / R²`) | `A6` DINO Spatial (`r / R²`) |
|---|---:|---:|---:|---:|---:|
| `edge_density` | `+0.506 / +0.254` | `+0.703 / +0.489` | **`+0.745 / +0.554`** | `+0.743 / +0.552` | `+0.730 / +0.534` |
| `sobel_edge_energy` | `+0.414 / +0.174` | `+0.610 / +0.370` | **`+0.663 / +0.439`** | `+0.661 / +0.436` | `+0.646 / +0.418` |
| `grayscale_entropy` | `+0.396 / +0.160` | `+0.589 / +0.347` | `+0.638 / +0.406` | **`+0.638 / +0.407`** | `+0.629 / +0.396` |
| `vert_grad_energy` | `+0.375 / +0.145` | `+0.557 / +0.311` | **`+0.617 / +0.380`** | `+0.615 / +0.377` | `+0.602 / +0.363` |
| `horiz_grad_energy` | `+0.336 / +0.116` | `+0.518 / +0.268` | **`+0.574 / +0.329`** | `+0.572 / +0.327` | `+0.559 / +0.313` |
| `fft_low_energy` | `+0.324 / +0.107` | `+0.512 / +0.263` | **`+0.566 / +0.320`** | `+0.565 / +0.319` | `+0.548 / +0.302` |
| `mean_b` | `+0.294 / +0.089` | `+0.489 / +0.242` | **`+0.562 / +0.316`** | `+0.558 / +0.312` | `+0.541 / +0.296` |
| `mean_luminance` | `+0.260 / +0.068` | `+0.481 / +0.233` | **`+0.559 / +0.313`** | `+0.556 / +0.310` | `+0.529 / +0.283` |
| `mean_g` | `+0.253 / +0.064` | `+0.473 / +0.226` | **`+0.555 / +0.308`** | `+0.551 / +0.305` | `+0.526 / +0.280` |
| `fft_mid_energy` | `+0.312 / +0.099` | `+0.489 / +0.241` | **`+0.548 / +0.300`** | `+0.546 / +0.298` | `+0.532 / +0.284` |
| `foreground_occupancy` | `+0.331 / +0.112` | `+0.496 / +0.246` | **`+0.544 / +0.296`** | `+0.543 / +0.295` | `+0.539 / +0.291` |
| `mean_saturation` | `+0.230 / +0.050` | `+0.424 / +0.181` | **`+0.503 / +0.251`** | `+0.500 / +0.249` | `+0.480 / +0.231` |
| `fft_high_energy` | `+0.259 / +0.064` | `+0.439 / +0.194` | **`+0.501 / +0.250`** | `+0.500 / +0.250` | `+0.477 / +0.229` |
| `mean_r` | `+0.210 / +0.039` | `+0.413 / +0.173` | **`+0.490 / +0.241`** | `+0.488 / +0.240` | `+0.454 / +0.209` |
| `colorfulness` | `+0.197 / +0.034` | `+0.395 / +0.157` | **`+0.480 / +0.229`** | `+0.478 / +0.227` | `+0.460 / +0.213` |
| `luminance_std` | `+0.164 / +0.012` | `+0.344 / +0.119` | **`+0.441 / +0.194`** | `+0.438 / +0.193` | `+0.402 / +0.165` |
| `center_vs_periphery_luma_diff` | `+0.078 / -0.029` | `+0.196 / +0.021` | **`+0.254 / +0.068`** | `+0.248 / +0.063` | `+0.232 / +0.056` |
| `center_vs_periphery_contrast` | `+0.061 / -0.038` | `+0.172 / +0.005` | **`+0.231 / +0.055`** | `+0.229 / +0.053` | `+0.229 / +0.052` |
| `edge_com_y` | `+0.104 / -0.017` | `+0.199 / +0.023` | `+0.206 / +0.044` | `+0.201 / +0.041` | **`+0.230 / +0.054`** |
| `edge_com_x` | `+0.056 / -0.040` | **`+0.131 / -0.013`** | `+0.109 / +0.009` | `+0.105 / +0.006` | `+0.107 / +0.006` |

### §11.2. 21-Way Matched-Distractor DINO Identification (9-Subject Macro, Identical Candidate Sets Across Variants)

| Variant | Regime | Exclusion | Random 20 (`2w / Top1 / Rank`) | Luma+Contrast (`2w / Top1 / Rank`) | Texture+Edge (`2w / Top1 / Rank`) | **Full 20 Descriptors (`2w / Top1 / Rank`)** | Shuffled Null (Full) |
|---|---|---|---:|---:|---:|---:|---:|
| **Stage 7.6b Direct** | Avg | Same-Stim | `85.09% / 32.9% / 3.98` | `80.57% / 25.0% / 4.89` | `77.43% / 21.9% / 5.51` | **`76.05% / 18.8% / 5.79`** | `49.6%` |
| **Stage 7.6b Direct** | Avg | Same-Concept | `84.77% / 31.5% / 4.05` | `80.63% / 25.2% / 4.87` | `77.48% / 22.2% / 5.50` | **`76.10% / 19.1% / 5.78`** | `49.6%` |
| **Stage 7.6b Direct** | First | Same-Concept | `76.17% / 20.9% / 5.77` | `72.59% / 16.9% / 6.48` | `69.61% / 15.0% / 7.08` | **`68.57% / 12.8% / 7.29`** | `49.8%` |
| Stage 7.2 Ridge | Avg | Same-Concept | `77.08% / 17.8% / 5.58` | `72.19% / 15.0% / 6.56` | `67.49% / 12.3% / 7.50` | `66.52% / 10.4% / 7.70` | `49.5%` |
| Stage 7.2 Ridge | First | Same-Concept | `72.15% / 14.6% / 6.57` | `68.01% / 12.5% / 7.40` | `64.04% / 10.2% / 8.19` | `63.12% / 8.6% / 8.38` | `49.7%` |
| `P5` Attn Pool Probe | Avg | Same-Concept | `75.19% / 15.8% / 5.96` | `69.71% / 12.7% / 7.06` | `64.93% / 9.4% / 8.01` | `63.16% / 7.5% / 8.37` | `49.6%` |
| `P4` Full Tok Probe | Avg | Same-Concept | `68.24% / 12.6% / 7.35` | `65.23% / 11.1% / 7.95` | `62.08% / 9.2% / 8.58` | `60.99% / 7.4% / 8.80` | `49.7%` |

![Matched-Distractor DINO Identification](assets/stage7_8/fig_matched_distractor_id.png)

---

## §12. Mandatory Visual Reconstruction Grids (`sub-01`, Exact Stage 7.7 24- & 12-Stimulus Cohorts)

### Grid A — Predicted Reconstructions (10 Columns: GT, GT Oracle, Stage 7.2 Locked, R0, R1, R2, R3, R4, R5, R6)

- Full 24-row composite: `docs/assets/stage7_8/grid_a_24_10col_sub01.jpg`

![Grid A Part 1 (Q1-Q2, 12 Stimuli)](assets/stage7_8/grid_a_part1_q1q2_sub01.jpg)
![Grid A Part 2 (Q3-Q4, 12 Stimuli)](assets/stage7_8/grid_a_part2_q3q4_sub01.jpg)

### Grid B — Spatial Compression Ceiling (7 Columns: GT, GT G + S0/S1/S2, Zero G + S0/S1/S2)

- Full 24-row composite: `docs/assets/stage7_8/grid_b_spatial_ceiling_sub01.jpg`

![Grid B Part 1 (Q1-Q2, 12 Stimuli)](assets/stage7_8/grid_b_part1_q1q2_sub01.jpg)
![Grid B Part 2 (Q3-Q4, 12 Stimuli)](assets/stage7_8/grid_b_part2_q3q4_sub01.jpg)

### Grid C — 3-Seed Stability (`R0` vs `R6`, Exact Stage 7.7 12-Stimulus Cohort)

![Grid C 3-Seed Stability R0 vs R6](assets/stage7_8/grid_c_3seed_r0_vs_r6_sub01.jpg)

---

## §13. Predefined Architectural Decision Rules Audit

| Predefined Rule | Stage 7.8 Evidence | Triggered? | Action |
|---|---|---|---|
| Full adapted tokens substantially outperform attentive pooling (`+0.01 cos` OR `+2 pp`, pos CI, `>= 7/9` subj, no `K=256` contradiction) | Opposite direction: `P4 - P5 = -0.0394 / -0.0375 cos`, `-7.93 / -7.00 pp`, `0/9` subjects (`K=256`: `-11.30 pp`, `0/9`) | **NO** | **Do NOT replace attentive pooling with multi-query readout** |
| Frozen tokens outperform adapted tokens | Opposite: `P4 - P2 = +11.63 / +17.59 pp`, `9/9` subjects (`p = 0.0002`) | **NO** | Keep LoRA + subject-affine adaptation |
| Preprocessed EEG outperforms both UBM reps | Opposite: `P2 - P0 = +7.73 / +8.29 pp` (`9/9` avg); `P4 - P0 = +25.88 pp` | **NO** | Retain UBM; do not pivot to ZUNA |
| All UBM representations perform similarly / pooling does not lose signal | Attentive pooling outperforms full tokens & mean pooling across all 9 subjects; `76.7%` of single-trial `A4` variance is repetition noise | **YES** | **Retain existing attentive pooling; prioritize repetition-aware supervision** |
| `G2` or `G3` improves reconstruction | `R2`: `-2.21 pp` (`p_Holm = 0.0195`); `R3`: `-0.08 pp` (`p_Holm = 1.0000`) | **NO** | Do NOT adopt post-hoc spectral shrinkage |
| `S2` preserves oracle and predicted quality | Combined oracle `-0.52 pp`, `Top-1 -4.94 pp`, `pix -0.0487`; **Zero-global oracle `-8.98 pp` ConvNeXt, `-37.24 pp` Top-1, `-0.0761` pix** | **NO** | — |
| `S2` damages oracle reconstruction substantially | **Yes** (`O_Z_S0 -> O_Z_S2`: `-8.98 pp` ConvNeXt, `-32.81 pp` Top-10, `30.3%` GT spatial energy lost) | **YES** | **Preserve full 4×4 (15-mode) spatial representation** |
| Matched-distractor ID approaches chance | Opposite: `76.10%` avg / `68.57%` first-trial vs `49.6%` null (`~74%` of above-chance ID preserved) | **NO** | — |
| Matched-distractor ID remains strong | **Yes** (`76.10%` avg, `19.1%` Top-1 of 21 even excluding same THINGS concept) | **YES** | **Investigate preservation of semantic information through reconstruction** |

---

## Engineering Receipts, Resource Usage & Termination Confirmation

### Automated Test Receipts (`21 / 21 PASSED`)

Command:
```bash
OPENBLAS_NUM_THREADS=1 .venv-ubm/bin/python -m pytest -v \
  tests/test_stage7_8_information.py \
  tests/test_stage7_8_spectral.py \
  tests/test_stage7_7_diagnostics.py
```
Result: **`21 passed, 1 warning in 10.10s`** — covering frozen vs adapted isolation, exact token reproduction, stimulus-disjoint folds, repetition leakage prevention, training-only normalization, dual vs primal ridge equivalence (unweighted & weighted), matched-capacity `K=256` PCA isolation, exact dual-Gram cross-repetition covariance, cross-session reliability, synthetic known-signal recovery, PCA round-trip identity, independent shrinkage calibration isolation, DCT round-trip & zero-mean mask enforcement, norm restoration, locked latent parity, matched-distractor exclusion, paired evaluation consistency, and zero sealed evaluation.

### Compute, Cost & GPU Termination Confirmation

- **RunPod GPU instance:** `vzv5e89kj4oskb` (`mindeye-stage7-8-gpu-l4`), `1× NVIDIA L4 24GB`, `25 vCPUs`, `100 GB RAM`, `$0.69/hr` Secure Cloud (`EUR-IS-1`), attached to persistent volume `jbezk2z5k3` (`/workspace`).
- **Execution wall times:**
  - Phase A `--mode extract` (all 9 subjects, all repetitions + `mapper_holdout` + `dev_calib` + token audit): **`254.0 s`** (`4.2 min`).
  - Phase B/C full (`11,520` DiT-DH-XL + Base RAE images @ `5.04 img/s`, 6 oracles, Grids A/B/C, 3 plots): **`3,473.1 s`** (`57.9 min`).
  - Phase A/D full (`9` subjects, `20` CV partitions, `100` matched permutations, all `63` tokens, 20 RGB descriptors, matched-distractor retrieval, 4 plots; hybrid 1 GPU + 5 parallel CPU workers): **`8,350.4 s`** (`139.2 min`).
- **Account balance & spend:** Start `$17.38` -> Final **`$10.22`** (total spend **`$7.16`**; includes ~5.0h active compute + ~5.0h idle before session resume).
- **GPU termination confirmation:** Pod `vzv5e89kj4oskb` **permanently terminated** (`delete-pod` -> `HTTP 204`); live `list-pods` verified **0 running pods** (all 8 remaining historical pods are `EXITED`, `$0.00/hr` GPU spend).
- **Stop condition respected:** Stopped cleanly after Stage 7.8. Zero neural training, zero Stage 7.9 implementation, zero ZUNA integration, and zero sealed evaluation performed.
