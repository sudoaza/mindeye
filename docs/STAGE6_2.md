# MindEye — Stage 6.2: Fix, Stabilize, Optimize (Canonical Native-RAE Reconstruction)

**Base commit:** `2731000` (branch `dev/ubm-minimal`).  
**Canonical architecture:** `EEG → UBM → native DINOv2-Large patches [B, 1024, 16, 16] → frozen RAE decoder (decode_raw) → image`.  
**No CLIP conditioning, SDXL, global-to-spatial expansion, or auxiliary inference inputs.**  
**Official THINGS test split:** remains **closed and untouched** (`reserved_test_image_count = 0`).  
**Final Promotion Gate Verdict:** **DO NOT PROMOTE `R1` — RETAIN STAGE 6.1 RUN A AS SEMANTIC INCUMBENT.** (No follow-up GPU experiment was started.)

---

## Executive Summary

Stage 6.2 restored the canonical direct native-RAE reconstruction pipeline (`EEG → UBMDownstreamModel.forward_tokens() → ReconstructionFirstReadout → RecoveryRAE("large").decode_raw()`), resolved every cache/binding/geometry/reload integrity requirement, reproduced the 12-image native RAE oracle prior to training, trained exactly two matched readouts (`R0`: frozen original `UBM Base v0.1`; `R1`: frozen Stage 6.1 Run A0 LP-LoRA `8ec827fa...`), fitted exact two-scalar `dev_calib` amplitude gains, and evaluated both single-trial (`val_holdout`, `n = 2,925` unique images) and trial-averaged (`val_multirep`, `n = 2,977` unique images) development galleries plus `76` rendered reconstructions (`12` historical cohort + `64` additional shared validation images sampled with seed `20260501`).

1. **All pre-training and post-execution integrity checks passed with zero discrepancies:**
   - Pre-training 12-image native RAE-Large (`de59cdf32cc515014081afcfc3ec24d82605b7fb`) oracle: **`pixel_pearson_r = 0.8630`** (req `≥ 0.85`) and **`ssim = 0.4377`** (req `≥ 0.43`).
   - Exact zero image-ID and zero JPEG content-SHA256 overlap across `train_fit` (`9,150`), `dev_select` (`1,144`), `dev_calib` (`1,144`), and `dev_eval_union` (`2,977`); `14,415` unique images in the FP16 native RAE target bank.
   - Empirical input-perturbation verification proved native UBM token ordering `C = 63, T = 1, D = 768, order = channel_then_time` for both `R0` (`peak_c0_t0 = 0` at `29.39×` median, `peak_clast_t0 = 62` at `22.09×`) and `R1` (`peak_c0_t0 = 0` at `22.84×`, `peak_clast_t0 = 62` at `14.38×`), derived directly from actual 63-channel EEG inputs without assuming the historical PO19 montage.
   - Frozen UBM (`R0`, `R1`) and frozen RAE state hashes matched bit-for-bit before and after execution; identical `ReconstructionFirstReadout` initialization (`init_parameters_sha256 = be08cd86a300ee77...`) verified across `R0` and `R1`; checkpoint reload verification achieved **`reload_max_abs_diff = 0.0`** on both runs; pure FP32 with `TF32_matmul = False` and `TF32_cudnn = False`.
2. **In native DINOv2-Large latent space, `R1` (A0 LP-LoRA) statistically significantly outperforms `R0` (UBM v0.1) and every control (`train_mean`, `shuffled`, `random`, `wrong_position`) across both single-trial and trial-averaged galleries:**
   - On `val_multirep` (trial-averaged, `n = 2,977`): `R1` lowers `global_nmse` (`0.98792` vs `0.99160`, `Δ = -0.00368`, 95% CI `[-0.00412, -0.00324]`) and `spatial_nmse` (`0.99980` vs `1.00010`, `Δ = -0.00030`, CI `[-0.00033, -0.00027]`), raises `global_centered_cos` (`0.1275` vs `0.1131`), `patch_centered_cos` (`0.0698` vs `0.0619`), correct-vs-permuted spatial localization (`62.62%` vs `50.65%` wrong-position; margin `+0.0323` vs `R0` `+0.0285`, CI `[+0.0033, +0.0044]`), exact-image retrieval (`pairwise_2way = 78.59%` vs `75.84%`, `median_rank = 392` vs `496` out of `2,977`), and representation `effective_rank` (`5.92` vs `4.20`).
   - On `val_holdout` (single-trial, `n = 2,925`): the exact same statistically significant ordering holds (`pairwise_2way = 71.55%` vs `69.75%`, `spatial_nmse = 1.00069` vs `1.00076`, CI `[-0.000122, -0.000014]`).
3. **In decoded pixel space (`n = 76` rendered images), direct `decode_raw()` fails the promotion gate and collapses visually to near-mean beige/grey textures:**
   - Under MSE/NMSE regression at single-trial EEG SNR (`patch_centered_cos ≈ 0.05–0.07`), predicted spatial residuals retain only **`2.5%–3.4%`** of true DINOv2-Large spatial RMS (`residual_rms_ratio = 0.0339` 1-trial / `0.0253` avg for `R1`, vs `target_spatial_rms = 0.857`).
   - Fitting the exact Section 4 closed-form NMSE-optimal scalar gains on `dev_calib` yields **shrinkage factors `< 1.0`** (`R0: gain_global = 0.8977, gain_spatial = 0.9354`; `R1: gain_global = 0.8047, gain_spatial = 0.8103`), pulling predictions *closer* to `y_mean` (`R1-Cal` `residual_rms_ratio = 0.0274` 1-trial / `0.0205` avg).
   - Passed directly into the frozen deterministic RAE decoder, both raw and calibrated EEG predictions decode to near-mean textures (`pixel_pearson_r = 0.185–0.188` vs `train_mean = 0.1903`; `ssim = 0.363–0.365` vs `train_mean = 0.3652`; `convnext_pairwise_2way ≈ 49.3%–50.6%` vs `100.0%` oracle).
   - **Promotion Gate:** On `val_multirep` (trial-averaged), `R1` and `R1-Cal` pass 5/6 criteria (beating `R0`, `train_mean`, and `shuffled` on latent `spatial_nmse`, and beating `train_mean` and `shuffled` on decoded `pixel_residual_pearson_r` with 95% CIs excluding zero), but **fail `beats_r0_decoded_residual_spatial_corr`** (`R1` `+0.0308` vs `R0` `+0.0212`, `Δ = +0.0096`, 95% CI `[-0.0101, +0.0280]`; `R1-Cal` `Δ = +0.0070`, CI `[-0.0110, +0.0257]`). On `val_holdout` (single-trial), `R1` and `R1-Cal` pass all 3 latent `spatial_nmse` criteria but fail all 3 decoded residual spatial correlation CIs.
   - **Action taken:** **`R1` is NOT promoted.** Stage 6.1 Run A is retained as the semantic incumbent, the failure is documented here, and temporary GPU compute (`wvo3schae1utwi`) was terminated immediately after artifact verification.

---

## 1. Architecture, Configuration, and Reusable Implementation

### Code & Test Artifacts
- `src/mindseye/stage6_2_rae.py` — Stage 6.2 contract primitives: SHA-256 state/tensor verification (`model_state_dict_sha256`, `assert_all_frozen`, `tensor_sha256`), empirical UBM token geometry verification (`verify_and_reshape_ubm_tokens`), disjoint image-ID & JPEG content-hash verification (`verify_disjoint_content_hashes`), sharded FP16 unique-image native RAE target bank (`BoundNativeRAETargetBank`), bound FP16 frozen UBM token cache (`build_ubm_token_binding`, `save_bound_ubm_tokens`, `load_bound_ubm_tokens`), streaming indexed `fit_reference_indexed`, exact Section 4 two-scalar nonnegative `dev_calib` gains (`fit_scalar_amplitude_gains_streaming`, `reconstruct_calibrated_grid`), image-ID derangement (`derange_by_image_id`), train-matched random UBM tokens (`sample_train_matched_random_tokens`), effective rank (`effective_rank_from_vectors`), 2,000-draw paired image-level bootstrap CIs (`paired_image_bootstrap_ci`), and the Stage 6.2 promotion gate (`evaluate_stage6_2_promotion_gate`).
- `scripts/run_stage6_2_native_rae.py` — Sequential Stage 6.2 orchestrator reusing `UBMDownstreamModel.forward_tokens()`, `ReconstructionFirstReadout`, `RecoveryRAE("large")`, and training/evaluation primitives from `scripts/train_stage3f_recovery.py` and `src/mindseye/stage5_gen.py`.
- `tests/test_stage6_2.py` — 14 CPU contract tests covering UBM token perturbation/reshaping, content-hash overlap rejection, RAE target bank binding & rejection of revision/hash mismatches, UBM token binding, streaming `fit_reference_indexed` parity, exact Section 4 two-scalar gain math (including zero-denominator & negative clamping), derangement, random token distribution matching, effective rank, paired bootstrap CIs, and promotion gate logic.
- `docs/assets/stage6_2/` — Complete machine-readable artifacts (`stage6_2_report.json`, `oracle_12_verification.json`, `per_image_metrics_1tr.csv`, `per_image_metrics_avg.csv`, `r0_ubm_v0_1/{curve,complete,gains}.json`, `r1_a0_lplora/{curve,complete,gains}.json`, and all 12 rendered preview grids under `docs/assets/stage6_2/grids/`).

### Fixed Configuration (Identical Across `R0` and `R1`)

| Parameter | Value |
|---|---|
| RAE model & pinned revision | `nyu-visionx/RAE-dinov2-wReg-large-ViTXL-n08` @ `de59cdf32cc515014081afcfc3ec24d82605b7fb` |
| Native target / decode API | `extract_rae_latent()["tokens"]` → `[B, 1024, 16, 16]`; `decode_raw()` directly |
| Readout module | `ReconstructionFirstReadout` (`n_channels=63`, `n_times=1`, `in_dim=768`, `out_dim=1024`, `grid_size=16`, `d_model=256`, `n_heads=8`, `n_layers=2`, `dropout=0.25`, `input_noise_std=0.1`) |
| Optimizer & schedule | `AdamW(lr=3e-4, weight_decay=0.05)`, cosine decay to `5%` (`min_lr=1.5e-5`), grad clip `1.0` |
| Training regime | `batch_size=32`, `epochs=12`, `seed=33`, pure FP32, `TF32_matmul=False`, `TF32_cudnn=False` |
| Loss & selection | `0.25 * global_nmse + spatial_nmse`; minimum combined loss on `dev_select` (earliest epoch on ties) |
| Reference statistics | Fitted exclusively on `train_fit` (`20,010` trials / `9,150` unique images) via streaming FP64/FP32 |
| Target/token storage | Frozen UBM tokens cached once in FP16; RAE targets stored once per unique image (`14,415`) in FP16 and gathered by image ID; batches streamed from CPU |
| Partition seed | `20260501` (exact Stage 6.1 EEG cache & image partitions; official test untouched) |

---

## 2. Integrity Verification, Hashes, and Pre-Training Oracle

### Cryptographic Bindings & Weight Immutability

| Artifact / Check | Verified Identity / Result |
|---|---|
| Stage 6.1 EEG cache (`neuro_cache_sha256`) | `d85d82b80aea3fa0c305e8d29db9ead601562f973b28a0c54d7c8b23caeb94c2` |
| Channel geometry (`63` ch, `channel_positions_sha256`) | `635c6785258c68a5461626bb7c9383e37b6f0ca5506d9d9d29b3df3a3d56034e` |
| Preprocessing digest | `785611183c74729711bb20e5cab6460512ff4d670990132d07482508b36655ab` |
| Partition overlap (`train_fit` / `dev_select` / `dev_calib` / `dev_eval_union`) | `9,150` / `1,144` / `1,144` / `2,977` unique images (`14,415` total); `zero_image_id_overlap = true`, `zero_content_sha256_overlap = true` |
| RAE weights file SHA-256 | `0f4e8338d995026119dcaaf6d341ec59e67a4419171da25654c66ccf002fc158` |
| RAE state SHA-256 (init = post-extract = post-decode) | `9ab871df115533ea1a31f6421b4983131cc11bfc7719ac6b96c7a58f6e6bbb05` (`rae_frozen_verified = true`) |
| RAE target bank binding (`14,415 × 1024 × 16 × 16` FP16) | `57b45cc87eb6a08d2bd50db2cb5a9280e7b6a8a85df2687ef8221ebd26e7ede8` |
| `R0` backbone checkpoint SHA-256 (`UBM Base v0.1`) | `cf760ba2d4dacf2bbb04d9b803d18f582850ec9afbe6996e6ab05fb62da91b7b` |
| `R0` UBM state SHA-256 (before = after) | `bb4645a32655fa10ce10a4a62a4ce631d8211098003a3c725e30470a2cd4a7ec` (`frozen_weights_verified_unchanged = true`) |
| `R0` token cache SHA-256 (`C=63, T=1, D=768`) | `e5ff883c80dfe0989b81c085da4dce8dde91f9c0fcf57c3939208de705ff9780` (binding `1210f94c43e02178...`) |
| `R1` backbone checkpoint SHA-256 (Stage 6.1 Run A0 LP-LoRA) | `8ec827fa2a5f97d3371ffbfc3248e84d0f757b5c6ff6cecd98b142246f0bf640` (**exact match to spec**) |
| `R1` UBM state SHA-256 (before = after) | `34bee29f47f47fa2a96a40e6c181dfaa71be5dd03813a2b70b0c7f41247f59d2` (`frozen_weights_verified_unchanged = true`) |
| `R1` token cache SHA-256 (`C=63, T=1, D=768`) | `cf09c892551969f995d17ba33e08169ea0867f402106d4a6907e741ce769ceb1` (binding `62e0a12ef8d575b7...`) |
| Shared `ReconstructionFirstReadout` init SHA-256 (`R0 == R1`) | `be08cd86a300ee7704f26647e1f5446fdf6353e157e8c1b371a837eb3565d67b` (`identical_readout_init_verified = true`) |
| `R0` best checkpoint SHA-256 (epoch 5) | `b5e1a2c209301ed56e224dc0f17c592b22591a1e9e0d3388ccac907359ad0c78` (`reload_max_abs_diff = 0.0`) |
| `R1` best checkpoint SHA-256 (epoch 5) | `37d11dd1d8ec4a5920887a53b701ed8df6b9e8de40c25bd1c3b5925b3212c10e` (`reload_max_abs_diff = 0.0`) |

### Pre-Training 12-Image Native RAE Oracle Verification

Executed prior to any target-bank extraction or training (`docs/assets/stage6_2/oracle_12_verification.json`):
- **Historical 12-image cohort (`n = 12`):** `pixel_pearson_r = 0.86297` (threshold `≥ 0.85` — **PASS**), `ssim = 0.43765` (threshold `≥ 0.43` — **PASS**), `pixel_mae = 0.08585`.
- **Full rendered cohort (`n = 76`):** `pixel_pearson_r = 0.87048`, `ssim = 0.51838`, `pixel_mae = 0.08158`, `pixel_residual_pearson_r = 0.86607`, `convnext_cos = 0.92952`, `convnext_pairwise_2way = 1.0000`.

---

## 3. Matched Readout Learning Curves & `dev_calib` Scalar Gains

Both `R0` and `R1` were trained for 12 epochs (`20,010` `train_fit` trials/epoch, `240,120` total presentations; identical per-epoch shuffle orders verified via `order_sha256`). Both reached their minimum `dev_select` (`n = 2,524` trials) combined loss at **Epoch 5** and overfit monotonically thereafter.

### Learning Curves (`dev_select` and `train_fit`)

| Epoch | LR | `R0` Train Loss | `R0` `dev_select` Loss (`g` / `s` NMSE) | `R1` Train Loss | `R1` `dev_select` Loss (`g` / `s` NMSE) |
|---:|---:|---:|---:|---:|---:|
| 1 | `3.00e-4` | `1.25276` | `1.25270` (`0.98855` / `1.00556`) | `1.25261` | `1.25210` (`0.98614` / `1.00556`) |
| 2 | `2.95e-4` | `1.24962` | `1.25109` (`0.98292` / `1.00536`) | `1.24869` | `1.25024` (`0.98030` / `1.00517`) |
| 3 | `2.81e-4` | `1.24792` | `1.24976` (`0.97861` / `1.00510`) | `1.24678` | `1.24913` (`0.97671` / `1.00495`) |
| 4 | `2.58e-4` | `1.24652` | `1.24926` (`0.97743` / `1.00491`) | `1.24509` | `1.24891` (`0.97691` / `1.00468`) |
| **5 ★** | `2.29e-4` | `1.24463` | **`1.24874` (`0.97609` / `1.00471`)** | `1.24281` | **`1.24840` (`0.97523` / `1.00459`)** |
| 6 | `1.94e-4` | `1.24239` | `1.24917` (`0.97770` / `1.00475`) | `1.23991` | `1.24914` (`0.97760` / `1.00474`) |
| 7 | `1.58e-4` | `1.23976` | `1.24886` (`0.97691` / `1.00464`) | `1.23674` | `1.24960` (`0.97866` / `1.00493`) |
| 8 | `1.21e-4` | `1.23699` | `1.25038` (`0.98102` / `1.00513`) | `1.23324` | `1.25089` (`0.98278` / `1.00520`) |
| 9 | `8.63e-5` | `1.23429` | `1.25109` (`0.98308` / `1.00532`) | `1.23026` | `1.25208` (`0.98555` / `1.00569`) |
| 10 | `5.67e-5` | `1.23203` | `1.25163` (`0.98490` / `1.00540`) | `1.22785` | `1.25260` (`0.98719` / `1.00580`) |
| 11 | `3.41e-5` | `1.23041` | `1.25234` (`0.98664` / `1.00568`) | `1.22605` | `1.25368` (`0.98984` / `1.00622`) |
| 12 | `1.99e-5` | `1.22938` | `1.25261` (`0.98761` / `1.00571`) | `1.22499` | `1.25376` (`0.99015` / `1.00622`) |

### `dev_calib` Closed-Form Two-Scalar Amplitude Gains (`n = 2,535` trials)

Using the exact Section 4 formula \(\text{gain} = \max\left(0, \frac{\sum \text{pred}\cdot\text{target}/\sigma^2}{\sum \text{pred}^2/\sigma^2}\right)\) on centered `decompose()` components with `train_fit`-only variance buffers:

| Run | `gain_global` | `gain_spatial` | `num_global / den_global` | `num_spatial / den_spatial` |
|---|---:|---:|---:|---:|
| `R0` (`UBM v0.1`) | **`0.89770`** | **`0.93542`** | `35,704.8 / 39,773.5` | `620,185.0 / 663,002.1` |
| `R1` (`A0 LP-LoRA`) | **`0.80470`** | **`0.81028`** | `47,056.5 / 58,476.8` | `882,361.0 / 1,088,962.2` |

**Key diagnostic:** Both fitted gains are strictly `< 1.0`. Because `R0` and `R1` already have mild epoch-5 over-dispersion relative to the Bayes-optimal single-trial MMSE slope on unseen `dev_calib` stimuli, the NMSE-optimal scalar gain *shrinks* predictions further toward `y_mean` (reducing single-trial `val_holdout` NMSE slightly, e.g. `R1` `global_nmse 0.99688 → 0.99550`, `spatial_nmse 1.00069 → 1.00060`, while slightly *increasing* trial-averaged `val_multirep` NMSE because averaging 4 trials already attenuates trial-level noise variance).

---

## 4. Native Latent-Space Evaluation (Full Development Galleries)

### A. Single-Trial Development Gallery — `val_holdout` (`3,283` trials, `2,925` unique images)

| Condition | Global NMSE ↓ | Spatial NMSE ↓ | Global Cent. Cos ↑ | Patch Cent. Cos ↑ | Residual Patch Cos (Correct vs Perm. Margin) ↑ | Residual Loc 2-Way ↑ | Residual RMS Ratio | Eff. Rank (`PR`) | Exact Retrieval 2-Way / MedRank / Top-10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `R0` (`UBM v0.1`) | `0.99786` | `1.00076` | `0.0863` | `0.0470` | `0.0212` (`+0.0213`) | `59.36%` | `0.0282` | `5.64` (`3.18`) | `69.75%` / `683.0` / `2.09%` |
| `R0-Cal` | `0.99734` | `1.00074` | `0.0863` | `0.0470` | `0.0212` (`+0.0213`) | `59.36%` | `0.0264` | `5.64` (`3.18`) | `69.75%` / `683.0` / `2.09%` |
| **`R1` (`A0 LP-LoRA`)** | `0.99688` | `1.00069` | **`0.0944`** | **`0.0516`** | **`0.0235` (`+0.0236`)** | **`59.45%`** | `0.0339` | **`7.91` (`4.58`)** | **`71.55%` / `600.0` / `2.60%`** |
| **`R1-Cal`** | **`0.99550`** | **`1.00060`** | **`0.0944`** | **`0.0516`** | **`0.0235` (`+0.0236`)** | **`59.45%`** | `0.0274` | **`7.91` (`4.58`)** | **`71.55%` / `600.0` / `2.60%`** |
| `Shuffled` (deranged EEG) | `1.02456` | `1.00263` | `0.0061` | `0.0025` | `0.0010` (`+0.0010`) | `51.04%` | `0.0338` | `7.87` (`4.54`) | `50.20%` / `1477.0` / `0.34%` |
| `TrainMean` | `1.00562` | `1.00128` | `0.0000` | `0.0000` | `0.0000` (`0.0000`) | `50.00%` | `0.0000` | `0.00` (`0.00`) | `50.00%` / `1462.5` / `0.34%` |
| `RandomUBM` (train-matched) | `1.01788` | `1.00277` | `0.0038` | `0.0009` | `-0.0003` (`-0.0003`) | `49.95%` | `0.0346` | `5.65` (`3.03`) | `49.83%` / `1486.0` / `0.27%` |
| `WrongPos` (permuted spatial) | `0.99688` | `1.00266` | `0.0944` | `0.0432` | `-0.0005` (`-0.0005`) | `49.78%` | `0.0339` | `7.91` (`4.58`) | `71.55%` / `600.0` / `2.60%` |

### B. Trial-Averaged Development Gallery — `val_multirep` (`11,989` trials averaged in latent space → `2,977` unique images)

| Condition | Global NMSE ↓ | Spatial NMSE ↓ | Global Cent. Cos ↑ | Patch Cent. Cos ↑ | Residual Patch Cos (Correct vs Perm. Margin) ↑ | Residual Loc 2-Way ↑ | Residual RMS Ratio | Eff. Rank (`PR`) | Exact Retrieval 2-Way / MedRank / Top-10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `R0` (`UBM v0.1`) | `0.99160` | `1.00010` | `0.1131` | `0.0619` | `0.0284` (`+0.0285`) | `62.28%` | `0.0211` | `4.20` (`2.51`) | `75.84%` / `496.0` / `2.86%` |
| `R0-Cal` | `0.99226` | `1.00013` | `0.1131` | `0.0619` | `0.0284` (`+0.0285`) | `62.28%` | `0.0197` | `4.20` (`2.51`) | `75.84%` / `496.0` / `2.86%` |
| **`R1` (`A0 LP-LoRA`)** | **`0.98792`** | **`0.99980`** | **`0.1275`** | **`0.0698`** | **`0.0322` (`+0.0323`)** | **`62.62%`** | `0.0253` | **`5.92` (`3.50`)** | **`78.59%` / `392.0` / `3.12%`** |
| `R1-Cal` | `0.98962` | `0.99992` | `0.1275` | `0.0698` | `0.0322` (`+0.0323`) | `62.62%` | `0.0205` | `5.92` (`3.50`) | `78.59%` / `392.0` / `3.12%` |
| `Shuffled` (deranged EEG) | `1.01569` | `1.00177` | `0.0064` | `0.0025` | `0.0006` (`+0.0007`) | `50.83%` | `0.0252` | `5.92` (`3.50`) | `49.88%` / `1482.0` / `0.30%` |
| `TrainMean` | `1.00552` | `1.00103` | `0.0000` | `0.0000` | `0.0000` (`0.0000`) | `50.00%` | `0.0000` | `0.00` (`0.00`) | `50.00%` / `1488.5` / `0.34%` |
| `RandomUBM` (train-matched) | `1.00920` | `1.00154` | `0.0055` | `0.0011` | `-0.0013` (`-0.0013`) | `49.00%` | `0.0197` | `5.64` (`3.04`) | `50.40%` / `1471.0` / `0.27%` |
| `WrongPos` (permuted spatial) | `0.98792` | `1.00167` | `0.1275` | `0.0591` | `0.0016` (`+0.0016`) | `50.65%` | `0.0253` | `5.92` (`3.50`) | `78.59%` / `392.0` / `3.12%` |

### Paired Image-Level Bootstrap 95% CIs (2,000 Draws — Native Latent Space)

| Regime | Comparison | `Δ global_nmse` [95% CI] | `Δ spatial_nmse` [95% CI] | `Δ global_centered_cos` [95% CI] | `Δ residual_patch_cos` [95% CI] |
|---|---|---:|---:|---:|---:|
| `val_holdout` (1tr) | `R1 − R0` | `-0.00098 [-0.00170, -0.00029]` | **`-0.000069 [-0.000122, -0.000014]`** | `+0.00816 [+0.00587, +0.01049]` | `+0.00232 [+0.00168, +0.00294]` |
| `val_holdout` (1tr) | `R1-Cal − R0` | `-0.00235 [-0.00291, -0.00173]` | **`-0.000168 [-0.000213, -0.000123]`** | `+0.00816 [+0.00574, +0.01047]` | `+0.00232 [+0.00170, +0.00294]` |
| `val_holdout` (1tr) | `R1 − TrainMean` | `-0.00874 [-0.01008, -0.00744]` | **`-0.000584 [-0.000686, -0.000485]`** | `+0.09442 [+0.09031, +0.09840]` | `+0.02353 [+0.02240, +0.02466]` |
| `val_holdout` (1tr) | `R1 − Shuffled` | `-0.02768 [-0.02952, -0.02575]` | **`-0.001931 [-0.002073, -0.001792]`** | `+0.08834 [+0.08298, +0.09381]` | `+0.02256 [+0.02096, +0.02411]` |
| `val_multirep` (avg) | `R1 − R0` | `-0.00368 [-0.00412, -0.00324]` | **`-0.000298 [-0.000332, -0.000266]`** | `+0.01442 [+0.01282, +0.01613]` | `+0.00378 [+0.00325, +0.00435]` |
| `val_multirep` (avg) | `R1-Cal − R0` | `-0.00198 [-0.00235, -0.00163]` | **`-0.000178 [-0.000204, -0.000151]`** | `+0.01442 [+0.01278, +0.01608]` | `+0.00378 [+0.00324, +0.00433]` |
| `val_multirep` (avg) | `R1 − TrainMean` | `-0.01760 [-0.01870, -0.01654]` | **`-0.001234 [-0.001309, -0.001159]`** | `+0.12751 [+0.12352, +0.13156]` | `+0.03222 [+0.03113, +0.03331]` |
| `val_multirep` (avg) | `R1 − Shuffled` | `-0.02777 [-0.02928, -0.02638]` | **`-0.001967 [-0.002073, -0.001860]`** | `+0.12110 [+0.11573, +0.12623]` | `+0.03159 [+0.03001, +0.03331]` |

---

## 5. Decoded Reconstruction Evaluation (`n = 76` Rendered Images: Historical 12 + Additional 64)

All 76 rendered images (`12` historical cohort + `64` distinct additional images sampled from shared validation IDs with seed `20260501`) were decoded directly via frozen `RecoveryRAE("large").decode_raw()` in FP32. Per-image CSVs are saved at `docs/assets/stage6_2/per_image_metrics_1tr.csv` and `docs/assets/stage6_2/per_image_metrics_avg.csv`.

### A. Single-Trial Decoded Metrics (`val_holdout_1tr`, `n = 76` all rendered / `n = 12` historical in parentheses)

| Condition | Pixel Pearson `r` ↑ | SSIM ↑ | Residual Spatial Corr (`pixel_residual_pearson_r`) ↑ | `edge_4x4_res` Cos ↑ | `luma_4x4_res` Cos ↑ | `rgb_4x4_res` Cos ↑ | ConvNeXt Cos ↑ | ConvNeXt 2-Way ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Oracle` (native RAE) | `0.8705` (`0.8630`) | `0.5184` (`0.4377`) | `0.8661` (`0.8519`) | `0.9702` | `0.9896` | `0.9877` | `0.9295` | `100.00%` |
| `R0` (`UBM v0.1`) | `0.1870` (`0.2431`) | `0.3629` (`0.3187`) | `+0.0141` (`+0.0232`) | `+0.0206` | `-0.0317` | `-0.0179` | `0.3229` | `49.72%` |
| `R0-Cal` | `0.1878` (`0.2439`) | `0.3635` (`0.3189`) | `+0.0144` (`+0.0242`) | `+0.0206` | `-0.0311` | `-0.0168` | `0.3226` | `49.74%` |
| `R1` (`A0 LP-LoRA`) | `0.1851` (`0.2471`) | `0.3636` (`0.3180`) | `+0.0153` (`+0.0496`) | `+0.0637` | `+0.0537` | `+0.0337` | `0.3233` | `50.56%` |
| `R1-Cal` | `0.1867` (`0.2484`) | `0.3645` (`0.3186`) | `+0.0141` (`+0.0498`) | `+0.0625` | `+0.0508` | `+0.0323` | `0.3221` | `50.21%` |
| `Shuffled` | `0.1823` (`0.2623`) | `0.3573` (`0.3170`) | `-0.0082` (`+0.0363`) | `-0.0349` | `+0.0667` | `+0.0500` | `0.3207` | `50.07%` |
| `TrainMean` | `0.1903` (`0.2498`) | `0.3652` (`0.3194`) | `0.0000` (`0.0000`) | `0.0000` | `0.0000` | `0.0000` | `0.3150` | `50.00%` |
| `RandomUBM` | `0.1863` (`0.2399`) | `0.3610` (`0.3178`) | `+0.0030` (`+0.0182`) | `+0.0318` | `+0.0527` | `+0.0536` | `0.3237` | `49.95%` |
| `WrongPos` | `0.1850` (`0.2403`) | `0.3628` (`0.3175`) | `+0.0156` (`+0.0088`) | `-0.0470` | `+0.0301` | `+0.0159` | `0.3242` | `49.68%` |

### B. Trial-Averaged Decoded Metrics (`val_multirep_avg`, `n = 76` all rendered / `n = 12` historical in parentheses)

| Condition | Pixel Pearson `r` ↑ | SSIM ↑ | Residual Spatial Corr (`pixel_residual_pearson_r`) ↑ | `edge_4x4_res` Cos ↑ | `luma_4x4_res` Cos ↑ | `rgb_4x4_res` Cos ↑ | ConvNeXt Cos ↑ | ConvNeXt 2-Way ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Oracle` (native RAE) | `0.8705` (`0.8630`) | `0.5184` (`0.4377`) | `0.8661` (`0.8519`) | `0.9702` | `0.9896` | `0.9877` | `0.9295` | `100.00%` |
| `R0` (`UBM v0.1`) | `0.1874` (`0.2394`) | `0.3640` (`0.3170`) | `+0.0212` (`-0.0023`) | `+0.0365` | `-0.0350` | `-0.0188` | `0.3213` | `49.33%` |
| `R0-Cal` | `0.1878` (`0.2406`) | `0.3643` (`0.3173`) | `+0.0206` (`-0.0019`) | `+0.0381` | `-0.0316` | `-0.0159` | `0.3206` | `49.63%` |
| `R1` (`A0 LP-LoRA`) | `0.1873` (`0.2399`) | `0.3640` (`0.3166`) | `+0.0308` (`+0.0328`) | `+0.1105` | `+0.0222` | `+0.0130` | `0.3202` | `49.58%` |
| `R1-Cal` | `0.1881` (`0.2422`) | `0.3646` (`0.3174`) | `+0.0282` (`+0.0327`) | `+0.1110` | `+0.0242` | `+0.0153` | `0.3193` | `49.60%` |
| `Shuffled` | `0.1870` (`0.2456`) | `0.3617` (`0.3168`) | `-0.0159` (`-0.0353`) | `-0.0051` | `-0.0744` | `-0.0506` | `0.3235` | `50.91%` |
| `TrainMean` | `0.1903` (`0.2498`) | `0.3652` (`0.3194`) | `0.0000` (`0.0000`) | `0.0000` | `0.0000` | `0.0000` | `0.3150` | `50.00%` |
| `RandomUBM` | `0.1898` (`0.2551`) | `0.3626` (`0.3186`) | `+0.0145` (`+0.0855`) | `+0.0220` | `+0.0823` | `+0.0718` | `0.3182` | `50.28%` |
| `WrongPos` | `0.1862` (`0.2364`) | `0.3640` (`0.3169`) | `+0.0240` (`+0.0097`) | `-0.0489` | `-0.0608` | `-0.0432` | `0.3179` | `49.72%` |

### Paired Image-Level Bootstrap 95% CIs (2,000 Draws — Decoded Pixel Space, `n = 76`)

| Regime | Comparison | `Δ pixel_residual_pearson_r` [95% CI] | `Δ pixel_pearson_r` [95% CI] | `Δ ssim` [95% CI] | `Δ convnext_cos` [95% CI] | `Δ edge_4x4_res` [95% CI] |
|---|---|---:|---:|---:|---:|---:|
| `1tr` | `R1 − R0` | `+0.0012 [-0.0222, +0.0269]` (**FAIL**) | `-0.0018 [-0.0061, +0.0028]` | `+0.0007 [-0.0009, +0.0026]` | `+0.0004 [-0.0027, +0.0035]` | `+0.0432 [-0.0121, +0.1034]` |
| `1tr` | `R1 − TrainMean` | `+0.0153 [-0.0072, +0.0370]` (**FAIL**) | `-0.0051 [-0.0101, -0.0002]` | `-0.0016 [-0.0044, +0.0014]` | `+0.0083 [+0.0046, +0.0122]` | `+0.0637 [-0.0325, +0.1531]` |
| `1tr` | `R1 − Shuffled` | `+0.0236 [-0.0126, +0.0591]` (**FAIL**) | `+0.0029 [-0.0073, +0.0133]` | `+0.0063 [+0.0005, +0.0135]` | `+0.0026 [-0.0026, +0.0083]` | `+0.0987 [-0.0222, +0.2160]` |
| `1tr` | `R1-Cal − R0` | `-0.0001 [-0.0224, +0.0245]` (**FAIL**) | `-0.0003 [-0.0041, +0.0038]` | `+0.0015 [+0.0000, +0.0031]` | `-0.0008 [-0.0036, +0.0021]` | `+0.0420 [-0.0164, +0.1010]` |
| `avg` | `R1 − R0` | `+0.0096 [-0.0101, +0.0280]` (**FAIL**) | `-0.0000 [-0.0027, +0.0028]` | `+0.0000 [-0.0007, +0.0009]` | `-0.0012 [-0.0033, +0.0009]` | `+0.0740 [+0.0258, +0.1243]` |
| `avg` | `R1 − TrainMean` | **`+0.0308 [+0.0051, +0.0564]`** (PASS) | `-0.0030 [-0.0069, +0.0009]` | `-0.0012 [-0.0036, +0.0015]` | `+0.0052 [+0.0018, +0.0087]` | `+0.1105 [+0.0255, +0.1942]` |
| `avg` | `R1 − Shuffled` | **`+0.0467 [+0.0110, +0.0829]`** (PASS) | `+0.0003 [-0.0046, +0.0053]` | `+0.0023 [-0.0019, +0.0071]` | `-0.0034 [-0.0079, +0.0011]` | `+0.1157 [+0.0088, +0.2274]` |
| `avg` | `R1-Cal − R0` | `+0.0070 [-0.0110, +0.0257]` (**FAIL**) | `+0.0008 [-0.0014, +0.0030]` | `+0.0006 [-0.0001, +0.0013]` | `-0.0020 [-0.0041, -0.0000]` | `+0.0745 [+0.0256, +0.1243]` |
| `avg` | `R1-Cal − TrainMean` | **`+0.0282 [+0.0029, +0.0550]`** (PASS) | `-0.0022 [-0.0051, +0.0008]` | `-0.0006 [-0.0026, +0.0018]` | `+0.0043 [+0.0012, +0.0073]` | `+0.1110 [+0.0231, +0.2005]` |
| `avg` | `R1-Cal − Shuffled` | **`+0.0441 [+0.0071, +0.0800]`** (PASS) | `+0.0011 [-0.0033, +0.0058]` | `+0.0029 [-0.0010, +0.0074]` | `-0.0042 [-0.0087, +0.0002]` | `+0.1161 [+0.0081, +0.2248]` |

---

## 6. Rendered Reconstruction Grids

All rendered grids show 9 columns left-to-right: `Original`, `Oracle`, `R0 (UBM)`, `R1 (A0)`, `R1-Cal`, `Shuffled`, `TrainMean`, `RandomUBM`, `WrongPos`.

- **Historical 12-image cohort (trial-averaged):**
  ![Historical 12-image cohort (trial-averaged)](assets/stage6_2/grids/cohort12_avg_preview.jpg)
- **Historical 12-image cohort (single-trial):**
  ![Historical 12-image cohort (single-trial)](assets/stage6_2/grids/cohort12_1tr_preview.jpg)
- **Additional 64 validation images (seed `20260501`, pages 1–4 + full contact sheet):**
  - Trial-averaged: [`page1`](assets/stage6_2/grids/extra64_avg_page1_preview.jpg), [`page2`](assets/stage6_2/grids/extra64_avg_page2_preview.jpg), [`page3`](assets/stage6_2/grids/extra64_avg_page3_preview.jpg), [`page4`](assets/stage6_2/grids/extra64_avg_page4_preview.jpg), [`full`](assets/stage6_2/grids/extra64_avg_full_preview.jpg)
  - Single-trial: [`page1`](assets/stage6_2/grids/extra64_1tr_page1_preview.jpg), [`page2`](assets/stage6_2/grids/extra64_1tr_page2_preview.jpg), [`page3`](assets/stage6_2/grids/extra64_1tr_page3_preview.jpg), [`page4`](assets/stage6_2/grids/extra64_1tr_page4_preview.jpg), [`full`](assets/stage6_2/grids/extra64_1tr_full_preview.jpg)

**Visual inspection:** The `Oracle` column reproduces the original THINGS photographs cleanly (confirming end-to-end native RAE-Large fidelity). In contrast, **every EEG-decoded column (`R0`, `R1`, `R1-Cal`) and every non-oracle control (`Shuffled`, `TrainMean`, `RandomUBM`, `WrongPos`) decodes to visually indistinguishable grey/beige near-mean textures**, with only microscopic brightness/edge shifts (`pixel_residual_pearson_r ≤ 0.031`).

---

## 7. Promotion Gate Verdict & Root-Cause Analysis

### Promotion Gate Summary

| Regime | Candidate | `spatial_nmse` vs `R0` | `spatial_nmse` vs `TrainMean` | `spatial_nmse` vs `Shuffled` | Decoded Res. Corr vs `R0` | Decoded Res. Corr vs `TrainMean` | Decoded Res. Corr vs `Shuffled` | Promote? |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `val_holdout` (1tr) | `R1` | PASS | PASS | PASS | **FAIL** | **FAIL** | **FAIL** | **NO** |
| `val_holdout` (1tr) | `R1-Cal` | PASS | PASS | PASS | **FAIL** | **FAIL** | **FAIL** | **NO** |
| `val_multirep` (avg) | `R1` | PASS | PASS | PASS | **FAIL** | PASS | PASS | **NO** |
| `val_multirep` (avg) | `R1-Cal` | PASS | PASS | PASS | **FAIL** | PASS | PASS | **NO** |

**Overall Verdict:** **`DO NOT PROMOTE R1 — RETAIN STAGE 6.1 RUN A AS SEMANTIC INCUMBENT.`**

### Why Direct Native-RAE MSE Regression Collapses Visually Despite Real Latent Signal

1. **Fundamental MSE shrinkage at low SNR:** Even though `R1` extracts real, image-specific, spatially localized DINOv2-Large information from EEG (`78.59%` 2-way exact-image retrieval across `2,977` held-out images; `62.62%` within-image patch localization vs `50.65%` wrong-position), the per-patch signal-to-noise ratio of scalp EEG predicting `1024 × 16 × 16 = 262,144` continuous native DINOv2 coordinates is `r ≈ 0.03–0.13`. Under an NMSE objective, the Bayes-optimal point estimate has norm proportional to `r × σ_y`, collapsing predicted spatial residual RMS to **`2.5%–3.4%`** of true DINOv2 patches (`effective_rank = 5.9` out of `1,024`).
2. **Closed-form NMSE scalar calibration cannot restore manifold amplitude:** Minimizing squared error on `dev_calib` mathematically yields `gain = Cov(pred, target) / Var(pred) < 1.0` (`0.80–0.94`) whenever predictions slightly exceed the out-of-sample MMSE slope. Therefore, NMSE-optimal scalar scaling moves predictions *closer* to the dataset mean rather than pushing them back onto the natural-image DINOv2 patch manifold that the deterministic frozen RAE decoder expects.
3. **Deterministic RAE decoder sensitivity to off-manifold shrinkage:** `RecoveryRAE("large").decode_raw()` is an autoencoder decoder trained exclusively on full-norm natural DINOv2-Large patch grids (where oracle succeeds at `r = 0.8705`). When fed latents sitting `~97.5%` on `y_mean` with low effective rank, it faithfully decodes the near-mean texture rather than hallucinating sharp image structure.

---

## 8. Regression Suite & Compute Teardown

- **Regression + Stage 6.2 contract test suite:** `PYTHONPATH=. .venv-ubm/bin/pytest -q` — **`233 passed`** (`0 failed`, including all 14 new Stage 6.2 contract tests in `tests/test_stage6_2.py`).
- **Temporary GPU compute:** RunPod pod `wvo3schae1utwi` (`1× NVIDIA A100-SXM4-80GB`, `EUR-IS-1`, `$2.19/hr`) was **permanently terminated** (`delete-pod` HTTP `204`, verified absent in `list-pods`) immediately after local artifact download and verification. Full lossless PNG grids and `best.safetensors` checkpoints remain archived on network volume `jbezk2z5k3` (`/workspace/things-eeg2/stage6_2_native_rae/`).
