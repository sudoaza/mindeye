# Stage 6.5 — Capacity Verification & Reconstruction Training Scale-Up (`R3`)

**Base commit:** `2137340` (Stage 6.4 verified).  
**Canonical architecture:** `EEG (63 ch) → frozen A0 UBM LP-LoRA → 256-wide spatial readout → native DINOv2-Large [1024, 16, 16] → frozen RecoveryRAE("large") → 256×256 RGB`.  
**Experiment status:** **COMPLETE** (RTX 4090 pod `rskx420o559clp`, single training run + verified Section 4 full-gallery & 512-image evaluation).  
**Verdict:** **`DO NOT PROMOTE (selected=r1_norm; r3_beat_incumbents=False) — STOP AND DO NOT AUTO-START ANOTHER EXPERIMENT`**

---

## 1. Executive Summary

Stage 6.5 executed two disciplined, gated scientific tests without altering the canonical architecture or touching the official THINGS-EEG2 test split (`200` `stim-test*` images, `0` overlap):

1. **Section 1 — Architectural Capacity Verification (Pre-Training Gate):**
   - Inspected `R2`'s `ReconstructionFirstReadout` (`6,939,904` total parameters; `out_proj.weight` shape `[1024, 256]`, full numerical rank `256 / 256`, entropy effective rank **`123.08`**, participation ratio **`60.08`**, condition number **`100.30`**) and fit exact FP64 channel-wise PCA exclusively on `train_fit` unique native DINO residual patches (`U = 9,150`, `2,342,400` patches).
   - Decoded `128` deterministic `dev_select` images under both **spatial-only** (retaining true global `g`) and **complete centered-latent** (`g + s`) projections.
   - **Result & Decision:** **`PROCEED_UNCHANGED_WITH_LEARNED_BASIS_DEFICIENCY`** in both modes:
     - **`PCA-256` PASSES** the `≥ 80%` oracle pixel-correlation gate in both modes: **`87.4%`** spatial-only (`pix_r = 0.7611`, `ConvNeXt 2-way = 0.9959`) and **`83.5%`** complete (`pix_r = 0.7271`, `ConvNeXt 2-way = 0.9813`). Visual inspection confirms every object is cleanly recognizable at `PCA-256`.
     - **`R2`'s learned 256-D output subspace FAILS `< 80%`** in both modes: **`67.3%`** spatial-only (`pix_r = 0.5864`, only `32.7%` spatial variance retained vs `53.6%` for `PCA-256`) and **`63.0%`** complete (`pix_r = 0.5488`, `36.5%` total variance vs `53.3%` for `PCA-256`), showing visible chromatic ringing and edge blur.
     - Therefore, **256 linear output dimensions are mathematically sufficient** (`min_sufficient_pca_dim = 256`), so Stage 6.5 proceeded unchanged while recording `R2`'s learned-basis deficiency.

2. **Sections 2–4 — `R3` Full-Data Scale-Up (`512 → 9,150` Unique Images/Epoch) & Final Verification:**
   - Resumed `R2` Epoch 5 (`b1f79394...`), kept A0 UBM LoRA, native RAE, 256-wide readout, `0.75 * ref` RMS normalization, and disjoint partitions fixed, and scaled decoder-supervised training **18×** from `512` to **all `9,150` unique `train_fit` images per epoch** (interleaved latent `bs=32` + decoder `eff_bs=8` at benchmarked largest safe microbatch **`mb = 8`**, `18.26 ms/img`, `5.84 GB` peak VRAM, rotating 1 EEG rep/image/epoch deterministically).
   - **Checkpoint selection (`dev_select_256`, `ConvNeXt_2way + 0.25 * edge_4x4_residual_cos`):**
     - Pre-training incumbents scored **`r1_norm = 0.5689`** and `r2_norm = 0.5344`.
     - `R3` peaked at **Epoch 2 (`0.5156`)** and triggered **patience-4 early stopping cleanly at Epoch 4** (after covering **`99.96%` (`20,002 / 20,010`)** of all `train_fit` EEG trials). Neither `R3` nor `r2_norm` beat `r1_norm` under the selection score (`best_eligible = r1_norm`), so `R3` was NOT promoted merely for receiving more training.
   - **What `R3` genuinely improved on the fixed 512-image cohort (new Stage 6 highs):**
     - **Strongest pixel & coarse-spatial reconstruction in all of Stage 6:**
       - `first_trial`: `pixel_pearson_r = 0.1948`, **`pixel_residual_pearson_r = +0.0860`** (+42% over `R2`'s `+0.0606`, 7.4× `R1-raw`'s `+0.0116`), `SSIM = 0.4025`, `luma_4x4 = +0.0808`, `rgb_4x4 = +0.0762`, zero clipping (`3.0e-8`).
       - `averaged`: **`pixel_pearson_r = 0.2069`** (first Stage 6 model above `0.20`), **`pixel_residual_pearson_r = +0.1105`** (+46% over `R2`'s `+0.0758`, 6.6× `R1-raw`'s `+0.0167`), **`SSIM = 0.4095`**, `luma_4x4 = +0.0913`, `rgb_4x4 = +0.0905`, zero clipping (`2.0e-8`).
     - **First Stage 6 model to beat `wrong_position` on `pixel_residual_pearson_r` with strictly positive 95% CIs in BOTH regimes:** `first_trial` `Δ = +0.0229` CI `[+0.0056, +0.0393]`; `averaged` `Δ = +0.0304` CI `[+0.0119, +0.0491]`.
     - **New Stage 6 highs in averaged full-gallery latent spatial localization (`0.6304` vs `0.6262 R1 / 0.6237 R2`), global centered cosine (`0.1348`), MRR (`0.0242`), and Top-10 (`5.24%`).**
   - **Why NEITHER `selected (r1_norm)` NOR `r3_norm` is promoted:**
     - `selected (r1_norm)` failed **5 / 12** (`first_trial`) and **2 / 12** (`averaged`) promotion checks, including `convnext_2way_beats_wrong_pos` in both regimes, and visually produces dark, high-contrast woven mesh rings (`pix_r = 0.0540 / 0.0645`, `SSIM = 0.2901 / 0.3108`) that artificially inflate `edge_4x4_residual_cos` (`+0.1664 / +0.2134`).
     - `r3_norm` passed **9 / 12** checks in both regimes, failing `convnext_2way_above_chance` (`0.5227`, CI `[-0.0018, +0.0489]`; `0.5208`, CI `[-0.0056, +0.0473]`) and `convnext_2way_beats_wrong_pos` (`Δ = +0.0084` / `-0.0013`). Its 18× RGB L1 (`2 * L_i`) supervision smoothed out both woven artifacts and fine edges (`edge_4x4 = +0.0083 / -0.0126`), leaving soft low-frequency color/luminance clouds with **no visually recognizable objects** across all 76 inspected validation images.
     - Crucially, **spatial output effective rank remained collapsed at `9.0–10.5` out of `1,024` channels across `R1`, `R2`, and `R3`** (`< 4.1%` of the existing 256-D linear readout capacity), and `dev_select` latent loss climbed monotonically from Epoch 1 (`5.1205 → 5.2099`).

---

## 2. Provenance, Integrity & Verification Checks

| Check | Verified Value / SHA-256 |
|---|---|
| Hardware | Existing RTX 4090 pod `rskx420o559clp` (`24 GB` VRAM, FP32, `TF32=False`) |
| Authoritative official-test exclusion | `200` `stim-test*` IDs in `stimuli.tsv` (`9669cd5e...`), `0` trials in `dev.jsonl` (`a13ca3cb...`), `0` overlap across all `14,415` dev unique images (`official_test_untouched=true`) |
| Disjoint split content hashes | Zero image-ID & zero JPEG SHA-256 overlap: `train_fit=9,150`, `dev_select=1,144`, `dev_calib=1,144`, `dev_eval_union=2,977` |
| Frozen UBM backbone (Stage 6.1 A0 LP-LoRA) | `8ec827fa2a5f97d3371ffbfc3248e84d0f757b5c6ff6cecd98b142246f0bf640` (reused bound FP16 token cache `c620402ba4972719...`) |
| Resumed `R2` Epoch 5 checkpoint | `b1f7939419edcab9ff8bca67cf901fbd8bc54ea0750260b4c9743a4e68fe48df` (`state_sha = f7c7a9746f65d2af...`) |
| Incumbent `R1` checkpoint (Stage 6.2) | `37d11dd1d8ec4a5920887a53b701ed8df6b9e8de40c25bd1c3b5925b3212c10e` (`state_sha = 32f8024ef7d3998f...`) |
| Frozen `RecoveryRAE("large")` | `rev=de59cdf32cc515014081afcfc3ec24d82605b7fb`, weights `0f4e8338d9950261...`, state SHA-256 `9ab871df115533ea...` **bit-identical** at init, post-capacity, post-train, and end (`rae_frozen_verified=true`) |
| Cached native RAE target bank & RGB bank | `14,415` unique RAE targets (`binding = e7d74735ff628edc...`); `9,150` unique `train_fit` uint8 RGB targets (`binding = 2f50fb6e6a55c76e...`) |
| Normalization buffers (`train_fit`, `U=9,150`) | `ref_g = 0.478645`, `ref_s = 0.861518`, `scale = 0.75` (`0.75*ref_g = 0.358983`, `0.75*ref_s = 0.646138`), cross-verified to `1e-5` |
| Pre-training gradient-flow check | **PASSED**: `61 / 61` trainable readout tensors received finite nonzero gradients (`L_i`-only `grad_norm = 2.0177`, max param norm `4.3952`, RAE state SHA unchanged) |
| Saved Stage 6.5 checkpoints (reload-verified) | `best_selected.safetensors` (`r1_norm`, `sel256 = 0.5689`, SHA `c113bd1614d93513...`); `r3_best.safetensors` (`r3_ep02`, `sel256 = 0.5156`, SHA `3b7a0f945af103d8...`) |
| Complete local regression suite | **`248 passed`** (`0 failed`, including all Stage 6.5 capacity, PCA, rotation schedule, finite-gradient, and fast Gram effective-rank exactness tests) |

---

## 3. Section 1 — Architectural Capacity Verification

### 3.1 `ReconstructionFirstReadout` Parameter Count & `out_proj.weight` Spectral Audit

- **Total parameters:** **`6,939,904`** (`global_enc`: `4,129,536`, `blocks`: `1,192,960`, `global_to_patches`: `1,052,672`, **`out_proj`: `263,168`**, `in_proj`: `196,864`, `spatial_queries`: `65,536`, `token_to_grid`: `16,384`, `ch_embed`: `16,128`, `patch_up`: `4,352`, `in_norm`: `1,536`, `out_norm`: `512`, `time_embed`: `256`; buffers: `426,498`).
- **`out_proj.weight` (`[1024, 256]`) FP64 SVD spectrum:**
  - Numerical rank (native FP32 tolerance): **`256 / 256`**
  - Entropy effective rank: **`123.08`** | Participation ratio: **`60.08`**
  - Condition number: **`100.30`** (`bias L2 = 0.08868`)
  - Singular-value quantiles: `σ_1 = 1.7409`, `σ_16 = 0.6945`, `σ_64 = 0.4069`, `σ_128 = 0.2740`, `σ_median = 0.2730`, `σ_192 = 0.1965`, `σ_256 = 0.01736`
  - Energy concentration: `50%` squared singular-value energy in `28` dims, `80%` in `96` dims, `90%` in `144` dims, `95%` in `182` dims, `99%` in `230` dims.

### 3.2 `train_fit` Channel-Wise Residual Patch PCA (`U = 9,150`, `2,342,400` Patches)

- Total channel variance: **`754.84`** (`patch_mean L2 = 9.83e-8`).
- Eigenvalue quantiles: `λ_1 = 8.460`, `λ_16 = 2.843`, `λ_64 = 1.753`, `λ_128 = 1.315`, `λ_256 = 0.908`, `λ_512 = 0.535`, `λ_768 = 0.342`, `λ_1024 = 0.00059`.
- Cumulative `train_fit` variance explained: `k=128`: **`34.76%`**, `k=256`: **`53.16%`**, `k=512`: **`76.71%`**, `k=768`: **`91.31%`**.

### 3.3 `dev_select` 128-Image Projection Decoding Results

Oracle (`1024-D` full native RAE target): `pix_r = 0.8709`, `res_r = +0.8687`, `SSIM = 0.5457`, `ConvNeXt cos = 0.9368`, `ConvNeXt 2-way = 1.0000`.

#### A. Spatial-Only Projections (True Global Component `g` Retained)

| Basis | Dim | Retained Var (`s` / `g+s`) | Pixel `r` | **% of Oracle `r`** | Pix Res `r` | SSIM | ConvNeXt Cos | ConvNeXt 2-Way | ≥ 80% Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| Native Oracle | `1024` | `100.0% / 100.0%` | `0.8709` | `100.0%` | `+0.8687` | `0.5457` | `0.9368` | `1.0000` | ref |
| **`R2` Learned (`out_proj`)** | `256` | `32.7% / 49.2%` | `0.5864` | **`67.3%`** | `+0.5719` | `0.3756` | `0.5292` | `0.8501` | **FAIL** |
| `PCA-128` | `128` | `35.3% / 51.1%` | `0.6711` | `77.1%` | `+0.6622` | `0.4006` | `0.7019` | `0.9499` | FAIL |
| **`PCA-256`** | `256` | `53.6% / 64.9%` | `0.7611` | **`87.4%`** | `+0.7542` | `0.4482` | `0.8379` | **`0.9959`** | **PASS** |
| `PCA-512` | `512` | `76.8% / 82.5%` | `0.8331` | `95.7%` | `+0.8290` | `0.5077` | `0.9161` | `1.0000` | PASS |
| `PCA-768` | `768` | `91.3% / 93.4%` | `0.8589` | `98.6%` | `+0.8564` | `0.5327` | `0.9299` | `1.0000` | PASS |

#### B. Complete Centered-Latent Projections (Both `g` and `s` Projected — Governing End-to-End `out_proj` Gate)

| Basis | Dim | Retained Var (`g` / `s` / `g+s`) | Pixel `r` | **% of Oracle `r`** | Pix Res `r` | SSIM | ConvNeXt Cos | ConvNeXt 2-Way | ≥ 80% Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| Native Oracle | `1024` | `100.0% / 100.0% / 100.0%` | `0.8709` | `100.0%` | `+0.8687` | `0.5457` | `0.9368` | `1.0000` | ref |
| **`R2` Learned (`out_proj`)** | `256` | `48.4% / 32.7% / 36.5%` | `0.5488` | **`63.0%`** | `+0.5286` | `0.3614` | `0.5029` | `0.8356` | **FAIL** |
| `PCA-128` | `128` | `33.5% / 35.3% / 34.8%` | `0.6278` | `72.1%` | `+0.6149` | `0.3748` | `0.5783` | `0.8896` | FAIL |
| **`PCA-256`** | `256` | `52.3% / 53.6% / 53.3%` | `0.7271` | **`83.5%`** | `+0.7183` | `0.4231` | `0.7811` | **`0.9813`** | **PASS** |
| `PCA-512` | `512` | `74.6% / 76.8% / 76.3%` | `0.8235` | `94.6%` | `+0.8198` | `0.4961` | `0.9055` | `0.9999` | PASS |
| `PCA-768` | `768` | `89.0% / 91.3% / 90.7%` | `0.8553` | `98.2%` | `+0.8523` | `0.5279` | `0.9291` | `0.9999` | PASS |

**Visual capacity grids (`dev_select` 12 images):**
- Spatial-only projections: `docs/assets/stage6_5/grids/capacity_spatial_only_12_preview.jpg`
- Complete centered-latent projections: `docs/assets/stage6_5/grids/capacity_complete_12_preview.jpg`

Visual inspection directly corroborates the numbers: `PCA-256` preserves clear object identity and geometry on all 12 stimuli (anvil, breadsticks, badger, barbed wire, hair clip, fishing rod, beets, beetle, red blazer, board game, buffet trays, butter slices) with mild color desaturation, `PCA-512` restores nearly all mid-tone detail, and `PCA-768` is nearly indistinguishable from the Oracle. In stark contrast, `R2`'s 256-D learned subspace blurs contours and introduces chromatic ringing because it aligns with only `32.7%` of native spatial patch variance (vs `53.6%` for `PCA-256`).

---

## 4. Sections 2 & 3 — `R3` Microbatch Benchmark, Training Curve & Checkpoint Selection

### 4.1 Decoder Microbatch Benchmark (Effective Batch Size = `8`, RTX 4090)

| Microbatch | Grad Accum | Safe / OOM | Peak Alloc (MB) | Peak Reserved (MB) | Latency (ms/img) | Throughput (img/s) | Selected |
|---:|---:|:---:|---:|---:|---:|---:|:---:|
| `1` | `8` | Safe / No | `3,365.9` | `3,384.8` | `71.86` | `13.92` | |
| `2` | `4` | Safe / No | `3,710.3` | `3,760.2` | `31.01` | `32.25` | |
| `4` | `2` | Safe / No | `4,397.5` | `4,682.9` | `21.51` | `46.48` | |
| **`8`** | **`1`** | **Safe / No** | **`5,784.6`** | **`6,268.4`** | **`18.26`** | **`54.75`** | **YES** |

### 4.2 `R3` Interleaved Training Curve & `dev_select_256` Selection

Fixed recipe: `AdamW(lr=3e-5, wd=0.05)`, cosine decay to `5%` over `12` max epochs, grad clip `1.0`, seed `33`, `9,150` unique images/epoch (`286` latent steps at `bs=32` interleaved with `1,144` decoder steps at `eff_bs=8`, `mb=8`, no warmup), rotating 1 EEG rep/image/epoch deterministically, early stopping patience `4`.

| Model / Epoch | LR | Train `L_lat` (`L_g / L_s / L_c`) | Train `L_dec` (`L_i`) | Pre-Clip Grad Norm (`lat / dec`) | `dev_select` `L_lat` | **`sel_256` Score** | `1tr` (`c2w / e4 / res_r`) | `avg` (`c2w / e4 / res_r`) | Trial Cov. | Peak VRAM / GPU Util | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| **Incumbent `r1_norm`** | — | — | — | — | — | **`0.5689`** | `0.5253 / +0.1684 / +0.0253` | `0.5210 / +0.1975 / +0.0248` | — | — | **BEST ELIGIBLE** |
| Incumbent `r2_norm` | — | — | — | — | — | `0.5344` | `0.5229 / +0.0643 / +0.0910` | `0.5105 / +0.0773 / +0.0942` | — | — | incumbent |
| `R3` Ep 1 (`236.0s`) | `3.00e-5` | `3.2365` (`0.766 / 0.944 / 1.527`) | `2.0941` (`0.1940`) | `6.51 / 2.37` | `5.1205` | `0.5154` | `0.5218 / -0.0026 / +0.1039` | `0.5079 / +0.0070 / +0.1047` | `45.7%` | `5,835 MB / 73.9%` | `no_imp=1/4` |
| **`R3` Ep 2 (`233.6s`)** | `2.95e-5` | `3.2518` (`0.761 / 0.941 / 1.550`) | `2.0820` (`0.1917`) | `6.75 / 2.26` | `5.1235` | **`0.5156`** | `0.5224 / -0.0133 / +0.1233` | `0.5155 / -0.0135 / +0.1199` | `82.8%` | `5,835 MB / 82.1%` | **BEST `R3`** (`2/4`) |
| `R3` Ep 3 (`235.4s`) | `2.81e-5` | `3.1660` (`0.752 / 0.939 / 1.476`) | `2.0678` (`0.1901`) | `6.65 / 2.20` | `5.1762` | `0.5107` | `0.5201 / -0.0260 / +0.1095` | `0.5135 / -0.0229 / +0.1156` | `97.7%` | `5,835 MB / 86.0%` | `no_imp=3/4` |
| `R3` Ep 4 (`234.1s`) | `2.58e-5` | `3.1169` (`0.746 / 0.938 / 1.433`) | `2.0585` (`0.1891`) | `6.78 / 2.18` | `5.2099` | `0.5073` | `0.5174 / -0.0189 / +0.1141` | `0.5093 / -0.0300 / +0.1201` | **`100.0%`** | `5,835 MB / 81.8%` | **EARLY STOP (`4/4`)** |

Full epoch-by-epoch telemetry: `docs/assets/stage6_5/curve.json` and `docs/assets/stage6_5/complete.json`.

---

## 5. Section 4 — Final Verification (Full Latent Galleries & Fixed 512-Image Cohort)

### 5.1 Full-Gallery Native DINO Latent Evaluation (Global & Spatial Reported Separately)

| Model | Split (Gallery) | Global 2-Way | Med. Rank | MRR | Top-1 / Top-5 / Top-10 | Global Cos | **Global Eff. Rank (PR)** | Patch Cos (`16×16` / `4×4`) | **Loc 2-Way** | **Spatial Eff. Rank `4×4` (`16×16`)** | Spatial RMS Ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `r1_raw` | `val_holdout` (`1tr`, 2,925) | `0.7156` | `601.0` | `0.0134` | `0.31% / 1.44% / 2.63%` | `0.0946` | `7.91` (`4.58`) | `0.0238 / 0.0423` | `0.5951` | `6.86` (`8.27`) | `3.39%` |
| `r1_norm` | `val_holdout` (`1tr`, 2,925) | `0.7156` | `601.0` | `0.0134` | `0.31% / 1.44% / 2.63%` | `0.0946` | `9.90` (`5.70`) | `0.0238 / 0.0423` | `0.5951` | `7.80` (`9.53`) | `75.61%` |
| `r2_norm` | `val_holdout` (`1tr`, 2,925) | **`0.7291`** | **`548.0`** | `0.0147` | `0.31% / 1.50% / 2.60%` | `0.0831` | **`36.94`** (`16.88`) | `0.0203 / 0.0394` | `0.5897` | **`10.47`** (`13.76`) | `75.61%` |
| `r3_norm` | `val_holdout` (`1tr`, 2,925) | `0.7169` | `580.0` | **`0.0150`** | **`0.38%`** `/ 1.47% / 2.56%` | `0.0854` | `36.73` (`17.28`) | `0.0212 / 0.0413` | `0.5936` | `9.49` (`12.37`) | `75.61%` |
| `r1_raw` | `val_multirep` (`avg`, 2,977) | `0.7859` | `394.0` | `0.0187` | `0.57% / 1.98% / 3.12%` | `0.1275` | `5.92` (`3.50`) | `0.0322 / 0.0560` | `0.6262` | `6.27` (`7.64`) | `2.53%` |
| `r1_norm` | `val_multirep` (`avg`, 2,977) | `0.7859` | `394.0` | `0.0187` | `0.57% / 1.98% / 3.12%` | `0.1275` | `7.22` (`4.19`) | `0.0322 / 0.0560` | `0.6262` | `7.12` (`8.76`) | `75.62%` |
| `r2_norm` | `val_multirep` (`avg`, 2,977) | **`0.8289`** | **`296.0`** | `0.0238` | **`0.64%`** `/ 2.42% / 4.27%` | `0.1259` | `24.02` (`10.04`) | `0.0280 / 0.0531` | `0.6237` | **`9.67`** (`12.96`) | `75.62%` |
| `r3_norm` | `val_multirep` (`avg`, 2,977) | `0.8215` | `301.0` | **`0.0242`** | `0.60% / `**`2.49% / 5.24%`** | **`0.1348`** | **`25.12`** (`11.11`) | `0.0297 / `**`0.0567`** | **`0.6304`** | `8.96` (`11.77`) | `75.62%` |

**Key latent insight:** While InfoNCE expanded global effective rank `4.1×–4.7×` (`5.9 → 25.1` avg, `7.9 → 36.7` 1tr), **spatial patch effective rank remains severely collapsed at `8.96–10.47` (`4×4`) / `11.77–13.76` (`16×16`) out of `1,024` channels** — utilizing `< 4.1%` of the existing 256-D linear readout capacity!

### 5.2 Fixed 512-Image Decoded Cohort — Single-Trial (`first_trial`, `n = 512`)

| Mode | Clip % | Pix `r` | **Pix Res `r`** | SSIM | **Edge `4×4` Res Cos** | Luma `4×4` Res Cos | **ConvNeXt Cos** | **ConvNeXt 2-Way (vs 0.50 CI)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | `0.77%` | `0.8756` | `+0.8720` | `0.5571` | `+0.9677` | `+0.9895` | `0.9296` | `1.0000` (`[+0.500, +0.500]`) |
| `train_mean` | `0.00%` | `0.1821` | `0.0000` | `0.3928` | `0.0000` | `0.0000` | `0.3277` | `0.5000` |
| `r1_raw` (S6.2) | `0.00%` | `0.1784` | `+0.0116` | `0.3935` | `+0.0712` | `+0.0456` | `0.3339` | `0.5020` (`[-0.025, +0.027]`) |
| `r1_amp` (S6.3, `32, 4`) | `0.06%` | `0.1076` | `+0.0279` | `0.3423` | `-0.2197` | `+0.0509` | `0.3465` | `0.5111` (`[-0.014, +0.037]`) |
| **`r1_norm` (Selected)** | `0.10%` | `0.0540` | `+0.0298` | `0.2901` | **`+0.1664`** | `+0.0743` | `0.2914` | `0.5306` (`[+0.004, +0.057]`) |
| `r2_norm` (S6.4) | `0.00%` | `0.1707` | `+0.0606` | `0.3771` | `+0.0655` | `+0.0395` | `0.3402` | **`0.5312`** (`[+0.006, +0.057]`) |
| **`r3_norm` (S6.5, Ep 2)** | **`0.00%`** | **`0.1948`** | **`+0.0860`** | **`0.4025`** | `+0.0083` | **`+0.0808`** | `0.3344` | `0.5227` (`[-0.002, +0.049]`) |
| `selected_shuffled_norm` | `0.10%` | `0.0457` | `+0.0203` | `0.2513` | `+0.0502` | `+0.0410` | `0.2850` | `0.4870` (`[-0.038, +0.012]`) |
| `selected_random_norm` | `0.03%` | `0.0406` | `+0.0078` | `0.2781` | `+0.0230` | `+0.0259` | `0.2855` | `0.5033` (`[-0.022, +0.029]`) |
| `selected_wrong_position_norm` | `0.10%` | `0.0309` | `-0.0067` | `0.2387` | `-0.0213` | `+0.0254` | `0.2792` | `0.5173` (`[-0.007, +0.043]`) |
| `r3_shuffled_norm` | `0.00%` | `0.1755` | `+0.0583` | `0.3915` | `-0.0771` | `+0.0118` | `0.3281` | `0.5006` (`[-0.023, +0.025]`) |
| `r3_random_norm` | `0.00%` | `0.1733` | `+0.0573` | `0.4004` | `-0.0611` | `+0.0187` | `0.3211` | `0.5077` (`[-0.018, +0.033]`) |
| `r3_wrong_position_norm` | `0.00%` | `0.1739` | `+0.0631` | `0.3693` | `-0.0472` | `+0.0482` | `0.3236` | `0.5143` (`[-0.011, +0.040]`) |

### 5.3 Fixed 512-Image Decoded Cohort — Multi-Rep Averaged (`averaged`, `n = 512`)

| Mode | Clip % | Pix `r` | **Pix Res `r`** | SSIM | **Edge `4×4` Res Cos** | Luma `4×4` Res Cos | **ConvNeXt Cos** | **ConvNeXt 2-Way (vs 0.50 CI)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | `0.77%` | `0.8756` | `+0.8720` | `0.5571` | `+0.9677` | `+0.9895` | `0.9296` | `1.0000` (`[+0.500, +0.500]`) |
| `train_mean` | `0.00%` | `0.1821` | `0.0000` | `0.3928` | `0.0000` | `0.0000` | `0.3277` | `0.5000` |
| `r1_raw` (S6.2) | `0.00%` | `0.1802` | `+0.0167` | `0.3956` | `+0.0960` | `+0.0386` | `0.3331` | `0.5015` (`[-0.022, +0.025]`) |
| `r1_amp` (S6.3, `1, 32`) | `0.01%` | `0.0694` | `+0.0374` | `0.3363` | `+0.1942` | `+0.0626` | `0.2993` | `0.5113` (`[-0.015, +0.037]`) |
| **`r1_norm` (Selected)** | `0.10%` | `0.0645` | `+0.0378` | `0.3108` | **`+0.2134`** | `+0.0733` | `0.2965` | **`0.5322`** (`[+0.006, +0.058]`) |
| `r2_norm` (S6.4) | `0.00%` | `0.1853` | `+0.0758` | `0.3950` | `+0.0445` | `+0.0091` | **`0.3443`** | `0.5285` (`[+0.002, +0.054]`) |
| **`r3_norm` (S6.5, Ep 2)** | **`0.00%`** | **`0.2069`** | **`+0.1105`** | **`0.4095`** | `-0.0126` | **`+0.0913`** | `0.3379` | `0.5208` (`[-0.006, +0.047]`) |
| `selected_shuffled_norm` | `0.10%` | `0.0329` | `+0.0092` | `0.2571` | `+0.0515` | `+0.0281` | `0.2875` | `0.4981` (`[-0.025, +0.023]`) |
| `selected_random_norm` | `0.03%` | `0.0355` | `+0.0070` | `0.2856` | `+0.0956` | `+0.0266` | `0.2613` | `0.4971` (`[-0.030, +0.023]`) |
| `selected_wrong_position_norm` | `0.09%` | `0.0414` | `-0.0014` | `0.2592` | `-0.0221` | `+0.0227` | `0.2816` | `0.5288` (`[+0.003, +0.054]`) |
| `r3_shuffled_norm` | `0.00%` | `0.1824` | `+0.0579` | `0.3943` | `-0.1417` | `+0.0307` | `0.3310` | `0.4938` (`[-0.032, +0.018]`) |
| `r3_random_norm` | `0.00%` | `0.1785` | `+0.0576` | `0.4050` | `-0.0559` | `+0.0326` | `0.3219` | `0.4967` (`[-0.028, +0.020]`) |
| `r3_wrong_position_norm` | `0.00%` | `0.1830` | `+0.0801` | `0.3843` | `-0.0984` | `+0.0466` | `0.3323` | `0.5221` (`[-0.002, +0.048]`) |

### 5.4 Paired 2,000-Draw Bootstrap 95% CIs & Promotion Gate Audit

| Comparison | Regime | `pixel_residual_pearson_r` `Δ` [95% CI] | `edge_4x4_residual_cos` `Δ` [95% CI] | `convnext_cos` `Δ` [95% CI] | `convnext_2way` `Δ` [95% CI] |
|---|---|---:|---:|---:|---:|
| `r3_norm - r2_norm` | `first_trial` | **`+0.0254`** `[+0.0120, +0.0387]` | `-0.0572` `[-0.0750, -0.0397]` | `-0.0058` `[-0.0118, +0.0003]` | `-0.0085` `[-0.0187, +0.0013]` |
| `r3_norm - r2_norm` | `averaged` | **`+0.0347`** `[+0.0202, +0.0496]` | `-0.0571` `[-0.0748, -0.0407]` | `-0.0064` `[-0.0115, -0.0015]` | `-0.0077` `[-0.0169, +0.0011]` |
| `r3_norm - r1_raw` | `averaged` | **`+0.0938`** `[+0.0756, +0.1123]` | `-0.1086` `[-0.1476, -0.0723]` | `+0.0048` `[-0.0011, +0.0106]` | **`+0.0193`** `[+0.0041, +0.0331]` |
| `r3_norm - r3_shuffled` | `averaged` | **`+0.0526`** `[+0.0310, +0.0747]` | **`+0.1291`** `[+0.0971, +0.1596]` | **`+0.0069`** `[+0.0003, +0.0134]` | **`+0.0270`** `[+0.0145, +0.0392]` |
| `r3_norm - r3_random` | `averaged` | **`+0.0529`** `[+0.0310, +0.0749]` | **`+0.0434`** `[+0.0079, +0.0789]` | **`+0.0160`** `[+0.0092, +0.0228]` | **`+0.0241`** `[+0.0126, +0.0353]` |
| `r3_norm - r3_wrong_pos` | `first_trial` | **`+0.0229`** `[+0.0056, +0.0393]` | **`+0.0555`** `[+0.0201, +0.0918]` | **`+0.0108`** `[+0.0038, +0.0181]` | `+0.0084` `[-0.0059, +0.0230]` |
| `r3_norm - r3_wrong_pos` | `averaged` | **`+0.0304`** `[+0.0119, +0.0491]` | **`+0.0858`** `[+0.0579, +0.1133]` | `+0.0056` `[-0.0019, +0.0129]` | `-0.0013` `[-0.0144, +0.0122]` |
| `selected(r1_norm) - wrong_pos` | `averaged` | **`+0.0392`** `[+0.0222, +0.0555]` | **`+0.2355`** `[+0.1979, +0.2732]` | **`+0.0149`** `[+0.0027, +0.0272]` | `+0.0035` `[-0.0162, +0.0236]` |

**Promotion gate summary (12 checks per regime):**
- `selected (r1_norm)`: `first_trial` **7 / 12** (`DO NOT PROMOTE`), `averaged` **10 / 12** (`DO NOT PROMOTE`, failed `convnext_2way_beats_wrong_pos` and `convnext_cos_beats_shuffled`).
- `r3_norm`: `first_trial` **9 / 12** (`DO NOT PROMOTE`, failed `convnext_2way_above_chance`, `convnext_2way_beats_wrong_pos`, `convnext_cos_beats_shuffled`), `averaged` **9 / 12** (`DO NOT PROMOTE`, failed `convnext_2way_above_chance`, `convnext_2way_beats_wrong_pos`, `convnext_cos_beats_wrong_pos`).

---

## 6. Visual Inspection of Actual Decoded Images

Rendered comparison grids (committed under `docs/assets/stage6_5/grids/`):
- **Historical 12-image cohort:** `cohort12_first_trial_preview.jpg`, `cohort12_averaged_preview.jpg`
- **64 additional validation images (2 pages × 32 images each):** `extra64_first_trial_p1_preview.jpg`, `extra64_first_trial_p2_preview.jpg`, `extra64_averaged_p1_preview.jpg`, `extra64_averaged_p2_preview.jpg`
- **Per-image 512-image CSVs:** `per_image_512_first_trial.csv`, `per_image_512_averaged.csv`

**Direct visual findings across all 76 inspected stimuli:**
1. **`R1-Norm` (selected incumbent):** High-contrast dark scaly/woven mesh rings across almost every image. Its coarse center-darkened silhouette artificially drives high `edge_4x4_residual_cos` (`+0.2134`) while producing visually distorted artifacts and very poor pixel correlation (`0.0645`).
2. **`R2` → `R3` progression:** Scaling decoder supervision 18× to all `9,150` unique images removes almost all residual woven texture from `R2` and produces cleaner, better-toned global/coarse-spatial color and foreground-vs-background luminance polarity (most visible on high-contrast centered objects on bright backgrounds such as `stim-train05490`, `stim-train04747`, `stim-train05675`, `stim-train01817`, `stim-train03775`).
3. **No recognizable objects yet:** Despite `R3`'s record Stage 6 pixel residual correlation (`+0.1105`) and SSIM (`0.4095`), **zero stimuli are visually recognizable** in `R1-Norm`, `R2`, or `R3`. Every `R3` prediction remains a smooth low-frequency cloud.

---

## 7. Evidence-Backed Recommendation: Next Justified Step

Comparing the three candidate next steps against the Stage 6.5 evidence:

1. **Primary justified next step — Reconstruction-specific UBM LoRA fine-tuning paired with additional multi-subject EEG training data (THINGS-EEG2 `sub-01..sub-10`):**
   - **Why NOT output capacity first?** Section 1 proved that a 256-D linear output subspace (`PCA-256`) already recovers **`83.5%–87.4%`** of oracle pixel correlation and **`0.981–0.996`** ConvNeXt 2-way with crisp recognizable objects, yet `R1`, `R2`, and `R3` only occupy **`s_er ≈ 7–10.5` spatial dimensions out of `256` available (`< 4.1%`)**. Increasing output capacity (`256 → 512 → GELU → 1024`) while keeping the same noisy single-subject frozen `A0` UBM tokens cannot break a spatial SNR floor of `patch_cos = 0.021–0.030`.
   - **Why reconstruction-specific UBM LoRA + multi-subject EEG data?** Stage 6.1 Run `A0` LP-LoRA was trained exclusively for **global semantic CLIP retrieval** (pooling away retinotopic/spatial visual information) and remained frozen across Stages 6.2–6.5. Scaling decoder supervision 18× on `sub-01` (`9,150` unique images/epoch, `100%` trial coverage) hit an immediate overfitting wall (`dev_select` latent loss climbed from Epoch 1: `5.1205 → 5.2099`) and could not raise spatial patch cosine past `0.030` or spatial effective rank past `9.5`. Unfreezing a reconstruction-specific UBM LoRA trained directly on native DINO spatial patch alignment — supported by `~10×` more EEG trials from multi-subject THINGS-EEG2 (`sub-01..sub-10`) to prevent Epoch-1 overfitting — directly attacks the binding upstream spatial-SNR bottleneck.
2. **Secondary supporting refinements once upstream spatial SNR improves:**
   - Initialize `out_proj` from the `train_fit` `PCA-256` basis (or upgrade `out_proj` to the preferred nonlinear `256 → 512 → GELU → 1024` head) to eliminate `R2/R3`'s documented **learned-basis deficiency** (`32.7%` vs `53.6%` spatial variance).
   - Pair decoder L1 supervision with a perceptual / gradient-preserving loss and replace `edge_4x4_residual_cos` in checkpoint selection so woven artifacts (`r1_norm`) cannot outscore cleaner reconstructions (`r2_norm`, `r3_norm`).

**Per Stage 6.5 stop rules: no further experiments were started, readout width was kept unchanged, and UBM LoRA remains frozen.**
