# Stage 6.4 — Directional Native DINO Reconstruction (`R2`)

**Base commit:** `91b8b4d` (Stage 6.3 verified).  
**Experiment status:** **COMPLETE** (single training run on RTX 4090, `1,442.7 s` / `24.0 min`).  
**Verdict:** **`DO NOT PROMOTE R2 — STOP AND DO NOT AUTO-START ANOTHER EXPERIMENT`**

---

## 1. Executive Summary

Stage 6.4 replaced Stage 6.2's amplitude-collapsing NMSE regression objective with:
1. Differentiable component-wise RMS normalization (`normalize_native_delta()`, `0.75 * ref_g`, `0.75 * ref_s`) anchored to unique `train_fit` median target component RMS (`ref_g = 0.478645`, `ref_s = 0.861518`) with raw deltas averaged **before** normalization in multi-trial regimes.
2. A purely directional + contrastive latent objective (`L_latent = L_g + L_s + L_c`, no NMSE in training) for Epochs 1–4, followed by full latent training plus direct decoder-supervised multi-scale RGB L1 training (`L = L_g + L_s + 2 * L_i`) through frozen `RecoveryRAE("large").decode_raw()` on 512 unique `train_fit` images per epoch in Epochs 5–8.

**What genuinely improved (strongest native-RAE numbers in Stage 6 so far):**
- **Full-gallery native DINO latent retrieval jumped materially over Stage 6.2 `R1`:**
  - `val_holdout` (`first_trial`, 2,925-way): pairwise 2-way `0.7156 → 0.7291`, median rank `601 → 548`, global effective rank `7.91 → 36.94` (**4.7× de-collapse**).
  - `val_multirep` (`averaged`, 2,977-way): pairwise 2-way **`0.7859 → 0.8289`** (+4.30 pts), median rank **`394 → 296`**, MRR `0.0187 → 0.0238`, top-10 `3.12% → 4.27%`, global effective rank `5.92 → 24.02` (**4.1× de-collapse**).
- **Amplitude collapse eliminated with virtually zero decoder clipping:**
  - Exact normalized component RMS (`0.358983` global = `73.81%` of 512 target RMS; `0.646138` spatial = `75.16%` of 512 target RMS) with `clipping_fraction = 5.0e-6` (`first_trial`) and `1.7e-7` (`averaged`).
- **Decoded ConvNeXt 2-way identification is statistically above chance (`0.50`) AND beats `r1_raw`, `r1_amp`, `train_mean`, `r2_shuffled_norm`, and `r2_random_norm` in BOTH regimes (first time in Stage 6):**
  - `first_trial` (`n=512`): **`0.5312`** (`+0.0312` vs chance, 95% CI `[+0.0048, +0.0577]`; `Δ vs r1_raw = +0.0291`, `Δ vs r1_amp = +0.0201`, `Δ vs shuf = +0.0289`, `Δ vs rand = +0.0416` — all 95% CIs strictly positive).
  - `averaged` (`n=512`): **`0.5285`** (`+0.0285` vs chance, 95% CI `[+0.0028, +0.0544]`; `Δ vs r1_raw = +0.0270`, `Δ vs r1_amp = +0.0172`, `Δ vs shuf = +0.0315`, `Δ vs rand = +0.0297` — all 95% CIs strictly positive).
- **Decoded pixel residual correlation jumped 4.5×–5.2× over Stage 6.2 `R1` and ~2× over Stage 6.3 `R1-Amp`:**
  - `first_trial`: `pixel_residual_pearson_r` `+0.0116 (R1) → +0.0279 (R1-Amp) → +0.0606 (R2)` (`Δ vs R1 = +0.0490`, CI `[+0.0304, +0.0674]`).
  - `averaged`: `pixel_residual_pearson_r` `+0.0167 (R1) → +0.0374 (R1-Amp) → +0.0758 (R2)` (`Δ vs R1 = +0.0591`, CI `[+0.0389, +0.0792]`).
  - `edge_4x4_residual_cos` beats **all** normalized controls including `wrong_position` with large positive CIs (`first_trial`: `+0.0655 vs -0.0218`, `Δ = +0.0873` CI `[+0.0444, +0.1257]`; `averaged`: `+0.0445 vs -0.0586`, `Δ = +0.1031` CI `[+0.0697, +0.1362]`).

**Why `R2` is NOT promoted:**
1. **Strict 12-check promotion gate failed exclusively against `r2_wrong_position_norm` in both regimes:**
   - `averaged` passed **10 / 12** checks, failing `convnext_2way_beats_wrong_pos` (`0.5285 vs 0.5215`, `Δ = +0.0070`, CI `[-0.0064, +0.0207]`) and `spatial_res_beats_wrong_pos` (`+0.0758 vs +0.0690`, `Δ = +0.0069`, CI `[-0.0153, +0.0278]`).
   - `first_trial` passed **9 / 12** checks, failing `convnext_2way_beats_wrong_pos` (`0.5312 vs 0.5191`, CI `[-0.0019, +0.0266]`), `convnext_cos_beats_wrong_pos` (`0.3402 vs 0.3367`, CI `[-0.0042, +0.0110]`), and `spatial_res_beats_wrong_pos` (`+0.0606 vs +0.0478`, CI `[-0.0060, +0.0304]`).
   - Because `r2_wrong_position_norm` preserves the **exact predicted global component `g`** and only permutes the 256 patch positions of `s`, this proves that most of `R2`'s above-chance semantic identification (`~0.52` of `0.53`) and coarse residual pixel correlation (`+0.0690` of `+0.0758` in averaged mode) comes from global color/brightness/vignette `g`, not spatially localized object parts.
2. **Visual inspection confirms no recognizable objects yet:** While `R2` eliminates Stage 6.2's flat gray collapse and suppresses Stage 6.3 `R1-Amp`'s harsh woven/solid-color artifacts, every decoded `R2` tile remains a soft, fibrous/cloudy center-weighted texture patch — far from the Oracle or recognizable natural photographs.
3. **Training curve & SNR diagnosis:** Single-subject EEG native DINOv2 latent cosine similarity remains `0.083` (`1-trial`) / `0.126` (`averaged`) globally and `0.020` / `0.028` per patch (~98–99% orthogonal noise energy). Rescaling noisy unit-direction predictions to `0.75 * ref_s` places them off the natural image manifold of the deterministic ViT-XL RAE decoder, and Epochs 1–4 overfit `dev_select` latent loss (`4.861 → 4.945`) while Epochs 5–8 L1 pixel supervision improved `pixel_residual_pearson_r` at the cost of smoothing `edge_4x4_residual_cos` (`+0.201/+0.226` at Epoch 0 down to `+0.112/+0.125` at Epoch 5).

---

## 2. Provenance, Integrity & Frozen-Weight Verification

| Check | Verified Value / SHA-256 |
|---|---|
| Hardware | Existing RTX 4090 pod `rskx420o559clp` (24 GB VRAM, FP32, `TF32=False`) |
| Authoritative official-test exclusion | `200` `stim-test*` IDs in `stimuli.tsv` (`9669cd5e...`), `0` trials in `dev.jsonl` (`a13ca3cb...`), `0` overlap across all `14,415` dev unique images (`official_test_untouched=true`) |
| Disjoint split content hashes | Zero image-ID & zero JPEG SHA-256 overlap: `train_fit=9,150`, `dev_select=1,144`, `dev_calib=1,144`, `dev_eval_union=2,977` |
| Frozen UBM backbone (Stage 6.1 A0 LP-LoRA) | `8ec827fa2a5f97d3371ffbfc3248e84d0f757b5c6ff6cecd98b142246f0bf640` (reused bound FP16 token cache `c620402ba4972719...`) |
| Initialization checkpoint (Stage 6.2 `R1`) | `37d11dd1d8ec4a5920887a53b701ed8df6b9e8de40c25bd1c3b5925b3212c10e` |
| Frozen `RecoveryRAE("large")` | `rev=de59cdf32cc515014081afcfc3ec24d82605b7fb`, weights `0f4e8338d9950261...`, state SHA-256 `9ab871df115533ea...` **bit-identical** at init, post-extract, post-train, and end (`rae_frozen_verified=true`) |
| Native RAE target bank | `14,415` unique dev images, FP16 `[1024, 16, 16]`, `binding_digest=e7d74735ff628edc...` |
| Normalization buffers (`train_fit`, `U=9,150`) | `ref_g = 0.478645`, `ref_s = 0.861518`, `scale = 0.75` (`0.75*ref_g = 0.358983`, `0.75*ref_s = 0.646138`), saved as checkpoint buffers & reload-verified |
| Pre-training gradient-flow check | **PASSED**: `61/61` trainable readout tensors received finite nonzero gradients (`L_i`-only `grad_norm = 4.802627`, combined loss `2.5444`, RAE state hash unchanged) |
| Selected `R2` checkpoint | Epoch `5`, `sel_score = 0.548244`, checkpoint SHA-256 `b1f7939419edcab9ff8bca67cf901fbd8bc54ea0750260b4c9743a4e68fe48df`, strict reload + deterministic probe verified, peak decoder VRAM `3,421 MB` |
| Local regression suite | `244 passed` (all Stage 6.4 contract tests + full repository test suite) |

---

## 3. Training Curve & Epoch 5–8 Selection (`dev_select`, `n=128`)

Optimizer: `AdamW(lr=1e-4, wd=0.05)`, seed `33`, `UniqueStimulusBatchSampler(batch_size=32, drop_last=True)` (`0` duplicate-stimulus batches), grad clip `1.0`, cosine LR decay to `5%` (`5e-6`). Epochs 5–8 added decoder supervision (`L = L_g + L_s + 2 * L_i`) on `512` deterministic unique `train_fit` images/epoch (`microbatch=1`, `grad_accum=4`, `3,421 MB` peak VRAM — no activation checkpointing required).

| Epoch | LR | Train `L_lat` (`L_g` / `L_s` / `L_c`) | `dev_select` `L_lat` (`L_g` / `L_s` / `L_c`) | Diag Raw NMSE (`g` / `s`) | Dec Loss (`L_i`) | `sel_128` Score | `1tr` (`c2w` / `e4` / `res_r`) | `avg` (`c2w` / `e4` / `res_r`) | Best |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **0** (`R1+norm`) | — | — | — | — | — | `0.5864` | `0.5372 / +0.2012 / +0.0378` | `0.5289 / +0.2256 / +0.0330` | ref |
| 1 | `1.00e-4` | `4.0553` (`0.840 / 0.947 / 2.269`) | `4.8611` (`0.906 / 0.962 / 2.993`) | `0.978 / 1.005` | — | — | — | — | |
| 2 | `9.64e-5` | `3.8071` (`0.827 / 0.946 / 2.034`) | `4.8862` (`0.909 / 0.964 / 3.013`) | `0.978 / 1.005` | — | — | — | — | |
| 3 | `8.61e-5` | `3.6105` (`0.811 / 0.946 / 1.853`) | `4.9324` (`0.912 / 0.965 / 3.056`) | `0.979 / 1.006` | — | — | — | — | |
| 4 | `7.07e-5` | `3.4305` (`0.796 / 0.946 / 1.689`) | `4.9445` (`0.911 / 0.966 / 3.068`) | `0.979 / 1.007` | — | — | — | — | |
| **5** | `5.25e-5` | `3.2768` (`0.782 / 0.945 / 1.550`) | `5.0335` (`0.907 / 0.966 / 3.161`) | `0.978 / 1.008` | `2.1242` (`0.2039`) | **`0.5482`** | `0.5266 / +0.1124 / +0.0776` | `0.5104 / +0.1254 / +0.0806` | **BEST** |
| 6 | `3.43e-5` | `3.1623` (`0.770 / 0.945 / 1.448`) | `5.0583` (`0.908 / 0.967 / 3.183`) | `0.979 / 1.009` | `2.1086` (`0.1993`) | `0.5376` | `0.5133 / +0.1085 / +0.0712` | `0.5025 / +0.1293 / +0.0781` | |
| 7 | `1.89e-5` | `3.0697` (`0.760 / 0.944 / 1.365`) | `5.0458` (`0.912 / 0.967 / 3.167`) | `0.979 / 1.009` | `2.0924` (`0.1966`) | `0.5436` | `0.5263 / +0.0960 / +0.0748` | `0.5087 / +0.1134 / +0.0797` | |
| 8 | `8.62e-6` | `3.0162` (`0.755 / 0.944 / 1.318`) | `5.0465` (`0.915 / 0.968 / 3.164`) | `0.980 / 1.009` | `2.0884` (`0.1967`) | `0.5388` | `0.5229 / +0.0864 / +0.0678` | `0.5070 / +0.1046 / +0.0701` | |

Full epoch-by-epoch JSON curve: `docs/assets/stage6_4/curve.json`.

---

## 4. Full-Gallery Native DINO Latent Evaluation

| Model / Variant | Split (Gallery) | Pairwise 2-Way | Median Rank | MRR | Top-1 / Top-5 / Top-10 | Global Cos | Patch Cos (`16×16` / `4×4`) | Loc 2-Way | Global Eff. Rank | Spatial RMS Ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `R1` raw (S6.2) | `val_holdout` (`first_trial`, 2,925) | `0.7156` | `601.0` | `0.0134` | `0.31% / 1.44% / 2.63%` | `0.0946` | `0.0238 / 0.0423` | `0.5951` | `7.91` | `3.39%` |
| **`R2` norm (S6.4)** | `val_holdout` (`first_trial`, 2,925) | **`0.7291`** | **`548.0`** | **`0.0147`** | `0.31% / 1.50% / 2.60%` | `0.0831` | `0.0203 / 0.0394` | `0.5897` | **`36.94`** | **`75.61%`** |
| `R1` raw (S6.2) | `val_multirep` (`averaged`, 2,977) | `0.7859` | `394.0` | `0.0187` | `0.57% / 1.98% / 3.12%` | `0.1275` | `0.0322 / 0.0560` | `0.6262` | `5.92` | `2.53%` |
| **`R2` norm (S6.4)** | `val_multirep` (`averaged`, 2,977) | **`0.8289`** | **`296.0`** | **`0.0238`** | **`0.64% / 2.42% / 4.27%`** | `0.1259` | `0.0280 / 0.0531` | `0.6237` | **`24.02`** | **`75.62%`** |

Key observation: InfoNCE + directional training dramatically improved global semantic discriminability (`+4.30 pts` averaged 2-way, `4.1×–4.7×` effective rank expansion) while keeping spatial localization 2-way (`0.5897` / `0.6237`) nearly unchanged relative to `R1` (`0.5951` / `0.6262`).

---

## 5. Fixed 512-Image Decoded Evaluation & Paired Bootstrap 95% CIs

### 5.1 Single-Trial (`first_trial`, `n = 512`)

| Mode | Global / Spatial RMS vs Target | Clip % | Pix `r` | **Pix Res `r`** | SSIM | **Edge `4×4` Res Cos** | Luma `4×4` Res Cos | **ConvNeXt Cos** | **ConvNeXt 2-Way (vs 0.50 CI)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | `100.0% / 100.0%` | `0.77%` | `0.9437` | `+0.9484` | `0.7336` | `+0.9677` | `+0.9718` | `0.9296` | `1.0000` (`[+0.500, +0.500]`) |
| `train_mean` | `0.0% / 0.0%` | `0.00%` | `0.1795` | `0.0000` | `0.3910` | `0.0000` | `0.0000` | `0.3278` | `0.5000` |
| `r1_raw` (S6.2) | `13.3% / 3.3%` | `0.00%` | `0.1784` | `+0.0116` | `0.3935` | `+0.0712` | `+0.0456` | `0.3339` | `0.5020` (`[-0.022, +0.028]`) |
| `r1_amp` (S6.3, `32, 4`) | `426.4% / 13.2%` | `0.06%` | `0.1076` | `+0.0279` | `0.3423` | `-0.2197` | `+0.0509` | `0.3465` | `0.5111` (`[-0.014, +0.036]`) |
| **`r2_norm` (S6.4)** | **`73.8% / 75.2%`** | **`0.0005%`** | `0.1707` | **`+0.0606`** | `0.3771` | **`+0.0655`** | `+0.0395` | **`0.3402`** | **`0.5312`** (`[+0.005, +0.058]`) |
| `r2_shuffled_norm` | `73.8% / 75.2%` | `0.0005%` | `0.1548` | `+0.0378` | `0.3544` | `-0.0545` | `-0.0218` | `0.3295` | `0.5023` (`[-0.024, +0.028]`) |
| `r2_random_norm` | `73.8% / 75.2%` | `0.0000%` | `0.1589` | `+0.0318` | `0.3844` | `-0.0395` | `-0.0395` | `0.3231` | `0.4896` (`[-0.035, +0.014]`) |
| `r2_wrong_position_norm` | `73.8% / 75.2%` | `0.0009%` | `0.1506` | `+0.0478` | `0.3358` | `-0.0218` | `+0.0385` | `0.3367` | `0.5191` (`[-0.006, +0.044]`) |

### 5.2 Averaged Multi-Rep (`averaged`, `n = 512`, raw deltas averaged BEFORE normalization)

| Mode | Global / Spatial RMS vs Target | Clip % | Pix `r` | **Pix Res `r`** | SSIM | **Edge `4×4` Res Cos** | Luma `4×4` Res Cos | **ConvNeXt Cos** | **ConvNeXt 2-Way (vs 0.50 CI)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | `100.0% / 100.0%` | `0.77%` | `0.9437` | `+0.9484` | `0.7336` | `+0.9677` | `+0.9718` | `0.9296` | `1.0000` (`[+0.500, +0.500]`) |
| `train_mean` | `0.0% / 0.0%` | `0.00%` | `0.1795` | `0.0000` | `0.3910` | `0.0000` | `0.0000` | `0.3278` | `0.5000` |
| `r1_raw` (S6.2) | `10.2% / 2.5%` | `0.00%` | `0.1802` | `+0.0167` | `0.3956` | `+0.0960` | `+0.0386` | `0.3331` | `0.5015` (`[-0.023, +0.027]`) |
| `r1_amp` (S6.3, `1, 32`) | `10.2% / 80.0%` | `0.01%` | `0.0694` | `+0.0374` | `0.3363` | `+0.1942` | `+0.0626` | `0.2993` | `0.5114` (`[-0.013, +0.038]`) |
| **`r2_norm` (S6.4)** | **`73.8% / 75.2%`** | **`0.0000%`** | **`0.1853`** | **`+0.0758`** | `0.3950` | **`+0.0445`** | `+0.0091` | **`0.3443`** | **`0.5285`** (`[+0.003, +0.054]`) |
| `r2_shuffled_norm` | `73.8% / 75.2%` | `0.0000%` | `0.1649` | `+0.0394` | `0.3741` | `-0.0944` | `-0.0014` | `0.3354` | `0.4970` (`[-0.029, +0.020]`) |
| `r2_random_norm` | `73.8% / 75.2%` | `0.0000%` | `0.1759` | `+0.0398` | `0.3993` | `-0.0655` | `-0.0467` | `0.3255` | `0.4988` (`[-0.025, +0.023]`) |
| `r2_wrong_position_norm` | `73.8% / 75.2%` | `0.0001%` | `0.1651` | `+0.0690` | `0.3597` | `-0.0586` | `+0.0331` | `0.3378` | `0.5215` (`[-0.005, +0.048]`) |

### 5.3 Paired 2,000-Draw Bootstrap 95% CIs (`r2_norm` minus Comparator) & Promotion Gate

| Comparison (`r2_norm - comparator`) | Regime | `pixel_residual_pearson_r` `Δ` [95% CI] | `edge_4x4_residual_cos` `Δ` [95% CI] | `convnext_cos` `Δ` [95% CI] | `convnext_2way` `Δ` [95% CI] |
|---|---|---:|---:|---:|---:|
| vs `r1_raw` (S6.2) | `first_trial` | **`+0.0490` `[+0.0304, +0.0674]`** | `-0.0057` `[-0.0375, +0.0285]` | `+0.0062` `[-0.0007, +0.0132]` | **`+0.0291` `[+0.0125, +0.0464]`** |
| vs `r1_amp` (S6.3) | `first_trial` | **`+0.0327` `[+0.0049, +0.0600]`** | **`+0.2852` `[+0.2447, +0.3278]`** | `-0.0064` `[-0.0134, +0.0004]` | **`+0.0201` `[+0.0062, +0.0346]`** |
| vs `r2_shuffled_norm` | `first_trial` | **`+0.0228` `[+0.0026, +0.0423]`** | **`+0.1200` `[+0.0782, +0.1632]`** | **`+0.0107` `[+0.0031, +0.0182]`** | **`+0.0289` `[+0.0145, +0.0428]`** |
| vs `r2_random_norm` | `first_trial` | **`+0.0288` `[+0.0094, +0.0486]`** | **`+0.1050` `[+0.0621, +0.1506]`** | **`+0.0170` `[+0.0092, +0.0255]`** | **`+0.0416` `[+0.0268, +0.0561]`** |
| vs `r2_wrong_position_norm` | `first_trial` | `+0.0128` `[-0.0060, +0.0304]` (**FAIL**) | **`+0.0873` `[+0.0444, +0.1257]`** | `+0.0035` `[-0.0042, +0.0110]` (**FAIL**) | `+0.0121` `[-0.0019, +0.0266]` (**FAIL**) |
| vs `r1_raw` (S6.2) | `averaged` | **`+0.0591` `[+0.0389, +0.0792]`** | `-0.0515` `[-0.0878, -0.0175]` | **`+0.0112` `[+0.0047, +0.0177]`** | **`+0.0270` `[+0.0114, +0.0421]`** |
| vs `r1_amp` (S6.3) | `averaged` | **`+0.0384` `[+0.0139, +0.0618]`** | `-0.1496` `[-0.1825, -0.1170]` | **`+0.0450` `[+0.0353, +0.0559]`** | **`+0.0172` `[+0.0018, +0.0333]`** |
| vs `r2_shuffled_norm` | `averaged` | **`+0.0364` `[+0.0179, +0.0552]`** | **`+0.1389` `[+0.1001, +0.1766]`** | **`+0.0089` `[+0.0013, +0.0166]`** | **`+0.0315` `[+0.0188, +0.0446]`** |
| vs `r2_random_norm` | `averaged` | **`+0.0361` `[+0.0191, +0.0537]`** | **`+0.1100` `[+0.0667, +0.1522]`** | **`+0.0187` `[+0.0115, +0.0262]`** | **`+0.0297` `[+0.0169, +0.0418]`** |
| vs `r2_wrong_position_norm` | `averaged` | `+0.0069` `[-0.0153, +0.0278]` (**FAIL**) | **`+0.1031` `[+0.0697, +0.1362]`** | **`+0.0065` `[+0.0003, +0.0132]`** | `+0.0070` `[-0.0064, +0.0207]` (**FAIL**) |

**Subset consistency (existing `76` vs new `436` images):**
- `first_trial`: `convnext_2way = 0.5127` (`76`) / `0.5344` (`436`), `pixel_residual_pearson_r = +0.0514` (`76`) / `+0.0622` (`436`).
- `averaged`: `convnext_2way = 0.4977` (`76`) / `0.5339` (`436`), `pixel_residual_pearson_r = +0.0755` (`76`) / `+0.0759` (`436`).

---

## 6. Actual Decoded Comparison Grids (Historical 12-Image Cohort)

Columns left to right: **Original**, **Oracle (1.0)**, **R1 (S6.2)**, **R1-Amp (S6.3)**, **R2 (S6.4)**, **R2-Shuf**, **R2-Rand**, **R2-WrongPos**.

### Single-Trial (`first_trial`)
![Stage 6.4 Historical 12-Image Comparison — Single-Trial](assets/stage6_4/grids/cohort12_first_trial_preview.jpg)

### Averaged Multi-Rep (`averaged`)
![Stage 6.4 Historical 12-Image Comparison — Averaged](assets/stage6_4/grids/cohort12_averaged_preview.jpg)

**Direct visual inspection:**
- **`R1 (S6.2)`** collapses completely to uniform flat neutral gray rippled squares.
- **`R1-Amp (S6.3)`** breaks collapse into solid-color / hatched tiles (`first_trial`, `32, 4`) or harsh grayscale/sepia woven blobs with dark boundary rings (`averaged`, `1, 32`).
- **`R2 (S6.4)`** eliminates both flat gray collapse and harsh woven artifacts, producing softer natural-toned center-weighted patches with coarse color/luminance correspondence (warm reddish/brownish tones on cranberries/chili/brownies, darker cool tones on aquarium/revolver/hand-truck, horizontal dark band on camping cot, dual side lobes on the cordless phones `stim-train10288`).
- **Critical limitation:** **No recognizable objects or crisp semantic parts emerge** in any of the 12 images — `R2 (S6.4)` remains in the same blurry fibrous/cloudy texture family as `R2-Shuf` and `R2-Rand`, and `R2-WrongPos` confirms that permuting all 256 spatial patch positions destroys the center vignette while leaving nearly all of `R2`'s coarse color/brightness and ConvNeXt identification intact.

---

## 7. Scientific Conclusion & Stopping Decision

Stage 6.4 definitively answers the question posed after Stage 6.3:
- Removing NMSE, enforcing differentiable component-wise RMS normalization (`0.75 * ref_g`, `0.75 * ref_s`), adding global InfoNCE, and backpropagating multi-scale RGB L1 directly through frozen `RecoveryRAE("large").decode_raw()` **genuinely recovers statistically significant above-chance decoded ConvNeXt identification (`0.5312` 1-trial, `0.5285` averaged), 4.5×–5.2× higher pixel residual correlation (`+0.0606` / `+0.0758`), zero clipping, and `0.8289` averaged latent 2-way retrieval.**
- **However, deterministic RAE decoding of low-SNR native DINOv2 EEG predictions (`global_cos ≈ 0.08–0.13`, `patch_cos ≈ 0.02–0.03`) still cannot produce recognizable natural images or beat `wrong_position` on all strict promotion gates**, because ~98–99% of normalized patch latent energy remains orthogonal to the true DINOv2 target and sits off the RAE decoder's natural image manifold.

**Per Stage 6.4 policy: `R2` is NOT promoted, all artifacts are pushed, and no follow-up experiment is automatically started.**

---

## 8. Committed Artifacts

- Code & tests:
  - `src/mindseye/models/reconstruction_first.py` (`rms`, `normalize_native_delta`, `compute_reference_rms`, `centered_global_cosine_loss`, `spatial_patch_cosine_loss`, `symmetric_global_infonce_loss`, `multiscale_rgb_l1_loss`, `ref_g`/`ref_s` checkpoint buffers)
  - `src/mindseye/stage6_2_rae.py` (`stage6_4_selection_score`, `evaluate_stage6_4_promotion_gate`, 0-D scalar buffer support in `model_state_dict_sha256` / `tensor_sha256`)
  - `scripts/train_stage3f_recovery.py` (strict Stage 6.4 checkpoint reload with backward-compatible Stage 6.2 loading)
  - `scripts/run_stage6_4_directional_dino.py`
  - `tests/test_stage6_2.py`
- Results & actual decoded images:
  - `docs/STAGE6_4.md`
  - `docs/assets/stage6_4/stage6_4_report.json`
  - `docs/assets/stage6_4/curve.json`
  - `docs/assets/stage6_4/complete.json`
  - `docs/assets/stage6_4/per_image_512_first_trial.csv`
  - `docs/assets/stage6_4/per_image_512_averaged.csv`
  - `docs/assets/stage6_4/grids/cohort12_first_trial_preview.jpg`
  - `docs/assets/stage6_4/grids/cohort12_averaged_preview.jpg`
