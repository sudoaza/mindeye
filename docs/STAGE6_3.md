# Stage 6.3 — Native DINO Amplitude Recovery (Zero Retraining)

**Base commit:** `f6f5228` (Stage 6.2 canonical native-RAE) · **Branch:** `dev/ubm-minimal`  
**Pipeline (unchanged):** `EEG (sub-01, 63 ch, 0.0–0.5s, 200 Hz) → Frozen Stage 6.1 Run A0 LP-LoRA UBM → Frozen Stage 6.2 R1 Readout (native [1024, 16, 16] DINOv2-Large) → Frozen RecoveryRAE("large").decode_raw() → 256×256 RGB`  
**Constraints honored:** Zero retraining, zero new networks, zero CLIP conditioning, zero SDXL.

---

## Executive Verdict

> **VERDICT: `AMPLITUDE RECOVERY FAILED — DO NOT START TRAINING AUTOMATICALLY`**
>
> Stage 6.3 cleanly separates the three candidate failure modes behind Stage 6.2's gray collapse:
>
> 1. **Attenuated true directions ARE fully recoverable, with a sharp decoder threshold between `a = 0.25` and `a = 0.50`.** At `a = 0.025` (matching Stage 6.2 EEG spatial RMS), even **100%-exact ground-truth native DINO directions** decode to the exact same rippled brownish-gray texture (`raw ∈ [0.343, 0.574]`, ConvNeXt 2-way = `0.5015` — literal chance). By `a = 0.50`, every image snaps into crisp, full-color recognizable natural photographs (`pixel_r = 0.7342`, `edge_4x4_res = +0.8567`, ConvNeXt 2-way = `0.9675`).
> 2. **Amplifying frozen Stage 6.2 `R1` predictions recovers statistically significant coarse spatial envelopes (averaged) and global color/tone swatches (single-trial), NOT recognizable natural objects.** On the 512-image validation cohort (`76` existing + `436` unseen):
>    - **Averaged (`gain_g=1, gain_s=32`, spatial RMS `2.70% → 86.25%` of target):** **All 5 spatial verification checks PASS** with 2,000-draw paired 95% CIs strictly excluding zero — `pixel_residual_pearson_r` more than doubles (`+0.0167 → +0.0374`, beating raw `R1`, `train_mean`, `shuffled_amp`, `random_amp`, and `wrong_position_amp`), and `edge_4x4_residual_cos` more than doubles (`+0.0960 → +0.1942`, vs `+0.0107` shuffled and `-0.0212` wrong-position). **However, both semantic checks FAIL:** ConvNeXt 2-way (`0.5114`, `Δ vs 0.50 = +0.0114`, 95% CI `[-0.0143, +0.0359]`) stays indistinguishable from chance, ConvNeXt cosine **drops** (`0.3331 → 0.2993`, matching `shuffled_amp = 0.2987`), and overall pixel correlation drops (`0.1802 → 0.0694`).
>    - **First-trial (`gain_g=32, gain_s=4`, global RMS `14.17% → 453.50%`, spatial RMS `3.59% → 14.36%`):** **4 of 7 checks FAIL** — amplifying global delta `32×` produces saturated flat color/fabric swatches, destroying `edge_4x4_residual_cos` (`+0.0712 → -0.2197`) and leaving ConvNeXt 2-way at chance (`0.5111`, 95% CI vs chance `[-0.0137, +0.0373]`).
> 3. **Simple post-hoc scalar amplitude correction cannot recover natural images from an NMSE-trained conditional-mean predictor.** Linearly scaling collapsed conditional-mean DINO deltas by `32×` pushes latents **off the natural-image DINO manifold** into synthetic woven/scaly RAE decoder textures (visually identical in texture class to amplified shuffled and random controls).
>
> **Action taken:** Stopped without starting any training run. Evidence directly supports transitioning the training objective (Stage 6.4) from latent NMSE to decoupled directional + norm + frozen-decoder image-space supervision.

---

## 1. Stage 6.2 Code & Audit Fixes (Completed & Verified)

All five findings from the Stage 6.2 code audit were fixed in `src/mindseye/stage6_2_rae.py` and `scripts/run_stage6_2_native_rae.py`, reused in `scripts/run_stage6_3_amplitude_recovery.py`, and locked down by unit tests in `tests/test_stage6_2.py` (`239 passed, 0 failed` across the full local suite):

| Audit Finding | Resolution | Stage 6.3 Live Proof |
|---|---|---|
| Salted builtin `hash()` used for bootstrap seeds | Replaced with SHA-256-derived 63-bit deterministic integer seeds (`deterministic_seed`); regex contract test enforces zero `\bhash\s*\(` in Stage 6.2 & 6.3 scripts | Verified across all 2,000-draw paired bootstrap CIs |
| Single-trial retrieval used first trial/image while other metrics aggregated all trials | Separated `first_trial` (`n=2,925`) and `all_trial` (`n=3,283` trials / `2,925` gallery) summaries cleanly | `val_holdout` `first_trial` 2-way = `0.7156` (`MRR=0.0134`, `spatial_nmse=1.0007`) vs `all_trial` (`MRR=0.0132`, `spatial_nmse=1.0001`); `val_multirep` averaged (`n=2,977`) 2-way = `0.7859` (`MRR=0.0187`) |
| `reserved_test_image_count = 0` proved nothing alone | Added `verify_official_test_exclusion(...)` checking authoritative `dev.jsonl` (`sha256=a13ca3cb1617c34e...`) trial splits AND BEP044 `nm000232/stimuli/stimuli.tsv` official test IDs | **`200`** authoritative official test images (`stim-test001..stim-test200`), **`0`** overlap with dev splits (`14,415` verified `official_split=train` images) |
| Pooled effective rank risked ambiguity with spatial rank | Relabeled explicitly as `global_effective_rank` and `global_participation_ratio` | `val_holdout` first-trial `global_effective_rank = 7.91` (`PR = 4.58`); `val_multirep` averaged `global_effective_rank = 5.92` (`PR = 3.50`) |
| Frozen decoder outputs clipped before evaluation without raw telemetry | Added `decode_raw_with_stats(...)` recording pre-clipping `raw_min`, `raw_max`, `p01`, `p99`, `frac_below_0`, `frac_above_1`, and `clipping_fraction` | Oracle raw `[-0.610, +1.983]`, `clip = 0.77%`; `r1_raw` raw `[+0.194, +0.657]`, `clip = 0.00%`; `r1_amp` (avg) raw `[-0.278, +1.367]`, `clip = 0.01%` |

**Frozen Artifact Integrity (Verified on RTX 4090 `EUR-IS-1`, FP32, TF32 disabled):**
- Frozen Stage 6.2 `R1` checkpoint SHA-256: `37d11dd1d8ec4a5920887a53b701ed8df6b9e8de40c25bd1c3b5925b3212c10e` (`r1_frozen_verified = True`).
- Frozen Stage 6.1 Run A0 LP-LoRA UBM backbone SHA-256: `8ec827fa2a5f97d3371ffbfc3248e84d0f757b5c6ff6cecd98b142246f0bf640` (geometry verified `C=63, T=1, D=768, order=channel_then_time`).
- Frozen `RecoveryRAE("large")` (`nyu-visionx/RAE-dinov2-wReg-large-ViTXL-n08`, rev `de59cdf32cc515014081afcfc3ec24d82605b7fb`) state SHA-256: `9ab871df115533ea...` identical at init, post-extraction, and end (`rae_frozen_verified = True`).
- Zero image ID and zero JPEG content-hash overlap verified between `dev_calib_64` (`64` images) and `dev_eval_union` (`2,977` images, containing the `512`-image verification cohort).

---

## 2. Decoder Sensitivity: Attenuated-Oracle Curve (`dev_calib_64`)

On `64` deterministically seeded `dev_calib` images, true native latents were decomposed as `g, s = decompose(z_true - y_mean)` and decoded as `z = y_mean + a * g + a * s` for `a ∈ {0, 0.025, 0.1, 0.25, 0.5, 1.0}`:

| `a` | Pixel `r` | Residual Pixel `r` | SSIM | 4×4 Edge Res Cos | ConvNeXt Cos | ConvNeXt 2-Way | Raw Decoder Range `[min, max]` | Clipping Frac |
|---:|---:|---:|---:|---:|---:|---:|:---:|---:|
| `0.000` | `0.2324` | `+0.0018` | `0.3815` | `+0.0365` | `0.3321` | `0.5000` | `[+0.354, +0.560]` | `0.0000` |
| `0.025` | `0.2549` | `+0.1954` | `0.3835` | `+0.2933` | `0.3309` | `0.5015` | `[+0.343, +0.574]` | `0.0000` |
| `0.100` | `0.3247` | `+0.3115` | `0.3867` | `+0.4384` | `0.3699` | `0.5112` | `[+0.302, +0.619]` | `0.0000` |
| `0.250` | `0.5194` | `+0.5135` | `0.3963` | `+0.6421` | `0.3927` | `0.6049` | `[+0.155, +0.928]` | `0.0000` |
| `0.500` | `0.7342` | `+0.7175` | `0.4157` | `+0.8567` | `0.7544` | **`0.9675`** | `[-0.286, +1.528]` | `0.0016` |
| `1.000` | `0.8808` | `+0.8753` | `0.5435` | `+0.9650` | `0.9435` | **`1.0000`** | `[-0.537, +1.664]` | `0.0092` |

**Key takeaway:** Even with **perfect ground-truth latent directions**, the frozen RAE decoder produces visually flat gray images with chance ConvNeXt identification (`0.5015`) at `a = 0.025` (the exact 2.5% spatial RMS of Stage 6.2 EEG predictions), and remains largely collapsed at `a = 0.10` (`0.5112`). Recognizable silhouettes appear around `a = 0.25` (`0.6049`), and full-color semantic recognition snaps in abruptly by `a = 0.50` (`0.9675`).

### Visual Evidence — Attenuated Oracle Sweeps (`a = 0, 0.025, 0.1, 0.25, 0.5, 1.0`)

![Attenuated oracle sweep on the historical 12-image cohort](assets/stage6_3/grids/attenuated_oracle_cohort12_preview.jpg)

![Attenuated oracle sweep on 12 dev_calib images](assets/stage6_3/grids/attenuated_oracle_dev_calib12_preview.jpg)

---

## 3. Zero-Retraining Amplitude Recovery Grid (`dev_calib_64`)

Frozen Stage 6.2 `R1` predictions were decomposed as `g, s = decompose(pred_delta)` and reconstructed as `z = y_mean + gain_g * g + gain_s * s` over the fixed 16-point Cartesian grid `(gain_g, gain_s) ∈ {1, 4, 16, 32}²` on the same `64` `dev_calib` images, separately for `first_trial` (`64` trials) and `averaged` (`143` trials). Gains were selected by maximizing decoded `pixel_residual_pearson_r` subject to strict improvement over identically amplified `shuffled` predictions in both `convnext_cos` and `edge_4x4_residual_cos` (no latent MSE optimization; nonfinite outputs rejected; all 16/16 points were finite).

### 3.1 `first_trial` Grid (`dev_calib_64`, `13/16` eligible → **SELECTED `(gain_g=32, gain_s=4)`**)

| `(g, s)` | `res_r` (shuf) | `conv_cos` (shuf) | `conv_2w` (shuf) | `edge4` (shuf) | Eligible |
|---|---:|---:|---:|---:|:---:|
| `(1, 1)` (baseline) | `+0.0177` (`-0.0236`) | `0.3385` (`0.3398`) | `0.4918` (`0.5002`) | `+0.0427` (`-0.0030`) | no (`conv_cos`) |
| `(1, 4)` | `+0.0233` (`-0.0068`) | `0.3445` (`0.3444`) | `0.5124` (`0.5134`) | `+0.1376` (`+0.0215`) | yes |
| `(1, 16)` | `+0.0180` (`-0.0159`) | `0.3171` (`0.3154`) | `0.5233` (`0.5045`) | `+0.1141` (`+0.0108`) | yes |
| `(1, 32)` | `+0.0239` (`+0.0004`) | `0.2886` (`0.2827`) | `0.5077` (`0.5169`) | `+0.0733` (`-0.0227`) | yes |
| `(4, 16)` | `+0.0132` (`-0.0210`) | `0.3262` (`0.3218`) | `0.5330` (`0.4995`) | `+0.1355` (`+0.0507`) | yes |
| `(16, 32)` | `+0.0305` (`-0.0007`) | `0.3215` (`0.3144`) | `0.5325` (`0.5231`) | `+0.0881` (`+0.0641`) | yes |
| **`(32, 4)` ★** | **`+0.0331`** (`+0.0031`) | `0.3466` (`0.3419`) | `0.5179` (`0.5010`) | `-0.2076` (`-0.2167`) | **SELECTED** |
| `(32, 16)` | `+0.0362` (`-0.0089`) | `0.3553` (`0.3543`) | `0.5057` (`0.4983`) | `-0.0832` (`-0.0433`) | no (`edge4`) |
| `(32, 32)` | `+0.0469` (`-0.0262`) | `0.3428` (`0.3446`) | `0.5064` (`0.5122`) | `+0.0074` (`+0.0000`) | no (`conv_cos`) |

### 3.2 `averaged` Grid (`dev_calib_64`, `6/16` eligible → **SELECTED `(gain_g=1, gain_s=32)`**)

| `(g, s)` | `res_r` (shuf) | `conv_cos` (shuf) | `conv_2w` (shuf) | `edge4` (shuf) | Eligible |
|---|---:|---:|---:|---:|:---:|
| `(1, 1)` (baseline) | `+0.0321` (`-0.0314`) | `0.3376` (`0.3397`) | `0.4955` (`0.4945`) | `+0.0498` (`-0.0714`) | no (`conv_cos`) |
| `(1, 4)` | `+0.0412` (`-0.0180`) | `0.3422` (`0.3447`) | `0.5047` (`0.5030`) | `+0.1335` (`-0.0279`) | no (`conv_cos`) |
| `(1, 16)` | `+0.0513` (`-0.0358`) | `0.3161` (`0.3160`) | `0.4824` (`0.4983`) | `+0.1514` (`+0.0048`) | yes |
| **`(1, 32)` ★** | **`+0.0610`** (`-0.0187`) | `0.2921` (`0.2900`) | `0.5126` (`0.4816`) | `+0.0869` (`-0.0162`) | **SELECTED** |
| `(4, 16)` | `+0.0279` (`-0.0435`) | `0.3324` (`0.3225`) | `0.5112` (`0.4911`) | `+0.1370` (`+0.0074`) | yes |
| `(4, 32)` | `+0.0561` (`-0.0199`) | `0.2951` (`0.2896`) | `0.5263` (`0.4762`) | `+0.1093` (`-0.0054`) | yes |
| `(16, 32)` | `+0.0430` (`-0.0235`) | `0.3126` (`0.3089`) | `0.5129` (`0.4933`) | `+0.0798` (`-0.0237`) | yes |
| `(32, 1)` | `+0.0241` (`-0.0223`) | `0.3472` (`0.3453`) | `0.5241` (`0.5136`) | `-0.2212` (`-0.2285`) | yes |

*(Full 16-row calibration tables for both regimes are stored verbatim in `docs/assets/stage6_3/stage6_3_report.json`.)*

---

## 4. Frozen-Gain 512-Image Verification (`76` Existing + `436` New Validation Images)

The frozen selected gains were evaluated across all `512` shared validation images (`12` historical + `64` Stage 6.2 + `436` new deterministically sampled IDs), applying **identical** gains to `r1`, `shuffled` (image-ID derangement), `random` (train-matched Gaussian UBM tokens), and `wrong_position` (spatial grid derangement).

### 4.1 Averaged Trials — Frozen Gains `(gain_g = 1, gain_s = 32)`

- **Latent RMS vs Target:** `r1_raw` global `10.68%` / spatial `2.70%` → `r1_amp` global `10.68%` / spatial **`86.25%`** (exact match on `shuffled_amp` and `wrong_position_amp`; `random_amp` spatial `65.82%`).
- **Pre-clipping Decoder Range:** `oracle` `[-0.610, +1.983]` (`clip=0.77%`), `r1_raw` `[+0.254, +0.639]` (`clip=0.00%`), `r1_amp` `[-0.278, +1.367]` (`clip=0.01%`).

| Mode (`n = 512`, Averaged) | Pixel `r` | Residual Pixel `r` | SSIM | 4×4 Edge Res Cos | 4×4 Luma Res Cos | ConvNeXt Cos | ConvNeXt 2-Way |
|---|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | `0.8756` | `+0.8720` | `0.5571` | `+0.9677` | `+0.9895` | `0.9296` | `1.0000` |
| `train_mean` | `0.1821` | `0.0000` | `0.3928` | `0.0000` | `0.0000` | `0.3277` | `0.5000` |
| `r1_raw` `(1, 1)` | `0.1802` | `+0.0167` | `0.3956` | `+0.0960` | `+0.0386` | `0.3331` | `0.5015` |
| **`r1_amp` `(1, 32)`** | `0.0694` | **`+0.0374`** | `0.3363` | **`+0.1942`** | **`+0.0626`** | `0.2993` | `0.5114` |
| `shuffled_raw` `(1, 1)` | `0.1775` | `-0.0102` | `0.3877` | `+0.0003` | `+0.0072` | `0.3334` | `0.4996` |
| `shuffled_amp` `(1, 32)` | `0.0387` | `+0.0075` | `0.3132` | `+0.0107` | `+0.0123` | `0.2987` | `0.4979` |
| `random_raw` `(1, 1)` | `0.1807` | `-0.0027` | `0.3910` | `+0.0688` | `+0.0110` | `0.3316` | `0.4995` |
| `random_amp` `(1, 32)` | `0.0554` | `+0.0105` | `0.3210` | `+0.0757` | `+0.0257` | `0.2957` | `0.5001` |
| `wrong_position_raw` `(1, 1)` | `0.1779` | `+0.0081` | `0.3948` | `-0.0629` | `-0.0215` | `0.3304` | `0.4969` |
| `wrong_position_amp` `(1, 32)` | `0.0426` | `-0.0037` | `0.2606` | `-0.0212` | `+0.0101` | `0.2886` | `0.5234` |

**Paired 95% Bootstrap CIs (`n = 512`, `2,000` draws) & Gate — Averaged:**

| Verification Check | Metric | `Δ` | 95% CI | Result |
|---|---|---:|:---:|:---:|
| `r1_amp` vs `r1_raw` | `pixel_residual_pearson_r` | `+0.0207` | `[+0.0052, +0.0355]` | **PASS** |
| `r1_amp` vs `train_mean` | `pixel_residual_pearson_r` | `+0.0374` | `[+0.0203, +0.0559]` | **PASS** |
| `r1_amp` vs `shuffled_amp` | `pixel_residual_pearson_r` | `+0.0299` | `[+0.0079, +0.0520]` | **PASS** |
| `r1_amp` vs `random_amp` | `pixel_residual_pearson_r` | `+0.0269` | `[+0.0058, +0.0482]` | **PASS** |
| `r1_amp` vs `wrong_position_amp` | `pixel_residual_pearson_r` | `+0.0411` | `[+0.0225, +0.0597]` | **PASS** |
| `r1_amp` vs `r1_raw` (secondary) | `edge_4x4_residual_cos` | `+0.0982` | `[+0.0674, +0.1277]` | `+0.096 → +0.194` |
| `r1_amp` vs `shuffled_amp` (secondary) | `edge_4x4_residual_cos` | `+0.1835` | `[+0.1404, +0.2260]` | strong spatial signal |
| **`r1_amp` vs chance (`0.50`)** | `convnext_2way` | `+0.0114` | `[-0.0143, +0.0359]` | **FAIL** |
| **`r1_amp` vs `shuffled_amp`** | `convnext_cos` | `+0.0006` | `[-0.0114, +0.0121]` | **FAIL** |
| `r1_amp` vs `r1_raw` (diagnostic) | `convnext_cos` | `-0.0338` | `[-0.0434, -0.0241]` | **degrades** |

**Subcohort Generalization (`76` existing vs `436` new, Averaged):**
- Existing `76`: `res_r` `+0.0308 → +0.0476`, `edge4` `+0.1104 → +0.2132`, `conv_cos` `0.3201 → 0.3016`, `conv_2way` `0.4597 → 0.4923`.
- New `436`: `res_r` `+0.0142 → +0.0356`, `edge4` `+0.0935 → +0.1908`, `conv_cos` `0.3354 → 0.2989`, `conv_2way` `0.5088 → 0.5147`.
- Both cohorts show the **exact same qualitative and quantitative pattern**: genuine spatial gain coupled with degraded ConvNeXt cosine and chance 2-way identification.

### 4.2 First-Trial — Frozen Gains `(gain_g = 32, gain_s = 4)`

- **Latent RMS vs Target:** `r1_raw` global `14.17%` / spatial `3.59%` → `r1_amp` global **`453.50%`** (severely overshot) / spatial `14.36%`.
- **Pre-clipping Decoder Range:** `r1_raw` `[+0.194, +0.657]` (`clip=0.00%`), `r1_amp` `[-0.251, +1.312]` (`clip=0.06%`).

| Mode (`n = 512`, First-Trial) | Pixel `r` | Residual Pixel `r` | SSIM | 4×4 Edge Res Cos | 4×4 Luma Res Cos | ConvNeXt Cos | ConvNeXt 2-Way |
|---|---:|---:|---:|---:|---:|---:|---:|
| `r1_raw` `(1, 1)` | `0.1784` | `+0.0116` | `0.3935` | `+0.0712` | `+0.0456` | `0.3339` | `0.5020` |
| **`r1_amp` `(32, 4)`** | `0.1076` | `+0.0279` | `0.3423` | **`-0.2197`** | `+0.0509` | `0.3465` | `0.5111` |
| `shuffled_amp` `(32, 4)` | `0.0920` | `+0.0083` | `0.3115` | `-0.2219` | `+0.0441` | `0.3428` | `0.5009` |
| `random_amp` `(32, 4)` | `0.1083` | `+0.0170` | `0.3469` | `-0.2280` | `+0.0444` | `0.3419` | `0.4977` |
| `wrong_position_amp` `(32, 4)` | `0.1044` | `+0.0255` | `0.3408` | `-0.2383` | `+0.0465` | `0.3392` | `0.5070` |

- **Gate (`first_trial`): FAILED (`4/7` failed):**
  - `beats_r1_raw_decoded_residual_corr`: **FAIL** (`Δ = +0.0163`, 95% CI `[-0.0010, +0.0338]`).
  - `beats_random_amp_decoded_residual_corr`: **FAIL** (`Δ = +0.0109`, 95% CI `[-0.0106, +0.0331]`).
  - `convnext_2way_above_chance`: **FAIL** (`Δ = +0.0111`, 95% CI `[-0.0137, +0.0373]`).
  - `convnext_cos_beats_shuffled_amp`: **FAIL** (`Δ = +0.0037`, 95% CI `[-0.0008, +0.0083]`).
  - `beats_train_mean` (`[+0.0088, +0.0484]`), `beats_shuffled_amp` (`[+0.0002, +0.0386]`), and `beats_wrong_pos_amp` (`[+0.0005, +0.0044]`) passed, while `edge_4x4_residual_cos` collapsed by **`-0.2909`** (`[-0.3381, -0.2436]`).

### 4.3 Visual Evidence — Historical 12-Image Verification Grids

Columns left-to-right: `Original` | `Oracle (1.0)` | `AttenOracle (0.025)` | `R1 (1×)` | `R1-Amp` | `Shuf-Amp` | `Rand-Amp`.

![Historical 12-image averaged verification grid](assets/stage6_3/grids/cohort12_averaged_preview.jpg)

![Historical 12-image first-trial verification grid](assets/stage6_3/grids/cohort12_first_trial_preview.jpg)

---

## 5. Visual Diagnosis & Implications for Stage 6.4 (No Training Started)

Direct inspection of all four grids answers the two diagnostic stop criteria unambiguously:

1. **Are attenuated true directions recoverable?**  
   **Yes.** In `attenuated_oracle_cohort12_preview.jpg` and `attenuated_oracle_dev_calib12_preview.jpg`, `a = 0`, `a = 0.025`, and `a = 0.10` all produce the exact same flat rippled gray texture (`conv_2way = 0.500–0.511`), confirming that low amplitude alone is sufficient to induce Stage 6.2's gray collapse. Above `a = 0.25`, true directions rapidly cross the RAE decoder's nonlinear threshold and yield sharp, semantically faithful natural images by `a = 0.50` (`conv_2way = 0.9675`).
2. **Do amplified EEG directions produce noise or recognizable structure?**  
   **Coarse non-natural structure, not recognizable objects:**
   - **Averaged `R1-Amp (1, 32)`** (`cohort12_averaged_preview.jpg`): Clearly escapes gray collapse and reveals **genuine coarse figure-ground spatial envelopes** matching the stimulus layout (horizontal central rectangle for the aquarium, central rounded mass for the tombstone, horizontal bar for the cot, paired left/right vertical masses with central bright gap for the two phones, central square mass for the brownies — quantitatively backed by `edge_4x4_residual_cos = +0.1942` vs `+0.0107` shuffled and `-0.0212` wrong-position). However, the interior rendering is a **synthetic off-manifold woven/scaly texture** indistinguishable in local texture quality from `Shuf-Amp` and `Rand-Amp`.
   - **First-trial `R1-Amp (32, 4)`** (`cohort12_first_trial_preview.jpg`): Produces **uniform saturated color/fabric swatches** that occasionally echo coarse dominant scene color (rust-red for cranberries, olive-green for grass/helmets, green for aquarium, warm brown for cow) while completely obliterating spatial structure (`edge4 = -0.2197`) and achieving chance ConvNeXt 2-way (`0.5111`).

**Why simple magnitude correction fails — and what Stage 6.4 must fix:**  
Under Stage 6.2's latent NMSE objective, the predictor outputs a low-rank conditional expectation (`global_effective_rank ≈ 5.9–7.9`) whose spatial components average across incompatible natural-image patches. Multiplying that off-manifold conditional mean by `32×` restores L2 norm (`86%` of target spatial RMS) and amplifies real low-frequency figure-ground energy, **but moves along an off-manifold direction where the frozen RAE decoder emits high-frequency woven artifacts instead of natural object parts**.

This directly motivates the planned Stage 6.4 objective — keeping the exact same `EEG → UBM → native DINO → frozen RAE → image` architecture while replacing latent NMSE with decoupled directional + norm + frozen-decoder image-space supervision:

$$\mathcal{L} = \lambda_g \mathcal{L}_{\mathrm{global\ cosine}} + \lambda_s \mathcal{L}_{\mathrm{spatial\ cosine}} + \lambda_n \mathcal{L}_{\mathrm{norm}} + \lambda_i \mathcal{L}_{\mathrm{image}}$$

where gradients from $\mathcal{L}_{\mathrm{image}}$ (pixel + perceptual/ConvNeXt or multi-scale spatial losses) propagate through the **frozen** native RAE decoder without updating its weights, forcing predicted DINO grids onto the decoder's natural-image manifold at full amplitude (`a ≥ 0.5`). **No Stage 6.4 training has been started.**

---

## Artifacts

- Code & tests: `src/mindseye/stage6_2_rae.py`, `scripts/run_stage6_2_native_rae.py`, `scripts/run_stage6_3_amplitude_recovery.py`, `tests/test_stage6_2.py`
- Metrics JSON: `docs/assets/stage6_3/stage6_3_report.json`
- Per-image 512-cohort CSVs: `docs/assets/stage6_3/per_image_512_averaged.csv`, `docs/assets/stage6_3/per_image_512_first_trial.csv`
- Visual grids:
  - `docs/assets/stage6_3/grids/attenuated_oracle_cohort12_preview.jpg`
  - `docs/assets/stage6_3/grids/attenuated_oracle_dev_calib12_preview.jpg`
  - `docs/assets/stage6_3/grids/cohort12_averaged_preview.jpg`
  - `docs/assets/stage6_3/grids/cohort12_first_trial_preview.jpg`
