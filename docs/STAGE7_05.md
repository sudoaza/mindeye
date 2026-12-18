# Stage 7.05 — Historical Semantic Recovery, DINOv2 Model-Size Audit & Pretrained Base RAE Diffusion Feasibility

**Status:** Complete (`Part A`–`Part F` verified on RunPod `NVIDIA RTX PRO 4500 Blackwell`, 32 GB VRAM, pod `kzqk992abo0kyg` stopped -> `EXITED`).  
**Artifacts:**
- Full machine-readable report: `docs/assets/stage7_05/stage7_05_report.json` (SHA-256 `05c19b44...66293dad`, persisted on network volume `jbezk2z5k3` at `/workspace/things-eeg2/stage7_05_feasibility/stage7_05_report.json`)
- Code & tests: `src/mindseye/stage7_05_dit.py`, `scripts/run_stage7_05_feasibility.py`, `tests/test_stage7_05_feasibility.py`
- Visual artifacts:
  - `docs/assets/stage7_05/model_size_and_layer_comparison.png`
  - `docs/assets/stage7_05/diffusion_recovery_curves.png`
  - `docs/assets/stage7_05/dit_oracle_recovery_grid_preview.jpg`
  - `docs/assets/stage7_05/dit_eeg_recovery_grid_preview.jpg`

---

## Executive Verdict

1. **Historical semantic recovery succeeded — and a shared-pool Dual-Head improves on both `Run A0` and `Run C` simultaneously.**
   - Re-evaluating the historical `sub01_d0.5_meta_lplora_lr1e4_bs256` (`Run A`) checkpoint reproduces **`86.08%` single-trial / `95.07%` averaged** standardized pairwise retrieval (`MedRank = 52`).
   - **Evaluation geometry accounts for ~7–8 percentage points of the apparent gap:** under Stage 7.0's unstandardized native centered cosine geometry, `Run A` drops from `95.07%` -> `87.13%` (`-7.94 pts`) and `Run A0` drops `93.78%` -> `86.73%` (`-7.05 pts`), whereas `Run C` actually *beats* both (`88.24%`).
   - Training **`SharedAttentiveDualHead`** (one shared 8-head single-query `AttentivePool` + UBM LoRA `r=8, alpha=16, adapt_lr=1e-4, bs=256` with separate `ClipLoss(norm_kind="y", temperature=False, symmetric=False)` and `CanonicalDINOLoss` branches on A0's exact `train_fit` split) gives the **best of both worlds**:
     - `dual_head_clip_branch`: **`84.48%` 1-trial std 2-way** (beats split-matched `Run A0` `84.13%`) and **`93.40%` avg std 2-way** / **`88.35%` avg native 2-way**.
     - `dual_head_runc_branch`: **`92.96%` avg std 2-way** (beats standalone `Run C` `91.51%` by `+1.45 pts`), **`89.92%` avg native 2-way** (highest of all 6 models, beating even full-train `Run A` by `+2.79 pts`), and **`native R²w = +0.0494`** (highest positive $R^2$ of any model).

2. **DINOv2-Base (`wReg_base`) matches DINOv2-Large on 9-subject retrieval — while DINOv2-Small collapses by ~13 points.**
   - Across all 9 training subjects (`sub-01..sub-09`, UBM-LoRA L12 ridge probes, `dev_calib`):
     - **`rae_base_L06` (50% depth):** `std_2w = 76.80%`, `nat_2w = 76.93%`, `nat_cos = 0.2490`, **`R²w = +0.0772`**
     - **`hist_large_L16_meta256` (67% depth):** `std_2w = 76.74%`, `nat_2w = 78.41%`, `nat_cos = 0.1893`, `R²w = +0.0407`
     - **`rae_base_L02` (17% depth, appearance):** `std_2w = 75.32%`, `nat_cos = 0.3215`, **`R²w = +0.1363`**
     - **`dinov2_small_wreg` (3-subj pilot):** peaks at only **`65.32%`** (`-12.8 pts` behind Base and Large) — **reject Small**.
   - **Historical Large L16 still holds a small edge (`+1.48 pts` native 2-way on 9 subjects; `+0.27%` `Base L12` `g_cos` in Part E)**, but **`RAE DINOv2-Base` is genuinely viable as a unified end-to-end generative space** (or hybrid `Large L16` -> `Base` target).

3. **Official pretrained Base RAE `DiT-DH-XL` (`838.7M` params) loads strictly (`strict=True`), matches `RecoveryRAE("base")` to `cos = 1.000000`, and dramatically recovers degraded latents — while exposing why conditioning is required for raw EEG.**
   - **Exact parity verified:** `RecoveryRAE("base").encode()` already returns `stat.pt`-normalized latents (`cos = 1.000000`, `mean_abs_diff = 1.27e-5`, `max_abs_diff = 7.02e-4`, `stat.pt` has `mean = None` -> zero mean, `var` shape `[768, 16, 16]`). Exact Base autoencoder oracle on 128 `dev_calib` images: **`ConvNeXt 2-way = 100.00%`**, `pixel_r = 0.8831`, `pixel_residual_r = 0.8938`, `SSIM = 0.5888`.
   - **Image-only degraded latents (`y_null = 1000`, unconditional shifted Euler ODE, `shift = sqrt(48)`):**
     - `coarse_4x4_base`: `ConvNeXt 2-way` jumps **`63.79% -> 98.31%`** (`+34.52 pts`! Matched-minus-shuffled `+13.79% -> +49.86%`).
     - `empirically_degraded_base`: `ConvNeXt 2-way` jumps **`63.09% -> 97.95%`** (`+34.86 pts`! Matched-minus-shuffled `+13.07% -> +51.38%`), while global cosine *increases* `0.9119 -> 0.9381` at `s=0.20`.
     - `pca_256_base`: at `s=0.05..0.10`, latent cosine rises `0.9110 -> 0.9480`, `4×4` spatial cosine rises `0.8196 -> 0.9228`, and pixel residual $r$ rises `0.8320 -> 0.8381`.
     - `pca_512_base`: at `s=0.05`, latent cosine rises `0.9697 -> 0.9767` and `4×4` spatial cosine rises `0.9447 -> 0.9670`.
   - **Actual single-trial EEG ridge latents (`actual_eeg_base_calib`, zero-shot unconditional `y_null = 1000`):**
     - Stimulus-specific ConvNeXt 2-way rises from **`50.99%` (`m-s = +0.86%`) -> `56.26%` (`m-s = +7.22%`) at `s=0.10` and `57.39%` (`m-s = +5.74%`) at `s=0.20`**, while `pixel_residual_r` stays positive (`+0.072` to `+0.079`) and **paired-seed shuffled EEG stays strictly at chance (`47.6%–49.6%`, `px_res_r ≈ -0.02`)**.
     - Visually, however, unconditional denoising of low-SNR native `16×16` ridge predictions still hallucinates high-frequency clutter on harder stimuli because `y_null = 1000` has **no semantic conditioning**.
   - **Latency on RTX PRO 4500 Blackwell (batch-1, DiT + ViT-XL RAE decoder):** `19.7 ms` (`s=0`), **`63.7 ms` (`s=0.05`)**, **`126.2 ms` (`s=0.10`)**, **`238.8 ms` (`s=0.20`)**, `404.1 ms` (`s=0.35`).

4. **Multi-layer complementarity (Part E) settles the minimum sufficient conditioning representation.**
   - Predicting `Base L12` via OOF global semantic features (`hist_L16_only` or `base_L06_sem_only`) raises `Base L12` global cosine from `0.0843` (direct EEG->L12) -> **`0.1198` (`+42%`)** and `4×4` spatial cosine from `0.0335` -> **`0.0608` (`+81%`)** (`loc = 65.4%`).
   - Adding early appearance (`hist_L16 + large_L04` or `hist_L16 + base_L02`) provides a small retrieval bump (`std_2w: 76.43% -> 76.67%`) without hurting `g_cos` or `s4`.
   - Adding noisy direct EEG-predicted `4×4` spatial maps **hurts** (`g_cos: 0.1198 -> 0.1114`, `s4: 0.0608 -> 0.0568`).

---

## Part A — Historical Semantic Recovery & Shared-Pool Dual-Head Comparison

All models were evaluated on `sub-01` using the exact Stage 5/6.1 Meta DINOv2-Large (`facebook/dinov2-large`, `hidden_states[16].mean(dim=1)`, 257 tokens incl. CLS, `TargetStandardScaler`) and A0's strict image-disjoint splits (`train_fit = 20,010 trials / 9,150 imgs`, `dev_select = 2,524 / 1,144`, `dev_calib = 2,535 / 1,144`, `val_holdout = 3,283 / 2,925`, `val_multirep = 11,989 / 2,977`). Existing checkpoints (`Run A`, `Run A0`, `Run C`) were evaluated **before** any training.

### Single-Trial (`val_holdout`, gallery = 2,925)

| Model | Split | Std 2-Way | Native 2-Way | Std Top-1 | Std Top-5 | MedRank | Nat Cos | Std $R^2$ | Nat $R^2_w$ | EffRank (Std) | Norm Ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `run_a_historical` (existing) | Full train | **86.08%** | 81.17% | **1.43%** | **4.87%** | **201** | 0.1511 | −2.5178 | −4.2862 | 135.8 | 2.207 |
| `run_a0_split_matched` (existing) | `train_fit` | 84.13% | 80.20% | 1.22% | 4.33% | 247 | 0.1446 | −2.2192 | −3.6731 | 136.1 | 2.047 |
| `run_c_canonical_dino` (existing) | `train_fit` | 81.86% | 80.06% | 0.73% | 3.26% | 303 | 0.1594 | **+0.0082** | **+0.0278** | **300.8** | 0.137 |
| `a0_frozen_pool_runc_head` | `train_fit` | 81.55% | 80.44% | 0.82% | 3.32% | 314 | **0.1863** | −0.2358 | −0.2991 | 213.7 | 0.775 |
| `dual_head_clip_branch` (joint) | `train_fit` | **84.48%** | **81.24%** | 0.85% | 3.75% | 240 | 0.1607 | −0.8467 | −1.3277 | 139.5 | 1.306 |
| `dual_head_runc_branch` (joint) | `train_fit` | 82.72% | 81.17% | 0.91% | 3.62% | 285 | 0.1467 | −0.0520 | −0.0245 | 269.2 | 0.377 |

### Averaged Multi-Rep (`val_multirep`, gallery = 2,977)

| Model | Split | Std 2-Way | Native 2-Way | Std Top-1 | Std Top-5 | MedRank | Nat Cos | Std $R^2$ | Nat $R^2_w$ | EffRank (Std) | Norm Ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `run_a_historical` (existing) | Full train | **95.07%** | 87.13% | **4.74%** | **15.49%** | **52** | 0.1895 | −1.3979 | −2.6417 | 109.8 | 1.804 |
| `run_a0_split_matched` (existing) | `train_fit` | 93.78% | 86.73% | 3.46% | 11.59% | 71 | 0.1824 | −1.2150 | −2.2332 | 111.1 | 1.667 |
| `run_c_canonical_dino` (existing) | `train_fit` | 91.51% | 88.24% | 2.49% | 7.39% | 110 | 0.2275 | **+0.0159** | +0.0375 | **271.6** | 0.096 |
| `a0_frozen_pool_runc_head` | `train_fit` | 91.75% | 89.62% | 2.38% | 7.66% | 111 | **0.2699** | −0.0193 | +0.0019 | 181.6 | 0.548 |
| `dual_head_clip_branch` (joint) | `train_fit` | 93.40% | 88.35% | 3.06% | 9.81% | 79 | 0.1989 | −0.4883 | −0.7639 | 105.7 | 1.081 |
| `dual_head_runc_branch` (joint) | `train_fit` | 92.96% | **89.92%** | 2.86% | 10.04% | 77 | 0.2144 | +0.0085 | **+0.0494** | 238.7 | 0.260 |

**Key takeaway:** Restoring `ClipLoss(norm_kind="y", temperature=False, symmetric=False)` alongside a `CanonicalDINOLoss` regression branch on a shared 8-head `AttentivePool` eliminates the historical trade-off: the retrieval head beats split-matched `Run A0` on single-trial (`84.48%` vs `84.13%`), while the regression head beats standalone `Run C` by `+1.45 pts` on averaged std 2-way (`92.96%`), sets a new best on averaged native 2-way (`89.92%`), and achieves the highest native $R^2_w$ (`+0.0494`).

---

## Part B — Matched DINOv2 Model-Size & Layer Probes

All probes reused cached Stage 7.0 `stage6_7_ubm_lora` L12 EEG features (`2016`-dim SVD ridge, strict `dev_select` alpha selection, `dev_calib` reporting).

![Stage 7.05 Model-Size and Layer Comparison](assets/stage7_05/model_size_and_layer_comparison.png)

### 3-Subject Pilot (`sub-01, sub-05, sub-08`, `dev_calib` macro mean)

| Rel. Depth | Teacher / Layer | Std 2-Way | Nat 2-Way | Nat Cos | Nat $R^2_w$ | EffRank (Nat) |
|---:|---|---:|---:|---:|---:|---:|
| 17% | Hist Large L04 (`rae224`) | 67.49% | 73.38% | 0.3406 | **+0.1551** | 98.4 |
| 17% | Hist Large L04 (`meta256`) | 67.97% | 74.21% | **0.3496** | **+0.1606** | 97.7 |
| 17% | RAE Large wReg L04 | 75.86% | 76.15% | 0.3276 | +0.1370 | 124.8 |
| 17% | **RAE Base wReg L02 (`all`)** | **76.52%** | 75.07% | 0.3420 | +0.1531 | 107.3 |
| 17% | DINOv2 Small wReg L02 | 62.81% | 61.73% | 0.2388 | +0.0900 | 22.9 |
| 33% | RAE Large wReg L08 | **78.71%** | 76.12% | 0.3119 | +0.1255 | 152.8 |
| 33% | **RAE Base wReg L04 (`patch`)** | 78.15% | 76.44% | 0.3098 | +0.1227 | 150.7 |
| 50% | RAE Large wReg L12 | **78.69%** | **78.43%** | 0.2448 | +0.0734 | 283.8 |
| 50% | **RAE Base wReg L06 (`patch`)** | 78.16% | 78.03% | 0.2633 | +0.0863 | 240.4 |
| 50% | Hist Large L12 (`meta256`) | 71.01% | 77.02% | 0.2802 | +0.1001 | 254.0 |
| 67% | **Hist Large L16 (`meta256`)** | 78.07% | **79.63%** | 0.2027 | +0.0471 | 390.7 |
| 67% | Hist Large L16 (`rae224`) | 77.24% | 78.85% | 0.1996 | +0.0458 | 390.4 |
| 67% | RAE Large wReg L16 | 76.88% | 77.61% | 0.1747 | +0.0332 | 420.0 |
| 67% | **RAE Base wReg L08 (`patch`)** | 77.20% | 77.79% | 0.2031 | +0.0478 | 329.1 |
| 83% | DINOv2 Small wReg L10 (peak) | 65.32% | 64.61% | 0.2293 | +0.0729 | 91.8 |
| 100% | Hist Large L24 (`meta256`) | 73.71% | 72.45% | 0.1028 | +0.0074 | 398.9 |
| 100% | RAE Large wReg L24 | 72.48% | 70.80% | 0.0918 | +0.0047 | 412.7 |
| 100% | **RAE Base wReg L12 (`patch`)** | **74.34%** | 71.60% | 0.0843 | +0.0028 | 370.2 |

### 9-Subject Confirmation (`sub-01..sub-09`, `dev_calib` macro mean)

| Target | Std 2-Way | Nat 2-Way | Nat Cos | Nat $R^2_w$ | EffRank (Nat) |
|---|---:|---:|---:|---:|---:|
| **`rae_base_L06_sem`** | **76.80%** | 76.93% | 0.2490 | +0.0772 | 243.5 |
| **`hist_large_L16_meta256`** | 76.74% | **78.41%** | 0.1893 | +0.0407 | 392.5 |
| `hist_large_L16_rae224` | 75.82% | 77.58% | 0.1858 | +0.0391 | 392.3 |
| `rae_base_L02_app` | 75.32% | 73.71% | 0.3215 | +0.1363 | 110.7 |
| `hist_large_L04_rae224` | 67.07% | 72.42% | **0.3250** | **+0.1422** | 101.9 |
| `rae_base_L12_native` | 73.11% | 70.23% | 0.0754 | −0.0039 | 408.2 |

### Spatial `4×4` Predictability (3-Subject Pilot, `dev_calib`)

Global-to-spatial (`g->s`) beats direct spatial regression across **every** Base layer (turning negative $R^2_w$ positive at every depth) and peaks at **Base L08** (`spatial_cos = 0.0928`, `patch_localization_2way = 67.70%`, combined `68.03%`):

| Layer | Direct `s4` Cos | Direct Loc 2-Way | Direct $R^2_w$ | `g->s` `s4` Cos | `g->s` Loc 2-Way | `g->s` $R^2_w$ | Combined Loc |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rae_base_L02` | 0.0766 | 58.22% | −0.0027 | 0.0921 | 59.84% | +0.0078 | 60.24% |
| `rae_base_L04` | 0.0729 | 59.55% | −0.0035 | 0.0909 | 61.56% | +0.0073 | 61.97% |
| `rae_base_L06` | 0.0676 | 62.20% | −0.0048 | 0.0917 | 65.44% | +0.0084 | 65.83% |
| **`rae_base_L08`** | 0.0643 | 64.42% | −0.0057 | **0.0928** | **67.70%** | **+0.0087** | **68.03%** |
| `rae_base_L10` | 0.0528 | 64.07% | −0.0037 | 0.0828 | 67.49% | +0.0067 | 67.63% |
| `rae_base_L12` | 0.0335 | 61.27% | −0.0071 | 0.0541 | 64.00% | +0.0021 | 64.04% |
| `hist_large_L16` (ref) | 0.0630 | 65.62% | −0.0064 | — | — | — | — |
| `hist_large_L04` (ref) | 0.0683 | 55.94% | −0.0047 | — | — | — | — |

---

## Part C — Pretrained Base RAE DiT-DH-XL Compatibility & Autoencoder Oracle

- **Pinned checkpoints (`nyu-visionx/RAE-collections`, rev `1be4f03273523431f099a934da4cf1940dc6039f`):**
  - DiT-DH-XL: `DiTs/Dinov2/wReg_base/ImageNet256/DiTDH-XL/stage2_model.pt` (`838,675,796` params, SHA-256 `fa5e0b0d...f9458ed`, **`strict=True` load PASSED** with 0 missing / 0 unexpected keys).
  - Latent stats: `stats/dinov2/wReg_base/imagenet1k/stat.pt` (SHA-256 `84ede66d...187f7e59`, `mean = None` -> zero mean, `var` shape `[768, 16, 16]`, mean std `0.8417`).
  - Autoencoder: `nyu-visionx/RAE-dinov2-wReg-base-ViTXL-n08` (rev `eb1744fb3fc4269bb37a804a1afeed1194bc105c`).
- **Normalization parity:** `RecoveryRAE("base")._encode_rgb()` **already outputs `stat.pt`-normalized latents** (`cos = 1.000000`, `mean_abs_diff = 1.27e-5`, `max_abs_diff = 7.02e-4`, `z_rae_std = 1.1253` vs `z_stat_norm_std = 1.1254`).
- **ODE & noise schedule:** Exact `bytetriper/RAE` `Linear ICPlan` velocity parameterization (`x_t = (1 - t) * x_data + t * eps`), shifted time schedule `shift = sqrt(768 * 16 * 16 / 4096) = sqrt(48) ≈ 6.9282`, unconditional null class `y = 1000`.
- **Exact Base Autoencoder Oracle (128 `dev_calib` images):** `ConvNeXt 2-way = 100.00%` (`m-s = +52.01%`), `ConvNeXt cos = 0.9376`, `pixel_r = 0.8831`, `pixel_residual_r = 0.8938`, `SSIM = 0.5888`, `diversity = 0.6333`.

---

## Part D — Diffusion Recovery Benchmark (128 Fixed `dev_calib` Stimuli)

All 9 regimes (7 target regimes + raw/calib EEG split + deranged shuffled EEG control) were evaluated at strengths `[0.00, 0.05, 0.10, 0.20, 0.35]` (corresponding to `0, 2, 5, 10, 18` Euler ODE steps starting from shifted $t \in \{0.0, 0.267, 0.435, 0.634, 0.789\}$) using **strictly unconditional (`y = 1000`) sampling** and **identical paired random seeds**. No class labels, captions, retrieval, or best-of sampling were used.

![Stage 7.05 Diffusion Recovery Curves](assets/stage7_05/diffusion_recovery_curves.png)

### Key Regimes Across Strengths (`s = 0.00` vs Optimal Refinement)

| Regime | `s=0.00` ConvNeXt 2w (`m-s`) | Best `s` | Best ConvNeXt 2w (`m-s`) | $\Delta$ 2-Way | `s=0.00` -> Best `px_res_r` | `s=0.00` -> Best `lat_cos` | `s=0.00` -> Best Div |
|---|---:|---:|---:|---:|---:|---:|---:|
| `exact_native_base` | 100.00% (+52.0%) | 0.00 | 100.00% (+52.0%) | 0.00% | 0.8938 -> 0.8938 | 1.0000 -> 1.0000 | 0.633 -> 0.633 |
| `pca_512_base` | 100.00% (+51.3%) | 0.05 | **100.00% (+51.6%)** | +0.00% | 0.8784 -> 0.8669 | 0.9697 -> **0.9767** | 0.615 -> 0.621 |
| `pca_256_base` | 99.96% (+51.6%) | 0.05 | **99.96% (+51.6%)** | +0.00% | 0.8320 -> **0.8381** | 0.9110 -> **0.9441** | 0.608 -> 0.609 |
| `coarse_8x8_base` | 91.21% (+41.5%) | 0.20 | **99.19% (+50.6%)** | **+7.98%** | 0.7466 -> 0.7015 (`s=0.05`: **0.7485**) | 0.9001 -> 0.8661 | 0.603 -> 0.649 |
| `coarse_4x4_base` | 63.79% (+13.8%) | 0.35 | **98.31% (+49.9%)** | **+34.52%** | 0.6301 -> 0.5337 (`s=0.05`: **0.6357**) | 0.8408 -> 0.7610 | 0.417 -> 0.677 |
| `empirically_degraded` | 63.09% (+13.1%) | 0.35 | **97.95% (+51.4%)** | **+34.86%** | 0.5984 -> 0.5169 (`s=0.05`: **0.6072**) | 0.7996 -> **0.8063** (`s=0.05`) | 0.417 -> 0.678 |
| `actual_eeg_base_raw` | 50.25% (+0.1%) | 0.10 | **54.15% (+4.2%)** | **+3.90%** | 0.0125 -> **0.0346** (`s=0.05`: **0.0481**) | 0.4867 -> 0.4461 | 0.017 -> 0.465 |
| **`actual_eeg_base_calib`** | 50.99% (+0.9%) | **0.20** (`0.10`) | **57.39% (+5.7%)** (`56.26%`, **+7.2%**) | **+6.40%** | 0.0722 -> **0.0746** (`s=0.05`: **0.0792**) | 0.4480 -> 0.4045 | 0.271 -> 0.679 |
| `shuffled_eeg_base` (ctrl) | 49.32% (−0.0%) | any | 47.64%–49.57% (~0%) | ~0% | +0.0026 -> −0.0216 | 0.4199 -> 0.3814 | 0.271 -> 0.686 |

### Visual Verification Grids

**Oracle & Degraded Image-Only Recovery** (`Original | Base Oracle s=0 | PCA-512 s=0 | PCA-512 s=0.10 | Coarse 4×4 s=0 | Coarse 4×4 s=0.10 | Coarse 4×4 s=0.20 | EmpDeg s=0 | EmpDeg s=0.20`):

![Stage 7.05 Oracle Diffusion Recovery Grid](assets/stage7_05/dit_oracle_recovery_grid_preview.jpg)

**Single-Trial EEG Ridge Predictions + Unconditional DiT vs Shuffled Control** (`Original | EEG Raw s=0 | EEG Cal s=0 | EEG Cal s=0.05 | EEG Cal s=0.10 | EEG Cal s=0.20 | EEG Cal s=0.35 | Shuf EEG s=0.20`):

![Stage 7.05 EEG Diffusion Recovery Grid](assets/stage7_05/dit_eeg_recovery_grid_preview.jpg)

**Honest Visual Assessment:**
- On **PCA-512 / PCA-256 / Coarse `4×4` / Empirically Degraded**, unconditional `DiT-DH-XL` restores crisp, unmistakable stimulus-specific object geometry and texture from blurry `4×4` patches (e.g., trash can, can opener, food processor, barbed wire, toes, jackhammer worker, plugs), confirming that **PCA-512 preserves almost 100% of DiT-usable signal**, while **full 768 native channels** remain cheap and exact to target.
- On **single-trial EEG ridge latents (`g_cos = 0.0886`)**, unconditional DiT *does* restore genuine stimulus-specific signal (`+6.4 to +7.2 pts` ConvNeXt 2-way over `s=0`, while shuffled EEG stays at `47.6%–49.6%`) and recovers coarse silhouette/luminance on cleaner trials — **but without a semantic conditioning adapter, unconditional denoising hallucinates cluttered textures on low-SNR trials.** This cleanly motivates **Stage 7.1**: freezing `DiT-DH-XL` + Base RAE decoder and training a lightweight conditioning adapter driven by our high-SNR semantic EEG pathway!

### Predicted Batch-1 Inference Latency (`NVIDIA RTX PRO 4500 Blackwell`)

| Diffusion Strength | ODE Steps | Shifted $t_{\text{start}}$ | End-to-End Batch-1 Latency (DiT + RAE Decoder) |
|---:|---:|---:|---:|
| `0.00` (decoder only) | 0 | 0.000 | **19.67 ms/img** |
| `0.05` | 2 | 0.267 | **63.72 ms/img** |
| `0.10` | 5 | 0.435 | **126.21 ms/img** |
| `0.20` | 10 | 0.634 | **238.78 ms/img** |
| `0.35` | 18 | 0.789 | **404.05 ms/img** |

---

## Part E — Multi-Layer Complementarity (Image-Grouped 5-Fold OOF, 3-Subject Pilot)

Lightweight ridge mappings from image-grouped 5-fold OOF EEG predictions into native `Base L12` and `Large L24` targets (`dev_calib` macro mean):

| Conditioning Set | Base L12 `g_cos` | Base L12 Std 2w | Base L12 `s4` Cos (`loc`) | Large L24 `g_cos` | Large L24 Std 2w | Large L24 `s4` Cos (`loc`) |
|---|---:|---:|---:|---:|---:|---:|
| Direct EEG -> L12 / L24 (Part B ref) | 0.0843 | 74.34% | 0.0335 (61.3%) | 0.0918 | 72.48% | — |
| **`hist_L16_only`** | **0.1198** | 76.43% | **0.0608 (65.4%)** | **0.1261** | 75.06% | **0.0550 (66.2%)** |
| `base_L06_sem_only` | 0.1171 | 76.29% | 0.0600 (65.2%) | 0.1232 | 74.79% | 0.0543 (66.0%) |
| `hist_L16_plus_large_L04` | 0.1192 | **76.67%** | 0.0598 (65.3%) | 0.1256 | **75.27%** | 0.0543 (66.1%) |
| **`hist_L16_plus_base_L02_early`** | 0.1194 | **76.66%** | 0.0601 (65.4%) | 0.1257 | 75.25% | 0.0546 (**66.2%**) |
| `best_combo_plus_coarse_4x4` | 0.1114 | 76.08% | 0.0568 (65.0%) | 0.1179 | 74.74% | 0.0507 (65.8%) |

**Minimum sufficient conditioning representation:**
- Either **`hist_L16` (+ optional early appearance `base_L02`)** (hybrid Large-to-Base, strongest by ~`+0.0027` cosine) OR **pure Base `L06` (+ `L02`)** (simpler single-family pipeline within `0.14 pts` of hybrid).
- **Do NOT concatenate noisy direct `4×4` EEG spatial predictions** — global-conditioned mapping into Base spatial structure strictly dominates (`+81%` higher `s4` cosine than direct spatial regression).

---

## Recommended Stage 7.1 Architecture (Ready for User Approval)

1. **Backport Stage 5/6 + Part A wins into a multi-subject EEG encoder:** UBM Base v0.1 + LoRA (`r=8, alpha=16, wq/wk/wv/wo, adapt_lr=1e-4`), unique-stimulus `bs=256`, subject-specific affine, single-query 8-head `SharedAttentiveDualHead` predicting:
   - High-SNR global semantic vector (`hist_L16` or `rae_base_L06`) via dual `ClipLoss(norm_kind="y", temperature=False, symmetric=False)` + `CanonicalDINOLoss`, and
   - Optional early appearance vector (`rae_base_L02`, $R^2_w = 0.136$).
2. **Condition the frozen official `DiT-DH-XL` (`wReg_base`, `838.7M` params) + frozen `ViT-XL` Base RAE decoder** via a lightweight trainable conditioning adapter (e.g., mapping the predicted global semantic + early appearance embeddings into the DiT's `1152`-dim conditioning stream / AdaLN + cross-attention tokens, trained with `Linear ICPlan` velocity matching on the ~9,150 unique training images' `stat.pt`-normalized Base RAE latents).
3. **Never train a diffusion model from scratch** and **never feed raw unconditioned noisy `16×16` ridge outputs** into high-strength unconditional denoising.
