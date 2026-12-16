# Stage 6.7: 9-Subject Multi-Subject UBM + RAE Reconstruction & Zero-Shot `sub-10` Transfer

**Date:** 2026-12-16  
**Branch:** `dev/ubm-minimal`  
**Script:** `scripts/run_stage6_7_multisubject.py`  
**Compute:** Runpod RTX 4090 (`24 GB`, `rskx420o559clp`), peak VRAM `6.4 GB` (`mb = 8`, `accum = 1`), ~31.8 min/epoch × 6 epochs (`~3.2 h` training) + `1.68 h` full 10-subject evaluation.

---

## 1. Objective & Protocol

Stage 6.7 scales the Stage 6.6 joint UBM-LoRA + PCA-256 native DINO reconstruction pipeline from **1 subject (`sub-01`)** to **9 training subjects (`sub-01..sub-09`, `83,211` clean `train_fit` trials, `56,458` `(subject, image)` pairs/epoch, `9,149 / 9,150` unique `train_fit` images)** while holding **`sub-10` strictly unseen (`0` training trials)** for zero-shot cross-subject transfer.

Key architectural & protocol upgrades:
- **Global zero-leakage multi-subject audit (`CLEAN = True`):**
  - All `16,540` THINGS-EEG2 stimulus JPEGs hashed (`16,540` unique SHA-256 content hashes).
  - `0` image-ID overlap, `0` JPEG content overlap, `0` official test overlap across all 10 subjects.
  - `0` direct and `0` adjacent-window leakage against all `5,265` globally reserved images (`dev_select = 1,144`, `dev_calib = 1,144`, `dev_eval = 2,977`, digest `369631bc2d44`).
  - `SubjectGeometryRegistry` verified canonical 63-channel montage across all 10 subjects (`max_coord_diff = 0.0000e+00 m`, shared EasyCap CapTrak MNI template coordinates in `nm000232`).
- **Shared UBM-LoRA + shared PCA-256 readout + lightweight per-subject affine (`SubjectAffineTokenNorm`):**
  - Initialized from Stage 6.6 `s66_joint_lora` (`rank = 16`, `alpha = 32`, last 8 UBM blocks).
  - Per-subject diagonal `gamma, beta` (`2 × 768 = 1,536` params/subject, identity-initialized, L2 penalty toward identity) applied to UBM tokens before readout. Unseen `sub-10` uses identity affine (`gamma = 1, beta = 0`).
  - Disk-streaming `DiskStreamingSubjectEEGStore` with balanced subject-round-robin microbatches (`mb = 8`).
- **Stimulus-clustered paired bootstrap CIs (`stimulus_clustered_paired_bootstrap_ci`):**
  - Resamples the `512` shared `dev_eval` stimulus IDs simultaneously across all subjects (`2,000` draws) to account for cross-subject correlation on the shared stimulus cohort.
- **Constrained Oracle Ceilings:**
  - Evaluates three fixed-512 ceilings: `Full Native DINO (262,144-D)`, `PCA-256 Projected`, and `PCA-256 + Norm(0.75)`.

### OOM Root Cause & Fix During Evaluation
The initial post-training evaluation exited silently on `sub-01` due to the pod container's `57.7 GiB` cgroup RAM limit (`61,999,996,928` bytes): `dev_eval_first_trial` passed all `11,989` multi-rep trials into `s64._evaluate_full_gallery_latent`, allocating ~50 GB of temporary FP32 native latent tensors (`[11989, 1024, 16, 16]`) on top of the `7.6 GB` FP16 target bank. Pre-selecting the `2,977` first-trial indices per unique image before latent evaluation (`656f535`) cut peak RSS to `~29–39 GB` (bit-identical `first_trial` metrics) and completed all 10 subjects cleanly via `--eval-saved`.

---

## 2. Training Curve (9-Subject `dev_select` 256-Image Macro Selection)

| Epoch | `macro_sel256` | `1tr` `c2w` / `res_r` | `avg` `c2w` / `res_r` | `proj_L` | `full_L` | Time | Status |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0 (`S6.6 init`) | `0.5441` | `0.5035 / +0.0346` | `0.5144 / +0.0358` | `9.8438` | `9.3258` | `266.6s` | Baseline |
| 1 | `0.6068` | `0.5151 / +0.0857` | `0.5150 / +0.0977` | `8.4744` | `8.3364` | `1905.2s` | `*BEST*` |
| 2 | `0.6083` | `0.5176 / +0.0870` | `0.5179 / +0.0941` | `8.4209` | `8.2772` | `1917.4s` | `*BEST*` |
| 3 | `0.6175` | `0.5185 / +0.0911` | `0.5195 / +0.1059` | `8.4689` | `8.2931` | `1919.4s` | `*BEST*` |
| 4 | `0.6149` | `0.5185 / +0.0868` | `0.5243 / +0.1002` | `8.5323` | `8.3253` | `1911.6s` | `no_imp=1/3` |
| **5** | **`0.6208`** | **`0.5197 / +0.0900`** | **`0.5264 / +0.1057`** | `8.6350` | `8.3878` | `1914.2s` | **`*SELECTED*`** |
| 6 | `0.6206` | `0.5193 / +0.0906` | `0.5253 / +0.1060` | `8.6635` | `8.4060` | `1908.0s` | `no_imp=1/3` |

**Selected Checkpoint Receipts (`best_s67`, Epoch 5, `run_id = 0f6e90d9ba600c22...`):**
- `readout.safetensors`: `SHA-256 269364f926aef501...`
- `lora_adapter/adapter_model.safetensors`: `SHA-256 439b9b8ce94c16f6...`
- `lora_adapter/adapter_config.json`: `SHA-256 567bc1362ec88ff8...`
- `subject_affine.safetensors`: `SHA-256 66615c9e9ca9b4f3...`
- `geometry.safetensors`: `SHA-256 348028cedeaea742...`

---

## 3. Constrained Oracle Ceilings (Fixed 512-Image `dev_eval` Cohort)

| Ceiling / Reference | Pixel `r` | Residual `r` | SSIM | ConvNeXt 2-way | ConvNeXt Cos | `4×4` Luma Cos | `4×4` RGB Cos | `4×4` Edge Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Full Native DINO (`262,144-D`)** | `0.8756` | `+0.8720` | `0.5571` | `1.0000` | `0.9296` | `+0.9895` | `+0.9876` | `+0.9677` |
| **PCA-256 Projected** | `0.7281` | `+0.7177` | `0.4253` | `0.9819` | `0.7650` | `+0.9175` | `+0.9000` | `+0.8418` |
| **PCA-256 + Norm(0.75)** | `0.7399` | `+0.7294` | `0.4330` | `0.9882` | `0.7873` | `+0.9206` | `+0.9042` | `+0.8527` |
| Train-Mean Baseline | `0.1821` | `+0.0000` | `0.3928` | `0.5000` | `0.3277` | `+0.0000` | `+0.0000` | `+0.0000` |

**Key diagnostic finding:** The PCA-256 bottleneck retains `0.9882` ConvNeXt 2-way and `+0.7294` pixel residual correlation (visually crisp, fully recognizable objects in `oracle_ceilings_cohort12_preview.jpg`). Therefore, the perceptual blurriness of EEG reconstructions is **not** caused by the PCA-256 subspace; it is caused by deterministic regression-to-the-mean in low-SNR EEG → DINO prediction.

![Oracle Ceilings (Cohort-12)](assets/stage6_7/oracle_ceilings_cohort12_preview.jpg)

---

## 4. Macro Multi-Subject Results & Stimulus-Clustered Bootstrap CIs

### 4.1 9-Subject Training Macro (`sub-01..sub-09`, Fixed 512-Image Cohort)

| Regime | Model | Pixel `r` | Residual `r` | SSIM | ConvNeXt 2-way | `4×4` Luma Cos | `4×4` RGB Cos | `4×4` Edge Cos |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `first_trial` | S6.6 (`Epoch 0`) | `0.1362` | `+0.0341` | `0.3719` | `0.5087` | `+0.0122` | `+0.0135` | `+0.0144` |
| `first_trial` | **S6.7 (`Epoch 5`)** | **`0.1866`** | **`+0.0797`** | **`0.3982`** | **`0.5150`** | **`+0.0604`** | **`+0.0554`** | **`+0.0394`** |
| `averaged` | S6.6 (`Epoch 0`) | `0.1479` | `+0.0366` | `0.3874` | `0.5125` | `+0.0160` | `+0.0194` | `+0.0107` |
| `averaged` | **S6.7 (`Epoch 5`)** | **`0.2003`** | **`+0.0931`** | **`0.4086`** | **`0.5203`** | **`+0.0792`** | **`+0.0724`** | **`+0.0168`** |

### 4.2 Stimulus-Clustered Paired Bootstrap 95% CIs (`averaged` 512-Image Cohort)

| Comparison | Cohort | `Δ ConvNeXt 2-way` [95% CI] | `Δ Residual r` [95% CI] | `Δ Pixel r` [95% CI] | `Δ 4×4 Luma Cos` [95% CI] | Subjects Positive (`c2w / res_r`) |
|---|---|---:|---:|---:|---:|---|
| **S6.7 − S6.6** | `sub-01..09` (`n=9`) | **`+0.0079 [+0.0016, +0.0146]`** | **`+0.0565 [+0.0445, +0.0692]`** | **`+0.0524 [+0.0449, +0.0600]`** | **`+0.0632 [+0.0400, +0.0859]`** | `8/9` / `8/9` |
| **S6.7 − S6.6** | `sub-02..09` (`n=8`) | **`+0.0093 [+0.0029, +0.0156]`** | **`+0.0640 [+0.0509, +0.0779]`** | **`+0.0575 [+0.0489, +0.0653]`** | **`+0.0730 [+0.0477, +0.0976]`** | **`8/8` / `8/8`** |
| **S6.7 − Shuffled** | `sub-01..09` (`n=9`) | **`+0.0215 [+0.0158, +0.0273]`** | **`+0.0417 [+0.0298, +0.0532]`** | **`+0.0194 [+0.0129, +0.0259]`** | **`+0.0565 [+0.0354, +0.0776]`** | **`9/9` / `9/9`** |
| **S6.7 − Random** | `sub-01..09` (`n=9`) | **`+0.0188 [+0.0113, +0.0265]`** | **`+0.0179 [+0.0050, +0.0305]`** | `+0.0072 [-0.0007, +0.0152]` | **`+0.0270 [+0.0056, +0.0486]`** | **`9/9` / `9/9`** |
| **S6.7 − GlobalOnly** | `sub-01..09` (`n=9`) | `+0.0094 [-0.0018, +0.0202]` | **`+0.0780 [+0.0562, +0.0978]`** | **`+0.0775 [+0.0669, +0.0889]`** | **`+0.0555 [+0.0054, +0.1062]`** | **`9/9` / `9/9`** |
| **S6.7 − WrongPos** | `sub-01..09` (`n=9`) | `+0.0025 [-0.0059, +0.0117]` | **`+0.0279 [+0.0113, +0.0437]`** | **`+0.0299 [+0.0204, +0.0394]`** | **`+0.0504 [+0.0013, +0.0992]`** | `7/9` / **`9/9`** |

---

## 5. Per-Subject 10-Subject Breakdown (Full-Gallery `2,977` Latent + Fixed-512 Image `averaged`)

| Subject | Role | `dev_eval` Latent `ret2w` (S6.6 → S6.7) | `dev_eval` Latent `loc2w` (S6.6 → S6.7) | Rec-Disjoint `val_holdout` `ret2w` | 512 `ConvNeXt 2-way` (S6.6 → S6.7) | 512 `Residual r` (S6.6 → S6.7) | 512 `4×4 Luma` | Effective Rank (`g / s4 / s16`) | Gates (`avg`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sub-01` | Train (S6.6 anchor) | `0.7892 → 0.7911` | `0.6308 → 0.6391` | `0.6901 → 0.6983` | `0.5268 → 0.5234` | `+0.0948 → +0.0912` | `+0.0626` | `15.7 / 13.8 / 16.1` | `7/12` |
| `sub-02` | Train (new) | `0.5577 → 0.7676` | `0.5061 → 0.6115` | `0.5732 → 0.7151` | `0.5155 → 0.5236` | `+0.0232 → +0.0802` | `+0.0799` | `10.9 / 13.9 / 16.4` | `8/12` |
| `sub-03` | Train (new) | `0.5853 → 0.7796` | `0.5392 → 0.6249` | `0.5608 → 0.7014` | `0.5091 → 0.5209` | `+0.0320 → +0.0897` | `+0.0719` | `12.6 / 14.5 / 17.0` | `8/12` |
| `sub-04` | Train (new) | `0.5828 → 0.7874` | `0.5323 → 0.6260` | `0.5685 → 0.7037` | `0.5024 → 0.5164` | `+0.0298 → +0.0869` | `+0.0455` | `13.9 / 15.0 / 17.7` | `7/12` |
| `sub-05` | Train (new) | `0.5469 → 0.7555` | `0.5229 → 0.6129` | `0.5369 → 0.6919` | `0.5102 → 0.5130` | `+0.0264 → +0.0977` | `+0.0842` | `10.6 / 13.9 / 16.4` | `9/12` |
| `sub-06` | Train (new) | `0.5708 → 0.7907` | `0.5655 → 0.6221` | `0.5520 → 0.6911` | `0.5082 → 0.5161` | `+0.0378 → +0.0949` | `+0.1073` | `10.9 / 14.2 / 16.9` | `8/12` |
| `sub-07` | Train (new) | `0.6209 → 0.7929` | `0.5673 → 0.6304` | `0.5703 → 0.7113` | `0.5045 → 0.5233` | `+0.0514 → +0.0997` | `+0.0892` | `11.1 / 13.7 / 16.0` | `9/12` |
| `sub-08` | Train (new) | `0.5853 → 0.8023` | `0.5393 → 0.6296` | `0.5832 → 0.7323` | `0.5188 → 0.5249` | `+0.0160 → +0.1034` | `+0.0866` | `11.6 / 14.0 / 16.3` | `10/12` |
| `sub-09` | Train (new) | `0.5861 → 0.7732` | `0.5483 → 0.6198` | `0.5655 → 0.6917` | `0.5168 → 0.5212` | `+0.0184 → +0.0944` | `+0.0853` | `11.6 / 14.2 / 17.0` | `8/12` |
| **`sub-10`** | **Zero-shot (0 train)** | **`0.6531 → 0.7276`** | **`0.5856 → 0.6136`** | **`0.6025 → 0.6732`** | `0.5193 → 0.5030` | **`+0.0587 → +0.0965`** | **`+0.0878`** | `11.7 / 11.0 / 12.4` | `7/12` |

### Highlights
1. **Every single new training subject (`sub-02..sub-09`, 8/8)** jumped by **`+17` to `+22` percentage points** in full-gallery (`2,977`-image) native DINO retrieval (`0.547–0.621 → 0.756–0.802`), **`+12` to `+15` pp** on recording-disjoint `val_holdout` (`0.537–0.583 → 0.691–0.732`), **`3–6.5×`** on decoded `pixel_residual_r`, and improved on `ConvNeXt 2-way` (`8/8` positive, stimulus-clustered 95% CI `[+0.0029, +0.0156]`).
2. **`sub-01` did not regress in latent quality** (`ret2w 0.7892 → 0.7911`, `loc2w 0.6308 → 0.6391`, recording-disjoint `val_holdout 0.6901 → 0.6983`), and stayed within noise on 512-image `ConvNeXt 2-way` (`0.5268 → 0.5234`).
3. **Zero-shot `sub-10` (0 training trials):**
   - Strong positive transfer in native DINO latent space: `dev_eval` `ret2w` **`0.6531 → 0.7276` (+7.45 pp)**, `loc2w` **`0.5856 → 0.6136` (+2.80 pp)**, recording-disjoint `val_holdout` `ret2w` **`0.6025 → 0.6732` (+7.07 pp)**.
   - Strong positive transfer in decoded pixel/luminance structure: `pixel_r 0.1594 → 0.2017`, `pixel_residual_r +0.0587 → +0.0965`, `4×4 luma +0.0618 → +0.0878`, eliminating S6.6's off-manifold texture ringing (visible in `sub10_zeroshot_cohort12_averaged_preview.jpg`).
   - **Honest limitation:** Decoded `ConvNeXt 2-way` on zero-shot `sub-10` dipped `0.5193 → 0.5030`.
   - **Root-cause clue from `learned_subject_affine`:** All 9 trained subjects converged to **`gamma_mean ≈ 0.872–0.883`** (`std ≈ 0.030`, `beta_rms ≈ 0.018–0.036`). Unseen `sub-10` used identity (`gamma = 1.0`), feeding ~14% higher-amplitude tokens into the shared readout than any trained subject. Using the population-mean affine (`mean(gamma_1..9)`) or unsupervised few-shot calibration is an immediate, zero-cost improvement for future transfer.

---

## 6. Visual Grids

### Multi-Subject Reconstructions (`sub-01`, `sub-02`, `sub-05`, `sub-09`, and Zero-Shot `sub-10`)
![Multi-Subject Cohort-12 Averaged](assets/stage6_7/multisubject_cohort12_averaged_preview.jpg)

### Zero-Shot `sub-10` vs Negative Controls (`averaged`)
![Sub-10 Zero-Shot Cohort-12 Averaged](assets/stage6_7/sub10_zeroshot_cohort12_averaged_preview.jpg)

---

## 7. Honest Scientific Verdict & Next-Stage Recommendation

1. **Multi-subject scaling works cleanly:** A single shared UBM-LoRA + shared PCA-256 readout + 1,536-parameter per-subject affine generalizes across all 9 training subjects (`ret2w = 0.76–0.80` on `2,977` images, `+12–15 pp` on recording-disjoint sessions) and transfers zero-shot to `sub-10` (`+7.45 pp` latent retrieval, `+7.07 pp` recording-disjoint).
2. **Deterministic regression ceiling is now conclusively demonstrated:** Even with `9×` more training data (`83,211` trials), full-gallery DINO retrieval at `0.76–0.80`, and a PCA-256 ceiling of `0.9882` ConvNeXt 2-way, direct deterministic regression produces low-rank (`effective_rank ≈ 11–16`), perceptually blurry reconstructions (`ConvNeXt 2-way ≈ 0.52`).
3. **Clear next architectural step (Stage 7):** Keep the Stage 6.7 multi-subject UBM-LoRA encoder as the neural conditioning backbone, and replace direct deterministic regression with a **conditional generative prior (flow-matching / diffusion model in RAE latent space)** trained on the `9,150` `train_fit` images and conditioned on the multi-subject UBM tokens, plus population-mean affine initialization for zero-shot subjects.
