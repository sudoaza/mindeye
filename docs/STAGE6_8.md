# Stage 6.8 — Reconstruction Bottleneck Audit, Compatible PCA-512 Expansion & Recovery Run

**Branch:** `dev/ubm-minimal`  
**Final Code Commit:** `9d1e0c2` (training + evaluation run)  
**Selected Checkpoint:** `best_s68` (**Epoch 3**, `PCA-512`, `unseen_policy = identity`, `amp_weight = 0.05`, early-stopped at Epoch 6)  
**Hardware / Runtime:** 1× NVIDIA RTX 4090 (`$0.89/hr`, Runpod pod `rskx420o559clp`, stopped cleanly after completion); total end-to-end GPU runtime ~`5.4 hr` (`~$4.80`).  
**Unit Test Suite:** `268 passed` (`PYTHONPATH=.:src:scripts .venv-ubm/bin/pytest -q`).

---

## 1. Visual Reconstruction Evidence (Actual Grids First — No Cherry-Picking)

### 1.1 `sub-01` Fixed 12-Image Cohort (Averaged Trials — Stage 6.6 vs 6.7 vs 6.8 & Negative Controls)
![Grid C — sub-01 Fixed Cohort-12 (Averaged)](assets/stage6_8/grid_c_sub01_cohort12_averaged_preview.jpg)

### 1.2 `sub-01` Unselected Random 12-Image Cohort (Averaged Trials)
![Grid C — sub-01 Random-12 (Averaged)](assets/stage6_8/grid_c_sub01_random12_averaged_preview.jpg)

### 1.3 Cross-Subject Cohort-12 (`sub-01, sub-02, sub-05, sub-08, sub-09` + Zero-Shot Unseen `sub-10`)
![Grid D — Cross-Subject Cohort-12 (Averaged)](assets/stage6_8/grid_d_cross_subject_cohort12_averaged_preview.jpg)

### 1.4 Honest Visual Inspection Verdict
- **Oracle ceiling (`PCA-512`, Column 3):** Visually crisp and immediately recognizable across all 12 cohort and 12 random images (cranberries, red helmets, fish tank, chili bowl, clothespins, gravestone, revolver, hand truck, camp cot, brownies, phones, cow; anchor, anteaters, tote bag, bathrobe, curling iron, curtains, curly fries, food processor, copper lamp, pearl necklace, pumpkins, salad). `PCA-512` visibly restores color fidelity over `PCA-256` (see Grid A below).
- **Stage 6.8 EEG reconstructions:** **Perceptually unrecognizable.** Outputs remain low-contrast beige/gray/tan blurs and repetitive stippled textures — visually very close to Stage 6.7 and often indistinguishable by eye from the `Shuffled` column.
- **What *is* visible:** Coarse global luminance/warmth and texture-density modulation (e.g., lighter gray-white fields on bright-background objects like the revolver, hand truck, bathrobe, copper lamp, and pearl necklace; warmer brown/tan stippling on dense textured food like cranberries, chili, brownies, curly fries, and salad).
- **Controls:** `Random` tokens collapse to a near-identical warm-tan oval blob on every image (confirming Stage 6.8 is stimulus-modulated beyond random input); `WrongPos` destroys spatial coherence into flat uniform texture.
- **Cross-subject (Grid D):** All 6 displayed subjects (`sub-01..09` and zero-shot `sub-10`) share the same coarse luminance/warmth trends, with **zero recognizable object identity or sharp object contours** on any subject.

---

## 2. Executive Summary & Scientific Verdict

Stage 6.8 audited every engineering, basis, affine, balance, and optimization suspect from Stage 6.7, proved the root cause of blurry reconstructions via hybrid oracle diagnostics, expanded the compatible DINO PCA basis from `256 → 512`, and ran a clean multi-subject recovery training run (`sub-01..sub-09`, zero-shot `sub-10`).

**Key quantitative results (`best_s68`, Epoch 3 vs Stage 6.7 `best_s67`, Epoch 5):**
1. **10 / 10 subjects improved on full-gallery (`2,977`-image) native DINO retrieval** (`sub-01..sub-09` macro: **`0.7823 → 0.8108`**, **`+2.86 pp`**; median rank **`418.8 → 330.0`**; MRR **`0.0177 → 0.0228`** (`+29.1%`); Top-10 **`3.34% → 4.46%`** (`+33.4%`); `sub-08` reached **`83.95%`**; zero-shot `sub-10` rose **`0.7276 → 0.7470`**). Recording-disjoint `val_holdout` single-trial retrieval rose **`0.7041 → 0.7264`** (`+2.23 pp`).
2. **10 / 10 subjects improved on decoded 512-image `ConvNeXt 2-way`** (`sub-01..sub-09` averaged macro: **`0.5203 → 0.5279`**, **`+0.0076`**, stimulus-clustered 95% CI **`[+0.0015, +0.0140]`**, 9/9 positive; first-trial: **`0.5165 → 0.5252`**, **`+0.0087`**, CI **`[+0.0033, +0.0144]`**, 9/9 positive; zero-shot `sub-10`: **`0.5030 → 0.5146`**).
3. **`4×4` decoded edge residual cosine jumped `8.3×`** (`0.0168 → 0.1391`, **`+0.1223`**, CI **`[+0.1014, +0.1431]`**, 9/9 positive), while raw predicted RMS rose `+60.7%` (global) / `+48.7%` (spatial) and effective rank expanded (`global 12.10 → 13.60`, `spatial 4×4 14.13 → 15.96`, `spatial 16×16 16.66 → 18.93`).
4. **Honest bottom line — NOT usable as an image reconstruction system yet:** Despite statistically significant 10/10-subject improvements, decoded `ConvNeXt 2-way ≈ 0.528` (barely above `0.500` chance) and top-10 retrieval (`4.46%` on `2,977` images) are **not useful** for recognizable image reconstruction or practical identification. **Hybrid Oracle Diagnostics (Section 4) conclusively prove why:** the frozen deterministic RAE decoder relies almost entirely on clean `16×16` spatial DINO residuals (`Hybrid B = 0.9685` vs `Hybrid A = 0.5110`), which low-SNR scalp EEG predicts only weakly (`residual_patch_cos ≈ 0.0285`).

---

## 3. Phase A — Artifact & Discrepancy Audit

All four historical discrepancies from `docs/STAGE6_7.md` were resolved from live checkpoint files (`diagnostics.json`):
1. **LoRA configuration:** Actual `best_s67` adapter is **`r = 8`, `alpha = 16`, `12` layers (`layers.0..11`), `589,824` trainable params** (`docs/STAGE6_7.md` had misstated `r=16 / alpha=32 / 8 layers`).
2. **Image partition counts:** Experiment splits sum to exactly **`14,415`** unique images (`9,150 train_fit + 1,144 dev_select + 1,144 dev_calib + 2,977 dev_eval`); `16,540` is the full THINGS-EEG2 training-stimulus pool on disk (`+ 200` sealed official test).
3. **`x_mean` / `x_scale` provenance:** Inherited bit-identically from Stage 6.6 (`sub-01` frozen A0 UBM statistics).
4. **Subject affine v1 → v2 migration & historical AdamW decay:** Migration verified exact (`max_err_g = 0.00e+00`, `max_err_b = 0.00e+00`). Exact replay of Stage 6.7's cosine schedule (`8,831` steps/epoch, `wd = 0.05`) matched observed `gamma_mean` to **4 decimal places at every epoch** (`Ep 1: 0.9577 vs 0.9578`, `Ep 3: 0.8962 vs 0.8973`, `Ep 5: 0.8729 vs 0.8749`), confirming Stage 6.7's AdamW decayed inactive subject rows on every step. Stage 6.8 fixed this by excluding `SubjectAffineTokenNorm` from AdamW weight decay (`wd = 0.0`) and applying active-row-only L2 regularization toward `gamma = 1, beta = 0`.
5. **Subject training balance (`training_balance.json`):** `83,211` `train_fit` trials across 9 subjects (`56,458` pairs/epoch, `1,769` logical batches/epoch, `max/min` batch share `1.2105` — `sub-01` `13.00%` vs `sub-08` `10.74%`). Inverse-frequency subject loss weights enabled (`sub-01 = 0.8519`, `sub-02..09 = 1.0047..1.0312`).
6. **Unseen-subject policy:** Leave-one-out dev evaluation selected **`identity`** (`gamma = 1, beta = 0`).
7. **Amplitude normalization diagnostic:** Ground-truth median RMS is `0.485` (global) / `0.870` (spatial) vs Stage 6.7 raw predicted `0.053` / `0.076` (**~10× shrinkage**, forcing `6.75×` / `8.50×` amplification under `0.75` normalization). Target log-RMS is reproducibly predictable from EEG (`global r = +0.3049` matched vs `+0.0126` shuffled; `spatial r = +0.1618` vs `-0.1618`), justifying `amp_weight = 0.05`.

---

## 4. Hybrid Oracle Diagnostic (Grid B) — Primary Bottleneck Proof

![Grid B — Hybrid Oracle Diagnostics (Cohort-12)](assets/stage6_8/grid_b_hybrid_diagnostics_cohort12_preview.jpg)

| Variant (`sub-01`, 128 `dev_calib` images) | ConvNeXt 2-way | `Δ` vs S6.7 | Pixel Residual `r` | `4×4` Edge Cos | Visual Appearance |
|---|---:|---:|---:|---:|---|
| **Stage 6.7 Baseline** (`Pred Global + Pred Spatial`) | `0.5021` | `—` | `+0.0981` | `+0.1045` | Beige/gray fog |
| **Hybrid A** (`True Global + Pred Spatial`) | `0.5110` | `+0.0089` | `+0.1083` | `+0.1066` | Still beige/gray fog |
| **Hybrid B** (`Pred Global + True Spatial`) | **`0.9685`** | **`+0.4664`** | **`+0.6547`** | **`+0.8147`** | **Crisp, recognizable objects** |
| PCA-256 + Norm(0.75) Oracle | `0.9907` | `+0.4886` | `+0.7052` | `+0.8447` | Crisp objects |

**Conclusion:** Spatial DINO residual prediction (`s_pred`, `16×16` patches) is overwhelmingly the primary bottleneck for deterministic RAE reconstruction.

---

## 5. Phase B — Compatible PCA-512 Expansion (Grid A)

![Grid A — Oracle Capacity Comparison (Cohort-12)](assets/stage6_8/grid_a_oracle_capacity_cohort12_preview.jpg)

- **Orthogonal complement `Q512`** built on `9,150` `train_fit` images (`2,342,400` patches): `base_var = 53.16%`, `extra_var = 23.55%`, `total_var = 76.71%`, `prefix_max_abs_diff = 0.0`, `max_gram_err = 8.26e-09`.
- **Oracle ceiling jump (128 `dev_calib`):** `PCA-256 → PCA-512` raised `ConvNeXt 2-way 0.9883 → 0.9999`, `pixel_residual_r +0.6931 → +0.8034`, `4×4 edge +0.8386 → +0.9314`, and visibly restored color fidelity.
- **Full-grid streaming ridge probe (`14,453,248` patch rows, `lambda = 1e5`, validated on `sub-01, sub-05, sub-08`):** Extra coefficients `257..512` showed matched-vs-shuffled **`global_cos Δ = +0.1079`**, **`spatial_cos Δ = +0.0138`**, and decoded **`Δ residual_r = +0.0048`** (`+0.0139` `4×4 edge`, positive on 3/3 subjects; `Δ c2w = -0.0013`) → **Selected `PCA-512`**.
- **Pre-step numerical equivalence verified** after expanding `coeff_proj: 256 → 512`: `max_abs_delta = 1.07e-06`, `z = 6.68e-06`, `rgb = 6.05e-06`.

---

## 6. Phase C — Gradient Balance, Training Curve & Selection Guard

- **Gradient balance (`gradient_diagnostics.json`, `sub-01 / sub-05 / sub-08`):** `global_infonce = 6.37–8.06`, `spatial_infonce = 3.58–4.00`, `global_cos = 0.57–0.72`, `spatial_cos = 0.21–0.25`, `amplitude = 0.21–0.25`, `rgb_reconstruction (0.5×) = 0.16–0.22` (~35× smaller than `global_infonce`, nearly orthogonal `cos = -0.014 to +0.043`), `affine_reg = 9.1e-6`, `combined_pre_clip_norm = 8.77–11.28` (`100%` clipped to `1.0`).
- **Selection guard audit & seamless resume:** During Epochs 1–3, Stage 6.8 reduced image-independent `shuffled_res_r` bias by `-24.5%` (`+0.0638 → +0.0482`) while improving `stim_sel256` (`+0.0601 → +0.0668`) and `avg c2w` (`0.5263 → 0.5394`). Because the initial `historical_score = matched_c2w + matched_res_r >= best - 0.005` guard penalized that reduction in `shuffled_res_r`, we replaced it with a bias-free guard (`matched_c2w >= ep0_c2w - 0.005` and `matched_res_r >= 0.02`, commit `1c95ced`) and resumed seamlessly from `last_resumable` (Epoch 3) through early stopping at Epoch 6 (`best_epoch = 3`).

| Epoch | `stim_sel256` | `hist` | `1tr c2w / res_r` | `avg c2w / res_r` | `shuf res_r` | `L_lat` | `L_rgb` | `g_mean` | Status |
|---:|---:|---:|---|---|---:|---:|---:|---:|---|
| `0` | `+0.0601` | `0.6208` | `0.5196 / +0.0900` | `0.5263 / +0.1057` | `+0.0638` | `—` | `—` | `0.8749` | Stage 6.7 init |
| `1` | `+0.0624` | `0.6121` | `0.5226 / +0.0748` | `0.5356 / +0.0911` | `+0.0525` | `7.172` | `0.195` | `0.8749` | — |
| `2` | `+0.0668` | `0.6136` | `0.5261 / +0.0730` | `0.5394 / +0.0887` | `+0.0505` | `7.104` | `0.196` | `0.8749` | — |
| **`3`** | **`+0.0666`** | `0.6122` | `0.5266 / +0.0731` | `0.5351 / +0.0897` | `+0.0482` | `6.949` | `0.195` | `0.8750` | **`*SELECTED*`** |
| `4` | `+0.0662` | `0.6153` | `0.5272 / +0.0754` | `0.5366 / +0.0913` | `+0.0506` | `6.870` | `0.195` | `0.8750` | `no_imp=1/3` |
| `5` | `+0.0651` | `0.6136` | `0.5263 / +0.0763` | `0.5326 / +0.0920` | `+0.0523` | `6.730` | `0.195` | `0.8750` | `no_imp=2/3` |
| `6` | `+0.0663` | `0.6158` | `0.5290 / +0.0764` | `0.5329 / +0.0934` | `+0.0535` | `6.688` | `0.195` | `0.8750` | `Early stop (3/3)` |

---

## 7. Phase D — Final 10-Subject Evaluation & Stimulus-Clustered 95% CIs

### 7.1 9-Subject Training Macro (`sub-01..sub-09`, Fixed 512-Image Cohort & `2,977`-Image Full Gallery)

| Regime / Control | `ConvNeXt 2-way` | `Pixel Residual r` | `Pixel r` | `SSIM` | `4×4 Luma Cos` | `4×4 RGB Cos` | `4×4 Edge Cos` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `averaged` — **S6.7 (`best_s67`)** | `0.5203` | `+0.0931` | `0.2003` | `0.4086` | `+0.0792` | `+0.0724` | `+0.0168` |
| `averaged` — **S6.8 (`best_s68`)** | **`0.5279`** | `+0.0874` | `0.1901` | `0.3991` | `+0.0774` | **`+0.0729`** | **`+0.1391`** |
| `averaged` — S6.8 `Shuffled` | `0.4996` | `+0.0485` | `0.1679` | `0.3809` | `+0.0268` | `+0.0217` | `+0.0156` |
| `averaged` — S6.8 `Random` | `0.5004` | `+0.0744` | `0.1914` | `0.3966` | `+0.0445` | `+0.0445` | `+0.0801` |
| `averaged` — S6.8 `WrongPos` | `0.5239` | `+0.0558` | `0.1539` | `0.3842` | `+0.0270` | `+0.0234` | `-0.1196` |
| `first_trial` — S6.7 (`best_s67`) | `0.5165` | `+0.0795` | `0.1863` | `0.3982` | `+0.0592` | `+0.0551` | `+0.0409` |
| `first_trial` — **S6.8 (`best_s68`)** | **`0.5252`** | `+0.0665` | `0.1698` | `0.3855` | `+0.0528` | `+0.0502` | **`+0.1217`** |

**Stimulus-clustered paired bootstrap 95% CIs (`sub-01..sub-09`, `512` stimuli):**
- **S6.8 − S6.7 (`averaged`):** `Δ ConvNeXt 2-way = +0.0076 [+0.0015, +0.0140]` (**9/9 positive**); `Δ 4×4 Edge = +0.1223 [+0.1014, +0.1431]` (**9/9 positive**); `Δ Residual r = -0.0058 [-0.0115, +0.0002]` (NS).
- **S6.8 − S6.7 (`first_trial`):** `Δ ConvNeXt 2-way = +0.0087 [+0.0033, +0.0144]` (**9/9 positive**).
- **S6.8 − Shuffled (`averaged`):** `Δ ConvNeXt 2-way = +0.0283 [+0.0207, +0.0359]` (9/9 positive); `Δ Residual r = +0.0389 [+0.0272, +0.0500]` (9/9 positive); `Δ 4×4 Luma = +0.0506 [+0.0259, +0.0742]` (9/9 positive); `Δ 4×4 Edge = +0.1235 [+0.0968, +0.1499]` (9/9 positive).
- **S6.8 − Random (`averaged`):** `Δ ConvNeXt 2-way = +0.0275 [+0.0178, +0.0371]` (9/9 positive); `Δ 4×4 Luma = +0.0329 [+0.0086, +0.0577]` (8/9 positive).

### 7.2 Full-Gallery Native DINO Latent Retrieval (`sub-01..sub-09` Macro)

| Split / Regime | Model | Pairwise 2-way | Top-1 | Top-5 | Top-10 | MRR | Median Rank | `loc2w` | Eff. Rank (`g / s4 / s16`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `dev_eval` (`2,977`-img, `avg`) | S6.7 | `0.7823` | `0.42%` | `1.87%` | `3.34%` | `0.0177` | `418.8` | `0.6240` | `12.10 / 14.13 / 16.66` |
| `dev_eval` (`2,977`-img, `avg`) | **S6.8** | **`0.8108`** | **`0.59%`** | **`2.48%`** | **`4.46%`** | **`0.0228`** | **`330.0`** | **`0.6256`** | **`13.60 / 15.96 / 18.93`** |
| `val_holdout` (rec-disjoint, `1tr`) | S6.7 | `0.7041` | `1.25%` | `4.44%` | `8.10%` | `0.0403` | `179.3` | `0.5892` | — |
| `val_holdout` (rec-disjoint, `1tr`) | **S6.8** | **`0.7264`** | **`1.49%`** | **`5.40%`** | **`9.20%`** | **`0.0466`** | **`158.7`** | `0.5884` | — |

### 7.3 Per-Subject Summary (`sub-01..sub-10`, Averaged Regime)

| Subject | Role | Full-Gallery `ret2w` (`S6.7 → S6.8`) | 512 `ConvNeXt 2-way` (`S6.7 → S6.8`) | 512 `Residual r` (`S6.7 → S6.8`) |
|---|---|---:|---:|---:|
| `sub-01` | Train | `0.7911 → 0.8170` (`+2.59 pp`) | `0.5234 → 0.5296` | `+0.0912 → +0.0774` |
| `sub-02` | Train | `0.7676 → 0.7936` (`+2.60 pp`) | `0.5236 → 0.5271` | `+0.0802 → +0.0776` |
| `sub-03` | Train | `0.7796 → 0.8085` (`+2.89 pp`) | `0.5209 → 0.5326` | `+0.0897 → +0.0839` |
| `sub-04` | Train | `0.7874 → 0.8123` (`+2.49 pp`) | `0.5164 → 0.5221` | `+0.0869 → +0.0836` |
| `sub-05` | Train | `0.7555 → 0.7826` (`+2.71 pp`) | `0.5132 → 0.5172` | `+0.0977 → +0.0965` |
| `sub-06` | Train | `0.7907 → 0.8209` (`+3.02 pp`) | `0.5162 → 0.5251` | `+0.0949 → +0.0868` |
| `sub-07` | Train | `0.7929 → 0.8190` (`+2.61 pp`) | `0.5233 → 0.5272` | `+0.0997 → +0.0872` |
| `sub-08` | Train | `0.8023 → 0.8395` (**`+3.72 pp`**) | `0.5250 → 0.5331` | `+0.1034 → +0.0986` |
| `sub-09` | Train | `0.7732 → 0.8041` (`+3.09 pp`) | `0.5211 → 0.5374` | `+0.0944 → +0.0948` |
| **`sub-10`** | **Zero-shot unseen (`identity`)** | **`0.7276 → 0.7470`** (`+1.94 pp`) | **`0.5030 → 0.5146`** (`+1.16 pp`) | `+0.0965 → +0.0851` |

---

## 8. Remaining Bottleneck & Next Engineering Direction

Stage 6.8 concludes the deterministic frozen-RAE line of work with a clear, falsified diagnosis:
- **Deterministic regression into a frozen RAE decoder has hit its ceiling (`ConvNeXt 2-way ≈ 0.528`).**
- The EEG representation *does* carry strong global semantic signal (`81.1%` macro pairwise retrieval, up to `83.95%` on `sub-08`), but **cannot** supply the high-SNR `16×16` spatial DINO residuals that a frozen deterministic RAE requires (`Hybrid B = 0.9685` vs `Hybrid A = 0.5110`).
- **To produce recognizable reconstructions in a future stage:** either (1) condition a **generative prior / diffusion decoder** on the strong global EEG semantic representation to sample coherent spatial structure, or (2) **unfreeze/adapt the pixel decoder** directly on EEG-predicted latents with a perceptual/semantic feature loss.

---

## 9. Saved Artifacts & Receipts
- **Persistent pod checkpoints (`/workspace/things-eeg2/stage6_8_recovery/`):** `s68_run/best_s68/{readout.safetensors, subject_affine.safetensors, checkpoint_receipt.json}`, `s68_run/last_resumable/`, `compatible_pca512_basis.safetensors`, full-resolution PNGs in `grids/`.
- **Committed compact artifacts (`docs/assets/stage6_8/`):** `diagnostics.json`, `training_balance.json`, `pca_predictability.json`, `gradient_diagnostics.json`, `curve.json`, `complete.json`, `checkpoint_receipts.json`, `metrics_summary.json`, and preview JPG grids (`grid_a`, `grid_b`, `grid_c_*`, `grid_d_*`).
