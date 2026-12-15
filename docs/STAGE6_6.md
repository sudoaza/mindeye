# Stage 6.6 — Native DINO Basis Correction & Reconstruction LoRA

**Base commit:** `3fd247b` (Stage 6.5 verified).  
**Code commits:** `1d332eb`, `4a904bb` (`dev/ubm-minimal`).  
**Canonical architecture preserved:** `EEG (63 ch, 500 ms) → A0 UBM (rank-8 Q/K/V/O LoRA) → 256-wide PCA-basis spatial readout → native DINOv2-Large [1024, 16, 16] → frozen RecoveryRAE("large") → 256×256 RGB`.  
**Experiment status:** **COMPLETE** (single sequential 2-phase run on RTX 4090 pod `rskx420o559clp`, `3,924.4s` total, `251` unit tests passing).  
**Verdict:** **`DO NOT PROMOTE (best_eligible=r3_norm; primary_s66=s66_joint_lora) — REPORT IMPROVEMENTS & STOP`**

---

## 1. Executive Summary

Stage 6.6 tested three targeted, hypothesis-driven fixes inside the canonical `EEG → UBM → native DINO Large → frozen RAE → image` pipeline without widening the readout, adding CLIP conditioning or diffusion, unfreezing the full UBM backbone, or touching the official 200-image THINGS-EEG2 test split (`0` overlap):

1. **Section 1 — Output Basis Correction (`PCA-256` Fixed Buffer):**
   - Reused Stage 6.5's `fit_channel_pca_streaming()` exclusively on unique `train_fit` native DINO residual patches (`U = 9,150`, `2,342,400` patches, `53.16%` cumulative variance explained).
   - Replaced `out_proj: Linear(256, 1024)` with `PCABasisOutProj`: a trainable `Linear(256, 256)` (`65,792` params) followed by a fixed orthonormal PCA basis checkpoint buffer `Q[1024, 256]` (`max_gram_err = 8.26e-09`, SHA-256 `5b45fdda...`).
   - Initialized in FP64 from `R3` Epoch 2 via `W_new = Q^T W_old`, `b_new = Q^T b_old` and verified exact projection equivalence (`Q @ Q^T @ y_old`) before training: `max_abs_err = 1.67e-06`, `rel_l2_err = 6.93e-07`, `subspace_leak = 1.31e-06`.
   - Projected native targets onto `Q` for directional (`Lg`, `Ls`) and contrastive (`Lc_global`, `Lc_spatial`) supervision, while supervising decoder RGB L1 (`0.5 * Li`) directly against original ground-truth RGB images.

2. **Sections 2–3 — Reconstruction-Specific UBM LoRA + Spatial `4×4` InfoNCE + Reduced `0.5 * Li`:**
   - Reused Stage 6.1 `A0` UBM LoRA (`r = 8`, `alpha = 16`, `wq / wk / wv / wo`, `589,824` LoRA params across `96` tensors), feeding raw preprocessed 63-channel, 500 ms EEG live through `UBMDownstreamModel.forward_tokens()` with gradients enabled (verified `cosine = 0.99999998` vs cached FP16 `A0` tokens). Non-LoRA backbone (`85,371,520` params) and original semantic readout (`3,150,592` params) remained frozen and bit-identical before and after training.
   - Verified pre-training decoder-only (`Li`) gradient flow reached **both** the spatial readout (`61 / 61` tensors, `grad_norm = 1.9612`) and UBM LoRA (`96 / 96` tensors, `grad_norm = 1.9806`).
   - Added symmetric spatial `4×4` InfoNCE (`Lc_spatial`, `T = 0.07`, unique image IDs) to the latent objective (`Lg + Ls + Lc_global + Lc_spatial`) and reduced decoder RGB L1 weight from `2.0` to `0.5` (`Lg + Ls + 0.5 * Li`), interleaving latent (`bs = 32`) and decoder (`eff_bs = 8`, benchmarked `mb = 8`) steps across all `9,150` unique images/epoch with rotating EEG repetitions.
   - Executed one sequential 2-phase run: Epochs `1–2` frozen UBM (`best_frozen = Ep 1`), Epochs `3–6` joint readout + UBM LoRA (`best_joint = Ep 6`), cleanly early stopping at Epoch `6` (`4` joint epochs without beating `best_eligible = r3_norm`, after covering `100%` of all `20,010` `train_fit` trials).

3. **Sections 4–5 — Corrected Selection & Genuine Measurable Improvements (Despite Non-Promotion):**
   - **Corrected selection fixed the Stage 6.5 `edge4` artifact bug:** Removing `edge4` from selection and scoring `mean_{1tr, avg}(ConvNeXt_2way + pixel_residual_pearson_r)` on fixed `dev_select_256` demoted woven-artifact `R1-Norm` from #1 to last (`0.5866`), ranking `r3_norm (0.6471) > s66_joint_lora (0.6275) > s66_frozen_ubm (0.6253) > r2_norm (0.6209) > r3_pca_init (0.5967) > r1_norm (0.5866)`.
   - **New all-time Stage 6 spatial latent records (`s66_joint_lora`):**
     - **Spatial effective rank broke the Stage 6.2–6.5 ceiling by +29–30%:** `s_er4 = 12.25` (`1tr`) / `11.68` (`avg`) and `s_er16 = 14.99` (`1tr`) / `14.59` (`avg`) — vs `R3`'s `9.49 / 8.96` (`4×4`) and `12.37 / 11.77` (`16×16`).
     - **New averaged latent spatial alignment highs:** `residual_patch_cos_4x4 = 0.0600` (vs `0.0567 R3`, `0.0560 R1`), `residual_localization_2way = 0.6308` (vs `0.6304 R3`), and `global_effective_rank = 25.60` (vs `25.12 R3`).
   - **Strongest Stage 6 promotion-gate pass count in the averaged 512-image cohort (`s66_joint_lora`: `11 / 12` gates passed!):**
     - Progressed monotonically across every decoded metric from `r3_pca_init → s66_frozen_ubm → s66_joint_lora` (`averaged`):
       - `pixel_pearson_r`: `0.1343 → 0.1718 → 0.1862` (beats `R2 0.1853`)
       - `pixel_residual_pearson_r`: `+0.0549 → +0.0810 → +0.0948` (`+0.0190` over `R2`, CI `[+0.0041, +0.0334]`; `+0.0138` over `s66_frozen_ubm`, CI `[+0.0061, +0.0214]`)
       - `edge_4x4_residual_cos`: `+0.0717 → +0.0810 → +0.1092` (completely fixed `R3`'s negative `-0.0126`, `Δ = +0.1218` `[+0.0971, +0.1474]`; `2.5×` `R2`'s `+0.0445`)
       - `ConvNeXt cos`: `0.3300 → 0.3314 → 0.3421` (`+0.0107` over `s66_frozen_ubm`, CI `[+0.0054, +0.0162]`; beats `R3 0.3379`)
       - `ConvNeXt 2-way`: `0.5185 → 0.5234 → 0.5268` (strictly above chance, CI `[+0.0011, +0.0516]`; beats `R3 0.5208`, `shuffled 0.4945`, `random 0.5000`, and `global_only 0.5043` with `Δ = +0.0225` CI `[+0.0084, +0.0380]`).
     - In `averaged`, `s66_joint_lora` passed **11 / 12** Stage 6.4 gates (exceeding `R1-Norm 10/12`, `R3-Norm 9/12`, and `s66_frozen_ubm 7/12`), missing only `convnext_2way_beats_wrong_pos` (`0.5268` vs `0.5230`, `Δ = +0.0038`, CI `[-0.0103, +0.0182]`).
   - **Why promotion failed:**
     - Single-trial (`first_trial`) ConvNeXt 2-way remained statistically indistinguishable from chance (`0.5160`, CI `[-0.0101, +0.0415]`, `6 / 12` gates passed) and native global latent 2-way dipped under the 256-D PCA projection (`0.8215 R3 → 0.8013 R3-PCA0 → 0.7892 s66_joint_lora` avg).
     - Neither Phase 1 (`0.6253`) nor Phase 2 (`0.6275`) beat pre-training incumbent `r3_norm` (`0.6471`) on `dev_select_256`.
     - Visual inspection across 76 stimuli confirms sharper contrast and cleaner silhouette polarity than `R3` and dramatically fewer woven artifacts than `R1-Norm`, **but objects remain visually unrecognizable**.

---

## 2. Provenance, Integrity & Checkpoint Receipts

| Check / Artifact | Verified Value / SHA-256 |
|---|---|
| Hardware | RTX 4090 pod `rskx420o559clp` (`24 GB` VRAM, FP32, `TF32=False`) |
| Authoritative official-test exclusion | `200` `stim-test*` IDs in `stimuli.tsv` (`9669cd5e...`), `0` trials in `dev.jsonl` (`a13ca3cb...`), `0` overlap across all `14,415` dev unique images (`official_test_untouched=true`) |
| Disjoint split content hashes | Zero image-ID & zero JPEG SHA-256 overlap: `train_fit=9,150`, `dev_select=1,144`, `dev_calib=1,144`, `dev_eval_union=2,977` |
| Preprocessed 63-ch, 500 ms EEG cache | `neuro_cache_sha256 = d85d82b80aea3fa0c305e8d29db9ead601562f973b28a0c54d7c8b23caeb94c2` |
| Frozen `RecoveryRAE("large")` | `rev=de59cdf32cc515014081afcfc3ec24d82605b7fb`, weights `0f4e8338d9950261...`, state SHA-256 `9ab871df115533ea...` **bit-identical** at init, post-train, and end (`rae_frozen_verified=true`) |
| Source `A0` UBM LoRA (`r=8`, `wq/wk/wv/wo`) | Backbone identity `8ec827fa2a5f97d3...`; init LoRA params `589,824` (`96` tensors, SHA `336b4bae...`); live vs cached FP16 token cosine **`0.99999998`** |
| Frozen non-LoRA UBM + semantic readout | Non-LoRA backbone `85,371,520` params (`130` tensors, SHA `b3321845...`); semantic readout `3,150,592` params (`7` tensors, SHA `3a942ba5...`) — **bit-identical** pre- and post-training |
| Incumbent checkpoints | `R1`: `37d11dd1...` \| `R2`: `b1f79394...` \| `R3` (Ep 2 init): `3b7a0f945af103d86d2356232023c0df95a7583e27a471106733786b00dede98` |
| PCA-256 basis buffer (`train_fit` unique only) | `shape=[1024, 256]`, `U=9,150`, `2,342,400` patches, `cum_var=53.16%`, `max_gram_err=8.26e-09`, buffer SHA `5b45fdda0850d75b...`, `train_fit_ids` SHA `dac681a4...`, `y_mean` SHA `6fe62b9e...` |
| Pre-training projection equivalence (`n=16`) | **PASSED**: `max_abs_err = 1.67e-06`, `mean_abs_err = 4.72e-08`, `rel_l2_err = 6.93e-07`, `subspace_max_leak = 1.31e-06` (`trainable_params = 6,742,528`, `coeff_proj = 65,792`) |
| Pre-training gradient-flow check (`Li`-only) | **PASSED**: Readout `61 / 61` nonzero (`grad_norm = 1.9612`); UBM LoRA `96 / 96` nonzero (`grad_norm = 1.9806`); latent probe `grad_norm`: readout `30.662`, LoRA `33.082` |
| Normalization buffers (`train_fit`, `U=9,150`) | `ref_g = 0.478645`, `ref_s = 0.861518`, `scale = 0.75` (`0.75*ref_g = 0.358983`, `0.75*ref_s = 0.646138`), average-before-normalization |
| **Checkpoint receipt: `pca_init.safetensors`** | `/workspace/things-eeg2/stage6_6_basis_lora/s66_run/pca_init.safetensors` (`29 MB`, SHA `156531b1853d1fcfb67f6fe63edfea2bdc046ab7494815ecc8663541039b9034`) |
| **Checkpoint receipt: `best_frozen_ubm`** | `/workspace/things-eeg2/stage6_6_basis_lora/s66_run/best_frozen_ubm/readout.safetensors` (`Ep 1`, `29 MB`, SHA `35f13b76537477cca2a1fa391bad392f7efde43d2e8769db98c0793366483523`) |
| **Checkpoint receipt: `best_joint_lora` readout** | `/workspace/things-eeg2/stage6_6_basis_lora/s66_run/best_joint_lora/readout.safetensors` (`Ep 6`, `29 MB`, SHA `f13bb72985b2742a31e674fdf02825b7054d557429a83564a2d02a631933be82`) |
| **Checkpoint receipt: `best_joint_lora` UBM LoRA** | `/workspace/things-eeg2/stage6_6_basis_lora/s66_run/best_joint_lora/lora_adapter/adapter_model.safetensors` (`2.3 MB`, SHA `3322df85346645cbb967af62d897b6676399b72425305afc14a6375741030a52`; `adapter_config.json` SHA `1b24a94491eef2a3...`; reload param SHA `d7439c608511f2a1...`, `reload_verified=true`) |
| Complete local regression suite | **`251 passed, 0 failed`** (`PYTHONPATH=. .venv-ubm/bin/pytest -q`) |

---

## 3. Microbatch Benchmark, Pre-Training Selection & Sequential Training Curve

### 3.1 Decoder Microbatch Benchmark (Live UBM LoRA Active, `eff_bs = 8`, RTX 4090)

| Microbatch | Grad Accum | Safe / OOM | Peak Alloc (MB) | Peak Reserved (MB) | `eff8` Step (ms) | Readout / LoRA Grad Norm | Selected |
|---:|---:|:---:|---:|---:|---:|---:|:---:|
| `1` | `8` | Safe / No | `3,859.6` | `3,877.6` | `755.2` | `2.05 / 2.38` | |
| `2` | `4` | Safe / No | `4,246.6` | `4,295.0` | `393.1` | `2.10 / 2.36` | |
| `4` | `2` | Safe / No | `5,011.0` | `5,295.3` | `833.0` | `2.41 / 3.14` | |
| **`8`** | **`1`** | **Safe / No** | **`6,537.6`** | **`6,958.4`** | **`700.2`** | **`2.36 / 2.98`** | **YES** |

### 3.2 Section 4 Pre-Training Reevaluation (`dev_select_256`, `ConvNeXt_2way + pixel_residual_pearson_r`)

Removing `edge_4x4_residual_cos` from checkpoint selection immediately corrected the Stage 6.5 ranking inversion (where dark woven rings gave `r1_norm` #1):

| Pre-Training Model | `1tr` `c2w` | `1tr` `res_r` | `1tr` `edge4` *(diag)* | `avg` `c2w` | `avg` `res_r` | `avg` `edge4` *(diag)* | **`sel_256` Score** | Role |
|---|---:|---:|---:|---:|---:|---:|---:|:---|
| `r1_norm` (S6.2) | `0.5334` | `+0.0485` | `+0.1373` | `0.5313` | `+0.0599` | `+0.1934` | `0.5866` | incumbent (demoted to last) |
| `r3_pca_init` (S6.6 Ep 0) | `0.5217` | `+0.0633` | `+0.0328` | `0.5281` | `+0.0804` | `+0.0723` | `0.5967` | PCA-projected init |
| `r2_norm` (S6.4) | `0.5278` | `+0.0890` | `+0.0313` | `0.5277` | `+0.0973` | `+0.0670` | `0.6209` | incumbent |
| **`r3_norm` (S6.5 Ep 2)** | `0.5235` | **`+0.1124`** | `-0.0121` | `0.5309` | **`+0.1273`** | `+0.0038` | **`0.6471`** | **best pre-training eligible** |

### 3.3 Sequential 2-Phase Training Curve (AdamW, `wd=0.05`, clip `1.0`, `ro_lr=3e-5`, `lora_lr=1e-5`, `9,150` unique imgs/ep)

| Ep | Phase | `ro_lr` / `lo_lr` | Train `L_lat` (`Lg / Ls / Lcg / Lcs`) | Train `L_dec` (`Li`) | Grad Norm (`ro` / `lora` lat; `ro` / `lora` dec) | `dev_select` `L_lat` | **`sel_256`** | `1tr` (`c2w / rr / e4`) | `avg` (`c2w / rr / e4`) | Trial Cov. | VRAM / GPU | Status |
|---:|---|---|---:|---:|---|---:|---:|---|---|---:|---:|:---|
| **1** | `frozen_ubm` | `3.00e-5 / 0` | `5.500` (`0.718/0.915/1.368/2.500`) | `1.723` (`0.1916`) | `9.09/0`; `1.68/0` | `5.190` | **`0.6253`** | `0.5228/+0.0829/+0.0463` | **`0.5400`**`/+0.1048/+0.0873` | `45.7%` | `6,258 MB / 84.5%` | **BEST PHASE 1** (`255.6s`) |
| 2 | `frozen_ubm` | `2.91e-5 / 0` | `5.437` (`0.713/0.911/1.373/2.439`) | `1.713` (`0.1888`) | `9.39/0`; `1.69/0` | `5.194` | `0.6216` | `0.5208/+0.0833/+0.0511` | `0.5338/+0.1054/+0.1000` | `82.8%` | `6,258 MB / 76.5%` | phase 1 end (`258.2s`) |
| 3 | `joint_lora` (`j1`) | `2.67e-5 / 1.00e-5` | `5.534` (`0.720/0.910/1.485/2.420`) | `1.723` (`0.1921`) | `10.50/13.03`; `1.81/2.08` | `5.211` | `0.6131` | `0.5166/+0.0775/+0.0449` | `0.5331/+0.0989/+0.0843` | `97.7%` | `6,603 MB / 87.8%` | `no_imp_j=1/4` (`301.5s`) |
| 4 | `joint_lora` (`j2`) | `2.29e-5 / 9.53e-6` | `5.337` (`0.708/0.906/1.368/2.356`) | `1.706` (`0.1907`) | `10.30/12.64`; `1.80/2.02` | `5.232` | `0.6273` | `0.5236/+0.0862/+0.0609` | `0.5331/+0.1118/+0.1007` | `100.0%` | `6,603 MB / 71.5%` | `no_imp_j=2/4` (`311.8s`) |
| 5 | `joint_lora` (`j3`) | `1.82e-5 / 8.21e-6` | `5.185` (`0.698/0.902/1.289/2.297`) | `1.693` (`0.1897`) | `10.03/12.03`; `1.79/1.99` | `5.210` | `0.6234` | `0.5278/+0.0821/+0.0668` | `0.5327/+0.1042/+0.1026` | `100.0%` | `6,603 MB / 68.4%` | `no_imp_j=3/4` (`317.6s`) |
| **6** | `joint_lora` (`j4`) | `1.33e-5 / 6.31e-6` | `5.190` (`0.699/0.902/1.304/2.286`) | `1.693` (`0.1902`) | `10.34/12.37`; `1.83/2.03` | `5.225` | **`0.6275`** | **`0.5288/+0.0867/+0.0802`** | `0.5321/+0.1074/`**`+0.1137`** | `100.0%` | `6,603 MB / 82.5%` | **BEST PHASE 2 / EARLY STOP** (`301.0s`) |

Full telemetry: `docs/assets/stage6_6/curve.json`, `docs/assets/stage6_6/complete.json`.

---

## 4. Section 5 — Final Verification (Full Latent Galleries & Fixed 512-Image Cohort)

### 4.1 Full-Gallery Native DINO Latent Evaluation (`val_holdout` 2,925 / `val_multirep` 2,977)

| Model | Split (Gallery) | Global 2-Way | Med. Rank | MRR | Top-1 / Top-5 / Top-10 | Global Cos | **Global Eff. Rank (PR)** | Patch Cos (`16×16` / `4×4`) | **Loc 2-Way** | **Spatial Eff. Rank `4×4` (`16×16`)** | Spatial RMS Ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `r1_raw` | `val_holdout` (`1tr`, 2,925) | `0.7156` | `601.0` | `0.0134` | `0.31% / 1.44% / 2.63%` | `0.0946` | `7.91` (`4.58`) | `0.0238 / 0.0423` | `0.5951` | `6.86` (`8.27`) | `3.39%` |
| `r1_norm` | `val_holdout` (`1tr`, 2,925) | `0.7156` | `601.0` | `0.0134` | `0.31% / 1.44% / 2.63%` | `0.0946` | `9.90` (`5.70`) | `0.0238 / 0.0423` | `0.5951` | `7.80` (`9.53`) | `75.61%` |
| `r2_norm` | `val_holdout` (`1tr`, 2,925) | **`0.7291`** | **`548.0`** | `0.0147` | `0.31% / 1.50% / 2.60%` | `0.0831` | **`36.94`** (`16.88`) | `0.0203 / 0.0394` | `0.5897` | `10.47` (`13.76`) | `75.61%` |
| `r3_norm` | `val_holdout` (`1tr`, 2,925) | `0.7169` | `580.0` | **`0.0150`** | **`0.38%`** `/ 1.47% / 2.56%` | `0.0854` | `36.73` (`17.28`) | `0.0212 / 0.0413` | `0.5936` | `9.49` (`12.37`) | `75.61%` |
| `r3_pca_init` | `val_holdout` (`1tr`, 2,925) | `0.7016` | `658.0` | `0.0116` | `0.14% / 1.26% / 2.19%` | `0.0663` | `31.05` (`15.77`) | `0.0214 / 0.0408` | `0.5885` | `7.38` (`9.18`) | `75.61%` |
| `s66_frozen_ubm` | `val_holdout` (`1tr`, 2,925) | `0.6956` | `653.0` | `0.0115` | `0.14% / 1.03% / 2.46%` | `0.0636` | `32.47` (`16.92`) | `0.0211 / 0.0405` | `0.5885` | `9.54` (`11.79`) | `75.61%` |
| **`s66_joint_lora`** | `val_holdout` (`1tr`, 2,925) | `0.6901` | `676.0` | `0.0135` | `0.34% / `**`1.54%`**` / 2.29%` | `0.0637` | `34.93` (**`18.28`**) | `0.0216 / 0.0416` | `0.5892` | **`12.25` (`14.99`)** | `75.61%` |
| `r1_raw` | `val_multirep` (`avg`, 2,977) | `0.7859` | `394.0` | `0.0187` | `0.57% / 1.98% / 3.12%` | `0.1275` | `5.92` (`3.50`) | `0.0322 / 0.0560` | `0.6262` | `6.27` (`7.64`) | `2.53%` |
| `r1_norm` | `val_multirep` (`avg`, 2,977) | `0.7859` | `394.0` | `0.0187` | `0.57% / 1.98% / 3.12%` | `0.1275` | `7.22` (`4.19`) | `0.0322 / 0.0560` | `0.6262` | `7.12` (`8.76`) | `75.62%` |
| `r2_norm` | `val_multirep` (`avg`, 2,977) | **`0.8289`** | **`296.0`** | `0.0238` | **`0.64%`** `/ 2.42% / 4.27%` | `0.1259` | `24.02` (`10.04`) | `0.0280 / 0.0531` | `0.6237` | `9.67` (`12.96`) | `75.62%` |
| `r3_norm` | `val_multirep` (`avg`, 2,977) | `0.8215` | `301.0` | **`0.0242`** | `0.60% / `**`2.49% / 5.24%`** | **`0.1348`** | `25.12` (`11.11`) | `0.0297 / 0.0567` | `0.6304` | `8.96` (`11.77`) | `75.62%` |
| `r3_pca_init` | `val_multirep` (`avg`, 2,977) | `0.8013` | `361.0` | `0.0196` | `0.37% / 2.08% / 3.96%` | `0.1047` | `21.96` (`10.33`) | `0.0300 / 0.0560` | `0.6230` | `7.17` (`8.87`) | `75.62%` |
| `s66_frozen_ubm` | `val_multirep` (`avg`, 2,977) | `0.7938` | `375.0` | `0.0188` | `0.37% / 1.85% / 3.73%` | `0.1009` | `24.08` (`12.02`) | `0.0302 / 0.0570` | `0.6266` | `9.07` (`11.37`) | `75.62%` |
| **`s66_joint_lora`** | `val_multirep` (`avg`, 2,977) | `0.7892` | `383.0` | `0.0210` | `0.54% / 2.32% / 3.80%` | `0.1022` | **`25.60` (`12.49`)** | `0.0314 / `**`0.0600`** | **`0.6308`** | **`11.68` (`14.59`)** | `75.62%` |

**Latent takeaway:** Combining the PCA-256 basis, `Lc_spatial` (`4×4` InfoNCE), and reconstruction-specific UBM LoRA expanded spatial effective rank to **new all-time Stage 6 highs** (`12.25 / 11.68` at `4×4`, `14.99 / 14.59` at `16×16` — `+29–30%` over `R3` and `+65–66%` over `R3-PCA0`) and pushed averaged `4×4` patch cosine (`0.0600`) and localization 2-way (`0.6308`) to new highs. The explicit tradeoff is a `2.0–3.2 pt` drop in native global 2-way retrieval caused primarily by projecting the global vector into the 256-D residual-patch PCA subspace (`R3 0.8215 → R3-PCA0 0.8013 → s66_joint_lora 0.7892`), since the residual PCA basis explains `52.3%` of global variance.

### 4.2 Fixed 512-Image Decoded Cohort — Single-Trial (`first_trial`, `n = 512`)

| Mode | Clip % | Pix `r` | **Pix Res `r`** | SSIM | **Edge `4×4` Res Cos** | Luma `4×4` Res Cos | **ConvNeXt Cos** | **ConvNeXt 2-Way (vs 0.50 CI)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | `0.77%` | `0.8756` | `+0.8720` | `0.5571` | `+0.9677` | `+0.9895` | `0.9296` | `1.0000` (`[+0.500, +0.500]`) |
| `train_mean` | `0.00%` | `0.1821` | `0.0000` | `0.3928` | `0.0000` | `0.0000` | `0.3277` | `0.5000` |
| `r1_raw` (S6.2) | `0.00%` | `0.1784` | `+0.0116` | `0.3935` | `+0.0712` | `+0.0456` | `0.3339` | `0.5020` (`[-0.024, +0.028]`) |
| `r1_amp` (S6.3) | `0.06%` | `0.1076` | `+0.0279` | `0.3423` | `-0.2197` | `+0.0509` | `0.3465` | `0.5111` (`[-0.014, +0.036]`) |
| `r1_norm` (S6.2) | `0.10%` | `0.0540` | `+0.0298` | `0.2901` | **`+0.1664`** | `+0.0743` | `0.2914` | `0.5306` (`[+0.005, +0.057]`) |
| `r2_norm` (S6.4) | `0.00%` | `0.1707` | `+0.0606` | `0.3771` | `+0.0655` | `+0.0395` | **`0.3402`** | **`0.5312`** (`[+0.005, +0.056]`) |
| **`r3_norm` (S6.5)** | **`0.00%`** | **`0.1948`** | **`+0.0860`** | **`0.4025`** | `+0.0083` | **`+0.0808`** | `0.3344` | `0.5227` (`[-0.004, +0.049]`) |
| `r3_pca_init` (S6.6 Ep 0) | `0.00%` | `0.1095` | `+0.0319` | `0.3494` | `+0.0554` | `+0.0238` | `0.3237` | `0.5241` (`[-0.002, +0.049]`) |
| `s66_frozen_ubm` (Ep 1) | `0.00%` | `0.1471` | `+0.0553` | `0.3590` | `+0.0636` | `+0.0367` | `0.3257` | `0.5208` (`[-0.005, +0.045]`) |
| **`s66_joint_lora` (Ep 6)** | **`0.00%`** | `0.1663` | `+0.0699` | `0.3668` | `+0.0860` | `+0.0673` | `0.3332` | `0.5160` (`[-0.010, +0.042]`) |
| `frozen_shuffled_norm` | `0.00%` | `0.1296` | `+0.0330` | `0.3408` | `-0.0496` | `+0.0018` | `0.3214` | `0.5101` (`[-0.014, +0.035]`) |
| `frozen_random_norm` | `0.00%` | `0.1446` | `+0.0391` | `0.3619` | `-0.0175` | `+0.0181` | `0.3174` | `0.4941` (`[-0.031, +0.020]`) |
| `frozen_wrong_position_norm` | `0.00%` | `0.1173` | `+0.0375` | `0.2971` | `+0.0438` | `+0.0407` | `0.3244` | `0.5203` (`[-0.003, +0.046]`) |
| `frozen_global_only_norm` | `0.00%` | `0.1342` | `+0.0181` | `0.3747` | `-0.0471` | `+0.0305` | `0.3485` | `0.5049` (`[-0.020, +0.030]`) |
| `lora_shuffled_norm` | `0.00%` | `0.1426` | `+0.0333` | `0.3460` | `-0.0305` | `-0.0090` | `0.3309` | `0.5072` (`[-0.019, +0.034]`) |
| `lora_random_norm` | `0.00%` | `0.1455` | `+0.0409` | `0.3683` | `+0.0683` | `+0.0203` | `0.3268` | `0.5015` (`[-0.022, +0.026]`) |
| `lora_wrong_position_norm` | `0.00%` | `0.1293` | `+0.0410` | `0.3058` | `+0.0233` | `+0.0398` | `0.3155` | `0.5190` (`[-0.007, +0.043]`) |
| `lora_global_only_norm` | `0.00%` | `0.1341` | `+0.0135` | `0.3748` | `-0.0350` | `+0.0342` | `0.3475` | `0.5007` (`[-0.026, +0.025]`) |

### 4.3 Fixed 512-Image Decoded Cohort — Multi-Rep Averaged (`averaged`, `n = 512`)

| Mode | Clip % | Pix `r` | **Pix Res `r`** | SSIM | **Edge `4×4` Res Cos** | Luma `4×4` Res Cos | **ConvNeXt Cos** | **ConvNeXt 2-Way (vs 0.50 CI)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | `0.77%` | `0.8756` | `+0.8720` | `0.5571` | `+0.9677` | `+0.9895` | `0.9296` | `1.0000` (`[+0.500, +0.500]`) |
| `train_mean` | `0.00%` | `0.1821` | `0.0000` | `0.3928` | `0.0000` | `0.0000` | `0.3277` | `0.5000` |
| `r1_raw` (S6.2) | `0.00%` | `0.1802` | `+0.0167` | `0.3956` | `+0.0960` | `+0.0386` | `0.3331` | `0.5015` (`[-0.023, +0.026]`) |
| `r1_amp` (S6.3) | `0.01%` | `0.0694` | `+0.0374` | `0.3363` | `+0.1942` | `+0.0626` | `0.2993` | `0.5113` (`[-0.014, +0.037]`) |
| `r1_norm` (S6.2) | `0.10%` | `0.0645` | `+0.0378` | `0.3108` | **`+0.2134`** | `+0.0733` | `0.2965` | **`0.5322`** (`[+0.006, +0.058]`) |
| `r2_norm` (S6.4) | `0.00%` | `0.1853` | `+0.0758` | `0.3950` | `+0.0445` | `+0.0091` | **`0.3443`** | `0.5285` (`[+0.003, +0.054]`) |
| `r3_norm` (S6.5) | `0.00%` | **`0.2069`** | **`+0.1105`** | **`0.4095`** | `-0.0126` | **`+0.0913`** | `0.3379` | `0.5208` (`[-0.003, +0.045]`) |
| `r3_pca_init` (S6.6 Ep 0) | `0.00%` | `0.1343` | `+0.0549` | `0.3681` | `+0.0717` | `+0.0383` | `0.3300` | `0.5185` (`[-0.006, +0.044]`) |
| `s66_frozen_ubm` (Ep 1) | `0.00%` | `0.1718` | `+0.0810` | `0.3760` | `+0.0810` | `+0.0657` | `0.3314` | `0.5234` (`[-0.002, +0.049]`) |
| **`s66_joint_lora` (Ep 6)** | **`0.00%`** | `0.1862` | `+0.0948` | `0.3835` | `+0.1092` | `+0.0784` | `0.3421` | `0.5268` (`[+0.001, +0.052]`) |
| `frozen_shuffled_norm` | `0.00%` | `0.1359` | `+0.0321` | `0.3512` | `-0.0816` | `+0.0005` | `0.3240` | `0.4947` (`[-0.030, +0.019]`) |
| `frozen_random_norm` | `0.00%` | `0.1547` | `+0.0417` | `0.3768` | `+0.0390` | `+0.0156` | `0.3254` | `0.5010` (`[-0.025, +0.025]`) |
| `frozen_wrong_position_norm` | `0.00%` | `0.1286` | `+0.0461` | `0.3141` | `+0.0445` | `+0.0413` | `0.3301` | `0.5291` (`[+0.003, +0.055]`) |
| `frozen_global_only_norm` | `0.00%` | `0.1341` | `+0.0314` | `0.3795` | `-0.0805` | `+0.0376` | `0.3531` | `0.5096` (`[-0.017, +0.035]`) |
| `lora_shuffled_norm` | `0.00%` | `0.1454` | `+0.0336` | `0.3585` | `-0.0681` | `-0.0143` | `0.3334` | `0.4945` (`[-0.030, +0.018]`) |
| `lora_random_norm` | `0.00%` | `0.1646` | `+0.0535` | `0.3844` | `+0.0760` | `+0.0245` | `0.3311` | `0.5000` (`[-0.026, +0.024]`) |
| `lora_wrong_position_norm` | `0.00%` | `0.1367` | `+0.0516` | `0.3231` | `-0.0010` | `+0.0387` | `0.3227` | `0.5230` (`[-0.002, +0.049]`) |
| `lora_global_only_norm` | `0.00%` | `0.1318` | `+0.0233` | `0.3794` | `-0.0712` | `+0.0365` | `0.3510` | `0.5043` (`[-0.020, +0.029]`) |

### 4.4 Paired 2,000-Draw Bootstrap 95% CIs & Stage 6.4 Promotion Gate Audit

| Comparison | Regime | `pixel_residual_pearson_r` `Δ` [95% CI] | `edge_4x4_residual_cos` `Δ` [95% CI] | `convnext_cos` `Δ` [95% CI] | `convnext_2way` `Δ` [95% CI] |
|---|---|---:|---:|---:|---:|
| `lora - pca_init` | `first_trial` | **`+0.0380`** `[+0.0238, +0.0516]` | **`+0.0306`** `[+0.0132, +0.0471]` | **`+0.0095`** `[+0.0025, +0.0165]` | `-0.0080` `[-0.0186, +0.0030]` |
| `lora - pca_init` | `averaged` | **`+0.0398`** `[+0.0258, +0.0531]` | **`+0.0375`** `[+0.0208, +0.0546]` | **`+0.0120`** `[+0.0057, +0.0184]` | `+0.0082` `[-0.0018, +0.0178]` |
| **`lora - frozen`** | `first_trial` | **`+0.0146`** `[+0.0067, +0.0219]` | **`+0.0224`** `[+0.0112, +0.0345]` | **`+0.0075`** `[+0.0017, +0.0135]` | `-0.0047` `[-0.0133, +0.0038]` |
| **`lora - frozen`** | `averaged` | **`+0.0138`** `[+0.0061, +0.0214]` | **`+0.0283`** `[+0.0160, +0.0411]` | **`+0.0107`** `[+0.0054, +0.0162]` | `+0.0034` `[-0.0058, +0.0122]` |
| `lora - r2_norm` | `averaged` | **`+0.0190`** `[+0.0041, +0.0334]` | **`+0.0647`** `[+0.0371, +0.0942]` | `-0.0022` `[-0.0089, +0.0046]` | `-0.0017` `[-0.0132, +0.0095]` |
| `lora - r3_norm` | `averaged` | `-0.0157` `[-0.0262, -0.0053]` | **`+0.1218`** `[+0.0971, +0.1474]` | `+0.0042` `[-0.0022, +0.0109]` | `+0.0059` `[-0.0047, +0.0164]` |
| `lora - r1_raw` | `averaged` | **`+0.0781`** `[+0.0602, +0.0964]` | `+0.0132` `[-0.0210, +0.0459]` | **`+0.0090`** `[+0.0023, +0.0158]` | **`+0.0253`** `[+0.0081, +0.0410]` |
| **`lora - global_only`** | `first_trial` | **`+0.0564`** `[+0.0358, +0.0784]` | **`+0.1210`** `[+0.0786, +0.1630]` | `-0.0143` `[-0.0221, -0.0069]` | `+0.0153` `[-0.0005, +0.0315]` |
| **`lora - global_only`** | `averaged` | **`+0.0715`** `[+0.0508, +0.0926]` | **`+0.1804`** `[+0.1399, +0.2171]` | `-0.0089` `[-0.0158, -0.0018]` | **`+0.0225`** `[+0.0084, +0.0380]` |
| `lora - shuffled` | `averaged` | **`+0.0612`** `[+0.0385, +0.0831]` | **`+0.1773`** `[+0.1342, +0.2218]` | **`+0.0087`** `[+0.0009, +0.0164]` | **`+0.0323`** `[+0.0184, +0.0451]` |
| `lora - random` | `averaged` | **`+0.0412`** `[+0.0192, +0.0630]` | `+0.0332` `[-0.0148, +0.0822]` | **`+0.0110`** `[+0.0031, +0.0188]` | **`+0.0268`** `[+0.0137, +0.0396]` |
| `lora - wrong_pos` | `first_trial` | **`+0.0289`** `[+0.0144, +0.0448]` | **`+0.0626`** `[+0.0219, +0.1047]` | **`+0.0177`** `[+0.0084, +0.0275]` | `-0.0030` `[-0.0195, +0.0151]` |
| `lora - wrong_pos` | `averaged` | **`+0.0432`** `[+0.0266, +0.0604]` | **`+0.1102`** `[+0.0710, +0.1488]` | **`+0.0194`** `[+0.0104, +0.0276]` | `+0.0038` `[-0.0103, +0.0182]` |

**Preserved Stage 6.4 promotion gates (`12` checks per regime):**
- **`s66_frozen_ubm`:**
  - `first_trial`: **6 / 12** (`DO NOT PROMOTE`; failed `convnext_2way_above_chance`, `convnext_2way_beats_shuffled`, `convnext_2way_beats_wrong_pos`, `convnext_cos_beats_shuffled`, `convnext_cos_beats_wrong_pos`, `spatial_res_beats_random`).
  - `averaged`: **7 / 12** (`DO NOT PROMOTE`; failed `convnext_2way_above_chance`, `convnext_2way_beats_wrong_pos`, `convnext_cos_beats_shuffled`, `convnext_cos_beats_random`, `convnext_cos_beats_wrong_pos`).
- **`s66_joint_lora`:**
  - `first_trial`: **6 / 12** (`DO NOT PROMOTE`; passed all 5 spatial residual gates + `convnext_cos_beats_wrong_pos`; failed `convnext_2way_above_chance`, `convnext_2way_beats_shuffled`, `convnext_2way_beats_random`, `convnext_2way_beats_wrong_pos`, `convnext_cos_beats_shuffled`, `convnext_cos_beats_random`).
  - **`averaged`: 11 / 12 (`DO NOT PROMOTE` — strongest Stage 6 gate pass count to date!)** Passed `convnext_2way_above_chance`, `convnext_2way_beats_shuffled`, `convnext_2way_beats_random`, `convnext_cos_beats_shuffled`, `convnext_cos_beats_random`, `convnext_cos_beats_wrong_pos`, and all 5 spatial residual gates; failed **only** `convnext_2way_beats_wrong_pos` (`Δ = +0.0038`, CI `[-0.0103, +0.0182]`).

---

## 5. Visual Inspection of Actual Decoded Images

Committed comparison grids (`docs/assets/stage6_6/grids/`) and per-image 512-image CSVs (`docs/assets/stage6_6/per_image_512_{first_trial,averaged}.csv`):
- **Historical 12-image cohort (12 columns: Original, Oracle, R1-Norm, R2, R3, R3-PCA0, S6.6-Frz, S6.6-LoRA, GlobalOnly, Shuffled, Random, WrongPos):**
  - `docs/assets/stage6_6/grids/cohort12_averaged_preview.jpg`
  - `docs/assets/stage6_6/grids/cohort12_first_trial_preview.jpg`
- **64 additional validation images (Original, Oracle, R3, R3-PCA0, S6.6-Frz, S6.6-LoRA):**
  - `docs/assets/stage6_6/grids/extra64_averaged_p1_preview.jpg`, `extra64_averaged_p2_preview.jpg`
  - `docs/assets/stage6_6/grids/extra64_first_trial_p1_preview.jpg`, `extra64_first_trial_p2_preview.jpg`

**Direct visual findings across all 76 inspected stimuli:**
1. **`GlobalOnly` proves spatial residuals drive all visual structure:** Every `GlobalOnly` prediction is a flat, uniform grey/tan textured tile (`res_r = +0.0233`, `edge4 = -0.0712`, `conv_2way = 0.5043`), confirming that removing `s` destroys both layout and semantic discriminability.
2. **Reduced `0.5 * Li` + PCA-256 basis + LoRA breaks `R3`'s over-smoothing:** Whereas `R3` collapses to faint washed-out low-frequency clouds (`edge4 = -0.0126`), `R3-PCA0 → S6.6-Frz → S6.6-LoRA` progressively removes `R3-PCA0`'s border ringing while restoring markedly stronger foreground/background contrast, silhouette geometry, and chromatic polarity (visible on `stim-train03195`, `stim-train04373`, `stim-train03698`, `stim-train06213`, `stim-train00321`, `stim-train02873`, and high-contrast objects in `extra64`) without `R1-Norm`'s dark scaly mesh artifacts.
3. **Objects remain visually unrecognizable:** Despite achieving the highest spatial effective rank (`12.25 / 11.68`), highest `4×4` latent patch cosine (`0.0600`), and `11 / 12` averaged promotion gates, **no stimulus is visually recognizable** as a concrete object in either single-trial or averaged regimes.

---

## 6. Synthesis: What Stage 6.6 Proved & Remaining Bottleneck

1. **Both Stage 6.6 interventions worked causally and cleanly:**
   - Unfreezing the existing rank-8 UBM LoRA (`589,824` params) with live 63-ch EEG inputs produced **statistically significant paired improvements over the frozen-UBM PCA readout (`lora - frozen`) in BOTH regimes** on `pixel_residual_pearson_r` (`+0.0146 / +0.0138`), `edge_4x4_residual_cos` (`+0.0224 / +0.0283`), and `ConvNeXt cos` (`+0.0075 / +0.0107`), while expanding spatial effective rank by **`+29%`** (`9.54 → 12.25` 1tr, `9.07 → 11.68` avg) and raising averaged promotion gates from **`7 / 12 → 11 / 12`**.
   - Reducing `Li` from `2.0 → 0.5` and adding `Lc_spatial` (`4×4` InfoNCE) eliminated `R3`'s negative edge collapse (`-0.0126 → +0.1092`) without reintroducing `R1-Norm`'s clipping or mesh artifacts.
2. **Two clear residual limits prevented promotion:**
   - **Single-subject (`sub-01`) EEG SNR ceiling:** Even with live UBM LoRA and 100% trial coverage (`20,010` trials), `dev_select` latent loss still drifted upward across epochs (`5.190 → 5.225`), and native `16×16` patch cosine peaked at `0.0216` (`1tr`) / `0.0314` (`avg`). Spatial effective rank grew from `9.0 → 11.7` (`4×4`) / `14.6` (`16×16`), still only `~5.7%` of the 256-D PCA capacity.
   - **Global-vs-spatial basis mismatch:** Projecting the global component `g` through the residual-patch PCA basis cost `2.0–3.2 pts` of native global 2-way retrieval (`0.8215 → 0.7892` avg) and kept `wrong_position` close to the full model on ConvNeXt 2-way (`0.5268` vs `0.5230`), since `wrong_position` retains `g` while scrambling `s`. Separating a dedicated global projection from the spatial residual PCA basis — alongside multi-subject THINGS-EEG2 (`sub-01..sub-10`) data to overcome single-subject overfitting — is the clear next engineering lever if continuing beyond Stage 6.6.
