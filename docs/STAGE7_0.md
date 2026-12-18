# Stage 7.0 — Multi-Layer UBM × DINOv2 Predictability Audit, Subspace Geometry & Frozen Continuation Diagnostics

**Branch:** `dev/ubm-minimal`  
**Code Commit:** `3aec613` (`scripts/stage7_0_predictability_audit.py` + `tests/test_stage7_0_predictability_audit.py`, `21/21` Stage 7 tests passing)  
**Hardware / Runtime:** 1× NVIDIA L4 (`EUR-IS-1`, `$0.69/hr`, Runpod pod `5yf6pk460ev8p9`, **stopped cleanly (`EXITED`)** after verifying full persistence on network volume `jbezk2z5k3` mounted at `/workspace`); total Stage 7.0 audit runtime `19,202.5 s` (`5.33 hr`).  
**Official Automated Decision:** `recommended_stage7_1_mode = "intermediate_aux_supervision_with_native_decoder"` (`auto_launch_stage7_1 = false`; Stage 7.1 **not** launched).

---

## Executive Summary

Stage 7.0 isolated four previously entangled bottlenecks in the EEG → DINOv2-Large → Frozen RAE pipeline:

1. **Intermediate-layer EEG predictability is dramatically higher than native `L24`:** Across all nine training subjects (`sub-01..sub-09`, `dev_calib`), `L04` outperforms `L24` by **3.81×** on global centered cosine (`0.3086` vs `0.0809`), **2.68×** on `4×4` spatial cosine (`0.0672` vs `0.0251`), **2.72×** on matched-minus-shuffled spatial cosine (`0.0693` vs `0.0255`), and **+5.47 pp** on 2-way retrieval (`74.92%` vs `69.45%`), while global variance-weighted $R^2$ flips from **`-0.0034` (`L24`) to `+0.1211` (`L04`)** (positive in `9/9` subjects at `L04` vs `3/9` at `L24`). Only patch localization favors deeper layers (`L16` peaks at `65.87%` on pilot / `L24` beats `L04` by `+1.95 pp` across all 9 subjects: `60.14%` vs `58.19%`).
2. **DINO layers specialize across distinct visual properties:** `L04` peaks on global appearance & coarse `2×2`/`4×4` spatial residual cosine; `L08` peaks on fine `8×8`/`16×16` spatial residual cosine; `L12` peaks on 2-way image retrieval (`78.43%`); `L16` peaks on relative patch localization (`65.87%`); `L20–L24` align with the frozen RAE decoder's input manifold.
3. **Global-to-spatial dominates direct EEG → spatial regression:** At `L04`, predicting `4×4` spatial residuals purely from the EEG-predicted global vector (`0.0931`, localization `61.38%`, $R^2_w = +0.0072$) outperforms direct EEG → spatial ridge (`0.0746`, localization `58.95%`, $R^2_w = -0.0036$) by **+24.8%**, and combining both yields only a modest incremental gain (`0.0970`, `+0.0039`). At `L24`, global-to-spatial beats direct spatial by **+69.6%** (`0.0497` vs `0.0293`, localization `64.79%` vs `61.38%`), and the optimal direct blend weight is **`0.0`** for all 3 pilot subjects.
4. **Direct frozen DINO continuation from coarse intermediate predictions is unviable:** Passing coarse `4×4` OOF-corrupted features through remaining frozen ViT blocks amplifies relative error up to **7.00×** at `L04` (`5.72×` at `L08`, `3.15×` at `L12`, `1.92×` at `L16`), and **even ground-truth global + ground-truth `4×4` spatial averages** drop decoded ConvNeXt 2-way identification from `100.0%` (`exact_gt` / `PCA-512`) to `59.0–65.6%` with severely blurred visual reconstructions. Actual EEG ridge + continuation remains at chance (`49.67–50.28%`, indistinguishable from shuffled EEG `49.59–50.11%`).

---

## 1. Complete UBM × DINO Layer Heatmaps (Pretrained vs Stage 6.7 LoRA)

![Stage 7.0 UBM x DINO Layer Heatmaps](assets/stage7_0/ubm_x_dino_heatmaps.png)

*(Figure shows `dev_select` macro averages across pilot subjects `sub-01, sub-05, sub-08`; tables below report the held-out `dev_calib` macro averages across the same 3 pilot subjects.)*

### 1.1 `pretrained_ubm_v01` (`dev_calib`, 3-Subject Pilot Macro Avg)

| UBM Layer | Metric | DINO L04 | DINO L08 | DINO L12 | DINO L16 | DINO L20 | DINO L24 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **UBM L03** | Global cos | 0.2943 | 0.2797 | 0.2082 | 0.1408 | 0.0884 | 0.0651 |
| | Spatial 4×4 cos | 0.0616 | 0.0597 | 0.0516 | 0.0443 | 0.0276 | 0.0198 |
| | Retrieval 2-way | 74.93% | 74.74% | 75.82% | 74.43% | 70.83% | 67.56% |
| **UBM L06** *(pretrained peak)* | Global cos | **0.3055** | 0.2952 | 0.2271 | 0.1609 | 0.1062 | 0.0795 |
| | Spatial 4×4 cos | **0.0683** | 0.0679 | 0.0618 | 0.0547 | 0.0352 | 0.0251 |
| | Retrieval 2-way | 74.92% | 74.83% | **76.17%** | 75.34% | 72.78% | 69.22% |
| **UBM L09** | Global cos | 0.2937 | 0.2825 | 0.2168 | 0.1517 | 0.0992 | 0.0743 |
| | Spatial 4×4 cos | 0.0649 | 0.0638 | 0.0578 | 0.0511 | 0.0325 | 0.0229 |
| | Retrieval 2-way | 73.75% | 74.01% | 75.38% | 74.46% | 71.97% | 68.56% |
| **UBM L12** | Global cos | 0.2952 | 0.2841 | 0.2200 | 0.1546 | 0.1013 | 0.0763 |
| | Spatial 4×4 cos | 0.0673 | 0.0664 | 0.0600 | 0.0527 | 0.0336 | 0.0238 |
| | Retrieval 2-way | 73.77% | 73.71% | 75.77% | 74.91% | 72.30% | 69.01% |

### 1.2 `stage6_7_ubm_lora` (`dev_calib`, 3-Subject Pilot Macro Avg)

| UBM Layer | Metric | DINO L04 | DINO L08 | DINO L12 | DINO L16 | DINO L20 | DINO L24 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **UBM L03** | Global cos | 0.2957 | 0.2807 | 0.2089 | 0.1411 | 0.0884 | 0.0652 |
| | Spatial 4×4 cos | 0.0619 | 0.0599 | 0.0527 | 0.0445 | 0.0277 | 0.0199 |
| | Retrieval 2-way | 75.08% | 74.85% | 75.88% | 74.46% | 70.81% | 67.59% |
| **UBM L06** | Global cos | 0.3187 | 0.3056 | 0.2393 | 0.1709 | 0.1135 | 0.0857 |
| | Spatial 4×4 cos | 0.0738 | 0.0732 | 0.0664 | 0.0587 | 0.0380 | 0.0271 |
| | Retrieval 2-way | 75.33% | 75.38% | 77.50% | 76.80% | 74.15% | 70.60% |
| **UBM L09** | Global cos | 0.3163 | 0.3030 | 0.2380 | 0.1691 | 0.1131 | 0.0872 |
| | Spatial 4×4 cos | 0.0703 | 0.0713 | 0.0647 | 0.0574 | 0.0373 | 0.0275 |
| | Retrieval 2-way | 75.29% | 75.31% | 77.53% | 76.81% | 73.74% | 70.67% |
| **UBM L12** *(overall winner)* | Global cos | **0.3276** | 0.3119 | 0.2448 | 0.1747 | 0.1177 | 0.0918 |
| | Spatial 4×4 cos | **0.0746** | 0.0740 | 0.0679 | 0.0606 | 0.0398 | 0.0293 |
| | Retrieval 2-way | 76.15% | 76.12% | **78.43%** | 77.61% | 74.52% | 70.80% |

**Backbone takeaway:** Pretrained UBM peaks at mid-depth (`UBM L06`), whereas Stage 6.7 LoRA shifts the optimum cleanly to the final block (`UBM L12`) and improves every metric at every DINO layer (`L04` global `0.3055 → 0.3276`, `L12` retrieval `76.17% → 78.43%`, `L24` global `0.0795 → 0.0918`). Historical `meta_dinov2` L16 reference confirms the same ordering (`stage6_7_ubm_lora UBM L12`: `g_cos = 0.2024`, `ret2w = 79.64%`, `s4 = 0.0602` vs pretrained `UBM L06`: `0.1852 / 77.10% / 0.0546`).

---

## 2. Visual Subspace Comparison: PCA-256/512 vs RRR-128/256 vs PLS-128 (`sub-08`, `dev_calib`)

### 2.1 DINO L04 (`base_rrr_alpha = 10,000`)

| Subspace | Oracle Var $R^2$ | Oracle Cos | Oracle Dec ConvNeXt 2-way | Oracle Pixel Res $r$ | Oracle SSIM | EEG 4×4 Cos | EEG Matched−Shuf | EEG Spatial $R^2_w$ | EEG Loc 2-way |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **PCA-256** | 0.9625 | 0.9803 | 99.70% | 0.8792 | 0.5681 | 0.0929 | 0.0949 | −0.0035 | 60.55% |
| **PCA-512** | **0.9900** | **0.9948** | **100.00%** | 0.8758 | 0.5652 | 0.0923 | 0.0944 | −0.0042 | **60.64%** |
| **RRR-128** | 0.9186 | 0.9568 | 99.13% | 0.8815 | **0.5700** | 0.0944 | 0.0964 | −0.0022 | 60.57% |
| **RRR-256** | 0.9609 | 0.9795 | 99.69% | 0.8797 | 0.5695 | 0.0932 | 0.0952 | −0.0034 | 60.62% |
| **PLS-128** | 0.9152 | 0.9550 | 99.37% | **0.8816** | 0.5697 | **0.0945** | **0.0965** | **−0.0021** | 60.57% |

*(OOF train-fold RRR-128 check at L04: `s4 = 0.0804`, `m−s = 0.0635`, `loc = 59.25%`.)*

### 2.2 DINO L24 (`base_rrr_alpha = 100,000`)

| Subspace | Oracle Var $R^2$ | Oracle Cos | Oracle Dec ConvNeXt 2-way | Oracle Pixel Res $r$ | Oracle SSIM | EEG 4×4 Cos | EEG Matched−Shuf | EEG Spatial $R^2_w$ | EEG Loc 2-way |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **PCA-256** | 0.6153 | 0.7797 | 99.13% | 0.6755 | 0.4426 | 0.0409 | 0.0419 | **+0.0008** | 62.79% |
| **PCA-512** | **0.8291** | **0.9082** | 99.36% | **0.7828** | **0.4898** | 0.0395 | 0.0404 | +0.0005 | 63.62% |
| **RRR-128** | 0.3602 | 0.5958 | 96.25% | 0.5580 | 0.4173 | **0.0451** | **0.0469** | −0.0054 | 63.94% |
| **RRR-256** | 0.5468 | 0.7358 | **99.46%** | 0.6725 | 0.4460 | 0.0413 | 0.0428 | −0.0109 | **64.07%** |
| **PLS-128** | 0.3807 | 0.6121 | 95.74% | 0.5723 | 0.4184 | 0.0449 | 0.0467 | −0.0059 | 63.80% |

*(OOF train-fold RRR-128 check at L24: `s4 = 0.0331`, `m−s = 0.0242`, `R2w = +0.0010`, `loc = 60.41%`.)*

**Subspace takeaway:**
- **At `L04`, `L04` features are naturally low-rank:** Even `128`-dim EEG-aligned subspaces (`RRR-128` / `PLS-128`) retain **91.5–91.9%** of variance and **99.1–99.4%** oracle decoded identification (`px_res_r = 0.8816`), while slightly edging out PCA on EEG spatial cosine (`0.0945` vs `0.0923–0.0929`).
- **At `L24`, PCA-512 vs RRR/PLS reveals a sharp capacity trade-off:** `L24` is much higher intrinsic rank (`PCA-512` captures `82.9%` variance / `0.7828` pixel $r$, whereas `RRR-128` / `PLS-128` capture only `36–38%` variance / `0.558–0.572` pixel $r$ — sacrificing oracle fidelity for a small `+0.0056` EEG cosine bump with *worse* negative $R^2_w = -0.0054$).
- **Implication for Stage 7.1:** Linear `PCA` is **not** the primary bottleneck (`PCA-512` oracle is photorealistic, `100%` ConvNeXt 2-way at `L04–L16` and `99.36%` at `L24`), nor do linear EEG-aligned subspaces (`RRR`/`PLS`) break the spatial ceiling (`+0.002` to `+0.005` only). A learned **image-only global-to-spatial bottleneck** (trained on dense image data to map a compact global/multi-layer visual code directly into native `1024×16×16` `L24` patches) is the decisive experiment to test next.

---

## 3. Raw EEG 50 ms Temporal Predictability Curve (`DINO L04`, `dev_calib`)

![Stage 7.0 DINO Layer, Continuation & Raw EEG Curves](assets/stage7_0/dino_layer_and_continuation_curves.png)

*(Note: Bottom-right panel in the figure plots `sub-01`'s 50 ms curve, whose global peak occurs in `50–100 ms` at `0.2531`; the 3-subject pilot macro average and `sub-05`/`sub-08` peak in `100–150 ms` as tabulated below.)*

**Full-window (`0–500 ms`) Raw EEG Baseline vs Winning UBM (`dev_calib`, 3-Subject Pilot Macro Avg, `DINO L04`):**
- **Raw EEG (`0–500 ms`):** Global cos `0.2967`, Global $R^2_w$ `0.1008`, Retrieval `74.47%`, Spatial `4×4` cos `0.0588` (`m−s = 0.0584`), Localization `57.18%`.
- **Stage 6.7 UBM-LoRA `L12`:** Global cos **`0.3276`** (`+0.0309`), Global $R^2_w$ **`0.1363`** (`+0.0355`), Retrieval **`76.15%`** (`+1.68 pp`), Spatial `4×4` cos **`0.0746`** (`+0.0158`), Localization **`58.95%`** (`+1.77 pp`).

| Post-Stimulus Window | Global Cos | Global $R^2_w$ | Retrieval 2-way | Spatial 4×4 Cos | Matched − Shuffled | Patch Loc 2-way |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0–50 ms` *(pre-cortical chance)* | 0.0061 | −0.0122 | 50.69% | −0.0002 | 0.0020 | 49.88% |
| `50–100 ms` *(V1/V2 rapid onset)* | 0.2262 | +0.0647 | 68.00% | 0.0459 | 0.0484 | 55.74% |
| **`100–150 ms` (PRIMARY PEAK)** | **0.2327** | **+0.0742** | **68.12%** | **0.0512** | **0.0525** | **56.25%** |
| `150–200 ms` | 0.1750 | +0.0327 | 64.76% | 0.0288 | 0.0302 | 53.50% |
| **`200–250 ms` (SECONDARY PEAK)** | **0.1945** | **+0.0414** | **65.84%** | **0.0327** | **0.0331** | **54.03%** |
| `250–300 ms` | 0.1108 | +0.0098 | 59.65% | 0.0214 | 0.0197 | 52.77% |
| `300–350 ms` | 0.1001 | +0.0081 | 58.29% | 0.0143 | 0.0127 | 51.98% |
| `350–400 ms` | 0.0560 | −0.0010 | 54.74% | 0.0032 | 0.0031 | 50.56% |
| `400–450 ms` | 0.0392 | −0.0042 | 53.33% | 0.0022 | 0.0034 | 50.24% |
| `450–500 ms` | 0.0215 | −0.0229 | 51.94% | 0.0021 | −0.0001 | 50.35% |

**Per-subject peak intervals:** `sub-01` peaks at `50–100 ms` (global `0.2531`) and `100–150 ms` (spatial `0.0596`); `sub-05` peaks at `100–150 ms` (global `0.1880`, spatial `0.0319`); `sub-08` peaks at `100–150 ms` (global `0.2596`, spatial `0.0621`). Almost all stimulus-locked spatial and low-level visual signal is concentrated in **`50–250 ms`** (especially `100–150 ms` P1/N1 and `200–250 ms` recurrent P2), falling to near-chance after `350 ms`.

---

## 4. Absolute Global-to-Spatial, Direct Spatial, and Combined Spatial Scores (`dev_calib`)

### 4.1 3-Subject Pilot Macro Average (`sub-01, sub-05, sub-08`, `stage6_7_ubm_lora UBM L12`)

| DINO Layer | Pathway | Spatial 4×4 Cos | Matched − Shuffled | Spatial $R^2_w$ | Patch Loc 2-way | Dev Blend Weight ($w_{\text{direct}}$) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **L04** | Direct EEG → Spatial | 0.0746 | 0.0771 | −0.0036 | 58.95% | — |
| **L04** | EEG → Global → Spatial | **0.0931** | **0.0959** | **+0.0072** | **61.38%** | — |
| **L04** | Combined (Global→Spatial + Direct) | **0.0970** | **0.1000** | **+0.0082** | **61.66%** | `0.2 / 0.4 / 0.2` |
| **L24** | Direct EEG → Spatial | 0.0293 | 0.0296 | −0.0008 | 61.38% | — |
| **L24** | EEG → Global → Spatial | **0.0497** | **0.0493** | **+0.0018** | **64.79%** | — |
| **L24** | Combined (Global→Spatial + Direct) | **0.0497** | **0.0493** | **+0.0018** | **64.79%** | **`0.0 / 0.0 / 0.0`** |

### 4.2 Per-Subject Global-to-Spatial Breakdown (`dev_calib`)

| Layer | Subject | Direct Cos / Loc / $R^2_w$ | Global→Spatial Cos / Loc / $R^2_w$ | Combined Cos / Loc / $R^2_w$ | $w_{\text{direct}}$ |
| :--- | :--- | :--- | :--- | :--- | ---: |
| **L04** | `sub-01` | `0.0731 / 58.79% / −0.0091` | `0.0952 / 61.67% / +0.0084` | `0.0988 / 61.88% / +0.0092` | `0.2` |
| **L04** | `sub-05` | `0.0588 / 57.42% / +0.0026` | `0.0797 / 60.63% / +0.0060` | `0.0831 / 60.87% / +0.0061` | `0.4` |
| **L04** | `sub-08` | `0.0921 / 60.65% / −0.0045` | `0.1045 / 61.84% / +0.0074` | `0.1090 / 62.24% / +0.0093` | `0.2` |
| **L24** | `sub-01` | `0.0277 / 60.86% / −0.0012` | `0.0531 / 65.22% / +0.0021` | `0.0531 / 65.22% / +0.0021` | `0.0` |
| **L24** | `sub-05` | `0.0220 / 59.21% / −0.0015` | `0.0385 / 62.55% / +0.0005` | `0.0385 / 62.55% / +0.0005` | `0.0` |
| **L24** | `sub-08` | `0.0383 / 64.06% / +0.0002` | `0.0576 / 66.61% / +0.0027` | `0.0576 / 66.61% / +0.0027` | `0.0` |

**Key takeaway:** Global→spatial improves **every** spatial metric across **every** subject and both layers — flipping spatial variance-weighted $R^2_w$ from negative to positive and lifting localization by `+2.43 pp` at `L04` and `+3.42 pp` at `L24`. At `L24`, direct EEG→spatial adds **zero** useful linear variance once global features are predicted.

---

## 5. Full Frozen Continuation Results (`L04–L24`, `dev_calib` 128 Images, 3-Subject Pilot Macro Avg)

*(FP32 continuation exactness verified at all 6 layers: `max_abs_diff = 0.0`, `cosine_sim = 1.0` for `L04, L08, L12, L16, L20, L24`; `exact_gt` decoded oracle = `100.0%` ConvNeXt 2-way, `0.9440` ConvNeXt cos, `0.8728` pixel residual $r$, `0.5615` SSIM.)*

### 5.1 Oracle & Corrupted-Oracle Continuation Conditions (`L04–L24`)

| Condition | Metric | L04 | L08 | L12 | L16 | L20 | L24 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **PCA-512 Oracle** | Dec ConvNeXt 2-way | 100.00% | 99.97% | 99.98% | 99.96% | 99.90% | 99.45% |
| | Pixel Res $r$ | 0.8759 | 0.8780 | 0.8795 | 0.8728 | 0.8495 | 0.7839 |
| **PCA-256 Oracle** | Dec ConvNeXt 2-way | 99.83% | 99.81% | 99.87% | 99.85% | 99.64% | 99.05% |
| | Pixel Res $r$ | 0.8792 | 0.8789 | 0.8768 | 0.8577 | 0.8054 | 0.6755 |
| **GT Global + 4×4 (GT Spec)** | Dec ConvNeXt 2-way | 59.97% | 62.24% | **65.59%** | 61.80% | 60.30% | 63.57% |
| **GT Global + 4×4 (Mean Spec)** | Dec ConvNeXt 2-way | 58.98% | 60.69% | **63.81%** | 61.34% | 60.30% | 63.57% |
| **OOF Empirically Corrupted 4×4** | Error Amplification | **7.00×** | **5.72×** | **3.15×** | **1.92×** | **1.33×** | **1.18×** |
| | Dec ConvNeXt 2-way | 57.26% | 59.18% | 58.91% | 58.07% | 58.70% | 57.30% |

### 5.2 Actual EEG Ridge Continuation: Predicted vs Mean Special Tokens vs Shuffled EEG

| Layer | Amp Ratio (`pred_spec`) | Ridge + Pred Spec (ConvNeXt 2-way / Px $r$) | Ridge + Mean Spec (ConvNeXt 2-way / Px $r$) | Shuffled EEG Control (ConvNeXt 2-way / Px $r$) |
| :--- | ---: | :--- | :--- | :--- |
| **L04** | 6.78× | `49.67% / 0.0574` | `49.68% / 0.0492` | `49.77% / 0.0095` |
| **L08** | 5.53× | `50.23% / 0.0722` | `50.31% / 0.0655` | `49.82% / 0.0060` |
| **L12** | 3.25× | `50.28% / 0.0824` | `50.04% / 0.0724` | `49.82% / 0.0152` |
| **L16** | 2.10× | `50.12% / 0.0125` | `50.00% / 0.0111` | `49.59% / 0.0040` |
| **L20** | 1.72× | `50.07% / 0.0088` | `50.06% / 0.0075` | `49.95% / 0.0065` |
| **L24** | 1.25× | `50.05% / 0.0215` | `50.05% / 0.0215` | `50.11% / 0.0158` |

**Continuation takeaway:**
1. **Predicted special tokens (`[CLS]` + 4 registers) barely move decoded identification (`<= +0.24 pp` vs mean special tokens)**, though they add small low-frequency pixel correlation at `L04–L12` (`px_res_r` `0.057–0.082` vs shuffled `0.006–0.015`).
2. **Two independent failure modes kill frozen continuation:** (a) bilinear upsampling of coarse `4×4` spatial grids destroys most reconstruction fidelity **before** EEG noise enters (`100% → 59–65.6%` even on ground-truth features), and (b) frozen ViT blocks amplify intermediate prediction errors `1.92×–7.00×`. Frozen DINO continuation is definitively retired.

---

## 6. Per-Subject L04 vs L24 Validation Across All Nine Subjects (`stage6_7_ubm_lora UBM L12`, `dev_calib`)

| Subject | L04 Global Cos | L24 Global Cos | L04 Global $R^2_w$ | L24 Global $R^2_w$ | L04 Ret 2-way | L24 Ret 2-way | L04 4×4 Cos (`m−s`) | L24 4×4 Cos (`m−s`) | L04 Loc 2-way | L24 Loc 2-way |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sub-01` | 0.3136 | 0.0876 | +0.1294 | −0.0050 | 74.89% | 70.96% | 0.0731 (0.0745) | 0.0277 (0.0274) | 58.79% | 60.86% |
| `sub-02` | 0.2784 | 0.0663 | +0.1007 | −0.0103 | 72.36% | 67.36% | 0.0507 (0.0486) | 0.0186 (0.0176) | 56.34% | 57.81% |
| `sub-03` | 0.3141 | 0.0783 | +0.1249 | −0.0083 | 75.40% | 69.55% | 0.0587 (0.0622) | 0.0240 (0.0235) | 57.19% | 59.82% |
| `sub-04` | 0.2948 | 0.0895 | +0.1076 | −0.0043 | 73.99% | 71.23% | 0.0617 (0.0715) | 0.0271 (0.0286) | 57.61% | 60.88% |
| `sub-05` | 0.3121 | 0.0718 | +0.1233 | +0.0042 | 74.83% | 67.35% | 0.0588 (0.0627) | 0.0220 (0.0224) | 57.42% | 59.21% |
| `sub-06` | 0.3335 | 0.0742 | +0.1346 | +0.0046 | 77.16% | 67.37% | 0.0670 (0.0671) | 0.0224 (0.0248) | 58.22% | 59.03% |
| `sub-07` | 0.3067 | 0.0846 | +0.1200 | −0.0070 | 74.82% | 70.56% | 0.0840 (0.0836) | 0.0287 (0.0285) | 60.13% | 61.77% |
| `sub-08` | 0.3571 | 0.1159 | +0.1560 | +0.0112 | 78.72% | 74.10% | 0.0921 (0.0941) | 0.0383 (0.0391) | 60.65% | 64.06% |
| `sub-09` | 0.2674 | 0.0597 | +0.0932 | −0.0157 | 72.08% | 66.54% | 0.0591 (0.0592) | 0.0169 (0.0179) | 57.37% | 57.80% |
| **9-Subj Mean** | **0.3086** | **0.0809** | **+0.1211** | **−0.0034** | **74.92%** | **69.45%** | **0.0672 (0.0693)** | **0.0251 (0.0255)** | **58.19%** | **60.14%** |

**Consistency:** `L04` beats `L24` on global cosine, global $R^2_w$, retrieval, spatial `4×4` cosine, and matched-minus-shuffled spatial cosine in **9 out of 9 subjects**. `L24` beats `L04` on direct patch localization in **9 out of 9 subjects** (`+0.43 pp` to `+3.41 pp`).

---

## 7. Actual Reconstruction Grids & Corrupted-Oracle Grids

### 7.1 Oracle & Corrupted-Oracle Continuation Grid (`L16`, `dev_calib` Fixed Cohort-12)
![Oracle and Corrupted-Oracle Reconstruction Grid](assets/stage7_0/oracle_reconstruction_grid_preview.jpg)

- **Columns 1–4 (`Original`, `Native L24 Oracle`, `L16 Exact Cont.`, `L16 PCA-512 Oracle`):** Visually razor-sharp and photorealistic across all 12 stimuli, confirming zero distortion in the frozen RAE decoder, exact FP32 ViT continuation, and `PCA-512` projection.
- **Column 5 (`L16 GT Global + 4×4`):** Severe blur and color washout even with **exact ground-truth** global + `4×4` features; only coarse brightness/silhouette blobs survive.
- **Column 6 (`L16 OOF 4×4 Corrupt`):** Strong patch-grid ringing and smeared color blotches (`1.92×` error amplification at `L16`).

### 7.2 Actual EEG Ridge & Continuation Reconstruction Grid (`L24` vs `L16` Continuation vs Shuffled Control)
![Actual EEG Ridge Reconstruction Grid](assets/stage7_0/ridge_eeg_reconstruction_grid_preview.jpg)

- **`L24 Ridge EEG`:** Near-uniform mid-gray output (ridge shrinkage toward the mean under low SNR).
- **`L16 Ridge + Cont (Pred Spec)` & `(Mean Spec)`:** Faint low-frequency luminance/texture patches, visually nearly indistinguishable from `Shuffled EEG` — matching the quantitative `~50.1%` ConvNeXt 2-way score.

---

## 8. Does L04's Superiority Survive Variance-Weighted $R^2$, Macro $R^2$, and Matched-Minus-Shuffled?

| DINO Layer | Global Cos | Global $R^2_w$ | Global $R^2_{\text{macro}}$ | Ret 2-way (Top-1) | 2×2 Cos | 4×4 Cos | 4×4 Shuf | 4×4 **M−S** | 4×4 $R^2_w$ | 4×4 Loc (`shuf`) | 8×8 Cos (`M−S`) | 16×16 Cos (`M−S`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **L04** | **0.3276** | **+0.1363** | **+0.0819** | 76.15% (0.58%) | **0.0756** | **0.0746** | −0.0025 | **0.0771** | −0.0036 | 58.95% (49.57%) | 0.0455 (0.0469) | 0.0218 (0.0223) |
| **L08** | 0.3119 | +0.1247 | +0.0365 | 76.12% (0.67%) | 0.0742 | 0.0740 | −0.0011 | 0.0751 | −0.0032 | 59.87% (49.70%) | **0.0474 (0.0481)** | **0.0253 (0.0256)** |
| **L12** | 0.2448 | +0.0725 | +0.0121 | **78.43%** (1.02%) | 0.0722 | 0.0679 | −0.0015 | 0.0694 | −0.0049 | 62.85% (49.56%) | 0.0435 (0.0442) | 0.0246 (0.0249) |
| **L16** | 0.1747 | +0.0321 | +0.0019 | 77.61% (**1.19%**) | 0.0651 | 0.0606 | −0.0012 | 0.0617 | −0.0071 | **65.87%** (49.53%) | 0.0403 (0.0409) | 0.0234 (0.0235) |
| **L20** | 0.1177 | +0.0092 | −0.0007 | 74.52% (0.93%) | 0.0389 | 0.0398 | −0.0003 | 0.0401 | −0.0060 | 64.78% (49.53%) | 0.0267 (0.0267) | 0.0158 (0.0157) |
| **L24** | 0.0918 | +0.0035 | −0.0014 | 70.80% (0.61%) | 0.0247 | 0.0293 | −0.0003 | 0.0296 | −0.0008 | 61.38% (49.76%) | 0.0205 (0.0206) | 0.0126 (0.0126) |

*(3-subject pilot macro averages on `dev_calib`, `stage6_7_ubm_lora UBM L12`.)*

**Verdict:**
- **Global variance-weighted $R^2$:** **YES — overwhelmingly.** `L04` achieves `+0.1363` vs `+0.0035` at `L24` (**38.9× higher** on the 3-subject pilot; `+0.1211` vs `−0.0034` across all 9 subjects). Unweighted macro $R^2$ is also strongly positive at `L04` (`+0.0819`) and negative at `L20–L24`.
- **Matched-minus-shuffled spatial cosine:** **YES.** Shuffled baselines are tightly near zero (`−0.0025` to `−0.0003`), so `L04` (`0.0771`) beats `L24` (`0.0296`) by **2.60×** (`2.72×` across all 9 subjects: `0.0693` vs `0.0255`). At finer `8×8` and `16×16` grids, `L08` slightly edges out `L04` (`0.0481` vs `0.0469` at `8×8`; `0.0256` vs `0.0223` at `16×16`), still **~2.0–2.3×** higher than `L24`.
- **Direct spatial variance-weighted $R^2$:** **Slightly negative across all layers (`−0.0008` to `−0.0071`) under direct EEG→spatial ridge**, confirming that raw unconditioned linear spatial regression overfits amplitude. Crucially, routing spatial prediction through **EEG → Global → Spatial** turns `4×4` $R^2_w$ **strictly positive** (`+0.0072` at `L04`, `+0.0018` at `L24`, and `+0.0082` combined at `L04`).

---

## 9. Persistence Verification & Compute Status

All Stage 7.0 artifacts were verified synced on persistent Runpod network volume `jbezk2z5k3` (`mfs#eur-is-1.runpod.net:9421` mounted at `/workspace`) **before** stopping compute, and the figures + full report JSON were retrieved locally with bit-exact SHA-256 verification:

- **Persistent Network Volume (`/workspace/things-eeg2/stage7_0_predictability/`):**
  - Reports & manifests: `stage7_0_report.json` (`1.17 MB`), `audit_receipt.json` (`13.8 KB`), `stimulus_paths_manifest.json` (`1.77 MB`), `stage7_0_v7.log`.
  - Checkpoints: `probe_matrix_ckpt.json` (`556 KB`), `highres_ckpt.json` (`44 KB`), `stage7_0_mid_ckpt.json` (`170 KB`), `stage7_0_subspace_ckpt.json` (`18.4 KB`), `continuation_ckpt.json` (`416 KB`).
  - Reusable caches: `dino_cache/` (`13 GB`: all 6 `dino_layer_{04,08,12,16,20,24}.safetensors` + `manifest.json`), `ubm_features/` (`4.3 GB`: 3 pretrained + 9 LoRA `.pt` feature caches, all verified `final_eq_diff = 0.0`).
  - Figures (`figures/`): `ubm_x_dino_heatmaps.png`, `dino_layer_and_continuation_curves.png`, `oracle_reconstruction_grid{.png,_preview.jpg}`, `ridge_eeg_reconstruction_grid{.png,_preview.jpg}`.
- **Local Repository (`docs/assets/stage7_0/`):** `ubm_x_dino_heatmaps.png`, `dino_layer_and_continuation_curves.png`, `oracle_reconstruction_grid_preview.jpg`, `ridge_eeg_reconstruction_grid_preview.jpg`, and `stage7_0_report.json` (all 5 SHA-256 hashes verified identical to pod).
- **Compute Resource:** Runpod pod `5yf6pk460ev8p9` (`NVIDIA L4`, `EUR-IS-1`) is **`EXITED` (stopped, not deleted)** — `$0/hr` GPU billing, network volume intact.

---

## 10. Architectural Implications for Stage 7.1 (Ready for Go/No-Go)

1. **Keep:** Pretrained UBM + Stage 6.7 LoRA (`UBM L12` is the clear winner across every DINO layer) and the frozen RAE decoder (`100%` oracle fidelity).
2. **Retire:** Direct frozen DINO continuation from coarse `4×4` predictions (`59–65%` GT ceiling, `1.9–7.0×` error amplification, `50%` actual EEG).
3. **Decouple into two testable components:**
   - **Pre-gate (image-only, fast & cheap):** Train a learned **DINO-to-DINO global/multi-layer → native `1024×16×16` `L24` spatial decoder** purely on image features (no EEG) and measure its oracle ConvNeXt 2-way, SSIM, and visual grid ceiling. Compare a compact global bottleneck (e.g., `L04 + L08 + L12 + L16` global vectors or joint multi-layer code) against `PCA-512` (`99.4%` oracle). Only proceed with the full EEG stage once the image-only decoder clears a high perceptual oracle bar.
   - **EEG training objective:** Train a shared attentive readout on `UBM-LoRA L12` (weighting the `50–250 ms` high-SNR window) with **training-only multi-layer supervision heads** (`L04` appearance, `L08` fine spatial, `L12` retrieval, `L16` localization) feeding the single bottleneck predicted for the frozen image-trained spatial decoder → frozen RAE.
