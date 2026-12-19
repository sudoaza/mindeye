# Stage 7.3a — Bottleneck Diagnosis & Error Attribution

**Status:** Complete (full `dev_calib` attribution; zero overlap with `verify_512` or `sealed_512`)  
**Source artifacts:**
- [`docs/assets/stage7_3/73a_bottleneck.json`](assets/stage7_3/73a_bottleneck.json)
- [`docs/assets/stage7_3/sealed_512_manifest.json`](assets/stage7_3/sealed_512_manifest.json)
- Locked Stage 7.2 checkpoint: `/workspace/things-eeg2/stage7_2_dual_teacher/run/selected_reconstruction.pt` (`C2 ep9`) + `/workspace/things-eeg2/stage7_2_dual_teacher/run/phase_d/mapper.*`

---

## Executive Conclusion

**The linear L06→L12 ridge mapper is the dominant failure mode.** It destroys **>60% of encoder cosine similarity** even when fed pristine ground-truth L06 features, and accounts for **97.2%** of L12 global MSE and **99.7%** of L12 spatial MSE in the exact error decomposition.

- **Frozen decoder (`DiT-DH-XL` + Base RAE) is NOT the bottleneck:** GT native L12 (`16×16`) decodes to **100.00%** ConvNeXt 2-way (pixel residual *r* = **0.910**, SSIM = **0.621**), and GT decomposed L12 (`global + 4×4 spatial`, `s = 0.20`) retains **98.65%** ConvNeXt 2-way.
- **Intrinsic linear L06→L12 approximation fails before any EEG noise enters:** Even a clean-input oracle ridge fit directly on noiseless `GT L06 → GT L12` (`mapper_holdout`, `n = 1,830`, `α_g = 1.0`, `α_s = 1000.0`) recovers only **0.422** centered cosine on L12 global (`R² = 0.167`) and **0.217** on L12 spatial (`R² = 0.047`), dropping decoded ConvNeXt 2-way from **100.00% → 89.75%** (−10.25 pts). Six transformer blocks of DINOv2-Base (layers 7–12) cannot be approximated by a linear map.
- **Prediction-aware neural ridge compounds the collapse:** Fitting ridge on noisy neural L06 (`R² = 0.032` first-trial) forces heavy shrinkage (`α_g = 100.0`, `norm_ratio = 0.153`), cutting clean-input L12 global cosine in half again (**0.422 → 0.193**, `R² = 0.036`) and dropping clean-input decoded ConvNeXt 2-way to **74.22%** (−25.78 pts from oracle; **62.5%** of the total gap).
- **End-to-end signal loss through the mapper:** The encoder achieves **0.223** centered cosine on L06 first-trial (**0.302** trial-averaged across 9 subjects), but passing those predictions through the Stage 7.2 ridge leaves only **0.084** cosine on L12 global (cosine retention **0.376×**, discarding **62.4%**) and **0.042** on L12 spatial (**`R² = -0.0005`**, essentially pure noise), while amplifying Frobenius error by **1.46×** (global) and **5.41×** (spatial).

> **Roadmap decision:** The linear L06→L12 mapper is the dominant failure mode. It destroys >60% of encoder cosine similarity even with pristine inputs. Future stages must address this via direct L12 prediction or nonlinear mapping — **Stage 7.4D (Direct L12 prediction, eliminating the mapper)** becomes the top priority, followed by **Stage 7.5 (MLP mapper)** as fallback/diagnostic. **Original Stage 7.4 (masked EEG encoder pretraining)** and **Stage 7.6 (decoder LoRA)** are deprioritized until the mapper bottleneck is removed.

---

## 1. Decoded Image-Space Attribution (`dev_calib`, n = 128, `sub-01`)

| # | Condition | Strength | ConvNeXt 2-way | Pixel residual *r* | SSIM | L12 global cos | L12 spatial 4×4 cos | What it isolates |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `GT L12 exact 16×16 → frozen RAE` | `0.00` | **100.00%** | **0.910** | **0.621** | 1.000 | 1.000 | Decoder ceiling (oracle) |
| 1b | `GT L12 exact 16×16 → DiT + RAE` | `0.20` | **100.00%** | 0.850 | 0.527 | 1.000 | 1.000 | DiT fidelity on exact latent |
| 2 | `GT L12 decomp (g + 4×4) → DiT + RAE` | `0.20` | **98.65%** | 0.603 | 0.322 | 1.000 | 0.981 | Loss from `16×16 → 4×4` factorization (−1.35 pts) |
| 3 | `GT L06 → oracle GT ridge → L12 → DiT + RAE` | `0.20` | **89.75%** | 0.384 | 0.242 | **0.421** | **0.237** | **Intrinsic linear L06→L12 ceiling (−10.25 pts from oracle)** |
| 4 | `GT L06 → 7.2 neural ridge (unscaled) → DiT + RAE` | `0.20` | 57.27% | 0.189 | 0.172 | 0.196 | 0.117 | Raw shrinkage underfit without amplitude rescaling |
| 5 | `GT L06 → 7.2 neural ridge (locked scale) → DiT + RAE` | `0.20` | **74.22%** | 0.302 | 0.273 | **0.196** | **0.117** | **7.2 mapper ceiling with clean input (−25.78 pts from oracle)** |
| 6 | `Pred L06 (first) → 7.2 ridge (locked) → DiT + RAE` | `0.20` | **58.74%** | 0.159 | 0.235 | **0.090** | **0.058** | End-to-end first-trial (−15.48 pts below clean-input mapper) |
| 7 | `Pred L06 (avg) → 7.2 ridge (locked) → DiT + RAE` | `0.20` | 58.18% | 0.169 | 0.240 | 0.105 | 0.070 | End-to-end trial-averaged (`sub-01` 128-image slice) |

### ConvNeXt 2-way Gap Attribution (Oracle `100.00%` → End-to-End `58.74%`, total gap = `41.26 pts`)

| Component | ConvNeXt Δ (pts) | Share of total gap |
|---|---:|---:|
| **Mapper total drop** (`100.00% → 74.22%`) | **−25.78** | **62.5%** |
| ↳ Intrinsic linear L06→L12 gap (`100.00% → 89.75%`) | −10.25 | 24.8% |
| ↳ Neural-noise shrinkage penalty (`89.75% → 74.22%`) | −15.53 | 37.6% |
| **Encoder drop through fixed 7.2 mapper** (`74.22% → 58.74%`) | **−15.48** | **37.5%** |

---

## 2. Latent-Space Error Attribution (`dev_calib`, n = 1,144, 9-subject macro)

### A. Stage-by-stage latent fidelity

| Comparison | Centered cosine | R² (total) | Norm ratio | Relative L2 error | Dim R² > 0 |
|---|---:|---:|---:|---:|---:|
| `Pred L06 (first)` vs `GT L06` (9-subj macro) | **0.2228** | 0.0322 | 0.408 | 0.984 | — |
| `Pred L06 (avg)` vs `GT L06` (9-subj macro) | **0.3015** | 0.1047 | 0.298 | 0.946 | — |
| `GT L06 → oracle GT ridge` vs `GT L12 global` | **0.4218** | **0.1669** | 0.523 | 0.913 | 99.3% |
| `GT L06 → oracle GT ridge` vs `GT L12 spatial 4×4` | **0.2169** | 0.0471 | 0.215 | 0.976 | 93.5% |
| `GT L06 → 7.2 neural ridge` vs `GT L12 global` | **0.1931** | 0.0362 | 0.153 | 0.982 | 96.5% |
| `GT L06 → 7.2 neural ridge` vs `GT L12 spatial 4×4` | **0.1018** | 0.0028 | 0.185 | 0.999 | 46.6% |
| `Pred L06 (first) → 7.2 ridge` vs `GT L12 global` | **0.0836** | 0.0080 | 0.090 | 0.996 | — |
| `Pred L06 (first) → 7.2 ridge` vs `GT L12 spatial 4×4` | **0.0415** | **−0.0005** | 0.087 | 1.000 | — |
| `Pred L06 (avg) → 7.2 ridge` vs `GT L12 global` | **0.1019** | 0.0104 | 0.073 | 0.995 | — |
| `Pred L06 (avg) → 7.2 ridge` vs `GT L12 spatial 4×4` | **0.0524** | 0.0024 | 0.068 | 0.999 | — |

### B. Exact additive MSE decomposition & error amplification (`e_total = e_map_clean + e_prop`)

For any linear mapper $M$, end-to-end L12 error decomposes identically as:
$$M(\hat{x}_{\text{L06}}) - y_{\text{L12}} = \underbrace{\bigl(M(x_{\text{L06}}) - y_{\text{L12}}\bigr)}_{e_{\text{map\_clean}}} + \underbrace{\bigl(M(\hat{x}_{\text{L06}}) - M(x_{\text{L06}})\bigr)}_{e_{\text{prop}}}$$

| Target (first-trial, 9-subj macro) | Total MSE | `e_map_clean` MSE (share) | `e_prop` MSE (share) | Cross term (share) | Frobenius operator gain `‖e_prop‖ / ‖e_L06‖` | Cosine retention `cos(L12)/cos(L06)` |
|---|---:|---:|---:|---:|---:|---:|
| **L12 global** (`768-d`) | `0.3939` | `0.3827` (**97.2%**) | `0.0069` (1.8%) | `+0.0043` (1.1%) | **1.46×** | **0.376×** (−62.4% lost) |
| **L12 spatial 4×4** (`12,288-d`) | `0.1980` | `0.1974` (**99.7%**) | `0.0059` (3.0%) | `−0.0053` (−2.7%) | **5.41×** | **0.186×** (−81.4% lost) |

Per-subject consistency across all 9 training subjects (`sub-01`–`sub-09`) is uniform: `l06_cos` ranges `0.196–0.248`, `l12_g_cos` drops to `0.074–0.092`, and `share_mapper_clean_g` is `97.0%–97.3%` for every single subject.

---

## 3. Architectural Implication: Stage 7.4D (Direct L12 Prediction)

1. **Why 7.1/7.2 underperformed its encoder:** The L06→L12 bridge asks a single ridge regression to emulate six nonlinear transformer blocks of DINOv2-Base. Even with noiseless L06, it loses 58% of global cosine; under EEG noise shrinkage, it discards 62% of the remaining encoder cosine and reduces the 4×4 spatial residual to negative R² (`−0.0005`).
2. **Next GPU priority — Stage 7.4D (Direct L12):** Retarget `dino_ret_proj` and `dino_reg_proj` directly to DINOv2-Base **L12** (`l12_global`, same 768-d shape), eliminate the L06→L12 ridge mapper completely, keep `clip_vith_proj` and frozen `DiT-DH-XL` + Base RAE unchanged, and evaluate once against Stage 7.2 locked on `sealed_512`.
3. **Stage 7.5 (MLP mapper):** Retained **after** 7.4D as either a diagnostic (if 7.4D succeeds) or nonlinear fallback (if direct EEG→L12 regression is harder to learn than L06).
4. **Stage 7.4 (masked EEG pretraining) & Stage 7.6 (decoder LoRA):** Deferred until the L06→L12 bottleneck is resolved.
