# Stage 7.6 — Encoder pretraining (7.6a) + Multi-layer dual-depth heads (7.6b) on `sealed_512c`

**Status:** pre-registration. Written and committed before any `sealed_512c` decode.

**Hardware / host (planned):** NVIDIA A100-SXM4-80GB (RunPod `EUR-IS-1`, persistent volume `jbezk2z5k3`),
AMD EPYC 7713 @ ~1.5 GHz, container CPU quota 13.6 cores.
**Thread config (enforced at startup):** `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=8`, `MKL_NUM_THREADS=8`.

## 1. Structure (two sub-stages, one sealed evaluation)

### 7.6a — MindAlign-style masked EEG pretraining (EEG-only, no sealed cohort)

- **Objective:** masked EEG reconstruction (MSE strictly on masked positions).
- **Mask ratio:** **0.40** (locked, not swept), masking time samples broadcast across channels (preserves electrode identity).
- **Data:** `train_fit` trials only (all 9 training subjects, all repetitions). No `dev_select`, no `dev_calib`, no sealed cohort.
- **Validation:** 5% image-grouped holdout strictly inside `train_fit` for early stopping.
- **Parameters trained:** UBM + LoRA encoder + subject affine + `AttentivePool` (via lightweight `MaskedEEGReconstructor` taking both per-token and pooled outputs).
- **After pretraining:** discard the reconstruction decoder; keep encoder + pool weights.
- **Diagnostic before sealed:** transfer into the Stage 7.2 head set (L06 targets, `λ_clip = 0.25`), evaluate on `dev_select`.
  - If `dev_select` improves over Stage 7.2 locked (Δ 2-way ≥ +0.2 pt or Δ native cos ≥ +0.003), 7.6b runs **with** the pretrained encoder.
  - Otherwise, 7.6b runs **without** the pretrained encoder (initialized from the Stage 7.2 locked encoder).

### 7.6b — Multi-layer dual-depth heads (Option A, single `sealed_512c` evaluation)

| Head | Input | Output | Target | Loss | Weight / Role |
|---|---|---|---|---|---|
| `dino_reg_proj` (`l12_global`) | `AttentivePool` (768) | 768 | L12 global | CanonicalDINOLoss (MSE) | 0.5 / **primary → decoder** |
| `l12_spatial` | per-token → 16×768 | 12,288 | L12 4×4 spatial | standardized MSE | 0.5 / **primary → decoder** |
| `l06_global_proj` | `AttentivePool` (768) | 768 | L06 global | standardized MSE | **0.15** (locked) / multi-depth aux |
| `l06_spatial` | per-token → 16×768 | 12,288 | L06 4×4 spatial | standardized MSE | **0.15** (locked) / multi-depth aux |
| `clip_vith_proj` | `AttentivePool` (768) | 1024 | CLIP ViT-H | ClipLoss (`λ = 0.25`) | unchanged |
| `dino_ret_proj` | `AttentivePool` (768) | 768 | L12 global | ClipLoss (1.0) | retrieval / selection |

**Explicit change accounting vs Stage 7.2:** (a) per-token spatial path added, (b) L06 auxiliary heads added (`w_aux = 0.15`), (c) pretrained encoder (only if 7.6a improves `dev_select`). The 7.6a diagnostic separates (c) from (a)+(b).

## 2. Hard gate before `sealed_512c` (`dev_calib-128`)

Report **both** global-only and spatial-only ceilings (L12 spatial-only and L06 spatial-only separately, plus combined):
- Global-only ceiling < 75%: **hard stop**, abort before `sealed_512c`.
- 75% – 90%: proceed with caveat.
- ≥ 90%: proceed as designed.

## 3. New sealed cohort: `sealed_512c` (single use)

Drawn deterministically (`deterministic_seed("stage7_6_sealed_512c", base_seed=20260501)`) from the remaining **1,389** untouched candidates (`shared_val_s1 ∩ dev_eval` minus `verify_512`, `sealed_512`, `sealed_512b`), with runtime 6-way disjointness assertions against `train_fit`, `dev_select`, `dev_calib`, `verify_512`, `sealed_512`, and `sealed_512b`. Leaves 877 untouched candidates after 7.6b.

Both Stage 7.2 locked and Stage 7.6b are evaluated once on `sealed_512c` (including `l12_global`-only, `l12_spatial`-only, and combined ConvNeXt separately, plus semantic + CLIP ViT-H with strict non-missing guard).

## 4. Adoption rule (verbatim)

- Adopt 7.6 if `sealed_512c` ConvNeXt first-trial locked improves **> 1 pt** over Stage 7.2 locked, with paired stimulus-clustered 95% CI excluding 0.
- CLIP ViT-H guard: paired CLIP ViT-H 2-way on `sealed_512c` must not drop **> 1 pt** vs Stage 7.2 locked (strictly raises `KeyError` on missing keys; `dev_select` 78.53% reported alongside as reference only).
- Pixel residual / SSIM caveat rule: if ConvNeXt + CLIP pass but pixel metrics drop (> 0.015), adopt with explicit caveat (do not revert on SSIM alone).

## 5. Diagnostic tree after 7.6

- **7.6b flat/worse:** encoder-noise conclusion from 7.5 holds → next lever is **CLIP-space decoding**.
- **7.6b improves:** next stage is embedding diffusion or decoder LoRA depending on which half moved.

## 6. Deviations

None yet.
