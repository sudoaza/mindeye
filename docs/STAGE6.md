# MindEye — Stage 6: Spatial Fidelity, Scaling, and Continuous Inference (Checkpoint Report: P0–P2 Complete, P3–P6 Paused Ahead of Architectural Revision)

**Baseline preserved:** commit `252d61a05f89a6596050c82993edfc0f6ff5d13a` (`dev/ubm-minimal`, Stage 5 continuation).  
**Canonical configuration preserved:** `UBM Base v0.1` final layer, all available EEG electrodes, isolated `[0, 0.5)` s windows, Meta `AttentivePool` + `ClipLoss`, `DINOv2-Large` layer-16 visual targets (`meta_dinov2`), `LP-LoRA r=8` (`adapt_lr=1e-4`), contrastive batch size `256` where sufficient unique stimuli exist, existing image-only semantic adapter (`stage5-adapter-v2`) + `SDXL-Turbo / IP-Adapter`, and frozen `UBM Base v0.1` comparator.  
**Official THINGS test split:** remains **closed and untouched**.  
**NOD confirmation subject:** `NOD sub-03` remains **completely untouched**.

---

## Executive Summary

Stage 6 execution was paused intentionally right after **P0, P1, and P2** (before running the SDXL VAE latent-injection generation matrix in P3) because the P1 and P2 empirical findings directly inform architectural revisions before committing further generation compute:

1. **P0 (All 7 Audit Issues Fixed & Verified):**
   - Built unified cross-subject reserved-image partitioning **before** EEG window extraction (`5,442` union reserved images across `sub-01` and `sub-02`, digest `e798ef0b16a8eb09...`), eliminating cross-subject direct and adjacent RSVP leakage (`adjacent_in_window_count = 0`, `direct_reserved_in_train_count = 0` for both subjects).
   - Preserved actual subject-specific 3D electrode geometry and channel order (`SubjectGeometryRegistry`), enforced strict cross-artifact compatibility checks (`validate_artifact_compatibility`), added exportable spatial artifact bundles (`save_spatial_artifact` / `LoadedSpatialArtifact`), enabled standalone semantic + spatial inference with explicit `--input-mode {preprocessed,raw-eeg,streaming}`, and corrected `docs/STAGE5.md` regarding Stage 5 P4 spatial generation metrics.
2. **P1 (NOD Underperformance Decomposed via 14-Run Matched Learning Curve):**
   - At **exact matched training count, unique stimulus count, repetition count, batch size, and evaluation gallery size** (`N = 3,000`, `3,000` unique stimuli, `1` rep, `bs = 64`, `500`-image gallery), **THINGS still outperforms NOD by `+12.79 pp` (frozen UBM: `69.15%` vs `56.36%`) and `+11.87 pp` (`LP-LoRA r=8`: `69.95%` vs `58.08%`)**.
   - Thus, training-set size accounts for roughly **half** of the THINGS–NOD gap (`+14.31 pp` frozen / `+14.80 pp` LP-LoRA scaling THINGS from `3k -> 25k`), while the other half (`~12 pp`) is an **intrinsic dataset/protocol/pretraining-exposure gap** present even at identical sample counts.
3. **P2 (Genuine Spatial Information Test — Critical Finding Informing Architecture):**
   - On **DINOv2-Large layer-16 spatial patch grids (`2×2` and `4×4` within-image residuals after global patch-mean removal)**, a **semantic-only spatial expansion baseline (`SemanticToSpatialMLP`)** operating purely on the globally decoded 1024-dim semantic embedding **outperforms** the direct UBM-token multi-query `SpatialAttentiveHead`:
     - `2×2` residual localization (averaged EEG, `n = 2,977`): UBM `82.43%` (`top1 = 63.42%`) vs SemOnly **`84.41%`** (`delta = -1.98 pp`, 95% CI `[-2.60, -1.36]`).
     - `4×4` residual localization (averaged EEG, `n = 2,977`): UBM `76.63%` (`top1 = 23.07%`) vs SemOnly **`79.62%`** (`delta = -3.00 pp`, 95% CI `[-3.37, -2.63]`).
   - Jointly training the shared LP-LoRA UBM backbone with `semantic + 0.25 * spatial_4x4` supervision (`[P2:joint_backbone]`) slightly **degraded** semantic retrieval (`85.49% -> 84.22%`, `-1.27 pp`) with single-trial `4×4` residual localization `66.81%`.
   - **HOWEVER, on direct 74-dim low-level visual appearance properties** (`4×4` luminance, `4×4` RGB, `4×4` Sobel edge density, global contrast & color moments), **UBM tokens significantly outperform semantic-only prediction** across all `2,977` held-out images:
     - UBM tokens `r = 0.3188` vs SemOnly `r = 0.2985` (**`delta = +0.0203`, paired 95% CI `[+0.0111, +0.0295]`**, strictly positive!).
   - **Architectural implication:** High-level DINOv2-L16 patch grids remain semantically dominated on object-centered THINGS stimuli, so routing EEG spatial conditioning through `4×4` DINOv2-L16 -> SDXL VAE latents mostly mirrors semantic templates rather than genuine non-semantic spatial evidence. Genuine EEG-specific visual appearance signal lives in **low-level spatial appearance features (luminance/color/edges)** (and likely earlier visual-cortex-aligned / lower-level targets or dedicated non-semantic conditioning paths). Per the Stage 6 directive ("Do not increase to finer spatial grids until coarse grids demonstrate meaningful incremental information"), we paused before P3 SDXL VAE generation to incorporate this architectural insight.

---

## P0 — Audit Fixes Implemented & Verified

| # | Audit Requirement | Implementation | Verification |
|---|---|---|---|
| P0.1 | Cross-subject reserved-image partitions before EEG window extraction + adjacent-stimulus audit across all participating subjects | `build_cross_subject_reserved_ids`, `partition_subject_with_reserved_ids`, `audit_cross_subject_caches` in `src/mindseye/stage6_protocol.py`; `--reserved-images-json` in `scripts/cache_stage5_neuro.py` | Verified on RunPod (`sub-01` + `sub-02`): **`5,442` union reserved images** (digest `e798ef0b16a8eb09...`). `sub-01`: `13,694` train / `3,283` val_holdout / `11,989` val_multirep (`direct = 0`, `adjacent = 0`). `sub-02`: `13,679` train / `3,342` val_holdout / `12,103` val_multirep (`direct = 0`, `adjacent = 0`). Evidence: `docs/evidence/stage6/xsubj_cache_audit_summary.json`, `docs/evidence/stage6/xsubj_reserved.json`. |
| P0.2 | Preserve actual subject-specific electrode geometry & verify channel order | `SubjectGeometryRegistry` in `src/mindseye/stage6_protocol.py` + per-subject channel-name & 3D MNI lookup in `scripts/run_stage6_multisubject_p4.py` | Unit-tested in `tests/test_stage6.py::test_p0_geometry_registry_and_compatibility`. |
| P0.3 | Enforce artifact compatibility (UBM revision, visual target, preprocessing, generator checkpoint) | `build_compatibility_manifest`, `validate_artifact_compatibility` in `src/mindseye/stage6_protocol.py`; enforced inside `EEGToImagePipeline.__init__` (`src/mindseye/stage5_gen.py`) | Raises `ValueError` on mismatched UBM revision, target kind, visual layer, or window duration; unit-tested in `tests/test_stage6.py`. |
| P0.4 | Export spatial head weights, target normalization, layout decoder & generator-conditioning parameters | `save_spatial_artifact` & `LoadedSpatialArtifact` in `src/mindseye/stage6_spatial.py` | Round-trip export/reload unit-tested in `tests/test_stage6.py::test_p0_p2_spatial_export_and_residual_metrics`. |
| P0.5 | Standalone semantic and spatial inference | `EEGToImagePipeline` (`spatial_artifact_dir`, `encode_eeg_tokens_and_clip`, `decode_sdxl_latent_to_pil`) + `scripts/infer_stage5_eeg2img.py --spatial-artifact-dir` | Implemented & tested locally; ready for post-revision spatial artifact. |
| P0.6 | Distinguish preprocessed tensor inference from raw EEG and streaming inference | `scripts/infer_stage5_eeg2img.py --input-mode {preprocessed,raw-eeg,streaming}` backed by `CausalUBMPreprocessor` + `StreamingEEGBuffer` (`src/mindseye/stage6_streaming.py`) | Causality (past-only filtering & rolling IQR scaling) verified in `tests/test_stage6.py::test_p5_causal_preprocessor_and_streaming_buffer`. |
| P0.7 | Correct documentation claiming spatial generation improved overall fidelity | Updated `docs/STAGE5.md` P4 section | Explicitly reports that only Sobel edge improved (`59.7% -> 67.5%`), while luminance, RGB, 4×4 layout, CLIP, and ConvNeXt declined. |

---

## P1 — Matched NOD vs THINGS Learning Curves (Complete)

Evidence file: `docs/evidence/stage6/s6_p1_nod_learning_curves.json`.  
All 14 runs used the canonical architecture (`UBM Base v0.1` final layer, `[0, 0.5)` s, `AttentivePool`, `ClipLoss`, `meta_dinov2` DINOv2-L16, `adapt_lr=1e-4`), evaluated both on full holdout galleries and on **matched 500-image galleries** (exact match to NOD `sub-01`'s 500-image validation gallery; 10 seeded draws for THINGS) and **20 seeded 100-image galleries**. `NOD sub-03` was left completely untouched.

| Condition | Dataset | Mode | `N` train | Unique imgs | Mean reps | `bs` | Full-gal Pairwise | **Matched 500-gal Pairwise** | 500-gal Med Rank | 100-gal Top-1 | 100-gal Top-5 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `nod_sub01_n3000_1rep_frozen` | NOD `sub-01` | Frozen | 3,000 | 3,000 | 1.00 | 64 | 56.36% | **56.36%** | 209.0 | 1.05% | 6.60% |
| `nod_sub01_n3000_1rep_lplora-r8` | NOD `sub-01` | LP-LoRA r=8 | 3,000 | 3,000 | 1.00 | 64 | 58.08% | **58.08%** | 193.5 | 1.95% | 8.20% |
| `things_n3000_1rep_bs64_frozen` | THINGS `sub-01` | Frozen | 3,000 | 3,000 | 1.00 | 64 | 69.91% | **69.15%** | 124.5 | 4.20% | 15.55% |
| `things_n3000_1rep_bs64_lplora` | THINGS `sub-01` | LP-LoRA r=8 | 3,000 | 3,000 | 1.00 | 64 | 70.92% | **69.95%** | 111.8 | 4.00% | 16.20% |
| `things_n3000_2rep_bs64_frozen` | THINGS `sub-01` | Frozen | 3,000 | 1,500 | 2.00 | 64 | 70.91% | **71.03%** | 113.6 | 4.55% | 16.70% |
| `things_n3000_2rep_bs64_lplora` | THINGS `sub-01` | LP-LoRA r=8 | 3,000 | 1,500 | 2.00 | 64 | 70.41% | **70.20%** | 116.9 | 4.15% | 16.50% |
| `things_n6000_1rep_bs64_frozen` | THINGS `sub-01` | Frozen | 6,000 | 6,000 | 1.00 | 64 | 75.56% | **74.89%** | 87.8 | 5.80% | 21.80% |
| `things_n6000_nat_bs64_frozen` | THINGS `sub-01` | Frozen | 6,000 | 5,029 | 1.19 | 64 | 74.86% | **74.49%** | 92.7 | 6.70% | 20.50% |
| `things_n6000_nat_bs64_lplora` | THINGS `sub-01` | LP-LoRA r=8 | 6,000 | 5,029 | 1.19 | 64 | 74.76% | **74.63%** | 92.8 | 6.05% | 21.65% |
| `things_n12000_1rep_bs64_frozen` | THINGS `sub-01` | Frozen | 11,438 | 11,438 | 1.00 | 64 | 79.77% | **79.41%** | 66.3 | 9.75% | 29.40% |
| `things_n12000_nat_bs256_frozen` | THINGS `sub-01` | Frozen | 12,000 | 8,330 | 1.44 | 256 | 79.69% | **78.82%** | 68.2 | 8.80% | 28.25% |
| `things_n12000_nat_bs256_lplora` | THINGS `sub-01` | LP-LoRA r=8 | 12,000 | 8,330 | 1.44 | 256 | 80.82% | **80.37%** | 60.7 | 9.60% | 30.85% |
| `things_n25069_full_bs256_frozen` | THINGS `sub-01` | Frozen | 25,069 | 11,438 | 2.19 | 256 | 84.29% | **83.46%** | 46.1 | 13.05% | 37.65% |
| `things_n25069_full_bs256_lplora` | THINGS `sub-01` | LP-LoRA r=8 | 25,069 | 11,438 | 2.19 | 256 | 85.49% | **84.75%** | 40.7 | 15.85% | 40.45% |

### Quantitative Decomposition of the THINGS vs NOD Gap (`500`-image matched gallery)

1. **Intrinsic Dataset / Protocol / Pretraining-Exposure Gap (at exact matched `N = 3,000`, `3,000` unique, `1` rep, `bs = 64`):**
   - Frozen UBM: `69.15%` (THINGS) vs `56.36%` (NOD) = **`+12.79 pp`** (median rank `124.5` vs `209.0`).
   - LP-LoRA r=8: `69.95%` (THINGS) vs `58.08%` (NOD) = **`+11.87 pp`** (median rank `111.8` vs `193.5`).
   - **Conclusion:** Even with **zero** training-size, repetition, batch-size, or gallery-size advantage, THINGS beats NOD by `~12 pp`. Contributing mechanisms: rapid 200 ms RSVP visual-evoked locking & isolated object-centered THINGS stimuli vs natural scene viewing in NOD, EEG SNR/cap differences, and potential UBM pretraining exposure to THINGS-like RSVP corpora.
2. **Training-Volume Scaling (`3,000 -> 25,069` presentations on THINGS, matched 500-gallery):**
   - Frozen UBM: `69.15% -> 74.49% -> 78.82% -> 83.46%` (**`+14.31 pp`** across an `8.36×` presentation increase; clean ~`+4.7 pp` per doubling).
   - LP-LoRA r=8: `69.95% -> 74.63% -> 80.37% -> 84.75%` (**`+14.80 pp`**); moreover, LP-LoRA's advantage over frozen UBM grows with `N` (`+0.80 pp` at `3k` -> `+1.55 pp` at `12k` -> `+1.29 pp` at `25k` on 500-gal, `+1.20 pp` full-gal).
3. **Unique Stimuli vs Repeated Presentations:**
   - At low budget (`N = 3,000`), `1,500 × 2 reps` slightly improves frozen decoding over `3,000 × 1 rep` (`71.03%` vs `69.15%`, `+1.88 pp`), while at `N = 6,000` (`74.89%` 1-rep vs `74.49%` natural) and `N ≈ 12,000` (`79.41%` 1-rep vs `78.82%` natural), unique stimulus diversity slightly edges out repetitions at fixed presentation count.
   - Adding repetitions on top of all `11,438` unique images (`11,438 × 1 rep` -> `25,069` presentations at `2.19 reps/img`) yields a further **`+4.05 pp`** (`79.41% -> 83.46%` frozen; `84.75%` LP-LoRA).
4. **Transfer honesty:** No independent EEG-decoder zero-shot transfer to NOD is claimed; only the image-only generator adapter transfers without retraining.

---

## P2 — Genuine Spatial Information Investigation (Complete)

Evidence file: `docs/evidence/stage6/s6_p2_log_extract.txt` (reproducible identically across two consecutive runs on `sub-01` `val_multirep` averaged EEG, `n = 2,977` locked held-out images).

| Target Representation | UBM-Token Spatial Head | Semantic-Only Expansion (`SemanticToSpatialMLP`) | Paired Delta (UBM − SemOnly) | Paired 95% Bootstrap CI (`n = 2,977`) | Verdict |
|---|---:|---:|---:|---|---|
| **DINOv2-L16 `2×2` within-image residual** (global patch mean removed) | `82.43%` (Top-1 `63.42%`) | **`84.41%`** | `-1.98 pp` | `[-2.60, -1.36]` pp | Semantic-template dominated — UBM head does **not** beat semantic expansion |
| **DINOv2-L16 `4×4` within-image residual** (global patch mean removed) | `76.63%` (Top-1 `23.07%`) | **`79.62%`** | `-3.00 pp` | `[-3.37, -2.63]` pp | Semantic-template dominated — UBM head does **not** beat semantic expansion |
| **Direct 74-dim low-level appearance** (`4×4` lum, `4×4` RGB, `4×4` Sobel edge, contrast/color) | **`r = 0.3188`** | `r = 0.2985` | **`+0.0203`** | **`[+0.0111, +0.0295]`** | **Genuine incremental non-semantic visual information in UBM EEG tokens!** |
| **Joint Semantic + `4×4` Spatial LP-LoRA Backbone** (single-trial holdout) | Sem `84.22%`, `4×4` loc `62.31%`, res loc `66.81%` | Canonical semantic-only LP-LoRA: Sem `85.49%` | Sem `-1.27 pp` | — | Joint `4×4` DINOv2-L16 supervision slightly hurts semantic retrieval |

### Key Takeaway Driving Architectural Revision
- On `DINOv2-Large layer 16` (a deep semantic visual layer), even after subtracting each image's global patch mean, `2×2` and `4×4` patch grids remain heavily predictable from the global semantic category vector alone — so a standalone `SpatialAttentiveHead` on semantic-adapted UBM tokens lags `SemanticToSpatialMLP`.
- In contrast, **low-level spatial appearance features (`74-dim` luminance / RGB / Sobel edges / contrast)** show a **statistically significant, strictly positive gain (`+0.0203`, 95% CI `[+0.0111, +0.0295]`)** for UBM EEG tokens over the semantic-only baseline across `2,977` held-out images.
- This indicates that **spatial fidelity should not be built on deep DINOv2-L16 `4×4` patches mapped through an SDXL VAE latent adapter**, and instead motivates investigating:
  1. Earlier / low-level visual targets (e.g., early ViT/ConvNeXt spatial layers or explicit retinotopic luminance/edge/color maps) paired with **earlier UBM layers or frozen/unadapted UBM tokens** (since semantic LP-LoRA suppresses non-semantic low-level variance), and
  2. Conditioning mechanisms (e.g., lightweight ControlNet/T2I-Adapter/edge-luminance conditioning or decoupled low-level + semantic heads) that inject **verified non-semantic signal** rather than redundant semantic templates.

---

## P3–P6 Implementation Status (Ready on Branch, GPU Execution Paused Pending Architectural Changes)

All Stage 6 library modules, CLI extensions, experiment drivers, and unit tests are implemented, tested locally (`tests/test_stage6.py`), and preserved on branch `dev/ubm-minimal`:
- `src/mindseye/stage6_protocol.py` — P0.1 cross-subject reserved partitioning & leakage audit, P0.2 `SubjectGeometryRegistry`, P0.3 strict artifact compatibility.
- `src/mindseye/stage6_spatial.py` — P0.4 spatial artifact bundle export/reload, P2 `SpatialAttentiveHead`, `SemanticToSpatialMLP`, `SpatialAppearanceHead`, 74-dim low-level appearance extractor, within-image residual evaluator, P3 `SpatialLatentAdapter`.
- `src/mindseye/stage6_streaming.py` — P5 causal `CausalUBMPreprocessor` (past-only `sosfilt` bandpass + notch + causal resample + rolling IQR), `StreamingEEGBuffer`, `slerp_latents`, `adaptive_denoise_strength`, P6 pre-encoding `OPENBCI_32_CHANNELS` montage reduction.
- `scripts/benchmark_stage6_nod_curves.py` — P1 matched NOD/THINGS learning curves (**run complete**).
- `scripts/run_stage6_spatial_p2_p3.py` — P2 spatial residual/appearance/joint-backbone (**P2 run complete**; P3 VAE generation intentionally paused prior to architectural revision; fp32-safe SDXL VAE encoding/decoding + intermediate caching included).
- `scripts/run_stage6_multisubject_p4.py` — P4 subject-aware training (`single`, `shared`, `subject_readout`, `subject_norm_lora`, held-out `sub-02` calibration curve) wired to the verified P0.1 cross-subject caches already stored on `/workspace/things-eeg2/stage6-neuro-cache/`.
- `scripts/run_stage6_chronological_p5_p6.py` — P5 real chronological continuous `.fif` replay + latency benchmark + controls, and P6 pre-encoding 32-channel OpenBCI simulation.
- `tests/test_stage6.py` — unit & regression suite covering P0–P6.
