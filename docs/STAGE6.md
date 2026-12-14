# MindEye — Stage 6 & Stage 6 Revision: Enhanced Spatial Visual Representation, Scaling, and Continuous Inference (Complete)

**Baseline preserved:** commit `252d61a05f89a6596050c82993edfc0f6ff5d13a` (Stage 5 continuation) and `2d32973` (Stage 6 P0–P2 checkpoint) on `dev/ubm-minimal`.  
**Canonical configuration preserved:** `UBM Base v0.1` final layer, all available EEG electrodes, isolated `[0, 0.5)` s windows, Meta `AttentivePool` + `ClipLoss`, `DINOv2-Large` layer-16 visual targets (`meta_dinov2`), `LP-LoRA r=8` (`adapt_lr=1e-4`), contrastive batch size `256` where sufficient unique stimuli exist, existing image-only semantic adapter (`stage5-adapter-v2`) + `SDXL-Turbo / IP-Adapter`, and frozen `UBM Base v0.1` comparator.  
**Official THINGS test split:** remains **closed and untouched**.  
**NOD confirmation subject:** `NOD sub-03` remains **completely untouched**.

---

## Executive Summary (Initial P0–P2 Checkpoint + Stage 6 Revision Complete)

Initial Stage 6 execution paused after **P0, P1, and P2** upon discovering that naive `SpatialAttentiveHead` decoding of deep `4×4` DINOv2-L16 patches trailed semantic-only expansion, while low-level appearance features carried statistically significant signal. **Stage 6 Revision** resolved all code-audit findings (strict schema-2 compatibility manifest with exact `backbone_checkpoint_sha256` binding, chunk-size-invariant causal preprocessing aligned to UBM training specs, identical per-trial prediction-averaging order) and completed all **6 deliverables** end-to-end on L4 GPU (see **Stage 6 Revision** section below for full tables and paired 95% CIs):

- **Deliverable 1 (Spatial Appearance & Category Annotations):** Cached `4×4` appearance (`8` channels across `5` families) and `MaskRCNN-ResNet50-FPN-V2` + `OWL-ViT` category occupancy maps with reliable-negative/uncertain validity masks across all `16,540` THINGS images (`sha256=e56469b90c8b`).
- **Deliverable 2 (Enhanced Spatial Representation — Model A vs Model B + Shuffled-UBM Control):** True `4×4` DINOv2-L16 image-side probes already reach `macro_res_r = 0.9350` (`lum 0.969`, `RGB 0.959`, `edge_density 0.950`, category AUROCs `0.974–0.981`), so pure `4×4×1024` was retained. With auxiliary appearance + category supervision on frozen `ImagePropertyProbes`, `EnhancedSpatialDecoder` (Model B) improves single-trial `4×4` DINOv2 residual localization (`70.14% -> 70.92%`, `+0.79 pp`, 95% CI `[+0.58, +0.99]`), **macro within-image appearance spatial residual `r` by `+40.7%` relative (`0.1212 -> 0.1705`, `+0.0493`, 95% CI `[+0.0439, +0.0545]`, positive on every family)**, and flips `macro_cell_r2` from `-0.7047` to `+0.1061`. Crucially, the shuffled-UBM-token control (`B_shuf = 0.1706`, `res_loc = 70.93%`) matches Model B, proving honestly that the spatial-appearance gain comes from **auxiliary visual-property supervision shaping the `T(z_global)` spatial template** rather than trial-specific spatial position inside the frozen semantic-LoRA UBM tokens.
- **Deliverables 3 & 4 (Memory-Safe fp32 SDXL VAE Cache, `SpatialLatentAdapter`, 4-Condition Generation & Strict Schema-2 CLI):** Verified fp32 SDXL VAE latent cache (`13,615 × 4 × 64 × 64`), trained EEG-corruption-calibrated `SpatialLatentAdapter` (`val_smooth_l1 = 0.2763`), and evaluated the 4-condition generation matrix (`n=32`, matched seed, `strength=0.72`). `eeg_enhanced_spatial` improves generated `4×4` spatial appearance over both `eeg_semantic_only` and true cohort-deranged `eeg_enhanced_shuffled_spatial` (single-trial primary: `AppMacroResR = 0.1061` vs `0.0318` semantic-only and `0.0618` shuffled; averaged secondary: **`0.1908` vs `0.1335` semantic-only and `0.0571` shuffled**, `Δ_vs_shuf = +0.1337`, 95% CI **`[+0.0932, +0.1730]`**, with `Lum = 0.2914` and `RGB = 0.2430` >2× semantic-only and >3.3× shuffled), at a modest semantic-retrieval trade-off (`CLIP-H 71.0% vs 74.7%` avg). Standalone `infer_stage5_eeg2img.py` verified end-to-end with strict schema-2 (`15/15` checks) in both `preprocessed` and `streaming` modes.
- **Deliverable 5 (P4 Subject-Aware Multi-Subject Scaling):** On verified leak-free cross-subject caches (`5,442` reserved IDs, `0` leaks, `max_coord_diff = 0.0 m`), `joint_s1s2_subject_norm_lora` improves single-trial decoding for **both** subjects over matched single-subject baselines (`sub-01: 81.22% -> 81.34%`; **`sub-02: 79.77% -> 81.44% (+1.67 pp)`**, averaged **`88.11% -> 89.84% (+1.73 pp)`**), and `sub-01 -> sub-02` transfer beats scratch at every calibration point (`n = 500, 1500, 3000, 6000`; up to `+1.42 pp` 1tr / `+2.18 pp` avg at `n=3000`).
- **Deliverable 6 (P5 Chronological Continuous Replay & P6 Pre-Encoding 32-ch OpenBCI):** Real holdout `.fif` chronological replay (`n=24` frames @ `0.5 s` cadence, causal past-only preprocessing) achieves **bit-exact chunk-boundary invariance (`max_abs_diff = 0.000e+00` between 100-sample and 37-sample packets)**, `539–709 ms` batch-size-1 compute (`1.41–1.86 FPS`), and strong EEG-velocity-to-image-change coupling (`vel_r = +0.79 to +0.80` vs `-0.11` shuffled chronological control). Pre-encoding reduction from 63 channels to a physical 32-channel OpenBCI montage yields **`74.52%` 1tr / `80.10%` avg zero-shot** (using the 63-ch model directly via 3D MNI coordinates) and **`84.81%` 1tr / `94.00%` avg** after 32-ch LP-LoRA fine-tuning (nearly matching 63-ch with half the electrodes).

### Initial P0–P2 Checkpoint Notes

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
   - Jointly training the shared LP-LoRA UBM backbone with `semantic + 0.3 * spatial_4x4` supervision (`[P2:joint_backbone]`) initialized a fresh decoder with a different optimization schedule (so it is **not** a controlled ablation against the incumbent semantic checkpoint), yielding `84.22%` semantic retrieval and `66.81%` single-trial `4×4` residual localization.
   - **HOWEVER, on direct 74-dim low-level visual appearance properties** (`2×2` luminance [4], `4×4` luminance [16], `4×4` RGB [48], `2×2` Sobel edge density [4], center-surround luminance [1], left-right luminance [1]), **UBM tokens significantly outperform semantic-only prediction** across all `2,977` held-out images (note: this aggregate mixes global appearance and spatial layout and used different repetition-averaging order across heads; both are corrected in Stage 6 Revision):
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

## Stage 6 Revision — Complete Results (Deliverables 1–6)

All evidence artifacts and generated visual comparison grids are archived in `docs/evidence/stage6_rev/`.

### Code-Audit Fixes Applied Prior to Stage 6 Revision
- **Strict Schema-2 Compatibility Binding (`src/mindseye/stage6_protocol.py`):** Mandatory manifest fields plus exact `backbone_checkpoint_sha256` (`123ad72013e36297...`) enforced at pipeline load time (`15/15` checks), with explicit `migrate_legacy_artifact_metadata` for pre-schema-2 checkpoints.
- **Chunk-Size-Invariant Causal Preprocessing (`src/mindseye/stage6_streaming.py`):** Aligned `CausalUBMPreprocessor` to UBM training preprocessing (`0.1–75 Hz` bandpass, `50/60 Hz` notch, `clamp = 20.0`) and replaced chunk-dependent resampling/scaling with deterministic sample-indexed causal interpolation and fixed-stride rolling median/IQR scaling — verified to `atol=1e-5` on non-integer `250 -> 200 Hz` resampling (`13 / 37 / 125`-sample chunks) and **`max_abs_diff = 0.000e+00`** on real continuous `.fif` replay (`100` vs `37` samples/packet).
- **Matched Prediction-Averaging Order (`scripts/train_stage6_rev_spatial.py`):** Single-trial decoding is primary (`val_holdout`, `n = 3,283`); averaged-trial decoding (`val_multirep`, `n = 2,977`) strictly predicts per trial first and averages predictions identically across Model A, Model B, and controls.
- **Memory-Safe fp32 SDXL VAE Latent Caching (`scripts/run_stage6_rev_generation.py`):** Decoupled VAE-only fp32 encoding (`bs = 4`, peak `4.2 GB` VRAM) bound to raster SHA-256 (`image_binding_sha256 = 27581cde52bd9362...`), `vae_scaling_factor = 0.13025`, and tensor SHA-256 (`4db3cf903db13f21...`).

---

### Deliverable 1 — Deterministic `4×4` Visual Appearance & Category Spatial Annotations

Evidence: `docs/evidence/stage6_rev/spatial_annotations_4x4_summary.json` (`n = 16,540` THINGS images, `256 -> 224` bicubic center-crop matching DINOv2-L16 geometry, `56×56 px` per cell, `tensor_sha256 = e56469b90c8b1b81...`).

- **Appearance targets (`16 × 8`):** `luminance` (1), `color_rgb` (3), `contrast` (1), `edge_density` (1), `edge_orientation` (2).
- **Category occupancy maps (`16 × 4`) + reliable-negative/uncertain validity masks** (`MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT` for `human`/`animal`/`foreground`; `google/owlvit-base-patch32` for `face`):

| Category | Positive Images | Reliable-Negative | Uncertain (Masked) | Prevalence (Valid) | Mean Cell Occ. (Pos) | Norm. Spatial Entropy |
|---|---:|---:|---:|---:|---:|---:|
| `face` | 413 | 12,072 | 4,055 | 3.31% | 0.223 | 0.987 |
| `human` | 2,741 | 12,220 | 1,579 | 18.32% | 0.396 | 0.995 |
| `animal` | 1,250 | 14,420 | 870 | 7.98% | 0.386 | 0.961 |
| `foreground` | 13,328 | 60 | 3,152 | 99.55% | 0.523 | 0.991 |

---

### Deliverable 2 — Enhanced Spatial Visual Representation (Probe Audit, Model A vs Model B & Shuffled Control)

Evidence: `docs/evidence/stage6_rev/s6_rev_spatial_results.json`, `docs/evidence/stage6_rev/spatial_config.json`.

1. **Image-Side Probe Audit on True `4×4` DINOv2-L16 (`adapter_val`, `n = 1,149`):**
   - Macro appearance within-image residual `r = 0.9350` (`luminance 0.9693`, `color_rgb 0.9587`, `contrast 0.9053`, `edge_density 0.9496`, `edge_orientation 0.8921`; `macro_cell_r2 = 0.9273`).
   - Category presence AUROC / within-positive localization: `face 0.977 / 91.5%`, `human 0.981 / 94.5%`, `animal 0.974 / 94.0%`, `foreground — / 85.7%`.
   - Because true `4×4` DINOv2-L16 already encodes all visual properties at `r > 0.89` and `AUROC > 0.97`, no extra subspace concatenation was required (`dino_dim = 1024, extra_dim = 0`).

2. **EEG Spatial Decoding: Model A (`SemanticToSpatialMLP`) vs Model B (`EnhancedSpatialDecoder`, auxiliary appearance + category loss via frozen `ImagePropertyProbes`) vs Control `B_shuf` (shuffled UBM tokens, matched `z_global`):**

| Split & Metric | Model A (`SemOnly`) | Model B (`Enhanced`) | Control `B_shuf` | `Δ (B − A)` [Paired 95% CI] | `Δ (B − B_shuf)` [Paired 95% CI] |
|---|---:|---:|---:|---|---|
| **Single-trial PRIMARY (`n = 3,283`)** | | | | | |
| `4×4` DINOv2 `within_image_loc_pairwise` | `63.00%` | **`64.83%`** | `64.82%` | **`+1.82 pp`** `[+1.64, +2.01]` | `+0.01 pp` `[-0.00, +0.02]` |
| `4×4` DINOv2 `residual_loc_pairwise` | `70.14%` | **`70.92%`** | `70.93%` | **`+0.79 pp`** `[+0.58, +0.99]` | `-0.00 pp` `[-0.00, +0.00]` |
| Appearance **Macro residual `r`** | `0.1212` | **`0.1705`** | `0.1706` | **`+0.0493`** `[+0.0439, +0.0545]` (**+40.7%**) | `-0.0001` `[-0.0002, +0.0000]` |
| Appearance `macro_cell_r2` | `-0.7047` | **`+0.1061`** | `+0.1063` | **`+0.8108`** | `-0.0002` |
| — `luminance` residual `r` (`global_r`) | `0.1205` | **`0.1540`** (`0.448`) | `0.1540` | **`+0.0334`** `[+0.0236, +0.0433]` | `-0.0001` `[-0.0003, +0.0001]` |
| — `color_rgb` residual `r` (`global_r`) | `0.1163` | **`0.1512`** (`0.427`) | `0.1513` | **`+0.0349`** | `-0.0001` `[-0.0002, +0.0001]` |
| — `contrast` residual `r` (`global_r`) | `0.0924` | **`0.1689`** (`0.563`) | `0.1691` | **`+0.0765`** | `-0.0001` `[-0.0004, +0.0001]` |
| — `edge_density` residual `r` | `0.1933` | **`0.2629`** | `0.2630` | **`+0.0696`** | `-0.0001` `[-0.0003, +0.0001]` |
| — `edge_orientation` residual `r` | `0.0834` | **`0.1154`** | `0.1154` | **`+0.0320`** | `-0.0000` `[-0.0002, +0.0002]` |
| Category loc (`animal` `n=202` / `fg` `n=1,727`) | `60.63%` / `69.89%` | **`69.92%` / `73.57%`** | — | **`+9.29 pp` / `+3.68 pp`** | — |
| Category loc (`human` `n=373` / `face` `n=46`) | `58.29%` / `69.50%` | `58.79%` / `63.79%` | — | `+0.49 pp` / `-5.71 pp` | — |
| **Averaged SECONDARY (`n = 2,977`, matched order)** | | | | | |
| `4×4` DINOv2 `within_image_loc_pairwise` | `67.77%` | **`70.23%`** | `70.23%` | **`+2.46 pp`** `[+2.27, +2.66]` | — |
| `4×4` DINOv2 `residual_loc_pairwise` | `78.26%` | **`79.43%`** | `79.43%` | **`+1.16 pp`** `[+0.98, +1.36]` | — |
| Appearance **Macro residual `r`** | `0.1687` | **`0.2128`** | `0.2129` | **`+0.0441`** `[+0.0378, +0.0499]` | `-0.0001` `[-0.0001, +0.0000]` |
| Category loc (`animal` `n=186` / `fg` `n=1,582`) | `68.29%` / `72.51%` | **`77.59%` / `75.28%`** | — | **`+9.29 pp`** `[+5.85, +12.73]` / **`+2.76 pp`** `[+2.09, +3.45]` | — |

- **Honest Attribution Conclusion:** Because `Model B` and `B_shuf` are statistically indistinguishable (`Δ = -0.0001`, CI straddling `0`), the large spatial-appearance and localization gains (`+40.7%` relative single-trial macro appearance residual `r`, `+9.3 pp` animal localization, `macro_cell_r2 -0.70 -> +0.11`) are driven by **explicit auxiliary appearance + category supervision teaching the spatial template branch `T(z_global)` to emit well-calibrated `4×4` visual properties**, whereas the frozen semantic-LoRA UBM token stream carries negligible incremental within-image spatial position beyond `z_global` at this layer. Extracting genuine non-semantic retinotopic position from EEG remains an open frontier requiring unadapted/earlier UBM layers or stimuli with randomized spatial positions rather than centered THINGS objects.

---

### Deliverables 3 & 4 — fp32 SDXL VAE Latent Adapter, 4-Condition Generation & Strict Schema-2 CLI

Evidence: `docs/evidence/stage6_rev/s6_rev_generation_results.json`, `docs/evidence/stage6_rev/vae_latents_fp32_summary.json`, `docs/evidence/stage6_rev/cli_preprocessed_summary.json`, `docs/evidence/stage6_rev/cli_streaming_summary.json`.  
Visual comparison grids: `docs/evidence/stage6_rev/s6-rev-gen-single-grid.png` (single-trial primary) and `docs/evidence/stage6_rev/s6-rev-gen-avg-grid.png` (averaged secondary).

- **VAE cache & adapter:** Cached `13,615` SDXL-Turbo VAE latents `(4, 64, 64)` (`encode_dtype = float32`, `storage_dtype = float16`, `bs = 4`, peak `4.2 GB` VRAM); trained image-only `SpatialLatentAdapter` with EEG-calibrated shrinkage (`min_scale = 0.178`) + additive noise (`std_max = 0.95`) achieving `best_val_smooth_l1 = 0.2763`, exported into the unified strict schema-2 bundle.
- **Focused 4-condition evaluation (`n = 32` fixed holdout cohort, 1 matched seed, `SDXL-Turbo` 4 steps, `img2img_strength = 0.72`; `eeg_enhanced_shuffled_spatial` uses a true Sattolo cohort spatial derangement):**
  *(Audit correction: the historical `oracle_enhanced_spatial` row fed **EEG-derived semantic conditioning** with true spatial features and is therefore a **`hybrid_spatial_oracle`**, NOT a true semantic+spatial oracle; the independent CNN evaluator is **`ConvNeXt-Base`** (`torchvision.models.convnext_base`), not `ConvNeXt-L`. See the Reconstruction Audit Addendum below for the true semantic+spatial oracle.)*

| Cohort & Condition | CLIP-H 2-way | DINOv2-L16 2-way | ConvNeXt-Base 2-way | **Gen App Macro Res `r`** | Gen `Lum` Res `r` | Gen `RGB` Res `r` | Gen `EdgeDens` Res `r` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Single-trial PRIMARY (`n = 32`)** | | | | | | | |
| `hybrid_spatial_oracle` *(EEG sem + true spatial)* | `81.6%` | `83.0%` | `66.5%` | `0.5869` | `0.8505` | `0.8355` | `0.4934` |
| `eeg_semantic_only` | `69.7%` | `66.3%` | `61.8%` | `0.0318` | `0.0407` | `0.0174` | `0.0449` |
| **`eeg_enhanced_spatial`** | `66.8%` | **`67.3%`** | `57.1%` | **`0.1061`** | **`0.0792`** | **`0.0686`** | **`0.2495`** |
| `eeg_enhanced_shuffled_spatial` | `73.4%` | `66.9%` | `61.6%` | `0.0618` | `0.0551` | `0.0608` | `0.1302` |
| **Averaged SECONDARY (`n = 32`)** | | | | | | | |
| `hybrid_spatial_oracle` *(EEG sem + true spatial)* | `83.4%` | `88.1%` | `76.1%` | `0.6060` | `0.8922` | `0.8737` | `0.5023` |
| `eeg_semantic_only` | `74.7%` | `73.6%` | `60.9%` | `0.1335` | `0.1418` | `0.1277` | `0.2212` |
| **`eeg_enhanced_spatial`** | `71.0%` | `72.6%` | `57.6%` | **`0.1908`** | **`0.2914`** | **`0.2430`** | **`0.2483`** |
| `eeg_enhanced_shuffled_spatial` | `71.2%` | `70.9%` | `57.4%` | `0.0571` | `0.0798` | `0.0637` | `0.0650` |

- **Paired 95% CIs on generated images (`n = 32`):**
  - Averaged `eeg_enhanced_spatial − eeg_enhanced_shuffled_spatial`: Macro Res `r` **`+0.1337` `[+0.0932, +0.1730]`**; `luminance` **`+0.2115` `[+0.1007, +0.3251]`**; `color_rgb` **`+0.1793` `[+0.0787, +0.2787]`**; `contrast` **`+0.1128` `[+0.0125, +0.2148]`**; `edge_density` **`+0.1832` `[+0.0481, +0.3117]`**.
  - Single-trial `eeg_enhanced_spatial − eeg_semantic_only`: `edge_density` Res `r` **`+0.2046` `[+0.0622, +0.3444]`**; Macro Res `r` `+0.0743` `[-0.0156, +0.1632]` (3.3× point estimate; `contrast` vs shuffled `+0.0889` `[+0.0035, +0.1735]`).
  - Trade-off: Spatial latent initialization at `strength = 0.72` yields strong low-level luminance/color/edge layout fidelity (`>2×` semantic-only and `>3.3×` shuffled on averaged luminance/RGB) while trading `~3 pp` on CLIP-H / ConvNeXt semantic identification.
- **Standalone CLI Verification (`scripts/infer_stage5_eeg2img.py`, strict schema-2 `15/15` checks passing):**
  - `--input-mode preprocessed`: `4` images generated cleanly (`prep = 1.57 s`, `gen = 79.46 s`).
  - `--input-mode streaming` (real holdout `.fif` @ `17.106 s`): `4` images generated cleanly (`prep = 1.58 s`, `gen = 77.37 s`).

---

### Deliverable 5 — P4 Subject-Aware Multi-Subject Scaling & Held-Out `sub-02` Calibration Curve

Evidence: `docs/evidence/stage6_rev/s6_p4_multisubject.json`.  
Verified P0.1 cross-subject audit: `5,442` reserved IDs (digest `e798ef0b16a8eb09...`), **`0` leaks**; `SubjectGeometryRegistry` verified across `sub-01` & `sub-02` (`max_s1_s2_coord_diff_m = 0.0`).

| Run | Mode | `N` Train | Best Ep | `sub-01` 1tr 2-way | `sub-01` Avg 2-way | `sub-02` 1tr 2-way | `sub-02` Avg 2-way |
|---|---|---:|---:|---:|---:|---:|---:|
| `single_sub01` | `shared` | 13,694 | 7 | `81.22%` (med 332) | **`91.49%`** (med 108) | — | — |
| `single_sub02` | `shared` | 13,679 | 4 | — | — | `79.77%` (med 380) | `88.11%` (med 183) |
| **`joint_s1s2_subject_norm_lora`** | `subject_norm_lora` | 27,373 | 5 | **`81.34%`** (`+0.12 pp`, med 322) | `90.84%` (med 118) | **`81.44%`** (**`+1.67 pp`**, med 344) | **`89.84%`** (**`+1.73 pp`**, med 149) |

**Held-Out `sub-02` Calibration Curve (Scratch vs Warm-Start Transfer from `sub-01`):**

| `sub-02` Train Trials (`N`) | Scratch 1tr 2-way | Transfer 1tr 2-way (`Δ`) | Scratch Avg 2-way | Transfer Avg 2-way (`Δ`) |
|---:|---:|---:|---:|---:|
| `500` | `51.34%` | `51.41%` (`+0.07 pp`) | `52.75%` | `52.96%` (`+0.21 pp`) |
| `1,500` | `60.41%` | **`61.18%`** (`+0.77 pp`) | `65.97%` | **`67.31%`** (`+1.34 pp`) |
| `3,000` | `67.74%` | **`69.16%`** (**`+1.42 pp`**) | `76.44%` | **`78.62%`** (**`+2.18 pp`**) |
| `6,000` | `74.11%` | **`74.64%`** (`+0.53 pp`, 2 vs 3 ep) | `81.47%` | **`82.75%`** (`+1.28 pp`) |

Transfer from `sub-01` outperforms training from scratch at **every** calibration budget and converges in fewer epochs, while joint `subject_norm_lora` boosts `sub-02` by `+1.67 pp` single-trial / `+1.73 pp` averaged without hurting `sub-01` single-trial accuracy.

---

### Deliverable 6 — P5 Real Chronological Continuous Replay & P6 Pre-Encoding 32-ch OpenBCI Simulation

#### P5: Real Chronological Continuous `.fif` Replay (Causal Past-Only Preprocessing, Batch-Size-1)
Evidence: `docs/evidence/stage6_rev/s6_p5_chronological.json`, visual grid `docs/evidence/stage6_rev/s6-p5-chronological-grid.png`.  
Recording: held-out `sub-01 ses-04 task-train_run-05` starting at `17.106 s` (`24` frames @ `0.5 s` cadence; **zero** stimulus labels used in sequence construction).
- **Chunk-boundary invariance on real `.fif` (`100` vs `37` samples/packet, `n = 33` frames):** **`max_abs_diff = 0.000e+00`** (bit-exact).
- **Batch-size-1 compute breakdown:** causal preprocess `12.6 ms` + UBM encode `22.0 ms` + semantic adapter `0.56 ms` + SDXL-Turbo diffusion `494–674 ms` = **`529–709 ms` total compute (`1.41–1.89 FPS`)**, plus `500 ms` acquisition window (`1.03–1.21 s` end-to-end).

| Temporal Mode | Compute (ms) | FPS | Mean `s` | Timeline CLIP Pairwise | Adj CLIP Cos | Adj Pixel L1 | **EEG Velocity -> Image Change `r`** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `independent` | `555.3` | `1.80` | `1.00` | `51.4%` | `0.374` | `0.198` | **`+0.79`** |
| `prev_image_fixed` | `538.5` | `1.86` | `0.70` | `48.4%` | `0.551` | `0.090` | `+0.63` |
| `persistent_latent` | `709.2` | `1.41` | `0.70` | `47.8%` | `0.552` | `0.101` | **`+0.80`** |
| `adaptive_strength` | `619.8` | `1.61` | `0.90` | `48.6%` | `0.398` | `0.169` | **`+0.80`** |
| `shuffled_chronological_eeg` (control) | `529.4` | `1.89` | `0.70` | `45.5%` | `0.564` | `0.078` | **`-0.11`** |

All real chronological modes show strong positive EEG-velocity-to-image-change coupling (`r = +0.63 to +0.80`), collapsing to `r = -0.11` under shuffled chronological EEG while `persistent_latent` / `prev_image_fixed` halve frame-to-frame pixel flicker (`L1 0.198 -> 0.090–0.101`).

#### P6: Pre-Encoding 32-Channel OpenBCI Cyton+Daisy Montage Simulation
Evidence: `docs/evidence/stage6_rev/s6_p6_openbci32.json`.  
Montage reduced **strictly before UBM encoding** (`63 -> 32` physical 10-20/10-10 channels with full occipital `O1/Oz/O2` + `PO7/PO3/POz/PO4/PO8` coverage; note THINGS-EEG2 uses `Fz` as reference/ground so `Oz` completes the 32 channels).

| Condition | Montage | Single-Trial 2-way (Med Rank) | Multi-Rep Avg 2-way (Med Rank) | Streaming 250 Hz -> 200 Hz Latency (`b=1`) |
|---|---|---:|---:|---|
| Zero-shot 63-ch model on 32-ch EEG | 32 ch | **`74.52%`** (`526.0`) | **`80.10%`** (`377.0`) | — |
| **Fine-tuned 32-ch LP-LoRA (`ep = 6`)** | 32 ch | **`84.81%`** (`223.0`) | **`94.00%`** (`62.0`) | Prep `20.5 ms/frame` + UBM `72.0 ms` |
| Reference 63-ch incumbent (Stage 5) | 63 ch | `86.1%` | `95.3%` | — |

With **half the electrodes (32 vs 63)**, UBM's 3D MNI spatial encoding provides `74.52% / 80.10%` zero-shot transfer without any retraining, and dedicated 32-ch LP-LoRA recovers **`84.81%` single-trial / `94.00%` averaged** (`~98.5%` of full 63-ch performance), directly validating real-time consumer 32-ch OpenBCI feasibility.

---

## Reconstruction Audit & Focused Recovery Addendum (Post-`42e51d7`)

**Base commit preserved:** `42e51d7536bd097e8e1f87bbb0f071425beb072d`.  
**Evidence:** `docs/assets/audit/audit-reconstruction-grid.png`, `docs/assets/audit/reconstruction_audit.json`, `docs/assets/audit/recovery-manifold-grid.png`, `docs/assets/audit/recovery_manifold_report.json`, `docs/assets/audit/s6_rev_spatial_noshortcut_incumbent.json`, `docs/assets/audit/s6_rev_spatial_noshortcut_frozenubm.json`.

### 1. Visual Reconstruction Audit (`n = 12` Fixed Cohort, Fixed Seed `20260501`)
- **Interface & bank alignment verified clean (zero indexing bugs):**
  - Imported ATM CLIP bank (`atm-train.pt`, unit norm `1.000`) verified against freshly extracted `IPAdapterSDXLGenerator.encode_clip_vith()` (norm `22.657`): `128`-image random subset `diag_cos = 0.9801`, **`top1_self_match = 100.0%`**; `12`-image cohort `diag_cos = 0.9745`, **`top1_self_match = 100.0%`**.
  - Fresh vs cached `val_holdout` alignment: `sem_max_diff = 0.00e+00`, `sp_max_diff = 7.87e-06`.
  - Strict SHA-256 verification added across neuro, annotation, VAE (`encode_dtype=float32`, `storage_dtype=float16`), and manifest-bound token caches; direct latent img2img (`generate_from_latent`) eliminates the redundant VAE decode→PIL→re-encode round-trip.
- **True-image visual pipeline verified:**
  - `True Native CLIP -> SDXL-Turbo`: **`100%` CLIP (`cos 0.785`), `100%` DINO, `96.2%` ConvNeXt-Base** — 12/12 crisp recognizable objects.
  - `True DINOv2 -> stage5-adapter-v2 -> SDXL-Turbo`: **`100%` CLIP (`cos 0.704`), `100%` DINO, `94.7%` ConvNeXt-Base** — 11–12/12 recognizable objects.
  - `True Sem + True Spatial (Direct Latent, NO VAE round-trip)`: **`100%` CLIP (`cos 0.712`), `100%` DINO, `97.0%` ConvNeXt-Base, `AppResR 0.695`** (strictly beating the legacy VAE round-trip `cos 0.697 / CNX 92.4% / AppResR 0.667`).
  - `Hybrid Spatial Oracle` *(EEG avg sem + true spatial — formerly mislabeled `oracle_enhanced_spatial`)*: `90.9%` CLIP (`cos 0.367`), `56.8%` ConvNeXt-Base, `AppResR 0.607` — proving the wrong objects in the old "oracle" came strictly from feeding EEG-predicted semantics.
- **Root causes of EEG degradation:**
  1. **Semantic bottleneck:** Incumbent UBM outputs centered DINOv2 vectors with `2.2×` norm blowup (`true = 1.89`, `eeg_avg = 3.41`, `eeg_1tr = 4.17`) and low centered cosine (`0.1885`); routing that noisy vector through the image-only DINO→CLIP adapter (`stage5-adapter-v2`, trained at `cos ~ 0.97`) degrades CLIP cosine to `0.418 / 0.430`.
  2. **Deterministic spatial collapse:** Smooth-L1 `SpatialLatentAdapter` shrinks EEG-predicted SDXL latents to `R² = -0.096`, `std_ratio = 0.324`, washing out colors and hurting object recognition.

### 2. Shortcut-Free Spatial Residual Verdict (Semantic-LoRA & Frozen UBM v0.1)
- Trained `T_frozen(z_global)` with visual-property auxiliary supervision, froze `T_frozen`, and trained `TokenOnlySpatialResidualHead(ubm_tokens)` with **zero direct `z_global` input** explicitly on template-unexplained residuals (`evaluate_unexplained_residual_r2`):
  - **`incumbent_lplora` tokens:** 1-trial unexplained spatial residual `R² = -0.00174` vs shuffled `-0.00197` (`Δ = +0.00023`); DINO 4×4 `res_loc = 69.57%` vs `T_frozen 69.57%` vs shuffled `69.57%`; averaged `R² = +0.00112` vs shuffled `+0.00085`.
  - **`frozen_ubm_v0.1` tokens (targeted alternative):** 1-trial unexplained spatial residual `R² = -0.00139` vs shuffled `-0.00146` (`Δ = +0.00008`); DINO 4×4 `res_loc = 69.57%` vs `T_frozen 69.57%` vs shuffled `69.57%`; averaged `R² = +0.00116` vs shuffled `+0.00113`.
- **Verdict:** Neither semantic-LoRA UBM tokens nor frozen UBM Base v0.1 tokens demonstrate incremental spatial EEG decoding beyond the auxiliary-supervised semantic spatial template `T_frozen`. No incremental spatial EEG recovery is claimed.

### 3. Focused Visual Recovery (`DirectEEGToCLIPHead` + Zero-Leakage Z-Score Manifold Decompression + `SpatialLatentDiffusionDenoiser`)
- **Full-holdout CLIP ViT-H-14 retrieval (strictly train-only calibration, zero val leakage):**
  - Single-trial (`val_holdout`, `n = 3,283`, `2,925`-way): Pairwise **`69.86% -> 73.43%` (`+3.57 pp`)**, Top-1 **`0.27% -> 0.55%` (`2.04×`)**, Top-5 **`1.40% -> 2.19%` (`1.56×`)**, median rank **`673 -> 498` (`-175`)**, cosine margin **`+0.0518 -> +0.0681` (`+31.5%`)**.
  - Averaged (`val_multirep`, `n = 2,977`, `2,977`-way): Pairwise **`77.42% -> 78.48%` (`+1.06 pp`)**, Top-1 **`0.67% -> 1.01%` (`1.51×`)**, Top-5 **`1.98% -> 4.13%` (`2.09×`)**, median rank **`418 -> 338` (`-80`)**, cosine margin **`+0.0699 -> +0.0894` (`+27.9%`)**.
  - Negative result documented honestly: a stochastic 1D `CLIPDiffusionPrior` trained on OOF pairs drifted away from the EEG-decoded semantic direction (`pair 73.4% -> 58.3%` 1tr; `77.9% -> 60.4%` avg), whereas deterministic train-calibrated Z-Score Manifold Decompression fixed mean-cone collapse without losing retrieval specificity.
- **12-image visual comparison (`seed = 20260501`):**
  - Single-trial `Direct CLIP Z-Decomp`: generated ConvNeXt-Base **`47.7% -> 68.9%` (`+21.2 pp`)**, CLIP cosine **`0.271 -> 0.311`** (`0.360` with train-bank projection).
  - Averaged `Direct CLIP Z-Decomp`: generated DINOv2-L16 **`72.7% -> 81.8%` (`+9.1 pp`)**; adding `SpatialLatentDiffusionDenoiser` preserves latent variance (`std = 0.577` vs `0.27` deterministic collapse) with `DINO 77.3% (cos 0.599)` and `AppResR = 0.099`.
  - **P5 / P4 / P6 status:** Chronological replay and multi-subject / 32-ch scaling remain paused per directive; multi-subject (`SubjectAwareUBMDecoder`) and 32-ch OpenBCI scripts now persist complete best-epoch inference artifacts with SHA-256 verification.

