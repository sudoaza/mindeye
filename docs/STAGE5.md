# MindEye — Stage 5: Meta-Native UBM Decoding & Generative Conditioning

Stage 5 replaces Stage 4's frozen 8-electrode occipital ridge readouts with Meta's actual downstream EEG decoding architecture from [`facebookresearch/neuroai`](https://github.com/facebookresearch/neuroai) (pinned at commit `830d162108cb1220c4efaedae7d8bab268b3dff9`, MIT License) and follows the decoupled visual-feature / image-only-generator separation of [Brain Perception Decoder](https://github.com/facebookresearch/brain-perception-decoder).

All Stage 4 frozen ridge results and datasets remain preserved as historical baselines. The official 200-image THINGS-EEG2 test split remains strictly closed; all model selection and reporting use the strengthened recording-disjoint and stimulus-disjoint development protocol.

---

## 1. Pinned Upstream Implementation Audit (`facebookresearch/neuroai@830d162108cb1220c4efaedae7d8bab268b3dff9`)

Audited files in `/workspace/ref-neuroai`:

- `neuralbench-repo/neuralbench/modules.py` (`AttentivePool`, `AttentionBlock`, `MLP`)
- `neuralbench-repo/neuralbench/pl_module.py` (`DownstreamPLModule`, `_prepare_peft`, two-phase probe/adapt transitions)
- `neuralbench-repo/neuralbench/defaults/downstream_wrappers.yaml` (`frozen_no-agg_attentive`, `lplora-r8_no-agg_attentive`, `lpft_no-agg_attentive`)
- `neuralbench-repo/neuralbench/defaults/config.yaml`, `models/universal_brain_eeg.yaml`, `tasks/eeg/image/config.yaml`, `tasks/eeg/image/datasets/gifford2022.yaml`
- `neuraltrain-repo/neuraltrain/losses/losses.py` (`ClipLoss`)
- `neuraltrain-repo/neuraltrain/optimizers/base.py` (`OneCycleLR`, `TwoPhaseCosine`)
- `neuralbench-repo/neuralbench/metrics.py` & `metric_configs.py` (`InverseNormalizedRank`, `TopKAccuracy`, `retrieval_topk_100`)
- `neuralbench-repo/neuralbench/data.py` (DataLoader batch construction)

### Key verified contracts & audit findings

1. **UBM Base v0.1 (`facebook/universal-brain-base` @ `v0.1`):**
   - `85,371,520` parameters, 12 transformer layers, final contextualized layer (`dim = 768`), patch duration `0.5 s` (`100` samples at `200 Hz`).
   - All `63` THINGS-EEG2 electrodes with native MNI coordinates (`channel_positions_mni_m`) and channel identities; all valid electrode/time tokens passed to readout (`63` tokens for isolated `[0, 0.5)`, `126` tokens for isolated `[0, 1.0)`).
   - **LoRA target audit:** `48` `nn.Linear` layers match `["wq", "wk", "wv", "wo"]` across the 12 backbone blocks (`0` `nn.MultiheadAttention` modules). PEFT `LoraConfig(r=8, lora_alpha=16, lora_dropout=0.1)` adds exactly `589,824` trainable adapter parameters with verified non-zero gradient flow.
2. **Readout (`AttentivePool`):**
   - Single learned query (`1 × 768`), `8`-head cross-attention (`nn.MultiheadAttention`) with proper padding mask (`~valid_mask`) + `LayerNorm`, followed directly by a linear projection (`768 -> 1024`) — **no** additional transformer MLP block. Total readout parameters: `3,150,592`.
   - **Numerical parity verified against upstream `neuralbench.modules.AttentivePool`:** max abs diff **`0.000e+00`**.
3. **Visual supervision (`meta_dinov2`):**
   - `facebook/dinov2-large` (`AutoImageProcessor(do_rescale=False)` on `ToTensor()` RGB), `hidden_states` has 25 tensors (embeddings + 24 blocks), layer fraction `0.6667` -> `round(0.6667 * 24) = 16`, `mean` aggregation over all `257` tokens (CLS + 256 patches) -> `1024`-d vector.
   - Training-only `TargetStandardScaler` (`mean` and `std` fitted strictly on training split) saved with each artifact and inverted cleanly via `inverse_transform` prior to generative conditioning.
4. **Loss (`ClipLoss`) & duplicate-stimulus batch audit:**
   - Exact upstream EEG-image configuration: `ClipLoss(norm_kind="y", temperature=False, symmetric=False)` (normalizes candidate visual embeddings `y`, leaves predicted `x` magnitudes unconstrained, computes cross-entropy over `x @ y_norm.T`).
   - **Numerical parity verified against upstream `neuraltrain.losses.ClipLoss`:** max abs diff **`0.000e+00`**.
   - **Duplicate-stimulus false-negative audit:** Upstream `neuralbench/data.py` uses plain `shuffle=True` with no batch-level deduplication. On THINGS-EEG2 (where training images appear 3–4 times across sessions), plain random batching of size 64 produces **`13.6%` (`sub-01` 0.5s), `14.1%` (`sub-01` 1.0s), and `12.3%` (`sub-02` 0.5s)** batches containing duplicate stimulus identities that act as false negatives in `ClipLoss`. Stage 5 uses `UniqueStimulusBatchSampler` (`src/mindseye/stage5_ubm.py`) to guarantee **0%** duplicate stimulus IDs per contrastive batch.
5. **Training interface & artifact isolation:**
   - Dedicated training interface `UBMDownstreamModel` (`src/mindseye/stage5_ubm.py`) keeps live differentiable encoder forwards from verified preprocessed neural caches (`scripts/cache_stage5_neuro.py`) during LoRA and full fine-tuning (never training LoRA/AP-FT on cached frozen embeddings).
   - Frozen UBM checkpoint remains untouched; each Stage 5 artifact stores `readout.safetensors`, `target_scaler.safetensors`, optional `lora_adapter/` or `backbone.safetensors`, and `metadata.json`.
   - **VRAM benchmark on NVIDIA L4 (24 GB, `batch_size=64`, `bf16-mixed`):** `[0, 0.5)` frozen `0.50 GB`, LP-LoRA `2.40 GB`, AP-FT `3.49 GB`; `[0, 1.0)` frozen `0.59 GB`, LP-LoRA `4.73 GB`, AP-FT `4.86 GB`. All presets fit comfortably on a single L4 24 GB GPU.

---

## 2. Retrieval Benchmark Results

Evaluation splits (`ses-04/task-train_run-05` held out; zero recording and zero stimulus overlap with training):

- **Holdout single-trial (`val_holdout`):** strictly recording-disjoint and stimulus-disjoint single presentations (`sub-01` `[0, 0.5)`: 3,283 trials / 2,925 unique images; `sub-02` `[0, 0.5)`: 3,342 trials / 2,982 unique images).
- **Multi-repeat averaged (`val_multirep`):** strictly stimulus-disjoint presentations averaged across repeats (`mean ≈ 4.03–4.06` repeats/image; `sub-01`: 11,989 trials / 2,977 unique images; `sub-02`: 12,103 trials / 2,982 unique images).
- **100-way galleries:** mean ± std across 10 fixed, seeded 100-candidate galleries (matching Meta's `retrieval_topk_100` benchmark convention).
- **Model selection criterion:** validation `val_holdout` single-presentation full-gallery pairwise identification (`InverseNormalizedRank`), max 40 epochs, early stopping patience 10.
- **Standalone reload parity:** every artifact below passed standalone reload verification at **`0.000e+00`** max abs error in both scaled and native coordinates.

### Complete Stage 5 Retrieval Matrix

| Experiment | Subject | Window | Target | Preset | Trainable Params | Best Ep | Holdout 1-Trial Pair (Full) | Holdout Top-10 (Full) | Holdout Med Rank | Holdout 100-Way Top-1 / Top-5 | Multi-Rep Avg Pair (Full) | Avg Top-10 (Full) | Avg Med Rank | Avg 100-Way Top-1 / Top-5 | Shuffled Control |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage 4 ref (`pca768` ridge) | `sub-01` | `[-0.5,1.0)` p1 | `rae_large` | 8-elec ridge | — | — | 67.11% | 1.75% | 791.0 | — | — | — | — | — | 49.61% |
| **Step 1: Frozen Meta 0.5s** | `sub-01` | `[0, 0.5)` | `meta_dinov2` | `frozen_no-agg_attentive` | 3.15M | 5 | 83.60% | 5.82% | 268.0 | 10.57% / 36.18% | 92.49% | 14.11% | 92.0 | 24.00% / 59.00% | 50.22% |
| **Step 2: Frozen Meta 1.0s** | `sub-01` | `[0, 1.0)` | `meta_dinov2` | `frozen_no-agg_attentive` | 3.15M | 2 | 82.50% | 5.26% | 300.5 | 10.67% / 31.79% | 90.76% | 10.04% | 132.0 | 19.70% / 51.50% | 49.88% |
| **Step 3: Frozen RAE 0.5s** | `sub-01` | `[0, 0.5)` | `rae_large` | `frozen_no-agg_attentive` | 3.15M | 2 | 75.87% | 2.86% | 485.0 | 7.70% / 21.70% | 83.77% | 5.07% | 297.0 | 12.90% / 34.80% | 50.41% |
| **Step 4: LP-LoRA 0.5s (Canonical)** | `sub-01` | `[0, 0.5)` | `meta_dinov2` | `lplora-r8_no-agg_attentive` | 3.74M | 3 | **84.60%** | **6.94%** | **232.0** | **13.74% / 37.71%** | **93.35%** | **16.56%** | **76.0** | **27.50% / 65.70%** | 50.44% |
| **Step 5: AP-FT 0.5s** | `sub-01` | `[0, 0.5)` | `meta_dinov2` | `lpft_no-agg_attentive` | 88.52M | 4 | **84.80%** | **7.46%** | **229.0** | 13.07% / 36.65% | 93.08% | **17.43%** | 84.0 | **27.90%** / 61.80% | 50.36% |
| Stage 4 ref (`pca768` ridge) | `sub-02` | `[-0.5,1.0)` p1 | `rae_large` | 8-elec ridge | — | — | 66.12% | 1.81% | 832.0 | — | — | — | — | — | 50.46% |
| **Step 6a: Frozen Meta 0.5s** | `sub-02` | `[0, 0.5)` | `meta_dinov2` | `frozen_no-agg_attentive` | 3.15M | 4 | 83.00% | 5.86% | 303.0 | **11.24% / 34.60%** | **90.60%** | **11.33%** | **129.0** | **21.40% / 53.30%** | 49.76% |
| **Step 6b: LP-LoRA 0.5s** | `sub-02` | `[0, 0.5)` | `meta_dinov2` | `lplora-r8_no-agg_attentive` | 3.74M | 4 | **83.28%** | **6.01%** | **300.5** | 9.81% / 32.36% | 90.15% | 10.80% | 140.0 | 19.40% / 50.70% | 49.84% |

All matched-random (`49.42–50.31%`) and training-mean (`50.00%`) controls across every run sat cleanly at chance. All phase gradient audits confirmed zero backbone/LoRA gradients during the 3-epoch probe phase (`g_bb = 0.00, g_lora = 0.00`) and non-zero gradients upon unfreezing (`lplora` `g_lora = 4.65–4.75`, `lpft` `g_bb = 97.31`).

### Key empirical findings

1. **Massive jump from Meta's native readout + loss + 63 electrodes:** Even with a completely frozen UBM backbone, `frozen_no-agg_attentive` jumped **+16.49 pp** on `sub-01` (`67.11% -> 83.60%`) and **+16.88 pp** on `sub-02` (`66.12% -> 83.00%`), reducing full-gallery median rank by ~3× (`791 -> 268` on `sub-01`, `832 -> 303` on `sub-02`).
2. **Temporal window (`[0, 0.5)` vs `[0, 1.0)`):** Isolated `[0, 0.5)` outperformed `[0, 1.0)` on full-gallery single-trial (**+1.10 pp**), multi-rep averaged (**+1.73 pp**), averaged 100-way Top-1 (**+4.30 pp**), and averaged 100-way Top-5 (**+7.50 pp**) while halving token count and VRAM, with `[0, 1.0)` marginally higher only on single-trial 100-way Top-1 (`10.67%` vs `10.57%`). Note that minor EEG QC differences resulted in slightly different retained sample counts (`25,069 / 3,283` vs `25,085 / 3,286`). In THINGS-EEG2's 5 Hz RSVP stream (0.2 s SOA), `[0.5, 1.0)` overlaps 2–3 unrelated subsequent images.
3. **Visual target ablation (`meta_dinov2` vs `rae_large`, identical partitions/architecture):** Both hypotheses held simultaneously — switching from Stage 4 8-elec ridge to Stage 5 63-elec `AttentivePool` + `ClipLoss` gained **+8.76 pp** on the *same* `rae_large` target (`67.11% -> 75.87%`), and switching from `rae_large` to Meta's intermediate `facebook/dinov2-large` layer-16 mean gained an *additional* **+7.73 pp** single-trial (`75.87% -> 83.60%`) and **+8.72 pp** multi-rep averaged (`83.77% -> 92.49%`, 100-way Top-5 `34.80% -> 59.00%`).
4. **Adaptation (`frozen` vs `LP-LoRA` vs `AP-FT`):**
   - Most of the Stage 5 leap comes from the combined switch to 63 electrodes, `AttentivePool`, `ClipLoss`, and Meta's visual target; backbone adaptation adds a more modest increment (`+1.00 pp` single-trial on `sub-01`, `+0.28 pp` on `sub-02`).
   - On `sub-01`, `lplora-r8_no-agg_attentive` peaked at epoch 3 (the first epoch after unfreezing) and matched or beat `AP-FT` on multi-repeat generalization (**93.35%** vs 93.08%, median rank **76.0** vs 84.0, 100-way Top-5 **65.70%** vs 61.80%) using only `0.59M` adapter parameters (~15 MB artifact vs ~355 MB full weights).
   - On `sub-02`, `LP-LoRA` edged frozen on single-trial holdout (`83.28%` vs `83.00%`, Top-10 `6.01%` vs `5.86%`) while frozen outperformed LoRA on multi-repeat averaged retrieval (`90.60%` vs `90.15%`, 100-way Top-1 `21.40%` vs `19.40%`). The rapid epoch-3 peak suggests premature overfitting at `lr=5e-4` and motivates lower adaptation learning rates, larger contrastive batches, and multi-subject training.

---

## 3. Generative Conditioning (Brain Perception Decoder Separation)

Following Section 9, neural decoding and image generation are cleanly decoupled (`scripts/generate_stage5_ubm.py`):

- **A. Neural decoder:** Canonical `sub-01` `lplora-r8_no-agg_attentive` (`[0, 0.5)`, `meta_dinov2`), inverting `TargetStandardScaler` back to native `facebook/dinov2-large` layer-16 coordinates.
- **B. Image-only conditioning adapter:** Lightweight residual MLP (`1024 -> 2048 -> 1024`) mapping native `meta_dinov2` -> `CLIP ViT-H-14` for `stabilityai/sdxl-turbo` + `h94/IP-Adapter`, trained strictly on the `13,615` training images (zero held-out images, zero EEG) with image-only shrinkage/noise corruption (`corrupt_prob = 0.5`).
  - Held-out image-only adapter validation (`n = 2,925` unseen images): cosine **0.7380**, pairwise **99.96%**, Top-1 **84.65%**, Top-5 **97.26%**.
  - Amplitude/robustness diagnostic on `n = 32` evaluation stimuli: because `ClipLoss(norm_kind="y")` leaves prediction magnitudes unconstrained, raw inverted Stage 5 EEG predictions are *not* amplitude-shrunken like Ridge (true centered norm `2.00`, EEG 1-trial `2.82`, EEG avg `2.49`); both clean and corruption-augmented adapters achieve `75.6–76.7%` embedding-space CLIP pairwise before rendering.
- **C. Connected evaluation on the exact 32-image / 8-image cohort shared with Stage 4 ATM** (`4 steps`, `guidance_scale = 0.0`, matched seeds; [`stage5-gen-lplora.json`](evidence/stage5/stage5-gen-lplora.json), [`ubm-stage5-generation-grid.png`](evidence/stage5/ubm-stage5-generation-grid.png)):

| Conditioning (`n = 32` held-out images) | Generated CLIP ViT-H Cos | CLIP Pairwise | CLIP Diff | Generated Meta DINOv2-L16 Cos | DINO Pairwise | DINO Diff |
|---|---:|---:|---:|---:|---:|---:|
| **Oracle (`Image -> Meta DINOv2 -> Adapter -> SDXL`)** | **0.7167** | **99.9%** | **+0.3903** | **0.8159** | **100.0%** | **+0.3680** |
| **Stage 5 UBM LP-LoRA EEG (averaged, ~4 reps)** | **0.3378** | **71.7%** | **+0.0584** | **0.5713** | **81.7%** | **+0.0937** |
| **Stage 5 UBM LP-LoRA EEG (single presentation)** | **0.3271** | **72.1%** | **+0.0538** | **0.5429** | **71.1%** | **+0.0650** |
| Shuffled EEG (derangement) | 0.2602 | 46.3% | −0.0096 | 0.4728 | 49.3% | −0.0014 |
| Random feature (norm-matched) | 0.2249 | 49.1% | −0.0084 | 0.4740 | 50.5% | −0.0009 |
| Unconditional (`ip_scale = 0`) | 0.1415 | 43.4% | −0.0107 | 0.3563 | 50.3% | −0.0008 |

Visual inspection of [`ubm-stage5-generation-grid.png`](evidence/stage5/ubm-stage5-generation-grid.png) confirms:
- **Oracle row** reproduces all 8 unseen THINGS objects faithfully (accordion, backpack, grizzly bear, bones, brussels sprouts, candy canes, horse/chariot, cockroach).
- **Stage 5 EEG rows (avg & 1-trial)** recover genuine semantic and coarse visual structure across unseen images (striped gridded/keyboard-like structure for accordion, furry brown mammal outdoors for grizzly bear, lush green vegetable bowls for brussels sprouts, food/snack clusters for candy cane), achieving **72.1% single-trial CLIP pairwise** (**+9.5 pp** over Stage 4 ATM's 62.6%) and **81.7% averaged DINOv2-L16 pairwise**, while all three controls sit cleanly at chance (43–51%).

---

## 4. Canonical Architecture Decision & Next Steps

1. **Canonical decoding architecture:** Select **UBM Base v0.1 (`[0, 0.5)`, all 63 electrodes, final contextualized layer) + `AttentivePool` (`8` heads, `1` query) + `ClipLoss(norm_kind="y", temperature=False, symmetric=False)` + `UniqueStimulusBatchSampler` + `meta_dinov2` (`facebook/dinov2-large` layer 16 mean, training-only `StandardScaler`)**, with **`lplora-r8_no-agg_attentive`** as default adaptation preset (retaining `frozen_no-agg_attentive` as lightweight baseline and RAE-Large solely as the legacy direct-reconstruction reference).
2. **Exposure caveat:** THINGS-EEG2 is exposure-flagged with respect to UBM v0.1 pretraining. Next validation priority is evaluating this exact Stage 5 pipeline on **independent non-exposed datasets (NOD and newly acquired OpenBCI recordings)** and, when moving toward higher spatial fidelity reconstructions, combining `meta_dinov2` semantic conditioning with a low-level spatial conditioning branch (e.g. direct RAE latent or multi-layer DINOv2 spatial tokens) trained strictly image-only.

### Reproducibility artifacts

- Code: `src/mindseye/stage5_ubm.py`, `src/mindseye/stage5_targets.py`, `src/mindseye/stage5_eval.py`, `src/mindseye/stage5_gen.py`, `scripts/cache_stage5_neuro.py`, `scripts/train_stage5_ubm.py`, `scripts/generate_stage5_ubm.py`, `scripts/infer_stage5_eeg2img.py`, `scripts/train_stage5_spatial.py`, `scripts/benchmark_stage5_continuous.py`
- Tests: `tests/test_stage5_ubm.py` (29 regression tests covering P0–P4)
- Evidence JSONs & grids: `docs/evidence/stage5/` and `docs/evidence/stage5/continuation/`
- Saved RunPod persistent volume (`jbezk2z5k3`) artifacts: `/workspace/things-eeg2/stage5-artifacts/`, `/workspace/things-eeg2/stage5-cont-artifacts/`, `/workspace/things-eeg2/stage5-adapter-v2/`, `/workspace/things-eeg2/stage5-neuro-cache/`, `/workspace/things-eeg2/stage5-visual-cache/`, `/workspace/things-eeg2/stage5-nod/`

---

## 5. Stage 5 Continuation (P0–P5)

Preserving commit `011fd27` as the baseline and keeping the canonical Meta-native UBM architecture unchanged, all P0 audit fixes and P1–P5 continuation experiments were implemented, verified, and executed on the RunPod L4 GPU (`24 GB`, pod `rulqu1xnisoo2o`, stopped upon completion).

### P0 — Audit fixes (10/10 complete & regression-tested)

1. **Zero evaluation-image dependency in generation calibration:** `target_clip_norm` (`22.187`), `mu`, `sd`, `tr_mean`, and `tr_centered_norm` (`1.891`) are fit exclusively on `adapter_train` images (`n = 256` calibration subset) and persisted inside `stage5-adapter-v2/adapter_config.json`.
2. **Complete reserved stimulus exclusion:** `cache_stage5_neuro.py` persists `complete_reserved_image_ids` (`2,977` IDs, including EEG QC-rejected identities) prior to QC filtering, and `partition_adapter_images()` excludes every reserved identity from adapter training.
3. **Strict 3-way disjoint image partition:** `adapter_train` (`12,207`, SHA-256 `45074866...`) / `adapter_val` (`1,356`, SHA-256 `269eea58...`) / `reserved_eval` (`2,977`, SHA-256 `ab87da8d...`), with pairwise intersection verified empty.
4. **Content-hash cache integrity:** Visual cache (`stage5_targets.py`) binds pinned HuggingFace `model_revision` (`47b73eefe95e8d44ec3623f8890bd894b6ea2d6c`), `processor_config`, `extraction_version`, per-image `stimulus_sha256`, and `tensor_sha256` verified on every load. Neural cache (`cache_stage5_neuro.py`) binds `manifest_sha256`, per-recording `fif_sha256`, `channel_positions_sha256`, and `tensor_sha256`.
5. **Per-recording electrode geometry verification:** Every recording's 3D electrode coordinates and channel order are verified against the reference geometry (`atol = 1e-5` m) during caching.
6. **Persisted reusable image-only adapter (`stage5-adapter-v2`):** Exports `adapter.safetensors` + `adapter_config.json` (with SHA-256 checksum). On independent `adapter_val` (`n = 1,356`), achieves `cos = 0.7429`, `pairwise = 99.93%`, `top-1 = 90.93%`, `top-5 = 98.60%`.
7. **Standalone EEG-to-image inference CLI (`scripts/infer_stage5_eeg2img.py`):** Verified end-to-end on 4 raw EEG trials (`inference_summary.json`) requiring zero stimulus images, zero galleries, and zero retraining.
8. **Documentation fixes:** Corrected `AttentivePool` architecture description (single-query 8-head attention + linear projection, no 2-layer GELU MLP), temporal cohort counts, balanced LoRA framing, and `docs/STAGE4.md` `ses-03/run-05` contextual exclusion caveat.
9. **Regression test suite (`tests/test_stage5_ubm.py`):** 29/29 tests passing locally.

### P1 — Independent NOD validation (`ds005811`, explicitly excluded from UBM pretraining)

Ported the exact canonical Stage 5 architecture to `NOD sub-01` (all `62` EEG channels, `[0, 0.5)`, `3,000` single-presentation training trials, `500` unseen ImageNet validation images, per-recording electrode geometry verified, `0` rejections):

| Model (`NOD sub-01`, 62 ch, `[0, 0.5)`) | Best Ep | Single-Trial Pairwise (500-gal) | Median Rank (chance 250.5) | 100-Way Top-1 / Top-5 | Standalone Reload Err |
|---|---:|---:|---:|---:|---:|
| `frozen_no-agg_attentive` (`bs=64`) | 5 | **56.95%** | 194.0 | **2.70%** / 7.60% | `0.000e+00` |
| `lplora-r8_no-agg_attentive` (`bs=64, lr=1e-4`) | 7 | **57.43%** | **189.0** | 1.80% / **9.00%** | `0.000e+00` |

- **Zero-shot generative transfer (`p1_nod_gen_n32x3.json`, `p1-nod-generation-grid.png`, `n = 32 × 3 seeds` reusing THINGS `stage5-adapter-v2` without retraining):**
  - **Oracle (`Image -> DINOv2 -> THINGS Adapter -> SDXL`):** CLIP **99.8%**, DINOv2 **100.0%**, Independent ConvNeXt-Base **97.4%** — confirming zero-shot cross-dataset transfer of the persisted image-only adapter.
  - **Single-trial NOD EEG vs Shuffled EEG:** CLIP `49.4%` vs `44.5%` (`Δcos = +0.0114`, 95% CI `[-0.0168, +0.0418]`), DINOv2 `49.8%` vs `45.2%` (`Δcos = +0.0122`, 95% CI `[-0.0164, +0.0417]`), 4×4 spatial `54.6%` vs `47.4%` (`Δ = +0.0822`, 95% CI `[-0.0128, +0.1792]`). With only `3,000` single-presentation training trials (8.3× fewer than THINGS `sub-01` and no multi-rep averaging), UBM transfers cleanly above chance in retrieval (`+7.43 pp`), while single-trial generation remains noise-limited.

### P2 — Expanded generation evaluation (`n = 64 × 3 seeds` = 192 images/condition, Frozen vs LP-LoRA)

Using the P0-corrected persisted `stage5-adapter-v2` on an expanded 64-image reserved cohort (`p2_gen_lplora_n64x3.json`, `p2_gen_frozen_n64x3.json`, `p2-lplora-generation-grid.png`, `p2-frozen-generation-grid.png`), evaluated with CLIP ViT-H/14, DINOv2-L16, **Independent ConvNeXt-Base** (not in the training pipeline), and spatial appearance metrics (Luminance, RGB, Sobel Edge, 4×4 layout):

| Model & Condition (`n = 64 × 3 seeds`) | CLIP Pair | DINO Pair | **Indep. ConvNeXt Pair** | Lum / RGB / Edge / 4×4 Pair | Paired 95% CI vs Shuffled (CLIP / DINO / **ConvNeXt**) |
|---|---:|---:|---:|---:|---|
| **Oracle (`stage5-adapter-v2`)** | **100.0%** | **100.0%** | **96.4%** | 67.5 / 75.3 / 67.8 / 73.0% | — |
| **LP-LoRA (`lr=1e-4, bs=256`) — EEG avg** | **72.5%** | **78.0%** | **60.0%** | 51.0 / 54.0 / 52.6 / 54.3% | `[+.030, +.073]` / `[+.054, +.101]` / **`[+.009, +.074]`** |
| **LP-LoRA (`lr=1e-4, bs=256`) — EEG 1-trial** | **69.7%** | **71.8%** | **57.7%** | 56.1 / 55.6 / 54.8 / 54.8% | `[+.017, +.061]` / `[+.026, +.073]` / **`[+.014, +.091]`** |
| Frozen (`bs=256`) — EEG avg | 70.8% | 75.0% | 58.4% | 50.7 / 53.7 / 53.7 / 55.0% | `[+.021, +.071]` / `[+.055, +.105]` / `[-.020, +.068]` |
| Frozen (`bs=256`) — EEG 1-trial | 65.9% | 65.0% | 57.0% | 57.2 / 56.5 / 50.8 / 56.0% | `[+.003, +.054]` / `[+.026, +.070]` / `[-.020, +.057]` |
| Shuffled EEG (LP-LoRA / Frozen) | 50.0% / 49.4% | 50.0% / 47.4% | 52.1% / 54.1% | ~48–52% | Reference |
| Random / Unconditional | 49.8% / 48.2% | 54.1% / 49.5% | 51.5% / 48.7% | ~48–52% | Chance |

- **Permanent adaptation decision:** **LP-LoRA (`adapt_lr = 1e-4, bs = 256`)** outperforms Frozen on every semantic metric in actual image generation (**+6.8 pp** single-trial DINOv2, **+3.8 pp** single-trial CLIP, **+3.0 pp** averaged DINOv2) and is the **only** model whose **Independent ConvNeXt-Base** 95% paired bootstrap CI is strictly positive for both single-trial and averaged EEG.

### P3 — Contrastive batch-size scaling, lower LoRA LR & multi-subject training

| Experiment (`meta_dinov2`, `[0, 0.5)`, `sub-01` eval) | Train Trials | BS | Adapt LR | Best Ep | 1-Trial Pair (2,925) | 1-Trial 100-Way T1 / T5 | Multi-Rep Avg Pair (2,977) | Avg 100-Way T1 / T5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen (baseline) | 25,069 | 64 | — | 5 | 83.60% | 10.57% / 36.18% | 92.49% | 24.00% / 59.00% |
| Frozen | 25,069 | 128 | — | 5 | 84.15% | 12.55% / 37.68% | 92.96% | 27.70% / 63.00% |
| Frozen | 25,069 | 256 | — | 8 | 84.00% | 13.89% / 39.07% | 93.45% | 26.90% / 66.70% |
| Frozen | 25,069 | 512 | — | 10 | 83.98% | 12.21% / 36.07% | 93.39% | 29.10% / 64.10% |
| LP-LoRA (`011fd27` ref) | 25,069 | 64 | `5e-4` | 3 | 84.60% | 13.74% / 37.71% | 93.35% | 27.50% / 65.70% |
| LP-LoRA (lower LR) | 25,069 | 64 | `1e-4` | 9 | 85.19% | **14.46%** / 41.65% | 94.67% | 32.80% / 70.20% |
| **LP-LoRA (NEW BEST)** | **25,069** | **256** | **`1e-4`** | **18** | **86.07%** | 14.29% / **43.96%** | **95.07%** | 34.10% / **70.50%** |
| Joint `sub-01+02` Frozen (matched N) | 25,069 | 256 | — | 4 | 80.71% | 9.32% / 30.10% | 89.64% | 16.60% / 50.30% |
| Joint `sub-01+02` Frozen (full pooled) | 45,617 | 256 | — | 6 | 83.42% | 11.54% / 36.99% | 92.23% | 25.20% / 57.80% |
| Joint `sub-01+02` LP-LoRA (full pooled) | 45,617 | 256 | `1e-4` | 18 | 85.20% | 14.02% / 39.07% | 94.48% | **34.40%** / 69.20% |

- Lowering `adapt_lr` from `5e-4` to `1e-4` eliminated premature epoch-3 overfitting (peaking at epoch 9–18) and, combined with `bs = 256` unique-stimulus contrastive batches, lifted `sub-01` from **84.60% -> 86.07%** single-trial (**95.07%** multi-rep averaged, **70.50%** 100-way Top-5).
- Naive multi-subject pooling with a frozen backbone still incurs a `-3.29 pp` penalty at matched sample count (`80.71%` vs `84.00%`), whereas LP-LoRA on full pooled `sub-01+02` recovers to **85.20%** single-trial / **94.48%** multi-rep averaged (**34.40%** 100-way Top-1), motivating subject-specific adapters before scaling to 5–10 subjects.

### P4 — Spatial conditioning (`2×2` and `4×4` DINOv2-L16 patch grids, CLS excluded)

Trained multi-query spatial `AttentivePool` heads independently on shared LP-LoRA UBM tokens (`p4_spatial_results.json`, `p4-spatial-generation-grid.png`):

| Spatial Grid (`sub-01`) | Split | True Pos Cos | Wrong-Pos Ctrl | Shuffled EEG Ctrl | Train-Mean Ctrl | **Within-Image Loc Pairwise** | **Within-Image Loc Top-1 (Chance)** | Cross-Image Pairwise |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`2×2`** (4 cells) | Single-trial (`n=3,283`) | 0.1313 | 0.0783 | 0.0028 | 0.0000 | **71.54%** | **48.96%** (25.0%) | 81.97% |
| **`2×2`** (4 cells) | Multi-rep avg (`n=2,977`) | 0.1867 | 0.1118 | 0.0068 | 0.0000 | **79.76%** | **59.82%** (25.0%) | 90.92% |
| **`4×4`** (16 cells) | Single-trial (`n=3,283`) | 0.0953 | 0.0509 | 0.0017 | 0.0000 | **70.72%** | **22.69%** (6.25%) | 82.38% |
| **`4×4`** (16 cells) | Multi-rep avg (`n=2,977`) | 0.1364 | 0.0730 | 0.0039 | 0.0000 | **78.49%** | **30.51%** (6.25%) | 91.28% |

- **Image-only combined Semantic + 4×4 Spatial generator oracle (`n = 32`):** Adding 4×4 spatial layout initialization to SDXL-Turbo + IP-Adapter jumped **Luminance `69.7% -> 97.4%` (+27.7 pp)**, **RGB `77.9% -> 98.2%` (+20.3 pp)**, **4×4 layout `77.3% -> 98.0%` (+20.7 pp)**, and **Edge `71.9% -> 78.2%` (+6.3 pp)** with zero semantic loss (`CLIP 100.0%`, `ConvNeXt 95.0%`).
- **EEG-predicted Semantic + 4×4 Spatial (blurred RGB img2img, `strength = 0.75`):** Only the **Sobel edge pairwise metric improved (`59.7% -> 67.5%`, +7.8 pp)**; every other metric declined relative to `eeg_semantic_only` — **Luminance (`54.4% -> 52.4%`)**, **RGB (`55.9% -> 54.4%`)**, **4×4 layout (`55.0% -> 54.1%`)**, **CLIP (`70.7% -> 67.9%`)**, and **Independent ConvNeXt-Base (`64.0% -> 59.5%`)**. This demonstrates that direct RGB img2img initialization carries over blurred EEG-predicted colors too strongly and does **not** improve overall spatial or semantic fidelity, directly motivating Stage 6 P2 (proving incremental spatial information over semantic templates) and P3 (replacing blurred RGB img2img with latent/ControlNet spatial conditioning).

### P5 — Continuous EEG-to-image inference (`I_t = G(I_{t-1}, z_t, eps_t)`)

Benchmarked on a 16-frame held-out EEG sequence (`4 stimuli × 4 consecutive trials`) via the standalone `EEGToImagePipeline` (`p5_continuous_results.json`, `p5-continuous-grid.png`):

| Mode (NVIDIA L4, 4-step SDXL-Turbo) | EEG Encode | Total Latency / Frame | FPS | Semantic CLIP Cos | Within-Stim Frame Cos | Cross-Transition Cos | Within-Stim Pixel L1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `independent` (`strength = 1.0`) | 3.0 ms | 514.8 ms | 1.94 | 0.2838 | 0.385 | 0.275 | 0.254 |
| `continuous_s0.75` (`strength = 0.75`) | 3.0 ms | 567.0 ms | 1.76 | 0.2838 | 0.408 | 0.328 | 0.182 (-28%) |
| `continuous_s0.50` (`strength = 0.50`) | 3.0 ms | **485.6 ms** | **2.06** | **0.2902** | **0.634** | 0.560 | **0.075 (-70%)** |

`continuous_s0.50` reaches **2.06 FPS** (3.0 ms EEG encode + 482.6 ms diffusion) and cuts frame-to-frame pixel flicker by **70%** while slightly improving semantic cosine (`0.2902` vs `0.2838`); `strength ≈ 0.65–0.75` balances temporal coherence with faster stimulus-transition responsiveness.
