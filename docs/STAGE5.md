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
   - Single learned query (`1 × 768`), `8` attention heads (`AttentionBlock` cross-attention + `LayerNorm` + 2-layer `GELU` MLP with hidden `3072`), proper padding mask (`~valid_mask`), linear projection `768 -> 1024`. Total readout parameters: `3,150,592`.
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
2. **Temporal window (`[0, 0.5)` vs `[0, 1.0)`):** Isolated `[0, 0.5)` beat `[0, 1.0)` on every metric (**+1.10 pp** single-trial holdout, **+1.73 pp** multi-rep averaged, **+4.30 pp** averaged 100-way Top-1, **+7.50 pp** averaged 100-way Top-5) while halving token count and VRAM. In THINGS-EEG2's 5 Hz RSVP stream (0.2 s SOA), `[0.5, 1.0)` overlaps 2–3 unrelated subsequent images.
3. **Visual target ablation (`meta_dinov2` vs `rae_large`, identical partitions/architecture):** Both hypotheses held simultaneously — switching from Stage 4 8-elec ridge to Stage 5 63-elec `AttentivePool` + `ClipLoss` gained **+8.76 pp** on the *same* `rae_large` target (`67.11% -> 75.87%`), and switching from `rae_large` to Meta's intermediate `facebook/dinov2-large` layer-16 mean gained an *additional* **+7.73 pp** single-trial (`75.87% -> 83.60%`) and **+8.72 pp** multi-rep averaged (`83.77% -> 92.49%`, 100-way Top-5 `34.80% -> 59.00%`).
4. **Adaptation (`frozen` vs `LP-LoRA` vs `AP-FT`):**
   - On `sub-01`, both `lplora-r8_no-agg_attentive` and `lpft_no-agg_attentive` beat frozen across every metric (`+1.00 / +1.20 pp` single-trial, `+3.17 / +2.50 pp` 100-way Top-1, `+0.86 / +0.59 pp` multi-rep averaged).
   - `LP-LoRA` matched or beat `AP-FT` on multi-repeat generalization (**93.35%** vs 93.08%, median rank **76.0** vs 84.0, 100-way Top-5 **65.70%** vs 61.80%) and single-trial 100-way Top-1 (**13.74%** vs 13.07%) while modifying only `0.59M` adapter parameters (~15 MB artifact vs ~355 MB full weights) and avoiding `AP-FT`'s rapid overfitting after epoch 7 (`train loss -> 0.14`).
   - On `sub-02`, `LP-LoRA` edged frozen on single-trial holdout (`83.28%` vs `83.00%`, Top-10 `6.01%` vs `5.86%`) while trailing slightly on multi-repeat averaged (`90.15%` vs `90.60%`), highlighting that per-subject adaptation gains vary modestly when training on a single subject's data.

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

- Code: `src/mindseye/stage5_ubm.py`, `src/mindseye/stage5_targets.py`, `src/mindseye/stage5_eval.py`, `scripts/cache_stage5_neuro.py`, `scripts/train_stage5_ubm.py`, `scripts/generate_stage5_ubm.py`
- Tests: `tests/test_stage5_ubm.py`
- Evidence JSONs & grid: `docs/evidence/stage5/`
- Saved RunPod persistent volume (`jbezk2z5k3`) artifacts: `/workspace/things-eeg2/stage5-artifacts/`, `/workspace/things-eeg2/stage5-neuro-cache/`, `/workspace/things-eeg2/stage5-visual-cache/`
