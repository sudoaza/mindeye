# MindEye vNext — Universal Brain → Spatial Visual Reconstruction

**Developer-agent handover | 2026-12-09 | Implementation specification**

**Repository:** [sudoaza/mindeye](https://github.com/sudoaza/mindeye)  
**Inspected default branch:** `master`  
**Inspected tree/commit ref:** `d817eda757fe4d17ced6f7672eef978852dbcf90`  
**Upstream UBM inspected ref:** `8bb91c7dfe6336eb3839436aee4568d4b9bad0ed`

This document supersedes the ZUNA-first technical roadmap, not the scientific integrity rules or historical experimental records. It is an execution handover: implement the simplest working EEG-to-image reconstruction pipeline, establish whether it works, and add complexity only when a measured failure makes it necessary. The project owner has selected OpenBCI rather than Emotiv and wants sequential development, not a portfolio of parallel model experiments.

## 1. Mission and scope

Build a reproducible system that reconstructs visual information from non-invasive scalp EEG, starting with controlled visual perception in NOD-EEG, then moving to an OpenBCI acquisition system. The eventual artistic installation, *The Mind’s Eye*, involves a consenting participant listening to a narrative while a machine generates visual feedback from EEG alone. Narrative content must not be provided to the model at inference. The installation is an experiment in whether brain-derived information relates to generated images, not a demonstrated mind-reading capability.

The immediate objective is **actual spatial image reconstruction**. Retrieval and semantic alignment are intermediate measurements, not the end product. Preserve image composition, broad shape, spatial arrangement and illumination where supported by the signal. Do not equate photorealistic output with neural fidelity.

### Owner decisions (binding)

- OpenBCI replaces Emotiv EPOC X. Do not target the EPOC-14 montage or proprietary Emotiv SDK.
- Meta Universal Brain Model (UBM) is the default frozen EEG encoder. Use the existing pretrained capabilities first.
- Keep the existing DINOv2-based RAE reconstruction path when compatible; its spatial token grid was selected because pooled CLIP representations were inadequate for spatial fidelity.
- No ZUNA in the canonical pipeline. No denoising model, channel synthesis, alternative EEG encoders, QFormer, learned diffusion prior, fine-tuning, or elaborate fusion by default.
- Do not train a bridge if a compatible pretrained mapping already exists. If training is unavoidable, use the smallest trainable component that meets the measured requirement.
- Work through one gated sequence. Necessary real/shuffled/random controls are scientific controls, not permission to run architecture grids.
- Preserve historical data/code and useful infrastructure. Do not rewrite the entire repository or delete results just to simplify the active path.

### Non-goals for this release

Free-form thought decoding, cross-modal language models, multi-model ensembles, synthetic high-density EEG, online adaptive learning, a custom generative model, a hardware comparison grid, and broad hyperparameter sweeps. Do not start the live installation or purchase a particular OpenBCI board as a consequence of this handover. The exact channel count, board, montage and budget remain open.

## 2. Existing repository: what was established

The inspected README identifies v0.3-dev as `ZUNA → QFormer → RAE`. The July 4 historical handover describes a nine-subject run but is not evidence that it is still running or that the retrieval gate passed. No remote GPU session or local dataset was inspected for this document.

### Important historical findings

| Finding | Consequence for vNext |
|---|---|
| Earlier ZUNA-derived visual alignment was weak and sometimes near chance; some historical back-aligned/cohort results reportedly improved over controls. | Do not assume failure or success transfers to UBM. Require a fresh signal gate. |
| Earlier linear/MLP projections from ZUNA were inadequate. | A linear head remains the first learned baseline for UBM; its representations are different. Do not automatically resurrect QFormer. |
| RAE DINOv2 oracle reconstruction showed substantially better spatial fidelity than pooled CLIP. | Reuse the frozen RAE backend and re-run a minimal oracle round-trip. Oracle fidelity is not EEG fidelity. |
| Phase 18B–18E `768×4×4` code bottleneck lost per-site fidelity; expanded-token improvements collapsed. | Do not compress into the failed code/expander path. Predict actual decoder-compatible spatial tokens if no pretrained predictor exists. |
| QFormer CLS output is a single pooled 768-vector, not a decodable image grid. A spatial/luminance head exists as opt-in code but was not validated in the historical handover. | Do not treat retrieval success as solved reconstruction or revive the old spatial head prematurely. |
| Past code review uncovered within-validation retrieval inflation, repeated-image ties, incorrect event-label joins, subject-index collisions, and montage defaults. | Retain strict controls, unique image bank, time-verified labels and coordinate validation. |
| ZUNA batch caching consumed large GPU memory and wrote a monolithic cache at completion. | New caching must be incremental, resumable and fingerprinted; omit ZUNA and its dependencies. |

Sources: [README](https://github.com/sudoaza/mindeye/blob/d817eda757fe4d17ced6f7672eef978852dbcf90/README.md), [historical handover](https://github.com/sudoaza/mindeye/blob/d817eda757fe4d17ced6f7672eef978852dbcf90/docs/HANDOVER.md), [QFormer review](https://github.com/sudoaza/mindeye/blob/d817eda757fe4d17ced6f7672eef978852dbcf90/docs/QFORMER_PIPELINE_REVIEW.md). The old handover has contradictory statements about image-disjoint guards and old crop instructions; verify code, not just documentation.

### Repository inventory and migration map

| Existing path | Action |
|---|---|
| `src/mindseye/datasets/nod.py` (`NODLoader`) | Reuse continuous FIF discovery, metadata and stimulus path resolution. Add strict alignment and a clean window manifest. |
| `src/mindseye/zuna/cropper.py` | Reuse only dataset-independent event alignment concepts/helpers; extract them into datasets if needed, without importing ZUNA or copying its 256 Hz/5 s assumptions. Existing raw mode and relative-onset checks are useful but need verification. |
| `scripts/download_nod.py`, `download_nod_s3.py`, `download_nod_chunks.py`, `sync_stimuli_s3_targeted.py` | Reuse the already-working downloader and stimulus sync; check actual CLI flags. Prefer existing files to downloading again. |
| `src/mindseye/generation/rae_backend.py` (`RaeDecoderBackend`) | Keep. Exposes `extract_rae_latent`, `generate_from_embeds`, `decode_differentiable`. Verify model version and real tensor shape. Avoid changing the working decoder unless required. |
| `scripts/build_rae_latent_bank.py` | Reuse bank if provenance matches. It stores raw grid, pooled global/unit/norm and separately extracted DINO CLS; do not confuse those spaces. Review mixed image-size handling and skipped images. |
| `scripts/smoke_rae_backend.py`, `scripts/evaluate_rae_oracle.py`, `scripts/evaluate_rae_spatial.py`, `scripts/evaluate_generation_metrics.py` | Reuse useful tests/metrics, remove dependence on ZUNA dataset wrappers in the new path. Oracle script currently imports CLIP and legacy semantic-pair data; a small standalone oracle is preferable. |
| `src/mindseye/generation/luminance.py` | Optional reusable diagnostic for global/3×3 luminance, not a default auxiliary training loss. |
| `src/mindseye/adapters/qformer.py`, `scripts/train_zuna_to_vision.py`, `scripts/run_qformer_grid.py` | Legacy reference only. Reuse verified rank/bootstrap functions if cleanly separable; never run grid as the default. |
| `src/mindseye/zuna/`, `configs/zuna/`, `scripts/cache_zuna_latents.py`, `run_zuna_batch.py` | Freeze as historical implementation. No active dependency. |
| `scripts/run_phase18*.sh`, `src/mindseye/models/rae_token_bottleneck.py`, CLIP/VLM/FAISS scripts | Legacy reference, no active execution. |
| `deploy_epoc.sh`, `restart_epoc.sh`, `run_epoc_simulation.sh`, `Makefile simulate` | Retire from canonical docs. Do not replace with a montage grid. |
| `README.md`, `docs/HANDOVER.md`, `docs/PLAN.md`, `scripts/README.md`, `docs/README.md`, `Makefile`, `cold_start.sh`, `config_infer.yaml`, `pyproject.toml`, `requirements.txt` | Update active instructions, CLI and dependencies; archive/link legacy docs and commands. Existing `make pipeline` references `scripts/execute_recovery_v2.sh`, absent from inspected tree. Fix rather than using it. |
| `docs/INFRA.md`, `docs/CHEAT.md`, `.cursor/skills/mindeye-pod/SKILL.md` | Retain infrastructure knowledge; review stale GPU/pod assumptions and adapt for the lighter workflow. |
| `outputs/`, `eval_*.txt`, `logs_*.txt`, `scratch/` | Preserve historical evidence. Some outputs are tracked even though old docs say otherwise. Do not mass-delete or overwrite. |

## 3. Upstream Universal Brain: verified contract and caveats

Meta FAIR UBM was pretrained to reconstruct masked brain tokens and predict stimulus representations across EEG, MEG, iEEG, fMRI and fNIRS. Published headline performance concerns a broad benchmark and the Large model, not proven reconstruction from OpenBCI. As of the inspected release:

- Start with **Base**, 12 layers, 768-dimensional neural tokens, 85M encoder parameters (130M reported including input projection). Released weights v0.1 are trained on a subset of the full studies. Large is listed as forthcoming; do not block on it.
- Official EEG preprocessing: 200 Hz, 0.1–75 Hz band-pass, 50 and 60 Hz notch, robust per-channel scaling clipped at ±20, coordinates in MNI305 meters. Training window 8 s, token size 0.5 s per channel. Shorter windows are demonstrated by the EEG tutorial; inspect runtime constraints.
- `device="eeg"` denotes recording modality, **not** CUDA placement.
- The current model card explicitly describes the released artifact as an **encoder**. It does not publish an image decoder or a pretrained stimulus predictor in that artifact. Investigate existing compatible heads before learning one; do not claim no head can exist elsewhere.
- Stimulus training features: DINOv2-Large 1024D visual, Llama 3.2 3B 3072D linguistic, w2v-BERT 2.0 1024D auditory. A 20 Hz stimulus stream / 50 ms token does not imply a spatial patch grid. Inspect feature extractor/reduction, target normalization, projection and loss if a full checkpoint becomes available.
- EEG config explicitly excludes NOD (`Zhang2025LargeEeg`) from the corpus. This supports an independent dataset evaluation, but does not prove that identical ImageNet images or subjects cannot occur in other sources. Verify actual split/overlap and pin checkpoint revision.
- Code MIT; UBM weights CC BY-NC 4.0. Research use only within applicable terms. Public/commercial installation and redistribution require review. The model card warns against individual mental-state/health inference and use without validation. Treat the application as consenting controlled research, not a personal assessment system.

### API discrepancy: resolve from installed code, not a guessed invocation

At the inspected upstream source ref, `universal_brain/checkpoints.py` exposes `load_encoder(model, *, device, revision=None, progress=True)`. Its resolver accepts a size such as `"base"` or local checkpoint, not an arbitrary `hf://` string, despite the HF model card showing `hf://` examples. The HF card also advertises `representation="registers"`, but the inspected wrapper signature does not expose that argument. Use the GitHub README's short-name interface and pin the revision. Do not use register-token handling in the default path. If package and repository differ, print signatures, inspect the installed source and record which combination works.

```python
import inspect
from universal_brain import load_encoder, load_processor
print(inspect.signature(load_encoder))
print(inspect.signature(load_processor))
```

Reference inference skeleton (verify against the pinned installed release, not executed in this review):

```python
import torch
from universal_brain import load_encoder, load_processor

# path is a NOD continuous preprocessed FIF with valid EEG positions.
processor = load_processor("base", device="eeg", revision="v0.1")
encoder = load_encoder("base", device="eeg", revision="v0.1")
encoder = encoder.to("cuda" if torch.cuda.is_available() else "cpu").eval()
encoder.requires_grad_(False)
inputs = processor(path, starts=[start_seconds], duration=duration_seconds)
with torch.inference_mode():
    tokens = encoder(**inputs)
assert tokens.ndim == 3 and tokens.shape[-1] == 768
assert torch.isfinite(tokens).all()
pooled = tokens.float().mean(dim=1)
```

Before using this exact call, verify `load_processor` revision parameter and how inputs/outputs move between CPU and GPU. Source wrapper can move subbatches internally and return outputs on input device. Inspect device, dtype, token order and exact time dimension. Do not assume a token tensor can be reshaped into an image.

### External sources

- [UBM official repository and quickstart](https://github.com/facebookresearch/universal-brain/tree/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed)
- [Checkpoint loader at inspected ref](https://github.com/facebookresearch/universal-brain/blob/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed/universal_brain/checkpoints.py)
- [Processor implementation](https://github.com/facebookresearch/universal-brain/blob/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed/universal_brain/processor.py)
- [EEG pretraining config](https://github.com/facebookresearch/universal-brain/blob/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed/universal_brain/configs/eeg.yaml)
- [Base weights and model card](https://huggingface.co/facebook/universal-brain-base)
- [EEG-to-image NeuralBench example](https://facebookresearch.github.io/neuroai/neuralbench/auto_examples/biosignal_challenge_2026/plot_track1_eeg_to_image.html). Note: this example uses THINGS-EEG2 and **DINOv2-Giant 1536D** targets, not our RAE Base grid. Reuse methodology/readout ideas, not target weights blindly.
- [Official RAE checkpoint](https://huggingface.co/nyu-visionx/RAE-dinov2-wReg-base-ViTXL-n08), [DINOv2 model card](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md).

## 4. Canonical architecture and compatibility decision

```mermaid
flowchart TD
  A[Recorded EEG and electrode geometry] --> B[UBM official processor]
  B --> C[Frozen UBM Base]
  C --> D{Compatible pretrained spatial predictor?}
  D -->|Yes| E[Reuse predictor without training]
  D -->|No| F[Train minimum readout after signal gate]
  E --> G[Decoder-compatible spatial RAE latent]
  F --> G
  G --> H[Frozen RAE decoder]
  H --> I[Reconstructed image and quality metrics]
```

This is a decision tree, not two parallel branches. Resolve the predictor availability before training. If a full pretrained image reconstruction pipeline exists and passes the same controls, use it; the RAE requirement is fidelity, not loyalty to a particular component.

### Tensor contract: do not conflate DINO representations

| Object | Expected shape (B = batch, C = EEG channels, T = patches/channel) | Meaning |
|---|---|---|
| UBM input | `[B,C,S]`, positions `[B,C,3]` | Samples and measured electrode geometry |
| UBM Base output | `[B,C*T,768]` | Contextual EEG tokens, not image tokens |
| Pooled neural feature | `[B,768]` | Optional cheap retrieval probe input |
| UBM pretraining visual target | 1024 features per stimulus token | DINOv2 Large, verify pooling and exact checkpoint |
| Existing RAE Base target | `[B,768,16,16]` | 256 image patches, 196,608 features per image |
| Existing RAE pooled/global | `[B,768]` | Mean of raw RAE grid; unit-normalized variant used for retrieval |
| Existing bank DINO CLS | `[B,768]` | Separately extracted class-token embedding; not the RAE grid |

DINOv2 Base and Large, with/without registers, CLS, mean pooling, raw and normalized grids, resize/crop policy and checkpoint versions are distinct coordinate systems. Never pad, truncate, reshape or tile a pooled vector and label it a spatial prediction. UBM Base width equals RAE Base width by coincidence. An 8-s input from 32 electrodes has 512 neural tokens, not 256 image tokens. No one-to-one electrode-to-image patch correspondence is implied.

Prefer the existing RAE Base decoder and its exact native target if a readout must be trained anyway: this avoids training an extra Large→Base adapter. If a released predictor emits actual DINO-Large spatial tokens and a compatible pretrained decoder exists, verify a true-image oracle and use that single compatible pair instead. If it emits only pooled visual features, use those for retrieval or a compatible semantic generator if appropriate, but report that as semantic generation rather than verified spatial reconstruction. A separate learned mapping is needed to recover RAE spatial tokens unless an existing compatible decoder/mapping already does so.

## 5. Data and artifact reuse

Historical working directory `/workspace/mindeye/` on RunPod; confirm current state. The old handover reports 30 NOD subjects, sub-01..09 with 32 runs (4 sessions × 8), sub-10+ with 16. Verify dataset version and run inventory. Dataset: [OpenNeuro ds005811](https://openneuro.org/datasets/ds005811).

| Artifact | Historical location | vNext action |
|---|---|---|
| Continuous cleaned EEG | `data/raw/nod/derivatives/preprocessed/raw/*_eeg_clean.fif` | Direct UBM input; note these are NOD-provided preprocessed files, not untouched raw ADC. |
| Detailed events | `data/raw/nod/derivatives/detailed_events/<subject>_events.csv` | Build time-verified trial manifest. |
| Image stimuli | `data/raw/nod/stimuli/ImageNet/` | Ground truth for target creation and offline evaluation only. |
| RAE latent bank | `data/processed/rae_embeddings/rae_dinov2_base_all.pt` | Historical ~14 GB, ~35k images; verify existence, checksum, keys, checkpoint, image transforms and complete coverage. |
| Old ZUNA FIF/crops/cache | `data/processed/zuna_real/4_fif_output/`, `semantic_epochs/`, `zuna_latents/` | Do not read in default pipeline. Preserve for future diagnosis if required. |
| Old QFormer results | `outputs/qformer_cohort9_grid/`, `/workspace/cohort9.log` | Historical only; inventory but do not resume. |

Bank fields in current `scripts/build_rae_latent_bank.py`: `model`, `dino_cls_model`, `space`, `image_id_to_rae_tokens`, `image_id_to_rae_global`, `image_id_to_rae_unit`, `image_id_to_rae_global_norm`, `image_id_to_dino_cls`. Raw grid stored FP16, other features FP32. Validate a small sample against a fresh encode/decode before accepting the bank. Verify exact stimulus presentation transform (crop, resize, borders), not simply original JPEG geometry. Handle different image sizes before stacking in `RaeDecoderBackend.extract_rae_latent`; do not silently skip failed files. Only load trusted local torch pickle artifacts; prefer safe serialization for new files.

### Manifest and split design

Create a single versioned trial manifest (Parquet or CSV with explicit schema) before extracting features. Required columns: `sample_id`, `subject_id`, `session_id`, `run_id`, `global_run_id`, `trial_index`, `image_id`, `stimulus_path`, `fif_path`, `onset_s`, `onset_sample`, `source_sfreq`, `window_start_s`, `window_duration_s`, `other_stimuli_count`, `montage_id`, `split`, `valid`, `rejection_reason`. Additional metadata: recording reference, data/manifest hashes, event join tolerance and offsets, excluded counts.

- Use unique IDs incorporating subject/session/run/trial. No implicit default subject index. Resolve session-local versus global runs explicitly.
- Join `stim_on` annotations to event rows by timestamp and documented clock origin; assert counts, uniqueness, order and tolerance. Do not trust positional matching or a relative-only join if absolute origin is known. Account for MNE `first_samp`, resampling and any recording crop. Missing onsets or ambiguous joins are hard failures, not truncation.
- Use run/session blocks and disjoint image identities across train/validation/test. Historical splits were runs 1–24/25–28/29–32; retain only if disjointness holds or remove/assign overlaps with a documented deterministic rule. No windows that overlap across splits. If claiming subject generalization, use a separate held-out subject protocol after the primary experiment works.
- The full candidate bank includes unique stimulus IDs, including distractors and test targets; it is fixed before scoring. Image targets are allowed for evaluation, never fed to the EEG predictor. Do not train on held-out image grids or fit target statistics on validation/test IDs.
- Record per-trial usable duration and neighboring stimuli. NOD rapid presentation means an 8-s window may contain multiple images; do **not** label the whole window as one stimulus. Start with a short onset-locked response window supported by UBM (e.g. 1 s, starting at onset; verify stimulus timing and other stimuli first). If needed, use continuous contextual encoding with a documented target-time token slice, avoiding future information in live/causal evaluation. Do not blindly apply the previous ZUNA `[-3,+2]` crop.

## 6. Proposed minimal active project structure

Keep package name `mindseye` (not `mindeye`) and the existing repository. The following is a target layout, not a claim that files already exist. Consolidate further if fewer files suffice. Avoid generic plugin frameworks.

```text
mindeye/
├── README.md                         # new quickstart / current status
├── pyproject.toml                    # Python >=3.12 active dependencies
├── requirements-ubm.lock              # resolved tested environment
├── Makefile                          # simple sequential commands
├── configs/
│   └── ubm_nod.yaml                  # single canonical experiment
├── src/mindseye/
│   ├── datasets/
│   │   ├── nod.py                    # existing loader
│   │   └── trials.py                 # strict manifest + splits
│   ├── models/
│   │   ├── ubm.py                    # thin upstream wrapper, no custom encoder
│   │   └── visual_readout.py         # only if no reusable predictor exists
│   ├── generation/
│   │   └── rae_backend.py            # existing frozen backend
│   ├── evaluation.py                 # full-bank rank, paired controls, image metrics
│   └── inference/
│       └── pipeline.py               # only when reconstruction is validated
├── scripts/
│   ├── smoke_ubm.py
│   ├── prepare_ubm_nod.py             # manifest, chunked features, target checks
│   ├── train_ubm_readout.py           # conditional, one active recipe
│   ├── evaluate_ubm.py                # retrieval + actual reconstruction when ready
│   └── run_openbci.py                 # deferred until hardware stage
├── tests/                            # small deterministic tests, no model downloads in unit tests
├── docs/
│   ├── HANDOVER_UBM.md                # this document
│   ├── HANDOVER.md                   # historical or link to current, clearly marked
│   └── legacy/                       # optional docs archive, no mass source moves
├── data/processed/ubm/               # untracked manifest/cache
└── outputs/ubm/<run_id>/              # immutable per-run artifacts
```

Use a new branch such as `dev/ubm-minimal` (proposed), checkpoint legacy HEAD and inspect uncommitted changes. Do not force-reset a pod or assume July's branch is current. Do not commit credentials, private EEG, large model files or data. No repository write was requested for this handover itself.

## 7. Sequential implementation plan (execute in order)

### Stage 0 — Establish a clean, reproducible starting point; no training

1. Inspect repository state, branches, dirty files, historical outputs and existing persistent storage. Record `git rev-parse HEAD`, `git status --short`, data and cache paths. Check whether any remote GPU work is actually running; do not terminate jobs blindly. The July 4 RunPod identifiers, IP, port, PID and progress are stale historical information, not operational instructions for December.
2. Create an isolated Python 3.12+ environment, not the existing ZUNA environment. UBM source reports package version 0.1.1 and pins NeuroAI dependencies `neuraltrain[pretrain]`, `neuralbench`, `neuralset`, `neuralfetch` to 0.5.0. Use the tested upstream ref rather than unpinned future `main` for reproducibility. Install the minimum data/RAE dependencies and a compatible torch/torchvision CUDA pair. Run `pip check` and smoke-test actual GPU availability. Do not retain ZUNA, Qwen/VLM, FAISS, or other legacy dependencies unless a retained component truly imports them. Avoid upgrading system packages in place.
3. Audit the current UBM release assets, upstream source, model config, safetensors keys (metadata only is enough initially), official examples, benchmark checkpoints and compatible third-party releases. Look specifically for a pretrained EEG-to-image predictor and compatible spatial decoder. Record the evidence and required feature contract. If a valid pretrained solution exists, skip learning stages entirely and proceed to controlled evaluation. Do not use a model trained on NOD evaluation samples as independent zero-shot evidence.
4. Check existing RAE bank and decoder weights. Reuse verified artifacts. Smoke-test one real image, then a small heterogeneous set; confirm round-trip resolution, RGB range, latent shape, raw-vs-normalized convention and deterministic output. Avoid unnecessary downloads and large GPU allocations.

Example isolated install (commands illustrative; resolve versions after checking target GPU stack):

```bash
python3.12 -m venv .venv-ubm
source .venv-ubm/bin/activate
python -m pip install --upgrade pip
python -m pip install 'universal-brain @ git+https://github.com/facebookresearch/universal-brain.git@8bb91c7dfe6336eb3839436aee4568d4b9bad0ed'
# Resolve compatible torch, torchvision, transformers, diffusers, MNE, pandas,
# pyarrow, numpy, scipy, Pillow, and any actual imports used by RAE.
# Update pyproject before installing mindseye, or use PYTHONPATH=src temporarily.
python -m pip check
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
python -m pip freeze > requirements-ubm.lock
```

**Deliverable / gate:** `outputs/ubm/<run_id>/preflight.json` records exact code/weights revisions, available predictor/decoder status, versions, device, model shapes, data inventory and oracle results. All required imports succeed. A known image can be decoded from its true RAE latent. No training until this gate passes.

### Stage 1 — Prove UBM can encode correctly aligned NOD-EEG; no training

Use existing continuous cleaned FIF and detailed events for `sub-01`, runs 1–8 if present, or a smaller complete run for initial smoke. Do not download the full cohort until the pipeline functions. Extract metadata, build deterministic manifest and check labels before inference.

- Inspect timing distribution and determine a single short response interval compatible with UBM; 1 s starting at onset is an initial proposal, not a proven optimal window. Check annotation delay, next stimulus and tokenization. If duration differs, report why. Record actual sample counts and timebase.
- Call official processor on the continuous recording with starts/duration. Do not double-filter/resample or scale preprocessed tensors again. Audit actual pipeline with sample plots and unit checks (MNE EEG typically stores volts; OpenBCI SDK output may be microvolts). Reject missing or nonsensical positions, swapped channels, zero/flat/saturated data and non-finite features. Explicitly document dataset preprocessing already applied.
- Start with one window, then a small batch, then one run. Compare batch vs singleton output within a numeric tolerance. Confirm output `[B,N,768]` and expected patch count from valid channels and input duration. Verify no target information enters UBM inputs. Freeze encoder with `eval()` and no gradients.
- Cache only the features needed for the current gate. For a linear retrieval head, save mean-pooled features initially; do not save full tokens for all subjects until a spatial readout needs them. Save full token features for a small smoke subset if useful. If storage is cheap and recomputation expensive, justify full-token caching based on measured costs.
- Use per-run atomic shards and a manifest index with `sample_id`, rows, dtype, shape, model/processor/data hashes and channel order. Resume completed verified shards. Never accumulate the full cohort in RAM or rely on one final checkpoint write. Verify cache reads produce matching sample IDs and identical values for a fixed subset.

**Gate:** input/target pairing audit passes, actual electrode coordinates are valid, encoder produces finite nonconstant features, repeatability passes, and one complete run is cached. No training on synthetic signals; synthetic inputs only test plumbing.

### Stage 2 — Establish neural visual information using the smallest possible readout

This gate exists to determine if the new representation is useful, not to maximize a leaderboard or delay reconstruction with indefinite retrieval tuning.

**If a compatible pretrained image predictor was found:** run its native output directly. Measure retrieval from its predicted representation (using its exact target bank), and spatial reconstruction if it produces decoder-native features. No learned readout, no QFormer, no retraining. A full direct reconstruction path can pass Stage 2 and Stage 3 together.

**If only the released encoder is available (current verified default):** start with a single frozen-UBM, mean-pooled, linear/ridge readout to the existing RAE Base mean-pooled embedding. A linear layer is enough to test alignment; fitting it is not fine-tuning UBM. Use a single deterministic recipe with feature scaling fitted on training samples only. Example: multivariate ridge with training-only standardization, target = raw RAE global vector or unit vector with documented choice; score L2-normalized predictions against `image_id_to_rae_unit`. One prespecified ridge penalty (e.g. 1.0 after feature standardization) is an engineering starting point. Do not sweep models or targets. If choosing a supervised linear PyTorch head instead, start with MSE or cosine loss, one fixed seed and early stopping on validation only. Avoid adding text embeddings or category labels.

Fit the same recipe on real and shuffled image assignments, and include random-feature control (or prespecified random-label targets if using a pretrained fixed predictor, as appropriate). For fixed pretrained zero-shot outputs, use shuffled EEG-to-target evaluation pairing and matched random outputs instead of retraining a nonexistent readout. Preserve distribution, subject/run structure and candidate pool. No test-set tuning.

Use the single-subject subset to debug only. Historical positive signal emerged at cohort scale, so a failed small smoke run is not sufficient to abandon UBM. If necessary, reuse/download the verified nine-subject cohort and run one pooled training recipe using a frozen model. Do not fit nine subject-specific architectures or run many loss ratios. Only claim cross-subject performance if subjects were held out. Report differences from the old run-based split, not comparisons across unequal candidate pools.

**Gate:** full unique-bank retrieval substantially and reproducibly exceeds chance and matched controls on held-out data. The historical paired delta threshold was +0.005 with lower 95% CI > 0; retain as a proposed minimum for the prespecified rank-based metric, not as evidence of high reconstruction fidelity. Define metric and units before running. Require real > shuffled and random with uncertainty; report whether the effect is practically useful. If the gate fails, diagnose data/timing/representation before increasing capacity. Do not jump immediately to training a generative model.

### Stage 3 — Direct spatial reconstruction with the existing decoder

Do not treat the retrieval readout as a final spatial decoder. First re-check whether a native pretrained spatial predictor or compatible decoder has become available since Stage 0; if so, use it rather than train a custom head. Otherwise, add exactly one small spatial readout and leave UBM/RAE frozen.

A minimal starting implementation if training is necessary: linear multi-output regression from pooled UBM features to full native RAE latent features, fit with ridge regularization on training samples only. For feasibility, use the same fitted feature Gram matrix for blocks of output coordinates; do not instantiate an enormous fully trainable neural network with optimizer state. A dense 768 → 196,608 mapping has ~151M coefficients (~604 MB FP32, before any optimizer state), so do not assume it is lightweight. Blockwise ridge keeps fitting and decode memory manageable; it still has limited sample rank and can overfit. If existing available pretrained spatial readout consumes contextual tokens instead, prefer it.

One possible analytical implementation for standardized train features `X` and target latent matrix `Y`:

```text
X: [n, d]  (d=768 for mean UBM features)
Y: [n, 768*16*16]  (raw decoder-native grid, flattened in fixed C,H,W order)
Xc = X - mean_train(X); Yc = Y - mean_train(Y)
A = Xc.T @ Xc + lambda * I
W_block = solve(A, Xc.T @ Yc_block)
y_hat_block = x_centered @ W_block + mean_train(Y_block)
reshape concatenated predictions to [B,768,16,16]
```

Use one factorization of `A`, stream target columns/rows from cached image grids, and include intercept. Use float32 or float64 for fit; assert finite predictions. Train-only target means, scaling and any shrinkage are part of the checkpoint. Never mix target revisions. Where computing `Xc.T @ Yc` at cohort scale is expensive, profile a small subset and use bounded chunks; do not launch an expensive full fit blindly. This is a proposed baseline, not a proven architecture. Use a simpler native mapping if found. If memory prevents the baseline, document it and choose a single feasible alternative rather than restarting the failed 4×4 code bottleneck.

Decode the predicted grid directly through `RaeDecoderBackend.generate_from_embeds`. No diffusion, image-bank nearest-neighbor substitution, prompt captions, original image input, semantic labels, class-conditioned templates or ground truth at inference. The prediction should be from EEG and fixed model parameters alone. The RAE decoder is a frozen representation decoder, not a guarantee of photo-realistic output. The original implementation's monkeypatch for meta initialization and `low_cpu_mem_usage=False` should be kept only if the pinned dependencies need it. Verify clamping does not hide unstable latents.

If the spatial head does not pass, inspect per-position latent correlations, variance and collapse, target mean dominance, stimulus timing and the information lost by pooling. The first justified escalation, if pooled readout discards measurable spatial information, is a single shared readout over contextual neural tokens using learned spatial queries or a small factorized mapping with geometry/time awareness. Reuse the existing QFormer spatial-head idea only if evidence shows the simpler approach cannot retain relevant information. The historical QFormer was trained against different features; do not reuse its ZUNA weights. Any new complexity requires an explicit failure record, a falsifiable hypothesis and a single follow-up experiment. Stop when the required outcome is achieved.

**Gate:** held-out images generated from EEG show reproducible spatial similarity beyond controls and a train-mean image/latent baseline. Retrieval alone does not pass this gate. Save quantitative scores, matched visual grids and oracle ceilings. A positive semantic score with no spatial improvement is reported as semantic decoding only.

### Stage 4 — Adapt validated pipeline to OpenBCI, not vice versa

Hardware is a separate integration milestone. Continue offline on NOD while hardware specifics are decided. No EPOC simulation, channel-selection grid, synthetic channels or re-encoding experiment by default.

- Choose a board and montage with the owner based on actual cost, usable simultaneous EEG channels, sample rate, noise, reference scheme, drivers and electrode configuration. 16+ channels is a direction, not a finalized spec. OpenBCI offers multiple boards/configurations with different rates and expansion constraints; do not assume 32 simultaneous channels or 250 Hz on every channel. Verify board datasheet and driver settings before integration.
- Prefer a supported acquisition interface such as BrainFlow if compatible with the selected board. Use actual channel IDs, native sample rate, units, packet counters and timestamps. Do not hardcode a board enum or number of samples from EPOC. Reference/ground electrodes and auxiliary channels are not extra EEG measurements. Map all selected EEG electrodes to verified physical coordinates (head frame → MNI305 meters via documented transformation). Validate channel order and orientation.
- Use standard wet-electrode montage with posterior coverage (occipital/parietal) and sufficient other regions for reference and artifact detection, subject to chosen cap/board. Do not force a visual-only montage before owner decision, since narrative listening is a later target.
- Record original samples losslessly, event timestamps, board/firmware, montage, reference, units and artifact/dropout masks. Align visual stimulation events with a common clock/trigger; measure actual screen delay/jitter where possible. Measure impedance/contact quality, packet loss, saturation, mains/eye/motion artifacts and effective bandwidth. Use safe isolated, battery-powered, approved acquisition hardware according to vendor guidance; never attach a participant to unsafe mains-referenced DIY electronics.
- First capture a small controlled dataset (rest plus known visual stimuli), with informed consent, and replay offline through the exact tested UBM preprocessing and reconstruction path. Verify a simple expected visual response where possible. Do not infer mental states from spontaneous output. Inference cannot rely on labels; keep stimulus metadata in a separate evaluation path.
- Only then add a ring buffer and simple sliding-window scheduling. Use the validated window duration, initial cadence chosen from observed runtime, and timestamped outputs. No extra GUI framework if saved images/basic display suffice. Measure p50/p95 latency (acquisition window + preprocessing + inference + decoding), dropouts and backlog; no claim of real time until measured. If a native board rate is below 200 Hz, resampling cannot recover missing bandwidth; apply anti-aliasing and quantify domain shift.
- If NOD works but OpenBCI fails, diagnose actual acquisition quality, channel positions and domain shift first. Consider a small calibration readout only when necessary. Only reconsider ZUNA if a specific signal-quality issue is shown to limit performance and restoration improves the same held-out EEG-dependent metrics without fabricating evidence.

**Gate:** repeatable live/offline replay, measured quality/latency and above-control performance on the selected hardware in a controlled perception task. Do not claim transfer to a participant listening to a narrative until separately tested.

### Stage 5 — Narrative-listening installation (deferred, different scientific question)

The original artistic setup involves listening rather than viewing the target pictures. Visual-perception success does not establish imagery reconstruction. Use consented, recorded EEG and a predefined narrative protocol with timing and independent ratings. No transcript, audio, image bank, model prompts with story content or experimenter feedback enters the prediction path. If targets are needed, build reference imagery for evaluation only and separate it from model inputs. Compare EEG-conditioned outputs to time-shifted, shuffled and no-EEG outputs under blinded evaluation. Distinguish shared meaning, generic visual priors and subjective projection. If a new linguistic mapping is needed, treat that as a new measured failure/requirement rather than building it now. Public display should clearly label output as experimental generative reconstruction, not objective access to a person's thoughts.

## 8. Evaluation, controls and reproducibility contract

### Retrieval

For each predicted unit vector `p_i`, rank against a frozen full bank of unique image vectors `v_j` by cosine similarity. Exactly one positive image ID per query. Define tie handling (e.g. average rank) deterministically. Chunk matrix products when necessary. Report number of queries, unique candidates `N`, bank hash, Top-1/5/10, MRR, normalized rank if retained (explicit definition), and per-subject/run distribution. Random Top-k is `min(k,N)/N`; random MRR is `H_N/N`. Recompute for actual N, not historical 123-candidate pools. Within-val candidate ranking is diagnostic only.

Use fixed true evaluation targets for all training modes. Generate shuffled training labels using a seeded permutation of image identities within appropriate exchangeable blocks; avoid accidental unchanged pairs where possible and report fraction. Random controls preserve sample count, split, feature dimension and relevant scale/statistics without retaining true information. Match random control to the pipeline (random neural features or random target pairing, documented). Do not use random controls that change candidate count or preprocessing. For pretrained outputs where no training occurs, use matched evaluation-time shuffling/time shift and a random baseline. Additional train-mean/constant predictor mandatory for reconstruction.

Historical gate used 10,000 paired bootstrap resamples over aligned sample IDs. Use paired deltas on matched test items, preferably clustered/grouped by image and run/subject as appropriate to the inference claim, because repeated trials are dependent. Report 95% CI, paired delta, number of independent groups, seed, resampling scheme and metric. If few groups, report limitations rather than claiming precise significance. Prespecify primary metric and threshold before seeing held-out results; engineering pass proposal: absolute MRR improvement > 0.005 over shuffled, CI lower bound > 0, real also above random and theoretical chance, with noncollapsed output. This adapts the historical threshold explicitly to MRR; do not compare this value to an unspecified normalized rank or Top-10 delta. Historical collapse threshold <20% can remain a diagnostic only when defined and measured consistently; log variance, effective rank, mean prediction similarity, and per-feature variance floor failures.

### Spatial reconstruction

Evaluate the direct predicted latent before the decoder and decoded pixels against the actual presentation-matched target image. Keep the true-image encode/decode oracle as a ceiling, not a model result. Use one fixed evaluation suite:

| Metric | Purpose |
|---|---|
| Per-position cosine and normalized MSE of raw RAE grids | Decoder-native fidelity and spatial alignment |
| SSIM and pixel MAE (same crop/resize and color range) | Broad structural similarity, sensitive to pixel registration |
| Global and 3×3 luminance errors | Simple objective spatial/illumination grounding |
| DINO/CLIP semantic similarity, optional fixed metric only | Diagnostic semantic agreement; do not make pooled similarity the success criterion |
| Real/shuffled/random/mean baseline paired differences | Determine whether images reflect EEG rather than generative priors |
| Fixed sample montage: ground truth / oracle / real / shuffled / mean | Qualitative inspection without cherry-picking |

Proposed primary spatial metric: per-position latent cosine averaged over patches, then per trial. Require paired improvement over shuffled/random/mean, 95% CI excluding zero, and meaningful improvement in a pixel-space metric such as SSIM; pre-register practical effect threshold after inspecting oracle and noise properties on validation, before test. Do not promise numerical spatial quality without data. Report failure if only one metric improves and others indicate collapse. For repeated identical stimuli, average/report by identity as appropriate; no train/test leakage.

Run fixed seeds, disable stochastic decoder sampling where possible, and report any stochastic variation. Keep all data/weights provenance. Never cherry-pick visually impressive images; use preregistered IDs or a seeded sample. Store predictions separately from targets; only evaluation receives targets.

### Unit/integration tests required before a long run

- Manifest: event counts, time origin, sorting, dropped/mismatched rows, first-sample offset, boundary windows, unique IDs, global/session run mapping, correct image path.
- Splits: disjoint image IDs, disjoint sample IDs, no overlapping windows across splits; explicit subject disjointness when requested.
- Geometry: finite meter-scale positions, matching names/order/shape; fail on missing montage, invalid coordinates, non-EEG channels accidentally included.
- UBM: mock processor/encoder unit test; real smoke on one FIF; sample counts and output shape; CPU/GPU/batch reproducibility within tolerances.
- Cache: atomic write, restart skip, corrupt/mismatched fingerprint detection, no duplicate sample IDs; no target data in encoder cache keys used at inference except run identity.
- Retrieval: toy known ranks, duplicate IDs, ties, full-bank distractor test, chance levels, alignment and clustered bootstrap.
- Readout if needed: synthetic known linear mapping recovery, train-only normalization, deterministic reload, shape validation and frozen upstream/downstream gradients.
- Decoder: true image latent round trip, wrong shape rejected, batch/single consistency, finite output, exact target preprocessing, predicted-grid decode not bank lookup.
- End-to-end: one real recorded window to predicted embedding/image with no ground-truth inputs, plus explicit control evaluation.

## 9. Configuration and proposed command surface

Do not implement every conceivable flag. One canonical YAML and a small CLI are enough. Values below are initial proposed defaults, to validate at preflight. Use real sample times/paths and exact resolved checkpoint revisions in run manifests.

```yaml
experiment: ubm_nod_vnext
seed: 13
paths:
  nod_root: data/raw/nod
  manifest: data/processed/ubm/trials.parquet
  feature_cache: data/processed/ubm/features
  rae_bank: data/processed/rae_embeddings/rae_dinov2_base_all.pt
  output_root: outputs/ubm
ubm:
  size: base
  revision: v0.1
  modality: eeg
  frozen: true
  processor: native
  duration_s: 1.0        # verify timing and runtime support before finalizing
  start_relative_to_onset_s: 0.0
  pooling: mean
  batch_size: 4          # smoke default; profile before increasing
rae:
  model_id: nyu-visionx/RAE-dinov2-wReg-base-ViTXL-n08
  frozen: true
  latent_shape: [768, 16, 16]
  revision: null         # resolve and pin actual revision during preflight
readout:
  policy: pretrained_first
  fallback: ridge
  ridge_alpha: 1.0
  train_encoder: false
  train_decoder: false
validation:
  candidate_bank: full_unique
  image_disjoint: true
  block_by_run: true
  control_modes: [real, shuffled, random]
  bootstrap_iterations: 10000
  primary_retrieval_metric: mrr
  min_delta_mrr: 0.005
  confidence_level: 0.95
hardware:
  platform: openbci
  board: null
  montage: null
  channel_count: null
```

Suggested commands to implement (not currently present in repo):

```bash
# Stage 0: environment, asset availability, oracle, and API contract
make setup-ubm
python scripts/smoke_ubm.py --config configs/ubm_nod.yaml

# Stage 1: minimal data and cache
python scripts/prepare_ubm_nod.py --config configs/ubm_nod.yaml --subjects sub-01 --runs 1-8

# Stage 2: reuse compatible pretrained predictor if available; otherwise fit ridge
python scripts/train_ubm_readout.py --config configs/ubm_nod.yaml --stage retrieval
python scripts/evaluate_ubm.py --config configs/ubm_nod.yaml --stage retrieval

# Stage 3: only after necessary gates; skip training if native spatial predictor works
python scripts/train_ubm_readout.py --config configs/ubm_nod.yaml --stage spatial
python scripts/evaluate_ubm.py --config configs/ubm_nod.yaml --stage spatial
```

Commands must stop on failed gates and return nonzero exit codes. A future `make pipeline-ubm` can invoke this sequence, not a legacy recovery script or architecture grid. A stage may be re-run without invalidating earlier artifacts if hashes match. Do not include an automatic all-model search or automatic GPU provisioning.

### Artifact contract per run

```text
outputs/ubm/<timestamp>_<gitshort>_<stage>/
  config.resolved.yaml
  environment.txt
  git_commit.txt
  model_revisions.json
  data_manifest_hash.json
  preflight.json                 # Stage 0
  alignment_audit.json           # Stage 1
  checkpoint.safetensors         # only if trained; plus scaler/readout metadata
  predictions.parquet            # sample IDs, ranks/metric metadata; arrays separate
  metrics.json
  controls.json
  bootstrap.json
  oracle_grid.png                # spatial stage / preflight
  comparison_grid.png            # spatial stage
  gate.json                      # pass/fail, reason, next permitted action
  run.log
```

Use structured arrays/shards for large predictions, not giant CSV cells. Keep IDs and hashes in metadata. Record resolved device, CPU/GPU model, peak VRAM, wall time, sample count, errors and skipped data. Save best validation checkpoint, evaluate held-out test once per locked recipe. Do not edit historical metrics to make comparisons look favorable.

## 10. Infrastructure, cost and operational constraints

The existing project used RunPod, `pod-exec` MCP and `/workspace/mindeye`, with model cache `/workspace/hf_cache`. Reuse existing storage if accessible. Historical setup relied on A100 80 GB because of ZUNA's large cache/mask allocations; this is not a requirement for UBM Base. Start on CPU for smoke or an existing modest GPU for extraction, then profile actual peak memory for RAE. Use the smallest GPU that comfortably fits the measured task. Do not provision an A100 solely because old docs say to.

- Check whether existing volume is detachable network storage or pod-local persistent storage before any pod migration or termination. July notes say its 200 GB `/workspace` was tied to the pod; do not assume current storage type. Back up irreplaceable data, checkpoints and manifests first.
- Use `pod-exec` if already configured/authorized; discover current endpoints from provider. Use verified SSH host keys and least-privilege credentials. Do not copy private keys to GPU pods or use stale permissive SSH snippets as default. Never expose API tokens or personal EEG to public GitHub.
- Avoid reinstalling legacy requirements in UBM environment: old `requirements.txt` pins torch 2.6.0/cu124, historical pod used torch 2.8/cu128, ZUNA dependency chain caused conflicts. Resolve a compatible stack for current image and verify `torch`, `torchvision`, CUDA, RAE encode/decode after installation.
- Before full-cohort work, benchmark a run and estimate feature extraction cost, target cache size and readout time from actual measurements. Full token cache can be large: 64 channels × 2 patches × 768 × FP16 ≈ 192 KiB per 1-second trial before compression; 8-second windows cost 8× more. 35k trials at 1 s ~6.4 GiB; pooled features FP32 ~103 MiB. RAE grid FP16 = 384 KiB per unique image (~13 GiB for 35k); reuse existing bank where valid. Budget for indexing, checkpoints and model cache; use streaming storage.
- No continuous paid GPU run waiting for user feedback. Save stage artifacts incrementally and release idle resources safely after backup. Log cost where provider data is available. Do not spend or purchase hardware outside the owner's approved limits.

## 11. Failure-driven escalation matrix

| Observed blocker | First action | Only then consider |
|---|---|---|
| UBM import/checkpoint fails | Reconcile source/card/installed versions, Python/CUDA compatibility and official loader signature | Pin a working release; do not change encoder family |
| Missing/misaligned labels | Audit original events and clock origin; repair manifest, rerun | No model change |
| Missing electrode positions | Recover correct montage and coordinate transform | No synthetic coordinates for real data |
| Released predictor absent | Fit one simple frozen-encoder readout to exact RAE targets | More complex adapter only after measured failure |
| Predictor emits global DINO-Large, not Base spatial tokens | Verify existing compatible spatial decoder/mapping; do not reshape | Fit directly to native RAE Base grid if required |
| Retrieval near chance | Check timing, split, bank, normalization, controls, sufficient data | One justified change (e.g. target-time token pooling) before a larger readout |
| Retrieval good, spatial decoding poor | Check oracle, raw grid scale, mean collapse, per-position fidelity | Small token-aware spatial readout; no automatic diffusion |
| Actual OpenBCI data poor | Check hardware contact/reference, motion, timestamps, montage and scaling | ZUNA only if a measured signal defect warrants it and held-out control improves |
| Compute too expensive | Cache once, batch/chunk, reuse bank, CPU linear fitting, profile | Smaller UBM variant only when deployment constraint is established |
| Narrative outputs not meaningful | Separate imagery task from visual perception; controlled protocol | New semantic mapping only if evidence and project owner justify it |

Rules: change one factor at a time; write the failure and proposed intervention into `gate.json` or a short decision log. Preserve negative results. No parallel encoder leaderboard. No endless training loop. If a minimal path cannot establish reliable signal after reasonable diagnostics and cohort-scale replication, report a negative result and the specific limitation rather than increasing complexity indefinitely.

## 12. Delivery checklist and definition of done

### Immediate deliverables (dev agent starts here)

- [ ] Inspect current branch/remote state; establish safe branch and data inventory.
- [ ] Update canonical README/plan/scripts docs to UBM-first; mark legacy commands as historical, not delete them.
- [ ] Lock a working minimal Python 3.12+ environment, with UBM and RAE loading successfully.
- [ ] Produce evidence of whether a pretrained spatial predictor exists; record exact target type and license.
- [ ] Reproduce RAE oracle with existing backend and target bank.
- [ ] Build strict NOD manifest and run one verified EEG extraction.
- [ ] Evaluate one native predictor or one minimal learned readout on fixed split with controls; scale cohort only as needed.
- [ ] If retrieval is above controls, use native spatial prediction or minimum learned spatial head and decode actual outputs.
- [ ] Record all metrics, confidence intervals, example images and pass/fail decision. Do not claim spatial success if only retrieval passes.
- [ ] Deliver single CLI/config with reproducible commands and one-page README, plus any required checkpoint. Defer OpenBCI integration until hardware selection and offline gate pass.

### Offline MVP success condition

Given a previously unseen image presentation trial from NOD, the pipeline accepts only the recorded EEG, electrode geometry and necessary timing (no image ID/text/ground truth at inference), computes a pretrained UBM representation, obtains valid decoder-native visual features via existing pretrained functionality or the minimum proven readout, and produces an actual image through a frozen decoder. It demonstrates statistically supported, practically interpretable improvement over matched null controls on held-out image identities, on both retrieval and spatial reconstruction. The process is repeatable from documented artifacts and a pinned environment. If retrieval succeeds but spatial metrics do not, the milestone is partial, not complete.

### Hardware MVP success condition

The same validated inference path can process timestamped real OpenBCI data, generate images at a measured sustainable cadence, and retain EEG-dependent performance in a controlled consented visual experiment. Exact board, electrode count and montage are owner decisions; hardware integration is not a prerequisite for the offline MVP. Narrative imagery is explicitly a subsequent research milestone.

### Reporting format to project owner

Report after each stage: what was executed, verified inputs/revisions, artifacts and commands, results vs controls, actual costs and resource measurements, pass/fail and the next **single** action. Include unexpected issues, negative results, any deviations from this handover, and whether training was actually necessary. Do not conflate planned with completed work.

## 13. Open questions and handover limitations

1. Is a full pretrained UBM stimulus head or compatible image decoder available elsewhere or in a release newer than the inspected v0.1 weights? The official Base model card identifies the artifact as encoder-only; no direct image prediction was executed or established. Check before writing a learned readout.
2. What is the exact current data/compute state? Historical July documentation cannot establish that its cohort cache or RAE bank still exists or that jobs finished. Repo inspection did not access RunPod or local files.
3. Can the short UBM window be used on NOD without cross-stimulus leakage? Verify event timing and actual installed processor behavior. 1 second is proposed, not validated.
4. Which OpenBCI board, channel count, native rate and montage will the owner select? Do not assume a board, purchase or build until settled.
5. Can a simple pooled UBM readout preserve enough information for spatial reconstruction? This is the main empirical question. The proposed linear/ridge recipe is deliberately minimal, not a guarantee. A token-aware readout may be necessary if evidence shows pooling is limiting.
6. Existing RAE weights, decoder preprocessing, bank revision, current license terms and installation/redistribution rights need verification at preflight. UBM's noncommercial and intended-use restrictions must be respected. This document reviewed source and documentation, not model weight contents, runtime, or task-specific paper ablations.
7. Some existing repository documents are stale or inconsistent. Use the pinned source links and inspected runtime, not old commands or stale pod credentials. This handover did not create a branch, modify GitHub, train a model, download weights, or provision hardware.

## Final directive

**Get one image reconstruction working honestly, with the fewest necessary components.** Reuse the verified RAE spatial decoder, start with the released UBM encoder, and check pretrained prediction availability before training. Preserve the controls and evidence that make the output scientifically interpretable. Only add an adapter, denoiser, larger model, or additional generator when a specific measured failure demonstrates that it is needed. Stop once the milestone is met; do not optimize architecture for its own sake.
