# Stage 4: THINGS-EEG2, temporal context, and generative reconstruction

Stage 3 at [`5eee5dd`](https://github.com/sudoaza/mindeye/commit/5eee5dd013b289369c4d8534793b64bb9ab9808e) is the frozen NOD single-trial reference. Stage 4 keeps UBM Base v0.1 frozen and retains the pinned DINOv2-Large RAE as its primary visual representation. ATM is a separate positive control. OpenBCI is the deployment target, not a substitute benchmark.

## Dataset and development gate

Use [NEMAR nm000232 v1.1.1](https://data.nemar.org/nm000232/v1.1.1/), tag commit [`690b82d`](https://github.com/nemarDatasets/nm000232/tree/690b82d13667f87e1dd3858de7b6c6c362ac1405), the converted BIDS release of [THINGS-EEG2](https://osf.io/3jk45/). The versioned HTTPS source supports narrow acquisition without a new Git Annex/DataLad installation; existing populated BIDS checkouts also work. Use only `sub-01` and only official training payloads during development.

The [training sidecar audit](evidence/stage4/things_training_metadata.json) verified all 20 training run schedules, a 63-channel meter-scale CapTrak montage, 1,000 Hz source timing, 200 ms median within-sequence SOA, and the published global image-ID join. It found **66,840** image presentations and **360** catch presentations: **15,866** images with four scheduled repeats, **668** with five, and **6** with six. These are BIDS annotations before raw-header validation, preprocessing, or exclusions; do not silently trim them to the paper's nominal counts. Neither BDF/image payloads nor official test trials were used in this audit. The subsequent [full training-payload audit](evidence/stage4/dev-audit.json) validates the acquired BDF headers, annotations, recording boundaries, image correspondence and continuous manifest; no official test payload was acquired.

The canonical manifest describes each presentation on its continuous source sample clock, with geometry, target identity, repetition, sequence, dataset split and provenance. NOD uses the existing FIF/BIDS/epoch alignment checks; OpenBCI can supply the same contract once its board, geometry and event clock are established. `audit_recording_windows.py` works on the shared manifest. All windows are half-open; overlapping opposing-partition windows and opposite-split stimuli in the context are rejected. Unidentified catch stimuli may be visible context but are never targets. The extra temporal tokens are contextualized: a token centered near the target is not an isolated event response.

The development split locks every presentation of the 2,977 image IDs from `ses-04` training run 05 to validation. Many of these IDs recur interleaved with train stimuli in other runs. The metadata-only availability audit was conservative because it rejected validation windows containing *training* context. The full-header, development-only audits instead prioritize validation, allow its training context, and purge overlapping training windows: [one-second](evidence/stage4/window-published.json), [ATM epoch](evidence/stage4/window-epoch.json), and [extended context](evidence/stage4/window-context.json). Across these windows, all 12,138 validation presentations remain eligible (2,747 images have four repeats, 230 have five); eligible training presentations are respectively 25,183, 23,104 and 21,014. These counts precede signal preprocessing. For matched window runs use identical eligible presentation IDs and report attrition; do not equate this train-derived split with the official 200-image test.

Run the payload commands on RunPod's persistent volume (adjust checkout and virtualenv paths):

```bash
.venv-ubm/bin/python scripts/prepare_things_eeg2.py --root /workspace/things-eeg2/nm000232
.venv-ubm/bin/python scripts/prepare_things_eeg2.py --root /workspace/things-eeg2/nm000232 --acquire full
.venv-ubm/bin/python scripts/build_recording_manifest.py --dataset things-eeg2 \
  --root /workspace/things-eeg2/nm000232 --out /workspace/things-eeg2/dev.jsonl \
  --audit /workspace/things-eeg2/dev-audit.json
.venv-ubm/bin/python scripts/audit_recording_windows.py --manifest /workspace/things-eeg2/dev.jsonl \
  --window 0 1 --out /workspace/things-eeg2/ubm-1s-audit.json
```

The metadata evidence is reproducible with `--acquire metadata` and `scripts/audit_things_release.py`; no EEG or image payloads are needed. Validate the full BDF sample/event join, image payloads, montage, and resulting usable repetition counts before opening either encoder. A metadata pass is not a full manifest pass.

## ATM positive control and pretraining exposure

Pin [ATM](https://arxiv.org/abs/2403.07721) code at [`49cb3a2`](https://github.com/ncclab-sustech/EEG_Image_decode/tree/49cb3a20a0c1fd35fd2955f78d0e4d0f2939c70d). Its released epoching helper uses `tmin=-0.2`, `tmax=1.0` and a prestimulus baseline; its reconstruction path uses original CLIP image embeddings, then guided SDXL. Upstream's quickstart is for `sub-08`, and `ATMS_reconstruction.py` uses test accuracy during development. Do not point that unmodified selection loop at official test. Reuse the upstream model, preprocessing and generation code for `sub-01`, with a train-derived validation adapter; fit any preprocessing statistics on train only. Pin and log the actual sampling rate, channel selection, data variant and checkpoints: the paper's 100 Hz/17-channel description and the current repository's 250 Hz-named default path are not interchangeable. Report released-weight figures, development-validation figures and once-locked official test figures separately.

The [training feature audit](evidence/stage4/atm-features-audit.json) validates the staged `ViT-H-14_features_train.pt` hash, finite tensors (16,540 image rows × 1,024 and 1,654 text rows × 1,024), and the release's `tot_img_number` order against ATM's sorted training-folder/filename order (`stim-train00001` through `stim-train16540`). This verifies the feature *index join*; it does not independently verify the published CLIP model weights or that the upstream default test-selection loop is safe to execute. The upstream dataset module downloads and initializes ViT-H-14 *at import time*, so a development adapter should reuse the already-audited features without importing that module.

`prepare_atm_dev.py` exports only protected, eligible `[-0.2, 1)` training-partition epochs. It baseline-corrects using `[-0.2, 0)`, resamples 1,000→250 Hz, retains `[0, 1)` (250 samples), and fits a separate regularized epoch-covariance whitener for each session using **training only**. `train_atm_dev.py` uses upstream's full-attention ATMS, CLIP loss and MSE weighting, but replaces the unsafe dataset/test-selection loop. Checkpoints are selected solely by train-derived validation image-averaged top-1 retrieval against that validation image gallery; single-presentation top-1 is also reported. This is a development adaptation, **not** an exact reproduction of the upstream preprocessing or its published official-test score.

The completed [development epoch protocol](evidence/stage4/atm-dev-protocol.json) confirms 23,104 training and 12,138 validation epochs, matching the protected ATM-epoch window audit. The official-test partition remained closed.

The [40-epoch development run](evidence/stage4/atm-dev-40.jsonl) peaked at epoch 19: image-averaged top-1 **2.284%** (68/2,977; chance 0.0336%) and single-presentation top-1 **0.700%** (85/12,138) against the 2,977 validation-image CLIP gallery. The later-epoch decline is why selection uses validation only. This is retrieval evidence on a training-derived split, not a published ATM reconstruction metric or an official-test result.

The [selected-checkpoint retrieval controls](evidence/stage4/atm-controls.json) use the same 2,977-image validation gallery. Image-group-deranged EEG predictions, matched random latent vectors, and an unconditioned mean of **training-image** features each attain **1/2,977 = 0.0336%** top-1 versus EEG's **68/2,977 = 2.284%**. These are one deterministic draw per control and demonstrate a real correspondence advantage on this development split; they are retrieval controls, not image-generation controls or an uncertainty interval.

```bash
.venv-ubm/bin/python scripts/audit_atm_features.py --root /workspace/things-eeg2/nm000232 \
  --features /workspace/things-eeg2/atm-train.pt --out /workspace/things-eeg2/atm-features-audit.json
.venv-ubm/bin/python scripts/prepare_atm_dev.py --manifest /workspace/things-eeg2/dev.jsonl \
  --out /workspace/things-eeg2/atm-dev-250hz
PYTHONPATH=/workspace/things-eeg2/atm-deps:/workspace/things-eeg2/ATM \
  .venv-ubm/bin/python scripts/train_atm_dev.py --manifest /workspace/things-eeg2/dev.jsonl \
  --data /workspace/things-eeg2/atm-dev-250hz --features /workspace/things-eeg2/atm-train.pt \
  --atm-root /workspace/things-eeg2/ATM --out /workspace/things-eeg2/atm-dev-run
```

[Meta's pinned EEG config](https://github.com/facebookresearch/universal-brain/blob/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed/universal_brain/configs/eeg.yaml) explicitly lists `thingseeg2: Gifford2022Large` in the base training corpus and explicitly excludes NOD. The [NeuralBench documentation](https://facebookresearch.github.io/neuroai/stable/neuralbench/models/universal_brain.html) also marks this study as overlapping. Meta describes benchmark exclusions and a reduced v0.1 release corpus, but the public evidence here does not establish exact subject/trial inclusion for the pinned weights or equivalence of Meta's holdout to the official THINGS reconstruction split. Treat THINGS-EEG2 as an exposure-flagged benchmark for UBM, not de novo generalization. Keep NOD and new OpenBCI recordings for evaluation of distinct data.

## Next experiments, in order

1. Establish the ATM development positive control after the full source audit. Preserve the official 200-image evaluation set and its nominal 80 presentations per image for a separate locked run. Verify counts **after** preprocessing when that run is opened.
2. Compare frozen UBM `[0, 1)` and `[-0.5, 1)` on identical presentations; record a published-epoch-convention comparator separately. At native 200 Hz and 100 samples/patch the two primary windows have two and three patches respectively. Compare target-response-overlapping patches (`[0, 0.2)` initially) with all ordered contextual tokens, using the same targets and matched readout. Staging verified BDF to FIF preserves signal and source clock; use a bounded recording-at-a-time processor lifecycle.
   The [real-data smoke](evidence/stage4/ubm-context-smoke.json) checks one matched validation presentation in both windows using an unmodified frozen Base v0.1 model and verified head-coordinate FIF. It confirms token shapes `[1, 63, 2, 768]` and `[1, 63, 3, 768]` with the target patch moving from index 0 to 1. This does **not** establish a semantic-decoding advantage; that requires the matched readout experiment above.

   `probe_things_context.py` implements the first development-only, matched-presentation readout. It intersects eligible one-second and extended-context windows before selecting disjoint train/validation image IDs with a fixed number of repeats; it fails closed on official-test rows. Native UBM may reject a saturated or flat window despite its valid manifest geometry: the probe isolates such presentations, excludes them from **both** conditions, and reports selected versus retained sample/image counts and every rejection. Its readouts are onset target patch, extended-context target patch, the mean of all extended-context tokens (all 768-wide), and a separate channel/time-ordered full-token readout (63 × 3 × 768 wide). The ordered readout has substantially greater capacity and must not be interpreted as an isolated timing effect. Each uses train-only standardized ridge fitting with a fixed regularization strength scaled by feature width, predicting the native 1,024-wide pooled *Large* RAE latent. It evaluates image-averaged validation retrieval in the same held-out Large RAE gallery, alongside image-group-deranged EEG and train-mean no-EEG controls. No checkpoint or hyperparameter is selected on validation. The script pins and verifies the Large checkpoint SHA-256, records source-image hashes and the development manifest hash, and never loads the official test.

```bash
.venv-ubm/bin/python scripts/probe_things_context.py --manifest /workspace/things-eeg2/dev.jsonl \
  --cache-dir /workspace/things-eeg2/native-fif --out /workspace/things-eeg2/ubm-context-pilot.json \
  --train-images 128 --val-images 64 --repeats 1 --batch-size 8
```

   This bounded pilot has at most 64 validation images and reports its actual post-quality-control gallery chance baseline; it cannot establish a full-benchmark context advantage on its own. Expand the matched cohort and repetition controls before drawing that conclusion.

   The [completed pilot summary](evidence/stage4/ubm-context-pilot-summary.json) is bound to the full pod artifact by SHA-256. Of 128 selected training and 64 validation presentations, one training sample failed UBM's saturated-channel check; all four conditions used the same retained 127 training and 64 validation presentations. Top-1 retrieval against the 64 held-out Large RAE targets was **0/64** for onset target, **1/64** for extended target, **1/64** for pooled context and **0/64** for the ordered full-token readout. The deranged-image-group control and training-mean no-EEG control each scored **1/64**, equal to gallery chance. A single hit is not evidence that context helps; the larger readout's extra capacity is also not a timing-controlled comparison. The pinned UBM's training exposure to THINGS and this pilot's tiny one-presentation-per-image training cohort prevent a generalization claim. Do not advance to image generation on the strength of these results. The raw artifact, including every stimulus digest and the encoder contract, remains on the persistent volume at `/workspace/things-eeg2/ubm-context-pilot.json`.
3. Start with averaging aligned EEG before the UBM forward pass. Clamp the development training comparison to four fixed nested presentations where available; use `1/4/16/40/80` only on a common set with sufficient verified official-test repetitions. Compare token averaging only after measuring the first method. If these do not produce useful conditioning, probe early/middle/final UBM layers with matched inexpensive readouts.

   The protected `[-0.5, 1)` audit admits only **191** training identities with at least four repetitions (186 with four, 5 with five); all 2,977 validation identities have at least four. `probe_things_repetitions.py` therefore selects a common four-repeat development cohort before quality gating, drops **entire image identities** if any of their four presentations fail native signal checks, and compares nested 1/4 budgets on the same surviving training identities and held-out gallery. The post-encoder condition averages frozen representations; the pre-encoder condition averages natively filtered/scaled, onset-aligned EEG inputs **after native signal preprocessing but before the frozen UBM transformer**. It verifies the per-session head-frame channel geometry is identical and checks that re-encoding one stored input agrees on the target/pooled readouts within GPU rounding tolerance. A real-data smoke found a maximum full ordered-token singleton/batch difference of 0.0209; the ordered readout is therefore **excluded** from this cross-averaging comparison rather than loosening its per-token equivalence gate. Both included paths use the same 768-wide train-only ridge rule and pinned Large RAE image features. This is not raw-BDF averaging, nor an official-test repetition evaluation.

```bash
.venv-ubm/bin/python scripts/probe_things_repetitions.py --manifest /workspace/things-eeg2/dev.jsonl \
  --cache-dir /workspace/things-eeg2/native-fif --out /workspace/things-eeg2/ubm-repetitions-dev.json \
  --train-images 128 --val-images 64 --batch-size 16
```

   The [completed four-repeat comparison](evidence/stage4/ubm-repetitions-dev-summary.json) selected 512 training and 256 validation presentations; six saturated channels caused whole-image exclusions, leaving **125 training and 61 validation images**, each with all four repeats in every condition. The 61-image gallery has a 1/61 chance baseline. Onset-target top-1 hits were **1/61** for one presentation, **0/61** for post-encoder four-repeat averaging and **2/61** for native pre-encoder four-repeat averaging; the latter's image-group derangement scored **3/61**. Pooled-context scores were **2/61**, **2/61** and **0/61** respectively. Other target-window readouts were at most 2/61. These small numbers do **not** establish an EEG-specific benefit from averaging or temporal context. The full checksum-bound artifact with all image hashes remains on the existing persistent volume. The official test stays closed, and generative conditioning has no demonstrated positive gate on frozen UBM + Large RAE yet.

   `probe_things_layers.py` is the next frozen-encoder diagnostic. It captures packed transformer outputs at blocks 3, 6, 9 and 12 during the **unchanged native forward pass**, applies the released final RMSNorm, and verifies block 12 reproduces the official final tokens. It uses the same protected, four-repeat eligible cohort, both-window signal-quality exclusions, whole-image dropping, pinned Large RAE targets and fixed train-only ridge rule as the repetition comparison. Each layer has equal-width target-patch and all-token mean readouts with nested 1/4 post-encoder averaging and an image-group derangement control; no validation-based layer selection is permitted in this probe. Its tiny development gallery and THINGS pretraining exposure still limit inference.

```bash
.venv-ubm/bin/python scripts/probe_things_layers.py --manifest /workspace/things-eeg2/dev.jsonl \
  --cache-dir /workspace/things-eeg2/native-fif --out /workspace/things-eeg2/ubm-layers-dev.json \
  --train-images 128 --val-images 64 --batch-size 16
```

   The [completed layer-probe summary](evidence/stage4/ubm-layers-dev-summary.json) is bound to the full persistent-volume artifact by SHA-256. It recovered **the same 125 training and 61 validation images and identical six quality rejections as the repetition study**; the four depths were 3, 6, 9 and 12. With a fixed 61-image gallery (chance 1/61), every EEG readout scored at most **2/61**. The one- and four-repeat target-patch scores at depths 3/6/9/12 were respectively **1/2**, **1/2**, **0/1**, and **1/0** hits. At depth 3 the four-repeat target derangement scored 0/61, but two EEG hits on this tiny gallery are not a robust early-layer gain; pooled-context derangements reached 2/61. The no-EEG mean scored 1/61. No consistent depth or repetition effect clears a correspondence gate. Keep generation and the official test closed; the next evidence-bearing step is a substantially larger **train-derived** evaluation or a separately justified representation/adapter hypothesis, fixed before inspecting its validation scores.
4. The official [RAE collection DiT inventory](https://huggingface.co/nyu-visionx/RAE-collections/tree/main/DiTs) lists DINOv2 DiTs under `wReg_base`, not Large. It does not establish that no third-party Large prior exists. Do not pad, truncate or reinterpret the 1,024-channel Large latents to feed a 768-channel Base DiT. Require a generator to pass a true-Large-latent encode/decode and conditioning check; if there is no verified compatible release, try a frozen generator conditioned by predicted Large features through a small adapter, or image-space refinement of the direct RAE output. Keep class labels, true images and their captions out of generation.
5. Report original, true-image RAE oracle, direct EEG, generative EEG, shuffled EEG, matched-random EEG and no-EEG results using common stimuli, seeds, sampler and steps. Score semantic correspondence and spatial/appearance fidelity separately. Recognizability without a real-over-controls correspondence advantage is not a pass.

## Full-cohort frozen UBM development protocol

The native processor filters (including zero-phase notch), resamples, and fits a channelwise `RobustScaler` on the recording before returning windows. The protected manifest stops raw window overlap but does not isolate those operations when train and validation share a recording. The primary `recording-disjoint` protocol therefore holds out `sub-01/ses-04/task-train_run-05` in its entirety, uses validation targets only from that run, and keeps their other presentations out of training by identity. This isolates *train recordings from validation recordings*, not windows within the held-out recording: native scaling still uses unlabeled held-out recording samples and the result is not a causal/streaming estimate. Keep the Phase 5 warning `filter_length (6601) is longer than the signal (0)` in the log; its impact on individual windows has not been established. Do not suppress it or silently change native preprocessing.

Train fixed-alpha ridge (`100`) on every quality-passing training presentation eligible in **both** windows. No repeat minimum is imposed on training. Compare the final onset-target readout with extended-context blocks 3/6/9/12 using target-patch, all-token and fixed occipital target-patch pooling (O1/Oz/O2/PO3/PO4/PO7/PO8/POz, where present). Both windows pass the same quality gate. The primary run uses one presentation from the isolated recording. The separate `native-shared` reproduction uses the original mixed-recording split and evaluates nested one/four presentations of the same validation identities against the same gallery; it cannot establish preprocessing independence. Do not infer a causal repetition effect by comparing different protocols or galleries.

The primary target is the pinned pooled Large RAE latent; the optional audited ATM CLIP training features provide a diagnostic target for the same UBM readouts. This is not an ATM-to-RAE evaluation. Report tie-aware top-1/5/10, median rank, pairwise identification, 4,096 image-label permutations for the top-1 null, a separate randomized derangement distribution, paired image-bootstrap intervals against the train-image mean and Holm-adjusted top-1 p-values within each report. Only the recording-disjoint Large RAE evidence can support advancement; require adjusted p < .05 and a paired top-1 improvement interval above zero, then reproduce any selected readout before training a generator. The image bootstrap is conditional on the fixed gallery and does not measure across-recording or subject uncertainty.

```bash
.venv-ubm/bin/python scripts/benchmark_things_ubm.py \
  --manifest /workspace/things-eeg2/dev.jsonl \
  --native-cache /workspace/things-eeg2/native-fif \
  --features-cache /workspace/things-eeg2/stage4-feature-banks \
  --clip-features /workspace/things-eeg2/atm-train.pt \
  --out /workspace/things-eeg2/ubm-full-disjoint.json
```

For the secondary run add `--protocol native-shared` and use a distinct output file. Feature banks are atomic and checked against the ordered IDs, source content, extraction code, model and runtime fingerprints. This protocol does not open the official test. ATM-to-RAE, channel-preserving or learned pooling, and EEG-conditioned generation remain separate follow-up experiments.

The [completed recording-disjoint full-cohort summary](evidence/stage4/ubm-full-disjoint-summary.json) is bound to `/workspace/things-eeg2/ubm-full-disjoint.json` by SHA-256. It trained on **20,953** quality-passing presentations (**10,117** images) against a **2,922**-image held-out gallery (chance 1/2922 ≈ 0.034%) with **no shared recordings**. Across 26 Large/CLIP × readout comparisons, every Holm-adjusted top-1 p-value was ≥ **0.063**. The strongest Large RAE readouts were occipital pools at layers 9 and 12 (**5/2922 = 0.171%** top-1; top-5 0.685%; median ranks ≈ 990/986; pairwise ≈ 0.613). Their unadjusted permutation p-values were ≈ 0.0024/0.0034, but Holm-adjusted values were ≈ **0.063/0.085**, and the paired bootstrap intervals for the no-EEG delta were **[0, 0.00308]**. Onset-target Large RAE stayed at chance (**1/2922**). Best CLIP diagnostic top-1 was **2/2922**. This run therefore **fails** the pre-specified advancement gate. Keep generation and the official test closed; next evidence steps are ATM-to-Large-RAE, channel-preserving/learned pooling on the cached banks, or a separately justified adapter protocol fixed before inspecting validation.

The locked [occipital electrode-resolution comparison](evidence/stage4/ubm-occipital-resolution-summary.json) reused the same recording-disjoint cohort and Large RAE gallery. Layer-12 pairwise identification was **55.88%** for global mean, **61.41%** for occipital mean and **58.91%** for electrode-specific ridge maps averaged over O1/Oz/O2/PO3/PO4/PO7/PO8/POz. The electrode-specific versus occipital-mean pairwise delta was **−2.49 pp** with cluster-bootstrap 95% CI **[−2.96, −2.04]**; occipital mean versus global mean was **+5.53 pp** with CI **[+4.86, +6.17]**. The pre-specified +1 pp electrode-specific gate failed. Keep occipital pooling as the spatial baseline. Zero-duration `BAD_ACQ_SKIP` annotations explain the recurring filter-length warning; they are trailing acquisition-skip markers, not selected EEG windows.

The locked [temporal-alignment comparison](evidence/stage4/ubm-temporal-alignment-summary.json) holds the occipital-mean layer-12 readout fixed and compares native 500 ms patches at early **[−0.2, 0.3)**, onset **[0, 0.5)**, and late **[0.2, 0.7)**, plus the prior contextual **[−0.5, 1)** middle-patch reference, on a matched recording-disjoint cohort (`WindowSpec` now allows post-onset native patches). It trained on **20,931** presentations (**10,109** images) against a **2,910**-image gallery. Pairwise identification was **61.48%** onset, **61.34%** context, **59.22%** early and **57.93%** late. Versus onset, early was **−2.26 pp** (CI **[−3.05, −1.50]**), late **−3.56 pp** (CI **[−4.38, −2.76]**), and context **−0.15 pp** (CI **[−0.75, +0.43]**). The pre-specified +1 pp / CI>0 offset gate failed. Keep onset **[0, 0.5)** as the temporal baseline. Generation and the official test stay closed; next evidence steps remain ATM-to-Large-RAE, a learned geometry-aware readout fixed before inspecting validation, or another separately justified adapter protocol.

```bash
.venv-ubm/bin/python scripts/benchmark_temporal_alignment.py \
  --manifest /workspace/things-eeg2/dev.jsonl \
  --native-cache /workspace/things-eeg2/native-fif \
  --features-cache /workspace/things-eeg2/stage4-feature-banks \
  --predictions-out /workspace/things-eeg2/ubm-temporal-alignment.predictions.safetensors \
  --out /workspace/things-eeg2/ubm-temporal-alignment.json
```

## Per-electrode readout bank: result

Run on the L4 with the same recording-disjoint cohort as the occipital benchmark; the reference check confirmed identical train/validation IDs and rejections against the full-disjoint artifact. The [evidence summary](evidence/stage4/ubm-electrode-bank-summary.json) is bound to `/workspace/things-eeg2/ubm-electrode-bank.json` by SHA-256.

- **Primary (pre-registered): channel-preserving concatenation** of eight layer-12 onset tokens, one ridge (α = 100), reached pairwise identification **66.44%** versus **61.41%** for occipital mean. Delta **+5.03 pp**, cluster-bootstrap CI **[+4.31, +5.74]**. The gate passes on pairwise identification.
- **Derangement control:** scoring each image with another image's EEG readout drops pairwise to **49.75%**, which is chance. The pairwise gain therefore depends on image-specific EEG matching.
- **Top-1 does not corroborate it:** 2 of 2,922 images (**0.068%**, chance 0.034%), permutation p = 0.26, and the no-EEG top-1 delta CI is **[−0.068, +0.171] pp**. The pre-specified primary metric is pairwise, but top-1 is not supported.
- **Separate per-electrode readouts did not win:** pairwise ranged **55.8–60.9%** (O1 58.8, O2 57.7, OZ 60.9, PO3 58.7, PO4 55.8, PO7 57.6, PO8 56.5, POZ 57.8). None clears the gate; Holm-adjusted top-1 p-values are at least 0.176.

**Dimension-matched control result:** the PCA-768 readout reached pairwise **67.11%** (delta **+5.71 pp** versus occipital mean, CI **[+5.06, +6.41]**). The pre-registered rule therefore passes: capacity does not explain the concatenation gain. Its derangement is at chance (49.61%). Top-1 is **9 of 2,922 (0.31%)**, permutation p = 0.0002, Holm p = 0.002 across all ten readouts, and the no-EEG top-1 delta CI is **[+0.068, +0.513] pp**, excluding zero. This is the first top-1 result that clears chance and no-EEG. It is also the best of ten readouts, chosen after the fact, so it needs confirmation on a different held-out run or subject before it can be treated as established. The concatenation's top-1 (2 of 2,922) remains unresolved.

**Dimension-matched control (pre-registered rule):** a PCA-768 readout, fit on training features only, followed by the same ridge (α = 100). The joint spatial-readout claim survives only if this control's pairwise delta versus occipital mean is at least +1 pp with cluster-bootstrap CI above zero. Otherwise the gain is attributed to capacity, not channel structure.

Interpretation: the earlier rejection stands for averaging separately fitted electrode predictions (58.91%). The gain comes from a **joint, channel-preserving** readout, not from separate per-electrode readouts. Two caveats remain: the concatenation has 6,144 features versus 768 for pooling, so a dimension-matched control (PCA-768 fit on training) is required; and the single-run, single-subject gallery leaves top-1 unresolved. Generation remains closed.

## Pre-registered per-electrode readout bank (run above)

Fixed before any validation score is inspected. The regional mean is abandoned as the primary readout. The earlier electrode-specific test averaged eight per-electrode predictions into one output, which lost to occipital pooling. This protocol keeps each readout separate.

- **Features:** frozen UBM Base, layer 12, native onset patch **[0, 0.5)**, one 768-dim token per montage electrode. Start with the eight occipital electrodes, then extend to the full montage in a second stage. The layer-12 onset cohort is the one used for the temporal baseline.
- **Readouts:** one ridge readout per electrode (α = 100, fit on training recordings only). Each readout is scored separately on the recording-disjoint validation gallery. No averaging, and no validation-based selection of electrodes.
- **Combination (this round):** one pre-specified channel-preserving readout that concatenates the eight 768-dim electrode tokens (6,144 dims) into one ridge with α = 100. Learned weighting over the separate readouts is deferred to a second protocol with its own leave-one-run-out design.
- **Controls:** no-EEG training mean (built into every readout's summary) and a seeded single-cycle derangement, where each validation image is scored with another image's EEG readout.
- **Primary metric and contrast:** pairwise identification of the channel-concatenation readout versus the occipital-mean baseline, cluster-bootstrap CI > 0 and a +1 pp gate. Per-electrode readouts are secondary and reported with Holm adjustment across all nine readouts' top-1 permutation p-values.
- **Note on this revision:** the primary contrast was named as the channel concatenation before running. The earlier draft's "best pre-specified combination" was ambiguous and has been replaced by this single contrast.
- **Stop rule:** if no readout or combination clears the gate, the Large RAE EEG-readout line is closed for this subject. Generation and the official test stay closed.


## Pre-registered confirmation on a second held-out recording

Fixed before the confirmation run and before any of its validation scores are inspected. It re-tests the joint channel readout and its dimension control on a different held-out recording, and replaces top-1 as the retrieval read-out with top-10.

- **Holdout:** `things-eeg2/sub-01/ses-03/task-train_run-05`: 3,342 presentations and 2,972 image identities. Chosen because the manifest shows zero image-identity overlap with the ses-04 run-05 gallery (2,977 identities), no shared recording, and the same run index as the first holdout. Its manifest labels are all `train`; its validation role comes from this protocol, not from the label.
- **Training:** `train`-labelled presentations of every other recording, excluding any presentation whose image identity is in the holdout gallery. Other-run presentations with holdout identities that are labelled `train` (8,776 rows) are removed by identity. The ses-04 run-05 recording and its interleaved `val` rows stay out of training, as in the first protocol.
- **Gallery:** one presentation per holdout identity (the first sorted key), after the same quality rejections. Dry run on the manifest, before any EEG extraction: 14,122 training presentations (7,182 images) and 2,971 gallery images. Training is smaller than the ses-04 cohort's 20,953 presentations because other runs' copies of these identities are removed. This is a stated confound for absolute levels. Within-protocol contrasts, which share the same training pool, are unaffected.
- **Readouts and fitting:** unchanged from the per-electrode readout bank: occipital mean (baseline), channel-preserving concatenation (primary), PCA-768 dimension control, and the eight separate electrode readouts (secondary). Layer 12, native onset patch [0, 0.5), one ridge with α = 100 fit on training recordings only, seed 20261212.
- **Primary gate (pairwise identification):** the concatenation must beat occipital mean by at least +1 pp with a cluster-bootstrap 95% CI above zero, **and** the PCA-768 control must also clear +1 pp with CI above zero. Both must pass on this holdout.
- **Retrieval read-out (top-10):** k = 10 of 2,972 (chance 10/2,972 ≈ 0.34%), paired against occipital mean with the same cluster bootstrap. Pass requires the concatenation's top-10 delta CI above zero and the PCA-768 control's top-10 CI above zero. Top-1 is reported for comparison with earlier runs only and is not part of any gate.
- **Controls:** the seeded single-cycle derangement must score pairwise within 1 pp of chance (50%). The no-EEG baseline is the training-mean predictor, as in earlier runs.
- **Per-electrode readouts:** reported with pairwise and top-10 paired deltas. They do not gate the decision.
- **Stop rule:** if either primary gate fails, the joint-readout claim is not replicated on this holdout, and generation and the official test stay closed.
- **Provenance:** the script gained a `--holdout` argument and an optional `--reference-artifact`. The default holdout reproduces the ses-04 run-05 train and validation digests from the historical full-disjoint artifact before any run.

### Confirmation result (ses-03 run-05 holdout)

Run on the L4 at commit `3caf001` (the pre-registration), with the artifact bound by SHA-256 in the [evidence summary](evidence/stage4/ubm-electrode-confirm-ses03-summary.json). The cohort had 14,066 training presentations (7,146 images) and 2,971 gallery images after 56 quality rejections. Its train and validation digests are recorded in the summary. The gallery shares no image identity with the ses-04 run-05 gallery.

- **Primary gate passes:** channel concatenation **67.11%** versus occipital mean **61.97%** pairwise, delta **+5.14 pp**, cluster-bootstrap CI **[+4.34, +5.91]**. The first holdout gave +5.03 pp.
- **Dimension control passes:** PCA-768 reached **68.04%**, delta **+6.07 pp** versus occipital mean, CI **[+5.37, +6.75]**.
- **Derangement at chance:** concatenation 50.28%, PCA-768 49.94%.
- **Top-10 gate passes:** top-10 is 1.68% (50 of 2,971) for both the concatenation and PCA-768, against 1.04% for occipital mean and 0.34% chance. The paired delta is **+0.64 pp**, with CIs **[+0.07, +1.24]** for the concatenation and **[+0.13, +1.15]** for PCA-768. The lower bound of the concatenation's interval is close to zero, so this margin is small.
- **Top-1 (historical only, not gated):** concatenation 6 of 2,971 (0.20%), occipital mean 3 of 2,971. The paired delta is +0.10 pp with CI [−0.10, +0.30], so top-1 is not supported as a contrast against occipital mean.
- **Per-electrode readouts (reported only):** pairwise 55.9–61.4%, none above occipital mean (61.97%). The averaged electrode-specific readout reached 60.19%. This matches the earlier finding that separate per-electrode readouts do not help.

Interpretation: the joint channel-preserving readout replicates on a second held-out recording of sub-01. The PCA-768 control clears its gate and beats the concatenation on both holdouts (+0.67 and +0.93 pp), so the gain comes from the joint multi-electrode pattern rather than from the 6,144-dimensional width. This is still one subject. The training pool here is smaller than in the first holdout (14,066 versus 20,953 presentations), so absolute levels are not comparable across holdouts. Within-protocol contrasts share a pool and are the valid comparisons. Generation and the official test stay closed.

The [control summary](evidence/stage4/ubm-electrode-control-summary.json) now records that its local copy was pulled and hash-verified.

## Stage 4 continuation addendum (audit fixes, `sub-02` replication, ATM positive control)

Preserving commit `6c39a840fa0fd297dbf3213cdea81043a8702f48` as the Stage 4 retrieval reference, four follow-up items were completed before transitioning the primary decoding architecture to Stage 5:

1. **Temporal contract & leakage audit fixes (`scripts/benchmark_things_ubm.py`, `scripts/benchmark_occipital_resolution.py`):**
   - **Temporal clarification:** Stage 4 `layer_12_occipital_tokens` has shape `(N, 8, 3, 768)` extracted from a contextual `[-0.5, 1.0)` forward pass; selecting `patch 1` corresponds to the middle contextualized `[0, 0.5)` patch (NOT an isolated `[0, 0.5)` encoder window). Using all 3 contextual patches `(0, 1, 2)` on `sub-01` `ses-04/run-05` underperformed middle patch `(1,)` (`channel_concat_pca768` 64.36% vs 67.11%, −2.75 pp; `channel_concat` 64.80% vs 66.44%, −1.64 pp).
   - **PCA-768 whitening & ridge note:** `PCA(768)` acts as both dimensionality reduction and spectral truncation / variance redistribution before isotropic Ridge (`α = 100`), rather than a pure width-only control.
   - **Adjacent-holdout window audit:** `audit_adjacent_holdout_leakage` verified **0** violations in the primary `ses-04/run-05` protocol, while flagging **9,635** training windows in the secondary `ses-03/run-05` confirmation whose `[-0.5, 1.0)` context overlapped an adjacent held-out stimulus presentation. **Important audit correction:** the historical `ses-03/run-05` confirmation therefore did **not** satisfy strict contextual stimulus exclusion and must **not** be treated as strictly stimulus-disjoint evidence; `repartition_for_holdout` now enforces strict window-level exclusion before windowing, and the new `sub-02` `ses-04/run-05` replication provides independent strictly disjoint support for the joint-electrode gain.
2. **Reusable standalone Stage 4 inference artifact (`src/mindseye/stage4_readout.py`):**
   - Exported `sub-01` `ses-04/run-05` (`channel_concat_pca768` **67.11%**, top-10 **1.75%**, MRR **0.01069**, cos diff **+0.0561**) with **`0.0`** standalone reload max abs error.
3. **Second-subject replication on `sub-02` (`ses-04/run-05`, 20,951 train / 2,982 val; [`ubm-sub02-ses04-readout.json`](evidence/stage4/ubm-sub02-ses04-readout.json)):**
   - `occipital_mean`: pairwise **61.58%**, top-10 **0.97%**, cos diff **+0.0386**.
   - `channel_concat`: pairwise **65.38%** (+3.80 pp), top-10 **2.05%**, MRR **0.01103**, median rank **852.5**.
   - `channel_concat_pca768`: pairwise **66.12%** (**+4.54 pp**, 95% CI `[+3.85, +5.21]`), top-10 **1.81%** (+0.84 pp, CI `[+0.34, +1.34]`), MRR **0.01009**, median rank **832.0**, cos diff **+0.0532**; derangement controls 50.46–50.51%, standalone reload error `0.0`.
4. **ATM positive-control generation (`SDXL-Turbo + h94/IP-Adapter ViT-H-14`, `n=32` scored / `n=8` grid; [`stage4-gen-atm.json`](evidence/stage4/stage4-gen-atm.json), [`atm-generation-grid.png`](evidence/stage4/atm-generation-grid.png)):**
   - Verified `cos(IP-Adapter ViT-H, atm-train.pt) = 0.9773`.
   - Oracle (true ViT-H & ATM CLIP): CLIP cos **0.837** (100% pairwise), Large RAE cos **0.703** (99.4% pairwise).
   - ATM EEG averaged (4 repeats): CLIP cos **0.306**, pairwise **74.3%** (+0.064 diff), RAE pairwise **68.2%**.
   - ATM EEG single-presentation: CLIP cos **0.254**, pairwise **62.6%** (+0.028 diff), RAE pairwise **61.3%**.
   - Null controls (shuffled EEG 49%, random 51%, unconditional 48%) all sat at chance.

Stage 4 frozen 8-electrode occipital ridge baselines are preserved here as historical references; active development moves to **Stage 5 ([`docs/STAGE5.md`](STAGE5.md))**.

