# Stage 8.7: can a live EEG stream improve its own reconstruction?

Status: phases A to C are done, D is running, E to H are open. R0 stays the default. The plan is `docs/STAGE8_7_PLAN.md`, the history of the work is `docs/assets/stage8_7/ledger.jsonl`. All values below come from inner images; nothing outer or sealed was read.

## Phase A

Two copies of E86 load alike, and the parents reproduce their published scores (`preflight.json`). The largest difference between R0 and an untrained student is 9.5e-7.

### What repetition is worth

Identification of E86 at 510 ms, gain in percentage points over the mean of the single scores (`repeats.json`). Intervals are 95% bootstraps over images.

| Two presentations of one image | Mean of predictions | Mean of raw EEG | Raw minus predictions | Images |
|---|---|---|---|---|
| Same person, same run | +5.10 [3.89, 6.39] | +2.95 [0.58, 5.25] | -2.16 [-4.42, +0.02] | 115 |
| Same person, across runs | +4.58 [4.17, 5.00] | +3.62 [2.89, 4.39] | -0.96 [-1.69, -0.20] | 606 |
| Different participants | +5.42 [5.16, 5.67] | not defined | | 713 |

- Averaging predictions is better than averaging EEG across runs. Within a run the difference is not resolved.
- Four presentations: no group within a run, 11 images across runs. No conclusion.

### What the clock is worth

The deadline is 510 ms after an onset that the model does not know. The last update is then up to one stride old; the score is the mean over all clock positions.

| Stride | C | E86 |
|---|---|---|
| 500 ms | 51.8% | 52.5% |
| 100 ms | 63.4% | 67.3% |
| Difference | +11.6 [10.6, 12.5] | +14.8 [13.7, 15.9] |

This supports the 100 ms clock. It measures how often an update falls into the short informative response, not whether several updates add up. They do not on THINGS:

| Ticks of one presentation, E86 | 310 | 410 | 510 | 610 | 710 ms |
|---|---|---|---|---|---|
| Identification | 48.0% | 53.1% | 74.7% | 51.6% | 46.5% |

The mean of 510 and 610 ms is 6.2 points worse than 510 ms alone. The model was trained at 460 to 560 ms, so this shows where this model can read the EEG, not where the brain holds information. Whether longer viewing helps is a question for NOD, in C.

## Corrections after the review of 26 December

Made while B was training and before C started. No outer data had been opened.

| Point | Finding | Correction |
|---|---|---|
| Training windows of B in inner history | 11,666 of 57,663 fit rows shared samples with inner stream intervals, 21% of the inner time. The windows on which B is selected were not affected | The windows are cut out of the inner intervals, and the inventory proves that nothing is shared. Inner updates with a label over five phases: 35,985 to 33,580; with three updates before: 23,863 to 16,777; spans of at least 4 updates: 4,403 to 3,116, of at least 16: 9 to 6. Later cuts are below |
| Negatives of B1a | The last batch of a pass was filled from the expanded pool | B1a is trained again with negatives from the old images only. The first result is kept in `direct_first.json` |
| Dropout of frozen modules in C | LoRA dropout was active before LoRA was trained | Only modules with trained parameters leave evaluation mode |
| Spatial center of NOD | Scores used the THINGS center in the smoothing step | NOD center; the 4x4 cosine without smoothing is reported separately |
| Fixation in C | The previous image was scored up to 375 ms after the next onset | Scores stop at the next onset. What is left afterwards is reported as carryover |
| Training budget in C | A pass has 29 steps with single windows and several hundred with the stream | A third arm uses single windows and the number of steps of the stream |
| Checkpoints in C | Only the parent was checked | Digest of parent, configuration, split, updates, targets, code, sampler and seed |
| Pixels in the preflight | Largest difference 0.31 at a latent difference of 9.5e-7 | Explained: the four DiT steps amplify rounding. R0 with 1e-6 of noise differs as much (mean 0.0028) as the untrained student (0.0027). ConvNeXt cosine 0.9992, identification +0.07 points (`pixels.json`) |
| Weight of sparse chunks in the stream arms | The loss was divided by the presentation weight of its own step. On the real schedules a presentation got up to 9.5 to 15 times its intended weight in a single pass, and 1.9 to 4.3 times over 16 passes. The median was 0.92 to 0.98 | Every step is divided by the mean presentation weight per step of the pass. Applied before C started |
| Calibration and selection in the streams | Both were one role, `inner` | Two roles with whole intervals and no shared sample. Selection takes precedence |
| Training windows of the parent C (Stage 8.4) | See below | Cut out of the held streams, and B is scored again on untouched rows |

The arms of C still differ in images per step: about 10 with the stream, 127 with single windows. The arm with equal steps matches the number of updates, not this.

## Windows inherited from Stage 8.4

C, the parent of R0 and of every arm in B, was trained on sub-01 and 02 in Stage 8.4. That stage held back images, but not the samples around them. Its training order was drawn again from its seed; row counts, steps and the held rows match its saved files. Up to the epoch that was kept, it used 42,678 different windows.

| Selection rows of sub-01 and 02 | |
|---|---|
| All | 1,258 rows, 714 images |
| Share samples with a training window of C | 1,024 rows (81%), on average 74% of the window |
| Untouched | 234 rows, 219 images |

- The images of these rows were not trained. The shared EEG was trained with the label of a neighbouring image, so this can move a score in either direction.
- It concerns the inner selection. The held-out recordings (sessions 7 and 17) are not in the training data of C.
- R0 and all arms share this parent, so differences between them are less exposed than absolute scores. That is an expectation, not a result.
- E86 was also trained in Stage 8.6 on 6,848 rows of sub-04 to 09 that share samples with inner windows. Models that continue E86, T among them, inherit this.

`--phase A --inherited` runs after C. It scores all arms on the 234 rows untouched by C and on 203 rows (189 images) untouched by every training before B. It stops if a reloaded arm does not repeat its recorded scores. These images already took part in the choice of epochs and rates, so this is a sensitivity analysis: **T stays fixed whatever it shows.**

### Trainings before Stage 8

An upper bound: every cached trial of a training image counts as read. Windows of those stages start at the onset and last 500 ms.

| Development images in the held recordings 7 and 17 | Rows | Share samples with Stage 6.1 and 6.6 | Share samples with Stage 6.7 and 7 |
|---|---|---|---|
| Sub-01 | 372 | 116 (31%), on average 74% of the window | 0 |
| Sub-02 | 474 | not trained on sub-02 | 0 |

- The encoder LoRA of Stages 6.1 and 6.6 is an ancestor of all later models. Their cache was purged against another set of reserved images.
- Sub-02 is free of shared samples. Its gain of C over A in Stage 8.4 on held recordings was +7.6 points [5.5, 9.8] at unseen timings. Sub-01 had +6.6 [3.6, 9.7], but some of its rows are touched.
- Neither is independent of the recording: Stage 6.7 and 7 trained on other presentations inside recordings 7 and 17 (286 and 307 seconds). The claim that holds is "no shared samples", for sub-02 only.
- A and C share these ancestors, so the overlap concerns their scores more than their difference.

### Held THINGS streams after all cuts

The windows of B, C and E86 are cut out. No sample is shared between roles or with these trainings; the trainings before Stage 8 are not cut out.

| Held THINGS streams | Selection, 8 people | Selection, sub-01 and 02 | Calibration, 8 people | Calibration, sub-01 and 02 |
|---|---|---|---|---|
| Updates with a label, five phases | 6,000 | 1,346 | 1,431 | 253 |
| Of these with three updates before | 2,184 | 403 | 480 | 62 |
| Spans of at least 4 updates, phase 0 | 446 | 79 | 98 | 15 |
| Spans of at least 8 | 3 | 0 | 0 | 0 |
| Spans of at least 16 | 0 | 0 | 0 | 0 |

### Confidence in earlier results

| Result | Confidence |
|---|---|
| Inner model selection in Stages 8.4 to 8.7 | Compromised by shared samples |
| Gain on held recordings in Stage 8.4 | Credible. Free of shared samples for sub-02, not for sub-01 |
| Differences between the arms of B | Provisional |
| Comparisons over time on NOD | Not affected by this overlap |

### Rule for new architectures

1. Evaluation partitions are fixed before any component is trained, including LoRA, spatial ridge and auxiliary heads.
2. Every checkpoint has a manifest of the windows that trained it.
3. The manifest contains those of its parents.
4. "Independent of the recording" needs a clean manifest over all ancestors.
5. The architecture that is finally chosen is trained once more from the pretrained UBM on one clean split.

Phase E is the first to write such manifests. Rule 5 is not part of Stage 8.7.

## Phase B

Mean of three seeds on the inner selection of sub-01 and 02, which shares samples with C (above). Points of identification off-center.

| Arm | J | Minus R0 | Minus E86 |
|---|---|---|---|
| E86 | 2.62 | +1.55 [1.11, 1.99] | |
| One query from C (B2q1) | 2.35 | +1.22 [0.77, 1.66] | -0.33 [-0.56, -0.10] |
| Eight queries from C (B2q8) | 2.68 | +1.53 [1.06, 1.99] | -0.03 [-0.26, 0.20] |
| E86 continued, old images (B1a) | 2.83 | +1.77 [1.31, 2.21] | +0.21 [0.11, 0.32] |
| E86 continued, more images (B1b) | 2.88 | +1.74 [1.28, 2.20] | +0.19 [0.08, 0.30] |
| **B1b, twice as long: T** | **2.97** | +1.83 [1.36, 2.30] | +0.28 [0.13, 0.43] |

- More images add nothing to identification: B1b minus B1a is -0.03 [-0.11, 0.05].
- All gains over E86 are small. At the aligned timing none is resolved.
- The control with tied queries (B2t) was not needed and did not run.

## Phase C

Inner runs of NOD, 472 images in the paired panel, 2,360 pairs. Identification; chance is 50%.

| Mean of three seeds | Early | Late | 510 ms | 810 ms | Mean of both |
|---|---|---|---|---|---|
| T unchanged | 50.7% | 48.6% | 51.9% | 48.8% | 50.4% |
| Single windows | 51.9% | 49.7% | 53.0% | 49.9% | 51.9% |
| **Single windows, steps of the stream: N** | **55.4%** | **55.1%** | 55.7% | 54.9% | 56.6% |
| Stream | 53.4% | 52.6% | 54.1% | 52.8% | 54.3% |

| N, points | Seed 33 | Seed 34 | Seed 35 |
|---|---|---|---|
| 810 ms minus 510 ms | -1.22 [-3.51, 1.18] | -0.29 [-2.55, 2.04] | -1.00 [-3.28, 1.39] |
| Mean of both minus the held 510 ms | +0.66 [-0.61, 1.93] | +1.31 [0.10, 2.55] | +0.66 [-0.61, 1.96] |
| Mean of both minus 810 ms | +1.87 [0.56, 3.21] | +1.60 [0.28, 2.91] | +1.65 [0.34, 2.93] |

- Later EEG carries information: N reads the late window 4.3 to 4.8 points above shuffled EEG, with every lower bound above 2.
- That it adds to the held 510 ms prediction is not resolved. All seeds are positive, one of three excludes zero.
- T does not transfer without training. It is not above shuffled EEG in the early bin and below it in the late one.
- N is weak for sub-01: 53.3% [50.3, 56.3] at 510 ms, against 58.1% [55.0, 61.1] for sub-02 (seed 33).
- The number of steps matters more than the sampler: equal steps minus one pass is +5.4 points late [2.8, 8.0]. With equal steps the stream is 2.5 points worse late [-4.0, -1.0]; it sees about 10 images per step instead of 127.
- N was best at epoch 15 or 16 of 16, so the limit of 16 epochs may have ended the training early.

## What each data set is for

| | THINGS | NOD |
|---|---|---|
| Presentations | short, rapid changes | 800 ms |
| Used for | representation, robustness to timing, reaction to a new image | accumulation, persistence, descending feedback, recovery |
| Not used for | claims about long recurrence | |

Long recurrence is therefore selected and judged on NOD, and NOD carries the main recurrence experiment. Its held runs are whole: every one gives a span of more than 16 updates.
