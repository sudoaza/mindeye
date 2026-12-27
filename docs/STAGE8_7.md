# Stage 8.7: can a live EEG stream improve its own reconstruction?

Status: phases A to E are done for seed 33, F-D is done, F-U is ready, F-UD, F-I, G and H have not started. R0 stays the default. The plan is `docs/STAGE8_7_PLAN.md`, the history of the work is `docs/assets/stage8_7/ledger.jsonl`. All values below come from inner images; nothing outer or sealed was read.

## Summary so far

A learned recurrent state has shown no benefit so far. Correcting the current window has: about +4 points late on NOD, with and without history. It costs 0.25 points on THINGS 4x4 and is formally rejected by that guard. The gain comes from correcting the EEG tokens (U), the loss from correcting the image representation (D). One seed, inner images.

- **Direct model:** T is the best THINGS model. Its gain over R0 holds on images whose EEG no earlier training touched. Its small gain in identification over E86 does not.
- **Clock:** updating every 100 ms instead of every 500 ms gives +14.8 points when the onset is unknown.
- **Longer viewing:** after training on NOD, EEG after 625 ms can be read above chance.
- **Simple averaging on NOD:** +1.48 points [0.72, 2.26] over the direct late prediction, from EEG outside the current window. Against holding the 510 ms prediction the gain is not resolved: +1.05 [-0.81, 2.92].
- **Simple averaging on THINGS:** no gain. Images change too fast.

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

### Scores on untouched rows

`--phase A --inherited`, seed 33 (`inherited.json`). Every reloaded arm repeats its recorded scores to within 1.9e-7. These images already took part in the choice of epochs and rates, so this is a sensitivity analysis and **T stays fixed**.

| J minus R0 | All, 714 images | Untouched by C, 219 | Untouched by every training before B, 189 |
|---|---|---|---|
| E86 | +2.69 [2.12, 3.25] | +3.08 [1.95, 4.20] | +2.96 [1.84, 4.17] |
| B1a | +2.87 | +3.03 | +2.96 |
| B1b | +2.89 | +3.13 | +3.10 |
| **T** | **+3.04 [2.49, 3.60]** | **+3.27 [2.14, 4.40]** | **+3.25 [2.14, 4.46]** |
| B2q1 | +2.32 | +2.64 | +2.56 |
| B2q8 | +2.65 | +2.89 | +2.81 |

| Off-center, T minus E86 | All | Untouched by C | Untouched by every training before B |
|---|---|---|---|
| Identification, points | +0.29 [0.09, 0.49] | -0.14 [-0.51, 0.22] | -0.04 [-0.43, 0.34] |
| 4x4 cosine | +0.0010 [0.0007, 0.0013] | +0.0013 [0.0006, 0.0019] | +0.0015 [0.0008, 0.0023] |
| J | +0.34 [0.21, 0.47] | +0.19 [-0.07, 0.44] | +0.29 [0.01, 0.57] |

- The gains over R0 do not depend on the shared samples: T identifies +1.76 [0.67, 2.85] and +2.08 [0.92, 3.24] points better on the two untouched subsets.
- What T adds to E86 on untouched rows is a small gain in the spatial field, not in identification. The subsets are small, so a gain of the size seen on all rows cannot be excluded.
- T has the highest J in every subset.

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

## Phase D

Fixed rules that combine the last predictions of N (NOD) and T (THINGS), without a new network (`history.json`). The taps are five learned weights.

### NOD

Identification, mean of three seeds, 12,447 updates of 476 images. "Held" is the direct 510 ms prediction, kept until 810 ms.

| Rule | Early | Late | Late minus direct | 810 ms minus held |
|---|---|---|---|---|
| Direct | 55.35% | 55.09% | | -0.82 [-3.04, 1.50] |
| Last | 53.69% | 55.67% | +0.58 [-0.22, 1.40] | -0.30 [-2.35, 1.71] |
| Mean of 2 | 55.05% | 56.12% | +1.03 [0.55, 1.49] | +0.17 [-1.97, 2.35] |
| Mean of 3 | 54.27% | 56.67% | +1.58 [0.73, 2.42] | +1.14 [-0.77, 3.06] |
| Mean of 5 | 52.67% | 56.36% | +1.26 [-0.05, 2.61] | +1.19 [-0.14, 2.47] |
| EMA 0.25 | 55.31% | 55.84% | +0.75 [0.46, 1.03] | -0.01 [-2.14, 2.25] |
| EMA 0.5 | 54.73% | 56.38% | +1.29 [0.63, 1.97] | +0.78 [-1.13, 2.75] |
| EMA 0.75 | 53.43% | 55.93% | +0.84 [-0.42, 2.14] | +0.57 [-1.04, 2.17] |
| **Five taps** | 54.47% | 56.57% | **+1.48 [0.72, 2.26]** | +1.05 [-0.81, 2.92] |

- **Chosen: five taps**, the same on all three seeds. A rule may lose at most 1 point early; on seed 33 this excluded the means of 3 and 5.
- Averaging beats the direct late prediction. No rule is resolved against holding 510 ms, and the plan does not accept a win over late direct alone as accumulation.
- The price is early: five taps lose 0.88 points [-1.76, -0.00].
- The gain is resolved for sub-02, +1.96 [0.88, 3.05], and not for sub-01, +1.00 [-0.12, 2.10].
- Late confusions with the previous image fall by 1.84 points [-3.31, -0.42].

### Changed inputs

One uninterrupted 900 ms piece of EEG is changed and then cut into the five windows, so all taps see the same possible recording (`interventions.json`; seed 33, 12,425 updates, 472 images). This replaces a first version in which every earlier window got EEG from a different place. The recordings are changed after the fact; these are not results of a real stream.

| Change against the unchanged input, points | Direct, late | Direct, 810 ms | Five taps, late | Five taps, 810 ms |
|---|---|---|---|---|
| Newest 300 ms from another time | -4.27 [-6.32, -2.13] | -4.76 [-7.12, -2.35] | -3.66 [-5.62, -1.64] | -4.51 [-6.69, -2.30] |
| Newest 100 ms from another time | -1.53 [-3.10, 0.10] | | -0.45 [-1.36, 0.49] | |
| Newest 100 ms frozen | -1.45 [-2.91, 0.03] | | -0.57 [-1.42, 0.27] | |
| History only from samples of the current window | | | -1.37 [-2.55, -0.16] | |

- **Fresh EEG carries information:** both rules lose when the newest 300 ms are replaced. For the newest 100 ms alone this is not resolved late.
- **The gain of averaging depends on EEG outside the current window.** Without it the taps keep +0.24 [-0.82, 1.32] over direct.

| Five taps against, points | Late | 810 ms |
|---|---|---|
| Direct | +1.61 [0.81, 2.36] | +2.02 [1.00, 3.01] |
| Direct, held from 510 ms | | +0.78 [-1.07, 2.65] |
| Direct, held from 710 ms | | +1.25 [0.29, 2.19] |
| **The five taps themselves, held from 100 ms before** | **+0.17 [-0.56, 0.90]** | **-0.03 [-1.00, 0.93]** |

- **Late on NOD the chosen rule is not resolved above its own previous output**, and neither is any other rule that passed the early guard. Two rules that failed the guard are: the mean of 5 with +1.08 [0.42, 1.74] and EMA 0.75 with +0.58 [0.04, 1.13]. An earlier version of this report said that no rule is.
- Replacing the newest 300 ms shows that the rules depend on this EEG. It does not show that the newest EEG adds something to a held prediction; that is the comparison in the table above, and the one that E has to win.
- The gain over the held 710 ms prediction comes from sub-02, +2.16 [0.88, 3.48]; sub-01 has +0.35 [-1.00, 1.76].
- Early the newest update matters: +1.93 [1.14, 2.72] over the output before.
- On THINGS only 85 images have four earlier updates; these interventions decide nothing there.

### THINGS

6,000 updates of 587 images, update nearest to 510 ms. Direct: 72.36%.

| Rule | Minus direct |
|---|---|
| Five taps | -0.11 [-0.27, 0.06] |
| EMA 0.25 | -0.34 [-0.71, 0.02] |
| Mean of 2 | -2.73 [-3.53, -1.97] |
| Mean of 3 | -5.58 [-6.82, -4.44] |
| Last | -10.92 [-12.32, -9.54] |

**Chosen: direct.** Holding a prediction raises confusions with the previous image by 14.4 points [12.2, 16.6].

### What E has to beat

| Data | Comparator |
|---|---|
| NOD | five taps, the held 510 and 710 ms predictions, and its own output held from the update before |
| THINGS | direct |

## Phase E

The first training (seed 33, commit `2b2854c`) was stopped. Its results are exploratory because of two faults in the artificial disturbances, found in a review and measured on the real recordings.

| | THINGS, 144 recordings | NOD, 29 runs |
|---|---|---|
| Share of the samples that are fit | 51% | 95% |
| RMS of the whole recording against that of the fit samples, absolute difference per channel: median, 95%, largest | 17.8%, 25.7%, 40.3% | 0.6%, 2.9%, 14.6% |
| Windows marked as disturbed, second pass | 51% | 59% |
| Of these without any changed sample | 25% | 25% |

- **Scale:** noise and artifacts are scaled with the RMS of the whole recording. In used recordings this includes inner intervals and the responses to reserved images. No image, label or window of them is used, only one number per channel. Whole held recordings are never read.
- **Mark:** a disturbed span is marked as a whole, although a burst lasts 50 to 300 ms. A quarter of the marked windows are clean. They miss the term that protects clean input, and E2 gets a recovery target for unchanged input.
- The correction changes the training, so it has its own branch, `stage8_7-e-v2`, and its own directory. Its results are under "Corrected E" below. It is the parent of the definitive experiments; the present E1 and E2 stay as exploratory evidence. Over all windows, about 13% (THINGS) and 15% (NOD) carry the wrong mark.

What E1 starts from: its first share of history is about 10% (0.75 x 0.5 x 0.27); the five taps give 55% (global) and 59% (spatial) to the past. NOD has no label of a change at the first update with a target, because the 375 ms before it are unknown. The gate may therefore learn to detect fixation and not a new image. The report shows the gate at this update separately.

### E1, first values

Against direct, points, inner recordings, seed 33. No intervals yet; they come with the report of E.

| Epoch | NOD late | NOD early | Switching errors late | Switching errors early | THINGS nearest |
|---|---|---|---|---|---|
| 0, untrained | +0.30 | +0.03 | -0.29 | +0.15 | +0.04 |
| 1 | +0.32 | +0.04 | -0.33 | +0.18 | +0.01 |
| **2, kept** | **+0.39** | +0.06 | -0.55 | +0.01 | +0.06 |
| 3 | +0.36 | +0.05 | -0.62 | +0.08 | +0.06 |
| 4 | +0.33 | +0.09 | -0.47 | -0.02 | +0.06 |

- About three quarters of the gain is there before any training. Five taps have +1.61 late on the same seed.
- Training lowered the share of history instead of raising it: with `p_same` = 1 and `q` = 0.5 from 20% to 18% (global) and 12% (spatial). The low start alone does not explain the small gain.
- 42 of 32,943 chunks had no loss.

Fixed shares of the last output on the same seed (`history.json`), against direct, points:

| | NOD late | NOD early | Switching errors early |
|---|---|---|---|
| E1, kept | +0.39 | +0.06 | +0.01 |
| EMA 0.25 | +0.78 [0.50, 1.06] | -0.02 [-0.34, 0.29] | -0.06 [-0.91, 0.79] |
| EMA 0.5 | +1.40 [0.74, 2.09] | -0.60 [-1.36, 0.16] | +0.59 [-0.91, 2.13] |
| Five taps | +1.58 [0.81, 2.38] | -0.84 [-1.70, 0.03] | +0.80 [-0.82, 2.44] |

A constant share of 25% has twice the late gain of E1 at no measurable early cost. Whether the scores of E1 do anything is therefore open. The report of E compares E1 on the same updates with its untrained start, with these constants, and with its own mean share given to every update.


The selection of epochs guards late switching errors on NOD, not early ones. The report lists the early ones for every epoch and does not change the choice.

### Corrected E, short schedule

Seed 33, commit `8fcf1cd`, `docs/assets/stage8_7/recurrent_s33_corrected.json`. E1: 4 epochs; E2 and its control without history: 6 epochs of about 2,000 steps each, with the same updates (12,246 per arm). NOD had 39 to 46% of the steps. Points on inner recordings; intervals are bootstraps over images and do not contain the variation between seeds.

| Minus direct | NOD late | NOD early | NOD switching errors, late | THINGS nearest | THINGS 4x4 aligned |
|---|---|---|---|---|---|
| E1 (epoch 4) | +0.37 [0.21, 0.52] | +0.06 [-0.14, 0.25] | -0.49 [-1.05, 0.06] | +0.04 [-0.08, 0.16] | +0.02 [-0.02, 0.05] |
| E2, epoch 6 | **+4.30 [2.53, 6.04]** | +3.09 [1.31, 4.92] | -6.71 [-9.63, -3.78] | +0.25 [-0.18, 0.68] | -0.25 [-0.34, -0.17] |
| Without history, epoch 6 | **+4.63 [2.70, 6.46]** | +3.29 [1.47, 5.24] | -6.75 [-9.86, -3.74] | -0.07 [-0.55, 0.42] | -0.32 [-0.40, -0.24] |
| E2 minus without history | -0.33 [-1.42, 0.75] | -0.20 [-1.33, 0.92] | +0.04 [-1.88, 1.94] | +0.32 [-0.02, 0.66] | +0.07 [0.01, 0.12] |

- **Formally E2 is rejected.** The guard on THINGS 4x4 aligned (limit -0.20) failed at every epoch of both arms; the closest was E2 at epoch 6 with -0.25. The selected E2 is therefore the direct prediction. The epoch-6 arms are descriptive, and epoch 6 was also the best epoch of both arms on these same recordings, so their gain may be somewhat too high.
- **The correctors work on the current window.** Both arms beat the five taps late on NOD (+2.71 [0.77, 4.68] and +3.04 [0.98, 5.03]).
- **No measurable use of history on NOD.** Closing any single edge of the trained E2 changes NOD late by at most 0.17 points and closing all by -0.27 [-0.66, 0.12]. The edge D to D changes nothing at all. An effect of about one point in either direction is not excluded.
- **Every correction is capped.** All updates of both arms and both data sets reach all three caps. Before the cap the median is about 15 times the limit for the global token, 104 to 114 times for the spatial ones and 2 to 3 times for the UBM tokens. The networks choose a direction only; the size of the correction is the cap. How much of the input from the past survives this is open, so the comparison of history holds for these capped correctors only.
- **E1 is nearly a constant share.** +0.07 [-0.00, 0.13] over its untrained start and +0.09 [0.02, 0.17] over its own mean share for all updates; EMA 0.25 is better by 0.41 [0.25, 0.56]. The head does recognise a change of image (AUROC 0.90 on NOD, 0.66 on THINGS), but this hardly helps the output.
- **Participants.** sub-01 +2.36 [-0.08, 4.71] and sub-02 +6.24 [3.76, 8.70] for E2; +3.13 and +6.12 without history. NOD has only these two here.
- **Disturbed EEG** (epoch 6, NOD late, against direct from the same EEG): E2 +4.24 [1.56, 6.83] on changed windows, +4.28 [2.69, 5.89] under a drift of the gain that no training had. The control has +4.99 and +4.74.
- **THINGS against NOD gradients.** Cosines in D between -0.07 and -0.11, in U about 0 in E2. Two halves of the same data set agree by at most 0.06 in D, so the measurement cannot establish a conflict.
- **Old regime.** The first E2 fell from +3.16 to -1.18 late on NOD within six long epochs; the corrected one rose to the end. Schedule, disturbances and cap changed together, so no single cause can be named. Its own report is held back.

## Phase F

F-D and F-U are written, each with a deterministic control of identical initialization and exposure. F-D learns 128 fixed windows completely on both data sets (57% to 100% and 77% to 100% pairwise). 

**F-D, pilot** (`diffusion_F-D_s33_pilot.json`, commit `3bf2729`): 405 updates per arm until the early stop, against 12,246 in E2. An epoch of windows without overlap was only 69 to 99 updates. Neither arm learned anything useful: at the matched epoch 1 F-D has +0.02 [-0.21, 0.25] late on NOD against direct and +0.02 [-0.02, 0.05] against its control. Later epochs fell to -1.00 and -1.46. The error of the bridge is the same at every noise level (0.39), so it had not learned to denoise. This says nothing about diffusion yet. An epoch now has 12 rounds with rotating offsets, about 1,000 updates.

**F-D, full run** (`diffusion_F-D_s33.json`, commit `8c5d009`, seed 33): epochs of about 1,000 updates, early stop after 5 (5,240 updates per arm). Neither arm beat the direct prediction, so both select epoch 0. Points at the matched epoch 2, which is the best NOD late epoch of F-D on these same recordings:

| | NOD late | NOD early | THINGS nearest | THINGS 4x4 aligned |
|---|---|---|---|---|
| F-D minus direct | -0.36 [-2.08, 1.29] | -1.06 [-2.77, 0.57] | +0.01 [-0.25, 0.28] | -0.30 [-0.35, -0.25] |
| Control minus direct | -0.05 [-1.61, 1.53] | -0.18 [-1.81, 1.48] | -0.12 [-0.37, 0.13] | -0.30 [-0.35, -0.25] |
| F-D minus control | -0.31 [-1.83, 1.17] | -0.88 [-2.37, 0.56] | +0.13 [-0.05, 0.33] | -0.01 [-0.03, 0.02] |

- **Overfitting on NOD:** the training loss of the task falls from 2.54 to 1.45 (control 2.48 to 1.45), while NOD late on unseen recordings falls to -2.28 and -1.99.
- **No denoising learned:** the error of the bridge stays at 0.39 at every noise level, also where most of the target is already in the input. In the diagnostics the gradient of the bridge was about 470 times (NOD) and 150 times (THINGS) smaller than that of the task, so the bridge had no influence. This run is no evidence against diffusion.
- **Steps and start:** no reliable gain across the denoising steps. A Gaussian start is not better than a zero start (NOD late -0.36 and -0.15 against direct).
- **EEG:** on NOD the condition of another window gives -2.46 against direct, so the correction reads its condition. On THINGS exchanging it changes nothing measurable.
- **Caps:** the spatial cap is reached by all rows, the global one by 83% on NOD and by none on THINGS.

**Probes after F-D** (`probe_levels_and_denoiser_s33.json`, `scripts/stage8_7_probe.py`; chosen after seeing the results above, seed 33, inner recordings).

Which level carries the gain of E2? Epoch 6, single windows without history, points against direct:

| | NOD late | NOD early | THINGS nearest | THINGS 4x4 aligned |
|---|---|---|---|---|
| E2, U only | **+4.64 [3.12, 6.16]** | +3.43 [1.87, 5.06] | +0.12 [-0.17, 0.42] | 0.00 [-0.08, 0.07] |
| E2, D only | -0.49 [-1.65, 0.62] | -0.70 [-1.83, 0.46] | -0.13 [-0.51, 0.25] | -0.30 [-0.35, -0.26] |
| Without history, U only | **+5.29 [3.66, 6.90]** | +3.83 [2.22, 5.52] | +0.17 [-0.12, 0.47] | -0.01 [-0.08, 0.06] |
| Without history, D only | -0.55 [-1.73, 0.63] | -0.61 [-1.77, 0.55] | -0.32 [-0.74, 0.12] | -0.33 [-0.37, -0.29] |

The whole gain comes from U. D adds nothing measurable and causes the loss on THINGS 4x4 that rejected E2. D was trained behind U here, so "D only" is not a trained arm.

Can the denoiser learn? Trained with the bridge alone (1,037 updates), its error on unseen recordings falls with the noise as it should: at rate 5e-4 from 0.384 (pure noise) to 0.183 (s = 0.8) on NOD and from 0.388 to 0.182 on THINGS. F-D had 0.39 everywhere. From pure noise it does no better than answering zero on NOD (0.384 against 0.383) and little better on THINGS (0.388 against 0.397), and its output lowers identification (NOD late -1.43 [-2.35, -0.49]). It learned the shape of the targets and hardly anything about this image from the EEG.

**F-U, full run** (`diffusion_F-U_s33.json`, schedule `f_v2`, seed 33): 6 blocks, 6,247 updates per arm, both arms take every update at the same rates; every pass is disjoint, all NOD fit windows are read (108 passes, 3,434 images) and 36% of the THINGS ones with no window repeated. The first report was killed for memory (exit 137) after both trainings; the trainings were kept and only the check and the report were re-run (`a2f0205`), which wrote this file. The primary comparison was fixed before training: diffusion minus control, NOD late, after block 6.

| Block 6, pairwise against direct, and diffusion against control | NOD late | NOD early | THINGS nearest | THINGS aligned |
|---|---|---|---|---|
| F-U minus direct | +3.35 [2.56, 4.18] | +2.03 [1.24, 2.85] | -0.04 [-0.19, 0.10] | -0.11 [-0.26, 0.04] |
| Control minus direct | +3.87 [2.88, 4.86] | +2.38 [1.47, 3.30] | +0.03 [-0.05, 0.11] | -0.03 [-0.13, 0.06] |
| **F-U minus control** | **-0.53 [-1.10, 0.04]** | -0.35 [-0.92, 0.23] | -0.07 [-0.17, 0.02] | -0.08 [-0.17, 0.02] |

Both arms select block 6 by the guards and pass all of them; on THINGS 4x4 aligned the difference is -0.01 [-0.03, 0.01], on NOD switch late the diffusion is +0.69 [-0.34, 1.77] against its control (fewer switch errors are negative against direct: -4.28 and -4.97). Per participant, NOD late against direct: diffusion +1.49 (sub-01) and +5.20 (sub-02), control +2.16 and +5.59. Against the unmatched reference "U of E2 without history, epoch 6" (+3.65 late), diffusion is -0.31 [-1.59, 0.98] and the control +0.22 [-1.19, 1.59]: the gain is the training of U, not the diffusion. **Diffusion does not beat its deterministic control; beating direct alone was expected from training U.**

- **Gradient cap.** It limited the task gradient on every step of both arms. Median scale: diffusion 0.008–0.011 on NOD and 0.022–0.026 on THINGS, control 0.005–0.007 and 0.014–0.015. The task gradient is about 200 times (NOD) and 80 times (THINGS) the restoration gradient, and their cosine is about 0 in both arms, so the cap mostly rescaled the task instead of negotiating a conflict. Only 1.08% (NOD) and 0.69% (THINGS) of diffusion rows reach the U cap (control: 0.02% and 0%).
- **Steps, start and noise.** After step 1 the diffusion is 1.27 pp below its final output on NOD late; starting at zero instead of noise changes -0.06 [-0.15, 0.03]. The eight draws differ by 0.03 pp (standard deviation over draws, NOD late), and two draws differ by 20% of the correction. The bridge error falls with the noise level as it should (NOD 0.134 at pure noise to 0.079 at 0.6–0.8).
- **Condition.** The condition of another window costs the diffusion 3.48 pp on NOD late and nothing measurable on THINGS; the control loses 3.92 and 0.02. Both corrections read their EEG condition on NOD.
- **Recovery of disturbed EEG** (inner EEG, against direct before the disturbance, changed windows, late/nearest): on disturbances of the training, NOD +2.07 (diffusion) and +2.33 (control) while direct itself loses only -0.12; THINGS -4.70 and -4.47 against direct's -5.37. Of the token error, 84% (NOD) and 87% (THINGS) is left by both arms. Under a drift of the gain that no training had, both leave about 100% of the token error; the pairwise loss against the undisturbed direct is -0.80 (THINGS) for both. On 128 fixed windows both arms identify everything after training and leave 97–98% (diffusion) and 93–94% (control) of the added token error. U after this training is a better readout of disturbed EEG on NOD, not a denoiser of it.

**The caps do not limit identification.** The exact target behind the caps identifies the image in more than 99.9% of the THINGS comparisons and gains 45 points on NOD. The exact target is itself 7 (global) and 44 (spatial) times above the caps on THINGS, so a correction that always reaches them is expected; those of E2 are about 2 to 3 times larger still. What is missing is the direction of the correction. This score uses the answer and is a ceiling, not a result.

## What each data set is for

| | THINGS | NOD |
|---|---|---|
| Presentations | short, rapid changes | 800 ms |
| Used for | representation, robustness to timing, reaction to a new image | accumulation, persistence, descending feedback, recovery |
| Not used for | claims about long recurrence | |

Long recurrence is therefore selected and judged on NOD, and NOD carries the main recurrence experiment. Its held runs are whole: every one gives a span of more than 16 updates.

## Open

- F to H: diffusion, image feedback, joint adaptation, latency, lock and evaluation. The outer runs of NOD stay closed until the lock.
- The stream sampler of C was weaker late than single windows. E trains on streams and may inherit this handicap.
- All three seeds of T and N and the NOD target file are on the volume and match their recorded digests (`SHA256SUMS`, 16 files). An earlier version of this report said that they were not. Only on the disk of the stopped pod `871gmownj004fg`: seeds 34 and 35 of the two other arms of C, and possibly further seeds of B with their logs. It must not be terminated before they are copied.
- The full test suite has to run again after the last code change of the stage.
