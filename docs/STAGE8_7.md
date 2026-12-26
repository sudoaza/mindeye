# Stage 8.7: can a live EEG stream improve its own reconstruction?

Status: phase A is done, B is training, C to H are open. R0 stays the default. The plan is `docs/STAGE8_7_PLAN.md`, the history of the work is `docs/assets/stage8_7/ledger.jsonl`. All values below come from inner images; nothing outer or sealed was read.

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
| Training windows of B in inner history | 11,666 of 57,663 fit rows shared samples with inner stream intervals, 21% of the inner time. The windows on which B is selected were not affected | The windows are cut out of the inner intervals, and the inventory proves that nothing is shared. Inner updates with a label over five phases: 35,985 to 33,580; with three updates before: 23,863 to 16,777; spans of at least 4 updates: 4,403 to 3,116, of at least 16: 9 to 6 |
| Negatives of B1a | The last batch of a pass was filled from the expanded pool | B1a is trained again with negatives from the old images only. The first result is kept in `direct_first.json` |
| Dropout of frozen modules in C | LoRA dropout was active before LoRA was trained | Only modules with trained parameters leave evaluation mode |
| Spatial center of NOD | Scores used the THINGS center in the smoothing step | NOD center; the 4x4 cosine without smoothing is reported separately |
| Fixation in C | The previous image was scored up to 375 ms after the next onset | Scores stop at the next onset. What is left afterwards is reported as carryover |
| Training budget in C | A pass has 29 steps with single windows and several hundred with the stream | A third arm uses single windows and the number of steps of the stream |
| Checkpoints in C | Only the parent was checked | Digest of parent, configuration, split, updates, targets, code, sampler and seed |
| Pixels in the preflight | Largest difference 0.31 at a latent difference of 9.5e-7 | Measured on all inner images in `pixels.json`: pixel error, features and identification |

One limit stays: E86 was trained in Stage 8.6 on 6,848 rows of sub-04 to 09 that share samples with inner windows. Every model that continues E86 inherits this. Selection in B uses sub-01 and 02, which are not affected; inner results of the other six have to be read with it.
