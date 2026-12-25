# Stage 8.3: the two diffusion levels as independent denoisers

Can each level restore clean representations on its own, without the rest of the pipeline? THINGS sub-01 and sub-02, windows ending 510 ms after the onset. The encoder, LoRA, attentive pool, readout heads, DiT and RAE stayed frozen, and the DiT was never loaded. Scores are on `dev_select` images, which no training step saw. Intervals are 95% bootstrap over images. Sub-03 and all sealed or reserved images were not opened.

**Corrected on Dec 25 after review.** The scores are unchanged. Three things were wrong in the interpretation or the setup:

- "Predictions contain about 2% of the target" described an amplitude, not information. See "Why it fails on real predictions".
- The DINO versions were trained with global and spatial errors weighted 50/50, but their best step was selected with 1/16 and 15/16. The selection therefore mostly followed the spatial tokens. The code is fixed; the versions were not trained again, so a better step for the global token may have been missed.
- The errors used for selecting the step and for the synthetic test came from the same held-out pool. The synthetic scores are therefore slightly optimistic. The scores on real predictions are not affected.

## Summary

- **Neither level is ready to be promoted.** Both leave clean inputs alone. Neither improves identification from real EEG on unseen recordings.
- **UBM level:** it removes noise from the tokens, but the frozen readout gains almost nothing from that.
- **DINO level:** it improves synthetic EEG-like errors by 4-5 points and makes real EEG predictions 5-8 points worse. The best version after training on real predictions still loses 0.7 points [0.5, 0.9].
- **Layer 6 does not help.** Using the layer 6 prediction of another presentation gives the same result, and leaving it out is better.
- **Synthetic corruption is not a good stand-in for real EEG errors.** Success on it did not predict success on real predictions.

## The three checks

| Check | UBM, clean target | UBM, with image loss | DINO, images only | DINO, with real predictions |
|---|---|---|---|---|
| 1. Recovers artificial corruption | partly: tokens yes, identification no | identification yes, tokens no | partly: EEG-like errors yes, masked regions no | slightly |
| 2. Leaves good inputs unchanged | yes | **no** | yes | yes |
| 3. Improves realistic EEG | **no**, 0.0 | +1.0 on all, **+0.1 [-2.2, 2.3] on held-out recordings** | **no**, -8.4 | **no**, -0.7 |

## UBM level

20,458 training windows, 4,000 steps per version, one denoising step at test. 59% of the windows have another presentation of the same image and participant. Each test corruption is applied alone at its largest strength.

| Corruption | Input | Token error, input | Token error, clean target | Change, clean target | Change, with repetitions and image loss |
|---|---|---|---|---|---|
| None | 73.8% | 0.000 | 0.001 | 0.0 [0.0, 0.0] | +1.0 [0.4, 1.7] |
| Gaussian 30% | 67.4% | 0.647 | 0.509 | +0.2 [-0.3, 0.7] | +3.0 [2.1, 3.9] |
| Colored 20% | 66.1% | 0.526 | 0.438 | +0.7 [0.2, 1.1] | +3.7 [2.8, 4.5] |
| Electrode dropout 20% | 67.7% | 1.097 | 0.543 | 0.0 [-0.7, 0.7] | +4.2 [3.3, 5.1] |
| Masking 100 ms | 66.1% | 0.537 | 0.492 | +0.3 [0.0, 0.5] | +2.1 [1.3, 2.9] |
| Gain ±20% | 72.2% | 0.140 | 0.138 | +0.1 [0.0, 0.1] | +1.5 [0.8, 2.3] |
| Drift 20% | 72.6% | 0.147 | 0.145 | 0.0 [-0.1, 0.0] | +1.2 [0.5, 1.9] |
| Shift 10 ms | 71.3% | 0.421 | 0.417 | 0.0 [0.0, 0.0] | +1.6 [0.9, 2.3] |

- **The Stage 8.1 weights hurt:** -0.8 points [-1.1, -0.5] on uncorrupted EEG and -0.5 to -1.1 on corrupted EEG. Training removes that loss.
- **Repetitions as a second target** raise the similarity to other presentations from 0.130 to 0.140. Identification does not change.
- **The image loss turns the level into an adapter.** It improves identification under every corruption, but its tokens move away from the clean ones (error 0.315 on uncorrupted EEG). Top-10 does not improve.
- Shifts and gain are hardly corrected. A 10 ms shift is a small change that the level cannot tell from normal variation.

## DINO level

Trained on image features alone with the planned corruption shares, then for up to 1,000 steps with half of each batch taken from real EEG predictions. Those predictions belong to training images the readout had not seen. One denoising step at test.

**Synthetic corruption, pairwise identification**

| Input | Before | Images only | With real predictions | Linear baseline |
|---|---|---|---|---|
| Clean | 100% | 100% | 100% | 100% |
| EEG-like errors, medium | 79.2% | 84.1% | 80.9% | 86.2% |
| EEG-like errors, strong | 71.1% | 75.4% | 72.5% | 77.2% |

**Real EEG predictions**

| Version | All recordings | Change | Held-out recordings | Change |
|---|---|---|---|---|
| Input, no denoiser | 73.8% | | 74.2% | |
| Stage 8.1 weights | 73.5% | -0.3 [-0.6, 0.0] | 72.9% | -1.4 [-2.2, -0.6] |
| Images only, from Stage 8.1 | 68.8% | -5.1 [-5.7, -4.5] | 70.4% | -3.8 [-5.4, -2.2] |
| Images only, from scratch | 65.5% | -8.4 [-9.2, -7.6] | 67.2% | -7.1 [-9.1, -5.1] |
| Same, without layer 6 | 70.6% | -3.3 [-3.7, -2.8] | 71.5% | -2.7 [-4.0, -1.5] |
| Same, layer 6 of another presentation | 66.5% | -7.4 [-8.1, -6.6] | 67.9% | -6.3 [-8.3, -4.5] |
| With real predictions | 73.2% | -0.7 [-0.9, -0.5] | 73.6% | -0.6 [-1.0, -0.2] |
| Same, without layer 6 | 73.4% | -0.4 [-0.6, -0.3] | 73.9% | -0.4 [-0.7, 0.0] |
| Linear, fitted on real predictions | 70.1% | -3.8 [-4.7, -2.9] | 70.1% | -4.1 [-6.6, -1.6] |

- **The version with real predictions hardly does anything.** Its best held-out step was step 50 of 1,000, and the error only rose afterwards. It loses little because it changes little.
- **Four steps are worse than one** in every version, by 0.7 to 4.6 points.
- **The training input gives the answer away.** At low noise it already contains the target: the error there is 0.67-0.74. On its own trajectory the model stays at 1.02-1.03. At the first step, where inference really starts, both are 1.01.
- Masked image regions are not restored: with all regions removed, the spatial similarity reaches only 0.05.
- With real predictions the squared error falls slightly while identification falls too. Lower error here means moving towards the average image.

### Why it fails on real predictions

Separate measures of the global prediction at 510 ms on held-out recordings, from [Stage 8.4](STAGE8_4.md):

| Measure | Value |
|---|---|
| Amplitude of the target in the prediction | 0.020 |
| Cosine with the target | 0.062 |
| Variance explained, after the best scaling | 0.4% |
| Length relative to the target | 0.30 |
| Effective rank, against that of the targets | 169 of 227 |
| Pairwise, top 10 | 74.4%, 6.3% |

The amplitude alone says little: scaling the prediction changes it, but not the identification. A single trial explains little variance and still identifies images far above chance. The synthetic errors match the size and the covariance of the real ones, but they are independent of the image. Real errors probably are not: predictions are wrong in ways that depend on the image and the EEG. This is the most likely explanation, not a tested one. Few real predictions are available, about 2,900 for training.

### A first run was discarded

It reused the same 2,878 errors in training and testing and trained for 12,000 steps. It scored 95% on synthetic errors and 57% on real predictions. The present run draws new error combinations for each sample, tests on errors kept from training and selects the step on held-out images. The conclusion is the same, with smaller losses. The old report is kept as `dino_fixed_errors.json`.

## Gradients

From the committed Stage 8.1c history, median weighted norms:

| Parameters | Layer 6 retrieval | Layer 6 cosine | Own objective |
|---|---|---|---|
| UBM diffusion | 0.76 | 0.54 | 0.034 (UBM velocity) |
| Attentive pool | 1.25 | 0.83 | 0.52 (DINO retrieval) |

The visual objectives were about 20 times stronger than the UBM diffuser's own objective, so it was never trained mainly as a denoiser. Trained alone, the UBM level had a median norm of 0.42-0.48 and no logged step was clipped at 1.0. The clipping in Stage 8.1 therefore comes from the combined objectives. Whether their directions conflict has not been measured.

## Numerical safety

Non-finite targets, predictions, recurrent states, calibration values, gradients, scores and checkpoints now stop the run. Losses with zero weight are not computed. Tests inject NaN at these points (`tests/test_numerical_safety.py`).

## What this means

1. **Do not start joint adaptation.** Its condition, that both denoisers work independently, is not met.
2. **Improve the prediction before denoising it.** The next step with the best evidence is a readout trained on varied window timing ([Stage 8.2B](STAGE8_2B.md)).
3. **For another DINO attempt,** use many more real out-of-fold predictions, no layer 6 term and one step. It must beat the input on held-out recordings.
4. **Keep the UBM level with the image loss as a candidate only.** Its gain has to be confirmed on more unseen recordings.

## Limits

- The image loss of the UBM level was computed in another scaling than the evaluation. This is fixed in the code; the version was not trained again.
- Two subjects, one seed. The held-out recordings contain only 261 images here, so a gain below about 2 points would not be visible for the UBM level with image loss.
- UBM tests use the largest corruption strengths, one at a time.
- The DINO training run stopped from lack of memory before scoring. Its saved weights were scored later, and its training history in the report comes from the log.
- `dev_select` was used for all comparisons. A promoted version needs a fresh confirmation set.
- Not done: temporal curriculum, gradient directions and group-specific clipping, joint adaptation, separate image-level evaluation of RAE and DiT.

Reports: `docs/assets/stage8_3/`. Code: `scripts/run_stage8_3.py`, `src/mindseye/stage8_denoise.py`. Weights are on the volume in `things-eeg2/stage8_3/`.
