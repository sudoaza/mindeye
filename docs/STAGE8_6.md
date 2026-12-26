# Stage 8.6: joint EEG representation learning and image reconstruction

Does training the EEG readout, the adapter of the encoder and the spatial path together give better images? THINGS sub-01 and sub-02 for every decision, sub-04 to sub-09 only as additional training participants. DiT and RAE stayed frozen. Intervals are 95% paired bootstrap over images, 5,000 draws. Sub-03, sub-10, NOD and all sealed or reserved images were not opened.

## Summary

- **R0 stays the model for images.** The new model improves the main image measure, but it fails two safety margins of the frozen gate.
- **More participants are what helped.** Training with eight instead of two participants raises identification by 1.2 points [0.7, 1.7] on validation images, with the same images and the same number of updates. It helps each of the six added participants by 2.9 to 4.8 points.
- **On held-out recordings the new model is better at untrained timings:** 71.3% against 69.8% from the features, +1.5 [0.7, 2.4], and 54.4% against 53.1% from the finished images, +1.3 [0.6, 2.1]. At 510 ms there is no difference.
- **The pictures are still not recognizable.** They show color, texture and coarse contrast.
- **What did not help:** another renderer setting, dense training timings, semantic and appearance targets, training the subject affine, and a final phase with fading auxiliary targets. More queries helped the spatial cosine slightly.
- **More data still helps.** There is no sign of a plateau at 8,235 images.

**Next:** use the eight-participant model as the starting point, and add images and participants before anything else.

![Data scaling, probes, joint training and held-out images](assets/stage8_6/stage8_6.png)

## Decision

| Gate, frozen before the held-out scores | Result | Needed | |
|---|---|---|---|
| Images: ConvNeXt off-center | +1.32 [0.57, 2.12] | ≥ 1, lower bound > 0 | passed |
| Images: both participants | +1.10 and +1.53 | > 0 | passed |
| Images: ConvNeXt at 510 ms | +0.16 [**-1.07**, 1.38] | lower bound > -1 | **failed** |
| Images: DINO top 10 | +0.51 [0.08, 1.01] | lower bound > -1 | passed |
| Images: luminance layout | +0.96 [**-1.30**, 3.17] | lower bound > -1 | **failed** |
| Images: diversity | 1.02 of R0 | > 0.9 | passed |
| Features: identification off-center | +1.51 [0.67, 2.38] | ≥ 2 | too small |
| Features: 4×4 cosine off-center | +0.0126 [0.0085, 0.0168] | ≥ 0.005 | passed |
| Features: guards at 510 ms | +0.25 [-0.52, 1.01] and -0.0018 | > -1 and ≥ -0.002 | passed |

All values are differences to R0, in points unless they are cosines.

- **The neural gate passes, the image gate fails.** By the frozen rule the new model is a research checkpoint, and R0 stays in use for images.
- Both failed margins have a positive mean. They fail because 261 images leave wide intervals, not because a loss was measured. The thresholds were not changed.
- With its amplitudes matched to those of R0, the new model gains 1.21 points [0.48, 2.00] and fails only the layout margin.
- **The passed spatial part is not new.** S1 of Stage 8.5, a retrained ridge, reaches a cosine of 0.043, against 0.040 for the new model and 0.027 for R0. The identification gain is new: S1 has the global prediction of R0.
- Against S1 with the same renderer the images gain 0.75 points [0.06, 1.49].

## What was compared

| Name | Meaning |
|---|---|
| R0 | readout C of Stage 8.4, spatial path S0, four-step DiT at strength 0.20 |
| S1 | R0 with the retrained spatial ridge of Stage 8.5 |
| New model | eight queries, LoRA and spatial ridge trained together, eight participants, seed 33 |

"Off-center" is the mean of windows that end 470, 495, 525 and 550 ms after image onset. These four were never used for weight updates. J is the selection score: the identification gain over R0 in units of 2 points, plus the 4×4 cosine gain in units of 0.005.

## Held-out recordings

303 presentations of 261 images, identification among 1,136 images.

| Off-center / 510 ms | R0 | S1 | New model |
|---|---|---|---|
| Identification from features | 69.8 / 76.1% | 69.8 / 76.1% | **71.3** / 76.4% |
| Median rank | 292 / 199 | 292 / 199 | 258 / 185 |
| Top 10 | 5.4 / 9.2% | 5.4 / 9.2% | 5.7 / 10.0% |
| Among the 20 most similar images | 62.7 / 67.4% | 62.7 / 67.4% | 63.6 / 67.9% |
| Among images of the same concept | 60.4 / 68.0% | 60.4 / 68.0% | 61.3 / 68.0% |
| 4×4 cosine | 0.027 / 0.061 | 0.043 / 0.061 | 0.040 / 0.059 |
| Image, ConvNeXt | 53.1 / 56.0% | 53.6 / 55.6% | **54.4** / 56.1% |
| Image, DINO | 57.3 / 61.9% | 58.1 / 61.9% | 58.9 / 61.8% |
| Image, edge layout | 0.163 / 0.293 | 0.201 / 0.273 | 0.199 / 0.267 |
| Image, SSIM | 0.223 / 0.225 | 0.209 / 0.225 | 0.213 / 0.221 |

- The gain holds in both participants and when any one of the four recordings is left out: +1.1 to +1.6 points for images, +1.3 to +1.7 for features.
- **Controls are at chance.** With the EEG of another image, shuffled EEG or no EEG, the new model identifies 47.6 to 51.0%.
- The gain among images of the same concept is not significant. There is no evidence of better exemplar detail.
- SSIM falls by 0.010 [0.007, 0.013] off-center.
- **Further from the trained range:** at 435 ms identification rises from 54.9% to 58.3%, +3.4 [1.6, 5.3]. At 585 ms the change is +1.4 [-0.2, 3.0].
- These recordings were already used in Stages 8.4 and 8.5. They are held out from training and selection, but they are not a fresh test.

![Twelve held-out images](assets/stage8_6/review_grid.jpg)

Human recognition is **pending**. The [blind sheet](assets/stage8_6/blind_sheet.jpg) has 128 trials with two photographs each: one was shown, the other is a similar one. The key is not in the repository.

## Renderer

140 combinations of global gain, spatial gain and DiT strength, with the frozen predictions of R0 on 225 calibration images.

- **R0 is kept.** Only 7 settings passed the guards on the first 64 images. On the other 161 images, with three seeds, the best one gained 0.2 points [-0.9, 1.3] off-center and lost 2.2 points [0.9, 3.5] at 510 ms.
- So the planned 2×2 comparison has one renderer only.

**How much of a picture comes from the EEG?** ConvNeXt similarity to the picture of a presentation, 69 images:

| Compared with | Similarity |
|---|---|
| same EEG, other noise | 0.657 |
| same image shown again | 0.411 |
| no EEG | 0.365 |
| shuffled EEG | 0.333 |
| EEG of another image | 0.325 |

The EEG decides more than the noise does. But two presentations of one image give pictures that are only a little more alike than those of different images.

![Noise audit](assets/stage8_6/noise.jpg)

## Data

Both heads trained from their original start, 780 updates, three seeds, validation images, off-center:

| Training set | Images | Presentations | Identification | 4×4 cosine |
|---|---|---|---|---|
| untrained | | | 61.9% | 0.028 |
| 25% | 2,058 | 2,058 | 64.5% | 0.033 |
| 50% | 4,116 | 4,116 | 65.2% | 0.034 |
| 100% | 8,235 | 8,235 | 67.2% | 0.037 |
| 100%, all repetitions | 8,235 | 15,635 | 68.3% | 0.038 |

- **The last doubling of images brought more than the one before:** +2.1 points [1.5, 2.6] after +0.7 [0.2, 1.2]. With equal passes instead of equal updates the picture is the same.
- All repetitions instead of one add 1.1 points [0.7, 1.5].
- One participant or two, with equal rows: pooling gains 0.5 [-0.2, 1.1] and 0.7 [0.1, 1.3] points.
- **Repetitions at test time help much more.** At 510 ms the mean prediction of two presentations scores 80.9% against 76.4% for one, +4.5 points [3.0, 6.0], 375 images. With four it is +8.5 [3.6, 13.6], but on 32 images only.
- **Training window ends every 5 ms** instead of five fixed ones: -0.45 points off-center. Not adopted.

## Where the information is

Ridge probes on the encoder, validation images, off-center:

| Input | Identification | 4×4 cosine |
|---|---|---|
| raw EEG | 57.6% | 0.007 |
| layer 3 / 6 / 9 / 12 | 56.6 / 59.6 / 61.2 / 61.6% | 0.006 / 0.011 / 0.012 / 0.013 |
| released encoder without LoRA | 58.5% | 0.009 |
| all tokens, with LoRA | 61.6% | 0.013 |
| all tokens, LoRA without subject affine | 61.6% | 0.013 |
| pooled state of C | 66.9% | 0.033 |
| global prediction of C | 67.2% | 0.035 |

- LoRA adds 3.1 points [2.3, 3.8]. The subject affine adds nothing.
- The tokens hold no linear layout information beyond the global prediction. A probe on what the global prediction leaves over explains -0.5% of its variance.
- The probes use 768 principal components of all tokens. The learned attention finds more than they do, so they are a lower limit.

## Joint training

Validation images, off-center. Every step used the choice of the step before.

| Step | Arms and J | Choice |
|---|---|---|
| Queries | 1: 1.43, 4: 1.60, **8: 1.68** | 8 |
| Auxiliary targets | **none: 1.68**, layer 6: 1.68, semantics: 1.67, appearance: 1.67, all: 1.69 | none |
| Encoder | frozen: 1.74, **LoRA: 2.00**, LoRA and affine: 2.00 | LoRA |
| Last block | **continued: 2.09**, consolidated: 2.04 | continued |
| Participants, without the last block | two: 2.00, **eight: 2.45** | eight |

Three seeds of the complete recipe:

| | J, seeds 33 / 34 / 35 | Identification | 4×4 cosine |
|---|---|---|---|
| R0 | 0 | 68.7% | 0.028 |
| one query, encoder frozen | 1.43 / 1.38 / 1.47 | 68.7% | 0.035 |
| two participants | 2.09 / 1.92 / 2.04 | 69.0% | 0.037 |
| **eight participants** | **2.70 / 2.56 / 2.60** | **70.2%** | 0.037 |

- **With two participants, nearly all of J is the spatial cosine,** which the S1 ridge reaches as well. Identification gains 0.3 points [-0.1, 0.8].
- **The eight queries read the same thing.** The effective number of different queries is 1.002, and leaving one out changes nothing. The small gain of eight queries does not come from different views of the EEG.
- **The auxiliary heads learn, but the prediction does not profit.** AUROC reaches 0.88 for human body, 0.76 for plants and 0.74 for food, and R² reaches 0.37 for edge density. Their gradients were only 3 to 13% of the main ones, so this tests weak auxiliary targets only.
- Added participants, eight against two in training, identification: sub-04 +3.3, sub-05 +4.2, sub-06 +2.9, sub-07 +4.0, sub-08 +4.8, sub-09 +4.5. Every interval is above zero.

## Replay

Updates every 100 ms on the clock of the recording. The known onset is used for scoring only; nothing here detects an image.

| Identification | R0 | New model | Difference |
|---|---|---|---|
| Nearest update within 50 ms of 510 ms, all 20 phases | 70.4% | 72.0% | +1.5 [0.7, 2.3] |
| Same, original five phases | 70.4% | 72.0% | +1.6 [0.8, 2.4] |
| Every update within 100 ms, all 20 phases | 61.9% | 63.3% | +1.4 [0.5, 2.2] |
| Same, original five phases | 62.9% | 64.3% | +1.4 [0.6, 2.2] |

- 842 presentations of known images lie in the held-out recordings. On average 312 per phase have a usable update; the others have no clean window nearby.
- **Speed on an RTX 4090, one window at a time, EEG to pixels:** median 86 ms, 95th percentile 89 ms, of which 26 ms for the EEG model. No update of 200 was dropped at one every 100 ms. That leaves about 11 ms of slack. Peak GPU memory was 13.6 GB. R0 needs the same time.

## Errors found on the way

- **LoRA dropout was on during scoring.** Making LoRA trainable also switches its dropout on. All arms with LoRA were trained and scored again. No choice changed, and no held-out row had been read.
- **Validation used two different batch layouts,** which moved J by up to 0.05 on a small sample through rounding. All arms now use the same one.
- **A block that had stopped early trained again after a restart.** Fixed, with a test.
- **The network volume is full** (260 GB). My own output, about 16 GB, filled it and stopped two runs. Nothing was deleted and the volume was not enlarged. Later work ran on the disk of the pod.

## Limits

- I wrote this report from a digest of the plan and said that the original was lost. It was not: it is `INMORTAL-Stage-8.6.md`. **Checked against it on 26 December, two points were not met:**
  - Checkpoints held the best weights but the optimizer state of the last epoch, so a following block continued with moments and rates that did not belong to its weights. All arms are affected alike. Repaired in Stage 8.7.
  - Sample overlap between training and validation windows was removed for sub-01 and sub-02 only. 6,848 training rows of sub-04 to sub-09 shared samples with windows of validation images. No validation image was a target, and the scores of sub-01 and sub-02 and the held-out recordings are not affected. The validation gains of the six added participants may be too high.
- Labels come from the THINGS metadata and from measurements on the pixels. There was no human check and no local annotation model, so the annotation part is exploratory. Four of 15 concept labels had too few validation images.
- The held-out scores of the auxiliary heads were not computed, because the chosen model has none.
- The optional gain that depends on confidence was not tried. Drift of the queries was not logged.
- Eight participants were compared with equal updates. Every epoch shows each image once, so equal updates and equal epochs are the same here. J was still rising in the last epochs, so longer training may help.
- Participants sub-04 to sub-09 were scored on validation images, not on held-out recordings.

## Cost and files

About $3.90 in total, including storage: one RTX 4090 for 3.3 hours and a second one for one hour of tests and probes, both at $0.89 per hour in EUR-IS-1. The seed phase (three seeds of the two-participant, eight-participant and one-query recipes) took 24 minutes. Both pods are terminated.

- Tests: the complete suite passed on the final code revision `30ad140`, 542 tests.
- Code: `scripts/run_stage8_6.py`, `scripts/stage8_6_held.py`, `src/mindseye/stage8_6_{data,model,training,scoring}.py`, `tests/test_stage8_6.py`.
- Results: [`docs/assets/stage8_6/`](assets/stage8_6/). The decision was frozen in [`decision_manifest.json`](assets/stage8_6/decision_manifest.json) at 05:06 UTC, before the first held-out score.
- **Not on the volume:** the checkpoints of the final models (three seeds, and two participants), the per-row render results and the blind key are only in `outputs/stage8_6/` on the local machine, 1.4 GB, not in git. The checkpoints of the other arms were on the disk of the pod and are gone. They can be trained again from the code.
- Checkpoint of the new model: `eight_s33_b3_continued_b4.pt`, SHA-256 `66d5ccf5…1dcd8`.

## Next steps

1. **More images and participants for the global readout.** This is the only change that raised identification, and neither curve has levelled off.
2. **Train the eight-participant recipe longer,** since it had not converged.
3. **A larger held-out set before the next image gate.** With 261 images the margins of 1 point are about as wide as the noise.
4. **Averaging over repeated views** where the application allows it. It gives more than any training change tried here.
5. The NOD transfer (I) and representation diffusion (J) of the plan were not started.
