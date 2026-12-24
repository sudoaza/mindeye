# Stage 7 to Stage 8 regression audit

Where did the pretrained decoder lose its signal? Published: 76.4% (Stage 7.6b, nine subjects). Stage 8.1: 61.6%. Nothing was trained for this audit.

THINGS sub-01 and sub-02, `dev_select` images only: 4,059 presentations of 1,136 images, the same ones in every step. The main numbers come from 325 presentations of 276 images in recordings that Stage 8.1 never trained on. Measure: pairwise identification of the global layer 12 feature (chance 50%). Intervals are 95% paired bootstrap over images. Sub-03 and all sealed or reserved images were not opened.

## Summary

- **Window timing causes almost the whole loss: -13.7 points [-16.6, -10.9].** The 250 ms grid ends its windows 375-625 ms after the image. The readout only works close to the timing it was trained with.
- **The tolerance is about 20 ms.** With live signals the score is 74.0% at 510 ms, 63.9% at 530 ms and 51.4% at 600 ms.
- **The causal filter costs 2.6 points [0.3, 4.9], and most of that is its delay.** Ending the window at 510 instead of 500 ms wins back 2.4 points [1.8, 3.0].
- **Diffusion is not the cause.** Trained heads, UBM and DINO diffusion together recover 3.3 points. History adds nothing measurable.
- **Generating the image costs another 6.6 points** [3.7, 9.4].
- **Stage 8.1 training did not make the readout tolerant to timing.** Its timing curve is the original one, at most about 1 point higher.

![Scores of every step, and score against window timing](assets/stage8_audit/audit.png)

## Step by step, held-out recordings

| Step | Layer 12 | Change | Layer 6 | Change |
|---|---|---|---|---|
| A Original windows and readout | 75.1% | | 76.0% | |
| B Causal filter | 72.5% | -2.6 [-4.9, -0.3] | 73.0% | -3.0 [-5.2, -0.8] |
| C Streaming scaling | 71.6% | -0.9 [-1.8, 0.1] | 71.8% | -1.1 [-2.2, -0.1] |
| **D 250 ms grid, nearest onset to 500 ms** | **58.0%** | **-13.7 [-16.6, -10.9]** | **57.0%** | **-14.8 [-17.9, -11.8]** |
| Trained heads and LoRA, no diffusion | 58.2% | +0.2 [-0.2, 0.7] | 57.6% | +0.6 [0.0, 1.1] |
| E UBM diffusion | 60.4% | +2.3 [1.0, 3.6] | 60.1% | +2.5 [1.0, 4.0] |
| Gated input of the DINO diffusion | 60.6% | +0.2 [-0.1, 0.5] | | |
| G DINO diffusion | 61.3% | +0.7 [0.0, 1.4] | | |
| H Own history (against G) | 61.4% | +0.1 [-0.5, 0.6] | 60.3% | |
| H Own history and DINO to UBM (against G) | 61.5% | +0.2 [-0.6, 0.9] | 60.8% | |
| I Generated image (against G) | 54.7% | -6.6 [-9.4, -3.7] | | |
| I Generated image with history (against H with DINO to UBM) | 54.2% | -7.3 [-10.2, -4.1] | | |

- Step F of the plan (add the layer 6 prediction) is the layer 6 column: in this checkpoint layer 6 is an extra output and does not feed layer 12.
- Spatial tokens behave the same (72.2% to 56.5% from A to D), except that the DINO diffusion costs them 1.3 points [0.3, 2.3].
- In all recordings the picture is the same: 74.8, 72.2, 71.6, 58.6, then 63.6% after the DINO diffusion. Those include streams the model was trained on.

## Why this is timing and not a bug

1. **The grid code is correct.** Grid updates that happen to end within 10 ms of 500 ms score 74.7%.
2. **A separate calculation without the grid agrees.** Windows cut at fixed times after the onset give the curve above.
3. **The filters themselves are harmless.** The same filters without delay score 75.2%, like the original windows (+0.1 [-0.6, 0.9]).
4. **The published score is reproduced:** 75.6% and 75.2% for the two subjects, within 0.1 points of the published values.

THINGS shows a new image every 200 ms. A window that ends 100 ms late has moved by half an image, and the readout reads fixed positions in the window. Beyond 600 ms it falls below 50%, probably because it starts to read the next image.

## Where the 14.8 points went

| Part | Points |
|---|---|
| Two subjects instead of nine | -1.0 |
| Several presentations per image, held-out recordings only | -0.3 |
| Causal filter and streaming scaling | -3.5 |
| **Window timing** | **-13.7** |
| Trained heads, diffusion, history | +3.5 |
| Difference between this cohort and the published Stage 8.1 cohort | +0.1 |

The parts are rounded. The 71.2% quoted in earlier reports is a ridge regression on frozen UBM features. It is a different readout and not a step of this chain.

## Consequences

1. **Protect the baseline first:** decode from windows that end 510 ms after the onset. This needs no training and gives 74.0% with live signals. Every later layer has to beat that number.
2. **A faster grid does not solve it.** With updates every 100 ms, windows are still up to 50 ms off, where the readout has lost most of its signal. The buffer already holds the right window; what is missing is the onset time. It has to come from a trigger, a fixation or an estimate from the EEG.
3. **Test the diffusion again on aligned windows.** Its gain of 3 points was measured on badly timed windows and may only repair timing errors.
4. **Image generation needs its own check.** It loses more than half of what is above chance.
5. **Do not start full THINGS training on the present grid.** It would spend its capacity on timing.

## Limits

- Two subjects and one trained checkpoint, one seed.
- The held-out recordings hold only 325 presentations. The curve uses all recordings; for the trained readout those include training streams.
- 510 ms was read off the same images it is scored on. The curve is smooth and the filter delay explains the shift, but the exact value should be confirmed on other subjects.
- Images were generated one by one from the DINO state, without keeping part of the previous image.
- NOD was not part of this audit. There the original readout is at chance, so timing alone may not explain it.

Reports: `docs/assets/stage8_audit/audit.json`, `audit.png`. Code: `scripts/run_stage8_audit.py`.
