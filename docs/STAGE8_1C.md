# Stage 8.1c: DINO layer 6 as the primary EEG target

NOD sub-01, one seed, same initial weights, training windows, schedule and 473 validation images as [Stage 8.1b](STAGE8_1B.md). Updates every 250 ms. The primary measure, fixed before the run, is pairwise identification 375-625 ms after onset (chance 50%). Intervals are 95% paired bootstrap over images. Sub-03, NOD test runs and reserved or sealed THINGS images were not opened.

## Summary

- **The target scores are missed:** layer 6 reaches 54.4% (goal 57%), layer 12 53.5% (goal 55%).
- **The change still helps.** Layer 6 is now above shuffled EEG by 4.8 points [1.3, 8.3]; in 8.1b it was at chance. Generated images are above shuffled EEG for the first time, by 3.0 points [0.5, 5.5].
- **The improvement of layer 12 over 8.1b is not significant:** +1.2 points [-1.1, 3.7].
- **The direct layer 12 prediction is the best one: 55.3%.** The gate lowers it by 1.5 points [0.2, 2.8] and the DINO diffusion by another 0.35 [0.02, 0.69].
- **The corrected flow loss alone changes nothing** (-0.1 points [-2.0, 1.7] against 8.1b after the same eight epochs).
- **The DINO diffusion does almost no work.** Its output is practically its input. The predicted layer 6 therefore has almost no influence on layer 12.
- **The global predictions are small and mostly noise:** their spread is 14-19% of the images' spread, and even that explains no variance.

## Acceptance criteria

| Metric | Criterion | Result | Met |
|---|---|---|---|
| Layer 6 pairwise | at least 57% | 54.4% | no |
| Layer 6 minus shuffled EEG | interval above zero | +4.8 [1.3, 8.3] | yes |
| Layer 12 pairwise | at least 55% | 53.5% | no |
| Layer 12 minus 8.1b | positive | +1.2 [-1.1, 3.7] | positive, not significant |
| Global error of the diffusion, output minus gated input | below zero | +0.0012 [0.0010, 0.0015] | no (8.1b: +0.095) |
| Spatial pairwise minus 8.1b | loss of at most 1 point | layer 12 +2.5 [-0.5, 5.4], layer 6 +1.9 [0.0, 3.8] | yes |
| Generated images minus 8.1b | reported | +2.4 [-0.1, 4.8] | |
| Isolation | no violation | none | yes |

## What changed

1. Layer 6 has its own losses and learning rates (cosine 1.0, retrieval 0.5, spatial cosine 0.25, squared error 0.10).
2. The predicted layer 6 tokens condition the DINO diffusion, whose residual is scaled by a learned weight alpha (start 0.1). The true layer 6 is only a training target. The condition is detached, so layer 6 learns from its own targets alone.
3. The DINO flow loss no longer divides by the squared noise level. The UBM loss is unchanged.
4. Generated images are no longer fed back (decided during the run). The eight warmup epochs never used images, so they were kept; the two LoRA epochs were restarted from the warmup checkpoint without feedback.
5. Layer 6 targets are centered and scaled with NOD training images. Layer 12 is only centered, as in 8.1b, because the image decoder needs its original scale.

All scores were computed again in the original feature scale, because the scaling of point 5 also entered the first scoring. Layer 6 changed by 0.1 points at most and layer 12 not at all.

## Control: only the corrected flow loss

Layer 12 after the eight warmup epochs, 375-625 ms:

| Condition | 8.1b | Corrected loss only | Full 8.1c | Loss only minus 8.1b | 8.1c minus loss only |
|---|---|---|---|---|---|
| Stateless | 52.4% | 52.3% | 54.3% | -0.1 [-2.0, 1.7] | +2.0 [-0.3, 4.3] |
| Recurrent | 52.1% | 51.8% | 53.0% | -0.3 [-2.1, 1.6] | +1.2 [-1.1, 3.7] |

Any gain of 8.1c therefore comes from the other changes, mainly the layer 6 losses, but it is not significant. **It cannot be assigned to one of them.**

## Every stage scored on its own

INMORTAL mode, 375-625 ms:

| Stage | 8.1b | 8.1c |
|---|---|---|
| Layer 6 prediction | 50.4% | 54.4% |
| Direct layer 12 prediction | 50.9% | **55.3%** |
| Gated input of the DINO diffusion | 50.1% | 53.8% |
| Output of the DINO diffusion | 52.2% | 53.5% |
| Generated image | 50.4% | 52.8% |

In 8.1c the shared encoder carries the gain, and each later step loses some of it. The 55.3% was not the primary measure and was looked at afterwards, so it does not count as reaching the 55% goal.

## Identification, 375-625 ms

| Condition | Layer 6, 8.1b | Layer 6, 8.1c | Layer 12, 8.1b | Layer 12, 8.1c |
|---|---|---|---|---|
| Pretrained readout | 50.2% | 50.2% | 50.7% | 50.6% |
| Stateless | 50.7% | 55.0% | 52.5% | 54.3% |
| Recurrent | 51.3% | 54.2% | 52.6% | 53.4% |
| INMORTAL | 50.4% | 54.4% | 52.2% | 53.5% |
| INMORTAL, shuffled EEG | 50.2% | 49.6% | 51.4% | 50.8% |

- The existing layer 6 head held no hidden signal on NOD: 50.2% before any training, 50.4% after 8.1b.
- History still adds nothing: INMORTAL minus stateless is -0.9 points [-2.4, 0.6].
- Layer 12 minus shuffled EEG is +2.6 points [-0.7, 6.1].
- Generated images: 52.8% (8.1b 50.4%).
- Layer 6 rose at every measurement (INMORTAL is not measured during training; recurrent: 52.8% after 4 epochs, 53.6% after 8, 54.2% after 10), and the losses were still falling. Longer training was not tested.

## Collapse measurements

One average prediction per image. A spread of 1.0 and the rank in brackets would match the images.

| State | Effective rank (images) | Spread | Correlation, first 20 components | Explained variance, same |
|---|---|---|---|---|
| Layer 6 global | 194 (330) | 0.14 | 0.03 | -0.03 |
| Layer 6 spatial | 201 (449) | 0.04 | 0.02 | -0.01 |
| Layer 12 global, gated input | 199 (384) | 0.19 | 0.03 | -0.06 |
| Layer 12 global, output | 198 (384) | 0.19 | 0.03 | -0.06 |
| Layer 12 spatial, output | 97 (458) | 0.03 | 0.03 | 0.00 |

- The states are not collapsed onto one direction. They are small and mostly noise: shuffled EEG gives the same spread (0.21) and rank (178).
- In 8.1b the diffusion inflated the global spread from 0.11 to 0.32 and raised the squared error from 0.964 to 1.060. Now it stays at 0.996 and 0.997. Predicting the average image would give a lower error than either model's output.
- Alpha fell from 0.100 to 0.098.
- Spatial tokens carry something: foreign ones lower image identification by 2.3 points [0.3, 4.3], average ones by 1.7 [-0.2, 3.7].

## Weighted gradient norms, last batch

| Loss | UBM LoRA | Attentive pool | Layer 6 head | DINO diffusion | Layer 6 conditioning |
|---|---|---|---|---|---|
| Layer 6 retrieval | 1.3 | 1.2 | 1.3 | 0.13 | 0.009 |
| Layer 6 cosine | 1.1 | 0.68 | 0.64 | 0.056 | 0.004 |
| Layer 12 retrieval | 0.59 | 0.51 | 0 | 0.14 | 0.013 |
| Layer 12 cosine | 0.29 | 0.15 | 0 | 0.056 | 0.005 |
| Layer 12 flow | 0.16 | 0.092 | 0 | 0.022 | 0.004 |
| UBM flow | 0.22 | 0.002 | 0 | 0.001 | 0.0001 |

Layer 6 now dominates the shared encoder, as intended. The path from layer 6 into the diffusion receives about 100 times less gradient than the encoder: with alpha at 0.1 it barely learns.

## Speed without the image decoder

| Training on an RTX 4090 | Updates/s | Peak memory |
|---|---|---|
| LoRA trainable, image feedback (stopped after 100 batches) | 27.4 | not recorded |
| LoRA trainable, no image feedback | 51.3-52.1 | 12.4 GiB |
| LoRA frozen, no image feedback | 47-54 | 10.6 GiB |

- The gain is 1.9 times on this card. Trainable LoRA costs almost nothing.
- What remains is mostly the UBM encoder, which runs twice per window: clean for the target, corrupted for the input. Only the clean pass can be cached, because the corruption is drawn anew each time.

![Shown image, generated image, generated image with average spatial tokens](assets/stage8_1/nod/grid_c_final.jpg)

The generated images show no recognizable objects.

## Recommendation

Revised after the [regression audit](STAGE8_AUDIT.md), which found that window timing causes most of the loss between Stage 7 and Stage 8.

1. Do not start full THINGS training on these scores, and do not repeat this NOD run longer or with a larger alpha yet.
2. Measure the NOD scores against window timing first, as in the audit. The 375-625 ms range used here mixes windows that the THINGS readout can and cannot use.
3. Treat the direct layer 12 prediction as the baseline. The gate and the diffusion have to beat it.
4. The corrected architecture (separate layer 6 term, full diffusion residual, gradual gradient) is implemented and tested, but not trained.

Reports: `docs/assets/stage8_1/nod/` (`c_report.json`, `c_train.json`, `c_control_train.json`, `eval_c_reference.json`, `eval_c_control_epoch_7.json`, `eval_c_epoch_3.json`, `eval_c_epoch_7.json`, `eval_c_final.json`). Code: `scripts/run_stage8_1c.py`; the model was trained at `c985685` and scored again at `4d6e164`. The warmup checkpoint was continued with a one-off script, because the changed configuration has a new run digest.
