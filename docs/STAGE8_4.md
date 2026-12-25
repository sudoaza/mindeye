# Stage 8.4: a readout that tolerates unknown window timing

Can the global readout learn to work when nobody tells it when the image appeared? Only copies of the attentive pool and of the layer 12 global projection were trained. UBM, LoRA, subject affine and the spatial path stayed frozen. Both diffusion levels, layer 6, image feedback and the raw branch were off. THINGS sub-01 and sub-02. Intervals are 95% paired bootstrap over images, 5,000 draws. Sub-03 and all sealed or reserved images were not opened.

## Summary

- **It works.** At timings never used in training, identification rises from 62.1% to **69.4%** on held-out recordings: +7.3 points [5.5, 9.2].
- **The varied timing is the reason.** The same training at 510 ms only gains 0.5 points [-0.3, 1.4] there.
- **Aligned accuracy is kept:** 75.9% against 74.4%, +1.6 points [-0.2, 3.4].
- **It holds in a live replay** with an update every 100 ms: 70.0% against 63.0%.
- **The tolerance covers the trained range only,** about 470-550 ms. At 585 ms nothing is gained.
- **Images profit less.** Generating the image still costs about 10 points, and the loss happens after the composed latent.

**Recommendation: promote version C** as the global readout, in place of the frozen one.

![Score by timing, live replay, and along the image path](assets/stage8_4/readout.png)

## Setup

| Version | Training windows end at |
|---|---|
| A | not trained |
| B | 510 ms |
| C | 460, 485, 510, 535, 560 ms with 15, 15, 40, 15, 15% |

- B and C start from the same weights and see the same presentations in the same order, 128 different images per batch, 12 epochs.
- Loss: cosine plus 0.25 times identification within the batch, temperature 0.07.
- 18,230 training presentations of 8,734 images. A further 970 images, which the original readout had never seen, were used only to select the epoch and the learning rate. No training or selection window shares samples with a tested window.
- Learning rates: the planned ones (1e-5 pool, 3e-5 projection) and 3 and 10 times that. Three seeds each, 18 runs, 160 seconds together. The selection images chose 10 times for both versions.
- The decoder gets no onset, timing or position. The gallery always holds the same 1,136 images.

## Held-out recordings

303 presentations of 261 images. Scores are averaged over three seeds.

| Window end | A | B | C, planned rate | C, 10x rate | C 10x minus A |
|---|---|---|---|---|---|
| 435 ms, outside | 49.4% | 49.7% | 50.8% | 54.0% | +4.6 [2.0, 7.2] |
| **470 ms** | 57.5% | 58.9% | 62.8% | 67.4% | +9.8 [6.6, 13.1] |
| **495 ms** | 68.2% | 69.5% | 70.5% | 71.7% | +3.5 [1.4, 5.7] |
| 500 ms | 71.7% | 73.5% | 73.3% | 73.4% | +1.7 [-0.3, 3.6] |
| 510 ms, trained | 74.4% | 76.7% | 75.9% | 75.9% | +1.6 [-0.2, 3.4] |
| **525 ms** | 68.8% | 68.4% | 71.7% | 72.6% | +3.8 [1.6, 5.9] |
| **550 ms** | 53.8% | 53.6% | 60.6% | 66.0% | +12.2 [9.0, 15.5] |
| 585 ms, outside | 54.2% | 54.1% | 55.1% | 53.9% | -0.2 [-2.6, 2.1] |
| **Mean of the four bold ones** | **62.1%** | **62.6%** | **66.4%** | **69.4%** | **+7.3 [5.5, 9.2]** |

Other measures at the untrained timings:

| Measure | A | B | C, 10x rate | C minus A |
|---|---|---|---|---|
| Top 10 (chance 0.9%) | 3.4% | 3.3% | 5.5% | +2.1 [0.7, 3.5] |
| Top 1 (chance 0.09%) | 0.4% | 0.5% | 0.8% | +0.4 [-0.2, 1.0] |
| Against the 20 nearest images in DINO | 58.8% | 58.6% | 62.5% | +3.7 [1.9, 5.5] |
| Against the same concept | 56.2% | 56.5% | 60.8% | +4.7 [0.3, 9.1] |

All recordings together (1,131 images) give the same picture: 63.1%, 63.9% and 70.7%. For A, some of those recordings were used to fit the original readout.

## Promotion criteria

| Criterion | Planned rate | 10x rate |
|---|---|---|
| At least +2 points over A, interval above zero | +4.3 [3.0, 5.6] | +7.3 [5.5, 9.2] |
| At least +2 points over B, interval above zero | +3.8 [2.5, 5.2] | +6.8 [5.1, 8.5] |
| Positive in both subjects | +4.2, +4.3 | +6.6, +7.6 |
| At 510 ms at most 1 point below A, lower bound | +0.5 | -0.2 |
| Better in the 100 ms replay | +4.3 [3.1, 5.4] | +7.0 [5.3, 8.7] |
| No loss in top 10 at 510 ms | +1.1 [-1.0, 3.2] | +2.6 [-0.3, 5.5] |
| No loss in generated images at 510 ms | not tested | +0.1 [-1.8, 2.1] |

- **All criteria are met.** The planned rate alone would also pass every criterion tested for it.
- All four held-out recordings improve, by 3.8 to 10.5 points. Recording 7 of sub-01 is the weakest, +3.8 [-0.1, 7.6]. Leaving any one out keeps the gain between 6.5 and 8.5 points.
- At 510 ms, B is slightly better than C, by 0.8 points [-0.4, 2.0] on held-out recordings and 0.6 [0.2, 0.9] on all. That is the price of the tolerance.

## Live replay

Held-out recordings in order, one update every 100 ms, five independent starting points. The onset is used only afterwards, to decide which update belongs to which image. This is decoding of known events, not detection of an event.

| Updates scored | A | B | C, 10x rate | C minus A |
|---|---|---|---|---|
| Nearest to 510 ms, at most 50 ms away | 63.0% | 63.8% | 70.0% | +7.0 [5.3, 8.7] |
| All, up to 100 ms away | 56.9% | 57.5% | 62.0% | +5.0 [3.5, 6.6] |

The frozen readout depends strongly on where the grid starts: 56.3% to 69.7%. Version C stays between 66.8% and 72.3%.

## Along the image path

Seed 33, 10x rate, held-out recordings, windows at 510 ms.

| Stage | A | B | C |
|---|---|---|---|
| Prediction | 74.5% | 76.6% | 76.1% |
| Composed latent | 74.5% | 76.6% | 76.1% |
| Decoded without the DiT | 52.2% | 52.5% | 51.4% |
| Decoded after the DiT | 61.3% | 61.8% | 61.5% |
| Decoded after the DiT, own center | 64.8% | 65.5% | 65.5% |

- **Composing the latent loses nothing.** The global token survives it exactly.
- **The DiT helps.** Without it, the decoder almost loses the image: 51-52%. With it, 9-10 points come back.
- **3-4 points of the earlier render loss were a scoring effect.** The fixed amplitudes also move the average of the generated images. Measured from their own average, taken from training images, they score 65% instead of 61%.
- **At untrained timings the images improve too:** C minus A is +2.6 points [1.3, 3.9], or +3.5 [1.8, 5.3] with the own center. That is a third to a half of the gain in the prediction (+7.6). Top 10 does not improve.

## Quality of the prediction

At 510 ms, held-out recordings, seed 33:

| Measure | A | B | C |
|---|---|---|---|
| Cosine with the target | 0.062 | 0.072 | 0.069 |
| Variance explained, after the best scaling | 0.41% | 0.54% | 0.49% |
| Same at 550 ms | 0.01% | 0.02% | 0.19% |
| Length relative to the target | 0.30 | 0.35 | 0.40 |
| Effective rank (targets: 227) | 169 | 156 | 144 |

The variance explained by a single trial is below 1%, and identification is still far above chance. This is not an upper limit of the information in the EEG. The effective rank falls with training, so the predictions become somewhat less varied. Watch this in longer training.

The two losses agree: the cosine between their gradients is about 0.9 in both groups.

## Differences from the plan

- The planned learning rates were kept, and 3 and 10 times higher ones were added. Only training images decided between them. The best epoch was 6 or 7 for C at 10x; at lower rates it was the last epoch, so those runs were not finished.
- The three seeds were run together and not after a first result with seed 33.
- Selection images are never trained on, but their windows can overlap in time with training windows of neighbouring images. The held-out recordings are entirely separate.
- An epoch shows every image once and takes its presentations in turn.
- **The development images were scored twice.** A one-epoch technical check scored them before the full run. Nothing was changed because of its scores; only the handling of images outside the gallery was fixed.

## Limits

- Two subjects. The held-out recordings hold 303 presentations.
- The development images have been used in all of Stage 8. A final claim needs a fresh confirmation set.
- Only the global token was trained. The spatial tokens still have the old timing sensitivity, which may be part of why the images improve less.
- Tolerance outside 460-560 ms was not trained and is mostly absent.
- NOD was not tested.

## Next steps

1. **Use C as the readout** and keep A available as the reference.
2. **Give the spatial path the same training,** then repeat the image path. It is now the part that still depends on timing.
3. **Try a wider range** only together with a decision on which image a window belongs to: images follow every 200 ms.
4. **Then LoRA at a small rate,** if the readout has reached its limit.

Reports: `docs/assets/stage8_4/`. Code: `scripts/run_stage8_4.py`, `src/mindseye/stage8_readout.py`. Weights of all 18 runs are on the volume in `things-eeg2/stage8_4/readouts.pt`.
