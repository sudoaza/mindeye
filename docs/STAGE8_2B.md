# Stage 8.2B: is the signal real, and where does its timing come from?

THINGS sub-01 and sub-02, `dev_select` images: 4,059 presentations of 1,136 images. Existing Stage 7 checkpoint; only small linear decoders were fitted. Intervals are 95% bootstrap over images. Sub-03 and all sealed or reserved images were not opened.

**Corrected on Dec 25 after review:** 240 of the 4,059 presentations have no valid window at 510 ms. They were scored as empty predictions, which count as 50%. They are now left out: 72.7% became 74.0%, and 72.6% on held-out recordings became 74.4%. The controls, harder distractors and shared linear decoders were recalculated as well. The earlier statement that the honest floor is 55% was wrong and is withdrawn.

## Summary

- **The signal is real.** 74.0% at 510 ms. Exchanging labels between images of the same recording and the same sequence position never gave more than 56.9% in 2,000 permutations.
- **It holds on unseen recordings:** 74.4% [71.5, 77.3] on 261 images.
- **It is weak and partly coarse.** The exact image is first in 1.0% of cases (chance 0.09%) and among the first ten in 6.2% (chance 0.9%). Against the most similar images the score falls to 66.1%.
- **The information exists at every timing tested.** A linear decoder fitted at 400, 450, 500, 550 or 600 ms reaches about 60% at its own timing. The Stage 7 readout is tied to one timing because it was trained at one timing.
- **The dip below 50% is a real negative response to the image 200 ms away.** It is not caused by the causal filter or by correlated neighbours. Its origin is not settled.

![Neighbouring images, similarity after a shift, linear decoders and harder distractors](assets/stage8_2b/validity.png)

## Retrieval at 510 ms

Gallery of 1,136 images, layer 12 global feature.

| | All recordings | Held-out recordings | Chance |
|---|---|---|---|
| Presentations, images | 3,819, 1,131 | 303, 261 | |
| Pairwise | 74.0% [73.0, 75.0] | 74.4% [71.5, 77.3] | 50% |
| Top 1 | 0.96% [0.64, 1.31] | 1.15% [0.00, 2.68] | 0.09% |
| Top 10 | 6.2% [5.2, 7.1] | 6.3% [3.8, 9.4] | 0.88% |
| Median rank | 204 | 207 | 568 |
| Cosine | 0.063 | 0.064 | 0 |

- Layer 6 is similar: 74.8% and 75.9%.
- The peak chosen on one subject and scored on the other is 510 ms both times: 75.5% (sub-01) and 73.6% (sub-02).
- On the 2,112 presentations that are valid at all offsets the peak is 74.9% [73.6, 76.1] at 510 ms, 64.8% at 530 ms, 51.4% at 600 ms. The timing curve is not an effect of changing cohorts.

## Negative controls

| Control | Pairwise |
|---|---|
| Labels exchanged, any presentation | 50.0% (max 51.7%) |
| Labels exchanged within a recording | 50.4% (max 51.9%) |
| Labels exchanged within a recording and sequence position | 55.1% (max 56.9%), with 20% of the labels unchanged |
| Recording and position only, no EEG | 52.9% [51.7, 54.2]; held-out recordings 50.4% [47.2, 53.9] |
| Previous or next image as the prediction | 49.8%, 49.9% |
| Window ending at or before the onset | 49.5-50.8% |
| Zero EEG | 49.7% [48.8, 50.7] |
| Time reversed | 51.7% [50.4, 52.9] |
| Electrodes permuted | 51.9% [50.6, 53.1] |
| Phases randomized | 53.0% [51.8, 54.2] |

**Recording and position do not explain the score.**

- The 55.1% is not information in the metadata. Groups with the same recording and position are small, so 20% of the labels stay correct after an exchange. The permutation test is still valid as a test of significance.
- Compared only with other images from the same recording and position, the decoder scores 73.4% [72.1, 74.6], and 73.4% [69.6, 77.4] on held-out recordings.
- The metadata model is now fitted without the held-out recordings. There it is at chance.

## Harder distractors

The reference is a simulated decoder that is equally weak but only makes random errors. It shows how hard each set is by itself.

| Wrong answers | Decoder | Reference | Difference |
|---|---|---|---|
| All images | 74.0% | 74.0% | 0 by design |
| Same luminance | 72.6% | 74.4% | -1.8 [-3.3, -0.4] |
| Same color | 71.6% | 74.9% | -3.3 [-4.7, -2.0] |
| Same edge energy | 69.2% | 75.7% | -6.6 [-8.1, -5.1] |
| Same low-level attributes | 68.4% | 75.9% | -7.4 [-8.9, -6.0] |
| Same category | 69.8% | 77.4% | -7.6 [-9.2, -6.0] |
| Same concept | 65.8% | 70.6% | -4.9 [-8.1, -1.6] |
| Nearest in DINO layer 12 | 66.1% | 76.6% | -10.5 [-11.7, -9.2] |

The decoder relies more on edges, layout and category than an unbiased one would. Something specific to the image remains: with the low-level attributes and the category removed from the target, the score is still 67.0% [66.0, 68.1].

## Where the timing sensitivity comes from

**Already in the EEG.** Centered similarity with the unshifted window:

| Level | 5 ms | 10 ms | 20 ms | 50 ms |
|---|---|---|---|---|
| EEG window | 0.93 | 0.82 | 0.61 | 0.21 |
| UBM layer 3 | 0.93 | 0.74 | 0.31 | 0.02 |
| UBM layer 12 | 0.94 | 0.79 | 0.50 | 0.30 |
| Attentive pool | 0.93 | 0.77 | 0.43 | 0.18 |
| Layer 6 prediction | 0.94 | 0.80 | 0.50 | 0.23 |
| Layer 12 prediction | 0.93 | 0.78 | 0.45 | 0.20 |

No level removes the shift. The encoder makes it somewhat worse, the readout adds little.

**Linear decoders on frozen features**, pairwise:

| Features | Own timing | 50 ms off | 100 ms off | One decoder for five timings |
|---|---|---|---|---|
| Original UBM | 60.5-60.8% | 53.9-55.0% | 51.7-53.1% | 53.9-59.1% |
| UBM tuned in Stage 7 | 66.1-67.9% | 55.7-57.9% | 51.3-52.8% | 55.2-66.2% |
| EEG without UBM | 54.2-55.9% | 51.2-52.3% | 49.8-51.1% | 50.5-54.2% |

- Original UBM features work equally well at all five timings, although that encoder was never tuned on this data.
- One decoder for all five timings loses 2-7 points with the original UBM and 2-11 with the tuned one.
- Images follow each other every 200 ms, so a window can be the 400 ms window of one image and the 600 ms window of the previous one. The shared decoder no longer uses such windows (27% of all).
- UBM helps: 60% against 54-56% from the EEG itself. The Stage 7 tuning adds 6-8 points more.

## The dip below 50%

At 700 ms the shown image scores 45.9%, while the next image, now at its own 500 ms, scores 72.9%.

All neighbours were fitted together, so a negative weight cannot come from similar neighbours. At 700 ms the weight is -0.011 [-0.014, -0.009] for the shown image and +0.060 for the next one. At 510 ms both neighbours are negative: -0.010 for the previous and -0.008 for the next. The zero-phase filter shows the same dip.

So the readout subtracts what belongs to the adjacent images. It may have learned this to separate overlapping responses, or it may reflect the brain's adaptation to the previous image. This audit cannot tell these apart. The earlier explanation, "it starts to read the next image", was incomplete.

## What this means

1. **A learned alignment network is not the first thing to try.** The information is there at every timing, and a linear decoder fitted at several timings covers all of them, with a loss. Train the readout on windows with varied timing first. Done in [Stage 8.4](STAGE8_4.md).
2. **Chance is 50%.** Always give top-10 and similar-image scores beside pairwise, and a metadata model fitted without the tested recordings.
3. **Expect coarse content.** Layout, edges and category are what this signal mostly supports.

## Limits

- Two subjects, one checkpoint.
- The Stage 7 encoder was tuned on aligned windows. Windows of images shown within two positions of a `dev_select` image were not used for that, but those neighbouring images were seen in other presentations.
- A presentation without a window has no prediction and is not scored. Non-finite values are refused.
- The simulated reference assumes random errors in all feature directions.
- NOD was not part of this audit.

Reports: `docs/assets/stage8_2b/`. `rescore_reviewer.json` holds the reviewer's independent calculation from the same predictions; it gives the same 74.04% and 74.38%. Code: `scripts/run_stage8_2b.py`, `src/mindseye/stage8_validity.py`. All predictions are on the volume in `things-eeg2/stage8_2b/predictions.safetensors`; `--phases score figure` repeats the statistics without a GPU.
