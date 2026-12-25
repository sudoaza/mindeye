# Stage 8.2B: is the signal real, and where does its timing come from?

THINGS sub-01 and sub-02, `dev_select` images: 4,059 presentations of 1,136 images. Existing Stage 7 checkpoint; only small linear decoders were fitted. Intervals are 95% bootstrap over images. Sub-03 and all sealed or reserved images were not opened.

## Summary

- **The signal is real.** 72.7% at 510 ms. Exchanging labels between images of the same recording and the same sequence position gives 54.7%, at most 56.2% in 2,000 permutations.
- **It holds on unseen recordings:** 72.6% [69.6, 75.4] on 276 images.
- **It is weak and partly coarse.** The exact image is first in 0.9% of cases (chance 0.09%) and among the first ten in 5.9% (chance 0.9%). Against the most similar images the score falls to 65.1%.
- **The information exists at every timing tested.** A linear decoder fitted at 400, 450, 500, 550 or 600 ms reaches about 60% at its own timing. The Stage 7 readout is tied to one timing because it was trained at one timing.
- **The dip below 50% is a real negative response to the image 200 ms away.** It is not caused by the causal filter or by correlated neighbours. Its origin is not settled.

![Neighbouring images, similarity after a shift, linear decoders and harder distractors](assets/stage8_2b/validity.png)

## Retrieval at 510 ms

Gallery of 1,136 images, layer 12 global feature.

| | All recordings | Held-out recordings | Chance |
|---|---|---|---|
| Pairwise | 72.7% [71.7, 73.6] | 72.6% [69.6, 75.4] | 50% |
| Top 1 | 0.90% [0.60, 1.22] | 1.09% [0.00, 2.54] | 0.09% |
| Top 10 | 5.9% [5.0, 6.8] | 6.0% [3.4, 8.9] | 0.88% |
| Median rank | 227 | 242 | 568 |
| Cosine | 0.060 | 0.059 | 0 |

- Layer 6 is similar: 73.5% and 74.0%.
- The peak chosen on one subject and scored on the other is 510 ms both times: 73.7% (sub-01) and 71.2% (sub-02).
- On the 2,112 presentations that are valid at all offsets the peak is 74.9% [73.6, 76.1] at 510 ms, 64.8% at 530 ms, 51.4% at 600 ms. The timing curve is not an effect of changing cohorts.

## Negative controls

| Control | Pairwise |
|---|---|
| Labels exchanged, any presentation | 50.0% (max 51.8%) |
| Labels exchanged within a recording | 50.4% (max 52.1%) |
| Labels exchanged within a recording and sequence position | 54.7% (max 56.2%) |
| Recording and position only, no EEG | 53.7% [52.5, 54.9] |
| Previous or next image as the prediction | 49.8%, 49.9% |
| Window ending at or before the onset | 49.5-50.8% |
| Zero EEG | 49.9% [49.0, 50.9] |
| Time reversed | 51.9% [50.6, 53.1] |
| Electrodes permuted | 51.9% [50.7, 53.3] |
| Phases randomized | 53.2% [52.0, 54.4] |

**The honest floor is about 55%, not 50%.** Sequence position carries some information about the image, probably because images keep their position when a sequence is repeated. About 18 of the 23 points above chance remain after that correction.

## Harder distractors

The reference is a simulated decoder that is equally weak but only makes random errors. It shows how hard each set is by itself.

| Wrong answers | Decoder | Reference | Difference |
|---|---|---|---|
| All images | 72.7% | 72.7% | 0 by design |
| Same luminance | 71.3% | 72.9% | -1.6 [-3.0, -0.1] |
| Same color | 70.4% | 73.7% | -3.2 [-4.7, -1.8] |
| Same edge energy | 68.1% | 74.0% | -6.0 [-7.4, -4.6] |
| Same low-level attributes | 67.5% | 74.7% | -7.2 [-8.6, -5.8] |
| Same category | 68.7% | 75.0% | -6.3 [-8.0, -4.5] |
| Same concept | 64.9% | 70.6% | -5.8 [-8.9, -2.7] |
| Nearest in DINO layer 12 | 65.1% | 74.7% | -9.6 [-10.9, -8.4] |

The decoder relies more on edges, layout and category than an unbiased one would. Something specific to the image remains: with the low-level attributes and the category removed from the target, the score is still 66.1% [65.0, 67.1].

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
| Original UBM | 60.0-60.5% | 53.9-54.9% | 51.6-52.9% | 55.2-58.5% |
| UBM tuned in Stage 7 | 65.8-67.8% | 55.6-57.9% | 51.3-52.7% | 57.1-65.1% |
| EEG without UBM | 53.9-55.6% | 51.4-52.3% | 50.0-50.8% | 50.9-53.7% |

- Original UBM features work equally well at all five timings, although that encoder was never tuned on this data.
- One decoder for all five timings loses 2-5 points with the original UBM and 3-9 with the tuned one.
- UBM helps: 60% against 54-56% from the EEG itself. The Stage 7 tuning adds 6-8 points more.

## The dip below 50%

At 700 ms the shown image scores 45.9%, while the next image, now at its own 500 ms, scores 72.9%.

All neighbours were fitted together, so a negative weight cannot come from similar neighbours. At 700 ms the weight is -0.011 [-0.014, -0.009] for the shown image and +0.060 for the next one. At 510 ms both neighbours are negative: -0.010 for the previous and -0.008 for the next. The zero-phase filter shows the same dip.

So the readout subtracts what belongs to the adjacent images. It may have learned this to separate overlapping responses, or it may reflect the brain's adaptation to the previous image. This audit cannot tell these apart. The earlier explanation, "it starts to read the next image", was incomplete.

## What this means

1. **A learned alignment network is not the first thing to try.** The information is there at every timing, and a linear decoder fitted at several timings already covers all of them. Train the readout on windows with varied timing first.
2. **Report 55% as the floor** and always give top-10 and similar-image scores beside pairwise.
3. **Expect coarse content.** Layout, edges and category are what this signal mostly supports.

## Limits

- Two subjects, one checkpoint.
- The Stage 7 encoder was tuned on aligned windows. Windows of images shown within two positions of a `dev_select` image were not used for that, but those neighbouring images were seen in other presentations.
- A prediction of length zero ties with everything and scores 50% by design. Non-finite values are refused.
- The simulated reference assumes random errors in all feature directions.
- NOD was not part of this audit.

Reports: `docs/assets/stage8_2b/`. Code: `scripts/run_stage8_2b.py`, `src/mindseye/stage8_validity.py`. All predictions are on the volume in `things-eeg2/stage8_2b/predictions.safetensors`; `--phases score figure` repeats the statistics without a GPU.
