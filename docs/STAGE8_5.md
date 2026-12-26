# Stage 8.5: native 16×16 spatial prediction

Can a native spatial head recover detail from EEG that the 4×4 path misses, and does the frozen generator use it? Only spatial heads were trained. UBM, LoRA, subject affine, the global readout C of Stage 8.4, DiT and RAE stayed frozen. THINGS sub-01 and sub-02. Intervals are 95% paired bootstrap over images, 5,000 draws. Sub-03, NOD and all sealed or reserved images were not opened.

## Summary

- **No spatial path is promoted. Keep S0,** the existing 4×4 path. No gate passed.
- **The generator is not the limit.** With the true spatial field and the EEG-predicted global token, images are identified 85% (4×4), 96% (8×8) and 100% (16×16) of the time.
- **The predicted spatial field is.** It explains about 0.1% of the variance at best. In the generated images it is no better than an empty field: +0.1 points [-2.8, 3.0].
- **Varied timing helps the features, not the images.** The coarse head S1 raises the 4×4 cosine at off-center timings from 0.027 to 0.043. The images gain 0.5 points [-0.3, 1.3].
- **The native head S2 is slightly better than its 4×4-limited twin inside the cells,** but worse than the simpler S1 overall, and it does not make better images.

**The scoring was corrected after the first held-out results,** following a review. No head was retrained, the decision did not change, and all held-out numbers below except the replay are the corrected ones. See [Corrected scoring](#corrected-scoring).

**Next question: the EEG representation or the number of trials,** not a larger spatial head.

![Cosine by timing, by band, what the renderer can use, and identification along the image path](assets/stage8_5/spatial.png)

## The versions

| Name | Spatial head | Training |
|---|---|---|
| S0 | existing pool and ridge, 4×4 | none |
| S0C | same ridge on the pool of readout C | none |
| S1a | copy of S0 | 510 ms only |
| S1 | copy of S0 | varied timing, 460-560 ms |
| S2 | native query decoder on top of S0, 16×16 | varied timing |
| S2-4 | same decoder, correction limited to 4×4 | varied timing |
| S2-8 | same decoder, correction limited to 8×8 | varied timing, added control |
| S2 state only | S2 without the 63 EEG tokens, pooled state only | varied timing, added control |

- Training used 15,635 rows of 8,235 images, 12 epochs, 780 updates, 50-100 seconds per run. S1 has 11.2 million trained parameters, S2 has 2.8 million.
- Selection used 714 other training images. A further 225 images (369 rows) set the gains.
- "Off-center" is the mean of 470, 495, 525 and 550 ms. These four timings were excluded from weight updates, but they were used in validation.
- Weights, gains, thresholds and comparisons were frozen in [`decision_manifest.json`](assets/stage8_5/decision_manifest.json) before the held-out recordings were scored.

## What the generator can use

256 validation images, off-center, ConvNeXt pairwise identification among 970 images. Rows with true features are an upper limit and not a result from EEG.

| Global token | Spatial field | Image after DiT |
|---|---|---|
| C, from EEG | true 16×16 | 100% |
| C, from EEG | true 8×8 | 96.2% |
| C, from EEG | true 4×4 | 84.8% |
| C, from EEG | S0, half strength | 55.4% |
| C, from EEG | S0C | 54.1% |
| C, from EEG | S0 | 52.8% |
| C, from EEG | none | 52.7% |
| C, from EEG | S0 of another image | 52.4% |

- True 16×16 over true 4×4: +15.2 points [12.3, 18.4]. Over true 8×8: +3.7 [2.3, 5.5].
- **S0 against no spatial field:** +0.1 [-2.8, 3.0] off-center and +1.4 [-1.2, 4.1] at 510 ms. It does raise structural similarity (SSIM), by 0.044 and 0.025.
- S0 at half strength is 2.7 points better than at full strength [0.4, 4.9]. This is one of several diagnostics on validation images, so it is a lead and not a result.

## Held-out recordings: features

303 presentations of 261 images, the same as in Stage 8.4. Cosine with the true field:

| | 4×4 off-center | 16×16 off-center | inside cells, off-center | 4×4 at 510 ms | 16×16 at 510 ms |
|---|---|---|---|---|---|
| S0 | 0.0271 | 0.0172 | 0.0097 | 0.0611 | 0.0382 |
| S0C | 0.0405 | 0.0255 | 0.0131 | 0.0611 | 0.0384 |
| S1a | 0.0293 | 0.0179 | 0.0097 | 0.0646 | 0.0397 |
| **S1** | **0.0428** | **0.0258** | 0.0128 | 0.0612 | 0.0378 |
| S2-4 | 0.0374 | 0.0223 | 0.0118 | 0.0617 | 0.0384 |
| S2-8 | 0.0382 | 0.0232 | 0.0128 | 0.0619 | 0.0386 |
| S2 | 0.0384 | 0.0233 | 0.0128 | 0.0619 | 0.0386 |
| S2 state only | 0.0391 | 0.0236 | 0.0130 | 0.0616 | 0.0384 |

Differences in units of 0.0001, off-center:

| Comparison | Measure | Difference |
|---|---|---|
| S1 - S0 | 4×4 | +157 [108, 206] |
| S1 - S1a | 4×4 | +135 [92, 177] |
| S2 - S0 | 16×16 | +61 [33, 88] |
| S2 - S2-4 | inside cells | +9.9 [3.8, 15.9] |
| S2 - S1 | 16×16 | -25 [-44, -6] |
| **S2 - S2-8, trained at 8×8** | finest band | -1.8 [-3.0, -0.5] |
| S2 - S2 projected to 8×8, diagnostic | finest band | -2.1 [-3.2, -1.1] |
| S2 - S2 cut to 8×8, diagnostic | finest band | -1.5 [-2.8, -0.2] |
| S2 - S2 state only | 16×16 | -4 [-11, 3] |

- **Most of the timing benefit needs no training.** S0C, the old ridge on the new pool, reaches 0.0405 against 0.0428 for S1.
- **16×16 is not better than 8×8.** Against the separately trained S2-8, the finest band is slightly worse. Both diagnostics agree.
- **The coarse layout is partly right.** The true image fits better than its mirror image in 61% of cases for S0 off-center, 65% for S1 and 64% for S2 (chance 50%). S1 minus S0 is +3.6 points [-0.2, 7.6].
- **S2 does not use the 63 EEG tokens.** Giving it the tokens of another image costs 0.0004 [-0.0003, 0.0011], and the version trained without them is as good.
- **S2 adds nothing beyond the global content.** After removing the part of the field that the true global token predicts, S2 minus S0 is +5 [-6, 17].
- **Very little variance is explained.** The error after calibration is 99.9% of that of a constant prediction at 510 ms, and 99.9-100.0% off-center.
- Leaving out any one recording keeps the direction of these differences.

In the replay with an update every 100 ms, S1 minus S0 is +145 [99, 191] on 4×4. The global readout C gives 70.4% against 63.3% for A, as in Stage 8.4. Of 846 development events in these recordings, 534 have no valid update, mostly because of protected spans. This is decoding of known events, not detection.

## Held-out recordings: images

Three rendering seeds, training seed 33, same noise for all versions. Gallery of 1,136 images.

| Off-center | S0 | S1 | S2-4 | S2-8 | S2 |
|---|---|---|---|---|---|
| ConvNeXt pairwise | 53.2% | 53.7% | 53.2% | 53.3% | 53.4% |
| DINO pairwise | 57.4% | 58.1% | 57.2% | 57.5% | 57.5% |
| DINO top 10 (chance 0.9%) | 1.8% | 1.9% | 1.7% | 2.0% | 2.1% |
| Median DINO rank | 433 | 429 | 439 | 434 | 430 |
| SSIM | 0.223 | 0.209 | 0.214 | 0.215 | 0.216 |
| Pixel correlation | 0.047 | 0.055 | 0.049 | 0.048 | 0.049 |
| **ConvNeXt pairwise at 510 ms** | 55.9% | 55.5% | 55.9% | 55.9% | 55.7% |

ConvNeXt pairwise, difference in points:

| Comparison | Off-center | 510 ms |
|---|---|---|
| **S2 - S0, primary** | **+0.27 [-0.44, 0.96]** | -0.17 [-0.94, 0.58] |
| S1 - S0 | +0.52 [-0.27, 1.32] | -0.44 [-1.80, 0.89] |
| S2-4 - S0 | +0.08 [-0.57, 0.71] | +0.01 [-0.67, 0.72] |
| S2 - S1 | -0.26 [-0.98, 0.41] | +0.26 [-1.02, 1.59] |
| **S2 - S2-8** | **+0.09 [-0.17, 0.33]** | -0.12 [-0.44, 0.20] |

- S2 minus S0 is +0.4 points for sub-01 and +0.1 for sub-02 off-center.
- SSIM falls against S0 with every trained head off-center: S1 by 0.014, S2 by 0.008.
- Identity is still lost along the path. In DINO, off-center, S0 goes from 69.9% in the composed latent to 65.0% after the DiT and 57.4% in the image.
- **By eye the images do not show the objects,** and the versions differ mostly in texture.

![Twelve images in a fixed order, none of them in the blind sheet](assets/stage8_5/review_grid.jpg)

**Recognition by people is pending:** there was no independent scorer. The [blind sheet](assets/stage8_5/blind_sheet.jpg) holds 64 identities, none of which appear in the grid above. The key is on the volume only.

## Decisions

| Gate | Result | Why |
|---|---|---|
| Varied timing helps the coarse head | **not passed** | Off-center +0.0135 [0.0092, 0.0177] over S1a, but at 510 ms it loses 0.0034, and 0.002 was allowed. Against S0 there is no loss at 510 ms. |
| Native prediction recovers added detail | **not passed** | Better than S2-4 inside the cells, in both subjects, but worse than S1 on the 16×16 cosine. |
| 16×16 rather than 8×8 | **not passed** | Superiority **unconfirmed**. Against S2-8 the finest band is -0.00018 [-0.00030, -0.00005] and the images are unchanged. |
| Promote S2 | **not passed** | +0.27 points; +1 with an interval above zero was required. The two gates above also fail. |
| Promote S1 | **not passed** | +0.52 points, p after Holm 0.39. The lower bound at 510 ms, -1.8, also fails the -1 limit. |
| Promote S2-4 | **not passed** | +0.08 points, p after Holm 0.81. |

**Chosen path: S0,** with the global readout C, seed 33. S0C and S1 stay research candidates: they are cheaper than S2 and at least as good.

## Corrected scoring

The review of `415a5ef` arrived after training and the first held-out scoring were finished. The corrections are in `7a98d88`. They were made with the first results known, so they are not blind. They use the same weights, gains, rows and noise keys, listed in [`amendment.json`](assets/stage8_5/amendment.json).

| Problem | Correction | Effect |
|---|---|---|
| Cutting S2 to 8×8 smooths twice, which could make 16×16 look better than it is | The trained S2-8 is now the comparison. An exact projection is an added diagnostic | The false positive did not occur: all three versions are against 16×16 |
| The mirrored image was centered with a mean that is not symmetric | The centered target is mirrored, ties count half | The layout score of S0 rises from 56.7% to 61.2% off-center. The old score was too low by 0.4 to 4.6 points |
| S2 could be promoted without the 16×16 gate | The gate is now required | None, S2 fails anyway |
| The layout guard accepted large uncertain losses | The lower bound has to stay above -0.01 | All heads pass, the lowest bound is -0.008. The margin was chosen after the first scores, like the other -1 point limits |
| Render scores were kept in memory until the end | Scores, features and latents are stored after every timing and seed, with checksums. A restart continues | Tested by a second start, which rendered nothing again |
| `--smoke` alone read held-out rows | It now uses training images only, in its own directory. Sub-03 can no longer be selected | None on these results |

- The second rendering ran on another GPU type. Mean ConvNeXt scores differ from the first by up to 0.2 points. This moves one guard: the lower bound of S2 at 510 ms is now -0.94 and passes the limit of -1; it was -1.18.
- The layout score against the mirror image was removed from `oracle.json` and `validation.json`, because it was not recomputed there. It played no part in choosing epochs, gains or heads.
- Gradient accumulation was not added. Training was finished and had peaked at 16 GiB. Evaluation and rendering now run as separate processes.

## Next steps

1. **Improve the EEG representation, not the head.** A small LoRA adaptation with a spatial target, and readout C protected as teacher, is the follow-up the plan names for this outcome.
2. **Measure sample efficiency first.** Training S1 on a quarter, half and all of the images shows whether more trials would help. It is cheap: a run takes under a minute.
3. **Test the strength of the spatial field** on training images only. S0 at half strength was a little better.

## Differences from the plan

- Batches of 128 were computed whole and not as 16 × 8.
- Two controls were added, S2-8 and "S2 state only", with seed 33 only. S1, S2 and S2-4 have three training seeds; S1a has one. The seed average of S2 minus S2-4 inside the cells is +9 [3, 14], close to seed 33.
- "Improvement over the coarse reference" was read strictly, as an interval above zero.
- Removing overlaps with calibration and validation windows took 2,595 rows out of training. It leaves 8,235 images.
- 1,249 of 1,258 validation rows share the 60-second scaling history with training windows. They share no raw windows.
- My limit for agreement with the stored target bank was relaxed from 0.9999 to 0.999, because one image of 8,235 reached 0.9998.

**Interruptions:** the first full run stopped at that limit. One restart used old code by mistake and was stopped. Another run ran out of GPU memory while caching. All three were before training. Technical checks used training rows only.

## Limits

- Two subjects and four held-out recordings support a development decision only.
- The development images have been used in all of Stage 8. A final claim needs a fresh confirmation set.
- The render intervals exclude gains above about 1 point for S2 and 1.3 points for S1. Smaller gains are possible.

## Run

- Training and first scoring: RTX 4090 at $0.89 per hour, 1.9 hours, about $1.69.
- Corrected scoring and tests: A100 SXM at $2.19 per hour, 0.9 hours, about $1.95. The cheaper types were not available.
- Together about $3.64. The plan allowed $4.
- Balance $12.82, from $16.48 before the first pod.
- Both pods are terminated.
- Tests after the last code change, on the pod: 39 targeted and 513 in the complete suite, all passed. Earlier local attempts were cut off when the machine ran out of memory.
- Weights, predictions, caches and the blind key are on the volume in `things-eeg2/stage8_5`, the corrected scores in its `scoring_v2` directory. All 12 weight files match the hashes in the manifest.

Reports: `docs/assets/stage8_5/`. Code: `scripts/run_stage8_5.py`, `src/mindseye/stage8_spatial.py`, `tests/test_stage8_5.py`.
