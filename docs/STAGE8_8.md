# Stage 8.8 — resolution, information bottleneck and generative reconstruction

Plan: `docs/STAGE8_8_PLAN.md`, verbatim (sha256 `2e8cfd130993d1fe44e0573d0763d8c3803dc92f0ffce02135b65233efeb69a5`).
Branch `stage8_8-resolution`, based on `10cc81a`. Phases E to G are not implemented yet.

## Implementation decisions and deviations, fixed before the first run of A to D

1. **Timing (§5.4).** Phase C uses the stream clock and the first block of disjoint F-U passes:
   one offset per recording per pass, shared by all resolutions, no shared samples within a pass.
   Ages are therefore continuous (about 460–560 ms for THINGS), not the five fixed offsets with
   probabilities, and there are no discrete 470/495/525/550 ms evaluations. The stress offsets
   435/585 ms and the 100 ms replay are not part of the first report. NOD keeps the explicit
   510/710/810 ms panels (within the 50 ms pair tolerance) next to early/late.
2. **Width (§5.1).** Every representation is compressed to at most 3,072 principal components of
   8,192 fit windows with one common scale per source, so that raw EEG, 48,384 token features and
   768 pooled features meet the same ridge. The share of variance kept is reported per source.
3. **2×2 target (§5.3).** Only the global and the 4×4 targets get their own ridge; the 2×2 cosine
   comes from halving the 4×4 prediction. With the same regularization strength per target the two
   are identical, because halving is linear.
4. **Dimensions (§6).** The probe is trained at 768 and its prediction is projected. This equals a
   probe trained for that dimension only if the regularization strength is the full target's; the
   strength is not re-chosen per dimension. Component orderings (variance, cross-fitted
   predictability inside training folds) are as in the plan; the whitened variant is scored in
   native space only.
5. **Centering (§3.4).** The bank stores absolute parts, so each resolution is centered with its own
   new fit-only position mean. Phase A compares the 256-pixel decomposition with the stored one
   (cosines and position-mean difference); B and C use the new centering for R256 as well. The
   difference is one constant vector, reported in A.
6. **Labels (§4.3).** Face, indoor, outdoor and object size are not measured: there are no labels
   or masks for them in these data. NOD has only "animal", from its ImageNet class. "Dominant
   color" is measured as red-against-green and blue-against-yellow.
7. **Ceiling panel (§4.4).** The 256 identities are validation identities (held out from every fit),
   not training identities held out from a mapper. There is no mapper to fit for the plain oracles.
8. **Fit recordings (§5.1).** NOD tokens of fit recordings come from copies that did not train on
   them. T has no such copies, so its tokens on THINGS fit recordings come from a model that has
   seen them. X6/X7 wait for F-U.
9. **Storage (§3.5).** Global is stored in FP32, the 4×4 grid in FP16, statistics as sums over fit
   images; 2×2 is derived from 4×4 (exact block means). Metadata is the shard key in the directory
   name plus a digest of the image names per shard.

## Results

*Pending: first run of phases A to D.*
