# Stage 8.8 — resolution, information bottleneck and generative reconstruction

**This is a condensed version of the specification of 27 December 2026, not its wording.** The original text will replace it. Numbers and rules are taken from it; sentences are not.

## Questions

Which visual resolution can EEG predict best? How many dimensions does the target need? How much spatial information is worth predicting? Can one embedding carry a reconstruction? Does a conditional diffusion help, and does the corrected U? No recurrence in this stage.

Kept: UBM, LoRA, attentive pool, DINOv2-Base layer 12, frozen DiT-DH-XL and Base RAE, frozen participant affine. D is bypassed; no history and no feedback from generated images. CLIP only for evaluation. R0 stays the reference and the default.

## Phases

- **A, targets.** 256, 128, 64, 32 and 16 pixels: bicubic with antialiasing down, clamp, back to 256, clamp; 256 is the input itself. The same frozen encoder. `Y = M + G + S` with an own fit-only position mean per resolution, error below 1e-5. Global, 2x2 and 4x4 are stored; 8x8 and 16x16 only as statistics.
- **B, information.** Variance, rank, spectrum, similarities, retrieval between resolutions (unmapped and through a fit-only linear map), semantic and appearance attributes as evaluation, and the reconstruction ceiling of the frozen renderer: exact patches, global with 4x4, with 2x2, with the predicted 4x4, alone; each with RAE and with DiT and RAE.
- **C, what EEG predicts.** Ridge from raw EEG, pretrained tokens, adapted tokens, attentive pool, tokens and pool after both U, and the global of the direct model, on the same windows and images. Mandatory common reference: identification among the original 256-pixel targets.
- **D, dimensions.** 32 to 768 components, ordered by visual variance or by what left-out training folds predict; a whitened variant. The smallest size whose lower bounds stay within 0.5 pp of the best full target.
- **First report after A to D, before any generative training:** four figures and the decision table.
- **E, compact decoder** (three finalists, starts as the ridge), **F, residual flow** (image pairs, realistic errors, rollout; matched deterministic mapper, shuffled and missing condition, eight fixed draws), **G, images against R0**.

## Statistics and rules

5,000 paired bootstraps over images, per participant and seed, Holm over resolutions. No sealed data, no sub-03, no outer access before the lock, no identity in fit and evaluation, no shared EEG samples between roles, no statistics from protected intervals, no choice of noise by the target.

A reduced target is adopted with at least +1 pp common identification and a lower bound above zero, or if it is within 0.5 pp with at least half the dimensions gone; without a substantial semantic loss, with a layout bound above -0.01, and with its ceiling kept. Diffusion needs at least 1 pp of rendered ConvNeXt identification over the matched deterministic mapper, a corrected lower bound above zero, and the right condition above the shuffled one. Production guards against R0 are unchanged.

## Decisions of the implementation, made before any result

1. **Windows.** C uses the stream table and the first block of disjoint passes of F-U (18 passes; no two windows of a pass share samples, windows of different passes can). The THINGS ages are therefore those of the stream clock, 460 to 560 ms, not the five fixed offsets; "off-center" is 15 to 50 ms away from 510. The stress timings 435 and 585 and the 100 ms replay are not part of C.
2. **Common reference.** "R256" goes through the fit-only linear map between the target spaces; "R256, unmapped" does not. The first one decides.
3. **Width.** Every representation is reduced to at most 3,072 principal components of 8,192 fit windows, so that 48,384 token features and 768 pooled ones meet the same ridge. The share of variance kept is reported. Weak directions of the tokens can be lost.
4. **Fit recordings.** NOD tokens of fit recordings come from the copies that did not train on them. T has no such copies: its tokens on THINGS fit recordings are those of a model that has seen them.
5. **Dimensions.** The ridge is linear, so fewer components are the projection of its full prediction, with the strength chosen for the full target.
6. **Not measured:** faces, indoor and outdoor, object size (no labels or masks). NOD has only the attribute "animal", from its ImageNet class.
