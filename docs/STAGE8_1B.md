# Stage 8.1b: NOD sub-01 alone

NOD sub-01, original Stage 7.6b weights, unchanged architecture, one seed. Validation runs 7, 10, 23, 26 (476 images). Sub-03, the confirmation and test runs and all reserved or sealed THINGS images were not opened. Intervals are 95% paired bootstrap over images.

## Summary

- **The criterion is missed.** The full model reaches 52.2%, not 55%, and its lead over shuffled EEG is not significant: +0.8 points [-3.1, 4.5].
- **The preprocessing is not the cause.** The Stage 6 decoder reaches 58.4% on exactly our causal, Fz-referenced input, more than on the published data (54.2%).
- **The image target is the main suspect.** On the same EEG the same decoder reaches 60.1% for DINOv2-Base layer 6, but only 53.8% for the final-layer Base RAE feature that INMORTAL predicts.
- **History and image feedback add nothing** on NOD: INMORTAL - stateless -0.3 points [-1.2, 0.7].

## NOD-only training

Eight epochs without and two with image feedback and LoRA. No CLIP loss, targets centered on NOD, one optimizer step per batch. Rates: global head and LoRA 1e-5, spatial head 2e-6 and frozen for two epochs. The last epoch is the result; no epoch was selected.

Pairwise identification of the global DINO state:

| Condition | 375-625 ms, before | 375-625 ms, after | 375-900 ms, after |
|---|---|---|---|
| Pretrained readout | 50.6% | 50.7% | 49.7% |
| Stateless | 50.6% | 52.5% | 52.7% |
| Recurrent | 50.4% | 52.6% | 52.8% |
| INMORTAL | 50.3% | 52.2% | 52.5% |
| INMORTAL, shuffled EEG | 51.5% | 51.4% | 50.1% |

- The primary measure, fixed before the run, is the first column after training (375-625 ms).
- Over 375-900 ms INMORTAL leads its shuffled control by +2.5 points [-0.8, 5.7] and the pretrained readout by +2.8 [0.1, 5.4]. Something is learned, but it is small.
- With 476 images the interval is about 4 points wide on each side, so an effect of 2-3 points cannot be confirmed here.
- The training losses were still falling at the end. Longer training was not tested.

## Stage 6 decoder on the same trials

Frozen UBM tokens, attentive pool, 0-500 ms, 2,125 training and 472 validation trials, mean of three seeds. The best epoch is chosen on the validation images, as in Stage 6. Shuffled labels show how much that choice gives by itself.

| Input | Image target | True labels | Shuffled labels |
|---|---|---|---|
| Published zero-phase data | DINOv2-Large, layer 16 | 54.2% | 52.1% |
| Causal, 62 native electrodes, average reference | DINOv2-Large, layer 16 | 54.3% | 52.6% |
| Causal, THINGS montage, Fz (used by INMORTAL) | DINOv2-Large, layer 16 | **58.4%** | 52.6% |
| Causal, THINGS montage, Fz | Base RAE global, final layer | 53.8% | 51.2% |
| Causal, THINGS montage, Fz | DINOv2-Base, layer 6 | **60.1%** | 51.2% |

- The published data gave 56.4% in Stage 6 with 3,000 training trials and other validation runs.
- Each row ranks images in its own feature space, so a higher score means a more decodable target, not a better image.
- The full model is close to what this decoder reaches for the same target (52-53% without selection, 53.8% with it).

## Checks

- **Reference:** NOD does not document its recording reference (`EEGReference: n/a`). The input is re-referenced to Fz, which cancels any original reference for measured electrodes. THINGS-EEG2 was recorded against Fz according to its paper.
- **Units, sampling rate, channel names, electrode positions, image order:** checked for every run while caching (volts, 500 Hz, shared electrodes within 1 mm, reaction times confirm the order).
- **Isolation:** training and validation images are disjoint over all NOD subjects; the runner now refuses to start otherwise. SHA-256 of 17,794 image files (5,375 NOD, 12,419 THINGS): no identical files at all, so none across splits or data sets. Re-encoded copies would not be found this way.

## Flow audit (THINGS checkpoint, 311 updates)

Interpolation, velocity target and integration direction are consistent with each other in the code. Squared errors in standardized units, where predicting the average image gives about 1:

| Tokens | Average image | Readout | Gated start | Denoiser output | Spread of the output (target: 1.0) |
|---|---|---|---|---|---|
| Global | 1.011 | 1.053 | 1.039 | 1.057 | 0.25 |
| Spatial | 0.991 | 0.994 | 0.994 | 0.997 | 0.08 |

- The denoiser does not reduce the squared error of either token type.
- Spatial tokens stay almost at the average image.
- The velocity loss divides by the squared noise level. Level 0.25 therefore weighs about 12 times as much as level 1.0, although its input contains 75% of the true target, which never happens at inference. Weighting by the squared level would remove this.

## Recommendation

1. Make layer 6 the primary semantic target of the EEG readout and derive the final-layer feature needed by the image decoder from it. The model already has a layer 6 head, with a loss weight of only 0.10.
2. Weight the velocity loss by the squared noise level.
3. Repeat this NOD-only check before Stage 8.2B, scored for both targets.

Reports: `docs/assets/stage8_1/nod/` (`baseline.json`, `identity.json`, `only_train.json`, `eval_only_*.json`) and `docs/assets/stage8_1/flow_audit.json`. The complete test suite passes (429 tests); afterwards only the choice of baseline targets changed.
