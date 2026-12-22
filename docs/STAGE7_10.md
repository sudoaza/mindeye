# Stage 7.10: Spatial Readout Recovery

## Summary

- **A linear readout of the pooled 768-d vector beats the trained spatial attention head.** Single-trial spatial cosine rises from 0.0527 to 0.0596 (+0.0069, 95% CI [0.0061, 0.0078], 9/9 subjects). It holds on `dev_calib`: 0.0524 to 0.0582 (+0.0058 [0.0050, 0.0066], 9/9).
- **The gain does not reach the images.** With the predicted global fixed, ConvNeXt ID changes by -0.70 pp [-1.92, +0.42] and DINO ID by +0.73 pp [-0.44, +1.93]. Holm-adjusted p = 0.86 for both.
- **7.10D was not run.** The gate requires support from both 7.10B and 7.10C, and 7.10C gives none. No checkpoint changes. No sealed data was opened.
- **Both latent components are far from sufficient, and global error costs more identity.** A ground-truth global lifts ConvNeXt ID to 89.7%. A ground-truth spatial residual lifts it to 85.1%.

### Problems and limits

1. **The pre-registered spatial target was missed.** The best probe reaches 0.0596 against a target of 0.065. It explains about 0.36% of single-trial spatial variance.
2. **The reconstruction test cannot rule out a small DINO gain.** The interval for DINO ID extends to +1.93 pp. For ConvNeXt, a gain of 1 pp or more is outside the interval.
3. **D2 (joint fine-tuning) remains untested.** This stage shows that a better readout of the *frozen* encoder does not help. It does not show that retraining the encoder with a pooled spatial loss would fail.
4. **S1 and S2 are not independent evidence.** S2 is a full-rank (768/768) affine map of S1, so both hold the same linear information and differ only through regularisation.

## Setup

| Item | Value |
|---|---|
| Checkpoint | Stage 7.6b-repair C2 epoch 04, `selected_76b.pt` (SHA-256 `1bb75874...`), fully frozen |
| Probe fit | `readout_train`, 7,320 stimuli, 66,641 observations |
| Ridge strength | `alpha_select`, 915 `mapper_holdout` stimuli |
| RMS calibration of new candidates | `scale_calib`, the other 915 `mapper_holdout` stimuli |
| Evaluation | `dev_select`, 1,144 stimuli, 41,506 observations, nine subjects |
| Confirmation | `dev_calib`, 1,144 stimuli, one probe, one pass, after selection |
| Reconstruction | 128 stimuli, `sub-01/05/09`, three seeds, 8,064 images |
| Hardware | One NVIDIA L4, about $1.03 in total, terminated |

The runner reproduces the parent: S0 cosine 0.0527 and effective rank 3.11 (reference 0.0527, 3.10). C0 gives ConvNeXt 56.78% and DINO 61.35% (reference 56.61%, 61.36%), spatial scale 15.25.

## 7.10A: Corrected semantic evaluation

Labels come from official THINGS metadata plus image-based curation of the 128 cohort. They were frozen in commit `dbac9f8`, before any scoring code existed. They replace the retracted Stage 7.9 taxonomy. The cohort has 17 animals and 111 non-animals; 36 stimuli have no single supercategory and are left out of category scores.

Cohort of 128, single trial, 95% CIs in brackets:

| Path | Exact concept | Within category | Supercategory pairwise | Balanced Top-1 (chance 0.071) | Animal AUC | Animacy AUC |
|---|---|---|---|---|---|---|
| T0 GT image | 1.000 | 1.000 | 0.938 | 0.739 | 0.925 | 0.878 |
| T1 GT DINO, ridge | 0.997 | 0.982 | 0.917 | 0.666 | 0.984 | 0.898 |
| T2 EEG CLIP head | 0.646 [0.611, 0.679] | 0.627 [0.558, 0.688] | 0.617 [0.577, 0.657] | 0.115 [0.079, 0.153] | 0.710 [0.645, 0.769] | 0.550 [0.452, 0.648] |
| T3 EEG DINO, ridge | 0.590 [0.548, 0.635] | 0.557 [0.454, 0.660] | 0.612 [0.580, 0.656] | 0.112 [0.097, 0.134] | 0.733 [0.672, 0.791] | 0.646 [0.557, 0.731] |
| T4 reconstructed image | 0.602 [0.565, 0.641] | 0.553 [0.475, 0.625] | 0.580 [0.541, 0.626] | 0.126 [0.100, 0.158] | 0.617 [0.549, 0.686] | 0.554 [0.453, 0.657] |

All 1,144 `dev_select` stimuli, single trial (T4 has no images here):

| Path | Exact concept | Within category | Supercategory pairwise | Animal AUC | Animacy AUC |
|---|---|---|---|---|---|
| T2 | 0.624 [0.612, 0.636] | 0.600 [0.577, 0.623] | 0.593 [0.576, 0.608] | 0.645 [0.613, 0.675] | 0.563 [0.528, 0.598] |
| T3 | 0.576 [0.562, 0.591] | 0.548 [0.517, 0.579] | 0.586 [0.575, 0.598] | 0.677 [0.647, 0.703] | 0.627 [0.595, 0.658] |

- Always answering "non-animal" is 86.7% accurate on the cohort, so AUC is the right measure (chance 0.5).
- Shuffled-label controls centre on chance. T4 uses three subjects and T2/T3 use nine, so differences between those rows are descriptive.
- These results were not used to choose any reconstruction candidate.
- Class counts, trial averages and shuffled-label ranges are in `semantic_audit.json`.

## 7.10B: Spatial information audit

`dev_select`, macro average over nine subjects. All probes predict the 15 non-DC DCT modes.

| Readout | Cosine, single trial | Cosine, trial average | R² | Pairwise ID | Position accuracy | Effective rank |
|---|---|---|---|---|---|---|
| S0 trained attention head | 0.0527 | 0.0744 | 0.0027 | 0.706 | 0.639 | 3.11 |
| **S1 pooled, ridge** | **0.0596** | 0.0801 | 0.0036 | 0.722 | 0.663 | 4.64 |
| S2 predicted global, ridge | 0.0594 | 0.0807 | 0.0036 | 0.720 | 0.662 | 4.58 |
| S3 eight posterior tokens, ridge | 0.0476 | 0.0694 | 0.0022 | 0.705 | 0.642 | 6.39 |
| S4 all 63 tokens, ridge | 0.0355 | 0.0576 | 0.0012 | 0.684 | 0.619 | 7.79 |
| S5 pooled + posterior, ridge | 0.0572 | 0.0786 | 0.0033 | 0.728 | 0.664 | 5.57 |

PCA-256 versions are within 0.001 cosine of native dimensions, except S4 (0.0323). No ridge strength hit the grid edge.

![Probe comparison](assets/stage7_10/probe_comparison.png)

**Added value over the predicted global** (out-of-fold residual probes, predicted globals throughout):

| Added input | Cosine gain over S2 | Pairwise ID gain over S2 |
|---|---|---|
| S1 pooled | +0.0000 | +0.0001 |
| S3 posterior tokens | +0.0001 [0.0001, 0.0002] | +0.0019 [0.0017, 0.0022] |
| S5 pooled + posterior | +0.0001 [0.0001, 0.0002] | +0.0020 [0.0018, 0.0022] |

The posterior gain is statistically detectable and practically negligible.

**Which layout is recoverable.** Mode `(u,v)` has vertical frequency `u` and horizontal frequency `v`. Modes with even `v`, such as `(0,2)`, `(1,0)`, `(2,0)` and `(2,2)`, reach Pearson 0.048 to 0.077. Every mode with odd `v`, which encodes left-right asymmetry, stays at or below 0.025. The readouts predict centre-versus-edge and top-versus-bottom structure, and almost nothing about which side something is on. One explanation is that layout is inferred from *what* was seen rather than *where*. That is a hypothesis; this stage did not test it.

![Spatial modes](assets/stage7_10/spatial_mode_comparison.png)

## 7.10C: Reconstruction verification

Candidates were the best probe by single-trial cosine (`S1_ridge`) and the best one using a different representation (`S5_cond`). Each has its own RMS calibration; `g_frac=0.50`, `s_frac=1.00`.

| Condition | Global | Spatial | Scale | ConvNeXt ID | DINO ID | CLIP concept ID | Pixel r | SSIM | Diversity |
|---|---|---|---|---|---|---|---|---|---|
| C0 | predicted | existing head | 15.25 | 56.78% | 61.35% | 60.25% | 0.166 | 0.235 | 0.680 |
| C1 | predicted | zero | 0 | 55.47% | 57.72% | 59.33% | 0.155 | 0.209 | 0.686 |
| C2 | predicted | S1 ridge | 17.18 | 56.08% | 62.07% | 60.06% | 0.169 | 0.238 | 0.677 |
| C3 | predicted | S5 conditional | 15.94 | 56.25% | 61.73% | 60.18% | 0.170 | 0.238 | 0.676 |
| C4 (oracle) | predicted | ground truth | 1.00 | 85.09% | 95.52% | 90.17% | 0.416 | 0.268 | 0.709 |
| C5 (oracle) | ground truth | existing head | 15.25 | 89.71% | 98.20% | 93.28% | 0.339 | 0.262 | 0.692 |
| C6 (oracle) | ground truth | S1 ridge | 17.18 | 90.05% | 98.10% | 93.15% | 0.340 | 0.266 | 0.684 |

| Paired difference | ConvNeXt ID (pp) | DINO ID (pp) |
|---|---|---|
| C2 - C0 | -0.70 [-1.92, +0.42] | +0.73 [-0.44, +1.93] |
| C3 - C0 | -0.53 [-1.77, +0.63] | +0.38 [-0.82, +1.64] |
| C0 - C1 | +1.31 [-0.37, +2.89] | +3.62 [+1.62, +5.68] |
| C6 - C5 | +0.34 [-0.82, +1.55] | -0.10 [-0.65, +0.41] |
| C5 - C4 | +4.62 [+1.55, +7.99] | +2.68 [+1.05, +4.41] |

- SSIM is the only metric where C2 and C3 separate from C0 (+0.003, uncorrected).
- The whole existing spatial head is worth 1.3 pp ConvNeXt and 3.6 pp DINO over no spatial signal. A 13% relative improvement in spatial cosine would therefore be expected to move ID by well under 1 pp.
- C6 matches C5, so the ridge does not help even with a perfect global.

![Candidates](assets/stage7_10/reconstruction_grid.jpg)

C2 and C3 look like C0: similar tone and texture, no recognisable objects.

![Oracles](assets/stage7_10/partial_oracle_grid.jpg)

## Decision gate

| Gate row | Result |
|---|---|
| S1 matches or exceeds S0 | **Met.** The pooled readout is the better spatial predictor |
| S2 matches S1 | **Met**, by construction (full-rank affine map) |
| S3 significantly exceeds S1 | Not met; S3 is 0.012 lower |
| S5 significantly exceeds S1 and S3 | Not met; S5 is 0.0024 below S1 in cosine, although its pairwise ID is 0.5 pp higher |
| Ridge improves spatial metrics, reconstruction unchanged | **Met. This row decides the outcome** |
| No representation improves spatial prediction | Not met |
| GT spatial gives little improvement with predicted global | Not met; it gives +28 pp ConvNeXt |

**Outcome: 7.10D is not triggered.** D1 would refine a linear map on frozen features for which the ridge is already the regularised least-squares solution, so it has little room to improve. `gradient_balance.json` and `training_report.json` do not exist because nothing was trained.

| Pre-registered metric | Parent | Target | C2 / S1 ridge | Met |
|---|---|---|---|---|
| Spatial cosine | 0.0527 | ≥ 0.065 | 0.0596 | No |
| Global cosine | 0.0693 | ≥ 0.068 | unchanged | Yes |
| Global pairwise ID | 76.37% | ≥ 75.87% | unchanged | Yes |
| Spatial effective rank | 3.10 | ≥ 3.80 | 4.64 | Yes (diagnostic) |
| ConvNeXt reconstruction ID | 56.61% | ≥ 57.61% | 56.08% | No |
| DINO reconstruction ID | 61.36% | ≥ 62.36% | 62.07% | No |

## Answers to the eight questions

1. **How much spatial information survives attentive pooling?** At least as much as any linear readout here gets from the tokens: 0.0596 pooled against 0.0476 (posterior) and 0.0355 (all tokens). The absolute amount is small, about 0.36% of variance. Pooling is non-linear and the token probes are high-dimensional, so this does not prove the tokens hold nothing more.
2. **Do posterior tokens provide complementary information?** Barely: +0.0001 cosine and +0.2 pp spatial pairwise ID over the predicted global.
3. **Can a linear readout outperform the learned spatial attention?** Yes, in all nine subjects and on both dev splits.
4. **How much is predictable from global DINO alone?** All of what the pooled vector offers linearly (0.0594 against 0.0596), because one is an invertible linear map of the other.
5. **Does better spatial prediction improve the images?** Not measurably at this effect size. A ground-truth residual does (+28 pp ConvNeXt), so the decoder uses accurate spatial input when it gets it.
6. **Is global or spatial the dominant bottleneck?** Global for identity: C5 beats C4 by 4.6 pp ConvNeXt and 2.7 pp DINO. Spatial for pixel layout: C4 has the higher pixel correlation (0.416 against 0.339). Both are large. The ground-truth residual has 15 × 768 values and also carries object identity, so C4 is not a pure "layout" oracle.
7. **Do the corrected text evaluations support genuine semantic discrimination?** Yes, modestly. Concept, supercategory and animal scores are above chance on every EEG path. Within-category discrimination is reliable for T2, but its interval includes chance for T4 and for T3 on the cohort. Animacy is not above chance for T2 and T4 on the cohort.
8. **Which single architectural change is justified?** Replacing the spatial attention head with one linear readout from the pooled vector is justified as a *simplification*: it predicts better with less machinery. It is not justified as a reconstruction improvement and was not adopted. For image quality, the evidence points to global prediction accuracy.

## Deviations and caveats

- **Encoder-seen fit data.** The encoder was trained on `readout_train`, so probe inputs there are cleaner than on new stimuli. Probes refit only on 732 encoder-unseen stimuli give lower values in the same order (S1 0.0421, S5 0.0363, S3 0.0253).
- **`mapper_holdout` was split in two** so that ridge strength and RMS calibration use different stimuli. C0 keeps its locked calibration on the full split.
- **Zero-residual control:** its Top-1 of 1.0 in `spatial_probe_results.json` is a tie artefact of constant predictions. Its pairwise ID (0.5) is the valid value.
- **`dev_calib` confirmation covers spatial prediction only.** No images were decoded there because no candidate passed on `dev_select`.
- `dev_select` has been used across many stages, so its absolute values are optimistic. The paired differences are the evidence.

## Artifacts

`docs/assets/stage7_10/` holds the annotations, JSON results, figures, `recon_per_stimulus.npz` and `SHA256SUMS`. Larger files stay in `/workspace/things-eeg2/stage7_10/` on the volume and are covered by the same `SHA256SUMS`: `probe_per_stimulus.npz`, `probe_S1_ridge.pt`, `probe_S5_cond.pt`, `run.log` and `confirm.log`.

Reproduce with `scripts/run_stage7_10.py`, then `--phases confirm --confirm-probe S1_ridge`. Code commit for all results: `e6424ad`.
