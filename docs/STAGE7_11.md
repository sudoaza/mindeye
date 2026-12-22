# Stage 7.11: Global Representation Recovery and Temporal Information Audit

## Summary

- **No existing representation gives a better global prediction.** The best candidate improves cosine by 1.6% over simply recalibrating the trained head (0.1034 vs 0.1018). The preregistered bar was 10%. The large "ridge gain" over the trained head (0.071 to 0.102) is recalibration: it lowers pairwise ID from 76.4% to 74.2%.
- **The limit we can act on is training data.** Going from 50% to 100% of the trials raises frozen-UBM cosine by 41% (0.042 to 0.059) and pairwise ID by 4.1 pp, with no sign of levelling off. The leakage rule discards 75% of the scheduled training trials.
- **Five reproducible dimensions is not a hard limit.** All 64 tested DINO components are predicted above chance from a single trial. Averaging nine subjects reaches 93.1% pairwise ID.
- **EEG carries almost no left-right image layout.** Left-right DINO modes and left-right luminance are at chance in every window. Most of the spatial signal we do recover is what image identity already implies.
- **Better global predictions from one trial do not improve the images.** Four-trial averaging helps slightly (DINO ID +3.2 pp). Ground-truth global adds 36.9 pp, yet many of those images are still not recognizable by eye.

### Problems and limits

1. **The learning curve uses frozen features and ridge.** It shows that this readout is short of data. It does not guarantee the same gain when the encoder is retrained.
2. **Adapted features were trained on the probe's fit images.** This handicaps ridge probes on adapted layers. The encoder-unseen fits (`G0h`, `G1h`) avoid that but have only 915 images, and score lower.
3. **Linear probes only.** "At chance" means not linearly decodable with about 7,400 trials per subject.
4. **The latency hypothesis could not be tested as written.** Its reference, left-right DINO modes, has no signal, so its latency is undefined.
5. **Reconstruction covers three subjects and 128 stimuli.** Effects of about 1 pp are not resolvable.
6. **The recognition sheet has not been scored by a person yet.**

## Setup

| Item | Value |
|---|---|
| Models | Stage 7.6b-repair `selected_76b.pt` (frozen) and pretrained UBM Base v0.1 |
| Splits | Fit `readout_train` (7,320 stimuli, 66,641 trials), strength `alpha_select` (915), scalars `scale_calib` (915), score `dev_select` (1,144), confirm `dev_calib` (1,144) |
| Preregistration | Commit `9e8f5e6`, before scoring; two later commits fixed manifest reading and the trial-loss counter |
| Pod | One NVIDIA L4 at $0.69/hr, terminated |
| Sealed data | None opened, no neural training |

`R1` reproduces the Stage 7.10 baseline exactly: ConvNeXt 56.78%, DINO 61.35%.

## 7.11A: Global prediction audit

Macro over nine subjects. "9-subject" averages all subjects and repetitions before scoring.

| Name | Representation | Cosine | R² | Pairwise ID | Top-10 of 1,144 | Pairwise, trial average | Pairwise, 9-subject |
|---|---|---|---|---|---|---|---|
| G0 | Trained head | 0.0707 | -0.0532 | **76.4** | **7.1** | **84.9** | **93.1** |
| G0s | Trained head x 0.22 | 0.0707 | 0.0051 | 76.4 | 7.1 | 84.9 | 93.1 |
| G0c | Ridge on the trained head | 0.1018 | 0.0111 | 74.2 | 4.9 | 80.7 | 86.7 |
| G1 | AttentivePool | 0.1022 | 0.0112 | 74.5 | 4.9 | 80.7 | 86.4 |
| G2 | Full adapted tokens | 0.0763 | 0.0063 | 71.5 | 4.5 | 79.5 | 87.6 |
| G3 | Posterior tokens | 0.0894 | 0.0086 | 73.0 | 4.7 | 80.0 | 86.8 |
| G4a / b / c | Adapted L3 / L6 / L9 | 0.0479 / 0.0723 / 0.0740 | 0.0024 / 0.0057 / 0.0059 | 65.0 / 70.7 / 71.2 | 3.0 / 4.3 / 4.4 | 73.4 / 78.8 / 79.3 | 85.1 / 86.9 / 87.3 |
| G2c | Adapted L12, 64 PCs per electrode | 0.0791 | 0.0067 | 72.2 | 4.6 | 80.0 | 87.7 |
| G5 | Adapted L3+L6+L9+L12 | 0.0761 | 0.0062 | 71.7 | 4.7 | 79.7 | 87.5 |
| F12 | Frozen L12 | 0.0594 | 0.0037 | 68.4 | 3.7 | 77.1 | 87.1 |
| F5 | Frozen L3+L6+L9+L12 | 0.0625 | 0.0041 | 68.9 | 3.8 | 77.5 | 87.0 |
| F12s | Frozen L12, per subject | 0.0391 | 0.0015 | 63.8 | 2.8 | 71.6 | 87.7 |
| G6 | Raw EEG, per subject | 0.0160 | 0.0002 | 55.2 | 1.6 | 58.4 | 73.1 |
| FUSE | G1+G5+F5+G6, least squares | **0.1034** | **0.0114** | 74.9 | 5.0 | 81.2 | 86.8 |

![Global audit](assets/stage7_11/global_audit.png)

**Gate: failed.** `FUSE` beats `G0c` by +0.0016 [0.0012, 0.0021], which is real but tiny, and it is 1.5 pp below the trained head in pairwise ID. `dev_calib` agrees: +0.0020 [0.0016, 0.0025] and -1.6 pp.

Answers to the audit questions:

| Question | Answer | Evidence |
|---|---|---|
| Does LoRA suppress useful information? | No | Adapted L12 beats frozen L12 by +3.7 pp [3.4, 4.0] |
| Do UBM layers complement each other? | Barely | Frozen layers combined: +0.5 pp [0.4, 0.7]. Adapted: -0.5 pp |
| Does the pooling head lose global information? | No | AttentivePool beats every token-level probe |
| Does UBM add anything over raw EEG? | Yes | Frozen L12 against raw EEG, both per subject: +8.6 pp [8.0, 9.2] |
| Does sharing subjects help? | Yes | Frozen L12 pooled against per subject: +4.6 pp |

### Is five dimensions a limit?

The trained head has reproducible rank 5.45, but that number describes how unevenly the *output variance* is spread. It is not a count of what can be predicted. `G0c` halves it to 3.0 while predicting slightly more variance.

- 64 of 64 leading DINO components are predicted above chance (Benjamini-Hochberg 5%), with an effective count of 28 for one trial and 38 for the nine-subject average.
- Pairwise ID keeps rising with averaging: 76.4% (1 trial), 81.1% (2), 84.9% (all), 93.1% (nine subjects).
- Cross-session pairwise ID of the trained head is 84.5%, against 85.3% for random split halves, so session drift is not the main loss.

The evidence points to low signal-to-noise and too little data, not to a fixed physiological ceiling. This stage cannot say where the ceiling is.

### Learning curve

| Trials | Frozen L12 cosine | Frozen L12 pairwise | Raw EEG cosine | Raw EEG pairwise |
|---|---|---|---|---|
| 8,335 | 0.0158 | 55.0 | 0.0034 | 50.2 |
| 16,664 | 0.0269 | 59.7 | 0.0051 | 50.4 |
| 33,323 | 0.0421 | 64.3 | 0.0089 | 51.8 |
| 66,641 | 0.0594 | 68.4 | 0.0160 | 55.2 |

The last doubling adds +0.0173 cosine [0.0162, 0.0185] for frozen L12 and +0.0070 [0.0060, 0.0081] for raw EEG, 9/9 subjects each. The preregistered data-limited criterion (at least 5% with a CI above 0) is met with a wide margin.

## 7.11B: Temporal information audit

Raw EEG, one ridge per subject, single trial. Pairwise ID in percent; attributes are Pearson r.

| Target | 0-100 | 100-200 | 200-300 | 300-400 | 400-500 | 0-200 | 100-400 | 0-500 ms |
|---|---|---|---|---|---|---|---|---|
| DINO L06 global | 58.5 | **67.4** | 63.5 | 55.1 | 51.8 | 68.3 | 71.4 | 71.5 |
| DINO L12 global | 50.0 | **55.3** | 53.8 | 52.2 | 50.5 | 52.9 | 57.1 | 55.2 |
| CLIP image | 50.1 | **56.7** | 54.0 | 52.4 | 50.7 | 54.8 | 58.2 | 57.3 |
| DINO L12 spatial | 50.1 | 51.1 | 51.0 | 50.4 | 50.1 | 50.5 | 51.8 | 51.2 |
| Left-right modes | 50.0 | 50.1 | 50.0 | 50.1 | 50.0 | 50.0 | 50.2 | 50.1 |
| Up-down modes | 50.1 | 50.8 | 50.8 | 50.3 | 50.1 | 50.6 | 51.3 | 50.9 |
| Symmetric modes | 50.1 | 52.0 | 51.7 | 50.5 | 50.1 | 50.8 | 53.6 | 52.3 |
| Edge energy (r) | 0.43 | 0.49 | 0.35 | 0.13 | 0.06 | 0.51 | 0.54 | 0.53 |
| Luminance (r) | 0.09 | 0.26 | 0.28 | 0.06 | 0.03 | 0.26 | 0.34 | 0.33 |
| Left-right luminance (r) | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.00 |
| Left-right edges (r) | 0.05 | 0.03 | 0.01 | 0.02 | 0.00 | 0.05 | 0.03 | 0.03 |

![Temporal probes](assets/stage7_11/temporal_probes.png)

- **Low-level information comes first, semantic information later, but they overlap.** Information-weighted latency is 173 ms [168, 178] for edge energy, 195 ms [191, 199] for DINO L06, 228 ms [216, 236] for CLIP and 231 ms [217, 238] for DINO L12. All of them except luminance peak in the 100-200 ms bin.
- **There is no early spatial window to exploit.** DINO spatial follows the same time course as DINO global.
- **For raw EEG, 100-400 ms beats 0-500 ms** on L12 global (+1.9 pp [1.6, 2.2], 9/9). The extra samples mostly add noise to a data-limited ridge.
- **The left-right result is not a broken montage.** Left-right *edge* asymmetry is decodable (0-200 ms: r = 0.053 [0.032, 0.075], 0.113 with trial averaging). Left-right luminance varies nearly as much across images as up-down luminance (SD 0.089 vs 0.128) but stays at r = 0.00 [-0.01, 0.02] at 0-500 ms.

### Overlap with neighbouring images

Pairwise ID when the same window is used to predict a neighbouring image (L06 / L12 global):

| Image | 0-100 | 100-200 | 200-300 | 300-400 | 400-500 ms |
|---|---|---|---|---|---|
| Previous | 60.6 / 52.0 | 55.8 / 51.5 | 52.2 / 50.6 | 51.2 / 50.1 | 50.5 / 49.9 |
| Shown | 57.5 / 50.2 | 67.0 / 54.7 | 63.1 / 53.4 | 55.4 / 52.3 | 52.1 / 50.7 |
| Next | 50.1 / 50.0 | 50.3 / 50.0 | 55.5 / 50.1 | 65.8 / 52.6 | 60.9 / 52.2 |

Before 100 ms the window says more about the previous image than the shown one. After 300 ms it says more about the next one. The clean interval is about 100-300 ms.

### Is recovered spatial structure just image identity?

A ridge from the *ground-truth* global to spatial modes, fitted on images only, then compared with what EEG recovers (mean Pearson r):

| Modes | Ground-truth global | EEG spatial head | EEG, part not explained by ground-truth global |
|---|---|---|---|
| Left-right | 0.048 | 0.006 | 0.003 |
| Up-down | 0.207 | 0.020 | 0.004 |
| Symmetric | 0.416 | 0.058 | 0.010 |

**Mostly yes.** EEG follows the ranking that identity predicts. For up-down and symmetric modes, only about a fifth of the correlation survives once ground-truth global is removed. The remainder is above its permutation null for the coarsest modes, so it is real but very small.

## 7.11C: Global reconstruction substitution

Spatial prediction fixed (trained head, one trial). Open-set scores rank the true name among all THINGS concepts (Top-5 chance 0.31%).

| Condition | ConvNeXt ID | DINO ID | CLIP concept | Open-set Top-5 | Median rank | Pixel r |
|---|---|---|---|---|---|---|
| R1 trained head, 1 trial | 56.8 | 61.4 | 60.3 | 0.9 | 596 | 0.166 |
| Rcal recalibrated head | 57.3 | 62.2 | 60.8 | 1.1 | 572 | 0.170 |
| Rbest FUSE | 57.1 | 62.5 | 60.8 | 1.2 | 574 | 0.171 |
| R2, 2 trials | 57.6 | 62.8 | 61.7 | 1.6 | 542 | 0.198 |
| R4, 4 trials | 58.3 | 64.5 | 64.1 | 1.3 | 474 | 0.213 |
| RGT ground-truth global | 89.7 | 98.2 | 93.3 | 35.0 | 15 | 0.339 |

- `Rbest` against `R1`: ConvNeXt +0.35 pp [-0.95, 1.63], DINO +1.19 pp [-0.24, 2.71], Top-5 +0.35 pp [-0.17, 0.87]. No Holm-adjusted p below 0.64.
- `R4` against `R1`: ConvNeXt +1.54 pp [0.18, 2.92], DINO +3.18 pp [1.62, 4.79], Top-5 +0.43 pp [-0.52, 1.39].
- Pairwise ID overstates quality, as suspected. 61% pairwise corresponds to naming the concept in five guesses about 1% of the time.

![Substitution grid](assets/stage7_11/substitution_grid.jpg)

### Blind recognition sheet

`assets/stage7_11/recognition_sheet.jpg` has 96 numbered images from `R1`, `R4`, `Rbest` and `RGT`. Numbering runs left to right, eight per row. Fill `your_answer` (A-E) in `recognition_form.csv`, then run:

```bash
python scripts/score_recognition_sheet.py docs/assets/stage7_11
```

Chance is 20%. Do not open `recognition_key.json` or the grid above first.

## Trial loss under the leakage rule

All nine subjects, presentations of `train_fit` images:

| Reason | Trials | Share |
|---|---|---|
| Used | 83,211 | 25.0% |
| Dropped: a reserved image starts inside the 500 ms window | 162,253 | 48.8% |
| Dropped: only sits inside a reserved image's window | 83,556 | 25.1% |
| Dropped: other | 3,737 | 1.1% |

The reserved set is 5,265 images, 37% of the 14,415 in use: `dev_select` 1,144, `dev_calib` 1,144 and `dev_eval` 2,977, which contains the sealed sets.

The rule is unchanged in this stage. Options:

| Option | Training trials | Cost |
|---|---|---|
| 1. Keep the rule | 83,211 | None |
| 2. Drop a window only if a reserved image starts inside it | about 167,000 (2.0x) | The first few hundred ms can contain the late response to a reserved image shown 200-400 ms earlier. It is paired with a different label, so it cannot teach the right answer, but training and evaluation windows would share EEG samples |
| 3. Release `dev_eval` images outside the sealed sets | More than now; not computed | Permanently gives up future test images |
| 4. No exclusion | about 333,000 (4.0x) | Training windows contain full responses to reserved images |

**Recommendation: option 2**, tested first with the cheap frozen-L12 ridge. If its `dev_select` pairwise ID gains clearly less than the roughly 4 pp the learning curve suggests, stop there. The clean version of that test also reports `dev_select` accuracy separately for windows that do and do not share samples with new training windows. If only the shared ones improve, the gain is leakage.

This needs EEG windows that are not in the current cache, so the source recordings must be available. Their presence on the volume was not checked.

## Decision

- Keep the current checkpoint. No readout, layer or fusion change is worth deploying.
- Stop readout work on the existing 83,211 trials.
- Do not add a spatial or left-right objective: the EEG does not linearly carry it.
- The next experiment is more training trials, subject to the choice above.

Full per-stimulus arrays, image attributes and the log remain on the volume at `/workspace/things-eeg2/stage7_11/`.
