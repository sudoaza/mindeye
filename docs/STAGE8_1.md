# Stage 8.1: corrected INMORTAL training and NOD pilot

Two subjects (sub-01, sub-02), one seed, `dev_select` images only. No sealed evaluation. Intervals are 95% paired bootstrap over images.

## Summary

- **The corrected training works on THINGS.** Pairwise identification rises from 58.2% (pretrained readout, same causal windows) to 61.6%, +3.5 points [1.6, 5.3].
- **Recurrence and feedback add nothing on THINGS:** +0.2 points [-0.6, 0.9] over the stateless mode.
- **NOD adaptation failed.** NOD stays at 51-52%, before and after one pass over its training runs.
- **On NOD, later updates of an image are not better than the first one.** There is one weak hint in favour of history (below).
- **500 ms is the right target age**, confirmed independently on NOD.
- **Cost:** about $3.1 of the $5 limit. Full training (Phase D) has not been started.

## THINGS results (284 held-out images, 1,329 updates)

Pairwise identification of the global DINO state, fixed cohort in every row:

| Condition | Before | After warmup | After online epoch |
|---|---|---|---|
| Pretrained readout, no Stage 8 module | 58.2% | 58.2% | 58.2% |
| Stateless | 58.2% | 60.6% | 61.5% |
| Recurrent | 57.6% | 60.7% | 61.5% |
| INMORTAL (all feedback) | 57.4% | 60.3% | 61.6% |
| INMORTAL, shuffled EEG | | 48.0% | 48.6% |
| INMORTAL, EEG removed | | | 48.1% |

| Paired comparison after the online epoch | Points |
|---|---|
| INMORTAL - pretrained readout | +3.5 [1.6, 5.3] |
| INMORTAL - stateless | +0.2 [-0.6, 0.9] |
| INMORTAL - recurrent | +0.1 [-0.3, 0.5] |
| INMORTAL - shuffled EEG | +12.9 [10.1, 15.5] |
| Online epoch - warmup, stateless | +0.9 [0.1, 1.8] |
| Online epoch - warmup, INMORTAL | +1.3 [0.0, 2.6] |

- **The online epoch is not a pure test of LoRA or feedback.** It is also a third epoch with a new learning-rate cycle. Separating them needs a third warmup epoch as control.
- **Generated images carry a weak signal:** 54.5% pairwise for INMORTAL and 55.0% stateless, 50.4% with shuffled EEG. Exact-concept two-way identification is 54.0% against 49.4%. Open-set top-5 is below 1%.
- **Blind recognition, AI rater, five choices:** ground truth 24/24, INMORTAL 12/24, stateless 2/24, shuffled 7/24. Chance is 4.8. Both trained modes produce nearly the same images, so the gap between them is sampling noise; pooled they reach 14/48.
- **The DINO denoiser helps the global token and hurts the spatial ones.** Against its own input: global cosine +0.0064 [0.0038, 0.0089], spatial pairwise -1.2 points [-2.3, -0.1]. At level 1.0, where decoding starts, its error is 1.01 against 1.09 for its input.
- **Correction:** an earlier version said the denoiser is 11 times worse than its input at level 0.25. That comparison is misleading: this input contains 75% of the true target, which never happens at inference. The real issue is the weighting: the velocity loss divides the squared error by s², so level 0.25 contributes 12.1 and level 1.0 only 1.0. Most of the training signal therefore comes from inputs that already contain the answer.
- **The spatial projection moved by 102% of its initial norm** at a peak rate of 5e-5; every other pretrained group moved by 1-2%. Spatial identification did not suffer, but the rate is too high for this layer.
- **LoRA moved by 0.9%** during the online epoch, with a verified peak rate of 1e-5.

### Target rule

Nearest onset to 500 ms against the newest onset at least 500 ms old, frozen pretrained readout, same windows and gallery:

| Images never used by the readout (1,789) | Points, nearest - minimum age |
|---|---|
| All common windows (8,617) | +0.5 [0.2, 0.8] |
| Windows where the rules choose different images (1,476) | +4.5 [2.0, 6.8] |

On `dev_select` (278 images) the difference is +0.3 [-0.1, 0.8].

### Feedback intervention

After the first update the generated image, or the whole state, is replaced by that of another stream (24 sequences or fewer, so descriptive only). The DINO state then differs by 14% (image) or 44% (whole state) at the next update and by 3-6% two updates later. Cosine with the shown image does not change beyond 0.003. The state recovers, and equally the feedback has little influence.

![Reconstructions](assets/stage8_1/grid.jpg)

## Speed

| GPU | Price | Online updates/s | One online epoch, nine subjects | Live update |
|---|---|---|---|---|
| L4 (Stage 8.0) | $0.69/h | 12.9 | 2.15 h, $1.48 | 246 ms mean, 250 ms max |
| RTX 4090, compiled DiT | $0.89/h | 43-48 | about 0.6 h, $0.55 | 125 ms mean, 135 ms max |

`torch.compile` raised the frozen DiT from 193 to 377 images/s; the output differs by 0.5%, which is bf16 rounding. The live measurement covers 17 updates; the ten-minute test has not been run.

## NOD pilot (sub-01, sub-02)

**Data.** Raw OpenNeuro recordings, own causal preprocessing, re-referenced to Fz (assumed to be the THINGS recording reference), 56 of 63 electrodes measured and seven interpolated. Train runs 1-6 and 11-22, validation runs 7, 10, 23, 26 (952 images). Runs 8, 9, 24, 25, 27-32 were not scored or trained on. The first caching pass did filter runs 8, 9, 24, 25, 27 and 28; no label or result of them was used. `sub-03` was not read.

**Excluded: sub-02 run 21.** Its image log does not match the EEG: logged and recorded reaction times agree in 25% of trials at every shift, against 71-100% in the other 43 runs. Earlier NOD work on sub-02 should be checked for this run (125 trials).

**Timing.** The pretrained readout peaks 500-550 ms after onset in both training and validation runs, as on THINGS. Little signal remains outside 450-600 ms.

![Alignment](assets/stage8_1/nod/alignment.png)

Pairwise identification during the active presentation (375-900 ms after onset; standard error about 0.7):

| Condition | Zero-shot | After adaptation |
|---|---|---|
| Pretrained readout | 51.1% | 51.1% |
| Stateless | 51.4% | 51.4% |
| Recurrent | 51.9% | 51.6% |
| INMORTAL | 51.7% | 51.5% |
| Shuffled EEG | 49.8% | 49.6% |

- INMORTAL after adaptation - before: -0.2 points [-1.2, 0.8]. INMORTAL - shuffled EEG: +2.0 [0.0, 3.8].
- **Later against first update of the same image** (625-900 against 375-625 ms): INMORTAL -1.0 [-3.1, 1.3], recurrent -0.4 [-2.5, 1.9], stateless -1.3 [-3.7, 1.2].
- **Hint for history, exploratory.** In the later window the own-history mode loses 1.0 point [0.1, 1.9] less than the stateless one. This is one of 16 such comparisons, without correction, and INMORTAL does not show it (+0.4 [-0.5, 1.3]).
- During fixation every mode is at 50-51%: no measurable persistence.
- THINGS after the NOD phase: INMORTAL -0.3 points [-1.6, 0.9], but global cosine falls by 0.003 [0.001, 0.006].

**Target centering matters.** The first attempt centered NOD targets on the THINGS mean. A constant average NOD image then has a cosine of 0.145 with the targets, against 0.03 on THINGS, and the training loss fell without any decoding gain. The table uses the second run, centered per data set. The first run is kept in `nod/pilot_uncentered`; its conclusion is the same.

**CLIP auxiliary targets** for NOD reproduce the existing bank with 94% explained variance only. They are used in one auxiliary loss (weight 0.15), not in any score. DINO targets reproduce exactly.

For reference, Stage 6 reached 56-58% on NOD sub-01 with a decoder trained on NOD alone, another preprocessing and a 500-image gallery.

## Not done

- Patience and per-epoch validation for Phase D.
- The ten-minute latency run and the A100 benchmark of 100 batches: the A100 reached about 18 updates/s before compilation, then its host failed. The RTX 4090 replaced it.
- The complete local test suite passed (427 tests) before the last Stage 8 runner and NOD fixes. After them only the 17 Stage 8 tests were rerun; they pass.
