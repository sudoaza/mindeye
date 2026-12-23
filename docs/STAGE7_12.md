# Stage 7.12: Training Data Recovery

## Summary

- **The retraining gate failed, narrowly.** The best strict policy is 100-400 ms windows plus never-reserved images (`P2+unused`). It raises frozen-UBM cosine by 19.1% but pairwise ID by only 1.8 points; the gate needed 2. `dev_calib` agrees: +18.4% and +1.7 points. No retraining was started.
- **More trials help, shorter windows hurt.** On the same trials, cutting 0-500 ms to 100-400, 100-300 and 100-250 ms costs 1.1, 3.4 and 4.9 points. The extra trials win that back, but the net gain is small.
- **Raw EEG gains far more than UBM.** Its pairwise ID rises from 55.2% to 69.3% with 4.3 times the trials (`P3+unused`). That nearly matches frozen UBM on the same windows (69.5%).
- **Sharing raw samples did not inflate scores.** The relaxed diagnostic `P5` gains 1.6 points on evaluation trials that share samples with training and 1.7 on those that do not.
- **2,125 training images were never used.** They were not reserved, only lacking a clean window in sub-01. They add 23% more images without touching any evaluation split.

### Problems and limits

1. **Zero shared samples is not full independence.** UBM preprocessing filters the whole recording in both directions: 1.4% of the filter energy comes from more than 100 ms away and 0.07% from more than 1 s. This already applied to the old rule.
2. **The neighbourhood test failed on pairwise ID.** With training windows within 1 s of 286 test images removed, `P2+unused` gains 17.6% cosine but only 1.1 points over the equally guarded reference. The guard also removes 13% of its trials. Its score falls equally on all images (-1.1 points), so lost data explains this better than leakage does, but the test cannot separate the two.
3. **The ridge-strength grid is coarse** (half decades). `P2+unused` selected a different step than the reference, which may move pairwise ID by an unmeasured amount.
4. **The adapted-encoder comparison is biased.** That encoder was trained on 0-500 ms windows of the same images, so it says little about retraining on short windows.
5. **`dev_calib` was also used for confirmation in earlier stages.** It is independent of the choice made here, but not untouched.
6. **The raw-EEG and `P5` results are exploratory.** Neither was a gate candidate, and neither was scored on `dev_calib`.

## 7.12A: Source data

| Question | Finding |
|---|---|
| Continuous recordings | sub-01 and sub-02 are on the volume. The other 140 files (30.4 GB) were downloaded from NEMAR `nm000232` and checked by SHA-256; they were kept on scratch disk only |
| Structure | 20 recordings per subject, 1000 Hz, 67,200 presentations including 360 catch trials |
| Timing | Onsets about 199-201 ms apart (minimum 197), stimulus on for 100 ms |
| Identity of a sample | Recording ID plus sample index; all overlaps are counted in source samples |
| Preprocessing | Notch, 0.1-75 Hz band-pass, resampling to 200 Hz and robust scaling, all on the whole recording before windowing |
| Block isolation | Not practical in general: each image appears in about 3.6 different recordings. One exception: sub-01 `ses-04/run-05` shows only `dev_eval` and sealed images |
| Re-extraction | 4,235 spot-checked windows match the existing cache exactly |

## 7.12B: Retention

Counts cover nine subjects before EEG quality checks. "Today" is the 83,211 `train_fit` trials used so far. Repetitions are the share of subject-image pairs with 1 / 2 / 3 / 4 trials.

| Policy | Trials | x today | With unused images | Trials per subject | Repetitions 1 / 2 / 3 / 4 (%) |
|---|---|---|---|---|---|
| P0: 0-500 ms, current | 83,211 | 1.00 | 101,178 | 8,751-11,927 | 61 / 31 / 7 / 1 |
| P1: 0-500 ms, exact | 86,948 | 1.04 | 105,821 | 9,219-11,974 | 59 / 32 / 8 / 1 |
| P2: 100-400 ms, exact | 165,256 | 1.99 | 202,496 | 18,009-20,508 | 27 / 40 / 27 / 7 |
| P3: 100-300 ms, exact | 281,442 | 3.38 | 346,546 | 30,562-32,107 | 1 / 10 / 36 / 51 |
| P4: 100-250 ms, exact | 332,757 | 4.00 | 409,961 | 36,943-36,985 | 0 / 0 / 0 / 96 |
| P5: 0-500 ms, onset only (diagnostic) | 152,517 | 1.83 | 186,461 | 16,504-19,699 | 31 / 40 / 23 / 5 |
| P6a: 0-500 ms, release unsealed `dev_eval` (simulated) | 179,770 | 2.16 | 214,300 | 19,822-20,092 | 33 / 40 / 22 / 5 |
| P6b: 100-300 ms, same release (simulated) | 363,890 | 4.37 | 433,713 | 39,906-40,625 | 0 / 5 / 28 / 65 |

- P0 and P1 are the same rule. P1 also counts trials that failed quality checks or came from the held-out run.
- P0-P4 share no raw samples with same-length windows of any evaluation split. Under P5, 20,528 training windows share samples with `dev_select` windows and none do with sealed ones.
- P2-P4 are only disjoint if evaluation uses the same short window. Many of their windows overlap reserved **0-500 ms** windows (P4: 45,802 for `dev_select`).
- Images seen just before or after a reserved image, and per-split overlap counts, are in `retention.json`.
- P6 is a count only. No reserved image was released.

## 7.12C: Window length against amount of data

Single trial, `dev_select`, mean over nine subjects. Matched means the same 66,641 trials as the reference, re-windowed. Samples outside a window are set to zero; nothing is stretched. Trial counts are lower than in 7.12B because `alpha_select` and `scale_calib` images are held out and bad windows are dropped.

| Condition | Fit trials | Frozen UBM cosine | Frozen UBM pairwise | Raw EEG cosine | Raw EEG pairwise |
|---|---|---|---|---|---|
| P0 (reference) | 66,641 | 0.0594 | 68.4 | 0.0160 | 55.2 |
| P0 + unused | 84,608 | 0.0626 | 68.8 | 0.0228 | 57.5 |
| P2 matched | 66,641 | 0.0556 | 67.3 | 0.0212 | 57.1 |
| P2 all | 131,973 | 0.0662 | 68.9 | 0.0373 | 62.1 |
| **P2 + unused** | 169,058 | **0.0708** | **70.2** | 0.0480 | 65.1 |
| P3 matched | 66,641 | 0.0491 | 65.0 | 0.0206 | 57.0 |
| P3 all | 224,615 | 0.0679 | 69.2 | 0.0596 | 68.0 |
| P3 + unused | 289,451 | 0.0700 | 69.5 | **0.0654** | **69.3** |
| P4 matched | 66,641 | 0.0440 | 63.5 | 0.0197 | 56.5 |
| P4 all | 265,508 | 0.0616 | 67.4 | 0.0597 | 67.4 |
| P4 + unused | 342,401 | 0.0634 | 67.5 | 0.0653 | 68.7 |
| P5 all (diagnostic) | 121,804 | 0.0692 | 70.0 | 0.0311 | 60.6 |
| P5 + unused (diagnostic) | 155,598 | 0.0739 | 71.2 | not run | not run |

![Recovery](assets/stage7_12/recovery.png)

- The reference reproduces Stage 7.11 (0.0594 / 68.4% and 0.0160 / 55.2%).
- Frozen UBM prefers long windows. It was pretrained on longer signals, and masking most of its input may be part of the cost.
- Raw EEG improves with shorter windows on matched trials, probably because fewer input features are easier to fit.
- For `P2+unused`, going from half to all trials still adds 21% cosine (0.0584 to 0.0708), so the curve has not levelled off.
- Adapted UBM L12: `P2+unused` against P0 is +0.0029 cosine [0.0016, 0.0041] and -0.5 points pairwise [-0.9, -0.1].

## 7.12D: Does relaxed isolation inflate scores?

P5 against P0, frozen UBM, `dev_select`:

| Evaluation trials | Trials | Cosine gain | Pairwise gain (points) |
|---|---|---|---|
| Share samples with P5 training windows | 15,348 | +0.0097 [0.0090, 0.0104] | +1.6 [1.4, 1.8] |
| Share none | 26,158 | +0.0100 [0.0094, 0.0106] | +1.7 [1.5, 1.8] |
| 286 images, training windows within 1 s removed from both | n/a | +0.0089 [0.0074, 0.0105] | +1.6 [1.1, 2.1] |

Raw EEG shows the same: +5.1 points shared, +5.2 not shared. The P5 gain therefore comes from having more 500 ms trials, not from shared samples. P5 remains a diagnostic.

## 7.12E: Gate

The criteria were committed in `bd67bae`, before any scoring. Later commits changed extraction speed, handling of a recording without trainable images, and smoke-test size. Candidate chosen on `dev_select`: `P2+unused`.

| Check | Needed | `dev_select` | `dev_calib` | Neighbourhood, guarded |
|---|---|---|---|---|
| Shared evaluation samples | 0 | 0 | 0 | 0 |
| Relative cosine gain | 10% | 19.1% | 18.4% | 17.6% |
| Pairwise gain (points) | 2.0 | **1.8** [1.4, 2.2] | **1.7** [1.3, 2.1] | **1.1** [0.2, 2.0] |
| Subjects improved | 8 of 9 | 9 | 9 | not required (7) |
| Result | | Fail | Fail | Fail |

**Best strict tradeoff:** `P2+unused`, with 2.5 times the fit trials, +19% cosine and +1.8 points.

## What this suggests next

These need a decision and were not started.

1. **P6a looks like the strongest strict option.** It keeps the full 500 ms window and gives 214,300 trials with unused images, more than `P5+unused` (186,461), which gained 24% cosine and 2.8 points. This is a projection. It requires permanently releasing 1,953 unsealed `dev_eval` images.
2. **A model trained directly on short EEG windows** deserves a test, given the raw-EEG result.
3. **The unused images can be added under any policy.** On their own they give +5.4% cosine and +0.4 points.

## Reproduction

```bash
python scripts/run_stage7_12.py --phases inventory windows fit plot
```

`windows` needs the continuous BDFs of all nine subjects, on the volume or under `<scratch>/nm000232`. The extracted windows (4.9 GB) and downloaded BDFs were not kept because the 200 GB volume is full. Compute: one NVIDIA L4 at $0.69/hr for about 107 minutes, about $1.24, terminated. No sealed data was opened, no images were generated and no network was trained.
