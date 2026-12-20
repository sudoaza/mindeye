# Stage 7.3 — Bottleneck attribution, all-repetition mapper, and dev_select hparam checks

**Hardware and thread config (7.3b and 7.3c, and the 7.3a A100 rerun):** NVIDIA A100-SXM4-80GB
(RunPod `EUR-IS-1`, volume `jbezk2z5k3`), AMD EPYC 7713 @ ~1.5 GHz, container CPU quota 13.6 cores on a
128-core host. Thread config `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=8`, `MKL_NUM_THREADS=8`, enforced at
startup by `scripts/run_stage7_3.py`. All sealed, dev_calib, and dev_select numbers below come from one
guarded A100 process (7.3a at 17:54 UTC per the saved report; 7.3b and 7.3c in the same run's artifacts).

Footnote on provenance: the RTX-era 7.3a report (commit `53b3390`, `docs/assets/stage7_3/73a_bottleneck.json`)
is kept for comparison only. Its numbers differ from the A100 rerun by ≤0.2 pt (e.g. GT L12 decomposition
at s=0.20: 98.65% RTX vs 98.61% A100). Stage 7.3c's LoRA 1.0× arm is reused from Stage 7.2 (`reused_from_stage7_2: true`),
not rerun. Every other 7.3 row is A100.

Companion reports: [STAGE7_3_bottleneck.md](STAGE7_3_bottleneck.md) (7.3a attribution write-up, RTX-era)
and [STAGE7_4D.md](STAGE7_4D.md) (direct-L12 pre-registration and, once run, its results).

## 1. Summary

- **7.3a (bottleneck):** the frozen decoder is not the bottleneck. GT L12 through the frozen decoder gives
  100.00% ConvNeXt 2-way on dev_calib-128, and GT L12 recomposed from global + 4×4 spatial gives 98.61% at
  s=0.20. The L06 → L12 linear bridge is the bottleneck. Even with an oracle ridge (GT L06 input, unscaled),
  ConvNeXt 2-way is 89.81%. The 7.2 ridge with locked scales gives 74.11% from GT L06 and 58.63% from predicted L06 (first trial).
- **7.3b (all-repetition mapper on sealed_512):** **not adopted.** Under the pre-registered rule, the
  first-trial ConvNeXt gain is +0.017 pt, paired 95% CI [−0.207, +0.224] pt. The conclusion is that the
  QC-retained repetition count is the binding constraint, not the mapper fit.
- **7.3c (dev_select hparams):** the learnable contrastive temperature is **not adopted** (negative on all
  three metrics). A LoRA LR of 2.0× clears the implemented native-cosine threshold on a single seed. It is
  **not adopted** for 7.4D, which stays on the pre-registered 7.2 LR (1e-4). It stays open for multi-seed confirmation.

## 2. Stage 7.3a — bottleneck attribution (A100 rerun, dev_calib-128, sub-01)

Cohort label: `dev_calib` (128-image diagnostic subset, digest `d4c9e899…`, zero overlap with verify_512 or sealed_512).
Decoded ConvNeXt 2-way at strength 0.00 and 0.20, pixel residual r at 0.20.

| # | Pipeline | c2w s=0.00 | c2w s=0.20 | pix r (s=0.20) | RTX-era s=0.20 |
|---|---|---|---|---|---|
| 1 | GT L12 exact → frozen RAE/DiT | 100.00 | 100.00 | 0.849 | 100.00 |
| 2 | GT L12 recomposed (global + 4×4 spatial, scales 1/1) | 68.67 | **98.61** | 0.603 | 98.65 |
| 3 | GT L06 → oracle GT ridge (unscaled) | 56.24 | 89.81 | 0.384 | 89.75 |
| 4 | GT L06 → 7.2 ridge (unscaled) | 51.73 | 57.65 | 0.189 | — |
| 5 | GT L06 → 7.2 ridge (locked scale g=5.69, s=12.08) | 56.35 | 74.11 | 0.302 | 74.22 |
| 6 | predicted L06 (first trial) → 7.2 ridge (locked) | 52.90 | 58.63 | 0.159 | 58.74 |
| 7 | predicted L06 (avg reps) → 7.2 ridge (locked) | 51.05 | 58.38 | 0.169 | — |

Latent diagnostics (A100): predicted L06 (first trial, 9 subjects, 1,144 dev_calib images) vs GT centered
cosine **0.2228**; the 7.2 clean-input mapper L12 global vs GT centered cosine on dev_calib is **0.1931**
(the artifact does not record its subject/image count separately).

Reading: rows 1–2 show the decoder and the decomposition are close to lossless. Rows 3 → 5 show that the
linear L06 → L12 bridge, not the decoder, removes most of the signal.

## 3. Stage 7.3b — all-repetition mapper vs first-trial mapper (sealed_512)

Cohort label: `sealed_512` (n = 512, digest `37df3f0a2f50`, verified disjoint from verify_512 digest `ba3082a4c332`).
Evaluated **once**. Train-macro over the 9 training subjects; transfer subject sub-10 reported separately.
Paired stimulus-clustered 95% bootstrap CIs.

### 3.1 Mapper fit coverage (mapper_holdout, 1830 unique images)

| Mapper | Observations | Effective n | Mean reps / subject-image | Alphas (global / spatial) |
|---|---|---|---|---|
| `mapper_first_trial` (7.2 locked) | 11,198 | 10,459.9 | 1.00 | 100 / 10 |
| `mapper_all_reps` | 16,570 | 14,884.5 | **1.48** | 100 / 100 |

Repetition histogram for all-reps: {1: 6,765; 2: 3,576; 3: 775; 4: 82}. Per-subject counts are in
`docs/assets/stage7_3/73b_sealed_eval_a100.json` (`mapper_*_coverage.per_subject_coverage`).
The mapper_holdout union has 1,830 unique images.

### 3.2 Results (ConvNeXt 2-way, train-macro, locked strength 0.20)

| Regime | Cohort | c2w | pix r | SSIM |
|---|---|---|---|---|
| Oracle GT L12 → RAE (s=0) | sealed_512 | 100.00 | 0.893 | 0.592 |
| Ridge single trial (locked) | sealed_512 | 50.54 | 0.007 | 0.146 |
| `mapper_first_trial`, first, locked (7.2) | sealed_512 | **56.67** | 0.134 | 0.214 |
| `mapper_first_trial`, first, s=0 | sealed_512 | 52.05 | 0.158 | 0.279 |
| `mapper_first_trial`, first, shuffled | sealed_512 | 50.48 | −0.006 | 0.171 |
| `mapper_first_trial`, avg, locked | sealed_512 | 58.27 | 0.170 | 0.217 |
| `mapper_all_reps`, first, locked | sealed_512 | **56.69** | 0.135 | 0.215 |
| `mapper_all_reps`, first, s=0 | sealed_512 | 52.10 | 0.158 | 0.280 |
| `mapper_all_reps`, first, shuffled | sealed_512 | 50.44 | −0.006 | 0.171 |
| `mapper_all_reps`, avg, locked | sealed_512 | 58.35 | 0.168 | 0.216 |

Paired 95% CIs (ConvNeXt 2-way, 9 subjects, stimulus-clustered):

| Contrast | Δ (pt, macro difference) | 95% CI (pt) |
|---|---|---|
| all-reps − first-trial, first, locked | +0.02 | [−0.21, +0.22] |
| all-reps − first-trial, avg, locked | +0.08 | [−0.11, +0.29] |
| all-reps − first-trial, first, s=0 | +0.05 | [−0.13, +0.22] |
| first-trial, first, locked − shuffled | +6.19 | [+5.34, +7.02] |
| first-trial, first, locked − ridge single | +6.13 | [+5.21, +7.04] |
| all-reps, first, locked − shuffled | +6.25 | [+5.39, +7.11] |

The Δ column is the difference of train-macro point estimates. The CI column is the stimulus-clustered
paired bootstrap, so it is not centred on Δ in general. The first-trial vs all-reps CI is the rule's
input and is quoted at full precision in the adoption JSON.

Generalization check: the 7.2 locked sealed c2w (56.67%) matches the verify_512 value (56.90%) within
0.23 pt, so the flag (≤52%) does not fire.

### 3.3 Adoption decision (pre-registered rule)

Rule: adopt `mapper_all_reps` only if the ConvNeXt first-trial locked gain is **> 0.5 pt**, its paired CI excludes 0,
and pixel residual and SSIM drops are each ≤ 0.01. If the gain is ≤ 0.5 pt, the conclusion is that the
QC-retained repetition count is the binding constraint.

**Result: not adopted.** Gain +0.017 pt (CI [−0.207, +0.224]). Conclusion:
**the QC-retained repetition count is the binding constraint.** The extra repetitions (1.48 mean per
subject-image) do not improve the mapper's generalization on sealed_512.

**Correction (disclosure).** The in-run log for this process printed `adopt=True`. The adoption function
at the time adopted on any positive first-trial gain, which is not the pre-registered rule. It was fixed in
commit `7b7ab27` with regression tests, and the decision was recomputed offline from the saved summaries with
the corrected rule. Output: `docs/assets/stage7_3/73b_adoption_recomputed.json`. The sealed numbers are unaffected.

## 4. Stage 7.3c — dev_select hparam checks (dev_select only)

Cohort label: `dev_select` only. `verify_512` and `sealed_512` were not touched.
Baseline = Stage 7.2 locked (fixed temperature, LoRA LR 1e-4), 1.0× arm reused from Stage 7.2.

| Arm | reg single 2-way | reg single native cos | reg avg 2-way | CLIP ViT-H single 2-way | Selected |
|---|---|---|---|---|---|
| Baseline (7.2, fixed temp, LoRA 1e-4) | 80.42 | 0.2278 | 89.29 | 78.53 | C2 ep9 |
| Learnable temperature (init 0.07) | 79.65 | 0.2191 | 87.97 | 74.33 | C1 ep4 |
| LoRA LR 0.5× (5e-5) | 80.38 | 0.2277 | 88.98 | 78.35 | C2 ep5 |
| LoRA LR 2.0× (2e-4) | 80.64 | 0.2316 | 89.01 | 78.50 | C2 ep4 |

Decisions as implemented:

- **Learnable temperature: not adopted.** Δ reg 2-way −0.77 pt, Δ native cos −0.0087, Δ CLIP ViT-H −4.20 pt.
- **LoRA LR: best arm 2.0× (native cos +0.0038, reg 2-way +0.22 pt).** The implemented rule
  (native cos > 0.003 or 2-way > 0.005) flags it. Single seed, and the gain is below typical seed noise.
  **Not adopted for 7.4D.** 7.4D stays on the pre-registered 7.2 LR. Confirming 2.0× needs a multi-seed dev_select
  run, which is a separate decision.
- Ridge alpha audit: `docs/assets/stage7_3/73c_ridge_alpha_audit.json` (no boundary saturation).

## 5. Decisions and handoff

| Question | Decision |
|---|---|
| Is the frozen decoder the bottleneck? | No (7.3a rows 1–2). |
| Is the L06 → L12 linear bridge the bottleneck? | Yes (7.3a rows 3–5). Motivates 7.4D. |
| Adopt all-repetition mapper (7.3b)? | No. Binding constraint is QC-retained repetition count. |
| Adopt learnable temperature (7.3c)? | No. |
| Adopt LoRA LR 2.0× (7.3c)? | Not for 7.4D. Open for multi-seed confirmation. |
| Stage 7.4D Option A (direct L12, no mapper) | Ran on sealed_512. **Not adopted** (ConvNeXt first locked −1.45 pt vs 7.2, CI [−2.06, −0.84]). See [STAGE7_4D.md](STAGE7_4D.md) §9. |

Assets: `docs/assets/stage7_3/73a_bottleneck_a100.json`, `73b_sealed_eval_a100.json`,
`73c_hparam_dev_select_a100.json`, `73b_adoption_recomputed.json`, `73c_ridge_alpha_audit.json`,
`sealed_512_manifest.json`, `73a_bottleneck.json` (RTX-era, comparison only).
