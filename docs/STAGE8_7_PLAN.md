# INMORTAL 8.7 — Can a live EEG stream improve its own reconstruction?

Developer specification · 26 December 2026 · Mind Eye · base [sudoaza/mindeye at bdb861b](https://github.com/sudoaza/mindeye/tree/bdb861b522a6458e605cc5f5ff5b24eb968189bc) · branch `dev/ubm-minimal`

## 0. Run contract

**Build and train the three-level loop.** Every 100 ms, update UBM from current EEG, previous UBM and previous DINO. Update DINO from current UBM, previous DINO and the last generated image latent. Update the image from current DINO and the previous generated latent. Current information moves up in one pass. Every downward edge has at least one tick of delay.

**The question is whether history contributes information at a fixed deadline.** A stable picture can be a stale picture. Require an improvement over the best causal averaging or holding policy with the same observations. Check that the model follows a new stimulus, releases the old one and survives bad history. Keep direct predictions visible at every level.

The experiment separates three effects. A late prediction can beat the current frame by remembering the peak response. It can beat a held peak by incorporating new evidence. It can beat a matched deterministic recurrent network when the conditional diffusion recipe adds further value.

| Order | Required work | Exit artifact |
|---|---|---|
| A | Restore, fix replay and scoring, measure repeats and incremental information | Verified parents, clean manifests, repeat and overlap tables |
| B | Strengthen the eight-person THINGS direct model, isolate query count and data scale | Locked THINGS direct model T |
| C | Adapt T on NOD sub-01, then add sub-02 | Locked NOD direct model N, early and late curves |
| D | Run actual streams, simple averaging, holding and history baselines | Locked simple comparator per dataset |
| E | Learn reliability, change and adaptive fusion, test deterministic recurrent corrections | Frozen deterministic challengers |
| F | Train UBM and DINO conditional diffusion, then add genuine generated feedback and image persistence | Fully coupled rollout and edge ablations |
| G | Jointly adapt supported paths, measure latency, lock one candidate | Decision manifest before development scoring |
| H | Paired feature, image, transition and blind evaluation | Decision, reproducible checkpoints, limitations |

Do A–H as one program. The locked default deployment is R0 until reviewed. With no passing challenger the research output is the simplest passing path or T/N direct plus its diagnostic comparisons. Use a short seed-33 run through the entire loop on inner data before scaling expensive comparisons. A weak early ablation does not cancel the full-loop pilot. A proven data leak, invalid parent, nonfinite training or failed parity blocks dependent claims until fixed. If a level fails, finish its diagnostic and bypass it in the candidate. Keep one coherent checkpoint per candidate.

**Status at entry.** R0 remains the reference for images. The eight-participant Stage 8.6 finalist, called E86 below, is the research parent. It gained 1.51 percentage points in off-center feature identification and 1.32 in rendered ConvNeXt identification. The aligned and luminance lower bounds missed their margins. Off-center SSIM fell by 0.010. The earlier 4.5-point repeat gain has not been established for within-person continuous viewing. No result here establishes recognizable objects.

**Protect the work.** The proposed defaults are in `INMORTAL-Stage-8.7.json`. The JSON supplies initial values for the new runner. This document governs phase order, masks, conditional branches and decisions. Reject disagreements before launch and record all resolved values. Put this complete document in `docs/STAGE8_7_PLAN.md` and the accompanying JSON in `configs/stage8_7.json` before starting. Commit their hashes and a stage ledger. On every restart read the plan, resolved config and ledger. Each row records phase, parent and data digests, code SHA, seed, last safe cursor, artifacts and checksums, cost, result, deviation and next command. Keep the original plan. Record amendments with timing relative to any evaluation access. No automatic release of identities, irreversible deletion, storage expansion, or production switch.

## 1. A — Restore and repair before training

### 1.1 Preflight

- Pin base commit `bdb861b522a6458e605cc5f5ff5b24eb968189bc`. Record working-tree changes and dependency versions. Stage only owned files. Use the existing pod workflow for full tests and tmux for long runs.
- Locate `eight_s33_b3_continued_b4.pt` recursively under `outputs/stage8_6/` on the developer machine. SHA-256 must equal `66d5ccf51ee46665b1d3daa740855c9b5e3b38bcbacbfb1a1d95d06be1f1dcd8`. Verify the 8.6 split digest `967a78180a0884224d212127fb532bf4bbc04057b2e916e6ef936c8f70639ca3` and frozen dependencies against `docs/assets/stage8_6/decision_manifest.json`. Preserve R0, E86, row scores, transforms, render seeds and the private blind materials in separate access scopes.
- Make two durable, verified copies of irreplaceable artifacts including the original. Test an actual reload. Inventory available space before allocation. The 260 GB volume was full. Stream compact shards on scratch, copy out and verify each completed unit, reserve room for two checkpoints plus the largest in-flight shard and 20% slack. Keep a proposed cleanup inventory separate. Never rely on pod-local-only final weights. No automatic deletion of `stage8_6_smoke` or `stage8_6/scaling`.
- If E86 is missing, continue A and rebuild B from C + S0 using the matched recipe. Mark the result E86-rebuild with its own digest. Never claim reproduction of an unavailable checkpoint. If NOD caches are missing, rebuild only permitted runs from authorized recordings.
- Use Stage 8.4 C ×10 seed 33 epoch 7 and S0 with its original A pool and folded ridge for R0. Restore E86 `best.student`, `best.lora` and `best.affine` with strict key and subject-map checks. Start **fresh AdamW** for all legacy forks. Check exact input equality and maximum FP32 output difference ≤1e−5 on fixed fit rows for global, native field and composed latent. Use identical batches, dropout off and fixed noise. Confirm paired renders under the same kernel precision. Record tolerances and scores before any adaptation.

### 1.2 Required patches at the base revision

| Source | Change and regression test |
|---|---|
| `scripts/run_stage8_6.py` lines 601–609 and 724–733 | The best model can be paired with the last optimizer state. Save complete best and latest snapshots separately. Force a best epoch earlier than the last and reproduce the next update from each. |
| `scripts/run_stage8_6.py` lines 843–864 and CLI dispatch | Build immutable subject/role manifests. Audit physical overlap for sub-04 through 09 as well as 01/02. A second widening must be idempotent or fail. Combined and separate CLI invocations must have identical row digests. The review did not establish leakage in the final held-out result. |
| `scripts/stage8_6_held.py` lines 328–410 and `src/mindseye/stage8_stream.py` | Implement a recording-clock iterator. Legacy replay computes selected ticks only. Legacy sequence defaults can use 250 ms, restart the phase and drop unsupervised chunks. Compare batch, irregular chunks and single-sample streaming to the same chronological reference. |
| `src/mindseye/stage8_inmortal.py` | Split all edge switches. Replace reset-by-multiplication with indexed reset or `where`, including cached states and masks. Mask invalid history after projection and positional addition. Avoid softmax over all-masked keys. Reapply the electrode mask after every residual. |
| `src/mindseye/stage8_readout.py` and all target consumers | Gather legal, finite rows before arithmetic, normalization, loss and statistics. Repeated identities share one positive column. Test protected NaNs, empty supervision, duplicated positives across devices, missing electrodes, tied scores and nonfinite gradients. A NaN in a required valid target is an error. |
| `src/mindseye/stage8_6_training.py` and eval entry points | Clip and monitor groups separately. Force eval on UBM, LoRA, affine, heads, recurrence, DiT and RAE. Assert no active dropout. Repeat a fixed-seed forward before scoring. Frozen modules stay in eval even when the parent calls train. |
| `scripts/stage8_6_held.py` lines 217–219, 275–316 | Average hard distractor metrics by image, report diversity across all seeds and timings, and rebuild the blind design in H. Preserve the legacy readout alongside the corrected one. |

Atomic checkpoint contents include model, frozen hashes, optimizer, group counters, scheduler, loss weights, scaler if used, RNG for Python/NumPy/CPU/CUDA, sampler, clock phase, stream cursor, detached states and their validity, preprocessing state or replay start, metrics, selection history and resolved config hash. Save only after completed optimizer steps. Flush, checksum and rename atomically. Restore by parameter name and shape. A restart may replay a deterministic prefix from the last safe boundary. It must not repeat optimizer steps, silently thaw a frozen group or skip a tick.

### 1.3 Recompute the evidence for repetition

The old probe in `scripts/run_stage8_6.py` lines 426–435 grouped by image, compared with the first row and used C. Recompute C and E86 at 510 ms. Deduplicate by dataset, person, recording, onset and image. Use only one timing per presentation.

1. For k = 2 and 4, pool distinct presentations of the **same image and person**. Separate same-run and cross-run repeats. Compare the score of the mean native prediction with the mean of the k single scores on exactly those k rows. Report raw EEG averaging at the same onset alignment separately.
2. Repeat across **different participants**, and separately across **ticks of one presentation**. Keep the gallery, target set, centering and sampling fixed per comparison. Use all combinations up to 100 per group, otherwise 100 seeded draws, then weight each image once. Report eligible counts and unavailable cells.
3. For each tick lag report fresh samples, residual correlation after subtracting the image mean where identifiable, and the paired gain of adding the latest tick to the same prefix. On NOD compare early, early plus late, and early carried to the late deadline. Compare the 100 ms stream with a 500 ms stride on common deadlines. Never count five overlapping windows as five trials.

## 2. Dataset and clock contract

### THINGS-EEG2

- Use sub-01, 02, 04, 05, 06, 07, 08 and 09 only. Keep 03 and 10 closed. Use the existing training recordings and allowlisted `train_fit` and `unused` IDs after independent role checks. Preserve the 8.6 inner selection and calibration identities globally. Preserve the four held recordings of 01/02 and the 1,136-image development gallery. Keep `dev_calib`, all `dev_eval` and all sealed pools closed. No P6a.
- Build a new inventory across all eight **before** filtering to 01/02 IDs. Expand only with eligible training identities and repetitions. Report the delta over the 8,235-ID pool and why images were lost. A gain of zero legal IDs is a valid result. If extra participants have no independent development recordings, report their inner metrics only. Audit exposure to ancestors before claiming any fresh set.
- For direct training draw one of 460, 485, 510, 535, 560 ms with probabilities .15, .15, .40, .15, .15. For streaming labels match the nearest onset to end minus 510 ms, ties to the earlier onset, and supervise only within ±50 ms. Unmatched valid ticks still update all enabled states. Report ±100 ms as a secondary evaluation. Use actual onset logs, including dropped frames or irregular intervals.
- Preserve exact 510, 470, 495, 525 and 550 ms and stress 435/585 ms panels. For a recurrent output at a specific endpoint, replay its recording from the proper boundary on the matching phase and then select the tick. Use the same 5 ms rounding as the parent. Call these timings **off-center** because recurrent training can expose them.

### NOD

- Test on sub-01 first. Add sub-02 from the same frozen T in a second fork with both participants. Exclude sub-02 global run 21. For each subject use global runs 1–6, 11–22 for development of the model. Hold out 6 and 22 for inner selection and 5 for calibration. Fit on the rest. Reused outer development runs are 7, 10, 23 and 26. Leave 8, 9, 24, 25, 27–32 and all sub-03 closed.
- Partition identities globally across permitted subjects with precedence outer > inner > calibration > fit. Purge lower-priority occurrences and their EEG support. Use an allowlisted metadata-only split manifest for conflicts before the sub-01 run. Make `split_images` and target loading subject- and fold-aware. Never silently attach another subject or let later assignments overwrite a protected role.
- Check recording and event alignment, units, channel order, physical reference, gaps and onset intervals against `src/mindseye/stage8_nod.py`. Keep the existing causal path from 500 Hz samples held twice on the 1 kHz event clock, Fz rereference and fixed mapping to 56 measured plus seven interpolated channels, then causal 200 Hz output. Keep interpolation flags separate from true missing channels. Fit new NOD affine rows on fit EEG only. Names must be dataset-qualified.
- Images last 800 ms, with 1.3–1.7 s between onsets. Use [375,900] ms as the delayed active interval. Early is [375,625), late is [625,900]. Normalize loss across all eligible ticks per presentation. The fixed primary pair is the nearest legal tick to 510 and 810 ms, tolerance 50 ms, earlier tick on ties. Require both for the paired panel. Also report 710 ms, all early/late bins and the fraction with valid history.
- Keep fixation ticks running. Measure lingering identity at ages >900 ms up to **strictly before the actual next onset**. Track post-onset carryover separately up to the new 375 ms threshold. The old `OBSERVE` rule can label that interval as the previous image. Do not penalize a physiologically delayed response as an instant switch failure. Never inject onset, fixation or event resets into the network.

### Stream construction and isolation

At 200 Hz use all 63 channels and a 100-sample half-open window ending at t. Advance by 20 samples. The 80 shared samples are still the same measurements. Keep the prior causal filter and trailing 60 s median/IQR with the existing minimum 10 s history. Pin the phase to the recording clock on the 1 kHz timeline. Use integer sample indices, round once, and log source and emitted times. Train with a deterministic permutation of the 20 phases 0, 5, …, 95 ms per recording over epochs. For inner validation use 0, 20, 40, 60, 80 ms. For final feature replay use all 20.

1. Form a sorted union of forbidden response intervals, expanding outward to sample boundaries. Retain the audited THINGS 500 ms response rule and at least 900 ms for excluded NOD presentations. Respect longer existing protections. Remove all shared raw window support between fit, calibration and validation, including every phase, teacher window, augmentation, warmup and history. Treat the state as depending on the entire prefix since reset. For mixed-role recordings allocate whole disjoint context intervals before cutting windows. Reject ambiguous spans. Prove the intersection is empty per recording.
2. Count the causal filter and running scaler separately. Legacy caches may carry statistical influence across cuts. For strict independence use disjoint recordings or reconstruct isolated preprocessing with reset and sufficient legal history. Keep a legacy-cache reproduction panel with the inherited caveat. If strict preprocessing eliminates the cohort, report the counts and restrict the independence claim. Never substitute future samples or fit normalization on a whole evaluation recording.
3. Reset all states at recording, subject, split or phase changes, forbidden boundaries, actual gaps, rejected quality windows or stream discontinuities. After bad samples require a full clean window. Do not reset at a label, image change, chunk boundary or missing target. Keep the clock running through fixation. Track cold start, 1–2 and ≥3 prior valid ticks. At truncation detach state while preserving its values.
4. Save a per-tick ledger with legal span, timestamp, quality, fresh-sample count, reset reason, state ages and output keys. Join the event and ID table **outside** forward. Report coverage before scoring. The historic 303 presentations of 261 identities and roughly 312 of 842 usable events per replay phase describe different denominators. Do not force them to match.
5. For a direct versus recurrent comparison use identical legal ticks. Show direct on all rows, direct on common rows and recurrent on common rows. Include cold starts. Do not let a slow model silently drop hard examples. For latency failures also report the actual last displayed result at the deadline.

## 3. B and C — Build strong stateless controls

### B. Train the THINGS parent

The original UBM, its existing LoRA insertion sites/rank and subject mapping stay intact. The direct path is UBM final normalized tokens → subject affine → C attention and projection plus the trainable joint residual, in parallel with the original frozen A pool and spatial ridge path. UBM produces 63 electrode tokens of width 768 at this window size. A singleton temporal patch cannot supply ten temporal views.

| Arm | Start and comparison | Training |
|---|---|---|
| B0 | R0, S1 where available and E86 | Frozen references |
| B1a / B1b | Exact E86 fork on the old pool / expanded legal eight-subject pool | 12 epochs maximum, same number of optimizer updates and same subject schedule. Continue B1b up to 12 additional epochs as a separately reported duration test. |
| B2q1 / B2q8 | Matched Q1 and Q8 from the same pre-8.6 C + S0, identical initial LoRA, data, timings, group unlocks and update limits | Four blocks of 4, 8, 12, 8 epochs. Use the expanded pool. Run seeds 33, 34, 35. |
| B2t | Only if Q8 and Q1 differ by ≥0.5 pp or 0.002 spatial cosine and query rank <1.2 | Repeat one tied attention output in eight slots into the same-width residual. This separates slot width from attention diversity. |

B1 equal-update budget is 12 × ceil(old unique fit IDs / 128). Define sampling globally by identity, rotating eligible subjects then presentations. Keep the remainder and its own gallery. Use a fixed balanced permutation of subjects where eligible. Record actual identities seen, repetitions, updates and exclusions. For the longer comparison complete up to 12 passes over the expanded set. If both pools are identical use one run.

Initialize Q1 from C. For Q8 use C, A, then alternating clones with Gaussian jitter of 0.01 × source query RMS. Copy C attention and projection. Keep A pool frozen. Use per-slot LayerNorm, concatenation → 128, GELU, dropout .10 and zero-initialized global and 15×768 spatial output projections. Copy S0 ridge. Keep the exact 8.6 residual units and assert R0 parity before training. Do not truncate E86 to simulate Q1.

Remeasure attention similarity, centered effective rank of pooled **responses** and attention maps, and output changes on the restored final E86 and B2 models across subjects and timings. `Student.without` only ablates a residual slot. Separately ablate the direct query-0 global projection, its residual contribution, both together, all residuals, and the A-pool spatial bypass. Include a tied-query control as specified above. No forced diversity regularizer. A spatially specialized multi-query redesign is deferred unless these diagnostics show independent evidence.

**Selection.** On the same inner identities use J = Δ off-center global ID in fractions / .02 + Δ off-center spatial cosine / .005, relative to R0. Require aligned global loss ≤.01 and spatial loss ≤.002. Select by average J across trained seeds, prefer the simpler eligible family within .05 J, then the earlier epoch. Use seed 33 as the deployable instance and report all seeds. Keep E86 if no challenger improves its J by .05 with guards. Record whether a claimed advantage came from training data, duration or query count. T is a research model.

### C. Transfer T to sustained viewing

1. Score T zero-shot on NOD inner data. For each new participant match per-feature token moments to the frozen THINGS reference on legal fit EEG, with gain clipped to [.5,2] and offset chosen to match means. Freeze those rows. Retain all THINGS rows in T. Fit NOD-specific target centers and energies on unique NOD fit images. Never recompute held-out statistics.
2. Copy T into an independent NOD fork. Copy its adapter, projection and ridge weights. Epochs 1–4 train projection, ridge and residual adapter. Epochs 5–10 add queries and attention. Epochs 11–16 allow existing LoRA at 1e−6. Freeze the UBM trunk, A pool and affines. Pick the best guarded checkpoint including epoch zero. Train sub-01, then repeat from T on 01+02, balancing subjects. The two-participant model supplies N for the main comparisons. Retain the single-person result separately. Keep N and T separate for this stage. No participant IDs inferred from stimulus timing.
3. Use a single random active tick per presentation for the direct sampler, half from each early/late bin where available. Average the two bin scores equally for inner selection. Break ties with 4×4 cosine, then earlier epoch. For recurrent comparisons also train a stateless control on the exact stream sampler and tick weights. Keep the better direct control by inner late ID subject to ≤1 pp early loss.
4. Report fixed-510 and all-early L12 ID, shuffled and removed EEG, cosine and top-10. The earlier post-hoc 55.3% is context. Recheck the historical 55% objective on the first eligible tick in [375,625) separately from the mean early score. If N has <55% early ID or its paired advantage over shuffled EEG has a nonpositive lower bound, still run the full pilot and report persistence as exploratory. Diagnose timing/centering on fit data. Do not silently substitute L06 or retune on outer scores.

### Representation contract

Use the inherited DINOv2-Base L12 native units. The 8.6 student emits standardized global `[B,768]` and native zero-spatial-mean `[B,16,768]` on a 4×4 grid. Build 16 DINO tokens as one global plus 15 non-DC DCT coefficients. Apply matching mean and scale to the coefficients. Recover native global and field exactly once on exit. The NOD bank stores standardized global plus 15 **coefficients**. Invert its stored transformation before interpreting spatial data. Never reshape that stack as patches.

Use one explicit invertible domain mapping on native tokens for NOD. Subtract the NOD fit mean and add the THINGS fit mean before the frozen THINGS standardization, with spread ratio 1 in the main arm. Undo that shift before scoring in native NOD units or composing the latent. For a previously transformed bank first reverse the stored transform. Verify against direct encoding of 32 permitted fit images, including DCT signs, ordering, centering, spatial zero mean and variance. Require cosine ≥.999 for native global and coarse coefficients versus fresh features, or rebuild the permitted bank before proceeding. Full 16×16 targets require re-encoding permitted images. Pooling after interpolation is not an identity test.

## 4. D — The cheapest ways history could help

Run the following on cached **chronological predictions** from T and N in eval mode. Compute in centered native global and spatial units separately. Freeze one winner per dataset using inner data. Every causal policy sees only ticks available by the same deadline.

| Policy | Exact rule |
|---|---|
| Direct | Current tick only |
| Last / mean | Previous tick alone, or simple mean of the last 2, 3 or 5 continuous predictions including current |
| EMA | Output (1−w) current + w previous output. Search w in {.25, .50, .75} separately for global and spatial, initialize from first valid tick |
| Five-tap causal filter | Nonnegative weights summing to one over current and four previous predictions. Fit separate global and spatial logits from zeros with Adam at .02 for 200 fit-only updates on the task loss. Renormalize valid taps. |
| Frozen early prediction | Hold the tick nearest 510 ms until 810 ms on the paired NOD panel. This diagnostic uses known onset and is excluded from deployable model selection. |
| Overlap checks | Freeze or replace the newest 20 samples with fit-matched noise on a copy of the current window while holding history fixed. Also compare true history with history recomputed from only the shared 80 samples, padding unavailable past from independent fit data. Label both as interventions. |

Use inner late ID on NOD, nearest-tick ID on THINGS, then lower switch errors and shorter memory. Require ≤1 pp early/aligned loss. Include direct as fallback. Report the **net gain from later EEG** separately from the value of keeping an earlier, higher-quality estimate. A win over late direct alone is insufficient to establish accumulation.

## 5. E and F — The INMORTAL network

### 5.1 One tick, without teacher forcing

```python
# x contains the last 100 samples. Only the last 20 are new on a normal tick.
# prev is an immutable snapshot. The scoring table is outside step().
u0 = subject_affine(ubm_lora(x))                # [B,63,768] after affine
raw = patch_encoder(x, channel_mask)           # [B,10,128]
d0 = pack(student(u0))                         # diagnostic and gate evidence
p_same, q_now = reliability(raw, d0, prev.direct, quality)
u = U(u0, raw, prev.u, prev.d, p_same, q_now, masks, noise_u)
a = pack(student(u))                           # current lower-level evidence
d = D(a, u, prev.d, prev.image_delta, p_same, q_now, masks, noise_d)
z = compose_native(unpack(d))                  # [B,768,16,16]
b = mix_if_valid(z, prev.refined, rho)         # image self edge only
i = frozen_dit.refine(b, noise_i)
delta = image_tokens(i - b, zero_position_mean)
rgb = frozen_rae.decode_raw(i)
return rgb, State(u, d, d0, i.detach(), delta.detach(), validity, timestamps)
```

Write state only after that tick finishes. No current-image-to-DINO shortcut. If the image branch is off, skip composition, DiT and RAE where possible and mark its state invalid. If only pixels are unnecessary, compute the refined latent and skip RGB. Reuse the direct student pass when U is bypassed. For two calls in training use common readout dropout masks or disable dropout on the frozen readout. Use direct evidence detached for reliability. Never send target tokens, a target-derived sample, image ID, gallery neighbor, stimulus onset, event age or a future tick into state.

Expose independent switches for `u_self`, `d_to_u`, `d_self`, `i_to_d`, `i_self`, plus `u_mode` and `d_mode` each in {bypass, deterministic, flow}, `render`, `decode_rgb`, `lora_trainable` and `cache_ubm`. Refuse cached UBM with changing encoder, affines or upstream augmentations. Disabled edges bypass every associated tensor and derived history feature. In a no-history arm mask prior direct differences and previous reliability too. Fixed seeds and a reset must make previous values causally irrelevant.

### 5.2 Reliability and change

The raw path supplies temporal evidence missing from the single UBM patch. Split the real EEG into ten nonoverlapping 50 ms blocks. Each is 63×10. Zero missing channels, apply a shared 630→128 linear map, LayerNorm, GELU, learned ten-position embedding and one causal depthwise temporal convolution of width 3 with left padding and residual. Initialize linear weights Xavier uniform, biases zero, positions Normal(0,.02). Pool the newest two blocks separately from the shared eight. Test removing the raw path and replacing it by a same-width transform of current UBM.

Use an MLP 264→128→64→2 with GELU, dropout .10 and sigmoid outputs. Concatenate the two 128-vectors with eight standardized features covering cosine of successive direct global predictions, cosine of successive direct spatial predictions, global and spatial log RMS, log RMS of fresh EEG, missing-channel fraction, artifact fraction and history-valid flag. Zero unavailable differences after standardization. Fit scalers on fit streams only. Initial output weights zero, biases 0. Train the two outputs as follows.

- `p_same` predicts whether adjacent ticks represent the same active image. Use offline annotation for this auxiliary loss only. On THINGS assign both ticks to the nearest valid response within ±100 ms, mask ambiguous ties and missing events. On NOD use the active rule and known fixation as a separate break. Mask uncertain post-onset intervals and fixation-to-fixation pairs. Report same/switch counts. If only one class is present, omit that dataset’s binary term. Never give the model elapsed stimulus time. For an auxiliary change label with no physical event metadata, leave the label unknown.
- `q_now` estimates the direct prediction's fractional pairwise rank against 127 fixed fit-only distractors, with ties half. Train on detached predictions from the frozen direct parent. Obtain calibration from a disjoint fold, log the parent’s exposure to fit IDs and use out-of-fold predictions for any teacher trained on the same rows when feasible. Evaluate Brier score, reliability bins, rank correlation and change AUROC against a constant and a schedule-only diagnostic. Keep calibration out of all held choices.

The quality and similarity head itself has a one-tick memory. Include a gates-only control with previous direct evidence available to this head and all five state edges disabled. In the strict current-only control replace both similarity inputs and the validity flag by their masked constants.

**E1 adaptive fusion.** For global and spatial separately, mix current and previous output with history fraction `w = valid × .75 × p_same × sigmoid(b + softplus(c) × (.5 − q_now))`. Start b = −1, c = 0. Learn b and c. Hard resets set w to zero. Initialize the adaptive comparator separately. E1 estimates the value of learned persistence alone. Never count repeated confidence as independent information.

### 5.3 Residual denoisers

| Level | Current anchor | Self and higher context | Backbone | Inference |
|---|---|---|---|---|
| U | Post-affine u0, plus the 10 raw patches as conditioning | Previous corrected 63 U tokens, previous corrected 16 D tokens | Width 256, 2 blocks, 4 heads | 2 steps |
| D | Current 16 D tokens from the readout of corrected U, with current U as context | Previous corrected D, previous 16 generated-innovation tokens | Width 384, 4 blocks, 6 heads | 4 steps |
| I | Current composed Base latent | Previous refined latent | Frozen DiT-DH-XL, Base RAE | 4 steps, strength .20 |

U and D use distinct weights. Project the noisy residual and anchor separately from 768 to model width and add learned token positions. Context uses a separate linear projection and type embedding per source. For each pre-LN block apply self-attention, cross-attention and a GELU MLP of width 4× with residuals. Use 64 sinusoidal time features → width → width with SiLU. Add time, q and same-score embeddings to the query stream. Dropout .05 during training. New linear layers Xavier uniform, LayerNorm weight one, bias zero, type and position embeddings Normal(0,.02). Initialize only the final width→768 correction matrix and bias to zero. A second zero gate would kill the first gradient.

Multiply each projected history source **including its type embedding** by its own validity and `p_same × sigmoid(edge_logit)`. Start self logits −1 and descending logits −2. Gate the attention contribution after value projection as well, or use bias-free value projections and mask invalid keys. Provide at least one current conditioning token. Apply independent whole-edge dropout .15 per training segment, with an additional .10 probability of dropping all history. Do not mask real switches using the answers. Reset on invalid inputs. Use deterministic eval, no edge dropout.

**E2 deterministic comparator.** Same blocks, channels, trainable parameter count, context and number of calls as F. Begin residual at zero, omit Gaussian perturbation and bridge loss, use the same step embedding and update rule. Train a matched current-only model with every historical input masked. Retain one-step direct and E1 baselines. This separates adding depth, averaging, recurrence and stochastic denoising.

### 5.4 Conditional diffusion that can be bypassed exactly

Use the following endpoint-predicting rectified flow on **residuals**. Keep the stream tick t and the internal denoising fraction s independent. Let a be the level’s current evidence. Estimate fixed per-feature scales S from fit-only anchor residuals against legal targets, separately by level and token type. For U use paired clean/corrupt fit examples. Clamp each scale to at least 0.05 of the median positive scale of its group and 1e−6. Store these statistics with the parent hash.

```python
# Always used for the main loss, recurrent state, evaluation and live output
r = randn_like(anchor, generator_key)          # independent U and D draws
for k in range(K):
    s = k / K
    endpoint = net(r, s, anchor, context)      # predicts standardized correction
    r = r + (endpoint - r) / (K - k)           # Euler for (endpoint-r)/(1-s)
correction = limit_rms(S * r, cap)
out = anchor + correction
```

Use FP32 integration. The last update returns the endpoint, so a zero output projection returns exactly the anchor for every seed, up to rounding. Implement the last assignment directly for bitwise parity. Cap the correction by rescaling the whole valid group to at most .10 × fit RMS of centered direct U, .50 × fit RMS of centered predicted global and .50 × fit RMS of centered predicted spatial coefficients, each in its own coordinates. Report cap-hit rates, uncapped norms and direct versus corrected scores. Reapply missing-channel masks and zero spatial DC. Bypass must exactly equal the direct path.

**Separate training-only bridge.** With a fixed legal teacher y, set `r* = stopgrad((y − a) / S)`. Sample s = 0 for 25% of examples, otherwise uniform on [0,.8]. Form `r_s = (1−s) ε + s r*`. Predict r* using the same network and a detached copy of context. Use mean SmoothL1 with β=1 on the endpoint, equal weight per example, and equal global and spatial contributions for D. No inverse-time or inverse-noise-squared weighting. This branch is never written to state. Changing or erasing its target must leave every main-path prediction unchanged before backpropagation.

- **U teacher.** On an extra corrupted view use the frozen direct encoder and affine on the same unperturbed window. This proxy still contains biological noise and only measures consistency. On clean views the anchor loss discourages drift. Never average distinct post-onset times as a clean U target. Log matched same-person, same-image, same-latency repeat consensus as a diagnostic only where it exists.
- **D teacher.** Use the actual L12 global and 15 coefficients for that legal image. Condition on real model outputs, including their real errors. No target-conditioned reconstruction in evaluation. Never train solely on Gaussian-degraded visual features. Use the same causal input policy for training and scoring.
- **Noise tests.** Log s bins, pure-noise rollout, deterministic zero-noise rollout, seed sensitivity and no-history results. Use a stateless counter-based draw keyed by dataset, person, recording, absolute endpoint, level, seed and draw index. Pair noise across arms. No key based on target identity or condition.

### 5.5 Image feedback and persistence

Invert D to native global g and zero-mean coarse grid. Use `stage8_spatial.expanded` and `composed`. Form `Z = M + 1.194129467010498 × g + 17.191665649414062 × S16`. Broadcast g, add the positional mean M once and keep the frozen schedule. These gains already amplify the predicted signal. Hold them fixed in all comparisons. Report a fit-only unity-gain sanity check, with no new renderer search.

Use `rho = valid × rho_max × p_same × (1 − q_now)`, `b = (1−rho) Z + rho I_prev`. Choose rho_max once from {0,.15,.30} on inner renders with the transition guards in H, ties to zero. The full diagnostic uses .15 even when the candidate selects zero. I is the previous **generated, refined** pre-RAE latent. For I→D, subtract the actual input b from the corresponding refined latent, then apply `image_tokens(I − b, zeros_like(M))`. Normalize these 16 innovation tokens on fit predictions only. This avoids returning the positional mean, amplified D or a copy of old pixels as fresh evidence.

DiT and RAE stay frozen under no-grad. No image loss can train upstream through that call. Optimize upstream from the feature rollout, and use decoded images for validation, model selection on inner data and final scoring. Image feedback lives in genuine online training only in F/G. First run a synchronous full loop. A delayed production mode must record the completion time and age of every image. Mask an unfinished or more than one-tick-old state, never stall or read a future result. Train with matching dropout/delay if that mode is selected. Report it separately.

## 6. Losses, initialization and optimization

### 6.1 Task loss on what the model really emitted

Compute losses in FP32. Convert global predictions and targets to centered native coordinates using fit-only means. Use the existing centered 4×4 field and fit energy E4 from `stage8_spatial.field_losses`. Cosines use ε=1e−6. Each loss is a mean over its eligible rows. If none are available skip that term and count it.

```text
G = 1 − cosine(g_hat, g) + .25 × CE(cosine(g_hat, unique_targets) / .07, true_col)
S = 1 − cosine(flatten(S4_hat), flatten(S4)) + .10 × mean((S4_hat − S4)^2) / max(E4, 1e−6)
Task = G + .35 × S
B = Task(direct) + .20 × aligned_C_direction
C = Task(direct)
E1, E2 = Task(rollout) + .10 × change_BCE + .05 × reliability_MSE + .05 × keep
F, G = E2 + .05 × U_bridge + .10 × D_bridge + .10 × U_recovery
       + .25 × Task(readout_of_corrected_U) + .25 × Task(direct_if_trainable)
```

- In B use the frozen C prediction of the same presentation at 510 ms, only on the 510 ms training draw. Use 1−cosine in centered global units. Never put this teacher into state. In E2 use the same intermediate task and U-recovery terms as F when those components are active. Current-only controls omit change supervision. Omit constant terms without trainable paths. Keep semantic, CLIP, L06 and appearance losses at zero. Existing semantic probes can report fit-supported categories independently as diagnostics.
- The retrieval bank has one positive and 127 distinct legal fit negatives per query from the same dataset. Use the same deterministic gallery draws across matched arms and shared IDs regardless of device, repeats or tick count. For direct 128-ID batches reuse all unique batch IDs. Fill the tail with fit-only negatives. Exclude all copies of the positive. Draw negatives for training independently of images available at evaluation. No gradient accumulation trick changes gallery size.
- Equalize each presentation’s total task weight, then average presentations per identity and identities per dataset. Use precomputed exposure counts or equivalent inverse sampling weights when a presentation straddles chunks. Epoch logs must reconcile counts exactly. Empty-label chunks still advance state. Average datasets equally in the joint phase, subjects equally within NOD. Report both subject-macro and image-macro values.
- `keep` is mean squared correction divided by frozen direct prediction energy, averaged over available U, global and spatial groups on uncorrupted valid inputs. `U_recovery` is masked SmoothL1 with β=1 on the rolled corrected U versus the detached unperturbed teacher in U fit scale units on corrupted rows. `change_BCE` uses class-balanced binary cross-entropy on the same-image flag, class weights from fit capped at 4. `reliability_MSE` uses fractional rank. For E2/F/G compute them on the direct evidence before history, avoiding circular confidence.
- For U-only training use `Task(readout_of_corrected_U) + .10 U_recovery + .05 U_bridge + .05 keep`. Backpropagate through the frozen student into U. For D-only training use `Task(rollout) + .10 D_bridge + .05 keep`. The image branch contributes context and evaluation. Train the q and change heads first in E1, freeze their outputs in isolated F arms, then allow gradients in joint adaptation.
- Every 100 updates measure pre-clip gradient norms and pairwise gradient cosines by objective for U, D, raw/gates, readout and LoRA. Log fraction clipped and relative parameter displacement. On U-only steps cap the task gradient at 2× the nonzero combined U recovery/bridge gradient norm on paired batches. If missing, use the standard clip. In joint training cap each auxiliary sum to .5× the nonzero main task norm per group before clipping. Log applied factors. Never project out conflicting gradients silently.

### 6.2 Controlled corruption curriculum

Generate corruption once per continuous fit span on the 200 Hz stream before slicing, so shared samples are identical in successive windows. Each tick may have a different noise intensity. Draw a new amplitude envelope every 100 ms and crossfade over 20 ms. Preserve a matching unmodified copy. Use 50% completely unmodified spans, 30% mild and 20% hard. Start with clean and mild only in the first epoch. For a corrupted span choose one operation uniformly:

- Band-limited additive noise scaled by fit channel RMS, SNR 20 or 10 dB, mild or hard.
- Drop 2 or 6 measured channels over a 100–300 ms burst with explicit masks. Propagate true montage validity. No fabricated time channels.
- Add a smooth 50 or 100 ms artifact on 4 or 8 channels, peak 1 or 2 fit standard deviations. Clip with the normal causal bounds.

Keep natural EEG as the primary validation set. Report synthetic recovery on unseen corruption seeds and an unseen corruption family such as gain drift. Test no-harm on high-quality windows. D sees the resulting real predictive errors. Fit-only timing diversity stays as specified. Do not shift labels independently of EEG.

### 6.3 Optimizer and schedule

AdamW β=(.9,.999), ε=1e−8, weight decay .01 on matrices, zero on biases, norms, embeddings, affine and queries. BF16 forward, FP32 reductions and integration. Clip each logical group after accumulation to norm 1.0, LoRA to .25. Fail on nonfinite loss, gradient or state and retain the offending legal row keys. Clear gradients on every phase transition. Each parameter belongs to exactly one optimizer group.

| Group | B2 peak LR | B1 / C peak LR | E / F peak LR | G peak LR |
|---|---:|---:|---:|---:|
| Extra queries | 2e−4 | 5e−5 | frozen | 1e−5 |
| Joint residual adapter | 1e−4 | 3e−5 | frozen | 1e−5 |
| First query, attention, global projection | 3e−5 | 1e−5 | frozen | 3e−6 |
| Spatial ridge | 1e−5 | 3e−6 | frozen | 1e−6 |
| Existing UBM LoRA | 3e−6 | 1e−6 | frozen | 5e−7 |
| Raw patch encoder and confidence | — | — | 1e−4 | 2e−5 |
| U / D residual networks | — | — | 1e−4 | 3e−5 |
| Edge maps and gate logits | — | — | 2e−4 | 5e−5 |

B2 unlocks adapter and extra queries in block 1, attention, projection and ridge in block 2, LoRA in block 3. Continue in block 4 without new auxiliaries. B1 starts all listed groups. Use 5% linear warmup upon each unlock. Monitor inner global ID for projection, spatial cosine for ridge and the phase selection score for shared groups. Halve on a plateau of 3 validations with improvement <.002 ID, 4 with <.0005 cosine, or 4 with <.01 J respectively. For stream shared groups use .002 ID instead of J. After two halvings freeze that group on the next plateau. Keep its best compatible state through whole-model selection. Validate once per epoch. Select from coherent guarded snapshots including epoch zero. A new block unlocks only prescribed groups. A fresh fork gets fresh moments. Resume restores exact moments and timers.

### 6.4 Training order for the coupled loop

Use the same T/N direct trunks across all frozen comparisons, shared U/D and gates, static domain transforms and distinct affines. Use separate optimizers for THINGS and NOD direct copies in G. For mixed training alternate homogeneous batches 1:1, one from each dataset per optimizer update. A mixed epoch is one pass over the larger list of eligible sequence chunks with the shorter list cycled using a seeded recording permutation. Log oversampling. Begin each new recording pass with reset. Match exposure counts across controls.

Train with 8 chronological lanes per dataset, 16 ticks of truncated backpropagation per lane. When fewer legal lanes exist, use available lanes and accumulate to the nominal tick count over complete chunks. Preserve detached state across adjacent chunks. Shuffle recording order only. Pad with an inactive mask. Use microbatch 1–2 lanes and activation checkpointing if necessary. Detach after each chunk, never across every U/D tick. Image state always detached. An epoch-end short batch is valid. Validate with uninterrupted runs.

| Subphase | Maximum epochs | Trainable parts and condition |
|---|---:|---|
| D | 0 network epochs | Lock the simple policies and direct controls |
| E1 | 4 | Raw features, confidence and fusion. First NOD-only epoch, then mixed. |
| E2 | 6 | Deterministic U and D, gated history, no image. Train the matched no-history control. |
| F-U | 3 | U flow only, frozen direct readout, D bypassed. Start corrections at zero. |
| F-D | 4 | D flow only on direct evidence. U bypassed. Start corrections at zero. |
| F-UD | 4 | Combine isolated checkpoints. Train U, D and D→U with real self states. Use exact bypass for any nonselected level in the simpler branch. |
| F-I | 2 | Turn on real DiT at every valid tick. First epoch train I→D, associated gates and D. Second adds U and other feedback. Select persistence on inner data. Run a matched two-epoch feedback-off continuation, with no DiT in training and the identical renderer at evaluation. |
| G1 | 3 | Best supported recurrence with readout unlocked. Compare matched direct continuation. |
| G2 | 3 | Add LoRA if G1 passes the inner safety checks. Retain the G1 checkpoint if G2 regresses. |

Initialize E2 and F from the E1 raw encoder and reliability head. Preserve F-U and F-D representations when joining them. Copy the E1 raw encoder into F-U and freeze that copy during the isolated arms. In F-UD unlock it together with reliability. Freeze any unused group. In E2/F exclude the E1 convex mixer so that memory enters through context only. For the image-on continuation, initialize the I→D map at the parent’s unused Xavier weights. Its edge remains masked until its first true generated state is available.

Seed 33 runs the complete program. Duplicate the chosen family and its strongest comparators with 34 and 35 on inner data. Freeze the family, switch mask, seed-33 checkpoint, policy, noise schedule, row hashes and renderer before outer scoring. Never select the best seed on development. The inference cost of DiT is paid only where required for actual image feedback or evaluation. Cache immutable fit-only features during earlier arms. No ground-truth latent cache as history.

**Inner decision rule.** Rank the eligible arms by NOD late ID, then THINGS nearest-tick ID, then lower compute. Require loss ≤1 pp versus the domain direct parent at NOD early and THINGS aligned, spatial loss ≤.002 at aligned THINGS and no more than 1 pp increased previous-image errors. Within .5 pp NOD late prefer the simpler arm. Require a reproducible positive gain over the best simpler comparator on at least two of three seeds before expanding an edge into G. For I→D or I self the deciding gain may be ≥.5 pp in inner rendered ConvNeXt while preserving the other guards. At minimum run the full diagnostic and the synchronous latency check even if all edges are bypassed in the selected model.

## 7. H — Evaluation and decisions

### 7.1 Isolate what each edge adds

Run the following on identical rows, noise and deadlines. A trained control estimates the benefit of a design. A switch on a trained model measures how that model relies on the edge. Report these separately.

| Contrast | Required comparison |
|---|---|
| Adaptation | T vs E86 vs R0, and N vs zero-shot T. Matched stateless fine-tuning in G. |
| Temporal information | Candidate vs direct, locked best simple policy, early hold, and same-parameter trained no-history model. |
| Direction | U self, D self, both self, +D→U, +I→D, +I persistence. Also remove each edge individually from full. |
| Diffusion | U only, D only, both, deterministic same-depth, Gaussian and zero-noise rollout. Give the deterministic finalist the same image loop and continuation budget when attributing a full-loop gain to diffusion. |
| Feedback validity | Real prior, reset, independent prior from another image in the same subject/run, history delayed two extra ticks, image innovation replaced with zeros or matched noise. Never read a future tick. |
| Hallucination and recovery | Shuffle or remove the whole EEG stream with state rebuilt, remove only current EEG with history intact, inject one wrong prior and measure recovery over five updates. Duplicate the same raw window five times and check whether confidence rises without evidence. |

Score switch errors when the previous image beats the new image, ties half. Measure time to two successive correct new-over-old comparisons where the presentation permits it, censoring at the next onset. Report first-tick comparisons separately for rapid THINGS. On NOD report old-image rank through fixation, eligible next-image response, time to recovery, within-image stability and between-image diversity. For the duplicate-window stress test flag >.05 absolute confidence growth. Require no nonfinite state over 10,000 synthetic legal ticks and median recovery to within 10% of the direct-scale error of a paired unperturbed rollout by five ticks. Test impulse timing with changed future samples, random chunk boundaries, two interleaved people and one-person playback. Future samples must have zero effect on earlier predictions.

### 7.2 Scoring and gates

Use the prior definitions for full-gallery pairwise ID, Top-1/10, median rank, centered cosine, 4×4 field cosine, mirrored layout, same-concept and hard-neighbor discrimination. Exclude self and duplicate identity distractors. Freeze the gallery per dataset. For NOD use the scoreable permitted outer-development identities, publish counts and chance levels, and compare only within the same gallery. For pictures include independently encoded ConvNeXt, DINO, luminance, edges, pixel correlation, SSIM, diversity and a fixed contact sheet. No retrieval or ground truth as a generation input. Use render seeds 20261222, 20261223 and 20261224 paired across models. Score before and after DiT to locate losses.

Average seeds and requested phases within each tick/presentation comparison, then presentations within unique image. Pair by subject, recording, onset, identity and deadline before reduction. Use 5,000 paired image bootstrap draws, 95% intervals, subject tables, leave-one-recording-out and recording-block sensitivity. Keep shared identities together across subjects. Phases, render seeds and overlapping windows do not increase independent sample size. Publish denominator, missingness and effect in percentage points or raw units for each contrast. Use one locked primary challenger. Apply Holm to any family of additional positive mechanism claims. Use paired permutation tests over image-level differences for those claims. Legacy reused panels remain development evidence.

**Proposed 8.7 thresholds.** These are design choices for this phase, fixed before scoring. Failure to clear a lower bound means the gain or safety margin is unresolved.

| Decision | Required evidence |
|---|---|
| Temporal value | NOD late at 810 ms versus the stronger inner-selected direct/simple policy ≥+2 pp with lower bound >0 and positive in both participants. NOD early and THINGS nearest-tick lower bounds >−1 pp. Switch-error increase upper bound <+1 pp. |
| New evidence beyond holding | On the matched early/late NOD cohort, beat the 510 ms hold at the late deadline with lower bound >0. Show the effect of replacing fresh samples. If this fails, describe only retention or smoothing. |
| Learned history | Beat the trained no-history arm and wrong-history control with lower bounds >0 on the primary late endpoint. Check whole-stream shuffle and removal against chance. Investigate any reliable above-chance null before claiming a neural effect. |
| Diffusion | ≥+1 pp late feature ID or rendered ConvNeXt over the matched deterministic alternative, corrected lower bound >0 on the winning endpoint. No early or switch guard failure. Report U and D contributions separately. |
| Image feedback | Versus the matched image-off continuation, require ≥+1 pp in rendered ConvNeXt and lower bound >0 with all timing, switch and layout guards. Otherwise keep image generation at the output and discard the feedback edge from deployment. |
| THINGS image candidate | Preserve the 8.6 gate against R0. Off-center ConvNeXt ≥+1 pp with lower bound >0 and both subjects positive. Lower bounds at aligned ConvNeXt and off-center DINO Top-10 >−1 pp, luminance layout >−.01 raw. Diversity ratio >.90. Publish the original diversity comparison and every timing/seed. Report SSIM explicitly, including any regression. |
| Real-time 10 Hz | On the actual target GPU, batch 1, require p95 end-of-window to pixels <100 ms, no unbounded queue and ≥99% outputs by their 100 ms deadlines. Report p50/p95/p99/max, deadline misses, drops, input age, feedback age, peak memory and first-picture time. |

Measure the live path on a paced legal stream for ≥10 minutes after warmup. Include causal preprocessing, transfer, fresh randomness, all enabled steps, decoding and output synchronization. Report clock-to-output separately from latency measured from a stimulus. The earlier 86 ms was measured from pre-cut input. If synchronous 10 Hz fails, test 10 Hz neural updates with 5 Hz rendering and explicit validity masks. Label that configuration accurately and rescore it independently.

Keep separate verdicts for direct decoding, temporal value, conditional diffusion, feedback, image quality and rate. A strong NOD result need not justify deploying recurrence on THINGS. R0 remains the image fallback when the image gate fails. A pass on reused development data nominates a candidate for later confirmation. No sealed data is authorized here.

### 7.3 Blind recognition

The 8.6 key stays private. Do not have a model fill in a human sheet. Create two complementary lists using up to 128 eligible identities excluded from previously shown review grids and sheets. Each participant sees a target once, with one reconstruction and two choices. Reverse model assignment by identity across lists, balance side and difficulty, use distinct foils outside all targets and no reused foils per observer. Sample the foil from the same frozen similarity band for both lists. Choose eligible trials in hashed order before inspecting outputs. If the pool is small, reduce both lists equally to a multiple of four and disclose the count.

Recruit balanced independent raters per list through the project owner. Use a private randomization salt for side and arm assignment, publish a pre-response hash commitment and store the key separately. Record the protocol, number of raters, confidence intervals clustered by image and rater, accuracy versus 50% and difference between arms. Keep pending while unscored. Two-choice matching and unaided object recognition are different outcomes. A recognizability claim needs an independent free-response task with a locked scoring rubric.

## 8. Deliverables and first run

Implement the following new entry points. Names here specify the interface to build.

- `src/mindseye/stage8_7_stream.py` for immutable splits, tick ledger, masks and stateful batching.
- `src/mindseye/stage8_7_model.py` for native/token transforms, gates, residual networks, per-edge switches and delayed image state.
- `src/mindseye/stage8_7_train.py` for objectives, sampling, phased optimization and complete snapshots.
- `src/mindseye/stage8_7_eval.py` for replay, baselines, controls, bootstraps, blind lists and live timing.
- `scripts/run_stage8_7.py` for orchestration, phase locks, ledger, smoke and resume. Preserve old reports and parity tests.

```bash
python scripts/run_stage8_7.py --config configs/stage8_7.json --phase A --inventory-only
python scripts/run_stage8_7.py --config configs/stage8_7.json --phase A --preflight
python scripts/run_stage8_7.py --config configs/stage8_7.json --phase A:G --smoke --seed 33
python scripts/run_stage8_7.py --config configs/stage8_7.json --phase A:G --resume
python scripts/run_stage8_7.py --config configs/stage8_7.json --phase G --lock
python scripts/run_stage8_7.py --config configs/stage8_7.json --phase H --require-lock --resume
```

Smoke uses isolated fit-only directories, a training-only pseudo-validation partition, at least one valid segment with a switch, one fixation, one forced reset and one image-active backward pass. It must not enumerate outer evaluation images. Test sample-clock equivalence, late labels, all 32 edge combinations with valid prerequisites, zero-init parity, no teacher leakage, invalid-state NaNs, gradient reachability, distinct negative IDs, bidirectional split overlap checks, resume fidelity and an interrupted render. Run the full suite on the final code after the last edit.

Write `docs/STAGE8_7.md` and `docs/assets/stage8_7/` with decisions first, split and exposure tables, learning and age curves, gate reliability, cap and gradient statistics, paired per-image effects, switch and recovery curves, ablations, latency trace, fixed render grids, test logs, cost and reproducible commands. Keep model weights, raw predictions, private keys and sensitive data out of git. Record durable paths and checksums. Confirm restore before terminating paid compute.

**Report after A** with parent parity, actual available space, corrected within-person repeat gain and number of legal sustained spans. Add the paired late-minus-early signal after C. **Finish H** by showing which of the five historical edges contributes measurable information, whether a simpler model matches it, and which model will render the next live frame.

