# Stage 7.6 — Encoder pretraining (7.6a) + Multi-layer dual-depth heads (7.6b) on `sealed_512c`

**Status:** pre-registration. Written and committed before any `sealed_512c` decode.

**Hardware / host (planned):** NVIDIA A100-SXM4-80GB (RunPod `EUR-IS-1`, persistent volume `jbezk2z5k3`),
AMD EPYC 7713 @ ~1.5 GHz, container CPU quota 13.6 cores.
**Thread config (enforced at startup):** `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=8`, `MKL_NUM_THREADS=8`.

## 1. Structure (two sub-stages, one sealed evaluation)

### 7.6a — MindAlign-style masked EEG pretraining (EEG-only, no sealed cohort)

- **Objective:** masked EEG reconstruction (MSE strictly on masked positions).
- **Mask ratio:** **0.40** (locked, not swept), masking time samples broadcast across channels (preserves electrode identity).
- **Data:** `train_fit` trials only (all 9 training subjects, all repetitions). No `dev_select`, no `dev_calib`, no sealed cohort.
- **Validation:** 5% image-grouped holdout strictly inside `train_fit` for early stopping.
- **Parameters trained:** UBM + LoRA encoder + subject affine + `AttentivePool` (via lightweight `MaskedEEGReconstructor` taking both per-token and pooled outputs).
- **After pretraining:** discard the reconstruction decoder; keep encoder + pool weights.
- **Diagnostic before sealed:** transfer into the Stage 7.2 head set (L06 targets, `λ_clip = 0.25`), evaluate on `dev_select`.
  - If `dev_select` improves over Stage 7.2 locked (Δ 2-way ≥ +0.2 pt or Δ native cos ≥ +0.003), 7.6b runs **with** the pretrained encoder.
  - Otherwise, 7.6b runs **without** the pretrained encoder (initialized from the Stage 7.2 locked encoder).

### 7.6b — Multi-layer dual-depth heads (Option A, single `sealed_512c` evaluation)

| Head | Input | Output | Target | Loss | Weight / Role |
|---|---|---|---|---|---|
| `dino_reg_proj` (`l12_global`) | `AttentivePool` (768) | 768 | L12 global | CanonicalDINOLoss (MSE) | 0.5 / **primary → decoder** |
| `l12_spatial` | per-token → 16×768 | 12,288 | L12 4×4 spatial | standardized MSE | 0.5 / **primary → decoder** |
| `l06_global_proj` | `AttentivePool` (768) | 768 | L06 global | standardized MSE | **0.15** (locked) / multi-depth aux |
| `l06_spatial` | per-token → 16×768 | 12,288 | L06 4×4 spatial | standardized MSE | **0.15** (locked) / multi-depth aux |
| `clip_vith_proj` | `AttentivePool` (768) | 1024 | CLIP ViT-H | ClipLoss (`λ = 0.25`) | unchanged |
| `dino_ret_proj` | `AttentivePool` (768) | 768 | L12 global | ClipLoss (1.0) | retrieval / selection |

**Explicit change accounting vs Stage 7.2:** (a) per-token spatial path added, (b) L06 auxiliary heads added (`w_aux = 0.15`), (c) pretrained encoder (only if 7.6a improves `dev_select`). The 7.6a diagnostic separates (c) from (a)+(b).

## 2. Hard gate before `sealed_512c` (`dev_calib-128`)

Report **both** global-only and spatial-only ceilings (L12 spatial-only and L06 spatial-only separately, plus combined):
- Global-only ceiling < 75%: **hard stop**, abort before `sealed_512c`.
- 75% – 90%: proceed with caveat.
- ≥ 90%: proceed as designed.

## 3. New sealed cohort: `sealed_512c` (single use)

Drawn deterministically (`deterministic_seed("stage7_6_sealed_512c", base_seed=20260501)`) from the remaining **1,389** untouched candidates (`shared_val_s1 ∩ dev_eval` minus `verify_512`, `sealed_512`, `sealed_512b`), with runtime 6-way disjointness assertions against `train_fit`, `dev_select`, `dev_calib`, `verify_512`, `sealed_512`, and `sealed_512b`. Leaves 877 untouched candidates after 7.6b.

Both Stage 7.2 locked and Stage 7.6b are evaluated once on `sealed_512c` (including `l12_global`-only, `l12_spatial`-only, and combined ConvNeXt separately, plus semantic + CLIP ViT-H with strict non-missing guard).

## 4. Adoption rule (verbatim)

- Adopt 7.6 if `sealed_512c` ConvNeXt first-trial locked improves **> 1 pt** over Stage 7.2 locked, with paired stimulus-clustered 95% CI excluding 0.
- CLIP ViT-H guard: paired CLIP ViT-H 2-way on `sealed_512c` must not drop **> 1 pt** vs Stage 7.2 locked (strictly raises `KeyError` on missing keys; `dev_select` 78.53% reported alongside as reference only).
- Pixel residual / SSIM caveat rule: if ConvNeXt + CLIP pass but pixel metrics drop (> 0.015), adopt with explicit caveat (do not revert on SSIM alone).

## 5. Diagnostic tree after 7.6

- **7.6b flat/worse:** encoder-noise conclusion from 7.5 holds → next lever is **CLIP-space decoding**.
- **7.6b improves:** next stage is embedding diffusion or decoder LoRA depending on which half moved.

## 6. Deviations

1. **Smoke run touched 16 `sealed_512c` images (not a decision look).** The `--smoke` pass (pod `koe77xprk5nn1k`, A100, commit `3efa41d`, output `/workspace/things-eeg2/stage7_6/smoke/`) ran 1 epoch on 2 subjects, with the sealed evaluation restricted to the first 16 `sealed_512c` IDs (`fbd7faddaed3`, pool 1,389, remaining 877 after 7.6b). Its numbers (sealed components `global_only=0.5104`, `spatial_only=0.5042`, `combined=0.4896` on 16 images, with 1-epoch heads) are not evaluable and are excluded from every decision. The full run's `sealed_512c` evaluation is still a single pass over all 512 IDs, but those 16 IDs have now been decoded once before. This is disclosed as in Stage 7.4D §8 (smoke sealed check).
3. **Full run interrupted during the `sealed_512c` evaluation (infrastructure, not protocol).** Full run on pod `koe77xprk5nn1k` (A100, commit `3efa41d`, output `/workspace/things-eeg2/stage7_6/run/`) completed 7.6a (10 epochs, `val_mse` 0.1469 to 0.0878), the 7.6a `dev_select` diagnostic, 7.6b training (selected `76b_C1 ep1`), and the `dev_calib-128` ceiling gate (global 0.9162, L12 spatial 0.8969, L06 spatial 0.5491, combined 0.9799; `proceed_as_designed`). It was partway through the `sealed_512c` decodes (ridge_72 baseline, then `stage76b_combined`) when the pod disappeared without a terminate call from this run. A `create-pod` attempt for a replacement then returned HTTP 402 (`balance too low`; `get-balance` = -$0.069). No `sealed_512c` verdict exists yet. On resume, the 7.6a diagnostic is loaded from disk, and completed `sealed_eval_units` are reused by digest (`load_digest_checkpoint`). 7.6b retrains from scratch with the same seeds. Reusing units from the interrupted run is only valid if the retrained 7.6b reproduces the logged `dev_calib-128` ceiling and `dev_select` numbers. This must be verified on resume, and the check is recorded here before any cached unit is used. If it does not reproduce, the sealed units are discarded and the cohort is re-decoded.

**Resume decision (recorded before relaunch):** the cached units could not be verified before the sealed step starts within the same run, so the 268 cached units were moved aside (`run/sealed_eval_units_interrupted_unverified/`, not deleted) and `sealed_512c` is re-decoded in full on the resumed pod `3q1hp3uuwjdol7` (A100-SXM4-80GB, EUR-IS-1, $2.19/hr, volume `jbezk2z5k3`). Resume log: `run_resume.log`; interrupted log: `run_interrupted.log`. The 7.6a diagnostic is reused from disk. The resumed 7.6b ceiling numbers are compared against the interrupted run's values (global 0.9162, L12 spatial 0.8969, L06 spatial 0.5491, combined 0.9799; `selected 76b_C1 ep1`; `g_scale=1.3370`, `s_scale=104.1508`).
4. **Pre-run bugs fixed in `scripts/run_stage7_6.py` (no effect on the protocol):** (a) `extract_l06_spatial_4x4` returns a tensor, not a dict (`8ca376b`); (b) `calibrate_direct_l12_global_scale` is keyword-only with `sample_weights`, and the holdout-order guard was added to match 7.4D (`3efa41d`). Both were caught by the smoke run before any full-run output existed.

## 7. Results (sealed_512c, single evaluation)

**Run:** resumed on pod `3q1hp3uuwjdol7` (A100-SXM4-80GB, EUR-IS-1, $2.19/hr, volume `jbezk2z5k3`), code `bbd994f`, wall 13,033 s. Full logs: `run_interrupted.log` (first attempt, stopped in sealed evaluation) and `run_resume.log`. Artifacts: `docs/assets/stage7_6/stage7_6_report.json`, `docs/assets/stage7_6/dev_calib_128_ceiling.json`.
**Digests:** `sealed_512c` `fbd7faddaed3…` (512 IDs, disjoint from `train_fit`, `dev_select`, `dev_calib`, `verify_512`, `sealed_512`, `sealed_512b`; `remaining_after_512c = 877`). Manifest stays on the volume at `run/sealed_512c_manifest.json`; the 512 IDs are not copied into the repo.

### 7.6a diagnostic (dev_select only)
- Masked-EEG pretraining: 10 epochs, `val_mse` 0.1469 → 0.0878 (still falling at epoch 10).
- Transferred into the Stage 7.2 head set and evaluated on `dev_select`: 2-way **0.7807** vs Stage 7.2 locked **0.8042** (Δ −2.35 pt); native cosine **0.1978** vs **0.2278** (Δ −0.030). Pre-registered rule → 7.6b runs **without** the pretrained encoder.

### dev_calib-128 ceiling gate (ConvNeXt 2-way, GT targets at s = 0.2)
- Global-only **0.9162**, L12 spatial-only **0.8969**, L06 spatial-only **0.5491**, combined **0.9799** → tier `proceed_as_designed`.
- The resumed run reproduced the interrupted run's 7.6b values exactly (`selected 76b_C1 ep1`, `l12_2w 0.7738`, `g_scale 1.3370`, `s_scale 104.1508`, identical ceilings). Per §6.3, the 268 units from the interrupted run were moved aside, not reused, and `sealed_512c` was re-decoded in full.

### sealed_512c results (train-macro, 9 subjects)

| Contrast | ConvNeXt 2-way (first, locked) | Paired 95% CI | Pixel r (first) | SSIM (first) |
|---|---|---|---|---|
| Stage 7.2 locked | 56.78% | — | — | — |
| Stage 7.6b combined | 55.63% | — | — | — |
| **Δ 7.6b − 7.2** | **−1.15 pt** | **[−1.81, −0.45]** | −0.0104 | −0.0197 |
| Δ avg-locked | −0.95 pt | [−1.76, −0.07] | −0.0092 | −0.0188 |
| 7.6b vs shuffled-EEG | +5.97 pt | [+5.19, +6.80] | +0.1439 | +0.0428 |
| 7.6b vs s0 control | +4.09 pt | [+2.97, +5.17] | +0.0015 | −0.0740 |

Component diagnostic on the sealed cohort (ConvNeXt 2-way, first locked): global-only **55.54%**, L12 spatial-only **50.25%**, combined **55.63%**.

Semantic (sealed_512c, train-macro): CLIP ViT-H 2-way **77.66%** (Stage 7.2) vs **77.01%** (7.6b), Δ −0.65 pt, within the 1 pt guard (strict nested extraction, no missing keys).

### Verdict
- Adoption checks: ConvNeXt gain > 1 pt with CI excluding 0 → **fail**; CLIP guard → **pass**; pixel/SSIM guard → **fail** (pixel −1.04 pt, SSIM −1.97 pt, both beyond their thresholds).
- Decision: `reject_stage76_next_clip_decoding`. Stage 7.6 is not adopted. Stage 7.2 locked stays the frozen baseline.

### Interpretation and caveats
- Option A multi-depth heads (per-token L12 spatial + L06 auxiliaries) do not help on sealed_512c. The spatial-only path (50.25%) is well below the global-only path (55.54%), and combining them gives no gain over global-only.
- **Caveat on the selected checkpoint:** 7.6b selected `76b_C1 ep1`, meaning the best head-only checkpoint was after one epoch of training. The aux heads (`w_aux = 0.15`) had little time to shape the shared encoder before selection. This makes the negative result weaker evidence against Option A than a fully converged run would be. The pre-registered selection rule was followed, and this caveat is recorded rather than adjusted post hoc.
- Consistent with §5, the diagnostic tree points to **CLIP-space decoding** as the next lever, not further encoder or multi-depth changes.
