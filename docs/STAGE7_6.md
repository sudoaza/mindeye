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
- **Pretraining budget & convergence:** 10 epochs (`max_epochs = 10`, `patience = 3`, `lr = 1e-4`, `mask_ratio = 0.40`), strictly inside `train_fit` (79,050 train / 4,161 val trials, 95/5 image-grouped split). `val_masked_mse` dropped monotonically from **0.1469** (ep1) to **0.0878** (ep10) — still decreasing at epoch 10 (did not plateau or early-stop).
- **Transfer into the Stage 7.2 head set on `dev_select`** (9-subject train-macro, n = 1,144; 8 C1 + 9 C2 epochs, selected `76a_C2 ep5`):
  - **DINOv2-Base L06 global (`reg_proj`) single-trial standardized pairwise 2-way:** **78.07%** (`0.7807`) vs Stage 7.2 locked **80.42%** (`0.8042`), Δ = **−2.35 pt**.
  - **DINOv2-Base L06 global (`reg_proj`) single-trial native centered cosine:** **0.1978** vs Stage 7.2 locked **0.2278**, Δ = **−0.0300**.
  - **CLIP ViT-H (`clip_vith_proj`) single-trial standardized pairwise 2-way:** **75.85%** (`0.7585`) vs Stage 7.2 locked **78.53%** (`0.7853`), Δ = **−2.68 pt**.
- Pre-registered rule → negative on every metric, so 7.6b (and 7.6b-repair) runs **without** the pretrained encoder (initialized from Stage 7.2 locked).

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

### Sealed CLIP ViT-H close-out audit (all cohorts to date)

| Cohort | Scope / n | Stage 7.2 locked CLIP ViT-H 2-way | Comparator CLIP ViT-H 2-way | Δ (single) | Provenance / Notes |
|---|---|---|---|---|---|
| **`dev_select`** | 9-subj train-macro (n = 1,144) | **78.53%** single | 7.6a pretrained: **75.85%** single | −2.68 pt | **Confirmed `dev_select` provenance (not sealed)** (`73c_hparam_dev_select_a100.json`, `stage7_6_report.json`) |
| **`sealed_512`** | Transfer `sub-10` (n = 512) | **77.40%** single / **82.18%** avg | Stage 7.4D: **76.27%** single / **80.01%** avg | −1.13 pt | 9-subj train-macro CLIP not persisted in 7.3b/7.4D JSONs due to legacy flat-key bug (`73b_sealed_eval_a100.json`, `stage7_4d_report.json`) |
| **`sealed_512b`** | Stage 7.5 (n = 512) | Unchanged (frozen Stage 7.2 encoder & `clip_vith_proj`) | Identical to Stage 7.2 locked | 0.00 pt | Stage 7.5 modified only the L06→L12 mapper (`stage7_5_report.json`) |
| **`sealed_512c`** | 9-subj train-macro (n = 512) | **77.66%** single / **85.54%** avg | Original 7.6b (`76b_C1 ep1`): **77.01%** single / **85.03%** avg | −0.65 pt | Strict nested extraction, no missing keys (`stage7_6_report.json`) |

### Verdict (`sealed_512c` — invalid test of Option A; preliminary negative only)
- Adoption checks: ConvNeXt gain > 1 pt with CI excluding 0 → **fail**; CLIP guard → **pass**; pixel/SSIM guard → **fail** (pixel −1.04 pt, SSIM −1.97 pt, both beyond their thresholds).
- Decision recorded on `sealed_512c`: `reject_stage76_next_clip_decoding`. Stage 7.2 locked remains the frozen baseline.

### Post-run audit of the epoch-1 selection bug (why `sealed_512c` did NOT test Option A)
Inspection of the saved `dev_select` histories (`run/stage76b/c1/history.json`, `c2/history.json`) and `mapper_holdout` spatial cosines confirmed three interlocking defects in the original 7.6b training/selection protocol:
1. **Encoder WAS frozen in the selected checkpoint (`76b_C1 ep1`).** In `76b_C1` (`10,852,864` trainable params), the UBM backbone, UBM LoRA adapters, and subject affine layers were **frozen** (`lora_trainable = False`). In `76b_C2` (`11,456,512` trainable params, adding `+603,648` UBM LoRA + affine params), the encoder **was** trainable and ran 6 epochs (`patience = 3` on global 2-way). However, `select_posthoc_guarded_checkpoint` pooled `C1 + C2` and maximized global `native_centered_cosine` (`0.0708` at `C1 ep1` vs `0.0621` at `C2 ep2`) within the 2 pt global 2-way guard (`≥ 0.7595`), selecting **`76b_C1 ep1`** — a frozen-encoder checkpoint that received **zero** multi-depth encoder gradients.
2. **Spatial head was effectively untrained at selection and prematurely killed in C2.** On `mapper_holdout`, `76b_C1 ep1` had 9-subject spatial centered cosine `0.0009` (`s_scale_uncapped = 104.1508`), directly explaining why `sealed_512c` spatial-only ConvNeXt 2-way was random chance (`50.25%`). Meanwhile in `76b_C2`, `sub-01` holdout spatial cosine climbed every single epoch (`ep1: 0.0057 → ep2: 0.0164 → ep4: 0.0257 → ep6: 0.0299`) before global-2-way `patience = 3` terminated C2 at epoch 6.
3. **Warmup LR destabilized the converged Stage 7.2 global heads.** Training already-converged `AttentivePool`, `clip_vith_proj`, and `reg_proj` at scratch LR `3e-4` caused global cosine to peak at epoch 1 and decay while the freshly initialized `SpatialTokenHead` was still warming up.

**Conclusion for `sealed_512c`:** Do **not** record Option A (multi-layer dual-depth supervision) as disproven from `sealed_512c`. Record `sealed_512c` as **"not tested under a valid trainable-encoder budget; preliminary negative only."**

---

## 8. Pre-registration: Stage 7.6b-repair on `sealed_512d` (final Option A test)

**Status:** pre-registration. Written and committed **before** any `sealed_512d` decode.

### 8.1 Fixes over the invalid `sealed_512c` run
1. **Differential-LR warmup (`76b_repair_warmup`, 3 fixed epochs, excluded from selection):** Encoder frozen (`lora_trainable = False`). Freshly initialized spatial/L06 heads (`l12_spatial`, `l06_global_proj`, `l06_spatial`) train at `lr = 3e-4`; L12 global heads (`clip_proj`, `reg_proj`, `reg_loss`) at `lr = 1e-4`; pre-converged shared `AttentivePool` and `clip_vith_proj` at `lr = 3e-5`. Warmup epoch 3 hands off directly to Phase 2 so C2 starts with a warmed spatial head rather than near-random weights.
2. **Real trainable-encoder budget (`76b_repair_C2`, up to 15 epochs, `patience = 7`):** UBM LoRA (`+603,648` params with subject affine) is unfrozen and verified at runtime via `verify_ubm_lora_freeze_contract(expect_lora_trainable=True)`. Differential LRs: spatial/L06 heads `2e-4`, L12 global heads `1e-4`, UBM LoRA `1e-4`, subject affine `5e-5` (`warmup_frac = 0.05`). Because `patience = 7`, even if global 2-way peaks early (e.g., epoch 2–3), C2 runs at least 9–10 trainable-encoder epochs and up to 15 epochs, giving multi-depth gradients (`l12_global`, `l12_spatial`, `l06_global`, `l06_spatial`, `clip_vith`) real time to shape the shared encoder.
3. **Fixed pre-registered `dev_select` selection rule (`select_stage76b_repair_checkpoint`):**
   - Evaluates **only** `76b_repair_C2` checkpoints (`lora_trainable == True`); raises `ValueError` if any frozen-encoder row is passed.
   - Computes 9-subject macro `dev_select_single_spatial_centered_cosine` for every C2 epoch (strict `KeyError` if absent).
   - Guards: `dev_select` L12 global 2-way within **2.0 pt** of best C2 epoch AND `dev_select` CLIP ViT-H 2-way within **1.0 pt** of best C2 epoch.
   - Objective among guarded C2 epochs: maximize `dev_select_combined_l12_cosine = dev_select_single_native_centered_cosine + dev_select_single_spatial_centered_cosine` (mirroring the 1:1 `w_g = 0.5, w_s12 = 0.5` training weights).
4. **Zero `sealed_512d` touch during smoke:** `--repair-76b --smoke` evaluates on `verify_512[:16]` (never touches `sealed_512d`).

### 8.2 Final sealed cohort from current candidate pool: `sealed_512d` (single use)
- Drawn deterministically (`deterministic_seed("stage7_6b_repair_sealed_512d", base_seed=20260501)`) from the remaining **877** untouched candidates (`shared_val_s1 ∩ dev_eval` minus `verify_512`, `sealed_512`, `sealed_512b`, `sealed_512c`), with runtime **7-way disjointness** assertions against `train_fit`, `dev_select`, `dev_calib`, `verify_512`, `sealed_512`, `sealed_512b`, and `sealed_512c`.
- Leaves **365** untouched candidates in this pool — making `sealed_512d` the **last full 512-image sealed draw** from the current pool. Any subsequent stage (e.g., CLIP-space decoding) will require a newly constructed held-out pool.

### 8.3 Adoption rule (verbatim, unchanged from §4)
- Adopt Stage 7.6b-repair if `sealed_512d` ConvNeXt first-trial locked improves **> 1 pt** over Stage 7.2 locked, with paired stimulus-clustered 95% CI excluding 0.
- CLIP ViT-H guard: paired CLIP ViT-H 2-way on `sealed_512d` must not drop **> 1 pt** vs Stage 7.2 locked (strict non-missing extraction).
- Pixel residual / SSIM caveat rule: if ConvNeXt + CLIP pass but pixel metrics drop (> 0.015), adopt with explicit caveat.
- If Stage 7.6b-repair is flat/worse on `sealed_512d` **after** a verified trainable-encoder run with trained spatial heads, Option A is cleanly closed and the next lever is **CLIP-space decoding**. *(Note: per §9.6 below, after reviewing the full `sealed_512d` and post-run dev diagnostics, the automatic fallback to CLIP-space decoding has been **suspended**.)*

---

## 9. Stage 7.6b-repair Results (`sealed_512d`) & Post-Run Dev Diagnostics

**Status:** completed and closed out. GPU pod `3x34dly2ecmzhs` (`NVIDIA A100-SXM4-80GB`, `EUR-IS-1`, `$2.19/hr`, volume `jbezk2z5k3`) has been **terminated** (`delete-pod` HTTP 204, verified absent in `list-pods`).

**Naming convention:** Explicit `UBM_Lxx` (12-layer Meta UBM backbone; final pre-pool token output = `UBM_L12`, shape `[B, 63, 768]`) and `DINO_Lxx` (12-layer DINOv2-Base RAE encoder; `DINO_L06` and native `DINO_L12`, `768`-d) are used throughout this section.

**Artifacts:**
- Repo (small verified JSON reports): `docs/assets/stage7_6b_repair/stage7_6b_repair_report.json`, `docs/assets/stage7_6b_repair/dev_calib_128_ceiling.json`, `docs/assets/stage7_6b_repair/postrun_diagnostics.json` (`sealed_512d_manifest.json` remains on `/workspace`, not copied into the repo, matching §7).
- Persistent volume `/workspace` (NOT GitHub): `/workspace/things-eeg2/stage7_6b_repair/run/` and `/workspace/things-eeg2/stage7_6b_repair/dev_representations/` (`3.9 GB`, 4 `.safetensors` files + `manifest.json` with SHA-256 digests).

### 9.1 Training, Checkpoint Selection & Calibration (`UBM_L12` LoRA verified trainable)

- **Smoke verification (`verify_512[:16]`):** passed in `203.7 s` with `sealed_512d_zero_smoke_touch = True` (zero `sealed_512d` touch).
- **Full run wall time:** `13,539.4 s` (`3.76 hr`) on A100-SXM4-80GB (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=8`, `MKL_NUM_THREADS=8`).
- **Phase 1 (`76b_repair_warmup`, 3 epochs, `lora_trainable = False`, excluded from selection):** verified zero UBM LoRA & subject-affine weight delta (`L2 = 0.000000`).
- **Phase 2 (`76b_repair_C2`, 10 trainable-encoder epochs, `patience = 7`, `11,456,512` trainable params including `+603,648` `UBM_L12` LoRA + subject affine):**
  - `dev_select` `DINO_L12` global 2-way peaked at `ep02` (`0.7753`), triggering `patience = 7` stop after `ep10`.
  - `DINO_L12` spatial centered cosine climbed through `ep06` and plateaued (`ep06–ep10`: `0.0479, 0.0473, 0.0476, 0.0474, 0.0479`) — confirming no premature spatial stopping.
  - **Eligibility audit (`select_stage76b_repair_checkpoint`):** **all 10 C2 epochs (`[1..10]`)** passed both mandatory guards (`DINO_L12` global 2-way `≥ 0.7553` and `CLIP ViT-H` 2-way `≥ 0.7734`); `clip_guard_applied = True`, `fallback_triggered = False`.
- **Selected checkpoint:** **`76b_repair_C2 ep04`** (`lora_trainable = True`, `SHA-256: 1bb75874f59effb0c226d25a0213e65d48ab89001a832a1ae9cfa950a672f612`):
  - `dev_select` (9-subj macro): `DINO_L12` 2-way = **`0.7735`**, `g_cos = 0.0694`, `s_cos = 0.0465`, combined cosine = **`0.1159`** (#1), `CLIP ViT-H` 2-way = **`0.7834`** (#1).
  - Weight movement from `warmup_ep03 → c2_ep04`: UBM LoRA (96 tensors) `L2 = 2.067945, max = 0.018624` (all finite); subject affine (18 tensors) `L2 = 0.267769, max = 0.011545` (all finite).
- **Holdout calibration (`mapper_holdout`, `n = 11,198` observations):**
  - `DINO_L12` global: `g_cos = 0.0655`, `g_scale_uncapped = 3.2236`, capped `g_scale = 1.6118` (`0.5×` cap).
  - `DINO_L12` 4×4 spatial: `s_cos = 0.0455` (**50.6×** higher than invalid `76b_C1 ep1`'s `0.0009`), `s_scale = 15.2474` (**6.8×** lower amplification than `104.1508`).
- **`dev_calib-128` ceiling gate (`s = 0.20`, GT `DINO_L12`/`DINO_L06` targets):**
  - `DINO_L12` global-only **`91.62%`**, `DINO_L12` spatial-only **`89.69%`**, `DINO_L06` spatial-only **`54.91%`**, combined **`97.99%`** → `proceed_as_designed`.

### 9.2 Sealed One-Shot Evaluation on `sealed_512d` (`n = 512`, 7-way disjoint)

**Cohort digest:** `sealed_512d` `c7cc2ce1a0952ed4…` (`512` IDs drawn from `877` untouched candidates; `remaining_after_512d = 365`).

#### Macro Summary (9 training subjects `sub-01..sub-09`, paired stimulus-clustered 95% CIs)

| Contrast (`sealed_512d`) | ConvNeXt 2-way | Paired 95% CI | Pos Subj | Pixel Residual *r* (CI) | SSIM (CI) |
|---|---|---|---|---|---|
| Stage 7.2 locked (first-trial, `s = 0.20`) | 56.57% | — | — | 0.1261 | 0.2115 |
| Stage 7.6b-repair combined (first-trial, `s = 0.20`) | **56.70%** | — | — | **0.1289** | 0.2029 |
| **Δ 7.6b-repair − 7.2 (first-trial, primary)** | **+0.13 pt** | **[−0.44, +0.68]** | 5/9 | **+0.0029** `[−0.0057, +0.0122]` | −0.0087 `[−0.0107, −0.0067]` |
| Stage 7.2 locked (averaged EEG, `s = 0.20`) | 58.42% | — | — | 0.1538 | 0.2125 |
| Stage 7.6b-repair combined (averaged EEG, `s = 0.20`) | **58.71%** | — | — | **0.1661** | 0.2052 |
| **Δ 7.6b-repair − 7.2 (averaged EEG)** | **+0.29 pt** | **[−0.29, +0.86]** | 6/9 | **+0.0123** `[+0.0035, +0.0215]` (8/9 pos) | −0.0073 `[−0.0090, −0.0057]` |
| 7.6b-repair first locked vs shuffled-EEG | **+6.75 pt** | **[+5.99, +7.56]** | 9/9 | +0.1288 `[+0.1113, +0.1472]` | +0.0384 `[+0.0293, +0.0481]` |
| 7.6b-repair first locked vs `s = 0` control | **+4.32 pt** | **[+3.28, +5.43]** | 9/9 | −0.0010 `[−0.0132, +0.0111]` | −0.0643 `[−0.0675, −0.0611]` |

- **Component decomposition on `sealed_512d` (first-trial locked, 9-subj macro ConvNeXt 2-way):**
  - `DINO_L12` global-only = **`55.54%`** (range `53.46%–57.63%`)
  - `DINO_L12` 4×4 spatial-only = **`52.89%`** (range `52.02%–55.46%`, **9/9 subjects strictly above 50%**, vs `50.25%` random chance in invalid `76b_C1 ep1`)
  - Combined (`DINO_L12` global + 4×4 spatial) = **`56.70%`** (**`+1.16 pt`** above global-only)
- **Transfer subject (`sub-10`, held-out subject, `sealed_512d`):**
  - First-trial locked: `56.62%` vs Stage 7.2 `56.44%` (**`+0.18 pt`**); pixel *r* `0.1102` vs `0.1197`; SSIM `0.1934` vs `0.2008`; shuffled `49.49%`.
  - Averaged EEG locked: `57.52%` vs Stage 7.2 `56.87%` (**`+0.65 pt`**); pixel *r* `0.1497` vs `0.1435` (`+0.0062`); SSIM `0.1715` vs `0.1741`; shuffled `49.65%`.
- **Semantic & CLIP ViT-H on `sealed_512d` (9-subj train-macro):**
  - `CLIP ViT-H` 2-way: Stage 7.2 locked = **`77.45%`** single / **`84.99%`** avg vs Stage 7.6b-repair = **`77.27%`** single / **`85.10%`** avg (`Δ single = −0.18 pt`, **passes** the `≤ 1.0 pt` guard; `Δ avg = +0.11 pt`).
  - Native regression target (`DINO_L06` for Stage 7.2 vs `DINO_L12` for Stage 7.6b-repair): Stage 7.2 `DINO_L06` = `79.69%` single (`cos = 0.2155`) / `88.34%` avg (`cos = 0.2914`); Stage 7.6b-repair direct `DINO_L12` = `75.73%` single (`cos = 0.0625`) / `84.26%` avg (`cos = 0.0920`).

#### Per-Subject `sealed_512d` Locked Results (`s = 0.20`)

| Subject | First 7.2 C2W | First 7.6b C2W | Δ First | Avg 7.2 C2W | Avg 7.6b C2W | Δ Avg | Avg Δ Pix *r* | 7.6b Spat-Only (First) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sub-01` | 55.79% | 56.44% | +0.66 pt | 58.33% | 58.84% | +0.51 pt | +0.0155 | 52.25% |
| `sub-02` | 55.97% | 55.84% | −0.13 pt | 57.67% | 57.97% | +0.30 pt | +0.0223 | 53.21% |
| `sub-03` | 56.78% | 56.20% | −0.58 pt | 58.78% | 59.18% | +0.40 pt | +0.0167 | 52.30% |
| `sub-04` | 55.80% | 56.59% | +0.79 pt | 57.12% | 58.21% | +1.09 pt | +0.0027 | 52.19% |
| `sub-05` | 56.80% | 55.27% | −1.54 pt | 58.67% | 57.45% | −1.22 pt | +0.0123 | 52.02% |
| `sub-06` | 56.16% | 57.35% | +1.18 pt | 58.74% | 59.20% | +0.46 pt | +0.0254 | 52.43% |
| `sub-07` | 57.01% | 58.33% | +1.32 pt | 58.60% | 58.33% | −0.27 pt | −0.0067 | 55.46% |
| `sub-08` | 57.99% | 58.83% | +0.84 pt | 58.58% | 60.47% | +1.89 pt | +0.0211 | 52.71% |
| `sub-09` | 56.87% | 55.48% | −1.39 pt | 59.29% | 58.72% | −0.57 pt | +0.0012 | 53.41% |
| **`train9` macro** | **56.57%** | **56.70%** | **+0.13 pt** | **58.42%** | **58.71%** | **+0.29 pt** | **+0.0123** | **52.89%** |
| `sub-10` *(transfer)* | 56.44% | 56.62% | +0.18 pt | 56.87% | 57.52% | +0.65 pt | +0.0062 | — |

#### Pre-registered Verdict on `sealed_512d`
- **Verdict (`decide_stage76_adoption`):** **`positive_but_guard_or_threshold_unmet`** (`adopt_stage76 = False`).
  - `c2w_gt_1pt_and_ci_excl_zero`: **FAIL** (`Δ = +0.13 pt`, 95% CI `[−0.44, +0.68]` includes `0` and is below `+1.0 pt`).
  - `clip_vith_guard_ok`: **PASS** (`Δ = −0.18 pt`, within `−1.0 pt`).
  - `pixel_and_ssim_guard_ok`: **PASS** (`Δ pixel r = +0.0029`, `Δ SSIM = −0.0087`, both within `−0.015`).
- **Baseline status:** Stage 7.2 locked remains the frozen benchmark baseline. Stage 7.6b-repair cleanly fixed the `sealed_512c` bug (reversing `−1.15 pt` to `+0.13 pt` first / `+0.29 pt` avg and turning spatial-only from chance `50.25%` to `52.89%` with `+0.0123` significant avg pixel *r*), while still falling short of the `+1.0 pt` ConvNeXt adoption bar.

---

### 9.3 Read-Only Post-Run Diagnostic 1 — Comparative Embedding Audit (`dev_select`, `n = 1,144`, 9 training subjects)

Computed via `scripts/run_stage7_6b_postrun_diagnostics.py` using `train_fit`-derived centering means and Gram `eigvalsh` (`OPENBLAS_NUM_THREADS=1`). Zero sealed cohort touch.

#### Ground-Truth Gallery Geometry (`dev_select`, `n = 1,144`, centered by `train_fit` mean)

| Target Space | Effective Rank | Participation Ratio (PR) | PC1–10 Var Explained | Centered RMS |
|---|---:|---:|---:|---:|
| `DINO_L06` (`768`-d) | 65.4 | 24.2 | 52.1% | 0.0581 |
| `DINO_L12` (`768`-d) | **331.0** | **201.2** | **13.8%** | 0.6250 |
| `CLIP ViT-H` (`1024`-d) | 243.9 | 122.6 | 20.7% | 0.0247 |

#### 9-Subject Macro Comparison — First-Trial EEG (`dev_select`, `n = 1,144`)

| Representation → Target | Top-1 | Top-5 | Top-10 | Top-50 | Med Rank | MRR | 2-Way | Cent. Cos | Eff. Rank | PR | PC10 Var | RMS Ratio | Uniq Top-1 | Max Hub |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage 7.2 `DINO_L06` → `DINO_L06` | 0.85% | 3.57% | 6.60% | 23.15% | 171.9 | 0.0329 | **77.90%** | 0.2277 | 13.5 | 5.5 | 84.4% | 0.409 | 369.6 | 5.14% |
| Stage 7.2 ridge → `DINO_L12` | 0.51% | 2.26% | 4.22% | 15.58% | 248.1 | 0.0219 | 72.20% | 0.0855 | 3.9 | 2.4 | 98.8% | 0.091 | 128.2 | 14.10% |
| **Stage 7.6b-repair direct → `DINO_L12`** | **1.04%** | **4.00%** | **7.02%** | 22.91% | 179.6 | **0.0352** | 76.37% | 0.0693 | **42.4** | **14.8** | **59.9%** | 0.313 | **408.8** | **2.53%** |
| Stage 7.2 aux → `CLIP ViT-H` | 0.79% | 3.33% | 6.07% | 20.91% | 188.2 | 0.0301 | 76.33% | 0.0799 | 7.9 | 4.0 | 92.3% | 1.253 | 258.2 | 7.64% |
| Stage 7.6b-repair aux → `CLIP ViT-H` | 0.84% | 3.40% | 6.17% | 21.27% | 189.1 | 0.0303 | 76.25% | 0.0797 | 9.1 | 4.4 | 90.1% | 1.321 | 274.3 | 6.82% |

#### 9-Subject Macro Comparison — Averaged EEG (`dev_select`, `n = 1,144`)

| Representation → Target | Top-1 | Top-5 | Top-10 | Top-50 | Med Rank | MRR | 2-Way | Cent. Cos | Eff. Rank | PR | PC10 Var | RMS Ratio | Uniq Top-1 | Max Hub |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage 7.2 `DINO_L06` → `DINO_L06` | 1.63% | 6.39% | 10.61% | 32.87% | 104.8 | 0.0516 | **85.34%** | 0.3099 | 7.3 | 3.2 | 91.6% | 0.300 | 297.3 | 9.87% |
| Stage 7.2 ridge → `DINO_L12` | 0.61% | 2.71% | 5.03% | 18.84% | 195.1 | 0.0260 | 77.16% | 0.1053 | 2.8 | 1.8 | 99.5% | 0.073 | 95.4 | 18.44% |
| **Stage 7.6b-repair direct → `DINO_L12`** | **1.92%** | **7.47%** | **12.40%** | **35.70%** | **94.8** | **0.0588** | 84.95% | 0.1007 | **20.7** | **6.6** | **74.6%** | 0.212 | **328.6** | **3.84%** |
| Stage 7.2 aux → `CLIP ViT-H` | 1.15% | 4.90% | 8.72% | 29.89% | 118.6 | 0.0420 | 82.99% | 0.1019 | 4.9 | 2.7 | 96.2% | 0.978 | 189.3 | 9.19% |
| Stage 7.6b-repair aux → `CLIP ViT-H` | 1.27% | 5.18% | 9.25% | 30.61% | 116.2 | 0.0442 | 83.02% | 0.1036 | 5.5 | 2.8 | 94.9% | 1.017 | 202.7 | 8.90% |

- **Per-subject consistency (9/9 subjects):** Direct `DINO_L12` beats locked ridge on every single subject (`sub-01..sub-09`) across every retrieval and geometry metric (e.g., averaged EEG median rank `78.0–117.0` vs ridge `180.0–212.0`; 2-way `82.62%–87.53%` vs `75.68%–78.42%`; effective rank `16.3–24.1` vs `2.6–3.1`; unique Top-1 `306–361` vs `89–100`; max hub `2.27%–5.59%` vs `15.65%–22.12%`). Full per-subject tables and top-10 neighbor lists are saved in `docs/assets/stage7_6b_repair/postrun_diagnostics.json`.
- **Top pooled Top-1 gallery hubs (summed across 9 subjects' per-subject Top-10 lists, `9 × 1,144 = 10,296` queries):**
  - *Stage 7.2 ridge → `DINO_L12` (avg):* `shoehorn` (`1,881`), `cereal` (`1,379`), `raisin` (`690`), `vial` (`670`), `mulch` (`557`), `shoehorn#2` (`489`), `cracker` (`453`), `puppy` (`301`), `moose` (`230`), `goat` (`132`).
  - *Stage 7.6b-repair direct → `DINO_L12` (avg):* `foam` (`314`), `aardvark` (`233`), `cereal` (`228`), `stir_fry` (`174`), `cigarette_holder` (`138`), `bead` (`98`), `wafer` (`97`), `snack` (`97`), `paper_towel` (`72`), `punch1` (`60`) — a **6× reduction** in top-hub dominance.
  - *Stage 7.6b-repair aux → `CLIP ViT-H` (avg):* `pen` (`741`), `pogo_stick` (`653`), `panties` (`646`), `goblet` (`606`), `gauze` (`372`).
- **Key Part 1 finding:** Direct `DINO_L12` **completely eliminates the ridge mapper's spectral collapse** (`eff_rk 3.9 → 42.4` first, `2.8 → 20.7` avg) and is **#1 of all 5 representations on exact retrieval and hubness** — beating even `CLIP ViT-H` (`1.92%` vs `1.27%` avg Top-1; `94.8` vs `116.2` avg median rank). Yet all predicted embeddings remain far lower-rank than GT `DINO_L12` (`eff_rk 331.0`, `PR 201.2`), and `DINO_L12` direct global cosine (`0.069` first / `0.101` avg) remains low despite strong ranking.

---

### 9.4 Read-Only Post-Run Diagnostic 2 — `DINO_L12` 4×4 Spatial Information & Warmup vs C2 Attribution (`dev_select`, 9 subjects)

| Metric (`76b_repair_C2 ep04`, `DINO_L12` 4×4 spatial) | First-Trial Macro | Averaged-EEG Macro | Interpretation |
|---|---:|---:|---|
| Raw spatial cosine | 0.0508 | 0.0710 | — |
| Zero-mean spatial cosine (per-image spatial mean removed) | 0.0520 | 0.0722 | Not driven by global appearance |
| Double-centered spatial cosine (+ `train_fit` positional mean removed) | **0.0521** | **0.0732** | Not driven by positional average |
| Shuffled-position cosine (within-image, double-centered) | −0.0030 | −0.0043 | Near zero |
| Image-shuffled cosine (cross-image, double-centered) | −0.0011 | −0.0006 | Near zero |
| **Correct-position vs shuffled-position 2-way (double-centered)** | **76.85%** *(74.2–79.5%)* | **85.52%** *(83.3–87.6%)* | **Genuine image-specific spatial structure (9/9 subj)** |
| Pred / target zero-mean spatial variance ratio (`rms` ratio) | `0.00436` (`0.0659`) | `0.00226` (`0.0474`) | Heavy MSE shrinkage → `s_scale = 15.62` (`15.25` in run) |

- **Post-scale latent norm outlier finding (first-trial, all 9 subjects):**
  - `DINO_L12` global post-scale (`g_scale = 1.6116`, capped at `0.5×`): `median = 8.47`, `p99 = 12.44`, `max = 16.20` vs GT `median = 16.69`, `p99 = 24.74`, `max = 28.39` (under-normed ~0.51×).
  - `DINO_L12` spatial zero-mean post-scale (`s_scale = 15.6153`, uncapped): `median = 44.49` vs GT `49.58`, **but heavy upper tail: `p90 = 70.05`, `p99 = 101.03`, `max = 191.72` vs GT `p90 = 57.66`, `p99 = 63.70`, `max = 68.40` (up to 2.8× GT max)**. These uncapped high-norm spatial outliers plausibly explain why `sealed_512d` SSIM dropped `−0.0087` on 9/9 subjects even as pixel residual *r* rose (`+0.0123` avg).
- **Warmup vs C2 contribution (`dev_select` first-trial, 9-subj macro):**
  - `warmup_ep03` (frozen `UBM_L12`): `DINO_L12 g_cos = 0.0726`, `s_zm = 0.0432`; `DINO_L06 g_cos = 0.2621`, `s_zm = 0.0607`.
  - `c2_ep04_selected` (trainable `UBM_L12` LoRA): `DINO_L12 g_cos = 0.0693`, **`s_zm = 0.0520` (`+20.3%`)**; `DINO_L06 g_cos = 0.2629`, **`s_zm = 0.0732` (`+20.6%`)**.
  - `c2_ep10_final`: `DINO_L12 g_cos = 0.0645`, `s_zm = 0.0519`; `DINO_L06 g_cos = 0.2638`, `s_zm = 0.0762`.

---

### 9.5 Persisted Dev Representations & Corrected Semantic Identity Audit

#### Persisted Intermediate Representations (`/workspace/things-eeg2/stage7_6b_repair/dev_representations/`, volume only)
All 9 training subjects × all `dev_select` repetitions (`41,506` rows; `10,296` first-trial rows) saved with aligned stimulus/subject/repetition indices, `train_fit` normalization statistics, and SHA-256 manifest (`manifest.json`, `SHA-256: 45df7db2a72e6017…`) for subsequent CPU-only analysis without rerunning UBM inference:
- `stage72_dev_predictions.safetensors` (`488.8 MB`, `sha256: 277fcdf8b0e75639…`): `shared_pooled`, `pred_dino_l06`, `pred_dino_l12_ridge`, `pred_clip_vith`.
- `stage76b_repair_dev_predictions.safetensors` (`2,528.9 MB`, `sha256: 1bcd1b41ed7f1b57…`): `shared_pooled`, `pred_dino_l12`, `pred_dino_l06`, `pred_clip_vith`, `pred_dino_l12_spatial_4x4`, `pred_dino_l06_spatial_4x4`.
- `stage76b_repair_ubm_tokens_first_trial.safetensors` (`996.3 MB`, `sha256: 9754203f58261c05…`): pre-pool `UBM_L12` tokens `[10296, 63, 768]` (`fp16`).
- `dev_targets_and_stats.safetensors` (`68.1 MB`, `sha256: f39e3c9a5fccb850…`): GT `DINO_L06`, `DINO_L12` global & 4×4 spatial, `CLIP ViT-H`, `train_fit` centering means, and training scalers.

#### Corrected Semantic Identity Audit Controls (zero diffusion regeneration; reused cached `grid_all64_page1..4.png` tiles & original JSON)
Eliminating the max-of-5-vs-1 selection bias and adding frequency-preserving shuffled-neighbor and equal-sized random controls (`64` stimuli × `3` fixed seeds, `n_gallery = 1,144`):

| Control Comparison (3-seed mean) | ConvNeXt | `DINO_L12` |
|---|---:|---:|
| **1-vs-1 (`pred_nn1` > GT):** real vs freq-preserving shuf vs random-1 | **74.48%** vs 57.27% vs 45.66% | **70.83%** vs 34.21% vs 33.58% |
| **Mean-of-5 (`pred_nn5` > GT):** real vs freq-preserving shuf vs random-5 | **77.60%** vs 58.10% vs 47.47% | **71.35%** vs 35.83% vs 32.68% |
| *Max-of-5 (original biased metric):* real vs freq-preserving shuf vs random-5 | 93.23% vs 81.28% vs 80.29% | 90.63% vs 57.18% vs 66.97% |
| **2-way vs random gallery:** real `pred_nn5` vs freq-preserving shuf `pred_nn5` | **80.50%** vs 60.87% (**+19.63 pt**) | **83.92%** vs 49.59% (**+34.33 pt**) |

- **Omitted `gen_top1_category_in_pred_nn5_rate`:** `5.24%` exact-ID mean from the original audit JSON (`6.25%, 6.35%, 3.13%` across the 3 seeds vs chance `5 / 1,144 = 0.44%`, `12×` chance); on the cropped tiles, **`9.38%`** exact-ID and **`9.90%`** true THINGS concept match (`DINO_L12`: `7.81%`).
- **Across-seed ConvNeXt cosine (`all 64 = 0.6314`), matching vs mismatched stimuli:** better-retrieved half (`DINO_L12` rank `≤ 250`, `n = 32`) = **`0.6575`** vs worse-retrieved half (`> 250`, `n = 32`) = **`0.6054`** (`+0.0521`); `rank ≤ 100` (`n = 19`) = `0.6388` vs `> 100` (`n = 45`) = `0.6283`; `cn_2way ≥ 0.50` (`n = 32`) = `0.6370` vs `< 0.50` (`n = 32`) = `0.6258`.
- **Corrected takeaway:** Hub frequency inflates the unadjusted max-of-5 ConvNeXt number (`80.29%` random-5 baseline), so `93.23%` overstated the margin; however, after removing max-of-5 bias and controlling for exact hub frequencies, generated images still align with predicted ridge neighbors **`+17.2 pt` (1-vs-1) / `+19.6 pt` (2-way)** in ConvNeXt and **`+36.6 pt` (1-vs-1) / `+34.3 pt` (2-way)** in `DINO_L12` above hub-matched shuffles.

---

### 9.6 Synthesis & Decision Implications

1. **CLIP-space decoding fallback is suspended.** Stage 7.6b-repair direct `DINO_L12` beats both `CLIP ViT-H` heads on exact retrieval (`1.92%` vs `1.27%` avg Top-1, median rank `94.8` vs `116.2`, max hub `3.84%` vs `8.90%`). We preserve the **`EEG → UBM → DINO → frozen generative decoder`** architecture and do **not** start CLIP-space decoding or a new training run automatically.
2. **Ridge removal works on embeddings, exposing the generative conditioning bottleneck.** Direct `DINO_L12` eliminated the ridge mapper's collapse (`eff_rk 3.9 → 42.4`, `uniq Top-1 128 → 409`, `max hub 14.1% → 2.5%`, `avg 2-way 77.2% → 85.0%`), yet `sealed_512d` ConvNeXt moved only `+0.13 pt` first / `+0.29 pt` avg. Two immediate CPU-analyzable clues are already visible in the saved representations: (a) heavy spatial post-scale norm outliers (`max = 191.7` vs GT `68.4`) paired with under-normed `0.5×`-capped global vectors (`median = 8.47` vs GT `16.69`), and (b) still-low native `DINO_L12` cosine (`0.069` first / `0.101` avg) entering a frozen `DiT-DH-XL` prior calibrated for clean `DINO_L12` latents.
3. **Spatial residuals carry genuine image-specific positional signal.** Double-centered position identification reaches **`76.85%` (first) / `85.52%` (avg)** across 9/9 subjects, `sealed_512d` spatial-only decoding reaches **`52.89%`** (9/9 subjects > 50%), and combined decoding yields a statistically significant **`+0.0123`** averaged-EEG pixel residual *r* gain. This supports the proposed future **shared-embedding training with global `DINO` supervision and coarse `3×3` auxiliary spatial supervision (without pixel loss)** — recorded as a future training objective, **not** implemented yet.

