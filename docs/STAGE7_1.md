# Stage 7.1 — Unified Base RAE Reconstruction (EEG → 256×256)

**Status:** Complete (smoke + full run verified on RunPod `NVIDIA RTX PRO 4500 Blackwell`, pod `g9q9gspzwaqg5g` stopped → `EXITED`).  
**Branch:** `dev/ubm-minimal`  
**Volume artifacts:** `/workspace/things-eeg2/stage7_1_unified_base_v2/run/` on network volume `jbezk2z5k3`  
**Wall time:** 9049.5 s (~2.5 h); peak VRAM ≈ 10.1 GiB; decode throughput ≈ 23 img/s @ bs=8–16

**Artifacts**
- Report: [`docs/assets/stage7_1/stage7_1_report.json`](assets/stage7_1/stage7_1_report.json)
- Code: `src/mindseye/stage7_1_unified_base.py`, `scripts/run_stage7_1_unified_base.py`, `tests/test_stage7_1_unified_base.py` (15 CPU tests)
- Grids:
  - [`stage7_1_grid_cohort_12_preview.jpg`](assets/stage7_1/stage7_1_grid_cohort_12_preview.jpg)
  - [`stage7_1_grid_random_cohort_12_preview.jpg`](assets/stage7_1/stage7_1_grid_random_cohort_12_preview.jpg)
  - [`phase_d_mapper_diagnostics_grid_preview.jpg`](assets/stage7_1/phase_d_mapper_diagnostics_grid_preview.jpg)

---

## Executive Verdict

1. **Frozen DiT-DH-XL + Base RAE recovers stimulus-specific structure from neural L06→native mapper latents.**  
   Train-macro ConvNeXt 2-way on verify_512 (first-trial locked): **56.90%** vs shuffled **49.66%** (Δ **+7.25 pts**, CI excl. 0, 9/9 subjects). Averaged locked: **58.31%** vs shuffled **49.57%** (Δ **+8.74 pts**).

2. **Learned dual-head pipeline beats Stage 7.05 regime-7b ridge under matched IDs.**  
   `neural_first_locked − ridge_single_locked` ConvNeXt 2-way Δ **+6.76 pts** (CI `[+5.73, +7.79]`, 9/9). Pixel residual Δ **+0.129** (CI excl. 0).

3. **Locked diffusion strength helps recognition but trades pixel/SSIM vs s=0.**  
   Locked config: `g_frac=0.50`, `s_frac=1.00`, **strength=0.20**, scales `g=5.76`, `s=12.17` (spatial uncapped).  
   vs s=0: ConvNeXt Δ **+5.0 pts** (first) / **+6.4 pts** (avg), both excl. 0; pixel residual and SSIM favor s=0 (negative Δ excl. 0).

4. **Oracle Base RAE (no DiT) is essentially perfect** on the same 512-image cohort: ConvNeXt 2-way **100%**, pixel residual **r=0.899**, SSIM **0.602** — confirming decode/eval plumbing.

5. **Scope held:** Base+registers only; DiT/RAE frozen; no Large/Small/visual PCA/L02/adapters/diffusion training. PCA used only for historical ridge reproduction.

---

## Pipeline (locked)

| Phase | Role | Outcome |
|---|---|---|
| Splits | Canonical Stage 7.1 + Stage 6.8 `verify_512` + 80/20 `mapper_holdout` | `train_fit=9150`, `readout_train=7320`, `mapper_holdout=1830`, `verify_512=512` |
| C1 | Readout-only dual head | Best ret 2-way **0.798** (ep5) |
| C2 | LoRA + affine + dual head | Best ret **0.803** (ep5); post-hoc recon pick **C2 ep9** (ret 0.803, native cos 0.227); independent clip ckpt **C2 ep9** (clip 2-way **0.822**) |
| D | Nested OOF weighted ridge mapper on all subject×image first trials | 1830 unique imgs / **11198** obs / eff. n **10460**; α_g=100, α_s=10; dev g_cos **0.089**, s4_cos **0.045** |
| E | 9 gain combos @0.10 → top-3 strengths → top-2×3 seeds | Locked **(0.50, 1.00) @ 0.20** |
| F | Paired-seed eval + CI + grids | See macros below |

---

## Phase F macros (verify_512, train subjects)

| Regime | ConvNeXt 2-way | Pixel residual r | SSIM |
|---|---:|---:|---:|
| `neural_avg_locked` | **0.5831** | 0.160 | 0.207 |
| `neural_first_locked` | **0.5690** | 0.125 | 0.205 |
| `neural_avg_s0` | 0.5195 | **0.190** | **0.285** |
| `neural_first_s0` | 0.5193 | 0.145 | 0.274 |
| `ridge_single_locked` | 0.5014 | −0.004 | 0.140 |
| `neural_avg_shuffled` | 0.4957 | 0.000 | 0.159 |
| `neural_first_shuffled` | 0.4966 | 0.002 | 0.165 |
| oracle (no DiT) | **1.0000** | **0.899** | **0.602** |

Transfer `sub-10` first-trial locked ConvNeXt 2-way **0.552** (shuffled 0.497).

### Paired CIs (sign convention: neural − comparator)

| Contrast | ConvNeXt Δ | Pixel residual Δ |
|---|---|---|
| locked − ridge | **+0.068** `[+0.057,+0.078]` excl. 0 | **+0.129** `[+0.108,+0.151]` excl. 0 |
| locked − s0 | **+0.050** `[+0.038,+0.062]` excl. 0 | −0.020 `[−0.029,−0.011]` excl. 0 |
| locked − shuffled | **+0.072** `[+0.064,+0.081]` excl. 0 | **+0.122** `[+0.102,+0.143]` excl. 0 |

---

## Visual inspection

Cohort-12 and random-cohort-12 grids (sub-01) show:

- **Oracle** matches originals (decode sanity).
- **Ridge locked** captures coarse layout/texture but little color semantics.
- **Neural s=0** is soft / low-frequency; **neural locked (s=0.20)** sharpens category-ish structure (color blobs, object silhouettes) with DiT hallucination on hard items.
- **Shuffled** stays near chance textures — consistent with CI vs shuffled.

Mapper diagnostics (128 `dev_calib`): exact native bank / GT residual recompute stay near oracle; GT-L06→mapper and neural-L06→mapper remain well below oracle, as expected for diagnostic-only probes.

---

## Compute notes

- HF auth via volume-local token (`HF_HOME=/workspace/hf`); RAE Base weights ~1.9 GiB; DiT pinned under `stage7_05_feasibility/rae_collections_pinned`.
- Network volume quota **200 GiB** (not the MooseFS cluster free figure); duplicate HF caches were cleared before the full run (~40 GiB headroom).
- Phase F decode upper bound ≈ 1.1 h @ 23 img/s; unit resume + s=0 reuse used.

---

## Reproduction

```bash
cd /workspace/mindeye-ubm
set -a; . /workspace/secrets/hf_env.sh; set +a
export HF_HUB_DISABLE_XET=1 TMPDIR=/workspace/tmp TORCH_HOME=/workspace/torch_cache
PYTHONPATH=.:src:scripts .venv-ubm/bin/python -m pytest -q tests/test_stage7_1_unified_base.py
PYTHONPATH=.:src:scripts .venv-ubm/bin/python scripts/run_stage7_1_unified_base.py --smoke --device cuda
PYTHONPATH=.:src:scripts .venv-ubm/bin/python scripts/run_stage7_1_unified_base.py --device cuda
```
