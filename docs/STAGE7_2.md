# Stage 7.2 — Dual-teacher CLIP ViT-H auxiliary on EEG AttentivePool

**Status:** Complete (smoke + full λ=0.25 + λ=0 control on RunPod `NVIDIA RTX PRO 4500 Blackwell`, pod `9iyibjvt37m2m0` stopped).  
**Branch:** `dev/ubm-minimal`  
**Volume artifacts:** `/workspace/things-eeg2/stage7_2_dual_teacher/run/` (+ `stage7_2_lam0/run/`) on network volume `jbezk2z5k3`  
**Wall time:** λ=0.25 **9269.6 s**; λ=0 **9242.0 s**; peak VRAM ≈ 10.1 GiB

**Artifacts**
- Report (locked): [`docs/assets/stage7_2/stage7_2_report.json`](assets/stage7_2/stage7_2_report.json)
- Report (λ=0 control): [`docs/assets/stage7_2/stage7_2_lam0_report.json`](assets/stage7_2/stage7_2_lam0_report.json)
- Code: `src/mindseye/stage7_2_dual_teacher.py`, `scripts/run_stage7_2_dual_teacher.py`, extensions in `stage7_1_unified_base.py` / `run_stage7_1_unified_base.py`
- Tests: `tests/test_stage7_2_dual_teacher.py` (25 CPU tests with Stage 7.1 suite)
- Grids:
  - [`stage7_2_grid_cohort_12_preview.jpg`](assets/stage7_2/stage7_2_grid_cohort_12_preview.jpg)
  - [`stage7_2_grid_random_cohort_12_preview.jpg`](assets/stage7_2/stage7_2_grid_random_cohort_12_preview.jpg)

---

## Executive Verdict

1. **Dual-teacher aux is adopted at `λ_clip=0.25`.** CLIP ViT-H first-trial pairwise 2-way on `dev_select` reaches **78.53%** (independent best CLIP ViT-H ckpt = C2 ep9). DINO recon ConvNeXt 2-way (train macro, first-trial locked) is **56.75%** vs Stage 7.1’s **56.90%** (Δ **−0.15 pts**, well inside the ≤1 pt guard).

2. **DINO reconstruction path is preserved.** Mapper still consumes DINO `reg` only; frozen DiT/RAE unchanged. Avg locked ConvNeXt **58.31%** matches Stage 7.1; beats shuffled (**49.52%**, Δ **+8.79 pts**, CI excl. 0) and ridge (**50.01%**).

3. **CLIP space is a true OpenAI/IP-Adapter ViT-H gallery**, not Meta `ClipLoss` on L06. Historical `clip_*` metrics remain DINO-retrieval aliases; new keys are `clip_vith_*`.

4. **Locked decode config mirrors 7.1:** `g_frac=0.50`, `s_frac=1.00`, **strength=0.20**, scales `g≈5.69`, `s≈12.08`.

---

## Design

```
EEG tokens → AttentivePool
  ├─ dino_ret (clip_proj)  → ClipLoss vs L06
  ├─ dino_reg (reg_proj)   → CanonicalDINO vs L06 → ridge mapper → frozen DiT+RAE
  └─ clip_vith_proj 768→1024 → ClipLoss(+cosine) vs ATM ViT-H bank
```

CLIP bank: digest-gated from `atm-train.pt` (`img_features` 1024-d), coverage 100% over Stage 7.1 IDs; dedicated `TargetStandardScaler` (not mixed with L06).

---

## Pipeline (locked λ=0.25)

| Phase | Role | Outcome |
|---|---|---|
| CLIP bank | ATM + digest gate | 14415 IDs, dim 1024, coverage 1.0 |
| C1 | Head (+CLIP aux) frozen LoRA | — |
| C2 | LoRA + affine + triple head | Post-hoc recon **C2 ep9** (ret 0.804, native cos 0.228); DINO clip ckpt **0.823**; CLIP ViT-H ckpt **0.785** |
| D | Nested OOF weighted ridge on DINO `reg` | 1830 imgs / 11198 obs; α_g=100, α_s=10 |
| E | Gain × strength | Locked **(0.50, 1.00) @ 0.20** |
| F | verify_512 + CIs + grids | See macros |

---

## DINO / recon space (verify_512, train subjects)

| Regime | ConvNeXt 2-way | Pixel residual r | SSIM |
|---|---:|---:|---:|
| `neural_avg_locked` | **0.5831** | 0.158 | 0.207 |
| `neural_first_locked` | **0.5675** | 0.123 | 0.205 |
| `neural_avg_s0` | 0.5198 | **0.188** | **0.285** |
| `neural_first_s0` | 0.5191 | 0.142 | 0.274 |
| `ridge_single_locked` | 0.5001 | −0.001 | 0.144 |
| `neural_avg_shuffled` | 0.4952 | 0.000 | 0.159 |
| `neural_first_shuffled` | 0.4983 | 0.002 | 0.165 |

Transfer `sub-10` first-trial locked ConvNeXt 2-way **0.552** (shuffled 0.493).

### Paired CIs (neural − comparator)

| Contrast | ConvNeXt Δ | Pixel residual Δ |
|---|---|---|
| locked − ridge | **+0.067** `[+0.058,+0.077]` excl. 0 | **+0.124** `[+0.104,+0.144]` excl. 0 |
| locked − s0 | **+0.048** `[+0.037,+0.060]` excl. 0 | −0.018 `[−0.027,−0.010]` excl. 0 |
| locked − shuffled | **+0.069** `[+0.061,+0.078]` excl. 0 | **+0.121** `[+0.101,+0.142]` excl. 0 |

---

## CLIP ViT-H space

| Metric | Value |
|---|---|
| Best CLIP ViT-H `dev_select` first-trial std pairwise 2-way | **0.7853** (C2 ep9) |
| Best DINO L06 ClipLoss retrieval (historical `clip_*`) | **0.8229** (C2 ep9) |
| Aux loss | `λ_clip * (ClipLoss_y + 0.25 * cosine)` with `λ_clip=0.25` |

Smoke λ=0.25 (2 pilots, 1 epoch): CLIP ViT-H 2-way ≈ 0.51 (near chance — expected under smoke).

---

## Ablation & decision rule

| Condition | CLIP ViT-H pair (dev_select) | ConvNeXt first locked | ConvNeXt avg locked |
|---|---:|---:|---:|
| Stage 7.1 baseline (no CLIP head) | — | 56.90% | 58.31% |
| Stage 7.2 `λ=0` control (head present, aux off) | **49.87%** (chance) | **56.90%** | **58.31%** |
| Stage 7.2 `λ=0.25` (locked) | **78.53%** | **56.75%** | **58.31%** |

**Rule:** adopt aux if CLIP retrieval improves and DINO recon ConvNeXt 2-way does not drop by >1 pt (train macro, first-trial locked).  
**Decision: adopt `λ_clip=0.25`.** CLIP ViT-H pairwise +28.7 pts vs λ=0; recon drop vs λ=0/7.1 = **0.15 pts** (avg locked unchanged).

---

## Explicit non-goals (held)

- Talk2DINO / DINOv2-Meets-Text target swap  
- DINOv3 backbone swap  
- Conditioning adapters / diffusion training / visual PCA / L02 re-enable  

---

## Reproduce

```bash
# Smoke
python scripts/run_stage7_2_dual_teacher.py --smoke --lambda-clip 0.25

# Full locked
python scripts/run_stage7_2_dual_teacher.py --lambda-clip 0.25 \
  --output-dir /workspace/things-eeg2/stage7_2_dual_teacher

# λ=0 control
python scripts/run_stage7_2_dual_teacher.py --lambda-clip 0.0 \
  --output-dir /workspace/things-eeg2/stage7_2_lam0
```
