# Stage 7 — Disproven hypotheses and closed directions

Do not re-try or relitigate these four items without a new, falsifiable mechanism that addresses the failure mode below.

| Disproven / closed | Evidence | Disposition |
|---|---|---|
| **Direct L12 prediction without mapper (Stage 7.4D Option A)** | `sealed_512` (9 subjects, 512 images): ConvNeXt first-trial locked **55.22%** vs Stage 7.2 locked **56.67%**; Δ = **−1.45 pt**, paired 95% CI **[−2.06, −0.84]** (1/9 subjects positive). Averaged trials: 56.57% vs 58.27%, Δ = −1.70 pt, CI [−2.43, −0.95] (0/9 positive). See [STAGE7_4D.md](STAGE7_4D.md). | **Closed.** Removing the ridge mapper makes reconstruction worse. The ridge is doing useful work as a calibrated regularizer, not just acting as a lossy bridge. |
| **All-repetition mapper (Stage 7.3b)** | `sealed_512` (9 subjects, 512 images): ConvNeXt first-trial locked **56.69%** vs first-trial mapper **56.67%**; Δ = **+0.02 pt**, paired 95% CI **[−0.21, +0.22]**. See [STAGE7_3.md](STAGE7_3.md). | **Closed.** Observation count (1.48 mean reps/image vs 1.00) is not the binding constraint on the linear mapper. |
| **Learnable contrastive temperature (Stage 7.3c)** | `dev_select` (9 subjects, 1,144 images): reg single 2-way **79.65%** vs **80.42%** (Δ = −0.77 pt), native cos 0.2191 vs 0.2278, CLIP ViT-H 2-way 74.33% vs 78.53% (Δ = −4.20 pt). See [STAGE7_3.md](STAGE7_3.md). | **Closed.** Worse on every metric. |
| **"Ridge is simply the noisy bottleneck" (naive reading of 7.3a)** | Stage 7.3a showed the linear L06 → L12 bridge loses cosine, but Stage 7.4D disproved the naive fix of deleting it. | **Reframed.** The ridge is both lossy *and* protective; removing it is worse than keeping it. |
| **MLP mapper 768 → 1024 → 12288 (Stage 7.5)** | `sealed_512b` (9 subjects, 512 images): ConvNeXt first-trial locked **56.68%** vs Stage 7.2 locked ridge **56.65%**; Δ = **+0.03 pt**, paired 95% CI **[−0.32, +0.37]** (6/9 positive); pixel r −0.76, SSIM −0.35. See [STAGE7_5.md](STAGE7_5.md). | **Closed.** Mapper nonlinearity is not the binding constraint; the bottleneck is encoder prediction noise / capacity. |

## Frozen production baseline (do not modify while testing Stage 7.5)

**Stage 7.2 locked:** UBM + LoRA → `AttentivePool` → triple head (`dino_ret`, `dino_reg`, `clip_vith` at λ = 0.25) → weighted OOF ridge L06 → L12 → frozen DiT-DH-XL + Base RAE (`g_frac = 0.50`, `strength = 0.20`, `DIT_BATCH = 16`).
- `verify_512`: 56.75% first / 58.31% averaged (Stage 7.2).
- `sealed_512`: 56.67% first / 58.27% averaged (Stage 7.3b A100).
- Open item (not adopted, do not act on): Stage 7.3c LoRA LR 2.0× (one seed, `dev_select` only).
