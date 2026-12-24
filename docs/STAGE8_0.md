# Stage 8.0: INMORTAL v1 pilot

## Summary

- **The stream works end to end.** Raw EEG goes in, all three recurrent levels run with their own generated feedback, and an image comes out every 250 ms. States stay finite over 240 updates and injected errors fade within a few updates.
- **It learned a weak signal.** On 274 held-out images from two subjects, pairwise identification of the DINO state rose from 51.6% to 55.3% (standard error 1.6). Shuffled EEG gives 49.5%, removed EEG 49.9%.
- **Recurrence and feedback show no benefit yet.** Stateless 55.2%, recurrent 54.9%, INMORTAL 55.3%.
- **Generated images are not usable.** Reconstruction identification is 51.1% (standard error 1.7), so chance level.
- **Projected full training: about 25-28 h and $18-20 on an L4.** It has not been started.

### Problems and limits

1. **The target timing does not match the pretrained readout.** The specified rule asks for the image shown 230-430 ms before the window end. The pretrained readout describes the image shown 500-550 ms before it. The pilot only partly moved this response.
2. **The online phase was not a test of online training.** After cached warmup INMORTAL was at 55.1%, after 160 online batches at 55.3%. One cosine schedule covered both phases, so it had almost finished when the online phase began: the mean LoRA learning rate there was 3.6e-7. An earlier version of this report concluded that online training "added nothing"; the pilot cannot support that. Stage 8.1 corrects it.
3. **Sequences are short.** The mean is 2.6 updates and only 3.2% of segments reach the configured 8. Images change every 200 ms, so no image persists across updates.
4. **Real time has no margin on the L4.** Mean 246 ms, maximum 249.6 ms, budget 250 ms, over 17 updates.
5. **Causal preprocessing costs signal.** The pretrained readout keeps about 77% of its global cosine compared with zero-phase filtering.
6. **Isolation is not absolute.** The causal filter runs through reserved responses; 0.29% of its energy lies more than 500 ms back.
7. **Pilot defects, fixed afterwards.** Calibration ran without image feedback, and unfinished warmup gradients could enter the first online step. The history measurements below are the corrected ones.
8. **The full `pilot.json` and `alignment.json` were lost.** They were on container disk when the pod auto-stopped. `pilot_log.txt` keeps the headline numbers; the loss trace, per-loss gradient tables and corrected alignment data would need a rerun. The checkpoint is safe.

## Data

| | Train | Development |
|---|---|---|
| Continuous segments, nine subjects | 37,922 | 5,137 |
| Updates | 99,648 | not totalled here |
| Supervised updates | 98,950 | 1,461 (`dev_select`) |
| Images | 11,275, including all 2,125 unused | 836 |

- A sequence is one uninterrupted piece of one recording. State resets between pieces. No retained window contains reserved samples.
- 35% of segments have one update and no history. Using `warmup_steps=2` as a loss mask would remove 63% of the supervision, so every update is supervised.
- All 180 recordings are cached as causal 200 Hz signals (4.9 GB) in `/workspace/things-eeg2/stage8_0`, with SHA-256 checked. Raw files were deleted after conversion. The volume was enlarged from 200 to 210 GB.

## Pilot results (sub-01, sub-02)

| Condition | DINO global cosine | DINO pairwise | Spatial pairwise | Reconstruction pairwise |
|---|---|---|---|---|
| INMORTAL before training | 0.0050 | 51.6% | 50.1% | 50.1% |
| Stateless | 0.0142 | 55.2% | 51.1% | 51.2% |
| Recurrent | 0.0145 | 54.9% | 50.5% | 51.3% |
| INMORTAL | 0.0154 | 55.3% | 50.7% | 51.1% |
| INMORTAL, shuffled EEG | 0.0000 | 49.5% | 48.7% | 49.7% |
| INMORTAL, EEG removed | 0.0031 | 49.9% | 49.0% | 49.9% |

- Two noise seeds agree at cosine 0.980 with image feedback on.
- Relative error after a wrong state, updates 0 to 5: DINO 1.27, 0.49, 0.19, 0.08, 0.04, 0.02; image 0.84, 0.46, 0.23, 0.10, 0.05, 0.02.
- Exact-concept identification and blind recognition were not measured.

![Live stream](assets/stage8_0/live_stream.jpg)

![Pilot](assets/stage8_0/pilot.png)

## Compute (NVIDIA L4, $0.69/h)

| Phase | Updates/s | Peak GPU memory |
|---|---|---|
| Warmup cache with DiT feedback | 14.1 | 13.2 GiB |
| Cached warmup training | 133 | 10.0 GiB |
| Online training | 12.9 | 12.9 GiB |
| Live stream | 4.1 | 17.7 GiB |

One online epoch over nine subjects is 99,648 / 12.9 = 2.15 h.

| Plan, 12 epochs | Training | With validation and final evaluation (estimated) | Cost |
|---|---|---|---|
| 2 cached + 10 online | 23.9 h | about 26 h | about $18 |
| 12 online | 25.7 h | about 28 h | about $19 |

Patience 4 may end the run earlier. Other GPUs were not measured.

## Missing for the full run

- The 12-epoch loop with validation, patience and checkpoints on the volume.
- Exact-concept identification, blind recognition and the remaining final evaluation.
- Targets must be rebuilt (about 13 minutes); they were on container disk.

## Recommendation

Do not start the full run yet. First compare the 230 ms rule with a 500 ms rule using cached warmup only, without the DiT. That phase is about ten times faster than online training. Then check whether NOD, or another dataset with longer image presentation, can supply sequences in which visual persistence matters.

## Addendum, Dec 23 (storage, timing code, deferred run)

- The volume was grown from 210 to 260 GB (verified by read-back). Volumes cannot shrink.
- The timing comparison is implemented and pushed: `min_age` parameterizes spans and targets (default 230 ms unchanged), and the `timing` phase trains warmup-only (no DiT) for 230 and 500 ms with identical budget, writing `timing.json` after each rule. Focused tests pass (16 in `test_stage8_0.py` + `test_things_eeg2.py`).
- The run itself has not happened yet. On the evening of Dec 23, EUR-IS-1 had no capacity for a pod attached to this volume (L4, RTX 4090, L40S and RTX 6000 Ada on Secure Cloud and RTX 4090 on Community were all rejected), although fleet probes showed Low stock for some types in other data centers. No pod was created and no GPU charge was made; the balance is $30.52.
- The `timing` phase was removed in Stage 8.1. To reproduce it, check out commit `930e0a7` on a pod with this volume attached:

  ```bash
  cd /workspace/mindeye-ubm && git checkout 930e0a7
  .venv-ubm/bin/python scripts/run_stage8_0.py --phases targets timing --smoke \
    --scratch /workspace/things-eeg2/stage8_0 --out-dir /workspace/things-eeg2/stage8_0/out_timing
  ```

  Expect roughly 40-60 minutes on an L4-class GPU, including rebuilding `targets.pt`.
- NOD check, partial: our Stage 3 docs record NOD presentations as 800 ms followed by fixation, so one image spans about three 250 ms updates. A single-subject NOD subset (sub-01, ImageNet session, 441 MB) is in local `data/raw/nod`; the remaining subjects would need downloading, and no NOD stream has been built for INMORTAL yet.
- Full training has still not been started.

## Timing comparison: 230 ms vs 500 ms (sub-01, sub-02, warmup-only, no DiT)

Ran on 1x `NVIDIA A100-SXM4-80GB` ($2.19/h, ~18 min total including `targets.pt` rebuild, ~$0.63; pod terminated immediately). Identical 2-epoch warmup budget, seed, and causal cache; results saved in `docs/assets/stage8_0/timing.json`.

| Target min age | Mode | Global cosine (before -> after) | Global pairwise (before -> after) | Spatial pairwise (before -> after) | Dev images |
|---|---|---|---|---|---|
| 230 ms | Stateless | 0.0033 -> 0.0083 | 51.1% -> 52.8% | 50.4% -> 50.3% | 274 |
| 230 ms | Recurrent | 0.0047 -> 0.0092 | 51.6% -> 53.1% | 50.2% -> 50.2% | 274 |
| 500 ms | Stateless | 0.0167 -> 0.0273 | 55.5% -> 59.6% | 55.4% -> 55.4% | 226 |
| 500 ms | Recurrent | 0.0177 -> 0.0294 | 56.1% -> 59.9% | 55.2% -> 54.3% | 226 |

- **500 ms scores higher** (59.9% against 53.1% pairwise). This is not a paired estimate: the two rules were scored on different images (226 and 274), windows and galleries, and the 500 ms model already started 4.5 points higher. An earlier version of this report said "wins clearly, +6.8 points", which overstated it. The direction agrees with the pretrained readout's 500-550 ms response. Stage 8.1 compares target rules on the same predictions, windows and gallery.
- `targets.pt` (875 MB) is now saved on the volume at `/workspace/things-eeg2/stage8_0/targets.pt`.
- **NOD on volume:** `/workspace/mindeye/data/raw/nod` already holds `sub-01`, `sub-02`, and `sub-03` (800 ms stimulus presentations). `sub-03` is reserved (`docs/STAGE6.md`) and is not used.
