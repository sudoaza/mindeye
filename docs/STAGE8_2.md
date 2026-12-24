# Stage 8.2A — continuous dataset at 100 ms

500 ms windows every 100 ms (125 ms is the fallback), recurrent state carried between training chunks. No model was trained. Sealed and reserved identities are unchanged; NOD sub-03 was not read.

**Result**

- The streams are ready: 11.3 h of THINGS (nine participants) and 1.75 h of NOD (sub-01, sub-02) for training.
- **THINGS cannot teach long memory.** Its longest uninterrupted stretch is 4.7 s even without any isolation, because the experiment pauses. With isolation the typical stretch is 0.9 s. NOD gives stretches of three minutes.
- **A chronological THINGS split does not separate images.** The held-out runs show every THINGS training image, and about 94% of what they show also appears in the training runs of the same participant.

## Usable data

| Split | Hours | Segments | Longest | Presentations with a target | Supervised updates, 100 ms | 125 ms | 250 ms |
|---|---|---|---|---|---|---|---|
| THINGS training, current policy | 11.32 | 41,959 | 4.55 s | 107,784 | 219,003 | 178,824 | 99,069 |
| THINGS development | 1.69 | 5,594 | 4.55 s | 1,635 | 3,367 | 2,724 | 1,493 |
| NOD training, sub-01 and sub-02 | 1.75 | 35 | 181.95 s | 4,147 | 21,788 | 17,428 | 8,741 |
| NOD validation | 0.40 | 8 | 180.16 s | 947 | 4,989 | 3,982 | 1,999 |

100 ms gives 2.2 times as many supervised THINGS updates as 250 ms, but neighbouring windows share 80% of their EEG. In THINGS sub-01 the number of presentations with a target grows only from 12,520 to 13,717.

Hours inside segments of at least:

| Split | 0.5 s | 1 s | 2 s | 4 s | 8 s |
|---|---|---|---|---|---|
| THINGS training, current policy | 11.32 | 5.93 | 1.19 | 0.02 | 0 |
| NOD training | 1.75 | 1.75 | 1.75 | 1.75 | 1.75 |

State resets in training, sub-01: THINGS 58 per minute (22 at a protected image, 36 at a start or pause), NOD 0.33 per minute.

## Other THINGS splits (metadata only)

| Policy | Hours | Hours in segments of 4 s or more | Presentations |
|---|---|---|---|
| Current: protected images cut out | 11.32 | 0.02 | 107,784 |
| Whole runs held out, all existing identities protected | 7.50 | 0.01 | 71,288 |
| Simulation: whole runs held out, their images and sealed images protected | 0 | 0 | 0 |
| Simulation: whole runs held out, only sealed images protected | 19.45 | 6.74 | 271,996 |
| Upper bound without isolation | 38.18 | 38.16 | 409,855 |

The fourth policy has the most data, but its held-out runs repeat training images, so it would measure recognition of known images. It was simulated only.

## Training lanes

Four parallel lanes, chunks of 2 s (20 updates at 100 ms, 8 at 250 ms), a fixed random 20% of segments at 250 ms, grid start rotating over 0, 25, 50 and 75 ms. State is detached and carried between chunks and cleared only at a new segment. One real epoch:

| Stream | Segments | Updates | Supervised | Chunk starts that continue a state | Median updates per segment | Padding |
|---|---|---|---|---|---|---|
| THINGS sub-01 | 4,843 | 24,031 | 23,886 | 1,080 | 3 | 13% |
| THINGS sub-02 | 4,647 | 19,858 | 19,730 | 860 | 3 | 15% |
| NOD sub-01 | 18 | 29,030 | 10,072 | 1,610 | 1,790 | 19% |
| NOD sub-02 | 17 | 26,139 | 9,097 | 1,519 | 1,788 | 27% |

## Checks

- No window or forecast target touches a protected response, in all four streams.
- Every update is scheduled exactly once.
- Forecast targets reach at most 100 ms beyond the window, never past the next window.
- Tests: chunked and uninterrupted rollouts give the same states; fixation does not reset; forecast targets stay inside their segment.
- 17,794 image files compared by content and by decoded pixels: no two are identical, so none is in training and validation. Reserved and sealed THINGS images were not opened. Resized or edited copies would not be found this way.

## Default architecture from 8.2 on

EEG to UBM diffusion to DINO diffusion, with DINO fed back to UBM. Images are rendered from the DINO state and never influence decoding.

| Mode | Own history | DINO to UBM | Image to DINO |
|---|---|---|---|
| `stateless` | no | no | no |
| `recurrent` | yes | no | no |
| `inmortal` (default) | yes | yes | no |
| Legacy: `image_input=True, image_feedback=True` | yes | yes | yes |

- UBM history, DINO history and DINO to UBM can also be switched off one by one (`Mode`).
- New models have no weights for image input. Checkpoints up to 8.1c need `image_input=True`.
- DiT and RAE load when something is rendered for the first time. Training loads neither.
- Tested: rendering on or off and other renderer noise give bit-identical UBM and DINO states; the legacy setting reproduces the previous code bit for bit.
- **Latency of one live update, RTX 4090, without filtering and rendering: 50 ms median, 53 ms at the 95th percentile, 72 ms at worst.** 100 ms is feasible on this card. The L4 was not measured.
- Not built yet: the cache for frozen UBM tokens and the independent renderer at 250 ms. Only clean windows can be cached; the corrupted training input is drawn anew each time.

## Consequence for 8.2B

Persistence and transition detection should be learned on NOD. THINGS adds image variety within one to four seconds of context.

Reproduce (CPU pod): `python scripts/run_stage8_2.py --config configs/stage8_2.yaml --phases inventory lanes verify --smoke --scratch /workspace/things-eeg2/stage8_0 --out-dir /workspace/things-eeg2/stage8_2`. Reports: `docs/assets/stage8_2/`.
