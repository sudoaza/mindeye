# RunPod execution environment (Stages 2–3)

Run model downloads, feature extraction, bank preparation, training and evaluation **on RunPod**. The laptop has no GPU; keep local work to editing and lightweight checks below **10 GB disk / 4 GB RAM**.

Active roadmap: complete **Stage 2** (frozen-UBM ridge retrieval gate) and **Stage 3** (direct spatial RAE reconstruction) on RunPod, then **Stage 4** (OpenBCI 32-channel, 256 Hz). Stage 5 (narrative listening) is dropped for now.

## Fresh-pod workflow (host-capacity resilient)
RunPod pods frequently cannot restart when their host's GPUs are occupied. Keep code, `.venv-ubm`, `HF_HOME=/workspace/hf_cache`, data, and outputs on the persistent network volume (`/workspace`, `jbezk2z5k3` in `EUR-IS-1`) so any new pod in `EUR-IS-1` picks up immediately:

1. **Fast check (~1–2 s, no model loads):**
   ```bash
   bash scripts/pod_bootstrap.sh
   ```
   Verifies GPU/CUDA, `.venv-ubm`, raw NOD FIF/event/JPEG sample counts (`sub-01` runs `1–32` and `67,000` declared candidates), portable baseline, extracted run shards, merged EEG, pooled RAE bank headers, and Stage 2 lock/gate status.
2. **Catch-up (downloads/generates only missing items):**
   ```bash
   bash scripts/pod_bootstrap.sh --catch-up
   ```
   Syncs missing NOD EEG/stimuli from OpenNeuro S3, extracts missing EEG runs (`extract-missing`), merges all 32 runs, and verifies/builds the pooled RAE bank. Stops before validation/test so the locked one-shot test is never consumed automatically.
3. **Explicit validation and one-shot test:**
   ```bash
   make stage2-validate
   make stage2-test
   ```
4. Retrieve small reports (`gate.json`, `metrics.json`, `bootstrap.json`) and stop/terminate the GPU pod immediately once done.

## Which GPU and which location (reviewed Dec 24, 2026)

From billing, stage reports and past sessions. Hours are billed hours since October 2026, assigned to a GPU by hourly price. Speed is Stage 8 online training.

| GPU | Memory | Price | Our use | Speed | Verdict |
|---|---|---|---|---|---|
| RTX 4090 | 24 GB | $0.89/h | 54 h | 43-48 updates/s (compiled DiT); LoRA training 51 without DiT, 27 with it | **First choice.** Often sold out. One model process only. |
| RTX PRO 4500 Blackwell | 32 GB | $0.72/h | 28 h, Stages 7.0.5-7.2 | not measured on Stage 8 | **Second choice.** No failure on record, more memory, cheaper. |
| A100 SXM 80 GB | 80 GB | $2.19/h | 52 h | about 18 updates/s, before DiT compilation | Only when more than 32 GB is needed, or nothing else is free. One host failed. |
| L4 | 24 GB | $0.69/h | 45 h | 12.9 updates/s, before DiT compilation | The slow one. Fine for small jobs, no margin for live use (246 of 250 ms). One host failed. |
| RTX 5090 | 32 GB | $1.39/h | requested twice, never obtained | unknown | Worth trying; benchmark first. |
| RTX 5080 | 16 GB | not in Secure Cloud | none | unknown | Avoid: Stage 8 training already peaks at 12.4 GiB. |
| CPU `cpu5g`, 8 vCPU, 32 GB | - | $0.368/h | caching, inventories | - | Use for everything that needs no GPU. |

The speeds before and after compilation are not directly comparable: compilation alone doubled the DiT (193 to 377 images/s on the 4090).

**Location: `EUR-IS-1`.** The volume `jbezk2z5k3` can only be mounted there, and all runs since Stage 6 used it. It does run out of GPUs (evening of Dec 23: L4, 4090, L40S and RTX 6000 Ada all refused). Earlier work in `EU-RO-1` met repeated A100 shortages, and a pod without a fixed location once landed in `EU-SE-1`, away from its volume. Always set `dataCenterIds`. Another location would need a second volume and a full copy of the data.

Stock listings are only a hint: a type shown as available can be refused a minute later. Go down the list above instead of retrying one type.

When every type is refused, create the pod with the `queue` option. On Dec 24 all 13 types tried were refused for about 25 minutes, and a queued RTX 4090 arrived a few minutes later. Meanwhile a `cpu5g` pod can run small evaluations: one pass over all live windows took 30 minutes there and 20 seconds on the 4090.

### Where we ran out of memory

| Where | Cause | Rule |
|---|---|---|
| Stage 8.1 `rules`, 4090 | All 16 tokens kept for every window, one was used | Keep only what is scored on the GPU |
| Stage 8.1b flow audit, 4090 | Second model process beside training | One model process per 24 GB card |
| Stage 6.7 evaluation, 4090 | **System memory:** 50 GB of temporary tensors against a container limit of 57.7 GiB; the process vanished without an error, while `free` showed the 251 GiB of the host | Read the limit in `/sys/fs/cgroup`, not `free` |
| ZUNA caching, A100 | 187 GiB requested at once (archived code) | A larger card does not fix a wrong batch size |
| `/workspace` quota, several times | `df` shows the whole cluster, not our quota | Check the size with `get-network-volume` |

### Where we stalled

| Symptom | Cause | Rule |
|---|---|---|
| Minutes without any log line after the start | Python and model weights are read from the network volume (MooseFS) | Wait; process state `request_wait_answer` is this, not a hang. |
| Hours in image loading or path checks | One network call per small file (about 0.3 s per JPEG when cold) | Copy or unpack to `/tmp` first; read in parallel; never `stat` or `du` in bulk |
| Very slow writes or random reads of large arrays | Memory-mapped files on the volume | Write to `/tmp`, then copy whole files |
| CPU at 1600%, GPU at 0% | OpenBLAS starts one thread per host core (128) on a quota of about 14 | `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=8` |
| SSH call never returns | Background job keeps the session open | `setsid nohup ... > log 2>&1 < /dev/null &` |
| Several minutes at the first evaluation | DiT compilation | Expected once per process |
| Pod is `RUNNING` and billed, but has no SSH address; the system log repeats `failed to register layer ... file exists` | Corrupt image layer on that host | Read the system log after 3 minutes. Change the image with `update-pod` to one with another base: `runpod/pytorch:1.6.0-cu1281-torch280-ubuntu2204` worked with our environment (it has `/usr/bin/python3.12`), other `ubuntu2404` tags failed on the same layer |
| Evaluation with images takes hours | An image was rendered for every window, not only the scored ones | Roll out without images, then call `run_stage8_1.render` on the scored states |
| `GPU requires reset` at start | Broken host | Delete the pod and create a new one |
