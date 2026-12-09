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
