# MindEye: EEG features for spatial visual reconstruction

MindEye studies whether EEG recorded during visual perception carries enough information to reconstruct the stimulus. This release covers the **inputs** to that experiment: frozen Meta Universal Brain Model (UBM) Base features from NOD-EEG and a separately verified DINOv2 RAE image decoder. It does not train a bridge or generate an image from EEG.

## Run Stages 0–1
Run these commands **inside a RunPod GPU pod**, from the repository root, with Python 3.12 and the NOD development subset on the persistent volume. Use the laptop only for editing and lightweight checks: no local GPU, and move work to the pod if it could exceed **10 GB disk or 4 GB RAM**.

```bash
make setup-ubm PYTHON=python3.12
make test
make smoke-ubm
make prepare-ubm SUBJECTS=sub-01 RUNS=1-8
```

1. Stage 0 identifies the released model assets, records revisions and tests the image decoder on true image latents. An oracle reconstruction uses the stimulus, **not EEG**.
2. Stage 1 aligns stimulus events to continuous recordings, checks electrode geometry and extracts short onset-locked EEG windows with the official processor. The cache contains mean-pooled 768-dimensional EEG features, not visual patches. Images and labels are not encoder inputs.
3. Read `gate.json` and the accompanying evidence under `outputs/ubm/` before deciding whether to evaluate a pretrained predictor or fit a readout. A failed or missing gate is not a scientific result about reconstruction quality.

[Configuration](configs/ubm_nod.yaml) · [Data and artifacts](docs/CHEAT.md) · [Execution environment](docs/INFRA.md) · [Research handover](docs/HANDOVER_UBM.md)

## Verified baseline (2026-12-09)
At `40617ea` both stages passed on local CPU, without training or paid GPU use:

- `outputs/ubm/20261209T172231807955Z_40617ea4_stage0/`: all 682 released RAE tensors verified, including 96 renamed attention tensors. Three real-image oracles decoded to 256×256; pooled round-trip cosines were 0.980–0.987. These are source-image oracles, not predictions or reconstructions of the full display raster. Runtime: 181 s.
- `outputs/ubm/20261209T172547281005Z_40617ea4_stage1/`: 1,000 distinct image presentations across `sub-01` runs 1–8. Epoch identity timestamps matched the cleaned FIF exactly; BIDS onset error was at most 2 ms. No one-second window contained another stimulus onset. Each trial produced 124 neural tokens (62 channels × 2 patches) and one pooled 768-dimensional vector. Eight verified safetensors shards occupy 3,162,560 bytes. Runtime: 448 s.

The reviewed releases contained no compatible pretrained EEG-to-RAE spatial predictor. The next experiment is **one controlled pooled ridge retrieval readout** with a fixed unique-image bank and held-out run blocks. All eight cached runs are training blocks under the declared split; do not use them to claim held-out performance.

## Run Stage 2
GPU extraction and pooled target bank creation require a RunPod GPU pod (`on-pod`); merge and ridge retrieval run on CPU:

```bash
make stage2-eeg-extract BASELINE=/volume/ubm-baseline RUN_DIR=/volume/ubm-runs NOD_ROOT=/volume/nod
make stage2-eeg-merge BASELINE=/volume/ubm-baseline RUN_DIR=/volume/ubm-runs MERGED_EEG=/volume/ubm-eeg
make stage2-bank NOD_ROOT=/volume/nod BANK=/volume/nod_rae_pooled.safetensors
make stage2-validate MERGED_EEG=/volume/ubm-eeg BANK=/volume/nod_rae_pooled.safetensors
make stage2-test MERGED_EEG=/volume/ubm-eeg BANK=/volume/nod_rae_pooled.safetensors
```

[Stage 2 EEG transport](docs/STAGE2_EEG.md) · [Stage 2 locked retrieval](docs/STAGE2_RETRIEVAL.md)

Earlier ZUNA/QFormer, CLIP, Phase 18 and EPOC experiments are preserved at [`archive/zuna-v0.3`](https://github.com/sudoaza/mindeye/tree/archive/zuna-v0.3). Their commands and dependencies are not part of this workflow. OpenBCI and narrative imagery are deferred.
