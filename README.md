# MindEye: EEG features for spatial visual reconstruction

MindEye studies whether EEG recorded during visual perception carries enough information to reconstruct the stimulus. This release covers the **inputs** to that experiment: frozen Meta Universal Brain Model (UBM) Base features from NOD-EEG and a separately verified DINOv2 RAE image decoder. It does not train a bridge or generate an image from EEG.

## Run Stages 0–1
From the repository root, with Python 3.12 and the NOD development subset:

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

Earlier ZUNA/QFormer, CLIP, Phase 18 and EPOC experiments are preserved at [`archive/zuna-v0.3`](https://github.com/sudoaza/mindeye/tree/archive/zuna-v0.3). Their commands and dependencies are not part of this workflow. OpenBCI and narrative imagery are deferred.
