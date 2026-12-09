# NOD development subset

Inputs under `data/raw/nod/`:

- `derivatives/preprocessed/raw/`: continuous cleaned FIFs; do not substitute legacy ZUNA crops.
- `derivatives/detailed_events/sub-01_events.csv`: image identities by session and run; the local file has no timestamp column. Use the manifest audit for the clock and alignment evidence.
- `stimuli/ImageNet/`: actual stimulus images, used for the RAE oracle and file-coverage checks, never as inputs to UBM.

Run `make smoke-ubm` first. Inspect `preflight.json`, `model_revisions.json`, `oracle_grid.png` and `gate.json` in the Stage 0 run directory. Run `make prepare-ubm SUBJECTS=sub-01 RUNS=1-8` for Stage 1. The manifest and feature shards live in `data/processed/ubm/`; run-specific alignment evidence and gates live in `outputs/ubm/`. Keep both when transferring an experiment. Rerun with the same config and inputs to reuse validated cache entries. Do not mix shards across revisions or datasets.
