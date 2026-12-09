#!/usr/bin/env bash
# Fast idempotent bootstrap + completeness check for any fresh RunPod pod mounted to /workspace.
# Usage:
#   bash scripts/pod_bootstrap.sh              # fast check only (~2s if venv exists)
#   bash scripts/pod_bootstrap.sh --catch-up   # sync missing NOD files, extract missing EEG runs, merge, prepare bank
set -euo pipefail

CATCH_UP=0
BRANCH="${MINDEYE_BRANCH:-dev/ubm-minimal}"
WORKSPACE="${MINDEYE_WORKSPACE:-/workspace}"
REPO_DIR="${MINDEYE_REPO_DIR:-$WORKSPACE/mindeye}"
NOD_ROOT="${NOD_ROOT:-$REPO_DIR/data/raw/nod}"
BASELINE="${BASELINE:-$REPO_DIR/outputs/ubm/stage2_portable_baseline}"
RUN_DIR="${RUN_DIR:-$REPO_DIR/outputs/ubm/stage2_runs}"
MERGED_EEG="${MERGED_EEG:-$REPO_DIR/outputs/ubm/stage2_eeg}"
BANK="${BANK:-$REPO_DIR/data/processed/rae_embeddings/nod_rae_pooled.safetensors}"
LEGACY_BANK="${LEGACY_BANK:-$REPO_DIR/data/processed/rae_embeddings/rae_dinov2_base_all.pt}"
WORKERS="${SYNC_WORKERS:-24}"

for arg in "$@"; do
  case "$arg" in
    --catch-up) CATCH_UP=1 ;;
    --help|-h)
      echo "Usage: $0 [--catch-up]"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 2
      ;;
  esac
done

export HF_HOME="${HF_HOME:-$WORKSPACE/hf_cache}"
mkdir -p "$HF_HOME"

echo "=== Pod hardware ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
  echo "WARNING: nvidia-smi not found"
fi
df -h "$WORKSPACE" | tail -n 1

if [[ ! -d "$REPO_DIR/.git" ]]; then
  echo "ERROR: repo not found at $REPO_DIR" >&2
  exit 1
fi
cd "$REPO_DIR"

# Fast-forward cleanly only when working tree is clean and remote is reachable.
if [[ -z "$(git status --porcelain)" ]]; then
  git fetch origin "$BRANCH" --quiet 2>/dev/null && git checkout "$BRANCH" --quiet 2>/dev/null && git pull --ff-only origin "$BRANCH" --quiet 2>/dev/null || true
fi

PY="$REPO_DIR/.venv-ubm/bin/python"
ENV_OK=0
if [[ -x "$PY" ]]; then
  if PYTHONPATH=src "$PY" -c "import torch, universal_brain, diffusers, safetensors, mne, pyarrow, mindseye; assert torch.cuda.is_available()" >/dev/null 2>&1; then
    ENV_OK=1
  fi
fi

if [[ "$ENV_OK" -eq 0 ]]; then
  echo "=== Bootstrapping .venv-ubm (missing or broken CUDA env) ==="
  PY_BIN="$(command -v python3.12 || command -v python3)"
  make setup-ubm PYTHON="$PY_BIN"
fi

echo "=== Fast preflight check ==="
PYTHONPATH=src "$PY" scripts/pod_check.py check \
  --nod-root "$NOD_ROOT" \
  --baseline "$BASELINE" \
  --run-dir "$RUN_DIR" \
  --merged-eeg "$MERGED_EEG" \
  --bank "$BANK" \
  --legacy-bank "$LEGACY_BANK"

if [[ "$CATCH_UP" -eq 0 ]]; then
  exit 0
fi

echo "=== Catch-up mode: running only missing steps ==="
STEPS="$(PYTHONPATH=src "$PY" scripts/pod_check.py check \
  --nod-root "$NOD_ROOT" \
  --baseline "$BASELINE" \
  --run-dir "$RUN_DIR" \
  --merged-eeg "$MERGED_EEG" \
  --bank "$BANK" \
  --legacy-bank "$LEGACY_BANK" \
  --json | "$PY" -c "import json, sys; print(' '.join(json.load(sys.stdin)['steps_needed']))")"

if [[ "$STEPS" == *"transfer_baseline"* ]]; then
  echo "BLOCKER: portable baseline missing at $BASELINE. Transfer outputs/ubm/stage2_portable_baseline (~4 MB) first." >&2
  exit 3
fi

if [[ "$STEPS" == *"sync_nod_eeg"* ]]; then
  echo "--> Syncing missing NOD EEG files..."
  PYTHONPATH=src "$PY" scripts/pod_check.py sync-nod --nod-root "$NOD_ROOT" --scope eeg --workers "$WORKERS"
fi

if [[ "$STEPS" == *"sync_nod_stimuli"* ]]; then
  echo "--> Syncing missing NOD ImageNet stimuli..."
  PYTHONPATH=src "$PY" scripts/pod_check.py sync-nod --nod-root "$NOD_ROOT" --scope stimuli --workers "$WORKERS"
fi

if [[ "$STEPS" == *"extract_missing_eeg"* ]]; then
  echo "--> Extracting missing sub-01 EEG runs (CUDA)..."
  make stage2-eeg-extract BASELINE="$BASELINE" RUN_DIR="$RUN_DIR" NOD_ROOT="$NOD_ROOT"
fi

if [[ "$STEPS" == *"merge_eeg"* ]]; then
  echo "--> Merging all 32 runs into canonical Stage 2 EEG dataset..."
  make stage2-eeg-merge BASELINE="$BASELINE" RUN_DIR="$RUN_DIR" MERGED_EEG="$MERGED_EEG"
fi

if [[ "$STEPS" == *"prepare_bank"* ]]; then
  echo "--> Preparing verified 67,000-image pooled RAE bank (CUDA)..."
  if [[ -f "$LEGACY_BANK" ]]; then
    make stage2-bank NOD_ROOT="$NOD_ROOT" BANK="$BANK" LEGACY_BANK="$LEGACY_BANK" || \
      make stage2-bank NOD_ROOT="$NOD_ROOT" BANK="$BANK"
  else
    make stage2-bank NOD_ROOT="$NOD_ROOT" BANK="$BANK"
  fi
fi

echo "=== Final preflight status ==="
PYTHONPATH=src "$PY" scripts/pod_check.py check \
  --nod-root "$NOD_ROOT" \
  --baseline "$BASELINE" \
  --run-dir "$RUN_DIR" \
  --merged-eeg "$MERGED_EEG" \
  --bank "$BANK" \
  --legacy-bank "$LEGACY_BANK"
echo "Catch-up done. Run 'make stage2-validate' then 'make stage2-test' explicitly when ready."
