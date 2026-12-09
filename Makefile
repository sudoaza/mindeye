PYTHON ?= python3.12
VENV := .venv-ubm
PY := $(VENV)/bin/python
CONFIG ?= configs/ubm_nod.yaml
DEVICE ?= cuda
SUBJECTS ?= sub-01
RUNS ?= 1-8
BASELINE ?= outputs/ubm/stage2_portable_baseline
NOD_ROOT ?= data/raw/nod
RUN_DIR ?= outputs/ubm/stage2_runs
MERGED_EEG ?= outputs/ubm/stage2_eeg
BANK ?= data/processed/rae_embeddings/nod_rae_pooled.safetensors
STAGE2_RUNS ?= 1-32
LEGACY_BANK ?=
export PYTHONPATH := src

.PHONY: on-pod setup-ubm test pod-check pod-sync smoke-ubm prepare-ubm stage2-eeg-extract stage2-eeg-merge stage2-bank stage2-validate stage2-test
on-pod:
	@test -n "$$RUNPOD_POD_ID" || { echo "Run this target inside a MindEye RunPod pod."; exit 1; }

setup-ubm: on-pod
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --no-cache-dir -r requirements-ubm-runpod.txt
	$(PY) -m pip install --no-deps -e .
	$(PY) -m pip check
	$(PY) -c 'import torch; print(torch.cuda.get_device_name(0))'

test:
	$(PY) -m pytest -q

pod-check:
	$(PY) scripts/pod_check.py check --nod-root $(NOD_ROOT) --baseline $(BASELINE) --run-dir $(RUN_DIR) --merged-eeg $(MERGED_EEG) --bank $(BANK)

pod-sync: on-pod
	$(PY) scripts/pod_check.py sync-nod --nod-root $(NOD_ROOT) --scope all --workers 24

smoke-ubm: on-pod
	$(PY) scripts/smoke_ubm.py --config $(CONFIG) --device $(DEVICE)

prepare-ubm: on-pod
	$(PY) scripts/prepare_ubm_nod.py --config $(CONFIG) --subjects $(SUBJECTS) --runs $(RUNS) --device $(DEVICE)

stage2-eeg-extract: on-pod
	$(PY) scripts/ubm_stage2_eeg.py extract-missing --baseline $(BASELINE) --run-dir $(RUN_DIR) --nod-root $(NOD_ROOT) --runs $(STAGE2_RUNS) --device $(DEVICE)

stage2-eeg-merge:
	$(PY) scripts/ubm_stage2_eeg.py merge --baseline $(BASELINE) --run-dir $(RUN_DIR) --output $(MERGED_EEG)

stage2-bank: on-pod
	$(PY) scripts/prepare_rae_pooled_bank.py prepare --image-dir $(NOD_ROOT)/stimuli/ImageNet --output $(BANK) --device $(DEVICE) $(if $(LEGACY_BANK),--legacy-bank $(LEGACY_BANK))

stage2-validate:
	$(PY) scripts/score_ubm_retrieval.py validate --manifest $(MERGED_EEG)/trials.parquet --features $(MERGED_EEG)/features.safetensors --bank $(BANK) --config $(CONFIG)

stage2-test:
	$(PY) scripts/score_ubm_retrieval.py test --manifest $(MERGED_EEG)/trials.parquet --features $(MERGED_EEG)/features.safetensors --bank $(BANK) --config $(CONFIG)
