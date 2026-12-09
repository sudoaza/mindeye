PYTHON ?= python3.12
VENV := .venv-ubm
PY := $(VENV)/bin/python
CONFIG ?= configs/ubm_nod.yaml
DEVICE ?= cuda
SUBJECTS ?= sub-01
RUNS ?= 1-8
export PYTHONPATH := src

.PHONY: on-pod setup-ubm test smoke-ubm prepare-ubm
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

smoke-ubm: on-pod
	$(PY) scripts/smoke_ubm.py --config $(CONFIG) --device $(DEVICE)

prepare-ubm: on-pod
	$(PY) scripts/prepare_ubm_nod.py --config $(CONFIG) --subjects $(SUBJECTS) --runs $(RUNS) --device $(DEVICE)
