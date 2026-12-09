PYTHON ?= python3.12
VENV := .venv-ubm
PY := $(VENV)/bin/python
CONFIG ?= configs/ubm_nod.yaml
DEVICE ?= cpu
SUBJECTS ?= sub-01
RUNS ?= 1-8
export PYTHONPATH := src

.PHONY: setup-ubm test smoke-ubm prepare-ubm
setup-ubm:
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install -r requirements-ubm.lock
	$(PY) -m pip install --no-deps -e .
	$(PY) -m pip check

test:
	$(PY) -m pytest -q

smoke-ubm:
	$(PY) scripts/smoke_ubm.py --config $(CONFIG) --device $(DEVICE)

prepare-ubm:
	$(PY) scripts/prepare_ubm_nod.py --config $(CONFIG) --subjects $(SUBJECTS) --runs $(RUNS) --device $(DEVICE)
