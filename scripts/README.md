# Commands

The canonical commands are `make smoke-ubm` (release audit and true-image decoder oracle) and `make prepare-ubm` (aligned NOD features). Both use `configs/ubm_nod.yaml` from the repository root. Neither trains a model.

`download_nod.py` and `sync_stimuli_s3_targeted.py` are optional targeted data acquisition utilities; install the `download` extra if needed. `build_rae_latent_bank.py` prepares image targets and `smoke_rae_backend.py` exercises the decoder independently. Neither substitutes for a passing Stage 0 gate. See the [quickstart](../README.md).
