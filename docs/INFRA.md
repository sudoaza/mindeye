# Stage 0–1 execution environment

Run model downloads, oracle checks, feature extraction, training and evaluation **on RunPod**. The laptop has no GPU. Keep local work to editing and bounded checks; offload anything expected to use more than 10 GB disk or 4 GB RAM.

## Pod setup
1. Verify GPU, `/workspace` mount and actual input files. A volume listing does not prove that inputs exist. Use the current `dev/ubm-minimal` checkout, not a legacy clone.
2. Set `HF_HOME=/workspace/hf_cache` and place the checkout, data, shards and outputs on persistent storage. In a Python 3.12 environment run `make setup-ubm`; this installs CUDA 12.8 Torch wheels, checks dependencies and verifies CUDA device access. `requirements-ubm.lock` is the historical CPU reference, not the pod install.
3. Run `make test`, `make smoke-ubm`, then `make prepare-ubm`. Record actual GPU/runtime and gates; a prior CPU pass is not a CUDA pass. Retrieve small reports and verify persistent outputs before stopping compute. No Make target provisions infrastructure.
