# Stage 0–1 execution environment

Use an isolated Python 3.12 environment; do not install into the old ZUNA environment. The reference workload starts on CPU. From the repository root run `make setup-ubm PYTHON=/path/to/python3.12`. Use `make test` before model downloads. The first preflight requires access to the pinned upstream code and released model assets. The UBM weights are CC BY-NC 4.0; check the release terms before redistribution or installation use.

## Optional GPU execution
No Make target provisions infrastructure. When running on an approved pod, verify the current device, mounted volume and actual files first. A volume listing does not verify the contents of a bank. Keep data, Hugging Face cache (`HF_HOME`), feature shards and run artifacts on persistent storage. Record the actual torch/CUDA environment and rerun preflight on the selected device; a CPU lock does not establish CUDA compatibility. Set `DEVICE=cuda` for the stage commands only in a verified CUDA environment. Retrieve irreplaceable outputs before releasing compute. Do not reuse an old SSH endpoint, start a stopped pod or replace a volume implicitly.
