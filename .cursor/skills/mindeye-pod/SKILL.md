---
name: mindeye-pod
description: Run authorized MindEye UBM preflight and EEG extraction on RunPod using persistent artifacts.
disable-model-invocation: true
---

# MindEye GPU execution

Use [the current infra guide](../../../docs/INFRA.md) and [the canonical commands](../../../README.md). Run model workloads on RunPod, including smoke inference and feature extraction. The laptop has no GPU; use it only for editing and lightweight checks below 10 GB disk and 4 GB RAM. Keep large caches on the remote volume. For a remote run:

1. Read live pod state, hourly price and volume mounts. Confirm actual inputs on the mounted volume, not a stale inventory. Never assume the historical A100 is required.
2. Work in the isolated UBM environment on the intended revision. Run Stage 0 before Stage 1 and record actual device, versions and asset revisions.
3. Preserve the run directory, manifests and verified feature shards. Retrieve outputs before releasing the authorized compute; do not delete storage or alter unrelated jobs.
