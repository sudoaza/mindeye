---
name: mindeye-pod
description: Run authorized MindEye UBM/RAE workloads on RunPod using persistent volume jbezk2z5k3, user-runpod MCP, and user-pod-exec direct SSH.
disable-model-invocation: true
---

# MindEye GPU Execution (RunPod)

See [AGENTS.md](../../../AGENTS.md) and [docs/INFRA.md](../../../docs/INFRA.md) for full details.

1. **Preflight (`user-runpod` MCP):** Call `read-guide` (`runpod-mcp`), then `list-pods`, `list-network-volumes`, and `get-capacity` in `EUR-IS-1`. Confirm hourly price and get user approval before any billable `create-pod` attached to persistent volume `jbezk2z5k3` (`/workspace`).
2. **Connect (`user-pod-exec` MCP):** Set `pod_config` to **direct SSH** (`host` = pod public IP, `port` = mapped port 22, `user: "root"`, `key: "~/.ssh/runpod"`, `forward_agent: false`, `default_cwd: "/workspace/mindeye-ubm"`). Avoid proxy SSH.
3. **Sync & run:** `git pull` the target commit on `/workspace/mindeye-ubm`, use `.venv-ubm` with `HF_HOME=/workspace/hf_cache`, and launch long GPU jobs detached (`nohup ... > <log> 2>&1 &`). Poll with short `pod_exec` calls (`ps`, `nvidia-smi`, `tail`).
4. **Close out:** Verify digests/manifests, retrieve only small reports/figures to `docs/assets/`, and stop or terminate the GPU pod immediately. Never delete `/workspace` volume data or alter unrelated jobs.
