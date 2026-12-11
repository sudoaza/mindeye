#!/usr/bin/env python3
"""Re-encode one known training trial to check new UBM extraction against the historical FP16 cache."""
import argparse
import json
from pathlib import Path
import sys

import pandas as pd
from safetensors import safe_open
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mindseye.cache import sha256_file, write_json
from mindseye.datasets.recovery_cohort import SUB01_MANIFEST_SHA256, SUB01_TOKENS_SHA256, UBM_REVISION
from mindseye.models.ubm import UBMEncoder


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ("manifest", "tokens", "nod-root", "out"):
        p.add_argument("--"+opt, type=Path, required=True)
    a = p.parse_args()
    if not torch.cuda.is_available():
        p.error("run this model fixture on the GPU pod")
    if sha256_file(a.manifest) != SUB01_MANIFEST_SHA256 or sha256_file(a.tokens) != SUB01_TOKENS_SHA256:
        raise ValueError("fixture requires the verified historical caches")
    rows = pd.read_parquet(a.manifest).query("valid and split=='train' and global_run_id==1").sort_values("sample_id")
    row = rows.iloc[0]
    fif = a.nod_root / "derivatives/preprocessed/raw" / Path(row.fif_path).name
    with safe_open(a.tokens, framework="pt") as f:
        h = f.metadata()
        positions = {s:i for i, s in enumerate(json.loads(h["sample_ids"]))}
        old = f.get_slice("tokens")[[positions[s] for s in rows.sample_id]].float()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    be = UBMEncoder(size="base", revision=UBM_REVISION, compute_device="cuda")
    be.encoder.progress = False
    errors = {}
    for batch in (1, 4, 8, 16, 32, 64):
        be.encoder.max_batch_size = batch
        z, _ = be.encode(fif, rows.window_start_s.tolist(), row.window_duration_s)
        err = old - z.cpu().half().float().reshape_as(old)
        errors[str(batch)] = dict(max_abs=err.abs().max().item(),
                                  relative_rms=(err.square().mean()/old.square().mean()).sqrt().item(),
                                  identical_fraction=err.eq(0).float().mean().item())
        print(batch, errors[str(batch)], flush=True)
    same = json.loads(h["channels"]) == be.last_input["channels"]
    report = dict(first_sample=row.sample_id, latent_shape=list(z.shape), batching=errors,
                  same_montage=same, release=be.revision,
                  fif_sha256=sha256_file(fif), code_sha256=sha256_file(__file__),
                  passed=same and min(v["relative_rms"] for v in errors.values()) < 1e-4)
    write_json(a.out, report)
    print(report, flush=True)
    if not report["passed"]:
        raise ValueError("fresh features are inconsistent with the historical UBM extraction")


if __name__ == "__main__":
    main()
