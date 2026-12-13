"""Standalone Stage 5 EEG-to-image inference CLI (P0.7).

Takes ONLY:
- `--stage5-artifact-dir`: exported Stage 5 UBM + AttentiveReadout (+ optional LoRA) artifact
- `--adapter-dir`: exported image-only conditioning adapter (`adapter.safetensors` + `adapter_config.json`)
- `--eeg-safetensors`: preprocessed EEG tensor file containing `x` `(N, C, T)` and `channel_positions_mni_m` `(C, 3)` (or `(N, C, 3)`)

Requires ZERO stimulus images, ZERO evaluation galleries, and ZERO retraining.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from safetensors.numpy import load_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mindseye.stage5_gen import EEGToImagePipeline


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Standalone Stage 5 EEG-to-image inference")
    p.add_argument("--stage5-artifact-dir", type=Path, required=True)
    p.add_argument("--adapter-dir", type=Path, required=True)
    p.add_argument("--eeg-safetensors", type=Path, required=True)
    p.add_argument("--eeg-key", type=str, default="x", help="Tensor key in safetensors (e.g. x or val_holdout_x)")
    p.add_argument("--max-samples", type=int, default=8)
    p.add_argument("--average-trials", action="store_true")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20260501)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--ip-scale", type=float, default=None)
    p.add_argument("--image-size", type=int, default=None)
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    tensors = load_file(str(args.eeg_safetensors))
    if args.eeg_key not in tensors:
        raise KeyError(f"Key '{args.eeg_key}' not in {list(tensors)}")
    x = torch.from_numpy(tensors[args.eeg_key][: args.max_samples])
    pos = torch.from_numpy(tensors["channel_positions_mni_m"]).float()
    if pos.ndim == 2:
        pos = pos.unsqueeze(0).expand(len(x), -1, -1)
    else:
        pos = pos[: len(x)]

    t0 = time.perf_counter()
    pipe = EEGToImagePipeline(args.stage5_artifact_dir, args.adapter_dir, device=args.device)
    load_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    images = pipe.generate_from_eeg(
        x,
        pos,
        seed=args.seed,
        average_trials=args.average_trials,
        steps=args.steps,
        ip_scale=args.ip_scale,
        image_size=args.image_size,
    )
    gen_s = time.perf_counter() - t1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for idx, im in enumerate(images):
        out_p = args.output_dir / f"eeg_recon_{idx:03d}.png"
        im.save(out_p)
        saved.append(str(out_p))

    summary = {
        "stage5_artifact_dir": str(args.stage5_artifact_dir),
        "adapter_dir": str(args.adapter_dir),
        "eeg_safetensors": str(args.eeg_safetensors),
        "n_inputs": int(len(x)),
        "n_outputs": len(saved),
        "average_trials": bool(args.average_trials),
        "load_time_s": load_s,
        "inference_time_s": gen_s,
        "ms_per_image": 1000.0 * gen_s / max(1, len(saved)),
        "outputs": saved,
    }
    (args.output_dir / "inference_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"[infer_stage5] generated {len(saved)} images in {gen_s:.2f}s "
        f"({summary['ms_per_image']:.1f} ms/img) -> {args.output_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
