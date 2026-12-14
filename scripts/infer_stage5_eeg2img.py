"""Standalone Stage 5/6 EEG-to-image inference CLI (P0.5 & P0.6).

Explicitly distinguishes three inference input modes (`--input-mode`):
1. `preprocessed`: pre-extracted UBM-contract tensors `(N, C, T)` + `channel_positions_mni_m`
   stored in a `.safetensors` file.
2. `raw-eeg`: raw FIF/BDF recording preprocessed on the fly via causal UBM-compatible filtering,
   resampling, and robust scaling (`CausalUBMPreprocessor`).
3. `streaming`: chronological chunk-by-chunk replay through `StreamingEEGBuffer` at a
   configurable cadence (`--cadence-s`) with verified electrode geometry.

Supports both semantic-only (`--adapter-dir`) and combined semantic + spatial
(`--spatial-artifact-dir`) standalone inference with strict artifact compatibility checks,
requiring ZERO stimulus images, ZERO evaluation galleries, and ZERO retraining.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mindseye.stage5_gen import EEGToImagePipeline
from mindseye.stage6_streaming import CausalUBMPreprocessor, StreamingEEGBuffer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Standalone Stage 5/6 EEG-to-image inference")
    p.add_argument("--stage5-artifact-dir", type=Path, required=True)
    p.add_argument("--adapter-dir", type=Path, required=True)
    p.add_argument("--spatial-artifact-dir", type=Path, default=None)
    p.add_argument(
        "--input-mode",
        choices=["preprocessed", "raw-eeg", "streaming"],
        default="preprocessed",
        help="Explicitly distinguish preprocessed tensor inference vs raw EEG vs streaming ring-buffer",
    )
    p.add_argument("--eeg-safetensors", type=Path, default=None)
    p.add_argument("--eeg-key", type=str, default="x", help="Tensor key for preprocessed mode")
    p.add_argument("--raw-fif", type=Path, default=None, help="Raw FIF path for raw-eeg or streaming mode")
    p.add_argument("--start-s", type=float, default=10.0, help="Start offset (s) in raw FIF")
    p.add_argument("--window-s", type=float, default=0.5)
    p.add_argument("--cadence-s", type=float, default=0.5, help="Streaming emission cadence (s)")
    p.add_argument("--chunk-s", type=float, default=0.1, help="Streaming acquisition chunk duration (s)")
    p.add_argument("--max-samples", type=int, default=8)
    p.add_argument("--average-trials", action="store_true")
    p.add_argument("--spatial-strength", type=float, default=None)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20260501)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--ip-scale", type=float, default=None)
    p.add_argument("--image-size", type=int, default=None)
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


def _load_raw_fif_segment(raw_fif: Path, start_s: float, duration_s: float):
    import mne
    from mindseye.models.ubm import _geometry

    stat = raw_fif.resolve(strict=True).stat()
    ch_names, pos_mni, _length = _geometry(raw_fif.resolve(), stat.st_mtime_ns, stat.st_size)
    with mne.io.read_raw_fif(raw_fif, preload=False, verbose="error") as raw:
        raw.pick(["eeg"], verbose=False)
        sfreq = float(raw.info["sfreq"])
        s0 = max(0, int(round(start_s * sfreq)))
        s1 = min(raw.n_times, s0 + int(round(duration_s * sfreq)))
        data = raw.get_data(start=s0, stop=s1).astype(np.float32)
    return data, sfreq, ch_names, pos_mni


def main() -> None:
    args = parse_args()

    t0 = time.perf_counter()
    pipe = EEGToImagePipeline(
        args.stage5_artifact_dir,
        args.adapter_dir,
        spatial_artifact_dir=args.spatial_artifact_dir,
        device=args.device,
    )
    load_s = time.perf_counter() - t0

    t_prep0 = time.perf_counter()
    if args.input_mode == "preprocessed":
        if args.eeg_safetensors is None:
            raise ValueError("--eeg-safetensors is required for --input-mode preprocessed")
        tensors = load_file(str(args.eeg_safetensors))
        if args.eeg_key not in tensors:
            raise KeyError(f"Key '{args.eeg_key}' not in {list(tensors)}")
        x = torch.from_numpy(tensors[args.eeg_key][: args.max_samples])
        pos = torch.from_numpy(tensors["channel_positions_mni_m"]).float()
        pos = pos.unsqueeze(0).expand(len(x), -1, -1) if pos.ndim == 2 else pos[: len(x)]
    elif args.input_mode == "raw-eeg":
        if args.raw_fif is None:
            raise ValueError("--raw-fif is required for --input-mode raw-eeg")
        warmup_s = 4.0
        total_s = warmup_s + args.window_s * args.max_samples
        data, sfreq, _ch, pos_mni = _load_raw_fif_segment(args.raw_fif, max(0.0, args.start_s - warmup_s), total_s)
        pre = CausalUBMPreprocessor(source_sfreq=sfreq, n_channels=data.shape[0])
        proc = pre.push_chunk(data)
        win_n = int(round(args.window_s * 200.0))
        warm_n = int(round(warmup_s * 200.0))
        wins = []
        for k in range(args.max_samples):
            st = warm_n + k * win_n
            if st + win_n <= proc.shape[1]:
                wins.append(proc[:, st : st + win_n])
        x = torch.from_numpy(np.stack(wins, axis=0))
        pos = pos_mni.unsqueeze(0).expand(len(x), -1, -1)
    else:  # streaming
        if args.raw_fif is None:
            raise ValueError("--raw-fif is required for --input-mode streaming")
        total_s = 2.0 + args.cadence_s * args.max_samples + args.window_s
        data, sfreq, ch_names, pos_mni = _load_raw_fif_segment(args.raw_fif, args.start_s, total_s)
        buf = StreamingEEGBuffer(
            channel_names=ch_names,
            positions_mni_m=pos_mni,
            source_sfreq=sfreq,
            window_s=args.window_s,
            cadence_s=args.cadence_s,
        )
        chunk_n = max(1, int(round(args.chunk_s * sfreq)))
        frames = []
        for c0 in range(0, data.shape[1], chunk_n):
            frames.extend(buf.push(data[:, c0 : c0 + chunk_n]))
            if len(frames) >= args.max_samples:
                break
        frames = frames[: args.max_samples]
        x = torch.cat([f.window_x for f in frames], dim=0)
        pos = torch.cat([f.channel_positions for f in frames], dim=0)
    prep_s = time.perf_counter() - t_prep0

    t1 = time.perf_counter()
    images = pipe.generate_from_eeg(
        x,
        pos,
        seed=args.seed,
        average_trials=args.average_trials,
        steps=args.steps,
        ip_scale=args.ip_scale,
        image_size=args.image_size,
        spatial_strength=args.spatial_strength,
    )
    gen_s = time.perf_counter() - t1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for idx, im in enumerate(images):
        out_p = args.output_dir / f"eeg_recon_{idx:03d}.png"
        im.save(out_p)
        saved.append(str(out_p))

    summary = {
        "input_mode": args.input_mode,
        "stage5_artifact_dir": str(args.stage5_artifact_dir),
        "adapter_dir": str(args.adapter_dir),
        "spatial_artifact_dir": str(args.spatial_artifact_dir) if args.spatial_artifact_dir else None,
        "compatibility_report": pipe.compatibility_report,
        "n_inputs": int(len(x)),
        "n_outputs": len(saved),
        "average_trials": bool(args.average_trials),
        "load_time_s": load_s,
        "preprocess_time_s": prep_s,
        "inference_time_s": gen_s,
        "ms_per_image": 1000.0 * gen_s / max(1, len(saved)),
        "outputs": saved,
    }
    (args.output_dir / "inference_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"[infer_stage6:{args.input_mode}] generated {len(saved)} images "
        f"(prep={prep_s*1000:.1f}ms, gen={gen_s:.2f}s, {summary['ms_per_image']:.1f} ms/img) -> {args.output_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
