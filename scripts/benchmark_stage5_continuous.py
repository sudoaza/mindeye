"""Stage 5 P5: Continuous EEG-conditioned generation latency & temporal consistency benchmark.

Tests `I_t = G(I_{t-1}, z_t, eps_t)` using the persisted standalone `EEGToImagePipeline`:
- Compares independent generation (`strength=1.0` from noise) against previous-image
  initialization (`strength=0.50` and `strength=0.75`) over a 16-frame EEG sequence
  (4 held-out stimuli × 4 consecutive EEG presentations each).
- Measures:
  1. Per-frame encoding + diffusion latency (ms/frame)
  2. Within-stimulus temporal consistency (frame-to-frame CLIP cosine & pixel L1)
  3. Cross-transition responsiveness (frame-to-frame CLIP delta at stimulus switch)
  4. Semantic correspondence against the true stimulus sequence
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.numpy import load_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mindseye.cache import atomic_path
from mindseye.datasets.recordings import RecordingManifest
from mindseye.generation.rae_backend import read_stimulus
from mindseye.stage4_gen import render_comparison_grid
from mindseye.stage5_gen import EEGToImagePipeline


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 5 P5 continuous EEG-to-image benchmark")
    p.add_argument("--stage5-artifact-dir", type=Path, required=True)
    p.add_argument("--adapter-dir", type=Path, required=True)
    p.add_argument("--neuro-cache-json", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output-json", type=Path, required=True)
    p.add_argument("--output-grid", type=Path, required=True)
    p.add_argument("--n-stimuli", type=int, default=4)
    p.add_argument("--frames-per-stimulus", type=int, default=4)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--seed", type=int, default=20260505)
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


def _pixel_l1(a: Image.Image, b: Image.Image) -> float:
    xa = np.asarray(a.resize((128, 128)), dtype=np.float32) / 255.0
    xb = np.asarray(b.resize((128, 128)), dtype=np.float32) / 255.0
    return float(np.abs(xa - xb).mean())


def main() -> None:
    args = parse_args()
    neuro = json.loads(args.neuro_cache_json.read_text())
    t = load_file(neuro["safetensors_path"])
    vm_x = torch.from_numpy(t["val_multirep_x"])
    pos = torch.from_numpy(t["channel_positions_mni_m"]).float()
    vm_rows = neuro["val_multirep_rows"]

    # Pick n_stimuli held-out images that have >= frames_per_stimulus presentations
    by_id: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(vm_rows):
        by_id[r["image_id"]].append(i)
    candidates = sorted(iid for iid, idxs in by_id.items() if len(idxs) >= args.frames_per_stimulus)
    rng = np.random.default_rng(args.seed)
    chosen_stim = sorted(rng.choice(candidates, size=min(args.n_stimuli, len(candidates)), replace=False).tolist())

    seq_indices: list[int] = []
    seq_image_ids: list[str] = []
    is_transition: list[bool] = []
    for s_idx, iid in enumerate(chosen_stim):
        for f_idx in range(args.frames_per_stimulus):
            seq_indices.append(by_id[iid][f_idx])
            seq_image_ids.append(iid)
            is_transition.append(f_idx == 0 and s_idx > 0)

    seq_x = vm_x[seq_indices]
    seq_pos = pos.unsqueeze(0).expand(len(seq_x), -1, -1)

    pipe = EEGToImagePipeline(args.stage5_artifact_dir, args.adapter_dir, device=args.device)
    assert pipe.gen is not None
    pipe.gen.load_generator()
    from diffusers import AutoPipelineForImage2Image

    i2i = AutoPipelineForImage2Image.from_pipe(pipe.gen.pipe)

    # Warmup GPU
    _ = pipe.generate_from_eeg(seq_x[:1], seq_pos[:1], seed=args.seed, steps=args.steps)
    torch.cuda.synchronize() if args.device == "cuda" else None

    # Encode all EEG frames and measure standalone EEG->CLIP latency
    t_enc0 = time.perf_counter()
    _native, ip_embeds = pipe.encode_eeg_to_clip(seq_x, seq_pos, average_trials=False, match_norm=True)
    torch.cuda.synchronize() if args.device == "cuda" else None
    enc_ms_per_frame = 1000.0 * (time.perf_counter() - t_enc0) / len(seq_x)

    # Load ground-truth sequence images for semantic evaluation only
    manifest = RecordingManifest.read(args.manifest)
    image_map = {tr.image_id: tr.image_path for tr in manifest.trials if tr.image_id and tr.image_path}
    orig_seq = [read_stimulus(Path(image_map[iid]))[0].convert("RGB") for iid in seq_image_ids]
    orig_clip = F.normalize(pipe.gen.encode_clip_vith(orig_seq), dim=-1)

    modes = [
        ("independent", None),
        ("continuous_s0.75", 0.75),
        ("continuous_s0.50", 0.50),
    ]
    results: dict[str, dict] = {}
    images_by_row: dict[str, list[Image.Image]] = {"original": orig_seq[:8]}
    row_order = [("original", "Original seq")]
    row_sub = {"original": ""}

    for mname, strength in modes:
        frames: list[Image.Image] = []
        lat_ms: list[float] = []
        prev: Image.Image | None = None
        for idx in range(len(seq_x)):
            seed_i = args.seed + idx
            t0 = time.perf_counter()
            if strength is None or prev is None:
                im = pipe.gen.generate(
                    ip_embeds[idx], seed=seed_i, num_inference_steps=args.steps, ip_adapter_scale=1.0, height=512, width=512
                )
            else:
                g = torch.Generator(device=args.device).manual_seed(seed_i)
                pe = ip_embeds[idx].detach().to(device=args.device, dtype=torch.float16).unsqueeze(0).unsqueeze(0)
                i2i.set_ip_adapter_scale(1.0)
                im = i2i(
                    prompt="",
                    negative_prompt="",
                    image=prev,
                    strength=strength,
                    ip_adapter_image_embeds=[pe],
                    num_inference_steps=args.steps,
                    guidance_scale=0.0,
                    generator=g,
                ).images[0]
            torch.cuda.synchronize() if args.device == "cuda" else None
            lat_ms.append(1000.0 * (time.perf_counter() - t0))
            frames.append(im)
            prev = im

        gen_clip = F.normalize(pipe.gen.encode_clip_vith(frames), dim=-1)
        sem_cos = float((gen_clip * orig_clip).sum(dim=-1).mean().item())
        within_cos, trans_cos, within_l1, trans_l1 = [], [], [], []
        for idx in range(1, len(frames)):
            c = float((gen_clip[idx] * gen_clip[idx - 1]).sum().item())
            l1 = _pixel_l1(frames[idx], frames[idx - 1])
            if is_transition[idx]:
                trans_cos.append(c)
                trans_l1.append(l1)
            else:
                within_cos.append(c)
                within_l1.append(l1)

        results[mname] = {
            "strength": strength,
            "encode_ms_per_frame": float(enc_ms_per_frame),
            "diffusion_ms_per_frame_mean": float(np.mean(lat_ms)),
            "total_ms_per_frame_mean": float(enc_ms_per_frame + np.mean(lat_ms)),
            "fps_estimate": float(1000.0 / (enc_ms_per_frame + np.mean(lat_ms))),
            "semantic_clip_cosine": sem_cos,
            "within_stimulus_frame_clip_cos": float(np.mean(within_cos)),
            "transition_frame_clip_cos": float(np.mean(trans_cos)),
            "within_stimulus_pixel_l1": float(np.mean(within_l1)),
            "transition_pixel_l1": float(np.mean(trans_l1)),
        }
        print(
            f"[P5:{mname:16s}] total={results[mname]['total_ms_per_frame_mean']:.1f}ms "
            f"({results[mname]['fps_estimate']:.2f} FPS) | sem_cos={sem_cos:.4f} | "
            f"within_cos={results[mname]['within_stimulus_frame_clip_cos']:.3f} "
            f"trans_cos={results[mname]['transition_frame_clip_cos']:.3f} | "
            f"within_L1={results[mname]['within_stimulus_pixel_l1']:.3f}",
            flush=True,
        )
        row_order.append((mname, mname))
        row_sub[mname] = f"{results[mname]['total_ms_per_frame_mean']:.0f}ms cos={sem_cos:.2f}"
        images_by_row[mname] = frames[:8]

    col_titles = [f"t={i}\n{Path(image_map[seq_image_ids[i]]).stem[:14]}" for i in range(8)]
    args.output_grid.parent.mkdir(parents=True, exist_ok=True)
    render_comparison_grid(
        row_order,
        images_by_row,
        col_titles,
        out_path=args.output_grid,
        title="Stage 5 P5: Independent vs Continuous Previous-Image EEG Generation",
        row_subtitles=row_sub,
    )

    out = {
        "stage": "5_p5_continuous",
        "n_stimuli": len(chosen_stim),
        "frames_per_stimulus": args.frames_per_stimulus,
        "sequence_image_ids": seq_image_ids,
        "modes": results,
        "grid_path": str(args.output_grid),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(args.output_json) as tmp:
        tmp.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved Stage 5 P5 continuous benchmark: {args.output_json} & {args.output_grid}", flush=True)


if __name__ == "__main__":
    main()
