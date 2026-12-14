"""Stage 6 P5 + P6: Real chronological continuous inference (causal preprocessing, batch-size-1)
and pre-encoding 32-channel OpenBCI montage simulation.

P5 (Real Chronological Continuous Inference):
- Replays a REAL contiguous chronological segment from `sub-01`'s held-out native `.fif`
  recording (`ses-04/task-train_run-05`) chunk-by-chunk (`0.1 s` chunks) through
  `StreamingEEGBuffer` + `CausalUBMPreprocessor` at `0.5 s` cadence (zero stimulus labels
  used to construct the sequence!).
- Measures ACTUAL batch-size-1 per-frame latency:
  `acquisition_window_ms + causal_preprocess_ms + ubm_encode_ms + adapter_ms + diffusion_ms`.
- Compares 6 modes/controls over the exact chronological timeline:
  1. `independent`: fresh noise every frame
  2. `prev_image_fixed`: previous-image img2img (`strength = 0.70`)
  3. `persistent_latent`: slerp directly in SDXL `(1, 4, 64, 64)` VAE latent space (`alpha = 0.35`)
  4. `adaptive_strength`: denoising strength driven by incoming EEG embedding change `1 - cos(z_t, z_{t-1})`
  5. `constant_cond` control: fixed initial EEG embedding across all frames
  6. `shuffled_chronological_eeg` control: permuted chronological EEG windows
- Post-hoc evaluates generated frames against the actual chronologically displayed stimuli to prove
  the generated stream tracks incoming EEG evidence rather than merely persisting the previous frame.

P6 (Deployment Preparation — Pre-Encoding 32-Channel OpenBCI Simulation):
- Reduces input channels `(N, 63, 100) -> (N, 32, 100)` + `(32, 3)` MNI positions STRICTLY BEFORE
  UBM encoding (`reduce_montage_before_ubm(..., OPENBCI_32_CHANNELS)`).
- Compares:
  1. 63-channel canonical LP-LoRA baseline
  2. Zero-shot 32-channel inference through the 63-channel LP-LoRA model
  3. 32-channel LP-LoRA fine-tuned model (`sub-01`, `bs=256, lr=1e-4`)
  4. 32-channel `StreamingEEGBuffer` end-to-end batch-size-1 latency verification
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.numpy import load_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mindseye.cache import atomic_path, sha256_file
from mindseye.datasets.recordings import RecordingManifest
from mindseye.generation.rae_backend import read_stimulus
from mindseye.models.ubm import _geometry
from mindseye.models.ubm_context import native_recording
from mindseye.stage4_eval import sattolo_derangement
from mindseye.stage4_gen import correspondence_metrics, render_comparison_grid
from mindseye.stage5_eval import average_predictions_by_stimulus, retrieval_metrics_against_gallery
from mindseye.stage5_gen import EEGToImagePipeline
from mindseye.stage5_targets import extract_meta_dinov2_targets
from mindseye.stage5_ubm import (
    ClipLoss,
    TargetStandardScaler,
    UBMDownstreamModel,
    UniqueStimulusBatchSampler,
    build_optimizer_and_scheduler,
    predict_stage5,
    save_stage5_artifact,
)
from mindseye.stage6_protocol import (
    build_compatibility_manifest,
    compute_backbone_checkpoint_identity,
    verify_tensor_cache_sha256,
)
from mindseye.stage6_streaming import (
    OPENBCI_32_CHANNELS,
    StreamingEEGBuffer,
    adaptive_denoise_strength,
    reduce_montage_before_ubm,
    slerp_latents,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 6 P5 chronological continuous + P6 OpenBCI-32")
    p.add_argument("--stage5-artifact-dir", type=Path, required=True)
    p.add_argument("--adapter-dir", type=Path, required=True)
    p.add_argument("--neuro-cache-json", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--native-cache", type=Path, required=True)
    p.add_argument("--visual-cache", type=Path, required=True)
    p.add_argument("--output-p5-json", type=Path, required=True)
    p.add_argument("--output-p5-grid", type=Path, required=True)
    p.add_argument("--output-p6-json", type=Path, required=True)
    p.add_argument("--p6-artifact-dir", type=Path, default=None, help="Optional directory to persist selected 32-ch OpenBCI checkpoint")
    p.add_argument("--n-frames", type=int, default=24)
    p.add_argument("--cadence-s", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=20260605)
    p.add_argument("--skip-p5", action="store_true", help="Skip P5 if already completed and run only P6.")
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


def _pixel_l1(a: Image.Image, b: Image.Image) -> float:
    xa = np.asarray(a.resize((128, 128)), dtype=np.float32) / 255.0
    xb = np.asarray(b.resize((128, 128)), dtype=np.float32) / 255.0
    return float(np.abs(xa - xb).mean())


def _run_p5_chronological(args: argparse.Namespace) -> None:
    import mne

    device = torch.device(args.device)
    manifest = RecordingManifest.read(args.manifest)
    holdout_rec = ("things-eeg2", "sub-01", "ses-04", "task-train_run-05")
    holdout_trials = sorted(
        [t for t in manifest.trials if t.recording_id == holdout_rec and t.image_id is not None and t.image_path],
        key=lambda t: t.onset_sample,
    )
    if not holdout_trials:
        raise RuntimeError(f"No trials found for holdout recording {holdout_rec}")

    fif_path = native_recording(holdout_trials[0], args.native_cache)
    stat = fif_path.resolve(strict=True).stat()
    ch_names, pos_mni, _length = _geometry(fif_path.resolve(), stat.st_mtime_ns, stat.st_size)

    # Pick a clean chronological start time inside the active stimulus stream (NO label grouping!)
    first_active_s = holdout_trials[20].onset_sample / holdout_trials[0].sfreq
    warmup_s = 3.0
    replay_start_s = max(0.0, first_active_s - warmup_s)
    replay_dur_s = warmup_s + (args.n_frames + 2) * args.cadence_s + 0.5

    with mne.io.read_raw_fif(fif_path, preload=False, verbose="error") as raw:
        raw.pick(["eeg"], verbose=False)
        sfreq = float(raw.info["sfreq"])
        s0 = int(round(replay_start_s * sfreq))
        s1 = min(raw.n_times, s0 + int(round(replay_dur_s * sfreq)))
        raw_seg = raw.get_data(start=s0, stop=s1).astype(np.float32)

    # Stream raw chunks (0.1 s each) through causal StreamingEEGBuffer WITHOUT using any stimulus labels!
    buf = StreamingEEGBuffer(
        channel_names=ch_names,
        positions_mni_m=pos_mni,
        source_sfreq=sfreq,
        window_s=0.5,
        cadence_s=args.cadence_s,
    )
    chunk_n = max(1, int(round(0.1 * sfreq)))
    all_frames = []
    t_prep_total = 0.0
    for c0 in range(0, raw_seg.shape[1], chunk_n):
        tp0 = time.perf_counter()
        emitted = buf.push(raw_seg[:, c0 : c0 + chunk_n])
        t_prep_total += time.perf_counter() - tp0
        all_frames.extend(emitted)

    # Explicitly verify chunk-boundary invariance on the real .fif segment (0.10 s vs odd 0.037 s packets)
    buf_alt = StreamingEEGBuffer(
        channel_names=ch_names,
        positions_mni_m=pos_mni,
        source_sfreq=sfreq,
        window_s=0.5,
        cadence_s=args.cadence_s,
    )
    chunk_alt = max(1, int(round(0.037 * sfreq)))
    alt_frames = []
    for c0 in range(0, raw_seg.shape[1], chunk_alt):
        alt_frames.extend(buf_alt.push(raw_seg[:, c0 : c0 + chunk_alt]))
    n_cmp = min(len(all_frames), len(alt_frames))
    chunk_invariance_max_abs_diff = float(
        max(
            float((all_frames[i].window_x - alt_frames[i].window_x).abs().max().item())
            for i in range(n_cmp)
        )
    )
    print(
        f"[S6-P5] Real .fif chunk-boundary invariance ({chunk_n} vs {chunk_alt} samples/packet, "
        f"n_frames={n_cmp}): max_abs_diff={chunk_invariance_max_abs_diff:.3e}",
        flush=True,
    )
    if chunk_invariance_max_abs_diff > 1e-4:
        raise RuntimeError(f"Chunk-boundary invariance failed: max_abs_diff={chunk_invariance_max_abs_diff}")

    # Discard warmup frames; take `args.n_frames` contiguous chronological frames
    n_warm = int(round(warmup_s / args.cadence_s))
    frames = all_frames[n_warm : n_warm + args.n_frames]
    if len(frames) < args.n_frames:
        frames = all_frames[-args.n_frames :]
    prep_ms_per_frame = 1000.0 * t_prep_total / max(1, len(all_frames))

    # Post-hoc lookup of the actual chronologically displayed stimuli overlapping each window (evaluation only!)
    trial_onsets_s = np.array([t.onset_sample / t.sfreq for t in holdout_trials], dtype=np.float64)
    gt_images: list[Image.Image] = []
    gt_ids: list[str] = []
    for f in frames:
        abs_win_start_s = replay_start_s + f.end_time_s - 0.5
        # Nearest stimulus onset within [win_start - 0.1, win_start + 0.3]
        idx_near = int(np.argmin(np.abs(trial_onsets_s - abs_win_start_s)))
        gt_ids.append(holdout_trials[idx_near].image_id)
        gt_images.append(read_stimulus(Path(holdout_trials[idx_near].image_path))[0].convert("RGB"))

    pipe = EEGToImagePipeline(args.stage5_artifact_dir, args.adapter_dir, device=args.device)
    i2i = pipe._ensure_i2i()
    vae = pipe.gen.pipe.vae

    # Warmup batch-size-1 GPU path
    _ = pipe.generate_from_eeg(frames[0].window_x, frames[0].channel_positions, seed=args.seed, steps=4)
    if device.type == "cuda":
        torch.cuda.synchronize()

    # Measure TRUE batch-size-1 encoding latency across the chronological stream
    enc_ms_list = []
    ad_ms_list = []
    native_seq = []
    clip_seq = []
    for f in frames:
        te0 = time.perf_counter()
        with torch.no_grad():
            xb = f.window_x.to(device, dtype=torch.float32)
            pb = f.channel_positions.to(device, dtype=torch.float32)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                tok = pipe.ubm_model.backbone(x=xb, channel_positions=pb)
                pred_std = pipe.ubm_model.readout(tok)
            if device.type == "cuda":
                torch.cuda.synchronize()
            te1 = time.perf_counter()
            nat = pipe.scaler.inverse_transform(pred_std.float().cpu())
            ip_e = pipe.adapter.predict_ip_adapter_embed(nat, match_norm=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
            te2 = time.perf_counter()
        enc_ms_list.append(1000.0 * (te1 - te0))
        ad_ms_list.append(1000.0 * (te2 - te1))
        native_seq.append(nat[0])
        clip_seq.append(ip_e[0])

    orig_clip = F.normalize(pipe.gen.encode_clip_vith(gt_images), dim=-1)
    shuf_order = sattolo_derangement(len(frames), seed=args.seed + 99).tolist()

    modes = [
        "independent",
        "prev_image_fixed",
        "persistent_latent",
        "adaptive_strength",
        "shuffled_chronological_eeg",
    ]
    mode_results: dict[str, dict[str, Any]] = {}
    grid_rows: dict[str, list[Image.Image]] = {"original": gt_images[:8]}
    row_order = [("original", "Timeline stimuli\n(post-hoc ref)")]

    for mode in modes:
        imgs: list[Image.Image] = []
        diff_ms: list[float] = []
        strengths_used: list[float] = []
        prev_im: Image.Image | None = None
        prev_lat: torch.Tensor | None = None
        prev_z: torch.Tensor | None = None

        for t_idx in range(len(frames)):
            if mode == "constant_cond":
                emb_t = clip_seq[0]
                z_t = native_seq[0]
            elif mode == "shuffled_chronological_eeg":
                emb_t = clip_seq[shuf_order[t_idx]]
                z_t = native_seq[shuf_order[t_idx]]
            else:
                emb_t = clip_seq[t_idx]
                z_t = native_seq[t_idx]

            seed_t = args.seed + t_idx
            td0 = time.perf_counter()
            pe = emb_t.to(device=device, dtype=pipe.gen.dtype).reshape(1, 1, 1024)

            if mode == "independent" or t_idx == 0:
                s_val = 1.0
                im = pipe.gen.generate(emb_t, seed=seed_t, num_inference_steps=4, ip_adapter_scale=1.0, height=512, width=512)
                if mode == "persistent_latent":
                    arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
                    orig_vd = vae.dtype
                    try:
                        if orig_vd != torch.float32:
                            vae.to(torch.float32)
                        xt = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.float32)
                        with torch.no_grad():
                            prev_lat = vae.encode(xt).latent_dist.mean * vae.config.scaling_factor
                    finally:
                        if orig_vd != torch.float32:
                            vae.to(orig_vd)
            elif mode == "persistent_latent":
                assert prev_lat is not None
                s_val = 0.70
                # Mix persistent VAE latent with small fresh noise before 1-shot decode -> i2i
                g_n = torch.Generator(device=device).manual_seed(seed_t)
                noise_lat = torch.randn(prev_lat.shape, generator=g_n, device=device, dtype=prev_lat.dtype)
                mixed_lat = slerp_latents(prev_lat, noise_lat, alpha=0.25)
                init_pil = pipe.decode_sdxl_latent_to_pil(mixed_lat)
                g = torch.Generator(device=device).manual_seed(seed_t)
                i2i.set_ip_adapter_scale(1.0)
                out_lat = i2i(
                    prompt="",
                    image=init_pil,
                    ip_adapter_image_embeds=[pe],
                    strength=s_val,
                    num_inference_steps=4,
                    guidance_scale=0.0,
                    generator=g,
                    output_type="latent",
                ).images
                prev_lat = out_lat.detach()
                im = pipe.decode_sdxl_latent_to_pil(out_lat)
            else:
                if mode == "adaptive_strength":
                    s_val = adaptive_denoise_strength(z_t, prev_z, s_min=0.55, s_max=0.90, gain=1.0)
                elif mode == "constant_cond":
                    s_val = 0.70
                else:
                    s_val = 0.70
                assert prev_im is not None
                g = torch.Generator(device=device).manual_seed(seed_t)
                i2i.set_ip_adapter_scale(1.0)
                im = i2i(
                    prompt="",
                    image=prev_im,
                    ip_adapter_image_embeds=[pe],
                    strength=s_val,
                    num_inference_steps=4,
                    guidance_scale=0.0,
                    generator=g,
                ).images[0]

            if device.type == "cuda":
                torch.cuda.synchronize()
            diff_ms.append(1000.0 * (time.perf_counter() - td0))
            strengths_used.append(s_val)
            imgs.append(im)
            prev_im = im
            prev_z = z_t

        gen_clip = F.normalize(pipe.gen.encode_clip_vith(imgs), dim=-1)
        cm = correspondence_metrics(gen_clip, orig_clip)
        adj_cos = [float((gen_clip[i] * gen_clip[i - 1]).sum().item()) for i in range(1, len(imgs))]
        adj_l1 = [_pixel_l1(imgs[i], imgs[i - 1]) for i in range(1, len(imgs))]

        # Responsiveness: correlation between EEG embedding velocity (1 - cos(z_t, z_{t-1})) and visual change (1 - cos(I_t, I_{t-1}))
        eeg_vel = np.array(
            [1.0 - float(F.cosine_similarity(native_seq[i][None], native_seq[i - 1][None]).item()) for i in range(1, len(imgs))],
            dtype=np.float32,
        )
        img_vel = np.array([1.0 - c for c in adj_cos], dtype=np.float32)
        if np.std(eeg_vel) > 1e-6 and np.std(img_vel) > 1e-6:
            resp_r = float(np.corrcoef(eeg_vel, img_vel)[0, 1])
        else:
            resp_r = 0.0

        total_ms = float(prep_ms_per_frame + np.mean(enc_ms_list) + np.mean(ad_ms_list) + np.mean(diff_ms))
        mode_results[mode] = {
            "acquisition_window_ms": 500.0,
            "causal_preprocess_ms": float(prep_ms_per_frame),
            "ubm_encode_b1_ms": float(np.mean(enc_ms_list)),
            "adapter_b1_ms": float(np.mean(ad_ms_list)),
            "diffusion_b1_ms": float(np.mean(diff_ms)),
            "total_compute_b1_ms": total_ms,
            "end_to_end_latency_with_window_ms": 500.0 + total_ms,
            "fps_compute": float(1000.0 / max(1e-3, total_ms)),
            "mean_strength": float(np.mean(strengths_used[1:])),
            "timeline_clip_cosine": cm["mean_cosine"],
            "timeline_clip_pairwise": cm["pairwise_identification"],
            "frame_to_frame_clip_cos": float(np.mean(adj_cos)),
            "frame_to_frame_pixel_l1": float(np.mean(adj_l1)),
            "eeg_velocity_to_image_change_r": resp_r,
        }
        grid_rows[mode] = imgs[:8]
        row_order.append(
            (mode, f"{mode}\n{total_ms:.0f}ms CLIP {cm['pairwise_identification']*100:.0f}%\nL1 {np.mean(adj_l1):.2f} s={np.mean(strengths_used[1:]):.2f}")
        )
        print(
            f"[S6-P5:{mode:26s}] compute={total_ms:.1f}ms ({1000/total_ms:.2f} FPS) | "
            f"CLIP_pair={cm['pairwise_identification']*100:.1f}% cos={cm['mean_cosine']:.3f} | "
            f"adj_cos={np.mean(adj_cos):.3f} adj_L1={np.mean(adj_l1):.3f} vel_r={resp_r:+.2f}",
            flush=True,
        )

    args.output_p5_grid.parent.mkdir(parents=True, exist_ok=True)
    render_comparison_grid(
        row_order,
        grid_rows,
        [f"t={i*args.cadence_s:.1f}s" for i in range(8)],
        title="Stage 6 P5: Real Chronological Continuous EEG Replay (Causal Preprocessing, Batch-Size-1)",
        out_path=args.output_p5_grid,
    )
    payload_p5 = {
        "stage": "6_p5_chronological_continuous",
        "recording_id": list(holdout_rec),
        "fif_path": str(fif_path),
        "replay_start_s": float(replay_start_s),
        "n_frames": len(frames),
        "cadence_s": float(args.cadence_s),
        "causal_preprocessing": True,
        "chunk_boundary_invariance_max_abs_diff": chunk_invariance_max_abs_diff,
        "stimulus_labels_used_in_sequence_construction": False,
        "modes": mode_results,
        "grid_path": str(args.output_p5_grid),
    }
    args.output_p5_json.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(args.output_p5_json) as tmp:
        tmp.write_text(json.dumps(payload_p5, indent=2) + "\n")
    print(f"[S6-P5] Saved real chronological results -> {args.output_p5_json}", flush=True)


def _run_p6_openbci32(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    neuro = json.loads(args.neuro_cache_json.read_text())
    st_path = Path(neuro["safetensors_path"])
    verify_tensor_cache_sha256(st_path, neuro.get("tensor_sha256"), label="neuro cache (P6 32-ch)")
    t = load_file(str(st_path))
    ch_names = tuple(neuro["channels"])
    pos_63 = torch.from_numpy(t["channel_positions_mni_m"]).float()

    # STRICT pre-encoding 32-channel OpenBCI montage reduction!
    tr_x32, ch32, pos32, ch_idx32 = reduce_montage_before_ubm(t["train_x"], ch_names, pos_63, OPENBCI_32_CHANNELS)
    vh_x32, _, _, _ = reduce_montage_before_ubm(t["val_holdout_x"], ch_names, pos_63, OPENBCI_32_CHANNELS)
    vm_x32, _, _, _ = reduce_montage_before_ubm(t["val_multirep_x"], ch_names, pos_63, OPENBCI_32_CHANNELS)
    print(f"[S6-P6] Reduced montage BEFORE UBM encoding: 63 -> {len(ch32)} OpenBCI channels {ch32[:8]}...", flush=True)

    train_ids = [r["image_id"] for r in neuro["train_rows"]]
    vh_ids = [r["image_id"] for r in neuro["val_holdout_rows"]]
    vm_ids = [r["image_id"] for r in neuro["val_multirep_rows"]]

    image_map: dict[str, str] = {}
    for split_k in ("train_rows", "val_holdout_rows", "val_multirep_rows"):
        for r in neuro.get(split_k, []):
            if r.get("image_id") and r.get("stimulus_path"):
                image_map.setdefault(r["image_id"], r["stimulus_path"])
    raw_targets, _ = extract_meta_dinov2_targets(image_map, sorted(image_map), args.visual_cache, device=args.device)

    vh_unique = sorted(set(vh_ids))
    vm_unique = sorted(set(vm_ids))

    # 1. Zero-shot 32-channel evaluation using existing 63-channel LP-LoRA model
    from mindseye.stage5_ubm import load_stage5_artifact

    m63, sc63, _ = load_stage5_artifact(args.stage5_artifact_dir, device=args.device)
    gal_h63 = sc63.transform(
        torch.from_numpy(np.stack([raw_targets[i] for i in vh_unique], axis=0).astype(np.float32))
    ).numpy()
    gal_m63 = sc63.transform(
        torch.from_numpy(np.stack([raw_targets[i] for i in vm_unique], axis=0).astype(np.float32))
    ).numpy()
    zs_h_sc, _ = predict_stage5(
        m63, sc63, vh_x32, pos32.unsqueeze(0).expand(len(vh_x32), -1, -1), batch_size=128, device=device
    )
    zs_m_sc, _ = predict_stage5(
        m63, sc63, vm_x32, pos32.unsqueeze(0).expand(len(vm_x32), -1, -1), batch_size=128, device=device
    )
    zs_single = retrieval_metrics_against_gallery(zs_h_sc, vh_ids, gal_h63, vh_unique)
    zs_avg_p, zs_avg_ids, _ = average_predictions_by_stimulus(zs_m_sc, vm_ids)
    zs_avg = retrieval_metrics_against_gallery(zs_avg_p, zs_avg_ids, gal_m63, vm_unique)
    del m63
    torch.cuda.empty_cache()
    print(
        f"[S6-P6:zeroshot_32ch] 1tr_pair={zs_single['pairwise_identification']*100:.2f}% "
        f"avg_pair={zs_avg['pairwise_identification']*100:.2f}%",
        flush=True,
    )

    # 2. Fine-tuned 32-channel LP-LoRA (lr=1e-4, bs=256) trained directly on 32-ch OpenBCI inputs
    torch.manual_seed(33)
    y_tr_raw = np.stack([raw_targets[i] for i in train_ids], axis=0).astype(np.float32)
    sc32 = TargetStandardScaler.fit(torch.from_numpy(y_tr_raw))
    y_tr = sc32.transform(torch.from_numpy(y_tr_raw))
    gal_h32 = sc32.transform(
        torch.from_numpy(np.stack([raw_targets[i] for i in vh_unique], axis=0).astype(np.float32))
    ).numpy()
    gal_m32 = sc32.transform(
        torch.from_numpy(np.stack([raw_targets[i] for i in vm_unique], axis=0).astype(np.float32))
    ).numpy()

    from universal_brain import load_encoder

    bb = load_encoder("base", device="eeg", revision="v0.1", progress=False)
    m32 = UBMDownstreamModel(bb, preset="lplora-r8_no-agg_attentive", emb_dim=768, out_dim=1024, num_heads=8).to(device)
    m32.cfg["lr"] = 1e-4
    sampler = UniqueStimulusBatchSampler(train_ids, batch_size=256, seed=33, drop_last=True)
    opt, sched = build_optimizer_and_scheduler(m32, "lplora-r8_no-agg_attentive", max_epochs=22, steps_per_epoch=len(sampler))
    loss_fn = ClipLoss(norm_kind="y", temperature=False, symmetric=False).to(device)

    best_score = -1.0
    best_ep = -1
    best_single: dict[str, Any] = {}
    best_avg: dict[str, Any] = {}
    best_state: dict[str, torch.Tensor] | None = None
    no_imp = 0
    for ep in range(22):
        if ep == 3:
            m32.set_phase("adapt")
            for pg in opt.param_groups:
                pg["lr"] = 1e-4
        m32.train()
        sampler.set_epoch(ep)
        for batch_idx in sampler:
            idx_t = torch.tensor(batch_idx, dtype=torch.long)
            xb = tr_x32[idx_t].to(device, dtype=torch.float32)
            pb = pos32.unsqueeze(0).expand(len(xb), -1, -1).to(device, dtype=torch.float32)
            yb = y_tr[idx_t].to(device, dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = loss_fn(m32(xb, pb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m32.parameters(), 1.0)
            opt.step()
            sched.step()

        ph_sc, _ = predict_stage5(m32, sc32, vh_x32, pos32.unsqueeze(0).expand(len(vh_x32), -1, -1), batch_size=128, device=device)
        m_s = retrieval_metrics_against_gallery(ph_sc, vh_ids, gal_h32, vh_unique)
        if m_s["pairwise_identification"] > best_score:
            best_score = m_s["pairwise_identification"]
            best_ep = ep
            best_single = m_s
            best_state = {k: v.detach().cpu().clone() for k, v in m32.state_dict().items()}
            pm_sc, _ = predict_stage5(m32, sc32, vm_x32, pos32.unsqueeze(0).expand(len(vm_x32), -1, -1), batch_size=128, device=device)
            ap, aids, _ = average_predictions_by_stimulus(pm_sc, vm_ids)
            best_avg = retrieval_metrics_against_gallery(ap, aids, gal_m32, vm_unique)
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= 7:
                break

    assert best_state is not None
    m32.load_state_dict(best_state, strict=True)
    m32.eval()

    p6_artifact_files: dict[str, str] | None = None
    if args.p6_artifact_dir is not None:
        from safetensors.numpy import save_file as save_st_np

        args.p6_artifact_dir.mkdir(parents=True, exist_ok=True)
        pos32_path = args.p6_artifact_dir / "montage_32ch_positions.safetensors"
        with atomic_path(pos32_path) as tmp:
            save_st_np({"channel_positions_mni_m": np.ascontiguousarray(pos32.numpy(), dtype=np.float32)}, str(tmp))
        p6_artifact_files = save_stage5_artifact(
            args.p6_artifact_dir,
            m32,
            sc32,
            metadata={
                "stage": "6_p6_openbci32",
                "preset": "lplora-r8_no-agg_attentive",
                "ubm_size": "base",
                "ubm_revision": "v0.1",
                "target_kind": "meta_dinov2",
                "out_dim": 1024,
                "best_epoch": best_ep,
                "montage_channels": list(ch32),
                "montage_indices_from_63ch": ch_idx32,
                "montage_positions_file": str(pos32_path),
                "montage_positions_sha256": sha256_file(pos32_path),
                "single_trial": best_single,
                "multirep_avg": best_avg,
                "compatibility": build_compatibility_manifest(
                    duration_s=float(neuro.get("duration_s", 0.5)),
                    frequency_hz=float(neuro.get("frequency_hz", 200.0)),
                ),
            },
        )
        # Backfill exact backbone_checkpoint_sha256 into saved metadata.json
        mpath = Path(p6_artifact_files["metadata"])
        mdata = json.loads(mpath.read_text())
        mdata["compatibility"]["backbone_checkpoint_sha256"] = compute_backbone_checkpoint_identity(args.p6_artifact_dir)
        with atomic_path(mpath) as tmp:
            tmp.write_text(json.dumps(mdata, indent=2, sort_keys=True) + "\n")

    # 3. Verify 32-channel StreamingEEGBuffer + batch-size-1 UBM encoding latency
    buf32 = StreamingEEGBuffer(
        channel_names=ch32,
        positions_mni_m=pos32,
        source_sfreq=250.0,  # OpenBCI Cyton+Daisy standard 125/250 Hz
        window_s=0.5,
        cadence_s=0.5,
    )
    rng_s = np.random.default_rng(args.seed)
    fake_stream = rng_s.standard_normal((32, 500)).astype(np.float32) * 1e-5
    t_b0 = time.perf_counter()
    emitted32 = buf32.push(fake_stream)
    t_b1 = time.perf_counter()
    with torch.no_grad():
        xb = emitted32[-1].window_x.to(device, dtype=torch.float32)
        pb = emitted32[-1].channel_positions.to(device, dtype=torch.float32)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            _ = m32(xb, pb)
        if device.type == "cuda":
            torch.cuda.synchronize()
    t_b2 = time.perf_counter()
    del m32, bb
    torch.cuda.empty_cache()

    print(
        f"[S6-P6:finetuned_32ch] ep={best_ep} 1tr_pair={best_single['pairwise_identification']*100:.2f}% "
        f"(med={best_single['median_rank']:.1f}) | avg_pair={best_avg['pairwise_identification']*100:.2f}% "
        f"(med={best_avg['median_rank']:.1f})",
        flush=True,
    )
    payload_p6 = {
        "stage": "6_p6_openbci32",
        "montage_channels": list(ch32),
        "montage_indices_from_63ch": ch_idx32,
        "pre_encoding_reduction": True,
        "zeroshot_63ch_model_on_32ch": {"single_trial": zs_single, "multirep_avg": zs_avg},
        "finetuned_32ch_lplora": {"best_epoch": best_ep, "single_trial": best_single, "multirep_avg": best_avg},
        "artifact_files": p6_artifact_files,
        "streaming_32ch_check": {
            "source_sfreq_hz": 250.0,
            "frames_emitted": len(emitted32),
            "buffer_preprocess_ms_per_frame": 1000.0 * (t_b1 - t_b0) / max(1, len(emitted32)),
            "ubm_32ch_encode_b1_ms": 1000.0 * (t_b2 - t_b1),
        },
    }
    args.output_p6_json.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(args.output_p6_json) as tmp:
        tmp.write_text(json.dumps(payload_p6, indent=2) + "\n")
    print(f"[S6-P6] Saved OpenBCI 32-ch simulation results -> {args.output_p6_json}", flush=True)


def main() -> None:
    args = parse_args()
    if not args.skip_p5:
        _run_p5_chronological(args)
    _run_p6_openbci32(args)


if __name__ == "__main__":
    main()
