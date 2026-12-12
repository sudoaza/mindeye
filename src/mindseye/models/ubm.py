"""Frozen released EEG encoder; the native processor owns all signal preprocessing."""
from __future__ import annotations

import hashlib
import inspect
import json
import math
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch


SOURCE_REVISION = "8bb91c7dfe6336eb3839436aee4568d4b9bad0ed"
SOURCE_HASHES = {
    "checkpoints.py": "93350d84fd915364e9dd9df6d2a37d76c9ff530cc6122f046431466ae6b3634b",
    "processor.py": "f1b15ee33126304f945246fdade829115033aec9c71ec00b0fbe1de865a36ffc",
}


def _release(size, revision):
    from huggingface_hub import hf_hub_download

    if size not in {"xtiny", "tiny", "small", "base"}:
        raise ValueError(f"Expected an official UBM size, got {size!r}")
    path = Path(hf_hub_download(f"facebook/universal-brain-{size}", "config.json",
                                revision=revision))
    sha = path.parent.name  # Hub snapshot, not the symlink's target blob
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError(f"Cannot establish immutable Hub snapshot from {path}")
    return sha, json.loads(path.read_bytes()), hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=8)
def _geometry(path, mtime_ns, size_bytes):
    import mne
    from mne.io.constants import FIFF
    from neuralset.extractors.channels import fsaverage_head_to_mni

    with mne.io.read_raw_fif(path, preload=False, verbose=False) as raw:
        length = raw.n_times / raw.info["sfreq"]
        raw.pick(["eeg"], verbose=False)  # exactly the native EEG selection/order
        if any(ch["coord_frame"] != FIFF.FIFFV_COORD_HEAD for ch in raw.info["chs"]):
            raise ValueError("Native EEG transform requires head-frame electrode positions")
        xyz = np.asarray([ch["loc"][:3] for ch in raw.info["chs"]])
        if not np.isfinite(xyz).all() or (np.linalg.norm(xyz, axis=1) < 1e-6).any():
            raise ValueError("Missing or invalid FIF electrode positions")
        positions = mne.transforms.apply_trans(fsaverage_head_to_mni(), xyz)
        radius = np.linalg.norm(positions, axis=1)
        if ((radius < .01) | (radius > .25)).any() or len(np.unique(xyz, axis=0)) != len(xyz):
            raise ValueError("Duplicate or non-meter-scale FIF electrode positions")
        return tuple(raw.ch_names), torch.tensor(positions, dtype=torch.float32), length


def _loaders():
    from universal_brain import load_encoder, load_processor
    for fn in (load_processor, load_encoder):
        path = Path(inspect.getfile(fn))
        if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_HASHES.get(path.name):
            raise RuntimeError(f"{path.name} does not match UBM {SOURCE_REVISION}")
    return load_processor, load_encoder


class UBMEncoder:
    """Accept starts in seconds relative to the first FIF sample (not absolute annotation times)."""

    def __init__(self, size="base", revision="v0.1", compute_device="cpu"):
        load_processor, load_encoder = _loaders()
        self.revision, config, config_hash = _release(size, revision)
        self.size, self.compute_device = size, torch.device(compute_device)
        model = config["brain_model_config"]
        eeg = model["tokenizers"]["eeg"]
        ext = eeg["extractor"]
        space = eeg["patchifiers"]["space"]["position_extractor"]
        self.frequency = float(ext["frequency"])
        self.patch_size = int(eeg["patchifiers"]["time"]["patch_size"])
        self.width = int(model["encoder_dim"])
        self.contract = {
            "repo": f"facebook/universal-brain-{size}", "revision": self.revision,
            "source_revision": SOURCE_REVISION, "source_hashes": SOURCE_HASHES,
            "config_sha256": config_hash, "modality": "eeg", "frequency_hz": self.frequency,
            "time_patch_samples": self.patch_size, "width": self.width,
            "channel_order": ext["channel_order"], "picks": ext["picks"],
            "filter_hz": ext["filter"], "notch_hz": ext["notch_filter"],
            "scaler": ext["scaler"], "clamp": ext["clamp"],
            "position_frame": space["coord_frame"], "position_units": "meters (MNI305)",
            "token_order": "channel then time; final partial patch right-zero-padded",
            "pooling": "unweighted mean over native neural tokens in float32",
            "load_encoder": str(inspect.signature(load_encoder)),
            "load_processor": str(inspect.signature(load_processor)),
        }
        if (ext["picks"] != ["eeg"] or ext["channel_order"] != "per_recording"
                or space["coord_frame"] != "mni" or space["normalize"] is not None
                or space["factor"] != 1 or space["layout_or_montage_name"] is not None):
            raise ValueError("EEG processor geometry contract changed; verify before use")
        self.processor = load_processor(size, device="eeg", revision=self.revision)
        self.encoder = load_encoder(size, device="eeg", revision=self.revision, progress=False)
        self.encoder.to(self.compute_device).requires_grad_(False).eval()
        self.last_input = {}

    @torch.inference_mode()
    def encode(self, fif_path, starts, duration, *, return_processed=False):
        path = Path(fif_path).resolve(strict=True)
        stat = path.stat()
        names, expected_positions, length = _geometry(path, stat.st_mtime_ns, stat.st_size)
        starts = [float(s) for s in starts]
        if (not starts or not math.isfinite(duration) or duration <= 0 or
                any(not math.isfinite(s) or s < 0 or s + duration > length + 1e-8
                    for s in starts)):
            raise ValueError("Window outside FIF recording or invalid starts/duration")
        inputs = self.processor(path, starts=starts, duration=duration)
        if set(inputs) != {"x", "channel_positions"}:
            raise ValueError(f"Unexpected native EEG processor keys: {list(inputs)}")
        x, pos = inputs["x"], inputs["channel_positions"]
        samples = round(duration * self.frequency)
        if samples < 1 or x.shape != (len(starts), len(names), samples):
            raise ValueError(f"Unexpected native EEG window shape: {tuple(x.shape)}")
        if pos.shape != (*x.shape[:2], 3) or not torch.allclose(
                pos.cpu(), expected_positions.expand_as(pos), atol=1e-6, rtol=1e-5):
            raise ValueError("Native EEG positions do not match FIF channel order / MNI305 meters")
        if not torch.isfinite(x).all() or (x.amax(-1) == x.amin(-1)).any():
            raise ValueError("Non-finite or flat EEG channel in processed window")
        clamp = self.contract["clamp"]
        if clamp is not None and ((x.abs() >= clamp).float().mean(-1) >= .5).any():
            raise ValueError("Saturated EEG channel (at least half the samples at clip limit)")
        tokens = self.encoder(**inputs)  # device sub-batching is handled upstream
        n = len(names) * math.ceil(samples / self.patch_size)
        if tokens.shape != (len(starts), n, self.width) or not torch.isfinite(tokens).all():
            raise ValueError(f"Invalid native encoder tokens: {tuple(tokens.shape)}")
        if (tokens.abs().amax(-1) == 0).any() or (tokens.float().std((-2, -1)) == 0).any():
            raise ValueError("Padded or constant neural representation")
        self.last_input = {"channels": list(names), "positions_mni_m": pos[0].tolist(),
                           "input_shape": list(x.shape), "tokens_shape": list(tokens.shape),
                           "input_range": [x.min().item(), x.max().item()],
                           "token_dtype": str(tokens.dtype), "output_device": str(tokens.device)}
        if return_processed:
            return tokens, tokens.float().mean(1), x.detach().cpu(), pos.detach().cpu()
        return tokens, tokens.float().mean(1)
