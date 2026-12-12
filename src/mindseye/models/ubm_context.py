"""Dataset-independent target/context extraction with the frozen native UBM wrapper."""
from __future__ import annotations

import math
from contextlib import contextmanager
from pathlib import Path

import torch

from mindseye.cache import atomic_path, digest, sha256_file


@contextmanager
def capture_ubm_layers(encoder, depths):
    """Observe native packed transformer blocks without modifying the frozen forward."""
    transformer = encoder.encoder.model.encoder
    layers = transformer.layers
    if not depths or any(str(depth - 1) not in layers for depth in depths):
        raise ValueError("requested UBM transformer depth is unavailable")
    if len(set(depths)) != len(depths) or max(depths) != len(layers):
        raise ValueError("include the final depth exactly once for native-output verification")
    masks, captured, handles = [], {depth: [] for depth in depths}, []

    def input_hook(_module, args, kwargs):
        sequence = args[0]
        valid = kwargs.get("mask")
        if valid is None:
            valid = torch.ones(sequence.shape[:2], dtype=torch.bool, device=sequence.device)
        masks.append(valid.detach().cpu())

    def layer_hook(depth):
        def hook(_module, _args, output):
            if len(masks) <= len(captured[depth]):
                raise ValueError("UBM block ran without a matching sequence mask")
            mask = masks[len(captured[depth])]
            if output.ndim != 3 or output.shape[0] != 1 or output.shape[1] != int(mask.sum()):
                raise ValueError("unexpected packed UBM block geometry")
            # Use the released final RMSNorm for each layer, including final;
            # the final capture must reproduce the unmodified native tokens.
            normalized = transformer.norm(output[0]).float().cpu()
            dense = normalized.new_zeros((*mask.shape, normalized.shape[-1]))
            dense[mask] = normalized
            registers = encoder.encoder.model.config.n_register_tokens
            captured[depth].append(dense[:, :-registers] if registers else dense)
        return hook

    try:
        handles.append(transformer.register_forward_pre_hook(input_hook, with_kwargs=True))
        for depth in depths:
            handles.append(layers[str(depth - 1)].register_forward_hook(layer_hook(depth)))
        yield captured
    finally:
        for handle in handles:
            handle.remove()


def native_recording(trial, cache_dir):
    """Stage a BDF as native FIF without filtering, resampling or rereferencing."""
    path = Path(trial.recording_path)
    if path.suffix == ".fif":
        return path
    if path.suffix != ".bdf" or trial.position_frame != "head":
        raise ValueError("need FIF or a BDF with verified head-frame geometry")
    import mne

    identity = digest(dict(source_sha256=sha256_file(path), channel_order=trial.channels,
                           xyz_head_m=trial.positions_m, sfreq=trial.sfreq, samples=trial.n_samples,
                           conversion="BDF to double-precision FIF; continuous volts", mne=mne.__version__))
    fif = Path(cache_dir) / f"{identity}_raw.fif"
    marker = fif.with_suffix(".sha256")
    if marker.exists() and fif.is_file() and marker.read_text().strip() == sha256_file(fif):
        return fif
    with mne.io.read_raw_bdf(path, preload=False, verbose="error") as raw:
        if raw.n_times > trial.n_samples:
            if not any(a["description"] == "BAD_ACQ_SKIP"
                       and round((a["onset"] - raw.first_time) * trial.sfreq) == trial.n_samples
                       and round(a["duration"] * trial.sfreq) == raw.n_times - trial.n_samples
                       for a in raw.annotations):
                raise ValueError("unverified trailing BDF samples")
            raw.crop(tmax=(trial.n_samples - 1) / trial.sfreq)
        if (tuple(raw.ch_names) != trial.channels or raw.info["sfreq"] != trial.sfreq
                or raw.n_times != trial.n_samples or set(raw.get_channel_types()) != {"eeg"}):
            raise ValueError("raw BDF header differs from manifest")
        raw.set_montage(mne.channels.make_dig_montage(
            ch_pos=dict(zip(trial.channels, trial.positions_m, strict=True)), coord_frame="head"))
        # Preflight avoids publishing a dangling split FIF; one BDF run fits below 2 GiB.
        if raw.n_times * len(raw.ch_names) * 8 > 1_500_000_000:
            raise ValueError("recording exceeds the single-file native staging budget")
        with atomic_path(fif) as temp:
            raw.save(temp, fmt="double", overwrite=True, verbose="error")
    with atomic_path(marker) as temp:
        temp.write_text(sha256_file(fif) + "\n")
    return fif


def encode_windows(encoder, windows, *, target_response=(0., .2), native_fif=None,
                   return_processed=False):
    """Encode one bounded batch from one verified recording and retain channel/time order.

    The native processor currently reads FIF. An adapter must publish verified
    FIF (volts and head-frame montage) for a source in any other format.
    """
    windows = tuple(windows)
    if not windows or any(w.rejection for w in windows):
        raise ValueError("only nonempty eligible window batches can be encoded")
    first = windows[0]
    t = first.trial
    if any((w.trial.recording_id, w.trial.recording_path, w.duration_s, w.onset_offset_s)
           != (t.recording_id, t.recording_path, first.duration_s, first.onset_offset_s) for w in windows):
        raise ValueError("native batch must share a recording and window geometry")
    if t.position_frame != "head":
        raise ValueError("native UBM FIF requires head-frame positions")
    indices = first.target_patches(encoder.frequency, encoder.patch_size, target_response)
    if not indices:
        raise ValueError("target response does not intersect an encoder time patch")
    patches = math.ceil(round(first.duration_s * encoder.frequency) / encoder.patch_size)
    starts = [w.start_sample / t.sfreq for w in windows]
    path = str(native_fif) if native_fif is not None else t.recording_path
    if Path(path).suffix != ".fif":
        raise ValueError("stage the recording as native FIF before encoding")
    result = encoder.encode(path, starts, first.duration_s, return_processed=True) if return_processed \
        else encoder.encode(path, starts, first.duration_s)
    tokens = result[0]
    if tuple(encoder.last_input["channels"]) != t.channels:
        raise ValueError("encoder channel order differs from manifest")
    tokens = tokens.reshape(len(windows), len(t.channels), patches, encoder.width)
    if return_processed:
        return tokens, indices, result[2:]
    return tokens, indices


def average_repetitions(representations):
    """Aggregate aligned windows/tokens without flattening the channel/time axes."""
    representations = tuple(representations)
    if (not representations or any(x.shape != representations[0].shape for x in representations)
            or any(not torch.isfinite(x).all() for x in representations)):
        raise ValueError("repetition shapes must match and values must be finite")
    return torch.stack(representations).float().mean(dim=0)


@torch.inference_mode()
def encode_processed_average(encoder, inputs):
    """Average natively filtered/scaled, onset-aligned EEG before the frozen transformer."""
    inputs = tuple(inputs)
    if not inputs:
        raise ValueError("empty pre-encoder repetition group")
    x0, pos0 = inputs[0]
    if (x0.ndim != 2 or pos0.shape != (x0.shape[0], 3)
            or x0.shape[0] < 1 or x0.shape[1] < 1):
        raise ValueError("invalid native EEG/geometry shape")
    for x, pos in inputs:
        if (x.shape != x0.shape or pos.shape != pos0.shape
                or not torch.isfinite(x).all() or not torch.isfinite(pos).all()
                or not torch.allclose(pos, pos0, rtol=1e-5, atol=1e-6)):
            raise ValueError("repetition channel order or head geometry differs")
    x = torch.stack([a.float() for a, _ in inputs]).mean(0)
    if (x.amax(-1) == x.amin(-1)).any():
        raise ValueError("flat averaged EEG channel")
    tokens = encoder.encoder(x=x[None], channel_positions=pos0[None])
    patches = math.ceil(x.shape[-1] / encoder.patch_size)
    if tokens.shape != (1, len(pos0) * patches, encoder.width) or not torch.isfinite(tokens).all():
        raise ValueError("invalid averaged EEG neural tokens")
    return tokens.reshape(len(pos0), patches, encoder.width)
