"""Stage 6 P0.6 / P5 / P6: Causal bounded-latency EEG preprocessing, streaming ring buffer,
continuous latent-space updates, and pre-encoding 32-channel OpenBCI montage reduction.

Design invariants:
1. Causal preprocessing (`CausalUBMPreprocessor`): uses strictly causal SOS IIR filters
   (`scipy.signal.sosfilt`, zero future lookahead), bounded-latency causal resampling, and
   past-only running robust IQR scaling before UBM clamping.
2. Pre-encoding OpenBCI montage reduction (`reduce_montage_before_ubm`): reduces raw/input
   EEG channels `(..., C_in, T)` -> `(..., 32, T)` and matching 3D MNI coordinates `(32, 3)`
   STRICTLY BEFORE UBM encoding — never by dropping UBM output tokens!
3. Streaming acquisition interface (`StreamingEEGBuffer`): rolling ring buffer accepting
   raw chunks `(C, n_chunk)` with verified channel order & 3D electrode geometry and
   configurable inference cadence.
4. Continuous latent updates (`slerp_latents`, `adaptive_denoise_strength`): supports
   independent generation, previous-image initialization, persistent VAE latent updates,
   and embedding-velocity-driven adaptive denoising strength.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy import signal

# Standard 32-channel 10-20 / 10-10 montage matching a physical 32-ch OpenBCI Cyton+Daisy cap,
# emphasizing occipital/parietal/temporal visual coverage alongside standard frontal/central anchors.
OPENBCI_32_CHANNELS: tuple[str, ...] = (
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
    "FC5", "FC1", "FC2", "FC6",
    "T7", "C3", "Cz", "C4", "T8",
    "CP5", "CP1", "CP2", "CP6",
    "P7", "P3", "Pz", "P4", "P8",
    "PO7", "PO3", "POz", "PO4", "PO8",
    "O1", "O2",
)


def reduce_montage_before_ubm(
    x: np.ndarray | torch.Tensor,
    channel_names: Sequence[str],
    positions_mni_m: np.ndarray | torch.Tensor,
    target_channels: Sequence[str] = OPENBCI_32_CHANNELS,
) -> tuple[torch.Tensor, tuple[str, ...], torch.Tensor, list[int]]:
    """Reduce EEG channels and 3D MNI coordinates STRICTLY BEFORE UBM encoding (P6).

    Matches `target_channels` case-insensitively while preserving `target_channels` order.
    Raises `ValueError` if any requested channel is missing from the recording montage.
    """
    ch_lookup = {str(c).strip().lower(): i for i, c in enumerate(channel_names)}
    indices: list[int] = []
    missing: list[str] = []
    matched_names: list[str] = []
    for name in target_channels:
        key = str(name).strip().lower()
        if key not in ch_lookup:
            missing.append(str(name))
        else:
            idx = ch_lookup[key]
            indices.append(idx)
            matched_names.append(str(channel_names[idx]))
    if missing:
        raise ValueError(f"Requested OpenBCI montage channels missing from recording: {missing}")

    x_t = torch.as_tensor(x)
    pos_t = torch.as_tensor(positions_mni_m, dtype=torch.float32)
    idx_t = torch.tensor(indices, dtype=torch.long)

    if x_t.ndim == 2:
        x_red = x_t[idx_t]
    elif x_t.ndim == 3:
        x_red = x_t[:, idx_t, :]
    else:
        raise ValueError(f"Expected 2D (C, T) or 3D (N, C, T) EEG tensor, got {tuple(x_t.shape)}")

    if pos_t.ndim == 2:
        pos_red = pos_t[idx_t]
    elif pos_t.ndim == 3:
        pos_red = pos_t[:, idx_t, :]
    else:
        raise ValueError(f"Expected 2D (C, 3) or 3D (N, C, 3) positions, got {tuple(pos_t.shape)}")

    return x_red, tuple(matched_names), pos_red, indices


class CausalUBMPreprocessor:
    """Explicitly causal, bounded-latency EEG preprocessor compatible with UBM Base v0.1 (P5 & P6).

    Operates strictly on past & present samples (`sosfilt` with carried filter state `zi`,
    causal stride/block resampling to `target_sfreq=200 Hz`, and past-only rolling median/IQR
    robust scaling followed by symmetric clamping at `clamp=20.0`).
    """

    def __init__(
        self,
        *,
        source_sfreq: float,
        n_channels: int,
        target_sfreq: float = 200.0,
        bandpass_hz: tuple[float, float] = (0.5, 40.0),
        notch_hz: float | None = 50.0,
        clamp: float = 20.0,
        scale_history_s: float = 10.0,
    ) -> None:
        self.source_sfreq = float(source_sfreq)
        self.n_channels = int(n_channels)
        self.target_sfreq = float(target_sfreq)
        self.bandpass_hz = bandpass_hz
        self.notch_hz = notch_hz
        self.clamp = float(clamp)
        self.scale_history_samples = max(200, int(round(scale_history_s * self.target_sfreq)))

        nyq = 0.5 * self.source_sfreq
        lo = max(1e-3, bandpass_hz[0] / nyq)
        hi = min(0.99, bandpass_hz[1] / nyq)
        self._bp_sos = signal.butter(4, [lo, hi], btype="bandpass", output="sos")
        self._bp_zi = np.zeros((self._bp_sos.shape[0], self.n_channels, 2), dtype=np.float64)

        self._notch_sos: np.ndarray | None = None
        self._notch_zi: np.ndarray | None = None
        if notch_hz is not None and 0.0 < notch_hz < nyq:
            b, a = signal.iirnotch(notch_hz / nyq, Q=30.0)
            self._notch_sos = signal.tf2sos(b, a)
            self._notch_zi = np.zeros((self._notch_sos.shape[0], self.n_channels, 2), dtype=np.float64)

        self._history = np.zeros((self.n_channels, 0), dtype=np.float32)
        self._resample_phase = 0.0

    def reset(self) -> None:
        self._bp_zi.fill(0.0)
        if self._notch_zi is not None:
            self._notch_zi.fill(0.0)
        self._history = np.zeros((self.n_channels, 0), dtype=np.float32)
        self._resample_phase = 0.0

    def _causal_resample(self, chunk: np.ndarray) -> np.ndarray:
        """Causal linear-interpolation resampling from `source_sfreq` -> `target_sfreq`."""
        n_in = chunk.shape[1]
        if n_in == 0:
            return np.zeros((self.n_channels, 0), dtype=np.float32)
        if abs(self.source_sfreq - self.target_sfreq) < 1e-6:
            return chunk.astype(np.float32, copy=False)
        step = self.source_sfreq / self.target_sfreq
        # Positions inside [0, n_in) using carried fractional phase (zero future samples!)
        positions = np.arange(self._resample_phase, n_in - 1e-9, step, dtype=np.float64)
        if len(positions) == 0:
            self._resample_phase -= n_in
            return np.zeros((self.n_channels, 0), dtype=np.float32)
        self._resample_phase = float(positions[-1] + step - n_in)
        i0 = np.floor(positions).astype(np.int64)
        i1 = np.minimum(i0 + 1, n_in - 1)
        frac = (positions - i0).astype(np.float32)[None, :]
        return ((1.0 - frac) * chunk[:, i0] + frac * chunk[:, i1]).astype(np.float32)

    def push_chunk(self, raw_chunk: np.ndarray) -> np.ndarray:
        """Filter, resample, and causally robust-scale one incoming raw EEG chunk `(C, n_samples)`."""
        arr = np.asarray(raw_chunk, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != self.n_channels:
            raise ValueError(f"Expected raw chunk ({self.n_channels}, T), got {arr.shape}")
        if arr.shape[1] == 0:
            return np.zeros((self.n_channels, 0), dtype=np.float32)

        # Stateful causal bandpass (axis=-1, zi shape (n_sections, C, 2) -> transpose for scipy)
        zi_bp = np.transpose(self._bp_zi, (0, 1, 2))
        y, zf_bp = signal.sosfilt(self._bp_sos, arr, axis=-1, zi=zi_bp)
        self._bp_zi = zf_bp

        if self._notch_sos is not None and self._notch_zi is not None:
            y, zf_n = signal.sosfilt(self._notch_sos, y, axis=-1, zi=self._notch_zi)
            self._notch_zi = zf_n

        ds = self._causal_resample(y)
        if ds.shape[1] == 0:
            return ds

        # Update past-only rolling history for causal robust scaling (median & IQR)
        if self._history.shape[1] == 0:
            self._history = ds.copy()
        else:
            self._history = np.concatenate([self._history, ds], axis=1)
        if self._history.shape[1] > self.scale_history_samples:
            self._history = self._history[:, -self.scale_history_samples :]

        med = np.median(self._history, axis=1, keepdims=True).astype(np.float32)
        q25, q75 = np.percentile(self._history, [25.0, 75.0], axis=1)
        iqr = np.maximum((q75 - q25).astype(np.float32)[:, None], 1e-6)
        scaled = (ds - med) / iqr
        return np.clip(scaled, -self.clamp, self.clamp).astype(np.float32)


@dataclass
class StreamingFrame:
    frame_index: int
    end_time_s: float
    window_x: torch.Tensor  # (1, C, T) float32
    channel_positions: torch.Tensor  # (1, C, 3) float32


class StreamingEEGBuffer:
    """Rolling ring-buffer acquisition interface with verified electrode geometry & cadence (P6)."""

    def __init__(
        self,
        *,
        channel_names: Sequence[str],
        positions_mni_m: np.ndarray | torch.Tensor,
        source_sfreq: float,
        target_sfreq: float = 200.0,
        window_s: float = 0.5,
        cadence_s: float = 0.5,
        notch_hz: float | None = 50.0,
    ) -> None:
        self.channel_names = tuple(str(c) for c in channel_names)
        self.positions_mni_m = torch.as_tensor(positions_mni_m, dtype=torch.float32).clone()
        if self.positions_mni_m.shape != (len(self.channel_names), 3):
            raise ValueError(
                f"Positions shape {tuple(self.positions_mni_m.shape)} != ({len(self.channel_names)}, 3)"
            )
        if not torch.isfinite(self.positions_mni_m).all():
            raise ValueError("Non-finite electrode coordinates in StreamingEEGBuffer")
        self.source_sfreq = float(source_sfreq)
        self.target_sfreq = float(target_sfreq)
        self.window_s = float(window_s)
        self.cadence_s = float(cadence_s)
        self.window_samples = int(round(window_s * target_sfreq))
        self.cadence_samples = max(1, int(round(cadence_s * target_sfreq)))
        self.pre = CausalUBMPreprocessor(
            source_sfreq=source_sfreq,
            n_channels=len(self.channel_names),
            target_sfreq=target_sfreq,
            notch_hz=notch_hz,
        )
        self._ring = np.zeros((len(self.channel_names), self.window_samples), dtype=np.float32)
        self._total_target_samples = 0
        self._samples_since_emit = 0
        self._frame_idx = 0

    def push(self, raw_chunk: np.ndarray) -> list[StreamingFrame]:
        """Push raw EEG chunk `(C, n_samples)` and emit ready `(1, C, T)` windows at `cadence_s`."""
        proc = self.pre.push_chunk(raw_chunk)
        frames: list[StreamingFrame] = []
        n = proc.shape[1]
        for i in range(n):
            self._ring[:, :-1] = self._ring[:, 1:]
            self._ring[:, -1] = proc[:, i]
            self._total_target_samples += 1
            self._samples_since_emit += 1
            if (
                self._total_target_samples >= self.window_samples
                and self._samples_since_emit >= self.cadence_samples
            ):
                self._samples_since_emit = 0
                frames.append(
                    StreamingFrame(
                        frame_index=self._frame_idx,
                        end_time_s=self._total_target_samples / self.target_sfreq,
                        window_x=torch.from_numpy(self._ring.copy()).unsqueeze(0),
                        channel_positions=self.positions_mni_m.unsqueeze(0),
                    )
                )
                self._frame_idx += 1
        return frames


def slerp_latents(z0: torch.Tensor, z1: torch.Tensor, alpha: float) -> torch.Tensor:
    """Spherical linear interpolation between two latent tensors `(B, C, H, W)`."""
    a = float(np.clip(alpha, 0.0, 1.0))
    if a <= 0.0:
        return z0.clone()
    if a >= 1.0:
        return z1.clone()
    v0 = z0.float().reshape(z0.shape[0], -1)
    v1 = z1.float().reshape(z1.shape[0], -1)
    n0 = v0.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    n1 = v1.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    dot = ((v0 / n0) * (v1 / n1)).sum(dim=-1, keepdim=True).clamp(-0.9999, 0.9999)
    omega = torch.acos(dot)
    sin_o = torch.sin(omega).clamp(min=1e-6)
    w0 = torch.sin((1.0 - a) * omega) / sin_o
    w1 = torch.sin(a * omega) / sin_o
    blended_dir = w0 * (v0 / n0) + w1 * (v1 / n1)
    blended_norm = (1.0 - a) * n0 + a * n1
    return (blended_dir * blended_norm).reshape_as(z0).to(z0.dtype)


def adaptive_denoise_strength(
    z_curr: torch.Tensor,
    z_prev: torch.Tensor | None,
    *,
    s_min: float = 0.50,
    s_max: float = 0.92,
    gain: float = 1.2,
) -> float:
    """Compute adaptive denoising strength driven by EEG embedding change `1 - cos(z_t, z_{t-1})`."""
    if z_prev is None:
        return 1.0
    cos = float(
        F.cosine_similarity(z_curr.float().reshape(1, -1), z_prev.float().reshape(1, -1)).item()
    )
    delta = max(0.0, 1.0 - cos)
    return float(np.clip(s_min + gain * delta, s_min, s_max))
