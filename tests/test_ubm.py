from unittest.mock import Mock

import pytest
import torch

from mindseye.models import ubm


@pytest.fixture
def wrapped(tmp_path, monkeypatch):
    fif = tmp_path / "example_raw.fif"
    fif.touch()
    xyz = torch.tensor([[.01, .09, .02], [-.01, .09, .02]])
    monkeypatch.setattr(ubm, "_geometry", lambda *a: (("Fp1", "Fp2"), xyz, 8.))
    config = {"brain_model_config": {"encoder_dim": 768, "tokenizers": {"eeg": {
        "extractor": {"frequency": 200., "picks": ["eeg"], "channel_order": "per_recording",
                      "filter": [.1, 75], "notch_filter": [50, 60], "scaler": "RobustScaler", "clamp": 20},
        "patchifiers": {"time": {"patch_size": 100}, "space": {"position_extractor": {
            "coord_frame": "mni", "normalize": None, "factor": 1, "layout_or_montage_name": None}}}}}}}
    monkeypatch.setattr(ubm, "_release", lambda *a: ("a"*40, config, "b"*64))
    def process(path, *, starts, duration):
        return {"x": torch.arange(round(duration*200)).float().div(100).repeat(len(starts), 2, 1),
                "channel_positions": xyz.expand(len(starts), -1, -1).clone()}

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

        def forward(self, *, x, channel_positions):
            assert not self.training and not self.weight.requires_grad and torch.is_inference_mode_enabled()
            n = 2*((x.shape[-1]+99)//100)
            return torch.arange(1, n*768+1).reshape(1, n, 768).expand(len(x), -1, -1).float()

    processor = Mock(side_effect=process)
    lp, le = Mock(return_value=processor), Mock(return_value=Encoder())
    monkeypatch.setattr(ubm, "_loaders", lambda: (lp, le))
    wrapper = ubm.UBMEncoder("base", "v0.1", "cpu")
    lp.assert_called_once_with("base", device="eeg", revision="a"*40)
    le.assert_called_once_with("base", device="eeg", revision="a"*40, progress=False)
    return wrapper, processor, fif


def test_native_api_and_pool(wrapped):
    wrapper, processor, path = wrapped
    tokens, pooled = wrapper.encode(path, [1., 3.], .75)
    processor.assert_called_once_with(path, starts=[1., 3.], duration=.75)
    assert tokens.shape == (2, 4, 768)
    torch.testing.assert_close(pooled, tokens.mean(1))
    assert wrapper.last_input["channels"] == ["Fp1", "Fp2"]
    assert wrapper.revision == wrapper.contract["revision"] == "a"*40


def test_native_processed_return_does_not_change_frozen_tokens(wrapped):
    wrapper, _, path = wrapped
    tokens, pooled, x, pos = wrapper.encode(path, [1., 3.], .75, return_processed=True)
    assert x.shape == (2, 2, 150) and pos.shape == (2, 2, 3)
    torch.testing.assert_close(pooled, tokens.float().mean(1))
    torch.testing.assert_close(x[0, 0], torch.arange(150).float() / 100)
    assert not x.requires_grad and not pos.requires_grad


@pytest.mark.parametrize("starts,duration", [([], 1), ([-1], 1), ([0], 0), ([8], 1), ([float("nan")], 1)])
def test_bad_window_before_processing(wrapped, starts, duration):
    wrapper, processor, path = wrapped
    with pytest.raises(ValueError, match="Window"):
        wrapper.encode(path, starts, duration)
    processor.assert_not_called()


@pytest.mark.parametrize("fault", ["swapped", "invalid_position", "aux_channel", "nonfinite",
                                    "flat", "saturated", "samples", "label"])
def test_reject_processor_contract_violations(wrapped, fault):
    wrapper, processor, path = wrapped
    inputs = processor.side_effect(path, starts=[0], duration=1)
    if fault == "swapped":
        inputs["channel_positions"] = inputs["channel_positions"].flip(1)
    elif fault == "invalid_position":
        inputs["channel_positions"][0, 0, 2] = float("nan")
    elif fault == "aux_channel":
        inputs["x"] = inputs["x"].repeat(1, 2, 1)
    elif fault == "nonfinite":
        inputs["x"][0, 1, 3] = float("nan")
    elif fault == "flat":
        inputs["x"][0, 1] = 0
    elif fault == "saturated":
        inputs["x"][0, 1, :100] = 20
    elif fault == "samples":
        inputs["x"] = inputs["x"][..., :-1]
    else:
        inputs["target_id"] = "not EEG"
    processor.side_effect = None
    processor.return_value = inputs
    with pytest.raises(ValueError):
        wrapper.encode(path, [0], 1)


@pytest.mark.parametrize("fault", ["shape", "nan", "zeros"])
def test_invalid_neural_representation(wrapped, fault):
    wrapper, _, path = wrapped
    tokens = torch.zeros(1, 4, 767 if fault == "shape" else 768)
    if fault == "nan":
        tokens[0, 1, 0] = float("nan")
    wrapper.encoder = Mock(return_value=tokens)
    with pytest.raises(ValueError):
        wrapper.encode(path, [0], 1)


@pytest.mark.parametrize("montage", [True, False])
def test_real_fif_header_geometry_and_eeg_picks(tmp_path, montage):
    import mne
    import numpy as np

    info = mne.create_info(["Fp2", "STI", "Fp1"], 250, ["eeg", "stim", "eeg"])
    raw = mne.io.RawArray(np.zeros((3, 250)), info, verbose=False)
    if montage:
        raw.set_montage("standard_1020")
    path = tmp_path / "geometry_raw.fif"
    raw.save(path, verbose=False)
    if not montage:
        with pytest.raises(ValueError, match="electrode positions"):
            ubm._geometry(path, path.stat().st_mtime_ns, path.stat().st_size)
        return
    names, positions, duration = ubm._geometry(path, path.stat().st_mtime_ns, path.stat().st_size)
    assert names == ("Fp2", "Fp1") and positions.shape == (2, 3) and duration == 1.
    assert positions[0, 0] > 0 > positions[1, 0]


def test_oracle_detects_silent_random_initialization(tmp_path):
    import runpy
    from pathlib import Path
    from safetensors.torch import save_file

    verify = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/smoke_ubm.py"))[
        "verify_rae_parameters"]
    model = torch.nn.Linear(2, 3)
    checkpoint = tmp_path / "model.safetensors"
    save_file(model.state_dict(), str(checkpoint))
    assert verify(model, checkpoint)["verified_checkpoint_tensors"] == 2
    with torch.no_grad():
        model.weight.add_(1)
    with pytest.raises(ValueError, match="does not match released weights"):
        verify(model, checkpoint)
