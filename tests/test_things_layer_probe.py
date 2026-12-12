from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from mindseye.datasets.recordings import RecordingManifest, WindowSpec
from mindseye.models.ubm_context import capture_ubm_layers
import scripts.probe_things_layers as probe
from test_recordings import trial


def test_capture_native_packed_blocks_and_final_equivalence():
    class Transformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleDict({
                "0": torch.nn.Identity(), "1": torch.nn.Identity(),
            })
            self.norm = torch.nn.Identity()

        def forward(self, x, *, mask):
            packed = x[mask][None]
            for layer in self.layers.values():
                packed = layer(packed + 1)
            result = torch.zeros_like(x)
            result[mask] = self.norm(packed[0])
            return result

    transformer = Transformer()
    encoder = SimpleNamespace(encoder=SimpleNamespace(
        model=SimpleNamespace(encoder=transformer, config=SimpleNamespace(n_register_tokens=0))))
    x = torch.ones(2, 3, 4)
    mask = torch.tensor([[True, False, True], [True, True, True]])
    with capture_ubm_layers(encoder, (1, 2)) as captures:
        final = transformer(x, mask=mask)
    torch.testing.assert_close(captures[2][0], final)
    assert torch.count_nonzero(captures[1][0][~mask]) == 0
    assert all(not layer._forward_hooks for layer in transformer.layers.values())
    assert not transformer._forward_pre_hooks
    with pytest.raises(ValueError, match="final depth"):
        with capture_ubm_layers(encoder, (1,)):
            pass


def test_layer_probe_atomic_quality_exclusion_and_nested_budgets(monkeypatch):
    manifest = RecordingManifest((trial(200, image="good"), trial(400, image="bad")))
    windows = [{w.trial.sample_id: w for w in manifest.windows(spec)}
               for spec in (WindowSpec(0, 1), WindowSpec(-.5, 1))]
    selected = {k: (windows[0][k], windows[1][k]) for k in windows[0]}
    stack = []

    @contextmanager
    def capture(_encoder, depths):
        rows = {d: [] for d in depths}
        stack.append(rows)
        yield rows
        stack.pop()

    def encode(_encoder, batch, *, native_fif):
        rows = list(batch)
        if any(w.trial.image_id == "bad" for w in rows):
            raise ValueError("Saturated EEG channel (at least half the samples at clip limit)")
        index = 0 if rows[0].onset_offset_s == 0 else 1
        tokens = torch.ones(len(rows), 2, index + 2, 4)
        if stack:
            stack[-1][1].append(tokens.flatten(1, 2).clone())
            stack[-1][2].append(tokens.flatten(1, 2).clone())
        return tokens, (index,)

    monkeypatch.setattr(probe, "capture_ubm_layers", capture)
    monkeypatch.setattr(probe, "encode_windows", encode)
    features = {f"layer_{d}_{m}": {} for d in (1, 2) for m in ("target", "all")}
    rejected = {}
    probe.extract_layers(object(), selected, list(selected), "source.fif", (1, 2),
                         features, rejected)
    assert len(rejected) == 1
    assert all(set(f) == set(selected) - set(rejected) for f in features.values())
    good = next(k for k in selected if k not in rejected)
    groups = {("train", "good"): (good,) * 4}
    banks = probe.layer_budgets(groups, features, (1, 2))
    assert len(banks) == 8
    torch.testing.assert_close(banks["layer_2_target_post_4"][("train", "good")],
                               features["layer_2_target"][good])
