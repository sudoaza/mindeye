"""Offline contracts; no Hub downloads and no dependency on a working GPU."""
import hashlib
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from mindseye.generation.rae_backend import (
    LATENT_SHAPE, MODEL_ID, MODEL_REVISION, NATIVE_TRANSFORM, RaeDecoderBackend, read_stimulus, stimulus_paths,
)


class NativeDouble(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(()), requires_grad=False)
        self.seen = []

    def encode(self, x):
        self.seen.append(x.clone())
        grid = F.adaptive_avg_pool2d(x + 0.1, (16, 16)).repeat(1, 256, 1, 1) * self.scale
        return SimpleNamespace(latent=grid)

    def decode(self, z):
        return SimpleNamespace(sample=F.interpolate(z[:, :3] * self.scale, size=(256, 256)))


@pytest.fixture
def backend():
    instance = RaeDecoderBackend(MODEL_ID, "cpu", False)
    instance.model = NativeDouble()
    return instance


def test_revision_keyword_and_frozen(monkeypatch):
    calls = []

    def load(model, **kwargs):
        calls.append((model, kwargs))
        return NativeDouble().requires_grad_(True), {"missing_keys": [], "unexpected_keys": []}

    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace(
        AutoencoderRAE=type("StubRAE", (), {"from_pretrained": staticmethod(load)})))
    backend = RaeDecoderBackend("org/test", "cpu", False, revision="pinned").load()
    backend.load()
    assert calls == [("org/test", {"revision": "pinned", "low_cpu_mem_usage": False,
                                  "output_loading_info": True})]
    assert not backend.model.training and not any(p.requires_grad for p in backend.model.parameters())
    assert RaeDecoderBackend().revision == MODEL_REVISION


def test_heterogeneous_native_transform_order_and_spaces(backend):
    arr = np.arange(35 * 27 * 3, dtype=np.uint8).reshape(35, 27, 3)
    inputs = [Image.fromarray(arr), Image.fromarray(arr[::2, ::2, 0]), Image.fromarray(255-arr).convert("RGBA")]
    result = backend.extract_rae_latent(inputs)
    # Check every source pixel *at the native encode boundary*, not just shape.
    expected = [torch.from_numpy(np.array(i.convert("RGB"))).permute(2, 0, 1).float()/255 for i in inputs]
    assert len(backend.model.seen) == 2
    torch.testing.assert_close(backend.model.seen[0], torch.stack([expected[0], expected[2]]))
    torch.testing.assert_close(backend.model.seen[1], expected[1][None])
    for i, x in enumerate(expected):
        single = backend.extract_rae_latent(x[None])
        for field in result:
            torch.testing.assert_close(result[field][i], single[field][0])
    assert result["tokens"].shape == (3, *LATENT_SHAPE)
    torch.testing.assert_close(result["global"], result["tokens"].mean((-2, -1)))
    torch.testing.assert_close(result["norm"], result["global"].norm(dim=1))
    torch.testing.assert_close(result["unit"].norm(dim=1), torch.ones(3))
    assert [x.size for x in backend.generate_from_embeds(result["tokens"])] == [(256, 256)] * 3


@pytest.mark.parametrize("x", [
    [], torch.empty(0, 3, 4, 4), torch.zeros(1, 1, 8, 8), torch.zeros(3, 8, 8),
    torch.ones(1, 3, 8, 8, dtype=torch.uint8), torch.full((1, 3, 4, 4), 1.01),
    torch.full((1, 3, 4, 4), -0.01), torch.full((1, 3, 4, 4), float("nan")),
])
def test_reject_invalid_image_inputs(backend, x):
    with pytest.raises(ValueError):
        backend.extract_rae_latent(x)
    assert not backend.model.seen


@pytest.mark.parametrize("z", [torch.zeros(1, 768), torch.zeros(1, 768, 4, 4),
                               torch.full((1, *LATENT_SHAPE), float("inf"))])
def test_reject_invalid_decode_inputs(backend, z):
    with pytest.raises(ValueError):
        backend.generate_from_embeds(z)


@pytest.mark.parametrize("shape,value", [
    ((1, 256, 768), 1.), ((1, *LATENT_SHAPE), float("nan")), ((1, *LATENT_SHAPE), 0.),
])
def test_reject_invalid_encoded_targets(backend, monkeypatch, shape, value):
    monkeypatch.setattr(backend.model, "encode", lambda x: SimpleNamespace(latent=torch.full(shape, value)))
    with pytest.raises(ValueError):
        backend.extract_rae_latent(Image.new("RGB", (31, 12)))


@pytest.mark.parametrize("shape,value", [((1, 3, 16, 16), 0.), ((1, 3, 256, 256), float("inf"))])
def test_reject_decoder_output_before_clamp(backend, monkeypatch, shape, value):
    monkeypatch.setattr(backend.model, "decode", lambda z: SimpleNamespace(sample=torch.full(shape, value)))
    with pytest.raises(ValueError, match="decode.sample"):
        backend.generate_from_embeds(torch.zeros(1, *LATENT_SHAPE))


def test_decode_with_gradients_and_range(backend):
    z = torch.ones(2, *LATENT_SHAPE)
    z[0] = -1
    z[1] = 0.5
    z.requires_grad_()
    pixels = backend.decode_differentiable(z)
    assert pixels.min().item() == 0 and pixels.max().item() == 0.5
    pixels.sum().backward()
    assert z.grad[1].abs().sum() > 0 and backend.model.scale.grad is None
    images = backend.generate_from_embeds(z)
    assert images[0].getpixel((0, 0)) == (0, 0, 0) and images[1].getpixel((0, 0)) == (128, 128, 128)


def test_inventory_refuses_implicit_skips(tmp_path):
    with pytest.raises(ValueError, match="No images"):
        stimulus_paths(tmp_path)
    image = tmp_path / "a.JPG"
    Image.new("RGB", (20, 15)).save(image)
    assert stimulus_paths(tmp_path) == [image]
    img, digest = read_stimulus(image)
    assert img.size == (20, 15) and digest == hashlib.sha256(image.read_bytes()).hexdigest()
    extra = tmp_path / "b.txt"
    extra.touch()
    with pytest.raises(ValueError, match="b.txt"):
        stimulus_paths(tmp_path)
    extra.unlink()
    (tmp_path / "a.PNG").touch()
    with pytest.raises(ValueError, match="Duplicate"):
        stimulus_paths(tmp_path)
    with pytest.raises(ValueError, match="a.PNG"):
        read_stimulus(tmp_path / "a.PNG")


def script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bank_to_smoke_roundtrip_and_failed_rebuild(tmp_path, backend, monkeypatch):
    root = tmp_path / "images"
    root.mkdir()
    a = root / "a.JPG"
    b = root / "b.png"
    Image.new("RGB", (20, 17), "orange").save(a)
    Image.new("L", (13, 19), 90).save(b)
    out = tmp_path / "bank.pt"
    build = script("build_rae_latent_bank")
    smoke = script("smoke_rae_backend")
    monkeypatch.setattr(build, "RaeDecoderBackend", lambda **kw: backend)
    monkeypatch.setattr(smoke, "RaeDecoderBackend", lambda **kw: backend)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(build.importlib.metadata, "version", lambda name: "test")

    class InputBatch(dict):
        def to(self, device):
            return self

    class Processor:
        def __call__(self, images, return_tensors):
            return InputBatch(n=len(images))

        def to_json_string(self):
            return "{}"

    class Dino(torch.nn.Module):
        def forward(self, n):
            return SimpleNamespace(last_hidden_state=torch.ones(n, 2, 768))

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoImageProcessor=SimpleNamespace(from_pretrained=lambda *a, **k: Processor()),
        AutoModel=SimpleNamespace(from_pretrained=lambda *a, **k: Dino())))
    build_args = ["build", "--image-dir", str(root), "--output", str(out)]
    monkeypatch.setattr(sys, "argv", build_args)
    build.main()
    bank = torch.load(out, weights_only=True)
    assert bank["revision"] == MODEL_REVISION and bank["provenance"]["native_transform"] == NATIVE_TRANSFORM
    assert bank["image_id_to_rae_tokens"]["a"].dtype == torch.float16
    assert set(bank["image_id_to_dino_cls"]) == {"a", "b"}
    run = tmp_path / "oracle"
    monkeypatch.setattr(sys, "argv", ["smoke", "--image-dir", str(root), "--bank", str(out), "--output-dir", str(run)])
    smoke.main()
    assert (run / "oracle_grid.png").is_file() and (run / "smoke_metrics.json").is_file()
    Image.new("RGB", (20, 17), "green").save(a)
    with pytest.raises(ValueError, match="digest mismatch"):
        smoke.main()
    before = out.read_bytes()
    b.write_bytes(b"invalid")
    monkeypatch.setattr(sys, "argv", build_args)
    with pytest.raises(ValueError, match="b.png"):
        build.main()
    assert out.read_bytes() == before
