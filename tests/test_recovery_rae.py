from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from mindseye.generation.recovery_rae import RecoveryRAE

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_rae_stage3c import cache_part


class Fixture(torch.nn.Module):
    def __init__(self, c):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.tensor(0.1), requires_grad=False)
        self.c = c

    def encode(self, x):
        z = torch.nn.functional.adaptive_avg_pool2d(x[:, :1], 16) + self.bias
        return SimpleNamespace(latent=z.expand(-1, self.c, -1, -1))

    def decode(self, z):
        return SimpleNamespace(sample=torch.nn.functional.interpolate(z[:, :3], size=(256, 256)))


@pytest.mark.parametrize("size,c", [("base", 768), ("large", 1024)])
def test_native_geometry_and_grad(size, c):
    backend = RecoveryRAE(size, device="cpu")
    backend.model = Fixture(c)
    images = [Image.new("RGB", (37, 24), color) for color in ("black", "red")]
    images.insert(1, Image.new("RGB", (13, 19), "gray"))
    out = backend.extract_rae_latent(images)
    assert out["tokens"].shape == (3, c, 16, 16)
    torch.testing.assert_close(out["global"], out["tokens"].mean((-1, -2)))
    np.testing.assert_array_less(0, np.diff(out["global"][:, 0].numpy()))
    z = out["tokens"].clone().requires_grad_()
    backend.decode_differentiable(z).sum().backward()
    assert z.grad.abs().sum() > 0 and backend.model.bias.grad is None
    with pytest.raises(ValueError, match="decode latent"):
        backend.decode_raw(z[:, :-1])


def test_shard_restart_verifies_source_and_payload(tmp_path, monkeypatch):
    backend = RecoveryRAE("large", device="cpu")
    backend.model = Fixture(1024)
    pairs = [(Image.new("RGB", (24, 24)), "a" * 64)]
    p = tmp_path / "part-000000.safetensors"
    proof = cache_part(backend, pairs, ["one"], p, 1, "same")
    monkeypatch.setattr(backend, "extract_rae_latent", lambda _: pytest.fail("unnecessary re-encode"))
    assert cache_part(backend, pairs, ["one"], p, 1, "same") == proof
    with pytest.raises(ValueError, match="incompatible"):
        cache_part(backend, [(pairs[0][0], "b"*64)], ["one"], p, 1, "same")
    with p.open("r+b") as f:
        f.seek(-1, 2)
        f.write(b"\xff")
    with pytest.raises(ValueError, match="checksum"):
        cache_part(backend, pairs, ["one"], p, 1, "same")
