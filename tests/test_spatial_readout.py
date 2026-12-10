import importlib.util
from pathlib import Path
import sys

import torch

from mindseye.models.spatial_readout import SpatialTokenReadout, spatial_latent_loss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("train_ubm_stage3_token_head", ROOT / "scripts/train_ubm_stage3_token_head.py")
cli3b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli3b)


def test_spatial_token_readout_shape_stats_and_deterministic_reload(tmp_path):
    torch.manual_seed(13)
    m = SpatialTokenReadout(
        n_channels=6, n_times=2, in_dim=32, out_dim=16, grid_size=4, d_model=32, n_heads=4, n_layers=2, dropout=0.1
    )
    x_tr = torch.randn(20, 6, 2, 32) * 3.0 + 1.5
    y_tr = torch.randn(20, 16, 4, 4) + 2.0
    m.set_train_stats(x_tr, y_tr)
    torch.testing.assert_close(m.y_mean, y_tr.mean(0, keepdim=True))
    assert not m.y_mean.requires_grad
    assert not m.x_mean.requires_grad

    m.eval()
    x_ev = torch.randn(4, 6, 2, 32)
    out1 = m(x_ev)
    assert out1.shape == (4, 16, 4, 4)
    assert torch.isfinite(out1).all()

    # Exact reload
    m2 = SpatialTokenReadout(
        n_channels=6, n_times=2, in_dim=32, out_dim=16, grid_size=4, d_model=32, n_heads=4, n_layers=2, dropout=0.1
    )
    m2.load_state_dict(m.state_dict(), strict=True)
    m2.eval()
    torch.testing.assert_close(m2(x_ev), out1)


def test_spatial_token_readout_learns_synthetic_spatial_mapping():
    torch.manual_seed(7)
    n_tr, n_va = 64, 16
    code_tr = torch.randn(n_tr, 8)
    code_va = torch.randn(n_va, 8)
    proj_x = torch.randn(8, 4 * 2 * 16)
    proj_y = torch.randn(8, 12 * 4 * 4)

    x_tr = (code_tr @ proj_x).reshape(n_tr, 4, 2, 16) + 0.1 * torch.randn(n_tr, 4, 2, 16)
    x_va = (code_va @ proj_x).reshape(n_va, 4, 2, 16) + 0.1 * torch.randn(n_va, 4, 2, 16)
    y_tr = (code_tr @ proj_y).reshape(n_tr, 12, 4, 4) + 2.0
    y_va = (code_va @ proj_y).reshape(n_va, 12, 4, 4) + 2.0

    m = SpatialTokenReadout(
        n_channels=4, n_times=2, in_dim=16, out_dim=12, grid_size=4, d_model=32, n_heads=4, n_layers=1, dropout=0.0, input_noise_std=0.0
    )
    m.set_train_stats(x_tr, y_tr)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-3)
    d_tr = y_tr - m.y_mean
    d_va = y_va - m.y_mean

    for _ in range(100):
        m.train()
        opt.zero_grad()
        loss, _ = spatial_latent_loss(m.predict_delta(x_tr), d_tr, w_mse=1.0, w_patch_cos=0.5, w_nce=0.25)
        loss.backward()
        opt.step()

    m.eval()
    with torch.inference_mode():
        dp_va = m.predict_delta(x_va)
        _, stats = spatial_latent_loss(dp_va, d_va)
    assert stats["patch_cos"] > 0.70
    assert stats["mse"] < float(d_va.pow(2).mean().item()) * 0.5
