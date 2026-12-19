"""CPU unit tests for Stage 7.2 dual-teacher CLIP ViT-H aux."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from mindseye.stage5_ubm import ClipLoss, TargetStandardScaler
from mindseye.stage6_1_dino import BoundFeatureBank
from mindseye.stage7_1_unified_base import UnifiedBaseDualHead, compute_shared_head_gradient_diagnostics
from mindseye.stage7_2_dual_teacher import (
    STAGE7_2_CLIP_DIM,
    audit_clip_bank_coverage,
    build_or_load_stage72_clip_bank,
    clip_vith_aux_loss,
    decide_clip_aux_adoption,
    load_atm_clip_index,
    stim_train_index,
)


def test_stim_train_index() -> None:
    assert stim_train_index("stim-train00001") == 0
    assert stim_train_index("stim-train16540") == 16539
    assert stim_train_index("stim-test00001") is None
    assert stim_train_index("other") is None


def test_clip_vith_head_shapes_768_to_1024() -> None:
    b, t, d = 4, 8, 768
    head = UnifiedBaseDualHead(
        emb_dim=d, out_dim=d, num_heads=8, enable_clip_vith_head=True, clip_vith_dim=STAGE7_2_CLIP_DIM
    )
    tokens = torch.randn(b, t, d)
    p_clip, p_reg, p_app, p_vith = head(tokens)
    assert p_clip.shape == (b, d)
    assert p_reg.shape == (b, d)
    assert p_app is None
    assert p_vith is not None and p_vith.shape == (b, STAGE7_2_CLIP_DIM)
    assert head.clip_vith_proj is not None
    assert head.clip_vith_proj.out_features == 1024


def test_clip_vith_aux_loss_finite() -> None:
    b = 8
    pred = torch.randn(b, 1024, requires_grad=True)
    target = torch.randn(b, 1024)
    loss_mod = ClipLoss(norm_kind="y", temperature=False, symmetric=False)
    loss, parts = clip_vith_aux_loss(pred, target, loss_mod, lambda_cosine=0.25)
    assert torch.isfinite(loss).item()
    assert "clip_vith_contrastive" in parts and "clip_vith_cosine" in parts
    loss.backward()
    assert pred.grad is not None


def test_bank_coverage_audit() -> None:
    required = ["stim-train00001", "stim-train00002", "stim-train99999"]
    avail = ["stim-train00001", "stim-train00002"]
    cov = audit_clip_bank_coverage(required, avail)
    assert cov["n_missing"] == 1
    assert cov["n_present"] == 2
    assert abs(cov["coverage_frac"] - (2 / 3)) < 1e-9


def test_build_clip_bank_from_fake_atm(tmp_path: Path) -> None:
    n = 16540
    feats = np.random.randn(n, 1024).astype(np.float32)
    atm = tmp_path / "atm-train.pt"
    torch.save({"img_features": torch.from_numpy(feats), "text_features": torch.randn(1654, 1024)}, atm)

    ids = ["stim-train00001", "stim-train00042", "stim-train16540"]
    bank = build_or_load_stage72_clip_bank(
        required_image_ids=ids,
        atm_train_pt=atm,
        cache_dir=tmp_path / "clip_bank",
    )
    assert bank.features.shape == (3, 1024)
    assert bank.image_ids == sorted(ids)
    # Digest reload
    again = build_or_load_stage72_clip_bank(
        required_image_ids=ids,
        atm_train_pt=atm,
        cache_dir=tmp_path / "clip_bank",
    )
    assert again.tensor_sha256 == bank.tensor_sha256
    np.testing.assert_allclose(bank.select_ordered(ids), again.select_ordered(ids))


def test_build_clip_bank_fills_gaps_via_encode(tmp_path: Path) -> None:
    n = 16540
    feats = np.random.randn(n, 1024).astype(np.float32)
    atm = tmp_path / "atm-train.pt"
    torch.save({"img_features": torch.from_numpy(feats), "text_features": torch.randn(1654, 1024)}, atm)

    # Non-ATM id forces gap fill
    gap_id = "stim-custom00001"
    ids = ["stim-train00001", gap_id]
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    from PIL import Image

    paths = {}
    for iid in ids:
        p = img_dir / f"{iid}.jpg"
        Image.new("RGB", (32, 32), color=(10, 20, 30)).save(p)
        paths[iid] = p

    def encode_fn(ims):
        return torch.randn(len(ims), 1024)

    bank = build_or_load_stage72_clip_bank(
        required_image_ids=ids,
        atm_train_pt=atm,
        cache_dir=tmp_path / "clip_bank_gap",
        image_paths=paths,
        encode_fn=encode_fn,
    )
    assert gap_id in bank.image_ids
    assert bank.features.shape == (2, 1024)


def test_mapper_still_fed_reg_only_contract() -> None:
    """Document/contract: Phase D consumes DINO reg predictions, not clip_vith."""
    head = UnifiedBaseDualHead(emb_dim=64, out_dim=64, num_heads=4, enable_clip_vith_head=True, clip_vith_dim=1024)
    tokens = torch.randn(3, 6, 64)
    p_clip, p_reg, _, p_vith = head(tokens)
    # Mapper input contract: reg branch only (same dim as L06 / DINO space).
    assert p_reg.shape[-1] == 64
    assert p_vith is not None and p_vith.shape[-1] == 1024
    assert p_clip.shape == p_reg.shape


def test_lora_train_mode_restore_pattern() -> None:
    """Mirrors train_stage eval→restore: backbone.train() after eval leaves trainable LoRA."""

    class FakeBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(4, 4)
            self.lora_A = nn.Parameter(torch.randn(4, 2))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lin(x)

    class FakeUBM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = FakeBackbone()

    ubm = FakeUBM()
    ubm.backbone.train()
    assert ubm.backbone.training
    ubm.backbone.eval()
    assert not ubm.backbone.training
    # restore as train_stage does after evaluate_dev_select
    ubm.backbone.train()
    assert ubm.backbone.training
    assert ubm.backbone.lora_A.requires_grad


def test_decide_clip_aux_adoption() -> None:
    ok = decide_clip_aux_adoption(
        lambda0_clip_pairwise=0.55,
        lambda_lock_clip_pairwise=0.60,
        lambda0_recon_convnext=0.58,
        lambda_lock_recon_convnext=0.575,  # -0.5 pt
    )
    assert ok["adopt_clip_aux"] is True
    drop = decide_clip_aux_adoption(
        lambda0_clip_pairwise=0.55,
        lambda_lock_clip_pairwise=0.62,
        lambda0_recon_convnext=0.58,
        lambda_lock_recon_convnext=0.56,  # -2 pt
    )
    assert drop["adopt_clip_aux"] is False


def test_grad_diag_includes_clip_vith() -> None:
    head = UnifiedBaseDualHead(emb_dim=32, out_dim=32, num_heads=4, enable_clip_vith_head=True, clip_vith_dim=16)
    tokens = torch.randn(4, 5, 32, requires_grad=True)
    p_clip, p_reg, _, p_vith = head(tokens)
    y = torch.randn(4, 32)
    y_c = torch.randn(4, 16)
    clip_loss = ClipLoss(norm_kind="y", temperature=False, symmetric=False)
    l_clip = clip_loss(p_clip, y)
    l_reg = ((p_reg - y) ** 2).mean()
    l_vith, _ = clip_vith_aux_loss(p_vith, y_c, clip_loss, lambda_cosine=0.25)
    diag = compute_shared_head_gradient_diagnostics(
        list(head.pool.parameters()),
        l_clip,
        l_reg,
        None,
        loss_clip_vith=l_vith,
        w_clip_vith=0.25,
    )
    assert "clip_vith_gradient_norm" in diag
    assert diag["clip_vith_gradient_norm"] >= 0.0
