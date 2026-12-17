"""Comprehensive Stage 6.8 automated tests covering all 20 required contracts."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file as save_safetensors_pt

import run_stage6_5_capacity_and_scaleup as s65
import run_stage6_8_reconstruction_recovery as s68
from mindseye.models.reconstruction_first import (
    PCABasisReconstructionReadout,
    component_amplitude_loss,
    decompose,
    multiscale_rgb_l1_loss,
    normalize_global_only_delta,
    normalize_native_delta,
    normalize_spatial_only_delta,
)
from mindseye.stage6_2_rae import (
    BoundNativeRAETargetBank,
    DiskBoundUBMTokenStore,
    DiskStreamingSubjectEEGStore,
    SubjectAffineTokenNorm,
    assert_all_frozen,
    build_compatible_pca_basis,
    build_multisubject_round_robin_batches,
    compute_decoded_diversity_and_channel_stats,
    derange_by_image_id,
    evaluate_full_gallery_latent_streamed,
    fit_streaming_ridge_pca_probe,
    load_subject_affine_checkpoint,
    measure_stage6_8_gradient_balance,
    model_state_dict_sha256,
    read_cgroup_memory_status,
    save_subject_affine_checkpoint,
    single_step_latent_and_decoder_update,
    stage6_8_stimulus_selection_score,
)


class _TinyFrozenDecoder(nn.Module):
    """Differentiable frozen stand-in for RecoveryRAE mapping [B, C, 4, 4] -> [B, 3, 256, 256]."""

    def __init__(self, in_ch: int = 16) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_ch, 3, kernel_size=1)
        self.requires_grad_(False).eval()

    def decode_raw(self, z: torch.Tensor) -> torch.Tensor:
        low = self.proj(z.float())
        return torch.nn.functional.interpolate(low, size=(256, 256), mode="bilinear", align_corners=False)


def _make_tiny_pca_readout(*, out_dim: int = 16, k: int = 8, grid: int = 4, d_model: int = 16, dropout: float = 0.0, noise: float = 0.0) -> PCABasisReconstructionReadout:
    torch.manual_seed(123)
    m = PCABasisReconstructionReadout(
        pca_basis_dim=k,
        n_channels=4,
        n_times=1,
        in_dim=12,
        out_dim=out_dim,
        grid_size=grid,
        d_model=d_model,
        n_heads=4,
        n_layers=1,
        dropout=dropout,
        input_noise_std=noise,
    )
    q_full, _ = torch.linalg.qr(torch.randn(out_dim, out_dim))
    m.out_proj.set_basis(q_full[:, :k])
    m.set_reference_rms(0.5, 0.4)
    return m


# 1. Stage 6.7 checkpoint migration (v1 gamma/beta -> v2 delta_gamma/beta_params)
def test_stage6_7_affine_v1_checkpoint_migration_equivalence(tmp_path: Path) -> None:
    subjects = ["sub-01", "sub-02", "sub-03"]
    old_g = torch.tensor([[[0.88] * 12], [[0.85] * 12], [[0.91] * 12]], dtype=torch.float32)
    old_b = torch.randn(3, 1, 12, dtype=torch.float32) * 0.03
    v1_path = tmp_path / "legacy_v1_affine.safetensors"
    save_safetensors_pt(
        {"gamma": old_g, "beta": old_b},
        str(v1_path),
        metadata={"model": "SubjectAffineTokenNorm", "subject_names": json.dumps(subjects), "emb_dim": "12"},
    )
    migrated, meta = load_subject_affine_checkpoint(v1_path)
    assert meta["migrated_from_v1"] == "true"
    assert torch.allclose(migrated.gamma_tensor(), old_g, atol=1e-6)
    assert torch.allclose(migrated.beta_tensor(), old_b, atol=1e-6)
    x = torch.randn(4, 5, 1, 12)
    for si in range(3):
        expected = x * old_g[si].view(1, 1, 1, 12) + old_b[si].view(1, 1, 1, 12)
        actual = migrated(x, si)
        assert torch.allclose(actual, expected, atol=1e-6)

    # Round-trip v2 save & reload
    v2_path = tmp_path / "v2_affine.safetensors"
    save_subject_affine_checkpoint(v2_path, migrated)
    reloaded, meta2 = load_subject_affine_checkpoint(v2_path)
    assert meta2["migrated_from_v1"] == "false"
    assert torch.allclose(reloaded.gamma_tensor(), old_g, atol=1e-6)


# 2, 3, 4. PCA-512 compatible basis orthogonality, frozen buffer, expansion equivalence, & extra grad propagation
def test_compatible_pca_basis_expansion_and_extra_gradient_propagation() -> None:
    torch.manual_seed(7)
    ro = _make_tiny_pca_readout(out_dim=24, k=8, grid=4, d_model=16)
    q0 = ro.out_proj.pca_basis.detach().clone()
    y_train = torch.randn(32, 24, 4, 4)
    y_mean = y_train.mean(dim=0, keepdim=True)
    fit = build_compatible_pca_basis(y_train, y_mean, q0, target_dim=16, batch_size=8)
    q16 = fit["basis"]
    assert q16.shape == (24, 16)
    assert fit["prefix_max_abs_diff"] == 0.0
    assert fit["max_gram_err"] < 1e-4
    assert torch.equal(q16[:, :8], q0)
    assert fit["total_variance_ratio"] > fit["base_variance_ratio"]

    x = torch.randn(3, 4, 1, 12)
    ro.eval()
    with torch.no_grad():
        d_before = ro.predict_delta(x)
        z_before = ro.normalize_delta(d_before, scale=0.75)

    ro.expand_pca_basis(q16)
    assert ro.pca_basis_dim == 16
    assert ro.out_proj.pca_basis.requires_grad is False
    assert "out_proj.pca_basis" not in dict(ro.named_parameters())

    with torch.no_grad():
        d_after = ro.predict_delta(x)
        z_after = ro.normalize_delta(d_after, scale=0.75)
    assert torch.allclose(d_before, d_after, atol=1e-6)
    assert torch.allclose(z_before, z_after, atol=1e-6)

    # Extra coefficient weights [8:16] must receive nonzero finite gradients!
    ro.train()
    ro.zero_grad(set_to_none=True)
    target = torch.randn_like(d_after)
    loss = (ro.predict_delta(x) - target).square().mean()
    loss.backward()
    g_extra = ro.out_proj.coeff_proj.weight.grad[8:]
    assert g_extra is not None and torch.isfinite(g_extra).all()
    assert float(g_extra.norm().item()) > 0.0


# 5, 6, 7. Subject-affine identity init, zero updates to inactive subjects, correct identity regularization
def test_subject_affine_identity_inactive_isolation_and_regularization() -> None:
    aff = SubjectAffineTokenNorm(["sub-01", "sub-02", "sub-03"], emb_dim=12)
    assert torch.equal(aff.gamma_tensor(), torch.ones(3, 1, 12))
    assert torch.equal(aff.beta_tensor(), torch.zeros(3, 1, 12))
    x = torch.randn(4, 4, 1, 12)
    assert torch.equal(aff(x, 0), x)
    assert torch.equal(aff(x, None, unseen_policy="identity"), x)

    # Set non-identity on all subjects to verify AdamW (wd=0) + zero_grad(set_to_none=True) NEVER touches inactive subjects
    aff.set_subject_affine(0, gamma=0.85, beta=0.05)
    aff.set_subject_affine(1, gamma=0.90, beta=-0.04)
    aff.set_subject_affine(2, gamma=0.95, beta=0.02)
    s1_g_before = aff.delta_gamma[1].detach().clone()
    s1_b_before = aff.beta_params[1].detach().clone()
    s2_g_before = aff.delta_gamma[2].detach().clone()
    s2_b_before = aff.beta_params[2].detach().clone()

    opt = torch.optim.AdamW(aff.parameters(), lr=1e-2, weight_decay=0.0)
    # Step ONLY on subject 0 with pure identity regularization -> gamma[0] must move TOWARD 1.0 (UP from 0.85)!
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        loss_reg = aff.identity_regularization_loss(0)
        loss_reg.backward()
        assert aff.delta_gamma[1].grad is None and aff.beta_params[1].grad is None
        assert aff.delta_gamma[2].grad is None and aff.beta_params[2].grad is None
        opt.step()

    assert float(aff.gamma_for(0).mean().item()) > 0.85, "Identity reg must pull gamma toward 1.0, not 0.0!"
    assert float(aff.beta_for(0).abs().mean().item()) < 0.05
    assert torch.equal(aff.delta_gamma[1].detach(), s1_g_before)
    assert torch.equal(aff.beta_params[1].detach(), s1_b_before)
    assert torch.equal(aff.delta_gamma[2].detach(), s2_g_before)
    assert torch.equal(aff.beta_params[2].detach(), s2_b_before)

    # Leave-one-out population mean excludes specified subject
    gm, bm = aff.population_mean_gamma_beta(exclude_subject_idx=0)
    assert torch.allclose(gm, torch.full((1, 12), 0.925), atol=1e-6)
    assert torch.allclose(bm, torch.full((1, 12), -0.01), atol=1e-6)


# 8, 9, 10, 11. Single step per logical batch, microbatch grad equivalence, decoder->readout grad, frozen RAE invariant
def test_single_step_microbatch_equivalence_decoder_grad_and_frozen_rae() -> None:
    torch.manual_seed(42)
    ro_a = _make_tiny_pca_readout(out_dim=16, k=8, grid=4, d_model=16, dropout=0.0, noise=0.0)
    ro_b = _make_tiny_pca_readout(out_dim=16, k=8, grid=4, d_model=16, dropout=0.0, noise=0.0)
    ro_b.load_state_dict(ro_a.state_dict())

    aff_a = SubjectAffineTokenNorm(["sub-01", "sub-02"], emb_dim=12)
    aff_b = SubjectAffineTokenNorm(["sub-01", "sub-02"], emb_dim=12)
    aff_b.load_state_dict(aff_a.state_dict())

    rae = _TinyFrozenDecoder(in_ch=16)
    assert_all_frozen(rae, "tiny_rae")
    rae_sha_before = model_state_dict_sha256(rae)

    tokens = torch.randn(8, 4, 1, 12)
    target_y = torch.randn(8, 16, 4, 4)
    target_rgb = torch.rand(8, 3, 256, 256)

    opt_a, params_a = s68._build_stage6_8_optimizer(readout=ro_a, subject_affine=aff_a, readout_lr=1e-3, affine_lr=1e-3, weight_decay=0.05)
    opt_b, params_b = s68._build_stage6_8_optimizer(readout=ro_b, subject_affine=aff_b, readout_lr=1e-3, affine_lr=1e-3, weight_decay=0.05)

    # Verify optimizer.step() is called EXACTLY ONCE per logical batch
    step_calls = {"n": 0}
    orig_step = opt_a.step
    def _counting_step(*args, **kwargs):
        step_calls["n"] += 1
        return orig_step(*args, **kwargs)
    opt_a.step = _counting_step  # type: ignore[method-assign]

    # Run microbatch=2 vs full-batch=8 with stochastic layers disabled -> identical updates!
    m_mb2 = single_step_latent_and_decoder_update(
        subject_affine=aff_a, readout=ro_a, frozen_rae=rae, optimizer=opt_a, scheduler=None,
        trainable_params=params_a, tokens=tokens, active_subject_idx=0, target_native=target_y,
        target_rgb=target_rgb, decoder_microbatch=2, amp_weight=0.05, grad_clip=100.0,
    )
    m_full = single_step_latent_and_decoder_update(
        subject_affine=aff_b, readout=ro_b, frozen_rae=rae, optimizer=opt_b, scheduler=None,
        trainable_params=params_b, tokens=tokens, active_subject_idx=0, target_native=target_y,
        target_rgb=target_rgb, decoder_microbatch=8, amp_weight=0.05, grad_clip=100.0,
    )
    assert step_calls["n"] == 1
    assert abs(m_mb2["loss_rgb"] - m_full["loss_rgb"]) < 1e-5
    assert abs(m_mb2["pre_clip_grad_norm"] - m_full["pre_clip_grad_norm"]) < 1e-4
    for (na, pa), (_, pb) in zip(ro_a.named_parameters(), ro_b.named_parameters()):
        assert torch.allclose(pa.detach(), pb.detach(), atol=1e-5), f"Mismatch in {na}"
    # Inactive subject 1 untouched
    assert torch.equal(aff_a.delta_gamma[1].detach(), torch.zeros(1, 12))
    # Frozen RAE bit-identical
    assert model_state_dict_sha256(rae) == rae_sha_before

    # Gradient balance diagnostic verifies decoder-to-readout & affine gradient flow without altering optimizer state
    gd = measure_stage6_8_gradient_balance(
        subject_affine=aff_a, readout=ro_a, frozen_rae=rae, tokens=tokens,
        active_subject_idx=0, target_native=target_y, target_rgb=target_rgb, decoder_microbatch=2,
    )
    assert gd["norms_by_loss_and_module"]["rgb_reconstruction"]["coeff_proj"] > 0.0
    assert gd["norms_by_loss_and_module"]["rgb_reconstruction"]["subject_affine"] > 0.0


# 12. Bound token cache identity, alignment, and tamper/binding mismatch rejection
def test_disk_bound_ubm_token_store_roundtrip_and_integrity(tmp_path: Path) -> None:
    st_path = tmp_path / "sub-01.safetensors"
    eeg = torch.randn(6, 4, 10)
    pos = torch.randn(4, 3)
    save_safetensors_pt({"train_x": eeg, "channel_positions_mni_m": pos}, str(st_path))
    eeg_store = DiskStreamingSubjectEEGStore({"sub-01": st_path})

    class _DummyUBM(nn.Module):
        def forward_tokens(self, x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
            # Deterministic [B, 4, 768]
            return x.mean(dim=-1, keepdim=True).expand(-1, -1, 768)

    cache_dir = tmp_path / "tok_cache"
    binding = {"ubm": "abc", "lora": "def", "subject": "sub-01"}
    meta = DiskBoundUBMTokenStore.build_for_subject(
        cache_dir=cache_dir, subject="sub-01", ubm_model=_DummyUBM(), eeg_store=eeg_store,
        pos_cpu=pos, split_specs={"train_fit": ("train_x", [0, 2, 4], ["img0", "img2", "img4"])},
        binding_payload=binding, n_channels=4, n_times=1, token_order="channel_then_time", batch_size=2, device="cpu",
    )
    store = DiskBoundUBMTokenStore(cache_dir, ["sub-01"], expected_binding_digest=meta["binding_digest"])
    assert store.image_ids("sub-01", "train_fit") == ["img0", "img2", "img4"]
    batch = store.gather_batch("sub-01", "train_fit", [0, 2], device="cpu", dtype=torch.float32)
    assert batch.shape == (2, 4, 1, 768)
    expected_row0 = eeg[0].mean(dim=-1).view(4, 1, 1).expand(4, 1, 768)
    assert torch.allclose(batch[0], expected_row0, atol=2e-3)

    # Binding mismatch must fail explicitly
    with pytest.raises(ValueError, match="binding mismatch"):
        DiskBoundUBMTokenStore(cache_dir, ["sub-01"], expected_binding_digest="wrong_digest")


# 13. Streaming ridge probe strictly uses provided training batches
def test_streaming_ridge_pca_probe_exact_solution() -> None:
    torch.manual_seed(9)
    h_all = torch.randn(40, 8)
    true_w = torch.randn(5, 8)
    true_b = torch.randn(5)
    y_all = h_all @ true_w.T + true_b
    out = fit_streaming_ridge_pca_probe(
        [(h_all[:20], y_all[:20]), (h_all[20:], y_all[20:])],
        feature_dim=8, target_dim=5, lambdas=(1e-6, 1e2),
    )
    assert out["n_rows"] == 40
    w_hat, b_hat = out["solutions"][1e-6]
    assert torch.allclose(w_hat, true_w, atol=1e-3)
    assert torch.allclose(b_hat, true_b, atol=1e-3)


# 14 & 15. Hybrid oracle decomposition & absence of ground-truth args in predict_delta
def test_hybrid_decomposition_spatial_only_and_clean_inference_signature() -> None:
    import inspect
    sig = inspect.signature(PCABasisReconstructionReadout.predict_delta)
    assert list(sig.parameters.keys()) == ["self", "tokens"]

    delta = torch.randn(4, 16, 4, 4)
    y_mean = torch.randn(1, 16, 4, 4)
    g, s = decompose(delta)
    assert torch.allclose(g + s, delta, atol=1e-6)
    assert float(s.mean(dim=(-2, -1)).abs().max().item()) < 1e-6

    z_sp = normalize_spatial_only_delta(delta, y_mean, ref_s=0.5, scale=0.75)
    g_sp, _ = decompose(z_sp - y_mean)
    assert float(g_sp.abs().max().item()) < 1e-6
    z_gl = normalize_global_only_delta(delta, y_mean, ref_g=0.5, scale=0.75)
    _, s_gl = decompose(z_gl - y_mean)
    assert float(s_gl.abs().max().item()) < 1e-6


# 16 & 17. Deterministic sampling, zero duplicate IDs, negative-control alignment & stimulus selection score
def test_deterministic_sampling_and_stimulus_selection_score() -> None:
    subj_map = {
        "sub-01": {f"img_{i:02d}": [i * 2, i * 2 + 1] for i in range(10)},
        "sub-02": {f"img_{i:02d}": [i] for i in range(10)},
    }
    b1 = build_multisubject_round_robin_batches(["sub-01", "sub-02"], subj_map, epoch=1, batch_size=4, base_seed=33)
    b2 = build_multisubject_round_robin_batches(["sub-01", "sub-02"], subj_map, epoch=1, batch_size=4, base_seed=33)
    assert b1 == b2
    for _, _, ids in b1:
        assert len(ids) >= 2 and len(set(ids)) == len(ids)

    img_ids = [f"img_{i:03d}" for i in range(32)]
    perm = derange_by_image_id(img_ids, seed=1234)
    assert all(img_ids[i] != img_ids[perm[i]] for i in range(len(img_ids)))

    torch.manual_seed(5)
    target_rgb = torch.rand(32, 3, 16, 16)
    mean_rgb = target_rgb.mean(dim=0, keepdim=True)
    target_feats = np.random.default_rng(5).standard_normal((32, 16))
    # Matched prediction gets high positive stimulus_score; shuffled gets ~0
    sc_match = stage6_8_stimulus_selection_score(
        pred_rgb=target_rgb, target_rgb=target_rgb, train_mean_rgb=mean_rgb,
        pred_conv_feats=target_feats, target_conv_feats=target_feats, image_ids=img_ids, n_derangements=5,
    )
    assert sc_match["matched_convnext_2way"] > 0.99
    assert sc_match["stimulus_score"] > 1.2

    sc_shuf = stage6_8_stimulus_selection_score(
        pred_rgb=target_rgb[perm], target_rgb=target_rgb, train_mean_rgb=mean_rgb,
        pred_conv_feats=target_feats[perm], target_conv_feats=target_feats, image_ids=img_ids, n_derangements=5,
    )
    assert abs(sc_shuf["stimulus_score"]) < 0.25


# 18. Evaluation-only mode refuses accidental training if checkpoints are missing
def test_eval_only_refuses_missing_checkpoint(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="refused to train"):
        s68.main(["--eval-saved", "--output-dir", str(tmp_path / "empty_s68")])


# 19. Streamed full-gallery latent evaluation matches original s65 evaluation to < 1e-5!
def test_streamed_full_gallery_latent_matches_s65_exactly() -> None:
    torch.manual_seed(19)
    ro = _make_tiny_pca_readout(out_dim=16, k=8, grid=16, d_model=16)
    u_ids = [f"im_{i:02d}" for i in range(12)]
    targets = torch.randn(12, 16, 16, 16, dtype=torch.float16)
    y_bank = BoundNativeRAETargetBank(
        image_ids=u_ids,
        grids=targets,
        source_hashes={i: f"sha_{i}" for i in u_ids},
        model_id="test_rae",
        revision="rev0",
        weights_sha256="wsha",
        native_transform="native",
        manifest_sha256="msha",
    )

    # 2 trials per unique image (24 trials total)
    trial_ids = u_ids + u_ids
    x_tok = torch.randn(24, 4, 1, 12)

    for avg_flag in (False, True):
        key = "averaged" if avg_flag else "first_trial"
        ref = s65._evaluate_full_gallery_latent_with_spatial_rank(
            regime_name="ref", model=ro, x_tokens=x_tok, trial_image_ids=trial_ids,
            y_bank=y_bank, average_by_image=avg_flag, apply_normalization=True,
            norm_scale=0.75, batch_size=8, device=torch.device("cpu"),
        )[key]
        streamed = evaluate_full_gallery_latent_streamed(
            regime_name="streamed", model=ro, x_tokens=x_tok, trial_image_ids=trial_ids,
            y_bank=y_bank, average_by_image=avg_flag, apply_normalization=True,
            norm_scale=0.75, batch_size=8, device=torch.device("cpu"),
        )[key]
        for mk in (
            "global_centered_cos", "residual_patch_cos", "residual_patch_cos_4x4",
            "residual_localization_2way", "global_effective_rank",
            "spatial_effective_rank_4x4", "spatial_effective_rank_16x16_sample",
        ):
            assert abs(streamed[mk] - ref[mk]) < 1e-4, f"Mismatch on {mk} (avg={avg_flag}): {streamed[mk]} vs {ref[mk]}"
        for rk in ("top1", "top5", "top10", "mrr", "median_rank", "pairwise_2way"):
            assert abs(streamed["exact_image_retrieval"][rk] - ref["exact_image_retrieval"][rk]) < 1e-5
        assert "mean_rank" in streamed["exact_image_retrieval"]


# 20. Cgroup memory reader, diversity stats, amplitude loss, and official test exclusion
def test_cgroup_memory_reader_diversity_stats_and_amplitude_loss(tmp_path: Path) -> None:
    mem = read_cgroup_memory_status()
    assert "process_rss_gib" in mem and mem["process_rss_gib"] is not None and mem["process_rss_gib"] > 0.0

    rgb = torch.rand(10, 3, 32, 32)
    div = compute_decoded_diversity_and_channel_stats(rgb)
    assert div["n_images"] == 10
    assert len(div["channel_mean_avg"]) == 3 and len(div["channel_var_avg"]) == 3
    assert div["inter_image_pixel_std"] > 0.0 and div["mean_pairwise_rms_diff"] > 0.0

    # Constant images have zero diversity
    const_rgb = torch.full((6, 3, 16, 16), 0.5)
    div_c = compute_decoded_diversity_and_channel_stats(const_rgb)
    assert div_c["inter_image_pixel_std"] == 0.0 and div_c["mean_pairwise_rms_diff"] == 0.0

    a = torch.randn(4, 16, 4, 4)
    assert float(component_amplitude_loss(a, a).item()) == pytest.approx(0.0, abs=1e-6)
    assert float(component_amplitude_loss(a, a * 3.0).item()) > 0.1

    # Official test exclusion & sub-10 zero-shot isolation
    assert s68.TRANSFER_SUBJECTS_DEFAULT == ("sub-10",)
    assert "sub-10" not in s68.TRAIN_SUBJECTS_DEFAULT
    assert len(s68.TRAIN_SUBJECTS_DEFAULT) == 9
    from mindseye.datasets.recordings import Presentation, RecordingManifest
    from mindseye.stage6_2_rae import verify_official_test_exclusion

    mpath = tmp_path / "manifest.jsonl"
    RecordingManifest(
        trials=(
            Presentation(
                dataset="things-eeg2", subject_id="sub-01", session_id="ses-01", run_id="run-01",
                sequence_id="seq-01", recording_path="/tmp/f.fif", sfreq=200.0,
                channels=("O1", "O2"), positions_m=((-0.02, -0.09, 0.01), (0.02, -0.09, 0.01)),
                position_frame="CapTrak", n_samples=1000, onset_sample=100, duration_s=0.1,
                image_id="stim-train00001", image_path="/tmp/a.jpg", repetition_id="rep-01",
                official_split="train", split="train", provenance={"source": "unit_test"},
            ),
        )
    ).write(mpath)
    res = verify_official_test_exclusion(
        manifest_path=mpath, dev_image_ids=["stim-train00001"], require_bep044_stimuli_table=False
    )
    assert res["official_test_id_overlap_count"] == 0 and res["official_test_untouched"] is True
    with pytest.raises(RuntimeError):
        verify_official_test_exclusion(
            manifest_path=mpath, dev_image_ids=["stim-test001"], require_bep044_stimuli_table=False
        )

    # _save_stage6_8_checkpoint + load_pca_readout_checkpoint round-trip (including expanded PCA basis)
    from mindseye.stage6_2_rae import load_pca_readout_checkpoint, sample_train_matched_random_tokens

    ro_ck = _make_tiny_pca_readout(out_dim=16, k=8, grid=4, d_model=16)
    aff_ck = SubjectAffineTokenNorm(["sub-01", "sub-02"], emb_dim=12)
    mkw = dict(n_channels=4, n_times=1, in_dim=12, out_dim=16, grid_size=4, d_model=16, n_heads=4, n_layers=1, dropout=0.0, input_noise_std=0.0)
    ck_dir = tmp_path / "ckpt_rt"
    rec = s68._save_stage6_8_checkpoint(
        ckpt_dir=ck_dir, readout=ro_ck, subject_affine=aff_ck, model_kwargs=mkw, metadata={"epoch": 0}
    )
    assert rec["pca_basis_dim"] == 8
    ro_reloaded, _ = load_pca_readout_checkpoint(ck_dir / "readout.safetensors", device="cpu")
    assert ro_reloaded.pca_basis_dim == 8
    rtok, _ = sample_train_matched_random_tokens(torch.randn(10, 4, 1, 12), target_n=5, seed=7)
    assert rtok.shape == (5, 4, 1, 12)

    # _build_macro_summary_6_8 2D stimulus-clustered paired bootstrap smoke test
    def _fake_lat():
        return {
            "global_centered_cos": 0.1, "residual_patch_cos": 0.05, "residual_patch_cos_4x4": 0.06,
            "residual_localization_2way": 0.55, "global_effective_rank": 10.0, "global_participation_ratio": 8.0,
            "spatial_effective_rank_4x4": 12.0, "spatial_participation_ratio_4x4": 9.0,
            "spatial_effective_rank_16x16_sample": 15.0, "spatial_participation_ratio_16x16_sample": 11.0,
            "raw_global_rms": 0.4, "raw_spatial_rms": 0.3, "norm_global_rms": 0.5, "norm_spatial_rms": 0.4,
            "exact_image_retrieval": {
                "top1": 0.01, "top5": 0.04, "top10": 0.08, "mrr": 0.03,
                "median_rank": 500.0, "mean_rank": 700.0, "pairwise_2way": 0.72,
            },
        }
    vkeys = ("s67_selected", "s68_selected", "s68_shuffled", "s68_random", "s68_wrong_position", "s68_global_only", "s68_spatial_only")
    fake_rep = {
        s: {
            "verification_512": {
                rk: {"summary_512": {vk: {mk: 0.5 for mk in s68.CI_METRICS} for vk in vkeys}}
                for rk in ("first_trial", "averaged")
            },
            "full_gallery_latent": {
                mk: {
                    "val_holdout_rec_disjoint": {"first_trial": _fake_lat()},
                    "dev_eval_first_trial": {"first_trial": _fake_lat()},
                    "dev_eval_averaged": {"averaged": _fake_lat()},
                }
                for mk in ("s67_selected", "s68_selected")
            },
        }
        for s in ("sub-01", "sub-02")
    }
    rng_m = np.random.default_rng(11)
    fake_pm = {
        s: {
            rk: {vk: {mk: rng_m.normal(0.5, 0.1, size=16) for mk in s68.CI_METRICS} for vk in vkeys}
            for rk in ("first_trial", "averaged")
        }
        for s in ("sub-01", "sub-02")
    }
    fake_tm = {mk: rng_m.normal(0.4, 0.1, size=16) for mk in s68.CI_METRICS}
    macro_out = s68._build_macro_summary_6_8(
        subjects=("sub-01", "sub-02"), per_subject_reports=fake_rep,
        per_subject_per_img=fake_pm, train_mean_per_m=fake_tm,
    )
    assert "s68_minus_s67" in macro_out["regimes"]["averaged"]["stimulus_clustered_bootstrap_ci"]

    # Bias-free anti-degradation selection guard: shedding shuffled_res_r bias while improving
    # stimulus score and matched_c2w MUST be accepted; collapsing matched_c2w or res_r MUST be rejected.
    ok_ep, m_ok = s68._stage6_8_selection_is_best(
        ep_eval={
            "macro_stimulus_selection_score": 0.0668,
            "macro_first_trial_c2w": 0.5261,
            "macro_averaged_c2w": 0.5394,
            "macro_first_trial_res_r": 0.0730,
            "macro_averaged_res_r": 0.0887,
        },
        best_stim_score=0.0601,
        ep0_matched_c2w=0.5230,
    )
    assert ok_ep is True and m_ok is True

    bad_c2w, m_bad_c2w = s68._stage6_8_selection_is_best(
        ep_eval={
            "macro_stimulus_selection_score": 0.0700,
            "macro_first_trial_c2w": 0.5100,
            "macro_averaged_c2w": 0.5120,
            "macro_first_trial_res_r": 0.0800,
            "macro_averaged_res_r": 0.0900,
        },
        best_stim_score=0.0601,
        ep0_matched_c2w=0.5230,
    )
    assert bad_c2w is False and m_bad_c2w is False

    bad_rr, m_bad_rr = s68._stage6_8_selection_is_best(
        ep_eval={
            "macro_stimulus_selection_score": 0.0700,
            "macro_first_trial_c2w": 0.5300,
            "macro_averaged_c2w": 0.5400,
            "macro_first_trial_res_r": 0.0050,
            "macro_averaged_res_r": 0.0100,
        },
        best_stim_score=0.0601,
        ep0_matched_c2w=0.5230,
    )
    assert bad_rr is False and m_bad_rr is False
