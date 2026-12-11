import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image
import pytest
from safetensors.torch import save_file
import torch

from mindseye.generation.rae_backend import MODEL_ID, MODEL_REVISION, NATIVE_TRANSFORM
from mindseye.inference import retrieval as r, spatial as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compare_rae_stage3c as c3c
import score_stage3e_curves as s3e


class FixtureDecoder:
    def __init__(self, kind: str, device: str):
        assert device == "cpu"
        self.large = kind == "large"
        self.latent_shape = (5 if self.large else 3, 4, 4)
        self.model_id = "fixture/large" if self.large else MODEL_ID
        self.revision = "b" * 40 if self.large else MODEL_REVISION
        self.weights_sha256 = ("e" if self.large else "d") * 64

    def decode_raw(self, z: torch.Tensor) -> torch.Tensor:
        assert tuple(z.shape[1:]) == self.latent_shape
        return torch.nn.functional.interpolate(z[:, :3], size=(s3e.SIZE, s3e.SIZE), mode="bilinear", align_corners=False)


def test_channel_reordering_and_path_resolution(tmp_path):
    rng = np.random.default_rng(7)
    po19 = list(r.PARIETO_OCCIPITAL_19)
    n_per = 4
    base_data = rng.normal(size=(n_per, len(po19), 2, 6)).astype(np.float32)

    # Shard A (relative path): full montage with extra non-PO19 NaN channels and permuted PO19.
    perm_a = rng.permutation(len(po19)).tolist()
    ch_a = ["Fp1", "Fz", *[po19[i] for i in perm_a], "Cz"]
    arr_a = np.full((n_per, len(ch_a), 2, 6), np.nan, dtype=np.float32)
    for pos, orig in enumerate(perm_a):
        arr_a[:, pos + 2] = base_data[:, orig]
    sub_dir = tmp_path / "eeg"
    sub_dir.mkdir()
    path_a = sub_dir / "full62.safetensors"
    save_file(
        {"tokens": torch.from_numpy(arr_a)},
        path_a,
        metadata={"channels": json.dumps(ch_a), "sample_ids": json.dumps([f"a-{i}" for i in range(n_per)])},
    )

    # Shard B (absolute path): PO19-only in reversed native order under custom x_key.
    ch_b = list(reversed(po19))
    arr_b = base_data[:, ::-1].copy()
    path_b = tmp_path / "po19_rev.safetensors"
    save_file(
        {"po19_tokens": torch.from_numpy(arr_b)},
        path_b,
        metadata={"channels": json.dumps(ch_b), "sample_ids": json.dumps([f"b-{i}" for i in range(n_per)])},
    )

    rows = pd.DataFrame(
        [
            {"sample_id": f"a-{i}", "x_path_resolved": str(path_a.resolve()), "x_key": "tokens", "x_row": i}
            for i in range(n_per)
        ]
        + [
            {"sample_id": f"b-{i}", "x_path_resolved": str(path_b.resolve()), "x_key": "po19_tokens", "x_row": i}
            for i in range(n_per)
        ]
    )
    x, info = s3e._load_eeg_features(rows, row_chunk=2)
    expected = base_data.reshape(n_per, -1)
    np.testing.assert_allclose(x[:n_per], expected, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(x[n_per:], expected, atol=0.0, rtol=0.0)
    assert info[f"{path_a.resolve()}::tokens"]["source_channels"] == len(ch_a)
    assert info[f"{path_b.resolve()}::po19_tokens"]["reordered_to_po19"] is True

    # Missing PO19 channel fails fast.
    bad_path = tmp_path / "bad.safetensors"
    save_file(
        {"tokens": torch.zeros((2, 3, 2, 6))},
        bad_path,
        metadata={"channels": json.dumps(["Fp1", "Fz", "O1"])},
    )
    bad_rows = pd.DataFrame([{"sample_id": "x0", "x_path_resolved": str(bad_path), "x_key": "tokens", "x_row": 0}])
    with pytest.raises(ValueError, match="missing PO19 channels"):
        s3e._load_eeg_features(bad_rows)


def test_within_subject_run_shuffle_and_streamed_ridge_parity(tmp_path):
    rng = np.random.default_rng(11)
    # Both sub-01 and sub-02 have global_run_id 1 and 2 -> must shuffle within (subject, run).
    train_rows = []
    for sub in ("sub-01", "sub-02"):
        for run in (1, 2):
            for j in range(4):
                sid = f"{sub}-r{run}-{j}"
                train_rows.append(
                    {
                        "sample_id": sid,
                        "subject_id": sub,
                        "global_run_id": run,
                        "block_id": f"{sub}:r{run:02d}",
                        "image_id": f"im-{sid}",
                    }
                )
    train_df = pd.DataFrame(train_rows)
    n_tr, n_val, d = len(train_df), 6, 17
    x_tr = rng.normal(size=(n_tr, d)).astype(np.float32)
    x_tr[:, 3] = 2.5  # zero training variance column
    x_val = rng.normal(size=(n_val, d)).astype(np.float32)

    perm = s3e._within_block_derangement(train_df.image_id.to_numpy(), train_df.block_id.to_numpy(), 13)
    assert set(perm.tolist()) == set(range(n_tr))
    assert (train_df.block_id.to_numpy()[perm] == train_df.block_id.to_numpy()).all()
    assert (train_df.image_id.to_numpy()[perm] != train_df.image_id.to_numpy()).all()

    # Save target grids across two shards to exercise multi-file row+channel streaming.
    y_all = torch.from_numpy(rng.normal(size=(n_tr, 5, 3, 3)).astype(np.float32))
    p1, p2 = tmp_path / "y1.safetensors", tmp_path / "y2.safetensors"
    save_file({"grids": y_all[:9]}, p1)
    save_file({"grids": y_all[9:]}, p2)
    train_df["y_path_resolved"] = [str(p1)] * 9 + [str(p2)] * (n_tr - 9)
    train_df["y_row"] = list(range(9)) + list(range(n_tr - 9))

    cond = s3e.ConditionSpec(
        name="all",
        family="test",
        requested_n=n_tr,
        train_indices=np.arange(n_tr),
        train_counts_by_subject={"sub-01": 8, "sub-02": 8, "sub-03": 0},
        train_subjects=("sub-01", "sub-02"),
        unseen_eval_subjects=("sub-03",),
    )
    w_all, unchanged = s3e._condition_weights(x_tr, x_val, train_df, "cpu", 13)
    assert unchanged == 0.0
    means = s3e._compute_all_train_means(train_df, [cond], (5, 3, 3), row_chunk=3)
    torch.testing.assert_close(means["all"], y_all.mean(0), atol=1e-6, rtol=1e-6)

    streamed = s3e._predict_grids_streamed(
        train_df, cond, w_all, means["all"], "cpu", row_chunk=3, channels_per_chunk=2
    )
    ref_mu, ref_c3c = c3c._predict(y_all, w_all, "cpu", channels_per_chunk=2)
    torch.testing.assert_close(means["all"], ref_mu, atol=1e-6, rtol=1e-6)
    for mode in r.MODES:
        torch.testing.assert_close(streamed[mode], ref_c3c[mode], atol=1e-6, rtol=1e-5)

    # Also verify against stage-3 spatial.py reference for real, shuffled, and random.
    mean_x, std_x = x_tr.mean(0, dtype=np.float64), x_tr.std(0, dtype=np.float64)
    for mode in r.MODES:
        tx, vx, ty = x_tr, x_val, y_all
        if mode == "shuffled":
            ty = y_all[perm]
        elif mode == "random":
            tx = s3e._random_x(x_tr.shape, mean_x, std_x, 13, "train")
            vx = s3e._random_x(x_val.shape, mean_x, std_x, 13, "val")
        model = sp.fit_spatial_dual_ridge(tx, ty, alpha=s3e.ALPHA)
        ref = sp.predict_spatial_dual(model, vx, ty, gain=1.0)
        torch.testing.assert_close(streamed[mode] - means["all"], ref - model["train_mean"], atol=1e-6, rtol=5e-4)
    torch.testing.assert_close(streamed["train_mean"], means["all"].expand(n_val, -1, -1, -1))


def _make_synthetic_cohort(tmp_path: Path, kind: str = "base"):
    """Build a tiny 3-subject cohort with real recoverable signal, mixed path/x_key formats, and excluded rows."""
    rng = np.random.default_rng(29)
    be = FixtureDecoder(kind, "cpu")
    c_dim, h_dim, w_dim = be.latent_shape
    po19 = list(r.PARIETO_OCCIPITAL_19)

    img_dir = tmp_path / "images"
    img_dir.mkdir()
    data_dir = tmp_path / "cohort_data"
    (data_dir / "eeg").mkdir(parents=True)
    (data_dir / "grids").mkdir(parents=True)

    # Low-rank shared signal so real beats shuffled/random/train_mean across subjects.
    latent_dim = 4
    w_eeg = rng.normal(scale=1.5, size=(latent_dim, len(po19), 2, 4)).astype(np.float32)
    w_grid = rng.normal(scale=0.18, size=(latent_dim, c_dim, h_dim, w_dim)).astype(np.float32)

    rows = []
    img_shas = {}
    grid_records = []  # (image_id, tensor [C, H, W])
    sub_eeg_records = {s: [] for s in s3e.SUBJECTS}

    for sub in s3e.SUBJECTS:
        for run in range(1, 13):  # runs 1..8 train (3 trials/run = 24/sub), 9..12 val (5 trials/run = 20/sub)
            split = "train" if run <= 8 else "val"
            n_trials = 3 if split == "train" else 5
            for j in range(n_trials):
                sid = f"{sub}-r{run:02d}-t{j}"
                img_id = f"im-{sid}"
                z_code = rng.normal(size=(latent_dim,)).astype(np.float32)
                tok_po19 = (
                    np.tensordot(z_code, w_eeg, axes=([0], [0]))
                    + rng.normal(scale=0.35, size=(len(po19), 2, 4)).astype(np.float32)
                )
                grid = (
                    0.5
                    + np.tensordot(z_code, w_grid, axes=([0], [0]))
                    + rng.normal(scale=0.05, size=(c_dim, h_dim, w_dim)).astype(np.float32)
                ).clip(0.05, 0.95)

                # Create stimulus JPEG aligned with grid[:3] so decoded pixels correlate strongly with actual pixels.
                rgb_small = torch.from_numpy(grid[:3]).unsqueeze(0)
                rgb_up = torch.nn.functional.interpolate(rgb_small, size=(24, 24), mode="bilinear", align_corners=False)[0]
                rgb_u8 = (rgb_up.permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
                jpg_path = img_dir / f"{img_id}.JPEG"
                Image.fromarray(rgb_u8).save(jpg_path, quality=95)
                img_shas[img_id] = c3c.sha256_file(jpg_path)

                x_row = len(sub_eeg_records[sub])
                sub_eeg_records[sub].append((sid, tok_po19))
                y_row = len(grid_records)
                grid_records.append((img_id, torch.from_numpy(grid).half()))

                rows.append(
                    {
                        "sample_id": sid,
                        "image_id": img_id,
                        "subject_id": sub,
                        "global_run_id": run,
                        "split": split,
                        "valid": True,
                        "x_path": "",  # filled below
                        "x_key": "",
                        "x_row": x_row,
                        "y_path": "",
                        "y_row": y_row,
                    }
                )

    # Save EEG shards in 3 different formats: full-montage relative, reversed-PO19 absolute, canonical-PO19 relative.
    x_specs = {}
    # sub-01: full montage (21 channels, 2 NaN non-PO19), relative path
    ch1 = ["Fp1", *reversed(po19), "Cz"]
    arr1 = np.full((len(sub_eeg_records["sub-01"]), len(ch1), 2, 4), np.nan, dtype=np.float16)
    for i, (_, tok) in enumerate(sub_eeg_records["sub-01"]):
        arr1[i, 1:-1] = tok[::-1].astype(np.float16)
    p1 = data_dir / "eeg" / "sub01_full.safetensors"
    save_file(
        {"tokens": torch.from_numpy(arr1)},
        p1,
        metadata={"channels": json.dumps(ch1), "sample_ids": json.dumps([s for s, _ in sub_eeg_records["sub-01"]])},
    )
    x_specs["sub-01"] = ("eeg/sub01_full.safetensors", "tokens")

    # sub-02: PO19-only in rotated native order, absolute path, custom x_key
    ch2 = po19[5:] + po19[:5]
    arr2 = np.stack([np.concatenate([tok[5:], tok[:5]], axis=0) for _, tok in sub_eeg_records["sub-02"]]).astype(np.float16)
    p2 = data_dir / "eeg" / "sub02_po19.safetensors"
    save_file(
        {"po19": torch.from_numpy(arr2)},
        p2,
        metadata={"channels": json.dumps(ch2), "sample_ids": json.dumps([s for s, _ in sub_eeg_records["sub-02"]])},
    )
    x_specs["sub-02"] = (str(p2.resolve()), "po19")

    # sub-03: PO19 canonical order, relative path
    arr3 = np.stack([tok for _, tok in sub_eeg_records["sub-03"]]).astype(np.float16)
    p3 = data_dir / "eeg" / "sub03_po19.safetensors"
    save_file(
        {"tokens": torch.from_numpy(arr3)},
        p3,
        metadata={"channels": json.dumps(po19), "sample_ids": json.dumps([s for s, _ in sub_eeg_records["sub-03"]])},
    )
    x_specs["sub-03"] = ("eeg/sub03_po19.safetensors", "tokens")

    # Save Y grids across 2 shards (one relative, one absolute).
    split_at = len(grid_records) // 2
    y_paths = [data_dir / "grids" / "part0.safetensors", data_dir / "grids" / "part1.safetensors"]
    for idx_shard, (chunk, yp) in enumerate(((grid_records[:split_at], y_paths[0]), (grid_records[split_at:], y_paths[1]))):
        ids_shard = [img_id for img_id, _ in chunk]
        save_file(
            {"grids": torch.stack([g for _, g in chunk])},
            yp,
            metadata={
                "model": be.model_id,
                "revision": be.revision,
                "native_transform": NATIVE_TRANSFORM,
                "image_ids": json.dumps(ids_shard),
                "source_sha256": json.dumps([img_shas[s] for s in ids_shard]),
            },
        )

    for row in rows:
        xp, xk = x_specs[row["subject_id"]]
        row["x_path"] = xp
        row["x_key"] = xk
        if row["y_row"] < split_at:
            row["y_path"] = "grids/part0.safetensors"  # relative
        else:
            row["y_path"] = str(y_paths[1].resolve())  # absolute
            row["y_row"] -= split_at

    # Add excluded test rows and unselected subject (sub-30) pointing to nonexistent files/images!
    for sub in ("sub-01", "sub-02", "sub-03"):
        rows.append(
            {
                "sample_id": f"{sub}-test-0",
                "image_id": f"im-{sub}-test-0",
                "subject_id": sub,
                "global_run_id": 29,
                "split": "test",
                "valid": True,
                "x_path": "MISSING_TEST_X.safetensors",
                "x_key": "tokens",
                "x_row": 999999,
                "y_path": "MISSING_TEST_Y.safetensors",
                "y_row": 999999,
            }
        )
    rows.append(
        {
            "sample_id": "sub-30-train-0",
            "image_id": "im-sub-30-0",
            "subject_id": "sub-30",
            "global_run_id": 1,
            "split": "train",
            "valid": True,
            "x_path": "MISSING_SUB30_X.safetensors",
            "x_key": "tokens",
            "x_row": 0,
            "y_path": "MISSING_SUB30_Y.safetensors",
            "y_row": 0,
        }
    )

    cohort_path = data_dir / "cohort.parquet"
    pd.DataFrame(rows).sample(frac=1.0, random_state=5).to_parquet(cohort_path, index=False)
    return cohort_path, img_dir


def test_nested_subsets_ablation_and_transfer_structure(tmp_path):
    cohort_path, _ = _make_synthetic_cohort(tmp_path, kind="base")
    rows, meta = s3e._load_cohort(cohort_path)
    assert meta["excluded_subjects"] == ["sub-30"]
    assert meta["excluded_test_rows"] == 3
    assert set(rows.subject_id) == set(s3e.SUBJECTS)
    assert set(rows.split) == {"train", "val"}

    train_df = rows.loc[rows.split.eq("train")].reset_index(drop=True)
    orders = s3e._nested_subject_orders(train_df, seed=13)
    conds = {c.name: c for c in s3e._build_conditions(orders, (8, 16, 24), (24, 48, 72), ablation_per_subject=8)}

    # Strictly nested sub01 curve and mixed curve, plus cross-nesting.
    assert set(conds["sub01_n8"].train_indices) < set(conds["sub01_n16"].train_indices) < set(conds["sub01_n24"].train_indices)
    assert set(conds["mixed_n24"].train_indices) < set(conds["mixed_n48"].train_indices) < set(conds["mixed_n72"].train_indices)
    assert set(conds["sub01_n8"].train_indices) < set(conds["mixed_n24"].train_indices)
    assert set(conds["sub01_n16"].train_indices) < set(conds["mixed_n48"].train_indices)
    assert set(conds["sub01_n24"].train_indices) < set(conds["mixed_n72"].train_indices)

    # Matched sample-size ablation at N=16: new-subject vs more same-subject.
    assert len(conds["ablation_sub01_sub02_n16"].train_indices) == len(conds["sub01_n16"].train_indices) == 16
    assert conds["ablation_sub01_sub02_n16"].train_counts_by_subject == {"sub-01": 8, "sub-02": 8, "sub-03": 0}
    assert conds["ablation_sub01_sub03_n16"].train_counts_by_subject == {"sub-01": 8, "sub-02": 0, "sub-03": 8}
    assert set(conds["sub01_n8"].train_indices) < set(conds["ablation_sub01_sub02_n16"].train_indices)

    # 2-source -> 3rd-dev-subject transfer.
    for target in s3e.SUBJECTS:
        c = conds[f"transfer_2src_to_{target.replace('-', '')}"]
        assert c.unseen_eval_subjects == (target,)
        assert c.train_counts_by_subject[target] == 0
        assert len(c.train_indices) == 48


@pytest.mark.parametrize("rep", ["base", "large"])
def test_end_to_end_cli_cpu_only(tmp_path, monkeypatch, rep):
    cohort_path, img_dir = _make_synthetic_cohort(tmp_path, kind=rep)
    out_dir = tmp_path / f"out_{rep}"
    monkeypatch.setattr(s3e, "_backend", FixtureDecoder)
    monkeypatch.setattr(s3e, "SIZE", 24)

    argv = [
        "--cohort", str(cohort_path),
        "--image-dir", str(img_dir),
        "--out-dir", str(out_dir),
        "--representation", rep,
        "--device", "cpu",
        "--batch-size", "4",
        "--eval-per-run", "3",
        "--bootstraps", "50",
        "--seed", "13",
        "--sub01-sizes", "8,16,24",
        "--mixed-sizes", "24,48,72",
        "--ablation-per-subject", "8",
        "--chunk-channels", "2",
        "--row-chunk", "7",
    ]
    assert s3e.main(argv) == 0
    with pytest.raises(FileExistsError):
        s3e.main(argv)

    summary = json.loads((out_dir / "summary.json").read_text())
    per_sr = json.loads((out_dir / "per_subject_run.json").read_text())
    contrasts_full = json.loads((out_dir / "contrasts.json").read_text())
    prov = json.loads((out_dir / "provenance.json").read_text())
    cohort_used = pd.read_parquet(out_dir / "cohort_used.parquet")
    dec_trials = pd.read_parquet(out_dir / "decoded_trial_metrics.parquet")
    dec_runs = pd.read_parquet(out_dir / "decoded_run_metrics.parquet")
    dir_runs = pd.read_parquet(out_dir / "direct_run_metrics.parquet")

    # Verify exclusion of test and sub-30, and eval subsampling counts.
    assert set(cohort_used.subject_id) == set(s3e.SUBJECTS)
    assert set(cohort_used.split) == {"train", "val"}
    assert summary["representation"] == rep
    assert summary["ridge"]["alpha"] == 1e5 and summary["ridge"]["gain"] == 1.0
    assert summary["cohort"]["excluded_test_rows"] == 3
    assert summary["cohort"]["excluded_subjects"] == ["sub-30"]
    assert summary["eval_selection"]["eval_per_run_limit"] == 3
    assert summary["eval_selection"]["direct_properties_trials"]["total"] == 60
    assert summary["eval_selection"]["decoded_latent_trials"]["total"] == 36
    assert cohort_used.in_decoded_eval.sum() == 36

    # All 11 conditions present across summary, per_subject_run, and tables.
    expected_conds = {
        "sub01_n8", "sub01_n16", "sub01_n24",
        "mixed_n24", "mixed_n48", "mixed_n72",
        "ablation_sub01_sub02_n16", "ablation_sub01_sub03_n16",
        "transfer_2src_to_sub01", "transfer_2src_to_sub02", "transfer_2src_to_sub03",
    }
    assert set(summary["conditions"]) == expected_conds
    assert set(per_sr["by_condition"]) == expected_conds
    assert len(dec_trials) == len(expected_conds) * len(s3e.MODES) * 36
    assert len(dec_runs) == len(expected_conds) * len(s3e.MODES) * 12
    assert len(dir_runs) == len(expected_conds) * len(s3e.MODES) * 12

    # Verify train_mean invariants.
    tm = dec_trials.loc[dec_trials["mode"] == "train_mean"]
    np.testing.assert_allclose(tm.normalized_mse, 1.0, atol=1e-6)
    np.testing.assert_allclose(tm.residual_localization_2way, 0.5, atol=1e-6)
    np.testing.assert_allclose(tm.pooled_2way, 0.5, atol=1e-6)
    assert summary["curves"]["mixed_n72"]["all_dev_val"]["train_mean"]["direct_properties"]["global_all.nmse"] == pytest.approx(1.0)

    # Verify synthetic recoverable signal beats shuffled/random/train_mean on mixed_n72.
    vs_shuf = summary["contrasts"]["vs_controls"]["mixed_n72"]["all_dev_val"]["real_minus_shuffled"]
    assert vs_shuf["decoded_latent"]["pixel_pearson_r"]["delta"] > 0.1
    assert vs_shuf["decoded_latent"]["ssim"]["delta"] > 0.01
    assert vs_shuf["decoded_latent"]["ssim"]["lower"] > 0.0
    assert vs_shuf["decoded_latent"]["residual_patch_cos"]["delta"] > 0.1
    assert vs_shuf["direct_properties"]["global_mean_luma.pearson_r"]["delta"] > 0.1
    assert vs_shuf["decoded_latent"]["ssim"]["n_blocks"] == 12

    # Verify vectorized bootstrap matches retrieval.paired_interval_values exactly.
    m_real = dec_trials.loc[(dec_trials.condition == "mixed_n72") & (dec_trials["mode"] == "real")].sort_values(
        ["subject_id", "global_run_id", "sample_id"]
    )
    m_shuf = dec_trials.loc[(dec_trials.condition == "mixed_n72") & (dec_trials["mode"] == "shuffled")].sort_values(
        ["subject_id", "global_run_id", "sample_id"]
    )
    ref_iv = r.paired_interval_values(m_real.ssim.to_numpy(), m_shuf.ssim.to_numpy(), m_real.block_id.to_numpy(), 50, 0.95, 13)
    assert vs_shuf["decoded_latent"]["ssim"]["delta"] == pytest.approx(ref_iv["delta"], rel=1e-7)
    assert vs_shuf["decoded_latent"]["ssim"]["lower"] == pytest.approx(ref_iv["lower"], rel=1e-7)
    assert vs_shuf["decoded_latent"]["ssim"]["upper"] == pytest.approx(ref_iv["upper"], rel=1e-7)

    # Verify cluster counts on key contrast sections.
    assert "mixed_n72_minus_sub01_n24@sub01_val" in summary["contrasts"]["sub01_vs_mixed"]
    assert summary["contrasts"]["sub01_vs_mixed"]["mixed_n72_minus_sub01_n24@sub01_val"]["real"]["decoded_latent"]["ssim"]["n_blocks"] == 4
    assert summary["contrasts"]["sub01_vs_mixed"]["mixed_n72_minus_sub01_n24@sub02_sub03_transfer"]["real"]["decoded_latent"]["ssim"]["n_blocks"] == 8
    assert "ablation_sub01_sub02_n16_minus_sub01_n16@sub01_val" in summary["contrasts"]["matched_n_ablation"]
    assert "transfer_2src_to_sub02_minus_sub01_n24@sub02_val" in summary["contrasts"]["transfer_2src_to_3rd"]
    assert "vs_controls" in contrasts_full["contrasts"]
    assert prov["device"] == "cpu" and prov["representation"] == rep


def test_rejects_leakage_wrong_representation_and_jpeg_mismatch(tmp_path, monkeypatch):
    cohort_path, img_dir = _make_synthetic_cohort(tmp_path, kind="base")
    monkeypatch.setattr(s3e, "_backend", FixtureDecoder)
    monkeypatch.setattr(s3e, "SIZE", 24)
    out_dir = tmp_path / "should_not_exist"

    base_argv = [
        "--cohort", str(cohort_path),
        "--image-dir", str(img_dir),
        "--out-dir", str(out_dir),
        "--device", "cpu",
        "--eval-per-run", "2",
        "--bootstraps", "20",
        "--sub01-sizes", "8,16,24",
        "--mixed-sizes", "24,48,72",
        "--ablation-per-subject", "8",
    ]

    # 1. Wrong representation (large vs base grids).
    with pytest.raises(ValueError, match="grid shape/dtype mismatch"):
        s3e.main([*base_argv, "--representation", "large"])
    assert not out_dir.exists()

    # 2. Tampered JPEG mismatches source_sha256 metadata.
    first_jpg = sorted(img_dir.glob("*.JPEG"))[0]
    orig_bytes = first_jpg.read_bytes()
    Image.new("RGB", (24, 24), "white").save(first_jpg)
    with pytest.raises(ValueError, match="JPEG SHA256 differs"):
        s3e.main([*base_argv, "--representation", "base"])
    assert not out_dir.exists()
    first_jpg.write_bytes(orig_bytes)

    # 3. Cross-split leakage (train image_id reused in test row) fails even though test is excluded.
    df = pd.read_parquet(cohort_path)
    train_img = df.loc[(df.subject_id == "sub-01") & (df.split == "train"), "image_id"].iloc[0]
    df.loc[(df.subject_id == "sub-01") & (df.split == "test"), "image_id"] = train_img
    df.to_parquet(cohort_path, index=False)
    with pytest.raises(ValueError, match="image identity shared across splits"):
        s3e.main([*base_argv, "--representation", "base"])
    assert not out_dir.exists()
