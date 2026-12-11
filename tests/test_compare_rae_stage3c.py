import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image
import pytest
from safetensors.torch import save_file
import torch

from mindseye.generation.rae_backend import MODEL_ID, MODEL_REVISION

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compare_rae_stage3c as c


def test_streamed_ridge_matches_stage3_for_all_controls():
    rng = np.random.default_rng(42)
    train = pd.DataFrame({"image_id": list("aabcdeffghij"), "global_run_id": [1]*6 + [2]*6})
    x = rng.normal(size=(17, 13))
    x[:, 2] = 4  # zero training variance
    xt, xv = x[:len(train)], x[len(train):]
    weights, shuffled = c._controls(x, train, "cpu")
    grids = {s: rng.normal(size=(7, 3, 3)) for s in train.image_id.unique()}
    y = torch.tensor(np.stack([grids[s] for s in train.image_id]), dtype=torch.float32)
    mu, preds = c._predict(y, weights, "cpu", channels_per_chunk=2)
    torch.testing.assert_close(mu, y.mean(0))
    for mode in c.r.MODES:
        tx, vx, ty = xt, xv, y
        if mode == "shuffled":
            for idx in train.groupby("global_run_id").indices.values():
                assert sorted(shuffled[idx]) == sorted(train.image_id.iloc[idx])
                assert (shuffled[idx] != train.image_id.iloc[idx].to_numpy()).all()
            ty = torch.tensor(np.stack([grids[s] for s in shuffled]), dtype=y.dtype)
        if mode == "random":
            tx = c.r.random_features(xt.shape, xt.mean(0), xt.std(0), 13, "train")
            vx = c.r.random_features(xv.shape, xt.mean(0), xt.std(0), 13, "val")
        model = c.sp.fit_spatial_dual_ridge(tx, ty, alpha=1e5)
        ref = c.sp.predict_spatial_dual(model, vx, ty, gain=1.)
        # Compare deviations from the large intercept as well as predictions.
        torch.testing.assert_close(preds[mode] - mu, ref - model["train_mean"], atol=8e-8, rtol=2e-4)


def test_residual_localization_distinguishes_spatial_from_pooled_signal():
    gen = torch.Generator().manual_seed(7)
    truth = torch.randn(4, 20, 4, 4, generator=gen)
    mu = torch.zeros_like(truth[0])
    perfect = c._residual_metrics(truth, truth, mu)
    rolled = truth.roll(1, dims=-1)
    torch.testing.assert_close(rolled.mean((-2, -1)), truth.mean((-2, -1)))
    misplaced = c._residual_metrics(rolled, truth, mu)
    constant = c._residual_metrics(truth.mean((-2, -1), keepdim=True).expand_as(truth), truth, mu)
    torch.testing.assert_close(perfect["residual_patch_cos"], torch.ones(4))
    torch.testing.assert_close(perfect["residual_localization_2way"], torch.ones(4))
    assert misplaced["residual_localization_2way"].mean() < .65
    assert misplaced["residual_normalized_mse"].mean() > 1
    torch.testing.assert_close(constant["residual_localization_margin"], torch.zeros(4))
    torch.testing.assert_close(constant["residual_localization_2way"], torch.full((4,), .5))


def test_multiscale_pixel_metrics_measure_layout_not_just_global_color():
    x = torch.linspace(0, 1, 32).view(1, 1, 1, 32).expand(1, 3, 32, 32)
    metrics = c._pixel_metrics(x.flip(-1), x, torch.full_like(x, .5))
    assert metrics["rgb_1x1_mae"][0] < 1e-6 and metrics["luma_1x1_mae"][0] < 1e-6
    for g in c.SCALES[1:]:
        for space in ("rgb", "luma"):
            assert metrics[f"{space}_{g}x{g}_mae"][0] > .4
            assert metrics[f"{space}_{g}x{g}_corr"][0] < -.999
    assert metrics["pixel_residual_pearson_r"][0] < -.999


class FixtureDecoder:
    def __init__(self, kind, device):
        assert device == "cpu"
        self.large = kind == "large"
        self.latent_shape = (5 if self.large else 3, 3, 3)
        self.model_id = "fixture/large" if self.large else MODEL_ID
        self.revision = "a"*40 if self.large else MODEL_REVISION
        self.weights_sha256 = ("c" if self.large else "d")*64

    def decode_raw(self, z):
        assert z.shape[1:] == self.latent_shape
        return torch.nn.functional.interpolate(z[:, :3], size=(c.SIZE, c.SIZE)) + (.125 if self.large else 0)


def _dataset(tmp_path):
    rng = np.random.default_rng(19)
    rows = []
    for run in range(1, 30):
        split = "train" if run <= 24 else "val" if run <= 28 else "test"
        for j in range(4 if split == "val" else 2):
            sid = f"s{run:02d}-{j}"
            rows.append(dict(sample_id=sid, subject_id="sub-01", split=split, valid=True,
                             global_run_id=run, image_id=f"im-{sid}"))
    frame = pd.DataFrame(rows)
    frame.loc[frame.sample_id == "s25-1", "image_id"] = "im-s25-0"  # repeated query, not a second candidate
    manifest = tmp_path / "manifest.parquet"
    frame.sample(frac=1, random_state=8).to_parquet(manifest)
    token_rows = frame.sample(frac=1, random_state=9)
    channels = [*reversed(c.r.PARIETO_OCCIPITAL_19), "Fp1"]
    tokens = rng.normal(size=(len(frame), len(channels), 2, 768)).astype(np.float16)
    tokens[token_rows.split.eq("test").to_numpy()] = np.nan
    tokens[:, -1] = np.nan  # not a PO19 channel
    tokpath = tmp_path / "tokens.safetensors"
    save_file({"tokens": torch.from_numpy(tokens)}, tokpath,
              metadata={"sample_ids": json.dumps(token_rows.sample_id.tolist()), "channels": json.dumps(channels)})
    images = tmp_path / "images"
    images.mkdir()
    shas = {}
    for s in frame.loc[frame.split != "test", "image_id"].unique():
        path = images / f"{s}.JPEG"
        Image.fromarray(rng.integers(0, 256, (19, 27, 3), dtype=np.uint8)).save(path)
        shas[s] = c.sha256_file(path)
    dev = sorted(shas)
    test = frame.loc[frame.split == "test", "image_id"].tolist()
    for s in test:
        shas[s] = "f"*64  # no test JPEG and NaN grids
    grids = {s: torch.from_numpy(rng.uniform(.1, .9, (5, 3, 3)).astype(np.float16)) for s in dev}
    grids.update({s: torch.full((5, 3, 3), float("nan")).half() for s in test})

    def bank(path, kind, order):
        be = FixtureDecoder(kind, "cpu")
        header = {"model": be.model_id, "revision": be.revision, "native_transform": c.NATIVE_TRANSFORM,
                  "image_ids": json.dumps(order), "source_sha256": json.dumps([shas[s] for s in order])}
        save_file({"grids": torch.stack([grids[s][:be.latent_shape[0]] for s in order])}, path, metadata=header)
        return {"file": path.name, "rows": len(order), "sha256": c.sha256_file(path)}

    base = tmp_path / "sub01_rae_grids.safetensors"
    bank(base, "base", rng.permutation(dev+test).tolist())
    large = tmp_path / "large"
    large.mkdir()
    parts = [bank(large / f"part-{i:06}.safetensors", "large", group.tolist())
             for i, group in enumerate(np.array_split(rng.permutation(dev), 3))]
    (large / "complete.json").write_text(json.dumps({"parts": parts, "rows": len(dev), "release": "a"*40,
                                                     "manifest": c.sha256_file(manifest), "ids_sha256": c.digest(dev)}))
    out = tmp_path / "evaluation"
    args = ["--manifest", str(manifest), "--tokens", str(tokpath), "--base-grids", str(base),
            "--large-dir", str(large), "--image-dir", str(images), "--out-dir", str(out), "--device", "cpu",
            "--batch-size", "3"]
    return args, out, frame, token_rows, shas


def test_paired_validation_cli_end_to_end(tmp_path, monkeypatch):
    args, out, frame, token_rows, shas = _dataset(tmp_path)
    manifest = Path(args[1])
    with pytest.raises(ValueError, match="3000.*500"):
        c._cohort(manifest)  # real CLI never falls back to a smaller cohort
    monkeypatch.setattr(c, "COUNTS", {"train": 48, "val": 16})
    monkeypatch.setattr(c, "SIZE", 24)
    monkeypatch.setattr(c, "BOOTSTRAPS", 100)
    monkeypatch.setattr(c, "_backend", FixtureDecoder)
    evidence = tmp_path / "large" / "oracle.json"
    evidence.write_text(json.dumps({"image_ids": ["im-s01-0"], "source_sha256": [shas["im-s01-0"]],
                                    "manifest": c.sha256_file(manifest), "model": "fixture/large", "revision": "a"*40,
                                    "weights": {"verified_checkpoint_tensors": 2, "key_count": 2, "sha256": "c"*64},
                                    "mae": [.1], "constant_color_mae": [.2]}))
    assert c.main(args) == 0
    with pytest.raises(FileExistsError):
        c.main(args)
    cohort = pd.read_parquet(out / "cohort.parquet")
    assert set(cohort.split) == {"train", "val"}
    assert token_rows.iloc[cohort.token_row].sample_id.tolist() == cohort.sample_id.tolist()
    assert cohort.source_sha256.tolist() == [shas[s] for s in cohort.image_id]
    for _, run in cohort.query("split == 'train'").groupby("global_run_id"):
        assert sorted(run.shuffled_train_image_id) == sorted(run.image_id)
        assert (run.shuffled_train_image_id != run.image_id).all()

    result = json.loads((out / "metrics.json").read_text())
    prov = json.loads((out / "provenance.json").read_text())
    boots = json.loads((out / "bootstrap.json").read_text())
    gate = json.loads((out / "gate.json").read_text())
    scores = pd.read_parquet(out / "trial_metrics.parquet")
    runs = pd.read_parquet(out / "run_differences.parquet")
    assert result["queries"] == 16 and result["unique_candidates"] == 15
    assert prov["alpha"] == 1e5 and prov["gain"] == 1 and prov["seed"] == 13
    assert prov["inputs"]["manifest"]["sha256"] == c.sha256_file(manifest)
    assert set(prov["banks"]["large"]["files_sha256"]) == {f"part-{i:06}.safetensors" for i in range(3)}
    assert len(scores) == 8*16 and set(scores.global_run_id) == {25, 26, 27, 28}
    assert set(scores.sample_id) == set(frame.loc[frame.split == "val", "sample_id"])
    for (model, mode), v in scores.groupby(["model", "mode"]):
        assert v.sample_id.is_unique
        assert result["by_model"][model][mode]["pixel_mae"] == pytest.approx(v.pixel_mae.mean())
        if mode == "train_mean":
            assert (v.pooled_2way == .5).all() and (v.residual_localization_2way == .5).all()
    wide = scores.pivot(index=["global_run_id", "sample_id"], columns=["model", "mode"], values="pixel_mae")
    gap = (wide["large", "real"] - wide["large", "shuffled"]) - (wide["base", "real"] - wide["base", "shuffled"])
    for label, expected in [("large_minus_base.real", wide["large", "real"] - wide["base", "real"]),
                            ("large_minus_base.real_minus_shuffled", gap)]:
        by_run = runs.loc[runs.comparison == label].set_index("global_run_id")
        np.testing.assert_allclose(by_run.pixel_mae, expected.groupby(level=0).mean())
        ref = c.r.paired_interval_values(expected, 0, expected.index.get_level_values(0), 100, .95, 13)
        assert boots[label]["pixel_mae"] == ref
    assert gate["large_oracle_receipt"] == prov["large_oracle_sha256"] == c.sha256_file(evidence)
    assert gate["eligible_for_review"] == all(gate["checks"].values())
    for metric, tolerance in {"ssim": .01, "pixel_pearson_r": .01, "luma_3x3_corr": .02}.items():
        delta = result["by_model"]["large"]["real"][metric] - result["by_model"]["base"]["real"][metric]
        assert gate["checks"][f"{metric}_within_margin"] == (delta >= -tolerance)

    examples = prov["examples"]
    assert len(examples) == 12 and len({ex["sample_id"] for ex in examples}) == 12
    for ex in examples:
        dest = out / ex["directory"]
        assert c.sha256_file(dest / "original.JPEG") == shas[ex["image_id"]]
        with Image.open(dest / "original.JPEG") as im:
            target = np.asarray(im.convert("RGB").resize((24, 24), Image.Resampling.BICUBIC))
        with Image.open(dest / "target.png") as im:
            np.testing.assert_array_equal(im, target)
        for kind in ("base", "large"):
            with Image.open(dest / f"{kind}_real.png") as im:
                # The displayed image is the scored decode, up to 8-bit rounding only.
                mae = np.abs(np.asarray(im, dtype=float)-target).mean()/255
            measured = scores.loc[(scores.sample_id == ex["sample_id"]) & (scores.model == kind)
                                  & (scores["mode"] == "real"), "pixel_mae"]
            assert mae == pytest.approx(measured.item(), abs=.5/255)
    assert (out / "comparison.png").is_file()


def test_bad_cache_or_cross_split_identity_cannot_publish(tmp_path, monkeypatch):
    args, out, frame, _, _ = _dataset(tmp_path)
    monkeypatch.setattr(c, "COUNTS", {"train": 48, "val": 16})
    monkeypatch.setattr(c, "_backend", FixtureDecoder)
    marker = tmp_path / "large" / "complete.json"
    receipt = json.loads(marker.read_text())
    marker.unlink()
    with pytest.raises(ValueError, match="completion marker"):
        c.main(args)
    receipt["parts"][0]["sha256"] = "0"*64
    marker.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="complete.json disagrees with parts"):
        c.main(args)
    marker.write_text("{}")
    # The evaluator must not accept remapped JPEGs even when the two caches agree.
    (tmp_path / "images" / "im-s25-0.JPEG").write_bytes((tmp_path / "images" / "im-s01-0.JPEG").read_bytes())
    with pytest.raises(ValueError, match="validation JPEG differs"):
        c.main(args)
    frame.loc[frame.split == "test", "image_id"] = "im-s01-0"
    frame.to_parquet(Path(args[1]))
    with pytest.raises(ValueError, match="image identity shared"):
        c.main(args)
    assert not out.exists()
