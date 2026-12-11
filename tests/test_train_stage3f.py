import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image
import pytest
from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_stage3f_recovery as f


@pytest.fixture
def cohort(tmp_path, monkeypatch, request):
    """Reordered full62 and native PO19 shards, unequal validation runs, inaccessible test data."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    monkeypatch.setattr(f.rc, "UBM_WIDTH", 8)
    monkeypatch.setattr(f, "TRAIN_PER_SUBJECT", 4)
    monkeypatch.setattr(f, "BRIDGE", dict(d_model=8, n_layers=1, n_heads=2, dropout=.1, input_noise_std=.1))
    model, rev, _, sha = f.RELEASES["large"]
    monkeypatch.setitem(f.RELEASES, "large", (model, rev, (4, 2, 2), sha))
    monkeypatch.setattr(f.paired, "SIZE", 16)
    monkeypatch.setattr(f, "BOOTSTRAPS", 100)

    class ToyDecoder:
        def decode_raw(self, grids):
            return F.interpolate(grids[:, :3] * .1 + .25, (16, 16), mode="bilinear", align_corners=False)

    monkeypatch.setattr(f, "_decoder", lambda device: ToyDecoder())
    rng = np.random.default_rng(413)
    images = tmp_path / "jpeg"
    images.mkdir()
    rows, expected = [], {}
    train_runs = range(1, 25) if getattr(request, "param", None) == "published" else (1, 2)
    for sub in f.SUBJECTS:
        chans = list(reversed(f.rc.EXPECTED_NOD_CHANNELS_62)) if sub == "sub-01" else list(f.rc.PO19_CHANNELS)
        pidx = [chans.index(c) for c in f.rc.PO19_CHANNELS]
        xkey = "tokens" if sub == "sub-01" else "po19"
        ids = [(r, f"{sub}-{r}-{i}") for r in (*train_runs, 25, 26) for i in range(3 if r == 25 else 2)]
        tx, ty = rng.permutation(len(ids)), rng.permutation(len(ids))
        samples, image_ids, hashes = [None] * len(ids), [None] * len(ids), [None] * len(ids)
        x = torch.empty(len(ids), len(chans), 2, 8).half()
        y = torch.empty(len(ids), 4, 2, 2).half()
        for i, (run, sid) in enumerate(ids):
            split, image = ("train" if run < 25 else "val"), f"img-{sid}"
            image_ids[ty[i]], samples[tx[i]] = image, sid
            x[tx[i]] = torch.from_numpy(rng.normal(size=x.shape[1:])).float() + (20 if split == "val" else 0)
            x[tx[i], pidx[0], 0, 0] = 100 if split == "val" else 3  # genuine zero train variance
            expected[sid] = x[tx[i], pidx].float()
            y[ty[i]] = torch.from_numpy(rng.normal(size=y.shape[1:])).float() + (3 if split == "val" else 0)
            if split == "val":
                jpeg = images / f"{image}.JPEG"
                Image.fromarray(rng.integers(0, 256, (17, 23, 3), dtype=np.uint8)).save(jpeg)
                hashes[ty[i]] = f.sha256_file(jpeg)
            else:
                # Training never opens a JPEG, not even for sample selection.
                hashes[ty[i]] = f.digest(image)
            rows.append(dict(subject_id=sub, global_run_id=run, sample_id=sid, image_id=image, split=split,
                             x_path=f"{sub}-x", x_key=xkey, x_row=tx[i], y_path=f"{sub}-y", y_row=ty[i], valid=True))
        save_file({xkey: x}, tmp_path / f"{sub}-x", metadata={"channels": json.dumps(chans),
                  "sample_ids": json.dumps(samples)})
        save_file({"grids": y}, tmp_path / f"{sub}-y", metadata={"image_ids": json.dumps(image_ids),
                  "source_sha256": json.dumps(hashes), "native_transform": f.NATIVE_TRANSFORM,
                  "model": model, "revision": rev})
    for run, split, valid in ((29, "test", True), (2, "train", False)):
        rows.append(dict(rows[0], sample_id=f"unread-{run}", image_id="unread", split=split,
                         global_run_id=run, x_path="must-not-open", y_path="must-not-open", valid=valid))
    path = tmp_path / "cohort.parquet"
    pd.DataFrame(rows).sample(frac=1, random_state=4).to_parquet(path, index=False)
    out = tmp_path / "results"
    argv = ["--cohort", str(path), "--image-dir", str(images), "--out-dir", str(out), "--epochs", "10",
            "--device", "cpu", "--batch-size", "7", "--pixels-per-run", "1", "--decode-batch-size", "2"]
    yield path, expected, out, argv
    torch.set_num_threads(threads)


def test_cpu_banks_and_train_only_gaussian(cohort):
    path, expected, _, _ = cohort
    rows, x, y = f._banks(path)
    assert set(x) == set(y) == {"train", "val"}
    for k in x:
        assert x[k].device.type == y[k].device.type == "cpu"
        torch.testing.assert_close(x[k], torch.stack([expected[s] for s in rows[k].sample_id]))
    a, moments = f._random_bank(x, 4, 13)
    b, _ = f._random_bank({"train": x["train"], "val": torch.full_like(x["val"], float("nan"))}, 4, 13)
    assert all(torch.equal(a[k], b[k]) for k in x)
    assert (a["val"][:, 0, 0, 0] == 3).all() and (a["train"][:, 0, 0, 0] == 3).all()
    mu, sd = x["train"].mean(0), x["train"].std(0, correction=0)
    for stream, k in enumerate(("train", "val")):
        rng = np.random.default_rng(np.random.SeedSequence([13, stream]))
        z = torch.from_numpy(rng.standard_normal(tuple(a[k].shape), dtype=np.float32))
        torch.testing.assert_close(a[k], z * sd + mu)
    assert moments["mean_coordinate_variance"] == pytest.approx(sd.square().mean().item())
    assert not torch.equal(a["train"], a["val"][:len(a["train"])])


def test_reject_wrong_row_release_or_incomplete_training_cohort(cohort, monkeypatch):
    path, _, _, _ = cohort
    df = pd.read_parquet(path)
    ix = df.index[df.split.eq("val")][0]
    original = df.at[ix, "x_row"]
    df.loc[ix, "x_row"] = (original + 1) % 9
    df.to_parquet(path)
    with pytest.raises(ValueError, match="x_row does not match sample_id"):
        f._banks(path)
    df.at[ix, "x_row"] = original
    df.to_parquet(path)
    with monkeypatch.context() as m:
        name, _, shape, sha = f.RELEASES["large"]
        m.setitem(f.RELEASES, "large", (name, "another-revision", shape, sha))
        with pytest.raises(ValueError, match="canonical Large"):
            f._banks(path)
    df.drop(df.index[df.split.eq("train") & df.valid][0]).to_parquet(path)
    with pytest.raises(ValueError, match="valid train rows per subject"):
        f._banks(path)


@pytest.mark.parametrize("cohort", ["published"], indirect=True)
def test_published_cohort_uses_actual_deduplicated_counts_and_receipt(cohort):
    path, _, _, argv = cohort
    df = pd.read_parquet(path).query("valid and split != 'test'").copy()
    df = df.drop(df.index[df.split.eq("train")][0])  # retain all runs, not all nominal presentations
    df["x_channel_layout"] = np.where(df.subject_id == "sub-01", "full62", "po19")
    for filename, rows in df.groupby("y_path"):
        with safe_open(path.parent / filename, framework="pt", device="cpu") as shard:
            hashes = json.loads(shard.metadata()["source_sha256"])
        df.loc[rows.index, "source_sha256"] = [hashes[i] for i in rows.y_row]
    df["content_group_id"] = df.source_sha256
    df["is_fixed_sub01_val"] = df.subject_id.eq("sub-01") & df.split.eq("val")
    df.to_parquet(path, index=False)
    receipt = dict(stage="3e-cohort", representation="large", subjects=list(f.SUBJECTS),
                   outputs={"cohort_parquet": {"rows": len(df), "sha256": f.sha256_file(path)}})
    f.write_json(path.parent / "complete.json", receipt)
    rows, x, _ = f._banks(path)
    assert len(x["train"]) == len(rows["train"]) == 3*24*2-1
    assert rows["train"].groupby("subject_id").size().min() == 47
    argv[argv.index("--out-dir") + 1] = str(path.parent)
    with pytest.raises(FileExistsError, match="unrelated completion receipt"):
        f.main(argv)
    assert json.loads((path.parent / "complete.json").read_text()) == receipt
    receipt["outputs"]["cohort_parquet"]["sha256"] = "0"*64
    f.write_json(path.parent / "complete.json", receipt)
    with pytest.raises(ValueError, match="Gate C release"):
        f._banks(path)


def test_decoder_requires_exact_cached_weights_without_loading_a_model(tmp_path, monkeypatch):
    import huggingface_hub

    weights = tmp_path / "diffusion_pytorch_model.safetensors"
    weights.write_bytes(b"fixture local decoder payload")
    name, rev, shape, _ = f.RELEASES["large"]
    monkeypatch.setitem(f.RELEASES, "large", (name, rev, shape, f.sha256_file(weights)))

    def cached(repo, *, revision, local_files_only):
        assert repo == name and revision == rev and local_files_only is True
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", cached)
    backend = f._decoder("cpu")
    assert backend.model_id == str(tmp_path) and backend.model is None
    weights.write_bytes(b"different weights")
    with pytest.raises(ValueError, match="differ from pinned release"):
        f._decoder("cpu")


def test_selection_rejects_better_pooled_retrieval_and_total_loss(cohort, monkeypatch):
    path, _, out, _ = cohort
    _, x, y = f._banks(path)
    kwargs = dict(n_channels=19, n_times=2, in_dim=8, out_dim=4, grid_size=2, **f.BRIDGE)
    recipe = dict(seed=7, epochs=3, lr=1e-3, weight_decay=.05, batch_size=4, model_kwargs=kwargs)
    epochs = []

    def controlled(model, xb, yb, order, target_order, batch, device, opt=None):
        if opt is not None:
            opt.step()
            epochs.append(len(epochs) + 1)
            with torch.no_grad():
                model.out_proj.bias.fill_(epochs[-1])  # distinguish selected weights
        t = yb.float() - model.y_mean
        g, s = f.decompose(t)
        # Epoch 2: perfect layout, reversed pooled vectors, deliberately terrible total loss.
        p = -8*g + s if len(epochs) == 2 else g + s.flip(-1)
        loss, lg, ls = model.regression(p, yb.float())
        pooled = lambda a: F.normalize(a.mean((-2, -1)))
        hits = ((pooled(p) @ pooled(t).T).argmax(1) == torch.arange(len(t))).float().mean()
        return dict(n=len(order), loss=loss.item(), global_nmse=lg.item(), spatial_nmse=ls.item(),
                    pooled_top1=hits.item())

    monkeypatch.setattr(f, "_epoch", controlled)
    receipt = f._train_mode(out, "real", x, y, None, recipe, "synthetic", "cpu")
    v = [e["val"] for e in json.loads((out / "real/curve.json").read_text())]
    assert v[1]["pooled_top1"] < v[0]["pooled_top1"] and v[1]["loss"] > v[0]["loss"]
    assert v[1]["spatial_nmse"] < v[0]["spatial_nmse"] and receipt["best_epoch"] == 2
    best = f.load_readout(out / "real/best.safetensors")
    torch.testing.assert_close(best.out_proj.bias, torch.full_like(best.out_proj.bias, 2))
    torch.testing.assert_close(best.y_mean[0], y["train"].float().mean(0))


def test_residuals_remove_template_and_global_vector(cohort):
    model = f.ReconstructionFirstReadout(n_channels=19, n_times=2, in_dim=8, out_dim=4, grid_size=2, **f.BRIDGE)
    template = torch.arange(16).reshape(1, 4, 2, 2).float()
    model.y_mean.copy_(template)
    g = torch.tensor([2., 4., 8., 16.]).view(1, 4, 1, 1)
    s = torch.eye(4).reshape(1, 4, 2, 2) - .25
    truth = template + g + s
    metrics, maps = f._latent(s, truth, model)
    torch.testing.assert_close(metrics["residual_patch_cos"], torch.ones(1))
    assert metrics["spatial_nmse"].item() == 0 and metrics["global_nmse"].item() > 0
    assert maps["raw_mse"].shape == (1, 2, 2)
    for p in (torch.zeros_like(s), g.expand_as(s)):
        null, _ = f._latent(p, truth, model)
        assert null["residual_patch_cos"].item() == 0 and null["residual_localization_margin"].item() == 0
    perm = f._position_order(4, 13)
    misplaced = (s + g).flatten(2)[:, :, perm].reshape_as(s)
    torch.testing.assert_close(misplaced.mean((-2, -1)), g.flatten(1))
    wrong, _ = f._latent(misplaced, truth, model)
    assert (perm != torch.arange(4)).all() and wrong["residual_patch_cos"].item() < 0
    assert wrong["spatial_nmse"].item() > 0 and wrong["global_nmse"].item() == 0
    # A translated/rotated layout can preserve global colour but should not preserve local evidence.
    rgb = torch.zeros(1, 3, 16, 16)
    rgb[:, :, :6, :5] = .25
    mu = torch.full_like(rgb, .25)
    perfect = f._layout(mu + rgb, mu + rgb, mu)
    rotated = f._layout(mu + rgb.flip((-2, -1)), mu + rgb, mu)
    for name in ("rgb", "luma", "edge"):
        key = f"{name}_4x4_residual_cos"
        assert perfect[key].item() == pytest.approx(1) and rotated[key].item() < .5
    assert rotated["rgb_1x1_mae"].item() < 1e-5


def test_matched_training_interruption_resume_and_validation_report(cohort, monkeypatch):
    path, _, out, argv = cohort
    rows, x, y = f._banks(path)
    records, initial = [], []
    orig_epoch = f._epoch

    def interrupt(model, xb, yb, order, perm, batch, device, opt=None):
        if opt is not None:
            if len(records) in (0, 10, 11, 21):
                initial.append([p.detach().clone() for p in model.parameters()])
            if len(records) == 11 and len(initial) == 3:
                raise InterruptedError("fixture interruption mid-shuffled")
            records.append(model.y_mean[0].clone())
        return orig_epoch(model, xb, yb, order, perm, batch, device, opt)

    monkeypatch.setattr(f, "_epoch", interrupt)
    with pytest.raises(InterruptedError, match="mid-shuffled"):
        f.main(argv)
    get = lambda p: json.loads((out / p).read_text())
    partial = get("shuffled/curve.json")
    real_path = out / "real/best.safetensors"
    real_mtime = real_path.stat().st_mtime_ns
    assert len(partial) == 1 and not (out / "shuffled/complete.json").exists()
    assert not (out / "complete.json").exists()
    captured, render = {}, f._save_comparison_grid

    def sheet(path, indices, labels, target, images):
        captured.update({(s, m): (p - t).abs().mean().item() for m, bank in images.items()
                         for s, p, t in zip(labels, bank, target, strict=True)})
        return render(path, indices, labels, target, images)

    monkeypatch.setattr(f, "_save_comparison_grid", sheet)
    assert f.main(argv) == 0 and real_path.stat().st_mtime_ns == real_mtime
    assert len(records) == 31 and len(initial) == 5
    for actual in (initial[1], initial[3], initial[4]):  # initial real, shuffled (incl. restart), random
        assert all(torch.equal(p, q) for p, q in zip(initial[0], actual, strict=True))
    assert get("shuffled/curve.json")[:1] == partial
    summary = get("complete.json")
    assert summary["trials"] == {"train": 12, "val": 15} and summary["pixel_trials"] == 6
    assert set(summary["checkpoints"]) == set(f.TRAINED) and not (out / "train_mean").exists()
    assert len({r["init_parameters_sha256"] for r in summary["checkpoints"].values()}) == 1
    expected_mean = y["train"].float().mean(0)
    assert not torch.allclose(expected_mean, torch.cat([y["train"], y["val"]]).float().mean(0))
    for reference in records:
        torch.testing.assert_close(reference, expected_mean)
    large = f.load_readout(real_path)
    torch.testing.assert_close(large.x_mean[0], x["train"].mean(0))
    gt, st = f.decompose(y["train"].float() - expected_mean)
    for buf, comp in ((large.var_global, gt), (large.var_spatial, st)):
        v = comp.square().mean((0, 2, 3), keepdim=True)
        torch.testing.assert_close(buf, v.clamp_min((v.median()*1e-4).clamp_min(1e-8)))
    assert summary["train_y"]["raw_rms"] == pytest.approx(y["train"].float().square().mean().sqrt().item())
    assert summary["val_mean_coordinate_variance"]["target"] == pytest.approx(
        y["val"].float().var(0, correction=0).mean().item())
    assert summary["val_mean_coordinate_variance"]["train_mean"] == 0
    probe = x["val"][:2].clone().requires_grad_()
    torch.testing.assert_close(large(probe), large.y_mean + large.predict_delta(probe))
    large(probe).sum().backward()
    assert probe.grad.abs().sum() > 0  # standalone checkpoint is differentiable for subsequent supervision
    with safe_open(real_path, framework="pt", device="cpu") as ck:
        assert set(ck.keys()) == set(large.state_dict()) and ck.metadata()["release"] == f.RELEASES["large"][1]

    read = lambda k: pd.read_parquet(out / (k + ".parquet"))
    pairs = read("train_pairs").set_index("sample_id")
    assert set(pairs.index) == set(rows["train"].sample_id)
    for _, run in pairs.groupby(f.IDS[:2]):
        assert set(run.index) == set(run.shuffled_target_sample_id)
        assert (run.image_id != run.shuffled_target_image_id).all()
    lat, pix, loc = read("latent_trials"), read("pixel_trials"), read("locations")
    orders = [e["order_sha256"] for e in get("real/curve.json")]
    for mode in f.TRAINED:
        history = get(f"{mode}/curve.json")
        assert [e["order_sha256"] for e in history] == orders
        assert all(e["train"]["n"] == 12 and e["val"]["n"] == 15 for e in history)
        best = min(history, key=lambda e: e["val"]["spatial_nmse"])
        receipt = summary["checkpoints"][mode]
        assert receipt["best_epoch"] == best["epoch"]
        assert receipt["train_presentations"] == 10*12
        v = lat[lat["mode"] == mode]
        assert set(v.sample_id) == set(rows["val"].sample_id)
        assert v.spatial_nmse.mean() == pytest.approx(receipt["best_val_spatial_nmse"], rel=3e-6)
        assert v.raw_mse.mean() == pytest.approx(loc[loc["mode"] == mode].raw_mse.mean())
    sampling = read("val_sampling")
    indices, examples = f._sample(rows["val"], 1, 13)
    assert summary["examples"] == rows["val"].iloc[examples].sample_id.tolist()
    assert set(sampling[sampling.pixel].sample_id) == set(rows["val"].iloc[indices].sample_id)
    assert set(pix["mode"]) == {"oracle", "real", *f.CONTROLS}
    for (sample, mode), score in captured.items():
        assert pix[(pix.sample_id == sample) & (pix["mode"] == mode)].pixel_mae.item() == pytest.approx(score)
    assert len(captured) == 6 * 5 and (out / "comparison.png").is_file()
    assert "ssim" in pix and "luma_3x3_corr" in pix and "edge_4x4_residual_cos" in pix
    for name, scores, metric in (("latent", lat, "spatial_nmse"), ("pixel", pix, "ssim")):
        runs = read(name + "_runs")
        assert runs[runs["mode"] == "real"].n.sum() == (15 if name == "latent" else 6)
        ci = read(name + "_uncertainty").query("metric == @metric and control == 'shuffled'").set_index("subject_id")
        wide = scores.pivot(index=f.IDS, columns="mode", values=metric)
        delta = wide.real - wide.shuffled
        assert ci.at["all", "real_minus_control"] == pytest.approx(delta.mean())
        for sub, d in delta.groupby(level="subject_id"):
            assert ci.at[sub, "runs"] == 2 and ci.at[sub, "real_minus_control"] == pytest.approx(d.mean())
            means = d.groupby(level="global_run_id").mean()
            assert ci.at[sub, "lower"] == pytest.approx(means.min()) and ci.at[sub, "upper"] == pytest.approx(means.max())
    # A corrupt completed mode is never accepted as a resume.
    (out / "random/curve.json").write_text("[]")
    with pytest.raises(ValueError, match="completed random fingerprint mismatch"):
        f.main(argv)


def test_gate_e_appearance_only_gradient_resume_and_eval(cohort, monkeypatch):
    import train_stage3g_appearance as g

    class ToyDecoder:
        model = torch.nn.Conv2d(4, 3, 1).requires_grad_(False)

        def decode_differentiable(self, grids):
            return F.interpolate(self.model(grids) * .1 + .25, (16, 16), mode="bilinear", align_corners=False)

        decode_raw = decode_differentiable

    decoder = ToyDecoder()
    monkeypatch.setattr(f, "_decoder", lambda device: decoder)
    path, _, parent, argv = cohort
    argv[argv.index("--epochs") + 1] = "1"
    assert f.main(argv) == 0
    monkeypatch.setattr(g, "_load_rgb", lambda rows, *_: torch.rand(
        len(rows), 3, 16, 16, generator=torch.Generator().manual_seed(5)))
    out = parent.with_name("appearance")
    app = list(argv)
    app[app.index("--out-dir") + 1] = str(out)
    app += ["--parent", str(parent), "--appearance-per-run", "1"]
    assert g.main(app) == 0
    summary = json.loads((out / "complete.json").read_text())
    assert summary["gradient_probe"]["appearance_only_bridge_grad_l2"] > 0
    assert all(p.grad is None for p in decoder.model.parameters())
    assert g.main(app) == 0
    assert g.main(app + ["--eval-only"]) == 0
    with pytest.raises(ValueError, match="differs from the training recipe"):
        g.main(app + ["--eval-only", "--seed", "7"])
    (out / "random/curve.json").write_text("[]")
    with pytest.raises(ValueError, match="completed random fingerprint mismatch"):
        g.main(app + ["--eval-only"])
