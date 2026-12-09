import importlib.util
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mindseye.cache import cache_run, digest, sha256_file, write_json
from mindseye.inference import retrieval as r

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("score_ubm_retrieval", ROOT / "scripts/score_ubm_retrieval.py")
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


def test_exact_ties_distractors_and_theoretical_chance():
    bank = r.unit_rows([[1, 0], [1, 0], [0, 1], [1, 1], [-1, 0]])
    query = np.array([[2, 0], [0, 2], [1, 0]])
    positive = np.array([0, 2, 2])
    # Full pool has two exact top ties, one diagonal distractor; repeats remain queries.
    observed, _ = r.ranks(query, bank, positive, chunk=1)
    np.testing.assert_equal(observed, [1.5, 1, 4])
    np.testing.assert_equal(r.ranks(query, bank, positive, chunk=3)[0], observed)
    assert r.metrics(observed)["mrr"] == pytest.approx((2/3 + 1 + 1/4)/3)
    assert r.chance(5) == {"top1": .2, "top5": 1, "top10": 1,
                           "mrr": pytest.approx((1 + .5 + 1/3 + .25 + .2)/5)}
    assert r.ranks([[0, 0]], bank, np.array([0]))[0].item() == 3
    assert r.collapse([[0, 0], [0, 1]], [0, 1])["collapsed"]


def test_only_training_stats_intercept_and_fixed_penalty():
    x = np.array([[1, 3], [3, 3]], dtype=float)
    y = np.array([[1, 2], [5, -2]], dtype=float)
    model = r.fit_ridge(x, y)
    np.testing.assert_allclose(model["mean"], [2, 3])
    np.testing.assert_allclose(model["scale"], [1, 1])
    np.testing.assert_allclose(model["weights"], [[4/3, -4/3], [0, 0]])
    unseen = np.array([[2, 99], [200, 300]])
    np.testing.assert_allclose(r.predict(model, unseen)[0], y.mean(0))
    np.testing.assert_allclose(r.predict(model, unseen)[1], [267, -264])


def test_shuffle_is_seeded_preserves_run_histograms_minimizes_identity_matches():
    blocks = np.repeat([1, 2], 6)
    targets = np.array([0, 0, 1, 1, 2, 3, 7, 7, 7, 7, 8, 9])
    out = r.shuffled_targets(targets, blocks, 9)
    np.testing.assert_equal(out, r.shuffled_targets(targets, blocks, 9))
    for b in set(blocks):
        mask = blocks == b
        np.testing.assert_equal(sorted(out[mask]), sorted(targets[mask]))
    assert (out == targets).sum() == 2


def test_random_training_scales_and_independent_heldout_streams():
    fake = lambda split: r.random_features((100, 2), np.array([0, 1]), np.array([2, 0]), 13, split)
    np.testing.assert_equal(fake("val"), fake("val"))
    np.testing.assert_equal(fake("val")[:, 1], 1.)
    assert not np.array_equal(fake("test"), fake("train"))


def test_run_bootstrap_pairs_rows_and_weights_unequal_blocks():
    real, control = np.array([1, 2, 2, 2]), np.array([2, 1, 1, 1])
    ci = r.paired_interval(real, control, np.array([29, 30, 30, 30]), 10000, .95, 13)
    assert (ci["delta_mrr"], ci["lower"], ci["upper"]) == (-.25, -.5, .5)
    assert ci["blocks"] == [29, 30]
    same = r.paired_interval(real, real, np.array([29, 30, 30, 30]), 100, .95, 1)
    assert same["lower"] == same["upper"] == 0


def test_gate_uses_strict_thresholds_noncollapse_and_locked_split():
    diag = r.collapse([[1, 0], [1, 0]], np.array([0, 0]))
    assert diag["collapsed"] and diag["mean_pair_cosine"] == 1
    scores = {k: {"mrr": v} for k, v in zip(r.MODES, (.02, .01, .015), strict=True)}
    vs = {"real_minus_shuffled": {"delta_mrr": .01, "lower": .001}}
    call = lambda split: r.gate(split, scores, vs, {"mrr": .01}, diag, .005)
    assert not call("test")["stage2_passed"]
    diag["collapsed"] = False
    assert call("test")["stage2_passed"] and call("val")["stage2_passed"] is None
    vs["real_minus_shuffled"]["delta_mrr"] = .005
    assert not call("test")["stage2_passed"]
    vs["real_minus_shuffled"].update(delta_mrr=.1, lower=0)
    assert not call("test")["stage2_passed"]


def test_exact_row_join_and_split_rejections():
    runs = np.arange(1, 33)
    frame = pd.DataFrame(dict(sample_id=[f"s{i}" for i in runs], global_run_id=runs,
                              image_id=[f"i{i}" for i in runs], valid=True, subject_id="sub-01",
                              split=np.select([runs <= 24, runs <= 28], ["train", "val"], "test")))
    images = frame.image_id.tolist()
    samples = frame.sample_id.tolist()[::-1]
    joined, positions = cli.align(frame, samples, images)
    assert joined.sample_id.tolist() == samples and positions.tolist() == list(reversed(range(32)))
    with pytest.raises(ValueError, match="valid samples"):
        cli.align(frame, samples[:-1], images)
    with pytest.raises(ValueError, match="inventory"):
        cli.align(frame, samples, images[:-1])
    frame.loc[31, "image_id"] = "i1"
    with pytest.raises(ValueError, match="leakage"):
        cli.align(frame, samples, images)
    frame.loc[31, "image_id"] = "i32"
    frame.loc[31, "sample_id"] = "s1"
    with pytest.raises(ValueError, match="identities"):
        cli.align(frame, samples, images)


def test_provenance_rejects_unverified_bank_and_duplicate_ids():
    with pytest.raises(ValueError, match="frozen full"):
        cli.verify_bank({}, ["n00000001_1"], {})
    archive = type("FakeArchive", (), {"metadata": lambda self: {"image_ids": '["a","a"]'}})()
    with pytest.raises(ValueError, match="duplicate image_ids"):
        cli.ids(archive, "image_ids")


def test_bank_provenance_binds_revision_preprocessing_and_source_hashes(monkeypatch):
    from mindseye.generation import pooled_bank as bank, rae_backend as backend
    images, sources = ["n00000001_1"], ["a"*64]
    inv = hashlib.sha256(bank.inventory_bytes(images)).hexdigest()
    monkeypatch.setattr(bank, "NOD_INVENTORY_SHA256", inv)
    config = {"rae": {"model_id": backend.MODEL_ID, "revision": backend.MODEL_REVISION}}
    meta = dict(schema=1, model=backend.MODEL_ID, revision=backend.MODEL_REVISION,
                backend_sha256=sha256_file(backend.__file__), native_transform=backend.NATIVE_TRANSFORM,
                nod_presentation=backend.NOD_PRESENTATION, inventory_sha256=inv, candidate_count=1,
                pooling="mean over native latent H,W", mode="fresh", source_hashes_sha256=digest(sources))
    for key, bad in [(None, None), ("revision", "main"), ("native_transform", "crop"),
                     ("source_hashes_sha256", "bad"), ("mode", "verified_legacy")]:
        header = {"provenance": json.dumps(meta if key is None else {**meta, key: bad}),
                  "source_sha256": json.dumps(sources), "inventory_sha256": inv}
        if key is None:
            cli.verify_bank(header, images, config)
        else:
            with pytest.raises(ValueError):
                cli.verify_bank(header, images, config)
    with pytest.raises(ValueError, match="provenance"):
        cli.verify_bank({"inventory_sha256": inv}, images, config)


def test_lock_rejects_changed_artifacts_inputs_or_recipe_and_claims_only_once(tmp_path):
    val = tmp_path / "validation"
    val.mkdir()
    for k in ("checkpoint.safetensors", "controls.json", "predictions.parquet", "metrics.json",
              "bootstrap.json", "gate.json"):
        (val / k).write_bytes(k.encode())
    hashes, recipe = {"manifest": "s"}, {"alpha": 1}
    write_json(val / "lock.json", {"inputs": hashes, "recipe": recipe, "artifacts": cli.artifacts(val)})
    lock = cli.verify_lock(val, hashes, recipe)
    for h, cfg in [({}, recipe), (hashes, {})]:
        with pytest.raises(ValueError, match="lock mismatch"):
            cli.verify_lock(val, h, cfg)
    (val / "checkpoint.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="lock mismatch"):
        cli.verify_lock(val, hashes, recipe)
    assert json.loads((cli.claim_test(tmp_path, lock) / "claim.json").read_text())[
        "validation_lock_sha256"] == lock
    with pytest.raises(FileExistsError):
        cli.claim_test(tmp_path, lock)


def test_validation_scoring_artifacts_use_true_targets_and_keep_test_out(tmp_path):
    images = ["a", "b", "c"]
    frame = pd.DataFrame(dict(sample_id=["s1", "s2", "s3"], image_id=images,
                         subject_id="sub-01", global_run_id=[25, 26, 29], split=["val", "val", "test"]))
    vectors = np.eye(3)
    data = frame, np.arange(3), vectors, vectors, vectors, images
    model = {"random_mean": np.zeros(3), "random_std": np.ones(3)}
    for mode in r.MODES:
        for k, v in dict(mean=np.zeros(3), scale=np.ones(3), weights=vectors, intercept=np.zeros(3)).items():
            model[f"{mode}.{k}"] = v
    result = cli.score(tmp_path, "val", data, model, cli.settings(ROOT / "configs/ubm_nod.yaml"),
                       {"bank": "fixture"})
    assert result["stage2_passed"] is None
    rows = pd.read_parquet(tmp_path / "predictions.parquet")
    assert rows.sample_id.tolist() == ["s1", "s2"] and rows.real_rank.tolist() == [1, 1]
    assert rows.shuffled_rank.tolist() == [1, 1]
    report = json.loads((tmp_path / "gate.json").read_text())
    assert report["candidates"] == 3 and report["heldout_runs"] == 2 and report["queries"] == 2


def test_merged_feature_provenance_checks_content_not_just_row_count(tmp_path):
    sample = ["s1", "s2"]
    frame = pd.DataFrame(dict(sample_id=sample, global_run_id=1, window_start_s=[0., 1.]))
    values = np.repeat(np.array([[0.], [1.]], dtype=np.float32), 768, axis=1)
    prov = {"window_sha256": digest(list(zip(sample, frame.window_start_s))), "pooling": "mean",
            "duration_s": 1., "model": {"size": "base", "revision": "c1037dab736c085c169bac5eccf19ce5b40ca60e",
            "weights_sha256": "43ff00ec3aa96ea2756def8be94512de01d24df99c53ed02903253e7ef3aad83"}}
    first = tmp_path / "shards/tmp.safetensors"
    cache_run(first, prov, sample, lambda: (values, {}))
    sha = sha256_file(first)
    name = f"shards/{sha}.safetensors"
    first.rename(tmp_path / name)
    index = {"schema": 1, "bundles": ["a"*64], "manifest_path": "trials.parquet",
             "manifest_sha256": "b", "features_sha256": "c",
             "rows": [{"sample_id": s, "row": i, "shard": name, "fingerprint": digest(prov)}
                      for i, s in enumerate(sample)], "shards": [
                          {"path": name, "sha256": sha, "fingerprint": digest(prov), "provenance": prov}]}
    path = tmp_path / "index.json"
    write_json(path, index)
    hashes, config = {"manifest": "b", "features": "c"}, {"ubm": {"duration_s": 1., "size": "base"}}
    cli.verify_eeg(path, hashes, frame, values, config)
    with pytest.raises(ValueError, match="differ from original"):
        cli.verify_eeg(path, hashes, frame, values[::-1], config)
