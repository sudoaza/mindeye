"""Offline tests; synthetic features exercise cache plumbing, not the scientific gate."""
import importlib.util
import json
import sys
import tempfile
import unittest
from safetensors import SafetensorError, safe_open
from safetensors.numpy import save_file
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import yaml

from mindseye.cache import atomic_path, cache_run, extract_pooled, read_shard

spec = importlib.util.spec_from_file_location("prepare", Path(__file__).resolve().parents[1]
                                             / "scripts" / "prepare_ubm_nod.py")
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


class Encoder:
    frequency = 200.
    patch_size = 100
    revision = "fixture"
    last_input = {}
    contract = {}

    def __init__(self, *, patches=4, bias=False, constant=False, **kwargs):
        self.patches, self.bias, self.constant = patches, bias, constant
        self.starts = []

    def encode(self, fif_path, starts, duration):
        self.starts.append(starts)
        x = np.zeros((len(starts), self.patches, 768), dtype=np.float32)
        if not self.constant:
            x += np.asarray(starts)[:, None, None]
        if self.bias:
            x += len(starts)
        return x, x.mean(axis=1)


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.shard = self.root / "cache" / "run.safetensors"
        self.ids = ["trial-1", "trial-2", "trial-3"]
        self.fp = {"channel_order": ["Cz", "Oz"], "fif_sha256": "input"}
        self.rows = np.arange(3 * 768, dtype=np.float32).reshape(3, 768)

    def create(self):
        return cache_run(self.shard, self.fp, self.ids, lambda: (self.rows, {}))

    def test_resume_and_row_identity(self):
        meta, reused = self.create()
        self.assertFalse(reused)
        self.assertEqual(cache_run(self.shard, self.fp, self.ids, None), (meta, True))
        array, _ = read_shard(self.shard, self.fp, self.ids)
        np.testing.assert_array_equal(array, self.rows)
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            read_shard(self.shard, {}, self.ids)
        with self.assertRaisesRegex(ValueError, "sample ID"):
            read_shard(self.shard, self.fp, list(reversed(self.ids)))

    def test_reject_duplicate_corrupt_and_modified_payload(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            cache_run(self.shard, self.fp, ["x", "x"], None)
        self.create()
        with safe_open(self.shard, framework="numpy") as archive:
            fields = {"pooled": archive.get_tensor("pooled").copy()}
            metadata = archive.metadata()
        fields["pooled"][0, 0] += 1
        save_file(fields, self.shard, metadata=metadata)
        with self.assertRaisesRegex(ValueError, "payload mismatch"):
            cache_run(self.shard, self.fp, self.ids, None)
        self.shard.write_bytes(self.shard.read_bytes()[:50])
        with self.assertRaises((ValueError, OSError, SafetensorError)):
            cache_run(self.shard, self.fp, self.ids, None)

    def test_partial_write_and_variance_gate(self):
        with self.assertRaises(OSError):
            with atomic_path(self.shard) as tmp:
                tmp.write_bytes(b"partial")
                raise OSError("interrupted")
        self.assertFalse(self.shard.exists())
        self.assertEqual(list(self.shard.parent.iterdir()), [])
        with self.assertRaisesRegex(ValueError, "variance"):
            cache_run(self.shard, self.fp, self.ids, lambda: (np.ones_like(self.rows), {}))
        self.assertFalse(self.shard.exists())

    def test_real_singleton_is_compared_to_batch(self):
        enc = Encoder()
        values, checks = extract_pooled(enc, "test.fif", [1., 2., 5.], 1., 4, 2)
        self.assertEqual(enc.starts, [[1.], [1., 2.], [5.]])
        self.assertEqual(values[:, 0].tolist(), [1., 2., 5.])
        self.assertEqual(checks["singleton_batch_max_abs"], 0.)
        for enc, reason in [(Encoder(bias=True), "disagreement"), (Encoder(patches=3), "shape")]:
            with self.assertRaisesRegex(ValueError, reason):
                extract_pooled(enc, "test.fif", [1., 2.], 1., 4, 2)

    def test_stage0_fail_blocks_manifest_and_cache(self):
        paths = {"output_root": str(self.root), "manifest": str(self.root/"all.csv"),
                 "feature_cache": str(self.root/"features"), "nod_root": str(self.root/"nod")}
        config = {"paths": paths, "ubm": {"revision": "v0.1"}, "rae": {"revision": "fixture"}}
        file = self.root/"config.yaml"
        file.write_text(yaml.safe_dump(config))
        stage0 = self.root / "0000_stage0"
        stage0.mkdir()
        (stage0 / "config.resolved.yaml").write_text(file.read_text())
        (stage0 / "preflight.json").write_text(json.dumps(
            {"passed": False, "device": "cpu", "inventory": {"nod_root": paths["nod_root"]}}))
        (stage0 / "gate.json").write_text('{"stage":0,"passed":false}')
        self.assertEqual(prepare.main(["--config", str(file)]), 1)
        gate = json.loads(next(self.root.glob("*_stage1/gate.json")).read_text())
        self.assertFalse(gate["passed"])
        self.assertIn("Stage 0", gate["reason"])
        self.assertFalse(Path(paths["feature_cache"]).exists())
        self.assertFalse(Path(paths["manifest"]).exists())
        with self.assertRaisesRegex(ValueError, "no matching"):
            prepare.require_preflight(self.root, {**config, "experiment": "mismatched"}, "cpu")

    def test_manifest_and_cache_cover_requested_runs(self):
        paths = {"output_root": str(self.root), "manifest": str(self.root/"all.csv"),
                 "feature_cache": str(self.root/"features"), "nod_root": str(self.root/"nod")}
        ubm = {"size": "base", "revision": "v0.1", "modality": "eeg", "frozen": True,
               "processor": "native", "pooling": "mean", "batch_size": 2,
               "duration_s": 1., "start_relative_to_onset_s": 0.}
        config = {"paths": paths, "ubm": ubm, "rae": {"revision": "fixture"}}
        stage0 = self.root/"stage0"
        stage0.mkdir()
        preflight = {"passed": True, "device": "cpu", "inventory": {"nod_root": paths["nod_root"]},
                     "ubm": {"revision": "fixture", "weights": {"sha256": "test"}},
                     "rae": {"revision": "fixture"}}
        resolved = {**config, "ubm": {**ubm, "revision": "fixture"}}
        for name, text in [("preflight.json", json.dumps(preflight)), ("config.resolved.yaml", yaml.safe_dump(resolved)),
                           ("model_revisions.json", '{"ubm":"fixture","rae":"fixture"}'),
                           ("gate.json", '{"stage":0,"passed":true}')]:
            (stage0 / name).write_text(text)
        output = self.root/"stage1"
        output.mkdir()
        rows = []
        for run in range(1, 4):
            fif = self.root/f"{run}.fif"
            fif.write_bytes(bytes([run]))
            for idx in range(3):
                rows.append(dict(subject_id="sub-01", global_run_id=run, sample_id=f"{run}-{idx}",
                                 fif_path=str(fif), window_duration_s=1., window_start_s=idx*2.,
                                 valid=True))
        trials = Mock()
        trials.build_manifest.return_value = pd.DataFrame(rows), {"source_sha256": {
            r["fif_path"]: prepare.sha256_file(r["fif_path"]) for r in rows}}
        with patch.dict(sys.modules, {"mindseye.datasets.trials": trials, "torch": Mock(), "universal_brain": Mock(),
                                      "mindseye.models.ubm": Mock(UBMEncoder=Encoder)}), \
             patch.object(prepare, "model_identity", return_value={"test": True}), \
             patch.object(prepare, "plot_window"), \
             patch.object(prepare, "geometry", return_value={"channel_order": ["Cz", "Oz"]}):
            for resume in [False, True]:
                gate = prepare.stage1(config, ["sub-01"], [1, 2, 3], "cpu", output)
                self.assertEqual((gate["runs"], gate["samples"]), (3, 9))
                index = json.loads((output/"index.json").read_text())
                self.assertEqual([s["reused"] for s in index["shards"]], [resume]*3)
                self.assertEqual(index["manifest_sha256"], prepare.sha256_file(paths["manifest"]))
                self.assertEqual([r["sample_id"] for r in index["rows"]], [r["sample_id"] for r in rows])
                self.assertEqual(index["rows"][-1]["row"], 2)
            with self.assertRaisesRegex(ValueError, "coverage"):
                prepare.stage1(config, ["sub-01"], [1, 2, 3, 4], "cpu", output)
