"""Small deterministic mock archives; no FIF reads, model loading or GPU execution."""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ubm_stage2_eeg as cli
from mindseye import portable_eeg as pe
from mindseye.cache import cache_run, digest, sha256_file, write_json


class PortableTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.zero = self.root / "stage0"
        self.zero.mkdir()
        self.nod = self.root / "old-machine/nod"
        self.nod.mkdir(parents=True)
        self.model = {"weights_sha256": "weights", "revision": "fixture"}
        write_json(self.zero / "preflight.json", {"passed": True, "inventory": {"nod_root": str(self.nod)},
                   "ubm": {"revision": "fixture", "weights": {"sha256": "weights"}}, "rae": {"revision": "rae"}})
        write_json(self.zero / "gate.json", {"passed": True, "stage": 0})
        write_json(self.zero / "model_revisions.json", {"ubm": "fixture", "rae": "rae"})
        write_json(self.zero / "config.resolved.yaml", {"ubm": {}, "paths": {}})
        one = self.root / "old-machine/stage1"
        self.make_run(one, self.nod, 1, "cpu")
        records = {f"{d}/{n}": sha256_file(p / n) for d, p, names in
                   (("stage0", self.zero, pe.STAGE0), ("stage1", one, pe.STAGE1)) for n in names}
        for name, value in (("BASE_RECORDS_SHA", digest(records)),
                            ("GATE_SHA", (sha256_file(self.zero / "gate.json"), sha256_file(one / "gate.json")))):
            p = patch.object(pe, name, value)
            p.start()
            self.addCleanup(p.stop)
        old_gate = (one / "gate.json").read_bytes()
        dest = self.root / "transfer"
        pe.package(dest, self.zero, one, one / "features")
        self.assertEqual(old_gate, (one / "gate.json").read_bytes())
        self.assertEqual(old_gate, (dest / "stage1/gate.json").read_bytes())
        shutil.rmtree(self.root / "old-machine")
        dest.rename(self.root / "pod")
        self.base = pe.verify(self.root / "pod")
        self.remote = self.root / "mounted-nod"
        self.remote.mkdir()
        self.run_dir = self.root / "extension"
        ref = self.base.index["shards"][0]
        self.report = {"passed": True, "baseline": self.base.identity, "device": "cuda:0", "cpu_device": "cpu",
                       "geometry_sha256": "positions", "fif_sha256": "fif1", "sample_ids": ["1-a", "1-b"],
                       "shard_sha256": ref["sha256"], "rtol": pe.RTOL, "atol": pe.ATOL,
                       "max_abs": 0., "model": self.model}

    def make_run(self, one, nod, run, device, *, image=None):
        one.mkdir(parents=True, exist_ok=True)
        ids = [f"{run}-a", f"{run}-b"]
        fif = str(nod / f"{run}.fif")
        frame = pd.DataFrame({"sample_id": ids, "subject_id": "sub-01", "global_run_id": run,
                  "image_id": [image or f"a{run}", f"b{run}"], "stimulus_path": str(nod / "img.jpeg"),
                  "split": "train" if run <= 24 else ("val" if run <= 28 else "test"), "valid": True,
                  "trial_index": [0, 1], "fif_path": fif, "window_start_s": [1., 2.]})
        frame.to_parquet(one / "trials.parquet", index=False)
        sha = sha256_file(one / "trials.parquet")
        prov = {"device": device, "model": self.model, "fif_sha256": f"fif{run}", "geometry_sha256": "positions",
                "window_sha256": digest(list(zip(ids, frame.window_start_s)))}
        path = one / "features/test.safetensors"
        values = np.repeat(np.array([[run], [-run]], dtype=np.float32), 768, axis=1)
        meta, _ = cache_run(path, prov, ids, lambda: (values, {}))
        shard = {**meta, "path": str(path), "sha256": sha256_file(path), "fingerprint": digest(prov)}
        rows = [{"sample_id": sid, "shard": str(path), "row": i, "fingerprint": digest(prov)}
                for i, sid in enumerate(ids)]
        write_json(one / "index.json", {"manifest_path": str(one / "trials.parquet"), "manifest_sha256": sha,
                                        "shards": [shard], "rows": rows[::-1]})
        gate = {"passed": True, "stage": 1, "samples": len(ids), "runs": 1, "requested_runs": [run],
                "device": device, "preflight_sha256": sha256_file(self.zero / "preflight.json"),
                "index_sha256": sha256_file(one / "index.json"), "manifest_sha256": sha}
        write_json(one / "gate.json", gate)
        write_json(one / "alignment_audit.json", {"source_sha256": {fif: f"fif{run}", str(nod / "epochs"): "epo"},
                   "runs": [{"subject_id": "sub-01", "global_run_id": run, "n_trials": 2, "identity_sources": ["epochs"]}]})
        write_json(one / "data_manifest_hash.json", {"sha256": sha, "rows": 2, "valid_rows": 2})
        for name in ("model_revisions.json", "config.resolved.yaml"):
            shutil.copyfile(self.zero / name, one / name)
        return gate

    def extension(self, run=25, image=None, fixture=None):
        work = self.root / f"src-{run}"
        self.make_run(work, self.remote, run, "cuda:0", image=image)
        dest = self.run_dir / f"run-{run:02}"
        pe.package(dest, self.zero, work, work / "features", prior=[self.base],
                   fixture=fixture or self.report, nod_root=self.remote)
        return pe.verify(dest, self.base)

    def test_relocation_and_import(self):
        dest = self.root / "second"
        self.assertEqual(cli.main(["import", "--baseline", str(self.base.root), "--output", str(dest)]),
                         {"baseline": self.base.identity})
        self.assertFalse(Path(pe.verify(dest).frame.fif_path.iloc[0]).is_absolute())
        with self.assertRaises(FileExistsError):
            cli.main(["import", "--baseline", str(self.base.root), "--output", str(dest)])
        (dest / pe.verify(dest).index["shards"][0]["path"]).write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "hashes"):
            pe.verify(dest)

    def test_merge_retains_aligned_rows_and_device(self):
        ext = self.extension()
        out = self.root / "merged"
        with self.assertRaisesRegex(ValueError, "coverage"):
            pe.merge(out, [self.base, ext])
        pe.merge(out, [ext, self.base], required_runs=[1, 25])
        ids = pd.read_parquet(out / "trials.parquet").sample_id.tolist()
        with safe_open(out / "features.safetensors", framework="numpy") as f:
            self.assertEqual(cli.json.loads(f.metadata()["sample_ids"]), ids)
            self.assertEqual(f.get_tensor("pooled")[:, 0].tolist(), [1., -1., 25., -25.])
            self.assertEqual(f.get_tensor("pooled").dtype, np.float32)
        index = pe.load(out / "index.json")
        self.assertEqual({s["provenance"]["device"] for s in index["shards"]}, {"cpu", "cuda:0"})
        self.assertEqual([r["sample_id"] for r in index["rows"]], ids)
        for s in index["shards"]:
            pe.check_file(out / s["path"], s["sha256"])
        with self.assertRaisesRegex(ValueError, "overlapping"):
            pe.combined([ext, ext])

    def test_reject_leakage_and_false_fixture_before_publication(self):
        with self.assertRaisesRegex(ValueError, "shared across splits"):
            self.extension(image="a1")
        with self.assertRaisesRegex(ValueError, "fixture"):
            self.extension(run=26, fixture={**self.report, "sample_ids": ["wrong"]})
        self.assertEqual(list(self.run_dir.iterdir()), [])

    def test_missing_run_only_and_resume(self):
        actual = []
        def extract(config, subjects, runs, device, work, preflight, checked_encoder):
            actual.extend(runs)
            if 26 in runs:
                raise RuntimeError("injected interruption")
            return self.make_run(work, self.remote, runs[0], device)
        with patch.dict(sys.modules, {"universal_brain": Mock()}), \
             patch.object(cli, "cuda_fixture", return_value=(Mock(revision="fixture"), self.report)) as fixture, \
             patch.object(cli.extraction, "extract_runs", side_effect=extract):
            with self.assertRaisesRegex(RuntimeError, "interruption"):
                cli.extract_missing(self.base, self.run_dir, self.remote, [1, 25, 26], "cuda")
            self.assertEqual(actual, [25, 26])
            result = cli.extract_missing(self.base, self.run_dir, self.remote, [1, 25], "cuda")
            self.assertEqual(result["extracted"], [])
            fixture.assert_called_once()
        self.assertEqual(sorted(p.name for p in self.run_dir.iterdir()), ["run-25"])

    def test_agreement_bounds_and_dtype(self):
        cpu = np.zeros((4, 768), dtype=np.float32)
        self.assertLess(cli.agreement(cpu, cpu + 1e-6)["max_abs"], pe.ATOL)
        for wrong in (cpu + .01, cpu.astype("float16"), cpu[:1], cpu + np.nan):
            with self.assertRaisesRegex(ValueError, "disagree"):
                cli.agreement(cpu, wrong)

    def test_fixture_checks_geometry_model_device_and_matched_rows(self):
        import torch  # Device descriptors only; encode and all CUDA methods are mocked.
        fake_torch = Mock(device=torch.device)
        gpu = torch.device("cuda:0")
        fake_torch.cuda.is_available.return_value = True
        fake_torch.cuda.get_device_name.return_value = "mock"
        geo = {"channel_order": ["Cz"], "positions_mni_m": [[.03, .01, .02]]}
        file = self.remote / "1.fif"
        file.write_bytes(b"fixture")
        prov = self.base.index["shards"][0]["provenance"]
        prov.update(geometry_sha256=digest(geo), channel_order=["Cz"], fif_sha256=sha256_file(file),
                    duration_s=1., cache_code_sha256=sha256_file(cli.inspect.getfile(cli.extraction.extract_pooled)))
        encoder = Mock(contract={"revision": "fixture"})
        encoder.encoder.parameters.return_value = [SimpleNamespace(device=gpu)]
        pooled = Mock()
        pooled.detach.return_value.cpu.return_value.numpy.return_value = np.stack(
            [self.base.features[sid] for sid in ["1-a", "1-b"]])
        encoder.encode.return_value = (None, pooled)
        with patch.dict(sys.modules, {"torch": fake_torch, "mindseye.models.ubm": Mock(UBMEncoder=lambda **_: encoder)}), \
             patch.object(cli.extraction, "model_identity", return_value=self.model) as identity, \
             patch.object(cli.extraction, "geometry", return_value=geo) as geometry:
            _, result = cli.cuda_fixture(self.base, self.remote, "cuda:0")
            self.assertEqual(result["sample_ids"], ["1-a", "1-b"])
            identity.assert_called_once_with(encoder, "weights", {}, reference_model=self.model)
            encoder.encode.assert_called_once_with(file, [1., 2.], 1.)
            encoder.encoder.parameters.return_value = [SimpleNamespace(device=torch.device("cpu"))]
            with self.assertRaisesRegex(ValueError, "parameters"):
                cli.cuda_fixture(self.base, self.remote, "cuda:0")
            geometry.return_value = {**geo, "channel_order": ["wrong"]}
            with self.assertRaisesRegex(ValueError, "geometry"):
                cli.cuda_fixture(self.base, self.remote, "cuda:0")
