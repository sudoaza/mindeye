"""No downloads, checkpoint loading, or real encodes."""
import hashlib
import json
from pathlib import Path

import pytest
import torch
from PIL import Image
from safetensors import safe_open

from mindseye.generation import pooled_bank as pb


class Encoder:
    model_id, revision, device = pb.MODEL_ID, pb.MODEL_REVISION, "cpu"

    def __init__(self):
        self.calls = []

    def extract_rae_latent(self, images):
        self.calls.append(len(images))
        g = torch.ones((len(images), 768))
        g[:, 0] = torch.tensor([im.getpixel((0, 0))[0] for im in images])
        return {"global": g, "unit": g / g.norm(dim=1, keepdim=True)}


def test_full_release_inventory():
    data = (Path(__file__).resolve().parents[1] / "configs/nod_imagenet_candidates.txt").read_bytes()
    ids = data.decode().splitlines()
    assert len(ids) == 67000 and pb.inventory_bytes(ids) == data
    pb.check_release(data)
    with pytest.raises(ValueError, match="full ds005811"):
        pb.check_release(pb.inventory_bytes(ids[:4000]))


@pytest.fixture
def fixture(tmp_path):
    ids = [f"n12345678_{i}" for i in range(1, 4)]
    for i, ident in enumerate(ids):
        Image.new("RGB", (5, 4), (i * 30, i * 30, i * 30)).save(tmp_path / f"{ident}.JPEG")
    table = tmp_path / "class_info.tsv"
    table.write_text("image_id\timage_path\n" + "".join(
        f"{i}\t../ImageNet/{i}.JPEG\n" for i in reversed(ids + ids)))
    assert pb.declared_ids(table) == ids
    return ids, Encoder(), tmp_path / "out.safetensors"


def test_roundtrip_order_sources_freeze_and_missing(fixture, tmp_path):
    ids, encoder, output = fixture
    result = pb.prepare_bank(ids, tmp_path, output, encoder, batch_size=2)
    assert encoder.calls == [2, 1] and result["mode"] == "fresh"
    assert pb.sha256_file(output) == result["bank_sha256"]
    with safe_open(output, framework="pt") as archive:
        assert set(archive.keys()) == {"global", "unit"}
        header = archive.metadata()
        g, u = (archive.get_tensor(k) for k in pb.FIELDS)
        assert g.dtype == u.dtype == torch.float32
        assert g.shape == (3, 768) and g[:, 0].tolist() == [0, 30, 60]
        torch.testing.assert_close(u, g / g.norm(dim=1, keepdim=True))
        assert json.loads(header["image_ids"]) == ids
        assert json.loads(header["source_sha256"]) == [
            pb.sha256_file(tmp_path / f"{i}.JPEG") for i in ids]
        assert header["inventory_sha256"] == hashlib.sha256(pb.inventory_bytes(ids)).hexdigest()
        assert json.loads(header["provenance"])["revision"] == pb.MODEL_REVISION
    with pytest.raises(FileExistsError):
        pb.prepare_bank(ids, tmp_path, output, encoder)
    (tmp_path / f"{ids[1]}.JPEG").unlink()
    with pytest.raises(FileNotFoundError, match="missing 1/3"):
        pb.prepare_bank(ids, tmp_path, tmp_path / "missing.safetensors", encoder)
    assert encoder.calls == [2, 1]


@pytest.mark.parametrize("fault", [None, "coverage", "transform", "revision", "source", "values",
                                   "dtype", "malformed"])
def test_mounted_bank_fresh_verification_or_rebuild(fixture, tmp_path, fault):
    ids, encoder, out = fixture
    sources, g, u = {}, {}, {}
    for ident in ids:
        image, digest = pb.read_stimulus(tmp_path / f"{ident}.JPEG")
        v = encoder.extract_rae_latent([image])
        g[ident], u[ident] = v["global"][0], v["unit"][0]
        sources[ident] = {"sha256": digest}
    legacy = dict(model=encoder.model_id, revision=encoder.revision,
                  image_id_to_rae_global=g, image_id_to_rae_unit=u, provenance=dict(
                      sources=sources, native_transform=pb.NATIVE_TRANSFORM,
                      nod_presentation=pb.NOD_PRESENTATION))
    if fault == "coverage":
        del g[ids[-1]]
    elif fault == "revision":
        legacy["revision"] = "main"
    elif fault == "transform":
        legacy["provenance"]["native_transform"] = "old"
    elif fault == "source":
        sources[ids[0]]["sha256"] = "0" * 64
    elif fault == "values":
        g[ids[1]] *= 2
    elif fault == "dtype":
        g[ids[-1]] = g[ids[-1]].half()
    path = tmp_path / "mounted.pt"
    torch.save(legacy, path)
    if fault == "malformed":
        path.write_bytes(b"bad archive")
    initial = pb.sha256_file(path)
    encoder.calls.clear()
    report = pb.prepare_bank(ids, tmp_path, out, encoder, legacy_bank=path)
    assert pb.sha256_file(path) == initial
    if fault is None:
        assert encoder.calls == [1] * len(ids)
        assert report["mode"] == "verified_legacy" and report["fresh_sample_ids"] == ids
        assert report["legacy_sha256"] == initial
    else:
        assert encoder.calls[-1] == len(ids)
        assert report["mode"] == "fresh" and report["legacy_rejection"]
    with safe_open(out, framework="pt") as f:
        assert f.get_tensor("global")[:, 0].tolist() == [0, 30, 60]


def test_bad_fresh_target_never_published(fixture, tmp_path):
    ids, encoder, output = fixture
    encoder.extract_rae_latent = lambda images: {k: torch.zeros(len(images), 768) for k in pb.FIELDS}
    with pytest.raises(ValueError, match="normalize global"):
        pb.prepare_bank(ids, tmp_path, output, encoder)
    assert not output.exists()
