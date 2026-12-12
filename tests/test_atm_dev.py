import json

import numpy as np
import pytest
import torch

from scripts.train_atm_dev import Epochs, evaluate
from scripts.evaluate_atm_controls import score


def test_development_epochs_align_to_feature_index(tmp_path):
    arr = np.lib.format.open_memmap(
        tmp_path / "val.npy", mode="w+", dtype="float32", shape=(2, 63, 250))
    arr[0] = 1
    arr[1] = 2
    arr.flush()
    (tmp_path / "val.jsonl").write_text(
        "\n".join(json.dumps({"feature_index": i}) for i in (6, 3)) + "\n")
    ds = Epochs(tmp_path, "val")
    x, index = ds[1]
    assert index == 3 and x.shape == (63, 250) and x[0, 0] == 2
    x[0, 0] = 99
    assert ds[1][0][0, 0] == 2  # no writable alias into on-disk source
    with pytest.raises(ValueError, match="invalid val"):
        (tmp_path / "val.jsonl").write_text(json.dumps({"feature_index": 6}) + "\n")
        Epochs(tmp_path, "val")


def test_gallery_retrieval_uses_validation_images_only():
    class Identity(torch.nn.Module):
        def forward(self, eeg, subject_ids):
            assert torch.all(subject_ids == 1)
            return eeg[:, 0, :3]

    features = torch.eye(4)[:, :3]
    loader = [(torch.tensor([[[0., 0., 1.], [0., 0., 0.]],
                             [[0., 1., 0.], [0., 0., 0.]]]), torch.tensor([2, 1]))]
    result = evaluate(Identity(), loader, features, torch.device("cpu"), torch.tensor([1, 2]))
    assert result["top1"] == 1. and result["averaged_top1"] == 1.
    assert result["gallery_size"] == 2


def test_control_retrieval_detects_eeg_image_mismatch():
    gallery = torch.eye(3)
    assert score(gallery, gallery) == 1.
    assert score(gallery.roll(1, dims=0), gallery) == 0.
