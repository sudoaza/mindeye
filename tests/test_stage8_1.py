import numpy as np
import pytest
import torch
import torch.nn as nn

from mindseye import stage8_training as tr


def test_schedule_warms_up_and_ends_at_the_floor():
    f = [tr.lr_factor(i, 100, 0.05, 0.1) for i in range(100)]
    assert f[0] == pytest.approx(0.2) and max(f) == 1.0 and f[-1] == pytest.approx(0.1) and min(f[5:]) >= 0.1
    assert np.mean(f) > 0.5


def make():
    torch.manual_seed(3)
    groups = {"head": list(nn.Linear(4, 4).parameters()), "lora": list(nn.Linear(4, 4).parameters())}
    for p in groups["lora"]:
        p.requires_grad_(False)
    return groups, tr.PhasedOptimizer(groups, {"head": 1e-2, "lora": 1e-3}, clip=1.0, warmup_fraction=0.05, floor=0.1)


def run(groups, opt, n, generator):
    for _ in range(n):
        sum(((p - torch.randn(p.shape, generator=generator)) ** 2).sum() for g in groups.values() for p in g if p.requires_grad).backward()
        row = opt.step(measure=True)
    return row


def test_lora_enters_at_its_own_peak_and_training_resumes_exactly(tmp_path):
    groups, opt = make()
    gen = torch.Generator().manual_seed(0)
    opt.start_phase(10)
    row = run(groups, opt, 10, gen)
    assert opt.displacement()["lora"] == 0 and "lora" not in row["lr"] and row["lr"]["head"] == pytest.approx(1e-3)
    for p in groups["lora"]:
        p.requires_grad_(True)
    opt.start_phase(20)
    row = run(groups, opt, 1, gen)
    assert row["lr"]["lora"] == pytest.approx(1e-3) and row["relative_update"]["lora"] > 0
    state = lambda: {"optimizer": opt.state_dict(), "p": {k: [p.detach().clone() for p in v] for k, v in groups.items()}}  # noqa: E731
    tr.save_checkpoint(tmp_path / "last.pt", "a", gen, state())
    run(groups, opt, 5, gen)
    with pytest.raises(ValueError):
        tr.load_checkpoint(tmp_path / "last.pt", "b", gen)
    again, opt2 = make()
    gen2 = torch.Generator()
    saved = tr.load_checkpoint(tmp_path / "last.pt", "a", gen2)
    with torch.no_grad():
        for k, v in again.items():
            for p, q in zip(v, saved["p"][k]):
                p.copy_(q)
                p.requires_grad_(True)
    opt2.load_state_dict(saved["optimizer"])
    run(again, opt2, 5, gen2)
    for k in groups:
        for p, q in zip(groups[k], again[k]):
            assert torch.equal(p, q)
    assert opt2.displacement() == opt.displacement()


def test_scores_are_per_image_and_paired():
    torch.manual_seed(0)
    gallery = torch.randn(20, 16, 8)
    stim = torch.arange(20).repeat(3)
    subject, position = torch.arange(60) % 2, torch.arange(60) // 20
    zero = {"target_mean": torch.zeros(16, 8), "prediction_mean": torch.zeros(2, 16, 8)}
    good = tr.score_dino(gallery[stim] + 0.1 * torch.randn(60, 16, 8), gallery, stim, subject, tr.position_groups(position), **zero)
    bad = tr.score_dino(torch.randn(60, 16, 8), gallery, stim, subject, tr.position_groups(position), **zero)
    assert all(v.shape == (20,) for v in good.values()) and good["global_pairwise"].mean() > 0.99
    assert {"position_0/global_pairwise_deployable", "position_1/global_pairwise_deployable", "position_2-3/global_pairwise_deployable"} <= set(good)
    assert "position_4-7/global_pairwise_deployable" not in good
    r = tr.paired(good, bad)["global_pairwise_deployable"]
    assert r["low"] > 0.2 and r["images"] == 20
    partial = tr.score_dino(gallery[:5], gallery, torch.arange(5), subject[:5], tr.position_groups(position[:5]), **zero)
    assert torch.isfinite(partial["global_cosine"]).sum() == 5 and tr.summarize(partial)["global_cosine"]["images"] == 5
