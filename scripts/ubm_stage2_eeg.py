"""Transport the closed CPU baseline and extend only its missing sub-01 runs on CUDA."""
import argparse
import inspect
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import prepare_ubm_nod as extraction
from mindseye.cache import digest, sha256_file, write_json
from mindseye.portable_eeg import ATOL, MIN_COS, RTOL, check_file, combined, load, merge, new_directory, package, verify

ZERO = ROOT / "outputs/ubm/20261209T172231807955Z_40617ea4_stage0"
ONE = ROOT / "outputs/ubm/20261209T172547281005Z_40617ea4_stage1"


def agreement(cpu, cuda):
    if (cpu.shape != cuda.shape or cpu.dtype != np.float32 or cuda.dtype != np.float32
            or not np.isfinite(cuda).all() or not np.allclose(cuda, cpu, rtol=RTOL, atol=ATOL)):
        raise ValueError("matched CPU/CUDA pooled features disagree")
    cpu_norm = np.linalg.norm(cpu, axis=1)
    cuda_norm = np.linalg.norm(cuda, axis=1)
    active = cpu_norm > 1e-8
    min_cos = 1.0
    if active.any():
        if (cuda_norm[active] <= 1e-8).any():
            raise ValueError("matched CPU/CUDA pooled features disagree")
        cos = np.sum(cpu[active] * cuda[active], axis=1) / (cpu_norm[active] * cuda_norm[active])
        min_cos = float(np.min(cos))
        if min_cos < MIN_COS:
            raise ValueError("matched CPU/CUDA pooled features disagree")
    return {"rtol": RTOL, "atol": ATOL, "min_cos": min_cos, "max_abs": float(np.max(np.abs(cuda - cpu)))}


def cuda_fixture(base, nod_root, device):
    import torch
    from mindseye.models.ubm import UBMEncoder
    requested = torch.device(device)
    if requested.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("matched fixture requires an actual CUDA device")
    if requested.index is None:
        requested = torch.device("cuda", torch.cuda.current_device())
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    preflight = load(base.root / "stage0/preflight.json")["ubm"]
    config = yaml.safe_load((base.root / "stage0/config.resolved.yaml").read_text())
    shard = base.index["shards"][0]
    prov = shard["provenance"]
    rows = sorted((r for r in base.index["rows"] if r["shard"] == shard["path"]), key=lambda r: r["row"])
    ids = [r["sample_id"] for r in rows[:4]]
    group = base.frame.set_index("sample_id").loc[ids]
    fif = nod_root / group.fif_path.iloc[0]
    check_file(fif, prov["fif_sha256"])
    geo = extraction.geometry(fif)
    if digest(geo) != prov["geometry_sha256"] or geo["channel_order"] != prov["channel_order"]:
        raise ValueError("matched fixture geometry/channel order differs from CPU baseline")
    encoder = UBMEncoder(size="base", revision=preflight["revision"], compute_device=requested)
    # Match singleton/batch kernels bit-for-bit on CUDA (avoid B=1 GEMV vs B=4 GEMM drift).
    encoder.encoder.max_batch_size = 1
    encoder.encoder.progress = False
    if {p.device for p in encoder.encoder.parameters()} != {requested}:
        raise ValueError("encoder parameters are not on the requested CUDA device")
    if any(preflight.get(k) != v for k, v in encoder.contract.items()):
        raise ValueError("loaded CUDA UBM contract differs from CPU preflight")
    model = extraction.model_identity(encoder, preflight["weights"]["sha256"], config["ubm"],
                                      reference_model=prov["model"])
    check_file(inspect.getfile(extraction.extract_pooled), prov["cache_code_sha256"])
    _, pooled = encoder.encode(fif, group.window_start_s.tolist(), prov["duration_s"])
    metrics = agreement(np.stack([base.features[sid] for sid in ids]), pooled.detach().cpu().numpy())
    return encoder, {"passed": True, "baseline": base.identity, "device": str(requested),
                     "gpu": torch.cuda.get_device_name(requested), "cpu_device": prov["device"],
                     "sample_ids": ids, "shard_sha256": shard["sha256"], "fif_sha256": prov["fif_sha256"],
                     "geometry_sha256": prov["geometry_sha256"], "model": model, **metrics}


def packs_at(base, run_dir):
    packs = [base]
    if run_dir is not None:
        for path in sorted(run_dir.glob("run-*")):
            pack = verify(path, base)
            packs.append(pack)
    combined(packs)
    return packs


def extract_missing(base, run_dir, nod_root, runs, device):
    packs = packs_at(base, run_dir)
    covered = set(combined(packs).global_run_id)
    missing = sorted(set(runs) - covered)
    if not set(runs) <= set(range(1, 33)):
        raise ValueError("expected sub-01 global runs 1..32")
    if not missing:
        return {"extracted": [], "covered": sorted(covered)}
    from universal_brain import load_processor
    zero = base.root / "stage0"
    config = yaml.safe_load((zero / "config.resolved.yaml").read_text())
    nod_root = nod_root.resolve(strict=True)
    encoder, report = cuda_fixture(base, nod_root, device)
    run_dir.mkdir(parents=True, exist_ok=True)
    for run in missing:
        # No partially published index: only a complete, verified run becomes resumable.
        with tempfile.TemporaryDirectory(dir=run_dir) as tmp:
            work = Path(tmp)
            config["paths"] = {**config["paths"], "nod_root": str(nod_root), "output_root": str(work),
                               "manifest": str(work / "live/trials.parquet"), "feature_cache": str(work / "features")}
            encoder.processor = load_processor("base", device="eeg", revision=encoder.revision)
            gate = extraction.extract_runs(config, ["sub-01"], [run], report["device"], work,
                                            zero / "preflight.json", checked_encoder=encoder)
            gate.update(subjects=["sub-01"], requested_runs=[run], device=report["device"])
            write_json(work / "gate.json", gate)
            dest = run_dir / f"run-{run:02}"
            package(dest, zero, work, work / "features", prior=packs, fixture=report, nod_root=nod_root)
            packs.append(verify(dest, base))
    return {"extracted": missing, "covered": sorted(covered | set(missing))}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    exp = sub.add_parser("export", help="copy the hash-pinned, closed Stage 0/1 evidence")
    exp.add_argument("--stage0", type=Path, default=ZERO)
    exp.add_argument("--stage1", type=Path, default=ONE)
    exp.add_argument("--shard-dir", type=Path, default=ROOT / "data/processed/ubm/features")
    exp.add_argument("--output", type=Path, required=True)
    for cmd in ("import", "verify", "fixture", "extract-missing", "merge"):
        s = sub.add_parser(cmd)
        s.add_argument("--baseline", type=Path, required=True)
        if cmd in ("import", "fixture", "merge"):
            s.add_argument("--output", type=Path, required=True)
        if cmd in ("fixture", "extract-missing"):
            s.add_argument("--nod-root", type=Path, required=True)
            s.add_argument("--device", default="cuda")
        if cmd in ("extract-missing", "merge", "verify"):
            s.add_argument("--run-dir", type=Path, required=cmd != "verify")
        if cmd == "extract-missing":
            s.add_argument("--runs", type=extraction.run_numbers, default=list(range(1, 33)))
    a = p.parse_args(argv)
    if a.command == "export":
        package(a.output, a.stage0, a.stage1, a.shard_dir)
        return {"baseline": sha256_file(a.output / "bundle.json")}
    base = verify(a.baseline)
    if a.command == "import":
        if a.output.resolve().is_relative_to(base.root.resolve()):
            raise ValueError("import destination must be outside the source bundle")
        with new_directory(a.output) as root:
            shutil.copytree(base.root, root, dirs_exist_ok=True)
            verify(root)
        return {"baseline": base.identity}
    if a.command == "fixture":
        with new_directory(a.output) as root:
            _, report = cuda_fixture(base, a.nod_root, a.device)
            write_json(root / "fixture.json", report)
        return report
    if a.command == "extract-missing":
        return extract_missing(base, a.run_dir, a.nod_root, a.runs, a.device)
    packs = packs_at(base, a.run_dir)
    if a.command == "merge":
        merge(a.output, packs)
    frame = combined(packs)
    return {"baseline": base.identity, "valid_rows": int(frame.valid.sum()),
            "runs": sorted(map(int, frame.global_run_id.unique()))}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
