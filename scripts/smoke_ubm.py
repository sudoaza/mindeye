#!/usr/bin/env python3
"""Stage 0: verify release boundary, native EEG inference, and true-image RAE oracle."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
import hashlib
import json
from importlib import metadata
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
import traceback

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

BASE_SHA = "c1037dab736c085c169bac5eccf19ce5b40ca60e"
RAE_SHA = "eb1744fb3fc4269bb37a804a1afeed1194bc105c"
RAE_ID = "nyu-visionx/RAE-dinov2-wReg-base-ViTXL-n08"
NEUROAI = "https://github.com/facebookresearch/neuroai/blob/d275466cd2b5eba2bd4b874e0bcd2b9707d53538/"

# Point-in-time human-reviewed compatibility decisions, not a claim about every release.
AUDIT = {
    "reviewed_utc": "2026-12-09", "required": "measured NOD EEG -> decoder-native RAE grid [768,16,16]",
    "scope": "Pinned UBM source, Base v0.1 config and full weight-key index; HF public model search "
             "'universal-brain' (9 results), author=facebook search=brain (4); official NeuralBench "
             "v0.5.0 Track 1 guide, task and pretrained-weight catalog; selected related releases below.",
    "official_ubm_sizes": ["xtiny", "tiny", "small", "base"],
    "source": "https://github.com/facebookresearch/universal-brain/tree/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed",
    "base_card": f"https://huggingface.co/facebook/universal-brain-base/tree/{BASE_SHA}",
    "base_license": "CC BY-NC 4.0 weights; MIT code",
    "base_files": [".gitattributes", "README.md", "config.json", "model.safetensors"],
    "training_target": "1024-D DINOv2-Large visual features in a 20-Hz multimodal stream, not a Base patch grid",
    "other_assets": {
        NEUROAI + "neuralbench-repo/neuralbench/tasks/eeg/image/config.yaml":
            "v0.5.0 default is NOD, DINOv2 Large layer 0.6667 mean-token 1024-D retrieval; "
            "neither an independent zero-shot NOD result nor a decoder grid.",
        NEUROAI + "docs/neuralbench/tutorials/07_biosignal_challenge_2026/plot_track1_eeg_to_image.py":
            "THINGS-EEG2 override; contest scorer uses DINOv2-Giant 1536-D retrieval; baseline training recipe.",
        NEUROAI + "neuralbench-repo/neuralbench/pretrained_weights/README.md":
            "Backbone weights catalog; no UBM-to-RAE head.",
        "https://ai.meta.com/blog/brain-ai-image-decoding-meg-magnetoencephalography/":
            "Meta visual reconstruction model trained on THINGS MEG, not scalp EEG or UBM outputs.",
        "https://huggingface.co/facebook/tribev2/tree/f894e783020944dcd96e5568550afe2aa9743f9f":
            "Released predictor (CC BY-NC 4.0) maps stimuli to cortical fMRI: opposite direction.",
        "https://huggingface.co/epfl-neuroai/encoder-things-eeg2/tree/22cd0c52f0ba461df42ae6f56688a032ca17545d":
            "Released image -> 63-channel EEG encoding model (Apache-2.0); opposite direction.",
        "https://huggingface.co/vioJaSong/brain2img-reve-alljoined/tree/4cb20c81378cc44404fe6ee21ebcaa732f1b1832":
            "Released REVE-Large + DoRA gallery retrieval readout, Apache-2.0; not UBM inputs or spatial output.",
        "https://huggingface.co/datasets/LidongYang/EEG_Image_decode/tree/31765d2ee6b225a0daa105f0351516c2b56d7dbc/fintune_ckpts":
            "Authors' subject-specific THINGS-EEG ATMS/CLIP diffusion priors, not a UBM predictor "
            "or RAE grid; low-level reconstruction uses a separately trained VAE-latent path.",
        "https://huggingface.co/RomanBeliy/universal-brain-encoder/tree/47a12495920120d399d4c661e4518cc3a37b2854":
            "NSD/LAION archives; no documented UBM EEG spatial readout. Other UBM search hits were precision conversions.",
    },
    "compatible_spatial_predictor_found": False,
    "decision": "No compatible released predictor identified in reviewed sources; do not train at Stage 0.",
    "rae_license": "Checkpoint card says '[More Information Needed]'; no rights inferred.",
}


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def verify_weights(repo, revision, filename, expected_sha):
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    path = hf_hub_download(repo, filename, revision=revision)
    digest = sha256(path)
    if digest != expected_sha:
        raise ValueError(f"Unreviewed weights for {repo}: {digest}")
    with safe_open(path, framework="pt", device="cpu") as f:
        keys = f.keys()  # tensor metadata only; no unsafe pickle or secondary model load
    groups = Counter(k.split(".")[0] for k in keys)
    if repo.startswith("facebook/universal-brain") and set(groups) != {"encoder", "tokenizers", "register_tokens"}:
        raise ValueError(f"Unreviewed UBM weight namespaces: {groups}")
    return {"sha256": digest, "bytes": Path(path).stat().st_size, "key_count": len(keys),
            "namespaces": dict(groups), "keys_sha256": hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest()}


def verify_rae_parameters(model, checkpoint):
    """Diffusers may warn and randomly initialize missing keys *without raising*."""
    from safetensors import safe_open
    import torch

    # Newer Diffusers reconstructs decoder.decoder_pos_embed as a nonpersistent
    # buffer. It still participates in inference: compare it, don't skip it.
    state = {**dict(model.named_buffers()), **model.state_dict()}
    mapped = set()
    aliases = {".attention.attention.query.": ".attention.q_proj.",
               ".attention.attention.key.": ".attention.k_proj.",
               ".attention.attention.value.": ".attention.v_proj.",
               ".attention.output.dense.": ".attention.o_proj."}
    renamed = 0
    with safe_open(checkpoint, framework="pt", device="cpu") as f:
        for key in f.keys():
            name = key
            if name not in state:
                for old, new in aliases.items():
                    name = name.replace(old, new)
                renamed += int(name != key)
            if name in mapped or name not in state:
                raise ValueError(f"Missing/ambiguous released RAE tensor: {key}")
            value = state[name].detach().cpu()
            if not torch.equal(f.get_tensor(key).to(value.dtype), value):
                raise ValueError(f"Loaded RAE tensor does not match released weights: {key} -> {name}")
            mapped.add(name)
    missing = set(dict(model.named_parameters())) - mapped
    if missing:
        raise ValueError(f"Random/unreleased RAE parameters: {sorted(missing)[:3]}")
    return {"verified_checkpoint_tensors": len(mapped), "renamed_checkpoint_tensors": renamed}


def ubm_smoke(cfg, device, fifs):
    from mindseye.models.ubm import SOURCE_REVISION, UBMEncoder
    import torch

    if (cfg["size"] != "base" or cfg.get("source_revision", SOURCE_REVISION) != SOURCE_REVISION
            or cfg["modality"] != "eeg" or not cfg["frozen"] or cfg["processor"] != "native"
            or cfg["pooling"] != "mean"):
        raise ValueError("This preflight reviews only the frozen native Base EEG pipeline")
    encoder = UBMEncoder(cfg["size"], cfg["revision"], device)
    if encoder.revision != BASE_SHA:
        raise ValueError(f"Review changed Base release {encoder.revision} before proceeding")
    weights = verify_weights(encoder.contract["repo"], encoder.revision, "model.safetensors",
                             "43ff00ec3aa96ea2756def8be94512de01d24df99c53ed02903253e7ef3aad83")
    if not fifs:
        raise FileNotFoundError("No continuous NOD *_eeg_clean.fif for native API smoke")
    starts = [1., 2.]  # no labels; this is a processor check, not a trial pairing
    single, _ = encoder.encode(fifs[0], starts[:1], cfg["duration_s"])
    batch, pooled = encoder.encode(fifs[0], starts, cfg["duration_s"])
    torch.testing.assert_close(single[0], batch[0], rtol=1e-4, atol=1e-4)
    if torch.equal(pooled[0], pooled[1]):
        raise ValueError("Identical neural features across distinct EEG windows")
    return {**encoder.contract, **encoder.last_input, "weights": weights, "fif_path": str(fifs[0]),
            "fif_sha256": sha256(fifs[0]), "starts_s": starts, "pooled_shape": list(pooled.shape),
            "batch_single_max_abs_error": (single[0]-batch[0]).abs().max().item()}


def oracle(cfg, device, paths, output, bank_path=None):
    from huggingface_hub import hf_hub_download
    import numpy as np
    from PIL import Image
    import torch
    from mindseye.generation.rae_backend import RaeDecoderBackend, verify_bank_sample

    if not paths:
        raise FileNotFoundError("No real NOD stimulus images for oracle")
    model = cfg["model_id"]
    revision = Path(hf_hub_download(model, "config.json", revision=cfg["revision"])).parent.name
    if model != RAE_ID or revision != RAE_SHA or not cfg["frozen"]:
        raise ValueError(f"Review RAE release {model}@{revision} before proceeding")
    weights = verify_weights(model, revision, "diffusion_pytorch_model.safetensors",
                             "db72140f02a4661359a48ae7b497c84132ef6bb2be301e7cf57cf31721970b8c")
    backend = RaeDecoderBackend(model_id=model, device=device, revision=revision)
    inputs = []
    for path in paths:
        with Image.open(path) as im:
            inputs.append(im.convert("RGB"))
    with torch.inference_mode():
        backend.load()
        verified = verify_rae_parameters(backend.model, hf_hub_download(
            model, "diffusion_pytorch_model.safetensors", revision=revision))
        first = backend.extract_rae_latent(inputs[0])["tokens"]
        # NOD distributes square JPEGs. Exercise mixed source sizes explicitly
        # without treating a resized fixture as another real trial.
        probe_size = (inputs[0].width + 7, inputs[0].height + 3)
        altered = inputs[0].resize(probe_size, Image.Resampling.BICUBIC)
        mixed = backend.extract_rae_latent([inputs[0], altered])["tokens"]
        torch.testing.assert_close(mixed[:1], first, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(mixed[1:], backend.extract_rae_latent(altered)["tokens"],
                                   atol=1e-4, rtol=1e-4)
        latents = backend.extract_rae_latent(inputs)
        grids = latents["tokens"]
        bank_sample = None
        if bank_path is not None and bank_path.is_file():
            bank_sample = verify_bank_sample(bank_path, backend, paths, [sha256(p) for p in paths], latents)
        if tuple(grids.shape) != (len(inputs), *cfg["latent_shape"]) or not torch.isfinite(grids).all():
            raise ValueError(f"Invalid native RAE latent shape/values: {grids.shape}")
        torch.testing.assert_close(first[0], grids[0], atol=1e-4, rtol=1e-4)
        # NOD's local JPEGs are all 375x375. Exercise mixed-size users without
        # changing any oracle target or claiming that the resized file was presented.
        w, h = inputs[0].size
        variant = inputs[0].resize((max(1, w//2), h), Image.Resampling.BICUBIC)
        mixed = backend.extract_rae_latent([inputs[0], variant])["tokens"]
        reference = backend.extract_rae_latent(variant)["tokens"]
        torch.testing.assert_close(mixed[0], first[0], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(mixed[1], reference[0], atol=1e-4, rtol=1e-4)
        native = backend.model.decode(grids).sample
        if native.ndim != 4 or native.shape[:2] != (len(inputs), 3) or not torch.isfinite(native).all():
            raise ValueError("Invalid decoder output before clipping")
        images = backend.generate_from_embeds(grids)
        reencoded = backend.extract_rae_latent(images)["global"]
        cosines = torch.nn.functional.cosine_similarity(grids.mean((-2, -1)), reencoded)
        repeat = backend.generate_from_embeds(first)[0]
        delta = int(np.abs(np.asarray(images[0]).astype(int)-np.asarray(repeat).astype(int)).max())
        if delta > 1:
            raise ValueError(f"Batch/singleton RGB mismatch: {delta} uint8 levels")
        width, height = images[0].size
        montage = Image.new("RGB", (width*len(images), height*2))
        stats = []
        for i, (path, orig, out) in enumerate(zip(paths, inputs, images, strict=True)):
            if out.mode != "RGB" or out.size != (width, height):
                raise ValueError("Inconsistent decoded RGB image geometry")
            target = orig.resize(out.size, Image.Resampling.BICUBIC)
            x = np.asarray(target, dtype=np.float32) / 255
            y = np.asarray(out, dtype=np.float32) / 255
            mae = float(np.abs(x-y).mean())
            constant_mae = float(np.abs(x-np.median(x, axis=(0, 1))).mean())
            if not mae < constant_mae:
                raise ValueError(f"True-latent oracle for {path} did not beat constant-color MAE")
            montage.paste(target, (width*i, 0))
            montage.paste(out, (width*i, height))
            stats.append({"path": str(path), "sha256": sha256(path), "original_size": orig.size,
                          "mae_rgb01": mae, "median_color_mae_rgb01": constant_mae,
                          "round_trip_pooled_cosine": cosines[i].item()})
        montage.save(output / "oracle_grid.png")
    return {"model_id": model, "revision": revision, "weights": {**weights, **verified}, "images": stats,
            "mixed_input_sizes": [inputs[0].size, probe_size], "bank_sample": bank_sample,
            "model_dtype": str(backend.dtype), "latent_shape": list(grids.shape),
            "latent_range": [grids.min().item(), grids.max().item()],
            "space": "AutoencoderRAE.encode(...).latent: checkpoint-normalized native spatial grid; "
                     "not L2-normalized, not unnormalized DINO hidden states",
            "transform": "Full NOD stimulus file -> RGB [0,1]; native encoder bicubic square resize "
                         "and checkpoint channel normalization. Screen framing not established by oracle.",
            "decoded_size_wh": [width, height], "raw_rgb_range": [native.min().item(), native.max().item()],
            "mixed_size_api_check": {"source_sizes_wh": [inputs[0].size, variant.size],
                                     "max_abs_error": (mixed[1]-reference[0]).abs().max().item()},
            "clipped_fraction": ((native < 0) | (native > 1)).float().mean().item(),
            "batch_single_rgb_max_uint8": delta, "batch_single_latent_max_abs": (first[0]-grids[0]).abs().max().item()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/ubm_nod.yaml"))
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    paths = {k: Path(v) for k, v in cfg["paths"].items()}
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = paths["output_root"] / f"{stamp}_{commit[:8]}_stage0"
    out.mkdir(parents=True, exist_ok=False)
    print(f"Stage 0: {out}", flush=True)
    start = time.monotonic()
    (out / "git_commit.txt").write_text(commit+"\n")
    (out / "git_status.txt").write_bytes(subprocess.check_output(["git", "status", "--short"], cwd=ROOT))
    packages = {d.metadata["Name"]: metadata.version(d.metadata["Name"])
                for d in metadata.distributions() if d.metadata["Name"]}
    (out / "environment.txt").write_text(sys.version+"\n"+platform.platform()+"\n"
                                         +"\n".join(f"{k}=={v}" for k,v in sorted(packages.items()))+"\n")
    fifs = sorted((paths["nod_root"] / "derivatives/preprocessed/raw").rglob("*_eeg_clean.fif"))
    images = sorted(p for p in (paths["nod_root"] / "stimuli/ImageNet").rglob("*")
                    if p.suffix.lower() in {".jpeg", ".jpg", ".png"})
    bank = paths["rae_bank"]
    audit = {"asset_audit": AUDIT, "device": args.device, "git_commit": commit, "training": False,
             "source_sha256": {str(p): sha256(ROOT/p) for p in (
                 Path("scripts/smoke_ubm.py"), Path("src/mindseye/models/ubm.py"),
                 Path("src/mindseye/generation/rae_backend.py"))},
             "inventory": {"continuous_fifs": [str(p) for p in fifs], "stimulus_count": len(images),
                           "bank_path": str(bank), "bank_exists": bank.is_file(),
                           "bank_bytes": bank.stat().st_size if bank.is_file() else None,
                           "bank_reused": False, "nod_root": str(paths["nod_root"].resolve()),
                           "feature_cache": str(paths["feature_cache"])}}
    save(out/"data_manifest_hash.json", {"path": str(paths["manifest"]),
         "sha256": sha256(paths["manifest"]) if paths["manifest"].is_file() else None})
    errors = {}
    save(out/"gate.json", {"stage": 0, "passed": False, "reason": "Preflight incomplete"})
    save(out/"preflight.json", audit)
    (out/"config.resolved.yaml").write_text(yaml.safe_dump(cfg))
    revisions = {"ubm": None, "rae": None}
    def step(name, fn):
        print(name, flush=True)
        try:
            audit[name] = fn()
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
            with (out/"run.log").open("a") as log:
                traceback.print_exc(file=log)
            print(errors[name], file=sys.stderr, flush=True)
        with (out/"run.log").open("a") as log:
            print(name, errors.get(name, "passed"), file=log)
        save(out/"preflight.json", {**audit, "errors": errors})
        gc.collect()

    def environment():
        import torch
        for pkg in ("mne", "numpy", "pandas", "pyarrow", "torchvision", "diffusers", "universal_brain"):
            __import__(pkg)
        if sys.version_info[:2] < (3, 12):
            raise RuntimeError("Python 3.12+ required")
        if torch.device(args.device).type == "cuda":
            torch.zeros(1, device=args.device)
        check = subprocess.run([sys.executable, "-m", "pip", "check"], text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if check.returncode:
            raise RuntimeError(f"pip check: {check.stdout.strip()}")
        return {"python": sys.version, "packages": {p: packages.get(p) for p in
                ("torch", "torchvision", "diffusers", "transformers", "mne", "universal-brain",
                 "neuraltrain", "neuralbench", "neuralset", "neuralfetch")}, "cuda": torch.cuda.is_available(),
                "pip_check": check.stdout.strip(), "cpu": platform.processor() or platform.machine(),
                "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None}

    step("runtime", environment)
    step("ubm", lambda: ubm_smoke(cfg["ubm"], args.device, fifs))
    step("rae", lambda: oracle(cfg["rae"], args.device, random.Random(cfg["seed"]).sample(
         images, min(3, len(images))), out, bank))
    for model in revisions:
        if model in audit:
            revisions[model] = audit[model]["revision"]
            cfg[model]["revision"] = revisions[model]
    (out/"config.resolved.yaml").write_text(yaml.safe_dump(cfg))
    save(out/"model_revisions.json", revisions)
    audit.update(errors=errors, wall_seconds=time.monotonic()-start, passed=not errors)
    if args.device.startswith("cuda") and "runtime" in audit:
        import torch
        audit["peak_vram_bytes"] = torch.cuda.max_memory_allocated(args.device)
    else:
        audit["peak_vram_bytes"] = 0
    save(out/"preflight.json", audit)
    save(out/"gate.json", {"stage": 0, "passed": not errors, "reason": errors or "Pinned EEG API and true-latent oracle passed",
                          "next_action": "fix failed preflight checks" if errors else "Stage 1: verify and cache aligned NOD windows"})
    print(f"{'FAIL' if errors else 'PASS'}: {out}", flush=True)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
