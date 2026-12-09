"""
Offline ZUNA batch processing pipeline for NOD-EEG .fif files.

ZUNA 1.1 no longer exports reconstructed ``.pt`` files from the legacy v2 loader
(``export_dir`` is unused). The supported path is ``use_v4``: read ``.fif``
directly and write ``full_reconstruction/`` + ``hybrid/`` via FifReconstructor.
"""
from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
from pathlib import Path


def _ensure_legacy_pt_loader():
    """Patch ZUNA 1.1 install so offline inference actually runs and writes FIFs.

    Upstream 1.1 breaks / hangs in several ways on A100 pods with NOD ``.fif``:
      * ``use_v3: true`` expects mmap/json (we force v4 ``.fif`` inference instead)
      * ``glob_filter`` YAML/OmegaConf lists are not ``list`` subclasses
      * ``check_reshape_plots`` undefined in ``EEGDataset_v2`` (legacy path)
      * packing else-branch reuses stale ``t_coarse`` → 62 vs 2480 broadcast
      * v2 packing omits ``pad_mask`` required by shared collate_fn
      * ``batch_size: 32`` + distributed ``drop_last=True`` drops all packed yields
      * ``hf_hub_download(..., token=True)`` blocks public weight fetch
      * ``torch.compile`` first-call CPU-spins for a long time
      * metrics ``savefig`` assumes ``inference_figures_dir`` already exists
    """
    import zuna as _zuna

    zuna_root = Path(_zuna.__file__).parent
    cfg = zuna_root / "inference/AY2l/lingua/apps/AY2latent_bci/configs/config_infer.yaml"
    if cfg.exists():
        txt = cfg.read_text().replace("use_v3: true", "use_v3: false")
        # Prefer .fif for v4; keep a .pt pattern harmless if someone forces v2.
        if 'glob_filter:\n    - "**/*.fif"' not in txt:
            txt = re.sub(
                r"glob_filter:\s*\n(?:\s*-\s*\"[^\"]+\"\s*\n)+",
                'glob_filter:\n    - "**/*.fif"\n',
                txt,
                count=1,
            )
            txt = re.sub(r'glob_filter:\s*"[^"]+"', 'glob_filter:\n    - "**/*.fif"', txt)
        txt = re.sub(r"token_dropout_prob:\s*[0-9.]+", "token_dropout_prob: -1", txt)
        if "dropout_scheme:" not in txt:
            txt = txt.replace(
                "token_dropout_prob: -1",
                'token_dropout_prob: -1\n  dropout_scheme: "no-dropout"',
            )
        if re.search(r"^  batch_size:\s*\d+", txt, flags=re.M):
            txt = re.sub(r"^  batch_size:\s*\d+", "  batch_size: 1", txt, count=1, flags=re.M)
        elif "batch_size:" not in txt:
            txt = txt.replace(
                "target_packed_seqlen:",
                "batch_size: 1  # mindeye: one packed yield per DataLoader batch\n  target_packed_seqlen:",
                1,
            )
        # Enable v4 FIF→FIF reconstruction by default for offline batch.
        if re.search(r"^  use_v4:\s*", txt, flags=re.M):
            txt = re.sub(r"^  use_v4:\s*\S+", "  use_v4: true", txt, count=1, flags=re.M)
        else:
            txt = txt.replace("use_v3: false", "use_v3: false\n  use_v4: true", 1)
        cfg.write_text(txt)

    data_candidates = [
        Path("/usr/local/lib/python3.12/dist-packages/apps/AY2latent_bci/eeg_data.py"),
        zuna_root / "inference/AY2l/lingua/apps/AY2latent_bci/eeg_data.py",
    ]
    new_glob = (
        "_gf = args.glob_filter\n"
        "        if isinstance(_gf, (str, bytes)):\n"
        "            self.memmap_paths = list(Path(args.data_dir).glob(_gf))\n"
        "        else:\n"
        "            _paths = []\n"
        "            for _pat in list(_gf):\n"
        "                _paths.extend(Path(args.data_dir).glob(str(_pat)))\n"
        "            self.memmap_paths = _paths  # mindeye: list-or-ListConfig glob"
    )
    stale = (
        "                        chan_id = reshaped[s][3][:tokens_left]\n"
        "                        tok_do = token_dropout[s]\n"
        "                        dropout_bool = torch.zeros_like(chan_id, dtype=torch.bool)\n"
        "                        for cd,td in tok_do:\n"
        "                            dropout_bool[(chan_id==cd) & (t_coarse==td)] = True"
    )
    fixed = (
        "                        chan_id = reshaped[s][3][:tokens_left]\n"
        "                        t_coarse = reshaped[s][4][:tokens_left]  # mindeye: do not reuse prior sample\n"
        "                        tok_do = token_dropout[s]\n"
        "                        dropout_bool = torch.zeros_like(chan_id, dtype=torch.bool)\n"
        "                        for cd,td in tok_do:\n"
        "                            dropout_bool[(chan_id==cd) & (t_coarse==td)] = True"
    )
    stale_b = (
        "                        chan_id = reshaped[s][3][:tokens_left]\n"
        "                        tok_do = token_dropout[s]\n"
        "                        dropout_bool = torch.zeros_like(chan_id, dtype=torch.bool)\n"
        "                        for cd, td in tok_do:\n"
        "                            dropout_bool[(chan_id == cd) & (t_coarse == td)] = True"
    )
    fixed_b = (
        "                        chan_id = reshaped[s][3][:tokens_left]\n"
        "                        t_coarse = reshaped[s][4][:tokens_left]  # mindeye: do not reuse prior sample\n"
        "                        tok_do = token_dropout[s]\n"
        "                        dropout_bool = torch.zeros_like(chan_id, dtype=torch.bool)\n"
        "                        for cd, td in tok_do:\n"
        "                            dropout_bool[(chan_id == cd) & (t_coarse == td)] = True"
    )

    patched_data = False
    for data_py in data_candidates:
        if not data_py.exists():
            continue
        src = data_py.read_text()
        if "check_reshape_plots = False  # mindeye patch" not in src:
            src = src.replace(
                "if check_reshape_plots:",
                "check_reshape_plots = False  # mindeye patch\n            if check_reshape_plots:",
                1,
            )
        if "mindeye: list-or-ListConfig glob" not in src:
            if "self.memmap_paths = list(Path(args.data_dir).glob(args.glob_filter))" in src:
                src = src.replace(
                    "self.memmap_paths = list(Path(args.data_dir).glob(args.glob_filter))",
                    new_glob,
                    1,
                )
            else:
                src = re.sub(
                    r"_gf = args\.glob_filter\n"
                    r"        if isinstance\(_gf, \(list, tuple\)\):\n"
                    r"            _paths = \[\]\n"
                    r"            for _pat in _gf:\n"
                    r"                _paths\.extend\(Path\(args\.data_dir\)\.glob\(_pat\)\)\n"
                    r"            self\.memmap_paths = _paths\n"
                    r"        else:\n"
                    r"            self\.memmap_paths = list\(Path\(args\.data_dir\)\.glob\(_gf\)\)",
                    new_glob,
                    src,
                    count=1,
                )
        # v4 glob also needs ListConfig-safe iteration.
        if "mindeye: v4 list-or-ListConfig glob" not in src:
            src = src.replace(
                "patterns = self.glob_filter if isinstance(self.glob_filter, (list, tuple)) else [self.glob_filter]",
                "patterns = [self.glob_filter] if isinstance(self.glob_filter, (str, bytes)) "
                "else list(self.glob_filter)  # mindeye: v4 list-or-ListConfig glob",
                1,
            )
            src = src.replace(
                "for p in sorted(self.data_dir.glob(pat)):",
                "for p in sorted(self.data_dir.glob(str(pat))):  # mindeye: str pattern",
                1,
            )
        if "mindeye: do not reuse prior sample" not in src:
            if stale in src:
                src = src.replace(stale, fixed)
            elif stale_b in src:
                src = src.replace(stale_b, fixed_b)
            else:
                src = re.sub(
                    r"(chan_id = reshaped\[s\]\[3\]\[:tokens_left\]\n)"
                    r"( +)(tok_do = token_dropout\[s\])",
                    r"\1\2t_coarse = reshaped[s][4][:tokens_left]  # mindeye: do not reuse prior sample\n\2\3",
                    src,
                )
        if "mindeye: v2 pad_mask" not in src:
            src = src.replace(
                '"token_dropout": dropout_bool,\n'
                '                            "ids": ids, \n'
                '                            "dataset_id": dataset_id}',
                '"token_dropout": dropout_bool,\n'
                '                            "pad_mask": torch.ones(dropout_bool.shape[0], 1, dtype=torch.float32),  # mindeye: v2 pad_mask\n'
                '                            "ids": ids, \n'
                '                            "dataset_id": dataset_id}',
            )
        if "mindeye: optional pad_mask" not in src:
            src = src.replace(
                "'pad_mask':                  torch.vstack([item['pad_mask'] for item in batch[0]]),  # [total,1]",
                "'pad_mask':                  torch.vstack([item['pad_mask'] if 'pad_mask' in item else torch.ones(item['eeg_signal'].shape[0], 1) for item in batch[0]]),  # mindeye: optional pad_mask",
            )
        if "mindeye: keep partial packed batches" not in src:
            src = src.replace(
                "drop_last=is_distributed,",
                "drop_last=False,  # mindeye: keep partial packed batches",
            )
        data_py.write_text(src)
        patched_data = True
    if not patched_data:
        raise RuntimeError("Could not locate ZUNA eeg_data.py to patch")

    for eval_py in [
        Path("/usr/local/lib/python3.12/dist-packages/apps/AY2latent_bci/eeg_eval.py"),
        zuna_root / "inference/AY2l/lingua/apps/AY2latent_bci/eeg_eval.py",
    ]:
        if not eval_py.exists():
            continue
        et = eval_py.read_text()
        if "token=True" in et:
            et = et.replace("token=True", "token=False")
        if "model.sample = torch.compile(model.sample)" in et and "mindeye: skip compile" not in et:
            et = et.replace(
                "model.sample = torch.compile(model.sample)",
                "model.sample = model.sample  # mindeye: skip compile",
            )
            et = et.replace(
                "model.encoder = torch.compile(model.encoder)",
                "model.encoder = model.encoder  # mindeye: skip compile",
            )
        if "mindeye: ensure figures dir" not in et:
            et = et.replace(
                "dir_base = args.inference_figures_dir",
                "dir_base = args.inference_figures_dir\n"
                "        os.makedirs(dir_base, exist_ok=True)  # mindeye: ensure figures dir",
                1,
            )
        eval_py.write_text(et)


def _run_v4_inference(
    input_fif_dir: str,
    recon_out_dir: str,
    gpu_device: int | str = 0,
    diffusion_steps: int = 50,
    data_norm: float = 10.0,
    highpass_hz: float = 0.1,
) -> None:
    """Run ZUNA 1.1 eeg_eval in use_v4 mode (FIF in → reconstructed FIF out)."""
    import zuna as _zuna

    zuna_root = Path(_zuna.__file__).parent
    config_path = zuna_root / "inference/AY2l/lingua/apps/AY2latent_bci/configs/config_infer.yaml"
    eeg_eval = zuna_root / "inference/AY2l/lingua/apps/AY2latent_bci/eeg_eval.py"
    figures_dir = Path(recon_out_dir) / "inference_figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    Path(recon_out_dir).mkdir(parents=True, exist_ok=True)

    cmd = [
        "python3",
        "-u",
        str(eeg_eval),
        f"config={config_path}",
        f"data.data_dir={str(Path(input_fif_dir).resolve())}",
        f"data.export_dir={str(Path(recon_out_dir).resolve())}",
        f"data.use_v4=true",
        f"data.use_v3=false",
        f"data.batch_size=1",
        f"data.num_workers=0",
        f"data.shuffle=false",
        'data.glob_filter=["**/*.fif"]',
        "data.v4_recon_save_fif=true",
        f"data.v4_recon_out_dir={str(Path(recon_out_dir).resolve())}",
        # Full-signal denoise (not only masked/bad cells).
        "data.v4_recon_fill_only_masked=false",
        f"data.v4_highpass_hz={highpass_hz}",
        f"data.data_norm={data_norm}",
        "diffusion_cfg=1.0",
        f"diffusion_sample_steps={diffusion_steps}",
        "plot_eeg_signal_samples=False",
        f"inference_figures_dir={str(figures_dir.resolve())}",
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_device)
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("TORCHDYNAMO_DISABLE", "1")
    env.setdefault("TORCH_COMPILE_DISABLE", "1")
    print("=== ZUNA v4 inference ===")
    print(" ".join(cmd))
    subprocess.run(cmd, env=env, check=True)


def run_zuna_offline(
    input_fif_dir,
    working_dir,
    target_channels=None,
    bad_channels=None,
    gpu_device=0,
    diffusion_steps=50,
    data_norm=10.0,
):
    """
    Run ZUNA 1.1 offline denoise on all .fif files in input_fif_dir.

    Writes reconstructed continuous recordings to ``{working_dir}/4_fif_output``.
    ``target_channels`` / ``bad_channels`` map onto v4 upsampling / drop lists when set.
    """
    _ensure_legacy_pt_loader()

    fif_output_dir = os.path.join(working_dir, "4_fif_output")
    os.makedirs(fif_output_dir, exist_ok=True)

    fif_files = sorted(glob.glob(os.path.join(input_fif_dir, "*.fif")))
    if not fif_files:
        raise FileNotFoundError(f"No .fif files in {input_fif_dir}")
    print(f"Found {len(fif_files)} .fif files to process")

    # Stage only files that still need an output (resume-friendly).
    staging = Path(working_dir) / "v4_staging_in"
    recon_root = Path(working_dir) / "v4_recon"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)

    pending = []
    for fif_path in fif_files:
        base_name = os.path.basename(fif_path)
        expected_out = os.path.join(fif_output_dir, base_name)
        if os.path.exists(expected_out):
            print(f"--- Skipping {base_name} (already processed) ---")
            continue
        shutil.copy(fif_path, staging / base_name)
        pending.append(base_name)

    if not pending:
        print(f"\n Done. {len(glob.glob(os.path.join(fif_output_dir, '*.fif')))} output .fif files in {fif_output_dir}")
        return fif_output_dir

    # Optional channel controls via env-style overrides baked into a one-shot CLI.
    # bad_channels → v4_drop_channels; target_channels → v4_target_channel_count.
    extra = []
    if bad_channels:
        # OmegaConf list CLI: data.v4_drop_channels=[Cz,Pz]
        extra.append("data.v4_drop_channels=[" + ",".join(str(c) for c in bad_channels) + "]")
    if target_channels is not None:
        if isinstance(target_channels, int):
            extra.append(f"data.v4_target_channel_count={int(target_channels)}")
        else:
            extra.append(
                "data.v4_target_channel_count=[" + ",".join(str(c) for c in target_channels) + "]"
            )

    # Monkey-patch _run to append extras by rebuilding cmd inline when needed.
    import zuna as _zuna

    zuna_root = Path(_zuna.__file__).parent
    config_path = zuna_root / "inference/AY2l/lingua/apps/AY2latent_bci/configs/config_infer.yaml"
    eeg_eval = zuna_root / "inference/AY2l/lingua/apps/AY2latent_bci/eeg_eval.py"
    figures_dir = recon_root / "inference_figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    recon_root.mkdir(parents=True, exist_ok=True)

    cmd = [
        "python3",
        "-u",
        str(eeg_eval),
        f"config={config_path}",
        f"data.data_dir={str(staging.resolve())}",
        f"data.export_dir={str(recon_root.resolve())}",
        "data.use_v4=true",
        "data.use_v3=false",
        "data.batch_size=1",
        "data.num_workers=0",
        "data.shuffle=false",
        'data.glob_filter=["**/*.fif"]',
        "data.v4_recon_save_fif=true",
        f"data.v4_recon_out_dir={str(recon_root.resolve())}",
        "data.v4_recon_fill_only_masked=false",
        "data.v4_highpass_hz=0.1",
        f"data.data_norm={data_norm}",
        "diffusion_cfg=1.0",
        f"diffusion_sample_steps={diffusion_steps}",
        "plot_eeg_signal_samples=False",
        f"inference_figures_dir={str(figures_dir.resolve())}",
        *extra,
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_device)
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("TORCHDYNAMO_DISABLE", "1")
    env.setdefault("TORCH_COMPILE_DISABLE", "1")
    print("=== ZUNA v4 inference ===")
    print(" ".join(cmd))
    subprocess.run(cmd, env=env, check=True)

    # Collect full reconstructions into the stable 4_fif_output layout.
    full_dir = recon_root / "full_reconstruction"
    written = 0
    if full_dir.exists():
        for src in full_dir.glob("*.fif"):
            # FifReconstructor names like <stem>_raw.fif — map back to original basename.
            name = src.name
            if name.endswith("_raw.fif"):
                orig = name[: -len("_raw.fif")] + ".fif"
            else:
                orig = name
            dst = Path(fif_output_dir) / orig
            shutil.copy(src, dst)
            written += 1
            print(f"wrote {dst}")
    else:
        raise RuntimeError(f"No full_reconstruction/ under {recon_root}")

    output_files = glob.glob(os.path.join(fif_output_dir, "*.fif"))
    print(f"\n Done. {len(output_files)} output .fif files in {fif_output_dir} (new this run: {written})")
    return fif_output_dir


if __name__ == "__main__":
    import sys
    import yaml

    if len(sys.argv) < 2:
        print("Usage: python offline_pipeline.py <config.yaml>")
        sys.exit(1)

    config_path = sys.argv[1]
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    z_conf = config.get("zuna", {})
    run_zuna_offline(
        input_fif_dir=z_conf.get("input_dir", "data/raw/nod/derivatives/preprocessed/raw"),
        working_dir=z_conf.get("working_dir", "data/processed/zuna_output"),
        target_channels=z_conf.get("target_channels", None),
        bad_channels=z_conf.get("bad_channels", None),
        gpu_device=z_conf.get("gpu_device", 0),
        diffusion_steps=z_conf.get("diffusion_steps", 50),
        data_norm=z_conf.get("data_norm", 10.0),
    )
