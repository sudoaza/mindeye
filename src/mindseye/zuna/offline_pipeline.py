"""
Offline ZUNA batch processing pipeline.
Wraps zuna.preprocessing() + zuna.inference() + zuna.pt_to_fif() for NOD-EEG .fif files.
"""
import os
import glob


def _ensure_legacy_pt_loader():
    """Make ZUNA 1.1 inference work with preprocessing's legacy .pt outputs.

    Upstream 1.1 defaults break that path in several ways:
      * ``use_v3: true`` expects mmap/json, but preprocess still writes ``.pt``
      * ``glob_filter`` is a YAML list while ``EEGDataset_v2`` called ``Path.glob`` with it
      * ``check_reshape_plots`` is referenced but never defined in ``EEGDataset_v2``
      * packing else-branch reuses a stale ``t_coarse`` → 62 vs 2480 broadcast error
      * ``hf_hub_download(..., token=True)`` blocks public weight fetch without a login
    """
    import re
    import zuna as _zuna
    from pathlib import Path as _P

    zuna_root = _P(_zuna.__file__).parent
    cfg = zuna_root / "inference/AY2l/lingua/apps/AY2latent_bci/configs/config_infer.yaml"
    if cfg.exists():
        txt = cfg.read_text().replace("use_v3: true", "use_v3: false")
        txt = re.sub(r'glob_filter:\s*"[^"]+"', 'glob_filter:\n    - "**/*.pt"', txt)
        txt = re.sub(
            r'glob_filter:\s*\n\s*-\s*"\*\.json"',
            'glob_filter:\n    - "**/*.pt"',
            txt,
        )
        # Inference must not apply train-time token dropout.
        txt = re.sub(
            r"token_dropout_prob:\s*[0-9.]+",
            "token_dropout_prob: -1",
            txt,
        )
        if "dropout_scheme:" not in txt:
            txt = txt.replace(
                "token_dropout_prob: -1",
                'token_dropout_prob: -1\n  dropout_scheme: "no-dropout"',
            )
        cfg.write_text(txt)

    data_candidates = [
        _P("/usr/local/lib/python3.12/dist-packages/apps/AY2latent_bci/eeg_data.py"),
        zuna_root / "inference/AY2l/lingua/apps/AY2latent_bci/eeg_data.py",
    ]
    old_glob = "self.memmap_paths = list(Path(args.data_dir).glob(args.glob_filter))"
    new_glob = (
        "_gf = args.glob_filter\n"
        "        if isinstance(_gf, (list, tuple)):\n"
        "            _paths = []\n"
        "            for _pat in _gf:\n"
        "                _paths.extend(Path(args.data_dir).glob(_pat))\n"
        "            self.memmap_paths = _paths\n"
        "        else:\n"
        "            self.memmap_paths = list(Path(args.data_dir).glob(_gf))"
    )
    # Stale t_coarse in packing else-branch (62 vs 2480).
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
    # Variant with spaces around commas / different quote style from some installs.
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
        if old_glob in src:
            src = src.replace(old_glob, new_glob, 1)
        if "mindeye: do not reuse prior sample" not in src:
            if stale in src:
                src = src.replace(stale, fixed)
            elif stale_b in src:
                src = src.replace(stale_b, fixed_b)
            else:
                # Fallback: insert t_coarse slice after chan_id truncate whenever missing.
                src = re.sub(
                    r"(chan_id = reshaped\[s\]\[3\]\[:tokens_left\]\n)"
                    r"( +)(tok_do = token_dropout\[s\])",
                    r"\1\2t_coarse = reshaped[s][4][:tokens_left]  # mindeye: do not reuse prior sample\n\2\3",
                    src,
                )
        data_py.write_text(src)
        patched_data = True
    if not patched_data:
        raise RuntimeError("Could not locate ZUNA eeg_data.py to patch")

    for eval_py in [
        _P("/usr/local/lib/python3.12/dist-packages/apps/AY2latent_bci/eeg_eval.py"),
        zuna_root / "inference/AY2l/lingua/apps/AY2latent_bci/eeg_eval.py",
    ]:
        if eval_py.exists():
            et = eval_py.read_text()
            if "token=True" in et:
                eval_py.write_text(et.replace("token=True", "token=False"))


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
    Run the full ZUNA pipeline on all .fif files in input_fif_dir.

    Args:
        input_fif_dir: directory containing preprocessed .fif files
        working_dir: output directory for ZUNA pipeline stages
        target_channels: list of channel names to add/reconstruct (from 10-05 montage)
        bad_channels: list of known bad channels to zero out
        gpu_device: GPU ID or "" for CPU
        diffusion_steps: number of diffusion sampling steps (50=quality, 10-20=fast)
        data_norm: normalization denominator (ZUNA expects std~0.1)
    """
    from zuna import preprocessing, inference, pt_to_fif

    _ensure_legacy_pt_loader()

    fif_output_dir = os.path.join(working_dir, "4_fif_output")
    os.makedirs(fif_output_dir, exist_ok=True)

    fif_files = glob.glob(os.path.join(input_fif_dir, "*.fif"))
    if not fif_files:
        raise FileNotFoundError(f"No .fif files in {input_fif_dir}")
    print(f"Found {len(fif_files)} .fif files to process")

    import shutil
    import tempfile

    for fif_path in fif_files:
        base_name = os.path.basename(fif_path)
        expected_out = os.path.join(fif_output_dir, base_name)
        if os.path.exists(expected_out):
            print(f"\n--- Skipping {base_name} (already processed) ---")
            continue

        print(f"\n--- Processing {base_name} ---")

        with tempfile.TemporaryDirectory(dir=working_dir) as tmpdir:
            tmp_in = os.path.join(tmpdir, "in")
            tmp_1 = os.path.join(tmpdir, "1")
            tmp_2 = os.path.join(tmpdir, "2")
            tmp_3 = os.path.join(tmpdir, "3")
            tmp_4 = os.path.join(tmpdir, "4")
            for d in [tmp_in, tmp_1, tmp_2, tmp_3, tmp_4]:
                os.makedirs(d)

            shutil.copy(fif_path, tmp_in)

            preprocess_kwargs = dict(
                input_dir=tmp_in,
                output_dir=tmp_2,
                apply_notch_filter=False,
                apply_highpass_filter=True,
                apply_average_reference=True,
                preprocessed_fif_dir=tmp_1,
            )
            if target_channels:
                preprocess_kwargs["target_channel_count"] = target_channels
            if bad_channels:
                preprocess_kwargs["bad_channels"] = bad_channels

            print("=== Preprocessing ===")
            preprocessing(**preprocess_kwargs)

            print("=== Inference ===")
            inference(
                input_dir=tmp_2,
                output_dir=tmp_3,
                gpu_device=gpu_device,
                data_norm=data_norm,
                diffusion_sample_steps=diffusion_steps,
            )

            print("=== Reconstruction ===")
            pt_to_fif(
                input_dir=tmp_3,
                output_dir=tmp_4,
            )

            out_files = glob.glob(os.path.join(tmp_4, "*.fif"))
            for out_f in out_files:
                shutil.copy(out_f, fif_output_dir)

    output_files = glob.glob(os.path.join(fif_output_dir, "*.fif"))
    print(f"\n Done. {len(output_files)} output .fif files in {fif_output_dir}")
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
