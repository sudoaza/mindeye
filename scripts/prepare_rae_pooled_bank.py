#!/usr/bin/env python3
"""Freeze dataset-wide NOD candidate IDs or build a pooled FP32 safetensors bank.

`inventory` reads only dataset metadata, not images/models. `prepare` needs
all declared JPEGs and the pinned RAE checkpoint. A mounted legacy .pt bank
is optional; missing or incompatible targets are rebuilt from source images.
Neither command overwrites a frozen output.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mindseye.generation.pooled_bank import (
    check_release, declared_ids, inventory_bytes, prepare_bank, publish_new,
)
from mindseye.generation.rae_backend import RaeDecoderBackend

INVENTORY = ROOT / "configs/nod_imagenet_candidates.txt"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inv = commands.add_parser("inventory")
    inv.add_argument("--class-info", type=Path,
                     default=Path("data/raw/nod/stimuli/metadata/class_info.tsv"))
    inv.add_argument("--output", type=Path, required=True)
    bank = commands.add_parser("prepare")
    bank.add_argument("--inventory", type=Path, default=INVENTORY)
    bank.add_argument("--image-dir", type=Path, default=Path("data/raw/nod/stimuli/ImageNet"))
    bank.add_argument("--legacy-bank", type=Path, help="Optional trusted mounted .pt bank")
    bank.add_argument("--output", type=Path, required=True)
    bank.add_argument("--batch-size", type=int, default=16)
    bank.add_argument("--read-workers", type=int, default=16)
    bank.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args(argv)
    if args.command == "inventory":
        ids = declared_ids(args.class_info)
        data = inventory_bytes(ids)
        check_release(data)
        publish_new(args.output, lambda tmp: Path(tmp).write_bytes(data))
        result = {"candidate_count": len(ids), "inventory_sha256": hashlib.sha256(data).hexdigest()}
    else:
        data = args.inventory.read_bytes()
        check_release(data)
        result = prepare_bank(data.decode("ascii").splitlines(), args.image_dir, args.output,
                              RaeDecoderBackend(device=args.device), batch_size=args.batch_size,
                              legacy_bank=args.legacy_bank, read_workers=args.read_workers)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
