#!/usr/bin/env python3
"""Attach the selected decoder's true-image oracle to the *actual* scored EEG outputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw
from compare_rae_stage3c import GridBank
from mindseye.cache import atomic_path, write_json
from mindseye.generation.recovery_rae import RecoveryRAE


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paired", type=Path, required=True)
    p.add_argument("--kind", choices=("base","large"), required=True)
    p.add_argument("--grids", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    report = json.loads((a.paired / "provenance.json").read_text())
    shown = report["examples"]
    bank = GridBank.open(sorted(a.grids.glob("part-*.safetensors")) if a.grids.is_dir() else [a.grids])
    decoder = RecoveryRAE(a.kind)
    if decoder.revision != bank.meta["revision"] or bank.hashes != report["banks"][a.kind]["files_sha256"]:
        raise ValueError("oracle and scored prediction bank differ")
    imgs = decoder.generate_from_embeds(bank.take([row["image_id"] for row in shown]).float())
    columns = ["Original", "True-latent oracle", "Real EEG", "Shuffled pairs", "Matched random", "Training mean"]
    w, h = 156, 176
    panel = Image.new("RGB", (len(columns)*w, 22+len(shown)*h), "#161618")
    draw = ImageDraw.Draw(panel)
    for j, title in enumerate(columns):
        draw.text((j*w+3,4), title)
    for i, (row, oracle) in enumerate(zip(shown, imgs, strict=True)):
        base = a.paired / row["directory"]
        top = 22+i*h
        draw.text((3,top), f'{row["sample_id"]}   {row["image_id"]}')
        for j, file in enumerate(["target", None, *(f"{a.kind}_{mode}" for mode in ("real","shuffled","random","train_mean"))]):
            if file is None:
                thumb = oracle.resize((w-2,w-2), Image.Resampling.BICUBIC)
            else:
                with Image.open(base / f"{file}.png") as im:
                    thumb = im.resize((w-2,w-2), Image.Resampling.BICUBIC)
            panel.paste(thumb, (j*w,top+17))
    with atomic_path(a.out) as tmp:
        panel.save(tmp, format="PNG")
    write_json(a.out.with_suffix(".json"), {"gain": 1, "model": decoder.model_id,
               "revision": decoder.revision, "examples": shown, "seed": report["seed"]})


if __name__ == "__main__":
    main()
