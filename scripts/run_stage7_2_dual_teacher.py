#!/usr/bin/env python3
"""Stage 7.2 — Dual-teacher CLIP ViT-H auxiliary alignment on the Stage 7.1 EEG head.

Reuses Stage 7.1 splits / C1 / C2 / D / E / F with:
  - `clip_vith_proj` (768 → 1024) on shared AttentivePool
  - Meta ClipLoss (+ cosine) vs CLIP ViT-H image embeds from `atm-train.pt`
  - Independent best CLIP ViT-H retrieval checkpoint
  - Phase D mapper still fed DINO `reg` only
  - λ=0 control via `--lambda-clip 0`

Examples:
  python scripts/run_stage7_2_dual_teacher.py --smoke
  python scripts/run_stage7_2_dual_teacher.py --lambda-clip 0.0 --output-dir .../lam0
  python scripts/run_stage7_2_dual_teacher.py --lambda-clip 0.25
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_stage7_1_unified_base as s71  # noqa: E402

DEFAULT_OUTPUT_DIR = Path("/workspace/things-eeg2/stage7_2_dual_teacher")


def _inject_stage72_defaults(argv: Sequence[str] | None) -> list[str]:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--clip-aux" not in args:
        args = ["--clip-aux", *args]
    # Default output dir when caller did not pass one.
    if "--output-dir" not in args:
        args.extend(["--output-dir", str(DEFAULT_OUTPUT_DIR)])
    return args


def main(argv: Sequence[str] | None = None) -> int:
    return s71.main(_inject_stage72_defaults(argv))


if __name__ == "__main__":
    raise SystemExit(main())
