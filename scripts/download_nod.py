#!/usr/bin/env python3
"""Download targeted NOD-EEG (ds005811) files from OpenNeuro.

Default behavior downloads the lightweight development subset for one subject:
raw continuous FIF run(s), the subject epoch FIF, detailed events CSV, stimulus
metadata, and dataset metadata.

Pass an include list of dataset-relative paths to fetch referenced stimulus images.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

RUNS_PER_SESSION = 8


DATASET_ID = "ds005811"
DEFAULT_SUBJECT = "sub-01"
DEFAULT_OUTPUT_DIR = "data/raw/nod"


def parse_runs(value: str) -> list[int]:
    """Parse comma/range run specs like `1,2,5` or `1-5`."""
    runs: set[int] = set()
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            start, end = int(start_s), int(end_s)
            if start > end:
                raise argparse.ArgumentTypeError(f"Invalid run range: {part}")
            runs.update(range(start, end + 1))
        else:
            runs.add(int(part))
    if not runs:
        raise argparse.ArgumentTypeError("At least one run is required")
    return sorted(runs)


def global_run_to_session_run(run: int, *, base_session: str = "ImageNet") -> tuple[str, int]:
    """Map 1-based global NOD run ids to ImageNet session/local run ids.

    NOD stores ImageNet runs as 8 local runs per session:
    global 1..8 -> ImageNet01/run-01..08, 9..16 -> ImageNet02/run-01..08, etc.
    """
    if run < 1:
        raise ValueError(f"Run ids must be 1-based; got {run}")
    session_idx = ((run - 1) // RUNS_PER_SESSION) + 1
    local_run = ((run - 1) % RUNS_PER_SESSION) + 1
    return f"{base_session}{session_idx:02d}", local_run


def default_include_patterns(
    *,
    subject: str = DEFAULT_SUBJECT,
    session: str = "ImageNet01",
    runs: Iterable[int] = (1,),
    include_epochs: bool = True,
    include_metadata: bool = True,
    global_runs: bool = True,
) -> list[str]:
    """Build targeted OpenNeuro include paths for NOD development work.

    With ``global_runs=True`` (default), run ids are interpreted across sessions
    rather than as local run ids inside one session. OpenNeuro paths are ImageNet01/run-01..08,
    ImageNet02/run-01..08, etc., not ImageNet01/run-01..40.
    """
    patterns = []
    for run in runs:
        run = int(run)
        if global_runs:
            run_session, local_run = global_run_to_session_run(run)
        else:
            run_session, local_run = session, run
        patterns.append(
            f"derivatives/preprocessed/raw/{subject}_ses-{run_session}_task-ImageNet_run-{local_run:02d}_eeg_clean.fif"
        )
        patterns.append(
            f"{subject}/ses-{run_session}/eeg/{subject}_ses-{run_session}_task-ImageNet_run-{local_run:02d}_events.tsv"
        )
    if include_epochs:
        patterns.append(f"derivatives/preprocessed/epochs/{subject}_eeg_epo.fif")
    patterns.append(f"derivatives/detailed_events/{subject}_events.csv")
    if include_metadata:
        patterns.extend([
            "stimuli/metadata/*",
            "dataset_description.json",
            "participants.tsv",
            "participants.json",
        ])
    return patterns


def read_include_list(path: str | Path) -> list[str]:
    """Read newline-delimited OpenNeuro include paths, ignoring blanks/comments."""
    includes: list[str] = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            includes.append(line)
    return includes


def download_patterns(dataset: str, target_dir: str | Path, patterns: Iterable[str], *, dry_run: bool = False) -> None:
    """Download each include path separately so partial failures are visible."""
    patterns = list(patterns)
    if not patterns:
        raise ValueError("No OpenNeuro include patterns were provided")

    target = Path(target_dir)
    target.mkdir(parents=True, exist_ok=True)

    if dry_run:
        print(f"Dataset: {dataset}")
        print(f"Target:  {target}")
        for pattern in patterns:
            print(pattern)
        return

    import openneuro  # Imported lazily so --dry-run works without project deps installed.

    try:
        print(f"\n=== Downloading {len(patterns)} patterns in batch ===")
        openneuro.download(
            dataset=dataset,
            target_dir=str(target),
            include=patterns,
        )
    except Exception as exc:
        print(f"  Batch failed: {exc}. Falling back to individual downloads...")
        failed = []
        for pattern in patterns:
            print(f"\n=== Downloading: {pattern} ===")
            try:
                openneuro.download(
                    dataset=dataset,
                    target_dir=str(target),
                    include=[pattern],
                )
            except Exception as exc:
                print(f"  Warning: {exc}")
                failed.append(pattern)
        if failed:
            raise RuntimeError(f"Download incomplete: {failed}")

    print(f"\nDone! NOD-EEG files downloaded to {target}/")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default=DATASET_ID)
    p.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--subject", default=DEFAULT_SUBJECT)
    p.add_argument("--session", default="ImageNet01")
    p.add_argument("--runs", type=parse_runs, default=parse_runs("1"), help="Run list/range, e.g. `1` or `1-5`; defaults to global run ids across ImageNet sessions")
    p.add_argument("--session-local-runs", action="store_true", help="Interpret --runs as local run ids within --session instead of global run ids")
    p.add_argument("--no-epochs", action="store_true", help="Skip the concatenated subject epochs FIF")
    p.add_argument("--no-metadata", action="store_true", help="Skip stimulus/dataset metadata side files")
    p.add_argument(
        "--include-list",
        help="Newline-delimited OpenNeuro include paths, e.g. stimuli/ImageNet/<image_id>.JPEG",
    )
    p.add_argument("--dry-run", action="store_true", help="Print include paths without downloading")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    patterns = default_include_patterns(
        subject=args.subject,
        session=args.session,
        runs=args.runs,
        include_epochs=not args.no_epochs,
        include_metadata=not args.no_metadata,
        global_runs=not args.session_local_runs,
    )
    if args.include_list:
        patterns.extend(read_include_list(args.include_list))

    # Preserve order while removing duplicates.
    patterns = list(dict.fromkeys(patterns))
    download_patterns(args.dataset, args.output_dir, patterns, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
