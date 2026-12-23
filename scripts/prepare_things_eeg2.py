"""Plan or acquire one subject of the pinned THINGS-EEG2 continuous BIDS release.

Default: print a JSON plan only. --acquire metadata downloads small sidecars;
--acquire full downloads the 20 BDFs and materializes official train images.
Use --include-official-test explicitly for the four test BDFs and test image ZIP.

The versioned NEMAR endpoint serves the BDFs and original ZIPs; a BIDS-named
image URL may 404 despite its manifest entry. Use the ZIP and published mapping
instead. A populated git-annex/DataLad checkout of the pinned release with these
same BIDS paths also works as input to the recording adapter.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tempfile
import time
from urllib.parse import quote
from urllib.request import Request, urlopen
from zipfile import ZipFile
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mindseye.datasets.things_eeg2 import SUBJECT, VERSION, acquisition_plan, check_release, stimulus_index


@contextmanager
def _new_file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(dir=path.parent, prefix=".things-eeg2-", delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            yield stream
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _published_sizes(source, paths):
    directories = dict.fromkeys(str(PurePosixPath(p).parent) for p in paths)
    sizes = {}
    for directory in directories:
        relative = "" if directory == "." else directory
        url = f"{source}/{quote(relative, safe='/')}/" if relative else f"{source}/"
        with urlopen(url, timeout=45) as response:
            listing = json.load(response)
        if (listing.get("dataset_id"), listing.get("version"), listing.get("path")) != (
            "nm000232", VERSION, relative,
        ):
            raise ValueError(f"Unexpected NEMAR release listing for {url}")
        sizes.update({
            str(PurePosixPath(directory, entry["name"])): entry["size"]
            for entry in listing["children"] if entry["kind"] == "file"
        })
    missing = set(paths) - sizes.keys()
    if missing:
        raise ValueError(f"Missing paths in pinned release listing: {sorted(missing)}")
    return {p: sizes[p] for p in paths}


def _download(source, root, relative, size):
    dest = root / relative
    if dest.is_file() and dest.stat().st_size == size:
        return
    if dest.exists() or dest.is_symlink():
        raise ValueError(f"Existing file does not match published size ({size} bytes): {dest}")
    url = f"{source}/{quote(relative, safe='/')}"
    print(f"Downloading {relative} ({size:,} bytes)", file=sys.stderr, flush=True)
    with urlopen(url, timeout=60) as response, _new_file(dest) as stream:
        if response.status != 200 or int(response.headers.get("Content-Length", size)) != size:
            raise ValueError(f"Unexpected HTTP response for {url}")
        checksum = hashlib.sha256()
        for chunk in iter(lambda: response.read(1024 * 1024), b""):
            stream.write(chunk)
            checksum.update(chunk)
        if stream.tell() != size:
            raise ValueError(f"Incomplete NEMAR download: {relative}")
        etag = response.headers.get("ETag", "").strip('"')
        if etag.startswith("sha256:") and etag[7:] != checksum.hexdigest():
            raise ValueError(f"NEMAR digest mismatch: {relative}")


def download_ranged(source, root, relative, size, connections=32, chunk=4 * 1024 * 1024, patience_s=8, attempts=60):
    """Fetch one large file over parallel byte ranges and require the published SHA-256.

    From Europe the speed of single connections to the US bucket varies from 0.02 to 1 MB/s, so a connection that has not
    finished its range after `patience_s` is replaced and the range continues at the same byte.
    """
    dest, url = root / relative, f"{source}/{quote(relative, safe='/')}"
    with urlopen(Request(url, method="HEAD"), timeout=60) as response:
        etag = response.headers.get("ETag", "").strip('"')
    if not etag.startswith("sha256:"):
        raise ValueError(f"No published digest for {relative}")
    with urlopen(Request(url, headers={"Range": "bytes=0-0"}), timeout=60) as response:
        url = response.geturl()

    def fetch(start):
        want, data, error = min(chunk, size - start), bytearray(), None
        for _ in range(attempts):
            opened = time.monotonic()
            try:
                headers = {"Range": f"bytes={start + len(data)}-{start + want - 1}"}
                with urlopen(Request(url, headers=headers), timeout=patience_s) as response:
                    if response.status != 206:
                        raise ValueError(f"Range request was ignored for {relative}")
                    while time.monotonic() - opened < patience_s and (part := response.read1(65536)):
                        data += part
            except (OSError, HTTPException) as failure:
                error = failure
                time.sleep(0.5)
            if len(data) == want:
                return data
        raise ValueError(f"Incomplete NEMAR download: {relative} at byte {start}: {error!r}")

    checksum = hashlib.sha256()
    with ThreadPoolExecutor(connections) as pool, _new_file(dest) as stream:
        for data in pool.map(fetch, range(0, size, chunk)):
            stream.write(data)
            checksum.update(data)
        if checksum.hexdigest() != etag[7:]:
            raise ValueError(f"NEMAR digest mismatch: {relative}")


def _crc32(path):
    crc = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            crc = zlib.crc32(chunk, crc)
    return crc


def _extract_images(root, archive_path, stimuli):
    with ZipFile(archive_path) as archive:
        members = {}
        for info in archive.infolist():
            if info.filename in members:
                raise ValueError(f"{archive_path}: duplicate ZIP member {info.filename}")
            members[info.filename] = info
        selected = [(stim, members.get(stim.archive_member)) for stim in stimuli]
        if not selected or any(info is None or info.is_dir() or not info.file_size for _, info in selected):
            raise ValueError(f"{archive_path}: incomplete published stimulus mapping")
        for stim, info in selected:
            # Never extract arbitrary ZIP member paths; destinations are validated BIDS aliases.
            destination = root / stim.image_file
            if destination.is_file() and destination.stat().st_size == info.file_size:
                if _crc32(destination) == info.CRC:
                    continue
            if destination.exists() or destination.is_symlink():
                raise ValueError(f"Existing image does not match the published archive: {destination}")
            with archive.open(info) as source, _new_file(destination) as out:
                shutil.copyfileobj(source, out, length=1024 * 1024)


def acquire(root, plan, mode):
    root = Path(root)
    paths = plan["metadata"] + (plan["payload"] if mode == "full" else [])
    sizes = _published_sizes(plan["source"], paths)
    for rel in plan["metadata"]:
        _download(plan["source"], root, rel, sizes[rel])
    check_release(root)
    if mode == "full":
        stimuli = stimulus_index(root, include_official_test="stimuli/test_images.zip" in plan["payload"])
        def fetch(rel):
            _download(plan["source"], root, rel, sizes[rel])

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(fetch, plan["payload"]))
        for rel in plan["payload"]:
            if rel.endswith(".zip"):
                prefix = "stim-train" if rel == "stimuli/training_images.zip" else "stim-test"
                _extract_images(root, root / rel, (stim for key, stim in stimuli.items() if key.startswith(prefix)))
    return {"metadata_files": len(plan["metadata"]), "payload_files": len(paths) - len(plan["metadata"]),
            "published_file_bytes": sum(sizes.values())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("data/things_eeg2/nm000232"))
    parser.add_argument("--subject", default=SUBJECT, help="THINGS-EEG2 subject ID (e.g. sub-01, sub-02)")
    parser.add_argument("--holdout", default="ses-04/task-train_run-05",
                        help="Default development holdout recording as session/run")
    parser.add_argument("--acquire", choices=["metadata", "full"], help="Omit for a no-network JSON plan.")
    parser.add_argument("--verify-inventory", action="store_true",
                        help="Query the NEMAR release directory listing to verify all planned files exist.")
    parser.add_argument("--include-official-test", action="store_true",
                        help="Explicitly include official test resources; excluded by default.")
    args = parser.parse_args(argv)
    holdout = tuple(args.holdout.split("/"))
    if len(holdout) != 2:
        parser.error("--holdout must have the form session/run")
    plan = acquisition_plan(args.subject, include_official_test=args.include_official_test,
                            holdout=holdout)
    plan["root"] = str(args.root.resolve())
    if args.verify_inventory and not args.acquire:
        sizes = _published_sizes(plan["source"], plan["metadata"] + plan["payload"])
        plan["verified_inventory"] = {
            "files": len(sizes), "published_file_bytes": sum(sizes.values()),
        }
    if args.acquire:
        plan["acquisition"] = acquire(args.root, plan, args.acquire)
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
