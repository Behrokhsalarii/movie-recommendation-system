#!/usr/bin/env python3
"""Download and verify the exact MovieLens-100k archive used by this project."""

from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Re-download even if files exist")
    args = parser.parse_args()
    with (ROOT / "configs/base.yaml").open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)["data"]
    raw_dir = ROOT / config["raw_dir"]
    download_dir = ROOT / config["download_dir"]
    archive = download_dir / "ml-100k.zip"
    extracted = raw_dir / "ml-100k"
    if extracted.exists() and not args.force:
        print(f"Dataset already present: {extracted}")
        return
    download_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    if not archive.exists() or args.force:
        import urllib.request

        print(f"Downloading {config['url']}")
        urllib.request.urlretrieve(config["url"], archive)
    actual = sha256(archive)
    if actual != config["sha256"]:
        raise RuntimeError(f"SHA-256 mismatch: expected {config['sha256']}, got {actual}")
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(raw_dir)
    if not (extracted / "u.data").exists():
        raise RuntimeError("Archive did not contain the expected ml-100k/u.data file")
    print(f"Verified SHA-256 {actual}")
    print(f"Dataset ready: {extracted}")


if __name__ == "__main__":
    main()
