#!/usr/bin/env python3
"""Prepare the public homebrew SDK locally; never contacts or deploys to a PS5."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import urllib.request
import zipfile

URL = "https://github.com/ps5-payload-dev/sdk/releases/download/v0.42/ps5-payload-sdk.zip"
SHA256 = "8cfbc7cd5811e719eb4f0c47eea668d3dc7b40bc8ab11c4a5031d40c23ec02da"
ROOT = Path(__file__).resolve().parents[1]


def prepare(directory):
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / "ps5-payload-sdk-v0.42.zip"
    if not archive.exists():
        descriptor, name = tempfile.mkstemp(prefix="sdk-", suffix=".download", dir=directory)
        import os
        try:
            with os.fdopen(descriptor, "wb") as target, urllib.request.urlopen(URL, timeout=30) as source:
                shutil.copyfileobj(source, target)
            if hashlib.sha256(Path(name).read_bytes()).hexdigest() != SHA256:
                raise ValueError("SDK archive checksum mismatch")
            os.link(name, archive)
        finally:
            Path(name).unlink(missing_ok=True)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        raise ValueError("existing SDK archive differs from the pinned checksum")
    sdk = directory / "ps5-payload-sdk"
    with zipfile.ZipFile(archive) as source:
        for item in source.infolist():
            path = Path(item.filename)
            if path.is_absolute() or ".." in path.parts or path.parts[0] != "ps5-payload-sdk":
                raise ValueError("invalid SDK archive path")
        if not sdk.exists():
            with tempfile.TemporaryDirectory(prefix="sdk-extract-", dir=directory) as temporary:
                source.extractall(temporary)
                (Path(temporary) / "ps5-payload-sdk").rename(sdk)
        # Also accept the exact, previously extracted archive, without overwriting
        # somebody's SDK fork or a modified local header.
        for item in source.infolist():
            if item.is_dir():
                continue
            path = directory / item.filename
            if not path.is_file() or path.read_bytes() != source.read(item):
                raise ValueError(f"SDK file differs from the pinned archive: {item.filename}")
    for path in (sdk / "bin").iterdir():
        if path.is_file():
            path.chmod(path.stat().st_mode | 0o111)
    receipt = {
        "sdk": "public ps5-payload-sdk v0.42",
        "url": URL,
        "archive_sha256": SHA256,
        "directory": str(sdk.resolve()),
        "limits": "Compile inputs only. No console execution, title runtime, GPU backend or SDK fork patches tested.",
    }
    (sdk / ".strata-sdk-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "build-deps")
    args = parser.parse_args()
    try:
        print(json.dumps(prepare(args.directory), indent=2))
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
