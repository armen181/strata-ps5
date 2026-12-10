#!/usr/bin/env python3
"""Build pinned public native-title tools locally. Does not contact the console."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    "PS5_Vulkan": "f410e67a0241b3e8edcdbcd2a9b285dfc4a412ed",
    "PS5_PayloadSDK": "b83202be73e930050e00de0f1b4d9ec46c0391bf",
}
SDK_SHA = "8cfbc7cd5811e719eb4f0c47eea668d3dc7b40bc8ab11c4a5031d40c23ec02da"
RUNTIME_SHA = "e6ff45d16adf687855cc3b33b0c8a4132b6504360b221e0a34c7e99fb3ba0036"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(command, **kwargs):
    subprocess.run([str(x) for x in command], check=True, timeout=300, **kwargs)


def prepare(base):
    base = base.resolve()
    for name, revision in PINS.items():
        directory = base / name
        if not (directory / ".git").exists():
            if directory.exists():
                raise ValueError(f"refusing existing non-repository: {directory}")
            directory.mkdir(parents=True)
            run(["git", "init", "-q", directory])
        if subprocess.run(["git", "-C", directory, "cat-file", "-e", revision + "^{commit}"],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
            run(["git", "-C", directory, "fetch", "--depth", "1",
                 f"https://github.com/mihawk-99/{name}.git", revision])
            run(["git", "-C", directory, "checkout", "-q", "--detach", "FETCH_HEAD"])
        actual = subprocess.check_output(["git", "-C", str(directory), "rev-parse", "HEAD"], text=True).strip()
        if actual != revision:
            raise ValueError(f"wrong dependency revision: {directory}: {actual}")
        run(["git", "-C", directory, "diff", "--quiet", "HEAD", "--"])
    vk = base / "PS5_Vulkan"
    cache = vk / ".deps/native"
    cache.mkdir(parents=True, exist_ok=True)
    cached = ROOT / "build-deps/ps5-payload-sdk-v0.42.zip"
    if cached.exists() and not (cache / "ps5-payload-sdk.zip").exists():
        if digest(cached) != SDK_SHA:
            raise ValueError("existing payload SDK archive hash mismatch")
        shutil.copyfile(cached, cache / "ps5-payload-sdk.zip")
    env = dict(os.environ, PS5_PAYLOAD_SDK_FORK=str(base / "PS5_PayloadSDK"), BUILD_JOBS="4")
    run(["bash", vk / "tools/setup-native-dependencies.sh"], env=env)
    run(["make", "-C", vk, "libc"], env=env)
    runtime = vk / "runtime/libc.prx"
    if digest(runtime) != RUNTIME_SHA:
        raise ValueError("clean-room runtime digest mismatch")
    receipt = {"schema": "strata-native-title-toolchain-v1", "source_revisions": PINS,
               "sdk_archive_sha256": SDK_SHA, "runtime_sha256": RUNTIME_SHA,
               "tool_sha256": digest(vk / "build/runtime-shim/ps5-native-tool"),
               "compiler": subprocess.check_output(["clang", "--version"], text=True).splitlines()[0],
               "scope": "Host converter, clean-room runtime and separate title SDK; no GPU driver build or console execution"}
    (base / "toolchain.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "build-deps/title-src")
    args = parser.parse_args()
    print(json.dumps(prepare(args.directory), indent=2))
