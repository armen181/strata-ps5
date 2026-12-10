#!/usr/bin/env python3
"""Snapshot and cross-build Strata's unchanged IQ2_XS expert CPU kernels."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
from build_payloads import elf_identity
from setup_title_tools import digest
from snapshot_gguf import prepare as prepare_gguf

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ["src/kernels/cpu/iq_avx2.cpp", "src/kernels/cpu/iq_avx2_rows.inl",
          "include/strata/kernels/cpu/iq_avx2.hpp", "include/strata/kernels/cpu/expert_layout.hpp",
          "include/strata/kernels/cpu/expert.hpp", "include/strata/kernels/cpu/native_expert.hpp",
          "include/strata/core/geometry.hpp",
          "include/strata/artifact/model_family.hpp",
          "third_party/ggml/ggml-common.h"]


def build(args):
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    snapshot = out / "source-snapshot"
    hashes = {}
    inputs = INPUTS + (["include/strata/artifact/gguf_reader.hpp", "include/strata/artifact/gguf_split.hpp"] if args.model_shard else [])
    for name in inputs:
        path = snapshot / name
        path.parent.mkdir(parents=True, exist_ok=True)
        data = (ROOT.parent / name).read_bytes()
        path.write_bytes(data); hashes[name] = digest(path)
    shutil.copyfile(ROOT / "src/cpu_iq2_check.cpp", out / "cpu_iq2_check.cpp")
    compiler = str(args.sdk.resolve() / "bin/prospero-clang++") if not args.host else args.compiler
    common = [compiler, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-ffunction-sections", "-fdata-sections",
              "-I", str(snapshot / "include"), "-I", str(snapshot / "third_party/ggml")]
    if args.model_shard:
        if not args.model_shard.endswith('.gguf'):
            raise ValueError('real-weight check requires a complete .gguf shard, never a .part file')
        common.extend(['-DSTRATA_CPU_REAL_SHARD=' + json.dumps(args.model_shard), '-fexceptions', '-fcxx-exceptions', '-frtti'])
        reader_override = prepare_gguf(out / 'reader-override')
        common[1:1] = ['-I', str(out / 'reader-override')]
    commands = [common + ["-mavx2", "-mfma", "-mf16c", "-DSTRATA_AVXVNNI=0", "-c",
                         str(snapshot / "src/kernels/cpu/iq_avx2.cpp"), "-o", str(out / "iq_avx2.o")],
                common + ["-c", str(out / "cpu_iq2_check.cpp"), "-o", str(out / "check.o")],
                [compiler, str(out / "check.o"), str(out / "iq_avx2.o"), "-Wl,--gc-sections", "-o", str(out / "cpu-iq2-check.elf")]]
    for command in commands:
        subprocess.run(command, check=True, timeout=120)
    receipt = {"schema": "strata-native-cpu-iq2-build-v1", "host_build": args.host,
               "strata_sources_sha256": hashes, "check_source_sha256": digest(out / "cpu_iq2_check.cpp"),
               "recipe_sha256": digest(Path(__file__)), "commands": commands,
               "elf": elf_identity(out / "cpu-iq2-check.elf"), "console_executed": False,
               "scope": "Unchanged Strata AVX2 IQ2_XS rows and gate/up; synthetic scalar comparison, not inference"}
    if args.model_shard:
        receipt['reader_override'] = reader_override
        receipt['model_shard'] = args.model_shard
        receipt['scope'] = 'Synthetic IQ2_XS checks plus bounded mixed IQ256 expert rows from one complete shard; no complete model admission or inference'
    (out / "build.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({k: v for k, v in receipt.items() if k != "commands"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sdk", type=Path, default=ROOT / "build-deps/ps5-payload-sdk")
    parser.add_argument("--host", action="store_true")
    parser.add_argument("--compiler", default="clang++")
    parser.add_argument("--model-shard", help="optional complete verified GGUF shard for a bounded real-weight CPU arithmetic check")
    build(parser.parse_args())
