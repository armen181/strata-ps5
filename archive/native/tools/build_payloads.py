#!/usr/bin/env python3
"""Cross-link our own native payloads; this script never deploys to a console."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
from snapshot_gguf import prepare as prepare_gguf

ROOT = Path(__file__).resolve().parents[1]


def elf_identity(path):
    data = path.read_bytes()
    if len(data) < 64 or data[:7] != b"\x7fELF\x02\x01\x01":
        raise ValueError("expected ELF64 little-endian executable")
    kind, machine = struct.unpack_from("<HH", data, 16)
    if kind not in (2, 3) or machine != 62:
        raise ValueError("expected x86-64 executable or PIE")
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "type": kind, "machine": machine}


def build(args):
    sdk = args.sdk.resolve()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    kind = args.kind
    sources = {"info": "src/native_info.c", "environment": "src/native_environment.c", "app-api": "src/native_app_api.c", "disk-info": "src/native_disk_info.c",
               "model-check": "src/model_check.cpp", "model-plan": "src/model_plan.cpp", "http-probe": "src/native_http_probe.c",
               "model-receiver": "src/native_model_receiver.c",
               "download-status": "src/native_download_status.c",
               "expert-stream": "tests/test_expert_stream.cpp", "qsa-state": "tests/test_qsa_state.cpp",
               "ple-state": "tests/test_ple_state.cpp", "replay": "src/native_replay.cpp"}
    source = ROOT / sources[kind]
    target = out / f"strata-native-{kind}.elf"
    if kind in ("info", "environment", "app-api", "disk-info", "http-probe", "model-receiver", "download-status"):
        command = [str(sdk / "bin/prospero-clang"), "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", str(source)]
        if kind == "http-probe":
            command.extend(["-lSceSsl", "-lSceHttp2"])
        if kind == "environment":
            command.append("-lSceSystemService")
        if kind in ("model-receiver", "download-status"):
            command.extend(["-I", str(ROOT / "include"), "-I", str(args.transfer_config.resolve().parent)])
    elif kind == "model-check":
        reader_override = prepare_gguf(out / 'reader-override')
        command = [str(sdk / "bin/prospero-clang++"), "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                   "-fexceptions", "-fcxx-exceptions", "-frtti", "-DSTRATA_PS5_NATIVE_TARGET=1",
                   "-DSTRATA_GGUF_BOUNDED_READER=1", "-DSTRATA_GGUF_MAPPING_LIMIT=16777216",
                   "-I", str(out / 'reader-override'),
                   "-I", str(ROOT.parent / "include"), str(source)]
        if args.model_path:
            command.append("-DSTRATA_NATIVE_MODEL_PATH=" + json.dumps(args.model_path))
        command.append("-DSTRATA_NATIVE_TARGET_TYPE=" + str(17 if args.target_quant == "IQ2_XS" else 21))
        if args.diagnostic_fixture:
            command.append("-DSTRATA_NATIVE_DIAGNOSTIC_FIXTURE=1")
    else:
        subprocess.run(["cmake", "--build", str(args.library_build), "--target", "ps5_native_storage", "-j", "4"], check=True, timeout=60)
        command = [str(sdk / "bin/prospero-clang++"), "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                   "-fexceptions", "-fcxx-exceptions", "-frtti", "-DSTRATA_PS5_NATIVE_TARGET=1", "-D_FILE_OFFSET_BITS=64",
                   "-I", str(ROOT / "include"), str(source), str(args.library_build.resolve() / "libps5_native_storage.a")]
        if kind == "model-plan":
            command[1:1] = ["-I", str(args.library_build.resolve() / "reader-override")]
            if args.model_path:
                command.append("-DSTRATA_NATIVE_MODEL_PATH=" + json.dumps(args.model_path))
    command.extend(["-o", str(target)])
    subprocess.run(command, check=True, timeout=60)
    receipt = {"schema": "strata-native-payload-build-v1", "kind": kind,
               "source": str(source.relative_to(ROOT)), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
               "command": command, "elf": elf_identity(target), "deployed": False}
    if kind == "model-check":
        receipt['reader_override'] = reader_override
        receipt["diagnostic_fixture"] = args.diagnostic_fixture
        receipt["model_path"] = args.model_path
        receipt["target_quantization"] = args.target_quant
        receipt["strata_headers_sha256"] = {
            str(p.relative_to(ROOT.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [ROOT.parent / "include" / h for h in (
                "strata/artifact/gguf_reader.hpp", "strata/artifact/gguf_split.hpp",
                "strata/artifact/model_family.hpp", "strata/core/geometry.hpp")]
        }
    if kind in ("model-receiver", "download-status"):
        receipt["transfer_config_sha256"] = hashlib.sha256(args.transfer_config.read_bytes()).hexdigest()
        receipt["sha256_header_sha256"] = hashlib.sha256((ROOT / "include/ps5_native/sha256.h").read_bytes()).hexdigest()
    if kind in ("replay", "expert-stream", "model-plan", "qsa-state", "ple-state"):
        archive = args.library_build.resolve() / "libps5_native_storage.a"
        receipt["library_sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
        receipt["public_header_sha256"] = hashlib.sha256((ROOT / "include/ps5_native/replay.hpp").read_bytes()).hexdigest()
        receipt["stream_sources_sha256"] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                            for p in [ROOT / "include/ps5_native/expert_stream.hpp",
                                                      ROOT / "src/expert_stream.cpp", ROOT / "src/expert_layout.cpp"]}
        if kind == "qsa-state":
            receipt["qsa_sources_sha256"]={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                [ROOT / "src/qsa_state.cpp",ROOT / "include/ps5_native/qsa_state.hpp",ROOT / "tests/qsa_state_cases.hpp"]}
        if kind in ("ple-state", "model-plan"):
            receipt["ple_sources_sha256"]={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                [ROOT / "src/ple_state.cpp",ROOT / "include/ps5_native/ple_state.hpp",ROOT / "tests/ple_state_cases.hpp"]}
        if kind == "model-plan":
            receipt["model_path"] = args.model_path
            receipt["reader_override_sha256"] = hashlib.sha256((args.library_build / "reader-override/strata/artifact/gguf_reader.hpp").read_bytes()).hexdigest()
            receipt["model_weights_source_sha256"] = hashlib.sha256((ROOT / "src/model_weights.cpp").read_bytes()).hexdigest()
            receipt["model_weights_header_sha256"] = hashlib.sha256((ROOT / "include/ps5_native/model_weights.hpp").read_bytes()).hexdigest()
            receipt["qsa_header_sha256"] = hashlib.sha256((ROOT / "include/ps5_native/qsa_state.hpp").read_bytes()).hexdigest()
    (out / f"{kind}-build.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path, default=ROOT / "build-deps/ps5-payload-sdk")
    parser.add_argument("--output", type=Path, default=ROOT / "build-payloads")
    parser.add_argument("--kind", choices=["info", "environment", "app-api", "disk-info", "model-check", "model-plan", "qsa-state", "ple-state", "http-probe", "model-receiver", "download-status", "replay", "expert-stream"], default="info")
    parser.add_argument("--transfer-config", type=Path, help="generated transfer_config.h for model-receiver")
    parser.add_argument("--model-path", help="built-in read-only native GGUF path for model-check")
    parser.add_argument("--target-quant", choices=["IQ2_XS", "IQ3_S"], default="IQ2_XS")
    parser.add_argument("--diagnostic-fixture", action="store_true",
                        help="model-check only: create one new 238-byte synthetic GGUF on M.2; not inference")
    parser.add_argument("--library-build", type=Path, default=ROOT / "build-ps5")
    args = parser.parse_args()
    if args.kind in ("model-receiver", "download-status") and (not args.transfer_config or args.transfer_config.name != "transfer_config.h"):
        parser.error("model-receiver/download-status require --transfer-config /path/to/transfer_config.h")
    if args.model_path and args.kind not in ("model-check", "model-plan"):
        parser.error("--model-path requires --kind model-check or model-plan")
    if args.diagnostic_fixture and args.kind != "model-check":
        parser.error("--diagnostic-fixture requires --kind model-check")
    if args.model_path and args.diagnostic_fixture:
        parser.error("choose a model path or the synthetic fixture")
    build(args)


if __name__ == "__main__":
    main()
