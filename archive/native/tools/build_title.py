#!/usr/bin/env python3
"""Cross-build a finite native PS5 admission title; never installs or launches it."""
import argparse
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
from setup_title_tools import PINS, RUNTIME_SHA, digest

ROOT = Path(__file__).resolve().parents[1]


def build(args):
    vk = args.tools.resolve() / "PS5_Vulkan"
    sdk = vk / ".deps/native/ps5-payload-sdk"
    for name, revision in PINS.items():
        repo = args.tools.resolve() / name
        actual = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        if actual != revision:
            raise ValueError(f"unexpected revision: {name}: {actual}")
        subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--"], check=True)
    if (sdk / ".ps5-sdk-revision").read_text().strip() != PINS["PS5_PayloadSDK"]:
        raise ValueError("prepare the pinned title SDK first")
    if digest(vk / "runtime/libc.prx") != RUNTIME_SHA:
        raise ValueError("runtime checksum mismatch")
    radv = vk / ".deps/native/radv-release"
    archive = radv / "lib/libvulkan_radeon.ps5.a"
    if args.gpu_check:
        provenance = (radv / "PROVENANCE.txt").read_text()
        if ("revision: 1ba9874f478657ccf6da72ce55f0260164cc0bd0" not in provenance or
                "sdk: " + PINS["PS5_PayloadSDK"] not in provenance or
                "archive sha256: " + digest(archive) not in provenance):
            raise ValueError("prepare the pinned native RADV release archive first")
    param = json.loads(args.param.read_text())
    title_id = param["titleId"]
    if not re.fullmatch(r"PPSA[0-9]{5}", title_id) or title_id == "PPSA99000":
        raise ValueError("invalid or reserved title ID")
    # All compiled string constants are validated, not shell-expanded.
    callback_ip = str(ipaddress.IPv4Address(args.callback_ip))
    if not 1024 <= args.callback_port <= 65535:
        raise ValueError("callback port must be in 1024..65535")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    obj = out / "obj"; obj.mkdir()
    build_id = secrets.token_hex(12)
    model_path = "/mnt/ext1/strata-native/models/qwen38-iq2-xs/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf"
    values = {"STRATA_TITLE_ID": title_id, "STRATA_TITLE_BUILD_ID": build_id,
              "STRATA_TITLE_CALLBACK_IP": callback_ip, "STRATA_TITLE_MODEL_PATH": model_path}
    (out / "title_config.h").write_text("".join(f"#define {key} {json.dumps(value)}\n" for key, value in values.items()) +
                                       f"#define STRATA_TITLE_CALLBACK_PORT {args.callback_port}\n" +
                                       ("#define STRATA_TITLE_GPU_CHECK 1\n" if args.gpu_check else ""))
    env = dict(os.environ, PS5_PAYLOAD_SDK=str(sdk))
    commands = []

    def run(command):
        command = [str(x) for x in command]; commands.append(command)
        subprocess.run(command, env=env, check=True, timeout=120)

    inputs = [args.main_source, ROOT / "src/runtime.c", vk / "tooling/native/app_crt.cpp"]
    if args.gpu_check:
        run(["cmake", "-S", ROOT, "-B", out / "compute", "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
             "-DCMAKE_TOOLCHAIN_FILE=" + str(ROOT / "cmake/ps5-toolchain.cmake"),
             "-DPS5_NATIVE_VULKAN_OPERATORS=ON", "-DPS5_NATIVE_VULKAN_INCLUDE_DIR=" + str(radv / "include")])
        run(["cmake", "--build", out / "compute", "-j", "4"])
        inputs.extend([vk / "tooling/native/app_cpp_runtime.cpp", ROOT / "tests/test_vulkan_operators.cpp"])
    objects = []
    for source in inputs:
        target = obj / (source.stem + ".o")
        command = ["sh", vk / "tooling/prospero-clang18", "-std=c++20" if source.suffix == ".cpp" else "-std=c11",
             "-O2", "-Wall", "-Wextra", "-Werror", "-fPIC", "-ffunction-sections", "-fdata-sections",
             "-I", ROOT / "include", "-I", out, "-c", source, "-o", target]
        if args.gpu_check:
            command.extend(["-DSTRATA_NATIVE_OPERATOR_LIBRARY=1",
                            "-isystem", radv / "include", "-isystem", ROOT.parent / "third_party/ggml"])
        if source.name == "app_crt.cpp":
            # The clean-room title CRT has no exception/RTTI runtime.
            command.extend(["-fno-exceptions", "-fno-rtti"])
        elif args.gpu_check and source.suffix == ".cpp":
            command.extend(["-fexceptions", "-fcxx-exceptions", "-frtti"])
        run(command)
        objects.append(target)
    extra_objects = []
    extra_archives = []
    extra_dir = out / "extra"
    extra_dir.mkdir(exist_ok=True)
    for source in args.extra_source:
        target = extra_dir / (source.stem + ".o")
        run(["sh", vk / "tooling/prospero-clang18", "-std=c11", "-O2", "-fPIC",
             "-ffunction-sections", "-fdata-sections", "-I", ROOT / "include", "-I", out,
             "-c", source, "-o", target])
        extra_objects.append(target)
    if extra_objects:
        extra_archive = extra_dir / "libtitle_extra.a"
        run([sdk / "bin/llvm-ar", "rcs", extra_archive, *extra_objects])
        extra_archives.append(extra_archive)
    pie = out / "llvm-pie.elf"
    # Explicit SystemService comes before the broad stub list so LoadExec is
    # provided by its actual module, not a different stub with the same symbol.
    stubs = []
    (out / "stubs").mkdir(exist_ok=True)
    for library, source in [("libSceAgc", "agc_canary_link_stub.c"), ("libSceAgcDriver", "agc_driver_canary_link_stub.c")]:
        target = out / "stubs" / (library + ".o")
        run(["sh", vk / "tooling/prospero-clang18", "-std=c11", "-O2", "-fPIC", "-c",
             vk / "vendor/ps5/sdk/stubs" / source, "-o", target])
        stub = out / "stubs" / (library + ".so")
        run([sdk / "bin/prospero-lld", "--shared", "-soname", library + ".prx", "-o", stub, target])
        stubs.extend(["--stub", stub])
    if args.gpu_check:
        run(["bash", ROOT / "tools/link_gpu_title.sh", vk, sdk, archive, out])
    else:
        run([sdk / "bin/prospero-lld", "-T", vk / "tooling/psbc/ps5-pie-unwind.ld",
             "-L", vk / "tooling/native", "--eh-frame-hdr",
             "--exclude-libs=ALL", "-e", "_start", "-o", pie, *objects,
             "--start-group", sdk / "target/lib/libps5platform.a", *extra_archives, "--end-group",
             "--as-needed", sdk / "target/lib/libSceSystemService.so", *sorted((sdk / "target/lib").glob("*.so"))])
    tool = vk / "build/runtime-shim/ps5-native-tool"
    eboot = out / "eboot.elf"
    run([tool, "link", "--in", pie, "--out", eboot, "--stub-dir", sdk / "target/lib",
         *stubs, "--module-sdk", "0x02000009", "--companion-sdk", "0x08050001", "--file-name", "eboot.elf"])
    app = out / "title" / title_id
    (app / "sce_sys").mkdir(parents=True)
    (app / "sce_module").mkdir()
    run([tool, "self", "--sign", "--in", eboot, "--out", app / "eboot.bin", "--magic", "0x1D3D154F"])
    shutil.copyfile(vk / "runtime/libc.prx", app / "sce_module/libc.prx")
    shutil.copyfile(args.param, app / "sce_sys/param.json")
    shutil.copyfile(ROOT / "title/icon0.png", app / "sce_sys/icon0.png")
    shutil.copyfile(ROOT / "title/NOTICE.md", app / "NOTICE.md")
    shutil.copyfile(vk / "LICENSE", app / "PS5_Vulkan-LICENSE.txt")
    shutil.copyfile(vk / "NOTICE.md", app / "PS5_Vulkan-NOTICE.md")
    sdk_source = args.tools.resolve() / "PS5_PayloadSDK"
    shutil.copyfile(sdk_source / "LICENSE", app / "PS5_PayloadSDK-LICENSE.txt")
    if args.gpu_check:
        (app / "RADV-PROVENANCE.txt").write_text((radv / "PROVENANCE.txt").read_text())
        # Mesa's per-file notices are in its exact public source revision.
        (app / "RADV-SOURCES.txt").write_text(
            "Mesa/RADV source and per-file licenses:\n"
            "https://github.com/mihawk-99/PS5_Mesa/tree/1ba9874f478657ccf6da72ce55f0260164cc0bd0\n"
            "Khronos/ggml headers retain their original notices; see the build inputs and Strata third_party/ggml.\n")
        mesa = args.tools.resolve() / "PS5_Mesa"
        notices = [mesa / "docs/license.rst", ROOT.parent / "LICENSE"]
        notices.extend(sorted((mesa / "licenses").glob('*')))
        notices.extend(p for p in sorted((ROOT.parent / "third_party/ggml").glob('*LICENSE*')) if p.is_file())
        (app / "RADV-LICENSES.txt").write_text('\n\n'.join(
            str(p.relative_to(mesa) if p.is_relative_to(mesa) else p.name) + '\n' + p.read_text()
            for p in notices if p.is_file()))
    run([tool, "self", "--inspect", "--file", app / "eboot.bin"])
    run(["bash", vk / "tools/inspect.sh", eboot])
    receipt = {"schema": "strata-native-title-build-v1", "title_id": title_id, "build_id": build_id,
               "callback_ip": callback_ip, "callback_port": args.callback_port,
               "gpu_check": args.gpu_check,
               "source_revisions": PINS, "tool_sha256": digest(tool),
               "sources_sha256": {str(p.relative_to(ROOT)): digest(p) for p in
                                  [ROOT / "src/title_main.c", ROOT / "src/runtime.c", ROOT / "include/ps5_native/runtime.h",
                                   ROOT / "tools/build_title.py", ROOT / "title/param.json", ROOT / "title/icon0.png", ROOT / "title/NOTICE.md"]},
               "files_sha256": {str(p.relative_to(app)): digest(p) for p in sorted(app.rglob("*")) if p.is_file()},
               "commands": commands, "inference_available": False, "console_executed": False}
    if args.gpu_check:
        receipt["radv_archive_sha256"] = digest(archive)
        receipt["gpu_sources_sha256"] = {str(p.relative_to(ROOT)): digest(p) for p in
                                         [ROOT / "tests/test_vulkan_operators.cpp", ROOT / "src/vulkan_compute.cpp",
                                          ROOT / "src/gdn_compute.cpp", ROOT / "include/ps5_native/gdn_compute.hpp",
                                          ROOT / "tests/gdn_pipeline_cases.hpp",
                                          ROOT / "src/dense_compute.cpp", ROOT / "include/ps5_native/dense_compute.hpp",
                                          ROOT / "src/expert_layout.cpp", ROOT / "include/ps5_native/expert_stream.hpp",
                                          ROOT / "src/model_weights.cpp", ROOT / "include/ps5_native/model_weights.hpp",
                                          ROOT / "tests/dense_pipeline_cases.hpp",
                                          ROOT / "src/hc_compute.cpp", ROOT / "include/ps5_native/hc_compute.hpp",
                                          ROOT / "src/gdn_layer_compute.cpp", ROOT / "include/ps5_native/gdn_layer_compute.hpp",
                                          ROOT / "src/qsa_state.cpp", ROOT / "include/ps5_native/qsa_state.hpp",
                                          ROOT / "src/qsa_layer_compute.cpp", ROOT / "include/ps5_native/qsa_layer_compute.hpp",
                                          ROOT / "tests/qsa_layer_cases.hpp",
                                          ROOT / "src/ple_state.cpp", ROOT / "include/ps5_native/ple_state.hpp",
                                          ROOT / "src/ple_layer_compute.cpp", ROOT / "include/ps5_native/ple_layer_compute.hpp",
                                          ROOT / "tests/ple_layer_cases.hpp", ROOT / "tests/ple_state_cases.hpp",
                                          ROOT / "src/moe_compute.cpp", ROOT / "include/ps5_native/moe_compute.hpp",
                                          ROOT / "src/expert_compute.cpp", ROOT / "include/ps5_native/expert_compute.hpp",
                                          ROOT / "src/expert_stream.cpp", ROOT / "tests/model_pipeline_cases.hpp",
                                          ROOT / "tests/mixed_expert_reference.hpp", ROOT / "shaders/quant_rows.comp",
                                          ROOT / "shaders/elementwise.comp", ROOT / "shaders/rms_norm.comp",
                                          ROOT / "shaders/gdn_conv.comp", ROOT / "shaders/gdn_prepare.comp",
                                          ROOT / "shaders/gdn_step.comp", ROOT / "shaders/gdn_norm.comp",
                                          ROOT / "src/qsa_norm_gpu.cpp", ROOT / "include/ps5_native/qsa_norm_gpu.hpp",
                                          ROOT / "src/qsa_scores_gpu.cpp", ROOT / "include/ps5_native/qsa_scores_gpu.hpp",
                                          ROOT / "src/qsa_pool_gpu.cpp", ROOT / "include/ps5_native/qsa_pool_gpu.hpp",
                                          ROOT / "src/qsa_attention_gpu.cpp", ROOT / "include/ps5_native/qsa_attention_gpu.hpp",
                                          ROOT / "src/qsa_rank_gpu.cpp", ROOT / "include/ps5_native/qsa_rank_gpu.hpp",
                                          ROOT / "src/hc_gpu.cpp", ROOT / "include/ps5_native/hc_gpu.hpp",
                                          ROOT / "src/ple_state_gpu.cpp", ROOT / "include/ps5_native/ple_state_gpu.hpp",
                                          ROOT / "shaders/quant_rows_tiled.comp", ROOT / "shaders/qsa_norm_rope.comp",
                                          ROOT / "shaders/qsa_scores.comp", ROOT / "shaders/qsa_pool.comp",
                                          ROOT / "shaders/qsa_attention.comp", ROOT / "shaders/qsa_select.comp",
                                          ROOT / "shaders/hc_norm.comp", ROOT / "shaders/hc_combine.comp", ROOT / "shaders/hc_write.comp",
                                          ROOT / "shaders/ple_state.comp", ROOT / "tests/test_session.cpp",
                                          ROOT / "tools/compile_shaders.py", ROOT / "CMakeLists.txt", ROOT / "tools/snapshot_gguf.py",
                                          ROOT / "include/ps5_native/vulkan_compute.hpp", ROOT / "tools/link_gpu_title.sh"]}
        receipt["gpu_check_components"] = ["quantized_rows", "vector_operators", "synthetic_gdn_sequence_and_state",
                                           "synthetic_dense_residency_and_tiled_reads", "synthetic_hyper_connections",
                                           "synthetic_complete_moe_and_grouped_streaming", "synthetic_complete_gdn_sublayer",
                                           "synthetic_complete_qsa_sublayer_with_cpu_attention_fp32_cache",
                                           "synthetic_complete_qsa_gpu_norm_pool_score_attention",
                                           "synthetic_complete_qsa_gpu_block_selection",
                                           "synthetic_complete_ple_sublayer_with_bounded_sparse_gather",
                                           "synthetic_complete_ple_gpu_state"]
    (out / "build.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({k: v for k, v in receipt.items() if k != "commands"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tools", type=Path, default=ROOT / "build-deps/title-src")
    parser.add_argument("--output", type=Path, default=ROOT / "build-title")
    parser.add_argument("--callback-ip", required=True, help="this workstation's LAN IPv4")
    parser.add_argument("--callback-port", type=int, default=9024)
    parser.add_argument("--gpu-check", action="store_true", help="link pinned native RADV and run finite shader correctness checks")
    parser.add_argument("--main-source", type=Path, default=ROOT / "src/title_main.c",
                        help="title entry source (diagnostic builds may use a minimal main)")
    parser.add_argument("--param", type=Path, default=ROOT / "title/param.json",
                        help="title param.json (diagnostic builds may use another title identity)")
    parser.add_argument("--extra-source", action="append", type=Path, default=[],
                        help="extra C source linked as a local archive (diagnostic compat shims)")
    build(parser.parse_args())
