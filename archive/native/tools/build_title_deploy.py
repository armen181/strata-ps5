#!/usr/bin/env python3
"""Build create-only title installer and launcher payloads. Does not send them."""
import argparse
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
from setup_title_tools import digest
from build_payloads import elf_identity

ROOT = Path(__file__).resolve().parents[1]


def build(title_build, sdk, output=None, previous_title_build=None, launch_method="lnc-foreground", param=None):
    if launch_method not in ("lnc-foreground", "system-service-login"):
        raise ValueError("unsupported launch method")
    title_build = title_build.resolve()
    sdk = sdk.resolve()
    param = Path(param).resolve() if param else (ROOT / "title/param.json")
    manifest = json.loads((title_build / "build.json").read_text())
    title = manifest["title_id"]
    if title != json.loads(param.read_text())["titleId"] or title == "PPSA99000":
        raise ValueError("unrecognized title identity")
    app = title_build / "title" / title
    files = manifest["files_sha256"]
    if not {"eboot.bin", "sce_module/libc.prx", "sce_sys/param.json"} <= set(files):
        raise ValueError("incomplete title manifest")
    out = output.resolve() if output else title_build / "deploy"
    out.mkdir(exist_ok=False)
    header = ["#include <stddef.h>",
              "struct title_file { const char *name; const unsigned char *data; size_t bytes; const char *sha256; };",
              '#include "title_config.h"',
              '#define STRATA_INSTALL_PARENT "/data/homebrew"',
              '#define STRATA_INSTALL_ROOT "/data/homebrew/" STRATA_TITLE_ID']
    assembly = ['.section .rodata,"a",@progbits']
    entries = []
    for i, (name, expected) in enumerate(sorted(files.items())):
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or len(path.parts) > 2 or "\\" in name:
            raise ValueError("invalid title file path")
        source = app / name
        if source.is_symlink() or not source.is_file() or digest(source) != expected:
            raise ValueError(f"title artifact changed: {name}")
        symbol = f"strata_asset_{i}"
        header.append(f"extern const unsigned char {symbol}[];")
        assembly.extend([f".global {symbol}", f"{symbol}:", ".incbin " + json.dumps(str(source))])
        entries.append("{" + json.dumps(name) + f", {symbol}, {source.stat().st_size}, " + json.dumps(expected) + "}")
    header.append("static const struct title_file title_files[] = {" + ",\n".join(entries) + "};")
    (out / "title_install_config.h").write_text("\n".join(header) + "\n")
    (out / "assets.S").write_text("\n".join(assembly) + '\n.section .note.GNU-stack,"",@progbits\n')
    env = dict(os.environ, PS5_PAYLOAD_SDK=str(sdk))
    compiler = sdk / "bin/prospero-clang"
    commands = [
        [compiler, "-c", out / "assets.S", "-o", out / "assets.o"],
        [compiler, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-I", ROOT / "include", "-I", out,
         "-I", title_build, ROOT / "src/title_install.c", out / "assets.o", "-o", out / "install.elf"],
        [compiler, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-I", title_build,
         "-DSTRATA_LAUNCH_SYSTEM_SERVICE_LOGIN=" + str(int(launch_method == "system-service-login")),
         ROOT / "src/title_launch.c", "-lSceSystemService", "-lSceUserService", "-o", out / "launch.elf"],
        [compiler, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-I", title_build,
         ROOT / "src/title_status.c", "-o", out / "status.elf"],
    ]
    for command in commands:
        subprocess.run([str(x) for x in command], env=env, check=True, timeout=120)
    receipt = {"schema": "strata-native-title-deployment-build-v1", "title_id": title, "build_id": manifest["build_id"],
               "files_sha256": files, "title_build_sha256": digest(title_build / "build.json"),
               "sources_sha256": {str(p.relative_to(ROOT)): digest(p) for p in
                                  [ROOT / "tools/build_title_deploy.py", ROOT / "src/title_install.c", ROOT / "src/title_launch.c", ROOT / "src/title_status.c",
                                   ROOT / "include/ps5_native/sha256.h"]},
               "installer": elf_identity(out / "install.elf"), "launcher": elf_identity(out / "launch.elf"),
               "status_probe": elf_identity(out / "status.elf"),
               "console_deployed": False}
    receipt["launch_method"] = launch_method
    if previous_title_build:
        previous_title_build = previous_title_build.resolve()
        previous = json.loads((previous_title_build / "build.json").read_text())
        if previous['title_id'] != title or previous['build_id'] == manifest['build_id']:
            raise ValueError('previous title must be a distinct build of this same title')
        rows = []
        for name, expected in sorted(previous['files_sha256'].items()):
            path = PurePosixPath(name)
            if path.is_absolute() or '..' in path.parts or len(path.parts) > 2 or '\\' in name:
                raise ValueError('invalid previous-title file path')
            source = previous_title_build / 'title' / title / name
            if source.is_symlink() or not source.is_file() or digest(source) != expected:
                raise ValueError('previous-title artifact changed: ' + name)
            rows.append('{' + json.dumps(name) + ', ' + str(source.stat().st_size) + ', ' + json.dumps(expected) + '}')
        (out / 'title_previous_config.h').write_text(
            '#define STRATA_PREVIOUS_BUILD_ID ' + json.dumps(previous['build_id']) + '\n' +
            'struct title_expected_file { const char *name; size_t bytes; const char *sha256; };\n' +
            'static const struct title_expected_file previous_files[] = {' + ',\n'.join(rows) + '};\n')
        command = [compiler, '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror', '-I', ROOT / 'include', '-I', out,
                   '-I', title_build, ROOT / 'src/title_update.c', out / 'assets.o', '-lSceSystemService', '-o', out / 'update.elf']
        subprocess.run([str(x) for x in command], env=env, check=True, timeout=120)
        receipt['updater'] = elf_identity(out / 'update.elf')
        receipt['previous_title_build_sha256'] = digest(previous_title_build / 'build.json')
        receipt['previous_build_id'] = previous['build_id']
        receipt['sources_sha256']['src/title_update.c'] = digest(ROOT / 'src/title_update.c')
    (out / "build.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--title-build", required=True, type=Path)
    parser.add_argument("--sdk", type=Path, default=ROOT / "build-deps/ps5-payload-sdk")
    parser.add_argument("--output", type=Path, help="new output directory (default: title-build/deploy)")
    parser.add_argument("--previous-title-build", type=Path, help="also build a verified updater from this exact previous build, retaining its backup")
    parser.add_argument("--launch-method", choices=["lnc-foreground", "system-service-login"], default="lnc-foreground")
    parser.add_argument("--param", type=Path, help="title param.json (diagnostic builds may use another title identity)")
    args = parser.parse_args()
    build(args.title_build, args.sdk, args.output, args.previous_title_build, args.launch_method, args.param)
