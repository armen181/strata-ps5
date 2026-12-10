#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Reproducible native Strata engine title: the UI kit plus our engine, linked
# with the PS5_Vulkan RADV recipe. Run from anywhere; all generated files stay
# in the cache directory (default ps5-native/.cache/engine-build).
#
# Required workspace inputs (or environment overrides):
#   PS5_VULKAN_ROOT       PS5_Vulkan checkout with .deps/native/radv-release
#   PS5_PAYLOAD_SDK       PS5_Vulkan payload SDK (libps5platform.a)
#   PS5_OPENGL_PREFIX     ps5-opengl SDK 1.0.0 (manifest f4b91f67...)
# The kit itself is fetched at the pinned commit below.

set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$here/../.." && pwd)
cache=${STRATA_ENGINE_CACHE:-$root/.cache/engine-build}
kit=$cache/kit
build=$cache/compute
vk=${PS5_VULKAN_ROOT:-$root/build-deps/title-src/PS5_Vulkan}
sdk=${PS5_PAYLOAD_SDK:-$vk/.deps/native/ps5-payload-sdk}
opengl=${PS5_OPENGL_PREFIX:-$root/build-deps/ps5-opengl-sdk-1.0.0/sdk}
headers=${STRATA_VULKAN_HEADERS:-$root/build-deps/Vulkan-Headers/include}
commit=bbe19054ee2e7ec069254775273aeb8846c4bd3e
kit_sha256=786fed8e48b18fc6325fc20a14c7b14fe8c437163390068887299f8df1ae0932
radv_sha256=f0010e15662509c5735968e543fbe70a66a52af2eb70cb584031a39c9f1b4f27
opengl_manifest_sha256=f4b91f672be037fbac3f82494f1225deaf4c227a03f37ac3ffa56abb213b943f
title=PPSA99584
export PS5_CLANG=${PS5_CLANG:-clang}
export USE_CCACHE=${USE_CCACHE:-0}
export PS5_PAYLOAD_SDK="$sdk"

die() { echo "build_engine: $*" >&2; exit 2; }
need_dir() { for p in "$@"; do [[ -d $p ]] || die "missing directory: $p"; done; }
need_file() { for p in "$@"; do [[ -f $p ]] || die "missing file: $p"; done; }

need_dir "$vk" "$sdk" "$opengl" "$headers"
need_file "$sdk/target/lib/libps5platform.a" "$sdk/bin/prospero-clang"
need_file "$vk/tools/radv-link.sh" "$vk/.deps/native/radv-release/lib/libvulkan_radeon.ps5.a"
[[ $(sha256sum "$vk/.deps/native/radv-release/lib/libvulkan_radeon.ps5.a" | cut -d' ' -f1) == "$radv_sha256" ]] ||
    die "RADV archive does not match the pinned hash"
[[ $(sha256sum "$opengl/manifest.sha256" | cut -d' ' -f1) == "$opengl_manifest_sha256" ]] ||
    die "ps5-opengl manifest does not match the pinned hash"

mkdir -p "$cache"
if [[ ! -f $kit/.strata-pin || $(cat "$kit/.strata-pin" 2>/dev/null) != "$commit" ]]; then
    echo "==> [engine] Fetching ps5-homebrew-ui $commit" >&2
    archive=$cache/kit-$commit.tar.gz
    if [[ ! -f $archive ]] || [[ $(sha256sum "$archive" | cut -d' ' -f1) != "$kit_sha256" ]]; then
        rm -f -- "$archive"
        curl -fsSL --retry 3 --max-time 300 \
            "https://codeload.github.com/Phononenom/ps5-homebrew-ui/tar.gz/$commit" -o "$archive"
    fi
    [[ $(sha256sum "$archive" | cut -d' ' -f1) == "$kit_sha256" ]] || die "kit tarball checksum mismatch"
    rm -rf -- "$kit"
    mkdir -p "$kit"
    tar -xzf "$archive" -C "$kit" --strip-components=1
    printf '%s\n' "$commit" > "$kit/.strata-pin"
fi

echo "==> [engine] Building engine libraries for PS5" >&2
cmake -S "$root" -B "$build" \
    -DCMAKE_TOOLCHAIN_FILE="$root/cmake/ps5-toolchain.cmake" \
    -DPS5_NATIVE_TARGET=ON -DPS5_NATIVE_VULKAN_OPERATORS=ON \
    -DPS5_NATIVE_VULKAN_INCLUDE_DIR="$headers" \
    -DCMAKE_BUILD_TYPE=Release > "$cache/configure.log"
cmake --build "$build" --target ps5_native_vulkan ps5_native_storage -j "${STRATA_JOBS:-$(nproc)}" \
    > "$cache/build.log"

echo "==> [engine] Installing the app sources into the kit" >&2
TITLE_ID=$title APP_NAME=Strata CONTENT_SUFFIX=STRATANATIVE0001 make -C "$kit" init >/dev/null
cp "$here/strata.cpp" "$kit/src/concepts/strata.cpp"
cp "$here/strata_live.h" "$kit/src/strata_live.h"
cp "$here/strata_live.cpp" "$kit/src/strata_live.cpp"
python3 - "$kit/src/concepts/concepts.hpp" <<'PY2'
from pathlib import Path
import sys
path = Path(sys.argv[1]); text = path.read_text()
needle = "std::unique_ptr<app::Concept> make_aurora(app::Context &context);"
if "make_strata" not in text:
    text = text.replace(needle, "std::unique_ptr<app::Concept> make_strata(app::Context &context);\n" + needle)
path.write_text(text)
PY2
cat > "$kit/src/concepts/registry.cpp" <<'EOF'
// ps5-homebrew-ui - The list of UI designs, in switcher order.
// SPDX-License-Identifier: GPL-3.0-or-later

#include "concepts/concepts.hpp"

namespace hui::app
{

std::span<const ConceptFactory> concept_registry()
{
    static constexpr ConceptFactory kFactories[] = {
        concepts::make_strata,
        concepts::make_dashboard,
    };
    return kFactories;
}

} // namespace hui::app
EOF
cp "$here/engine_thread.cpp" "$kit/src/strata_engine_thread.cpp"
# Compile-time identifier for /health and every performance response. It covers
# the two engine archives and the app/runtime sources that are actually built
# into this title, not just the eboot hash recorded afterwards.
build_id=$( { sha256sum "$build/libps5_native_vulkan.a" "$build/libps5_native_storage.a" \
    "$here/engine_thread.cpp" "$here/strata_live.cpp" "$here/strata_live.h" \
    "$here/engine_shims.c" "$here/app_heap.c"; } | sha256sum | cut -c1-16 )
cat > "$kit/src/strata_build_id.h" <<EOF
// Generated by build_engine.sh; do not edit.
#pragma once
#define STRATA_NATIVE_BUILD_ID "$build_id"
EOF
cp "$here/engine_shims.c" "$kit/src/runtime/runtime_shims.c"
cp "$here/app_heap.c" "$kit/src/runtime/app_heap.c"
cp "$here/build_gl_api.sh" "$kit/tools/build_gl_api.sh"
cp "$here/kit_build_engine.sh" "$kit/tools/build.sh"
chmod +x "$kit/tools/build_gl_api.sh" "$kit/tools/build.sh"

python3 - "$kit/Makefile" "$kit/src/main.cpp" <<'PY'
from pathlib import Path
import sys
makefile = Path(sys.argv[1]); text = makefile.read_text()
old = "override APP_STATIC_ARCHIVES := $(strip .deps/ps5-opengl/libps5opengl-group.a $(APP_STATIC_ARCHIVES))"
new = "override APP_STATIC_ARCHIVES := $(strip $(APP_STATIC_ARCHIVES))"
if old in text:
    makefile.write_text(text.replace(old, new, 1))
main = Path(sys.argv[2]); text = main.read_text()
if 'strata_start_engine' not in text:
    text = text.replace("int main()\n{", 'extern "C" void strata_start_engine();\n\nint main()\n{', 1)
    text = text.replace("std::int64_t last_frame_start = sys::monotonic_us();\n    for (;;)",
                        "std::int64_t last_frame_start = sys::monotonic_us();\n    bool engine_started = false;\n    for (;;)", 1)
    text = text.replace('''            sys::log("[HUI] ready splash_hidden=%d", hidden ? 1 : 0);''',
'''            sys::log("[HUI] ready splash_hidden=%d", hidden ? 1 : 0);
            if (!engine_started)
            {
                engine_started = true;
                strata_start_engine();
            }''', 1)
    main.write_text(text)
PY

rm -rf "$kit/third_party/engine" "$kit/third_party/vulkan"
mkdir -p "$kit/third_party/engine/include"
ln -s "$root/include/ps5_native" "$kit/third_party/engine/include/ps5_native"
ln -s "$build/reader-override/strata" "$kit/third_party/engine/include/strata"
ln -s "$headers" "$kit/third_party/vulkan"
cp "$build/libps5_native_vulkan.a" "$build/libps5_native_storage.a" "$kit/third_party/engine/"
cp "$vk/.deps/native/radv-release/lib/libvulkan_radeon.ps5.a" "$kit/third_party/engine/"

echo "==> [engine] Preparing ps5-opengl and linking the RADV title" >&2
PS5_OPENGL_PREFIX="$opengl" make -C "$kit" opengl >> "$cache/opengl.log" 2>&1
STRATA_ENGINE_RADV=1 PS5_VULKAN_ROOT="$vk" PS5_PAYLOAD_SDK="$sdk" PS5_OPENGL_PREFIX="$opengl" \
    APP_STATIC_ARCHIVES='build/gl/libstrata_gl.a third_party/engine/libps5_native_vulkan.a third_party/engine/libps5_native_storage.a' \
    make -C "$kit" app >> "$cache/app.log" 2>&1

app=$kit/dist/$title
[[ -f $app/eboot.bin ]] || die "build produced no $app/eboot.bin"
eboot_sha=$(sha256sum "$app/eboot.bin" | cut -d' ' -f1)
eboot_size=$(stat -c %s "$app/eboot.bin")

python3 - "$app/build-manifest.json" <<PY
import hashlib, json, subprocess, sys
from pathlib import Path
root = Path("$root")
def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
def git_rev(path):
    try: return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    except Exception: return ""
manifest = {
    "schema": "strata-native-engine-build-v1",
    "title_id": "$title",
    "kit": {"commit": "$commit", "tarball_sha256": "$kit_sha256", "path": "$kit"},
    "ps5_vulkan": {"revision": git_rev(Path("$vk")), "radv_sha256": "$radv_sha256"},
    "payload_sdk": {"path": "$sdk"},
    "ps5_opengl": {"path": "$opengl", "manifest_sha256": "$opengl_manifest_sha256"},
    "engine_libs": {
        "vulkan": sha(Path("$build/libps5_native_vulkan.a")),
        "storage": sha(Path("$build/libps5_native_storage.a")),
    },
    "sources": {str(p.relative_to(root)): sha(p) for p in sorted(Path("$here").glob("*.c*")) if p.is_file()},
    "eboot": {"path": str(Path("$app/eboot.bin")), "sha256": "$eboot_sha", "bytes": int("$eboot_size")},
    "compiler": {
        "host": subprocess.check_output(["${PS5_CLANG}", "--version"], text=True).splitlines()[0],
        "target": subprocess.check_output(["$sdk/bin/prospero-clang", "--version"], text=True).splitlines()[0],
    },
}
Path(sys.argv[1]).write_text(json.dumps(manifest, indent=2) + "\\n")
PY
printf '%s\n' "engine title: $app" "eboot sha256: $eboot_sha" "eboot bytes: $eboot_size" "manifest: $app/build-manifest.json"
