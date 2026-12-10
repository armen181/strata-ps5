#!/usr/bin/env bash
# Keep only the GL/EGL API from ps5-opengl, so its bundled RADV/PSBC symbols
# do not collide with the engine's own RADV archive. Same split PS5LM uses.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
sdk=${PS5_PAYLOAD_SDK:-$root/.deps/native/ps5-payload-sdk}
glsdk=$root/.deps/ps5-opengl/current
out=$root/build/gl
mkdir -p "$out"
gllibs=()
while read -r lib; do gllibs+=("$glsdk/lib/$lib"); done < <(sed -n '/GROUP (/,/)/p' "$glsdk/lib/libPS5OpenGL.a" | grep -oE 'lib[a-z0-9_.]+\.a')
[[ ${#gllibs[@]} -gt 0 ]] || { echo "no ps5-opengl libraries in the group" >&2; exit 2; }
"$sdk/bin/llvm-nm" --defined-only -g "$glsdk/lib/libps5_opengl_core33.a" "$glsdk/lib/libglapi_bridge.a" "$glsdk/lib/libglapi.a" 2>/dev/null |
    awk 'NF>=3 && $2 ~ /[TW]/ {print $3}' | grep -E '^(gl|egl)[A-Z]|^ps5_opengl' | sort -u > "$out/api.txt"
[[ -s "$out/api.txt" ]] || { echo "no GL/EGL exports found" >&2; exit 2; }
us=()
while read -r name; do us+=(-u "$name"); done < "$out/api.txt"
"$sdk/bin/ld.lld" -r "${us[@]}" -u ps5_agc_gate2_run --start-group "${gllibs[@]}" --end-group -o "$out/gl_all.o"
"$sdk/bin/llvm-objcopy" --keep-global-symbols="$out/api.txt" "$out/gl_all.o" "$out/gl_api.o"
rm -f "$out/libstrata_gl.a"
"$sdk/bin/llvm-ar" rcs "$out/libstrata_gl.a" "$out/gl_api.o"
echo "GL API archive: $out/libstrata_gl.a"
