#!/bin/bash
# Get Strata v0.2.29, apply the PS5 patch and build the engine for gfx1013 (on the PS5, as ps5; ~25 min).
#   build-engine.sh            -> /data/build/q4/Strata-v0229 (source, also the server's Python), /data/build/q4/build-engine-gfx1013/strata
# Needs ROCm 7.2.4 and ~/compat (docs/04-rocm.md). Stop the server first: the build needs the RAM.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
SRC=${SRC:-/data/build/q4/Strata-v0229}
B=${B:-/data/build/q4/build-engine-gfx1013}
PATCH=$HERE/../ps5-qwen4-strata-v0229.patch
V0229=3f72fa282604d2405e00a73c928c5076bc0c0df0           # github.com/Niko1221/Strata tag v0.2.29
if [ ! -d "$SRC" ]; then
  git clone https://github.com/Niko1221/Strata.git "$SRC"
  git -C "$SRC" checkout -q $V0229
  git -C "$SRC" apply "$PATCH"
  echo "patched: $(git -C "$SRC" status --short | wc -l) files changed"
elif git -C "$SRC" rev-parse -q --verify HEAD >/dev/null 2>&1 && git -C "$SRC" apply --check "$PATCH" 2>/dev/null; then
  echo "$SRC exists without the patch: applying it"; git -C "$SRC" apply "$PATCH"
else
  echo "$SRC exists: building it as it is"
fi
export LD_LIBRARY_PATH="$HOME/compat:/opt/rocm/lib"
export PATH=/opt/rocm/bin:/opt/rocm/llvm/bin:$PATH
cmake -S "$SRC/engine" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1013 \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm \
  -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang \
  -DCMAKE_PREFIX_PATH=/opt/rocm "$@"
time cmake --build "$B" --target strata -j "${JOBS:-10}"
ls -la "$B/strata"
