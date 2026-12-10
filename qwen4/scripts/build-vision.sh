#!/bin/bash
# Build Strata's picture reader (terminal/tools/vision, unpatched upstream code) for gfx1013 and install its wrapper.
#   build-vision.sh            -> /data/build/q4/build-vision-hip-gfx1013/bin/strata-vision-hip + strata-vision-hip-ps5
# Run after build-engine.sh (it uses the same source tree). A few minutes.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
S=${SRC:-/data/build/q4/Strata-v0229}/terminal/tools/vision
B=${B:-/data/build/q4/build-vision-hip-gfx1013}
export LD_LIBRARY_PATH="$HOME/compat:/opt/rocm/lib"         # ROCm's ld.lld needs ~/compat/libxml2.so.2
export PATH=/opt/rocm/bin:/opt/rocm/llvm/bin:$PATH
cmake -S "$S" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_VISION_HIP=ON -DSTRATA_VISION_HIP_ARCHS=gfx1013 \
  -DSTRATA_PORTABLE=OFF -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang -DCMAKE_PREFIX_PATH=/opt/rocm
cmake --build "$B" -j "${JOBS:-8}"
install -m 755 "$HERE/strata-vision-hip-ps5" "$B/strata-vision-hip-ps5"
ls -la "$B/bin/strata-vision-hip" "$B/strata-vision-hip-ps5"
