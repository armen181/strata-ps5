#!/bin/bash
set -euo pipefail
root=/data/build/q38-serve-20261104
old=/data/build/Strata-q38-cycle-20261104
src=/data/build/Strata-q38-serve-20261104
export TMPDIR="$root/tmp"
mkdir -p "$TMPDIR"
trap 'rc=$?; echo "$rc" > "$root/build.exit"' EXIT
python3 /data/build/q38-admit-20261104/q38_stage_bench.py --check-driver > "$root/prebuild-preflight.json"
git -C "$old" diff --binary > "$root/parent-full.patch"
git -C "$old" worktree add --detach "$src" HEAD
git -C "$src" apply "$root/parent-full.patch"
for rel in include/strata/core/demand_copy.hpp include/strata/core/demand_slots.hpp include/strata/core/aio_completion.hpp src/qwen35/q36_attn.cuh tests/core/file_gpu_stage_test.cpp tests/core/q38_transport_base.cpp; do
  cp "$old/$rel" "$src/$rel"
done
python3 "$root/source.py" "$src"
g++ -std=c++17 -O2 -Wall -Wextra -Werror -pedantic -I"$src/include" "$root/request_frequency_test.cpp" -o "$root/request-frequency-test"
"$root/request-frequency-test"
export LD_LIBRARY_PATH=/home/ps5/compat:/home/ps5/opt/rocblas-gfx1013/lib:/opt/rocm/lib
cmake -S "$src" -B "$src/build-hip-gfx1013" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1013 \
  -DCMAKE_HIP_COMPILER=/opt/rocm/bin/amdclang++ \
  -DCMAKE_PREFIX_PATH='/opt/rocm;/home/ps5/opt/rocblas-gfx1013' \
  -Dhip_DIR=/opt/rocm/lib/cmake/hip -Dhipblas_DIR=/opt/rocm/lib/cmake/hipblas \
  -Drocblas_DIR=/home/ps5/opt/rocblas-gfx1013/lib/cmake/rocblas \
  -DSTRATA_GGML_DIR=/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d \
  -DSTRATA_PREFILL_MMQ=OFF -DSTRATA_BUILD_TESTS=ON
cmake --build "$src/build-hip-gfx1013" --target strata file_gpu_stage_test -j2
STRATA_PS5_DEMAND_DIRECT_IO=1 STRATA_COLD_OVERLAP=0 STRATA_ROUTE_TAIL_SKIP=0 STRATA_VERIFY_DEVICE_PLAN=0 \
  "$src/build-hip-gfx1013/file_gpu_stage_test" /data/build/q38-speed-20261104/transport-fixture
STRATA_PS5_DEMAND_DIRECT_IO=1 STRATA_COLD_OVERLAP=0 STRATA_ROUTE_TAIL_SKIP=0 STRATA_VERIFY_DEVICE_PLAN=0 STRATA_PS5_DEMAND_OVERLAP_SERIAL=1 \
  "$src/build-hip-gfx1013/file_gpu_stage_test" /data/build/q38-speed-20261104/transport-fixture
git -C "$src" diff --binary > "$root/candidate-full.patch"
sha256sum "$src/build-hip-gfx1013/strata" > "$root/binary.sha256"
python3 /data/build/q38-admit-20261104/q38_stage_bench.py --check-driver > "$root/postbuild-preflight.json"
