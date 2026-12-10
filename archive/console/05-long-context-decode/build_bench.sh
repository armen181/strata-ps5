#!/bin/bash
# build_bench.sh - round-2 spec 05, task T0: build and run the two microbenchmarks on the console.
#   attn_parity  : ps5_qsa_attn.hip against the engine's qsa_decode_attn_batch (bit parity + time), device and host pools
#   select_bench : the engine's indexer select (scores + top-k) and KV-streaming resolve against the context length
# Both link the base build's own archives, so the engine's kernels are the exact device code the engine runs.
# Usage (on the console, in this folder copied to /data/build/q38-iq3s-rebuild-20261110/05-long-context-decode/):
#   python3 ../q38_serve_v2.py stop
#   flock -w 900 /data/bench/bench.lock bash build_bench.sh run > /data/build/q38-r2s05-t0.log 2>&1
#   (afterwards start the served config again: python3 ../q38_serve_v2.py start --config ../best6.json --host 0.0.0.0 --warm)
set -euo pipefail
cd "$(dirname "$0")"
BASE=/data/build/Strata-q38-serve-20261104
BB=$BASE/build-hip-mmq-gfx1013
CXX=/opt/rocm/bin/amdclang++
export LD_LIBRARY_PATH=/home/ps5/compat:/home/ps5/opt/rocblas-gfx1013/lib:/opt/rocm/lib
unset LD_PRELOAD
FLAGS=(-O3 -std=c++20 --offload-arch=gfx1013 -D__HIP_PLATFORM_AMD__=1 -DSTRATA_USE_HIP=1 -I"$BASE/include")
LIBS=(-Wl,--start-group "$BB/libstrata_kernels.a" "$BB/libstrata_core.a" "$BB/libstrata_kernels_cpu.a"
      "$BB/ggml/src/libggml-cpu.a" "$BB/ggml/src/libggml-base.a" -Wl,--end-group
      /opt/rocm/lib/libamdhip64.so -lm -lpthread)   # an unresolved symbol: add the archive that defines it (nm -C)
# 1. the kernel object, exactly as patch qsa-attn compiles it (also prints its VGPRs, LDS and occupancy)
$CXX -O3 -std=c++20 --offload-arch=gfx1013 -fPIC -D__HIP_PLATFORM_AMD__=1 -x hip -c ps5_qsa_attn.hip \
     -o ps5-qsa-attn.o -Rpass-analysis=kernel-resource-usage 2>&1 | grep -E 'Function Name|VGPRs:|Occupancy|LDS Size|Spill' || true
for nc in 4 8; do   # the variants the microbenchmark can compare (the patch builds PS5_ATTN_NC=2)
  $CXX -O3 -std=c++20 --offload-arch=gfx1013 -fPIC -D__HIP_PLATFORM_AMD__=1 -DPS5_ATTN_NC=$nc -x hip -c ps5_qsa_attn.hip \
       -o ps5-qsa-attn-nc$nc.o
done
# 2. the benches
$CXX "${FLAGS[@]}" -x hip -c attn_parity.hip -o attn_parity.o
$CXX "${FLAGS[@]}" -x hip -c select_bench.hip -o select_bench.o
$CXX --offload-arch=gfx1013 attn_parity.o ps5-qsa-attn.o "${LIBS[@]}" -o attn_parity
for nc in 4 8; do $CXX --offload-arch=gfx1013 attn_parity.o ps5-qsa-attn-nc$nc.o "${LIBS[@]}" -o attn_parity_nc$nc; done
$CXX --offload-arch=gfx1013 select_bench.o "${LIBS[@]}" -o select_bench
echo "built: attn_parity attn_parity_nc4 attn_parity_nc8 select_bench"
if [ "${1:-}" = run ]; then
  export HSA_ENABLE_SDMA=0 GPU_MAX_HW_QUEUES=1
  echo "== attn_parity (PRE75, merge v1: what best6 runs)"; STRATA_ATTN_PRE75=1 ./attn_parity 7
  echo "== attn_parity (PRE75, merge v2: design A0)";      STRATA_ATTN_PRE75=1 STRATA_ATTN_MERGE_V2=1 ./attn_parity 7
  echo "== attn_parity NC=4";                              STRATA_ATTN_PRE75=1 ./attn_parity_nc4 7
  echo "== attn_parity NC=8";                              STRATA_ATTN_PRE75=1 ./attn_parity_nc8 7
  echo "== select_bench";                                  ./select_bench
fi
