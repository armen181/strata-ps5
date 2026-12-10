#!/bin/sh
# build_expdec.sh - the tree's own expdec_bench.cpp (the VRAM-expert grouped kernels), compiled against the running
# binary's libstrata_kernels.a in /data/bench/decode-kernels, under the shared lock.
set -e
cd /data/bench/decode-kernels
export LD_LIBRARY_PATH=/home/ps5/compat:/opt/rocm/lib
unset LD_PRELOAD
B=/data/build/Strata-q38-serve-20261104/build-hip-mmq-gfx1013
S=/data/build/Strata-q38-serve-20261104
cp $S/src/kernels/expdec_bench.cpp expdec_bench.hip
flock -w 1500 /data/bench/bench.lock sh -c '
  avail=$(awk "/MemAvailable/ {print int(\$2/1024)}" /proc/meminfo)
  if [ "$avail" -lt 1229 ]; then echo "MemAvailable $avail MiB < 1.2 GB: compile skipped"; exit 3; fi
  timeout 115 /opt/rocm/bin/hipcc --offload-arch=gfx1013 -O3 -std=c++20 -DSTRATA_VERIFY_MAX_T=16 -DSTRATA_USE_HIP=1 \
    -D__HIP_PLATFORM_AMD__=1 -DSTRATA_NATIVE_EXPERTS=1 -I$1/include/strata/hip_compat -I$1/include \
    -include $1/include/strata/hip_compat/cuda_runtime.h -Wno-unused-result -c expdec_bench.hip -o expdec_bench.o &&
  timeout 60 /opt/rocm/bin/hipcc --offload-arch=gfx1013 expdec_bench.o -o expdec_bench $2/libstrata_kernels.a $2/libstrata_core.a -lpthread
' sh "$S" "$B"
echo built expdec_bench
