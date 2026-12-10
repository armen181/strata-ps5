#!/bin/sh
# cc_check.sh - compile-only check of the pk16-dense / pk16-moe patched sources with their recorded compile commands
# (engine-reconstruct commands.json), outputs in /data/bench/prefill-kernels/cc. Holds the bench lock per compile.
cd /data/build/Strata-q38-serve-20261104/build-hip-mmq-gfx1013 || exit 1
export LD_LIBRARY_PATH=/home/ps5/compat:/opt/rocm/lib
unset LD_PRELOAD
mkdir -p /data/bench/prefill-kernels/cc
for which in gemm prefill pk16gemm pk16moe; do
flock -w 1500 /data/bench/bench.lock sh -c '
  avail=$(awk "/MemAvailable/ {print int(\$2/1024)}" /proc/meminfo)
  if [ "$avail" -lt 1229 ]; then echo "MemAvailable $avail MiB < 1.2 GB: skipped"; exit 3; fi
  case $1 in
  gemm) timeout 115 /opt/rocm/bin/amdclang++ -I/data/build/Strata-q38-serve-20261104/src/prefill -DHIPBLASLT_USE_ROCROLLER -DSTRATA_HAVE_DFLASH2=1 -DSTRATA_HIPBLASLT_AVAILABLE=1 '-DSTRATA_HIP_ARCHS="gfx1013"' -DSTRATA_NATIVE_EXPERTS=1 -DSTRATA_PREFILL_FUSED=1 -DSTRATA_PREFILL_MMQ=1 -DSTRATA_Q6K_EXPERTS=1 -DSTRATA_ROCBLAS_AVAILABLE=1 -DSTRATA_USE_HIP=1 -DSTRATA_VERIFY_MAX_T=16 '-DSTRATA_VERSION="0.1.56"' -DUSE_PROF_API=1 -D__HIP_PLATFORM_AMD__=1 -D__HIP_ROCclr__=1 -I/data/build/Strata-q38-serve-20261104/include -I/data/build/Strata-q38-serve-20261104/include/strata/hip_compat -I/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/../include -isystem /home/ps5/opt/rocblas-gfx1013/include -O3 -DNDEBUG -std=c++20 --offload-arch=gfx1013 -fPIC -Wall -Wextra -include /data/build/Strata-q38-serve-20261104/include/strata/hip_compat/cuda_runtime.h -MD -MT /data/bench/prefill-kernels/cc/gemm.cu.o -MF /data/bench/prefill-kernels/cc/gemm.cu.o.d -o /data/bench/prefill-kernels/cc/gemm.cu.o -x hip -c /data/bench/prefill-kernels/cc/gemm.cu ;;
  prefill) timeout 115 /usr/bin/c++ -I/data/build/q38-coder-tune4-20261106/stager-build/include -I/data/build/Strata-q38-serve-20261104/src/prefill -DHIPBLASLT_USE_ROCROLLER -DSTRATA_HAVE_DFLASH2=1 -DSTRATA_HIPBLASLT_AVAILABLE=1 '-DSTRATA_HIP_ARCHS="gfx1013"' -DSTRATA_NATIVE_EXPERTS=1 -DSTRATA_PREFILL_FUSED=1 -DSTRATA_PREFILL_MMQ=1 -DSTRATA_Q6K_EXPERTS=1 -DSTRATA_ROCBLAS_AVAILABLE=1 -DSTRATA_USE_HIP=1 -DSTRATA_VERIFY_MAX_T=16 '-DSTRATA_VERSION="0.1.56"' -DUSE_PROF_API=1 -D__HIP_PLATFORM_AMD__=1 -I/data/build/Strata-q38-serve-20261104/include -I/data/build/Strata-q38-serve-20261104/include/strata/hip_compat -I/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/../include -isystem /opt/rocm/include -isystem /opt/rocm-7.2.4/include -isystem /home/ps5/opt/rocblas-gfx1013/include -O3 -DNDEBUG -std=c++20 -fPIC -Wall -Wextra -include /data/build/Strata-q38-serve-20261104/include/strata/hip_compat/cuda_runtime.h -MD -MT /data/bench/prefill-kernels/cc/prefill.cpp.o -MF /data/bench/prefill-kernels/cc/prefill.cpp.o.d -o /data/bench/prefill-kernels/cc/prefill.cpp.o -c /data/bench/prefill-kernels/cc/prefill.cpp ;;
  pk16gemm) timeout 115 /opt/rocm/bin/amdclang++ -O3 -std=c++20 --offload-arch=gfx1013 -fPIC -D__HIP_PLATFORM_AMD__=1 -x hip -c /data/bench/prefill-kernels/pk16_gemm.hip -o /data/bench/prefill-kernels/cc/pk16-gemm.o ;;
  pk16moe) timeout 115 /opt/rocm/bin/amdclang++ -O3 -std=c++20 --offload-arch=gfx1013 -fPIC -D__HIP_PLATFORM_AMD__=1 -x hip -c /data/bench/prefill-kernels/pk16_moe_kernels.hip -o /data/bench/prefill-kernels/cc/pk16-moe.o ;;
  esac
  echo "$1: exit $?"
' sh $which
done
