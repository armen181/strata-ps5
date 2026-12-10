#!/bin/sh
# compile check of verify.cpp with every 13-decode-kernels patch applied (the engine's recorded command, outputs here)
set -e
cd /data/build/Strata-q38-serve-20261104/build-hip-mmq-gfx1013
export LD_LIBRARY_PATH=/home/ps5/compat:/home/ps5/opt/rocblas-gfx1013/lib:/opt/rocm/lib
unset LD_PRELOAD
timeout 115 /usr/bin/c++ -I/data/build/q38-iq3s-20261106/large-hot-build/include -DSTRATA_HAVE_DFLASH2=1 '-DSTRATA_HIP_ARCHS="gfx1013"' -DSTRATA_NATIVE_EXPERTS=1 -DSTRATA_Q6K_EXPERTS=1 -DSTRATA_USE_HIP=1 -DSTRATA_VERIFY_MAX_T=16 '-DSTRATA_VERSION="0.1.56"' -DUSE_PROF_API=1 -D__HIP_PLATFORM_AMD__=1 -I/data/build/Strata-q38-serve-20261104/include -I/data/build/Strata-q38-serve-20261104/include/strata/hip_compat -I/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/../include -isystem /opt/rocm/include -O3 -DNDEBUG -std=c++20 -fPIC -Wall -Wextra -include /data/build/Strata-q38-serve-20261104/include/strata/hip_compat/cuda_runtime.h -MD -MT /data/bench/decode-kernels/patchcheck/verify.cpp.o -MF /data/bench/decode-kernels/patchcheck/verify.cpp.o.d -o /data/bench/decode-kernels/patchcheck/verify.cpp.o -c /data/bench/decode-kernels/patchcheck/verify.cpp
echo verify.cpp compiles
