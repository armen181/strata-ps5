#!/bin/sh
# compile check of the new engine objects with the patches' own commands (outputs here)
set -e
cd /data/bench/decode-kernels/patchcheck
export LD_LIBRARY_PATH=/home/ps5/compat:/opt/rocm/lib
unset LD_PRELOAD
timeout 115 /opt/rocm/bin/amdclang++ -O3 -std=c++20 --offload-arch=gfx1013 -fPIC -D__HIP_PLATFORM_AMD__=1 -x hip -c ps5-dense-mmv-entry.hip -o ps5-dense-mmv.o
echo entry compiles
timeout 115 /opt/rocm/bin/amdclang++ -O3 -std=c++20 --offload-arch=gfx1013 -fPIC -D__HIP_PLATFORM_AMD__=1 -DSTRATA_VERIFY_MAX_T=16 -I/data/build/Strata-q38-serve-20261104/include -x hip -c ps5_hc_v2.hip -o ps5-hc-v2.o
echo hc_v2 compiles
nm -C ps5-dense-mmv.o | grep -E " T ps5mmv::(dense_entry|shexp_entry|expert_down_entry|dense_entry_init|shexp_entry_init)" | head
nm -C ps5-hc-v2.o | grep -E " T ps5mmv::hc_v2" | head
