#!/bin/sh
# build_moe.sh NAME - builds NAME.hip against the running engine's own MMQ archive
# (/data/build/q38-iq3s-tune5-20261106/mmq-down-build/libstrata_mmq.a, the one the combohc link takes) and the base
# build's libggml-base.a. Holds the shared bench lock; skipped below 1.2 GB MemAvailable. Run without PRELOAD.
cd /data/bench/prefill-kernels || exit 1
export LD_LIBRARY_PATH=/home/ps5/compat:/opt/rocm/lib
unset LD_PRELOAD
prog=$1; shift
flock -w 1500 /data/bench/bench.lock sh -c '
  avail=$(awk "/MemAvailable/ {print int(\$2/1024)}" /proc/meminfo)
  if [ "$avail" -lt 1229 ]; then echo "MemAvailable $avail MiB < 1.2 GB: compile of $1 skipped"; exit 3; fi
  p=$1; shift
  B=/data/build/Strata-q38-serve-20261104/build-hip-mmq-gfx1013
  timeout 115 /opt/rocm/bin/amdclang++ -O3 -DNDEBUG -std=c++20 --offload-arch=gfx1013 -D__HIP_PLATFORM_AMD__=1 \
    -I/data/build/Strata-q38-serve-20261104/include -x hip "$p.hip" -x none -o "$p" \
    /data/build/q38-iq3s-tune5-20261106/mmq-down-build/libstrata_mmq.a $B/ggml/src/libggml-base.a -lm \
    /opt/rocm-7.2.4/lib/libhipblas.so.3.2.70204 /opt/rocm/lib/libamdhip64.so.7.2.70204 -lpthread \
    -Wl,-rpath,/home/ps5/opt/rocblas-gfx1013/lib -Wl,-rpath-link,/home/ps5/opt/rocblas-gfx1013/lib "$@"
' sh "$prog" "$@"
rc=$?
echo "build $prog exit $rc"
exit $rc
