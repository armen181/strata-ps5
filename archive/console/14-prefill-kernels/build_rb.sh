#!/bin/sh
# build_rb.sh NAME - builds NAME.hip with rocBLAS the way the project's earlier PS5 probes do (amdclang++, the
# --no-as-needed link order; run with PRELOAD=1). Holds the shared bench lock; skipped below 1.2 GB MemAvailable.
cd /data/bench/prefill-kernels || exit 1
export LD_LIBRARY_PATH=/home/ps5/compat:/opt/rocm/lib
unset LD_PRELOAD
prog=$1; shift
flock -w 1500 /data/bench/bench.lock sh -c '
  avail=$(awk "/MemAvailable/ {print int(\$2/1024)}" /proc/meminfo)
  if [ "$avail" -lt 1229 ]; then echo "MemAvailable $avail MiB < 1.2 GB: compile of $1 skipped"; exit 3; fi
  p=$1; shift
  RB=/home/ps5/opt/rocblas-gfx1013
  timeout 115 /opt/rocm/bin/amdclang++ -O3 -std=c++20 --offload-arch=gfx1013 -D__HIP_PLATFORM_AMD__=1 -I/opt/rocm/include -I$RB/include \
    -x hip "$p.hip" -x none -o "$p" -L$RB/lib -L/opt/rocm/lib -Wl,--no-as-needed -lhipblas -lrocblas -lhipblaslt -lamdhip64 \
    -Wl,-rpath,$RB/lib:/opt/rocm/lib "$@"
' sh "$prog" "$@"
rc=$?
echo "build $prog exit $rc"
exit $rc
