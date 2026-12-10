#!/bin/sh
# build.sh NAME [extra hipcc args...] - builds NAME.hip in /data/bench/prefill-kernels on the console.
# Every compile holds the shared bench lock (hipcc uses ~1 GB RAM and several cores) and is skipped when
# MemAvailable is below 1.2 GB once the lock is held. Each compile is capped at 115 s.
cd /data/bench/prefill-kernels || exit 1
export LD_LIBRARY_PATH=/home/ps5/compat:/opt/rocm/lib
unset LD_PRELOAD
prog=$1; shift
flock -w 1500 /data/bench/bench.lock sh -c '
  avail=$(awk "/MemAvailable/ {print int(\$2/1024)}" /proc/meminfo)
  if [ "$avail" -lt 1229 ]; then echo "MemAvailable $avail MiB < 1.2 GB: compile of $1 skipped"; exit 3; fi
  p=$1; shift
  timeout 115 /opt/rocm/bin/hipcc --offload-arch=gfx1013 -O3 -std=c++20 -Wno-unused-result "$p.hip" -o "$p" "$@"
' sh "$prog" "$@"
rc=$?
echo "build $prog exit $rc"
exit $rc
