#!/bin/sh
# run.sh LOGNAME command args... - one GPU run under the shared lock, with the engine's GPU environment.
# MemAvailable is checked after the lock is taken; below 1.2 GB the run is skipped (exit 3). Capped at 115 s.
# PRELOAD=1 adds LD_PRELOAD=/opt/rocm/lib/librocroller.so.1 for this process only (programs that link rocBLAS).
cd /data/bench/prefill-kernels || exit 1
log=logs/$1.log; shift
mkdir -p logs
export LD_LIBRARY_PATH=/home/ps5/compat:/home/ps5/opt/rocblas-gfx1013/lib:/opt/rocm/lib HSA_ENABLE_SDMA=0 GPU_MAX_HW_QUEUES=1
export ROCBLAS_LIBRARY_PATH=/home/ps5/opt/rocblas-gfx1013/lib/rocblas/library
unset LD_PRELOAD
flock -w 1500 /data/bench/bench.lock sh -c '
  avail=$(awk "/MemAvailable/ {print int(\$2/1024)}" /proc/meminfo)
  echo "== $(date "+%F %T") $*"
  echo "MemAvailable $avail MiB; gtt_used $(cat /sys/class/drm/card0/device/mem_info_gtt_used 2>/dev/null)"
  if [ "$avail" -lt 1229 ]; then echo "MemAvailable < 1.2 GB: skipped"; exit 3; fi
  if [ "$PRELOAD" = 1 ]; then timeout 115 env LD_PRELOAD=/opt/rocm/lib/librocroller.so.1 "$@"; else timeout 115 "$@"; fi
  rc=$?
  echo "exit $rc at $(date "+%T"); MemAvailable $(awk "/MemAvailable/ {print int(\$2/1024)}" /proc/meminfo) MiB; gtt_used $(cat /sys/class/drm/card0/device/mem_info_gtt_used 2>/dev/null)"
  exit $rc
' sh "$@" 2>&1 | tee -a "$log"
