#!/bin/sh
# run.sh - one GPU run under the shared lock, with the engine's GPU environment.
#   run.sh LOGNAME command args...
# MemAvailable is checked after the lock is taken; below 1.2 GB the run is skipped (exit 3) and the lock released.
cd /data/bench/decode-kernels
log=logs/$1.log; shift
mkdir -p logs
export LD_LIBRARY_PATH=/home/ps5/compat:/opt/rocm/lib HSA_ENABLE_SDMA=0 GPU_MAX_HW_QUEUES=1
unset LD_PRELOAD
flock -w 1200 /data/bench/bench.lock sh -c '
  avail=$(awk "/MemAvailable/ {print int(\$2/1024)}" /proc/meminfo)
  echo "== $(date "+%F %T") $*"
  echo "MemAvailable $avail MiB; gtt_used $(cat /sys/class/drm/card0/device/mem_info_gtt_used 2>/dev/null)"
  if [ "$avail" -lt 1229 ]; then echo "MemAvailable < 1.2 GB: skipped"; exit 3; fi
  timeout 115 "$@"
  rc=$?
  echo "exit $rc at $(date "+%T"); gtt_used $(cat /sys/class/drm/card0/device/mem_info_gtt_used 2>/dev/null)"
  exit $rc
' sh "$@" 2>&1 | tee -a "$log"
