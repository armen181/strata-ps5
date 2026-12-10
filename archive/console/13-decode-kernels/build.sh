#!/bin/sh
# build.sh - builds the decode-kernel benches on the console, in /data/bench/decode-kernels.
# Links the running binary's own libstrata_kernels.a / libstrata_core.a (sha256 148600ed... / 742aaea0...).
# Every compile holds the shared bench lock (hipcc uses ~1 GB of RAM and several cores) and is skipped when
# MemAvailable is below 1.2 GB once the lock is held.
set -e
cd /data/bench/decode-kernels
export LD_LIBRARY_PATH=/home/ps5/compat:/opt/rocm/lib
unset LD_PRELOAD
B=/data/build/Strata-q38-serve-20261104/build-hip-mmq-gfx1013
INC=/data/build/Strata-q38-serve-20261104/include
for prog in "$@"; do
  flock -w 1500 /data/bench/bench.lock sh -c '
    avail=$(awk "/MemAvailable/ {print int(\$2/1024)}" /proc/meminfo)
    if [ "$avail" -lt 1229 ]; then echo "MemAvailable $avail MiB < 1.2 GB: compile of $1 skipped"; exit 3; fi
    timeout 115 /opt/rocm/bin/hipcc --offload-arch=gfx1013 -O3 -std=c++20 -DSTRATA_VERIFY_MAX_T=16 -I"$2" -Wno-unused-result \
      -c "$1.hip" -o "$1.o" &&
    timeout 60 /opt/rocm/bin/hipcc --offload-arch=gfx1013 "$1.o" -o "$1" $3/libstrata_kernels.a $3/libstrata_core.a -lpthread
  ' sh "$prog" "$INC" "$B"
  echo "built $prog"
done
