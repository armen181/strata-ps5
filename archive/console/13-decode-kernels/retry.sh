#!/bin/sh
# retry.sh - run.sh until it is not skipped for low MemAvailable (every 45 s, at most N tries).
#   retry.sh N LOGNAME command args...
n=$1; shift
i=0
while [ $i -lt $n ]; do
  /data/bench/decode-kernels/run.sh "$@" > /data/bench/decode-kernels/logs/.retry_$$.out 2>&1
  if ! grep -q "skipped" /data/bench/decode-kernels/logs/.retry_$$.out; then cat /data/bench/decode-kernels/logs/.retry_$$.out; rm -f /data/bench/decode-kernels/logs/.retry_$$.out; exit 0; fi
  i=$((i + 1)); sleep 45
done
cat /data/bench/decode-kernels/logs/.retry_$$.out; rm -f /data/bench/decode-kernels/logs/.retry_$$.out
echo "gave up after $n tries"
