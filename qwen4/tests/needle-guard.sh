#!/bin/bash
# needle-guard.sh TOKENS OUT: q4needle.py against the running server, with a RAM guard (stop the server under 250 MiB)
cd /data/build/q4/ps5 || exit 1
timeout 2400 python3 q4needle.py --tokens $1 > $2 2>&1 &
N=$!
low=99999
while kill -0 $N 2>/dev/null; do
  m=$(awk "/MemAvailable/ {print int(\$2/1024)}" /proc/meminfo); [ $m -lt $low ] && low=$m
  if [ $m -lt 250 ]; then echo "GUARD: MemAvailable $m MiB, stopping the server"; ./q4serve.sh stop; fi
  sleep 1
done
tail -9 $2
echo "lowest MemAvailable during the test: $low MiB"
