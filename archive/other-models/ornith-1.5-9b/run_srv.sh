#!/bin/bash
# run_srv.sh NAME BACKEND(vk|hip) "LLAMA-SERVER ARGS" [SEED ...]
# Starts llama-server (127.0.0.1:8090, one slot, no RAM prompt cache) on Ornith-1.5-9B Q5_K_M, runs ornith_p8k.py once per
# seed (8K prompt, 1,000 tokens, thinking on), prints GPU/host memory with the model loaded, then stops the server.
O=/data/build/ornith
M=${MODEL:-/data/models/ornith-1.5-9b/Ornith-1.5-9B-Q5_K_M.gguf}
export LD_LIBRARY_PATH=/home/ps5/compat
# the ROCm build needs the Strata engine's environment on this console (librocroller crashes at load without the preload)
HIPENV="LD_LIBRARY_PATH=/home/ps5/compat:/home/ps5/opt/rocblas-gfx1013/lib:/opt/rocm/lib LD_PRELOAD=/opt/rocm/lib/librocroller.so.1 HSA_ENABLE_SDMA=0 GPU_MAX_HW_QUEUES=1"
name=$1; b=$2; args=$3; shift 3
seeds=${*:-7}
pkill -f "llama-server .*--port 8090" 2>/dev/null; sleep 1
cd $O || exit 1
pre=""
[ "$b" = hip ] && pre="env $HIPENV"
setsid $pre $O/llama-$b/bin/llama-server -m $M -ngl 99 --host 127.0.0.1 --port 8090 -np 1 --cache-ram 0 --no-context-shift $args \
  > $O/srv-$name.log 2>&1 < /dev/null &
pid=$!
up=0
for i in $(seq 1 180); do
  if ! kill -0 $pid 2>/dev/null; then break; fi
  if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8090/health', timeout=2)" 2>/dev/null; then up=1; break; fi
  sleep 1
done
if [ $up != 1 ]; then
  echo "$name: SERVER DID NOT START: $(grep -iE 'error|fail|out of memory|unable' $O/srv-$name.log | tail -3 | cut -c1-200 | tr '\n' ' ')"
  kill $pid 2>/dev/null; exit 1
fi
gtt() { cat /sys/class/drm/card*/device/mem_info_gtt_used 2>/dev/null | awk '{s+=$1} END {printf "%d", s/1048576}'; }
echo "$name: up in ${i} s, GTT used $(gtt) MiB, MemAvailable $(awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo) MiB"
for s in $seeds; do
  flock -w 900 /data/bench/bench.lock timeout 1200 python3 -I $O/ornith_p8k.py $name-s$s --seed $s ${CLIENT_ARGS:-} 2>&1 | tail -1
done
echo "    GTT used $(gtt) MiB, MemAvailable $(awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo) MiB; $(grep -E 'draft acceptance|accept' $O/srv-$name.log | tail -1 | cut -c1-160)"
kill $pid 2>/dev/null; wait $pid 2>/dev/null
