#!/bin/bash
# The engine on the command line (dec.sh sets the env and arguments); a RAM watchdog kills it under 300 MiB free
cd /data/models/qwen4-35b-a3b-gsq-rco || exit 1
export LD_LIBRARY_PATH="$HOME/compat:$HOME/opt/rocblas-gfx1013/lib:/opt/rocm/lib" HSA_ENABLE_SDMA=0 GPU_MAX_HW_QUEUES=1
timeout 900 env LD_PRELOAD=/opt/rocm/lib/librocroller.so.1 ${STRATA_BIN:-/data/build/q4/build-engine-gfx1013/strata} \
  --pack ${PACK:-pack-iq3xxs-eb} --native iq3xxs-trunk40.gguf --native-dense-gguf iq3xxs-trunk40.gguf \
  --ple-gguf Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf --expert-profile ${PROFILE:-profile-strp-perbyte.bin} \
  --max-context 8192 --kv q4_0 --tokens-file ${PROMPT:-prompt-capital.txt} --max-new ${NEW:-128} "$@" &
P=$!
minf=999999
while kill -0 $P 2>/dev/null; do
  a=$(awk "/MemAvailable/ {print int(\$2/1024)}" /proc/meminfo); [ $a -lt $minf ] && minf=$a
  if [ $a -lt 300 ]; then echo "WATCHDOG: MemAvailable $a MiB, killing"; kill $P; fi
  sleep 0.5
done
wait $P; echo "rc=$? lowest MemAvailable ${minf} MiB"
