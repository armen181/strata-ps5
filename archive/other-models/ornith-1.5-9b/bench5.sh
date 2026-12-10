#!/bin/bash
# Ornith-1.5-9B Q5_K_M on the ROCm build of llama.cpp, with the Strata engine's environment on this console:
# librocroller preloaded (it crashes at load otherwise), the gfx1013 rocBLAS, no SDMA, one hardware queue.
cd /data/build/ornith || exit 1
M=/data/models/ornith-1.5-9b/Ornith-1.5-9B-Q5_K_M.gguf
HIPENV="LD_LIBRARY_PATH=/home/ps5/compat:/home/ps5/opt/rocblas-gfx1013/lib:/opt/rocm/lib LD_PRELOAD=/opt/rocm/lib/librocroller.so.1 HSA_ENABLE_SDMA=0 GPU_MAX_HW_QUEUES=1"
kfaults() { journalctl -k -b --no-pager 2>/dev/null | grep -ciE "amdgpu.*(page fault|gpu reset|ring .*timeout)"; }
echo "GPU faults in the kernel log before: $(kfaults)"
echo "== hip llama-bench ($(date +%T))"
flock -w 900 /data/bench/bench.lock timeout 1500 env $HIPENV ./llama-hip/bin/llama-bench -m $M -ngl 99 -fa 0,1 -p 512 -n 128 -d 0,8192 -r 3 -o md \
  > bench5-hip.md 2> bench5-hip.err
echo "exit $?"; grep -E "Device 0|found" bench5-hip.err | head -3 | cut -c1-200; cat bench5-hip.md
echo "GPU faults in the kernel log after llama-bench: $(kfaults)"
if [ "$(kfaults)" = 0 ]; then
  echo "== hip llama-server, 8K prompt, 1000 tokens ($(date +%T))"
  bash run_srv.sh h512 hip "-fa on -c 16384" 7 13
  bash run_srv.sh hfa0 hip "-fa off -c 16384" 7
  echo "GPU faults in the kernel log after the server runs: $(kfaults)"
fi
echo "BENCH5-DONE $(date +%T)"
