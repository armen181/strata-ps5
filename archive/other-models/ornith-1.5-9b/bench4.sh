#!/bin/bash
# Ornith-1.5-9B Q5_K_M on Vulkan, phase 4: (a) the sampler's cost: repeat penalty 1.05 (the app setting) against 1.0
# (Qwen's recommended setting for Qwen3.5), and penalties after top-k; (b) the context that fits in the GPU's 7,218 MiB.
cd /data/build/ornith || exit 1
echo "== sampling ($(date +%T))"
CLIENT_ARGS="--rp 1.0" bash run_srv.sh vrp10 vk "-fa on -c 16384" 7 13
CLIENT_ARGS="--samplers top_k;penalties;top_p;min_p;temperature" bash run_srv.sh vtkfirst vk "-fa on -c 16384" 7
echo "== context sizes ($(date +%T))"
for c in "c32k|-fa on -c 32768" "c64q8|-fa on -c 65536 -ctk q8_0 -ctv q8_0" "c128q8|-fa on -c 131072 -ctk q8_0 -ctv q8_0" "c128q4|-fa on -c 131072 -ctk q4_0 -ctv q4_0"; do
  IFS='|' read n a <<< "$c"
  bash run_srv.sh "$n" vk "$a" 7
done
echo "BENCH4-DONE $(date +%T)"
