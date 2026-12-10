#!/bin/bash
# Ornith-1.5-9B Q5_K_M, phase 2 on an idle console: llama-bench on both builds (bench1.sh), then the 8K-prompt test
# (1,000 tokens, thinking on, seeds 7 and 13) on llama-server for Vulkan and ROCm, flash attention on and off.
cd /data/build/ornith || exit 1
bash bench1.sh
echo "== llama-server, 8K prompt, 1000 tokens ($(date +%T))"
for c in "v512|vk|-fa on -c 16384" "vfa0|vk|-fa off -c 16384" "h512|hip|-fa on -c 16384" "hfa0|hip|-fa off -c 16384"; do
  IFS='|' read n b a <<< "$c"
  bash run_srv.sh "$n" "$b" "$a" 7 13
done
echo "BENCH2-DONE $(date +%T)"
