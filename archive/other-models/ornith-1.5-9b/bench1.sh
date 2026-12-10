#!/bin/bash
# Ornith-1.5-9B Q5_K_M on the PS5 GPU (gfx1013), llama.cpp 3cf03257 (20 Sep 2026), phase 1: llama-bench on both builds.
# pp512 / tg128 at depth 0 and 8192 (decode after an 8K prompt), flash attention off and on, 3 repetitions.
O=/data/build/ornith
M=/data/models/ornith-1.5-9b/Ornith-1.5-9B-Q5_K_M.gguf
export LD_LIBRARY_PATH=/home/ps5/compat
cd $O || exit 1
echo "== model"
python3 -I $O/gguf_info.py $M > $O/gguf_info.txt 2>&1; grep -vE "^    " $O/gguf_info.txt | grep -vE "tokenizer\.|chat_template" | head -60
for b in vk hip; do
  echo "== $b ($(date +%T))"
  flock -w 900 /data/bench/bench.lock timeout 1500 $O/llama-$b/bin/llama-bench -m $M -ngl 99 -fa 0,1 -p 512 -n 128 -d 0,8192 -r 3 -o md \
    > $O/bench1-$b.md 2> $O/bench1-$b.err
  echo "exit $?"
  grep -E "ggml_vulkan: [0-9]|Device 0|found .* devices|error|ERROR|failed" $O/bench1-$b.err | head -6 | cut -c1-200
  cat $O/bench1-$b.md
done
echo "BENCH1-DONE $(date +%T)"
