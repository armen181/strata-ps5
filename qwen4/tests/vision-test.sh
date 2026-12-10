#!/bin/bash
# vision-test.sh MODE(gpu|cpu): the reader on the 4 test pictures; time per picture and the RAM it takes
P=/data/build/q4/Strata-v0229/terminal/tools/qwen35/pictures
V=/data/build/q4/build-vision-hip-gfx1013/bin/strata-vision-hip
M=/data/models/qwen4-35b-a3b-gsq-rco/mmproj-Qwen4-35B-A3B-BF16.gguf
mode=; [ "$1" = gpu ] && mode=--gpu; [ -n "$2" ] && mode="$mode --max-tokens $2"
mem() { awk "/MemAvailable/ {print int(\$2/1024)}" /proc/meminfo; }
m0=$(mem); low=$m0
printf "ENC $P/code4217.png /tmp/$1-1.sve\nENC $P/shapes.png /tmp/$1-2.sve\nENC $P/big1024.png /tmp/$1-3.sve\nENC $P/code4217.png /tmp/$1-4.sve\nQUIT\n" > /tmp/vis-in.txt
env LD_LIBRARY_PATH=/home/ps5/compat:/home/ps5/opt/rocblas-gfx1013/lib:/opt/rocm/lib ROCBLAS_LIBRARY_PATH=/home/ps5/opt/rocblas-gfx1013/lib/rocblas/library HSA_ENABLE_SDMA=0 LD_PRELOAD=/opt/rocm/lib/librocroller.so.1 $V --mmproj $M $mode < /tmp/vis-in.txt > /tmp/vis-out-$1.txt 2>&1 &
R=$!
while kill -0 $R 2>/dev/null; do m=$(mem); [ $m -lt $low ] && low=$m; sleep 0.1; done
wait $R; echo "mode $1: exit $?"
cut -c1-160 /tmp/vis-out-$1.txt
echo "MemAvailable before $m0 MiB, lowest $low MiB: the reader took up to $((m0-low)) MiB"
cmp /tmp/$1-1.sve /tmp/$1-4.sve && echo "same picture twice: identical embeddings"
