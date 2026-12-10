#!/bin/bash
# Build llama.cpp 3cf03257 (20 Sep 2026, already on the console) for the PS5 GPU (gfx1013), out of tree in /data/build/ornith:
#   llama-hip = ROCm 7.2.4 HIP backend, llama-vk = Vulkan backend (Mesa RADV). Both at once; the LAN server must be stopped (RAM).
L=/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d
O=/data/build/ornith
export LD_LIBRARY_PATH=/home/ps5/compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PATH=/opt/rocm/bin:$PATH
T="--target llama-bench llama-server llama-cli"
hip() {
  { HIPCXX=/opt/rocm/llvm/bin/clang HIP_PATH=/opt/rocm cmake -S $L -B $O/llama-hip -G Ninja -DGGML_HIP=ON -DGPU_TARGETS=gfx1013 \
      -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF &&
    cmake --build $O/llama-hip -j 6 $T; } > $O/build-hip.log 2>&1 && echo "HIP OK $(date +%T)" || echo "HIP FAILED $(date +%T)"
}
vk() {
  { cmake -S $L -B $O/llama-vk -G Ninja -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF \
      -DLLAMA_BUILD_TESTS=OFF &&
    cmake --build $O/llama-vk -j 4 $T; } > $O/build-vk.log 2>&1 && echo "VK OK $(date +%T)" || echo "VK FAILED $(date +%T)"
}
echo "build start $(date +%T)"
hip & vk & wait
echo "BUILD-DONE $(date +%T)"
