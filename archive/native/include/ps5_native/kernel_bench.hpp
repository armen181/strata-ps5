// SPDX-License-Identifier: MIT
#pragma once
#include <string>
#include <vector>

namespace ps5_native {
class VulkanCompute;
// GPU time per matrix-product call for the formats/shapes the Qwen3.8 models
// use, fast path off and on. One log line per case. Opt-in (kernel_bench = 1).
std::vector<std::string> run_kernel_bench(VulkanCompute& gpu);
}
