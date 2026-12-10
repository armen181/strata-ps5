// SPDX-License-Identifier: MIT
#pragma once
#include "ps5_native/qsa_state.hpp"
#include "ps5_native/vulkan_compute.hpp"

namespace ps5_native {

// GPU index-key block pooling. One dispatch turns a complete raw block
// [block][index_dimension] into the pooled row used by the indexer: mean,
// RMS normalization with epsilon, gamma, and partial NeoX RoPE at the pooled
// absolute position. The CPU QsaState pooling remains the reference path.
class QsaPoolGpu {
public:
    QsaPoolGpu(VulkanCompute&, const QsaConfig&);
    // raw_block is [block][index_dimension], gamma [index_dimension].
    // position is the pooled row's absolute position. The returned pointer is
    // host-mapped and remains valid until the next call.
    const float* compute(const float* raw_block, const float* gamma,
                         uint32_t position, double rope_base);
private:
    VulkanCompute& gpu_;
    QsaConfig config_;
    ComputeBuffer raw_block_, gamma_, output_, scratch_;
};

} // namespace ps5_native
