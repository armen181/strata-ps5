// SPDX-License-Identifier: MIT
#pragma once
#include "ps5_native/ple_state.hpp"
#include "ps5_native/vulkan_compute.hpp"

namespace ps5_native {

// Optional Vulkan recurrence for the projected PLE sublayer. It reproduces the
// PleState::step math (RMS-scaled key/query dot, signed-root gate, gated RMS
// normalization and dilated convolution) in FP32 on the device. The CPU
// PleState remains the default and the reference. The history ring and the
// output live in host-mapped device buffers, so a caller may read them after a
// synchronous step; cursor/size/valid are mirrored on the host. Snapshots use
// the same versioned layout as PleState, so a checkpoint can move between the
// CPU and GPU paths. Not thread-safe.
class PleStateGpu {
public:
    PleStateGpu(VulkanCompute&, PleConfig, PleConstants, size_t budget=16U<<20);
    void reset();
    void invalidate() { valid_ = false; }
    bool valid() const { return valid_; }
    uint64_t size() const { return size_; }
    const PleConfig& config() const { return config_; }
    const float* step(const float* hidden, const float* key, const float* value);
    std::vector<uint8_t> snapshot() const;
    void restore(const std::vector<uint8_t>&);
    // Size of the serialized state blob, for sizing a checkpoint up front.
    uint64_t checkpoint_bytes() const;
private:
    size_t channels() const { return size_t(config_.hidden) * config_.streams; }
    VulkanCompute& gpu_;
    PleConfig config_;
    PleConstants constants_;
    uint32_t history_length_ = 0, cursor_ = 0;
    uint64_t size_ = 0;
    bool valid_ = true;
    ComputeBuffer inputs_, constants_buffer_, history_, output_;
};

} // namespace ps5_native
