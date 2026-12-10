// SPDX-License-Identifier: MIT
#pragma once
#include "ps5_native/vulkan_compute.hpp"

#include <cstdint>
#include <vector>

namespace ps5_native {

// Device working buffers for the three HC boundaries that otherwise run on the
// CPU: the per-(token,stream) RMS normalization, the gated stream combine and
// the gated residual write. The CPU implementation in HcCompute stays the
// default and the reference; this class only removes the host round trip
// between the two low-rank projections. Every buffer is host-mapped, so a
// caller may read a result without an explicit download.
class HcGpu {
public:
    HcGpu(VulkanCompute&, uint32_t hidden, uint32_t streams, uint32_t max_tokens, float epsilon,
          const std::vector<float>& gamma);
    // residual is [tokens][streams][hidden]; the result keeps that layout.
    const ComputeBuffer& normalize(const float* residual, uint32_t tokens);
    // normalized and gates are [tokens][streams][hidden]; the result is
    // mixed [tokens][hidden].
    const ComputeBuffer& combine(const ComputeBuffer& normalized, const ComputeBuffer& gates, uint32_t tokens);
    // output[token][stream][d] = residual + block[token][d] *
    //     2*sigmoid(injection[token][stream]/streams).
    // `output` may alias `residual`; it must not overlap `block_output`.
    void write(const float* residual, const float* block_output, const ComputeBuffer& injection,
               float* output, uint32_t tokens);
private:
    size_t stream_floats(uint32_t tokens) const { return size_t(hidden_) * streams_ * tokens; }
    VulkanCompute& gpu_;
    uint32_t hidden_, streams_, max_tokens_;
    float epsilon_;
    ComputeBuffer gamma_, residual_, normalized_, block_, mixed_, output_, scratch_;
};

} // namespace ps5_native
