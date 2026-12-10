// SPDX-License-Identifier: MIT
#pragma once
#include "ps5_native/vulkan_compute.hpp"
#include "ps5_native/model_weights.hpp"
#include <vector>

namespace ps5_native {
// Non-projection part of one Qwen4Exp GDN layer. Input is the existing dense
// projections: QKV, z, alpha, beta in token-major FP32. State belongs to one
// sequence, not to a weight or shared session. Synchronous correctness path.
class GdnCompute {
public:
    GdnCompute(VulkanCompute&, uint32_t key_heads, uint32_t value_heads,
               const GdnWeights&, uint32_t max_tokens=4, float epsilon=1e-6f);
    void reset(const float* history=nullptr, const float* state=nullptr);
    const float* evaluate(const float* qkv, const float* z, const float* alpha,
                          const float* beta, uint32_t tokens);
    // qkv/z are mapped device outputs with [token][width] layout. Avoids the
    // host copies the pointer overload performs.
    const float* evaluate_buffers(const ComputeBuffer& qkv, const ComputeBuffer& z,
                                  const float* alpha, const float* beta, uint32_t tokens);
    const float* state() const;
    const float* history() const;
    // Coherent snapshot of the recurrent matrix and convolution history.
    std::vector<uint8_t> snapshot() const;
    void restore(const std::vector<uint8_t>&);
    // Serialized snapshot size for this layer's current geometry, without
    // building one. Used to size a checkpoint budget up front.
    uint64_t checkpoint_bytes() const;
private:
    const float* run(ComputeBuffer& qkv, ComputeBuffer& z, uint32_t tokens);
    VulkanCompute& gpu_;
    uint32_t hk_, hv_, max_tokens_, channels_;
    float epsilon_;
    ComputeBuffer history_, state_, conv_weights_, decay_params_, gamma_,
        input_, conv_, gates_, prepared_, raw_, z_, output_, reserved_;
};
} // namespace ps5_native
