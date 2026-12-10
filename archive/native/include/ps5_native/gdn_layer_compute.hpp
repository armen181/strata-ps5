// SPDX-License-Identifier: MIT
#pragma once
#include "ps5_native/dense_compute.hpp"
#include "ps5_native/gdn_compute.hpp"

namespace ps5_native {
// Complete GDN sublayer, from mixed hidden input through QKV/z/alpha/beta
// projections, recurrence and output projection. It does not apply HC or MoE.
// FP32 activations. Synchronous; owns one sequence's history and state.
class GdnLayerCompute {
public:
    GdnLayerCompute(VulkanCompute&, const GdnLayerWeights&, const std::vector<std::shared_ptr<ReadSource>>&,
                    size_t matrix_budget=8U<<20, uint32_t max_tokens=4, float epsilon=1e-6f);
    void reset(const float* history=nullptr,const float* state=nullptr);
    const float* evaluate(const float* token_major_input,uint32_t tokens);
    const float* state() const;
    const float* history() const;
    std::vector<uint8_t> snapshot() const;
    void restore(const std::vector<uint8_t>&);
    // Serialized snapshot size (version + geometry header and the recurrent
    // matrix/history).
    uint64_t checkpoint_bytes() const;
private:
    uint32_t hidden_, max_tokens_;
    bool state_valid_=false;
    VulkanCompute* gpu_ = nullptr;
    std::unique_ptr<DenseCompute> qkv_, z_, alpha_, beta_, output_;
    std::unique_ptr<GdnCompute> recurrent_;
};
} // namespace ps5_native
