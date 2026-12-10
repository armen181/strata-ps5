// SPDX-License-Identifier: MIT
#pragma once
#include "ps5_native/dense_compute.hpp"
#include "ps5_native/model_weights.hpp"
#include "ps5_native/ple_state_gpu.hpp"

namespace ps5_native {
// Full contiguous-text PLE component. Hashing, sparse IQ4_NL gather, gating,
// norms and dilated recurrence use CPU; the two matrix projections use Vulkan.
// Caller supplies token IDs and [token][stream][hidden] residual activations.
// One sequence, synchronous, no rollback or speculative decoding support yet.
// `gpu_state` optionally moves the recurrence itself to Vulkan; the CPU
// PleState stays the default and the numerical reference.
class PleLayerCompute {
public:
    PleLayerCompute(VulkanCompute&,const PleWeights&,const std::vector<std::shared_ptr<ReadSource>>&,
                    size_t matrix_budget=8U<<20,size_t state_budget=16U<<20,uint32_t max_tokens=4,
                    bool cache_rows=false,bool gpu_state=false);
    void reset();
    bool valid() const { return valid_ && (gpu_state_ ? gpu_state_->valid() : state_.valid()); }
    // In GPU mode this object is only a metadata mirror for size()/valid();
    // the live history ring is owned by PleStateGpu.
    const PleState& state() const { return state_; }
    uint64_t state_size() const { return gpu_state_ ? gpu_state_->size() : state_.size(); }
    const float* evaluate(const int32_t* tokens,const float* hidden,uint32_t count);
    std::vector<uint8_t> snapshot() const;
    void restore(const std::vector<uint8_t>&);
    // Size a full checkpoint would occupy, without building one.
    uint64_t checkpoint_bytes() const;
private:
    PleConfig config_;
    uint32_t max_tokens_;
    bool valid_=true;
    PleHash hash_;
    PleState state_;
    std::unique_ptr<PleStateGpu> gpu_state_;
    std::unique_ptr<PleTable> table_;
    std::unique_ptr<DenseCompute> key_,value_;
    std::vector<uint32_t> rows_;
    std::vector<float> output_;
};
} // namespace ps5_native
