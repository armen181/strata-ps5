// SPDX-License-Identifier: MIT
#pragma once
#include "ps5_native/qsa_state.hpp"
#include "ps5_native/vulkan_compute.hpp"

namespace ps5_native {

// GPU block scoring for QSA. Pooled rows are appended incrementally; the
// normalized index query and first-key placeholder are copied per token.
class QsaScoresGpu {
public:
    QsaScoresGpu(VulkanCompute&, const QsaConfig&);
    void reset();
    void append_pooled(uint32_t index, const float* row);
    // Repopulate every completed pooled row from the authoritative CPU cache
    // after a full checkpoint restore. Rows past `blocks` are cleared so stale
    // device history cannot be scored.
    void restore(const float* pooled, uint32_t blocks);
    // complete = number of complete pooled blocks, total = complete + partial.
    const float* compute(uint32_t complete, uint32_t total,
                         const float* index_query, const float* spare);
private:
    VulkanCompute& gpu_;
    QsaConfig config_;
    uint32_t blocks_ = 0;
    ComputeBuffer pooled_, index_query_, spare_, scores_;
};

} // namespace ps5_native
