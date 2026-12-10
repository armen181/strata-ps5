// SPDX-License-Identifier: MIT
#pragma once
#include "ps5_native/qsa_state.hpp"
#include "ps5_native/vulkan_compute.hpp"

#include <vector>

namespace ps5_native {

// Optional GPU ranker for QSA block selection. The pooled block scores are
// block-constant, so selection is a top-k over blocks: order blocks by
// (score descending, block index ascending), then expand their cells in index
// order. The CPU partial sort in QsaState::select_from_scores stays the
// default and the reference path.
//
// The ranker pads the block count to the next power of two (at most 16384)
// and runs a bitonic sort in qsa_select.comp: the host records every stage
// (k = 2..N, j = k/2..1) into dispatch_batch, which inserts a global barrier
// between stages and submits at most 64 calls per batch. Keys are two u32
// values (score bits, block index), sorted in place. Only the block indices
// needed for the selection are copied back to the host.
class QsaRankGpu {
public:
    static constexpr uint32_t kMaxBlocks = 16384;
    QsaRankGpu(VulkanCompute&, const QsaConfig&);
    // True when `total` blocks fit the padded capacity allocated at
    // construction. Larger caches must use the CPU selection.
    bool supports(uint32_t total) const;
    // block_scores is the host view of the device score buffer (total entries).
    // width is the cell selection width (top_k + block - 1, clamped to cells).
    // Returns `count` sorted block indices in the host staging vector; they
    // stay valid until the next call.
    const uint32_t* rank(const float* block_scores, uint32_t total, uint32_t width, uint32_t& count);
    // Padded power-of-two length and number of compare-exchange stages for a
    // real block count. Exposed for the parity tests and the memory plan.
    static uint32_t padded(uint32_t total);
    static uint32_t stages(uint32_t total);
    uint32_t capacity() const { return capacity_; }
private:
    VulkanCompute& gpu_;
    QsaConfig config_;
    uint32_t capacity_ = 0;
    ComputeBuffer indices_, scores_, scratch_, reserved_;
    std::vector<uint32_t> order_;
};

} // namespace ps5_native
