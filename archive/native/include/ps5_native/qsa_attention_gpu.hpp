// SPDX-License-Identifier: MIT
#pragma once
#include "ps5_native/qsa_state.hpp"
#include "ps5_native/vulkan_compute.hpp"

namespace ps5_native {

// GPU attention over CPU-selected QSA cells. Norm/RoPE/pooling/scoring and
// selection remain in QsaState for now. The KV cache is interleaved
// [cell][keys | values] so one dispatch covers a whole head.
class QsaAttentionGpu {
public:
    QsaAttentionGpu(VulkanCompute&, const QsaConfig&);
    void reset();
    // cell must be the index QsaState::prepare just appended.
    void append(uint32_t cell, const float* key, const float* value);
    // Repopulate the device KV cache from authoritative CPU state after a full
    // checkpoint restore. `keys`/`values` are [context][kv_heads*dimension].
    // Cells past `cells` are cleared. Append-only window rollback does not need
    // this; a full restore does, because the old prefix may differ entirely.
    void restore(const float* keys, const float* values, uint32_t cells);
    // query/gate are [head][dim]; selected IDs must be < context and <= 4096.
    const float* compute(const float* query, const float* gate,
                         const std::vector<uint32_t>& selected, float scale);
    size_t kv_bytes() const { return kv_.bytes(); }
private:
    VulkanCompute& gpu_;
    QsaConfig config_;
    ComputeBuffer query_gate_, kv_, output_, selected_;
};

} // namespace ps5_native
