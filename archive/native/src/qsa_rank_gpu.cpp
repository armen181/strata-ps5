// SPDX-License-Identifier: MIT
#include "ps5_native/qsa_rank_gpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace ps5_native {
namespace {
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
// Padding score bits: -infinity. As a signed int this sorts behind every
// non-negative finite score, and its index 0xFFFFFFFF is the largest index.
constexpr uint32_t kPadScore = 0xFF800000u;
constexpr uint32_t kPadIndex = 0xFFFFFFFFu;
}
uint32_t QsaRankGpu::padded(uint32_t total) {
    uint32_t n = 1;
    while (n < total) n <<= 1;
    return n;
}
uint32_t QsaRankGpu::stages(uint32_t total) {
    uint32_t count = 0;
    const uint32_t n = padded(total);
    for (uint32_t k = 2; k <= n; k <<= 1)
        for (uint32_t j = k >> 1; j > 0; j >>= 1) ++count;
    return count;
}
QsaRankGpu::QsaRankGpu(VulkanCompute& gpu, const QsaConfig& config)
    : gpu_(gpu), config_(config) {
    require(config_.block >= 2 && config_.context && config_.context <= 131072,
            "invalid GPU QSA rank geometry");
    const uint32_t blocks = config_.context / config_.block + 1;
    capacity_ = std::min(padded(blocks), kMaxBlocks);
    indices_ = gpu_.make_buffer(size_t(capacity_) * 4);
    scores_ = gpu_.make_buffer(size_t(capacity_) * 4);
    scratch_ = gpu_.make_buffer(4);
    reserved_ = gpu_.make_buffer(4);
}
bool QsaRankGpu::supports(uint32_t total) const {
    return total != 0 && padded(total) <= capacity_;
}
const uint32_t* QsaRankGpu::rank(const float* block_scores, uint32_t total, uint32_t width,
                                 uint32_t& count) {
    require(block_scores && total && width, "invalid GPU QSA rank input");
    const uint32_t n = padded(total);
    require(n <= capacity_, "QSA block count exceeds the GPU rank capacity");
    auto* scores = static_cast<uint32_t*>(scores_.data());
    auto* indices = static_cast<uint32_t*>(indices_.data());
    for (uint32_t i = 0; i < total; ++i) {
        // The CPU path already added 1e9 to the incomplete block; keep those
        // scores as they are. Only finite, non-negative values have a monotonic
        // bit order, which is what the shader compares.
        require(std::isfinite(block_scores[i]) && block_scores[i] >= 0,
                "invalid GPU QSA block score");
        // Fold -0.0 to +0.0: only +0 has the zero bit pattern that keeps the
        // signed-bit order monotonic. The scoring kernels already produce +0.
        const float value = block_scores[i] == 0.0f ? 0.0f : block_scores[i];
        std::memcpy(scores + i, &value, 4);
        indices[i] = i;
    }
    for (uint32_t i = total; i < n; ++i) {
        scores[i] = kPadScore;
        indices[i] = kPadIndex;
    }
    const uint32_t need = std::min(total, width / config_.block + 2);
    count = need;
    order_.resize(need);
    if (n <= 1) {
        order_[0] = 0;
        return order_.data();
    }
    std::vector<VulkanCompute::OperatorCall> calls;
    calls.reserve(64);
    for (uint32_t k = 2; k <= n; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0; j >>= 1) {
            OperatorParams p;
            p.width = n;
            p.rows = k;
            p.tokens = 1;
            p.type = k;
            p.mode = j;
            calls.push_back({Operator::qsa_select, {&indices_, &scores_, &scratch_, &reserved_}, p});
            if (calls.size() == 64) { gpu_.dispatch_batch(calls); calls.clear(); }
        }
    }
    if (!calls.empty()) gpu_.dispatch_batch(calls);
    // dispatch_batch invalidates qsa_select bindings 0 and 1 after every batch
    // on non-coherent memory, so this host read observes the sorted indices and
    // a following batch flush cannot overwrite them with stale host data.
    const uint32_t* sorted = static_cast<const uint32_t*>(indices_.data());
    for (uint32_t i = 0; i < need; ++i) {
        require(sorted[i] < total, "GPU QSA block order escaped the cache");
        order_[i] = sorted[i];
    }
    return order_.data();
}
} // namespace ps5_native
