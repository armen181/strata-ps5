// SPDX-License-Identifier: MIT
#include "ps5_native/qsa_attention_gpu.hpp"

#include <cmath>
#include <cstring>
#include <stdexcept>

namespace ps5_native {
namespace {
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
}
QsaAttentionGpu::QsaAttentionGpu(VulkanCompute& gpu, const QsaConfig& config)
    : gpu_(gpu), config_(config) {
    require(config_.heads && config_.heads <= 128 && config_.kv_heads && config_.kv_heads <= 64 &&
            config_.heads % config_.kv_heads == 0 && config_.dimension && config_.dimension <= 1024 &&
            config_.context && config_.context <= 131072,
            "invalid GPU QSA attention geometry");
    const uint64_t kv_width = uint64_t(config_.kv_heads) * config_.dimension;
    const uint64_t kv_bytes = uint64_t(config_.context) * 2 * kv_width * 4;
    require(kv_bytes <= (256ULL << 20), "GPU QSA KV cache exceeds 256 MiB");
    query_gate_ = gpu_.make_buffer(size_t(config_.heads) * 2 * config_.dimension * 4);
    kv_ = gpu_.make_buffer(size_t(kv_bytes));
    output_ = gpu_.make_buffer(size_t(config_.heads) * config_.dimension * 4);
    selected_ = gpu_.make_buffer(size_t(config_.context) * 4);
    reset();
}
void QsaAttentionGpu::reset() {
    std::memset(kv_.data(), 0, kv_.bytes());
}
void QsaAttentionGpu::append(uint32_t cell, const float* key, const float* value) {
    require(key && value && cell < config_.context, "invalid GPU QSA cache append");
    const size_t kv_width = size_t(config_.kv_heads) * config_.dimension;
    auto* target = static_cast<float*>(kv_.data()) + size_t(cell) * 2 * kv_width;
    std::memcpy(target, key, kv_width * 4);
    std::memcpy(target + kv_width, value, kv_width * 4);
}
void QsaAttentionGpu::restore(const float* keys, const float* values, uint32_t cells) {
    require(cells <= config_.context, "GPU QSA restore exceeds the KV capacity");
    require(cells == 0 || (keys && values), "GPU QSA restore is missing cells");
    const size_t kv_width = size_t(config_.kv_heads) * config_.dimension;
    auto* target = static_cast<float*>(kv_.data());
    for (uint32_t cell = 0; cell < cells; ++cell) {
        float* row = target + size_t(cell) * 2 * kv_width;
        std::memcpy(row, keys + size_t(cell) * kv_width, kv_width * 4);
        std::memcpy(row + kv_width, values + size_t(cell) * kv_width, kv_width * 4);
    }
    // Cells past `cells` are never read before an append overwrites them, but
    // clearing the first stale row keeps a debugger/snapshot from observing the
    // previous sequence's history.
    if (cells < config_.context)
        std::memset(target + size_t(cells) * 2 * kv_width, 0, kv_width * 2 * 4);
}
const float* QsaAttentionGpu::compute(const float* query, const float* gate,
                                      const std::vector<uint32_t>& selected, float scale) {
    require(query && gate && !selected.empty(), "invalid GPU QSA attention input");
    require(selected.size() <= 4096, "GPU QSA selection exceeds the shared score tile");
    require(std::isfinite(scale) && scale > 0, "invalid GPU QSA attention scale");
    for (uint32_t cell : selected) require(cell < config_.context, "GPU QSA selection outside context");
    auto* qg = static_cast<float*>(query_gate_.data());
    for (uint32_t head = 0; head < config_.heads; ++head) {
        std::memcpy(qg + size_t(head) * 2 * config_.dimension,
                    query + size_t(head) * config_.dimension, config_.dimension * 4);
        std::memcpy(qg + size_t(head) * 2 * config_.dimension + config_.dimension,
                    gate + size_t(head) * config_.dimension, config_.dimension * 4);
    }
    std::memcpy(selected_.data(), selected.data(), selected.size() * 4);
    OperatorParams p;
    p.width = config_.dimension;
    p.rows = config_.heads;
    p.tokens = 1;
    p.type = config_.kv_heads;
    p.row_bytes = uint32_t(selected.size());
    p.experts = config_.context;
    p.epsilon = scale;
    gpu_.dispatch(Operator::qsa_attention, {&query_gate_, &kv_, &output_, &selected_}, p);
    return static_cast<const float*>(output_.data());
}
} // namespace ps5_native
