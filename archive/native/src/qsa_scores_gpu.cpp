// SPDX-License-Identifier: MIT
#include "ps5_native/qsa_scores_gpu.hpp"

#include <cstring>
#include <stdexcept>

namespace ps5_native {
namespace {
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
}
QsaScoresGpu::QsaScoresGpu(VulkanCompute& gpu, const QsaConfig& config)
    : gpu_(gpu), config_(config) {
    require(config_.index_heads && config_.index_dimension && config_.block && config_.context,
            "invalid GPU QSA scoring geometry");
    blocks_ = config_.context / config_.block + 1;
    pooled_ = gpu_.make_buffer(size_t(blocks_) * config_.index_dimension * 4);
    index_query_ = gpu_.make_buffer(size_t(config_.index_heads) * config_.index_dimension * 4);
    spare_ = gpu_.make_buffer(size_t(config_.index_dimension) * 4);
    scores_ = gpu_.make_buffer(size_t(blocks_) * 4);
    reset();
}
void QsaScoresGpu::reset() {
    std::memset(scores_.data(), 0, scores_.bytes());
}
void QsaScoresGpu::append_pooled(uint32_t index, const float* row) {
    require(row && index < blocks_, "invalid GPU QSA pooled append");
    std::memcpy(static_cast<float*>(pooled_.data()) + size_t(index) * config_.index_dimension,
                row, size_t(config_.index_dimension) * 4);
}
void QsaScoresGpu::restore(const float* pooled, uint32_t blocks) {
    require(blocks <= blocks_, "GPU QSA pooled restore exceeds the block capacity");
    require((blocks == 0 && !pooled) || (blocks && pooled), "GPU QSA pooled restore is missing rows");
    const size_t row = size_t(config_.index_dimension) * 4;
    if (blocks) std::memcpy(pooled_.data(), pooled, size_t(blocks) * row);
    // A restore may replace a longer prefix with a shorter one. Rows past the
    // restored block count must not survive, because scoring reads only
    // `complete` of them but a later append would otherwise expose stale data.
    if (blocks < blocks_)
        std::memset(static_cast<uint8_t*>(pooled_.data()) + size_t(blocks) * row, 0,
                    size_t(blocks_ - blocks) * row);
}
const float* QsaScoresGpu::compute(uint32_t complete, uint32_t total,
                                   const float* index_query, const float* spare) {
    require(index_query && spare && complete <= total && total && total <= blocks_,
            "invalid GPU QSA scoring input");
    std::memcpy(index_query_.data(), index_query,
                size_t(config_.index_heads) * config_.index_dimension * 4);
    std::memcpy(spare_.data(), spare, size_t(config_.index_dimension) * 4);
    OperatorParams p;
    p.width = config_.index_dimension;
    p.rows = config_.index_heads;
    p.tokens = 1;
    p.type = complete;
    p.row_bytes = total;
    p.experts = blocks_;
    gpu_.dispatch(Operator::qsa_scores, {&pooled_, &index_query_, &scores_, &spare_}, p);
    return static_cast<const float*>(scores_.data());
}
} // namespace ps5_native
