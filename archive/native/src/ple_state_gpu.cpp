// SPDX-License-Identifier: MIT
#include "ps5_native/ple_state_gpu.hpp"
#include "ps5_native/snapshot.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace ps5_native {
namespace {
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
void finite(const float* values, size_t count) {
    for (size_t i = 0; i < count; ++i) require(std::isfinite(values[i]), "nonfinite PLE activation/constant");
}
}
PleStateGpu::PleStateGpu(VulkanCompute& gpu, PleConfig config, PleConstants constants, size_t budget)
    : gpu_(gpu), config_(std::move(config)), constants_(std::move(constants)) {
    validate_ple_config(config_);
    const auto& c = config_;
    const uint64_t channel_count = channels();
    history_length_ = (c.kernel - 1) * c.ngram;
    const uint64_t history_floats = std::max<uint64_t>(1, channel_count * size_t(history_length_));
    const uint64_t floats = channel_count * 3 + (channel_count * 3 + channel_count * c.kernel) +
                            history_floats + channel_count;
    require(budget && budget <= (256U << 20) && floats * 4 <= budget, "PLE state/constant budget exceeded");
    require(constants_.key_norm.size() == channel_count && constants_.query_norm.size() == channel_count &&
            constants_.conv_norm.size() == channel_count && constants_.conv.size() == channel_count * c.kernel,
            "invalid PLE constant shapes");
    for (const auto* v : {&constants_.key_norm, &constants_.query_norm, &constants_.conv_norm, &constants_.conv})
        finite(v->data(), v->size());
    inputs_ = gpu_.make_buffer(size_t(channel_count) * 3 * 4);
    constants_buffer_ = gpu_.make_buffer(size_t(channel_count * 3 + channel_count * c.kernel) * 4);
    history_ = gpu_.make_buffer(size_t(history_floats) * 4);
    output_ = gpu_.make_buffer(size_t(channel_count) * 4);
    auto* packed = static_cast<float*>(constants_buffer_.data());
    std::memcpy(packed, constants_.key_norm.data(), size_t(channel_count) * 4);
    std::memcpy(packed + channel_count, constants_.query_norm.data(), size_t(channel_count) * 4);
    std::memcpy(packed + 2 * channel_count, constants_.conv_norm.data(), size_t(channel_count) * 4);
    std::memcpy(packed + 3 * channel_count, constants_.conv.data(),
                size_t(channel_count) * c.kernel * 4);
    reset();
}
void PleStateGpu::reset() {
    std::memset(history_.data(), 0, history_.bytes());
    size_ = 0;
    cursor_ = 0;
    valid_ = true;
}
const float* PleStateGpu::step(const float* hidden, const float* key, const float* value) {
    require(valid_, "PLE state requires reset after failure");
    require(hidden && key && value, "null PLE activation");
    const auto& c = config_;
    const size_t channel_count = channels();
    finite(hidden, channel_count);
    finite(key, channel_count);
    finite(value, c.hidden);
    require(size_ != UINT64_MAX, "PLE sequence length overflow");
    try {
        auto* packed = static_cast<float*>(inputs_.data());
        std::memcpy(packed, hidden, channel_count * 4);
        std::memcpy(packed + channel_count, key, channel_count * 4);
        std::memcpy(packed + 2 * channel_count, value, size_t(c.hidden) * 4);
        OperatorParams p;
        p.width = c.hidden;
        p.rows = c.streams;
        p.tokens = c.kernel;
        p.type = c.ngram;
        p.experts = history_length_;
        p.mode = cursor_;
        p.epsilon = c.epsilon;
        gpu_.dispatch(Operator::ple_state, {&inputs_, &constants_buffer_, &history_, &output_}, p);
        const auto* result = static_cast<const float*>(output_.data());
        finite(result, channel_count);
        if (history_length_) cursor_ = (cursor_ + 1) % history_length_;
        ++size_;
        return result;
    } catch (...) {
        invalidate();
        throw;
    }
}
uint64_t PleStateGpu::checkpoint_bytes() const {
    // 11 u32 header words plus the history ring, matching snapshot().
    return 11 * 4 + channels() * size_t(history_length_) * 4;
}
std::vector<uint8_t> PleStateGpu::snapshot() const {
    SnapshotWriter w;
    w.u32(0x504c5331); w.u32(1);
    w.u32(config_.hidden); w.u32(config_.streams); w.u32(config_.kernel); w.u32(config_.ngram);
    w.u32(config_.heads()); w.u32(config_.head_dimension); w.u32(config_.vocabulary);
    w.u32(history_length_); w.u32(cursor_); w.u64(size_); w.boolean(valid_);
    w.raw(history_.data(), channels() * size_t(history_length_) * 4);
    return w.finish();
}
void PleStateGpu::restore(const std::vector<uint8_t>& data) {
    SnapshotReader r(data);
    if (r.u32() != 0x504c5331 || r.u32() != 1) throw std::runtime_error("unknown PLE state snapshot");
    if (r.u32() != config_.hidden || r.u32() != config_.streams || r.u32() != config_.kernel ||
        r.u32() != config_.ngram || r.u32() != config_.heads() || r.u32() != config_.head_dimension ||
        r.u32() != config_.vocabulary || r.u32() != history_length_)
        throw std::runtime_error("PLE state snapshot geometry differs");
    const uint32_t cursor = r.u32();
    const uint64_t size = r.u64();
    const bool valid = r.boolean();
    if (history_length_ ? cursor >= history_length_ : cursor != 0)
        throw std::runtime_error("PLE snapshot cursor is invalid");
    r.raw(history_.data(), channels() * size_t(history_length_) * 4);
    r.end();
    cursor_ = cursor;
    size_ = size;
    valid_ = valid;
}
} // namespace ps5_native
