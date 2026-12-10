// SPDX-License-Identifier: MIT
#include "ps5_native/qsa_norm_gpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace ps5_native {
namespace {
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
}
QsaNormGpu::QsaNormGpu(VulkanCompute& gpu, const QsaConfig& config)
    : gpu_(gpu), config_(config) {
    require(config_.heads && config_.kv_heads && config_.dimension && config_.index_heads &&
            config_.index_dimension && config_.rotated && config_.rotated % 2 == 0,
            "invalid GPU QSA norm geometry");
    const size_t max_dim = std::max(config_.dimension, config_.index_dimension);
    query_ = gpu_.make_buffer(size_t(config_.heads) * config_.dimension * 4);
    key_ = gpu_.make_buffer(size_t(config_.kv_heads) * config_.dimension * 4);
    index_query_ = gpu_.make_buffer(size_t(config_.index_heads) * config_.index_dimension * 4);
    gamma_ = gpu_.make_buffer(max_dim * 4);
    scratch_ = gpu_.make_buffer(4);
}
const ComputeBuffer& QsaNormGpu::normalize(ComputeBuffer& input, const std::vector<float>& gamma,
                                           uint32_t rows, uint32_t width, uint32_t input_stride,
                                           uint32_t rotated, uint32_t position, double rope_base,
                                           uint32_t input_offset, ComputeBuffer& output) {
    require(!gamma.empty() && gamma.size() == width, "GPU QSA gamma shape differs");
    require(input_stride >= width && rotated <= width && rotated % 2 == 0, "invalid GPU QSA norm geometry");
    require(input.bytes() >= (size_t(input_offset) + size_t(rows) * input_stride) * 4,
            "GPU QSA norm input buffer too small");
    require(std::isfinite(rope_base) && rope_base > 1, "invalid GPU QSA RoPE base");
    std::memcpy(gamma_.data(), gamma.data(), size_t(width) * 4);
    const float log2base = float(std::log2(rope_base));
    uint32_t log2bits = 0;
    std::memcpy(&log2bits, &log2base, 4);
    OperatorParams p;
    p.width = width;
    p.rows = rows;
    p.tokens = 1;
    p.type = rotated;
    p.row_bytes = input_stride;
    p.byte_offset = input_offset;
    p.experts = position;
    p.out_rows = log2bits;
    p.epsilon = config_.epsilon;
    gpu_.dispatch(Operator::qsa_norm_rope, {&input, &gamma_, &output, &scratch_}, p);
    return output;
}
const ComputeBuffer& QsaNormGpu::normalize_query(ComputeBuffer& input, const std::vector<float>& gamma,
                                                 uint32_t position, double rope_base, uint32_t input_offset) {
    return normalize(input, gamma, config_.heads, config_.dimension, 2 * config_.dimension,
                     config_.rotated, position, rope_base, input_offset, query_);
}
const ComputeBuffer& QsaNormGpu::normalize_key(ComputeBuffer& input, const std::vector<float>& gamma,
                                               uint32_t position, double rope_base, uint32_t input_offset) {
    return normalize(input, gamma, config_.kv_heads, config_.dimension, config_.dimension,
                     config_.rotated, position, rope_base, input_offset, key_);
}
const ComputeBuffer& QsaNormGpu::normalize_index_query(ComputeBuffer& input, const std::vector<float>& gamma,
                                                       uint32_t position, double rope_base, uint32_t input_offset) {
    return normalize(input, gamma, config_.index_heads, config_.index_dimension, config_.index_dimension,
                     config_.rotated, position, rope_base, input_offset, index_query_);
}
} // namespace ps5_native
