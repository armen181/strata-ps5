// SPDX-License-Identifier: MIT
#include "ps5_native/qsa_pool_gpu.hpp"

#include <cmath>
#include <cstring>
#include <stdexcept>

namespace ps5_native {
namespace {
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
}
QsaPoolGpu::QsaPoolGpu(VulkanCompute& gpu, const QsaConfig& config)
    : gpu_(gpu), config_(config) {
    require(config_.index_dimension && config_.index_dimension <= 1024 &&
            config_.block >= 2 && config_.rotated && config_.rotated % 2 == 0 &&
            config_.rotated <= config_.index_dimension,
            "invalid GPU QSA pooling geometry");
    raw_block_ = gpu_.make_buffer(size_t(config_.block) * config_.index_dimension * 4);
    gamma_ = gpu_.make_buffer(size_t(config_.index_dimension) * 4);
    output_ = gpu_.make_buffer(size_t(config_.index_dimension) * 4);
    scratch_ = gpu_.make_buffer(4);
}
const float* QsaPoolGpu::compute(const float* raw_block, const float* gamma,
                                 uint32_t position, double rope_base) {
    require(raw_block && gamma, "missing GPU QSA pooling input");
    require(std::isfinite(rope_base) && rope_base > 1, "invalid GPU QSA RoPE base");
    std::memcpy(raw_block_.data(), raw_block,
                size_t(config_.block) * config_.index_dimension * 4);
    std::memcpy(gamma_.data(), gamma, size_t(config_.index_dimension) * 4);
    const float log2base = float(std::log2(rope_base));
    uint32_t log2bits = 0;
    std::memcpy(&log2bits, &log2base, 4);
    OperatorParams p;
    p.width = config_.index_dimension;
    p.rows = config_.block;
    p.tokens = 1;
    p.type = config_.rotated;
    p.experts = position;
    p.out_rows = log2bits;
    p.epsilon = config_.epsilon;
    gpu_.dispatch(Operator::qsa_pool, {&raw_block_, &gamma_, &output_, &scratch_}, p);
    return static_cast<const float*>(output_.data());
}
} // namespace ps5_native
