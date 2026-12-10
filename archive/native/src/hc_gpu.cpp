// SPDX-License-Identifier: MIT
#include "ps5_native/hc_gpu.hpp"

#include <cmath>
#include <cstring>
#include <stdexcept>

namespace ps5_native {
namespace {
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
}
HcGpu::HcGpu(VulkanCompute& gpu, uint32_t hidden, uint32_t streams, uint32_t max_tokens, float epsilon,
             const std::vector<float>& gamma)
    : gpu_(gpu), hidden_(hidden), streams_(streams), max_tokens_(max_tokens), epsilon_(epsilon) {
    const size_t dim = size_t(hidden) * streams;
    require(hidden && hidden <= 32768 && streams >= 2 && streams <= 16 && dim <= 262144 &&
            max_tokens && max_tokens <= 32 && std::isfinite(epsilon) && epsilon > 0 && gamma.size() == dim,
            "invalid GPU HC boundary geometry/constants");
    gamma_ = gpu_.make_buffer(dim * 4);
    residual_ = gpu_.make_buffer(dim * max_tokens * 4);
    normalized_ = gpu_.make_buffer(dim * max_tokens * 4);
    output_ = gpu_.make_buffer(dim * max_tokens * 4);
    block_ = gpu_.make_buffer(size_t(hidden) * max_tokens * 4);
    mixed_ = gpu_.make_buffer(size_t(hidden) * max_tokens * 4);
    scratch_ = gpu_.make_buffer(4);
    std::memcpy(gamma_.data(), gamma.data(), dim * 4);
}
const ComputeBuffer& HcGpu::normalize(const float* residual, uint32_t tokens) {
    require(residual && tokens && tokens <= max_tokens_, "invalid GPU HC normalization input");
    std::memcpy(residual_.data(), residual, stream_floats(tokens) * 4);
    OperatorParams p;
    p.width = hidden_;
    p.rows = streams_; // stream count; the token stride is rows*width
    p.tokens = tokens;
    p.epsilon = epsilon_;
    gpu_.dispatch(Operator::hc_norm, {&residual_, &gamma_, &normalized_, &scratch_}, p);
    return normalized_;
}
const ComputeBuffer& HcGpu::combine(const ComputeBuffer& normalized, const ComputeBuffer& gates, uint32_t tokens) {
    require(tokens && tokens <= max_tokens_ && normalized.bytes() >= stream_floats(tokens) * 4 &&
            gates.bytes() >= stream_floats(tokens) * 4, "invalid GPU HC stream-combine window");
    OperatorParams p;
    p.width = hidden_;
    p.rows = streams_;
    p.tokens = tokens;
    gpu_.dispatch(Operator::hc_combine,
                  {const_cast<ComputeBuffer*>(&normalized), const_cast<ComputeBuffer*>(&gates), &mixed_, &scratch_}, p);
    return mixed_;
}
void HcGpu::write(const float* residual, const float* block_output, const ComputeBuffer& injection,
                  float* output, uint32_t tokens) {
    require(residual && block_output && output && tokens && tokens <= max_tokens_ &&
            injection.bytes() >= size_t(streams_) * tokens * 4, "invalid GPU HC residual-write input");
    std::memcpy(residual_.data(), residual, stream_floats(tokens) * 4);
    std::memcpy(block_.data(), block_output, size_t(hidden_) * tokens * 4);
    OperatorParams p;
    p.width = hidden_;
    p.rows = streams_;
    p.tokens = tokens;
    gpu_.dispatch(Operator::hc_write,
                  {&residual_, &block_, &output_, const_cast<ComputeBuffer*>(&injection)}, p);
    std::memcpy(output, output_.data(), stream_floats(tokens) * 4);
}
} // namespace ps5_native
