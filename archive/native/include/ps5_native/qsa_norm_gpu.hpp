// SPDX-License-Identifier: MIT
#pragma once
#include "ps5_native/qsa_state.hpp"
#include "ps5_native/vulkan_compute.hpp"

namespace ps5_native {

// GPU per-head RMS normalization + partial NeoX RoPE for QSA.
class QsaNormGpu {
public:
    QsaNormGpu(VulkanCompute&, const QsaConfig&);
    // input rows are [rows][input_stride]; query output is [rows][dimension].
    // input_offset is in floats, selecting one token inside a batched buffer.
    const ComputeBuffer& normalize_query(ComputeBuffer& input, const std::vector<float>& gamma,
                                         uint32_t position, double rope_base, uint32_t input_offset = 0);
    const ComputeBuffer& normalize_key(ComputeBuffer& input, const std::vector<float>& gamma,
                                       uint32_t position, double rope_base, uint32_t input_offset = 0);
    const ComputeBuffer& normalize_index_query(ComputeBuffer& input, const std::vector<float>& gamma,
                                               uint32_t position, double rope_base, uint32_t input_offset = 0);
private:
    const ComputeBuffer& normalize(ComputeBuffer& input, const std::vector<float>& gamma,
                                   uint32_t rows, uint32_t width, uint32_t input_stride,
                                   uint32_t rotated, uint32_t position, double rope_base,
                                   uint32_t input_offset, ComputeBuffer& output);
    VulkanCompute& gpu_;
    QsaConfig config_;
    ComputeBuffer query_, key_, index_query_, gamma_, scratch_;
};

} // namespace ps5_native
