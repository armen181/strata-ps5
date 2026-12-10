// SPDX-License-Identifier: MIT
#pragma once
#include "ps5_native/task_pool.hpp"
#include "ps5_native/dense_compute.hpp"
#include "ps5_native/model_weights.hpp"

#include <memory>
#include <vector>

namespace ps5_native {
class HcGpu;
// FP32 activation contract: GPU projections with CPU normalization/nonlinear
// operations. Synchronous, bounded, one sequence; no hidden BF16 rounding.
// `gpu_boundaries` moves the three elementwise boundaries (RMS normalization,
// stream combine, gated residual write) onto the device as well, so the two
// projections consume and produce device buffers directly. The default keeps
// the original CPU path, which remains the numerical reference.
class HcCompute {
public:
    HcCompute(VulkanCompute&, const HcWeights&, const std::vector<std::shared_ptr<ReadSource>>&,
              size_t matrix_budget=8U<<20, uint32_t max_tokens=4, float epsilon=1e-6f,
              bool gpu_boundaries=false);
    ~HcCompute();
    // Token-major [tokens][streams][hidden]. Results survive until next read.
    const float* read(const float* residual, uint32_t tokens);
    // Host-readable: the CPU vector, or the mapped device buffer on the GPU path.
    const float* injection() const;
    // Must follow a matching read. residual and output may be the same buffer;
    // output must not overlap block_output.
    void write(const float* residual, const float* block_output, float* output, uint32_t tokens) const;
    // Optional CPU workers for the CPU boundary loops: tokens run in parallel,
    // each with unchanged arithmetic, so results are bit-identical. The pool
    // must outlive this object; nullptr runs serially.
    void set_pool(TaskPool* pool) { pool_ = pool; }
private:
    TaskPool* pool_ = nullptr;
    template <class F> void for_tokens(uint32_t nt, const F& f) const;
    const float* read_gpu(const float* residual, uint32_t tokens);
    uint32_t hidden_, streams_, rank_, max_tokens_, last_tokens_=0;
    float epsilon_;
    std::vector<float> gamma_, normalized_, low_, mixed_, injection_;
    VulkanCompute* gpu_ = nullptr;
    std::unique_ptr<DenseCompute> down_, up_, inject_;
    // Allocated only when the opt-in GPU boundary path is enabled.
    std::unique_ptr<HcGpu> gpu_path_;
};
} // namespace ps5_native
