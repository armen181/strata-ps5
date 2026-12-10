// SPDX-License-Identifier: MIT
#pragma once
#include "ps5_native/dense_compute.hpp"
#include "ps5_native/model_weights.hpp"
#include "ps5_native/qsa_attention_gpu.hpp"
#include "ps5_native/qsa_norm_gpu.hpp"
#include "ps5_native/qsa_pool_gpu.hpp"
#include "ps5_native/qsa_rank_gpu.hpp"
#include "ps5_native/qsa_scores_gpu.hpp"

namespace ps5_native {
// Complete causal text QSA sublayer. Dense projections use Vulkan; normalization,
// RoPE, indexer, FP32 cache, selection and attention use the bounded CPU state
// unless the matching optional GPU stage is enabled. The GPU selection ranker
// only orders device block scores; its cell expansion stays in QsaState, and it
// is active only together with GPU scores. Owns one contiguous sequence. All
// activations are FP32. No HC or MoE here.
class QsaLayerCompute {
public:
    QsaLayerCompute(VulkanCompute&, const QsaLayerWeights&, const std::vector<std::shared_ptr<ReadSource>>&,
                    size_t matrix_budget=8U<<20, size_t state_budget=256U<<20, uint32_t max_tokens=4,
                    bool gpu_attention=false, bool gpu_scores=false, bool gpu_norm=false,
                    bool gpu_pool=false, bool gpu_select=false);
    void reset(uint32_t position_base=0);
    const float* evaluate(const float* token_major_input,uint32_t tokens);
    const QsaState& state() const { return *state_; }
    std::vector<uint8_t> snapshot() const { return state_->snapshot(); }
    // Full checkpoint restore. The CPU QsaState is authoritative; any enabled
    // GPU stage is repopulated from it, because the device KV cache and pooled
    // score rows describe the sequence that was evaluated before the restore,
    // which is not necessarily the restored prefix.
    void restore(const std::vector<uint8_t>& data);
    QsaWindowState window_state() const { return state_->window_state(); }
    void restore_window(const QsaWindowState& state) { state_->restore_window(state); }
    // CPU attention workers (QsaState::set_pool).
    void set_pool(TaskPool* pool) { state_->set_pool(pool); }
private:
    uint32_t hidden_,max_tokens_;
    VulkanCompute* gpu_ = nullptr;
    std::unique_ptr<DenseCompute> query_,key_,value_,index_query_,index_key_,output_;
    std::unique_ptr<QsaState> state_;
    std::unique_ptr<QsaAttentionGpu> gpu_attention_;
    std::unique_ptr<QsaScoresGpu> gpu_scores_;
    std::unique_ptr<QsaNormGpu> gpu_norm_;
    std::unique_ptr<QsaPoolGpu> gpu_pool_;
    std::unique_ptr<QsaRankGpu> gpu_select_;
    QsaNorms norms_;
    std::vector<float> gated_;
};
} // namespace ps5_native
