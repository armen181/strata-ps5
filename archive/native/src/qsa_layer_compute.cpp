// SPDX-License-Identifier: MIT
#include "ps5_native/qsa_layer_compute.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace ps5_native {
namespace { void require(bool ok,const char* msg) { if (!ok) throw std::runtime_error(msg); } }
QsaLayerCompute::QsaLayerCompute(VulkanCompute& gpu,const QsaLayerWeights& w,
                                const std::vector<std::shared_ptr<ReadSource>>& sources,
                                size_t matrix_budget,size_t state_budget,uint32_t nt,bool gpu_attention,bool gpu_scores,
                                bool gpu_norm,bool gpu_pool,bool gpu_select)
    : hidden_(w.hidden),max_tokens_(nt),gpu_(&gpu),norms_(w.norms) {
    require(hidden_ && hidden_<=32768 && nt && nt<=32,"invalid QSA layer input geometry");
    state_=std::make_unique<QsaState>(w.config,w.norms,state_budget);
    if (gpu_attention) gpu_attention_=std::make_unique<QsaAttentionGpu>(gpu,w.config);
    if (gpu_scores) gpu_scores_=std::make_unique<QsaScoresGpu>(gpu,w.config);
    if (gpu_norm) gpu_norm_=std::make_unique<QsaNormGpu>(gpu,w.config);
    if (gpu_pool) gpu_pool_=std::make_unique<QsaPoolGpu>(gpu,w.config);
    if (gpu_select) gpu_select_=std::make_unique<QsaRankGpu>(gpu,w.config);
    const auto& c=w.config;
    auto make=[&](const ExpertSpan& s,uint32_t cols,uint32_t rows) {
        require(s.columns==cols && s.rows==rows && s.shard<sources.size(),"QSA projection shape/source mismatch");
        return std::make_unique<DenseCompute>(gpu,s,sources[s.shard],matrix_budget,nt);
    };
    query_=make(w.query_gate,hidden_,2*c.heads*c.dimension);
    key_=make(w.key,hidden_,c.kv_heads*c.dimension);value_=make(w.value,hidden_,c.kv_heads*c.dimension);
    index_query_=make(w.index_query,hidden_,c.index_heads*c.index_dimension);
    index_key_=make(w.index_key,hidden_,c.index_dimension);output_=make(w.output,c.heads*c.dimension,hidden_);
    gated_.resize(size_t(nt)*c.heads*c.dimension);
}
void QsaLayerCompute::reset(uint32_t base) {
    state_->reset(base);
    if (gpu_attention_) gpu_attention_->reset();
    if (gpu_scores_) gpu_scores_->reset();
}
void QsaLayerCompute::restore(const std::vector<uint8_t>& data) {
    state_->restore(data);
    const auto& c = state_->config();
    const uint32_t cells = state_->size();
    // The restored CPU cache is authoritative. Repopulating the device stages
    // is what the audit's qsa_restore_probe was missing: it left the previous
    // sequence's keys, values and pooled scores in place, so the next GPU
    // attention used the wrong history (0.128 absolute error on the synthetic
    // case instead of 1.9e-8).
    if (gpu_attention_) gpu_attention_->restore(state_->key_cache(), state_->value_cache(), cells);
    if (gpu_scores_) gpu_scores_->restore(state_->pooled_cache(), cells / c.block);
    // QsaState::restore already drops the selection, cell scores and
    // block-score count: they are derived state that the next step recomputes.
}
const float* QsaLayerCompute::evaluate(const float* x,uint32_t nt) {
    require(x && nt && nt<=max_tokens_,"invalid QSA layer input/token count");
    require(state_->valid(),"QSA layer requires reset after a failed evaluation");
    require(uint64_t(state_->size())+nt<=state_->config().context,"QSA layer context capacity exhausted");
    for (size_t i=0;i<size_t(nt)*hidden_;++i) require(std::isfinite(x[i]),"nonfinite QSA layer input");
    const auto& c=state_->config();
    try {
        const float *q,*k,*v,*iq,*ik;
        if (query_->batchable() && key_->batchable() && value_->batchable() && index_query_->batchable() &&
            index_key_->batchable()) {
            // The five input projections share x: one submission.
            auto& in=query_->input_buffer();
            std::memcpy(in.data(),x,size_t(hidden_)*nt*4);
            gpu_->dispatch_batch({query_->call(in,nt),key_->call(in,nt),value_->call(in,nt),
                                  index_query_->call(in,nt),index_key_->call(in,nt)});
            q=query_->output();k=key_->output();v=value_->output();iq=index_query_->output();ik=index_key_->output();
        } else {
            q=query_->evaluate(x,nt);k=key_->evaluate(x,nt);v=value_->evaluate(x,nt);
            iq=index_query_->evaluate(x,nt);ik=index_key_->evaluate(x,nt);
        }
        const float scale=c.attention_scale ? c.attention_scale : float(1/std::sqrt(double(c.dimension)));
        for (uint32_t t=0;t<nt;++t) {
            const float* q_token=q+size_t(t)*2*c.heads*c.dimension;
            const float* k_token=k+size_t(t)*c.kv_heads*c.dimension;
            const float* v_token=v+size_t(t)*c.kv_heads*c.dimension;
            const float* iq_token=iq+size_t(t)*c.index_heads*c.index_dimension;
            const float* ik_token=ik+size_t(t)*c.index_dimension;
            bool pool_due=false;
            if (gpu_norm_) {
                const uint32_t pos=state_->position();
                const double rope_base=c.rope_base;
                const auto& qn=gpu_norm_->normalize_query(
                    query_->output_buffer(),norms_.query,pos,rope_base,
                    t*c.heads*2*c.dimension);
                const auto& kn=gpu_norm_->normalize_key(
                    key_->output_buffer(),norms_.key,pos,rope_base,
                    t*c.kv_heads*c.dimension);
                const auto& iqn=gpu_norm_->normalize_index_query(
                    index_query_->output_buffer(),norms_.index_query,pos,rope_base,
                    t*c.index_heads*c.index_dimension);
                pool_due=state_->prepare_cache_normed(
                    static_cast<const float*>(qn.data()),static_cast<const float*>(kn.data()),
                    static_cast<const float*>(iqn.data()),q_token,v_token,ik_token,gpu_pool_!=nullptr);
            } else {
                pool_due=state_->prepare_cache(q_token,k_token,v_token,iq_token,ik_token,gpu_pool_!=nullptr);
            }
            if (pool_due) {
                require(gpu_pool_!=nullptr,"QSA deferred pooling requires the GPU pooling stage");
                // The pooled row position is the first cell of the completed block.
                const float* pooled=gpu_pool_->compute(state_->raw_block(),norms_.index_key.data(),
                                                       state_->position()-c.block,c.rope_base);
                state_->install_pooled_row(pooled);
            }
            if (gpu_scores_) {
                if (state_->pooled_updated())
                    gpu_scores_->append_pooled(state_->pooled_update_index(),
                                               state_->pooled_row(state_->pooled_update_index()));
                const float* block_scores=gpu_scores_->compute(
                    state_->complete_blocks(),state_->total_blocks(),state_->index_query(),state_->spare());
                const uint32_t total=state_->total_blocks();
                if (gpu_select_ && gpu_select_->supports(total)) {
                    // The device scores already carry the incomplete-block 1e9
                    // offset. Rank blocks on the GPU, then expand on the CPU.
                    state_->install_block_scores(block_scores,total);
                    const uint32_t width=std::min(state_->size(),c.top_k+c.block-1);
                    uint32_t count=0;
                    const uint32_t* order=gpu_select_->rank(block_scores,total,width,count);
                    state_->select_from_block_order(order,count);
                } else {
                    state_->select_from_scores(block_scores,total);
                }
            } else {
                // Without device scores there is nothing to hand to the GPU
                // ranker; the complete CPU selection stays the fallback.
                state_->select_cpu();
            }
            const float* out;
            if (gpu_attention_) {
                gpu_attention_->append(state_->last_cell(),state_->last_key(),state_->last_value());
                const float* device=gpu_attention_->compute(state_->query(),state_->gate(),state_->selected(),scale);
                state_->set_attention_output(device);
                out=state_->output();
            } else {
                out=state_->attention_cpu();
            }
            std::memcpy(gated_.data()+size_t(t)*c.heads*c.dimension,out,size_t(c.heads)*c.dimension*4);
        }
        const float* out=output_->evaluate(gated_.data(),nt);
        for (size_t i=0;i<size_t(nt)*hidden_;++i) require(std::isfinite(out[i]),"nonfinite QSA layer output");
        return out;
    } catch (...) { state_->invalidate();throw; }
}
} // namespace ps5_native
