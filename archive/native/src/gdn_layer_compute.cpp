// SPDX-License-Identifier: MIT
#include "ps5_native/gdn_layer_compute.hpp"
#include <cstring>
#include <cmath>
#include <stdexcept>

namespace ps5_native {
namespace {
void require(bool ok,const char* msg) { if (!ok) throw std::runtime_error(msg); }
}
GdnLayerCompute::GdnLayerCompute(VulkanCompute& gpu,const GdnLayerWeights& w,
                                const std::vector<std::shared_ptr<ReadSource>>& sources,
                                size_t budget,uint32_t nt,float epsilon)
    : hidden_(w.hidden),max_tokens_(nt),gpu_(&gpu) {
    require(hidden_ && hidden_<=32768 && w.key_heads && w.key_heads<=64 && w.value_heads && w.value_heads<=64 &&
            w.value_heads%w.key_heads==0 && nt && nt<=32,"invalid full GDN geometry");
    const uint32_t channels=(2*w.key_heads+w.value_heads)*128,values=w.value_heads*128;
    auto make=[&](const ExpertSpan& s,uint32_t cols,uint32_t rows) {
        require(s.columns==cols && s.rows==rows && s.shard<sources.size(),"GDN projection shape/source mismatch");
        return std::make_unique<DenseCompute>(gpu,s,sources[s.shard],budget,nt);
    };
    qkv_=make(w.qkv,hidden_,channels);z_=make(w.z,hidden_,values);
    alpha_=make(w.alpha,hidden_,w.value_heads);beta_=make(w.beta,hidden_,w.value_heads);
    output_=make(w.output,values,hidden_);
    recurrent_=std::make_unique<GdnCompute>(gpu,w.key_heads,w.value_heads,w.recurrent,nt,epsilon);
    reset();
}
void GdnLayerCompute::reset(const float* h,const float* s) {
    state_valid_=false;recurrent_->reset(h,s);state_valid_=true;
}
const float* GdnLayerCompute::state() const {
    require(state_valid_,"GDN sequence requires reset after a failed evaluation");return recurrent_->state();
}
const float* GdnLayerCompute::history() const {
    require(state_valid_,"GDN sequence requires reset after a failed evaluation");return recurrent_->history();
}
std::vector<uint8_t> GdnLayerCompute::snapshot() const {
    require(state_valid_,"GDN sequence requires reset after a failed evaluation");
    return recurrent_->snapshot();
}
void GdnLayerCompute::restore(const std::vector<uint8_t>& data) {
    recurrent_->restore(data);
    state_valid_=true;
}
uint64_t GdnLayerCompute::checkpoint_bytes() const { return recurrent_->checkpoint_bytes(); }
const float* GdnLayerCompute::evaluate(const float* x,uint32_t nt) {
    require(x && nt && nt<=max_tokens_,"invalid full GDN input/token count");
    require(state_valid_,"GDN sequence requires reset after a failed evaluation");
    for (size_t i=0;i<size_t(hidden_)*nt;++i) require(std::isfinite(x[i]),"nonfinite full GDN input");
    try {
        const float* alpha;const float* beta;
        if (qkv_->batchable() && z_->batchable() && alpha_->batchable() && beta_->batchable()) {
            // The four input projections share x: one submission.
            auto& in=qkv_->input_buffer();
            std::memcpy(in.data(),x,size_t(hidden_)*nt*4);
            gpu_->dispatch_batch({qkv_->call(in,nt),z_->call(in,nt),alpha_->call(in,nt),beta_->call(in,nt)});
            alpha=alpha_->output();beta=beta_->output();
        } else {
            (void)qkv_->evaluate(x,nt);(void)z_->evaluate(x,nt);
            alpha=alpha_->evaluate(x,nt);beta=beta_->evaluate(x,nt);
        }
        // qkv/z already live in mapped device buffers; pass them through
        // instead of copying them into the recurrent executor.
        const float* value=recurrent_->evaluate_buffers(qkv_->output_buffer(),z_->output_buffer(),
                                                       alpha,beta,nt);
        const float* out=output_->evaluate(value,nt);
        for (size_t i=0;i<size_t(hidden_)*nt;++i) require(std::isfinite(out[i]),"nonfinite full GDN output");
        return out;
    } catch (...) {
        // A failure can occur after recurrence advanced, e.g. a tiled output
        // read. Prevent a retry from silently advancing the sequence twice.
        state_valid_=false;throw;
    }
}
} // namespace ps5_native
