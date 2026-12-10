// SPDX-License-Identifier: MIT
#include "ps5_native/hc_compute.hpp"
#include "ps5_native/hc_gpu.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace ps5_native {
namespace {
void require(bool ok,const char* msg) { if (!ok) throw std::runtime_error(msg); }
float sigmoid(float x) { return x>=0 ? 1.f/(1.f+std::exp(-x)) : std::exp(x)/(1.f+std::exp(x)); }
}
HcCompute::HcCompute(VulkanCompute& gpu,const HcWeights& w,const std::vector<std::shared_ptr<ReadSource>>& sources,
                     size_t budget,uint32_t nt,float epsilon,bool gpu_boundaries)
    : hidden_(w.hidden),streams_(w.streams),rank_(w.rank),max_tokens_(nt),epsilon_(epsilon),gamma_(w.gamma) {
    const uint64_t dim=uint64_t(hidden_)*streams_;
    require(hidden_ && hidden_<=32768 && streams_>=2 && streams_<=16 && rank_ && rank_<=4096 && dim<=262144 &&
            nt && nt<=32 && std::isfinite(epsilon) && epsilon>0 && gamma_.size()==dim,"invalid HC geometry/constants");
    for (float v : gamma_) require(std::isfinite(v),"nonfinite HC gamma");
    auto make=[&](const ExpertSpan& s,uint32_t cols,uint32_t rows) {
        require(s.columns==cols && s.rows==rows && s.shard<sources.size(),"HC projection shape/source mismatch");
        return std::make_unique<DenseCompute>(gpu,s,sources[s.shard],budget,nt);
    };
    gpu_=&gpu;
    down_=make(w.down,uint32_t(dim),rank_);up_=make(w.up,rank_,uint32_t(dim));
    if (!w.final) inject_=make(w.inject,uint32_t(dim),streams_);
    normalized_.resize(size_t(dim)*nt);low_.resize(size_t(rank_)*nt);
    mixed_.resize(size_t(hidden_)*nt);injection_.resize(size_t(streams_)*nt);
    // The per-layer HC buffers are charged through MemoryPlanGeometry::gpu_hc
    // when a plan is in use; without a plan they are bounded by the executor's
    // own allocation limit.
    if (gpu_boundaries) gpu_path_=std::make_unique<HcGpu>(gpu,hidden_,streams_,max_tokens_,epsilon_,gamma_);
}
HcCompute::~HcCompute()=default;
template <class F> void HcCompute::for_tokens(uint32_t nt,const F& f) const {
    if (pool_ && nt>1) pool_->run(nt,[&](size_t t,unsigned) { f(uint32_t(t)); });
    else for (uint32_t t=0;t<nt;++t) f(t);
}
const float* HcCompute::read(const float* r,uint32_t nt) {
    last_tokens_=0;
    require(r && nt && nt<=max_tokens_,"invalid HC residual/token count");
    if (gpu_path_) return read_gpu(r,nt);
    const size_t dim=size_t(hidden_)*streams_;
    for_tokens(nt,[&](uint32_t t) { for (uint32_t c=0;c<streams_;++c) {
        const auto start=size_t(t)*dim+size_t(c)*hidden_;
        double sum=0;
        for (uint32_t d=0;d<hidden_;++d) {
            const float v=r[start+d];require(std::isfinite(v),"nonfinite HC residual");sum+=double(v)*v;
        }
        const float scale=float(1.0/std::sqrt(sum/hidden_+epsilon_));
        for (uint32_t d=0;d<hidden_;++d) normalized_[start+d]=r[start+d]*scale*gamma_[size_t(c)*hidden_+d];
    } });
    // The down and inject projections both read the normalized rows: one
    // submission when both are resident.
    const bool paired=inject_ && down_->batchable() && inject_->batchable();
    const float* projected;
    if (paired) {
        auto& in=down_->input_buffer();
        std::memcpy(in.data(),normalized_.data(),size_t(dim)*nt*4);
        gpu_->dispatch_batch({down_->call(in,nt),inject_->call(in,nt)});
        projected=down_->output();
    } else {
        projected=down_->evaluate(normalized_.data(),nt);
    }
    for (size_t i=0;i<size_t(rank_)*nt;++i) {
        const float v=projected[i]/float(streams_);require(std::isfinite(v),"nonfinite HC down projection");low_[i]=v*sigmoid(v);
    }
    const float* gates=up_->evaluate(low_.data(),nt);
    for_tokens(nt,[&](uint32_t t) { for (uint32_t d=0;d<hidden_;++d) {
        float sum=0;
        for (uint32_t c=0;c<streams_;++c) {
            const auto i=size_t(t)*dim+size_t(c)*hidden_+d;
            require(std::isfinite(gates[i]),"nonfinite HC up projection");
            sum+=normalized_[i]*sigmoid(gates[i]);
        }
        mixed_[size_t(t)*hidden_+d]=sum/float(streams_);
    } });
    if (inject_) {
        const float* values=paired ? inject_->output() : inject_->evaluate(normalized_.data(),nt);
        for (size_t i=0;i<size_t(streams_)*nt;++i) require(std::isfinite(values[i]),"nonfinite HC injection");
        std::copy(values,values+size_t(streams_)*nt,injection_.begin());
    }
    last_tokens_=nt;return mixed_.data();
}
// Same arithmetic as the CPU path with the normalization, combine and residual
// write executed on the device. The low-rank SiLU stays on the CPU, exactly as
// the reference does it, so both paths share one rounding point.
const float* HcCompute::read_gpu(const float* residual,uint32_t nt) {
    const ComputeBuffer& normalized=gpu_path_->normalize(residual,nt);
    const float* projected=down_->evaluate_buffer(normalized,nt);
    for (size_t i=0;i<size_t(rank_)*nt;++i) {
        const float v=projected[i]/float(streams_);require(std::isfinite(v),"nonfinite HC down projection");low_[i]=v*sigmoid(v);
    }
    const float* gates=up_->evaluate(low_.data(),nt);
    (void)gates; // the combine reads the device output buffer, not the host copy
    const float* mixed=static_cast<const float*>(
        gpu_path_->combine(normalized,up_->output_buffer(),nt).data());
    for (size_t i=0;i<size_t(hidden_)*nt;++i) require(std::isfinite(mixed[i]),"nonfinite HC up projection");
    if (inject_) {
        const float* values=inject_->evaluate_buffer(normalized,nt);
        for (size_t i=0;i<size_t(streams_)*nt;++i) require(std::isfinite(values[i]),"nonfinite HC injection");
    }
    last_tokens_=nt;return mixed;
}
const float* HcCompute::injection() const {
    require(inject_ && last_tokens_,"HC injection unavailable before read or for final mixer");
    if (gpu_path_) return static_cast<const float*>(inject_->output_buffer().data());
    return injection_.data();
}
void HcCompute::write(const float* r,const float* b,float* out,uint32_t nt) const {
    require(r && b && out && inject_ && nt && nt==last_tokens_,"HC write requires a matching successful read");
    if (gpu_path_) {
        gpu_path_->write(r,b,inject_->output_buffer(),out,nt);return;
    }
    for_tokens(nt,[&](uint32_t t) { for (uint32_t c=0;c<streams_;++c) {
        const float weight=2*sigmoid(injection_[size_t(t)*streams_+c]/float(streams_));
        for (uint32_t d=0;d<hidden_;++d) {
            const auto i=(size_t(t)*streams_+c)*hidden_+d;
            out[i]=r[i]+b[size_t(t)*hidden_+d]*weight;
        }
    } });
}
} // namespace ps5_native
