// SPDX-License-Identifier: MIT
#include "ps5_native/gdn_compute.hpp"
#include "ps5_native/snapshot.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace ps5_native {
namespace {
void require(bool ok,const char* message) { if (!ok) throw std::runtime_error(message); }
void copy(ComputeBuffer& out,const float* in,size_t n) { std::memcpy(out.data(),in,n*sizeof(float)); }
}
GdnCompute::GdnCompute(VulkanCompute& gpu,uint32_t hk,uint32_t hv,const GdnWeights& w,uint32_t nt,float eps)
    : gpu_(gpu),hk_(hk),hv_(hv),max_tokens_(nt),channels_(0),epsilon_(eps) {
    require(hk && hk<=64 && hv && hv<=64 && hv%hk==0 && nt && nt<=32 &&
            std::isfinite(eps) && eps>0,"invalid GDN executor geometry");
    channels_=(2*hk+hv)*128;
    require(w.conv.size()==size_t(channels_)*4 && w.dt.size()==hv && w.a.size()==hv && w.gamma.size()==128,
            "GDN weight shape mismatch");
    for (const auto* values : {&w.conv,&w.dt,&w.a,&w.gamma})
        for (float v : *values) require(std::isfinite(v),"nonfinite GDN weight");
    for (float a : w.a) require(a<=0,"GDN requires nonpositive transformed decay coefficients");
    auto make=[&](size_t count) { return gpu_.make_buffer(count*sizeof(float)); };
    history_=make(size_t(channels_)*3); state_=make(size_t(128)*hv*128);
    conv_weights_=make(w.conv.size()); copy(conv_weights_,w.conv.data(),w.conv.size());
    decay_params_=make(size_t(hv)*2); copy(decay_params_,w.dt.data(),hv);
    std::memcpy(static_cast<float*>(decay_params_.data())+hv,w.a.data(),size_t(hv)*4);
    gamma_=make(128); copy(gamma_,w.gamma.data(),128);
    input_=make(size_t(channels_)*nt); conv_=make(size_t(channels_)*nt);
    gates_=make(size_t(2)*hv*nt); prepared_=make(size_t(channels_+2*hv)*nt);
    raw_=make(size_t(128)*hv*nt); z_=make(size_t(128)*hv*nt); output_=make(size_t(128)*hv*nt);
    reserved_=make(1);
}
void GdnCompute::reset(const float* h,const float* s) {
    if (h) copy(history_,h,size_t(channels_)*3); else std::memset(history_.data(),0,history_.bytes());
    if (s) copy(state_,s,size_t(128)*hv_*128); else std::memset(state_.data(),0,state_.bytes());
}
const float* GdnCompute::state() const { return static_cast<const float*>(state_.data()); }
uint64_t GdnCompute::checkpoint_bytes() const {
    // Version + geometry words are 6 u32, then the convolution history and the
    // recurrent matrix, which are the two blobs snapshot() writes.
    return 6 * 4 + uint64_t(history_.bytes()) + uint64_t(state_.bytes());
}
const float* GdnCompute::history() const { return static_cast<const float*>(history_.data()); }
std::vector<uint8_t> GdnCompute::snapshot() const {
    SnapshotWriter w;
    w.u32(0x47444e31); w.u32(1); w.u32(hk_); w.u32(hv_); w.u32(channels_); w.u32(max_tokens_);
    w.raw(history_.data(), history_.bytes());
    w.raw(state_.data(), state_.bytes());
    return w.finish();
}
void GdnCompute::restore(const std::vector<uint8_t>& data) {    SnapshotReader r(data);
    if (r.u32() != 0x47444e31 || r.u32() != 1) throw std::runtime_error("unknown GDN snapshot");
    if (r.u32() != hk_ || r.u32() != hv_ || r.u32() != channels_ || r.u32() != max_tokens_)
        throw std::runtime_error("GDN snapshot geometry differs");
    r.raw(history_.data(), history_.bytes());
    r.raw(state_.data(), state_.bytes());
    r.end();
}
const float* GdnCompute::evaluate(const float* qkv,const float* z,const float* a,const float* b,uint32_t nt) {
    require(qkv && z && a && b && nt && nt<=max_tokens_,"invalid GDN projection input");
    copy(input_,qkv,size_t(channels_)*nt); copy(z_,z,size_t(128)*hv_*nt);
    auto* gates=static_cast<float*>(gates_.data());
    for (uint32_t t=0;t<nt;++t) {
        std::memcpy(gates+size_t(t)*2*hv_,a+size_t(t)*hv_,size_t(hv_)*4);
        std::memcpy(gates+size_t(t)*2*hv_+hv_,b+size_t(t)*hv_,size_t(hv_)*4);
    }
    return run(input_,z_,nt);
}
const float* GdnCompute::evaluate_buffers(const ComputeBuffer& qkv,const ComputeBuffer& z,
                                          const float* a,const float* b,uint32_t nt) {
    require(a && b && nt && nt<=max_tokens_,"invalid GDN projection input");
    require(qkv.bytes()>=size_t(channels_)*nt*4 && z.bytes()>=size_t(128)*hv_*nt*4,
            "GDN device projection buffers too small");
    auto* gates=static_cast<float*>(gates_.data());
    for (uint32_t t=0;t<nt;++t) {
        std::memcpy(gates+size_t(t)*2*hv_,a+size_t(t)*hv_,size_t(hv_)*4);
        std::memcpy(gates+size_t(t)*2*hv_+hv_,b+size_t(t)*hv_,size_t(hv_)*4);
    }
    return run(const_cast<ComputeBuffer&>(qkv),const_cast<ComputeBuffer&>(z),nt);
}
const float* GdnCompute::run(ComputeBuffer& qkv,ComputeBuffer& z,uint32_t nt) {
    OperatorParams conv_params;conv_params.width=channels_;conv_params.tokens=nt;
    OperatorParams p;p.width=128;p.tokens=nt;p.rows=hk_;p.experts=hv_;p.epsilon=epsilon_;
    // The four GDN stages are a dependent chain over distinct buffers. Record
    // them into one command buffer with barriers, then submit/wait once. The
    // synchronous dispatch path remains available as the reference.
    std::vector<VulkanCompute::OperatorCall> calls;
    calls.reserve(4);
    calls.push_back({Operator::gdn_conv,{&history_,&qkv,&conv_,&conv_weights_},conv_params});
    calls.push_back({Operator::gdn_prepare,{&conv_,&gates_,&prepared_,&decay_params_},p});
    calls.push_back({Operator::gdn_step,{&state_,&prepared_,&raw_,&reserved_},p});
    calls.push_back({Operator::gdn_norm,{&raw_,&z,&output_,&gamma_},p});
    gpu_.dispatch_batch(calls);
    return static_cast<const float*>(output_.data());
}
} // namespace ps5_native
