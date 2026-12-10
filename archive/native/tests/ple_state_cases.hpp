// SPDX-License-Identifier: MIT
#pragma once
#include "ps5_native/ple_state.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <set>

namespace ple_test {
using namespace ps5_native;
inline void require(bool ok,const char* s) { if (!ok) throw std::runtime_error(s); }
inline void refused(const std::function<void()>& f) { try { f(); } catch (const std::runtime_error&) { return; }throw std::runtime_error("invalid PLE operation accepted"); }
struct Scores {
    size_t cases=0,comparisons=0;double worst=0;
    void check(double a,double b) {
        ++comparisons;double e=std::abs(a-b)/std::max(1.,std::abs(b));worst=std::max(worst,e);
        require(std::isfinite(a) && std::isfinite(b) && e<2e-5,"PLE reference mismatch");
    }
};
inline PleConfig config(bool real=false) {
    PleConfig c;c.hidden=real ? 2560 : 32;c.streams=real ? 4 : 3;c.head_dimension=real ? 160 : 8;
    c.ngram=3;c.heads_per_ngram=real ? 8 : 2;c.kernel=4;c.eos=7;c.vocabulary=200000;
    c.multipliers={UINT64_MAX-18,0xfedcba9876543211ULL,8052911324071ULL};
    for (uint32_t i=0;i<c.heads();++i) { c.offsets.push_back(1000*i);c.vocab_sizes.push_back(997-2*i); }
    return c;
}
inline PleConstants constants(const PleConfig& c) {
    PleConstants w;const size_t channels=size_t(c.hidden)*c.streams;
    for (size_t i=0;i<channels;++i) {
        w.key_norm.push_back(.9f+float(i%17)/32);w.query_norm.push_back(1.1f-float(i%13)/32);
        w.conv_norm.push_back(.75f+float(i%11)/16);
        for (uint32_t k=0;k<c.kernel;++k) w.conv.push_back(float(int((i*3+k*7)%23)-11)/32);
    }
    return w;
}
// Independently indexed full-history reference, with no circular buffer.
struct Reference {
    PleConfig c;PleConstants w;std::vector<std::vector<double>> history;
    std::vector<double> step(const std::vector<float>& hidden,const std::vector<float>& key,const std::vector<float>& value) {
        const size_t channels=size_t(c.hidden)*c.streams;std::vector<double> gated(channels),norm(channels),out(channels);
        for (uint32_t s=0;s<c.streams;++s) {
            const size_t base=size_t(s)*c.hidden;double a=0,b=0;
            for (uint32_t d=0;d<c.hidden;++d) { a+=double(key[base+d])*key[base+d];b+=double(hidden[base+d])*hidden[base+d]; }
            double dot=0;
            for (uint32_t d=0;d<c.hidden;++d) dot+=(key[base+d]/std::sqrt(a/c.hidden+c.epsilon)*w.key_norm[base+d])*
                (hidden[base+d]/std::sqrt(b/c.hidden+c.epsilon)*w.query_norm[base+d]);
            double score=dot/std::sqrt(double(c.hidden));double z=score==0 ? 0 : std::copysign(std::sqrt(std::max(std::abs(score),1e-6)),score);
            double gate=1/(1+std::exp(-z)),square=0;
            for (uint32_t d=0;d<c.hidden;++d) { gated[base+d]=value[d]*gate;square+=gated[base+d]*gated[base+d]; }
            for (uint32_t d=0;d<c.hidden;++d) norm[base+d]=gated[base+d]/std::sqrt(square/c.hidden+c.epsilon)*w.conv_norm[base+d];
        }
        history.push_back(norm);const size_t t=history.size()-1;
        for (size_t d=0;d<channels;++d) {
            double sum=0;
            for (uint32_t k=0;k<c.kernel;++k) { size_t lag=(c.kernel-1-k)*c.ngram;if (lag<=t) sum+=history[t-lag][d]*w.conv[d*c.kernel+k]; }
            out[d]=hidden[d]+gated[d]+sum/(1+std::exp(-sum));
        }
        return out;
    }
};
inline void sequence(PleConfig c,Scores& scores) {
    auto w=constants(c);PleState state(c,w);Reference ref{c,w,{}};
    std::vector<float> x(size_t(c.hidden)*c.streams),k(x.size()),v(c.hidden);
    for (uint32_t t=0;t<29;++t) {
        for (size_t d=0;d<x.size();++d) { x[d]=float(int((d*11+t*13)%127)-63)/32;k[d]=float(int((d*7+t*5)%113)-56)/32; }
        for (uint32_t d=0;d<c.hidden;++d) v[d]=float(int((d*3+t*19)%79)-39)/32;
        if (t==4) { std::fill(x.begin(),x.end(),0);std::fill(k.begin(),k.end(),0); }
        if (t==10) std::fill(v.begin(),v.end(),0);
        const auto want=ref.step(x,k,v);const auto* got=state.step(x.data(),k.data(),v.data());
        for (size_t d=0;d<x.size();++d) scores.check(got[d],want[d]);
    }
    require(state.size()==29,"PLE sequence count differs");state.reset();require(state.size()==0 && state.valid(),"PLE reset failed");
    Reference reset_ref{c,w,{}};const auto want=reset_ref.step(x,k,v);const auto* got=state.step(x.data(),k.data(),v.data());
    for (size_t d=0;d<x.size();++d) scores.check(got[d],want[d]);
    state.invalidate();refused([&] { state.step(x.data(),k.data(),v.data()); });state.reset();
    x[0]=NAN;refused([&] { state.step(x.data(),k.data(),v.data()); });require(state.valid() && !state.size(),"invalid input advanced PLE");
    ++scores.cases;
}
class TableSource final : public ReadSource {
public:
    static constexpr uint64_t base=(1ULL<<33)+37;
    SourceInfo info_{"synthetic-large-table",base+uint64_t(320001536)*90};
    size_t calls=0;bool fail=false,nonfinite=false;
    const SourceInfo& info() const override { return info_; }
    void read_exact(uint64_t offset,size_t bytes,void* output) override {
        require(!fail && offset>=base && (offset-base)%90==0 && bytes==90,"injected/table read error");++calls;
        auto* p=static_cast<uint8_t*>(output);const uint64_t row=(offset-base)/90;
        for (unsigned b=0;b<5;++b) {
            uint16_t scale=nonfinite ? 0x7c00 : uint16_t((b==0 ? 0x8000 : b==1 ? 1 : 0x2400)+(b>1 ? row%31 : 0));
            std::memcpy(p+b*18,&scale,2);
            for (unsigned j=0;j<16;++j) p[b*18+2+j]=uint8_t(row+13*j+17*b);
        }
    }
};
class SmallSource final : public ReadSource {
public:
    std::vector<uint8_t> bytes;SourceInfo metadata;
    const SourceInfo& info() const override { return metadata; }
    void read_exact(uint64_t offset,size_t n,void* dst) override {
        require(offset<=bytes.size() && n<=bytes.size()-offset,"small table bounds");std::memcpy(dst,bytes.data()+offset,n);
    }
};
inline Scores run() {
    Scores s;sequence(config(),s);sequence(config(true),s);
    auto c=config();c.kernel=1;sequence(c,s);
    c=config();c.ngram=4;c.heads_per_ngram=1;c.hidden=24;c.multipliers.push_back(1234567890123456789ULL);
    c.offsets.resize(3);c.vocab_sizes.resize(3);sequence(c,s);
    c=config();auto w=constants(c);refused([&] { PleState invalid(c,w,1); });w.conv[0]=INFINITY;
    refused([&] { PleState invalid(c,w); });c.vocab_sizes[0]=0;refused([&] { PleHash invalid(c); });++s.cases;
    auto source=std::make_shared<TableSource>();ExpertSpan span{0,TableSource::base,size_t(320001536ULL*90),20,160,320001536,90};
    PleTable table(span,source,8);uint32_t rows[]={0,1,320001535,1,20000000,0};const float* out=table.gather(rows,6);
    require(source->calls==4,"PLE gather did not deduplicate");
    PleTable cached(span,source,8,16U<<20,true);
    uint32_t hit_rows[]={0,0,1,0,1};cached.gather(hit_rows,5);
    const size_t cached_reads=source->calls;cached.gather(hit_rows,5);
    require(source->calls==cached_reads,"PLE row cache did not avoid a repeated read");
    static const int codes[16]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    for (unsigned i=0;i<6;++i) for (unsigned d=0;d<160;++d) {
        unsigned b=d/32,j=d%32;uint16_t bits=uint16_t((b==0 ? 0x8000 : b==1 ? 1 : 0x2400)+(b>1 ? rows[i]%31 : 0));
        double value=(bits&0x7c00) ? std::ldexp(1.+(bits&1023)/1024.,int((bits>>10)&31)-15) : std::ldexp(double(bits&1023),-24);
        if (bits&0x8000) value=-value;
        uint8_t q=uint8_t(rows[i]+13*(j%16)+17*b);s.check(out[i*160+d],value*codes[(q>>(4*(j/16)))&15]);
    }
    ++s.cases;rows[0]=span.rows;size_t reads=source->calls;refused([&] { table.gather(rows,6); });
    require(reads==source->calls,"invalid gather started reads");rows[0]=0;source->fail=true;refused([&] { table.gather(rows,6); });
    source->fail=false;source->nonfinite=true;refused([&] { table.gather(rows,6); });source->nonfinite=false;table.gather(rows,6);
    refused([&] { PleTable invalid(span,source,32,1); });span.row_bytes--;refused([&] { PleTable invalid(span,source); });++s.cases;
    for (uint32_t type : {0u,1u,30u}) {
        auto small=std::make_shared<SmallSource>();const uint32_t row=4*(type==0 ? 4 : 2);
        small->bytes.resize(2*row);small->metadata.size=small->bytes.size();
        const float values[]={-.5f,0.f,1.25f,3.f};const uint16_t f16[]={0xb800,0,0x3d00,0x4200};
        for (unsigned r=0;r<2;++r) for (unsigned d=0;d<4;++d) {
            uint8_t* p=small->bytes.data()+r*row+(type==0 ? 4*d : 2*d);
            if (type==0) std::memcpy(p,values+d,4);
            else if (type==1) std::memcpy(p,f16+d,2);
            else { uint32_t b;std::memcpy(&b,values+d,4);uint16_t v=uint16_t(b>>16);std::memcpy(p,&v,2); }
        }
        ExpertSpan plan{0,0,small->bytes.size(),type,4,2,row};PleTable decode(plan,small,3);
        uint32_t ids[]={1,0,1};const float* got=decode.gather(ids,3);
        for (unsigned i=0;i<12;++i) s.check(got[i],values[i%4]);
        if (type==0) { float nan=NAN;std::memcpy(small->bytes.data()+row,&nan,4); }
        else { const uint16_t nan=type==1 ? 0x7e00 : 0x7fc0;std::memcpy(small->bytes.data()+row,&nan,2); }
        refused([&] { decode.gather(ids,3); });++s.cases;
    }
    c=config();w=constants(c);w.key_norm.assign(w.key_norm.size(),3e38f);w.query_norm=w.key_norm;
    // Finite inputs can overflow FP32 normalized intermediates. Such internal
    // failures must invalidate the recurrence until an explicit reset.
    w.conv_norm.assign(w.conv_norm.size(),3e38f);PleState overflow(c,w);
    std::vector<float> huge(size_t(c.hidden)*c.streams,3e38f),one(c.hidden,3e38f);
    refused([&] { overflow.step(huge.data(),huge.data(),one.data()); });
    require(!overflow.valid(),"internal overflow retained valid PLE state");overflow.reset();require(overflow.valid(),"overflow reset failed");++s.cases;
    return s;
}
} // namespace ple_test
