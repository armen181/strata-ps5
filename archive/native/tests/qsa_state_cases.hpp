// SPDX-License-Identifier: MIT
#pragma once
#include "ps5_native/qsa_state.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>

namespace qsa_test {
struct Scores {
    size_t cases=0,comparisons=0;double worst=0;
    void check(double got,double expected) {
        const double error=std::fabs(got-expected)/std::max(1.0,std::fabs(expected));
        worst=std::max(worst,error);++comparisons;
        if (!std::isfinite(got) || error>2e-5) throw std::runtime_error("QSA analytic reference mismatch");
    }
};
inline void require(bool ok,const char* message) { if (!ok) throw std::runtime_error(message); }
inline void refuses(const std::function<void()>& f) {
    try { f(); } catch (const std::runtime_error&) { return; }
    throw std::runtime_error("invalid QSA input was accepted");
}
inline ps5_native::QsaNorms norms(const ps5_native::QsaConfig& c) {
    return {std::vector<float>(c.dimension,1),std::vector<float>(c.dimension,1),
            std::vector<float>(c.index_dimension,1),std::vector<float>(c.index_dimension,1)};
}
inline Scores run() {
    using namespace ps5_native;Scores scores;
    for (bool full : {false,true}) {
        QsaConfig c;
        if (!full) { c.heads=4;c.kv_heads=2;c.dimension=4;c.index_heads=2;c.index_dimension=4;c.rotated=2;c.top_k=4; }
        c.context=full ? 32768 : 32;const auto w=norms(c);
        QsaState state(c,w,full ? 256U<<20 : 1U<<20);state.reset(100);
        require(state.buffer_bytes()<=(full ? 256U<<20 : 1U<<20),"QSA ignored explicit buffer budget");
        refuses([&] { state.selected(); });
        const uint32_t q=c.heads*c.dimension,kv=c.kv_heads*c.dimension,steps=full ? 12 : 20;
        std::vector<float> query(2*q,0),key(kv,0),value(kv),iq(c.index_heads*c.index_dimension,0),raw(c.index_dimension);
        for (uint32_t h=0;h<c.heads;++h) for (uint32_t d=0;d<c.dimension;++d)
            query[size_t(h)*2*c.dimension+c.dimension+d]=float(int(h%5)-2)/2;
        for (uint32_t t=0;t<steps;++t) {
            for (uint32_t h=0;h<c.kv_heads;++h) for (uint32_t d=0;d<c.dimension;++d) value[h*c.dimension+d]=float(100*h+10*t+d)/32;
            for (uint32_t d=0;d<c.index_dimension;++d) raw[d]=float((t+1)*(d+1))/64;
            const float* got=state.step(query.data(),key.data(),value.data(),iq.data(),raw.data());
            const uint32_t n=t+1,width=std::min(n,c.top_k+c.block-1),tail=n%c.block;
            std::vector<uint32_t> selected;
            for (uint32_t j=n-tail;j<n;++j) selected.push_back(j);
            for (uint32_t j=0;selected.size()<width && j<n-tail;++j) selected.push_back(j);
            std::sort(selected.begin(),selected.end());require(selected==state.selected(),"QSA causal tail/tie selection differs");
            for (uint32_t h=0;h<c.heads;++h) for (uint32_t d=0;d<c.dimension;++d) {
                double sum=0;for (auto j : selected) sum+=double(100*(h/(c.heads/c.kv_heads))+10*j+d)/32;
                const double gate=query[size_t(h)*2*c.dimension+c.dimension+d];
                scores.check(got[size_t(h)*c.dimension+d],sum/width/(1+std::exp(-gate)));
            }
            for (uint32_t j=0;j<n;++j) scores.check(state.cell_scores()[j],j>=n-tail && tail ? 1e9 : 0);
            for (uint32_t i=0;i<kv;++i) { scores.check(state.keys()[size_t(t)*kv+i],0);scores.check(state.values()[size_t(t)*kv+i],value[i]); }
        }
        const auto prior=state.size();query[0]=NAN;
        refuses([&] { state.step(query.data(),key.data(),value.data(),iq.data(),raw.data()); });
        require(state.size()==prior,"invalid projection advanced QSA cache");query[0]=0;
        state.invalidate();refuses([&] { state.selected(); });
        refuses([&] { state.step(query.data(),key.data(),value.data(),iq.data(),raw.data()); });
        state.reset();state.step(query.data(),key.data(),value.data(),iq.data(),raw.data());
        require(state.size()==1 && state.selected()==std::vector<uint32_t>{0},"QSA reset retained old sequence");
        refuses([&] { state.reset(UINT32_MAX); });++scores.cases;
    }
    // Pool THEN norm, rotate at the block's first absolute position. Two
    // different key magnitudes make norm-then-pool observably wrong.
    QsaConfig c;c.heads=2;c.kv_heads=1;c.dimension=4;c.index_heads=2;c.index_dimension=4;
    c.rotated=2;c.block=2;c.top_k=1;c.context=8;c.rope_base=10000;
    auto w=norms(c);QsaState state(c,w,1U<<20);state.reset(100);
    std::vector<float> q(16,0),k(4,0),v(4,0),iq(8,0),raw{1,0,0,0};
    state.step(q.data(),k.data(),v.data(),iq.data(),raw.data());raw={0,100,0,0};
    state.step(q.data(),k.data(),v.data(),iq.data(),raw.data());
    const double mean[]={.5,50,0,0},inv=1/std::sqrt((.25+2500)/4+c.epsilon);
    const auto* pool=state.pooled_keys();
    scores.check(pool[0],mean[0]*inv*std::cos(100)-mean[1]*inv*std::sin(100));
    scores.check(pool[1],mean[0]*inv*std::sin(100)+mean[1]*inv*std::cos(100));
    scores.check(pool[2],0);scores.check(pool[3],0);++scores.cases;
    // Opposite indexer query heads cancel before ReLU, but have a positive
    // score when each dot product is rectified first.
    state.reset();raw={1,0,0,0};iq={1,0,0,0,-1,0,0,0};
    state.step(q.data(),k.data(),v.data(),iq.data(),raw.data());
    state.step(q.data(),k.data(),v.data(),iq.data(),raw.data());
    require(state.cell_scores()[0]>1,"QSA applied ReLU after head summation");
    const double norm=1/std::sqrt(.25+c.epsilon);
    scores.check(state.cell_scores()[0],norm*norm*std::cos(1));++scores.cases;
    // Completed old block has zero score, tail must use the original cell's
    // placeholder (not the most recent key) and receive the finite tail bias.
    state.reset();raw={1,0,0,0};state.step(q.data(),k.data(),v.data(),iq.data(),raw.data());
    raw={-1,0,0,0};state.step(q.data(),k.data(),v.data(),iq.data(),raw.data());
    raw={0,0,1,0};state.step(q.data(),k.data(),v.data(),iq.data(),raw.data());
    require(state.selected()==std::vector<uint32_t>({0,2}),"QSA tail did not displace lower-ranked past cell");
    scores.check(state.cell_scores()[2],1e9);++scores.cases;
    auto invalid=c;invalid.heads=3;invalid.kv_heads=2;refuses([&] { QsaState bad(invalid,w); });
    invalid=c;invalid.context=0;refuses([&] { QsaState bad(invalid,w); });
    invalid=c;invalid.rotated=6;refuses([&] { QsaState bad(invalid,w); });
    refuses([&] { QsaState bad(c,w,1); });auto nan=w;nan.key[0]=NAN;refuses([&] { QsaState bad(c,nan); });
    c.context=1;QsaState single(c,w);single.step(q.data(),k.data(),v.data(),iq.data(),raw.data());
    refuses([&] { single.step(q.data(),k.data(),v.data(),iq.data(),raw.data()); });
    require(single.size()==1,"capacity error advanced cache");++scores.cases;
    auto huge=w;huge.query[0]=std::numeric_limits<float>::max();QsaState overflow(c,huge);
    q[0]=1;refuses([&] { overflow.step(q.data(),k.data(),v.data(),iq.data(),raw.data()); });
    require(!overflow.valid(),"nonfinite internal QSA norm retained valid sequence");
    return scores;
}
} // namespace qsa_test
