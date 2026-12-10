// SPDX-License-Identifier: MIT
#pragma once
#include "ps5_native/qsa_layer_compute.hpp"
namespace {
struct CoherenceGuard {
    VulkanCompute& gpu;
    bool active;
    ~CoherenceGuard() { if (active) gpu.set_prefer_noncoherent(false); }
};
void qsa_layer_cases(VulkanCompute& gpu,Scores& scores) {
    for (int mode=0;mode<64;++mode) {
        if (std::getenv("QSA_CASE_TRACE")) std::fprintf(stderr, "qsa mode %d\n", mode);
        const bool tiled = (mode & 1) != 0;
        const bool gpu_attention = (mode & 2) != 0;
        const bool gpu_scores = (mode & 4) != 0;
        const bool gpu_norm = (mode & 8) != 0;
        const bool gpu_pool = (mode & 16) != 0;
        const bool gpu_select = (mode & 32) != 0;
        // Exercise the explicit flush/invalidate path for GPU selection.
        const bool force_noncoherent = mode == 36;
        if (force_noncoherent) gpu.set_prefer_noncoherent(true);
        CoherenceGuard coherence{gpu, force_noncoherent};
        auto source=std::make_shared<GraphSource>();QsaLayerWeights w;w.hidden=33;
        auto& c=w.config;c.heads=6;c.kv_heads=2;c.dimension=8;c.index_heads=3;c.index_dimension=6;
        c.rotated=4;c.block=4;c.top_k=4;c.context=32;c.rope_base=10000;
        for (auto* norm : {&w.norms.query,&w.norms.key}) { norm->resize(c.dimension);for (auto& v : *norm) v=1+random_float()/4; }
        for (auto* norm : {&w.norms.index_query,&w.norms.index_key}) { norm->resize(c.index_dimension);for (auto& v : *norm) v=1+random_float()/4; }
        w.query_gate=source->add(30,w.hidden,2*c.heads*c.dimension);
        w.key=source->add(30,w.hidden,c.kv_heads*c.dimension);w.value=source->add(30,w.hidden,c.kv_heads*c.dimension);
        w.index_query=source->add(30,w.hidden,c.index_heads*c.index_dimension);
        w.index_key=source->add(30,w.hidden,c.index_dimension);w.output=source->add(30,c.heads*c.dimension,w.hidden);
        QsaLayerCompute layer(gpu,w,{source},tiled ? 128 : 1U<<20,1U<<20,4,gpu_attention,gpu_scores,gpu_norm,gpu_pool,gpu_select);layer.reset(113);
        QsaState reference(c,w.norms,1U<<20);reference.reset(113);
        std::vector<float> input(size_t(12)*w.hidden),batch;
        for (auto& v : input) v=random_float();
        for (uint32_t start=0;start<12;start+=4) {
            const std::vector<double> x(input.begin()+size_t(start)*w.hidden,input.begin()+size_t(start+4)*w.hidden);
            auto project=[&](const ExpertSpan& span) {
                const auto y=graph_projection(*source,span,x,4);return std::vector<float>(y.begin(),y.end());
            };
            const auto q=project(w.query_gate),k=project(w.key),v=project(w.value),iq=project(w.index_query),ik=project(w.index_key);
            std::vector<double> gated;
            for (uint32_t t=0;t<4;++t) {
                const float* y=reference.step(q.data()+size_t(t)*2*c.heads*c.dimension,k.data()+size_t(t)*c.kv_heads*c.dimension,
                    v.data()+size_t(t)*c.kv_heads*c.dimension,iq.data()+size_t(t)*c.index_heads*c.index_dimension,
                    ik.data()+size_t(t)*c.index_dimension);
                gated.insert(gated.end(),y,y+size_t(c.heads)*c.dimension);
            }
            const auto expected=graph_projection(*source,w.output,gated,4);
            const float* got=layer.evaluate(input.data()+size_t(start)*w.hidden,4);
            if (std::getenv("QSA_CASE_TRACE")) {
                for (size_t i=0;i<expected.size();++i) if (std::fabs(got[i]-expected[i])>1e-4) { std::fprintf(stderr,"output mismatch start %u i %zu\n",start,i); break; }
                const size_t cache=size_t(start+4)*c.kv_heads*c.dimension;
                for (size_t i=0;i<cache;++i) if (std::fabs(layer.state().keys()[i]-reference.keys()[i])>1e-4) { std::fprintf(stderr,"key mismatch start %u i %zu got %f want %f\n",start,i,layer.state().keys()[i],reference.keys()[i]); break; }
                for (size_t i=0;i<cache;++i) if (std::fabs(layer.state().values()[i]-reference.values()[i])>1e-4) { std::fprintf(stderr,"value mismatch start %u i %zu\n",start,i); break; }
                for (uint32_t i=0;i<start+4;++i) if (std::fabs(layer.state().cell_scores()[i]-reference.cell_scores()[i])>1e-4) { std::fprintf(stderr,"score mismatch start %u i %u got %f want %f\n",start,i,layer.state().cell_scores()[i],reference.cell_scores()[i]); break; }
            }
            for (size_t i=0;i<expected.size();++i) scores.check(got[i],expected[i]);
            if (layer.state().selected()!=reference.selected()) throw std::runtime_error("projected QSA selection differs");
            for (uint32_t i=0;i<start+4;++i) scores.check(layer.state().cell_scores()[i],reference.cell_scores()[i]);
            const size_t cache=size_t(start+4)*c.kv_heads*c.dimension;
            for (size_t i=0;i<cache;++i) { scores.check(layer.state().keys()[i],reference.keys()[i]);scores.check(layer.state().values()[i],reference.values()[i]); }
            batch.insert(batch.end(),got,got+size_t(4)*w.hidden);++scores.cases;
        }
        layer.reset(113);
        for (uint32_t t=0;t<12;++t) {
            const float* got=layer.evaluate(input.data()+size_t(t)*w.hidden,1);
            for (uint32_t d=0;d<w.hidden;++d) scores.check(got[d],batch[size_t(t)*w.hidden+d]);
        }
        ++scores.cases;
        if (tiled) {
            source->fail_offset=w.output.offset;expect_failure([&] { layer.evaluate(input.data(),1); });
            source->fail_offset=UINT64_MAX;
            if (layer.state().valid()) throw std::runtime_error("QSA retained validity after output failure");
            expect_failure([&] { layer.evaluate(input.data(),1); });
            layer.reset();layer.evaluate(input.data(),1);++scores.cases;
        }
        expect_failure([&] { layer.evaluate(nullptr,1); });expect_failure([&] { layer.evaluate(input.data(),5); });
        auto bad=w;bad.query_gate.rows++;
        expect_failure([&] { QsaLayerCompute invalid(gpu,bad,{source}); });
        expect_failure([&] { QsaLayerCompute invalid(gpu,w,{source},1U<<20,1); });
    }
}
// Direct parity for the GPU block ranker: many tied scores, the
// incomplete-block 1e9 offset, padding, and a multi-batch bitonic run.
void qsa_rank_case(VulkanCompute& gpu,Scores& scores) {
    // Force the non-coherent path. The invalidation counter proves bindings 0
    // and 1 were invalidated on both batches even if the driver behaves
    // coherently despite the memory-type flags.
    gpu.set_prefer_noncoherent(true);
    CoherenceGuard coherence{gpu,true};
    const uint64_t invalidations_before=gpu.stats().invalidations;
    QsaConfig c;c.block=4;c.context=4096;
    QsaRankGpu rank(gpu,c);
    const uint32_t total=1025,width=1024;
    std::vector<float> values(total);
    for (uint32_t i=0;i<total;++i) values[i]=float((i*37u)%17u)*0.5f;
    values[total-1]+=1e9f;
    if (!rank.supports(total) || QsaRankGpu::padded(total)!=2048 || QsaRankGpu::stages(total)!=66)
        throw std::runtime_error("GPU QSA rank geometry differs");
    uint32_t count=0;
    const uint32_t* order=rank.rank(values.data(),total,width,count);
    const uint32_t need=std::min(total,width/c.block+2);
    if (count!=need) throw std::runtime_error("GPU QSA rank count differs");
    std::vector<uint32_t> expected(total);
    for (uint32_t i=0;i<total;++i) expected[i]=i;
    std::partial_sort(expected.begin(),expected.begin()+need,expected.end(),[&](uint32_t a,uint32_t b) {
        return values[a]>values[b] || (values[a]==values[b] && a<b);
    });
    for (uint32_t i=0;i<count;++i) {
        if (order[i]!=expected[i]) throw std::runtime_error("GPU QSA block order differs");
        ++scores.comparisons;
    }
    // Tied scores must order by block index (padding is behind both).
    const float tied[3]={3.f,3.f,1.f};
    uint32_t small=0;
    const uint32_t* tiny=rank.rank(tied,3,4,small);
    if (small!=3 || tiny[0]!=0 || tiny[1]!=1 || tiny[2]!=2)
        throw std::runtime_error("GPU QSA tie order differs");
    // Every qsa_select stage must invalidate bindings 0, 1 and 2. The old code
    // invalidated only binding 2, so this catches the regression whenever the
    // device exposes a non-coherent host-visible type.
    if (gpu.supports_noncoherent_host_memory()) {
        const uint64_t calls=QsaRankGpu::stages(total)+QsaRankGpu::stages(3);
        if (gpu.stats().invalidations-invalidations_before < 3*calls)
            throw std::runtime_error("GPU QSA non-coherent buffers were not invalidated");
    }
    scores.comparisons+=4;
    ++scores.cases;
}
// Full-checkpoint coherence for a QSA layer with GPU stages enabled. The audit
// probe evaluated prefix A, saved a snapshot, reset, evaluated a different
// prefix B, restored A and found the next GPU attention used B's keys and
// values (0.128 absolute error on a 12-token synthetic case). The CPU state is
// authoritative and QsaLayerCompute::restore now repopulates the device KV and
// pooled caches from it.
void qsa_restore_cases(VulkanCompute& gpu,Scores& scores) {
    for (int mode=0;mode<4;++mode) {
        // 0: attention only, 1: attention + scores, 2: every stage, 3: tiled
        // projections with every stage.
        const bool tiled = mode==3;
        const bool gpu_attention = true;      // attention in every mode
        const bool gpu_scores = mode>=1;
        const bool gpu_norm = mode>=2;
        const bool gpu_pool = mode>=2;
        const bool gpu_select = mode>=2;
        auto source=std::make_shared<GraphSource>();QsaLayerWeights w;w.hidden=8;
        auto& c=w.config;c.heads=2;c.kv_heads=1;c.dimension=8;c.index_heads=2;c.index_dimension=8;
        c.rotated=4;c.block=2;c.context=32;c.top_k=4;
        w.norms.query.assign(8,1);w.norms.key.assign(8,1);
        w.norms.index_query.assign(8,1);w.norms.index_key.assign(8,1);
        w.query_gate=source->add(0,w.hidden,2*c.heads*c.dimension);
        w.key=source->add(0,w.hidden,c.kv_heads*c.dimension);w.value=source->add(0,w.hidden,c.kv_heads*c.dimension);
        w.index_query=source->add(0,w.hidden,c.index_heads*c.index_dimension);
        w.index_key=source->add(0,w.hidden,c.index_dimension);w.output=source->add(0,c.heads*c.dimension,w.hidden);
        QsaLayerCompute cpu(gpu,w,{source},1U<<20,1U<<20,4);
        QsaLayerCompute device(gpu,w,{source},tiled ? 128 : (1U<<20),1U<<20,4,gpu_attention,gpu_scores,
                               gpu_norm,gpu_pool,gpu_select);
        std::vector<float> a(12*w.hidden),b(a.size()),next(w.hidden);
        for (size_t i=0;i<a.size();++i) {
            a[i]=float(std::sin(i*0.15)+0.1*std::cos(i*0.43));
            b[i]=float(2*std::cos(i*0.37)-0.4*std::sin(i*0.19));
        }
        for (size_t i=0;i<next.size();++i) next[i]=float(std::cos(i*0.67));
        for (unsigned t=0;t<12;t+=4) {
            cpu.evaluate(a.data()+t*w.hidden,4);
            device.evaluate(a.data()+t*w.hidden,4);
        }
        const auto saved=device.snapshot();
        const float* ref=cpu.evaluate(next.data(),1);
        const std::vector<float> expected(ref,ref+w.hidden);
        const float* direct=device.evaluate(next.data(),1);
        for (unsigned i=0;i<w.hidden;++i) scores.check(direct[i],expected[i]);
        // Wipe both paths with a different prefix, then restore A. The GPU
        // history from B must not leak into the next attention.
        cpu.reset(0);device.reset(0);
        for (unsigned t=0;t<12;t+=4) {
            cpu.evaluate(b.data()+t*w.hidden,4);
            device.evaluate(b.data()+t*w.hidden,4);
        }
        cpu.restore(saved);device.restore(saved);
        const float* restored=device.evaluate(next.data(),1);
        for (unsigned i=0;i<w.hidden;++i) scores.check(restored[i],expected[i]);
        // A restore onto a shorter prefix must forget the longer device history.
        {
            auto shorter=saved;
            QsaLayerCompute shorter_layer(gpu,w,{source},1U<<20,1U<<20,4,gpu_attention,gpu_scores,
                                          gpu_norm,gpu_pool,gpu_select);
            for (unsigned t=0;t<4;t+=4) shorter_layer.evaluate(a.data()+t*w.hidden,4);
            const auto short_snapshot=shorter_layer.snapshot();
            device.restore(short_snapshot);
            const float* got=device.evaluate(next.data(),1);
            QsaLayerCompute cpu_short(gpu,w,{source},1U<<20,1U<<20,4);
            cpu_short.evaluate(a.data(),4);
            const float* want=cpu_short.evaluate(next.data(),1);
            for (unsigned i=0;i<w.hidden;++i) scores.check(got[i],want[i]);
        }
        ++scores.cases;
    }
}
} // namespace
