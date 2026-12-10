// SPDX-License-Identifier: MIT
#pragma once
#include "ps5_native/hc_compute.hpp"
#include "ps5_native/moe_compute.hpp"
#include "ps5_native/gdn_layer_compute.hpp"
#include <atomic>
#include <mutex>
#include <numeric>

namespace {
class GraphSource final : public ReadSource {
public:
    SourceInfo metadata;
    std::vector<uint8_t> bytes;
    std::mutex mutex;
    std::vector<std::pair<uint64_t,size_t>> reads;
    std::atomic<uint64_t> fail_offset{UINT64_MAX};
    const SourceInfo& info() const override { return metadata; }
    void read_exact(uint64_t offset,size_t count,void* out) override {
        if (offset==fail_offset.load()) throw std::runtime_error("injected graph read failure");
        if (offset>bytes.size() || count>bytes.size()-offset) throw std::runtime_error("graph read bounds");
        std::memcpy(out,bytes.data()+offset,count);
        std::lock_guard<std::mutex> lock(mutex);reads.emplace_back(offset,count);
    }
    ExpertSpan add(uint32_t type,uint32_t cols,uint32_t rows,uint32_t copies=1,bool zero=false) {
        const auto row=uint32_t(quant_row_bytes(type,cols));
        const size_t offset=bytes.size();bytes.resize(offset+size_t(row)*rows*copies);
        for (uint32_t r=0;r<rows*copies;++r) {
            auto* p=bytes.data()+offset+size_t(r)*row;
            if (type==0 || type==30) for (uint32_t c=0;c<cols;++c) {
                const float value=zero ? 0.f : random_float()*float(.4/std::sqrt(double(cols)));
                uint32_t bits;std::memcpy(&bits,&value,4);
                if (type==0) std::memcpy(p+4*c,&bits,4);else put16(p+2*c,uint16_t(bits>>16));
            } else {
                for (uint32_t i=0;i<row;++i) p[i]=uint8_t(random_bits()>>10);
                const uint32_t block=type==22 ? 82 : 18;
                for (uint32_t i=0;i<row;i+=block) put16(p+i,zero ? 0 : 0x1400);
            }
        }
        metadata.size=bytes.size();return {0,offset,size_t(row)*rows,type,cols,rows,row};
    }
};
std::vector<double> graph_projection(const GraphSource& source,const ExpertSpan& s,const std::vector<double>& x,
                                      uint32_t nt,uint32_t expert=0) {
    std::vector<double> y(size_t(nt)*s.rows);
    for (uint32_t t=0;t<nt;++t) for (uint32_t r=0;r<s.rows;++r) {
        double sum=0;
        const auto* row=source.bytes.data()+s.offset+size_t(expert)*s.bytes+size_t(r)*s.row_bytes;
        for (uint32_t c=0;c<s.columns;++c) sum+=scalar_weight(row,s.type,c)*x[size_t(t)*s.columns+c];
        y[size_t(t)*s.rows+r]=sum;
    }
    return y;
}
void hc_pipeline_cases(VulkanCompute& gpu,Scores& scores) {
    for (bool full : {false,true}) for (bool final : {false,true}) {
        auto source=std::make_shared<GraphSource>();
        HcWeights w;w.hidden=full ? 2560 : 7;w.streams=full ? 4 : 3;w.rank=full ? 320 : 5;w.final=final;
        const uint32_t dim=w.hidden*w.streams;
        w.gamma.resize(dim);for (auto& g : w.gamma) g=1.f+random_float()/4;
        w.down=source->add(30,dim,w.rank);w.up=source->add(30,w.rank,dim);
        if (!final) w.inject=source->add(30,dim,w.streams);
        const size_t budget=full && final ? 256U<<10 : 8U<<20;
        // The same double-precision reference checks the CPU boundaries and the
        // opt-in GPU boundaries, so the two paths must agree with it and with
        // each other.
        auto verify=[&](HcCompute& hc) {
            expect_failure([&] { hc.injection(); });
            for (uint32_t nt : {1u,4u}) {
                std::vector<float> residual(size_t(nt)*dim),block(size_t(nt)*w.hidden),out(residual.size());
                for (auto& v : residual) v=random_float();for (auto& v : block) v=random_float();
                auto normalized=std::vector<double>(residual.begin(),residual.end());
                for (uint32_t t=0;t<nt;++t) for (uint32_t c=0;c<w.streams;++c) {
                    const size_t base=(size_t(t)*w.streams+c)*w.hidden;double sum=0;
                    for (uint32_t d=0;d<w.hidden;++d) sum+=normalized[base+d]*normalized[base+d];
                    const double scale=1/std::sqrt(sum/w.hidden+1e-6f);
                    for (uint32_t d=0;d<w.hidden;++d) normalized[base+d]*=scale*w.gamma[size_t(c)*w.hidden+d];
                }
                auto low=graph_projection(*source,w.down,normalized,nt);
                for (auto& v : low) { v/=w.streams;v/=1+std::exp(-v); }
                const auto gate=graph_projection(*source,w.up,low,nt);
                const float* got=hc.read(residual.data(),nt);
                for (uint32_t t=0;t<nt;++t) for (uint32_t d=0;d<w.hidden;++d) {
                    double sum=0;
                    for (uint32_t c=0;c<w.streams;++c) {
                        const auto i=(size_t(t)*w.streams+c)*w.hidden+d;
                        sum+=normalized[i]/(1+std::exp(-gate[i]));
                    }
                    scores.check(got[size_t(t)*w.hidden+d],sum/w.streams);
                }
                if (!final) {
                    const auto injection=graph_projection(*source,w.inject,normalized,nt);
                    for (size_t i=0;i<injection.size();++i) scores.check(hc.injection()[i],injection[i]);
                    hc.write(residual.data(),block.data(),out.data(),nt);
                    for (uint32_t t=0;t<nt;++t) for (uint32_t c=0;c<w.streams;++c) for (uint32_t d=0;d<w.hidden;++d) {
                        const auto i=(size_t(t)*w.streams+c)*w.hidden+d;
                        scores.check(out[i],residual[i]+2*block[size_t(t)*w.hidden+d]/(1+std::exp(-injection[size_t(t)*w.streams+c]/w.streams)));
                    }
                    auto inplace=residual;hc.write(inplace.data(),block.data(),inplace.data(),nt);
                    for (size_t i=0;i<out.size();++i) scores.check(inplace[i],out[i]);
                } else {
                    expect_failure([&] { hc.injection(); });
                    expect_failure([&] { hc.write(residual.data(),block.data(),out.data(),nt); });
                }
                expect_failure([&] { hc.read(nullptr,nt); });
                expect_failure([&] { hc.write(residual.data(),block.data(),out.data(),nt); });
                residual[0]=NAN;expect_failure([&] { hc.read(residual.data(),nt); });
                ++scores.cases;
            }
        };
        HcCompute cpu(gpu,w,{source},budget,4);
        verify(cpu);
        HcCompute device(gpu,w,{source},budget,4,1e-6f,true);
        verify(device);
    }
    // Zero injection gives exactly a plain residual add for every stream, on
    // both boundary paths.
    auto source=std::make_shared<GraphSource>();HcWeights w;
    w.hidden=7;w.streams=3;w.rank=5;w.gamma.assign(21,1.f);
    w.down=source->add(0,21,5,1,true);w.up=source->add(0,5,21,1,true);w.inject=source->add(0,21,3,1,true);
    for (bool gpu_boundaries : {false,true}) {
        HcCompute hc(gpu,w,{source},8U<<20,4,1e-6f,gpu_boundaries);
        std::vector<float> r(21,.25f),b(7,.5f),out(21);
        hc.read(r.data(),1);hc.write(r.data(),b.data(),out.data(),1);
        for (float v : out) scores.check(v,.75);++scores.cases;
    }
}
void routing_cases(Scores& scores) {
    auto verify=[&](std::vector<float> logits,uint32_t k,const std::vector<uint32_t>& ids) {
        const auto got=route_experts(logits.data(),uint32_t(logits.size()),k);
        if (got.size()!=ids.size()) throw std::runtime_error("routing selection count differs");
        double sum=0;
        for (size_t i=0;i<got.size();++i) {
            if (got[i].expert!=ids[i]) throw std::runtime_error("routing stable ids differ");sum+=got[i].weight;
        }
        scores.check(sum,1);++scores.cases;return got;
    };
    auto tied=verify({0,0,0,0,0},3,{0,1,2});for (const auto& r : tied) scores.check(r.weight,1.0/3);
    verify({-10000,10000,0,10000},2,{1,3});
    verify({10000,-10000,-9999,-9998},4,{0,1,2,3}); // probability underflow ties by index
    const auto known=verify({0,float(std::log(2.0)),float(std::log(4.0))},2,{2,1});
    scores.check(known[0].weight,2.0/3);scores.check(known[1].weight,1.0/3);
    std::vector<float> flat(4096,0);const auto limit=route_experts(flat.data(),4096,64);
    for (uint32_t i=0;i<64;++i) { if (limit[i].expert!=i) throw std::runtime_error("large tie ordering");scores.check(limit[i].weight,1.0/64); }
    expect_failure([&] { route_experts(nullptr,5,2); });
    for (float invalid : {NAN,INFINITY,-INFINITY}) {
        float logits[]={0,invalid};expect_failure([&] { route_experts(logits,2,1); });
    }
    float zero=0;
    expect_failure([&] { route_experts(&zero,1,2); });expect_failure([&] { route_experts(&zero,1,0); });
    ++scores.cases;
}
void moe_pipeline_cases(VulkanCompute& gpu,Scores& scores) {
    routing_cases(scores);
    for (size_t slots : {1u,3u}) {
        auto source=std::make_shared<GraphSource>();MoeWeights w;
        w.hidden=256;w.intermediate=64;w.experts=5;w.top_k=3;
        w.router=source->add(30,w.hidden,w.experts);w.gate=source->add(30,w.hidden,w.intermediate);
        w.up=source->add(30,w.hidden,w.intermediate);w.down=source->add(30,w.intermediate,w.hidden);
        w.shared_gate.resize(w.hidden);for (auto& v : w.shared_gate) v=random_float()/8;
        ExpertLayer plan;plan.experts=w.experts;
        plan.roles[0]=source->add(22,w.hidden,w.intermediate,w.experts);
        plan.roles[1]=source->add(22,w.hidden,w.intermediate,w.experts);
        plan.roles[2]=source->add(42,w.intermediate,w.hidden,w.experts);
        ExpertStreamConfig c;c.slots=slots;c.workers=unsigned(std::min(slots,size_t(2)));
        ExpertCompute expert(gpu,{plan},{source},4,c);
        MoeCompute moe(gpu,expert,0,w,{source},slots==1 ? 4096 : 1U<<20,4);
        std::vector<float> x(size_t(4)*w.hidden);
        for (size_t i=0;i<w.hidden;++i) { x[i]=random_float();x[w.hidden+i]=-x[i];x[2*w.hidden+i]=x[i];x[3*w.hidden+i]=random_float(); }
        for (uint32_t nt : {1u,4u}) {
            const auto input=std::vector<double>(x.begin(),x.begin()+size_t(nt)*w.hidden);
            const auto logits=graph_projection(*source,w.router,input,nt);
            auto sg=graph_projection(*source,w.gate,input,nt),su=graph_projection(*source,w.up,input,nt);
            for (size_t i=0;i<sg.size();++i) sg[i]=sg[i]/(1+std::exp(-sg[i]))*su[i];
            const auto shared=graph_projection(*source,w.down,sg,nt);
            std::vector<double> expected(size_t(nt)*w.hidden);
            std::vector<uint32_t> unique,expected_ids;
            for (uint32_t t=0;t<nt;++t) {
                std::vector<uint32_t> ids(w.experts);std::iota(ids.begin(),ids.end(),0u);
                std::stable_sort(ids.begin(),ids.end(),[&](uint32_t a,uint32_t b) { return logits[size_t(t)*w.experts+a]>logits[size_t(t)*w.experts+b]; });
                double dot=0;for (uint32_t d=0;d<w.hidden;++d) dot+=input[size_t(t)*w.hidden+d]*w.shared_gate[d];
                for (uint32_t d=0;d<w.hidden;++d) expected[size_t(t)*w.hidden+d]=shared[size_t(t)*w.hidden+d]/(1+std::exp(-dot));
                double selected=0;for (uint32_t i=0;i<w.top_k;++i) selected+=std::exp(logits[size_t(t)*w.experts+ids[i]]-logits[size_t(t)*w.experts+ids[0]]);
                std::vector<double> one(input.begin()+size_t(t)*w.hidden,input.begin()+size_t(t+1)*w.hidden);
                for (uint32_t i=0;i<w.top_k;++i) {
                    const auto id=ids[i];unique.push_back(id);expected_ids.push_back(id);
                    auto gate=graph_projection(*source,plan.roles[0],one,1,id),up=graph_projection(*source,plan.roles[1],one,1,id);
                    for (size_t d=0;d<gate.size();++d) gate[d]=gate[d]/(1+std::exp(-gate[d]))*up[d];
                    const auto y=graph_projection(*source,plan.roles[2],gate,1,id);
                    const double weight=std::exp(logits[size_t(t)*w.experts+id]-logits[size_t(t)*w.experts+ids[0]])/selected;
                    for (uint32_t d=0;d<w.hidden;++d) expected[size_t(t)*w.hidden+d]+=weight*y[d];
                }
            }
            const size_t read_start=source->reads.size();const float* got=moe.evaluate(x.data(),nt);
            for (size_t i=0;i<expected.size();++i) scores.check(got[i],expected[i]);
            for (size_t i=0;i<expected_ids.size();++i) if (moe.routes()[i].expert!=expected_ids[i]) throw std::runtime_error("MoE selected different experts");
            std::sort(unique.begin(),unique.end());unique.erase(std::unique(unique.begin(),unique.end()),unique.end());
            for (uint32_t id : unique) for (const auto& role : plan.roles) {
                size_t reads=0;for (size_t i=read_start;i<source->reads.size();++i)
                    if (source->reads[i]==std::make_pair(role.offset+size_t(id)*role.bytes,role.bytes)) ++reads;
                if (reads!=1) throw std::runtime_error("MoE did not read each selected expert exactly once");
            }
            if (nt==4) {
                std::vector<float> batch(got,got+expected.size());
                for (uint32_t t=0;t<nt;++t) {
                    const float* single=moe.evaluate(x.data()+size_t(t)*w.hidden,1);
                    for (uint32_t d=0;d<w.hidden;++d) scores.check(single[d],batch[size_t(t)*w.hidden+d]);
                }
            }
            ++scores.cases;
        }
        const auto selected=moe.routes().front().expert;
        source->fail_offset=plan.roles[0].offset+size_t(selected)*plan.roles[0].bytes;
        // Repeat the same input as the most recent single-token call.
        expect_failure([&] { moe.evaluate(x.data()+3*w.hidden,1); });
        source->fail_offset=UINT64_MAX;moe.evaluate(x.data(),4); // retry must have no stale slot holders
        expect_failure([&] { moe.evaluate(nullptr,1); });
        expect_failure([&] { MoeCompute bad(gpu,expert,1,w,{source}); });
        ++scores.cases;
    }
}
void gdn_layer_cases(VulkanCompute& gpu,Scores& scores) {
    for (bool tiled : {false,true}) {
        auto source=std::make_shared<GraphSource>();GdnLayerWeights w;
        w.hidden=33;w.key_heads=2;w.value_heads=6;
        const uint32_t channels=(2*w.key_heads+w.value_heads)*128,values=w.value_heads*128;
        w.qkv=source->add(30,w.hidden,channels);w.z=source->add(30,w.hidden,values);
        w.alpha=source->add(30,w.hidden,w.value_heads);w.beta=source->add(30,w.hidden,w.value_heads);
        w.output=source->add(30,values,w.hidden);
        w.recurrent.conv.resize(size_t(channels)*4);w.recurrent.a.assign(w.value_heads,-.5f);
        w.recurrent.dt.resize(w.value_heads);w.recurrent.gamma.assign(128,1.25f);
        for (auto& v : w.recurrent.conv) v=random_float()/4;
        for (auto& v : w.recurrent.dt) v=random_float();
        GdnLayerCompute layer(gpu,w,{source},tiled ? 2048 : 1U<<20,4);
        // Independent CPU projections feed the recurrence already covered by
        // the FP64 sequence oracle in gdn_pipeline_cases.hpp.
        GdnCompute expected_core(gpu,w.key_heads,w.value_heads,w.recurrent,4);
        std::vector<float> input(size_t(4)*w.hidden),initial_h(size_t(channels)*3),initial_s(size_t(128)*values);
        for (auto* vector : {&input,&initial_h,&initial_s}) for (auto& v : *vector) v=random_float()/8;
        for (uint32_t nt : {1u,4u}) {
            layer.reset(initial_h.data(),initial_s.data());expected_core.reset(initial_h.data(),initial_s.data());
            const std::vector<double> x(input.begin(),input.begin()+size_t(nt)*w.hidden);
            auto project=[&](const ExpertSpan& s) {
                const auto p=graph_projection(*source,s,x,nt);return std::vector<float>(p.begin(),p.end());
            };
            const auto qkv=project(w.qkv),z=project(w.z),alpha=project(w.alpha),beta=project(w.beta);
            const float* core=expected_core.evaluate(qkv.data(),z.data(),alpha.data(),beta.data(),nt);
            const auto expected=graph_projection(*source,w.output,std::vector<double>(core,core+size_t(nt)*values),nt);
            const float* got=layer.evaluate(input.data(),nt);
            for (size_t i=0;i<expected.size();++i) scores.check(got[i],expected[i]);
            for (size_t i=0;i<initial_s.size();++i) scores.check(layer.state()[i],expected_core.state()[i]);
            for (size_t i=0;i<initial_h.size();++i) scores.check(layer.history()[i],expected_core.history()[i]);
            layer.reset(initial_h.data(),initial_s.data());
            for (uint32_t t=0;t<nt;++t) {
                got=layer.evaluate(input.data()+size_t(t)*w.hidden,1);
                for (uint32_t d=0;d<w.hidden;++d) scores.check(got[d],expected[size_t(t)*w.hidden+d]);
            }
            for (size_t i=0;i<initial_s.size();++i) scores.check(layer.state()[i],expected_core.state()[i]);
            ++scores.cases;
        }
        if (tiled) {
            source->fail_offset=w.output.offset;expect_failure([&] { layer.evaluate(input.data(),1); });
            source->fail_offset=UINT64_MAX;
            expect_failure([&] { layer.evaluate(input.data(),1); }); // state already advanced before output failed
            expect_failure([&] { layer.state(); });expect_failure([&] { layer.history(); });
            layer.reset();layer.evaluate(input.data(),1);++scores.cases;
        }
        layer.reset();
        for (size_t i=0;i<initial_s.size();++i) scores.check(layer.state()[i],0);
        for (size_t i=0;i<initial_h.size();++i) scores.check(layer.history()[i],0);
        expect_failure([&] { layer.evaluate(nullptr,1); });expect_failure([&] { layer.evaluate(input.data(),5); });
        auto invalid=w;invalid.output.rows++;
        expect_failure([&] { GdnLayerCompute bad(gpu,invalid,{source}); });
    }
}
} // namespace
