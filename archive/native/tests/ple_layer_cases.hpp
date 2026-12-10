// SPDX-License-Identifier: MIT
#pragma once
#include "ps5_native/ple_layer_compute.hpp"
#include "ple_state_cases.hpp"
namespace {
void ple_layer_cases(VulkanCompute& gpu,Scores& scores) {
    // The CPU PleState recurrence is the reference. The optional GPU recurrence
    // must produce the same output, history metadata and failure semantics.
    for (bool gpu_state : {false,true}) {
    for (bool tiled : {false,true}) {
        auto source=std::make_shared<GraphSource>();PleWeights w;auto& c=w.config;
        c=ple_test::config();c.hidden=128;c.head_dimension=32;c.kernel=4;c.offsets={0,11,22,33};c.vocab_sizes={11,11,11,11};
        w.constants=ple_test::constants(c);
        w.table=source->add(20,c.head_dimension,44);w.key=source->add(30,c.hidden,c.hidden*c.streams);
        w.value=source->add(30,c.hidden,c.hidden);
        PleLayerCompute layer(gpu,w,{source},tiled ? 256 : 1U<<20,1U<<20,4,false,gpu_state);
        const size_t channels=size_t(c.hidden)*c.streams;
        std::vector<int32_t> tokens{5,6,7,8,9,10,7,7,13,14,15,16,17,18,19,20};
        std::vector<float> input(tokens.size()*channels),batch;for (auto& v : input) v=random_float();
        PleHash hash(c);ple_test::Reference reference{c,w.constants,{}};
        for (uint32_t start=0;start<tokens.size();start+=4) {
            std::vector<double> embedding;
            for (uint32_t t=0;t<4;++t) {
                const auto& rows=hash.step(tokens[start+t]);
                for (uint32_t h=0;h<c.heads();++h) for (uint32_t d=0;d<c.head_dimension;++d) {
                    const auto* row=source->bytes.data()+w.table.offset+size_t(rows[h])*w.table.row_bytes;
                    embedding.push_back(scalar_weight(row,w.table.type,d));
                }
            }
            const auto projected_key=graph_projection(*source,w.key,embedding,4);
            const auto projected_value=graph_projection(*source,w.value,embedding,4);
            std::vector<double> expected;
            for (uint32_t t=0;t<4;++t) {
                std::vector<float> x(input.begin()+(start+t)*channels,input.begin()+(start+t+1)*channels);
                std::vector<float> key(projected_key.begin()+t*channels,projected_key.begin()+(t+1)*channels);
                std::vector<float> value(projected_value.begin()+t*c.hidden,projected_value.begin()+(t+1)*c.hidden);
                const auto y=reference.step(x,key,value);expected.insert(expected.end(),y.begin(),y.end());
            }
            const float* out=layer.evaluate(tokens.data()+start,input.data()+start*channels,4);
            for (size_t i=0;i<expected.size();++i) scores.check(out[i],expected[i]);
            batch.insert(batch.end(),out,out+4*channels);++scores.cases;
        }
        layer.reset();
        for (uint32_t t=0;t<tokens.size();++t) {
            const float* out=layer.evaluate(tokens.data()+t,input.data()+t*channels,1);
            for (size_t i=0;i<channels;++i) scores.check(out[i],batch[t*channels+i]);
        }
        ++scores.cases;
        if (gpu_state) {
            // The GPU history ring must round-trip through its snapshot: restore
            // rewinds the cursor/size and the normalized ring contents.
            layer.reset();
            (void)layer.evaluate(tokens.data(),input.data(),4);
            const auto checkpoint=layer.snapshot();
            const float* next=layer.evaluate(tokens.data()+4,input.data()+4*channels,4);
            const std::vector<float> expected(next,next+4*channels);
            layer.restore(checkpoint);
            if (layer.state_size()!=4 || !layer.valid())
                throw std::runtime_error("GPU PLE snapshot did not restore metadata");
            const float* again=layer.evaluate(tokens.data()+4,input.data()+4*channels,4);
            for (size_t i=0;i<expected.size();++i) scores.check(again[i],expected[i]);
            ++scores.cases;
        }
        if (tiled) {
            source->fail_offset=w.value.offset;expect_failure([&] { layer.evaluate(tokens.data(),input.data(),4); });
            source->fail_offset=UINT64_MAX;
            if (layer.valid()) throw std::runtime_error("PLE remained valid after projection failure");
            expect_failure([&] { layer.evaluate(tokens.data(),input.data(),1); });
            layer.reset();const float* out=layer.evaluate(tokens.data(),input.data(),4);
            for (size_t i=0;i<4*channels;++i) scores.check(out[i],batch[i]);++scores.cases;
        }
        // Failed sparse read after the hash advances must invalidate both parts.
        layer.reset();PleHash first(c);const auto row=first.step(tokens[0])[0];
        source->fail_offset=w.table.offset+uint64_t(row)*w.table.row_bytes;
        expect_failure([&] { layer.evaluate(tokens.data(),input.data(),1); });source->fail_offset=UINT64_MAX;
        if (layer.valid()) throw std::runtime_error("PLE remained valid after table failure");
        layer.reset();const float* out=layer.evaluate(tokens.data(),input.data(),1);
        for (size_t i=0;i<channels;++i) scores.check(out[i],batch[i]);++scores.cases;
        auto bad=w;bad.config.vocab_sizes[0]=UINT32_MAX;
        expect_failure([&] { PleLayerCompute invalid(gpu,bad,{source}); });
        bad=w;bad.key.rows++;expect_failure([&] { PleLayerCompute invalid(gpu,bad,{source}); });
        expect_failure([&] { layer.evaluate(nullptr,input.data(),1); });
        int32_t bad_token=-1;const auto size=layer.state().size();
        expect_failure([&] { layer.evaluate(&bad_token,input.data(),1); });
        if (!layer.valid() || layer.state().size()!=size ||
            layer.state_size()!=size) throw std::runtime_error("invalid token changed PLE state");
    }
    }
}
} // namespace
