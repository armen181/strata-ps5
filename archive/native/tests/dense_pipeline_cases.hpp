// SPDX-License-Identifier: MIT
#pragma once
#include "ps5_native/dense_compute.hpp"
namespace {
class DenseMemorySource final : public ReadSource {
public:
    SourceInfo metadata;
    std::vector<uint8_t> bytes;
    size_t reads=0,max_read=0;
    bool fail=false;
    const SourceInfo& info() const override { return metadata; }
    void read_exact(uint64_t offset,size_t n,void* output) override {
        if (fail) throw std::runtime_error("injected dense read failure");
        if (offset>bytes.size() || n>bytes.size()-offset) throw std::runtime_error("dense source bounds");
        std::memcpy(output,bytes.data()+offset,n);++reads;max_read=std::max(max_read,n);
    }
};
void dense_cases(VulkanCompute& gpu,Scores& scores) {
    for (unsigned type : {0u,30u,21u,14u}) for (bool tiled : {false,true}) {
        const unsigned width=type==0 || type==30 ? 257 : 2560,rows=13;
        const unsigned row=uint32_t(quant_row_bytes(type,width));
        auto source=std::make_shared<DenseMemorySource>();
        source->bytes.resize(19+size_t(rows)*row);source->metadata.size=source->bytes.size();
        for (auto& v : source->bytes) v=uint8_t(random_bits()>>10);
        for (unsigned r=0;r<rows;++r) {
            auto* w=source->bytes.data()+19+size_t(r)*row;
            if (type==21 || type==14) {
                const unsigned block=type==21 ? 110 : 210;
                for (unsigned at=0;at<row;at+=block) put16(w+at+(type==14 ? 208 : 0),type==14 ? 0x1000 : 0x2400);
            } else for (unsigned col=0;col<width;++col) {
                float value=random_float();uint32_t bits;std::memcpy(&bits,&value,4);
                if (type==0) std::memcpy(w+4*col,&bits,4);else put16(w+2*col,uint16_t(bits>>16));
            }
        }
        ExpertSpan span{0,19,size_t(rows)*row,type,width,rows,row};
        const size_t budget=((tiled ? size_t(row)*3 : size_t(rows)*row)+3)&~size_t(3);
        DenseCompute matrix(gpu,span,source,budget,4);
        if (matrix.resident()==tiled || matrix.weight_buffer_bytes()>budget)
            throw std::runtime_error("dense residency/budget mismatch");
        for (unsigned nt : {1u,4u}) {
            std::vector<float> input(size_t(width)*nt);
            for (auto& v : input) v=random_float();
            const float* got=matrix.evaluate(input.data(),nt);
            for (unsigned t=0;t<nt;++t) for (unsigned r=0;r<rows;++r) {
                double expected=0;
                for (unsigned col=0;col<width;++col)
                    expected+=scalar_weight(source->bytes.data()+19+size_t(r)*row,type,col)*input[t*width+col];
                scores.check(got[t*rows+r],expected);
            }
            ++scores.cases;
        }
        if (source->reads!=(tiled ? 10u : 1u) || source->max_read>budget)
            throw std::runtime_error("dense read scheduling/budget mismatch");
        float input=0;
        expect_failure([&] { matrix.evaluate(nullptr,1); });
        expect_failure([&] { matrix.evaluate(&input,5); });
        expect_failure([&] { DenseCompute invalid(gpu,span,source,row-1,1); });
        auto bad=span;bad.offset=source->bytes.size();
        expect_failure([&] { DenseCompute invalid(gpu,bad,source,budget,1); });
        if (tiled) {
            source->fail=true;
            std::vector<float> x(width,0.f);
            expect_failure([&] { matrix.evaluate(x.data(),1); });
        }
    }
}
} // namespace
