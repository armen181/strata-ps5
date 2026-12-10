// SPDX-License-Identifier: MIT
#include "ps5_native/vulkan_compute.hpp"
#include "ps5_native/replay.hpp"
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "mixed_expert_reference.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <vector>

#ifdef STRATA_NATIVE_OPERATOR_LIBRARY
extern "C" VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vk_icdGetInstanceProcAddr(VkInstance, const char*);
#else
extern "C" VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance, const char*);
#endif
namespace {
using namespace ps5_native;
uint32_t seed = 0x381701;
uint32_t random_bits() { seed = seed * 1664525 + 1013904223; return seed; }
float random_float() { return ((int)((random_bits() >> 8) % 2001) - 1000) / 1024.f; }
double half_value(uint16_t h) {
    double magnitude = (h & 0x7c00) ? std::ldexp(1.0 + (h & 1023) / 1024.0, ((h >> 10) & 31) - 15) :
                                   std::ldexp((double)(h & 1023), -24);
    return h & 0x8000 ? -magnitude : magnitude;
}
void put16(uint8_t* p, uint16_t v) { std::memcpy(p, &v, 2); }
uint16_t get16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
double scalar_weight(const uint8_t* p, uint32_t type, unsigned col) {
    double mixed=0;
    if (mixed_reference::weight(p,type,col,mixed)) return mixed;
    if (type == 17) {
        const auto* b = p + (col / 256) * 74;
        const unsigned j = col % 256, q = get16(b + 2 + (j / 8) * 2);
        const uint64_t grid = iq2xs_grid[q & 511];
        const unsigned signs = ksigns_iq2xs[q >> 9], scale = (b[66 + j / 32] >> (4 * ((j / 16) % 2))) & 15;
        const int magnitude = (int)((grid >> (8 * (j % 8))) & 255);
        return half_value(get16(b)) * (2 * scale + 1) / 8.0 * magnitude * ((signs & (1 << (j % 8))) ? -1 : 1);
    }
    if (type == 20) {
        const auto* b = p + (col / 32) * 18;
        unsigned j = col % 32, q = (b[2 + j % 16] >> (4 * (j / 16))) & 15;
        return half_value(get16(b)) * kvalues_iq4nl[q];
    }
    if (type == 1) return half_value(get16(p + 2 * col));
    uint32_t bits = type == 30 ? (uint32_t)get16(p + 2 * col) << 16 : 0;
    if (type == 0) std::memcpy(&bits, p + 4 * col, 4);
    float f; std::memcpy(&f, &bits, 4); return f;
}
struct Scores {
    size_t cases = 0, comparisons = 0;
    double worst = 0;
    void check(double got, double expected) {
        ++comparisons;
        double error = std::fabs(got - expected) / std::max(1.0, std::fabs(expected));
        worst = std::max(worst, error);
        if (!std::isfinite(got) || error > 2e-5)
            throw std::runtime_error("Vulkan scalar mismatch: got=" + std::to_string(got) + " expected=" + std::to_string(expected));
    }
};
void expect_failure(const std::function<void()>& f) {
    try { f(); } catch (const std::runtime_error&) { return; }
    throw std::runtime_error("invalid dispatch was not refused");
}
void matrix_cases(VulkanCompute& gpu, Scores& scores) {
    for (unsigned type : {16u,17u,22u,29u,42u,20u,21u,18u,12u,13u,23u,14u,8u,1u,30u,0u}) for (unsigned nt : {1u,4u,5u,8u}) {
        unsigned width = type == 1 ? 257 : type == 0 ? 33 : type == 20 || type == 42 || type == 8 ? 640 : 2560;
        const unsigned rows = 13, raw_row = unsigned(quant_row_bytes(type,width));
        OperatorParams p; p.width = width; p.rows = rows; p.tokens = nt; p.type = type;
        p.row_bytes = raw_row + 3; p.byte_offset = 7;
        auto weight = gpu.make_buffer(p.byte_offset + (size_t)rows * p.row_bytes);
        auto input = gpu.make_buffer((size_t)width * nt * 4);
        auto output = gpu.make_buffer(((size_t)rows * nt + 7) * 4);
        auto grid = gpu.make_quant_grid();
        auto* w = (uint8_t*)weight.data(); auto* x = (float*)input.data(); auto* y = (float*)output.data();
        for (unsigned i = 0; i < width * nt; ++i) x[i] = random_float();
        std::fill(y, y + rows * nt + 7, NAN);
        for (unsigned r = 0; r < rows; ++r) {
            auto* row = w + p.byte_offset + r * p.row_bytes;
            for (unsigned i = 0; i < raw_row; ++i) row[i] = (uint8_t)(random_bits() >> 10);
            if (type != 0 && type != 1 && type != 30) {
                unsigned block_bytes = type == 16 ? 66 : type == 17 ? 74 : type == 22 ? 82 : type == 29 ? 56 :
                    type == 21 ? 110 : type == 18 ? 98 : type == 12 ? 144 : type == 13 ? 176 :
                    type == 23 ? 136 : type == 14 ? 210 : type == 8 ? 34 : 18;
                for (unsigned at = 0; at < raw_row; at += block_bytes)
                    if (type != 29) {
                        put16(row + at + (type == 14 ? 208 : 0), r % 5 == 0 ? 0 : (uint16_t)((type == 14 ? 0x1000 : 0x2400) | (r % 2 ? 0x8000 : 0)));
                        // Q4_K/Q5_K also carry dmin at byte 2: keep it a finite, small FP16.
                        if (type == 12 || type == 13) put16(row + at + 2, (uint16_t)(0x2000 | (r % 3 ? 0x8000 : 0)));
                    }
                    else for (unsigned s=0; s<4; ++s) {
                        const unsigned d = r%5 == 0 ? 0 : (0x2400 | (r%2 ? 0x8000 : 0));
                        auto* sc=row+at+48+2*s;
                        put16(sc,uint16_t((get16(sc)&0xfff)|(((d>>(4*s))&15)<<12)));
                    }
            } else for (unsigned col = 0; col < width; ++col) {
                if (type == 1) put16(row + 2 * col, (uint16_t)(0x3000 | (random_bits() & 0x83ff)));
                else {
                    float value = random_float(); uint32_t bits; std::memcpy(&bits, &value, 4);
                    if (type == 30) put16(row + 2 * col, (uint16_t)(bits >> 16));
                    else std::memcpy(row + 4 * col, &bits, 4);
                }
            }
        }
        gpu.dispatch(Operator::quant_rows, {&weight,&input,&output,&grid}, p);
        for (unsigned t = 0; t < nt; ++t) for (unsigned r = 0; r < rows; ++r) {
            double expected = 0;
            for (unsigned c = 0; c < width; ++c) expected += scalar_weight(w + p.byte_offset + r * p.row_bytes, type, c) * x[t * width + c];
            scores.check(y[t * rows + r], expected);
        }
        for (unsigned i = rows * nt; i < rows * nt + 7; ++i)
            if (!std::isnan(y[i])) throw std::runtime_error("matrix wrote past output");
        ++scores.cases;
        // The 8-token tile must reproduce the row kernel, including partial
        // tiles (1, 4 and 5 tokens with an 8-token workgroup).
        gpu.dispatch(Operator::quant_rows_tiled, {&weight,&input,&output,&grid}, p);
        for (unsigned t = 0; t < nt; ++t) for (unsigned r = 0; r < rows; ++r) {
            double expected = 0;
            for (unsigned c = 0; c < width; ++c) expected += scalar_weight(w + p.byte_offset + r * p.row_bytes, type, c) * x[t * width + c];
            scores.check(y[t * rows + r], expected);
        }
        ++scores.cases;
        // Device view: write each dispatch at a stride/offset inside a larger
        // [token][stride] buffer, as tiled dense projections now do.
        {
            const unsigned stride=rows+3, offset=2;
            auto view_buf=gpu.make_buffer(static_cast<size_t>(stride)*nt*4);
            auto* view=static_cast<float*>(view_buf.data());
            std::fill(view, view+static_cast<size_t>(stride)*nt, NAN);
            auto q=p; q.out_rows=stride; q.out_row_offset=offset;
            gpu.dispatch((nt>=4 ? Operator::quant_rows_tiled : Operator::quant_rows),
                         {&weight,&input,&view_buf,&grid}, q);
            for (unsigned t=0;t<nt;++t) {
                for (unsigned col=0;col<offset;++col)
                    if (!std::isnan(view[t*stride+col])) throw std::runtime_error("view wrote before offset");
                for (unsigned r=0;r<rows;++r) {
                    double expected=0;
                    for (unsigned c=0;c<width;++c)
                        expected+=scalar_weight(w+p.byte_offset+r*p.row_bytes,type,c)*x[t*width+c];
                    scores.check(view[t*stride+offset+r],expected);
                }
                for (unsigned r=offset+rows;r<stride;++r)
                    if (!std::isnan(view[t*stride+r])) throw std::runtime_error("view wrote past rows");
            }
            ++scores.cases;
            auto bad_view=p; bad_view.out_rows=rows; bad_view.out_row_offset=1;
            expect_failure([&] { gpu.dispatch(Operator::quant_rows,
                {&weight,&input,&output,&grid}, bad_view); });
        }
        auto bad = p; bad.type = UINT32_MAX;
        expect_failure([&] { gpu.dispatch(Operator::quant_rows, {&weight,&input,&output,&grid}, bad); });
        bad = p; bad.row_bytes = 1;
        expect_failure([&] { gpu.dispatch(Operator::quant_rows, {&weight,&input,&output,&grid}, bad); });
        // dispatch_batch must apply the same validation as the synchronous
        // path. Previously it checked only the input/output sizes, so a
        // truncated packed weight, an unsupported type, a short stride, a
        // missing codebook or a bad output view could reach the shader through
        // a batch while dispatch() refused it.
        const auto batch_rejects = [&](const OperatorParams& params, const char* label) {
            try {
                gpu.dispatch_batch({{Operator::quant_rows, {&weight, &input, &output, &grid}, params}});
            } catch (const std::runtime_error&) { return; }
            throw std::runtime_error(std::string("batch accepted an invalid request: ") + label);
        };
        // Untouched, the same parameters must be accepted, so the rejections
        // below are attributable to the field each case changes.
        gpu.dispatch_batch({{Operator::quant_rows, {&weight, &input, &output, &grid}, p}});
        bad = p; bad.type = UINT32_MAX;
        batch_rejects(bad, "unsupported type");
        bad = p; bad.row_bytes = 1;
        batch_rejects(bad, "stride shorter than the row");
        bad = p; bad.rows = rows + 8;
        batch_rejects(bad, "truncated packed weight");
        bad = p; bad.byte_offset = uint32_t(weight.bytes());
        batch_rejects(bad, "weight offset outside the buffer");
        bad = p; bad.out_rows = rows; bad.out_row_offset = 1;
        batch_rejects(bad, "output view past the buffer");
        bad = p; bad.width = width + 1; // not a whole block for block formats
        if (type != 1 && type != 0 && type != 30) batch_rejects(bad, "partial block width");
        if (type == 17 || type == 16 || type == 22 || type == 29 || type == 21 || type == 18) {
            // A codebook smaller than the format's shared grid must be refused.
            // F32/F16/BF16 rows use no grid and are not part of this case.
            auto tiny_grid = gpu.make_buffer(4);
            try {
                gpu.dispatch_batch({{Operator::quant_rows, {&weight, &input, &output, &tiny_grid}, p}});
                throw std::runtime_error("batch accepted a truncated codebook");
            } catch (const std::runtime_error& error) {
                if (std::string(error.what()) != "quant codebook buffer too small") throw;
            }
        }
        ++scores.cases;
    }
}
// Expert group mode: several experts' matrices at their own offsets in one
// buffer, one dispatch, each expert's rows checked against the FP64 reference.
void group_cases(VulkanCompute& gpu, Scores& scores) {
    gpu.set_fast_gemv(true);
    struct Shape { unsigned type, width, rows; };
    for (const Shape s : {Shape{22, 2560, 48}, Shape{16, 2560, 40}, Shape{21, 2560, 40}, Shape{18, 2560, 40},
                          Shape{23, 2560, 40}, Shape{30, 2560, 24}, Shape{20, 640, 96}, Shape{42, 640, 96}}) {
        const unsigned row_bytes = unsigned(quant_row_bytes(s.type, s.width));
        const unsigned E = 3;
        const unsigned block = s.type == 23 ? 136 : s.type == 22 ? 82 : s.type == 16 ? 66 : s.type == 21 ? 110 :
                               s.type == 18 ? 98 : 18;
        // Distinct, non-zero, 4-byte aligned starts with gaps between experts.
        uint32_t offsets[3];
        uint64_t at = 64;
        for (unsigned e = 0; e < E; ++e) { offsets[e] = uint32_t(at); at += uint64_t(s.rows) * row_bytes + 4 * (e + 3); }
        auto weight = gpu.make_buffer(at + 32);
        auto* w = (uint8_t*)weight.data();
        for (uint64_t i = 0; i < at + 32; ++i) w[i] = (uint8_t)(random_bits() >> 10);
        for (unsigned e = 0; e < E; ++e) for (unsigned r = 0; r < s.rows; ++r) {
            auto* row = w + offsets[e] + uint64_t(r) * row_bytes;
            if (s.type == 30) {
                for (unsigned col = 0; col < s.width; ++col) {
                    float value = random_float(); uint32_t bits; std::memcpy(&bits, &value, 4);
                    put16(row + 2 * col, (uint16_t)(bits >> 16));
                }
            } else {
                for (unsigned b = 0; b < row_bytes; b += block)
                    put16(row + b, (r + e) % 5 == 0 ? 0 : (uint16_t)(0x2400 | ((r + e) % 2 ? 0x8000 : 0)));
            }
        }
        auto grid = gpu.make_quant_grid();
        for (unsigned strided = 0; strided < 2; ++strided) {
            auto input = gpu.make_buffer(uint64_t(s.width) * E * 4);
            auto output = gpu.make_buffer((uint64_t(s.rows) * E + 7) * 4);
            auto* x = (float*)input.data(); auto* y = (float*)output.data();
            for (unsigned i = 0; i < s.width * E; ++i) x[i] = random_float();
            std::fill(y, y + s.rows * E + 7, NAN);
            OperatorParams p; p.width = s.width; p.rows = s.rows; p.tokens = 1; p.type = s.type;
            p.row_bytes = row_bytes; p.group = E; p.x_stride = strided ? s.width : 0;
            for (unsigned e = 0; e < E; ++e) p.offsets[e] = offsets[e];
            if (strided) gpu.dispatch_batch({{Operator::quant_rows, {&weight, &input, &output, &grid}, p}});
            else gpu.dispatch(Operator::quant_rows, {&weight, &input, &output, &grid}, p);
            for (unsigned e = 0; e < E; ++e) for (unsigned r = 0; r < s.rows; ++r) {
                double expected = 0, magnitude = 0;
                for (unsigned c = 0; c < s.width; ++c) {
                    const double term = scalar_weight(w + offsets[e] + uint64_t(r) * row_bytes, s.type, c) *
                                        x[(strided ? e * s.width : 0) + c];
                    expected += term; magnitude += std::fabs(term);
                }
                const double got = y[e * s.rows + r];
                if (!std::isfinite(got) || std::fabs(got - expected) > 1e-6 * magnitude + 2e-5 * std::max(1.0, std::fabs(expected)))
                    throw std::runtime_error("group mismatch type " + std::to_string(s.type) + " expert " +
                                             std::to_string(e) + " row " + std::to_string(r));
                ++scores.comparisons;
            }
            for (unsigned i = s.rows * E; i < s.rows * E + 7; ++i)
                if (!std::isnan(y[i])) throw std::runtime_error("group wrote past its output");
            ++scores.cases;
            // An expert whose matrix would run past the buffer is refused.
            auto bad = p; bad.offsets[E - 1] = uint32_t(weight.bytes() - row_bytes);
            expect_failure([&] { gpu.dispatch(Operator::quant_rows, {&weight, &input, &output, &grid}, bad); });
            bad = p; bad.tokens = 2;
            expect_failure([&] { gpu.dispatch_batch({{Operator::quant_rows, {&weight, &input, &output, &grid}, bad}}); });
        }
    }
}
void vector_cases(VulkanCompute& gpu, Scores& scores) {
    OperatorParams p; p.width = 259; p.tokens = 3; p.experts = 5;
    const size_t count = (size_t)p.width * p.tokens;
    auto a = gpu.make_buffer(count * p.experts * 4);
    auto b = gpu.make_buffer(count * 4);
    auto c = gpu.make_buffer((count + 7) * 4);
    auto reserved = gpu.make_buffer(4);
    auto* ap = (float*)a.data(); auto* bp = (float*)b.data(); auto* cp = (float*)c.data();
    for (size_t i = 0; i < count * p.experts; ++i) ap[i] = random_float();
    for (size_t i = 0; i < count; ++i) bp[i] = random_float();
    for (unsigned mode : {0u,1u,2u}) {
        p.mode = mode; std::fill(cp, cp + count + 7, NAN);
        gpu.dispatch(Operator::elementwise, {&a,&b,&c,&reserved}, p);
        for (size_t i = 0; i < count; ++i) {
            double expected = 0;
            if (mode == 0) expected = (double)ap[i] / (1 + std::exp(-(double)ap[i])) * bp[i];
            else if (mode == 2) expected = (double)ap[i] + bp[i];
            else for (unsigned e = 0; e < p.experts; ++e)
                expected += (double)ap[((i / p.width) * p.experts + e) * p.width + i % p.width] * bp[(i / p.width) * p.experts + e];
            scores.check(cp[i], expected);
        }
        for (size_t i = count; i < count + 7; ++i) if (!std::isnan(cp[i])) throw std::runtime_error("vector wrote past output");
        ++scores.cases;
    }
    std::fill(ap, ap + p.width, 0.f); // zero token exercises epsilon.
    for (size_t i = 0; i < p.width; ++i) bp[i] = 1 + random_float() / 8;
    gpu.dispatch(Operator::rms_norm, {&a,&b,&c,&reserved}, p);
    for (unsigned t = 0; t < p.tokens; ++t) {
        double square = 0; for (unsigned col = 0; col < p.width; ++col) square += (double)ap[t*p.width+col] * ap[t*p.width+col];
        double inv = 1 / std::sqrt(square / p.width + p.epsilon);
        for (unsigned col = 0; col < p.width; ++col) scores.check(cp[t*p.width+col], ap[t*p.width+col] * inv * bp[col]);
    }
    ++scores.cases;
    p.epsilon = 0;
    expect_failure([&] { gpu.dispatch(Operator::rms_norm, {&a,&b,&c,&reserved}, p); });
    expect_failure([&] { gpu.dispatch(Operator::elementwise, {&a,&b,&a,&reserved}, p); });
}
}
#include "gdn_pipeline_cases.hpp"
#include "dense_pipeline_cases.hpp"
#include "model_pipeline_cases.hpp"
#include "qsa_layer_cases.hpp"
#include "ple_layer_cases.hpp"
static void memory_accounting_cases(VulkanCompute& gpu) {
    const auto base = gpu.memory_stats();
    {
        auto buffer = gpu.make_buffer(4096);
        const auto during = gpu.memory_stats();
        if (during.allocations != base.allocations + 1 ||
            during.allocated_bytes < base.allocated_bytes + 4096 ||
            during.peak_allocated_bytes < during.allocated_bytes)
            throw std::runtime_error("Vulkan allocation accounting differs");
        gpu.set_allocation_limit(during.allocated_bytes);
        bool rejected = false;
        try { (void)gpu.make_buffer(1U << 20); }
        catch (const std::runtime_error&) { rejected = true; }
        if (!rejected) throw std::runtime_error("allocation limit was not enforced");
        gpu.set_allocation_limit(0);
    }
    if (gpu.memory_stats().allocated_bytes != base.allocated_bytes)
        throw std::runtime_error("Vulkan allocation accounting did not fall on release");
    gpu.set_dense_resident_limit(4096);
    if (gpu.reserve_dense_resident(3000) != 3000 ||
        gpu.reserve_dense_resident(2000) != 1096 ||
        gpu.reserve_dense_resident(1) != 0)
        throw std::runtime_error("aggregate dense budget grant is wrong");
    gpu.release_dense_resident(4096);
    if (gpu.memory_stats().dense_used_bytes != 0)
        throw std::runtime_error("dense budget release is wrong");
    gpu.set_dense_resident_limit(0);
    // Construction order: three matrices of 4096 bytes each must all be able to
    // reserve one minimum tile from a 10000-byte allowance. Without the floor
    // the first two take 4096 each and the third fails.
    gpu.set_dense_resident_limit(10000);
    gpu.set_dense_pending_allocations(3, 2048);
    const size_t first = gpu.reserve_dense_resident(4096);
    const size_t second = gpu.reserve_dense_resident(4096);
    const size_t third = gpu.reserve_dense_resident(4096);
    if (!first || !second || !third)
        throw std::runtime_error("dense floor did not keep a tile for every matrix");
    if (first + second + third > 10000)
        throw std::runtime_error("dense floor exceeded the allowance");
    if (gpu.dense_pending_allocations() != 0)
        throw std::runtime_error("dense pending count did not fall");
    gpu.release_dense_resident(first + second + third);
    gpu.set_dense_pending_allocations(0, 0);
    gpu.set_dense_resident_limit(0);
    if (gpu.memory_stats().dense_used_bytes != 0)
        throw std::runtime_error("dense floor release did not fall to zero");
}

// quant_gemv: aligned BF16, IQ4_XS, IQ2_S, IQ2_XXS and Q2_0 rows with the fast
// path on, at the widths the model uses (short HC rows, long head rows), with
// partial workgroups, an output view, and 1..8 tokens. The multi-token case is
// what a verify window uses: one weight read must serve every token, so each
// token's row is checked against an independent FP64 reference.
void gemv_cases(VulkanCompute& gpu, Scores& scores) {
    gpu.set_fast_gemv(true);
    struct Shape { unsigned type, width, rows; };
    // The multi-token sweep is expensive because the FP64 reference repeats per
    // token, so the full 1/2/3/5/8 window set runs on one representative shape
    // per width class and the rest check the two ends (1 and 8).
    unsigned shape_index = 0;
    for (const Shape s : {Shape{30, 320, 1000}, Shape{30, 2560, 77}, Shape{30, 10240, 9}, Shape{23, 2560, 131},
                          Shape{23, 12288, 5}, Shape{23, 6144, 64}, Shape{23, 256, 300},
                          Shape{22, 2560, 640}, Shape{22, 512, 9}, Shape{16, 2560, 70}, Shape{42, 640, 2560},
                          Shape{42, 2560, 33}, Shape{21, 2560, 64}, Shape{18, 2560, 64}, Shape{20, 640, 300},
                          Shape{12, 2560, 50}, Shape{13, 2560, 50}, Shape{14, 2560, 40}}) {
        const unsigned raw_row = unsigned(quant_row_bytes(s.type, s.width));
        const bool wide = shape_index == 0 || shape_index == 3 || shape_index == 7 || shape_index == 10;
        ++shape_index;
        const std::vector<unsigned> token_counts = wide ? std::vector<unsigned>{1u, 2u, 3u, 5u, 8u}
                                                        : std::vector<unsigned>{1u, 8u};
        for (unsigned tokens : token_counts) for (unsigned view = 0; view < 2; ++view) {
            OperatorParams p; p.width = s.width; p.rows = s.rows; p.tokens = tokens; p.type = s.type;
            p.row_bytes = raw_row; p.byte_offset = (s.type == 30 || s.type == 23) ? 8 : 6;
            if (view) { p.out_rows = s.rows + 5; p.out_row_offset = 3; }
            const unsigned out_rows = view ? s.rows + 5 : s.rows;
            auto weight = gpu.make_buffer(p.byte_offset + (size_t)s.rows * p.row_bytes);
            auto input = gpu.make_buffer((size_t)s.width * tokens * 4);
            auto output = gpu.make_buffer(((size_t)out_rows * tokens + 7) * 4);
            auto grid = gpu.make_quant_grid();
            auto* w = (uint8_t*)weight.data(); auto* x = (float*)input.data(); auto* y = (float*)output.data();
            for (unsigned i = 0; i < s.width * tokens; ++i) x[i] = random_float();
            std::fill(y, y + out_rows * tokens + 7, NAN);
            for (unsigned r = 0; r < s.rows; ++r) {
                auto* row = w + p.byte_offset + r * p.row_bytes;
                if (s.type == 30) {
                    for (unsigned col = 0; col < s.width; ++col) {
                        float value = random_float(); uint32_t bits; std::memcpy(&bits, &value, 4);
                        put16(row + 2 * col, (uint16_t)(bits >> 16));
                    }
                } else {
                    const unsigned block = s.type == 23 ? 136 : s.type == 22 ? 82 : s.type == 16 ? 66 :
                        s.type == 21 ? 110 : s.type == 18 ? 98 : s.type == 12 ? 144 : s.type == 13 ? 176 :
                        s.type == 14 ? 210 : 18;
                    for (unsigned i = 0; i < raw_row; ++i) row[i] = (uint8_t)(random_bits() >> 10);
                    for (unsigned at = 0; at < raw_row; at += block) {
                        put16(row + at + (s.type == 14 ? 208 : 0),
                              r % 5 == 0 ? 0 : (uint16_t)((s.type == 14 ? 0x1000 : 0x2400) | (r % 2 ? 0x8000 : 0)));
                        if (s.type == 12 || s.type == 13) put16(row + at + 2, (uint16_t)(0x2000 | (r % 3 ? 0x8000 : 0)));
                    }
                }
            }
            // Half the cases go through the batch recorder too: the fast path
            // must be selected identically on both entry points.
            const bool batch = (tokens % 2) == 0;
            if (batch) {
                gpu.dispatch_batch({{Operator::quant_rows, {&weight, &input, &output, &grid}, p}});
            } else {
                gpu.dispatch(Operator::quant_rows, {&weight, &input, &output, &grid}, p);
            }
            for (unsigned t = 0; t < tokens; ++t) for (unsigned r = 0; r < s.rows; ++r) {
                double expected = 0, magnitude = 0;
                for (unsigned c = 0; c < s.width; ++c) {
                    const double term = scalar_weight(w + p.byte_offset + r * p.row_bytes, s.type, c) *
                                        x[(size_t)t * s.width + c];
                    expected += term; magnitude += std::fabs(term);
                }
                const size_t at = (view ? 3 : 0) + (size_t)t * out_rows + r;
                const double got = y[at];
                if (std::fabs(got - expected) > 1e-6 * magnitude + 2e-5 * std::max(1.0, std::fabs(expected)))
                    throw std::runtime_error("gemv mismatch type " + std::to_string(s.type) + " width " +
                                             std::to_string(s.width) + " tokens " + std::to_string(tokens) +
                                             " row " + std::to_string(r) + " token " + std::to_string(t) + ": got " +
                                             std::to_string(got) + " expected " + std::to_string(expected) +
                                             " sum|terms| " + std::to_string(magnitude));
                ++scores.comparisons;
            }
            for (unsigned i = 0; i < (view ? 3u : 0u); ++i)
                if (!std::isnan(y[i])) throw std::runtime_error("gemv wrote before its view offset");
            // Nothing after the last token's rows may be written.
            for (size_t i = (view ? 3 : 0) + (size_t)out_rows * tokens; i < (size_t)out_rows * tokens + 7; ++i)
                if (!std::isnan(y[i])) throw std::runtime_error("gemv wrote past its rows");
            ++scores.cases;
        }
    }
    // The multi-token window is the whole point: prove the fast kernel was
    // selected, rather than trusting speed or assuming the fallback never ran.
    {
        const auto before = gpu.stats();
        OperatorParams p;
        p.width = 2560; p.rows = 131; p.tokens = 5; p.type = 23;
        p.row_bytes = unsigned(quant_row_bytes(23, 2560)); p.out_rows = 131;
        auto weight = gpu.make_buffer(p.row_bytes * 131);
        auto input = gpu.make_buffer(2560u * 5 * 4);
        auto output = gpu.make_buffer(131u * 5 * 4);
        auto grid = gpu.make_quant_grid();
        gpu.dispatch(Operator::quant_rows, {&weight, &input, &output, &grid}, p);
        const auto after = gpu.stats();
        if (after.fast_gemv_calls != before.fast_gemv_calls + 1)
            throw std::runtime_error("the fast kernel was not selected for a 5-token window");
        if (after.fast_gemv_multi_token_calls != before.fast_gemv_multi_token_calls + 1)
            throw std::runtime_error("a multi-token fast call was not counted as one");
        // A one-token call is counted as a fast call but not as multi-token.
        p.tokens = 1;
        gpu.dispatch(Operator::quant_rows, {&weight, &input, &output, &grid}, p);
        const auto single = gpu.stats();
        if (single.fast_gemv_calls != after.fast_gemv_calls + 1)
            throw std::runtime_error("a one-token call did not use the fast kernel");
        if (single.fast_gemv_multi_token_calls != after.fast_gemv_multi_token_calls)
            throw std::runtime_error("a one-token call was counted as multi-token");
        // A window wider than the kernel supports must fall back, not be
        // clamped to 8 and silently lose a token.
        p.tokens = 9;
        auto wide_input = gpu.make_buffer(2560u * 9 * 4);
        auto wide_output = gpu.make_buffer(131u * 9 * 4);
        gpu.dispatch(Operator::quant_rows, {&weight, &wide_input, &wide_output, &grid}, p);
        if (gpu.stats().fast_gemv_calls != single.fast_gemv_calls)
            throw std::runtime_error("a 9-token window was reported as a fast call");
    }
    gpu.set_fast_gemv(false);
}
static int operator_check(PFN_vkGetInstanceProcAddr resolver, bool native, char* report, size_t bytes) {
    try {
        ps5_native::VulkanCompute gpu(resolver);
        memory_accounting_cases(gpu);
        Scores scores; matrix_cases(gpu, scores); gemv_cases(gpu, scores); group_cases(gpu, scores); vector_cases(gpu, scores); gdn_cases(gpu, scores); dense_cases(gpu, scores);
        std::fprintf(stderr, "case hc\n"); hc_pipeline_cases(gpu,scores);
        std::fprintf(stderr, "case moe\n"); moe_pipeline_cases(gpu,scores);
        std::fprintf(stderr, "case gdn-layer\n"); gdn_layer_cases(gpu,scores);
        std::fprintf(stderr, "case qsa-layer\n"); qsa_layer_cases(gpu,scores);qsa_rank_case(gpu,scores);qsa_restore_cases(gpu,scores);
        ple_layer_cases(gpu,scores);
        const int n = std::snprintf(report, bytes, "{\"schema\":\"strata-native-vulkan-operator-check-v1\",\"status\":\"ok\","
                    "\"device\":%s,\"operator_cases\":%zu,\"scalar_comparisons\":%zu,\"worst_scaled_error\":%.9g,"
                    "\"tolerance\":2e-5,\"ps5_gpu_tested\":%s,\"inference_available\":false,\"generated_tokens\":0}",
                    ps5_native::json_string(gpu.device_name()).c_str(), scores.cases, scores.comparisons, scores.worst,
                    native ? "true" : "false");
        return n > 0 && size_t(n) < bytes ? 0 : 1;
    } catch (const std::exception& e) {
        std::snprintf(report, bytes, "{\"schema\":\"strata-native-vulkan-operator-check-v1\",\"status\":\"error\",\"error\":%s}",
                      ps5_native::json_string(e.what()).c_str()); return 1;
    }
}
#ifdef STRATA_NATIVE_OPERATOR_LIBRARY
extern "C" int strata_native_gpu_check(char* report, size_t bytes) {
    return operator_check(vk_icdGetInstanceProcAddr, true, report, bytes);
}
#else
int main() {
    char report[2048]{}; const int rc = operator_check(vkGetInstanceProcAddr, false, report, sizeof(report));
    std::puts(report); return rc;
}
#endif
