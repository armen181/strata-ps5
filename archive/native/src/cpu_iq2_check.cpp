// SPDX-License-Identifier: MIT
// Exercise the real Strata IQ2_XS CPU kernels on native PS5 or the host.
#include "strata/kernels/cpu/iq_avx2.hpp"
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include <cpuid.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef STRATA_CPU_REAL_SHARD
#include "strata/artifact/gguf_reader.hpp"
#include <stdexcept>
#include <string>
#endif

namespace {
bool avx2_available() {
    unsigned a, b, c, d;
    if (!__get_cpuid(1, &a, &b, &c, &d) || (c & (1u << 12)) == 0 ||
        (c & (1u << 27)) == 0 || (c & (1u << 28)) == 0 || (c & (1u << 29)) == 0) return false;
    unsigned low, high;
    __asm__ volatile("xgetbv" : "=a"(low), "=d"(high) : "c"(0));
    if ((low & 6) != 6) return false;
    return __get_cpuid_count(7, 0, &a, &b, &c, &d) && (b & (1u << 5));
}
double half(uint16_t h) {
    const int sign = (h & 0x8000) ? -1 : 1;
    const unsigned exp = (h >> 10) & 31, mantissa = h & 1023;
    return sign * (exp ? std::ldexp(1.0 + mantissa / 1024.0, (int)exp - 15) : std::ldexp((double)mantissa, -24));
}
double scalar_dot(const block_iq2_xs *weight, const block_q8_K *act, int blocks) {
    double sum = 0;
    for (int block = 0; block < blocks; ++block) {
        int integer = 0;
        for (int group = 0; group < 32; ++group) {
            const uint16_t q = weight[block].qs[group];
            const uint64_t grid = iq2xs_grid[q & 511];
            const uint8_t signs = ksigns_iq2xs[q >> 9];
            const uint8_t packed_scale = weight[block].scales[group / 4];
            const int scale = 2 * ((group % 4 < 2) ? packed_scale & 15 : packed_scale >> 4) + 1;
            for (int k = 0; k < 8; ++k) {
                const int w = (int)((grid >> (8 * k)) & 255) * ((signs & (1 << k)) ? -1 : 1);
                integer += scale * w * act[block].qs[group * 8 + k];
            }
        }
        sum += half(weight[block].d) * act[block].d * 0.125 * integer;
    }
    return sum;
}
#ifdef STRATA_CPU_REAL_SHARD
uint16_t u16(const uint8_t* p) { uint16_t v; std::memcpy(&v,p,2); return v; }
uint32_t u32(const uint8_t* p) { uint32_t v; std::memcpy(&v,p,4); return v; }
double scalar_mixed_weight(const uint8_t* row, unsigned type, unsigned col) {
    const unsigned bytes = type == 16 ? 66 : type == 17 ? 74 : type == 18 ? 98 : type == 21 ? 110 : type == 22 ? 82 : type == 29 ? 56 : 136;
    const auto* b = row + (col / 256) * bytes;
    const unsigned j = col % 256;
    if (type == 29) {
        const uint16_t d = uint16_t((u16(b+48)>>12) | ((u16(b+50)>>8)&0xf0) | ((u16(b+52)>>4)&0xf00) | (u16(b+54)&0xf000));
        const unsigned group = j/8, qh = (b[32+group/2]>>(4*(group%2)))&15;
        const uint64_t grid = iq1s_grid[b[group] | ((qh&7)<<8)];
        const unsigned sub = j/16, scale = (u16(b+48+2*(sub/4))>>(3*(sub%4)))&7;
        const auto raw = int8_t((grid>>(8*(j%8)))&255);
        return half(d)*(2*scale+1)*(raw + ((qh&8) ? -0.125 : 0.125));
    }
    if (type == 23) {
        const auto h = j / 32;
        const int scale = int(((b[4+h/2] >> (4*(h%2))) & 15) | (((u16(b+2) >> (2*h)) & 3) << 4)) - 32;
        return half(u16(b)) * scale * kvalues_iq4nl[(b[8+16*h+j%16] >> (4*((j%32)/16))) & 15];
    }
    if (type == 21 || type == 18) {
        const unsigned group = j / 32, k = j % 32;
        const unsigned code = type == 21 ? b[2+j/4] | (((b[66+group] >> (k/4)) & 1) << 8) : b[2+j/4];
        const uint32_t grid = type == 21 ? iq3s_grid[code] : iq3xxs_grid[code];
        const unsigned packed = type == 18 ? u32(b+66+4*group) : 0;
        const unsigned sign = type == 21 ? b[74+j/8] : ksigns_iq2xs[(packed >> (7*(k/8))) & 127];
        const unsigned scale = type == 21 ? (b[106+group/2] >> (4*(group%2))) & 15 : packed >> 28;
        return half(u16(b)) * (type == 21 ? 1.0 : 0.25) * (2*scale+1) * ((grid >> (8*(j%4))) & 255) * ((sign & (1u << (j%8))) ? -1 : 1);
    }
    unsigned code, signs, scale; uint64_t grid;
    if (type == 16) {
        const auto* q = b+2+8*(j/32); const unsigned packed = u32(q+4);
        code = q[(j%32)/8]; grid = iq2xxs_grid[code];
        signs = ksigns_iq2xs[(packed >> (7*((j%32)/8))) & 127]; scale = packed >> 28;
    } else if (type == 17) {
        const auto packed = u16(b+2+2*(j/8)); grid = iq2xs_grid[packed & 511];
        signs = ksigns_iq2xs[packed >> 9]; scale = (b[66+j/32] >> (4*((j/16)%2))) & 15;
    } else {
        code = b[2+j/8] | (((b[66+j/32] >> (2*((j/8)%4))) & 3) << 8);
        grid = iq2s_grid[code]; signs = b[34+j/8]; scale = (b[74+j/32] >> (4*((j/16)%2))) & 15;
    }
    return half(u16(b)) * 0.125 * (2*scale+1) * ((grid >> (8*(j%8))) & 255) * ((signs & (1u << (j%8))) ? -1 : 1);
}
struct RealScores { unsigned tensors = 0, cases = 0, comparisons = 0, failed = 0; double worst = 0; unsigned type_mask = 0; };
RealScores real_weight_check() {
    strata::GgufFile file(STRATA_CPU_REAL_SHARD, 16u << 20);
    const auto* architecture = file.get("general.architecture");
    if (!architecture || architecture->s != "qwen4exp") throw std::runtime_error("expected a qwen4exp metadata shard");
    RealScores score;
    for (const auto& tensor : file.tensors()) {
        if ((tensor.type != 16 && tensor.type != 17 && tensor.type != 18 && tensor.type != 21 && tensor.type != 22 && tensor.type != 23 && tensor.type != 29) ||
            (score.type_mask & (1u << tensor.type)) || tensor.shape.size() != 3 || tensor.name.find("_exps.weight") == std::string::npos) continue;
        const auto width = tensor.shape[0], rows = tensor.shape[1], experts = tensor.shape[2];
        if (!width || width % 256 || width > 16384 || rows < 13 || !experts || experts > 4096) continue;
        const auto bytes = strata::tensor_payload_bytes(tensor);
        const auto payload = file.file_size() - file.data_start();
        if (!bytes || tensor.offset > payload || bytes > payload - tensor.offset) throw std::runtime_error("real tensor outside complete shard");
        const int blocks = static_cast<int>(width / 256), sample_rows = 13;
        int block_elements=0, block_bytes=0;
        if (!strata::block_geometry(tensor.type,block_elements,block_bytes) || block_elements != 256) continue;
        const size_t row_bytes = size_t(blocks) * size_t(block_bytes);
        for (const uint64_t expert : {UINT64_C(0), experts - 1}) {
            // Read only 13 contiguous rows of the selected expert. The mapping
            // remains virtual; the whole shard is not made resident.
            std::vector<uint8_t> weights(size_t(sample_rows) * row_bytes);
            file.read_tensor_bytes(tensor, expert * rows * row_bytes, weights.data(), weights.size());
            for (const int nt : {1,4,8}) {
                std::vector<std::vector<block_q8_K>> acts(size_t(nt), std::vector<block_q8_K>(size_t(blocks), block_q8_K{}));
                std::vector<std::vector<float>> output(size_t(nt), std::vector<float>(sample_rows, NAN));
                std::vector<const void*> ap(size_t(nt), nullptr); std::vector<float*> op(size_t(nt), nullptr);
                for (int t = 0; t < nt; ++t) {
                    for (int b = 0; b < blocks; ++b) {
                        auto& a = acts[size_t(t)][size_t(b)]; a.d = (t % 2 ? -1.f : 1.f) / 256;
                        for (int q = 0; q < 256; ++q) a.qs[q] = int8_t((q * 37 + b * 11 + t * 13) % 255 - 127);
                        for (int j = 0; j < 16; ++j) for (int k = 0; k < 16; ++k) a.bsums[j] += a.qs[j * 16 + k];
                    }
                    ap[size_t(t)] = acts[size_t(t)].data(); op[size_t(t)] = output[size_t(t)].data();
                }
                strata::kernels::cpu::iq256_rows_v(0, int(tensor.type), weights.data(), row_bytes,
                    int(width), ap.data(), nt, op.data(), 0, sample_rows);
                ++score.cases;
                for (int t = 0; t < nt; ++t) for (int row = 0; row < sample_rows; ++row) {
                    double expected = 0;
                    for (unsigned col = 0; col < width; ++col) {
                        const auto& act = acts[size_t(t)][col/256];
                        expected += scalar_mixed_weight(weights.data()+row*row_bytes,tensor.type,col) * act.d * act.qs[col%256];
                    }
                    const auto got = output[size_t(t)][size_t(row)];
                    const auto error = std::fabs(got - expected) / std::max(1.0, std::fabs(expected));
                    if (!std::isfinite(got) || error > 1e-5) ++score.failed;
                    score.worst = std::max(score.worst, error); ++score.comparisons;
                }
            }
        }
        score.type_mask |= 1u << tensor.type; ++score.tensors;
    }
    if (!score.tensors) throw std::runtime_error("no supported IQ256 expert rows in this complete shard");
    return score;
}
#endif
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const bool supported = avx2_available();
    unsigned cases = 0, comparisons = 0, failed = 0;
    double worst_error = 0;
    uint32_t seed = 0x3817;
    auto random = [&] { seed = seed * 1664525u + 1013904223u; return seed; };
    if (supported) for (const int width : {256, 512, 2560}) for (const int nt : {1, 4, 8}) {
        const int blocks = width / 256, rows = 13;
        std::vector<block_iq2_xs> weights((size_t)2 * rows * blocks);
        for (size_t i = 0; i < weights.size(); ++i) {
            auto &w = weights[i];
            // Finite FP16 scales, including zero and both signs.
            w.d = i % 11 == 0 ? 0 : (uint16_t)((i % 2 ? 0x8000 : 0) | (0x1400 + random() % 1024));
            for (auto &q : w.qs) q = (uint16_t)(random() >> 9);
            for (auto &s : w.scales) s = (uint8_t)(random() >> 11);
        }
        std::vector<std::vector<block_q8_K>> acts((size_t)nt, std::vector<block_q8_K>((size_t)blocks));
        std::vector<std::vector<float>> output((size_t)nt, std::vector<float>((size_t)rows, NAN));
        std::vector<const void *> ap((size_t)nt);
        std::vector<float *> op((size_t)nt);
        for (int t = 0; t < nt; ++t) {
            for (auto &a : acts[(size_t)t]) {
                a.d = (t % 2 ? -1.f : 1.f) * 0.00390625f;
                for (auto &q : a.qs) q = (int8_t)((int)((random() >> 8) % 255) - 127);
                for (int j = 0; j < 16; ++j) {
                    int sum = 0; for (int k = 0; k < 16; ++k) sum += a.qs[j * 16 + k];
                    a.bsums[j] = (int16_t)sum;
                }
            }
            ap[(size_t)t] = acts[(size_t)t].data(); op[(size_t)t] = output[(size_t)t].data();
        }
        const size_t row_bytes = (size_t)blocks * sizeof(block_iq2_xs), up_offset = (size_t)rows * row_bytes;
        for (int fused = 0; fused < 2; ++fused) {
            // Explicit AVX2 variant zero: PS5 Zen 2 has no AVX-VNNI/AVX-512.
            // This is the actual engine TU, not a replacement implementation.
            if (fused) strata::kernels::cpu::iq256_gu_rows_v(0, 17, (const uint8_t *)weights.data(), row_bytes,
                up_offset, width, ap.data(), nt, op.data(), 0, rows);
            else strata::kernels::cpu::iq256_rows_v(0, 17, (const uint8_t *)weights.data(), row_bytes,
                width, ap.data(), nt, op.data(), 0, rows);
            ++cases;
            for (int t = 0; t < nt; ++t) for (int row = 0; row < rows; ++row) {
                double expected = scalar_dot(weights.data() + row * blocks, acts[(size_t)t].data(), blocks);
                if (fused) {
                    const double up = scalar_dot(weights.data() + (rows + row) * blocks, acts[(size_t)t].data(), blocks);
                    expected = expected / (1 + std::exp(-expected)) * up;
                }
                const double got = output[(size_t)t][(size_t)row];
                const double error = std::fabs(got - expected) / std::max(1.0, std::fabs(expected));
                worst_error = std::max(worst_error, error);
                if (!std::isfinite(got) || error > 1e-5) ++failed;
                ++comparisons;
            }
        }
    }
#ifdef STRATA_CPU_REAL_SHARD
    RealScores real;
    try {
        if (!supported) throw std::runtime_error("native CPU vector support missing");
        real = real_weight_check();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "real-weight component check failed: %s\n", e.what());
        ++real.failed;
    }
#endif
    std::puts("STRATA_NATIVE_JSON_BEGIN");
    std::printf("{\"schema\":\"strata-native-cpu-iq2-check-v1\",\"status\":\"%s\","
                "\"avx2_fma_f16c_os_state\":%s,\"kernel_cases\":%u,\"scalar_comparisons\":%u,"
                "\"failed_comparisons\":%u,\"worst_scaled_error\":%.9g,\"tolerance\":1e-5,"
                "\"quantization\":\"IQ2_XS\",\"synthetic_weights\":true,"
                "\"gpu_execution_tested\":false,\"inference_available\":false,\"generated_tokens\":0",
                supported && cases == 18 && !failed
#ifdef STRATA_CPU_REAL_SHARD
                  && real.tensors && !real.failed
#endif
                  ? "ok" : "error", supported ? "true" : "false",
                cases, comparisons, failed, worst_error);
#ifdef STRATA_CPU_REAL_SHARD
    std::printf(",\"real_weights\":{\"schema\":\"strata-native-real-iq256-check-v1\",\"status\":\"%s\",\"sampled_tensors\":%u,\"ggml_type_bitmask\":%u,"
                "\"kernel_cases\":%u,\"scalar_comparisons\":%u,\"failed_comparisons\":%u,\"worst_scaled_error\":%.9g,"
                "\"tolerance\":1e-5,\"complete_model_admitted\":false,\"full_shard_sha256_rechecked\":false,"
                "\"gpu_execution_tested\":false,\"inference_available\":false,\"generated_tokens\":0}",
                supported && real.tensors && !real.failed ? "ok" : "error", real.tensors, real.type_mask, real.cases, real.comparisons, real.failed, real.worst);
    failed += real.failed;
#endif
    std::puts("}");
    std::puts("STRATA_NATIVE_JSON_END"); std::fflush(stdout);
    std::_Exit(supported && !failed ? 0 : 1);
}
