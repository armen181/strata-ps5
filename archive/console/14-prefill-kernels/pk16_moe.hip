// pk16_moe.hip - the layer-major prefill's routed-expert products on gfx1013 (PS5), one synthetic 8K layer:
//   (a) the engine today: llama.cpp MMQ through the running binary's own libstrata_mmq.a (q8_1 activations, int8 dot
//       products emulated with v_mul_i32_i24_sdwa + v_add3_u32 on this GPU), per group: quantize X, MMQ gate/up,
//       swiglu, quantize H, MMQ down - the calls lm_experts makes (prefill.cpp, lm-build-v3);
//   (b) packed-FP16 dequant tiles: the expert's i-quant blocks decoded straight into an FP16 LDS tile, FP16
//       activations (the layer's mixed_h rows), v_pk_fma_f16 with FP16 partial sums flushed into FP32 every 32 K;
//       gate/up with SwiGLU fused in the epilogue (writes FP16 H), down writes FP32 rows (as MMQ's Dm).
// Both read the same real expert weights (GGUF, layer PK_LAYER, experts 0..15) and the same activations; the check
// is against an FP32 reference (FP32 dequant x FP32 activations, FP32 accumulation).
//
//   pk16_moe <gguf shard1> <gguf shard2> [layer=25] [mmq_opt list=0,8,32] [check groups=2]
// Routing (synthetic, stated in the report): 8192 tokens x 10 experts; per expert row counts lognormal (sigma 0.8),
// 51 of 512 experts unrouted, scaled to 81,920 rows; grouped as lm_experts does (consecutive experts, <= 16 per group,
// <= 2048 rows per group). Each group uses expert slots 0..n-1 of the 16 real experts.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "gguf_lite.hpp"
#include "iq_tables.hpp"
#include "strata/prefill/moe_mmq.hpp"

namespace strata::prefill::mmq { void ps5_mmq_set_opt(int v); }
namespace mmq = strata::prefill::mmq;

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); std::exit(1); } } while (0)

constexpr int GROW = 2048, S = 8192, KR = 10;
constexpr size_t IQ3S_ROW = 2560 / 256 * 110;   // 1100 bytes



#include "pk16_moe_kernels.hip"
using namespace ps5pk16moe;

// ---------------------------------------------------------------------------------------------- reference (FP32)
__device__ uint32_t g_iq3s_grid[512];
__device__ int8_t g_kv[16];
__global__ void deq_iq3s_f32(const uint8_t* __restrict__ w, int rows, float* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // one 32-value sub-block
    if (i >= (int64_t) rows * 80) return;
    const int64_t row = i / 80, s = i % 80, sb = s / 8, ib = s % 8;
    const uint8_t* b = w + row * IQ3S_ROW + sb * 110;
    const float d = h2f_bits(ld16(b)) * (float) (1 + 2 * ((b[106 + ib / 2] >> (4 * (ib % 2))) & 15));
    float* y = out + row * NE + sb * 256 + ib * 32;
    for (int l = 0; l < 4; ++l) {
        const uint8_t sg = b[74 + 4 * ib + l];
        for (int gi = 0; gi < 2; ++gi) {
            const int g = 2 * l + gi;
            const int idx = b[2 + 8 * ib + g] | (((b[66 + ib] >> g) & 1) << 8);
            const uint32_t gr = g_iq3s_grid[idx];
            for (int jj = 0; jj < 4; ++jj) {
                const int v = (gr >> (8 * jj)) & 0xff, bit = 4 * gi + jj;
                y[8 * l + bit] = d * (float) v * ((sg >> bit) & 1 ? -1.f : 1.f);
            }
        }
    }
}
__device__ uint64_t g_iq2s_grid64[1024];
__device__ uint32_t g_iq3xxs_grid[256];
__device__ uint8_t g_ksigns[128];
__global__ void deq_iq2s_f32(const uint8_t* __restrict__ w, int rows, float* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // one 32-value sub-block
    if (i >= (int64_t) rows * 80) return;
    const int64_t row = i / 80, s = i % 80, sb = s / 8, ib = s % 8;
    const uint8_t* b = w + row * (10 * 82) + sb * 82;
    const float d = h2f_bits(ld16(b));
    float* y = out + row * NE + sb * 256 + ib * 32;
    for (int l = 0; l < 4; ++l) {
        const float dl = d * (0.5f + (float) ((b[74 + ib] >> (4 * (l / 2))) & 15)) * 0.25f;
        const uint64_t g = g_iq2s_grid64[b[2 + 4 * ib + l] | ((b[66 + ib] << (8 - 2 * l)) & 0x300)];
        const uint8_t sg = b[34 + 4 * ib + l];
        for (int j = 0; j < 8; ++j) y[8 * l + j] = dl * (float) ((g >> (8 * j)) & 0xff) * ((sg >> j) & 1 ? -1.f : 1.f);
    }
}
__global__ void deq_iq3xxs_f32(const uint8_t* __restrict__ w, int rows, float* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) rows * 80) return;
    const int64_t row = i / 80, s = i % 80, sb = s / 8, ib = s % 8;
    const uint8_t* b = w + row * (10 * 98) + sb * 98;
    const float d = h2f_bits(ld16(b));
    const uint32_t aux = (uint32_t) ld16(b + 66 + 4 * ib) | (uint32_t) ld16(b + 68 + 4 * ib) << 16;
    const float db = d * (0.5f + (float) (aux >> 28)) * 0.5f;
    float* y = out + row * NE + sb * 256 + ib * 32;
    for (int l = 0; l < 4; ++l) {
        const uint8_t sg = g_ksigns[(aux >> (7 * l)) & 127];
        const uint32_t g1 = g_iq3xxs_grid[b[2 + 8 * ib + 2 * l]], g2 = g_iq3xxs_grid[b[2 + 8 * ib + 2 * l + 1]];
        for (int j = 0; j < 4; ++j) {
            y[8 * l + j] = db * (float) ((g1 >> (8 * j)) & 0xff) * ((sg >> j) & 1 ? -1.f : 1.f);
            y[8 * l + j + 4] = db * (float) ((g2 >> (8 * j)) & 0xff) * ((sg >> (j + 4)) & 1 ? -1.f : 1.f);
        }
    }
}
__global__ void deq_q20_f32(const uint8_t* __restrict__ w, int rows, float* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // one block of 64
    if (i >= (int64_t) rows * 10) return;
    const int64_t row = i / 10, kb = i % 10;
    const uint8_t* b = w + row * 180 + kb * 18;
    const float d = h2f_bits(ld16(b));
    float* y = out + row * NFF + kb * 64;
    for (int j = 0; j < 64; ++j) y[j] = (float) ((int) ((b[2 + j / 4] >> (2 * (j % 4))) & 3) - 1) * d;
}
__global__ void deq_iq4nl_f32(const uint8_t* __restrict__ w, int rows, float* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // one block of 32
    if (i >= (int64_t) rows * 20) return;
    const int64_t row = i / 20, kb = i % 20;
    const uint8_t* b = w + row * IQ4NL_ROW + kb * 18;
    const float d = h2f_bits(ld16(b));
    float* y = out + row * NFF + kb * 32;
    for (int j = 0; j < 16; ++j) { y[j] = d * (float) g_kv[b[2 + j] & 15]; y[j + 16] = d * (float) g_kv[b[2 + j] >> 4]; }
}
// Y[r][c] = sum_k X[src(r)][k] * W[c][k] (src(r) = map ? map[r] : r), r in [r0, r1), FP32
__global__ void ref_gemm(const float* __restrict__ X, int ldx, const int32_t* __restrict__ map, const float* __restrict__ W,
                         int K, int C, float* __restrict__ Y, int ldy, int r0, int r1) {
    __shared__ float xs[2560];
    const int r = r0 + blockIdx.x;
    if (r >= r1) return;
    const float* x = X + (size_t) (map ? map[r] : r) * ldx;
    for (int k = threadIdx.x; k < K; k += blockDim.x) xs[k] = x[k];
    __syncthreads();
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float* w = W + (size_t) c * K;
        float s = 0.f;
        for (int k = 0; k < K; ++k) s = fmaf(xs[k], w[k], s);
        Y[(size_t) r * ldy + c] = s;
    }
}
__global__ void ref_swiglu(const float* __restrict__ GU, float* __restrict__ H, int64_t rows) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * NFF) return;
    const int64_t r = i / NFF, k = i % NFF;
    const float g = GU[r * 1280 + k], u = GU[r * 1280 + NFF + k];
    H[i] = g / (1.0f + __expf(-g)) * u;
}
__global__ void err_k(const float* __restrict__ y, const float* __restrict__ ref, size_t n, double* err) {
    __shared__ double s2[256], sr[256];
    __shared__ float sm[256];
    double e2 = 0, r2 = 0; float em = 0;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const double d = (double) y[i] - ref[i];
        e2 += d * d; r2 += (double) ref[i] * ref[i]; em = fmaxf(em, fabsf((float) d));
        if (!isfinite(y[i])) em = INFINITY;
    }
    s2[threadIdx.x] = e2; sr[threadIdx.x] = r2; sm[threadIdx.x] = em;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if ((int) threadIdx.x < o) { s2[threadIdx.x] += s2[threadIdx.x + o]; sr[threadIdx.x] += sr[threadIdx.x + o]; sm[threadIdx.x] = fmaxf(sm[threadIdx.x], sm[threadIdx.x + o]); }
        __syncthreads();
    }
    if (threadIdx.x == 0) { atomicAdd(&err[0], s2[0]); atomicAdd(&err[1], sr[0]); atomicMax((unsigned int*) &err[2], __float_as_uint(sm[0])); }
}
__global__ void f16_to_f32_k(const uint16_t* __restrict__ x, float* __restrict__ y, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) y[i] = h2f_bits(x[i]);
}
// activations: per token a scale in [0.5, 2], N(0,1)-like values from a hash, channels 0..7 x 8 (outliers)
__global__ void fill_x(float* __restrict__ X, uint16_t* __restrict__ X16, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t t = i / NE, c = i % NE;
        uint32_t h = (uint32_t) i * 2654435761u ^ 0x9e3779b9u; h ^= h >> 15; h *= 2246822519u; h ^= h >> 13; h *= 3266489917u; h ^= h >> 16;
        uint32_t h2_ = h * 2654435761u + 0x7f4a7c15u; h2_ ^= h2_ >> 15; h2_ *= 2246822519u; h2_ ^= h2_ >> 13;
        const float u1 = ((h & 0xffffff) + 0.5f) / 16777216.f, u2 = ((h2_ & 0xffffff) + 0.5f) / 16777216.f;
        float v = sqrtf(-2.f * logf(u1)) * cospif(2.f * u2);
        uint32_t ht = (uint32_t) t * 2246822519u; ht ^= ht >> 13;
        v *= 0.5f + 1.5f * (float) (ht & 0xffff) / 65535.f;
        if (c < 8) v *= 8.f;
        X[i] = v;
        X16[i] = __builtin_bit_cast(uint16_t, (_Float16) v);
    }
}

// ---------------------------------------------------------------------------------------------- host

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 3) { std::fprintf(stderr, "usage: pk16_moe shard1 shard2 [layer] [mmq_opts] [check_groups]\n"); return 2; }
    const std::vector<std::string> files = {argv[1], argv[2]};
    const int layer = argc > 3 ? std::atoi(argv[3]) : 25;
    std::vector<int> opts = {0, 8, 32};
    if (argc > 4) { opts.clear(); std::string s = argv[4]; size_t a = 0; while (a < s.size()) { size_t b = s.find(',', a); if (b == std::string::npos) b = s.size(); opts.push_back(std::atoi(s.substr(a, b - a).c_str())); a = b + 1; } }
    const int check_groups = argc > 5 ? std::atoi(argv[5]) : 2;
    // ---- real weights: experts 0..15 of the layer
    const std::string L = "blk." + std::to_string(layer) + ".";
    std::vector<uint8_t> gate, up, down;
    uint32_t tg = 0, tu = 0, td = 0;
    {   // the types first (a 1-byte read)
        std::vector<uint8_t> tmp;
        if (!gguf_lite::read(files, L + "ffn_gate_exps.weight", 0, 1, tmp, &tg) || !gguf_lite::read(files, L + "ffn_down_exps.weight", 0, 1, tmp, &td)) {
            std::fprintf(stderr, "could not find layer %d experts\n", layer); return 1;
        }
    }
    const size_t gu_row = tg == T_IQ3S ? 1100 : tg == T_IQ3XXS ? 980 : tg == T_IQ2S ? 820 : 0;
    const size_t dn_row = td == T_IQ4NL ? IQ4NL_ROW : td == T_Q20 ? 180 : 0;
    if (!gu_row || !dn_row) { std::fprintf(stderr, "layer %d types %u/%u not covered (gate/up IQ3_S, IQ3_XXS, IQ2_S; down IQ4_NL, Q2_0)\n", layer, tg, td); return 1; }
    const int T_GU = (int) tg, T_DN = (int) td;
    const size_t gate_b = 640 * gu_row, down_b = 2560 * dn_row;
    if (!gguf_lite::read(files, L + "ffn_gate_exps.weight", 0, gate_b * GMAX, gate, &tg) ||
        !gguf_lite::read(files, L + "ffn_up_exps.weight", 0, gate_b * GMAX, up, &tu) ||
        !gguf_lite::read(files, L + "ffn_down_exps.weight", 0, down_b * GMAX, down, &td) || tu != tg) {
        std::fprintf(stderr, "could not read layer %d experts\n", layer); return 1;
    }
    std::printf("pk16_moe: layer %d, 16 real experts (gate/up type %d, %zu B each; down type %d, %zu B each)\n", layer, T_GU, 2 * gate_b, T_DN, down_b);
    // ---- tables
    {
        std::vector<uint2> g16(512);
        for (int i = 0; i < 512; ++i) {
            const uint32_t g = h_iq3s_grid[i];
            uint16_t v[4];
            for (int j = 0; j < 4; ++j) v[j] = f2h_host((float) ((g >> (8 * j)) & 0xff));
            g16[i] = make_uint2(v[0] | (uint32_t) v[1] << 16, v[2] | (uint32_t) v[3] << 16);
        }
        std::vector<uint4> sl(256);
        for (int b = 0; b < 256; ++b) {
            uint32_t m[4];
            for (int e = 0; e < 4; ++e) m[e] = ((b >> (2 * e)) & 1 ? 0x8000u : 0u) | ((b >> (2 * e + 1)) & 1 ? 0x80000000u : 0u);
            sl[b] = make_uint4(m[0], m[1], m[2], m[3]);
        }
        std::vector<uint32_t> l4(256);
        for (int b = 0; b < 256; ++b) l4[b] = f2h_host((float) h_kvalues_iq4nl[b & 15]) | (uint32_t) f2h_host((float) h_kvalues_iq4nl[b >> 4]) << 16;
        CK(hipMemcpyToSymbol(HIP_SYMBOL(g_iq3s_grid16), g16.data(), 512 * sizeof(uint2)));
        std::vector<uint2> x16(256);
        for (int i = 0; i < 256; ++i) {
            const uint32_t g = h_iq3xxs_grid[i];
            uint16_t v[4];
            for (int j = 0; j < 4; ++j) v[j] = f2h_host((float) ((g >> (8 * j)) & 0xff));
            x16[i] = make_uint2(v[0] | (uint32_t) v[1] << 16, v[2] | (uint32_t) v[3] << 16);
        }
        CK(hipMemcpyToSymbol(HIP_SYMBOL(g_iq3xxs_grid16), x16.data(), 256 * sizeof(uint2)));
        std::vector<uint2> g2(1024);
        for (int i = 0; i < 1024; ++i) g2[i] = make_uint2((uint32_t) h_iq2s_grid[i], (uint32_t) (h_iq2s_grid[i] >> 32));
        CK(hipMemcpyToSymbol(HIP_SYMBOL(g_iq2s_grid), g2.data(), 1024 * sizeof(uint2)));
        CK(hipMemcpyToSymbol(HIP_SYMBOL(g_iq2s_grid64), h_iq2s_grid, 1024 * 8));
        CK(hipMemcpyToSymbol(HIP_SYMBOL(g_iq3xxs_grid), h_iq3xxs_grid, 256 * 4));
        CK(hipMemcpyToSymbol(HIP_SYMBOL(g_ksigns), h_ksigns_iq2xs, 128));
        std::vector<uint2> q2(256);
        for (int b = 0; b < 256; ++b) {
            uint16_t v[4];
            for (int j = 0; j < 4; ++j) v[j] = f2h_host((float) (((b >> (2 * j)) & 3) - 1));
            q2[b] = make_uint2(v[0] | (uint32_t) v[1] << 16, v[2] | (uint32_t) v[3] << 16);
        }
        CK(hipMemcpyToSymbol(HIP_SYMBOL(g_q2lut), q2.data(), 256 * sizeof(uint2)));
        CK(hipMemcpyToSymbol(HIP_SYMBOL(g_signlut), sl.data(), 256 * sizeof(uint4)));
        std::vector<uint4> s7(128);
        for (int i = 0; i < 128; ++i) s7[i] = sl[h_ksigns_iq2xs[i]];
        CK(hipMemcpyToSymbol(HIP_SYMBOL(g_slut7), s7.data(), 128 * sizeof(uint4)));
        CK(hipMemcpyToSymbol(HIP_SYMBOL(g_lut4), l4.data(), 256 * 4));
        CK(hipMemcpyToSymbol(HIP_SYMBOL(g_iq3s_grid), h_iq3s_grid, 512 * 4));
        CK(hipMemcpyToSymbol(HIP_SYMBOL(g_kv), h_kvalues_iq4nl, 16));
    }
    // ---- group buffers in MMQ's layout: slot e = [gate e | up e], down e; MMQ_TAIL zero bytes after the last slot
    const size_t gub = 2 * gate_b, MT = 4096;
    uint8_t *dgu, *dd;
    CK(hipMalloc(&dgu, GMAX * gub + MT)); CK(hipMalloc(&dd, GMAX * down_b + MT));
    CK(hipMemset(dgu, 0, GMAX * gub + MT)); CK(hipMemset(dd, 0, GMAX * down_b + MT));
    for (int e = 0; e < GMAX; ++e) {
        CK(hipMemcpy(dgu + e * gub, gate.data() + e * gate_b, gate_b, hipMemcpyHostToDevice));
        CK(hipMemcpy(dgu + e * gub + gate_b, up.data() + e * gate_b, gate_b, hipMemcpyHostToDevice));
        CK(hipMemcpy(dd + e * down_b, down.data() + e * down_b, down_b, hipMemcpyHostToDevice));
    }
    GuTab gt{}; DnTab dt{};
    for (int e = 0; e < GMAX; ++e) { gt.gate[e] = dgu + e * gub; gt.up[e] = dgu + e * gub + gate_b; dt.down[e] = dd + e * down_b; }
    // ---- activations of the super-chunk (FP32 = "mixed", FP16 = "mixed_h")
    float* dX; uint16_t* dX16;
    CK(hipMalloc(&dX, (size_t) S * NE * 4)); CK(hipMalloc(&dX16, (size_t) S * NE * 2));
    fill_x<<<1024, 256>>>(dX, dX16, (int64_t) S * NE);
    // ---- routing and groups
    std::mt19937 rng(2026);
    std::vector<int> cnt(512, 0);
    {
        std::vector<double> w(512);
        std::lognormal_distribution<double> ln(0.0, 0.8);
        for (auto& v : w) v = ln(rng);
        std::vector<int> idx(512); std::iota(idx.begin(), idx.end(), 0); std::shuffle(idx.begin(), idx.end(), rng);
        for (int i = 0; i < 51; ++i) w[idx[i]] = 0;   // unrouted
        const double sum = std::accumulate(w.begin(), w.end(), 0.0);
        int tot = 0;
        for (int e = 0; e < 512; ++e) { cnt[e] = std::min<int>(S, (int) std::lround(w[e] / sum * S * KR)); tot += cnt[e]; }
        std::printf("routing: %d rows over %d routed experts (max %d, min nonzero %d)\n", tot,
                    (int) std::count_if(cnt.begin(), cnt.end(), [](int c) { return c > 0; }), *std::max_element(cnt.begin(), cnt.end()),
                    *std::min_element(cnt.begin(), cnt.end(), [](int a, int b) { return (a > 0 ? a : 1 << 30) < (b > 0 ? b : 1 << 30); }));
    }
    struct Grp { std::vector<int> rows; int nr = 0, maxr = 0; };
    std::vector<Grp> grps;
    {
        Grp g;
        for (int e = 0; e < 512; ++e) {
            int left = cnt[e];
            while (left > 0) {
                const int take = std::min(left, GROW);   // an expert over G rows splits into entries (as lm_experts)
                if ((int) g.rows.size() == GMAX || g.nr + take > GROW) { grps.push_back(g); g = Grp(); }
                g.rows.push_back(take); g.nr += take; g.maxr = std::max(g.maxr, take);
                left -= take;
            }
        }
        if (!g.rows.empty()) grps.push_back(g);
    }
    double avg_n = 0; for (auto& g : grps) avg_n += g.rows.size(); avg_n /= grps.size();
    std::printf("groups: %zu (%.1f experts, %.0f rows on average; the 8K run measured 2347/48 = 48.9)\n", grps.size(), avg_n, 81920.0 / grps.size());
    // per-group device tables: bounds (group-relative) and row_tok (random distinct tokens per expert)
    std::vector<int32_t> h_bounds, h_tok;
    std::vector<int> b_at(grps.size()), t_at(grps.size());
    for (size_t gi = 0; gi < grps.size(); ++gi) {
        b_at[gi] = (int) h_bounds.size(); t_at[gi] = (int) h_tok.size();
        int acc = 0; h_bounds.push_back(0);
        for (int r : grps[gi].rows) {
            std::vector<int> toks(S); std::iota(toks.begin(), toks.end(), 0);
            for (int i = 0; i < r; ++i) { std::swap(toks[i], toks[i + rng() % (S - i)]); }
            std::sort(toks.begin(), toks.begin() + r);
            for (int i = 0; i < r; ++i) h_tok.push_back(toks[i]);
            acc += r; h_bounds.push_back(acc);
        }
    }
    int32_t *d_bounds, *d_tok, *d_ident;
    CK(hipMalloc(&d_bounds, h_bounds.size() * 4)); CK(hipMalloc(&d_tok, h_tok.size() * 4)); CK(hipMalloc(&d_ident, GROW * 4));
    CK(hipMemcpy(d_bounds, h_bounds.data(), h_bounds.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(d_tok, h_tok.data(), h_tok.size() * 4, hipMemcpyHostToDevice));
    mmq::iota(d_ident, GROW, nullptr);
    // ---- work buffers
    void *dXq, *dHq;
    float *dGU, *dH, *dDm, *dGU2, *dDm2;
    uint16_t* dH16;
    CK(hipMalloc(&dXq, mmq::q8_bytes(GROW, NE))); CK(hipMalloc(&dHq, mmq::q8_bytes(GROW, NFF)));
    CK(hipMalloc(&dGU, (size_t) GROW * 1280 * 4)); CK(hipMalloc(&dH, (size_t) GROW * NFF * 4)); CK(hipMalloc(&dDm, (size_t) GROW * NE * 4));
    CK(hipMalloc(&dGU2, (size_t) GROW * 1280 * 4)); CK(hipMalloc(&dDm2, (size_t) GROW * NE * 4)); CK(hipMalloc(&dH16, (size_t) GROW * NFF * 2));
    mmq::Context ctx;
    hipStream_t st;
    CK(hipStreamCreate(&st));
    auto mmq_gu = [&](size_t gi, float* gu_out, float* h_out) {
        const Grp& g = grps[gi];
        mmq::quantize(dX, d_tok + t_at[gi], dXq, T_GU, NE, NE, g.nr, st);
        mmq::Product p;
        p.w = dgu; p.type = T_GU; p.w_rows = 1280; p.w_cols = NE; p.expert_bytes = gub; p.n = (int) g.rows.size();
        p.xq = dXq; p.bounds = d_bounds + b_at[gi]; p.ids = d_ident; p.total_rows = g.nr; p.max_rows = g.maxr; p.dst = gu_out; p.ld_dst = 1280;
        ctx.run(p, st);
        mmq::swiglu(gu_out, h_out, g.nr, NFF, false, st);
    };
    auto mmq_dn = [&](size_t gi, const float* h_in, float* d_out) {
        const Grp& g = grps[gi];
        mmq::quantize(h_in, nullptr, dHq, T_DN, NFF, NFF, g.nr, st);
        mmq::Product p;
        p.w = dd; p.type = T_DN; p.w_rows = NE; p.w_cols = NFF; p.expert_bytes = down_b; p.n = (int) g.rows.size();
        p.xq = dHq; p.bounds = d_bounds + b_at[gi]; p.ids = d_ident; p.total_rows = g.nr; p.max_rows = g.maxr; p.dst = d_out; p.ld_dst = NE;
        ctx.run(p, st);
    };
    auto pk_gu = [&](size_t gi, float* gu_dbg) {
        const Grp& g = grps[gi];
        if (gu_dbg) {   // the check: the kernel directly, with its FP32 gate/up debug output
            const dim3 grid(10, (g.maxr + 63) / 64, (unsigned) g.rows.size());
            if (T_GU == T_IQ3S) moe_gu<T_IQ3S, 1><<<grid, 128, 0, st>>>(gt, dX16, d_tok + t_at[gi], d_bounds + b_at[gi], dH16, gu_dbg);
            else if (T_GU == T_IQ3XXS) moe_gu<T_IQ3XXS, 1><<<grid, 128, 0, st>>>(gt, dX16, d_tok + t_at[gi], d_bounds + b_at[gi], dH16, gu_dbg);
            else moe_gu<T_IQ2S, 1><<<grid, 128, 0, st>>>(gt, dX16, d_tok + t_at[gi], d_bounds + b_at[gi], dH16, gu_dbg);
            return;
        }
        // the timing: the integration entry point (pk16_moe_kernels.hip), as lm_experts would call it
        if (!strata_ps5_pk16_moe_gu(T_GU, gt.gate, gt.up, (int) g.rows.size(), dX16, d_tok + t_at[gi], d_bounds + b_at[gi], g.maxr, dH16, st)) {
            std::fprintf(stderr, "strata_ps5_pk16_moe_gu declined\n"); std::exit(1);
        }
    };
    auto pk_dn = [&](size_t gi, float* d_out) {
        const Grp& g = grps[gi];
        if (!strata_ps5_pk16_moe_down(T_DN, dt.down, (int) g.rows.size(), dH16, d_bounds + b_at[gi], g.maxr, d_out, st)) {
            std::fprintf(stderr, "strata_ps5_pk16_moe_down declined\n"); std::exit(1);
        }
    };
    // ---- numerical check against the FP32 reference, on the first groups
    {
        float *wf, *GUr, *Hr, *Dr, *h32;
        double* derr;
        CK(hipMalloc(&wf, (size_t) 1280 * NE * 4)); CK(hipMalloc(&GUr, (size_t) GROW * 1280 * 4)); CK(hipMalloc(&Hr, (size_t) GROW * NFF * 4));
        CK(hipMalloc(&Dr, (size_t) GROW * NE * 4)); CK(hipMalloc(&h32, (size_t) GROW * NFF * 4)); CK(hipMalloc(&derr, 32));
        auto err = [&](const float* y, const float* r, size_t n, const char* what) {
            CK(hipMemsetAsync(derr, 0, 32, st));
            err_k<<<288, 256, 0, st>>>(y, r, n, derr);
            double he[4]; CK(hipMemcpyAsync(he, derr, 32, hipMemcpyDeviceToHost, st)); CK(hipStreamSynchronize(st));
            unsigned int mb; std::memcpy(&mb, &he[2], 4); float em; std::memcpy(&em, &mb, 4);
            std::printf("    %-28s rel RMS err %.3e   max abs err %.3e (ref RMS %.3e)\n", what, std::sqrt(he[0] / std::max(he[1], 1e-30)), em, std::sqrt(he[1] / n));
        };
        for (int gi = 0; gi < std::min<int>(check_groups, (int) grps.size()); ++gi) {
            const Grp& g = grps[gi];
            // reference: per expert, FP32 weights
            for (size_t e = 0; e < g.rows.size(); ++e) {
                const int r0 = h_bounds[b_at[gi] + e], r1 = h_bounds[b_at[gi] + e + 1];
                if (T_GU == T_IQ3S) deq_iq3s_f32<<<(1280 * 80 + 255) / 256, 256, 0, st>>>(gt.gate[e], 1280, wf);   // gate rows then up rows (contiguous)
                else if (T_GU == T_IQ3XXS) deq_iq3xxs_f32<<<(1280 * 80 + 255) / 256, 256, 0, st>>>(gt.gate[e], 1280, wf);
                else deq_iq2s_f32<<<(1280 * 80 + 255) / 256, 256, 0, st>>>(gt.gate[e], 1280, wf);
                ref_gemm<<<r1 - r0, 256, 0, st>>>(dX, NE, d_tok + t_at[gi], wf, NE, 1280, GUr, 1280, r0, r1);
            }
            ref_swiglu<<<(g.nr * NFF + 255) / 256, 256, 0, st>>>(GUr, Hr, g.nr);
            for (size_t e = 0; e < g.rows.size(); ++e) {
                const int r0 = h_bounds[b_at[gi] + e], r1 = h_bounds[b_at[gi] + e + 1];
                if (T_DN == T_IQ4NL) deq_iq4nl_f32<<<(2560 * 20 + 255) / 256, 256, 0, st>>>(dt.down[e], 2560, wf);
                else deq_q20_f32<<<(2560 * 10 + 255) / 256, 256, 0, st>>>(dt.down[e], 2560, wf);
                ref_gemm<<<r1 - r0, 256, 0, st>>>(Hr, NFF, nullptr, wf, NFF, NE, Dr, NE, r0, r1);
            }
            CK(hipStreamSynchronize(st));
            std::printf("  check group %d: %zu experts, %d rows (max %d)\n", gi, g.rows.size(), g.nr, g.maxr);
            for (int o : opts) {
                mmq::ps5_mmq_set_opt(o);
                mmq_gu(gi, dGU, dH);
                mmq_dn(gi, dH, dDm);
                std::printf("   MMQ (STRATA_PS5_MMQ_OPT=%d):\n", o);
                err(dGU, GUr, (size_t) g.nr * 1280, "gate/up (FP32 out)");
                err(dH, Hr, (size_t) g.nr * NFF, "H = silu(g) * u");
                err(dDm, Dr, (size_t) g.nr * NE, "down (chained)");
            }
            pk_gu(gi, dGU2);
            pk_dn(gi, dDm2);
            f16_to_f32_k<<<256, 256, 0, st>>>(dH16, h32, (size_t) g.nr * NFF);
            std::printf("   packed FP16 tiles:\n");
            err(dGU2, GUr, (size_t) g.nr * 1280, "gate/up (FP32 acc)");
            err(h32, Hr, (size_t) g.nr * NFF, "H (FP16 out)");
            err(dDm2, Dr, (size_t) g.nr * NE, "down (chained)");
        }
        CK(hipFree(wf)); CK(hipFree(GUr)); CK(hipFree(Hr)); CK(hipFree(Dr)); CK(hipFree(h32)); CK(hipFree(derr));
    }
    // ---- timing: the whole synthetic layer, the engine's order per group
    hipEvent_t ev[3];
    for (auto& e : ev) CK(hipEventCreate(&e));
    const double flop_gu = 2.0 * 81920 * 1280 * NE, flop_dn = 2.0 * 81920 * NE * NFF;
    auto layer_time = [&](auto&& gu, auto&& dn, double& ms_gu, double& ms_dn) {
        ms_gu = ms_dn = 0;
        std::vector<hipEvent_t> es(3 * grps.size());
        for (auto& e : es) CK(hipEventCreate(&e));
        for (size_t gi = 0; gi < grps.size(); ++gi) {
            CK(hipEventRecord(es[3 * gi], st));
            gu(gi);
            CK(hipEventRecord(es[3 * gi + 1], st));
            dn(gi);
            CK(hipEventRecord(es[3 * gi + 2], st));
        }
        CK(hipStreamSynchronize(st));
        for (size_t gi = 0; gi < grps.size(); ++gi) {
            float a = 0, b = 0;
            CK(hipEventElapsedTime(&a, es[3 * gi], es[3 * gi + 1]));
            CK(hipEventElapsedTime(&b, es[3 * gi + 1], es[3 * gi + 2]));
            ms_gu += a; ms_dn += b;
        }
        for (auto& e : es) CK(hipEventDestroy(e));
    };
    std::printf("timing, one synthetic 8K layer (81,920 rows, %zu groups), x48 for the prompt; median of 5 layers:\n", grps.size());
    auto report = [&](const char* name, auto&& gu, auto&& dn) {
        std::vector<double> a, b;
        for (int rep = 0; rep < 6; ++rep) {
            double x, y; layer_time(gu, dn, x, y);
            if (rep > 0) { a.push_back(x); b.push_back(y); }
        }
        std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
        const double ga = a[a.size() / 2], db = b[b.size() / 2];
        std::printf("  %-34s gate/up %7.2f ms (%5.2f TFLOPS)  down %6.2f ms (%5.2f TFLOPS)  x48: %5.2f + %5.2f s\n", name, ga,
                    flop_gu / (ga * 1e9), db, flop_dn / (db * 1e9), ga * 48 / 1000, db * 48 / 1000);
    };
    for (int o : opts) {
        mmq::ps5_mmq_set_opt(o);
        char name[64]; std::snprintf(name, sizeof name, "MMQ, STRATA_PS5_MMQ_OPT=%d", o);
        report(name, [&](size_t gi) { mmq_gu(gi, dGU, dH); }, [&](size_t gi) { mmq_dn(gi, dH, dDm); });
    }
    report("packed FP16 tiles (fl1)", [&](size_t gi) { pk_gu(gi, nullptr); }, [&](size_t gi) { pk_dn(gi, dDm2); });
    CK(hipDeviceSynchronize());
    return 0;
}
