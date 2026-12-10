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

typedef _Float16 h2 __attribute__((ext_vector_type(2)));
constexpr int NE = 2560, NFF = 640, GMAX = 16, GROW = 2048, S = 8192, KR = 10;
constexpr int T_IQ3S = 21, T_IQ4NL = 20;
constexpr size_t IQ3S_ROW = 2560 / 256 * 110;   // 1100 bytes
constexpr size_t IQ4NL_ROW = 640 / 32 * 18;     // 360 bytes

struct GuTab { const uint8_t* gate[GMAX]; const uint8_t* up[GMAX]; };
struct DnTab { const uint8_t* down[GMAX]; };

__device__ __forceinline__ uint16_t ld16(const uint8_t* p) { return *(const uint16_t*) p; }
__device__ __forceinline__ float h2f_bits(uint16_t b) { return (float) __builtin_bit_cast(_Float16, b); }

// ---------------------------------------------------------------------------------------------- shared compute
// The packed-FP16 micro kernel of pk16_dense.hip (<128,64,4,8>): 128 threads, each 4 row pairs x 8 tokens.
// Ws[k][pair] = (row a at k, row b at k); Xs[k/2][token] = (k, k+1).
struct Acc {
    h2 a[4][8];
    float f[4][8][2];
};
__device__ __forceinline__ void acc_zero(Acc& A) {
#pragma unroll
    for (int p = 0; p < 4; ++p)
#pragma unroll
        for (int n = 0; n < 8; ++n) { A.a[p][n] = h2{0, 0}; A.f[p][n][0] = A.f[p][n][1] = 0.f; }
}
__device__ __forceinline__ void acc_step(Acc& A, const uint32_t (*Ws)[68], const uint32_t (*Xs)[68], int tm, int tn) {
#pragma unroll
    for (int kp = 0; kp < 16; ++kp) {
        uint32_t xv[8], w0[4], w1[4];
        *(uint4*) &xv[0] = *(const uint4*) &Xs[kp][tn * 8];
        *(uint4*) &xv[4] = *(const uint4*) &Xs[kp][tn * 8 + 4];
        *(uint4*) &w0[0] = *(const uint4*) &Ws[2 * kp][tm * 4];
        *(uint4*) &w1[0] = *(const uint4*) &Ws[2 * kp + 1][tm * 4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const h2 a = __builtin_bit_cast(h2, w0[p]);
#pragma unroll
            for (int n = 0; n < 8; ++n) A.a[p][n] = __builtin_elementwise_fma(a, __builtin_bit_cast(h2, xv[n]).xx, A.a[p][n]);
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const h2 a = __builtin_bit_cast(h2, w1[p]);
#pragma unroll
            for (int n = 0; n < 8; ++n) A.a[p][n] = __builtin_elementwise_fma(a, __builtin_bit_cast(h2, xv[n]).yy, A.a[p][n]);
        }
    }
}
__device__ __forceinline__ void acc_flush(Acc& A) {
#pragma unroll
    for (int p = 0; p < 4; ++p)
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            A.f[p][n][0] += (float) A.a[p][n].x;
            A.f[p][n][1] += (float) A.a[p][n].y;
            A.a[p][n] = h2{0, 0};
        }
}

// ---------------------------------------------------------------------------------------------- gate/up IQ3_S
// grid16[idx] = the 4 grid values of iq3s_grid[idx] as FP16 (b0,b1 | b2,b3); signlut[b] = the FP16 sign masks of the 8
// bits of a sign byte, as 4 dwords (bits 0,1 | 2,3 | 4,5 | 6,7).
__device__ uint2 g_iq3s_grid16[512];
__device__ uint4 g_signlut[256];

// one tile: 64 (gate j, up j) pairs x 64 rows x K 2560. grid (10, ceil(maxr/64), n). Writes H16[r][j] = silu(g) * u
// (FP16) and, when GU != nullptr, the FP32 gate/up outputs GU[r][j], GU[r][640 + j].
template <int FL>
__global__ __launch_bounds__(128) void moe_gu_iq3s(GuTab tab, const uint16_t* __restrict__ X16,
                                                  const int32_t* __restrict__ row_tok, const int32_t* __restrict__ bounds,
                                                  uint16_t* __restrict__ H16, float* __restrict__ GU) {
    __shared__ __attribute__((aligned(16))) uint32_t Ws[32][68];
    __shared__ __attribute__((aligned(16))) uint32_t Xs[16][68];
    __shared__ uint2 grid16[512];
    __shared__ uint4 slut[256];
    __shared__ int32_t tok[64];
    const int z = blockIdx.z, tid = threadIdx.x, tm = tid % 16, tn = tid / 16;
    const int rb = bounds[z], re = bounds[z + 1], r0 = rb + blockIdx.y * 64;
    if (r0 >= re) return;
    const int j0 = blockIdx.x * 64;
    for (int i = tid; i < 512; i += 128) grid16[i] = g_iq3s_grid16[i];
    for (int i = tid; i < 256; i += 128) slut[i] = g_signlut[i];
    if (tid < 64) tok[tid] = r0 + tid < re ? row_tok[r0 + tid] : -1;
    const uint8_t* gbase = tab.gate[z];
    const uint8_t* ubase = tab.up[z];
    // per-thread W items: it = tid + 128 i, pair p = it >> 2, octet q = it & 3
    struct Raw { uint16_t d, qs2; uint8_t qh, sg, sc; };
    Raw rg[2], ru[2];
    uint4 xr[2];
    auto gload = [&](int k0) {
        const int sb = k0 >> 8, ib = (k0 >> 5) & 7;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int it = tid + 128 * i, p = it >> 2, q = it & 3, j = j0 + p;
            const uint8_t* bg = gbase + (size_t) j * IQ3S_ROW + sb * 110;
            const uint8_t* bu = ubase + (size_t) j * IQ3S_ROW + sb * 110;
            rg[i].d = ld16(bg); rg[i].qs2 = ld16(bg + 2 + 8 * ib + 2 * q); rg[i].qh = bg[66 + ib];
            rg[i].sg = bg[74 + 4 * ib + q]; rg[i].sc = bg[106 + (ib >> 1)];
            ru[i].d = ld16(bu); ru[i].qs2 = ld16(bu + 2 + 8 * ib + 2 * q); ru[i].qh = bu[66 + ib];
            ru[i].sg = bu[74 + 4 * ib + q]; ru[i].sc = bu[106 + (ib >> 1)];
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int it = tid + 128 * i, n = it >> 2, q = it & 3, t = tok[n];
            xr[i] = t >= 0 ? *(const uint4*) (X16 + (size_t) t * NE + k0 + 8 * q) : make_uint4(0, 0, 0, 0);
        }
    };
    // 8 signed, scaled FP16 values of one row's octet, as 4 dwords (v0,v1) (v2,v3) (v4,v5) (v6,v7)
    auto dec = [&](const Raw& r, int ib, int q, uint32_t out[4]) {
        const float db = h2f_bits(r.d) * (float) (1 + 2 * ((r.sc >> (4 * (ib & 1))) & 15));
        const _Float16 dh = (_Float16) db;
        const h2 d2 = h2{dh, dh};
        const int g0 = (r.qs2 & 0xff) | (((r.qh >> (2 * q)) & 1) << 8);
        const int g1 = (r.qs2 >> 8) | (((r.qh >> (2 * q + 1)) & 1) << 8);
        const uint2 v0 = grid16[g0], v1 = grid16[g1];
        const uint4 m = slut[r.sg];
        out[0] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, v0.x ^ m.x) * d2);
        out[1] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, v0.y ^ m.y) * d2);
        out[2] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, v1.x ^ m.z) * d2);
        out[3] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, v1.y ^ m.w) * d2);
    };
    auto lstore = [&](int k0) {
        const int ib = (k0 >> 5) & 7;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int it = tid + 128 * i, p = it >> 2, q = it & 3;
            uint32_t G[4], U[4];
            dec(rg[i], ib, q, G);
            dec(ru[i], ib, q, U);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                Ws[8 * q + 2 * e][p] = __builtin_amdgcn_perm(U[e], G[e], 0x05040100u);
                Ws[8 * q + 2 * e + 1][p] = __builtin_amdgcn_perm(U[e], G[e], 0x07060302u);
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int it = tid + 128 * i, n = it >> 2, q = it & 3;
            const uint32_t* x = (const uint32_t*) &xr[i];
#pragma unroll
            for (int e = 0; e < 4; ++e) Xs[4 * q + e][n] = x[e];
        }
    };
    Acc A;
    acc_zero(A);
    __syncthreads();   // tok[], tables
    gload(0);
    int step = 0;
    for (int k0 = 0; k0 < NE; k0 += 32) {
        __syncthreads();
        lstore(k0);
        __syncthreads();
        if (k0 + 32 < NE) gload(k0 + 32);
        acc_step(A, Ws, Xs, tm, tn);
        if (++step == FL || k0 + 32 >= NE) { step = 0; acc_flush(A); }
    }
#pragma unroll
    for (int n = 0; n < 8; ++n) {
        const int r = r0 + tn * 8 + n;
        if (r >= re) continue;
        uint16_t hv[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float g = A.f[p][n][0], u = A.f[p][n][1];
            hv[p] = __builtin_bit_cast(uint16_t, (_Float16) (g / (1.0f + __expf(-g)) * u));
            if (GU) {
                GU[(size_t) r * 1280 + j0 + tm * 4 + p] = g;
                GU[(size_t) r * 1280 + 640 + j0 + tm * 4 + p] = u;
            }
        }
        *(uint2*) (H16 + (size_t) r * NFF + j0 + tm * 4) = make_uint2(hv[0] | (uint32_t) hv[1] << 16, hv[2] | (uint32_t) hv[3] << 16);
    }
}

// ---------------------------------------------------------------------------------------------- down IQ4_NL
// lut4[b] = (FP16 kvalues_iq4nl[b & 15], FP16 kvalues_iq4nl[b >> 4])
__device__ uint32_t g_lut4[256];
// one tile: 128 output rows (64 pairs of adjacent rows) x 64 rows x K 640. grid (20, ceil(maxr/64), n).
template <int FL>
__global__ __launch_bounds__(128) void moe_down_iq4nl(DnTab tab, const uint16_t* __restrict__ H16,
                                                     const int32_t* __restrict__ bounds, float* __restrict__ Dm) {
    __shared__ __attribute__((aligned(16))) uint32_t Ws[32][68];
    __shared__ __attribute__((aligned(16))) uint32_t Xs[16][68];
    __shared__ uint32_t lut[256];
    const int z = blockIdx.z, tid = threadIdx.x, tm = tid % 16, tn = tid / 16;
    const int rb = bounds[z], re = bounds[z + 1], r0 = rb + blockIdx.y * 64;
    if (r0 >= re) return;
    const int i0 = blockIdx.x * 128;
    for (int i = tid; i < 256; i += 128) lut[i] = g_lut4[i];
    const uint8_t* base = tab.down[z];
    // W item: pair p = tid >> 1, half h = tid & 1 (bytes 8h..8h+7 of the block: values 8h+i and 16+8h+i)
    const int p = tid >> 1, h = tid & 1, ra = i0 + 2 * p;
    uint16_t da, dbv;
    uint16_t qa[4], qb[4];
    uint4 xr[2];
    auto gload = [&](int k0) {
        const int kb = k0 >> 5;
        const uint8_t* ba = base + (size_t) ra * IQ4NL_ROW + kb * 18;
        const uint8_t* bb = ba + IQ4NL_ROW;
        da = ld16(ba); dbv = ld16(bb);
#pragma unroll
        for (int e = 0; e < 4; ++e) { qa[e] = ld16(ba + 2 + 8 * h + 2 * e); qb[e] = ld16(bb + 2 + 8 * h + 2 * e); }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int it = tid + 128 * i, n = it >> 2, q = it & 3, r = r0 + n;
            xr[i] = r < re ? *(const uint4*) (H16 + (size_t) r * NFF + k0 + 8 * q) : make_uint4(0, 0, 0, 0);
        }
    };
    auto lstore = [&]() {
        const h2 d2 = h2{__builtin_bit_cast(_Float16, da), __builtin_bit_cast(_Float16, dbv)};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t La = lut[(qa[i >> 1] >> (8 * (i & 1))) & 0xff], Lb = lut[(qb[i >> 1] >> (8 * (i & 1))) & 0xff];
            Ws[8 * h + i][p] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, __builtin_amdgcn_perm(Lb, La, 0x05040100u)) * d2);
            Ws[16 + 8 * h + i][p] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, __builtin_amdgcn_perm(Lb, La, 0x07060302u)) * d2);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int it = tid + 128 * i, n = it >> 2, q = it & 3;
            const uint32_t* x = (const uint32_t*) &xr[i];
#pragma unroll
            for (int e = 0; e < 4; ++e) Xs[4 * q + e][n] = x[e];
        }
    };
    Acc A;
    acc_zero(A);
    __syncthreads();
    gload(0);
    int step = 0;
    for (int k0 = 0; k0 < NFF; k0 += 32) {
        __syncthreads();
        lstore();
        __syncthreads();
        if (k0 + 32 < NFF) gload(k0 + 32);
        acc_step(A, Ws, Xs, tm, tn);
        if (++step == FL || k0 + 32 >= NFF) { step = 0; acc_flush(A); }
    }
#pragma unroll
    for (int n = 0; n < 8; ++n) {
        const int r = r0 + tn * 8 + n;
        if (r >= re) continue;
        float* o = Dm + (size_t) r * NE + i0 + tm * 8;
        *(float4*) o = make_float4(A.f[0][n][0], A.f[0][n][1], A.f[1][n][0], A.f[1][n][1]);
        *(float4*) (o + 4) = make_float4(A.f[2][n][0], A.f[2][n][1], A.f[3][n][0], A.f[3][n][1]);
    }
}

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
static uint16_t f2h_host(float f) { return __half_as_ushort(__float2half(f)); }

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
    const size_t gate_b = 640 * IQ3S_ROW, down_b = 2560 * IQ4NL_ROW;
    std::vector<uint8_t> gate, up, down;
    uint32_t tg = 0, tu = 0, td = 0;
    if (!gguf_lite::read(files, L + "ffn_gate_exps.weight", 0, gate_b * GMAX, gate, &tg) ||
        !gguf_lite::read(files, L + "ffn_up_exps.weight", 0, gate_b * GMAX, up, &tu) ||
        !gguf_lite::read(files, L + "ffn_down_exps.weight", 0, down_b * GMAX, down, &td)) {
        std::fprintf(stderr, "could not read layer %d experts\n", layer); return 1;
    }
    if (tg != T_IQ3S || tu != T_IQ3S || td != T_IQ4NL) { std::fprintf(stderr, "layer %d types %u/%u/%u, need IQ3_S/IQ4_NL\n", layer, tg, tu, td); return 1; }
    std::printf("pk16_moe: layer %d, 16 real experts (IQ3_S gate/up %zu B each, IQ4_NL down %zu B each)\n", layer, 2 * gate_b, down_b);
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
        CK(hipMemcpyToSymbol(HIP_SYMBOL(g_signlut), sl.data(), 256 * sizeof(uint4)));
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
        mmq::quantize(dX, d_tok + t_at[gi], dXq, T_IQ3S, NE, NE, g.nr, st);
        mmq::Product p;
        p.w = dgu; p.type = T_IQ3S; p.w_rows = 1280; p.w_cols = NE; p.expert_bytes = gub; p.n = (int) g.rows.size();
        p.xq = dXq; p.bounds = d_bounds + b_at[gi]; p.ids = d_ident; p.total_rows = g.nr; p.max_rows = g.maxr; p.dst = gu_out; p.ld_dst = 1280;
        ctx.run(p, st);
        mmq::swiglu(gu_out, h_out, g.nr, NFF, false, st);
    };
    auto mmq_dn = [&](size_t gi, const float* h_in, float* d_out) {
        const Grp& g = grps[gi];
        mmq::quantize(h_in, nullptr, dHq, T_IQ4NL, NFF, NFF, g.nr, st);
        mmq::Product p;
        p.w = dd; p.type = T_IQ4NL; p.w_rows = NE; p.w_cols = NFF; p.expert_bytes = down_b; p.n = (int) g.rows.size();
        p.xq = dHq; p.bounds = d_bounds + b_at[gi]; p.ids = d_ident; p.total_rows = g.nr; p.max_rows = g.maxr; p.dst = d_out; p.ld_dst = NE;
        ctx.run(p, st);
    };
    auto pk_gu = [&](size_t gi, float* gu_dbg) {
        const Grp& g = grps[gi];
        moe_gu_iq3s<1><<<dim3(10, (g.maxr + 63) / 64, (unsigned) g.rows.size()), 128, 0, st>>>(gt, dX16, d_tok + t_at[gi], d_bounds + b_at[gi], dH16, gu_dbg);
    };
    auto pk_dn = [&](size_t gi, float* d_out) {
        const Grp& g = grps[gi];
        moe_down_iq4nl<1><<<dim3(20, (g.maxr + 63) / 64, (unsigned) g.rows.size()), 128, 0, st>>>(dt, dH16, d_bounds + b_at[gi], d_out);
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
                deq_iq3s_f32<<<(1280 * 80 + 255) / 256, 256, 0, st>>>(gt.gate[e], 1280, wf);   // gate rows then up rows (contiguous)
                ref_gemm<<<r1 - r0, 256, 0, st>>>(dX, NE, d_tok + t_at[gi], wf, NE, 1280, GUr, 1280, r0, r1);
            }
            ref_swiglu<<<(g.nr * NFF + 255) / 256, 256, 0, st>>>(GUr, Hr, g.nr);
            for (size_t e = 0; e < g.rows.size(); ++e) {
                const int r0 = h_bounds[b_at[gi] + e], r1 = h_bounds[b_at[gi] + e + 1];
                deq_iq4nl_f32<<<(2560 * 20 + 255) / 256, 256, 0, st>>>(dt.down[e], 2560, wf);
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
