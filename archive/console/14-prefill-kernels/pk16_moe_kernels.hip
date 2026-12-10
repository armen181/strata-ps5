// pk16_moe_kernels.hip - PS5 (gfx1013) prompt expert products on packed FP16 (10-11 Nov 2026, investigations-2026-11-10/14).
//
// One MMQ group of the layer-major prefill (lm_experts): n <= 16 experts, rows sorted by expert (`bounds`, n + 1
// group-relative entries), row r of the group reads token row_tok[r] of the super-chunk's FP16 activations (mixed_h).
//   gate/up: the expert's gate and up i-quant blocks (IQ3_S, IQ3_XXS, IQ2_S) decoded straight into an FP16 LDS tile as
//            (gate j, up j) pairs, v_pk_fma_f16 with FP16 partial sums flushed to FP32 every 32 K, SwiGLU in the
//            epilogue: H16[r][j] = FP16(silu(g) * u) (640 halves a row).
//   down:    IQ4_NL or Q2_0 [2560 x 640] blocks decoded the same way, H16 rows in, FP32 Dm rows out (MMQ's layout).
// Weights are read through per-expert pointers (the group buffer's slots, or any other copy of the blobs).
// Numerics (pk16_moe, 10 Nov, real experts of layers 0, 1, 2, 12, 25, against FP32 dequant x FP32 activations):
// gate/up rel RMS error 9.6e-4, H 1.3e-3, chained down 1.4-1.6e-3; MMQ (q8_1 activations) 5.9e-3 / 8.5e-3 / 1.2e-2.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstring>

#include "iq_tables.hpp"

namespace ps5pk16moe {
typedef _Float16 h2 __attribute__((ext_vector_type(2)));
constexpr int NE = 2560, NFF = 640, GMAX = 16;
constexpr int T_IQ4NL = 20, T_IQ3S = 21;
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

// ---------------------------------------------------------------------------------------------- gate/up (i-quants)
// Tables (built on the host): grid16 = the 4 grid values of an IQ3_S / IQ3_XXS grid entry as FP16 (b0,b1 | b2,b3);
// iq2s_grid as bytes (IQ2_S, converted with the 0x64 bias trick); signlut[b] = the FP16 sign masks of the 8 bits of a
// sign byte as 4 dwords (bits 0,1 | 2,3 | 4,5 | 6,7); slut7[i] = signlut[ksigns_iq2xs[i]] (IQ3_XXS).
__device__ uint2 g_iq3s_grid16[512];
__device__ uint2 g_iq3xxs_grid16[256];
__device__ uint2 g_iq2s_grid[1024];
__device__ uint4 g_signlut[256];
__device__ uint4 g_slut7[128];
constexpr int T_IQ3XXS = 18, T_IQ2S = 22, T_Q20 = 42;
template <int TYPE> struct GuFmt;
template <> struct GuFmt<T_IQ3S> { static constexpr int BLK = 110; static constexpr int GRID = 512; static constexpr int SL = 256; };
template <> struct GuFmt<T_IQ3XXS> { static constexpr int BLK = 98; static constexpr int GRID = 256; static constexpr int SL = 128; };
template <> struct GuFmt<T_IQ2S> { static constexpr int BLK = 82; static constexpr int GRID = 1024; static constexpr int SL = 256; };
struct GuRaw { uint16_t d, a; uint32_t b; };   // per type: see gload

// one tile: 64 (gate j, up j) pairs x 64 rows x K 2560. grid (10, ceil(maxr/64), n). Writes H16[r][j] = silu(g) * u
// (FP16) and, when GU != nullptr, the FP32 gate/up outputs GU[r][j], GU[r][640 + j].
template <int TYPE, int FL>
__global__ __launch_bounds__(128) void moe_gu(GuTab tab, const uint16_t* __restrict__ X16,
                                             const int32_t* __restrict__ row_tok, const int32_t* __restrict__ bounds,
                                             uint16_t* __restrict__ H16, float* __restrict__ GU) {
    using F = GuFmt<TYPE>;
    constexpr size_t ROW = 10 * F::BLK;
    __shared__ __attribute__((aligned(16))) uint32_t Ws[32][68];
    __shared__ __attribute__((aligned(16))) uint32_t Xs[16][68];
    __shared__ uint2 grid[F::GRID];
    __shared__ uint4 slut[F::SL];
    __shared__ int32_t tok[64];
    const int z = blockIdx.z, tid = threadIdx.x, tm = tid % 16, tn = tid / 16;
    const int rb = bounds[z], re = bounds[z + 1], r0 = rb + blockIdx.y * 64;
    if (r0 >= re) return;
    const int j0 = blockIdx.x * 64;
    for (int i = tid; i < F::GRID; i += 128)
        grid[i] = TYPE == T_IQ3S ? g_iq3s_grid16[i] : TYPE == T_IQ3XXS ? g_iq3xxs_grid16[i] : g_iq2s_grid[i];
    for (int i = tid; i < F::SL; i += 128) slut[i] = TYPE == T_IQ3XXS ? g_slut7[i] : g_signlut[i];
    if (tid < 64) tok[tid] = r0 + tid < re ? row_tok[r0 + tid] : -1;
    const uint8_t* gbase = tab.gate[z];
    const uint8_t* ubase = tab.up[z];
    GuRaw rg[2], ru[2];
    uint4 xr[2];
    // the bytes an octet q (8 values) of sub-block ib needs, per type
    auto ldraw = [&](const uint8_t* b, int ib, int q, GuRaw& r) {
        r.d = ld16(b);
        if constexpr (TYPE == T_IQ3S) {
            r.a = ld16(b + 2 + 8 * ib + 2 * q);                                      // qs: two grid low bytes
            r.b = (uint32_t) b[66 + ib] | (uint32_t) b[74 + 4 * ib + q] << 8 | (uint32_t) b[106 + (ib >> 1)] << 16;   // qh, sign byte, scales
        } else if constexpr (TYPE == T_IQ3XXS) {
            r.a = ld16(b + 2 + 8 * ib + 2 * q);                                      // two grid bytes
            r.b = (uint32_t) ld16(b + 66 + 4 * ib) | (uint32_t) ld16(b + 68 + 4 * ib) << 16;   // scales and signs word
        } else {   // IQ2_S
            r.a = (uint16_t) (b[2 + 4 * ib + q] | (uint16_t) b[66 + ib] << 8);    // grid low byte, qh
            r.b = (uint32_t) b[34 + 4 * ib + q] | (uint32_t) b[74 + ib] << 8;     // sign byte, scales
        }
    };
    auto gload = [&](int k0) {
        const int sb = k0 >> 8, ib = (k0 >> 5) & 7;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int it = tid + 128 * i, p = it >> 2, q = it & 3, j = j0 + p;
            ldraw(gbase + (size_t) j * ROW + sb * F::BLK, ib, q, rg[i]);
            ldraw(ubase + (size_t) j * ROW + sb * F::BLK, ib, q, ru[i]);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int it = tid + 128 * i, n = it >> 2, q = it & 3, t = tok[n];
            xr[i] = t >= 0 ? *(const uint4*) (X16 + (size_t) t * NE + k0 + 8 * q) : make_uint4(0, 0, 0, 0);
        }
    };
    // 8 signed, scaled FP16 values of one row's octet, as 4 dwords (v0,v1) (v2,v3) (v4,v5) (v6,v7)
    auto dec = [&](const GuRaw& r, int ib, int q, uint32_t out[4]) {
        float db;
        uint2 v0, v1;
        uint4 m;
        if constexpr (TYPE == T_IQ3S) {
            const uint32_t qh = r.b & 0xff, sg = (r.b >> 8) & 0xff, sc = r.b >> 16;
            db = h2f_bits(r.d) * (float) (1 + 2 * ((sc >> (4 * (ib & 1))) & 15));
            v0 = grid[(r.a & 0xff) | (((qh >> (2 * q)) & 1) << 8)];
            v1 = grid[(r.a >> 8) | (((qh >> (2 * q + 1)) & 1) << 8)];
            m = slut[sg];
        } else if constexpr (TYPE == T_IQ3XXS) {
            db = h2f_bits(r.d) * (0.5f + (float) (r.b >> 28)) * 0.5f;
            v0 = grid[r.a & 0xff];
            v1 = grid[r.a >> 8];
            m = slut[(r.b >> (7 * q)) & 127];
        } else {   // IQ2_S: one 8-byte grid entry, bytes -> FP16 through the 1024 bias
            const uint32_t qh = r.a >> 8, sg = r.b & 0xff, sc = r.b >> 8;
            db = h2f_bits(r.d) * (0.5f + (float) ((sc >> (4 * (q >> 1))) & 15)) * 0.25f;
            const uint2 g = grid[(r.a & 0xff) | (((qh >> (2 * q)) & 3) << 8)];
            const h2 bias = h2{(_Float16) -1024.0f, (_Float16) -1024.0f};
            const uint32_t C = 0x64646464u;
            v0.x = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, __builtin_amdgcn_perm(C, g.x, 0x04010400u)) + bias);
            v0.y = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, __builtin_amdgcn_perm(C, g.x, 0x04030402u)) + bias);
            v1.x = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, __builtin_amdgcn_perm(C, g.y, 0x04010400u)) + bias);
            v1.y = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, __builtin_amdgcn_perm(C, g.y, 0x04030402u)) + bias);
            m = slut[sg];
        }
        const _Float16 dh = (_Float16) db;
        const h2 d2 = h2{dh, dh};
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

// ---------------------------------------------------------------------------------------------- down (IQ4_NL, Q2_0)
// lut4[b] = (FP16 kvalues_iq4nl[b & 15], FP16 kvalues_iq4nl[b >> 4]); q2lut[b] = the 4 Q2_0 values (code - 1) of byte b
__device__ uint32_t g_lut4[256];
__device__ uint2 g_q2lut[256];
// one tile: 128 output rows (64 pairs of adjacent rows) x 64 rows x K 640. grid (20, ceil(maxr/64), n).
template <int TYPE, int FL>
__global__ __launch_bounds__(128) void moe_down(DnTab tab, const uint16_t* __restrict__ H16,
                                               const int32_t* __restrict__ bounds, float* __restrict__ Dm) {
    constexpr size_t ROW = TYPE == T_IQ4NL ? IQ4NL_ROW : 180;
    __shared__ __attribute__((aligned(16))) uint32_t Ws[32][68];
    __shared__ __attribute__((aligned(16))) uint32_t Xs[16][68];
    __shared__ uint2 lut[256];
    const int z = blockIdx.z, tid = threadIdx.x, tm = tid % 16, tn = tid / 16;
    const int rb = bounds[z], re = bounds[z + 1], r0 = rb + blockIdx.y * 64;
    if (r0 >= re) return;
    const int i0 = blockIdx.x * 128;
    for (int i = tid; i < 256; i += 128) lut[i] = TYPE == T_IQ4NL ? make_uint2(g_lut4[i], 0) : g_q2lut[i];
    const uint8_t* base = tab.down[z];
    // W item: pair p = tid >> 1 (rows a, a + 1), half h = tid & 1
    //   IQ4_NL: bytes 8h..8h+7 of the 32-value block: values 8h+i (low nibbles) and 16+8h+i (high nibbles)
    //   Q2_0:   16 values (o + 16h .. +15) of the 64-value block, 4 code bytes
    const int p = tid >> 1, h = tid & 1, ra = i0 + 2 * p;
    uint16_t da, dbv;
    uint16_t qa[4], qb[4];
    uint4 xr[2];
    auto gload = [&](int k0) {
        const uint8_t *ba, *bb;
        if constexpr (TYPE == T_IQ4NL) {
            ba = base + (size_t) ra * ROW + (k0 >> 5) * 18;
            bb = ba + ROW;
#pragma unroll
            for (int e = 0; e < 4; ++e) { qa[e] = ld16(ba + 2 + 8 * h + 2 * e); qb[e] = ld16(bb + 2 + 8 * h + 2 * e); }
        } else {
            ba = base + (size_t) ra * ROW + (k0 >> 6) * 18;
            bb = ba + ROW;
            const int off = 2 + ((k0 & 63) >> 2) + 4 * h;
#pragma unroll
            for (int e = 0; e < 2; ++e) { qa[e] = ld16(ba + off + 2 * e); qb[e] = ld16(bb + off + 2 * e); }
        }
        da = ld16(ba); dbv = ld16(bb);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int it = tid + 128 * i, n = it >> 2, q = it & 3, r = r0 + n;
            xr[i] = r < re ? *(const uint4*) (H16 + (size_t) r * NFF + k0 + 8 * q) : make_uint4(0, 0, 0, 0);
        }
    };
    auto lstore = [&]() {
        const h2 d2 = h2{__builtin_bit_cast(_Float16, da), __builtin_bit_cast(_Float16, dbv)};
        if constexpr (TYPE == T_IQ4NL) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t La = lut[(qa[i >> 1] >> (8 * (i & 1))) & 0xff].x, Lb = lut[(qb[i >> 1] >> (8 * (i & 1))) & 0xff].x;
                Ws[8 * h + i][p] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, __builtin_amdgcn_perm(Lb, La, 0x05040100u)) * d2);
                Ws[16 + 8 * h + i][p] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, __builtin_amdgcn_perm(Lb, La, 0x07060302u)) * d2);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {   // code byte i: values 4i..4i+3 of the item's 16
                const uint2 La = lut[(qa[i >> 1] >> (8 * (i & 1))) & 0xff], Lb = lut[(qb[i >> 1] >> (8 * (i & 1))) & 0xff];
                const int k = 16 * h + 4 * i;
                Ws[k][p] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, __builtin_amdgcn_perm(Lb.x, La.x, 0x05040100u)) * d2);
                Ws[k + 1][p] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, __builtin_amdgcn_perm(Lb.x, La.x, 0x07060302u)) * d2);
                Ws[k + 2][p] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, __builtin_amdgcn_perm(Lb.y, La.y, 0x05040100u)) * d2);
                Ws[k + 3][p] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, __builtin_amdgcn_perm(Lb.y, La.y, 0x07060302u)) * d2);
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


// ---------------------------------------------------------------------------------------------- host tables
static uint16_t f2h_host(float f) {   // round to nearest even; the values here are small integers (exact)
    const _Float16 h = (_Float16) f;
    uint16_t b; std::memcpy(&b, &h, 2); return b;
}
struct Tables {
    uint2 g16[512], x16[256], g2[1024], q2[256];
    uint4 sl[256], s7[128];
    uint32_t l4[256];
    Tables() {
        for (int i = 0; i < 512; ++i) {
            const uint32_t g = h_iq3s_grid[i]; uint16_t v[4];
            for (int j = 0; j < 4; ++j) v[j] = f2h_host((float) ((g >> (8 * j)) & 0xff));
            g16[i] = make_uint2(v[0] | (uint32_t) v[1] << 16, v[2] | (uint32_t) v[3] << 16);
        }
        for (int i = 0; i < 256; ++i) {
            const uint32_t g = h_iq3xxs_grid[i]; uint16_t v[4];
            for (int j = 0; j < 4; ++j) v[j] = f2h_host((float) ((g >> (8 * j)) & 0xff));
            x16[i] = make_uint2(v[0] | (uint32_t) v[1] << 16, v[2] | (uint32_t) v[3] << 16);
        }
        for (int i = 0; i < 1024; ++i) g2[i] = make_uint2((uint32_t) h_iq2s_grid[i], (uint32_t) (h_iq2s_grid[i] >> 32));
        for (int b = 0; b < 256; ++b) {
            uint32_t m[4];
            for (int e = 0; e < 4; ++e) m[e] = ((b >> (2 * e)) & 1 ? 0x8000u : 0u) | ((b >> (2 * e + 1)) & 1 ? 0x80000000u : 0u);
            sl[b] = make_uint4(m[0], m[1], m[2], m[3]);
            l4[b] = f2h_host((float) h_kvalues_iq4nl[b & 15]) | (uint32_t) f2h_host((float) h_kvalues_iq4nl[b >> 4]) << 16;
            uint16_t v[4];
            for (int j = 0; j < 4; ++j) v[j] = f2h_host((float) (((b >> (2 * j)) & 3) - 1));
            q2[b] = make_uint2(v[0] | (uint32_t) v[1] << 16, v[2] | (uint32_t) v[3] << 16);
        }
        for (int i = 0; i < 128; ++i) s7[i] = sl[h_ksigns_iq2xs[i]];
    }
};
// once per process, on the caller's stream (ordered before the first kernel; the host tables are static)
static bool tables_once(hipStream_t s) {
    static Tables* t = nullptr;
    static bool ok = false;
    if (t) return ok;
    t = new Tables();
    ok = hipMemcpyToSymbolAsync(HIP_SYMBOL(g_iq3s_grid16), t->g16, sizeof t->g16, 0, hipMemcpyHostToDevice, s) == hipSuccess &&
         hipMemcpyToSymbolAsync(HIP_SYMBOL(g_iq3xxs_grid16), t->x16, sizeof t->x16, 0, hipMemcpyHostToDevice, s) == hipSuccess &&
         hipMemcpyToSymbolAsync(HIP_SYMBOL(g_iq2s_grid), t->g2, sizeof t->g2, 0, hipMemcpyHostToDevice, s) == hipSuccess &&
         hipMemcpyToSymbolAsync(HIP_SYMBOL(g_signlut), t->sl, sizeof t->sl, 0, hipMemcpyHostToDevice, s) == hipSuccess &&
         hipMemcpyToSymbolAsync(HIP_SYMBOL(g_slut7), t->s7, sizeof t->s7, 0, hipMemcpyHostToDevice, s) == hipSuccess &&
         hipMemcpyToSymbolAsync(HIP_SYMBOL(g_lut4), t->l4, sizeof t->l4, 0, hipMemcpyHostToDevice, s) == hipSuccess &&
         hipMemcpyToSymbolAsync(HIP_SYMBOL(g_q2lut), t->q2, sizeof t->q2, 0, hipMemcpyHostToDevice, s) == hipSuccess;
    return ok;
}
}  // namespace ps5pk16moe

// gate/up type (ggml id 18 IQ3_XXS, 21 IQ3_S, 22 IQ2_S) and down type (20 IQ4_NL, 42 Q2_0) covered
extern "C" bool strata_ps5_pk16_moe_types(int gu_type, int d_type) {
    return (gu_type == 18 || gu_type == 21 || gu_type == 22) && (d_type == 20 || d_type == 42);
}
extern "C" bool strata_ps5_pk16_moe_gu(int type, const uint8_t* const* gate, const uint8_t* const* up, int n,
                                       const uint16_t* X16, const int32_t* row_tok, const int32_t* bounds, int max_rows,
                                       uint16_t* H16, void* stream) {
    using namespace ps5pk16moe;
    const hipStream_t s = (hipStream_t) stream;
    if (n <= 0 || n > GMAX || max_rows <= 0 || ((uintptr_t) X16 & 15) || ((uintptr_t) H16 & 7) || !tables_once(s)) return false;
    GuTab t{};
    for (int z = 0; z < n; ++z) { t.gate[z] = gate[z]; t.up[z] = up[z]; }
    const dim3 grid(10, (unsigned) ((max_rows + 63) / 64), (unsigned) n);
    if (type == T_IQ3S) moe_gu<T_IQ3S, 1><<<grid, 128, 0, s>>>(t, X16, row_tok, bounds, H16, nullptr);
    else if (type == T_IQ3XXS) moe_gu<T_IQ3XXS, 1><<<grid, 128, 0, s>>>(t, X16, row_tok, bounds, H16, nullptr);
    else if (type == T_IQ2S) moe_gu<T_IQ2S, 1><<<grid, 128, 0, s>>>(t, X16, row_tok, bounds, H16, nullptr);
    else return false;
    return hipGetLastError() == hipSuccess;
}
extern "C" bool strata_ps5_pk16_moe_down(int type, const uint8_t* const* down, int n, const uint16_t* H16,
                                         const int32_t* bounds, int max_rows, float* Dm, void* stream) {
    using namespace ps5pk16moe;
    const hipStream_t s = (hipStream_t) stream;
    if (n <= 0 || n > GMAX || max_rows <= 0 || ((uintptr_t) H16 & 15) || ((uintptr_t) Dm & 15) || !tables_once(s)) return false;
    DnTab t{};
    for (int z = 0; z < n; ++z) t.down[z] = down[z];
    const dim3 grid(20, (unsigned) ((max_rows + 63) / 64), (unsigned) n);
    if (type == T_IQ4NL) moe_down<T_IQ4NL, 1><<<grid, 128, 0, s>>>(t, H16, bounds, Dm);
    else if (type == T_Q20) moe_down<T_Q20, 1><<<grid, 128, 0, s>>>(t, H16, bounds, Dm);
    else return false;
    return hipGetLastError() == hipSuccess;
}
