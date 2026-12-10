// pk16_gemm.hip - PS5 (gfx1013) prompt GEMMs on packed FP16 (10-11 Nov 2026, investigations-2026-11-10/14).
//
// Y[t][n] = sum_k X[t][k] W[n][k]   X: T x K, W: N x K (row-major, 16-byte aligned rows), Y: T x ldy FP32, beta 0.
// Operands are FP16 (strata_ps5_pk16_f16) or BF16 (strata_ps5_pk16_bf16: converted to FP16 in the tile loaders; a
// BF16 value inside FP16's normal range converts exactly). v_pk_fma_f16 on a [k][row pair] x [k/2][token] LDS tile
// (op_sel broadcast of the token), FP16 partial sums flushed into FP32 every 32 K values.
// Numerics (pk16_dense, 10 Nov, T = 2048, against rocBLAS with FP32 accumulation): relative RMS error 8.4e-4, the
// same for every shape (FP16 rounding of products and of 32-term partial sums). NOT bitwise the FP32 paths.
// Returns false (nothing launched) for what it does not take: beta != 0, K % 32, unaligned X / W, empty shapes.
//
// 11 Nov: the FP32-accumulating twin, strata_ps5_fm32_f16 / strata_ps5_fm32_bf16 (tile32 below): the same loaders and
// LDS tile, but each product goes into an FP32 accumulator with v_fma_mix_f32 (FP16 operands, FP32 sum: an FP16 x
// FP16 product is exact in FP32, so the error is that of an FP32 GEMM on the same FP16 / BF16 values, as the PS5
// FP32-FMA tile and rocBLAS). One multiply-add per instruction instead of two. The pk16 kernels are unchanged.
#include <hip/hip_runtime.h>
#include <cstdint>

namespace ps5pk16 {
typedef _Float16 h2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ uint32_t bf2_to_h2(uint32_t b) {   // two BF16 -> two FP16 (round toward zero; exact for BF16)
    const float lo = __uint_as_float(b << 16), hi = __uint_as_float(b & 0xffff0000u);
    return __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(lo, hi));
}

template <int BM, int BN, int PM, int TN, bool BF16>
__global__ __launch_bounds__((BM / 2 / PM) * (BN / TN)) void tile(const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
                                                                float* __restrict__ Y, int T, int N, int K, int ldy) {
    constexpr int BK = 32, MP = BM / 2, TMC = MP / PM, TNC = BN / TN, NT = TMC * TNC;
    constexpr int WI = 2 * BM / NT, XI = BN * 4 / NT;
    static_assert(WI >= 1 && (2 * BM) % NT == 0 && (BN * 4) % NT == 0 && XI >= 1, "tile");
    __shared__ __attribute__((aligned(16))) uint32_t Ws[BK][MP + 4];
    __shared__ __attribute__((aligned(16))) uint32_t Xs[BK / 2][BN + 4];
    const int tid = threadIdx.x, tm = tid % TMC, tn = tid / TMC;
    const int n0 = blockIdx.x * BM, t0 = blockIdx.y * BN;
    uint4 wr[WI][2];
    uint4 xr[XI];
    auto gload = [&](int k0) {
#pragma unroll
        for (int i = 0; i < WI; ++i) {
            const int it = tid + i * NT, p = it >> 2, q = it & 3, ra = n0 + 2 * p;
            const uint4 z = make_uint4(0, 0, 0, 0);
            wr[i][0] = ra < N ? *(const uint4*) (W + (size_t) ra * K + k0 + 8 * q) : z;
            wr[i][1] = ra + 1 < N ? *(const uint4*) (W + (size_t) (ra + 1) * K + k0 + 8 * q) : z;
        }
#pragma unroll
        for (int i = 0; i < XI; ++i) {
            const int it = tid + i * NT, n = it >> 2, q = it & 3, t = t0 + n;
            xr[i] = t < T ? *(const uint4*) (X + (size_t) t * K + k0 + 8 * q) : make_uint4(0, 0, 0, 0);
        }
    };
    auto lstore = [&]() {
#pragma unroll
        for (int i = 0; i < WI; ++i) {
            const int it = tid + i * NT, p = it >> 2, q = it & 3;
            uint32_t A[4], B[4];
            *(uint4*) A = wr[i][0];
            *(uint4*) B = wr[i][1];
            if constexpr (BF16) {
#pragma unroll
                for (int j = 0; j < 4; ++j) { A[j] = bf2_to_h2(A[j]); B[j] = bf2_to_h2(B[j]); }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                Ws[8 * q + 2 * j][p] = __builtin_amdgcn_perm(B[j], A[j], 0x05040100u);
                Ws[8 * q + 2 * j + 1][p] = __builtin_amdgcn_perm(B[j], A[j], 0x07060302u);
            }
        }
#pragma unroll
        for (int i = 0; i < XI; ++i) {
            const int it = tid + i * NT, n = it >> 2, q = it & 3;
            uint32_t x[4];
            *(uint4*) x = xr[i];
#pragma unroll
            for (int j = 0; j < 4; ++j) Xs[4 * q + j][n] = BF16 ? bf2_to_h2(x[j]) : x[j];
        }
    };
    h2 acc[PM][TN];
    float fa[PM][TN][2];
#pragma unroll
    for (int p = 0; p < PM; ++p)
#pragma unroll
        for (int n = 0; n < TN; ++n) { acc[p][n] = h2{0, 0}; fa[p][n][0] = fa[p][n][1] = 0.f; }
    gload(0);
    for (int k0 = 0; k0 < K; k0 += BK) {
        __syncthreads();
        lstore();
        __syncthreads();
        if (k0 + BK < K) gload(k0 + BK);
#pragma unroll
        for (int kp = 0; kp < BK / 2; ++kp) {
            uint32_t xv[TN], w0[PM], w1[PM];
#pragma unroll
            for (int n = 0; n < TN; n += 4) *(uint4*) &xv[n] = *(const uint4*) &Xs[kp][tn * TN + n];
#pragma unroll
            for (int p = 0; p < PM; p += 4) {
                *(uint4*) &w0[p] = *(const uint4*) &Ws[2 * kp][tm * PM + p];
                *(uint4*) &w1[p] = *(const uint4*) &Ws[2 * kp + 1][tm * PM + p];
            }
#pragma unroll
            for (int p = 0; p < PM; ++p) {
                const h2 a = __builtin_bit_cast(h2, w0[p]);
#pragma unroll
                for (int n = 0; n < TN; ++n) acc[p][n] = __builtin_elementwise_fma(a, __builtin_bit_cast(h2, xv[n]).xx, acc[p][n]);
            }
#pragma unroll
            for (int p = 0; p < PM; ++p) {
                const h2 a = __builtin_bit_cast(h2, w1[p]);
#pragma unroll
                for (int n = 0; n < TN; ++n) acc[p][n] = __builtin_elementwise_fma(a, __builtin_bit_cast(h2, xv[n]).yy, acc[p][n]);
            }
        }
#pragma unroll
        for (int p = 0; p < PM; ++p)
#pragma unroll
            for (int n = 0; n < TN; ++n) {   // the FP32 flush, every 32 K values
                fa[p][n][0] += (float) acc[p][n].x;
                fa[p][n][1] += (float) acc[p][n].y;
                acc[p][n] = h2{0, 0};
            }
    }
#pragma unroll
    for (int n = 0; n < TN; ++n) {
        const int t = t0 + tn * TN + n;
        if (t >= T) continue;
#pragma unroll
        for (int p = 0; p < PM; ++p) {
            const int r = n0 + 2 * (tm * PM + p);
            if (r < N) Y[(size_t) t * ldy + r] = fa[p][n][0];
            if (r + 1 < N) Y[(size_t) t * ldy + r + 1] = fa[p][n][1];
        }
    }
}

// FP32 accumulation (v_fma_mix_f32): PM row pairs x TN tokens per thread, 2 * PM * TN FP32 accumulators
template <int BM, int BN, int PM, int TN, bool BF16>
__global__ __launch_bounds__((BM / 2 / PM) * (BN / TN)) void tile32(const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
                                                                  float* __restrict__ Y, int T, int N, int K, int ldy) {
    constexpr int BK = 32, MP = BM / 2, TMC = MP / PM, TNC = BN / TN, NT = TMC * TNC;
    constexpr int WI = 2 * BM / NT, XI = BN * 4 / NT;
    static_assert(WI >= 1 && (2 * BM) % NT == 0 && (BN * 4) % NT == 0 && XI >= 1, "tile");
    __shared__ __attribute__((aligned(16))) uint32_t Ws[BK][MP + 4];
    __shared__ __attribute__((aligned(16))) uint32_t Xs[BK / 2][BN + 4];
    const int tid = threadIdx.x, tm = tid % TMC, tn = tid / TMC;
    const int n0 = blockIdx.x * BM, t0 = blockIdx.y * BN;
    uint4 wr[WI][2];
    uint4 xr[XI];
    auto gload = [&](int k0) {
#pragma unroll
        for (int i = 0; i < WI; ++i) {
            const int it = tid + i * NT, p = it >> 2, q = it & 3, ra = n0 + 2 * p;
            const uint4 z = make_uint4(0, 0, 0, 0);
            wr[i][0] = ra < N ? *(const uint4*) (W + (size_t) ra * K + k0 + 8 * q) : z;
            wr[i][1] = ra + 1 < N ? *(const uint4*) (W + (size_t) (ra + 1) * K + k0 + 8 * q) : z;
        }
#pragma unroll
        for (int i = 0; i < XI; ++i) {
            const int it = tid + i * NT, n = it >> 2, q = it & 3, t = t0 + n;
            xr[i] = t < T ? *(const uint4*) (X + (size_t) t * K + k0 + 8 * q) : make_uint4(0, 0, 0, 0);
        }
    };
    auto lstore = [&]() {
#pragma unroll
        for (int i = 0; i < WI; ++i) {
            const int it = tid + i * NT, p = it >> 2, q = it & 3;
            uint32_t A[4], B[4];
            *(uint4*) A = wr[i][0];
            *(uint4*) B = wr[i][1];
            if constexpr (BF16) {
#pragma unroll
                for (int j = 0; j < 4; ++j) { A[j] = bf2_to_h2(A[j]); B[j] = bf2_to_h2(B[j]); }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                Ws[8 * q + 2 * j][p] = __builtin_amdgcn_perm(B[j], A[j], 0x05040100u);
                Ws[8 * q + 2 * j + 1][p] = __builtin_amdgcn_perm(B[j], A[j], 0x07060302u);
            }
        }
#pragma unroll
        for (int i = 0; i < XI; ++i) {
            const int it = tid + i * NT, n = it >> 2, q = it & 3;
            uint32_t x[4];
            *(uint4*) x = xr[i];
#pragma unroll
            for (int j = 0; j < 4; ++j) Xs[4 * q + j][n] = BF16 ? bf2_to_h2(x[j]) : x[j];
        }
    };
    float f[PM][2][TN];
#pragma unroll
    for (int p = 0; p < PM; ++p)
#pragma unroll
        for (int n = 0; n < TN; ++n) f[p][0][n] = f[p][1][n] = 0.f;
    gload(0);
    for (int k0 = 0; k0 < K; k0 += BK) {
        __syncthreads();
        lstore();
        __syncthreads();
        if (k0 + BK < K) gload(k0 + BK);
#pragma unroll
        for (int kp = 0; kp < BK / 2; ++kp) {
            uint32_t xv[TN], w0[PM], w1[PM];
#pragma unroll
            for (int n = 0; n < TN; n += 4) *(uint4*) &xv[n] = *(const uint4*) &Xs[kp][tn * TN + n];
#pragma unroll
            for (int p = 0; p < PM; p += 4) {
                *(uint4*) &w0[p] = *(const uint4*) &Ws[2 * kp][tm * PM + p];
                *(uint4*) &w1[p] = *(const uint4*) &Ws[2 * kp + 1][tm * PM + p];
            }
#pragma unroll
            for (int p = 0; p < PM; ++p) {
                const h2 a = __builtin_bit_cast(h2, w0[p]), b = __builtin_bit_cast(h2, w1[p]);
#pragma unroll
                for (int n = 0; n < TN; ++n) {
                    const h2 x = __builtin_bit_cast(h2, xv[n]);
                    f[p][0][n] = __builtin_fmaf((float) a.x, (float) x.x, f[p][0][n]);   // v_fma_mix_f32
                    f[p][1][n] = __builtin_fmaf((float) a.y, (float) x.x, f[p][1][n]);
                    f[p][0][n] = __builtin_fmaf((float) b.x, (float) x.y, f[p][0][n]);
                    f[p][1][n] = __builtin_fmaf((float) b.y, (float) x.y, f[p][1][n]);
                }
            }
        }
    }
#pragma unroll
    for (int n = 0; n < TN; ++n) {
        const int t = t0 + tn * TN + n;
        if (t >= T) continue;
#pragma unroll
        for (int p = 0; p < PM; ++p) {
            const int r = n0 + 2 * (tm * PM + p);
            if (r < N) Y[(size_t) t * ldy + r] = f[p][0][n];
            if (r + 1 < N) Y[(size_t) t * ldy + r + 1] = f[p][1][n];
        }
    }
}

// fm32 tile choice: 64 x 64 (64 threads) for N <= 128 and for the hyper-connection down shape (N = 320, K = 10240:
// 48 blocks of 128 x 128 would leave the 36 CUs half idle); 128 x 128 (256 threads) otherwise
template <bool BF16>
bool launch32(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
              void* stream, int variant = 0) {
    if (beta != 0.0f || T <= 0 || N <= 0 || K <= 0 || K % 32 != 0 || ldy < N || T > 0x7fffffff || N > 0x7fffffff ||
        K > 0x7fffffff || ldy > 0x7fffffff || (((uintptr_t) X | (uintptr_t) W) & 15) != 0)
        return false;
    const hipStream_t s = (hipStream_t) stream;
    const int v = variant ? variant : (N <= 128 || N * (T / 128 + 1) <= 3 * 128 * 36) ? 1 : 2;
    if (v == 1)
        tile32<64, 64, 4, 8, BF16><<<dim3((unsigned) ((N + 63) / 64), (unsigned) ((T + 63) / 64)), 64, 0, s>>>(
            X, W, Y, (int) T, (int) N, (int) K, (int) ldy);
    else if (v == 2)
        tile32<128, 128, 4, 8, BF16><<<dim3((unsigned) ((N + 127) / 128), (unsigned) ((T + 127) / 128)), 256, 0, s>>>(
            X, W, Y, (int) T, (int) N, (int) K, (int) ldy);
    else
        tile32<128, 64, 4, 8, BF16><<<dim3((unsigned) ((N + 127) / 128), (unsigned) ((T + 63) / 64)), 128, 0, s>>>(
            X, W, Y, (int) T, (int) N, (int) K, (int) ldy);
    return hipGetLastError() == hipSuccess;
}

template <bool BF16>
bool launch(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
            void* stream) {
    if (beta != 0.0f || T <= 0 || N <= 0 || K <= 0 || K % 32 != 0 || ldy < N || T > 0x7fffffff || N > 0x7fffffff ||
        K > 0x7fffffff || ldy > 0x7fffffff || (((uintptr_t) X | (uintptr_t) W) & 15) != 0)
        return false;
    const hipStream_t s = (hipStream_t) stream;
    if (N <= 128)   // pk16_dense: 64 x 64 is faster below 128 rows (N = 4: 0.59 against 0.75 ms; N = 128: 0.19 against 0.21)
        tile<64, 64, 4, 8, BF16><<<dim3((unsigned) ((N + 63) / 64), (unsigned) ((T + 63) / 64)), 64, 0, s>>>(
            X, W, Y, (int) T, (int) N, (int) K, (int) ldy);
    else
        tile<128, 128, 4, 8, BF16><<<dim3((unsigned) ((N + 127) / 128), (unsigned) ((T + 127) / 128)), 256, 0, s>>>(
            X, W, Y, (int) T, (int) N, (int) K, (int) ldy);
    return hipGetLastError() == hipSuccess;
}
}  // namespace ps5pk16

extern "C" bool strata_ps5_pk16_f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K,
                                    int64_t ldy, float beta, void* stream) {
    return ps5pk16::launch<false>(X, W, Y, T, N, K, ldy, beta, stream);
}
extern "C" bool strata_ps5_pk16_bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K,
                                     int64_t ldy, float beta, void* stream) {
    return ps5pk16::launch<true>(X, W, Y, T, N, K, ldy, beta, stream);
}
extern "C" bool strata_ps5_fm32_f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K,
                                    int64_t ldy, float beta, void* stream) {
    return ps5pk16::launch32<false>(X, W, Y, T, N, K, ldy, beta, stream);
}
extern "C" bool strata_ps5_fm32_bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K,
                                     int64_t ldy, float beta, void* stream) {
    return ps5pk16::launch32<true>(X, W, Y, T, N, K, ldy, beta, stream);
}
// bench only: a fixed fm32 tile (1: 64 x 64, 2: 128 x 128, 3: 128 x 64)
extern "C" bool strata_ps5_fm32_variant(bool bf16, int variant, const uint16_t* X, const uint16_t* W, float* Y, int64_t T,
                                        int64_t N, int64_t K, int64_t ldy, void* stream) {
    return bf16 ? ps5pk16::launch32<true>(X, W, Y, T, N, K, ldy, 0.f, stream, variant)
                : ps5pk16::launch32<false>(X, W, Y, T, N, K, ldy, 0.f, stream, variant);
}
