// ps5_bf16_mmv.hip - BF16-weight decode GEMV for gfx1013 (router, indexer projections): y[t][r] = W[r] . x[t].
//
// A wave owns R rows; its 32 lanes stride over K with 16-byte weight loads (8 BF16 = 8 exact FP32 by a shift).
// x (FP32, exact: the router's top-10 must not move) is staged in LDS in K chunks of at most 48 KB for all T rows,
// so every weight is read once from DRAM and every x element once from L2 per block. Each (row, t) sum is reduced
// over the 32 lanes in a fixed order. Another summation order than the engine's bf16_gemv_fp32_mmvf_multi
// (not bitwise).
#include <hip/hip_runtime.h>
#include <cstdint>

namespace ps5mmv {

template <int T, int R>
__global__ void __launch_bounds__(256) bf16_wpr_kernel(const uint16_t* __restrict__ W, const float* __restrict__ X,
                                                       int ldx, float* __restrict__ Y, int ldy, int n_in, int n_out,
                                                       int kc) {
    extern __shared__ __align__(16) float xs[];   // [T][kc]
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int r0 = (blockIdx.x * 8 + wave) * R;
    float acc[R][T];
#pragma unroll
    for (int i = 0; i < R; ++i)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[i][t] = 0.0f;
    for (int k0 = 0; k0 < n_in; k0 += kc) {
        const int kn = min(kc, n_in - k0);
        __syncthreads();
        for (int t = 0; t < T; ++t)
            for (int i = tid; i < kn / 4; i += 256)
                reinterpret_cast<float4*>(xs + t * kc)[i] = reinterpret_cast<const float4*>(X + (size_t) t * ldx + k0)[i];
        __syncthreads();
        for (int k = lane * 8; k < kn; k += 256) {
            float4 xa[T], xb[T];
#pragma unroll
            for (int t = 0; t < T; ++t) {
                xa[t] = *reinterpret_cast<const float4*>(xs + t * kc + k);
                xb[t] = *reinterpret_cast<const float4*>(xs + t * kc + k + 4);
            }
#pragma unroll
            for (int i = 0; i < R; ++i) {
                if (r0 + i >= n_out) break;
                const uint4 w = *reinterpret_cast<const uint4*>(W + (size_t) (r0 + i) * n_in + k0 + k);
                const float w0 = __uint_as_float(w.x << 16), w1 = __uint_as_float(w.x & 0xffff0000u);
                const float w2 = __uint_as_float(w.y << 16), w3 = __uint_as_float(w.y & 0xffff0000u);
                const float w4 = __uint_as_float(w.z << 16), w5 = __uint_as_float(w.z & 0xffff0000u);
                const float w6 = __uint_as_float(w.w << 16), w7 = __uint_as_float(w.w & 0xffff0000u);
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    float a = acc[i][t];
                    a = fmaf(w0, xa[t].x, a); a = fmaf(w1, xa[t].y, a); a = fmaf(w2, xa[t].z, a); a = fmaf(w3, xa[t].w, a);
                    a = fmaf(w4, xb[t].x, a); a = fmaf(w5, xb[t].y, a); a = fmaf(w6, xb[t].z, a); a = fmaf(w7, xb[t].w, a);
                    acc[i][t] = a;
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < R; ++i)
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = acc[i][t];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o);
            acc[i][t] = v;
        }
    if (lane == 0) {
#pragma unroll
        for (int i = 0; i < R; ++i)
            if (r0 + i < n_out)
#pragma unroll
                for (int t = 0; t < T; ++t) Y[(size_t) t * ldy + r0 + i] = acc[i][t];
    }
}

template <int T>
bool bf16_launch_t(const uint16_t* w, const float* x, int ldx, float* y, int ldy, int n_in, int n_out, hipStream_t s) {
    int kc = (48 * 1024 / 4) / T;
    kc -= kc % 256;
    if (kc > n_in) kc = n_in;
    if (kc < 256 || n_in % 256 != 0) return false;
    if (n_out > 2048) {
        constexpr int R = 2;
        const unsigned grid = (unsigned) ((n_out + 8 * R - 1) / (8 * R));
        hipLaunchKernelGGL((bf16_wpr_kernel<T, R>), dim3(grid), dim3(256), (size_t) T * kc * 4, s, w, x, ldx, y, ldy,
                           n_in, n_out, kc);
    } else {
        constexpr int R = 1;
        const unsigned grid = (unsigned) ((n_out + 8 * R - 1) / (8 * R));
        hipLaunchKernelGGL((bf16_wpr_kernel<T, R>), dim3(grid), dim3(256), (size_t) T * kc * 4, s, w, x, ldx, y, ldy,
                           n_in, n_out, kc);
    }
    return true;
}
inline bool bf16_mmv(const uint16_t* w, const float* x, int ldx, float* y, int ldy, int n_in, int n_out, int T,
                     hipStream_t s) {
    switch (T) {
        case 1: return bf16_launch_t<1>(w, x, ldx, y, ldy, n_in, n_out, s);
        case 2: return bf16_launch_t<2>(w, x, ldx, y, ldy, n_in, n_out, s);
        case 3: return bf16_launch_t<3>(w, x, ldx, y, ldy, n_in, n_out, s);
        case 4: return bf16_launch_t<4>(w, x, ldx, y, ldy, n_in, n_out, s);
        case 5: return bf16_launch_t<5>(w, x, ldx, y, ldy, n_in, n_out, s);
        case 6: return bf16_launch_t<6>(w, x, ldx, y, ldy, n_in, n_out, s);
        case 7: return bf16_launch_t<7>(w, x, ldx, y, ldy, n_in, n_out, s);
        case 8: return bf16_launch_t<8>(w, x, ldx, y, ldy, n_in, n_out, s);
    }
    return false;
}

}  // namespace ps5mmv
