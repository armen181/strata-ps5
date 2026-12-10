// ps5_dense_mmv.hip - decode GEMV for gfx1013 (PS5) without int8 dot products.
//
// y[t][r] = sum_k W[r][k] * x[t][k] for T = 1..8 activation rows, W in the GGUF block layout (Q6_K, Q5_K, Q4_K,
// IQ4_XS; 256-weight super-blocks), x in FP32 as the engine holds it.
//
// Design ("row per lane"):
//   * one lane owns one output row; a wave owns 32 consecutive rows. A lane reads its row's super-blocks with
//     16-byte loads (unaligned is fine on gfx1013, checked by probe_isa.hip) and decodes every weight ONCE into
//     packed FP16 integers (v_perm_b32 with the 0x64 exponent byte, then one packed subtract: exact);
//   * x is staged once per block into LDS as FP16, scaled per row by a power of two (amax -> [2^11, 2^12)), so
//     every lane of a wave reads the same LDS address (a broadcast: no bank conflicts, no reuse problem);
//   * the products are v_fma_mix_f32 (FP16 inputs, exact product, FP32 accumulate) per 16-weight scale group,
//     then one FP32 FMA with the group's scale. No FP16 accumulation, no int8 emulation;
//   * K is split over KS waves of a block when n_out is small (KS in {1,2,4,8}); the KS partial sums are added
//     in a fixed order through LDS, so the result does not depend on timing.
// Numerics: products are exact; the only roundings are x -> FP16 (relative 2^-11, versus 2^-7..2^-8 for the
// engine's q8_1 activation image) and FP32 accumulation.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace ps5mmv {

constexpr int kThreads = 256;   // 8 waves of 32
constexpr uint32_t kMagic = 0x64646464u;

__device__ __forceinline__ uint32_t vperm(uint32_t hi, uint32_t lo, uint32_t sel) {
    return __builtin_amdgcn_perm(hi, lo, sel);
}
// four bytes b0..b3 (each < 256) -> two half2: (1024 + b0, 1024 + b1), (1024 + b2, 1024 + b3), then minus `off`
__device__ __forceinline__ void bytes_to_h2(uint32_t q, __half2 off, __half2& w01, __half2& w23) {
    uint32_t a = vperm(kMagic, q, 0x04010400u), b = vperm(kMagic, q, 0x04030402u);
    w01 = __hsub2(*reinterpret_cast<__half2*>(&a), off);
    w23 = __hsub2(*reinterpret_cast<__half2*>(&b), off);
}
template <int T>
__device__ __forceinline__ void mac4(float (&acc)[T], __half2 w01, __half2 w23, const __half* xq, int ldx) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const uint2 xv = *reinterpret_cast<const uint2*>(xq + t * ldx);
        const __half2 x01 = *reinterpret_cast<const __half2*>(&xv.x), x23 = *reinterpret_cast<const __half2*>(&xv.y);
        float a = acc[t];
        a = fmaf(__low2float(w01), __low2float(x01), a);
        a = fmaf(__high2float(w01), __high2float(x01), a);
        a = fmaf(__low2float(w23), __low2float(x23), a);
        a = fmaf(__high2float(w23), __high2float(x23), a);
        acc[t] = a;
    }
}
__device__ __forceinline__ uint32_t word(const uint4* v, int i) {
    const uint4 q = v[i >> 2];
    const int s = i & 3;
    return s == 0 ? q.x : s == 1 ? q.y : s == 2 ? q.z : q.w;
}
__device__ __forceinline__ int sbyte(const uint4& v, int i) {   // signed byte i of 16
    const uint32_t w = (i >> 2) == 0 ? v.x : (i >> 2) == 1 ? v.y : (i >> 2) == 2 ? v.z : v.w;
    return (int) (int8_t) (w >> (8 * (i & 3)));
}
__device__ __forceinline__ uint32_t ubyte(const uint4& v, int i) {
    const uint32_t w = (i >> 2) == 0 ? v.x : (i >> 2) == 1 ? v.y : (i >> 2) == 2 ? v.z : v.w;
    return (w >> (8 * (i & 3))) & 0xffu;
}
__device__ __forceinline__ uint4 ld16(const uint8_t* p) { return *reinterpret_cast<const uint4*>(p); }

// ------------------------------------------------------------------------------------------- the formats
// Each decoder processes one super-block of 256 weights of the lane's row against x[.][sb*256 ...] in LDS and adds
// into res[T]. xb points at xs + sb * 256 (row t at xb + t * ldx).
struct Q6K {
    static constexpr int kBytes = 210, kType = 14;
    static constexpr bool kNeedSum = false;
    template <int T>
    __device__ static __forceinline__ void sb(const uint8_t* __restrict__ b, const __half* xb, int ldx, const float* xsb, int lds, float (&res)[T]) {
        uint4 ql[8], qh[4];
#pragma unroll
        for (int i = 0; i < 8; ++i) ql[i] = ld16(b + 16 * i);
#pragma unroll
        for (int i = 0; i < 4; ++i) qh[i] = ld16(b + 128 + 16 * i);
        const uint4 sc = ld16(b + 192);
        const float d = __half2float(*reinterpret_cast<const __half*>(b + 208));
        const __half2 off = __half2half2(__float2half(1056.0f));   // 1024 + 32
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int s = 0; s < 4; ++s)
#pragma unroll
                for (int is = 0; is < 2; ++is) {
                    float acc[T];
#pragma unroll
                    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
#pragma unroll
                    for (int jj = 0; jj < 4; ++jj) {
                        const int j = 4 * is + jj;
                        const uint32_t A = word(ql, 16 * h + j), B = word(ql, 16 * h + 8 + j), H = word(qh, 8 * h + j);
                        uint32_t q;
                        if (s == 0) q = (A & 0x0F0F0F0Fu) | ((H << 4) & 0x30303030u);
                        else if (s == 1) q = (B & 0x0F0F0F0Fu) | ((H << 2) & 0x30303030u);
                        else if (s == 2) q = ((A >> 4) & 0x0F0F0F0Fu) | (H & 0x30303030u);
                        else q = ((B >> 4) & 0x0F0F0F0Fu) | ((H >> 2) & 0x30303030u);
                        __half2 w01, w23;
                        bytes_to_h2(q, off, w01, w23);
                        mac4<T>(acc, w01, w23, xb + 128 * h + 32 * s + 4 * j, ldx);
                    }
                    const float dsc = d * (float) sbyte(sc, 8 * h + is + 2 * s);
#pragma unroll
                    for (int t = 0; t < T; ++t) res[t] = fmaf(dsc, acc[t], res[t]);
                }
    }
};

// Q4_K / Q5_K 6-bit scale and min of sub-block j (0..7), ggml get_scale_min_k4
__device__ __forceinline__ void scale_min_k4(int j, const uint4& s, float& sc, float& m) {
    if (j < 4) {
        sc = (float) (ubyte(s, j) & 63u);
        m = (float) (ubyte(s, j + 4) & 63u);
    } else {
        sc = (float) ((ubyte(s, j + 4) & 0xFu) | ((ubyte(s, j - 4) >> 6) << 4));
        m = (float) ((ubyte(s, j + 4) >> 4) | ((ubyte(s, j) >> 6) << 4));
    }
}
// Q4_K: w = d*sc*q - dmin*m, q 4 bits. Sub-block 2c: low nibbles of qs[32c..32c+31]; 2c+1: high nibbles.
struct Q4K {
    static constexpr int kBytes = 144, kType = 12;
    static constexpr bool kNeedSum = true;
    template <int T>
    __device__ static __forceinline__ void sb(const uint8_t* __restrict__ b, const __half* xb, int ldx, const float* xsb, int lds, float (&res)[T]) {
        const uint32_t dm = *reinterpret_cast<const uint32_t*>(b);
        const float d = __half2float(__ushort_as_half((unsigned short) (dm & 0xffffu)));
        const float dmin = __half2float(__ushort_as_half((unsigned short) (dm >> 16)));
        const uint4 scl = make_uint4(*reinterpret_cast<const uint32_t*>(b + 4), *reinterpret_cast<const uint32_t*>(b + 8),
                                     *reinterpret_cast<const uint32_t*>(b + 12), 0u);
        uint4 qs[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) qs[i] = ld16(b + 16 + 16 * i);
        const __half2 off = __half2half2(__float2half(1024.0f));
#pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            const int c = sub >> 1, hi = sub & 1;
            float acc[T];
#pragma unroll
            for (int t = 0; t < T; ++t) acc[t] = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t v = word(qs, 8 * c + j);
                const uint32_t q = hi ? ((v >> 4) & 0x0F0F0F0Fu) : (v & 0x0F0F0F0Fu);
                __half2 w01, w23;
                bytes_to_h2(q, off, w01, w23);
                mac4<T>(acc, w01, w23, xb + 32 * sub + 4 * j, ldx);
            }
            float sc, m;
            scale_min_k4(sub, scl, sc, m);
            const float ds = d * sc, dm_ = -dmin * m;
#pragma unroll
            for (int t = 0; t < T; ++t)   // the min term: sum(x) of the sub-block, made once per block in LDS
                res[t] = fmaf(ds, acc[t], fmaf(dm_, xsb[t * lds + sub], res[t]));
        }
    }
};
// Q5_K: as Q4_K with a fifth bit from qh[l] bit (sub-block index).
struct Q5K {
    static constexpr int kBytes = 176, kType = 13;
    static constexpr bool kNeedSum = true;
    template <int T>
    __device__ static __forceinline__ void sb(const uint8_t* __restrict__ b, const __half* xb, int ldx, const float* xsb, int lds, float (&res)[T]) {
        const uint32_t dm = *reinterpret_cast<const uint32_t*>(b);
        const float d = __half2float(__ushort_as_half((unsigned short) (dm & 0xffffu)));
        const float dmin = __half2float(__ushort_as_half((unsigned short) (dm >> 16)));
        const uint4 scl = make_uint4(*reinterpret_cast<const uint32_t*>(b + 4), *reinterpret_cast<const uint32_t*>(b + 8),
                                     *reinterpret_cast<const uint32_t*>(b + 12), 0u);
        uint4 qh[2], qs[8];
        qh[0] = ld16(b + 16); qh[1] = ld16(b + 32);
#pragma unroll
        for (int i = 0; i < 8; ++i) qs[i] = ld16(b + 48 + 16 * i);
        const __half2 off = __half2half2(__float2half(1024.0f));
#pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            const int c = sub >> 1, hi = sub & 1;
            float acc[T];
#pragma unroll
            for (int t = 0; t < T; ++t) acc[t] = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t v = word(qs, 8 * c + j), H = word(qh, j);
                const uint32_t lo4 = hi ? ((v >> 4) & 0x0F0F0F0Fu) : (v & 0x0F0F0F0Fu);
                const uint32_t q = lo4 | (((H >> sub) & 0x01010101u) << 4);
                __half2 w01, w23;
                bytes_to_h2(q, off, w01, w23);
                mac4<T>(acc, w01, w23, xb + 32 * sub + 4 * j, ldx);
            }
            float sc, m;
            scale_min_k4(sub, scl, sc, m);
            const float ds = d * sc, dm_ = -dmin * m;
#pragma unroll
            for (int t = 0; t < T; ++t)   // the min term: sum(x) of the sub-block, made once per block in LDS
                res[t] = fmaf(ds, acc[t], fmaf(dm_, xsb[t * lds + sub], res[t]));
        }
    }
};
// IQ4_XS: w = d * (ls - 32) * kvalues[q], sub-block ib of 32: low nibbles of qs[16ib..16ib+15] -> weights 0..15,
// high nibbles -> 16..31. The codebook (+128, so unsigned) through v_perm_b32: 4 perms for 8 nibbles.
struct IQ4XS {
    static constexpr int kBytes = 136, kType = 23;
    static constexpr bool kNeedSum = false;
    template <int T>
    __device__ static __forceinline__ void sb(const uint8_t* __restrict__ b, const __half* xb, int ldx, const float* xsb, int lds, float (&res)[T]) {
        // kvalues_iq4nl + 128: 1 24 45 63 79 93 106 118 129 141 153 166 181 197 217 241
        const uint32_t t0 = 0x3F2D1801u, t1 = 0x766A5D4Fu, t2 = 0xA6998D81u, t3 = 0xF1D9C5B5u;
        const uint32_t h0 = *reinterpret_cast<const uint32_t*>(b);   // d | scales_h
        const float d = __half2float(__ushort_as_half((unsigned short) (h0 & 0xffffu)));
        const uint32_t sh = h0 >> 16;
        const uint32_t sl = *reinterpret_cast<const uint32_t*>(b + 4);
        uint4 qs[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) qs[i] = ld16(b + 8 + 16 * i);
        const __half2 off = __half2half2(__float2half(1152.0f));   // 1024 + 128
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = (int) (((sl >> (8 * (ib / 2) + 4 * (ib % 2))) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4));
            float acc[T];
#pragma unroll
            for (int t = 0; t < T; ++t) acc[t] = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t v = word(qs, 4 * ib + j);
#pragma unroll
                for (int half_ = 0; half_ < 2; ++half_) {
                    const uint32_t n = half_ ? ((v >> 4) & 0x0F0F0F0Fu) : (v & 0x0F0F0F0Fu);
                    // byte lookup: index n (0..15) per byte -> table byte
                    const uint32_t lo = vperm(t1, t0, n & 0x07070707u), hi8 = vperm(t3, t2, n & 0x07070707u);
                    const uint32_t q = vperm(hi8, lo, 0x03020100u | ((n & 0x08080808u) >> 1));
                    __half2 w01, w23;
                    bytes_to_h2(q, off, w01, w23);
                    mac4<T>(acc, w01, w23, xb + 32 * ib + 16 * half_ + 4 * j, ldx);
                }
            }
            const float dl = d * (float) (ls - 32);
#pragma unroll
            for (int t = 0; t < T; ++t) res[t] = fmaf(dl, acc[t], res[t]);
        }
    }
};

// ------------------------------------------------------------------------------------------- the kernel
template <typename F, int T>
__global__ void __launch_bounds__(kThreads) rpl_kernel(const uint8_t* __restrict__ W, const float* __restrict__ X,
                                                       int ldx_in, float* __restrict__ Y, int ldy, int n_in, int n_out,
                                                       int KS) {
    extern __shared__ __align__(16) uint8_t smem[];
    __half* xs = reinterpret_cast<__half*>(smem);   // [T][n_in]
    __shared__ float s_scale[T], s_inv[T];
    __shared__ unsigned s_amax[T];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int RG = 8 / KS, g = wave / KS, p = wave - g * KS;
    if (tid < T) s_amax[tid] = 0u;
    __syncthreads();
    const int n4 = n_in >> 2;
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float m = 0.0f;
        const float4* xr = reinterpret_cast<const float4*>(X + (size_t) t * ldx_in);
        for (int i = tid; i < n4; i += kThreads) {
            const float4 v = xr[i];
            m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o));
        if (lane == 0) atomicMax(&s_amax[t], __float_as_uint(m));
    }
    __syncthreads();
    if (tid < T) {
        const float a = __uint_as_float(s_amax[tid]);
        int e = 0;
        if (a > 0.0f && a < 3.0e38f) (void) frexpf(a, &e);   // a = f * 2^e, f in [0.5, 1)
        const float sc = ldexpf(1.0f, 12 - e);               // amax -> [2^11, 2^12)
        s_scale[tid] = sc;
        s_inv[tid] = 1.0f / sc;
    }
    __syncthreads();
    // per-32 sums of the FP16 x (Q4_K / Q5_K min terms), after xs: [T][n_in / 32]
    float* xsum = reinterpret_cast<float*>(smem + (size_t) T * n_in * 2);
    const int lds32 = n_in >> 5;
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float sc = s_scale[t];
        const float4* xr = reinterpret_cast<const float4*>(X + (size_t) t * ldx_in);
        for (int i = tid; i < n4; i += kThreads) {   // n4 % 64 == 0: every wave pass is whole, 8 lanes a 32-block
            const float4 v = xr[i];
            const __half2 a = __floats2half2_rn(v.x * sc, v.y * sc), b = __floats2half2_rn(v.z * sc, v.w * sc);
            uint2 u;
            u.x = *reinterpret_cast<const uint32_t*>(&a);
            u.y = *reinterpret_cast<const uint32_t*>(&b);
            *reinterpret_cast<uint2*>(xs + (size_t) t * n_in + 4 * i) = u;
            if (F::kNeedSum) {
                float s4 = (__low2float(a) + __high2float(a)) + (__low2float(b) + __high2float(b));
                s4 += __shfl_xor(s4, 1);
                s4 += __shfl_xor(s4, 2);
                s4 += __shfl_xor(s4, 4);
                if ((i & 7) == 0) xsum[t * lds32 + (i >> 3)] = s4;
            }
        }
    }
    __syncthreads();
    const int r = blockIdx.x * (RG * 32) + g * 32 + lane;
    const int nsb = n_in >> 8;
    const int sb0 = (p * nsb) / KS, sb1 = ((p + 1) * nsb) / KS;
    float res[T];
#pragma unroll
    for (int t = 0; t < T; ++t) res[t] = 0.0f;
    if (r < n_out) {
        const uint8_t* wr = W + (size_t) r * (size_t) nsb * F::kBytes;
        for (int sb = sb0; sb < sb1; ++sb)
            F::template sb<T>(wr + (size_t) sb * F::kBytes, xs + sb * 256, n_in, xsum + sb * 8, lds32, res);
    }
    if (KS > 1) {
        __syncthreads();   // xs is free now: the partial sums go there, [p-1][g][lane][t]
        float* red = reinterpret_cast<float*>(smem);
        if (p > 0) {
#pragma unroll
            for (int t = 0; t < T; ++t) red[(((p - 1) * RG + g) * 32 + lane) * T + t] = res[t];
        }
        __syncthreads();
        if (p == 0) {
            for (int q = 1; q < KS; ++q)
#pragma unroll
                for (int t = 0; t < T; ++t) res[t] += red[(((q - 1) * RG + g) * 32 + lane) * T + t];
        }
    }
    if (p == 0 && r < n_out) {
#pragma unroll
        for (int t = 0; t < T; ++t) Y[(size_t) t * ldy + r] = res[t] * s_inv[t];
    }
}

template <typename F>
__host__ int bytes_per_row(int n_in) { return (n_in / 256) * F::kBytes; }

// The launch: 8 waves a block, KS waves on one group of 32 rows. Returns false (nothing launched) when the shape
// is not handled (n_in % 256, LDS too small for T rows of x, T outside 1..8).
template <typename F, int T>
bool launch_t(const void* w, const float* x, int ldx, float* y, int ldy, int n_in, int n_out, int ks, hipStream_t s) {
    const size_t xs_bytes = (size_t) T * n_in * 2 + (F::kNeedSum ? (size_t) T * (n_in / 32) * 4 : 0),
                 red_bytes = (size_t) 7 * 32 * T * 4;
    const size_t lds = xs_bytes > red_bytes ? xs_bytes : red_bytes;
    if (lds > 60 * 1024) return false;
    const int rows_per_block = (8 / ks) * 32;
    const unsigned grid = (unsigned) ((n_out + rows_per_block - 1) / rows_per_block);
    hipLaunchKernelGGL((rpl_kernel<F, T>), dim3(grid), dim3(kThreads), lds, s, (const uint8_t*) w, x, ldx, y, ldy, n_in,
                       n_out, ks);
    return true;
}
// KS from the shape: enough waves for the 72 SIMDs, at least 2 super-blocks a wave
inline int pick_ks(int n_in, int n_out) {
    const int groups = (n_out + 31) / 32, nsb = n_in / 256;
    int ks = 1;
    while (ks < 8 && groups * ks < 576 && nsb / (ks * 2) >= 2) ks *= 2;
    return ks;
}
template <typename F>
bool launch_f(const void* w, const float* x, int ldx, float* y, int ldy, int n_in, int n_out, int T, int ks,
              hipStream_t s) {
    if (n_in % 256 != 0 || n_out <= 0 || ldx % 4 != 0) return false;
    if (ks <= 0) ks = pick_ks(n_in, n_out);
    switch (T) {
        case 1: return launch_t<F, 1>(w, x, ldx, y, ldy, n_in, n_out, ks, s);
        case 2: return launch_t<F, 2>(w, x, ldx, y, ldy, n_in, n_out, ks, s);
        case 3: return launch_t<F, 3>(w, x, ldx, y, ldy, n_in, n_out, ks, s);
        case 4: return launch_t<F, 4>(w, x, ldx, y, ldy, n_in, n_out, ks, s);
        case 5: return launch_t<F, 5>(w, x, ldx, y, ldy, n_in, n_out, ks, s);
        case 6: return launch_t<F, 6>(w, x, ldx, y, ldy, n_in, n_out, ks, s);
        case 7: return launch_t<F, 7>(w, x, ldx, y, ldy, n_in, n_out, ks, s);
        case 8: return launch_t<F, 8>(w, x, ldx, y, ldy, n_in, n_out, ks, s);
    }
    return false;
}

// Entry point. ggml_type 14 Q6_K, 13 Q5_K, 12 Q4_K, 23 IQ4_XS. x: T rows of n_in floats, row stride ldx; y: T rows of
// n_out floats, row stride ldy. ks <= 0 picks the K split. Returns false when it launched nothing.
inline bool dense_mmv(int ggml_type, const void* w, const float* x, int ldx, float* y, int ldy, int n_in, int n_out,
                      int T, hipStream_t s, int ks = 0) {
    switch (ggml_type) {
        case 14: return launch_f<Q6K>(w, x, ldx, y, ldy, n_in, n_out, T, ks, s);
        case 13: return launch_f<Q5K>(w, x, ldx, y, ldy, n_in, n_out, T, ks, s);
        case 12: return launch_f<Q4K>(w, x, ldx, y, ldy, n_in, n_out, T, ks, s);
        case 23: return launch_f<IQ4XS>(w, x, ldx, y, ldy, n_in, n_out, T, ks, s);
    }
    return false;
}

// ============================================================================================= "row per quad"
// Four lanes own one row: lane q of the quad owns slot q (64 weights) of every super-block, so a wave owns 8 rows and
// one load instruction touches 8 rows instead of 32; the next super-block's bytes are loaded while the current one is
// computed (two register sets). The quad's four partial sums are added at the end (xor 1, then xor 2).
namespace quad {
struct Q6K {
    static constexpr int kBytes = 210;
    static constexpr bool kNeedSum = false;
    struct R { uint4 a, b, h; uint2 sc; uint32_t d; };
    __device__ static __forceinline__ R load(const uint8_t* __restrict__ sb, int q) {
        const int h = q >> 1, a = q & 1;
        R r;
        r.a = ld16(sb + 64 * h + 16 * a);
        r.b = ld16(sb + 64 * h + 32 + 16 * a);
        r.h = ld16(sb + 128 + 32 * h + 16 * a);
        r.sc = *reinterpret_cast<const uint2*>(sb + 192 + 8 * h);
        r.d = *reinterpret_cast<const unsigned short*>(sb + 208);
        return r;
    }
    template <int T>
    __device__ static __forceinline__ void compute(const R& r, int q, const __half* xb, int ldx, const float*, int,
                                                   float (&res)[T]) {
        const int h = q >> 1, a = q & 1;
        const float d = __half2float(__ushort_as_half((unsigned short) r.d));
        const __half2 off = __half2half2(__float2half(1056.0f));
        const uint32_t A[4] = {r.a.x, r.a.y, r.a.z, r.a.w}, B[4] = {r.b.x, r.b.y, r.b.z, r.b.w},
                       H[4] = {r.h.x, r.h.y, r.h.z, r.h.w};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            float acc[T];
#pragma unroll
            for (int t = 0; t < T; ++t) acc[t] = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t v;
                if (s == 0) v = (A[j] & 0x0F0F0F0Fu) | ((H[j] << 4) & 0x30303030u);
                else if (s == 1) v = (B[j] & 0x0F0F0F0Fu) | ((H[j] << 2) & 0x30303030u);
                else if (s == 2) v = ((A[j] >> 4) & 0x0F0F0F0Fu) | (H[j] & 0x30303030u);
                else v = ((B[j] >> 4) & 0x0F0F0F0Fu) | ((H[j] >> 2) & 0x30303030u);
                __half2 w01, w23;
                bytes_to_h2(v, off, w01, w23);
                mac4<T>(acc, w01, w23, xb + 128 * h + 32 * s + 16 * a + 4 * j, ldx);
            }
            // scale sc[8h + a + 2s]: byte (a + 2s) of the 8 loaded
            const int bi = a + 2 * s;
            const uint32_t sw = bi < 4 ? r.sc.x : r.sc.y;
            const float dsc = d * (float) (int) (int8_t) (sw >> (8 * (bi & 3)));
#pragma unroll
            for (int t = 0; t < T; ++t) res[t] = fmaf(dsc, acc[t], res[t]);
        }
    }
};
// Q4_K / Q5_K slot q = 64-chunk q: sub-blocks 2q (low nibbles) and 2q+1 (high nibbles) of qs[32q .. 32q+31]
template <bool FIVE>
struct QK45 {
    static constexpr int kBytes = FIVE ? 176 : 144;
    static constexpr bool kNeedSum = true;
    struct R { uint4 q0, q1, h0, h1; uint32_t dm, s0, s1, s2; };
    __device__ static __forceinline__ R load(const uint8_t* __restrict__ sb, int q) {
        R r;
        const uint8_t* qs = sb + (FIVE ? 48 : 16) + 32 * q;
        r.q0 = ld16(qs);
        r.q1 = ld16(qs + 16);
        if (FIVE) { r.h0 = ld16(sb + 16); r.h1 = ld16(sb + 32); }
        r.dm = *reinterpret_cast<const uint32_t*>(sb);
        r.s0 = *reinterpret_cast<const uint32_t*>(sb + 4);
        r.s1 = *reinterpret_cast<const uint32_t*>(sb + 8);
        r.s2 = *reinterpret_cast<const uint32_t*>(sb + 12);
        return r;
    }
    template <int T>
    __device__ static __forceinline__ void compute(const R& r, int q, const __half* xb, int ldx, const float* xsb,
                                                   int lds, float (&res)[T]) {
        const float d = __half2float(__ushort_as_half((unsigned short) (r.dm & 0xffffu)));
        const float dmin = __half2float(__ushort_as_half((unsigned short) (r.dm >> 16)));
        const uint4 scl = make_uint4(r.s0, r.s1, r.s2, 0u);
        const __half2 off = __half2half2(__float2half(1024.0f));
        const uint32_t Q[8] = {r.q0.x, r.q0.y, r.q0.z, r.q0.w, r.q1.x, r.q1.y, r.q1.z, r.q1.w};
        const uint32_t H[8] = {r.h0.x, r.h0.y, r.h0.z, r.h0.w, r.h1.x, r.h1.y, r.h1.z, r.h1.w};
#pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            const int sub = 2 * q + hi;
            float acc[T];
#pragma unroll
            for (int t = 0; t < T; ++t) acc[t] = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t v = hi ? ((Q[j] >> 4) & 0x0F0F0F0Fu) : (Q[j] & 0x0F0F0F0Fu);
                if (FIVE) v |= ((H[j] >> sub) & 0x01010101u) << 4;
                __half2 w01, w23;
                bytes_to_h2(v, off, w01, w23);
                mac4<T>(acc, w01, w23, xb + 32 * sub + 4 * j, ldx);
            }
            float sc, m;
            scale_min_k4(sub, scl, sc, m);
            const float ds = d * sc, dm_ = -dmin * m;
#pragma unroll
            for (int t = 0; t < T; ++t) res[t] = fmaf(ds, acc[t], fmaf(dm_, xsb[t * lds + sub], res[t]));
        }
    }
};
struct IQ4XS {
    static constexpr int kBytes = 136;
    static constexpr bool kNeedSum = false;
    struct R { uint4 q0, q1; uint32_t h0, sl; };
    __device__ static __forceinline__ R load(const uint8_t* __restrict__ sb, int q) {
        R r;
        r.q0 = ld16(sb + 8 + 32 * q);
        r.q1 = ld16(sb + 8 + 32 * q + 16);
        r.h0 = *reinterpret_cast<const uint32_t*>(sb);
        r.sl = *reinterpret_cast<const uint32_t*>(sb + 4);
        return r;
    }
    template <int T>
    __device__ static __forceinline__ void compute(const R& r, int q, const __half* xb, int ldx, const float*, int,
                                                   float (&res)[T]) {
        const uint32_t t0 = 0x3F2D1801u, t1 = 0x766A5D4Fu, t2 = 0xA6998D81u, t3 = 0xF1D9C5B5u;
        const float d = __half2float(__ushort_as_half((unsigned short) (r.h0 & 0xffffu)));
        const uint32_t sh = r.h0 >> 16;
        const __half2 off = __half2half2(__float2half(1152.0f));
        const uint32_t Q[8] = {r.q0.x, r.q0.y, r.q0.z, r.q0.w, r.q1.x, r.q1.y, r.q1.z, r.q1.w};
#pragma unroll
        for (int k2 = 0; k2 < 2; ++k2) {
            const int ib = 2 * q + k2;
            const int ls = (int) (((r.sl >> (8 * (ib / 2) + 4 * (ib % 2))) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4));
            float acc[T];
#pragma unroll
            for (int t = 0; t < T; ++t) acc[t] = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t v = Q[4 * k2 + j];
#pragma unroll
                for (int hf = 0; hf < 2; ++hf) {
                    const uint32_t n = hf ? ((v >> 4) & 0x0F0F0F0Fu) : (v & 0x0F0F0F0Fu);
                    const uint32_t lo = vperm(t1, t0, n & 0x07070707u), hi8 = vperm(t3, t2, n & 0x07070707u);
                    const uint32_t qv = vperm(hi8, lo, 0x03020100u | ((n & 0x08080808u) >> 1));
                    __half2 w01, w23;
                    bytes_to_h2(qv, off, w01, w23);
                    mac4<T>(acc, w01, w23, xb + 32 * ib + 16 * hf + 4 * j, ldx);
                }
            }
            const float dl = d * (float) (ls - 32);
#pragma unroll
            for (int t = 0; t < T; ++t) res[t] = fmaf(dl, acc[t], res[t]);
        }
    }
};
}  // namespace quad

template <typename F, int T>
__global__ void __launch_bounds__(kThreads) rpq_kernel(const uint8_t* __restrict__ W, const float* __restrict__ X,
                                                       int ldx_in, float* __restrict__ Y, int ldy, int n_in, int n_out,
                                                       int KS) {
    extern __shared__ __align__(16) uint8_t smem[];
    __half* xs = reinterpret_cast<__half*>(smem);
    __shared__ float s_scale[T], s_inv[T];
    __shared__ unsigned s_amax[T];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, q = lane & 3;
    const int RG = 8 / KS, g = wave / KS, p = wave - g * KS;
    const int r = (blockIdx.x * RG + g) * 8 + (lane >> 2);
    const int nsb = n_in >> 8;
    const int sb0 = (p * nsb) / KS, sb1 = ((p + 1) * nsb) / KS;
    const bool live = r < n_out && sb0 < sb1;
    const uint8_t* wr = W + (size_t) (r < n_out ? r : 0) * (size_t) nsb * F::kBytes;
    typename F::R cur;
    if (live) cur = F::load(wr + (size_t) sb0 * F::kBytes, q);   // the first weights are in flight during the staging
    if (tid < T) s_amax[tid] = 0u;
    __syncthreads();
    const int n4 = n_in >> 2;
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float m = 0.0f;
        const float4* xr = reinterpret_cast<const float4*>(X + (size_t) t * ldx_in);
        for (int i = tid; i < n4; i += kThreads) {
            const float4 v = xr[i];
            m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o));
        if (lane == 0) atomicMax(&s_amax[t], __float_as_uint(m));
    }
    __syncthreads();
    if (tid < T) {
        const float a = __uint_as_float(s_amax[tid]);
        int e = 0;
        if (a > 0.0f && a < 3.0e38f) (void) frexpf(a, &e);
        const float sc = ldexpf(1.0f, 12 - e);
        s_scale[tid] = sc;
        s_inv[tid] = 1.0f / sc;
    }
    __syncthreads();
    float* xsum = reinterpret_cast<float*>(smem + (size_t) T * n_in * 2);
    const int lds32 = n_in >> 5;
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float sc = s_scale[t];
        const float4* xr = reinterpret_cast<const float4*>(X + (size_t) t * ldx_in);
        for (int i = tid; i < n4; i += kThreads) {
            const float4 v = xr[i];
            const __half2 a = __floats2half2_rn(v.x * sc, v.y * sc), b = __floats2half2_rn(v.z * sc, v.w * sc);
            uint2 u;
            u.x = *reinterpret_cast<const uint32_t*>(&a);
            u.y = *reinterpret_cast<const uint32_t*>(&b);
            *reinterpret_cast<uint2*>(xs + (size_t) t * n_in + 4 * i) = u;
            if (F::kNeedSum) {
                float s4 = (__low2float(a) + __high2float(a)) + (__low2float(b) + __high2float(b));
                s4 += __shfl_xor(s4, 1);
                s4 += __shfl_xor(s4, 2);
                s4 += __shfl_xor(s4, 4);
                if ((i & 7) == 0) xsum[t * lds32 + (i >> 3)] = s4;
            }
        }
    }
    __syncthreads();
    float res[T];
#pragma unroll
    for (int t = 0; t < T; ++t) res[t] = 0.0f;
    if (live) {
        for (int sb = sb0; sb < sb1; ++sb) {
            typename F::R nxt = cur;
            if (sb + 1 < sb1) nxt = F::load(wr + (size_t) (sb + 1) * F::kBytes, q);
            F::template compute<T>(cur, q, xs + sb * 256, n_in, xsum + sb * 8, lds32, res);
            cur = nxt;
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        res[t] += __shfl_xor(res[t], 1);
        res[t] += __shfl_xor(res[t], 2);
    }
    if (KS > 1) {
        __syncthreads();
        float* red = reinterpret_cast<float*>(smem);
        if (p > 0 && q == 0) {
#pragma unroll
            for (int t = 0; t < T; ++t) red[(((p - 1) * RG + g) * 8 + (lane >> 2)) * T + t] = res[t];
        }
        __syncthreads();
        if (p == 0) {
            for (int k = 1; k < KS; ++k)
#pragma unroll
                for (int t = 0; t < T; ++t) res[t] += red[(((k - 1) * RG + g) * 8 + (lane >> 2)) * T + t];
        }
    }
    if (p == 0 && q == 0 && r < n_out) {
#pragma unroll
        for (int t = 0; t < T; ++t) Y[(size_t) t * ldy + r] = res[t] * s_inv[t];
    }
}

template <typename F, int T>
bool launch_q(const void* w, const float* x, int ldx, float* y, int ldy, int n_in, int n_out, int ks, hipStream_t s) {
    const size_t xs_bytes = (size_t) T * n_in * 2 + (F::kNeedSum ? (size_t) T * (n_in / 32) * 4 : 0),
                 red_bytes = (size_t) 7 * 8 * T * 4;
    const size_t lds = xs_bytes > red_bytes ? xs_bytes : red_bytes;
    if (lds > 60 * 1024) return false;
    const int rows_per_block = (8 / ks) * 8;
    const unsigned grid = (unsigned) ((n_out + rows_per_block - 1) / rows_per_block);
    hipLaunchKernelGGL((rpq_kernel<F, T>), dim3(grid), dim3(kThreads), lds, s, (const uint8_t*) w, x, ldx, y, ldy, n_in,
                       n_out, ks);
    return true;
}
inline int pick_ks_q(int n_in, int n_out) {
    const int groups = (n_out + 7) / 8, nsb = n_in / 256;
    int ks = 1;
    while (ks < 8 && groups * ks < 1152 && nsb / (ks * 2) >= 2) ks *= 2;
    return ks;
}
template <typename F>
bool launch_fq(const void* w, const float* x, int ldx, float* y, int ldy, int n_in, int n_out, int T, int ks,
               hipStream_t s) {
    if (n_in % 256 != 0 || n_out <= 0 || ldx % 4 != 0) return false;
    if (ks <= 0) ks = pick_ks_q(n_in, n_out);
    switch (T) {
        case 1: return launch_q<F, 1>(w, x, ldx, y, ldy, n_in, n_out, ks, s);
        case 2: return launch_q<F, 2>(w, x, ldx, y, ldy, n_in, n_out, ks, s);
        case 3: return launch_q<F, 3>(w, x, ldx, y, ldy, n_in, n_out, ks, s);
        case 4: return launch_q<F, 4>(w, x, ldx, y, ldy, n_in, n_out, ks, s);
        case 5: return launch_q<F, 5>(w, x, ldx, y, ldy, n_in, n_out, ks, s);
        case 6: return launch_q<F, 6>(w, x, ldx, y, ldy, n_in, n_out, ks, s);
        case 7: return launch_q<F, 7>(w, x, ldx, y, ldy, n_in, n_out, ks, s);
        case 8: return launch_q<F, 8>(w, x, ldx, y, ldy, n_in, n_out, ks, s);
    }
    return false;
}
inline bool dense_mmv_q(int ggml_type, const void* w, const float* x, int ldx, float* y, int ldy, int n_in, int n_out,
                        int T, hipStream_t s, int ks = 0) {
    switch (ggml_type) {
        case 14: return launch_fq<quad::Q6K>(w, x, ldx, y, ldy, n_in, n_out, T, ks, s);
        case 13: return launch_fq<quad::QK45<true>>(w, x, ldx, y, ldy, n_in, n_out, T, ks, s);
        case 12: return launch_fq<quad::QK45<false>>(w, x, ldx, y, ldy, n_in, n_out, T, ks, s);
        case 23: return launch_fq<quad::IQ4XS>(w, x, ldx, y, ldy, n_in, n_out, T, ks, s);
    }
    return false;
}

// ============================================================================================= v3: "rows per quad"
// As rpq, plus: R rows per quad lane share every x read; x is read from LDS 8 halves at a time (ds_read_b128) from a
// padded layout (8 halves of padding every 2^PS halves) in which the four slots of a quad hit four different banks;
// each group's weights are decoded once into FP16 pairs before the T activation rows are applied.
namespace v3 {
template <int PS> __host__ __device__ __forceinline__ int phys(int k) { return k + 8 * (k >> PS); }
struct Q6K {
    static constexpr int kBytes = 210, kPS = 7, kGroups = 4, kLen = 16;
    static constexpr bool kNeedSum = false;
    using R = quad::Q6K::R;
    __device__ static __forceinline__ R load(const uint8_t* __restrict__ sb, int q) { return quad::Q6K::load(sb, q); }
    __device__ static __forceinline__ __half2 off() { return __half2half2(__float2half(1056.0f)); }
    __device__ static __forceinline__ int k0(int q, int g) { return 128 * (q >> 1) + 32 * g + 16 * (q & 1); }
    __device__ static __forceinline__ uint32_t word(const R& r, int, int g, int j) {
        const uint32_t A = j == 0 ? r.a.x : j == 1 ? r.a.y : j == 2 ? r.a.z : r.a.w;
        const uint32_t B = j == 0 ? r.b.x : j == 1 ? r.b.y : j == 2 ? r.b.z : r.b.w;
        const uint32_t H = j == 0 ? r.h.x : j == 1 ? r.h.y : j == 2 ? r.h.z : r.h.w;
        if (g == 0) return (A & 0x0F0F0F0Fu) | ((H << 4) & 0x30303030u);
        if (g == 1) return (B & 0x0F0F0F0Fu) | ((H << 2) & 0x30303030u);
        if (g == 2) return ((A >> 4) & 0x0F0F0F0Fu) | (H & 0x30303030u);
        return ((B >> 4) & 0x0F0F0F0Fu) | ((H >> 2) & 0x30303030u);
    }
    // res += mul * acc + add * xsum(group)
    __device__ static __forceinline__ void scale(const R& r, int q, int g, float& mul, float& add, int& sub) {
        const int bi = (q & 1) + 2 * g;
        const uint32_t sw = bi < 4 ? r.sc.x : r.sc.y;
        mul = __half2float(__ushort_as_half((unsigned short) r.d)) * (float) (int) (int8_t) (sw >> (8 * (bi & 3)));
        add = 0.0f;
        sub = 0;
    }
};
template <bool FIVE>
struct QK45 {
    static constexpr int kBytes = FIVE ? 176 : 144, kPS = 6, kGroups = 2, kLen = 32;
    static constexpr bool kNeedSum = true;
    using R = typename quad::QK45<FIVE>::R;
    __device__ static __forceinline__ R load(const uint8_t* __restrict__ sb, int q) { return quad::QK45<FIVE>::load(sb, q); }
    __device__ static __forceinline__ __half2 off() { return __half2half2(__float2half(1024.0f)); }
    __device__ static __forceinline__ int k0(int q, int g) { return 64 * q + 32 * g; }
    __device__ static __forceinline__ uint32_t word(const R& r, int q, int g, int j) {
        const uint4 qq = j < 4 ? r.q0 : r.q1;
        const int jj = j & 3;
        const uint32_t Q = jj == 0 ? qq.x : jj == 1 ? qq.y : jj == 2 ? qq.z : qq.w;
        uint32_t v = g ? ((Q >> 4) & 0x0F0F0F0Fu) : (Q & 0x0F0F0F0Fu);
        if (FIVE) {
            const uint4 hh = j < 4 ? r.h0 : r.h1;
            const uint32_t H = jj == 0 ? hh.x : jj == 1 ? hh.y : jj == 2 ? hh.z : hh.w;
            v |= ((H >> (2 * q + g)) & 0x01010101u) << 4;
        }
        return v;
    }
    __device__ static __forceinline__ void scale(const R& r, int q, int g, float& mul, float& add, int& sub) {
        const float d = __half2float(__ushort_as_half((unsigned short) (r.dm & 0xffffu)));
        const float dmin = __half2float(__ushort_as_half((unsigned short) (r.dm >> 16)));
        float sc, m;
        sub = 2 * q + g;
        scale_min_k4(sub, make_uint4(r.s0, r.s1, r.s2, 0u), sc, m);
        mul = d * sc;
        add = -dmin * m;
    }
};
struct IQ4XS {
    static constexpr int kBytes = 136, kPS = 6, kGroups = 2, kLen = 32;
    static constexpr bool kNeedSum = false;
    using R = quad::IQ4XS::R;
    __device__ static __forceinline__ R load(const uint8_t* __restrict__ sb, int q) { return quad::IQ4XS::load(sb, q); }
    __device__ static __forceinline__ __half2 off() { return __half2half2(__float2half(1152.0f)); }
    __device__ static __forceinline__ int k0(int q, int g) { return 64 * q + 32 * g; }
    __device__ static __forceinline__ uint32_t word(const R& r, int, int g, int j) {
        const uint4 qq = g ? r.q1 : r.q0;
        const int jj = j & 3;
        const uint32_t v = jj == 0 ? qq.x : jj == 1 ? qq.y : jj == 2 ? qq.z : qq.w;
        const uint32_t n = j >= 4 ? ((v >> 4) & 0x0F0F0F0Fu) : (v & 0x0F0F0F0Fu);
        const uint32_t t0 = 0x3F2D1801u, t1 = 0x766A5D4Fu, t2 = 0xA6998D81u, t3 = 0xF1D9C5B5u;
        const uint32_t lo = vperm(t1, t0, n & 0x07070707u), hi8 = vperm(t3, t2, n & 0x07070707u);
        return vperm(hi8, lo, 0x03020100u | ((n & 0x08080808u) >> 1));
    }
    __device__ static __forceinline__ void scale(const R& r, int q, int g, float& mul, float& add, int& sub) {
        const int ib = 2 * q + g;
        const uint32_t sh = r.h0 >> 16;
        const int ls = (int) (((r.sl >> (8 * (ib / 2) + 4 * (ib % 2))) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4));
        mul = __half2float(__ushort_as_half((unsigned short) (r.h0 & 0xffffu))) * (float) (ls - 32);
        add = 0.0f;
        sub = 0;
    }
};

template <typename F, int T, int RR>
__device__ __forceinline__ void compute_sb(const typename F::R (&reg)[RR], int q, const __half* xb, int ldx,
                                           const float* xsb, int lds32, float (&res)[RR][T]) {
    const __half2 off = F::off();
#pragma unroll
    for (int g = 0; g < F::kGroups; ++g) {
        __half2 w[RR][F::kLen / 2];
#pragma unroll
        for (int i = 0; i < RR; ++i)
#pragma unroll
            for (int j = 0; j < F::kLen / 4; ++j) bytes_to_h2(F::word(reg[i], q, g, j), off, w[i][2 * j], w[i][2 * j + 1]);
        const __half* xg = xb + phys<F::kPS>(F::k0(q, g));
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float acc[RR];
#pragma unroll
            for (int i = 0; i < RR; ++i) acc[i] = 0.0f;
#pragma unroll
            for (int c = 0; c < F::kLen / 8; ++c) {
                const uint4 xv = *reinterpret_cast<const uint4*>(xg + t * ldx + 8 * c);
                const __half2* x2 = reinterpret_cast<const __half2*>(&xv);
#pragma unroll
                for (int i = 0; i < RR; ++i)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        acc[i] = fmaf(__low2float(w[i][4 * c + e]), __low2float(x2[e]), acc[i]);
                        acc[i] = fmaf(__high2float(w[i][4 * c + e]), __high2float(x2[e]), acc[i]);
                    }
            }
#pragma unroll
            for (int i = 0; i < RR; ++i) {
                float mul, add;
                int sub;
                F::scale(reg[i], q, g, mul, add, sub);
                res[i][t] = F::kNeedSum ? fmaf(mul, acc[i], fmaf(add, xsb[t * lds32 + sub], res[i][t]))
                                        : fmaf(mul, acc[i], res[i][t]);
            }
        }
    }
}

template <typename F, int T, int RR>
__global__ void __launch_bounds__(kThreads) kernel(const uint8_t* __restrict__ W, const float* __restrict__ X, int ldx_in,
                                                   float* __restrict__ Y, int ldy, int n_in, int n_out, int KS) {
    extern __shared__ __align__(16) uint8_t smem[];
    __half* xs = reinterpret_cast<__half*>(smem);
    __shared__ float s_scale[T], s_inv[T];
    __shared__ unsigned s_amax[T];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, q = lane & 3;
    const int RG = 8 / KS, g = wave / KS, p = wave - g * KS;
    const int rbase = (blockIdx.x * RG + g) * (8 * RR) + (lane >> 2) * RR;   // this lane's RR consecutive rows
    const int nsb = n_in >> 8;
    const int sb0 = (p * nsb) / KS, sb1 = ((p + 1) * nsb) / KS;
    const int ldp = phys<F::kPS>(n_in);   // padded row stride of xs
    const size_t row_bytes = (size_t) nsb * F::kBytes;
    typename F::R cur[RR];
#pragma unroll
    for (int i = 0; i < RR; ++i) {
        const int r = rbase + i < n_out ? rbase + i : n_out - 1;
        if (sb0 < sb1) cur[i] = F::load(W + (size_t) r * row_bytes + (size_t) sb0 * F::kBytes, q);
    }
    if (tid < T) s_amax[tid] = 0u;
    __syncthreads();
    const int n4 = n_in >> 2;
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float m = 0.0f;
        const float4* xr = reinterpret_cast<const float4*>(X + (size_t) t * ldx_in);
        for (int i = tid; i < n4; i += kThreads) {
            const float4 v = xr[i];
            m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o));
        if (lane == 0) atomicMax(&s_amax[t], __float_as_uint(m));
    }
    __syncthreads();
    if (tid < T) {
        const float a = __uint_as_float(s_amax[tid]);
        int e = 0;
        if (a > 0.0f && a < 3.0e38f) (void) frexpf(a, &e);
        const float sc = ldexpf(1.0f, 12 - e);
        s_scale[tid] = sc;
        s_inv[tid] = 1.0f / sc;
    }
    __syncthreads();
    float* xsum = reinterpret_cast<float*>(smem + (size_t) T * ldp * 2);
    const int lds32 = n_in >> 5;
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float sc = s_scale[t];
        const float4* xr = reinterpret_cast<const float4*>(X + (size_t) t * ldx_in);
        for (int i = tid; i < n4; i += kThreads) {
            const float4 v = xr[i];
            const __half2 a = __floats2half2_rn(v.x * sc, v.y * sc), b = __floats2half2_rn(v.z * sc, v.w * sc);
            uint2 u;
            u.x = *reinterpret_cast<const uint32_t*>(&a);
            u.y = *reinterpret_cast<const uint32_t*>(&b);
            *reinterpret_cast<uint2*>(xs + (size_t) t * ldp + phys<F::kPS>(4 * i)) = u;
            if (F::kNeedSum) {
                float s4 = (__low2float(a) + __high2float(a)) + (__low2float(b) + __high2float(b));
                s4 += __shfl_xor(s4, 1);
                s4 += __shfl_xor(s4, 2);
                s4 += __shfl_xor(s4, 4);
                if ((i & 7) == 0) xsum[t * lds32 + (i >> 3)] = s4;
            }
        }
    }
    __syncthreads();
    float res[RR][T];
#pragma unroll
    for (int i = 0; i < RR; ++i)
#pragma unroll
        for (int t = 0; t < T; ++t) res[i][t] = 0.0f;
    if (rbase < n_out) {
        for (int sb = sb0; sb < sb1; ++sb) {
            typename F::R nxt[RR];
#pragma unroll
            for (int i = 0; i < RR; ++i) nxt[i] = cur[i];
            if (sb + 1 < sb1) {
#pragma unroll
                for (int i = 0; i < RR; ++i) {
                    const int r = rbase + i < n_out ? rbase + i : n_out - 1;
                    nxt[i] = F::load(W + (size_t) r * row_bytes + (size_t) (sb + 1) * F::kBytes, q);
                }
            }
            compute_sb<F, T, RR>(cur, q, xs + (size_t) sb * phys<F::kPS>(256), ldp, xsum + sb * 8, lds32, res);
#pragma unroll
            for (int i = 0; i < RR; ++i) cur[i] = nxt[i];
        }
    }
#pragma unroll
    for (int i = 0; i < RR; ++i)
#pragma unroll
        for (int t = 0; t < T; ++t) {
            res[i][t] += __shfl_xor(res[i][t], 1);
            res[i][t] += __shfl_xor(res[i][t], 2);
        }
    if (KS > 1) {
        __syncthreads();
        float* red = reinterpret_cast<float*>(smem);
        const int slot = ((g * 8 + (lane >> 2)) * RR) * T;   // [p-1][RG*8*RR*T]
        if (p > 0 && q == 0) {
#pragma unroll
            for (int i = 0; i < RR; ++i)
#pragma unroll
                for (int t = 0; t < T; ++t) red[(p - 1) * (RG * 8 * RR * T) + slot + i * T + t] = res[i][t];
        }
        __syncthreads();
        if (p == 0) {
            for (int k = 1; k < KS; ++k)
#pragma unroll
                for (int i = 0; i < RR; ++i)
#pragma unroll
                    for (int t = 0; t < T; ++t) res[i][t] += red[(k - 1) * (RG * 8 * RR * T) + slot + i * T + t];
        }
    }
    if (p == 0 && q == 0) {
#pragma unroll
        for (int i = 0; i < RR; ++i)
            if (rbase + i < n_out)
#pragma unroll
                for (int t = 0; t < T; ++t) Y[(size_t) t * ldy + rbase + i] = res[i][t] * s_inv[t];
    }
}

template <typename F, int T, int RR>
bool launch(const void* w, const float* x, int ldx, float* y, int ldy, int n_in, int n_out, int ks, hipStream_t s) {
    const size_t xs_bytes = (size_t) T * phys<F::kPS>(n_in) * 2 + (F::kNeedSum ? (size_t) T * (n_in / 32) * 4 : 0),
                 red_bytes = (size_t) 7 * 8 * RR * T * 4;
    const size_t lds = xs_bytes > red_bytes ? xs_bytes : red_bytes;
    if (lds > 64 * 1024 - 256) return false;
    const int rows_per_block = (8 / ks) * 8 * RR;
    const unsigned grid = (unsigned) ((n_out + rows_per_block - 1) / rows_per_block);
    hipLaunchKernelGGL((kernel<F, T, RR>), dim3(grid), dim3(kThreads), lds, s, (const uint8_t*) w, x, ldx, y, ldy, n_in,
                       n_out, ks);
    return true;
}
inline int pick_ks(int n_in, int n_out, int rr) {
    const int groups = (n_out + 8 * rr - 1) / (8 * rr), nsb = n_in / 256;
    int ks = 1;
    while (ks < 8 && groups * ks < 1152 && nsb / (ks * 2) >= 2) ks *= 2;
    return ks;
}
template <typename F, int RR>
bool launch_f(const void* w, const float* x, int ldx, float* y, int ldy, int n_in, int n_out, int T, int ks, hipStream_t s) {
    if (n_in % 256 != 0 || n_out <= 0 || ldx % 4 != 0) return false;
    if (ks <= 0) ks = pick_ks(n_in, n_out, RR);
    switch (T) {
        case 1: return launch<F, 1, RR>(w, x, ldx, y, ldy, n_in, n_out, ks, s);
        case 2: return launch<F, 2, RR>(w, x, ldx, y, ldy, n_in, n_out, ks, s);
        case 3: return launch<F, 3, RR>(w, x, ldx, y, ldy, n_in, n_out, ks, s);
        case 4: return launch<F, 4, RR>(w, x, ldx, y, ldy, n_in, n_out, ks, s);
        case 5: return launch<F, 5, RR>(w, x, ldx, y, ldy, n_in, n_out, ks, s);
        case 6: return launch<F, 6, RR>(w, x, ldx, y, ldy, n_in, n_out, ks, s);
        case 7: return launch<F, 7, RR>(w, x, ldx, y, ldy, n_in, n_out, ks, s);
        case 8: return launch<F, 8, RR>(w, x, ldx, y, ldy, n_in, n_out, ks, s);
    }
    return false;
}
template <int RR>
bool mmv(int ggml_type, const void* w, const float* x, int ldx, float* y, int ldy, int n_in, int n_out, int T,
         hipStream_t s, int ks = 0) {
    switch (ggml_type) {
        case 14: return launch_f<Q6K, RR>(w, x, ldx, y, ldy, n_in, n_out, T, ks, s);
        case 13: return launch_f<QK45<true>, RR>(w, x, ldx, y, ldy, n_in, n_out, T, ks, s);
        case 12: return launch_f<QK45<false>, RR>(w, x, ldx, y, ldy, n_in, n_out, T, ks, s);
        case 23: return launch_f<IQ4XS, RR>(w, x, ldx, y, ldy, n_in, n_out, T, ks, s);
    }
    return false;
}
}  // namespace v3

// ============================================================================================= v4: K split over blocks
// For long rows (n_in 6144): block (tile, p) owns 64*RR rows and K part p (of KS); it stages only its part of x, writes
// its partial sums to `part`, and the last block of a tile to finish (an atomic counter, reset by that block) adds the
// KS parts in the order p = 0..KS-1, so the result does not depend on timing. KS = 1 writes y directly.
namespace v4 {
using v3::phys;
template <typename F, int T, int RR>
__global__ void __launch_bounds__(kThreads) kernel(const uint8_t* __restrict__ W, const float* __restrict__ X, int ldx_in,
                                                   float* __restrict__ Y, int ldy, int n_in, int n_out, int KS,
                                                   float* __restrict__ part, unsigned* __restrict__ cnt) {
    extern __shared__ __align__(16) uint8_t smem[];
    __half* xs = reinterpret_cast<__half*>(smem);
    __shared__ float s_scale[T], s_inv[T];
    __shared__ unsigned s_amax[T];
    __shared__ int s_last;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, q = lane & 3;
    const int tile = blockIdx.x / KS, p = blockIdx.x - tile * KS;
    const int rbase = tile * (64 * RR) + (wave * 8 + (lane >> 2)) * RR;
    const int nsb = n_in >> 8;
    const int sb0 = (p * nsb) / KS, sb1 = ((p + 1) * nsb) / KS, nk = (sb1 - sb0) * 256, k0 = sb0 * 256;
    const int ldp = phys<F::kPS>(nk);
    const size_t row_bytes = (size_t) nsb * F::kBytes;
    typename F::R cur[RR];
#pragma unroll
    for (int i = 0; i < RR; ++i) {
        const int r = rbase + i < n_out ? rbase + i : n_out - 1;
        cur[i] = F::load(W + (size_t) r * row_bytes + (size_t) sb0 * F::kBytes, q);
    }
    // the scale of x row t is a power of two per K part: each part's partial sums are scaled back before they are
    // added, so the parts need not agree (and no block reads more of x than its part)
    if (tid < T) s_amax[tid] = 0u;
    __syncthreads();
    const int n4 = nk >> 2;
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float m = 0.0f;
        const float4* xr = reinterpret_cast<const float4*>(X + (size_t) t * ldx_in + k0);
        for (int i = tid; i < n4; i += kThreads) {
            const float4 v = xr[i];
            m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o));
        if (lane == 0) atomicMax(&s_amax[t], __float_as_uint(m));
    }
    __syncthreads();
    if (tid < T) {
        const float a = __uint_as_float(s_amax[tid]);
        int e = 0;
        if (a > 0.0f && a < 3.0e38f) (void) frexpf(a, &e);
        const float sc = ldexpf(1.0f, 12 - e);
        s_scale[tid] = sc;
        s_inv[tid] = 1.0f / sc;
    }
    __syncthreads();
    float* xsum = reinterpret_cast<float*>(smem + (size_t) T * ldp * 2);
    const int lds32 = nk >> 5;
    const int m4 = n4;
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float sc = s_scale[t];
        const float4* xr = reinterpret_cast<const float4*>(X + (size_t) t * ldx_in + k0);
        for (int i = tid; i < m4; i += kThreads) {
            const float4 v = xr[i];
            const __half2 a = __floats2half2_rn(v.x * sc, v.y * sc), b = __floats2half2_rn(v.z * sc, v.w * sc);
            uint2 u;
            u.x = *reinterpret_cast<const uint32_t*>(&a);
            u.y = *reinterpret_cast<const uint32_t*>(&b);
            *reinterpret_cast<uint2*>(xs + (size_t) t * ldp + phys<F::kPS>(4 * i)) = u;
            if (F::kNeedSum) {
                float s4 = (__low2float(a) + __high2float(a)) + (__low2float(b) + __high2float(b));
                s4 += __shfl_xor(s4, 1);
                s4 += __shfl_xor(s4, 2);
                s4 += __shfl_xor(s4, 4);
                if ((i & 7) == 0) xsum[t * lds32 + (i >> 3)] = s4;
            }
        }
    }
    __syncthreads();
    float res[RR][T];
#pragma unroll
    for (int i = 0; i < RR; ++i)
#pragma unroll
        for (int t = 0; t < T; ++t) res[i][t] = 0.0f;
    if (rbase < n_out) {
        for (int sb = sb0; sb < sb1; ++sb) {
            typename F::R nxt[RR];
#pragma unroll
            for (int i = 0; i < RR; ++i) nxt[i] = cur[i];
            if (sb + 1 < sb1) {
#pragma unroll
                for (int i = 0; i < RR; ++i) {
                    const int r = rbase + i < n_out ? rbase + i : n_out - 1;
                    nxt[i] = F::load(W + (size_t) r * row_bytes + (size_t) (sb + 1) * F::kBytes, q);
                }
            }
            v3::compute_sb<F, T, RR>(cur, q, xs + (size_t) (sb - sb0) * phys<F::kPS>(256), ldp,
                                     xsum + (sb - sb0) * 8, lds32, res);
#pragma unroll
            for (int i = 0; i < RR; ++i) cur[i] = nxt[i];
        }
    }
#pragma unroll
    for (int i = 0; i < RR; ++i)
#pragma unroll
        for (int t = 0; t < T; ++t) {
            res[i][t] += __shfl_xor(res[i][t], 1);
            res[i][t] += __shfl_xor(res[i][t], 2);
        }
    if (KS == 1) {
        if (q == 0)
#pragma unroll
            for (int i = 0; i < RR; ++i)
                if (rbase + i < n_out)
#pragma unroll
                    for (int t = 0; t < T; ++t) Y[(size_t) t * ldy + rbase + i] = res[i][t] * s_inv[t];
        return;
    }
    if (q == 0)
#pragma unroll
        for (int i = 0; i < RR; ++i)
            if (rbase + i < n_out)
#pragma unroll
                for (int t = 0; t < T; ++t) part[((size_t) p * T + t) * n_out + rbase + i] = res[i][t] * s_inv[t];
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = atomicAdd(&cnt[tile], 1u) == (unsigned) (KS - 1);
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    const int r0 = tile * (64 * RR), nr = min(64 * RR, n_out - r0);
    for (int idx = tid; idx < nr * T; idx += kThreads) {
        const int t = idx / nr, r = r0 + idx - t * nr;
        float acc = 0.0f;
        for (int k = 0; k < KS; ++k) acc += __builtin_nontemporal_load(&part[((size_t) k * T + t) * n_out + r]);
        Y[(size_t) t * ldy + r] = acc;
    }
    if (tid == 0) cnt[tile] = 0u;
}

// workspace: part >= KS * T * n_out floats, cnt >= ceil(n_out / (64*RR)) zeroed unsigned (kept zero between calls)
template <typename F, int T, int RR>
bool launch(const void* w, const float* x, int ldx, float* y, int ldy, int n_in, int n_out, int ks, float* part,
            unsigned* cnt, hipStream_t s) {
    const int nsb = n_in / 256, maxk = (nsb + ks - 1) / ks * 256;
    const size_t lds = (size_t) T * phys<F::kPS>(maxk) * 2 + (F::kNeedSum ? (size_t) T * (maxk / 32) * 4 : 0);
    if (lds > 64 * 1024 - 512 || ks > nsb) return false;
    const unsigned tiles = (unsigned) ((n_out + 64 * RR - 1) / (64 * RR));
    hipLaunchKernelGGL((kernel<F, T, RR>), dim3(tiles * ks), dim3(kThreads), lds, s, (const uint8_t*) w, x, ldx, y, ldy,
                       n_in, n_out, ks, part, cnt);
    return true;
}
template <typename F, int RR>
bool launch_f(const void* w, const float* x, int ldx, float* y, int ldy, int n_in, int n_out, int T, int ks, float* part,
              unsigned* cnt, hipStream_t s) {
    if (n_in % 256 != 0 || n_out <= 0 || ldx % 4 != 0) return false;
    switch (T) {
        case 1: return launch<F, 1, RR>(w, x, ldx, y, ldy, n_in, n_out, ks, part, cnt, s);
        case 2: return launch<F, 2, RR>(w, x, ldx, y, ldy, n_in, n_out, ks, part, cnt, s);
        case 3: return launch<F, 3, RR>(w, x, ldx, y, ldy, n_in, n_out, ks, part, cnt, s);
        case 4: return launch<F, 4, RR>(w, x, ldx, y, ldy, n_in, n_out, ks, part, cnt, s);
        case 5: return launch<F, 5, RR>(w, x, ldx, y, ldy, n_in, n_out, ks, part, cnt, s);
        case 6: return launch<F, 6, RR>(w, x, ldx, y, ldy, n_in, n_out, ks, part, cnt, s);
        case 7: return launch<F, 7, RR>(w, x, ldx, y, ldy, n_in, n_out, ks, part, cnt, s);
        case 8: return launch<F, 8, RR>(w, x, ldx, y, ldy, n_in, n_out, ks, part, cnt, s);
    }
    return false;
}
template <int RR>
bool mmv(int ggml_type, const void* w, const float* x, int ldx, float* y, int ldy, int n_in, int n_out, int T, int ks,
         float* part, unsigned* cnt, hipStream_t s) {
    switch (ggml_type) {
        case 14: return launch_f<v3::Q6K, RR>(w, x, ldx, y, ldy, n_in, n_out, T, ks, part, cnt, s);
        case 13: return launch_f<v3::QK45<true>, RR>(w, x, ldx, y, ldy, n_in, n_out, T, ks, part, cnt, s);
        case 12: return launch_f<v3::QK45<false>, RR>(w, x, ldx, y, ldy, n_in, n_out, T, ks, part, cnt, s);
        case 23: return launch_f<v3::IQ4XS, RR>(w, x, ldx, y, ldy, n_in, n_out, T, ks, part, cnt, s);
    }
    return false;
}
}  // namespace v4

// ============================================================================================= the entry point
// Kernel choice per shape and row count, read off the console sweep of 10 Nov 2026 (dk_bench, logs r8-v4-*): rows per
// quad lane RR and K split ks. RR = 2 only for Q6_K / IQ4_XS at T >= 5 (Q4_K / Q5_K spill at RR = 2).
struct Pick { int rr, ks; };
// BATCH INVARIANCE (10 Nov fix): a row's bits must not depend on how many rows share its window (the engine's MMVQ
// promised "every column bitwise a single-column call", and the decode's window sizes vary with drafting). RR does not
// change a row's arithmetic (each lane sums its own rows in the same order), so it may follow T; the K split changes
// the order of the partial sums, so KS depends on the shape only.
inline Pick pick(int type, int n_in, int n_out, int T) {
    const bool rr2_ok = type == 14 || type == 23;
    const int rr = (rr2_ok && T >= 5 && n_out >= 4096) ? 2 : 1;   // (small matrices: RR = 2 leaves too few blocks)
    int ks;
    if (n_in > 4096) ks = 4;                 // ssm_out / attn_output 6144 -> 2560
    else if (n_out > 8192) ks = 1;           // qkv, attn_q, the head
    else if (n_out >= 4096) ks = 2;          // attn_gate 2560 -> 6144
    else ks = 4;                             // attn_k / attn_v 512, shared gate / up 640
    const int nsb = n_in / 256;
    while (ks > 1 && nsb / ks < 2) ks /= 2;
    return {rr, ks};
}
// Workspace for the K-split partial sums: part >= 8 * 8 * 16384 floats (4 MiB), cnt >= 256 unsigned, zeroed once.
// Returns false (nothing launched) when the shape or type is not handled; the caller then runs its own kernel.
inline bool dense(int ggml_type, const void* w, const float* x, int ldx, float* y, int ldy, int n_in, int n_out, int T,
                  float* part, unsigned* cnt, hipStream_t s) {
    if (T < 1 || T > 8 || n_in % 256 != 0 || n_out <= 0) return false;
    const Pick pk = pick(ggml_type, n_in, n_out, T);
    if (pk.ks > 1 && ((size_t) pk.ks * T * n_out > (size_t) 8 * 8 * 16384 || (n_out + 63) / 64 > 256)) return false;
    return pk.rr == 2 ? v4::mmv<2>(ggml_type, w, x, ldx, y, ldy, n_in, n_out, T, pk.ks, part, cnt, s)
                      : v4::mmv<1>(ggml_type, w, x, ldx, y, ldy, n_in, n_out, T, pk.ks, part, cnt, s);
}

// ============================================================================================= the shared expert
// out[t] = sigmoid(x[t] . w_gi) * W_down . (silu(W_gate . x[t]) * (W_up . x[t])), T rows.
// gate and up run through dense() (two launches); shexp_down_kernel then stages h = silu(gate) * up (FP16, power-of-two
// scale per row) and the scalar gate in its prologue and runs the down GEMV (IQ4_NL or Q8_0, 32-weight blocks, n_in 640):
// three launches instead of the engine's seven (q8_1, gate, up, SwiGLU+q8_1, down, gate dot, sigmoid scale).
namespace shx {
constexpr int kFf = 640, kNb = kFf / 32;   // 20 blocks of 32 a down row
struct IQ4NL {   // 18 bytes: d, 16 bytes of nibbles (low: weights 0..15, high: 16..31)
    static constexpr int kBytes = 18;
    __device__ static __forceinline__ void decode(const uint8_t* b, __half2 (&w)[16], float& d) {
        const uint32_t t0 = 0x3F2D1801u, t1 = 0x766A5D4Fu, t2 = 0xA6998D81u, t3 = 0xF1D9C5B5u;
        d = __half2float(*reinterpret_cast<const __half*>(b));
        const uint4 q = ld16(b + 2);
        const uint32_t Q[4] = {q.x, q.y, q.z, q.w};
        const __half2 off = __half2half2(__float2half(1152.0f));
#pragma unroll
        for (int j = 0; j < 8; ++j) {   // j < 4: low nibbles of word j (weights 4j..4j+3); j >= 4: high nibbles of word j-4
            const uint32_t v = Q[j & 3];
            const uint32_t n = j >= 4 ? ((v >> 4) & 0x0F0F0F0Fu) : (v & 0x0F0F0F0Fu);
            const uint32_t lo = vperm(t1, t0, n & 0x07070707u), hi8 = vperm(t3, t2, n & 0x07070707u);
            bytes_to_h2(vperm(hi8, lo, 0x03020100u | ((n & 0x08080808u) >> 1)), off, w[2 * j], w[2 * j + 1]);
        }
    }
};
struct Q80 {   // 34 bytes: d, 32 int8
    static constexpr int kBytes = 34;
    __device__ static __forceinline__ void decode(const uint8_t* b, __half2 (&w)[16], float& d) {
        d = __half2float(*reinterpret_cast<const __half*>(b));
        const uint4 q0 = ld16(b + 2), q1 = ld16(b + 18);
        const uint32_t Q[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
        const __half2 off = __half2half2(__float2half(1152.0f));   // (s ^ 0x80) = s + 128 as an unsigned byte
#pragma unroll
        for (int j = 0; j < 8; ++j) bytes_to_h2(Q[j] ^ 0x80808080u, off, w[2 * j], w[2 * j + 1]);
    }
};

template <typename F, int T>
__global__ void __launch_bounds__(128) shexp_down_kernel(const uint8_t* __restrict__ W, const float* __restrict__ gate,
                                                         const float* __restrict__ up, const float* __restrict__ X,
                                                         int ldx, const uint16_t* __restrict__ w_gi,
                                                         float* __restrict__ Y, int ldy, int n_out, int n_embd) {
    // 4 waves of 8 rows (4 lanes a row): 32 rows a block, 80 blocks for 2560 rows
    constexpr int NT = 128, NW = NT / 32;
    __shared__ __align__(16) __half hs[T][kFf + 8 * (kFf / 64)];   // padded: 8 halves every 64
    __shared__ float s_scale[T], s_inv[T];
    __shared__ unsigned s_amax[T];
    __shared__ float s_gp[T][NW];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, q = lane & 3;
    const int r = blockIdx.x * 32 + wave * 8 + (lane >> 2);
    const uint8_t* wr = W + (size_t) (r < n_out ? r : n_out - 1) * kNb * F::kBytes;
    if (tid < T) s_amax[tid] = 0u;
    __syncthreads();
    // the scalar gate x . w_gi: every thread a contiguous 2560 / 128 = 20 elements of every row, one block reduction
    float gp[T];
#pragma unroll
    for (int t = 0; t < T; ++t) gp[t] = 0.0f;
    {
        const int per = n_embd / NT, i0 = tid * per;   // n_embd 2560: 20
        for (int i = i0; i < i0 + per; i += 4) {
            const uint2 w4 = *reinterpret_cast<const uint2*>(w_gi + i);
            const float wa = __uint_as_float(w4.x << 16), wb = __uint_as_float(w4.x & 0xffff0000u);
            const float wc = __uint_as_float(w4.y << 16), wd = __uint_as_float(w4.y & 0xffff0000u);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float4 xv = *reinterpret_cast<const float4*>(X + (size_t) t * ldx + i);
                gp[t] = fmaf(wa, xv.x, fmaf(wb, xv.y, fmaf(wc, xv.z, fmaf(wd, xv.w, gp[t]))));
            }
        }
    }
    // h = silu(gate) * up (the engine's fast-math SwiGLU) and its per-row amax
    float hv[T][5];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float m = 0.0f;
#pragma unroll
        for (int j = 0; j < 5; ++j) {
            const int k = tid + NT * j;
            const float g = gate[(size_t) t * kFf + k];
            const float h = __fdividef(g, 1.0f + __expf(-g)) * up[(size_t) t * kFf + k];
            hv[t][j] = h;
            m = fmaxf(m, fabsf(h));
        }
        float v = gp[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            m = fmaxf(m, __shfl_xor(m, o));
            v += __shfl_xor(v, o);
        }
        if (lane == 0) {
            atomicMax(&s_amax[t], __float_as_uint(m));
            s_gp[t][wave] = v;
        }
    }
    __syncthreads();
    if (tid < T) {
        float g = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) g += s_gp[tid][w];
        const float a = __uint_as_float(s_amax[tid]);
        int e = 0;
        if (a > 0.0f && a < 3.0e38f) (void) frexpf(a, &e);
        const float sc = ldexpf(1.0f, 12 - e);
        s_scale[tid] = sc;
        s_inv[tid] = __fdividef(1.0f, 1.0f + __expf(-g)) / sc;
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int j = 0; j < 5; ++j) {
            const int k = tid + NT * j;
            hs[t][k + 8 * (k >> 6)] = __float2half(hv[t][j] * s_scale[t]);
        }
    __syncthreads();
    // lane q of the quad: blocks q, q + 4, ..., q + 16 of its row
    float res[T];
#pragma unroll
    for (int t = 0; t < T; ++t) res[t] = 0.0f;
#pragma unroll
    for (int i = 0; i < kNb / 4; ++i) {
        const int b = q + 4 * i;
        __half2 w[16];
        float d;
        F::decode(wr + (size_t) b * F::kBytes, w, d);
        const int k0 = 32 * b;
        const __half* xb = &hs[0][k0 + 8 * (k0 >> 6)];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float acc = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint4 xv = *reinterpret_cast<const uint4*>(xb + t * (kFf + 8 * (kFf / 64)) + 8 * c);
                const __half2* x2 = reinterpret_cast<const __half2*>(&xv);
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    acc = fmaf(__low2float(w[4 * c + e]), __low2float(x2[e]), acc);
                    acc = fmaf(__high2float(w[4 * c + e]), __high2float(x2[e]), acc);
                }
            }
            res[t] = fmaf(d, acc, res[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        res[t] += __shfl_xor(res[t], 1);
        res[t] += __shfl_xor(res[t], 2);
    }
    if (q == 0 && r < n_out)
#pragma unroll
        for (int t = 0; t < T; ++t) Y[(size_t) t * ldy + r] = res[t] * s_inv[t];
}
template <typename F>
bool down_launch(int T, const void* w, const float* gate, const float* up, const float* x, int ldx, const uint16_t* w_gi,
                 float* y, int ldy, int n_out, int n_embd, hipStream_t s) {
    if (n_embd % (128 * 4) != 0) return false;
    const unsigned grid = (unsigned) ((n_out + 31) / 32);
#define SHX_L(TT) hipLaunchKernelGGL((shexp_down_kernel<F, TT>), dim3(grid), dim3(128), 0, s, (const uint8_t*) w, gate, up, x, ldx, w_gi, y, ldy, n_out, n_embd); return true;
    switch (T) {
        case 1: SHX_L(1) case 2: SHX_L(2) case 3: SHX_L(3) case 4: SHX_L(4)
        case 5: SHX_L(5) case 6: SHX_L(6) case 7: SHX_L(7) case 8: SHX_L(8)
    }
#undef SHX_L
    return false;
}
}  // namespace shx

// The whole shared expert. gate_out / up_out: T x 640 FP32 scratch (the engine's sh_gate_ / sh_up_). Returns false
// before launching anything when a type or shape is not handled (gate/up: dense() types; down: IQ4_NL 20 or Q8_0 8).
inline bool shexp(int T, const float* x, int ldx, int gate_type, const void* gate_w, int up_type, const void* up_w,
                  int down_type, const void* down_w, const uint16_t* w_gi, float* gate_out, float* up_out, float* out,
                  int ldo, int n_embd, int n_ff, float* part, unsigned* cnt, hipStream_t s) {
    if (T < 1 || T > 8 || n_ff != shx::kFf || n_embd % 256 != 0 || (down_type != 20 && down_type != 8)) return false;
    auto ok_t = [](int t) { return t == 14 || t == 13 || t == 12 || t == 23; };
    if (!ok_t(gate_type) || !ok_t(up_type) || w_gi == nullptr) return false;
    if (!dense(gate_type, gate_w, x, ldx, gate_out, n_ff, n_embd, n_ff, T, part, cnt, s)) return false;
    if (!dense(up_type, up_w, x, ldx, up_out, n_ff, n_embd, n_ff, T, part, cnt, s)) return false;   // (gate is launched: never fails here)
    return down_type == 20 ? shx::down_launch<shx::IQ4NL>(T, down_w, gate_out, up_out, x, ldx, w_gi, out, ldo, n_embd, n_embd, s)
                           : shx::down_launch<shx::Q80>(T, down_w, gate_out, up_out, x, ldx, w_gi, out, ldo, n_embd, n_embd, s);
}

// ============================================================================================= routed experts: the down
// After the engine's own gate/up phase (native_expert_set_mode(-1, 3): FP32 gate / up rows per entry in its scratch),
// this kernel does SwiGLU, an FP16 image per entry and the IQ4_NL down rows of every group (expert): out[ent_dst[e]] =
// W_down(g) . (silu(gate[e]) * up[e]). Block (tile, g): 32 rows of expert g, its entries 8 at a time; every decoded
// weight is applied to all of the group's entries. Replaces the engine's SwiGLU+q8_1 kernel and its down kernel.
namespace exd {
constexpr int KP = shx::kFf + 8 * (shx::kFf / 64);
// one group pass of NE entries: the block's 32 rows, weights loaded before the SwiGLU prologue
template <int NE>
__device__ __forceinline__ void pass(const uint8_t* __restrict__ wr, const float* __restrict__ gate,
                                     const float* __restrict__ up, int e, const int32_t* __restrict__ ent_dst,
                                     float* __restrict__ out, int n_embd, int r, int tid, int lane, int q,
                                     __half (*hs)[KP], float* s_inv, unsigned* s_amax) {
    constexpr int NT = 128;
    uint4 wq[5];
    uint32_t wd[5];
#pragma unroll
    for (int i = 0; i < 5; ++i) {   // the row's blocks q, q + 4, ..., q + 16: in flight during the prologue
        const uint8_t* b = wr + (size_t) (q + 4 * i) * shx::IQ4NL::kBytes;
        wd[i] = *reinterpret_cast<const unsigned short*>(b);
        wq[i] = ld16(b + 2);
    }
    if (tid < NE) s_amax[tid] = 0u;
    __syncthreads();
    float hv[NE][5];
#pragma unroll
    for (int j = 0; j < NE; ++j) {
        float m = 0.0f;
#pragma unroll
        for (int c = 0; c < 5; ++c) {
            const int k = tid + NT * c;
            const float gt = gate[(size_t) (e + j) * shx::kFf + k];
            const float h = __fdividef(gt, 1.0f + __expf(-gt)) * up[(size_t) (e + j) * shx::kFf + k];
            hv[j][c] = h;
            m = fmaxf(m, fabsf(h));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o));
        if (lane == 0) atomicMax(&s_amax[j], __float_as_uint(m));
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < NE; ++j) {
        const float a = __uint_as_float(s_amax[j]);
        int ex = 0;
        if (a > 0.0f && a < 3.0e38f) (void) frexpf(a, &ex);
        const float sc = ldexpf(1.0f, 12 - ex);
        if (tid == 0) s_inv[j] = 1.0f / sc;
#pragma unroll
        for (int c = 0; c < 5; ++c) {
            const int k = tid + NT * c;
            hs[j][k + 8 * (k >> 6)] = __float2half(hv[j][c] * sc);
        }
    }
    __syncthreads();
    const uint32_t t0 = 0x3F2D1801u, t1 = 0x766A5D4Fu, t2 = 0xA6998D81u, t3 = 0xF1D9C5B5u;
    const __half2 off = __half2half2(__float2half(1152.0f));
    float res[NE];
#pragma unroll
    for (int j = 0; j < NE; ++j) res[j] = 0.0f;
#pragma unroll
    for (int i = 0; i < 5; ++i) {
        const int b = q + 4 * i;
        const float d = __half2float(__ushort_as_half((unsigned short) wd[i]));
        const uint32_t Q[4] = {wq[i].x, wq[i].y, wq[i].z, wq[i].w};
        __half2 w[16];
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) {
            const uint32_t v = Q[jj & 3];
            const uint32_t n = jj >= 4 ? ((v >> 4) & 0x0F0F0F0Fu) : (v & 0x0F0F0F0Fu);
            const uint32_t lo = vperm(t1, t0, n & 0x07070707u), hi8 = vperm(t3, t2, n & 0x07070707u);
            bytes_to_h2(vperm(hi8, lo, 0x03020100u | ((n & 0x08080808u) >> 1)), off, w[2 * jj], w[2 * jj + 1]);
        }
        const int k0 = 32 * b, kp = k0 + 8 * (k0 >> 6);
#pragma unroll
        for (int j = 0; j < NE; ++j) {
            float acc = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint4 xv = *reinterpret_cast<const uint4*>(&hs[j][kp] + 8 * c);
                const __half2* x2 = reinterpret_cast<const __half2*>(&xv);
#pragma unroll
                for (int ee = 0; ee < 4; ++ee) {
                    acc = fmaf(__low2float(w[4 * c + ee]), __low2float(x2[ee]), acc);
                    acc = fmaf(__high2float(w[4 * c + ee]), __high2float(x2[ee]), acc);
                }
            }
            res[j] = fmaf(d, acc, res[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < NE; ++j) {
        res[j] += __shfl_xor(res[j], 1);
        res[j] += __shfl_xor(res[j], 2);
    }
    if (q == 0 && r < n_embd)
#pragma unroll
        for (int j = 0; j < NE; ++j) out[(size_t) ent_dst[e + j] * n_embd + r] = res[j] * s_inv[j];
    __syncthreads();   // hs / s_inv / s_amax are rewritten by the next pass
}
__global__ void __launch_bounds__(128) down_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                   const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                                                   const int32_t* __restrict__ ent_dst, const float* __restrict__ gate,
                                                   const float* __restrict__ up, long long down_off, int d_row,
                                                   float* __restrict__ out, int n_embd) {
    __shared__ __align__(16) __half hs[4][KP];
    __shared__ float s_inv[4];
    __shared__ unsigned s_amax[4];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, q = lane & 3;
    const int r = blockIdx.x * 32 + wave * 8 + (lane >> 2);
    const int ng = *n_groups;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* wr = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + down_off + (size_t) (r < n_embd ? r : n_embd - 1) * d_row;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1;) {
            const int n = e1 - e;
            if (n >= 4) { pass<4>(wr, gate, up, e, ent_dst, out, n_embd, r, tid, lane, q, hs, s_inv, s_amax); e += 4; }
            else if (n == 3) { pass<3>(wr, gate, up, e, ent_dst, out, n_embd, r, tid, lane, q, hs, s_inv, s_amax); e += 3; }
            else if (n == 2) { pass<2>(wr, gate, up, e, ent_dst, out, n_embd, r, tid, lane, q, hs, s_inv, s_amax); e += 2; }
            else { pass<1>(wr, gate, up, e, ent_dst, out, n_embd, r, tid, lane, q, hs, s_inv, s_amax); e += 1; }
        }
    }
}
}  // namespace exd

// The down of a grouped expert call whose gate/up phase already ran (gate, up: the engine's scratch rows). IQ4_NL down,
// n_ff 640 only; grid_groups as native_expert_grouped's (<= 0: cap_groups). Returns false without launching otherwise.
inline bool expert_down(int d_type, int n_embd, int n_ff, long long down_off, int d_row, const unsigned long long* grp_ptr,
                        const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, const float* gate,
                        const float* up, float* out, long long cap_groups, long long grid_groups, hipStream_t s) {
    if (d_type != 20 || n_ff != shx::kFf || n_embd % 32 != 0 || cap_groups <= 0) return false;
    const long long gy = (grid_groups <= 0 || grid_groups > cap_groups) ? cap_groups : grid_groups;
    hipLaunchKernelGGL(exd::down_kernel, dim3((unsigned) (n_embd / 32), (unsigned) gy), dim3(128), 0, s, grp_ptr, grp_start,
                       n_groups, ent_dst, gate, up, down_off, d_row, out, n_embd);
    return true;
}
}  // namespace ps5mmv
