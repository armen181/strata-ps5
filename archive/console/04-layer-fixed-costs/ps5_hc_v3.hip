// ps5_hc_v3.hip - round 2 spec 04 (11 Nov 2026), opt-in STRATA_PS5_HC_V3=1: the verifier's hyper-connection read as
// two ordinary kernels, every output bit-identical to STRATA_PS5_HC_V2's persistent read (ps5_hc_v2.hip).
//
// v2 is one persistent launch of 80 blocks with two grid barriers.  To keep all 80 blocks resident it caps registers
// (__launch_bounds__(256, 10), <= 96 VGPRs), which forces its up phase (phase C) to read `lo` from LDS twice per 8
// weights per token: at T = 3-5 phase C takes 28-41 us for 6.6 MB (report 13 section 4, M).  Here:
//
//   down_kernel<T>  80 blocks x 256: v2's phase A unchanged (x in LDS, or in registers: XR), then a two-level "last
//                   block" reduction instead of the barrier: the last block of each stream reduces that stream's 20
//                   slices (v2's per-stream inner sum, same order), the last of the 4 stream blocks applies
//                   sum = fmaf(rs[c], p_c, sum) for c = 0..3 (v2's outer loop) and writes lo, inject_out and rs.
//   up_kernel<T>    80 blocks x 256, no residency rule: each 8-lane group owns one stream and FOUR consecutive columns,
//                   so every lo value read from LDS feeds 4 rows (v2: 1).  Per row the sum order is v2's: 5 dot8 per
//                   lane in chunk order, then xor 1, 2, 4; the epilogue and the stream mean are v2's expressions.
//
// No grid barrier: nothing waits for another block to be resident, so no start-up residency check is needed.  The
// start-up check runs every T = 1..8 against hc_v2_read on random data and requires equal bits (mixed, inject_out, lo,
// rs and the updated residual); otherwise it stays off.
// Workspace: 0.85 MB of device memory (partials, per-stream sums, counters).
//
// Build (extra object, flags as ps5-hc-v2.o):
//   /opt/rocm/bin/amdclang++ -O3 -std=c++20 --offload-arch=gfx1013 -fPIC -D__HIP_PLATFORM_AMD__=1 \
//       -DSTRATA_VERIFY_MAX_T=16 -I/data/build/Strata-q38-serve-20261104/include -x hip -c ps5_hc_v3.hip -o ps5-hc-v3.o
#include <hip/hip_runtime.h>
#include "strata/kernels/fused_gr.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace ps5mmv {   // ps5-hc-v2.o: the reference of the start-up check
bool hc_v2_init();
bool hc_v2_read(const strata::kernels::FusedGrArgs* a, int n_tok, void* stream);
}  // namespace ps5mmv

namespace ps5hc3 {
namespace {
using strata::kernels::FusedGrArgs;
using strata::kernels::kFusedGrMaxT;
constexpr int N = 2560, HC = 4, D = N * HC, LR = 320, THREADS = 256;
constexpr int NB = 80, SL = D / NB, SPS = N / SL, UPC = N / NB, NR = LR + HC;   // 128 columns a block, 20 per stream
constexpr int CPG = 4;                                                         // up: columns per 8-lane group
static_assert(SL == 128 && SPS == 20 && UPC == 32, "the artifact's geometry");
static_assert(UPC == CPG * (THREADS / 32), "an up block covers v2's 32 columns: 8 waves x 4 columns");

// ---- ps5_hc_v2.hip / hc_persist_v2.inc helpers, unchanged ----
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o);
    return v;
}
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }
struct Bf16x8 { float4 a, b; };
__device__ __forceinline__ Bf16x8 unpack8(const uint4 w) {
    return {make_float4(__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xffff0000u), __uint_as_float(w.y << 16),
                        __uint_as_float(w.y & 0xffff0000u)),
            make_float4(__uint_as_float(w.z << 16), __uint_as_float(w.z & 0xffff0000u), __uint_as_float(w.w << 16),
                        __uint_as_float(w.w & 0xffff0000u))};
}
__device__ __forceinline__ float dot8u(const Bf16x8& w, const float4 x0, const float4 x1) {
    float acc = 0.0f;
    acc = fmaf(w.a.x, x0.x, acc); acc = fmaf(w.a.y, x0.y, acc); acc = fmaf(w.a.z, x0.z, acc); acc = fmaf(w.a.w, x0.w, acc);
    acc = fmaf(w.b.x, x1.x, acc); acc = fmaf(w.b.y, x1.y, acc); acc = fmaf(w.b.z, x1.z, acc); acc = fmaf(w.b.w, x1.w, acc);
    return acc;
}

struct Args {
    FusedGrArgs a[kFusedGrMaxT];
    float* part;    // [T][NR][NB]   v2's partial dots
    float* ssp;     // [T][NB]       v2's slice sums of squares
    float* pc;      // [T][NR][HC]   the per-stream sums p_c (new)
    float* rsw;     // [T][HC]       rs per stream (new; also written to a[k].rs)
    unsigned* cnt;  // [0..3] blocks done per stream, [4] streams done; zero between calls (the last block resets them)
};

// ---------------------------------------------------------------- down: v2 phase A + two-level phase B
template <int T, bool XR>
__global__ void __launch_bounds__(THREADS) down_kernel(Args f) {
    __shared__ __align__(16) float xs[T][SL];
    __shared__ int s_last;
    const int tid = threadIdx.x, lane = tid & 31, b = blockIdx.x;
    const FusedGrArgs& a0 = f.a[0];
    const int c_b = b / SPS, col0 = b * SL;
    const int hw = tid >> 4, hl = tid & 15;
    const bool inj = a0.w_inject != nullptr;
    const int nrows = inj ? NR : LR;
    // (A) hc_persist_v2.inc lines 133-175, the same expressions
    if (tid < T * (SL / 4)) {
        const int k = tid / (SL / 4), o4 = tid - k * (SL / 4);
        const FusedGrArgs& a = f.a[k];
        const int i = col0 + o4 * 4, d = i - c_b * N;
        float4 r = *reinterpret_cast<const float4*>(a.R + i);
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[c_b] / (float) HC);
            const float4 bo = *reinterpret_cast<const float4*>(a.bo_prev + d);
            r.x = fmaf(bo.x, gw, r.x); r.y = fmaf(bo.y, gw, r.y); r.z = fmaf(bo.z, gw, r.z); r.w = fmaf(bo.w, gw, r.w);
        }
        const float4 gn = *reinterpret_cast<const float4*>(a.w_norm + i);
        const float ss = warp_sum(r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w);   // warp k = token k
        if (lane == 0) f.ssp[k * NB + b] = ss;
        *reinterpret_cast<float4*>(&xs[k][o4 * 4]) = make_float4(r.x * gn.x, r.y * gn.y, r.z * gn.z, r.w * gn.w);
    }
    __syncthreads();
    float4 xr[XR ? T : 1][2];
    if constexpr (XR) {   // the lane's 8 values of each token, read once: the same floats dot8 reads from LDS in v2
#pragma unroll
        for (int k = 0; k < T; ++k) {
            xr[k][0] = *reinterpret_cast<const float4*>(&xs[k][hl * 8]);
            xr[k][1] = *reinterpret_cast<const float4*>(&xs[k][hl * 8 + 4]);
        }
    }
#pragma unroll 3
    for (int r = hw; r < nrows; r += 16) {
        const uint16_t* wrow = r < LR ? a0.w_down + (size_t) r * D : a0.w_inject + (size_t) (r - LR) * D;
        const uint4 w = __ldg(reinterpret_cast<const uint4*>(wrow + col0) + hl);
        const Bf16x8 wu = unpack8(w);
        float acc[T];
#pragma unroll
        for (int k = 0; k < T; ++k) {
            float v;
            if constexpr (XR) v = dot8u(wu, xr[k][0], xr[k][1]);
            else {
                const float4* x4 = reinterpret_cast<const float4*>(&xs[k][hl * 8]);
                v = dot8u(wu, x4[0], x4[1]);
            }
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) v += __shfl_xor(v, o);
            acc[k] = v;
        }
#pragma unroll
        for (int k = 0; k < T; ++k)
            if (hl == k) f.part[((size_t) k * NR + r) * NB + b] = acc[k];
    }
    // (B1) the last of the stream's 20 blocks: rs[c] and p_c for every (token, row), v2's inner loops for this c
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = atomicAdd(&f.cnt[c_b], 1u) == (unsigned) (SPS - 1);
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    const int c = c_b;
    if (tid < T) {
        const int k = tid;
        float s = 0.0f;
        for (int j = 0; j < SPS; ++j) s += f.ssp[k * NB + c * SPS + j];
        f.rsw[k * HC + c] = rsqrtf(s / (float) N + f.a[k].eps);
    }
    for (int idx = tid; idx < T * nrows; idx += THREADS) {
        const int k = idx / nrows, r = idx - k * nrows;
        const float4* p4 = reinterpret_cast<const float4*>(f.part + ((size_t) k * NR + r) * NB);
        float p = 0.0f;
#pragma unroll
        for (int j = 0; j < SPS / 4; ++j) {
            const float4 v = p4[c * (SPS / 4) + j];
            p += (v.x + v.y) + (v.z + v.w);
        }
        f.pc[((size_t) k * NR + r) * HC + c] = p;
    }
    // (B2) the last of the 4 stream blocks: v2's outer loop sum = fmaf(rs[c], p_c, sum), c = 0..3, then lo / inject
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = atomicAdd(&f.cnt[HC], 1u) == (unsigned) (HC - 1);
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    if (tid < T * HC) f.a[tid / HC].rs[tid % HC] = f.rsw[tid];
    for (int idx = tid; idx < T * nrows; idx += THREADS) {
        const int k = idx / nrows, r = idx - k * nrows;
        const float* p = f.pc + ((size_t) k * NR + r) * HC;
        float sum = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) sum = fmaf(f.rsw[k * HC + cc], p[cc], sum);
        if (r < LR) {
            const float x = sum / (float) HC;
            f.a[k].lo[r] = x / (1.0f + __expf(-x));
        } else {
            f.a[k].inject_out[r - LR] = sum;
        }
    }
    if (tid < HC + 1) f.cnt[tid] = 0u;   // for the next read (the next kernel on this stream starts after this one ends)
}

// ---------------------------------------------------------------- up: v2 phase C, four columns per 8-lane group
template <int T>
__global__ void __launch_bounds__(THREADS) up_kernel(Args f) {
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float s_rs[T][HC];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, b = blockIdx.x;
    const FusedGrArgs& a0 = f.a[0];
    const int g8 = lane >> 3, l8 = lane & 7;        // g8: the stream (v2's pass), l8: the chunk lane
    const int d0 = b * UPC + wave * CPG;            // this group's first column; columns d0 .. d0 + 3
    uint4 w[CPG][5];
#pragma unroll
    for (int r = 0; r < CPG; ++r) {                 // every weight load of the group first (20 x 16 bytes a lane)
        const uint4* w4 = reinterpret_cast<const uint4*>(a0.w_up + (size_t) (g8 * N + d0 + r) * LR);
#pragma unroll
        for (int q = 0; q < 5; ++q) w[r][q] = __ldg(w4 + l8 + 8 * q);
    }
    for (int idx = tid; idx < T * (LR / 4); idx += THREADS) {
        const int k = idx / (LR / 4), i4 = idx - k * (LR / 4);
        *reinterpret_cast<float4*>(&lo[k][i4 * 4]) = *reinterpret_cast<const float4*>(f.a[k].lo + i4 * 4);
    }
    if (tid < T * HC) s_rs[tid / HC][tid % HC] = f.a[tid / HC].rs[tid % HC];
    __syncthreads();
    float v[CPG][T];
#pragma unroll
    for (int r = 0; r < CPG; ++r)
#pragma unroll
        for (int k = 0; k < T; ++k) v[r][k] = 0.0f;
#pragma unroll
    for (int q = 0; q < 5; ++q)
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float4* x4 = reinterpret_cast<const float4*>(&lo[k][8 * (l8 + 8 * q)]);
            const float4 x0 = x4[0], x1 = x4[1];   // one LDS read, four rows
#pragma unroll
            for (int r = 0; r < CPG; ++r) v[r][k] += dot8u(unpack8(w[r][q]), x0, x1);
        }
#pragma unroll
    for (int r = 0; r < CPG; ++r) {
        const int d = d0 + r, ui = g8 * N + d;
        float g[T];
#pragma unroll
        for (int k = 0; k < T; ++k) {
            float x = v[r][k];
            x += __shfl_xor(x, 1);
            x += __shfl_xor(x, 2);
            x += __shfl_xor(x, 4);
            g[k] = 0.0f;
            if (l8 == 0) {
                const FusedGrArgs& a = f.a[k];
                float rv = a.R[ui];
                if (a.apply) {
                    rv = fmaf(a.bo_prev[d], 2.0f * sigmoidf_(a.inj_prev[g8] / (float) HC), rv);
                    a.R_out[ui] = rv;
                }
                g[k] = rv * a0.w_norm[ui] * s_rs[k][g8] * sigmoidf_(x);
            }
        }
        // v2: s = 0; s += g[k][0][col] ... g[k][3][col]; mixed = s / HC  (streams 0..3 are lanes 0, 8, 16, 24)
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float g0 = __shfl(g[k], 0), g1 = __shfl(g[k], 8), g2 = __shfl(g[k], 16), g3 = __shfl(g[k], 24);
            if (lane == 0) {
                float s = 0.0f;
                s += g0;
                s += g1;
                s += g2;
                s += g3;
                f.a[k].mixed[d] = s / (float) HC;
            }
        }
    }
}

struct State {
    float *part = nullptr, *ssp = nullptr, *pc = nullptr, *rsw = nullptr;
    unsigned* cnt = nullptr;
    int max_t = 0;
    bool xr = true;
    bool tried = false;
};
State g_st;

template <int T>
void launch_t(const Args& f, hipStream_t s, bool xr) {
    if (xr) hipLaunchKernelGGL((down_kernel<T, true>), dim3(NB), dim3(THREADS), 0, s, f);
    else hipLaunchKernelGGL((down_kernel<T, false>), dim3(NB), dim3(THREADS), 0, s, f);
    hipLaunchKernelGGL((up_kernel<T>), dim3(NB), dim3(THREADS), 0, s, f);
}
bool launch(const FusedGrArgs* a, int n_tok, hipStream_t s, bool xr) {
    Args f;
    for (int t = 0; t < n_tok; ++t) f.a[t] = a[t];
    f.part = g_st.part; f.ssp = g_st.ssp; f.pc = g_st.pc; f.rsw = g_st.rsw; f.cnt = g_st.cnt;
    switch (n_tok) {
        case 1: launch_t<1>(f, s, xr); break;
        case 2: launch_t<2>(f, s, xr); break;
        case 3: launch_t<3>(f, s, xr); break;
        case 4: launch_t<4>(f, s, xr); break;
        case 5: launch_t<5>(f, s, xr); break;
        case 6: launch_t<6>(f, s, xr); break;
        case 7: launch_t<7>(f, s, xr); break;
        case 8: launch_t<8>(f, s, xr); break;
        default: return false;
    }
    return hipGetLastError() == hipSuccess;
}
}  // namespace

// Before any graph capture.  STRATA_PS5_HC_V3_XR=0 keeps phase A's x in LDS (v2's code path exactly).
bool hc_v3_init() {
    if (g_st.tried) return g_st.max_t > 0;
    g_st.tried = true;
    const char* xr = std::getenv("STRATA_PS5_HC_V3_XR");
    g_st.xr = !(xr != nullptr && xr[0] == '0');
    if (!ps5mmv::hc_v2_init()) {
        std::fprintf(stderr, "strata ps5: STRATA_PS5_HC_V3=1 is off: it is checked against STRATA_PS5_HC_V2's read, "
                             "which is not available\n");
        return false;
    }
    const size_t TM = kFusedGrMaxT;
    if (hipMalloc(&g_st.part, TM * NR * NB * 4) != hipSuccess || hipMalloc(&g_st.ssp, TM * NB * 4) != hipSuccess ||
        hipMalloc(&g_st.pc, TM * NR * HC * 4) != hipSuccess || hipMalloc(&g_st.rsw, TM * HC * 4) != hipSuccess ||
        hipMalloc(&g_st.cnt, 64) != hipSuccess || hipMemset(g_st.cnt, 0, 64) != hipSuccess) {
        (void) hipGetLastError();
        std::fprintf(stderr, "strata ps5: STRATA_PS5_HC_V3=1 is off: workspace allocation failed\n");
        return false;
    }
    // the check: random weights and inputs with the pending write and the inject rows; v2 and v3 on the same inputs
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto bf = [](float x) { uint32_t u; std::memcpy(&u, &x, 4); return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16); };
    std::vector<float> R(TM * D), bo(TM * N), inj(TM * HC), wn(D);
    for (auto& x : R) x = nd(rng);
    for (auto& x : bo) x = 0.5f * nd(rng);
    for (auto& x : inj) x = nd(rng);
    for (auto& x : wn) x = 1.0f + 0.3f * nd(rng);
    std::vector<uint16_t> wd((size_t) LR * D), wu((size_t) D * LR), wi((size_t) HC * D);
    for (auto& x : wd) x = bf(0.02f * nd(rng));
    for (auto& x : wu) x = bf(0.05f * nd(rng));
    for (auto& x : wi) x = bf(0.02f * nd(rng));
    float *dR, *dbo, *dinj, *dwn, *dlo, *drs, *dio, *dmix;
    uint16_t *dwd, *dwu, *dwi;
    bool ok = hipMalloc(&dR, R.size() * 4) == hipSuccess && hipMalloc(&dbo, bo.size() * 4) == hipSuccess &&
              hipMalloc(&dinj, inj.size() * 4) == hipSuccess && hipMalloc(&dwn, wn.size() * 4) == hipSuccess &&
              hipMalloc(&dlo, TM * LR * 4) == hipSuccess && hipMalloc(&drs, TM * HC * 4) == hipSuccess &&
              hipMalloc(&dio, TM * HC * 4) == hipSuccess && hipMalloc(&dmix, TM * N * 4) == hipSuccess &&
              hipMalloc(&dwd, wd.size() * 2) == hipSuccess && hipMalloc(&dwu, wu.size() * 2) == hipSuccess &&
              hipMalloc(&dwi, wi.size() * 2) == hipSuccess;
    if (!ok) {
        (void) hipGetLastError();
        std::fprintf(stderr, "strata ps5: STRATA_PS5_HC_V3=1 is off: check buffers could not be allocated\n");
        return false;
    }
    (void) hipMemcpy(dbo, bo.data(), bo.size() * 4, hipMemcpyHostToDevice);
    (void) hipMemcpy(dinj, inj.data(), inj.size() * 4, hipMemcpyHostToDevice);
    (void) hipMemcpy(dwn, wn.data(), wn.size() * 4, hipMemcpyHostToDevice);
    (void) hipMemcpy(dwd, wd.data(), wd.size() * 2, hipMemcpyHostToDevice);
    (void) hipMemcpy(dwu, wu.data(), wu.size() * 2, hipMemcpyHostToDevice);
    (void) hipMemcpy(dwi, wi.data(), wi.size() * 2, hipMemcpyHostToDevice);
    int max_t = 0;
    for (int T = 1; T <= (int) TM; ++T) {
        bool same = true;
        for (int apply = 0; apply < 2 && same; ++apply) {
            FusedGrArgs a[kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                a[t] = FusedGrArgs{};
                a[t].R = dR + (size_t) t * D; a[t].R_out = dR + (size_t) t * D; a[t].apply = apply != 0;
                a[t].bo_prev = dbo + (size_t) t * N; a[t].inj_prev = dinj + (size_t) t * HC;
                a[t].w_norm = dwn; a[t].w_down = dwd; a[t].w_up = dwu; a[t].w_inject = dwi; a[t].eps = 1e-6f;
                a[t].lo = dlo + (size_t) t * LR; a[t].rs = drs + (size_t) t * HC;
                a[t].inject_out = dio + (size_t) t * HC; a[t].mixed = dmix + (size_t) t * N;
            }
            std::vector<float> out[2];
            for (int which = 0; which < 2; ++which) {
                (void) hipMemcpy(dR, R.data(), R.size() * 4, hipMemcpyHostToDevice);
                (void) hipMemset(dmix, 0xff, TM * N * 4);
                (void) hipMemset(dio, 0xff, TM * HC * 4);
                (void) hipMemset(dlo, 0xff, TM * LR * 4);
                (void) hipMemset(drs, 0xff, TM * HC * 4);
                (void) hipDeviceSynchronize();
                const bool ran = which == 0 ? ps5mmv::hc_v2_read(a, T, nullptr) : launch(a, T, nullptr, g_st.xr);
                if (!ran || hipDeviceSynchronize() != hipSuccess) { (void) hipGetLastError(); same = false; break; }
                out[which].resize((size_t) T * (N + HC + LR + HC + D));
                float* o = out[which].data();
                (void) hipMemcpy(o, dmix, (size_t) T * N * 4, hipMemcpyDeviceToHost); o += (size_t) T * N;
                (void) hipMemcpy(o, dio, (size_t) T * HC * 4, hipMemcpyDeviceToHost); o += (size_t) T * HC;
                (void) hipMemcpy(o, dlo, (size_t) T * LR * 4, hipMemcpyDeviceToHost); o += (size_t) T * LR;
                (void) hipMemcpy(o, drs, (size_t) T * HC * 4, hipMemcpyDeviceToHost); o += (size_t) T * HC;
                (void) hipMemcpy(o, dR, (size_t) T * D * 4, hipMemcpyDeviceToHost);
            }
            same = same && out[0].size() == out[1].size() &&
                   std::memcmp(out[0].data(), out[1].data(), out[0].size() * 4) == 0;
        }
        if (!same) {
            std::fprintf(stderr, "strata ps5: STRATA_PS5_HC_V3 differs from the v2 read at T = %d: it runs up to T = %d\n",
                         T, max_t);
            break;
        }
        max_t = T;
    }
    (void) hipFree(dR); (void) hipFree(dbo); (void) hipFree(dinj); (void) hipFree(dwn); (void) hipFree(dlo);
    (void) hipFree(drs); (void) hipFree(dio); (void) hipFree(dmix); (void) hipFree(dwd); (void) hipFree(dwu);
    (void) hipFree(dwi);
    (void) hipMemset(g_st.cnt, 0, 64);
    (void) hipDeviceSynchronize();
    (void) hipGetLastError();
    g_st.max_t = max_t;
    std::fprintf(stderr, "strata ps5: STRATA_PS5_HC_V3=1: the two-kernel hyper-connection read runs up to %d tokens "
                         "(phase A x in %s; bitwise the v2 read on the check data)\n", max_t, g_st.xr ? "registers" : "LDS");
    return max_t > 0;
}

// hc_v2_read's contract.  False: nothing launched, the caller takes the next read.
bool hc_v3_read(const strata::kernels::FusedGrArgs* a, int n_tok, void* stream) {
    if (n_tok < 1 || n_tok > g_st.max_t) return false;
    if (a[0].q8_down != nullptr || a[0].q8_up != nullptr) return false;   // STRATA_HC_Q8: the engine's read
    for (int t = 0; t < n_tok; ++t)
        if (a[t].q8_mixed != nullptr) return false;                       // STRATA_QFUSE: the engine's read
    return launch(a, n_tok, (hipStream_t) stream, g_st.xr);
}
}  // namespace ps5hc3
