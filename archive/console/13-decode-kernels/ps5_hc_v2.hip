// ps5_hc_v2.hip - STRATA_PS5_HC_V2=1: the verifier's persistent hyper-connection read with a coalesced up phase.
//
// The kernel is hc_persist_v2.inc: STRATA_HC_PERSIST=1's persist_kernel (fused_gr.cu, ffa80d7) with phase C reading
// each W_up row with 8 lanes (one 128-byte line per row per load) and a register cap that keeps all 80 blocks resident
// (__launch_bounds__(256, 10)). Phase C's per-row sum order differs (8 partial sums of 40, then a 3-step tree): on the
// console the outputs differed from the original's by at most 1.7e-8 relative (dk_hc2, logs/h7-hc-v3.log).
// hc_v2_init() allocates the workspace and, like fused_gr_persist_init, runs every T = 1..8 once against the default
// read (fused_gr_read_multi) with a 50 ms barrier timeout; a T that times out or differs (> 1e-4) is not taken.
// hc_v2_read() returns false (nothing launched) when it does not run: then the caller takes the engine's own reads.
#include <hip/hip_runtime.h>
#include "strata/kernels/fused_gr.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace ps5mmv {
namespace hcv2 {
using strata::kernels::FusedGrArgs;
using strata::kernels::kFusedGrMaxT;
constexpr int N = 2560, HC = 4, D = N * HC, LR = 320, THREADS = 256;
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
__device__ __forceinline__ float dot8u_ptr(const Bf16x8& w, const float* x) {
    const float4* x4 = reinterpret_cast<const float4*>(x);
    return dot8u(w, x4[0], x4[1]);
}
__device__ __forceinline__ float dot8(const uint4 w, const float* x) { return dot8u_ptr(unpack8(w), x); }
#include "hc_persist_v2.inc"

struct State {
    float* part = nullptr;
    float* ssp = nullptr;
    unsigned* bar = nullptr;
    int max_t = 0;
    bool tried = false;
};
State g_st;
using KFn = void (*)(hcp2::PArgs);
KFn kernel_for(int T) {
    switch (T) {
        case 1: return hcp2::persist_kernel<1, false>;
        case 2: return hcp2::persist_kernel<2, false>;
        case 3: return hcp2::persist_kernel<3, false>;
        case 4: return hcp2::persist_kernel<4, false>;
        case 5: return hcp2::persist_kernel<5, false>;
        case 6: return hcp2::persist_kernel<6, false>;
        case 7: return hcp2::persist_kernel<7, false>;
        case 8: return hcp2::persist_kernel<8, false>;
    }
    return nullptr;
}
void launch(const FusedGrArgs* a, int n_tok, hipStream_t s, unsigned long long ticks) {
    hcp2::PArgs f;
    for (int t = 0; t < n_tok; ++t) f.a[t] = a[t];
    f.part = g_st.part; f.ssp = g_st.ssp; f.bar = g_st.bar; f.partd = nullptr; f.sspd = nullptr;
    f.timeout_ticks = ticks; f.stamps = nullptr;
    hipLaunchKernelGGL(kernel_for(n_tok), dim3(hcp2::NB), dim3(THREADS), 0, s, f);
}
}  // namespace hcv2

bool hc_v2_init() {
    using namespace hcv2;
    if (g_st.tried) return g_st.max_t > 0;
    g_st.tried = true;
    if (hipMalloc(&g_st.part, (size_t) kFusedGrMaxT * hcp2::NR * hcp2::NB * 4) != hipSuccess ||
        hipMalloc(&g_st.ssp, (size_t) kFusedGrMaxT * hcp2::NB * 4) != hipSuccess ||
        hipMalloc(&g_st.bar, 64 * 4) != hipSuccess || hipMemset(g_st.bar, 0, 64 * 4) != hipSuccess) {
        (void) hipGetLastError();
        std::fprintf(stderr, "strata ps5: STRATA_PS5_HC_V2=1 is off: workspace allocation failed\n");
        return false;
    }
    // the check: random weights and inputs with the pending write and the inject rows, against the default read
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto bf = [](float x) { uint32_t u; std::memcpy(&u, &x, 4); return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16); };
    const int TM = kFusedGrMaxT;
    std::vector<float> R((size_t) TM * D), bo((size_t) TM * N), inj((size_t) TM * HC), wn(D);
    for (auto& x : R) x = nd(rng);
    for (auto& x : bo) x = 0.5f * nd(rng);
    for (auto& x : inj) x = nd(rng);
    for (auto& x : wn) x = 1.0f + 0.3f * nd(rng);
    std::vector<uint16_t> wd((size_t) LR * D), wu((size_t) D * LR), wi((size_t) HC * D);
    for (auto& x : wd) x = bf(0.02f * nd(rng));
    for (auto& x : wu) x = bf(0.05f * nd(rng));
    for (auto& x : wi) x = bf(0.02f * nd(rng));
    float *dR, *dbo, *dinj, *dwn, *dxn, *dlo, *drs, *dio, *dmix;
    uint16_t *dwd, *dwu, *dwi;
    bool ok = hipMalloc(&dR, R.size() * 4) == hipSuccess && hipMalloc(&dbo, bo.size() * 4) == hipSuccess &&
              hipMalloc(&dinj, inj.size() * 4) == hipSuccess && hipMalloc(&dwn, wn.size() * 4) == hipSuccess &&
              hipMalloc(&dxn, (size_t) TM * D * 4) == hipSuccess && hipMalloc(&dlo, (size_t) TM * LR * 4) == hipSuccess &&
              hipMalloc(&drs, (size_t) TM * HC * 4) == hipSuccess && hipMalloc(&dio, (size_t) TM * HC * 4) == hipSuccess &&
              hipMalloc(&dmix, (size_t) TM * N * 4) == hipSuccess && hipMalloc(&dwd, wd.size() * 2) == hipSuccess &&
              hipMalloc(&dwu, wu.size() * 2) == hipSuccess && hipMalloc(&dwi, wi.size() * 2) == hipSuccess;
    if (!ok) {
        (void) hipGetLastError();
        std::fprintf(stderr, "strata ps5: STRATA_PS5_HC_V2=1 is off: check buffers could not be allocated\n");
        return false;
    }
    (void) hipMemcpy(dbo, bo.data(), bo.size() * 4, hipMemcpyHostToDevice);
    (void) hipMemcpy(dinj, inj.data(), inj.size() * 4, hipMemcpyHostToDevice);
    (void) hipMemcpy(dwn, wn.data(), wn.size() * 4, hipMemcpyHostToDevice);
    (void) hipMemcpy(dwd, wd.data(), wd.size() * 2, hipMemcpyHostToDevice);
    (void) hipMemcpy(dwu, wu.data(), wu.size() * 2, hipMemcpyHostToDevice);
    (void) hipMemcpy(dwi, wi.data(), wi.size() * 2, hipMemcpyHostToDevice);
    double worst = 0.0;
    int max_t = 0;
    for (int T = 1; T <= TM; ++T) {
        FusedGrArgs a[kFusedGrMaxT];
        for (int t = 0; t < T; ++t) {
            a[t] = FusedGrArgs{};
            a[t].R = dR + (size_t) t * D; a[t].R_out = dR + (size_t) t * D; a[t].apply = true;
            a[t].bo_prev = dbo + (size_t) t * N; a[t].inj_prev = dinj + (size_t) t * HC;
            a[t].w_norm = dwn; a[t].w_down = dwd; a[t].w_up = dwu; a[t].w_inject = dwi; a[t].eps = 1e-6f;
            a[t].lo = dlo + (size_t) t * LR; a[t].rs = drs + (size_t) t * HC;
            a[t].inject_out = dio + (size_t) t * HC; a[t].mixed = dmix + (size_t) t * N;
        }
        std::vector<float> out[2];
        bool timed_out = false, err = false;
        for (int which = 0; which < 2; ++which) {
            (void) hipMemcpy(dR, R.data(), R.size() * 4, hipMemcpyHostToDevice);
            (void) hipMemset(dmix, 0xff, (size_t) TM * N * 4);
            (void) hipMemset(dio, 0xff, (size_t) TM * HC * 4);
            (void) hipDeviceSynchronize();
            if (which == 0) strata::kernels::fused_gr_read_multi(a, T, dxn, nullptr);
            else launch(a, T, nullptr, 5000000ULL);   // 50 ms at s_memrealtime's 100 MHz
            if (hipDeviceSynchronize() != hipSuccess) { (void) hipGetLastError(); err = true; break; }
            if (which == 1) {
                unsigned abort_word = 0;
                (void) hipMemcpy(&abort_word, g_st.bar + 48, sizeof abort_word, hipMemcpyDeviceToHost);
                if (abort_word != 0u) {
                    (void) hipMemset(g_st.bar, 0, 64 * 4);
                    (void) hipDeviceSynchronize();
                    timed_out = true;
                    break;
                }
            }
            out[which].resize((size_t) T * (N + HC + D));
            (void) hipMemcpy(out[which].data(), dmix, (size_t) T * N * 4, hipMemcpyDeviceToHost);
            (void) hipMemcpy(out[which].data() + (size_t) T * N, dio, (size_t) T * HC * 4, hipMemcpyDeviceToHost);
            (void) hipMemcpy(out[which].data() + (size_t) T * (N + HC), dR, (size_t) T * D * 4, hipMemcpyDeviceToHost);
        }
        if (timed_out || err) break;
        double mref = 0.0, md = 0.0;
        bool finite = true;
        for (size_t i = 0; i < out[0].size(); ++i) {
            finite = finite && std::isfinite(out[1][i]);
            mref = std::fmax(mref, std::fabs((double) out[0][i]));
            md = std::fmax(md, std::fabs((double) out[1][i] - out[0][i]));
        }
        const double rel = md / (mref > 0 ? mref : 1.0);
        worst = std::fmax(worst, rel);
        if (!finite || rel >= 1e-4) break;
        max_t = T;
    }
    (void) hipFree(dR); (void) hipFree(dbo); (void) hipFree(dinj); (void) hipFree(dwn); (void) hipFree(dxn);
    (void) hipFree(dlo); (void) hipFree(drs); (void) hipFree(dio); (void) hipFree(dmix); (void) hipFree(dwd);
    (void) hipFree(dwu); (void) hipFree(dwi);
    (void) hipMemset(g_st.bar, 0, 64 * 4);
    (void) hipDeviceSynchronize();
    (void) hipGetLastError();
    g_st.max_t = max_t;
    std::fprintf(stderr, "strata ps5: STRATA_PS5_HC_V2=1: the coalesced persistent hyper-connection read runs up to %d "
                         "tokens (checked against the default read, max relative difference %.2g)\n", max_t, worst);
    return max_t > 0;
}

bool hc_v2_read(const strata::kernels::FusedGrArgs* a, int n_tok, void* stream) {
    using namespace hcv2;
    if (n_tok < 1 || n_tok > g_st.max_t) return false;
    if (a[0].q8_down != nullptr || a[0].q8_up != nullptr) return false;   // STRATA_HC_Q8: the engine's read
    for (int t = 0; t < n_tok; ++t)
        if (a[t].q8_mixed != nullptr) return false;                       // STRATA_QFUSE: the engine's read
    launch(a, n_tok, (hipStream_t) stream, 200000000ULL);                // 2 s, as the engine's run timeout
    return true;
}
}  // namespace ps5mmv
