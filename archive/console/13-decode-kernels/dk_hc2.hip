// dk_hc2.hip - where the persistent hyper-connection read (STRATA_HC_PERSIST=1) spends its time on gfx1013: a faithful
// copy of the kernel (hc_persist_copy.inc, generated from fused_gr.cu) with s_memrealtime stamps at its phase edges.
#include <hip/hip_runtime.h>
#include "strata/kernels/fused_gr.hpp"
#include "dk_formats.hpp"
#include <algorithm>
#include <cstdio>
#include <vector>
#include <cstring>
#include <cmath>

namespace dkhc {
using strata::kernels::FusedGrArgs;
using strata::kernels::kFusedGrMaxT;
// fused_gr.cu's constants and helpers (lines 36-57, 115-140 of the base file)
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
#include "hc_persist_copy.inc"
#include "hc_persist_v2.inc"
#include "hc_persist_v3.inc"
}  // namespace dkhc

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "HIP %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } } while (0)

template <int V> struct K;

int main() {
    using namespace dkhc;
    constexpr int COPIES = 4;
    const size_t wb = (size_t) LR * D + (size_t) D * LR + (size_t) HC * D;
    dkf::Rng rng(5);
    std::vector<uint16_t> hw(wb);
    for (size_t i = 0; i < wb; ++i) hw[i] = dkf::f32_to_bf16((float) (0.03 * rng.gauss()));
    uint16_t* dw;
    CK(hipMalloc(&dw, wb * 2 * COPIES));
    for (int c = 0; c < COPIES; ++c) CK(hipMemcpy(dw + c * wb, hw.data(), wb * 2, hipMemcpyHostToDevice));
    std::vector<float> hR((size_t) 8 * D), hwn(D);
    for (auto& x : hR) x = (float) rng.gauss();
    for (auto& x : hwn) x = (float) (1.0 + 0.3 * rng.gauss());
    float *dR, *dbo, *dinj, *dwn, *dlo, *drs, *dio, *dmix, *part, *ssp;
    unsigned* bar;
    unsigned long long* stamps;
    CK(hipMalloc(&dR, hR.size() * 4)); CK(hipMalloc(&dbo, 8 * N * 4)); CK(hipMalloc(&dinj, 8 * HC * 4));
    CK(hipMalloc(&dwn, D * 4)); CK(hipMalloc(&dlo, 8 * LR * 4)); CK(hipMalloc(&drs, 8 * HC * 4));
    CK(hipMalloc(&dio, 8 * HC * 4)); CK(hipMalloc(&dmix, 8 * N * 4));
    CK(hipMalloc(&part, (size_t) 8 * hcp::NR * hcp::NB * 4)); CK(hipMalloc(&ssp, 8 * hcp::NB * 4));
    CK(hipMalloc(&bar, 64 * 4)); CK(hipMemset(bar, 0, 64 * 4));
    CK(hipMalloc(&stamps, hcp::NB * 8 * 8));
    CK(hipMemcpy(dR, hR.data(), hR.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(dwn, hwn.data(), D * 4, hipMemcpyHostToDevice));
    CK(hipMemset(dbo, 0, 8 * N * 4)); CK(hipMemset(dinj, 0, 8 * HC * 4));
    hipStream_t s;
    CK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    std::printf("persist HC read copy (80 blocks x 256): phase times in us, mean over 20 calls of (max over blocks of the "
                "phase end - min over blocks of the call start)\n");
    std::vector<float> ref_out[9];
    std::printf("%2s | %7s | %7s %7s %7s %7s %7s | %8s\n", "vT", "event", "A down", "bar1", "B red", "bar2", "C up", "spreadA");
    for (int cur_ver = 0; cur_ver < 3; ++cur_ver)
    for (int T : {1, 2, 3, 4, 5, 8}) {
        CK(hipMemset(bar, 0, 64 * 4));   // a timed-out barrier leaves the abort word set
        CK(hipMemset(dmix, 0, 8 * N * 4));
        auto launch = [&](int c, bool st) {
            const int ver = cur_ver;
            hcp::PArgs f;
            for (int t = 0; t < T; ++t) {
                FusedGrArgs& a = f.a[t];
                a = FusedGrArgs{};
                const uint16_t* w = dw + (size_t) (c % COPIES) * wb;
                a.R = dR + (size_t) t * D; a.R_out = dR + (size_t) t * D; a.apply = false;
                a.bo_prev = dbo + t * N; a.inj_prev = dinj + t * HC; a.w_norm = dwn;
                a.w_down = w; a.w_up = w + (size_t) LR * D; a.w_inject = w + 2 * (size_t) LR * D;
                a.eps = 1e-6f; a.lo = dlo + t * LR; a.rs = drs + t * HC; a.inject_out = dio + t * HC; a.mixed = dmix + t * N;
            }
            f.part = part; f.ssp = ssp; f.bar = bar; f.partd = nullptr; f.sspd = nullptr; f.timeout_ticks = 200000000ULL;
            f.stamps = st ? stamps : nullptr;
            if (ver == 2) {
                hcp3::PArgs f3;
                std::memcpy((void*) &f3, (const void*) &f, sizeof f3);
                void (*k)(hcp3::PArgs) = nullptr;
                switch (T) {
                    case 1: k = hcp3::persist_kernel<1>; break; case 2: k = hcp3::persist_kernel<2>; break;
                    case 3: k = hcp3::persist_kernel<3>; break; case 4: k = hcp3::persist_kernel<4>; break;
                    case 5: k = hcp3::persist_kernel<5>; break; default: k = hcp3::persist_kernel<8>; break;
                }
                hipLaunchKernelGGL(k, dim3(hcp::NB), dim3(THREADS), 0, s, f3);
                return;
            }
            if (ver == 1) {
                hcp2::PArgs f2;
                std::memcpy((void*) &f2, (const void*) &f, sizeof f2);
                void (*k)(hcp2::PArgs) = nullptr;
                switch (T) {
                    case 1: k = hcp2::persist_kernel<1>; break; case 2: k = hcp2::persist_kernel<2>; break;
                    case 3: k = hcp2::persist_kernel<3>; break; case 4: k = hcp2::persist_kernel<4>; break;
                    case 5: k = hcp2::persist_kernel<5>; break; default: k = hcp2::persist_kernel<8>; break;
                }
                hipLaunchKernelGGL(k, dim3(hcp::NB), dim3(THREADS), 0, s, f2);
                return;
            }
            void (*k)(hcp::PArgs) = nullptr;
            switch (T) {
                case 1: k = hcp::persist_kernel<1>; break; case 2: k = hcp::persist_kernel<2>; break;
                case 3: k = hcp::persist_kernel<3>; break; case 4: k = hcp::persist_kernel<4>; break;
                case 5: k = hcp::persist_kernel<5>; break; default: k = hcp::persist_kernel<8>; break;
            }
            hipLaunchKernelGGL(k, dim3(hcp::NB), dim3(THREADS), 0, s, f);
        };
        for (int i = 0; i < 4; ++i) launch(i, false);
        CK(hipStreamSynchronize(s));
        CK(hipEventRecord(e0, s));
        for (int i = 0; i < 60; ++i) launch(i, false);
        CK(hipEventRecord(e1, s));
        CK(hipEventSynchronize(e1));
        float ms = 0;
        CK(hipEventElapsedTime(&ms, e0, e1));
        double ph[6] = {}, spread = 0;
        const int NS = 20;
        for (int i = 0; i < NS; ++i) {
            CK(hipMemset(stamps, 0, hcp::NB * 64));
            launch(i, true);
            CK(hipStreamSynchronize(s));
            std::vector<unsigned long long> h(hcp::NB * 8);
            CK(hipMemcpy(h.data(), stamps, h.size() * 8, hipMemcpyDeviceToHost));
            unsigned long long t0 = ~0ull, mx[6] = {}, mn1 = ~0ull;
            for (int b = 0; b < hcp::NB; ++b) {
                t0 = std::min(t0, h[b * 8 + 0]);
                for (int j = 1; j <= 5; ++j) mx[j] = std::max(mx[j], h[b * 8 + j]);
                mn1 = std::min(mn1, h[b * 8 + 1]);
            }
            double prev = 0;
            for (int j = 1; j <= 5; ++j) {
                const double tj = (mx[j] - t0) * 0.01;   // 100 MHz ticks -> us
                ph[j] += tj - prev;
                prev = tj;
            }
            spread += (mx[1] - mn1) * 0.01;
        }
        // outputs of this version, compared with the copy's (version 0) after the timing
        std::vector<float> outv((size_t) T * (N + LR + HC));
        CK(hipMemcpy(outv.data(), dmix, (size_t) T * N * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(outv.data() + (size_t) T * N, dlo, (size_t) T * LR * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(outv.data() + (size_t) T * (N + LR), dio, (size_t) T * HC * 4, hipMemcpyDeviceToHost));
        double rel = 0;
        if (cur_ver == 0) ref_out[T] = outv;
        else {
            double mref = 0, md = 0;
            for (size_t i = 0; i < outv.size(); ++i) {
                mref = std::max(mref, (double) std::fabs(ref_out[T][i]));
                md = std::max(md, (double) std::fabs(outv[i] - ref_out[T][i]));
            }
            rel = md / mref;
        }
        std::printf("v%d %2d | %7.1f | %7.1f %7.1f %7.1f %7.1f %7.1f | %8.1f | max rel diff vs copy %.2e\n", cur_ver, T, ms * 1000.0 / 60, ph[1] / NS, ph[2] / NS,
                    ph[3] / NS, ph[4] / NS, ph[5] / NS, spread / NS, rel);
    }
    return 0;
}
