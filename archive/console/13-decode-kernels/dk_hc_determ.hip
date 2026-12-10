// dk_hc_determ.hip - determinism of the persistent hyper-connection read: the faithful copy of the engine's kernel
// (hc_persist_copy.inc, STRATA_HC_PERSIST=1) and v2 (hc_persist_v2.inc, STRATA_PS5_HC_V2=1). (1) batch invariance: token t
// of a T-token read is bitwise the 1-token read of that token (mixed, lo, rs, inject_out), T = 2, 3, 4, 5, 8; (2) run to
// run: the T = 4 read 20 times, bitwise. Setup as dk_hc2 (BF16 weights N(0, 0.03), R rows N(0, 1)).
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


#include <fstream>
#include <string>
static long mem_available_mib() {
    std::ifstream f("/proc/meminfo");
    std::string k, unit;
    long v;
    while (f >> k >> v >> unit) if (k == "MemAvailable:") return v / 1024;
    return -1;
}
int main() {
    using namespace dkhc;
    const long avail = mem_available_mib();
    std::printf("MemAvailable %ld MiB\n", avail);
    if (avail < 1229) { std::printf("MemAvailable below 1.2 GB: not running\n"); return 3; }
    const size_t wb = (size_t) LR * D + (size_t) D * LR + (size_t) HC * D;
    dkf::Rng rng(5);
    std::vector<uint16_t> hw(wb);
    for (size_t i = 0; i < wb; ++i) hw[i] = dkf::f32_to_bf16((float) (0.03 * rng.gauss()));
    uint16_t* dw;
    CK(hipMalloc(&dw, wb * 2));
    CK(hipMemcpy(dw, hw.data(), wb * 2, hipMemcpyHostToDevice));
    std::vector<float> hR((size_t) 8 * D), hwn(D);
    for (auto& x : hR) x = (float) rng.gauss();
    for (auto& x : hwn) x = (float) (1.0 + 0.3 * rng.gauss());
    float *dR, *dbo, *dinj, *dwn, *dlo, *drs, *dio, *dmix, *part, *ssp;
    unsigned* bar;
    CK(hipMalloc(&dR, hR.size() * 4)); CK(hipMalloc(&dbo, 8 * N * 4)); CK(hipMalloc(&dinj, 8 * HC * 4));
    CK(hipMalloc(&dwn, D * 4)); CK(hipMalloc(&dlo, 8 * LR * 4)); CK(hipMalloc(&drs, 8 * HC * 4));
    CK(hipMalloc(&dio, 8 * HC * 4)); CK(hipMalloc(&dmix, 8 * N * 4));
    CK(hipMalloc(&part, (size_t) 8 * hcp::NR * hcp::NB * 4)); CK(hipMalloc(&ssp, 8 * hcp::NB * 4));
    CK(hipMalloc(&bar, 64 * 4)); CK(hipMemset(bar, 0, 64 * 4));
    CK(hipMemcpy(dR, hR.data(), hR.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(dwn, hwn.data(), D * 4, hipMemcpyHostToDevice));
    CK(hipMemset(dbo, 0, 8 * N * 4)); CK(hipMemset(dinj, 0, 8 * HC * 4));
    hipStream_t s;
    CK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    // tok[j] = the R row slot j reads; returns the outputs of slots 0..T-1 as [mixed T*N | lo T*LR | rs T*HC | inj T*HC]
    auto read = [&](int ver, int T, const int* tok) {
        hcp::PArgs f;
        for (int j = 0; j < T; ++j) {
            FusedGrArgs& a = f.a[j];
            a = FusedGrArgs{};
            a.R = dR + (size_t) tok[j] * D; a.R_out = dR + (size_t) tok[j] * D; a.apply = false;
            a.bo_prev = dbo + j * N; a.inj_prev = dinj + j * HC; a.w_norm = dwn;
            a.w_down = dw; a.w_up = dw + (size_t) LR * D; a.w_inject = dw + 2 * (size_t) LR * D;
            a.eps = 1e-6f; a.lo = dlo + j * LR; a.rs = drs + j * HC; a.inject_out = dio + j * HC; a.mixed = dmix + j * N;
        }
        f.part = part; f.ssp = ssp; f.bar = bar; f.partd = nullptr; f.sspd = nullptr; f.timeout_ticks = 200000000ULL;
        f.stamps = nullptr;
        CK(hipMemsetAsync(dmix, 0xff, 8 * N * 4, s)); CK(hipMemsetAsync(dlo, 0xff, 8 * LR * 4, s));
        CK(hipMemsetAsync(drs, 0xff, 8 * HC * 4, s)); CK(hipMemsetAsync(dio, 0xff, 8 * HC * 4, s));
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
        } else {
            void (*k)(hcp::PArgs) = nullptr;
            switch (T) {
                case 1: k = hcp::persist_kernel<1>; break; case 2: k = hcp::persist_kernel<2>; break;
                case 3: k = hcp::persist_kernel<3>; break; case 4: k = hcp::persist_kernel<4>; break;
                case 5: k = hcp::persist_kernel<5>; break; default: k = hcp::persist_kernel<8>; break;
            }
            hipLaunchKernelGGL(k, dim3(hcp::NB), dim3(THREADS), 0, s, f);
        }
        CK(hipStreamSynchronize(s));
        CK(hipGetLastError());
        unsigned ab = 0;
        CK(hipMemcpy(&ab, bar + 48, 4, hipMemcpyDeviceToHost));
        if (ab != 0u) { std::printf("v%d T%d: the read aborted (barrier timeout)\n", ver, T); std::exit(1); }
        std::vector<float> o((size_t) T * (N + LR + 2 * HC));
        CK(hipMemcpy(o.data(), dmix, (size_t) T * N * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(o.data() + (size_t) T * N, dlo, (size_t) T * LR * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(o.data() + (size_t) T * (N + LR), drs, (size_t) T * HC * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(o.data() + (size_t) T * (N + LR + HC), dio, (size_t) T * HC * 4, hipMemcpyDeviceToHost));
        return o;
    };
    int bad_total = 0;
    const char* vname[] = {"engine copy (HC_PERSIST=1)", "v2 (PS5_HC_V2=1)"};
    for (int ver = 0; ver < 2; ++ver) {
        std::vector<std::vector<float>> one(8);
        for (int t = 0; t < 8; ++t) one[t] = read(ver, 1, &t);
        std::string bad_T;
        int tested = 0;
        for (int T : {2, 3, 4, 5, 8}) {
            int tok[8];
            for (int j = 0; j < T; ++j) tok[j] = j;
            const std::vector<float> o = read(ver, T, tok);
            ++tested;
            bool same = true;
            for (int j = 0; j < T; ++j) {
                const float* m1 = one[j].data();   // the 1-token read's [mixed | lo | rs | inj] of token j
                same = same && std::memcmp(o.data() + (size_t) j * N, m1, N * 4) == 0 &&
                       std::memcmp(o.data() + (size_t) T * N + (size_t) j * LR, m1 + N, LR * 4) == 0 &&
                       std::memcmp(o.data() + (size_t) T * (N + LR) + (size_t) j * HC, m1 + N + LR, HC * 4) == 0 &&
                       std::memcmp(o.data() + (size_t) T * (N + LR + HC) + (size_t) j * HC, m1 + N + LR + HC, HC * 4) == 0;
            }
            if (!same) bad_T += " " + std::to_string(T);
        }
        int rr_bad = 0;
        int tok4[4] = {0, 1, 2, 3}, tok8[8] = {7, 6, 5, 4, 3, 2, 1, 0};
        const std::vector<float> first = read(ver, 4, tok4);
        for (int rep = 1; rep < 20; ++rep) {
            (void) read(ver, 8, tok8);   // another read in between (the partials and the barrier words are reused)
            const std::vector<float> cur = read(ver, 4, tok4);
            if (std::memcmp(cur.data(), first.data(), cur.size() * 4) != 0) ++rr_bad;
        }
        std::printf("%-28s | batch-invariant (T = 2, 3, 4, 5, 8): %s | T=4 20 runs: %s\n", vname[ver],
                    bad_T.empty() ? "bitwise" : ("NO at T =" + bad_T).c_str(), rr_bad ? "DIFFER" : "bitwise identical");
        bad_total += !bad_T.empty() + rr_bad;
        (void) tested;
    }
    std::printf("%s\n", bad_total ? "SOME CHECKS FAILED" : "all checks bitwise");
    std::printf("MemAvailable at the end %ld MiB\n", mem_available_mib());
    return bad_total ? 1 : 0;
}
