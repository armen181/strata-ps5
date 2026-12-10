// dk_hc.hip - the hyper-connection read and the BF16 router / indexer GEMVs as the engine runs them (linked from
// the running binary's libstrata_kernels.a), timed alone on the console.
//
//   STRATA_HC_PERSIST=1 dk_hc [maxT]        (STRATA_MMVF_ROWS=1 for the rows variant of the BF16 GEMV)
// HC: 4 copies of a layer's 13.2 MB of BF16 weights are cycled so every call reads them from DRAM.
#include <hip/hip_runtime.h>
#include "strata/kernels/fused_gr.hpp"
#include "dk_formats.hpp"
#include "ps5_bf16_mmv.hip"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace strata::kernels {
void bf16_gemv_fp32_mmvf_multi(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy, int64_t n_in,
                               int64_t n_out, int n_tok, void* stream);
}

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "HIP %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } } while (0)

static long mem_available_mib() {
    std::ifstream f("/proc/meminfo");
    std::string k, unit;
    long v;
    while (f >> k >> v >> unit)
        if (k == "MemAvailable:") return v / 1024;
    return -1;
}

int main(int argc, char** argv) {
    const int maxT = argc > 1 ? std::atoi(argv[1]) : 8;
    const char* only = argc > 2 ? argv[2] : "";
    const long avail = mem_available_mib();
    std::printf("MemAvailable %ld MiB, STRATA_HC_PERSIST=%s STRATA_MMVF_ROWS=%s\n", avail,
                std::getenv("STRATA_HC_PERSIST") ? std::getenv("STRATA_HC_PERSIST") : "-",
                std::getenv("STRATA_MMVF_ROWS") ? std::getenv("STRATA_MMVF_ROWS") : "-");
    if (avail < 1229) { std::printf("MemAvailable below 1.2 GB: not running\n"); return 3; }
    hipStream_t s;
    CK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0));
    CK(hipEventCreate(&e1));
    auto time_it = [&](auto&& fn, int reps) {
        double best = 1e30;
        fn(0);
        fn(1);
        for (int rep = 0; rep < 3; ++rep) {
            CK(hipEventRecord(e0, s));
            for (int i = 0; i < reps; ++i) fn(i);
            CK(hipEventRecord(e1, s));
            CK(hipEventSynchronize(e1));
            float ms = 0;
            CK(hipEventElapsedTime(&ms, e0, e1));
            best = std::min(best, (double) ms * 1000.0 / reps);
        }
        return best;
    };
    dkf::Rng rng(5);
    // ------------------------------------------------------------------ HC read
    if (!only[0] || std::strstr("hc", only)) {
        constexpr int N = 2560, HC = 4, D = N * HC, LR = 320, COPIES = 4;
        const size_t wb = (size_t) LR * D + (size_t) D * LR + (size_t) HC * D;   // bf16 elements a copy
        std::vector<uint16_t> hw(wb);
        for (size_t i = 0; i < (size_t) LR * D; ++i) hw[i] = dkf::f32_to_bf16((float) (0.02 * rng.gauss()));
        for (size_t i = (size_t) LR * D; i < 2 * (size_t) LR * D; ++i) hw[i] = dkf::f32_to_bf16((float) (0.05 * rng.gauss()));
        for (size_t i = 2 * (size_t) LR * D; i < wb; ++i) hw[i] = dkf::f32_to_bf16((float) (0.02 * rng.gauss()));
        uint16_t* dw;
        CK(hipMalloc(&dw, wb * 2 * COPIES));
        for (int c = 0; c < COPIES; ++c) CK(hipMemcpy(dw + c * wb, hw.data(), wb * 2, hipMemcpyHostToDevice));
        std::vector<float> hR((size_t) 8 * D), hbo((size_t) 8 * N), hinj(8 * HC), hwn(D);
        for (auto& x : hR) x = (float) rng.gauss();
        for (auto& x : hbo) x = (float) (0.5 * rng.gauss());
        for (auto& x : hinj) x = (float) rng.gauss();
        for (auto& x : hwn) x = (float) (1.0 + 0.3 * rng.gauss());
        float *dR, *dbo, *dinj, *dwn, *dxn, *dlo, *drs, *dio, *dmix;
        CK(hipMalloc(&dR, hR.size() * 4)); CK(hipMalloc(&dbo, hbo.size() * 4)); CK(hipMalloc(&dinj, hinj.size() * 4));
        CK(hipMalloc(&dwn, hwn.size() * 4)); CK(hipMalloc(&dxn, (size_t) 16 * D * 4)); CK(hipMalloc(&dlo, 16 * LR * 4));
        CK(hipMalloc(&drs, 16 * HC * 4)); CK(hipMalloc(&dio, 16 * HC * 4)); CK(hipMalloc(&dmix, (size_t) 16 * N * 4));
        CK(hipMemcpy(dR, hR.data(), hR.size() * 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(dbo, hbo.data(), hbo.size() * 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(dinj, hinj.data(), hinj.size() * 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(dwn, hwn.data(), hwn.size() * 4, hipMemcpyHostToDevice));
        strata::kernels::fused_gr_persist_init();
        strata::kernels::fused_gr_check();
        std::printf("fused_gr variant %d\n", strata::kernels::fused_gr_variant());
        const double mb = (double) wb * 2 / 1e6;
        std::printf("HC read: %.2f MB of BF16 weights a call\n", mb);
        std::printf("%2s | %9s %8s | %9s %8s\n", "T", "persist", "GB/s", "multi", "GB/s");
        for (int T = 1; T <= maxT; ++T) {
            auto setup = [&](strata::kernels::FusedGrArgs* a, int c, bool apply) {
                const uint16_t* w = dw + (size_t) (c % COPIES) * wb;
                for (int t = 0; t < T; ++t) {
                    a[t] = strata::kernels::FusedGrArgs{};
                    a[t].R = dR + (size_t) t * D; a[t].R_out = dR + (size_t) t * D; a[t].apply = apply;
                    a[t].bo_prev = dbo + (size_t) t * N; a[t].inj_prev = dinj + t * HC;
                    a[t].w_norm = dwn; a[t].w_down = w; a[t].w_up = w + (size_t) LR * D; a[t].w_inject = w + 2 * (size_t) LR * D;
                    a[t].eps = 1e-6f; a[t].lo = dlo + t * LR; a[t].rs = drs + t * HC; a[t].inject_out = dio + t * HC;
                    a[t].mixed = dmix + (size_t) t * N;
                }
            };
            // apply=false keeps R unchanged between calls (the write-back is the same work)
            strata::kernels::FusedGrArgs a[16];
            setup(a, 0, false);
            const bool can_persist = strata::kernels::fused_gr_read_persist(a, T, s);
            CK(hipStreamSynchronize(s));
            double tp = -1;
            if (can_persist)
                tp = time_it([&](int i) { setup(a, i, false); strata::kernels::fused_gr_read_persist(a, T, s); }, 60);
            const double tm = time_it([&](int i) { setup(a, i, false); strata::kernels::fused_gr_read_multi(a, T, dxn, s); }, 60);
            std::printf("%2d | %9.1f %8.1f | %9.1f %8.1f\n", T, tp, can_persist ? mb * 1e3 / tp / 1e3 : 0.0, tm,
                        mb * 1e3 / tm / 1e3);
            std::fflush(stdout);
        }
        CK(hipFree(dw)); CK(hipFree(dR)); CK(hipFree(dbo)); CK(hipFree(dinj)); CK(hipFree(dwn)); CK(hipFree(dxn));
        CK(hipFree(dlo)); CK(hipFree(drs)); CK(hipFree(dio)); CK(hipFree(dmix));
    }
    // ------------------------------------------------------------------ BF16 GEMVs: router, indexer q / k
    if (!only[0] || std::strstr("bf16", only)) {
        struct B { const char* name; int n_in, n_out; };
        const B shapes[] = {{"router", 2560, 512}, {"idx_q", 2560, 512}, {"idx_k", 2560, 128}, {"ssm_ab", 2560, 48}};
        std::printf("%-7s %5s %5s T | %8s %7s | %8s %7s | %9s %9s\n", "bf16", "n_in", "n_out", "engine", "GB/s", "new",
                    "GB/s", "err_eng", "err_new");
        for (const B& b : shapes) {
            const size_t n = (size_t) b.n_in * b.n_out;
            const int copies = (int) std::max<size_t>(2, (48u << 20) / (n * 2) + 1);
            std::vector<uint16_t> hw(n);
            for (auto& v : hw) v = dkf::f32_to_bf16((float) (0.02 * rng.gauss()));
            uint16_t* dw;
            CK(hipMalloc(&dw, n * 2 * copies));
            for (int c = 0; c < copies; ++c) CK(hipMemcpy(dw + c * n, hw.data(), n * 2, hipMemcpyHostToDevice));
            float *dx, *dy;
            CK(hipMalloc(&dx, (size_t) 8 * b.n_in * 4));
            CK(hipMalloc(&dy, (size_t) 8 * b.n_out * 4));
            for (int T = 1; T <= maxT; ++T) {
                std::vector<float> hx((size_t) T * b.n_in);
                for (auto& v : hx) v = (float) rng.gauss();
                CK(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
                std::vector<double> ref((size_t) T * b.n_out);
                for (int t = 0; t < T; ++t)
                    for (int r = 0; r < b.n_out; ++r) {
                        double acc = 0;
                        for (int k = 0; k < b.n_in; ++k) acc += dkf::bf16_to_d(hw[(size_t) r * b.n_in + k]) * hx[(size_t) t * b.n_in + k];
                        ref[(size_t) t * b.n_out + r] = acc;
                    }
                std::vector<float> hy((size_t) T * b.n_out);
                auto err_of = [&]() {
                    CK(hipMemcpy(hy.data(), dy, hy.size() * 4, hipMemcpyDeviceToHost));
                    double worst = 0;
                    for (int t = 0; t < T; ++t) {
                        double ss = 0, md = 0;
                        for (int r = 0; r < b.n_out; ++r) {
                            const double rv = ref[(size_t) t * b.n_out + r];
                            ss += rv * rv;
                            md = std::max(md, std::fabs(hy[(size_t) t * b.n_out + r] - rv));
                        }
                        worst = std::max(worst, md / std::sqrt(ss / b.n_out));
                    }
                    return worst;
                };
                strata::kernels::bf16_gemv_fp32_mmvf_multi(dx, b.n_in, dw, dy, b.n_out, b.n_in, b.n_out, T, s);
                CK(hipStreamSynchronize(s));
                const double ee = err_of();
                const double te = time_it([&](int i) {
                    strata::kernels::bf16_gemv_fp32_mmvf_multi(dx, b.n_in, dw + (size_t) (i % copies) * n, dy, b.n_out,
                                                               b.n_in, b.n_out, T, s);
                }, 200);
                CK(hipMemsetAsync(dy, 0xff, hy.size() * 4, s));
                const bool ok = ps5mmv::bf16_mmv(dw, dx, b.n_in, dy, b.n_out, b.n_in, b.n_out, T, s);
                CK(hipStreamSynchronize(s));
                double en = -1, tn = -1;
                if (ok) {
                    en = err_of();
                    tn = time_it([&](int i) {
                        ps5mmv::bf16_mmv(dw + (size_t) (i % copies) * n, dx, b.n_in, dy, b.n_out, b.n_in, b.n_out, T, s);
                    }, 200);
                }
                const double mbb = n * 2 / 1e6;
                std::printf("%-7s %5d %5d %d | %8.1f %7.1f | %8.1f %7.1f | %9.2e %9.2e\n", b.name, b.n_in, b.n_out, T, te,
                            mbb / te * 1e3, tn, ok ? mbb / tn * 1e3 : 0.0, ee, en);
                std::fflush(stdout);
            }
            CK(hipFree(dw)); CK(hipFree(dx)); CK(hipFree(dy));
        }
    }
    std::printf("MemAvailable at the end %ld MiB\n", mem_available_mib());
    return 0;
}
