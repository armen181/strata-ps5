// dk_shexp.hip - the shared expert of a verify window: the engine's shared_expert_multi (7 kernels, linked from the
// running binary's libstrata_kernels.a, native BF16 gate as with --native) against ps5mmv::shexp (3 kernels), on the
// model's format combinations, cold weights, with an FP64 reference of the whole expert.
#include <hip/hip_runtime.h>
#include "ps5_dense_mmv.hip"
#include "dk_formats.hpp"
#include "strata/kernels/shared_expert.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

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
    const long avail = mem_available_mib();
    std::printf("MemAvailable %ld MiB\n", avail);
    if (avail < 1229) { std::printf("MemAvailable below 1.2 GB: not running\n"); return 3; }
    constexpr int N = 2560, F = 640, COPIES = 24;
    struct Combo { int g, u, d; };
    const Combo combos[] = {{dkf::kQ6K, dkf::kQ6K, dkf::kIQ4NL}, {dkf::kIQ4XS, dkf::kQ4K, dkf::kIQ4NL},
                            {dkf::kQ4K, dkf::kIQ4XS, dkf::kIQ4NL}, {dkf::kQ4K, dkf::kQ5K, dkf::kQ80}};
    strata::kernels::shared_expert_set_native_bf16(true);
    hipStream_t s;
    CK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0));
    CK(hipEventCreate(&e1));
    float *part, *dx, *dg, *du, *dgs, *dout, *dq;
    unsigned* cnt;
    CK(hipMalloc(&part, (size_t) 8 * 8 * 16384 * 4));
    CK(hipMalloc(&cnt, 1024));
    CK(hipMemset(cnt, 0, 1024));
    CK(hipMalloc(&dx, (size_t) 8 * N * 4));
    CK(hipMalloc(&dg, (size_t) 16 * F * 4));
    CK(hipMalloc(&du, (size_t) 16 * F * 4));
    CK(hipMalloc(&dgs, 64 * 4));
    CK(hipMalloc(&dout, (size_t) 8 * N * 4));
    CK(hipMalloc(&dq, (size_t) 16 * (N / 32) * 36));
    uint16_t* dxb;
    CK(hipMalloc(&dxb, (size_t) 8 * N * 2));
    std::printf("shared expert, T rows; old = shared_expert_multi (engine), new = ps5mmv::shexp; us per call incl. launch gaps;"
                " err = max|y-ref|/rms(ref)\n");
    for (const Combo& c : combos) {
        const size_t gb = (size_t) F * (N / 256) * dkf::block_bytes(c.g), ub = (size_t) F * (N / 256) * dkf::block_bytes(c.u),
                     db = (size_t) N * (F / 32) * dkf::block_bytes(c.d), gib = (size_t) N * 2;
        const size_t per = (gb + ub + db + gib + 255) & ~size_t(255);
        std::vector<uint8_t> hw(per, 0);
        dkf::Rng rng(77 + c.g * 3 + c.u * 5 + c.d);
        for (size_t b = 0; b < gb / dkf::block_bytes(c.g); ++b) dkf::random_block(c.g, hw.data() + b * dkf::block_bytes(c.g), rng);
        for (size_t b = 0; b < ub / dkf::block_bytes(c.u); ++b) dkf::random_block(c.u, hw.data() + gb + b * dkf::block_bytes(c.u), rng);
        for (size_t b = 0; b < db / dkf::block_bytes(c.d); ++b) dkf::random_block(c.d, hw.data() + gb + ub + b * dkf::block_bytes(c.d), rng);
        std::vector<uint16_t> wgi(N);
        for (auto& v : wgi) v = dkf::f32_to_bf16((float) (0.01 * rng.gauss()));
        std::memcpy(hw.data() + gb + ub + db, wgi.data(), gib);
        uint8_t* dw;
        CK(hipMalloc(&dw, per * COPIES));
        for (int k = 0; k < COPIES; ++k) CK(hipMemcpy(dw + k * per, hw.data(), per, hipMemcpyHostToDevice));
        // FP64 weights
        std::vector<double> Wg((size_t) F * N), Wu((size_t) F * N), Wd((size_t) N * F);
        for (int r = 0; r < F; ++r)
            for (int b = 0; b < N / 256; ++b) {
                dkf::dequant_block(c.g, hw.data() + ((size_t) r * (N / 256) + b) * dkf::block_bytes(c.g), Wg.data() + (size_t) r * N + 256 * b);
                dkf::dequant_block(c.u, hw.data() + gb + ((size_t) r * (N / 256) + b) * dkf::block_bytes(c.u), Wu.data() + (size_t) r * N + 256 * b);
            }
        for (int r = 0; r < N; ++r)
            for (int b = 0; b < F / 32; ++b)
                dkf::dequant_block(c.d, hw.data() + gb + ub + ((size_t) r * (F / 32) + b) * dkf::block_bytes(c.d), Wd.data() + (size_t) r * F + 32 * b);
        for (int T = 1; T <= maxT; ++T) {
            std::vector<float> hx((size_t) T * N);
            dkf::Rng xr(5 + T);
            for (auto& v : hx) { double g = xr.gauss(); if (xr.uni() < 0.01) g *= 10.0; v = (float) g; }
            CK(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
            std::vector<double> ref((size_t) T * N);
            for (int t = 0; t < T; ++t) {
                double gdot = 0;
                for (int i = 0; i < N; ++i) gdot += dkf::bf16_to_d(wgi[i]) * hx[(size_t) t * N + i];
                const double sg = 1.0 / (1.0 + std::exp(-gdot));
                std::vector<double> h(F);
                for (int r = 0; r < F; ++r) {
                    double a = 0, b2 = 0;
                    for (int i = 0; i < N; ++i) { a += Wg[(size_t) r * N + i] * hx[(size_t) t * N + i]; b2 += Wu[(size_t) r * N + i] * hx[(size_t) t * N + i]; }
                    h[r] = a / (1.0 + std::exp(-a)) * b2;
                }
                for (int r = 0; r < N; ++r) {
                    double a = 0;
                    for (int k = 0; k < F; ++k) a += Wd[(size_t) r * F + k] * h[k];
                    ref[(size_t) t * N + r] = sg * a;
                }
            }
            std::vector<float> hy((size_t) T * N);
            auto err_of = [&]() {
                CK(hipMemcpy(hy.data(), dout, hy.size() * 4, hipMemcpyDeviceToHost));
                double worst = 0;
                for (int t = 0; t < T; ++t) {
                    double ss = 0, md = 0;
                    for (int r = 0; r < N; ++r) { const double rv = ref[(size_t) t * N + r]; ss += rv * rv; md = std::max(md, std::fabs(hy[(size_t) t * N + r] - rv)); }
                    worst = std::max(worst, md / std::sqrt(ss / N));
                }
                return worst;
            };
            auto old_call = [&](int k) {
                const uint8_t* w = dw + (size_t) k * per;
                strata::kernels::NativeSharedWeights nsw;
                nsw.gate_type = c.g; nsw.gate_data = w; nsw.up_type = c.u; nsw.up_data = w + gb;
                nsw.down_type = c.d; nsw.down_data = w + gb + ub; nsw.q8_1 = dq;
                strata::kernels::shared_expert_multi(T, dx, dxb, nsw, (const uint16_t*) (w + gb + ub + db), dg, du, dgs, dout, N, F,
                                                     s, nullptr, 0);
            };
            auto new_call = [&](int k) {
                const uint8_t* w = dw + (size_t) k * per;
                return ps5mmv::shexp(T, dx, N, c.g, w, c.u, w + gb, c.d, w + gb + ub, (const uint16_t*) (w + gb + ub + db), dg, du,
                                     dout, N, N, F, part, cnt, s);
            };
            old_call(0);
            CK(hipStreamSynchronize(s));
            const double eo = err_of();
            CK(hipMemsetAsync(dout, 0xff, hy.size() * 4, s));
            const bool ok = new_call(0);
            CK(hipStreamSynchronize(s));
            CK(hipGetLastError());
            const double en = ok ? err_of() : -1;
            auto time_it = [&](auto&& fn) {
                double best = 1e30;
                fn(0); fn(1);
                for (int rep = 0; rep < 3; ++rep) {
                    CK(hipEventRecord(e0, s));
                    for (int i = 0; i < 120; ++i) fn(i % COPIES);
                    CK(hipEventRecord(e1, s));
                    CK(hipEventSynchronize(e1));
                    float ms = 0;
                    CK(hipEventElapsedTime(&ms, e0, e1));
                    best = std::min(best, (double) ms * 1000.0 / 120);
                }
                return best;
            };
            const double to = time_it(old_call);
            const double tn = ok ? time_it(new_call) : -1;
            const double mb = (gb + ub + db) / 1e6;
            std::printf("%-6s/%-6s/%-6s T%d | old %6.1f us %5.1f GB/s err %8.2e | new %6.1f us %5.1f GB/s err %8.2e | x%.2f\n",
                        dkf::type_name(c.g), dkf::type_name(c.u), dkf::type_name(c.d), T, to, mb / to * 1e3, eo, tn,
                        ok ? mb / tn * 1e3 : 0.0, en, ok ? to / tn : 0.0);
            std::fflush(stdout);
        }
        CK(hipFree(dw));
    }
    std::printf("MemAvailable at the end %ld MiB\n", mem_available_mib());
    return 0;
}
