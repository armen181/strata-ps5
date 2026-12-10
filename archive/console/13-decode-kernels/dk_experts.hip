// dk_experts.hip - the routed experts' down projection of a verify window (IQ3_S gate/up + IQ4_NL down, n_embd 2560,
// n_ff 640): the engine's native_expert_grouped (linked from the running binary's libstrata_kernels.a; STRATA_EXPDEC=1
// as configured) against its own gate/up phase (native_expert_set_mode(-1, 3)) + ps5mmv::expert_down. Windows as
// expdec_bench's "real" shape (every token 10 experts out of `groups`), blobs cycled over an 80-blob pool (cold).
// Error: max |out - ref| / rms(ref) over all entries, ref = FP64 down of the engine's own FP32 gate / up rows.
#include <hip/hip_runtime.h>
#include "ps5_dense_mmv.hip"
#include "dk_formats.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace K = strata::kernels;
namespace strata::kernels {
void native_quantize_q8_1(const float* x, void* x_q8_1, int n_in, int ncols, void* stream);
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
uint16_t sane_half(std::mt19937& rng) {   // as expdec_bench: a finite fp16 of magnitude ~2^-10 .. 2^-6
    const uint32_t r = rng();
    return (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}
struct Window { int groups = 0, entries = 0; std::vector<int32_t> start, tok, dst; };
Window build_real(int T, int groups_req, std::mt19937& rng) {   // expdec_bench's build_real
    Window w;
    const int G = std::min(std::max(groups_req, 10), 10 * T);
    std::vector<std::vector<int>> picks((size_t) G);
    for (int k = 0; k < T; ++k) {
        std::vector<char> in((size_t) G, 0);
        int cnt = 0;
        for (int j = k; j < G; j += T) { in[(size_t) j] = 1; ++cnt; }
        std::vector<int> rest;
        for (int j = 0; j < G; ++j) if (!in[(size_t) j]) rest.push_back(j);
        std::shuffle(rest.begin(), rest.end(), rng);
        for (size_t i = 0; cnt < 10; ++i, ++cnt) in[(size_t) rest[i]] = 1;
        for (int j = 0; j < G; ++j) if (in[(size_t) j]) picks[(size_t) j].push_back(k);
    }
    w.groups = G;
    w.start.push_back(0);
    for (int g = 0; g < G; ++g) {
        for (int k : picks[(size_t) g]) { w.tok.push_back(k); w.dst.push_back((int32_t) w.dst.size()); }
        w.start.push_back((int32_t) w.dst.size());
    }
    w.entries = (int) w.dst.size();
    return w;
}

int main(int argc, char** argv) {
    const int maxT = argc > 1 ? std::atoi(argv[1]) : 5;
    const int groups_req = argc > 2 ? std::atoi(argv[2]) : 23;
    const long avail = mem_available_mib();
    std::printf("MemAvailable %ld MiB, STRATA_EXPDEC=%s\n", avail, std::getenv("STRATA_EXPDEC") ? std::getenv("STRATA_EXPDEC") : "-");
    if (avail < 1229) { std::printf("MemAvailable below 1.2 GB: not running\n"); return 3; }
    const int N = 2560, F = 640, POOL = 80;
    const K::NativeExpertLayout L = K::native_expert_layout(21, 20, N, F);
    std::printf("layout: gu_row %zu d_row %zu up_off %zu down_off %zu bytes %zu\n", L.gu_row, L.d_row, L.up_off, L.down_off, L.bytes);
    std::mt19937 rng(1234);
    std::vector<uint8_t> hpool(L.bytes * POOL);
    for (int b = 0; b < POOL; ++b) {
        uint8_t* blob = hpool.data() + (size_t) b * L.bytes;
        for (size_t i = 0; i + 4 <= L.bytes; i += 4) { const uint32_t r = rng(); std::memcpy(blob + i, &r, 4); }
        for (size_t k = 0; k < (size_t) 2 * F * (N / 256); ++k) { const uint16_t h = sane_half(rng); std::memcpy(blob + k * 110, &h, 2); }
        for (size_t k = 0; k < (size_t) N * (F / 32); ++k) { const uint16_t h = sane_half(rng); std::memcpy(blob + L.down_off + k * 18, &h, 2); }
    }
    uint8_t* dpool;
    CK(hipMalloc(&dpool, hpool.size()));
    CK(hipMemcpy(dpool, hpool.data(), hpool.size(), hipMemcpyHostToDevice));
    hipStream_t s;
    CK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0));
    CK(hipEventCreate(&e1));
    const int CAP = 80;   // entries / groups capacity (T <= 8 tokens x 10)
    const size_t fa = ((size_t) CAP * F * 4 + 255) & ~(size_t) 255;
    void* scratch;
    CK(hipMalloc(&scratch, 3 * fa + (size_t) CAP * (F / 32) * 36 + 4096));
    float *dout_old, *dout_new, *dx;
    void* dq;
    CK(hipMalloc(&dout_old, (size_t) CAP * N * 4));
    CK(hipMalloc(&dout_new, (size_t) CAP * N * 4));
    CK(hipMalloc(&dx, (size_t) 8 * N * 4));
    CK(hipMalloc(&dq, (size_t) 8 * (N / 32) * 36));
    const int NV = 16;   // plan variants (different blobs) cycled by the timing loop
    unsigned long long* dptr;
    int32_t *dstart, *dng, *ddst, *dtok;
    CK(hipMalloc(&dptr, (size_t) NV * CAP * 8));
    CK(hipMalloc(&dstart, (size_t) (CAP + 1) * 4));
    CK(hipMalloc(&dng, 4));
    CK(hipMalloc(&ddst, (size_t) CAP * 4));
    CK(hipMalloc(&dtok, (size_t) CAP * 4));
    std::printf("T groups entries | old (full) us | engine gate/up only us | + new down us = new total | x | err old / new\n");
    for (int T = 1; T <= maxT; ++T) {
        std::mt19937 wr(77 + T);
        const Window w = build_real(T, groups_req, wr);
        std::vector<unsigned long long> hptr((size_t) NV * CAP);
        std::vector<int> blob_of((size_t) NV * CAP);
        for (int v = 0; v < NV; ++v)
            for (int g = 0; g < w.groups; ++g) {
                const int b = (v * w.groups + g) % POOL;
                blob_of[(size_t) v * CAP + g] = b;
                hptr[(size_t) v * CAP + g] = (unsigned long long) (dpool + (size_t) b * L.bytes);
            }
        CK(hipMemcpy(dptr, hptr.data(), hptr.size() * 8, hipMemcpyHostToDevice));
        CK(hipMemcpy(dstart, w.start.data(), w.start.size() * 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(dng, &w.groups, 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(ddst, w.dst.data(), w.dst.size() * 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(dtok, w.tok.data(), w.tok.size() * 4, hipMemcpyHostToDevice));
        std::vector<float> hx((size_t) T * N);
        std::mt19937 xr(5 + T);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto& v : hx) v = nd(xr);
        CK(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
        K::native_quantize_q8_1(dx, dq, N, T, s);
        // native_expert_grouped's scratch planes for THIS call: gate, then up at align256(cap_entries * n_ff * 4)
        const size_t fa_call = ((size_t) w.entries * F * 4 + 255) & ~(size_t) 255;
        float* gate = (float*) scratch;
        float* up = (float*) ((uint8_t*) scratch + fa_call);
        auto old_call = [&](int v) {
            K::native_expert_set_mode(-1, 0);
            K::native_expert_grouped(L, dptr + (size_t) v * CAP, dstart, dng, ddst, dtok, w.groups, w.entries, dq, scratch, dout_old, s, w.groups);
        };
        auto gu_call = [&](int v) {
            K::native_expert_set_mode(-1, 3);
            K::native_expert_grouped(L, dptr + (size_t) v * CAP, dstart, dng, ddst, dtok, w.groups, w.entries, dq, scratch, dout_new, s, w.groups);
            K::native_expert_set_mode(-1, 0);
        };
        auto new_call = [&](int v) {
            gu_call(v);
            ps5mmv::expert_down(20, N, F, (long long) L.down_off, (int) L.d_row, dptr + (size_t) v * CAP, dstart, dng, ddst, gate, up,
                                dout_new, w.groups, w.groups, s);
        };
        // correctness on variant 0: the engine's gate/up rows, FP64 down from the blobs
        old_call(0);
        CK(hipStreamSynchronize(s));
        std::vector<float> ho((size_t) w.entries * N), hn((size_t) w.entries * N), hg((size_t) w.entries * F), hu((size_t) w.entries * F);
        CK(hipMemcpy(ho.data(), dout_old, ho.size() * 4, hipMemcpyDeviceToHost));
        CK(hipMemsetAsync(dout_new, 0xff, (size_t) w.entries * N * 4, s));
        new_call(0);
        CK(hipStreamSynchronize(s));
        CK(hipGetLastError());
        CK(hipMemcpy(hn.data(), dout_new, hn.size() * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(hg.data(), gate, hg.size() * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(hu.data(), up, hu.size() * 4, hipMemcpyDeviceToHost));
        double ss = 0, mo = 0, mn = 0;
        std::vector<double> wd(F), h(F);
        for (int g = 0; g < w.groups; ++g) {
            const uint8_t* blob = hpool.data() + (size_t) blob_of[g] * L.bytes;
            for (int e = w.start[g]; e < w.start[g + 1]; ++e) {
                for (int k = 0; k < F; ++k) { const double gt = hg[(size_t) e * F + k]; h[k] = gt / (1.0 + std::exp(-gt)) * hu[(size_t) e * F + k]; }
                for (int r = 0; r < N; ++r) {
                    for (int b = 0; b < F / 32; ++b) dkf::dequant_block(dkf::kIQ4NL, blob + L.down_off + (size_t) r * L.d_row + b * 18, wd.data() + 32 * b);
                    double a = 0;
                    for (int k = 0; k < F; ++k) a += wd[k] * h[k];
                    const size_t o = (size_t) w.dst[e] * N + r;
                    ss += a * a;
                    mo = std::max(mo, std::fabs(ho[o] - a));
                    mn = std::max(mn, std::fabs(hn[o] - a));
                }
            }
        }
        const double rms = std::sqrt(ss / ((double) w.entries * N));
        {
            size_t nfo = 0, nfn = 0, nfg = 0;
            for (float v : ho) nfo += !std::isfinite(v);
            for (float v : hn) nfn += !std::isfinite(v);
            for (size_t i = 0; i < hg.size(); ++i) nfg += !std::isfinite(hg[i]) || !std::isfinite(hu[i]);
            if (nfo || nfn || nfg || !std::isfinite(rms))
                std::printf("  (non-finite: engine out %zu, new out %zu, gate/up %zu of %zu; ref rms %g)\n", nfo, nfn, nfg, hg.size(), rms);
        }
        auto time_it = [&](auto&& fn) {
            double best = 1e30;
            fn(0); fn(1);
            for (int rep = 0; rep < 3; ++rep) {
                CK(hipEventRecord(e0, s));
                for (int i = 0; i < 64; ++i) fn(i % NV);
                CK(hipEventRecord(e1, s));
                CK(hipEventSynchronize(e1));
                float ms = 0;
                CK(hipEventElapsedTime(&ms, e0, e1));
                best = std::min(best, (double) ms * 1000.0 / 64);
            }
            return best;
        };
        const double to = time_it(old_call), tg = time_it(gu_call), tn = time_it(new_call);
        std::printf("T%d %2d %2d | %7.1f | %7.1f | %6.1f = %7.1f | x%.2f | %.2e / %.2e   (down: engine %.1f us, new %.1f us)\n", T, w.groups,
                    w.entries, to, tg, tn - tg, tn, to / tn, mo / rms, mn / rms, to - tg, tn - tg);
        std::fflush(stdout);
    }
    std::printf("MemAvailable at the end %ld MiB\n", mem_available_mib());
    return 0;
}
