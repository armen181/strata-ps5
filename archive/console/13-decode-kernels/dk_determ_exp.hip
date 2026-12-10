// dk_determ_exp.hip - determinism of ps5mmv::expert_down (the routed experts' SwiGLU + IQ4_NL down, n_embd 2560, n_ff 640):
// (1) group invariance: every entry's output is bitwise the same when its group has 1..T entries (passes of 4, 3, 2, 1)
//     and when the entry is alone in its group; (2) run to run: the same window 20 times, bitwise.
// Windows as dk_experts (expdec_bench's "real" shape), gate / up rows random N(0, 1), blobs as dk_experts.
#include <hip/hip_runtime.h>
#include "ps5_dense_mmv.hip"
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
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "HIP %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } } while (0)
static long mem_available_mib() {
    std::ifstream f("/proc/meminfo");
    std::string k, unit;
    long v;
    while (f >> k >> v >> unit) if (k == "MemAvailable:") return v / 1024;
    return -1;
}
static uint16_t sane_half(std::mt19937& rng) {
    const uint32_t r = rng();
    return (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}
struct Window { int groups = 0, entries = 0; std::vector<int32_t> start, dst; };
static Window build_real(int T, int groups_req, std::mt19937& rng) {   // dk_experts' build_real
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
        for (size_t i = 0; i < picks[(size_t) g].size(); ++i) w.dst.push_back((int32_t) w.dst.size());
        w.start.push_back((int32_t) w.dst.size());
    }
    w.entries = (int) w.dst.size();
    return w;
}

int main() {
    const long avail = mem_available_mib();
    std::printf("MemAvailable %ld MiB\n", avail);
    if (avail < 1229) { std::printf("MemAvailable below 1.2 GB: not running\n"); return 3; }
    const int N = 2560, F = 640, POOL = 16, CAP = 80;
    const K::NativeExpertLayout L = K::native_expert_layout(21, 20, N, F);
    std::mt19937 rng(4321);
    std::vector<uint8_t> hpool(L.bytes * POOL);
    for (int b = 0; b < POOL; ++b) {
        uint8_t* blob = hpool.data() + (size_t) b * L.bytes;
        for (size_t i = 0; i + 4 <= L.bytes; i += 4) { const uint32_t r = rng(); std::memcpy(blob + i, &r, 4); }
        for (size_t k = 0; k < (size_t) N * (F / 32); ++k) { const uint16_t h = sane_half(rng); std::memcpy(blob + L.down_off + k * 18, &h, 2); }
    }
    uint8_t* dpool;
    CK(hipMalloc(&dpool, hpool.size()));
    CK(hipMemcpy(dpool, hpool.data(), hpool.size(), hipMemcpyHostToDevice));
    hipStream_t s;
    CK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    float *dgate, *dup, *dA, *dB;
    CK(hipMalloc(&dgate, (size_t) CAP * F * 4));
    CK(hipMalloc(&dup, (size_t) CAP * F * 4));
    CK(hipMalloc(&dA, (size_t) CAP * N * 4));
    CK(hipMalloc(&dB, (size_t) CAP * N * 4));
    unsigned long long *dptrA, *dptrB;
    int32_t *dstartA, *dstartB, *dngA, *dngB, *ddst;
    CK(hipMalloc(&dptrA, (size_t) CAP * 8)); CK(hipMalloc(&dptrB, (size_t) CAP * 8));
    CK(hipMalloc(&dstartA, (size_t) (CAP + 1) * 4)); CK(hipMalloc(&dstartB, (size_t) (CAP + 1) * 4));
    CK(hipMalloc(&dngA, 4)); CK(hipMalloc(&dngB, 4)); CK(hipMalloc(&ddst, (size_t) CAP * 4));
    int bad_total = 0;
    for (int T = 1; T <= 8; ++T) {
        std::mt19937 wr(77 + T);
        const Window w = build_real(T, 23, wr);
        std::vector<unsigned long long> pA((size_t) w.groups), pB((size_t) w.entries);
        std::vector<int32_t> sB((size_t) w.entries + 1);
        for (int g = 0; g < w.groups; ++g) {
            pA[(size_t) g] = (unsigned long long) (dpool + (size_t) (g % POOL) * L.bytes);
            for (int e = w.start[(size_t) g]; e < w.start[(size_t) g + 1]; ++e) pB[(size_t) e] = pA[(size_t) g];
        }
        for (int e = 0; e <= w.entries; ++e) sB[(size_t) e] = e;
        int maxg = 0;
        for (int g = 0; g < w.groups; ++g) maxg = std::max(maxg, w.start[(size_t) g + 1] - w.start[(size_t) g]);
        CK(hipMemcpy(dptrA, pA.data(), pA.size() * 8, hipMemcpyHostToDevice));
        CK(hipMemcpy(dptrB, pB.data(), pB.size() * 8, hipMemcpyHostToDevice));
        CK(hipMemcpy(dstartA, w.start.data(), w.start.size() * 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(dstartB, sB.data(), sB.size() * 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(dngA, &w.groups, 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(dngB, &w.entries, 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(ddst, w.dst.data(), w.dst.size() * 4, hipMemcpyHostToDevice));
        std::vector<float> hg((size_t) w.entries * F), hu((size_t) w.entries * F);
        std::mt19937 xr(5 + T);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto& v : hg) v = nd(xr);
        for (auto& v : hu) v = nd(xr);
        CK(hipMemcpy(dgate, hg.data(), hg.size() * 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(dup, hu.data(), hu.size() * 4, hipMemcpyHostToDevice));
        auto runA = [&]() {
            return ps5mmv::expert_down(20, N, F, (long long) L.down_off, (int) L.d_row, dptrA, dstartA, dngA, ddst, dgate, dup, dA,
                                       CAP, w.groups, s);
        };
        auto runB = [&]() {
            return ps5mmv::expert_down(20, N, F, (long long) L.down_off, (int) L.d_row, dptrB, dstartB, dngB, ddst, dgate, dup, dB,
                                       CAP, w.entries, s);
        };
        CK(hipMemsetAsync(dA, 0xff, (size_t) w.entries * N * 4, s));
        CK(hipMemsetAsync(dB, 0xff, (size_t) w.entries * N * 4, s));
        if (!runA() || !runB()) { std::printf("T%d: declined\n", T); return 1; }
        CK(hipStreamSynchronize(s));
        CK(hipGetLastError());
        std::vector<float> hA((size_t) w.entries * N), hB((size_t) w.entries * N), cur((size_t) w.entries * N);
        CK(hipMemcpy(hA.data(), dA, hA.size() * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(hB.data(), dB, hB.size() * 4, hipMemcpyDeviceToHost));
        size_t nonfin = 0;
        for (float v : hA) nonfin += !std::isfinite(v);
        const bool inv = std::memcmp(hA.data(), hB.data(), hA.size() * 4) == 0;
        int rr_bad = 0;
        for (int rep = 0; rep < 20; ++rep) {
            runB();
            runA();
            CK(hipStreamSynchronize(s));
            CK(hipMemcpy(cur.data(), dA, cur.size() * 4, hipMemcpyDeviceToHost));
            if (std::memcmp(cur.data(), hA.data(), cur.size() * 4) != 0) ++rr_bad;
        }
        std::printf("expert_down T%d: %2d groups, %2d entries, largest group %d | grouped = each entry alone: %s | 20 runs: %s%s\n",
                    T, w.groups, w.entries, maxg, inv ? "bitwise" : "NO", rr_bad ? "DIFFER" : "bitwise identical",
                    nonfin ? " (non-finite outputs!)" : "");
        bad_total += !inv + rr_bad + (nonfin != 0);
    }
    std::printf("%s\n", bad_total ? "SOME CHECKS FAILED" : "all checks bitwise");
    std::printf("MemAvailable at the end %ld MiB\n", mem_available_mib());
    return bad_total ? 1 : 0;
}
