// sl_check.hip - unit check and microbenchmark of ps5_mtp_sl.hip (round-2 spec 01). Run on the console with the server
// STOPPED and /data/bench/bench.lock held. Needs ps5_dense_mmv.hip (13-decode-kernels/) next to this file: the
// contiguous-head reference timing uses its dense() (one translation unit, so its kernels are defined once here).
//
//   cp ../13-decode-kernels/ps5_dense_mmv.hip .
//   /opt/rocm/bin/amdclang++ -O3 -std=c++20 --offload-arch=gfx1013 -x hip sl_check.hip -o sl_check
//   flock -w 900 /data/bench/bench.lock ./sl_check
//
// 1. correctness: random Q6_K rows (a 248,320-row "head", 521 MB, so that every call reads DRAM), random x with 1% of the
//    values x10; head_gather over a shuffled id list with empty slots (-1) against an FP64 host reference of ggml's
//    dequantize_row_q6_K on 2,048 sampled rows. Pass: max |y - ref| / rms(ref) < 2e-6 and every empty slot is -inf.
// 2. speed: head_gather for n = 33,088 / 40,525 / 48,717 / 106,299 rows (contiguous ids and shuffled ids), and dense()
//    (ps5_dense_mmv v4, the drafter's head path today) on the same number of contiguous rows; mean of 50 calls each.
#include "ps5_dense_mmv.hip"
#include "ps5_mtp_sl.hip"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("HIP error %s at %d\n", hipGetErrorString(e_), __LINE__); return 1; } } while (0)

static float h2f(uint16_t h) {   // IEEE half -> float (no denormal care needed for the scales used here)
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    uint32_t f;
    if (e == 0) f = s << 31;
    else f = (s << 31) | ((e - 15 + 127) << 23) | (m << 13);
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}
static double ref_row(const uint8_t* row, const float* x) {   // ggml dequantize_row_q6_K, then the dot in FP64
    double acc = 0.0;
    for (int sb = 0; sb < 10; ++sb) {
        const uint8_t* b = row + 210 * sb;
        const uint8_t* ql = b;
        const uint8_t* qh = b + 128;
        const int8_t* sc = (const int8_t*) (b + 192);
        uint16_t dh;
        std::memcpy(&dh, b + 208, 2);
        const double d = h2f(dh);
        for (int n = 0; n < 256; n += 128) {
            const int h = n / 128;
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = (int) ((ql[64 * h + l] & 0xF) | (((qh[32 * h + l] >> 0) & 3) << 4)) - 32;
                const int q2 = (int) ((ql[64 * h + l + 32] & 0xF) | (((qh[32 * h + l] >> 2) & 3) << 4)) - 32;
                const int q3 = (int) ((ql[64 * h + l] >> 4) | (((qh[32 * h + l] >> 4) & 3) << 4)) - 32;
                const int q4 = (int) ((ql[64 * h + l + 32] >> 4) | (((qh[32 * h + l] >> 6) & 3) << 4)) - 32;
                const int base = 256 * sb + n;
                acc += d * sc[8 * h + is + 0] * q1 * (double) x[base + l + 0];
                acc += d * sc[8 * h + is + 2] * q2 * (double) x[base + l + 32];
                acc += d * sc[8 * h + is + 4] * q3 * (double) x[base + l + 64];
                acc += d * sc[8 * h + is + 6] * q4 * (double) x[base + l + 96];
            }
        }
    }
    return acc;
}

int main() {
    const int V = 248320, N = 2560;
    const size_t RB = 2100;
    std::mt19937 rng(1234);
    std::vector<uint8_t> W((size_t) V * RB);
    for (auto& b : W) b = (uint8_t) rng();
    for (int r = 0; r < V; ++r)
        for (int sb = 0; sb < 10; ++sb) {   // a sane super-block scale: 2^-12 .. 2^-9 (fp16 exponent 3..6)
            const uint16_t d = (uint16_t) (((3 + rng() % 4) << 10) | (rng() & 1023));
            std::memcpy(&W[(size_t) r * RB + 210 * sb + 208], &d, 2);
        }
    std::vector<float> x(N);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int i = 0; i < N; ++i) x[i] = nd(rng) * (rng() % 100 == 0 ? 10.0f : 1.0f);

    uint8_t* dW = nullptr;
    float *dx = nullptr, *dy = nullptr;
    int32_t* dids = nullptr;
    CK(hipMalloc(&dW, W.size()));
    CK(hipMemcpy(dW, W.data(), W.size(), hipMemcpyHostToDevice));
    CK(hipMalloc(&dx, N * 4));
    CK(hipMemcpy(dx, x.data(), N * 4, hipMemcpyHostToDevice));
    CK(hipMalloc(&dy, (size_t) V * 4));
    CK(hipMalloc(&dids, (size_t) V * 4));
    hipStream_t s;
    CK(hipStreamCreate(&s));

    // 1. correctness: 48,717 slots, shuffled ids, the last 4,000 empty
    {
        const int n = 48717;
        std::vector<int32_t> ids(V);
        std::iota(ids.begin(), ids.end(), 0);
        std::shuffle(ids.begin(), ids.end(), rng);
        ids.resize(n);
        for (int i = n - 4000; i < n; ++i) ids[i] = -1;
        CK(hipMemcpy(dids, ids.data(), n * 4, hipMemcpyHostToDevice));
        if (!ps5sl::head_gather(14, dW, (long long) RB, dids, n, dx, N, dy, s)) { std::printf("head_gather declined\n"); return 1; }
        CK(hipStreamSynchronize(s));
        std::vector<float> y(n);
        CK(hipMemcpy(y.data(), dy, n * 4, hipMemcpyDeviceToHost));
        double worst = 0.0, rms = 0.0;
        int checked = 0, bad_inf = 0;
        for (int i = 0; i < n; i += 23) {
            if (ids[i] < 0) { bad_inf += !(std::isinf(y[i]) && y[i] < 0); continue; }
            const double r = ref_row(&W[(size_t) ids[i] * RB], x.data());
            rms += r * r;
            worst = std::max(worst, std::fabs((double) y[i] - r));
            ++checked;
        }
        for (int i = n - 4000; i < n; ++i) bad_inf += !(std::isinf(y[i]) && y[i] < 0);
        rms = std::sqrt(rms / std::max(1, checked));
        std::printf("correctness: %d rows checked, max |y - ref| / rms(ref) = %.3g, empty slots not -inf: %d -> %s\n",
                    checked, worst / rms, bad_inf, (worst / rms < 2e-6 && bad_inf == 0) ? "PASS" : "FAIL");
    }

    // 2. speed
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0));
    CK(hipEventCreate(&e1));
    for (int n : {33088, 40525, 48717, 106299}) {
        for (int shuffled = 0; shuffled < 2; ++shuffled) {
            std::vector<int32_t> ids(V);
            std::iota(ids.begin(), ids.end(), 0);
            if (shuffled) std::shuffle(ids.begin(), ids.end(), rng);
            ids.resize(n);
            if (!shuffled) std::sort(ids.begin(), ids.end());
            CK(hipMemcpy(dids, ids.data(), n * 4, hipMemcpyHostToDevice));
            for (int w = 0; w < 5; ++w) ps5sl::head_gather(14, dW, (long long) RB, dids, n, dx, N, dy, s);
            CK(hipEventRecord(e0, s));
            for (int it = 0; it < 50; ++it) ps5sl::head_gather(14, dW, (long long) RB, dids, n, dx, N, dy, s);
            CK(hipEventRecord(e1, s));
            CK(hipEventSynchronize(e1));
            float ms = 0;
            CK(hipEventElapsedTime(&ms, e0, e1));
            std::printf("head_gather n %6d %s: %.1f us/call, %.0f GB/s\n", n, shuffled ? "shuffled  " : "contiguous",
                        1000.0 * ms / 50, (double) n * RB / (ms / 50 * 1e-3) / 1e9);
        }
        // the contiguous reference: ps5_dense_mmv v4 (KS 1 for n_out > 8192: no workspace touched)
        if (ps5mmv::dense(14, dW, dx, N, dy, n, N, n, 1, nullptr, nullptr, s)) {
            for (int w = 0; w < 5; ++w) ps5mmv::dense(14, dW, dx, N, dy, n, N, n, 1, nullptr, nullptr, s);
            CK(hipEventRecord(e0, s));
            for (int it = 0; it < 50; ++it) ps5mmv::dense(14, dW, dx, N, dy, n, N, n, 1, nullptr, nullptr, s);
            CK(hipEventRecord(e1, s));
            CK(hipEventSynchronize(e1));
            float ms = 0;
            CK(hipEventElapsedTime(&ms, e0, e1));
            std::printf("dense v4  n %6d contiguous: %.1f us/call, %.0f GB/s\n", n, 1000.0 * ms / 50,
                        (double) n * RB / (ms / 50 * 1e-3) / 1e9);
        }
    }
    // the full head (the drafter's head today), for the record
    if (ps5mmv::dense(14, dW, dx, N, dy, V, N, V, 1, nullptr, nullptr, s)) {
        CK(hipEventRecord(e0, s));
        for (int it = 0; it < 20; ++it) ps5mmv::dense(14, dW, dx, N, dy, V, N, V, 1, nullptr, nullptr, s);
        CK(hipEventRecord(e1, s));
        CK(hipEventSynchronize(e1));
        float ms = 0;
        CK(hipEventElapsedTime(&ms, e0, e1));
        std::printf("dense v4  full head (248,320 rows): %.1f us/call\n", 1000.0 * ms / 20);
    }
    return 0;
}
