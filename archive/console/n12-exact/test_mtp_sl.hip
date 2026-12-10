// test_mtp_sl.hip (13 Nov 2026): unit test of ps5_mtp_sl.hip's head_gather (patch mtp-sl-iq4xs) against a CPU
// reference written from ggml's dequantize_row_iq4_xs / dequantize_row_q6_K, on random blocks (every nibble, scale
// and sign occurs), random row ids with empty slots (-1), random FP32 x. Checks: the result for each row against the
// double-precision reference (relative to sum |w x|), -inf for empty slots, and that two launches agree bit for bit.
//   amdclang++ -O3 -std=c++20 --offload-arch=gfx1013 -x hip test_mtp_sl.hip ps5_mtp_sl.hip --hip-link -o test_mtp_sl
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace ps5sl {
bool head_gather(int ggml_type, const void* w, long long row_bytes, const int32_t* ids, int n, const float* x, int n_in,
                 float* y, void* stream);
}

static float h2f(uint16_t h) {
    const uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    float v = e == 0 ? std::ldexp((float) m, -24) : std::ldexp((float) (m | 0x400u), (int) e - 25);
    return s ? -v : v;
}

static const int8_t kIq4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

static void deq_iq4xs(const uint8_t* b, float* y) {   // block_iq4_xs: d, scales_h, scales_l[4], qs[128]
    const float d = h2f((uint16_t) (b[0] | (b[1] << 8)));
    const uint16_t sh = (uint16_t) (b[2] | (b[3] << 8));
    const uint8_t* sl = b + 4;
    const uint8_t* qs = b + 8;
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
        const float dl = d * (float) (ls - 32);
        for (int j = 0; j < 16; ++j) {
            y[32 * ib + j] = dl * (float) kIq4[qs[16 * ib + j] & 0xf];
            y[32 * ib + 16 + j] = dl * (float) kIq4[qs[16 * ib + j] >> 4];
        }
    }
}

static void deq_q6k(const uint8_t* b, float* y) {   // block_q6_K: ql[128], qh[64], scales[16], d
    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
    const float d = h2f((uint16_t) (b[208] | (b[209] << 8)));
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[n + l] = d * (float) sc[is] * (float) q1;
            y[n + l + 32] = d * (float) sc[is + 2] * (float) q2;
            y[n + l + 64] = d * (float) sc[is + 4] * (float) q3;
            y[n + l + 96] = d * (float) sc[is + 6] * (float) q4;
        }
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

int main() {
    const int nin = 2560, nsb = 10, rows = 6000, n = 4100;
    int failures = 0;
    std::mt19937 rng(20261113);
    for (const int type : {23, 14}) {
        const int bb = type == 23 ? 136 : 210;
        const long long rb = (long long) nsb * bb;
        std::vector<uint8_t> W((size_t) rows * (size_t) rb);
        for (auto& c : W) c = (uint8_t) (rng() & 0xffu);
        for (int r = 0; r < rows; ++r)   // finite FP16 super-block scales, 2^-7 .. 2^-1, either sign
            for (int s = 0; s < nsb; ++s) {
                uint8_t* b = W.data() + (size_t) r * (size_t) rb + (size_t) s * bb + (type == 23 ? 0 : 208);
                const uint16_t h = (uint16_t) (((rng() & 1u) << 15) | ((8u + rng() % 7u) << 10) | (rng() & 0x3ffu));
                b[0] = (uint8_t) (h & 0xffu);
                b[1] = (uint8_t) (h >> 8);
            }
        std::vector<int32_t> ids(n);
        for (int i = 0; i < n; ++i) ids[i] = rng() % 10 == 0 ? -1 : (int32_t) (rng() % (unsigned) rows);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> x(nin);
        for (auto& v : x) v = nd(rng);
        void* dW = nullptr;
        int32_t* dI = nullptr;
        float *dX = nullptr, *dY = nullptr;
        if (hipMalloc(&dW, W.size()) != hipSuccess || hipMalloc((void**) &dI, n * sizeof(int32_t)) != hipSuccess ||
            hipMalloc((void**) &dX, nin * sizeof(float)) != hipSuccess || hipMalloc((void**) &dY, n * sizeof(float)) != hipSuccess) {
            std::printf("hipMalloc failed\n");
            return 2;
        }
        hipMemcpy(dW, W.data(), W.size(), hipMemcpyHostToDevice);
        hipMemcpy(dI, ids.data(), n * sizeof(int32_t), hipMemcpyHostToDevice);
        hipMemcpy(dX, x.data(), nin * sizeof(float), hipMemcpyHostToDevice);
        std::vector<float> y(n), y2(n);
        const bool ok1 = ps5sl::head_gather(type, dW, rb, dI, n, dX, nin, dY, nullptr);
        hipDeviceSynchronize();
        hipMemcpy(y.data(), dY, n * sizeof(float), hipMemcpyDeviceToHost);
        hipMemset(dY, 0, n * sizeof(float));
        const bool ok2 = ps5sl::head_gather(type, dW, rb, dI, n, dX, nin, dY, nullptr);
        hipDeviceSynchronize();
        hipMemcpy(y2.data(), dY, n * sizeof(float), hipMemcpyDeviceToHost);
        const bool refused = !ps5sl::head_gather(type, dW, rb + 1, dI, n, dX, nin, dY, nullptr);   // wrong row size
        double worst = 0.0;
        int bad = 0, empty = 0;
        std::vector<float> deq(nin);
        for (int i = 0; i < n; ++i) {
            if (ids[i] < 0) {
                ++empty;
                if (!(std::isinf(y[i]) && y[i] < 0)) ++bad;
                continue;
            }
            const uint8_t* row = W.data() + (size_t) ids[i] * (size_t) rb;
            for (int s = 0; s < nsb; ++s) (type == 23 ? deq_iq4xs : deq_q6k)(row + (size_t) s * bb, deq.data() + 256 * s);
            double ref = 0.0, mag = 0.0;
            for (int k = 0; k < nin; ++k) {
                ref += (double) deq[k] * (double) x[k];
                mag += std::fabs((double) deq[k] * (double) x[k]);
            }
            const double rel = std::fabs((double) y[i] - ref) / (mag > 0.0 ? mag : 1.0);
            worst = std::max(worst, rel);
            if (!(rel <= 1e-5)) ++bad;
        }
        const bool same = std::memcmp(y.data(), y2.data(), n * sizeof(float)) == 0;
        const bool pass = ok1 && ok2 && refused && bad == 0 && same;
        std::printf("%s head (type %d): launch %s, %d rows (%d empty slots), worst |gpu - ref| / sum|w x| %.2e, %d bad, "
                    "repeat %s, wrong row size refused %s: %s\n",
                    type == 23 ? "IQ4_XS" : "Q6_K", type, ok1 && ok2 ? "ok" : "FAILED", n, empty, worst, bad,
                    same ? "bit-identical" : "DIFFERENT", refused ? "yes" : "NO", pass ? "PASS" : "FAIL");
        failures += pass ? 0 : 1;
        hipFree(dW);
        hipFree(dI);
        hipFree(dX);
        hipFree(dY);
    }
    return failures;
}
