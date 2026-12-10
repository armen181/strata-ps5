// q6_lane_check.cpp - host check of ps5_mtp_sl.hip's Q6_K lane decomposition (round-2 spec 01).
//
//   g++ -std=c++20 -O2 q6_lane_check.cpp -o q6_lane_check && ./q6_lane_check
//
// The GPU kernel gives one output row to a quad: lane q owns the 16-weight block a = q & 1 of the two
// halves h = q >> 1, for the four 32-weight sub-rows s. This file reproduces that mapping in portable C++,
// sums the four lanes, and compares the result with a direct FP64 reference of ggml's
// dequantize_row_q6_K arithmetic (include/strata/artifact/dequant.hpp). It checks the index arithmetic
// and the nibble/high-bit unpacking, not the GPU's memory path (sl_check.hip does that on the console).
//
// Pass: max |sum(lanes) - ref| / rms(ref) < 2e-6 over 2,000 random super-blocks - sl_check.hip's limit.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

float half_to_float(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1, exp = (h >> 10) & 31, man = h & 1023;
    uint32_t bits;
    if (exp == 0) bits = sign << 31;   // the test's scales are normal; zero is enough here
    else bits = (sign << 31) | ((exp - 15 + 127) << 23) | (man << 13);
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

uint32_t word(const uint8_t* p, int i) {
    uint32_t w;
    std::memcpy(&w, p + 4 * i, 4);
    return w;
}

// One lane's 64 products of one super-block: exactly ps5_mtp_sl.hip's q6_dot.
float lane_dot(const uint8_t* sb, int q, const float* x) {
    const int h = q >> 1, a = q & 1;
    const uint8_t* A = sb + 64 * h + 16 * a;
    const uint8_t* B = sb + 64 * h + 32 + 16 * a;
    const uint8_t* H = sb + 128 + 32 * h + 16 * a;
    const uint8_t* sc = sb + 192 + 8 * h;
    const float d = half_to_float((uint16_t) (sb[208] | (sb[209] << 8)));
    float res = 0.0f;
    for (int s = 0; s < 4; ++s) {
        float acc = 0.0f;
        const float* xb = x + 128 * h + 32 * s + 16 * a;
        for (int j = 0; j < 4; ++j) {
            const uint32_t aw = word(A, j), bw = word(B, j), hw = word(H, j);
            uint32_t v;
            if (s == 0) v = (aw & 0x0F0F0F0Fu) | ((hw << 4) & 0x30303030u);
            else if (s == 1) v = (bw & 0x0F0F0F0Fu) | ((hw << 2) & 0x30303030u);
            else if (s == 2) v = ((aw >> 4) & 0x0F0F0F0Fu) | (hw & 0x30303030u);
            else v = ((bw >> 4) & 0x0F0F0F0Fu) | ((hw >> 2) & 0x30303030u);
            for (int e = 0; e < 4; ++e)
                acc = std::fma((float) ((int) ((v >> (8 * e)) & 0xFFu) - 32), xb[4 * j + e], acc);
        }
        const int bi = a + 2 * s;
        const int32_t scale = (int32_t) (int8_t) sc[bi];
        res = std::fma(d * (float) scale, acc, res);
    }
    return res;
}

// The reference: dequantize the super-block (ggml's layout) and take the dot in FP64.
double reference_dot(const uint8_t* b, const float* x) {
    double acc = 0.0;
    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const int8_t* sc = (const int8_t*) (b + 192);
    const double d = half_to_float((uint16_t) (b[208] | (b[209] << 8)));
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = (int) ((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int q2 = (int) ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int q3 = (int) ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int q4 = (int) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            acc += d * sc[is + 0] * q1 * (double) x[n + l + 0];
            acc += d * sc[is + 2] * q2 * (double) x[n + l + 32];
            acc += d * sc[is + 4] * q3 * (double) x[n + l + 64];
            acc += d * sc[is + 6] * q4 * (double) x[n + l + 96];
        }
        ql += 64; qh += 32; sc += 8;
    }
    return acc;
}

}  // namespace

int main() {
    std::mt19937 rng(20261111u);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    double worst = 0.0, sum_sq = 0.0;
    const int blocks = 2000;
    for (int it = 0; it < blocks; ++it) {
        std::vector<uint8_t> sb(210);
        for (auto& byte : sb) byte = (uint8_t) rng();
        const uint16_t d = (uint16_t) (((3 + rng() % 4) << 10) | (rng() & 1023));   // 2^-12 .. 2^-9
        sb[208] = (uint8_t) d;
        sb[209] = (uint8_t) (d >> 8);
        std::vector<float> x(256);
        for (auto& v : x) v = normal(rng) * (rng() % 100 == 0 ? 10.0f : 1.0f);   // the unit check's 1% x10
        float lanes = 0.0f;
        for (int q = 0; q < 4; ++q) lanes += lane_dot(sb.data(), q, x.data());
        const double ref = reference_dot(sb.data(), x.data());
        worst = std::max(worst, std::fabs((double) lanes - ref));
        sum_sq += ref * ref;
    }
    const double rms = std::sqrt(sum_sq / blocks);
    const double rel = worst / rms;
    std::printf("Q6_K lane mapping: %d super-blocks, max |sum(lanes) - ref| / rms(ref) = %.3g -> %s\n", blocks, rel,
                rel < 2e-6 ? "PASS" : "FAIL");
    return rel < 2e-6 ? 0 : 1;
}
