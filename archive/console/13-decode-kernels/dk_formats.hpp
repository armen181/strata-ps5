// dk_formats.hpp - host side of the decode-kernel bench: random GGUF blocks of the right layout and the exact ggml
// dequantization (in double) for the reference.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace dkf {

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
    uint32_t u32() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (uint32_t) (s >> 16); }
    double uni() { return (u32() & 0xffffff) / 16777216.0; }
    double gauss() {
        double u = uni() + 1e-12, v = uni();
        return std::sqrt(-2 * std::log(u)) * std::cos(6.283185307179586 * v);
    }
};

inline uint16_t f32_to_f16(float f) {   // round to nearest even, normal range only (enough for scales)
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int e = (int) ((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e <= 0) return (uint16_t) sign;
    if (e >= 31) return (uint16_t) (sign | 0x7c00u);
    uint32_t h = sign | ((uint32_t) e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return (uint16_t) h;
}
inline double f16_to_d(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const double s = (h & 0x8000) ? -1.0 : 1.0;
    if (e == 0) return s * m * std::ldexp(1.0, -24);
    if (e == 31) return s * INFINITY;
    return s * (1024 + m) * std::ldexp(1.0, e - 25);
}
inline double bf16_to_d(uint16_t b) {
    uint32_t x = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}
inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

constexpr int kQ6K = 14, kQ5K = 13, kQ4K = 12, kIQ4XS = 23, kIQ4NL = 20, kQ80 = 8;
inline int block_bytes(int type) {
    switch (type) {
        case kQ6K: return 210;
        case kQ5K: return 176;
        case kQ4K: return 144;
        case kIQ4XS: return 136;
        case kIQ4NL: return 18;
        case kQ80: return 34;
    }
    return 0;
}
inline int block_elems(int type) { return (type == kIQ4NL || type == kQ80) ? 32 : 256; }
inline const char* type_name(int type) {
    switch (type) {
        case kQ6K: return "Q6_K";
        case kQ5K: return "Q5_K";
        case kQ4K: return "Q4_K";
        case kIQ4XS: return "IQ4_XS";
        case kIQ4NL: return "IQ4_NL";
        case kQ80: return "Q8_0";
    }
    return "?";
}

// one random block: codes uniform, scales in the ranges the quantizers produce
inline void random_block(int type, uint8_t* b, Rng& r) {
    const int n = block_bytes(type);
    for (int i = 0; i < n; ++i) b[i] = (uint8_t) r.u32();
    if (type == kQ6K) {
        for (int i = 0; i < 16; ++i) b[192 + i] = (uint8_t) (int8_t) ((int) (r.u32() % 255) - 127);
        const uint16_t d = f32_to_f16((float) (2e-4 * (0.5 + r.uni())));
        std::memcpy(b + 208, &d, 2);
    } else if (type == kQ5K || type == kQ4K) {
        const uint16_t d = f32_to_f16((float) (1e-3 * (0.5 + r.uni()))), dm = f32_to_f16((float) (5e-4 * (0.5 + r.uni())));
        std::memcpy(b, &d, 2);
        std::memcpy(b + 2, &dm, 2);
    } else if (type == kIQ4XS) {
        const uint16_t d = f32_to_f16((float) (1e-3 * (0.5 + r.uni())));
        std::memcpy(b, &d, 2);
    } else if (type == kIQ4NL || type == kQ80) {
        const uint16_t d = f32_to_f16((float) ((type == kQ80 ? 2e-4 : 2e-3) * (0.5 + r.uni())));
        std::memcpy(b, &d, 2);
    }
}

static const int8_t kIQ4NLvals[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

inline void scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// ggml dequantize_row_* for one block, in double
inline void dequant_block(int type, const uint8_t* b, double* y) {
    if (type == kQ6K) {
        const uint8_t* ql = b;
        const uint8_t* qh = b + 128;
        const int8_t* sc = (const int8_t*) (b + 192);
        uint16_t dh;
        std::memcpy(&dh, b + 208, 2);
        const double d = f16_to_d(dh);
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = ((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = ((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[n + l + 0] = d * sc[is + 0] * q1;
                y[n + l + 32] = d * sc[is + 2] * q2;
                y[n + l + 64] = d * sc[is + 4] * q3;
                y[n + l + 96] = d * sc[is + 6] * q4;
            }
            ql += 64; qh += 32; sc += 8;
        }
    } else if (type == kQ4K || type == kQ5K) {
        uint16_t dh, mh;
        std::memcpy(&dh, b, 2);
        std::memcpy(&mh, b + 2, 2);
        const double d = f16_to_d(dh), mn = f16_to_d(mh);
        const uint8_t* scales = b + 4;
        const uint8_t* qh = b + 16;
        const uint8_t* q = type == kQ4K ? b + 16 : b + 48;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            int sc, m;
            scale_min_k4(is + 0, scales, sc, m);
            const double d1 = d * sc, m1 = mn * m;
            scale_min_k4(is + 1, scales, sc, m);
            const double d2 = d * sc, m2 = mn * m;
            for (int l = 0; l < 32; ++l) {
                const int hb = type == kQ5K ? ((qh[l] & u1) ? 16 : 0) : 0;
                y[j + l] = d1 * ((q[l] & 0xF) + hb) - m1;
            }
            for (int l = 0; l < 32; ++l) {
                const int hb = type == kQ5K ? ((qh[l] & u2) ? 16 : 0) : 0;
                y[j + 32 + l] = d2 * ((q[l] >> 4) + hb) - m2;
            }
            q += 32; is += 2; u1 <<= 2; u2 <<= 2;
        }
    } else if (type == kIQ4NL) {
        uint16_t dh;
        std::memcpy(&dh, b, 2);
        const double d = f16_to_d(dh);
        for (int j = 0; j < 16; ++j) {
            y[j] = d * kIQ4NLvals[b[2 + j] & 0xf];
            y[j + 16] = d * kIQ4NLvals[b[2 + j] >> 4];
        }
    } else if (type == kQ80) {
        uint16_t dh;
        std::memcpy(&dh, b, 2);
        const double d = f16_to_d(dh);
        for (int j = 0; j < 32; ++j) y[j] = d * (int8_t) b[2 + j];
    } else if (type == kIQ4XS) {
        uint16_t dh, sh;
        std::memcpy(&dh, b, 2);
        std::memcpy(&sh, b + 2, 2);
        const double d = f16_to_d(dh);
        const uint8_t* sl = b + 4;
        const uint8_t* qs = b + 8;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((sl[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((sh >> 2 * ib) & 3) << 4);
            const double dl = d * (ls - 32);
            for (int j = 0; j < 16; ++j) {
                y[32 * ib + j] = dl * kIQ4NLvals[qs[j] & 0xf];
                y[32 * ib + j + 16] = dl * kIQ4NLvals[qs[j] >> 4];
            }
            qs += 16;
        }
    }
}

}  // namespace dkf
