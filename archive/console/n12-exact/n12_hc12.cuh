// n12_hc12.cuh - STRATA_PS5_HC12=1 (n12, 13 Nov 2026): the layers' hyper-connection down / up projections in a
// LOSSLESS 12-bit form, decoded to the very bf16 bits the arena held (the reads' arithmetic is unchanged).
//
// The matrix is the row-major bf16 array, in blocks of 64 values (every row length here, 10240 and 320, is a multiple
// of 64). Per block one 16-bit header: the block's base exponent e0 (bits 0..7), or - bit 15 set - the index (bits
// 0..14) of the block's verbatim bf16 copy in the side table. A block takes the 12-bit form when every value is a
// normal non-zero number and its exponents span at most 15 binades (e0 = emin - 1, nibble = exponent - e0 in 1..15);
// anything else (a zero, a subnormal, inf / nan, a wider span) keeps its block verbatim. (The 192 projections hold no
// zero: 99.04% of their 64-value blocks take the 12-bit form.)
//
// Per 8-value group (element i, i % 8 == 0) the planes hold 8 bytes of sign << 7 | mantissa and 4 bytes of exponent
// nibbles, laid out so that two values decode in one 32-bit word (the low and the high bf16 half):
//   bytes   L[8c .. 8c+7]  = v0 v2 v1 v3 v4 v6 v5 v7        (pair k: bytes of word k >> 1, shifted by 8 * (k & 1))
//   nibbles E32[c] bits    = v0 v2 v4 v6 | v1 v3 v5 v7       (pair k: (E >> 4k) & 0x000F000F)
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

namespace n12hc {
constexpr int kBlock = 64;
constexpr int kMaxEscapes = 32768;

struct DevDesc {
    const uint8_t* lp = nullptr;     // n bytes: sign << 7 | mantissa, in the group order above
    const uint8_t* ep = nullptr;     // n / 2 bytes: exponent nibbles, in the group order above
    const uint16_t* hdr = nullptr;   // n / 64 headers
    const uint16_t* side = nullptr;  // escaped blocks, 64 bf16 each (16-byte aligned)
};

inline int lpos(int j) { return (j & 4) | ((j & 1) << 1) | ((j >> 1) & 1); }   // byte of value j in its group
inline int epos(int j) { return (j >> 1) | ((j & 1) << 2); }                   // nibble of value j in its group

// host: encode n bf16 values (n % 64 == 0). False when more than kMaxEscapes blocks need the verbatim copy.
inline bool encode(const uint16_t* v, size_t n, std::vector<uint8_t>& L, std::vector<uint8_t>& E,
                   std::vector<uint16_t>& H, std::vector<uint16_t>& S) {
    L.assign(n, 0);
    E.assign(n / 2, 0);
    H.assign(n / kBlock, 0);
    S.clear();
    for (size_t b = 0; b < n / kBlock; ++b) {
        const uint16_t* x = v + b * kBlock;
        int emin = 255, emax = -1;
        bool bad = false;
        for (int j = 0; j < kBlock; ++j) {
            const int e = (x[j] >> 7) & 0xff;
            if (e == 0 || e == 255) bad = true;   // a zero, a subnormal, inf or nan: the block stays verbatim
            if (e < emin) emin = e;
            if (e > emax) emax = e;
        }
        if (!bad && emax - emin <= 14) {
            const int e0 = emin - 1;   // 0 <= e0 <= 253
            H[b] = (uint16_t) e0;
            for (int j = 0; j < kBlock; ++j) {
                const size_t i = b * kBlock + (size_t) j, g = i & ~(size_t) 7;
                const int jj = (int) (i & 7);
                L[g + (size_t) lpos(jj)] = (uint8_t) (((x[j] >> 8) & 0x80) | (x[j] & 0x7f));
                const int off = ((x[j] >> 7) & 0xff) - e0, sh = 4 * epos(jj);
                E[(g >> 1) + (size_t) (sh >> 3)] = (uint8_t) (E[(g >> 1) + (size_t) (sh >> 3)] | (off << (sh & 7)));
            }
        } else {
            if (S.size() / kBlock >= (size_t) kMaxEscapes) return false;
            H[b] = (uint16_t) (0x8000u | (unsigned) (S.size() / kBlock));
            S.insert(S.end(), x, x + kBlock);
        }
    }
    return true;
}

// host: one value back (the reference the device decode is checked against)
inline uint16_t decode_one(const uint8_t* L, const uint8_t* E, const uint16_t* H, const uint16_t* S, size_t i) {
    const unsigned h = H[i / kBlock];
    if (h & 0x8000u) return S[(size_t) (h & 0x7fffu) * kBlock + (i % kBlock)];
    const size_t g = i & ~(size_t) 7;
    const int j = (int) (i & 7), sh = 4 * epos(j);
    const unsigned sm = L[g + (size_t) lpos(j)];
    const unsigned off = (E[(g >> 1) + (size_t) (sh >> 3)] >> (sh & 7)) & 0xfu;
    return (uint16_t) (((sm & 0x80u) << 8) | (((h & 0xffu) + off) << 7) | (sm & 0x7fu));
}

#if defined(__HIPCC__)
// two values in one word: P = their sign/mantissa bytes as halfwords, O = their nibbles as halfwords
__device__ __forceinline__ unsigned hc12_pair(unsigned P, unsigned O, unsigned e0x2) {
    return ((P & 0x00800080u) << 8) | (P & 0x007f007fu) | ((O + e0x2) << 7);
}
// the 8 bf16 values from element i (a multiple of 8) as one uint4, packed as the bf16 matrix holds them. The three
// loads are independent, so they are all in flight at once; an escaped block (planes zero) is replaced afterwards.
__device__ __forceinline__ uint4 load8(const DevDesc& d, size_t i) {
    const uint2 l = __ldg(reinterpret_cast<const uint2*>(d.lp + i));
    const unsigned e = __ldg(reinterpret_cast<const unsigned*>(d.ep + (i >> 1)));
    const unsigned h = __ldg(d.hdr + (i >> 6));
    const unsigned e0x2 = (h & 0xffu) * 0x00010001u;
    uint4 r;
    r.x = hc12_pair(l.x & 0x00ff00ffu, e & 0x000f000fu, e0x2);
    r.y = hc12_pair((l.x >> 8) & 0x00ff00ffu, (e >> 4) & 0x000f000fu, e0x2);
    r.z = hc12_pair(l.y & 0x00ff00ffu, (e >> 8) & 0x000f000fu, e0x2);
    r.w = hc12_pair((l.y >> 8) & 0x00ff00ffu, (e >> 12) & 0x000f000fu, e0x2);
    if (h & 0x8000u) r = __ldg(reinterpret_cast<const uint4*>(d.side + (size_t) (h & 0x7fffu) * kBlock + (i & 63)));
    return r;
}
#endif

// n12_hc12.hip (host): the registry of the matrices kept only in this form, keyed by their WeightRef
bool on();                                                   // STRATA_PS5_HC12=1
bool stage(const void* weight_ref, const uint16_t* bf16, size_t n, std::string* err);
bool commit(std::string* err, uint64_t* bytes, uint64_t* escaped_blocks, uint64_t* blocks);
const void* handle_for(const void* weight_ref);              // the device handle (plane L), or null
const DevDesc* dev_by_handle(const void* handle);            // null when not a handle
bool decode_ref(const void* weight_ref, uint16_t* out, void* stream);   // bf16 into out (stream-ordered)
}  // namespace n12hc
