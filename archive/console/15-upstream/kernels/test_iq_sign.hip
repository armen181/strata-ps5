// test_iq_sign.hip (1 Dec 2026): unit test of the patches iq-fast-sign and iq-mul24 (console/15-upstream/up_kernels.py).
//
// Those patches replace, in src/kernels/cuda/iq_kernels.cu, every i-quant sign expansion
//     signsN = __vcmpne4(<sign nibble spread to the four bytes>, 0);  ... __vsub4(g ^ signsN, signsN)
// by  signsN = ps5_iq_sbits(<sign nibble>);                          ... ps5_iq_sneg(g, signsN)
// and `signs = unpack_ksigns(v)` by `signs = ps5_iq_ksigns8(v)`, in both forms the file has:
//   K form (IQ2_XXS, IQ2_XS, IQ3_XXS): signs = unpack_ksigns(v); __vcmpne4(signs & 0x08040201, 0) for the low word,
//          __vcmpne4(signs & 0x80402010, 0) for the high word  ->  ps5_iq_sbits(signs), ps5_iq_sbits(signs >> 4)
//   P form (IQ2_S, IQ3_S): s = signs_packed_8[l0 / 2]; __vcmpne4(((s & 0x03) << 7) | ((s & 0x0C) << 21), 0) and
//          __vcmpne4(((s & 0x30) << 3) | ((s & 0xC0) << 17), 0)  ->  ps5_iq_sbits(s), ps5_iq_sbits(s >> 4)
// This test runs both expressions, exactly as written in the engine, on the GPU for every 32-bit word of the five
// codebooks (iq2xxs / iq2xs / iq2s: both words of each entry; iq3xxs, iq3s) against every sign byte (K form: also
// with junk above the byte, as the engine passes `aux32 >> shift`), both words, both forms, and a per-byte CPU
// reference. The old side is the engine's own emulation (strata/hip_compat/intrinsics.hpp, included below); the new
// side is iq_sign.inc, the very text the patch inserts. Part 2 checks ps5_iq_mul24 (iq_mul24.inc) against a * b for
// every a in [-2^23, 2^23) and b in 0..31 (the bound the IQ2/IQ3 scale multiplies stay inside).
// The codebooks are read from the serve tree's ggml-common.h (the header iq_kernels.cu includes), parsed on the host.
//
// Build and run on the console (T = the variants' serve tree, q38_variant_build.BASE_SRC):
//   T=/data/build/Strata-q38-serve-20261104
//   /opt/rocm/bin/amdclang++ -O3 -std=c++20 --offload-arch=gfx1013 -x hip test_iq_sign.hip -I$T/include -o test_iq_sign
//   ./test_iq_sign $T/third_party/ggml/ggml-common.h
// Prints one line per codebook and per check, then "test_iq_sign: PASS" (exit 0) or "test_iq_sign: FAIL" (exit 1).
#include <hip/hip_runtime.h>

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "strata/hip_compat/intrinsics.hpp"   // __vcmpne4 / __vsub4 as iq_kernels.cu sees them (via the cuda_runtime.h shim)

namespace ps5t {
#include "iq_sign.inc"
#include "iq_mul24.inc"

// iq_kernels.cu's unpack_ksigns, verbatim
__device__ __forceinline__ uint32_t unpack_ksigns(const uint8_t v) {
    const uint32_t p = __popc(v) & 1;
    const uint32_t s = v ^ p << 7;
    return s * 0x01010101;
}

__device__ __forceinline__ uint32_t ref_neg(uint32_t g, uint32_t nib) {   // byte i negated where bit i of nib is set
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i) {
        uint32_t b = (g >> (8 * i)) & 0xFFu;
        if ((nib >> i) & 1u) b = (0x100u - b) & 0xFFu;
        r |= b << (8 * i);
    }
    return r;
}

struct Bad { unsigned n; unsigned word, sign, what; };

__device__ void report(Bad* bad, uint32_t g, uint32_t s, unsigned what) {
    if (atomicAdd(&bad->n, 1u) == 0) { bad->word = g; bad->sign = s; bad->what = what; }
}

// one thread per (word, sign byte, junk variant)
__global__ void check_signs(const uint32_t* __restrict__ words, int n_words, Bad* bad, unsigned long long* checked) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long) n_words * 256 * 3) return;
    const uint32_t g = words[i / (256 * 3)];
    const uint32_t v = (uint32_t) (i / 3) & 0xFFu;
    const uint32_t junk = (i % 3) == 0 ? 0u : (i % 3) == 1 ? 0x5A5A5A00u : 0xFFFFFF00u;
    unsigned long long n = 0;
    {   // K form, written as in vec_dot_iq2_xxs_q8_1 / Split<16>::load (the engine's argument: aux32 >> (7 * k0 / 2))
        const uint32_t v32 = v | junk;
        const uint32_t signs = unpack_ksigns(v32);
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int old0 = __vsub4(g ^ signs0, signs0);
        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int old1 = __vsub4(g ^ signs1, signs1);
        const uint32_t nsigns = ps5_iq_ksigns8(v32);
        const int nsigns0 = ps5_iq_sbits(nsigns);
        const int new0 = ps5_iq_sneg(g, nsigns0);
        const int nsigns1 = ps5_iq_sbits(nsigns >> 4);
        const int new1 = ps5_iq_sneg(g, nsigns1);
        if (nsigns != (unpack_ksigns(v32) & 0xFFu)) report(bad, g, v32, 1);
        if (old0 != new0) report(bad, g, v32, 2);
        if (old1 != new1) report(bad, g, v32, 3);
        if ((uint32_t) old0 != ref_neg(g, signs & 0xFu)) report(bad, g, v32, 4);
        if ((uint32_t) old1 != ref_neg(g, (signs >> 4) & 0xFu)) report(bad, g, v32, 5);
        n += 2;
    }
    if (junk == 0) {   // P form, written as in vec_dot_iq3_s_q8_1 / Split<22>::load (s: a uint8_t, promoted)
        const uint8_t signs_packed_8[1] = {(uint8_t) v};
        const int l0 = 0;
        const int signs0 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21), 0x00000000);
        const int signs1 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17), 0x00000000);
        const int old0 = __vsub4(g ^ signs0, signs0);
        const int old1 = __vsub4(g ^ signs1, signs1);
        const int nsigns0 = ps5_iq_sbits(signs_packed_8[l0 / 2]);
        const int nsigns1 = ps5_iq_sbits(signs_packed_8[l0 / 2] >> 4);
        const int new0 = ps5_iq_sneg(g, nsigns0);
        const int new1 = ps5_iq_sneg(g, nsigns1);
        if (old0 != new0) report(bad, g, v, 6);
        if (old1 != new1) report(bad, g, v, 7);
        if ((uint32_t) old0 != ref_neg(g, v & 0xFu)) report(bad, g, v, 8);
        if ((uint32_t) old1 != ref_neg(g, v >> 4)) report(bad, g, v, 9);
        n += 2;
    }
    atomicAdd(checked, n);
}

// every a in [-2^23, 2^23), b = blockIdx.y in 0..31
__global__ void check_mul24(Bad* bad, unsigned long long* checked) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (1ll << 24)) return;
    const int a = (int) (i - (1ll << 23)), b = (int) blockIdx.y;
    if (ps5_iq_mul24(a, b) != a * b) report(bad, (uint32_t) a, (uint32_t) b, 10);
    if (ps5_iq_mul24(b, a) != b * a) report(bad, (uint32_t) a, (uint32_t) b, 11);
    if ((threadIdx.x & 255) == 0) atomicAdd(checked, 512ull);   // 256 threads x 2 checks
}
}  // namespace ps5t

static bool ck(hipError_t e, const char* what) {
    if (e != hipSuccess) { std::printf("%s: %s\n", what, hipGetErrorString(e)); return false; }
    return true;
}

// the hex numbers between GGML_TABLE_BEGIN(type, name, n) and GGML_TABLE_END() in ggml-common.h
static std::vector<uint64_t> table(const std::string& text, const char* name, int n) {
    std::vector<uint64_t> out;
    const std::string key = std::string(", ") + name + ", " + std::to_string(n) + ")";
    const size_t at = text.find(key);
    if (at == std::string::npos) return out;
    const size_t end = text.find("GGML_TABLE_END", at);
    size_t p = at + key.size();
    while (true) {
        p = text.find("0x", p);
        if (p == std::string::npos || p >= end) break;
        size_t q = p + 2;
        while (q < end && std::isxdigit((unsigned char) text[q])) ++q;
        out.push_back(std::stoull(text.substr(p + 2, q - p - 2), nullptr, 16));
        p = q;
    }
    return out;
}

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "/data/build/Strata-q38-serve-20261104/third_party/ggml/ggml-common.h";
    std::ifstream f(path);
    if (!f) { std::printf("cannot read %s\ntest_iq_sign: FAIL\n", path); return 1; }
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();
    struct T { const char* name; int n; bool wide; };
    const T tabs[] = {{"iq2xxs_grid", 256, true}, {"iq2xs_grid", 512, true}, {"iq2s_grid", 1024, true},
                      {"iq3xxs_grid", 256, false}, {"iq3s_grid", 512, false}};
    ps5t::Bad* bad = nullptr;
    unsigned long long* checked = nullptr;
    uint32_t* dw = nullptr;
    bool ok = ck(hipMalloc(&bad, sizeof(ps5t::Bad)), "hipMalloc") && ck(hipMalloc(&checked, 8), "hipMalloc") &&
              ck(hipMalloc(&dw, 2048 * sizeof(uint32_t)), "hipMalloc");
    for (const T& t : tabs) {
        if (!ok) break;
        const std::vector<uint64_t> v = table(text, t.name, t.n);
        if ((int) v.size() != t.n) { std::printf("%s: %zu entries read, want %d\n", t.name, v.size(), t.n); ok = false; break; }
        std::vector<uint32_t> w;
        int zero_bytes = 0;
        for (uint64_t e : v) {
            w.push_back((uint32_t) e);
            if (t.wide) w.push_back((uint32_t) (e >> 32));
        }
        for (uint32_t x : w)
            for (int i = 0; i < 4; ++i) zero_bytes += ((x >> (8 * i)) & 0xFFu) == 0;
        ps5t::Bad hb{};
        unsigned long long hc = 0;
        ok = ok && ck(hipMemcpy(dw, w.data(), w.size() * 4, hipMemcpyHostToDevice), "copy") &&
             ck(hipMemset(bad, 0, sizeof(ps5t::Bad)), "memset") && ck(hipMemset(checked, 0, 8), "memset");
        const long long threads = (long long) w.size() * 256 * 3;
        ps5t::check_signs<<<(unsigned) ((threads + 255) / 256), 256>>>(dw, (int) w.size(), bad, checked);
        ok = ok && ck(hipGetLastError(), "launch") && ck(hipDeviceSynchronize(), "sync") &&
             ck(hipMemcpy(&hb, bad, sizeof(hb), hipMemcpyDeviceToHost), "copy") && ck(hipMemcpy(&hc, checked, 8, hipMemcpyDeviceToHost), "copy");
        std::printf("%-12s %5zu words x 256 sign bytes: %llu sign expansions compared, %u differ%s, %d zero codebook bytes\n",
                    t.name, w.size(), hc, hb.n, hb.n ? "  <-- MISMATCH" : "", zero_bytes);
        if (hb.n) std::printf("  first: word 0x%08x sign 0x%08x check %u\n", hb.word, hb.sign, hb.what);
        ok = ok && hb.n == 0 && zero_bytes == 0 && hc == (unsigned long long) w.size() * 256 * 8;
    }
    if (ok) {
        ps5t::Bad hb{};
        unsigned long long hc = 0;
        ok = ck(hipMemset(bad, 0, sizeof(ps5t::Bad)), "memset") && ck(hipMemset(checked, 0, 8), "memset");
        ps5t::check_mul24<<<dim3((1u << 24) / 256, 32), 256>>>(bad, checked);
        ok = ok && ck(hipGetLastError(), "launch") && ck(hipDeviceSynchronize(), "sync") &&
             ck(hipMemcpy(&hb, bad, sizeof(hb), hipMemcpyDeviceToHost), "copy") && ck(hipMemcpy(&hc, checked, 8, hipMemcpyDeviceToHost), "copy");
        std::printf("ps5_iq_mul24: %llu products (a in [-2^23, 2^23), b in 0..31, both orders) compared, %u differ%s\n", hc,
                    hb.n, hb.n ? "  <-- MISMATCH" : "");
        if (hb.n) std::printf("  first: a %d b %u\n", (int) hb.word, hb.sign);
        ok = ok && hb.n == 0 && hc == (1ull << 24) * 32 * 2;
    }
    std::printf(ok ? "test_iq_sign: PASS\n" : "test_iq_sign: FAIL\n");
    return ok ? 0 : 1;
}
