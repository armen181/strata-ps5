// dk_determ.hip - determinism of ps5mmv::dense() and ps5mmv::shexp(): (1) batch invariance: row t of a T-row call is
// bitwise the single-row call of that row, T = 2..8; (2) run to run: the same call 20 times, with calls of other shapes
// in between (they reuse the K-split partials and counters), bitwise identical every time.
//   dk_determ        the current pick() (K split per shape)
//   dk_determ old    the negative control: the first pick() of 10 Nov (K split chosen from T), same checks
#include <hip/hip_runtime.h>
#include "ps5_dense_mmv.hip"
#include "dk_formats.hpp"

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
    while (f >> k >> v >> unit) if (k == "MemAvailable:") return v / 1024;
    return -1;
}
struct Shape { const char* name; int type, n_in, n_out; };

// the first pick() (as built into r5 / best3, sha 98587bc1...): KS followed T for qkv / attn_q and attn_gate
static ps5mmv::Pick pick_old(int type, int n_in, int n_out, int T) {
    const bool rr2_ok = type == 14 || type == 23;
    const int rr = (rr2_ok && T >= 5) ? 2 : 1;
    int ks;
    if (n_in > 4096) ks = 4;
    else if (n_out >= 8192) ks = (rr == 2 || T >= 8) ? 2 : 1;
    else if (n_out >= 4096) ks = rr == 2 ? 1 : 2;
    else ks = 4;
    if (n_out > 16384) ks = 1;
    const int nsb = n_in / 256;
    while (ks > 1 && nsb / ks < 2) ks /= 2;
    return {rr, ks};
}
static bool g_old = false;
static ps5mmv::Pick pick_any(int type, int n_in, int n_out, int T) {
    return g_old ? pick_old(type, n_in, n_out, T) : ps5mmv::pick(type, n_in, n_out, T);
}
static bool dense_any(int type, const void* w, const float* x, int ldx, float* y, int ldy, int n_in, int n_out, int T,
                      float* part, unsigned* cnt, hipStream_t s) {
    if (!g_old) return ps5mmv::dense(type, w, x, ldx, y, ldy, n_in, n_out, T, part, cnt, s);
    if (T < 1 || T > 8 || n_in % 256 != 0 || n_out <= 0) return false;   // dense() with pick_old()
    const ps5mmv::Pick pk = pick_old(type, n_in, n_out, T);
    if (pk.ks > 1 && ((size_t) pk.ks * T * n_out > (size_t) 8 * 8 * 16384 || (n_out + 63) / 64 > 256)) return false;
    return pk.rr == 2 ? ps5mmv::v4::mmv<2>(type, w, x, ldx, y, ldy, n_in, n_out, T, pk.ks, part, cnt, s)
                      : ps5mmv::v4::mmv<1>(type, w, x, ldx, y, ldy, n_in, n_out, T, pk.ks, part, cnt, s);
}

int main(int argc, char** argv) {
    g_old = argc > 1 && std::strcmp(argv[1], "old") == 0;
    const long avail = mem_available_mib();
    std::printf("MemAvailable %ld MiB; policy: %s\n", avail, g_old ? "the first pick() (KS from T), negative control" : "pick() (KS per shape)");
    if (avail < 1229) { std::printf("MemAvailable below 1.2 GB: not running\n"); return 3; }
    const Shape shapes[] = {
        {"qkv", dkf::kQ6K, 2560, 10240}, {"qkv", dkf::kQ5K, 2560, 10240}, {"qkv", dkf::kQ4K, 2560, 10240},
        {"qkv", dkf::kIQ4XS, 2560, 10240}, {"gate", dkf::kQ6K, 2560, 6144}, {"gate", dkf::kQ4K, 2560, 6144},
        {"gate", dkf::kIQ4XS, 2560, 6144}, {"ssm_out", dkf::kQ6K, 6144, 2560}, {"ssm_out", dkf::kQ5K, 6144, 2560},
        {"ssm_out", dkf::kQ4K, 6144, 2560}, {"attn_q", dkf::kQ6K, 2560, 12288}, {"attn_kv", dkf::kQ6K, 2560, 512},
        {"shexp", dkf::kQ4K, 2560, 640}, {"shexp", dkf::kIQ4XS, 2560, 640}, {"head/5", dkf::kQ6K, 2560, 49664},
    };
    hipStream_t s;
    CK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    float* part;
    unsigned* cnt;
    CK(hipMalloc(&part, (size_t) 8 * 8 * 16384 * 4));
    CK(hipMalloc(&cnt, 1024));
    CK(hipMemset(cnt, 0, 1024));
    // a perturbing call: another K-split shape (ssm_out Q4_K) between repeats
    const int pn_in = 6144, pn_out = 2560;
    const size_t pbytes = (size_t) pn_out * (pn_in / 256) * 144;
    std::vector<uint8_t> hp(pbytes);
    dkf::Rng pr(9);
    for (size_t b = 0; b < pbytes / 144; ++b) dkf::random_block(dkf::kQ4K, hp.data() + b * 144, pr);
    uint8_t* dp;
    float *dpx, *dpy;
    CK(hipMalloc(&dp, pbytes));
    CK(hipMemcpy(dp, hp.data(), pbytes, hipMemcpyHostToDevice));
    CK(hipMalloc(&dpx, (size_t) 8 * pn_in * 4));
    CK(hipMalloc(&dpy, (size_t) 8 * pn_out * 4));
    {
        std::vector<float> v((size_t) 8 * pn_in);
        for (auto& f : v) f = (float) pr.gauss();
        CK(hipMemcpy(dpx, v.data(), v.size() * 4, hipMemcpyHostToDevice));
    }
    int bad_total = 0;
    for (const Shape& sh : shapes) {
        const size_t bytes = (size_t) sh.n_out * (sh.n_in / 256) * dkf::block_bytes(sh.type);
        std::vector<uint8_t> hw(bytes);
        dkf::Rng rng(31 + sh.type + sh.n_out);
        for (size_t b = 0; b < bytes / dkf::block_bytes(sh.type); ++b) dkf::random_block(sh.type, hw.data() + b * dkf::block_bytes(sh.type), rng);
        uint8_t* dw;
        float *dx, *dy;
        CK(hipMalloc(&dw, bytes));
        CK(hipMemcpy(dw, hw.data(), bytes, hipMemcpyHostToDevice));
        CK(hipMalloc(&dx, (size_t) 8 * sh.n_in * 4));
        CK(hipMalloc(&dy, (size_t) 8 * sh.n_out * 4));
        std::vector<float> hx((size_t) 8 * sh.n_in);
        for (auto& f : hx) { double g = rng.gauss(); if (rng.uni() < 0.01) g *= 10.0; f = (float) g; }
        CK(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
        // single-row references
        std::vector<float> y1((size_t) 8 * sh.n_out);
        for (int t = 0; t < 8; ++t) {
            if (!dense_any(sh.type, dw, dx + (size_t) t * sh.n_in, sh.n_in, dy, sh.n_out, sh.n_in, sh.n_out, 1, part, cnt, s)) {
                std::printf("%s %s: T=1 declined\n", sh.name, dkf::type_name(sh.type)); std::exit(1);
            }
            CK(hipStreamSynchronize(s));
            CK(hipMemcpy(y1.data() + (size_t) t * sh.n_out, dy, (size_t) sh.n_out * 4, hipMemcpyDeviceToHost));
        }
        int inv_bad = 0, tested = 0;
        std::string bad_T;
        std::vector<float> yT((size_t) 8 * sh.n_out);
        for (int T = 2; T <= 8; ++T) {
            if (!dense_any(sh.type, dw, dx, sh.n_in, dy, sh.n_out, sh.n_in, sh.n_out, T, part, cnt, s)) continue;   // (declined: not counted)
            ++tested;
            CK(hipStreamSynchronize(s));
            CK(hipMemcpy(yT.data(), dy, (size_t) T * sh.n_out * 4, hipMemcpyDeviceToHost));
            if (std::memcmp(yT.data(), y1.data(), (size_t) T * sh.n_out * 4) != 0) { ++inv_bad; bad_T += " " + std::to_string(T); }
        }
        // run to run: T = 4 and T = 5, 20 times each, perturbing calls in between
        int rr_bad = 0;
        for (int T : {4, 5}) {
            std::vector<float> first((size_t) T * sh.n_out), cur((size_t) T * sh.n_out);
            for (int rep = 0; rep < 20; ++rep) {
                ps5mmv::dense(dkf::kQ4K, dp, dpx, pn_in, dpy, pn_out, pn_in, pn_out, 1 + rep % 8, part, cnt, s);
                dense_any(sh.type, dw, dx, sh.n_in, dy, sh.n_out, sh.n_in, sh.n_out, T, part, cnt, s);
                CK(hipStreamSynchronize(s));
                CK(hipMemcpy(cur.data(), dy, cur.size() * 4, hipMemcpyDeviceToHost));
                if (rep == 0) first = cur;
                else if (std::memcmp(first.data(), cur.data(), cur.size() * 4) != 0) ++rr_bad;
            }
        }
        const ps5mmv::Pick p1 = pick_any(sh.type, sh.n_in, sh.n_out, 1), p8 = pick_any(sh.type, sh.n_in, sh.n_out, 8);
        std::printf("%-8s %-6s %5dx%-6d ks %d (T1) / %d (T8), rr %d / %d | batch-invariant (%d T values of 2..8): %s | 20 runs x2: %s\n",
                    sh.name, dkf::type_name(sh.type), sh.n_in, sh.n_out, p1.ks, p8.ks, p1.rr, p8.rr, tested,
                    inv_bad ? "NO" : "bitwise", rr_bad ? "DIFFER" : "bitwise identical");
        if (inv_bad) std::printf("    rows differ from the 1-row call at T =%s\n", bad_T.c_str());
        bad_total += inv_bad + rr_bad;
        CK(hipFree(dw)); CK(hipFree(dx)); CK(hipFree(dy));
    }
    // the shared expert: Q6_K / Q6_K / IQ4_NL and Q4_K / Q5_K / Q8_0, same two checks
    {
        constexpr int N = 2560, F = 640;
        struct C { int g, u, d; } combos[] = {{dkf::kQ6K, dkf::kQ6K, dkf::kIQ4NL}, {dkf::kQ4K, dkf::kQ5K, dkf::kQ80}};
        for (const C& c : combos) {
            const size_t gb = (size_t) F * (N / 256) * dkf::block_bytes(c.g), ub = (size_t) F * (N / 256) * dkf::block_bytes(c.u),
                         db = (size_t) N * (F / 32) * dkf::block_bytes(c.d);
            std::vector<uint8_t> hw(gb + ub + db + 2 * N);
            dkf::Rng rng(5 + c.g + c.d);
            for (size_t b = 0; b < gb / dkf::block_bytes(c.g); ++b) dkf::random_block(c.g, hw.data() + b * dkf::block_bytes(c.g), rng);
            for (size_t b = 0; b < ub / dkf::block_bytes(c.u); ++b) dkf::random_block(c.u, hw.data() + gb + b * dkf::block_bytes(c.u), rng);
            for (size_t b = 0; b < db / dkf::block_bytes(c.d); ++b) dkf::random_block(c.d, hw.data() + gb + ub + b * dkf::block_bytes(c.d), rng);
            for (int i = 0; i < N; ++i) { const uint16_t v = dkf::f32_to_bf16((float) (0.01 * rng.gauss())); std::memcpy(hw.data() + gb + ub + db + 2 * i, &v, 2); }
            uint8_t* dw;
            float *dx, *dg, *du, *dy;
            CK(hipMalloc(&dw, hw.size()));
            CK(hipMemcpy(dw, hw.data(), hw.size(), hipMemcpyHostToDevice));
            CK(hipMalloc(&dx, (size_t) 8 * N * 4)); CK(hipMalloc(&dg, (size_t) 8 * F * 4)); CK(hipMalloc(&du, (size_t) 8 * F * 4));
            CK(hipMalloc(&dy, (size_t) 8 * N * 4));
            std::vector<float> hx((size_t) 8 * N);
            for (auto& f : hx) f = (float) rng.gauss();
            CK(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
            auto call = [&](const float* x, int T) {
                return ps5mmv::shexp(T, x, N, c.g, dw, c.u, dw + gb, c.d, dw + gb + ub, (const uint16_t*) (dw + gb + ub + db), dg, du, dy,
                                     N, N, F, part, cnt, s);
            };
            std::vector<float> y1((size_t) 8 * N), yT((size_t) 8 * N);
            for (int t = 0; t < 8; ++t) {
                call(dx + (size_t) t * N, 1);
                CK(hipStreamSynchronize(s));
                CK(hipMemcpy(y1.data() + (size_t) t * N, dy, (size_t) N * 4, hipMemcpyDeviceToHost));
            }
            int inv_bad = 0, rr_bad = 0;
            for (int T = 2; T <= 8; ++T) {
                call(dx, T);
                CK(hipStreamSynchronize(s));
                CK(hipMemcpy(yT.data(), dy, (size_t) T * N * 4, hipMemcpyDeviceToHost));
                if (std::memcmp(yT.data(), y1.data(), (size_t) T * N * 4) != 0) ++inv_bad;
            }
            std::vector<float> first((size_t) 4 * N), cur((size_t) 4 * N);
            for (int rep = 0; rep < 20; ++rep) {
                ps5mmv::dense(dkf::kQ4K, dp, dpx, pn_in, dpy, pn_out, pn_in, pn_out, 1 + rep % 8, part, cnt, s);
                call(dx, 4);
                CK(hipStreamSynchronize(s));
                CK(hipMemcpy(cur.data(), dy, cur.size() * 4, hipMemcpyDeviceToHost));
                if (rep == 0) first = cur;
                else if (std::memcmp(first.data(), cur.data(), cur.size() * 4) != 0) ++rr_bad;
            }
            std::printf("shexp    %s/%s/%s | batch-invariant T=2..8: %s | 20 runs: %s\n", dkf::type_name(c.g), dkf::type_name(c.u),
                        dkf::type_name(c.d), inv_bad ? "NO" : "bitwise", rr_bad ? "DIFFER" : "bitwise identical");
            bad_total += inv_bad + rr_bad;
            CK(hipFree(dw)); CK(hipFree(dx)); CK(hipFree(dg)); CK(hipFree(du)); CK(hipFree(dy));
        }
    }
    std::printf("%s\n", bad_total ? "SOME CHECKS FAILED" : "all checks bitwise");
    std::printf("MemAvailable at the end %ld MiB\n", mem_available_mib());
    return bad_total ? 1 : 0;
}
