// dk_bench.hip - the engine's decode GEMV (q8_1 image + native_mmvq, linked from the running binary's
// libstrata_kernels.a) against ps5_dense_mmv.hip, on the model's real shapes and block formats (random blocks).
//
//   dk_bench [filter] [max_T]
// Times are hipEvent averages over back-to-back launches on one stream (each launch includes the ~1.8 us gap
// between dependent kernels), best of 3 batches, weights cycled over enough copies that every call reads them
// from DRAM (more than 8x the 4 MiB L2). Errors are against an FP64 reference of the exact ggml dequantization,
// on 96 sampled rows: max |y - ref| / rms(ref) per activation row, worst row.
#include <hip/hip_runtime.h>
#include "ps5_dense_mmv.hip"
#include "dk_formats.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace strata::kernels {
void native_quantize_q8_1(const float* x, void* x_q8_1, int n_in, int ncols, void* stream);
void native_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                 void* stream);
bool native_q6_k_pack(const void* weights, int n_in, int n_out, const char* what);
void native_q6_k_unpack(const void* weights);
}  // namespace strata::kernels

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "HIP %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } } while (0)

static long mem_available_mib() {
    std::ifstream f("/proc/meminfo");
    std::string k;
    long v;
    std::string unit;
    while (f >> k >> v >> unit)
        if (k == "MemAvailable:") return v / 1024;
    return -1;
}

struct Shape { const char* name; int type; int n_in, n_out; };

int main(int argc, char** argv) {
    const char* filter = argc > 1 ? argv[1] : "";
    const int maxT = argc > 2 ? std::atoi(argv[2]) : 8;
    std::vector<int> variants;   // argv[3]: comma list of variants (0 rpl, 1 rpq, 2 v3 RR=1, 3 v3 RR=2), default 2,3
    {
        const char* vl = argc > 3 ? argv[3] : "2,3";
        for (const char* c = vl; *c; ++c) if (*c >= '0' && *c <= '9') variants.push_back(*c - '0');
    }
    const bool sweep_ks = argc > 4 && std::atoi(argv[4]) != 0;
    const int minT = argc > 5 ? std::atoi(argv[5]) : 1;
    const long avail = mem_available_mib();
    std::printf("MemAvailable %ld MiB\n", avail);
    if (avail < 1229) { std::printf("MemAvailable below 1.2 GB: not running\n"); return 3; }
    const Shape shapes[] = {
        {"qkv", dkf::kQ6K, 2560, 10240}, {"qkv", dkf::kQ5K, 2560, 10240}, {"qkv", dkf::kQ4K, 2560, 10240},
        {"qkv", dkf::kIQ4XS, 2560, 10240},
        {"gate", dkf::kQ6K, 2560, 6144}, {"gate", dkf::kQ4K, 2560, 6144}, {"gate", dkf::kIQ4XS, 2560, 6144},
        {"gate", dkf::kQ5K, 2560, 6144},
        {"ssm_out", dkf::kQ6K, 6144, 2560}, {"ssm_out", dkf::kQ5K, 6144, 2560}, {"ssm_out", dkf::kQ4K, 6144, 2560},
        {"attn_q", dkf::kQ6K, 2560, 12288}, {"attn_q", dkf::kQ5K, 2560, 12288}, {"attn_q", dkf::kIQ4XS, 2560, 12288},
        {"attn_kv", dkf::kQ6K, 2560, 512},
        {"head/5", dkf::kQ6K, 2560, 49664},
        {"shexp", dkf::kQ6K, 2560, 640}, {"shexp", dkf::kQ4K, 2560, 640}, {"shexp", dkf::kIQ4XS, 2560, 640},
    };
    hipStream_t s;
    CK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    const int v4_ks = std::getenv("DK_V4_KS") ? std::atoi(std::getenv("DK_V4_KS")) : 4;
    const bool x_outliers = !(std::getenv("DK_X") && std::strcmp(std::getenv("DK_X"), "gauss") == 0);
    const bool q6p = std::getenv("DK_Q6P") && std::getenv("DK_Q6P")[0] == '1';
    std::printf("x: %s; old path Q6_K packed copies (STRATA_Q6_PACKED kernel): %s; STRATA_B6_MMVQ_ROWS=%s STRATA_NO_MMVQ_ROWS2=%s\n",
                x_outliers ? "N(0,1) with 1%% of values x10" : "N(0,1)", q6p ? "yes" : "no",
                std::getenv("STRATA_B6_MMVQ_ROWS") ? std::getenv("STRATA_B6_MMVQ_ROWS") : "-",
                std::getenv("STRATA_NO_MMVQ_ROWS2") ? std::getenv("STRATA_NO_MMVQ_ROWS2") : "-");
    float* v4_part;
    unsigned* v4_cnt;
    CK(hipMalloc(&v4_part, (size_t) 8 * 8 * 65536 * 4));   // KS * T * n_out (n_out <= 65536 here; dense() needs 4 MiB)
    CK(hipMalloc(&v4_cnt, 65536 * 4));
    CK(hipMemset(v4_cnt, 0, 65536 * 4));
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0));
    CK(hipEventCreate(&e1));
    std::printf("old = q8_1 image + native_mmvq (engine); times per call incl. launch gap; err = max|y-ref|/rms(ref)\n");
    for (const Shape& sh : shapes) {
        char tag[64];
        std::snprintf(tag, sizeof tag, "%s/%s", sh.name, dkf::type_name(sh.type));
        if (filter[0] && !std::strstr(tag, filter)) continue;
        const int nb = sh.n_in / 256;
        const size_t row_bytes = (size_t) nb * dkf::block_bytes(sh.type), bytes = row_bytes * sh.n_out;
        int copies = (int) std::min<size_t>(32, std::max<size_t>(1, (48u << 20) / bytes + 1));
        while ((size_t) copies * bytes > (200u << 20) && copies > 1) --copies;
        std::vector<uint8_t> hw(bytes);
        dkf::Rng rng(1234 + sh.type * 7 + sh.n_out);
        for (size_t b = 0; b < (size_t) nb * sh.n_out; ++b) dkf::random_block(sh.type, hw.data() + b * dkf::block_bytes(sh.type), rng);
        uint8_t* dw;
        CK(hipMalloc(&dw, bytes * copies));
        for (int c = 0; c < copies; ++c) CK(hipMemcpy(dw + c * bytes, hw.data(), bytes, hipMemcpyHostToDevice));
        if (q6p && sh.type == dkf::kQ6K)
            for (int c = 0; c < copies; ++c) strata::kernels::native_q6_k_pack(dw + c * bytes, sh.n_in, sh.n_out, "bench");
        // reference rows
        const int NR = 96;
        std::vector<int> rows(NR);
        for (int i = 0; i < NR; ++i) rows[i] = (int) ((int64_t) i * (sh.n_out - 1) / (NR - 1));
        std::vector<double> wref((size_t) NR * sh.n_in);
        for (int i = 0; i < NR; ++i)
            for (int b = 0; b < nb; ++b)
                dkf::dequant_block(sh.type, hw.data() + rows[i] * row_bytes + (size_t) b * dkf::block_bytes(sh.type),
                                   wref.data() + (size_t) i * sh.n_in + b * 256);
        float *dx, *dy;
        void* dq;
        CK(hipMalloc(&dx, (size_t) 8 * sh.n_in * 4));
        CK(hipMalloc(&dq, (size_t) 8 * (sh.n_in / 32) * 36));
        CK(hipMalloc(&dy, (size_t) 8 * sh.n_out * 4));
        for (int T = minT; T <= maxT; ++T) {
            std::vector<float> hx((size_t) T * sh.n_in);
            dkf::Rng xr(99 + T);
            for (auto& v : hx) {
                double g = xr.gauss();
                if (x_outliers && xr.uni() < 0.01) g *= 10.0;   // a few outliers (DK_X=gauss: none)
                v = (float) g;
            }
            CK(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
            std::vector<double> ref((size_t) T * NR);
            for (int t = 0; t < T; ++t)
                for (int i = 0; i < NR; ++i) {
                    double a = 0;
                    const double* wr = wref.data() + (size_t) i * sh.n_in;
                    for (int k = 0; k < sh.n_in; ++k) a += wr[k] * (double) hx[(size_t) t * sh.n_in + k];
                    ref[(size_t) t * NR + i] = a;
                }
            auto err_of = [&](const std::vector<float>& y) {
                double worst = 0;
                for (int t = 0; t < T; ++t) {
                    double ss = 0, md = 0;
                    for (int i = 0; i < NR; ++i) {
                        const double rv = ref[(size_t) t * NR + i];
                        ss += rv * rv;
                        md = std::max(md, std::fabs((double) y[(size_t) t * sh.n_out + rows[i]] - rv));
                    }
                    worst = std::max(worst, md / std::sqrt(ss / NR));
                }
                return worst;
            };
            std::vector<float> hy((size_t) T * sh.n_out);
            // old path once on copy 0
            strata::kernels::native_quantize_q8_1(dx, dq, sh.n_in, T, s);
            strata::kernels::native_mmvq(sh.type, dw, dq, dy, sh.n_in, sh.n_out, T, s);
            CK(hipStreamSynchronize(s));
            CK(hipMemcpy(hy.data(), dy, hy.size() * 4, hipMemcpyDeviceToHost));
            const double err_old = err_of(hy);
            const double est_us = bytes / 2.5e5 + 6;
            const int reps = std::max(8, std::min(400, (int) (4000 / est_us)));
            auto time_it = [&](auto&& fn) {
                double best = 1e30;
                fn(0);
                fn(1 % copies);
                for (int rep = 0; rep < 3; ++rep) {
                    CK(hipEventRecord(e0, s));
                    for (int i = 0; i < reps; ++i) fn(i % copies);
                    CK(hipEventRecord(e1, s));
                    CK(hipEventSynchronize(e1));
                    float ms = 0;
                    CK(hipEventElapsedTime(&ms, e0, e1));
                    best = std::min(best, (double) ms * 1000.0 / reps);
                }
                return best;
            };
            const double t_old = time_it([&](int c) {
                strata::kernels::native_quantize_q8_1(dx, dq, sh.n_in, T, s);
                strata::kernels::native_mmvq(sh.type, dw + c * bytes, dq, dy, sh.n_in, sh.n_out, T, s);
            });
            const double t_mm = time_it([&](int c) {
                strata::kernels::native_mmvq(sh.type, dw + c * bytes, dq, dy, sh.n_in, sh.n_out, T, s);
            });
            const double gb = bytes / 1e3;   // bytes per us -> GB/s
            std::printf("%-8s %-6s %5d %5d %d | old %7.1f us %6.1f GB/s (mmvq %7.1f) err %8.2e", sh.name,
                        dkf::type_name(sh.type), sh.n_in, sh.n_out, T, t_old, gb / t_old, t_mm, err_old);
            // the new variants: v (0 rpl, 1 rpq, 2 v3 RR=1, 3 v3 RR=2), ks 0 = automatic
            auto run_v = [&](int v, int c, int ks) -> bool {
                const uint8_t* wc = dw + (size_t) c * bytes;
                switch (v) {
                    case 0: return ps5mmv::dense_mmv(sh.type, wc, dx, sh.n_in, dy, sh.n_out, sh.n_in, sh.n_out, T, s, ks);
                    case 1: return ps5mmv::dense_mmv_q(sh.type, wc, dx, sh.n_in, dy, sh.n_out, sh.n_in, sh.n_out, T, s, ks);
                    case 2: return ps5mmv::v3::mmv<1>(sh.type, wc, dx, sh.n_in, dy, sh.n_out, sh.n_in, sh.n_out, T, s, ks);
                    case 3: return ps5mmv::v3::mmv<2>(sh.type, wc, dx, sh.n_in, dy, sh.n_out, sh.n_in, sh.n_out, T, s, ks);
                    case 4: return ps5mmv::v4::mmv<1>(sh.type, wc, dx, sh.n_in, dy, sh.n_out, sh.n_in, sh.n_out, T,
                                                      ks > 0 ? ks : v4_ks, v4_part, v4_cnt, s);
                    case 5: return ps5mmv::v4::mmv<2>(sh.type, wc, dx, sh.n_in, dy, sh.n_out, sh.n_in, sh.n_out, T,
                                                      ks > 0 ? ks : v4_ks, v4_part, v4_cnt, s);
                    case 6: return ps5mmv::dense(sh.type, wc, dx, sh.n_in, dy, sh.n_out, sh.n_in, sh.n_out, T, v4_part,
                                                 v4_cnt, s);
                }
                return false;
            };
            const char* vname[] = {"rpl", "rpq", "v3r1", "v3r2", "v4r1", "v4r2", "final"};
            for (int v : variants) {
                CK(hipMemsetAsync(dy, 0xff, hy.size() * 4, s));
                const bool ok = run_v(v, 0, 0);
                CK(hipStreamSynchronize(s));
                CK(hipGetLastError());
                if (!ok) { std::printf(" | %s -", vname[v]); continue; }
                CK(hipMemcpy(hy.data(), dy, hy.size() * 4, hipMemcpyDeviceToHost));
                const double err = err_of(hy);
                const double ta = time_it([&](int c) { run_v(v, c, 0); });
                double tb = 1e30;
                int kb = 0;
                if (sweep_ks)
                    for (int ks = 1; ks <= 8; ks *= 2) {
                        if (sh.n_in / 256 < ks) break;
                        if (!run_v(v, 0, ks)) continue;
                        const double tk = time_it([&](int c) { run_v(v, c, ks); });
                        if (tk < tb) { tb = tk; kb = ks; }
                    }
                std::printf(" | %s %6.1f us %5.1f GB/s x%.2f", vname[v], ta, gb / ta, t_old / ta);
                if (sweep_ks) std::printf(" best %6.1f(ks%d)", tb, kb);
                std::printf(" err %8.2e", err);
            }
            std::printf("\n");
            std::fflush(stdout);
        }
        if (q6p && sh.type == dkf::kQ6K)
            for (int c = 0; c < copies; ++c) strata::kernels::native_q6_k_unpack(dw + c * bytes);
        CK(hipFree(dw));
        CK(hipFree(dx));
        CK(hipFree(dq));
        CK(hipFree(dy));
    }
    std::printf("MemAvailable at the end %ld MiB\n", mem_available_mib());
    return 0;
}
