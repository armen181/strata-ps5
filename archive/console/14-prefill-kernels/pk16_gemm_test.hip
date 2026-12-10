// pk16_gemm_test.hip - checks the integration entry points of pk16_gemm.hip (strata_ps5_pk16_f16 / _bf16) against
// rocBLAS gemm_ex with FP32 accumulation (the engine's fallback today), at the layer-major T = 2048 shapes.
// BF16 cases use real BF16 weights of layer PK16_LAYER (default 0) when PK16_GGUF=<shard1>,<shard2> is set.
//   pk16_gemm_test   (run with PRELOAD=1: links rocBLAS)
#include "pk16_gemm.hip"

#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "gguf_lite.hpp"

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); std::exit(1); } } while (0)
#define RB(x) do { rocblas_status s_ = (x); if (s_ != rocblas_status_success) { std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, rocblas_status_to_string(s_)); std::exit(1); } } while (0)

static uint16_t f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7fff + ((u >> 16) & 1); return (uint16_t) (u >> 16); }
static uint16_t f2h(float f) { return __half_as_ushort(__float2half(f)); }

__global__ void err_k(const float* __restrict__ y, const float* __restrict__ ref, size_t n, double* err) {
    __shared__ double s2[256], sr[256];
    __shared__ float sm[256];
    double e2 = 0, r2 = 0; float em = 0;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const double d = (double) y[i] - ref[i];
        e2 += d * d; r2 += (double) ref[i] * ref[i]; em = fmaxf(em, fabsf((float) d));
        if (!isfinite(y[i])) em = INFINITY;
    }
    s2[threadIdx.x] = e2; sr[threadIdx.x] = r2; sm[threadIdx.x] = em;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if ((int) threadIdx.x < o) { s2[threadIdx.x] += s2[threadIdx.x + o]; sr[threadIdx.x] += sr[threadIdx.x + o]; sm[threadIdx.x] = fmaxf(sm[threadIdx.x], sm[threadIdx.x + o]); }
        __syncthreads();
    }
    if (threadIdx.x == 0) { atomicAdd(&err[0], s2[0]); atomicAdd(&err[1], sr[0]); atomicMax((unsigned int*) &err[2], __float_as_uint(sm[0])); }
}

struct Case { int T, N, K; bool bf; const char* what; const char* tensor; };

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::vector<std::string> files;
    if (const char* g = std::getenv("PK16_GGUF")) {
        std::string s = g; size_t a = 0;
        while (a < s.size()) { size_t b = s.find(',', a); if (b == std::string::npos) b = s.size(); files.push_back(s.substr(a, b - a)); a = b + 1; }
    }
    const int layer = std::getenv("PK16_LAYER") ? std::atoi(std::getenv("PK16_LAYER")) : 0;
    const Case cases[] = {
        {2048, 320, 10240, true, "hc down", "hc_attn_down.weight"},   {2048, 4, 10240, true, "hc inject", "hc_attn_inject.weight"},
        {2048, 10240, 320, true, "hc up", "hc_attn_up.weight"},       {2048, 48, 2560, true, "ssm alpha", "ssm_alpha.weight"},
        {2048, 512, 2560, true, "router", "ffn_gate_inp.weight"},     {2048, 10240, 2560, false, "gdn qkv (f16)", nullptr},
        {2048, 2560, 6144, false, "out proj (f16)", nullptr},         {2048, 640, 2560, false, "shared gate (f16)", nullptr},
        {2048, 2560, 640, false, "shared down (f16)", nullptr},       {1000, 100, 320, false, "ragged T/N (f16)", nullptr}};
    rocblas_handle rb;
    RB(rocblas_create_handle(&rb));
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    std::mt19937 rng(11);
    double* derr;
    CK(hipMalloc(&derr, 32));
    for (const Case& c : cases) {
        const int T = c.T, N = c.N, K = c.K;
        std::vector<uint16_t> x((size_t) T * K), w((size_t) N * K);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::uniform_real_distribution<float> ud(0.3f, 3.f), wd(-0.05f, 0.05f);
        for (int t = 0; t < T; ++t) { const float s = ud(rng); for (int k = 0; k < K; ++k) { const float v = nd(rng) * s; x[(size_t) t * K + k] = c.bf ? f2bf(v) : f2h(v); } }
        bool real = false;
        if (c.bf && c.tensor && !files.empty()) {
            std::vector<uint8_t> raw; uint32_t ty = 0;
            if (gguf_lite::read(files, "blk." + std::to_string(layer) + "." + c.tensor, 0, (uint64_t) N * K * 2, raw, &ty) && ty == 30) {
                std::memcpy(w.data(), raw.data(), raw.size()); real = true;
            }
        }
        if (!real) for (auto& v : w) v = c.bf ? f2bf(wd(rng)) : f2h(wd(rng));
        uint16_t *dx, *dw; float *dy, *dref;
        CK(hipMalloc(&dx, x.size() * 2)); CK(hipMalloc(&dw, w.size() * 2));
        CK(hipMalloc(&dy, (size_t) T * N * 4)); CK(hipMalloc(&dref, (size_t) T * N * 4));
        CK(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice)); CK(hipMemcpy(dw, w.data(), w.size() * 2, hipMemcpyHostToDevice));
        const float one = 1.f, zero = 0.f;
        const rocblas_datatype dt = c.bf ? rocblas_datatype_bf16_r : rocblas_datatype_f16_r;
        auto ref = [&] {
            RB(rocblas_gemm_ex(rb, rocblas_operation_transpose, rocblas_operation_none, N, T, K, &one, dw, dt, K, dx, dt, K, &zero, dref,
                               rocblas_datatype_f32_r, N, dref, rocblas_datatype_f32_r, N, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
        };
        auto mine = [&] {
            const bool ok = c.bf ? strata_ps5_pk16_bf16(dx, dw, dy, T, N, K, N, 0.f, nullptr) : strata_ps5_pk16_f16(dx, dw, dy, T, N, K, N, 0.f, nullptr);
            if (!ok) { std::fprintf(stderr, "entry declined %d %d %d\n", T, N, K); std::exit(1); }
        };
        auto timeit = [&](auto&& f) {
            f(); CK(hipDeviceSynchronize());
            std::vector<float> ts;
            for (int r = 0; r < 9; ++r) { CK(hipEventRecord(e0)); f(); CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1)); float ms; CK(hipEventElapsedTime(&ms, e0, e1)); ts.push_back(ms); }
            std::sort(ts.begin(), ts.end());
            return ts[ts.size() / 2];
        };
        const float mr = timeit(ref), mp = timeit(mine);
        CK(hipMemset(derr, 0, 32));
        err_k<<<288, 256>>>(dy, dref, (size_t) T * N, derr);
        double he[4]; CK(hipMemcpy(he, derr, 32, hipMemcpyDeviceToHost));
        unsigned int mb; std::memcpy(&mb, &he[2], 4); float em; std::memcpy(&em, &mb, 4);
        std::printf("%-20s T=%d N=%d K=%d %s%s: rocBLAS %.3f ms, pk16 %.3f ms (x%.2f); rel RMS err %.2e, max abs err %.2e (ref RMS %.2e)\n",
                    c.what, T, N, K, c.bf ? "bf16" : "f16", real ? " real weights" : "", mr, mp, mr / mp,
                    std::sqrt(he[0] / std::max(he[1], 1e-30)), em, std::sqrt(he[1] / ((double) T * N)));
        CK(hipFree(dx)); CK(hipFree(dw)); CK(hipFree(dy)); CK(hipFree(dref));
    }
    RB(rocblas_destroy_handle(rb));
    return 0;
}
