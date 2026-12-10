// pk16_gemm_test2.hip - every dense mode's kernels at the layer-major T = 2048 shapes (11 Nov): rocBLAS gemm_ex with FP32
// accumulation (the reference and today's fallback), the PS5 FP32-FMA tile (dense.hip, today's big FP16 shapes), pk16
// (FP16 partial sums, STRATA_PS5_PK16=1|2) and fm32 (FP32 accumulation, v_fma_mix_f32) with its automatic tile and each
// fixed tile. Error = relative RMS against rocBLAS.
// BF16 cases use real BF16 weights of layer PK16_LAYER (default 0) when PK16_GGUF=<shard1>,<shard2> is set.
//   pk16_gemm_test   (run with PRELOAD=1: links rocBLAS)
#include "pk16_gemm.hip"

// the PS5 tile of the running engine (dense.hip dense_tile<128,64,32,true,8,4>), verbatim
using HalfPair = _Float16 __attribute__((ext_vector_type(2)));
template <int BM, int BN, int BK, bool Dot, int RM = 4, int RN = 4, bool Swizzle = false>
__global__ __launch_bounds__(256) void dense_tile(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                                                  float* __restrict__ y, int T, int N, int K, int ldy) {
    constexpr int TM = BM / RM, TN = BN / RN;
    static_assert(TM * TN == 256);
    const int tid = threadIdx.x, mt = tid / TN * RM, nt = tid % TN * RN;
    const int t0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    float acc[RM][RN] = {};
    __shared__ uint32_t sx[BK / 2][BM + 1], sw[BK / 2][BN + 1];
    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int p = tid; p < BM * (BK / 2); p += 256) {
            const int t = p / (BK / 2), kp = p % (BK / 2);
            sx[kp][t] = t0 + t < T ? reinterpret_cast<const uint32_t*>(x + (t0 + t) * K + k0)[kp] : 0;
        }
        for (int p = tid; p < BN * (BK / 2); p += 256) {
            const int n = p / (BK / 2), kp = p % (BK / 2);
            sw[kp][n] = n0 + n < N ? reinterpret_cast<const uint32_t*>(w + (n0 + n) * K + k0)[kp] : 0;
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < BK / 2; ++p) {
            HalfPair a[RM], b[RN];
#pragma unroll
            for (int i = 0; i < RM; ++i) a[i] = __builtin_bit_cast(HalfPair, sx[p][mt + i]);
#pragma unroll
            for (int j = 0; j < RN; ++j) b[j] = __builtin_bit_cast(HalfPair, sw[p][nt + j]);
#pragma unroll
            for (int i = 0; i < RM; ++i)
#pragma unroll
                for (int j = 0; j < RN; ++j) {
                    acc[i][j] = fmaf(float(a[i][0]), float(b[j][0]), acc[i][j]);
                    acc[i][j] = fmaf(float(a[i][1]), float(b[j][1]), acc[i][j]);
                }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < RM; ++i)
#pragma unroll
        for (int j = 0; j < RN; ++j)
            if (t0 + mt + i < T && n0 + nt + j < N) y[(t0 + mt + i) * ldy + n0 + nt + j] = acc[i][j];
}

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
        {2048, 2560, 640, false, "shared down (f16)", nullptr},       {1000, 100, 320, false, "ragged T/N (f16)", nullptr},
        {2048, 6144, 2560, false, "gdn z (f16)", nullptr},            {2048, 12288, 2560, false, "qsa q (f16)", nullptr},
        {2048, 512, 2560, false, "qsa k, v (f16)", nullptr},          {2048, 128, 2560, true, "indexer k", "indexer.k_proj.weight"}};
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
        auto timeit = [&](auto&& f) {
            f(); CK(hipDeviceSynchronize());
            std::vector<float> ts;
            for (int r = 0; r < 9; ++r) { CK(hipEventRecord(e0)); f(); CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1)); float ms; CK(hipEventElapsedTime(&ms, e0, e1)); ts.push_back(ms); }
            std::sort(ts.begin(), ts.end());
            return ts[ts.size() / 2];
        };
        auto err = [&] {
            CK(hipMemset(derr, 0, 32));
            err_k<<<288, 256>>>(dy, dref, (size_t) T * N, derr);
            double he[4]; CK(hipMemcpy(he, derr, 32, hipMemcpyDeviceToHost));
            return std::sqrt(he[0] / std::max(he[1], 1e-30));
        };
        const float mr = timeit(ref);
        std::printf("%-18s T=%d N=%d K=%d %s%s: rocBLAS %.3f ms\n", c.what, T, N, K, c.bf ? "bf16" : "f16", real ? " real weights" : "", mr);
        auto row = [&](const char* name, auto&& f) {
            const float ms = timeit(f);
            const double e = err();
            std::printf("    %-22s %8.3f ms  x%5.2f  %6.2f TFLOPS  rel RMS err %.2e\n", name, ms, mr / ms, 2.0 * T * (double) N * K / (ms * 1e9), e);
        };
        if (!c.bf && N >= 2048 && K >= 2048 && T >= 256)
            row("PS5 tile (today)", [&] { dense_tile<128, 64, 32, true, 8, 4><<<dim3((N + 63) / 64, (T + 127) / 128), 256>>>(dx, dw, dy, T, N, K, N); });
        row("pk16 (modes 1, 2)", [&] { if (!(c.bf ? strata_ps5_pk16_bf16(dx, dw, dy, T, N, K, N, 0.f, nullptr) : strata_ps5_pk16_f16(dx, dw, dy, T, N, K, N, 0.f, nullptr))) std::exit(3); });
        row("fm32 auto", [&] { if (!(c.bf ? strata_ps5_fm32_bf16(dx, dw, dy, T, N, K, N, 0.f, nullptr) : strata_ps5_fm32_f16(dx, dw, dy, T, N, K, N, 0.f, nullptr))) std::exit(3); });
        row("fm32 64x64", [&] { if (!strata_ps5_fm32_variant(c.bf, 1, dx, dw, dy, T, N, K, N, nullptr)) std::exit(3); });
        row("fm32 128x128", [&] { if (!strata_ps5_fm32_variant(c.bf, 2, dx, dw, dy, T, N, K, N, nullptr)) std::exit(3); });
        row("fm32 128x64", [&] { if (!strata_ps5_fm32_variant(c.bf, 3, dx, dw, dy, T, N, K, N, nullptr)) std::exit(3); });
        CK(hipFree(dx)); CK(hipFree(dw)); CK(hipFree(dy)); CK(hipFree(dref));
    }
    RB(rocblas_destroy_handle(rb));
    return 0;
}
