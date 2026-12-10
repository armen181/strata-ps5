// pk16_dense.hip - dense prompt GEMMs on gfx1013 (PS5): a packed-FP16 tile (v_pk_fma_f16, FP16 partial sums
// flushed into FP32 every FL x 32 K values) against what the layer-major prefill runs today:
//   * rocBLAS gemm_ex (f16 or bf16 in, f32 out, f32 compute)  - the fallback the engine takes for every shape the PS5
//     tiles refuse (all hyper-connection GEMMs at T = 2048, N < 2048 projections),
//   * the PS5 FP32-FMA tiles (dense.hip dense_tile<128,64,32,true,8,4>, bf16.hip dense_bf16_tile<64,64,32,true,true>),
//     copied here verbatim from engine-reconstruct/build-layout/.../dense-build-bf16-1024/.
// Y[t][n] = sum_k X[t][k] W[n][k]   (X: T x K, W: N x K, both row-major; Y: T x ldy FP32)
//
//   pk16_dense [shape-list]   shapes "T:N:K,..." (default: the layer-major T = 2048 shapes)
//   PK16_GGUF=<shard1>,<shard2>  loads the real BF16 hyper-connection weights of layer PK16_LAYER (default 0) for the
//   N=320/K=10240 and N=10240/K=320 shapes and reports how many change when converted to FP16.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "gguf_lite.hpp"

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); std::exit(1); } } while (0)
#define RB(x) do { rocblas_status s_ = (x); if (s_ != rocblas_status_success) { std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, rocblas_status_to_string(s_)); std::exit(1); } } while (0)

typedef _Float16 h2 __attribute__((ext_vector_type(2)));
using HalfPair = _Float16 __attribute__((ext_vector_type(2)));

// ------------------------------------------------------------------------------------------------ packed-FP16 tile
// Tile BM weight rows (BM/2 row pairs) x BN tokens, K step 32. Each thread: PM pairs x TN tokens of packed
// accumulators (lo = row 2p, hi = row 2p+1), FP32 accumulators beside them. LDS: W as [k][pair] half2,
// X as [k/2][token] half2 (k, k+1); a token's half2 is broadcast to both lanes of the packed FMA (op_sel).
template <int BM, int BN, int PM, int TN, int FL>
__global__ __launch_bounds__((BM / 2 / PM) * (BN / TN)) void pk16_tile(const uint16_t* __restrict__ X,
                                                                     const uint16_t* __restrict__ W,
                                                                     float* __restrict__ Y, int T, int N, int K,
                                                                     int ldy) {
    constexpr int BK = 32, MP = BM / 2, TMC = MP / PM, TNC = BN / TN, NT = TMC * TNC;
    constexpr int WI = 2 * BM / NT;    // W items (one row pair x 8 k) per thread
    constexpr int XI = BN * 4 / NT;    // X items (one token x 8 k) per thread
    static_assert(WI >= 1 && (2 * BM) % NT == 0 && (BN * 4) % NT == 0 && XI >= 1, "tile");
    __shared__ __attribute__((aligned(16))) uint32_t Ws[BK][MP + 4];
    __shared__ __attribute__((aligned(16))) uint32_t Xs[BK / 2][BN + 4];
    const int tid = threadIdx.x, tm = tid % TMC, tn = tid / TMC;
    const int n0 = blockIdx.x * BM, t0 = blockIdx.y * BN;
    uint4 wr[WI][2];
    uint4 xr[XI];
    auto gload = [&](int k0) {
#pragma unroll
        for (int i = 0; i < WI; ++i) {
            const int it = tid + i * NT, p = it >> 2, q = it & 3, ra = n0 + 2 * p;
            const uint4 z = make_uint4(0, 0, 0, 0);
            wr[i][0] = ra < N ? *(const uint4*) (W + (size_t) ra * K + k0 + 8 * q) : z;
            wr[i][1] = ra + 1 < N ? *(const uint4*) (W + (size_t) (ra + 1) * K + k0 + 8 * q) : z;
        }
#pragma unroll
        for (int i = 0; i < XI; ++i) {
            const int it = tid + i * NT, n = it >> 2, q = it & 3, t = t0 + n;
            xr[i] = t < T ? *(const uint4*) (X + (size_t) t * K + k0 + 8 * q) : make_uint4(0, 0, 0, 0);
        }
    };
    auto lstore = [&]() {
#pragma unroll
        for (int i = 0; i < WI; ++i) {
            const int it = tid + i * NT, p = it >> 2, q = it & 3;
            const uint32_t* A = (const uint32_t*) &wr[i][0];
            const uint32_t* B = (const uint32_t*) &wr[i][1];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                Ws[8 * q + 2 * j][p] = __builtin_amdgcn_perm(B[j], A[j], 0x05040100u);
                Ws[8 * q + 2 * j + 1][p] = __builtin_amdgcn_perm(B[j], A[j], 0x07060302u);
            }
        }
#pragma unroll
        for (int i = 0; i < XI; ++i) {
            const int it = tid + i * NT, n = it >> 2, q = it & 3;
            const uint32_t* x = (const uint32_t*) &xr[i];
#pragma unroll
            for (int j = 0; j < 4; ++j) Xs[4 * q + j][n] = x[j];
        }
    };
    h2 acc[PM][TN];
    float fa[PM][TN][2];
#pragma unroll
    for (int p = 0; p < PM; ++p)
#pragma unroll
        for (int n = 0; n < TN; ++n) { acc[p][n] = h2{0, 0}; fa[p][n][0] = fa[p][n][1] = 0.f; }
    gload(0);
    int step = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        __syncthreads();
        lstore();
        __syncthreads();
        if (k0 + BK < K) gload(k0 + BK);
#pragma unroll
        for (int kp = 0; kp < BK / 2; ++kp) {
            uint32_t xv[TN], w0[PM], w1[PM];
#pragma unroll
            for (int n = 0; n < TN; n += 4) *(uint4*) &xv[n] = *(const uint4*) &Xs[kp][tn * TN + n];
#pragma unroll
            for (int p = 0; p < PM; p += 4) {
                *(uint4*) &w0[p] = *(const uint4*) &Ws[2 * kp][tm * PM + p];
                *(uint4*) &w1[p] = *(const uint4*) &Ws[2 * kp + 1][tm * PM + p];
            }
#pragma unroll
            for (int p = 0; p < PM; ++p) {
                const h2 a = __builtin_bit_cast(h2, w0[p]);
#pragma unroll
                for (int n = 0; n < TN; ++n) {
                    const h2 x = __builtin_bit_cast(h2, xv[n]);
                    acc[p][n] = __builtin_elementwise_fma(a, x.xx, acc[p][n]);
                }
            }
#pragma unroll
            for (int p = 0; p < PM; ++p) {
                const h2 a = __builtin_bit_cast(h2, w1[p]);
#pragma unroll
                for (int n = 0; n < TN; ++n) {
                    const h2 x = __builtin_bit_cast(h2, xv[n]);
                    acc[p][n] = __builtin_elementwise_fma(a, x.yy, acc[p][n]);
                }
            }
        }
        if (++step == FL || k0 + BK >= K) {
            step = 0;
#pragma unroll
            for (int p = 0; p < PM; ++p)
#pragma unroll
                for (int n = 0; n < TN; ++n) {
                    fa[p][n][0] += (float) acc[p][n].x;
                    fa[p][n][1] += (float) acc[p][n].y;
                    acc[p][n] = h2{0, 0};
                }
        }
    }
#pragma unroll
    for (int n = 0; n < TN; ++n) {
        const int t = t0 + tn * TN + n;
        if (t >= T) continue;
#pragma unroll
        for (int p = 0; p < PM; ++p) {
            const int r = n0 + 2 * (tm * PM + p);
            if (r < N) Y[(size_t) t * ldy + r] = fa[p][n][0];
            if (r + 1 < N) Y[(size_t) t * ldy + r + 1] = fa[p][n][1];
        }
    }
}

// --------------------------------------------------- the PS5 tiles of the running engine (copied verbatim)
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
template <int BM, int BN, int BK>
__global__ __launch_bounds__((BM / 4) * (BN / 4)) void dense_bf16_tile(const uint16_t* __restrict__ x,
                                                                      const uint16_t* __restrict__ w,
                                                                      float* __restrict__ y, int T, int N, int K,
                                                                      int ldy) {
    constexpr int TM = BM / 4, TN = BN / 4, Threads = TM * TN;
    const int tid = threadIdx.x, mt = tid / TN * 4, nt = tid % TN * 4;
    const int t0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    float acc[4][4] = {};
    __shared__ uint32_t sx[BK / 2][BM + 1], sw[BK / 2][BN + 1];
    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int p = tid; p < BM * (BK / 2); p += Threads) {
            const int t = p / (BK / 2), kp = p % (BK / 2);
            sx[kp][t] = t0 + t < T ? reinterpret_cast<const uint32_t*>(x + (t0 + t) * K + k0)[kp] : 0;
        }
        for (int p = tid; p < BN * (BK / 2); p += Threads) {
            const int n = p / (BK / 2), kp = p % (BK / 2);
            sw[kp][n] = n0 + n < N ? reinterpret_cast<const uint32_t*>(w + (n0 + n) * K + k0)[kp] : 0;
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < BK / 2; ++p) {
            float al[4], ah[4], bl[4], bh[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t a = sx[p][mt + i], b = sw[p][nt + i];
                al[i] = __uint_as_float(a << 16); ah[i] = __uint_as_float(a & 0xffff0000u);
                bl[i] = __uint_as_float(b << 16); bh[i] = __uint_as_float(b & 0xffff0000u);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] = fmaf(al[i], bl[j], acc[i][j]);
                    acc[i][j] = fmaf(ah[i], bh[j], acc[i][j]);
                }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (t0 + mt + i < T && n0 + nt + j < N) y[(t0 + mt + i) * ldy + n0 + nt + j] = acc[i][j];
}

// ------------------------------------------------------------------------------------------------ helpers
// err[0] += sum (y - ref)^2, err[1] += sum ref^2, err[2] = max |y - ref| (as uint bits, values >= 0)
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
        if ((int) threadIdx.x < o) {
            s2[threadIdx.x] += s2[threadIdx.x + o]; sr[threadIdx.x] += sr[threadIdx.x + o];
            sm[threadIdx.x] = fmaxf(sm[threadIdx.x], sm[threadIdx.x + o]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicAdd(&err[0], s2[0]); atomicAdd(&err[1], sr[0]);
        atomicMax((unsigned int*) &err[2], __float_as_uint(sm[0]));
    }
}
__global__ void bf16_to_f16_k(const uint16_t* in, uint16_t* out, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float f = __uint_as_float((uint32_t) in[i] << 16);
        out[i] = __half_as_ushort(__float2half(f));
    }
}
static uint16_t f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7fff + ((u >> 16) & 1); return (uint16_t) (u >> 16); }
static float bf2f(uint16_t b) { uint32_t u = (uint32_t) b << 16; float f; std::memcpy(&f, &u, 4); return f; }
static float h2f(uint16_t h) { return __half2float(__ushort_as_half(h)); }
static uint16_t f2h(float f) { return __half_as_ushort(__float2half(f)); }

struct Shape { int T, N, K; const char* what; };

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::vector<Shape> shapes = {
        {2048, 320, 10240, "hc down (bf16 weights)"}, {2048, 10240, 320, "hc up (bf16 weights)"},
        {2048, 10240, 2560, "gdn qkv"}, {2048, 6144, 2560, "gdn z gate"}, {2048, 2560, 6144, "gdn/qsa out"},
        {2048, 12288, 2560, "qsa q"}, {2048, 1280, 2560, "shared gate+up"}, {2048, 2560, 640, "shared down"},
        {2048, 512, 2560, "router / qsa k,v"}};
    if (argc > 1) {
        shapes.clear();
        std::string s = argv[1];
        size_t a = 0;
        while (a < s.size()) {
            size_t b = s.find(',', a); if (b == std::string::npos) b = s.size();
            Shape sh{}; std::sscanf(s.substr(a, b - a).c_str(), "%d:%d:%d", &sh.T, &sh.N, &sh.K); sh.what = "cli";
            shapes.push_back(sh); a = b + 1;
        }
    }
    std::vector<std::string> files;
    if (const char* g = std::getenv("PK16_GGUF")) {
        std::string s = g; size_t a = 0;
        while (a < s.size()) { size_t b = s.find(',', a); if (b == std::string::npos) b = s.size(); files.push_back(s.substr(a, b - a)); a = b + 1; }
    }
    const int layer = std::getenv("PK16_LAYER") ? std::atoi(std::getenv("PK16_LAYER")) : 0;
    hipDeviceProp_t prop{};
    CK(hipGetDeviceProperties(&prop, 0));
    std::printf("pk16_dense on %s (%d CUs reported as %d), FP16 tiles vs rocBLAS and the PS5 tiles\n", prop.gcnArchName,
                prop.multiProcessorCount * 2, prop.multiProcessorCount);
    rocblas_handle rb;
    RB(rocblas_create_handle(&rb));
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    std::mt19937 rng(1013);
    for (const Shape& sh : shapes) {
        const int T = sh.T, N = sh.N, K = sh.K, ldy = N;
        const bool hc = (N == 320 && K == 10240) || (N == 10240 && K == 320);
        // activations ~ N(0,1) with per-row scale 0.3..3 (normalized rows); BF16-rounded for the hc shapes (the
        // engine's xn16 / lo16 are BF16), then FP16 (exact for these magnitudes)
        std::vector<uint16_t> x16((size_t) T * K), xbf((size_t) T * K), w16((size_t) N * K), wbf((size_t) N * K);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::uniform_real_distribution<float> ud(0.3f, 3.f);
        for (int t = 0; t < T; ++t) {
            const float s = ud(rng);
            for (int k = 0; k < K; ++k) {
                float v = nd(rng) * s;
                const uint16_t b = f2bf(v);
                xbf[(size_t) t * K + k] = b;
                x16[(size_t) t * K + k] = f2h(hc ? bf2f(b) : v);
            }
        }
        bool real_w = false;
        if (hc && !files.empty()) {
            const std::string name = "blk." + std::to_string(layer) + (N == 320 ? ".hc_attn_down.weight" : ".hc_attn_up.weight");
            std::vector<uint8_t> raw;
            uint32_t ty = 0;
            if (gguf_lite::read(files, name, 0, (uint64_t) N * K * 2, raw, &ty) && ty == 30) {
                std::memcpy(wbf.data(), raw.data(), raw.size());
                real_w = true;
                // FP16 representability of the real BF16 weights
                size_t changed = 0, sub = 0, zero = 0, over = 0;
                double maxrel = 0, minabs = 1e30, maxabs = 0;
                for (size_t i = 0; i < wbf.size(); ++i) {
                    const float f = bf2f(wbf[i]);
                    const float g = h2f(f2h(f));
                    if (f == 0.f) { ++zero; continue; }
                    minabs = std::min(minabs, (double) std::fabs(f));
                    maxabs = std::max(maxabs, (double) std::fabs(f));
                    if (std::fabs(f) < 6.103515625e-05f) ++sub;
                    if (!std::isfinite(g)) ++over;
                    if (g != f) { ++changed; maxrel = std::max(maxrel, (double) std::fabs(g - f) / std::fabs(f)); }
                }
                std::printf("  %s: %zu values, |w| in [%.3g, %.3g], %zu zero, %zu below FP16 normal, %zu overflow, "
                            "%zu change in BF16->FP16 (max rel %.3g)\n", name.c_str(), wbf.size(), minabs, maxabs, zero,
                            sub, over, changed, maxrel);
            } else {
                std::printf("  %s: not found as BF16 in the GGUF files, synthetic weights\n", name.c_str());
            }
        }
        if (!real_w) {
            std::uniform_real_distribution<float> wd(-0.05f, 0.05f);
            for (size_t i = 0; i < wbf.size(); ++i) wbf[i] = f2bf(wd(rng));
        }
        for (size_t i = 0; i < wbf.size(); ++i) w16[i] = f2h(bf2f(wbf[i]));   // BF16 values as FP16 (weights)
        uint16_t *dx16, *dxbf, *dw16, *dwbf;
        float *dy, *dref;
        CK(hipMalloc(&dx16, x16.size() * 2)); CK(hipMalloc(&dxbf, xbf.size() * 2));
        CK(hipMalloc(&dw16, w16.size() * 2)); CK(hipMalloc(&dwbf, wbf.size() * 2));
        CK(hipMalloc(&dy, (size_t) T * ldy * 4)); CK(hipMalloc(&dref, (size_t) T * ldy * 4));
        CK(hipMemcpy(dx16, x16.data(), x16.size() * 2, hipMemcpyHostToDevice));
        CK(hipMemcpy(dxbf, xbf.data(), xbf.size() * 2, hipMemcpyHostToDevice));
        CK(hipMemcpy(dw16, w16.data(), w16.size() * 2, hipMemcpyHostToDevice));
        CK(hipMemcpy(dwbf, wbf.data(), wbf.size() * 2, hipMemcpyHostToDevice));
        const float one = 1.f, zero = 0.f;
        // reference: rocBLAS on the BF16 inputs (hc) or FP16 inputs (others), FP32 compute
        auto rb_call = [&](bool bf, float* y) {
            RB(rocblas_gemm_ex(rb, rocblas_operation_transpose, rocblas_operation_none, N, T, K, &one, bf ? dwbf : dw16,
                               bf ? rocblas_datatype_bf16_r : rocblas_datatype_f16_r, K, bf ? dxbf : dx16,
                               bf ? rocblas_datatype_bf16_r : rocblas_datatype_f16_r, K, &zero, y, rocblas_datatype_f32_r,
                               ldy, y, rocblas_datatype_f32_r, ldy, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
        };
        rb_call(hc, dref);
        CK(hipDeviceSynchronize());
        double* derr;
        CK(hipMalloc(&derr, 4 * sizeof(double)));
        std::vector<float> ref_s(64);
        std::vector<int> st(64), sn(64);
        for (int s = 0; s < 64; ++s) {
            st[s] = rng() % T; sn[s] = rng() % N;
            CK(hipMemcpy(&ref_s[s], dref + (size_t) st[s] * ldy + sn[s], 4, hipMemcpyDeviceToHost));
        }
        // FP64 spot check of the reference itself (the FP16 / BF16 input values exactly)
        double ref_err = 0;
        for (int s = 0; s < 64; ++s) {
            const int t = st[s], n = sn[s];
            double e = 0;
            for (int k = 0; k < K; ++k)
                e += (double) (hc ? bf2f(xbf[(size_t) t * K + k]) : h2f(x16[(size_t) t * K + k])) *
                     (hc ? bf2f(wbf[(size_t) n * K + k]) : h2f(w16[(size_t) n * K + k]));
            ref_err = std::max(ref_err, std::fabs(e - ref_s[s]) / (std::fabs(e) + 1e-3));
        }
        const double flop = 2.0 * T * (double) N * K;
        auto timeit = [&](auto&& f) {
            f(); CK(hipDeviceSynchronize());
            std::vector<float> ts;
            for (int r = 0; r < 7; ++r) {
                CK(hipEventRecord(e0));
                f();
                CK(hipEventRecord(e1));
                CK(hipEventSynchronize(e1));
                float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1));
                ts.push_back(ms);
            }
            std::sort(ts.begin(), ts.end());
            return ts[ts.size() / 2];
        };
        auto check = [&](const char* name, float ms) {
            CK(hipMemset(derr, 0, 4 * sizeof(double)));
            err_k<<<288, 256>>>(dy, dref, (size_t) T * ldy, derr);
            double he[4];
            CK(hipMemcpy(he, derr, sizeof he, hipMemcpyDeviceToHost));
            unsigned int mb; std::memcpy(&mb, &he[2], 4);
            float emf; std::memcpy(&emf, &mb, 4);
            const double e2 = he[0], r2 = he[1], emax = emf;
            std::printf("  %-34s %8.3f ms %6.2f TFLOPS  rel RMS err %.2e  max abs err %.2e\n", name, ms, flop / (ms * 1e9),
                        std::sqrt(e2 / std::max(r2, 1e-30)), emax);
        };
        std::printf("T=%d N=%d K=%d (%s)%s: %.2f GFLOP; reference = rocBLAS %s (FP64 spot check max rel %.1e)\n", T, N,
                    K, sh.what, real_w ? ", real weights" : "", flop / 1e9, hc ? "bf16" : "f16", ref_err);
        {
            const float ms = timeit([&] { rb_call(hc, dy); });
            check(hc ? "rocBLAS gemm_ex bf16 (engine today)" : "rocBLAS gemm_ex f16", ms);
            if (hc) { const float m2 = timeit([&] { rb_call(false, dy); }); check("rocBLAS gemm_ex f16 (same values)", m2); }
        }
        if (!hc && N >= 2048 && K >= 2048) {
            const float ms = timeit([&] {
                dense_tile<128, 64, 32, true, 8, 4><<<dim3((N + 63) / 64, (T + 127) / 128), 256>>>(dx16, dw16, dy, T, N, K, ldy);
            });
            check("PS5 dense_tile<128,64,32> (engine)", ms);
        }
        if (hc) {
            const float ms = timeit([&] {
                dense_bf16_tile<64, 64, 32><<<dim3((N + 63) / 64, (T + 63) / 64), 256>>>(dxbf, dwbf, dy, T, N, K, ldy);
            });
            check("PS5 dense_bf16_tile<64,64,32> (T!=1024: unused)", ms);
        }
#define PK(BM, BN, PM, TN, FL)                                                                                         \
        {                                                                                                              \
            const float ms = timeit([&] {                                                                              \
                pk16_tile<BM, BN, PM, TN, FL><<<dim3((N + BM - 1) / BM, (T + BN - 1) / BN), (BM / 2 / PM) * (BN / TN)>>>( \
                    dx16, dw16, dy, T, N, K, ldy);                                                                     \
            });                                                                                                        \
            check("pk16<" #BM "," #BN "," #PM "," #TN ",fl" #FL ">", ms);                                              \
        }
        PK(128, 64, 4, 8, 1)
        PK(128, 64, 4, 8, 2)
        PK(128, 64, 4, 8, 4)
        PK(128, 128, 4, 8, 1)
        PK(64, 64, 4, 8, 1)
        PK(128, 64, 4, 4, 1)
        PK(128, 32, 4, 4, 1)
#undef PK
        CK(hipFree(dx16)); CK(hipFree(dxbf)); CK(hipFree(dw16)); CK(hipFree(dwbf)); CK(hipFree(dy)); CK(hipFree(dref)); CK(hipFree(derr));
    }
    RB(rocblas_destroy_handle(rb));
    return 0;
}
