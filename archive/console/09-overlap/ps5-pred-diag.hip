// PS5 STRATA_PS5_PRED_DIAG (opt-in, measurement only; 09-overlap-design.md section 3).
//
// ps5_pred_hot_combine: a verify-window layer's MoE write from its CACHED experts alone - the shared expert plus the
// plan's first ("hot") list weighted by the router - so the next layer's routing can be predicted while this layer's
// missed experts are still being read.  It reads the device copy of the plan, laid out as verify.cpp's post() reads
// it: counts(4) | start(capx + 1) | dst(capx) | tok(capx) | ...; hot entries are [0, start[counts[0]]).  `hits`,
// `w`, `shared` and `out` are the group's own rows (entry i = token * k + rank).  It writes only `out`.
//
// Built like ecap.o (ecap-rank-build/commands.json index 0) and appended to libstrata_engine.a:
//   /opt/rocm/bin/amdclang++ -O3 -std=c++20 --offload-arch=gfx1013 -fPIC -D__HIP_PLATFORM_AMD__=1 -x hip \
//       -c ps5-pred-diag.hip -o ps5-pred-diag.o
// Self-test on the GPU (no engine, no model):
//   /opt/rocm/bin/amdclang++ -O3 -std=c++20 --offload-arch=gfx1013 -D__HIP_PLATFORM_AMD__=1 -x hip ps5-pred-diag.hip \
//       -o ps5-pred-probe -DSTRATA_PS5_PRED_PROBE=1 -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib && ./ps5-pred-probe
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

namespace strata::kernels {
namespace {
__global__ void ps5_pred_hot_combine_k(const float* __restrict__ hits, const int32_t* __restrict__ plan, long long capx,
                                       const float* __restrict__ w, const float* __restrict__ shared,
                                       const float* __restrict__ shared_gate, float* __restrict__ out, int n_embd,
                                       int k, int n_tok) {
    const int t = (int) blockIdx.y;
    const int d = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= n_tok || d >= n_embd) return;
    const int rows = n_tok * k;
    const int32_t* start = plan + 4;
    const int32_t* dst = start + capx + 1;
    const int32_t* tok = dst + capx;
    int groups = plan[0];
    groups = groups < 0 ? 0 : groups > rows ? rows : groups;   // a malformed plan: clamp (a diagnostic never faults)
    int hot = start[groups];
    hot = hot < 0 ? 0 : hot > rows ? rows : hot;
    float acc = 0.0f;
    if (shared != nullptr) {
        acc = shared[(size_t) t * n_embd + d];
        if (shared_gate != nullptr) acc *= 1.0f / (1.0f + __expf(-shared_gate[t]));   // STRATA_LFUSE's unscaled row
    }
    for (int e = 0; e < hot; ++e) {
        if (tok[e] != t) continue;
        const int i = dst[e];
        if (i < 0 || i >= rows) continue;
        acc = fmaf(w[i], hits[(size_t) i * n_embd + d], acc);
    }
    out[(size_t) t * n_embd + d] = acc;
}
}  // namespace

void ps5_pred_hot_combine(const float* hits, const int32_t* plan, long long capx, const float* w, const float* shared,
                          const float* shared_gate, float* out, int n_embd, int k, int n_tok, void* stream) {
    if (hits == nullptr || plan == nullptr || w == nullptr || out == nullptr || n_embd <= 0 || k <= 0 || n_tok <= 0 ||
        capx < (long long) n_tok * k)
        throw std::invalid_argument("ps5_pred_hot_combine: bad arguments");
    const dim3 grid((unsigned) ((n_embd + 255) / 256), (unsigned) n_tok);
    ps5_pred_hot_combine_k<<<grid, 256, 0, (hipStream_t) stream>>>(hits, plan, capx, w, shared, shared_gate, out,
                                                                     n_embd, k, n_tok);
    if (hipGetLastError() != hipSuccess) throw std::runtime_error("ps5_pred_hot_combine: launch failed");
}
}  // namespace strata::kernels

#ifdef STRATA_PS5_PRED_PROBE
#include <algorithm>
#include <cmath>
#include <random>
#include <vector>
static void ck(hipError_t status) {
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
int main() {
    constexpr int K = 10, N = 2560, MaxT = 16;
    constexpr long long capx = (long long) MaxT * K;
    std::mt19937 rng(20261110u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    float *d_hits = nullptr, *d_w = nullptr, *d_sh = nullptr, *d_g = nullptr, *d_out = nullptr;
    int32_t* d_plan = nullptr;
    const size_t plan_n = 4 + (size_t) (capx + 1) + 2 * (size_t) capx;
    ck(hipMalloc(&d_hits, (size_t) MaxT * K * N * 4)); ck(hipMalloc(&d_w, (size_t) MaxT * K * 4));
    ck(hipMalloc(&d_sh, (size_t) MaxT * N * 4)); ck(hipMalloc(&d_g, (size_t) MaxT * 4));
    ck(hipMalloc(&d_out, (size_t) MaxT * N * 4)); ck(hipMalloc(&d_plan, plan_n * 4));
    int cases = 0;
    for (int T : {1, 2, 3, 4, 5, 8}) for (int gated = 0; gated < 2; ++gated) for (int trial = 0; trial < 8; ++trial) {
        const int rows = T * K;
        std::vector<float> hits((size_t) rows * N), w(rows), sh((size_t) T * N), g(T);
        for (auto& x : hits) x = nd(rng);
        for (auto& x : w) x = std::fabs(nd(rng)) * 0.1f;
        for (auto& x : sh) x = nd(rng);
        for (auto& x : g) x = nd(rng);
        // a plan: random hot entries in hot-first order (as ready_plan builds it), the rest cold (ignored)
        std::vector<int32_t> plan(plan_n, -7);
        std::vector<int> order(rows);
        for (int i = 0; i < rows; ++i) order[i] = i;
        std::shuffle(order.begin(), order.end(), rng);
        const int hot_n = (int) (rng() % (unsigned) (rows + 1));
        int groups = 0, e = 0;
        int32_t* start = plan.data() + 4;
        int32_t* dst = start + capx + 1;
        int32_t* tok = dst + capx;
        while (e < hot_n) {   // groups of 1..3 entries
            start[groups++] = e;
            const int take = 1 + (int) (rng() % 3u);
            for (int j = 0; j < take && e < hot_n; ++j, ++e) { dst[e] = order[e]; tok[e] = order[e] / K; }
        }
        start[groups] = e;
        plan[0] = groups;
        for (int x = e; x < rows; ++x) { dst[x] = order[x]; tok[x] = order[x] / K; }   // cold: must not count
        std::vector<double> ref((size_t) T * N);
        for (int t = 0; t < T; ++t)
            for (int d = 0; d < N; ++d) {
                double a = sh[(size_t) t * N + d];
                if (gated) a *= 1.0 / (1.0 + std::exp(-(double) g[t]));
                for (int x = 0; x < hot_n; ++x)
                    if (tok[x] == t) a += (double) w[dst[x]] * hits[(size_t) dst[x] * N + d];
                ref[(size_t) t * N + d] = a;
            }
        ck(hipMemcpy(d_hits, hits.data(), hits.size() * 4, hipMemcpyHostToDevice));
        ck(hipMemcpy(d_w, w.data(), w.size() * 4, hipMemcpyHostToDevice));
        ck(hipMemcpy(d_sh, sh.data(), sh.size() * 4, hipMemcpyHostToDevice));
        ck(hipMemcpy(d_g, g.data(), g.size() * 4, hipMemcpyHostToDevice));
        ck(hipMemcpy(d_plan, plan.data(), plan.size() * 4, hipMemcpyHostToDevice));
        strata::kernels::ps5_pred_hot_combine(d_hits, d_plan, capx, d_w, d_sh, gated ? d_g : nullptr, d_out, N, K, T,
                                              nullptr);
        ck(hipDeviceSynchronize());
        std::vector<float> out((size_t) T * N);
        ck(hipMemcpy(out.data(), d_out, out.size() * 4, hipMemcpyDeviceToHost));
        double worst = 0.0;
        for (size_t i = 0; i < out.size(); ++i)
            worst = std::fmax(worst, std::fabs((double) out[i] - ref[i]) / (1.0 + std::fabs(ref[i])));
        if (worst > 1e-5) {
            std::printf("FAIL T=%d gated=%d trial=%d: relative difference %.3g\n", T, gated, trial, worst);
            return 1;
        }
        ++cases;
    }
    bool refused = false;
    try { strata::kernels::ps5_pred_hot_combine(d_hits, d_plan, 5, d_w, d_sh, nullptr, d_out, N, K, 1, nullptr); }
    catch (const std::invalid_argument&) { refused = true; }
    if (!refused) { std::printf("FAIL: a plan capacity below the rows was accepted\n"); return 2; }
    std::printf("PASS %d GPU/reference cases (1..8 rows, gated and plain shared rows, cold entries ignored)\n", cases);
    return 0;
}
#endif
