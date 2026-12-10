// test_sampler_u8.hip (1 Dec 2026): unit test of the patch sampler-u8 (console/15-upstream/up_kernels.py), which
// replaces sampler_greedy_kernel's vocabulary loop (src/kernels/cuda/sampler.cu) by sampler_u8.inc: eight loads in
// flight per thread, then the same compare in the same order. The old loop (below, verbatim from the engine) and
// sampler_u8.inc (included, the text the patch inserts) run in the same kernel shape (one block of 1,024 threads per
// row, sampler_greedy_kernel's launch; then its warp / block reduction, copied) on rows that stress the pick: random
// logits; ties everywhere (a few distinct values); the maximum at the first, the last and a tail element; -inf rows;
// NaNs mixed in; a logit_bias array (with -inf bans); a row length that is a multiple of 8 x 1,024 and lengths that
// are not. Every row's (token, value bits) must be equal. Penalties are off, as in greedy decoding (hit_count 0).
//   /opt/rocm/bin/amdclang++ -O3 -std=c++20 --offload-arch=gfx1013 -x hip test_sampler_u8.hip -o test_sampler_u8
//   ./test_sampler_u8          (prints one line per case and "test_sampler_u8: PASS" / "FAIL"; exit code 0 / 1)
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace ps5t {
struct SamplerParams {   // the fields the loop reads (sampler.hpp)
    float penalty_repeat = 1.0f, penalty_freq = 0.0f, penalty_present = 0.0f;
    const float* logit_bias = nullptr;
};
__device__ __forceinline__ float apply_penalties(float logit, int count, const SamplerParams& p) {   // sampler.cu, verbatim
    if (count <= 0) return logit;
    if (logit <= 0.0f) logit *= p.penalty_repeat;
    else               logit /= p.penalty_repeat;
    logit -= (float) count * p.penalty_freq + (count > 0 ? 1.0f : 0.0f) * p.penalty_present;
    return logit;
}

template <bool NEW>
__global__ void greedy(const float* __restrict__ logits, int n_vocab, const SamplerParams p, int* __restrict__ out,
                       float* __restrict__ out_v) {
    const int t = blockIdx.x;
    const float* l = logits + (size_t) t * n_vocab;
    auto hit_count = [&](int) -> int { return 0; };
    float bv = __int_as_float(0xff800000);   // -inf
    int best = n_vocab;
    if constexpr (NEW) {
#include "sampler_u8.inc"
    } else {
        for (int v = threadIdx.x; v < n_vocab; v += blockDim.x) {
            const float s = apply_penalties(p.logit_bias ? l[v] + p.logit_bias[v] : l[v], hit_count(v), p);
            if (s > bv) { bv = s; best = v; }
        }
    }
    // sampler_greedy_kernel's reduction (the same in both)
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down(bv, off, 32);
        const int oi = __shfl_down(best, off, 32);
        if (ov > bv || (ov == bv && oi < best)) { bv = ov; best = oi; }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) { sv[warp] = bv; si[warp] = best; }
    __syncthreads();
    if (warp == 0) {
        const int nw = blockDim.x >> 5;
        bv = lane < nw ? sv[lane] : __int_as_float(0xff800000);
        best = lane < nw ? si[lane] : n_vocab;
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down(bv, off, 32);
            const int oi = __shfl_down(best, off, 32);
            if (ov > bv || (ov == bv && oi < best)) { bv = ov; best = oi; }
        }
        if (lane == 0) { out[t] = best; out_v[t] = bv; }
    }
}
}  // namespace ps5t

static bool ck(hipError_t e) {
    if (e != hipSuccess) { std::printf("HIP: %s\n", hipGetErrorString(e)); return false; }
    return true;
}

int main() {
    std::mt19937 rng(5033);
    std::uniform_real_distribution<float> U(-20.0f, 20.0f);
    const int sizes[] = {248320, 8192 * 4, 8192 * 4 + 1, 1000, 7, 32000};
    const char* kinds[] = {"random", "ties (5 values)", "max at 0", "max at last", "all -inf", "NaN mixed", "bias with bans"};
    bool ok = true;
    int cases = 0;
    for (int n : sizes) {
        for (int kind = 0; kind < 7 && ok; ++kind) {
            const int rows = 5;
            std::vector<float> h((size_t) rows * n), bias(n, 0.0f);
            for (int r = 0; r < rows; ++r)
                for (int i = 0; i < n; ++i) {
                    float x = U(rng);
                    if (kind == 1) x = (float) (int) (rng() % 5);
                    if (kind == 4) x = -INFINITY;
                    if (kind == 5 && rng() % 7 == 0) x = NAN;
                    h[(size_t) r * n + i] = x;
                }
            for (int r = 0; r < rows; ++r) {
                if (kind == 2) h[(size_t) r * n] = 100.0f;
                if (kind == 3) h[(size_t) r * n + n - 1] = 100.0f, h[(size_t) r * n + (r * 977) % n] = 100.0f;
            }
            if (kind == 6) for (int i = 0; i < n; ++i) bias[i] = rng() % 11 == 0 ? -INFINITY : U(rng) * 0.1f;
            float *dl = nullptr, *db = nullptr, *dv0 = nullptr, *dv1 = nullptr;
            int *d0 = nullptr, *d1 = nullptr;
            ok = ck(hipMalloc(&dl, h.size() * 4)) && ck(hipMalloc(&db, (size_t) n * 4)) && ck(hipMalloc(&d0, rows * 4)) &&
                 ck(hipMalloc(&d1, rows * 4)) && ck(hipMalloc(&dv0, rows * 4)) && ck(hipMalloc(&dv1, rows * 4)) &&
                 ck(hipMemcpy(dl, h.data(), h.size() * 4, hipMemcpyHostToDevice)) &&
                 ck(hipMemcpy(db, bias.data(), (size_t) n * 4, hipMemcpyHostToDevice));
            if (!ok) break;
            ps5t::SamplerParams p;
            if (kind == 6) p.logit_bias = db;
            ps5t::greedy<false><<<rows, 1024>>>(dl, n, p, d0, dv0);
            ps5t::greedy<true><<<rows, 1024>>>(dl, n, p, d1, dv1);
            std::vector<int> o0(rows), o1(rows);
            std::vector<float> v0(rows), v1(rows);
            ok = ck(hipDeviceSynchronize()) && ck(hipMemcpy(o0.data(), d0, rows * 4, hipMemcpyDeviceToHost)) &&
                 ck(hipMemcpy(o1.data(), d1, rows * 4, hipMemcpyDeviceToHost)) &&
                 ck(hipMemcpy(v0.data(), dv0, rows * 4, hipMemcpyDeviceToHost)) &&
                 ck(hipMemcpy(v1.data(), dv1, rows * 4, hipMemcpyDeviceToHost));
            int diff = 0;
            for (int r = 0; r < rows; ++r) {
                uint32_t a, b;
                std::memcpy(&a, &v0[r], 4);
                std::memcpy(&b, &v1[r], 4);
                if (o0[r] != o1[r] || a != b) ++diff;
            }
            std::printf("n %6d %-16s %d rows: %d differ (old row 0: token %d)%s\n", n, kinds[kind], rows, diff, o0[0],
                        diff ? "  <-- MISMATCH" : "");
            ok = ok && diff == 0;
            ++cases;
            (void) hipFree(dl); (void) hipFree(db); (void) hipFree(d0); (void) hipFree(d1); (void) hipFree(dv0); (void) hipFree(dv1);
        }
    }
    std::printf(ok ? "test_sampler_u8: PASS (%d cases)\n" : "test_sampler_u8: FAIL (%d cases)\n", cases);
    return ok ? 0 : 1;
}
