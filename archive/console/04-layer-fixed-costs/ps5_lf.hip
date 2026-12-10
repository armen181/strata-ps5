// ps5_lf.hip - round 2 spec 04 (11 Nov 2026): the router stage of the PS5 verify window, opt-in.
//
//   STRATA_PS5_LF_ECAP=1  ps5lf::ecap_fast   the PR3545 entry cap (ecap_redirect in q38-iq3s-tune5-ecap-rank.hip) with
//                                             its data in LDS and its loops spread over the block.  Same output bits.
//   STRATA_PS5_LF_TAIL=1  ps5lf::router_tail native_router_top10_multi's top-10 (route_multi, copied line by line), the
//                                             entry cap and doorbell_publish_res in ONE launch.  Same output bits, two
//                                             graph nodes fewer per layer.
//
// Why: ecap_redirect runs every loop on thread 0 with its ids/w in global memory and `ranks` in scratch.  A window of
// T rows does (cap-k)(n-k) + cap*n + (fold attempts) dependent loads, n = 10 T: 848 at T = 4, about 60 us at ~120
// cycles a load (spec 04 section 3).  Here every loop reads LDS, the selection is one rank per thread, the ranks one
// slot per thread, and the fold (serial by nature) tests all attempts of one entry with one wave ballot.
// The parallel form was checked against a transcription of ecap_redirect on 30,000 random windows
// (ecap_equivalence.py, 0 mismatches); lf_init() checks the GPU code against the engine's own kernels at start-up.
//
// Build (q38_variant_build.py extra object, flags as ps5-hc-v2.o):
//   /opt/rocm/bin/amdclang++ -O3 -std=c++20 --offload-arch=gfx1013 -fPIC -D__HIP_PLATFORM_AMD__=1 \
//       -DSTRATA_VERIFY_MAX_T=16 -I/data/build/Strata-q38-serve-20261104/include -x hip -c ps5_lf.hip -o ps5-lf.o
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace strata::kernels {   // the engine's kernels (libstrata_kernels.a, ecap.o), used by the start-up check only
void native_router_top10_multi(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream);
void ps5_verify_ecap_rank(int32_t*, float*, int, int, int, void*, bool);
void doorbell_publish_res(const float* x, const int32_t* ids, const int32_t* d_res, int n_expert, int64_t n, int64_t k,
                          float* x_out, int32_t* ids_out, uint32_t* d_seq, void* stream);
}  // namespace strata::kernels

namespace ps5lf {
namespace {
constexpr int K = 10, NE = 512, MAXT = 8, MAXN = MAXT * K, THREADS = 256;

// ---- native_router.cu (ffa80d7, unchanged by the serve patch): warp_sum / warp_max / route_multi, copied ----------
// The arithmetic is the original's, in the original order: max over 16 values per lane then the xor tree, expf of the
// shifted values summed per lane then the xor tree, one reciprocal, then 10 rounds of argmax with the lower id on ties.
__device__ __forceinline__ float rt_warp_sum(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value += __shfl_xor(value, mask, 32);
    return value;
}
__device__ __forceinline__ float rt_warp_max(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value = fmaxf(value, __shfl_xor(value, mask, 32));
    return value;
}
// One token on one wave (lane = 0..31): route_multi's body with the outputs in LDS instead of global memory.
__device__ __forceinline__ void route_one(const float* __restrict__ logits, int32_t* ids, float* weights, int lane) {
    float values[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) values[i] = logits[lane + i * 32];
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) maximum = fmaxf(maximum, values[i]);
    maximum = rt_warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / rt_warp_sum(sum);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] *= reciprocal;
        if (isnan(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < 10; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 16; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor(best, mask, 32);
            const int other_id = __shfl_xor(expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            selected_sum += best;   // accumulated by the WINNING lane, in selection order (as the original)
        }
        if (rank == lane) selected = best;
    }
    selected_sum = fmaxf(rt_warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < 10) weights[lane] = selected * inverse_selected_sum;
}

// ---- the entry cap (ecap_redirect), in LDS ----------------------------------------------------------------------
struct Smem {
    int32_t id[MAXN];
    float w[MAXN];
    int32_t verdict[MAXN];   // -1 keep, -2 selected extra, >= 0 folded onto kept[verdict]
    int32_t kept[MAXN];
    int32_t rank[MAXN];
    int nan_flag;
};

// ecap_redirect, line by line, on the LDS copy (thread 0 only).  Used when a weight is NaN: the parallel selection
// below assumes ordered weights; NaN never comes out of route_multi (its NaN probabilities become -FLT_MAX), but the
// original's behaviour is kept for any input.
__device__ void ecap_serial(Smem& s, int n, int cap, bool rank_fold) {
    int count = 0;
    for (int i = 0; i < n; ++i) s.verdict[i] = -1;
    for (int i = 0; i < K; ++i) s.kept[count++] = s.id[i];
    for (int st = 0; st < cap - K; ++st) {
        int best = -1;
        for (int j = K; j < n; ++j)
            if (s.verdict[j] == -1 && (best < 0 || s.w[j] > s.w[best])) best = j;
        if (best < 0) break;
        s.verdict[best] = -2;
        s.kept[count++] = s.id[best];
    }
    for (int q = 0; q < count; ++q) {
        int r = 99;
        for (int j = 0; j < n; ++j)
            if ((j < K || s.verdict[j] == -2) && s.id[j] == s.kept[q]) r = min(r, j % K);
        s.rank[q] = r;
    }
    int fold = 0;
    for (int j = K; j < n; ++j) {
        if (s.verdict[j] != -1) continue;
        int target = fold % count;
        if (rank_fold)
            for (int attempt = 0; attempt < count; ++attempt) {
                const int candidate = (fold + attempt) % count;
                if (s.rank[candidate] <= j % K) { target = candidate; break; }
            }
        s.verdict[j] = target;
        fold = target + 1;
    }
    for (int i = 0; i < n; ++i)
        if (s.verdict[i] >= 0) { s.id[i] = s.kept[s.verdict[i]]; s.w[i] = 0.0f; }
}

// The parallel form (every thread of the block calls it; uniform arguments).  Precondition: s.id / s.w hold the n
// entries.  Postcondition: s.id / s.w hold what ecap_redirect leaves in ids / w; ends after a __syncthreads().
__device__ void ecap_block(Smem& s, int n, int cap, bool rank_fold) {
    if (n <= K || cap <= K || cap >= n) return;   // ps5_verify_ecap_rank returns without a launch here
    const int tid = threadIdx.x;
    if (tid == 0) s.nan_flag = 0;
    __syncthreads();
    if (tid < n && isnan(s.w[tid])) s.nan_flag = 1;   // same value from every writer
    __syncthreads();
    if (s.nan_flag) {
        if (tid == 0) ecap_serial(s, n, cap, rank_fold);
        __syncthreads();
        return;
    }
    const int extra = cap - K;
    // 1. the selection: an extra entry's place in the order (weight descending, index ascending) is the step at which
    //    ecap_redirect's scan (strict >, first index wins) picks it; the first `extra` places are kept, in that order
    if (tid < n) {
        s.verdict[tid] = -1;
        if (tid < K) {
            s.kept[tid] = s.id[tid];
        } else {
            const float wj = s.w[tid];
            int r = 0;
            for (int i = K; i < n; ++i) {
                const float wi = s.w[i];
                r += (wi > wj || (wi == wj && i < tid)) ? 1 : 0;
            }
            if (r < extra) {
                s.verdict[tid] = -2;
                s.kept[K + r] = s.id[tid];
            }
        }
    }
    __syncthreads();
    // 2. each kept slot's best rank among the kept entries (independent per slot)
    if (tid < cap) {
        const int32_t e = s.kept[tid];
        int r = 99;
        for (int j = 0; j < n; ++j)
            if ((j < K || s.verdict[j] == -2) && s.id[j] == e) r = min(r, j % K);
        s.rank[tid] = r;
    }
    __syncthreads();
    // 3. the fold: serial over the entries, on wave 0; the attempts of one entry are tested together and the first that
    //    passes wins (ecap_redirect's attempt loop breaks at the first pass).  fold <= cap and attempt < cap, so the
    //    modulo is one conditional subtraction.
    if (tid < 32) {
        const int lane = tid;
        int fold = 0;
        for (int j = K; j < n; ++j) {
            if (s.verdict[j] != -1) continue;   // the same LDS word for every lane: uniform
            const int f = fold >= cap ? fold - cap : fold;
            int target = f;
            if (rank_fold) {
                const int jr = j % K;
                int found = -1;
                for (int base = 0; base < cap && found < 0; base += 32) {
                    const int a = base + lane;
                    bool ok = false;
                    if (a < cap) {
                        int cand = f + a;
                        if (cand >= cap) cand -= cap;
                        ok = s.rank[cand] <= jr;
                    }
                    const unsigned long long m = __ballot(ok);
                    if (m != 0ull) found = base + __ffsll((long long) m) - 1;
                }
                if (found >= 0) {
                    target = f + found;
                    if (target >= cap) target -= cap;
                }
            }
            if (lane == 0) s.verdict[j] = target;
            fold = target + 1;
        }
    }
    __syncthreads();
    if (tid < n && s.verdict[tid] >= 0) {
        s.id[tid] = s.kept[s.verdict[tid]];
        s.w[tid] = 0.0f;
    }
    __syncthreads();
}

__global__ void __launch_bounds__(128) ecap_fast_kernel(int32_t* ids, float* w, int n, int cap, int rank_fold) {
    __shared__ Smem s;
    const int tid = threadIdx.x;
    if (tid < n) { s.id[tid] = ids[tid]; s.w[tid] = w[tid]; }
    __syncthreads();
    ecap_block(s, n, cap, rank_fold != 0);
    if (tid < n) { ids[tid] = s.id[tid]; w[tid] = s.w[tid]; }
}

// top-10 (one wave per row) -> entry cap -> the window's ids / w -> doorbell_publish_res, in one block of 256 threads
__global__ void __launch_bounds__(THREADS) router_tail_kernel(const float* __restrict__ logits, int32_t* ids, float* w,
                                                             int n_tok, int cap, int rank_fold,
                                                             const float* __restrict__ x, const int32_t* __restrict__ d_res,
                                                             int n_expert, long long n_x, float* x_out, int32_t* ids_out,
                                                             uint32_t* seq) {
    __shared__ Smem s;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int n = n_tok * K;
    if (wave < n_tok) route_one(logits + (size_t) wave * NE, s.id + wave * K, s.w + wave * K, lane);
    __syncthreads();
    if (cap > K && n_tok > 1) ecap_block(s, n, cap, rank_fold != 0);
    // what native_router_top10_multi + ps5_verify_ecap_rank leave in ids_ / w_ (the combine and the plan read them)
    if (tid < n) { ids[tid] = s.id[tid]; w[tid] = s.w[tid]; }
    // doorbell_publish_res: the ids always, the rows when an id is not in this GPU's table, the fence, then the ring
    int any_miss = 0;
    if (tid < n) {
        const int32_t id = s.id[tid];
        ids_out[tid] = id;
        if (d_res == nullptr || id < 0 || id >= n_expert || d_res[id] < 0) any_miss = 1;
    }
    if (__syncthreads_or(any_miss)) {
        if ((n_x & 3) == 0 && ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(x_out)) & 15) == 0) {
            const float4* x4 = reinterpret_cast<const float4*>(x);
            float4* o4 = reinterpret_cast<float4*>(x_out);
            for (long long i = tid; i < n_x / 4; i += THREADS) o4[i] = x4[i];
        } else {
            for (long long i = tid; i < n_x; i += THREADS) x_out[i] = x[i];
        }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        *(volatile uint32_t*) seq = *(volatile uint32_t*) seq + 1u;
        __threadfence_system();   // #697: HIP only; on RDNA4 the volatile store alone can sit in L2 until the stream syncs
    }
}

struct State {
    bool tried = false;
    bool ecap_ok = false;
    bool tail_ok = false;
};
State g_st;

bool ck(hipError_t e, const char* what) {
    if (e == hipSuccess) return true;
    std::fprintf(stderr, "strata ps5 lf: %s: %s\n", what, hipGetErrorString(e));
    (void) hipGetLastError();
    return false;
}

// a window like the engine's probe (q38-iq3s-tune5-ecap-rank.hip STRATA_PS5_ECAP_PROBE): ids from 512 with duplicates,
// weights with ties and zeros, or softmax-like weights
void make_window(std::mt19937& rng, int T, int mode, std::vector<int32_t>& ids, std::vector<float>& w) {
    ids.assign((size_t) T * K, 0);
    w.assign((size_t) T * K, 0.0f);
    std::vector<int> pool(NE);
    for (int t = 0; t < T; ++t) {
        for (int e = 0; e < NE; ++e) pool[(size_t) e] = e;
        std::shuffle(pool.begin(), pool.end(), rng);
        float s = 0.0f;
        for (int j = 0; j < K; ++j) {
            ids[(size_t) (t * K + j)] = pool[(size_t) j];
            const float v = mode == 0 ? (float) (rng() % 17) / 32.0f : (float) (rng() % 100000) / 100000.0f;
            w[(size_t) (t * K + j)] = v;
            s += v;
        }
        if (mode == 2 && s > 0.0f)
            for (int j = 0; j < K; ++j) w[(size_t) (t * K + j)] /= s;
    }
    if (rng() % 3 == 0)
        for (int i = K; i < T * K; ++i) ids[(size_t) i] = ids[(size_t) (i % K)];
    if (rng() % 5 == 0)
        for (int i = K; i < T * K; ++i)
            if (rng() & 1) ids[(size_t) i] = ids[(size_t) (rng() % K)];
}

bool check_ecap(hipStream_t st, int32_t* da, float* wa, int32_t* db, float* wb) {
    std::mt19937 rng(3545512);
    const int caps[] = {11, 12, 16, 16, 16, 20, 24, 40, 79};
    int cases = 0;
    for (int it = 0; it < 1500; ++it) {
        const int T = 2 + (int) (rng() % 7);
        const int n = T * K;
        const int cap = caps[rng() % 9];
        const bool fold = (rng() % 10) < 7;
        std::vector<int32_t> ids;
        std::vector<float> w;
        make_window(rng, T, it % 3, ids, w);
        if (!ck(hipMemcpyAsync(da, ids.data(), (size_t) n * 4, hipMemcpyHostToDevice, st), "ecap check copy") ||
            !ck(hipMemcpyAsync(db, ids.data(), (size_t) n * 4, hipMemcpyHostToDevice, st), "ecap check copy") ||
            !ck(hipMemcpyAsync(wa, w.data(), (size_t) n * 4, hipMemcpyHostToDevice, st), "ecap check copy") ||
            !ck(hipMemcpyAsync(wb, w.data(), (size_t) n * 4, hipMemcpyHostToDevice, st), "ecap check copy"))
            return false;
        try {
            strata::kernels::ps5_verify_ecap_rank(da, wa, n, K, cap, st, fold);
        } catch (...) {
            std::fprintf(stderr, "strata ps5 lf: the engine's ECAP refused a check window (T %d, cap %d)\n", T, cap);
            return false;
        }
        if (n > K && cap > K && cap < n)
            hipLaunchKernelGGL(ecap_fast_kernel, dim3(1), dim3(128), 0, st, db, wb, n, cap, fold ? 1 : 0);
        std::vector<int32_t> ia((size_t) n), ib((size_t) n);
        std::vector<float> fa((size_t) n), fb((size_t) n);
        if (!ck(hipMemcpyAsync(ia.data(), da, (size_t) n * 4, hipMemcpyDeviceToHost, st), "ecap check read") ||
            !ck(hipMemcpyAsync(ib.data(), db, (size_t) n * 4, hipMemcpyDeviceToHost, st), "ecap check read") ||
            !ck(hipMemcpyAsync(fa.data(), wa, (size_t) n * 4, hipMemcpyDeviceToHost, st), "ecap check read") ||
            !ck(hipMemcpyAsync(fb.data(), wb, (size_t) n * 4, hipMemcpyDeviceToHost, st), "ecap check read") ||
            !ck(hipStreamSynchronize(st), "ecap check sync"))
            return false;
        if (ia != ib || std::memcmp(fa.data(), fb.data(), (size_t) n * 4) != 0) {
            std::fprintf(stderr, "strata ps5 lf: ECAP check FAILED at case %d (T %d, cap %d, rank_fold %d)\n", it, T, cap,
                         (int) fold);
            return false;
        }
        ++cases;
    }
    std::fprintf(stderr, "strata ps5 lf: ECAP checked bitwise against ps5_verify_ecap_rank on %d windows\n", cases);
    return true;
}

bool check_tail(hipStream_t st) {
    const int N = 2560;
    std::mt19937 rng(20261111);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    float *lg = nullptr, *wa = nullptr, *wb = nullptr, *x = nullptr, *xa = nullptr, *xb = nullptr;
    int32_t *ia = nullptr, *ib = nullptr, *oa = nullptr, *ob = nullptr, *res = nullptr;
    uint32_t *sa = nullptr, *sb = nullptr;
    bool ok = ck(hipMalloc(&lg, (size_t) MAXT * NE * 4), "tail check alloc") && ck(hipMalloc(&wa, MAXN * 4), "tail check alloc") &&
              ck(hipMalloc(&wb, MAXN * 4), "tail check alloc") && ck(hipMalloc(&x, (size_t) MAXT * N * 4), "tail check alloc") &&
              ck(hipMalloc(&xa, (size_t) MAXT * N * 4), "tail check alloc") &&
              ck(hipMalloc(&xb, (size_t) MAXT * N * 4), "tail check alloc") && ck(hipMalloc(&ia, MAXN * 4), "tail check alloc") &&
              ck(hipMalloc(&ib, MAXN * 4), "tail check alloc") && ck(hipMalloc(&oa, MAXN * 4), "tail check alloc") &&
              ck(hipMalloc(&ob, MAXN * 4), "tail check alloc") && ck(hipMalloc(&res, NE * 4), "tail check alloc") &&
              ck(hipMalloc(&sa, 64), "tail check alloc") && ck(hipMalloc(&sb, 64), "tail check alloc");
    int cases = 0;
    for (int it = 0; ok && it < 400; ++it) {
        const int T = 2 + (int) (rng() % 7);
        const int n = T * K;
        const int cap = (it % 4 == 3) ? 20 : 16;
        const bool fold = (it % 5) != 4;
        std::vector<float> h((size_t) T * NE);
        for (auto& v : h) v = nd(rng);
        for (int t = 0; t < T; ++t)   // ties: a few experts share a logit with another of the same row
            for (int r = 0; r < 6; ++r) h[(size_t) t * NE + rng() % NE] = h[(size_t) t * NE + rng() % NE];
        if (it % 7 == 0)   // a row whose ten best are within a few ulps (and some exactly equal)
            for (int e = 0; e < 32; ++e) h[(size_t) e] = 8.0f + (float) (e % 3) * 1e-6f;
        std::vector<int32_t> hr((size_t) NE);
        const int mode = it % 3;   // 0: some experts not resident, 1: all resident (no row copy), 2: no table
        for (auto& v : hr) v = (mode == 1 || rng() % 10 < 7) ? (int32_t) (rng() % 4096) : -1;
        std::vector<float> hx((size_t) T * N);
        for (auto& v : hx) v = nd(rng);
        std::vector<float> junk((size_t) MAXT * N, -7.25f);
        const uint32_t seq0[16] = {41u, 0u};
        ok = ck(hipMemcpyAsync(lg, h.data(), h.size() * 4, hipMemcpyHostToDevice, st), "tail check copy") &&
             ck(hipMemcpyAsync(res, hr.data(), hr.size() * 4, hipMemcpyHostToDevice, st), "tail check copy") &&
             ck(hipMemcpyAsync(x, hx.data(), hx.size() * 4, hipMemcpyHostToDevice, st), "tail check copy") &&
             ck(hipMemcpyAsync(xa, junk.data(), junk.size() * 4, hipMemcpyHostToDevice, st), "tail check copy") &&
             ck(hipMemcpyAsync(xb, junk.data(), junk.size() * 4, hipMemcpyHostToDevice, st), "tail check copy") &&
             ck(hipMemcpyAsync(sa, seq0, 64, hipMemcpyHostToDevice, st), "tail check copy") &&
             ck(hipMemcpyAsync(sb, seq0, 64, hipMemcpyHostToDevice, st), "tail check copy");
        if (!ok) break;
        const int32_t* d_res = mode == 2 ? nullptr : res;
        try {   // the engine's path, as verify.cpp records it
            strata::kernels::native_router_top10_multi(lg, ia, wa, T, st);
            strata::kernels::ps5_verify_ecap_rank(ia, wa, n, K, cap, st, fold);
            strata::kernels::doorbell_publish_res(x, ia, d_res, NE, (int64_t) T * N, (int64_t) n, xa, oa, sa, st);
        } catch (...) {
            std::fprintf(stderr, "strata ps5 lf: the engine's router path refused a check window\n");
            ok = false;
            break;
        }
        hipLaunchKernelGGL(router_tail_kernel, dim3(1), dim3(THREADS), 0, st, lg, ib, wb, T, cap, fold ? 1 : 0, x, d_res, NE,
                           (long long) T * N, xb, ob, sb);
        std::vector<int32_t> a1((size_t) n), b1((size_t) n), a2((size_t) n), b2((size_t) n);
        std::vector<float> a3((size_t) n), b3((size_t) n), a4((size_t) T * N), b4((size_t) T * N);
        uint32_t qa = 0, qb = 0;
        ok = ck(hipMemcpyAsync(a1.data(), ia, (size_t) n * 4, hipMemcpyDeviceToHost, st), "tail check read") &&
             ck(hipMemcpyAsync(b1.data(), ib, (size_t) n * 4, hipMemcpyDeviceToHost, st), "tail check read") &&
             ck(hipMemcpyAsync(a2.data(), oa, (size_t) n * 4, hipMemcpyDeviceToHost, st), "tail check read") &&
             ck(hipMemcpyAsync(b2.data(), ob, (size_t) n * 4, hipMemcpyDeviceToHost, st), "tail check read") &&
             ck(hipMemcpyAsync(a3.data(), wa, (size_t) n * 4, hipMemcpyDeviceToHost, st), "tail check read") &&
             ck(hipMemcpyAsync(b3.data(), wb, (size_t) n * 4, hipMemcpyDeviceToHost, st), "tail check read") &&
             ck(hipMemcpyAsync(a4.data(), xa, a4.size() * 4, hipMemcpyDeviceToHost, st), "tail check read") &&
             ck(hipMemcpyAsync(b4.data(), xb, b4.size() * 4, hipMemcpyDeviceToHost, st), "tail check read") &&
             ck(hipMemcpyAsync(&qa, sa, 4, hipMemcpyDeviceToHost, st), "tail check read") &&
             ck(hipMemcpyAsync(&qb, sb, 4, hipMemcpyDeviceToHost, st), "tail check read") &&
             ck(hipStreamSynchronize(st), "tail check sync");
        if (!ok) break;
        if (a1 != b1 || a2 != b2 || std::memcmp(a3.data(), b3.data(), (size_t) n * 4) != 0 ||
            std::memcmp(a4.data(), b4.data(), a4.size() * 4) != 0 || qa != qb || qa != 42u) {
            std::fprintf(stderr, "strata ps5 lf: router tail check FAILED at case %d (T %d, cap %d, rank_fold %d, mode %d): "
                                 "ids %s, weights %s, published ids %s, rows %s, ring %u/%u\n",
                         it, T, cap, (int) fold, mode, a1 == b1 ? "same" : "DIFFER",
                         std::memcmp(a3.data(), b3.data(), (size_t) n * 4) ? "DIFFER" : "same", a2 == b2 ? "same" : "DIFFER",
                         std::memcmp(a4.data(), b4.data(), a4.size() * 4) ? "DIFFER" : "same", qa, qb);
            ok = false;
            break;
        }
        ++cases;
    }
    (void) hipFree(lg); (void) hipFree(wa); (void) hipFree(wb); (void) hipFree(x); (void) hipFree(xa); (void) hipFree(xb);
    (void) hipFree(ia); (void) hipFree(ib); (void) hipFree(oa); (void) hipFree(ob); (void) hipFree(res); (void) hipFree(sa);
    (void) hipFree(sb);
    if (ok)
        std::fprintf(stderr, "strata ps5 lf: router tail checked bitwise against native_router_top10_multi + "
                             "ps5_verify_ecap_rank + doorbell_publish_res on %d windows (T 2..8)\n", cases);
    return ok;
}
}  // namespace

// Before any graph capture (Verifier::init).  Prints one line per feature: on, or off and why.
bool lf_init(bool ecap, bool tail) {
    if (g_st.tried) return g_st.ecap_ok || g_st.tail_ok;
    g_st.tried = true;
    hipStream_t st = nullptr;
    if (!ck(hipStreamCreateWithFlags(&st, hipStreamNonBlocking), "check stream")) return false;
    int32_t *da = nullptr, *db = nullptr;
    float *wa = nullptr, *wb = nullptr;
    bool ok = ck(hipMalloc(&da, MAXN * 4), "check alloc") && ck(hipMalloc(&db, MAXN * 4), "check alloc") &&
              ck(hipMalloc(&wa, MAXN * 4), "check alloc") && ck(hipMalloc(&wb, MAXN * 4), "check alloc");
    const bool ecap_checked = ok && (ecap || tail) && check_ecap(st, da, wa, db, wb);
    g_st.ecap_ok = ecap && ecap_checked;
    g_st.tail_ok = tail && ecap_checked && check_tail(st);
    (void) hipFree(da); (void) hipFree(db); (void) hipFree(wa); (void) hipFree(wb);
    (void) hipStreamDestroy(st);
    (void) hipDeviceSynchronize();
    (void) hipGetLastError();
    if (ecap)
        std::fprintf(stderr, "strata ps5: STRATA_PS5_LF_ECAP=1: %s\n",
                     g_st.ecap_ok ? "the entry cap runs in LDS on one block (ps5lf::ecap_fast), output bits unchanged"
                                  : "OFF (the start-up check failed; the engine's ECAP kernel runs)");
    if (tail)
        std::fprintf(stderr, "strata ps5: STRATA_PS5_LF_TAIL=1: %s\n",
                     g_st.tail_ok ? "top-10, entry cap and doorbell in one launch (ps5lf::router_tail), output bits unchanged"
                                  : "OFF (the start-up check failed; the engine's three kernels run)");
    return g_st.ecap_ok || g_st.tail_ok;
}

bool tail_ready() { return g_st.tail_ok; }

// ps5_verify_ecap_rank's contract.  False: not taken (the caller runs the engine's kernel).
bool ecap_fast(int32_t* ids, float* w, int n, int k, int cap, bool rank_fold, void* stream) {
    if (!g_st.ecap_ok || k != K || n > MAXN || n % K != 0 || ids == nullptr || w == nullptr) return false;
    if (n <= k || cap <= k || cap >= n) return true;   // the engine's launcher returns without a launch here
    hipLaunchKernelGGL(ecap_fast_kernel, dim3(1), dim3(128), 0, (hipStream_t) stream, ids, w, n, cap, rank_fold ? 1 : 0);
    return hipGetLastError() == hipSuccess;
}

// native_router_top10_multi(logits, ids, w, n_tok) + (cap > 10 && n_tok > 1: ps5_verify_ecap_rank(ids, w, n_tok * 10, 10,
// cap, rank_fold)) + doorbell_publish_res(x, ids, d_res, n_expert, n_x, n_tok * 10, x_out, ids_out, seq), one launch.
bool router_tail(const float* logits, int32_t* ids, float* w, int n_tok, int cap, bool rank_fold, const float* x,
                 const int32_t* d_res, int n_expert, long long n_x, float* x_out, int32_t* ids_out, uint32_t* seq,
                 void* stream) {
    if (!g_st.tail_ok || n_tok < 1 || n_tok > MAXT || cap > MAXN || logits == nullptr || ids == nullptr || w == nullptr ||
        x == nullptr || x_out == nullptr || ids_out == nullptr || seq == nullptr)
        return false;
    hipLaunchKernelGGL(router_tail_kernel, dim3(1), dim3(THREADS), 0, (hipStream_t) stream, logits, ids, w, n_tok, cap,
                       rank_fold ? 1 : 0, x, d_res, n_expert, n_x, x_out, ids_out, seq);
    return hipGetLastError() == hipSuccess;
}
}  // namespace ps5lf
