// select_bench.hip - round-2 spec 05, task T0: what the context-dependent QSA work costs on the PS5, without the model.
// Times the engine's own kernels (linked from libstrata_kernels.a: the device code the engine runs) for one QSA layer:
//   qsa_block_scores (STRATA_QSA_ROWS=1 as best5/best6) + qsa_block_topk   - the indexer select of a verify window
//   kv_stream_resolve with 9,216 resident cells (2,304 slots)              - KV streaming, at 0 / 7.5 / 25% new blocks
// at contexts of 8K, 16K, 32K, 64K, 100K and 128K cells and n_q = 1..5 rows. Multiply by 12 for ms per window.
// Build and run with build_bench.sh (server stopped, bench lock held). Output: one line per (context, n_q).
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); std::exit(2); } } while (0)

using namespace strata::kernels;

namespace {
constexpr int MAXQ = 5, ID = 128, IQ = 4, PAGE = 4, CAP = 2051;
constexpr int64_t MAX_CELLS = 131072, MAX_BLOCKS = MAX_CELLS / PAGE + 2;
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
}  // namespace

int main() {
    setenv("STRATA_QSA_ROWS", "1", 0);           // best5/best6
    setenv("STRATA_SELECT_SIMT", "2", 0);
    const QsaShapes s = qsa_real_shapes();
    std::mt19937 rng(7);
    hipStream_t st;
    CK(hipStreamCreate(&st));
    // indexer state of one layer (FP32 pooled keys for every block, the dead key), queries, steps, scores, ids
    float *pooled, *dead, *qidx, *scores; int32_t *steps, *ids;
    CK(hipMalloc(&pooled, MAX_BLOCKS * ID * 4)); CK(hipMalloc(&dead, ID * 4)); CK(hipMalloc(&qidx, MAXQ * IQ * ID * 4));
    CK(hipMalloc(&scores, MAXQ * MAX_BLOCKS * 4)); CK(hipMalloc(&steps, MAXQ * 16)); CK(hipMalloc(&ids, MAXQ * CAP * 4));
    {
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> h(MAX_BLOCKS * ID);
        for (auto& x : h) x = nd(rng) * 0.09f;   // a normed key: rms ~ 1/sqrt(128)
        CK(hipMemcpy(pooled, h.data(), h.size() * 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(dead, h.data(), ID * 4, hipMemcpyHostToDevice));
        std::vector<float> hq(MAXQ * IQ * ID);
        for (auto& x : hq) x = nd(rng);
        CK(hipMemcpy(qidx, hq.data(), hq.size() * 4, hipMemcpyHostToDevice));
    }
    // KV streaming map + K8V4 slot pools (9,216 cells) + a host copy for every block (registered, mapped)
    const int64_t n_slots = 9216 / PAGE;
    KvStreamMap m;
    CK(hipMalloc(&m.page_table, MAX_BLOCKS * 4)); CK(hipMalloc(&m.slot_block, n_slots * 4));
    CK(hipMalloc(&m.slot_stamp, n_slots * 4)); CK(hipMalloc(&m.slot_ref, n_slots * 4));
    CK(hipMalloc(&m.miss_block, n_slots * 4)); CK(hipMalloc(&m.miss_slot, n_slots * 4));
    CK(hipMalloc(&m.ctl, kKvCtlInts * 4));
    m.n_blocks = MAX_BLOCKS; m.n_slots = n_slots;
    const uint64_t blk = kv_block_bytes(s, kKvHybrid);                         // 3,264 B
    const uint64_t rows_s = (uint64_t) n_slots * 2 * PAGE, rows_h = (uint64_t) MAX_BLOCKS * 2 * PAGE;
    QsaAttnPools slots;
    int8_t* kq; uint16_t* ks; uint8_t* vq;
    CK(hipMalloc(&kq, rows_s * 256)); CK(hipMalloc(&ks, rows_s * 8)); CK(hipMalloc(&vq, rows_s * 144));
    slots.k_q = kq; slots.k_scale = ks; slots.v_q4 = vq; slots.page_table = m.page_table;
    KvHostPools host;
    void *hk, *hs, *hv;
    CK(hipHostMalloc(&hk, rows_h * 256, hipHostMallocMapped | hipHostMallocPortable));
    CK(hipHostMalloc(&hs, rows_h * 8, hipHostMallocMapped | hipHostMallocPortable));
    CK(hipHostMalloc(&hv, rows_h * 144, hipHostMallocMapped | hipHostMallocPortable));
    host.k_q = (int8_t*) hk; host.k_scale = (uint16_t*) hs; host.v_q4 = (uint8_t*) hv;
    std::printf("block %llu B; columns: us per layer call (median of 7 x 20)\n", (unsigned long long) blk);
    std::printf("cells    n_q   scores  topk   resolve0%%  resolve7.5%%  resolve25%%\n");
    for (int64_t n_kv : {9256LL, 16640LL, 33024LL, 66600LL, 101064LL, 131072LL}) {
        for (int nq = 1; nq <= MAXQ; ++nq) {
            std::vector<int32_t> hst(MAXQ * 4);
            for (int r = 0; r < MAXQ; ++r) {
                const int64_t pos = n_kv - MAXQ + r;   // the window's rows: consecutive positions
                hst[r * 4 + 0] = (int32_t) pos; hst[r * 4 + 1] = (int32_t) (pos + 1);
                hst[r * 4 + 2] = (int32_t) ((pos + 1) / PAGE); hst[r * 4 + 3] = (int32_t) std::min<int64_t>(pos + 1, CAP);
            }
            CK(hipMemcpy(steps, hst.data(), hst.size() * 4, hipMemcpyHostToDevice));
            hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
            auto timeit = [&](auto&& fn, int reps) {
                std::vector<double> runs;
                for (int k = 0; k < 7; ++k) {
                    CK(hipEventRecord(e0, st));
                    for (int i = 0; i < reps; ++i) fn(i);
                    CK(hipEventRecord(e1, st)); CK(hipEventSynchronize(e1));
                    float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1));
                    runs.push_back(ms * 1000.0 / reps);
                }
                return median(runs);
            };
            const double t_sc = timeit([&](int) {
                qsa_block_scores(pooled, dead, qidx, steps, nq, MAX_BLOCKS, s, scores, st); }, 20);
            const double t_tk = timeit([&](int) {
                qsa_block_topk(scores, steps, nq, MAX_BLOCKS, CAP, s, ids, st); }, 20);
            // resolve: a sequence of 20 selections per row where a fraction `churn` of the blocks is new each call
            double t_rs[3];
            const double churns[3] = {0.0, 0.075, 0.25};
            for (int ci = 0; ci < 3; ++ci) {
                const int calls = 20;
                std::vector<int32_t> seq((size_t) calls * MAXQ * CAP);
                const int64_t nb = n_kv / PAGE;
                std::uniform_int_distribution<int64_t> any(0, nb - 1);
                std::uniform_real_distribution<double> u(0, 1);
                std::vector<int64_t> cur;
                while ((int) cur.size() < CAP / PAGE) cur.push_back(any(rng));
                for (int c = 0; c < calls; ++c) {
                    for (auto& b : cur) if (u(rng) < churns[ci]) b = any(rng);
                    for (int r = 0; r < MAXQ; ++r) {
                        std::vector<int64_t> bl = cur;
                        for (auto& b : bl) if (u(rng) < 0.25) b = any(rng);   // rows of one window differ ~25%
                        std::sort(bl.begin(), bl.end()); bl.erase(std::unique(bl.begin(), bl.end()), bl.end());
                        int w = 0;
                        for (int64_t b : bl) for (int k = 0; k < PAGE && w < CAP; ++k) seq[((size_t) c * MAXQ + r) * CAP + w++] = (int32_t) (b * PAGE + k);
                        while (w < CAP) seq[((size_t) c * MAXQ + r) * CAP + w] = seq[((size_t) c * MAXQ + r) * CAP + w - 1], ++w;
                    }
                }
                int32_t* dseq;
                CK(hipMalloc(&dseq, seq.size() * 4));
                CK(hipMemcpy(dseq, seq.data(), seq.size() * 4, hipMemcpyHostToDevice));
                kv_stream_reset(m, st);
                for (int c = 0; c < calls; ++c)   // warm the pool once with the same sequence
                    kv_stream_resolve(m, slots, host, kKvHybrid, dseq + (size_t) c * MAXQ * CAP, steps, nq, CAP, s, st);
                t_rs[ci] = timeit([&](int i) {
                    kv_stream_resolve(m, slots, host, kKvHybrid, dseq + (size_t) (i % calls) * MAXQ * CAP, steps, nq, CAP,
                                      s, st); }, calls);
                CK(hipStreamSynchronize(st));
                CK(hipFree(dseq));
            }
            std::printf("%7lld  %d   %6.1f  %6.1f   %8.1f  %10.1f  %10.1f\n", (long long) n_kv, nq, t_sc, t_tk,
                        t_rs[0], t_rs[1], t_rs[2]);
        }
    }
    const KvStreamCounters kc = kv_stream_counters(m);
    std::printf("resolve counters: %llu misses / %llu lookups in %llu calls, overflow %d\n",
                (unsigned long long) kc.misses, (unsigned long long) kc.lookups, (unsigned long long) kc.calls,
                (int) kc.overflow);
    std::printf("ms per window = 12 x (scores + topk + resolve) / 1000 at the row count of the window\n");
    return 0;
}
