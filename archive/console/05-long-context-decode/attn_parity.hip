// attn_parity.hip - round-2 spec 05, task T0: parity and timing of ps5_qsa_attn.hip against the engine's own
// qsa_decode_attn_batch (linked from the base build's libstrata_kernels.a, i.e. the exact device code the engine runs),
// for the K8V4 KV, n_q = 1..5 rows, cap 2,051, contexts up to 131,072 cells; pools in device memory (the VRAM slot
// pool) and in registered host memory through an identity page table (STRATA_PS5_KV_DIRECT, design B1).
//
// Build and run on the console with build_bench.sh (server stopped, bench lock held). Prints, per case:
//   parity: mismatched 32-bit words between the two outputs (must be 0) and the max |difference|
//   time:   us per call (engine: chunk + merge kernels; ps5: one kernel), median of 7 batches of 50 calls
// Environment: STRATA_ATTN_PRE75=1 (as best5/best6) is set by main(); run once more with STRATA_ATTN_MERGE_V2=1
// (design A0) to time the engine's v2 merge (same bits).
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

extern "C" bool strata_ps5_qsa_attn(const float* q, const int32_t* page_table, const int8_t* k_q,
                                    const uint16_t* k_scale, const uint8_t* v_q4, const int32_t* ids,
                                    const int32_t* steps, int cap, int n_kv_heads, int head_dim, int n_head,
                                    int page_size, float* scratch, long long scratch_stride, float* attn, int n_q,
                                    void* stream);

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); std::exit(2); } } while (0)

namespace {
constexpr int HD = 256, NKV = 2, NH = 24, PAGE = 4, CAP = 2051;
constexpr int ROW_K = HD, ROW_S = HD / 64 * 2, ROW_V = 144;   // bytes per (cell, kv head) of K codes, K scales, V

uint16_t f2h(float f) {                                        // round-to-nearest fp16 bits (positive normal range)
    _Float16 h = (_Float16) f;
    uint16_t b;
    std::memcpy(&b, &h, 2);
    return b;
}

struct Case {
    const char* name;
    int n_kv;          // cells in the context
    bool host;         // pools in registered host memory + identity table
    bool masked;       // ~1% of the selected blocks have page -1
};

double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
}  // namespace

int main(int argc, char** argv) {
    setenv("STRATA_ATTN_PRE75", "1", 0);                       // what best5/best6 run (keep an outside value)
    const strata::kernels::QsaShapes s = strata::kernels::qsa_real_shapes();
    std::mt19937 rng(argc > 1 ? std::atoi(argv[1]) : 7);
    const Case cases[] = {
        {"8K   device", 9256, false, false}, {"64K  device", 66600, false, false}, {"128K device", 131072, false, false},
        {"128K device masked", 131072, false, true}, {"64K  host", 66600, true, false}, {"128K host", 131072, true, false},
    };
    hipStream_t st;
    CK(hipStreamCreate(&st));
    const int64_t n_blocks = 131072 / PAGE + 2;
    const uint64_t rows = (uint64_t) n_blocks * NKV * PAGE;
    // pools: device (hipMalloc) and host (malloc + hipHostRegister Mapped|Portable, as the lazy KV copy)
    int8_t *kq_d, *kq_h; uint16_t *ks_d, *ks_h; uint8_t *v_d, *v_h;
    CK(hipMalloc(&kq_d, rows * ROW_K)); CK(hipMalloc(&ks_d, rows * ROW_S)); CK(hipMalloc(&v_d, rows * ROW_V));
    kq_h = (int8_t*) aligned_alloc(4096, (rows * ROW_K + 4095) / 4096 * 4096);
    ks_h = (uint16_t*) aligned_alloc(4096, (rows * ROW_S + 4095) / 4096 * 4096);
    v_h = (uint8_t*) aligned_alloc(4096, (rows * ROW_V + 4095) / 4096 * 4096);
    {
        std::vector<int8_t> kq(rows * ROW_K);
        std::vector<uint16_t> ks(rows * ROW_S / 2);
        std::vector<uint8_t> v(rows * ROW_V);
        std::uniform_int_distribution<int> code(-127, 127), byte(0, 255);
        std::uniform_real_distribution<float> scl(0.002f, 0.05f);
        for (auto& x : kq) x = (int8_t) code(rng);
        for (auto& x : ks) x = f2h(scl(rng));
        for (uint64_t r = 0; r < rows; ++r)
            for (int b = 0; b < HD / 32; ++b) {
                uint8_t* blk = v.data() + r * ROW_V + b * 18;
                const uint16_t d = f2h(scl(rng));
                std::memcpy(blk, &d, 2);
                for (int j = 0; j < 16; ++j) blk[2 + j] = (uint8_t) byte(rng);
            }
        CK(hipMemcpy(kq_d, kq.data(), kq.size(), hipMemcpyHostToDevice));
        CK(hipMemcpy(ks_d, ks.data(), ks.size() * 2, hipMemcpyHostToDevice));
        CK(hipMemcpy(v_d, v.data(), v.size(), hipMemcpyHostToDevice));
        std::memcpy(kq_h, kq.data(), kq.size()); std::memcpy(ks_h, ks.data(), ks.size() * 2);
        std::memcpy(v_h, v.data(), v.size());
    }
    CK(hipHostRegister(kq_h, (rows * ROW_K + 4095) / 4096 * 4096, hipHostRegisterMapped | hipHostRegisterPortable));
    CK(hipHostRegister(ks_h, (rows * ROW_S + 4095) / 4096 * 4096, hipHostRegisterMapped | hipHostRegisterPortable));
    CK(hipHostRegister(v_h, (rows * ROW_V + 4095) / 4096 * 4096, hipHostRegisterMapped | hipHostRegisterPortable));
    int8_t* kq_hd; uint16_t* ks_hd; uint8_t* v_hd;
    CK(hipHostGetDevicePointer((void**) &kq_hd, kq_h, 0)); CK(hipHostGetDevicePointer((void**) &ks_hd, ks_h, 0));
    CK(hipHostGetDevicePointer((void**) &v_hd, v_h, 0));
    // page tables: a random permutation (the slot pool), and the identity (the host copy)
    std::vector<int32_t> perm(n_blocks), ident(n_blocks);
    for (int64_t b = 0; b < n_blocks; ++b) perm[b] = ident[b] = (int32_t) b;
    std::shuffle(perm.begin(), perm.end(), rng);
    int32_t *pt_perm, *pt_ident, *pt_mask;
    CK(hipMalloc(&pt_perm, n_blocks * 4)); CK(hipMalloc(&pt_ident, n_blocks * 4)); CK(hipMalloc(&pt_mask, n_blocks * 4));
    CK(hipMemcpy(pt_perm, perm.data(), n_blocks * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(pt_ident, ident.data(), n_blocks * 4, hipMemcpyHostToDevice));
    {
        std::vector<int32_t> m = perm;
        std::uniform_int_distribution<int> pct(0, 99);
        for (auto& x : m) if (pct(rng) == 0) x = -1;            // ~1% of the blocks masked (KV-streaming overflow)
        CK(hipMemcpy(pt_mask, m.data(), n_blocks * 4, hipMemcpyHostToDevice));
    }
    // queries, selections, steps, scratch, outputs for up to 5 rows
    constexpr int MAXQ = 5;
    float *q, *scr_a, *scr_b, *out_a, *out_b; int32_t *ids, *steps;
    const long long stride = (long long) strata::kernels::qsa_decode_attn_scratch_floats(CAP, s);
    CK(hipMalloc(&q, MAXQ * NH * HD * 4)); CK(hipMalloc(&ids, MAXQ * CAP * 4)); CK(hipMalloc(&steps, MAXQ * 16));
    CK(hipMalloc(&scr_a, MAXQ * stride * 4)); CK(hipMalloc(&scr_b, MAXQ * stride * 4));
    CK(hipMalloc(&out_a, MAXQ * NH * HD * 4)); CK(hipMalloc(&out_b, MAXQ * NH * HD * 4));
    {
        std::vector<float> hq(MAXQ * NH * HD);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (auto& x : hq) x = nd(rng);
        CK(hipMemcpy(q, hq.data(), hq.size() * 4, hipMemcpyHostToDevice));
    }
    std::printf("case                  n_q  mismatched-words  max|diff|   engine-us  ps5-us\n");
    for (const Case& c : cases) {
        // selections: ascending unique cells; whole 4-cell blocks mostly, as the block top-k returns them; the rows
        // of a window overlap ~75% (consecutive positions select mostly the same blocks)
        std::vector<int32_t> hid(MAXQ * CAP), hst(MAXQ * 4);
        std::vector<int32_t> base_blocks;
        {
            std::vector<int32_t> all((c.n_kv + PAGE - 1) / PAGE);
            for (size_t i = 0; i < all.size(); ++i) all[i] = (int32_t) i;
            std::shuffle(all.begin(), all.end(), rng);
            base_blocks.assign(all.begin(), all.begin() + std::min<size_t>(all.size(), 2 * CAP / PAGE));
        }
        for (int r = 0; r < MAXQ; ++r) {
            const int width = std::min(CAP, c.n_kv);
            std::vector<int32_t> blocks;
            std::uniform_int_distribution<int> keep(0, 99);
            for (size_t i = 0; i < base_blocks.size() && (int) blocks.size() * PAGE < width + PAGE; ++i)
                if (i < (size_t) (CAP / PAGE) ? keep(rng) < 75 : keep(rng) < 25) blocks.push_back(base_blocks[i]);
            std::sort(blocks.begin(), blocks.end());
            std::vector<int32_t> cells;
            for (int32_t b : blocks) for (int k = 0; k < PAGE && (int) cells.size() < width; ++k)
                if ((int64_t) b * PAGE + k < c.n_kv) cells.push_back(b * PAGE + k);
            for (int i = 0; i < (int) cells.size(); ++i) hid[r * CAP + i] = cells[i];
            hst[r * 4 + 0] = c.n_kv - 1; hst[r * 4 + 1] = c.n_kv; hst[r * 4 + 2] = c.n_kv / PAGE;
            hst[r * 4 + 3] = (int32_t) cells.size();
        }
        CK(hipMemcpy(ids, hid.data(), hid.size() * 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(steps, hst.data(), hst.size() * 4, hipMemcpyHostToDevice));
        strata::kernels::QsaAttnPools pools;
        pools.page_table = c.host ? pt_ident : c.masked ? pt_mask : pt_perm;
        pools.k_q = c.host ? kq_hd : kq_d;
        pools.k_scale = c.host ? ks_hd : ks_d;
        pools.v_q4 = c.host ? v_hd : v_d;
        for (int nq = 1; nq <= MAXQ; ++nq) {
            CK(hipMemset(out_a, 0xff, MAXQ * NH * HD * 4)); CK(hipMemset(out_b, 0x7f, MAXQ * NH * HD * 4));
            strata::kernels::qsa_decode_attn_batch(q, pools, ids, steps, CAP, s, scr_a, out_a, nq, st);
            const bool ok = strata_ps5_qsa_attn(q, pools.page_table, pools.k_q, pools.k_scale, pools.v_q4, ids, steps,
                                                CAP, NKV, HD, NH, PAGE, scr_b, stride, out_b, nq, st);
            CK(hipStreamSynchronize(st));
            std::vector<float> a(nq * NH * HD), b(nq * NH * HD);
            CK(hipMemcpy(a.data(), out_a, a.size() * 4, hipMemcpyDeviceToHost));
            CK(hipMemcpy(b.data(), out_b, b.size() * 4, hipMemcpyDeviceToHost));
            long bad = 0; double md = 0;
            for (size_t i = 0; i < a.size(); ++i) {
                uint32_t x, y; std::memcpy(&x, &a[i], 4); std::memcpy(&y, &b[i], 4);
                if (x != y) { ++bad; md = std::max(md, (double) std::fabs(a[i] - b[i])); }
            }
            auto time_of = [&](bool ps5) {
                hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
                std::vector<double> runs;
                for (int k = 0; k < 7; ++k) {
                    CK(hipEventRecord(e0, st));
                    for (int i = 0; i < 50; ++i) {
                        if (ps5) strata_ps5_qsa_attn(q, pools.page_table, pools.k_q, pools.k_scale, pools.v_q4, ids,
                                                     steps, CAP, NKV, HD, NH, PAGE, scr_b, stride, out_b, nq, st);
                        else strata::kernels::qsa_decode_attn_batch(q, pools, ids, steps, CAP, s, scr_a, out_a, nq, st);
                    }
                    CK(hipEventRecord(e1, st)); CK(hipEventSynchronize(e1));
                    float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1));
                    runs.push_back(ms * 1000.0 / 50);
                }
                return median(runs);
            };
            const double te = time_of(false), tp = ok ? time_of(true) : -1;
            std::printf("%-20s  %d    %10ld        %.3g   %9.1f  %7.1f%s\n", c.name, nq, ok ? bad : -1L, md, te, tp,
                        ok ? "" : "  (ps5 declined)");
        }
    }
    std::printf("verdict: parity PASS needs 0 mismatched words in every row above (the masked case included)\n");
    return 0;
}
