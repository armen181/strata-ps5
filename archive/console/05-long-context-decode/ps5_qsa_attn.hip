// ps5_qsa_attn.hip - round-2 spec 05 (11 Nov 2026), opt-in STRATA_PS5_QSA_ATTN=1 (verify.cpp, patch `qsa-attn`).
//
// The QSA decode attention of one verify window (n_q <= 16 rows, each with its own selection of <= cap cells), for the
// K8V4 KV of `--kv k8v4`: K = int8 codes + one fp16 scale per 64 values, V = rotated Q4_0 (block_q4_0: fp16 d, 16 bytes
// of nibbles; element j in the low nibble of qs[j], j + 16 in the high one). Reads go through the page table, so the
// same kernel serves the VRAM slot pool (KV streaming) and the pinned host copy (STRATA_PS5_KV_DIRECT, identity table).
//
// BIT-IDENTICAL BY CONSTRUCTION to what the engine runs today on gfx1013 with STRATA_ATTN_PRE75=1
// (ffa80d7:src/kernels/cuda/qsa_decode_attn.cu: attn_chunk_kernel_pre75<3, 8, true> then attn_merge_kernel or
// attn_merge_v2_kernel, which give the same bits):
//   * the same chunks of CHUNK = 64 selected cells, so the same partial maxima, sums and accumulators;
//   * the same score of a cell: lane l holds dims 8l..8l+7, the same 8-term expression per head, the same reduce12
//     butterfly (DPP), times the same scale 1/16; a masked cell (page < 0) gets -FLT_MAX and weight 0;
//   * the same chunk max and exp-sum: warp_max / warp_sum over lanes (cell lane, cell lane + 32), the same __expf;
//   * the same value fold: thread t owns dim t for the 12 heads, cells ascending, fmaf(w, v, acc), masked cells
//     skipped; v = (float) nibble * d exactly as load_v1<3>;
//   * the same merge: M = fmaxf over the chunks in order, then L and acc with fmaf in chunk order, chunks whose m is
//     -FLT_MAX skipped, out = L > 0 ? acc / L : 0.
// What changes (speed only):
//   1. The chunk's V rows (64 x 144 B for one KV head) are staged into LDS with 16-byte loads; the old value loop
//      issued two dependent global loads (scale, byte) per cell and thread.
//   2. NC = 2 cells per score step instead of 8 (149 -> 135 VGPRs with clang 22; still one 8-wave CTA per CU at
//      7 waves/SIMD, as today). PS5_ATTN_NC=4 or 8 at compile time for the microbenchmark.
//   3. The merge runs in the same launch: the last CTA of a (row, KV head) to finish (an atomic ticket, reset by that
//      CTA) merges the chunks while they are in L2. One launch a layer instead of two.
// The parity harness attn_parity.hip compares the output with a verbatim copy of the engine's two kernels bit for bit.
//
// Build (the q38_variant_build.py extra object of patch `qsa-attn`):
//   /opt/rocm/bin/amdclang++ -O3 -std=c++20 --offload-arch=gfx1013 -fPIC -D__HIP_PLATFORM_AMD__=1 -x hip -c \
//       ps5_qsa_attn.hip -o ps5-qsa-attn.o
// Entry point (C linkage, declared at global scope in verify.cpp):
//   bool strata_ps5_qsa_attn(...)   - false: nothing launched (geometry, alignment or size not covered); the caller
//                                     runs qsa_decode_attn_batch as before.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace ps5attn {

constexpr int HD = 256;              // head_dim
constexpr int G = 12;                // query heads per KV head (24 / 2)
constexpr int CHUNK = 64;            // cells per CTA: MUST stay 64 (the engine's chunk) for the same partials
constexpr int THREADS = 256;         // thread t owns dim t in the value fold (as the engine's kernel)
constexpr int WARPS = THREADS / 32;  // gfx1013 runs wave32
constexpr int KV_Q8_GROUP = 64;      // kv_q8.hpp
constexpr int QK4 = 32;              // kv_q4.hpp QK4_0
constexpr int Q4_BLOCK = 18;         // sizeof(block_q4_0): uint16 d + 16 bytes
constexpr int V_ROW = HD / QK4 * Q4_BLOCK;   // 144 bytes of V per cell and KV head
constexpr int STEP_COUNT = 4, STEP_WIDTH = 3;   // qsa.hpp kStepCount, kStepWidth
constexpr int MAX_ROWS = 16;         // STRATA_VERIFY_MAX_T
constexpr int MAX_CHUNKS = 48;       // cap <= 3072 cells (the engine's cap is 2,051: 33 chunks)
#ifndef PS5_ATTN_NC
#define PS5_ATTN_NC 2
#endif
#ifndef PS5_ATTN_QLDS                // 1: a compiler barrier at every score step (q slices re-read from LDS); the same
#define PS5_ATTN_QLDS 0              // values. A tuning knob for the microbenchmark: no VGPR change with clang 22.
#endif
constexpr int NC = PS5_ATTN_NC;      // cells per score step (the engine's HIP kernel: 8; a cell's score is the same
                                     // for any NC). The microbenchmark picks the fastest (build_bench.sh)

// per (row, KV head): how many chunk CTAs have finished; the last one merges and puts it back to 0
__device__ int g_ticket[MAX_ROWS * 2];

// ---- the engine's lane exchanges (qsa_decode_attn.cu shfl_x<true, M>): DPP row_xmask inside a 16-lane row,
// v_permlanex16 across the two rows. The same value moves as with __shfl_xor, so every sum is the same bit for bit.
template <int M> __device__ __forceinline__ float shfl_x(float v) {
    const int x = __float_as_int(v);
    if constexpr (M == 16) return __int_as_float(__builtin_amdgcn_permlanex16(x, x, 0x76543210, 0xfedcba98, false, false));
    else return __int_as_float(__builtin_amdgcn_mov_dpp(x, 0x160 | M, 0xF, 0xF, false));   // row_xmask:M
}
__device__ __forceinline__ float warp_sum_x(float v) {
    v += shfl_x<16>(v); v += shfl_x<8>(v); v += shfl_x<4>(v); v += shfl_x<2>(v); v += shfl_x<1>(v);
    return v;
}
__device__ __forceinline__ float warp_max_x(float v) {
    v = fmaxf(v, shfl_x<16>(v)); v = fmaxf(v, shfl_x<8>(v)); v = fmaxf(v, shfl_x<4>(v));
    v = fmaxf(v, shfl_x<2>(v)); v = fmaxf(v, shfl_x<1>(v));
    return v;
}
// reduce12<DPP=true> of the engine: the 12 heads' lane sums reduce-scattered with warp_sum's pairing order
__device__ __forceinline__ float reduce12(const float (&part)[16], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        r8[i] = (hi ? part[i + 8] : part[i]) + shfl_x<16>(hi ? part[i] : part[i + 8]);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + shfl_x<8>(hi ? r8[i] : r8[i + 4]);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + shfl_x<4>(hi ? r4[i] : r4[i + 2]);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + shfl_x<2>(hi2 ? r2[0] : r2[1]);
    return r1 + shfl_x<1>(r1);
}
__device__ __forceinline__ int head_of_lane(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}

// load8_q8 of the engine (K side): 8 codes of row `row` from dim d0, times the fp16 scale of their 64-value group
__device__ __forceinline__ void load8_k(const int8_t* __restrict__ k_q, const uint16_t* __restrict__ k_scale,
                                        long long row, int d0, float* out) {
    const int8_t* codes = k_q + row * HD + d0;
    const uint16_t sbits = k_scale[row * (HD / KV_Q8_GROUP) + d0 / KV_Q8_GROUP];
    const float sc = __half2float(__ushort_as_half(sbits));
    const uint2 raw = *reinterpret_cast<const uint2*>(codes);
    const int8_t* c = reinterpret_cast<const int8_t*>(&raw);
#pragma unroll
    for (int j = 0; j < 8; ++j) out[j] = (float) c[j] * sc;
}

struct Pools {                       // one layer's K8V4 pools (VRAM slots or the identity-layout host copy)
    const int32_t* page_table;       // block -> page (slot), or -1: the cell is masked (KV-streaming overflow)
    const int8_t* k_q;               // [page][kv_head][page_size][HD]
    const uint16_t* k_scale;         // [page][kv_head][page_size][HD / 64]
    const uint8_t* v_q4;             // [page][kv_head][page_size][144]
};

__global__ void __launch_bounds__(THREADS) attn_kernel(const float* __restrict__ q, Pools p,
                                                          const int32_t* __restrict__ ids,
                                                          const int32_t* __restrict__ steps, int n_kv_heads,
                                                          int page_size, float scale, float* __restrict__ scratch,
                                                          long long scratch_stride, float* __restrict__ attn,
                                                          int n_chunks, int cap) {
    const int row = blockIdx.z, chunk = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) row * (size_t) n_head * HD;
    ids += (size_t) row * (size_t) cap;
    const int32_t* step = steps + (size_t) row * STEP_COUNT;
    float* part_acc = scratch + (size_t) row * (size_t) scratch_stride;          // the engine's scratch layout
    float* part_m = part_acc + (size_t) n_chunks * n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * n_head;

    __shared__ __align__(16) float sq[G][HD];               // 12 KB: this KV head's 12 query heads; later spt / merge
    __shared__ float sp[G][CHUNK];                          // 3 KB: scores
    __shared__ long long srow[CHUNK];                       // pool row of each cell, -1 = masked
    __shared__ __align__(16) uint8_t sv[CHUNK * V_ROW];     // 9 KB: the chunk's V rows of this KV head
    __shared__ int s_last;
    float (*const spt)[G] = reinterpret_cast<float (*)[G]>(&sq[0][0]);   // probabilities, cell-major (as the engine)

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int n_ids = __ldg(step + STEP_WIDTH);
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;

    if (n_here <= 0) {                                      // past this row's width: an empty partial (as the engine)
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
    } else {
        for (int i = t; i < G * HD; i += THREADS) sq[i / HD][i % HD] = q[(size_t) (kvh * G) * HD + i];
        if (t < CHUNK) {
            long long r = -1;
            if (t < n_here) {
                const int cell = ids[c0 + t];
                const long long page = (long long) p.page_table[cell / page_size];
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            srow[t] = r;
        }
        __syncthreads();
        // stage V: 9 x 16 B per cell, coalesced; a masked or absent cell is never read later
        for (int i = t; i < n_here * (V_ROW / 16); i += THREADS) {
            const int c = i / (V_ROW / 16), part = i % (V_ROW / 16);
            const long long r = srow[c];
            if (r >= 0)
                reinterpret_cast<uint4*>(sv + c * V_ROW)[part] =
                    reinterpret_cast<const uint4*>(p.v_q4 + r * V_ROW)[part];
        }
        // ---- scores (the engine's score phase, NC cells a step; each cell's arithmetic is unchanged)
        const int hd = head_of_lane(lane);
        for (int i = 0; i < CHUNK / WARPS; i += NC) {
#if PS5_ATTN_QLDS
            asm volatile("" ::: "memory");   // keep the q slices in LDS (no hoisting: fewer VGPRs, the same values)
#endif
            int cc[NC];
            bool all_ok = true;
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                cc[j] = warp + WARPS * (i + j);
                all_ok = all_ok && cc[j] < n_here && srow[cc[j]] >= 0;
            }
            if (all_ok) {
                float kk[NC][8];
#pragma unroll
                for (int j = 0; j < NC; ++j) load8_k(p.k_q, p.k_scale, srow[cc[j]], lane * 8, kk[j]);
                float pp[NC][16];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
#pragma unroll
                    for (int j = 0; j < NC; ++j)
                        pp[j][h] = kk[j][0] * qa.x + kk[j][1] * qa.y + kk[j][2] * qa.z + kk[j][3] * qa.w +
                                   kk[j][4] * qb.x + kk[j][5] * qb.y + kk[j][6] * qb.z + kk[j][7] * qb.w;
                }
#pragma unroll
                for (int j = 0; j < NC; ++j) {
#pragma unroll
                    for (int h = G; h < 16; ++h) pp[j][h] = 0.0f;
                    const float sj = reduce12(pp[j], lane);
                    if ((lane & 1) == 0 && hd < G) sp[hd][cc[j]] = sj * scale;
                }
            } else {
                for (int k = 0; k < NC; ++k) {   // a masked or out-of-range cell in the group: one cell at a time
                    const int c = cc[k];
                    if (c >= n_here || srow[c] < 0) {
                        if (lane < G) sp[lane][c] = -FLT_MAX;
                        continue;
                    }
                    float k8[8];
                    load8_k(p.k_q, p.k_scale, srow[c], lane * 8, k8);
                    float part[16];
#pragma unroll
                    for (int h = 0; h < G; ++h) {
                        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
                        part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                                  k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                    }
#pragma unroll
                    for (int h = G; h < 16; ++h) part[h] = 0.0f;
                    const float s = reduce12(part, lane);
                    if ((lane & 1) == 0 && hd < G) sp[hd][c] = s * scale;
                }
            }
        }
        __syncthreads();
        // ---- chunk max and exp-sum per head (warp w: heads w, w + 8), probabilities cell-major into spt (= sq)
        for (int h = warp; h < G; h += WARPS) {
            const float a = sp[h][lane], b = sp[h][lane + 32];
            const float m = warp_max_x(fmaxf(a, b));
            const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
            const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
            spt[lane][h] = ea;
            spt[lane + 32][h] = eb;
            const float l = warp_sum_x(ea + eb);
            if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
        }
        __syncthreads();
        // ---- values: thread t owns dim t for all 12 heads; V from LDS; cells ascending; masked cells skipped
        float acc[G];
#pragma unroll
        for (int h = 0; h < G; ++h) acc[h] = 0.0f;
        const int vb = t / QK4, rem = t % QK4, vj = rem < 16 ? rem : rem - 16;
        for (int c = 0; c < n_here; ++c) {
            if (srow[c] < 0) continue;
            const uint8_t* blk = sv + c * V_ROW + vb * Q4_BLOCK;
            const float dd = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(blk)));
            const uint8_t byte = blk[2 + vj];
            const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
            const float v = (float) nibble * dd;
            const float4* w4 = reinterpret_cast<const float4*>(spt[c]);
            const float4 w0 = w4[0], w1 = w4[1], w2 = w4[2];
            acc[0] = fmaf(w0.x, v, acc[0]);  acc[1] = fmaf(w0.y, v, acc[1]);
            acc[2] = fmaf(w0.z, v, acc[2]);  acc[3] = fmaf(w0.w, v, acc[3]);
            acc[4] = fmaf(w1.x, v, acc[4]);  acc[5] = fmaf(w1.y, v, acc[5]);
            acc[6] = fmaf(w1.z, v, acc[6]);  acc[7] = fmaf(w1.w, v, acc[7]);
            acc[8] = fmaf(w2.x, v, acc[8]);  acc[9] = fmaf(w2.y, v, acc[9]);
            acc[10] = fmaf(w2.z, v, acc[10]); acc[11] = fmaf(w2.w, v, acc[11]);
        }
#pragma unroll
        for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
    }
    // ---- the last CTA of this (row, KV head) merges all its chunks (attn_merge_kernel's arithmetic)
    __threadfence();                                         // release: this CTA's partials before the ticket
    __syncthreads();
    if (t == 0) s_last = atomicAdd(&g_ticket[row * 2 + kvh], 1) == n_chunks - 1;
    __syncthreads();
    if (!s_last) return;
    __threadfence();                                         // acquire: the other CTAs' partials
    float* s_m = &sq[0][0];                                  // [G][MAX_CHUNKS] chunk maxima
    float* s_l = s_m + G * MAX_CHUNKS;                       // [G][MAX_CHUNKS] chunk exp-sums
    float* s_w = s_l + G * MAX_CHUNKS;                       // [G][MAX_CHUNKS] exp(m - M); -1 marks a skipped chunk
    float* s_L = s_w + G * MAX_CHUNKS;                       // [G]
    __syncthreads();                                         // sq/spt are dead in this CTA too
    for (int i = t; i < G * n_chunks; i += THREADS) {        // every chunk's m and l of this KV head, into LDS
        const int hl = i / n_chunks, c = i % n_chunks;
        s_m[hl * MAX_CHUNKS + c] = part_m[(kvh * n_chunks + c) * G + hl];
        s_l[hl * MAX_CHUNKS + c] = part_l[(kvh * n_chunks + c) * G + hl];
    }
    __syncthreads();
    if (t < G) {                                             // per head, in chunk order: M, then w and L (fmaf order kept)
        const int hl = t;
        float M = -FLT_MAX;
        for (int c = 0; c < n_chunks; ++c) M = fmaxf(M, s_m[hl * MAX_CHUNKS + c]);
        float L = 0.0f;
        for (int c = 0; c < n_chunks; ++c) {
            const float m = s_m[hl * MAX_CHUNKS + c];
            if (m == -FLT_MAX) { s_w[hl * MAX_CHUNKS + c] = -1.0f; continue; }   // attn_merge_kernel's `continue`
            const float w = __expf(m - M);
            s_w[hl * MAX_CHUNKS + c] = w;
            L = fmaf(s_l[hl * MAX_CHUNKS + c], w, L);
        }
        s_L[hl] = L;
    }
    __syncthreads();
    // thread t: dim t of the 12 heads. The partials of MERGE_U chunks are loaded before any is used (no load waits
    // behind a branch); they are folded in chunk order, a skipped chunk's value (possibly never written) unused.
    constexpr int MERGE_U = 12;
    const int d = t;
    float* out = attn + ((size_t) row * n_head + (size_t) kvh * G) * HD;
    for (int hl = 0; hl < G; ++hl) {
        const float* pa = part_acc + ((size_t) kvh * n_chunks * G + hl) * HD + d;   // chunk c at + c * G * HD
        float acc = 0.0f;
        for (int c0 = 0; c0 < n_chunks; c0 += MERGE_U) {
            float aa[MERGE_U];
#pragma unroll
            for (int u = 0; u < MERGE_U; ++u) aa[u] = c0 + u < n_chunks ? pa[(size_t) (c0 + u) * G * HD] : 0.0f;
#pragma unroll
            for (int u = 0; u < MERGE_U; ++u) {
                const int c = c0 + u;
                if (c < n_chunks) {
                    const float w = s_w[hl * MAX_CHUNKS + c];
                    if (w >= 0.0f) acc = fmaf(aa[u], w, acc);
                }
            }
        }
        const float L = s_L[hl];
        out[(size_t) hl * HD + d] = L > 0.0f ? acc / L : 0.0f;
    }
    if (t == 0) g_ticket[row * 2 + kvh] = 0;                 // ready for the next launch (stream order)
}

}  // namespace ps5attn

// ---- entry point: the window's attention; false = declined (nothing launched), the caller runs the engine's path.
// scratch / scratch_stride: the verifier's attn_scratch_ and attn_scratch_floats_ (the engine's per-row layout:
// part_acc [n_chunks][n_head][HD], part_m [n_chunks][n_head], part_l [n_chunks][n_head]; stride >= that).
extern "C" bool strata_ps5_qsa_attn(const float* q, const int32_t* page_table, const int8_t* k_q,
                                    const uint16_t* k_scale, const uint8_t* v_q4, const int32_t* ids,
                                    const int32_t* steps, int cap, int n_kv_heads, int head_dim, int n_head,
                                    int page_size, float* scratch, long long scratch_stride, float* attn, int n_q,
                                    void* stream) {
    using namespace ps5attn;
    static int said = 0;
    if (head_dim != HD || n_head != G * n_kv_heads || n_kv_heads != 2 || n_q <= 0 || n_q > MAX_ROWS || cap <= 0 ||
        page_size <= 0 || !q || !page_table || !k_q || !k_scale || !v_q4 || !ids || !steps || !scratch || !attn)
        return false;
    const int n_chunks = (cap + CHUNK - 1) / CHUNK;
    if (n_chunks > MAX_CHUNKS) return false;
    const long long need = (long long) n_chunks * n_head * (HD + 2);
    if (scratch_stride < need) return false;
    if (((uintptr_t) v_q4 & 15) != 0 || ((uintptr_t) k_q & 7) != 0 || ((uintptr_t) q & 15) != 0) return false;
    if (!said) {
        said = 1;
        std::fprintf(stderr, "strata ps5: STRATA_PS5_QSA_ATTN=1: QSA window attention in one launch (V staged in LDS, "
                             "merge by the last chunk; bit-identical to the PRE75 chunk + merge kernels), %d chunks of %d "
                             "cells\n", n_chunks, CHUNK);
    }
    Pools p{page_table, k_q, k_scale, v_q4};
    const dim3 grid((unsigned) n_chunks, (unsigned) n_kv_heads, (unsigned) n_q);
    const float scale = 1.0f / sqrtf((float) HD);
    hipLaunchKernelGGL(attn_kernel, grid, dim3(THREADS), 0, (hipStream_t) stream, q, p, ids, steps, n_kv_heads,
                       page_size, scale, scratch, scratch_stride, attn, n_chunks, cap);
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        std::fprintf(stderr, "strata ps5: qsa attention launch failed: %s\n", hipGetErrorString(e));
        std::exit(1);
    }
    return true;
}
