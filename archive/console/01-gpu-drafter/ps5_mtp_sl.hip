// ps5_mtp_sl.hip - STRATA_PS5_MTP_SL (round-2 spec 01, 11 Nov 2026; PS5 gfx1013): the MTP drafter's head over a
// token shortlist, read IN PLACE from the main model's Q6_K head (no copy of any row), and the two small kernels that
// keep the shortlist's id map (MtpDrafter::dvocab_) and its inverse (MtpDrafter::dinv_) current.
//
// Entry points (plain C++ declarations at global scope in mtp.cpp, namespace ps5sl):
//   bool head_gather(int ggml_type, const void* w, long long row_bytes, const int32_t* ids, int n, const float* x,
//                    int n_in, float* y, void* stream);
//       y[r] = dot(W[ids[r]], x) for r in [0, n); ids[r] < 0 (an empty context slot) -> y[r] = -inf.
//       W: Q6_K rows of `row_bytes` bytes (the main head, 248,320 rows), x: FP32 [n_in] (MtpDrafter::sample_),
//       y: FP32 [n] (MtpDrafter::head_logits_). Returns false (nothing launched) unless type 14 (Q6_K),
//       n_in 2560 and row_bytes 2100 - the caller then reports an error (it never silently uses another path).
//   bool map_scatter(const int32_t* map, int32_t* inv, int base, int from, int to, void* stream);
//       inv[map[base + s]] = base + s for s in [from, to)   (inv may be null: an argmax-only drafter has none)
//   bool map_clear(int32_t* map, int32_t* inv, int base, int from, int to, void* stream);
//       inv[map[base + s]] = -1, map[base + s] = -1 for s in [from, to)
//
// The GEMV ("row per quad", the layout of ps5_dense_mmv.hip v3/v4, which this file must NOT include: that file
// defines non-template kernels, and a second copy in another object would not link):
//   * 4 lanes own one output row; lane q owns 64 of the 256 weights of every super-block: half h = q >> 1 and the
//     16-wide column block a = q & 1 of each of the four 32-weight sub-rows s (ggml dequantize_row_q6_K: weight
//     128h + 32s + l, l in [16a, 16a + 16), scale index 8h + a + 2s);
//   * a wave owns 8 rows, a block of 256 threads 64 rows; each row is read once, 2,100 bytes, wherever ids puts it;
//   * x stays FP32 in LDS (10 KB); products and sums are FP32 and the 16-weight scale is applied once per group.
//     No FP16 rounding of x (ps5_dense_mmv rounds x to FP16): the logits are a little closer to the exact product
//     than the full head's dense_entry path. Drafts only: the verify window decides every emitted token.
//   * the next super-block's bytes are loaded while the current one is computed (two register sets);
//   * deterministic: no atomics, a fixed order (per lane over super-blocks, then xor 1, xor 2).
// Unaligned 16-byte loads (rows are 2,100 bytes, super-blocks 210) are fine on gfx1013 (ps5_dense_mmv.hip, checked
// by probe_isa.hip); this file loads exactly as quad::Q6K::load does.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cstdint>

namespace ps5sl {
namespace {
constexpr int kThreads = 256;      // 8 waves of 32 (HIP builds gfx10 for wave32)
constexpr int kRows = 64;          // rows per block: 8 waves x 8 rows (a quad per row)
constexpr int kNin = 2560;         // n_embd
constexpr int kSb = kNin / 256;    // 10 Q6_K super-blocks per row
constexpr int kBytes = 210;        // sizeof(block_q6_K)

struct Q6R {
    uint4 a, b, h;   // ql[64h + 16a ..], ql[64h + 32 + 16a ..], qh[32h + 16a ..]
    uint2 sc;        // scales[8h .. 8h + 7]
    uint32_t d;      // the super-block scale (FP16 bits)
};

__device__ __forceinline__ Q6R load_q6(const uint8_t* __restrict__ sb, int q) {
    const int h = q >> 1, a = q & 1;
    Q6R r;
    r.a = *reinterpret_cast<const uint4*>(sb + 64 * h + 16 * a);
    r.b = *reinterpret_cast<const uint4*>(sb + 64 * h + 32 + 16 * a);
    r.h = *reinterpret_cast<const uint4*>(sb + 128 + 32 * h + 16 * a);
    r.sc = *reinterpret_cast<const uint2*>(sb + 192 + 8 * h);
    r.d = *reinterpret_cast<const unsigned short*>(sb + 208);
    return r;
}

// This lane's 64 products of one super-block against x (xs points at the super-block's 256 values in LDS).
__device__ __forceinline__ float q6_dot(const Q6R& r, int q, const float* __restrict__ xs) {
    const int h = q >> 1, a = q & 1;
    const float d = __half2float(__ushort_as_half((unsigned short) r.d));
    const uint32_t A[4] = {r.a.x, r.a.y, r.a.z, r.a.w}, B[4] = {r.b.x, r.b.y, r.b.z, r.b.w},
                   H[4] = {r.h.x, r.h.y, r.h.z, r.h.w};
    float res = 0.0f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        float acc = 0.0f;
        const float* xb = xs + 128 * h + 32 * s + 16 * a;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t v;   // four 6-bit codes (bytes 0..63), ggml's q1..q4 for l = 16a + 4j .. 16a + 4j + 3
            if (s == 0) v = (A[j] & 0x0F0F0F0Fu) | ((H[j] << 4) & 0x30303030u);
            else if (s == 1) v = (B[j] & 0x0F0F0F0Fu) | ((H[j] << 2) & 0x30303030u);
            else if (s == 2) v = ((A[j] >> 4) & 0x0F0F0F0Fu) | (H[j] & 0x30303030u);
            else v = ((B[j] >> 4) & 0x0F0F0F0Fu) | ((H[j] >> 2) & 0x30303030u);
            const float4 x4 = *reinterpret_cast<const float4*>(xb + 4 * j);
            acc = fmaf((float) ((int) (v & 0xFFu) - 32), x4.x, acc);
            acc = fmaf((float) ((int) ((v >> 8) & 0xFFu) - 32), x4.y, acc);
            acc = fmaf((float) ((int) ((v >> 16) & 0xFFu) - 32), x4.z, acc);
            acc = fmaf((float) ((int) (v >> 24) - 32), x4.w, acc);
        }
        const int bi = a + 2 * s;   // scales[8h + a + 2s]: byte bi of the 8 loaded
        const uint32_t sw = bi < 4 ? r.sc.x : r.sc.y;
        res = fmaf(d * (float) (int) (int8_t) (sw >> (8 * (bi & 3))), acc, res);
    }
    return res;
}

__global__ void __launch_bounds__(kThreads) head_gather_q6k(const uint8_t* __restrict__ W, long long row_bytes,
                                                           const int32_t* __restrict__ ids, int n,
                                                           const float* __restrict__ x, float* __restrict__ y) {
    __shared__ __align__(16) float xs[kNin];
    for (int i = threadIdx.x; i < kNin / 4; i += kThreads)
        reinterpret_cast<float4*>(xs)[i] = reinterpret_cast<const float4*>(x)[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, q = lane & 3;
    const int r = blockIdx.x * kRows + wave * 8 + (lane >> 2);
    const int id = r < n ? ids[r] : -1;   // the same in the four lanes of a quad
    float acc = 0.0f;
    if (id >= 0) {
        const uint8_t* row = W + (size_t) id * (size_t) row_bytes;
        Q6R cur = load_q6(row, q);
#pragma unroll 1
        for (int sb = 0; sb < kSb; ++sb) {
            Q6R nxt = cur;
            if (sb + 1 < kSb) nxt = load_q6(row + (size_t) (sb + 1) * kBytes, q);
            acc += q6_dot(cur, q, xs + 256 * sb);
            cur = nxt;
        }
    }
    acc += __shfl_xor(acc, 1);
    acc += __shfl_xor(acc, 2);
    if (q == 0 && r < n) y[r] = id >= 0 ? acc : __uint_as_float(0xff800000u);   // -inf: never picked by the sampler
}

__global__ void scatter_kernel(const int32_t* __restrict__ map, int32_t* __restrict__ inv, int base, int from, int to) {
    const int s = from + (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (s >= to) return;
    const int id = map[base + s];
    if (id >= 0 && inv != nullptr) inv[id] = base + s;
}

__global__ void clear_kernel(int32_t* __restrict__ map, int32_t* __restrict__ inv, int base, int from, int to) {
    const int s = from + (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (s >= to) return;
    const int id = map[base + s];
    if (id >= 0 && inv != nullptr) inv[id] = -1;
    map[base + s] = -1;
}
}  // namespace

bool head_gather(int ggml_type, const void* w, long long row_bytes, const int32_t* ids, int n, const float* x, int n_in,
                 float* y, void* stream) {
    if (ggml_type != 14 || n_in != kNin || row_bytes != (long long) kSb * kBytes || n <= 0 || w == nullptr ||
        ids == nullptr || x == nullptr || y == nullptr)
        return false;
    hipLaunchKernelGGL(head_gather_q6k, dim3((unsigned) ((n + kRows - 1) / kRows)), dim3(kThreads), 0,
                       (hipStream_t) stream, (const uint8_t*) w, row_bytes, ids, n, x, y);
    return hipGetLastError() == hipSuccess;
}

bool map_scatter(const int32_t* map, int32_t* inv, int base, int from, int to, void* stream) {
    if (to <= from) return true;
    hipLaunchKernelGGL(scatter_kernel, dim3((unsigned) ((to - from + 255) / 256)), dim3(256), 0, (hipStream_t) stream,
                       map, inv, base, from, to);
    return hipGetLastError() == hipSuccess;
}

bool map_clear(int32_t* map, int32_t* inv, int base, int from, int to, void* stream) {
    if (to <= from) return true;
    hipLaunchKernelGGL(clear_kernel, dim3((unsigned) ((to - from + 255) / 256)), dim3(256), 0, (hipStream_t) stream,
                       map, inv, base, from, to);
    return hipGetLastError() == hipSuccess;
}
}  // namespace ps5sl
