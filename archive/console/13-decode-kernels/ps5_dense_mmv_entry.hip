// ps5_dense_mmv_entry.hip - the engine's entry to ps5_dense_mmv.hip: one object for libstrata_engine.a.
//
// verify.cpp / mtp.cpp are compiled by the host compiler, so they see only these two plain C++ declarations:
//   namespace ps5mmv { bool dense_entry_init(); bool dense_entry(int, const void*, const float*, int, float*, int,
//                                                                 int, int, int, void*); }
// dense_entry_init() allocates the K-split workspace (4 MiB + 1 KiB of device memory) once, outside graph capture
// (Verifier::init). dense_entry() returns false without launching anything when the type, shape or row count is
// not handled, or when the workspace is missing: the caller then makes its q8_1 image and runs native_mmvq.
// A workspace serves one stream at a time (its tile counters are not per call): dense_entry's is used by the window's
// compute stream only (the head and the MTP head, n_out > 8192, never touch it: K split 1), and the shared expert,
// which can run on the forked stream (STRATA_SH_STREAM=1), has its own (shexp_entry_init, 1 MiB + 1 KiB).
#include "ps5_dense_mmv.hip"

#include <cstdio>

namespace ps5mmv {
namespace {
float* g_part = nullptr;
unsigned* g_cnt = nullptr;
float* g_part_sh = nullptr;   // the shared expert's workspace
unsigned* g_cnt_sh = nullptr;
constexpr size_t kShPart = (size_t) 8 * 8 * 4096;   // floats: dense()'s K split for n_ff <= 8192 rows at T <= 8

bool alloc_ws(size_t n_part, float*& part_out, unsigned*& cnt_out) {
    float* part = nullptr;
    unsigned* cnt = nullptr;
    if (hipMalloc(&part, n_part * sizeof(float)) != hipSuccess) { (void) hipGetLastError(); return false; }
    if (hipMalloc(&cnt, 256 * sizeof(unsigned)) != hipSuccess || hipMemset(cnt, 0, 256 * sizeof(unsigned)) != hipSuccess ||
        hipDeviceSynchronize() != hipSuccess) {
        (void) hipGetLastError();
        (void) hipFree(part);
        if (cnt != nullptr) (void) hipFree(cnt);
        return false;
    }
    part_out = part;
    cnt_out = cnt;
    return true;
}
}  // namespace

bool dense_entry_init() {
    if (g_part != nullptr) return true;
    if (!alloc_ws((size_t) 8 * 8 * 16384, g_part, g_cnt)) return false;
    std::fprintf(stderr, "strata ps5: STRATA_PS5_DENSE_MMV=1: Q6_K/Q5_K/Q4_K/IQ4_XS decode projections and the head read "
                         "FP32 activations (FP16 x, FP32 accumulation); 4 MiB of K-split workspace\n");
    return true;
}

bool dense_entry(int ggml_type, const void* w, const float* x, int ldx, float* y, int ldy, int n_in, int n_out, int T,
                 void* stream) {
    if (g_part == nullptr || w == nullptr || x == nullptr || y == nullptr) return false;
    const bool ok = dense(ggml_type, w, x, ldx, y, ldy, n_in, n_out, T, g_part, g_cnt, (hipStream_t) stream);
    if (ok && hipGetLastError() != hipSuccess) return false;   // a launch error: the caller's path runs instead
    return ok;
}

// STRATA_PS5_SHEXP_MMV=1: the whole shared expert (gate and up through dense(), then SwiGLU + scalar gate + down in one
// kernel). gate_out / up_out: T x n_ff scratch. Its own workspace (shexp_entry_init, outside graph capture), so it may
// run on another stream than dense_entry's calls.
bool shexp_entry_init() {
    if (g_part_sh != nullptr) return true;
    if (!alloc_ws(kShPart, g_part_sh, g_cnt_sh)) return false;
    std::fprintf(stderr, "strata ps5: STRATA_PS5_SHEXP_MMV=1: the shared expert in 3 kernels (FP16 x and h, FP32 sums); "
                         "1 MiB of workspace\n");
    return true;
}

bool shexp_entry(int T, const float* x, int ldx, int gate_type, const void* gate_w, int up_type, const void* up_w,
                 int down_type, const void* down_w, const uint16_t* w_gi, float* gate_out, float* up_out, float* out,
                 int ldo, int n_embd, int n_ff, void* stream) {
    if (g_part_sh == nullptr || x == nullptr || out == nullptr || gate_out == nullptr || up_out == nullptr) return false;
    if (T < 1 || T > 8 || (size_t) 4 * 8 * n_ff > kShPart) return false;   // (dense()'s largest K split of an n_ff-row GEMV)
    const bool ok = shexp(T, x, ldx, gate_type, gate_w, up_type, up_w, down_type, down_w, w_gi, gate_out, up_out, out, ldo,
                          n_embd, n_ff, g_part_sh, g_cnt_sh, (hipStream_t) stream);
    if (ok && hipGetLastError() != hipSuccess) return false;
    return ok;
}

// STRATA_PS5_EXPERT_DOWN=1: the routed experts' SwiGLU + IQ4_NL down after the engine's gate/up phase. No workspace.
bool expert_down_entry(int d_type, int n_embd, int n_ff, long long down_off, int d_row, const unsigned long long* grp_ptr,
                       const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, const float* gate,
                       const float* up, float* out, long long cap_groups, long long grid_groups, void* stream) {
    const bool ok = expert_down(d_type, n_embd, n_ff, down_off, d_row, grp_ptr, grp_start, n_groups, ent_dst, gate, up, out,
                                cap_groups, grid_groups, (hipStream_t) stream);
    if (ok && hipGetLastError() != hipSuccess) return false;
    return ok;
}
}  // namespace ps5mmv
