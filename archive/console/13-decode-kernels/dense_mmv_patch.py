"""dense-mmv: STRATA_PS5_DENSE_MMV=1, the decode GEMVs of ps5_dense_mmv.hip in the verify window and the MTP head.

For q38_variant_build.py (10 Nov 2026). Copy this folder next to q38_variant_build.py as 13-decode-kernels/ and add
    from importlib import util as _u
    _s = _u.spec_from_file_location('dmp', str(Path(__file__).resolve().parent / '13-decode-kernels/dense_mmv_patch.py'))
    _m = _u.module_from_spec(_s); _s.loader.exec_module(_m); PATCHES['dense-mmv'] = _m.PATCH
to q38_variant_patches.py (or paste PATCH there). Then: q38_variant_build.py NAME dense-mmv [other patches].

What it changes (opt-in; unset, every path is the one before):
  verify.cpp  quant_in() remembers the FP32 rows instead of quantizing; mm() runs ps5mmv::dense_entry() on them and
              makes the q8_1 image only for a projection the new kernel declines (type, shape, T > 8, no workspace).
              STRATA_SIDE_MIXER >= 2 / STRATA_DF_BRANCH (which read xq_ on side streams) keep the eager quantize;
              STRATA_QFUSE's recurrence-written image disables the deferral for that projection. The head GEMV of
              the window takes the same entry. Verifier::init allocates the 4 MiB workspace (before any capture).
  mtp.cpp     the drafter's head GEMV (with STRATA_MTP_FULL_HEAD=1 the 248,320-row Q6_K main head, T = 1 a step).
  new object  ps5_dense_mmv_entry.hip (+ ps5_dense_mmv.hip, included) -> v/t5/ecap-rank-build/ps5-dense-mmv.o,
              appended to libstrata_engine.a like pred-diag's object.
Numerics: NOT bitwise. x is rounded to FP16 (after a power-of-two scale per row) instead of the q8_1 image, products
are exact and sums FP32: on random blocks the error against an FP64 reference fell from 1.5-6e-2 to 4-12e-4 of the
rms output (dk_bench). Token ids will differ sometimes; run the quality gate (12-quality-gate.md) before keeping it.
Determinism (fixed 10 Nov 2026, ps5_dense_mmv.hip pick()): the results are the same bits run to run, and a row's
bits no longer depend on how many rows the window has (T = 1..8), as with native_mmvq. The K split never used float
atomics: each block writes its partial sums to the 4 MiB workspace, and the last block of a tile (an atomic counter,
reset by that block) adds them in the fixed order p = 0..KS-1. The fault was in the first pick(): it chose KS from T
(qkv / attn_q: 2 at T >= 5 for Q6_K / IQ4_XS and at T = 8, else 1; attn_gate: 1 at T >= 5 for Q6_K / IQ4_XS, else
2), so a row's summation order, and its last bits, followed the window size. KS now depends on the matrix shape
only: 4 for n_in > 4096 (ssm_out, attn_output), 1 for n_out > 8192 (qkv, attn_q, the head), 2 for n_out >= 4096
(attn_gate), 4 below. RR (rows per lane) still follows T: it does not change a row's arithmetic. Check:
dk_determ.hip (logs/d1-determ.log) - every shape and type, row t of a T-row call bitwise the 1-row call of that row
(T = 2..8), and T = 4 and T = 5 run 20 times between calls of another shape, bitwise identical.
The workspace serves one stream: the window's compute stream (the head and the MTP head have KS = 1 and never use it).
"""

VERIFY = 'v/t5/ecap-rank-build/verify.cpp'
MTP = 'base/src/core/mtp.cpp'

NS_DECL = r'''
// 10 Nov 2026, opt-in STRATA_PS5_DENSE_MMV=1 (PS5 gfx1013, ps5-dense-mmv.o): the window's quantized dense projections and
// the head read their FP32 rows directly (FP16 x in LDS, FP16 weight decode, FP32 accumulation; no q8_1 image). A type,
// shape or row count it does not take returns false, and the q8_1 image + native_mmvq run as before. Not bitwise.
namespace ps5mmv {
bool dense_entry_init();
bool dense_entry(int ggml_type, const void* w, const float* x, int ldx, float* y, int ldy, int n_in, int n_out, int T,
                 void* stream);
}  // namespace ps5mmv
'''

DECL = r'''
inline bool g_ps5_dense_mmv() { static const bool on = [] { const char* v = std::getenv("STRATA_PS5_DENSE_MMV"); return v != nullptr && v[0] == '1'; }(); return on; }
'''

PATCH = dict(
    edits=[
        (VERIFY, [
            ('#include "strata/core/verify.hpp"\n',   # global scope (10 Nov fix: not inside a namespace)
             '#include "strata/core/verify.hpp"\n' + NS_DECL),
            ('''inline bool g_mmvq_il() { static const bool on = [] { const char* v = std::getenv("STRATA_MMVQ_IL"); return v == nullptr || v[0] != '0'; }(); return on; }''',
             '''inline bool g_mmvq_il() { static const bool on = [] { const char* v = std::getenv("STRATA_MMVQ_IL"); return v == nullptr || v[0] != '0'; }(); return on; }'''
             + DECL),
            ('''    strata::kernels::fused_gr_persist_init();   // opt-in STRATA_HC_PERSIST=1 (HIP)
    wt_ = &wt;''',
             '''    strata::kernels::fused_gr_persist_init();   // opt-in STRATA_HC_PERSIST=1 (HIP)
    if (g_ps5_dense_mmv() && !ps5mmv::dense_entry_init())
        std::fprintf(stderr, "strata ps5: STRATA_PS5_DENSE_MMV=1 is off: its workspace could not be allocated\\n");
    wt_ = &wt;'''),
            ('''        bool il_ready = false;   // xil_ holds xq_'s interleaved copy (reset whenever xq_ is rewritten)''',
             '''        bool il_ready = false;   // xil_ holds xq_'s interleaved copy (reset whenever xq_ is rewritten)
        const float* qx = nullptr;   // STRATA_PS5_DENSE_MMV: the FP32 rows quant_in was given (this layer only)
        bool xq_pending = false;     // ... and xq_ is not made yet'''),
            ('''#endif
            native_quantize_q8_1(x, xq_, n_in, n, cs);
            il_ready = false;
        };
        auto mm = [&](const WeightRef* w, float* out, int n_in, int n_out) {
            if (g_mmvq_il() && strata::kernels::native_mmvq_il_supported(w->native_type, n, n_out)) {''',
             '''#endif
            if (g_ps5_dense_mmv() && !side_proj && !br) {   // side branches read xq_ directly: those keep it eager
                qx = x;
                xq_pending = true;
                il_ready = false;
                return;
            }
            native_quantize_q8_1(x, xq_, n_in, n, cs);
            il_ready = false;
        };
        auto mm = [&](const WeightRef* w, float* out, int n_in, int n_out) {
            if (qx != nullptr &&
                ps5mmv::dense_entry(w->native_type, w->native_data, qx, n_in, out, n_out, n_in, n_out, n, cs))
                return;
            if (xq_pending) {   // a projection the dense kernel declined: the q8_1 image now, as quant_in made it
                native_quantize_q8_1(qx, xq_, n_in, n, cs);
                xq_pending = false;
            }
            if (g_mmvq_il() && strata::kernels::native_mmvq_il_supported(w->native_type, n, n_out)) {'''),
            ('''                if (!g_qfuse() || batch_rec_) quant_in(y_ + (size_t) tb * ZV, (int) ZV);
                else il_ready = false;''',
             '''                if (!g_qfuse() || batch_rec_) quant_in(y_ + (size_t) tb * ZV, (int) ZV);
                else { il_ready = false; qx = nullptr; xq_pending = false; }   // the recurrence wrote xq_ (QFUSE)'''),
            ('''                float* const hl = head_logits_ + (size_t) h0 * (size_t) n_vocab_;
''',
             '''                float* const hl = head_logits_ + (size_t) h0 * (size_t) n_vocab_;
                if (!q8_head && g_ps5_dense_mmv() &&
                    ps5mmv::dense_entry(head_->type(), head_->weights(), head_mixed_ + (size_t) h0 * N, (int) N, hl,
                                        (int) n_vocab_, (int) N, (int) n_vocab_, (int) HT, cs))
                    continue;   // STRATA_PS5_DENSE_MMV: this chunk's head is done
'''),
        ]),
        (MTP, [
            ('''#include "strata/kernels/native_mmvq.hpp"
''',
             '''#include "strata/kernels/native_mmvq.hpp"
// 10 Nov 2026, opt-in STRATA_PS5_DENSE_MMV=1: the drafter's head GEMV from the FP32 rows (ps5-dense-mmv.o; not bitwise)
namespace ps5mmv {
bool dense_entry(int ggml_type, const void* w, const float* x, int ldx, float* y, int ldy, int n_in, int n_out, int T,
                 void* stream);
}  // namespace ps5mmv
static bool ps5_dense_mmv_on() { static const bool on = [] { const char* v = std::getenv("STRATA_PS5_DENSE_MMV"); return v != nullptr && v[0] == '1'; }(); return on; }
'''),
            ('''        if (!q8_head) native_quantize_q8_1(sample_, xq_, (int) N, T, cs);
        const bool sub = dhead_ != nullptr;
        const int64_t nv = sub ? n_dvocab_ : n_vocab_;
        native_mmvq(sub ? dhead_type_ : head_->type(), sub ? dhead_ : head_->weights(), xq_, head_logits_, (int) N,
                    (int) nv, T, cs);''',
             '''        const bool sub = dhead_ != nullptr;
        const int64_t nv = sub ? n_dvocab_ : n_vocab_;
        if (q8_head || !ps5_dense_mmv_on() ||
            !ps5mmv::dense_entry(sub ? dhead_type_ : head_->type(), sub ? dhead_ : head_->weights(), sample_, (int) N,
                                 head_logits_, (int) nv, (int) N, (int) nv, T, cs)) {
            if (!q8_head) native_quantize_q8_1(sample_, xq_, (int) N, T, cs);
            native_mmvq(sub ? dhead_type_ : head_->type(), sub ? dhead_ : head_->weights(), xq_, head_logits_, (int) N,
                        (int) nv, T, cs);
        }'''),
        ]),
    ],
    add_files=[('13-decode-kernels/ps5_dense_mmv.hip', 'v/t5/ecap-rank-build/ps5_dense_mmv.hip'),
               ('13-decode-kernels/ps5_dense_mmv_entry.hip', 'v/t5/ecap-rank-build/ps5-dense-mmv-entry.hip')],
    extra_objects=[dict(cmd=['/opt/rocm/bin/amdclang++', '-O3', '-std=c++20', '--offload-arch=gfx1013', '-fPIC',
                             '-D__HIP_PLATFORM_AMD__=1', '-x', 'hip', '-c', '{src}', '-o', '{obj}'],
                        src='v/t5/ecap-rank-build/ps5-dense-mmv-entry.hip', obj='v/t5/ecap-rank-build/ps5-dense-mmv.o',
                        archive=('t5/df2-loan-build', 2))],
    objects=[],
)
