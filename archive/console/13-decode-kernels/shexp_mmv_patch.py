"""shexp-mmv: STRATA_PS5_SHEXP_MMV=1, the shared expert of the verify window through ps5_dense_mmv.hip.

Needs `dense-mmv` in the same build (it adds the object that holds ps5mmv::shexp_entry and the workspace), listed
first: q38_variant_build.py NAME ... dense-mmv shexp-mmv. Register like dense-mmv (13-decode-kernels/ next to the
builder; PATCHES['shexp-mmv'] = this module's PATCH).

What it changes (opt-in; unset, the engine's shared_expert_multi runs as before):
  verify.cpp  the shared expert call: gate and up through dense() (FP32 input rows, no q8_1 image), then one kernel
              for SwiGLU + the scalar gate sigmoid(x . ffn_gate_inp_shexp) + the IQ4_NL / Q8_0 down (3 launches
              instead of 7). Taken only when the gate is not deferred to the combine (STRATA_LFUSE's sg_ready / pair);
              any other type or shape returns false and shared_expert_multi runs. Verifier::init allocates its
              own 1 MiB K-split workspace (shexp_entry_init): the shared expert may run on the forked stream
              (STRATA_SH_STREAM=1) while the compute stream runs dense-mmv's GEMVs, so the two never share counters.
Numerics: not bitwise (FP16 x and h, FP32 sums); on random blocks the error against an FP64 reference of the whole
expert fell from 5e-2..2e-1 to 1.2e-3..8e-3 of the rms output (dk_shexp, logs/s2-shexp.log).
"""

VERIFY = 'v/t5/ecap-rank-build/verify.cpp'

NS_DECL = r'''
// 10 Nov 2026, opt-in STRATA_PS5_SHEXP_MMV=1 (ps5-dense-mmv.o): the shared expert in 3 kernels. Not bitwise.
namespace ps5mmv {
bool shexp_entry_init();
bool shexp_entry(int T, const float* x, int ldx, int gate_type, const void* gate_w, int up_type, const void* up_w,
                 int down_type, const void* down_w, const uint16_t* w_gi, float* gate_out, float* up_out, float* out,
                 int ldo, int n_embd, int n_ff, void* stream);
}  // namespace ps5mmv
'''

DECL = r'''
inline bool g_ps5_shexp_mmv() { static const bool on = [] { const char* v = std::getenv("STRATA_PS5_SHEXP_MMV"); return v != nullptr && v[0] == '1'; }(); return on; }
'''

PATCH = dict(
    edits=[
        (VERIFY, [
            ('#include "strata/core/verify.hpp"\n',
             '#include "strata/core/verify.hpp"\n' + NS_DECL),
            ('''inline bool g_mmvq_il() { static const bool on = [] { const char* v = std::getenv("STRATA_MMVQ_IL"); return v == nullptr || v[0] != '0'; }(); return on; }''',
             '''inline bool g_mmvq_il() { static const bool on = [] { const char* v = std::getenv("STRATA_MMVQ_IL"); return v == nullptr || v[0] != '0'; }(); return on; }'''
             + DECL),
            ('''    strata::kernels::fused_gr_persist_init();   // opt-in STRATA_HC_PERSIST=1 (HIP)
''',
             '''    strata::kernels::fused_gr_persist_init();   // opt-in STRATA_HC_PERSIST=1 (HIP)
    if (g_ps5_shexp_mmv() && !ps5mmv::shexp_entry_init())
        std::fprintf(stderr, "strata ps5: STRATA_PS5_SHEXP_MMV=1 is off: its workspace could not be allocated\\n");
'''),
            ('''            try {
                shared_expert_multi(n, xm, sh_bf16_ + tb * N, nsw, (const uint16_t*) wgi->data, sh_gate_ + (size_t) tb * g.n_ff,''',
             '''            try {
                // STRATA_PS5_SHEXP_MMV=1: the 3-kernel shared expert (falls back to shared_expert_multi when it declines)
                if (!(g_ps5_shexp_mmv() && !sg_ready && !(lfuse_on(n) && g_lfuse_pair()) &&
                      ps5mmv::shexp_entry(n, xm, (int) N, nsw.gate_type, nsw.gate_data, nsw.up_type, nsw.up_data,
                                          nsw.down_type, nsw.down_data, (const uint16_t*) wgi->data,
                                          sh_gate_ + (size_t) tb * g.n_ff, sh_up_ + (size_t) tb * g.n_ff, shared_ + tb * N,
                                          (int) N, (int) N, (int) g.n_ff, sh_stream)))
                shared_expert_multi(n, xm, sh_bf16_ + tb * N, nsw, (const uint16_t*) wgi->data, sh_gate_ + (size_t) tb * g.n_ff,'''),
        ]),
    ],
    objects=[],
)
