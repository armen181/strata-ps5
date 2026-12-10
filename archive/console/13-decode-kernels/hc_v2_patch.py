"""hc-v2: STRATA_PS5_HC_V2=1, the verifier's persistent hyper-connection read with a coalesced up phase.

Independent of dense-mmv (its own object). Register like dense-mmv (PATCHES['hc-v2'] = PATCH); needs
13-decode-kernels/{ps5_hc_v2.hip, hc_persist_v2.inc} next to the builder.

What it changes (opt-in; unset, STRATA_HC_PERSIST=1's kernel and the default reads run as before):
  verify.cpp  gr_read_group: ps5mmv::hc_v2_read() before strata::kernels::fused_gr_read_persist(); Verifier::init calls
              ps5mmv::hc_v2_init() (workspace + the residency and agreement check of every T against the default read).
              Only the verifier's two hyper-connection reads per layer take it; the head's final mixer and the
              drafter keep theirs. With STRATA_HC_Q8 or STRATA_QFUSE it declines.
  new object  ps5-hc-v2.o (ps5_hc_v2.hip + hc_persist_v2.inc), appended to libstrata_engine.a; it includes the base
              tree's strata/kernels/fused_gr.hpp (FusedGrArgs) and calls fused_gr_read_multi for its start-up check.
Numerics: another summation order in phase C (8 partials of 40, then a tree): max relative difference 1.7e-8 against the
engine's persistent read on the console (dk_hc2, logs/h7-hc-v3.log).
"""

VERIFY = 'v/t5/ecap-rank-build/verify.cpp'

NS_DECL = r'''
// 10 Nov 2026, opt-in STRATA_PS5_HC_V2=1 (ps5-hc-v2.o): the persistent hyper-connection read, coalesced up phase.
namespace strata::kernels { struct FusedGrArgs; }
namespace ps5mmv {
bool hc_v2_init();
bool hc_v2_read(const strata::kernels::FusedGrArgs* a, int n_tok, void* stream);
}  // namespace ps5mmv
'''

DECL = r'''
inline bool g_ps5_hc_v2() { static const bool on = [] { const char* v = std::getenv("STRATA_PS5_HC_V2"); return v != nullptr && v[0] == '1'; }(); return on; }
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
    if (g_ps5_hc_v2()) (void) ps5mmv::hc_v2_init();   // prints whether it runs
'''),
            ('''            if (strata::kernels::fused_gr_read_persist(fa, n, cs)) return false;''',
             '''            if (g_ps5_hc_v2() && ps5mmv::hc_v2_read(fa, n, cs)) return false;   // STRATA_PS5_HC_V2=1
            if (strata::kernels::fused_gr_read_persist(fa, n, cs)) return false;'''),
        ]),
    ],
    add_files=[('13-decode-kernels/ps5_hc_v2.hip', 'v/t5/ecap-rank-build/ps5_hc_v2.hip'),
               ('13-decode-kernels/hc_persist_v2.inc', 'v/t5/ecap-rank-build/hc_persist_v2.inc')],
    extra_objects=[dict(cmd=['/opt/rocm/bin/amdclang++', '-O3', '-std=c++20', '--offload-arch=gfx1013', '-fPIC',
                             '-D__HIP_PLATFORM_AMD__=1', '-DSTRATA_VERIFY_MAX_T=16',
                             '-I/data/build/Strata-q38-serve-20261104/include', '-x', 'hip', '-c', '{src}', '-o', '{obj}'],
                        src='v/t5/ecap-rank-build/ps5_hc_v2.hip', obj='v/t5/ecap-rank-build/ps5-hc-v2.o',
                        archive=('t5/df2-loan-build', 2))],
    objects=[],
)
