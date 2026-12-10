"""expert-down: STRATA_PS5_EXPERT_DOWN=1, the routed experts' SwiGLU + IQ4_NL down through ps5_dense_mmv.hip.

Needs `dense-mmv` in the same build (its object holds ps5mmv::expert_down_entry), listed first:
q38_variant_build.py NAME ... dense-mmv expert-down. Register like dense-mmv (PATCHES['expert-down'] = PATCH).

What it changes (opt-in; unset, native_expert_grouped runs as before):
  verify.cpp  the `grouped` lambda (VRAM hits and PCIe groups): for an IQ4_NL down at n_ff 640 without the Hadamard
              fold or the nibble slots, it runs the engine's own gate/up phase only (native_expert_set_mode(-1, 3): the
              FP32 gate / up rows in hit_scratch_, as the engine lays them out), then ps5mmv::expert_down_entry: SwiGLU,
              an FP16 image per entry and the down rows of every group, written to the same out rows (ent_dst).
              native_expert_set_mode(-1, 0) restores the engine's default right after (the mode is read by the host when
              the call is recorded; the verifier records its graphs on one thread).
Numerics: not bitwise; gate/up are the engine's, the down drops the q8_1 image of h (FP16 instead).
"""

VERIFY = 'v/t5/ecap-rank-build/verify.cpp'

NS_DECL = r'''
// 10 Nov 2026, opt-in STRATA_PS5_EXPERT_DOWN=1 (ps5-dense-mmv.o): the routed experts' down after the engine's gate/up.
namespace ps5mmv {
bool expert_down_entry(int d_type, int n_embd, int n_ff, long long down_off, int d_row, const unsigned long long* grp_ptr,
                       const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, const float* gate,
                       const float* up, float* out, long long cap_groups, long long grid_groups, void* stream);
}  // namespace ps5mmv
'''

DECL = r'''
inline bool g_ps5_expert_down() { static const bool on = [] { const char* v = std::getenv("STRATA_PS5_EXPERT_DOWN"); return v != nullptr && v[0] == '1'; }(); return on; }
'''

PATCH = dict(
    edits=[
        (VERIFY, [
            ('#include "strata/core/verify.hpp"\n',
             '#include "strata/core/verify.hpp"\n' + NS_DECL),
            ('''inline bool g_mmvq_il() { static const bool on = [] { const char* v = std::getenv("STRATA_MMVQ_IL"); return v == nullptr || v[0] != '0'; }(); return on; }''',
             '''inline bool g_mmvq_il() { static const bool on = [] { const char* v = std::getenv("STRATA_MMVQ_IL"); return v == nullptr || v[0] != '0'; }(); return on; }'''
             + DECL),
            ('''                native_expert_grouped(L, gp, gs, gn, p_dst, p_tok, cap, cap,
                                      nat_xq_ + (size_t) tb * (N / 32) * 36, hit_scratch_, dst_buf, cs, gy);''',
             '''                if (g_ps5_expert_down() && L.d_type == 20 && L.n_ff == 640 && L.had_block == 0 && !L.gu_nib) {
                    // STRATA_PS5_EXPERT_DOWN=1: the engine's gate/up phase, then the FP16 down (gate / up: hit_scratch_'s
                    // first two planes, native_expert_grouped's layout)
                    const size_t fa = ((size_t) cap * (size_t) L.n_ff * sizeof(float) + 255) & ~(size_t) 255;
                    strata::kernels::native_expert_set_mode(-1, 3);
                    native_expert_grouped(L, gp, gs, gn, p_dst, p_tok, cap, cap,
                                          nat_xq_ + (size_t) tb * (N / 32) * 36, hit_scratch_, dst_buf, cs, gy);
                    strata::kernels::native_expert_set_mode(-1, 0);
                    const float* g_rows = (const float*) hit_scratch_;
                    const float* u_rows = (const float*) ((const uint8_t*) hit_scratch_ + fa);
                    if (!ps5mmv::expert_down_entry(L.d_type, (int) L.n_embd, (int) L.n_ff, (long long) L.down_off, (int) L.d_row,
                                                   gp, gs, gn, p_dst, g_rows, u_rows, dst_buf, cap, gy, cs)) {
                        native_expert_grouped(L, gp, gs, gn, p_dst, p_tok, cap, cap,   // (not reached: the checks match)
                                              nat_xq_ + (size_t) tb * (N / 32) * 36, hit_scratch_, dst_buf, cs, gy);
                    }
                } else
                native_expert_grouped(L, gp, gs, gn, p_dst, p_tok, cap, cap,
                                      nat_xq_ + (size_t) tb * (N / 32) * 36, hit_scratch_, dst_buf, cs, gy);'''),
        ]),
    ],
    objects=[],
)
