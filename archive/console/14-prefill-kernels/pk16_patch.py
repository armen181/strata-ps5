"""pk16-dense / pk16-moe: PS5 (gfx1013) prompt GEMMs on packed FP16 (investigations-2026-11-10/14-prefill-kernels.md).

For q38_variant_build.py (10-11 Nov 2026). Copy this folder next to q38_variant_build.py as 14-prefill-kernels/ and add
    from importlib import util as _u
    _s = _u.spec_from_file_location('pk16', str(Path(__file__).resolve().parent / '14-prefill-kernels/pk16_patch.py'))
    _m = _u.module_from_spec(_s); _s.loader.exec_module(_m); PATCHES.update(_m.PATCHES)
to q38_variant_patches.py. Then: q38_variant_build.py NAME pk16-dense pk16-moe [other patches].

What it changes (both opt-in; unset, every path is the one before):
  pk16-dense  gemm.cu (dense-build-bf16-1024): STRATA_PS5_PK16=1 runs Gemm::f16 (every FP16 prompt GEMM: the dequantized
              K-quant projections, the shared expert, PLE) and the hyper-connection BF16 GEMMs (N 320 / K 10240,
              N 10240 / K 320, N 4 / K 10240) through pk16_gemm.hip; STRATA_PS5_PK16=2 also every other BF16 GEMM
              (router, indexer, ssm alpha/beta, shared gate, PLE key/value). A shape it declines (beta != 0, K % 32,
              unaligned) takes the path it took before.
  pk16-moe    prefill.cpp (lm-build-v3), lm_experts: STRATA_PS5_PK16_MOE=1 runs an MMQ group's two products through
              pk16_moe_kernels.hip when the layer's types are covered (gate/up IQ2_S, IQ3_XXS, IQ3_S; down IQ4_NL,
              Q2_0; native layout): the gathered slots, lb.mixed_h (FP16) in, SwiGLU fused, FP16 H in m.H's space, FP32
              Dm out; the combine is unchanged. Other layers (IQ4_XS gate/up: layer 47) keep MMQ.
  new objects pk16_gemm.hip -> v/t5/dense-build-bf16-1024/pk16-gemm.o, pk16_moe_kernels.hip (+ iq_tables.hpp) ->
              v/t5/dense-build-bf16-1024/pk16-moe.o, both appended to libstrata_prefill.a.
Numerics: NOT bitwise. Dense: rel RMS 8.4e-4 against FP32 accumulation (today ~1e-6). Experts: rel RMS 1.0e-3
(gate/up) and 1.5e-3 (down, chained) against an FP32 reference, where MMQ today is 5.9e-3 and 1.2e-2. Run the quality
gate (12-quality-gate.md) before keeping either.
"""

GEMM = 'v/t5/dense-build-bf16-1024/gemm.cu'
PREFILL = 'v/t2/lm-build-v3/prefill.cpp'

GEMM_DECL = r'''
// 10-11 Nov 2026, opt-in STRATA_PS5_PK16=1|2 (pk16_gemm.hip, investigations-2026-11-10/14): packed-FP16 tiles
// (v_pk_fma_f16, FP32 flush every 32 K). 1: FP16 GEMMs + the hyper-connection BF16 shapes; 2: every BF16 GEMM too.
extern "C" bool strata_ps5_pk16_f16(const uint16_t*,const uint16_t*,float*,int64_t,int64_t,int64_t,int64_t,float,void*);
extern "C" bool strata_ps5_pk16_bf16(const uint16_t*,const uint16_t*,float*,int64_t,int64_t,int64_t,int64_t,float,void*);
static int ps5_pk16_mode() {
    static const int m = [] { const char* v = std::getenv("STRATA_PS5_PK16"); return v ? std::atoi(v) : 0; }();
    return m;
}
static bool ps5_pk16_bf16_shape(int64_t N, int64_t K) {
    const int m = ps5_pk16_mode();
    return m >= 2 || (m >= 1 && ((N == 320 && K == 10240) || (N == 10240 && K == 320) || (N == 4 && K == 10240)));
}
'''

PREFILL_DECL = r'''
// 10-11 Nov 2026, opt-in STRATA_PS5_PK16_MOE=1 (pk16_moe_kernels.hip, investigations-2026-11-10/14): an MMQ group's
// gate/up and down products on packed FP16 tiles (FP16 activations, SwiGLU fused, FP32 Dm rows). Not bitwise MMQ.
extern "C" bool strata_ps5_pk16_moe_types(int gu_type, int d_type);
extern "C" bool strata_ps5_pk16_moe_gu(int type, const uint8_t* const* gate, const uint8_t* const* up, int n,
                                       const uint16_t* X16, const int32_t* row_tok, const int32_t* bounds, int max_rows,
                                       uint16_t* H16, void* stream);
extern "C" bool strata_ps5_pk16_moe_down(int type, const uint8_t* const* down, int n, const uint16_t* H16,
                                         const int32_t* bounds, int max_rows, float* Dm, void* stream);
static bool ps5_pk16_moe_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PS5_PK16_MOE"); return v && v[0] == '1' && v[1] == 0; }();
    return on;
}
'''

MMQ_BLOCK = '''            cudaMemsetAsync(m.grp_gu + (size_t) ngx * mmq_gub, 0, MMQ_TAIL, cs);
            cudaMemsetAsync(m.grp_d + (size_t) ngx * mmq_db, 0, MMQ_TAIL, cs);
            mmq::quantize(lb.mixed, d_row_tok + gp.r0, m.Xq, mmq_gt, N, N, gp.nr, cs);
            mmq::Product gu;
            gu.w = m.grp_gu; gu.type = mmq_gt; gu.w_rows = 1280; gu.w_cols = N; gu.expert_bytes = mmq_gub;
            gu.n = ngx; gu.xq = m.Xq; gu.bounds = d_bounds + gp.b_at; gu.ids = m.ids_identity;
            gu.total_rows = gp.nr; gu.max_rows = gp.maxr; gu.dst = m.GU; gu.ld_dst = 1280;
            m.mmq_ctx->run(gu, cs);
            mmq::swiglu(m.GU, m.H, gp.nr, 640, !lay.native, cs);
            pt.mark(kPfGemmD, cs);
            mmq::quantize(m.H, nullptr, m.Hq, mmq_dt, 640, 640, gp.nr, cs);
            mmq::Product dn;
            dn.w = m.grp_d; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = 640; dn.expert_bytes = mmq_db;
            dn.n = ngx; dn.xq = m.Hq; dn.bounds = d_bounds + gp.b_at; dn.ids = m.ids_identity;
            dn.total_rows = gp.nr; dn.max_rows = gp.maxr; dn.dst = m.Dm; dn.ld_dst = N;
            m.mmq_ctx->run(dn, cs);
'''

PK16_BLOCK = '''            bool pk16_done = false;
            if (ps5_pk16_moe_on() && lay.native && strata_ps5_pk16_moe_types(mmq_gt, mmq_dt)) {
                // STRATA_PS5_PK16_MOE=1: the slots the gather filled, the FFN half's FP16 rows in, FP16 H in m.H's space
                const uint8_t* pg[mmq::kGatherGroupMax];
                const uint8_t* pu[mmq::kGatherGroupMax];
                const uint8_t* pd[mmq::kGatherGroupMax];
                for (int z = 0; z < ngx; ++z) {
                    pg[z] = m.grp_gu + (size_t) z * mmq_gub;
                    pu[z] = pg[z] + mmq_gub / 2;
                    pd[z] = m.grp_d + (size_t) z * mmq_db;
                }
                uint16_t* const h16 = reinterpret_cast<uint16_t*>(m.H);
                pk16_done = strata_ps5_pk16_moe_gu(mmq_gt, pg, pu, ngx, lb.mixed_h, d_row_tok + gp.r0, d_bounds + gp.b_at,
                                                   gp.maxr, h16, cs);
                if (pk16_done) {
                    pt.mark(kPfGemmD, cs);
                    if (!strata_ps5_pk16_moe_down(mmq_dt, pd, ngx, h16, d_bounds + gp.b_at, gp.maxr, m.Dm, cs)) {
                        err = "prefill (layer-major): STRATA_PS5_PK16_MOE: the down product could not be launched";
                        return false;
                    }
                }
            }
            if (!pk16_done) {
''' + ''.join('    ' + line + '\n' for line in MMQ_BLOCK.rstrip('\n').split('\n')) + '''            }
'''

HIPCC = ['/opt/rocm/bin/amdclang++', '-O3', '-std=c++20', '--offload-arch=gfx1013', '-fPIC', '-D__HIP_PLATFORM_AMD__=1',
         '-x', 'hip', '-c', '{src}', '-o', '{obj}']
PREFILL_ARCHIVE = ('t5/dense-build-bf16-1024', 3)   # the "ar qc" of libstrata_prefill.a

PATCHES = {
    'pk16-dense': dict(
        edits=[
            (GEMM, [
                ('extern "C" bool strata_ps5_dense_bf16(const uint16_t*,const uint16_t*,float*,\n'
                 '    int64_t,int64_t,int64_t,int64_t,float,void*);\n',
                 'extern "C" bool strata_ps5_dense_bf16(const uint16_t*,const uint16_t*,float*,\n'
                 '    int64_t,int64_t,int64_t,int64_t,float,void*);\n' + GEMM_DECL),
                ('    static const bool ps5_bf16=[]{const char*v=std::getenv("STRATA_PS5_DENSE_BF16");return v&&!std::strcmp(v,"1");}();\n',
                 '    static const bool ps5_bf16=[]{const char*v=std::getenv("STRATA_PS5_DENSE_BF16");return v&&!std::strcmp(v,"1");}();\n'
                 '    if(ps5_pk16_bf16_shape(N,K)&&!f16_io_&&!x_f16&&ldx==0&&strata_ps5_pk16_bf16(X,W,Y,T,N,K,ldy,beta,stream_))return;\n'),
                ('    static const bool ps5_dense = [] {\n',
                 '    if (ps5_pk16_mode() >= 1 && !f16_io_ && strata_ps5_pk16_f16(X, W, Y, T, N, K, ldy, beta, stream_)) return;\n'
                 '    static const bool ps5_dense = [] {\n'),
            ]),
        ],
        add_files=[('14-prefill-kernels/pk16_gemm.hip', 'v/t5/dense-build-bf16-1024/pk16_gemm.hip')],
        extra_objects=[dict(cmd=HIPCC, src='v/t5/dense-build-bf16-1024/pk16_gemm.hip',
                            obj='v/t5/dense-build-bf16-1024/pk16-gemm.o', archive=PREFILL_ARCHIVE)],
        objects=[],
    ),
    'pk16-moe': dict(
        edits=[
            (PREFILL, [
                ('#include "strata/prefill/moe_mmq.hpp"\n', '#include "strata/prefill/moe_mmq.hpp"\n' + PREFILL_DECL),
                (MMQ_BLOCK, PK16_BLOCK),
            ]),
        ],
        add_files=[('14-prefill-kernels/pk16_moe_kernels.hip', 'v/t5/dense-build-bf16-1024/pk16_moe_kernels.hip'),
                   ('14-prefill-kernels/iq_tables.hpp', 'v/t5/dense-build-bf16-1024/iq_tables.hpp')],
        extra_objects=[dict(cmd=HIPCC, src='v/t5/dense-build-bf16-1024/pk16_moe_kernels.hip',
                            obj='v/t5/dense-build-bf16-1024/pk16-moe.o', archive=PREFILL_ARCHIVE)],
        objects=[],
    ),
}
