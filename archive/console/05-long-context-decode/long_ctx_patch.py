"""Round-2 spec 05 (11 Nov 2026): long-context decode patches for q38_variant_build.py. All opt-in.

Install on the console (task T3 of the spec): copy this folder next to q38_variant_build.py as
05-long-context-decode/ and append to q38_variant_patches.py:

    _lc = _P(__file__).resolve().parent / '05-long-context-decode/long_ctx_patch.py'
    if _lc.exists():
        _s5 = _u.spec_from_file_location('long_ctx', str(_lc))
        _m5 = _u.module_from_spec(_s5)
        _s5.loader.exec_module(_m5)
        PATCHES.update(_m5.PATCHES)

Patches (apply after the r9 list and `hot-fallback`; each one alone or together, in this order):
  qsa-attn   STRATA_PS5_QSA_ATTN=1   verify.cpp + new object ps5-qsa-attn.o: the window's QSA attention in one launch,
                                     bit-identical to the PRE75 chunk + merge kernels (ps5_qsa_attn.hip)
  kv-direct  STRATA_PS5_KV_DIRECT=1  verify.cpp: the attention reads the pinned host K/V copy through an identity page
                                     table; no KV-streaming resolve (no copies, no overflow); the same bytes are read
  hot-adapt  STRATA_PS5_HOT_ADAPT=1  generate.cpp: the K/V of the request is pinned (up to one step ahead) before the hot
                                     extension, which takes what fits above STRATA_PS5_HOT_ADAPT_FLOOR_MIB (default 1024);
                                     a K/V growth refused in decode releases the extension and re-admits a smaller one
                                     instead of ending the request. Needs `hot-fallback` (its anchors).
Unset: every call site runs the code it ran before (the new branches test the variable first).
"""

VERIFY = 'v/t5/ecap-rank-build/verify.cpp'
GENERATE = 'v/t5/loan-chunk1024-build/generate.cpp'

# ------------------------------------------------------------------------------------------------- qsa-attn
QSA_ATTN_EXTERN = r'''
// round-2 spec 05 (11 Nov 2026), opt-in STRATA_PS5_QSA_ATTN=1 (ps5-qsa-attn.o): the QSA window attention in one launch
// (K8V4 only), bit-identical to qsa_decode_attn_batch's PRE75 chunk + merge kernels. false: declined, nothing launched.
extern "C" bool strata_ps5_qsa_attn(const float* q, const int32_t* page_table, const int8_t* k_q,
                                    const uint16_t* k_scale, const uint8_t* v_q4, const int32_t* ids,
                                    const int32_t* steps, int cap, int n_kv_heads, int head_dim, int n_head,
                                    int page_size, float* scratch, long long scratch_stride, float* attn, int n_q,
                                    void* stream);
'''
DENSE_DECL_LINE = ('inline bool g_ps5_dense_mmv() { static const bool on = [] { const char* v = std::getenv("STRATA_PS5_DENSE_MMV"); '
                   "return v != nullptr && v[0] == '1'; }(); return on; }\n")
QSA_ATTN_FLAG = ('// round-2 spec 05: STRATA_PS5_QSA_ATTN=1, the one-launch QSA window attention (ps5_qsa_attn.hip)\n'
                 'inline bool g_ps5_qsa_attn() { static const bool on = [] { const char* v = std::getenv("STRATA_PS5_QSA_ATTN"); '
                 "return v != nullptr && v[0] == '1'; }(); return on; }\n")
QSA_ATTN_OLD = (
    '                strata::dispatch::notef("qsa layer: decode attention batch kernels (split tensor-core attention off or declined) kv_rot=%ld", (long) st.kv_rot);\n'
    '                qsa_decode_attn_batch(qcur_ + tb * NH * HD, pools, sel_ + (size_t) tb * cap_, step_ + tb * kStepCount, cap_,\n'
    '                                      s, attn_scratch_ + (size_t) tb * attn_scratch_floats_, attn_ + tb * NH * HD, n, cs);\n')
QSA_ATTN_NEW = (
    '                strata::dispatch::notef("qsa layer: decode attention batch kernels (split tensor-core attention off or declined) kv_rot=%ld", (long) st.kv_rot);\n'
    '                // STRATA_PS5_QSA_ATTN=1 (round-2 spec 05): the same attention in one launch, the same bits; false = declined\n'
    '                if (!(g_ps5_qsa_attn() && st.kv_hybrid &&\n'
    '                      strata_ps5_qsa_attn(qcur_ + tb * NH * HD, pools.page_table, pools.k_q, pools.k_scale, pools.v_q4,\n'
    '                                          sel_ + (size_t) tb * cap_, step_ + tb * kStepCount, (int) cap_, (int) NKV,\n'
    '                                          (int) HD, (int) NH, (int) s.page_size,\n'
    '                                          attn_scratch_ + (size_t) tb * attn_scratch_floats_,\n'
    '                                          (long long) attn_scratch_floats_, attn_ + tb * NH * HD, n, (void*) cs)))\n'
    '                qsa_decode_attn_batch(qcur_ + tb * NH * HD, pools, sel_ + (size_t) tb * cap_, step_ + tb * kStepCount, cap_,\n'
    '                                      s, attn_scratch_ + (size_t) tb * attn_scratch_floats_, attn_ + tb * NH * HD, n, cs);\n')

PATCHES = {}
PATCHES['qsa-attn'] = dict(
    edits=[
        (VERIFY, [
            ('#include "strata/core/verify.hpp"\n', '#include "strata/core/verify.hpp"\n' + QSA_ATTN_EXTERN),
            (DENSE_DECL_LINE, DENSE_DECL_LINE + QSA_ATTN_FLAG),
            (QSA_ATTN_OLD, QSA_ATTN_NEW),
        ]),
    ],
    add_files=[('05-long-context-decode/ps5_qsa_attn.hip', 'v/t5/ecap-rank-build/ps5_qsa_attn.hip')],
    extra_objects=[dict(cmd=['/opt/rocm/bin/amdclang++', '-O3', '-std=c++20', '--offload-arch=gfx1013', '-fPIC',
                             '-D__HIP_PLATFORM_AMD__=1', '-x', 'hip', '-c', '{src}', '-o', '{obj}'],
                        src='v/t5/ecap-rank-build/ps5_qsa_attn.hip', obj='v/t5/ecap-rank-build/ps5-qsa-attn.o',
                        archive=('t5/df2-loan-build', 2))],
    objects=[],
)

# ------------------------------------------------------------------------------------------------- kv-direct
KV_DIRECT_FLAG = (
    '// round-2 spec 05: STRATA_PS5_KV_DIRECT=1, the QSA attention reads the pinned host K/V copy through this identity\n'
    '// page table (allocated in Verifier::init before any capture); null = off or not allocated\n'
    'inline bool g_ps5_kv_direct() { static const bool on = [] { const char* v = std::getenv("STRATA_PS5_KV_DIRECT"); '
    "return v != nullptr && v[0] == '1'; }(); return on; }\n"
    'int32_t* g_ps5_kv_ident = nullptr;\n')
KV_DIRECT_INIT_OLD = '    attn_scratch_floats_ = (int64_t) strata::kernels::qsa_decode_attn_scratch_floats(cap_, s);\n'
KV_DIRECT_INIT_NEW = KV_DIRECT_INIT_OLD + r'''    if (g_ps5_kv_direct() && g_ps5_kv_ident == nullptr && ss.qsa_states[ss.qsa_primary()].kv_mode == 1) {
        // STRATA_PS5_KV_DIRECT=1 (round-2 spec 05): block b -> page b, the layout of the host copy (kv_stream.hpp)
        const int64_t nb = max_blocks_ + 2;
        std::vector<int32_t> ident((size_t) nb);
        for (int64_t i = 0; i < nb; ++i) ident[(size_t) i] = (int32_t) i;
        if (cudaMalloc((void**) &g_ps5_kv_ident, (size_t) nb * 4) != cudaSuccess ||
            cudaMemcpy(g_ps5_kv_ident, ident.data(), (size_t) nb * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            (void) cudaGetLastError();
            g_ps5_kv_ident = nullptr;
            std::fprintf(stderr, "strata ps5: STRATA_PS5_KV_DIRECT=1 is off: the identity page table could not be made\n");
        } else {
            std::fprintf(stderr, "strata ps5: STRATA_PS5_KV_DIRECT=1: the QSA attention reads the pinned host K/V copy "
                                 "directly (identity page table, %lld blocks); no KV-streaming resolve\n", (long long) nb);
        }
    }
'''
KV_DIRECT_SITE_OLD = (
    '                // KV streaming: the n selections\' blocks resident (device-side, inside the graph)\n'
    '                qsa_kv_resolve(st, *g_, sel_ + (size_t) tb * cap_, step_ + tb * kStepCount, n, cap_, cs);\n'
    '                stamp(l, 12, grp);\n'
    '                if (qbr) join(0);   // the query, for attention\n'
    '                const QsaAttnPools pools = qsa_attn_pools(st);\n')
KV_DIRECT_SITE_NEW = (
    '                // KV streaming: the n selections\' blocks resident (device-side, inside the graph)\n'
    '                // STRATA_PS5_KV_DIRECT=1 (round-2 spec 05): no resolve; the attention reads the host copy itself\n'
    '                const bool kv_direct = g_ps5_kv_ident != nullptr && st.kv_mode == 1 && st.host.present();\n'
    '                if (!kv_direct) qsa_kv_resolve(st, *g_, sel_ + (size_t) tb * cap_, step_ + tb * kStepCount, n, cap_, cs);\n'
    '                stamp(l, 12, grp);\n'
    '                if (qbr) join(0);   // the query, for attention\n'
    '                QsaAttnPools pools = qsa_attn_pools(st);\n'
    '                if (kv_direct) {   // the host copy has the identity layout of a fully resident pool (kv_stream.hpp)\n'
    '                    pools = QsaAttnPools{};\n'
    '                    pools.page_table = g_ps5_kv_ident;\n'
    '                    if (st.kv_hybrid) { pools.k_q = st.host.k_q; pools.k_scale = st.host.k_scale; pools.v_q4 = st.host.v_q4; }\n'
    '                    else if (st.kv_q4) { pools.k_q4 = st.host.k_q4; pools.v_q4 = st.host.v_q4; }\n'
    '                    else if (st.kv_int8) { pools.k_q = st.host.k_q; pools.v_q = st.host.v_q;\n'
    '                                           pools.k_scale = st.host.k_scale; pools.v_scale = st.host.v_scale; }\n'
    '                    else { pools.k_pool = st.host.k_pool; pools.v_pool = st.host.v_pool; }\n'
    '                }\n')
PATCHES['kv-direct'] = dict(
    edits=[
        (VERIFY, [
            (DENSE_DECL_LINE, DENSE_DECL_LINE + KV_DIRECT_FLAG),
            (KV_DIRECT_INIT_OLD, KV_DIRECT_INIT_NEW),
            (KV_DIRECT_SITE_OLD, KV_DIRECT_SITE_NEW),
        ]),
    ],
    objects=[],
)

# ------------------------------------------------------------------------------------------------- hot-adapt
LAZY_DECL_OLD = 'bool qsa_kv_host_lazy_trim(int64_t cells);\n}\n'
HOT_ADAPT_HELPERS = r'''
// round-2 spec 05 (11 Nov 2026), opt-in STRATA_PS5_HOT_ADAPT=1: the decode-only hot extension takes what fits after the
// request's K/V. Its size: min(STRATA_PS5_DECODE_HOT_MIB, MemAvailable - STRATA_PS5_HOT_ADAPT_FLOOR_MIB (default 1024),
// hipMemGetInfo free - 512 MiB), in 32 MiB steps. The K/V is pinned first, up to STRATA_PS5_HOT_ADAPT_KV_AHEAD cells
// (default 8192) past the prompt. A K/V growth refused in decode gives the extension back and re-admits a smaller one.
static bool ps5_hot_adapt_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PS5_HOT_ADAPT"); return v != nullptr && v[0] == '1'; }();
    return on;
}
static uint64_t ps5_hot_adapt_env_mib(const char* name, uint64_t fallback, uint64_t lo, uint64_t hi) {
    const char* e = std::getenv(name);
    const long long v = e != nullptr ? std::atoll(e) : 0;
    return (v >= (long long) lo && v <= (long long) hi) ? (uint64_t) v : fallback;
}
static uint64_t ps5_hot_adapt_mem_available() {
    std::FILE* f = std::fopen("/proc/meminfo", "r");
    if (f == nullptr) return 0;
    char line[256];
    unsigned long long kb = 0;
    while (std::fgets(line, sizeof line, f) != nullptr)
        if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) break;
    std::fclose(f);
    return (uint64_t) kb << 10;
}
static uint64_t ps5_hot_adapt_size(uint64_t configured) {
    static const uint64_t floor_b = ps5_hot_adapt_env_mib("STRATA_PS5_HOT_ADAPT_FLOOR_MIB", 1024, 256, 8192) << 20;
    static bool said = false;
    if (!said) {
        said = true;
        std::fprintf(stderr, "strata PS5: STRATA_PS5_HOT_ADAPT=1: the hot extension takes what fits after the K/V "
                             "(floor %llu MiB, at most %llu MiB, K/V pinned up to %llu cells ahead)\n",
                     (unsigned long long) (floor_b >> 20), (unsigned long long) (configured >> 20),
                     (unsigned long long) ps5_hot_adapt_env_mib("STRATA_PS5_HOT_ADAPT_KV_AHEAD", 8192, 0, 131072));
    }
    const uint64_t avail = ps5_hot_adapt_mem_available();
    size_t free_dev = 0, total_dev = 0;
    if (cudaMemGetInfo(&free_dev, &total_dev) != cudaSuccess) { (void) cudaGetLastError(); free_dev = 0; }
    uint64_t fit = avail > floor_b ? avail - floor_b : 0;
    const uint64_t dev_fit = (uint64_t) free_dev > (512ull << 20) ? (uint64_t) free_dev - (512ull << 20) : 0;
    fit = std::min(fit, dev_fit);
    fit = std::min(fit, configured);
    return fit / (32ull << 20) * (32ull << 20);
}
'''
HOT_OK_OLD = '                    bool hot_ok=src.ps5_decode_hot(true,ps5_decode_hot_bytes,err);\n'
HOT_OK_NEW = r'''                    uint64_t hot_bytes=ps5_decode_hot_bytes;
                    if (ps5_hot_adapt_on()) {   // STRATA_PS5_HOT_ADAPT=1 (round-2 spec 05): the K/V first, then what fits
                        static const int64_t kv_ahead=(int64_t)ps5_hot_adapt_env_mib("STRATA_PS5_HOT_ADAPT_KV_AHEAD",8192,0,131072);
                        const int64_t kv_end=std::min<int64_t>((int64_t)n+std::min<int64_t>((int64_t)max_new,kv_ahead)+64,
                                                               o.max_context);
                        if (strata::core::qsa_kv_host_lazy() && kv_end>strata::core::qsa_kv_host_lazy_cells() &&
                            !strata::core::qsa_kv_host_lazy_grow(kv_end))
                            std::fprintf(stderr,"strata PS5: the K/V could not be pinned to %lld cells before decode; it grows per "
                                                "window (STRATA_PS5_HOT_ADAPT)\n",(long long)kv_end);
                        // below 256 MiB the request still goes in: refused, HOT_SOFT reopens the prediction gate
                        hot_bytes=std::max<uint64_t>(256ull<<20,ps5_hot_adapt_size(ps5_decode_hot_bytes));
                        std::fprintf(stderr,"strata PS5: hot extension sized to %llu MiB of %llu (STRATA_PS5_HOT_ADAPT)\n",
                                     (unsigned long long)(hot_bytes>>20),(unsigned long long)(ps5_decode_hot_bytes>>20));
                    }
                    bool hot_ok=src.ps5_decode_hot(true,hot_bytes,err);
                    if (!hot_ok && ps5_hot_adapt_on() && hot_bytes>(512ull<<20)) {   // the engine's own check said no: half
                        const uint64_t half=hot_bytes/2/(32ull<<20)*(32ull<<20);
                        std::fprintf(stderr,"strata PS5: hot extension %llu MiB refused (%s); retrying at %llu MiB (STRATA_PS5_HOT_ADAPT)\n",
                                     (unsigned long long)(hot_bytes>>20),err.c_str(),(unsigned long long)(half>>20));
                        err.clear();
                        hot_ok=src.ps5_decode_hot(true,half,err);
                    }
'''
HOT_FB_OLD = '                    if (!hot_ok && hot_fallback && hot_fb_bytes<ps5_decode_hot_bytes) {\n'
HOT_FB_NEW = '                    if (!hot_ok && hot_fallback && !ps5_hot_adapt_on() && hot_fb_bytes<ps5_decode_hot_bytes) {\n'
GROW_OLD = (
    '                if (strata::core::qsa_kv_host_lazy() && p + T + 64 > strata::core::qsa_kv_host_lazy_cells() &&\n'
    '                    !strata::core::qsa_kv_host_lazy_grow(p + T + 64)) {\n'
    '                    std::printf("ERR the K/V host copy cannot grow: not enough free RAM (STRATA_KV_HOST_LAZY)\\n"); std::fflush(stdout); return 1;\n'
    '                }\n')
GROW_NEW = r'''                if (strata::core::qsa_kv_host_lazy() && p + T + 64 > strata::core::qsa_kv_host_lazy_cells() &&
                    !strata::core::qsa_kv_host_lazy_grow(p + T + 64)) {
                    // STRATA_PS5_HOT_ADAPT=1 (round-2 spec 05): the K/V comes first - the hot extension gives its RAM back,
                    // the K/V grows, and a smaller extension is admitted again (refused: HOT_SOFT reopens the prediction gate)
                    bool kv_ok=false;
                    std::string hot_err;
                    if (ps5_hot_adapt_on() && ps5_decode_hot_bytes && ps5_decode_hot_bytes!=UINT64_MAX &&
                        cudaDeviceSynchronize()==cudaSuccess && src.ps5_decode_hot(false,0,hot_err)) {
                        kv_ok=strata::core::qsa_kv_host_lazy_grow(p + T + 64);
                        const uint64_t again=std::max<uint64_t>(256ull<<20,ps5_hot_adapt_size(ps5_decode_hot_bytes));
                        hot_err.clear();
                        const bool re=src.ps5_decode_hot(true,again,hot_err);
                        std::fprintf(stderr,"strata PS5: K/V growth to %lld cells: hot extension released (grow %s), re-admitted "
                                            "%llu MiB: %s (STRATA_PS5_HOT_ADAPT)\n",(long long)(p + T + 64),kv_ok?"ok":"refused",
                                     (unsigned long long)(again>>20),re?"yes":hot_err.c_str());
                    }
                    if (!kv_ok) {
                        std::printf("ERR the K/V host copy cannot grow: not enough free RAM (STRATA_KV_HOST_LAZY)\n"); std::fflush(stdout); return 1;
                    }
                }
'''
PATCHES['hot-adapt'] = dict(
    edits=[
        (GENERATE, [
            (LAZY_DECL_OLD, LAZY_DECL_OLD + HOT_ADAPT_HELPERS),
            (HOT_OK_OLD, HOT_OK_NEW),
            (HOT_FB_OLD, HOT_FB_NEW),
            (GROW_OLD, GROW_NEW),
        ]),
    ],
    objects=[],
)
