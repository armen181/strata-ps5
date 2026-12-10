"""Source patches for q38_variant_build.py (10 Nov 2026).

Each patch lists edits as (file key, [(old, new), ...]). File keys:
  v/<dir>/<file>  a file of a copied tune build folder (see q38_variant_build.FOLDERS)
  base/<path>     a file of the serve base tree (/data/build/Strata-q38-serve-20261104/<path>)
Every old string must occur exactly once. 'objects' names the extra objects to recompile
(for header edits); a patched source is always recompiled.
Every patch is opt-in: with its environment variable unset the engine behaves as before.
"""

GTT_HELPER = '''// 10 Nov 2026, opt-in: STRATA_PS5_GTT_LIMIT_MIB is the GTT line this PS5 admission keeps under and
// STRATA_PS5_RAM_RESERVE_MIB the RAM it leaves free. Unset: 6300 MiB (the 6.6 GB GTT of the 2 Nov kernel) and
// 1280 MiB, as before. Kernel 7.2.3 runs with amdgpu.gttsize=13200.
static uint64_t ps5_env_mib(const char* name, uint64_t fallback, uint64_t lo, uint64_t hi) {
    const char* e = std::getenv(name);
    const long long v = e ? std::atoll(e) : 0;
    return (uint64_t) (v >= (long long) lo && v <= (long long) hi ? (uint64_t) v : fallback) << 20;
}
'''
GTT = 'ps5_env_mib("STRATA_PS5_GTT_LIMIT_MIB", 6300, 1024, 65536)'
RAM = 'ps5_env_mib("STRATA_PS5_RAM_RESERVE_MIB", 1280, 256, 8192)'

PATCHES = {
    'gtt-limit': dict(
        edits=[
            ('v/t5/tail-build/expert_source.cpp', [
                ('bool FileExpertSource::ps5_decode_hot(bool enable,uint64_t requested,std::string& err) {',
                 GTT_HELPER + 'bool FileExpertSource::ps5_decode_hot(bool enable,uint64_t requested,std::string& err) {'),
                ('    const uint64_t allocation=(actual+4095)&~4095ull,reserve=1280ull<<20;',
                 '    const uint64_t allocation=(actual+4095)&~4095ull,reserve=' + RAM + ';'),
                ('    if (!(gtt_file>>gtt) || gtt>(6300ull<<20) || allocation>(6300ull<<20)-gtt ||',
                 '    if (!(gtt_file>>gtt) || gtt>' + GTT + ' || allocation>' + GTT + '-gtt ||'),
            ]),
            ('v/t2/lm-build-v3/prefill.cpp', [
                ('int64_t Prefill::lm_prepare(int64_t n, std::string& why, int64_t cap) {',
                 GTT_HELPER + 'int64_t Prefill::lm_prepare(int64_t n, std::string& why, int64_t cap) {'),
                ('        if (!(gf >> gtt) || gtt > (6300ull << 20) || add > (6300ull << 20) - gtt ||\n'
                 '            std::min(available, commit) < add + (1280ull << 20)) {',
                 '        if (!(gf >> gtt) || gtt > ' + GTT + ' || add > ' + GTT + ' - gtt ||\n'
                 '            std::min(available, commit) < add + ' + RAM + ') {'),
            ]),
            ('v/t5/df2-loan-build/dflash2.cpp', [
                ('bool ps5_df2_admit(uint64_t device, uint64_t host, std::string& err) {',
                 GTT_HELPER + 'bool ps5_df2_admit(uint64_t device, uint64_t host, std::string& err) {'),
                ('    if(!(gf>>gtt)||gtt>(6300ull<<20)||device>(6300ull<<20)-gtt||\n'
                 '       std::min(avail,commit)<extra+(1280ull<<20)) {',
                 '    if(!(gf>>gtt)||gtt>' + GTT + '||device>' + GTT + '-gtt||\n'
                 '       std::min(avail,commit)<extra+' + RAM + ') {'),
            ]),
        ],
        objects=[],
    ),
}


# ---------------------------------------------------------------------------------------------------------
# lazy-kv: STRATA_KV_HOST_LAZY=1 pins the host K/V copy in steps (investigations-2026-11-10/06 section 1.5,
# option A). Precondition measured on 10 Nov (tools_rebuild/kv_alias_probe.hip): on the PS5's gfx1013 the
# GPU address of registered memory equals its CPU address, separate registrations line up, and a GPU write
# across a registration boundary is correct. Grow only: nothing is unregistered while the process runs.

LAZY_KV_STATE = r'''
// ---- STRATA_KV_HOST_LAZY=1 (10 Nov 2026, opt-in; Linux): the lazy host K/V copy.  Each array of a streamed
// state's host copy is reserved for every cell (MAP_NORESERVE: no RAM yet) and registered (cudaHostRegister) in
// steps as the context grows: STRATA_KV_HOST_LAZY_INIT cells at start (default 16384), then whole steps of
// STRATA_KV_HOST_LAZY_STEP cells (default 8192).  The kernels index one flat pointer per array, so this needs the
// GPU address of registered memory to equal its CPU address (true on the PS5's gfx1013 with ROCm 7.2.4,
// kv_alias_probe, 10 Nov); every registration is checked, and a state whose registration differs falls back to
// the full copy.  A growth that would leave less than STRATA_KV_HOST_LAZY_FLOOR_MIB (default 512) of MemAvailable
// is refused.  The copy only grows; nothing is unregistered while the process runs.
struct LazyKvArray {
    uint8_t* base;
    uint64_t bytes;        // reserved, page-aligned
    uint64_t per_block;    // bytes per block of page_size cells
    uint64_t registered;   // [base, base + registered) is pinned
};
struct LazyKvCopy {
    uint8_t* base = nullptr;
    uint64_t reserved = 0;
    int64_t blocks = 0, page_size = 0;
    std::vector<LazyKvArray> arrays;
};
std::vector<LazyKvCopy> g_lazy_kv;
int64_t g_lazy_kv_cells = 0;   // every lazy copy holds at least this many cells
bool kv_host_lazy_on() {
#ifdef _WIN32
    return false;
#else
    static const bool on = [] {
        const char* e = std::getenv("STRATA_KV_HOST_LAZY");
        return e != nullptr && e[0] == '1' && e[1] == 0;
    }();
    return on;
#endif
}
int64_t lazy_kv_env(const char* name, int64_t fallback, int64_t lo) {
    const char* e = std::getenv(name);
    const long long v = e != nullptr ? std::atoll(e) : 0;
    return v >= lo ? (int64_t) v : fallback;
}
uint64_t lazy_kv_page_up(uint64_t n) { return (n + 4095) / 4096 * 4096; }
uint64_t lazy_kv_need(const LazyKvCopy& c, int64_t cells) {
    const int64_t blocks = std::min<int64_t>(c.blocks, (cells + c.page_size - 1) / c.page_size);
    uint64_t n = 0;
    for (const auto& a : c.arrays) {
        const uint64_t want = std::min(lazy_kv_page_up((uint64_t) blocks * a.per_block), a.bytes);
        if (want > a.registered) n += want - a.registered;
    }
    return n;
}
#ifndef _WIN32
bool lazy_kv_register(LazyKvArray& a, uint64_t want) {
    want = std::min(lazy_kv_page_up(want), a.bytes);
    if (want <= a.registered) return true;
    // ONE registration per array: a HIP copy (cudaMemcpyAsync in kv_stream's stage) must not span two registrations
    // ("kv_stream: stage: invalid argument" on a 32K prompt, 10 Nov), so a growth re-registers the whole prefix. The
    // pages and their contents stay where they are (unregistering only unpins them); the device is idle first so no
    // kernel reads the copy while it is unpinned. A failure here leaves the array unpinned: the caller stops the engine.
    if (a.registered != 0) {
        if (cudaDeviceSynchronize() != cudaSuccess || cudaHostUnregister(a.base) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    if (cudaHostRegister(a.base, (size_t) want, cudaHostRegisterPortable | cudaHostRegisterMapped) != cudaSuccess) {
        (void) cudaGetLastError();
        const uint64_t old = a.registered;
        a.registered = 0;
        if (old != 0 && cudaHostRegister(a.base, (size_t) old, cudaHostRegisterPortable | cudaHostRegisterMapped) == cudaSuccess)
            a.registered = old;   // the old prefix is pinned again; the growth alone failed
        else
            (void) cudaGetLastError();
        return false;
    }
    void* d = nullptr;
    if (cudaHostGetDevicePointer(&d, a.base, 0) != cudaSuccess || d != (void*) a.base) {
        (void) cudaGetLastError();
        (void) cudaHostUnregister(a.base);
        a.registered = 0;
        return false;
    }
    g_kv_host_bytes += want - a.registered;
    a.registered = want;
    return true;
}
bool lazy_kv_grow_copy(LazyKvCopy& c, int64_t cells) {
    const int64_t blocks = std::min<int64_t>(c.blocks, (cells + c.page_size - 1) / c.page_size);
    for (auto& a : c.arrays)
        if (!lazy_kv_register(a, (uint64_t) blocks * a.per_block)) return false;
    return true;
}
#endif
uint64_t lazy_kv_mem_available() {
    std::FILE* f = std::fopen("/proc/meminfo", "r");
    if (f == nullptr) return 0;
    char line[256];
    unsigned long long kb = 0;
    while (std::fgets(line, sizeof line, f) != nullptr)
        if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) break;
    std::fclose(f);
    return (uint64_t) kb * 1024;
}
'''

LAZY_KV_INIT = r'''namespace {
/// STRATA_KV_HOST_LAZY=1: a streamed state's host copy, reserved for `pages` blocks and pinned for the cells every
/// lazy copy holds (at least STRATA_KV_HOST_LAZY_INIT).  False, with nothing kept, when it is not possible here.
bool lazy_kv_state_init(QsaState& st, const QsaShapes& s, int64_t pages, uint64_t q4_row) {
#ifdef _WIN32
    (void) st; (void) s; (void) pages; (void) q4_row;
    return false;
#else
    const uint64_t rows = (uint64_t) s.n_head_kv * s.page_size;   // host rows per block
    const uint64_t scale_row = (uint64_t) (s.head_dim / strata::kernels::KV_Q8_GROUP) * 2;
    std::vector<uint64_t> per;   // bytes per block of each array, in the order the pointers are set below
    if (st.kv_hybrid) per = {rows * s.head_dim, rows * scale_row, rows * q4_row};
    else if (st.kv_q4) per = {rows * q4_row, rows * q4_row};
    else if (st.kv_int8) per = {rows * s.head_dim, rows * s.head_dim, rows * scale_row, rows * scale_row};
    else per = {rows * s.head_dim * 2, rows * s.head_dim * 2};
    LazyKvCopy c;
    c.blocks = pages;
    c.page_size = s.page_size;
    for (const uint64_t b : per) c.reserved += lazy_kv_page_up(b * (uint64_t) pages);
    void* m = mmap(nullptr, (size_t) c.reserved, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
                   -1, 0);
    if (m == MAP_FAILED) return false;
    c.base = (uint8_t*) m;
    uint64_t off = 0;
    for (const uint64_t b : per) {
        const uint64_t n = lazy_kv_page_up(b * (uint64_t) pages);
        c.arrays.push_back(LazyKvArray{c.base + off, n, b, 0});
        off += n;
    }
    static const int64_t init = lazy_kv_env("STRATA_KV_HOST_LAZY_INIT", 16384, 1024);
    const int64_t cells = std::max<int64_t>(init, g_lazy_kv_cells);
    const uint64_t before = g_kv_host_bytes;
    if (!lazy_kv_grow_copy(c, cells)) {
        for (auto& a : c.arrays)
            if (a.registered != 0) (void) cudaHostUnregister(a.base);
        munmap(c.base, (size_t) c.reserved);
        g_kv_host_bytes = before;
        std::fprintf(stderr, "strata: KV streaming: no lazy host copy here (registration refused, or its GPU address is "
                             "not its CPU address): the full copy is pinned\n");
        return false;
    }
    if (st.kv_hybrid) {
        st.host.k_q = (int8_t*) c.arrays[0].base;
        st.host.k_scale = (uint16_t*) c.arrays[1].base;
        st.host.v_q4 = c.arrays[2].base;
    } else if (st.kv_q4) {
        st.host.k_q4 = c.arrays[0].base;
        st.host.v_q4 = c.arrays[1].base;
    } else if (st.kv_int8) {
        st.host.k_q = (int8_t*) c.arrays[0].base;
        st.host.v_q = (int8_t*) c.arrays[1].base;
        st.host.k_scale = (uint16_t*) c.arrays[2].base;
        st.host.v_scale = (uint16_t*) c.arrays[3].base;
    } else {
        st.host.k_pool = (uint16_t*) c.arrays[0].base;
        st.host.v_pool = (uint16_t*) c.arrays[1].base;
    }
    g_lazy_kv_cells = std::max<int64_t>(g_lazy_kv_cells, cells);
    static bool said = false;
    if (!said) {
        std::fprintf(stderr, "strata: KV streaming: lazy host copy (STRATA_KV_HOST_LAZY=1): %lld of %lld cells pinned, "
                             "growing in steps of %lld cells\n", (long long) cells, (long long) (pages * s.page_size),
                     (long long) lazy_kv_env("STRATA_KV_HOST_LAZY_STEP", 8192, 1024));
        said = true;
    }
    g_lazy_kv.push_back(std::move(c));
    return true;
#endif
}
}  // namespace

'''

LAZY_KV_API = r'''
// STRATA_KV_HOST_LAZY=1 (10 Nov 2026): the cells every lazy host copy holds, and its growth (see lazy_kv_state_init)
bool qsa_kv_host_lazy() { return !g_lazy_kv.empty(); }
int64_t qsa_kv_host_lazy_cells() {
    return g_lazy_kv.empty() ? std::numeric_limits<int64_t>::max() : g_lazy_kv_cells;
}
bool qsa_kv_host_lazy_grow(int64_t cells) {
#ifdef _WIN32
    (void) cells;
    return true;
#else
    if (g_lazy_kv.empty() || cells <= g_lazy_kv_cells) return true;
    static const int64_t step = lazy_kv_env("STRATA_KV_HOST_LAZY_STEP", 8192, 1024);
    static const uint64_t floor_b = (uint64_t) lazy_kv_env("STRATA_KV_HOST_LAZY_FLOOR_MIB", 512, 64) << 20;
    const int64_t want = (cells + step - 1) / step * step;
    uint64_t need = 0;
    for (const auto& c : g_lazy_kv) need += lazy_kv_need(c, want);
    const uint64_t avail = lazy_kv_mem_available();
    if (avail < need + floor_b) {
        std::fprintf(stderr, "strata: KV streaming: the lazy host copy cannot grow to %lld cells: it needs %.0f MiB, "
                             "%.0f MiB of RAM is available (floor %.0f MiB)\n", (long long) want,
                     (double) need / 1048576.0, (double) avail / 1048576.0, (double) floor_b / 1048576.0);
        return false;
    }
    for (auto& c : g_lazy_kv)
        if (!lazy_kv_grow_copy(c, want)) {
            std::fprintf(stderr, "strata: KV streaming: the lazy host copy cannot grow to %lld cells: registration "
                                 "refused\n", (long long) want);
            return false;
        }
    g_lazy_kv_cells = want;
    std::fprintf(stderr, "strata: KV streaming: lazy host copy grown to %lld cells (+%.0f MiB, %.2f GiB pinned)\n",
                 (long long) want, (double) need / 1048576.0, (double) g_kv_host_bytes / 1073741824.0);
    return true;
#endif
}
'''

LAZY_GROW_ERR = ('std::printf("ERR the K/V host copy cannot grow: not enough free RAM '
                 '(STRATA_KV_HOST_LAZY)\\n"); std::fflush(stdout); return 1;')

PATCHES['lazy-kv'] = dict(
    edits=[
        ('base/src/core/layer.cpp', [
            ('uint64_t g_kv_host_bytes = 0;\n', 'uint64_t g_kv_host_bytes = 0;\n' + LAZY_KV_STATE),
            ('uint64_t qsa_state_init(const ModelGeometry& g, int64_t max_cells, void* base, QsaState& st,',
             LAZY_KV_INIT + 'uint64_t qsa_state_init(const ModelGeometry& g, int64_t max_cells, void* base, QsaState& st,'),
            ('    if (p.mode != 0) {\n        const uint64_t hrows = (uint64_t) pages * s.n_head_kv * s.page_size;',
             '    if (p.mode != 0 && kv_host_lazy_on() && lazy_kv_state_init(st, s, pages, q4_row)) {\n'
             '        // STRATA_KV_HOST_LAZY=1: reserved for every cell, pinned in steps (qsa_kv_host_lazy_grow)\n'
             '    } else if (p.mode != 0) {\n        const uint64_t hrows = (uint64_t) pages * s.n_head_kv * s.page_size;'),
            ('uint64_t qsa_kv_host_bytes() { return g_kv_host_bytes; }\n',
             'uint64_t qsa_kv_host_bytes() { return g_kv_host_bytes; }\n' + LAZY_KV_API),
        ]),
        ('v/t5/loan-chunk1024-build/generate.cpp', [
            ('#include <vector>\n\n// STRATA_DF2_TAP_DUMP=FILE (research, off by default)',
             '#include <vector>\n\nnamespace strata::core {   // STRATA_KV_HOST_LAZY=1 (layer.cpp, 10 Nov 2026)\n'
             'bool qsa_kv_host_lazy();\nint64_t qsa_kv_host_lazy_cells();\nbool qsa_kv_host_lazy_grow(int64_t cells);\n}\n\n'
             '// STRATA_DF2_TAP_DUMP=FILE (research, off by default)'),
            ('            auto kv_quiesce = adapt_quiesce;\n            if (kvg.on) {   // the elastic K/V: this prompt\'s cells',
             '            auto kv_quiesce = adapt_quiesce;\n'
             '            if (strata::core::qsa_kv_host_lazy() && !strata::core::qsa_kv_host_lazy_grow(n + 256)) {\n'
             '                ' + LAZY_GROW_ERR + '\n            }\n'
             '            if (kvg.on) {   // the elastic K/V: this prompt\'s cells'),
            ('                // the elastic K/V: the window\'s cells and the drafter\'s beyond them\n'
             '                if (kvg.on && p + T + 64 > kvg.cells &&',
             '                if (strata::core::qsa_kv_host_lazy() && p + T + 64 > strata::core::qsa_kv_host_lazy_cells() &&\n'
             '                    !strata::core::qsa_kv_host_lazy_grow(p + T + 64)) {\n'
             '                    ' + LAZY_GROW_ERR + '\n                }\n'
             '                // the elastic K/V: the window\'s cells and the drafter\'s beyond them\n'
             '                if (kvg.on && p + T + 64 > kvg.cells &&'),
            ('if (!kvg_ensure(n_prompt + o.max_new + 64, [] { cudaDeviceSynchronize(); })) return 1;',
             'if (!kvg_ensure(n_prompt + o.max_new + 64, [] { cudaDeviceSynchronize(); })) return 1;\n'
             '        if (!strata::core::qsa_kv_host_lazy_grow(n_prompt + o.max_new + 64)) { ' + LAZY_GROW_ERR + ' }', 3),
        ]),
    ],
    objects=[],
)


# ---------------------------------------------------------------------------------------------------------
# mtp-release: allow the PS5 prompt-workspace release for a mapped MTP drafter (the one guard change of the
# 7 Nov build 4f5a3a38, q38_iq3s_thinking40_release_build.py). Still opt-in: the release runs only with
# STRATA_PS5_SERVE_RELEASE_PREFILL=1 / STRATA_CLI_RELEASE_PREFILL=1. investigations-2026-11-10/11 section 7:
# it frees ~829 MiB of device memory plus ~200 MiB pinned during decode and admits the 768 MiB hot extension;
# keep STRATA_PS5_IQ3S_LM_ADAPTIVE=0 so long prompts stay at chunk 2048 (the 1024 chunk cost the 8K prefill).
PATCHES['mtp-release'] = dict(
    edits=[
        ('v/t5/loan-chunk1024-build/generate.cpp', [
            ('''                if (multi_gpu || !stages.empty() || n_stages != 1 || o.batch != 0 ||
                    o.pipeline_windows > 1 || borrow || o.prefill_head_alias || mtp_room_slots ||
                    use_mtp || !use_df2 || drive.d.remote_count || geni ||
                    g.n_layers != 48 || (g.n_expert != 256 && !iq3s_phase)) {''',
             '''                // 10 Nov (from 4f5a3a38): STRATA_PS5_MTP_MAPPED puts the MTP experts in registered host RAM and
                // disables prompt lending (experts_bytes()==0), so a mapped MTP whose prompt room is empty may use
                // the release too. Every other MTP path is still refused.
                const char* mapped_env = std::getenv("STRATA_PS5_MTP_MAPPED");
                const bool mtp_mapped_release = use_mtp && mapped_env != nullptr &&
                    std::strcmp(mapped_env, "1") == 0 && mtp_room_slots == 0;
                if (multi_gpu || !stages.empty() || n_stages != 1 || o.batch != 0 ||
                    o.pipeline_windows > 1 || borrow || o.prefill_head_alias || mtp_room_slots ||
                    (use_mtp && !mtp_mapped_release) || (!use_df2 && !mtp_mapped_release) ||
                    drive.d.remote_count || geni ||
                    g.n_layers != 48 || (g.n_expert != 256 && !iq3s_phase)) {'''),
        ]),
    ],
    objects=[],
)


# ---------------------------------------------------------------------------------------------------------
# pred-diag: STRATA_PS5_PRED_DIAG=1|2, the output-neutral diagnostic of the GPU-side next-layer prediction
# (investigations-2026-11-10/09-overlap-design.md section 3; patch script and kernel in src/09-overlap/,
# copied next to this file as 09-overlap/). Unset: nothing new is recorded or read.
PATCHES['pred-diag'] = dict(
    edits=[],
    scripts=[('09-overlap/apply_pred_diag.py', ['v/t5/ecap-rank-build/verify.cpp', 'v/t5/tail-build/expert_source.cpp'])],
    add_files=[('09-overlap/ps5-pred-diag.hip', 'v/t5/ecap-rank-build/ps5-pred-diag.hip')],
    extra_objects=[dict(cmd=['/opt/rocm/bin/amdclang++', '-O3', '-std=c++20', '--offload-arch=gfx1013', '-fPIC',
                             '-D__HIP_PLATFORM_AMD__=1', '-x', 'hip', '-c', '{src}', '-o', '{obj}'],
                        src='v/t5/ecap-rank-build/ps5-pred-diag.hip', obj='v/t5/ecap-rank-build/ps5-pred-diag.o',
                        archive=('t5/df2-loan-build', 2))],
    objects=[],
)


# ---------------------------------------------------------------------------------------------------------
# pred-ahead: STRATA_PS5_PRED_AHEAD=N, read-ahead from the GPU's partial-residual prediction of layer L+1
# (investigations-2026-11-10/09-overlap-design.md section 7). Needs pred-diag. Unset: nothing starts.
PATCHES['pred-ahead'] = dict(
    edits=[],
    scripts=[('09-overlap/apply_pred_ahead.py', ['v/t5/ecap-rank-build/verify.cpp', 'v/t5/tail-build/expert_source.cpp'])],
    objects=[],
)


# ---------------------------------------------------------------------------------------------------------
# dense-mmv: STRATA_PS5_DENSE_MMV=1, gfx1013 decode GEMVs for the quantized dense projections and the head
# (investigations-2026-11-10/13-decode-kernels; the patch module lives in 13-decode-kernels/ next to this file).
from importlib import util as _u  # noqa: E402
from pathlib import Path as _P  # noqa: E402
_dmp = _P(__file__).resolve().parent / '13-decode-kernels/dense_mmv_patch.py'
if _dmp.exists():
    _s = _u.spec_from_file_location('dmp', str(_dmp))
    _m = _u.module_from_spec(_s)
    _s.loader.exec_module(_m)
    PATCHES['dense-mmv'] = _m.PATCH


# ---------------------------------------------------------------------------------------------------------
# lazy-trim + hot-soft (10 Nov 2026, robustness for long contexts; both opt-in, need lazy-kv / mtp-release):
#  STRATA_KV_HOST_LAZY_TRIM=1: at a request's admission (GPU idle) the lazy host KV copy gives back what this request
#    does not need (keeps max(INIT, request + 256) rounded up to a step; only when the excess is 2 steps or more).
#  STRATA_PS5_HOT_SOFT=1: a refused hot-extension admission (not enough RAM, e.g. after a long context) no longer stops
#    the engine; the request decodes without the extension and the bounded prediction gate is reopened.
LAZY_TRIM_API = r'''
// STRATA_KV_HOST_LAZY_TRIM=1 (10 Nov 2026): give back the lazy copy above `cells` at a request's admission
bool qsa_kv_host_lazy_trim(int64_t cells) {
#ifdef _WIN32
    (void) cells;
    return true;
#else
    static const bool on = [] { const char* v = std::getenv("STRATA_KV_HOST_LAZY_TRIM"); return v != nullptr && v[0] == '1'; }();
    if (!on || g_lazy_kv.empty()) return true;
    static const int64_t step = lazy_kv_env("STRATA_KV_HOST_LAZY_STEP", 8192, 1024);
    static const int64_t init = lazy_kv_env("STRATA_KV_HOST_LAZY_INIT", 16384, 1024);
    const int64_t want = std::max<int64_t>(init, (cells + step - 1) / step * step);
    if (want >= g_lazy_kv_cells || g_lazy_kv_cells - want < 2 * step) return true;   // nothing worth giving back
    if (cudaDeviceSynchronize() != cudaSuccess) { (void) cudaGetLastError(); return false; }
    uint64_t freed = 0;
    for (auto& c : g_lazy_kv) {
        const int64_t blocks = std::min<int64_t>(c.blocks, (want + c.page_size - 1) / c.page_size);
        for (auto& a : c.arrays) {
            const uint64_t keep = std::min(lazy_kv_page_up((uint64_t) blocks * a.per_block), a.bytes);
            if (keep >= a.registered) continue;
            // one registration per array (see lazy_kv_register): re-register the kept prefix, free the rest
            if (cudaHostUnregister(a.base) != cudaSuccess) { (void) cudaGetLastError(); return false; }
            if (cudaHostRegister(a.base, (size_t) keep, cudaHostRegisterPortable | cudaHostRegisterMapped) != cudaSuccess) {
                (void) cudaGetLastError();
                a.registered = 0;
                return false;
            }
            void* d = nullptr;
            if (cudaHostGetDevicePointer(&d, a.base, 0) != cudaSuccess || d != (void*) a.base) {
                (void) cudaGetLastError();
                (void) cudaHostUnregister(a.base);
                a.registered = 0;
                return false;
            }
            (void) madvise(a.base + keep, (size_t) (a.registered - keep), MADV_DONTNEED);
            freed += a.registered - keep;
            g_kv_host_bytes -= a.registered - keep;
            a.registered = keep;
        }
    }
    g_lazy_kv_cells = want;
    std::fprintf(stderr, "strata: KV streaming: lazy host copy trimmed to %lld cells (-%.0f MiB, %.2f GiB pinned)\n",
                 (long long) want, (double) freed / 1048576.0, (double) g_kv_host_bytes / 1073741824.0);
    return true;
#endif
}
'''
_TRIM_ERR = ('std::printf("ERR the K/V host copy could not be trimmed (STRATA_KV_HOST_LAZY_TRIM)\\n"); '
             'std::fflush(stdout); return 1;')
PATCHES['lazy-trim'] = dict(
    edits=[
        ('base/src/core/layer.cpp', [
            ('// STRATA_KV_HOST_LAZY=1 (10 Nov 2026): the cells every lazy host copy holds, and its growth (see lazy_kv_state_init)\n',
             LAZY_TRIM_API + '// STRATA_KV_HOST_LAZY=1 (10 Nov 2026): the cells every lazy host copy holds, and its growth (see lazy_kv_state_init)\n'),
        ]),
        ('v/t5/loan-chunk1024-build/generate.cpp', [
            ('bool qsa_kv_host_lazy_grow(int64_t cells);\n}\n',
             'bool qsa_kv_host_lazy_grow(int64_t cells);\nbool qsa_kv_host_lazy_trim(int64_t cells);\n}\n'),
            ('''            // the elastic K/V: the outgoing session is parked and this request rewrites every cell from `resume` on,
            // so cells past this prompt's are no longer anyone's - far more than it needs go back to the cache
            if (kvg.on) {''',
             '''            // the elastic K/V: the outgoing session is parked and this request rewrites every cell from `resume` on,
            // so cells past this prompt's are no longer anyone's - far more than it needs go back to the cache
            if (strata::core::qsa_kv_host_lazy() && !strata::core::qsa_kv_host_lazy_trim(n + 256)) { ''' + _TRIM_ERR + ''' }
            if (kvg.on) {'''),
        ]),
    ],
    objects=[],
)
_SOFT = 'const char* hs_=std::getenv("STRATA_PS5_HOT_SOFT"); if (bounded_ahead && hs_ && hs_[0]==\'1\') { demand_ahead_layer_=-1; demand_ahead_closed_=false; }'
PATCHES['hot-soft'] = dict(
    edits=[
        ('v/t5/loan-chunk1024-build/generate.cpp', [
            ('''                if (ps5_decode_hot_bytes && !src.ps5_decode_hot(true,ps5_decode_hot_bytes,err)) {
                    std::printf("ERR PS5 hot extension admit failed: %s\\n",err.c_str());return 1;
                }''',
             '''                if (ps5_decode_hot_bytes && !src.ps5_decode_hot(true,ps5_decode_hot_bytes,err)) {
                    static const bool hot_soft=[]{const char* v=std::getenv("STRATA_PS5_HOT_SOFT");return v && v[0]=='1';}();
                    if (!hot_soft) { std::printf("ERR PS5 hot extension admit failed: %s\\n",err.c_str());return 1; }
                    std::fprintf(stderr,"strata PS5: hot extension not admitted for this request (%s); decoding without it (STRATA_PS5_HOT_SOFT)\\n",err.c_str());
                }'''),
        ]),
        ('v/t5/tail-build/expert_source.cpp', [
            ('        err="hot extension refused by unchanged GTT/device/1280 MiB RAM reserve";return false;',
             '        ' + _SOFT + '\n        err="hot extension refused by unchanged GTT/device/1280 MiB RAM reserve";return false;'),
            ('            std::free(raw);err="hot extension paced first-touch reserve refused";return false;',
             '            ' + _SOFT + '\n            std::free(raw);err="hot extension paced first-touch reserve refused";return false;'),
        ]),
    ],
    objects=[],
)


# ---------------------------------------------------------------------------------------------------------
# pk16-dense / pk16-moe: packed-FP16 prompt GEMMs (investigations-2026-11-10/14-prefill-kernels; module in
# 14-prefill-kernels/ next to this file). Opt-in: STRATA_PS5_PK16=1|2, STRATA_PS5_PK16_MOE=1.
_pk = _P(__file__).resolve().parent / '14-prefill-kernels/pk16_patch.py'
if _pk.exists():
    _s2 = _u.spec_from_file_location('pk16', str(_pk))
    _m2 = _u.module_from_spec(_s2)
    _s2.loader.exec_module(_m2)
    PATCHES.update(_m2.PATCHES)


# ---------------------------------------------------------------------------------------------------------
# shexp-mmv / expert-down / hc-v2 (investigations-2026-11-10/13; modules in 13-decode-kernels/), all opt-in:
# STRATA_PS5_SHEXP_MMV=1, STRATA_PS5_EXPERT_DOWN=1, STRATA_PS5_HC_V2=1. shexp-mmv and expert-down need dense-mmv first.
for _name, _file in (('shexp-mmv', 'shexp_mmv_patch.py'), ('expert-down', 'expert_down_patch.py'), ('hc-v2', 'hc_v2_patch.py')):
    _f = _P(__file__).resolve().parent / '13-decode-kernels' / _file
    if _f.exists():
        _s3 = _u.spec_from_file_location(_name.replace('-', '_'), str(_f))
        _m3 = _u.module_from_spec(_s3)
        _s3.loader.exec_module(_m3)
        PATCHES[_name] = _m3.PATCH


# ---------------------------------------------------------------------------------------------------------
# pk16-dense2 (11 Nov 2026): pk16-dense with a kernel choice per GEMM class, so the FP32-accumulating twin
# (strata_ps5_fm32_*, pk16_gemm.hip "tile32": exact FP16 products, FP32 sums) can replace the packed-FP16
# tiles (FP16 partial sums, rel RMS 8.4e-4) where precision matters. Use INSTEAD of pk16-dense.
#   STRATA_PS5_PK16=1|2            as before (1: FP16 GEMMs + hyper-connection BF16 shapes; 2: every BF16 GEMM)
#   STRATA_PS5_PK16_HC=0|1|2       the hyper-connection BF16 shapes: 0 the path before, 1 packed FP16, 2 fm32
#   STRATA_PS5_PK16_F16=0|1|2      the FP16 prompt GEMMs (dequantized projections, shared expert, PLE)
#   STRATA_PS5_PK16_BF16=0|1|2     the other BF16 GEMMs (router, indexer, ssm alpha/beta, shared gate, PLE key/value)
# A class knob that is unset follows STRATA_PS5_PK16.
if 'pk16-dense' in PATCHES:
    _GEMM2_DECL = r'''
// 10-11 Nov 2026, opt-in (pk16_gemm.hip, investigations-2026-11-10/14): STRATA_PS5_PK16=1|2 and, per GEMM class,
// STRATA_PS5_PK16_HC / _F16 / _BF16 = 0 (the path before) | 1 (packed FP16, FP16 partial sums) | 2 (fm32: FP16
// operands, FP32 accumulation). A class knob that is unset follows STRATA_PS5_PK16.
extern "C" bool strata_ps5_pk16_f16(const uint16_t*,const uint16_t*,float*,int64_t,int64_t,int64_t,int64_t,float,void*);
extern "C" bool strata_ps5_pk16_bf16(const uint16_t*,const uint16_t*,float*,int64_t,int64_t,int64_t,int64_t,float,void*);
extern "C" bool strata_ps5_fm32_f16(const uint16_t*,const uint16_t*,float*,int64_t,int64_t,int64_t,int64_t,float,void*);
extern "C" bool strata_ps5_fm32_bf16(const uint16_t*,const uint16_t*,float*,int64_t,int64_t,int64_t,int64_t,float,void*);
static int ps5_pk16_mode() {
    static const int m = [] { const char* v = std::getenv("STRATA_PS5_PK16"); return v ? std::atoi(v) : 0; }();
    return m;
}
static int ps5_pk16_sel(const char* name, int legacy) { const char* v = std::getenv(name); return v ? std::atoi(v) : legacy; }
static int ps5_pk16_hc() { static const int k = ps5_pk16_sel("STRATA_PS5_PK16_HC", ps5_pk16_mode() >= 1 ? 1 : 0); return k; }
static int ps5_pk16_f16k() { static const int k = ps5_pk16_sel("STRATA_PS5_PK16_F16", ps5_pk16_mode() >= 1 ? 1 : 0); return k; }
static int ps5_pk16_bfk() { static const int k = ps5_pk16_sel("STRATA_PS5_PK16_BF16", ps5_pk16_mode() >= 2 ? 1 : 0); return k; }
static int ps5_pk16_bf16_kernel(int64_t N, int64_t K) {
    const bool hc = (N == 320 && K == 10240) || (N == 10240 && K == 320) || (N == 4 && K == 10240);
    return hc ? ps5_pk16_hc() : ps5_pk16_bfk();
}
'''
    _old = PATCHES['pk16-dense']
    _e = _old['edits'][0][1]
    PATCHES['pk16-dense2'] = dict(
        edits=[(_old['edits'][0][0], [
            (_e[0][0], _e[0][0] + _GEMM2_DECL),
            (_e[1][0], _e[1][0] +
             '    {const int pk=ps5_pk16_bf16_kernel(N,K);\n'
             '     if(pk&&!f16_io_&&!x_f16&&ldx==0&&(pk==2?strata_ps5_fm32_bf16(X,W,Y,T,N,K,ldy,beta,stream_)\n'
             '                                            :strata_ps5_pk16_bf16(X,W,Y,T,N,K,ldy,beta,stream_)))return;}\n'),
            (_e[2][0],
             '    {const int pk = ps5_pk16_f16k();\n'
             '     if (pk && !f16_io_ && (pk == 2 ? strata_ps5_fm32_f16(X, W, Y, T, N, K, ldy, beta, stream_)\n'
             '                                    : strata_ps5_pk16_f16(X, W, Y, T, N, K, ldy, beta, stream_))) return;}\n'
             + _e[2][0]),
        ])],
        add_files=_old['add_files'], extra_objects=_old['extra_objects'], objects=[],
    )


# ---------------------------------------------------------------------------------------------------------
# pred-minw (11 Nov 2026; needs pred-ahead): STRATA_PS5_PRED_AHEAD_MINW=<thousandths> replaces the read-ahead rule by
# "some row gives the expert at least this weight", largest weight first (still at most STRATA_PS5_PRED_AHEAD reads).
# Offline on the 10 Nov diagnostic (15,181 layers): weight >= 0.12, cap 4: 1.64 reads/layer, precision 0.725, coverage
# 0.405; the rank rule at cap 4: 1.56 / 0.698 / 0.370. Unset: the rules of pred-ahead, unchanged.
PATCHES['pred-minw'] = dict(
    edits=[
        ('v/t5/tail-build/expert_source.cpp', [
            ('const char* pa_rule_name(int rule) {',
             '// 11 Nov: STRATA_PS5_PRED_AHEAD_MINW=<thousandths>: keep the experts some row gives at least this weight\n'
             'float pa_minw() {\n'
             '    static const float v = [] {\n'
             '        const char* e = std::getenv("STRATA_PS5_PRED_AHEAD_MINW");\n'
             '        const int n = e != nullptr ? std::atoi(e) : 0;\n'
             '        return n > 0 && n < 1000 ? (float) n / 1000.0f : 0.0f;\n'
             '    }();\n'
             '    return v;\n'
             '}\n'
             'const char* pa_rule_name(int rule) {'),
            ('        const bool keep = rule == kPaRank4 ? cbr[q] <= 4 : rule == kPaWeight10 ? cw[q] >= 0.10f : cbr[q] <= 2;\n',
             '        const bool keep = pa_minw() > 0.0f ? cw[q] >= pa_minw()\n'
             '                        : rule == kPaRank4 ? cbr[q] <= 4 : rule == kPaWeight10 ? cw[q] >= 0.10f : cbr[q] <= 2;\n'),
            ('    std::sort(ord, ord + m, [&](int a, int b) {\n'
             '        return csc[a] != csc[b] ? csc[a] > csc[b] : cbr[a] != cbr[b] ? cbr[a] < cbr[b] : ce[a] < ce[b];\n',
             '    std::sort(ord, ord + m, [&](int a, int b) {\n'
             '        if (pa_minw() > 0.0f && cw[a] != cw[b]) return cw[a] > cw[b];\n'
             '        return csc[a] != csc[b] ? csc[a] > csc[b] : cbr[a] != cbr[b] ? cbr[a] < cbr[b] : ce[a] < ce[b];\n'),
        ]),
    ],
    objects=[],
)


# ---------------------------------------------------------------------------------------------------------
# logits-pos: STRATA_DUMP_LOGITS_WINDOWS=<prefix> writes the logits of the accepted row of chosen
# decode windows, so two arms can be compared after the first token (Spec 09: the first-token probe
# cannot see a kernel that only degrades later).  Opt-in: unset, nothing is written.
#   STRATA_DUMP_LOGITS_WINDOWS=auto | 1,2,4,8,16,32,64,128,256
LOGITS_POS_DECL = r"""
// 11 Nov 2026, opt-in (Spec 09): STRATA_DUMP_LOGITS_WINDOWS=<prefix> writes the logits of the accepted
// row of the listed decode windows to <prefix>.<window> as raw float32; the list is
// STRATA_DUMP_LOGITS_AT (default 1,2,4,8,16,32,64,128,256).  Unset prefix: nothing is written.
static bool logits_pos_wanted(int window) {
    static const std::vector<int> list = [] {
        std::vector<int> v;
        const char* e = std::getenv("STRATA_DUMP_LOGITS_AT");
        const std::string s = e != nullptr ? std::string(e) : std::string("auto");
        if (s.empty() || s == "auto") return std::vector<int>{1, 2, 4, 8, 16, 32, 64, 128, 256};
        size_t at = 0;
        while (at < s.size()) {
            const size_t comma = s.find(',', at);
            const std::string item = s.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
            const long long n = std::atoll(item.c_str());
            if (n > 0 && n < 1000000) v.push_back((int) n);
            if (comma == std::string::npos) break;
            at = comma + 1;
        }
        return v;
    }();
    return std::find(list.begin(), list.end(), window) != list.end();
}
static void logits_pos_dump(const strata::core::Verifier& v, int row, int window) {
    static const char* prefix = std::getenv("STRATA_DUMP_LOGITS_WINDOWS");
    if (prefix == nullptr || !logits_pos_wanted(window)) return;
    std::vector<float> out((size_t) v.vocab());
    if (!v.copy_logits(row, out.data())) return;
    const std::string path = std::string(prefix) + "." + std::to_string(window);
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr || std::fwrite(out.data(), sizeof(float), out.size(), f) != out.size())
        std::fprintf(stderr, "strata serve: STRATA_DUMP_LOGITS_WINDOWS: cannot write %s\n", path.c_str());
    if (f != nullptr) std::fclose(f);
}
"""

_ANCHOR_INC = '#include <vector>\n\nnamespace strata::core {   // STRATA_KV_HOST_LAZY=1 (layer.cpp, 10 Nov 2026)'
_ANCHOR_DONE = '\n                if (from_sfx) { ++sfx_windows; sfx_drafts += T - 1; sfx_ok += a; }'
_ANCHOR_DONE_SERVE = '\n            if (from_sfx) { ++sfx_windows; sfx_drafts += T - 1; sfx_ok += a; }'
PATCHES['logits-pos'] = dict(
    edits=[
        ('v/t5/loan-chunk1024-build/generate.cpp', [
            (_ANCHOR_INC, '#include <vector>\n' + LOGITS_POS_DECL +
             '\nnamespace strata::core {   // STRATA_KV_HOST_LAZY=1 (layer.cpp, 10 Nov 2026)'),
            (_ANCHOR_DONE,
             '\n                logits_pos_dump(ver, a, (int) rounds + 1);   // STRATA_DUMP_LOGITS_WINDOWS (Spec 09)'
             + _ANCHOR_DONE),
            (_ANCHOR_DONE_SERVE,
             '\n            logits_pos_dump(ver, a, (int) rounds + 1);   // STRATA_DUMP_LOGITS_WINDOWS (Spec 09)'
             + _ANCHOR_DONE_SERVE),
        ]),
    ],
    objects=[],
)

# ---------------------------------------------------------------------------------------------------------
# hot-fallback: STRATA_PS5_HOT_FALLBACK=1.  A decode-only hot extension larger than the 768 MiB cap
# (STRATA_PS5_IQ3S_LARGE_HOT=1 + STRATA_PS5_DECODE_HOT_MIB=1024..2304) is admitted after each prompt,
# and its admission can be refused when GTT or the RAM reserve says no.  With the fallback, the engine
# then retries at 768 MiB and, if that too is refused, keeps the old soft path.  Without the variable
# (or at <=768 MiB) the call site is unchanged.
# Measured reason (11 Nov 2026, 64K prompt, Q1280): the refused arm decoded 27.74 t/s and read 117
# MB/token, against 28.98 t/s at 768 MiB -- a refused big extension is worse than no upgrade.
PATCHES['hot-fallback'] = dict(
    edits=[
        ('v/t5/loan-chunk1024-build/generate.cpp', [
            ('                if (ps5_decode_hot_bytes && !src.ps5_decode_hot(true,ps5_decode_hot_bytes,err)) {\n'
             '                    static const bool hot_soft=[]{const char* v=std::getenv("STRATA_PS5_HOT_SOFT");return v && v[0]==\'1\';}();\n'
             '                    if (!hot_soft) { std::printf("ERR PS5 hot extension admit failed: %s\\n",err.c_str());return 1; }\n'
             '                    std::fprintf(stderr,"strata PS5: hot extension not admitted for this request (%s); decoding without it (STRATA_PS5_HOT_SOFT)\\n",err.c_str());\n'
             '                }\n',
             '                if (ps5_decode_hot_bytes) {\n'
             '                    static const bool hot_soft=[]{const char* v=std::getenv("STRATA_PS5_HOT_SOFT");return v && v[0]==\'1\';}();\n'
             '                    static const bool hot_fallback=[]{const char* v=std::getenv("STRATA_PS5_HOT_FALLBACK");return v && v[0]==\'1\';}();\n'
             '                    const uint64_t hot_fb_bytes=std::min<uint64_t>(ps5_decode_hot_bytes,768ull<<20);\n'
             '                    bool hot_ok=src.ps5_decode_hot(true,ps5_decode_hot_bytes,err);\n'
             '                    if (!hot_ok && hot_fallback && hot_fb_bytes<ps5_decode_hot_bytes) {\n'
             '                        std::fprintf(stderr,"strata PS5: hot extension %llu MiB refused (%s); retrying at %llu MiB (STRATA_PS5_HOT_FALLBACK)\\n",\n'
             '                                     (unsigned long long)(ps5_decode_hot_bytes>>20),err.c_str(),(unsigned long long)(hot_fb_bytes>>20));\n'
             '                        err.clear();\n'
             '                        hot_ok=src.ps5_decode_hot(true,hot_fb_bytes,err);\n'
             '                    }\n'
             '                    if (!hot_ok) {\n'
             '                        if (!hot_soft) { std::printf("ERR PS5 hot extension admit failed: %s\\n",err.c_str());return 1; }\n'
             '                        std::fprintf(stderr,"strata PS5: hot extension not admitted for this request (%s); decoding without it (STRATA_PS5_HOT_SOFT)\\n",err.c_str());\n'
             '                    }\n'
             '                }\n'),
        ]),
    ],
    objects=[],
)
# ---------------------------------------------------------------------------------------------------------
# logits-req: one dump directory per request and request-local window numbers, so a 20-prompt rate
# gate runs on one server (Spec 09).  Set STRATA_DUMP_LOGITS_SPLIT_REQUESTS=1 with
# STRATA_DUMP_LOGITS_WINDOWS=<dir>: request N writes <dir>/r<N>/w.<window>, window counted from 1.
# Unset either variable: the logits-pos behaviour is unchanged.
# Build order: logits-pos first, then logits-req.
PATCHES['logits-req'] = dict(
    edits=[
        ('v/t5/loan-chunk1024-build/generate.cpp', [
            ('static void logits_pos_dump(const strata::core::Verifier& v, int row, int window) {\n'
             '    static const char* prefix = std::getenv("STRATA_DUMP_LOGITS_WINDOWS");\n'
             '    if (prefix == nullptr || !logits_pos_wanted(window)) return;\n',
             'static int g_logits_req = 0;        // logits-req: the serve loop\'s request index\n'
             'static int64_t g_logits_rounds0 = 0;   // logits-req: the round count this request started at\n'
             'static void logits_pos_dump(const strata::core::Verifier& v, int row, int window, int64_t round0 = 0) {\n'
             '    static const char* prefix = std::getenv("STRATA_DUMP_LOGITS_WINDOWS");\n'
             '    static const bool split = [] {\n'
             '        const char* v = std::getenv("STRATA_DUMP_LOGITS_SPLIT_REQUESTS");\n'
             '        return v != nullptr && v[0] == \'1\';\n'
             '    }();\n'
             '    if (prefix == nullptr) return;\n'
             '    int local = window;   // a split dump numbers the windows from this request\'s first one\n'
             '    if (split) local = (int) ((int64_t) window - round0);\n'
             '    if (local < 1 || !logits_pos_wanted(local)) return;\n'),
            ('    if (!v.copy_logits(row, out.data())) return;\n'
             '    const std::string path = std::string(prefix) + "." + std::to_string(window);\n',
             '    if (!v.copy_logits(row, out.data())) return;\n'
             '    std::string path;\n'
             '    if (split) {\n'
             '        const std::string dir = std::string(prefix) + "/r" + std::to_string(g_logits_req);\n'
             '        std::error_code ec;\n'
             '        std::filesystem::create_directories(dir, ec);\n'
             '        if (ec) std::fprintf(stderr, "strata serve: STRATA_DUMP_LOGITS_SPLIT_REQUESTS: cannot make %s\\n", dir.c_str());\n'
             '        path = dir + "/w." + std::to_string(local);\n'
             '    } else {\n'
             '        path = std::string(prefix) + "." + std::to_string(window);\n'
             '    }\n'),
            ('            const int64_t rounds_at_start = rounds;\n',
             '            ++g_logits_req;   // logits-req: this request\'s dump directory\n'
             '            g_logits_rounds0 = rounds;\n'
             '            const int64_t rounds_at_start = rounds;\n'),
            ('\n                logits_pos_dump(ver, a, (int) rounds + 1);   // STRATA_DUMP_LOGITS_WINDOWS (Spec 09)'
             '\n                if (from_sfx) { ++sfx_windows; sfx_drafts += T - 1; sfx_ok += a; }',
             '\n                logits_pos_dump(ver, a, (int) rounds + 1, g_logits_rounds0);   // STRATA_DUMP_LOGITS_WINDOWS (Spec 09)'
             '\n                if (from_sfx) { ++sfx_windows; sfx_drafts += T - 1; sfx_ok += a; }'),
        ]),
    ],
    objects=[],
)


# ---------------------------------------------------------------------------------------------------------
# round-2 spec 01 (11 Nov 2026): the MTP drafter (01-gpu-drafter/mtp_draft_patch.py), all opt-in:
# mtp-nogate (STRATA_PS5_MTP_NOGATE=1), mtp-sl (STRATA_PS5_MTP_SL=<ids file>, needs dense-mmv first),
# mtp-hcv2 (STRATA_PS5_MTP_HCV2=1, needs hc-v2), mtp-depthgate (STRATA_PS5_SPEC_MIN_P_DEPTH / _KEEP_STOP).
# The module sits next to this file (ps5/01-gpu-drafter/); on the console it is 01-gpu-drafter/ beside the builder.
_gd = _P(__file__).resolve().parent / '01-gpu-drafter/mtp_draft_patch.py'
if _gd.exists():
    _s9 = _u.spec_from_file_location('mtp_draft_patch', str(_gd))
    _m9 = _u.module_from_spec(_s9)
    _s9.loader.exec_module(_m9)
    # r12gd needs these three; mtp-depthgate stays in the module (load it by name for the gating experiment).
    for _k in ('mtp-nogate', 'mtp-sl', 'mtp-hcv2'):
        PATCHES[_k] = _m9.PATCHES[_k]

# ---------------------------------------------------------------------------------------------------------
# round-2 spec 02 (11 Nov 2026): bytes per token (02-bytes-per-token/bpt_patch.py), all opt-in:
# route-trace (STRATA_PS5_ROUTE_TRACE=<file>), route-trace-w (STRATA_PS5_ROUTE_TRACE_W=1),
# hot-adaptive (STRATA_PS5_HOT_ADAPTIVE=1), cache-shape (STRATA_PS5_CF_SHAPE=2, gated by gate G2).
# route-trace must come before route-trace-w.
_bpt = _P(__file__).resolve().parent / '02-bytes-per-token/bpt_patch.py'
if _bpt.exists():
    _sb = _u.spec_from_file_location('bpt_patch', str(_bpt))
    _mb = _u.module_from_spec(_sb)
    _sb.loader.exec_module(_mb)
    PATCHES.update(_mb.PATCHES)


# ---------------------------------------------------------------------------------------------------------
# strata-ps5 repository (28 Nov 2026): the loaders below were appended to the console copy of this file on
# 11-13 Nov 2026 (as each module's own docstring describes) but never copied back to the PC. They are restored
# here so that one builder knows every patch of the served engines r39 / r41. Each module is loaded only if its
# folder sits next to this file, exactly as on the console.
def _load_module(_rel, _modname):
    _f = _P(__file__).resolve().parent / _rel
    if not _f.exists():
        return None
    _s = _u.spec_from_file_location(_modname, str(_f))
    _m = _u.module_from_spec(_s)
    _s.loader.exec_module(_m)
    return _m


for _rel, _modname in (('04-layer-fixed-costs/lf_patch.py', 'lf_patch'),             # lf-prof lf-router lf-hc3 lf-host
                       ('05-long-context-decode/long_ctx_patch.py', 'long_ctx'),    # qsa-attn kv-direct hot-adapt
                       ('06-turns/turns_patches.py', 'tp06'),                       # turn-fold prefill-keep turn-trace
                       ('n12-exact/exact_patch.py', 'exact_patch')):                # spill-pool ... mtp-sl-iq4xs
    _mod = _load_module(_rel, _modname)
    if _mod is not None:
        PATCHES.update(_mod.PATCHES)


# strata-ps5 (1 Dec 2026): patches ported or adapted from upstream Strata (after ffa80d7) and project-maya, one
# module per area (15-upstream/README.md). A name that already exists is an error, not a silent replacement.
for _rel, _modname in (('15-upstream/up_kernels.py', 'up_kernels'),    # IQ sign expansion, small HIP kernels
                       ('15-upstream/up_draft.py', 'up_draft'),        # drafting rule, robustness fixes
                       ('15-upstream/up_read.py', 'up_read'),          # SSD read scheduling, per-miss readiness
                       ('15-upstream/up_cache.py', 'up_cache')):       # cache admission, hot keep, 16 KiB blobs
    _mod = _load_module(_rel, _modname)
    if _mod is not None:
        _dup = sorted(set(_mod.PATCHES) & set(PATCHES))
        assert not _dup, f'{_rel}: patch names already defined: {_dup}'
        PATCHES.update(_mod.PATCHES)
