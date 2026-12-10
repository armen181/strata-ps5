"""Spec 02 (round 2) patches for q38_variant_build.py (11 Nov 2026). All opt-in; unset = the engine as before.

  route-trace     STRATA_PS5_ROUTE_TRACE=<file>   the RTR1 routing trace (bpt_trace.py reads it)       expert_source.cpp
  route-trace-w   STRATA_PS5_ROUTE_TRACE_W=1      + router weights (needs STRATA_DOORBELL_STORE=1)     verify.cpp + expert_source.cpp
  hot-adaptive    STRATA_PS5_HOT_ADAPTIVE=1       size the decode hot extension to what fits            expert_source.cpp
  cache-shape     STRATA_PS5_CF_SHAPE=2           (count - 0.5) / age^2 eviction score                  demand_slots.hpp

Order on the q38_variant_build.py command line: after the r9 list; route-trace before route-trace-w. Every anchor
was checked against ps5/engine-src/r9 by check_patches.py (each occurs exactly once at its turn).
Install: copy this folder next to q38_variant_build.py as 02-bytes-per-token/ and append to q38_variant_patches.py:

    _bpt = _P(__file__).resolve().parent / '02-bytes-per-token/bpt_patch.py'
    if _bpt.exists():
        _s9 = _u.spec_from_file_location('bpt_patch', str(_bpt))
        _m9 = _u.module_from_spec(_s9)
        _s9.loader.exec_module(_m9)
        PATCHES.update(_m9.PATCHES)
"""

ES = 'v/t5/tail-build/expert_source.cpp'
VC = 'v/t5/ecap-rank-build/verify.cpp'
DS = 'v/t5/tail-build/include/strata/core/demand_slots.hpp'

# --------------------------------------------------------------------------------------------- route-trace (core)
RT_CORE = r'''// ---- Spec 02 (round 2), STRATA_PS5_ROUTE_TRACE=<file> (opt-in, measurement only). A compact routing trace, format
// RTR1 (ps5/improvement-specs-round2-2026-11-11/src/02-bytes-per-token/bpt_trace.py): per verify window and layer the
// rows routed after ECAP and the demanded keys with their cache outcome and victim; every read-ahead reservation and
// completion; the slot table at each request start and when the hot extension is admitted or released. Records are
// appended under demand_mu_, so the file order is the order of the cache mutations; the buffer is written at each
// window start. The file must not exist yet. Unset: one static branch per hook, nothing is recorded.
int tail_skip_rank();
namespace {
struct Ps5RouteTrace {
    std::FILE* f = nullptr;
    bool opened = false, failed = false;
    std::vector<uint8_t> buf;
    uint32_t window = 0, request = 0;
};
Ps5RouteTrace g_rt;
thread_local const int32_t* g_rt_ids = nullptr;   // the rows of the layer being planned (expert_pool_dispatch_multi)
thread_local int g_rt_ntok = 0, g_rt_k = 0;
bool ps5_rt_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PS5_ROUTE_TRACE");
        return v != nullptr && v[0] != '\0';
    }();
    return on;
}
void rt_u8(uint8_t v) { g_rt.buf.push_back(v); }
void rt_u16(uint16_t v) { g_rt.buf.push_back((uint8_t) v); g_rt.buf.push_back((uint8_t) (v >> 8)); }
void rt_u32(uint32_t v) { for (int i = 0; i < 4; ++i) g_rt.buf.push_back((uint8_t) (v >> (8 * i))); }
void rt_flush() {
    if (g_rt.f == nullptr || g_rt.buf.empty()) return;
    if (std::fwrite(g_rt.buf.data(), 1, g_rt.buf.size(), g_rt.f) != g_rt.buf.size() || std::fflush(g_rt.f) != 0) {
        g_rt.failed = true;
        std::fprintf(stderr, "strata: STRATA_PS5_ROUTE_TRACE: write failed; recording stopped\n");
    }
    g_rt.buf.clear();
}
bool rt_live() { return g_rt.opened && !g_rt.failed; }
// The first hook of a run opens the file and writes the header. Callers hold demand_mu_.
bool ps5_rt_open(const uint64_t* blob, int64_t n_layers, int64_t n_expert) {
    if (g_rt.opened) return !g_rt.failed;
    g_rt.opened = true;
    std::string path = std::getenv("STRATA_PS5_ROUTE_TRACE");   // "%p" becomes the process id (one file per server start)
    if (const size_t at = path.find("%p"); at != std::string::npos) path.replace(at, 2, std::to_string((long long) getpid()));
    if (n_layers != 48 || n_expert != 512 || (g_rt.f = std::fopen(path.c_str(), "wbx")) == nullptr) {
        g_rt.failed = true;
        std::fprintf(stderr, "strata: STRATA_PS5_ROUTE_TRACE=%s refused: the file must not exist yet, and the model "
                             "must have 48 layers of 512 experts\n", path.c_str());
        return false;
    }
    const char* ec = std::getenv("STRATA_PS5_VERIFY_ECAP");
    const uint8_t magic[4] = {'R', 'T', 'R', '1'};
    g_rt.buf.insert(g_rt.buf.end(), magic, magic + 4);
    rt_u16(1); rt_u16((uint16_t) n_layers); rt_u16((uint16_t) n_expert); rt_u8(10);
    rt_u8((uint8_t) tail_skip_rank()); rt_u8((uint8_t) (ec != nullptr ? std::atoi(ec) : 0)); rt_u8(0);
    for (int64_t l = 0; l < n_layers; ++l) rt_u32((uint32_t) blob[l]);
    rt_u16(0);   // GPU-resident keys are not listed: the 'L' demand lists already leave them out
    std::fprintf(stderr, "strata: STRATA_PS5_ROUTE_TRACE=%s: recording every verify window's routing, cache outcomes "
                         "and read-ahead (RTR1, about 3 MB per 1,000 tokens); outputs unchanged\n", path.c_str());
    return true;
}
void ps5_rt_rows(const int32_t* ids, int n_tok, int k) { g_rt_ids = ids; g_rt_ntok = n_tok; g_rt_k = k; }
void ps5_rt_request(bool reset) {
    if (!rt_live()) return;
    rt_u8('Q'); rt_u32(g_rt.request++); rt_u8(reset ? 1 : 0);
}
void ps5_rt_snapshot(const detail::DemandSlots& s, uint8_t reason) {
    if (!rt_live()) return;
    rt_u8('S'); rt_u8(reason); rt_u32((uint32_t) s.size());
    for (size_t q = 0; q < s.size(); ++q) {
        const auto& x = s.slot(q);
        rt_u32((uint32_t) x.capacity);
        rt_u16(x.owner == detail::DemandSlots::none || x.owner > 0xFFFE ? (uint16_t) 0xFFFF : (uint16_t) x.owner);
    }
    rt_flush();
}
void ps5_rt_window() {
    if (!rt_live()) return;
    rt_flush();   // the records of the window before
    rt_u8('W'); rt_u32(g_rt.window++); rt_u8(255);
}
void ps5_rt_layer(int64_t layer, int64_t n_expert, const int32_t* experts, size_t n, const uint8_t* st,
                  const uint16_t* vic) {
    if (!rt_live()) return;
    const int nt = g_rt_ids != nullptr && g_rt_k == 10 ? g_rt_ntok : 0;
    rt_u8('L'); rt_u8((uint8_t) layer); rt_u8((uint8_t) nt);
    for (int i = 0; i < nt * 10; ++i) rt_u16((uint16_t) g_rt_ids[i]);
    rt_u16((uint16_t) n);
    for (size_t j = 0; j < n; ++j) {
        rt_u16((uint16_t) (layer * n_expert + experts[j]));
        rt_u8(st[j]);
        rt_u16(vic[j]);
    }
}
void ps5_rt_ahead(int64_t layer, size_t limit, const int32_t* cand, size_t n, const uint16_t* res, const uint16_t* vic,
                  size_t nres) {
    if (!rt_live()) return;
    const size_t nc = std::min<size_t>(n, 160);
    rt_u8('A'); rt_u8((uint8_t) layer); rt_u8((uint8_t) limit); rt_u16((uint16_t) nc);
    for (size_t j = 0; j < nc; ++j) rt_u16((uint16_t) cand[j]);
    rt_u8((uint8_t) nres);
    for (size_t j = 0; j < nres; ++j) { rt_u16(res[j]); rt_u16(vic[j]); }
}
void ps5_rt_ahead_done(int64_t layer, bool ok, uint64_t us) {
    if (!rt_live()) return;
    rt_u8('a'); rt_u8((uint8_t) layer); rt_u8(ok ? 1 : 0); rt_u32((uint32_t) std::min<uint64_t>(us, 0xFFFFFFFFull));
}
}  // namespace
'''

_DH = 'bool FileExpertSource::ps5_decode_hot(bool enable,uint64_t requested,std::string& err) {'

PATCHES = {}
PATCHES['route-trace'] = dict(
    edits=[(ES, [
        # E1: the recorder, before ps5_decode_hot (after gtt-limit's ps5_env_mib); all hooks come later in the file
        (_DH, RT_CORE + _DH),
        # E2: slot table after the hot extension is released (demand_mu_ held since the function start)
        ('        std::free(ps5_hot.host);\n',
         '        std::free(ps5_hot.host);\n'
         '        if (ps5_rt_on()) ps5_rt_snapshot(demand_slots_,2);   // STRATA_PS5_ROUTE_TRACE\n'),
        # E3: slot table after the hot extension is admitted
        ('    demand_slots_=std::move(planned);\n',
         '    demand_slots_=std::move(planned);\n'
         '    if (ps5_rt_on()) ps5_rt_snapshot(demand_slots_,1);   // STRATA_PS5_ROUTE_TRACE\n'),
        # E4: the request boundary and the slot table (before the frequency reset, whatever its setting)
        ('void FileExpertSource::demand_cache_request() {\n    static const bool reset = [] {\n',
         'void FileExpertSource::demand_cache_request() {\n'
         '    if (ps5_rt_on() && demand_active_) {   // STRATA_PS5_ROUTE_TRACE: the request boundary and the slot table\n'
         '        std::unique_lock<std::mutex> lk(demand_mu_);\n'
         '        demand_ahead_cv_.wait(lk, [&] { return demand_ahead_pending_.empty(); });\n'
         '        if (ps5_rt_open(layer_blob_bytes_.data(), n_layers_, n_expert_)) {\n'
         '            const char* rv = std::getenv("STRATA_PS5_REQUEST_FREQ_RESET");\n'
         '            ps5_rt_request(rv != nullptr && std::strcmp(rv, "1") == 0);\n'
         '            ps5_rt_snapshot(demand_slots_, 0);\n'
         '        }\n'
         '    }\n'
         '    static const bool reset = [] {\n'),
        # E5: window start (demand_mu_ held, pending read-ahead drained)
        ('    demand_slots_.begin_window();\n    ps5_pred_ahead_report(',
         '    demand_slots_.begin_window();\n'
         '    if (ps5_rt_on() && ps5_rt_open(layer_blob_bytes_.data(), n_layers_, n_expert_)) ps5_rt_window();   // STRATA_PS5_ROUTE_TRACE\n'
         '    ps5_pred_ahead_report('),
        # E6: retain_demands_impl - per demanded key: its outcome and victim
        ('        std::lock_guard<std::mutex> lock(demand_mu_);\n        demand_ahead_layer_=layer;\n',
         '        std::lock_guard<std::mutex> lock(demand_mu_);\n        demand_ahead_layer_=layer;\n'
         '        const bool ps5rt=ps5_rt_on();   // STRATA_PS5_ROUTE_TRACE: this layer\'s outcome per demanded key\n'
         '        uint8_t ps5rt_st[256]; uint16_t ps5rt_vic[256];\n'
         '        if (ps5rt) for (size_t j=0;j<n && j<256;++j) { ps5rt_st[j]=1; ps5rt_vic[j]=0xFFFF; }\n'),
        # E7: a hit (4 when it is a landed read-ahead)
        ('            if (hit != detail::DemandSlots::none) {\n                ++demand_hits_;\n',
         '            if (hit != detail::DemandSlots::none) {\n'
         '                if (ps5rt && j<256) ps5rt_st[j]=demand_ahead_mark_[i] ? 4 : 0;\n'
         '                ++demand_hits_;\n'),
        # E8: joined a read-ahead in flight
        ('                    pending[j]=joined[j]=1; joined_keys.push_back(i);\n'
         '                    ++demand_ahead_joined_;\n',
         '                    pending[j]=joined[j]=1; joined_keys.push_back(i);\n'
         '                    ++demand_ahead_joined_;\n'
         '                    if (ps5rt && j<256) ps5rt_st[j]=2;\n'),
        # E9: a read: the victim, or a spill
        ('            const size_t q = demand_slots_.reserve(i,bytes,&victim);\n'
         '            if (q == detail::DemandSlots::none) { ++demand_spills_; continue; }\n',
         '            const size_t q = demand_slots_.reserve(i,bytes,&victim);\n'
         '            if (q == detail::DemandSlots::none) { ++demand_spills_; if (ps5rt && j<256) ps5rt_st[j]=3; continue; }\n'
         '            if (ps5rt && j<256) ps5rt_vic[j]=victim==detail::DemandSlots::none ? (uint16_t)0xFFFF : (uint16_t)victim;\n'),
        # E10: the record, still under the lock
        ('        }\n    }\n    if (plan) {\n        // A spill/invalid alias cannot silently fall back after publishing a plan.\n',
         '        }\n'
         '        if (ps5rt) ps5_rt_layer(layer,n_expert_,experts,std::min<size_t>(n,256),ps5rt_st,ps5rt_vic);   // STRATA_PS5_ROUTE_TRACE\n'
         '    }\n    if (plan) {\n        // A spill/invalid alias cannot silently fall back after publishing a plan.\n'),
        # E11: the dispatch hands the window rows to the recorder for this layer's planning call
        ('            bool ok = P.demand_split\n'
         '                          ? d.src->retain_demands_split(d.layers, demand_ids, demand_n, ready_plan, first_ready)\n'
         '                          : d.src->retain_demands_planned(d.layers, demand_ids, demand_n, ready_plan);\n',
         '            if (ps5_rt_on()) ps5_rt_rows(ids, (int) n_tok, (int) k);   // STRATA_PS5_ROUTE_TRACE\n'
         '            bool ok = P.demand_split\n'
         '                          ? d.src->retain_demands_split(d.layers, demand_ids, demand_n, ready_plan, first_ready)\n'
         '                          : d.src->retain_demands_planned(d.layers, demand_ids, demand_n, ready_plan);\n'
         '            if (ps5_rt_on()) ps5_rt_rows(nullptr, 0, 0);\n'),
        # E12-E14: demand_predict - candidates, reservations and victims
        ('        for (size_t j=0;j<n && fills.size()<limit;++j) {\n            const int32_t e=ids[j];\n',
         '        uint16_t ps5rt_res[16], ps5rt_rv[16]; size_t ps5rt_n=0;   // STRATA_PS5_ROUTE_TRACE\n'
         '        for (size_t j=0;j<n && fills.size()<limit;++j) {\n            const int32_t e=ids[j];\n'),
        ('            demand_ahead_mark_[key]=1;\n            demand_ahead_pending_.push_back({key,q});\n',
         '            demand_ahead_mark_[key]=1;\n            demand_ahead_pending_.push_back({key,q});\n'
         '            if (ps5rt_n<16) { ps5rt_res[ps5rt_n]=(uint16_t)key; '
         'ps5rt_rv[ps5rt_n]=victim==detail::DemandSlots::none ? (uint16_t)0xFFFF : (uint16_t)victim; ++ps5rt_n; }\n'),
        ('            fills.push_back({q,layer,e,const_cast<uint8_t*>(ps5_hot_host(this,complement_host_,demand_slots_.slot(q).offset))});\n'
         '        }\n    }\n    if (fills.empty()) return;\n',
         '            fills.push_back({q,layer,e,const_cast<uint8_t*>(ps5_hot_host(this,complement_host_,demand_slots_.slot(q).offset))});\n'
         '        }\n'
         '        if (ps5_rt_on()) ps5_rt_ahead(layer,limit,ids,n,ps5rt_res,ps5rt_rv,ps5rt_n);   // STRATA_PS5_ROUTE_TRACE\n'
         '    }\n    if (fills.empty()) return;\n'),
        # E15: read-ahead completion
        ('        file_read_bytes_.fetch_add(bytes*fills.size(),std::memory_order_relaxed);\n'
         '        demand_ahead_pending_.clear();\n',
         '        file_read_bytes_.fetch_add(bytes*fills.size(),std::memory_order_relaxed);\n'
         '        if (ps5_rt_on()) ps5_rt_ahead_done(layer,ok,us);   // STRATA_PS5_ROUTE_TRACE\n'
         '        demand_ahead_pending_.clear();\n'),
    ])],
    objects=[],
)

# --------------------------------------------------------------------------------------------- route-trace-w (weights)
RTW_VERIFY = r'''// Spec 02 (round 2), STRATA_PS5_ROUTE_TRACE_W=1 with STRATA_DOORBELL_STORE=1 (whose doorbell stores the router weights
// beside the ids): the weights of the rows the pool is handed (h_w_ mirrors h_ids_); null otherwise. Measurement only.
namespace { const int32_t* g_rtw_ids = nullptr; const float* g_rtw_w = nullptr; int64_t g_rtw_n = 0; }
void ps5_route_weights_register(const int32_t* ids, const float* w, int64_t n) { g_rtw_ids = ids; g_rtw_w = w; g_rtw_n = n; }
const float* ps5_route_weights(const int32_t* ids) {
    if (!g_doorbell_store || g_rtw_ids == nullptr || ids < g_rtw_ids || ids >= g_rtw_ids + g_rtw_n) return nullptr;
    return g_rtw_w + (ids - g_rtw_ids);
}

'''
_PV = 'bool ps5_pred_view(const void* verifier, int64_t layer, int variant, const int32_t** ids, const float** weights) {'
_MAPPED_FAIL = '    if (!ok) { err = "verify: mapped staging allocation failed " + strata::core::pin_exhausted_hint(); return false; }\n'
PATCHES['route-trace-w'] = dict(
    edits=[
        (VC, [
            (_PV, RTW_VERIFY + _PV),
            (_MAPPED_FAIL, _MAPPED_FAIL +
             '    ps5_route_weights_register(h_ids_, h_w_, (int64_t) T * K);   // Spec 02: STRATA_PS5_ROUTE_TRACE_W\n'),
        ]),
        (ES, [
            ('int tail_skip_rank();\nnamespace {\nstruct Ps5RouteTrace {\n',
             'int tail_skip_rank();\nconst float* ps5_route_weights(const int32_t* ids);   // route-trace-w (verify.cpp)\n'
             'namespace {\nstruct Ps5RouteTrace {\n'),
            ('        rt_u8(st[j]);\n        rt_u16(vic[j]);\n    }\n}\n',
             '        rt_u8(st[j]);\n        rt_u16(vic[j]);\n    }\n'
             '    static const bool w_on = [] { const char* v = std::getenv("STRATA_PS5_ROUTE_TRACE_W"); return v != nullptr && v[0] == \'1\'; }();\n'
             '    const float* w = w_on && nt > 0 ? ps5_route_weights(g_rt_ids) : nullptr;\n'
             '    if (w != nullptr) {   // \'w\': the rows\' router weights after ECAP, x 10000\n'
             '        rt_u8(\'w\'); rt_u8((uint8_t) layer); rt_u8((uint8_t) nt);\n'
             '        for (int i = 0; i < nt * 10; ++i) {\n'
             '            const float x = w[i] < 0.0f ? 0.0f : w[i] > 6.5535f ? 6.5535f : w[i];\n'
             '            rt_u16((uint16_t) (x * 10000.0f + 0.5f));\n'
             '        }\n'
             '    }\n'
             '}\n'),
        ]),
    ],
    objects=[],
)

# --------------------------------------------------------------------------------------------- hot-adaptive
HOT_ADAPTIVE = r'''    // Spec 02 (round 2), STRATA_PS5_HOT_ADAPTIVE=1 (opt-in): size the decode-only extension to what fits, in whole slots,
    // under the cap STRATA_PS5_DECODE_HOT_MIB: keep STRATA_PS5_HOT_FLOOR_MIB (default 1024) of RAM available after it plus
    // STRATA_PS5_HOT_GROWTH_MIB (default 192) for what decode may still pin (K/V steps, lazy buffers), and stay under
    // the GTT line and the device headroom that the checks below apply. Unset: the requested size, as before.
    static const bool hot_adaptive=[]{const char* v=std::getenv("STRATA_PS5_HOT_ADAPTIVE");return v && v[0]=='1' && !v[1];}();
    if (hot_adaptive) {
        uint64_t av=0,cm=0,gt=0;
        size_t fd=0,td=0;
        std::ifstream gf("/sys/class/drm/card0/device/mem_info_gtt_used");
        if (!available_memory_bytes(av,&cm) || !(gf>>gt) || cudaMemGetInfo(&fd,&td)!=cudaSuccess) {
            const char* hs_=std::getenv("STRATA_PS5_HOT_SOFT"); if (bounded_ahead && hs_ && hs_[0]=='1') { demand_ahead_layer_=-1; demand_ahead_closed_=false; }
            err="adaptive hot extension: RAM, GTT or device headroom unreadable";return false;
        }
        const uint64_t keep=ps5_env_mib("STRATA_PS5_HOT_FLOOR_MIB",1024,256,8192)+ps5_env_mib("STRATA_PS5_HOT_GROWTH_MIB",192,1,4096);
        const uint64_t ram=std::min(av,cm),gline=ps5_env_mib("STRATA_PS5_GTT_LIMIT_MIB", 6300, 1024, 65536);
        uint64_t fit=ram>keep ? ram-keep : 0;
        fit=std::min<uint64_t>(fit,gt<gline ? gline-gt : 0);
        fit=std::min<uint64_t>(fit,(uint64_t)fd>(257ull<<20) ? (uint64_t)fd-(257ull<<20) : 0);
        const uint64_t want=std::min<uint64_t>(requested,fit>(1ull<<20) ? fit-(1ull<<20) : 0);
        std::fprintf(stderr,"strata PS5: adaptive hot extension: cap %llu MiB, available %llu MiB, keep %llu MiB, GTT %llu MiB -> %llu MiB (STRATA_PS5_HOT_ADAPTIVE)\n",
                     (unsigned long long)(requested>>20),(unsigned long long)(ram>>20),(unsigned long long)(keep>>20),
                     (unsigned long long)(gt>>20),(unsigned long long)(want>>20));
        if (want<(256ull<<20)) {
            const char* hs_=std::getenv("STRATA_PS5_HOT_SOFT"); if (bounded_ahead && hs_ && hs_[0]=='1') { demand_ahead_layer_=-1; demand_ahead_closed_=false; }
            err="adaptive hot extension: less than 256 MiB fits above the floor";return false;
        }
        requested=want;
    }
'''
_CAP = ('    // Preserve the original capacity mix. Extra largest slots allow wider\n'
        '    // windows without consuming the only slots that fit the final layer.\n'
        '    std::vector<uint64_t> capacities;uint64_t actual=0;\n')
PATCHES['hot-adaptive'] = dict(edits=[(ES, [(_CAP, HOT_ADAPTIVE + _CAP)])], objects=[])

# --------------------------------------------------------------------------------------------- cache-shape (gated)
_SCORE = ('        const uint64_t age=(uint64_t)std::max<int64_t>(1,(policy_event_-seen_[owner]+47)/48);\n'
          '        return (double)counts_[owner]/(double)age;\n')
_SCORE_NEW = ('        const uint64_t age=(uint64_t)std::max<int64_t>(1,(policy_event_-seen_[owner]+47)/48);\n'
              '        // Spec 02 (round 2), STRATA_PS5_CF_SHAPE=2 (opt-in): (count - 0.5) / age^2 - a key seen once starts on\n'
              '        // probation and old keys fade faster (bpt_sim.py: -0.7..-0.9% reads on three traces). Unset: count / age.\n'
              '        static const int shape=[]{const char* v=std::getenv("STRATA_PS5_CF_SHAPE");return v && v[0]==\'2\' && !v[1] ? 2 : 0;}();\n'
              '        if (shape==2) return ((double)counts_[owner]-0.5)/((double)age*(double)age);\n'
              '        return (double)counts_[owner]/(double)age;\n')
_POLICY_LOG = '        std::fprintf(stderr,"demand cache policy: cycle-frequency, past demand only, 48 layers\\n");\n'
PATCHES['cache-shape'] = dict(
    edits=[
        (DS, [(_SCORE, _SCORE_NEW)]),
        (ES, [(_POLICY_LOG, _POLICY_LOG +
               '        if (const char* cs=std::getenv("STRATA_PS5_CF_SHAPE"); cs && !std::strcmp(cs,"2"))\n'
               '            std::fprintf(stderr,"demand cache policy: STRATA_PS5_CF_SHAPE=2, score (count - 0.5) / age^2\\n");\n')]),
    ],
    objects=[ES],   # the header change reaches the engine through expert_source.cpp only (check_patches.py, nm check)
)
