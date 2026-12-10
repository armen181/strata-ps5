"""Exact-mode patches (12 Nov 2026). Opt-in; with the variables unset the engine is unchanged.

hot-large-extra  STRATA_PS5_HOT_LARGE_EXTRA=N: the decode-only hot extension starts with N slots of the largest
                 expert size. Exact decode (no entry cap, no tail skip) can need ~40 distinct layer-47 experts in one
                 verify window. Layer 47's experts (IQ4_XS gate/up, 2,662,400 bytes) fit only the largest slots, and a
                 window protects every slot it touched, so a reservation spilled and the request failed with
                 "demand overlap: selected expert read/plan failed" (M: n12x0 seed 7, TF-R0a tf-doc-english).
"""
ES = 'v/t5/tail-build/expert_source.cpp'

_HLE_OLD = '''    std::vector<uint64_t> capacities;uint64_t actual=0;
    for (size_t l=0;;l=(l+1)%48) {'''

_HLE_NEW = '''    std::vector<uint64_t> capacities;uint64_t actual=0;
    // n12 (12 Nov 2026), opt-in STRATA_PS5_HOT_LARGE_EXTRA=N: N slots of the largest expert size first, so an exact
    // window (no entry cap, no tail skip) always finds a free slot for every layer-47 expert it reads.
    {
        const char* lx=std::getenv("STRATA_PS5_HOT_LARGE_EXTRA");
        const long nx=lx ? std::strtol(lx,nullptr,10) : 0;
        if (nx>0) {
            const uint64_t big=*std::max_element(layer_blob_bytes_.begin(),layer_blob_bytes_.end());
            for (long i=0;i<nx && big<=requested-actual;++i) { capacities.push_back(big); actual+=big; }
            std::fprintf(stderr,"strata PS5: hot extension: %zu largest slots (%llu bytes) first (STRATA_PS5_HOT_LARGE_EXTRA)\\n",
                         capacities.size(),(unsigned long long)big);
        }
    }
    for (size_t l=0;;l=(l+1)%48) {'''

#  spill-pool   STRATA_PS5_SPILL_POOL=N: when no cache slot can be reserved for a demand read (every slot that fits
#               is protected by the current window), the expert is read into one of N mapped spill buffers instead of
#               failing the request. The buffers are reused layer by layer: the host plans layer L+1 only after the
#               GPU rang L+1's doorbell, which follows layer L's expert kernels in stream order. A spilled expert is
#               not cached. Allocated (pinned, mapped) at the first spill. M: the failure happened at the start of a
#               request, when the decode-only hot extension (and its slots) is released (TF-R0c, tf-doc-english).
_SP_HELPERS = r'''// n12 (12 Nov 2026), opt-in STRATA_PS5_SPILL_POOL=N: a demand read that finds no reservable slot goes to a mapped
// spill buffer (reused per layer) instead of rejecting the plan.
namespace {
struct N12Spill { uint8_t* host = nullptr; uint8_t* dev = nullptr; uint64_t slot = 0; int count = 0, next = 0; bool tried = false;
                  uint64_t used = 0; };
N12Spill g_n12_spill;
int n12_spill_slots() {
    static const int n = [] { const char* v = std::getenv("STRATA_PS5_SPILL_POOL"); return v ? std::max(0, std::atoi(v)) : 0; }();
    return n;
}
bool n12_spill_take(uint64_t big, uint64_t bytes, uint8_t** host, uint8_t** dev) {
    N12Spill& s = g_n12_spill;
    const int want = n12_spill_slots();
    if (want <= 0 || bytes > big) return false;
    if (!s.host && !s.tried) {
        s.tried = true;
        const uint64_t slot = (big + 4095) & ~4095ull, total = slot * (uint64_t) want;
        void* raw = nullptr;
        if (posix_memalign(&raw, 4096, (size_t) total) || !raw) return false;
        std::memset(raw, 0, (size_t) total);
        if (cudaHostRegister(raw, (size_t) total, cudaHostRegisterMapped | cudaHostRegisterPortable) != cudaSuccess) {
            (void) cudaGetLastError(); std::free(raw); return false;
        }
        void* alias = nullptr;
        if (cudaHostGetDevicePointer(&alias, raw, 0) != cudaSuccess || !alias) {
            (void) cudaGetLastError(); (void) cudaHostUnregister(raw); std::free(raw); return false;
        }
        s.host = (uint8_t*) raw; s.dev = (uint8_t*) alias; s.slot = slot; s.count = want;
        std::fprintf(stderr, "strata PS5: spill pool: %d buffers of %llu bytes (STRATA_PS5_SPILL_POOL)\n", want,
                     (unsigned long long) slot);
    }
    if (!s.host || s.next >= s.count) return false;
    *host = s.host + s.slot * (uint64_t) s.next;
    *dev = s.dev + s.slot * (uint64_t) s.next;
    ++s.next; ++s.used;
    return true;
}
}  // namespace

bool FileExpertSource::retain_demands_impl(int64_t layer, const int32_t* experts, size_t n,'''

_SP_FN_OLD = 'bool FileExpertSource::retain_demands_impl(int64_t layer, const int32_t* experts, size_t n,'

_SP_RESET_OLD = '    if (!demand_active_ || (n == 0 && !plan)) return true;\n'
_SP_RESET_NEW = ('    if (!demand_active_ || (n == 0 && !plan)) return true;\n'
                 '    g_n12_spill.next = 0;   // n12 STRATA_PS5_SPILL_POOL: this layer starts with every spill buffer free\n')

_SP_SPILL_OLD = '            if (q == detail::DemandSlots::none) { ++demand_spills_; continue; }'
_SP_SPILL_NEW = '''            if (q == detail::DemandSlots::none) {
                ++demand_spills_;
                // n12 STRATA_PS5_SPILL_POOL: read it into a spill buffer (not a cache slot: never published or found)
                uint8_t *sp_host = nullptr, *sp_dev = nullptr;
                if (plan && n12_spill_take(*std::max_element(layer_blob_bytes_.begin(), layer_blob_bytes_.end()), bytes,
                                           &sp_host, &sp_dev)) {
                    fills.push_back({detail::DemandSlots::none, layer, experts[j], sp_host});
                    aliases[j] = (unsigned long long) sp_dev;
                    pending[j] = 1;
                    if (g_n12_spill.used <= 4 || (g_n12_spill.used & (g_n12_spill.used - 1)) == 0)
                        std::fprintf(stderr, "strata PS5: spill read %llu: layer %lld expert %d (STRATA_PS5_SPILL_POOL)\\n",
                                     (unsigned long long) g_n12_spill.used, (long long) layer, (int) experts[j]);
                }
                continue;
            }'''

PATCHES = {
    'hot-large-extra': dict(edits=[(ES, [(_HLE_OLD, _HLE_NEW)])]),
    'spill-pool': dict(edits=[(ES, [(_SP_FN_OLD, _SP_HELPERS), (_SP_RESET_OLD, _SP_RESET_NEW),
                                    (_SP_SPILL_OLD, _SP_SPILL_NEW)])]),
}

# spill-pool-rt: the same change for a build that also has spec 02's `route-trace` recorder (applied before it), whose
# edit E9 already rewrote the spill line; the recorder's status 3 (spill) is kept.
_SP_SPILL_RT_OLD = ('            if (q == detail::DemandSlots::none) { ++demand_spills_; if (ps5rt && j<256) ps5rt_st[j]=3; '
                    'continue; }')
_SP_SPILL_RT_NEW = _SP_SPILL_NEW.replace('                ++demand_spills_;\n',
                                         '                ++demand_spills_;\n                if (ps5rt && j<256) ps5rt_st[j]=3;\n', 1)
assert _SP_SPILL_RT_NEW != _SP_SPILL_NEW
PATCHES['spill-pool-rt'] = dict(edits=[(ES, [(_SP_FN_OLD, _SP_HELPERS), (_SP_RESET_OLD, _SP_RESET_NEW),
                                             (_SP_SPILL_RT_OLD, _SP_SPILL_RT_NEW)])])

# hot-dev-margin: STRATA_PS5_HOT_DEV_MARGIN_MIB=N|off. The decode-only hot extension is registered host memory, but its
# size is also capped by three device-memory checks (HOT_ADAPT: free - 512 MiB; HOT_ADAPTIVE: free - 257 MiB; the
# admission: free >= size + 256 MiB). On 12 Nov they held it at 1,632 MiB with ~3.0 GB of RAM available. N sets all
# three margins; "off" drops the device checks (the RAM and GTT checks stay; a refused registration falls back as before).
# Unset: unchanged. M (sim_exact.py): +448 MiB of hot slots -> -2.7% SSD bytes in exact decode.
GEN = 'v/t5/loan-chunk1024-build/generate.cpp'
_HDM_GEN_OLD = '    const uint64_t dev_fit = (uint64_t) free_dev > (512ull << 20) ? (uint64_t) free_dev - (512ull << 20) : 0;'
_HDM_GEN_NEW = '''    // n12, opt-in STRATA_PS5_HOT_DEV_MARGIN_MIB=N|off: the device-memory margin of this sizing (default 512 MiB);
    // "off" sizes by RAM only (the hot extension is registered host memory).
    static const long long hdm_margin = [] {
        const char* v = std::getenv("STRATA_PS5_HOT_DEV_MARGIN_MIB");
        if (v == nullptr) return 512LL;
        if (!std::strcmp(v, "off")) return -1LL;
        return std::atoll(v);
    }();
    const uint64_t hdm_b = hdm_margin < 0 ? 0 : (uint64_t) hdm_margin << 20;
    const uint64_t dev_fit = hdm_margin < 0 ? UINT64_MAX : ((uint64_t) free_dev > hdm_b ? (uint64_t) free_dev - hdm_b : 0);'''

_HDM_HELPER_OLD = 'bool FileExpertSource::ps5_decode_hot(bool enable,uint64_t requested,std::string& err) {'
_HDM_HELPER_NEW = '''// n12, opt-in STRATA_PS5_HOT_DEV_MARGIN_MIB=N|off: the device-memory margin (MiB) of the hot-extension checks below;
// unset: the given default; "off": -1 (no device check).
static long long n12_hot_dev_margin_mib(long long fallback) {
    const char* v = std::getenv("STRATA_PS5_HOT_DEV_MARGIN_MIB");
    if (v == nullptr) return fallback;
    if (!std::strcmp(v, "off")) return -1;
    return std::atoll(v);
}

bool FileExpertSource::ps5_decode_hot(bool enable,uint64_t requested,std::string& err) {'''

_HDM_ADAPTIVE_OLD = '        fit=std::min<uint64_t>(fit,(uint64_t)fd>(257ull<<20) ? (uint64_t)fd-(257ull<<20) : 0);'
_HDM_ADAPTIVE_NEW = '''        { const long long dm=n12_hot_dev_margin_mib(257);   // n12 STRATA_PS5_HOT_DEV_MARGIN_MIB (off: RAM only)
          if (dm>=0) fit=std::min<uint64_t>(fit,(uint64_t)fd>((uint64_t)dm<<20) ? (uint64_t)fd-((uint64_t)dm<<20) : 0); }'''

_HDM_ADMIT_OLD = '        cudaMemGetInfo(&free_device,&total_device)!=cudaSuccess || free_device<allocation+(256ull<<20) ||'
_HDM_ADMIT_NEW = ('        cudaMemGetInfo(&free_device,&total_device)!=cudaSuccess || (n12_hot_dev_margin_mib(256)>=0 && '
                  'free_device<allocation+((uint64_t)n12_hot_dev_margin_mib(256)<<20)) ||')

PATCHES['hot-dev-margin'] = dict(edits=[
    (GEN, [(_HDM_GEN_OLD, _HDM_GEN_NEW)]),
    (ES, [(_HDM_HELPER_OLD, _HDM_HELPER_NEW), (_HDM_ADAPTIVE_OLD, _HDM_ADAPTIVE_NEW), (_HDM_ADMIT_OLD, _HDM_ADMIT_NEW)]),
])

# pred-limit16: STRATA_PS5_PRED_AHEAD=N accepts N up to 16 (was 1..8; 9..16 were refused as unset). Exact decode
# misses ~8.2 experts per layer-window (M, RTR1 trace s7) and the rank-0..2 rule covers only 21% of them; with
# STRATA_PS5_PRED_AHEAD_MINW=1 (every predicted top-10 expert, heaviest first) a limit above 8 can cover the rest.
# N <= 8 and unset: unchanged. The AIO context holds 256 requests per thread (kDepth), so 16 reads fit.
_PL16_DP_OLD = '    if (layer<0 || layer>=n_layers_ || !ids || !limit || limit>8) return;'
_PL16_DP_NEW = '    if (layer<0 || layer>=n_layers_ || !ids || !limit || limit>16) return;   // n12 pred-limit16 (was 8)'
_PL16_LIM_OLD = '        return x >= 1 && x <= 8 ? x : 0;'
_PL16_LIM_NEW = '        return x >= 1 && x <= 16 ? x : 0;   // n12 pred-limit16: up to 16 (was 8)'
PATCHES['pred-limit16'] = dict(edits=[(ES, [(_PL16_DP_OLD, _PL16_DP_NEW), (_PL16_LIM_OLD, _PL16_LIM_NEW)])])

# pred-late: STRATA_PS5_PRED_AHEAD_LATE=N (1..16; above 8 needs pred-limit16) and STRATA_PS5_PRED_AHEAD_LATE_RULE=rank4
# (else every predicted expert, most votes first). After the read-ahead thread's usual batch (the early rule, e.g.
# rank 0-4), it waits until the publishing layer's own reads have landed (flag B), when the drive is about to idle
# while the GPU finishes the layer and routes the next one (batch L: one ~0.5 ms gap per layer, 11-18% of the window),
# and reads up to N more uncached experts of the same prediction. Low-rank predictions are less precise (batch M:
# every rank at once, 68% used, +25% bytes, slower), so the late ones go into the gap instead of competing with the
# layer's own reads. Stale (window ended, the layer's plan began): skipped by demand_predict. Unset: unchanged.
_PLATE_KEEP_OLD = '''        const bool keep = pa_minw() > 0.0f ? cw[q] >= pa_minw()
                        : rule == kPaRank4 ? cbr[q] <= 4 : rule == kPaWeight10 ? cw[q] >= 0.10f : cbr[q] <= 2;'''
_PLATE_KEEP_NEW = '''        const bool keep = rule == 3 ? true   // n12 pred-late: rule 3 keeps every predicted expert
                        : pa_minw() > 0.0f ? cw[q] >= pa_minw()
                        : rule == kPaRank4 ? cbr[q] <= 4 : rule == kPaWeight10 ? cw[q] >= 0.10f : cbr[q] <= 2;'''
_PLATE_HELP_OLD = 'const char* pa_rule_name(int rule) { return rule == kPaRank4 ? "rank4" : rule == kPaWeight10 ? "weight10" : "rank2"; }'
_PLATE_HELP_NEW = _PLATE_HELP_OLD + '''
// n12 pred-late: STRATA_PS5_PRED_AHEAD_LATE=N (1..16) and its rule (rank4, else rule 3 = every predicted expert)
int n12_pa_late() {
    static const int n = [] {
        const char* v = std::getenv("STRATA_PS5_PRED_AHEAD_LATE");
        const int x = v != nullptr ? std::atoi(v) : 0;
        return x >= 1 && x <= 16 ? x : 0;
    }();
    return n;
}
int n12_pa_late_rule() {
    static const int r = [] {
        const char* v = std::getenv("STRATA_PS5_PRED_AHEAD_LATE_RULE");
        return v != nullptr && !std::strcmp(v, "rank4") ? (int) kPaRank4 : 3;
    }();
    return r;
}'''
_PLATE_LOOP_OLD = '''        src->demand_predict(layer, cand, (size_t) nc, ticket, (size_t) limit);
        g_pa.issued.fetch_add(1, std::memory_order_relaxed);'''
_PLATE_LOOP_NEW = '''        src->demand_predict(layer, cand, (size_t) nc, ticket, (size_t) limit);
        // n12 pred-late (STRATA_PS5_PRED_AHEAD_LATE=N): when the publishing layer's own reads have landed, up to N more
        // uncached experts of this prediction under the late rule fill the drive's gap before the next layer's reads.
        if (const int late = n12_pa_late(); late > 0) {
            while (!g_pa.quit.load(std::memory_order_relaxed) && ps5_pred_flag_b(verifier) < seq &&
                   ps5_pred_window(verifier) == gen)
                pa_pause();
            const uint64_t ticket2 = src->demand_prediction_ticket();   // before the window check, as above
            if (!g_pa.quit.load(std::memory_order_relaxed) && ps5_pred_window(verifier) == gen) {
                int32_t cand2[160];
                const int nc2 = pa_candidates(ids, w, n_tok, layer, host_res, n_expert, n12_pa_late_rule(), cand2);
                if (nc2 > 0) src->demand_predict(layer, cand2, (size_t) nc2, ticket2, (size_t) late);
            }
        }
        g_pa.issued.fetch_add(1, std::memory_order_relaxed);'''
PATCHES['pred-late'] = dict(edits=[(ES, [(_PLATE_HELP_OLD, _PLATE_HELP_NEW), (_PLATE_KEEP_OLD, _PLATE_KEEP_NEW),
                                         (_PLATE_LOOP_OLD, _PLATE_LOOP_NEW)])])

# dense-arena: STRATA_PS5_DENSE_ARENA=1. hipMalloc on gfx1013 rounds every allocation of 1 MiB or more up to 2 MiB
# (M, alloc_round.hip, 12 Nov: 300 buffers of 1-13 MiB asked 2,116.1 MiB and took 2,404.0 MiB, 0.96 MiB each; one
# buffer of the same total took 2,118.0 MiB). NativeDense::load makes one hipMalloc per projection matrix, so its 300
# matrices (2,018.9 MiB of payload) take ~2,238 MiB (report 11: "the unexplained 219 MiB"). With the variable set,
# load() copies them (device to device, bit for bit) into one allocation after reading them and frees the separate
# buffers; the arena is freed by the destructor, never slice by slice. Unset: unchanged. The freed RAM goes to the
# decode-only hot extension (its cap, STRATA_PS5_DECODE_HOT_MIB, must leave room).
ND = 'base/src/core/native_dense.cpp'
_DA_INC_OLD = '#include <map>\n'
_DA_INC_NEW = '#include <map>\n#include <cstdint>\n#include <vector>\n'
_DA_FREE_OLD = 'struct DeviceFree { void operator()(void* p) const { if (p) cudaFree(p); } };'
_DA_FREE_NEW = '''// n12 dense-arena (STRATA_PS5_DENSE_ARENA=1): the projection matrices of one NativeDense in one allocation. A slice
// of an arena is never freed alone; the destructor frees the arena.
struct N12Arena { const void* owner; uint8_t* base; size_t bytes; };
std::vector<N12Arena> g_n12_arenas;
bool n12_dense_arena_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PS5_DENSE_ARENA"); return v != nullptr && v[0] == '1'; }();
    return on;
}
bool n12_in_arena(const void* p) {
    for (const auto& a : g_n12_arenas)
        if ((const uint8_t*) p >= a.base && (const uint8_t*) p < a.base + a.bytes) return true;
    return false;
}
struct DeviceFree { void operator()(void* p) const { if (p && !n12_in_arena(p)) cudaFree(p); } };'''
_DA_DTOR_OLD = '    for (void* p : weights_) cudaFree(p);\n}'
_DA_DTOR_NEW = '''    for (void* p : weights_) if (!n12_in_arena(p)) cudaFree(p);
    for (auto it = g_n12_arenas.begin(); it != g_n12_arenas.end();)   // n12 dense-arena: this object's arena
        if (it->owner == this) { cudaFree(it->base); it = g_n12_arenas.erase(it); } else ++it;
}'''
_DA_MOVE_OLD = '        if (pending.empty()) { err = "native dense: no supported GDN/QSA matrices in supplied shards"; return false; }\n'
_DA_MOVE_NEW = _DA_MOVE_OLD + '''        if (n12_dense_arena_on()) {   // n12 dense-arena: every projection matrix into one allocation (packed copies stay)
            const auto span = [](uint64_t b) { return ((size_t) b + 4095) & ~(size_t) 4095; };
            size_t need = 0;
            for (const auto& item : pending) need += span(item.bytes);
            void* arena = nullptr;
            if (cudaMalloc(&arena, need) == cudaSuccess) {
                bool copied = true;
                size_t at = 0;
                for (auto& item : pending) {
                    if (cudaMemcpy((uint8_t*) arena + at, item.data.get(), (size_t) item.bytes, cudaMemcpyDeviceToDevice) !=
                        cudaSuccess) { copied = false; break; }
                    at += span(item.bytes);
                }
                if (copied) {
                    g_n12_arenas.push_back({this, (uint8_t*) arena, need});
                    at = 0;
                    for (auto& item : pending) {
                        item.data.reset((uint8_t*) arena + at);   // frees the separate buffer
                        at += span(item.bytes);
                    }
                    std::fprintf(stderr, "native dense: STRATA_PS5_DENSE_ARENA=1: %zu matrices in one %.1f MiB allocation\\n",
                                 pending.size(), need / 1048576.0);
                } else {
                    (void) cudaGetLastError();
                    cudaFree(arena);
                    std::fprintf(stderr, "native dense: STRATA_PS5_DENSE_ARENA=1: copy failed, separate buffers kept\\n");
                }
            } else {
                (void) cudaGetLastError();
                std::fprintf(stderr, "native dense: STRATA_PS5_DENSE_ARENA=1: no room for %.1f MiB, separate buffers kept\\n",
                             need / 1048576.0);
            }
        }
'''
PATCHES['dense-arena'] = dict(edits=[(ND, [(_DA_INC_OLD, _DA_INC_NEW), (_DA_FREE_OLD, _DA_FREE_NEW),
                                          (_DA_DTOR_OLD, _DA_DTOR_NEW), (_DA_MOVE_OLD, _DA_MOVE_NEW)])])

# hot-cap: STRATA_PS5_HOT_MAX_MIB=N (2304..6144; default 2304). The decode-only hot extension is limited to 2,304 MiB
# twice (generate.cpp parses STRATA_PS5_DECODE_HOT_MIB above it as invalid, and every later request fails with "PS5 hot
# extension close failed"; expert_source.cpp refuses the admission). With RAM freed elsewhere (dense-arena: 214 MiB) or
# a lower RAM floor, the extension can only grow with a higher cap. The other limits stay: the RAM floor (HOT_FLOOR /
# HOT_ADAPT_FLOOR), the KFD total (device + pinned, 12.38 GiB) through the registration, which falls back when refused.
_HC_GEN_OLD = '            const uint64_t limit=iq3s && !std::strcmp(iq3s,"1") && large && !std::strcmp(large,"1") ? 2304 : 768;'
_HC_GEN_NEW = '''            // n12 hot-cap: STRATA_PS5_HOT_MAX_MIB (2304..6144, default 2304) for the IQ3_S large hot extension
            const uint64_t large_max=[] { const char* m=std::getenv("STRATA_PS5_HOT_MAX_MIB"); const long long x=m ? std::atoll(m) : 0;
                                          return x>=2304 && x<=6144 ? (uint64_t)x : (uint64_t)2304; }();
            const uint64_t limit=iq3s && !std::strcmp(iq3s,"1") && large && !std::strcmp(large,"1") ? large_max : 768;'''
_HC_ES_OLD = '    const uint64_t max_hot=(large_hot ? 2304ull : 768ull)<<20;'
_HC_ES_NEW = '''    // n12 hot-cap: STRATA_PS5_HOT_MAX_MIB (2304..6144, default 2304) for the IQ3_S large hot extension
    const uint64_t large_max=[] { const char* m=std::getenv("STRATA_PS5_HOT_MAX_MIB"); const long long x=m ? std::atoll(m) : 0;
                                  return x>=2304 && x<=6144 ? (uint64_t)x : (uint64_t)2304; }();
    const uint64_t max_hot=(large_hot ? large_max : 768ull)<<20;'''
PATCHES['hot-cap'] = dict(edits=[(GEN, [(_HC_GEN_OLD, _HC_GEN_NEW)]), (ES, [(_HC_ES_OLD, _HC_ES_NEW)])])

# pred-late-qd (needs pred-late): STRATA_PS5_PRED_AHEAD_LATE_QD=N. The late reads wait for flag B (the layer's reads all
# landed), when the drive's queue is already empty. Batch N's probe (xN2): the drive had fewer than 2 reads (16
# requests) in flight 17.5% of the time and was idle 5.3%, mostly while each layer's reads drain. With N set, the late
# batch also goes as soon as the block device has at most N read requests (256 KiB each) in flight
# (/sys/block/nvme0n1/inflight, or STRATA_PS5_INFLIGHT_PATH), so it starts during the drain. Unset: unchanged.
_PLQ_HELP_OLD = '''int n12_pa_late_rule() {
    static const int r = [] {
        const char* v = std::getenv("STRATA_PS5_PRED_AHEAD_LATE_RULE");
        return v != nullptr && !std::strcmp(v, "rank4") ? (int) kPaRank4 : 3;
    }();
    return r;
}'''
_PLQ_HELP_NEW = _PLQ_HELP_OLD + '''
// n12 pred-late-qd: STRATA_PS5_PRED_AHEAD_LATE_QD=N (unset: -1, flag B only) and the device's read requests in flight
int n12_pa_late_qd() {
    static const int q = [] { const char* v = std::getenv("STRATA_PS5_PRED_AHEAD_LATE_QD"); return v != nullptr ? std::atoi(v) : -1; }();
    return q;
}
int n12_inflight_reads() {   // the first field of /sys/block/<dev>/inflight; unreadable: a huge value (never triggers)
    static const int fd = [] {
        const char* p = std::getenv("STRATA_PS5_INFLIGHT_PATH");
        return ::open(p != nullptr ? p : "/sys/block/nvme0n1/inflight", O_RDONLY | O_CLOEXEC);
    }();
    if (fd < 0) return 1 << 30;
    char b[64];
    const ssize_t r = ::pread(fd, b, sizeof b - 1, 0);
    if (r <= 0) return 1 << 30;
    b[r] = 0;
    return std::atoi(b);
}'''
_PLQ_WAIT_OLD = '''            while (!g_pa.quit.load(std::memory_order_relaxed) && ps5_pred_flag_b(verifier) < seq &&
                   ps5_pred_window(verifier) == gen)
                pa_pause();
            const uint64_t ticket2 = src->demand_prediction_ticket();   // before the window check, as above'''
_PLQ_WAIT_NEW = '''            const int qd = n12_pa_late_qd();   // n12 pred-late-qd: or as soon as the drive's queue drains to qd requests
            while (!g_pa.quit.load(std::memory_order_relaxed) && ps5_pred_flag_b(verifier) < seq &&
                   ps5_pred_window(verifier) == gen && !(qd >= 0 && n12_inflight_reads() <= qd))
                pa_pause();
            const uint64_t ticket2 = src->demand_prediction_ticket();   // before the window check, as above'''
PATCHES['pred-late-qd'] = dict(edits=[(ES, [(_PLQ_HELP_OLD, _PLQ_HELP_NEW), (_PLQ_WAIT_OLD, _PLQ_WAIT_NEW)])])

# pred-late-thread (needs pred-late and pred-late-qd): STRATA_PS5_PRED_AHEAD_LATE_THREAD=1. Batch Q: the late reads
# came from the read-ahead thread only after its own early batch had landed; by then the next layer's plan had usually
# begun and ~57% of the late batches were refused as stale (stale ~8,000 per run). With the variable set, a second
# thread issues them: it takes the same predictions, waits for the publishing layer's flag B (or the drive's queue
# draining to STRATA_PS5_PRED_AHEAD_LATE_QD), and reserves up to STRATA_PS5_PRED_AHEAD_LATE more experts. Batches of the
# two threads may be pending together; each publishes and removes only its own entries. DemandSlots::reserve refuses a
# key that is already reserved (even in flight) and never takes an unpublished slot, so no slot is read twice. Unset:
# unchanged (one owner, as before).
_PLT_DP_OLD = 'void FileExpertSource::demand_predict(int64_t layer, const int32_t* ids, size_t n, uint64_t ticket, size_t limit) {'
_PLT_DP_NEW = '''// n12 pred-late-thread: STRATA_PS5_PRED_AHEAD_LATE_THREAD=1 (a second read-ahead thread for the late reads)
static bool n12_late_thread_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PS5_PRED_AHEAD_LATE_THREAD"); return v != nullptr && v[0] == '1'; }();
    return on;
}

void FileExpertSource::demand_predict(int64_t layer, const int32_t* ids, size_t n, uint64_t ticket, size_t limit) {'''
_PLT_OWN_OLD = '''        // Only the predictor thread calls this, and drains its complete batch
        // before returning. No second background owner is allowed.
        if (!demand_ahead_pending_.empty()) { demand_ahead_failed_=true; return; }'''
_PLT_OWN_NEW = '''        // Only the predictor thread calls this, and drains its complete batch
        // before returning. No second background owner is allowed.
        // (n12 pred-late-thread: the late-read thread is a second owner; its batches carry their own entries.)
        if (!n12_late_thread_on() && !demand_ahead_pending_.empty()) { demand_ahead_failed_=true; return; }'''
_PLT_PUSH_OLD = '''            demand_ahead_pending_.push_back({key,q});
            fills.push_back({q,layer,e,const_cast<uint8_t*>(ps5_hot_host(this,complement_host_,demand_slots_.slot(q).offset))});'''
_PLT_PUSH_NEW = '''            demand_ahead_pending_.push_back({key,q});
            n12_mine.push_back({key,q});   // n12 pred-late-thread: this batch's entries
            fills.push_back({q,layer,e,const_cast<uint8_t*>(ps5_hot_host(this,complement_host_,demand_slots_.slot(q).offset))});'''
_PLT_DECL_OLD = '''    std::vector<Fill> fills;
    fills.reserve(limit);
    const uint64_t bytes=layer_blob_bytes_[(size_t)layer];
    {
        std::lock_guard<std::mutex> lock(demand_mu_);
        if (!demand_active_ || demand_ahead_closed_ || demand_ahead_failed_ ||'''
_PLT_DECL_NEW = '''    std::vector<Fill> fills;
    fills.reserve(limit);
    std::vector<std::pair<size_t,size_t>> n12_mine;   // n12 pred-late-thread: (key, slot) of this batch
    const uint64_t bytes=layer_blob_bytes_[(size_t)layer];
    {
        std::lock_guard<std::mutex> lock(demand_mu_);
        if (!demand_active_ || demand_ahead_closed_ || demand_ahead_failed_ ||'''
_PLT_DONE_OLD = '''        for (const auto& entry:demand_ahead_pending_) {
            demand_slots_.publish(entry.slot,ok);
            if (!ok) demand_ahead_mark_[entry.key]=0;
        }
        demand_ahead_reads_+=fills.size(); demand_ahead_bytes_+=bytes*fills.size();
        demand_ahead_failed_=demand_ahead_failed_ || !ok;
        // Finish accounting before publishing an empty pending set to waiters.
        file_us_.fetch_add(us,std::memory_order_relaxed);
        file_read_bytes_.fetch_add(bytes*fills.size(),std::memory_order_relaxed);
        demand_ahead_pending_.clear();'''
_PLT_DONE_NEW = '''        if (n12_late_thread_on()) {   // n12 pred-late-thread: publish and remove only this batch's entries
            for (const auto& km:n12_mine) {
                demand_slots_.publish(km.second,ok);
                if (!ok) demand_ahead_mark_[km.first]=0;
                const auto it=std::find_if(demand_ahead_pending_.begin(),demand_ahead_pending_.end(),
                                           [&](const auto& p){return p.key==km.first && p.slot==km.second;});
                if (it!=demand_ahead_pending_.end()) demand_ahead_pending_.erase(it);
            }
        } else
        for (const auto& entry:demand_ahead_pending_) {
            demand_slots_.publish(entry.slot,ok);
            if (!ok) demand_ahead_mark_[entry.key]=0;
        }
        demand_ahead_reads_+=fills.size(); demand_ahead_bytes_+=bytes*fills.size();
        demand_ahead_failed_=demand_ahead_failed_ || !ok;
        // Finish accounting before publishing an empty pending set to waiters.
        file_us_.fetch_add(us,std::memory_order_relaxed);
        file_read_bytes_.fetch_add(bytes*fills.size(),std::memory_order_relaxed);
        if (!n12_late_thread_on()) demand_ahead_pending_.clear();'''
# the read-ahead thread skips its own late stage when the late thread runs
_PLT_INLINE_OLD = '        if (const int late = n12_pa_late(); late > 0) {'
_PLT_INLINE_NEW = '        if (const int late = n12_pa_late(); late > 0 && !n12_late_thread_on()) {   // else the late thread does it'
# the late thread: after the helpers of pred-late-qd
_PLT_LOOP_OLD = '''int n12_inflight_reads() {   // the first field of /sys/block/<dev>/inflight; unreadable: a huge value (never triggers)'''
_PLT_LOOP_NEW = '''int n12_inflight_reads();
// n12 pred-late-thread: the late reads of each prediction, issued by their own thread when the publishing layer's
// reads have landed (or the drive's queue drained to STRATA_PS5_PRED_AHEAD_LATE_QD requests).
int pa_candidates(const int32_t* ids, const float* w, int n_tok, int64_t layer, const int32_t* host_res,
                  int64_t n_expert, int rule, int32_t* out);
void n12_late_loop(ExpertSource* src, const void* verifier, const int32_t* host_res, int64_t n_expert);
struct N12LateThread {
    std::thread th;
    ~N12LateThread();
};
N12LateThread g_n12_late;
int n12_inflight_reads() {   // the first field of /sys/block/<dev>/inflight; unreadable: a huge value (never triggers)'''
_PLT_BODY_OLD = 'void ps5_pred_ahead_report(uint64_t reads, uint64_t bytes, uint64_t used, uint64_t joined, uint64_t unused,'
_PLT_BODY_NEW = '''N12LateThread::~N12LateThread() {
    g_pa.quit.store(true, std::memory_order_release);
    if (th.joinable()) th.join();
}
void n12_late_loop(ExpertSource* src, const void* verifier, const int32_t* host_res, int64_t n_expert) {
    strata::platform::name_this_thread("strata-predlate");
    strata::aux_cpus::pin_current_thread();
    uint64_t gen = 0;
    uint32_t seq = 0;
    auto active = std::chrono::steady_clock::now();
    while (!g_pa.quit.load(std::memory_order_acquire)) {
        int64_t layer = -1;
        int n_tok = 0;
        const int32_t* ids = nullptr;
        const float* w = nullptr;
        if (!ps5_pred_newest(verifier, &gen, &seq, &layer, &n_tok, &ids, &w)) {
            if (std::chrono::steady_clock::now() - active < std::chrono::milliseconds(5)) pa_pause();
            else std::this_thread::sleep_for(std::chrono::microseconds(100));
            continue;
        }
        active = std::chrono::steady_clock::now();
        const int qd = n12_pa_late_qd();
        while (!g_pa.quit.load(std::memory_order_relaxed) && ps5_pred_flag_b(verifier) < seq &&
               ps5_pred_window(verifier) == gen && !(qd >= 0 && n12_inflight_reads() <= qd))
            pa_pause();
        const uint64_t ticket = src->demand_prediction_ticket();
        if (g_pa.quit.load(std::memory_order_relaxed) || ps5_pred_window(verifier) != gen) continue;
        int32_t cand[160];
        const int nc = pa_candidates(ids, w, n_tok, layer, host_res, n_expert, n12_pa_late_rule(), cand);
        if (nc > 0) src->demand_predict(layer, cand, (size_t) nc, ticket, (size_t) n12_pa_late());
    }
}
void ps5_pred_ahead_report(uint64_t reads, uint64_t bytes, uint64_t used, uint64_t joined, uint64_t unused,'''
_PLT_START_OLD = '''    g_pa.th = std::thread(pa_loop, d.src, (const void*) d.plan->ctx, d.host_res, d.n_expert, limit, rule, after_b);'''
_PLT_START_NEW = '''    g_pa.th = std::thread(pa_loop, d.src, (const void*) d.plan->ctx, d.host_res, d.n_expert, limit, rule, after_b);
    if (n12_late_thread_on() && n12_pa_late() > 0) {   // n12 pred-late-thread
        g_n12_late.th = std::thread(n12_late_loop, d.src, (const void*) d.plan->ctx, d.host_res, d.n_expert);
        std::fprintf(stderr, "strata: STRATA_PS5_PRED_AHEAD_LATE_THREAD=1: a second thread reads %d late experts per "
                             "prediction (rule %s, late QD %d)\\n", n12_pa_late(), n12_pa_late_rule() == 3 ? "all" : "rank4",
                     n12_pa_late_qd());
    }'''
_PLT_STOP_OLD = '''    if (g_pa.th.joinable()) g_pa.th.join();
    g_pa.src = nullptr;'''
_PLT_STOP_NEW = '''    if (g_pa.th.joinable()) g_pa.th.join();
    if (g_n12_late.th.joinable()) g_n12_late.th.join();   // n12 pred-late-thread
    g_pa.src = nullptr;'''
PATCHES['pred-late-thread'] = dict(edits=[(ES, [
    (_PLT_DP_OLD, _PLT_DP_NEW), (_PLT_DECL_OLD, _PLT_DECL_NEW), (_PLT_OWN_OLD, _PLT_OWN_NEW),
    (_PLT_PUSH_OLD, _PLT_PUSH_NEW), (_PLT_DONE_OLD, _PLT_DONE_NEW), (_PLT_LOOP_OLD, _PLT_LOOP_NEW),
    (_PLT_INLINE_OLD, _PLT_INLINE_NEW), (_PLT_BODY_OLD, _PLT_BODY_NEW), (_PLT_START_OLD, _PLT_START_NEW),
    (_PLT_STOP_OLD, _PLT_STOP_NEW)])])

# early-boost: STRATA_PS5_CF_EARLY_BOOST=x (> 1), STRATA_PS5_CF_EARLY_LAYERS=n (default 1). The cache keeps the first n
# layers' experts longer (their cycle-frequency score is multiplied by x). A window's layer 0 has no read-ahead (nothing
# predicts it), so its misses are read with the drive otherwise idle; it also misses the most (RTR1 trace s7: hit rate
# 45%, 15.4 misses per window against ~8.2 for an average layer). Unset: unchanged.
DS = 'v/t5/tail-build/include/strata/core/demand_slots.hpp'
_EB_OLD = '''        if (shape==2) return ((double)counts_[owner]-0.5)/((double)age*(double)age);
        return (double)counts_[owner]/(double)age;'''
_EB_NEW = '''        // n12 early-boost (STRATA_PS5_CF_EARLY_BOOST=x, STRATA_PS5_CF_EARLY_LAYERS=n): the first n layers score x times higher
        static const double eb=[]{const char* v=std::getenv("STRATA_PS5_CF_EARLY_BOOST");return v ? std::atof(v) : 1.0;}();
        static const size_t el=[]{const char* v=std::getenv("STRATA_PS5_CF_EARLY_LAYERS");return (size_t)(v ? std::max(1,std::atoi(v)) : 1);}();
        const double boost=(eb>1.0 && owner/512<el) ? eb : 1.0;
        if (shape==2) return boost*(((double)counts_[owner]-0.5)/((double)age*(double)age));
        return boost*((double)counts_[owner]/(double)age);'''
PATCHES['early-boost'] = dict(edits=[(DS, [(_EB_OLD, _EB_NEW)])])

# mtp-keep: the MTP drafter's 512 routed experts (675 MiB of pinned RAM) cut to the ones it uses most. Only the drafter
# changes: with coupled draft sampling (STRATA_SPEC_COUPLED=1) the answer does not depend on the drafts (bit-identical
# across --spec 2/3/4, 12 Nov), so this trades draft acceptance for expert-cache RAM.
#   STRATA_PS5_MTP_HIST=1    profile: a kernel counts the router's picks per expert; every 256 drafts the counts are
#                            printed ("strata mtp hist: ...", 512 numbers).
#   STRATA_PS5_MTP_KEEP=file the kept expert ids (whitespace-separated). Only those blobs are read and registered
#                            (compact, slot order = file order); the router's picks are moved to kept experts by the
#                            existing route-resident step (margin unbounded, ranks 0-9) and then mapped to slots.
# Needs STRATA_PS5_MTP_MAPPED=1. Unset: unchanged.
MTP = 'base/src/core/mtp.cpp'
_MK_DECL_OLD = '''}  // namespace ps5mmv
static bool ps5_dense_mmv_on()'''
_MK_DECL_NEW = '''}  // namespace ps5mmv
// n12 mtp-keep / mtp-hist (n12_mtp.hip)
namespace n12 {
void mtp_hist(const int32_t* ids, unsigned* hist, int n, void* stream);
void mtp_remap(int32_t* ids, const int32_t* res, int n, void* stream);
}  // namespace n12
static int32_t* g_n12_mtp_res = nullptr;      // STRATA_PS5_MTP_KEEP: expert id -> compact slot (device), or null
static unsigned* g_n12_mtp_hist = nullptr;    // STRATA_PS5_MTP_HIST: picks per expert (device), or null
static bool ps5_dense_mmv_on()'''
_MK_LOAD_OLD = '''            const long page = sysconf(_SC_PAGESIZE);
            if (page <= 0) { err = "mtp: cannot determine the host page size"; return false; }
            const size_t rounded = (size_t) ((bytes + page - 1) / page * page);
            void* host = nullptr;
            if (posix_memalign(&host, (size_t) page, rounded) != 0) {
                err = "mtp: cannot allocate immutable mapped experts"; return false;
            }
            std::unique_ptr<void, decltype(&std::free)> owner(host, &std::free);
            if (std::fread(host, 1, (size_t) bytes, f) != bytes || std::fgetc(f) != EOF || std::ferror(f)) {
                err = "mtp: experts.bin has the wrong size or cannot be read"; return false;
            }
            if (rounded > bytes) std::memset((uint8_t*) host + bytes, 0, rounded - bytes);'''
_MK_LOAD_NEW = '''            const long page = sysconf(_SC_PAGESIZE);
            if (page <= 0) { err = "mtp: cannot determine the host page size"; return false; }
            // n12 mtp-keep (STRATA_PS5_MTP_KEEP=file): only the listed experts, in file order (compact slots)
            std::vector<int32_t> n12_keep;
            if (const char* kp = std::getenv("STRATA_PS5_MTP_KEEP"); kp != nullptr && kp[0] != '\\0') {
                FILE* kf = std::fopen(kp, "r");
                if (kf == nullptr) { err = std::string("mtp: STRATA_PS5_MTP_KEEP: cannot open ") + kp; return false; }
                std::vector<char> seen((size_t) g.n_expert, 0);
                int v = 0;
                while (std::fscanf(kf, "%d", &v) == 1)
                    if (v >= 0 && v < (int) g.n_expert && !seen[(size_t) v]) { seen[(size_t) v] = 1; n12_keep.push_back(v); }
                std::fclose(kf);
                if (n12_keep.size() < 16 || g.n_expert != 512) {
                    err = "mtp: STRATA_PS5_MTP_KEEP needs 512 experts and at least 16 kept"; return false;
                }
            }
            const uint64_t blob = (uint64_t) strata::kernels::cpu::BLOB;
            const uint64_t load_bytes = n12_keep.empty() ? bytes : (uint64_t) n12_keep.size() * blob;
            const size_t rounded = (size_t) ((load_bytes + page - 1) / page * page);
            void* host = nullptr;
            if (posix_memalign(&host, (size_t) page, rounded) != 0) {
                err = "mtp: cannot allocate immutable mapped experts"; return false;
            }
            std::unique_ptr<void, decltype(&std::free)> owner(host, &std::free);
            if (n12_keep.empty()) {
            if (std::fread(host, 1, (size_t) bytes, f) != bytes || std::fgetc(f) != EOF || std::ferror(f)) {
                err = "mtp: experts.bin has the wrong size or cannot be read"; return false;
            }
            } else {
                for (size_t i = 0; i < n12_keep.size(); ++i)
                    if (fseeko(f, (off_t) ((uint64_t) n12_keep[i] * blob), SEEK_SET) != 0 ||
                        std::fread((uint8_t*) host + i * blob, 1, (size_t) blob, f) != blob) {
                        err = "mtp: STRATA_PS5_MTP_KEEP: cannot read expert " + std::to_string(n12_keep[i]); return false;
                    }
                std::vector<int32_t> res((size_t) g.n_expert, -1);
                for (size_t i = 0; i < n12_keep.size(); ++i) res[(size_t) n12_keep[i]] = (int32_t) i;
                if (cudaMalloc((void**) &g_n12_mtp_res, res.size() * sizeof(int32_t)) != cudaSuccess ||
                    cudaMemcpy(g_n12_mtp_res, res.data(), res.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "mtp: STRATA_PS5_MTP_KEEP: no device memory for the slot map"; return false;
                }
                std::fprintf(stderr, "strata mtp: STRATA_PS5_MTP_KEEP: %zu of %lld experts kept (%.0f MiB instead of %.0f)\\n",
                             n12_keep.size(), (long long) g.n_expert, (double) load_bytes / 1048576.0, (double) bytes / 1048576.0);
            }
            if (rounded > load_bytes) std::memset((uint8_t*) host + load_bytes, 0, rounded - load_bytes);'''
_MK_HIST_OLD = '''        if (rr_res_ != nullptr && rr_margin_ > 0.0f && g.n_expert == 512 && K == 10) {
            try {
                native_route_resident(logits_, ids_, w_, rr_res_, T, rr_margin_, rr_lo_, rr_hi_, nullptr, cs);
            } catch (const std::exception& e) { err = std::string("mtp route-resident: ") + e.what(); return false; }
        }'''
_MK_HIST_NEW = '''        if (g_n12_mtp_hist != nullptr) n12::mtp_hist(ids_, g_n12_mtp_hist, (int) (T * K), cs);   // n12 mtp-hist
        if (g_n12_mtp_res != nullptr) {   // n12 mtp-keep: every pick to a kept expert (unbounded margin), then to its slot
            if (g.n_expert != 512 || K != 10) { err = "mtp: STRATA_PS5_MTP_KEEP needs 512 experts, top-10"; return false; }
            try {
                native_route_resident(logits_, ids_, w_, g_n12_mtp_res, T, 1e30f, 0, 9, nullptr, cs);
            } catch (const std::exception& e) { err = std::string("mtp keep route: ") + e.what(); return false; }
            n12::mtp_remap(ids_, g_n12_mtp_res, (int) (T * K), cs);
        } else
        if (rr_res_ != nullptr && rr_margin_ > 0.0f && g.n_expert == 512 && K == 10) {
            try {
                native_route_resident(logits_, ids_, w_, rr_res_, T, rr_margin_, rr_lo_, rr_hi_, nullptr, cs);
            } catch (const std::exception& e) { err = std::string("mtp route-resident: ") + e.what(); return false; }
        }'''
_MK_DRAFT_OLD = '''    if (result) { *result = {}; if (n_drafts) *n_drafts = 0; }
    if (!decode_ready(err)) return false;   // the steps read the 512 experts (record_rest)'''
_MK_DRAFT_NEW = '''    if (result) { *result = {}; if (n_drafts) *n_drafts = 0; }
    if (!decode_ready(err)) return false;   // the steps read the 512 experts (record_rest)
    {   // n12 mtp-hist (STRATA_PS5_MTP_HIST=1): the counts, every 256 drafts
        static const bool hist_on = [] { const char* v = std::getenv("STRATA_PS5_MTP_HIST"); return v != nullptr && v[0] == '1'; }();
        static int64_t hist_calls = 0;
        if (hist_on && g_n12_mtp_hist == nullptr && cudaMalloc((void**) &g_n12_mtp_hist, 512 * sizeof(unsigned)) == cudaSuccess)
            (void) cudaMemset(g_n12_mtp_hist, 0, 512 * sizeof(unsigned));
        if (g_n12_mtp_hist != nullptr && ++hist_calls % 256 == 0) {
            unsigned h[512];
            if (cudaMemcpy(h, g_n12_mtp_hist, sizeof h, cudaMemcpyDeviceToHost) == cudaSuccess) {
                std::string line = "strata mtp hist:";
                for (int e = 0; e < 512; ++e) line += " " + std::to_string(h[e]);
                std::fprintf(stderr, "%s\\n", line.c_str());
            }
        }
    }'''
PATCHES['mtp-keep'] = dict(
    edits=[(MTP, [(_MK_DECL_OLD, _MK_DECL_NEW), (_MK_LOAD_OLD, _MK_LOAD_NEW), (_MK_HIST_OLD, _MK_HIST_NEW),
                  (_MK_DRAFT_OLD, _MK_DRAFT_NEW)])],
    add_files=[('n12-exact/n12_mtp.hip', 'v/t5/ecap-rank-build/n12_mtp.hip')],
    extra_objects=[{'cmd': ['/opt/rocm/bin/amdclang++', '-O3', '-std=c++20', '--offload-arch=gfx1013', '-fPIC',
                            '-D__HIP_PLATFORM_AMD__=1', '-x', 'hip', '-c', '{src}', '-o', '{obj}'],
                    'src': 'v/t5/ecap-rank-build/n12_mtp.hip', 'obj': 'v/t5/ecap-rank-build/n12-mtp.o',
                    'archive': ('t5/df2-loan-build', 2)}],
    objects=[])

# hot-gtt: STRATA_PS5_HOT_GTT_LIMIT_MIB=N. The decode-only hot extension is registered host memory (not in
# mem_info_gtt_used), but its sizing and admission keep device memory + extension under STRATA_PS5_GTT_LIMIT_MIB, the
# same line the layer-major prompt admission uses against the real ~7,218 MiB device limit. Raising that line for the
# cache would also loosen the prompt guard. With N set, the hot extension alone uses N (the RAM floor, the KFD total
# through the registration and the prompt guard stay). Unset: unchanged.
_HG_HELP_OLD = 'bool FileExpertSource::ps5_decode_hot(bool enable,uint64_t requested,std::string& err) {'
_HG_HELP_NEW = '''// n12 hot-gtt: the hot extension's GTT line (STRATA_PS5_HOT_GTT_LIMIT_MIB, else STRATA_PS5_GTT_LIMIT_MIB)
static uint64_t n12_hot_gtt_line() {
    return ps5_env_mib(std::getenv("STRATA_PS5_HOT_GTT_LIMIT_MIB") != nullptr ? "STRATA_PS5_HOT_GTT_LIMIT_MIB"
                                                                             : "STRATA_PS5_GTT_LIMIT_MIB", 6300, 1024, 65536);
}

bool FileExpertSource::ps5_decode_hot(bool enable,uint64_t requested,std::string& err) {'''
_HG_FIT_OLD = '        const uint64_t ram=std::min(av,cm),gline=ps5_env_mib("STRATA_PS5_GTT_LIMIT_MIB", 6300, 1024, 65536);'
_HG_FIT_NEW = '        const uint64_t ram=std::min(av,cm),gline=n12_hot_gtt_line();   // n12 hot-gtt'
_HG_ADMIT_OLD = '    if (!(gtt_file>>gtt) || gtt>ps5_env_mib("STRATA_PS5_GTT_LIMIT_MIB", 6300, 1024, 65536) || allocation>ps5_env_mib("STRATA_PS5_GTT_LIMIT_MIB", 6300, 1024, 65536)-gtt ||'
_HG_ADMIT_NEW = '    if (!(gtt_file>>gtt) || gtt>n12_hot_gtt_line() || allocation>n12_hot_gtt_line()-gtt ||   // n12 hot-gtt'
PATCHES['hot-gtt'] = dict(edits=[(ES, [(_HG_HELP_OLD, _HG_HELP_NEW), (_HG_FIT_OLD, _HG_FIT_NEW), (_HG_ADMIT_OLD, _HG_ADMIT_NEW)])])

# embed-compact: STRATA_PS5_EMBED_COMPACT=1. The token-embedding table (IQ4_XS, 248,320 rows x 1,360 B = 322 MiB) is in
# pinned mapped RAM, but a decode step reads a handful of rows. With the variable set, only the drafter's shortlist
# rows (STRATA_PS5_MTP_SL, 33,088 tokens) stay; every other token's row is read from the GGUF shard (pread) into a
# compact pinned table when the host hands that token to the model: the verify window (stage_inputs, stage_batch), the
# prompt path (three batched gathers), the drafter's prompt pass, and gather_one. Tokens the drafter picks on the GPU
# come from its shortlist + the request's tokens, which are all placed. The GPU gather is the same kernel over the
# compact table, after a remap kernel (n12_embed.hip). Rows: shortlist + STRATA_PS5_EMBED_COMPACT_ROWS (default 65,536,
# ~128 MiB in all); when full, the dynamic rows are dropped after a device synchronize. Unset: unchanged.
NH = 'base/src/core/native_head.cpp'
VER = 'v/t5/ecap-rank-build/verify.cpp'
PF = 'v/t2/lm-build-v3/prefill.cpp'
_EC_INC_OLD = '#include <cstring>\n#include <exception>\n'
_EC_INC_NEW = '#include <cstring>\n#include <exception>\n#include <algorithm>\n#include <fcntl.h>\n#include <mutex>\n#include <stdexcept>\n#include <unistd.h>\n#include <utility>\n#include <vector>\n'
_EC_STATE_OLD = '''void set_native_embed(const NativeEmbed* e) { g_embed = e; }
const NativeEmbed* native_embed() { return g_embed; }
'''
_EC_STATE_NEW = '''void set_native_embed(const NativeEmbed* e) { g_embed = e; }
const NativeEmbed* native_embed() { return g_embed; }
}  // namespace strata::core
namespace n12 { void embed_remap(const int32_t* tok, const int32_t* map, int32_t* out, int n, int n_vocab, void* stream); }
namespace strata::core {
// n12 embed-compact (STRATA_PS5_EMBED_COMPACT=1): the shortlist's rows plus the rows of the tokens the host hands over
namespace {
struct N12Embed {
    bool on = false;
    int fd = -1;                 // the shard holding token_embd.weight
    uint64_t off = 0;            // the table's first byte in that file
    size_t row = 0;
    int64_t n_vocab = 0, cap = 0, used = 0, fixed = 0;
    uint8_t* table = nullptr;    // compact rows (pinned, mapped)
    const uint8_t* table_dev = nullptr;
    int32_t* map = nullptr;      // token -> compact row, or -1 (pinned, mapped)
    const int32_t* map_dev = nullptr;
    std::vector<int32_t> dyn;    // the tokens of the rows after the shortlist
    std::vector<std::pair<void*, int32_t*>> scratch;   // per stream: remapped ids (made at load: no allocation in a capture)
    std::vector<int32_t*> spare;
    std::mutex mu;
};
N12Embed g_n12e;
constexpr int64_t kN12EmbedIds = 65536;
bool n12_embed_place_locked(int32_t t) {
    if (g_n12e.used >= g_n12e.cap) return false;
    uint8_t* dst = g_n12e.table + (size_t) g_n12e.used * g_n12e.row;
    if (pread(g_n12e.fd, dst, g_n12e.row, (off_t) (g_n12e.off + (uint64_t) t * g_n12e.row)) != (ssize_t) g_n12e.row) return false;
    g_n12e.map[t] = (int32_t) g_n12e.used++;
    return true;
}
int32_t* n12_embed_scratch(void* stream) {
    std::lock_guard<std::mutex> lk(g_n12e.mu);
    for (const auto& s : g_n12e.scratch) if (s.first == stream) return s.second;
    if (g_n12e.spare.empty()) return nullptr;
    int32_t* p = g_n12e.spare.back();
    g_n12e.spare.pop_back();
    g_n12e.scratch.push_back({stream, p});
    return p;
}
}  // namespace
// The host calls this with the token ids it is about to hand to the model; afterwards each has a row.
void n12_embed_ensure(const int32_t* toks, int64_t n) {
    if (!g_n12e.on || toks == nullptr || n <= 0) return;
    std::lock_guard<std::mutex> lk(g_n12e.mu);
    int64_t need = 0;
    for (int64_t i = 0; i < n; ++i)
        if (toks[i] >= 0 && toks[i] < g_n12e.n_vocab && g_n12e.map[toks[i]] < 0) ++need;   // an upper bound (repeats)
    if (need == 0) return;
    if (g_n12e.used + need > g_n12e.cap) {   // full: wait for every queued gather, then drop the dynamic rows
        (void) cudaDeviceSynchronize();
        for (const int32_t d : g_n12e.dyn) g_n12e.map[d] = -1;
        g_n12e.dyn.clear();
        g_n12e.used = g_n12e.fixed;
        std::fprintf(stderr, "strata: STRATA_PS5_EMBED_COMPACT: the table was full; dynamic rows dropped\\n");
    }
    for (int64_t i = 0; i < n; ++i) {
        const int32_t t = toks[i];
        if (t < 0 || t >= g_n12e.n_vocab || g_n12e.map[t] >= 0) continue;
        if (!n12_embed_place_locked(t)) {
            std::fprintf(stderr, "strata: STRATA_PS5_EMBED_COMPACT: no row for token %d\\n", (int) t);
            break;
        }
        g_n12e.dyn.push_back(t);
    }
}
'''
_EC_LOAD_OLD = '''        cudaError_t host_err = cudaHostAlloc(&host_, bytes_, cudaHostAllocMapped | cudaHostAllocPortable);'''
_EC_LOAD_NEW = '''        if (const char* cv = std::getenv("STRATA_PS5_EMBED_COMPACT"); cv != nullptr && cv[0] == '1') {
            // n12 embed-compact: the shortlist's rows stay, the rest come from the shard when their token is used
            std::vector<int32_t> fixed;
            if (const char* sl = std::getenv("STRATA_PS5_MTP_SL"); sl != nullptr && sl[0] != '\\0') {
                if (FILE* sf = std::fopen(sl, "rb")) {
                    int32_t v = 0;
                    while (std::fread(&v, sizeof v, 1, sf) == 1)
                        if (v >= 0 && v < n_vocab) fixed.push_back(v);
                    std::fclose(sf);
                }
            }
            int64_t dyn_rows = 65536;
            if (const char* rv = std::getenv("STRATA_PS5_EMBED_COMPACT_ROWS")) dyn_rows = std::max<int64_t>(8192, std::atoll(rv));
            g_n12e.row = row_;
            g_n12e.n_vocab = n_vocab;
            g_n12e.cap = (int64_t) fixed.size() + dyn_rows;
            g_n12e.off = gguf.data_start() + t->offset;
            g_n12e.fd = ::open(gguf.path().c_str(), O_RDONLY | O_CLOEXEC);
            void* tb = nullptr;
            void* mp = nullptr;
            void* tb_dev = nullptr;
            void* mp_dev = nullptr;
            if (g_n12e.fd < 0 ||
                cudaHostAlloc(&tb, (size_t) g_n12e.cap * row_, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                cudaHostAlloc(&mp, (size_t) n_vocab * sizeof(int32_t), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                cudaHostGetDevicePointer(&tb_dev, tb, 0) != cudaSuccess || tb_dev == nullptr ||
                cudaHostGetDevicePointer(&mp_dev, mp, 0) != cudaSuccess || mp_dev == nullptr) {
                (void) cudaGetLastError();
                err = "native embedding: STRATA_PS5_EMBED_COMPACT: the compact table could not be made";
                return false;
            }
            g_n12e.table = (uint8_t*) tb;
            g_n12e.table_dev = (const uint8_t*) tb_dev;
            g_n12e.map = (int32_t*) mp;
            g_n12e.map_dev = (const int32_t*) mp_dev;
            std::memset(g_n12e.map, 0xff, (size_t) n_vocab * sizeof(int32_t));
            for (int i = 0; i < 16; ++i) {
                void* s = nullptr;
                if (cudaMalloc(&s, (size_t) kN12EmbedIds * sizeof(int32_t)) != cudaSuccess) {
                    (void) cudaGetLastError();
                    err = "native embedding: STRATA_PS5_EMBED_COMPACT: no device memory for the id scratch";
                    return false;
                }
                g_n12e.spare.push_back((int32_t*) s);
            }
            for (const int32_t v : fixed)
                if (g_n12e.map[v] < 0 && !n12_embed_place_locked(v)) {
                    err = "native embedding: STRATA_PS5_EMBED_COMPACT: cannot read the shortlist's rows";
                    return false;
                }
            g_n12e.fixed = g_n12e.used;
            g_n12e.on = true;
            host_ = tb;                 // the destructor frees the compact table (mapped, not in VRAM)
            dev_ = tb_dev;
            bytes_ = (uint64_t) g_n12e.cap * row_;
            type_ = (int) t->type;
            n_embd_ = n_embd;
            n_vocab_ = n_vocab;
            std::fprintf(stderr, "strata: native embedding: STRATA_PS5_EMBED_COMPACT=1: %lld shortlist rows + %lld on demand "
                                 "(%.0f MiB instead of %.0f)\\n", (long long) g_n12e.fixed, (long long) dyn_rows,
                         (double) bytes_ / 1048576.0, (double) row_ * (double) n_vocab / 1048576.0);
            return true;
        }
        cudaError_t host_err = cudaHostAlloc(&host_, bytes_, cudaHostAllocMapped | cudaHostAllocPortable);'''
_EC_GATHER_OLD = '''void NativeEmbed::gather_dev(const int32_t* tokens, int64_t n_tok, float* out, void* stream) const {
    strata::kernels::iq_embed_rows(type_, dev_, row_, tokens, n_tok, n_embd_, out, stream);
}

void NativeEmbed::gather_one(int64_t token, float* out, void* stream) const {
    strata::kernels::iq_dequant_f32(type_, (const uint8_t*) dev_ + (size_t) token * row_, n_embd_, out, stream);
}'''
_EC_GATHER_NEW = '''void NativeEmbed::gather_dev(const int32_t* tokens, int64_t n_tok, float* out, void* stream) const {
    if (g_n12e.on) {   // n12 embed-compact: token -> compact row, then the same gather over the compact table
        int32_t* ids = n12_embed_scratch(stream);
        if (ids == nullptr) throw std::runtime_error("STRATA_PS5_EMBED_COMPACT: more than 16 gather streams");
        for (int64_t c = 0; c < n_tok; c += kN12EmbedIds) {
            const int64_t nb = std::min<int64_t>(kN12EmbedIds, n_tok - c);
            n12::embed_remap(tokens + c, g_n12e.map_dev, ids, (int) nb, (int) g_n12e.n_vocab, stream);
            strata::kernels::iq_embed_rows(type_, g_n12e.table_dev, row_, ids, nb, n_embd_, out + (size_t) c * (size_t) n_embd_, stream);
        }
        return;
    }
    strata::kernels::iq_embed_rows(type_, dev_, row_, tokens, n_tok, n_embd_, out, stream);
}

void NativeEmbed::gather_one(int64_t token, float* out, void* stream) const {
    if (g_n12e.on) {   // n12 embed-compact
        const int32_t t = (int32_t) token;
        n12_embed_ensure(&t, 1);
        int32_t r = 0;
        {
            std::lock_guard<std::mutex> lk(g_n12e.mu);
            r = (t >= 0 && t < g_n12e.n_vocab && g_n12e.map[t] >= 0) ? g_n12e.map[t] : 0;
        }
        strata::kernels::iq_dequant_f32(type_, g_n12e.table_dev + (size_t) r * row_, n_embd_, out, stream);
        return;
    }
    strata::kernels::iq_dequant_f32(type_, (const uint8_t*) dev_ + (size_t) token * row_, n_embd_, out, stream);
}'''
_EC_HDR = '#include "strata/core/native_head.hpp"\n'
_EC_DECL = 'namespace strata::core { void n12_embed_ensure(const int32_t* toks, int64_t n); }   // n12 embed-compact\n'
_EC_V1_OLD = '''    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        qsa_step_fill(h_step_ + t * kStepCount, pos0 + t, s);'''
_EC_V1_NEW = '''    strata::core::n12_embed_ensure(tokens, T);   // n12 embed-compact: the window's tokens have rows
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        qsa_step_fill(h_step_ + t * kStepCount, pos0 + t, s);'''
_EC_V2_OLD = '''    for (int t = 0; t < S; ++t) {
        h_tok_[t] = tokens[t];
        qsa_step_fill(h_step_ + t * kStepCount, pos[t], s);'''
_EC_V2_NEW = '''    strata::core::n12_embed_ensure(tokens, S);   // n12 embed-compact
    for (int t = 0; t < S; ++t) {
        h_tok_[t] = tokens[t];
        qsa_step_fill(h_step_ + t * kStepCount, pos[t], s);'''
_EC_M1_OLD = '''        if (!capture_prefill(T, err)) return false;
        for (int t = 0; t < T; ++t) {
            const int64_t cell = cell0 + c + t;
            h_tok_[t] = next_tokens[c + t];'''
_EC_M1_NEW = '''        if (!capture_prefill(T, err)) return false;
        strata::core::n12_embed_ensure(next_tokens + c, T);   // n12 embed-compact
        for (int t = 0; t < T; ++t) {
            const int64_t cell = cell0 + c + t;
            h_tok_[t] = next_tokens[c + t];'''
_EC_P1_OLD = '        for (int64_t i = 0; i < nb; ++i) tk[(size_t) i] = next_tokens[b0 + i];\n'
_EC_P1_NEW = ('        for (int64_t i = 0; i < nb; ++i) tk[(size_t) i] = next_tokens[b0 + i];\n'
              '        strata::core::n12_embed_ensure(tk.data(), nb);   // n12 embed-compact\n')
_EC_P2_OLD = '''        if (batched) {
            if (!m.tok_up.upload(m.tok_dev, m.tok_host.data(), (size_t) T, m.cs)) {'''
_EC_P2_NEW = '''        if (batched) {
            strata::core::n12_embed_ensure(m.tok_host.data(), (int64_t) T);   // n12 embed-compact
            if (!m.tok_up.upload(m.tok_dev, m.tok_host.data(), (size_t) T, m.cs)) {'''
_EC_P3_OLD = '''                    if (batched) {
                        if (!m.tok_up.upload(m.tok_dev, m.tok_host.data(), (size_t) T, cs)) {'''
_EC_P3_NEW = '''                    if (batched) {
                        strata::core::n12_embed_ensure(m.tok_host.data(), (int64_t) T);   // n12 embed-compact
                        if (!m.tok_up.upload(m.tok_dev, m.tok_host.data(), (size_t) T, cs)) {'''
PATCHES['embed-compact'] = dict(
    edits=[(NH, [(_EC_INC_OLD, _EC_INC_NEW), (_EC_STATE_OLD, _EC_STATE_NEW), (_EC_LOAD_OLD, _EC_LOAD_NEW),
                 (_EC_GATHER_OLD, _EC_GATHER_NEW)]),
           (VER, [(_EC_HDR, _EC_HDR + _EC_DECL), (_EC_V1_OLD, _EC_V1_NEW), (_EC_V2_OLD, _EC_V2_NEW)]),
           (MTP, [(_EC_HDR, _EC_HDR + _EC_DECL), (_EC_M1_OLD, _EC_M1_NEW)]),
           (PF, [(_EC_HDR, _EC_HDR + _EC_DECL), (_EC_P1_OLD, _EC_P1_NEW), (_EC_P2_OLD, _EC_P2_NEW), (_EC_P3_OLD, _EC_P3_NEW)])],
    add_files=[('n12-exact/n12_embed.hip', 'v/t5/ecap-rank-build/n12_embed.hip')],
    extra_objects=[{'cmd': ['/opt/rocm/bin/amdclang++', '-O3', '-std=c++20', '--offload-arch=gfx1013', '-fPIC',
                            '-D__HIP_PLATFORM_AMD__=1', '-x', 'hip', '-c', '{src}', '-o', '{obj}'],
                    'src': 'v/t5/ecap-rank-build/n12_embed.hip', 'obj': 'v/t5/ecap-rank-build/n12-embed.o',
                    'archive': ('t5/df2-loan-build', 2)}],
    objects=[])

# embed-compact, second round (batch S: draft acceptance fell from 88.5% to 82%): the drafter is handed each new bonus
# token before the verify window stages it, and its device-token prompt pass uploads its own copy of the next tokens.
_EC_M2_OLD = '''    for (int j = 1; j < max_steps; ++j)
        if (!capture_step(j, cp, err)) return false;
'''
_EC_M2_NEW = _EC_M2_OLD + '''    strata::core::n12_embed_ensure(tokens, T);   // n12 embed-compact: the drafter's inputs (the new bonus token)
'''
_EC_M3_OLD = '''    for (int j = 1; j < n_out; ++j)
        if (step_exec_[j] == nullptr) { err = "mtp: chain graphs not prepared"; return false; }
'''
_EC_M3_NEW = _EC_M3_OLD + '''    strata::core::n12_embed_ensure(tokens, T);   // n12 embed-compact
'''
_EC_M4_OLD = '''        int32_t* tk = rec.data();
'''
_EC_M4_NEW = _EC_M4_OLD + '''        strata::core::n12_embed_ensure(next_tokens, n);   // n12 embed-compact: the device-token prompt pass
'''
PATCHES['embed-compact']['edits'] = [
    (f, eds + ([(_EC_M2_OLD, _EC_M2_NEW), (_EC_M3_OLD, _EC_M3_NEW), (_EC_M4_OLD, _EC_M4_NEW)] if f == MTP else []))
    for f, eds in PATCHES['embed-compact']['edits']]

# pooled-lazy (13 Nov 2026), opt-in STRATA_PS5_POOLED_LAZY=1 with STRATA_KV_HOST_LAZY=1 (Linux): the pooled indexer keys
# of every streamed main QSA state (max_cells / idx_block + 2 rows of idx_dim floats: 16 MiB per layer, 192 MiB for the
# 12 layers at 128K) leave the session arena for a lazy host copy like the K/V's: reserved for every row, registered for
# the rows of the cells every lazy copy holds (+2), grown and trimmed with the K/V (qsa_kv_host_lazy_grow / _trim), and
# zeroed where registered (the rest is zero when it is registered: untouched or MADV_DONTNEED pages). Every reader
# stops at the query's n_bid (block_scores_rows/multi/dx kernels; the prompt's tiled scorers get the live count), and the
# K/V growth keeps the cells ahead of every window, so no kernel reads an unregistered row. Unset: unchanged.
LAY = 'base/src/core/layer.cpp'
_PZ_STRUCT_OLD = '''    int64_t blocks = 0, page_size = 0;
    std::vector<LazyKvArray> arrays;
};'''
_PZ_STRUCT_NEW = '''    int64_t blocks = 0, page_size = 0;
    std::vector<LazyKvArray> arrays;
    int64_t extra_blocks = 0;   // n12 pooled-lazy: rows past the cells' blocks (the pooled keys: cells / idx_block + 2)
};'''
_PZ_NEED_OLD = '''uint64_t lazy_kv_need(const LazyKvCopy& c, int64_t cells) {
    const int64_t blocks = std::min<int64_t>(c.blocks, (cells + c.page_size - 1) / c.page_size);'''
_PZ_NEED_NEW = '''uint64_t lazy_kv_need(const LazyKvCopy& c, int64_t cells) {
    const int64_t blocks = std::min<int64_t>(c.blocks, (cells + c.page_size - 1) / c.page_size + c.extra_blocks);'''
_PZ_GROW_OLD = '''bool lazy_kv_grow_copy(LazyKvCopy& c, int64_t cells) {
    const int64_t blocks = std::min<int64_t>(c.blocks, (cells + c.page_size - 1) / c.page_size);'''
_PZ_GROW_NEW = '''bool lazy_kv_grow_copy(LazyKvCopy& c, int64_t cells) {
    const int64_t blocks = std::min<int64_t>(c.blocks, (cells + c.page_size - 1) / c.page_size + c.extra_blocks);'''
_PZ_TRIM_OLD = '        const int64_t blocks = std::min<int64_t>(c.blocks, (want + c.page_size - 1) / c.page_size);'
_PZ_TRIM_NEW = '        const int64_t blocks = std::min<int64_t>(c.blocks, (want + c.page_size - 1) / c.page_size + c.extra_blocks);'
_PZ_HELP_OLD = '// The KV host copy: pinned and device-mapped. cudaHostAlloc is the default, but under WSL2 the driver caps what'
_PZ_HELP_NEW = '''// n12 pooled-lazy (STRATA_PS5_POOLED_LAZY=1, with STRATA_KV_HOST_LAZY=1): a streamed main state's pooled indexer keys
// in a lazy host copy (see the patch note in exact_patch.py)
bool n12_pooled_lazy_on() {
#ifdef _WIN32
    return false;
#else
    static const bool on = [] {
        const char* e = std::getenv("STRATA_PS5_POOLED_LAZY");
        return e != nullptr && e[0] == '1' && e[1] == 0;
    }();
    return on && kv_host_lazy_on();
#endif
}
// the registered bytes of the lazy pooled copy at p; 0 when p is not one
uint64_t n12_pooled_registered(const void* p) {
    for (const auto& c : g_lazy_kv)
        if (c.extra_blocks > 0 && (const void*) c.base == p && !c.arrays.empty()) return c.arrays[0].registered;
    return 0;
}
bool n12_pooled_lazy_init(QsaState& st, const QsaShapes& s, int64_t rows) {
#ifdef _WIN32
    (void) st; (void) s; (void) rows;
    return false;
#else
    LazyKvCopy c;
    c.blocks = rows;
    c.page_size = s.idx_block;
    c.extra_blocks = 2;
    const uint64_t per = (uint64_t) s.idx_dim * 4;
    c.reserved = lazy_kv_page_up((uint64_t) rows * per);
    void* m = mmap(nullptr, (size_t) c.reserved, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
                   -1, 0);
    if (m == MAP_FAILED) return false;
    c.base = (uint8_t*) m;
    c.arrays.push_back(LazyKvArray{c.base, c.reserved, per, 0});
    static const int64_t init = lazy_kv_env("STRATA_KV_HOST_LAZY_INIT", 16384, 1024);
    const int64_t cells = std::max<int64_t>(init, g_lazy_kv_cells);
    const uint64_t before = g_kv_host_bytes;
    if (!lazy_kv_grow_copy(c, cells)) {
        if (c.arrays[0].registered != 0) (void) cudaHostUnregister(c.base);
        munmap(c.base, (size_t) c.reserved);
        g_kv_host_bytes = before;
        return false;
    }
    st.idx_pooled = (float*) c.base;
    g_lazy_kv_cells = std::max<int64_t>(g_lazy_kv_cells, cells);
    static bool said = false;
    if (!said) {
        std::fprintf(stderr, "strata: STRATA_PS5_POOLED_LAZY=1: the pooled indexer keys in a lazy host copy (%lld of %lld "
                             "rows registered per QSA layer, %.1f MiB of %.1f)\\n", (long long) ((cells + c.page_size - 1) / c.page_size + 2),
                     (long long) rows, (double) c.arrays[0].registered / 1048576.0, (double) c.reserved / 1048576.0);
        said = true;
    }
    g_lazy_kv.push_back(std::move(c));
    return true;
#endif
}
// The KV host copy: pinned and device-mapped. cudaHostAlloc is the default, but under WSL2 the driver caps what'''
_PZ_BYTES_OLD = '    n += (uint64_t) p.pooled_rows * s.idx_dim * 4;                             // pooled\n'
_PZ_BYTES_NEW = ('    if (!(n12_pooled_lazy_on() && p.mode == 1 && p.pooled_rows > 2))       // n12 pooled-lazy: a lazy host copy\n'
                 '        n += (uint64_t) p.pooled_rows * s.idx_dim * 4;                         // pooled\n')
_PZ_INIT_OLD = '''    st.idx_pooled_rows = p.pooled_rows;
    st.idx_pooled = c.take<float>((uint64_t) p.pooled_rows * s.idx_dim);'''
_PZ_INIT_NEW = '''    st.idx_pooled_rows = p.pooled_rows;
    if (n12_pooled_lazy_on() && p.mode == 1 && p.pooled_rows > 2) {   // n12 pooled-lazy (qsa_state_bytes left them out)
        if (!n12_pooled_lazy_init(st, s, p.pooled_rows)) {
            std::fprintf(stderr, "strata: STRATA_PS5_POOLED_LAZY: the pooled keys' lazy host copy could not be registered\\n");
            return 0;
        }
    } else
        st.idx_pooled = c.take<float>((uint64_t) p.pooled_rows * s.idx_dim);'''
_PZ_ZERO_OLD = '''    cudaMemsetAsync(st.idx_pooled, 0, (size_t) st.idx_pooled_rows * s.idx_dim * 4, cs);
}'''
_PZ_ZERO_NEW = '''    {   // n12 pooled-lazy: a lazy copy is zeroed where it is registered (the rest is zero when it is registered)
        size_t pb = (size_t) st.idx_pooled_rows * s.idx_dim * 4;
        if (const uint64_t r = n12_pooled_registered(st.idx_pooled); r != 0) pb = std::min<size_t>(pb, (size_t) r);
        cudaMemsetAsync(st.idx_pooled, 0, pb, cs);
    }
}'''
PATCHES['pooled-lazy'] = dict(edits=[(LAY, [(_PZ_STRUCT_OLD, _PZ_STRUCT_NEW), (_PZ_NEED_OLD, _PZ_NEED_NEW),
                                            (_PZ_GROW_OLD, _PZ_GROW_NEW), (_PZ_TRIM_OLD, _PZ_TRIM_NEW),
                                            (_PZ_HELP_OLD, _PZ_HELP_NEW), (_PZ_BYTES_OLD, _PZ_BYTES_NEW),
                                            (_PZ_INIT_OLD, _PZ_INIT_NEW), (_PZ_ZERO_OLD, _PZ_ZERO_NEW)])])

# hc12 (13 Nov 2026), opt-in STRATA_PS5_HC12=1 (needs STRATA_PS5_HC_V2=1 for speed): the layers' hyper-connection
# down / up projections (192 bf16 matrices, 1,200 MiB of the weight arena) are kept only in a LOSSLESS 12-bit form
# (n12_hc12.cuh: per 64-value block a base exponent or a verbatim bf16 copy; per value sign + mantissa byte and an
# exponent nibble). The arena skips their bf16 rows (hc_q8_requested, as STRATA_HC_Q8 does); NativeDense::load encodes
# them from the pack and checks the host decode against the source and the device decode against the host decode, bit
# for bit. Readers: the PS5 v2 persistent read decodes in its loads (hcp3 = hc_persist_v2.inc with n12hc::load8; the
# same values, the same arithmetic), checked at start against the bf16 v2 read bit for bit (escaped blocks and signed
# zeros included); the read-ahead's next-layer prediction read goes through it too; every other reader (the prompt
# path's GEMMs, the single-token layer path, a read v2 declines) gets bf16 copies in hc_bf16_view's scratches. The
# final mixer stays bf16. Unset: unchanged.
HCV2 = 'v/t5/ecap-rank-build/ps5_hc_v2.hip'
_H12_INC_OLD = '#include "strata/kernels/fused_gr.hpp"\n'
_H12_INC_NEW = '#include "strata/kernels/fused_gr.hpp"\n#include "n12_hc12.cuh"   // n12 hc12\n'
_H12_INC2_OLD = '#include "hc_persist_v2.inc"\n'
_H12_INC2_NEW = '#include "hc_persist_v2.inc"\n#include "hc_persist_v2_hc12.inc"   // n12 hc12: hcp3, the same read from the 12-bit form\n'
_H12_LAUNCH_OLD = '''    hipLaunchKernelGGL(kernel_for(n_tok), dim3(hcp2::NB), dim3(THREADS), 0, s, f);
}
}  // namespace hcv2'''
_H12_LAUNCH_NEW = '''    hipLaunchKernelGGL(kernel_for(n_tok), dim3(hcp2::NB), dim3(THREADS), 0, s, f);
}
// n12 hc12: the read of the 12-bit projections (hcp3)
using KFn12 = void (*)(hcp3::PArgs);
KFn12 kernel12_for(int T) {
    switch (T) {
        case 1: return hcp3::persist_kernel<1, false>;
        case 2: return hcp3::persist_kernel<2, false>;
        case 3: return hcp3::persist_kernel<3, false>;
        case 4: return hcp3::persist_kernel<4, false>;
        case 5: return hcp3::persist_kernel<5, false>;
        case 6: return hcp3::persist_kernel<6, false>;
        case 7: return hcp3::persist_kernel<7, false>;
        case 8: return hcp3::persist_kernel<8, false>;
    }
    return nullptr;
}
void launch12(const FusedGrArgs* a, int n_tok, hipStream_t s, unsigned long long ticks, const n12hc::DevDesc& dn,
              const n12hc::DevDesc& up) {
    hcp3::PArgs f;
    for (int t = 0; t < n_tok; ++t) f.a[t] = a[t];
    f.part = g_st.part; f.ssp = g_st.ssp; f.bar = g_st.bar; f.partd = nullptr; f.sspd = nullptr;
    f.timeout_ticks = ticks; f.stamps = nullptr; f.dn = dn; f.up = up;
    hipLaunchKernelGGL(kernel12_for(n_tok), dim3(hcp3::NB), dim3(THREADS), 0, s, f);
}
int g_hc12_max_t = 0;   // the T up to which the 12-bit read matched the bf16 read bit for bit
}  // namespace hcv2'''
_H12_TEST_OLD = '''    (void) hipFree(dR); (void) hipFree(dbo); (void) hipFree(dinj); (void) hipFree(dwn); (void) hipFree(dxn);'''
_H12_TEST_NEW = '''    // n12 hc12 (STRATA_PS5_HC12=1): the 12-bit read against this bf16 read, bit for bit, for every T this read takes. The
    // check weights get escaped blocks (a subnormal, a 2^-40 value beside 0.02-scale ones) and signed zeros.
    if (n12hc::on() && max_t > 0) {
        std::vector<uint16_t> wd12 = wd, wu12 = wu;
        wd12[64 * 3 + 5] = 0x0001; wd12[64 * 9 + 1] = 0x8000; wd12[64 * 9 + 2] = 0x0000;
        wu12[64 * 7 + 3] = bf(std::ldexp(1.0f, -40)); wu12[64 * 11] = 0x8000; wu12[64 * 11 + 9] = 0x0000;
        std::vector<uint8_t> L[2], E[2];
        std::vector<uint16_t> H[2], S[2];
        bool ok12 = n12hc::encode(wd12.data(), wd12.size(), L[0], E[0], H[0], S[0]) &&
                    n12hc::encode(wu12.data(), wu12.size(), L[1], E[1], H[1], S[1]) && !S[0].empty() && !S[1].empty();
        void* dp[2][4] = {};
        n12hc::DevDesc dd[2];
        for (int m = 0; m < 2 && ok12; ++m) {
            ok12 = hipMalloc(&dp[m][0], L[m].size()) == hipSuccess && hipMalloc(&dp[m][1], E[m].size()) == hipSuccess &&
                   hipMalloc(&dp[m][2], H[m].size() * 2) == hipSuccess && hipMalloc(&dp[m][3], S[m].size() * 2) == hipSuccess &&
                   hipMemcpy(dp[m][0], L[m].data(), L[m].size(), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(dp[m][1], E[m].data(), E[m].size(), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(dp[m][2], H[m].data(), H[m].size() * 2, hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(dp[m][3], S[m].data(), S[m].size() * 2, hipMemcpyHostToDevice) == hipSuccess;
            dd[m].lp = (const uint8_t*) dp[m][0]; dd[m].ep = (const uint8_t*) dp[m][1];
            dd[m].hdr = (const uint16_t*) dp[m][2]; dd[m].side = (const uint16_t*) dp[m][3];
        }
        ok12 = ok12 && hipMemcpy(dwd, wd12.data(), wd12.size() * 2, hipMemcpyHostToDevice) == hipSuccess &&
               hipMemcpy(dwu, wu12.data(), wu12.size() * 2, hipMemcpyHostToDevice) == hipSuccess;
        int t12 = 0;
        for (int T = 1; ok12 && T <= max_t; ++T) {
            FusedGrArgs a[kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                a[t] = FusedGrArgs{};
                a[t].R = dR + (size_t) t * D; a[t].R_out = dR + (size_t) t * D; a[t].apply = true;
                a[t].bo_prev = dbo + (size_t) t * N; a[t].inj_prev = dinj + (size_t) t * HC;
                a[t].w_norm = dwn; a[t].w_down = dwd; a[t].w_up = dwu; a[t].w_inject = dwi; a[t].eps = 1e-6f;
                a[t].lo = dlo + (size_t) t * LR; a[t].rs = drs + (size_t) t * HC;
                a[t].inject_out = dio + (size_t) t * HC; a[t].mixed = dmix + (size_t) t * N;
            }
            std::vector<float> out[2];
            for (int which = 0; which < 2 && ok12; ++which) {
                (void) hipMemcpy(dR, R.data(), R.size() * 4, hipMemcpyHostToDevice);
                (void) hipMemset(dmix, 0xff, (size_t) TM * N * 4);
                (void) hipMemset(dio, 0xff, (size_t) TM * HC * 4);
                (void) hipDeviceSynchronize();
                if (which == 0) launch(a, T, nullptr, 5000000ULL);
                else launch12(a, T, nullptr, 5000000ULL, dd[0], dd[1]);
                unsigned abort_word = 0;
                if (hipDeviceSynchronize() != hipSuccess ||
                    hipMemcpy(&abort_word, g_st.bar + 48, sizeof abort_word, hipMemcpyDeviceToHost) != hipSuccess || abort_word != 0u) {
                    (void) hipGetLastError();
                    (void) hipMemset(g_st.bar, 0, 64 * 4);
                    (void) hipDeviceSynchronize();
                    ok12 = false;
                    break;
                }
                out[which].resize((size_t) T * (N + HC + D));
                (void) hipMemcpy(out[which].data(), dmix, (size_t) T * N * 4, hipMemcpyDeviceToHost);
                (void) hipMemcpy(out[which].data() + (size_t) T * N, dio, (size_t) T * HC * 4, hipMemcpyDeviceToHost);
                (void) hipMemcpy(out[which].data() + (size_t) T * (N + HC), dR, (size_t) T * D * 4, hipMemcpyDeviceToHost);
            }
            if (!ok12 || std::memcmp(out[0].data(), out[1].data(), out[0].size() * 4) != 0) { ok12 = false; break; }
            t12 = T;
        }
        for (auto& m : dp) for (void* p : m) if (p) (void) hipFree(p);
        g_hc12_max_t = t12;
        std::fprintf(stderr, "strata ps5: STRATA_PS5_HC12=1: the 12-bit read runs up to %d tokens (checked against the bf16 v2 "
                             "read bit for bit, %zu + %zu escaped blocks in the check)\\n", t12, S[0].size() / 64, S[1].size() / 64);
    }
    (void) hipFree(dR); (void) hipFree(dbo); (void) hipFree(dinj); (void) hipFree(dwn); (void) hipFree(dxn);'''
_H12_READ_OLD = '''    if (n_tok < 1 || n_tok > g_st.max_t) return false;
    if (a[0].q8_down != nullptr || a[0].q8_up != nullptr) return false;   // STRATA_HC_Q8: the engine's read'''
_H12_READ_NEW = '''    if (n_tok < 1 || n_tok > g_st.max_t) return false;
    if (n12hc::on()) {   // n12 hc12: 12-bit handles in w_down / w_up take the hcp3 read (or none: the caller copies to bf16)
        const n12hc::DevDesc* dn = n12hc::dev_by_handle(a[0].w_down);
        const n12hc::DevDesc* du = n12hc::dev_by_handle(a[0].w_up);
        if (dn != nullptr || du != nullptr) {
            if (dn == nullptr || du == nullptr || n_tok > g_hc12_max_t) return false;
            if (a[0].q8_down != nullptr || a[0].q8_up != nullptr) return false;
            for (int t = 0; t < n_tok; ++t)
                if (a[t].q8_mixed != nullptr) return false;
            launch12(a, n_tok, (hipStream_t) stream, 200000000ULL, *dn, *du);
            return true;
        }
    }
    if (a[0].q8_down != nullptr || a[0].q8_up != nullptr) return false;   // STRATA_HC_Q8: the engine's read'''

_H12_ND_DECL_OLD = '\nnamespace strata::core {\nnamespace {\n'
_H12_ND_DECL_NEW = '''
namespace n12hc {   // n12 hc12 (n12_hc12.hip)
bool on();
bool stage(const void* weight_ref, const uint16_t* bf16, size_t n, std::string* err);
bool commit(std::string* err, uint64_t* bytes, uint64_t* escaped_blocks, uint64_t* blocks);
const void* handle_for(const void* weight_ref);
bool decode_ref(const void* weight_ref, uint16_t* out, void* stream);
}
namespace strata::core {
namespace {
'''
_H12_ND_REQ_OLD = 'bool NativeDense::hc_q8_requested() { return hc_q8_env(); }'
_H12_ND_REQ_NEW = 'bool NativeDense::hc_q8_requested() { return hc_q8_env() || n12hc::on(); }   // n12 hc12: its bf16 rows are skipped too'
_H12_ND_LOAD_OLD = '''        if (hc_q8_env()) {   // the scratches of hc_bf16_view (rows without a bf16 copy), here and not on first use
            uint64_t elems = 0;
            for (const auto& [name, ref] : table.table_)
                if (ref.hc_q8 != nullptr && ref.data == nullptr) elems = (std::max)(elems, (uint64_t) ref.elements);'''
_H12_ND_LOAD_NEW = '''        if (n12hc::on() && !hc_q8_env()) {   // n12 hc12: the skipped bf16 rows, read from the pack, into the 12-bit form
            std::vector<uint16_t> host;
            size_t staged = 0;
            for (auto& [name, ref] : table.table_) {
                if (ref.data != nullptr || ref.resident || ref.hc_q8 != nullptr || name.rfind("blk.", 0) != 0 || !in_range(name) ||
                    !hc_q8_name(name) || !(name.ends_with("_down.weight") || name.ends_with("_up.weight"))) continue;
                if (ref.elements != ref.ne0 * ref.ne1 || ref.ne0 % 64 != 0) {
                    err = "native dense (STRATA_PS5_HC12): " + name + " is not a whole-block bf16 matrix"; return false;
                }
                if (!table.read_bf16_host(name, host, err)) return false;
                if (!n12hc::stage(&ref, host.data(), host.size(), &err)) { err = name + ": " + err; return false; }
                ++staged;
            }
            uint64_t b12 = 0, esc = 0, blk = 0;
            if (!n12hc::commit(&err, &b12, &esc, &blk)) return false;
            hc_q8_bytes += b12;
            std::fprintf(stderr, "strata: STRATA_PS5_HC12=1: %zu hyper-connection projections in the 12-bit form, %.1f MiB (bf16 "
                                 "%.1f MiB), %.2f%% of the 64-value blocks verbatim; decode checked bit for bit\\n", staged,
                         (double) b12 / 1048576.0, (double) blk * 128.0 / 1048576.0, blk ? 100.0 * (double) esc / (double) blk : 0.0);
        }
        if (hc_q8_env() || n12hc::on()) {   // the scratches of hc_bf16_view (rows without a bf16 copy), here and not on first use
            uint64_t elems = 0;
            for (const auto& [name, ref] : table.table_)
                if ((ref.hc_q8 != nullptr || n12hc::handle_for(&ref) != nullptr) && ref.data == nullptr)
                    elems = (std::max)(elems, (uint64_t) ref.elements);'''
_H12_ND_VIEW_OLD = '''    if (w.data != nullptr) return (const uint16_t*) w.data;
    if (w.hc_q8 == nullptr) return nullptr;'''
_H12_ND_VIEW_NEW = '''    if (w.data != nullptr) return (const uint16_t*) w.data;
    const bool n12_hc12 = w.hc_q8 == nullptr && n12hc::on() && n12hc::handle_for(&w) != nullptr;   // n12 hc12
    if (w.hc_q8 == nullptr && !n12_hc12) return nullptr;'''
_H12_ND_DEQ_OLD = '    strata::kernels::fused_gr_dequant_q8_0((const uint8_t*) w.hc_q8, (uint16_t*) buf, w.elements / 32, stream);'
_H12_ND_DEQ_NEW = '''    if (n12_hc12) { if (!n12hc::decode_ref(&w, (uint16_t*) buf, stream)) return nullptr; }   // n12 hc12
    else strata::kernels::fused_gr_dequant_q8_0((const uint8_t*) w.hc_q8, (uint16_t*) buf, w.elements / 32, stream);'''

_H12_VER_DECL_OLD = 'namespace strata::core { void n12_embed_ensure(const int32_t* toks, int64_t n); }   // n12 embed-compact\n'
_H12_VER_DECL_NEW = _H12_VER_DECL_OLD + '''#include "strata/core/native_dense.hpp"   // n12 hc12: NativeDense::hc_bf16_view
namespace n12hc { const void* handle_for(const void* weight_ref); }   // n12 hc12 (n12_hc12.hip)
'''
_H12_VER_GR_OLD = '''            if (g_ps5_hc_v2() && ps5mmv::hc_v2_read(fa, n, cs)) return false;   // STRATA_PS5_HC_V2=1
            if (strata::kernels::fused_gr_read_persist(fa, n, cs)) return false;   // STRATA_HC_PERSIST=1; q8_mixed is never set there'''
_H12_VER_GR_NEW = '''            // n12 hc12 (STRATA_PS5_HC12=1): rows kept only in the 12-bit form go to the PS5 v2 read as their handles; a read it
            // declines gets bf16 copies (hc_bf16_view's scratches) first
            const void* h12d = wd[half]->data != nullptr ? nullptr : n12hc::handle_for(wd[half]);
            const void* h12u = wu[half]->data != nullptr ? nullptr : n12hc::handle_for(wu[half]);
            if (h12d != nullptr && h12u != nullptr)
                for (int t = 0; t < n; ++t) { fa[t].w_down = (const uint16_t*) h12d; fa[t].w_up = (const uint16_t*) h12u; }
            if (g_ps5_hc_v2() && ps5mmv::hc_v2_read(fa, n, cs)) return false;   // STRATA_PS5_HC_V2=1
            if (h12d != nullptr && h12u != nullptr) {
                const uint16_t* bd = strata::core::NativeDense::hc_bf16_view(*wd[half], cs, 0, 1);
                const uint16_t* bu = strata::core::NativeDense::hc_bf16_view(*wu[half], cs, 1, 1);
                for (int t = 0; t < n; ++t) { fa[t].w_down = bd; fa[t].w_up = bu; }
            }
            if (strata::kernels::fused_gr_read_persist(fa, n, cs)) return false;   // STRATA_HC_PERSIST=1; q8_mixed is never set there'''
_H12_VER_PRED_OLD = '        if (!fused_gr_read_persist(fa, n, cs)) (void) fused_gr_read_multi(fa, n, P.xn + (size_t) tb * HC * N, cs);\n'
_H12_VER_PRED_NEW = '''        bool n12_done = false;   // n12 hc12: the 12-bit rows through the PS5 v2 read, else bf16 copies first
        if (const void *h12d = wd1->data != nullptr ? nullptr : n12hc::handle_for(wd1),
                       *h12u = wu1->data != nullptr ? nullptr : n12hc::handle_for(wu1); h12d != nullptr && h12u != nullptr) {
            for (int t = 0; t < n; ++t) { fa[t].w_down = (const uint16_t*) h12d; fa[t].w_up = (const uint16_t*) h12u; }
            n12_done = g_ps5_hc_v2() && ps5mmv::hc_v2_read(fa, n, cs);
            if (!n12_done) {
                const uint16_t* bd = strata::core::NativeDense::hc_bf16_view(*wd1, cs, 0, 1);
                const uint16_t* bu = strata::core::NativeDense::hc_bf16_view(*wu1, cs, 1, 1);
                for (int t = 0; t < n; ++t) { fa[t].w_down = bd; fa[t].w_up = bu; }
            }
        }
        if (!n12_done && !fused_gr_read_persist(fa, n, cs)) (void) fused_gr_read_multi(fa, n, P.xn + (size_t) tb * HC * N, cs);
'''
_H12_PF_DECL_OLD = _H12_VER_DECL_OLD
_H12_PF_DECL_NEW = _H12_VER_DECL_OLD + 'namespace n12hc { const void* handle_for(const void* weight_ref); }   // n12 hc12 (n12_hc12.hip)\n'
_H12_PF_S1_OLD = '\n                if (!wd->data && wd->hc_q8 && !wu->data && wu->hc_q8) {'
_H12_PF_S1_NEW = ('\n                if (!wd->data && (wd->hc_q8 || n12hc::handle_for(wd)) && !wu->data && (wu->hc_q8 || n12hc::handle_for(wu))) {'
                  '   // n12 hc12 too')
_H12_PF_S2_OLD = '\n                    if (!wd->data && wd->hc_q8 && !wu->data && wu->hc_q8) {'
_H12_PF_S2_NEW = ('\n                    if (!wd->data && (wd->hc_q8 || n12hc::handle_for(wd)) && !wu->data && (wu->hc_q8 || n12hc::handle_for(wu))) {'
                  '   // n12 hc12 too')
PATCHES['hc12'] = dict(
    edits=[(HCV2, [(_H12_INC_OLD, _H12_INC_NEW), (_H12_INC2_OLD, _H12_INC2_NEW), (_H12_LAUNCH_OLD, _H12_LAUNCH_NEW),
                   (_H12_TEST_OLD, _H12_TEST_NEW), (_H12_READ_OLD, _H12_READ_NEW)]),
           (ND, [(_H12_ND_DECL_OLD, _H12_ND_DECL_NEW), (_H12_ND_REQ_OLD, _H12_ND_REQ_NEW), (_H12_ND_LOAD_OLD, _H12_ND_LOAD_NEW),
                 (_H12_ND_VIEW_OLD, _H12_ND_VIEW_NEW), (_H12_ND_DEQ_OLD, _H12_ND_DEQ_NEW)]),
           (VER, [(_H12_VER_DECL_OLD, _H12_VER_DECL_NEW), (_H12_VER_GR_OLD, _H12_VER_GR_NEW), (_H12_VER_PRED_OLD, _H12_VER_PRED_NEW)]),
           (PF, [(_H12_PF_DECL_OLD, _H12_PF_DECL_NEW), (_H12_PF_S1_OLD, _H12_PF_S1_NEW), (_H12_PF_S2_OLD, _H12_PF_S2_NEW)])],
    add_files=[('n12-exact/n12_hc12.cuh', 'v/t5/ecap-rank-build/n12_hc12.cuh'),
               ('n12-exact/hc_persist_v2_hc12.inc', 'v/t5/ecap-rank-build/hc_persist_v2_hc12.inc'),
               ('n12-exact/n12_hc12.hip', 'v/t5/ecap-rank-build/n12_hc12.hip')],
    extra_objects=[{'cmd': ['/opt/rocm/bin/amdclang++', '-O3', '-std=c++20', '--offload-arch=gfx1013', '-fPIC',
                            '-D__HIP_PLATFORM_AMD__=1', '-x', 'hip', '-c', '{src}', '-o', '{obj}'],
                    'src': 'v/t5/ecap-rank-build/n12_hc12.hip', 'obj': 'v/t5/ecap-rank-build/n12-hc12.o',
                    'archive': ('t5/df2-loan-build', 2)}],
    objects=[])

# bonus-ahead (13 Nov 2026), opt-in STRATA_PS5_BONUS_AHEAD=N (1..10): layer 0 is read on demand at every window's start
# (15 of the window's ~330 reads, the most of any layer; nothing predicts it) while the drive idles through the drafter
# (~3.7 ms a window). Layer-0 routing follows the token (59% of rows share 8+ of 10 experts with an earlier row, against
# 15-35% for later layers), so each token's last layer-0 top-10 is kept; when a window ends, the up to N uncached
# experts of the bonus token's entry are read ahead at once (demand_predict, boundary ticket) while the drafter runs, and
# when the next window opens its drafts' entries go through the normal read-ahead path. Every read-ahead batch then
# publishes only its own entries (as pred-late-thread's do: two owners). Read-ahead only; outputs unchanged. Unset: unchanged.
_BA_INC_OLD = '#include <deque>\n'
_BA_INC_NEW = '#include <deque>\n#include <array>\n#include <condition_variable>\n#include <unordered_map>\n'
_BA_HELP_OLD = '''// n12 pred-late-thread: STRATA_PS5_PRED_AHEAD_LATE_THREAD=1 (a second read-ahead thread for the late reads)
static bool n12_late_thread_on() {'''
_BA_HELP_NEW = '''// n12 bonus-ahead (STRATA_PS5_BONUS_AHEAD=N): see the patch note in exact_patch.py
static int n12_ba_n() {
    static const int n = [] { const char* v = std::getenv("STRATA_PS5_BONUS_AHEAD"); const int x = v ? std::atoi(v) : 0;
                              return x < 0 ? 0 : x > 10 ? 10 : x; }();
    return n;
}
static bool n12_ba_on() { return n12_ba_n() > 0; }
static constexpr uint64_t kN12Boundary = ~0ull;   // demand_predict's ticket for a window-boundary batch (layer 0 next)
namespace {
struct N12Ba {
    struct Req { ExpertSource* src; int32_t cand[10]; int n; uint64_t ticket; };
    std::mutex mu;
    std::condition_variable cv;
    std::thread th;
    bool quit = false;
    std::deque<Req> q;
    int32_t win_tok[16] = {};
    int win_n = 0;
    std::unordered_map<int32_t, std::array<int16_t, 10>> hist;   // token -> its last layer-0 top-10
    uint64_t posted = 0, cands = 0;
    ~N12Ba() {
        { std::lock_guard<std::mutex> l(mu); quit = true; }
        cv.notify_all();
        if (th.joinable()) th.join();
    }
};
N12Ba g_n12_ba;
void n12_ba_loop() {
    for (;;) {
        N12Ba::Req r{};
        {
            std::unique_lock<std::mutex> l(g_n12_ba.mu);
            g_n12_ba.cv.wait(l, [] { return g_n12_ba.quit || !g_n12_ba.q.empty(); });
            if (g_n12_ba.quit) return;
            r = g_n12_ba.q.front();
            g_n12_ba.q.pop_front();
        }
        r.src->demand_predict(0, r.cand, (size_t) r.n, r.ticket, (size_t) n12_ba_n());
    }
}
// the tokens' entries, rank by rank (every token's rank 0 first), without repeats
void n12_ba_post(ExpertSource* src, const int32_t* toks, int n, uint64_t ticket) {
    if (src == nullptr || toks == nullptr || n <= 0) return;
    N12Ba::Req r{src, {}, 0, ticket};
    {
        std::lock_guard<std::mutex> l(g_n12_ba.mu);
        const std::array<int16_t, 10>* e[16];
        int m = 0;
        for (int t = 0; t < n && m < 16; ++t) {
            const auto it = g_n12_ba.hist.find(toks[t]);
            if (it != g_n12_ba.hist.end()) e[m++] = &it->second;
        }
        for (int j = 0; j < 10 && r.n < 10; ++j)
            for (int t = 0; t < m && r.n < 10; ++t) {
                const int32_t x = (*e[t])[(size_t) j];
                bool dup = x < 0;
                for (int q = 0; q < r.n && !dup; ++q) dup = r.cand[q] == x;
                if (!dup) r.cand[r.n++] = x;
            }
        if (r.n == 0) return;
        if (!g_n12_ba.th.joinable()) g_n12_ba.th = std::thread(n12_ba_loop);
        g_n12_ba.q.push_back(r);
        ++g_n12_ba.posted;
        g_n12_ba.cands += (uint64_t) r.n;
    }
    g_n12_ba.cv.notify_one();
}
}  // namespace
// the window's tokens (generate.cpp, before its verify): the rows layer 0's dispatch learns from
void n12_ba_window(const int32_t* toks, int n) {
    if (!n12_ba_on() || toks == nullptr) return;
    std::lock_guard<std::mutex> l(g_n12_ba.mu);
    g_n12_ba.win_n = std::min(n, 16);
    for (int t = 0; t < g_n12_ba.win_n; ++t) g_n12_ba.win_tok[t] = toks[t];
}
// layer 0's routed rows of the window (the dispatch): each row's token keeps its top-10
void n12_ba_learn(int64_t layer, const int32_t* ids, int64_t n_tok, int64_t k) {
    if (!n12_ba_on() || layer != 0 || ids == nullptr || k != 10) return;
    std::lock_guard<std::mutex> l(g_n12_ba.mu);
    if (n_tok != g_n12_ba.win_n) return;
    for (int64_t t = 0; t < n_tok; ++t) {
        std::array<int16_t, 10> a;
        for (int j = 0; j < 10; ++j) a[(size_t) j] = (int16_t) ids[t * 10 + j];
        g_n12_ba.hist[g_n12_ba.win_tok[t]] = a;
    }
}
// a window's bonus token (after its verify, before the draft): read its layer-0 experts while the drafter runs
void n12_ba_bonus(ExpertSource* src, int32_t tok) {
    if (!n12_ba_on()) return;
    n12_ba_post(src, &tok, 1, kN12Boundary);
    static uint64_t calls = 0;
    if (++calls % 300 == 0) {
        std::lock_guard<std::mutex> l(g_n12_ba.mu);
        std::fprintf(stderr, "strata ps5 bonus-ahead: %llu windows, %llu batches posted, %.2f candidates per batch, %zu tokens known\\n",
                     (unsigned long long) calls, (unsigned long long) g_n12_ba.posted,
                     g_n12_ba.posted ? (double) g_n12_ba.cands / (double) g_n12_ba.posted : 0.0, g_n12_ba.hist.size());
    }
}
// the next window's drafts, once it is open (after demand_cache_window): the normal read-ahead path for layer 0
void n12_ba_drafts(ExpertSource* src, const int32_t* toks, int n) {
    if (!n12_ba_on() || src == nullptr) return;
    n12_ba_post(src, toks, n, src->demand_prediction_ticket());
}

// n12 pred-late-thread: STRATA_PS5_PRED_AHEAD_LATE_THREAD=1 (a second read-ahead thread for the late reads)
static bool n12_late_thread_on() {'''
_BA_GATE_OLD = '            ticket!=demand_ahead_ticket_ || layer<=demand_ahead_layer_) { ++demand_ahead_stale_; return; }'
_BA_GATE_NEW = ('            (ticket!=kN12Boundary && (ticket!=demand_ahead_ticket_ || layer<=demand_ahead_layer_))) {   // n12 bonus-ahead\n'
                '            ++demand_ahead_stale_; return;\n        }')
_BA_OWN_OLD = '        if (!n12_late_thread_on() && !demand_ahead_pending_.empty()) { demand_ahead_failed_=true; return; }'
_BA_OWN_NEW = '        if (!n12_late_thread_on() && !n12_ba_on() && !demand_ahead_pending_.empty()) { demand_ahead_failed_=true; return; }'
_BA_PUB_OLD = '        if (n12_late_thread_on()) {   // n12 pred-late-thread: publish and remove only this batch\'s entries'
_BA_PUB_NEW = '        if (n12_late_thread_on() || n12_ba_on()) {   // n12 pred-late-thread / bonus-ahead: only this batch\'s entries'
_BA_CLR_OLD = '        if (!n12_late_thread_on()) demand_ahead_pending_.clear();'
_BA_CLR_NEW = '        if (!n12_late_thread_on() && !n12_ba_on()) demand_ahead_pending_.clear();'
_BA_LEARN_OLD = '        ps5_pred_score(d, ids, n_tok, k, demand_ids, demand_n);   // STRATA_PS5_PRED_DIAG: scoring only\n'
_BA_LEARN_NEW = (_BA_LEARN_OLD +
                 '        n12_ba_learn(d.layers, ids, n_tok, k);   // n12 bonus-ahead: layer 0\'s rows, by token\n')
_BA_GDECL_OLD = 'bool qsa_kv_host_lazy_trim(int64_t cells);\n}'
_BA_GDECL_NEW = ('bool qsa_kv_host_lazy_trim(int64_t cells);\n'
                 'class ExpertSource;   // n12 bonus-ahead (expert_source.cpp)\n'
                 'void n12_ba_window(const int32_t* toks, int n);\n'
                 'void n12_ba_bonus(ExpertSource* src, int32_t tok);\n'
                 'void n12_ba_drafts(ExpertSource* src, const int32_t* toks, int n);\n}')
_BA_GWIN_OLD = '''                src.demand_cache_window();
                exit_if_gpu_fatal("");   // (the test hook counts windows here)'''
_BA_GWIN_NEW = '''                src.demand_cache_window();
                strata::core::n12_ba_window(window.data(), T);                  // n12 bonus-ahead: the rows layer 0 learns from
                if (!first_window) strata::core::n12_ba_drafts(&src, window.data() + 1, T - 1);   // and the drafts' layer 0
                exit_if_gpu_fatal("");   // (the test hook counts windows here)'''
_BA_GBON_OLD = '''
                logits_pos_dump(ver, a, (int) rounds + 1);   // STRATA_DUMP_LOGITS_WINDOWS (Spec 09)
                if (from_sfx) { ++sfx_windows;'''
_BA_GBON_NEW = '''
                if (a >= 0 && a < T) strata::core::n12_ba_bonus(&src, outv[(size_t) a]);   // n12 bonus-ahead: the next window's first token
                logits_pos_dump(ver, a, (int) rounds + 1);   // STRATA_DUMP_LOGITS_WINDOWS (Spec 09)
                if (from_sfx) { ++sfx_windows;'''
PATCHES['bonus-ahead'] = dict(edits=[
    (ES, [(_BA_INC_OLD, _BA_INC_NEW), (_BA_HELP_OLD, _BA_HELP_NEW), (_BA_GATE_OLD, _BA_GATE_NEW), (_BA_OWN_OLD, _BA_OWN_NEW),
          (_BA_PUB_OLD, _BA_PUB_NEW), (_BA_CLR_OLD, _BA_CLR_NEW), (_BA_LEARN_OLD, _BA_LEARN_NEW)]),
    (GEN, [(_BA_GDECL_OLD, _BA_GDECL_NEW), (_BA_GWIN_OLD, _BA_GWIN_NEW), (_BA_GBON_OLD, _BA_GBON_NEW)])])

# ---- mirror-read (13 Nov 2026): STRATA_PS5_MIRROR=PATH, a byte-identical copy of experts.bin on a second drive (a USB
# NVMe on the APU's own USB controller, beside the M.2's PCIe link). Every O_DIRECT read of experts.bin goes to the
# drive expected to finish it first: bytes queued / bandwidth, per drive. A read the copy cannot serve, or a failed one,
# comes from experts.bin, so the bytes are always experts.bin's. Unset: nothing changes.
_MR_HELP_OLD = '''/// #286: an unbuffered file handle - a HANDLE on Windows, an O_DIRECT descriptor (as a pointer-sized integer) on Linux.
void close_direct(void* h) {
#if defined(_WIN32)
    CloseHandle((HANDLE) h);
#else
    ::close((int) (intptr_t) h);
#endif
}'''
_MR_HELP_NEW = '''#if defined(__linux__)
// ---- n12 STRATA_PS5_MIRROR=PATH (opt-in, 13 Nov 2026): a byte-identical copy of experts.bin on a second drive (a USB
// NVMe on the APU's own USB controller, beside the M.2's PCIe link). read_direct sends every O_DIRECT read of
// experts.bin (decode demand reads, read-ahead, prompt staging) to the drive expected to finish it first: the bytes
// already queued on that drive plus the read, over its bandwidth (the copy's measured when it attaches, or
// STRATA_PS5_MIRROR_MBPS; experts.bin's STRATA_PS5_MAIN_MBPS, default 5500), plus STRATA_PS5_MIRROR_LAT_US (default
// 150) for the USB round trip. A read the copy does not hold, or one it fails, comes from experts.bin, so the bytes are
// always experts.bin's. The copy attaches only after 32 sampled 64 KiB blocks equal experts.bin's; 8 failed reads turn
// it off. STRATA_PS5_MIRROR_FORCE=1 sends every read the copy holds to it (correctness tests). Unset: nothing changes.
struct N12Mirror {
    std::mutex mu;
    int fd = -1;                                          // the copy (O_DIRECT); -1 = off
    std::atomic<int> main_fd[4] = {-1, -1, -1, -1};       // experts.bin's O_DIRECT descriptors the copy stands in for
    std::string main_path;
    std::vector<std::string> rejected;
    uint64_t size = 0, align = 512;                       // a read must end inside the copy and meet its alignment
    double main_bps = 5.5e9, mirror_bps = 0.85e9, lat_s = 150e-6;
    bool force = false;
    std::atomic<bool> on{false};
    std::atomic<int64_t> inflight[2]{};                   // bytes submitted, not yet complete: [0] experts.bin, [1] copy
    std::atomic<uint64_t> reqs[2]{}, bytes[2]{}, batches{0}, failed{0};
};
N12Mirror g_n12m;
bool n12m_main(int f) {
    for (const auto& x : g_n12m.main_fd) if (f >= 0 && x.load(std::memory_order_relaxed) == f) return true;
    return false;
}
void n12m_forget(int f) {   // close_direct: the number may come back for another file
    for (auto& x : g_n12m.main_fd) { int v = f; x.compare_exchange_strong(v, -1); }
}
double n12m_env(const char* k, double dflt) {
    const char* e = std::getenv(k);
    return e != nullptr && *e != 0 ? std::strtod(e, nullptr) : dflt;
}
uint64_t n12m_next(uint64_t& x) { x = x * 6364136223846793005ull + 1442695040888963407ull; return x >> 17; }
// 32 sampled 64 KiB blocks of the copy against experts.bin: the first, the last whole one and 30 at random
bool n12m_same(int a, int b, uint64_t size, std::string& why) {
    const size_t blk = 64u << 10;
    const uint64_t slots = size / blk;
    if (slots == 0) { why = "shorter than 64 KiB"; return false; }
    void* p = nullptr;
    void* q = nullptr;
    if (posix_memalign(&p, 4096, blk) != 0) p = nullptr;
    if (posix_memalign(&q, 4096, blk) != 0) q = nullptr;
    bool same = p != nullptr && q != nullptr;
    if (!same) why = "no buffer";
    uint64_t x = 0x9e3779b97f4a7c15ull ^ size;
    for (int i = 0; same && i < 32; ++i) {
        const uint64_t k = i == 0 ? 0 : i == 1 ? slots - 1 : n12m_next(x) % slots;
        const off_t off = (off_t) (k * blk);
        if (::pread(a, p, blk, off) != (ssize_t) blk || ::pread(b, q, blk, off) != (ssize_t) blk) {
            why = "a read failed (" + std::string(std::strerror(errno)) + ")";
            same = false;
        } else if (std::memcmp(p, q, blk) != 0) {
            why = "different bytes at offset " + std::to_string((unsigned long long) off);
            same = false;
        }
    }
    std::free(p);
    std::free(q);
    return same;
}
// the copy's speed: 48 random 2 MiB reads, 4 at a time
double n12m_probe(int fd, uint64_t size) {
    const size_t req = 2u << 20;
    if (size < 8 * (uint64_t) req) return 0;
    std::atomic<int> next{0};
    std::atomic<bool> bad{false};
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> th;
    for (int i = 0; i < 4; ++i)
        th.emplace_back([&, i] {
            void* buf = nullptr;
            if (posix_memalign(&buf, 4096, req) != 0) { bad = true; return; }
            uint64_t x = 0x51ed2701u + 977u * (uint64_t) i;
            while (next.fetch_add(1) < 48) {
                const off_t off = (off_t) (n12m_next(x) % ((size - req) / 4096) * 4096);
                if (::pread(fd, buf, req, off) != (ssize_t) req) { bad = true; break; }
            }
            std::free(buf);
        });
    for (auto& t : th) t.join();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return bad.load() || s <= 0 ? 0 : 48.0 * (double) req / s;
}
// open_direct / open_prompt_direct of experts.bin: attach the copy (once), and these descriptors to it
void n12m_attach(const std::vector<std::string>& paths, const std::vector<void*>& fds, bool contiguous) {
    const char* path = std::getenv("STRATA_PS5_MIRROR");
    if (path == nullptr || *path == 0 || !contiguous || paths.size() != 1 || fds.size() != 1) return;
    N12Mirror& m = g_n12m;
    std::lock_guard<std::mutex> lk(m.mu);
    const int main_fd = (int) (intptr_t) fds[0];
    if (m.fd < 0) {
        for (const std::string& r : m.rejected) if (r == paths[0]) return;
        std::string why;
        const int fd = ::open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fd < 0) why = "cannot open it with O_DIRECT (" + std::string(std::strerror(errno)) + ")";
        const off_t msz = ::lseek(main_fd, 0, SEEK_END), csz = fd >= 0 ? ::lseek(fd, 0, SEEK_END) : (off_t) -1;
        if (why.empty() && (csz <= 0 || msz <= 0 || csz > msz))
            why = "its length " + std::to_string((long long) csz) + " does not fit experts.bin's " + std::to_string((long long) msz);
        if (why.empty()) (void) n12m_same(main_fd, fd, (uint64_t) csz, why);
        if (!why.empty()) {
            std::fprintf(stderr, "strata ps5 mirror: %s beside %s: %s; off\\n", path, paths[0].c_str(), why.c_str());
            if (fd >= 0) ::close(fd);
            m.rejected.push_back(paths[0]);
            return;
        }
        {   // 512-byte reads at a 512-byte offset (the direct cache fills): else only 4 KiB-aligned reads go there
            void* p = nullptr;
            if (posix_memalign(&p, 4096, 8192) == 0) {
                m.align = ::pread(fd, (uint8_t*) p + 512, 1024, 512) == 1024 ? 512 : 4096;
                std::free(p);
            } else m.align = 4096;
        }
        m.size = (uint64_t) csz;
        m.main_bps = n12m_env("STRATA_PS5_MAIN_MBPS", 5500) * 1e6;
        m.lat_s = n12m_env("STRATA_PS5_MIRROR_LAT_US", 150) * 1e-6;
        const double probed = n12m_probe(fd, m.size);
        const double set = n12m_env("STRATA_PS5_MIRROR_MBPS", 0);
        m.mirror_bps = set > 0 ? set * 1e6 : probed > 0 ? probed : 0.85e9;
        const char* fo = std::getenv("STRATA_PS5_MIRROR_FORCE");
        m.force = fo != nullptr && fo[0] == '1';
        m.fd = fd;
        m.main_path = paths[0];
        std::fprintf(stderr, "strata ps5 mirror: %s (%.2f of %.2f GB; 32 sampled blocks equal) beside %s: copy %.0f MB/s "
                             "(probe %.0f), experts.bin %.0f MB/s, +%.0f us per read, %llu-byte alignment%s\\n",
                     path, (double) csz / 1e9, (double) msz / 1e9, paths[0].c_str(), m.mirror_bps / 1e6, probed / 1e6,
                     m.main_bps / 1e6, m.lat_s * 1e6, (unsigned long long) m.align,
                     m.force ? "; FORCE: every read it holds" : "");
    } else if (paths[0] != m.main_path) return;
    bool placed = false;
    for (auto& x : m.main_fd) if (x.load() == main_fd) placed = true;
    for (auto& x : m.main_fd) {
        int v = -1;
        if (!placed && x.compare_exchange_strong(v, main_fd)) placed = true;
    }
    if (placed) m.on.store(true, std::memory_order_release);
}
struct N12MirrorBatch {   // read_direct: the bytes this batch has queued on each drive
    int64_t out[2] = {0, 0};
    bool any_copy = false;   // a request went to the copy (checked for failed reads after the waves)
    void done(uint8_t dev, uint64_t n) {
        if (dev == 0) return;
        out[dev - 1] -= (int64_t) n;
        g_n12m.inflight[dev - 1].fetch_sub((int64_t) n, std::memory_order_relaxed);
    }
    ~N12MirrorBatch() {
        for (int d = 0; d < 2; ++d) if (out[d] > 0) g_n12m.inflight[d].fetch_sub(out[d], std::memory_order_relaxed);
    }
};
// each request of experts.bin to the drive expected to finish it first (n12_dev: 1 experts.bin, 2 the copy)
template <class R>
void n12m_route(std::vector<R>& req, bool dst_is_addr, N12MirrorBatch& b) {
    N12Mirror& m = g_n12m;
    int64_t q[2] = {m.inflight[0].load(std::memory_order_relaxed), m.inflight[1].load(std::memory_order_relaxed)};
    for (R& r : req) {
        if (!n12m_main(r.fd)) continue;
        const uint64_t mis = (r.a0 | r.size | (dst_is_addr ? r.pos : 0)) & (m.align - 1);
        bool copy = r.a0 + r.size <= m.size && mis == 0;
        if (copy && !m.force)
            copy = (double) (q[1] + (int64_t) r.size) / m.mirror_bps + m.lat_s < (double) (q[0] + (int64_t) r.size) / m.main_bps;
        const int d = copy ? 1 : 0;
        r.n12_main = r.fd;
        if (copy) r.fd = m.fd;
        r.n12_dev = (uint8_t) (d + 1);
        b.any_copy = b.any_copy || copy;
        q[d] += (int64_t) r.size;
        b.out[d] += (int64_t) r.size;
        m.reqs[d].fetch_add(1, std::memory_order_relaxed);
        m.bytes[d].fetch_add(r.size, std::memory_order_relaxed);
    }
    for (int d = 0; d < 2; ++d) if (b.out[d] != 0) m.inflight[d].fetch_add(b.out[d], std::memory_order_relaxed);
    const uint64_t k = m.batches.fetch_add(1, std::memory_order_relaxed) + 1;
    if ((k & 4095) == 0) {
        const double b0 = (double) m.bytes[0].load(), b1 = (double) m.bytes[1].load();
        std::fprintf(stderr, "strata ps5 mirror: %llu batches; experts.bin %llu reads %.2f GB, copy %llu reads %.2f GB "
                             "(%.1f%% of the bytes); %llu failed copy reads\\n",
                     (unsigned long long) k, (unsigned long long) m.reqs[0].load(), b0 / 1e9,
                     (unsigned long long) m.reqs[1].load(), b1 / 1e9, b0 + b1 > 0 ? 100.0 * b1 / (b0 + b1) : 0.0,
                     (unsigned long long) m.failed.load());
    }
}
#endif

/// #286: an unbuffered file handle - a HANDLE on Windows, an O_DIRECT descriptor (as a pointer-sized integer) on Linux.
void close_direct(void* h) {
#if defined(_WIN32)
    CloseHandle((HANDLE) h);
#else
#if defined(__linux__)
    n12m_forget((int) (intptr_t) h);   // n12 STRATA_PS5_MIRROR
#endif
    ::close((int) (intptr_t) h);
#endif
}'''
_MR_OPEN_OLD = '''        direct_.push_back((void*) (intptr_t) fd);
    }
'''
_MR_OPEN_NEW = '''        direct_.push_back((void*) (intptr_t) fd);
    }
    n12m_attach(paths_, direct_, role_ptr_.empty());   // n12 STRATA_PS5_MIRROR
'''
_MR_POPEN_OLD = '''        pdirect_.push_back((void*) (intptr_t) fd);
    }
'''
_MR_POPEN_NEW = '''        pdirect_.push_back((void*) (intptr_t) fd);
    }
    n12m_attach(paths_, pdirect_, role_ptr_.empty());   // n12 STRATA_PS5_MIRROR
'''
_MR_REQ_OLD = '    struct Req { int fd; uint64_t a0, size, pos; };'
_MR_REQ_NEW = '    struct Req { int fd; uint64_t a0, size, pos; int n12_main = -1; uint8_t n12_dev = 0; };   // n12 STRATA_PS5_MIRROR: the last two'
_MR_ROUTE_OLD = '    sc.got.assign(sc.req.size(), -1);\n'
_MR_ROUTE_NEW = ('    sc.got.assign(sc.req.size(), -1);\n'
                 '    N12MirrorBatch n12mb;   // n12 STRATA_PS5_MIRROR: each read to the drive expected to finish it first\n'
                 '    if (!progress && g_n12m.on.load(std::memory_order_acquire)) n12m_route(sc.req, direct_dst, n12mb);\n')
_MR_DONE_OLD = '''                else sc.got[(size_t) e.data] = e.res;
                if (e.res < 0 || e.res2 != 0) ok = false;'''
_MR_DONE_NEW = '''                else { sc.got[(size_t) e.data] = e.res; n12mb.done(sc.req[(size_t) e.data].n12_dev, sc.req[(size_t) e.data].size); }
                const bool n12_copy = e.data >= w0 && e.data < w0 + queued && sc.req[(size_t) e.data].n12_dev == 2;
                if (e.res < 0 || e.res2 != 0) { if (n12_copy) sc.got[(size_t) e.data] = -1; else ok = false; }   // n12: read again below'''
_MR_RETRY_OLD = '''    if (!ok) return false;
    for (const Window& x : sc.win) {
        // a request may run past the end of the file: only the role's own bytes have to arrive'''
_MR_RETRY_NEW = '''    if (ok && n12mb.any_copy)   // n12 STRATA_PS5_MIRROR: a failed or short read of the copy, again from experts.bin
        for (size_t i = 0; ok && i < sc.req.size(); ++i) {
            const Req& r = sc.req[i];
            if (r.n12_dev != 2 || sc.got[i] == (int64_t) r.size) continue;
            uint8_t* dst = direct_dst ? (uint8_t*) (uintptr_t) r.pos : sc.buf + r.pos;
            const long long was = (long long) sc.got[i];
            ok = pread_full(r.n12_main, dst, r.size, r.a0);
            if (ok) sc.got[i] = (int64_t) r.size;
            const uint64_t nf = g_n12m.failed.fetch_add(1, std::memory_order_relaxed) + 1;
            std::fprintf(stderr, "strata ps5 mirror: copy read failed at %llu (%lld); read from experts.bin%s\\n",
                         (unsigned long long) r.a0, was, nf >= 8 ? "; the copy is off" : "");
            if (nf >= 8) g_n12m.on.store(false);
        }
    if (!ok) return false;
    for (const Window& x : sc.win) {
        // a request may run past the end of the file: only the role's own bytes have to arrive'''
PATCHES['mirror-read'] = dict(edits=[(ES, [(_MR_HELP_OLD, _MR_HELP_NEW), (_MR_OPEN_OLD, _MR_OPEN_NEW),
                                           (_MR_POPEN_OLD, _MR_POPEN_NEW), (_MR_REQ_OLD, _MR_REQ_NEW),
                                           (_MR_ROUTE_OLD, _MR_ROUTE_NEW), (_MR_DONE_OLD, _MR_DONE_NEW),
                                           (_MR_RETRY_OLD, _MR_RETRY_NEW)])])

# mtp-sl-iq4xs (13 Nov 2026, IQ2_XS): STRATA_PS5_MTP_SL's in-place shortlist head also over an IQ4_XS output head.
# IQ2_XS ships its head as IQ4_XS (1,360-byte rows) where IQ3_S has Q6_K (2,100); without this the engine refuses to
# start with STRATA_PS5_MTP_SL set ("needs ... the plain Q6_K head"). A Q6_K head runs exactly as before (same check,
# same kernel); an IQ4_XS head gets head_gather_iq4xs: the Q6_K kernel's layout (a quad per row, FP32 x in LDS, FP32
# sums in a fixed order, no atomics) over ggml's block_iq4_xs. Drafts only: the verify window decides every token.
SLH = 'v/t5/ecap-rank-build/ps5_mtp_sl.hip'
_SLI_KERNEL_OLD = '__global__ void scatter_kernel('
_SLI_KERNEL_NEW = '''// n12 mtp-sl-iq4xs: an IQ4_XS head (block_iq4_xs, 136 bytes: d FP16 | scales_h 16 bits | scales_l[4] | qs[128]).
// Lane q of a quad owns sub-blocks 2q and 2q + 1, i.e. qs[32q .. 32q + 31]; in sub-block ib, byte j holds weight
// 32ib + j (low nibble) and 32ib + 16 + j (high nibble), w = d * (ls - 32) * kvalues_iq4nl[nibble] with the 6-bit
// ls = scales_l[ib / 2] nibble (ib & 1) | scales_h bits 2ib, 2ib + 1 << 4 (ggml dequantize_row_iq4_xs).
constexpr int kBytesIq4 = 136;   // sizeof(block_iq4_xs)
__constant__ float kIq4Values[16] = {-127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
                                     1.0f, 13.0f, 25.0f, 38.0f, 53.0f, 69.0f, 89.0f, 113.0f};

struct IQ4R {
    uint4 q0, q1;    // qs[32q .. 32q + 15], qs[32q + 16 .. 32q + 31]
    uint32_t h0;     // d (FP16 bits) | scales_h << 16
    uint32_t sl;     // scales_l[0 .. 3]
};

__device__ __forceinline__ IQ4R load_iq4(const uint8_t* __restrict__ sb, int q) {
    IQ4R r;   // 8-byte aligned 16-byte loads, as ps5_dense_mmv.hip's quad::IQ4XS::load
    r.q0 = *reinterpret_cast<const uint4*>(sb + 8 + 32 * q);
    r.q1 = *reinterpret_cast<const uint4*>(sb + 8 + 32 * q + 16);
    r.h0 = *reinterpret_cast<const uint32_t*>(sb);
    r.sl = *reinterpret_cast<const uint32_t*>(sb + 4);
    return r;
}

// This lane's 64 products of one super-block against x (xs: the super-block's 256 values in LDS, kv: the 16 values).
__device__ __forceinline__ float iq4_dot(const IQ4R& r, int q, const float* __restrict__ xs, const float* __restrict__ kv) {
    const float d = __half2float(__ushort_as_half((unsigned short) (r.h0 & 0xffffu)));
    const uint32_t sh = r.h0 >> 16;
    const uint32_t Q[8] = {r.q0.x, r.q0.y, r.q0.z, r.q0.w, r.q1.x, r.q1.y, r.q1.z, r.q1.w};
    float res = 0.0f;
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) {
        const int ib = 2 * q + k2;
        const int ls = (int) (((r.sl >> (8 * (ib >> 1) + 4 * (ib & 1))) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4));
        const float* xb = xs + 32 * ib;
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t v = Q[4 * k2 + j];   // qs[16ib + 4j .. 16ib + 4j + 3]
            const float4 lo = *reinterpret_cast<const float4*>(xb + 4 * j);
            const float4 hi = *reinterpret_cast<const float4*>(xb + 16 + 4 * j);
            acc = fmaf(kv[v & 0xFu], lo.x, acc);
            acc = fmaf(kv[(v >> 8) & 0xFu], lo.y, acc);
            acc = fmaf(kv[(v >> 16) & 0xFu], lo.z, acc);
            acc = fmaf(kv[(v >> 24) & 0xFu], lo.w, acc);
            acc = fmaf(kv[(v >> 4) & 0xFu], hi.x, acc);
            acc = fmaf(kv[(v >> 12) & 0xFu], hi.y, acc);
            acc = fmaf(kv[(v >> 20) & 0xFu], hi.z, acc);
            acc = fmaf(kv[v >> 28], hi.w, acc);
        }
        res = fmaf(d * (float) (ls - 32), acc, res);
    }
    return res;
}

__global__ void __launch_bounds__(kThreads) head_gather_iq4xs(const uint8_t* __restrict__ W, long long row_bytes,
                                                             const int32_t* __restrict__ ids, int n,
                                                             const float* __restrict__ x, float* __restrict__ y) {
    __shared__ __align__(16) float xs[kNin];
    __shared__ float kv[16];
    for (int i = threadIdx.x; i < kNin / 4; i += kThreads)
        reinterpret_cast<float4*>(xs)[i] = reinterpret_cast<const float4*>(x)[i];
    if (threadIdx.x < 16) kv[threadIdx.x] = kIq4Values[threadIdx.x];
    __syncthreads();
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, q = lane & 3;
    const int r = blockIdx.x * kRows + wave * 8 + (lane >> 2);
    const int id = r < n ? ids[r] : -1;   // the same in the four lanes of a quad
    float acc = 0.0f;
    if (id >= 0) {
        const uint8_t* row = W + (size_t) id * (size_t) row_bytes;
        IQ4R cur = load_iq4(row, q);
#pragma unroll 1
        for (int sb = 0; sb < kSb; ++sb) {
            IQ4R nxt = cur;
            if (sb + 1 < kSb) nxt = load_iq4(row + (size_t) (sb + 1) * kBytesIq4, q);
            acc += iq4_dot(cur, q, xs + 256 * sb, kv);
            cur = nxt;
        }
    }
    acc += __shfl_xor(acc, 1);
    acc += __shfl_xor(acc, 2);
    if (q == 0 && r < n) y[r] = id >= 0 ? acc : __uint_as_float(0xff800000u);   // -inf: never picked by the sampler
}

__global__ void scatter_kernel('''
_SLI_LAUNCH_OLD = '''    if (ggml_type != 14 || n_in != kNin || row_bytes != (long long) kSb * kBytes || n <= 0 || w == nullptr ||
        ids == nullptr || x == nullptr || y == nullptr)
        return false;
    hipLaunchKernelGGL(head_gather_q6k, dim3((unsigned) ((n + kRows - 1) / kRows)), dim3(kThreads), 0,
                       (hipStream_t) stream, (const uint8_t*) w, row_bytes, ids, n, x, y);
    return hipGetLastError() == hipSuccess;'''
_SLI_LAUNCH_NEW = '''    if (ggml_type == 23 && n_in == kNin && row_bytes == (long long) kSb * kBytesIq4 && n > 0 && w != nullptr &&
        ids != nullptr && x != nullptr && y != nullptr) {   // n12 mtp-sl-iq4xs: an IQ4_XS head
        hipLaunchKernelGGL(head_gather_iq4xs, dim3((unsigned) ((n + kRows - 1) / kRows)), dim3(kThreads), 0,
                           (hipStream_t) stream, (const uint8_t*) w, row_bytes, ids, n, x, y);
        return hipGetLastError() == hipSuccess;
    }
    if (ggml_type != 14 || n_in != kNin || row_bytes != (long long) kSb * kBytes || n <= 0 || w == nullptr ||
        ids == nullptr || x == nullptr || y == nullptr)
        return false;
    hipLaunchKernelGGL(head_gather_q6k, dim3((unsigned) ((n + kRows - 1) / kRows)), dim3(kThreads), 0,
                       (hipStream_t) stream, (const uint8_t*) w, row_bytes, ids, n, x, y);
    return hipGetLastError() == hipSuccess;'''
_SLI_USABLE_OLD = '''        const bool usable = head->type() == 14 && g_->n_embd == 2560 && row_bytes == 2100 && !packed &&
                            (head->device() < 0 || head->device() == device_);'''
_SLI_USABLE_NEW = '''        // n12 mtp-sl-iq4xs: an IQ4_XS head (IQ2_XS's, 1,360 bytes a row) is read in place as well (ps5_mtp_sl.hip)
        const bool usable = ((head->type() == 14 && row_bytes == 2100 && !packed) || (head->type() == 23 && row_bytes == 1360)) &&
                            g_->n_embd == 2560 && (head->device() < 0 || head->device() == device_);'''
_SLI_LOG_OLD = '''                             "slots, read in place from the Q6_K head (at most %.1f MiB a step, was %.1f)\\n",
                     ps5_sl_path(), (long long) n_s, cap_c, (double) (n_s + cap_c) * (double) row_bytes / 1048576.0,'''
_SLI_LOG_NEW = '''                             "slots, read in place from the %s head (at most %.1f MiB a step, was %.1f)\\n",
                     ps5_sl_path(), (long long) n_s, cap_c, head->type() == 23 ? "IQ4_XS" : "Q6_K",
                     (double) (n_s + cap_c) * (double) row_bytes / 1048576.0,'''
PATCHES['mtp-sl-iq4xs'] = dict(edits=[(SLH, [(_SLI_KERNEL_OLD, _SLI_KERNEL_NEW), (_SLI_LAUNCH_OLD, _SLI_LAUNCH_NEW)]),
                                      (MTP, [(_SLI_USABLE_OLD, _SLI_USABLE_NEW), (_SLI_LOG_OLD, _SLI_LOG_NEW)])])
