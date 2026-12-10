"""Round 2 spec 04 (11 Nov 2026): the fixed per-layer path. PATCHES entries for q38_variant_build.py.

Copy this folder next to q38_variant_build.py as 04-layer-fixed-costs/ and register it at the end of
q38_variant_patches.py:

    _lf = _P(__file__).resolve().parent / '04-layer-fixed-costs/lf_patch.py'
    if _lf.exists():
        _s4 = _u.spec_from_file_location('lf_patch', str(_lf))
        _m4 = _u.module_from_spec(_s4)
        _s4.loader.exec_module(_m4)
        PATCHES.update(_m4.PATCHES)

Patches (every one opt-in; with its variables unset the engine runs the code that was there):

  lf-prof    verify.cpp only. STRATA_PS5_LF_PROF=1 (with STRATA_VERIFY_PROFILE=1): three more stamps in the router
             stage (27 after the router GEMV, 28 after the top-10, 29 after the entry cap; slots no stamp uses while
             STRATA_PS5_HC_V2 runs) and one log line per window size and layer kind at the end of a request:
             "strata ps5 lf split: T=4 GDN layers=... us/layer: hc-read1 .. router-gemv .. top10 .. ecap .. bell ..".
  lf-router  needs lf-prof first. New object ps5-lf.o (ps5_lf.hip).
             STRATA_PS5_LF_ECAP=1: the entry cap by ps5lf::ecap_fast (same bits as ps5_verify_ecap_rank).
             STRATA_PS5_LF_TAIL=1: top-10 + entry cap + doorbell_publish_res in one launch (ps5lf::router_tail, same
             bits), only on the path the PS5 service takes; anything else keeps the three kernels.
  lf-hc3     New object ps5-hc-v3.o (ps5_hc_v3.hip). STRATA_PS5_HC_V3=1: the two-kernel hyper-connection read, bitwise
             the v2 read (needs STRATA_PS5_HC_V2=1); STRATA_PS5_HC_V3_PRED=1 also takes it for the read-ahead
             prediction's read (that one is the engine's v1 persistent read today; its bits only steer read-ahead).
  lf-host    expert_source.cpp only. STRATA_PS5_LF_HOST=1 (per-window host histograms), STRATA_PS5_PA_CPU,
             STRATA_PS5_PA_SPIN_MS, STRATA_PS5_JOIN_SPIN=1, STRATA_PS5_MU_SPIN=1, STRATA_PS5_AIO_POLL=1.

Build order: ... r9 patches ... lf-prof lf-router lf-hc3 lf-host. check_anchors.py checks every anchor against
ps5/engine-src/r9/ in that order.
"""

VERIFY = 'v/t5/ecap-rank-build/verify.cpp'
SOURCE = 'v/t5/tail-build/expert_source.cpp'

HIP_CMD = ['/opt/rocm/bin/amdclang++', '-O3', '-std=c++20', '--offload-arch=gfx1013', '-fPIC', '-D__HIP_PLATFORM_AMD__=1',
           '-DSTRATA_VERIFY_MAX_T=16', '-I/data/build/Strata-q38-serve-20261104/include', '-x', 'hip', '-c', '{src}',
           '-o', '{obj}']

# ------------------------------------------------------------------------------------------------ shared anchors
A_INCLUDE = '#include "strata/core/verify.hpp"\n'
A_HCV2_FLAG = ('inline bool g_ps5_hc_v2() { static const bool on = [] { const char* v = std::getenv("STRATA_PS5_HC_V2"); '
               'return v != nullptr && v[0] == \'1\'; }(); return on; }\n')
A_HCV2_INIT = '    if (g_ps5_hc_v2()) (void) ps5mmv::hc_v2_init();   // prints whether it runs\n'

# ================================================================================================ lf-prof
PROF_FLAGS = r'''// round 2 spec 04 (11 Nov 2026), opt-in STRATA_PS5_LF_PROF=1 with STRATA_VERIFY_PROFILE=1: the router stage split
inline bool g_ps5_lf_prof() { static const bool on = [] { const char* v = std::getenv("STRATA_PS5_LF_PROF"); return v != nullptr && v[0] == '1'; }(); return on; }
// [window size T 1..8][GDN, QSA][hc-read1, router GEMV, top-10, entry cap, doorbell] in ns, and the layers counted
double g_lf_split[9][2][5] = {};
long long g_lf_split_n[9][2] = {};
void lf_split_report() {
    if (!g_ps5_lf_prof()) return;
    for (int t = 1; t <= 8; ++t)
        for (int k = 0; k < 2; ++k) {
            const long long c = g_lf_split_n[t][k];
            if (c == 0) continue;
            const double* d = g_lf_split[t][k];
            std::fprintf(stderr, "strata ps5 lf split: T=%d %s layers=%lld us/layer: hc-read1 %.1f router-gemv %.1f top10 %.1f "
                                 "ecap %.1f bell %.1f\n", t, k ? "QSA" : "GDN", c, d[0] / 1e3 / (double) c,
                         d[1] / 1e3 / (double) c, d[2] / 1e3 / (double) c, d[3] / 1e3 / (double) c, d[4] / 1e3 / (double) c);
        }
    std::memset(g_lf_split, 0, sizeof g_lf_split);
    std::memset(g_lf_split_n, 0, sizeof g_lf_split_n);
}
'''

P_ROUTER_OLD = '''                bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) w_router->data, logits_ + tb * NE, NE, N,
                                          NE, n, cs);
                native_router_top10_multi(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n, cs);
'''
P_ROUTER_NEW = '''                bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) w_router->data, logits_ + tb * NE, NE, N,
                                          NE, n, cs);
                if (g_ps5_lf_prof()) stamp(l, 27, grp);   // round 2 spec 04: the router GEMV ends (STRATA_PS5_LF_PROF)
                native_router_top10_multi(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n, cs);
                if (g_ps5_lf_prof()) stamp(l, 28, grp);   // ... the top-10 ends
'''
P_ECAP_OLD = '''            catch (const std::exception& e) {err = e.what(); return false;}
        }
        if (rs_on_ && G == 1 && n <= 8 && T <= 8)
'''
P_ECAP_NEW = '''            catch (const std::exception& e) {err = e.what(); return false;}
        }
        if (g_ps5_lf_prof() && n > 1) stamp(l, 29, grp);   // round 2 spec 04: the entry cap ends
        if (rs_on_ && G == 1 && n <= 8 && T <= 8)
'''
P_ACC_OLD = '        if (l + 1 < le_) prof_sum_[kind][25] += gap(at(l + 1, 0), at(l, 24));\n'
P_ACC_NEW = '''        if (g_ps5_lf_prof() && last_t_ >= 1 && last_t_ <= 8) {   // round 2 spec 04: the router stage, split
            // stamps are not cleared between windows: a slot this window did not stamp holds an older (smaller) clock,
            // so every stamp must lie inside [16, 17] of THIS layer in this window
            const unsigned long long s16 = at(l, 16), s32 = at(l, 32), s27 = at(l, 27), s28 = at(l, 28), s29 = at(l, 29),
                                     s17 = at(l, 17);
            if (s16 != 0 && s16 <= s32 && s32 <= s27 && s27 <= s17) {
                double* d = g_lf_split[last_t_][kind];
                d[0] += (double) (s32 - s16);
                d[1] += (double) (s27 - s32);
                if (s27 <= s28 && s28 <= s29 && s29 <= s17) {
                    d[2] += (double) (s28 - s27);
                    d[3] += (double) (s29 - s28);
                    d[4] += (double) (s17 - s29);
                } else {
                    d[4] += (double) (s17 - s27);   // STRATA_PS5_LF_TAIL: top-10, entry cap and doorbell are one kernel
                }
                ++g_lf_split_n[last_t_][kind];
            }
        }
        if (l + 1 < le_) prof_sum_[kind][25] += gap(at(l + 1, 0), at(l, 24));
'''
P_REPORT_OLD = '''    std::snprintf(b, sizeof b, " | total %.2f ms/window over %lld windows", total / 1e6 / (double) prof_windows_, (long long) prof_windows_);
    out += b;
'''
P_REPORT_NEW = P_REPORT_OLD + '    lf_split_report();   // round 2 spec 04 (STRATA_PS5_LF_PROF)\n'

LF_PROF = dict(
    edits=[(VERIFY, [
        (A_HCV2_FLAG, A_HCV2_FLAG + PROF_FLAGS),
        (P_ROUTER_OLD, P_ROUTER_NEW),
        (P_ECAP_OLD, P_ECAP_NEW),
        (P_ACC_OLD, P_ACC_NEW),
        (P_REPORT_OLD, P_REPORT_NEW),
    ])],
    objects=[],
)

# ================================================================================================ lf-router
ROUTER_DECL = r'''
// round 2 spec 04 (11 Nov 2026), opt-in STRATA_PS5_LF_ECAP=1 / STRATA_PS5_LF_TAIL=1 (ps5-lf.o): the router stage
namespace ps5lf {
bool lf_init(bool ecap, bool tail);
bool tail_ready();
bool ecap_fast(int32_t* ids, float* w, int n, int k, int cap, bool rank_fold, void* stream);
bool router_tail(const float* logits, int32_t* ids, float* w, int n_tok, int cap, bool rank_fold, const float* x,
                 const int32_t* d_res, int n_expert, long long n_x, float* x_out, int32_t* ids_out, uint32_t* seq,
                 void* stream);
}  // namespace ps5lf
'''
ROUTER_FLAGS = r'''inline bool g_ps5_lf_ecap() { static const bool on = [] { const char* v = std::getenv("STRATA_PS5_LF_ECAP"); return v != nullptr && v[0] == '1'; }(); return on; }
inline bool g_ps5_lf_tail() { static const bool on = [] { const char* v = std::getenv("STRATA_PS5_LF_TAIL"); return v != nullptr && v[0] == '1'; }(); return on; }
'''
R_INIT_NEW = A_HCV2_INIT + ('    if (g_ps5_lf_ecap() || g_ps5_lf_tail()) (void) ps5lf::lf_init(g_ps5_lf_ecap(), g_ps5_lf_tail());'
                            '   // round 2 spec 04\n')
R_TAIL_OLD = '''        bool sg_ready = false;
        if (dec_batch && n > 1 && w_router != nullptr && native_router_enabled() && NE == 512 && K == 10) {
'''
R_TAIL_NEW = '''        bool sg_ready = false;
        // round 2 spec 04, STRATA_PS5_LF_TAIL=1: the top-10, the entry cap and the doorbell in one launch
        // (ps5lf::router_tail, the same bits), only on the path the PS5 service takes: the batched router without the
        // shared-expert gate in it, no route prior, no resident swap, no route statistics, the host plans, and the
        // doorbell publishes with doorbell_publish_res.  Anything else: the three kernels, as before.
        const bool lf_tail = g_ps5_lf_tail() && ps5lf::tail_ready() && dec_batch && n > 1 && n <= 8 &&
                             w_router != nullptr && w_sgi == nullptr && native_router_enabled() && NE == 512 && K == 10 &&
                             g_route_prior() <= 0.0f && route_resident_cfg().margin <= 0.0f && !rs_on_ && !ar_on() &&
                             !device_plan_ && !g_doorbell_store && !remote_opt_ && !always_publish_;
        if (dec_batch && n > 1 && w_router != nullptr && native_router_enabled() && NE == 512 && K == 10) {
'''
R_TOP10_OLD = '''                native_router_top10_multi(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n, cs);
                if (g_ps5_lf_prof()) stamp(l, 28, grp);   // ... the top-10 ends
'''
R_TOP10_NEW = '''                if (!lf_tail) native_router_top10_multi(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n, cs);
                if (g_ps5_lf_prof() && !lf_tail) stamp(l, 28, grp);   // ... the top-10 ends
'''
R_ECAP_OLD = '''            try { strata::kernels::ps5_verify_ecap_rank(ids_ + tb*K, w_ + tb*K, n*(int)K,
                                                 (int)K, ps5_ecap, cs, ps5_rank_fold); }
            catch (const std::exception& e) {err = e.what(); return false;}
        }
        if (g_ps5_lf_prof() && n > 1) stamp(l, 29, grp);   // round 2 spec 04: the entry cap ends
'''
R_ECAP_NEW = '''            if (!lf_tail && !(g_ps5_lf_ecap() && ps5lf::ecap_fast(ids_ + tb*K, w_ + tb*K, n*(int)K, (int)K, ps5_ecap,
                                                                  ps5_rank_fold, cs))) {   // round 2 spec 04
            try { strata::kernels::ps5_verify_ecap_rank(ids_ + tb*K, w_ + tb*K, n*(int)K,
                                                 (int)K, ps5_ecap, cs, ps5_rank_fold); }
            catch (const std::exception& e) {err = e.what(); return false;}
            }
        }
        if (g_ps5_lf_prof() && n > 1 && !lf_tail) stamp(l, 29, grp);   // round 2 spec 04: the entry cap ends
'''
R_BELL_OLD = '''                const int32_t* layer_res = hits_.d_res != nullptr ? (hits_.d_res + l * g.n_expert) : nullptr;
                doorbell_publish_res(xm, ids_ + tb * K, layer_res, (int) g.n_expert, (int64_t) n * N, (int64_t) n * K,
                                     m_x_ + tb * N, m_ids_ + tb * K, m_seq_, cs);
'''
R_BELL_NEW = '''                const int32_t* layer_res = hits_.d_res != nullptr ? (hits_.d_res + l * g.n_expert) : nullptr;
                if (lf_tail) {   // round 2 spec 04: top-10 + entry cap + this publish, one launch (ps5lf::router_tail)
                    if (!ps5lf::router_tail(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n, ps5_ecap > K ? ps5_ecap : 0,
                                            ps5_rank_fold, xm, layer_res, (int) g.n_expert, (long long) n * N,
                                            m_x_ + tb * N, m_ids_ + tb * K, m_seq_, cs)) {
                        err = "verify: the PS5 router tail (STRATA_PS5_LF_TAIL) could not be launched";
                        return false;
                    }
                } else
                doorbell_publish_res(xm, ids_ + tb * K, layer_res, (int) g.n_expert, (int64_t) n * N, (int64_t) n * K,
                                     m_x_ + tb * N, m_ids_ + tb * K, m_seq_, cs);
'''
LF_ROUTER = dict(
    edits=[(VERIFY, [
        (A_INCLUDE, A_INCLUDE + ROUTER_DECL),
        (A_HCV2_FLAG, A_HCV2_FLAG + ROUTER_FLAGS),
        (A_HCV2_INIT, R_INIT_NEW),
        (R_TAIL_OLD, R_TAIL_NEW),
        (R_TOP10_OLD, R_TOP10_NEW),
        (R_ECAP_OLD, R_ECAP_NEW),
        (R_BELL_OLD, R_BELL_NEW),
    ])],
    add_files=[('04-layer-fixed-costs/ps5_lf.hip', 'v/t5/ecap-rank-build/ps5_lf.hip')],
    extra_objects=[dict(cmd=HIP_CMD, src='v/t5/ecap-rank-build/ps5_lf.hip', obj='v/t5/ecap-rank-build/ps5-lf.o',
                        archive=('t5/df2-loan-build', 2))],
    objects=[],
)

# ================================================================================================ lf-hc3
HC3_DECL = r'''
// round 2 spec 04 (11 Nov 2026), opt-in STRATA_PS5_HC_V3=1 (ps5-hc-v3.o): the hyper-connection read in two kernels,
// bitwise the STRATA_PS5_HC_V2 read
namespace strata::kernels { struct FusedGrArgs; }
namespace ps5hc3 {
bool hc_v3_init();
bool hc_v3_read(const strata::kernels::FusedGrArgs* a, int n_tok, void* stream);
}  // namespace ps5hc3
'''
HC3_FLAGS = r'''inline bool g_ps5_hc_v3() { static const bool on = [] { const char* v = std::getenv("STRATA_PS5_HC_V3"); return v != nullptr && v[0] == '1'; }(); return on; }
inline bool g_ps5_hc_v3_pred() { static const bool on = [] { const char* v = std::getenv("STRATA_PS5_HC_V3_PRED"); return v != nullptr && v[0] == '1'; }(); return on; }
'''
H_INIT_NEW = A_HCV2_INIT + '    if (g_ps5_hc_v3()) (void) ps5hc3::hc_v3_init();   // round 2 spec 04: prints whether it runs\n'
H_READ_OLD = '            if (g_ps5_hc_v2() && ps5mmv::hc_v2_read(fa, n, cs)) return false;   // STRATA_PS5_HC_V2=1\n'
H_READ_NEW = ('            if (g_ps5_hc_v3() && ps5hc3::hc_v3_read(fa, n, cs)) return false;   // STRATA_PS5_HC_V3=1 (round 2 spec 04)\n'
              + H_READ_OLD)
H_PRED_OLD = '        if (!fused_gr_read_persist(fa, n, cs)) (void) fused_gr_read_multi(fa, n, P.xn + (size_t) tb * HC * N, cs);\n'
H_PRED_NEW = ('        if (!(g_ps5_hc_v3() && g_ps5_hc_v3_pred() && ps5hc3::hc_v3_read(fa, n, cs)) &&   // round 2 spec 04\n'
              '            !fused_gr_read_persist(fa, n, cs))\n'
              '            (void) fused_gr_read_multi(fa, n, P.xn + (size_t) tb * HC * N, cs);\n')
LF_HC3 = dict(
    edits=[(VERIFY, [
        (A_INCLUDE, A_INCLUDE + HC3_DECL),
        (A_HCV2_FLAG, A_HCV2_FLAG + HC3_FLAGS),
        (A_HCV2_INIT, H_INIT_NEW),
        (H_READ_OLD, H_READ_NEW),
        (H_PRED_OLD, H_PRED_NEW),
    ])],
    add_files=[('04-layer-fixed-costs/ps5_hc_v3.hip', 'v/t5/ecap-rank-build/ps5_hc_v3.hip')],
    extra_objects=[dict(cmd=HIP_CMD, src='v/t5/ecap-rank-build/ps5_hc_v3.hip', obj='v/t5/ecap-rank-build/ps5-hc-v3.o',
                        archive=('t5/df2-loan-build', 2))],
    objects=[],
)

# ================================================================================================ lf-host
HOST_BLOCK = r'''
// ---- round 2 spec 04 (11 Nov 2026), opt-in: the serving thread's per-layer path and the read-ahead thread.
//   STRATA_PS5_LF_HOST=1      per-window histograms of the host plan and its parts, "strata ps5 lf host:" every 100 windows
//   STRATA_PS5_PA_CPU=<cpu>   the read-ahead thread (STRATA_PS5_PRED_AHEAD) on this one CPU; --aux-cpus' sweep leaves it
//   STRATA_PS5_PA_SPIN_MS=<n> it spins n ms after a prediction before it sleeps (default 5, as before; a sleep is 1 ms here)
//   STRATA_PS5_JOIN_SPIN=1    a layer that joins a read-ahead read spins for it before the condition-variable wait
//   STRATA_PS5_MU_SPIN=1      the serving thread spins up to 200 us for demand_mu_ before it sleeps on it
//   STRATA_PS5_AIO_POLL=1     the serving thread polls its AIO completions instead of sleeping in io_getevents
// Unset: nothing of this runs, and every call below is the call that was there.
namespace {
int lf_env(const char* name, int fallback) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' ? std::atoi(v) : fallback;
}
bool lf_host_on() { static const bool on = lf_env("STRATA_PS5_LF_HOST", 0) == 1; return on; }
bool lf_join_spin() { static const bool on = lf_env("STRATA_PS5_JOIN_SPIN", 0) == 1; return on; }
bool lf_mu_spin() { static const bool on = lf_env("STRATA_PS5_MU_SPIN", 0) == 1; return on; }
bool lf_aio_poll() { static const bool on = lf_env("STRATA_PS5_AIO_POLL", 0) == 1; return on; }
int lf_pa_cpu() { static const int c = lf_env("STRATA_PS5_PA_CPU", -1); return c; }
int lf_pa_spin_ms() { static const int m = std::max(1, std::min(1000, lf_env("STRATA_PS5_PA_SPIN_MS", 5))); return m; }
inline void lf_pause() {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#endif
}
std::atomic<uint64_t> g_lf_ahead_gen{0};   // +1 each time the read-ahead thread has cleared its pending batch (JOIN_SPIN)
using LfClock = std::chrono::steady_clock;
inline double lf_us(LfClock::time_point a, LfClock::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
}
enum { LF_LOCK_REQ, LF_LOCK_GOT, LF_LOCK_REL, LF_FLAG_A, LF_SUBMIT, LF_READS_DONE, LF_JOIN_DONE, LF_FLAG_B, LF_MARKS };
struct LfHist {   // fixed-width buckets; the last one is open
    double width;
    std::vector<uint64_t> c;
    uint64_t n = 0;
    double sum = 0, mx = 0;
    LfHist(double w, int nb) : width(w), c((size_t) nb + 1, 0) {}
    void add(double v) {
        ++n;
        sum += v;
        mx = std::max(mx, v);
        const double b = std::max(0.0, v / width);
        c[(size_t) std::min(b, (double) (c.size() - 1))]++;
    }
    double q(double p) const {   // upper edge of the bucket that holds quantile p
        if (n == 0) return 0.0;
        const uint64_t want = std::max<uint64_t>(1, (uint64_t) std::ceil(p * (double) n));
        uint64_t acc = 0;
        for (size_t b = 0; b < c.size(); ++b) {
            acc += c[b];
            if (acc >= want) return b + 1 < c.size() ? (double) (b + 1) * width : mx;
        }
        return mx;
    }
    double mean() const { return n ? sum / (double) n : 0.0; }
    void clear() { std::fill(c.begin(), c.end(), 0); n = 0; sum = 0; mx = 0; }
};
struct LfHost {   // the decode serving thread only
    LfClock::time_point t[LF_MARKS];
    bool seen[LF_MARKS] = {};
    LfClock::time_point prev_end;
    bool have_prev = false;
    double w_plan_us = 0, w_wait_us = 0;
    int w_layers = 0;
    uint64_t windows = 0;
    LfHist plan_ms{0.5, 240}, wait_ms{0.5, 240};          // per window
    LfHist to_a_us{2.0, 250}, to_submit_us{2.0, 250};     // per layer, from the dispatch start (the ring was just seen)
    LfHist lock_us{0.5, 400}, reserve_us{0.5, 400};       // per layer: waiting for demand_mu_, then inside it
    LfHist reads_us{20.0, 250}, join_us{5.0, 400}, b_after_us{0.5, 400};
    long ivcsw = -1, vcsw = -1;
    int cpu = -1, cpu_moves = 0;
};
LfHost g_lfh;
std::atomic<int> g_lf_pa_cpu_seen{-1};
std::atomic<long> g_lf_pa_ivcsw{0};
inline bool lf_here() { return lf_host_on() && tl_decode; }
inline void lf_mark(int what) {
    if (!lf_here()) return;
    g_lfh.t[what] = LfClock::now();
    g_lfh.seen[what] = true;
}
void lf_layer_begin(LfClock::time_point c0) {
    if (!lf_here()) return;
    LfHost& h = g_lfh;
    for (bool& s : h.seen) s = false;
    if (h.have_prev) h.w_wait_us += lf_us(h.prev_end, c0);   // from the previous dispatch's end to this ring
}
void lf_layer_end(LfClock::time_point c0, LfClock::time_point c1, LfClock::time_point c4) {
    if (!lf_here()) return;
    LfHost& h = g_lfh;
    h.w_plan_us += lf_us(c0, c1);
    ++h.w_layers;
    if (h.seen[LF_FLAG_A]) h.to_a_us.add(lf_us(c0, h.t[LF_FLAG_A]));
    if (h.seen[LF_LOCK_REQ] && h.seen[LF_LOCK_GOT]) h.lock_us.add(lf_us(h.t[LF_LOCK_REQ], h.t[LF_LOCK_GOT]));
    if (h.seen[LF_LOCK_GOT] && h.seen[LF_LOCK_REL]) h.reserve_us.add(lf_us(h.t[LF_LOCK_GOT], h.t[LF_LOCK_REL]));
    if (h.seen[LF_SUBMIT]) {
        h.to_submit_us.add(lf_us(c0, h.t[LF_SUBMIT]));
        if (h.seen[LF_READS_DONE]) h.reads_us.add(lf_us(h.t[LF_SUBMIT], h.t[LF_READS_DONE]));
    }
    if (h.seen[LF_JOIN_DONE]) {
        const LfClock::time_point from = h.seen[LF_READS_DONE] ? h.t[LF_READS_DONE] : h.seen[LF_LOCK_REL] ? h.t[LF_LOCK_REL] : c0;
        h.join_us.add(lf_us(from, h.t[LF_JOIN_DONE]));
    }
    if (h.seen[LF_FLAG_B]) {
        const LfClock::time_point from = h.seen[LF_JOIN_DONE] ? h.t[LF_JOIN_DONE] : h.seen[LF_READS_DONE] ? h.t[LF_READS_DONE] : c0;
        h.b_after_us.add(lf_us(from, h.t[LF_FLAG_B]));
    }
    h.prev_end = c4;
    h.have_prev = true;
}
void lf_report() {
    LfHost& h = g_lfh;
    struct rusage ru;
    long iv = -1, vo = -1;
    if (getrusage(RUSAGE_THREAD, &ru) == 0) { iv = ru.ru_nivcsw; vo = ru.ru_nvcsw; }
    const double nw = (double) std::max<uint64_t>(1, h.plan_ms.n);
    const double div = h.ivcsw >= 0 ? (double) (iv - h.ivcsw) / nw : 0.0, dvo = h.vcsw >= 0 ? (double) (vo - h.vcsw) / nw : 0.0;
    std::fprintf(stderr,
                 "strata ps5 lf host: %llu windows; plan ms/window p10 %.1f p50 %.1f p90 %.1f max %.1f; GPU-reach wait "
                 "ms/window p50 %.1f p90 %.1f; per layer: ring->flagA us p50 %.0f p90 %.0f p99 %.0f; ring->submit us p50 %.0f "
                 "p90 %.0f p99 %.0f max %.0f (%llu layers with reads); lock wait us mean %.2f p99 %.1f max %.0f; under the "
                 "lock us mean %.1f p99 %.1f; reads us p50 %.0f p90 %.0f; join us mean %.0f p90 %.0f; flag B after reads us "
                 "p50 %.1f p99 %.1f; serving thread cpu %d moves %d switches/window invol %.2f vol %.2f; read-ahead thread "
                 "cpu %d invol switches %ld\n",
                 (unsigned long long) h.windows, h.plan_ms.q(0.10), h.plan_ms.q(0.50), h.plan_ms.q(0.90), h.plan_ms.mx,
                 h.wait_ms.q(0.50), h.wait_ms.q(0.90), h.to_a_us.q(0.50), h.to_a_us.q(0.90), h.to_a_us.q(0.99),
                 h.to_submit_us.q(0.50), h.to_submit_us.q(0.90), h.to_submit_us.q(0.99), h.to_submit_us.mx,
                 (unsigned long long) h.to_submit_us.n, h.lock_us.mean(), h.lock_us.q(0.99), h.lock_us.mx,
                 h.reserve_us.mean(), h.reserve_us.q(0.99), h.reads_us.q(0.50), h.reads_us.q(0.90), h.join_us.mean(),
                 h.join_us.q(0.90), h.b_after_us.q(0.50), h.b_after_us.q(0.99), h.cpu, h.cpu_moves, div, dvo,
                 g_lf_pa_cpu_seen.load(), g_lf_pa_ivcsw.load());
    for (LfHist* x : {&h.plan_ms, &h.wait_ms, &h.to_a_us, &h.to_submit_us, &h.lock_us, &h.reserve_us, &h.reads_us,
                      &h.join_us, &h.b_after_us})
        x->clear();
    h.ivcsw = iv;
    h.vcsw = vo;
    h.cpu_moves = 0;
}
void lf_window_end() {   // the serving thread, before each window (outside the dispatch: tl_decode is false here)
    if (!lf_host_on()) return;
    LfHost& h = g_lfh;
    if (h.ivcsw < 0) {
        struct rusage ru;
        if (getrusage(RUSAGE_THREAD, &ru) == 0) { h.ivcsw = ru.ru_nivcsw; h.vcsw = ru.ru_nvcsw; }
    }
    if (h.w_layers > 0) {
        h.plan_ms.add(h.w_plan_us / 1000.0);
        h.wait_ms.add(h.w_wait_us / 1000.0);
        ++h.windows;
        const int cpu = sched_getcpu();
        if (h.cpu >= 0 && cpu != h.cpu) ++h.cpu_moves;
        h.cpu = cpu;
        if (h.windows % 100 == 0) lf_report();
    }
    h.w_plan_us = h.w_wait_us = 0;
    h.w_layers = 0;
    h.have_prev = false;   // the draft between two windows is no wait for the GPU
}
void lf_pa_start() {   // the read-ahead thread, once, after --aux-cpus placed it
    const int cpu = lf_pa_cpu();
    if (cpu < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    const int rc = pthread_setaffinity_np(pthread_self(), sizeof set, &set);
    if (rc == 0) strata::aux_cpus::note_owned_thread();   // the sweep at each request leaves it there
    std::fprintf(stderr, "strata: STRATA_PS5_PA_CPU=%d: the read-ahead thread %s\n", cpu,
                 rc == 0 ? "runs on this CPU only" : "could not be pinned (it keeps the aux CPUs)");
}
void lf_pa_tick() {   // the read-ahead thread, per prediction
    if (!lf_host_on()) return;
    static thread_local unsigned n = 0;
    if ((n++ & 63u) != 0) return;
    g_lf_pa_cpu_seen.store(sched_getcpu(), std::memory_order_relaxed);
    struct rusage ru;
    if (getrusage(RUSAGE_THREAD, &ru) == 0) g_lf_pa_ivcsw.store(ru.ru_nivcsw, std::memory_order_relaxed);
}
void lf_lock(std::mutex& mu) {   // STRATA_PS5_MU_SPIN on the serving thread; else exactly mu.lock()
    if (lf_mu_spin() && tl_decode) {
        const LfClock::time_point t0 = LfClock::now();
        for (unsigned i = 0;; ++i) {
            if (mu.try_lock()) return;
            lf_pause();
            if ((i & 63u) == 63u && LfClock::now() - t0 > std::chrono::microseconds(200)) break;
        }
    }
    mu.lock();
}
// STRATA_PS5_JOIN_SPIN: before the condition-variable wait, spin until the read-ahead thread has finished a batch (its
// generation moves) or 5 ms have passed; then the wait below checks the real predicate under the lock, as before
template <typename Done>
void lf_spin_for_ahead(std::mutex& mu, Done done) {
    if (!(lf_join_spin() && tl_decode)) return;
    const uint64_t g0 = g_lf_ahead_gen.load(std::memory_order_acquire);
    {
        std::lock_guard<std::mutex> lk(mu);
        if (done()) return;
    }
    const LfClock::time_point t0 = LfClock::now();
    while (g_lf_ahead_gen.load(std::memory_order_acquire) == g0) {
        lf_pause();
        if (LfClock::now() - t0 > std::chrono::milliseconds(5)) return;
    }
}
// STRATA_PS5_AIO_POLL: the serving thread spins on the AIO ring's tail (user-space, no system call) and collects with
// a zero-timeout io_getevents; anything unexpected, or 20 ms without a completion, takes the old blocking call
struct LfAioRing { unsigned id, nr, head, tail, magic, compat_features, incompat_features, header_length; };
long lf_getevents(aio_context_t ctx, long nr, io_event* ev) {
    if (!(lf_aio_poll() && tl_decode)) return syscall(SYS_io_getevents, ctx, 1L, nr, ev, nullptr);
    const volatile LfAioRing* ring = reinterpret_cast<const volatile LfAioRing*>(ctx);
    const bool user_ring = ring != nullptr && ring->magic == 0xa10a10a1u;
    struct timespec zero{0, 0};
    const LfClock::time_point t0 = LfClock::now();
    for (unsigned i = 0;; ++i) {
        if (user_ring)
            while (ring->head == ring->tail) {
                lf_pause();
                if ((++i & 255u) == 0 && LfClock::now() - t0 > std::chrono::milliseconds(20))
                    return syscall(SYS_io_getevents, ctx, 1L, nr, ev, nullptr);
            }
        const long r = syscall(SYS_io_getevents, ctx, 1L, nr, ev, &zero);
        if (r != 0) return r;   // events, or an error the caller handles as before
        lf_pause();
        if ((i & 255u) == 255u && LfClock::now() - t0 > std::chrono::milliseconds(20))
            return syscall(SYS_io_getevents, ctx, 1L, nr, ev, nullptr);
    }
}
}  // namespace
'''
HOST_INCLUDES = '#include <linux/aio_abi.h>   // the kernel\'s own asynchronous reads (io_submit): no library, allowed by Docker\'s seccomp\n'
HOST_INCLUDES_NEW = HOST_INCLUDES + ('#include <pthread.h>        // round 2 spec 04 (lf-host): thread affinity\n'
                                     '#include <sched.h>\n'
                                     '#include <sys/resource.h>   // getrusage(RUSAGE_THREAD)\n')
S_READ_DIRECT = 'bool FileExpertSource::read_direct(const Fill* fills, size_t n, const DemandProgress* progress,\n'
S_GETEVENTS_OLD = '            const long r = syscall(SYS_io_getevents, sc.ctx, 1L, (long) (queued - done), sc.ev.data(), nullptr);\n'
S_GETEVENTS_NEW = ('            const long r = lf_getevents(sc.ctx, (long) (queued - done), sc.ev.data());   '
                   '// round 2 spec 04: STRATA_PS5_AIO_POLL, else the call as before\n')
S_PREDICT_OLD = '''        demand_ahead_pending_.clear();
    }
    // Counts cover prediction reads too, including unused predictions. They
'''
S_PREDICT_NEW = '''        demand_ahead_pending_.clear();
        if (lf_join_spin()) g_lf_ahead_gen.fetch_add(1, std::memory_order_acq_rel);   // round 2 spec 04
    }
    // Counts cover prediction reads too, including unused predictions. They
'''
S_PA_PIN_OLD = '''    strata::platform::name_this_thread("strata-predahead");
    strata::aux_cpus::pin_current_thread();
'''
S_PA_PIN_NEW = S_PA_PIN_OLD + '    lf_pa_start();   // round 2 spec 04: STRATA_PS5_PA_CPU\n'
S_PA_SPIN_OLD = '            if (std::chrono::steady_clock::now() - active < std::chrono::milliseconds(5)) pa_pause();\n'
S_PA_SPIN_NEW = ('            if (std::chrono::steady_clock::now() - active < std::chrono::milliseconds(lf_pa_spin_ms())) pa_pause();'
                 '   // round 2 spec 04: STRATA_PS5_PA_SPIN_MS (5)\n')
S_PA_TICK_OLD = '''        active = std::chrono::steady_clock::now();
        g_pa.seen.fetch_add(1, std::memory_order_relaxed);
'''
S_PA_TICK_NEW = S_PA_TICK_OLD + '        lf_pa_tick();   // round 2 spec 04: STRATA_PS5_LF_HOST\n'
S_WINDOW_OLD = '''void FileExpertSource::demand_cache_window() {
    if (!demand_active_) return;
'''
S_WINDOW_NEW = '''void FileExpertSource::demand_cache_window() {
    lf_window_end();   // round 2 spec 04: STRATA_PS5_LF_HOST
    if (!demand_active_) return;
'''
S_LOCK_OLD = '''    {
        std::lock_guard<std::mutex> lock(demand_mu_);
        demand_ahead_layer_=layer;
'''
S_LOCK_NEW = '''    {
        lf_mark(LF_LOCK_REQ);   // round 2 spec 04 (STRATA_PS5_LF_HOST, STRATA_PS5_MU_SPIN); else lock() as before
        lf_lock(demand_mu_);
        std::lock_guard<std::mutex> lock(demand_mu_, std::adopt_lock);
        lf_mark(LF_LOCK_GOT);
        demand_ahead_layer_=layer;
'''
S_UNLOCK_OLD = '''    }
    if (plan) {
        // A spill/invalid alias cannot silently fall back after publishing a plan.
'''
S_UNLOCK_NEW = '''    }
    lf_mark(LF_LOCK_REL);   // round 2 spec 04
    if (plan) {
        // A spill/invalid alias cannot silently fall back after publishing a plan.
'''
S_JOIN_OLD = '''    const auto join_ahead=[&] {
        const auto start=std::chrono::steady_clock::now();
'''
S_JOIN_NEW = '''    const auto join_ahead=[&] {
        const auto start=std::chrono::steady_clock::now();
        if (!joined_keys.empty())   // round 2 spec 04: STRATA_PS5_JOIN_SPIN (a no-op unset)
            lf_spin_for_ahead(demand_mu_, [&] {
                for (const auto& p:demand_ahead_pending_)
                    if (std::find(joined_keys.begin(),joined_keys.end(),p.key)!=joined_keys.end()) return false;
                return true;
            });
'''
S_FILLS_OLD = '    if (fills.empty()) return join_ahead();\n'
S_FILLS_NEW = ('    if (fills.empty()) { const bool joined_ok = join_ahead(); lf_mark(LF_JOIN_DONE); return joined_ok; }'
               '   // round 2 spec 04: the mark\n')
S_SUBMIT_OLD = '''    const auto t0 = std::chrono::steady_clock::now();
    ps5_pred_host_mark(1, t0);   // STRATA_PS5_PRED_DIAG: this layer's first read is submitted now
'''
S_SUBMIT_NEW = S_SUBMIT_OLD + '    lf_mark(LF_SUBMIT);   // round 2 spec 04\n'
S_DONE_OLD = '''    const bool ahead_ok=join_ahead();
    ps5_pred_host_mark(2, std::chrono::steady_clock::now());   // STRATA_PS5_PRED_DIAG: reads and joins done
'''
S_DONE_NEW = '''    lf_mark(LF_READS_DONE);   // round 2 spec 04
    const bool ahead_ok=join_ahead();
    lf_mark(LF_JOIN_DONE);
    ps5_pred_host_mark(2, std::chrono::steady_clock::now());   // STRATA_PS5_PRED_DIAG: reads and joins done
'''
S_FLAGA_OLD = '''                if (!serial_control) P.publish(P.ctx);
                return true;
            };
'''
S_FLAGA_NEW = '''                if (!serial_control) P.publish(P.ctx);
                lf_mark(LF_FLAG_A);   // round 2 spec 04
                return true;
            };
'''
S_FLAGB_OLD = '            if (!first_released) P.fetch(P.ctx, nullptr, 0, (size_t)lay.blob_bytes(d.layers));\n'
S_FLAGB_NEW = S_FLAGB_OLD + '            lf_mark(LF_FLAG_B);   // round 2 spec 04\n'
S_C0_OLD = '''    const auto c0 = std::chrono::steady_clock::now();
    const FileExpertSource::DecodeScope decode_scope;   // 149 STRATA_IO_PF_GATE: this thread reads for the decode
'''
S_C0_NEW = S_C0_OLD + '    lf_layer_begin(c0);   // round 2 spec 04: STRATA_PS5_LF_HOST\n'
S_END_OLD = '    d.ms_plan += ms(c0, c1);\n'
S_END_NEW = S_END_OLD + '    lf_layer_end(c0, c1, c4);   // round 2 spec 04: STRATA_PS5_LF_HOST\n'

LF_HOST = dict(
    edits=[(SOURCE, [
        (HOST_INCLUDES, HOST_INCLUDES_NEW),
        (S_READ_DIRECT, HOST_BLOCK + S_READ_DIRECT),
        (S_GETEVENTS_OLD, S_GETEVENTS_NEW),
        (S_PREDICT_OLD, S_PREDICT_NEW),
        (S_PA_PIN_OLD, S_PA_PIN_NEW),
        (S_PA_SPIN_OLD, S_PA_SPIN_NEW),
        (S_PA_TICK_OLD, S_PA_TICK_NEW),
        (S_WINDOW_OLD, S_WINDOW_NEW),
        (S_LOCK_OLD, S_LOCK_NEW),
        (S_UNLOCK_OLD, S_UNLOCK_NEW),
        (S_JOIN_OLD, S_JOIN_NEW),
        (S_FILLS_OLD, S_FILLS_NEW),
        (S_SUBMIT_OLD, S_SUBMIT_NEW),
        (S_DONE_OLD, S_DONE_NEW),
        (S_FLAGA_OLD, S_FLAGA_NEW),
        (S_FLAGB_OLD, S_FLAGB_NEW),
        (S_C0_OLD, S_C0_NEW),
        (S_END_OLD, S_END_NEW),
    ])],
    objects=[],
)

PATCHES = {
    'lf-prof': LF_PROF,
    'lf-router': LF_ROUTER,
    'lf-hc3': LF_HC3,
    'lf-host': LF_HOST,
}
