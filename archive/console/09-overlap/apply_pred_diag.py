#!/usr/bin/env python3
"""Apply the STRATA_PS5_PRED_DIAG edits (09-overlap-design.md, section 3) to COPIES of two PS5 build sources.

    python3 -I apply_pred_diag.py <copy of ecap-rank-build/verify.cpp> <copy of tail-build/expert_source.cpp>

Every edit is an exact old -> new text replacement.  Each old text must occur exactly once in the file at the
moment it is applied; otherwise nothing is written and the script exits with status 1.  The expected inputs are
the reconstructed tune5 sources:

    verify.cpp         sha256 49e9cf82fc2bbf851d115e0cba2ab4f25be4ff40ee95ca48795463a305b22ddc
    expert_source.cpp  sha256 7a5b05d7dfeab599e17f2cc7c088cae6cb70067b3300cbbcac13b7bb90254a0c

Another version is accepted only if every anchor still matches once (a warning is printed).  Never run it on the
build-layout originals: build-pred-diag.sh copies them first.
"""
import hashlib
import sys

EXPECTED = {
    "verify.cpp": "49e9cf82fc2bbf851d115e0cba2ab4f25be4ff40ee95ca48795463a305b22ddc",
    "expert_source.cpp": "7a5b05d7dfeab599e17f2cc7c088cae6cb70067b3300cbbcac13b7bb90254a0c",
}

# ------------------------------------------------------------------------------------------------ verify.cpp
VERIFY = []

# V1: the new kernel (ps5-pred-diag.hip), declared beside the ECAP kernel it is built like
VERIFY.append(("V1 kernel declaration",
r'''namespace strata::kernels {
void ps5_verify_ecap_rank(int32_t*, float*, int, int, int, void*, bool);
}
''',
r'''namespace strata::kernels {
void ps5_verify_ecap_rank(int32_t*, float*, int, int, int, void*, bool);
// STRATA_PS5_PRED_DIAG (ps5-pred-diag.hip, linked like ecap.o): a layer's MoE write from its CACHED experts only
void ps5_pred_hot_combine(const float* hits, const int32_t* plan, long long capx, const float* w, const float* shared,
                          const float* shared_gate, float* out, int n_embd, int k, int n_tok, void* stream);
}
'''))

# V2: the diagnostic's state and the host's view of a published prediction
VERIFY.append(("V2 state and view",
r'''bool Verifier::release_gpu_waits(int timeout_ms) {
''',
r'''namespace {
// STRATA_PS5_PRED_DIAG=1|2 (opt-in, PS5 measurement only; unset: nothing below is allocated, recorded or read).
// While a layer waits for its missed experts (flag B), the window graph also predicts the NEXT layer's routing from
// this layer's partial residual: R (the layer's input with its attention write folded in) plus the write of its
// CACHED experts only (the plan's first list) and the shared expert, through the next layer's FFN-side
// hyper-connection read and router (variant 0).  =2 adds variant 1, the same from the full residual after the
// combine (an upper bound; it sits on the critical path).  The top-10 ids and weights go to mapped slots
// [variant][layer][group]; a per-variant sequence word is stored with the step's ring value after them.  The host
// only scores them (expert_source.cpp, ps5_pred_score): no read is issued and no buffer of the window's own
// arithmetic is written, so the tokens are those of the same run without it.  One verifier owns it: the PS5 serve
// path has one stage and no pipelined windows.
struct Ps5Pred {
    const void* owner = nullptr;
    int mode = 0;                                   // variants recorded: 1 or 2
    int64_t n_layers = 0, max_t = 0, slot_n = 0;    // slot_n = max_t * k entries
    float *R = nullptr, *xn = nullptr, *bo = nullptr, *mixed = nullptr, *lo = nullptr, *rs = nullptr, *inj = nullptr,
          *logits = nullptr, *w = nullptr;          // device scratch, max_t rows each
    int32_t* ids = nullptr;
    int32_t *h_ids = nullptr, *m_ids = nullptr;     // mapped [2][n_layers][2][slot_n]
    float *h_w = nullptr, *m_w = nullptr;
    uint32_t *h_seq = nullptr, *m_seq = nullptr;    // mapped, word 16 * variant
    int64_t step = -1, lb = 0;                      // the serving thread's current step (run), for ps5_pred_view
    int G = 1;
    size_t slot(int variant, int64_t layer, int grp) const {
        return (((size_t) variant * (size_t) n_layers + (size_t) layer) * 2 + (size_t) grp) * (size_t) slot_n;
    }
};
Ps5Pred g_ps5_pred;
}  // namespace

// STRATA_PS5_PRED_DIAG: the prediction for `layer` (made while the layer before it was served, same token group), or
// false: off, another verifier, the window's first layer, or not published yet.  Called by the pool on the serving
// thread, after the GPU rang `layer` and before its plan is published.
bool ps5_pred_view(const void* verifier, int64_t layer, int variant, const int32_t** ids, const float** weights) {
    const Ps5Pred& P = g_ps5_pred;
    if (P.owner == nullptr || verifier != P.owner || variant < 0 || variant >= P.mode || P.step < 0 || P.G < 1)
        return false;
    const int64_t l = P.lb + P.step / P.G;
    const int grp = (int) (P.step % P.G);
    if (layer != l || l <= P.lb || l >= P.n_layers) return false;
    const uint32_t want = (uint32_t) ((l - 1 - P.lb) * P.G + grp + 1);   // the ring of the layer before, same group
    const uint32_t seq = *(const volatile uint32_t*) (P.h_seq + 16 * variant);
    std::atomic_thread_fence(std::memory_order_acquire);
    strata_load_fence();
    if (seq < want) return false;
    const size_t s = P.slot(variant, l, grp);
    *ids = P.h_ids + s;
    *weights = P.h_w + s;
    return true;
}

bool Verifier::release_gpu_waits(int timeout_ms) {
'''))

# V3: allocation at init, before any graph capture
VERIFY.append(("V3 init allocation",
r'''    prof_on_ = std::getenv("STRATA_VERIFY_PROFILE") != nullptr;
''',
r'''    if (const char* pdv = std::getenv("STRATA_PS5_PRED_DIAG");
        pdv != nullptr && std::atoi(pdv) > 0 && g_ps5_pred.owner == nullptr && lb_ == 0 && le_ == g.n_layers) {
        Ps5Pred& P = g_ps5_pred;
        const uint64_t NEX = (uint64_t) g.n_expert, LRX = (uint64_t) g.hc_lr;
        // device scratch: R and xn (T x hc x n_embd), bo and mixed (T x n_embd), lo, rs, inject, logits, weights, ids
        const uint64_t fR = T * HC * N, fB = T * N, fLo = T * LRX, fRs = T * HC, fLg = T * NEX, fK = T * K;
        const size_t dbytes = (size_t) (2 * fR + 2 * fB + fLo + 2 * fRs + fLg + 2 * fK) * 4 + 16 * 256;
        uint8_t* dev = nullptr;
        if (cudaMalloc((void**) &dev, dbytes) != cudaSuccess) {
            err = "verify: STRATA_PS5_PRED_DIAG scratch (" + std::to_string(dbytes >> 10) + " KiB) does not fit";
            return false;
        }
        cudaMemset(dev, 0, dbytes);
        size_t at = 0;
        auto take = [&](uint64_t floats) {
            float* p = (float*) (dev + at);
            at += (size_t) ((floats * 4 + 255) & ~255ull);
            return p;
        };
        P.R = take(fR); P.xn = take(fR); P.bo = take(fB); P.mixed = take(fB); P.lo = take(fLo); P.rs = take(fRs);
        P.inj = take(fRs); P.logits = take(fLg); P.w = take(fK); P.ids = (int32_t*) take(fK);
        const size_t slots = (size_t) 2 * (size_t) g.n_layers * 2 * (size_t) fK;   // [variant][layer][group][T * k]
        void *hm = nullptr, *dm = nullptr;
        if (!mapped(slots * 8 + 2 * 64, &hm, &dm)) {
            err = "verify: STRATA_PS5_PRED_DIAG mapped slots could not be allocated " + strata::core::pin_exhausted_hint();
            return false;
        }
        P.h_ids = (int32_t*) hm; P.m_ids = (int32_t*) dm;
        P.h_w = (float*) ((int32_t*) hm + slots); P.m_w = (float*) ((int32_t*) dm + slots);
        P.h_seq = (uint32_t*) ((int32_t*) hm + 2 * slots); P.m_seq = (uint32_t*) ((int32_t*) dm + 2 * slots);
        P.n_layers = g.n_layers; P.max_t = (int64_t) T; P.slot_n = (int64_t) fK;
        P.mode = std::min(2, std::atoi(pdv));
        P.owner = this;
        std::fprintf(stderr, "strata: STRATA_PS5_PRED_DIAG=%d: the next layer's routing is predicted from the partial "
                             "residual (after the cached experts%s) and scored by the host; no reads, outputs unchanged\n",
                     P.mode, P.mode >= 2 ? ", and from the full residual after the combine" : "");
    }
    prof_on_ = std::getenv("STRATA_VERIFY_PROFILE") != nullptr;
'''))

# V4: per-window reset, beside the other handshake words
VERIFY.append(("V4 window reset",
r'''    *(volatile uint32_t*) h_flagB_ = 0;
    // the overlapped split: the next stage's graph is launched after this, and must see THIS window's raise
''',
r'''    *(volatile uint32_t*) h_flagB_ = 0;
    if (g_ps5_pred.owner == this) {   // STRATA_PS5_PRED_DIAG: only this window's predictions count
        *(volatile uint32_t*) g_ps5_pred.h_seq = 0;
        *(volatile uint32_t*) (g_ps5_pred.h_seq + 16) = 0;
        g_ps5_pred.step = -1;
    }
    // the overlapped split: the next stage's graph is launched after this, and must see THIS window's raise
'''))

# V5: the recorded predictor (a lambda of record_window, before post)
VERIFY.append(("V5 predictor lambda",
r'''    // ---------------------------------------------------------------- post(l, group): experts, combine
''',
r'''    // ---------------------------------------------------------------- STRATA_PS5_PRED_DIAG (see Ps5Pred)
    // The next layer's routing predicted from this layer's residual: variant 0 from R + the cached experts' write
    // (recorded after the cached experts, where the GPU then waits for flag B), variant 1 from R + the combine's
    // output.  Reads R_, inj2_, bo_ (variant 1), the plan copy, the hit rows, w_ and shared_; writes only the
    // diagnostic's scratch and mapped slots.  Unset or not the owner: records nothing.
    auto ps5_pred_record = [&](int variant, int64_t l, int grp, int tb, int n, uint32_t ring, const int32_t* plan_dev,
                               const float* hits, int64_t capx_) -> bool {
        Ps5Pred& P = g_ps5_pred;
        if (P.owner != this || variant >= P.mode || batch_rec_ || l + 1 >= le_ || NE != 512 || K != 10 || n < 1 ||
            (int64_t) (tb + n) > P.max_t)
            return true;
        if (variant == 0 && (!sink_.demand_overlap || sink_.pcie_mode != 1 || device_plan_)) return true;
        const LayerView v1(wt, l + 1);
        const WeightRef *wn1 = need(v1, "hc_ffn_norm.weight", err), *wd1 = need(v1, "hc_ffn_down.weight", err),
                        *wu1 = need(v1, "hc_ffn_up.weight", err), *wi1 = need(v1, "hc_ffn_inject.weight", err);
        const WeightRef* wr1 = v1.get("ffn_gate_inp.weight");
        if (!wn1 || !wd1 || !wu1 || !wi1 || wr1 == nullptr) {
            if (err.empty()) err = "verify: STRATA_PS5_PRED_DIAG: layer " + std::to_string(l + 1) + " has no router weight";
            return false;
        }
        const float* bo_in = bo_;   // variant 1: the combine's output, the layer's whole MoE write
        if (variant == 0) {
            if (sh_stream_on() && !prof_on_ && sh_cs_ != nullptr && ev_fork_ != nullptr && ev_join_ != nullptr)
                cudaStreamWaitEvent(cs, ev_join_, 0);   // a forked shared expert (off on HIP) is joined before it is read
            try {
                ps5_pred_hot_combine(hits, plan_dev, (long long) capx_, w_ + (size_t) tb * K, shared_ + (size_t) tb * N,
                                     sg_gated_[grp] ? sh_g_ + tb : nullptr, P.bo + (size_t) tb * N, (int) N, (int) K, n, cs);
            } catch (const std::exception& e) {
                err = std::string("verify: STRATA_PS5_PRED_DIAG: ") + e.what();
                return false;
            }
            bo_in = P.bo;
        }
        FusedGrArgs fa[kFusedGrWideT];
        for (int t = tb; t < tb + n; ++t) {
            FusedGrArgs& a = fa[t - tb];
            a.R = Rt(t); a.R_out = P.R + (size_t) t * HC * N; a.apply = true;   // R' goes to the scratch: R_ is not written
            a.bo_prev = bo_in + (size_t) t * N; a.inj_prev = inj2_ + (size_t) t * HC;
            a.w_norm = (const float*) wn1->data; a.w_down = (const uint16_t*) wd1->data;
            a.w_up = (const uint16_t*) wu1->data; a.w_inject = (const uint16_t*) wi1->data;
            a.q8_down = (const uint8_t*) wd1->hc_q8; a.q8_up = (const uint8_t*) wu1->hc_q8;
            a.q8_inject = (const uint8_t*) wi1->hc_q8;
            a.s_down = wd1->q8_scale; a.s_up = wu1->q8_scale;
            a.eps = EPS; a.lo = P.lo + (size_t) t * g.hc_lr; a.rs = P.rs + (size_t) t * HC;
            a.inject_out = P.inj + (size_t) t * HC; a.mixed = P.mixed + (size_t) t * N;
        }
        if (!fused_gr_read_persist(fa, n, cs)) (void) fused_gr_read_multi(fa, n, P.xn + (size_t) tb * HC * N, cs);
        try {
            bf16_gemv_fp32_mmvf_multi(P.mixed + (size_t) tb * N, N, (const uint16_t*) wr1->data, P.logits + (size_t) tb * NE,
                                      NE, N, NE, n, cs);
            native_router_top10_multi(P.logits + (size_t) tb * NE, P.ids + (size_t) tb * K, P.w + (size_t) tb * K, n, cs);
        } catch (const std::exception& e) {
            err = std::string("verify: STRATA_PS5_PRED_DIAG router: ") + e.what();
            return false;
        }
        const size_t s = P.slot(variant, l + 1, grp);
        doorbell_publish_value(nullptr, P.ids + (size_t) tb * K, P.w + (size_t) tb * K, 0, (int64_t) n * K, nullptr,
                               P.m_ids + s, P.m_w + s, P.m_seq + 16 * variant, ring, cs);
        return true;
    };

    // ---------------------------------------------------------------- post(l, group): experts, combine
'''))

# V6: variant 0, after the cached experts and before the wait for flag B
VERIFY.append(("V6 record variant 0",
r'''            grouped(p_ptr, p_start, p_counts, 0, hit_out, true);
            stamp(l, 20, grp);
''',
r'''            grouped(p_ptr, p_start, p_counts, 0, hit_out, true);
            // STRATA_PS5_PRED_DIAG: the next layer's routing from this layer's partial residual, while the GPU would
            // otherwise wait below for the missed experts (flag B); a profiled run counts it in "VRAM hits"
            if (!ps5_pred_record(0, l, grp, tb, n, ring, pl, hit_out, capx)) return false;
            stamp(l, 20, grp);
'''))

# V7: variant 1 (mode 2 only), after the combine
VERIFY.append(("V7 record variant 1",
r'''        stamp(l, 24, grp);
''',
r'''        stamp(l, 24, grp);
        // STRATA_PS5_PRED_DIAG=2: the same prediction from the full residual (after the combine; on the critical path)
        if (!cvec().covers(l) && !ps5_pred_record(1, l, grp, tb, n, ring, pl, hit_out, capx)) return false;
'''))

# V8: the serving thread notes which step the pool serves
VERIFY.append(("V8 note the step",
r'''        cur_layer_ = want - 1;
        set_plan_slot(grp);
        const int tb = gtb[grp], n = gte[grp] - gtb[grp];
        progress_at("verify window: the CPU experts of layer", l);
''',
r'''        cur_layer_ = want - 1;
        set_plan_slot(grp);
        if (g_ps5_pred.owner == this) { g_ps5_pred.step = k; g_ps5_pred.G = G; g_ps5_pred.lb = lb_; }   // STRATA_PS5_PRED_DIAG
        const int tb = gtb[grp], n = gte[grp] - gtb[grp];
        progress_at("verify window: the CPU experts of layer", l);
'''))

# V9: a destroyed verifier owns nothing
VERIFY.append(("V9 destructor",
r'''    g_diag_verifier.compare_exchange_strong(self, nullptr);
''',
r'''    g_diag_verifier.compare_exchange_strong(self, nullptr);
    if (g_ps5_pred.owner == this) g_ps5_pred.owner = nullptr;   // STRATA_PS5_PRED_DIAG (its buffers stay until exit)
'''))

# ------------------------------------------------------------------------------------------- expert_source.cpp
SOURCE = []

# E1: host marks of the serving thread (defined before retain_demands_impl, which marks the submit)
SOURCE.append(("E1 host marks",
r'''bool FileExpertSource::retain_demands(int64_t layer, const int32_t* experts, size_t n) {
''',
r'''namespace {
// STRATA_PS5_PRED_DIAG (opt-in, measurement only): marks of the serving thread per verify layer - the dispatch starts
// (the GPU's ring was just seen), the layer's first read is submitted, its reads and joins are done - summed for
// ps5_pred_score's report.  Off: one branch per mark.
struct PdHost {
    std::chrono::steady_clock::time_point t0, t1;
    bool open = false, submitted = false;
    uint64_t layers = 0, read_layers = 0;
    double to_submit_us = 0, reads_us = 0, score_us = 0;
};
thread_local PdHost g_pd_host;
bool pd_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PS5_PRED_DIAG");
        return v != nullptr && std::atoi(v) > 0;
    }();
    return on;
}
void ps5_pred_host_mark(int what, std::chrono::steady_clock::time_point t) {
    if (!pd_on()) return;
    PdHost& h = g_pd_host;
    if (what == 0) { h.t0 = t; h.open = true; h.submitted = false; ++h.layers; return; }
    if (!h.open) return;
    if (what == 1) {
        h.t1 = t; h.submitted = true; ++h.read_layers;
        h.to_submit_us += std::chrono::duration<double, std::micro>(t - h.t0).count();
        return;
    }
    if (h.submitted) h.reads_us += std::chrono::duration<double, std::micro>(t - h.t1).count();
    h.open = false;
}
}  // namespace

bool FileExpertSource::retain_demands(int64_t layer, const int32_t* experts, size_t n) {
'''))

# E2: the submit mark
SOURCE.append(("E2 submit mark",
r'''    if (fills.empty()) return join_ahead();
    const auto t0 = std::chrono::steady_clock::now();
''',
r'''    if (fills.empty()) return join_ahead();
    const auto t0 = std::chrono::steady_clock::now();
    ps5_pred_host_mark(1, t0);   // STRATA_PS5_PRED_DIAG: this layer's first read is submitted now
'''))

# E3: the reads-done mark
SOURCE.append(("E3 reads-done mark",
r'''    const bool ahead_ok=join_ahead();
''',
r'''    const bool ahead_ok=join_ahead();
    ps5_pred_host_mark(2, std::chrono::steady_clock::now());   // STRATA_PS5_PRED_DIAG: reads and joins done
'''))

# E4: the scoring (before expert_pool_dispatch_multi's tables)
SOURCE.append(("E4 scoring",
r'''namespace {
// the verify window's per-entry tables in `expert_pool_dispatch_multi` (`kind`, `distinct`, `first_of`)
''',
r'''// ---- STRATA_PS5_PRED_DIAG (opt-in, measurement only): the verifier's partial-residual routing prediction for this
// layer (verify.cpp, Ps5Pred) scored on the serving thread against what the layer really routes, misses and reads.
// Nothing here reads a blob, reserves a slot or changes the plan; the demand-cache mask is the read-only snapshot
// the predictor probe uses.  Definitions as the lookahead's: GPU-resident experts are never counted; "missed" =
// routed and not in the demand cache (STRATA_PS5_PREDICT_PROBE's misses); "read" = missed and not dropped by the
// tail skip, i.e. what this layer reads now or joins in flight.
bool ps5_pred_view(const void* verifier, int64_t layer, int variant, const int32_t** ids, const float** weights);
namespace {
constexpr int kPdTop[6] = {1, 2, 3, 4, 6, 10};   // the rows' top r, as one set over the window's rows
constexpr int kPdVote[6] = {1, 2, 3, 4, 8, 12};  // the first V uncached experts by votes (10 - rank, summed over rows)
constexpr int kPdGate[2] = {2, 4};               // the same, only experts some row predicts at rank 0..4
struct PdStats {
    uint64_t layers = 0, nopred = 0, route = 0, miss = 0, read = 0;
    uint64_t top_pred[6] = {}, top_route_hit[6] = {}, top_unc[6] = {}, top_miss_hit[6] = {}, top_read_hit[6] = {};
    uint64_t vr_pred[2] = {}, vr_hit[2] = {};   // votes 4 / 8 with no cache filter (the lookahead stats' rule)
    uint64_t vote_pred[6] = {}, vote_miss_hit[6] = {}, vote_read_hit[6] = {};
    uint64_t gate_pred[2] = {}, gate_read_hit[2] = {};
    uint64_t band_pred[4] = {}, band_hit[4] = {}, band_read[4] = {};   // votes 2 by depth
};
PdStats g_pd[2];
uint64_t g_pd_windows = 0;
std::FILE* g_pd_file = nullptr;
bool pd_has(const uint64_t* m, int e) { return ((m[e >> 6] >> (e & 63)) & 1ull) != 0; }
void pd_set(uint64_t* m, int e) { m[e >> 6] |= 1ull << (e & 63); }
uint64_t pd_count(const uint64_t* m) {
    uint64_t c = 0;
    for (int w = 0; w < 8; ++w) c += (uint64_t) la_pc64(m[w]);
    return c;
}
uint64_t pd_and(const uint64_t* a, const uint64_t* b) {
    uint64_t c = 0;
    for (int w = 0; w < 8; ++w) c += (uint64_t) la_pc64(a[w] & b[w]);
    return c;
}
double pd_r(uint64_t a, uint64_t b) { return b ? (double) a / (double) b : 0.0; }
void pd_list(std::FILE* f, const uint64_t* m) {
    for (int e = 0; e < 512; ++e)
        if (pd_has(m, e)) std::fprintf(f, "%d,", e);
}

void pd_print(int v, const PdStats& s) {
    const double L = s.layers ? (double) s.layers : 1.0;
    std::fprintf(stderr, "strata ps5 pred diag v%d (%s): %llu windows, %llu layers scored, %llu without a prediction; "
                         "per layer %.2f routed, %.2f missed, %.2f read;", v,
                 v == 0 ? "partial residual: input + attention + cached experts" : "full residual: after the combine",
                 (unsigned long long) g_pd_windows, (unsigned long long) s.layers, (unsigned long long) s.nopred,
                 (double) s.route / L, (double) s.miss / L, (double) s.read / L);
    std::fprintf(stderr, " routed: top10 recall %.3f precision %.3f (%.2f predicted/layer), votes top4 covers %.3f "
                         "(precision %.3f), votes top8 covers %.3f (precision %.3f);",
                 pd_r(s.top_route_hit[5], s.route), pd_r(s.top_route_hit[5], s.top_pred[5]), (double) s.top_pred[5] / L,
                 pd_r(s.vr_hit[0], s.route), pd_r(s.vr_hit[0], s.vr_pred[0]), pd_r(s.vr_hit[1], s.route),
                 pd_r(s.vr_hit[1], s.vr_pred[1]));
    for (int i = 0; i < 6; ++i)
        std::fprintf(stderr, " top%d: %.2f uncached/layer, %.3f of them read (%.3f missed), covers %.3f of the reads;",
                     kPdTop[i], (double) s.top_unc[i] / L, pd_r(s.top_read_hit[i], s.top_unc[i]),
                     pd_r(s.top_miss_hit[i], s.top_unc[i]), pd_r(s.top_read_hit[i], s.read));
    for (int i = 0; i < 6; ++i)
        std::fprintf(stderr, " votes%d: %.2f/layer, %.3f of them read (%.3f missed), covers %.3f of the reads;",
                     kPdVote[i], (double) s.vote_pred[i] / L, pd_r(s.vote_read_hit[i], s.vote_pred[i]),
                     pd_r(s.vote_miss_hit[i], s.vote_pred[i]), pd_r(s.vote_read_hit[i], s.read));
    for (int i = 0; i < 2; ++i)
        std::fprintf(stderr, " rank<=4 votes%d: %.2f/layer, %.3f of them read, covers %.3f of the reads;", kPdGate[i],
                     (double) s.gate_pred[i] / L, pd_r(s.gate_read_hit[i], s.gate_pred[i]),
                     pd_r(s.gate_read_hit[i], s.read));
    static const char* const band[4] = {"1-11", "12-23", "24-35", "36-47"};
    std::fprintf(stderr, " votes2 by layer:");
    for (int b = 0; b < 4; ++b)
        std::fprintf(stderr, " %s %.3f read, covers %.3f;", band[b], pd_r(s.band_hit[b], s.band_pred[b]),
                     pd_r(s.band_hit[b], s.band_read[b]));
    std::fprintf(stderr, "\n");
}

void pd_print_host() {
    const PdHost& h = g_pd_host;
    const double nl = h.layers ? (double) h.layers : 1.0, nr = h.read_layers ? (double) h.read_layers : 1.0;
    std::fprintf(stderr, "strata ps5 pred diag host: %llu layers, %llu with reads; the GPU's ring to the first read "
                         "submitted %.1f us (this diagnostic's scoring %.1f us of it per layer), submitted to reads and "
                         "joins done %.1f us\n",
                 (unsigned long long) h.layers, (unsigned long long) h.read_layers, h.to_submit_us / nr,
                 h.score_us / nl, h.reads_us / nr);
}

void ps5_pred_score_inner(ExpertDispatch& d, const int32_t* ids, int64_t n_tok, int64_t k, const int32_t* demand_ids,
                          size_t demand_n) {
    static const int mode = [] {
        const char* v = std::getenv("STRATA_PS5_PRED_DIAG");
        return v != nullptr ? std::min(2, std::max(0, std::atoi(v))) : 0;
    }();
    if (mode <= 0 || d.plan == nullptr || d.src == nullptr || d.host_res == nullptr || d.n_expert != 512 || k != 10 ||
        n_tok < 1 || n_tok > 16 || d.layers < 0)
        return;
    const int64_t L = d.layers;
    if (L == 0) {   // a new window, counted as the lookahead stats count it; its first layer has no layer before it
        if (g_pd_windows > 0 && g_pd_windows % 100 == 0) {
            for (int v = 0; v < 2 && v < mode; ++v) pd_print(v, g_pd[v]);
            pd_print_host();
            if (g_pd_file != nullptr) std::fflush(g_pd_file);
        }
        ++g_pd_windows;
        return;
    }
    static bool file_tried = false;
    if (!file_tried) {
        file_tried = true;
        const char* path = std::getenv("STRATA_PS5_PRED_DIAG_FILE");
        if (path != nullptr && path[0] != '\0') {
            g_pd_file = std::fopen(path, "wx");
            if (g_pd_file == nullptr)
                std::fprintf(stderr, "strata ps5 pred diag: cannot create %s (it must not exist yet)\n", path);
            else
                std::fprintf(g_pd_file, "gen\tlayer\tvariant\tn_tok\trouted\tmissed\tread\tread_ids\tskipped_miss_ids\t"
                                        "cached_ids\tpred_cached_ids\tpred_rows\tactual_rows\n");
        }
    }
    const int64_t NE = d.n_expert;
    const int32_t* res = d.host_res + (size_t) L * (size_t) NE;
    uint64_t cached[8] = {}, routed[8] = {}, missed[8] = {}, readm[8] = {};
    if (!d.src->demand_cache_mask(L, cached, 8)) return;   // before this layer's own reservations
    for (int64_t i = 0; i < n_tok * k; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || e >= NE || res[e] >= 0) continue;
        pd_set(routed, (int) e);
        if (!pd_has(cached, (int) e)) pd_set(missed, (int) e);
    }
    for (size_t j = 0; j < demand_n; ++j) {
        const int32_t e = demand_ids[j];
        if (e >= 0 && e < NE && !pd_has(cached, (int) e)) pd_set(readm, (int) e);
    }
    const uint64_t n_routed = pd_count(routed), n_missed = pd_count(missed), n_read = pd_count(readm);
    const int band = L < 12 ? 0 : L < 24 ? 1 : L < 36 ? 2 : 3;
    for (int v = 0; v < 2 && v < mode; ++v) {
        PdStats& s = g_pd[v];
        const int32_t* pid = nullptr;
        const float* pw = nullptr;
        if (!ps5_pred_view(d.plan->ctx, L, v, &pid, &pw)) { ++s.nopred; continue; }
        ++s.layers;
        s.route += n_routed; s.miss += n_missed; s.read += n_read;
        for (int i = 0; i < 6; ++i) {
            uint64_t P[8] = {}, U[8] = {};
            for (int64_t t = 0; t < n_tok; ++t)
                for (int j = 0; j < kPdTop[i]; ++j) {
                    const int32_t e = pid[t * k + j];
                    if (e >= 0 && e < NE && res[e] < 0) pd_set(P, (int) e);
                }
            for (int w = 0; w < 8; ++w) U[w] = P[w] & ~cached[w];
            s.top_pred[i] += pd_count(P); s.top_route_hit[i] += pd_and(P, routed);
            s.top_unc[i] += pd_count(U); s.top_miss_hit[i] += pd_and(U, missed); s.top_read_hit[i] += pd_and(U, readm);
        }
        // votes over the rows' top 10: score 10 - rank summed over rows, best (lowest) rank; best first
        int32_t ce[160], csc[160], cbr[160];
        int nc = 0;
        for (int64_t t = 0; t < n_tok; ++t)
            for (int j = 0; j < 10; ++j) {
                const int32_t e = pid[t * k + j];
                if (e < 0 || e >= NE || res[e] >= 0) continue;
                int q = 0;
                while (q < nc && ce[q] != e) ++q;
                if (q == nc) {
                    if (nc == 160) continue;
                    ce[nc] = e; csc[nc] = 0; cbr[nc] = 99; ++nc;
                }
                csc[q] += 10 - j;
                cbr[q] = std::min<int32_t>(cbr[q], j);
            }
        int ord[160];
        for (int q = 0; q < nc; ++q) ord[q] = q;
        std::sort(ord, ord + nc, [&](int a, int b) {
            return csc[a] != csc[b] ? csc[a] > csc[b] : cbr[a] != cbr[b] ? cbr[a] < cbr[b] : ce[a] < ce[b];
        });
        int32_t la[160], lu[160], lg[160];
        int na = 0, nu = 0, ng = 0;
        for (int q = 0; q < nc; ++q) {
            const int32_t e = ce[ord[q]];
            la[na++] = e;
            if (pd_has(cached, (int) e)) continue;
            lu[nu++] = e;
            if (cbr[ord[q]] <= 4) lg[ng++] = e;
        }
        for (int i = 0; i < 2; ++i) {
            const int m = std::min(i == 0 ? 4 : 8, na);
            s.vr_pred[i] += (uint64_t) m;
            for (int q = 0; q < m; ++q) s.vr_hit[i] += pd_has(routed, (int) la[q]) ? 1u : 0u;
        }
        for (int i = 0; i < 6; ++i) {
            const int m = std::min(kPdVote[i], nu);
            s.vote_pred[i] += (uint64_t) m;
            for (int q = 0; q < m; ++q) {
                s.vote_miss_hit[i] += pd_has(missed, (int) lu[q]) ? 1u : 0u;
                s.vote_read_hit[i] += pd_has(readm, (int) lu[q]) ? 1u : 0u;
            }
        }
        for (int i = 0; i < 2; ++i) {
            const int m = std::min(kPdGate[i], ng);
            s.gate_pred[i] += (uint64_t) m;
            for (int q = 0; q < m; ++q) s.gate_read_hit[i] += pd_has(readm, (int) lg[q]) ? 1u : 0u;
        }
        {
            const int m = std::min(2, nu);
            s.band_pred[band] += (uint64_t) m;
            s.band_read[band] += n_read;
            for (int q = 0; q < m; ++q) s.band_hit[band] += pd_has(readm, (int) lu[q]) ? 1u : 0u;
        }
        if (g_pd_file != nullptr) {
            uint64_t skipped[8], hits_c[8], pred_c[8] = {};
            for (int w = 0; w < 8; ++w) { skipped[w] = missed[w] & ~readm[w]; hits_c[w] = routed[w] & cached[w]; }
            for (int q = 0; q < nc; ++q)   // the predicted experts (any row's top 10) the demand cache holds
                if (pd_has(cached, (int) ce[q])) pd_set(pred_c, (int) ce[q]);
            std::fprintf(g_pd_file, "%llu\t%lld\t%d\t%lld\t%llu\t%llu\t%llu\t", (unsigned long long) g_pd_windows,
                         (long long) L, v, (long long) n_tok, (unsigned long long) n_routed,
                         (unsigned long long) n_missed, (unsigned long long) n_read);
            pd_list(g_pd_file, readm);
            std::fputc('\t', g_pd_file);
            pd_list(g_pd_file, skipped);
            std::fputc('\t', g_pd_file);
            pd_list(g_pd_file, hits_c);
            std::fputc('\t', g_pd_file);
            pd_list(g_pd_file, pred_c);
            std::fputc('\t', g_pd_file);
            for (int64_t t = 0; t < n_tok; ++t) {
                if (t) std::fputc('|', g_pd_file);
                for (int j = 0; j < 10; ++j)
                    std::fprintf(g_pd_file, "%d:%d,", (int) pid[t * k + j], (int) (pw[t * k + j] * 1000.0f + 0.5f));
            }
            std::fputc('\t', g_pd_file);
            for (int64_t t = 0; t < n_tok; ++t) {
                if (t) std::fputc('|', g_pd_file);
                for (int j = 0; j < 10; ++j) std::fprintf(g_pd_file, "%d,", (int) ids[t * k + j]);
            }
            std::fputc('\n', g_pd_file);
        }
    }
}

void ps5_pred_score(ExpertDispatch& d, const int32_t* ids, int64_t n_tok, int64_t k, const int32_t* demand_ids,
                    size_t demand_n) {
    if (!pd_on()) return;
    const auto ts0 = std::chrono::steady_clock::now();
    ps5_pred_score_inner(d, ids, n_tok, k, demand_ids, demand_n);
    g_pd_host.score_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts0).count();
}
}  // namespace

namespace {
// the verify window's per-entry tables in `expert_pool_dispatch_multi` (`kind`, `distinct`, `first_of`)
'''))

# E5: the dispatch-start mark (the multi dispatch only)
SOURCE.append(("E5 dispatch mark",
r'''    using namespace strata::kernels::cpu;
    if (d.failed) return;
    if (n_tok < 1 || n_tok > strata::kernels::kWindowMaxT) {
''',
r'''    using namespace strata::kernels::cpu;
    ps5_pred_host_mark(0, std::chrono::steady_clock::now());   // STRATA_PS5_PRED_DIAG: the GPU's ring was just seen
    if (d.failed) return;
    if (n_tok < 1 || n_tok > strata::kernels::kWindowMaxT) {
'''))

# E6: the scoring call, after the tail skip and before any reservation
SOURCE.append(("E6 scoring call",
r'''                !(d.peer && d.peer->has(d.layers,e)) && !helper_holds(e)) demand_ids[demand_n++] = e;
        }
        if (d.plan->demand_overlap) {
''',
r'''                !(d.peer && d.peer->has(d.layers,e)) && !helper_holds(e)) demand_ids[demand_n++] = e;
        }
        ps5_pred_score(d, ids, n_tok, k, demand_ids, demand_n);   // STRATA_PS5_PRED_DIAG: scoring only
        if (d.plan->demand_overlap) {
'''))

# E7-E10: the CPU predictor probe also writes its uncached vote order, so both predictors are scored by one rule
SOURCE.append(("E7 probe header",
r'''std::fprintf(probe_,"gen\tlayer\thave\tlead_us\tmisses\tp10\th10\tp14\th14\tp20\th20\tv4\thv4\tv8\thv8\tv12\thv12\tmiss_ids\tp10_ids\tp14_ids\tp20_ids\n");''',
r'''std::fprintf(probe_,"gen\tlayer\thave\tlead_us\tmisses\tp10\th10\tp14\th14\tp20\th20\tv4\thv4\tv8\thv8\tv12\thv12\tmiss_ids\tp10_ids\tp14_ids\tp20_ids\tvote_ids\n");'''))

SOURCE.append(("E8 probe arrays",
r'''    int np[3]={}, nh[3]={}, nv[3]={}, hv[3]={};
''',
r'''    int np[3]={}, nh[3]={}, nv[3]={}, hv[3]={};
    int fresh_ids[kVoteN]; int nfresh=0;   // the uncached vote order (STRATA_PS5_PRED_DIAG compares with it)
'''))

SOURCE.append(("E9 probe collect",
r'''            const int e=v-1;
            if (excluded(e)) continue;
''',
r'''            const int e=v-1;
            if (excluded(e)) continue;
            fresh_ids[nfresh++]=e;
'''))

SOURCE.append(("E10 probe print",
r'''        for (int e:predicted[s]) std::fprintf(probe_,"%d,",e);
    }
    std::fputc('\n',probe_);
''',
r'''        for (int e:predicted[s]) std::fprintf(probe_,"%d,",e);
    }
    std::fputc('\t',probe_);
    for (int i=0;i<nfresh;++i) std::fprintf(probe_,"%d,",fresh_ids[i]);
    std::fputc('\n',probe_);
'''))


def apply(path, name, edits):
    with open(path, "rb") as f:
        raw = f.read()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != EXPECTED[name]:
        print(f"warning: {path}: sha256 {digest} is not the reconstructed {name}; anchors decide")
    text = raw.decode("utf-8")
    for label, old, new in edits:
        count = text.count(old)
        if count != 1:
            print(f"error: {path}: {label}: the anchor occurs {count} times (must be once); nothing written")
            return None
        text = text.replace(old, new, 1)
    return text


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    out = []
    for path, name, edits in ((sys.argv[1], "verify.cpp", VERIFY), (sys.argv[2], "expert_source.cpp", SOURCE)):
        text = apply(path, name, edits)
        if text is None:
            return 1
        out.append((path, text))
    for path, text in out:   # both or neither
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        print(f"patched {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
