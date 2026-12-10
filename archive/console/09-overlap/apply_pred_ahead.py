#!/usr/bin/env python3
"""Apply the STRATA_PS5_PRED_AHEAD edits (09-overlap-design.md, section 7) on top of the pred-diag patch.

    python3 -I apply_pred_ahead.py <verify.cpp> <expert_source.cpp>

The two files must already carry apply_pred_diag.py's edits (in the variant builder: list 'pred-diag' before
'pred-ahead'; gtt-limit, lazy-kv and mtp-release may come before or after, they touch other lines).  Every edit is an
exact old -> new replacement; each old text must occur exactly once when it is applied, else nothing is written and
the exit status is 1.  Both files or neither are written.  Checked against r3 = build-layout sources + gtt-limit +
lazy-kv + mtp-release + pred-diag (verify.cpp sha256 2ae1ca18..., expert_source.cpp a474b89d...).

STRATA_PS5_PRED_AHEAD=N (1..8): up to N predicted experts per layer are read ahead by a dedicated thread as soon as
the window graph publishes the next layer's prediction.  Unset: no thread is started and nothing new runs; the
prediction itself is recorded only if STRATA_PS5_PRED_DIAG is set, as before.
"""
import sys

# ------------------------------------------------------------------------------------------------ verify.cpp
VERIFY = []

VERIFY.append(("A1 owner atomic",
r'''    const void* owner = nullptr;
    int mode = 0;                                   // variants recorded: 1 or 2
''',
r'''    std::atomic<const void*> owner{nullptr};        // atomic: STRATA_PS5_PRED_AHEAD's thread reads it
    int mode = 0;                                   // variants recorded: 1 or 2
'''))

VERIFY.append(("A2 window words",
r'''    int G = 1;
    size_t slot(int variant, int64_t layer, int grp) const {
''',
r'''    int G = 1;
    // STRATA_PS5_PRED_AHEAD: the current window's shape for the prefetch thread, written before each launch, and the
    // verifier's flag B word (STRATA_PS5_PRED_AHEAD_ISSUE=afterB)
    std::atomic<uint64_t> win_gen{0};
    std::atomic<int> win_G{1}, win_T{0};
    std::atomic<int64_t> win_lb{0};
    const uint32_t* h_flagB = nullptr;
    size_t slot(int variant, int64_t layer, int grp) const {
'''))

VERIFY.append(("A3 accessors for the prefetch thread",
r'''bool Verifier::release_gpu_waits(int timeout_ms) {
''',
r'''// STRATA_PS5_PRED_AHEAD (expert_source.cpp, the prefetch thread): whether this verifier records the prediction, the
// current window's number, flag B (the host's "this step's reads have landed" word), and the newest prediction.
bool ps5_pred_available(const void* verifier) {
    const Ps5Pred& P = g_ps5_pred;
    return verifier != nullptr && P.owner.load(std::memory_order_acquire) == verifier && P.mode >= 1;
}
uint64_t ps5_pred_window(const void* verifier) {
    const Ps5Pred& P = g_ps5_pred;
    if (verifier == nullptr || P.owner.load(std::memory_order_acquire) != verifier) return 0;
    return P.win_gen.load(std::memory_order_acquire);
}
uint32_t ps5_pred_flag_b(const void* verifier) {
    const Ps5Pred& P = g_ps5_pred;
    if (verifier == nullptr || P.owner.load(std::memory_order_acquire) != verifier || P.h_flagB == nullptr) return UINT32_MAX;
    return *(const volatile uint32_t*) P.h_flagB;
}
// The newest variant-0 prediction published in this window, if newer than (*gen, *seq): it is for `layer`, one token
// group of n_tok rows (ids and weights, n_tok x 10 in rank order).  *seq becomes the ring of the publishing step.
// False: nothing new, the last layer, or a window boundary in between (then ask again).
bool ps5_pred_newest(const void* verifier, uint64_t* gen, uint32_t* seq, int64_t* layer, int* n_tok,
                     const int32_t** ids, const float** weights) {
    const Ps5Pred& P = g_ps5_pred;
    if (verifier == nullptr || P.owner.load(std::memory_order_acquire) != verifier || P.mode < 1) return false;
    const uint64_t g0 = P.win_gen.load(std::memory_order_acquire);
    const uint32_t s = *(const volatile uint32_t*) P.h_seq;
    std::atomic_thread_fence(std::memory_order_acquire);
    strata_load_fence();
    const int G = P.win_G.load(std::memory_order_relaxed), T = P.win_T.load(std::memory_order_relaxed);
    const int64_t lb = P.win_lb.load(std::memory_order_relaxed);
    if (P.win_gen.load(std::memory_order_acquire) != g0) return false;
    if (g0 == *gen && s <= *seq) return false;
    *gen = g0;
    *seq = s;
    if (s == 0 || G < 1 || G > 2 || T < 1 || (int64_t) T > P.max_t) return false;
    const int64_t l = lb + (int64_t) (s - 1) / G;   // the layer whose post() published it
    const int grp = (int) ((s - 1) % (uint32_t) G);
    if (l + 1 >= P.n_layers) return false;
    *layer = l + 1;
    *n_tok = G == 2 ? (grp == 0 ? (T + 1) / 2 : T - (T + 1) / 2) : T;
    const size_t at = P.slot(0, l + 1, grp);
    *ids = P.h_ids + at;
    *weights = P.h_w + at;
    return true;
}

bool Verifier::release_gpu_waits(int timeout_ms) {
'''))

VERIFY.append(("A4 record when PRED_AHEAD is set",
r'''    if (const char* pdv = std::getenv("STRATA_PS5_PRED_DIAG");
        pdv != nullptr && std::atoi(pdv) > 0 && g_ps5_pred.owner == nullptr && lb_ == 0 && le_ == g.n_layers) {
''',
r'''    const char* pdv = std::getenv("STRATA_PS5_PRED_DIAG");
    const char* pav = std::getenv("STRATA_PS5_PRED_AHEAD");   // STRATA_PS5_PRED_AHEAD reads variant 0 ahead
    const bool pd_diag = pdv != nullptr && std::atoi(pdv) > 0, pd_ahead = pav != nullptr && std::atoi(pav) > 0;
    const int pd_mode = std::min(2, std::max(pd_diag ? std::atoi(pdv) : 0, pd_ahead ? 1 : 0));
    if (pd_mode > 0 && g_ps5_pred.owner == nullptr && lb_ == 0 && le_ == g.n_layers) {
'''))

VERIFY.append(("A5 mode, flag B, message",
r'''        P.mode = std::min(2, std::atoi(pdv));
        P.owner = this;
        std::fprintf(stderr, "strata: STRATA_PS5_PRED_DIAG=%d: the next layer's routing is predicted from the partial "
                             "residual (after the cached experts%s) and scored by the host; no reads, outputs unchanged\n",
                     P.mode, P.mode >= 2 ? ", and from the full residual after the combine" : "");
''',
r'''        P.mode = pd_mode;
        P.h_flagB = h_flagB_;
        P.owner = this;
        std::fprintf(stderr, "strata: the window graph predicts the next layer's routing from the partial residual (after "
                             "the cached experts%s)%s%s\n", P.mode >= 2 ? ", and from the full residual after the combine" : "",
                     pd_diag ? "; STRATA_PS5_PRED_DIAG scores it (no reads)" : "",
                     pd_ahead ? "; STRATA_PS5_PRED_AHEAD reads its experts ahead" : "");
'''))

VERIFY.append(("A6 window shape and number",
r'''        *(volatile uint32_t*) (g_ps5_pred.h_seq + 16) = 0;
        g_ps5_pred.step = -1;
    }
''',
r'''        *(volatile uint32_t*) (g_ps5_pred.h_seq + 16) = 0;
        g_ps5_pred.step = -1;
        // STRATA_PS5_PRED_AHEAD: this window's shape, then its number (the prefetch thread reads them after it)
        g_ps5_pred.win_T.store(T, std::memory_order_relaxed);
        g_ps5_pred.win_G.store(groups_[T] > 0 ? groups_[T] : 1, std::memory_order_relaxed);
        g_ps5_pred.win_lb.store((int64_t) lb_, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        g_ps5_pred.win_gen.fetch_add(1, std::memory_order_release);
    }
'''))

# ------------------------------------------------------------------------------------------- expert_source.cpp
SOURCE = []

SOURCE.append(("B1 stop before close",
r'''void FileExpertSource::close() {
    if (ps5_hot.owner==this) {
''',
r'''void ps5_pred_ahead_stop(const void* src);   // STRATA_PS5_PRED_AHEAD (defined with the prefetch thread)

void FileExpertSource::close() {
    ps5_pred_ahead_stop(this);   // STRATA_PS5_PRED_AHEAD: the prefetch thread ends before this source does
    if (ps5_hot.owner==this) {
'''))

SOURCE.append(("B2 the prefetch thread",
r'''void FileExpertSource::demand_cache_window() {
''',
r'''// ---- STRATA_PS5_PRED_AHEAD=N (opt-in, 1..8; 09-overlap-design.md section 7): read ahead the experts of the GPU's
// next-layer prediction.  While a layer waits for its missed experts, the window graph publishes the next layer's
// top-10 per row from the partial residual (verify.cpp, Ps5Pred, variant 0).  A dedicated thread takes it at once and
// hands up to N uncached experts to demand_predict: the reservations, joins and counters of the CPU predictor's
// bounded read-ahead (STRATA_PS5_DEMAND_AHEAD), which therefore must not run beside it (CPU lookahead off).  The
// serving thread never waits for this thread; it joins only a read in flight that it needs anyway.  Unset: nothing.
bool ps5_pred_available(const void* verifier);
uint64_t ps5_pred_window(const void* verifier);
uint32_t ps5_pred_flag_b(const void* verifier);
bool ps5_pred_newest(const void* verifier, uint64_t* gen, uint32_t* seq, int64_t* layer, int* n_tok,
                     const int32_t** ids, const float** weights);
namespace {
enum PaRule { kPaRank2 = 0, kPaRank4 = 1, kPaWeight10 = 2 };
struct PaState {
    std::atomic<bool> quit{false};
    bool tried = false;           // the serving thread's one start attempt
    const void* src = nullptr;    // the source the thread reads for (set and cleared by the serving thread)
    std::thread th;
    std::atomic<uint64_t> seen{0}, empty{0}, issued{0}, dropped{0};
    uint64_t windows = 0;         // demand_cache_window calls while the thread runs (under demand_mu_)
    ~PaState() {
        quit.store(true, std::memory_order_release);
        if (th.joinable()) th.join();
    }
};
PaState g_pa;
int pa_limit() {
    static const int n = [] {
        const char* v = std::getenv("STRATA_PS5_PRED_AHEAD");
        const int x = v != nullptr ? std::atoi(v) : 0;
        return x >= 1 && x <= 8 ? x : 0;
    }();
    return n;
}
inline void pa_pause() {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#else
    std::this_thread::yield();
#endif
}
const char* pa_rule_name(int rule) { return rule == kPaRank4 ? "rank4" : rule == kPaWeight10 ? "weight10" : "rank2"; }
// The prediction's experts in read order: votes (10 - rank, summed over the group's rows), then best rank, then id;
// only those the rule keeps (rank2: some row ranks it 0..2; rank4: 0..4; weight10: some row's weight >= 0.10) and the
// GPU cache does not hold.  demand_predict then skips the ones the RAM cache holds and takes the first N.
int pa_candidates(const int32_t* ids, const float* w, int n_tok, int64_t layer, const int32_t* host_res,
                  int64_t n_expert, int rule, int32_t* out) {
    int32_t ce[160], csc[160], cbr[160];
    float cw[160];
    int nc = 0;
    for (int t = 0; t < n_tok && t < 16; ++t)
        for (int j = 0; j < 10; ++j) {
            const int32_t e = ids[t * 10 + j];
            if (e < 0 || e >= n_expert) continue;
            if (host_res != nullptr && host_res[(size_t) layer * (size_t) n_expert + (size_t) e] >= 0) continue;
            int q = 0;
            while (q < nc && ce[q] != e) ++q;
            if (q == nc) {
                if (nc == 160) continue;
                ce[nc] = e; csc[nc] = 0; cbr[nc] = 99; cw[nc] = 0.0f; ++nc;
            }
            csc[q] += 10 - j;
            cbr[q] = std::min<int32_t>(cbr[q], j);
            cw[q] = std::max(cw[q], w[t * 10 + j]);
        }
    int ord[160], m = 0;
    for (int q = 0; q < nc; ++q) {
        const bool keep = rule == kPaRank4 ? cbr[q] <= 4 : rule == kPaWeight10 ? cw[q] >= 0.10f : cbr[q] <= 2;
        if (keep) ord[m++] = q;
    }
    std::sort(ord, ord + m, [&](int a, int b) {
        return csc[a] != csc[b] ? csc[a] > csc[b] : cbr[a] != cbr[b] ? cbr[a] < cbr[b] : ce[a] < ce[b];
    });
    for (int i = 0; i < m; ++i) out[i] = ce[ord[i]];
    return m;
}
void pa_loop(ExpertSource* src, const void* verifier, const int32_t* host_res, int64_t n_expert, int limit, int rule,
             bool after_b) {
    strata::platform::name_this_thread("strata-predahead");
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
            // a window publishes one prediction about every 2 ms: spin while one is due, sleep between windows
            if (std::chrono::steady_clock::now() - active < std::chrono::milliseconds(5)) pa_pause();
            else std::this_thread::sleep_for(std::chrono::microseconds(100));
            continue;
        }
        active = std::chrono::steady_clock::now();
        g_pa.seen.fetch_add(1, std::memory_order_relaxed);
        int32_t cand[160];
        const int nc = pa_candidates(ids, w, n_tok, layer, host_res, n_expert, rule, cand);
        if (nc == 0) {
            g_pa.empty.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        if (after_b)   // STRATA_PS5_PRED_AHEAD_ISSUE=afterB: wait until the publishing layer's own reads have landed
            while (!g_pa.quit.load(std::memory_order_relaxed) && ps5_pred_flag_b(verifier) < seq &&
                   ps5_pred_window(verifier) == gen)
                pa_pause();
        const uint64_t ticket = src->demand_prediction_ticket();
        if (ps5_pred_window(verifier) != gen) {   // the window ended meanwhile: its prediction is stale
            g_pa.dropped.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        // Reserves at most `limit` of the uncached candidates and reads them on THIS thread's AIO context (blocking
        // only this thread); refuses a stale ticket, a layer whose dispatch began, and a closed gate (the hot
        // extension's transitions, STRATA_PS5_HOT_AHEAD=1).
        src->demand_predict(layer, cand, (size_t) nc, ticket, (size_t) limit);
        g_pa.issued.fetch_add(1, std::memory_order_relaxed);
    }
}
void ps5_pred_ahead_report(uint64_t reads, uint64_t bytes, uint64_t used, uint64_t joined, uint64_t unused,
                           uint64_t stale, double wait_us, bool failed) {
    if (pa_limit() == 0 || g_pa.src == nullptr || ++g_pa.windows % 100 != 0) return;
    std::fprintf(stderr, "strata ps5 pred ahead: %llu windows; reads=%llu (%.2f per window, %.2f GB) used=%llu (%.3f of "
                         "the reads) joined=%llu unused_evictions=%llu stale=%llu wait_ms=%.3f failed=%d; predictions "
                         "seen=%llu without a candidate=%llu issued=%llu dropped=%llu\n",
                 (unsigned long long) g_pa.windows, (unsigned long long) reads, (double) reads / (double) g_pa.windows,
                 (double) bytes / 1e9, (unsigned long long) used, reads ? (double) used / (double) reads : 0.0,
                 (unsigned long long) joined, (unsigned long long) unused, (unsigned long long) stale, wait_us / 1000.0,
                 (int) failed, (unsigned long long) g_pa.seen.load(), (unsigned long long) g_pa.empty.load(),
                 (unsigned long long) g_pa.issued.load(), (unsigned long long) g_pa.dropped.load());
}
}  // namespace

// The serving thread at each verify layer: starts the prefetch thread once, if every condition holds.
void ps5_pred_ahead_start(ExpertDispatch& d) {
    const int limit = pa_limit();
    if (limit == 0 || g_pa.tried) return;
    g_pa.tried = true;
    const auto env_is = [](const char* name, const char* value) {
        const char* v = std::getenv(name);
        return v != nullptr && std::strcmp(v, value) == 0;
    };
    const char* why = nullptr;
    if (d.plan == nullptr || !d.plan->demand_overlap || d.plan->pcie_mode != 1 || d.plan->ctx == nullptr || d.src == nullptr)
        why = "it needs the PS5 demand overlap with direct aliases (STRATA_PS5_DEMAND_OVERLAP=1, --pcie-mode direct)";
    else if (d.lookahead != nullptr)
        why = "the CPU lookahead runs: set STRATA_LOOKAHEAD=0 (demand_predict takes one background owner)";
    else if (env_is("STRATA_PS5_TAIL_COLD_ONLY", "1"))
        why = "STRATA_PS5_TAIL_COLD_ONLY=1 makes the tail skip depend on the RAM cache: a read-ahead could change the output";
    else if (env_is("STRATA_PS5_DEMAND_SPLIT", "1"))
        why = "the demand split does not take joined predictions";
    else if (!ps5_pred_available(d.plan->ctx))
        why = "the window graph records no prediction (one verifier, no layer split; the variable must be set at start)";
    if (why != nullptr) {
        std::fprintf(stderr, "strata: STRATA_PS5_PRED_AHEAD=%d refused: %s\n", limit, why);
        return;
    }
    const char* r = std::getenv("STRATA_PS5_PRED_AHEAD_RULE");
    const int rule = r != nullptr && !std::strcmp(r, "rank4") ? kPaRank4
                   : r != nullptr && !std::strcmp(r, "weight10") ? kPaWeight10 : kPaRank2;
    if (r != nullptr && std::strcmp(r, pa_rule_name(rule)) != 0)
        std::fprintf(stderr, "strata: STRATA_PS5_PRED_AHEAD_RULE=%s is not rank2, rank4 or weight10: rank2\n", r);
    const bool after_b = env_is("STRATA_PS5_PRED_AHEAD_ISSUE", "afterB");
    g_pa.src = d.src;
    g_pa.th = std::thread(pa_loop, d.src, (const void*) d.plan->ctx, d.host_res, d.n_expert, limit, rule, after_b);
    std::fprintf(stderr, "strata: STRATA_PS5_PRED_AHEAD=%d: a prefetch thread reads ahead the experts of the GPU's "
                         "next-layer prediction (rule %s, issued %s) through demand_predict; outputs unchanged\n",
                 limit, pa_rule_name(rule), after_b ? "after the layer's own reads" : "at once");
}

void ps5_pred_ahead_stop(const void* src) {
    if (g_pa.src == nullptr || g_pa.src != src) return;
    g_pa.quit.store(true, std::memory_order_release);
    if (g_pa.th.joinable()) g_pa.th.join();
    g_pa.src = nullptr;
}

void FileExpertSource::demand_cache_window() {
'''))

SOURCE.append(("B3 report every 100 windows",
r'''    ++demand_ahead_ticket_; demand_ahead_layer_=-1;
    demand_slots_.begin_window();
}
''',
r'''    ++demand_ahead_ticket_; demand_ahead_layer_=-1;
    demand_slots_.begin_window();
    ps5_pred_ahead_report(demand_ahead_reads_, demand_ahead_bytes_, demand_ahead_used_, demand_ahead_joined_,
                          demand_ahead_wasted_, demand_ahead_stale_, demand_ahead_wait_us_, demand_ahead_failed_);
}
'''))

SOURCE.append(("B4 start the thread",
r'''        ps5_pred_score(d, ids, n_tok, k, demand_ids, demand_n);   // STRATA_PS5_PRED_DIAG: scoring only
''',
r'''        ps5_pred_ahead_start(d);   // STRATA_PS5_PRED_AHEAD: starts the prefetch thread once
        ps5_pred_score(d, ids, n_tok, k, demand_ids, demand_n);   // STRATA_PS5_PRED_DIAG: scoring only
'''))


def apply(path, edits):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if "Ps5Pred" not in text and "ps5_pred_score" not in text:
        print(f"error: {path}: the pred-diag edits are missing (apply apply_pred_diag.py first); nothing written")
        return None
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
    for path, edits in ((sys.argv[1], VERIFY), (sys.argv[2], SOURCE)):
        text = apply(path, edits)
        if text is None:
            return 1
        out.append((path, text))
    for path, text in out:
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        print(f"patched {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
