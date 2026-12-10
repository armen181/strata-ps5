// test_window_rule.cpp (strata-ps5, 1 Dec 2026): host test of ps5_window_rule.inc (patch spec-pcum, up_draft.py). No GPU.
//
//   c++ -O2 -std=c++20 -Wall -Wextra -o /tmp/test_window_rule test_window_rule.cpp && /tmp/test_window_rule
//
// 1. STRATA_SPEC_PCUM alone: window() is upstream PR #4856's loop (generate.cpp, after choose_window) on random drafts.
// 2. The drafter (mtp.cpp MtpDrafter::draft's gated chain, with keep() as its chain rule) never stops before a draft the
//    window keeps, and makes at most one draft past the window (the one whose probability ends it): the window of the
//    chain's drafts (zeros past the last, as draft() leaves them) equals the window of every draft.
// 3. STRATA_PS5_DRAFT_MORE: now()/seen() follow project-maya's Extra (src/hy4/hy4_main.cpp, 3ab51d48) step for step, and
//    an added row needs every draft of the window >= sure.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "ps5_window_rule.inc"

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); if (++failed > 20) std::exit(1); } } while (0)

// upstream PR #4856 (cb662e73d, generate.cpp): the window after choose_window
static int upstream_pcum(const float* dprob, int S_mtp, double min_p, double thr) {
    double prod = 1.0;
    int T = 1;
    while (T < S_mtp && dprob[(size_t) T - 1] >= (float) min_p && (prod *= (double) dprob[(size_t) T - 1]) >= thr) ++T;
    return T;
}

// project-maya's Extra (src/hy4/hy4_main.cpp at 3ab51d48), copied as the reference
struct MayaExtra {
    int n_more = 0, need = 1;
    int streak = 0, pause = 0, wait = 16;
    double rate = 0.55;
    int now() {
        if (pause > 0) { --pause; return 0; }
        return need > 0 ? std::min(n_more, streak / need) : n_more;
    }
    void seen(int k, int kept, int base) {
        streak = k > 0 && kept == k ? streak + 1 : 0;
        if (k <= base) return;
        const bool held = kept > base;
        rate = 0.875 * rate + (held ? 0.125 : 0.0);
        if (held) wait = 16;
        if (rate < 0.5) { pause = wait; wait = std::min(wait * 2, 512); rate = 0.55; }
    }
};

// MtpDrafter::draft's gated chain (r41 mtp.cpp): draft 0 always, draft j while chain_rule_(j - 1, p_{j-1}); the rest 0
static int drafter(Ps5WindowRule& r, const std::vector<float>& p, int max_steps, int cap, std::vector<float>& out) {
    out.assign(p.size(), 0.0f);
    out[0] = p[0];
    int n = 1;
    for (int j = 1; j < max_steps && r.keep(j - 1, p[(size_t) j - 1], cap); ++j) {
        out[(size_t) j] = p[(size_t) j];
        ++n;
    }
    if (n >= max_steps) (void) r.keep(n - 1, p[(size_t) n - 1], cap);   // the last step of a full chain
    return n;
}

// the drafts the chain must make for a window of T rows (cap c, usual uc): the window's drafts, plus the one that ended it
// when the window could have held it (T < c) and it was not known before it was made that it could not be kept
static int expected_drafts(const std::vector<float>& p, int T, int c, int uc, float sure) {
    if (T >= c) return std::max(1, T - 1);
    if (T == 1 || T < uc) return T;
    bool all = true;
    for (int j = 0; j < T - 1; ++j) all = all && p[(size_t) j] >= sure;
    return all ? T : T - 1;
}

static float draw(std::mt19937& g) {   // probabilities like an MTP head's: many near 1, a spread below
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    const float x = u(g);
    return x < 0.5f ? 0.9f + 0.1f * u(g) : u(g);
}

int main() {
    std::mt19937 g(12345);
    std::uniform_real_distribution<double> ud(0.0, 1.0);
    // 1 + 2: STRATA_SPEC_PCUM only
    for (int it = 0; it < 200000; ++it) {
        Ps5WindowRule r;
        r.on = true;
        r.base = ud(g) < 0.2 ? 0.0 : ud(g);
        r.deep = ud(g) < 0.5 ? r.base : ud(g);
        r.d0 = 16384; r.d1 = 49152;
        const int S_mtp = 2 + (int) (g() % 4);                 // 2..5
        const double min_p = ud(g) < 0.1 ? 0.0 : 0.3 + 0.6 * ud(g);
        const int64_t pos = (int64_t) (g() % 70000);
        std::vector<float> p((size_t) S_mtp - 1 + 3);
        for (auto& x : p) x = draw(g);
        CHECK(r.window(p.data(), S_mtp, min_p, pos) == upstream_pcum(p.data(), S_mtp, min_p, r.at(pos)));
        r.arm(min_p, pos);
        std::vector<float> chain;
        const int n = drafter(r, p, S_mtp - 1, S_mtp, chain);
        const int full = r.window(p.data(), S_mtp, min_p, pos), got = r.window(chain.data(), S_mtp, min_p, pos);
        CHECK(got == full);
        CHECK(full - 1 <= n);          // every kept draft was made
        CHECK(n <= std::max(1, full)); // at most the one draft that ended the window past it
        CHECK(n == expected_drafts(p, full, S_mtp, S_mtp, r.sure));
    }
    // 3: STRATA_PS5_DRAFT_MORE (with and without a product threshold)
    for (int run = 0; run < 2000; ++run) {
        Ps5WindowRule r;
        MayaExtra m;
        r.on = true;
        r.more_n = m.n_more = 1 + (int) (g() % 2);
        r.need = m.need = (int) (g() % 3);
        r.sure = 0.7f + 0.25f * (float) ud(g);
        r.base = r.deep = run % 2 ? 0.0 : 0.4 * ud(g);
        const int S_mtp = r.more_n + 2 + (int) (g() % 3);       // the usual window 2..4 rows
        const double min_p = 0.5 + 0.3 * ud(g);
        for (int w = 0; w < 400; ++w) {
            std::vector<float> p((size_t) S_mtp - 1 + 3);
            for (auto& x : p) x = draw(g);
            const int64_t pos = 8192 + w;
            r.arm(min_p, pos);
            const int extra = m.now();
            CHECK(r.more_cur == extra);
            std::vector<float> chain;
            const int n = drafter(r, p, S_mtp - 1, S_mtp, chain);
            const int full = r.window(p.data(), S_mtp, min_p, pos), T = r.window(chain.data(), S_mtp, min_p, pos);
            CHECK(T == full);
            CHECK(T - 1 <= n);
            CHECK(n <= std::max(1, T));
            const int uc = S_mtp - r.more_n;
            CHECK(n == expected_drafts(p, T, std::min(S_mtp, uc + extra), uc, r.sure));
            CHECK(T <= std::min(S_mtp, uc + extra));
            if (T > uc)                                          // an added row: every draft of the window is sure
                for (int j = 0; j < T - 1; ++j) CHECK(p[(size_t) j] >= r.sure);
            // the window the PCUM/min_p rule alone gives at the usual cap is never cut by the added rows
            Ps5WindowRule plain = r;
            plain.more_n = 0; plain.more_cur = 0;
            CHECK(std::min(T, uc) == plain.window(p.data(), uc, min_p, pos));
            const int k = T - 1, kept = (int) (g() % (unsigned) (k + 1));   // the verify's acceptance (any)
            const int kk = ud(g) < 0.6 ? k : kept;
            r.seen(k, kk, S_mtp);
            m.seen(k, kk, uc - 1);
            CHECK(r.streak == m.streak && r.pause == m.pause && r.wait == m.wait && r.rate == m.rate);
        }
    }
    // the threshold by depth (upstream's PcumRule::at)
    {
        Ps5WindowRule r;
        r.base = 0.0; r.deep = 0.3; r.d0 = 16384; r.d1 = 49152;
        CHECK(r.at(0) == 0.0 && r.at(16384) == 0.0 && r.at(49152) == 0.3 && r.at(200000) == 0.3);
        CHECK(r.at(32768) > 0.149 && r.at(32768) < 0.151);
        r.deep = r.base = 0.4;
        CHECK(r.at(0) == 0.4 && r.at(100000) == 0.4);
    }
    if (failed) { std::fprintf(stderr, "test_window_rule: %d failed\n", failed); return 1; }
    std::printf("test_window_rule: ok\n");
    return 0;
}
