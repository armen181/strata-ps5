// test_mmq_ids_rows.cpp (strata-ps5, 1 Dec 2026): host test of ps5_mmq_ids_rows.inc (patch mmq-ids-slack, up_draft.py).
// No GPU. It enumerates the row-id indices llama.cpp's MMQ reads for random routings of a chunk (the reading rule of
// upstream f225844d1's mmq_ids_margin_test, from the kernels' text in src/prefill/moe_mmq_tab.cuh, the mirror of the
// pinned mmq.cuh): the main kernel copies ids[col_low + jt*J + j] for every j < J of each tile with jt*J < col_diff; the
// stream-k fixup reads the same expression for jt < ceil(max_rows / J) for every expert of the launch, empty or not.
//
//   c++ -O2 -std=c++20 -Wall -Wextra -o /tmp/test_mmq_ids_rows test_mmq_ids_rows.cpp
//   STRATA_PS5_MMQ_IDS_SLACK=1 /tmp/test_mmq_ids_rows on && /tmp/test_mmq_ids_rows off
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

constexpr int64_t K = 10;   // prefill.cpp: experts per token
#include "ps5_mmq_ids_rows.inc"

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); if (++failed > 20) std::exit(1); } } while (0)

int main(int argc, char** argv) {
    const bool on = argc > 1 && std::strcmp(argv[1], "on") == 0;
    CHECK(ps5_mmq_ids_slack_on() == on);
    if (!on) {   // unset: the sizes of before, exactly
        for (size_t T : {0u, 1u, 64u, 1024u, 2048u, 8192u, 65536u}) {
            CHECK(mmq_ids_rows(T) == T * (size_t) K);
            CHECK(ps5_mmq_ids_table_rows(T * 10, T) == T * 10);
        }
        if (failed) return 1;
        std::printf("test_mmq_ids_rows: ok (off: T*K)\n");
        return 0;
    }
    std::mt19937 g(7);
    int64_t worst_past_exact = 0;
    for (int it = 0; it < 4000; ++it) {
        const int64_t T = 1 + (int64_t) (g() % (it % 3 == 0 ? 64 : 4096));
        const int NE = 512, group = 16;
        // a routing: each token picks K distinct experts; skew some layouts towards the late experts
        std::vector<int64_t> rows((size_t) NE, 0);
        const bool late = it % 4 == 0;
        for (int64_t t = 0; t < T; ++t) {
            std::vector<int> pick;
            while ((int64_t) pick.size() < K) {
                int e = (int) (g() % NE);
                if (late && g() % 2) e = NE - 1 - (int) (g() % 12);
                if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
            }
            for (int e : pick) ++rows[(size_t) e];
        }
        std::vector<int64_t> lo((size_t) NE + 1, 0);
        for (int e = 0; e < NE; ++e) lo[(size_t) e + 1] = lo[(size_t) e] + rows[(size_t) e];
        CHECK(lo[(size_t) NE] == T * K);
        const size_t table = mmq_ids_rows((size_t) T);
        CHECK(table >= (size_t) (T * K));
        for (int J = 8; J <= 128; J += 8) {
            for (int g0 = 0; g0 < NE; g0 += group) {   // one launch per 16 experts (MMQ_GROUP), max_rows of the launch
                int64_t max_rows = 0;
                for (int e = g0; e < g0 + group; ++e) max_rows = std::max(max_rows, rows[(size_t) e]);
                CHECK(max_rows <= T);
                int64_t hi = -1;
                for (int e = g0; e < g0 + group; ++e) {
                    const int64_t col_low = lo[(size_t) e], col_diff = rows[(size_t) e];
                    for (int64_t jt = 0; jt * J < col_diff; ++jt) hi = std::max(hi, col_low + jt * J + J - 1);   // main kernel
                    const int64_t ntx = (max_rows + J - 1) / J;
                    if (ntx > 0) hi = std::max(hi, col_low + (ntx - 1) * J + J - 1);                            // stream-k fixup
                }
                CHECK(hi < (int64_t) table);
                worst_past_exact = std::max(worst_past_exact, hi - (T * K - 1));
            }
        }
    }
    CHECK(worst_past_exact > 0);   // the exact table of before is read past its end by these layouts
    CHECK(mmq_ids_rows(2048) == 2048 * 10 + 2048 + 128);
    CHECK(mmq_ids_rows(1) == 10 + 128 + 128);
    CHECK(ps5_mmq_ids_table_rows((size_t) 1 << 51, 1) == 0 && ps5_mmq_ids_table_rows(1, (size_t) 1 << 41) == 0);
    CHECK(mmq_ids_rows((size_t) 1 << 41) == 0);
    if (failed) { std::fprintf(stderr, "test_mmq_ids_rows: %d failed\n", failed); return 1; }
    std::printf("test_mmq_ids_rows: ok (on; the exact T*K table is read up to %lld ids past its end)\n",
                (long long) worst_past_exact);
    return 0;
}
