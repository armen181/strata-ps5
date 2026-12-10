#!/usr/bin/env python3
"""Host unit test of the miss-groups tracker (up_read.py, patch miss-groups). Run with: python3 -I test_miss_groups.py

It takes MG_TRACKER (the exact text the patch inserts into expert_source.cpp), compiles it with g++ against a mock
GpuPlanSink and a mock n12_mg_current, and replays random layers: a plan laid out as ready_plan lays it out (hot
entries, then every missed expert in segment 0 in plan order), own reads landing in random order through
n12_mg_landed, the end of the reads (n12_mg_reads_done, with or without a joined read-ahead expert pending), and
n12_mg_finish. At every flag rise it copies the plan as the GPU would and checks:
  - every missed expert is computed exactly once over the groups, with exactly its own rows (dst, tok);
  - a group k >= 1 holds only own reads that had landed before its flag rose, and its segment and rows are the same in
    every later copy of the plan (the GPU may copy at any time after the flag);
  - flags rise in order and are all up (= the step's ring) at the end; group 0's count is what n12_mg_finish returns;
  - the hot part of the plan never changes, the rows of the whole plan are a permutation of the original rows;
  - a failed step computes only groups whose reads had landed, and group 0 is empty.
Needs g++ (C++20). Writes only to a temporary folder.
"""
import importlib.util
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('up_read', str(HERE.parent / 'up_read.py'))
up = importlib.util.module_from_spec(spec)
spec.loader.exec_module(up)

PRELUDE = r'''
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <vector>
namespace strata::core {
struct GpuPlanSink {   // the fields the tracker uses (expert_source.hpp)
    int32_t* counts = nullptr; int32_t* start = nullptr; int32_t* dst = nullptr; int32_t* tok = nullptr;
    unsigned long long* ptr = nullptr; unsigned long long* ptr2 = nullptr; int32_t* start2 = nullptr;
    int64_t cap = 0; void* ctx = nullptr;
};
uint32_t g_flag[4];
int32_t g_count[4];
uint32_t g_want = 0;
int g_n = 1;
int64_t g_cap = 160;
int n12_mg_current(const void*, uint32_t** flags, int32_t** counts, uint32_t* want, int64_t* cap) {
    *flags = g_flag; *counts = g_count; *want = g_want; *cap = g_cap; return g_n;
}
'''

MAIN = r'''
}  // namespace strata::core
using namespace strata::core;
struct Row { int32_t dst, tok; bool operator<(const Row& o) const { return dst != o.dst ? dst < o.dst : tok < o.tok; } };
static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { if (++fails < 20) { std::printf("FAIL line %d: ", __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } } while (0)

int main() {
    std::mt19937_64 rng(12345);
    long long trials = 0, early = 0, groups_formed = 0;
    for (int trial = 0; trial < 40000; ++trial) {
        const int N = 2 + (int) (rng() % 3);
        g_n = N; g_cap = 160; g_want = 1 + (uint32_t) (rng() % 90);
        // the plan buffers, as the verifier's mapped plan (cap 160)
        const int cap = (int) g_cap;
        std::vector<int32_t> counts(4), start(cap + 1), dst(cap), tok(cap), start2(cap + 1, -7);
        std::vector<unsigned long long> ptr(cap), ptr2(cap, 0xdeadull);
        GpuPlanSink P; P.counts = counts.data(); P.start = start.data(); P.dst = dst.data(); P.tok = tok.data();
        P.ptr = ptr.data(); P.ptr2 = ptr2.data(); P.start2 = start2.data(); P.cap = cap; P.ctx = (void*) &P;
        // a layer: nd distinct experts, each with 1..5 rows; some hot, the rest cold (own reads or joined)
        const int nd = 1 + (int) (rng() % 40);
        std::vector<int32_t> ids; std::vector<int64_t> distinct; std::vector<uint8_t> skip(nd, 0), cold_q(nd, 0), own_q(nd, 0);
        std::vector<int> nrows(nd);
        int total = 0;
        for (int q = 0; q < nd; ++q) { nrows[q] = 1 + (int) (rng() % 5); total += nrows[q]; }
        if (total > cap) continue;
        std::set<int32_t> used;
        for (int q = 0; q < nd; ++q) {
            int32_t e; do e = (int32_t) (rng() % 512); while (used.count(e)); used.insert(e);
            distinct.push_back((int64_t) ids.size());
            ids.push_back(e);
            const int r = (int) (rng() % 10);
            cold_q[q] = r < 6; own_q[q] = cold_q[q] && r < 5; skip[q] = !cold_q[q] && r == 9;   // (skip: tail-skipped, never cold)
        }
        // ready_plan's layout: pass 0 hot, pass 1 cold (plan order), rows contiguous, start2[cold] = entries
        int hot = 0, cold = 0, entries = 0, rowid = 0;
        std::map<unsigned long long, std::vector<Row>> rows_of;   // per expert pointer: its rows
        for (int pass = 0; pass < 2; ++pass) {
            for (int q = 0; q < nd; ++q) {
                if (skip[q] || (int) cold_q[q] != pass) continue;
                const unsigned long long p = 0x100000ull + (unsigned long long) ids[(size_t) distinct[q]] * 4096ull;
                if (pass) { ptr2[cold] = p; start2[cold] = entries; ++cold; } else { ptr[hot] = p; start[hot++] = entries; }
                for (int r = 0; r < nrows[q]; ++r) {
                    dst[entries] = rowid++; tok[entries] = (int32_t) (rng() % 16);
                    if (pass) rows_of[p].push_back({dst[entries], tok[entries]});
                    ++entries;
                }
            }
            if (!pass) { start[hot] = entries; start2[0] = entries; }
        }
        start2[cold] = entries;
        counts[0] = hot; counts[1] = entries;
        const std::vector<int32_t> hot_dst(dst.begin(), dst.begin() + start2[0]);
        std::vector<Row> all0;
        for (int x = 0; x < entries; ++x) all0.push_back({dst[x], tok[x]});
        std::sort(all0.begin(), all0.end());
        // the step: set_plan_slot zeroes the counts; flags are below the ring
        for (int k = 0; k < 4; ++k) { g_count[k] = 0; g_flag[k] = g_want - 1; }
        std::vector<uint8_t> is_cold(nd), skip_d(nd);
        for (int q = 0; q < nd; ++q) { is_cold[q] = cold_q[q]; skip_d[q] = skip[q]; }
        n12_mg_begin(P, false);
        n12_mg_plan(P, ids.data(), distinct.data(), nd, (const bool*) skip_d.data(), (const bool*) is_cold.data(), cold, entries);
        // the own reads (fills): their destinations; landing order random
        struct Fill { size_t v; int64_t layer, e; uint8_t* dst; };
        std::vector<Fill> fills;
        std::map<const uint8_t*, unsigned long long> ptr_of_dst;
        static uint8_t slots[600];
        for (int q = 0; q < nd; ++q)
            if (own_q[q] && !skip[q]) {
                uint8_t* d = slots + fills.size();
                fills.push_back({0, 0, ids[(size_t) distinct[q]], d});
                ptr_of_dst[d] = 0x100000ull + (unsigned long long) ids[(size_t) distinct[q]] * 4096ull;
            }
        std::shuffle(fills.begin(), fills.end(), rng);
        n12_mg_bind(fills);
        // the GPU's view: group k is read from the plan copied after flag k rises
        std::vector<std::vector<std::pair<unsigned long long, std::vector<Row>>>> group(N);
        std::vector<uint32_t> seen(N, 0);
        std::set<unsigned long long> landed_ptrs;
        int order_next = 1;
        const int64_t seg = g_cap / N;
        auto read_group = [&](int k, int cnt) {
            std::vector<std::pair<unsigned long long, std::vector<Row>>> g;
            const int64_t s = (int64_t) k * seg;
            for (int j = 0; j < cnt; ++j) {
                std::vector<Row> r;
                CHECK(start2[s + j] <= start2[s + j + 1] && start2[s + j] >= 0 && start2[s + j + 1] <= entries, "segment bounds");
                for (int x = start2[s + j]; x < start2[s + j + 1] && x >= 0 && x < cap; ++x) r.push_back({dst[x], tok[x]});
                g.push_back({ptr2[s + j], r});
            }
            return g;
        };
        auto watch = [&]() {
            for (int k = 1; k < N; ++k)
                if (g_flag[k] == g_want && seen[k] == 0) {
                    CHECK(k == order_next, "flag %d rose before flag %d", k, order_next);
                    order_next = k + 1;
                    seen[k] = 1;
                    group[k] = read_group(k, g_count[k]);
                    for (auto& gp : group[k]) CHECK(landed_ptrs.count(gp.first) == 1, "group %d holds an expert that had not landed", k);
                    if (g_count[k] > 0) ++groups_formed;
                }
        };
        watch();
        const bool fail = rng() % 8 == 0;
        const size_t land = fail ? fills.size() / 2 : fills.size();
        for (size_t i = 0; i < land; ++i) {
            landed_ptrs.insert(ptr_of_dst[fills[i].dst]);
            if (tl_n12_mg.armed) n12_mg_landed(fills[i].dst);   // as read_direct's hook
            watch();
        }
        const bool jp = rng() % 2 == 0;
        n12_mg_reads_done(!fail, jp);
        if (!fail) for (auto& f : fills) landed_ptrs.insert(ptr_of_dst[f.dst]);
        watch();
        const int c0 = n12_mg_finish(!fail, cold);
        watch();
        // every flag up, in order
        for (int k = 1; k < N; ++k) CHECK(g_flag[k] == g_want && seen[k] == 1, "flag %d not up at the end", k);
        // the groups passed on are the same in the final plan (the GPU may copy at any time after their flag)
        for (int k = 1; k < N; ++k) {
            const auto again = read_group(k, g_count[k]);
            CHECK(again.size() == group[k].size(), "group %d changed size", k);
            for (size_t j = 0; j < again.size() && j < group[k].size(); ++j)
                CHECK(again[j].first == group[k][j].first && again[j].second.size() == group[k][j].second.size() &&
                      std::equal(again[j].second.begin(), again[j].second.end(), group[k][j].second.begin(),
                                 [](const Row& a, const Row& b) { return a.dst == b.dst && a.tok == b.tok; }),
                      "group %d changed after its flag", k);
        }
        group[0] = read_group(0, c0);
        // hot part unchanged; all rows a permutation of the original
        CHECK(std::equal(hot_dst.begin(), hot_dst.end(), dst.begin()), "hot rows changed");
        CHECK(counts[0] == hot && counts[1] == entries, "counts changed");
        std::vector<Row> all1;
        for (int x = 0; x < entries; ++x) all1.push_back({dst[x], tok[x]});
        std::sort(all1.begin(), all1.end());
        CHECK(all0.size() == all1.size() && std::equal(all0.begin(), all0.end(), all1.begin(),
              [](const Row& a, const Row& b) { return a.dst == b.dst && a.tok == b.tok; }), "rows are not a permutation");
        // each missed expert once, with its own rows (a failed step: only landed ones, group 0 empty)
        std::map<unsigned long long, int> times;
        for (int k = 0; k < N; ++k)
            for (auto& gp : group[k]) {
                ++times[gp.first];
                auto want_rows = rows_of[gp.first];
                auto got_rows = gp.second;
                std::sort(want_rows.begin(), want_rows.end());
                std::sort(got_rows.begin(), got_rows.end());
                CHECK(want_rows.size() == got_rows.size() && std::equal(want_rows.begin(), want_rows.end(), got_rows.begin(),
                      [](const Row& a, const Row& b) { return a.dst == b.dst && a.tok == b.tok; }), "an expert's rows changed");
            }
        if (!fail) {
            CHECK((int) times.size() == cold, "%zu of %d missed experts computed", times.size(), cold);
            for (auto& t : times) CHECK(t.second == 1, "an expert computed %d times", t.second);
        } else {
            CHECK(c0 == 0, "a failed step's group 0 is not empty");
            for (auto& t : times) CHECK(t.second == 1, "an expert computed %d times (failed step)", t.second);
        }
        if (seen[1] && g_count[1] > 0) ++early;
        ++trials;
    }
    std::printf("%lld layers, %lld with an early group, %lld groups formed: %s\n", trials, early, groups_formed,
                fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
'''


def main():
    src = PRELUDE + up.MG_TRACKER + MAIN
    with tempfile.TemporaryDirectory() as d:
        cpp = os.path.join(d, 'test_mg.cpp')
        exe = os.path.join(d, 'test_mg')
        Path(cpp).write_text(src)
        r = subprocess.run(['g++', '-std=c++20', '-O1', '-Wall', '-Wextra', '-fsanitize=address,undefined', cpp, '-o', exe],
                           capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stderr[-4000:])
            return 1
        if r.stderr.strip():
            print(r.stderr.strip()[-2000:])
        return subprocess.run([exe]).returncode


if __name__ == '__main__':
    sys.exit(main())
