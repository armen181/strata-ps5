// Spec 02 (round 2): replay a fixture through the engine's own DemandSlots (CPU only, no GPU calls).
//
//   g++ -std=c++20 -O2 -I <dir that holds strata/core/demand_slots.hpp> bpt_replay.cpp -o bpt_replay
//   STRATA_PS5_DECODE_HOT_MIB=768 STRATA_PS5_DEMAND_BESTFIT=1 ./bpt_replay fixture.txt
//
// The fixture is written by bpt_sim.export_fixture() from a routing trace. It mirrors, call for call, what
// expert_source.cpp does in r9: retain_demands_impl (observe + find for every key, then find again or reserve, lines
// 4168-4221) and demand_predict (skip contained keys, reserve up to the limit, lines 3812-3827). Reads succeed:
// publish(q, true) follows each reservation at once. Prints one JSON line of counters.
//
// Fixture (text):  RPL1 n_keys n_slots
//                  n_slots lines: owner(-1 = empty) capacity
//                  events: W                         begin_window
//                          R                         enable_cycle_frequency (request start)
//                          D layer bytes n k1..kn    a layer's demands
//                          P layer bytes limit n k1..kn   read-ahead candidates in order
//                          E                         end
// Optional: STRATA_BPT_POLICY_FN=1 calls reserve_ps5() (the patched header of patch `cache-policy`) instead of reserve().
#include "strata/core/demand_slots.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using strata::core::detail::DemandSlots;

int main(int argc, char** argv) {
    if (argc != 2) { std::cerr << "usage: bpt_replay fixture.txt\n"; return 2; }
    std::ifstream in(argv[1]);
    std::string magic;
    size_t n_keys = 0, n_slots = 0;
    if (!(in >> magic >> n_keys >> n_slots) || magic != "RPL1") { std::cerr << "bad fixture header\n"; return 2; }
    std::vector<uint64_t> offsets(n_keys, UINT64_MAX), sizes(n_keys, 0);
    std::vector<uint64_t> empty_caps;
    std::vector<std::pair<long long, uint64_t>> table(n_slots);
    for (auto& t : table) in >> t.first >> t.second;
    // DemandSlots::init takes owned slots in key order; empty slots (the hot extension) are appended after them,
    // which is the engine's order too (append_empty_region after init).
    uint64_t at = 0;
    std::vector<size_t> owned_keys;
    for (const auto& t : table) if (t.first >= 0) owned_keys.push_back((size_t) t.first);
    // offsets must follow slot order: assign in key order (init enumerates keys ascending)
    std::vector<std::pair<size_t, uint64_t>> owned;
    for (const auto& t : table) if (t.first >= 0) owned.push_back({(size_t) t.first, t.second});
    std::sort(owned.begin(), owned.end());
    for (const auto& o : owned) { offsets[o.first] = at; sizes[o.first] = o.second; at += o.second; }
    const uint64_t base_end = at;
    for (const auto& t : table) if (t.first < 0) empty_caps.push_back(t.second);
    DemandSlots cache;
    if (!cache.init(offsets, sizes, base_end)) { std::cerr << "init refused\n"; return 1; }
    if (!empty_caps.empty() && !cache.append_empty_region(base_end, empty_caps)) { std::cerr << "append refused\n"; return 1; }
    const bool policy_fn = std::getenv("STRATA_BPT_POLICY_FN") && std::getenv("STRATA_BPT_POLICY_FN")[0] == '1';
    uint64_t demand_reads = 0, demand_bytes = 0, hits = 0, ra_reads = 0, ra_bytes = 0, spills = 0, victims_hash = 1469598103934665603ull;
    std::string ev;
    auto reserve = [&](size_t key, uint64_t bytes, size_t* victim) {
#ifdef BPT_HAVE_RESERVE_PS5
        if (policy_fn) return cache.reserve_ps5(key, bytes, victim, false);
#endif
        (void) policy_fn;
        return cache.reserve(key, bytes, victim);
    };
    auto reserve_ra = [&](size_t key, uint64_t bytes, size_t* victim) {
#ifdef BPT_HAVE_RESERVE_PS5
        if (policy_fn) return cache.reserve_ps5(key, bytes, victim, true);
#endif
        return cache.reserve(key, bytes, victim);
    };
    while (in >> ev) {
        if (ev == "E") break;
        if (ev == "W") { cache.begin_window(); continue; }
        if (ev == "R") { cache.enable_cycle_frequency(); continue; }
        if (ev == "D") {
            int layer; uint64_t bytes; size_t n;
            in >> layer >> bytes >> n;
            std::vector<size_t> keys(n);
            for (auto& k : keys) in >> k;
            for (auto k : keys) { cache.observe(k, layer); if (cache.find(k) != DemandSlots::none) ++hits; }
            for (auto k : keys) {
                if (cache.find(k) != DemandSlots::none) continue;
                size_t victim = DemandSlots::none;
                const size_t q = reserve(k, bytes, &victim);
                if (q == DemandSlots::none) { ++spills; continue; }
                cache.publish(q, true);
                ++demand_reads; demand_bytes += bytes;
                victims_hash = (victims_hash ^ (uint64_t) (victim == DemandSlots::none ? 0xFFFFFFull : victim)) * 1099511628211ull;
            }
            continue;
        }
        if (ev == "P") {
            int layer; uint64_t bytes; size_t limit, n;
            in >> layer >> bytes >> limit >> n;
            std::vector<size_t> keys(n);
            for (auto& k : keys) in >> k;
            size_t got = 0;
            for (auto k : keys) {
                if (got >= limit) break;
                if (cache.contains(k)) continue;
                size_t victim = DemandSlots::none;
                const size_t q = reserve_ra(k, bytes, &victim);
                if (q == DemandSlots::none) continue;
                cache.publish(q, true);
                ++got; ++ra_reads; ra_bytes += bytes;
                victims_hash = (victims_hash ^ (uint64_t) (victim == DemandSlots::none ? 0xFFFFFFull : victim)) * 1099511628211ull;
            }
            continue;
        }
        std::cerr << "bad event " << ev << "\n";
        return 2;
    }
    std::printf("{\"demand_reads\": %llu, \"demand_bytes\": %llu, \"hits\": %llu, \"ra_reads\": %llu, \"ra_bytes\": %llu, "
                "\"spills\": %llu, \"victims_hash\": \"%016llx\"}\n",
                (unsigned long long) demand_reads, (unsigned long long) demand_bytes, (unsigned long long) hits,
                (unsigned long long) ra_reads, (unsigned long long) ra_bytes, (unsigned long long) spills,
                (unsigned long long) victims_hash);
    return 0;
}
