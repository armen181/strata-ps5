// SPDX-License-Identifier: MIT
// Host microbenchmark: the cost of ONE cache-admission decision, old path
// versus the slot index.
//
// This is a mechanism measurement on this workstation. It is not a console
// number and not a tokens/second claim. What it establishes is the shape of the
// cost: the old path scanned every staging slot to find a free one and iterated
// the whole resident map to find the LRU victim, so the per-decision cost grew
// with the cache; the index answers both from a list head.
//
// Build: c++ -O2 -std=c++17 -Ips5-native/include this.cpp ps5-native/src/slot_index.cpp
// Run:   prints one JSON object.
#include "ps5_native/slot_index.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <map>
#include <vector>

namespace {

struct Demand {
    uint32_t layer;
    uint64_t key;
};

// The pattern the model actually produces: 512 experts per layer, 10 selected
// per token, 48 layers walked in order, so a key repeats only after a full
// layer cycle.
std::vector<Demand> pattern(size_t tokens) {
    std::vector<Demand> out;
    out.reserve(tokens * 48 * 10);
    for (size_t t = 0; t < tokens; ++t)
        for (uint32_t layer = 0; layer < 48; ++layer)
            for (uint32_t rank = 0; rank < 10; ++rank) {
                const uint32_t expert = uint32_t((t * 37 + layer * 11 + rank * 101) % 512);
                out.push_back({layer, (uint64_t(layer) << 32) | expert});
            }
    return out;
}

struct Result { double ns_per_decision; size_t entries; };

// The pre-index admission path: linear scan for a free slot, linear scan over
// the resident map for the LRU victim, `std::map` for lookups.
class ScanCache {
public:
    explicit ScanCache(size_t slots) : slots_(slots), busy_(slots, false), cached_(slots, false),
                                       last_(slots, 0) {}
    void admit(const Demand& d) {
        const auto hit = cache_.find(d.key);
        if (hit != cache_.end()) {
            if (busy_[hit->second]) return;
            busy_[hit->second] = true;
            last_[hit->second] = ++clock_;
            (void)d;
            busy_[hit->second] = false;   // the lease is released at once here
            return;
        }
        size_t free_slot = SIZE_MAX;
        for (size_t i = 0; i < slots_; ++i)
            if (!busy_[i] && !cached_[i]) { free_slot = i; break; }
        size_t victim = SIZE_MAX;
        if (free_slot == SIZE_MAX) {
            uint64_t oldest = UINT64_MAX;
            for (const auto& entry : cache_) {
                const size_t slot = entry.second;
                if (busy_[slot]) continue;
                if (last_[slot] < oldest) { oldest = last_[slot]; victim = slot; }
            }
        }
        const size_t slot = free_slot != SIZE_MAX ? free_slot : victim;
        if (slot == SIZE_MAX) return;
        if (victim != SIZE_MAX) evict_slot(victim, d);
        cache_[d.key] = slot;
        cached_[slot] = true;
        busy_[slot] = false;
        last_[slot] = ++clock_;
    }
    size_t entries() const { return cache_.size(); }
private:
    void evict_slot(size_t victim, const Demand& d) {
        auto it = cache_.begin();
        while (it != cache_.end()) {
            if (it->second == victim) { it = cache_.erase(it); break; }
            ++it;
        }
        cached_[victim] = false;
        (void)d;
    }
    size_t slots_;
    std::vector<bool> busy_, cached_;
    std::vector<uint64_t> last_;
    std::map<uint64_t, size_t> cache_;
    uint64_t clock_ = 0;
};

Result run_scan(const std::vector<Demand>& demands, size_t slots) {
    ScanCache cache(slots);
    const auto started = std::chrono::steady_clock::now();
    for (const auto& d : demands) cache.admit(d);
    const auto elapsed = std::chrono::steady_clock::now() - started;
    return {std::chrono::duration<double, std::nano>(elapsed).count() / double(demands.size()),
            cache.entries()};
}

Result run_index(const std::vector<Demand>& demands, size_t slots) {
    ps5_native::SlotIndex index;
    std::vector<size_t> capacities(slots, 1441792);   // one expert image at the real size
    index.configure(capacities, 48);
    std::map<uint64_t, size_t> resident;
    const auto started = std::chrono::steady_clock::now();
    for (const auto& d : demands) {
        const size_t payload = 1441792;
        const auto hit = resident.find(d.key);
        if (hit != resident.end()) {
            if (!index.evictable(hit->second)) continue;
            index.pin(hit->second);
            index.unpin(hit->second, d.layer);
            continue;
        }
        size_t slot = index.take(payload);
        if (slot == ps5_native::SlotIndex::npos) {
            const size_t victim = index.victim(false, 0, payload);
            if (victim == ps5_native::SlotIndex::npos) continue;
            // Evict the resident key that names this slot.
            for (auto it = resident.begin(); it != resident.end(); ++it)
                if (it->second == victim) { resident.erase(it); break; }
            index.evict(victim);
            index.add_resident(victim, d.layer);
            resident[d.key] = victim;
            continue;
        }
        index.add_resident(slot, d.layer);
        resident[d.key] = slot;
    }
    const auto elapsed = std::chrono::steady_clock::now() - started;
    return {std::chrono::duration<double, std::nano>(elapsed).count() / double(demands.size()),
            resident.size()};
}

} // namespace

int main() {
    // A 4 GiB tier of 1.44 MB expert images, which is what the console runs.
    const size_t slots = (size_t(4) << 30) / 1441792;
    const auto demands = pattern(6);   // six tokens: a warm cache with real pressure
    const Result scan = run_scan(demands, slots);
    const Result index = run_index(demands, slots);
    std::printf("{\"schema\":\"strata-native-slot-selection-bench-v1\","
                "\"scope\":\"host microbenchmark of one admission decision; not a console t/s result\","
                "\"slots\":%zu,\"demands\":%zu,\"entries_scan\":%zu,\"entries_index\":%zu,"
                "\"scan_ns_per_decision\":%.1f,\"index_ns_per_decision\":%.1f,\"ratio\":%.1f}\n",
                slots, demands.size(), scan.entries, index.entries,
                scan.ns_per_decision, index.ns_per_decision,
                scan.ns_per_decision / index.ns_per_decision);
    return 0;
}
