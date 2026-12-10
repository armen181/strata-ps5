// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ps5_native {

// O(1) selection index for the expert staging arena.
//
// The previous admission path scanned every slot to find a free one and scanned
// the whole cache map to find an LRU victim, once per miss *and* once per
// prediction. With ~2,800 resident entries and ~480 demands per token that is
// the largest single CPU cost inside MoE (the handover measured 26.8 ms per
// token in `moe.cpu_s`).
//
// This index keeps three things that make selection constant-time:
//
//   * a free list per size class, so "smallest class that can hold this
//     payload" is a short scan over classes (2-3 in practice), not over slots;
//   * an LRU list of resident, unpinned slots, so the global victim is the head;
//   * one LRU list per layer, so the partitioned policy's victim is that
//     layer's head. A guard protects a layer's hold.
//
// `selection_steps()` counts the comparisons a selection actually performed, so
// a test can assert the work stays bounded instead of trusting a comment.
class SlotIndex {
public:
    // `capacities[slot]` is the byte capacity that slot was allocated for.
    // `layer_count` sizes the per-layer lists (0 disables them).
    void configure(std::vector<size_t> capacities, size_t layer_count);
    void clear();
    size_t slots() const { return capacities_.size(); }

    // Distinct capacities, ascending. The index for a payload is the first class
    // that can hold it.
    const std::vector<size_t>& classes() const { return classes_; }
    size_t class_for(size_t payload) const;

    // Free slots.
    size_t take(size_t payload);     // smallest free class >= payload, or npos
    void give_free(size_t slot);     // slot is no longer in flight or resident
    bool is_free(size_t slot) const;

    // Resident (cached) slots. A resident slot may be pinned while leased.
    void add_resident(size_t slot, uint32_t layer);   // link at the tail
    void pin(size_t slot);                            // unlink while leased
    // Relink at the tail. `layer` re-establishes the per-layer list entry; pass
    // the layer the slot holds, or UINT32_MAX to reuse the remembered one.
    void unpin(size_t slot, uint32_t layer);
    void evict(size_t slot);                          // unlink and forget
    bool resident(size_t slot) const;
    // Resident and not pinned: a cache hit may use it and an eviction may take
    // it. This is the "usable" predicate the stream asks about.
    bool pinned(size_t slot) const { return slot < state_.size() && pinned_[slot] != 0; }
    // Leased to a caller: either a cache hit that is pinned, or a demand whose
    // read is still in flight.
    bool busy(size_t slot) const { return pinned(slot) || in_flight(slot); }
    bool in_flight(size_t slot) const { return slot < state_.size() && state_[slot] == 1; }
    bool evictable(size_t slot) const { return resident(slot) && !pinned(slot); }

    // Oldest resident, unpinned slot that can hold `payload`. `layer` is used
    // only when `partitioned` is true. Returns npos when there is none.
    size_t victim(bool partitioned, uint32_t layer, size_t payload) const;

    // Work counters, for tests and receipts.
    uint64_t selection_steps() const { return steps_; }
    void reset_steps() { steps_ = 0; }
    size_t resident_count() const { return resident_count_; }
    size_t free_count() const { return free_count_; }

    // Structural invariant: every slot is in exactly one of free, in-flight
    // (neither), or resident; every list link is consistent both ways; the
    // per-layer lists partition the resident slots. Throws on violation.
    void validate() const;

    static constexpr size_t npos = static_cast<size_t>(-1);

private:
    // Doubly linked list of slot indices. -1 is the end sentinel.
    struct List {
        int head = -1, tail = -1;
    };
    void link_tail(List& list, size_t slot);
    void unlink(List& list, size_t slot);
    void link_layer(uint32_t layer, size_t slot);
    void unlink_layer(size_t slot);

    std::vector<size_t> capacities_;
    std::vector<size_t> classes_;                     // ascending, unique
    std::vector<std::vector<size_t>> free_by_class_;  // per class
    std::vector<int> class_of_slot_;
    std::vector<int> prev_, next_;                    // global LRU links
    std::vector<int> layer_prev_, layer_next_;
    List lru_;
    std::vector<List> layers_;
    std::vector<uint8_t> state_;   // 0 free, 1 in flight, 2 resident
    std::vector<uint8_t> pinned_;
    std::vector<uint32_t> slot_layer_;
    size_t resident_count_ = 0;
    size_t free_count_ = 0;
    mutable uint64_t steps_ = 0;
};

} // namespace ps5_native
