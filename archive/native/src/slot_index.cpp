// SPDX-License-Identifier: MIT
#include "ps5_native/slot_index.hpp"

#include <algorithm>
#include <stdexcept>

namespace ps5_native {
namespace {
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
} // namespace

void SlotIndex::configure(std::vector<size_t> capacities, size_t layer_count) {
    require(!capacities.empty(), "slot index needs at least one slot");
    capacities_ = std::move(capacities);
    classes_ = capacities_;
    std::sort(classes_.begin(), classes_.end());
    classes_.erase(std::unique(classes_.begin(), classes_.end()), classes_.end());
    free_by_class_.assign(classes_.size(), {});
    class_of_slot_.resize(capacities_.size());
    for (size_t slot = 0; slot < capacities_.size(); ++slot) {
        const auto it = std::lower_bound(classes_.begin(), classes_.end(), capacities_[slot]);
        require(it != classes_.end() && *it == capacities_[slot], "slot capacity is not a class");
        class_of_slot_[slot] = int(it - classes_.begin());
    }
    prev_.assign(capacities_.size(), -1);
    next_.assign(capacities_.size(), -1);
    layer_prev_.assign(capacities_.size(), -1);
    layer_next_.assign(capacities_.size(), -1);
    state_.assign(capacities_.size(), 0);
    pinned_.assign(capacities_.size(), 0);
    slot_layer_.assign(capacities_.size(), UINT32_MAX);
    layers_.assign(layer_count, {});
    lru_ = {};
    free_count_ = 0;
    resident_count_ = 0;
    steps_ = 0;
    // Every slot starts free. Each class list is filled in descending slot
    // order so `take()` (which pops the back) hands out the lowest free slot
    // first. That keeps the pre-index admission order, which existing tests and
    // receipts depend on.
    for (size_t slot = capacities_.size(); slot-- > 0;) {
        free_by_class_[size_t(class_of_slot_[slot])].push_back(slot);
        ++free_count_;
    }
}

void SlotIndex::clear() {
    prev_.assign(capacities_.size(), -1);
    next_.assign(capacities_.size(), -1);
    layer_prev_.assign(capacities_.size(), -1);
    layer_next_.assign(capacities_.size(), -1);
    state_.assign(capacities_.size(), 0);
    pinned_.assign(capacities_.size(), 0);
    std::fill(slot_layer_.begin(), slot_layer_.end(), UINT32_MAX);
    for (auto& list : free_by_class_) list.clear();
    for (auto& list : layers_) list = {};
    lru_ = {};
    free_count_ = 0;
    resident_count_ = 0;
    steps_ = 0;
    for (size_t slot = capacities_.size(); slot-- > 0;) {
        free_by_class_[size_t(class_of_slot_[slot])].push_back(slot);
        ++free_count_;
    }
}

size_t SlotIndex::class_for(size_t payload) const {
    for (size_t c = 0; c < classes_.size(); ++c) {
        ++steps_;
        if (classes_[c] >= payload) return c;
    }
    return npos;
}

void SlotIndex::link_tail(List& list, size_t slot) {
    prev_[slot] = list.tail;
    next_[slot] = -1;
    if (list.tail < 0) list.head = int(slot);
    else next_[size_t(list.tail)] = int(slot);
    list.tail = int(slot);
}

void SlotIndex::unlink(List& list, size_t slot) {
    const int p = prev_[slot], n = next_[slot];
    if (p < 0) list.head = n;
    else next_[size_t(p)] = n;
    if (n < 0) list.tail = p;
    else prev_[size_t(n)] = p;
    prev_[slot] = next_[slot] = -1;
}

void SlotIndex::link_layer(uint32_t layer, size_t slot) {
    require(layer < layers_.size(), "slot layer outside the index");
    slot_layer_[slot] = layer;
    List& list = layers_[layer];
    layer_prev_[slot] = list.tail;
    layer_next_[slot] = -1;
    if (list.tail < 0) list.head = int(slot);
    else layer_next_[size_t(list.tail)] = int(slot);
    list.tail = int(slot);
}

void SlotIndex::unlink_layer(size_t slot) {
    const uint32_t layer = slot_layer_[slot];
    if (layer >= layers_.size()) return;
    List& list = layers_[layer];
    const int p = layer_prev_[slot], n = layer_next_[slot];
    if (p < 0) list.head = n;
    else layer_next_[size_t(p)] = n;
    if (n < 0) list.tail = p;
    else layer_prev_[size_t(n)] = p;
    layer_prev_[slot] = layer_next_[slot] = -1;
    slot_layer_[slot] = UINT32_MAX;
}

size_t SlotIndex::take(size_t payload) {
    const size_t first = class_for(payload);
    if (first == npos) return npos;
    for (size_t c = first; c < classes_.size(); ++c) {
        ++steps_;
        auto& list = free_by_class_[c];
        if (list.empty()) continue;
        const size_t slot = list.back();
        list.pop_back();
        state_[slot] = 1;   // in flight
        --free_count_;
        return slot;
    }
    return npos;
}

void SlotIndex::give_free(size_t slot) {
    require(slot < state_.size(), "free of an unknown slot");
    if (state_[slot] != 1) return;   // already free, or resident (never silently)
    state_[slot] = 0;
    free_by_class_[size_t(class_of_slot_[slot])].push_back(slot);
    ++free_count_;
}

bool SlotIndex::is_free(size_t slot) const { return slot < state_.size() && state_[slot] == 0; }
bool SlotIndex::resident(size_t slot) const { return slot < state_.size() && state_[slot] == 2; }

void SlotIndex::add_resident(size_t slot, uint32_t layer) {
    require(slot < state_.size(), "resident of an unknown slot");
    require(state_[slot] != 2, "slot is already resident");
    // A slot taken with take() is in flight and is not in any free list; a slot
    // that was already free must leave its class list first.
    if (state_[slot] == 0) {
        auto& list = free_by_class_[size_t(class_of_slot_[slot])];
        const auto it = std::find(list.begin(), list.end(), slot);
        if (it != list.end()) list.erase(it);
        --free_count_;
    }
    state_[slot] = 2;
    pinned_[slot] = 0;
    ++resident_count_;
    link_tail(lru_, slot);
    if (layer < layers_.size()) link_layer(layer, slot);
}

void SlotIndex::pin(size_t slot) {
    require(slot < state_.size() && state_[slot] == 2, "pin of a non-resident slot");
    require(!pinned_[slot], "slot is already pinned");
    pinned_[slot] = 1;
    unlink(lru_, slot);
    unlink_layer(slot);
}

void SlotIndex::unpin(size_t slot, uint32_t layer) {
    require(slot < state_.size() && state_[slot] == 2, "unpin of a non-resident slot");
    require(pinned_[slot], "slot is not pinned");
    pinned_[slot] = 0;
    link_tail(lru_, slot);
    if (layer < layers_.size()) link_layer(layer, slot);
    else if (slot_layer_[slot] < layers_.size()) link_layer(slot_layer_[slot], slot);
}

void SlotIndex::evict(size_t slot) {
    require(slot < state_.size() && state_[slot] == 2, "evict of a non-resident slot");
    require(!pinned_[slot], "evict of a pinned slot");
    unlink(lru_, slot);
    unlink_layer(slot);
    state_[slot] = 1;   // the new occupant is about to be written
    --resident_count_;
}

size_t SlotIndex::victim(bool partitioned, uint32_t layer, size_t payload) const {
    if (partitioned) {
        if (layer >= layers_.size()) return npos;
        const List& list = layers_[layer];
        int at = list.head;
        while (at >= 0) {
            ++steps_;
            const size_t slot = size_t(at);
            if (capacities_[slot] >= payload) return slot;
            at = layer_next_[slot];
        }
        return npos;
    }
    int at = lru_.head;
    while (at >= 0) {
        ++steps_;
        const size_t slot = size_t(at);
        if (capacities_[slot] >= payload) return slot;
        at = next_[slot];
    }
    return npos;
}

void SlotIndex::validate() const {
    size_t free_total = 0;
    for (size_t c = 0; c < free_by_class_.size(); ++c) {
        for (size_t slot : free_by_class_[c]) {
            require(slot < state_.size(), "free list holds an unknown slot");
            require(state_[slot] == 0, "free list holds a non-free slot");
            require(class_of_slot_[slot] == int(c), "free list class differs from the slot's class");
            ++free_total;
        }
    }
    require(free_total == free_count_, "free list count differs from free_count");
    size_t lru_total = 0;
    int prev = -1, at = lru_.head;
    while (at >= 0) {
        const size_t slot = size_t(at);
        require(slot < state_.size(), "LRU list holds an unknown slot");
        require(state_[slot] == 2, "LRU list holds a non-resident slot");
        require(!pinned_[slot], "LRU list holds a pinned slot");
        require(prev_[slot] == prev, "LRU backward link is inconsistent");
        prev = at;
        at = next_[slot];
        ++lru_total;
        require(lru_total <= state_.size(), "LRU list is cyclic");
    }
    require(prev == lru_.tail, "LRU tail link is inconsistent");
    size_t resident_total = 0, pinned_total = 0, per_layer_total = 0;
    for (size_t slot = 0; slot < state_.size(); ++slot) {
        if (state_[slot] != 2) {
            require(pinned_[slot] == 0, "a non-resident slot is pinned");
            continue;
        }
        ++resident_total;
        if (pinned_[slot]) { ++pinned_total; require(slot_layer_[slot] == UINT32_MAX, "a pinned slot is in a layer list"); continue; }
        size_t seen = 0;
        for (int s = lru_.head; s >= 0; s = next_[size_t(s)]) if (size_t(s) == slot) ++seen;
        require(seen == 1, "an unpinned resident slot is not in the LRU list");
        if (slot_layer_[slot] < layers_.size()) {
            ++per_layer_total;
            seen = 0;
            const List& list = layers_[slot_layer_[slot]];
            for (int s = list.head; s >= 0; s = layer_next_[size_t(s)]) if (size_t(s) == slot) ++seen;
            require(seen == 1, "an unpinned resident slot is not in its layer list");
        }
    }
    require(resident_total == resident_count_, "resident count differs from the slot states");
    require(lru_total + pinned_total == resident_count_,
            "resident slots are not partitioned into pinned and LRU");
    for (size_t layer = 0; layer < layers_.size(); ++layer) {
        const List& list = layers_[layer];
        int back = -1, at2 = list.head;
        size_t count = 0;
        while (at2 >= 0) {
            const size_t slot = size_t(at2);
            require(slot < state_.size() && state_[slot] == 2, "a layer list holds a non-resident slot");
            require(slot_layer_[slot] == layer, "a layer list holds a slot of another layer");
            require(layer_prev_[slot] == back, "a layer list backward link is inconsistent");
            back = at2;
            at2 = layer_next_[slot];
            ++count;
            require(count <= state_.size(), "a layer list is cyclic");
        }
        require(back == list.tail, "a layer list tail link is inconsistent");
    }
    (void)per_layer_total;
}

} // namespace ps5_native
