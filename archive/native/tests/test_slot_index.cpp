// SPDX-License-Identifier: MIT
// The staging-slot index must make admission O(1)-ish and keep the invariants
// the expert stream relies on: best-fit free selection, LRU order, per-layer
// order, pinned slots excluded from both, and bounded work per selection.
#include "ps5_native/slot_index.hpp"
#include "ps5_native/replay.hpp"

#include <cstdio>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace ps5_native;
void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }

void best_fit_free_selection() {
    SlotIndex index;
    // Three size classes; 2 slots of each.
    index.configure({100, 100, 200, 200, 400, 400}, 3);
    check(index.slots() == 6, "slot count differs");
    check(index.classes().size() == 3, "class count differs");
    check(index.class_for(50) == 0, "a small payload did not take the smallest class");
    check(index.class_for(100) == 0, "a payload equal to a class did not take it");
    check(index.class_for(101) == 1, "a payload above a class did not move up");
    check(index.class_for(400) == 2, "the largest class was not found");
    check(index.class_for(401) == SlotIndex::npos, "an oversized payload found a class");
    // Best fit: a 150-byte demand takes the 200 class, not the 400 class.
    const size_t slot = index.take(150);
    check(slot != SlotIndex::npos, "no slot was taken");
    check(slot == 3 || slot == 2, "best fit did not take a 200-byte slot");
    check(!index.is_free(slot), "a taken slot is still free");
    // Exhaust the 200 class, then the same demand moves to 400.
    (void)index.take(150);
    const size_t spill = index.take(150);
    check(spill == 4 || spill == 5, "the demand did not spill into the next class");
    index.validate();
    // Work is bounded by the class count plus one, not by the slot count.
    index.reset_steps();
    (void)index.take(150);
    check(index.selection_steps() <= 8, "free selection scanned more than the classes");
    index.validate();
}

void lru_order_and_pinning() {
    SlotIndex index;
    index.configure({100, 100, 100, 100}, 2);
    for (size_t slot = 0; slot < 4; ++slot) {
        const size_t taken = index.take(50);
        // The lowest free slot is handed out first, matching the pre-index order.
        check(taken == slot, "free slots were not handed out in a deterministic order");
        index.add_resident(taken, uint32_t(slot % 2));
    }
    check(index.resident_count() == 4, "resident count differs");
    // Slots were taken 0, 1, 2, 3 and linked at the tail, so the LRU order is
    // [0, 1, 2, 3]: the victim is the oldest, slot 0.
    check(index.victim(false, 0, 50) == 0, "the LRU victim is not the oldest slot");
    // Pinning removes a slot from both lists.
    index.pin(0);
    check(index.victim(false, 0, 50) == 1, "a pinned slot was offered as a victim");
    check(index.victim(true, 1, 50) == 1, "the per-layer victim ignored the pin");
    index.unpin(0, 0);
    // Order is now [1, 2, 3, 0]: the unpinned slot moved to the tail.
    check(index.victim(false, 0, 50) == 1, "an unpinned slot did not go to the LRU tail");
    index.validate();
    // Eviction forgets the slot and frees its class list slot only through the
    // in-flight state.
    index.evict(1);
    check(!index.resident(1), "an evicted slot is still resident");
    // Order is [2, 3, 0] after evicting slot 1.
    check(index.victim(false, 0, 50) == 2, "the LRU head was not the next oldest after an eviction");
    index.give_free(1);
    check(index.is_free(1), "an evicted slot did not become free");
    index.validate();
    // A payload smaller than a class is never satisfied by a slot of that same
    // class when a larger one is needed: size is part of the victim test.
    check(index.victim(false, 0, 101) == SlotIndex::npos, "a victim smaller than the demand was offered");
}

void per_layer_order() {
    SlotIndex index;
    // 4 layers, 2 slots each so each layer can hold two entries.
    index.configure({100, 100, 100, 100, 100, 100, 100, 100}, 4);
    std::vector<size_t> slots;
    for (uint32_t layer = 0; layer < 4; ++layer)
        for (int n = 0; n < 2; ++n) {
            const size_t slot = index.take(50);
            check(slot != SlotIndex::npos, "a slot was not free");
            index.add_resident(slot, layer);
            slots.push_back(slot);
        }
    index.validate();
    // Layer 0's oldest is its first entry; layer 3's is its first entry.
    check(index.victim(true, 0, 50) == slots[0], "layer 0's victim is not its oldest entry");
    check(index.victim(true, 3, 50) == slots[6], "layer 3's victim is not its oldest entry");
    // Layer 1 evicting does not disturb layer 0's list.
    index.evict(slots[2]);
    index.validate();
    check(index.victim(true, 0, 50) == slots[0], "another layer's eviction changed layer 0");
    check(index.victim(true, 1, 50) == slots[3], "layer 1's remaining entry is not its victim");
    index.validate();
}

// The whole point: selection work must not grow with the number of slots. A
// scan-based implementation would examine every slot, so this compares a small
// and a large arena at the same pressure.
void work_does_not_scale_with_slots() {
    auto pressure = [](size_t slots) {
        SlotIndex index;
        std::vector<size_t> capacities(slots, 1000);
        index.configure(capacities, slots / 4 ? slots / 4 : 1);
        // Fill the arena, then present demands that must evict.
        for (size_t i = 0; i < slots; ++i) {
            const size_t slot = index.take(500);
            check(slot != SlotIndex::npos, "the arena filled early");
            index.add_resident(slot, uint32_t(i % (slots / 4 ? slots / 4 : 1)));
        }
        index.reset_steps();
        for (int i = 0; i < 20; ++i) {
            const size_t victim = index.victim(false, 0, 500);
            check(victim != SlotIndex::npos, "no victim in a full arena");
            index.evict(victim);
            (void)index.take(500);
            index.add_resident(victim, 0);
        }
        return index.selection_steps();
    };
    const uint64_t small = pressure(64);
    const uint64_t large = pressure(2048);
    std::printf("selection_steps_64=%llu selection_steps_2048=%llu\n",
                (unsigned long long)small, (unsigned long long)large);
    // A linear scan would be ~32x more work at 2048 slots. Allow a small margin
    // for the per-layer walk, but not linear growth.
    check(large < small * 3 + 40, "selection work grows with the slot count");
}

void validation_catches_corruption() {
    SlotIndex index;
    index.configure({100, 100}, 2);
    const size_t slot = index.take(50);
    index.add_resident(slot, 0);
    index.validate();
    // A slot cannot be resident twice, pinned twice, or evicted while pinned.
    bool threw = false;
    try { index.add_resident(slot, 0); } catch (const std::runtime_error&) { threw = true; }
    check(threw, "a double-resident slot was accepted");
    index.pin(slot);
    threw = false;
    try { index.evict(slot); } catch (const std::runtime_error&) { threw = true; }
    check(threw, "a pinned slot was evicted");
    threw = false;
    try { index.pin(slot); } catch (const std::runtime_error&) { threw = true; }
    check(threw, "a double pin was accepted");
    index.unpin(slot, 0);
    threw = false;
    try { index.unpin(slot, 0); } catch (const std::runtime_error&) { threw = true; }
    check(threw, "an unpin of an unpinned slot was accepted");
    // clear() returns the arena to all-free and keeps the classes.
    index.clear();
    check(index.free_count() == 2 && index.resident_count() == 0, "clear did not free every slot");
    index.validate();
}
} // namespace

int main() {
    try {
        best_fit_free_selection();
        lru_order_and_pinning();
        per_layer_order();
        work_does_not_scale_with_slots();
        validation_catches_corruption();
        std::puts("{\"schema\":\"strata-native-slot-index-check-v1\",\"status\":\"ok\","
                  "\"best_fit\":true,\"lru_order\":true,\"per_layer_order\":true,"
                  "\"selection_bounded\":true,\"validation\":true,"
                  "\"ps5_gpu_tested\":false,\"inference_available\":false}");
        return 0;
    } catch (const std::exception& error) {
        std::printf("{\"schema\":\"strata-native-slot-index-check-v1\",\"status\":\"error\",\"error\":%s}\n",
                    ps5_native::json_string(error.what()).c_str());
        return 1;
    }
}
