// Experimental bounded demand-cache ownership. No GPU calls; caller serializes
// access and starts an epoch only after the preceding GPU window has completed.
#pragma once
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata::core::detail {
class DemandSlots {
public:
    static constexpr size_t none = std::numeric_limits<size_t>::max();
    struct Slot {
        uint64_t offset, capacity, last = 0, epoch = 0;
        size_t owner;
        bool ready = true;
    };
    bool init(const std::vector<uint64_t>& offsets, const std::vector<uint64_t>& sizes,
              uint64_t arena_bytes) {
        slots_.clear(); index_.assign(offsets.size(), none); epoch_ = clock_ = 0;
        counts_.clear(); seen_.clear(); priority_.clear(); policy_event_=-1; prepared_event_=-2;
        if (offsets.size() != sizes.size()) return false;
        for (size_t i = 0; i < offsets.size(); ++i) {
            if (offsets[i] == UINT64_MAX) continue;
            if (!sizes[i] || offsets[i] > arena_bytes || sizes[i] > arena_bytes - offsets[i]) return false;
            index_[i] = slots_.size();
            slots_.push_back({offsets[i], sizes[i], 0, 0, i, true});
        }
        // Reject overlapping physical slots, including an invalid starting plan.
        auto sorted = slots_;
        std::sort(sorted.begin(), sorted.end(), [](const Slot& a, const Slot& b) { return a.offset < b.offset; });
        for (size_t i = 1; i < sorted.size(); ++i)
            if (sorted[i - 1].offset + sorted[i - 1].capacity > sorted[i].offset) return false;
        return !slots_.empty();
    }
    // Caller owns both regions and proves all device consumers quiescent.
    // Offsets are logical; the source resolves each region's distinct alias.
    bool append_empty_region(uint64_t start, const std::vector<uint64_t>& capacities) {
        if (capacities.empty() || index_.empty()) return false;
        uint64_t end=start;
        for (uint64_t n:capacities) { if (!n || n>UINT64_MAX-end) return false; end+=n; }
        for (const auto& s:slots_)
            if (s.offset<end && start<s.offset+s.capacity) return false;
        uint64_t at=start;
        for (uint64_t n:capacities) { slots_.push_back({at,n,0,0,none,true});at+=n; }
        if (!counts_.empty()) priority_.resize(slots_.size(),0);
        prepared_event_=-2;
        return true;
    }
    bool drop_tail_slots(size_t keep) {
        if (keep>slots_.size()) return false;
        for (size_t q=keep;q<slots_.size();++q) {
            const auto& s=slots_[q];
            if (!s.ready || (s.owner!=none && (s.owner>=index_.size() || index_[s.owner]!=q))) return false;
        }
        for (size_t q=keep;q<slots_.size();++q)
            if (slots_[q].owner!=none) index_[slots_[q].owner]=none;
        slots_.resize(keep);
        if (!counts_.empty()) priority_.resize(keep);
        prepared_event_=-2;
        return true;
    }
    void begin_window() { ++epoch_; }
    // Opt-in 48-layer PS5 policy. Frequency is updated only by actual demand;
    // predictions do not increase it. GPU ownership remains the epoch rule.
    void enable_cycle_frequency() {
        counts_.assign(index_.size(),0); seen_.assign(index_.size(),-1);
        policy_event_=-1; prepared_event_=-2; priority_.assign(slots_.size(),0);
    }
    void observe(size_t key, int64_t layer) {
        if (counts_.empty() || key>=counts_.size()) return;
        policy_event_=((int64_t)epoch_-1)*48+layer;
        ++counts_[key]; seen_[key]=policy_event_; prepared_event_=-2;
    }
    bool init_empty(size_t keys, size_t count, uint64_t stride) {
        if (!keys || !count || !stride || count > UINT64_MAX / stride) return false;
        index_.assign(keys, none); slots_.clear(); epoch_ = clock_ = 0;
        for (size_t q=0;q<count;++q) slots_.push_back({q*stride,stride,0,0,none,true});
        return true;
    }
    void discard(size_t key) {
        if (key >= index_.size() || index_[key] == none) return;
        auto& s = slots_[index_[key]];
        s.owner = none; s.last = s.epoch = 0; s.ready = true;
        index_[key] = none;
    }
    bool contains(size_t key) const {
        return key < index_.size() && index_[key] != none && slots_[index_[key]].ready;
    }
    size_t find(size_t key) {
        if (key >= index_.size()) return none;
        const size_t q = index_[key];
        if (q == none || !slots_[q].ready) return none;
        slots_[q].epoch = epoch_; slots_[q].last = ++clock_;
        return q;
    }
    // Reserve removes the old owner immediately. The new owner is invisible
    // until publish(true), and every pointer returned in this epoch is protected.
    size_t reserve(size_t key, uint64_t bytes, size_t* evicted = nullptr) {
        if (key >= index_.size() || !bytes || index_[key] != none) return none;
        // Scores depend on observed demand and layer position, which are fixed
        // throughout this layer's reservations. Compute once, then scan contiguous
        // slot priorities. A new reservation updates its one priority below.
        if (!counts_.empty() && prepared_event_!=policy_event_) {
            for (size_t q=0;q<slots_.size();++q) priority_[q]=score(slots_[q].owner);
            prepared_event_=policy_event_;
        }
        size_t best = none;
        for (size_t q = 0; q < slots_.size(); ++q) {
            const Slot& s = slots_[q];
            if (!s.ready || s.epoch == epoch_ || s.capacity < bytes) continue;
            // Empty larger extension slots must not be consumed ahead of
            // occupied smaller slots: layer 47 needs the largest capacity.
            static const bool extra_fit=[] {
                const char* v=std::getenv("STRATA_PS5_DECODE_HOT_MIB");return v && std::strtoull(v,nullptr,10)>0;
            }();
            if (extra_fit && best!=none && s.capacity!=slots_[best].capacity) {
                if (s.capacity<slots_[best].capacity) best=q;
                continue;
            }
            if (best == none || (s.owner == none && slots_[best].owner != none) ||
                ((s.owner == none) == (slots_[best].owner == none) &&
                 prefer(s,slots_[best],q,best))) best = q;
        }
        if (best == none) return none;
        Slot& s = slots_[best];
        if (evicted) *evicted = s.owner;
        if (s.owner != none) index_[s.owner] = none;
        s.owner = key; s.ready = false; s.epoch = epoch_; s.last = ++clock_;
        index_[key] = best;
        if (!counts_.empty()) priority_[best]=score(key);
        return best;
    }
    void publish(size_t q, bool ok) {
        Slot& s = slots_.at(q);
        s.ready = true;
        if (!ok) { index_[s.owner] = none; s.owner = none; }
    }
    const Slot& slot(size_t q) const { return slots_.at(q); }
    size_t size() const { return slots_.size(); }
private:
    double score(size_t owner) const {
        if (owner==none) return 0;
        const uint64_t age=(uint64_t)std::max<int64_t>(1,(policy_event_-seen_[owner]+47)/48);
        return (double)counts_[owner]/(double)age;
    }
    bool prefer(const Slot& a, const Slot& b, size_t qa, size_t qb) const {
        // Preserve wider slots for larger native blobs. Ownership, epoch
        // protection, and publication rules are unchanged. Explicit opt-in.
        static const bool bestfit = [] {
            const char* v = std::getenv("STRATA_PS5_DEMAND_BESTFIT");
            return v && std::strcmp(v, "1") == 0;
        }();
        if (bestfit && a.capacity != b.capacity) return a.capacity < b.capacity;
        if (!counts_.empty() && a.owner!=none && b.owner!=none && priority_[qa]!=priority_[qb])
            return priority_[qa]<priority_[qb];
        return a.last<b.last || (a.last==b.last && a.capacity<b.capacity);
    }
    std::vector<double> priority_;
    int64_t prepared_event_=-2;
    std::vector<uint64_t> counts_;
    std::vector<int64_t> seen_;
    int64_t policy_event_=-1;
    std::vector<Slot> slots_;
    std::vector<size_t> index_;
    uint64_t epoch_ = 0, clock_ = 0;
};
}  // namespace strata::core::detail
