// SPDX-License-Identifier: MIT
#pragma once
#include "ps5_native/profile.hpp"
#include "ps5_native/replay.hpp"
#include <array>
#include <future>
#include <string>

namespace strata { class GgufModel; }
namespace ps5_native {
// Role order is gate, up, down. All source offsets are absolute file offsets.
struct ExpertSpan {
    size_t shard = 0;
    uint64_t offset = 0;
    size_t bytes = 0;
    uint32_t type = 0, columns = 0, rows = 0, row_bytes = 0;
    // Bytes from one expert's role to the next expert's copy of the same role.
    // Zero means "this role's own size", which is the layout every trunk layer
    // uses. A fused tensor needs a larger stride: the MTP block stores gate and
    // up interleaved in one `gate_up_proj` tensor, so the gate of expert e is
    // 2 * gate_bytes after the gate of expert e - 1.
    size_t stride = 0;
    size_t expert_stride() const { return stride ? stride : bytes; }
};
struct ExpertLayer {
    uint32_t experts = 0;
    std::array<ExpertSpan, 3> roles{};
};
// Uses Strata's existing reader; no tensor pointers/mappings are retained.
// Requires complete files and matching qwen4exp metadata and expert shapes.
std::vector<ExpertLayer> expert_layers(const strata::GgufModel&);
ExpertSpan dense_matrix_span(const strata::GgufModel&, const std::string& name);
size_t expert_stage_bytes(const ExpertLayer&);

// May alias a mapped compute buffer. owner must keep data alive. Slots must be
// disjoint and must not be accessed by another consumer while leased/in flight.
struct StageMemory {
    std::shared_ptr<void> owner;
    void* data = nullptr;
    size_t bytes = 0;
};
struct ExpertStreamState;
class ExpertLease {
public:
    ExpertLease() = default;
    ~ExpertLease();
    ExpertLease(ExpertLease&&) noexcept;
    ExpertLease& operator=(ExpertLease&&) noexcept;
    ExpertLease(const ExpertLease&) = delete;
    ExpertLease& operator=(const ExpertLease&) = delete;
    explicit operator bool() const { return bool(state_); }
    const void* data() const;
    size_t bytes() const;
    size_t slot() const;
    uint32_t layer() const { return layer_; }
    uint32_t expert() const { return expert_; }
    const ExpertSpan& role(size_t index) const;
    size_t role_offset(size_t index) const;
private:
    std::shared_ptr<ExpertStreamState> state_;
    size_t slot_ = 0;
    uint32_t layer_ = 0, expert_ = 0;
    ExpertLease(std::shared_ptr<ExpertStreamState>, size_t, uint32_t, uint32_t);
    void release() noexcept;
    friend class ExpertStream;
};
// Size classes for the staging arena (R04). Every layer's expert payload is a
// different byte size (gate/up/down for 2560x640 in IQ formats), so a uniform
// "largest slot" arena wastes the difference on every small layer. A slot
// carries the size class it was allocated for and can serve any layer whose
// payload fits, best fit first.
struct ExpertSlotClass {
    size_t bytes = 0;        // payload bytes this slot can hold
    uint32_t slots = 0;      // how many slots of this class
};

struct ExpertStreamConfig {
    size_t slots = 4;
    size_t cache_slots = 0;            // persistent entries inside slots
    // Persistent payload budget in bytes (R04). Zero keeps `cache_slots`
    // entries of whatever size they happen to be. When non-zero the cache
    // admits an entry only if its payload fits, so a byte budget and an entry
    // budget cannot disagree about how much memory is retained.
    size_t cache_bytes = 0;
    // Bounded predictive demand (R05). A hint never changes routing, weights or
    // which experts compute: it only starts a read early and admits it to the
    // cache. `predict_ahead` is how many later layers a predicted hint may cover
    // (0 disables), and `predict_reserve_slots` keeps demand capacity free so a
    // prediction can never starve an actual route.
    uint32_t predict_ahead = 0;
    size_t predict_reserve_slots = 1;
    // With a full global cache a prediction may replace the least recently
    // used unreferenced entry, as a demand miss does. Without this a full cache
    // starts no predictions.
    bool predict_evict = false;
    unsigned workers = 2;
    // Reads submitted together by one worker (io_depth). 0 reads each job on
    // its own, role by role. N >= 3 lets a worker take up to N/3 queued jobs
    // and read all their role spans with one ReadSource::read_batch call per
    // source (kernel AIO on the PS5 target).
    size_t batch_requests = 0;
    // Optional expert pack (expert_pack.hpp): every expert is read as one
    // slot image of expert_stage_bytes(layer) at pack_offsets[layer] +
    // expert * pack_strides[layer], instead of three role reads.
    std::shared_ptr<ReadSource> pack;
    // Optional second copy of the same pack on another device (for example
    // the M.2 through the read broker). Worker 1 reads from it, every other
    // worker from `pack`, so each device has one reader.
    std::shared_ptr<ReadSource> pack2;
    // More copies of the same pack (other files or devices): worker 2 reads
    // extra_packs[0], worker 3 extra_packs[1], and so on; other workers read `pack`.
    std::vector<std::shared_ptr<ReadSource>> extra_packs;
    std::vector<uint64_t> pack_offsets, pack_strides;
    size_t max_stage_bytes = 64U << 20; // total allocation/admission limit
    // Partition the persistent cache by layer instead of sharing one global
    // LRU. Decode walks the layers in order, so a single global LRU replaces
    // early-layer experts before the next token needs them again: the audit's
    // eight-key, six-slot replay measured 0 hits / 24 misses / 18 evictions.
    // With per-layer quotas each layer keeps at least floor(cache/layers)
    // entries and no layer can evict another layer's entry while it is under
    // its own quota. Requires cache_slots >= layer count.
    bool layer_partitioned = false;
    std::vector<StageMemory> memory;   // empty => allocate bounded host slots
    // Explicit staging classes. Empty means "derive them from the layers": the
    // arena then holds one slot per distinct layer payload size, largest first,
    // until `slots` is reached, so small layers do not pay the largest size.
    std::vector<ExpertSlotClass> classes;
    // ExpertCompute only: size the slots per layer payload instead of giving
    // every slot the largest payload. The byte budget (max_stage_bytes) is split
    // so every layer size gets the same number of slots per layer. Off by default.
    bool proportional_classes = false;
    // Optional profile (R01). When set, queueing/service latency and the
    // accounting counters below are also reported as profile series, so a
    // receipt can place them next to the engine's own phases.
    Profile* profile = nullptr;
};

// Every quantity a receipt needs to tell "asked", "admitted", "read" and
// "served from cache" apart. The previous single hit/miss pair was incremented
// before slot admission could fail, so a refused request looked like a read
// (20 failed admissions were recorded as 20 misses and 20 route entries with
// zero bytes read). Each counter below has exactly one place that increments it.
struct ExpertCacheStats {
    uint64_t hits = 0, misses = 0, evictions = 0, entries = 0;
    // Bytes served from the cache and bytes actually read to complete misses.
    // `miss_bytes` counts completed reads only; `requested_bytes` is what the
    // admitted misses asked for, so a short read shows up as a difference.
    uint64_t hit_bytes = 0, miss_bytes = 0, requested_bytes = 0;
    // Cache lookups, ready hits, and joins onto a load already in flight.
    uint64_t lookups = 0, ready_hits = 0, pending_joins = 0;
    // Slot admission outcomes. `backpressure` means "no slot was free"; those
    // requests performed no read and must not appear as misses.
    uint64_t admission_success = 0, admission_backpressure = 0;
    // Worker outcomes.
    uint64_t read_started = 0, read_completed = 0, read_failed = 0;
    // Logical expert demands captured at routing, independent of retries.
    uint64_t logical_routes = 0;
    // Distinct (layer, expert) IDs demanded at least once.
    uint64_t distinct_demands = 0;
    // Predictions (ahead hints) and their outcome; zero when no predictor runs.
    //   submitted  hints that started a read
    //   completed  reads that finished (successfully or not)
    //   hits       predicted entries a real demand then used
    //   unused     predicted entries still resident that no demand used
    //   canceled   hints dropped before they ran
    //   failed     predicted reads that threw
    uint64_t prediction_submitted = 0, prediction_hits = 0, prediction_unused = 0;
    uint64_t prediction_completed = 0, prediction_canceled = 0, prediction_failed = 0;
    // Bytes a prediction read. Kept apart from `miss_bytes`, which counts only
    // demand misses, so "avoided bytes" cannot be inflated by hints.
    uint64_t prediction_bytes = 0;
    // Work the admission path performed inside the slot index: comparisons in
    // free/best-fit/LRU selection. A receipt can show it stays bounded as the
    // cache grows, instead of growing with the slot count.
    uint64_t selection_steps = 0;
    // Cancellations and the peak queue depth observed.
    uint64_t cancellations = 0, peak_queue_depth = 0;
    // Byte accounting for the persistent set and the arena (R04).
    uint64_t cache_payload_bytes = 0;     // payload of the entries now resident
    uint64_t arena_bytes = 0;             // every allocated staging slot
    uint64_t classes = 0;                 // distinct staging size classes
    // Batches a worker submitted with read_batch (0 when batching is off).
    uint64_t read_batches = 0;
    // Latency of the read service itself, in seconds, from the worker's view.
    double service_s = 0;
    uint64_t service_calls = 0;
};

// Trace record layout for logical routes. A route is captured once at routing,
// so retries, cache hits and refusals cannot duplicate or alter it.
//
//   bits  0..15   layer
//   bits 16..31   expert
//   bits 32..35   routing rank
//   bits 36..37   phase (0 prefill, 1 decode, 2 draft/verify, 3 other)
inline constexpr uint64_t route_phase_shift = 36;
inline constexpr uint64_t route_rank_shift = 32;

// A cache event, recorded separately from a logical route so "what the model
// asked for" and "what the cache did" stay two different questions.
enum class CacheEvent : uint8_t {
    lookup = 0, ready_hit = 1, pending_join = 2, admitted = 3, backpressure = 4,
    read_started = 5, read_completed = 6, read_failed = 7, evicted = 8, canceled = 9,
};
// Event record: bits 0..15 layer, 16..31 expert, 32..35 event, 36..63 sequence.
inline uint64_t pack_cache_event(uint32_t layer, uint32_t expert, CacheEvent event, uint64_t sequence) {
    return (uint64_t(layer) & 0xffffu) | ((uint64_t(expert) & 0xffffu) << 16) |
           ((uint64_t(event) & 0xfu) << 32) | ((sequence & 0x0fffffffu) << 36);
}

class ExpertStream {
public:
    ExpertStream(std::vector<ExpertLayer>, std::vector<std::shared_ptr<ReadSource>>,
                 ExpertStreamConfig = {});
    ~ExpertStream();
    ExpertStream(const ExpertStream&) = delete;
    ExpertStream& operator=(const ExpertStream&) = delete;
    // Nonblocking admission: false means all slots are queued, reading or held.
    // Invalid indices throw. On false, the supplied future is unchanged and no
    // read, byte or miss accounting has happened: a retry sees the same state.
    bool try_submit(uint32_t layer, uint32_t expert, std::future<ExpertLease>&);
    // Cancel queued jobs, finish active reads and join. Completed leases remain
    // valid even after this stream is destroyed. No concurrent shutdown calls.
    void shutdown();
    size_t capacity() const;
    ExpertCacheStats cache_stats() const;
    // Debug/validation invariant: every cached slot maps to exactly one cache
    // key, every cache key owns one slot, and reservations stay within the
    // configured persistent allowance. Throws on violation.
    void validate() const;
    // Cache hits do not hold a lease across calls; the caller must use the data
    // while the lease is alive. This helper returns the cached bytes for a hit,
    // or an empty pointer on a miss.
    const void* peek(uint32_t layer, uint32_t expert) const;
    // A read of this expert (demand or prediction) is in flight. try_submit
    // refuses such an expert as a pending join; wait_loaded blocks until the
    // read has finished, after which a retry is a cache hit (or a new miss).
    bool is_loading(uint32_t layer, uint32_t expert) const;
    void wait_loaded(uint32_t layer, uint32_t expert);
    // Logical route capture. One call per token/layer at routing time, before
    // any cache interaction, so the trace is the model's demand and nothing
    // else. `ranks` may be null when the caller has no ranking.
    void record_routes(uint32_t layer, const uint32_t* experts, uint32_t count, uint32_t phase,
                       const uint32_t* ranks = nullptr);
    // Bounded cache-event capture, independent of the route trace. It exists so
    // a receipt can prove that a refused admission performed no read instead of
    // inferring it from a total.
    void start_cache_event_trace(size_t max_entries = 0);
    void stop_cache_event_trace();
    std::vector<uint64_t> cache_event_trace() const;
    size_t cache_event_trace_size() const;
    // Route trace compatibility: the same logical records `record_routes`
    // produces. This no longer records hits or retries, so its length is the
    // number of expert demands, not the number of read attempts.
    void start_route_trace(size_t max_entries = 1U << 20);
    void stop_route_trace();
    std::vector<uint64_t> route_trace() const;
    size_t route_trace_size() const;
    // Attach or detach the engine's profile. Safe while workers are idle; the
    // session calls it before serving requests.
    void set_profile(Profile* profile);
    // Offer a bounded prediction: read these experts for a later layer now.
    // A prediction is a hint; it returns the number actually started and never
    // throws for capacity reasons. Predictions are cancelled on shutdown.
    uint32_t predict(uint32_t layer, const uint32_t* experts, uint32_t count);
    // Drop every queued prediction. Demand already queued is untouched.
    void cancel_predictions();
    // Phase label applied to subsequent route records. The engine sets it so a
    // trace that starts before prefill cannot label prompt traffic "decode".
    void set_route_phase(uint32_t phase);
    // Legacy packed record (hit << 63 | expert << 32 | layer). Kept for old
    // receipts; new traces use pack_logical_route, which carries the phase and
    // routing rank and never marks a hit.
    static uint64_t pack_route(uint32_t layer, uint32_t expert, bool hit) {
        return (uint64_t(hit) << 63) | (uint64_t(expert) << 32) | layer;
    }
    static uint64_t pack_logical_route(uint32_t layer, uint32_t expert, uint32_t rank, uint32_t phase) {
        return (uint64_t(layer) & 0xffffu) | ((uint64_t(expert) & 0xffffu) << 16) |
               ((uint64_t(rank) & 0xfu) << route_rank_shift) |
               ((uint64_t(phase) & 0x3u) << route_phase_shift);
    }
private:
    std::shared_ptr<ExpertStreamState> state_;
    struct Workers;
    std::unique_ptr<Workers> workers_;
};
} // namespace ps5_native
