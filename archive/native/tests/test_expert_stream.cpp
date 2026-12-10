// SPDX-License-Identifier: MIT
#include "ps5_native/expert_stream.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unistd.h>

namespace {
using namespace ps5_native;
void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
void fails(const std::function<void()>& f) {
    try { f(); } catch (const std::runtime_error&) { return; }
    throw std::runtime_error("expected rejection");
}
class PatternSource final : public ReadSource {
    SourceInfo info_;
public:
    std::atomic<bool> fail_once{false};
    std::mutex mutex;
    std::condition_variable changed;
    bool hold = false;
    unsigned entered = 0;
    std::atomic<unsigned> active{0}, peak{0};
    explicit PatternSource(const char* name) { info_.path = name; info_.size = UINT64_C(1) << 35; }
    const SourceInfo& info() const override { return info_; }
    static uint8_t pattern(uint64_t offset) { return static_cast<uint8_t>((offset * 17 + offset / 251) % 251); }
    void read_exact(uint64_t offset, size_t bytes, void* output) override {
        const auto n = ++active;
        auto old = peak.load(); while (old < n && !peak.compare_exchange_weak(old, n)) {}
        {
            std::unique_lock<std::mutex> lock(mutex); ++entered; changed.notify_all();
            changed.wait(lock, [&] { return !hold; });
        }
        --active;
        if (fail_once.exchange(false)) throw std::runtime_error("injected read failure");
        for (size_t i = 0; i < bytes; ++i) static_cast<uint8_t*>(output)[i] = pattern(offset + i);
    }
    void wait_entered(unsigned n) {
        std::unique_lock<std::mutex> lock(mutex);
        check(changed.wait_for(lock, std::chrono::seconds(5), [&] { return entered >= n; }), "workers did not enter");
    }
    void resume() { { std::lock_guard<std::mutex> lock(mutex); hold = false; } changed.notify_all(); }
};
ExpertLayer layout() {
    ExpertLayer l; l.experts = 4;
    l.roles = {{{0, 7, 60, 0, 3, 5, 12}, {1, 1023, 30, 1, 5, 3, 10},
                {0, (UINT64_C(1) << 33) + 19, 74, 17, 256, 1, 74}}};
    return l;
}
std::future<ExpertLease> submit(ExpertStream& s, uint32_t e) {
    std::future<ExpertLease> f; check(s.try_submit(0, e, f), "unexpected backpressure"); return f;
}
void verify(const ExpertLease& lease) {
    const auto* bytes = static_cast<const uint8_t*>(lease.data());
    size_t end = 0;
    for (size_t r = 0; r < 3; ++r) {
        const auto& span = lease.role(r); const auto offset = lease.role_offset(r);
        for (size_t i = end; i < offset; ++i) check(bytes[i] == 0, "padding not initialized");
        for (size_t i = 0; i < span.bytes; ++i)
            check(bytes[offset + i] == PatternSource::pattern(span.offset + lease.expert() * span.bytes + i), "expert bytes differ");
        end = offset + span.bytes;
    }
    for (size_t i = end; i < lease.bytes(); ++i) check(bytes[i] == 0, "tail padding not initialized");
}
void cache_hits_and_eviction() {
    auto a = std::make_shared<PatternSource>("shard0"), b = std::make_shared<PatternSource>("shard1");
    ExpertStreamConfig c;
    c.slots = 3; c.cache_slots = 3; c.workers = 1;
    ExpertStream stream({layout()}, {a, b}, c);
    {
        auto first = submit(stream, 0); auto one = first.get(); verify(one); one = {};
    }
    const unsigned calls = a->entered;
    {
        auto second = submit(stream, 0); auto two = second.get(); verify(two); two = {};
    }
    check(a->entered == calls, "cache hit performed a source read");
    for (uint32_t expert : {1u, 2u}) {
        auto other = submit(stream, expert); auto lease = other.get(); verify(lease); lease = {};
    }
    // Pin key 0; a fourth key must evict unreferenced key 1 or 2, never key 0.
    auto pinned_future = submit(stream, 0); auto pinned = pinned_future.get();
    {
        auto third = submit(stream, 3); auto third_lease = third.get(); verify(third_lease); third_lease = {};
    }
    verify(pinned);
    const auto stats = stream.cache_stats();
    check(stats.hits >= 1, "cache did not report a hit");
    check(stats.misses >= 2, "cache did not report misses");
    check(stats.evictions >= 1, "cache did not evict");
    check(stats.entries <= 3, "cache exceeded its entry budget");
    stream.validate();
    verify(pinned);
}
void cache_concurrency_and_replacement() {
    // A: two distinct loads with one cache slot must not publish two entries.
    {
        auto a = std::make_shared<PatternSource>("shard0"), b = std::make_shared<PatternSource>("shard1");
        ExpertStreamConfig c; c.slots = 2; c.cache_slots = 1; c.workers = 2;
        ExpertStream stream({layout()}, {a, b}, c);
        a->hold = true; b->hold = true;
        auto f0 = submit(stream, 0), f1 = submit(stream, 1);
        a->wait_entered(1);
        a->resume(); b->resume();
        auto l0 = f0.get(); auto l1 = f1.get(); verify(l0); verify(l1);
        l0 = {}; l1 = {};
        stream.validate();
        check(stream.cache_stats().entries <= 1, "cache published more than one entry");
    }
    // B: a duplicate in-flight miss is rejected, not read twice.
    {
        auto a = std::make_shared<PatternSource>("shard0"), b = std::make_shared<PatternSource>("shard1");
        ExpertStreamConfig c; c.slots = 2; c.cache_slots = 1; c.workers = 2;
        ExpertStream stream({layout()}, {a, b}, c);
        a->hold = true; b->hold = true;
        auto first = submit(stream, 0);
        a->wait_entered(1);
        std::future<ExpertLease> duplicate;
        check(!stream.try_submit(0, 0, duplicate), "duplicate in-flight miss was admitted");
        check(!duplicate.valid(), "duplicate returned a future");
        a->resume(); b->resume();
        auto lease = first.get(); verify(lease); lease = {};
        check(a->entered == 2, "duplicate miss performed another source read");
    }
    // C: a full cache must replace an unpinned entry on a demand miss.
    {
        auto a = std::make_shared<PatternSource>("shard0"), b = std::make_shared<PatternSource>("shard1");
        ExpertStreamConfig c; c.slots = 2; c.cache_slots = 1; c.workers = 1;
        ExpertStream stream({layout()}, {a, b}, c);
        for (uint32_t expert : {0u, 1u}) {
            auto f = submit(stream, expert); auto lease = f.get(); verify(lease); lease = {};
        }
        const unsigned reads = a->entered;
        auto f = submit(stream, 1); auto lease = f.get(); verify(lease); lease = {};
        check(a->entered == reads, "repeated expert after replacement missed");
        check(stream.cache_stats().hits >= 1, "replacement did not produce a hit");
        stream.validate();
    }
}
// The audit's cyclic replay: eight fixed keys in layer order, a cache smaller
// than the working set, three identical laps. A single global LRU replaces
// early layers before the next token needs them again (0 hits), while a
// layer-partitioned cache keeps each layer's entry and hits from the second
// lap on. This is the measurement that decides whether partitioned retention is
// worth its slot budget.
void cyclic_cache_replay() {
    auto source = std::make_shared<PatternSource>("shard0");
    // Eight distinct layers, one expert each, so keys are (layer, 0). The role
    // spans are arbitrary but self-consistent: bytes == rows * row_bytes.
    constexpr uint32_t kLayers = 8;
    std::vector<ExpertLayer> layers;
    for (uint32_t i = 0; i < kLayers; ++i) {
        ExpertLayer l; l.experts = 1;
        l.roles = {{{0, uint64_t(7 + i * 64), 240, 0, 3, 5, 48},
                    {0, uint64_t(1024 + i * 64), 30, 1, 5, 3, 10},
                    {0, uint64_t(2048 + i * 64), 74, 17, 256, 1, 74}}};
        layers.push_back(l);
    }
    auto replay = [&](bool partitioned) {
        ExpertStreamConfig c;
        c.workers = 1;
        c.layer_partitioned = partitioned;
        // A layer partition needs at least one slot per layer, so the two
        // configurations are not slot-equal by construction. The global cache
        // gets the same entry count the audit's replay used (six, below the
        // eight-layer working set); the partitioned cache gets one per layer.
        // The slot cost is part of the result, not hidden in the comparison.
        c.slots = partitioned ? kLayers + 2 : 6;
        c.cache_slots = partitioned ? kLayers : 6;
        ExpertStream stream(layers, {source}, c);
        for (int lap = 0; lap < 3; ++lap) {
            for (uint32_t layer = 0; layer < kLayers; ++layer) {
                std::future<ExpertLease> f;
                check(stream.try_submit(layer, 0, f), "cyclic replay admission failed");
                auto lease = f.get();
                check(lease.layer() == layer, "cyclic replay lease belongs to another layer");
                lease = {};
            }
        }
        stream.validate();
        return stream.cache_stats();
    };
    const auto global = replay(false);
    const auto partitioned = replay(true);
    check(global.hits == 0, "global LRU unexpectedly retained a cyclic working set");
    check(partitioned.hits > 0, "layer-partitioned cache retained nothing");
    check(partitioned.hits > global.hits, "partitioned cache did not beat the global LRU");
    check(partitioned.hit_bytes > 0 && partitioned.miss_bytes > 0, "cache byte accounting is missing");
    // The route trace records the model's logical demand, once per route, in
    // call order. It is NOT a read log: the same sequence driven through the
    // cache twice must produce two route records here and no extra ones from
    // hits, refusals or retries.
    {
        ExpertStreamConfig c;
        c.workers = 1;
        c.layer_partitioned = true;
        c.slots = kLayers + 2;
        c.cache_slots = kLayers;
        ExpertStream stream(layers, {source}, c);
        stream.start_route_trace(64);
        for (int lap = 0; lap < 2; ++lap) {
            for (uint32_t layer = 0; layer < kLayers; ++layer) {
                const uint32_t expert = 0, rank = lap + 1;
                stream.record_routes(layer, &expert, 1, uint32_t(lap), &rank);
                std::future<ExpertLease> f;
                check(stream.try_submit(layer, 0, f), "route trace admission failed");
                { auto lease = f.get(); }
            }
        }
        stream.stop_route_trace();
        const auto trace = stream.route_trace();
        check(trace.size() == 2 * kLayers, "route trace length differs");
        for (uint32_t i = 0; i < kLayers; ++i) {
            for (int lap = 0; lap < 2; ++lap) {
                const uint64_t record = trace[size_t(lap) * kLayers + i];
                check((record & 0xffffu) == i, "route trace layer differs");
                check(((record >> 16) & 0xffffu) == 0, "route trace expert differs");
                check(((record >> 32) & 0xfu) == uint64_t(lap + 1), "route trace rank differs");
                check((record >> 36) == uint64_t(lap), "route trace phase differs (prefill labelled decode?)");
            }
        }
        // The cap is a hard bound, not a hint.
        ExpertStream capped(layers, {source}, c);
        capped.start_route_trace(3);
        for (uint32_t layer = 0; layer < kLayers; ++layer) {
            const uint32_t expert = 0;
            capped.record_routes(layer, &expert, 1, 1);
        }
        check(capped.route_trace_size() == 3, "route trace exceeded its cap");
    }
    // R02: a refused admission is backpressure, not a miss, and it produces no
    // read, no byte and no route record. The audit's probe recorded 20 failed
    // admissions as 20 misses with zero bytes read; that must be impossible now.
    {
        auto first = std::make_shared<PatternSource>("shard0"), second = std::make_shared<PatternSource>("shard1");
        ExpertStreamConfig c;
        c.slots = 1; c.cache_slots = 0; c.workers = 1;
        ExpertStream stream({layout()}, {first, second}, c);
        first->hold = true;
        auto held_future = submit(stream, 0);
        first->wait_entered(1);
        const auto before = stream.cache_stats();
        std::future<ExpertLease> refused;
        unsigned refusals = 0;
        for (unsigned i = 0; i < 20; ++i) {
            if (!stream.try_submit(0, 1, refused)) ++refusals;
            check(!refused.valid(), "a refused admission returned a future");
        }
        const auto after = stream.cache_stats();
        check(refusals == 20, "the single-slot stream did not refuse the extra demand");
        check(after.admission_backpressure - before.admission_backpressure == 20,
              "refusals were not counted as backpressure");
        check(after.misses == before.misses, "a refused admission was counted as a miss");
        check(after.miss_bytes == before.miss_bytes, "a refused admission counted miss bytes");
        check(after.read_started == before.read_started, "a refused admission started a read");
        // The one admitted request may still complete; its read is the only one.
        first->resume();
        { auto lease = held_future.get(); verify(lease); }
        const auto done = stream.cache_stats();
        check(done.read_completed == 1, "the admitted request did not complete exactly one read");
        check(done.miss_bytes > 0, "a completed read recorded no bytes");
        check(done.miss_bytes <= done.requested_bytes, "completed bytes exceed the requested bytes");
        stream.validate();
        std::printf("backpressure_refusals=%u backpressure=%llu misses=%llu read_bytes=%llu\n",
                    refusals, (unsigned long long)after.admission_backpressure,
                    (unsigned long long)after.misses, (unsigned long long)done.miss_bytes);
    }
    // R02: cache events are recorded separately from logical routes, so a
    // receipt can prove a refusal read nothing without inferring it.
    {
        auto first = std::make_shared<PatternSource>("shard0"), second = std::make_shared<PatternSource>("shard1");
        ExpertStreamConfig c;
        c.slots = 1; c.cache_slots = 1; c.workers = 1;
        ExpertStream stream({layout()}, {first, second}, c);
        stream.start_cache_event_trace(64);
        const uint32_t experts[2] = {0, 1};
        stream.record_routes(0, experts, 2, 1);
        { auto f = submit(stream, 0); auto lease = f.get(); verify(lease); }
        { auto f = submit(stream, 0); auto lease = f.get(); verify(lease); }   // ready hit
        { auto f = submit(stream, 1); auto lease = f.get(); verify(lease); }   // read + evict
        stream.stop_cache_event_trace();
        const auto events = stream.cache_event_trace();
        auto count_events = [&](CacheEvent kind) {
            unsigned n = 0;
            for (uint64_t e : events) if (uint32_t((e >> 32) & 0xfu) == uint32_t(kind)) ++n;
            return n;
        };
        check(stream.route_trace_size() == 0, "logical routes were recorded with tracing off");
        check(count_events(CacheEvent::lookup) == 3, "lookup events differ");
        check(count_events(CacheEvent::ready_hit) == 1, "ready-hit event missing");
        check(count_events(CacheEvent::read_completed) == 2, "read-completed events differ");
        check(count_events(CacheEvent::evicted) == 1, "eviction event missing");
        std::printf("cache_events=%zu lookups=%u hits=%u reads=%u evictions=%u\n", events.size(),
                    count_events(CacheEvent::lookup), count_events(CacheEvent::ready_hit),
                    count_events(CacheEvent::read_completed), count_events(CacheEvent::evicted));
    }
    // The partition needs at least one slot per layer.
    ExpertStreamConfig invalid;
    invalid.slots = 6; invalid.cache_slots = 4; invalid.workers = 1; invalid.layer_partitioned = true;
    fails([&] { ExpertStream stream(layers, {source}, invalid); });
    std::printf("cyclic_cache_global_hits=%llu partitioned_hits=%llu "
                "global_evictions=%llu partitioned_evictions=%llu\n",
                (unsigned long long)global.hits, (unsigned long long)partitioned.hits,
                (unsigned long long)global.evictions, (unsigned long long)partitioned.evictions);
}

// The partition must be a real per-layer quota, not a global cache that merely
// prefers the current layer. Two cases from the third audit:
//   * 4 layers x 2 experts in 4 entries: one entry per layer, so an early layer
//     cannot hold both of its experts and no layer is empty;
//   * 48 layers x 10 experts in 126 entries: every layer keeps 2-3 entries and
//     none is starved by the first layers.
// A quota smaller than a layer's working set can still thrash; that is a policy
// question, not an invariant, and the hit count is reported rather than asserted.
void partition_quota_floor() {
    auto source = std::make_shared<PatternSource>("shard0");
    auto run_case = [&](uint32_t layers, uint32_t experts, size_t cache) {
        std::vector<ExpertLayer> plan;
        for (uint32_t i = 0; i < layers; ++i) {
            ExpertLayer l; l.experts = experts;
            l.roles = {{{0, uint64_t(7 + i * 64), 240, 0, 3, 5, 48},
                        {0, uint64_t(1024 + i * 64), 30, 1, 5, 3, 10},
                        {0, uint64_t(2048 + i * 64), 74, 17, 256, 1, 74}}};
            plan.push_back(l);
        }
        ExpertStreamConfig c;
        c.workers = 1;
        c.layer_partitioned = true;
        c.slots = cache + 2;
        c.cache_slots = cache;
        ExpertStream stream(plan, {source}, c);
        for (int lap = 0; lap < 3; ++lap)
            for (uint32_t layer = 0; layer < layers; ++layer)
                for (uint32_t expert = 0; expert < experts; ++expert) {
                    std::future<ExpertLease> f;
                    check(stream.try_submit(layer, expert, f), "quota replay admission failed");
                    { auto lease = f.get(); }
                }
        stream.validate();
        // Every layer keeps at least its floor, and none borrows past its quota.
        const size_t base = cache / layers, extra = cache % layers;
        unsigned empty = 0, over = 0;
        for (uint32_t layer = 0; layer < layers; ++layer) {
            unsigned count = 0;
            for (uint32_t expert = 0; expert < experts; ++expert)
                if (stream.peek(layer, expert)) ++count;
            if (!count) ++empty;
            if (count > base + (layer < extra ? 1u : 0u)) ++over;
        }
        check(empty == 0, "a layer was starved by the partition");
        check(over == 0, "a layer exceeded its quota");
        return stream.cache_stats();
    };
    const auto small = run_case(4, 2, 4);
    const auto native = run_case(48, 10, 126);
    std::printf("quota_small_hits=%llu quota_native_hits=%llu\n",
                (unsigned long long)small.hits, (unsigned long long)native.hits);
}
void capacity_and_lifetime() {
    auto a = std::make_shared<PatternSource>("shard0"), b = std::make_shared<PatternSource>("shard1");
    ExpertLease retained;
    {
        ExpertStreamConfig c; c.slots = 2; c.workers = 2;
        ExpertStream stream({layout()}, {a, b}, c);
        auto f0 = submit(stream, 0), f1 = submit(stream, 3);
        retained = f0.get(); auto other = f1.get(); verify(retained); verify(other);
        std::vector<uint8_t> snapshot(static_cast<const uint8_t*>(retained.data()), static_cast<const uint8_t*>(retained.data()) + retained.bytes());
        std::future<ExpertLease> blocked;
        check(!stream.try_submit(0, 1, blocked) && !blocked.valid(), "held slots were recycled");
        other = {}; auto f2 = submit(stream, 2); other = f2.get(); verify(other);
        check(std::memcmp(snapshot.data(), retained.data(), retained.bytes()) == 0, "held lease changed");
        fails([&] { stream.try_submit(1, 0, blocked); });
        fails([&] { stream.try_submit(0, 4, blocked); });
        stream.shutdown(); fails([&] { stream.try_submit(0, 0, blocked); });
    }
    verify(retained); // sources and buffers survive the owner; move is tested too.
    ExpertLease moved = std::move(retained); check(!retained && moved, "lease move failed"); verify(moved);
}
void failure_recovery() {
    auto a = std::make_shared<PatternSource>("shard0"), b = std::make_shared<PatternSource>("shard1");
    ExpertStreamConfig c; c.slots = 1; c.workers = 1;
    ExpertStream stream({layout()}, {a, b}, c);
    a->fail_once = true; auto f = submit(stream, 0); fails([&] { f.get(); });
    for (unsigned i = 0; i < 20; ++i) {
        f = submit(stream, i % 4); auto result = f.get(); verify(result);
    }
    // Replacing a completed future also releases its lease without deadlocking.
    c.slots = 2; ExpertStream replacement({layout()}, {a,b}, c);
    f = submit(replacement, 0); f.wait(); check(replacement.try_submit(0, 1, f), "replacement admission failed");
    verify(f.get());
}
void parallel_and_shutdown() {
    auto a = std::make_shared<PatternSource>("shard0"), b = std::make_shared<PatternSource>("shard1");
    ExpertStreamConfig c; c.slots = 3; c.workers = 2;
    ExpertStream stream({layout()}, {a, b}, c); a->hold = true;
    // Release held readers before the stream is destroyed even when an
    // assertion throws. shutdown() correctly waits for active reads.
    struct ResumeOnExit { PatternSource& source; ~ResumeOnExit() { source.resume(); } } resume{*a};
    // Both workers must be inside read_exact before the overlap assertion. The
    // old wait counted only the first read and made this group flaky: an early
    // throw skipped resume() and shutdown() then joined a held reader forever.
    auto f0 = submit(stream, 0), f1 = submit(stream, 1); a->wait_entered(2);
    check(a->peak >= 2, "persistent workers did not overlap");
    auto queued = submit(stream, 2);
    std::promise<void> began; auto started = began.get_future();
    std::thread stopper([&] { began.set_value(); stream.shutdown(); });
    started.wait();
    // Canceled work becomes ready while active reads are still held.
    const bool canceled = queued.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
    a->resume(); stopper.join(); check(canceled, "queued job not canceled");
    fails([&] { queued.get(); }); verify(f0.get()); verify(f1.get());
}
void external_and_validation() {
    auto a = std::make_shared<PatternSource>("shard0"), b = std::make_shared<PatternSource>("shard1");
    ExpertStreamConfig c; c.slots = 2; c.workers = 1;
    auto memory = std::make_shared<std::vector<uint8_t>>(512, 0xcd);
    c.memory = {{memory, memory->data(), 256}, {memory, memory->data() + 256, 256}};
    { ExpertStream stream({layout()}, {a, b}, c); auto f = submit(stream, 1); auto result = f.get();
      verify(result); check(result.data() == memory->data(), "external mapping not used");
      for (size_t i = result.bytes(); i < 256; ++i) check((*memory)[i] == 0xcd, "stage tail overwritten"); }
    c.memory[1].data = memory->data() + 1; fails([&] { ExpertStream s({layout()}, {a,b}, c); });
    c.memory.clear(); c.max_stage_bytes = 1; fails([&] { ExpertStream s({layout()}, {a,b}, c); });
    c.max_stage_bytes = 4096; auto l = layout(); l.roles[0].offset = UINT64_MAX;
    fails([&] { ExpertStream s({l}, {a,b}, c); });
    c.workers = 0; fails([&] { ExpertStream s({layout()}, {a,b}, c); });
    ExpertLease empty; fails([&] { empty.data(); });
}
// R04: a byte budget bounds the persistent payload, not just the entry count.
// Two layers with different payload sizes must not both be retained when only
// one fits; the plan's byte figure is the one that is enforced.
void byte_budget_cache() {
    auto source = std::make_shared<PatternSource>("shard0");
    // Two layers of different payload size: 240+30+74 bytes and twice that.
    std::vector<ExpertLayer> layers(2);
    for (uint32_t i = 0; i < 2; ++i) {
        ExpertLayer l; l.experts = 2;
        const size_t scale = i + 1;
        l.roles = {{{0, uint64_t(7 + i * 64), 240 * scale, 0, 3, 5, 48 * scale},
                    {0, uint64_t(1024 + i * 64), 30 * scale, 1, 5, 3, 10 * scale},
                    {0, uint64_t(2048 + i * 64), 74 * scale, 17, 256, 1, 74 * scale}}};
        layers[i] = l;
    }
    const size_t small = expert_stage_bytes(layers[0]);
    const size_t large = expert_stage_bytes(layers[1]);
    check(large > small, "the two test layers do not differ in size");
    // The byte-budget cases retain entries, which needs a persistent cache.
    // Keeping them unpartitioned exercises the global replacement path. Only
    // one entry of each layer is demanded, so `large` is the second entry.
    {
        // A byte budget that fits one small entry but not a small plus a large
        // one must retain exactly what it can pay for.
        ExpertStreamConfig c;
        c.workers = 1;
        c.slots = 4;
        c.cache_slots = 4;
        c.cache_bytes = small + large - 1;
        (void)0;
        c.layer_partitioned = false;
        ExpertStream stream(layers, {source}, c);
        for (uint32_t layer = 0; layer < 2; ++layer) {
            std::future<ExpertLease> f;
            check(stream.try_submit(layer, 0, f), "byte budget admission failed");
            { auto lease = f.get(); }
        }
        stream.validate();
        const auto stats = stream.cache_stats();
        check(stats.cache_payload_bytes <= c.cache_bytes, "the cache payload exceeded its byte budget");
        check(stats.cache_payload_bytes == small, "the byte budget retained more than it could pay for");
        std::printf("byte_budget=%zu retained=%llu entries=%llu\n", c.cache_bytes,
                    (unsigned long long)stats.cache_payload_bytes, (unsigned long long)stats.entries);
    }
    {
        // A budget that fits both retains both, and the arena reports what it
        // actually allocated (all size classes), not the payload sum.
        ExpertStreamConfig c;
        c.workers = 1;
        c.slots = 4;
        c.cache_slots = 4;
        c.cache_bytes = small + large + 1024;
        ExpertStream stream(layers, {source}, c);
        for (uint32_t layer = 0; layer < 2; ++layer) {
            std::future<ExpertLease> f;
            check(stream.try_submit(layer, 0, f), "byte budget admission failed");
            { auto lease = f.get(); }
        }
        stream.validate();
        const auto stats = stream.cache_stats();
        check(stats.cache_payload_bytes == small + large, "both entries were not retained with room for both");
        // Two entries, so two slots map back to their keys: eviction must be
        // able to find a victim's key without scanning the map.
        check(stats.entries == 2, "the reverse slot map case did not retain two entries");
        check(stats.arena_bytes > 0, "the arena did not report its allocation");
        check(stats.arena_bytes < uint64_t(4) * large, "the arena allocated every slot at the largest size");
        check(stats.classes >= 2, "distinct layer sizes were not given distinct classes");
        std::printf("arena_bytes=%llu classes=%llu layered_large=%zu\n",
                    (unsigned long long)stats.arena_bytes, (unsigned long long)stats.classes, large);
    }
    {
        // The class arena must still hold every layer: a slot of a smaller class
        // is never chosen for a larger layer.
        ExpertStreamConfig c;
        c.workers = 1;
        c.slots = 2;
        c.cache_slots = 0;
        ExpertStream stream(layers, {source}, c);
        std::future<ExpertLease> a, b;
        check(stream.try_submit(0, 0, a) || stream.try_submit(1, 0, b), "no slot could hold a layer");
        if (a.valid()) { auto lease = a.get(); verify(lease); }
        if (b.valid()) { auto lease = b.get(); verify(lease); }
        stream.validate();
    }
    // An explicit class list that cannot hold the largest layer is refused.
    {
        ExpertStreamConfig c;
        c.workers = 1;
        c.slots = 1;
        c.classes = {{small, 1}};
        bool refused = false;
        try { ExpertStream stream(layers, {source}, c); }
        catch (const std::runtime_error&) { refused = true; }
        check(refused, "a staging class too small for the largest layer was accepted");
    }
}

// R05: predictions are hints. They must never change which experts a demand
// selects, must never starve a real route, and must be visible as hits/unused.
void prediction_hints() {
    auto source = std::make_shared<PatternSource>("shard0");
    auto read_layers = [&](uint32_t layers) {
        std::vector<ExpertLayer> plan;
        for (uint32_t i = 0; i < layers; ++i) {
            ExpertLayer l; l.experts = 4;
            l.roles = {{{0, uint64_t(7 + i * 128), 240, 0, 3, 5, 48},
                        {0, uint64_t(1024 + i * 128), 30, 1, 5, 3, 10},
                        {0, uint64_t(2048 + i * 128), 74, 17, 256, 1, 74}}};
            plan.push_back(l);
        }
        return plan;
    };
    {
        // A predicted expert is read once, and the later demand is a hit.
        const auto plan = read_layers(2);
        ExpertStreamConfig c;
        c.workers = 1;
        c.slots = 4;
        c.cache_slots = 4;
        c.predict_ahead = 2;
        c.predict_reserve_slots = 1;
        ExpertStream stream(plan, {source}, c);
        const uint32_t experts[1] = {2};
        const unsigned before = source->entered;
        const uint32_t started = stream.predict(1, experts, 1);
        check(started == 1, "the prediction did not start a read");
        std::future<ExpertLease> f;
        // Wait for the predicted read to land in the cache, then demand it.
        for (int i = 0; i < 100 && !stream.peek(1, 2); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        check(stream.peek(1, 2) != nullptr, "the predicted expert never became resident");
        // Each expert stage is three role reads, so one prediction is three
        // source calls. The demand must add none on top of them.
        const unsigned predicted_reads = source->entered;
        check(predicted_reads > before, "the prediction performed no read");
        check(stream.try_submit(1, 2, f), "the demand after a prediction was refused");
        { auto lease = f.get(); verify(lease); }
        check(source->entered == predicted_reads, "the demand reread a predicted expert");
        const auto stats = stream.cache_stats();
        check(stats.prediction_submitted == 1, "the prediction was not counted");
        check(stats.prediction_hits == 1, "the used prediction was not counted as a hit");
        check(stats.prediction_unused == 0, "a used prediction was reported unused");
        stream.validate();
    }
    {
        // An unused prediction is reported, and cancelling it releases the slot
        // and the cache reservation so a real route is not starved.
        const auto plan = read_layers(2);
        ExpertStreamConfig c;
        c.workers = 1;
        c.slots = 2;
        c.cache_slots = 2;
        c.predict_ahead = 1;
        c.predict_reserve_slots = 1;
        ExpertStream stream(plan, {source}, c);
        const uint32_t experts[2] = {0, 1};
        const uint32_t started = stream.predict(0, experts, 2);
        // One slot is reserved for demand, so at most one prediction runs.
        check(started == 1, "a prediction used the reserved demand slot");
        stream.cancel_predictions();
        const auto stats = stream.cache_stats();
        check(stats.prediction_canceled + stats.prediction_unused + stats.prediction_completed >= 1,
              "the cancelled prediction was not counted");
        // The reserved slot is still usable for demand.
        std::future<ExpertLease> f;
        check(stream.try_submit(0, 3, f), "demand was starved after cancelling a prediction");
        { auto lease = f.get(); verify(lease); }
        stream.validate();
    }
    {
        // With prediction disabled nothing starts, whatever the caller asks.
        const auto plan = read_layers(1);
        ExpertStreamConfig c;
        c.workers = 1;
        c.slots = 2;
        c.cache_slots = 2;
        c.predict_ahead = 0;
        ExpertStream stream(plan, {source}, c);
        const uint32_t experts[1] = {1};
        check(stream.predict(0, experts, 1) == 0, "a disabled predictor started a read");
        check(stream.cache_stats().prediction_submitted == 0, "a disabled predictor was counted");
    }
    std::printf("prediction counters verified\n");
}

// io_depth: one worker takes several queued jobs and reads all of their role
// spans with one read_batch call per source. The bytes must be identical to
// the per-role path, a failed batch must fail every job in it and leave the
// stream usable, and batching must not change what is cached or counted.
class BatchCountingSource final : public ReadSource {
    PatternSource inner_;
public:
    std::atomic<unsigned> batches{0}, batched_requests{0}, singles{0};
    std::atomic<bool> fail_next_batch{false};
    explicit BatchCountingSource(const char* name) : inner_(name) {}
    const SourceInfo& info() const override { return inner_.info(); }
    void read_exact(uint64_t offset, size_t size, void* buffer) override {
        ++singles; inner_.read_exact(offset, size, buffer);
    }
    void read_batch(ReadRequest* requests, size_t count) override {
        ++batches; batched_requests += unsigned(count);
        if (fail_next_batch.exchange(false)) throw std::runtime_error("injected batch failure");
        for (size_t i = 0; i < count; ++i) inner_.read_exact(requests[i].offset, requests[i].size, requests[i].buffer);
    }
};
void batched_reads() {
    auto a = std::make_shared<BatchCountingSource>("shard0"), b = std::make_shared<BatchCountingSource>("shard1");
    ExpertStreamConfig c; c.slots = 4; c.cache_slots = 0; c.workers = 1; c.batch_requests = 12;
    {
        ExpertStream stream({layout()}, {a, b}, c);
        // Four jobs queued together: one worker may take all four (12 / 3).
        std::vector<std::future<ExpertLease>> futures;
        for (uint32_t e = 0; e < 4; ++e) futures.push_back(submit(stream, e));
        for (auto& f : futures) verify(f.get());
        check(a->singles == 0 && b->singles == 0, "batch mode issued single reads");
        check(a->batched_requests + b->batched_requests == 12, "batch mode did not read every role exactly once");
        const auto stats = stream.cache_stats();
        check(stats.read_completed == 4 && stats.misses == 4, "batch mode changed read accounting");
        check(stats.read_batches >= 1 && stats.read_batches <= 4, "batch count out of range");
        // A failed batch fails its jobs and the stream keeps working.
        a->fail_next_batch = true;
        auto bad = submit(stream, 1);
        fails([&] { bad.get(); });
        auto good = submit(stream, 2);
        verify(good.get());
        stream.validate();
    }
    // batch_requests == 0 keeps the per-role blocking reads.
    auto x = std::make_shared<BatchCountingSource>("shard0"), y = std::make_shared<BatchCountingSource>("shard1");
    ExpertStreamConfig d; d.slots = 2; d.workers = 1;
    ExpertStream plain({layout()}, {x, y}, d);
    verify(submit(plain, 3).get());
    check(x->batches == 0 && y->batches == 0 && x->singles + y->singles == 3, "default path used read_batch");
    check(plain.cache_stats().read_batches == 0, "default path counted a batch");
}
// With a full global cache, a prediction replaces the LRU entry (predict_evict)
// and a demand that arrives while the predicted read is in flight waits for it
// with wait_loaded and then hits.
void prediction_with_full_cache() {
    auto a = std::make_shared<PatternSource>("shard0"), b = std::make_shared<PatternSource>("shard1");
    ExpertStreamConfig c; c.slots = 3; c.cache_slots = 3; c.workers = 1; c.predict_ahead = 1; c.predict_evict = true;
    ExpertStream stream({layout()}, {a, b}, c);
    for (uint32_t e : {0u, 1u, 2u}) { auto f = submit(stream, e); verify(f.get()); }   // cache full
    check(stream.cache_stats().entries == 3, "cache did not fill");
    a->hold = true;
    struct ResumeOnExit { PatternSource& source; ~ResumeOnExit() { source.resume(); } } resume{*a};
    const uint32_t predicted = 3;
    check(stream.predict(0, &predicted, 1) == 1, "a full cache refused a prediction");
    a->wait_entered(1);
    check(stream.is_loading(0, 3), "the prediction is not in flight");
    std::future<ExpertLease> f;
    check(!stream.try_submit(0, 3, f), "a demand for an in-flight prediction was admitted twice");
    std::thread release([&] { std::this_thread::sleep_for(std::chrono::milliseconds(50)); a->resume(); });
    stream.wait_loaded(0, 3);
    release.join();
    check(stream.try_submit(0, 3, f), "demand after the predicted read was refused");
    verify(f.get());
    const auto stats = stream.cache_stats();
    check(stats.prediction_submitted == 1 && stats.prediction_hits == 1, "prediction was not counted as used");
    check(stats.entries <= 3, "prediction overfilled the cache");
    stream.validate();
}
void real_file() {
#ifdef STRATA_PS5_NATIVE_TARGET
    char path[] = "/mnt/ext1/strata-native/expert-stream-check-XXXXXX";
#else
    char path[] = "/tmp/strata-expert-stream-XXXXXX";
#endif
    const int fd = mkstemp(path); check(fd >= 0, "fixture create failed");
    std::vector<uint8_t> bytes(4096);
    for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = PatternSource::pattern(i);
    const auto wrote = write(fd, bytes.data(), bytes.size());
    check(wrote == static_cast<ssize_t>(bytes.size()), "fixture write failed");
    check(fsync(fd) == 0, "fixture sync failed");
    ExpertLayer l = layout(); l.roles[0].offset = 7; l.roles[1].offset = 1000; l.roles[2].offset = 2000;
    ExpertStreamConfig c; c.slots = 1; c.workers = 1;
    {
        std::shared_ptr<ReadSource> source = open_read_only_file(path);
        ExpertStream stream({l}, {source,source}, c);
        auto f = submit(stream, 3); { auto result = f.get(); verify(result); }
        check(ftruncate(fd, 16) == 0, "fixture truncate failed");
        f = submit(stream, 3); fails([&] { f.get(); }); // real short read, not just mock failure
    }
    close(fd);
#ifdef STRATA_PS5_NATIVE_TARGET
    std::printf("retained_native_fixture=%s (16 bytes after short-read check)\n", path);
#else
    unlink(path);
#endif
}
}
int main() {
    int status = 0;
    try {
        std::fprintf(stderr, "group capacity\n"); capacity_and_lifetime();
        std::fprintf(stderr, "group hits\n"); cache_hits_and_eviction();
        std::fprintf(stderr, "group concurrency\n"); cache_concurrency_and_replacement();
        std::fprintf(stderr, "group failure\n"); failure_recovery();
        std::fprintf(stderr, "group parallel\n"); parallel_and_shutdown();
        std::fprintf(stderr, "group external\n"); external_and_validation();
        std::fprintf(stderr, "group cyclic\n"); cyclic_cache_replay();
        std::fprintf(stderr, "group quota\n"); partition_quota_floor();
        std::fprintf(stderr, "group byte-budget\n"); byte_budget_cache();
        std::fprintf(stderr, "group prediction\n"); prediction_hints();
        std::fprintf(stderr, "group batched\n"); batched_reads();
        std::fprintf(stderr, "group predict-full\n"); prediction_with_full_cache();
        std::fprintf(stderr, "group real\n"); real_file();
        std::puts("STRATA_NATIVE_JSON_BEGIN\n{\"schema\":\"strata-native-expert-stream-check-v1\",\"status\":\"ok\","
                  "\"test_groups\":10,\"cross_shard_roles\":true,\"offsets_above_4gib\":true,\"held_lease_preserved\":true,"
                  "\"worker_overlap\":true,\"failure_recovery\":true,\"shutdown_cancellation\":true,\"real_short_read\":true,"
                  "\"backpressure_is_not_a_miss\":true,\"cache_events_separate_from_routes\":true,"
                  "\"byte_budget_cache\":true,\"prediction_hints\":true,"
                  "\"ps5_gpu_tested\":false,\"inference_available\":false,\"generated_tokens\":0}\nSTRATA_NATIVE_JSON_END");
    } catch (const std::exception& e) {
        std::printf("STRATA_NATIVE_JSON_BEGIN\n{\"schema\":\"strata-native-expert-stream-check-v1\",\"status\":\"error\",\"error\":%s}\nSTRATA_NATIVE_JSON_END\n",
                    ps5_native::json_string(e.what()).c_str()); status = 1;
    }
    std::fflush(stdout);
#ifdef STRATA_PS5_NATIVE_TARGET
    _Exit(status);
#else
    return status;
#endif
}
