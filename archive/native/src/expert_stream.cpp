// SPDX-License-Identifier: MIT
#include "ps5_native/expert_stream.hpp"
#include "ps5_native/slot_index.hpp"
#include <algorithm>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>

namespace ps5_native {
namespace {
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
size_t add(size_t a, size_t b) {
    require(a <= SIZE_MAX - b, "expert stage size overflow"); return a + b;
}
size_t align4(size_t n) { return add(n, 3) & ~size_t{3}; }
std::array<size_t, 3> offsets(const ExpertLayer& layer) {
    return {{0, align4(layer.roles[0].bytes), add(align4(layer.roles[0].bytes), align4(layer.roles[1].bytes))}};
}
constexpr uint32_t kPhaseMask = 0x3u;
} // namespace
size_t expert_stage_bytes(const ExpertLayer& layer) {
    return add(add(align4(layer.roles[0].bytes), align4(layer.roles[1].bytes)), align4(layer.roles[2].bytes));
}
struct ExpertStreamState {
    // `capacity` is the size class this slot was allocated for; `payload` is the
    // bytes the layer currently occupying it actually uses. A slot can serve any
    // layer whose payload fits its class, which is what makes a byte arena
    // cheaper than "every slot is the largest layer".
    struct Slot {
        StageMemory memory;
        size_t capacity = 0;
        size_t payload = 0;
        bool busy = false, cached = false;
        uint64_t last_use = 0;
    };
    struct Job {
        size_t slot;
        uint32_t layer, expert;
        uint64_t key = 0;
        bool cache = false;
        // A prediction has no caller waiting for a lease: it fills the cache
        // for a later demand. Its completion is not handed to anyone.
        bool prediction = false;
        std::promise<ExpertLease> done;
    };
    std::vector<ExpertLayer> layers;
    std::vector<std::shared_ptr<ReadSource>> sources;
    std::vector<Slot> slots;
    std::map<uint64_t, size_t> cache;
    // Reverse of `cache`: the key each slot holds, or UINT64_MAX. Eviction used to
    // scan the whole map to find the key that owned a victim slot, which is the
    // same O(entries) cost the slot index removed from selection.
    std::vector<uint64_t> slot_key;
    std::map<uint64_t, size_t> loading;
    size_t cache_slots = 0;
    size_t cache_reserved = 0;
    // Byte budget (R04). Zero means "entries only", the older behaviour.
    size_t cache_bytes = 0;
    // Payload of the entries now resident, and payload admitted for loads still
    // in flight. Their sum is what the byte budget bounds.
    size_t cache_payload_bytes = 0;
    size_t cache_payload_reserved = 0;
    // O(1) selection over the same slots: free list per size class, a global
    // LRU list and one LRU list per layer. Every transition below updates it, so
    // admission never scans all slots or the whole cache map.
    SlotIndex index;
    bool layer_partitioned = false;
    // Per-layer quota for the partitioned policy: the persistent budget split
    // as evenly as possible, so the quotas sum to exactly cache_slots and no
    // layer can be starved or overrun.
    std::vector<uint32_t> layer_quota, layer_cached, layer_reserved;
    uint64_t clock = 0;
    mutable ExpertCacheStats stats;
    std::deque<Job> queue;
    std::mutex mutex;
    std::condition_variable ready;
    std::condition_variable loaded;   // a load finished (loading entry erased)
    bool stopping = false;
    // Route capture (logical demands) and cache-event capture are separate
    // streams of records: one is the model's demand, the other is what the
    // cache and reader did about it.
    bool tracing = false;
    size_t trace_cap = 0;
    std::vector<uint64_t> trace;
    uint32_t route_phase = 0;
    uint32_t predict_ahead = 0;
    size_t predict_reserve_slots = 1;
    bool predict_evict = false;
    // Keys that were admitted by a prediction and have not been used yet.
    std::set<uint64_t> predicted;
    bool event_tracing = false;
    size_t event_cap = 0;
    std::vector<uint64_t> events;
    uint64_t event_sequence = 0;
    std::set<uint64_t> distinct_demands;
    size_t distinct_cap = 1U << 20;
    Profile* profile = nullptr;
    size_t batch_requests = 0;
    std::shared_ptr<ReadSource> pack, pack2;
    std::vector<std::shared_ptr<ReadSource>> extra_packs;   // workers 2, 3, ...
    std::vector<uint64_t> pack_offsets, pack_strides;

    void event(uint32_t layer, uint32_t expert, CacheEvent kind) {
        if (event_tracing && events.size() < event_cap)
            events.push_back(pack_cache_event(layer, expert, kind, ++event_sequence));
    }
    void tick(const char* name) { if (profile) profile->count(name); }
};
struct ExpertStream::Workers { std::vector<std::thread> threads; };

ExpertCacheStats ExpertStream::cache_stats() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    ExpertCacheStats result = state_->stats;
    result.entries = state_->cache.size();
    // Outcomes are disjoint and ordered: a prediction that a demand used is a
    // hit, one cancelled before running is a cancellation, the rest are unused.
    const uint64_t claimed = state_->stats.prediction_hits + state_->stats.prediction_canceled;
    result.prediction_unused = state_->stats.prediction_submitted > claimed
        ? state_->stats.prediction_submitted - claimed
        : 0;
    result.cache_payload_bytes = state_->cache_payload_bytes;
    result.selection_steps = state_->index.selection_steps();
    return result;
}

ExpertLease::ExpertLease(std::shared_ptr<ExpertStreamState> s, size_t slot, uint32_t layer, uint32_t expert)
    : state_(std::move(s)), slot_(slot), layer_(layer), expert_(expert) {}
ExpertLease::~ExpertLease() { release(); }
ExpertLease::ExpertLease(ExpertLease&& other) noexcept
    : state_(std::move(other.state_)), slot_(other.slot_), layer_(other.layer_), expert_(other.expert_) {}
ExpertLease& ExpertLease::operator=(ExpertLease&& other) noexcept {
    if (this != &other) {
        release(); state_ = std::move(other.state_); slot_ = other.slot_; layer_ = other.layer_; expert_ = other.expert_;
    }
    return *this;
}
void ExpertLease::release() noexcept {
    if (!state_) return;
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        auto& slot = state_->slots[slot_];
        slot.busy = false;
        // A cache hit was pinned in the index; a demand read that is still in
        // flight has to become free again. A completed demand read is resident
        // and unpinned by the worker before the lease is handed out.
        if (state_->index.resident(slot_)) state_->index.unpin(slot_, layer_);
        else state_->index.give_free(slot_);
    }
    state_.reset();
}
const void* ExpertLease::data() const {
    require(bool(state_), "empty expert lease"); return state_->slots[slot_].memory.data;
}
size_t ExpertLease::bytes() const {
    require(bool(state_), "empty expert lease"); return expert_stage_bytes(state_->layers[layer_]);
}
size_t ExpertLease::slot() const { require(bool(state_), "empty expert lease"); return slot_; }
const ExpertSpan& ExpertLease::role(size_t index) const {
    require(bool(state_) && index < 3, "invalid expert role"); return state_->layers[layer_].roles[index];
}
size_t ExpertLease::role_offset(size_t index) const {
    require(bool(state_) && index < 3, "invalid expert role"); return offsets(state_->layers[layer_])[index];
}

ExpertStream::ExpertStream(std::vector<ExpertLayer> layers, std::vector<std::shared_ptr<ReadSource>> sources,
                           ExpertStreamConfig config)
    : state_(std::make_shared<ExpertStreamState>()), workers_(std::make_unique<Workers>()) {
    require(!layers.empty() && layers.size() <= 512 && !sources.empty() && sources.size() <= 16,
            "invalid expert stream layer/source count");
    require(config.slots > 0 && config.slots <= 8192 && config.workers > 0 && config.workers <= 32 &&
            config.workers <= config.slots && config.cache_slots <= config.slots,
            "invalid expert stream slot/worker/cache count");
    for (const auto& source : sources) require(bool(source), "null expert source");
    size_t largest = 0;
    for (const auto& layer : layers) {
        require(layer.experts > 0 && layer.experts <= 4096, "invalid expert count");
        for (const auto& role : layer.roles) {
            require(role.shard < sources.size() && role.bytes > 0 && role.columns > 0 && role.rows > 0 && role.row_bytes > 0,
                    "invalid expert span");
            require(uint64_t(role.rows) * role.row_bytes == role.bytes, "expert span row size mismatch");
            require(role.expert_stride() >= role.bytes, "expert span stride is shorter than one expert");
            const uint64_t size = sources[role.shard]->info().size;
            // The last expert's copy must end inside the source: (experts - 1)
            // strides plus one role. A fused tensor's stride covers its sibling
            // role, so this is the only correct bound.
            const uint64_t reach = uint64_t(role.expert_stride()) * (layer.experts - 1) + role.bytes;
            require(role.offset <= size && reach <= size - role.offset, "expert span outside source");
        }
        largest = std::max(largest, expert_stage_bytes(layer));
    }
    require(largest <= config.max_stage_bytes, "expert staging exceeds memory budget");
    // Size classes: one per distinct layer payload, largest first, until the
    // slot budget runs out. A layer whose size is not represented uses the
    // smallest class that still fits it.
    std::vector<size_t> sizes;
    for (const auto& layer : layers) sizes.push_back(expert_stage_bytes(layer));
    std::sort(sizes.begin(), sizes.end(), std::greater<size_t>());
    sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
    std::vector<ExpertSlotClass> classes = config.classes;
    if (classes.empty()) {
        size_t remaining = config.slots;
        for (size_t size : sizes) {
            if (!remaining) break;
            // At least one slot per class, then distribute the rest to the
            // largest class (most layers, most demand).
            classes.push_back({size, 1});
            --remaining;
        }
        if (!classes.empty()) classes.front().slots += uint32_t(remaining);
        if (classes.empty()) classes.push_back({largest, uint32_t(config.slots)});
    }
    size_t class_slots = 0;
    for (const auto& entry : classes) {
        require(entry.bytes > 0 && entry.slots > 0, "invalid expert staging size class");
        class_slots = add(class_slots, entry.slots);
    }
    // Explicit classes are an operator choice; an external memory vector still
    // requires exactly one entry per slot.
    require(config.memory.empty() || config.memory.size() == class_slots,
            "external stage slot count mismatch");
    require(class_slots > 0 && class_slots <= 8192, "invalid staging slot count");
    // The largest class must still fit every layer, or a layer has no slot that
    // can hold it.
    size_t best_class = 0;
    for (const auto& entry : classes) best_class = std::max(best_class, entry.bytes);
    require(best_class >= largest, "no staging class can hold the largest expert layer");
    size_t admitted = 0;
    size_t index = 0;
    for (const auto& entry : classes) {
        for (uint32_t n = 0; n < entry.slots; ++n, ++index) {
            StageMemory memory;
            if (config.memory.empty()) {
                auto bytes = std::make_shared<std::vector<uint8_t>>(entry.bytes);
                memory = {bytes, bytes->data(), bytes->size()};
            } else memory = config.memory[index];
            require(memory.owner && memory.data && memory.bytes >= entry.bytes, "invalid external stage memory");
            admitted = add(admitted, memory.bytes);
            require(admitted <= config.max_stage_bytes, "external stage memory exceeds budget");
            const uintptr_t start = reinterpret_cast<uintptr_t>(memory.data);
            require(start <= UINTPTR_MAX - memory.bytes, "external stage address overflow");
            for (const auto& slot : state_->slots) {
                const uintptr_t previous = reinterpret_cast<uintptr_t>(slot.memory.data);
                require(start + memory.bytes <= previous || previous + slot.memory.bytes <= start,
                        "external stage slots overlap");
            }
            const size_t capacity = memory.bytes;
            state_->slots.push_back({std::move(memory), capacity, 0, false, false, 0});
        }
    }
    state_->slot_key.assign(state_->slots.size(), UINT64_MAX);
    state_->stats.arena_bytes = admitted;
    state_->stats.classes = classes.size();
    {
        std::vector<size_t> capacities;
        capacities.reserve(state_->slots.size());
        for (const auto& slot : state_->slots) capacities.push_back(slot.capacity);
        state_->index.configure(std::move(capacities), layers.size());
    }
    state_->layers = std::move(layers); state_->sources = std::move(sources);
    state_->cache_slots = config.cache_slots;
    state_->cache_bytes = config.cache_bytes;
    state_->predict_ahead = config.predict_ahead;
    state_->predict_reserve_slots = config.predict_reserve_slots ? config.predict_reserve_slots : 1;
    state_->predict_evict = config.predict_evict;
    state_->profile = config.profile;
    require(!config.layer_partitioned || config.cache_slots >= state_->layers.size(),
            "layer-partitioned cache needs one slot per layer");
    state_->layer_partitioned = config.layer_partitioned;
    if (config.layer_partitioned) {
        // Split the persistent budget evenly: the first `remainder` layers get
        // one extra entry. The quotas sum to cache_slots, so the reservation and
        // entry invariants are unchanged and every layer gets its floor.
        const size_t layers = state_->layers.size();
        const size_t base = config.cache_slots / layers;
        const size_t extra = config.cache_slots % layers;
        state_->layer_quota.resize(layers);
        for (size_t i = 0; i < layers; ++i)
            state_->layer_quota[i] = uint32_t(base + (i < extra ? 1 : 0));
        state_->layer_cached.assign(layers, 0);
        state_->layer_reserved.assign(layers, 0);
    }
    // Batch mode (io_depth): a worker takes up to batch_jobs queued jobs and
    // reads all of their role spans with one read_batch call per source. With
    // batch_requests == 0 every job is read on its own, role by role, exactly
    // as before.
    const size_t batch_jobs = config.batch_requests >= 3 ? config.batch_requests / 3 : 1;
    const bool batched = config.batch_requests > 0;
    state_->batch_requests = config.batch_requests;
    if (config.pack) {
        require(config.pack_offsets.size() == state_->layers.size() &&
                config.pack_strides.size() == state_->layers.size(), "expert pack layout does not match the layers");
        for (size_t l = 0; l < state_->layers.size(); ++l) {
            const auto& layer = state_->layers[l];
            require(config.pack_strides[l] >= expert_stage_bytes(layer), "expert pack stride shorter than a slot");
            const uint64_t end = config.pack_offsets[l] + config.pack_strides[l] * (layer.experts - 1) +
                                 expert_stage_bytes(layer);
            require(end <= config.pack->info().size, "expert pack shorter than its layout");
        }
        state_->pack = config.pack;
        if (config.pack2) {
            require(config.pack2->info().size == config.pack->info().size, "second expert pack differs in size");
            state_->pack2 = config.pack2;
        }
        for (const auto& extra : config.extra_packs) {
            require(extra && extra->info().size == config.pack->info().size, "extra expert pack differs in size");
            state_->extra_packs.push_back(extra);
        }
        state_->pack_offsets = config.pack_offsets;
        state_->pack_strides = config.pack_strides;
    }
    try {
        for (unsigned i = 0; i < config.workers; ++i)
            workers_->threads.emplace_back([s = state_, batch_jobs, batched, worker = i] {
            std::vector<ExpertStreamState::Job> jobs;
            std::vector<std::vector<ReadRequest>> per_source;
            for (;;) {
                jobs.clear();
                {
                    std::unique_lock<std::mutex> lock(s->mutex);
                    s->ready.wait(lock, [&] { return s->stopping || !s->queue.empty(); });
                    if (s->queue.empty()) return;
                    do {
                        jobs.push_back(std::move(s->queue.front()));
                        s->queue.pop_front();
                    } while (jobs.size() < batch_jobs && !s->queue.empty());
                    for (const auto& job : jobs) {
                        ++s->stats.read_started;
                        s->event(job.layer, job.expert, CacheEvent::read_started);
                        s->tick("expert.read_started");
                    }
                    if (batched) ++s->stats.read_batches;
                }
                std::exception_ptr failure;
                const auto read_start = std::chrono::steady_clock::now();
                try {
                    // With a pack, slot k reads one image; source index
                    // sources.size() stands for the pack.
                    per_source.assign(s->sources.size() + (s->pack ? 1 : 0), {});
                    for (auto& job : jobs) {
                        const auto& layer = s->layers[job.layer];
                        auto* destination = static_cast<uint8_t*>(s->slots[job.slot].memory.data);
                        if (s->pack) {
                            // The image already holds the zero padding.
                            per_source.back().push_back(
                                {s->pack_offsets[job.layer] + uint64_t(job.expert) * s->pack_strides[job.layer],
                                 expert_stage_bytes(layer), destination});
                            continue;
                        }
                        const auto at = offsets(layer);
                        // Deterministic zero padding permits uint32 shader loads at a role's tail.
                        std::memset(destination, 0, expert_stage_bytes(layer));
                        for (size_t role = 0; role < 3; ++role) {
                            const auto& span = layer.roles[role];
                            per_source[span.shard].push_back(
                                {span.offset + uint64_t(job.expert) * span.expert_stride(), span.bytes,
                                 destination + at[role]});
                        }
                    }
                    for (size_t k = 0; k < per_source.size(); ++k) {
                        auto& requests = per_source[k];
                        if (requests.empty()) continue;
                        ReadSource& source = k < s->sources.size() ? *s->sources[k]
                                           : (worker == 1 && s->pack2 ? *s->pack2
                                              : worker >= 2 && worker - 2 < s->extra_packs.size()
                                                  ? *s->extra_packs[worker - 2] : *s->pack);
                        if (batched) source.read_batch(requests.data(), requests.size());
                        else for (auto& r : requests) source.read_exact(r.offset, r.size, r.buffer);
                    }
                } catch (...) {
                    failure = std::current_exception();
                }
                const double service_s =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - read_start).count();
                for (auto& job : jobs) {
                    if (failure) {
                        { std::lock_guard<std::mutex> lock(s->mutex);
                          s->loading.erase(job.key);
                          s->loaded.notify_all();
                          s->slots[job.slot].busy = false;
                          s->slots[job.slot].cached = false;
                          ++s->stats.read_failed;
                          s->event(job.layer, job.expert, CacheEvent::read_failed);
                          if (job.cache && s->cache_reserved) --s->cache_reserved;
                          if (job.cache && s->cache_payload_reserved) {
                              const size_t payload = expert_stage_bytes(s->layers[job.layer]);
                              s->cache_payload_reserved -= std::min(s->cache_payload_reserved, payload);
                          }
                          if (job.cache && job.layer < s->layer_reserved.size() && s->layer_reserved[job.layer])
                              --s->layer_reserved[job.layer];
                          if (job.cache) {
                          s->cache.erase(job.key);
                          if (job.slot < s->slot_key.size()) s->slot_key[job.slot] = UINT64_MAX;
                      }
                          s->index.give_free(job.slot);
                          if (job.prediction) ++s->stats.prediction_failed; }
                        if (!job.prediction) job.done.set_exception(failure);
                        continue;
                    }
                    const auto& layer = s->layers[job.layer];
                    {
                        std::lock_guard<std::mutex> lock(s->mutex);
                        s->loading.erase(job.key);
                        s->loaded.notify_all();
                        // A completed read is the only place read bytes and a
                        // completed miss are counted.
                        ++s->stats.read_completed;
                        // A prediction is not a demand miss: its bytes are
                        // reported against the prediction, and only a real
                        // admitted miss counts as miss bytes. Otherwise a hint
                        // would look like a cache failure in every receipt.
                        if (job.prediction) s->stats.prediction_bytes += expert_stage_bytes(layer);
                        else s->stats.miss_bytes += expert_stage_bytes(layer);
                        // Reader-thread busy time is counted once per batch; every
                        // job in it waited the whole batch, which is its latency.
                        if (&job == &jobs.front()) s->stats.service_s += service_s;
                        ++s->stats.service_calls;
                        s->event(job.layer, job.expert, CacheEvent::read_completed);
                        if (job.cache) {
                            s->cache[job.key] = job.slot;
                            s->slot_key[job.slot] = job.key;
                            s->slots[job.slot].cached = true;
                            s->slots[job.slot].payload = expert_stage_bytes(layer);
                            // Resident. A demand read hands its caller a lease
                            // immediately, so the slot is pinned until that lease
                            // is released; a prediction has no caller and stays
                            // evictable at once.
                            s->index.add_resident(job.slot, job.layer);
                            if (!job.prediction) s->index.pin(job.slot);
                            if (s->cache_reserved) --s->cache_reserved;
                            if (s->cache_payload_reserved)
                                s->cache_payload_reserved -= std::min(s->cache_payload_reserved,
                                                                      s->slots[job.slot].payload);
                            s->cache_payload_bytes += s->slots[job.slot].payload;
                            if (job.layer < s->layer_reserved.size()) {
                                if (s->layer_reserved[job.layer]) --s->layer_reserved[job.layer];
                                ++s->layer_cached[job.layer];
                            }
                        } else {
                            s->slots[job.slot].cached = false;
                        }
                        if (s->profile) s->profile->latency("expert.service_s", service_s);
                    }
                    if (job.prediction) {
                        // A prediction's bytes stay in the cache; the slot is
                        // released for the next demand immediately. Only a
                        // *cacheable* prediction is resident for that demand;
                        // a transient one is just a read that warmed nothing.
                        std::lock_guard<std::mutex> lock(s->mutex);
                        ++s->stats.prediction_completed;
                        s->slots[job.slot].busy = false;
                        if (!job.cache) {
                            s->slots[job.slot].cached = false;
                            s->slots[job.slot].payload = 0;
                            s->index.give_free(job.slot);
                        }
                    } else {
                        job.done.set_value(ExpertLease(s, job.slot, job.layer, job.expert));
                    }
                }
            }
        });
    } catch (...) { shutdown(); throw; }
}
ExpertStream::~ExpertStream() { shutdown(); }
bool ExpertStream::try_submit(uint32_t layer, uint32_t expert, std::future<ExpertLease>& result) {
    auto& s = *state_;
    require(layer < s.layers.size() && expert < s.layers[layer].experts, "expert request outside plan");
    std::unique_lock<std::mutex> lock(s.mutex);
    require(!s.stopping, "expert stream is stopped");
    const uint64_t key = (uint64_t(layer) << 32) | expert;
    ++s.stats.lookups;
    s.event(layer, expert, CacheEvent::lookup);
    const auto hit = s.cache.find(key);
    if (hit != s.cache.end()) {
        if (hit->second >= s.slots.size() || !s.index.evictable(hit->second)) return false;
        const size_t slot = hit->second;
        s.slots[slot].busy = true;
        s.slots[slot].last_use = ++s.clock;
        s.index.pin(slot);
        ++s.stats.hits;
        ++s.stats.ready_hits;
        // A predicted entry that a real demand now uses is a prediction hit;
        // it is still a cache hit for the demand.
        if (s.predicted.count(key)) {
            s.predicted.erase(key);
            ++s.stats.prediction_hits;
        }
        s.event(layer, expert, CacheEvent::ready_hit);
        // Bytes the hit avoided reading, so a receipt can report avoided read
        // volume rather than only an entry count.
        s.stats.hit_bytes += expert_stage_bytes(s.layers[layer]);
        auto promise = std::make_shared<std::promise<ExpertLease>>();
        auto future = promise->get_future();
        promise->set_value(ExpertLease(state_, slot, layer, expert));
        lock.unlock();
        result = std::move(future);
        return true;
    }
    // A concurrent request for the same uncached expert must not allocate a
    // second slot or perform a duplicate read. It may retry after this load.
    if (s.loading.find(key) != s.loading.end()) {
        ++s.stats.pending_joins;
        s.event(layer, expert, CacheEvent::pending_join);
        return false;
    }
    size_t slot = SIZE_MAX;
    bool cacheable = false;
    const size_t payload = expert_stage_bytes(s.layers[layer]);
    // Best fit comes from the index: the smallest free class that can hold this
    // layer, without scanning the slot array.
    const auto free_transient = [&]() -> size_t { return s.index.take(payload); };
    // Byte budget: a persistent entry is admitted only when its payload fits
    // alongside the entries and reservations already made. Without this a byte
    // budget could be exceeded by entries that individually fit their slot.
    const bool byte_room = !s.cache_bytes ||
        s.cache_payload_bytes + s.cache_payload_reserved + payload <= s.cache_bytes;
    // Oldest unreferenced entry of one layer that can hold this payload, from
    // that layer's LRU list. A victim smaller than the demand would be written
    // past its allocation, so the size class is part of the victim test.
    const auto oldest_of = [&](uint32_t owner) -> size_t { return s.index.victim(true, owner, payload); };
    const auto evict = [&](size_t victim) {
        // The key is recorded next to the slot, so eviction is not a map scan.
        if (victim < s.slot_key.size() && s.slot_key[victim] != UINT64_MAX) {
            const uint64_t key = s.slot_key[victim];
            const uint32_t owner = uint32_t(key >> 32);
            s.event(owner, uint32_t(key & 0xffffffffu), CacheEvent::evicted);
            s.cache.erase(key);
            s.slot_key[victim] = UINT64_MAX;
            if (owner < s.layer_cached.size() && s.layer_cached[owner]) --s.layer_cached[owner];
        }
        s.cache_payload_bytes -= std::min(s.cache_payload_bytes, s.slots[victim].payload);
        s.slots[victim].payload = 0;
        s.slots[victim].cached = false;
        // The index takes the slot out of both LRU lists and marks it in flight,
        // which is what the new occupant is about to be.
        s.index.evict(victim);
    };
    if (s.layer_partitioned) {
        // The layer owns at most its quota. Below it, take a free transient
        // slot; at it, replace this layer's own LRU. A layer can therefore never
        // evict another layer's entry, and an underfilled layer cannot be
        // crowded out by an early one.
        const uint32_t held = s.layer_cached[layer] + s.layer_reserved[layer];
        if (held < s.layer_quota[layer] && byte_room) {
            slot = free_transient();
            if (slot != SIZE_MAX) {
                cacheable = true;
                ++s.layer_reserved[layer];
                ++s.cache_reserved;
                s.cache_payload_reserved += payload;
            }
        }
        if (slot == SIZE_MAX) {
            const size_t victim = oldest_of(layer);
            // Replacing this layer's own entry frees its payload, so the budget
            // is checked against the post-eviction figure without mutating it.
            const bool fits_after = victim == SIZE_MAX || !s.cache_bytes ||
                s.cache_payload_bytes - std::min(s.cache_payload_bytes, s.slots[victim].payload) +
                    s.cache_payload_reserved + payload <= s.cache_bytes;
            if (victim != SIZE_MAX && fits_after) {
                evict(victim);
                slot = victim;
                cacheable = true;
                ++s.stats.evictions;
                ++s.layer_reserved[layer];
                ++s.cache_reserved;
                s.cache_payload_reserved += payload;
            }
        }
    } else {
        // Prefer a transient slot while the cache still has reserved capacity.
        if (s.cache_slots && byte_room && s.cache.size() + s.cache_reserved < s.cache_slots) {
            slot = free_transient();
            if (slot != SIZE_MAX) { cacheable = true; ++s.cache_reserved; s.cache_payload_reserved += payload; }
        }
        // Full cache: replace an unreferenced LRU entry even if a transient slot
        // happened to be free. The demand miss must be retained.
        if (slot == SIZE_MAX && s.cache_slots) {
            const size_t best = s.index.victim(false, 0, payload);
            if (best != SIZE_MAX) {
                // The victim's payload is freed by the eviction, so the budget is
                // checked against the post-eviction figure.
                const bool fits = !s.cache_bytes ||
                    s.cache_payload_bytes - std::min(s.cache_payload_bytes, s.slots[best].payload) +
                        s.cache_payload_reserved + payload <= s.cache_bytes;
                if (fits) {
                    evict(best);
                    slot = best;
                    cacheable = true;
                    ++s.stats.evictions;
                    ++s.cache_reserved;
                    s.cache_payload_reserved += payload;
                }
            }
        }
    }
    // All persistent slots are pinned or full: use an unused transient slot
    // for demand without promising retention.
    if (slot == SIZE_MAX) slot = free_transient();
    // A slot taken from the index is already in flight; a victim taken above is
    // too. Nothing else to record until the read completes.
    if (slot == SIZE_MAX) {
        // Refused before any read: this is backpressure, not a miss. No byte,
        // miss or route accounting is touched, so a retry cannot duplicate it.
        ++s.stats.admission_backpressure;
        s.event(layer, expert, CacheEvent::backpressure);
        return false;
    }
    ExpertStreamState::Job job;
    job.slot = slot;
    job.layer = layer;
    job.expert = expert;
    job.key = key;
    job.cache = cacheable;
    ++s.stats.admission_success;
    ++s.stats.misses;
    s.stats.requested_bytes += expert_stage_bytes(s.layers[layer]);
    s.event(layer, expert, CacheEvent::admitted);
    s.slots[slot].busy = true;
    s.slots[slot].last_use = ++s.clock;
    s.loading[key] = slot;
    auto future = job.done.get_future();
    // Demand reads go ahead of queued predictions, which only use reader time
    // that no routed expert is waiting for. Demand order is kept.
    const auto first_prediction = std::find_if(s.queue.begin(), s.queue.end(),
                                               [](const ExpertStreamState::Job& j) { return j.prediction; });
    s.queue.insert(first_prediction, std::move(job));
    s.stats.peak_queue_depth = std::max<uint64_t>(s.stats.peak_queue_depth, s.queue.size());
    lock.unlock();
    result = std::move(future);
    s.ready.notify_one();
    return true;
}

bool ExpertStream::is_loading(uint32_t layer, uint32_t expert) const {
    auto& s = *state_;
    std::lock_guard<std::mutex> lock(s.mutex);
    return s.loading.count((uint64_t(layer) << 32) | expert) != 0;
}
void ExpertStream::wait_loaded(uint32_t layer, uint32_t expert) {
    auto& s = *state_;
    const uint64_t key = (uint64_t(layer) << 32) | expert;
    std::unique_lock<std::mutex> lock(s.mutex);
    s.loaded.wait(lock, [&] { return s.stopping || !s.loading.count(key); });
}
const void* ExpertStream::peek(uint32_t layer, uint32_t expert) const {
    auto& s = *state_;
    std::lock_guard<std::mutex> lock(s.mutex);
    const auto hit = s.cache.find((uint64_t(layer) << 32) | expert);
    if (hit == s.cache.end() || hit->second >= s.slots.size() || !s.index.evictable(hit->second)) return nullptr;
    return s.slots[hit->second].memory.data;
}

void ExpertStream::shutdown() {
    if (!workers_) return;
    auto& s = *state_;
    {
        std::lock_guard<std::mutex> lock(s.mutex); s.stopping = true;
        for (auto& job : s.queue) {
            s.slots[job.slot].busy = false;
            ++s.stats.cancellations;
            s.event(job.layer, job.expert, CacheEvent::canceled);
            if (job.cache && s.cache_payload_reserved) {
                const size_t payload = expert_stage_bytes(s.layers[job.layer]);
                s.cache_payload_reserved -= std::min(s.cache_payload_reserved, payload);
            }
            if (job.prediction) { ++s.stats.prediction_canceled; continue; }
            if (job.cache && s.cache_reserved) --s.cache_reserved;
            job.done.set_exception(std::make_exception_ptr(std::runtime_error("expert read canceled during shutdown")));
        }
        s.queue.clear();
        s.loading.clear();
        s.cache_reserved = 0;
        s.cache_payload_bytes = 0;
        s.cache_payload_reserved = 0;
        s.cache.clear();
        std::fill(s.slot_key.begin(), s.slot_key.end(), UINT64_MAX);
        std::fill(s.layer_cached.begin(), s.layer_cached.end(), 0);
        std::fill(s.layer_reserved.begin(), s.layer_reserved.end(), 0);
        for (auto& slot : s.slots) { slot.cached = false; slot.busy = false; }
        s.index.clear();
    }
    s.loaded.notify_all();
    s.ready.notify_all();
    for (auto& thread : workers_->threads) if (thread.joinable()) thread.join();
    workers_.reset();
}
size_t ExpertStream::capacity() const { return state_->slots.size(); }

void ExpertStream::record_routes(uint32_t layer, const uint32_t* experts, uint32_t count, uint32_t phase,
                                 const uint32_t* ranks) {
    auto& s = *state_;
    require(layer < s.layers.size() && count && experts, "invalid logical route record");
    require(phase <= kPhaseMask, "invalid route phase");
    std::lock_guard<std::mutex> lock(s.mutex);
    // Logical routes are captured once, here, whatever the cache does later.
    for (uint32_t i = 0; i < count; ++i) {
        require(experts[i] < s.layers[layer].experts, "logical route expert outside plan");
        const uint64_t key = (uint64_t(layer) << 32) | experts[i];
        ++s.stats.logical_routes;
        if (s.distinct_demands.size() < s.distinct_cap && s.distinct_demands.insert(key).second)
            ++s.stats.distinct_demands;
        if (s.tracing && s.trace.size() < s.trace_cap)
            s.trace.push_back(pack_logical_route(layer, experts[i], ranks ? ranks[i] : 0, phase));
    }
}

uint32_t ExpertStream::predict(uint32_t layer, const uint32_t* experts, uint32_t count) {
    auto& s = *state_;
    require(layer < s.layers.size() && experts && count, "invalid prediction");
    std::unique_lock<std::mutex> lock(s.mutex);
    if (!s.predict_ahead || s.stopping) return 0;
    // Free capacity comes from the index, so a prediction never scans the arena.
    size_t free_slots = s.index.free_count();
    uint32_t started = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t expert = experts[i];
        if (expert >= s.layers[layer].experts) continue;
        const uint64_t key = (uint64_t(layer) << 32) | expert;
        if (s.cache.count(key) || s.loading.count(key)) continue;
        const size_t payload = expert_stage_bytes(s.layers[layer]);
        size_t slot = SIZE_MAX;
        bool cacheable = false;
        // A free slot first, keeping predict_reserve_slots free for demand.
        if (free_slots > s.predict_reserve_slots) {
            slot = s.index.take(payload);
            if (slot != SIZE_MAX &&
                s.cache_slots && s.cache.size() + s.cache_reserved < s.cache_slots &&
                (!s.cache_bytes || s.cache_payload_bytes + s.cache_payload_reserved + payload <= s.cache_bytes) &&
                (!s.layer_partitioned || s.layer_cached[layer] + s.layer_reserved[layer] < s.layer_quota[layer])) {
                cacheable = true;
                ++s.cache_reserved;
                s.cache_payload_reserved += payload;
                if (s.layer_partitioned) ++s.layer_reserved[layer];
            }
            if (slot != SIZE_MAX) --free_slots;
        }
        // A full global cache: replace its least recently used unreferenced
        // entry, as a demand miss does. (A prediction never evicts under the
        // partitioned policy.)
        if (slot == SIZE_MAX && !s.layer_partitioned && s.cache_slots && s.predict_evict) {
            const size_t best = s.index.victim(false, 0, payload);
            if (best != SIZE_MAX) {
                const bool fits = !s.cache_bytes ||
                    s.cache_payload_bytes - std::min(s.cache_payload_bytes, s.slots[best].payload) +
                        s.cache_payload_reserved + payload <= s.cache_bytes;
                if (fits) {
                    if (best < s.slot_key.size() && s.slot_key[best] != UINT64_MAX) {
                        const uint64_t key = s.slot_key[best];
                        const uint32_t owner = uint32_t(key >> 32);
                        s.event(owner, uint32_t(key & 0xffffffffu), CacheEvent::evicted);
                        s.predicted.erase(key);
                        s.cache.erase(key);
                        s.slot_key[best] = UINT64_MAX;
                        if (owner < s.layer_cached.size() && s.layer_cached[owner]) --s.layer_cached[owner];
                    }
                    s.cache_payload_bytes -= std::min(s.cache_payload_bytes, s.slots[best].payload);
                    s.slots[best].payload = 0;
                    s.slots[best].cached = false;
                    s.index.evict(best);
                    ++s.stats.evictions;
                    slot = best;
                    cacheable = true;
                    ++s.cache_reserved;
                    s.cache_payload_reserved += payload;
                }
            }
        }
        if (slot == SIZE_MAX) break;
        ExpertStreamState::Job job;
        job.slot = slot;
        job.layer = layer;
        job.expert = expert;
        job.key = key;
        job.cache = cacheable;
        job.prediction = true;
        s.slots[slot].busy = true;
        s.slots[slot].last_use = ++s.clock;
        s.loading[key] = slot;
        s.queue.push_back(std::move(job));
        ++started;
        ++s.stats.prediction_submitted;
        s.predicted.insert(key);
        s.stats.peak_queue_depth = std::max<uint64_t>(s.stats.peak_queue_depth, s.queue.size());
    }
    if (!started) return 0;
    const uint32_t result = started;
    lock.unlock();
    s.ready.notify_all();
    return result;
}

void ExpertStream::cancel_predictions() {
    auto& s = *state_;
    std::lock_guard<std::mutex> lock(s.mutex);
    std::deque<ExpertStreamState::Job> kept;
    for (auto& job : s.queue) {
        if (!job.prediction) { kept.push_back(std::move(job)); continue; }
        s.loading.erase(job.key);
        s.slots[job.slot].busy = false;
        s.index.give_free(job.slot);
        ++s.stats.prediction_canceled;
        if (job.cache) {
            if (s.cache_reserved) --s.cache_reserved;
            const size_t payload = expert_stage_bytes(s.layers[job.layer]);
            s.cache_payload_reserved -= std::min(s.cache_payload_reserved, payload);
            if (job.layer < s.layer_reserved.size() && s.layer_reserved[job.layer]) --s.layer_reserved[job.layer];
        }
    }
    s.queue.swap(kept);
    s.loaded.notify_all();
}

void ExpertStream::set_profile(Profile* profile) {
    auto& s = *state_;
    std::lock_guard<std::mutex> lock(s.mutex);
    s.profile = profile;
}

void ExpertStream::set_route_phase(uint32_t phase) {
    auto& s = *state_;
    require(phase <= kPhaseMask, "invalid route phase");
    std::lock_guard<std::mutex> lock(s.mutex);
    s.route_phase = phase;
}

void ExpertStream::start_route_trace(size_t max_entries) {
    auto& s = *state_;
    std::lock_guard<std::mutex> lock(s.mutex);
    s.trace.clear();
    s.trace.reserve(std::min<size_t>(max_entries, 1U << 20));
    s.trace_cap = max_entries;
    s.tracing = max_entries != 0;
}

void ExpertStream::stop_route_trace() {
    auto& s = *state_;
    std::lock_guard<std::mutex> lock(s.mutex);
    s.tracing = false;
}

std::vector<uint64_t> ExpertStream::route_trace() const {
    auto& s = *state_;
    std::lock_guard<std::mutex> lock(s.mutex);
    return s.trace;
}

size_t ExpertStream::route_trace_size() const {
    auto& s = *state_;
    std::lock_guard<std::mutex> lock(s.mutex);
    return s.trace.size();
}

void ExpertStream::start_cache_event_trace(size_t max_entries) {
    auto& s = *state_;
    std::lock_guard<std::mutex> lock(s.mutex);
    s.events.clear();
    s.event_cap = max_entries ? max_entries : (1U << 18);
    s.events.reserve(std::min<size_t>(s.event_cap, 1U << 18));
    s.event_tracing = true;
    s.event_sequence = 0;
}

void ExpertStream::stop_cache_event_trace() {
    auto& s = *state_;
    std::lock_guard<std::mutex> lock(s.mutex);
    s.event_tracing = false;
}

std::vector<uint64_t> ExpertStream::cache_event_trace() const {
    auto& s = *state_;
    std::lock_guard<std::mutex> lock(s.mutex);
    return s.events;
}

size_t ExpertStream::cache_event_trace_size() const {
    auto& s = *state_;
    std::lock_guard<std::mutex> lock(s.mutex);
    return s.events.size();
}

void ExpertStream::validate() const {
    auto& s = *state_;
    std::lock_guard<std::mutex> lock(s.mutex);
    require(s.cache_reserved <= s.cache_slots, "cache reservations exceed cache slots");
    require(s.cache.size() + s.cache_reserved <= s.cache_slots, "cache entries plus reservations exceed slots");
    require(s.loading.size() <= s.slots.size(), "more in-flight loads than slots");
    // The selection index must describe the same slots the map and the flags do.
    s.index.validate();
    size_t index_resident = 0;
    for (size_t slot = 0; slot < s.slots.size(); ++slot)
        if (s.slots[slot].cached) { ++index_resident; require(s.index.resident(slot), "a cached slot is not resident in the index"); }
    require(index_resident == s.index.resident_count(), "the index's resident count differs from the slots");
    // The honest-accounting invariants: a refused admission can never have
    // produced a completed read, and no completed read can precede an admitted
    // request.
    require(s.stats.admission_success + s.stats.prediction_submitted >= s.stats.read_completed,
            "completed reads exceed admitted requests and predictions");
    require(s.stats.read_completed + s.stats.read_failed >= s.stats.read_started,
            "reader outcome counters do not cover the started reads");
    require(s.stats.read_completed <= s.stats.misses + s.stats.prediction_submitted,
            "completed reads exceed admitted misses and predictions");
    require(s.stats.miss_bytes <= s.stats.requested_bytes,
            "completed miss bytes exceed the requested bytes");
    require(s.stats.prediction_bytes <= s.stats.arena_bytes * 64 + s.stats.prediction_submitted,
            "prediction bytes are implausible");
    require(s.stats.ready_hits <= s.stats.hits, "ready hits exceed cache hits");
    require(s.cache_payload_bytes + s.cache_payload_reserved <=
                (s.cache_bytes ? s.cache_bytes : SIZE_MAX),
            "cache payload exceeds the byte budget");
    require(s.cache_reserved <= s.cache_slots, "cache reservations exceed cache slots");
    std::vector<bool> owned(s.slots.size(), false);
    std::vector<size_t> per_layer(s.layers.size(), 0);
    for (const auto& entry : s.cache) {
        const size_t slot = entry.second;
        require(slot < s.slots.size(), "cache entry references a missing slot");
        require(slot < s.slot_key.size() && s.slot_key[slot] == entry.first,
                "the reverse slot map disagrees with the cache");
        require(s.slots[slot].cached, "cache entry slot is not marked cached");
        require(!owned[slot], "two cache keys own one slot");
        owned[slot] = true;
        const uint32_t layer = uint32_t(entry.first >> 32);
        require(layer < s.layers.size(), "cache entry references a missing layer");
        ++per_layer[layer];
    }
    for (size_t i = 0; i < s.slots.size(); ++i)
        require(!s.slots[i].cached || owned[i], "cached slot is unreachable from the cache map");
    if (s.layer_partitioned) {
        // The quotas partition the persistent budget exactly: each layer has its
        // own allowance, they sum to cache_slots, and no layer may borrow
        // another's share.
        require(s.layer_quota.size() == s.layers.size(), "layer quota table is missing");
        uint64_t total = 0;
        for (size_t i = 0; i < s.layers.size(); ++i) {
            total += s.layer_quota[i];
            require(per_layer[i] <= s.layer_quota[i], "layer cache entries exceed the per-layer quota");
            require(s.layer_cached[i] == per_layer[i], "per-layer cache counter differs from the map");
            require(s.layer_cached[i] + s.layer_reserved[i] <= s.layer_quota[i],
                    "layer entries plus reservations exceed the per-layer quota");
        }
        require(total == s.cache_slots, "layer quotas do not partition the cache budget");
    }
}
} // namespace ps5_native
