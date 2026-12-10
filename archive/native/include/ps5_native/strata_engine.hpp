// SPDX-License-Identifier: MIT
#pragma once

#include "ps5_native/chat.hpp"
#include "ps5_native/mtp_drafter.hpp"
#include "ps5_native/profile.hpp"
#include "ps5_native/qwen4exp_session.hpp"
#include "ps5_native/sampler.hpp"
#include "ps5_native/speculation.hpp"
#include "ps5_native/tokenizer.hpp"

#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace ps5_native {

struct SpeculationOptions {
    // 0 disables the speculative path. Two drafters exist: the bounded suffix
    // matcher (always available) and the model's MTP block, which the engine
    // enables when a pack is loaded (`UseDrafter::mtp`).
    uint32_t max_draft_tokens = 0;
    uint32_t max_suffix_length = 8;
    uint32_t search_window = 4096;
    enum class UseDrafter { suffix, mtp };
    // `mtp` with no MTP pack loaded falls back to the suffix matcher, and the
    // response says so rather than silently changing the work done.
    UseDrafter drafter = UseDrafter::suffix;
    // How many trunk positions to warm the draft layer with at the start of a
    // request. The cells are the draft layer's context: a longer warm costs
    // prefill time, a shorter one costs draft acceptance. 0 uses the whole
    // prompt window the session holds.
    uint32_t mtp_warm_tokens = 0;
};

// Exact prefix reuse. When a request's token prompt extends a previously cached
// prompt, the session is restored to that checkpoint instead of preflighting the
// shared prefix again. Off by default: a checkpoint holds a full copy of the
// sequence state, so the feature is opt-in with an explicit byte cap and never
// changes the numbers, only the work done to reach them.
struct PrefixCacheOptions {
    bool enabled = false;
    // Upper bound on the cached checkpoint. A candidate larger than this is not
    // cached, so admission cannot silently reserve gigabytes of CPU memory.
    uint64_t max_bytes = 0;
};

struct GenerateOptions {
    uint32_t max_tokens = 128;
    ChatOptions chat;
    SamplingConfig sampling;
    bool seeded = false;
    std::vector<std::string> stop;
    SpeculationOptions speculation;
    // Opt-in exact prefix reuse. When the prompt extends the cached prefix, the
    // session restores that checkpoint and only the new suffix is evaluated.
    PrefixCacheOptions prefix_cache;
    // Opt-in logical route capture for this request: one record per expert the
    // router selected, captured before any cache interaction. This is the input
    // a retention study needs and it is not a read log. Zero disables it; the
    // cap bounds the response size.
    uint32_t route_trace_entries = 0;
    // Opt-in cache-event capture, bounded. Separate from the route trace so a
    // receipt can show a refused admission performed no read.
    uint32_t cache_event_entries = 0;
    // Profiling detail for this request. `unset` keeps the engine's configured
    // level, so a title-level setting is not silently overridden.
    enum class ProfileLevel { unset, off, counters, phases };
    ProfileLevel profile_level = ProfileLevel::unset;
    // R14: request-level approximate route policy. Zero/absent keeps the
    // title's setting; enabling it must be visible in the response's quality
    // label, so it is never silently applied.
    uint32_t route_tail_rank = 0;
    uint32_t route_entry_cap = 0;
    bool route_rank_fold = false;
    // Optional draft proposer override. Empty uses the bounded suffix drafter.
    // Tests substitute a fault-injected proposer here to exercise partial
    // rejection through the real engine, session and verifier; production
    // callers never set it.
    std::function<SuffixDraft(const std::vector<int32_t>& committed, uint32_t max_tokens,
                              uint32_t max_suffix_length, uint32_t search_window)> proposer;
    // Diagnostic only: keep sampling after EOS for sustained-token timing.
    // Ordinary chat leaves this false. Report it with every use.
    bool ignore_eos = false;
    // Optional live progress: prompt count after prefill, completion count
    // after each sampled token. Empty for the host tests and headless use.
    std::function<void()> on_prefill_start;
    std::function<void(uint32_t, uint32_t)> on_prefill;
    std::function<void(uint32_t)> on_token;
    // Incremental visible text for streaming responses. Each call receives bytes
    // that were not sent before. The engine withholds a trailing window that
    // could still become a stop string and never emits half of a UTF-8
    // character, so the concatenation of all calls equals `text` exactly.
    std::function<void(const std::string&)> on_text;
    // Polled before prefill and before each sampled token. A disconnected
    // client cancels at a safe token boundary.
    std::function<bool()> should_stop;
};

struct CapacityError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct GenerateResult {
    std::string text;
    uint32_t prompt_tokens = 0;
    uint32_t completion_tokens = 0;
    bool end = false;
    std::string stop_reason = "length"; // eos, length or cancel
    std::vector<int32_t> ids;
    double queue_s = 0;
    double encode_s = 0;
    double prefill_s = 0;
    double ttft_s = 0;
    double decode_s = 0;
    double total_s = 0;
    double prefill_tps = 0;
    double decode_tps = 0;
    uint64_t head_evaluations = 0;
    uint64_t dispatches = 0, submits = 0, waits = 0;
    double upload_s = 0, submit_s = 0, wait_s = 0, download_s = 0;
    uint64_t model_read_bytes = 0;
    // Wall time inside the model reader for this request. Distinct from the GPU
    // counters below: storage time can overlap GPU work (prefetch) but is never
    // the same quantity as upload/submit/wait/download.
    double storage_s = 0;
    // CPU-side trunk and output-head time. The decoder's remaining wall time is
    // then sampling, stop matching and bookkeeping, which the GPU counters and
    // storage_s cannot explain.
    //
    // These are NOT disjoint from storage_s: storage_s sums elapsed read calls
    // across the stream's workers, so reads overlapped with compute are counted
    // in both, and storage_s can exceed wall time. Use it as "time in the
    // reader", never as a blocked-I/O share of wall time.
    double trunk_s = 0, head_s = 0;
    // Bytes this request read from the MTP draft pack. The drafter has its own
    // sources, so model_read_bytes and the cache counters above do not include
    // them; a receipt that compares MTP off/on needs this term.
    uint64_t mtp_read_bytes = 0;
    uint64_t cache_hits = 0, cache_misses = 0, cache_evictions = 0, cache_entries = 0;
    // Bytes served from the expert cache and bytes actually read to complete a
    // miss (`cache_miss_bytes`), plus the bytes admitted misses requested
    // (`cache_requested_bytes`) so a short read is visible rather than implied.
    uint64_t cache_hit_bytes = 0, cache_miss_bytes = 0, cache_requested_bytes = 0;
    // Honest cache accounting (R02). A refused admission is `cache_backpressure`
    // and performed no read; it is never also a miss.
    uint64_t cache_lookups = 0, cache_ready_hits = 0, cache_pending_joins = 0;
    uint64_t cache_admission_success = 0, cache_backpressure = 0;
    uint64_t cache_read_started = 0, cache_read_completed = 0, cache_read_failed = 0;
    uint64_t cache_logical_routes = 0, cache_distinct_demands = 0;
    // R14: the effective route policy and what it dropped, so a receipt names
    // the quality mode instead of inferring it from speed.
    std::string route_policy = "full";
    uint64_t route_approximate_dropped = 0;
    uint64_t route_tail_skipped = 0;
    uint64_t cache_cancellations = 0, cache_peak_queue_depth = 0;
    // Service time inside the reader workers. This overlaps GPU work by
    // design and must not be added to any other phase.
    double cache_service_s = 0;
    uint64_t cache_service_calls = 0;
    // Slot-selection comparisons this request performed inside the expert cache.
    uint64_t cache_selection_steps = 0;
    uint64_t cache_read_batches = 0;
    uint64_t cache_prediction_submitted = 0, cache_prediction_hits = 0;
    uint64_t planned_bytes = 0, cpu_reserved_bytes = 0;
    uint64_t gpu_allocated_bytes = 0, gpu_peak_allocated_bytes = 0, gpu_allocation_limit = 0;
    // Speculation is off by default. These count only when it is enabled.
    uint64_t speculation_steps = 0, draft_tokens = 0, accepted_drafts = 0;
    uint64_t rejected_drafts = 0, rollbacks = 0, replayed_tokens = 0;
    double draft_s = 0, verify_s = 0;
    // MTP draft source. `mtp_drafts` counts drafts it proposed; `mtp_note`
    // carries the last reason it produced none (empty on success). A drafter
    // never changes the token stream, only the work done to reach it.
    bool mtp_enabled = false;
    uint64_t mtp_drafts = 0;
    std::string mtp_note;
    // R13 bridge health. `mtp_bridge_confirmations` counts resyncs that had to
    // rebuild the cell immediately before the verified window from the trunk's
    // own row. `mtp_unconfirmed_cells` is the worst number of cells *below the
    // next window base* that were still speculative after a resync — the audit's
    // defect made that non-zero on every resync. `mtp_trailing_cells` is the
    // speculative chain the last propose() left, which is expected and bounded
    // by the draft width.
    uint64_t mtp_bridge_confirmations = 0;
    uint64_t mtp_unconfirmed_cells = 0;
    uint64_t mtp_trailing_cells = 0;
    // Output-token accounting. `evaluated_tokens` counts emitted output tokens
    // that advanced the trunk; the final sampled token is deliberately left
    // unevaluated because its logits are never needed. After a complete run
    // `prompt_tokens + evaluated_tokens` must equal `committed_tokens`, and
    // `ids` must equal the session's committed tokens after the prompt. The
    // end-to-end test asserts both, which is what catches a replay that commits
    // tokens without reporting them.
    uint64_t evaluated_tokens = 0;
    uint32_t committed_tokens = 0;
    // Full committed sequence (prompt included), when the caller wants to
    // compare it with ids without reaching into the session.
    std::vector<int32_t> committed_ids;
    // QSA KV cache duplicate planned for the device stages, and the bytes that
    // actually went to tracked dense weights. Together with `planned_bytes`
    // these keep planned, resident and live usage separate in a receipt.
    uint64_t planned_qsa_gpu_bytes = 0;
    uint64_t dense_resident_bytes = 0;
    uint32_t expert_cache_slots = 0;
    // Exact prefix reuse.
    uint64_t prefix_cache_hits = 0, prefix_cache_reused_tokens = 0;
    uint64_t prefix_cache_bytes = 0;
    // Logical route records captured for this request, packed as
    // (phase << 36 | rank << 32 | expert << 16 | layer). Empty unless asked.
    std::vector<uint64_t> route_trace;
    // Cache-event records, packed as
    // (sequence << 36 | event << 32 | expert << 16 | layer). Empty unless asked.
    std::vector<uint64_t> cache_events;
    // Machine-readable phase profile for this request (`null` when off), plus
    // the same document for the whole engine when the request did not ask.
    std::string profile_json;
    std::string profile_level;
    // GPU timestamps: whether the queue reported valid ones, and the measured
    // device-busy time when it did. A zero with `gpu_timestamps_supported`
    // false means "unavailable", never "no shader time".
    bool gpu_timestamps_supported = false;
    uint32_t gpu_timestamp_valid_bits = 0;
    float gpu_timestamp_period_ns = 0;
    std::string gpu_timestamp_unavailable;
    uint64_t gpu_tick_pairs = 0;
    double gpu_busy_s = 0;
    // Planned cost of one full sequence checkpoint, reported separately from
    // planned and live bytes.
    uint64_t planned_checkpoint_bytes = 0;
};

// The tokenizer, trunk and sampler as one serialized text generator. The
// caller supplies the Vulkan device because the native title owns its instance.
class StrataEngine {
public:
    StrataEngine(VulkanCompute&, const std::string& any_shard,
                 const Qwen4ExpSession::Config& = {});

    GenerateResult generate(const std::vector<ChatMessage>&, const GenerateOptions&);
    // Diagnostic/test entry point that skips chat formatting and tokenization.
    // It runs the same trunk, sampler, speculation, stop and metrics path.
    GenerateResult generate_token_ids(const std::vector<int32_t>& prompt_ids, const GenerateOptions&);
    std::string format_chat(const std::vector<ChatMessage>&, const ChatOptions&) const;

    // Engine-level profiling detail applied to requests that do not override
    // it. `off` makes every profile entry point a no-op.
    void set_profile_level(Profile::Level level) { profile_.set_level(level); }
    Profile::Level profile_level() const { return profile_.level(); }
    const Profile& profile() const { return profile_; }

    // Drop the cached prompt prefix. The next request that enables prefix reuse
    // preflights its whole prompt again.
    void clear_prefix_cache();
    // Bytes currently held by the prefix cache (zero when empty). Read it while
    // no generation is running; the engine serializes requests, but this getter
    // does not take the generation lock.
    uint64_t prefix_cache_bytes() const;

    const Tokenizer& tokenizer() const { return tokenizer_; }
    const Qwen4ExpSession& session() const { return session_; }
    uint32_t context() const { return session_.context(); }
    Qwen4ExpSession& session() { return session_; }

    // The MTP draft layer, when a pack was supplied. A drafter changes only
    // which drafts are offered; the verifier still decides every token, so the
    // greedy token stream is identical with and without it.
    void enable_mtp(const std::string& mtp_gguf, const MtpDrafter::Config& = {});
    bool mtp_enabled() const { return mtp_ != nullptr; }
    MtpDrafter* mtp() { return mtp_.get(); }
    const MtpDrafter* mtp() const { return mtp_.get(); }
    // Release the drafter (weights, K/V, expert slots) before the session.
    void disable_mtp();

private:
    GenerateResult generate_prepared(const std::vector<int32_t>& prompt_ids, const GenerateOptions&,
                                     double encode_s, std::chrono::steady_clock::time_point request_start);
    VulkanCompute& gpu_;
    Tokenizer tokenizer_;
    Qwen4ExpSession session_;
    std::unique_ptr<MtpDrafter> mtp_;
    std::mutex mutex_;
    uint64_t random_state_ = 0x9e3779b97f4a7c15ULL;
    // Cached checkpoint of one evaluated prompt prefix, used only when a request
    // enables prefix reuse and the prompt extends it.
    std::vector<int32_t> prefix_tokens_;
    SequenceCheckpoint prefix_checkpoint_;
    bool prefix_valid_ = false;
    uint64_t prefix_bytes_ = 0;
    // One request-scoped profile. Requests are serialized by `mutex_`, so a
    // receipt always describes a single request.
    Profile profile_{Profile::Level::off};
};

} // namespace ps5_native
