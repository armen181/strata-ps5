// SPDX-License-Identifier: MIT
#include "ps5_native/strata_engine.hpp"
#include "ps5_native/speculation.hpp"
#include "ps5_native/stop_match.hpp"
#include "ps5_native/utf8.hpp"

#include <stdexcept>

#include <algorithm>
#include <chrono>

namespace ps5_native {

StrataEngine::StrataEngine(VulkanCompute& gpu, const std::string& any_shard,
                           const Qwen4ExpSession::Config& config)
    : gpu_(gpu), tokenizer_(Tokenizer::load(any_shard)), session_(gpu, any_shard, config) {
    if (tokenizer_.vocabulary() != session_.vocabulary())
        throw std::runtime_error("engine: tokenizer and model vocabulary differ");
}

std::string StrataEngine::format_chat(const std::vector<ChatMessage>& messages, const ChatOptions& options) const {
    return format_chatml(messages, options);
}

void StrataEngine::enable_mtp(const std::string& mtp_gguf, const MtpDrafter::Config& config) {
    std::lock_guard<std::mutex> lock(mutex_);
    // The drafter shares the trunk's embedding table and output head through the
    // session, so it must be built after the session and destroyed before it.
    // The member declaration order already guarantees that.
    mtp_ = std::make_unique<MtpDrafter>(gpu_, session_, mtp_gguf, config);
}

void StrataEngine::disable_mtp() {
    std::lock_guard<std::mutex> lock(mutex_);
    mtp_.reset();
}

GenerateResult StrataEngine::generate(const std::vector<ChatMessage>& messages, const GenerateOptions& options) {
    using clock = std::chrono::steady_clock;
    const auto request_start = clock::now();
    const auto encode_start = clock::now();
    const std::string prompt = format_chat(messages, options.chat);
    const std::vector<int32_t> prompt_ids = tokenizer_.encode(prompt, true);
    const double encode_s = std::chrono::duration<double>(clock::now() - encode_start).count();
    if (prompt_ids.empty()) throw std::runtime_error("engine: tokenizer produced no prompt tokens");
    return generate_prepared(prompt_ids, options, encode_s, request_start);
}

GenerateResult StrataEngine::generate_token_ids(const std::vector<int32_t>& prompt_ids,
                                                const GenerateOptions& options) {
    using clock = std::chrono::steady_clock;
    if (prompt_ids.empty()) throw std::runtime_error("engine: prompt token list is empty");
    for (int32_t id : prompt_ids)
        if (id < 0 || uint32_t(id) >= session_.vocabulary())
            throw std::runtime_error("engine: prompt token ID outside the vocabulary");
    return generate_prepared(prompt_ids, options, 0.0, clock::now());
}

GenerateResult StrataEngine::generate_prepared(const std::vector<int32_t>& prompt_ids,
                                               const GenerateOptions& options, double encode_s,
                                               std::chrono::steady_clock::time_point request_start) {
    using clock = std::chrono::steady_clock;
    // The generation server measures real FIFO wait (enqueue -> dequeue).
    // This only adds the short engine mutex wait; the two are not the same
    // quantity and must not be substituted for one another.
    const auto lock_start = clock::now();
    std::unique_lock<std::mutex> lock(mutex_);
    GenerateResult result;
    result.queue_s = std::chrono::duration<double>(clock::now() - lock_start).count();
    result.encode_s = encode_s;
    if (options.seeded) random_state_ = options.sampling.seed | 1ULL;
    if (options.max_tokens == 0) throw std::runtime_error("engine: max_tokens must be at least 1");
    // Per-request profile. A request may raise or lower the detail; `unset`
    // keeps whatever the title configured, so a console setting is honored.
    switch (options.profile_level) {
        case GenerateOptions::ProfileLevel::off: profile_.set_level(Profile::Level::off); break;
        case GenerateOptions::ProfileLevel::counters: profile_.set_level(Profile::Level::counters); break;
        case GenerateOptions::ProfileLevel::phases: profile_.set_level(Profile::Level::phases); break;
        case GenerateOptions::ProfileLevel::unset: break;
    }
    profile_.reset();
    result.profile_level = Profile::level_name(profile_.level());
    session_.attach_profile(&profile_);
    // R13 bridge health, counted for this request.
    uint64_t bridge_confirmations = 0, unconfirmed_below = 0;
    // The last sampled token does not need another evaluation.
    if (uint64_t(prompt_ids.size()) + options.max_tokens - 1 > session_.context())
        throw CapacityError("prompt plus max_tokens exceeds the " + std::to_string(session_.context()) +
                            "-token context");

    session_.reset();
    // Opt-in route capture: every expert the router selects is recorded once,
    // before any cache interaction, so a retention study replays the model's
    // real demand rather than a read log. Cache events are captured separately.
    const bool trace_routes = options.route_trace_entries != 0;
    const bool trace_events = options.cache_event_entries != 0;
    if (trace_routes) session_.start_expert_trace(options.route_trace_entries);
    if (trace_events) session_.start_cache_event_trace(options.cache_event_entries);
    // Exact prefix reuse: restore the cached checkpoint when this prompt
    // extends it, then evaluate only the new suffix. The restore performs no
    // model reads, so the saved work is the entire shared prefix. A cache
    // larger than max_bytes is refused rather than admitted.
    size_t prompt_base = 0;
    if (options.prefix_cache.enabled && options.prefix_cache.max_bytes &&
        prefix_valid_ && prefix_tokens_.size() <= prompt_ids.size() &&
        std::equal(prefix_tokens_.begin(), prefix_tokens_.end(), prompt_ids.begin()) &&
        prefix_bytes_ <= options.prefix_cache.max_bytes) {
        session_.restore(prefix_checkpoint_);
        prompt_base = prefix_tokens_.size();
        ++result.prefix_cache_hits;
        result.prefix_cache_reused_tokens = prompt_base;
    }
    const uint64_t head_start = session_.head_evaluations();
    const VulkanStats gpu_start = gpu_.stats();
    const uint64_t read_start = session_.model_read_bytes();
    const uint64_t mtp_read_start = mtp_ ? mtp_->read_bytes() : 0;
    const uint64_t read_nanos_start = session_.model_read_nanos();
    const auto cache_start = session_.expert_cache_stats();
    // Emitted output tokens whose trunk position was evaluated. Declared before
    // finalize() because the accounting report reads it.
    uint64_t evaluated_tokens = 0;
    const auto finalize = [&] {
        result.head_evaluations = session_.head_evaluations() - head_start;
        const VulkanStats gpu_end = gpu_.stats();
        result.dispatches = gpu_end.dispatches - gpu_start.dispatches;
        result.submits = gpu_end.submits - gpu_start.submits;
        result.waits = gpu_end.waits - gpu_start.waits;
        result.upload_s = gpu_end.upload_s - gpu_start.upload_s;
        result.submit_s = gpu_end.submit_s - gpu_start.submit_s;
        result.wait_s = gpu_end.wait_s - gpu_start.wait_s;
        result.download_s = gpu_end.download_s - gpu_start.download_s;
        result.model_read_bytes = session_.model_read_bytes() - read_start;
        result.mtp_read_bytes = mtp_ ? mtp_->read_bytes() - mtp_read_start : 0;
        result.storage_s = double(session_.model_read_nanos() - read_nanos_start) * 1e-9;
        const auto cache = session_.expert_cache_stats();
        result.cache_hits = cache.hits - cache_start.hits;
        result.cache_misses = cache.misses - cache_start.misses;
        result.cache_evictions = cache.evictions - cache_start.evictions;
        result.cache_entries = cache.entries;
        result.cache_hit_bytes = cache.hit_bytes - cache_start.hit_bytes;
        result.cache_miss_bytes = cache.miss_bytes - cache_start.miss_bytes;
        result.cache_requested_bytes = cache.requested_bytes - cache_start.requested_bytes;
        result.cache_lookups = cache.lookups - cache_start.lookups;
        result.cache_ready_hits = cache.ready_hits - cache_start.ready_hits;
        result.cache_pending_joins = cache.pending_joins - cache_start.pending_joins;
        result.cache_admission_success = cache.admission_success - cache_start.admission_success;
        result.cache_backpressure = cache.admission_backpressure - cache_start.admission_backpressure;
        result.cache_read_started = cache.read_started - cache_start.read_started;
        result.cache_read_completed = cache.read_completed - cache_start.read_completed;
        result.cache_read_failed = cache.read_failed - cache_start.read_failed;
        result.cache_logical_routes = cache.logical_routes - cache_start.logical_routes;
        result.cache_distinct_demands = cache.distinct_demands;
        result.cache_cancellations = cache.cancellations - cache_start.cancellations;
        result.cache_peak_queue_depth = cache.peak_queue_depth;
        result.cache_service_s = cache.service_s - cache_start.service_s;
        result.cache_service_calls = cache.service_calls - cache_start.service_calls;
        result.cache_selection_steps = cache.selection_steps - cache_start.selection_steps;
        result.cache_read_batches = cache.read_batches - cache_start.read_batches;
        result.cache_prediction_submitted = cache.prediction_submitted - cache_start.prediction_submitted;
        result.cache_prediction_hits = cache.prediction_hits - cache_start.prediction_hits;
        result.route_policy = session_.route_policy_label();
        result.route_approximate_dropped = session_.route_approximate_dropped();
        result.route_tail_skipped = session_.route_tail_skipped();
        const auto memory = gpu_.memory_stats();
        result.planned_bytes = session_.memory_plan().required_bytes;
        result.cpu_reserved_bytes = session_.cpu_reserved_bytes();
        result.gpu_allocated_bytes = memory.allocated_bytes;
        result.gpu_peak_allocated_bytes = memory.peak_allocated_bytes;
        result.gpu_allocation_limit = memory.limit_bytes;
        result.planned_qsa_gpu_bytes = session_.memory_plan().qsa_gpu_bytes;
        result.dense_resident_bytes = memory.dense_used_bytes;
        result.expert_cache_slots = session_.expert_cache_slots();
        result.planned_checkpoint_bytes = session_.memory_plan().checkpoint_bytes;
        result.prefix_cache_bytes = prefix_valid_ ? prefix_bytes_ : 0;
        result.mtp_bridge_confirmations = bridge_confirmations;
        result.mtp_unconfirmed_cells = unconfirmed_below;
        result.mtp_trailing_cells = mtp_ ? mtp_->unconfirmed_cells() : 0;
        result.gpu_timestamps_supported = gpu_.gpu_timestamps_supported();
        result.gpu_timestamp_valid_bits = gpu_.timestamp_valid_bits();
        result.gpu_timestamp_period_ns = gpu_.timestamp_period_ns();
        result.gpu_timestamp_unavailable = gpu_.timestamp_unavailable_reason();
        result.gpu_tick_pairs = gpu_end.gpu_tick_pairs - gpu_start.gpu_tick_pairs;
        result.gpu_busy_s = gpu_end.gpu_busy_s - gpu_start.gpu_busy_s;
        if (trace_routes) {
            result.route_trace = session_.expert_route_trace();
            session_.stop_expert_trace();
        }
        if (trace_events) {
            result.cache_events = session_.expert_cache_event_trace();
            session_.stop_cache_event_trace();
        }
        // Counters a receipt needs, recorded from the same deltas the response
        // reports so the two can never disagree.
        profile_.count("cache.hits", result.cache_hits);
        profile_.count("cache.misses", result.cache_misses);
        profile_.count("cache.backpressure", result.cache_backpressure);
        profile_.count("cache.logical_routes", result.cache_logical_routes);
        profile_.count("cache.read_completed", result.cache_read_completed);
        profile_.count("cache.miss_bytes", result.cache_miss_bytes);
        profile_.count("cache.hit_bytes", result.cache_hit_bytes);
        profile_.count("model.read_bytes", result.model_read_bytes);
        profile_.count("gpu.submits", result.submits);
        profile_.count("gpu.waits", result.waits);
        profile_.count("gpu.dispatches", result.dispatches);
        profile_.count("gpu.tick_pairs", result.gpu_tick_pairs);
        profile_.count("head.evaluations", result.head_evaluations);
        profile_.interval("gpu.busy_s", result.gpu_busy_s);
        profile_.interval("gpu.fence_wait_s", result.wait_s);
        profile_.interval("storage.reader_s", result.storage_s);
        profile_.interval("engine.trunk_s", result.trunk_s);
        profile_.interval("engine.head_s", result.head_s);
        result.evaluated_tokens = evaluated_tokens;        const auto& committed = session_.committed_tokens();
        result.committed_tokens = uint32_t(committed.size());
        result.committed_ids.assign(committed.begin(), committed.end());
    };
    if (options.on_prefill_start) options.on_prefill_start();
    // Every phase scope below runs on the engine thread in sequence, so their
    // intervals can be compared with wall time. Intervals recorded by reader
    // workers are not sequential; the profile marks overlap explicitly.
    Profile::Scope request_scope = profile_.phase("request.total");
    auto prefill_scope = profile_.phase("request.prefill");
    session_.set_route_phase(0);
    const auto prefill_start = clock::now();
    // One window, or a layer-major chunk when the session runs prefill that way.
    const uint32_t window = session_.prefill_chunk();
    if (options.on_prefill) options.on_prefill(uint32_t(prompt_base), uint32_t(prompt_ids.size()));
    for (size_t base = prompt_base; base < prompt_ids.size(); base += window) {
        if (options.should_stop && options.should_stop()) {
            result.stop_reason = "cancel";
            result.prefill_s = std::chrono::duration<double>(clock::now() - prefill_start).count();
            result.prompt_tokens = uint32_t(prompt_ids.size());
            result.total_s = std::chrono::duration<double>(clock::now() - request_start).count();
            finalize();
            return result;
        }
        const uint32_t nt = uint32_t(std::min<size_t>(window, prompt_ids.size() - base));
        {
            const auto started = clock::now();
            session_.evaluate_trunk(prompt_ids.data() + base, nt);
            result.trunk_s += std::chrono::duration<double>(clock::now() - started).count();
        }
        if (options.on_prefill) options.on_prefill(uint32_t(base + nt), uint32_t(prompt_ids.size()));
    }
    {
        const auto started = clock::now();
        session_.evaluate_last_logits();
        result.head_s += std::chrono::duration<double>(clock::now() - started).count();
    }
    result.prefill_s = std::chrono::duration<double>(clock::now() - prefill_start).count();
    prefill_scope.close();
    profile_.note("request_phase", "decode");
    session_.set_route_phase(1);
    auto decode_scope = profile_.phase("request.decode");
    result.prompt_tokens = uint32_t(prompt_ids.size());
    // Prefill rate counts the tokens actually evaluated, so a restored prefix
    // does not inflate it. The full prompt length stays in prompt_tokens.
    result.prefill_tps = result.prefill_s > 0
                             ? double(result.prompt_tokens - result.prefix_cache_reused_tokens) / result.prefill_s : 0;
    // Exact prefix reuse stores the prompt-boundary state, not the state after
    // decoding: a later request repeats the same prompt and continues from
    // there. The checkpoint is measured first and skipped when it exceeds the
    // caller's cap, so the cache can never grow without bound.
    if (options.prefix_cache.enabled) {
        const uint64_t bytes = session_.checkpoint_bytes();
        if (bytes <= options.prefix_cache.max_bytes) {
            prefix_checkpoint_ = session_.checkpoint();
            prefix_tokens_ = prompt_ids;
            prefix_bytes_ = bytes;
            prefix_valid_ = true;
            result.prefix_cache_bytes = bytes;
        }
    }

    const int32_t eos = tokenizer_.eos_token();
    auto first_token = clock::time_point{};
    auto last_token = clock::time_point{};
    std::string stopped_text;
    std::string stream_text;
    size_t sent_bytes = 0;
    bool stopped = false;
    const bool speculate = options.speculation.max_draft_tokens > 0 &&
                           options.sampling.temperature == 0.0f && options.stop.empty();
    // The MTP drafter, when one is loaded and the request asked for it. A drafter
    // is warmed from the prompt window the session still holds, so its cells
    // cover the positions the first decode steps draft from. It never changes
    // the token stream: the verifier decides every token.
    const bool use_mtp = speculate && mtp_ && options.speculation.drafter ==
                                              SpeculationOptions::UseDrafter::mtp;

    result.mtp_enabled = use_mtp;
    if (speculate && mtp_ && !use_mtp)
        result.mtp_note = "suffix drafter selected";
    // Trunk positions whose residual the draft layer has just been given, so a
    // verify step can hand the accepted rows over without re-reading them.
    if (use_mtp) {
        auto& drafter = *mtp_;
        drafter.reset();
        // The session still holds the last prefill window in prompt order. Each
        // row is paired with the next prompt token; the last one has no next
        // token yet, so its cell is left for the first decode commit.
        const uint32_t window = session_.last_window();
        const uint32_t base = session_.sequence_status().position - window;
        const auto& committed = session_.committed_tokens();
        std::vector<int32_t> next(window, -1);
        for (uint32_t i = 0; i + 1 < window; ++i) next[i] = committed[base + i + 1];
        uint32_t warm = options.speculation.mtp_warm_tokens;
        if (!warm || warm > window) warm = window;
        // Warm from the end of the window: the most recent rows are the ones the
        // first decode steps draft from.
        const uint32_t first = window - warm;
        drafter.sync(base + first, session_.last_residuals() + size_t(first) * session_.hidden() * session_.streams(),
                     next.data() + first, warm);
    }
    const auto record = [&](int32_t id) {
        const auto now = clock::now();
        if (result.completion_tokens == 0) {
            first_token = now;
            result.ttft_s = std::chrono::duration<double>(now - request_start).count();
        }
        last_token = now;
        result.ids.push_back(id);
        ++result.completion_tokens;
        // Decoded once, for stop matching and for a streaming consumer. Both
        // are ordered like the ids, including draft tokens committed together.
        if (!options.stop.empty() || options.on_text) stream_text += tokenizer_.decode(&id, 1, true);
        if (options.on_token) options.on_token(result.completion_tokens);
    };
    // Bytes of `stream_text` that can be released now. A stop split across
    // tokens can only be completed by a suffix that starts within the last
    // (longest stop - 1) bytes, so that many bytes are withheld; a trailing
    // partial UTF-8 character is always withheld so a stream never carries half
    // a code point.
    const auto releasable = [&]() {
        size_t keep = 0;
        for (const auto& stop : options.stop)
            if (!stop.empty()) keep = std::max(keep, stop.size() - 1);
        // Subtract the stop window first, then round down to a character
        // boundary: a byte-count window can otherwise cut a multi-byte
        // character in half, and a chunk of SSE/JSON must be valid UTF-8 on its
        // own, not only when concatenated.
        return utf8_releasable(stream_text, keep);
    };
    // Release the not-yet-sent bytes up to `limit`. Ordering is the order of
    // `record()`, so the concatenation of every call reproduces the visible text
    // exactly, including tokens committed together from a draft batch.
    const auto flush_text = [&](size_t limit) {
        if (!options.on_text) return;
        const size_t target = std::min(limit, stream_text.size());
        if (target > sent_bytes) {
            options.on_text(stream_text.substr(sent_bytes, target - sent_bytes));
            sent_bytes = target;
        }
    };
    while (result.completion_tokens < options.max_tokens) {
        if (options.should_stop && options.should_stop()) {
            result.stop_reason = "cancel";
            break;
        }
        const int32_t id = sample_token(session_.logits(), session_.vocabulary(), options.sampling, random_state_);
        if (id == eos && !options.ignore_eos) {
            result.end = true;
            result.stop_reason = "eos";
            break;
        }
        record(id);
        if (!options.stop.empty()) {
            // Earliest complete occurrence across every configured string, not
            // the first list entry that happens to match somewhere.
            const StopMatch match = find_stop(stream_text, options.stop);
            if (match.found) {
                stopped_text = stream_text.substr(0, match.at);
                // Everything before the stop is visible; release it, but never
                // half of a character.
                flush_text(utf8_complete_prefix(stopped_text));
                result.stop_reason = "stop";
                stopped = true;
                break;
            }
            flush_text(releasable());
        } else {
            flush_text(releasable());
        }
        if (result.completion_tokens >= options.max_tokens) break;
        if (options.should_stop && options.should_stop()) {
            result.stop_reason = "cancel";
            break;
        }
        {
            const auto started = clock::now();
            session_.evaluate_trunk(&id, 1);
            result.trunk_s += std::chrono::duration<double>(clock::now() - started).count();
        }
        ++evaluated_tokens;
        {
            const auto started = clock::now();
            session_.evaluate_last_logits();
            result.head_s += std::chrono::duration<double>(clock::now() - started).count();
        }
        if (!speculate) continue;

        const auto draft_start = clock::now();
        // The drafter pairs the trunk residual of the position just evaluated
        // with the token that was just decided. `id` is the token at
        // `position - 1`, so it forms cell `position - 2`, whose prediction is
        // the token at `position`.
        std::vector<int32_t> mtp_drafts;
        if (use_mtp) {
            auto& drafter = *mtp_;
            const uint32_t position = session_.sequence_status().position;
            const size_t token_row = size_t(session_.hidden()) * session_.streams();
            // The row of the last evaluated position is the last row of the
            // window the head just consumed.
            drafter.observe(position - 1, session_.last_residuals() +
                                              size_t(session_.last_window() - 1) * token_row);
            drafter.commit(position - 2, id);
            mtp_drafts = drafter.propose(position, options.speculation.max_draft_tokens);
            if (!mtp_drafts.empty()) {
                result.mtp_drafts += mtp_drafts.size();
                result.mtp_note.clear();
            } else {
                result.mtp_note = drafter.last_error();
            }
        }
        const auto proposal = (use_mtp
                                   ? SuffixDraft{mtp_drafts, 0, 0}
                                   : (options.proposer
                                          ? options.proposer(session_.committed_tokens(),
                                                             options.speculation.max_draft_tokens,
                                                             options.speculation.max_suffix_length,
                                                             options.speculation.search_window)
                                          : propose_suffix(session_.committed_tokens(),
                                                           options.speculation.max_draft_tokens,
                                                           options.speculation.max_suffix_length,
                                                           options.speculation.search_window)));
        result.draft_s += std::chrono::duration<double>(clock::now() - draft_start).count();
        uint32_t k = uint32_t(std::min<size_t>({proposal.tokens.size(),
                                                size_t(options.max_tokens - result.completion_tokens),
                                                size_t(session_.window())}));
        // Admission reserved prompt + max_tokens - 1 evaluated positions: the
        // last emitted token needs no evaluation. The current token is already
        // evaluated, so a draft batch may evaluate at most
        // max_tokens - completion_tokens - 1 more positions. Cap by the actual
        // remaining context as well, not by the configured window.
        {
            const uint32_t awarded = options.max_tokens - result.completion_tokens;
            const uint32_t position = session_.sequence_status().position;
            const uint32_t remaining = position < session_.context() ? session_.context() - position : 0;
            k = std::min<uint32_t>(k, std::min<uint32_t>(awarded ? awarded - 1 : 0, remaining));
        }
        if (!options.ignore_eos)
            for (uint32_t i = 0; i < k; ++i)
                if (proposal.tokens[i] == eos) { k = i; break; }
        if (!k) continue;
        std::vector<int32_t> drafts(proposal.tokens.begin(), proposal.tokens.begin() + k);

        const auto verify_start = clock::now();
        const auto window_state = session_.window_checkpoint();
        const uint32_t draft_base = session_.sequence_status().position;   // first draft position
        std::vector<float> current(session_.logits(), session_.logits() + session_.vocabulary());
        {
            const auto started = clock::now();
            session_.evaluate_trunk(drafts.data(), k);
            result.trunk_s += std::chrono::duration<double>(clock::now() - started).count();
        }
        const auto verification = verify_greedy_drafts(
            drafts, current.data(), session_.vocabulary(),
            [&](uint32_t index) {
                const auto started = clock::now();
                const float* logits = session_.evaluate_logits_at(index);
                result.head_s += std::chrono::duration<double>(clock::now() - started).count();
                return logits;
            });
        const uint32_t accepted = verification.accepted;
        // Rebuild the draft layer's cells for the positions the trunk really
        // evaluated, from the trunk's own residuals. Without this the chain's
        // speculative residuals would stand in for the trunk's and the draft
        // quality would drift, and a later commit could find no cell to extend.
        const auto mtp_resync = [&](uint32_t count) {
            if (!use_mtp || !count) return;
            auto& drafter = *mtp_;
            if (session_.last_window() != count) return;   // the rows no longer describe that window
            // R13: the bridge cell at draft_base - 1 pairs the trunk residual at
            // that position with the token the trunk emitted at draft_base,
            // which is drafts[0]. Without confirming it here it can stay
            // speculative, and later drafts chain from a residual the trunk did
            // not produce (the audit measured 12 resyncs leaving 12 unconfirmed
            // bridges). Confirming it first also means sync() cannot truncate a
            // cell the next window depends on.
            if (draft_base > 0 && !drafts.empty()) {
                if (drafter.confirm_bridge(draft_base - 1, drafts[0])) ++bridge_confirmations;
            }
            std::vector<int32_t> next(count, -1);
            for (uint32_t i = 0; i + 1 < count; ++i) next[i] = drafts[i + 1];
            drafter.sync(draft_base, session_.last_residuals(), next.data(), count);
            if (!drafter.last_error().empty()) result.mtp_note = drafter.last_error();
            // Everything below the next window base must now be confirmed.
            // Recording the worst value across resyncs is what makes the audit's
            // bridge defect visible in a response instead of only in a probe.
            const uint32_t next_base = drafter.next_cell();
            unconfirmed_below = std::max<uint64_t>(unconfirmed_below, drafter.unconfirmed_below(next_base));
        };
        if (verification.all) {
            // Verification consumed the drafts; keep the logits after the last
            // one so the next iteration samples the bonus token.
            {
                const auto started = clock::now();
                session_.evaluate_logits_at(k - 1);
                result.head_s += std::chrono::duration<double>(clock::now() - started).count();
            }
            for (int32_t draft : drafts) record(draft);
            evaluated_tokens += k;
            mtp_resync(k);
        } else {
            ++result.rollbacks;
            result.rejected_drafts += k - accepted;
            session_.restore_window(window_state);
            if (accepted) {
                // Replay only the accepted prefix, then continue from the
                // corrected position on the next loop iteration.
                {
                    const auto started = clock::now();
                    session_.evaluate_trunk(drafts.data(), accepted);
                    result.trunk_s += std::chrono::duration<double>(clock::now() - started).count();
                }
                {
                    const auto started = clock::now();
                    session_.evaluate_last_logits();
                    result.head_s += std::chrono::duration<double>(clock::now() - started).count();
                }
                result.replayed_tokens += accepted;
                evaluated_tokens += accepted;
                // The replay advanced the committed state for these tokens, so
                // they must be reported exactly once. The old code restored the
                // window and evaluated them again without recording them, which
                // hid committed positions from the output, the counts and the
                // progress callbacks.
                for (uint32_t i = 0; i < accepted; ++i) record(drafts[i]);
                mtp_resync(accepted);
            }
        }
        ++result.speculation_steps;
        result.draft_tokens += k;
        result.accepted_drafts += accepted;
        result.verify_s += std::chrono::duration<double>(clock::now() - verify_start).count();
    }
    decode_scope.close();
    finalize();
    if (result.stop_reason != "eos" && result.stop_reason != "cancel" &&
        result.stop_reason != "stop") result.stop_reason = "length";
    if (result.completion_tokens > 1) {
        result.decode_s = std::chrono::duration<double>(last_token - first_token).count();
        result.decode_tps = result.decode_s > 0 ? double(result.completion_tokens - 1) / result.decode_s : 0;
    }
    result.total_s = std::chrono::duration<double>(clock::now() - request_start).count();
    result.text = stopped ? stopped_text : tokenizer_.decode(result.ids.data(), result.ids.size(), true);
    // Release whatever the streaming consumer has not seen: the final sampled
    // token, bytes held for a stop that never matched, and a buffered character.
    // The text is final now, so a trailing lead byte cannot be completed by a
    // later token and must be released rather than withheld forever. Mid-stream
    // calls still never split a character. When a stop matched, `stream_text`
    // still carries the withheld stop bytes; only the visible prefix is released.
    flush_text(stopped ? stopped_text.size() : stream_text.size());
    // The request scope is closed last so its interval covers everything the
    // other phases do not; the profile is serialized afterwards because its own
    // cost must not appear as engine work.
    request_scope.close();
    profile_.note("request_phase", "done");
    if (profile_.enabled()) result.profile_json = profile_.json();
    return result;
}

void StrataEngine::clear_prefix_cache() {
    std::lock_guard<std::mutex> lock(mutex_);
    prefix_tokens_.clear();
    prefix_checkpoint_ = SequenceCheckpoint{};
    prefix_valid_ = false;
    prefix_bytes_ = 0;
}

uint64_t StrataEngine::prefix_cache_bytes() const {
    return prefix_valid_ ? prefix_bytes_ : 0;
}

} // namespace ps5_native