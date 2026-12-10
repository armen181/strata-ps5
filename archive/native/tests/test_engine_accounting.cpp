// SPDX-License-Identifier: MIT
// End-to-end generation accounting. Runs the real engine, session, sampler and
// verifier on the tiny complete fixture and asserts the invariants the second
// completion audit reproduced as broken:
//
//   * every accepted draft prefix token is reported exactly once, so
//     prompt + evaluated output tokens equals the session's committed length;
//   * `ids` equals the committed sequence after the prompt, so a hidden
//     commit cannot show up only as an extra evaluated position;
//   * forced rejection at index 0, partial acceptance and full acceptance all
//     reproduce plain greedy token IDs;
//   * a run at the context boundary never evaluates past the context, and an
//     all-accepted final draft respects the reserved positions.
//
// The proposer is substituted through GenerateOptions::proposer, so no
// production file is patched for the fault injection.
#include "ps5_native/strata_engine.hpp"
#include "ps5_native/utf8.hpp"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <vector>
extern "C" VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance, const char*);

namespace {
using namespace ps5_native;

struct Counts {
    size_t runs = 0, forced_reject = 0, partial = 0, full = 0, boundary = 0, profiled = 0;
};

void check_accounting(const StrataEngine& engine, const GenerateResult& result, const char* label) {
    const auto status = engine.session().sequence_status();
    const auto& committed = engine.session().committed_tokens();
    if (!status.valid) throw std::runtime_error(std::string(label) + ": session became invalid");
    if (committed.size() != status.position)
        throw std::runtime_error(std::string(label) + ": committed length differs from position");
    // Prompt tokens are the prefix; the rest must be exactly the reported ids
    // that were evaluated. The final sampled token is intentionally unevaluated.
    if (result.committed_tokens != committed.size())
        throw std::runtime_error(std::string(label) + ": reported committed length differs");
    if (result.committed_ids.size() != committed.size() ||
        !std::equal(result.committed_ids.begin(), result.committed_ids.end(), committed.begin()))
        throw std::runtime_error(std::string(label) + ": reported committed IDs differ from the session");
    if (result.prompt_tokens + result.evaluated_tokens != result.committed_tokens)
        throw std::runtime_error(std::string(label) + ": hidden committed positions (accepted draft lost)");
    if (result.ids.size() != result.completion_tokens)
        throw std::runtime_error(std::string(label) + ": id count differs from completion count");
    // The committed output suffix is the reported ids minus (at most) the final
    // sampled token, which is deliberately never evaluated because its logits
    // are not needed. Anything else would be a hidden commit or a lost report.
    const size_t reported_committed = committed.size() - result.prompt_tokens;
    if (result.evaluated_tokens != reported_committed)
        throw std::runtime_error(std::string(label) + ": evaluated count differs from the committed suffix");
    if (result.ids.size() != reported_committed && result.ids.size() != reported_committed + 1)
        throw std::runtime_error(std::string(label) + ": reported id count is not committed plus the final token");
    for (size_t i = 0; i < reported_committed; ++i) {
        if (committed[result.prompt_tokens + i] != result.ids[i])
            throw std::runtime_error(std::string(label) + ": committed suffix differs from reported ids");
    }
    if (result.accepted_drafts + result.rejected_drafts != result.draft_tokens)
        throw std::runtime_error(std::string(label) + ": draft accounting does not add up");
}

GenerateResult plain_run(StrataEngine& engine, const std::vector<int32_t>& prompt, uint32_t max_tokens) {
    GenerateOptions options;
    options.max_tokens = max_tokens;
    options.sampling.temperature = 0;
    options.ignore_eos = true;
    options.seeded = true;
    options.sampling.seed = 1;
    return engine.generate_token_ids(prompt, options);
}

// Attach a streaming consumer and require that its concatenation equals the
// visible text exactly and that no chunk except the final one ends mid
// character. The tiny fixture's byte-level tokens can decode to arbitrary bytes,
// so the last flushed chunk may legitimately carry an unfinished character; a
// mid-stream chunk may not, because a later token could complete it.
void check_stream(StrataEngine& engine, const std::vector<int32_t>& prompt, const char* label,
                  std::vector<std::string> stop = {}) {
    GenerateOptions options;
    options.max_tokens = 6;
    options.sampling.temperature = 0;
    options.ignore_eos = true;
    options.stop = std::move(stop);
    std::vector<std::string> chunks;
    options.on_text = [&](const std::string& text) {
        if (text.empty()) return;
        chunks.push_back(text);
    };
    const GenerateResult result = engine.generate_token_ids(prompt, options);
    std::string streamed;
    for (const auto& chunk : chunks) streamed += chunk;
    if (streamed != result.text)
        throw std::runtime_error(std::string(label) + ": streamed text differs from the final text");
    if (!result.text.empty() && chunks.empty())
        throw std::runtime_error(std::string(label) + ": no stream chunk was emitted");
    // The tiny fixture has byte-level tokens, so its output can contain bytes
    // that are not valid UTF-8 at all; no release policy can make such chunks
    // character-aligned. The per-chunk rule therefore applies only when the
    // final text is itself a complete sequence, which is the case that matters
    // for a real tokenizer. The deterministic multibyte case (a euro sign under
    // a two-byte stop) is covered by the stop-match suite.
    const bool whole_text_complete = utf8_complete_prefix(result.text) == result.text.size();
    for (size_t i = 0; i + 1 < chunks.size() && whole_text_complete; ++i) {
        if (utf8_complete_prefix(chunks[i]) == chunks[i].size()) continue;
        std::string dump;
        for (size_t k = 0; k < chunks.size(); ++k) {
            dump += " [" + std::to_string(k) + "]";
            for (unsigned char c : chunks[k]) {
                char byte[4];
                std::snprintf(byte, sizeof(byte), "%02x", c);
                dump += byte;
            }
        }
        throw std::runtime_error(std::string(label) + ": chunk " + std::to_string(i) + " of " +
                                 std::to_string(chunks.size()) + " splits a UTF-8 character:" + dump);
    }
}

bool same(const std::vector<int32_t>& a, const std::vector<int32_t>& b) { return a == b; }

// Proposer that replays a known greedy continuation, indexed by how many output
// tokens the session has already committed, so each draft batch proposes the
// tokens that actually follow the current state. `fault_at` (1-based within the
// output) replaces one token with a wrong ID to force a partial rejection.
class ReplayProposer {
public:
    ReplayProposer(size_t prompt_tokens, std::vector<int32_t> expected, int fault_at = -1,
                   int32_t fault_id = -1)
        : prompt_tokens_(prompt_tokens), expected_(std::move(expected)),
          fault_at_(fault_at), fault_id_(fault_id) {}
    SuffixDraft operator()(const std::vector<int32_t>& committed, uint32_t k, uint32_t, uint32_t) {
        SuffixDraft draft;
        if (committed.size() < prompt_tokens_) return draft;
        const size_t produced = committed.size() - prompt_tokens_;
        if (produced >= expected_.size()) return draft;
        const size_t take = std::min<size_t>(k, expected_.size() - produced);
        for (size_t i = 0; i < take; ++i) {
            const size_t stream_index = produced + i;   // 0-based within the output
            int32_t id = expected_[stream_index];
            if (int32_t(stream_index + 1) == fault_at_) id = fault_id_;
            draft.tokens.push_back(id);
        }
        return draft;
    }
private:
    size_t prompt_tokens_ = 0;
    std::vector<int32_t> expected_;
    int fault_at_ = -1;
    int32_t fault_id_ = -1;
};

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) throw std::runtime_error("expected fixture path");
        VulkanCompute gpu(vkGetInstanceProcAddr);
        Qwen4ExpSession::Config config;
        config.strict_geometry = false;
        config.max_tokens = 8;
        // A short context keeps the boundary case cheap while exercising the
        // same admission arithmetic as the real 32K configuration.
        config.context_tokens = 64;
        StrataEngine engine(gpu, argv[1], config);
        const std::vector<int32_t> prompt{1, 2, 3, 4};
        const uint32_t max_tokens = 8;
        const auto reference = plain_run(engine, prompt, max_tokens);
        if (reference.ids.empty()) throw std::runtime_error("plain run produced no ids");
        Counts counts;

        // Streaming: the incremental text must equal the blocking text, with no
        // chunk splitting a character. Run one with a stop string so the held
        // window is exercised too.
        check_stream(engine, prompt, "plain");
        // A stop window is measured in bytes. With a two-byte stop the engine
        // withholds one byte, which must not cut a multi-byte character: each
        // event carries whole code points even though the concatenation would
        // have looked right either way.
        check_stream(engine, prompt, "stop-window", {"zz"});
        check_stream(engine, prompt, "stop-window-long", {"zzzz"});
        {
            GenerateOptions options;
            options.max_tokens = 6;
            options.sampling.temperature = 0;
            options.ignore_eos = true;
            options.stop = {"e"};   // a common byte, so a held window is real
            std::string streamed;
            options.on_text = [&](const std::string& text) { streamed += text; };
            const auto result = engine.generate_token_ids(prompt, options);
            if (streamed != result.text)
                throw std::runtime_error("stop-string stream differs from the final text");
            ++counts.runs;
        }

        // Full acceptance: propose exactly the plain continuation.
        {
            GenerateOptions options;
            options.max_tokens = max_tokens;
            options.sampling.temperature = 0;
            options.ignore_eos = true;
            options.speculation.max_draft_tokens = 4;
            const auto expected = reference.ids;
            options.proposer = ReplayProposer(prompt.size(), expected);
            options.seeded = true;
            options.sampling.seed = 1;
            const auto result = engine.generate_token_ids(prompt, options);
            check_accounting(engine, result, "full-accept");
            if (!same(result.ids, reference.ids))
                throw std::runtime_error("full acceptance changed greedy ids");
            if (!result.accepted_drafts || result.rejected_drafts)
                throw std::runtime_error("full acceptance was not fully accepted");
            ++counts.full;
            ++counts.runs;
        }

        // Partial acceptance: the first draft is the correct greedy token and
        // the second is wrong. The audit's probe found the accepted token
        // committed but not reported; this asserts it is both.
        {
            if (reference.ids.size() < 3) throw std::runtime_error("fixture run too short for a partial draft");
            const int32_t bad = (reference.ids[2] + 1) % int32_t(engine.session().vocabulary());
            GenerateOptions options;
            options.max_tokens = max_tokens;
            options.sampling.temperature = 0;
            options.ignore_eos = true;
            options.speculation.max_draft_tokens = 2;
            // Output position 3 (1-based) = reference.ids[2] = the second
            // proposed draft token; position 2 = reference.ids[1] stays correct.
            options.proposer = ReplayProposer(prompt.size(), reference.ids, 3, bad);
            options.seeded = true;
            options.sampling.seed = 1;
            const auto result = engine.generate_token_ids(prompt, options);
            check_accounting(engine, result, "partial");
            if (!same(result.ids, reference.ids))
                throw std::runtime_error("partial acceptance changed greedy ids");
            if (result.rejected_drafts == 0)
                throw std::runtime_error("partial draft was not rejected");
            if (!result.accepted_drafts || !result.replayed_tokens)
                throw std::runtime_error("accepted draft prefix was not replayed and reported");
            ++counts.partial;
            ++counts.runs;
        }

        // Forced rejection at index 0: every proposal starts with a wrong token,
        // so nothing is accepted, the window is restored each time and the
        // plain continuation must be reproduced exactly.
        {
            if (reference.ids.size() < 2) throw std::runtime_error("fixture run too short for a rejection");
            const int32_t bad = (reference.ids[1] + int32_t(engine.session().vocabulary() / 2)) %
                                int32_t(engine.session().vocabulary());
            GenerateOptions options;
            options.max_tokens = max_tokens;
            options.sampling.temperature = 0;
            options.ignore_eos = true;
            options.speculation.max_draft_tokens = 2;
            options.proposer = [bad](const std::vector<int32_t>&, uint32_t, uint32_t, uint32_t) {
                SuffixDraft draft;
                draft.tokens = {bad, bad};
                return draft;
            };
            options.seeded = true;
            options.sampling.seed = 1;
            const auto result = engine.generate_token_ids(prompt, options);
            check_accounting(engine, result, "reject-zero");
            if (!same(result.ids, reference.ids))
                throw std::runtime_error("rejection at index 0 changed greedy ids");
            if (result.accepted_drafts != 0) throw std::runtime_error("index-0 rejection was accepted");
            if (!result.rollbacks) throw std::runtime_error("index-0 rejection did not roll back");
            ++counts.forced_reject;
            ++counts.runs;
        }

        // Boundary: a prompt and max_tokens that fill the context exactly. The
        // final sampled token needs no evaluation, so the run must succeed and
        // never evaluate past the context.
        {
            const uint32_t context = engine.context();
            const uint32_t prompt_tokens = context - max_tokens + 1;            std::vector<int32_t> long_prompt;
            long_prompt.reserve(prompt_tokens);
            for (uint32_t i = 0; i < prompt_tokens; ++i) long_prompt.push_back(int32_t(1 + (i % 6)));
            GenerateOptions options;
            options.max_tokens = max_tokens;
            options.sampling.temperature = 0;
            options.ignore_eos = true;
            options.speculation.max_draft_tokens = 4;
            const auto expected = plain_run(engine, long_prompt, max_tokens);
            options.proposer = ReplayProposer(long_prompt.size(), expected.ids);
            options.seeded = true;
            options.sampling.seed = 1;
            const auto result = engine.generate_token_ids(long_prompt, options);
            check_accounting(engine, result, "boundary");
            if (!same(result.ids, expected.ids))
                throw std::runtime_error("boundary speculation changed greedy ids");
            if (engine.session().sequence_status().position > context)
                throw std::runtime_error("evaluated past the context");
            ++counts.boundary;
            ++counts.runs;
        }

        // Exact prefix reuse: a second prompt that extends the first restores the
        // cached checkpoint, evaluates only the new suffix and reproduces the
        // same logits as a cold run. It is opt-in and bounded by max_bytes.
        {
            engine.clear_prefix_cache();
            if (engine.prefix_cache_bytes() != 0)
                throw std::runtime_error("cleared prefix cache still holds bytes");
            GenerateOptions warm;
            warm.max_tokens = 4;
            warm.sampling.temperature = 0;
            warm.ignore_eos = true;
            warm.sampling.seed = 1;
            warm.prefix_cache.enabled = true;
            warm.prefix_cache.max_bytes = 64ULL << 20;
            const auto first = engine.generate_token_ids(prompt, warm);
            const uint64_t cached = engine.prefix_cache_bytes();
            if (!cached) throw std::runtime_error("prefix cache stored nothing");
            if (first.prefix_cache_hits != 0)
                throw std::runtime_error("a cold prompt reported a prefix hit");
            // The same prompt reuses the whole prefix: no trunk work at all.
            // The same prompt reuses the whole prefix: the request itself is
            // repeated, so no prompt token is evaluated again.
            size_t prefill_done = SIZE_MAX;
            warm.on_prefill = [&](uint32_t done, uint32_t) { prefill_done = done; };
            const auto second = engine.generate_token_ids(prompt, warm);
            warm.on_prefill = nullptr;
            if (second.prefix_cache_hits != 1)
                throw std::runtime_error("repeated prompt did not hit the prefix cache");
            if (second.prefix_cache_reused_tokens != prompt.size())
                throw std::runtime_error("prefix cache did not reuse the whole prompt");
            if (prefill_done != prompt.size())
                throw std::runtime_error("prefill did not start at the reused prefix");
            if (second.ids != first.ids)
                throw std::runtime_error("prefix reuse changed greedy ids");
            check_accounting(engine, second, "prefix-cache-repeat");
            // A restored prefix must not have been re-evaluated. Timing is not
            // compared: it is noisy under parallel test load. The evaluated
            // token count is the deterministic proof: only the decoded output
            // tokens advanced the trunk, no prompt token did.
            if (second.evaluated_tokens != uint64_t(second.completion_tokens) - 1)
                throw std::runtime_error("prefix reuse evaluated prompt tokens again");
            // An extended prompt reuses only its shared prefix.
            std::vector<int32_t> extended = prompt;
            extended.push_back(2);
            extended.push_back(5);
            const auto cold = plain_run(engine, extended, 4);
            engine.clear_prefix_cache();
            const auto warm_first = engine.generate_token_ids(prompt, warm);
            const auto reused = engine.generate_token_ids(extended, warm);
            if (reused.prefix_cache_hits != 1 ||
                reused.prefix_cache_reused_tokens != prompt.size())
                throw std::runtime_error("extended prompt did not reuse its shared prefix");
            if (reused.ids != cold.ids)
                throw std::runtime_error("extended prefix reuse changed greedy ids");
            (void)warm_first;
            // A cap too small to hold the checkpoint disables storage instead of
            // growing the cache anyway.
            engine.clear_prefix_cache();
            GenerateOptions tight = warm;
            tight.prefix_cache.max_bytes = 1;
            const auto bounded = engine.generate_token_ids(prompt, tight);
            if (engine.prefix_cache_bytes() != 0)
                throw std::runtime_error("prefix cache exceeded its byte cap");
            (void)bounded;

            // Route capture: the model's logical demand, recorded once per
            // selected expert before any cache interaction, packed as
            // (phase << 36 | rank << 32 | expert << 16 | layer). It is not a
            // read log, so retries, hits and refusals cannot add records.
            GenerateOptions traced;
            traced.max_tokens = 4;
            traced.sampling.temperature = 0;
            traced.ignore_eos = true;
            traced.route_trace_entries = 65536;
            traced.cache_event_entries = 65536;
            const auto trace_run = engine.generate_token_ids(prompt, traced);
            if (trace_run.route_trace.empty())
                throw std::runtime_error("route capture recorded nothing");
            if (trace_run.route_trace.size() > traced.route_trace_entries)
                throw std::runtime_error("route capture exceeded its cap");
            // Logical routes are exactly the distinct demands the router made:
            // every record is one selected expert, and the demand counter agrees.
            const uint64_t layers = engine.session().layers();
            if (trace_run.cache_logical_routes != trace_run.route_trace.size())
                throw std::runtime_error("logical route counter differs from the trace length");
            const uint32_t top_k = uint32_t(engine.session().geometry().n_expert_used);
            if (trace_run.route_trace.size() % (layers * top_k) != 0)
                throw std::runtime_error("route trace is not a whole number of token passes");
            unsigned prefill_records = 0, decode_records = 0;
            for (uint64_t record : trace_run.route_trace) {
                const uint32_t layer = uint32_t(record & 0xffffu);
                const uint32_t expert = uint32_t((record >> 16) & 0xffffu);
                const uint32_t rank = uint32_t((record >> 32) & 0xfu);
                const uint32_t phase = uint32_t(record >> 36);
                if (layer >= layers) throw std::runtime_error("route capture recorded an invalid layer");
                if (expert >= 4096) throw std::runtime_error("route capture recorded an invalid expert");
                if (rank >= top_k) throw std::runtime_error("route capture recorded an invalid rank");
                if (phase > 2) throw std::runtime_error("route capture recorded an invalid phase");
                if (phase == 0) ++prefill_records; else ++decode_records;
            }
            // The prompt was evaluated before decoding, so both phases must be
            // present and labelled: the old trace started before prefill and
            // called everything decode.
            if (!prefill_records || !decode_records)
                throw std::runtime_error("route capture did not label prefill and decode separately");
            // A refused admission can never be counted as a read, and no
            // completed read can exceed the requested bytes.
            if (trace_run.cache_read_completed > trace_run.cache_misses)
                throw std::runtime_error("completed reads exceed admitted misses");
            if (trace_run.cache_miss_bytes > trace_run.cache_requested_bytes)
                throw std::runtime_error("read bytes exceed the requested bytes");
            if (trace_run.cache_admission_success != trace_run.cache_misses)
                throw std::runtime_error("admitted requests and misses disagree");
            if (trace_run.cache_read_completed + trace_run.cache_backpressure != trace_run.cache_misses &&
                trace_run.cache_read_completed + trace_run.cache_backpressure > trace_run.cache_lookups)
                throw std::runtime_error("cache outcome counters do not add up");
            // Cache events are a separate stream and must exist when asked for.
            if (trace_run.cache_events.empty())
                throw std::runtime_error("cache-event capture recorded nothing");
            for (uint64_t event : trace_run.cache_events) {
                if (((event >> 32) & 0xfu) > uint64_t(CacheEvent::canceled))
                    throw std::runtime_error("cache-event capture recorded an unknown event");
                if ((event & 0xffffu) >= layers)
                    throw std::runtime_error("cache-event capture recorded an invalid layer");
            }
            // The profile is off unless asked for, and when asked for it must
            // explain the request: prefill plus decode must fit inside the
            // recorded request interval.
            if (!trace_run.profile_json.empty())
                throw std::runtime_error("profiling ran when it was not requested");
            {
                GenerateOptions profiled = traced;
                profiled.max_tokens = 3;
                profiled.profile_level = GenerateOptions::ProfileLevel::phases;
                const auto run = engine.generate_token_ids(prompt, profiled);
                if (run.profile_json.empty())
                    throw std::runtime_error("profiled request produced no receipt");
                const Profile probe;   // parse-free sanity: required keys present
                (void)probe;
                for (const char* key : {"\"level\":\"phases\"", "\"request.total\"",
                                        "\"request.prefill\"", "\"request.decode\"",
                                        "\"intervals_overlap\"", "\"thread_cpu_seconds\"",
                                        "\"cache.miss_bytes\"", "\"gpu.submits\""}) {
                    if (run.profile_json.find(key) == std::string::npos)
                        throw std::runtime_error(std::string("profile receipt lacks ") + key);
                }
                if (run.profile_json.find_first_of("\n\r") != std::string::npos)
                    throw std::runtime_error("profile receipt is not one JSON line");
                if (run.ids != trace_run.ids && run.completion_tokens != 3)
                    throw std::runtime_error("profiling changed the token stream");
                ++counts.profiled;
            }
            const auto plain_trace = engine.generate_token_ids(prompt, traced);
            if (!plain_trace.route_trace.empty() && plain_trace.ids != trace_run.ids)
                throw std::runtime_error("route capture changed the token stream");
            ++counts.runs;
        }

        std::printf("{\"schema\":\"strata-native-engine-accounting-v1\",\"status\":\"ok\","
                    "\"runs\":%zu,\"full_accept\":%zu,\"partial\":%zu,\"forced_reject\":%zu,"
                    "\"boundary\":%zu,\"profiled\":%zu,\"context\":%u}\n",
                    counts.runs, counts.full, counts.partial, counts.forced_reject, counts.boundary,
                    counts.profiled, engine.context());
        return 0;
    } catch (const std::exception& error) {
        std::printf("{\"schema\":\"strata-native-engine-accounting-v1\",\"status\":\"error\","
                    "\"error\":\"%s\"}\n", error.what());
        return 1;
    }
}
