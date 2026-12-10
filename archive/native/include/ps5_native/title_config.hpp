// SPDX-License-Identifier: MIT
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ps5_native {

// The title's runtime settings, from a flat `key = value` file.
//
// A console title is not handed a shell environment, so a host `export` cannot
// be assumed to configure a separately launched title. The file is the supported
// mechanism; environment variables still override it for development, and the
// effective values are published in /health so a receipt names what actually ran.
//
// Every performance control from R17 is opt-in and defaulted to the current
// behaviour. A name that this build does not implement is refused by name rather
// than silently ignored, because a setting that looks applied but is not is
// worse than one that fails.
struct TitleConfig {
    std::string gpu_preset = "reference";
    // Empty: no MTP drafter. Otherwise a native pack from
    // tools/pack_mtp_native.py.
    std::string mtp_pack;
    // Prefix reuse needs a full checkpoint; it is admitted only when the
    // session's own checkpoint figure fits the cap (see the title loop).
    bool prefix_cache = false;
    // Prompt + output context. Bounded here: the audit's guidance is to test up
    // to 32K, never to prefill 128K by accident.
    uint32_t context_tokens = 32768;

    // R01: profiling detail. off/counters/phases. Per-request `profile` can
    // override it for a single request.
    std::string profile = "off";
    // R03: settle dense residency from the enumerated inventory instead of
    // constructor order.
    bool planned_dense_residency = false;
    // R02: capture cache events for every request by default (bounded). The
    // route trace stays opt-in per request because it is large.
    uint32_t cache_event_entries = 0;
    // R04: persistent expert payload budget and in-flight staging budget, in
    // MiB. Zero keeps the memory plan's own figures.
    uint32_t expert_cache_mib = 0;
    uint32_t expert_staging_mib = 0;
    // R04: global or partition (default: partition, which is what the audits
    // measured).
    std::string expert_cache_policy = "partition";
    // R05/R16: reader workers and queue depth. Zero keeps the compiled default.
    uint32_t io_workers = 0;
    // Layer-major prefill chunk in tokens (0 = window-major prefill).
    uint32_t prefill_layer_major = 0;
    // Grouped expert GPU submissions (0/1).
    bool expert_group = false;
    // Extra CPU threads for QSA attention (0..15).
    uint32_t cpu_workers = 0;
    // Memory-plan reserve in MiB (0 = default 1536).
    uint32_t memory_reserve_mib = 0;
    // First GGUF shard of the model to load (absolute path). Empty keeps the
    // built-in IQ2_XS candidate list. model_quant only names it in /health.
    std::string model;
    std::string model_quant;
    // Expert pack path; empty keeps the three role reads per expert.
    std::string expert_pack;
    // host:port of the M.2 read broker (empty = none).
    std::string expert_pack_remote;
    // Second local copy of the pack for worker 1 (absolute path; empty = none).
    std::string expert_pack2;
    // Build a missing/stale pack inside the title at startup (0/1; slow in the sandbox).
    bool expert_pack_build = false;
    // One-token BF16/IQ4_XS products use the quant_gemv kernel (0/1).
    bool fast_gemv = false;
    // Log at startup whether the PS5 game I/O path (APR, libSceAmpr) accepts the model files (0/1).
    bool apr_probe = false;
    // Time the matrix kernels per format/shape at startup and log them (0/1).
    bool kernel_bench = false;
    // MTP drafter: experts it keeps in memory (0 = the drafter default of 4 slots, no cache).
    uint32_t mtp_expert_slots = 0;
    // "proportional": expert slots sized per layer payload instead of the largest.
    std::string expert_slot_classes;
    // Decode prefetch count (0 off).
    uint32_t expert_predict = 0;
    uint32_t io_depth = 0;
    // R05: bounded predictive demand depth (0 disables).
    uint32_t demand_ahead = 0;
    // R14: the explicitly approximate route policy. Off by default; every value
    // is published in /health and in each response's `route_policy`.
    uint32_t route_tail_rank = 0;
    uint32_t verify_entry_cap = 0;
    bool verify_rank_fold = false;
};

// Names this build parses and accepts. Anything else is reported in `notes` and
// the default is kept: a typo in the file must not stop the title from serving.
// `notes` is also used for values that are syntactically valid but out of range.
struct TitleConfigParse {
    TitleConfig config;
    std::vector<std::string> notes;
    // Keys that parsed and were applied, in file order, so /health can show the
    // effective settings without re-reading the file.
    std::vector<std::string> applied;
    // Keys this build recognizes but cannot honour in this configuration
    // (for example a performance mode with no implementation here). They are
    // distinct from typos, and both are reported.
    std::vector<std::string> unsupported;
};

TitleConfigParse parse_title_config_full(const std::string& text);

// Convenience wrapper that keeps the original signature used by the title.
inline TitleConfig parse_title_config(const std::string& text, std::vector<std::string>* notes = nullptr) {
    TitleConfigParse parsed = parse_title_config_full(text);
    if (notes) *notes = parsed.notes;
    return parsed.config;
}

// The effective settings as a JSON object fragment (no surrounding braces),
// suitable for /health and a receipt. Values are escaped.
std::string title_config_json(const TitleConfigParse&);

// The packed route phase for a request phase name: prefill, decode, draft.
bool route_phase_from_name(const std::string& name, uint32_t& phase);

} // namespace ps5_native
