// SPDX-License-Identifier: MIT
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ps5_native {

// R17: what this build can and cannot do, computed from the build and the
// effective settings rather than from prose. A requirement is only reported
// `implemented` when the code path exists in this build; `partial` names what is
// missing; `not_implemented` is a refusal, not a plan.
//
// The purpose is to make a receipt unable to claim parity it does not have. If
// /health says `prefill.large_batch = not_implemented`, nobody can cite a large
// prefill number from this title.
struct Capability {
    std::string id;          // requirement id, e.g. "R11"
    std::string name;        // short human name
    // implemented | partial | not_implemented
    std::string status;
    // Effective in this configuration? A `partial` capability can be on.
    bool enabled = false;
    // What is missing, or what was measured. Empty when nothing needs saying.
    std::string detail;
};

struct CapabilityReport {
    std::vector<Capability> items;
    // Quality mode of the routing path this build was configured with.
    std::string quality_mode = "full";
    // Anything the build must not be used to claim.
    std::vector<std::string> cannot_claim;
    std::string json() const;
};

// Builds the report from the settings that actually constructed the session.
struct CapabilityInputs {
    bool planned_dense_residency = false;
    bool profile_enabled = false;
    bool cache_events = false;
    size_t expert_cache_bytes = 0;
    uint32_t expert_workers = 0;
    uint32_t demand_ahead = 0;
    uint32_t route_tail_rank = 0;
    uint32_t verify_entry_cap = 0;
    bool verify_rank_fold = false;
    std::string kv_format = "fp32";
    std::string draft_kind = "off";
    bool context_over_32k = false;
    bool gpu_qsa_attention = false;
    bool gpu_hc = false;
    bool gpu_ple = false;
    bool gpu_timestamps = false;
    std::string gpu_timestamp_unavailable;
    // Fast quantized kernels: a one-token word-load kernel, and/or the same
    // kernel extended to a 1..8 token window (one weight read per window).
    bool fast_gemv = false;
    bool fast_gemv_multi_token = false;
};

CapabilityReport capability_report(const CapabilityInputs&);

} // namespace ps5_native
