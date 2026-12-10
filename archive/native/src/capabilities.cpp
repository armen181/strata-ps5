// SPDX-License-Identifier: MIT
#include "ps5_native/capabilities.hpp"

#include <cstdio>
#include <utility>

namespace ps5_native {
namespace {

std::string quoted(const std::string& text) {
    std::string out = "\"";
    for (unsigned char c : text) {
        if (c == '"' || c == '\\') { out += '\\'; out += char(c); }
        else if (c < 0x20) { char e[8]; std::snprintf(e, sizeof(e), "\\u%04x", c); out += e; }
        else out += char(c);
    }
    out += '"';
    return out;
}

Capability item(const char* id, const char* name, const char* status, bool enabled, std::string detail) {
    Capability c;
    c.id = id;
    c.name = name;
    c.status = status;
    c.enabled = enabled;
    c.detail = std::move(detail);
    return c;
}

} // namespace

CapabilityReport capability_report(const CapabilityInputs& in) {
    CapabilityReport report;
    const bool approximate = in.route_tail_rank || in.verify_entry_cap;
    report.quality_mode = approximate ? "approximate" : "full";
    if (approximate) {
        report.cannot_claim.push_back(
            "exact full-route output: route_tail_rank/verify_entry_cap drop or redirect expert entries");
    }

    // R01: profiling exists and is off by default.
    report.items.push_back(item("R01", "phase profile and read accounting",
                                "implemented", in.profile_enabled,
                                std::string("profile ") + (in.profile_enabled ? "on" : "off") +
                                "; counters and intervals, GPU timestamps " +
                                (in.gpu_timestamps ? "available"
                                                   : "unavailable: " + in.gpu_timestamp_unavailable)));
    // R02: honest cache accounting is in the stream itself, always on.
    report.items.push_back(item("R02", "honest route and read counters", "implemented", true,
                                std::string("backpressure is not a miss; logical routes are captured ")
                                + "at routing; cache events " + (in.cache_events ? "captured" : "opt-in")));
    // R03: the inventory exists; planned residency is opt-in.
    report.items.push_back(item("R03", "enumerated dense inventory and planned residency", "implemented",
                                in.planned_dense_residency,
                                in.planned_dense_residency
                                    ? "residency settled once for the whole model before allocation"
                                    : "inventory enumerated; residency still follows constructor order"));
    // R04: byte-budgeted expert cache with size classes.
    report.items.push_back(item("R04", "byte-budgeted expert tier", "implemented",
                                in.expert_cache_bytes != 0,
                                in.expert_cache_bytes
                                    ? "persistent budget " + std::to_string(in.expert_cache_bytes) + " bytes"
                                    : "entry-count budget only"));
    // R05: predictions exist but no cross-layer predictor drives them yet.
    report.items.push_back(item("R05", "contiguous expert pack and demand overlap", "partial",
                                in.demand_ahead != 0,
                                "bounded predictive admission exists; the derived contiguous expert "
                                "pack and the predictive route hint are not wired into the trunk"));
    if (in.demand_ahead) report.cannot_claim.push_back(
        "contiguous expert-pack reads: this build still reads role-major tensors");
    // R06: no asynchronous device executor yet.
    report.items.push_back(item("R06", "asynchronous device execution", "not_implemented", false,
                                "every projection is a synchronous submit-and-wait"));
    report.cannot_claim.push_back("device-graph execution or a submits-per-token reduction");
    // R07: the residual graph is host-resident.
    report.items.push_back(item("R07", "GPU residual graph and MoE aggregation", "partial",
                                in.gpu_hc,
                                in.gpu_hc ? "HC boundaries on device; residual and MoE reduction still host-side"
                                          : "HC boundaries, residual and MoE reduction all host-side"));
    // R08: the fast word-load kernel exists for the model's stored formats, and
    // now serves 1..8 tokens with one weight read per window. It is still not the
    // Linux kernel set: no packed multi-row workgroup engine, no Q8 activations,
    // no fused gate/up, no measured head microbenchmark.
    report.items.push_back(item("R08", "specialized quantized kernels", in.fast_gemv ? "partial" : "not_implemented",
                                in.fast_gemv,
                                in.fast_gemv
                                    ? std::string("quant_gemv word-load kernel for BF16/IQ4_XS/IQ2_S/IQ2_XXS/Q2_0") +
                                          (in.fast_gemv_multi_token
                                               ? ", 1..8 token windows with one weight read per window"
                                               : ", one token only") +
                                          "; no packed multi-row engine, Q8 activations or fused gate/up"
                                    : "generic quant_rows/quant_rows_tiled shaders only"));
    if (!in.fast_gemv) report.cannot_claim.push_back("fast quantized head/expert kernels");
    report.cannot_claim.push_back("a measured per-kernel head or expert kernel profile");
    // R09: FP32 KV only.
    report.items.push_back(item("R09", "authoritative device QSA state and compressed KV",
                                in.kv_format == "fp32" ? "partial" : "implemented", true,
                                "kv_format " + in.kv_format +
                                (in.kv_format == "fp32" ? "; the CPU FP32 cache remains authoritative" : "")));
    // R10: GDN recurrence is on GPU, projections are separate.
    report.items.push_back(item("R10", "fused GDN projections and prompt chunks", "partial", true,
                                "recurrence on device; QKV/z/alpha/beta are separate synchronous projections"));
    // R11: no large-batch prefill.
    report.items.push_back(item("R11", "large-batch layer-major prefill", "not_implemented", false,
                                "prefill uses the same bounded window executor as decode"));
    report.cannot_claim.push_back("any prefill number above the configured window path");
    // R12: no DFlash2.
    report.items.push_back(item("R12", "DFlash2 drafter", "not_implemented", in.draft_kind == "dflash2",
                                in.draft_kind == "dflash2"
                                    ? "dflash2 selected but not implemented in this build"
                                    : "draft kind " + in.draft_kind + "; DFlash2 is not ported"));
    if (in.draft_kind == "dflash2") report.cannot_claim.push_back("DFlash2 drafting");
    // R13: MTP bridge confirmation.
    report.items.push_back(item("R13", "MTP bridge confirmation", "implemented", in.draft_kind == "mtp",
                                in.draft_kind == "mtp"
                                    ? "the cell before a verified window is rebuilt from the trunk row"
                                    : "MTP not loaded"));
    // R14: approximate policy, explicit.
    report.items.push_back(item("R14", "approximate route policy", "implemented", approximate,
                                approximate
                                    ? "tail rank " + std::to_string(in.route_tail_rank) + ", entry cap " +
                                          std::to_string(in.verify_entry_cap) +
                                          (in.verify_rank_fold ? ", rank fold" : "")
                                    : "full routing"));
    // R15: one ledger, no phase-aware loan yet.
    report.items.push_back(item("R15", "phase-aware memory admission", "partial", false,
                                "one allocation ledger; prefill scratch is not loaned to a drafter"));
    // R16: worker controls exist.
    report.items.push_back(item("R16", "bounded reader workers", "implemented", in.expert_workers != 0,
                                "expert_workers " + std::to_string(in.expert_workers)));
    // R17: settings and the manifest itself.
    report.items.push_back(item("R17", "effective settings and build manifest", "implemented", true,
                                "settings are parsed, refused by name when unknown, and published"));
    // R18: deferred.
    report.items.push_back(item("R18", "dual-SSD inference comparison", "not_implemented", false,
                                "deferred until single-device behaviour is understood"));
    report.cannot_claim.push_back("dual-SSD inference speedup");
    if (in.context_over_32k) report.cannot_claim.push_back("any context capacity above 32K");
    return report;
}

std::string CapabilityReport::json() const {
    std::string out = "{\"quality_mode\":";
    out += quoted(quality_mode);
    out += ",\"items\":[";
    for (size_t i = 0; i < items.size(); ++i) {
        if (i) out += ',';
        out += "{\"id\":" + quoted(items[i].id) + ",\"name\":" + quoted(items[i].name) +
               ",\"status\":" + quoted(items[i].status) +
               ",\"enabled\":" + (items[i].enabled ? "true" : "false") +
               ",\"detail\":" + quoted(items[i].detail) + "}";
    }
    out += "],\"cannot_claim\":[";
    for (size_t i = 0; i < cannot_claim.size(); ++i) {
        if (i) out += ',';
        out += quoted(cannot_claim[i]);
    }
    out += "]}";
    return out;
}

} // namespace ps5_native
