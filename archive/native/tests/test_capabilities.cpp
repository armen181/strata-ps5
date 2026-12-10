// SPDX-License-Identifier: MIT
// R17: the capability report must refuse to claim anything this build cannot do.
// A title that silently omits an unimplemented requirement lets a receipt cite a
// number the code never produced.
#include "ps5_native/capabilities.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>

namespace {
using namespace ps5_native;
void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }

bool contains(const std::string& text, const std::string& needle) {
    return text.find(needle) != std::string::npos;
}

void defaults_are_honest() {
    CapabilityInputs in;
    const CapabilityReport report = capability_report(in);
    check(report.quality_mode == "full", "the default quality mode is not full");
    // Every requirement id is present, so a missing one is visible.
    for (int r = 1; r <= 18; ++r) {
        const std::string id = "R" + (r < 10 ? std::string("0") : std::string()) + std::to_string(r);
        bool found = false;
        for (const auto& c : report.items) if (c.id == id) found = true;
        if (!found) throw std::runtime_error("the capability report omits " + id);
    }
    // The large-prefill and kernel claims are refused in the default build.
    const std::string json = report.json();
    for (const char* needle : {"\"status\":\"not_implemented\"", "large-batch", "DFlash2",
                               "\"cannot_claim\"", "measured per-kernel head"})
        check(contains(json, needle), "the report does not state an unimplemented capability");
    check(contains(json, "\"id\":\"R11\",\"name\":\"large-batch layer-major prefill\",\"status\":\"not_implemented\""),
          "R11 is not reported as unimplemented");
    check(contains(json, "\"id\":\"R06\",\"name\":\"asynchronous device execution\",\"status\":\"not_implemented\""),
          "R06 is not reported as unimplemented");
}

void enabled_settings_are_reflected() {
    CapabilityInputs in;
    in.planned_dense_residency = true;
    in.profile_enabled = true;
    in.expert_cache_bytes = 2u << 30;
    in.expert_workers = 6;
    in.gpu_timestamps = true;
    const CapabilityReport report = capability_report(in);
    const std::string json = report.json();
    check(contains(json, "\"id\":\"R01\""), "R01 is missing");
    bool r03 = false, r04 = false, r16 = false;
    for (const auto& c : report.items) {
        if (c.id == "R03" && c.enabled) r03 = true;
        if (c.id == "R04" && c.enabled && contains(c.detail, "2147483648")) r04 = true;
        if (c.id == "R16" && c.enabled && contains(c.detail, "6")) r16 = true;
    }
    check(r03, "planned residency was not reflected in R03");
    check(r04, "the byte budget was not reflected in R04");
    check(r16, "the worker count was not reflected in R16");
    check(contains(json, "\"enabled\":true"), "no capability reports itself enabled");
}

// The fast kernel is reported honestly: absent, one token, or a window.
void fast_kernel_is_reported() {
    CapabilityInputs off;
    const std::string absent = capability_report(off).json();
    check(contains(absent, "\"id\":\"R08\",\"name\":\"specialized quantized kernels\",\"status\":\"not_implemented\""),
          "R08 is not refused when no fast kernel is enabled");
    check(contains(absent, "fast quantized head/expert kernels"),
          "the absent fast kernel is not listed as unclaimable");
    CapabilityInputs single;
    single.fast_gemv = true;
    const std::string one = capability_report(single).json();
    check(contains(one, "\"id\":\"R08\",\"name\":\"specialized quantized kernels\",\"status\":\"partial\""),
          "an enabled fast kernel is not reported as partial");
    check(contains(one, "one token only"), "a one-token kernel was reported as multi-token");
    CapabilityInputs multi = single;
    multi.fast_gemv_multi_token = true;
    const std::string window = capability_report(multi).json();
    check(contains(window, "1..8 token windows"), "the multi-token window is not reported");
    check(contains(window, "measured per-kernel head"),
          "the missing per-kernel measurement is not stated");
}

void approximate_is_labelled() {
    CapabilityInputs in;
    in.route_tail_rank = 5;
    in.verify_entry_cap = 20;
    in.verify_rank_fold = true;
    const CapabilityReport report = capability_report(in);
    check(report.quality_mode == "approximate", "an approximate policy did not change the quality mode");
    bool refused = false;
    for (const auto& text : report.cannot_claim)
        if (contains(text, "exact full-route output")) refused = true;
    check(refused, "the approximate mode does not refuse an exactness claim");
    check(contains(report.json(), "tail rank 5, entry cap 20, rank fold"),
          "the approximate policy details are missing");
}

void dflash2_is_refused() {
    CapabilityInputs in;
    in.draft_kind = "dflash2";
    const CapabilityReport report = capability_report(in);
    // Selecting DFlash2 must not make the build claim it: there is no
    // implementation, so the item stays not_implemented and the claim is refused.
    bool status = false;
    for (const auto& c : report.items)
        if (c.id == "R12") status = c.status == "not_implemented";
    check(status, "DFlash2 was reported as anything but unimplemented");
    bool listed = false;
    for (const auto& text : report.cannot_claim)
        if (contains(text, "DFlash2")) listed = true;
    check(listed, "a DFlash2 claim is not refused");
}

void gpu_timestamp_gap_is_named() {
    CapabilityInputs in;
    in.gpu_timestamps = false;
    in.gpu_timestamp_unavailable = "queue reports 0 timestamp valid bits";
    const CapabilityReport report = capability_report(in);
    check(contains(report.json(), "queue reports 0 timestamp valid bits"),
          "the timestamp-unavailable reason is not published");
}
} // namespace

int main() {
    try {
        defaults_are_honest();
        enabled_settings_are_reflected();
        fast_kernel_is_reported();
        approximate_is_labelled();
        dflash2_is_refused();
        gpu_timestamp_gap_is_named();
        std::puts("{\"schema\":\"strata-native-capabilities-check-v1\",\"status\":\"ok\","
                  "\"requirements\":18,\"refuses_unimplemented_claims\":true,"
                  "\"quality_mode_labelled\":true,\"ps5_gpu_tested\":false,\"inference_available\":false}");
        return 0;
    } catch (const std::exception& error) {
        std::printf("{\"schema\":\"strata-native-capabilities-check-v1\",\"status\":\"error\",\"error\":\"%s\"}\n",
                    error.what());
        return 1;
    }
}
