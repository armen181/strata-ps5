// SPDX-License-Identifier: MIT
// The title's `key = value` settings file. A console title cannot be handed a
// shell environment, so this file is how a preset, an MTP pack, the prefix cache
// and the context are selected; environment variables still override it for
// development. The parser must never abort the title over a typo.
#include "ps5_native/title_config.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace ps5_native;
void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }

void defaults_and_overrides() {
    std::vector<std::string> notes;
    const TitleConfig defaults = parse_title_config("", &notes);
    check(defaults.gpu_preset == "reference", "default preset changed");
    check(defaults.mtp_pack.empty(), "default MTP pack is not empty");
    check(!defaults.prefix_cache, "default prefix cache is on");
    check(defaults.context_tokens == 32768, "default context changed");
    check(notes.empty(), "an empty file produced notes");

    notes.clear();
    const TitleConfig config = parse_title_config(
        "# a comment\r\n"
        "\r\n"
        "gpu_preset = qsa\r\n"
        "mtp_pack=/data/strata/mtp-native.gguf\r\n"
        "prefix_cache = 1\r\n"
        "context_tokens = 8192\r\n",
        &notes);
    check(config.gpu_preset == "qsa", "gpu_preset not applied");
    check(config.mtp_pack == "/data/strata/mtp-native.gguf", "mtp_pack not applied");
    check(config.prefix_cache, "prefix_cache not applied");
    check(config.context_tokens == 8192, "context_tokens not applied");
    check(notes.empty(), "a valid file produced notes");
}

// R17: every performance control parses into a real field, an unsupported mode
// is named instead of silently ignored, and the effective settings serialize as
// one JSON object fragment for /health.
void performance_controls() {
    TitleConfigParse parsed = parse_title_config_full(
        "profile = phases\n"
        "planned_dense_residency = true\n"
        "cache_event_entries = 4096\n"
        "expert_cache_mib = 2048\n"
        "expert_staging_mib = 512\n"
        "expert_cache_policy = global\n"
        "io_workers = 6\n"
        "io_depth = 8\n"
        "demand_ahead = 2\n");
    const TitleConfig& c = parsed.config;
    check(c.profile == "phases", "profile not applied");
    check(c.planned_dense_residency, "planned_dense_residency not applied");
    check(c.cache_event_entries == 4096, "cache_event_entries not applied");
    check(c.expert_cache_mib == 2048, "expert_cache_mib not applied");
    check(c.expert_staging_mib == 512, "expert_staging_mib not applied");
    check(c.expert_cache_policy == "global", "expert_cache_policy not applied");
    check(c.io_workers == 6, "io_workers not applied");
    check(c.io_depth == 8, "io_depth not applied");
    check(c.demand_ahead == 2, "demand_ahead not applied");
    // Every key was applied, and the two modes with no implementation are named
    // as unsupported rather than presented as effective.
    check(parsed.applied.size() == 9, "not every accepted key was recorded as applied");
    // io_depth is applied (batched expert reads); demand_ahead still has no
    // predictive reader and must be named as unsupported.
    check(parsed.unsupported.size() == 1, "the unimplemented mode was not reported");
    bool named_depth = false, named_ahead = false;
    for (const auto& text : parsed.unsupported) {
        if (text.find("io_depth") != std::string::npos) named_depth = true;
        if (text.find("demand_ahead") != std::string::npos) named_ahead = true;
    }
    check(!named_depth && named_ahead, "io_depth reported unsupported, or demand_ahead not named");
    const std::string json = title_config_json(parsed);
    for (const char* key : {"\"config_profile\":\"phases\"", "\"planned_dense_residency\":true",
                            "\"expert_cache_mib\":2048", "\"applied_keys\"", "\"unsupported\""})
        check(json.find(key) != std::string::npos, "the effective-settings JSON lacks a field");
    // Invalid values keep the default and are noted, one note per bad line.
    TitleConfigParse bad = parse_title_config_full(
        "profile = verbose\n"
        "expert_cache_mib = 99999\n"
        "expert_staging_mib = -1\n"
        "expert_cache_policy = random\n"
        "io_workers = 64\n"
        "io_depth = abc\n"
        "demand_ahead = 7\n"
        "cache_event_entries = -3\n");
    check(bad.config.profile == "off", "an invalid profile was accepted");
    check(bad.config.expert_cache_mib == 0, "an out-of-range cache budget was accepted");
    check(bad.config.expert_staging_mib == 0, "a negative staging budget was accepted");
    check(bad.config.expert_cache_policy == "partition", "an unknown cache policy was accepted");
    check(bad.config.io_workers == 0, "an out-of-range worker count was accepted");
    check(bad.config.io_depth == 0, "a non-numeric depth was accepted");
    check(bad.config.demand_ahead == 0, "an out-of-range ahead depth was accepted");
    check(bad.config.cache_event_entries == 0, "a negative event cap was accepted");
    check(bad.notes.size() == 8, "not every invalid value was reported");
    check(bad.applied.empty(), "an invalid value was recorded as applied");
    // R14 route policy keys parse, and an enabled approximation is reported as
    // unsupported-for-parity rather than as an ordinary applied setting.
    {
        TitleConfigParse approx = parse_title_config_full(
            "route_tail_rank = 5\nverify_entry_cap = 20\nverify_rank_fold = 1\n");
        check(approx.config.route_tail_rank == 5, "route_tail_rank not applied");
        check(approx.config.verify_entry_cap == 20, "verify_entry_cap not applied");
        check(approx.config.verify_rank_fold, "verify_rank_fold not applied");
        check(approx.applied.size() == 3, "route policy keys were not recorded as applied");
        check(approx.unsupported.size() == 2, "the approximate mode was not named");
        bool named_tail = false, named_cap = false;
        for (const auto& text : approx.unsupported) {
            if (text.find("route_tail_rank") != std::string::npos) named_tail = true;
            if (text.find("verify_entry_cap") != std::string::npos) named_cap = true;
        }
        check(named_tail && named_cap, "the approximate policy was not labelled");
        const std::string json = title_config_json(approx);
        check(json.find("\"route_tail_rank\":5") != std::string::npos, "route policy JSON lacks the tail rank");
        check(json.find("\"verify_entry_cap\":20") != std::string::npos, "route policy JSON lacks the cap");
        TitleConfigParse bad = parse_title_config_full(
            "route_tail_rank = 10\nverify_entry_cap = 200\nverify_rank_fold = maybe\n");
        check(bad.config.route_tail_rank == 0, "an out-of-range tail rank was accepted");
        check(bad.config.verify_entry_cap == 0, "an out-of-range verify cap was accepted");
        check(bad.notes.size() == 3, "bad route-policy values were not reported");
        check(bad.applied.empty(), "a bad route-policy value was recorded as applied");
    }
    // Route phases are explicit, and an unknown name is refused.
    uint32_t phase = 9;
    check(route_phase_from_name("prefill", phase) && phase == 0, "prefill phase differs");
    check(route_phase_from_name("decode", phase) && phase == 1, "decode phase differs");
    check(route_phase_from_name("draft", phase) && phase == 2, "draft phase differs");
    check(!route_phase_from_name("warmup", phase), "an unknown phase name was accepted");
}

void typos_do_not_stop_serving() {
    std::vector<std::string> notes;
    const TitleConfig config = parse_title_config(
        "gpu_preset = qsa\n"
        "context_tokens = 999999\n"
        "prefix_cache = maybe\n"
        "unknown_key = 3\n"
        "a line without an equals sign\n",
        &notes);
    // The valid line still applies; every bad line keeps its default and is
    // reported.
    check(config.gpu_preset == "qsa", "a valid line was dropped because of other lines");
    check(config.context_tokens == 32768, "out-of-range context was accepted");
    check(!config.prefix_cache, "malformed boolean was accepted");
    check(notes.size() == 4, "unexpected note count for the rejected lines");
    check(notes[0].find("context_tokens") != std::string::npos, "context note is not specific");
    check(notes[1].find("prefix_cache") != std::string::npos, "boolean note is not specific");
    check(notes[2].find("unknown_key") != std::string::npos, "unknown key note is not specific");
    check(notes[3].find("'='") != std::string::npos, "malformed line note is not specific");

    // Bounds are inclusive.
    check(parse_title_config("context_tokens = 4096\n").context_tokens == 4096, "lower bound rejected");
    check(parse_title_config("context_tokens = 32768\n").context_tokens == 32768, "upper bound rejected");
    check(parse_title_config("context_tokens = 32769\n").context_tokens == 32768, "above upper bound accepted");
    check(parse_title_config("context_tokens = 4095\n").context_tokens == 32768, "below lower bound accepted");
    // Boolean spellings.
    check(parse_title_config("prefix_cache = yes\n").prefix_cache, "'yes' was not accepted");
    check(!parse_title_config("prefix_cache = off\n").prefix_cache, "'off' was not accepted");
    check(parse_title_config("mtp_pack =\n").mtp_pack.empty(), "an emptied mtp_pack is not empty");
}
} // namespace

int main() {
    try {
        defaults_and_overrides();
        performance_controls();
        typos_do_not_stop_serving();
        std::printf("{\"schema\":\"strata-native-title-config-v1\",\"status\":\"ok\","
                    "\"cases\":3,\"defaults\":true,\"overrides\":true,\"typos_report\":true,"
                    "\"performance_controls\":true}\n");
        return 0;
    } catch (const std::exception& error) {
        std::printf("{\"schema\":\"strata-native-title-config-v1\",\"status\":\"error\","
                    "\"error\":\"%s\"}\n", error.what());
        return 1;
    }
}
