// SPDX-License-Identifier: MIT
#include "ps5_native/title_config.hpp"

#include <cstdio>

namespace ps5_native {
namespace {

std::string trim(const std::string& value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return std::string();
    const auto last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
}

bool truth(const std::string& value) {
    return value == "1" || value == "true" || value == "on" || value == "yes";
}

bool falsity(const std::string& value) {
    return value == "0" || value == "false" || value == "off" || value == "no" || value.empty();
}

// Parses an unsigned integer with no sign, no trailing characters and a range
// check. Returns false so the caller can report the key and keep the default
// instead of throwing.
bool number(const std::string& value, uint64_t low, uint64_t high, uint64_t& out) {
    if (value.empty() || value.size() > 12) return false;
    for (unsigned char c : value) if (c < '0' || c > '9') return false;
    uint64_t parsed = 0;
    for (unsigned char c : value) parsed = parsed * 10 + uint64_t(c - '0');
    if (parsed < low || parsed > high) return false;
    out = parsed;
    return true;
}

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

} // namespace

TitleConfigParse parse_title_config_full(const std::string& text) {
    TitleConfigParse out;
    const auto note = [&](const std::string& message) { out.notes.push_back(message); };
    const auto applied = [&](const std::string& key) { out.applied.push_back(key); };
    size_t at = 0;
    while (at <= text.size()) {
        const size_t end = text.find('\n', at);
        const std::string line = trim(text.substr(at, end == std::string::npos ? std::string::npos : end - at));
        at = end == std::string::npos ? text.size() + 1 : end + 1;
        if (line.empty() || line[0] == '#') continue;
        const size_t equals = line.find('=');
        if (equals == std::string::npos) {
            note("ignored line without '=': " + line);
            continue;
        }
        const std::string key = trim(line.substr(0, equals));
        const std::string value = trim(line.substr(equals + 1));
        uint64_t parsed = 0;
        if (key == "gpu_preset") {
            if (value.empty()) note("gpu_preset is empty; keeping " + out.config.gpu_preset);
            else { out.config.gpu_preset = value; applied(key); }
        } else if (key == "mtp_pack") {
            out.config.mtp_pack = value;
            applied(key);
        } else if (key == "prefix_cache") {
            if (truth(value)) { out.config.prefix_cache = true; applied(key); }
            else if (falsity(value)) { out.config.prefix_cache = false; applied(key); }
            else note("prefix_cache must be 0/1/true/false; keeping the default");
        } else if (key == "context_tokens") {
            if (!number(value, 4096, 32768, parsed))
                note("context_tokens must be an integer 4096..32768; keeping " +
                     std::to_string(out.config.context_tokens));
            else { out.config.context_tokens = uint32_t(parsed); applied(key); }
        } else if (key == "profile") {
            if (value == "off" || value == "counters" || value == "phases") {
                out.config.profile = value;
                applied(key);
            } else {
                note("profile must be off, counters or phases; keeping " + out.config.profile);
            }
        } else if (key == "planned_dense_residency") {
            if (truth(value)) { out.config.planned_dense_residency = true; applied(key); }
            else if (falsity(value)) { out.config.planned_dense_residency = false; applied(key); }
            else note("planned_dense_residency must be 0/1/true/false; keeping the default");
        } else if (key == "cache_event_entries") {
            if (!number(value, 0, 65536, parsed))
                note("cache_event_entries must be an integer 0..65536; keeping 0");
            else { out.config.cache_event_entries = uint32_t(parsed); applied(key); }
        } else if (key == "expert_cache_mib") {
            if (!number(value, 0, 8192, parsed))
                note("expert_cache_mib must be an integer 0..8192; keeping the plan figure");
            else { out.config.expert_cache_mib = uint32_t(parsed); applied(key); }
        } else if (key == "expert_staging_mib") {
            if (!number(value, 0, 8192, parsed))
                note("expert_staging_mib must be an integer 0..8192; keeping the plan figure");
            else { out.config.expert_staging_mib = uint32_t(parsed); applied(key); }
        } else if (key == "expert_cache_policy") {
            if (value == "global" || value == "partition") {
                out.config.expert_cache_policy = value;
                applied(key);
            } else {
                note("expert_cache_policy must be global or partition; keeping " +
                     out.config.expert_cache_policy);
            }
        } else if (key == "io_workers") {
            if (!number(value, 0, 32, parsed))
                note("io_workers must be an integer 0..32; keeping the compiled default");
            else { out.config.io_workers = uint32_t(parsed); applied(key); }
        } else if (key == "expert_predict") {
            if (!number(value, 0, 30, parsed)) note("expert_predict must be an integer 0..30; keeping 0");
            else { out.config.expert_predict = uint32_t(parsed); applied(key); }
        } else if (key == "expert_slot_classes") {
            if (value == "proportional" || value == "largest") { out.config.expert_slot_classes = value; applied(key); }
            else note("expert_slot_classes must be proportional or largest; keeping largest");
        } else if (key == "mtp_expert_slots") {
            if (!number(value, 0, 1024, parsed)) note("mtp_expert_slots must be an integer 0..1024; keeping 0");
            else { out.config.mtp_expert_slots = uint32_t(parsed); applied(key); }
        } else if (key == "kernel_bench") {
            if (truth(value)) { out.config.kernel_bench = true; applied(key); }
            else if (falsity(value)) { out.config.kernel_bench = false; applied(key); }
            else note("kernel_bench must be 0/1; keeping 0");
        } else if (key == "apr_probe") {
            if (truth(value)) { out.config.apr_probe = true; applied(key); }
            else if (falsity(value)) { out.config.apr_probe = false; applied(key); }
            else note("apr_probe must be 0/1; keeping 0");
        } else if (key == "fast_gemv") {
            if (truth(value)) { out.config.fast_gemv = true; applied(key); }
            else if (falsity(value)) { out.config.fast_gemv = false; applied(key); }
            else note("fast_gemv must be 0/1/true/false; keeping the default");
        } else if (key == "expert_pack_build") {
            if (truth(value)) { out.config.expert_pack_build = true; applied(key); }
            else if (falsity(value)) { out.config.expert_pack_build = false; applied(key); }
            else note("expert_pack_build must be 0/1; keeping 0");
        } else if (key == "expert_pack_remote") {
            if (value.find(':') == std::string::npos) note("expert_pack_remote must be host:port; keeping none");
            else { out.config.expert_pack_remote = value; applied(key); }
        } else if (key == "model") {
            if (value.empty() || value[0] != '/') note("model must be an absolute path; keeping the built-in candidates");
            else { out.config.model = value; applied(key); }
        } else if (key == "model_quant") {
            if (value.empty() || value.size() > 32) note("model_quant must be 1..32 characters; keeping the default");
            else { out.config.model_quant = value; applied(key); }
        } else if (key == "expert_pack2") {
            if (value.empty() || value[0] != '/') note("expert_pack2 must be an absolute path; keeping none");
            else { out.config.expert_pack2 = value; applied(key); }
        } else if (key == "expert_pack") {
            if (value.empty() || value[0] != '/') note("expert_pack must be an absolute path; keeping none");
            else { out.config.expert_pack = value; applied(key); }
        } else if (key == "memory_reserve_mib") {
            if (!number(value, 256, 4096, parsed)) note("memory_reserve_mib must be an integer 256..4096; keeping 1536");
            else { out.config.memory_reserve_mib = uint32_t(parsed); applied(key); }
        } else if (key == "cpu_workers") {
            if (!number(value, 0, 15, parsed)) note("cpu_workers must be an integer 0..15; keeping 0");
            else { out.config.cpu_workers = uint32_t(parsed); applied(key); }
        } else if (key == "expert_group") {
            if (truth(value)) { out.config.expert_group = true; applied(key); }
            else if (falsity(value)) { out.config.expert_group = false; applied(key); }
            else note("expert_group must be 0/1/true/false; keeping the default");
        } else if (key == "prefill_layer_major") {
            if (!number(value, 0, 4096, parsed) || (parsed && parsed < 64))
                note("prefill_layer_major must be 0 or 64..4096 tokens; keeping 0");
            else { out.config.prefill_layer_major = uint32_t(parsed); applied(key); }
        } else if (key == "io_depth") {
            if (!number(value, 0, 1024, parsed))
                note("io_depth must be an integer 0..1024; keeping the compiled default");
            else {
                out.config.io_depth = uint32_t(parsed);
                applied(key);
                // Applied: each expert reader submits up to io_depth role reads
                // together (kernel AIO on the console). Every job still owns a
                // staging slot, so the slot count bounds the effective depth.
                if (parsed && parsed < 3)
                    note("io_depth below 3 holds less than one expert (3 role reads); using one expert per batch");
            }
        } else if (key == "demand_ahead") {
            if (!number(value, 0, 2, parsed))
                note("demand_ahead must be an integer 0..2; keeping 0");
            else {
                out.config.demand_ahead = uint32_t(parsed);
                applied(key);
                if (parsed) out.unsupported.push_back(
                    "demand_ahead is recorded but not yet applied: no predictive reader exists in this build");
            }
        } else if (key == "route_tail_rank") {
            if (!number(value, 0, 9, parsed))
                note("route_tail_rank must be an integer 0..9; keeping 0 (full routing)");
            else {
                out.config.route_tail_rank = uint32_t(parsed);
                applied(key);
                if (parsed) out.unsupported.push_back(
                    "route_tail_rank changes the output: this is the approximate quality mode, "
                    "not full-route parity");
            }
        } else if (key == "verify_entry_cap") {
            if (!number(value, 0, 80, parsed))
                note("verify_entry_cap must be an integer 0..80; keeping 0 (full routing)");
            else {
                out.config.verify_entry_cap = uint32_t(parsed);
                applied(key);
                if (parsed) out.unsupported.push_back(
                    "verify_entry_cap changes the output: this is the approximate quality mode, "
                    "not full-route parity");
            }
        } else if (key == "verify_rank_fold") {
            if (truth(value)) { out.config.verify_rank_fold = true; applied(key); }
            else if (falsity(value)) { out.config.verify_rank_fold = false; applied(key); }
            else note("verify_rank_fold must be 0/1/true/false; keeping the default");
        } else {
            note("unknown key: " + key);
            out.unsupported.push_back(key);
        }
    }
    return out;
}

std::string title_config_json(const TitleConfigParse& parsed) {
    const TitleConfig& c = parsed.config;
    // Named `config_profile` on purpose: a chat response carries its own
    // per-request `profile` object, and two different values under one key
    // would silently shadow each other.
    std::string out = "\"config_profile\":\"" + c.profile + "\"";
    out += ",\"planned_dense_residency\":" + std::string(c.planned_dense_residency ? "true" : "false");
    out += ",\"cache_event_entries\":" + std::to_string(c.cache_event_entries);
    out += ",\"expert_cache_mib\":" + std::to_string(c.expert_cache_mib);
    out += ",\"expert_staging_mib\":" + std::to_string(c.expert_staging_mib);
    out += ",\"expert_cache_policy\":\"" + c.expert_cache_policy + "\"";
    out += ",\"io_workers\":" + std::to_string(c.io_workers);
    out += ",\"prefill_layer_major\":" + std::to_string(c.prefill_layer_major);
    out += ",\"expert_group\":" + std::string(c.expert_group ? "true" : "false");
    out += ",\"cpu_workers\":" + std::to_string(c.cpu_workers);
    out += ",\"memory_reserve_mib\":" + std::to_string(c.memory_reserve_mib);
    out += ",\"model\":\"" + c.model + "\"";
    out += ",\"model_quant\":\"" + c.model_quant + "\"";
    out += ",\"expert_pack\":\"" + c.expert_pack + "\"";
    out += ",\"expert_pack_remote\":\"" + c.expert_pack_remote + "\"";
    out += ",\"expert_pack2\":\"" + c.expert_pack2 + "\"";
    out += ",\"fast_gemv\":" + std::string(c.fast_gemv ? "true" : "false");
    out += ",\"apr_probe\":" + std::string(c.apr_probe ? "true" : "false");
    out += ",\"kernel_bench\":" + std::string(c.kernel_bench ? "true" : "false");
    out += ",\"mtp_expert_slots\":" + std::to_string(c.mtp_expert_slots);
    out += ",\"expert_slot_classes\":\"" + c.expert_slot_classes + "\"";
    out += ",\"expert_predict\":" + std::to_string(c.expert_predict);
    out += ",\"io_depth\":" + std::to_string(c.io_depth);
    out += ",\"demand_ahead\":" + std::to_string(c.demand_ahead);
    out += ",\"route_tail_rank\":" + std::to_string(c.route_tail_rank);
    out += ",\"verify_entry_cap\":" + std::to_string(c.verify_entry_cap);
    out += ",\"verify_rank_fold\":" + std::string(c.verify_rank_fold ? "true" : "false");
    out += ",\"applied_keys\":[";
    for (size_t i = 0; i < parsed.applied.size(); ++i) {
        if (i) out += ',';
        out += quoted(parsed.applied[i]);
    }
    out += "],\"unsupported\":[";
    for (size_t i = 0; i < parsed.unsupported.size(); ++i) {
        if (i) out += ',';
        out += quoted(parsed.unsupported[i]);
    }
    out += "],\"notes\":[";
    for (size_t i = 0; i < parsed.notes.size(); ++i) {
        if (i) out += ',';
        out += quoted(parsed.notes[i]);
    }
    out += "]";
    return out;
}

bool route_phase_from_name(const std::string& name, uint32_t& phase) {
    if (name == "prefill") { phase = 0; return true; }
    if (name == "decode") { phase = 1; return true; }
    if (name == "draft") { phase = 2; return true; }
    if (name == "other") { phase = 3; return true; }
    return false;
}

} // namespace ps5_native
