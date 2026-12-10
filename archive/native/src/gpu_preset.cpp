// SPDX-License-Identifier: MIT
#include "ps5_native/gpu_preset.hpp"

#include <cstring>

namespace ps5_native {
namespace {
bool matches(const Qwen4ExpSession::Config& c, const GpuPreset& p) {
    return c.gpu_qsa_norm == p.qsa_norm && c.gpu_qsa_pool == p.qsa_pool &&
           c.gpu_qsa_scores == p.qsa_scores && c.gpu_qsa_select == p.qsa_select &&
           c.gpu_qsa_attention == p.qsa_attention && c.gpu_hc == p.hc && c.gpu_ple == p.ple;
}
const GpuPreset* find(const std::string& name) {
    for (const auto& preset : kGpuPresets)
        if (name == preset.name) return &preset;
    return nullptr;
}
} // namespace

bool apply_gpu_preset(Qwen4ExpSession::Config& config, const std::string& name) {
    const GpuPreset* preset = find(name);
    if (!preset) return false;
    config.gpu_qsa_norm = preset->qsa_norm;
    config.gpu_qsa_pool = preset->qsa_pool;
    config.gpu_qsa_scores = preset->qsa_scores;
    config.gpu_qsa_select = preset->qsa_select;
    config.gpu_qsa_attention = preset->qsa_attention;
    config.gpu_hc = preset->hc;
    config.gpu_ple = preset->ple;
    return true;
}

std::string preset_name(const Qwen4ExpSession::Config& config) {
    for (const auto& preset : kGpuPresets)
        if (matches(config, preset)) return preset.name;
    return "custom";
}

std::string preset_json(const Qwen4ExpSession::Config& config) {
    const auto flag = [](bool value) { return value ? "true" : "false"; };
    std::string out = "\"preset\":\"";
    out += preset_name(config);
    out += "\",\"gpu_qsa_norm\":";
    out += flag(config.gpu_qsa_norm);
    out += ",\"gpu_qsa_pool\":";
    out += flag(config.gpu_qsa_pool);
    out += ",\"gpu_qsa_scores\":";
    out += flag(config.gpu_qsa_scores);
    out += ",\"gpu_qsa_select\":";
    out += flag(config.gpu_qsa_select);
    out += ",\"gpu_qsa_attention\":";
    out += flag(config.gpu_qsa_attention);
    out += ",\"gpu_hc\":";
    out += flag(config.gpu_hc);
    out += ",\"gpu_ple\":";
    out += flag(config.gpu_ple);
    return out;
}

} // namespace ps5_native
