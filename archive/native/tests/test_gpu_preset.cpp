// SPDX-License-Identifier: MIT
#include "ps5_native/gpu_preset.hpp"

#include <cstdio>
#include <stdexcept>

namespace {
using namespace ps5_native;
void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
}

int main() {
    try {
        Qwen4ExpSession::Config config;
        // The reference defaults are all off and are named "reference".
        check(preset_name(config) == "reference", "default config is not the reference preset");
        check(!config.gpu_qsa_attention && !config.gpu_hc && !config.gpu_ple,
              "default config enabled a device stage");
        // Every named preset exists and applies exactly its flags.
        int presets = 0;
        for (const auto& preset : kGpuPresets) {
            Qwen4ExpSession::Config applied;
            check(apply_gpu_preset(applied, preset.name), "named preset was rejected");
            check(preset_name(applied) == preset.name, "applied preset does not report its own name");
            check(applied.gpu_qsa_attention == preset.qsa_attention &&
                  applied.gpu_qsa_norm == preset.qsa_norm &&
                  applied.gpu_qsa_pool == preset.qsa_pool &&
                  applied.gpu_qsa_scores == preset.qsa_scores &&
                  applied.gpu_qsa_select == preset.qsa_select &&
                  applied.gpu_hc == preset.hc && applied.gpu_ple == preset.ple,
                  "preset flags differ from its table entry");
            ++presets;
        }
        check(presets == 5, "unexpected preset count");
        // The "all" preset must enable every opt-in device stage.
        Qwen4ExpSession::Config all;
        check(apply_gpu_preset(all, "all"), "all preset was rejected");
        check(all.gpu_qsa_norm && all.gpu_qsa_pool && all.gpu_qsa_scores && all.gpu_qsa_select &&
              all.gpu_qsa_attention && all.gpu_hc && all.gpu_ple, "all preset left a stage off");
        // Unknown names are refused and leave the configuration untouched.
        Qwen4ExpSession::Config untouched;
        check(!apply_gpu_preset(untouched, "not-a-preset"), "unknown preset was accepted");
        check(preset_name(untouched) == "reference", "rejected preset changed the config");
        // A hand-set combination reports "custom", and its JSON says so.
        Qwen4ExpSession::Config custom;
        custom.gpu_qsa_norm = true;
        check(preset_name(custom) == "custom", "hand-set flags were reported as a preset");
        const std::string json = preset_json(custom);
        check(json.find("\"preset\":\"custom\"") != std::string::npos, "preset JSON lacks the name");
        check(json.find("\"gpu_qsa_norm\":true") != std::string::npos, "preset JSON lacks a flag");
        check(json.find("\"gpu_hc\":false") != std::string::npos, "preset JSON lacks a disabled flag");
        std::printf("{\"schema\":\"strata-native-gpu-preset-v1\",\"status\":\"ok\","
                    "\"presets\":%d,\"default\":\"%s\"}\n", presets, preset_name(Qwen4ExpSession::Config{}).c_str());
        return 0;
    } catch (const std::exception& error) {
        std::printf("{\"schema\":\"strata-native-gpu-preset-v1\",\"status\":\"error\","
                    "\"error\":\"%s\"}\n", error.what());
        return 1;
    }
}
