// SPDX-License-Identifier: MIT
#pragma once
#include "ps5_native/qwen4exp_session.hpp"

#include <string>

namespace ps5_native {

// Opt-in device-stage presets for the native title. The default stays
// `reference`: every GPU stage off, the unchanged CPU path, which is what the
// maintained tests compare against. A preset only sets the `gpu_*` flags; it
// never changes geometry, budgets or the sampling/serving behaviour.
//
// `preset_name()` and `preset_json()` report the effective configuration so
// /health, the engine log and a qualification receipt can state exactly which
// stages produced a measurement, instead of a caller having to infer it.
struct GpuPreset {
    const char* name;
    const char* description;
    bool qsa_norm, qsa_pool, qsa_scores, qsa_select, qsa_attention, hc, ple;
};

inline constexpr GpuPreset kGpuPresets[] = {
    // Reference: CPU QSA/HC/PLE, the maintained numerical baseline.
    {"reference", "every device stage off; CPU QSA/HC/PLE", false, false, false, false, false, false, false},
    // Attention only: the device KV cache and attention over CPU selection.
    {"qsa-attention", "GPU QSA attention only", false, false, false, false, true, false, false},
    // The full QSA pipeline: norm/RoPE, pooling, scoring, ranking, attention.
    {"qsa", "GPU QSA norm/RoPE, pooling, scoring, selection and attention",
     true, true, true, true, true, false, false},
    // HC boundaries and PLE recurrence on the device, QSA on the CPU (no device
    // KV copy, so the expert cache keeps that memory).
    {"hc-ple", "GPU HC boundaries and PLE recurrence; CPU QSA", false, false, false, false, false, true, true},
    // Everything that has a device implementation today.
    {"all", "GPU QSA stages, HC boundaries and PLE recurrence",
     true, true, true, true, true, true, true},
};

// Applies a named preset. Returns false for an unknown name and leaves the
// config untouched, so a caller that reads a name from an environment variable
// can log the rejection instead of silently running a different configuration.
bool apply_gpu_preset(Qwen4ExpSession::Config&, const std::string& name);

// Name of the preset whose flags match `config`, or "custom" when they match
// none of them (for example when a caller sets flags directly).
std::string preset_name(const Qwen4ExpSession::Config&);

// The effective stage flags as a JSON object fragment (no surrounding braces),
// suitable for /health, logs and receipts.
std::string preset_json(const Qwen4ExpSession::Config&);

} // namespace ps5_native
