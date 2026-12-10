// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>

namespace ps5_native {

struct SamplingConfig {
    float temperature = 1.0f; // 0: greedy
    uint32_t top_k = 0;       // 0: all
    float top_p = 1.0f;       // 1: all
    uint64_t seed = 0x9e3779b97f4a7c15ULL;
};

// Deterministic sampler over one token's logits. Returns the chosen token.
// The same config and `state` always produce the same result; `state` is
// advanced in place. Nonfinite logits and empty vocabularies are refused.
int32_t sample_token(const float* logits, uint32_t count, const SamplingConfig&, uint64_t& state);

} // namespace ps5_native
