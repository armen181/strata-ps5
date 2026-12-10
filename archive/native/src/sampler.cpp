// SPDX-License-Identifier: MIT
#include "ps5_native/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ps5_native {
namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
uint64_t next(uint64_t& state) {
    uint64_t x = state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    state = x;
    return x * 0x2545f4914f6cdd1dULL;
}
float uniform(uint64_t& state) {
    return float(next(state) >> 40) * (1.0f / 16777216.0f);
}
} // namespace

int32_t sample_token(const float* logits, uint32_t count, const SamplingConfig& config, uint64_t& state) {
    require(logits && count, "sampler needs a nonempty logits row");
    require(std::isfinite(config.temperature) && config.temperature >= 0.0f, "invalid sampling temperature");
    require(std::isfinite(config.top_p) && config.top_p > 0.0f && config.top_p <= 1.0f, "invalid top_p");
    float maximum = -std::numeric_limits<float>::infinity();
    for (uint32_t i = 0; i < count; ++i) {
        require(std::isfinite(logits[i]), "nonfinite logit");
        maximum = std::max(maximum, logits[i]);
    }
    if (config.temperature == 0.0f) {
        int32_t best = 0;
        for (uint32_t i = 1; i < count; ++i)
            if (logits[i] > logits[best]) best = int32_t(i);
        return best;
    }
    std::vector<std::pair<float, uint32_t>> candidates;
    candidates.reserve(count);
    const float inv = 1.0f / config.temperature;
    double total = 0.0;
    for (uint32_t i = 0; i < count; ++i) {
        const float weight = std::exp((logits[i] - maximum) * inv);
        require(std::isfinite(weight) && weight >= 0.0f, "sampling weight overflow");
        candidates.emplace_back(weight, i);
        total += weight;
    }
    require(total > 0.0 && std::isfinite(total), "sampling distribution is empty");
    uint32_t keep = count;
    if (config.top_k && config.top_k < keep) {
        std::partial_sort(candidates.begin(), candidates.begin() + config.top_k, candidates.end(),
                          [](const auto& a, const auto& b) {
                              return a.first != b.first ? a.first > b.first : a.second < b.second;
                          });
        keep = config.top_k;
    } else {
        std::sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
    }
    // Top-k is a hard truncation first. The nucleus is then measured
    // against the retained top-k mass, not the original full-vocabulary
    // mass; dividing by the old total keeps too many tokens.
    double retained = 0.0;
    for (uint32_t i = 0; i < keep; ++i) retained += candidates[i].first;
    if (config.top_p < 1.0f) {
        double cumulative = 0.0;
        uint32_t take = 0;
        for (; take < keep; ++take) {
            cumulative += candidates[take].first;
            if (cumulative / retained >= config.top_p) {
                ++take;
                break;
            }
        }
        if (!take) take = 1;
        candidates.resize(take);
        total = cumulative;
        keep = take;
    } else {
        total = retained;
    }
    float target = uniform(state) * float(total);
    for (uint32_t i = 0; i < keep; ++i) {
        target -= candidates[i].first;
        if (target <= 0.0f) return int32_t(candidates[i].second);
    }
    return int32_t(candidates[keep - 1].second);
}

} // namespace ps5_native
