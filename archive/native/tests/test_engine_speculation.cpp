// SPDX-License-Identifier: MIT
#include "ps5_native/strata_engine.hpp"
#include <vulkan/vulkan.h>
#include <cstdio>
#include <stdexcept>
#include <vector>

extern "C" VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance, const char*);

int main(int argc, char** argv) {
    try {
        if (argc < 2) throw std::runtime_error("expected fixture path");
        ps5_native::VulkanCompute gpu(vkGetInstanceProcAddr);
        ps5_native::Qwen4ExpSession::Config config;
        config.strict_geometry = false;
        config.max_tokens = 8;
        ps5_native::StrataEngine engine(gpu, argv[1], config);
        ps5_native::GenerateOptions plain;
        plain.max_tokens = 24;
        plain.sampling.temperature = 0;
        plain.ignore_eos = true;
        plain.seeded = true;
        plain.sampling.seed = 1;
        auto speculative = plain;
        speculative.speculation.max_draft_tokens = 4;

        uint64_t steps = 0, drafts = 0, accepted = 0, rejected = 0, rollbacks = 0, replayed = 0;
        size_t tokens = 0;
        const std::vector<std::vector<int32_t>> patterns{
            {1, 2, 3, 4}, {4, 3, 2, 1}, {1, 3, 5, 7}, {2, 4, 6, 0}, {1, 2, 1, 3}};
        for (const auto& pattern : patterns) {
            std::vector<int32_t> prompt;
            for (int i = 0; i < 8; ++i)
                for (int32_t id : pattern) prompt.push_back(id);
            const auto reference = engine.generate_token_ids(prompt, plain);
            const auto candidate = engine.generate_token_ids(prompt, speculative);
            if (reference.ids != candidate.ids)
                throw std::runtime_error("suffix speculation changed greedy token IDs");
            if (candidate.accepted_drafts + candidate.rejected_drafts != candidate.draft_tokens)
                throw std::runtime_error("draft accounting does not add up");
            tokens = candidate.ids.size();
            steps += candidate.speculation_steps;
            drafts += candidate.draft_tokens;
            accepted += candidate.accepted_drafts;
            rejected += candidate.rejected_drafts;
            rollbacks += candidate.rollbacks;
            replayed += candidate.replayed_tokens;
        }
        if (!steps) throw std::runtime_error("repeated prompts produced no speculative step");
        std::printf("{\"schema\":\"strata-native-engine-speculation-v1\",\"status\":\"ok\","
                    "\"tokens\":%zu,\"steps\":%llu,\"drafts\":%llu,\"accepted\":%llu,"
                    "\"rejected\":%llu,\"rollbacks\":%llu,\"replayed\":%llu}\n",
                    tokens, (unsigned long long)steps, (unsigned long long)drafts,
                    (unsigned long long)accepted, (unsigned long long)rejected,
                    (unsigned long long)rollbacks, (unsigned long long)replayed);
        return 0;
    } catch (const std::exception& error) {
        std::printf("{\"schema\":\"strata-native-engine-speculation-v1\",\"status\":\"error\","
                    "\"error\":\"%s\"}\n", error.what());
        return 1;
    }
}
