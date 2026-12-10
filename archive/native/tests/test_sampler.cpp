// SPDX-License-Identifier: MIT
#include "ps5_native/sampler.hpp"
#include <cmath>
#include <cstdio>
#include <stdexcept>
int main() {
    try {
        const float logits[] = {0.1f, 2.0f, -1.0f, 1.5f, 0.0f};
        ps5_native::SamplingConfig greedy;
        greedy.temperature = 0;
        uint64_t state = 1;
        if (ps5_native::sample_token(logits, 5, greedy, state) != 1) throw std::runtime_error("greedy differs");
        ps5_native::SamplingConfig top1;
        top1.top_k = 1; top1.temperature = 0.7f;
        state = 2;
        if (ps5_native::sample_token(logits, 5, top1, state) != 1) throw std::runtime_error("top_k=1 differs");
        ps5_native::SamplingConfig dist;
        dist.temperature = 0.8f; dist.top_k = 4; dist.top_p = 0.9f;
        state = 3; const int a = ps5_native::sample_token(logits, 5, dist, state);
        uint64_t state2 = 3; const int b = ps5_native::sample_token(logits, 5, dist, state2);
        if (a != b) throw std::runtime_error("sampler is not deterministic");
        if (a < 0 || a >= 5) throw std::runtime_error("sampler returned an out-of-range token");
        bool refused = false;
        try { const float bad[] = {0.0f, NAN}; ps5_native::sample_token(bad, 2, dist, state); }
        catch (const std::runtime_error&) { refused = true; }
        if (!refused) throw std::runtime_error("nonfinite logits accepted");
        // Top-k 2 then top-p .55: retained mass .7, .4/.7 > .55, so only the
        // first candidate survives. This is the exact review boundary.
        const float probs[] = {std::log(0.4f), std::log(0.3f), std::log(0.2f), std::log(0.1f)};
        ps5_native::SamplingConfig nucleus;
        nucleus.temperature = 1.0f; nucleus.top_k = 2; nucleus.top_p = 0.55f;
        for (uint64_t seed = 1; seed <= 1000; ++seed) {
            uint64_t s = seed;
            if (ps5_native::sample_token(probs, 4, nucleus, s) != 0)
                throw std::runtime_error("top-k then top-p retained the wrong token");
        }
        std::printf("{\"status\":\"ok\",\"greedy\":1,\"sampled\":%d,\"nucleus\":1000}\n", a);
        return 0;
    } catch (const std::exception& error) {
        std::printf("{\"status\":\"error\",\"error\":\"%s\"}\n", error.what());
        return 1;
    }
}
