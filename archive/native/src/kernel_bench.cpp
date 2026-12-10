// SPDX-License-Identifier: MIT
// Opt-in GPU kernel timing for the matrix shapes and storage formats the
// Qwen3.8 models use (title setting `kernel_bench = 1`). Each case dispatches
// the same matrix product 32 times in one batch and reads the GPU's own
// timestamps, so the figure is device time per call, not host waiting.
// Weights are random bytes: the timing does not depend on their values.
#include "ps5_native/kernel_bench.hpp"
#include "ps5_native/vulkan_compute.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>

namespace ps5_native {

std::vector<std::string> run_kernel_bench(VulkanCompute& gpu) {
    struct Case { const char* what; uint32_t type, width, rows; };
    const Case cases[] = {
        {"hc_down bf16", 30, 10240, 320},   {"hc_up bf16", 30, 320, 10240},
        {"router bf16", 30, 2560, 512},     {"q4_k 2560x4096", 12, 2560, 4096},
        {"q5_k 2560x4096", 13, 2560, 4096}, {"q6_k 2560x4096", 14, 2560, 4096},
        {"q4_k 6144x2560", 12, 6144, 2560}, {"head q6_k 2560x32768", 14, 2560, 32768},
        {"expert iq3_xxs 2560x640", 18, 2560, 640}, {"expert iq3_s 2560x640", 21, 2560, 640},
        {"expert iq2_s 2560x640", 22, 2560, 640},   {"expert iq4_xs 2560x640", 23, 2560, 640},
        {"expert iq4_nl 640x2560", 20, 640, 2560},  {"expert q2_0 640x2560", 42, 640, 2560},
        // Ten experts' rows in one dispatch: what a batched expert kernel would see.
        {"10x iq3_xxs 2560x6400", 18, 2560, 6400}, {"10x iq2_s 2560x6400", 22, 2560, 6400},
        {"10x iq4_nl 640x25600", 20, 640, 25600},  {"10x q2_0 640x25600", 42, 640, 25600},
    };
    std::vector<std::string> out;
    const bool fast_before = gpu.fast_gemv();
    std::mt19937 rng(7);
    auto grid = gpu.make_quant_grid();
    for (const Case& c : cases) {
        const uint64_t row_bytes = quant_row_bytes(c.type, c.width);
        auto weight = gpu.make_buffer(row_bytes * c.rows);
        auto input = gpu.make_buffer(uint64_t(c.width) * 4);
        auto output = gpu.make_buffer(uint64_t(c.rows) * 4);
        auto* w = static_cast<uint8_t*>(weight.data());
        for (uint64_t i = 0; i < row_bytes * c.rows; i += 4) {
            const uint32_t v = rng();
            std::memcpy(w + i, &v, std::min<uint64_t>(4, row_bytes * c.rows - i));
        }
        auto* x = static_cast<float*>(input.data());
        for (uint32_t i = 0; i < c.width; ++i) x[i] = float(int(rng() % 2001) - 1000) / 1024.f;
        OperatorParams p;
        p.width = c.width; p.rows = c.rows; p.tokens = 1; p.type = c.type;
        p.row_bytes = uint32_t(row_bytes); p.byte_offset = 0;
        for (int fast = 0; fast < 2; ++fast) {
            gpu.set_fast_gemv(fast != 0);
            std::vector<VulkanCompute::OperatorCall> calls(32, {Operator::quant_rows, {&weight, &input, &output, &grid}, p});
            double best = 1e9;
            uint64_t fast_calls = 0;
            for (int rep = 0; rep < 4; ++rep) {
                const VulkanStats before = gpu.stats();
                gpu.dispatch_batch(calls);
                const VulkanStats after = gpu.stats();
                const double per = (after.gpu_busy_s - before.gpu_busy_s) / double(calls.size());
                fast_calls = after.fast_gemv_calls - before.fast_gemv_calls;
                if (rep > 0) best = std::min(best, per);   // first batch warms caches and pipelines
            }
            char line[256];
            std::snprintf(line, sizeof(line), "kernel bench: %-26s %s %8.1f us %7.1f GB/s%s", c.what,
                          fast ? "fast" : "rows", best * 1e6, double(row_bytes * c.rows) / best / 1e9,
                          fast && fast_calls == 0 ? " (no fast path)" : "");
            out.emplace_back(line);
        }
    }
    gpu.set_fast_gemv(fast_before);
    return out;
}

} // namespace ps5_native
