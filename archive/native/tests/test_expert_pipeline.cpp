// SPDX-License-Identifier: MIT
#include "ps5_native/expert_compute.hpp"
#include "strata/artifact/gguf_reader.hpp"
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "mixed_expert_reference.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

extern "C" VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance, const char*);
namespace {
using namespace ps5_native;
void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
uint16_t get16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
double half(uint16_t v) {
    const auto mantissa = v & 1023, exponent = (v >> 10) & 31;
    const double a = exponent ? std::ldexp(1.0 + mantissa / 1024.0, exponent - 15) : std::ldexp(double(mantissa), -24);
    return v & 0x8000 ? -a : a;
}
double weight(const uint8_t* row, uint32_t type, uint32_t col) {
    double mixed=0;
    if (mixed_reference::weight(row,type,col,mixed)) return mixed;
    if (type == 17) {
        const auto* b = row + col / 256 * 74;
        const auto j = col % 256, q = unsigned(get16(b + 2 + j / 8 * 2));
        const auto magnitude = unsigned((iq2xs_grid[q & 511] >> (8 * (j % 8))) & 255);
        const auto scale = unsigned((b[66 + j / 32] >> (4 * (j / 16 % 2))) & 15);
        return half(get16(b)) * (2 * scale + 1) / 8 * magnitude * ((ksigns_iq2xs[q >> 9] & (1 << (j % 8))) ? -1 : 1);
    }
    if (type == 20) {
        const auto* b = row + col / 32 * 18; const auto j = col % 32;
        return half(get16(b)) * kvalues_iq4nl[(b[2 + j % 16] >> (4 * (j / 16))) & 15];
    }
    throw std::runtime_error("scalar fixture supports IQ2_XS and IQ4_NL only");
}
std::vector<double> reference(const strata::GgufModel& model, const ExpertLayer& plan,
                              uint32_t expert, const std::vector<float>& input, uint32_t nt) {
    auto dot = [&](size_t role, const std::vector<double>& x) {
        const auto& span = plan.roles[role];
        std::vector<uint8_t> bytes(span.bytes);
        auto source = open_read_only_file(model.shard(span.shard).path());
        source->read_exact(span.offset + uint64_t(expert) * span.bytes, bytes.size(), bytes.data());
        std::vector<double> y(size_t(span.rows) * nt);
        for (uint32_t t = 0; t < nt; ++t) for (uint32_t r = 0; r < span.rows; ++r) {
            double sum = 0;
            for (uint32_t c = 0; c < span.columns; ++c)
                sum += weight(bytes.data() + size_t(r) * span.row_bytes, span.type, c) * x[size_t(t) * span.columns + c];
            y[size_t(t) * span.rows + r] = sum;
        }
        return y;
    };
    const std::vector<double> x(input.begin(), input.end());
    auto gate = dot(0, x), up = dot(1, x);
    for (size_t i = 0; i < gate.size(); ++i) gate[i] = gate[i] / (1 + std::exp(-gate[i])) * up[i];
    return dot(2, gate);
}
}
int main(int argc, char** argv) {
    try {
        check(argc == 2, "expected a complete synthetic GGUF path");
        auto model = strata::GgufModel::open(argv[1]);
        const auto plan = expert_layers(model);
        check(plan.size() == 1 && plan[0].experts == 3, "fixture geometry differs");
        std::vector<std::shared_ptr<ReadSource>> sources;
        for (size_t i = 0; i < model.size(); ++i) sources.emplace_back(open_read_only_file(model.shard(i).path()));
        VulkanCompute gpu(vkGetInstanceProcAddr);
        ExpertStreamConfig c; c.slots = 2; c.workers = 2;
        ExpertCompute engine(gpu, plan, sources, 4, c);
        size_t comparisons = 0, cases = 0; double worst = 0;
        for (uint32_t nt : {1u,4u}) {
            std::vector<float> input(size_t(plan[0].roles[0].columns) * nt);
            for (size_t i = 0; i < input.size(); ++i) input[i] = (int((i * 37 + 11) % 1001) - 500) / 1024.f;
            for (uint32_t expert : {2u,0u,1u}) {
                std::future<ExpertLease> future;
                check(engine.stream().try_submit(0, expert, future), "expert pipeline admission failed");
                auto lease = future.get();
                // First stages the next expert while GPU executes the held one.
                std::future<ExpertLease> next;
                check(engine.stream().try_submit(0, (expert + 1) % 3, next), "prefetch admission failed");
                const auto* result = engine.evaluate(lease, input.data(), nt);
                const auto expected = reference(model, plan[0], expert, input, nt);
                for (size_t i = 0; i < expected.size(); ++i) {
                    const auto error = std::fabs(result[i] - expected[i]) / std::max(1.0, std::fabs(expected[i]));
                    check(std::isfinite(result[i]) && error <= 2e-5, "streamed expert arithmetic differs");
                    worst = std::max(worst, error); ++comparisons;
                }
                auto prefetched = next.get();
                check(prefetched.data() != lease.data(), "prefetch overwrote held compute memory");
                for (size_t r = 0; r < 3; ++r) {
                    const auto& span = lease.role(r);
                    std::vector<uint8_t> original(span.bytes);
                    sources[span.shard]->read_exact(span.offset + uint64_t(expert) * span.bytes, span.bytes, original.data());
                    check(std::memcmp(original.data(), static_cast<const uint8_t*>(lease.data()) + lease.role_offset(r), span.bytes) == 0,
                          "mapped stage changed during compute");
                }
                ++cases;
            }
        }
        std::printf("{\"schema\":\"strata-native-expert-pipeline-check-v1\",\"status\":\"ok\",\"device\":%s,"
                    "\"expert_cases\":%zu,\"scalar_comparisons\":%zu,\"worst_scaled_error\":%.9g,\"tolerance\":2e-5,"
                    "\"hidden\":%u,\"intermediate\":%u,\"stage_slots\":2,\"read_direct_to_mapped_buffer\":true,"
                    "\"ps5_gpu_tested\":false,\"inference_available\":false,\"generated_tokens\":0}\n",
                    json_string(gpu.device_name()).c_str(), cases, comparisons, worst,
                    plan[0].roles[0].columns, plan[0].roles[0].rows);
    } catch (const std::exception& e) {
        std::printf("{\"schema\":\"strata-native-expert-pipeline-check-v1\",\"status\":\"error\",\"error\":%s}\n", json_string(e.what()).c_str());
        return 1;
    }
}
