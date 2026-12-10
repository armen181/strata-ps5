// SPDX-License-Identifier: MIT
#pragma once
#include "ps5_native/expert_stream.hpp"
#include "ps5_native/vulkan_compute.hpp"

namespace ps5_native {
// One routed expert: down(SiLU(gate(x)) * up(x)). Not a transformer executor.
// Persistent mapped slots receive pread directly; scratch buffers are reused.
// gpu must outlive this object. evaluate is synchronous and not thread-safe.
class ExpertCompute {
public:
    ExpertCompute(VulkanCompute& gpu, const std::vector<ExpertLayer>&,
                  std::vector<std::shared_ptr<ReadSource>>, uint32_t max_tokens = 4,
                  ExpertStreamConfig = {});
    ExpertStream& stream() { return *stream_; }
    // Profiling is attached after construction, because the session owns the
    // engine's Profile and the stream is created before it is known.
    void set_profile(Profile* profile);
    Profile* profile() const { return profile_; }
    const ExpertLayer& layer_plan(uint32_t index) const;
    uint32_t max_tokens() const { return max_tokens_; }
    // Returned token-major FP32 data remains valid until the next evaluate.
    const float* evaluate(const ExpertLease&, const float* input, uint32_t tokens);
    // Up to kGroup experts in one GPU submission, each with its own input rows.
    // outputs[i] receives a pointer to expert i's token-major result, valid
    // until the next evaluate_group. Same shaders and arithmetic as evaluate.
    static constexpr size_t kGroup = 16;
    void evaluate_group(const ExpertLease* const* leases, const float* const* inputs, const uint32_t* tokens,
                        size_t count, const float** outputs);
private:
    struct GroupSet { ComputeBuffer input, gate, up, activation, output; };
    std::vector<GroupSet> group_;
    VulkanCompute& gpu_;
    uint32_t max_tokens_, hidden_ = 0, intermediate_ = 0;
    std::vector<ExpertLayer> layers_;
    std::vector<std::shared_ptr<ComputeBuffer>> slots_;
    // Where each slot lives: its buffer and byte offset. Per-slot buffers have
    // offset 0; with proportional classes every class is one buffer, so a
    // layer's experts can be computed together (expert group dispatch).
    std::vector<ComputeBuffer*> slot_buffer_;
    std::vector<uint64_t> slot_offset_;
    std::vector<std::shared_ptr<ComputeBuffer>> class_buffers_;
    // Scratch for expert group dispatches (kGroup experts, one token).
    ComputeBuffer group_input_, group_gate_, group_up_, group_activation_, group_output_;
    bool group_ready_ = false;
    bool evaluate_grouped(const ExpertLease* const* leases, const float* const* inputs, size_t count,
                          const float** outputs);
    ComputeBuffer input_, gate_, up_, activation_, output_;
    ComputeBuffer* grid_ = nullptr;
    std::unique_ptr<ExpertStream> stream_;
    Profile* profile_ = nullptr;
};
} // namespace ps5_native
