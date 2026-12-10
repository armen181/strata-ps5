// SPDX-License-Identifier: MIT
#pragma once
#include "ps5_native/dense_inventory.hpp"
#include "ps5_native/expert_stream.hpp"
#include "ps5_native/vulkan_compute.hpp"

namespace ps5_native {
// Resolve one 2-D tensor from the same validated split reader used by experts.
// The returned byte offset is absolute within its source shard.
ExpertSpan dense_matrix_span(const strata::GgufModel&, const std::string& name);

// A small matrix remains resident. A larger one reads whole rows in bounded
// tiles. This correctness path also handles the large language-model head
// without mapping or allocating its entire tensor. gpu must outlive this object.
// Optional placement reporting. `name` identifies the matrix in the inventory,
// `plan` is the session's settled residency plan and `log` receives what was
// actually allocated, so a receipt can compare intent with reality.
struct DensePlacement {
    const DenseInventory* plan = nullptr;
    DensePlacementLog* log = nullptr;
    // `name` is the inventory key. `log_name` is how this allocation appears in
    // the placement log; the output head is two segments of one inventory
    // matrix, so they share a plan key but need distinct log entries.
    std::string name;
    std::string log_name;
    std::string category;
};

class DenseCompute {
public:
    DenseCompute(VulkanCompute&, ExpertSpan, std::shared_ptr<ReadSource>,
                 size_t weight_budget=8U<<20, uint32_t max_tokens=4,
                 DensePlacement placement = {});
    ~DenseCompute();
    const float* evaluate(const float* token_major_input, uint32_t tokens);
    // Consume a mapped device buffer directly, avoiding a host copy. The buffer
    // must hold [token][columns] floats and outlive the call.
    const float* evaluate_buffer(const ComputeBuffer&, uint32_t tokens);
    ComputeBuffer& output_buffer() { return output_; }
    const ComputeBuffer& output_buffer() const { return output_; }
    bool resident() const { return resident_; }
    // Batching: a resident matrix's product as one operator call reading
    // `input` ([token][columns] floats, possibly another matrix's input
    // buffer), so a layer can submit several products that share one input in
    // a single dispatch_batch. The result is in output() after the batch.
    bool batchable() const { return resident_; }
    VulkanCompute::OperatorCall call(ComputeBuffer& input, uint32_t tokens);
    ComputeBuffer& input_buffer() { return input_; }
    const float* output() const { return static_cast<const float*>(output_.data()); }
    uint32_t columns() const { return span_.columns; }
    uint64_t rows() const { return span_.rows; }
    size_t weight_buffer_bytes() const { return weights_.bytes(); }
    size_t reserved_weight_bytes() const { return reserved_weight_bytes_; }
    // True when the whole matrix payload is held; false when tiles are reread.
    // A planned-resident matrix that could not be allocated whole reports false
    // here, and the placement log records the disagreement.
    bool fully_resident() const { return resident_; }
    uint32_t tile_rows() const { return tile_rows_; }
private:
    VulkanCompute& gpu_;
    ExpertSpan span_;
    std::shared_ptr<ReadSource> source_;
    uint32_t max_tokens_, tile_rows_;
    bool resident_;
    size_t reserved_weight_bytes_ = 0;
    const float* project(ComputeBuffer& input, uint32_t tokens);
    ComputeBuffer weights_, input_, output_;
    ComputeBuffer* grid_ = nullptr;
};
} // namespace ps5_native
