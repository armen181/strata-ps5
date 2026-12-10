// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace strata { class GgufModel; }

namespace ps5_native {

// Why a matrix is (or is not) fully resident. Reported per matrix so a receipt
// answers "was this weight read once at startup, or once per token?" without
// reading the source.
enum class DenseResidency : uint8_t {
    undecided = 0,
    resident = 1,   // the whole payload is read once and kept
    streamed = 2,   // tiles are reread on every use
    head = 3,       // part of the output head, resident by priority
};

const char* dense_residency_name(DenseResidency);

// One dense matrix of the trunk, enumerated before anything is allocated.
struct DenseMatrix {
    std::string name;
    // head, embedding, router, shared_expert, hc, qsa, gdn, ple, other
    std::string category;
    size_t shard = 0;
    uint64_t offset = 0;      // absolute byte offset inside the shard
    uint64_t bytes = 0;       // whole payload
    uint32_t type = 0, columns = 0, rows = 0, row_bytes = 0;
    // Storage conversion this engine would need to read the matrix. The native
    // reader consumes the stored quantized layout directly, so this is "none"
    // for every supported type and names the type otherwise.
    std::string conversion = "none";
    // How many times one emitted token projects through this matrix. This is
    // the cost model, not a measurement: a matrix used once per token cannot
    // earn back its residency any faster than one used ten times.
    uint32_t uses_per_token = 1;
    // Bytes of source reads one token costs while this matrix is streamed.
    uint64_t stream_bytes_per_token = 0;
    DenseResidency residency = DenseResidency::undecided;
    // Short machine-readable reason for the decision, e.g. "fits budget",
    // "budget exhausted", "priority head", "larger than the tile budget".
    std::string reason;
};

// Complete inventory of the trunk's dense matrices plus the placement the
// session actually asked for.
struct DenseInventory {
    std::vector<DenseMatrix> matrices;
    uint64_t total_bytes = 0;
    uint64_t resident_bytes = 0;
    uint64_t streamed_bytes = 0;
    uint64_t streamed_reads_per_token = 0;
    uint64_t budget_bytes = 0;
    uint64_t per_matrix_budget_bytes = 0;
    uint64_t head_budget_bytes = 0;
    // Bytes the plan wanted resident but could not afford.
    uint64_t unadmitted_bytes = 0;
    bool planned = false;
    // One JSON object. `max_bytes` bounds the per-matrix list; matrices that do
    // not fit are counted in `omitted_matrices`, never silently dropped.
    std::string json(size_t max_bytes = 64U << 10) const;
    // Aggregate summary for /health (no per-matrix list).
    std::string summary_json() const;
};

// Enumerates every 2-D dense matrix in the model: the head and embedding, each
// layer's router and shared expert, both hyper-connection mixers, the attention
// or recurrent projections and the PLE projections. Routed experts are excluded
// on purpose: they are streamed by ExpertStream and accounted for there.
DenseInventory enumerate_dense_matrices(const strata::GgufModel&);

// Chooses residency for the whole inventory at once, by benefit per byte
// (streamed bytes saved per token divided by residency bytes), instead of in
// constructor order. The head and embedding are admitted first because their
// per-token read cost is the largest; ties break on category then name so the
// result is deterministic. A matrix larger than the per-matrix tile budget is
// streamed with that reason recorded.
// `per_matrix_tile_budget` is what one ordinary projection may hold; the
// output head is allocated as two segments of `head_segment_budget`, so it is
// admitted as a whole up to twice that.
void plan_dense_placement(DenseInventory& inventory, uint64_t resident_budget,
                          uint64_t per_matrix_tile_budget, uint64_t head_segment_budget);

// The decision for one matrix, or `undecided` when it is not in the inventory.
DenseResidency residency_of(const DenseInventory&, const std::string& name);
// Planned placement for one matrix: the residency decided before allocation and
// the bytes the plan expected to keep.
bool planned_placement(const DenseInventory&, const std::string& name,
                       DenseResidency& residency, uint64_t& bytes);
// The same lookup by physical location, which is how a projection built from an
// ExpertSpan is identified. A head segment shares its parent's offset; the
// caller adds its own segment suffix to `name`.
bool planned_placement_at(const DenseInventory&, size_t shard, uint64_t offset,
                          DenseResidency& residency, std::string& name,
                          std::string& category, uint64_t& bytes);

// What each DenseCompute actually allocated, so a receipt can compare the plan
// with the allocations instead of trusting that the plan was followed.
class DensePlacementLog {
public:
    struct Entry {
        std::string name;
        std::string category;
        DenseResidency planned = DenseResidency::undecided;
        bool resident = false;
        uint64_t allocated_bytes = 0;
        uint64_t whole_matrix_bytes = 0;
        uint32_t tile_rows = 0;
        uint32_t rows = 0;
    };
    void record(Entry entry);
    std::vector<Entry> entries() const;
    // `{"agrees":bool,"resident_bytes":N,"streamed_bytes":N,"planned_mismatch":[names]}`.
    std::string summary_json() const;
    std::string json(size_t max_bytes = 64U << 10) const;
private:
    mutable std::mutex mutex_;
    std::vector<Entry> entries_;
};

} // namespace ps5_native
