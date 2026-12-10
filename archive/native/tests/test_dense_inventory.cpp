// SPDX-License-Identifier: MIT
// R03: the dense inventory enumerates every 2-D matrix, plans residency by
// benefit per byte (not constructor order), and stays deterministic.
#include "ps5_native/dense_inventory.hpp"
#include "ps5_native/expert_stream.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace ps5_native;
void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }

DenseMatrix matrix(const std::string& name, const std::string& category, uint64_t bytes,
                   uint64_t stream_per_token) {
    DenseMatrix m;
    m.name = name;
    m.category = category;
    m.bytes = bytes;
    m.stream_bytes_per_token = stream_per_token;
    m.rows = 1;
    m.columns = 1;
    m.row_bytes = 1;
    return m;
}

DenseInventory synthetic() {
    DenseInventory inventory;
    // Head 8 MB read once per token; a layer matrix 8 MB read once per token; a
    // cold matrix 4 MB never read in the hot path.
    inventory.matrices.push_back(matrix("output.weight", "head", 8u << 20, 8u << 20));
    for (int i = 0; i < 4; ++i)
        inventory.matrices.push_back(matrix("blk." + std::to_string(i) + ".w", "gdn", 8u << 20, 8u << 20));
    inventory.matrices.push_back(matrix("cold.weight", "other", 4u << 20, 0));
    for (const auto& m : inventory.matrices) inventory.total_bytes += m.bytes;
    return inventory;
}

// A matrix bigger than the per-matrix tile is streamed even when it would fit
// the aggregate budget: holding it whole would need one buffer larger than the
// executor can create.
void oversized_is_streamed() {
    DenseInventory inventory;
    inventory.matrices.push_back(matrix("huge.weight", "qsa", 64u << 20, 64u << 20));
    inventory.total_bytes = 64u << 20;
    plan_dense_placement(inventory, 512u << 20, 16u << 20, 32u << 20);
    check(inventory.matrices[0].residency == DenseResidency::streamed, "an oversized matrix was made resident");
    check(inventory.matrices[0].reason.find("tile budget") != std::string::npos,
          "an oversized matrix did not say why it streams");
    check(inventory.resident_bytes == 0, "an oversized matrix counted as resident bytes");
    check(inventory.streamed_reads_per_token == (64u << 20), "streamed read cost was not counted");
}

// The head is admitted first because it is read on every token, even when a
// later matrix would "fit" by constructor order.
void head_has_priority() {
    auto inventory = synthetic();
    // Room for exactly one 8 MB matrix plus nothing else.
    plan_dense_placement(inventory, 8u << 20, 16u << 20, 8u << 20);
    check(residency_of(inventory, "output.weight") == DenseResidency::head,
          "the head lost the only slot to another matrix");
    check(inventory.resident_bytes == (8u << 20), "resident bytes differ from the admitted matrix");
    // Four layer matrices were admitted before the 4 MiB cold matrix, so the
    // cold matrix never reached the residency decision and keeps `undecided`:
    // the plan's byte categories must still cover every matrix.
    unsigned streamed = 0, undecided = 0;
    for (const auto& m : inventory.matrices) {
        if (m.residency == DenseResidency::streamed) ++streamed;
        if (m.residency == DenseResidency::undecided) ++undecided;
    }
    check(streamed == 5, "every non-resident matrix must be decided as streamed");
    check(undecided == 0, "the plan left a matrix undecided");
    check(inventory.unadmitted_bytes == 4 * (8u << 20),
          "unadmitted bytes do not count every matrix the plan could not afford");
    check(inventory.resident_bytes + inventory.streamed_bytes == inventory.total_bytes,
          "the plan's byte categories do not cover every matrix");
}

// Equal benefit per byte breaks ties deterministically: the same inventory and
// budget must produce the same placement every time, independent of the order
// the matrices were enumerated in.
void deterministic_ties() {
    auto forward = synthetic();
    auto backward = synthetic();
    std::reverse(backward.matrices.begin(), backward.matrices.end());
    plan_dense_placement(forward, 40u << 20, 16u << 20, 8u << 20);
    plan_dense_placement(backward, 40u << 20, 16u << 20, 8u << 20);
    if (forward.resident_bytes != backward.resident_bytes)
        throw std::runtime_error("tie-breaking depends on enumeration order");
    if (forward.resident_bytes > 40u << 20)
        throw std::runtime_error("the plan exceeded its budget");
    check(residency_of(forward, "cold.weight") == DenseResidency::streamed,
          "a never-read matrix was made resident");
    check(residency_of(forward, "output.weight") == DenseResidency::head,
          "the head was not resident with a generous budget");
    // Byte accounting is complete in both cases.
    check(forward.resident_bytes + forward.streamed_bytes == forward.total_bytes,
          "the plan did not account for every byte");
}

void unplanned_is_undecided() {
    auto inventory = synthetic();
    check(!inventory.planned, "a freshly enumerated inventory claims a plan");
    for (const auto& m : inventory.matrices)
        check(m.residency == DenseResidency::undecided, "an unplanned inventory decided residency");
    check(residency_of(inventory, "output.weight") == DenseResidency::undecided, "lookup on an unplanned inventory");
    check(residency_of(inventory, "missing") == DenseResidency::undecided, "an unknown matrix was reported");
}

void json_is_bounded() {
    auto inventory = synthetic();
    plan_dense_placement(inventory, 20u << 20, 16u << 20, 8u << 20);
    const std::string summary = inventory.summary_json();
    for (const char* key : {"\"planned\":true", "\"resident_bytes\"", "\"streamed_reads_per_token\"",
                            "\"unadmitted_bytes\"", "\"budget_bytes\""})
        check(summary.find(key) != std::string::npos, "the inventory summary lacks a required field");
    check(summary.find("\"entries\"") == std::string::npos, "the summary carries the per-matrix list");
    const std::string full = inventory.json(1U << 20);
    check(full.find("\"entries\"") != std::string::npos, "the detailed inventory has no matrix list");
    check(full.find("\"conversion\"") != std::string::npos, "the detailed inventory has no conversion field");
    const std::string bounded = inventory.json(256);
    check(bounded.size() <= 512, "the bounded inventory ignored its cap");
    check(bounded.find("\"omitted_matrices\"") != std::string::npos, "the bounded inventory hid its omissions");
}

// The placement log compares what was planned with what was allocated, and must
// report a disagreement instead of reporting agreement by default.
void placement_log_reports_disagreement() {
    DensePlacementLog log;
    DensePlacementLog::Entry resident;
    resident.name = "output.weight#segment0";
    resident.category = "head";
    resident.planned = DenseResidency::head;
    resident.resident = true;
    resident.allocated_bytes = 8u << 20;
    resident.whole_matrix_bytes = 8u << 20;
    log.record(resident);
    check(log.summary_json().find("\"agrees\":true") != std::string::npos, "an agreeing log disagreed");
    DensePlacementLog::Entry streamed;
    streamed.name = "blk.0.w";
    streamed.category = "gdn";
    streamed.planned = DenseResidency::resident;
    streamed.resident = false;   // the budget ran out at allocation time
    streamed.allocated_bytes = 1u << 20;
    streamed.whole_matrix_bytes = 8u << 20;
    log.record(streamed);
    const std::string summary = log.summary_json();
    check(summary.find("\"agrees\":false") != std::string::npos, "a planned-resident matrix was reported agreeing");
    check(summary.find("blk.0.w") != std::string::npos, "the disagreement did not name the matrix");
}
} // namespace

int main() {
    try {
        oversized_is_streamed();
        head_has_priority();
        deterministic_ties();
        unplanned_is_undecided();
        json_is_bounded();
        placement_log_reports_disagreement();
        std::puts("{\"schema\":\"strata-native-dense-inventory-check-v1\",\"status\":\"ok\","
                  "\"oversized_streamed\":true,\"head_priority\":true,\"deterministic\":true,"
                  "\"placement_disagreement_reported\":true,\"ps5_gpu_tested\":false,\"inference_available\":false}");
        return 0;
    } catch (const std::exception& error) {
        std::printf("{\"schema\":\"strata-native-dense-inventory-check-v1\",\"status\":\"error\",\"error\":\"%s\"}\n",
                    error.what());
        return 1;
    }
}
