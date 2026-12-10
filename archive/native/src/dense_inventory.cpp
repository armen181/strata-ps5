// SPDX-License-Identifier: MIT
#include "ps5_native/dense_inventory.hpp"

#include "ps5_native/expert_stream.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/geometry.hpp"

#include <algorithm>
#include <cstdio>
#include <map>
#include <stdexcept>

namespace ps5_native {
namespace {

std::string quoted(const std::string& text) {
    std::string out = "\"";
    for (unsigned char c : text) {
        if (c == '"' || c == '\\') { out += '\\'; out += char(c); }
        else if (c < 0x20) { char e[8]; std::snprintf(e, sizeof(e), "\\u%04x", c); out += e; }
        else out += char(c);
    }
    out += '"';
    return out;
}

// Category from the tensor name. It is derived from the model's own naming, so
// a new qwen4exp tensor is reported as `other` instead of silently missing.
std::string category_of(const std::string& name) {
    if (name == "output.weight") return "head";
    if (name == "token_embd.weight") return "embedding";
    if (name == "per_layer_token_embd.weight") return "ple";
    if (name == "output_hc_down.weight" || name == "output_hc_up.weight") return "head";
    if (name == "output_hc_inject.weight") return "head";
    if (name.rfind("output_hc", 0) == 0) return "head";
    if (name.find("ffn_gate_inp.weight") != std::string::npos &&
        name.find("shexp") == std::string::npos) return "router";
    if (name.find("_shexp.") != std::string::npos) return "shared_expert";
    if (name.find("hc_attn_") != std::string::npos || name.find("hc_ffn_") != std::string::npos) return "hc";
    if (name.find("attn_q.weight") != std::string::npos || name.find("attn_k.weight") != std::string::npos ||
        name.find("attn_v.weight") != std::string::npos || name.find("attn_output.weight") != std::string::npos ||
        name.find("indexer.") != std::string::npos) return "qsa";
    if (name.find("attn_qkv.weight") != std::string::npos || name.find("attn_gate.weight") != std::string::npos ||
        name.find("ssm_out.weight") != std::string::npos || name.find("ssm_alpha.weight") != std::string::npos ||
        name.find("ssm_beta.weight") != std::string::npos) return "gdn";
    if (name.find("ple_") != std::string::npos) return "ple";
    return "other";
}

// How many times one emitted token projects through a matrix. The value is a
// cost model taken from the graph in qwen4exp_session.cpp, not a measurement:
// the head and embedding run once per token, while a layer matrix runs once per
// token *and* once per speculative row, both counted as one here.
uint32_t uses_per_token(const std::string& category) {
    if (category == "head") return 1;
    if (category == "embedding") return 1;
    if (category == "ple") return 1;
    return 1;
}

// Priority order for equal benefit per byte. The head and embedding are read on
// every token and are the only matrices whose omission was previously measured
// at 337 MB per head evaluation, so they come first.
int category_rank(const std::string& category) {
    if (category == "head") return 0;
    if (category == "embedding") return 1;
    if (category == "router") return 2;
    if (category == "shared_expert") return 3;
    if (category == "hc") return 4;
    if (category == "ple") return 5;
    if (category == "gdn") return 6;
    if (category == "qsa") return 7;
    return 8;
}

struct Candidate {
    size_t index = 0;
    uint64_t bytes = 0;
    uint64_t saved_per_token = 0;
    int rank = 0;
    std::string name;
};

} // namespace

const char* dense_residency_name(DenseResidency residency) {
    switch (residency) {
        case DenseResidency::resident: return "resident";
        case DenseResidency::streamed: return "streamed";
        case DenseResidency::head: return "head";
        case DenseResidency::undecided: return "undecided";
    }
    return "undecided";
}

DenseInventory enumerate_dense_matrices(const strata::GgufModel& model) {
    DenseInventory inventory;
    std::vector<std::string> names;
    // Enumerate by reading the model's tensor index, so a tensor nobody
    // anticipated is still counted instead of vanishing from the plan.
    for (size_t shard = 0; shard < model.size(); ++shard)
        for (const auto& tensor : model.shard(shard).tensors()) {
            if (tensor.shape.size() != 2 || tensor.shape[0] == 0 || tensor.shape[1] == 0) continue;
            // Routed experts are 3-D and excluded; a 2-D *_exps.weight would be
            // a different layout, so it is categorized as `other` and counted.
            names.push_back(tensor.name);
        }
    std::sort(names.begin(), names.end());
    names.erase(std::unique(names.begin(), names.end()), names.end());
    for (const auto& name : names) {
        const ExpertSpan span = dense_matrix_span(model, name);
        DenseMatrix matrix;
        matrix.name = name;
        matrix.category = category_of(name);
        matrix.shard = span.shard;
        matrix.offset = span.offset;
        matrix.bytes = span.bytes;
        matrix.type = span.type;
        matrix.columns = span.columns;
        matrix.rows = span.rows;
        matrix.row_bytes = span.row_bytes;
        matrix.uses_per_token = uses_per_token(matrix.category);
        // The reference kernels decode the stored blocks in place; a type the
        // row kernel does not implement would need a conversion, and saying so
        // here is cheaper than discovering it at the first projection.
        if (span.type == 0 || span.type == 1 || span.type == 30 || span.type == 8 || span.type == 14 ||
            span.type == 16 || span.type == 17 || span.type == 20 || span.type == 21 || span.type == 22 ||
            span.type == 23 || span.type == 29 || span.type == 42 || span.type == 12 || span.type == 13 ||
            span.type == 18) {
            matrix.conversion = "none";
        } else {
            matrix.conversion = "unsupported type " + std::to_string(span.type);
        }
        matrix.stream_bytes_per_token = span.bytes * matrix.uses_per_token;
        inventory.total_bytes += span.bytes;
        inventory.matrices.push_back(std::move(matrix));
    }
    return inventory;
}

void plan_dense_placement(DenseInventory& inventory, uint64_t resident_budget,
                          uint64_t per_matrix_tile_budget, uint64_t head_segment_budget) {
    inventory.budget_bytes = resident_budget;
    inventory.per_matrix_budget_bytes = per_matrix_tile_budget;
    inventory.head_budget_bytes = head_segment_budget;
    inventory.resident_bytes = 0;
    inventory.streamed_bytes = 0;
    inventory.streamed_reads_per_token = 0;
    inventory.unadmitted_bytes = 0;
    for (auto& matrix : inventory.matrices) {
        matrix.residency = DenseResidency::undecided;
        matrix.reason.clear();
    }
    std::vector<Candidate> candidates;
    for (size_t i = 0; i < inventory.matrices.size(); ++i) {
        const auto& matrix = inventory.matrices[i];
        const uint64_t allowed = matrix.category == "head" ? 2 * head_segment_budget : per_matrix_tile_budget;
        if (matrix.bytes > allowed) {
            // A matrix larger than the per-matrix tile cannot be held whole; it
            // is streamed by tiles with that reason, not left undecided.
            inventory.matrices[i].residency = DenseResidency::streamed;
            inventory.matrices[i].reason = "larger than the per-matrix tile budget";
            inventory.streamed_bytes += matrix.bytes;
            inventory.streamed_reads_per_token += matrix.stream_bytes_per_token;
            continue;
        }
        candidates.push_back(Candidate{i, matrix.bytes, matrix.stream_bytes_per_token,
                                       category_rank(matrix.category), matrix.name});
    }
    // Highest benefit per byte first. Integer arithmetic only, so the order is
    // exact and reproducible: compare a.bytes_saved * b.bytes against
    // b.bytes_saved * a.bytes. Ties break by category rank, then name.
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        const uint64_t left = a.saved_per_token * b.bytes;
        const uint64_t right = b.saved_per_token * a.bytes;
        if (left != right) return left > right;
        if (a.rank != b.rank) return a.rank < b.rank;
        return a.name < b.name;
    });
    for (const auto& candidate : candidates) {
        auto& matrix = inventory.matrices[candidate.index];
        if (candidate.saved_per_token == 0) {
            matrix.residency = DenseResidency::streamed;
            matrix.reason = "never read in the hot path";
            inventory.streamed_bytes += matrix.bytes;
            continue;
        }
        if (inventory.resident_bytes + matrix.bytes <= resident_budget) {
            inventory.resident_bytes += matrix.bytes;
            matrix.residency = matrix.category == "head" ? DenseResidency::head : DenseResidency::resident;
            matrix.reason = matrix.category == "head" ? "priority head" : "fits the settled budget";
        } else {
            inventory.unadmitted_bytes += matrix.bytes;
            matrix.residency = DenseResidency::streamed;
            matrix.reason = "budget exhausted before this matrix";
            inventory.streamed_bytes += matrix.bytes;
            inventory.streamed_reads_per_token += matrix.stream_bytes_per_token;
        }
    }
    inventory.planned = true;
}

DenseResidency residency_of(const DenseInventory& inventory, const std::string& name) {
    for (const auto& matrix : inventory.matrices)
        if (matrix.name == name) return matrix.residency;
    return DenseResidency::undecided;
}

bool planned_placement(const DenseInventory& inventory, const std::string& name,
                       DenseResidency& residency, uint64_t& bytes) {
    for (const auto& matrix : inventory.matrices)
        if (matrix.name == name) {
            residency = matrix.residency;
            bytes = matrix.bytes;
            return true;
        }
    return false;
}

bool planned_placement_at(const DenseInventory& inventory, size_t shard, uint64_t offset,
                          DenseResidency& residency, std::string& name,
                          std::string& category, uint64_t& bytes) {
    for (const auto& matrix : inventory.matrices)
        if (matrix.shard == shard && matrix.offset == offset) {
            residency = matrix.residency;
            name = matrix.name;
            category = matrix.category;
            bytes = matrix.bytes;
            return true;
        }
    return false;
}

void DensePlacementLog::record(Entry entry) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& existing : entries_)
        if (existing.name == entry.name) { existing = std::move(entry); return; }
    entries_.push_back(std::move(entry));
}

std::vector<DensePlacementLog::Entry> DensePlacementLog::entries() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return entries_;
}

std::string DensePlacementLog::summary_json() const {
    std::lock_guard<std::mutex> lock(mutex_);
    uint64_t resident = 0, streamed = 0;
    unsigned resident_count = 0, streamed_count = 0;
    std::string mismatch;
    for (const auto& entry : entries_) {
        if (entry.resident) { resident += entry.allocated_bytes; ++resident_count; }
        else { streamed += entry.whole_matrix_bytes; ++streamed_count; }
        const bool planned_resident = entry.planned == DenseResidency::resident ||
                                      entry.planned == DenseResidency::head;
        if (planned_resident != entry.resident) {
            if (!mismatch.empty()) mismatch += ",";
            mismatch += quoted(entry.name);
        }
    }
    char text[512];
    std::snprintf(text, sizeof(text),
                  "{\"agrees\":%s,\"matrices\":%zu,\"resident_matrices\":%u,\"streamed_matrices\":%u,"
                  "\"resident_bytes\":%llu,\"streamed_bytes\":%llu,\"planned_mismatch\":[%s]}",
                  mismatch.empty() ? "true" : "false", entries_.size(), resident_count, streamed_count,
                  static_cast<unsigned long long>(resident), static_cast<unsigned long long>(streamed),
                  mismatch.c_str());
    return text;
}

std::string DensePlacementLog::json(size_t max_bytes) const {
    std::string out = summary_json();
    out.pop_back();
    out += ",\"entries\":[";
    size_t list_budget = max_bytes > out.size() ? max_bytes - out.size() : 0;
    bool first = true;
    size_t omitted = 0;
    for (const auto& entry : entries_) {
        std::string item = "{\"name\":" + quoted(entry.name) +
                           ",\"category\":" + quoted(entry.category) +
                           ",\"planned\":" + quoted(dense_residency_name(entry.planned)) +
                           ",\"resident\":" + (entry.resident ? "true" : "false") +
                           ",\"allocated_bytes\":" + std::to_string(entry.allocated_bytes) +
                           ",\"whole_matrix_bytes\":" + std::to_string(entry.whole_matrix_bytes) +
                           ",\"tile_rows\":" + std::to_string(entry.tile_rows) +
                           ",\"rows\":" + std::to_string(entry.rows) + "}";
        if (out.size() + item.size() > out.size() + list_budget || out.size() + item.size() > max_bytes) {
            ++omitted;
            continue;
        }
        out += first ? "" : ",";
        out += item;
        first = false;
    }
    out += "],\"omitted_matrices\":";
    out += std::to_string(omitted);
    out += "}";
    return out;
}

std::string DenseInventory::summary_json() const {
    uint64_t resident = 0, streamed = 0;
    unsigned resident_count = 0, streamed_count = 0, undecided = 0;
    for (const auto& matrix : matrices) {
        if (matrix.residency == DenseResidency::undecided) ++undecided;
        else if (matrix.residency == DenseResidency::streamed) { streamed += matrix.bytes; ++streamed_count; }
        else { resident += matrix.bytes; ++resident_count; }
    }
    char text[512];
    std::snprintf(text, sizeof(text),
                  "{\"planned\":%s,\"matrices\":%zu,\"resident_matrices\":%u,\"streamed_matrices\":%u,"
                  "\"undecided_matrices\":%u,\"total_bytes\":%llu,\"resident_bytes\":%llu,"
                  "\"streamed_bytes\":%llu,\"streamed_reads_per_token\":%llu,\"unadmitted_bytes\":%llu,"
                  "\"budget_bytes\":%llu,\"per_matrix_budget_bytes\":%llu,\"head_budget_bytes\":%llu}",
                  planned ? "true" : "false", matrices.size(), resident_count, streamed_count, undecided,
                  static_cast<unsigned long long>(total_bytes),
                  static_cast<unsigned long long>(resident),
                  static_cast<unsigned long long>(streamed),
                  static_cast<unsigned long long>(streamed_reads_per_token),
                  static_cast<unsigned long long>(unadmitted_bytes),
                  static_cast<unsigned long long>(budget_bytes),
                  static_cast<unsigned long long>(per_matrix_budget_bytes),
                  static_cast<unsigned long long>(head_budget_bytes));
    return text;
}

std::string DenseInventory::json(size_t max_bytes) const {
    std::string out = summary_json();
    out.pop_back();   // drop the closing brace so the list can be added
    out += ",\"entries\":[";
    // The summary is not optional, so the list only gets what is left of the
    // cap: if the summary alone exceeds it, no entry is emitted.
    size_t list_budget = max_bytes > out.size() ? max_bytes - out.size() : 0;
    bool first = true;
    size_t omitted = 0;
    for (const auto& matrix : matrices) {
        std::string item = "{\"name\":" + quoted(matrix.name) +
                           ",\"category\":" + quoted(matrix.category) +
                           ",\"type\":" + std::to_string(matrix.type) +
                           ",\"columns\":" + std::to_string(matrix.columns) +
                           ",\"rows\":" + std::to_string(matrix.rows) +
                           ",\"row_bytes\":" + std::to_string(matrix.row_bytes) +
                           ",\"conversion\":" + quoted(matrix.conversion) +
                           ",\"bytes\":" + std::to_string(matrix.bytes) +
                           ",\"shard\":" + std::to_string(matrix.shard) +
                           ",\"offset\":" + std::to_string(matrix.offset) +
                           ",\"uses_per_token\":" + std::to_string(matrix.uses_per_token) +
                           ",\"stream_bytes_per_token\":" + std::to_string(matrix.stream_bytes_per_token) +
                           ",\"residency\":" + quoted(dense_residency_name(matrix.residency)) +
                           ",\"reason\":" + quoted(matrix.reason) + "}";
        if (out.size() + item.size() > out.size() + list_budget || out.size() + item.size() > max_bytes) {
            ++omitted;
            continue;
        }
        out += first ? "" : ",";
        out += item;
        first = false;
    }
    out += "],\"omitted_matrices\":";
    out += std::to_string(omitted);
    out += "}";
    return out;
}

} // namespace ps5_native
