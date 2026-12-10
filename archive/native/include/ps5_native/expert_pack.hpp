// SPDX-License-Identifier: MIT
#pragma once
#include "ps5_native/expert_stream.hpp"

#include <functional>
#include <string>
#include <vector>

namespace ps5_native {
// A derived copy of the routed experts in which each expert is stored as the
// exact staging-slot image ExpertStream builds from the three role tensors
// (gate | up | down, 4-byte aligned, zero padded). One read of
// expert_stage_bytes(layer) then fills a slot. On the console filesystem one
// 1.44 MB read takes about half the time of three 0.48 MB reads
// (results/perf-2026-11-10, readbench-2).
//
// File: a 4 KiB header, then per layer `experts` records of `stride` bytes
// (stage bytes rounded up to 4 KiB) starting at a 4 KiB-aligned offset. The
// header carries a signature of every role span of the source model, so a pack
// built from another model or layout is refused. It is written last, after the
// data, and the file is published by rename: an interrupted build never
// leaves a file that validates.
struct ExpertPackLayout {
    std::vector<uint64_t> offset;   // first record of each layer
    std::vector<uint64_t> stride;   // record size of each layer
    uint64_t file_bytes = 0;
    uint64_t signature = 0;
};

ExpertPackLayout expert_pack_layout(const std::vector<ExpertLayer>& layers);
// True when `path` holds a complete pack for exactly this layout.
bool expert_pack_valid(const std::string& path, const ExpertPackLayout& layout);
// Builds `path` from the model's role tensors (read through `sources`).
// progress(done_bytes, total_bytes) is called after every chunk.
void build_expert_pack(const std::string& path, const std::vector<ExpertLayer>& layers,
                       const std::vector<std::shared_ptr<ReadSource>>& sources, const ExpertPackLayout& layout,
                       const std::function<void(uint64_t, uint64_t)>& progress = {});
} // namespace ps5_native
