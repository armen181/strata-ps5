// SPDX-License-Identifier: MIT
#include "ps5_native/expert_stream.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include <stdexcept>

namespace ps5_native {
ExpertSpan dense_matrix_span(const strata::GgufModel& model,const std::string& name) {
    size_t shard=0; const auto* tensor=model.find(name,&shard);
    if (!tensor) throw std::runtime_error("dense plan: missing "+name);
    if (tensor->shape.size()!=2 || tensor->shape[0]>UINT32_MAX || tensor->shape[1]>UINT32_MAX ||
        !tensor->shape[0] || !tensor->shape[1] || !model.in_bounds(*tensor,shard))
        throw std::runtime_error("dense plan: invalid shape or payload for "+name);
    int elements=0,block=0;
    if (!strata::block_geometry(tensor->type,elements,block) || tensor->shape[0]%elements)
        throw std::runtime_error("dense plan: unsupported block geometry for "+name);
    const uint64_t row=tensor->shape[0]/elements*block,rows=tensor->shape[1];
    if (row>UINT32_MAX || rows>SIZE_MAX/row) throw std::runtime_error("dense plan: size overflow for "+name);
    return {shard,model.shard(shard).data_start()+tensor->offset,size_t(row*rows),tensor->type,
            uint32_t(tensor->shape[0]),uint32_t(rows),uint32_t(row)};
}
std::vector<ExpertLayer> expert_layers(const strata::GgufModel& model) {
    strata::core::ModelGeometry geometry;
    const auto error = strata::read_geometry(model.meta(), geometry);
    if (!error.empty()) throw std::runtime_error("expert plan: " + error);
    if (geometry.n_layers > 512 || geometry.n_embd > UINT32_MAX || geometry.n_ff > UINT32_MAX || geometry.n_expert > 4096)
        throw std::runtime_error("expert plan exceeds native streaming limits");
    std::vector<ExpertLayer> result;
    for (int64_t layer = 0; layer < geometry.n_layers; ++layer) {
        ExpertLayer plan; plan.experts = static_cast<uint32_t>(geometry.n_expert);
        const char* names[] = {"gate", "up", "down"};
        for (size_t role = 0; role < 3; ++role) {
            const auto name = "blk." + std::to_string(layer) + ".ffn_" + names[role] + "_exps.weight";
            size_t shard = 0; const auto* tensor = model.find(name, &shard);
            if (!tensor) throw std::runtime_error("expert plan: missing " + name);
            const uint64_t columns = role == 2 ? geometry.n_ff : geometry.n_embd;
            const uint64_t rows = role == 2 ? geometry.n_embd : geometry.n_ff;
            if (tensor->shape != std::vector<uint64_t>{columns, rows, plan.experts} || !model.in_bounds(*tensor, shard))
                throw std::runtime_error("expert plan: invalid shape or payload for " + name);
            int elements = 0, block = 0;
            if (!strata::block_geometry(tensor->type, elements, block)) throw std::runtime_error("expert plan: unknown block type");
            const uint64_t row_bytes = columns / elements * block;
            if (row_bytes > UINT32_MAX || rows > SIZE_MAX / row_bytes)
                throw std::runtime_error("expert plan: row/expert size overflow");
            plan.roles[role] = {shard, model.shard(shard).data_start() + tensor->offset,
                               static_cast<size_t>(row_bytes * rows), tensor->type,
                               static_cast<uint32_t>(columns), static_cast<uint32_t>(rows), static_cast<uint32_t>(row_bytes)};
        }
        result.push_back(plan);
    }
    return result;
}
} // namespace ps5_native
